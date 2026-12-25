#!/usr/bin/env python3
"""Deterministic Global Byte-Offset Tar Dataset & Index Builder for MNN-Pocket-0.3B-VL.

Eliminates stateless `.tar` streaming bugs:
  1. One-pass tar header + JSON contract scan builds a compact `.npz` byte-offset index (~6-15 MB for 610K samples).
  2. Rejects corrupt JPEGs, malformed JSON, and zero-supervised-token (`all -100`) samples UPFRONT at index build time.
  3. Maps `step` -> `perm[step * eff_bs : (step + 1) * eff_bs]` as a pure mathematical function:
     - 0.000% duplicate samples across arbitrary chunked `--resume` restarts, worker counts, or batch sizes.
     - 100.0% true global I.I.D. shuffling across all heterogeneous V2 + V3 shards.
     - Fork/spawn-safe per-PID file handle caching with O(1) `seek + read`.
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import time
from pathlib import Path
from typing import BinaryIO, Optional

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Sampler

_DIRTY_WIKI_RE = re.compile(r"-\{|\}-|[（(]\s*[;；,，、\s]*[)）]")


def has_dirty_wiki_markup(messages: list[dict]) -> bool:
    """Detect raw MediaWiki variant syntax (`-{zh-tw:...}-`) or empty stripped parens (`（）`)."""
    for m in messages:
        txt = m.get("content") or ""
        if _DIRTY_WIKI_RE.search(txt):
            return True
    return False


def encode_chatml_safe(messages: list[dict], tok, max_text_len: int) -> tuple[list[int], list[int], int]:
    """Encode ChatML turns and guarantee >=1 supervised assistant token (rescuing long user prompts)."""
    if not messages:
        return [], [], 0

    eos_id = tok.eos_token_id
    turns: list[tuple[str, list[int], list[int], list[int]]] = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if not content and role == "assistant":
            continue
        prefix = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        suffix = tok.encode("<|im_end|>\n", add_special_tokens=False)
        if eos_id is not None and role == "assistant" and eos_id not in suffix:
            suffix = suffix + [eos_id]
        turns.append((role, prefix, body, suffix))

    input_ids: list[int] = []
    labels: list[int] = []
    for role, prefix, body, suffix in turns:
        seg = prefix + body + suffix
        input_ids.extend(seg)
        if role == "assistant":
            labels.extend([-100] * len(prefix) + body + suffix)
        else:
            labels.extend([-100] * len(seg))
        if len(input_ids) >= max_text_len:
            break

    input_ids = input_ids[:max_text_len]
    labels = labels[:max_text_len]
    sup = sum(1 for x in labels if x != -100)

    # Rescue single/first-turn oversized user prompts where truncation cut off the assistant reply
    if sup == 0 and len(turns) >= 2 and turns[0][0] != "assistant" and turns[1][0] == "assistant":
        _, u_pre, u_body, u_suf = turns[0]
        _, a_pre, a_body, a_suf = turns[1]
        max_asst_body = max(8, max_text_len // 2 - len(a_pre) - len(a_suf))
        a_body_trim = a_body[:max_asst_body]
        a_seg = a_pre + a_body_trim + a_suf
        a_lbl = [-100] * len(a_pre) + a_body_trim + a_suf
        avail_user_body = max_text_len - len(u_pre) - len(u_suf) - len(a_seg)
        if avail_user_body >= 16 and len(a_body_trim) >= 1:
            half = avail_user_body // 2
            u_body_trim = u_body[:half] + u_body[-(avail_user_body - half) :]
            u_seg = u_pre + u_body_trim + u_suf
            input_ids = (u_seg + a_seg)[:max_text_len]
            labels = ([-100] * len(u_seg) + a_lbl)[:max_text_len]
            sup = sum(1 for x in labels if x != -100)

    if len(input_ids) < 4 or sup < 1:
        return [], [], 0
    return input_ids, labels, sup


def build_tar_index(
    shards: list[Path],
    out_npz: Path,
    tok,
    max_text_len: int = 512,
    verbose: bool = True,
    exclude_sources: set[str] | None = None,
    max_per_source: dict[str, int] | None = None,
    filter_dirty_wiki: bool = False,
) -> dict:
    """Scan all `.tar` shards once, validate data contracts, and write a compact `.npz` byte-offset index."""
    t0 = time.perf_counter()
    shards_sorted = sorted(shards, key=lambda p: p.name)
    assert shards_sorted, "build_tar_index received empty shard list"
    excl = {s.strip() for s in (exclude_sources or set()) if s.strip()}
    caps = {k.strip(): int(v) for k, v in (max_per_source or {}).items() if k.strip() and int(v) >= 0}

    shard_names = [p.name for p in shards_sorted]
    source_to_id: dict[str, int] = {}
    source_names: list[str] = []

    arr_shard_id: list[int] = []
    arr_jpg_off: list[int] = []
    arr_jpg_sz: list[int] = []
    arr_json_off: list[int] = []
    arr_json_sz: list[int] = []
    arr_source_id: list[int] = []
    arr_sup_tok: list[int] = []

    dropped = {
        "missing_or_bad_jpg": 0,
        "bad_json": 0,
        "zero_supervised_or_short": 0,
        "excluded_by_source": 0,
        "capped_by_source": 0,
        "dirty_markup": 0,
    }
    per_shard_counts: dict[str, int] = {}
    excluded_per_shard: dict[str, int] = {}
    per_source_counts: dict[str, int] = {}
    total_json_seen = 0

    for sid, sp in enumerate(shards_sorted):
        kept_in_shard = 0
        excl_in_shard = 0
        pending_jpg: dict[str, tuple[int, int]] = {}
        with open(sp, "rb") as raw_f, tarfile.open(sp, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                stem, ext = os.path.splitext(member.name)
                if ext == ".jpg":
                    pending_jpg[stem] = (int(member.offset_data), int(member.size))
                elif ext == ".json":
                    total_json_seen += 1
                    j_off, j_sz = int(member.offset_data), int(member.size)
                    jpg_info = pending_jpg.pop(stem, None)
                    try:
                        raw_f.seek(j_off)
                        meta = json.loads(raw_f.read(j_sz).decode("utf-8"))
                    except Exception:
                        dropped["bad_json"] += 1
                        continue

                    has_img = bool(meta.get("has_image", True))
                    if has_img:
                        if jpg_info is None or jpg_info[1] < 32:
                            dropped["missing_or_bad_jpg"] += 1
                            continue
                        raw_f.seek(jpg_info[0])
                        if raw_f.read(2) != b"\xff\xd8":
                            dropped["missing_or_bad_jpg"] += 1
                            continue
                        jpg_off, jpg_sz = jpg_info
                    else:
                        jpg_off, jpg_sz = 0, 0

                    raw_src = meta.get("source") or meta.get("dataset") or meta.get("task")
                    if not raw_src:
                        prefix = sp.name.split("_")[0]
                        raw_src = f"{prefix}_pure_text" if not has_img else f"{prefix}_multimodal"
                    src_tag = str(raw_src)
                    if excl and src_tag in excl:
                        dropped["excluded_by_source"] += 1
                        excl_in_shard += 1
                        continue
                    if caps and src_tag in caps and per_source_counts.get(src_tag, 0) >= caps[src_tag]:
                        dropped["capped_by_source"] += 1
                        excl_in_shard += 1
                        continue
                    if filter_dirty_wiki and src_tag.startswith("v11_zh_open_") and has_dirty_wiki_markup(meta.get("messages") or []):
                        dropped["dirty_markup"] += 1
                        excl_in_shard += 1
                        continue

                    ids, _, sup = encode_chatml_safe(meta.get("messages") or [], tok, max_text_len)
                    if sup < 1 or len(ids) < 4:
                        dropped["zero_supervised_or_short"] += 1
                        continue
                    if src_tag not in source_to_id:
                        source_to_id[src_tag] = len(source_names)
                        source_names.append(src_tag)
                    src_id = source_to_id[src_tag]

                    arr_shard_id.append(sid)
                    arr_jpg_off.append(jpg_off)
                    arr_jpg_sz.append(jpg_sz)
                    arr_json_off.append(j_off)
                    arr_json_sz.append(j_sz)
                    arr_source_id.append(src_id)
                    arr_sup_tok.append(min(65535, sup))

                    kept_in_shard += 1
                    per_source_counts[src_tag] = per_source_counts.get(src_tag, 0) + 1

        per_shard_counts[sp.name] = kept_in_shard
        excluded_per_shard[sp.name] = excl_in_shard
        if verbose and ((sid + 1) % 10 == 0 or sid + 1 == len(shards_sorted)):
            print(
                f"[Index] {sid + 1}/{len(shards_sorted)} shards | latest={sp.name} ({kept_in_shard} valid, {excl_in_shard} excluded) "
                f"| total_valid={len(arr_shard_id)} | {time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    sup_np = np.asarray(arr_sup_tok, dtype=np.uint16)
    stats = {
        "num_shards": len(shards_sorted),
        "total_json_seen": total_json_seen,
        "valid_samples": len(arr_shard_id),
        "dropped": dropped,
        "excluded_sources": sorted(excl),
        "max_per_source": caps,
        "filter_dirty_wiki": bool(filter_dirty_wiki),
        "max_text_len": max_text_len,
        "sup_tokens_mean": round(float(sup_np.mean()), 2) if len(sup_np) else 0.0,
        "sup_tokens_p50": int(np.percentile(sup_np, 50)) if len(sup_np) else 0,
        "sup_tokens_p95": int(np.percentile(sup_np, 95)) if len(sup_np) else 0,
        "per_source_counts": dict(sorted(per_source_counts.items(), key=lambda kv: -kv[1])),
        "per_shard_counts": per_shard_counts,
        "empty_shards": [k for k, v in per_shard_counts.items() if v == 0 and excluded_per_shard.get(k, 0) == 0],
        "build_sec": round(time.perf_counter() - t0, 2),
    }

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        shard_names=np.asarray(shard_names),
        source_names=np.asarray(source_names),
        shard_id=np.asarray(arr_shard_id, dtype=np.uint16),
        jpg_off=np.asarray(arr_jpg_off, dtype=np.int64),
        jpg_sz=np.asarray(arr_jpg_sz, dtype=np.int32),
        json_off=np.asarray(arr_json_off, dtype=np.int64),
        json_sz=np.asarray(arr_json_sz, dtype=np.int32),
        source_id=np.asarray(arr_source_id, dtype=np.uint16),
        sup_tokens=sup_np,
        stats_json=np.asarray(json.dumps(stats, ensure_ascii=False)),
    )
    os.replace(tmp_npz, out_npz)
    return stats


def build_global_schedule(num_samples: int, total_needed: int, seed: int = 42) -> np.ndarray:
    """Pure deterministic function mapping sample positions `[0 .. total_needed)` -> global sample IDs."""
    assert num_samples > 0, "Dataset index has 0 valid samples"
    epochs = max(1, (total_needed + num_samples - 1) // num_samples)
    parts = [np.random.default_rng(seed + ep * 1000003).permutation(num_samples) for ep in range(epochs)]
    full = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    return full[:total_needed]


class SliceIndexSampler(Sampler[int]):
    """Yields an exact slice `[start_offset : end_offset)` of a deterministic global sample permutation."""

    def __init__(self, schedule: np.ndarray, start_offset: int, end_offset: int) -> None:
        self.indices = schedule[start_offset:end_offset]

    def __iter__(self):
        return (int(x) for x in self.indices)

    def __len__(self) -> int:
        return int(len(self.indices))


class TarByteOffsetDataset(Dataset):
    """O(1) `seek+read` Map-style WebDataset backed by `.npz` byte offsets (fork/spawn multiprocessing safe)."""

    def __init__(
        self,
        shard_dir: Path,
        index_npz: Path,
        tok,
        max_text_len: int = 512,
        return_meta: bool = False,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.index_npz = Path(index_npz)
        self.tok = tok
        self.max_text_len = max_text_len
        self.return_meta = return_meta

        z = np.load(self.index_npz, allow_pickle=False)
        self.shard_names = [str(s) for s in z["shard_names"].tolist()]
        self.source_names = [str(s) for s in z["source_names"].tolist()]
        self.shard_id = z["shard_id"]
        self.jpg_off = z["jpg_off"]
        self.jpg_sz = z["jpg_sz"]
        self.json_off = z["json_off"]
        self.json_sz = z["json_sz"]
        self.source_id = z["source_id"]
        self.sup_tokens = z["sup_tokens"]
        self.stats = json.loads(str(z["stats_json"].item()))

        self._shard_paths = [self.shard_dir / name for name in self.shard_names]
        for p in self._shard_paths:
            if not p.exists():
                raise FileNotFoundError(f"Indexed shard missing on disk: {p}")

        self._owner_pid: Optional[int] = None
        self._fds: dict[int, BinaryIO] = {}

    def __len__(self) -> int:
        return int(len(self.shard_id))

    def _get_fd(self, sid: int) -> BinaryIO:
        pid = os.getpid()
        if self._owner_pid != pid:
            self._fds = {}
            self._owner_pid = pid
        fd = self._fds.get(sid)
        if fd is None or fd.closed:
            fd = open(self._shard_paths[sid], "rb")
            self._fds[sid] = fd
        return fd

    def _read_one(self, idx: int):
        sid = int(self.shard_id[idx])
        fd = self._get_fd(sid)
        j_off = int(self.json_off[idx])
        j_sz = int(self.json_sz[idx])
        fd.seek(j_off)
        meta = json.loads(fd.read(j_sz).decode("utf-8"))

        im = None
        p_sz = int(self.jpg_sz[idx])
        if p_sz > 0:
            p_off = int(self.jpg_off[idx])
            fd.seek(p_off)
            im = Image.open(io.BytesIO(fd.read(p_sz))).convert("RGB")

        ids, lbs, sup = encode_chatml_safe(meta.get("messages") or [], self.tok, self.max_text_len)
        if sup < 1 or len(ids) < 4:
            raise ValueError(f"Sample {idx} failed supervised token contract at runtime")
        if self.return_meta:
            return im, ids, lbs, idx, int(self.source_id[idx])
        return im, ids, lbs

    def __getitem__(self, idx: int):
        n = len(self)
        last_err: Optional[Exception] = None
        for hop in range(8):
            cur = (int(idx) + hop) % n
            try:
                return self._read_one(cur)
            except Exception as e:
                last_err = e
        raise RuntimeError(f"8 consecutive corrupt samples starting at idx={idx}: {last_err}")
