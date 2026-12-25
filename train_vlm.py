#!/usr/bin/env python3
"""WebDataset Shard-Streaming Trainer for MNN-Pocket-0.3B-VL (SigLIP2-NaFlex + MNN-Pocket-0.3B).

Features:
  - Streams 10K-sample .tar shards directly (O(1) RAM, zero giant tar extraction)
  - Supports Stage-V1 (projector-only alignment) and Stage-V2 (joint SFT + pure-text replay + last K vision layers)
  - Native dynamic aspect-ratio NaFlex batching (max_num_patches=576 -> <=169 visual tokens/image)
  - ALWAYS saves projector + (in v2) llm + vision_unfrozen in both best & resumable latest checkpoints
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import sys
import tarfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoImageProcessor, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_model import Pocket03BVLM  # noqa: E402
from anyres_tiling import collate_anyres_tiles  # noqa: E402
from tar_index_dataset import (  # noqa: E402
    SliceIndexSampler,
    TarByteOffsetDataset,
    build_global_schedule,
    build_tar_index,
    encode_chatml_safe,
)


def atomic_save(obj: dict, path: Path, retries: int = 4) -> None:
    for attempt in range(retries):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            torch.save(obj, tmp)
            os.replace(tmp, path)
            return
        except OSError as e:
            if attempt + 1 >= retries:
                raise
            wait_s = 2 ** attempt
            print(f"[Warn] atomic_save OSError on {path.name} ({e}), retry {attempt + 1}/{retries} in {wait_s}s...", flush=True)
            time.sleep(wait_s)


def append_metric(path: Path, rec: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError as e:
        print(f"[Warn] append_metric transient OSError skipped: {e}", flush=True)


def encode_chatml(messages: list[dict], tok, max_text_len: int) -> tuple[list[int], list[int]]:
    input_ids: list[int] = []
    labels: list[int] = []
    eos_id = tok.eos_token_id
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        prefix = tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body = tok.encode(content, add_special_tokens=False)
        suffix = tok.encode("<|im_end|>\n", add_special_tokens=False)
        if eos_id is not None and role == "assistant" and eos_id not in suffix:
            suffix = suffix + [eos_id]
        input_ids.extend(prefix + body + suffix)
        if role == "assistant":
            labels.extend([-100] * len(prefix) + body + suffix)
        else:
            labels.extend([-100] * (len(prefix) + len(body) + len(suffix)))
        if len(input_ids) >= max_text_len:
            break
    return input_ids[:max_text_len], labels[:max_text_len]


class ShardedTarDataset(IterableDataset):
    """Streams (PIL.Image | None, input_ids, labels) from .tar shards with shuffle buffer."""

    def __init__(
        self,
        shards: list[Path],
        tok,
        max_text_len: int = 512,
        shuffle_buf: int = 512,
        seed: int = 42,
        shuffle_shards: bool = True,
        skip_samples: int = 0,
    ) -> None:
        self.shards = list(shards)
        self.tok = tok
        self.max_text_len = max_text_len
        self.shuffle_buf = shuffle_buf
        self.seed = seed
        self.shuffle_shards = shuffle_shards
        self.skip_samples = max(0, int(skip_samples))

    def _iter_shard_once(self, shard_path: Path, skip_samples: int) -> Iterator[tuple[object, list[int], list[int]]]:
        cur_jpg: dict[str, bytes] = {}
        seen_json = 0
        prefetch_from = max(0, skip_samples - 2)
        with tarfile.open(shard_path, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                stem, ext = os.path.splitext(member.name)
                if seen_json < prefetch_from:
                    if ext == ".json":
                        seen_json += 1
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                if ext == ".jpg":
                    cur_jpg[stem] = f.read()
                elif ext == ".json":
                    seen_json += 1
                    if seen_json <= skip_samples:
                        cur_jpg.pop(stem, None)
                        continue
                    meta = json.loads(f.read().decode("utf-8"))
                    jpg_bytes = cur_jpg.pop(stem, None)
                    im = None
                    if meta.get("has_image", True) and jpg_bytes:
                        try:
                            im = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
                        except Exception:
                            continue
                    elif meta.get("has_image", True):
                        continue
                    ids, lbs = encode_chatml(meta.get("messages") or [], self.tok, self.max_text_len)
                    if len(ids) >= 4:
                        yield im, ids, lbs
        return seen_json

    def _iter_shard(self, shard_path: Path) -> Iterator[tuple[object, list[int], list[int]]]:
        try:
            gen = self._iter_shard_once(shard_path, self.skip_samples)
            yielded = False
            while True:
                try:
                    yield next(gen)
                    yielded = True
                except StopIteration as stop:
                    total_json = int(stop.value or 0)
                    break
            if not yielded and self.skip_samples > 0 and total_json > 0:
                wrapped_skip = self.skip_samples % total_json
                yield from self._iter_shard_once(shard_path, wrapped_skip)
        except Exception as e:
            print(f"[Warn] Shard {shard_path.name} read error: {e}", flush=True)

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        shards = list(self.shards)
        if self.shuffle_shards:
            random.Random(self.seed).shuffle(shards)
        if wi is not None:
            shards = shards[wi.id :: wi.num_workers]
            rng = random.Random(self.seed + 1009 * (wi.id + 1))
        else:
            rng = random.Random(self.seed)

        # True I.I.D. multi-shard interleaving: open all worker shards concurrently
        # and sample across active iterators so every batch mixes all VQA/OCR/UI/ZH/Text sources.
        iters = [self._iter_shard(sp) for sp in shards]
        buf = []
        while iters:
            idx_it = rng.randrange(len(iters))
            try:
                item = next(iters[idx_it])
            except StopIteration:
                iters[idx_it] = iters[-1]
                iters.pop()
                continue
            if self.shuffle_buf <= 1:
                yield item
            else:
                buf.append(item)
                if len(buf) >= self.shuffle_buf:
                    idx = rng.randrange(len(buf))
                    buf[idx], buf[-1] = buf[-1], buf[idx]
                    yield buf.pop()
        rng.shuffle(buf)
        while buf:
            yield buf.pop()


def _unpack_sample(item):
    if len(item) == 5:
        return item[0], item[1], item[2], int(item[3]), int(item[4])
    return item[0], item[1], item[2], -1, -1


class NaFlexCollate:
    """Top-level picklable single-frame NaFlex collator (safe for spawn/forkserver num_workers > 0)."""

    def __init__(self, img_proc, pad_id: int, max_num_patches: int = 576) -> None:
        self.img_proc = img_proc
        self.pad_id = pad_id
        self.max_num_patches = max_num_patches
        self.dummy_img = Image.new("RGB", (32, 32), (0, 0, 0))

    def __call__(self, batch):
        imgs = []
        has_img = []
        sample_ids: list[int] = []
        source_ids: list[int] = []
        for item in batch:
            im, _, _, s_idx, src_id = _unpack_sample(item)
            sample_ids.append(s_idx)
            source_ids.append(src_id)
            if im is not None:
                imgs.append(im)
                has_img.append(True)
            else:
                imgs.append(self.dummy_img)
                has_img.append(False)

        vis = self.img_proc(images=imgs, max_num_patches=self.max_num_patches, return_tensors="pt")
        max_len = max(len(b[1]) for b in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        sup_tok = 0
        for i, item in enumerate(batch):
            _, ids, lbs, _, _ = _unpack_sample(item)
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, :n] = 1
            lbl_t = torch.tensor(lbs, dtype=torch.long)
            labels[i, :n] = lbl_t
            sup_tok += int((lbl_t != -100).sum().item())
        meta = {
            "sample_ids": sample_ids,
            "source_ids": source_ids,
            "sup_tokens": sup_tok,
            "img_count": sum(1 for x in has_img if x),
            "anyres_multi": 0,
        }
        return (
            input_ids,
            attn_mask,
            labels,
            vis["pixel_values"],
            vis["pixel_attention_mask"],
            vis["spatial_shapes"],
            torch.tensor(has_img, dtype=torch.bool),
            meta,
        )


class AnyResCollate:
    """Top-level picklable NaFlex-AnyRes collator (safe for spawn/forkserver num_workers > 0)."""

    def __init__(
        self,
        img_proc,
        pad_id: int,
        single_max_patches: int = 1024,
        tile_max_patches: int = 576,
        overlap_px: int = 16,
        max_tiles: int = 9,
    ) -> None:
        self.img_proc = img_proc
        self.pad_id = pad_id
        self.single_max_patches = single_max_patches
        self.tile_max_patches = tile_max_patches
        self.overlap_px = overlap_px
        self.max_tiles = max_tiles

    def __call__(self, batch):
        imgs = []
        sample_ids: list[int] = []
        source_ids: list[int] = []
        for item in batch:
            im, _, _, s_idx, src_id = _unpack_sample(item)
            imgs.append(im)
            sample_ids.append(s_idx)
            source_ids.append(src_id)
        anyres_batch = collate_anyres_tiles(
            imgs,
            self.img_proc,
            enable_anyres=True,
            single_max_patches=self.single_max_patches,
            tile_max_patches=self.tile_max_patches,
            overlap_px=self.overlap_px,
            max_tiles=self.max_tiles,
        )
        max_len = max(len(b[1]) for b in batch)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        sup_tok = 0
        for i, item in enumerate(batch):
            _, ids, lbs, _, _ = _unpack_sample(item)
            n = len(ids)
            input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, :n] = 1
            lbl_t = torch.tensor(lbs, dtype=torch.long)
            labels[i, :n] = lbl_t
            sup_tok += int((lbl_t != -100).sum().item())
        tc = anyres_batch["tile_counts"]
        meta = {
            "sample_ids": sample_ids,
            "source_ids": source_ids,
            "sup_tokens": sup_tok,
            "img_count": sum(1 for c in tc if c > 0),
            "anyres_multi": sum(1 for c in tc if c > 1),
        }
        return input_ids, attn_mask, labels, anyres_batch, meta


def make_naflex_collate(img_proc, pad_id: int, max_num_patches: int = 576):
    return NaFlexCollate(img_proc, pad_id, max_num_patches)


def make_anyres_collate(
    img_proc,
    pad_id: int,
    single_max_patches: int = 1024,
    tile_max_patches: int = 576,
    overlap_px: int = 16,
    max_tiles: int = 9,
):
    return AnyResCollate(
        img_proc,
        pad_id,
        single_max_patches=single_max_patches,
        tile_max_patches=tile_max_patches,
        overlap_px=overlap_px,
        max_tiles=max_tiles,
    )


class IntraStepLengthBucketSampler(torch.utils.data.Sampler[int]):
    """Sorts each global step's exact `eff_bs` samples by (has_img, img_size_bucket, json_size).

    Preserves 100% identical per-step sample membership and resume boundaries while eliminating
    micro-batch padding waste (~1.5x-2x faster with --global-token-norm).
    """

    def __init__(self, schedule, start_offset: int, end_offset: int, eff_bs: int, jpg_sz, json_sz) -> None:
        raw = list(schedule[start_offset:end_offset])
        ordered: list[int] = []
        for i in range(0, len(raw), eff_bs):
            chunk = raw[i : i + eff_bs]
            chunk.sort(key=lambda idx: (1 if int(jpg_sz[idx]) > 0 else 0, int(jpg_sz[idx]) // 24576, int(json_sz[idx])))
            ordered.extend(chunk)
        self.indices = ordered

    def __iter__(self):
        return (int(x) for x in self.indices)

    def __len__(self) -> int:
        return len(self.indices)


@torch.no_grad()
def evaluate_val_loss(vlm: Pocket03BVLM, val_loader: DataLoader, device: torch.device, amp_ctx, anyres: bool) -> float:
    was_training = vlm.training
    vlm.eval()
    tot_loss = 0.0
    tot_tok = 0
    for batch in val_loader:
        if anyres:
            ids, mask, lbs, anyres_batch, bmeta = batch
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            lbs = lbs.to(device, non_blocking=True)
            with amp_ctx:
                _, loss = vlm(ids, mask, lbs, anyres_batch=anyres_batch)
        else:
            ids, mask, lbs, pv, pam, ss, has_img, bmeta = batch
            ids, mask, lbs, pv, pam, ss, has_img = [
                x.to(device, non_blocking=True) for x in (ids, mask, lbs, pv, pam, ss, has_img)
            ]
            with amp_ctx:
                _, loss = vlm(ids, mask, lbs, pv, pam, ss, has_img)
        if torch.isfinite(loss):
            n_sup = max(1, int(bmeta["sup_tokens"]))
            tot_loss += float(loss.item()) * n_sup
            tot_tok += n_sup
    if was_training:
        vlm.train()
    return tot_loss / max(1, tot_tok)


def _vision_param_lr_mult(pname: str, vision_llrd: float, num_layers: int = 12) -> float:
    if vision_llrd >= 0.9999:
        return 1.0
    if "embeddings." in pname:
        return vision_llrd ** num_layers
    for l_idx in range(num_layers):
        if f"layers.{l_idx}." in pname:
            return vision_llrd ** (num_layers - 1 - l_idx)
    return 1.0


def build_optimizer_param_groups(
    vlm: Pocket03BVLM,
    stage: str,
    lr: float,
    llm_lr: float,
    vision_lr: float,
    weight_decay: float = 0.01,
    vision_llrd: float = 1.0,
) -> list[dict]:
    """Split trainable params into decay (ndim >= 2) vs no_decay, supporting Vision Layer-wise LR Decay (LLRD)."""
    modules: list[tuple[str, torch.nn.Module, float]] = [("projector", vlm.projector, lr)]
    if stage in ("v2", "v3", "v1_0", "v1_0_lora"):
        modules.append(("llm", vlm.llm, llm_lr))
        modules.append(("vision", vlm.vision, vision_lr))

    groups: list[dict] = []
    for mod_name, mod, base_lr in modules:
        if mod_name == "vision" and vision_llrd < 0.9999:
            buckets: dict[tuple[float, bool], list[torch.nn.Parameter]] = {}
            for pname, p in mod.named_parameters():
                if not p.requires_grad:
                    continue
                is_nodecay = p.ndim < 2 or pname.endswith(".bias") or "norm" in pname.lower()
                mult = round(_vision_param_lr_mult(pname, vision_llrd), 8)
                buckets.setdefault((mult, is_nodecay), []).append(p)
            for (mult, is_nodecay), plist in sorted(buckets.items(), key=lambda kv: (-kv[0][0], kv[0][1])):
                eff_lr = base_lr * mult
                tag = "nodecay" if is_nodecay else "decay"
                groups.append({
                    "name": f"vision_llrd_{mult:.4f}_{tag}",
                    "params": plist,
                    "lr": eff_lr,
                    "base_lr": eff_lr,
                    "weight_decay": 0.0 if is_nodecay else weight_decay,
                })
            continue
        decay_p: list[torch.nn.Parameter] = []
        nodecay_p: list[torch.nn.Parameter] = []
        for pname, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or pname.endswith(".bias") or "norm" in pname.lower():
                nodecay_p.append(p)
            else:
                decay_p.append(p)
        if decay_p:
            groups.append({"name": f"{mod_name}_decay", "params": decay_p, "lr": base_lr, "base_lr": base_lr, "weight_decay": weight_decay})
        if nodecay_p:
            groups.append({"name": f"{mod_name}_nodecay", "params": nodecay_p, "lr": base_lr, "base_lr": base_lr, "weight_decay": 0.0})
    return groups


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train MNN-Pocket-0.3B-VL (SigLIP2-NaFlex + AnyRes)")
    p.add_argument("--stage", type=str, choices=["v1", "v2", "v3", "v1_0", "v1_0_lora"], required=True)
    p.add_argument("--llm-lora-r", type=int, default=0, help="If >0 (or stage=v1_0_lora), freeze base LLM and attach LoRA rank r")
    p.add_argument("--llm-lora-alpha", type=float, default=32.0)
    p.add_argument("--llm-lora-dropout", type=float, default=0.05)
    p.add_argument("--shard-dir", type=str, required=True, help="Dir containing *.tar shards")
    p.add_argument("--shard-glob", type=str, default="", help="Comma-separated glob patterns (default: <stage>_*.tar)")
    p.add_argument("--index-file", type=str, default="", help="Path to deterministic .npz byte-offset index (recommended)")
    p.add_argument("--auto-build-index", action="store_true", help="Build --index-file automatically if missing")
    p.add_argument("--exclude-sources", type=str, default="", help="Comma-separated source tags to exclude when building --index-file (e.g. v2_pure_text)")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--projector-ckpt", type=str, default="", help="Stage-V1 projector ckpt for warm-start")
    p.add_argument("--init-ckpt", type=str, default="", help="Full VLM ckpt (projector + llm_lora/llm + vision_unfrozen) for new-epoch warm-start at step=0")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--anyres", action="store_true", help="Enable adaptive NaFlex-AnyRes tiling")
    p.add_argument("--anyres-overlap", type=int, default=16, help="Interior crop overlap in pixels for AnyRes tiles (0 = hard cut)")
    p.add_argument("--anyres-max-tiles", type=int, default=9, help="Maximum local AnyRes crop grid tiles (6 or 9)")
    p.add_argument("--use-image-newline", action="store_true", help="Enable learnable 2D image_newline & tile_sep")
    p.add_argument("--max-num-patches", type=int, default=1024, help="Single-frame max patches (576 or 1024)")
    p.add_argument("--tile-max-patches", type=int, default=576, help="Per-tile max patches when AnyRes triggers")
    p.add_argument("--max-text-len", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--length-bucket", action="store_true", help="Sort each step's eff_bs samples by length to reduce padding waste")
    p.add_argument("--global-token-norm", action="store_true", help="Normalize gradients by global step total_sup_tokens (batch-size invariant)")
    p.add_argument("--val-samples", type=int, default=0, help="Reserve last N indexed samples as disjoint offline validation set")
    p.add_argument("--eval-every", type=int, default=200, help="Evaluate val_loss every N steps when --val-samples > 0")
    p.add_argument("--keep-tail-ckpts", type=int, default=0, help="Keep last K independent bf16 snapshots for Model Soup / SWA")
    p.add_argument("--total-steps", type=int, default=4000, help="Total optimizer steps for cosine schedule")
    p.add_argument("--lr", type=float, default=1e-4, help="Projector LR")
    p.add_argument("--llm-lr", type=float, default=3e-5)
    p.add_argument("--vision-lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--unfreeze-vision-layers", type=int, default=-1, help="-1 = full 12-layer vision unfreeze; 0 = frozen vision")
    p.add_argument("--vision-llrd", type=float, default=1.0, help="Layer-wise LR decay for unfrozen vision layers (e.g. 0.75; 1.0 = uniform)")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--stop-after-steps", type=int, default=0, help="If >0, save & exit cleanly after N steps")
    p.add_argument("--default-shard-cursor", type=int, default=0, help="Fallback per-shard skip offset for legacy --resume ckpts")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def run_training(
    args: argparse.Namespace,
    vlm_override: Pocket03BVLM | None = None,
    tok_override=None,
    img_proc_override=None,
) -> dict:
    if args.device != "auto":
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patterns = [g.strip() for g in args.shard_glob.split(",") if g.strip()] if args.shard_glob else [f"{args.stage}_*.tar"]
    shards: list[Path] = []
    for pat in patterns:
        shards.extend(sorted(Path(args.shard_dir).glob(pat)))
    shards = sorted(set(shards), key=lambda p: p.name)
    assert shards, f"No shards matching {patterns} found in {args.shard_dir}"
    print(f"[Data] Found {len(shards)} shards ({patterns}) in {args.shard_dir}", flush=True)

    tok = tok_override if tok_override is not None else AutoTokenizer.from_pretrained("taobao-mnn/MNN-Pocket-0.3B")
    img_proc = img_proc_override if img_proc_override is not None else AutoImageProcessor.from_pretrained("google/siglip2-base-patch16-naflex")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    eff_lora_r = args.llm_lora_r if args.llm_lora_r > 0 else (32 if args.stage == "v1_0_lora" else 0)
    # CRITICAL: Keep all trainable parameters in FP32 master weights to avoid BF16 ULP underflow!
    vlm = (
        vlm_override.to(device=device, dtype=torch.float32)
        if vlm_override is not None
        else Pocket03BVLM(
            torch_dtype=torch.float32,
            use_image_newline=args.use_image_newline,
            llm_lora_r=eff_lora_r,
            llm_lora_alpha=args.llm_lora_alpha,
            llm_lora_dropout=args.llm_lora_dropout,
        ).to(device)
    )
    if vlm_override is not None and eff_lora_r > 0 and vlm.llm_lora_r == 0:
        vlm.attach_llm_lora(r=eff_lora_r, alpha=args.llm_lora_alpha, dropout=args.llm_lora_dropout)
    if args.grad_ckpt:
        vlm.enable_gradient_checkpointing()
    if args.projector_ckpt:
        pc = torch.load(args.projector_ckpt, map_location="cpu", weights_only=False)
        missing, unexpected = vlm.projector.load_state_dict({k: v.float() for k, v in pc["projector"].items()}, strict=False)
        print(f"[Init] Warm-started projector from {args.projector_ckpt} (missing={missing}, unexpected={unexpected})", flush=True)
    if args.init_ckpt:
        ic = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        vlm.projector.load_state_dict({k: v.float() for k, v in ic["projector"].items()}, strict=True)
        loaded_parts = ["projector"]
        if eff_lora_r > 0 and "llm_lora" in ic:
            missing_l, unexp_l = vlm.load_lora_state_dict({k: v.float() for k, v in ic["llm_lora"].items()})
            assert not missing_l and not unexp_l, f"--init-ckpt LoRA mismatch: missing={missing_l}, unexpected={unexp_l}"
            loaded_parts.append(f"llm_lora({len(ic['llm_lora'])})")
        elif eff_lora_r == 0 and "llm" in ic:
            vlm.llm.load_state_dict({k: v.float() for k, v in ic["llm"].items()}, strict=True)
            loaded_parts.append("llm")
        if "vision_unfrozen" in ic:
            _, unexp_v = vlm.vision.load_state_dict({k: v.float() for k, v in ic["vision_unfrozen"].items()}, strict=False)
            assert not unexp_v, f"--init-ckpt unexpected vision keys: {unexp_v}"
            loaded_parts.append(f"vision_unfrozen({len(ic['vision_unfrozen'])})")
        print(f"[Init] Full warm-start at step=0 from {args.init_ckpt}: {', '.join(loaded_parts)}", flush=True)

    vlm.set_stage(args.stage, unfreeze_vision_layers=args.unfreeze_vision_layers)
    if args.stage == "v1" and device.type == "cuda":
        # Frozen towers may use bf16 to save VRAM while trainable projector stays FP32
        vlm.vision.to(dtype=torch.bfloat16)
        vlm.llm.to(dtype=torch.bfloat16)
    elif device.type == "cuda":
        # Cast any frozen LLM/Vision parameters to bf16 to save VRAM while keeping all trainable params in FP32 master!
        for mod in (vlm.llm, vlm.vision):
            for _, p in mod.named_parameters():
                if not p.requires_grad:
                    p.data = p.data.to(dtype=torch.bfloat16)
    tr, tot = vlm.count_trainable()
    print(f"[Model] stage={args.stage} | trainable={tr/1e6:.2f}M / {tot/1e6:.2f}M | fp32_master=True | lora_r={eff_lora_r} | vis_layers={args.unfreeze_vision_layers} | vis_llrd={args.vision_llrd} | anyres={args.anyres} | newline={args.use_image_newline}", flush=True)

    param_groups = build_optimizer_param_groups(
        vlm, args.stage, lr=args.lr, llm_lr=args.llm_lr, vision_lr=args.vision_lr,
        weight_decay=args.weight_decay, vision_llrd=args.vision_llrd,
    )
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    global_step = 0
    shard_cursor = 0
    if args.resume and (out_dir / "latest_vlm.pt").exists():
        rc = torch.load(out_dir / "latest_vlm.pt", map_location="cpu", weights_only=False)
        vlm.projector.load_state_dict(rc["projector"])
        if args.stage in ("v2", "v3", "v1_0", "v1_0_lora") and "llm_lora" in rc:
            missing_l, unexp_l = vlm.load_lora_state_dict(rc["llm_lora"])
            assert not missing_l and not unexp_l, f"LoRA resume mismatch: missing={missing_l}, unexpected={unexp_l}"
        elif args.stage in ("v2", "v3", "v1_0") and "llm" in rc:
            vlm.llm.load_state_dict(rc["llm"])
        if args.stage in ("v2", "v3", "v1_0", "v1_0_lora") and "vision_unfrozen" in rc:
            vlm.vision.load_state_dict(rc["vision_unfrozen"], strict=False)
        opt.load_state_dict(rc["optimizer"])
        if "torch_rng_state" in rc:
            torch.set_rng_state(rc["torch_rng_state"].cpu())
        global_step = int(rc.get("step", 0))
        shard_cursor = int(rc.get("shard_cursor", args.default_shard_cursor))
        metrics_file = out_dir / "vlm_metrics.jsonl"
        if metrics_file.exists():
            kept_by_step: dict[int, str] = {}
            dropped_orphan = 0
            for raw_ln in metrics_file.read_text(encoding="utf-8").splitlines():
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    rec_s = int(json.loads(raw_ln).get("step", -1))
                except Exception:
                    continue
                if 0 <= rec_s <= global_step:
                    kept_by_step[rec_s] = raw_ln
                elif rec_s > global_step:
                    dropped_orphan += 1
            tmp_m = metrics_file.with_suffix(".jsonl.tmp")
            ordered_lines = [kept_by_step[k] for k in sorted(kept_by_step)]
            tmp_m.write_text(("\n".join(ordered_lines) + "\n") if ordered_lines else "", encoding="utf-8")
            os.replace(tmp_m, metrics_file)
            if dropped_orphan > 0:
                print(f"[Resume] Pruned {dropped_orphan} uncommitted metric line(s) > step={global_step}", flush=True)
        print(f"[Resume] Restored FP32 master state at step={global_step} | samples_consumed={rc.get('samples_consumed', global_step * args.batch_size * args.grad_accum)}", flush=True)

    warmup = max(1, int(args.total_steps * args.warmup_ratio)) if args.total_steps < 200 else max(10, int(args.total_steps * args.warmup_ratio))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, args.total_steps - warmup))
        return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))

    anyres_overlap = int(getattr(args, "anyres_overlap", 16))
    anyres_max_tiles = int(getattr(args, "anyres_max_tiles", 9))
    use_length_bucket = bool(getattr(args, "length_bucket", False))
    use_global_tok_norm = bool(getattr(args, "global_token_norm", False))
    val_samples = int(getattr(args, "val_samples", 0))
    eval_every = int(getattr(args, "eval_every", 200))
    keep_tail_ckpts = int(getattr(args, "keep_tail_ckpts", 0))

    collate_fn = (
        make_anyres_collate(
            img_proc,
            pad_id,
            single_max_patches=args.max_num_patches,
            tile_max_patches=args.tile_max_patches,
            overlap_px=anyres_overlap,
            max_tiles=anyres_max_tiles,
        )
        if args.anyres
        else make_naflex_collate(img_proc, pad_id, args.max_num_patches)
    )

    eff_bs = args.batch_size * args.grad_accum
    start_step = global_step
    target_step = min(args.total_steps, start_step + args.stop_after_steps) if args.stop_after_steps > 0 else args.total_steps

    use_indexed = bool(args.index_file)
    val_loader: DataLoader | None = None
    loader_kw: dict = {
        "batch_size": args.batch_size,
        "collate_fn": collate_fn,
        "num_workers": args.num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if args.num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 2

    if use_indexed:
        index_path = Path(args.index_file)
        if not index_path.exists():
            if args.auto_build_index:
                excl = {s.strip() for s in args.exclude_sources.split(",") if s.strip()}
                print(f"[Index] Building deterministic byte-offset index -> {index_path} (exclude={sorted(excl)})", flush=True)
                build_tar_index(shards, index_path, tok, max_text_len=args.max_text_len, exclude_sources=excl)
            else:
                raise FileNotFoundError(f"--index-file not found: {index_path} (pass --auto-build-index to build)")
        ds_idx = TarByteOffsetDataset(Path(args.shard_dir), index_path, tok, max_text_len=args.max_text_len, return_meta=True)
        train_n = len(ds_idx)
        needed_n = max(args.total_steps, target_step) * eff_bs
        if val_samples > 0 and val_samples < len(ds_idx):
            split_perm = np.random.default_rng(args.seed + 99991).permutation(len(ds_idx))
            train_n = len(ds_idx) - val_samples
            train_pool = split_perm[:train_n]
            val_indices = split_perm[train_n:].tolist()
            val_sampler = SliceIndexSampler(val_indices, 0, len(val_indices))
            val_loader = DataLoader(ds_idx, sampler=val_sampler, batch_size=args.batch_size, collate_fn=collate_fn, num_workers=0)
            n_val_srcs = len({int(ds_idx.source_id[i]) for i in val_indices})
            print(f"[Val] Reserved {val_samples} stratified disjoint samples across {n_val_srcs} sources for val_loss every {eval_every} steps", flush=True)
            schedule = train_pool[build_global_schedule(train_n, needed_n, seed=args.seed)]
        else:
            schedule = build_global_schedule(train_n, needed_n, seed=args.seed)
        if use_length_bucket:
            sampler = IntraStepLengthBucketSampler(
                schedule, start_step * eff_bs, target_step * eff_bs, eff_bs, ds_idx.jpg_sz, ds_idx.json_sz
            )
        else:
            sampler = SliceIndexSampler(schedule, start_step * eff_bs, target_step * eff_bs)
        loader = DataLoader(ds_idx, sampler=sampler, **loader_kw)
        print(
            f"[Schedule] Indexed Map-style I.I.D. | train_N={train_n} | slice=[{start_step * eff_bs} : {target_step * eff_bs}] "
            f"| length_bucket={use_length_bucket} | global_tok_norm={use_global_tok_norm}",
            flush=True,
        )
    else:
        ds_stream = ShardedTarDataset(shards, tok, max_text_len=args.max_text_len, shuffle_buf=512, seed=args.seed + global_step, skip_samples=shard_cursor)
        loader = DataLoader(ds_stream, **loader_kw)

    vlm.train()
    if args.stage == "v1":
        vlm.vision.eval()
        vlm.llm.eval()
    opt.zero_grad(set_to_none=True)
    micro, step_loss, step_loss_tok_sum, step_sup_tokens, t0 = 0, 0.0, 0.0, 0, time.perf_counter()
    metrics_path = out_dir / "vlm_metrics.jsonl"
    best_val_loss = float("inf")
    tail_ckpt_paths: list[Path] = []

    win_loss_sum = 0.0
    win_steps = 0
    win_sup_tokens = 0
    win_img_count = 0
    win_anyres_multi = 0
    nan_batches = 0
    consumed_sample_ids: list[int] = []
    win_sample_ids: list[int] = []
    step_losses: list[float] = []

    epoch = 0
    while global_step < target_step:
        if not use_indexed:
            ds_stream.seed = args.seed + global_step + epoch * 100003
            if epoch > 0:
                ds_stream.skip_samples = 0
        epoch += 1

        for batch in loader:
            if args.anyres:
                ids, mask, lbs, anyres_batch, bmeta = batch
                ids = ids.to(device, non_blocking=True)
                mask = mask.to(device, non_blocking=True)
                lbs = lbs.to(device, non_blocking=True)
                with amp_ctx:
                    _, loss = vlm(ids, mask, lbs, anyres_batch=anyres_batch)
            else:
                ids, mask, lbs, pv, pam, ss, has_img, bmeta = batch
                ids, mask, lbs, pv, pam, ss, has_img = [
                    x.to(device, non_blocking=True) for x in (ids, mask, lbs, pv, pam, ss, has_img)
                ]
                with amp_ctx:
                    _, loss = vlm(ids, mask, lbs, pv, pam, ss, has_img)

            if not torch.isfinite(loss):
                nan_batches += 1
                if nan_batches > 5:
                    raise RuntimeError(f"ABORT: {nan_batches} non-finite micro-batch losses detected at step={global_step}")
                continue

            n_sup = max(1, int(bmeta["sup_tokens"]))
            if use_global_tok_norm:
                (loss * float(n_sup)).backward()
                step_loss_tok_sum += float(loss.item()) * float(n_sup)
                step_sup_tokens += n_sup
            else:
                (loss / args.grad_accum).backward()
                step_loss += float(loss.item()) / args.grad_accum
            micro += 1
            win_sup_tokens += int(bmeta["sup_tokens"])
            win_img_count += int(bmeta["img_count"])
            win_anyres_multi += int(bmeta["anyres_multi"])
            for sid in bmeta["sample_ids"]:
                if sid >= 0:
                    consumed_sample_ids.append(sid)
                    if len(win_sample_ids) < 6:
                        win_sample_ids.append(sid)

            if micro % args.grad_accum == 0:
                trainable_params = [p for p in vlm.parameters() if p.requires_grad]
                if use_global_tok_norm:
                    inv_tok = 1.0 / float(max(1, step_sup_tokens))
                    for p in trainable_params:
                        if p.grad is not None:
                            p.grad.mul_(inv_tok)
                    step_loss = step_loss_tok_sum * inv_tok
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
                if not math.isfinite(gnorm):
                    raise RuntimeError(f"ABORT: non-finite grad_norm={gnorm} at step={global_step}")
                m = lr_mult(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * m
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

                step_losses.append(step_loss)
                win_loss_sum += step_loss
                win_steps += 1

                should_log = (global_step % args.log_every == 0) or (global_step >= target_step) or (global_step >= args.total_steps)
                if should_log:
                    avg_loss = win_loss_sum / max(1, win_steps)
                    dt = time.perf_counter() - t0
                    anyres_ratio = round(win_anyres_multi / max(1, win_img_count), 4)
                    avg_sup = round(win_sup_tokens / max(1, win_steps), 1)
                    print(
                        f"step {global_step:5d}/{args.total_steps} | loss {avg_loss:.4f} (last {step_loss:.4f}) "
                        f"| gnorm {gnorm:.2f} | lr {opt.param_groups[0]['lr']:.2e} | sup_tok/step {avg_sup} "
                        f"| anyres {anyres_ratio:.2f} | {dt:.0f}s",
                        flush=True,
                    )
                    append_metric(
                        metrics_path,
                        {
                            "step": global_step,
                            "train_loss": round(avg_loss, 5),
                            "last_step_loss": round(step_loss, 5),
                            "grad_norm": round(gnorm, 4),
                            "lr": opt.param_groups[0]["lr"],
                            "samples_consumed": global_step * eff_bs,
                            "first_sample_ids": win_sample_ids[:4],
                            "sup_tokens_per_step": avg_sup,
                            "anyres_multi_ratio": anyres_ratio,
                            "nan_batches": nan_batches,
                        },
                    )
                    win_loss_sum = 0.0
                    win_steps = 0
                    win_sup_tokens = 0
                    win_img_count = 0
                    win_anyres_multi = 0
                    win_sample_ids = []

                step_loss = 0.0
                step_loss_tok_sum = 0.0
                step_sup_tokens = 0

                if val_loader is not None and (global_step % eval_every == 0 or global_step >= target_step):
                    vloss = evaluate_val_loss(vlm, val_loader, device, amp_ctx, args.anyres)
                    print(f"  [Val] step={global_step} | val_loss={vloss:.4f} (best={min(best_val_loss, vloss):.4f})", flush=True)
                    append_metric(metrics_path, {"step": global_step, "val_loss": round(vloss, 5)})
                    if vloss < best_val_loss:
                        best_val_loss = vloss
                        bv_meta = {
                            "step": global_step, "val_loss": round(vloss, 5),
                            "samples_consumed": global_step * eff_bs,
                            "anyres": args.anyres, "anyres_overlap": anyres_overlap, "anyres_max_tiles": anyres_max_tiles,
                            "single_max_patches": args.max_num_patches, "tile_max_patches": args.tile_max_patches,
                        }
                        bv_payload = vlm.export_checkpoint_payload(args.stage, extra=bv_meta, export_dtype=torch.bfloat16)
                        atomic_save(bv_payload, out_dir / f"best_val_pocket_vl_{args.stage}_bf16.pt")

                if global_step % args.save_every == 0 or global_step >= target_step:
                    cur_shard_cursor = shard_cursor + ((global_step - start_step) * eff_bs) // max(1, len(shards))
                    extra_meta = {
                        "step": global_step,
                        "samples_consumed": global_step * eff_bs,
                        "shard_cursor": cur_shard_cursor,
                        "anyres": args.anyres,
                        "anyres_overlap": anyres_overlap,
                        "anyres_max_tiles": anyres_max_tiles,
                        "single_max_patches": args.max_num_patches,
                        "tile_max_patches": args.tile_max_patches,
                    }
                    best_payload = vlm.export_checkpoint_payload(args.stage, extra=extra_meta, export_dtype=torch.bfloat16)
                    atomic_save(best_payload, out_dir / f"best_pocket_vl_{args.stage}_bf16.pt")
                    if keep_tail_ckpts > 0:
                        tp = out_dir / f"tail_step{global_step:05d}_bf16.pt"
                        atomic_save(best_payload, tp)
                        tail_ckpt_paths.append(tp)
                        while len(tail_ckpt_paths) > keep_tail_ckpts:
                            old_p = tail_ckpt_paths.pop(0)
                            old_p.unlink(missing_ok=True)
                    # Save lossless FP32 master weights + optimizer + RNG state for exact --resume
                    latest_payload = vlm.export_checkpoint_payload(args.stage, extra=extra_meta, export_dtype=torch.float32)
                    latest_payload["optimizer"] = opt.state_dict()
                    latest_payload["torch_rng_state"] = torch.get_rng_state()
                    atomic_save(latest_payload, out_dir / "latest_vlm.pt")

                if global_step >= target_step:
                    break
        if use_indexed:
            # Indexed slice covers exact [start_step * eff_bs : target_step * eff_bs]
            break

    print(f"[DONE] stage={args.stage} | step={global_step} -> {out_dir}", flush=True)
    return {
        "final_step": global_step,
        "step_losses": step_losses,
        "consumed_sample_ids": consumed_sample_ids,
        "nan_batches": nan_batches,
        "vlm": vlm,
        "optimizer": opt,
    }


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    main()
