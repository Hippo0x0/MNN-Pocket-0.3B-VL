#!/usr/bin/env python3
"""WebDataset (.tar shard) Builder for MNN-Pocket-0.3B-VL (SigLIP2-NaFlex, 100% Apache-2.0 stack).

Builds 10,000-sample .tar shards with ORIGINAL aspect-ratio JPEGs (downscaled only if max side > 768)
so SigLIP2-Base-Patch16-NaFlex preserves portrait phone screenshots & widescreen terminals without distortion.

Supports:
  --stage v1 : ~550K Modality Alignment (450K EN rich captions + 100K ZH captions)
  --stage v2 : ~500K Multimodal SFT (35% General VQA, 30% Doc/Chart/UI/OCR, 25% ZH VQA/OCR,
               10% Anti-Hallucination) + 125K Clean Pure-Text Replay (no <5 char echoes, no R1 loops)
  --smoke    : Quick 2,000-sample smoke build for end-to-end verification

Designed for 0-CU Colab Free CPU (< 1.5 GB RAM, per-shard resumable, writes directly to Drive or SSD).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import tarfile
import time
from pathlib import Path
from typing import Iterator, Optional

from PIL import Image

CAPTION_PROMPTS_EN = [
    "Describe this image in detail.",
    "What is shown in this image?",
    "Provide a clear and accurate description of this image.",
]
CAPTION_PROMPTS_ZH = [
    "请详细描述这张图片的内容。",
    "这张图片里展示了什么？",
    "请准确概括这张图片中的主要信息。",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build WebDataset shards for MNN-Pocket-0.3B-VL")
    p.add_argument("--stage", type=str, choices=["v1", "v2", "v3"], required=True)
    p.add_argument("--out-dir", type=str, required=True, help="Output dir for .tar shards")
    p.add_argument("--shard-size", type=int, default=10_000, help="Samples per .tar shard")
    p.add_argument("--max-side", type=int, default=768, help="Max image side (preserves native aspect ratio; use 1536 for v3)")
    p.add_argument("--jpeg-quality", type=int, default=88)
    p.add_argument("--scale", type=float, default=1.0, help="Scale factor (e.g. 0.5 for 500K tier, 1.0 for 1.05M tier)")
    p.add_argument("--start-shard", type=int, default=0, help="Resume shard index (when prior shards moved to Drive)")
    p.add_argument("--skip-samples", type=int, default=0, help="Skip first N already-written samples on resume")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Build 2,000-sample smoke shards")
    return p.parse_args()


def encode_jpeg_preserve_aspect(img_obj, max_side: int = 768, quality: int = 88) -> Optional[bytes]:
    try:
        if isinstance(img_obj, bytes):
            im = Image.open(io.BytesIO(img_obj))
        elif isinstance(img_obj, dict) and img_obj.get("bytes"):
            im = Image.open(io.BytesIO(img_obj["bytes"]))
        elif isinstance(img_obj, Image.Image):
            im = img_obj
        else:
            return None
        im = im.convert("RGB")
        w, h = im.size
        if w < 16 or h < 16:
            return None
        if max(w, h) > max_side:
            ratio = max_side / float(max(w, h))
            im = im.resize((max(16, int(round(w * ratio))), max(16, int(round(h * ratio)))), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=False)
        return buf.getvalue()
    except Exception:
        return None


def clean_text(s: str) -> str:
    return (s or "").replace("<image>\n", "").replace("<image>", "").strip()


def normalize_conversations(
    convs: list[dict],
    min_asst_chars: int = 2,
    default_user_prompts: Optional[list[str]] = None,
    rng: Optional[random.Random] = None,
) -> Optional[list[dict]]:
    msgs: list[dict] = []
    for turn in convs:
        role_raw = (turn.get("from") or turn.get("role") or "").lower()
        val = clean_text(turn.get("value") or turn.get("content") or "")
        if "<think>" in val:
            continue
        if role_raw in ("human", "user"):
            if not val:
                if default_user_prompts:
                    val = (rng.choice(default_user_prompts) if rng else default_user_prompts[0])
                else:
                    continue
            msgs.append({"role": "user", "content": val})
        elif role_raw in ("gpt", "assistant"):
            if len(val) < min_asst_chars:
                return None
            msgs.append({"role": "assistant", "content": val})
    if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[-1]["role"] != "assistant":
        return None
    return msgs


class ShardWriter:
    """Streams samples into fixed-size .tar shards with atomic rename & resume support."""

    def __init__(self, out_dir: Path, prefix: str, shard_size: int = 10_000, start_shard: int = 0) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_size = shard_size
        self.shard_idx = start_shard
        self.in_shard = 0
        self.total = start_shard * shard_size
        self._tar: Optional[tarfile.TarFile] = None
        self._tmp_path: Optional[Path] = None
        self._final_path: Optional[Path] = None
        # Resume from existing completed shards
        existing = sorted(self.out_dir.glob(f"{prefix}_*.tar"))
        if existing and start_shard == 0:
            self.shard_idx = len(existing)
            self.total = self.shard_idx * shard_size
            print(f"[Resume] Found {len(existing)} existing shards, starting at shard {self.shard_idx}", flush=True)
        elif start_shard > 0:
            print(f"[Resume] Starting at shard {self.shard_idx} (total offset={self.total:,})", flush=True)

    def _open_next(self) -> None:
        self._final_path = self.out_dir / f"{self.prefix}_{self.shard_idx:05d}.tar"
        self._tmp_path = self.out_dir / f".{self.prefix}_{self.shard_idx:05d}.tar.tmp"
        self._tar = tarfile.open(self._tmp_path, "w")
        self.in_shard = 0

    def _close_cur(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None
            if self._tmp_path and self._final_path:
                self._tmp_path.replace(self._final_path)
                print(f"[Shard] Saved {self._final_path.name} ({self.in_shard} samples, total={self.total:,})", flush=True)
            self.shard_idx += 1
            self.in_shard = 0

    def write(self, meta: dict, jpg_bytes: Optional[bytes]) -> None:
        if self._tar is None:
            self._open_next()
        key = f"{self.total:08d}"
        if jpg_bytes is not None:
            ti = tarfile.TarInfo(name=f"{key}.jpg")
            ti.size = len(jpg_bytes)
            self._tar.addfile(ti, io.BytesIO(jpg_bytes))
        js = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        tj = tarfile.TarInfo(name=f"{key}.json")
        tj.size = len(js)
        self._tar.addfile(tj, io.BytesIO(js))
        self.in_shard += 1
        self.total += 1
        if self.total % 2000 == 0:
            print(f"[Progress] {self.prefix}: {self.total:,} samples written (shard {self.shard_idx})", flush=True)
        if self.in_shard >= self.shard_size:
            self._close_cur()

    def close(self) -> None:
        if self.in_shard > 0:
            self._close_cur()


def stream_llava_recap(limit: int, max_side: int, quality: int, rng: random.Random, skip: int = 0) -> Iterator[tuple[dict, bytes]]:
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/LLaVA-ReCap-558K", split="train", streaming=True)
    if skip > 0:
        print(f"[FastSkip] LLaVA-ReCap-558K skipping {skip:,} rows via ds.skip()...", flush=True)
        ds = ds.skip(skip)
    n = 0
    for row in ds:
        if n >= limit:
            break
        jpg = encode_jpeg_preserve_aspect(row.get("image"), max_side, quality)
        if not jpg:
            continue
        convs = row.get("conversations") or []
        msgs = normalize_conversations(convs, min_asst_chars=12, default_user_prompts=CAPTION_PROMPTS_EN, rng=rng)
        if not msgs:
            continue
        n += 1
        yield {"messages": msgs, "category": "en_recap", "has_image": True}, jpg


def stream_docmatix(limit: int, max_side: int, quality: int) -> Iterator[tuple[dict, bytes]]:
    """Stream single-page dense PDF QA from HuggingFaceM4/Docmatix at high resolution."""
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceM4/Docmatix", "images", split="train", streaming=True)
    except Exception as e:
        print(f"[Warn] Skip Docmatix: {e}", flush=True)
        return
    n = 0
    for row in ds:
        if n >= limit:
            break
        imgs = row.get("images") or []
        texts = row.get("texts") or []
        if len(imgs) != 1 or not texts:
            continue
        jpg = encode_jpeg_preserve_aspect(imgs[0], max_side, quality)
        if not jpg:
            continue
        msgs = []
        for t in texts[:3]:
            u, a = clean_text(t.get("user", "")), clean_text(t.get("assistant", ""))
            if u and a and len(a) >= 1 and "<think>" not in a:
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
        if len(msgs) < 2:
            continue
        n += 1
        yield {"messages": msgs, "category": "docmatix_pdf", "has_image": True}, jpg


def stream_cauldron(subset: str, limit: int, category: str, max_side: int, quality: int) -> Iterator[tuple[dict, bytes]]:
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceM4/the_cauldron", subset, split="train", streaming=True)
    except Exception as e:
        print(f"[Warn] Skip cauldron/{subset}: {e}", flush=True)
        return
    n = 0
    for row in ds:
        if n >= limit:
            break
        imgs = row.get("images")
        texts = row.get("texts")
        if not imgs or not texts:
            continue
        jpg = encode_jpeg_preserve_aspect(imgs[0], max_side, quality)
        if not jpg:
            continue
        msgs = []
        for t in texts[:3]:
            u, a = clean_text(t.get("user", "")), clean_text(t.get("assistant", ""))
            if u and a:
                msgs.append({"role": "user", "content": u})
                msgs.append({"role": "assistant", "content": a})
        if len(msgs) < 2:
            continue
        n += 1
        yield {"messages": msgs, "category": f"{category}:{subset}", "has_image": True}, jpg


def stream_onevision(subset: str, limit: int, category: str, max_side: int, quality: int) -> Iterator[tuple[dict, bytes]]:
    from datasets import load_dataset
    try:
        ds = load_dataset("lmms-lab/LLaVA-OneVision-Data", subset, split="train", streaming=True)
    except Exception as e:
        print(f"[Warn] Skip LLaVA-OneVision/{subset}: {e}", flush=True)
        return
    n = 0
    for row in ds:
        if n >= limit:
            break
        jpg = encode_jpeg_preserve_aspect(row.get("image"), max_side, quality)
        if not jpg:
            continue
        msgs = normalize_conversations(row.get("conversations") or [], min_asst_chars=2, default_user_prompts=CAPTION_PROMPTS_EN)
        if not msgs:
            continue
        n += 1
        yield {"messages": msgs, "category": f"{category}:{subset}", "has_image": True}, jpg


def stream_zh_llava(limit: int, max_side: int, quality: int) -> Iterator[tuple[dict, bytes]]:
    from datasets import load_dataset
    try:
        ds = load_dataset("BUAADreamer/llava-en-zh-300k", "zh", split="train", streaming=True)
    except Exception as e:
        print(f"[Warn] Skip BUAADreamer/llava-en-zh-300k: {e}", flush=True)
        return
    n = 0
    for row in ds:
        if n >= limit:
            break
        imgs = row.get("images") or ([row["image"]] if row.get("image") is not None else [])
        if not imgs:
            continue
        jpg = encode_jpeg_preserve_aspect(imgs[0], max_side, quality)
        if not jpg:
            continue
        msgs = normalize_conversations(row.get("messages") or row.get("conversations") or [], min_asst_chars=4, default_user_prompts=CAPTION_PROMPTS_ZH)
        if not msgs:
            continue
        n += 1
        yield {"messages": msgs, "category": "zh_vqa", "has_image": True}, jpg


def stream_clean_text_replay(limit: int) -> Iterator[tuple[dict, None]]:
    """Clean bilingual pure-text replay (filters < 5 char echoes & R1 <think> monologues)."""
    from datasets import load_dataset
    half = limit // 2
    # EN: SmolTalk
    n = 0
    try:
        ds_en = load_dataset("HuggingFaceTB/smoltalk", "all", split="train", streaming=True)
        for row in ds_en:
            if n >= half:
                break
            msgs = normalize_conversations(row.get("messages") or [], min_asst_chars=8)
            if not msgs or len(msgs) > 6:
                continue
            n += 1
            yield {"messages": msgs, "category": "text_replay_en", "has_image": False}, None
    except Exception as e:
        print(f"[Warn] SmolTalk skipped: {e}", flush=True)
    # ZH: Belle 0.5M
    m = 0
    try:
        ds_zh = load_dataset("BelleGroup/train_0.5M_CN", split="train", streaming=True)
        for row in ds_zh:
            if m >= (limit - n):
                break
            u = clean_text(row.get("instruction", "") + ("\n" + row.get("input", "") if row.get("input") else ""))
            a = clean_text(row.get("output", ""))
            if len(u) < 4 or len(a) < 8 or "<think>" in a:
                continue
            m += 1
            yield {
                "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                "category": "text_replay_zh",
                "has_image": False,
            }, None
    except Exception as e:
        print(f"[Warn] Belle skipped: {e}", flush=True)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    scale = 0.004 if args.smoke else args.scale
    shard_size = 500 if args.smoke else args.shard_size
    out_dir = Path(args.out_dir)
    writer = ShardWriter(out_dir, prefix=args.stage, shard_size=shard_size, start_shard=args.start_shard)
    t0 = time.perf_counter()

    def s(n: int) -> int:
        return max(50 if args.smoke else 1000, int(round(n * scale)))

    if args.stage == "v1":
        en_target = s(450_000)
        en_skip = min(args.skip_samples, en_target)
        zh_skip = max(0, args.skip_samples - en_target)
        sources = []
        if en_skip < en_target:
            sources.append(("LLaVA-ReCap-558K (EN)", stream_llava_recap(en_target - en_skip, args.max_side, args.jpeg_quality, rng, skip=en_skip)))
        sources.append(("LLaVA-EN-ZH-300K (ZH)", stream_zh_llava(s(100_000), args.max_side, args.jpeg_quality)))
        args.skip_samples = zh_skip
    elif args.stage == "v3":
        # High-Res (~1536px) Doc / Chart / Scene-Text / Handwriting OCR specialization (~234K)
        sources = [
            ("Docmatix/single_page_pdf", stream_docmatix(s(60_000), args.max_side, args.jpeg_quality)),
            ("Cauldron/docvqa_hr", stream_cauldron("docvqa", s(39_000), "ocr_doc_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/infographicvqa_hr", stream_cauldron("infographicvqa", s(24_000), "ocr_doc_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/chartqa_hr", stream_cauldron("chartqa", s(18_000), "ocr_chart_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/plotqa_hr", stream_cauldron("plotqa", s(25_000), "ocr_chart_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/dvqa_hr", stream_cauldron("dvqa", s(20_000), "ocr_chart_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/textvqa_hr", stream_cauldron("textvqa", s(22_000), "ocr_textvqa_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/rendered_text", stream_cauldron("rendered_text", s(10_000), "ocr_synth_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/iam_handwriting", stream_cauldron("iam", s(6_000), "ocr_handwriting_hr", args.max_side, args.jpeg_quality)),
            ("Cauldron/vistext", stream_cauldron("vistext", s(10_000), "ocr_chart_hr", args.max_side, args.jpeg_quality)),
        ]
    else:
        sources = [
            # 35% General VQA & Detailed Caption (~175K)
            ("OV/sharegpt4v_llava", stream_onevision("sharegpt4v(llava)", s(65_000), "general_vqa", args.max_side, args.jpeg_quality)),
            ("OV/allava_vflan4v", stream_onevision("allava_instruct_vflan4v", s(55_000), "general_vqa", args.max_side, args.jpeg_quality)),
            ("Cauldron/localized_narratives", stream_cauldron("localized_narratives", s(35_000), "general_cap", args.max_side, args.jpeg_quality)),
            ("Cauldron/tallyqa", stream_cauldron("tallyqa", s(20_000), "general_vqa", args.max_side, args.jpeg_quality)),
            # 30% Doc / Chart / UI Screenshot / OCR (~150K)
            ("Cauldron/docvqa", stream_cauldron("docvqa", s(30_000), "ocr_doc", args.max_side, args.jpeg_quality)),
            ("Cauldron/chartqa", stream_cauldron("chartqa", s(25_000), "ocr_chart", args.max_side, args.jpeg_quality)),
            ("Cauldron/infographicvqa", stream_cauldron("infographicvqa", s(15_000), "ocr_doc", args.max_side, args.jpeg_quality)),
            ("Cauldron/ocrvqa", stream_cauldron("ocrvqa", s(25_000), "ocr", args.max_side, args.jpeg_quality)),
            ("Cauldron/ai2d", stream_cauldron("ai2d", s(15_000), "ocr_chart", args.max_side, args.jpeg_quality)),
            ("Cauldron/screen2words", stream_cauldron("screen2words", s(15_000), "ui_screen", args.max_side, args.jpeg_quality)),
            ("Cauldron/textcaps", stream_cauldron("textcaps", s(25_000), "ocr", args.max_side, args.jpeg_quality)),
            # 25% Chinese Multimodal & OCR (~125K)
            ("ZH/llava-en-zh-300k", stream_zh_llava(s(100_000), args.max_side, args.jpeg_quality)),
            ("OV/llavar_gpt4_20k", stream_onevision("llavar_gpt4_20k", s(25_000), "ocr_rich", args.max_side, args.jpeg_quality)),
            # 10% Anti-Hallucination & Grounding (~50K)
            ("Cauldron/lrv_chart", stream_cauldron("lrv_chart", s(25_000), "anti_halluc", args.max_side, args.jpeg_quality)),
            ("Cauldron/vsr", stream_cauldron("vsr", s(25_000), "anti_halluc", args.max_side, args.jpeg_quality)),
            # 20% Clean Pure-Text Replay (~125K)
            ("CleanTextReplay", stream_clean_text_replay(s(125_000))),
        ]

    import gc
    remaining_skip = max(0, args.skip_samples)
    for name, gen in sources:
        cnt = 0
        for meta, jpg in gen:
            if remaining_skip > 0:
                remaining_skip -= 1
                continue
            writer.write(meta, jpg)
            cnt += 1
        print(f"[Source Done] {name}: {cnt:,} samples ({time.perf_counter() - t0:.0f}s)", flush=True)
        gc.collect()

    writer.close()
    print(f"[ALL DONE] stage={args.stage} | total={writer.total:,} samples -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
