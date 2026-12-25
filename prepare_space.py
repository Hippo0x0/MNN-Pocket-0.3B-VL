#!/usr/bin/env python3
"""Prepare a self-contained Spaces folder; never uploads or overwrites a folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPACE_CARD = """---
title: MNN-Pocket-0.3B-VL (v1.0)
emoji: 👁
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.1
python_version: '3.11'
app_file: app.py
pinned: false
license: apache-2.0
---

# MNN-Pocket-0.3B-VL (`v1.0`)

Bilingual (ZH/EN) on-device Vision-Language adaptation of `taobao-mnn/MNN-Pocket-0.3B` (`310M` 100% frozen + `14.34M` LoRA `r=32`) paired with `google/siglip2-base-patch16-naflex` (`85.84M`).
Supports single-image bilingual QA, OCR, tables, receipts, terminal logs, and zero-degradation pure-text switching with the visual LoRA disabled (`0.00%` text forgetting).
Each request is independent. Ultra-dense A4 documents, multi-step chart arithmetic, and multi-image reasoning remain limited at `0.3B` (`2x2` Pixel Shuffle). This demo runs on the Space server; its speed is not a measurement of mobile MNN performance.

The bundled `model.safetensors` (`198 MB`) contains vision/projector/LoRA weights, not the language base. On first inference, the app downloads `taobao-mnn/MNN-Pocket-0.3B` and `google/siglip2-base-patch16-naflex` config.
Set `GRADIO_SERVER_NAME=0.0.0.0` in the Space variables. CPU is supported; CUDA is selected automatically when available.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Unmerged model.safetensors with LoRA adapters")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="New, non-existent output directory")
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
        parser.error("checkpoint must be an existing .safetensors file")
    from safetensors import safe_open
    with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if int(meta.get("llm_lora_r", "0")) <= 0:
            parser.error("use unmerged LoRA weights; merged weights cannot switch to the base")
    files = ["app.py", "chat_vlm.py", "vlm_model.py", "anyres_tiling.py"]
    assets = [
        "demo_camera_dakota.jpg",
        "demo_baseball_22.jpg",
        "demo_v11_formula_latex.jpg",
        "demo_v11_terminal_log.jpg",
        "demo_v11_zh_table.jpg",
        "demo_v11_artistic_text.jpg",
        "demo_v11_blurry_waybill.jpg",
        "demo_v11_receipt_kie.jpg",
    ]
    for path in [*(HERE / f for f in files), *(HERE / "demo_cases" / f for f in assets),
                 HERE / "requirements-demo.txt"]:
        if not path.is_file():
            parser.error(f"missing source: {path}")
    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in files:
        shutil.copy2(HERE / name, out / name)
    (out / "demo_cases").mkdir()
    for name in assets:
        shutil.copy2(HERE / "demo_cases" / name, out / "demo_cases" / name)
    shutil.copy2(checkpoint, out / "model.safetensors")
    shutil.copy2(HERE / "requirements-demo.txt", out / "requirements.txt")
    (out / "README.md").write_text(SPACE_CARD, encoding="utf-8")
    (out / ".gitattributes").write_text("*.safetensors filter=lfs diff=lfs merge=lfs -text\n")
    manifest = {}
    for path in sorted(out.rglob("*")):
        if path.is_file():
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            manifest[str(path.relative_to(out))] = {"bytes": path.stat().st_size, "sha256": digest}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(manifest)} files in {out}. No upload performed.")


if __name__ == "__main__":
    main()
