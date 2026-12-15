#!/usr/bin/env python3
"""One-click live showcase for MNN-Pocket-0.3B-VL-LoRA (Mac MPS / CUDA / CPU).

Demonstrates 4 core differentiators in ~20 seconds offline:
  1. Fine-grained scene OCR (primary brand + secondary small print) & bilingual attribute QA
  2. Real action/sports recognition + angled jersey number reading
  3. Zero-hallucination refusal when asked about nonexistent objects/screens
  4. Instant 0.00%-degradation LoRA-OFF switching for pure-text multi-step logic & math
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from chat_vlm import generate_reply, load_pocket_vlm, pick_device  # noqa: E402


SHOWCASE = [
    (
        "Case 1 · 细粒度双层英文微距读字 + 中文问答 + 诱导抗幻觉拒答（曾是 v0.1 误读为 DOKA 的经典难例）",
        HERE / "demo_camera_dakota.jpg",
        [
            "What brand is written on the top-left of this camera?",
            "What type of camera does the white text under the brand say it is?",
            "这台相机机身主体是什么颜色的？",
            "请问相机背面液晶屏上显示的剩余电量是多少？如果图中看不到请明确说明。",
        ],
    ),
    (
        "Case 2 · 动态运动姿态识别 + 倾斜球衣号码读取 + 不存在背景拒答（中英双语）",
        HERE / "demo_baseball_22.jpg",
        [
            "图中这名运动员正在做什么运动？",
            "他球衣背面的号码是多少？",
            "What is the jersey number of the baseball player, and what is he doing?",
            "请问看台上的观众席横幅写了什么字？如果图中没有观众席请直接说明。",
        ],
    ),
    (
        "Case 3 · 同会话无图自动关闭 LoRA（set_lora_enabled(False) = 100% 原版底座零损推理）",
        None,
        [
            "计算：(17 + 28) × 3 - 15 等于多少？请写出分步过程。",
            "所有猫都会爬树，咪咪是一只猫，但咪咪不会游泳。请问咪咪会爬树吗？为什么？",
        ],
    ),
]


def main() -> None:
    _default_ckpt = (
        ROOT / "model.safetensors"
        if (ROOT / "model.safetensors").exists()
        else ROOT / "checkpoints/v1_0_lora/best_pocket_vl_v1_0_lora_step4610_bf16.pt"
    )
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=_default_ckpt)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    vlm, tok, img_proc = load_pocket_vlm(args.ckpt, device)

    for title, img_path, questions in SHOWCASE:
        print(f"\n{'=' * 78}\n{title}\nImage: {img_path.name if img_path else '[None -> LoRA OFF Pure-Text Mode]'}\n{'=' * 78}")
        for q in questions:
            ans, ntok, tps = generate_reply(vlm, tok, img_proc, q, img_path, device, max_num_patches=1024, max_new_tokens=180)
            print(f"\n[User]      {q}\n[Pocket-VL] {ans}  ({ntok} tok | {tps:.1f} tok/s)")


if __name__ == "__main__":
    main()
