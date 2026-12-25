#!/usr/bin/env python3
"""0-Cost Model Soup / SWA weight averaging for MNN-Pocket-0.3B-VL checkpoints.

Averages trainable state dicts (`vision_unfrozen`, `projector`, `llm_lora`, `llm`)
across 2+ tail checkpoints in FP32 and exports a clean bfloat16 checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def average_checkpoints(ckpt_paths: list[Path], weights: list[float] | None = None) -> dict:
    assert len(ckpt_paths) >= 2, "Need at least 2 checkpoints for Model Soup"
    if weights is None:
        weights = [1.0 / len(ckpt_paths)] * len(ckpt_paths)
    else:
        assert len(weights) == len(ckpt_paths), "weights length must match ckpts length"
        s = sum(weights)
        weights = [w / s for w in weights]

    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
    base = dict(ckpts[-1])  # Preserve latest metadata
    steps = [c.get("step") for c in ckpts]
    base["model_soup_steps"] = steps
    base["model_soup_weights"] = [round(w, 4) for w in weights]

    for section in ("vision_unfrozen", "projector", "llm_lora", "llm"):
        if section not in ckpts[0] or not isinstance(ckpts[0][section], dict):
            continue
        merged: dict[str, torch.Tensor] = {}
        keys = list(ckpts[0][section].keys())
        for k in keys:
            t0 = ckpts[0][section][k]
            if not torch.is_tensor(t0) or not t0.is_floating_point():
                merged[k] = t0.clone() if torch.is_tensor(t0) else t0
                continue
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for c, w in zip(ckpts, weights):
                acc.add_(c[section][k].float(), alpha=w)
            merged[k] = acc.to(torch.bfloat16)
        base[section] = merged
    return base


def main() -> None:
    p = argparse.ArgumentParser(description="Average tail MNN-Pocket-0.3B-VL checkpoints (Model Soup / SWA)")
    p.add_argument("--ckpts", nargs="+", type=Path, required=True, help="2+ checkpoint .pt files to average")
    p.add_argument("--weights", nargs="*", type=float, default=None, help="Optional relative weights (default: uniform)")
    p.add_argument("--out", type=Path, required=True, help="Output averaged .pt path")
    args = p.parse_args()

    out_ckpt = average_checkpoints(args.ckpts, args.weights or None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, args.out)
    print(f"[ModelSoup] Averaged {len(args.ckpts)} ckpts (steps={out_ckpt['model_soup_steps']}) -> {args.out}")


if __name__ == "__main__":
    main()
