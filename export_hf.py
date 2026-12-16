#!/usr/bin/env python3
"""Export MNN-Pocket-0.3B-VL checkpoints to a clean HuggingFace release directory (.safetensors)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_pt_to_safetensors(
    pt_path: Path,
    out_path: Path,
    version: str,
    merge_lora: bool = False,
) -> dict:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    tensors: dict[str, torch.Tensor] = {}
    for k, v in ckpt["projector"].items():
        tensors[f"projector.{k}"] = v.contiguous()

    lora_r = int(ckpt.get("llm_lora_r", 0) or 0)
    lora_alpha = float(ckpt.get("llm_lora_alpha", 32.0) or 32.0)
    exported_lora_r = 0

    if "llm_lora" in ckpt and lora_r > 0:
        if merge_lora:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from vlm_model import Pocket03BVLM

            llm_id = str(ckpt.get("llm_model_id", "taobao-mnn/MNN-Pocket-0.3B"))
            vis_id = str(ckpt.get("vision_model_id", "google/siglip2-base-patch16-naflex"))
            vlm = Pocket03BVLM(
                llm_model_id=llm_id,
                vision_model_id=vis_id,
                torch_dtype=torch.bfloat16,
                use_image_newline=bool(ckpt.get("use_image_newline", False)),
                llm_lora_r=lora_r,
                llm_lora_alpha=lora_alpha,
            )
            missing_l, unexp_l = vlm.load_lora_state_dict(ckpt["llm_lora"])
            assert not missing_l and not unexp_l, f"LoRA merge export mismatch: {missing_l}, {unexp_l}"
            vlm.merge_lora_weights()
            seen_ptrs: dict[int, str] = {}
            for k, v in vlm.llm.state_dict().items():
                vb = v.detach().to(torch.bfloat16).cpu()
                ptr = vb.data_ptr()
                tensors[f"llm.{k}"] = vb.clone().contiguous() if ptr in seen_ptrs else vb.contiguous()
                seen_ptrs[ptr] = k
        else:
            for k, v in ckpt["llm_lora"].items():
                tensors[f"llm_lora.{k}"] = v.contiguous()
            exported_lora_r = lora_r
    elif "llm" in ckpt:
        # Handle tied lm_head / embed_tokens cleanly for safetensors (avoid shared-storage error)
        seen_ptrs: dict[int, str] = {}
        for k, v in ckpt["llm"].items():
            ptr = v.data_ptr()
            if ptr in seen_ptrs:
                tensors[f"llm.{k}"] = v.clone().contiguous()
            else:
                seen_ptrs[ptr] = k
                tensors[f"llm.{k}"] = v.contiguous()
    if "vision_unfrozen" in ckpt:
        for k, v in ckpt["vision_unfrozen"].items():
            tensors[f"vision.{k}"] = v.contiguous()

    meta = {
        "format": "pt",
        "version": version,
        "stage": str(ckpt.get("stage", "v2")),
        "step": str(ckpt.get("step", "")),
        "llm_model_id": str(ckpt.get("llm_model_id", "taobao-mnn/MNN-Pocket-0.3B")),
        "vision_model_id": str(ckpt.get("vision_model_id", "google/siglip2-base-patch16-naflex")),
        "scale_factor": str(ckpt.get("scale_factor", 2)),
        "use_image_newline": str(bool(ckpt.get("use_image_newline", "image_newline" in ckpt.get("projector", {})))),
        "anyres": str(bool(ckpt.get("anyres", False))),
        "single_max_patches": str(ckpt.get("single_max_patches", 576)),
        "llm_lora_r": str(exported_lora_r),
        "llm_lora_alpha": str(lora_alpha if exported_lora_r > 0 else 0),
        "lora_merged": str(bool(merge_lora and lora_r > 0)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata=meta)
    os.chmod(out_path, 0o644)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {len(tensors)} tensors (lora_r={exported_lora_r}, merged={merge_lora and lora_r > 0}) -> {out_path} ({size_mb:.2f} MB)")
    return meta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v2-ckpt", type=Path, default=Path("checkpoints/v2/best_pocket_vl_v2_bf16.pt"))
    p.add_argument("--v1-ckpt", type=Path, default=Path("checkpoints/v1/best_pocket_vl_v1_bf16.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints/hf_release_v1.0"))
    p.add_argument("--version", type=str, default="1.0.0")
    p.add_argument("--merge-lora", action="store_true", help="Also export a single-file merged LLM safetensors for MNN/HF")
    args = p.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    meta = export_pt_to_safetensors(args.v2_ckpt, out / "model.safetensors", args.version, merge_lora=False)
    if args.merge_lora and int(meta.get("llm_lora_r", "0")) > 0:
        export_pt_to_safetensors(args.v2_ckpt, out / "model_merged.safetensors", args.version, merge_lora=True)
    if args.v1_ckpt.exists():
        export_pt_to_safetensors(args.v1_ckpt, out / "projector_v1" / "projector_v1_bf16.safetensors", args.version)

    cfg = {
        "model_type": "mnn_pocket_03b_vl",
        "version": args.version,
        "architectures": ["Pocket03BVLM"],
        "vision_model_id": meta["vision_model_id"],
        "llm_model_id": meta["llm_model_id"],
        "projector_type": "naflex_pixel_shuffle_mlp_rmsnorm",
        "scale_factor": int(meta["scale_factor"]),
        "max_num_patches_train": int(meta["single_max_patches"]),
        "use_image_newline": meta["use_image_newline"].lower() == "true",
        "anyres": meta["anyres"].lower() == "true",
        "llm_lora_r": int(meta["llm_lora_r"]),
        "llm_lora_alpha": float(meta["llm_lora_alpha"]),
        "dtype": "bfloat16",
        "stage": meta["stage"],
        "step": int(meta["step"]) if meta["step"].isdigit() else meta["step"],
        "license": "apache-2.0",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    src_dir = Path(__file__).resolve().parent
    for fname in ["anyres_tiling.py", "vlm_model.py", "chat_vlm.py", "eval_benchmark.py", "eval_llm_retention.py"]:
        shutil.copy2(src_dir / fname, out / fname)
    demo_src = src_dir / "demo_cases"
    if demo_src.is_dir():
        shutil.copytree(demo_src, out / "demo_cases", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    print(f"Prepared HF release directory -> {out}")


if __name__ == "__main__":
    main()
