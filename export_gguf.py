#!/usr/bin/env python3
"""Export MNN-Pocket-0.3B-VL to llama.cpp GGUF (merged LLM + pocketvl mmproj).

Usage:
  python3 export_gguf.py \
    --ckpt /tmp/pocket-vl-build/model.safetensors \
    --llama-cpp ~/Code/Github/llama.cpp \
    --out-dir /tmp/pocket-vl-build/gguf \
    --llm-quant Q4_1 \
    --mmproj-quant Q8_0
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file as save_safetensors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_vlm import load_pocket_vlm  # noqa: E402
from vlm_model import LoRALinear  # noqa: E402


def export_mmproj_gguf(
    vlm: torch.nn.Module,
    out_path: Path,
    llama_cpp_dir: Path,
    *,
    quant: str = "F16",
    image_min_pixels: int = 65_536,
    image_max_pixels: int = 262_144,
) -> None:
    gguf_py = llama_cpp_dir / "gguf-py"
    if str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    import gguf  # type: ignore

    quant_upper = quant.upper()
    use_q8 = quant_upper == "Q8_0"

    vcore = getattr(vlm.vision, "vision_model", vlm.vision)
    vcfg = vcore.config
    emb = vcore.embeddings
    proj = vlm.projector

    vis_dim = int(vcfg.hidden_size)
    ff_dim = int(vcfg.intermediate_size)
    n_layers = int(vcfg.num_hidden_layers)
    n_heads = int(vcfg.num_attention_heads)
    patch_size = int(vcfg.patch_size)
    eps = float(getattr(vcfg, "layer_norm_eps", 1e-6))
    pos_grid_side = int(emb.position_embedding_size)
    llm_dim = int(vlm.llm.config.hidden_size)
    scale_factor = int(proj.scale_factor)

    writer = gguf.GGUFWriter(str(out_path), arch="clip")
    writer.add_name("MNN-Pocket-0.3B-VL")
    writer.add_description("MNN-Pocket-0.3B-VL SigLIP2-NaFlex + NaFlexPixelShuffleProjector")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if use_q8 else gguf.LlamaFileType.MOSTLY_F16)

    writer.add_bool("clip.has_vision_encoder", True)
    writer.add_bool("clip.has_audio_encoder", False)
    writer.add_string("clip.projector_type", "pocketvl")
    writer.add_bool("clip.use_gelu", True)

    writer.add_uint32("clip.vision.image_size", pos_grid_side * patch_size)
    writer.add_uint32("clip.vision.patch_size", patch_size)
    writer.add_uint32("clip.vision.embedding_length", vis_dim)
    writer.add_uint32("clip.vision.feed_forward_length", ff_dim)
    writer.add_uint32("clip.vision.block_count", n_layers)
    writer.add_uint32("clip.vision.attention.head_count", n_heads)
    writer.add_float32("clip.vision.attention.layer_norm_epsilon", eps)
    writer.add_uint32("clip.vision.projection_dim", llm_dim)
    writer.add_uint32("clip.vision.projector.scale_factor", scale_factor)
    writer.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    writer.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
    writer.add_uint32("clip.vision.image_min_pixels", int(image_min_pixels))
    writer.add_uint32("clip.vision.image_max_pixels", int(image_max_pixels))

    def add_weight(name: str, tensor: torch.Tensor, *, force_f16: bool = False) -> None:
        if use_q8 and not force_f16 and tensor.ndim == 2 and tensor.shape[-1] % 32 == 0:
            arr_f32 = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
            arr_q = gguf.quants.quantize(arr_f32, gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(name, arr_q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            arr = tensor.detach().cpu().to(torch.float16).contiguous().numpy()
            writer.add_tensor(name, arr)

    def add_f32(name: str, tensor: torch.Tensor) -> None:
        arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
        writer.add_tensor(name, arr)

    # Patch embedding: Linear (vis_dim, patch_size*patch_size*3) -> Conv2d (vis_dim, 3, patch_size, patch_size)
    patch_w = emb.patch_embedding.weight.detach().float()
    if patch_w.ndim == 2:
        patch_w = patch_w.view(vis_dim, patch_size, patch_size, 3).permute(0, 3, 1, 2).contiguous()
    add_weight("v.patch_embd.weight", patch_w, force_f16=True)
    if emb.patch_embedding.bias is not None:
        add_f32("v.patch_embd.bias", emb.patch_embedding.bias)

    # Learned 2D positional embedding: (pos_grid_side * pos_grid_side, vis_dim)
    add_f32("v.position_embd.weight", emb.position_embedding.weight)

    # SigLIP2 ViT encoder blocks
    for i, layer in enumerate(vcore.encoder.layers):
        add_f32(f"v.blk.{i}.ln1.weight", layer.layer_norm1.weight)
        add_f32(f"v.blk.{i}.ln1.bias", layer.layer_norm1.bias)

        add_weight(f"v.blk.{i}.attn_q.weight", layer.self_attn.q_proj.weight)
        add_f32(f"v.blk.{i}.attn_q.bias", layer.self_attn.q_proj.bias)
        add_weight(f"v.blk.{i}.attn_k.weight", layer.self_attn.k_proj.weight)
        add_f32(f"v.blk.{i}.attn_k.bias", layer.self_attn.k_proj.bias)
        add_weight(f"v.blk.{i}.attn_v.weight", layer.self_attn.v_proj.weight)
        add_f32(f"v.blk.{i}.attn_v.bias", layer.self_attn.v_proj.bias)
        add_weight(f"v.blk.{i}.attn_out.weight", layer.self_attn.out_proj.weight)
        add_f32(f"v.blk.{i}.attn_out.bias", layer.self_attn.out_proj.bias)

        add_f32(f"v.blk.{i}.ln2.weight", layer.layer_norm2.weight)
        add_f32(f"v.blk.{i}.ln2.bias", layer.layer_norm2.bias)

        add_weight(f"v.blk.{i}.ffn_up.weight", layer.mlp.fc1.weight)
        add_f32(f"v.blk.{i}.ffn_up.bias", layer.mlp.fc1.bias)
        add_weight(f"v.blk.{i}.ffn_down.weight", layer.mlp.fc2.weight)
        add_f32(f"v.blk.{i}.ffn_down.bias", layer.mlp.fc2.bias)

    # Post-LayerNorm
    add_f32("v.post_ln.weight", vcore.post_layernorm.weight)
    add_f32("v.post_ln.bias", vcore.post_layernorm.bias)

    # NaFlexPixelShuffleProjector: fc1 -> GELU(erf) -> fc2 -> RMSNorm -> optional image_newline
    add_weight("mm.1.weight", proj.fc1.weight)
    add_f32("mm.1.bias", proj.fc1.bias)
    add_weight("mm.2.weight", proj.fc2.weight)
    add_f32("mm.2.bias", proj.fc2.bias)
    add_f32("mm.soft_emb_norm.weight", proj.norm.weight)
    if proj.use_image_newline and proj.image_newline is not None:
        add_f32("v.image_newline", proj.image_newline)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[export_gguf] Wrote mmproj {quant_upper}: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


def export_lora_gguf(
    vlm: torch.nn.Module,
    base_hf_dir: Path,
    out_path: Path,
    llama_cpp_dir: Path,
    *,
    outtype: str = "f16",
) -> int:
    """Export unmerged LoRALinear weights as a standalone llama.cpp LoRA GGUF."""
    peft_dir = out_path.parent / "lora_peft"
    peft_dir.mkdir(parents=True, exist_ok=True)

    peft_tensors: dict[str, torch.Tensor] = {}
    target_modules: set[str] = set()
    lora_count = 0
    for mod_name, mod in vlm.llm.named_modules():
        if isinstance(mod, LoRALinear):
            prefix = f"base_model.model.{mod_name}"
            peft_tensors[f"{prefix}.lora_A.weight"] = mod.lora_A.detach().cpu().to(torch.float16).contiguous()
            peft_tensors[f"{prefix}.lora_B.weight"] = mod.lora_B.detach().cpu().to(torch.float16).contiguous()
            target_modules.add(mod_name.rsplit(".", 1)[-1])
            lora_count += 1

    if lora_count == 0:
        raise RuntimeError("No LoRALinear layers found in vlm.llm; cannot export standalone LoRA GGUF")

    save_safetensors(peft_tensors, str(peft_dir / "adapter_model.safetensors"))
    adapter_cfg = {
        "peft_type": "LORA",
        "r": int(vlm.llm_lora_r),
        "lora_alpha": float(vlm.llm_lora_alpha),
        "target_modules": sorted(target_modules),
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    (peft_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2), encoding="utf-8")

    convert_lora_py = llama_cpp_dir / "convert_lora_to_gguf.py"
    subprocess.run(
        [
            sys.executable,
            str(convert_lora_py),
            str(peft_dir),
            "--base",
            str(base_hf_dir),
            "--outfile",
            str(out_path),
            "--outtype",
            outtype,
        ],
        check=True,
    )
    print(f"[export_gguf] Wrote standalone LoRA ({lora_count} layers, {outtype}): {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return lora_count


def unwrap_lora_to_base(llm: torch.nn.Module) -> int:
    """Replace every LoRALinear in `llm` with its untouched frozen base nn.Linear."""
    unwrapped = 0
    for name, mod in list(llm.named_modules()):
        if isinstance(mod, LoRALinear):
            if "." in name:
                parent_name, child_name = name.rsplit(".", 1)
                parent = llm.get_submodule(parent_name)
            else:
                parent, child_name = llm, name
            setattr(parent, child_name, mod.base)
            unwrapped += 1
    return unwrapped


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MNN-Pocket-0.3B-VL to llama.cpp GGUF + mmproj (+ optional standalone LoRA)")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to model.safetensors or model_merged.safetensors")
    parser.add_argument("--llama-cpp", type=Path, required=True, help="Path to llama.cpp repo")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--llm-quant", type=str, default="Q4_K_M", help="Quantization type for LLM (e.g. Q4_K_M, Q4_1, Q8_0, or none)")
    parser.add_argument("--mmproj-quant", type=str, default="Q8_0", help="Quantization type for mmproj (e.g. Q8_0 or none)")
    parser.add_argument("--separate-lora", action="store_true", help="Export 100%% untouched base LLM GGUF + standalone pocket-vl-lora GGUF instead of merging LoRA")
    parser.add_argument("--lora-outtype", type=str, default="f16", choices=["f16", "bf16", "f32", "q8_0"], help="Output precision for standalone LoRA GGUF")
    parser.add_argument("--vision-config-dir", type=Path, default=None, help="Optional local SigLIP2 config directory")
    parser.add_argument("--skip-llm", action="store_true", help="Only export mmproj")
    parser.add_argument("--skip-mmproj", action="store_true", help="Skip exporting mmproj")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vlm, tok, _ = load_pocket_vlm(args.ckpt, torch.device("cpu"), vision_config_dir=args.vision_config_dir)

    # 1. Export mmproj (F16 + optional Q8_0)
    if not args.skip_mmproj:
        mmproj_f16 = args.out_dir / "mmproj-MNN-Pocket-0.3B-VL-F16.gguf"
        export_mmproj_gguf(vlm, mmproj_f16, args.llama_cpp, quant="F16")

        if args.mmproj_quant.lower() == "q8_0":
            mmproj_q = args.out_dir / "mmproj-MNN-Pocket-0.3B-VL-Q8_0.gguf"
            export_mmproj_gguf(vlm, mmproj_q, args.llama_cpp, quant="Q8_0")

    quantize_bin = args.llama_cpp / "build-macos" / "bin" / "llama-quantize"

    if args.skip_llm:
        return

    if args.separate_lora:
        # 2a. Save untouched base LLM HF checkpoint & export standalone LoRA GGUF
        hf_dir = args.out_dir / "llm_base_hf"
        hf_dir.mkdir(parents=True, exist_ok=True)
        lora_out = args.out_dir / f"pocket-vl-lora-{args.lora_outtype.upper()}.gguf"
        # Save config first by unwrapping after exporting LoRA tensors
        vlm.llm.config.save_pretrained(str(hf_dir))
        tok.save_pretrained(str(hf_dir))
        export_lora_gguf(vlm, hf_dir, lora_out, args.llama_cpp, outtype=args.lora_outtype)

        n_unwrapped = unwrap_lora_to_base(vlm.llm)
        print(f"[export_gguf] Unwrapped {n_unwrapped} LoRA layers to keep 100% original base LLM")
        vlm.llm.to(dtype=torch.bfloat16).save_pretrained(str(hf_dir), safe_serialization=True)
        llm_prefix = "MNN-Pocket-0.3B-Instruct"
    else:
        # 2b. Merge LoRA into LLM and save HF checkpoint
        if vlm.llm_lora_r > 0:
            n_merged = vlm.merge_lora_weights()
            print(f"[export_gguf] Merged {n_merged} LoRA layers into LLM backbone")

        hf_dir = args.out_dir / "llm_merged_hf"
        hf_dir.mkdir(parents=True, exist_ok=True)
        vlm.llm.to(dtype=torch.bfloat16).save_pretrained(str(hf_dir), safe_serialization=True)
        tok.save_pretrained(str(hf_dir))
        llm_prefix = "MNN-Pocket-0.3B-VL"

    # 3. Convert HF LLM -> F16 GGUF via llama.cpp/convert_hf_to_gguf.py
    llm_f16 = args.out_dir / f"{llm_prefix}-F16.gguf"
    convert_py = args.llama_cpp / "convert_hf_to_gguf.py"
    subprocess.run(
        [sys.executable, str(convert_py), str(hf_dir), "--outfile", str(llm_f16), "--outtype", "f16"],
        check=True,
    )
    print(f"[export_gguf] Wrote LLM F16: {llm_f16} ({llm_f16.stat().st_size / 1e6:.2f} MB)")

    # 4. Quantize LLM
    if args.llm_quant.lower() != "none":
        if not quantize_bin.exists():
            raise FileNotFoundError(f"llama-quantize not found at {quantize_bin}")
        llm_q = args.out_dir / f"{llm_prefix}-{args.llm_quant}.gguf"
        subprocess.run([str(quantize_bin), str(llm_f16), str(llm_q), args.llm_quant], check=True)
        print(f"[export_gguf] Wrote LLM {args.llm_quant}: {llm_q} ({llm_q.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
