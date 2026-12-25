#!/usr/bin/env python3
"""Export MNN-Pocket-0.3B-VL Visual Encoder + Projector to static-bucket MNN models (Tier A & Tier B).

Produces:
  - Tier A (single-file stock MNN omni.cpp & AnyRes tile compatible):
      `visual_384_fp16.mnn` / `visual_384_int8.mnn`  (24x24 patches -> 156 tokens x 896d)
  - Tier B (aspect-preserving high-res multi-bucket):
      `visual_512_{fp16,int8}.mnn`      (32x32 patches -> 272 tokens x 896d, 1:1 high-res)
      `visual_288x512_{fp16,int8}.mnn`  (32x18 patches -> 160 tokens x 896d, 9:16 mobile portrait, H=512, W=288)
      `visual_512x288_{fp16,int8}.mnn`  (18x32 patches -> 153 tokens x 896d, 16:9 wide/landscape, H=288, W=512)
  - `tile_sep.npy` (learned multi-tile separator vector for AnyRes tile assembly)
  - Full PyTorch FP32 vs ONNX vs MNN FP16 vs MNN INT8 numerical parity report (`visual_export_parity.json`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import MNN
import MNN.expr as expr
import MNN.nn as mnn_nn
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chat_vlm import load_pocket_vlm


BUCKETS: dict[str, tuple[int, int]] = {
    # bucket_name: (H_patches, W_patches) -> pixel H = H_p*16, pixel W = W_p*16
    "384": (24, 24),       # H=384, W=384 -> 12*(12+1) = 156 visual tokens
    "512": (32, 32),       # H=512, W=512 -> 16*(16+1) = 272 visual tokens
    "288x512": (32, 18),   # W=288, H=512 (9:16 portrait)  -> 16*(9+1)  = 160 visual tokens
    "512x288": (18, 32),   # W=512, H=288 (16:9 landscape) -> 9*(16+1)  = 153 visual tokens
}


class StaticBucketVisualWrapper(nn.Module):
    """Fused Conv2d(16x16) + Static 2D PosEmbed + SigLIP2 12L ViT + 2x2 PixelShuffle + MLP + RMSNorm + 2D Newline.

    Input:  `input_images` float32 `(B, 3, H_px, W_px)` normalized to `[-1, 1]` via `(rgb - 127.5) / 127.5`.
    Output: `image_embeds` float32 `(N_vis, B, 896)` (`tbc` layout matching MNN `omni.cpp`).
    """

    def __init__(self, vlm: nn.Module, h_patches: int, w_patches: int, output_tbc: bool = True) -> None:
        super().__init__()
        self.h_patches = int(h_patches)
        self.w_patches = int(w_patches)
        self.output_tbc = bool(output_tbc)

        vcore = getattr(vlm.vision, "vision_model", vlm.vision)
        vcore.config._attn_implementation = "eager"
        for layer in vcore.encoder.layers:
            if hasattr(layer, "config"):
                layer.config._attn_implementation = "eager"
            if hasattr(layer.self_attn, "config"):
                layer.self_attn.config._attn_implementation = "eager"

        emb = vcore.embeddings
        patch_lin = emb.patch_embedding
        vis_dim = int(vcore.config.hidden_size)
        self.patch_conv = nn.Conv2d(3, vis_dim, kernel_size=16, stride=16, bias=(patch_lin.bias is not None))
        with torch.no_grad():
            # SigLIP2 NaFlex patch vector order is (kh=16, kw=16, c=3) -> Conv2d weight (out, c=3, kh=16, kw=16)
            w_4d = patch_lin.weight.detach().float().view(vis_dim, 16, 16, 3).permute(0, 3, 1, 2).contiguous()
            self.patch_conv.weight.copy_(w_4d)
            if patch_lin.bias is not None and self.patch_conv.bias is not None:
                self.patch_conv.bias.copy_(patch_lin.bias.detach().float())

            pos_grid = emb.position_embedding.weight.detach().float().reshape(
                emb.position_embedding_size, emb.position_embedding_size, -1
            )
            spatial = torch.tensor([[self.h_patches, self.w_patches]], dtype=torch.long)
            pos_fixed = emb.resize_positional_embeddings(
                pos_grid, spatial, max_length=self.h_patches * self.w_patches
            )
        self.register_buffer("pos_embed", pos_fixed.float().contiguous())  # (1, H_p * W_p, 768)

        self.encoder = vcore.encoder
        self.post_layernorm = vcore.post_layernorm

        proj = vlm.projector
        self.scale_factor = int(proj.scale_factor)
        self.fc1 = proj.fc1
        self.act = proj.act
        self.fc2 = proj.fc2
        self.norm_eps = float(proj.norm.eps)
        self.register_buffer("norm_weight", proj.norm.weight.detach().float().contiguous())
        self.use_image_newline = bool(proj.use_image_newline and proj.image_newline is not None)
        if self.use_image_newline:
            self.register_buffer("image_newline", proj.image_newline.detach().float().contiguous())

    def forward(self, input_images: torch.Tensor) -> torch.Tensor:
        hp, wp = self.h_patches, self.w_patches
        patches = self.patch_conv(input_images).flatten(2).transpose(1, 2)  # (B, H_p * W_p, 768)
        hidden = patches + self.pos_embed
        enc_out = self.encoder(inputs_embeds=hidden, attention_mask=None)
        feat = self.post_layernorm(enc_out.last_hidden_state)  # (B, H_p * W_p, 768)

        bsz = feat.shape[0]
        s = self.scale_factor
        pad_h = (s - (hp % s)) % s
        pad_w = (s - (wp % s)) % s
        vis_dim = feat.shape[-1]
        grid = feat.view(bsz, hp, wp, vis_dim)
        if pad_h > 0 or pad_w > 0:
            grid = F.pad(grid, (0, 0, 0, pad_w, 0, pad_h))
        hs, ws = (hp + pad_h) // s, (wp + pad_w) // s
        shuffled = grid.view(bsz, hs, s, ws, s, vis_dim).permute(0, 1, 3, 2, 4, 5).reshape(bsz, hs * ws, vis_dim * s * s)

        out = self.fc2(self.act(self.fc1(shuffled)))
        rms = torch.rsqrt(out.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        out = out * rms * self.norm_weight
        llm_dim = out.shape[-1]

        if self.use_image_newline:
            grid2d = out.view(bsz, hs, ws, llm_dim)
            nl = self.image_newline.view(1, 1, 1, llm_dim).expand(bsz, hs, 1, llm_dim)
            out = torch.cat([grid2d, nl], dim=2).reshape(bsz, hs * (ws + 1), llm_dim)

        if self.output_tbc:
            return out.permute(1, 0, 2).contiguous()  # (N_vis, B, 896)
        return out


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / max(denom, 1e-12))


def run_mnn_visual(mnn_path: Path, x_np: np.ndarray, backend: str = "CPU") -> tuple[np.ndarray, float]:
    rt = mnn_nn.create_runtime_manager(({"backend": backend, "precision": "low", "thread": 4},))
    mod = mnn_nn.load_module_from_file(str(mnn_path), ["input_images"], ["image_embeds"], runtime_manager=rt)
    v_in = expr.const(x_np.astype(np.float32), list(x_np.shape), expr.NCHW)
    _ = mod.forward([v_in])[0].read()
    t0 = time.perf_counter()
    iters = 5
    for _ in range(iters):
        y = mod.forward([v_in])[0].read()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    return np.array(y, dtype=np.float32), ms


def convert_onnx_to_mnn(onnx_path: Path, mnn_path: Path, quant_bits: int = 0) -> None:
    cmd = [
        sys.executable, "-m", "MNN.tools.mnnconvert",
        "-f", "ONNX",
        "--modelFile", str(onnx_path),
        "--MNNModel", str(mnn_path),
    ]
    if quant_bits > 0:
        cmd += ["--weightQuantBits", str(quant_bits), "--weightQuantBlock", "128"]
    else:
        cmd += ["--fp16"]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=Path("checkpoints/hf_release_v1.0/model.safetensors"),
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--buckets", type=str, default="384,512,288x512,512x288")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = args.out_dir / "onnx_tmp"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Load] Loading Pocket03BVLM in FP32 from {args.ckpt}...", flush=True)
    default_vis_cfg = Path(__file__).resolve().parent / "checkpoints/rank_compare"
    vis_cfg_dir = default_vis_cfg if default_vis_cfg.is_dir() else None
    vlm, _, img_proc = load_pocket_vlm(args.ckpt, torch.device("cpu"), vision_config_dir=vis_cfg_dir)
    vlm.eval()

    if vlm.projector.tile_sep is not None:
        np.save(args.out_dir / "tile_sep.npy", vlm.projector.tile_sep.detach().float().cpu().numpy())

    report: dict[str, dict] = {}
    rng = np.random.RandomState(42)

    for bname in [b.strip() for b in args.buckets.split(",") if b.strip()]:
        hp, wp = BUCKETS[bname]
        h_px, w_px = hp * 16, wp * 16
        print(f"\n=== Exporting Visual Bucket `{bname}` ({w_px}x{h_px} px, {hp}x{wp}={hp*wp} patches) ===", flush=True)
        wrapper = StaticBucketVisualWrapper(vlm, hp, wp, output_tbc=True).float().eval()

        # Verify bit-exact parity against native vlm.encode_images()!
        rgb_u8 = rng.randint(0, 256, size=(h_px, w_px, 3), dtype=np.uint8)
        from PIL import Image
        pil_im = Image.fromarray(rgb_u8, mode="RGB")
        native_in = img_proc(images=[pil_im], max_num_patches=hp * wp, return_tensors="pt")
        assert tuple(native_in["spatial_shapes"][0].tolist()) == (hp, wp), (
            f"Expected spatial_shapes {(hp, wp)}, got {native_in['spatial_shapes']}"
        )
        with torch.no_grad():
            ref_pt = vlm.encode_images(
                native_in["pixel_values"], native_in["pixel_attention_mask"], native_in["spatial_shapes"]
            )[0].numpy()  # (N_vis, 896)
            x_chw = ((torch.from_numpy(rgb_u8).float() - 127.5) / 127.5).permute(2, 0, 1).unsqueeze(0).contiguous()
            wrap_pt = wrapper(x_chw)[:, 0, :].numpy()

        wrap_max_diff = float(np.max(np.abs(ref_pt - wrap_pt)))
        wrap_cos = cosine_sim(ref_pt, wrap_pt)
        print(f"  [PyTorch Native vs StaticWrapper] cos={wrap_cos:.8f} | max_abs_diff={wrap_max_diff:.2e} | shape={wrap_pt.shape}")

        onnx_path = onnx_dir / f"visual_{bname}.onnx"
        if not onnx_path.exists():
            torch.onnx.export(
                wrapper,
                (x_chw,),
                str(onnx_path),
                input_names=["input_images"],
                output_names=["image_embeds"],
                dynamic_axes={"input_images": {0: "batch"}, "image_embeds": {1: "batch"}},
                opset_version=17,
                dynamo=False,
            )

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["image_embeds"], {"input_images": x_chw.numpy()})[0][:, 0, :]
        ort_cos = cosine_sim(ref_pt, ort_out)

        mnn_fp16 = args.out_dir / f"visual_{bname}_fp16.mnn"
        mnn_int8 = args.out_dir / f"visual_{bname}_int8.mnn"
        convert_onnx_to_mnn(onnx_path, mnn_fp16, quant_bits=0)
        convert_onnx_to_mnn(onnx_path, mnn_int8, quant_bits=8)

        fp16_out_tbc, fp16_ms = run_mnn_visual(mnn_fp16, x_chw.numpy())
        int8_out_tbc, int8_ms = run_mnn_visual(mnn_int8, x_chw.numpy())
        fp16_out = fp16_out_tbc[:, 0, :]
        int8_out = int8_out_tbc[:, 0, :]

        rec = {
            "bucket": bname,
            "pixel_hw": [h_px, w_px],
            "patch_hw": [hp, wp],
            "num_visual_tokens": int(ref_pt.shape[0]),
            "visual_rms": round(float(np.sqrt(np.mean(ref_pt ** 2))), 5),
            "wrapper_vs_native_cos": round(wrap_cos, 8),
            "wrapper_vs_native_max_abs": round(wrap_max_diff, 8),
            "onnx_vs_native_cos": round(ort_cos, 8),
            "mnn_fp16_size_mb": round(mnn_fp16.stat().st_size / (1024 ** 2), 2),
            "mnn_fp16_vs_native_cos": round(cosine_sim(ref_pt, fp16_out), 6),
            "mnn_fp16_max_abs": round(float(np.max(np.abs(ref_pt - fp16_out))), 5),
            "mnn_fp16_cpu_ms": round(fp16_ms, 2),
            "mnn_int8_size_mb": round(mnn_int8.stat().st_size / (1024 ** 2), 2),
            "mnn_int8_vs_native_cos": round(cosine_sim(ref_pt, int8_out), 6),
            "mnn_int8_max_abs": round(float(np.max(np.abs(ref_pt - int8_out))), 5),
            "mnn_int8_cpu_ms": round(int8_ms, 2),
        }
        report[bname] = rec
        print(
            f"  [MNN FP16] {rec['mnn_fp16_size_mb']:6.2f} MB | cos={rec['mnn_fp16_vs_native_cos']:.6f} | {rec['mnn_fp16_cpu_ms']:6.2f} ms\n"
            f"  [MNN INT8] {rec['mnn_int8_size_mb']:6.2f} MB | cos={rec['mnn_int8_vs_native_cos']:.6f} | {rec['mnn_int8_cpu_ms']:6.2f} ms",
            flush=True,
        )

    (args.out_dir / "visual_export_parity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved visual export parity report -> {args.out_dir / 'visual_export_parity.json'}", flush=True)


if __name__ == "__main__":
    main()
