#!/usr/bin/env python3
"""Local Multimodal VLM Chat & Inference CLI for MNN-Pocket-0.3B-VL (SigLIP2-NaFlex, Mac MPS / CUDA / CPU).

Supports both:
  - Stage-V1 checkpoints (projector only -> uses base MNN-Pocket-0.3B + base SigLIP2-NaFlex)
  - Stage-V2 checkpoints (projector + llm + vision_unfrozen)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_model import Pocket03BVLM  # noqa: E402
from anyres_tiling import choose_anyres_grid, collate_anyres_tiles  # noqa: E402


def build_ocr_exempt_token_ids(tok) -> set[int]:
    """Collect single-digit, punctuation, and Markdown table structural token IDs exempt from rep_penalty.

    Prevents BPE single-digit tokenization (e.g. '2026' -> ['2','0','2','6']) from suffering
    digit deletion ('2026' -> '206', '9980' -> '980') under token-level repetition penalty.
    """
    exempt_strings = [
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "-", "--", "---", " ---", "|", " |", "| ", ":", "：", ".", ",", "，", "、",
        "/", "\\", "_", " ", "\n", "\t", "(", ")", "（", "）", "[", "]", "%", "+", "=",
        "¥", "$", "年", "月", "日", "时", "分", "秒",
    ]
    ids: set[int] = set()
    for s in exempt_strings:
        for tid in tok.encode(s, add_special_tokens=False):
            ids.add(int(tid))
    return ids


class GeneratedOnlyRepetitionGuard(LogitsProcessor):
    """MPS-safe repetition penalty & n-gram loop blocker applied ONLY to newly generated tokens.

    Avoids transformers' built-in RepetitionPenaltyLogitsProcessor bug on Mac MPS when
    generating from `inputs_embeds` without `input_ids` (which corrupts token 0 into `10000...`),
    and exempts digits / punctuation / Markdown table structural tokens from single-token penalty.
    """

    def __init__(
        self,
        prompt_len: int,
        rep_penalty: float = 1.12,
        no_repeat_ngram: int = 10,
        eos_token_id: Optional[int] = None,
        exempt_token_ids: Optional[set[int]] = None,
    ):
        self.prompt_len = int(prompt_len)
        self.rep_penalty = float(rep_penalty)
        self.no_repeat_ngram = int(no_repeat_ngram)
        self.eos_token_id = eos_token_id
        self.exempt_token_ids: set[int] = set(exempt_token_ids) if exempt_token_ids else set()
        if self.eos_token_id is not None:
            self.exempt_token_ids.add(int(self.eos_token_id))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] <= self.prompt_len:
            return scores
        gen = input_ids[:, self.prompt_len :]
        # 1. Mild repetition penalty on generated content tokens (never penalize EOS, digits, or table delimiters)
        if self.rep_penalty > 1.0:
            for b in range(gen.shape[0]):
                seen = set(gen[b].tolist()) - self.exempt_token_ids
                if not seen:
                    continue
                idx = torch.tensor(list(seen), dtype=torch.long, device=scores.device)
                vals = scores[b, idx]
                scores[b, idx] = torch.where(vals < 0, vals * self.rep_penalty, vals / self.rep_penalty)
        # 2. Strict n-gram loop blocker on generated tokens (stops runaway phrase cycles)
        n = self.no_repeat_ngram
        if n >= 2 and gen.shape[1] >= n:
            for b in range(gen.shape[0]):
                seq = gen[b].tolist()
                prefix = tuple(seq[-(n - 1) :])
                banned: set[int] = set()
                for i in range(len(seq) - n + 1):
                    if tuple(seq[i : i + n - 1]) == prefix:
                        tok_id = seq[i + n - 1]
                        if self.eos_token_id is None or tok_id != self.eos_token_id:
                            banned.add(tok_id)
                if banned:
                    b_idx = torch.tensor(list(banned), dtype=torch.long, device=scores.device)
                    scores[b, b_idx] = -float("inf")
        return scores


def pick_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_ckpt_dict(ckpt_path: Path) -> dict:
    if ckpt_path.suffix == ".safetensors":
        from safetensors import safe_open

        ckpt: dict = {"projector": {}}
        llm_sd: dict = {}
        lora_sd: dict = {}
        vis_sd: dict = {}
        with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            ckpt.update(meta)
            for k in f.keys():
                if k.startswith("projector."):
                    ckpt["projector"][k[len("projector.") :]] = f.get_tensor(k)
                elif k.startswith("llm_lora."):
                    lora_sd[k[len("llm_lora.") :]] = f.get_tensor(k)
                elif k.startswith("llm."):
                    llm_sd[k[len("llm.") :]] = f.get_tensor(k)
                elif k.startswith("vision."):
                    vis_sd[k[len("vision.") :]] = f.get_tensor(k)
        if lora_sd:
            ckpt["llm_lora"] = lora_sd
        if llm_sd:
            ckpt["llm"] = llm_sd
        if vis_sd:
            ckpt["vision_unfrozen"] = vis_sd
        return ckpt
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)


def load_pocket_vlm(ckpt_path: Path, device: torch.device, *, vision_config_dir: Optional[Path] = None) -> tuple[Pocket03BVLM, AutoTokenizer, AutoImageProcessor]:
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    print(f"Loading {ckpt_path} on {device} ({dtype})...", flush=True)
    ckpt = _load_ckpt_dict(ckpt_path)
    llm_id = ckpt.get("llm_model_id", "taobao-mnn/MNN-Pocket-0.3B")
    vis_id = ckpt.get("vision_model_id", "google/siglip2-base-patch16-naflex")
    scale = int(ckpt.get("scale_factor", 2))
    use_newline = bool(
        str(ckpt.get("use_image_newline", "")).lower() == "true"
        or "image_newline" in ckpt.get("projector", {})
    )
    lora_r = int(ckpt.get("llm_lora_r", 0) or 0)
    lora_alpha = float(ckpt.get("llm_lora_alpha", 32.0) or 32.0)

    rank_pattern = None
    if "llm_lora" in ckpt and lora_r > 0:
        rank_pattern = {key.removesuffix(".lora_A"): val.shape[0]
                        for key, val in ckpt["llm_lora"].items() if key.endswith(".lora_A")}
    vision = None
    if vision_config_dir is not None:
        # A full-tower checkpoint needs only the backbone config and processor.
        from transformers import Siglip2VisionConfig, Siglip2VisionModel
        vision = Siglip2VisionModel(Siglip2VisionConfig.from_pretrained(vision_config_dir))
        missing = {k for k in vision.state_dict() if not k.startswith("head.")} - set(ckpt.get("vision_unfrozen", {}))
        if missing:
            raise ValueError(f"Incomplete tower: {len(missing)} missing tensors")
    vlm = Pocket03BVLM(
        vision_model=vision,
        rank_pattern=rank_pattern,
        llm_model_id=llm_id,
        vision_model_id=vis_id,
        scale_factor=scale,
        torch_dtype=dtype,
        use_image_newline=use_newline,
        llm_lora_r=lora_r,
        llm_lora_alpha=lora_alpha,
    )
    vlm.projector.load_state_dict(ckpt["projector"], strict=True)
    if "llm_lora" in ckpt and lora_r > 0:
        missing_l, unexp_l = vlm.load_lora_state_dict(ckpt["llm_lora"])
        assert not missing_l and not unexp_l, f"LoRA load mismatch: missing={missing_l}, unexpected={unexp_l}"
        ranks = sorted(set(rank_pattern.values()))
        print(f"Loaded {len(ckpt['llm_lora'])} LoRA tensors, ranks={ranks}, scale={lora_alpha/lora_r:g}.", flush=True)
    elif "llm" in ckpt:
        vlm.llm.load_state_dict(ckpt["llm"], strict=True)
    if "vision_unfrozen" in ckpt:
        missing_v, unexp_v = vlm.vision.load_state_dict(ckpt["vision_unfrozen"], strict=False)
        assert not unexp_v, f"Unexpected vision keys in checkpoint: {unexp_v}"
        print(f"Loaded {len(ckpt['vision_unfrozen'])} unfrozen vision tensors.", flush=True)
    # Cast parameters to target dtype WITHOUT casting FP32 RoPE inv_freq buffers to bf16!
    for p in vlm.parameters():
        if p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype=dtype)
    for bname, buf in vlm.llm.named_buffers():
        if "inv_freq" in bname and buf.dtype != torch.float32:
            buf.data = buf.data.to(dtype=torch.float32)
    vlm.to(device=device)
    vlm.eval()
    vlm._default_anyres = bool(str(ckpt.get("anyres", "")).lower() == "true" or use_newline)

    tok = AutoTokenizer.from_pretrained(llm_id)
    img_proc = AutoImageProcessor.from_pretrained(vision_config_dir or vis_id)
    print(f"Ready! stage={ckpt.get('stage')} step={ckpt.get('step')} lora_r={lora_r} newline={use_newline} anyres={vlm._default_anyres}", flush=True)
    return vlm, tok, img_proc


@torch.no_grad()
def encode_single_image_embeds(
    vlm: Pocket03BVLM,
    img_proc,
    image: Image.Image,
    device: torch.device,
    max_num_patches: int = 1024,
    tile_max_patches: int = 576,
    enable_anyres: Optional[bool] = None,
) -> torch.Tensor:
    dtype = next(vlm.llm.parameters()).dtype
    use_anyres = getattr(vlm, "_default_anyres", False) if enable_anyres is None else enable_anyres
    if use_anyres:
        ab = collate_anyres_tiles(
            [image], img_proc, enable_anyres=True, single_max_patches=max_num_patches, tile_max_patches=tile_max_patches
        )
        return vlm.encode_anyres_buckets(ab, device)[0].unsqueeze(0).to(dtype=dtype)
    im = image.convert("RGB")
    vis = img_proc(images=im, max_num_patches=max_num_patches, return_tensors="pt")
    vis_list = vlm.encode_images(
        vis["pixel_values"].to(device=device, dtype=dtype),
        vis["pixel_attention_mask"].to(device),
        vis["spatial_shapes"].to(device),
    )
    return vis_list[0].unsqueeze(0).to(dtype=dtype)


@torch.no_grad()
def generate_reply(
    vlm: Pocket03BVLM,
    tok,
    img_proc,
    prompt: str,
    image_path: Optional[Path],
    device: torch.device,
    max_num_patches: int = 1024,
    max_new_tokens: int = 200,
    temperature: float = 0.0,
    rep_penalty: float = 1.12,
    no_repeat_ngram: int = 10,
    enable_anyres: Optional[bool] = None,
) -> tuple[str, int, float]:
    chat = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = torch.tensor([tok.encode(chat, add_special_tokens=False)], dtype=torch.long, device=device)
    txt_embeds = vlm.llm.get_input_embeddings()(input_ids)

    if vlm.llm_lora_r > 0:
        # Pure-text runs 100% untouched official base LLM (0% degradation); multimodal activates LoRA!
        vlm.set_lora_enabled(image_path is not None)
    is_mps = device.type == "mps"
    if image_path is not None:
        im = Image.open(image_path).convert("RGB")
        w, h = im.size
        use_anyres = getattr(vlm, "_default_anyres", False) if enable_anyres is None else enable_anyres
        grid = choose_anyres_grid(w, h) if use_anyres else None
        for enc_try in range(3 if is_mps else 1):
            ve = encode_single_image_embeds(vlm, img_proc, im, device, max_num_patches=max_num_patches, enable_anyres=enable_anyres)
            if not is_mps or torch.isfinite(ve).all():
                break
            print(f"[MPSGuard] non-finite visual_embeds detected; flushing MPS cache & re-encoding ({enc_try + 1}/2)", flush=True)
            torch.mps.empty_cache()
            torch.mps.synchronize()
        print(f"[Visual] {w}x{h} | anyres_grid={grid or 'single'} | visual_tokens={ve.shape[1]}", flush=True)
        inputs_embeds = torch.cat([ve, txt_embeds], dim=1)
    else:
        inputs_embeds = txt_embeds

    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    # Use MPS-safe custom guard (prompt_len=0 because inputs_embeds generation starts empty)
    logits_processors = LogitsProcessorList()
    if rep_penalty > 1.0 or no_repeat_ngram >= 2:
        exempt_ids = getattr(tok, "_pocket_ocr_exempt_ids", None)
        if exempt_ids is None:
            exempt_ids = build_ocr_exempt_token_ids(tok)
            setattr(tok, "_pocket_ocr_exempt_ids", exempt_ids)
        logits_processors.append(
            GeneratedOnlyRepetitionGuard(
                prompt_len=0,
                rep_penalty=rep_penalty,
                no_repeat_ngram=no_repeat_ngram,
                eos_token_id=tok.eos_token_id,
                exempt_token_ids=exempt_ids,
            )
        )
    is_mps = device.type == "mps"
    t0 = time.perf_counter()
    out_ids: list[int] = []
    text = ""
    for attempt in range(2 if is_mps else 1):
        if is_mps:
            torch.mps.synchronize()
        gen_ids = vlm.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=(temperature if temperature > 0 else None),
            top_p=0.9 if temperature > 0 else None,
            repetition_penalty=1.0,
            logits_processor=logits_processors if len(logits_processors) > 0 else None,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            use_cache=True,
        )
        if is_mps:
            torch.mps.synchronize()
        out_ids = gen_ids[0].tolist()
        text = tok.decode(out_ids, skip_special_tokens=True).strip()
        if not is_mps or (out_ids.count(0) < 5 and "!!!!!" not in text):
            break
        if attempt == 0:
            print("[MPSGuard] token-0 ('!!!!!') glitch detected; flushing MPS cache & retrying...", flush=True)
            torch.mps.empty_cache()
            torch.mps.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    return text, len(out_ids), len(out_ids) / dt


def main() -> None:
    _here = Path(__file__).resolve().parent
    _default_ckpt = (
        str(_here / "model.safetensors")
        if (_here / "model.safetensors").exists()
        else "llm/pocket-0.3B-vl/checkpoints/v1_0_lora/best_pocket_vl_v1_0_lora_step4610_bf16.pt"
    )
    p = argparse.ArgumentParser(description="Local MNN-Pocket-0.3B-VL Chat CLI")
    p.add_argument("--ckpt", type=str, default=_default_ckpt)
    p.add_argument("--vision-config", type=Path, help="Local SigLIP2 config + processor for full vision checkpoints")
    p.add_argument("--image", type=str, default="")
    p.add_argument("--prompt", type=str, default="")
    p.add_argument("--max-patches", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--rep", type=float, default=1.12, help="MPS-safe digit-exempt repetition penalty on generated content tokens (>1.0)")
    p.add_argument("--no-repeat-ngram", type=int, default=10, help="Block exact repeated n-grams in generated reply (10 protects Markdown tables; 0 to disable)")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = pick_device(args.device)
    vlm, tok, img_proc = load_pocket_vlm(Path(args.ckpt), device, vision_config_dir=args.vision_config)

    if args.prompt:
        img = Path(args.image) if args.image else None
        text, n, tps = generate_reply(
            vlm, tok, img_proc, args.prompt, img, device,
            max_num_patches=args.max_patches, max_new_tokens=args.max_tokens,
            temperature=args.temp, rep_penalty=args.rep, no_repeat_ngram=args.no_repeat_ngram,
        )
        print(f"\n[Image] {img if img else '(none)'}\n[Q] {args.prompt}\n[A] {text}\n[{n} tok | {tps:.1f} tok/s]\n")
        return

    cur_img: Optional[Path] = Path(args.image) if args.image else None
    print("Ready! Commands: /image <path>, /noimage, /quit")
    while True:
        try:
            q = input(f"\n你 [{cur_img.name if cur_img else '纯文本'}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q == "/quit":
            if q == "/quit":
                break
            continue
        if q.startswith("/image "):
            rest = q[7:].strip()
            # Support both "/image /path/to/a.png" and "/image /path/to/a.png 这是什么"
            parts = rest.split(None, 1)
            raw_path = parts[0].strip("'\"<>").replace("\\ ", " ")
            cand = Path(raw_path).expanduser()
            inline_q = parts[1].strip() if len(parts) > 1 else ""
            if not cand.exists():
                # Fallback: maybe the entire rest is a path with spaces
                cand_full = Path(rest.strip("'\"<>").replace("\\ ", " ")).expanduser()
                if cand_full.exists():
                    cand, inline_q = cand_full, ""
            if cand.exists():
                cur_img = cand
                print(f"已加载图片: {cur_img}")
                if not inline_q:
                    continue
                q = inline_q
            else:
                print(f"文件不存在: {cand}")
                continue
        if q == "/noimage":
            cur_img = None
            print("已切换纯文本模式")
            continue
        text, n, tps = generate_reply(
            vlm, tok, img_proc, q, cur_img, device,
            max_num_patches=args.max_patches, max_new_tokens=args.max_tokens,
            temperature=args.temp, rep_penalty=args.rep, no_repeat_ngram=args.no_repeat_ngram,
        )
        print(f"\nPocket-VL: {text}\n[{n} tok | {tps:.1f} tok/s]")


if __name__ == "__main__":
    main()
