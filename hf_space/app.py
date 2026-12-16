#!/usr/bin/env python3
"""Gradio Hugging Face Space Demo for Hippo0x0/MNN-Pocket-0.3B-VL (v1.0-preview).

Highlights:
  - Multimodal VQA / scene OCR / bilingual Q&A with NaFlex-AnyRes dynamic tiling
  - Automatic LoRA-OFF switching on pure-text turns (0.00% degradation vs official base LLM)
  - Side-by-side Pure-Text A/B comparison tab (LoRA-OFF bit-exact base vs LoRA-ON merged behavior)
  - Runs cleanly on HF Spaces CPU, CUDA / ZeroGPU, or local Apple Silicon MPS
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ID = os.environ.get("POCKET_VL_REPO_ID", "Hippo0x0/MNN-Pocket-0.3B-VL")
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent

# Support running both inside the GitHub repo (hf_space/) and standalone inside an HF Space
DEMO_DIR = (HERE / "demo_cases") if (HERE / "demo_cases").exists() else (PARENT / "demo_cases")
if (PARENT / "vlm_model.py").exists():
    sys.path.insert(0, str(PARENT))
else:
    sys.path.insert(0, str(HERE))
    for fname in ("vlm_model.py", "anyres_tiling.py", "chat_vlm.py"):
        if not (HERE / fname).exists():
            p = hf_hub_download(REPO_ID, fname, revision="0c5b5f284a4a493e91c56d98b6cb9b1d598889fb")
            (HERE / fname).write_bytes(Path(p).read_bytes())

from anyres_tiling import choose_anyres_grid  # noqa: E402
from chat_vlm import (  # noqa: E402
    GeneratedOnlyRepetitionGuard,
    build_ocr_exempt_token_ids,
    encode_single_image_embeds,
    load_pocket_vlm,
    pick_device,
)
from transformers import LogitsProcessorList  # noqa: E402

_STATE: dict = {}


def get_model():
    if "vlm" in _STATE:
        return _STATE["vlm"], _STATE["tok"], _STATE["img_proc"], _STATE["device"]
    local_candidates = [
        PARENT / "model.safetensors",
        HERE / "model.safetensors",
    ]
    ckpt_path = next((p for p in local_candidates if p.exists()), None)
    if ckpt_path is None:
        ckpt_path = Path(hf_hub_download(REPO_ID, "model.safetensors"))
    device = pick_device(os.environ.get("POCKET_VL_DEVICE", "auto"))
    vlm, tok, img_proc = load_pocket_vlm(ckpt_path, device)
    _STATE.update(vlm=vlm, tok=tok, img_proc=img_proc, device=device)
    return vlm, tok, img_proc, device


@torch.no_grad()
def _run_inference(
    prompt: str,
    image: Image.Image | None,
    lora_mode: str,
    enable_anyres: bool,
    max_patches: int,
    max_new_tokens: int,
    rep_penalty: float,
) -> tuple[str, str]:
    if not prompt or not prompt.strip():
        return "请输入问题或指令 / Please enter a prompt.", ""
    if len(prompt)>1600 or not 1<=max_new_tokens<=384 or not 256<=max_patches<=1024:
        raise gr.Error("Use a shorter question or reduce the token limit.")
    if image is not None and image.width*image.height>16000000:
        raise gr.Error("Please use an image under 16 megapixels.")
    vlm, tok, img_proc, device = get_model()
    chat = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = torch.tensor([tok.encode(chat, add_special_tokens=False)], dtype=torch.long, device=device)
    txt_embeds = vlm.llm.get_input_embeddings()(input_ids)

    use_lora = (image is not None) if lora_mode == "Auto (Image=ON, Text=OFF)" else (lora_mode == "Force LoRA ON")
    if vlm.llm_lora_r > 0:
        vlm.set_lora_enabled(use_lora)

    t_enc0 = time.perf_counter()
    vis_info = "Pure-Text (0 visual tokens)"
    if image is not None:
        im = image.convert("RGB")
        w, h = im.size
        grid = choose_anyres_grid(w, h) if enable_anyres else None
        ve = encode_single_image_embeds(vlm, img_proc, im, device, max_num_patches=int(max_patches), enable_anyres=enable_anyres)
        inputs_embeds = torch.cat([ve, txt_embeds], dim=1)
        vis_info = f"{w}×{h} | AnyRes={grid or 'single'} | {ve.shape[1]} visual tokens"
    else:
        inputs_embeds = txt_embeds
    t_enc = time.perf_counter() - t_enc0

    attn_mask = torch.ones((1, inputs_embeds.shape[1]), dtype=torch.long, device=device)
    lps = LogitsProcessorList()
    if rep_penalty > 1.0:
        exempt_ids = getattr(tok, "_pocket_ocr_exempt_ids", None)
        if exempt_ids is None:
            exempt_ids = build_ocr_exempt_token_ids(tok)
            setattr(tok, "_pocket_ocr_exempt_ids", exempt_ids)
        lps.append(
            GeneratedOnlyRepetitionGuard(
                prompt_len=0,
                rep_penalty=float(rep_penalty),
                no_repeat_ngram=10,
                eos_token_id=tok.eos_token_id,
                exempt_token_ids=exempt_ids,
            )
        )

    t0 = time.perf_counter()
    gen_ids = vlm.llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attn_mask,
        max_new_tokens=int(max_new_tokens),
        do_sample=False,
        repetition_penalty=1.0,
        logits_processor=lps if len(lps) > 0 else None,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        use_cache=True,
    )
    dt = max(1e-6, time.perf_counter() - t0)
    out_ids = gen_ids[0].tolist()
    reply = tok.decode(out_ids, skip_special_tokens=True).strip()
    lora_tag = "ON (Vision + LoRA r=32)" if use_lora else "OFF (100% Bit-Exact Base MNN-Pocket-0.3B)"
    stats = (
        f"**Device:** `{device}` | **LoRA:** `{lora_tag}`\n\n"
        f"**Visual:** `{vis_info}` | **Encode:** `{t_enc*1000:.0f} ms` | "
        f"**Decode:** `{len(out_ids)} tok` in `{dt:.2f}s` (`{len(out_ids)/dt:.1f} tok/s`)"
    )
    return reply, stats


def run_ab_pure_text(prompt: str, max_new_tokens: int) -> tuple[str, str, str]:
    ans_off, st_off = _run_inference(prompt, None, "Force LoRA OFF", False, 576, max_new_tokens, 1.05)
    ans_on, st_on = _run_inference(prompt, None, "Force LoRA ON", False, 576, max_new_tokens, 1.05)
    return ans_off, ans_on, f"**LoRA OFF:** {st_off}\n\n**LoRA ON:** {st_on}"


def _example_img(name: str) -> str | None:
    p = DEMO_DIR / name
    return str(p) if p.exists() else None


def build_ui() -> gr.Blocks:
    cam_path = _example_img("demo_camera_dakota.jpg")
    ball_path = _example_img("demo_baseball_22.jpg")
    examples = [
        [cam_path, "这台相机机身主体是什么颜色的？"],
        [ball_path, "What sport is being played?"],
        [cam_path, "What brand is written on the top-left of this camera?"],
        [cam_path, "这台相机机身主体是什么颜色的？顶部印着什么品牌？"],
        [cam_path, "请问相机背面液晶屏上显示的剩余电量是多少？如果图中看不到请明确说明。"],
        [ball_path, "图中这名运动员正在做什么运动？他球衣背面的号码是多少？"],
        [None, "计算：(17 + 28) × 3 - 15 等于多少？请写出分步过程。"],
    ]

    with gr.Blocks(title="MNN-Pocket-0.3B-VL (v1.0-preview)") as demo:
        gr.Markdown(
            """
# 👁️ MNN-Pocket-0.3B-VL (`v1.0-preview`)
**412M Apache-2.0 Bilingual VLM** (`SigLIP2-Base-NaFlex 86M` + `2×2 Pixel Shuffle` + **100% Frozen `MNN-Pocket-0.3B 310M`** + `14.34M LoRA`).
Reproduced end-to-end under **`<100` Colab Compute Units**.

> **Honest Preview Scope (`v1.0-preview`)**: Strong on scene text OCR (`Regular 66% / Artistic 64%`), bilingual VQA, anti-hallucination (`POPE 76.8%`), and **0.00% pure-text degradation** (LoRA automatically turns OFF when no image is uploaded). Dense Chinese small-font desktop screenshots and handwritten LaTeX formulas are targeted for `v1.1`.
            """
        )

        with gr.Tab("Multimodal & Dual-Mode Chat"):
            with gr.Row():
                with gr.Column(scale=5):
                    img_in = gr.Image(type="pil", label="Input Image (leave empty for Bit-Exact Pure-Text LoRA-OFF)")
                    prompt_in = gr.Textbox(lines=3, label="Prompt (中文 / English)", placeholder="Ask about the image, or leave image blank to test pure-text LoRA-OFF...")
                    with gr.Accordion("Advanced Settings", open=False):
                        lora_mode = gr.Radio(
                            ["Auto (Image=ON, Text=OFF)", "Force LoRA ON", "Force LoRA OFF"],
                            value="Auto (Image=ON, Text=OFF)",
                            label="LoRA Adapter Routing",
                        )
                        anyres_chk = gr.Checkbox(value=True, label="Enable NaFlex-AnyRes Dynamic Tiling")
                        max_patches = gr.Slider(256, 1024, value=1024, step=128, label="Single-Frame Max Patches")
                        max_tok = gr.Slider(32, 384, value=180, step=16, label="Max New Tokens")
                        rep_pen = gr.Slider(1.0, 1.25, value=1.12, step=0.02, label="Digit-Exempt Repetition Penalty")
                    run_btn = gr.Button("Run Inference", variant="primary")
                with gr.Column(scale=6):
                    out_txt = gr.Textbox(lines=8, label="MNN-Pocket-0.3B-VL Response")
                    stats_md = gr.Markdown(label="Runtime Telemetry")

            gr.Examples(examples=examples, inputs=[img_in, prompt_in], label="Curated Showcase Examples")
            run_btn.click(
                _run_inference,
                inputs=[prompt_in, img_in, lora_mode, anyres_chk, max_patches, max_tok, rep_pen],
                outputs=[out_txt, stats_md], api_name="answer", concurrency_id="model", concurrency_limit=1,
            )

        with gr.Tab("Pure-Text A/B: LoRA-OFF vs LoRA-ON"):
            gr.Markdown("Verify our **Frozen-Base Conservative LoRA** design live: compare **LoRA OFF** (bit-exact `MNN-Pocket-0.3B`) against **LoRA ON** (merged-equivalent single file) on the same pure-text prompt.")
            ab_prompt = gr.Textbox(
                lines=2,
                value="计算：(17 + 28) × 3 - 15 等于多少？请写出步骤并给出最终数字。",
                label="Pure-Text Prompt",
            )
            ab_max_tok = gr.Slider(32, 256, value=160, step=16, label="Max New Tokens")
            ab_btn = gr.Button("Compare Side-by-Side", variant="primary")
            with gr.Row():
                ab_off = gr.Textbox(lines=7, label="LoRA OFF (100% Bit-Exact Base LLM)")
                ab_on = gr.Textbox(lines=7, label="LoRA ON (Merged Single-File Behavior)")
            ab_stats = gr.Markdown()
            ab_btn.click(run_ab_pure_text, inputs=[ab_prompt, ab_max_tok], outputs=[ab_off, ab_on, ab_stats], api_name="compare", concurrency_id="model", concurrency_limit=1)

    return demo.queue(max_size=8, api_open=False)


if __name__ == "__main__":
    app = build_ui()
    app.launch(max_file_size="10mb", server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"), server_port=int(os.environ.get("PORT", "7860")))
