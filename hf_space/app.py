#!/usr/bin/env python3
"""Single-turn Pocket-VL demo for local use and Hugging Face Spaces."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

HERE = Path(__file__).resolve().parent
VISION = "看图问答 / Vision"
TEXT = "纯文本 / Text (LoRA OFF)"
_lock = threading.Lock()
_runtime = None


def checkpoint_path() -> Path:
    explicit = os.environ.get("POCKET_CHECKPOINT")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise RuntimeError("POCKET_CHECKPOINT 指向的权重文件不存在。")
        return path
    for path in (
        HERE / "model.safetensors",
        HERE / "checkpoints/hf_release_v1.0/model.safetensors",
        HERE / "checkpoints/hf_release_v1.0_preview/model.safetensors",
        HERE / "checkpoints/v1_0_lora/best_pocket_vl_v1_0_lora_step4610_bf16.pt",
    ):
        if path.is_file():
            return path
    repo = os.environ.get("POCKET_MODEL_ID")
    if repo:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo_id=repo, filename="model.safetensors"))
    raise RuntimeError("请配置 POCKET_CHECKPOINT 或 POCKET_MODEL_ID 后重试。")


def runtime():
    """Called only under _lock: loading and adapter changes cannot race."""
    global _runtime
    if _runtime is None:
        from chat_vlm import load_pocket_vlm, pick_device
        device = pick_device(os.environ.get("POCKET_DEVICE", "auto"))
        vlm, tok, processor = load_pocket_vlm(checkpoint_path(), device)
        if vlm.llm_lora_r <= 0:
            raise RuntimeError("此 Demo 需要未融合的 LoRA 权重 model.safetensors，以支持纯文本开关。")
        _runtime = (vlm, tok, processor, device)
    return _runtime


def respond(image, prompt, mode, max_tokens=128, temperature=0.0):
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("请先输入问题。")
    if len(prompt) > 2000:
        raise gr.Error("问题请控制在 2000 个字符以内。")
    if mode not in (VISION, TEXT):
        raise gr.Error("请选择看图问答或纯文本模式。")
    if mode == VISION and not image:
        raise gr.Error("看图问答需要先上传一张图片。")
    image_path = Path(image) if mode == VISION else None
    try:
        token_limit, temp = int(max_tokens), float(temperature)
        if not 16 <= token_limit <= 256 or not 0 <= temp <= 1:
            raise gr.Error("生成长度应为 16–256，温度应为 0–1。")
        if image_path is not None:
            from PIL import Image
            with Image.open(image_path) as im:
                if im.width * im.height > 16_000_000:
                    raise gr.Error("请上传不超过 1600 万像素的图片。")
                im.verify()
        with _lock:
            vlm, tok, processor, device = runtime()
            from chat_vlm import generate_reply
            start = time.perf_counter()
            try:
                answer, count, speed = generate_reply(
                    vlm, tok, processor, prompt, image_path, device,
                    max_num_patches=1024, max_new_tokens=token_limit,
                    temperature=temp,
                )
            finally:
                # Restore a known state even after a failed visual request.
                vlm.set_lora_enabled(False)
            elapsed = time.perf_counter() - start
        label = "视觉 LoRA 开启" if image_path else "原版文本底座 · LoRA 关闭"
        limit_note = " · 已达长度上限，可调高后重试" if count >= token_limit else ""
        return answer, f"{label} · {count} tokens · 生成 {speed:.1f} tok/s · 推理总耗时 {elapsed:.2f}s（不含首次加载）{limit_note}"
    except gr.Error:
        raise
    except Exception as exc:
        import logging
        logging.exception("Pocket-VL request failed")
        raise gr.Error("推理失败，请查看服务日志并检查权重、图片或可用内存。") from exc


def build_demo():
    with gr.Blocks(title="MNN-Pocket-0.3B-VL (v1.0) · 双语端侧视觉插件") as demo:
        gr.Markdown("""# MNN-Pocket-0.3B-VL (`v1.0`) · 双语端侧视觉插件
约 **414M** 参数（融合后 `399M`，100% Apache-2.0，端侧 MNN INT4 仅 `~258 MB` / INT8 `~401 MB`）：`SigLIP2-Base-NaFlex (85.84M)` + `Projector (3.56M)` + `100% 冻结 MNN-Pocket-0.3B (310M)` + `LoRA (r=32, 14.34M)`。

- **看图模式**：支持印刷数学公式转 LaTeX、深色终端中英报错日志提取、开放词表中文表格转 Markdown、票据与自然场景问答；
- **纯文本模式（LoRA OFF）**：一键卸下视觉 LoRA，严格 **`0.00%` 纯文本遗忘**（保留原版 `GSM8K 42.5%+` 数学与代码能力）。本页每次独立回答。"""
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="filepath", label="图片 / Image", sources=["upload"], height=320)
                mode = gr.Radio([VISION, TEXT], value=VISION, label="模式 / Mode")
                prompt = gr.Textbox(label="问题 / Question", lines=3, placeholder="图中有什么？ / What is in this image?")
                with gr.Accordion("生成设置 / Generation settings", open=False):
                    max_tokens = gr.Slider(16, 256, value=192, step=16, label="最多生成 tokens")
                    temperature = gr.Slider(0, 1, value=0, step=0.1, label="采样温度（0 为确定性解码）")
                submit = gr.Button("回答 / Answer", variant="primary")
                gr.ClearButton([image, prompt])
            with gr.Column():
                answer = gr.Textbox(label="回答 / Answer", lines=16, interactive=False)
                stats = gr.Textbox(label="运行信息", interactive=False)
                gr.Markdown("纯文本模式会忽略已上传图片，并关闭视觉 LoRA。速度取决于当前服务器硬件，不代表手机速度。")
        examples = [
            [str(HERE / "demo_cases/demo_v11_formula_latex.jpg"), "Transcribe the mathematical formula in this image into LaTeX.", VISION],
            [str(HERE / "demo_cases/demo_v11_terminal_log.jpg"), "请完整提取这张黑色终端截图里的全部4行日志原文。", VISION],
            [str(HERE / "demo_cases/demo_v11_zh_table.jpg"), "请把图中的表格完整转换成 Markdown 表格输出。", VISION],
            [str(HERE / "demo_cases/demo_v11_artistic_text.jpg"), "What artistic text is written on this neon sign?", VISION],
            [str(HERE / "demo_cases/demo_v11_blurry_waybill.jpg"), "请提取这张倾斜模糊快递单上的运单号、重量和地址。", VISION],
            [str(HERE / "demo_cases/demo_v11_receipt_kie.jpg"), "这家店的名字和发票号(NO)是什么？4x USB-C Cable 是多少钱，TOTAL 总金额是多少？", VISION],
            [str(HERE / "demo_cases/demo_camera_dakota.jpg"), "What brand is written on the top-left of this blue camera?", VISION],
            [None, "书店进了一批 240 本书，第一天卖了四分之一，第二天比第一天多卖 15 本，还剩多少本？请写出分步过程。", TEXT],
            [None, "2029年夏季奥运会的主办城市是哪里？", TEXT],
        ]
        gr.Examples(examples, inputs=[image, prompt, mode], cache_examples=False, label="试试这些问题 / Examples")
        submit.click(respond, inputs=[image, prompt, mode, max_tokens, temperature],
                     outputs=[answer, stats], api_name="answer", concurrency_limit=1)
    return demo.queue(max_size=8, default_concurrency_limit=1, api_open=False)


if __name__ == "__main__":
    build_demo().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", "7860")),
        share=False, max_file_size="10mb",
    )
