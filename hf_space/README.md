---
title: MNN-Pocket-0.3B-VL
emoji: 👁️
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.33.1
python_version: "3.11"
models:
  - Hippo0x0/MNN-Pocket-0.3B-VL
app_file: app.py
pinned: false
license: apache-2.0
short_description: 412M Bilingual VLM (SigLIP2-NaFlex + MNN-Pocket-0.3B LoRA)
---

# MNN-Pocket-0.3B-VL (`v1.0-preview`) Interactive Demo

Interactive Space for [`Hippo0x0/MNN-Pocket-0.3B-VL`](https://huggingface.co/Hippo0x0/MNN-Pocket-0.3B-VL) — a 100% Apache-2.0 bilingual (Chinese & English) Vision-Language Model extending [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) with [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) and Frozen-Base Conservative LoRA (`r=32, α=32`).

- **With image**: Automatically activates LoRA (`198 MB` adapter+vision+projector) + `NaFlex-AnyRes` dynamic tiling.
- **Without image**: Automatically switches **LoRA OFF** (`vlm.set_lora_enabled(False)`) for **bit-exact `0.000000` logit parity** with the official `MNN-Pocket-0.3B` LLM.
