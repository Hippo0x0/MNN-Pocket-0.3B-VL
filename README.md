---
license: apache-2.0
language:
  - zh
  - en
pipeline_tag: image-text-to-text
base_model: taobao-mnn/MNN-Pocket-0.3B
base_model_relation: finetune
tags:
  - vlm
  - multimodal
  - mnn
  - siglip2
  - naflex
  - lora
  - edge-ai
  - bilingual
  - ios
---

# MNN-Pocket-0.3B-VL (`v1.0`)

**100% Apache-2.0 bilingual (ZH/EN) on-device Vision-Language adaptation of [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) (`310M`)**, pairing a fully unfrozen [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) (`85.8M`) vision encoder with a **100% Frozen-Base + LoRA (`r=32, α=32`)** language adapter (**`~412M` total parameters**).

> **What's New in `v1.0` (Graduated from `v1.0-preview`)**
> - **2.5× Cleaned Bilingual Corpus**: Scaled from `590K` to **`1,498,539`** strictly deduplicated & audited multimodal samples (internal `v1.1-Soup`, 4-checkpoint FP32 Model Soup over `step 10,500–11,250`, 45 consecutive monotonic `val_loss` drops `1.7580 → 1.1670`, `0` NaN).
> - **9/9 Full-Split Benchmark Sweep (`34,567` total items)**: **`DocVQA +9.83%`** (`42.71%`), **`MMBench-CN +7.90%`** (`47.24%`, CircularEval `+10.15%`), **`OCRBench +7.00%`** (`34.30%`), **`TextVQA +3.93%`** (`43.56%`), **`POPE Macro F1 +1.15`** (`79.40`).
> - **Real iPhone 17 Pro Offline Deployment**: Ready-to-run **`MNN 3.6.2`** packages (`mnn/int8_512/` & `mnn/int4_384/`), **`0.29s`** end-to-end multimodal latency (`218–264 tok/s` decode, `579 MB` RAM), plus a zero-patch `MNNLLMChat` Xcode project and 9-turn offline demo video.

---

## Key Highlights

- **Dual-Mode Zero-Degradation Pure Text (`model.safetensors`, `198 MB`)**: Base `MNN-Pocket-0.3B` stays **100% frozen**. On pure-text turns (`image=None`), `vlm.set_lora_enabled(False)` bypasses all 196 LoRA adapters for **exact `0.00%` text forgetting**. Even with LoRA permanently merged (`model_merged.safetensors`, `860 MB`), logic-trap and unknown-event refusal probes (`2029 Olympics`) improve over the base model.
- **Native Dynamic Aspect Ratio (`NaFlex-AnyRes`)**: Preserves original aspect ratios (mobile screenshots, wide terminals, A4 documents) via `SigLIP2-NaFlex` + `2×2 Pixel Shuffle` + learnable 2D `image_newline` & `tile_sep`.
- **Two Ready-to-Run MNN On-Device Packages**:
  - **`mnn/int8_512/` (Recommended for 8GB+ phones, `~401 MB` LLM+Visual)**: `INT8` LLM + `512×512 W8` Visual — dramatically higher OCR & code-log accuracy on `0.3B` than INT4.
  - **`mnn/int4_384/` (Ultra-compact, `~258 MB` tied)**: `INT4` LLM + `384×384 W8` Visual (plus `288×512`, `512×288`, `512×512` buckets) — `0.29s` end-to-end on iPhone 17 Pro (`579 MB` physical footprint).

---

## Benchmarks (100% Full Official Splits, `34,567` Items, Apple Silicon MPS `bf16`, Greedy)

Evaluated with `eval_benchmark.py` (`v2.0-official`, `PyTorch 2.16.0`, `0` MPS glitches):

| Benchmark | Full Split Size | Official Metric | `v1.0-preview` (`590K`) | **`v1.0` (`1.50M` Soup)** | Gain vs Preview |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`DocVQA`** | `5,349` | Official ANLS *(raw)* | `32.88%` *(`26.84%`)* | **`42.71%`** *(`35.92%`)* | **`+9.83%`** |
| **`MMBench-CN`** | `4,329` | Gen Acc *(CircularEval)* | `39.34%` *(`13.60%`)* | **`47.24%`** *(`23.75%`)* | **`+7.90%`** *(+10.15% circ)* |
| **`OCRBench`** | `1,000` | Official Acc (`pts`) | `27.30%` (`273`) | **`34.30%`** (`343`) | **`+7.00%`** |
| **`TextVQA`** | `5,000` | EvalAI 10-Annotator | `39.63%` | **`43.56%`** | **`+3.93%`** |
| **`MMStar`** | `1,500` | Gen / LP Acc | `29.07%` / `27.07%` | **`30.53%`** / `27.47%` | **`+1.46%`** |
| **`ChartQA`** | `2,500` | Relaxed Acc *(aug / hum)* | `43.12%` *(`62.6% / 23.6%`)* | **`43.80%`** *(`64.8% / 22.8%`)* | **`+0.68%`** |
| **`POPE`** | `9,000` | 3-Split Acc / **Macro F1** | `76.82%` / `78.25` | `75.92%` / **`79.40`** | **`+1.15` F1** |
| **`AI2D`** *(new)* | `3,088` | Gen / LP Acc | `~28.0%` *(n=100)* | **`34.07%`** / `28.50%` | **`+6.07%`** |
| **`InfoVQA`** *(new)* | `2,801` | Official ANLS *(raw)* | `~12.8%` *(n=100)* | **`14.10%`** *(`9.69%`)* | **`+1.26%`** |

- **`OCRBench` Full Subtask Breakdown (`343 / 1000`)**: `Regular 78.0%`, `Artistic 68.0%`, `Irregular 54.0%`, `Scene VQA 51.0%`, `Handwriting 44.0%`, `Digit String 44.0%` *(vs 14% in preview)*, `Non-Semantic 30.0%`, `Doc VQA 25.0%`, `KIE 16.0%` *(vs 8.5%)*, `HMER 0.0%`.
- **iPhone 17 Pro (`A19 Pro`, 4-thread CPU + SME2, MNN 3.6.2 `int4_384`)**: `0.29s` end-to-end multimodal (`139ms` visual + `101ms` prefill + `46ms` decode @ **`218 tok/s`**), `579 MB` physical footprint.

---

## Quickstart (PyTorch)

```bash
pip install "torch>=2.13" "transformers>=4.51.0" safetensors pillow huggingface_hub

# Download lightweight 198 MB LoRA adapter package (skip optional merged/mnn folders)
hf download Hippo0x0/MNN-Pocket-0.3B-VL \
  --exclude "model_merged.safetensors" "mnn/*" \
  --local-dir ./MNN-Pocket-0.3B-VL

# Image QA (LoRA ON)
python3 MNN-Pocket-0.3B-VL/chat_vlm.py \
  --ckpt MNN-Pocket-0.3B-VL/model.safetensors \
  --image MNN-Pocket-0.3B-VL/demo_cases/demo_v11_artistic_text.jpg \
  --prompt "What artistic text is written on this neon sign?"

# Pure-text mode (LoRA OFF — exact 0.00% base degradation)
python3 MNN-Pocket-0.3B-VL/chat_vlm.py \
  --ckpt MNN-Pocket-0.3B-VL/model.safetensors \
  --prompt "书店进了一批 240 本书，第一天卖了四分之一，第二天比第一天多卖 15 本，还剩多少本？"
```

> **Note for Apple Silicon MPS users**: Upgrade to `PyTorch >= 2.13` (fixes upstream PyTorch MPS `non_blocking=True` UAF issue `#189690`); `vlm_model.py` also guards older PyTorch versions automatically.

---

## Known Limitations & Roadmap

- **Resolution / Token Budget**: `2×2` Pixel Shuffle (`144` tokens/tile) limits multi-tile high-res throughput on dense A4 documents compared to `4×4` (`64` tokens/tile) models like `SmolVLM2-500M`. Planned for **`v2.0`** (`4×4` compression + stronger backbone).
- **Specific Edge Cases**: Multi-step no-CoT arithmetic on `ChartQA-human` (`22.8%`), English 4-choice option-position bias on `AI2D/MMStar`, occasional over-refusal on tall `(3, 1)` mobile screenshots, and higher quantization sensitivity under `INT4` (use `mnn/int8_512/` for best on-device OCR).
- **License**: 100% **Apache-2.0**. All demo images are copyright-free or synthetically generated with fictitious data.
