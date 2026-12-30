# MNN-Pocket-0.3B-VL (`v1.0`)

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MNN--Pocket--0.3B--VL-yellow)](https://huggingface.co/Hippo0x0/MNN-Pocket-0.3B-VL)
[![iPhone 17 Pro Demo](https://img.shields.io/badge/iPhone%2017%20Pro-62s%20Offline%20Demo-blue)](ios/Pocket-VL-v1.0-iPhone17Pro-9Turns.mp4)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**MNN-Pocket-0.3B-VL (`v1.0`)** is a lightweight, 100% **Apache-2.0** bilingual (Chinese & English) on-device Vision-Language Model extending [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) (`310.0M`, **100% frozen**) with [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) (`85.84M`) via dynamic **2×2 Pixel Shuffle + Bucketed `NaFlex-AnyRes`** (`3.56M`) and a **Frozen-Base LoRA (`r=32, α=32`, `14.34M`)** language adapter (**`413.7M` unmerged / `399.3M` merged**).

[**Watch the 62-second 9-Turn iPhone 17 Pro Offline Demo (`ios/Pocket-VL-v1.0-iPhone17Pro-9Turns.mp4`)**](ios/Pocket-VL-v1.0-iPhone17Pro-9Turns.mp4)

Running 100% offline on an **iPhone 17 Pro** (`MNN 3.6.2`, 4-thread CPU + SME2, `mnn/int8_512` greedy decoding), the model continuously completes 9 turns across artistic neon OCR, 4-line dark terminal stack-trace extraction, tilted blurry Chinese waybill recognition, receipt KIE, absent-field anti-hallucination refusal, 4-row Chinese table-to-Markdown conversion, cross-lingual (ZH → EN) multi-turn camera QA, and sports recognition.

<a href="ios/Pocket-VL-v1.0-iPhone17Pro-9Turns.mp4"><img src="ios/iphone-chat-preview.png" alt="Bilingual camera QA in MNNLLMChat on iPhone 17 Pro" width="360"></a>

[Watch 62s iPhone 17 Pro Video](ios/Pocket-VL-v1.0-iPhone17Pro-9Turns.mp4) · [Download PyTorch, MNN & GGUF Weights](https://huggingface.co/Hippo0x0/MNN-Pocket-0.3B-VL) · [Build the Zero-Patch iOS App](ios/README.md) · [`llama.cpp` GGUF Guide (Patched Fork)](gguf/README.md)

Beyond model weights, this repository provides a **fully reproducible, single-GPU sub-billion VLM training, evaluation & MNN mobile export scaffold** engineered for preemptible cloud GPUs (`~280` Colab Compute Units end-to-end across `520K` alignment + `1.50M` cleaned bilingual SFT samples).

---

## Highlights

- **Zero-Degradation Dual-Mode Pure Text (`model.safetensors`, `198 MB`)**: Base `MNN-Pocket-0.3B` weights stay **100% untouched**. On pure-text turns (`image=None`), `vlm.set_lora_enabled(False)` bypasses all 196 LoRA adapters for **bit-exact `0.000000` logit parity** with the official base LLM (`55.2 tok/s` on Apple Silicon MPS). A single-file merged build (`model_merged.safetensors`, `860 MB`) is also published for vision-only convenience *(note: permanently merging visual LoRA into a `0.3B` LLM degrades open-ended text translation, strict formatting, and multi-turn chat — see Pure-Text Retention below)*.
- **2.5× Cleaned Bilingual Corpus & FP32 Model Soup (`v1.0`)**: Scaled from `590K` (`v1.0-preview`) to **`1,498,539`** strictly deduplicated & audited multimodal samples, achieving 45 consecutive monotonic validation-loss drops (`1.7580 → 1.1670`, `0` NaN) and FP32 Model Soup averaging (`model_soup.py`) over `step 10,500–11,250`.
- **Two Ready-to-Run MNN Mobile Packages + Zero-Patch `MNNLLMChat` iOS Client ([`ios/MNNLLMChat/`](ios/MNNLLMChat/))**:
  - `mnn/int8_512/` (`~401 MB`, recommended): High-precision bilingual OCR, code logs & Markdown tables (`0.26s–0.37s` short visual QA, `~1,500+ tok/s` prefill, `96–126 tok/s` decode on iPhone 17 Pro).
  - `mnn/int4_384/` (`~258 MB`, ultra-compact + 4 separable visual buckets): `0.29s` end-to-end camera QA (`218 tok/s` decode) in `579 MB` physical RAM.
  - `gguf/` (`llama.cpp` `libmtmd`, `~315 MB`): `MNN-Pocket-0.3B-VL-Q4_K_M.gguf` (`223 MB`) + `mmproj-MNN-Pocket-0.3B-VL-Q8_0.gguf` (`92 MB`, native dynamic aspect-ratio `NaFlex`, `clip.projector_type = pocketvl`). **Image inference (`--mmproj`) requires our patched fork [`Hippo0x0/llama.cpp@feature/pocket-vl-mtmd`](https://github.com/Hippo0x0/llama.cpp/tree/feature/pocket-vl-mtmd)** (see [`gguf/README.md`](gguf/README.md)).
- **Native Aspect-Ratio `NaFlex-AnyRes` + `2×2` Pixel Shuffle**: Preserves 9:16 mobile screenshots, 16:9 terminals, and portrait documents without aspect-ratio distortion, grouping `576` vs `1024`-patch tiles into separate ViT buckets (~3× ViT self-attention FLOPs saved) with learnable 2D `image_newline` and `tile_sep` tokens.
- **Deterministic `.npz` Byte-Offset Tar Index (`tar_index_dataset.py`) & 5-Gate Verification (`verify_training_gates.py`)**: Scans WebDataset `.tar` shards once into an `O(1) seek+read` offset table (`0.000%` duplicate samples across chunked `--resume` restarts), guarded by 5 executable pre-training assertions.

---

## Architecture

| Component | Backbone / Module | Params | Precision & Training Mode |
| :--- | :--- | :---: | :--- |
| **Vision Encoder** | `google/siglip2-base-patch16-naflex` (12L, dynamic spatial shapes) | `85.84M` | Unfrozen (`12/12` layers, FP32 master weights) |
| **Projector** | `NaFlexPixelShuffleProjector` (`2×2` Shuffle + 2L GELU MLP + RMSNorm + 2D `image_newline` / `tile_sep`) | `3.56M` | Unfrozen (FP32 master weights) |
| **LLM Backbone** | `taobao-mnn/MNN-Pocket-0.3B` (`28L × 896d` Qwen3, 32K context) | `310.0M` | **100% Frozen** |
| **LLM LoRA** | Zero-dependency `LoRALinear` on `q/k/v/o/gate/up/down` (`r=32, α=32, dropout=0.05`, 196 layers) | **`14.34M`** | Unfrozen (FP32 master weights) |

---

## Quickstart (PyTorch, Gradio & iOS)

```bash
git clone https://github.com/Hippo0x0/MNN-Pocket-0.3B-VL.git
cd MNN-Pocket-0.3B-VL
pip install -r requirements.txt

# Download the 198 MB LoRA+Vision+Projector checkpoint from Hugging Face
# (Base MNN-Pocket-0.3B & SigLIP2-NaFlex are fetched automatically on first run)
hf download Hippo0x0/MNN-Pocket-0.3B-VL model.safetensors --local-dir .

# 1. Image QA (LoRA ON)
python3 chat_vlm.py --ckpt model.safetensors \
  --image demo_cases/demo_v11_artistic_text.jpg \
  --prompt "What artistic text is written on this neon sign?"

# 2. Pure-text QA (LoRA OFF -> exact 0.00% base degradation)
python3 chat_vlm.py --ckpt model.safetensors \
  --prompt "书店进了一批 240 本书，第一天卖了四分之一，第二天比第一天多卖 15 本，还剩多少本？"

# 3. Launch local Gradio Web UI (with Vision / Pure-Text LoRA-OFF switch)
pip install -r hf_space/requirements.txt
POCKET_CHECKPOINT="$PWD/model.safetensors" python3 hf_space/app.py
```

For physical iPhone build & deployment instructions (zero manual patching required), see **[`ios/README.md`](ios/README.md)**.

---

## Benchmarks (`v1.0`, 100% Full Public Splits, Apple Silicon MPS `bfloat16`, Greedy)

All 9 multimodal benchmarks (**`34,567` total items**) and 5 pure-text benchmarks (**`7,194` total items**) are evaluated on 100% full official splits via `eval_benchmark.py` (`v2.0-official`, `PyTorch 2.16.0`) and `eval_llm_retention.py --full`, saving per-item `.predictions.jsonl` logs for zero-GPU offline auditing (`--rescore-jsonl`).

### 1. Multimodal Benchmarks (`34,567` Full-Split Items: `v1.0-preview` vs `v1.0`)

| Benchmark | Full Split Size | Official Metric | `v1.0-preview` (`590K`) | **`v1.0` (`1.50M` Soup)** | Gain vs Preview |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`DocVQA`** (`val`) | `5,349` | Official ICDAR `ANLS` *(raw punct)* | `32.88%` *(`26.84%`)* | **`42.71%`** *(`35.92%`)* | **`+9.83%`** |
| **`MMBench-CN`** (`dev`) | `4,329` | Gen Acc *(`4× CircularEval` / LP)* | `39.34%` *(`13.60%`)* | **`47.24%`** *(`23.75%` / `32.34%`)* | **`+7.90%`** *(+10.15% circ)* |
| **`OCRBench`** (`test`) | `1,000` | Official Subtask-Aware (`pts`) | `27.30%` (`273`) | **`34.30%`** (`343`) | **`+7.00%`** |
| **`AI2D`** (`test`) | `3,088` | Gen / LP Acc | `~28.0%` *(n=100)* | **`34.07%`** / `28.50%` | **`+6.07%`** |
| **`TextVQA`** (`val`) | `5,000` | Official EvalAI 10-Annotator LOO | `39.63%` | **`43.56%`** | **`+3.93%`** |
| **`MMStar`** (`val`) | `1,500` | Bilingual-Safe MCQ (`Gen` / `LP`) | `29.07%` / `27.07%` | **`30.53%`** / `27.47%` | **`+1.46%`** |
| **`InfoVQA`** (`val`) | `2,801` | Official ICDAR `ANLS` *(raw punct)* | `~12.8%` *(n=100)* | **`14.10%`** *(`9.69%`)* | **`+1.26%`** |
| **`ChartQA`** (`test`) | `2,500` | Relaxed `@5%` *(Aug / Human)* | `43.12%` *(`62.6% / 23.6%`)* | **`43.80%`** *(`64.8% / 22.8%`)* | **`+0.68%`** |
| **`POPE`** (`3 splits`) | `9,000` | Macro Gen Acc / **Macro F1** | `76.82%` / `78.25` | `75.92%` / **`79.40`** | **`+1.15` F1** |

- **`OCRBench` Full 10-Subtask Breakdown (`343 / 1000`)**: `Regular 78.0%`, `Artistic 68.0%`, `Irregular 54.0%`, `Scene VQA 51.0%`, `Handwriting 44.0%`, `Digit String 44.0%` *(vs 14.0% in preview)*, `Non-Semantic 30.0%` *(vs 16.0%)*, `Doc VQA 25.0%`, `KIE 16.0%` *(vs 8.5%)*, `HMER 0.0%`.
- **`POPE` Per-Split (`3,000` each)**: `Random 80.47% (F1 82.54)`, `Popular 75.73% (F1 79.19)`, `Adversarial 71.57% (F1 76.46)`.

### 2. Pure-Text Retention (`7,194` Questions: Official Base vs Full-SFT vs Merged LoRA)

| Deployment / Training Mode | `C-Eval` All 52 Subj (`1,346`)<br/>*Option-LL / Letter-Logit* | `ARC-Easy` Full Test (`2,376`) | `ARC-Challenge` Full Test (`1,172`) | `HellaSwag` Val (`2,000`) | **`GSM8K` Math CoT (`300`)** | Open-Ended & Refusal Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Official Base (`= LoRA-OFF`)** | **`29.87%`** / `24.44%` | `42.63%` | `29.52%` | `29.85%` | `39.67%` | **100% Bit-Exact Base (`0.000000` logit diff)** |
| *Ref: Full-SFT (`step 1,580`)* | `28.90%` / `32.62%` | `45.92%` | `30.46%` | `31.90%` | `31.00%` *(`-8.67%`)* | CoT degraded & 2029 Olympics refusal lost |
| **`v1.0` Merged (`model_merged`)** | `28.23%` / **`26.30%`** *(+1.86%)* | `40.91%` | `27.30%` | **`31.10%`** *(+1.25%)* | **`36.67%`** *(`-29.5%` CoT len)* | **MCQA & math preserved, but free-form text degrades** (use `LoRA-OFF`) |

> [!WARNING]
> **Pure-Text Degradation in Merged Weights (`model_merged.safetensors`, `mnn/*`, merged `gguf`)**:  
> While merged weights preserve multiple-choice (`C-Eval`, `HellaSwag`) and `GSM8K` accuracy, permanently folding `14.34M` visual/OCR LoRA weights into a `0.3B` (`896d`) backbone significantly degrades **open-ended text generation**: `EN↔ZH` translation tends to echo input text verbatim due to OCR supervision bias, strict format compliance (`IFEval`-style lists/JSON/code) drops markedly, and multi-turn pure-text chat becomes terse or leaks VQA refusal templates.  
> For applications mixing **image QA with pure-text chat, translation, or summarization**, always use unmerged **`model.safetensors`** (`LoRA-OFF` on text turns) in PyTorch, or export an untouched base LLM GGUF + standalone visual LoRA via `python3 export_gguf.py --separate-lora` and enable `llama_set_adapters_lora` **only on image turns** (`0.00%` pure-text loss).

### 3. Landscape Comparison vs. Sub-Billion Edge VLMs (`256M – 800M`)

| Model | Params | Open Data / Compute | `OCRBench` | `TextVQA` | `DocVQA` | `ChartQA` | `MMBench-CN` | `POPE` | `MMStar` | Pure-Text Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`MNN-Pocket-0.3B-VL` (`v1.0`)** | **399M** *(414M LoRA)* | **`1.50M` / `~280` CU** | **`34.3%`** *(Reg `78%`)* | **`43.6%`** | **`42.7%`** | **`43.8%`** | **`47.2%`** | **`75.9%` (`F1 79.4`)** | **`30.5%`** | **Exact `0%` loss (LoRA-OFF)** |
| `MNN-Pocket-0.3B-VL` (`v1.0-preview`) | 399M *(414M LoRA)* | `590K` / `<100` CU | `27.3%` | `39.6%` | `32.9%` | `43.1%` | `39.3%` | `76.8%` (`F1 78.3`) | `29.1%` | Exact `0%` loss (`GSM8K 43.3%` merged) |
| `SmolVLM2-256M` (HF) | 256M | Multi-stage 10M+ | `52.6%` | `49.9%` | `58.3%` | `55.8%` | EN-centric | — | `34.6%` | Full-SFT (pure-text degraded) |
| `SmolVLM2-500M` (HF) | 507M | Multi-stage 10M+ | `61.0%` | `60.5%` | `70.5%` | `63.2%` | EN-centric | — | `38.3%` | Full-SFT (`GSM8K 4.0%` measured) |
| `LFM2-VL-450M` (Liquid AI) | 450M | Multi-stage 10M+ | `65.7%` | — | — | — | EN-centric | `83.8%` | `40.9%` | Full-SFT (English-centric) |
| `FastVLM-0.5B` (Apple) | ~500M+ | Multi-stage 10M+ | `63.9%` | `64.5%` | `82.5%` | `76.0%` | EN-centric | — | — | Full-SFT (English-centric) |

On the same Apple Silicon Mac (`bfloat16`, greedy), `MNN-Pocket-0.3B-VL` decodes **`2.02×` faster** on `640×480` frames (`32.9` vs `16.3 tok/s`) and **`11.1×` faster** on `1440×2020` portrait documents (`15.5` vs `1.4 tok/s`, completing all `34,567` benchmark items with `0` MPS OOM), while preserving **`~10×` higher `GSM8K` math reasoning** and clean refusal on non-existent events (`2029 Summer Olympics`).

---

## Reproducible Training & Verification Pipeline

| File | Purpose |
| :--- | :--- |
| `vlm_model.py` | `Pocket03BVLM`, `NaFlexPixelShuffleProjector` (`2×2` + 2D `image_newline` / `tile_sep`), and pure-PyTorch `LoRALinear` |
| `anyres_tiling.py` | Two-tier adaptive `NaFlex-AnyRes` crop grid selector & patch-budget ViT bucketing |
| `prepare_data_wds.py` | Streaming WebDataset `.tar` shard builder for Stage-V1 alignment & Stage-V2/V3 multimodal SFT |
| `prepare_zh_ocr_wds.py` | Chinese/English OCR, document, table, KIE, terminal log & anti-hallucination refusal shard builder |
| `tar_index_dataset.py` | One-pass `.npz` byte-offset tar indexer (`O(1) seek+read`, deterministic global I.I.D. permutation) |
| `verify_training_gates.py` | 5-Gate pre-training verification suite (`python3 verify_training_gates.py --mode local`) |
| `train_vlm.py` | FP32-master trainer supporting Stage-V1, Full-SFT, and Frozen-LLM LoRA (`--stage v1_0_lora`) with exact `--resume` |
| `model_soup.py` | Uniform FP32 checkpoint averaging utility across tail cosine-annealed checkpoints |
| `eval_benchmark.py` | 9-task public multimodal evaluator (`DocVQA`, `MMBench-CN`, `OCRBench`, `TextVQA`, `ChartQA`, `POPE`, `MMStar`, `AI2D`, `InfoVQA`) |
| `eval_llm_retention.py` | Pure-text retention A/B evaluator (`C-Eval`, `ARC-Easy`, `ARC-Challenge`, `HellaSwag`, `GSM8K`, bilingual probes) |
| `export_hf.py` / `export_mnn.py` / `export_gguf.py` | `.safetensors` (LoRA + `--merge-lora`), separable 4-bucket `MNN`, and `llama.cpp` GGUF (`--separate-lora` for zero-degradation dynamic LoRA) exporters |

```bash
# 1. Run all 5 automated pre-training gates locally on CPU (~10s)
python3 verify_training_gates.py --mode local

# 2. Stage-V1 Projector Alignment (freeze Vision & LLM, train 3.56M projector on 520K samples)
python3 train_vlm.py --stage v1 --shard-dir ./shards_v1 --out-dir ./checkpoints/v1 \
  --max-num-patches 576 --batch-size 16 --grad-accum 8 --lr 1e-3 --total-steps 4062

# 3. Stage-V1.0-LoRA Joint SFT (1.50M cleaned bilingual samples, LoRA r=32 + full Vision + AnyRes)
python3 train_vlm.py --stage v1_0_lora --llm-lora-r 32 --llm-lora-alpha 32 --llm-lora-dropout 0.05 \
  --shard-dir ./shards_v1_1 --index-file ./index_v1_1_clean.npz --auto-build-index \
  --projector-ckpt ./checkpoints/v1/best_pocket_vl_v1_bf16.pt --out-dir ./checkpoints/v1_0_lora \
  --anyres --use-image-newline --max-num-patches 1024 --tile-max-patches 576 \
  --batch-size 4 --grad-accum 32 --lr 1e-4 --llm-lr 5e-5 --vision-lr 2e-5 \
  --unfreeze-vision-layers -1 --total-steps 11703 --grad-ckpt --resume

# 4. FP32 Model Soup & Release Export
python3 model_soup.py --ckpts checkpoints/v1_0_lora/step_{10500,10750,11000,11250}.pt \
  --out checkpoints/v1_0_lora/soup_tail4_bf16.pt
python3 export_hf.py --ckpt checkpoints/v1_0_lora/soup_tail4_bf16.pt --out-dir ./hf_release_v1.0 --merge-lora
```

---

## Known Limitations & Roadmap

### Known Limitations (`v1.0`)
1. **Visual Token Compression (`2×2` vs `4×4`)**: `2×2` Pixel Shuffle (`144` tokens per `384²` tile) caps multi-tile patch budgets on ultra-dense A4 documents compared to `4×4` (`64` tokens/tile) models.
2. **`0.3B` Tail Boundaries**: Complex mathematical formula LaTeX (`OCRBench HMER 0.0%`), multi-step no-CoT arithmetic on `ChartQA-human` (`22.8%`), and `4× CircularEval` option-position bias (`23.75%` vs `47.24%` single-pass). On mobile MNN, prefer `mnn/int8_512/` (`~401 MB`) over `mnn/int4_384/` (`~258 MB`) when dense OCR accuracy is critical.
3. **Generative Text Drift When LoRA Is Permanently Merged**: Static merged builds (`model_merged.safetensors`, `mnn/*`, `MNN-Pocket-0.3B-VL-Q4_K_M.gguf`) are intended for dedicated image/OCR pipelines; on pure-text turns they exhibit OCR copy-echo on translation, shorter replies, and weaker strict format compliance / multi-turn chat stability. Hybrid text+vision apps should dynamically disable LoRA on text-only turns (`model.safetensors` in PyTorch or `export_gguf.py --separate-lora` in `llama.cpp`).

### Roadmap (`v1.1` → `v2.0`)
- **`v1.1` — Targeted Cosine Annealing (OCR / KIE / Chart Tail Boost)**: Low-LR targeted annealing over curated high-difficulty mixtures (`KIE` receipts & tilted waybills, `ChartQA-human` arithmetic/CoT, `DocVQA` fine print, `HMER` mathematical formulas, and 15-character digit strings) to close the OCR/document gap toward `SmolVLM2-256M` while preserving `0.00%` pure-text forgetting.
- **`v2.0` — Stage-3 Architecture Upgrade (`4×4` Visual Compression & Multi-Image)**: Upgrade the projector from `2×2` to **`4×4` Pixel Shuffle (`64` tokens/tile, `2.25×` token reduction)** for higher-resolution multi-tile `NaFlex-AnyRes` documents under the same mobile latency/RAM budget, paired with a stronger on-device backbone and native multi-image `<|img_start|>/<|img_end|>` support.
- **Mobile MNN Ecosystem**: Dynamic runtime aspect-ratio bucket switching (`384` / `512` / `288x512` / `512x288`) inside `MNNLLMChat` and Android `MNNLLMChat` parity.

## License

Released under the [Apache-2.0 License](LICENSE). Base models [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) and [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) are both licensed under Apache-2.0.
