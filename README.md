# MNN-Pocket-0.3B-VL (`v1.0-preview`)

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MNN--Pocket--0.3B--VL-yellow)](https://huggingface.co/Hippo0x0/MNN-Pocket-0.3B-VL)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**MNN-Pocket-0.3B-VL** is a lightweight, 100% **Apache-2.0** bilingual (Chinese & English) Vision-Language Model extending [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) (`310M`) with [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) (`85.8M`) via dynamic **2×2 Pixel Shuffle + Bucketed `NaFlex-AnyRes`** and a **Frozen-Base Conservative LoRA (`r=32, α=32`)** adapter (**`~412M` total parameters**).

[**Watch the 17-second iPhone 17 Pro demo**](demo_cases/Pocket-VL-iPhone17Pro-ZH-EN.mp4)

The model answers a question in Chinese about a camera, follows up in English, then identifies the sport in a second photo. Both sample images were sent automatically in a custom build of [MNN Chat for iOS](https://github.com/alibaba/MNN/tree/3.6.2/apps/iOS/MNNLLMChat). All three replies were generated on the phone.

<a href="demo_cases/Pocket-VL-iPhone17Pro-ZH-EN.mp4"><img src="demo_cases/iphone-chat-preview.png" alt="Chinese camera question and English baseball question in MNN Chat on iPhone 17 Pro" width="480"></a>

[Replay the chat by turn](https://huggingface.co/spaces/Hippo0x0/MNN-Pocket-0.3B-VL) · [Download the quantized MNN package](https://huggingface.co/Hippo0x0/MNN-Pocket-0.3B-VL/tree/main/mnn/MNN-Pocket-0.3B-VL) · [Build the iOS chat demo](ios/README.md) · [Run the interactive demo locally](#interactive-demo)

Beyond model weights, this repository provides a **fully reproducible, single-GPU sub-billion VLM training & verification scaffold** engineered for preemptible cloud GPUs (`<100` Colab Compute Units end-to-end).

---

## Highlights

- **Zero-Degradation Dual-Mode Pure Text (`model.safetensors`, `198 MB`)**: Base `MNN-Pocket-0.3B` weights stay **100% untouched**. On pure-text turns (`image=None`), `vlm.set_lora_enabled(False)` short-circuits all 196 LoRA adapters for **bit-exact `0.000000` logit parity** with the official base LLM (`55.2 tok/s` on Apple Silicon MPS). An optional single-file merged build (`model_merged.safetensors`, `860 MB`) is also provided.
- **Native Aspect-Ratio `NaFlex-AnyRes` + `2×2` Pixel Shuffle**: Preserves 9:16 mobile screenshots, 16:9 terminals, and portrait documents without aspect-ratio distortion, grouping `576` vs `1024`-patch tiles into separate ViT buckets (~3× ViT self-attention FLOPs saved) with learnable 2D `image_newline` and `tile_sep` tokens.
- **Deterministic `.npz` Byte-Offset Tar Index (`tar_index_dataset.py`)**: Scans WebDataset `.tar` shards once into a ~6 MB `.npz` offset table (`O(1) seek+read`), turning `step → sample_ids` into a pure mathematical bijection (**`0.000%` duplicate samples across arbitrary chunked `--resume` restarts** and true global I.I.D. multi-source mixing).
- **Automated 5-Gate Pre-Training Verification (`verify_training_gates.py`)**: Hard executable assertions covering corrupt-record rejection, multi-chunk zero-duplicate traversal, `Train == Eval` prefix parity, FP32 master weight update ratios (preventing BF16 `<0.5 ULP` underflow), and `6-step == 3+3 --resume` equivalence.
- **Digit-Exempt OCR Repetition Guard (`chat_vlm.py`)**: Prevents BPE single-digit tokenization (`0–9`) from suffering silent digit deletion (`2026 → 206`) under repetition penalty while remaining safe with `inputs_embeds` on Apple Silicon MPS.

---

## Architecture

| Component | Backbone / Module | Params | Precision & Training State (`v1.0-LoRA`) |
| :--- | :--- | :---: | :--- |
| **Vision Encoder** | `google/siglip2-base-patch16-naflex` (12L, patch 16) | `85.8M` | Unfrozen (`12/12` layers, FP32 master weights) |
| **Projector** | `NaFlexPixelShuffleProjector` (`2×2` Shuffle + 2L GELU MLP + RMSNorm + 2D `image_newline` / `tile_sep`) | `3.56M` | Unfrozen (FP32 master weights) |
| **LLM Backbone** | `taobao-mnn/MNN-Pocket-0.3B` (`28L × 896d` `Qwen3ForCausalLM`, 32K ctx) | `310.0M` | **100% Frozen** (`bfloat16` in VRAM, FP32 `rotary_emb.inv_freq`) |
| **LLM LoRA** | Zero-dependency `LoRALinear` on `q/k/v/o/gate/up/down` (`r=32, α=32, dropout=0.05`) | `14.34M` | Unfrozen (FP32 master weights) |

---

## Quickstart (Inference & Demo)

```bash
git clone https://github.com/Hippo0x0/MNN-Pocket-0.3B-VL.git
cd MNN-Pocket-0.3B-VL
pip install -r requirements.txt

# Download the 198 MB LoRA+Vision+Projector checkpoint from Hugging Face
# (Base MNN-Pocket-0.3B & SigLIP2-NaFlex are fetched automatically on first run)
hf download Hippo0x0/MNN-Pocket-0.3B-VL model.safetensors --local-dir .

# 1. Run 3-case showcase (scene OCR + bilingual QA + anti-hallucination refusal + LoRA-OFF text)
python demo_cases/run_showcase.py

# 2. Interactive CLI (/image <path>, /noimage, /quit)
python chat_vlm.py --image demo_cases/demo_camera_dakota.jpg
```

### Python API

```python
from pathlib import Path
from chat_vlm import generate_reply, load_pocket_vlm, pick_device

device = pick_device("auto")
vlm, tok, img_proc = load_pocket_vlm(Path("model.safetensors"), device)

# Multimodal turn (LoRA automatically ON)
ans_img, _, _ = generate_reply(
    vlm, tok, img_proc,
    "What brand is written on the top-left of this camera?",
    Path("demo_cases/demo_camera_dakota.jpg"),
    device,
)

# Pure-text turn (image_path=None -> LoRA automatically OFF, 100% bit-exact base LLM)
ans_txt, _, _ = generate_reply(
    vlm, tok, img_proc,
    "计算：(17 + 28) × 3 - 15 等于多少？请写出分步过程。",
    None,
    device,
)
```

---

## Benchmarks (`v1.0-preview`, `step 4,610`, 100% Full Public Splits, Apple Silicon MPS `bfloat16`, Greedy)

All 7 multimodal benchmarks (**`28,678` total items, 100% full official splits**) and 5 pure-text benchmarks (**`7,194` total items**) are evaluated with `eval_benchmark.py` (`v2.0-official`) and `eval_llm_retention.py --full`, saving per-item `.predictions.jsonl` logs for zero-GPU offline auditing (`--rescore-jsonl`).

### 1. Multimodal Benchmarks (100% Full Splits + Identical-ID `v0.1` Calibration)

| Benchmark | Official Metric | **100% Full Split (`v1.0-preview`)** | Stratified `n=200/500` (`v0.1` → `v1.0-preview`, Same IDs) | Key Subtask Breakdown (`100% Full Split`) |
| :--- | :--- | :---: | :---: | :--- |
| **`OCRBench`** (`test`, `1,000`) | Official Subtask-Aware (`HME100k` exact) | **`27.30%`** (`273` pts) | `15.33%` → **`27.67%`** *(n=300)* | `Regular 66.0%`, `Artistic 64.0%`, `Irregular 48.0%`, `Handwriting 44.0%`, `Scene VQA 43.0%`, `Doc VQA 22.0%`, `Non-Semantic 16.0%`, `Digits 14.0%`, `KIE 8.5%`, `HMER 0.0%` |
| **`ChartQA`** (`test`, `2,500`) | Official Relaxed Acc (`@5%`) | **`43.12%`** *(Year-exact: `39.44%`)* | `7.50%` → **`38.00%`** | `Augmented (1,250):` **`62.64%`** \| `Human (1,250):` **`23.60%`** |
| **`TextVQA`** (`val`, `5,000`) | Official EvalAI 10-Annotator LOO | **`39.63%`** | `23.00%` → **`44.00%`** | Preserves decimals (`1.2 ≠ 12`), no substring max-pooling |
| **`DocVQA`** (`val`, `5,349`) | Official ICDAR `ANLS (τ=0.5)` | **`32.88%`** *(Raw punct: `26.84%`)* | `6.54%` → **`37.96%`** | Standard `lmms-eval` trailing sentence-period strip |
| **`POPE`** (`Full`, `9,000`) | 3-Split Macro Acc / F1 (`Gen`) | **`76.82%` / F1 `78.25`** *(LP: `75.76%`)* | `73.63%` → **`76.12%`** *(n=201)* | `Random (3,000):` **`79.87%` (F1 `80.51`)** \| `Popular (3,000):` **`78.27%`** \| `Adversarial (3,000):` **`72.33%`** |
| **`MMBench-CN`** (`dev`, `4,329`) | Vanilla Gen / `4× CircularEval` | **`39.34%`** *(Circular: `13.60%`)* | `40.80%` → **`40.60%`** *(n=500)* | `1,162` base items across `4,329` rotated rows |
| **`MMStar`** (`val`, `1,500`) | Bilingual-Safe MCQ (`Gen` / `LP`) | **`29.07%`** (`Gen`) / `27.07%` (`LP`) | `29.87%` → **`29.07%`** *(Full)* | `Coarse 35.6%`, `Logical 32.0%`, `Math 30.8%`, `Sci&Tech 30.4%`, `Instance 26.8%`, `Fine-grained 18.8%` |

### 2. Pure-Text Retention (`7,194` Questions: Official Base vs Full-SFT vs `v1.0-preview`)

| Deployment / Training Mode | `C-Eval` All 52 Subj (`1,346`)<br/>*Option-LL / Letter-Logit* | `ARC-Easy` Full Test (`2,376`) | `ARC-Challenge` Full Test (`1,172`) | `HellaSwag` Val (`2,000`) | **`GSM8K` Math CoT (`300`)** | Open-Ended & Refusal Behavior |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Official Base (`= LoRA-OFF`)** | **`29.64%`** / `24.15%` | `42.51%` | `29.35%` | `29.80%` | `39.33%` | **100% Bit-Exact Base (`0.000000` logit diff)** |
| *Ref: `v1.0` Full-SFT (`step 1,580`)* | `28.90%` / `32.62%` | `45.92%` | `30.46%` | `31.90%` | `31.00%` *(`-8.33%`)* | CoT degraded & 2029 Olympics refusal lost |
| **Merged Single-File (`model_merged`)** | **`29.12%`** / `25.78%` | **`44.49%`** *(+1.98%)* | **`30.20%`** *(+0.85%)* | **`32.50%`** *(+2.70%)* | **`43.33%`** *(+4.00%)* | **Reasoning & refusal preserved**; open-ended replies slightly more concise |

### 3. Landscape Comparison vs. Sub-Billion Edge VLMs (`256M – 800M`)

#### A. Official Full-Split Multimodal Overview (Honest Compute-Normalized Comparison)

> Competitor scores come from their official papers / model cards (trained on tens of millions of samples with full-parameter tuning). `MNN-Pocket-0.3B-VL` is trained end-to-end on `~1.1M` open samples (`<100` Colab Compute Units) with a **100% frozen LLM base**.

| Model | Params | Data / Compute | `OCRBench` (1K) | `TextVQA` | `DocVQA` | `ChartQA` | `POPE` | `MMStar` | Pure-Text Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`MNN-Pocket-0.3B-VL` (`v1.0-preview`)** | **412M** | **~1.1M / `<100` CU** | `27.3%` *(Reg `66%`)* | `39.6%` | `32.9%` | `43.1%` | **`76.8%`** (`F1 78.3`) | `29.1%` | **Bit-Exact `0%` loss (LoRA-OFF); `GSM8K 43.3%` merged** |
| `SmolVLM2-256M` (HF) | 256M | Multi-stage 10M+ | `52.6%` | `49.9%` | `58.3%` | `55.8%` | — | `34.6%` | Full-SFT (pure-text degraded) |
| `SmolVLM2-500M` (HF) | 507M | Multi-stage 10M+ | `61.0%` | `60.5%` | `70.5%` | `63.2%` | — | `38.3%` | Full-SFT (`GSM8K 4.0%`, see Table B) |
| `LFM2-VL-450M` (Liquid AI) | 450M | Multi-stage 10M+ | `65.7%` | — | — | — | `83.8%` | `40.9%` | Full-SFT (English-centric) |
| `FastVLM-0.5B` (Apple) | ~500M+ | Multi-stage 10M+ | `63.9%` | `64.5%` | `82.5%` | `76.0%` | — | — | Full-SFT (English-centric) |
| `Qwen3.5-0.8B` (Alibaba) | ~800M | Trillion-token native | `74.5%+` | `~68.3%` | `~88.5%` | `~69.5%` | — | `55.9%+` | Native multimodal (~2× larger) |

#### B. Same-Machine Apple Silicon MPS Head-to-Head (`MNN-Pocket-0.3B-VL` vs. `SmolVLM2-500M-Video-Instruct`)

Measured identically on the same Apple Silicon Mac (`torch.bfloat16`, greedy decoding, `0` cloud CU):

| Dimension (Same-Machine Apple Silicon MPS) | **`MNN-Pocket-0.3B-VL` (`412M`)** | `SmolVLM2-500M` (`507M`) | Takeaway |
| :--- | :---: | :---: | :--- |
| **Pure-Text Decode Speed** | **`55.2 tok/s`** *(LoRA-OFF)* | `41.6 tok/s` | **`1.33×` faster** |
| **Single Frame (`640×480`) Speed / Visual Tokens** | **`32.9 tok/s` (`≤256` tok)** | `16.3 tok/s` (`832` tok) | **`2.02×` faster**, **`3.3×` fewer visual tokens** |
| **Portrait A4 (`1440×2020`) Speed** | **`15.5 tok/s`** | `1.4 tok/s` (`28.0s` / 64 tok) | **`11.1×` faster** (`SmolVLM2` 17-tile split also OOMed MPS on large `MMBench-CN` images; ours ran all `28,678` items with `0` OOM) |
| **`GSM8K` Math CoT** | **`39.3%` (OFF) / `43.3%` (Merged)** | `4.0%` *(n=100)* | **`10.8×` higher math reasoning** (`SmolVLM2` computes `17+28=35`) |
| **`C-Eval` Chinese Knowledge (`8-subj, n=195`)** | **`29.74%`** *(All-52: `29.6%`)* | `26.67%` | **`+3.07%`** stronger Chinese knowledge |
| **`ARC-Easy` (`val, n=500`)** | `46.80%` *(Full test: `44.5%`)* | **`53.00%`** | `SmolVLM2` stronger on English science MCQ |
| **`MMBench-CN` (`dev`, identical first `100` items)** | `51.0% lp / 44.0% gen` *(Full `4,329`: `39.3%`)* | **`56.0% lp / 53.0% gen`** *(OOM >100)* | Competitive on Chinese VQA despite `10×` less data |
| **Anti-Hallucination Refusal (`2029 Olympics`)** | **Clean refusal (no hallucination)** | Hallucinated `"Beijing"` + looped | Frozen-base DPO alignment fully preserved |

---

## Interactive Demo

A ready-to-deploy Gradio demo lives in [`hf_space/`](hf_space/) featuring curated multimodal showcase images, real-time visual-token & throughput telemetry, and a **Pure-Text A/B tab (`LoRA-OFF` vs `LoRA-ON`)**:

```bash
pip install -r hf_space/requirements.txt
python hf_space/app.py
```

---

## Reproducible Training & Verification Pipeline

| File | Purpose |
| :--- | :--- |
| `vlm_model.py` | `Pocket03BVLM`, `NaFlexPixelShuffleProjector` (`2×2` + 2D `image_newline`), and zero-dependency `LoRALinear` |
| `anyres_tiling.py` | Two-tier adaptive `NaFlex-AnyRes` crop grid selector & patch-budget ViT bucketing |
| `prepare_data_wds.py` | Streaming WebDataset `.tar` shard builder for Stage-V1 alignment & Stage-V2/V3 multimodal SFT |
| `prepare_zh_ocr_wds.py` | Chinese document/line OCR (`synthdog-zh`, `chinese_text_recognition`) & UI/table/refusal shard builder |
| `tar_index_dataset.py` | One-pass `.npz` byte-offset tar indexer (`O(1) seek+read`, deterministic global I.I.D. permutation) |
| `verify_training_gates.py` | 5-Gate pre-training verification suite (`python verify_training_gates.py --mode local`) |
| `train_vlm.py` | FP32-master trainer supporting Stage-V1, Full-SFT, and Frozen-LLM LoRA (`--stage v1_0_lora`) with exact `--resume` |
| `eval_benchmark.py` | 7-task public multimodal evaluator (`MMStar`, `MMBench-CN`, `POPE`, `OCRBench`, `TextVQA`, `ChartQA`, `DocVQA`) |
| `eval_llm_retention.py` | Pure-text retention A/B evaluator (`C-Eval`, `ARC-Easy`, `HellaSwag`, bilingual probes) |
| `export_hf.py` | Clean `.safetensors` exporter (adapter-separated + `--merge-lora` single-file release) |

```bash
# 1. Run all 5 automated pre-training gates locally on CPU (~10s)
python verify_training_gates.py --mode local

# 2. Stage-V1 Projector Alignment (freeze Vision & LLM, train 3.56M projector)
python train_vlm.py --stage v1 --shard-dir ./shards_v1 --out-dir ./checkpoints/v1 \
  --max-num-patches 576 --batch-size 16 --grad-accum 8 --lr 1e-3 --total-steps 4062

# 3. Stage-V1.0-LoRA Joint SFT (freeze Base LLM + LoRA r=32 + full Vision + AnyRes + deterministic .npz index)
python train_vlm.py --stage v1_0_lora --llm-lora-r 32 --llm-lora-alpha 32 --llm-lora-dropout 0.05 \
  --shard-dir ./shards_all --shard-glob "v2_*.tar,v3_*.tar,zhocr_*.tar" \
  --index-file ./index_v1_0_lora.npz --auto-build-index --exclude-sources v2_pure_text \
  --projector-ckpt ./checkpoints/v1/best_pocket_vl_v1_bf16.pt --out-dir ./checkpoints/v1_0_lora \
  --anyres --use-image-newline --max-num-patches 1024 --tile-max-patches 576 \
  --batch-size 4 --grad-accum 32 --lr 1e-4 --llm-lr 5e-5 --vision-lr 2e-5 \
  --unfreeze-vision-layers -1 --total-steps 4610 --grad-ckpt --resume
```

---

## Known Limitations & `v1.1` Roadmap

1. **`OCRBench` Tail Subtasks (`KIE`, `HMER` & Random Strings)**: Trained for `1.0 epoch` on `~590K` SFT samples; regular/artistic/handwritten scene text (`66.0% / 64.0% / 44.0%`) and scene VQA (`43.0%`) are solid, while unseen handwritten LaTeX math (`HMER`, `0.0%`), receipt `KIE` (`8.5%`), and non-semantic/long-digit strings (`14.0%–16.0%`) lower the full-1,000 average to `27.30%`.
2. **Dense Document Resolution & `CircularEval` Position Bias**: Full-split `DocVQA ANLS (32.88%)` and `ChartQA (43.12%)` improve `5×–6×` over `v0.1` (`6.54% / 7.50%`) yet remain below multi-million-sample `0.5B` baselines; on `MMBench-CN`, single-pass accuracy reaches `39.34%` while strict `4× CircularEval` drops to `13.60%` due to sub-billion option-position bias.
3. **Single-image context**. The iOS demo keeps the latest photo for follow-up questions. Sending a new image starts a fresh visual context. The mobile encoder resizes to 384×384, so accuracy on fine text and small numbers may differ from the PyTorch AnyRes results.

## License

Released under the [Apache-2.0 License](LICENSE). Base models [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) and [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) are both licensed under Apache-2.0.
