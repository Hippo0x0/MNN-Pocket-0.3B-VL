# MNN-Pocket-0.3B-VL (`v1.0-preview`)

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-MNN--Pocket--0.3B--VL-yellow)](https://huggingface.co/Hippo0x0/MNN-Pocket-0.3B-VL)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**MNN-Pocket-0.3B-VL** is a lightweight, 100% **Apache-2.0** bilingual (Chinese & English) Vision-Language Model extending [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) (`310M`) with [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) (`85.8M`) via dynamic **2×2 Pixel Shuffle + Bucketed `NaFlex-AnyRes`** and a **Frozen-Base Conservative LoRA (`r=32, α=32`)** adapter (**`~412M` total parameters**).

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
| **LLM LoRA** | Zero-dependency `LoRALinear` on `q/k/v/o/gate/up/down` (`r=32, α=32, dropout=0.05`) | `12.65M` | Unfrozen (FP32 master weights) |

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

## Benchmarks (`v1.0-preview`, `step 4,610`, Local Apple Silicon MPS, `bfloat16`, Greedy)

### 1. Multimodal Benchmarks

| Benchmark | Split / Eval Size | `v0.1` (Single-Frame `576`) | **`v1.0-preview` (`step 4,610`, `AnyRes`)** | Delta vs `v0.1` |
| :--- | :---: | :---: | :---: | :---: |
| **`OCRBench`** | **Full test (`1,000`)** | `16.3%` | **`27.1%`** *(Regular scene text `0–200`: `56.0%`)* | **`+10.8%`** *(+66% rel)* |
| **`MMStar`** | **Full val (`1,500`)** | `29.87%` (`gen`) | **`29.47%`** (`gen`) / `27.13%` (`lp`) | `-0.40%` |
| **`MMBench-CN`** | dev (`n=500`) | `43.4%` (`lp`) / `39.2%` (`gen`) | **`30.4%`** (`lp`) / `25.4%` (`gen`) | `-13.0%` *(see Limitations)* |
| **`TextVQA`** | val (`n=200`) | `21.0%` *(n=100)* | **`40.67%`** | **`+19.7%`** *(~2×)* |
| **`DocVQA`** | val (`n=200`) | `2.0%` *(n=100)* | **`26.0%`** | **`+24.0%`** *(13×)* |
| **`ChartQA`** | test (`n=200`) | `3.0%` *(n=100)* | **`24.5%`** | **`+21.5%`** *(8×)* |
| **`POPE`** | test (`n=200`) | `61.0%` / F1 `66.1` | **`63.5%` / F1 `68.7`** (`yes_rate=66.5%`) | **`+2.5%` / `+2.6` F1** |

### 2. Pure-Text Retention (`taobao-mnn/MNN-Pocket-0.3B` Base vs `v1.0-preview`)

| Deployment Mode | `C-Eval` (8-subj val, `n=195`) | `ARC-Easy` (val, `n=500`) | `HellaSwag` (val, `n=500`) | Open-Ended Pure-Text Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **Adapter Mode (`LoRA-OFF` on text)** | **`24.10%` (Exact Base)** | **`41.00%` (Exact Base)** | **`32.80%` (Exact Base)** | **100% Bit-Exact Base (`0.000000` logit diff)** |
| **Merged Single-File (`model_merged`)** | `29.74%` *(+5.64%)* | `46.80%` *(+5.80%)* | `35.80%` *(+3.00%)* | Multiple-choice preserved; open-ended replies slightly shorter due to VQA brevity prior |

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

1. **`OCRBench` Tail Subtasks (`KIE` & `HMER`)**: Trained for `1.0 epoch` on `~590K` SFT samples; regular/scene text (`0–200`) reaches `56.0%` and scene/doc VQA (`301–600`) reaches `38.3%`, while unseen handwritten LaTeX math (`HMER`, `0.0%`) and English receipt `KIE` (`9.3%`) lower the full-1,000 average to `27.1%`.
2. **Dense Document / Chart Gap & `r=32` Rank Contention**: `DocVQA (26.0%)` and `ChartQA (24.5%)` remain below multi-million-sample baselines, and heavy OCR/English-doc shards competed with general Chinese VQA inside `r=32` (`MMBench-CN 30.4%`).
3. **Single-Image Input Protocol**: Currently places a single image prefix per turn; simultaneous multi-image interleaving (`<|img_start|>/<|img_end|>`) and native **MNN C++ / INT4 (`llm.mnn` + `visual.mnn`)** mobile bundles are scheduled for **`v1.1`**.

## License

Released under the [Apache-2.0 License](LICENSE). Base models [`taobao-mnn/MNN-Pocket-0.3B`](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) and [`google/siglip2-base-patch16-naflex`](https://huggingface.co/google/siglip2-base-patch16-naflex) are both licensed under Apache-2.0.
