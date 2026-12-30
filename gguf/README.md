# `llama.cpp` GGUF + `mmproj` Packages (`MNN-Pocket-0.3B-VL` `v1.0`)

> [!IMPORTANT]
> **Multimodal image inference (`--mmproj`) requires our patched `llama.cpp` fork ([`Hippo0x0/llama.cpp@feature/pocket-vl-mtmd`](https://github.com/Hippo0x0/llama.cpp/tree/feature/pocket-vl-mtmd)) or applying [`llama_cpp_pocketvl.patch`](llama_cpp_pocketvl.patch)** (`clip.projector_type = pocketvl`: `Post-MLP RMSNorm + 2D image_newline`).  
> **Pure-Text Quality Note**: `MNN-Pocket-0.3B-VL-Q4_K_M.gguf` permanently merges the `14.34M` visual LoRA into the `0.3B` LLM, which degrades pure-text translation, strict formatting, and multi-turn chat. If your app mixes **image QA + pure-text chat**, export an untouched base LLM GGUF + standalone visual LoRA adapter via [`export_gguf.py --separate-lora`](../export_gguf.py) and attach `llama_set_adapters_lora` **only on image requests** (`0.00%` text degradation).

Quantized GGUF weights for running **`MNN-Pocket-0.3B-VL` (`v1.0`)** via `llama.cpp` (`libmtmd`) with native dynamic aspect-ratio `SigLIP2-NaFlex` + `2×2` Pixel Shuffle + `FFN_GELU_ERF` + `RMSNorm` + 2D `image_newline` (`clip.projector_type = pocketvl`).

## Files (on Hugging Face `Hippo0x0/MNN-Pocket-0.3B-VL/gguf/`)

| File | Quant | Size | Description |
| :--- | :---: | :---: | :--- |
| **`MNN-Pocket-0.3B-VL-Q4_K_M.gguf`** | `Q4_K_M` | `223 MB` | Merged `Qwen3` (`303M`) LLM weights |
| **`mmproj-MNN-Pocket-0.3B-VL-Q8_0.gguf`** | `Q8_0` | `92 MB` | `SigLIP2-NaFlex` vision encoder + `NaFlexPixelShuffleProjector` (`65,536–262,144 px` dynamic aspect ratio) |
| **`llama_cpp_pocketvl.patch`** | Patch | `5 KB` | Minimal 72-line `PROJECTOR_TYPE_POCKETVL` patch for `ggml-org/llama.cpp` |

## 1. Download Weights & Verify Checksums

```bash
hf download Hippo0x0/MNN-Pocket-0.3B-VL --include "gguf/*" --local-dir ./MNN-Pocket-0.3B-VL
(cd ./MNN-Pocket-0.3B-VL/gguf && shasum -a 256 -c SHA256SUMS)
```

## 2. Build `llama-mtmd-cli` with `pocketvl` Support

### Option A: Clone the Pre-Patched Fork Branch (Recommended, 3 lines)

```bash
git clone -b feature/pocket-vl-mtmd --depth 1 https://github.com/Hippo0x0/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build
cmake --build llama.cpp/build --target llama-mtmd-cli -j
```

### Option B: Apply the Minimal 72-Line Patch to Upstream `llama.cpp`

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp apply /path/to/llama_cpp_pocketvl.patch
cmake -S llama.cpp -B llama.cpp/build && cmake --build llama.cpp/build --target llama-mtmd-cli -j
```

## 3. Run Multimodal Inference

```bash
./llama.cpp/build/bin/llama-mtmd-cli \
  -m ./MNN-Pocket-0.3B-VL/gguf/MNN-Pocket-0.3B-VL-Q4_K_M.gguf \
  --mmproj ./MNN-Pocket-0.3B-VL/gguf/mmproj-MNN-Pocket-0.3B-VL-Q8_0.gguf \
  --image ./MNN-Pocket-0.3B-VL/demo_cases/demo_v11_artistic_text.jpg \
  -p "What artistic text is written on this neon sign?" \
  --temp 0
```
