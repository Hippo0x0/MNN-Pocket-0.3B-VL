# 从零训一个 0.3B 双语端侧多模态模型：iPhone 17 Pro 离线 0.29 秒响应、纯文本 0.00% 遗忘的工程实录

> **开源地址**：
> - **Hugging Face 权重与真机视频**：https://huggingface.co/Hippo0x0/MNN-Pocket-0.3B-VL
> - **GitHub 完整训练 / 评测 / 零补丁 iOS 工程**：https://github.com/Hippo0x0/MNN-Pocket-0.3B-VL
> - **OpenCompass `VLMEvalKit` 入榜 PR**：https://github.com/open-compass/VLMEvalKit/pull/2013
> - **协议**：100% **Apache-2.0**

---

## 一、为什么要做 `MNN-Pocket-0.3B-VL`？

在 `0.3B–0.5B` 端侧多模态小模型赛道里，开发者长期面临三个痛点：

1. **全参数微调导致纯文本能力崩塌**：例如 `SmolVLM2-500M` 看图很强，但全参微调后在纯文本 `GSM8K` 数学推理上只剩 `4.0%`，面对“2029 年夏季奥运会主办城市”这类不存在的事件会直接编造答案并陷入复读。
2. **中文真实场景水土不服**：海外小参数 VLM 几乎清一色英文中心，遇到中文倾斜模糊快递单、深色中英报错终端日志、中文表格转 Markdown 或 `MMBench-CN` 往往大幅掉点。
3. **论文指标好看，但手机上跑不起来**：缺少开箱即用的移动端量化包与零门槛 iOS 真机客户端。

因此，我们以阿里开源的 **`taobao-mnn/MNN-Pocket-0.3B`（`310M`）** 为底座，搭配原生动态长宽比视觉编码器 **`google/siglip2-base-patch16-naflex`（`85.84M`）**，用约 **`280` Colab Compute Units**（Stage-V1 对齐 `~20 CU` + `1.50M` 清洗双语 SFT `~260 CU`）从零训练并发布了 **`MNN-Pocket-0.3B-VL (v1.0)`**：

- **总参数量**：`399.3M`（融合态）/ `413.7M`（外挂 LoRA 态）
- **端侧实测（iPhone 17 Pro，MNN 3.6.2，4 线程 CPU + SME2）**：
  - `mnn/int4_384`（`~258 MB`）：端到端看图问答 **`0.29s`**（视觉 `139ms` + Prefill `101ms` + Decode **`218 tok/s`**），物理内存仅 **`579 MB`**；
  - `mnn/int8_512`（`~401 MB`）：短问 `0.26s–0.37s`（Prefill `~1,500+ tok/s`，Decode **`96–126 tok/s`**），高精度搞定艺术字、深色终端日志、倾斜快递单、小票、4 行中文 Markdown 表格与无字段防幻觉拒答。

---

## 二、核心架构：100% 冻结底座 + `14.34M` LoRA + `NaFlex-AnyRes`

| 模块 | 选型与结构 | 参数量 | 训练策略 |
| :--- | :--- | :---: | :--- |
| **Vision Encoder** | `google/siglip2-base-patch16-naflex`（12 层，原生动态长宽比） | `85.84M` | 全层解冻（FP32 Master Weights） |
| **Projector** | `NaFlexPixelShuffleProjector`（`2×2` Shuffle + 2L GELU MLP + RMSNorm + 2D `image_newline` / `tile_sep`） | `3.56M` | 全量训练（FP32 Master Weights） |
| **LLM Backbone** | `taobao-mnn/MNN-Pocket-0.3B`（28L × 896d Qwen3，32K 上下文） | `310.0M` | **100% 冻结** |
| **LLM LoRA** | 纯 PyTorch `LoRALinear`（`q/k/v/o/gate/up/down`，`r=32, α=32`，196 层） | **`14.34M`** | 全量训练（FP32 Master Weights） |

**为什么要死守“冻结底座 + LoRA”？**
- 在 PyTorch 推理（`model.safetensors`, `198 MB`）下，遇到纯文本输入（`image=None`）自动调用 `vlm.set_lora_enabled(False)`，数学上与官方原版 `MNN-Pocket-0.3B` **逐 logit 零误差一致（`0.00%` 遗忘）**；
- 即使为了手机端 MNN 零额外开销而将 LoRA 永久融合进底座（`model_merged.safetensors`），纯文本退化也远低于全参微调（见下文 `7,194` 题实测）。

---

## 三、单卡抢占式云 GPU 上跑满 `1.50M` 语料的 4 个关键工程经验

在 Colab L4 / A100 这种随时可能 24 小时断连的单卡环境下，把 `1,498,539` 条清洗语料跑到 **45 次连续单调降 `val_loss`（`1.7580 → 1.1670`）、`0` 次 NaN**，全靠下面 4 个工程细节：

### 1. `.npz` 字节偏移零重复索引（`tar_index_dataset.py`）
WebDataset `.tar` 分片跨会话 `--resume` 最容易出现“重训旧数据、漏训尾数据”。我们一次性扫描所有 `.tar` 生成约 `6 MB` 的 `.npz` 字节偏移表，让 `step → sample_ids` 成为纯数学双射（`O(1) seek+read`），实现**跨任意断点重启 `0.000%` 重复样本**，同时完成全局真正 I.I.D. 多源混洗。

### 2. FP32 Master Weights 防 BF16 梯度下溢 + 5 项训前门禁
在 `lr = 2e-5 ~ 5e-5` 的小学习率下，纯 BF16 权重更新极易掉进 `<0.5 ULP` 舍入黑洞导致“看似在训、实则不动”。我们在 `train_vlm.py` 里坚持 FP32 Master Weights 并在每次开训前运行 `verify_training_gates.py` 5 项硬断言（坏样本拦截、多段零重复、Train==Eval 前缀对齐、FP32 更新率、6 步 == 3+3 续训等价）。训练收尾后，再对 `step 10,500–11,250` 四个余弦退火尾点做 **FP32 Model Soup（`model_soup.py`）**，免费再提一波泛化精度。

### 3. Digit-Exempt OCR 重复抑制（`chat_vlm.py`）
Qwen3 / Pocket-0.3B 对数字 `0–9` 是单字符切分的。常规 `repetition_penalty > 1.0` 会把长数字里的重复位静默删掉（例如 `2026 → 206`、15 位运单号丢位）。我们编写了数字豁免的 `GeneratedOnlyRepetitionGuard`，在彻底防复读的同时保留 `0–9` 原样精确输出。

### 4. MNN 3.6.2 手机端落地踩坑与 `INT4 vs INT8` 规律
- **权重截断与算子兼容**：新版 `alibaba/MNN` `llmexport.py` 的 `removeDupOps` 会导致 `MNNConvert 3.6.2` 截断外部权重，C4 融合会生成不兼容的 `FusedRoPE`；关闭对应融合项并绕过 `removeDupOps` 后，成功导出完整的 `INT4`（`163 MB`）与 `INT8`（`307 MB`）权重。
- **视觉图零误差拆分**：导出脚本原本在 `post_layernorm` 前捕获 `bsz` 并在后半段复用，导致 `vision_tower` 与 `projector` 无法独立拆分；将 `bsz = feat.shape[0]` 后移后，4 个分辨率档位（`384`/`512`/`288x512`/`512x288`）全部实现 **`max_abs_error = 0.00e+00`** 无损拆分。
- **`INT4 + 384` vs `INT8 + 512` 实测分水岭**：在 `0.3B` 规模下，`INT4 + 384` 虽然极快（`0.29s`），但密集小字 OCR 明显退化；升级到 **`INT8 + 512`（`~401 MB`）+ 贪婪解码（`temperature=0.0`）+ `mllm.precision="normal"`** 后，手机端也能精准读出深色 4 行终端日志、模糊快递单和完整 4 行中文 Markdown 表格。
- **零补丁 `MNNLLMChat` iOS 工程**：我们修复了上游 `FileOperationManager` 拒收 PNG/HEIC 截图的问题，并用原生 SwiftUI 输入栏 + `PhotosPicker` 替换了原输入框，直接内嵌进 `ios/MNNLLMChat/`，开发者拉库即可编译真机体验。

---

## 四、全量官方基准评测（不抽样、全量跑完）

### 1. 9 项多模态全量基准（`34,567` 题，Apple Silicon MPS `bf16`，Greedy）

| 基准 | 全量题数 | 官方指标 | `v1.0-preview` (`590K`) | **`v1.0` (`1.50M` Soup)** | 提升 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`DocVQA`** | `5,349` | ICDAR ANLS | `32.88%` | **`42.71%`** | **`+9.83%`** |
| **`MMBench-CN`** | `4,329` | Gen *(Circular)* | `39.34%` *(`13.60%`)* | **`47.24%`** *(`23.75%`)* | **`+7.90%`** *(+10.15%)* |
| **`OCRBench`** | `1,000` | Official pts | `27.30%` (`273`) | **`34.30%`** (`343`) | **`+7.00%`** |
| **`AI2D`** | `3,088` | Gen Acc | `~28.0%` *(n=100)* | **`34.07%`** | **`+6.07%`** |
| **`TextVQA`** | `5,000` | EvalAI 10-Ann | `39.63%` | **`43.56%`** | **`+3.93%`** |
| **`MMStar`** | `1,500` | Gen Acc | `29.07%` | **`30.53%`** | **`+1.46%`** |
| **`InfoVQA`** | `2,801` | ICDAR ANLS | `~12.8%` *(n=100)* | **`14.10%`** | **`+1.26%`** |
| **`ChartQA`** | `2,500` | Relaxed `@5%` | `43.12%` | **`43.80%`** | **`+0.68%`** |
| **`POPE`** | `9,000` | Acc / **Macro F1** | `76.82%` / `78.25` | `75.92%` / **`79.40`** | **`+1.15` F1** |

- `OCRBench` 子项中常规文字已达 **`78.0%`**、艺术字 **`68.0%`**、数字串从 `14.0%` 暴涨至 **`44.0%`**；
- 对照 **OpenCompass OpenVLM Leaderboard 现役 `≤1B` 榜单**：我们的 `MMBench-CN Circular`（`23.8%`）是 `SmolVLM2-256M`（`2.1%`）的 **`11×`**、领先 `SmolVLM-256M`（`15.1%`）**`+8.7%`**；`POPE F1`（`79.4`）同时反超 `SmolVLM-256M`（`76.6`）和 `SmolVLM2-256M`（`54.3`）；`ChartQA`（`43.8%`）甚至小超 2 倍参数的 `H2OVL-800M`（`43.4%`）。

### 2. 5 项纯文本保留率全量基准（`7,194` 题）

| 模式 | `C-Eval` (52 科)<br/>*Opt-LL / Letter* | `ARC-Easy` | `ARC-Challenge` | `HellaSwag` | **`GSM8K` (300)** | 拒答行为 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Official Base (`= LoRA-OFF`)** | **`29.87%`** / `24.44%` | `42.63%` | `29.52%` | `29.85%` | **`39.67%`** | 严格 `0.00%` 遗忘 |
| *对照：全参微调 (`step 1,580`)* | `28.90%` / `32.62%` | `45.92%` | `30.46%` | `31.90%` | `31.00%` *(`-8.67%`)* | 2029 奥运会拒答丢失 |
| **`v1.0` 融合态 (`model_merged`)** | `28.23%` / **`26.30%`** | `40.91%` | `27.30%` | **`31.10%`** | **`36.67%`** *(`9.2×` SmolVLM2)* | 推理与拒答完整保留 |

---

## 五、诚实披露局限与后续路线（`v1.1` → `v2.0`）

我们同样坦诚公开 `v1.0` 的当前边界：
- **与 `10M+` 数据量竞品的差距**：在英文密集文档与复杂 OCR 上，我们距 `SmolVLM2-256M/500M` 和 `LFM2.5-VL-450M` 仍有 `12–28` 个百分点的差距，主要受限于 `1.50M` 数据规模、`2×2` 压缩的 tile token 预算以及 `OCRBench HMER`（手写公式 `0%`）和 `ChartQA-human`（`22.8%`）尾部长尾缺口。

**下一步路线图**：
1. **`v1.1`（靶向余弦退火）**：定向补强 `KIE` 票据/运单、`ChartQA-human` 算术、`DocVQA` 密排小字与 `HMER` 公式，在保持 `0.00%` 纯文本遗忘的前提下，向 `SmolVLM2-256M/500M` 全面靠拢；
2. **`llama.cpp`（GGUF + `mmproj`）生态适配**：打通 `Ollama` / `LM Studio` / `PocketPal AI`，让桌面与移动端用户一行命令开箱即用；
3. **`v2.0`（Stage-3 `4×4` 视觉压缩 + 原生多图）**：将视觉 Projector 从 `2×2`（`144` tokens/tile）升级至 **`4×4`（`64` tokens/tile，token 缩减 `2.25×`）**，在同等手机延迟与内存下塞入更高清的多瓦片细节，冲击下一代 `<0.5B` 端侧帕累托前沿。

欢迎 Star、试用与提 PR！
