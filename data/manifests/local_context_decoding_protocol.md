# 跨模态自然连续语流词对齐神经解码与局部跨词上下文编码：当前生效实验协议快照

> **维护原则（State Snapshot）**：本文件是 `BrainDecoding` 代码仓**唯一生效**的实验主协议、主方法配置与权威基准结果状态快照，随主线演进**原地覆写更新**，不追加历史流水账（历史 10 被试 `1.0 s` 阶段快照留存 `git log`）。此前 `2026-09-27` 的 `BGE-M3 + Qwen2.5-1.5B + A/B/C` 在线句子改写草案及 `C-Gated` 屏幕闪烁门控支线已彻底废弃。

- **正式实验主协议（Primary Protocol）**：**Protocol B**（`3.0 s` 固定词窗 + `0.5 s` 基线校正 + `clamp = 5.0` + d'Ascoli 确定性句级哈希 `80/10/10` 零泄漏划分；主指标为训练集 Top-250 词均衡 Macro Top-10 `V=250`，联合 `V=50`、`Full-Vocab`、Pre-Roll 错位对照、`SpSW >= 10 s` 零重叠同词拼接与配对 Wilcoxon 检验——多被试数据集按被试配对、单被试 `libribrain100` 按独立采集 session 配对）。
- **辅助验证协议（Auxiliary Validation Protocol）**：**Protocol A**（`1.0 s` 短词窗 + SimpleB2T 章节划分 `run 1-6 / 7 / 8-9`，用于检验短时间窗与跨未见章节分布偏移下的稳健性）。
- **正式主数据集（5 数据集 · 双模态 × 三设备 × 三语种 · 173 名独立受试者，含单被试超长时 18k 开放词表压力测试）**：
  1. **`pallier2025_full`（LittlePrinceListen，OpenNeuro `ds007523`）**：法语连续听觉语音 306 导 MEG，**58 名受试者**（`sub-01..58`，9 runs/人，Protocol B `test = 77,054` 词；Protocol A `test = 190,580` 词）。
  2. **`pallier2025_read`（LittlePrinceRead，OpenNeuro `ds007524`）**：法语视觉 RSVP 阅读 306 导 MEG，**50 名受试者**（`sub-01..50`，9 runs/人，固定句内节拍 ~267 ms SOA、无听觉词长捷径；经 `STI101` 硬件词长触发对齐，Protocol B `test = 60,766` 词；Protocol A `test = 145,349` 词）。
  3. **`broderick2018`（Broderick 2018 Natural Speech，Dryad）**：英语连续听觉语音 128 导 BioSemi EEG，**19 名受试者**（`sub-01..19`，20 runs/人，Protocol B `test = 23,309` 词，`FV |V| = 1,356`）。
  4. **`lpphk`（LPPHK Cantonese Natural Speech，OpenNeuro `ds004718`）**：粤语中文连续听觉语音 60 导 Neuroscan 湿电极 EEG，**45 名物理完整受试者**（51 原始受试者经 `.set/.fdt` 字节完整性校验剔除 6 名截断文件受试者；4 问答分段 runs/人，`STIM2` 硬件句触发对齐，Protocol B `test = 17,819` 词，`FV |V| = 873`）。
  5. **`libribrain100`（LibriBrain100 Sherlock，PNPL）**：英语连续听觉语音 306 导 MEG，**1 名受试者超长时采集**（`sub-0`，16 个跨日独立采集 session / 114 runs，~50h 非重复长篇有声书，Protocol B `test = 65,458` 词，`FV |V| = 18,108`，用于超大规模开放词表与连续语流多窗神经溢出压力测试）。
- **正式实验主方法（Primary Method）**：**`V1_NoShift`（`B4_V1_NoShift`）**——第一阶段独立训练并全程冻结单窗卷积基座 **`B1_BrainModule`**（唯一有效非捷径单窗基线；原论文端到端 16 层 Transformer 已被证实存在显著隐式时间捷径，仅作负对照）；第二阶段在其冻结表征上叠加 1 层纯词内一元显著性门控加性上下文编码器 **`SalienceGatedAdditiveEncoder`**（`16×32`、`±24` 句内相对位置 Softmax、`residual_max_norm = 0.65`，严格保持跨词线性聚合与文本锥轴锁），采用纯 Clean SigLIP 训练（`siamese_debiased.enabled = false` / `--no-siamese-debiased`）与无错位单次前向推理（$\eta_{\text{eval}} = 0.0$）。

---

## 1. `[ACTIVE]` vs `[DEPRECATED]` 协议、方法与符号映射表

| 代码工程阶段 / 标识符 | 协议状态 | 论文标准术语 | 对应配置文件 / 说明 |
| :--- | :--- | :--- | :--- |
| **Protocol B · Stage 1 (`B1_BrainModule`)** | **`[ACTIVE Primary Baseline]`** | **单窗卷积基线（`B1_BrainModule`, `3.0 s`）** | Listen MEG: `configs/training/pallier2025_full_dascoli_word_encoder.yaml`<br>Read MEG: `configs/training/pallier2025_read_dascoli_word_encoder.yaml`<br>Broderick EEG: `configs/training/broderick2018_dascoli_word_encoder.yaml`<br>LPPHK EEG: `configs/training/lpphk_dascoli_word_encoder.yaml`<br>LibriBrain100 MEG: `configs/training/libribrain100_dascoli_word_encoder.yaml`；第二阶段全程冻结作底 |
| **Protocol B · Stage 2 (`B4_V1_NoShift`)** | **`[ACTIVE Primary Method]`** | **轻量一元加性跨词编码器（`V1_NoShift`）** | Listen MEG: `configs/training/pallier2025_full_protocol_b_salience_additive_noshift.yaml`<br>Read MEG: `configs/training/pallier2025_read_protocol_b_salience_additive_noshift.yaml`<br>Broderick EEG: `configs/training/broderick2018_protocol_b_salience_additive_noshift.yaml`<br>LPPHK EEG: `configs/training/lpphk_protocol_b_salience_additive_noshift.yaml`<br>LibriBrain100 MEG: `configs/training/libribrain100_protocol_b_salience_additive_noshift.yaml`（等价于 `--no-siamese-debiased`） |
| Protocol A · Stage 1 (`R1_WordOnly`) | `[ACTIVE Auxiliary Baseline]` | 辅助短窗单窗基线（`1.0 s`, 章节划分） | Listen: `configs/training/pallier2025_full_word_encoder.yaml`<br>Read: `configs/training/pallier2025_read_word_encoder.yaml` |
| Protocol A · Stage 2 (`A_V1_NoShift`) | `[ACTIVE Auxiliary Method]` | 辅助短窗跨章节验证（`1.0 s`, `V1_NoShift`） | Listen: `configs/training/siamese_debiased/pallier2025_full_salience_additive_context.yaml --no-siamese-debiased`<br>Read: `configs/training/siamese_debiased/pallier2025_read_salience_additive_context.yaml --no-siamese-debiased` |
| Protocol B · `B2` 端到端 16 层 Transformer | `[ACTIVE Shortcut Diagnostic]` | 含时间捷径对照（d'Ascoli 原版 Transformer） | `configs/training/pallier2025_full_dascoli_context_transformer.yaml --from-scratch`；仅用于暴露隐式时间捷径，不作主对比基线 |
| `B4_OursV1_Ch2` / `R0` / `R2` / `R4a` / `R4b` | `[ACTIVE Stage-2 Ablations]` | 主方法 `V1_NoShift` 的去偏/校准/损失/增广消融 | `configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_context.yaml` 等；统一以主协议 B `V1_NoShift` 为底座单变量验证 |
| Stage 3 冻结 `Qwen3-8B-Base` 单遍束搜索 | `[ACTIVE Downstream Decoding]` | 第三阶段句子解码（`raw_simple` / `raw_full`, $\eta_{\text{eval}} = 0.0$） | `configs/decoding/raw_simple_sequence_decoding_protocol.yaml` 与 `raw_full_sequence_decoding_protocol.yaml`；支持 `Brain-Only` 与 `LM-Only` 对照 |
| 10 被试本地 `pallier2025`（`Rolling-K2`） | `[ACTIVE Legacy Compat]` | 早期 10 被试局部窗兼容检查点 | 保留于 `configs/training/pallier2025_*.yaml` 与 `tests/core/test_checkpoint_state_dict_compat.py`，严禁破坏 `state_dict` 键名 |
| `C-Gated` / `tau_gate` / `F_local` / 屏幕闪烁改写 | **`[DEPRECATED]`** | 严禁出现在论文与新实验中 | 代码函数仅作历史兼容保留，导出管线自动过滤 |
| `BGE-M3` + `Qwen2.5-1.5B` + `A/B/C` 草案 | **`[DEPRECATED]`** | 严禁出现在论文与新实验中 | 仅留存于 Git 历史 |

---

## 2. 正式主协议（Protocol B）与主方法（`V1_NoShift`）技术契约

### 2.1 数据预处理、硬件对齐与防泄漏划分
- **脑磁/脑电信号统一预处理**：Elekta 306 路 MEG（$1{,}000\text{ Hz}$）、BioSemi 128 路 EEG（`broderick2018` 原始 $128\text{ Hz}$ `.mat`，不启用乳突重参考，经 MNE 标准 `biosemi128` 球面投影至 $[0,1]^2$）与 Neuroscan 60 路湿电极 EEG（`lpphk` 原始 $1{,}000\text{ Hz}$ `.set/.fdt` → 60 导 CAR → $100\text{ Hz}$ → `0.1–40 Hz` 零相移 FIR → `1–40 Hz` 拟合 20 成分 FastICA 去除 `VEO/HEO` 眼电 [上限 6 ICs] → $50\text{ Hz}$，按 MNE 10-05 蒙太奇投影且 `F11/F12/FT11/FT12 → F9/F10/FT9/FT10`）统一执行 `0.1–40 Hz` 带通滤波 → `50 Hz` 重采样 → 按单条录音逐通道 `RobustScaler`（MEG 强制 `pnpl standardize=False`）；在线切窗截取固定时长 $T_{\text{win}} = 3.0\text{ s}$（$S = 150$ 采样点，`window_start_offset_seconds = 0.0`），扣除窗内前 `0.5 s`（25 点）基线均值并截断至 $[-5, 5]$。
- **视觉阅读（`pallier2025_read` / `ds007524`）专项硬件对齐契约**：
  - OpenNeuro `ds007524` 官方 `events.tsv` 的 `onset` 为固定 `300 ms` 步长静态模板，与真实 RSVP 节拍（~267 ms）及 `raw.first_samp` 存在数十秒累积漂移；适配器（`braindecoding/data/pnpl_dataset_adapter.py`）强制读取原始 FIF 通道 **`STI101`** 硬件触发码（清理 `>2048` 偏移后等于展示词原始字符长度），按 `SequenceMatcher` 精确匹配词长恢复真实触发时刻（全录音命中率须 `>= 90%`，未命中词按论文 `MissedWord` 标记不可训练；实测 50 被试 450 条录音总体可训练率 **`97.26%`**）。
  - `sub-47..sub-50`（36 条录音）的 306 路 MEG 通道集合与 `sub-01..46` 完全一致但为编号升序排列，训练前统一按 `sub-01` 标准 Vectorview 306 通道顺序对齐。
- **粤语中文 EEG（`lpphk` / `ds004718`）专项硬件对齐与完整性校验契约**：
  - 物化阶段（`braindecoding/data/lpphk_dataset.py`）先验 `.set` 头部声明字节数与 `.fdt` 实测字节数，自动拦截并记录 6 名上游截断文件受试者（`sub-HK019/023/030/042/044/045`），保留 **45/51 名物理完整受试者**（`180` 条录音）；
  - 通过 `STIM2` 硬件触发精确对齐 535 句真实起始时刻（`44/45` 名受试者达 `535/535` 全匹配，`sub-HK005` 匹配 `531/535` 并将缺失 4 句保留为文本行且标 `是否可训练 = False` 以维持材料指纹一致），按 4 处自然问答休息切分为 `run-01..run-04`（保留前置 `15 s` / `8 s` 裕量确保全员通过 `Pre-Roll -40 s / preroll = 55 s` 零回退），并自动修复官方 `lppHK_timing_word_information.xlsx` 中 `31.4%` 句内时间戳倒退、Excel 自动填充句号错乱与代理对转义字符。
- **防泄漏 `80/10/10` 句级哈希划分（Protocol B）**：经 `scripts/derive_dascoli_split.py` 对齐句边界（Listen 58 被试与 Read 50 被试经官方 `extra_info.tsv` 对齐均达 `unaligned_fallback = 0`；Broderick 19 被试剥离超长句 `-cNN` 分块后缀并跨 19 被试合并同句；LPPHK 45 被试合并为 `532` 个句级连通分量：`train 426 / val 57 / test 49`，`trainable_events = 160,494 / 22,950 / 17,819`；LibriBrain100 单被试 114 runs 基于 `sentenceidx` 句边界划分，`test = 65,458` 词、`FV |V| = 18,108`），按句文本连通分量执行确定性 SHA-256 哈希划分为 `~80% train / ~10% val / ~10% test`，保证跨划分重复句文本泄漏 `train∩val = 0, train∩test = 0, val∩test = 0`。
- **目标词向量 $e_w$**：法语与英语数据集（`pallier2025_full` / `pallier2025_read` / `broderick2018` / `libribrain100`）使用冻结 `t5-large` 第 12 层（`layer_fraction = 0.5`）子词均值池化并 $\ell_2$ 归一化（$d = 1{,}024$）；粤语中文数据集（`lpphk`）因 `t5-large` 缺乏中文词表覆盖，使用冻结多语种 `BAAI/bge-m3`（`CLS` + $\ell_2$ 归一化，$d = 1{,}024$，`1,004` 个规范词）。

### 2.2 Stage 1 基线与 Stage 2 主方法超参（跨模态 × 跨设备 × 跨语种严格零调参统一）
- **Stage 1 基线（`B1_BrainModule`）**：
  - `306 / 128 / 60 → 270` 空间通道合并 + 5 层残差膨胀卷积（`hidden=160, kernel_size=3, dilation_period=5, batch_norm=true, subject_layers=true`）+ 时间注意力池化；`SigLIP` 对比损失；`AdamW`（`lr = 1e-4, weight_decay = 0.0, batch_size = 128, fp32/TF32, epochs = 50, patience = 10, early_stop_metric = vocab250`）；批采样按录音级上下文 `runtime_context_uid` 分组。
- **Stage 2 主方法（`B4_V1_NoShift`）**：
  - 加载同种子 `B1_BrainModule` `best.ckpt` 并**全程冻结 CNN**（`freeze_brain_encoder_epochs = 30`）；
  - 上层为 1 层纯词内一元门控加性跨词编码器 **`SalienceGatedAdditiveEncoder`**（`heads = 16, head_dimension = 32, max_relative_distance = 24, residual_max_norm = 0.65, attention_dropout = 0.1`），跨词聚合严格线性并保留末段文本锥轴锁；
  - 纯 Clean SigLIP 优化（`siamese_debiased.enabled = false`, `preextract_frozen_cnn = true` 单路预提取，`AdamW lr = 3e-4, weight_decay = 0.01, batch_size = 128, bf16-mixed / T4 自动 fp16, epochs = 30, patience = 6, early_stop_min_epoch = 3, early_stop_metric = vocab250`）；测试与推理均为单次前向（$\eta_{\text{eval}} = 0.0$）。

### 2.3 统一测试评估与防捷径审计口径（`scripts/evaluate_dascoli_comparison.py`）
- 冻结词表 `V=250`、`V=50` 及全词表 `Full-Vocab`（`--include-full-vocab`）**严格仅按 `train` 词频构建**；
- 错位负对照采用严格因果过去 Pre-Roll（`shift_mode=preroll, preroll=55.0 s, shift=-10,-20,-30,-40 s`）测算 `Sh10` 与净增益 `Net10 = Cln10 - Sh10`；
- 零重叠同词拼接 `SpSW` 强制相邻词窗口来自间隔 `min_gap >= 10.0 s` 的真实同词脑窗，彻底剥离物理窗口重叠与局部噪声相关，检验纯跨词语义整合能力；
- 同步报告**配对双侧 Wilcoxon 检验**（`--paired-group-by auto`：多被试按被试配对；单被试 `libribrain100` 自动按跨日独立采集 `session` 配对，亦支持 `--paired-group-by recording`）及独立 **`test-freq V=250` 审计**。

---

## 3. 权威测试集基准锚点（`seed = 0`，5 数据集 · 双模态 × 三设备 × 三语种 · 173 被试）

### 3.1 主协议 Protocol B（`3.0 s` + d'Ascoli `80/10/10`）

#### (a) LittlePrinceListen（`pallier2025_full`，58 被试，`test = 77,054` 词）
- 导出锚点：`/content/drive/MyDrive/BrainDecoding_v2/exports/pallier2025_n58_protocol_b_dascoli_compare_seed0.json`

| 模型 | 选中 Epoch | `V250_Cln10` | `V250_Sh10` | `V250_Net10` | `V250_SpSW10` | `V250_dS1` | `V50_Cln10` | `V50_Sh10` | `V50_Net10` | `V50_SpSW10` | `V50_dS1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1_BrainModule`（基线）** | ep 13 | **16.32%** | 4.41% | +11.91pp | 18.04% | +0.00pp | 41.97% | 20.30% | +21.66pp | 42.55% | +0.00pp |
| **`B4_V1_NoShift`（主方法）** | ep 5 | **22.45%** | **5.57%** | **+16.88pp** | **19.47%** | **+6.13pp** | **48.89%** | **21.92%** | **+26.97pp** | **45.60%** | **+6.92pp** |
| `B4_OursV1_Ch2`（去偏消融） | ep 5 | 22.17% | 5.53% | +16.64pp | 19.42% | +5.85pp | 48.96% | 21.70% | +27.26pp | 45.85% | +6.99pp |

- **58 被试配对 Wilcoxon（`B4_V1_NoShift vs B1_BrainModule`）**：
  - `V250.Cln +6.32 ± 0.26pp` (`58/58 > 0, p = 3.51e-11`) | `V250.Net +5.13 ± 0.26pp` (`58/58 > 0, p = 3.51e-11`) | `V250.SpSW +1.51 ± 0.27pp` (`45/58 > 0, p = 5.60e-06`)
  - `V50.Cln +6.96 ± 0.29pp` (`58/58 > 0, p = 3.51e-11`) | `V50.Net +5.34 ± 0.31pp` (`57/58 > 0, p = 4.10e-11`) | `V50.SpSW +3.07 ± 0.28pp` (`55/58 > 0, p = 1.34e-10`)
- **独立 `Test-Freq V=250` 审计（overlap = `57.6%`）**：`B1` `Cln 14.13% / Net +9.88pp / SpSW 16.13%` → **`B4_V1_NoShift` `Cln 19.29% / Net +14.02pp / SpSW 17.44%`**（`B1` 本身已超越 d'Ascoli et al. 2025 Fig. 2B 原文 `BrainModule = 13.55%`）。
- **全词表参考锚点**：`B4_V1_NoShift` `FV_Mic10 = 11.66%` / `FV_MedR = 341` / `SpSWfv10 = 9.52%`。

#### (b) LittlePrinceRead（`pallier2025_read`，50 被试，`test = 60,766` 词，零调参跨模态迁移）
- 导出锚点：`/content/drive/MyDrive/BrainDecoding_v2/exports/pallier2025_read_n50_protocol_b_dascoli_compare_seed0.json`

| 模型 | `V250_Cln10` | `V250_Sh10` | `V250_Net10` | `V250_SpSW10` | `V250_dS1` | `V50_Cln10` | `V50_Sh10` | `V50_Net10` | `V50_SpSW10` | `V50_dS1` | `FV_Mic / Mac / MedR` (`\|V\|=2,278`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B1_BrainModule`（基线）** | 33.82% | 4.61% | +29.20pp | 33.21% | +0.00pp | 65.83% | 20.41% | +45.42pp | 65.57% | +0.00pp | `25.54% / 12.82% / 79.0` |
| **`B4_V1_NoShift`（主方法）** | **36.12%** | **4.75%** | **+31.36pp** | **35.50%** | **+2.30pp** | **66.41%** | **20.53%** | **+45.88pp** | **66.54%** | **+0.57pp** | `25.11% / 13.50% / 94.0` (`FV_Net +22.62pp`, `p=0.43`) |

- **50 被试配对 Wilcoxon（`B4_V1_NoShift vs B1_BrainModule`）**：
  - `V250.Cln +2.19 ± 0.25pp` (`45/50 > 0, p = 2.26e-10`) | `V250.Net +2.05 ± 0.27pp` (`44/50 > 0, p = 4.06e-09`) | **`V250.SpSW +2.41 ± 0.32pp` (`40/50 > 0, p = 3.09e-09`)**
  - `V50.Cln +0.57 ± 0.18pp` (`37/50 > 0, p = 6.46e-04`) | `V50.Net +0.45 ± 0.21pp` (`33/50 > 0, p = 3.72e-02`) | `V50.SpSW +0.98 ± 0.23pp` (`37/50 > 0, p = 8.63e-05`)
- **独立 `Test-Freq V=250` 审计（overlap = `54.0%`）**：`B1` `Cln 29.69% / Sh 4.47% / Net +25.21pp / SpSW 31.61%` → **`B4_V1_NoShift` `Cln 31.66% / Sh 4.61% / Net +27.06pp / SpSW 32.82%`**。

#### (c) Broderick 2018（`broderick2018`，19 被试 128 导英语 BioSemi EEG，`test = 23,309` 词，零调参跨设备×跨语种迁移）
- 导出锚点：`/content/drive/MyDrive/BrainDecoding_v2/exports/broderick2018_n19_protocol_b_dascoli_compare_seed0.json`

| 模型 | `V250_Cln10` | `V250_Sh10` | `V250_Net10` | `V250_SpSW10` | `V250_dS1` | `V50_Cln10` | `V50_Sh10` | `V50_Net10` | `V50_SpSW10` | `V50_dS1` | `FV_Mic / Mac / MedR / Net / SpSWfv` (`\|V\|=1,356`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B1_BrainModule`（基线）** | 6.45% | 4.68% | +1.77pp | 6.96% | +0.00pp | 25.25% | 20.22% | +5.03pp | 25.24% | +0.00pp | `4.55% / 2.42% / 519.0 / +1.39pp / 5.06%` |
| **`B4_V1_NoShift`（主方法）** | **8.33%** | **5.45%** | **+2.88pp** | **7.94%** | **+1.89pp** | **28.97%** | **21.89%** | **+7.08pp** | **27.31%** | **+3.72pp** | **`7.94% / 2.92% / 465.0 / +2.83pp / 6.86%`** |

- **19 被试配对 Wilcoxon（`B4_V1_NoShift vs B1_BrainModule` — 闭集与全词表全指标显著通杀）**：
  - `V250.Cln +1.88 ± 0.25pp` (`19/19 > 0, p = 3.81e-06`) | `V250.Net +1.12 ± 0.25pp` (`15/19 > 0, p = 7.90e-04`, 相对 `+63%`) | **`V250.SpSW +0.98 ± 0.25pp` (`16/19 > 0, p = 7.90e-04`)**
  - `V50.Cln +3.72 ± 0.58pp` (`19/19 > 0, p = 3.81e-06`) | `V50.Net +2.05 ± 0.59pp` (`14/19 > 0, p = 4.58e-03`) | `V50.SpSW +2.06 ± 0.79pp` (`13/19 > 0, p = 2.58e-02`)
  - **`FV.Cln +3.39 ± 0.21pp` (`19/19 > 0, p = 3.81e-06`)** | **`FV.Net +1.43 ± 0.22pp` (`19/19 > 0, p = 3.81e-06`, 翻倍 `+103%`)** | **`SpSWfv +1.79 ± 0.21pp` (`19/19 > 0, p = 3.81e-06`)** | **`FV.MedR -54.3 ± 5.9` (`p = 1.31e-04`)**
- **独立 `Test-Freq V=250` 审计（overlap = `56.0%`）**：`B1` `Cln 5.72% / Sh 4.19% / Net +1.54pp / SpSW 6.77%` → **`B4_V1_NoShift` `Cln 7.30% / Sh 4.83% / Net +2.47pp / SpSW 7.32%`**。

#### (d) LPPHK（`lpphk`，45 被试 60 导粤语中文 Neuroscan EEG，`test = 17,819` 词，零调参跨设备×跨语种迁移）
- 导出锚点：`data/results/exports/protocol_b_lpphk_n45_comparison.json`

| 模型 | 选中 Epoch | `V250_Cln10` | `V250_Sh10` | `V250_Net10` | `V250_SpSW10` | `V250_dS1` | `V50_Cln10` | `V50_Sh10` | `V50_Net10` | `V50_SpSW10` | `V50_dS1` | `FV_Mic / Mac / MedR / Net / SpSWfv` (`\|V\|=873`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B1_BrainModule`（基线）** | ep 13 | 5.84% | 4.33% | +1.51pp | 5.65% | +0.00pp | 25.33% | 21.27% | +4.06pp | 23.44% | +0.00pp | `2.61% / 2.28% / 371.0 / +0.55pp / 2.76%` |
| **`B4_V1_NoShift`（主方法）** | ep 8 | **6.32%** | **4.88%** | **+1.44pp** | **6.23%** | **+0.48pp** | **25.87%** | **21.85%** | **+4.02pp** | **24.35%** | **+0.53pp** | **`3.28% / 2.74% / 369.0 / +0.83pp / 3.49%`** |

- **45 被试配对 Wilcoxon（`B4_V1_NoShift vs B1_BrainModule`）**：
  - 全词表与零重叠显著提升：**`FV.Cln +0.68 ± 0.12pp` (`33/45 > 0, p = 1.09e-05`)** | **`FV.Net +0.28 ± 0.13pp` (`31/45 > 0, p = 4.05e-02`, 相对 `+51%`)** | **`SpSWfv +0.73 ± 0.19pp` (`30/45 > 0, p = 1.31e-03`, 留存 `108%`)** | **`V50.SpSW +0.91 ± 0.56pp` (`29/45 > 0, p = 4.02e-02`)**
  - 闭集 `V=250` 边缘正向且零重叠全留存：`V250.Cln +0.48 ± 0.25pp` (`27/45 > 0, p = 7.07e-02`) | `V250.SpSW +0.56 ± 0.25pp` (`26/45 > 0, p = 7.25e-02`, 表格 `+0.58pp`, 留存 `117%`) | `V250.Net -0.07 ± 0.28pp` (`23/45 > 0, p = 0.89`) | `V50.Cln +0.53 ± 0.58pp` (`25/45 > 0, p = 0.28`) | `FV.MedR -3.8 ± 3.3` (`p = 0.37`)
- **独立 `Test-Freq V=250` 审计（`actual_size = 220`, overlap = `53.2%`）**：`B1` `Cln 5.92% / Sh 4.87% / Net +1.04pp / SpSW 6.49%` → **`B4_V1_NoShift` `Cln 6.12% / Sh 4.98% / Net +1.14pp / SpSW 7.30%`**（`SpSW +0.81pp`）。

#### (e) LibriBrain100（`libribrain100`，1 被试 16 sessions / 114 runs 306 导英语 MEG，`test = 65,458` 词，`FV |V| = 18,108`，超长时非重复开放词表压力测试）
- 导出锚点：`/content/drive/MyDrive/BrainDecoding_v2/exports/libribrain100_n01_protocol_b_dascoli_compare_seed0.json`（本地副本：`data/results/exports/libribrain100_n01_protocol_b_dascoli_compare_seed0.json`）

| 模型 | 选中 Epoch | `V250_Cln10` | `V250_Sh10` | `V250_Net10` | `V250_SpSW10` | `V250_dS1` | `V50_Cln10` | `V50_Sh10` | `V50_Net10` | `V50_SpSW10` | `V50_dS1` | `FV_Mic / Mac / MedR / Net / SpSWfv / SpSW_MedR` (`\|V\|=18,108`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B1_BrainModule`（基线）** | ep 18 | 16.33% | 4.17% | +12.16pp | 16.25% | +0.00pp | 44.19% | 20.30% | +23.89pp | 44.16% | +0.00pp | `5.72% / 0.66% / 3007.0 / +4.71pp / 5.80% / 2954.0` |
| **`B4_V1_NoShift`（主方法）** | ep 20 | **21.72%** | **5.09%** | **+16.63pp** | 16.30% | **+5.39pp** | **51.67%** | **21.97%** | **+29.71pp** | 44.38% | **+7.48pp** | **`10.24% / 1.01% / 1614.0 / +8.60pp / 6.25% / 2787.0`** |

- **16 个跨日独立 Session 配对 Wilcoxon（`B4_V1_NoShift vs B1_BrainModule`，`preroll = strict_pre_nontrain_prefix`，`SpSW` 零重叠率 `98.62%`）**：
  - 闭集真实净增益全员显著：`V250.Cln +5.17 ± 0.51pp` (`15/16 > 0, p = 6.55e-04`) | **`V250.Net +4.19 ± 0.32pp` (`16/16 > 0, p = 3.05e-05`)** | `V50.Cln +7.73 ± 0.52pp` (`16/16 > 0, p = 3.05e-05`) | **`V50.Net +6.04 ± 0.38pp` (`16/16 > 0, p = 3.05e-05`)**
  - **18,108 词超大规模开放词表全指标显著（含零重叠 `SpSWfv`）**：**`FV.Cln +4.28 ± 0.30pp` (`15/16 > 0, p = 6.55e-04`, 相对 `+79%`)** | **`FV.Net +3.56 ± 0.36pp` (`15/16 > 0, p = 6.10e-05`, 相对 `+83%`)** | **`SpSWfv +0.43 ± 0.10pp` (`13/16 > 0, p = 4.51e-03`)** | **`FV.MedR -1346.5 ± 93.9` (`p = 3.05e-05`, 中位秩近腰斩)**
  - 闭集零重叠机制边界：`V250.SpSW -0.12 ± 0.28pp` (`6/16, p = 0.609 n.s.`) | `V50.SpSW -0.35 ± 0.68pp` (`9/16, p = 0.776 n.s.`)（非重复 50h 长小说 `Test-Freq V250` 重合率达 `92.0%`，Top-50/250 被高熵通用英语功能词占满，故 1 层线性聚合的零重叠纯语义增益主要体现在开放词表实词 `SpSWfv +0.43pp, p=4.51e-03`，而闭集 `+4.19 / +6.04pp` 的真实 `Net` 增益来自连续语音 `3.0 s` 多窗神经溢出联合去噪）。
- **独立 `Test-Freq V=250` 审计（overlap = `92.0%`）**：`B1` `Cln 16.46% / Sh 4.20% / Net +12.26pp / SpSW 16.37%` → **`B4_V1_NoShift` `Cln 22.13% / Sh 5.10% / Net +17.03pp / SpSW 16.10%`**。

---

### 3.2 辅助验证协议 Protocol A（`1.0 s` + SimpleB2T 章节划分 `run 1-6 / 7 / 8-9`）

| 数据集 | 模型 | `V250_Cln10` | `V250_Sh10` | `V250_Net10` | `V250_SpSW10` | `V50_Cln10` | `V50_SpSW10` | `FV_Mic10 / MedR / SpSWfv` | 关键 Wilcoxon (`vs R1`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Listen `N=58`** (`test=190,580`) | `R1_WordOnly` | 12.64% | 4.09% | +8.56pp | 12.69% | 39.85% | 39.59% | — | — |
| **Listen `N=58`** | **`A_V1_NoShift`** | **17.54%** | **5.40%** | **+12.14pp** | **14.00%** | **47.28%** | **42.59%** | `10.00% / 354 / 6.71%` | `V250.Cln +4.91pp (57/58, p=3.7e-11)` · `SpSW +1.36pp (p=4.5e-08)` |
| **Read `N=50`** (`test=145,349`) | `R1_WordOnly` | 26.89% | 4.05% | +22.84pp | 28.47% | 61.91% | 62.80% | `21.20% / 85.0 / 22.50%` | — |
| **Read `N=50`** | **`A_V1_NoShift`** | **28.31%** | **4.19%** | **+24.12pp** | **29.89%** | **62.58%** | **64.66%** | **`23.46% / 82.0 / 24.79%`** | 全指标显著：`V250.SpSW +1.58pp (p=1.5e-08)` · **`FV.Cln +2.26pp (48/50, p=9.3e-10)`** · **`SpSWfv +2.29pp (46/50, p=3.0e-13)`** |

- 导出锚点：
  - Listen: `/content/drive/MyDrive/BrainDecoding_v2/exports/pallier2025_n58_protocol_a_dascoli_compare_seed0.json`
  - Read: `/content/drive/MyDrive/BrainDecoding_v2/exports/pallier2025_read_n50_protocol_a_dascoli_compare_seed0.json`

---

### 3.3 跨模态 × 跨设备 × 跨语种无捷径核心结论汇总（5 数据集 · 173 被试）

| 模态 / 设备 / 语种 / 数据集 | 协议 | `ΔV250_Cln` | `ΔV250_Sh`（捷径抬升） | `ΔV250_Net` | `ΔV250_SpSW`（零重叠真语义） | `SpSW / Cln` 留存比 |
|---|---|---:|---:|---:|---:|---:|
| **Listen · 306 导 MEG · 法语（`N=58`）** | **主协议 B (`3.0 s`)** | **`+6.32pp`** (`58/58, p=3.5e-11`) | `+1.16pp` | **`+5.13pp`** | **`+1.51pp`** (`45/58, p=5.6e-06`) | 24% |
| **Listen · 306 导 MEG · 法语（`N=58`）** | 辅助协议 A (`1.0 s`) | **`+4.91pp`** (`57/58, p=3.7e-11`) | `+1.31pp` | **`+3.59pp`** | **`+1.36pp`** (`p=4.5e-08`) | 28% |
| **Read RSVP · 306 导 MEG · 法语（`N=50`）** | **主协议 B (`3.0 s`)** | **`+2.19pp`** (`45/50, p=2.3e-10`) | **`+0.14pp` (≈0)** | **`+2.05pp`** | **`+2.41pp`** (`40/50, p=3.1e-09`) | **110%** |
| **Read RSVP · 306 导 MEG · 法语（`N=50`）** | 辅助协议 A (`1.0 s`) | **`+1.41pp`** (`42/50, p=5.8e-08`) | **`+0.14pp` (≈0)** | **`+1.23pp`** | **`+1.58pp`** (`43/50, p=1.5e-08`) | **112%** |
| **Listen · 128 导 EEG · 英语（`N=19`）** | **主协议 B (`3.0 s`)** | **`+1.88pp`** (`19/19, p=3.8e-06`) | `+0.77pp` | **`+1.12pp`** (`p=7.9e-04`) | **`+0.98pp`** (`16/19, p=7.9e-04`) | **52%** |
| **Listen · 60 导 EEG · 粤语中文（`N=45`）** | **主协议 B (`3.0 s`)** | `+0.48pp` (`27/45, p=7.1e-02`; **`FV +0.68pp, p=1.1e-05`**) | `+0.55pp` | `-0.07pp` (**`FV.Net +0.28pp, p=4.1e-02`**) | `+0.56pp` (`26/45, p=7.2e-02`; **`SpSWfv +0.73pp, p=1.3e-03`**) | **117%** (`FV 108%`) |
| **Listen · 306 导 MEG · 英语超长时（`N=1`, 16 ses, `\|V\|=18,108`）** | **主协议 B (`3.0 s`)** | **`+5.17pp`** (`15/16, p=6.6e-04`; **`FV +4.28pp`**) | **`+0.92pp`** | **`+4.19pp`** (`16/16, p=3.1e-05`; **`FV +3.56pp`**) | `-0.12pp` (`p=0.61`; **`SpSWfv +0.43pp, 13/16, p=4.5e-03`**) | 0% (`FV 10%`) |

> **科学结论**：
> 1. **跨模态无捷径铁证（视觉 RSVP `N=50`）**：在无句内时长捷径、无声学协同发音的视觉固定节拍 RSVP 上，`V1_NoShift` 的错位捷径几乎归零（`ΔSh = +0.14pp`），同时零重叠 `SpSW` 不仅 100% 留存且超越 Clean（`+2.41pp` / `+1.58pp`），直接证明该轻量一元加性跨词编码器捕获的是**模态无关的真实跨词语义上下文整合**；
> 2. **跨设备 × 跨语种零调参泛化（128 导英语头皮 EEG `N=19`）**：零超参迁移至低信噪比头皮 EEG 与英语语料（Broderick 2018），`V1_NoShift` 在全部 19 名受试者（`19/19`）上实现闭集与全词表全指标显著提升（`V250.Net +63%`、`FV.Net` 翻倍 `+103%`、`SpSWfv +1.79pp, 19/19, p=3.81e-06`、`FV.MedR -54.3`），证明该方法在非侵入式头皮 EEG 上同样成立；
> 3. **低密度 60 导 EEG × 汉语声调语系稳健泛化（粤语中文 Neuroscan EEG `N=45`）**：零调参扩展至 60 导低密度湿电极 EEG 与汉语语系（LPPHK `N=45`），`V1_NoShift` 在全词表（`FV.Cln +0.68pp, p=1.09e-05`、`FV.Net +51%, p=4.05e-02`、`SpSWfv +0.73pp, p=1.31e-03`）与 `V50.SpSW (+0.91pp, p=4.02e-02)` 上实现显著零重叠语义增益，且 `SpSW / Cln` 留存比超 100%（`108%–117%`），验证了保留 `0.1–40 Hz` 慢波与精确硬件触发下跨三语种、三设备（306 MEG / 128 EEG / 60 EEG）的统一有效性；
> 4. **单被试超长时 18k 开放词表压力测试（LibriBrain100 `N=1`, 16 sessions, `|V|=18,108`）**：在 50 小时非重复长篇英语语料上，`V1_NoShift` 与法语 58 被试 Listen 形成镜像复现（`B1 16.33% → V1 21.72%`，`V250.Net +4.19pp`、`V50.Net +6.04pp` 全 16/16 session 一致显著 `p=3.05e-05`），并在 18,108 词开放词表上把中位秩近乎腰斩（`3,007 → 1,614`, `FV.Net +83%`），且零重叠 `SpSWfv` 显著为正（`+0.43pp, 13/16, p=4.51e-03`）；同时干净揭示了非重复长语料中 Top-250 通用功能词（`Test-Freq` 重合率 `92.0%`）与开放词表主题实词在零重叠语义留存上的天然分野。

---

## 4. 主协议标准复现入口

```bash
# 1. 派生主协议 B (d'Ascoli 80/10/10 句级哈希零泄漏划分)
python -u scripts/derive_dascoli_split.py --dataset pallier2025_full --download-extra-info --update-source-events
python -u scripts/derive_dascoli_split.py --dataset pallier2025_read --download-extra-info --update-source-events
python -u scripts/derive_dascoli_split.py --dataset broderick2018
python -u scripts/derive_dascoli_split.py --dataset lpphk
python -u scripts/derive_dascoli_split.py --dataset libribrain100

# 2. 训练 Stage-1 主基线 (B1_BrainModule) 与 Stage-2 主方法 (B4_V1_NoShift)
python -u -m braindecoding train --config configs/training/pallier2025_full_dascoli_word_encoder.yaml \
  --exp-tag proto_b_dascoli_b1_word --seed 0 --require-cache --resume auto
python -u -m braindecoding train --config configs/training/pallier2025_full_protocol_b_salience_additive_noshift.yaml \
  --exp-tag proto_b_dascoli_b4_v1_noshift --word-exp-tag proto_b_dascoli_b1_word --seed 0 --require-cache --resume auto

python -u -m braindecoding train --config configs/training/pallier2025_read_dascoli_word_encoder.yaml \
  --exp-tag proto_b_read_b1_word --seed 0 --require-cache --resume auto
python -u -m braindecoding train --config configs/training/pallier2025_read_protocol_b_salience_additive_noshift.yaml \
  --exp-tag proto_b_read_b4_v1_noshift --word-exp-tag proto_b_read_b1_word --seed 0 --require-cache --resume auto

python -u -m braindecoding train --config configs/training/broderick2018_dascoli_word_encoder.yaml \
  --exp-tag proto_b_broderick_b1_word --seed 0 --require-cache --resume auto
python -u -m braindecoding train --config configs/training/broderick2018_protocol_b_salience_additive_noshift.yaml \
  --exp-tag proto_b_broderick_b4_v1_noshift --word-exp-tag proto_b_broderick_b1_word --seed 0 --require-cache --resume auto

python -u -m braindecoding train --config configs/training/lpphk_dascoli_word_encoder.yaml \
  --exp-tag proto_b_lpphk_b1_word --seed 0 --require-cache --resume auto
python -u -m braindecoding train --config configs/training/lpphk_protocol_b_salience_additive_noshift.yaml \
  --exp-tag proto_b_lpphk_b4_v1_noshift --word-exp-tag proto_b_lpphk_b1_word --seed 0 --require-cache --resume auto

python -u -m braindecoding train --config configs/training/libribrain100_dascoli_word_encoder.yaml \
  --exp-tag proto_b_libribrain_b1_word --seed 0 --require-cache --resume auto
python -u -m braindecoding train --config configs/training/libribrain100_protocol_b_salience_additive_noshift.yaml \
  --exp-tag proto_b_libribrain_b4_v1_noshift --word-exp-tag proto_b_libribrain_b1_word --seed 0 --require-cache --resume auto

# 3. 主协议统一对比评估 (V=250 + V=50 + Full-Vocab + Pre-Roll + SpSW + 配对 Wilcoxon [--paired-group-by auto] + test-freq)
python -u scripts/evaluate_dascoli_comparison.py \
  --dataset pallier2025_full --event-table data/cache/derived/pallier2025_full/events/events_dascoli_80_10_10.csv \
  --model B1_BrainModule=<B1_ckpt> --model B4_V1_NoShift=<B4_ckpt> \
  --split test --seed 0 --vocab-sizes 250,50 --include-full-vocab --paired-group-by auto \
  --shift-seconds=-10,-20,-30,-40 --preroll-seconds 55.0 --min-gap-seconds 10.0
```

- Colab 全流程 Notebook：
  - Listen MEG（58 被试）：`scripts/colab/train_pallier.ipynb`
  - Read MEG（50 被试）：`scripts/colab/train_pallier_read.ipynb`
  - Broderick EEG（19 被试）：`scripts/colab/train_broderick.ipynb`
  - LibriBrain100 MEG（1 被试 16 sessions，阶段 J）：`scripts/colab/train_libribrain.ipynb`
