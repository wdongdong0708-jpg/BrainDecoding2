---
name: stage2-context-architecture-experiments
description: >-
  Guides Stage-2 cross-word context architecture design, progressive ablation gating,
  Clean-vs-SpSW trade-off diagnosis, and Colab T4/L4 pre-extraction troubleshooting
  in the BrainDecoding MEG/EEG project under the official Primary Protocol B (3.0s +
  d'Ascoli 80/10/10) and Primary Method V1_NoShift across LittlePrinceListen (N=58),
  LittlePrinceRead (N=50), Broderick2018 EEG (N=19), LPPHK Cantonese EEG (N=45), and
  LibriBrain100 MEG (N=1, 16 sessions, |V|=18,108). Use whenever designing, modifying,
  debugging, or evaluating Stage-2 context encoders, debiasing/loss/augmentation
  upgrades, or Colab Stage-2 runs.
---

# BrainDecoding Stage-2 跨词架构实验与运行规范

本 Skill 定义并固化当前仓库的**正式实验主协议（Protocol B）**与**正式实验主方法（`V1_NoShift`）**，沉淀自 5 数据集（双模态 × 三设备 × 三语种 **173 名独立受试者**）——`pallier2025_full`（Listen 法语听觉 MEG，58 被试）、`pallier2025_read`（Read 法语视觉 RSVP MEG，50 被试）、`broderick2018`（Broderick 2018 英语 128 导 BioSemi EEG，19 被试）、`lpphk`（LPPHK 粤语中文 60 导 Neuroscan EEG，45 被试）与 `libribrain100`（LibriBrain100 英语 306 导 MEG，1 被试 16 sessions / 114 runs，`|V|=18,108`）——的全量实验与运行排错，用于避免重复踩坑并规范后续一切 Stage-2 迭代与论文实验。

---

## 一、正式确立的主协议、主方法与权威基准锚点

### 1. 正式主协议与辅助验证协议
- **实验主协议（Primary Protocol）：Protocol B（d'Ascoli 对齐 `3.0 s` + `80/10/10` 句级哈希零泄漏划分）**
  - **信号与切窗**：`0.1–40 Hz` 带通 → `50 Hz` 重采样 → 按录音逐通道 `RobustScaler`；窗口 `3.0 s`（`150` 采样点，`start_offset=0.0 s`），窗口前 `0.5 s` 基线扣除，`clamp=5.0`；法/英目标词向量为冻结 `t5-large` 第 12 层（`layer_fraction=0.5`, `d=1024`, $\ell_2$ 归一化），粤语中文（`lpphk`）为冻结 `BAAI/bge-m3`（`CLS`, `d=1024`, $\ell_2$ 归一化）。
  - **划分契约**：基于句边界对齐的确定性 SHA-256 哈希 `80/10/10` 划分（`events_dascoli_80_10_10.csv`），连通分量强保证跨划分重复句文本泄漏 `0/0/0`。
  - **主数据集（5 数据集 · 双模态 × 三设备 × 三语种 · 173 被试）**：
    1. `pallier2025_full`（OpenNeuro `ds007523`, LittlePrinceListen 法语 MEG, **58 被试**, `test=77,054` 词）；
    2. `pallier2025_read`（OpenNeuro `ds007524`, LittlePrinceRead 法语视觉 RSVP MEG, **50 被试**, `test=60,766` 词；强制使用 `STI101` 硬件词长触发对齐、清理 `>2048` 偏移并统一 306 通道顺序）；
    3. `broderick2018`（Dryad Natural Speech 英语 128 导 BioSemi EEG, **19 被试**, `test=23,309` 词, `FV |V|=1,356`；`0.1–40 Hz`, 无乳突重参考，剥离 `-cNN` 分块后缀做 `80/10/10` 零泄漏句级哈希划分）；
    4. `lpphk`（OpenNeuro `ds004718`, LPPHK 粤语中文 60 导 Neuroscan 湿电极 EEG, **45 名完整被试**, `test=17,819` 词, `FV |V|=873`；先验 `.set/.fdt` 字节完整性拦截 6 名截断被试，60 导 CAR + `0.1–40 Hz` + 20 成分 FastICA 去眼电 + `50 Hz` + 4 问答分段 + `STIM2` 硬件句触发对齐 + `BAAI/bge-m3`）；
    5. `libribrain100`（PNPL Sherlock 英语 306 导 MEG, **1 名超长时被试** / 16 个独立采集 session / 114 runs, `test=65,458` 词, `FV |V|=18,108`；用于超大规模非重复开放词表与多窗连续语音溢出压力测试，评估以 `--paired-group-by auto` 按 16 sessions 配对 Wilcoxon）。
  - **核心评估与早停口径**：早停锁定 `early_stop_metric: vocab250`（训练集 Top-250 词均衡 Macro Top-10，防长尾方差拖偏）；测试统一评估 **`V=250`（主指标）、`V=50`、`Full-Vocab`（`--include-full-vocab`）** 下的 **`Clean / Pre-Roll Shifted (-10,-20,-30,-40s, preroll=55s) / Net (Cln-Sh) / SpSW (>=10s 零重叠同词拼接)`** + **配对 Wilcoxon 检验（多被试按被试、单被试按 session）** + **独立 `test-freq V=250` 审计**。
- **辅助验证协议（Auxiliary Validation Protocol）：Protocol A（`1.0 s` 窗 + SimpleB2T 章节划分 `run 1-6/7/8-9`）**
  - 用于验证主方法在**更短词窗（`1.0 s`）**与**跨未见章节分布偏移**下的稳健性，不替代 Protocol B 作为主实验与主消融默认协议。

### 2. 正式主方法与唯一有效单窗基线
- **唯一有效非捷径单窗基线（Stage-1 Baseline）：`B1_BrainModule`**
  - 严格对齐 d'Ascoli et al. (2025) 原版 `3.0 s` 单窗卷积基座（`DilatedConvEncoder`, `fp32/TF32, bs=128, lr=1e-4, wd=0.0, 50ep, patience=10, vocab250`），第二阶段全程冻结作底。
  - **重要声明**：原论文含 16 层端到端 Transformer 的版本（`B2` / `Ours`）已被证实存在严重隐式时间/词长捷径，**不再作为主性能对比基线**，仅作捷径诊断负对照。
- **正式实验主方法（Stage-2 Primary Method）：`V1_NoShift`（`B4_V1_NoShift`）**
  - **架构**：冻结 Stage-1 `B1_BrainModule` + 1 层纯词内一元显著性门控加性上下文编码器 `SalienceGatedAdditiveEncoder`（`16×32`, `max_relative_distance=24`, `residual_max_norm=0.65`, `attention_dropout=0.1`），严格保持跨词线性聚合与末段文本锥轴锁。
  - **训练与推理**：纯 Clean SigLIP（`siamese_debiased.enabled=false` 或 `--no-siamese-debiased`，保留 `preextract_frozen_cnn=true` 单路 GPU 预提取极速路径；`AdamW lr=3e-4, wd=0.01, bs=128, 30ep, patience=6, early_stop=vocab250`），训练与测试均为无错位单次前向（$\eta_{\text{eval}}=0.0$）。
  - **标准一键配置**：
    - Listen MEG 主协议：`configs/training/pallier2025_full_protocol_b_salience_additive_noshift.yaml`（等价于 `pallier2025_full_dascoli_salience_additive_context.yaml --no-siamese-debiased`）
    - Read MEG 主协议：`configs/training/pallier2025_read_protocol_b_salience_additive_noshift.yaml`（等价于 `pallier2025_read_dascoli_salience_additive_context.yaml --no-siamese-debiased`）
    - Broderick EEG 主协议：`configs/training/broderick2018_protocol_b_salience_additive_noshift.yaml`
    - LPPHK EEG 主协议：`configs/training/lpphk_protocol_b_salience_additive_noshift.yaml`
    - LibriBrain100 MEG 主协议：`configs/training/libribrain100_protocol_b_salience_additive_noshift.yaml`

### 3. 主协议与辅助协议权威锚点（`seed=0`，后续所有新实验以此为晋级参照）

| 数据集 / 协议 | 模型 | `V250_Cln10` | `V250_Sh10` | `V250_Net10` | `V250_SpSW10` | `V50_Cln10` | `V50_SpSW10` | `FV_Mic10 / MedR / SpSWfv` | 配对 Wilcoxon (`vs Stage-1`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Listen MEG `N=58` · 主协议 B** | `B1_BrainModule` | 16.32% | 4.41% | +11.91pp | 18.04% | 41.97% | 42.55% | — | 基线（已超原文 `13.55%`） |
| **Listen MEG `N=58` · 主协议 B** | **`B4_V1_NoShift`** | **22.45%** | **5.57%** | **+16.88pp** | **19.47%** | **48.89%** | **45.60%** | `11.66% / 341 / 9.52%` | `V250.Cln +6.32pp (58/58, p=3.5e-11)` · `Net +5.13pp` · `SpSW +1.51pp (p=5.6e-06)` |
| **Read MEG `N=50` · 主协议 B** | `B1_BrainModule` | 33.82% | 4.61% | +29.20pp | 33.21% | 65.83% | 65.57% | `25.54% / 79 / 28.45%` | 视觉 RSVP 基线 |
| **Read MEG `N=50` · 主协议 B** | **`B4_V1_NoShift`** | **36.12%** | **4.75%** | **+31.36pp** | **35.50%** | **66.41%** | **66.54%** | `25.11% / 94 / 28.32%` (`FV_Mac 13.50%`) | `V250.Cln +2.19pp (45/50, p=2.3e-10)` · `Net +2.05pp` · **`SpSW +2.41pp (p=3.1e-09)`** |
| **Broderick EEG `N=19` · 主协议 B** | `B1_BrainModule` | 6.45% | 4.68% | +1.77pp | 6.96% | 25.25% | 25.24% | `4.55% / 519 / 5.06%` | 128 导英语头皮 EEG 基线 |
| **Broderick EEG `N=19` · 主协议 B** | **`B4_V1_NoShift`** | **8.33%** | **5.45%** | **+2.88pp** | **7.94%** | **28.97%** | **27.31%** | **`7.94% / 465 / 6.86%`** (`FV_Net +2.83pp`) | 全指标通杀：`V250.Cln +1.88pp (19/19, p=3.8e-06)` · `Net +1.12pp` · `SpSW +0.98pp` · **`SpSWfv +1.79pp (19/19, p=3.8e-06)`** |
| **LPPHK EEG `N=45` · 主协议 B** | `B1_BrainModule` | 5.84% | 4.33% | +1.51pp | 5.65% | 25.33% | 23.44% | `2.61% / 371 / 2.76%` | 60 导粤语中文 EEG 基线 |
| **LPPHK EEG `N=45` · 主协议 B** | **`B4_V1_NoShift`** | **6.32%** | **4.88%** | **+1.44pp** | **6.23%** | **25.87%** | **24.35%** | **`3.28% / 369 / 3.49%`** (`FV_Net +0.83pp`) | **`FV.Cln +0.68pp (33/45, p=1.1e-05)`** · **`FV.Net +0.28pp (p=4.1e-02)`** · **`SpSWfv +0.73pp (p=1.3e-03)`** · **`V50.SpSW +0.91pp (p=4.0e-02)`** |
| **LibriBrain100 MEG `N=1` (16 ses) · 主协议 B** | `B1_BrainModule` | 16.33% | 4.17% | +12.16pp | 16.25% | 44.19% | 44.16% | `5.72% / 3007 / 5.80%` (`\|V\|=18,108`) | 单被试 50h 开放词表 MEG 基线 |
| **LibriBrain100 MEG `N=1` (16 ses) · 主协议 B** | **`B4_V1_NoShift`** | **21.72%** | **5.09%** | **+16.63pp** | 16.30% | **51.67%** | 44.38% | **`10.24% / 1614 / 6.25%`** (`FV_Net +8.60pp`) | `V250.Net +4.19pp (16/16, p=3.1e-05)` · `V50.Net +6.04pp (16/16)` · **`FV.Cln +4.28pp (p=6.6e-04)`** · **`SpSWfv +0.43pp (13/16, p=4.5e-03)`** · **`MedR -1346.5`** |
| Listen MEG `N=58` · 辅助协议 A | `R1_WordOnly` → **`A_V1_NoShift`** | `12.64% → 17.54%` | `4.09% → 5.40%` | `+8.56 → +12.14pp` | `12.69% → 14.00%` | `39.85% → 47.28%` | `39.59% → 42.59%` | `10.00% / 354 / 6.71%` | `V250.Cln +4.91pp (57/58, p=3.7e-11)` · `SpSW +1.36pp (p=4.5e-08)` |
| Read MEG `N=50` · 辅助协议 A | `R1_WordOnly` → **`A_V1_NoShift`** | `26.89% → 28.31%` | `4.05% → 4.19%` | `+22.84 → +24.12pp` | `28.47% → 29.89%` | `61.91% → 62.58%` | `62.80% → 64.66%` | `21.20→23.46% / 85→82 / 22.50→24.79%` | 全指标通杀：`V250.SpSW +1.58pp` · **`FV.Cln +2.26pp (48/50, p=9.3e-10)`** |

---

## 二、实验设计与门禁铁律

1. **主协议先行，再扩辅助协议与跨模态验证**
   - 任何新组件/消融默认在**主协议 Protocol B + 主方法 `V1_NoShift`**（`pallier2025_full` 58 被试）上做单变量对照并过门禁；通过后再补跑 `pallier2025_read`（50 被试，Protocol B）与辅助协议 Protocol A 验证稳健性。
   - 严禁在负向或未经验证的底座上串联多个新组件；正交训练/校准/损失改进必须直接挂载在 **`V1_NoShift`** 主底座上。
2. **固定全量被试筛选（已有缓存时不退回 10 被试）**
   - Stage-2 单步真实净增益通常为 `+0.3 ~ +2.0pp`；58/50 被试配对 SEM 仅 `±0.16 ~ ±0.27pp`，退回 10 被试会使 SEM 放大 ~2.4× 且诱发全词表长尾过拟合（实测 Read `N=10` 协议 A `FV_Mic -1.46pp`，扩至 `N=50` 立即逆转为 `+2.26pp, 48/50`）。
   - 省时采用“**保持全量 58/50 被试、先跑主协议 Protocol B 探路，过关再补 Protocol A**”，而非缩减被试数。
3. **闭集 + 全词表（`--include-full-vocab`）+ `SpSW` 联合门禁**
   - 每阶必须同时审视 `V250`、`V50` 与 `Full-Vocab`（`FV_Mic10 / FV_Mac10 / FV_MedR / SpSWfv`）的 **`Clean / Sh10 / Net10 / SpSW10`**，以全被试配对 Wilcoxon 检验作晋级判据。
   - 显式拆解 **`Clean - SpSW`**：区分“物理重叠窗口联合去噪”与“零重叠纯语义上下文整合”（Read RSVP 上 `SpSW / Cln = 110%–112%`，证实 `V1_NoShift` 具备纯语义跨词整合能力）。
   - 捷径红线：`V250_Sh10` 不得超过同数据集同协议 `V1_NoShift` 基线 `+0.3pp`（Listen Proto B `<= 5.87%`、Read Proto B `<= 5.05%`、Broderick Proto B `<= 5.75%`、LPPHK Proto B `<= 5.18%`、LibriBrain100 Proto B `<= 5.39%`、Listen Proto A `<= 5.70%`、Read Proto A `<= 4.49%`）。
4. **红队数学边界与三阶段分工铁律（停止在 Stage-2 盲目找非线性）**
   - 14 种跨词结构对抗实测证明：**跨词聚合步必须严格对中心化单窗表征线性**，聚合权重仅依赖相对位置与可用视界，末段保留文本锥轴锁（`r=0.00, Synth FV=0.03%`）。任何跨词后非线性（2 层 GELU/SwiGLU `r=-0.84`、Mamba/S6/GRU `r=+0.75`、目标词门控/双线性 `r=+0.64`、`Q·K` 注意力、奇对称 `tanh`）都会重构窗口重叠量尺；去掉锥轴锁会触发 `Synth-Shared FV 8–9%` 泄漏；`LTI-SSM` 虽安全但表达力已被相对位置核覆盖。
   - **战略推论**：在冻结 `DilatedConvEncoder` 上复杂化 Stage-2 架构已 4 战 4 败（`R1 / R3 / R3b / V1_NbMultiBin`）；后续想显著抬高纯语义检索上限应升级 **Stage-1**（如 `MultiBinResConv` + Butterworth + `min_gap`），高阶非线性多词组合交给离散词空间的 **Stage-3 冻结 `Qwen3-8B-Base` 束搜索**。

---

## 三、已验证的 Stage-2 架构与训练先验（主底座 `V1_NoShift` 之上的正反实证）

### 已证实有效的组件（可作为 `V1_NoShift` 主方法的正交增量消融）
- **主底座 `V1_NoShift`（`SalienceGatedAdditiveEncoder`，1 层纯词内一元门控 + `±24` 句内相对位置 Softmax，纯 Clean SigLIP）**：在 Listen 58 被试与 Read 50 被试双协议均以 `p <= 10^-7 ~ 10^-11` 显著胜出，原生低捷径（Read `ΔSh=+0.14pp`、Listen `V250_Sh10=5.57%`），且无需 5 路错位预提取，单路训练极快。
- **`R0` 纯零空间去偏（`eta_train=0.0, lambda_null=60.0`）**：优于旧 `Ch2`（`eta_train=0.50` 因训练/推理不对称在 Listen 使 `V250_Cln` 反掉 `0.29–0.56pp`）；`R0` 在追平 `V1_NoShift` `V250_Cln` 的同时进一步提升 `V50_Net`、`SpSW` 与 Test-Freq 并压低 `Sh10`。
- **`R2` 在线因果录音去漂移（`apply_causal_session_calibration`, `CausalPast[-∞, -2], M_0=50`）**：跨未见章节测试录音上显著提升 `V50.Net`（`+0.89pp, p=3.4e-7`）与 `V250.Net`（`+0.31pp, p=0.016`），Protocol B 同步正向。
- **`R4a` 混合全词表损失（`HybridSigLipFullVocabCELoss`, `0.5 SigLIP + 0.5 LA-FV-CE`, `alpha_prior=1.0`）**：稳定提升 `Clean` 与 `SpSW`。
- **`R4b` 训练期同词零重叠供体拼接（`TrainTimeDonorSplicer`）**：强力提升零重叠语义 `SpSW`（`+0.67 ~ +1.86pp, p<1e-4`）并压低 `Sh10`；兼顾 `Clean` 时应调轻至 `group_probability=0.10 ~ 0.20`（`0.40` 会略损真实重叠句 `Clean` 约 `-0.5pp`）。
- **`Op3A-v2` 严格线性自解坍缩 + `Lag-1..3` 白化（仅限原生多槽监督且低秩坍缩的 Stage-1）**：仅在 `LibriBrain100` `T2_WordOnly`（`MultiBinResConv`, `r_sig=6.80`）上显著提升全词表 `FV@10`（`+1.44pp`）与 `MedR`（`-285`），不可迁移至无多槽监督的 `DilatedConvEncoder`。

### 已证实失效或过拟合的方向（无新机制时勿重复尝试）
- **勿在 `V1` 上强行启用 `eta_train=0.50` 错位扣除（`Ch2`）**：`V1_NoShift` 原生 `Sh10` 已极低，`eta_train=0.50 vs eta_eval=0.0` 分布失配反致 Listen `V250_Cln` 显著回撤（`-0.29 ~ -0.56pp`），且增加 5× 预提取成本。
- **勿用大半径 99 项固定分母零汇核（`V2`, `max_relative_distance=24`）跑全句**：短句外空位稀释真实邻居权重与梯度，双协议掉 `-0.7 ~ -1.0pp`。
- **勿在 `3.0s` 主协议窗上将精确位置核截断到 `±3` 词**：`3.0s` 窗覆盖约 8–11 个相邻词，砍掉 `±4..±8` 会直接损伤近中程联合去噪。
- **勿在单故事重复语料上加高参数双向复数 LRU（~157 万参数）或 64 词跨句连续块（`recording_chunk`）**：均严重过拟合，且 `recording_chunk` 严禁用于主协议 B 句级哈希划分（防跨划分泄漏）。
- **勿给 `Δ≠0` 邻居侧并联词内 `SwiGLU` 或未对齐干道多时域分箱 PCA（`V1_NbMultiBin`）**：跨 58 被试全口径显著倒退（主协议 B `V250 -1.13pp / SpSW -0.86pp / FV -0.96pp / MedR +35.2`）。

---

## 四、Colab 运行、数据对齐与低内存预提取检查清单

在修改数据适配、预提取、训练循环或 Colab Notebook 时，必须核验以下 7 条防错/防爆内存约束：

1. **新运行时先解包并校验主协议事件表**：Colab `/content/local_cache` 随运行时清空；Listen 运行 `pal-e2-gpu-unpack-split`（58 被试），Read 运行 `pr-b3-unpack-and-split`（50 被试，强制校验 `450/450` 含 `sti101_triggers`、通道顺序 SHA 唯一且可训练率 `>= 90%`）。
2. **OpenNeuro `ds007524`（Read）两大真实数据坑**：
   - 官方 `events.tsv` 的 `onset` 是固定 `300 ms` 步长静态模板（比 `sub-02..50` 真实 `267 ms` RSVP 慢且缺失 `first_samp`），**严禁直接使用**，必须经 `STI101` 词长触发对齐（清理 `>2048` 偏移、`>=90%` 命中门禁）；
   - `sub-47..sub-50`（36 条录音）306 路 MEG 通道集合与 `sub-01..46` 完全一致但为编号升序排列（249/306 位置对调），解包或物化后必须对齐到统一 306 通道顺序。
3. **Colab Drive FUSE 防大归档截断**：打包 GB 级 `.tar` 至 `/content/drive/MyDrive/` 后必须执行 `sync && sleep 15` + 云盘回读校验，并在切换运行时前运行 `drive.flush_and_unmount()`（如 `train_pallier_read.ipynb` 的 `A5`）。
4. **T4 自动降级原生 FP16**：切勿绕过 `resolve_amp_dtype()`，确保在 `sm < 80`（T4）上自动由 `bf16-mixed` 降级为 `torch.float16 + GradScaler`，避免 BF16 软件模拟导致 5–10× 降速。
5. **保持 GPU 向量化单遍切窗与 Eval 单被试直乘**：预提取不得退回 `DataLoader(num_workers=0)` 逐词切磁盘 `mmap`；`SpatialChannelMerger` / `SubjectLinear` 在 `eval` 保留单被试 `torch.matmul` 快路径（零 `state_dict` 改动）。
6. **守住 12.7 GB 主机内存红线与精度一致性（防 `exit 137` 与数值漂移）**：
   - `>= 1 GiB` 预提取走临时盘 `np.memmap` 并以 `_load_preextracted_pt(mmap=True)` 加载；
   - `_extract_single_dataset_stage1_features` 内存中间张量使用 `feature_dtype`（防 `fp32` 被静默量化到 `bf16`）；
   - `targets` 通过词表去重张量 `[V, D]` + `index_select` 在目标设备展开；Colab 2 vCPU 实例统一使用 `--num-workers 2`。
7. **持久共享预提取缓存与 Clean-Only 极速开关**：
   - Colab Stage-2 训练始终设 `BRAINDECODING_PREEXTRACTED_DIR=/content/drive/MyDrive/BrainDecoding_v2/preextracted_cache`；
   - 主方法 `V1_NoShift` 使用 `siamese_debiased.enabled: false` + `preextract_frozen_cnn: true`（或传 `--no-siamese-debiased`），仅做单路 Clean GPU 预提取；使用分组衰减时 YAML 必显式开 `training.decoupled_weight_decay: true`。
