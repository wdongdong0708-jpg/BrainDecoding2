# BrainDecoding

自然连续语流脑磁/脑电（MEG/EEG）词对齐神经解码与局部跨词上下文编码研究代码库。

核心科学主线：
- **实验主协议（Protocol B）**：`3.0 s` 固定词窗（`0.5 s` 基线校正、`clamp = 5.0`）+ d'Ascoli 确定性句级哈希 `80/10/10` 零泄漏划分，以 `V=250` 词均衡 Macro Top-10 为主指标，联合 `V=50`、`Full-Vocab`、Pre-Roll 错位负对照、`SpSW >= 10 s` 零重叠同词拼接与配对 Wilcoxon 检验（多被试按被试配对，单被试超长时 `libribrain100` 按 16 独立采集 session 配对；Protocol A `1.0 s` + 章节划分作辅助验证协议）。
- **实验主方法（`V1_NoShift`）**：第一阶段独立训练并全程冻结单窗卷积基座 **`B1_BrainModule`**（唯一有效非捷径单窗基线；端到端 16 层 Transformer 仅作时间捷径负对照）；第二阶段叠加 1 层纯词内一元门控加性上下文编码器 **`SalienceGatedAdditiveEncoder`**（`V1_NoShift`，纯 Clean SigLIP，严格跨词线性与文本锥轴锁，测试期无错位单次前向 `η_eval = 0.0`），下游 Stage-3 接入冻结 `Qwen3-8B-Base` 单遍左到右束搜索。
- **五数据集 · 双模态 × 三设备 × 三语种 173 被试统一 MEG/EEG 数据底座**：全仓复用唯一词窗数据集 `braindecoding/data/word_window_dataset.py`（`WordWindowDataset`），原生支持五大主数据集——`pallier2025_full`（Listen 法语 306 导 MEG，58 被试）、`pallier2025_read`（Read 法语视觉 RSVP MEG，50 被试，`STI101` 硬件对齐）、`broderick2018`（Broderick 2018 英语 128 导 BioSemi EEG，19 被试）、`lpphk`（LPPHK OpenNeuro `ds004718` 粤语中文 60 导 Neuroscan EEG，45 被试，`STIM2` 硬件对齐）与 `libribrain100`（LibriBrain 英语超长时 306 导 MEG，1 被试 16 sessions / 114 runs，`|V|=18,108` 开放词表压力测试），同时兼容 `armeni2022` 及既有 `.pt` 权重的 10 被试 `pallier2025`。

---

## 1. 仓库顶层架构（5 个核心业务顶层目录）

```text
BrainDecoding/
├── braindecoding/              # 唯一核心 Python 源码包
│   ├── data/                   # 统一 WordWindowDataset、PNPL 适配器、Pallier2025 BIDS 物化、事件表与词向量缓存
│   ├── models/                 # 传感器空间投影、膨胀卷积脑编码器、分组上下文 Transformer 与主词嵌入模型
│   ├── training/               # 通用 MEG 词任务、孪生去偏训练（损失/预提取/定长前向/评估解耦）与工作流编排
│   ├── decoding/               # 神经词表得分导出、增量 KV-Cache 语言模型打分、单遍静态束搜索、多尺度扫描与 S3 流水线
│   └── evaluation/             # 检索指标、统计显著性（scipy.stats）、词级检索评测与序列解码多维评测
├── configs/                    # 实验超参数与协议配置（.yaml）
│   ├── controls/               # 负对照配置（temporal_shift / zero_signal）
│   ├── training/               # Stage 1 / 2.1 / 2.2 / 2.3 与孪生去偏训练配置
│   ├── decoding/               # S3 序列解码协议配置（sequence_decoding_protocol.yaml）
│   ├── evaluation/             # 留出集评测与长窗对照配置
│   └── word_decoding/          # 数据集底层契约（base.yaml）与词级阶段配置
├── data/                       # 冻结协议清单（manifests/）与本地缓存目录（cache/、results/ 均由 .gitignore 忽略）
├── scripts/                    # 薄层 CLI 入口（build_derived_data.py、decode_sentences.py）与云端缓存/环境工具
└── tests/                      # 自动化单元测试（core / data / training / decoding / evaluation）
```

---

## 2. 支持的 MEG/EEG 数据集与核心模块速查

| 数据集标识 | 来源与说明 | 默认预处理契约 |
| :--- | :--- | :--- |
| `pallier2025` | Pallier 2025 法语《小王子》10 被试本地 BIDS 派生缓存（严格保持既有 `.pt` 权重零重训加载） | 50 Hz + 单记录 `RobustScaler` + 0.5 s 基线扣除 + `[-5, 5]` 截断 |
| `pallier2025_full` | 经 `pnpl`/OpenNeuro `ds007523` 拉取的 58 被试 LittlePrinceListen 听觉 MEG（主数据集） | 强制 `standardize=False`，单记录 `RobustScaler`，主协议 `3.0 s + 80/10/10` |
| `pallier2025_read` | 经 OpenNeuro `ds007524` S3 直通拉取的 50 被试 LittlePrinceRead 视觉 RSVP MEG（主数据集） | 同上，强制 `STI101` 硬件词长触发对齐与 306 通道顺序标准化 |
| `broderick2018` | Broderick 2018 英语自然听觉 128 导 BioSemi EEG（19 被试，主数据集） | `0.1–40 Hz` + `50 Hz` + 单记录 `RobustScaler`，无乳突重参考，主协议 `3.0 s + 80/10/10` |
| `lpphk` | OpenNeuro `ds004718` 粤语中文自然听觉 60 导 Neuroscan 湿电极 EEG（45 名完整被试，主数据集） | 60 导 CAR + `0.1–40 Hz` + FastICA 去眼电 + `50 Hz` + 4 问答分段 `RobustScaler`，`STIM2` 硬件对齐 + `BAAI/bge-m3`，主协议 `3.0 s + 80/10/10` |
| `libribrain100` | 经 `pnpl` 拉取的 LibriBrain 英语超长时 306 导 MEG（`sub-0` 16 sessions / 114 runs，`|V|=18,108`，第五主数据集） | 强制 `standardize=False`，单记录 `RobustScaler`，主协议 `3.0 s + 80/10/10`，`--paired-group-by auto` 自动按 16 独立 session 配对 Wilcoxon |
| `armeni2022` | 经 `pnpl` 拉取的 Armeni 2022 英语 MEG 数据集（3 被试动态提取） | 同上，支持 `sensor_xyz` 坐标投影 |

| 子包 | 代表模块 | 核心职责 |
| :--- | :--- | :--- |
| `braindecoding.data` | `word_window_dataset.py` | 全仓唯一 MEG/EEG 词窗 Dataset（`WordWindowDataset` / `DerivedMegWordDataset`），支持 `baseline_seconds` 与严格过去 `preroll` |
| `braindecoding.data` | `pnpl_dataset_adapter.py`, `broderick2018_dataset.py`, `lpphk_dataset.py` | 物化 `pallier2025_full` / `pallier2025_read` / `broderick2018` / `lpphk` / `libribrain100` / `armeni2022` 派生缓存与规范中文事件表 |
| `braindecoding.data` | `pallier2025_dataset.py` | 本地 BIDS 原始文件解析与事件表/信号物化，Dataset 轻量继承 `WordWindowDataset` |
| `braindecoding.models` | `embedding.py`, `brain_encoder.py`, `spatial.py`, `transformer.py` | 冻结权重契约的核心神经架构（由 `tests/core/test_checkpoint_state_dict_compat.py` 锁定参数键哈希） |
| `braindecoding.training` | `meg_word_task.py`, `workflow_runner.py` | 通用 MEG 词任务构建、事件表动态受试者提取与四阶段工作流执行器 |
| `braindecoding.training` | `siamese_debiased_training.py`, `debiased_{losses,preextraction,padded_forward,preextracted_forward,preextracted_eval}.py` | 冻结 CNN 特征预提取与三档去偏训练（`null_space` / `amortized_timing` / `legacy_siamese`） |
| `braindecoding.decoding` | `neural_score_exporter.py`, `language_model_scoring.py`, `rolling_beam_search.py`, `beam_search_sweeps.py`, `sentence_decoding_pipeline.py` | 单遍左到右束搜索（`Brain-Only` / `LM-Only` / `Brain + LM`）、验证集校准、跨被试 $k$ 聚合与多尺度词表扫描 |
| `braindecoding.evaluation` | `word_retrieval_{evaluation,statistics,metrics,controls,common_horizon,single_stage,control_selection,multiseed_controls,multiseed,cross_model,runner}.py`, `sequence_decoding_evaluation.py` | 词级检索评估（基于 `scipy.stats`）、负对照与跨模型配对检验、序列解码 6 维指标与材料块置换检验 |

---

## 3. 环境变量与常用命令

### 环境变量路径解耦

| 环境变量 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `BRAINDECODING_DATA_DIR`（兼容 `BRAINDATA_ROOT`） | 原始数据目录 | `D:/dataset` |
| `BRAINDECODING_CACHE_DIR` | 派生特征缓存目录 | `data/cache/derived` |
| `BRAINDECODING_RESULTS_DIR` | 训练检查点与评估输出目录 | `data/cache/runs` |
| `BRAINDECODING_MODEL_DIR`（兼容 `BRAINDECODING_MODEL_ROOT`） | 预训练文本/语言模型目录 | `D:/code/dascoli-word-decoding/models` |

### 常用 CLI 命令

```bash
# 1. 本地冒烟测试（支持 pallier2025 / pallier2025_full / libribrain100 / armeni2022）
python -m braindecoding smoke --dataset pallier2025 --stage 1 --num-subjects 1 --epochs 2 --require-cache

# 2. 预热派生缓存
python -m braindecoding cache --dataset pallier2025 --subject all --include-test

# 3. 正式主协议 B 训练（Stage 1 B1_BrainModule -> Stage 2 主方法 B4_V1_NoShift）
python -u scripts/derive_dascoli_split.py --dataset pallier2025_full --download-extra-info --update-source-events
python -u -m braindecoding train --config configs/training/pallier2025_full_dascoli_word_encoder.yaml --exp-tag proto_b_dascoli_b1_word --seed 0 --require-cache --resume auto
python -u -m braindecoding train --config configs/training/pallier2025_full_protocol_b_salience_additive_noshift.yaml --exp-tag proto_b_dascoli_b4_v1_noshift --word-exp-tag proto_b_dascoli_b1_word --seed 0 --require-cache --resume auto

# 4. 主协议 B 统一对比评估（V=250 + V=50 + Full-Vocab + Pre-Roll + SpSW + 配对 Wilcoxon + test-freq）
python -u scripts/evaluate_dascoli_comparison.py --dataset pallier2025_full --event-table data/cache/derived/pallier2025_full/events/events_dascoli_80_10_10.csv --model B1_BrainModule=<B1_ckpt> --model B4_V1_NoShift=<B4_ckpt> --split test --seed 0 --vocab-sizes 250,50 --include-full-vocab --paired-group-by auto --shift-seconds=-10,-20,-30,-40 --preroll-seconds 55.0 --min-gap-seconds 10.0

# 5. Stage 3 序列解码流水线（export -> calibrate -> decode -> evaluate）
python -m braindecoding decode-sentences --dataset pallier2025 --split test --seed 0,1,2

# 6. 缓存单文件打包与解包（Colab / 云盘迁移）
python scripts/cache_archive.py pack --cache-dir /content/local_cache --archive-dir /content/drive/MyDrive/BrainDecoding/archives --modality meg
python scripts/cache_archive.py unpack --archive-dir /content/drive/MyDrive/BrainDecoding/archives --cache-dir /content/local_cache --modality meg --skip-existing

# 7. 运行测试与权重键名兼容门禁
pytest tests -q
pytest tests/core/test_checkpoint_state_dict_compat.py -q
```
