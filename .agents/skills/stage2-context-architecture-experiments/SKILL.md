---
name: stage2-context-architecture-experiments
description: >-
  Guides Stage-2 cross-word context architecture design, progressive ablation gating,
  Clean-vs-SpSW trade-off diagnosis, and Colab T4/12GB-RAM pre-extraction troubleshooting
  in the BrainDecoding MEG project (especially Pallier2025 / LittlePrinceListen 58-subject
  dual-protocol experiments). Use whenever designing, modifying, debugging, or evaluating
  Stage-2 context encoders, debiasing/loss/augmentation upgrades, or Colab Stage-2 runs.
---

# BrainDecoding Stage-2 跨词架构实验与运行规范

本 Skill 沉淀自 `pallier2025_full`（58 被试）双协议（Protocol B `3.0s + 80/10/10`；Protocol A `1.0s + 章节划分`）冻结 Stage-1 下的全阶梯实测与 T4 运行排查，用于避免重复踩坑并规范后续 Stage-2 迭代。

---

## 一、实验设计与门禁铁律

1. **先验证底座再叠加（严禁在负向底座上串联新组件）**
   - 任何架构级改动（改变汇聚核、感受野或参数量）必须**先与当前最强基线做单变量消融并通过门禁**，才能作为下一阶（校准/损失/增广）的底座。
   - 若一次性设计多阶实验，正交的训练/预处理改进（录音校准、损失函数、数据增广）必须优先挂载在**已验证最强的底座**（当前为 `V1: SalienceGatedAdditiveEncoder`）上，切勿叠加在未经验证的新架构上。
2. **固定 58 被试全量筛选（已有冻结 Stage-1 缓存时不退回 10 被试）**
   - Stage-2 单步真实净增益通常为 `+0.3 ~ +1.5pp`；58 被试配对 SEM 仅 `±0.16 ~ ±0.26pp`，退回 10 被试会使 SEM 放大 ~2.4× 且加剧单故事句型过拟合、缩小跨被试供体池。
   - 省时应采用“保持 58 被试、先跑单协议跳阶探路再补齐消融”，而非缩减被试数。
3. **双协议 + 四指标联合门禁**
   - 每阶必须同时审视 `V250` 与 `V50` 的 **`Clean`、`Sh10`（Pre-Roll 错位泄漏）、`Net10`、`SpSW10`（>=10s 零重叠同词拼接）**，并以 **58 被试配对 Wilcoxon 检验**作为晋级判据。
   - 显式拆解 **`Clean - SpSW` 差值**：识别增益究竟来自“相邻物理重叠窗口的 Wiener 联合去噪（Clean 独享）”还是“零重叠纯语义上下文组合（SpSW 体现）”。
   - 捷径红线：`V250_Sh10` 不得超过 `V1_NoShift` 基线 `+0.3pp`（Protocol B `<= 5.87%`、Protocol A `<= 5.70%`）。

---

## 二、已验证的 Stage-2 架构先验（58 被试双协议实证）

### 已证实有效的组件（优先复用与组合）
- **底座 `V1`（`SalienceGatedAdditiveEncoder`，1 层纯词内一元门控 + `±24` 句内相对位置 Softmax）**：在 10–14 词平均句长下权重归一化饱满，不丢近中程重叠与搭配。
- **`R0` 纯零空间去偏（`eta_train=0.0, lambda_null=60.0`）**：消除 `eta_train=0.50` 与 `eta_eval=0.0` 的训练/推理分布失配；在 `V250_Cln` 追平 `V1_NoShift` 的同时显著提升 `V50_Net`、`SpSW` 与 Test-Freq 审计并压低 `Sh10`。
- **`R2` 在线因果录音去漂移（`apply_causal_session_calibration`, `CausalPast[-∞, -2], M_0=50`）**：在跨章节未见测试录音（Protocol A）上显著提升 `V50.Net`（`+0.89pp, p=3.4e-7`）与 `V250.Net`（`+0.31pp, p=0.016`）并降低 `Sh10`，Protocol B 同步正向。
- **`R4a` 混合全词表损失（`HybridSigLipFullVocabCELoss`, `0.5 SigLIP + 0.5 LA-FV-CE`, `alpha_prior=1.0`）**：双协议稳定提升 `Clean` 与 `SpSW`。
- **`R4b` 训练期同词零重叠供体拼接（`TrainTimeDonorSplicer`）**：强力提升零重叠语义 `SpSW`（`+0.67 ~ +1.86pp, p<1e-4`）并压低 `Sh10`；但 `group_probability=0.40` 会略损真实重叠句 `Clean`（约 `-0.5pp`），兼顾双指标时应调轻至 `p=0.10 ~ 0.20`。

### 已证实失效或过拟合的方向（无新机制时勿重复尝试）
- **勿用大半径 99 项固定分母零汇核（`V2`, `max_relative_distance=24`）跑全句**：短句外 35+ 空位占满固定分母，稀释真实邻居权重与梯度，双协议掉 `-0.7 ~ -1.0pp`。
- **勿在 `3.0s` 窗上将精确位置核截断到 `±3` 词**：`3.0s` 窗覆盖约 8–9 个相邻词，砍掉 `±4..±8` 精确位置权重会直接损伤 Wiener 去重叠能力。
- **勿在单故事重复语料上加高参数双向复数 LRU（如 256d 双向 ~157 万参数）**：在 1,407 条重复训练句上严重过拟合（对比：仅移除后向 LRU 的 `StreamR2` 在 `Clean` 与 `SpSW` 上均显著反超完整双向 `R4b` `+0.62 ~ +1.37pp`）。
- **勿在单故事上使用 64 词跨句连续录音块（`recording_chunk`）**：实测加剧过拟合（`-0.64pp`），且严禁用于句级哈希划分协议（防跨划分泄漏）。

---

## 三、Colab T4 / 低内存（12.7 GB RAM）预提取与运行检查清单

在修改预提取、训练循环或 Colab Notebook 时，必须核验以下 5 条防慢/防爆内存约束：

1. **新运行时先解包缓存**：Colab `/content/local_cache` 随运行时重置清空；运行任何 Stage F 单元前先确认已执行 `pal-e2-gpu-unpack-split`（验证 `events.csv` 含 58 被试）。
2. **T4 自动降级原生 FP16**：切勿绕过 `resolve_amp_dtype()`，确保在 `sm < 80`（T4）上自动由 `bf16-mixed` 降级为 `torch.float16 + GradScaler`（日志可见 `[AMP Auto-Fallback]`），避免 BF16 软件模拟导致 5–10× 降速。
3. **保持按录音 GPU 向量化单遍切窗与 Eval 单被试直乘**：
   - 预提取不得退回 `DataLoader(num_workers=0)` 逐词切磁盘 `mmap`；
   - `SpatialChannelMerger` / `SubjectLinear` 在 `eval` 模式下保留单被试 `torch.matmul` 快路径（不改 `state_dict`、不在 `train` 期触发 CUDA 同步）。
4. **守住 12.7 GB 主机内存红线（防 `Killed / exit 137`）**：
   - 多错位预提取总量 `>= 1 GiB` 时必须走临时盘 `np.memmap` 写出，缓存加载必须经 `_load_preextracted_pt`（`mmap=True`），严禁对多错位供体张量做 CPU 端 `.float()` 膨胀；
   - `targets` 必须通过词表去重张量 `[V, D]` + `index_select` 在目标设备展开（避免 70 万行 CPU 临时占 `2.87 GB`）；
   - Colab 2 vCPU 实例统一使用 `--num-workers 2`。
5. **持久共享预提取缓存**：Colab Stage-2 训练格始终设置 `BRAINDECODING_PREEXTRACTED_DIR=/content/drive/MyDrive/BrainDecoding_v2/preextracted_cache`，并维持 `R1 ↔ R2+` 原始 `Clean 0s` 缓存零 CNN 重算复用。
