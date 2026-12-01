"""Stage-2 训练期同词零重叠供体拼接增广（Train-Time SpSW / Cross-Subject Splicing）。

严格仅使用训练集（train split）预提取的冻结 Stage-1 嵌入池，在训练循环中按句子/块级概率
将目标词的冻结特征替换为同词异地（>= min_gap_seconds）或跨被试的真实同词冻结特征，
在不改变句子词序、语义与目标标签的前提下主动消除物理重叠协方差 rho(Delta_t)，同时
极大缓解单故事重复句子过拟合。绝不触碰 val/test 数据。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch


def resolve_donor_splicing_config(training_config: Mapping[str, Any] | None) -> dict[str, Any]:
    """从 training 配置块中解析并校验训练期同词零重叠拼接增广参数（默认关闭）。"""
    raw = (
        dict(training_config.get("donor_splicing"))
        if isinstance(training_config, Mapping)
        and isinstance(training_config.get("donor_splicing"), Mapping)
        else {}
    )
    enabled = bool(raw.get("enabled", False))
    group_prob = float(raw.get("group_probability", 0.40))
    token_prob = float(raw.get("token_probability", 1.0))
    min_gap = float(raw.get("min_gap_seconds", 10.0))
    allow_cross_subject = bool(raw.get("allow_cross_subject", True))
    neighbor_radius = int(raw.get("neighbor_radius", 2))
    max_retries = int(raw.get("max_retries", 8))

    if not (0.0 <= group_prob <= 1.0):
        raise ValueError(f"donor_splicing.group_probability 必须位于 [0, 1]：{group_prob}")
    if not (0.0 <= token_prob <= 1.0):
        raise ValueError(f"donor_splicing.token_probability 必须位于 [0, 1]：{token_prob}")
    if min_gap <= 0.0:
        raise ValueError(f"donor_splicing.min_gap_seconds 必须为正数：{min_gap}")
    if neighbor_radius < 0:
        raise ValueError(f"donor_splicing.neighbor_radius 必须为非负整数：{neighbor_radius}")
    if max_retries <= 0:
        raise ValueError(f"donor_splicing.max_retries 必须为正整数：{max_retries}")

    return {
        "enabled": enabled and group_prob > 0.0 and token_prob > 0.0,
        "group_probability": group_prob,
        "token_probability": token_prob,
        "min_gap_seconds": min_gap,
        "allow_cross_subject": allow_cross_subject,
        "neighbor_radius": neighbor_radius,
        "max_retries": max_retries,
    }


class TrainTimeDonorSplicer:
    """基于 CSR 紧凑索引池的训练期零重叠同词供体替换器（严格仅限 train 划分）。"""

    def __init__(
        self,
        *,
        words: Sequence[str],
        recording_ids: Sequence[str],
        subject_indices: Sequence[int] | np.ndarray,
        onset_seconds: Sequence[float] | np.ndarray,
        group_probability: float = 0.40,
        token_probability: float = 1.0,
        min_gap_seconds: float = 10.0,
        allow_cross_subject: bool = True,
        neighbor_radius: int = 2,
        max_retries: int = 8,
    ) -> None:
        n_rows = len(words)
        if (
            len(recording_ids) != n_rows
            or len(subject_indices) != n_rows
            or len(onset_seconds) != n_rows
        ):
            raise ValueError("TrainTimeDonorSplicer 输入元数据长度不一致。")

        self.n_rows = int(n_rows)
        self.group_probability = float(group_probability)
        self.token_probability = float(token_probability)
        self.min_gap_seconds = float(min_gap_seconds)
        self.allow_cross_subject = bool(allow_cross_subject)
        self.neighbor_radius = max(0, int(neighbor_radius))
        self.max_retries = max(1, int(max_retries))

        subj_arr = np.asarray(subject_indices, dtype=np.int32)
        onset_arr = np.asarray(onset_seconds, dtype=np.float64)
        rec_map: dict[str, int] = {}
        rec_arr = np.empty(n_rows, dtype=np.int32)
        for idx, rec in enumerate(recording_ids):
            r_str = str(rec)
            rid = rec_map.get(r_str)
            if rid is None:
                rid = len(rec_map)
                rec_map[r_str] = rid
            rec_arr[idx] = rid

        self.row_subj = subj_arr
        self.row_rec = rec_arr
        self.row_onset = onset_arr

        # 按 word（允许跨被试）或 (subject, word)（仅同被试）构建紧凑 CSR 供体池
        key_map: dict[Any, int] = {}
        row_key = np.empty(n_rows, dtype=np.int32)
        if self.allow_cross_subject:
            for idx, w in enumerate(words):
                w_str = str(w)
                kid = key_map.get(w_str)
                if kid is None:
                    kid = len(key_map)
                    key_map[w_str] = kid
                row_key[idx] = kid
        else:
            for idx, w in enumerate(words):
                k = (int(subj_arr[idx]), str(w))
                kid = key_map.get(k)
                if kid is None:
                    kid = len(key_map)
                    key_map[k] = kid
                row_key[idx] = kid

        self.row_key = row_key
        n_keys = len(key_map)
        order = np.argsort(row_key, kind="stable").astype(np.int64, copy=False)
        counts = np.bincount(row_key, minlength=n_keys).astype(np.int64, copy=False)
        offsets = np.zeros(n_keys, dtype=np.int64)
        if n_keys > 1:
            np.cumsum(counts[:-1], out=offsets[1:])

        self.pool_indices = order
        self.pool_offsets = offsets
        self.pool_counts = counts

    @classmethod
    def from_train_meta(
        cls,
        train_meta: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> "TrainTimeDonorSplicer":
        """从预提取阶段构建的 ``train_meta`` 直接初始化供体池。"""
        words = train_meta.get("words")
        recording_ids = train_meta.get("recording_ids")
        subject_indices = train_meta.get("subject_indices")
        onset_seconds = train_meta.get("onset_seconds")
        if words is None or recording_ids is None or subject_indices is None:
            raise ValueError(
                "启用 training.donor_splicing 需要 train_meta 包含 words、recording_ids 与 subject_indices。"
            )
        if isinstance(subject_indices, torch.Tensor):
            subj_np = subject_indices.detach().cpu().numpy()
        else:
            subj_np = np.asarray(subject_indices, dtype=np.int32)
        if onset_seconds is None:
            onset_np = np.arange(len(words), dtype=np.float64) * 0.35
        elif isinstance(onset_seconds, torch.Tensor):
            onset_np = onset_seconds.detach().cpu().numpy()
        else:
            onset_np = np.asarray(onset_seconds, dtype=np.float64)
        return cls(
            words=words,
            recording_ids=recording_ids,
            subject_indices=subj_np,
            onset_seconds=onset_np,
            group_probability=float(config.get("group_probability", 0.40)),
            token_probability=float(config.get("token_probability", 1.0)),
            min_gap_seconds=float(config.get("min_gap_seconds", 10.0)),
            allow_cross_subject=bool(config.get("allow_cross_subject", True)),
            neighbor_radius=int(config.get("neighbor_radius", 2)),
            max_retries=int(config.get("max_retries", 8)),
        )

    def _is_non_overlapping(self, idx_a: int, idx_b: int) -> bool:
        if self.row_subj[idx_a] != self.row_subj[idx_b]:
            return True
        if self.row_rec[idx_a] != self.row_rec[idx_b]:
            return True
        return abs(float(self.row_onset[idx_a]) - float(self.row_onset[idx_b])) >= self.min_gap_seconds

    def splice_batch_indices(
        self,
        batch_indices: Sequence[int] | np.ndarray,
        sentence_indices: Sequence[int] | np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, int, int]:
        """对当前批次按组随机执行同词零重叠供体替换，返回 (替换后全局索引, 替换词数, 选中组词数)。"""
        orig = np.asarray(batch_indices, dtype=np.int64)
        sent = np.asarray(sentence_indices, dtype=np.int64)
        out = orig.copy()
        n = int(len(orig))
        if n == 0:
            return out, 0, 0

        replaced_tokens = 0
        selected_group_tokens = 0
        pool_indices = self.pool_indices
        pool_offsets = self.pool_offsets
        pool_counts = self.pool_counts
        row_key = self.row_key
        g_prob = self.group_probability
        t_prob = self.token_probability
        radius = self.neighbor_radius
        max_retries = self.max_retries

        start = 0
        while start < n:
            sid = sent[start]
            stop = start + 1
            while stop < n and sent[stop] == sid:
                stop += 1
            if rng.random() < g_prob:
                selected_group_tokens += stop - start
                for pos in range(start, stop):
                    if t_prob < 1.0 and rng.random() >= t_prob:
                        continue
                    orig_row = int(orig[pos])
                    kid = int(row_key[orig_row])
                    cnt = int(pool_counts[kid])
                    if cnt <= 1:
                        continue
                    off = int(pool_offsets[kid])
                    recent_start = max(start, pos - radius)
                    picked = -1
                    for _ in range(max_retries):
                        cand = int(pool_indices[off + int(rng.integers(0, cnt))])
                        if cand == orig_row:
                            continue
                        if not self._is_non_overlapping(cand, orig_row):
                            continue
                        ok_neighbors = True
                        for prev_pos in range(recent_start, pos):
                            if not self._is_non_overlapping(cand, int(out[prev_pos])):
                                ok_neighbors = False
                                break
                        if ok_neighbors:
                            picked = cand
                            break
                    if picked >= 0:
                        out[pos] = picked
                        replaced_tokens += 1
            start = stop
        return out, replaced_tokens, selected_group_tokens
