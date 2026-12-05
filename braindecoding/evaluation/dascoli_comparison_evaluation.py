"""双协议极简核心对比评估模块（对齐 d'Ascoli et al., Nat. Commun. 2025）。

针对 ``LittlePrinceListen``（``pallier2025_full``）在两套并行协议（章节防泄漏 1.0s 与
d'Ascoli 句级哈希 80/10/10 3.0s）下的检查点，统一输出极简核心对比表：
- 严格基于 **train 划分词频** 冻结构造 ``V=250``（对齐论文主表）与 ``V=50`` 候选词表；
- 统一在 ``eta_eval=0.0`` 单次前向口径下计算：
  1. ``Clean`` 平衡 Top-10 / Top-1 准确率；
  2. ``Pre-Roll Shifted``（默认 ``[-10, -20, -30, -40] s``，严格历史前滚）均值及 ``Net = Clean - Shifted`` 净增益；
  3. ``SpSW``（同词零重叠异地拼接，``min_gap_seconds=10.0``，邻域半径 2）平衡 Top-10 / Top-1。
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
import torch

from braindecoding.config import project_path
from braindecoding.data.word_window_dataset import (
    RUNTIME_CONTEXT_COLUMN,
    WordWindowDataset,
)
from braindecoding.evaluation.duration_shortcut_diagnostics import (
    DEFAULT_MIN_NON_OVERLAP_GAP_SECONDS,
    SPLICED_CONTEXT_COLUMN,
    _extract_horizon_views,
    _parse_model_specs,
    _summarize_retrieval_slice,
    build_spliced_real_onset_dataset,
    score_embeddings_against_bank,
)
from braindecoding.evaluation.vocabulary_coverage import build_frequency_vocabulary
from braindecoding.models import build_brain_embedding_model
from braindecoding.training import meg_word_task
from braindecoding.training.training_runtime import (
    choose_device,
    load_checkpoint,
    set_seed,
)
from braindecoding.training.word_encoder_training import (
    encode_loader,
    make_loader,
    resolve_amp_dtype,
)
from braindecoding.training.workflow_runner import (
    build_workflow_config,
    limit_rows,
    verify_cache_ready,
)


DEFAULT_COMPARISON_VOCAB_SIZES: tuple[int, ...] = (250, 50)
DEFAULT_PREROLL_SHIFT_SECONDS: tuple[float, ...] = (-10.0, -20.0, -30.0, -40.0)
DEFAULT_PREROLL_SECONDS: float = 55.0
VALID_PAIRED_GROUP_BY: tuple[str, ...] = ("auto", "subject", "session", "recording")
_SESSION_TOKEN_RE = re.compile(r"(?:^|\|)(ses-[^|]+)(?=\||$)", re.IGNORECASE)
_SUBJECT_TOKEN_RE = re.compile(r"(?:^|\|)(sub-[^|]+)(?=\||$)", re.IGNORECASE)


def _parse_int_csv(raw: str | Sequence[int]) -> tuple[int, ...]:
    if isinstance(raw, (list, tuple)):
        values = tuple(int(v) for v in raw)
    else:
        values = tuple(int(tok.strip()) for tok in str(raw).split(",") if tok.strip())
    if not values or any(v <= 0 for v in values):
        raise ValueError(f"词表规模必须为正整数列表，收到：{raw!r}")
    return values


def _parse_float_csv(raw: str | Sequence[float]) -> tuple[float, ...]:
    if isinstance(raw, (list, tuple)):
        values = tuple(float(v) for v in raw)
    else:
        values = tuple(float(tok.strip()) for tok in str(raw).split(",") if tok.strip())
    if not values:
        raise ValueError(f"时间错位列表不能为空：{raw!r}")
    if any(v >= 0.0 for v in values):
        raise ValueError(f"Pre-Roll 负对照错位必须全部严格小于 0 秒：{values}")
    return values


def _extract_ckpt_preprocess_sig(
    ckpt_obj: Mapping[str, Any],
    base_dataset_cfg: Mapping[str, Any],
) -> tuple[float, float, float, float, str, float, int, float]:
    """提取检查点绑定的 8 元组预处理签名，用于跨检查点安全缓存与严格一致性校核。"""
    ds_sub = (
        ckpt_obj.get("config", {}).get("dataset", {})
        if isinstance(ckpt_obj.get("config"), dict)
        else {}
    )
    w_sec = ckpt_obj.get(
        "window_seconds",
        ds_sub.get("window_seconds", base_dataset_cfg.get("window_seconds", 1.0)),
    )
    w_off = ckpt_obj.get(
        "window_start_offset_seconds",
        ds_sub.get(
            "window_start_offset_seconds",
            base_dataset_cfg.get("window_start_offset_seconds", 0.0),
        ),
    )
    b_sec = ckpt_obj.get(
        "baseline_seconds",
        ds_sub.get("baseline_seconds", base_dataset_cfg.get("baseline_seconds", 0.5)),
    )
    hp_sec = ckpt_obj.get(
        "causal_highpass_seconds",
        ds_sub.get(
            "causal_highpass_seconds",
            base_dataset_cfg.get("causal_highpass_seconds", 0.0),
        ),
    )
    hp_mode = str(
        ckpt_obj.get(
            "causal_highpass_mode",
            ds_sub.get(
                "causal_highpass_mode",
                base_dataset_cfg.get("causal_highpass_mode", "moving_average"),
            ),
        )
        or "moving_average"
    ).strip().lower()
    hp_hz = ckpt_obj.get(
        "causal_highpass_hz",
        ds_sub.get("causal_highpass_hz", base_dataset_cfg.get("causal_highpass_hz", 0.5)),
    )
    hp_order = ckpt_obj.get(
        "causal_highpass_order",
        ds_sub.get(
            "causal_highpass_order",
            base_dataset_cfg.get("causal_highpass_order", 2),
        ),
    )
    clamp_val = ckpt_obj.get(
        "clamp",
        ds_sub.get("clamp", base_dataset_cfg.get("clamp", 5.0)),
    )
    return (
        round(float(w_sec), 6),
        round(float(w_off), 6),
        round(float(b_sec), 6),
        round(float(hp_sec), 6),
        hp_mode,
        round(float(hp_hz), 6),
        int(hp_order),
        round(float(clamp_val), 6),
    )


def _extract_ckpt_context_grouping(
    ckpt_obj: Mapping[str, Any],
    base_dataset_cfg: Mapping[str, Any],
) -> tuple[str, int]:
    """提取检查点绑定的上下文分组模式与块大小（用于区分 sentence 与 R3b recording_chunk）。"""
    ds_sub = (
        ckpt_obj.get("config", {}).get("dataset", {})
        if isinstance(ckpt_obj.get("config"), dict)
        else {}
    )
    mode = str(
        ds_sub.get(
            "context_grouping_mode",
            base_dataset_cfg.get("context_grouping_mode", "sentence"),
        )
        or "sentence"
    ).strip().lower()
    chunk_words = int(
        ds_sub.get(
            "recording_chunk_words",
            ds_sub.get(
                "max_context_words",
                base_dataset_cfg.get("recording_chunk_words", 128),
            ),
        )
    )
    return (mode, chunk_words)


def _apply_preprocess_sig(
    cfg: Mapping[str, Any],
    sig: tuple[float, float, float, float, str, float, int, float],
    context_grouping: tuple[str, int] | None = None,
) -> dict[str, Any]:
    out = dict(cfg)
    ds_cfg = dict(cfg["dataset"])
    ds_cfg["window_seconds"] = sig[0]
    ds_cfg["window_start_offset_seconds"] = sig[1]
    ds_cfg["baseline_seconds"] = sig[2]
    ds_cfg["causal_highpass_seconds"] = sig[3]
    ds_cfg["causal_highpass_mode"] = sig[4]
    ds_cfg["causal_highpass_hz"] = sig[5]
    ds_cfg["causal_highpass_order"] = sig[6]
    ds_cfg["clamp"] = sig[7]
    if context_grouping is not None:
        ds_cfg["context_grouping_mode"] = str(context_grouping[0])
        ds_cfg["recording_chunk_words"] = int(context_grouping[1])
    out["dataset"] = ds_cfg
    return out


def _resolve_subject_labels(
    encoded: Mapping[str, Any],
    subject_map: Mapping[str, int] | None,
) -> list[str] | None:
    raw_idx = encoded.get("subject_indices")
    if raw_idx is None:
        return None
    inv = (
        {int(idx): str(subj) for subj, idx in subject_map.items()}
        if subject_map
        else {}
    )
    arr = (
        raw_idx.detach().cpu().numpy()
        if isinstance(raw_idx, torch.Tensor)
        else np.asarray(raw_idx)
    )
    return [inv.get(int(v), f"subj-{int(v)}") for v in arr.tolist()]


def _extract_session_group_id(recording_id: str) -> str:
    """从规范 recording_id 中提取跨日独立采集 session 标识（含 sub 前缀防跨被试碰撞；无 ses 时回退原录音编号）。"""
    text = str(recording_id or "").strip()
    ses_match = _SESSION_TOKEN_RE.search(text)
    if not ses_match:
        return text
    ses_tok = ses_match.group(1)
    sub_match = _SUBJECT_TOKEN_RE.search(text)
    if sub_match:
        return f"{sub_match.group(1)}|{ses_tok}"
    return ses_tok


def _resolve_paired_group_mode(
    requested_mode: str,
    *,
    subject_count: int,
    eval_recording_ids: Sequence[str] | None,
) -> str:
    """解析配对 Wilcoxon 检验的分组粒度（auto：多被试走 subject，单被试优先走 session，其次 recording）。"""
    mode = str(requested_mode or "auto").strip().lower()
    if mode not in VALID_PAIRED_GROUP_BY:
        raise ValueError(
            f"不支持的 paired_group_by={requested_mode!r}，可选：{VALID_PAIRED_GROUP_BY}"
        )
    if mode != "auto":
        return mode
    if int(subject_count) >= 2:
        return "subject"
    if eval_recording_ids:
        ses_labels = {
            _extract_session_group_id(str(rec))
            for rec in eval_recording_ids
            if _SESSION_TOKEN_RE.search(str(rec or ""))
        }
        if len(ses_labels) >= 2:
            return "session"
        rec_labels = {str(rec).strip() for rec in eval_recording_ids if str(rec or "").strip()}
        if len(rec_labels) >= 2:
            return "recording"
    return "subject"


def _resolve_paired_group_labels(
    encoded: Mapping[str, Any],
    subject_map: Mapping[str, int] | None,
    *,
    group_by: str,
) -> list[str] | None:
    """按解析后的配对粒度（subject / session / recording）提取逐样本分组标签。"""
    if group_by == "subject":
        return _resolve_subject_labels(encoded, subject_map)
    raw_recs = encoded.get("recording_ids")
    if raw_recs is None:
        return _resolve_subject_labels(encoded, subject_map)
    recs = [str(r) for r in raw_recs]
    if group_by == "recording":
        return recs
    if group_by == "session":
        return [_extract_session_group_id(r) for r in recs]
    raise ValueError(f"不支持的配对分组粒度：{group_by!r}")


def _summarize_per_subject_retrieval(
    ranks: np.ndarray,
    words: Sequence[str],
    covered: np.ndarray,
    subject_ids: Sequence[str],
) -> dict[str, Any]:
    """按受试者分别计算平衡词宏平均 Top-10/Top-1，再汇总跨被试均值、标准差与 SEM。"""
    subj_arr = np.asarray([str(s) for s in subject_ids], dtype=object)
    unique_subjs = sorted(set(subj_arr.tolist()))
    by_subject: dict[str, dict[str, Any]] = {}
    top10_vals: list[float] = []
    top1_vals: list[float] = []
    for subj in unique_subjs:
        sel = subj_arr == subj
        sub_words = [str(w) for w, keep in zip(words, sel) if keep]
        sub_summary = _summarize_retrieval_slice(ranks[sel], sub_words, covered[sel])
        by_subject[subj] = {
            "query_count": int(sub_summary["query_count"]),
            "macro_top10": float(sub_summary["macro_top10"]),
            "macro_top1": float(sub_summary["macro_top1"]),
            "micro_top10": float(sub_summary["micro_top10"]),
            "median_rank": float(sub_summary["median_rank"]),
        }
        if np.isfinite(sub_summary["macro_top10"]):
            top10_vals.append(float(sub_summary["macro_top10"]))
        if np.isfinite(sub_summary["macro_top1"]):
            top1_vals.append(float(sub_summary["macro_top1"]))

    def _stats_summary(vals: list[float]) -> tuple[float, float, float, float, float]:
        if not vals:
            return float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
        sem_v = float(std_v / np.sqrt(len(arr))) if len(arr) >= 2 else 0.0
        return mean_v, std_v, sem_v, float(np.min(arr)), float(np.max(arr))

    m10, sd10, sem10, min10, max10 = _stats_summary(top10_vals)
    m1, sd1, sem1, _, _ = _stats_summary(top1_vals)
    return {
        "subject_count": int(len(top10_vals)),
        "macro_top10_mean": m10,
        "macro_top10_std": sd10,
        "macro_top10_sem": sem10,
        "macro_top10_min": min10,
        "macro_top10_max": max10,
        "macro_top1_mean": m1,
        "macro_top1_std": sd1,
        "macro_top1_sem": sem1,
        "by_subject": by_subject,
    }


def _compute_paired_wilcoxon(
    model_by_subject: Mapping[str, float],
    base_by_subject: Mapping[str, float],
) -> dict[str, Any]:
    """跨共有受试者执行配对 Wilcoxon 符号秩检验（双侧 + 单侧 model > base）。"""
    shared = sorted(
        s
        for s in (set(model_by_subject) & set(base_by_subject))
        if np.isfinite(model_by_subject[s]) and np.isfinite(base_by_subject[s])
    )
    if not shared:
        return {
            "total_subjects": 0,
            "mean_diff": float("nan"),
            "median_diff": float("nan"),
            "sem_diff": float("nan"),
            "positive_subjects": 0,
            "negative_subjects": 0,
            "zero_subjects": 0,
            "wilcoxon_statistic": float("nan"),
            "p_value_two_sided": float("nan"),
            "p_value_greater": float("nan"),
        }
    diffs = np.asarray(
        [float(model_by_subject[s]) - float(base_by_subject[s]) for s in shared],
        dtype=np.float64,
    )
    n = int(len(diffs))
    mean_d = float(np.mean(diffs))
    med_d = float(np.median(diffs))
    sem_d = float(np.std(diffs, ddof=1) / np.sqrt(n)) if n >= 2 else 0.0
    pos_n = int(np.sum(diffs > 1e-12))
    neg_n = int(np.sum(diffs < -1e-12))
    zero_n = int(n - pos_n - neg_n)

    if n < 2 or (pos_n == 0 and neg_n == 0):
        stat_val = 0.0
        p_two = 1.0
        p_gt = 1.0
    else:
        res_two = scipy_stats.wilcoxon(
            diffs, zero_method="wilcox", alternative="two-sided"
        )
        res_gt = scipy_stats.wilcoxon(
            diffs, zero_method="wilcox", alternative="greater"
        )
        stat_val = float(res_two.statistic)
        p_two = float(res_two.pvalue)
        p_gt = float(res_gt.pvalue)

    return {
        "total_subjects": n,
        "mean_diff": mean_d,
        "median_diff": med_d,
        "sem_diff": sem_d,
        "positive_subjects": pos_n,
        "negative_subjects": neg_n,
        "zero_subjects": zero_n,
        "wilcoxon_statistic": stat_val,
        "p_value_two_sided": p_two,
        "p_value_greater": p_gt,
    }


def _aggregate_shifted_metrics(
    clean_metrics: Mapping[str, Mapping[str, Any]],
    shifted_by_offset: Mapping[str, Mapping[str, Mapping[str, Any]]],
    vocab_keys: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """聚合多错位负对照均值、标准差、Net 净增益及逐受试者均值 ± SEM。"""
    shifted_agg: dict[str, dict[str, Any]] = {}
    if not shifted_by_offset:
        return shifted_agg
    for vk in vocab_keys:
        sh10 = [float(entry[vk]["macro_top10"]) for entry in shifted_by_offset.values()]
        sh1 = [float(entry[vk]["macro_top1"]) for entry in shifted_by_offset.values()]
        c10 = float(clean_metrics[vk]["macro_top10"])
        c1 = float(clean_metrics[vk]["macro_top1"])
        mean_sh10 = float(np.mean(sh10))
        mean_sh1 = float(np.mean(sh1))
        agg_entry: dict[str, Any] = {
            "shifted_macro_top10_mean": mean_sh10,
            "shifted_macro_top10_std": float(np.std(sh10)),
            "net_macro_top10": c10 - mean_sh10,
            "shifted_macro_top1_mean": mean_sh1,
            "shifted_macro_top1_std": float(np.std(sh1)),
            "net_macro_top1": c1 - mean_sh1,
        }
        clean_ps = clean_metrics[vk].get("per_subject")
        if isinstance(clean_ps, Mapping) and clean_ps.get("by_subject"):
            by_subj_out: dict[str, dict[str, float]] = {}
            sh_means: list[float] = []
            net_vals: list[float] = []
            for subj in sorted(clean_ps["by_subject"]):
                c_s10 = float(clean_ps["by_subject"][subj]["macro_top10"])
                off_vals = [
                    float(entry[vk]["per_subject"]["by_subject"][subj]["macro_top10"])
                    for entry in shifted_by_offset.values()
                    if isinstance(entry[vk].get("per_subject"), Mapping)
                    and subj in entry[vk]["per_subject"].get("by_subject", {})
                ]
                if not off_vals:
                    continue
                sh_s10 = float(np.mean(off_vals))
                net_s10 = c_s10 - sh_s10
                by_subj_out[subj] = {
                    "shifted_macro_top10_mean": sh_s10,
                    "net_macro_top10": net_s10,
                }
                if np.isfinite(sh_s10):
                    sh_means.append(sh_s10)
                if np.isfinite(net_s10):
                    net_vals.append(net_s10)
            sh_arr = np.asarray(sh_means, dtype=np.float64)
            net_arr = np.asarray(net_vals, dtype=np.float64)
            agg_entry["per_subject"] = {
                "subject_count": int(len(net_arr)),
                "shifted_macro_top10_mean": (
                    float(np.mean(sh_arr)) if len(sh_arr) else float("nan")
                ),
                "shifted_macro_top10_sem": (
                    float(np.std(sh_arr, ddof=1) / np.sqrt(len(sh_arr)))
                    if len(sh_arr) >= 2
                    else 0.0
                ),
                "net_macro_top10_mean": (
                    float(np.mean(net_arr)) if len(net_arr) else float("nan")
                ),
                "net_macro_top10_std": (
                    float(np.std(net_arr, ddof=1)) if len(net_arr) >= 2 else 0.0
                ),
                "net_macro_top10_sem": (
                    float(np.std(net_arr, ddof=1) / np.sqrt(len(net_arr)))
                    if len(net_arr) >= 2
                    else 0.0
                ),
                "by_subject": by_subj_out,
            }
        shifted_agg[vk] = agg_entry
    return shifted_agg


def _score_single_vocab_bank(
    predictions: torch.Tensor | np.ndarray,
    words: Sequence[str],
    eval_mask: np.ndarray,
    cand_words: Sequence[str],
    cand_bank: np.ndarray,
    *,
    device: torch.device,
    subject_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    mask = np.asarray(eval_mask, dtype=bool)
    preds_sub = (
        predictions[mask]
        if isinstance(predictions, np.ndarray)
        else predictions[torch.as_tensor(mask, dtype=torch.bool)]
    )
    words_sub = [str(w) for w, keep in zip(words, mask) if keep]
    subjs_sub = (
        [str(s) for s, keep in zip(subject_ids, mask) if keep]
        if subject_ids is not None
        else None
    )
    scored = score_embeddings_against_bank(
        preds_sub,
        words_sub,
        cand_bank,
        cand_words,
        device=device,
        top_k=10,
    )
    summary = _summarize_retrieval_slice(
        scored["ranks"], words_sub, scored["covered"]
    )
    summary["actual_vocab_size"] = int(len(cand_words))
    if subjs_sub is not None:
        summary["per_subject"] = _summarize_per_subject_retrieval(
            scored["ranks"], words_sub, scored["covered"], subjs_sub
        )
    return summary


def _aggregate_full_vocab_shifted_metrics(
    clean_fv: Mapping[str, Any],
    shifted_fv_by_offset: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """聚合全词表多错位负对照均值与 Net 净增益（micro/macro Top-10 与 MedR）。"""
    if not shifted_fv_by_offset:
        return {}
    sh_mic10 = [float(e["micro_top10"]) for e in shifted_fv_by_offset.values()]
    sh_mac10 = [float(e["macro_top10"]) for e in shifted_fv_by_offset.values()]
    sh_medr = [float(e["median_rank"]) for e in shifted_fv_by_offset.values()]
    mean_sh_mic10 = float(np.mean(sh_mic10))
    mean_sh_mac10 = float(np.mean(sh_mac10))
    mean_sh_medr = float(np.mean(sh_medr))
    out: dict[str, Any] = {
        "shifted_micro_top10_mean": mean_sh_mic10,
        "shifted_micro_top10_std": float(np.std(sh_mic10)),
        "net_micro_top10": float(clean_fv["micro_top10"]) - mean_sh_mic10,
        "shifted_macro_top10_mean": mean_sh_mac10,
        "shifted_macro_top10_std": float(np.std(sh_mac10)),
        "net_macro_top10": float(clean_fv["macro_top10"]) - mean_sh_mac10,
        "shifted_median_rank_mean": mean_sh_medr,
    }
    clean_ps = clean_fv.get("per_subject")
    if isinstance(clean_ps, Mapping) and clean_ps.get("by_subject"):
        by_subj_out: dict[str, dict[str, float]] = {}
        net_mic_vals: list[float] = []
        for subj in sorted(clean_ps["by_subject"]):
            c_mic = float(clean_ps["by_subject"][subj]["micro_top10"])
            off_vals = [
                float(e["per_subject"]["by_subject"][subj]["micro_top10"])
                for e in shifted_fv_by_offset.values()
                if isinstance(e.get("per_subject"), Mapping)
                and subj in e["per_subject"].get("by_subject", {})
            ]
            if not off_vals:
                continue
            sh_mic_s = float(np.mean(off_vals))
            net_mic_s = c_mic - sh_mic_s
            by_subj_out[subj] = {
                "shifted_micro_top10_mean": sh_mic_s,
                "net_micro_top10": net_mic_s,
            }
            if np.isfinite(net_mic_s):
                net_mic_vals.append(net_mic_s)
        net_arr = np.asarray(net_mic_vals, dtype=np.float64)
        out["per_subject"] = {
            "subject_count": int(len(net_arr)),
            "net_micro_top10_mean": (
                float(np.mean(net_arr)) if len(net_arr) else float("nan")
            ),
            "net_micro_top10_sem": (
                float(np.std(net_arr, ddof=1) / np.sqrt(len(net_arr)))
                if len(net_arr) >= 2
                else 0.0
            ),
            "by_subject": by_subj_out,
        }
    return out


def _score_vocab_banks(
    predictions: torch.Tensor | np.ndarray,
    words: Sequence[str],
    eval_mask: np.ndarray,
    vocab_banks: Mapping[int, tuple[list[str], np.ndarray]],
    *,
    device: torch.device,
    subject_ids: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    mask = np.asarray(eval_mask, dtype=bool)
    preds_sub = (
        predictions[mask]
        if isinstance(predictions, np.ndarray)
        else predictions[torch.as_tensor(mask, dtype=torch.bool)]
    )
    words_sub = [str(w) for w, keep in zip(words, mask) if keep]
    subjs_sub = (
        [str(s) for s, keep in zip(subject_ids, mask) if keep]
        if subject_ids is not None
        else None
    )
    out: dict[str, dict[str, Any]] = {}
    for v_size, (cand_words, cand_bank) in vocab_banks.items():
        scored = score_embeddings_against_bank(
            preds_sub,
            words_sub,
            cand_bank,
            cand_words,
            device=device,
            top_k=10,
        )
        summary = _summarize_retrieval_slice(
            scored["ranks"], words_sub, scored["covered"]
        )
        summary["requested_vocab_size"] = int(v_size)
        summary["actual_vocab_size"] = int(len(cand_words))
        if subjs_sub is not None:
            summary["per_subject"] = _summarize_per_subject_retrieval(
                scored["ranks"], words_sub, scored["covered"], subjs_sub
            )
        out[f"V{int(v_size)}"] = summary
    return out


def _build_shifted_dataset_with_preroll(
    sig_cfg: Mapping[str, Any],
    eval_table: pd.DataFrame,
    *,
    all_events_table: pd.DataFrame,
    train_table: pd.DataFrame,
    shift_seconds: float,
    preroll_seconds: float,
) -> tuple[WordWindowDataset, str]:
    """构建严格 Pre-Roll 错位测试集；优先使用跨划分严格前缀截断，不足时回退至同被试 train 尾段。"""
    try:
        ds = meg_word_task.build_dataset(
            sig_cfg,
            eval_table,
            temporal_shift_seconds=float(shift_seconds),
            shift_mode="preroll",
            preroll_seconds=float(preroll_seconds),
            preroll_source_table=all_events_table,
        )
        return ds, "strict_pre_nontrain_prefix"
    except ValueError as exc:
        if "不足以构建所需 Pre-Roll 校准缓冲" not in str(exc):
            raise
        ds = meg_word_task.build_dataset(
            sig_cfg,
            eval_table,
            temporal_shift_seconds=float(shift_seconds),
            shift_mode="preroll",
            preroll_seconds=float(preroll_seconds),
            preroll_source_table=train_table,
        )
        return ds, "train_recordings_tail_fallback"


def _resolve_ckpt_text_embedding_override(
    ckpt_obj: Mapping[str, Any],
    cfg: Mapping[str, Any],
    explicit_text_embeddings: str | Path | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """从检查点继承匹配的文本嵌入缓存路径与编码配置，避免跨嵌入空间静默错评。"""
    ckpt_cfg = ckpt_obj.get("config") if isinstance(ckpt_obj.get("config"), Mapping) else {}
    ckpt_text_cfg = ckpt_obj.get("text_embedding_config")
    if not isinstance(ckpt_text_cfg, Mapping):
        ckpt_text_cfg = (
            ckpt_cfg.get("text_embedding")
            if isinstance(ckpt_cfg.get("text_embedding"), Mapping)
            else None
        )
    resolved_text_cfg = dict(ckpt_text_cfg) if isinstance(ckpt_text_cfg, Mapping) else None

    if explicit_text_embeddings is not None:
        return str(project_path(explicit_text_embeddings)), resolved_text_cfg

    ckpt_cache = ckpt_cfg.get("cache") if isinstance(ckpt_cfg.get("cache"), Mapping) else {}
    raw_path = ckpt_cache.get("text_embeddings")
    if not raw_path:
        return None, resolved_text_cfg

    raw_str = str(raw_path).strip()
    cand = project_path(raw_str)
    if cand.is_file():
        return str(cand), resolved_text_cfg

    # 兼容跨机器（如 Colab / Linux 路径迁移到 Windows）的 text/<subdir>/embeddings.npz 相对回落
    norm_parts = Path(raw_str.replace("\\", "/")).parts
    if "text" in norm_parts:
        text_idx = len(norm_parts) - 1 - norm_parts[::-1].index("text")
        tail = norm_parts[text_idx + 1 :]
        if tail:
            default_emb = Path(str((cfg.get("cache") or {}).get("text_embeddings", "")))
            if default_emb.parent.parent.name == "text":
                local_cand = default_emb.parent.parent.joinpath(*tail)
                if local_cand.is_file():
                    return str(local_cand), resolved_text_cfg
    return None, resolved_text_cfg


def run_dascoli_comparison_evaluation(
    *,
    dataset: str = "pallier2025_full",
    model_specs: Sequence[tuple[str, Path]],
    event_table: str | Path | None = None,
    text_embeddings: str | Path | None = None,
    protocol_name: str = "comparison",
    split: str = "test",
    seed: int = 0,
    vocab_sizes: Sequence[int] = DEFAULT_COMPARISON_VOCAB_SIZES,
    shift_seconds: Sequence[float] = DEFAULT_PREROLL_SHIFT_SECONDS,
    preroll_seconds: float = DEFAULT_PREROLL_SECONDS,
    min_gap_seconds: float = DEFAULT_MIN_NON_OVERLAP_GAP_SECONDS,
    eval_batch_size: int = 512,
    num_workers: int = 0,
    precision: str = "bf16-mixed",
    skip_shifted: bool = False,
    skip_spliced: bool = False,
    include_test_freq_vocab_audit: bool = True,
    include_full_vocab: bool = False,
    paired_group_by: str = "auto",
    max_eval_rows: int | None = None,
    require_cache: bool = True,
    show_progress: bool = False,
) -> dict[str, Any]:
    """在同一数据划分下对比一组检查点的 V=250/V=50 Clean/Shifted/Net 与 SpSW 核心指标。"""
    set_seed(seed)
    resolved_vocab_sizes = _parse_int_csv(vocab_sizes)
    resolved_shifts = () if skip_shifted else _parse_float_csv(shift_seconds)
    effective_preroll = max(
        float(preroll_seconds),
        max((abs(s) for s in resolved_shifts), default=0.0) + 10.0,
    )

    cfg, subset_spec = build_workflow_config(
        dataset,
        stage="word",
        seed=seed,
        subject="all",
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        precision=precision,
    )
    first_ckpt = load_checkpoint(model_specs[0][1], map_location="cpu")
    first_sig = _extract_ckpt_preprocess_sig(first_ckpt, cfg["dataset"])
    cfg = _apply_preprocess_sig(cfg, first_sig)
    emb_path_override, text_cfg_override = _resolve_ckpt_text_embedding_override(
        first_ckpt,
        cfg,
        explicit_text_embeddings=text_embeddings,
    )
    if emb_path_override is not None:
        cfg["cache"]["text_embeddings"] = emb_path_override
    if text_cfg_override is not None:
        cfg["text_embedding"] = text_cfg_override
    if event_table is not None:
        cfg["cache"]["event_table"] = str(project_path(event_table))
    if require_cache:
        verify_cache_ready(cfg, splits=("train", split))

    event_table_path = Path(cfg["cache"]["event_table"])
    selected_subjects = cfg["dataset"]["subjects"]
    all_events_table = meg_word_task.load_event_table(
        event_table_path,
        subjects=selected_subjects,
        trainable_only=False,
    )
    train_table = meg_word_task.load_event_table(
        event_table_path,
        split="train",
        subjects=selected_subjects,
        trainable_only=True,
    )
    eval_table = meg_word_task.load_event_table(
        event_table_path,
        split=split,
        subjects=selected_subjects,
        trainable_only=True,
    )
    if max_eval_rows is not None:
        eval_table = limit_rows(eval_table, int(max_eval_rows))
    if len(eval_table) == 0:
        raise ValueError(f"事件表 {event_table_path} 在划分 {split!r} 上无可评估事件。")

    eval_rec_col = (
        "recording_id"
        if "recording_id" in eval_table.columns
        else ("记录编号" if "记录编号" in eval_table.columns else None)
    )
    eval_recording_ids = (
        eval_table[eval_rec_col].astype(str).tolist() if eval_rec_col is not None else None
    )
    resolved_paired_group_by = _resolve_paired_group_mode(
        paired_group_by,
        subject_count=len(selected_subjects),
        eval_recording_ids=eval_recording_ids,
    )

    first_emb_sha = str(first_ckpt.get("embedding_sha256") or "").strip()
    base_eval_ds = meg_word_task.build_dataset(cfg, eval_table)
    ds_emb_sha = str(getattr(base_eval_ds, "embedding_sha256", "") or "").strip()
    if first_emb_sha and ds_emb_sha and first_emb_sha != ds_emb_sha:
        raise ValueError(
            f"评估加载的文本嵌入哈希 ({ds_emb_sha[:12]}) 与首个检查点训练时哈希 "
            f"({first_emb_sha[:12]}) 不一致，请显式传入匹配的 --text-embeddings。"
        )
    train_word_col = (
        "normalized_word" if "normalized_word" in train_table.columns else "标准词"
    )
    train_words = train_table[train_word_col].astype(str).tolist()
    unique_train_count = len(set(train_words))

    vocab_banks: dict[int, tuple[list[str], np.ndarray]] = {}
    vocab_metadata: dict[str, dict[str, Any]] = {}
    for v_size in resolved_vocab_sizes:
        effective_size = min(int(v_size), int(unique_train_count))
        cand_words = list(
            build_frequency_vocabulary(train_words, size=effective_size)
        )
        cand_bank = np.stack(
            [
                np.asarray(base_eval_ds.embedding_map[w], dtype=np.float32)
                for w in cand_words
            ]
        )
        vocab_banks[int(v_size)] = (cand_words, cand_bank)
        vocab_metadata[f"V{int(v_size)}"] = {
            "requested_size": int(v_size),
            "actual_size": int(len(cand_words)),
            "source": "train_split_frequency_desc_word_asc",
            "chance_top10": round(min(10.0, float(len(cand_words))) / max(1, len(cand_words)), 6),
            "chance_top1": round(1.0 / max(1, len(cand_words)), 6),
        }

    # 可选全训练词表（严格仅来自 train 划分，零测试集 OOV 泄漏），用于防止闭集 V50/V250 饱和掩盖长尾收益
    full_vocab_tuple: tuple[list[str], np.ndarray] | None = None
    full_vocab_meta: dict[str, Any] | None = None
    if include_full_vocab and unique_train_count > 0:
        fv_words = list(
            build_frequency_vocabulary(train_words, size=int(unique_train_count))
        )
        fv_bank = np.stack(
            [
                np.asarray(base_eval_ds.embedding_map[w], dtype=np.float32)
                for w in fv_words
            ]
        )
        full_vocab_tuple = (fv_words, fv_bank)
        full_vocab_meta = {
            "vocab_size": int(len(fv_words)),
            "source": "train_split_full_vocabulary_no_test_leakage",
            "chance_top10": round(
                min(10.0, float(len(fv_words))) / max(1, len(fv_words)), 6
            ),
            "chance_top1": round(1.0 / max(1, len(fv_words)), 6),
        }

    # 严格隔离的辅助审计词表（仅用于对齐 d'Ascoli callbacks.py test-freq 词表口径差，严禁混入主表）
    audit_test_freq_banks: dict[int, tuple[list[str], np.ndarray]] = {}
    audit_test_freq_meta: dict[str, Any] | None = None
    if include_test_freq_vocab_audit and resolved_vocab_sizes:
        audit_req_size = (
            250 if 250 in resolved_vocab_sizes else int(resolved_vocab_sizes[0])
        )
        eval_word_col = (
            "normalized_word" if "normalized_word" in eval_table.columns else "标准词"
        )
        eval_words_all = [
            w
            for w in eval_table[eval_word_col].astype(str).tolist()
            if w in base_eval_ds.embedding_map
        ]
        if eval_words_all:
            audit_eff_size = min(int(audit_req_size), len(set(eval_words_all)))
            audit_cand_words = list(
                build_frequency_vocabulary(eval_words_all, size=audit_eff_size)
            )
            audit_cand_bank = np.stack(
                [
                    np.asarray(base_eval_ds.embedding_map[w], dtype=np.float32)
                    for w in audit_cand_words
                ]
            )
            audit_test_freq_banks[int(audit_req_size)] = (
                audit_cand_words,
                audit_cand_bank,
            )
            train_ref_words = set(vocab_banks[int(audit_req_size)][0])
            overlap_cnt = len(set(audit_cand_words) & train_ref_words)
            audit_test_freq_meta = {
                "vocab_key": f"V{int(audit_req_size)}",
                "requested_size": int(audit_req_size),
                "actual_size": int(len(audit_cand_words)),
                "source": "eval_split_frequency_audit_only_not_for_primary_table",
                "overlap_with_train_vocab_count": int(overlap_cnt),
                "overlap_with_train_vocab_ratio": round(
                    float(overlap_cnt) / max(1, len(audit_cand_words)), 6
                ),
                "chance_top10": round(
                    min(10.0, float(len(audit_cand_words))) / max(1, len(audit_cand_words)),
                    6,
                ),
            }

    device = choose_device(cfg["training"].get("device", "auto"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_enabled = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    amp_dtype = resolve_amp_dtype(cfg["training"])

    tc_eval = dict(cfg["training"])
    tc_eval["eval_batch_size"] = int(eval_batch_size)
    tc_eval["num_workers"] = int(num_workers)
    tc_eval["preserve_complete_groups"] = True

    eval_bundles_by_sig: dict[
        tuple[
            tuple[float, float, float, float, str, float, int, float],
            tuple[str, int],
        ],
        dict[str, Any],
    ] = {}

    def _get_eval_bundle(
        sig: tuple[float, float, float, float, str, float, int, float],
        *,
        context_grouping: tuple[str, int] = ("sentence", 128),
        prebuilt_clean_ds: WordWindowDataset | None = None,
    ) -> dict[str, Any]:
        cache_key = (sig, context_grouping)
        if cache_key in eval_bundles_by_sig:
            return eval_bundles_by_sig[cache_key]
        sig_cfg = _apply_preprocess_sig(cfg, sig, context_grouping=context_grouping)
        clean_ds = (
            prebuilt_clean_ds
            if prebuilt_clean_ds is not None
            else meg_word_task.build_dataset(sig_cfg, eval_table)
        )
        clean_loader, _ = make_loader(
            clean_ds,
            tc_eval,
            shuffle=False,
            group_column=RUNTIME_CONTEXT_COLUMN,
            batch_size=int(eval_batch_size),
        )
        shifted_loaders: list[tuple[float, Any, str]] = []
        for s_sec in resolved_shifts:
            sh_ds, preroll_mode = _build_shifted_dataset_with_preroll(
                sig_cfg,
                eval_table,
                all_events_table=all_events_table,
                train_table=train_table,
                shift_seconds=float(s_sec),
                preroll_seconds=effective_preroll,
            )
            sh_loader, _ = make_loader(
                sh_ds,
                tc_eval,
                shuffle=False,
                group_column=RUNTIME_CONTEXT_COLUMN,
                batch_size=int(eval_batch_size),
            )
            shifted_loaders.append((float(s_sec), sh_loader, preroll_mode))

        spliced_bundle = None
        if not skip_spliced:
            sp_ds, sp_audit = build_spliced_real_onset_dataset(
                clean_ds,
                mode="same_word",
                seed=seed,
                min_gap_seconds=float(min_gap_seconds),
                neighbor_radius=2,
            )
            sp_loader, _ = make_loader(
                sp_ds,
                tc_eval,
                shuffle=False,
                group_column=SPLICED_CONTEXT_COLUMN,
                batch_size=int(eval_batch_size),
            )
            spliced_bundle = (sp_ds, sp_loader, sp_audit)

        bundle = {
            "clean_ds": clean_ds,
            "clean_loader": clean_loader,
            "shifted_loaders": shifted_loaders,
            "spliced_bundle": spliced_bundle,
        }
        eval_bundles_by_sig[cache_key] = bundle
        return bundle

    first_ctx_grouping = _extract_ckpt_context_grouping(first_ckpt, cfg["dataset"])
    _get_eval_bundle(
        first_sig,
        context_grouping=first_ctx_grouping,
        prebuilt_clean_ds=(base_eval_ds if first_ctx_grouping[0] == "sentence" else None),
    )

    models_report: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for label, ckpt_path in model_specs:
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        ckpt_sig = _extract_ckpt_preprocess_sig(ckpt, cfg["dataset"])
        ckpt_ctx_grouping = _extract_ckpt_context_grouping(ckpt, cfg["dataset"])
        if not np.isclose(ckpt_sig[0], first_sig[0], atol=1e-4):
            raise ValueError(
                f"检查点 {label} 的 window_seconds={ckpt_sig[0]} 与首个检查点 "
                f"{first_sig[0]} 不一致，请按协议分开评估。"
            )
        ckpt_emb_sha = str(ckpt.get("embedding_sha256") or "").strip()
        if first_emb_sha and ckpt_emb_sha and ckpt_emb_sha != first_emb_sha:
            raise ValueError(
                f"检查点 {label} 的文本嵌入哈希 ({ckpt_emb_sha[:12]}) 与首个检查点 "
                f"({first_emb_sha[:12]}) 不一致，严禁跨嵌入空间混评。"
            )
        bundle = _get_eval_bundle(ckpt_sig, context_grouping=ckpt_ctx_grouping)
        clean_ds = bundle["clean_ds"]

        model_cfg = ckpt.get("model_config") or (ckpt.get("config") or {}).get("model")
        if not isinstance(model_cfg, Mapping):
            raise ValueError(f"检查点缺少 model_config：{ckpt_path}")
        ckpt_subjects = list(ckpt.get("subject_ids") or selected_subjects)
        subject_count = max(len(ckpt_subjects), clean_ds.subject_count)

        model = build_brain_embedding_model(
            clean_ds.channel_count,
            clean_ds.channel_positions,
            subject_count,
            model_cfg,
        ).to(device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()

        clean_encoded = encode_loader(
            model,
            bundle["clean_loader"],
            device,
            amp=amp_enabled,
            amp_dtype=amp_dtype,
            show_progress=show_progress,
            progress_desc=f"Clean [{label}]",
        )
        horizon_views = _extract_horizon_views(clean_encoded)

        shifted_encoded_list: list[tuple[float, Mapping[str, Any], str]] = []
        for s_sec, sh_loader, preroll_mode in bundle["shifted_loaders"]:
            sh_enc = encode_loader(
                model,
                sh_loader,
                device,
                amp=amp_enabled,
                amp_dtype=amp_dtype,
                show_progress=show_progress,
                progress_desc=f"Shift({s_sec:+.0f}s) [{label}]",
            )
            shifted_encoded_list.append((s_sec, sh_enc, preroll_mode))

        spliced_encoded = None
        if bundle["spliced_bundle"] is not None:
            _, sp_loader, _ = bundle["spliced_bundle"]
            spliced_encoded = encode_loader(
                model,
                sp_loader,
                device,
                amp=amp_enabled,
                amp_dtype=amp_dtype,
                show_progress=show_progress,
                progress_desc=f"SpSW [{label}]",
            )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        clean_subject_labels = _resolve_paired_group_labels(
            clean_encoded,
            getattr(clean_ds, "subject_map", None),
            group_by=resolved_paired_group_by,
        )
        spliced_subject_labels = (
            _resolve_paired_group_labels(
                spliced_encoded,
                getattr(clean_ds, "subject_map", None),
                group_by=resolved_paired_group_by,
            )
            if spliced_encoded is not None
            else None
        )
        vocab_keys = [f"V{int(v_size)}" for v_size in resolved_vocab_sizes]
        audit_vocab_keys = [f"V{int(v_size)}" for v_size in audit_test_freq_banks]

        per_horizon_report: dict[str, Any] = {}
        for h_name, h_preds, h_common_mask in horizon_views:
            clean_metrics = _score_vocab_banks(
                h_preds,
                clean_encoded["words"],
                h_common_mask,
                vocab_banks,
                device=device,
                subject_ids=clean_subject_labels,
            )

            shifted_by_offset: dict[str, dict[str, Any]] = {}
            audit_shifted_by_offset: dict[str, dict[str, Any]] = {}
            fv_shifted_by_offset: dict[str, dict[str, Any]] = {}
            preroll_modes: set[str] = set()
            for s_sec, sh_enc, preroll_mode in shifted_encoded_list:
                preroll_modes.add(preroll_mode)
                sh_views = dict(
                    (vn, (vp, vm)) for vn, vp, vm in _extract_horizon_views(sh_enc)
                )
                sh_preds, sh_mask = sh_views[h_name]
                sh_subjs = _resolve_paired_group_labels(
                    sh_enc,
                    getattr(clean_ds, "subject_map", None),
                    group_by=resolved_paired_group_by,
                )
                offset_key = f"{s_sec:+.1f}s"
                shifted_by_offset[offset_key] = _score_vocab_banks(
                    sh_preds,
                    sh_enc["words"],
                    sh_mask,
                    vocab_banks,
                    device=device,
                    subject_ids=sh_subjs,
                )
                if audit_test_freq_banks:
                    audit_shifted_by_offset[offset_key] = _score_vocab_banks(
                        sh_preds,
                        sh_enc["words"],
                        sh_mask,
                        audit_test_freq_banks,
                        device=device,
                        subject_ids=sh_subjs,
                    )
                if full_vocab_tuple is not None:
                    fv_shifted_by_offset[offset_key] = _score_single_vocab_bank(
                        sh_preds,
                        sh_enc["words"],
                        sh_mask,
                        full_vocab_tuple[0],
                        full_vocab_tuple[1],
                        device=device,
                        subject_ids=sh_subjs,
                    )

            shifted_agg = _aggregate_shifted_metrics(
                clean_metrics, shifted_by_offset, vocab_keys
            )

            spliced_metrics: dict[str, Any] | None = None
            audit_spliced_metrics: dict[str, Any] | None = None
            fv_spliced_metrics: dict[str, Any] | None = None
            if spliced_encoded is not None and bundle["spliced_bundle"] is not None:
                sp_ds, _, sp_audit = bundle["spliced_bundle"]
                sp_views = dict(
                    (vn, (vp, vm))
                    for vn, vp, vm in _extract_horizon_views(spliced_encoded)
                )
                sp_preds, sp_mask = sp_views[h_name]
                strict_mask = sp_mask & sp_ds.zero_overlap_mask
                spliced_metrics = {
                    "strict_eval_tokens": int(np.sum(strict_mask)),
                    "audit": sp_audit,
                    "metrics": _score_vocab_banks(
                        sp_preds,
                        spliced_encoded["words"],
                        strict_mask,
                        vocab_banks,
                        device=device,
                        subject_ids=spliced_subject_labels,
                    ),
                }
                if audit_test_freq_banks:
                    audit_spliced_metrics = _score_vocab_banks(
                        sp_preds,
                        spliced_encoded["words"],
                        strict_mask,
                        audit_test_freq_banks,
                        device=device,
                        subject_ids=spliced_subject_labels,
                    )
                if full_vocab_tuple is not None:
                    fv_spliced_metrics = _score_single_vocab_bank(
                        sp_preds,
                        spliced_encoded["words"],
                        strict_mask,
                        full_vocab_tuple[0],
                        full_vocab_tuple[1],
                        device=device,
                        subject_ids=spliced_subject_labels,
                    )

            full_vocab_horizon_entry: dict[str, Any] | None = None
            if full_vocab_tuple is not None:
                fv_clean = _score_single_vocab_bank(
                    h_preds,
                    clean_encoded["words"],
                    h_common_mask,
                    full_vocab_tuple[0],
                    full_vocab_tuple[1],
                    device=device,
                    subject_ids=clean_subject_labels,
                )
                fv_shifted_agg = _aggregate_full_vocab_shifted_metrics(
                    fv_clean, fv_shifted_by_offset
                )
                full_vocab_horizon_entry = {
                    "clean": fv_clean,
                    "shifted_aggregate": fv_shifted_agg,
                    "spliced_same_word": fv_spliced_metrics,
                }

            audit_horizon_entry: dict[str, Any] | None = None
            if audit_test_freq_banks:
                audit_clean = _score_vocab_banks(
                    h_preds,
                    clean_encoded["words"],
                    h_common_mask,
                    audit_test_freq_banks,
                    device=device,
                    subject_ids=clean_subject_labels,
                )
                audit_shifted_agg = _aggregate_shifted_metrics(
                    audit_clean, audit_shifted_by_offset, audit_vocab_keys
                )
                audit_horizon_entry = {
                    "clean": audit_clean,
                    "shifted_aggregate": audit_shifted_agg,
                    "spliced_same_word": audit_spliced_metrics,
                }

            per_horizon_report[h_name] = {
                "clean": clean_metrics,
                "shifted_aggregate": shifted_agg,
                "shifted_per_offset": shifted_by_offset,
                "preroll_modes": sorted(preroll_modes),
                "spliced_same_word": spliced_metrics,
                "audit_test_freq_vocab": audit_horizon_entry,
                "full_vocab": full_vocab_horizon_entry,
            }

            row_label = label if h_name == "default" else f"{label} [{h_name}]"
            row: dict[str, Any] = {
                "model": row_label,
                "epoch": ckpt.get("epoch"),
                "window_seconds": ckpt_sig[0],
                "use_transformer": bool(model_cfg.get("use_transformer", False)),
            }
            for v_size in resolved_vocab_sizes:
                vk = f"V{int(v_size)}"
                prefix = vk.lower()
                row[f"{prefix}_clean_top10"] = clean_metrics[vk]["macro_top10"]
                row[f"{prefix}_clean_top1"] = clean_metrics[vk]["macro_top1"]
                clean_ps = clean_metrics[vk].get("per_subject")
                if isinstance(clean_ps, Mapping):
                    row[f"{prefix}_clean_subj_mean_top10"] = clean_ps[
                        "macro_top10_mean"
                    ]
                    row[f"{prefix}_clean_subj_sem_top10"] = clean_ps["macro_top10_sem"]
                if vk in shifted_agg:
                    row[f"{prefix}_shifted_top10"] = shifted_agg[vk][
                        "shifted_macro_top10_mean"
                    ]
                    row[f"{prefix}_net_top10"] = shifted_agg[vk]["net_macro_top10"]
                    row[f"{prefix}_shifted_top1"] = shifted_agg[vk][
                        "shifted_macro_top1_mean"
                    ]
                    row[f"{prefix}_net_top1"] = shifted_agg[vk]["net_macro_top1"]
                    sh_ps = shifted_agg[vk].get("per_subject")
                    if isinstance(sh_ps, Mapping):
                        row[f"{prefix}_net_subj_mean_top10"] = sh_ps[
                            "net_macro_top10_mean"
                        ]
                        row[f"{prefix}_net_subj_sem_top10"] = sh_ps[
                            "net_macro_top10_sem"
                        ]
                else:
                    row[f"{prefix}_shifted_top10"] = None
                    row[f"{prefix}_net_top10"] = None
                    row[f"{prefix}_shifted_top1"] = None
                    row[f"{prefix}_net_top1"] = None
                if spliced_metrics is not None:
                    row[f"{prefix}_spsw_top10"] = spliced_metrics["metrics"][vk][
                        "macro_top10"
                    ]
                    row[f"{prefix}_spsw_top1"] = spliced_metrics["metrics"][vk][
                        "macro_top1"
                    ]
                    sp_ps = spliced_metrics["metrics"][vk].get("per_subject")
                    if isinstance(sp_ps, Mapping):
                        row[f"{prefix}_spsw_subj_mean_top10"] = sp_ps[
                            "macro_top10_mean"
                        ]
                        row[f"{prefix}_spsw_subj_sem_top10"] = sp_ps["macro_top10_sem"]
                else:
                    row[f"{prefix}_spsw_top10"] = None
                    row[f"{prefix}_spsw_top1"] = None
            summary_rows.append(row)

        models_report[label] = {
            "checkpoint": str(ckpt_path),
            "epoch": ckpt.get("epoch"),
            "preprocess_signature": list(ckpt_sig),
            "horizons": per_horizon_report,
        }

    # 以首个模型（通常为 Stage 1 单窗）为基准补充相对增益列与跨被试配对 Wilcoxon 显著性检验
    baseline_row = summary_rows[0] if summary_rows else None
    if baseline_row is not None:
        for row in summary_rows:
            for v_size in resolved_vocab_sizes:
                prefix = f"v{int(v_size)}"
                c_val = row.get(f"{prefix}_clean_top10")
                b_val = baseline_row.get(f"{prefix}_clean_top10")
                row[f"{prefix}_clean_top10_delta_vs_first"] = (
                    (float(c_val) - float(b_val))
                    if c_val is not None and b_val is not None
                    else None
                )
                s_val = row.get(f"{prefix}_spsw_top10")
                bs_val = baseline_row.get(f"{prefix}_spsw_top10")
                row[f"{prefix}_spsw_top10_delta_vs_first"] = (
                    (float(s_val) - float(bs_val))
                    if s_val is not None and bs_val is not None
                    else None
                )

    # 收集每个 (model, horizon) 的受试者级映射，执行配对 Wilcoxon 检验（首模型基准 + 全部两两消融对）
    flat_horizons: list[tuple[str, Mapping[str, Any]]] = []
    for m_label, m_obj in models_report.items():
        for h_name, h_obj in m_obj["horizons"].items():
            row_label = m_label if h_name == "default" else f"{m_label} [{h_name}]"
            flat_horizons.append((row_label, h_obj))

    def _compare_pair_horizons(
        cmp_h: Mapping[str, Any],
        base_h: Mapping[str, Any],
        base_label: str,
    ) -> dict[str, dict[str, Any]]:
        per_vocab_tests: dict[str, dict[str, Any]] = {}
        for v_size in resolved_vocab_sizes:
            vk = f"V{int(v_size)}"
            vk_tests: dict[str, Any] = {"baseline_model": base_label}
            base_cln_ps = (base_h["clean"][vk].get("per_subject") or {}).get(
                "by_subject"
            )
            cmp_cln_ps = (cmp_h["clean"][vk].get("per_subject") or {}).get(
                "by_subject"
            )
            if base_cln_ps and cmp_cln_ps:
                vk_tests["clean_macro_top10"] = _compute_paired_wilcoxon(
                    {k: v["macro_top10"] for k, v in cmp_cln_ps.items()},
                    {k: v["macro_top10"] for k, v in base_cln_ps.items()},
                )
            base_sh_ps = (
                (base_h.get("shifted_aggregate") or {})
                .get(vk, {})
                .get("per_subject")
                or {}
            ).get("by_subject")
            cmp_sh_ps = (
                (cmp_h.get("shifted_aggregate") or {})
                .get(vk, {})
                .get("per_subject")
                or {}
            ).get("by_subject")
            if base_sh_ps and cmp_sh_ps:
                vk_tests["net_macro_top10"] = _compute_paired_wilcoxon(
                    {k: v["net_macro_top10"] for k, v in cmp_sh_ps.items()},
                    {k: v["net_macro_top10"] for k, v in base_sh_ps.items()},
                )
            base_sp_ps = (
                ((base_h.get("spliced_same_word") or {}).get("metrics") or {})
                .get(vk, {})
                .get("per_subject")
                or {}
            ).get("by_subject")
            cmp_sp_ps = (
                ((cmp_h.get("spliced_same_word") or {}).get("metrics") or {})
                .get(vk, {})
                .get("per_subject")
                or {}
            ).get("by_subject")
            if base_sp_ps and cmp_sp_ps:
                vk_tests["spsw_macro_top10"] = _compute_paired_wilcoxon(
                    {k: v["macro_top10"] for k, v in cmp_sp_ps.items()},
                    {k: v["macro_top10"] for k, v in base_sp_ps.items()},
                )
            per_vocab_tests[vk] = vk_tests
        return per_vocab_tests

    paired_subject_tests_vs_first: dict[str, dict[str, dict[str, Any]]] = {}
    paired_subject_tests_pairwise: dict[str, dict[str, Any]] = {}
    if len(flat_horizons) >= 2:
        first_label, first_h = flat_horizons[0]
        for cmp_label, cmp_h in flat_horizons[1:]:
            paired_subject_tests_vs_first[cmp_label] = _compare_pair_horizons(
                cmp_h, first_h, first_label
            )
        for i in range(len(flat_horizons)):
            base_label, base_h = flat_horizons[i]
            for j in range(i + 1, len(flat_horizons)):
                cmp_label, cmp_h = flat_horizons[j]
                pair_key = f"{cmp_label} vs {base_label}"
                paired_subject_tests_pairwise[pair_key] = {
                    "target_model": cmp_label,
                    "baseline_model": base_label,
                    "metrics": (
                        paired_subject_tests_vs_first[cmp_label]
                        if i == 0
                        else _compare_pair_horizons(cmp_h, base_h, base_label)
                    ),
                }

    audit_test_freq_report: dict[str, Any] | None = None
    if audit_test_freq_meta is not None:
        audit_vk = str(audit_test_freq_meta["vocab_key"])
        audit_rows: list[dict[str, Any]] = []
        for row_label, h_obj in flat_horizons:
            ah = h_obj.get("audit_test_freq_vocab")
            if not isinstance(ah, Mapping):
                continue
            cln_a = (ah.get("clean") or {}).get(audit_vk, {})
            sh_a = (ah.get("shifted_aggregate") or {}).get(audit_vk, {})
            sp_a = (ah.get("spliced_same_word") or {}).get(audit_vk, {})
            cln_ps_a = cln_a.get("per_subject") or {}
            audit_rows.append(
                {
                    "model": row_label,
                    "clean_top10": cln_a.get("macro_top10"),
                    "clean_subj_mean_top10": cln_ps_a.get("macro_top10_mean"),
                    "clean_subj_sem_top10": cln_ps_a.get("macro_top10_sem"),
                    "shifted_top10": sh_a.get("shifted_macro_top10_mean"),
                    "net_top10": sh_a.get("net_macro_top10"),
                    "spsw_top10": sp_a.get("macro_top10"),
                }
            )
        audit_test_freq_report = {
            "metadata": audit_test_freq_meta,
            "summary_rows": audit_rows,
        }

    full_vocab_report: dict[str, Any] | None = None
    if full_vocab_meta is not None:
        fv_rows: list[dict[str, Any]] = []
        fv_flat: list[tuple[str, Mapping[str, Any]]] = []
        for row_label, h_obj in flat_horizons:
            fh = h_obj.get("full_vocab")
            if not isinstance(fh, Mapping):
                continue
            fv_flat.append((row_label, fh))
            cln_f = fh.get("clean") or {}
            sh_f = fh.get("shifted_aggregate") or {}
            sp_f = fh.get("spliced_same_word") or {}
            fv_rows.append(
                {
                    "model": row_label,
                    "fv_clean_micro_top10": cln_f.get("micro_top10"),
                    "fv_clean_macro_top10": cln_f.get("macro_top10"),
                    "fv_clean_medr": cln_f.get("median_rank"),
                    "fv_shifted_micro_top10": sh_f.get("shifted_micro_top10_mean"),
                    "fv_net_micro_top10": sh_f.get("net_micro_top10"),
                    "fv_spsw_micro_top10": sp_f.get("micro_top10"),
                    "fv_spsw_macro_top10": sp_f.get("macro_top10"),
                    "fv_spsw_medr": sp_f.get("median_rank"),
                }
            )
        if fv_rows:
            base_fv = fv_rows[0]
            for frow in fv_rows:
                c_mic = frow.get("fv_clean_micro_top10")
                b_mic = base_fv.get("fv_clean_micro_top10")
                frow["fv_clean_micro_top10_delta_vs_first"] = (
                    float(c_mic) - float(b_mic)
                    if c_mic is not None and b_mic is not None
                    else None
                )
                s_mic = frow.get("fv_spsw_micro_top10")
                bs_mic = base_fv.get("fv_spsw_micro_top10")
                frow["fv_spsw_micro_top10_delta_vs_first"] = (
                    float(s_mic) - float(bs_mic)
                    if s_mic is not None and bs_mic is not None
                    else None
                )

        def _compare_pair_fv(
            cmp_f: Mapping[str, Any],
            base_f: Mapping[str, Any],
            base_label: str,
        ) -> dict[str, Any]:
            fv_tests: dict[str, Any] = {"baseline_model": base_label}
            base_cln_ps = ((base_f.get("clean") or {}).get("per_subject") or {}).get(
                "by_subject"
            )
            cmp_cln_ps = ((cmp_f.get("clean") or {}).get("per_subject") or {}).get(
                "by_subject"
            )
            if base_cln_ps and cmp_cln_ps:
                fv_tests["clean_micro_top10"] = _compute_paired_wilcoxon(
                    {k: v["micro_top10"] for k, v in cmp_cln_ps.items()},
                    {k: v["micro_top10"] for k, v in base_cln_ps.items()},
                )
                fv_tests["clean_median_rank"] = _compute_paired_wilcoxon(
                    {k: v["median_rank"] for k, v in cmp_cln_ps.items()},
                    {k: v["median_rank"] for k, v in base_cln_ps.items()},
                )
            base_sh_ps = (
                (base_f.get("shifted_aggregate") or {}).get("per_subject") or {}
            ).get("by_subject")
            cmp_sh_ps = (
                (cmp_f.get("shifted_aggregate") or {}).get("per_subject") or {}
            ).get("by_subject")
            if base_sh_ps and cmp_sh_ps:
                fv_tests["net_micro_top10"] = _compute_paired_wilcoxon(
                    {k: v["net_micro_top10"] for k, v in cmp_sh_ps.items()},
                    {k: v["net_micro_top10"] for k, v in base_sh_ps.items()},
                )
            base_sp_ps = (
                (base_f.get("spliced_same_word") or {}).get("per_subject") or {}
            ).get("by_subject")
            cmp_sp_ps = (
                (cmp_f.get("spliced_same_word") or {}).get("per_subject") or {}
            ).get("by_subject")
            if base_sp_ps and cmp_sp_ps:
                fv_tests["spsw_micro_top10"] = _compute_paired_wilcoxon(
                    {k: v["micro_top10"] for k, v in cmp_sp_ps.items()},
                    {k: v["micro_top10"] for k, v in base_sp_ps.items()},
                )
            return fv_tests

        fv_vs_first: dict[str, dict[str, Any]] = {}
        fv_pairwise: dict[str, dict[str, Any]] = {}
        if len(fv_flat) >= 2:
            f0_label, f0_obj = fv_flat[0]
            for cmp_label, cmp_obj in fv_flat[1:]:
                fv_vs_first[cmp_label] = _compare_pair_fv(cmp_obj, f0_obj, f0_label)
            for i in range(len(fv_flat)):
                b_label, b_obj = fv_flat[i]
                for j in range(i + 1, len(fv_flat)):
                    c_label, c_obj = fv_flat[j]
                    fv_pairwise[f"{c_label} vs {b_label}"] = {
                        "target_model": c_label,
                        "baseline_model": b_label,
                        "metrics": (
                            fv_vs_first[c_label]
                            if i == 0
                            else _compare_pair_fv(c_obj, b_obj, b_label)
                        ),
                    }
        full_vocab_report = {
            "metadata": full_vocab_meta,
            "summary_rows": fv_rows,
            "paired_subject_tests_vs_first": fv_vs_first,
            "paired_subject_tests_pairwise": fv_pairwise,
        }

    return {
        "protocol_name": str(protocol_name),
        "dataset": str(dataset),
        "event_table": str(event_table_path),
        "split": str(split),
        "subset_tag": str(subset_spec["subset_tag"]),
        "subjects": list(selected_subjects),
        "seed": int(seed),
        "window_seconds": float(first_sig[0]),
        "evaluated_events": int(len(base_eval_ds)),
        "vocabularies": vocab_metadata,
        "shift_seconds": list(resolved_shifts),
        "preroll_seconds": float(effective_preroll),
        "min_gap_seconds": float(min_gap_seconds),
        "summary_table": summary_rows,
        "paired_group_by": resolved_paired_group_by,
        "paired_group_by_requested": str(paired_group_by or "auto").strip().lower(),
        "paired_subject_tests_vs_first": paired_subject_tests_vs_first,
        "paired_subject_tests_pairwise": paired_subject_tests_pairwise,
        "audit_test_freq_vocab": audit_test_freq_report,
        "full_vocab": full_vocab_report,
        "models": models_report,
    }


def format_dascoli_comparison_table(report: Mapping[str, Any]) -> str:
    """将双协议极简核心对比报告渲染为清晰等宽终端表格（含可选受试者配对 Wilcoxon 摘要）。"""
    rows = report.get("summary_table") or []
    vocabs = list((report.get("vocabularies") or {}).keys())
    lines = [
        f"=== {report.get('protocol_name', 'comparison')} | "
        f"dataset={report.get('dataset')} split={report.get('split')} "
        f"win={report.get('window_seconds')}s events={report.get('evaluated_events')} "
        f"subjects={len(report.get('subjects') or ())} ==="
    ]

    def _pct(val: Any) -> str:
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            return "   -  "
        return f"{float(val)*100:5.2f}%"

    def _pp(val: Any) -> str:
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            return "    -   "
        return f"{float(val)*100:+6.2f}pp"

    headers = ["Model"]
    for vk in vocabs:
        headers.extend(
            [
                f"{vk}_Cln10",
                f"{vk}_Sh10",
                f"{vk}_Net10",
                f"{vk}_SpSW10",
                f"{vk}_dS1",
            ]
        )
    header_line = f"{headers[0]:<20s} | " + " | ".join(f"{h:>9s}" for h in headers[1:])
    lines.append(header_line)
    lines.append("-" * len(header_line))
    for row in rows:
        cells = [f"{str(row['model']):<20s}"]
        for vk in vocabs:
            p = vk.lower()
            cells.extend(
                [
                    f"{_pct(row.get(f'{p}_clean_top10')):>9s}",
                    f"{_pct(row.get(f'{p}_shifted_top10')):>9s}",
                    f"{_pp(row.get(f'{p}_net_top10')):>9s}",
                    f"{_pct(row.get(f'{p}_spsw_top10')):>9s}",
                    f"{_pp(row.get(f'{p}_clean_top10_delta_vs_first')):>9s}",
                ]
            )
        lines.append(" | ".join(cells))

    def _format_wilcoxon_parts(per_vk: Mapping[str, Any]) -> list[str]:
        parts: list[str] = []
        for vk in vocabs:
            vk_obj = per_vk.get(vk) or {}
            for metric_key, short in (
                ("clean_macro_top10", "Cln"),
                ("net_macro_top10", "Net"),
                ("spsw_macro_top10", "SpSW"),
            ):
                stat = vk_obj.get(metric_key)
                if not isinstance(stat, Mapping) or not stat.get("total_subjects"):
                    continue
                p_two = float(stat["p_value_two_sided"])
                parts.append(
                    f"{vk}.{short} {stat['mean_diff']*100:+.2f}±{stat['sem_diff']*100:.2f}pp "
                    f"({stat['positive_subjects']}/{stat['total_subjects']}>0, p={p_two:.2e})"
                )
        return parts

    group_by = str(report.get("paired_group_by") or "subject").strip().lower()
    unit_title, unit_short = {
        "subject": ("Per-Subject", "subj"),
        "session": ("Per-Session", "ses"),
        "recording": ("Per-Recording", "rec"),
    }.get(group_by, ("Per-Subject", "subj"))

    paired = report.get("paired_subject_tests_vs_first") or {}
    if paired:
        lines.append("")
        lines.append(f"--- {unit_title} Paired Wilcoxon vs First Model ---")
        for cmp_label, per_vk in paired.items():
            parts = _format_wilcoxon_parts(per_vk)
            if parts:
                lines.append(f"  {cmp_label}: " + " | ".join(parts))

    pairwise = report.get("paired_subject_tests_pairwise") or {}
    first_model_name = str(rows[0]["model"]) if rows else None
    extra_pairs = [
        (pair_key, pair_obj)
        for pair_key, pair_obj in pairwise.items()
        if isinstance(pair_obj, Mapping)
        and pair_obj.get("baseline_model") != first_model_name
    ]
    if extra_pairs:
        lines.append(f"--- {unit_title} Paired Wilcoxon (Pairwise Ablations) ---")
        for pair_key, pair_obj in extra_pairs:
            parts = _format_wilcoxon_parts(pair_obj.get("metrics") or {})
            if parts:
                lines.append(f"  {pair_key}: " + " | ".join(parts))

    audit_tf = report.get("audit_test_freq_vocab")
    if isinstance(audit_tf, Mapping) and audit_tf.get("summary_rows"):
        meta = audit_tf.get("metadata") or {}
        lines.append(
            f"--- Audit-Only Test-Freq {meta.get('vocab_key', 'V250')} "
            f"(overlap w/ train={meta.get('overlap_with_train_vocab_ratio', 0.0)*100:.1f}%) ---"
        )
        for arow in audit_tf["summary_rows"]:
            lines.append(
                f"  {str(arow['model']):<20s} | "
                f"Cln10={_pct(arow.get('clean_top10'))} "
                f"({unit_short}={_pct(arow.get('clean_subj_mean_top10'))}±{_pct(arow.get('clean_subj_sem_top10'))}) | "
                f"Sh10={_pct(arow.get('shifted_top10'))} | "
                f"Net10={_pp(arow.get('net_top10'))} | "
                f"SpSW10={_pct(arow.get('spsw_top10'))}"
            )

    fv_rep = report.get("full_vocab")
    if isinstance(fv_rep, Mapping) and fv_rep.get("summary_rows"):
        fv_meta = fv_rep.get("metadata") or {}
        lines.append("")
        lines.append(
            f"--- Full-Vocab (FV, train |V|={fv_meta.get('vocab_size', '?')}) ---"
        )
        fv_headers = [
            "Model",
            "FV_Mic10",
            "FV_Mac10",
            "FV_MedR",
            "FV_Sh10",
            "FV_Net10",
            "SpSWfv10",
            "SpSW_MedR",
        ]
        fv_hdr_line = f"{fv_headers[0]:<20s} | " + " | ".join(
            f"{h:>9s}" for h in fv_headers[1:]
        )
        lines.append(fv_hdr_line)
        lines.append("-" * len(fv_hdr_line))

        def _medr(val: Any) -> str:
            if val is None or (isinstance(val, float) and not np.isfinite(val)):
                return "   -  "
            return f"{float(val):7.1f}"

        for frow in fv_rep["summary_rows"]:
            fcells = [
                f"{str(frow['model']):<20s}",
                f"{_pct(frow.get('fv_clean_micro_top10')):>9s}",
                f"{_pct(frow.get('fv_clean_macro_top10')):>9s}",
                f"{_medr(frow.get('fv_clean_medr')):>9s}",
                f"{_pct(frow.get('fv_shifted_micro_top10')):>9s}",
                f"{_pp(frow.get('fv_net_micro_top10')):>9s}",
                f"{_pct(frow.get('fv_spsw_micro_top10')):>9s}",
                f"{_medr(frow.get('fv_spsw_medr')):>9s}",
            ]
            lines.append(" | ".join(fcells))

        fv_pw = fv_rep.get("paired_subject_tests_pairwise") or {}
        if fv_pw:
            lines.append(f"--- Full-Vocab {unit_title} Paired Wilcoxon ---")
            for pair_key, pair_obj in fv_pw.items():
                m_obj = pair_obj.get("metrics") or {}
                fparts: list[str] = []
                for mk, short in (
                    ("clean_micro_top10", "FV.Cln"),
                    ("net_micro_top10", "FV.Net"),
                    ("spsw_micro_top10", "SpSWfv"),
                ):
                    st = m_obj.get(mk)
                    if isinstance(st, Mapping) and st.get("total_subjects"):
                        fparts.append(
                            f"{short} {st['mean_diff']*100:+.2f}±{st['sem_diff']*100:.2f}pp "
                            f"({st['positive_subjects']}/{st['total_subjects']}>0, p={float(st['p_value_two_sided']):.2e})"
                        )
                st_med = m_obj.get("clean_median_rank")
                if isinstance(st_med, Mapping) and st_med.get("total_subjects"):
                    fparts.append(
                        f"FV.MedR {st_med['mean_diff']:+.1f}±{st_med['sem_diff']:.1f} "
                        f"(p={float(st_med['p_value_two_sided']):.2e})"
                    )
                if fparts:
                    lines.append(f"  {pair_key}: " + " | ".join(fparts))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "LittlePrinceListen 双协议极简核心对比评估："
            "统一输出 V=250 与 V=50 的 Clean / Pre-Roll Shifted / Net 与零重叠拼接 SpSW。"
        )
    )
    parser._negative_number_matcher = re.compile(
        r"^-\d+(?:\.\d+)?(?:,\s*[+-]?\d+(?:\.\d+)?)*$"
    )
    parser.add_argument("--dataset", default="pallier2025_full")
    parser.add_argument(
        "--event-table",
        default=None,
        help="可选：覆盖事件表路径（协议 B 指向 events_dascoli_80_10_10.csv）。",
    )
    parser.add_argument(
        "--text-embeddings",
        default=None,
        help="可选：显式覆盖文本嵌入缓存路径（默认自动继承首个检查点训练时绑定的文本嵌入）。",
    )
    parser.add_argument("--protocol-name", default="comparison")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="可重复传入 LABEL=CHECKPOINT_PATH（首个模型自动作为 Stage-1 基准计算差值）。",
    )
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vocab-sizes", default="250,50")
    parser.add_argument("--shift-seconds", default="-10,-20,-30,-40")
    parser.add_argument("--preroll-seconds", type=float, default=DEFAULT_PREROLL_SECONDS)
    parser.add_argument(
        "--min-gap-seconds",
        type=float,
        default=DEFAULT_MIN_NON_OVERLAP_GAP_SECONDS,
    )
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--precision", default="bf16-mixed")
    parser.add_argument("--skip-shifted", action="store_true")
    parser.add_argument("--skip-spliced", action="store_true")
    parser.add_argument(
        "--no-test-freq-audit",
        action="store_true",
        help="禁用辅助的 test-freq V250 审计字段（默认开启且与主表严格分离）。",
    )
    parser.add_argument(
        "--include-full-vocab",
        action="store_true",
        help="额外输出严格基于训练集词表的全词表 FV@10 / FV MedR / SpSWfv 及配对 Wilcoxon 检验。",
    )
    parser.add_argument(
        "--paired-group-by",
        default="auto",
        choices=VALID_PAIRED_GROUP_BY,
        help=(
            "配对 Wilcoxon 检验分组粒度：auto（默认：多被试按 subject，单被试如 LibriBrain100 "
            "自动按独立采集 session，缺 session 时回退 recording）、subject、session 或 recording。"
        ),
    )
    parser.add_argument("--max-eval-rows", type=int, default=None)
    parser.add_argument("--no-require-cache", action="store_true")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--out-json", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_specs = _parse_model_specs(args.model)
    report = run_dascoli_comparison_evaluation(
        dataset=args.dataset,
        model_specs=model_specs,
        event_table=args.event_table,
        text_embeddings=args.text_embeddings,
        protocol_name=args.protocol_name,
        split=args.split,
        seed=int(args.seed),
        vocab_sizes=_parse_int_csv(args.vocab_sizes),
        shift_seconds=_parse_float_csv(args.shift_seconds),
        preroll_seconds=float(args.preroll_seconds),
        min_gap_seconds=float(args.min_gap_seconds),
        eval_batch_size=int(args.eval_batch_size),
        num_workers=int(args.num_workers),
        precision=args.precision,
        skip_shifted=bool(args.skip_shifted),
        skip_spliced=bool(args.skip_spliced),
        include_test_freq_vocab_audit=not bool(args.no_test_freq_audit),
        include_full_vocab=bool(args.include_full_vocab),
        paired_group_by=args.paired_group_by,
        max_eval_rows=args.max_eval_rows,
        require_cache=not bool(args.no_require_cache),
        show_progress=bool(args.progress),
    )
    print(format_dascoli_comparison_table(report))
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved comparison JSON: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
