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
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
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


def _apply_preprocess_sig(
    cfg: Mapping[str, Any],
    sig: tuple[float, float, float, float, str, float, int, float],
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
    out["dataset"] = ds_cfg
    return out


def _score_vocab_banks(
    predictions: torch.Tensor | np.ndarray,
    words: Sequence[str],
    eval_mask: np.ndarray,
    vocab_banks: Mapping[int, tuple[list[str], np.ndarray]],
    *,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    mask = np.asarray(eval_mask, dtype=bool)
    preds_sub = (
        predictions[mask]
        if isinstance(predictions, np.ndarray)
        else predictions[torch.as_tensor(mask, dtype=torch.bool)]
    )
    words_sub = [str(w) for w, keep in zip(words, mask) if keep]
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


def run_dascoli_comparison_evaluation(
    *,
    dataset: str = "pallier2025_full",
    model_specs: Sequence[tuple[str, Path]],
    event_table: str | Path | None = None,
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

    first_ckpt = load_checkpoint(model_specs[0][1], map_location="cpu")
    first_sig = _extract_ckpt_preprocess_sig(first_ckpt, cfg["dataset"])
    cfg = _apply_preprocess_sig(cfg, first_sig)

    base_eval_ds = meg_word_task.build_dataset(cfg, eval_table)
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
        tuple[float, float, float, float, str, float, int, float],
        dict[str, Any],
    ] = {}

    def _get_eval_bundle(
        sig: tuple[float, float, float, float, str, float, int, float],
        *,
        prebuilt_clean_ds: WordWindowDataset | None = None,
    ) -> dict[str, Any]:
        if sig in eval_bundles_by_sig:
            return eval_bundles_by_sig[sig]
        sig_cfg = _apply_preprocess_sig(cfg, sig)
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
        eval_bundles_by_sig[sig] = bundle
        return bundle

    _get_eval_bundle(first_sig, prebuilt_clean_ds=base_eval_ds)

    models_report: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []

    for label, ckpt_path in model_specs:
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        ckpt_sig = _extract_ckpt_preprocess_sig(ckpt, cfg["dataset"])
        if not np.isclose(ckpt_sig[0], first_sig[0], atol=1e-4):
            raise ValueError(
                f"检查点 {label} 的 window_seconds={ckpt_sig[0]} 与首个检查点 "
                f"{first_sig[0]} 不一致，请按协议分开评估。"
            )
        bundle = _get_eval_bundle(ckpt_sig)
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

        per_horizon_report: dict[str, Any] = {}
        for h_name, h_preds, h_common_mask in horizon_views:
            clean_metrics = _score_vocab_banks(
                h_preds,
                clean_encoded["words"],
                h_common_mask,
                vocab_banks,
                device=device,
            )

            shifted_by_offset: dict[str, dict[str, Any]] = {}
            preroll_modes: set[str] = set()
            for s_sec, sh_enc, preroll_mode in shifted_encoded_list:
                preroll_modes.add(preroll_mode)
                sh_views = dict(
                    (vn, (vp, vm)) for vn, vp, vm in _extract_horizon_views(sh_enc)
                )
                sh_preds, sh_mask = sh_views[h_name]
                shifted_by_offset[f"{s_sec:+.1f}s"] = _score_vocab_banks(
                    sh_preds,
                    sh_enc["words"],
                    sh_mask,
                    vocab_banks,
                    device=device,
                )

            shifted_agg: dict[str, dict[str, Any]] = {}
            if shifted_by_offset:
                for v_size in resolved_vocab_sizes:
                    vk = f"V{int(v_size)}"
                    sh10 = [
                        float(entry[vk]["macro_top10"])
                        for entry in shifted_by_offset.values()
                    ]
                    sh1 = [
                        float(entry[vk]["macro_top1"])
                        for entry in shifted_by_offset.values()
                    ]
                    c10 = float(clean_metrics[vk]["macro_top10"])
                    c1 = float(clean_metrics[vk]["macro_top1"])
                    mean_sh10 = float(np.mean(sh10))
                    mean_sh1 = float(np.mean(sh1))
                    shifted_agg[vk] = {
                        "shifted_macro_top10_mean": mean_sh10,
                        "shifted_macro_top10_std": float(np.std(sh10)),
                        "net_macro_top10": c10 - mean_sh10,
                        "shifted_macro_top1_mean": mean_sh1,
                        "shifted_macro_top1_std": float(np.std(sh1)),
                        "net_macro_top1": c1 - mean_sh1,
                    }

            spliced_metrics: dict[str, Any] | None = None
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
                    ),
                }

            per_horizon_report[h_name] = {
                "clean": clean_metrics,
                "shifted_aggregate": shifted_agg,
                "shifted_per_offset": shifted_by_offset,
                "preroll_modes": sorted(preroll_modes),
                "spliced_same_word": spliced_metrics,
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
                if vk in shifted_agg:
                    row[f"{prefix}_shifted_top10"] = shifted_agg[vk][
                        "shifted_macro_top10_mean"
                    ]
                    row[f"{prefix}_net_top10"] = shifted_agg[vk]["net_macro_top10"]
                    row[f"{prefix}_shifted_top1"] = shifted_agg[vk][
                        "shifted_macro_top1_mean"
                    ]
                    row[f"{prefix}_net_top1"] = shifted_agg[vk]["net_macro_top1"]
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

    # 以首个模型（通常为 Stage 1 单窗）为基准补充相对增益列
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
        "models": models_report,
    }


def format_dascoli_comparison_table(report: Mapping[str, Any]) -> str:
    """将双协议极简核心对比报告渲染为清晰等宽终端表格。"""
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
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "LittlePrinceListen 双协议极简核心对比评估："
            "统一输出 V=250 与 V=50 的 Clean / Pre-Roll Shifted / Net 与零重叠拼接 SpSW。"
        )
    )
    parser.add_argument("--dataset", default="pallier2025_full")
    parser.add_argument(
        "--event-table",
        default=None,
        help="可选：覆盖事件表路径（协议 B 指向 events_dascoli_80_10_10.csv）。",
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
