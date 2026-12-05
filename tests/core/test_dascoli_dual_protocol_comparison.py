"""d'Ascoli (2025) 双协议句级哈希划分、YAML 配置与极简对比评估单元测试。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest
import torch

from braindecoding.data.dascoli_sequence_split import (
    DascoliDeterministicSplitter,
    derive_dascoli_event_table_file,
    derive_dascoli_sequence_split_table,
)
from braindecoding.data.event_table import validate_event_table
from braindecoding.data.text_embeddings import text_embedding_signature
from braindecoding.data.word_window_dataset import WordWindowDataset
from braindecoding.evaluation.dascoli_comparison_evaluation import (
    format_dascoli_comparison_table,
    run_dascoli_comparison_evaluation,
)
from braindecoding.models import build_brain_embedding_model
from braindecoding.training.workflow_runner import build_workflow_config


def _reference_dascoli_split(uid: str, seed: float = 0.0) -> str:
    hashed = int(hashlib.sha256(uid.encode()).hexdigest(), 16)
    score = random.Random(hashed + seed).random()
    if score < 0.8:
        return "train"
    if score < 0.9:
        return "val"
    return "test"


def _make_synthetic_pallier_cache(
    root: Path,
    *,
    num_subjects: int = 2,
    num_runs: int = 3,
    sentences_per_run: int = 12,
    words_per_sentence: int = 4,
    channels: int = 8,
    embedding_dim: int = 16,
) -> tuple[Path, Path, Path]:
    """构造最小化可运行的 pallier2025_full 派生缓存（50Hz 信号 + 事件表 + 词向量）。"""
    ds_root = root / "pallier2025_full"
    events_dir = ds_root / "events"
    meg_dir = ds_root / "signals" / "meg_50hz"
    text_dir = ds_root / "text" / "t5_large_layer_0_5"
    events_dir.mkdir(parents=True, exist_ok=True)
    meg_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    vocab = [f"mot_{i:02d}" for i in range(24)]
    # 第 24 个词仅在某个句中出现，验证词表严格从 train 构造
    extra_words = [f"rare_{i:02d}" for i in range(6)]
    all_words = vocab + extra_words
    emb = rng.standard_normal((len(all_words), embedding_dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.savez(
        text_dir / "embeddings.npz",
        words=np.asarray(all_words, dtype=str),
        embeddings=emb,
    )
    text_cfg = {
        "model_name": "t5-large",
        "layer_fraction": 0.5,
        "token_aggregation": "mean",
        "embedding_dimension": embedding_dim,
        "word_normalization": "canonical_standard_word",
    }
    (text_dir / "embeddings.json").write_text(
        json.dumps({"signature": text_embedding_signature(text_cfg)}),
        encoding="utf-8",
    )

    # 每个 run 时长 140s（7000 采样点 @50Hz），足以支持 3.0s 窗 + 55s Pre-Roll + 10s min_gap
    total_samples = 7000
    rows: list[dict] = []
    event_counter = 0
    for s_idx in range(1, num_subjects + 1):
        subj = f"sub-{s_idx:02d}"
        subj_dir = meg_dir / subj
        subj_dir.mkdir(parents=True, exist_ok=True)
        for r_idx in range(1, num_runs + 1):
            run = f"run-{r_idx:02d}"
            sig_rel = f"{subj}/{run}.npy"
            sig_path = meg_dir / sig_rel
            sig_arr = rng.standard_normal((channels, total_samples)).astype(np.float32)
            np.save(sig_path, sig_arr)
            sidecar = {
                "channel_names": [f"MEG{c:04d}" for c in range(channels)],
                "source_first_samp": 0,
                "source_sampling_rate_hz": 1000.0,
                "output_sampling_rate_hz": 50.0,
                "output_sample_count": total_samples,
            }
            (subj_dir / f"{run}.json").write_text(
                json.dumps(sidecar), encoding="utf-8"
            )
            rec_id = f"pallier2025|{subj}|{run}"
            mat_id = f"pallier2025|{run}"
            orig_split = "train" if r_idx == 1 else ("val" if r_idx == 2 else "test")
            rec_order = 0
            for sent_i in range(sentences_per_run):
                # 每句间隔 10.5 秒保证同词异地拼接满足 min_gap >= 10s
                sent_base_t = 2.0 + sent_i * 10.5
                # 故意让 run-01 sent-0000 与 run-02 sent-0000 文本完全相同，测试跨 run 文本去重合并
                if sent_i == 0 and r_idx in (1, 2):
                    sent_words = ["mot_00", "mot_01", "mot_02", "mot_03"]
                else:
                    sent_words = [
                        vocab[(r_idx * 7 + sent_i * 3 + w_i) % len(vocab)]
                        for w_i in range(words_per_sentence)
                    ]
                ctx_uid = f"{mat_id}|sent-{sent_i:04d}"
                for w_i, word in enumerate(sent_words):
                    onset = sent_base_t + w_i * 0.45
                    rows.append(
                        {
                            "事件编号": f"ev-{event_counter:06d}",
                            "受试者": subj,
                            "记录编号": rec_id,
                            "材料编号": mat_id,
                            "划分单元": mat_id,
                            "记录内序号": rec_order,
                            "词": word,
                            "标准词": word,
                            "开始时间": onset,
                            "结束时间": onset + 0.35,
                            "上下文编号": ctx_uid,
                            "数据划分": orig_split,
                            "是否可训练": True,
                            "排除原因": "",
                            "会话": "ses-01",
                            "任务": "listen",
                            "运行编号": run,
                            "语料": "littleprince_listen",
                            "原事件行号": rec_order,
                            "词性": "NOUN",
                            "是否内容词": True,
                            "信号相对路径": sig_rel,
                        }
                    )
                    event_counter += 1
                    rec_order += 1

    events_csv = events_dir / "events.csv"
    df = pd.DataFrame(rows)
    validate_event_table(df)
    df.to_csv(events_csv, index=False, encoding="utf-8")
    return events_csv, meg_dir, text_dir / "embeddings.npz"


def test_dascoli_deterministic_splitter_matches_paper_reference():
    splitter = DascoliDeterministicSplitter({"train": 0.8, "val": 0.1, "test": 0.1}, seed=0.0)
    for uid in [
        "0",
        "42",
        "pallier2025|run-01|sent-0000",
        "pallier2025|run-09|sent-0185",
        "sequence_123",
    ]:
        assert splitter(uid) == _reference_dascoli_split(uid, seed=0.0)


def test_derive_dascoli_sequence_split_zero_leakage_and_idempotent(tmp_path: Path):
    events_csv, _, _ = _make_synthetic_pallier_cache(tmp_path, num_subjects=2, num_runs=3)
    raw_df = pd.read_csv(events_csv, keep_default_na=False)
    derived_df, summary = derive_dascoli_sequence_split_table(raw_df)

    # 1. 事件表契约完整且行数不变
    validate_event_table(derived_df)
    assert len(derived_df) == len(raw_df)
    assert summary["cross_split_sentence_text_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }

    # 2. 跨受试者同一上下文编号强制落入同一划分
    assert derived_df.groupby("上下文编号")["数据划分"].nunique().max() == 1

    # 3. run-01 sent-0000 与 run-02 sent-0000 文本完全相同，必须被连通分量合并至同一划分
    r1_s0 = derived_df[derived_df["上下文编号"] == "pallier2025|run-01|sent-0000"]["数据划分"].iloc[0]
    r2_s0 = derived_df[derived_df["上下文编号"] == "pallier2025|run-02|sent-0000"]["数据划分"].iloc[0]
    assert r1_s0 == r2_s0

    # 4. 落盘派生与幂等复用
    out_csv = events_csv.parent / "events_dascoli_80_10_10.csv"
    rep1 = derive_dascoli_event_table_file(
        dataset="pallier2025_full",
        source_event_table=events_csv,
        output_event_table=out_csv,
    )
    assert rep1["status"] == "created"
    assert out_csv.is_file()
    rep2 = derive_dascoli_event_table_file(
        dataset="pallier2025_full",
        source_event_table=events_csv,
        output_event_table=out_csv,
    )
    assert rep2["status"] == "reused"


def test_dual_protocol_yaml_configs_resolve_expected_contracts():
    # 协议 A: PlanB V1 (1.0s, SimpleB2T events.csv)
    cfg_a, _ = build_workflow_config(
        "pallier2025_full",
        config_path="configs/training/siamese_debiased/pallier2025_full_salience_additive_context.yaml",
        seed=0,
    )
    assert cfg_a["workflow"]["stage"] == "context"
    assert cfg_a["dataset"]["window_seconds"] == pytest.approx(1.0)
    assert cfg_a["dataset"]["baseline_seconds"] == pytest.approx(0.5)
    assert cfg_a["dataset"]["clamp"] == pytest.approx(5.0)
    assert cfg_a["model"]["transformer"]["architecture"] == "salience_gated_additive"
    assert cfg_a["model"]["transformer"]["heads"] == 16
    assert cfg_a["model"]["transformer"]["head_dimension"] == 32
    assert cfg_a["model"]["transformer"]["residual_max_norm"] == pytest.approx(0.65)
    assert cfg_a["training"]["freeze_brain_encoder_epochs"] == 30
    assert cfg_a["training"]["early_stop_min_epoch"] == 3
    assert cfg_a["siamese_debiased"]["eta_train"] == pytest.approx(0.50)
    assert cfg_a["siamese_debiased"]["lambda_null"] == pytest.approx(60.0)
    assert cfg_a["siamese_debiased"]["null_space_excess_tolerance"] == pytest.approx(0.0)
    assert cfg_a["training"]["early_stop_metric"] == "vocab250"
    assert cfg_a["cache"]["event_table"].replace("\\", "/").endswith("/events/events.csv")

    # 协议 A / R1: 1.0s 章节划分单窗词编码器 (vocab250 word-macro 早停)
    cfg_r1, _ = build_workflow_config(
        "pallier2025_full",
        config_path="configs/training/pallier2025_full_word_encoder.yaml",
        seed=0,
    )
    assert cfg_r1["workflow"]["stage"] == "word"
    assert cfg_r1["model"]["use_transformer"] is False
    assert cfg_r1["dataset"]["window_seconds"] == pytest.approx(1.0)
    assert cfg_r1["training"]["batch_size"] == 256
    assert cfg_r1["workflow"]["precision"] == "bf16-mixed"
    assert cfg_r1["training"]["early_stop_metric"] == "vocab250"

    # 协议 B / B1: d'Ascoli 原版 3.0s 单窗 BrainModule (bs=128, fp32/TF32, vocab250 word-macro 早停)
    cfg_b1, _ = build_workflow_config(
        "pallier2025_full",
        config_path="configs/training/pallier2025_full_dascoli_word_encoder.yaml",
        seed=0,
    )
    assert cfg_b1["workflow"]["stage"] == "word"
    assert cfg_b1["model"]["use_transformer"] is False
    assert cfg_b1["dataset"]["window_seconds"] == pytest.approx(3.0)
    assert cfg_b1["dataset"]["baseline_seconds"] == pytest.approx(0.5)
    assert cfg_b1["dataset"]["clamp"] == pytest.approx(5.0)
    assert cfg_b1["workflow"]["precision"] == "fp32"
    assert cfg_b1["training"]["precision"] == "fp32"
    assert cfg_b1["training"]["epochs"] == 50
    assert cfg_b1["training"]["batch_size"] == 128
    assert cfg_b1["training"]["learning_rate"] == pytest.approx(1.0e-4)
    assert cfg_b1["training"]["weight_decay"] == pytest.approx(0.0)
    assert cfg_b1["training"]["patience"] == 10
    assert cfg_b1["training"]["early_stop_metric"] == "vocab250"
    assert cfg_b1["cache"]["event_table"].replace("\\", "/").endswith(
        "/events/events_dascoli_80_10_10.csv"
    )

    # 协议 B / B2: d'Ascoli 原版 3.0s 端到端不冻结 16L Transformer
    cfg_b2, _ = build_workflow_config(
        "pallier2025_full",
        config_path="configs/training/pallier2025_full_dascoli_context_transformer.yaml",
        seed=0,
        from_scratch=True,
    )
    assert cfg_b2["workflow"]["stage"] == "context"
    assert cfg_b2["model"]["use_transformer"] is True
    assert cfg_b2["model"]["transformer"]["depth"] == 16
    assert cfg_b2["model"]["transformer"]["heads"] == 16
    assert cfg_b2["dataset"]["window_seconds"] == pytest.approx(3.0)
    assert cfg_b2["training"]["from_scratch"] is True
    assert cfg_b2["training"]["freeze_brain_encoder_epochs"] == 0
    assert cfg_b2["training"]["epochs"] == 50
    assert cfg_b2["training"]["batch_size"] == 128
    assert cfg_b2["training"]["learning_rate"] == pytest.approx(1.0e-4)
    assert cfg_b2["training"]["patience"] == 10
    assert cfg_b2["cache"]["event_table"].replace("\\", "/").endswith(
        "/events/events_dascoli_80_10_10.csv"
    )

    # 协议 B / B4: 冻结 B1 + PlanB V1 (3.0s, 80/10/10)
    cfg_b4, _ = build_workflow_config(
        "pallier2025_full",
        config_path="configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_context.yaml",
        seed=0,
    )
    assert cfg_b4["workflow"]["stage"] == "context"
    assert cfg_b4["dataset"]["window_seconds"] == pytest.approx(3.0)
    assert cfg_b4["model"]["transformer"]["architecture"] == "salience_gated_additive"
    assert cfg_b4["training"]["freeze_brain_encoder_epochs"] == 30
    assert cfg_b4["training"]["early_stop_metric"] == "vocab250"
    assert cfg_b4["siamese_debiased"]["lambda_null"] == pytest.approx(60.0)
    assert cfg_b4["cache"]["event_table"].replace("\\", "/").endswith(
        "/events/events_dascoli_80_10_10.csv"
    )


def test_dascoli_comparison_evaluator_end_to_end(tmp_path: Path, monkeypatch):
    events_csv, meg_dir, emb_path = _make_synthetic_pallier_cache(
        tmp_path,
        num_subjects=2,
        num_runs=3,
        sentences_per_run=12,
        words_per_sentence=4,
        channels=8,
        embedding_dim=1024,
    )
    dascoli_csv = events_csv.parent / "events_dascoli_80_10_10.csv"
    derive_dascoli_event_table_file(
        dataset="pallier2025_full",
        source_event_table=events_csv,
        output_event_table=dascoli_csv,
    )
    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(tmp_path))

    # 构造两个最小检查点：B1 (DilatedConvEncoder 单窗) 与 B4 (SalienceGatedAdditive 整句)
    test_df = pd.read_csv(dascoli_csv, keep_default_na=False)
    test_df["是否可训练"] = test_df["是否可训练"].astype(bool)
    ds_cfg = {
        "window_seconds": 3.0,
        "window_start_offset_seconds": 0.0,
        "baseline_seconds": 0.5,
        "clamp": 5.0,
        "expected_meg_channel_count": 8,
        "event_table_path": str(dascoli_csv),
    }
    text_cfg = {
        "model_name": "t5-large",
        "layer_fraction": 0.5,
        "token_aggregation": "mean",
        "embedding_dimension": 1024,
        "word_normalization": "canonical_standard_word",
    }
    probe_ds = WordWindowDataset(
        test_df[test_df["数据划分"] == "test"].reset_index(drop=True),
        ds_cfg,
        meg_dir,
        emb_path,
        text_cfg,
    )

    conv_cfg = {
        "merger_channels": 8,
        "merger_position_dimension": 8,
        "merger_per_subject": True,
        "merger_dropout": 0.0,
        "initial_linear": 16,
        "hidden": 16,
        "depth": 2,
        "kernel_size": 3,
        "dilation_growth": 2,
        "dilation_period": 2,
        "dropout_input": 0.0,
        "convolution_dropout": 0.0,
        "batch_norm": True,
        "gelu": True,
        "skip": True,
        "glu_every": 2,
        "glu_context": 1,
        "temporal_attention_hidden": 16,
    }
    model_cfg_b1 = {
        "embedding_dimension": 1024,
        "use_transformer": False,
        "context_mode": "grouped",
        "conv": conv_cfg,
    }
    model_cfg_b4 = {
        "embedding_dimension": 1024,
        "use_transformer": True,
        "context_mode": "grouped",
        "conv": conv_cfg,
        "transformer": {
            "architecture": "salience_gated_additive",
            "heads": 4,
            "head_dimension": 8,
            "max_relative_distance": 8,
            "residual_max_norm": 0.65,
            "attention_dropout": 0.0,
        },
    }

    ckpt_b1 = tmp_path / "b1.ckpt"
    ckpt_b4_noshift = tmp_path / "b4_noshift.ckpt"
    ckpt_b4 = tmp_path / "b4.ckpt"
    for ckpt_path, m_cfg in (
        (ckpt_b1, model_cfg_b1),
        (ckpt_b4_noshift, model_cfg_b4),
        (ckpt_b4, model_cfg_b4),
    ):
        model = build_brain_embedding_model(
            probe_ds.channel_count, probe_ds.channel_positions, 2, m_cfg
        )
        torch.save(
            {
                "epoch": 5,
                "model_config": m_cfg,
                "model_state": model.state_dict(),
                "subject_ids": ["sub-01", "sub-02"],
                "window_seconds": 3.0,
                "window_start_offset_seconds": 0.0,
                "baseline_seconds": 0.5,
                "clamp": 5.0,
                "config": {
                    "dataset": ds_cfg,
                    "model": m_cfg,
                    "text_embedding": text_cfg,
                },
            },
            ckpt_path,
        )

    report = run_dascoli_comparison_evaluation(
        dataset="pallier2025_full",
        event_table=dascoli_csv,
        protocol_name="unit_test_dascoli_3s",
        model_specs=[
            ("B1_BrainModule", ckpt_b1),
            ("B4_V1_NoShift", ckpt_b4_noshift),
            ("B4_OursV1_Ch2", ckpt_b4),
        ],
        split="test",
        seed=0,
        vocab_sizes=(250, 50),
        shift_seconds=(-10.0, -20.0),
        preroll_seconds=35.0,
        min_gap_seconds=10.0,
        eval_batch_size=32,
        precision="fp32",
        require_cache=False,
    )

    assert report["window_seconds"] == pytest.approx(3.0)
    assert len(report["summary_table"]) == 3
    assert set(report["vocabularies"].keys()) == {"V250", "V50"}
    for row in report["summary_table"]:
        for prefix in ("v250", "v50"):
            assert 0.0 <= row[f"{prefix}_clean_top10"] <= 1.0
            assert 0.0 <= row[f"{prefix}_shifted_top10"] <= 1.0
            assert row[f"{prefix}_net_top10"] == pytest.approx(
                row[f"{prefix}_clean_top10"] - row[f"{prefix}_shifted_top10"]
            )
            assert 0.0 <= row[f"{prefix}_spsw_top10"] <= 1.0

    # 首个模型自身相对差值为 0，且分被试均值/SEM 与配对检验、两两消融、分离式 test-freq 审计均齐备
    assert report["summary_table"][0]["v250_clean_top10_delta_vs_first"] == pytest.approx(0.0)
    assert "v250_clean_subj_mean_top10" in report["summary_table"][0]
    assert "v250_clean_subj_sem_top10" in report["summary_table"][0]
    assert "v250_net_subj_mean_top10" in report["summary_table"][0]
    assert "v250_spsw_subj_mean_top10" in report["summary_table"][0]

    b1_clean_ps = report["models"]["B1_BrainModule"]["horizons"]["default"]["clean"]["V250"]["per_subject"]
    assert b1_clean_ps["subject_count"] == 2
    assert set(b1_clean_ps["by_subject"].keys()) == {"sub-01", "sub-02"}

    paired = report["paired_subject_tests_vs_first"]
    assert set(paired.keys()) == {"B4_V1_NoShift", "B4_OursV1_Ch2"}
    v250_paired = paired["B4_OursV1_Ch2"]["V250"]
    assert v250_paired["baseline_model"] == "B1_BrainModule"
    assert v250_paired["clean_macro_top10"]["total_subjects"] == 2
    assert 0.0 <= v250_paired["clean_macro_top10"]["p_value_two_sided"] <= 1.0
    assert v250_paired["net_macro_top10"]["total_subjects"] == 2
    assert v250_paired["spsw_macro_top10"]["total_subjects"] == 2

    pairwise = report["paired_subject_tests_pairwise"]
    ablation_key = "B4_OursV1_Ch2 vs B4_V1_NoShift"
    assert ablation_key in pairwise
    assert pairwise[ablation_key]["target_model"] == "B4_OursV1_Ch2"
    assert pairwise[ablation_key]["baseline_model"] == "B4_V1_NoShift"
    assert pairwise[ablation_key]["metrics"]["V250"]["clean_macro_top10"]["total_subjects"] == 2
    assert pairwise[ablation_key]["metrics"]["V250"]["net_macro_top10"]["total_subjects"] == 2
    assert pairwise[ablation_key]["metrics"]["V250"]["spsw_macro_top10"]["total_subjects"] == 2

    audit_tf = report["audit_test_freq_vocab"]
    assert audit_tf is not None
    assert audit_tf["metadata"]["source"] == "eval_split_frequency_audit_only_not_for_primary_table"
    assert len(audit_tf["summary_rows"]) == 3

    rendered = format_dascoli_comparison_table(report)
    assert "V250_Cln10" in rendered and "V50_SpSW10" in rendered
    assert "B1_BrainModule" in rendered and "B4_V1_NoShift" in rendered and "B4_OursV1_Ch2" in rendered
    assert "Per-Subject Paired Wilcoxon vs First Model" in rendered
    assert "Per-Subject Paired Wilcoxon (Pairwise Ablations)" in rendered
    assert ablation_key in rendered
    assert "Audit-Only Test-Freq" in rendered

    # 关闭 test-freq 审计后应返回 None，主表不受影响
    report_no_audit = run_dascoli_comparison_evaluation(
        dataset="pallier2025_full",
        event_table=dascoli_csv,
        protocol_name="unit_test_dascoli_3s_no_audit",
        model_specs=[("B1_BrainModule", ckpt_b1)],
        split="test",
        seed=0,
        vocab_sizes=(250, 50),
        shift_seconds=(-10.0,),
        preroll_seconds=35.0,
        min_gap_seconds=10.0,
        eval_batch_size=32,
        precision="fp32",
        include_test_freq_vocab_audit=False,
        require_cache=False,
    )
    assert report_no_audit["audit_test_freq_vocab"] is None


def test_open_derived_signal_lru_cache_covers_full_58_subjects():
    from braindecoding.data.word_window_dataset import open_derived_signal

    assert open_derived_signal.cache_info().maxsize >= 522


def test_resolve_subject_subset_allows_fallback_during_multibatch_cache(
    tmp_path: Path, monkeypatch
):
    from braindecoding.training.workflow_runner import resolve_subject_subset

    _make_synthetic_pallier_cache(tmp_path, num_subjects=2, num_runs=3)
    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(tmp_path))

    # 训练/评估模式下严格受限于当前 events.csv 的 2 名被试
    with pytest.raises(ValueError):
        resolve_subject_subset(
            "pallier2025_full", subjects="sub-16,sub-17", allow_fallback_subjects=False
        )

    # 缓存物化模式下允许分批请求尚未写入 events.csv 的被试及全量 58 被试
    batch2 = resolve_subject_subset(
        "pallier2025_full", subjects="sub-16,sub-17", allow_fallback_subjects=True
    )
    assert batch2["subjects"] == ["sub-16", "sub-17"]

    full_spec = resolve_subject_subset(
        "pallier2025_full", subjects="all", allow_fallback_subjects=True
    )
    assert full_spec["subject_count"] == 58
    assert full_spec["subset_tag"] == "all-n58"


def test_cli_cache_parses_repeatable_exclude_run_keys_and_bad_run_constants():
    from braindecoding.cli import build_parser
    from braindecoding.data.pnpl_dataset_adapter import PALLIER2025_DASCOLI_BAD_RUN_KEYS

    assert len(PALLIER2025_DASCOLI_BAD_RUN_KEYS) == 5
    assert ("21", "01", "listen", "08") in PALLIER2025_DASCOLI_BAD_RUN_KEYS
    assert ("23", "01", "listen", "01") in PALLIER2025_DASCOLI_BAD_RUN_KEYS
    assert ("23", "01", "listen", "04") in PALLIER2025_DASCOLI_BAD_RUN_KEYS

    args = build_parser().parse_args(
        [
            "cache",
            "--dataset",
            "pallier2025_full",
            "--exclude-run-key",
            "21,01,listen,08",
            "--exclude-run-key",
            "23,01,listen,01",
        ]
    )
    assert args.exclude_run_key == ["21,01,listen,08", "23,01,listen,01"]

    from braindecoding.evaluation.dascoli_comparison_evaluation import (
        build_parser as build_eval_parser,
    )

    eval_args = build_eval_parser().parse_args(
        [
            "--model",
            "B1=dummy.ckpt",
            "--shift-seconds",
            "-10,-20,-30,-40",
        ]
    )
    assert eval_args.shift_seconds == "-10,-20,-30,-40"


def test_pallier_fast_direct_reuses_npy_with_metadata_only_prefetch(
    tmp_path: Path, monkeypatch
):
    from braindecoding.data import pnpl_dataset_adapter as adapter
    from braindecoding.data.derived_cache import sha256_file

    pnpl_root = tmp_path / "raw_pnpl"
    out_root = tmp_path / "derived_pallier"
    meg_dir = out_root / "signals" / "meg_50hz" / "sub-01"
    meg_dir.mkdir(parents=True, exist_ok=True)

    # 预先写入匹配哈希的 50Hz .npy + sidecar（模拟从旧 n10 归档或云盘断点恢复，本地无 events.tsv 与 FIF）
    stem = adapter.recording_signal_stem("pallier2025_full", ("01", "01", "listen", "01"))
    arr = np.zeros((4, 500), dtype=np.float32)
    npy_path = meg_dir / f"{stem}.npy"
    np.save(npy_path, arr)
    sidecar = {
        "source_first_samp": 0,
        "source_sampling_rate_hz": 1000.0,
        "output_sampling_rate_hz": 50.0,
        "output_sample_count": 500,
        "channel_count": 4,
        "channel_names": [f"MEG{i:04d}" for i in range(4)],
        "channel_types": ["mag"] * 4,
        "channel_names_sha256": "dummy",
        "sensor_xyz": None,
        "shape": [4, 500],
        "dtype": "float32",
        "output_sha256": sha256_file(npy_path),
        "signal_relpath": f"sub-01/{stem}.npy",
        "preprocessing": {
            "filter_low_hz": adapter.FILTER_LOW_HZ,
            "filter_high_hz": adapter.FILTER_HIGH_HZ,
            "scaler": "RobustScaler",
            "pnpl_standardize": False,
        },
    }
    (meg_dir / f"{stem}.json").write_text(json.dumps(sidecar), encoding="utf-8")

    prefetch_calls: list[tuple[list[tuple[str, str, str, str]], bool]] = []

    def _fake_prefetch(root: Path, run_keys, *, include_raw_fif: bool = True):
        prefetch_calls.append((list(run_keys), bool(include_raw_fif)))
        for rk in run_keys:
            _, ev_path, _ = adapter._pallier_local_bids_paths(root, rk)
            ev_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "onset": [1.0, 2.0, 3.0],
                    "duration": [0.3, 0.3, 0.3],
                    "trial_type": ["word", "word", "word"],
                    "stimulus": ["le", "petit", "prince"],
                    "sequence_id": [0, 0, 0],
                }
            ).to_csv(ev_path, sep="\t", index=False)

    def _forbid_open_pnpl(*args, **kwargs):
        raise AssertionError("复用已有 .npy 时绝不应回退至 open_pnpl_dataset 联网下载")

    monkeypatch.setattr(adapter, "_prefetch_pallier_subject_from_openneuro", _fake_prefetch)
    monkeypatch.setattr(adapter, "open_pnpl_dataset", _forbid_open_pnpl)

    report = adapter.materialize_pnpl_dataset(
        "pallier2025_full",
        pnpl_root,
        out_root,
        subjects=["sub-01"],
        runs=["01"],
        download=True,
        cleanup_raw=True,
        show_progress=False,
    )

    assert prefetch_calls == [([("01", "01", "listen", "01")], False)]
    assert report["reused_recordings"] == 1
    assert report["materialized_recordings"] == 0
    assert (out_root / "events" / "events.csv").is_file()


def test_cache_archive_unpack_switches_archives_without_false_fast_skip(tmp_path: Path):
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "cache_archive.py"
    spec = importlib.util.spec_from_file_location("cache_archive_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src_n10 = tmp_path / "src_n10"
    (src_n10 / "pallier2025_full" / "events").mkdir(parents=True)
    (src_n10 / "pallier2025_full" / "events" / "events.csv").write_text("a\n1\n", encoding="utf-8")

    src_n58 = tmp_path / "src_n58"
    (src_n58 / "pallier2025_full" / "events").mkdir(parents=True)
    (src_n58 / "pallier2025_full" / "events" / "events.csv").write_text("a\n1\n2\n3\n", encoding="utf-8")
    (src_n58 / "pallier2025_full" / "signals").mkdir(parents=True)
    (src_n58 / "pallier2025_full" / "signals" / "sub58.npy").write_bytes(b"1234567890")

    tar_n10 = tmp_path / "features_pallier2025_full.tar"
    tar_n58 = tmp_path / "features_pallier2025_full_n58.tar"
    mod.pack_cache(cache_dir=src_n10, archive=tar_n10, modality="pallier2025_full", show_progress=False)
    mod.pack_cache(cache_dir=src_n58, archive=tar_n58, modality="pallier2025_full", show_progress=False)

    dest = tmp_path / "local_cache"
    rep1 = mod.unpack_cache(
        archive=tar_n10, cache_dir=dest, modality="pallier2025_full", skip_existing=True, show_progress=False
    )
    assert rep1["extracted_files"] >= 2

    # 切换解包 n58 归档时，不能因旧 _archive_manifest.json 误跳过
    rep2 = mod.unpack_cache(
        archive=tar_n58, cache_dir=dest, modality="pallier2025_full", skip_existing=True, show_progress=False
    )
    assert rep2["extracted_files"] >= 2
    assert (dest / "pallier2025_full" / "signals" / "sub58.npy").is_file()

    # 再次解包同一 n58 归档应命中秒级 fast skip
    rep3 = mod.unpack_cache(
        archive=tar_n58, cache_dir=dest, modality="pallier2025_full", skip_existing=True, show_progress=False
    )
    assert rep3["extracted_files"] == 0
    assert rep3["skipped_files"] >= 3


def test_cli_no_siamese_debiased_disables_shifted_branch_while_keeping_preextract():
    from braindecoding.cli import build_parser

    parser = build_parser()
    args_default = parser.parse_args(
        [
            "train",
            "--config",
            "configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_context.yaml",
        ]
    )
    assert args_default.siamese_debiased is None

    args_off = parser.parse_args(
        [
            "train",
            "--config",
            "configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_context.yaml",
            "--no-siamese-debiased",
        ]
    )
    assert args_off.siamese_debiased is False

    args_on = parser.parse_args(
        [
            "train",
            "--config",
            "configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_context.yaml",
            "--siamese-debiased",
        ]
    )
    assert args_on.siamese_debiased is True

    for cfg_path in (
        "configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_context.yaml",
        "configs/training/siamese_debiased/pallier2025_full_salience_additive_context.yaml",
    ):
        cfg_noshift, _ = build_workflow_config(
            "pallier2025_full",
            config_path=cfg_path,
            seed=0,
            siamese_debiased=False,
        )
        assert cfg_noshift["siamese_debiased"]["enabled"] is False
        assert cfg_noshift["siamese_debiased"]["preextract_frozen_cnn"] is True
        assert cfg_noshift["model"]["transformer"]["architecture"] == "salience_gated_additive"
        assert cfg_noshift["training"]["freeze_brain_encoder_epochs"] >= cfg_noshift["training"]["epochs"]


def test_train_pallier_notebook_stage_e_contracts():
    nb_path = Path(__file__).resolve().parents[2] / "scripts" / "colab" / "train_pallier.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells_by_id = {c.get("id"): c for c in nb["cells"]}
    expected_ids = [
        "pal-stage-e-md",
        "pal-e1-cache-n58-resumable",
        "pal-e2-gpu-unpack-split",
        "pal-e3-train-protocol-b-n58",
        "pal-e4-train-protocol-a-n58",
        "pal-e5-eval-all-n58",
    ]
    for cid in expected_ids:
        assert cid in cells_by_id, f"缺少 Stage E cell: {cid}"

    # Stage E 内部顺序必须严格递增，统一评估单元格位于 Stage E 末尾
    stage_e_indices = [
        idx for idx, c in enumerate(nb["cells"]) if c.get("id") in set(expected_ids)
    ]
    assert [nb["cells"][i].get("id") for i in stage_e_indices] == expected_ids

    for cid in expected_ids[1:]:
        src = "".join(cells_by_id[cid]["source"])
        assert src.startswith("%%shell\n")
        assert "PYTHONUNBUFFERED=1" in src
        assert "all-n10" not in src

    e1_src = "".join(cells_by_id["pal-e1-cache-n58-resumable"]["source"])
    for bad in ("21,01,listen,08", "23,01,listen,01", "23,01,listen,02", "23,01,listen,03", "23,01,listen,04"):
        assert bad in e1_src
    assert "features_pallier2025_full_n58.tar" in e1_src
    assert "_staging_pallier_n58" in e1_src

    e2_src = "".join(cells_by_id["pal-e2-gpu-unpack-split"]["source"])
    for token in (
        "derive_dascoli_split.py",
        "--extra-info-dir",
        "--download-extra-info",
        "--update-source-events",
    ):
        assert token in e2_src

    e3_src = "".join(cells_by_id["pal-e3-train-protocol-b-n58"]["source"])
    assert "proto_b_dascoli_b4_v1_noshift" in e3_src
    assert "--no-siamese-debiased" in e3_src
    assert "bs=128" in e3_src
    assert "fp32" in e3_src
    assert "vocab250[word_macro]" in e3_src
    assert "evaluate_dascoli_comparison.py" not in e3_src
    assert "BRAINDECODING_RESULTS_DIR=/content/drive/MyDrive/BrainDecoding_v2/runs" in e3_src

    e4_src = "".join(cells_by_id["pal-e4-train-protocol-a-n58"]["source"])
    assert "proto_a_v1_noshift" in e4_src
    assert "--no-siamese-debiased" in e4_src
    assert "vocab250[word_macro]" in e4_src
    assert "evaluate_dascoli_comparison.py" not in e4_src
    assert "BRAINDECODING_RESULTS_DIR=/content/drive/MyDrive/BrainDecoding_v2/runs" in e4_src

    e5_src = "".join(cells_by_id["pal-e5-eval-all-n58"]["source"])
    for token in (
        "evaluate_dascoli_comparison.py",
        "B1_BrainModule",
        "B4_V1_NoShift",
        "B4_OursV1_Ch2",
        "R1_WordOnly",
        "A_V1_NoShift",
        "A_OursV1_Ch2",
        "pallier2025_n58_protocol_b_dascoli_compare_seed0.json",
        "pallier2025_n58_protocol_a_dascoli_compare_seed0.json",
    ):
        assert token in e5_src


def test_stage1_loader_group_column_prevents_multi_subject_sentence_collapse():
    from braindecoding.data.word_window_dataset import RUNTIME_CONTEXT_COLUMN
    from braindecoding.training.meg_word_task import loader_group_column
    from braindecoding.training.word_encoder_training import SentenceBatchSampler

    for rel_cfg in (
        "configs/training/pallier2025_full_dascoli_word_encoder.yaml",
        "configs/training/pallier2025_full_word_encoder.yaml",
    ):
        cfg, _ = build_workflow_config("pallier2025_full", config_path=rel_cfg, seed=0)
        assert cfg["model"]["use_transformer"] is False
        assert loader_group_column(cfg) == RUNTIME_CONTEXT_COLUMN

    # 模拟 20 名被试听同一 40 句（每句 10 个独特词），验证录音级 runtime_context_uid 消除批内唯一词坍缩
    n_subjects = 20
    n_sentences = 40
    words_per_sentence = 10
    words = []
    shared_sent_ids = []
    runtime_ctx_ids = []
    for s_idx in range(n_subjects):
        rec = f"sub-{s_idx + 1:02d}/run-01"
        for sent_idx in range(n_sentences):
            sent_uid = f"pallier2025|run-01|sent-{sent_idx:04d}"
            rt_uid = f"{rec}::{sent_uid}"
            for w_idx in range(words_per_sentence):
                words.append(f"w_{sent_idx:02d}_{w_idx:02d}")
                shared_sent_ids.append(sent_uid)
                runtime_ctx_ids.append(rt_uid)

    sampler_old = SentenceBatchSampler(shared_sent_ids, batch_size=128, shuffle=True, seed=0)
    sampler_new = SentenceBatchSampler(runtime_ctx_ids, batch_size=128, shuffle=True, seed=0)
    mean_uniq_old = float(np.mean([len({words[i] for i in b}) for b in sampler_old]))
    mean_uniq_new = float(np.mean([len({words[i] for i in b}) for b in sampler_new]))
    # 旧分组把 20 名被试的同一 10 词句打包进一个 200 样本批，唯一词仅 10 个
    assert mean_uniq_old == pytest.approx(float(words_per_sentence))
    # 录音级分组按 (recording, sentence) 打包，每批混合 ~12 条不同录音的不同句子，唯一词显著提升
    assert mean_uniq_new > 80.0


def test_pallier_extra_info_sequence_alignment_and_inplace_repair(tmp_path: Path):
    from braindecoding.data.derived_cache import (
        event_manifest_path,
        sha256_file,
        stable_sha256,
        validate_event_product,
    )

    events_dir = tmp_path / "pallier2025_full" / "events"
    extra_dir = tmp_path / "extra_info"
    events_dir.mkdir(parents=True, exist_ok=True)
    extra_dir.mkdir(parents=True, exist_ok=True)

    # 构造 20 句 x 5 词 = 100 词官方 extra_info.tsv
    extra_rows = []
    base_words: list[str] = []
    for sent_id in range(20):
        for pos in range(5):
            w = f"mot_{sent_id:02d}_{pos}"
            base_words.append(w)
            extra_rows.append(
                {
                    "word": w,
                    "sequence_id": sent_id,
                    "pos": "NOUN" if pos % 2 == 0 else "DET",
                    "content_word": pos % 2 == 0,
                }
            )
    pd.DataFrame(extra_rows).to_csv(
        extra_dir / "task-listen_run-01_extra_info.tsv",
        sep="\t",
        index=False,
        encoding="utf-8",
    )

    # 3 名被试：sub-01 精确匹配；sub-02 缺 2 词且材料编号被指纹改写；sub-03 严重失配 (<95%)
    subject_specs = [
        ("sub-01", "pallier2025|run-01", base_words),
        (
            "sub-02",
            "pallier2025_full|sub-02/run-01|material",
            [w for idx, w in enumerate(base_words) if idx not in (12, 67)],
        ),
        ("sub-03", "pallier2025_full|sub-03/run-01|material", [f"noise_{i:03d}" for i in range(100)]),
    ]
    rows = []
    eid = 0
    for subj, mat_id, w_list in subject_specs:
        rec = f"pallier2025_full|{subj}/run-01"
        for idx, w in enumerate(w_list):
            rows.append(
                {
                    "事件编号": f"ev-{eid:06d}",
                    "数据集": "pallier2025_full",
                    "受试者": subj,
                    "会话": "ses-01",
                    "运行编号": "run-01",
                    "记录编号": rec,
                    "记录内序号": idx,
                    "材料编号": mat_id,
                    "上下文编号": f"{mat_id}|sent-0000",
                    "划分单元": "pallier2025|run-01",
                    "数据划分": "train",
                    "词": w,
                    "标准词": w,
                    "开始时间": float(idx * 0.5),
                    "结束时间": float(idx * 0.5 + 0.3),
                    "词性": "UNKNOWN",
                    "是否内容词": True,
                    "是否可训练": True,
                    "排除原因": "",
                    "信号相对路径": f"{subj}/run-01.npy",
                }
            )
            eid += 1

    src_csv = events_dir / "events.csv"
    pd.DataFrame(rows).to_csv(src_csv, index=False, encoding="utf-8", lineterminator="\n")
    # 写入配套 events.manifest.json 以验证原地更新同步维护 manifest 摘要一致性
    src_manifest_file = event_manifest_path(src_csv)
    init_manifest = {
        "schema_version": 1,
        "dataset": "pallier2025_full",
        "event_table": src_csv.name,
        "event_table_sha256": sha256_file(src_csv),
        "audit": {},
    }
    init_manifest["manifest_sha256"] = stable_sha256(init_manifest)
    src_manifest_file.write_text(json.dumps(init_manifest), encoding="utf-8")

    # 先无 extra_info 派生（模拟旧流程），再传入 extra_info_dir + update_source_event_table=True 触发原地修复
    out_csv = events_dir / "events_dascoli_80_10_10.csv"
    res_old = derive_dascoli_event_table_file(
        dataset="pallier2025_full",
        source_event_table=src_csv,
        output_event_table=out_csv,
    )
    assert res_old["status"] == "created"

    res_repaired = derive_dascoli_event_table_file(
        dataset="pallier2025_full",
        source_event_table=src_csv,
        output_event_table=out_csv,
        extra_info_dir=extra_dir,
        update_source_event_table=True,
    )
    assert res_repaired["status"] == "created"
    assert res_repaired["source_event_table_updated"] is True
    audit = res_repaired["extra_info_repair"]
    assert audit["recordings_exact"] == 1
    assert audit["recordings_sequence_aligned"] == 1
    assert audit["recordings_unaligned_fallback"] == 1
    assert audit["changed_rows"] > 0

    # events.manifest.json 摘要已同步更新，validate_event_product 必须通过
    validated_manifest = validate_event_product(src_csv)
    assert validated_manifest["event_table_sha256"] == sha256_file(src_csv)

    # 验证 sub-01 与 sub-02 共享相同官方 sent-XXXX 且同句落入同一划分，sub-03 严格隔离前缀
    repaired_df = pd.read_csv(out_csv, keep_default_na=False)
    validate_event_table(repaired_df)
    sub1_ctx = set(repaired_df.loc[repaired_df["受试者"] == "sub-01", "上下文编号"])
    sub2_ctx = set(repaired_df.loc[repaired_df["受试者"] == "sub-02", "上下文编号"])
    sub3_ctx = set(repaired_df.loc[repaired_df["受试者"] == "sub-03", "上下文编号"])
    assert len(sub1_ctx) == 20
    assert sub1_ctx == sub2_ctx
    assert all("|sent-" in c for c in sub1_ctx)
    assert all("|unaligned-sub-03-" in c for c in sub3_ctx)
    assert sub1_ctx.isdisjoint(sub3_ctx)
    # 同一句在 sub-01 与 sub-02 中划分完全一致
    for ctx_id in sub1_ctx:
        splits = set(repaired_df.loc[repaired_df["上下文编号"] == ctx_id, "数据划分"])
        assert len(splits) == 1

    # 同签名再次调用必须命中幂等复用
    res_reuse = derive_dascoli_event_table_file(
        dataset="pallier2025_full",
        source_event_table=src_csv,
        output_event_table=out_csv,
        extra_info_dir=extra_dir,
        update_source_event_table=True,
    )
    assert res_reuse["status"] == "reused"


def test_vocab250_word_macro_and_full_vocab_subject_macro_early_stop_contracts():
    from types import SimpleNamespace

    from braindecoding.evaluation.word_retrieval_metrics import (
        _build_enriched_full_vocabulary_metrics,
        _build_enriched_vocab250_metrics,
    )
    from braindecoding.training.workflow_runner import _resolve_early_stop_target

    assert _resolve_early_stop_target("vocab250") == ("vocab250", "vocab250[word_macro]")
    assert _resolve_early_stop_target("v250_macro") == ("vocab250", "vocab250[word_macro]")
    assert _resolve_early_stop_target("full_vocab") == (
        "full_vocab",
        "full_vocab[subject_macro]",
    )
    assert _resolve_early_stop_target("legacy50") == ("legacy50", "legacy50")
    assert _resolve_early_stop_target(None, siamese_enabled=True) == (
        "full_vocab",
        "full_vocab[subject_macro]",
    )
    assert _resolve_early_stop_target(None, siamese_enabled=False) == (
        "legacy50",
        "legacy50",
    )

    # 构造高频词偏置 + 词表外单句长尾词场景：
    # vocab250_bank 含 60 个词（v_00..v_59）；词0占20次查询全命中(rank=1)，词1..4各占1次查询全未命中(rank>50)
    # 另加 1 个不在 vocab250_bank 内的长尾生僻词 tail_rare（全词表内包含但在 vocab250 查询中被过滤）
    dim = 8
    vocab250_words = [f"v_{i:02d}" for i in range(60)]
    full_vocab_words = vocab250_words + ["tail_rare"]
    vocab_emb = np.zeros((len(full_vocab_words), dim), dtype=np.float32)
    vocab_emb[0, 0] = 1.0
    for i in range(1, len(vocab250_words)):
        angle = 0.05 * i
        vocab_emb[i, 1] = float(np.cos(angle))
        vocab_emb[i, 2] = float(np.sin(angle))
    vocab_emb[-1, 3] = 1.0  # tail_rare 正交于所有 v_00..v_59

    query_words = ["v_00"] * 20 + ["v_01", "v_02", "v_03", "v_04", "tail_rare"]
    preds = np.zeros((len(query_words), dim), dtype=np.float32)
    preds[:20, 0] = 1.0
    preds[20:24, 1] = -1.0  # v_01..v_04 排在 v_32..v_59 之后 (rank > 50)
    preds[24, 3] = 1.0  # tail_rare 在全词表里精确命中 (rank = 1)，但不应混入 vocab250
    event_ids = [f"ev-{i:04d}" for i in range(len(query_words))]
    subjects = ["sub-01"] * len(query_words)

    strict_encoded = {
        "words": query_words,
        "event_ids": event_ids,
        "revision_predictions": {0: torch.from_numpy(preds)},
        "revision_availability_masks": {0: torch.ones(len(query_words), dtype=torch.bool)},
    }
    eval_ds = SimpleNamespace(
        embedding_map={w: vocab_emb[idx] for idx, w in enumerate(full_vocab_words)},
        table=pd.DataFrame({"event_id": event_ids, "subject_id": subjects}),
    )

    # 1. vocab250 严格保留固定 60 词候选库，排除 tail_rare 查询，且 selection_score 为 Word-Balanced Macro Top-10 (1/5=0.20)
    v250 = _build_enriched_vocab250_metrics(strict_encoded, eval_ds, vocab250_words)
    assert v250["selection_metric"] == "vocab250_word_macro_top10"
    assert v250["candidate_count"] == 60
    assert v250["covered_query_count"] == 24
    assert v250["selection_score"] == pytest.approx(0.20, abs=1e-6)
    assert v250["word_macro_selection_score"] == pytest.approx(0.20, abs=1e-6)
    assert v250["micro_selection_score"] == pytest.approx(20.0 / 24.0, abs=1e-6)
    assert v250["horizons"]["0"]["observed_word_count"] == 5

    # 2. full_vocabulary 恢复为分被试等权微平均 Top-10 ((20+1)/25=0.84)，同时保留 word_macro (2/6=0.3333) 供观测审计
    fv = _build_enriched_full_vocabulary_metrics(
        strict_encoded,
        eval_ds,
        full_vocab_words,
    )
    assert fv["selection_metric"] == "full_vocab_subject_macro_top10"
    assert fv["selection_score"] == pytest.approx(21.0 / 25.0, abs=1e-6)
    assert fv["subject_macro_selection_score"] == pytest.approx(21.0 / 25.0, abs=1e-6)
    assert fv["word_macro_selection_score"] == pytest.approx(2.0 / 6.0, abs=1e-6)
    h0 = fv["horizons"]["0"]
    assert h0["word_macro_top10"] == pytest.approx(2.0 / 6.0, abs=1e-6)
    assert h0["subject_macro_top10"] == pytest.approx(21.0 / 25.0, abs=1e-6)


def test_libribrain100_protocol_b_configs_match_primary_contract():
    from braindecoding.training.debiased_losses import resolve_siamese_debiased_config

    b1_cfg, _ = build_workflow_config(
        "libribrain100",
        config_path="configs/training/libribrain100_dascoli_word_encoder.yaml",
        seed=0,
    )
    assert b1_cfg["workflow"]["stage"] == "word"
    assert b1_cfg["dataset"]["id"] == "libribrain100"
    assert b1_cfg["dataset"]["split_policy"] == "dascoli_sequence_hash"
    assert float(b1_cfg["dataset"]["window_seconds"]) == pytest.approx(3.0)
    assert float(b1_cfg["dataset"]["baseline_seconds"]) == pytest.approx(0.5)
    assert float(b1_cfg["dataset"]["clamp"]) == pytest.approx(5.0)
    assert str(b1_cfg["cache"]["event_table"]).replace("\\", "/").endswith(
        "libribrain100/events/events_dascoli_80_10_10.csv"
    )
    assert b1_cfg["model"]["use_transformer"] is False
    assert b1_cfg["workflow"]["precision"] == "fp32"
    assert b1_cfg["training"]["precision"] == "fp32"
    assert b1_cfg["training"]["amp"] is False
    assert int(b1_cfg["training"]["batch_size"]) == 128
    assert float(b1_cfg["training"]["learning_rate"]) == pytest.approx(1e-4)
    assert float(b1_cfg["training"]["weight_decay"]) == pytest.approx(0.0)
    assert int(b1_cfg["training"]["epochs"]) == 50
    assert int(b1_cfg["training"]["patience"]) == 10
    assert b1_cfg["training"]["early_stop_metric"] == "vocab250"

    b4_cfg, _ = build_workflow_config(
        "libribrain100",
        config_path="configs/training/libribrain100_protocol_b_salience_additive_noshift.yaml",
        seed=0,
    )
    assert b4_cfg["workflow"]["stage"] == "context"
    assert b4_cfg["dataset"]["id"] == "libribrain100"
    assert b4_cfg["dataset"]["split_policy"] == "dascoli_sequence_hash"
    assert float(b4_cfg["dataset"]["window_seconds"]) == pytest.approx(3.0)
    assert str(b4_cfg["cache"]["event_table"]).replace("\\", "/").endswith(
        "libribrain100/events/events_dascoli_80_10_10.csv"
    )
    assert b4_cfg["model"]["use_transformer"] is True
    tf = b4_cfg["model"]["transformer"]
    assert tf["architecture"] == "salience_gated_additive"
    assert int(tf["heads"]) == 16
    assert int(tf["head_dimension"]) == 32
    assert int(tf["max_relative_distance"]) == 24
    assert float(tf["residual_max_norm"]) == pytest.approx(0.65)
    assert int(b4_cfg["training"]["batch_size"]) == 128
    assert float(b4_cfg["training"]["learning_rate"]) == pytest.approx(3e-4)
    assert float(b4_cfg["training"]["weight_decay"]) == pytest.approx(0.01)
    assert int(b4_cfg["training"]["epochs"]) == 30
    assert int(b4_cfg["training"]["patience"]) == 6
    assert int(b4_cfg["training"]["freeze_brain_encoder_epochs"]) == 30
    assert b4_cfg["training"]["early_stop_metric"] == "vocab250"
    sd_cfg = resolve_siamese_debiased_config(b4_cfg)
    assert sd_cfg["enabled"] is False
    assert sd_cfg["preextract_frozen_cnn"] is True


def test_paired_group_by_auto_session_and_recording_for_single_subject(
    tmp_path: Path, monkeypatch
):
    from braindecoding.evaluation.dascoli_comparison_evaluation import (
        _extract_session_group_id,
        _resolve_paired_group_mode,
        build_parser as build_eval_parser,
    )

    assert _extract_session_group_id("libribrain100|sub-0|ses-05|task-sherlock1|run-2") == "sub-0|ses-05"
    assert _extract_session_group_id("pallier2025|sub-01|run-01") == "pallier2025|sub-01|run-01"

    assert (
        _resolve_paired_group_mode(
            "auto",
            subject_count=19,
            eval_recording_ids=["broderick2018|sub-01|run-01", "broderick2018|sub-02|run-01"],
        )
        == "subject"
    )
    assert (
        _resolve_paired_group_mode(
            "auto",
            subject_count=1,
            eval_recording_ids=[
                "libribrain100|sub-0|ses-01|task-sherlock1|run-1",
                "libribrain100|sub-0|ses-02|task-sherlock1|run-1",
            ],
        )
        == "session"
    )
    assert (
        _resolve_paired_group_mode(
            "auto",
            subject_count=1,
            eval_recording_ids=["ds|sub-0|run-1", "ds|sub-0|run-2"],
        )
        == "recording"
    )
    parsed = build_eval_parser().parse_args(
        ["--model", "B1=a.ckpt", "--paired-group-by", "recording"]
    )
    assert parsed.paired_group_by == "recording"

    # 构造最小单被试（sub-0，3 sessions × 2 runs = 6 recordings）libribrain100 派生缓存并跑通双模型评估
    ds_root = tmp_path / "libribrain100"
    events_dir = ds_root / "events"
    meg_dir = ds_root / "signals" / "meg_50hz"
    text_dir = ds_root / "text" / "t5_large_layer_0_5"
    events_dir.mkdir(parents=True, exist_ok=True)
    meg_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(77)
    channels = 8
    embedding_dim = 1024
    vocab = [f"word_{i:02d}" for i in range(18)]
    emb = rng.standard_normal((len(vocab), embedding_dim)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    np.savez(
        text_dir / "embeddings.npz",
        words=np.asarray(vocab, dtype=str),
        embeddings=emb,
    )
    text_cfg = {
        "model_name": "t5-large",
        "layer_fraction": 0.5,
        "token_aggregation": "mean",
        "embedding_dimension": embedding_dim,
        "word_normalization": "canonical_standard_word",
    }
    (text_dir / "embeddings.json").write_text(
        json.dumps({"signature": text_embedding_signature(text_cfg)}),
        encoding="utf-8",
    )

    total_samples = 7000
    subj = "sub-0"
    subj_dir = meg_dir / subj
    subj_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    ev_i = 0
    for ses_idx in range(1, 4):
        for run_idx in range(1, 3):
            ses = f"ses-{ses_idx:02d}"
            run = f"run-{run_idx}"
            stem = f"{ses}_task-sherlock1_{run}"
            sig_rel = f"{subj}/{stem}.npy"
            np.save(
                meg_dir / sig_rel,
                rng.standard_normal((channels, total_samples)).astype(np.float32),
            )
            (subj_dir / f"{stem}.json").write_text(
                json.dumps(
                    {
                        "channel_names": [f"MEG{c:04d}" for c in range(channels)],
                        "source_first_samp": 0,
                        "source_sampling_rate_hz": 250.0,
                        "output_sampling_rate_hz": 50.0,
                        "output_sample_count": total_samples,
                    }
                ),
                encoding="utf-8",
            )
            rec_id = f"libribrain100|{subj}|{ses}|task-sherlock1|{run}"
            mat_id = f"libribrain100|{ses}|task-sherlock1|{run}"
            rec_order = 0
            for sent_i in range(12):
                base_t = 2.0 + sent_i * 10.5
                ctx_uid = f"{mat_id}|sent-{sent_i:04d}"
                for w_i in range(4):
                    w = vocab[(ses_idx * 5 + run_idx * 3 + sent_i * 2 + w_i) % len(vocab)]
                    onset = base_t + w_i * 0.45
                    rows.append(
                        {
                            "事件编号": f"ev-{ev_i:06d}",
                            "受试者": subj,
                            "记录编号": rec_id,
                            "材料编号": mat_id,
                            "划分单元": mat_id,
                            "记录内序号": rec_order,
                            "词": w,
                            "标准词": w,
                            "开始时间": onset,
                            "结束时间": onset + 0.35,
                            "上下文编号": ctx_uid,
                            "数据划分": "train",
                            "是否可训练": True,
                            "排除原因": "",
                            "会话": ses,
                            "任务": "sherlock1",
                            "运行编号": run,
                            "语料": "sherlock",
                            "原事件行号": rec_order,
                            "词性": "NOUN",
                            "是否内容词": True,
                            "信号相对路径": sig_rel,
                        }
                    )
                    ev_i += 1
                    rec_order += 1

    src_csv = events_dir / "events.csv"
    df = pd.DataFrame(rows)
    validate_event_table(df)
    df.to_csv(src_csv, index=False, encoding="utf-8")

    # 强制每个 recording 均有 train 与 test 句子，保证 3 sessions / 6 recordings 全部进入配对检验
    derived_csv = events_dir / "events_dascoli_80_10_10.csv"
    derived_df = df.copy()
    is_test = derived_df["上下文编号"].str.endswith(("sent-0010", "sent-0011"))
    is_val = derived_df["上下文编号"].str.endswith("sent-0009")
    derived_df["数据划分"] = np.where(is_test, "test", np.where(is_val, "val", "train"))
    derived_df["划分单元"] = "dascoli_seq|" + derived_df["上下文编号"].astype(str)
    derived_df.to_csv(derived_csv, index=False, encoding="utf-8")

    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(tmp_path))

    ds_cfg = {
        "window_seconds": 3.0,
        "window_start_offset_seconds": 0.0,
        "baseline_seconds": 0.5,
        "clamp": 5.0,
        "expected_meg_channel_count": channels,
        "event_table_path": str(derived_csv),
    }
    probe_ds = WordWindowDataset(
        derived_df[derived_df["数据划分"] == "test"].reset_index(drop=True),
        ds_cfg,
        meg_dir,
        text_dir / "embeddings.npz",
        text_cfg,
    )

    # 构造两个最小检查点（B1 单窗 + B4 V1_NoShift）
    b1_model_cfg = {
        "embedding_dimension": embedding_dim,
        "use_transformer": False,
        "context_mode": "grouped",
        "conv": {
            "merger_channels": 8,
            "merger_position_dimension": 8,
            "merger_per_subject": True,
            "merger_dropout": 0.0,
            "initial_linear": 16,
            "hidden": 16,
            "depth": 2,
            "kernel_size": 3,
            "dilation_growth": 2,
            "dilation_period": 2,
            "dropout_input": 0.0,
            "convolution_dropout": 0.0,
            "batch_norm": True,
            "gelu": True,
            "skip": True,
            "glu_every": 2,
            "glu_context": 1,
            "temporal_attention_hidden": 16,
        },
    }
    b4_model_cfg = {
        **b1_model_cfg,
        "use_transformer": True,
        "transformer": {
            "architecture": "salience_gated_additive",
            "heads": 4,
            "head_dimension": 8,
            "max_relative_distance": 8,
            "residual_max_norm": 0.65,
            "attention_dropout": 0.0,
        },
    }

    b1_ckpt = tmp_path / "b1.ckpt"
    b4_ckpt = tmp_path / "b4.ckpt"
    for ckpt_path, mcfg in ((b1_ckpt, b1_model_cfg), (b4_ckpt, b4_model_cfg)):
        m = build_brain_embedding_model(
            probe_ds.channel_count, probe_ds.channel_positions, 1, mcfg
        )
        torch.save(
            {
                "epoch": 2,
                "model_config": mcfg,
                "model_state": m.state_dict(),
                "subject_ids": [subj],
                "window_seconds": 3.0,
                "window_start_offset_seconds": 0.0,
                "baseline_seconds": 0.5,
                "clamp": 5.0,
                "config": {
                    "dataset": ds_cfg,
                    "model": mcfg,
                    "text_embedding": text_cfg,
                },
            },
            ckpt_path,
        )

    rep_auto = run_dascoli_comparison_evaluation(
        dataset="libribrain100",
        model_specs=[("B1_BrainModule", b1_ckpt), ("B4_V1_NoShift", b4_ckpt)],
        event_table=derived_csv,
        protocol_name="libribrain100_n01_protocol_b_dascoli_3s",
        split="test",
        seed=0,
        vocab_sizes=(12, 6),
        shift_seconds=(-10.0, -20.0),
        preroll_seconds=35.0,
        min_gap_seconds=10.0,
        eval_batch_size=32,
        precision="fp32",
        include_full_vocab=True,
        paired_group_by="auto",
        require_cache=False,
    )
    assert rep_auto["paired_group_by"] == "session"
    v12_stat = rep_auto["paired_subject_tests_vs_first"]["B4_V1_NoShift"]["V12"][
        "clean_macro_top10"
    ]
    assert v12_stat["total_subjects"] == 3
    fv_stat = rep_auto["full_vocab"]["paired_subject_tests_vs_first"]["B4_V1_NoShift"][
        "clean_micro_top10"
    ]
    assert fv_stat["total_subjects"] == 3
    rendered_auto = format_dascoli_comparison_table(rep_auto)
    assert "--- Per-Session Paired Wilcoxon vs First Model ---" in rendered_auto
    assert "--- Full-Vocab Per-Session Paired Wilcoxon ---" in rendered_auto
    assert "(ses=" in rendered_auto

    rep_rec = run_dascoli_comparison_evaluation(
        dataset="libribrain100",
        model_specs=[("B1_BrainModule", b1_ckpt), ("B4_V1_NoShift", b4_ckpt)],
        event_table=derived_csv,
        protocol_name="libribrain100_n01_protocol_b_dascoli_3s",
        split="test",
        seed=0,
        vocab_sizes=(12, 6),
        shift_seconds=(-10.0,),
        preroll_seconds=35.0,
        min_gap_seconds=10.0,
        eval_batch_size=32,
        precision="fp32",
        include_full_vocab=True,
        paired_group_by="recording",
        require_cache=False,
    )
    assert rep_rec["paired_group_by"] == "recording"
    assert (
        rep_rec["paired_subject_tests_vs_first"]["B4_V1_NoShift"]["V12"][
            "clean_macro_top10"
        ]["total_subjects"]
        == 6
    )
    rendered_rec = format_dascoli_comparison_table(rep_rec)
    assert "--- Per-Recording Paired Wilcoxon vs First Model ---" in rendered_rec
    assert "--- Full-Vocab Per-Recording Paired Wilcoxon ---" in rendered_rec
    assert "(rec=" in rendered_rec
