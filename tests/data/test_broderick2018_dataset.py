"""Broderick 2018 英语 128 导 BioSemi EEG 主线 Protocol B 接入测试。"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.io
import torch

from braindecoding import cli
from braindecoding.config import PROJECT_ROOT
from braindecoding.data.broderick2018_dataset import (
    BIOSEMI128_CHANNEL_NAMES,
    CHANNEL_NAMES_SHA256,
    DATASET_ID,
    EEG_CHANNEL_COUNT,
    RUNS,
    SUBJECTS,
    deterministic_run_split,
    load_run_split,
    materialize_broderick2018_dataset,
)
from braindecoding.data.dascoli_sequence_split import (
    derive_dascoli_event_table_file,
    derive_dascoli_sequence_split_table,
)
from braindecoding.data.derived_cache import canonical_cache_paths
from braindecoding.data.sensor_coordinates import biosemi128_channel_positions
from braindecoding.data.text_embeddings import text_embedding_signature
from braindecoding.data.word_window_dataset import (
    WordWindowDataset,
    broderick_eeg_signal_paths,
    resolve_meg_channel_positions,
    resolve_run_signal_paths,
)
from braindecoding.evaluation import duration_shortcut_diagnostics
from braindecoding.evaluation.dascoli_comparison_evaluation import (
    _resolve_ckpt_text_embedding_override,
    run_dascoli_comparison_evaluation,
)
from braindecoding.models import build_brain_embedding_model
from braindecoding.training import meg_word_task
from braindecoding.training.debiased_losses import resolve_siamese_debiased_config
from braindecoding.training.workflow_runner import (
    DATASETS,
    build_workflow_config,
    canonical_subjects_for_dataset,
    verify_cache_ready,
)
from scripts import cache_archive


def _write_synthetic_broderick_tar_cache(root: Path) -> dict[str, Path]:
    """构造与云盘 features_broderick2018.tar 解包布局完全一致的极简合成缓存。"""
    ds_root = root / "broderick2018"
    events_dir = ds_root / "events"
    sig_dir = ds_root / "signals" / "eeg_50hz"
    text_dir = ds_root / "text" / "t5_large_layer_0_5"
    events_dir.mkdir(parents=True, exist_ok=True)
    sig_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    duration_sec = 120.0
    sr_hz = 50.0
    n_samples = int(duration_sec * sr_hz)

    # 模拟 20 条不同句子（含 -c01 分块长句），确保 80/10/10 哈希切分稳定包含 train/val/test
    sentences = [
        ("run-01", "sequence-0000", ["the", "old", "man", "fished", "alone"]),
        ("run-01", "sequence-0000-c01", ["in", "the", "gulf", "stream", "today"]),
        ("run-01", "sequence-0001", ["he", "had", "gone", "eighty", "days"]),
        ("run-01", "sequence-0002", ["without", "taking", "a", "single", "fish"]),
        ("run-01", "sequence-0003", ["the", "boy", "was", "very", "sad"]),
        ("run-01", "sequence-0004", ["his", "sail", "looked", "like", "flags"]),
        ("run-01", "sequence-0005", ["old", "wood", "creaked", "in", "dawn"]),
        ("run-01", "sequence-0006", ["fresh", "bait", "hung", "near", "stern"]),
        ("run-01", "sequence-0007", ["the", "sun", "rose", "bright", "red"]),
        ("run-01", "sequence-0008", ["salt", "spray", "cooled", "his", "hands"]),
        ("run-02", "sequence-0000", ["the", "sea", "was", "deep", "blue"]),
        ("run-02", "sequence-0001", ["morning", "light", "rose", "over", "water"]),
        ("run-02", "sequence-0002", ["birds", "circled", "above", "flying", "fish"]),
        ("run-02", "sequence-0003", ["strong", "current", "pulled", "the", "line"]),
        ("run-02", "sequence-0004", ["quiet", "waves", "hit", "the", "skiff"]),
        ("run-02", "sequence-0005", ["warm", "wind", "blew", "from", "east"]),
        ("run-02", "sequence-0006", ["distant", "clouds", "formed", "tall", "towers"]),
        ("run-02", "sequence-0007", ["deep", "water", "held", "great", "marlin"]),
        ("run-02", "sequence-0008", ["his", "eyes", "watched", "the", "green"]),
        ("run-02", "sequence-0009", ["steady", "oars", "cut", "calm", "sea"]),
    ]

    rows: list[dict[str, object]] = []
    vocab_words: set[str] = set()
    for subject in ("sub-01", "sub-02"):
        for run in ("run-01", "run-02"):
            rec_id = f"broderick2018|{subject}|{run}"
            sig_path, meta_path = broderick_eeg_signal_paths(sig_dir, subject, run)
            sig_path.parent.mkdir(parents=True, exist_ok=True)
            arr = rng.standard_normal((EEG_CHANNEL_COUNT, n_samples)).astype(np.float32)
            np.save(sig_path, arr)
            meta = {
                "schema_version": 1,
                "dataset": DATASET_ID,
                "recording_id": rec_id,
                "subject": subject,
                "run": run,
                "split": "train" if run == "run-01" else "test",
                "signal_file": sig_path.name,
                "channel_count": EEG_CHANNEL_COUNT,
                "channel_names": list(BIOSEMI128_CHANNEL_NAMES),
                "channel_names_sha256": CHANNEL_NAMES_SHA256,
                "source_sampling_rate_hz": 128.0,
                "output_sampling_rate_hz": sr_hz,
                "source_first_samp": 0,
                "sample_count": n_samples,
                "duration_seconds": duration_sec,
                "dtype": "float32",
                "mastoid_rereference": False,
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            run_sents = [item for item in sentences if item[0] == run]
            rec_idx = 0
            cursor_sec = 40.0  # 留足前置信号支持 Pre-Roll
            for _, seq_label, words in run_sents:
                ctx_uid = f"broderick2018|{run}|{seq_label}"
                for word in words:
                    vocab_words.add(word)
                    onset = cursor_sec
                    offset = onset + 0.35
                    rows.append(
                        {
                            "事件编号": f"{rec_id}|{rec_idx:06d}",
                            "受试者": subject,
                            "记录编号": rec_id,
                            "材料编号": f"broderick2018|{run}",
                            "划分单元": f"broderick2018|{run}",
                            "记录内序号": rec_idx,
                            "词": word,
                            "标准词": word,
                            "开始时间": onset,
                            "结束时间": offset,
                            "上下文编号": ctx_uid,
                            "数据划分": "train" if run == "run-01" else "test",
                            "是否可训练": True,
                            "排除原因": "",
                            "运行编号": run,
                            "时长": 0.35,
                            "窗口开始": onset,
                            "窗口结束": onset + 3.0,
                            "对齐词索引": rec_idx,
                            "原始句子编号": 0,
                            "是否内容词": True,
                        }
                    )
                    rec_idx += 1
                    cursor_sec += 0.6

    events_path = events_dir / "events.csv"
    pd.DataFrame(rows).to_csv(events_path, index=False)

    sorted_words = sorted(vocab_words)
    emb_matrix = rng.standard_normal((len(sorted_words), 1024)).astype(np.float32)
    emb_path = text_dir / "embeddings.npz"
    np.savez(
        emb_path,
        words=np.asarray(sorted_words, dtype=str),
        embeddings=emb_matrix,
    )
    text_cfg = {
        "model_name": "t5-large",
        "layer_fraction": 0.5,
        "token_aggregation": "mean",
        "embedding_dimension": 1024,
        "batch_size": 32,
        "device": "cpu",
        "local_files_only": True,
        "word_normalization": "canonical_standard_word",
    }
    emb_meta_path = emb_path.with_suffix(".json")
    emb_meta_path.write_text(
        json.dumps(
            {
                "signature": text_embedding_signature(text_cfg),
                "word_count": len(sorted_words),
                "embedding_dimension": 1024,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "cache_root": root,
        "event_table": events_path,
        "signal_dir": sig_dir,
        "text_embeddings": emb_path,
    }


def test_broderick2018_registration_manifest_and_language() -> None:
    assert DATASET_ID == "broderick2018"
    assert DATASET_ID in DATASETS
    assert DATASET_ID in cli.MEG_DATASET_CHOICES
    diag_args = duration_shortcut_diagnostics.build_parser().parse_args(
        ["--dataset", "broderick2018", "--model", "B1=dummy.ckpt"]
    )
    assert diag_args.dataset == "broderick2018"

    for alias in ("broderick", "broderick2018", "eeg_en"):
        assert cache_archive.MODALITY_TO_DATASET[alias] == "broderick2018"
    assert (
        cache_archive.resolve_archive_path(None, modality="broderick2018").name
        == "features_broderick2018.tar"
    )

    paths = canonical_cache_paths("broderick2018")
    assert paths["event_table"] == "data/cache/derived/broderick2018/events/events.csv"
    assert paths["meg_dir"] == "data/cache/derived/broderick2018/signals/eeg_50hz"
    assert (
        paths["text_embeddings"]
        == "data/cache/derived/broderick2018/text/t5_large_layer_0_5/embeddings.npz"
    )

    fallback_subs = canonical_subjects_for_dataset(
        "broderick2018", event_table_path=Path("/nonexistent/broderick/events.csv")
    )
    assert fallback_subs == SUBJECTS
    assert len(fallback_subs) == 19
    assert fallback_subs[0] == "sub-01"
    assert fallback_subs[-1] == "sub-19"

    manifest_path = PROJECT_ROOT / "data/manifests/broderick2018/run_split.json"
    split_by_run = load_run_split(manifest_path)
    expected_split, _ = deterministic_run_split(RUNS)
    assert split_by_run == expected_split
    assert sum(v == "train" for v in split_by_run.values()) == 16
    assert sum(v == "val" for v in split_by_run.values()) == 2
    assert sum(v == "test" for v in split_by_run.values()) == 2


def test_biosemi128_sensor_coordinates_and_resolution() -> None:
    pos = biosemi128_channel_positions()
    assert pos.shape == (128, 2)
    assert pos.dtype == np.float32
    assert np.isfinite(pos).all()
    assert float(pos.min()) >= 0.0 - 1e-6
    assert float(pos.max()) <= 1.0 + 1e-6

    reversed_names = list(reversed(BIOSEMI128_CHANNEL_NAMES))
    pos_rev = biosemi128_channel_positions(reversed_names)
    np.testing.assert_allclose(pos_rev, pos[::-1], atol=1e-6)

    resolved = resolve_meg_channel_positions(list(BIOSEMI128_CHANNEL_NAMES))
    np.testing.assert_allclose(resolved, pos, atol=1e-6)


def test_broderick2018_protocol_b_configs_and_siamese_disabled() -> None:
    b1_cfg, b1_subset = build_workflow_config(
        config_path="configs/training/broderick2018_dascoli_word_encoder.yaml",
        seed=0,
    )
    assert b1_subset["dataset"] == "broderick2018"
    assert b1_cfg["workflow"]["stage"] == "word"
    assert b1_cfg["experiment"]["dataset"] == "broderick2018"
    assert b1_cfg["dataset"]["id"] == "broderick2018"
    assert b1_cfg["dataset"]["expected_meg_channel_count"] == 128
    assert b1_cfg["dataset"]["window_seconds"] == pytest.approx(3.0)
    assert b1_cfg["dataset"]["baseline_seconds"] == pytest.approx(0.5)
    assert b1_cfg["dataset"]["clamp"] == pytest.approx(5.0)
    assert b1_cfg["dataset"]["split_policy"] == "dascoli_sequence_hash"
    assert b1_cfg["model"]["use_transformer"] is False
    assert b1_cfg["model"]["conv"]["merger_channels"] == 270
    assert b1_cfg["training"]["precision"] == "fp32"
    assert b1_cfg["training"]["epochs"] == 50
    assert b1_cfg["training"]["batch_size"] == 128
    assert b1_cfg["training"]["learning_rate"] == pytest.approx(1.0e-4)
    assert b1_cfg["training"]["weight_decay"] == pytest.approx(0.0)
    assert b1_cfg["training"]["patience"] == 10
    assert b1_cfg["training"]["early_stop_metric"] == "vocab250"

    b4_cfg, b4_subset = build_workflow_config(
        config_path="configs/training/broderick2018_protocol_b_salience_additive_noshift.yaml",
        exp_tag="proto_b_broderick_b4_v1_noshift",
        word_exp_tag="proto_b_broderick_b1_word",
        seed=0,
    )
    assert b4_subset["dataset"] == "broderick2018"
    assert b4_cfg["workflow"]["stage"] == "context"
    assert b4_cfg["experiment"]["dataset"] == "broderick2018"
    assert b4_cfg["dataset"]["window_seconds"] == pytest.approx(3.0)
    assert b4_cfg["dataset"]["expected_meg_channel_count"] == 128
    assert b4_cfg["model"]["use_transformer"] is True
    assert b4_cfg["model"]["transformer"]["architecture"] == "salience_gated_additive"
    assert b4_cfg["model"]["transformer"]["heads"] == 16
    assert b4_cfg["model"]["transformer"]["head_dimension"] == 32
    assert b4_cfg["model"]["transformer"]["max_relative_distance"] == 24
    assert b4_cfg["model"]["transformer"]["residual_max_norm"] == pytest.approx(0.65)
    assert b4_cfg["training"]["precision"] == "bf16-mixed"
    assert b4_cfg["training"]["epochs"] == 30
    assert b4_cfg["training"]["batch_size"] == 128
    assert b4_cfg["training"]["learning_rate"] == pytest.approx(3.0e-4)
    assert b4_cfg["training"]["weight_decay"] == pytest.approx(0.01)
    assert b4_cfg["training"]["patience"] == 6
    assert b4_cfg["training"]["early_stop_metric"] == "vocab250"
    assert b4_cfg["training"]["early_stop_min_epoch"] == 3
    assert b4_cfg["training"]["freeze_brain_encoder_epochs"] == 30

    siamese_cfg = resolve_siamese_debiased_config(b4_cfg)
    assert siamese_cfg["enabled"] is False
    assert siamese_cfg["preextract_frozen_cnn"] is True
    assert siamese_cfg["cache_preextracted_to_disk"] is True


def test_broderick2018_tar_layout_dascoli_split_dataset_and_model_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _write_synthetic_broderick_tar_cache(tmp_path)
    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(paths["cache_root"]))

    # 1. 验证 resolve_run_signal_paths 与无信号相对路径列兼容
    sig_p, meta_p = resolve_run_signal_paths(
        paths["signal_dir"], "sub-01", "run-01", dataset_id="broderick2018"
    )
    assert sig_p.is_file()
    assert meta_p.is_file()
    assert sig_p.name == "sub-01_run-01_eeg.npy"

    # 2. 验证 d'Ascoli 80/10/10 句级哈希合并 -c01 分块且跨被试零泄漏
    raw_df = pd.read_csv(paths["event_table"], keep_default_na=False)
    derived_df, summary = derive_dascoli_sequence_split_table(raw_df)
    assert summary["cross_split_sentence_text_overlap"]["train_val"] == 0
    assert summary["cross_split_sentence_text_overlap"]["train_test"] == 0
    assert summary["cross_split_sentence_text_overlap"]["val_test"] == 0
    chunk_mask = derived_df["上下文编号"].isin(
        ["broderick2018|run-01|sequence-0000", "broderick2018|run-01|sequence-0000-c01"]
    )
    assert derived_df.loc[chunk_mask, "数据划分"].nunique() == 1
    assert (derived_df.groupby("划分单元")["数据划分"].nunique() == 1).all()

    dascoli_csv = paths["event_table"].parent / "events_dascoli_80_10_10.csv"
    derived_df.to_csv(dascoli_csv, index=False)

    # 3. 验证 verify_cache_ready & WordWindowDataset (Clean + Pre-Roll)
    b1_cfg, _ = build_workflow_config(
        config_path="configs/training/broderick2018_dascoli_word_encoder.yaml",
        subjects="sub-01,sub-02",
        seed=0,
    )
    cache_check = verify_cache_ready(b1_cfg, splits=("train", "val", "test"))
    assert cache_check["verified_recording_count"] == 4

    all_events = meg_word_task.load_event_table(dascoli_csv, trainable_only=True)
    ds = meg_word_task.build_dataset(b1_cfg, all_events)
    assert isinstance(ds, WordWindowDataset)
    assert len(ds) == len(all_events)
    sample = ds[0]
    assert sample["meg"].shape == (128, 150)
    assert ds.channel_positions.shape == (128, 2)
    assert float(sample["meg"].abs().max()) <= 5.0 + 1e-5

    shifted_ds = meg_word_task.build_dataset(
        b1_cfg,
        all_events.iloc[:5].reset_index(drop=True),
        temporal_shift_seconds=-10.0,
        shift_mode="preroll",
        preroll_seconds=30.0,
        preroll_source_table=all_events,
    )
    assert shifted_ds[0]["meg"].shape == (128, 150)

    # 4. 验证 B1_BrainModule 与 B4_V1_NoShift 128 导前向零报错
    b4_cfg, _ = build_workflow_config(
        config_path="configs/training/broderick2018_protocol_b_salience_additive_noshift.yaml",
        subjects="sub-01,sub-02",
        seed=0,
    )
    b1_model = build_brain_embedding_model(
        channel_count=ds.channel_count,
        channel_positions=ds.channel_positions,
        subject_count=ds.subject_count,
        config=b1_cfg["model"],
    ).eval()
    b4_model = build_brain_embedding_model(
        channel_count=ds.channel_count,
        channel_positions=ds.channel_positions,
        subject_count=ds.subject_count,
        config=b4_cfg["model"],
    ).eval()

    meg_batch = torch.stack([ds[i]["meg"] for i in range(4)], dim=0)
    subj_batch = torch.stack([ds[i]["subject_index"] for i in range(4)], dim=0)
    sent_batch = torch.stack([ds[i]["sentence_index"] for i in range(4)], dim=0)
    with torch.no_grad():
        out_b1 = b1_model(meg_batch, subj_batch)
        out_b4 = b4_model(
            meg_batch,
            subj_batch,
            group_indices=sent_batch,
        )
    assert out_b1.shape == (4, 1024)
    assert out_b4.shape == (4, 1024)
    assert torch.isfinite(out_b1).all()
    assert torch.isfinite(out_b4).all()


def test_broderick2018_raw_mat_materializer(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw_broderick"
    mat_dir = raw_root / "Natural Speech" / "EEG" / "Subject1"
    priv_dir = raw_root / "private"
    mat_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    fs = 128.0
    n_samples = int(fs * 12.0)
    eeg = rng.standard_normal((n_samples, EEG_CHANNEL_COUNT)).astype(np.float64)
    scipy.io.savemat(
        str(mat_dir / "Subject1_Run1.mat"),
        {"eegData": eeg, "fs": np.array([[fs]])},
    )
    (priv_dir / "oldman_run1.txt").write_text(
        "The old man fished alone. The sea was calm.\n",
        encoding="utf-8",
    )
    words = ["The", "old", "man", "fished", "alone", "The", "sea", "was", "calm"]
    align_payload = {
        "words": [
            {
                "case": "success",
                "word": w,
                "alignedWord": w.lower(),
                "start": 1.0 + 0.5 * idx,
                "end": 1.3 + 0.5 * idx,
            }
            for idx, w in enumerate(words)
        ]
    }
    (priv_dir / "align1.json").write_text(
        json.dumps(align_payload, indent=2), encoding="utf-8"
    )

    out_root = tmp_path / "derived_broderick"
    summary = materialize_broderick2018_dataset(
        raw_root=raw_root,
        output_root=out_root,
        dataset_config={"min_matched_words": 4},
        subjects=("sub-01",),
        runs=("run-01",),
        materialize_text=False,
    )
    assert summary["recording_count"] == 1
    assert summary["trainable_events"] == len(words)

    sig_path, meta_path = broderick_eeg_signal_paths(
        out_root / "signals" / "eeg_50hz", "sub-01", "run-01"
    )
    assert sig_path.is_file()
    assert meta_path.is_file()
    arr = np.load(sig_path)
    assert arr.shape[0] == 128
    assert arr.dtype == np.float32
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["channel_count"] == 128
    assert meta["source_sampling_rate_hz"] == pytest.approx(128.0)
    assert meta["output_sampling_rate_hz"] == pytest.approx(50.0)


def test_train_broderick_notebook_valid_structure() -> None:
    nb_path = PROJECT_ROOT / "scripts/colab/train_broderick.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    assert len(cells) >= 6

    all_source = "\n".join("".join(cell.get("source", [])) for cell in cells)
    for token in (
        "features_broderick2018.tar",
        "broderick2018_dascoli_word_encoder.yaml",
        "broderick2018_protocol_b_salience_additive_noshift.yaml",
        "BRAINDECODING_PREEXTRACTED_DIR",
        "BRAINDECODING_RESULTS_DIR",
        "PYTHONUNBUFFERED=1",
        "--num-workers 2",
        "evaluate_dascoli_comparison.py",
        "derive_dascoli_split.py",
    ):
        assert token in all_source, f"train_broderick.ipynb 缺少关键字段：{token}"

    for cell in cells:
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", []))
            if not src.lstrip().startswith("%%"):
                ast.parse(src)


def test_broderick2018_dascoli_comparison_eval_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _write_synthetic_broderick_tar_cache(tmp_path)
    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(paths["cache_root"]))

    derived_meta = derive_dascoli_event_table_file(
        dataset="broderick2018",
        force=True,
    )
    dascoli_csv = Path(derived_meta["output_event_table"])
    assert dascoli_csv.is_file()

    b1_cfg, _ = build_workflow_config(
        config_path="configs/training/broderick2018_dascoli_word_encoder.yaml",
        subjects="sub-01,sub-02",
        seed=0,
    )
    b4_cfg, _ = build_workflow_config(
        config_path="configs/training/broderick2018_protocol_b_salience_additive_noshift.yaml",
        subjects="sub-01,sub-02",
        seed=0,
    )
    eval_table = meg_word_task.load_event_table(
        dascoli_csv, split="test", trainable_only=True
    )
    assert len(eval_table) > 0
    probe_ds = meg_word_task.build_dataset(b1_cfg, eval_table)

    # 轻量检查点验证 evaluate_dascoli_comparison 完整流水线（128ch + Pre-Roll + SpSW + FV）
    ckpt_b1 = tmp_path / "b1_broderick.ckpt"
    ckpt_b4 = tmp_path / "b4_broderick.ckpt"
    for ckpt_path, cfg_obj in ((ckpt_b1, b1_cfg), (ckpt_b4, b4_cfg)):
        m_cfg = json.loads(json.dumps(cfg_obj["model"]))
        m_cfg["conv"]["merger_channels"] = 16
        m_cfg["conv"]["merger_position_dimension"] = 8
        m_cfg["conv"]["initial_linear"] = 16
        m_cfg["conv"]["hidden"] = 16
        m_cfg["conv"]["depth"] = 2
        m_cfg["conv"]["temporal_attention_hidden"] = 16
        if m_cfg.get("use_transformer"):
            m_cfg["transformer"]["heads"] = 4
            m_cfg["transformer"]["head_dimension"] = 8
            m_cfg["transformer"]["max_relative_distance"] = 8
        model = build_brain_embedding_model(
            probe_ds.channel_count,
            probe_ds.channel_positions,
            probe_ds.subject_count,
            m_cfg,
        )
        torch.save(
            {
                "epoch": 2,
                "model_config": m_cfg,
                "model_state": model.state_dict(),
                "subject_ids": ["sub-01", "sub-02"],
                "window_seconds": 3.0,
                "window_start_offset_seconds": 0.0,
                "baseline_seconds": 0.5,
                "clamp": 5.0,
                "config": {
                    "dataset": cfg_obj["dataset"],
                    "model": m_cfg,
                    "text_embedding": cfg_obj["text_embedding"],
                },
            },
            ckpt_path,
        )

    report = run_dascoli_comparison_evaluation(
        dataset="broderick2018",
        event_table=dascoli_csv,
        protocol_name="broderick2018_unit_protocol_b_3s",
        model_specs=[
            ("B1_BrainModule", ckpt_b1),
            ("B4_V1_NoShift", ckpt_b4),
        ],
        split="test",
        seed=0,
        vocab_sizes=(250, 50),
        include_full_vocab=True,
        shift_seconds=(-10.0,),
        preroll_seconds=25.0,
        min_gap_seconds=1.0,
        eval_batch_size=32,
        precision="fp32",
        require_cache=True,
    )
    assert report["dataset"] == "broderick2018"
    assert report["window_seconds"] == pytest.approx(3.0)
    assert len(report["summary_table"]) == 2
    assert "full_vocab" in report
    assert len(report["full_vocab"]["summary_rows"]) == 2

    # 回归测试：跨机器非默认文本嵌入路径继承 + 跨嵌入哈希混评拦截
    alt_emb = paths["cache_root"] / "broderick2018" / "text" / "alt_embed_v1" / "embeddings.npz"
    alt_emb.parent.mkdir(parents=True, exist_ok=True)
    alt_emb.write_bytes(b"placeholder")
    alt_cfg = {"model_name": "BAAI/bge-m3", "embedding_dimension": 1024}
    inherited_path, inherited_cfg = _resolve_ckpt_text_embedding_override(
        {
            "text_embedding_config": alt_cfg,
            "config": {
                "cache": {
                    "text_embeddings": "/content/BrainDecoding/data/cache/derived/broderick2018/text/alt_embed_v1/embeddings.npz"
                }
            },
        },
        b1_cfg,
    )
    assert inherited_path is not None and Path(inherited_path) == alt_emb
    assert inherited_cfg == alt_cfg

    ckpt_mismatch = tmp_path / "b4_mismatch.ckpt"
    raw_b1 = torch.load(ckpt_b1, map_location="cpu", weights_only=False)
    raw_b4 = torch.load(ckpt_b4, map_location="cpu", weights_only=False)
    raw_b1["embedding_sha256"] = "a" * 64
    raw_b4["embedding_sha256"] = "b" * 64
    torch.save(raw_b1, ckpt_b1)
    torch.save(raw_b4, ckpt_mismatch)
    with pytest.raises(ValueError, match="严禁跨嵌入空间混评"):
        run_dascoli_comparison_evaluation(
            dataset="broderick2018",
            event_table=dascoli_csv,
            model_specs=[("B1", ckpt_b1), ("B4_bad", ckpt_mismatch)],
            split="test",
            seed=0,
            shift_seconds=(-10.0,),
            preroll_seconds=25.0,
            min_gap_seconds=1.0,
            eval_batch_size=32,
            precision="fp32",
            require_cache=True,
        )

