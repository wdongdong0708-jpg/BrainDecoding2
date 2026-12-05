"""LPPHK (OpenNeuro ds004718) 粤语 60 导 Neuroscan EEG 主线 Protocol B 接入测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from braindecoding import cli
from braindecoding.config import PROJECT_ROOT
from braindecoding.data.dascoli_sequence_split import (
    derive_dascoli_event_table_file,
    derive_dascoli_sequence_split_table,
)
from braindecoding.data.derived_cache import canonical_cache_paths
from braindecoding.data.lpphk_dataset import (
    CHANNEL_NAMES_SHA256,
    DATASET_ID,
    DEFAULT_RUN_SPLIT,
    DEFAULT_TEXT_EMBEDDING_CONFIG,
    EEG_CHANNEL_COUNT,
    LPPHK_NEUROSCAN60_CHANNEL_NAMES,
    RUNS,
    SUBJECTS,
    build_subject_event_rows,
    compute_block_time_bounds,
    decode_excel_surrogate_escapes,
    match_hardware_triggers,
    normalize_cantonese_word,
    signal_preprocessing_contract,
    slice_and_scale_run_signals,
    word_window_contract,
)
from braindecoding.data.sensor_coordinates import lpphk_neuroscan60_channel_positions
from braindecoding.data.text_embeddings import text_embedding_signature
from braindecoding.data.word_window_dataset import (
    WordWindowDataset,
    broderick_eeg_signal_paths,
    resolve_meg_channel_positions,
    resolve_run_signal_paths,
)
from braindecoding.evaluation import duration_shortcut_diagnostics
from braindecoding.evaluation.dascoli_comparison_evaluation import (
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


def _write_synthetic_lpphk_cache(root: Path) -> dict[str, Path]:
    """构造与 LPPHK 4 分段 60 导 50 Hz 派生缓存完全同构的极简合成数据。"""
    ds_root = root / "lpphk"
    events_dir = ds_root / "events"
    sig_dir = ds_root / "signals" / "eeg_50hz"
    text_dir = ds_root / "text" / "bge_m3_cls_normalized"
    events_dir.mkdir(parents=True, exist_ok=True)
    sig_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    duration_sec = 100.0
    sr_hz = 50.0
    n_samples = int(duration_sec * sr_hz)

    # 4 个 run 各 5 句（共 20 句），保证 d'Ascoli 80/10/10 哈希切分稳定包含 train/val/test 且留足 Pre-Roll 前置
    sentences = [
        ("run-01", "1.003", ["我", "好", "鍾意", "小王子", "故事"]),
        ("run-01", "1.004", ["佢", "住", "喺", "一個", "星球"]),
        ("run-01", "1.005", ["夜晚", "天上", "有", "好多", "星星"]),
        ("run-01", "1.006", ["沙漠", "入面", "好", "安靜", "清涼"]),
        ("run-01", "1.007", ["狐狸", "同", "佢", "講", "秘密"]),
        ("run-02", "1.117", ["玫瑰", "花", "係", "最", "特別"]),
        ("run-02", "1.118", ["飛機師", "畫", "咗", "一隻", "綿羊"]),
        ("run-02", "1.119", ["細路哥", "成日", "問", "好多", "問題"]),
        ("run-02", "1.120", ["大人", "淨係", "鍾意", "講", "數字"]),
        ("run-02", "1.121", ["行", "去", "搵", "井水", "飲"]),
        ("run-03", "2.118", ["日落", "時候", "天空", "變", "紅色"]),
        ("run-03", "2.119", ["蛇", "喺", "沙地", "慢慢", "爬"]),
        ("run-03", "2.120", ["國王", "坐", "喺", "星球", "上面"]),
        ("run-03", "2.121", ["點燈人", "每分鐘", "開", "一次", "燈"]),
        ("run-03", "2.122", ["地理學家", "寫", "低", "所有", "山川"]),
        ("run-04", "4.001", ["小王子", "好", "掛住", "佢朵", "玫瑰"]),
        ("run-04", "4.002", ["心", "先至", "睇到", "真正", "重要"]),
        ("run-04", "4.003", ["朋友", "之間", "需要", "彼此", "馴養"]),
        ("run-04", "4.004", ["笑聲", "就好似", "五億", "個", "鈴鐺"]),
        ("run-04", "4.005", ["最後", "佢", "返去", "自己", "星球"]),
    ]

    rows: list[dict[str, object]] = []
    vocab_words: set[str] = set()
    for subject in ("sub-HK001", "sub-HK002"):
        for run in RUNS:
            rec_id = f"lpphk|{subject}|{run}"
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
                "split": DEFAULT_RUN_SPLIT[run],
                "signal_file": sig_path.name,
                "channel_count": EEG_CHANNEL_COUNT,
                "channel_names": list(LPPHK_NEUROSCAN60_CHANNEL_NAMES),
                "channel_names_sha256": CHANNEL_NAMES_SHA256,
                "source_sampling_rate_hz": 1000.0,
                "output_sampling_rate_hz": sr_hz,
                "source_first_samp": 0,
                "output_sample_count": n_samples,
                "duration_seconds": duration_sec,
                "dtype": "float32",
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

            run_sents = [item for item in sentences if item[0] == run]
            rec_idx = 0
            cursor_sec = 25.0  # 4 runs × >=25s = >=100s Pre-Roll 前置缓冲
            for s_ord, (_, sid, words) in enumerate(run_sents):
                ctx_uid = f"lpphk|{run}|sent-{sid}"
                for word in words:
                    norm = normalize_cantonese_word(word)
                    vocab_words.add(norm)
                    onset = cursor_sec
                    offset = onset + 0.35
                    rows.append(
                        {
                            "事件编号": f"{rec_id}|{rec_idx:06d}",
                            "受试者": subject,
                            "记录编号": rec_id,
                            "材料编号": f"lpphk|{run}",
                            "划分单元": f"lpphk|{run}",
                            "记录内序号": rec_idx,
                            "词": word,
                            "标准词": norm,
                            "开始时间": onset,
                            "结束时间": offset,
                            "上下文编号": ctx_uid,
                            "数据划分": DEFAULT_RUN_SPLIT[run],
                            "是否可训练": True,
                            "排除原因": "",
                            "运行编号": run,
                            "时长": 0.35,
                            "窗口开始": onset,
                            "窗口结束": onset + 3.0,
                            "对齐词索引": rec_idx,
                            "原始句子编号": s_ord,
                            "是否内容词": True,
                        }
                    )
                    rec_idx += 1
                    cursor_sec += 1.0
                cursor_sec += 3.0

    event_csv = events_dir / "events.csv"
    pd.DataFrame(rows).to_csv(event_csv, index=False, encoding="utf-8")

    words_sorted = sorted(vocab_words)
    vecs = rng.standard_normal((len(words_sorted), 1024)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    emb_npz = text_dir / "embeddings.npz"
    np.savez(
        emb_npz,
        words=np.asarray(words_sorted, dtype=str),
        embeddings=vecs,
    )
    sig_cfg = dict(DEFAULT_TEXT_EMBEDDING_CONFIG)
    sig_cfg["local_files_only"] = True
    emb_sidecar = emb_npz.with_suffix(".json")
    emb_sidecar.write_text(
        json.dumps(
            {
                "signature": text_embedding_signature(sig_cfg),
                "word_count": len(words_sorted),
                "embedding_dimension": 1024,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "ds_root": ds_root,
        "event_csv": event_csv,
        "sig_dir": sig_dir,
        "emb_npz": emb_npz,
    }


def test_lpphk_registrations_and_contracts() -> None:
    assert "lpphk" in DATASETS
    assert "lpphk" in cli.MEG_DATASET_CHOICES
    assert len(SUBJECTS) == 51
    assert "sub-HK001" in SUBJECTS and "sub-HK031" not in SUBJECTS
    assert len(LPPHK_NEUROSCAN60_CHANNEL_NAMES) == 60
    assert EEG_CHANNEL_COUNT == 60

    paths = canonical_cache_paths("lpphk")
    assert paths["event_table"] == "data/cache/derived/lpphk/events/events.csv"
    assert paths["meg_dir"] == "data/cache/derived/lpphk/signals/eeg_50hz"
    assert paths["text_embeddings"] == (
        "data/cache/derived/lpphk/text/bge_m3_cls_normalized/embeddings.npz"
    )

    assert cache_archive.MODALITY_TO_DATASET["lpphk"] == "lpphk"
    assert cache_archive.MODALITY_TO_DATASET["eeg_zh"] == "lpphk"
    assert cache_archive.resolve_archive_path(None, modality="lpphk").name == "features_lpphk.tar"

    parser = duration_shortcut_diagnostics.build_parser()
    ds_action = next(a for a in parser._actions if a.dest == "dataset")
    assert "lpphk" in ds_action.choices

    contract = signal_preprocessing_contract()
    assert contract["channel_count"] == 60
    assert contract["bandpass_hz"] == [0.1, 40.0]
    assert contract["output_sampling_rate_hz"] == 50.0
    w_contract = word_window_contract()
    assert w_contract["window_samples"] == 150
    assert w_contract["baseline_samples"] == 25


def test_lpphk_sensor_coordinates_and_word_normalization() -> None:
    coords = lpphk_neuroscan60_channel_positions()
    assert coords.shape == (60, 2)
    assert coords.dtype == np.float32
    assert np.isfinite(coords).all()
    assert float(coords.min()) >= -1e-6 and float(coords.max()) <= 1.0 + 1e-6

    resolved = resolve_meg_channel_positions(LPPHK_NEUROSCAN60_CHANNEL_NAMES)
    np.testing.assert_allclose(resolved, coords, atol=1e-6)

    with pytest.raises(KeyError):
        lpphk_neuroscan60_channel_positions(["UNKNOWN_CH"])

    # 验证 openpyxl 反序 UTF-16 代理对转义还原
    assert decode_excel_surrogate_escapes("_xDEF9__xD843_") == "\U00020ef9"
    assert decode_excel_surrogate_escapes("_xD843__xDEF9_") == "\U00020ef9"
    assert normalize_cantonese_word("_xDEF9__xD843_") == "\U00020ef9"
    assert normalize_cantonese_word("B612") == "b612"
    assert normalize_cantonese_word("小王子") == "小王子"


def test_lpphk_trigger_dp_and_block_bounds_and_slicing() -> None:
    expected = [("3", "1.003"), ("4", "1.004"), ("5", "1.005"), ("6", "1.006")]
    # 含杂散按键触发与 1 个缺失触发
    events = [("99", 1.0), ("3", 10.0), ("77", 11.0), ("5", 20.0), ("6", 30.0)]
    matched = match_hardware_triggers(events, expected)
    assert matched == {"1.003": 10.0, "1.005": 20.0, "1.006": 30.0}

    blocks = [["1.003"], ["1.117"], ["2.118"], ["4.001"]]
    tmap = {"1.003": 20.0, "1.117": 120.0, "2.118": 220.0, "4.001": 320.0}
    max_off = {"1.003": 5.0, "1.117": 5.0, "2.118": 5.0, "4.001": 5.0}
    bounds = compute_block_time_bounds(tmap, blocks, max_off, total_duration_seconds=400.0)
    assert bounds["run-01"] == (5.0, 29.0)
    assert bounds["run-02"] == (112.0, 129.0)
    assert bounds["run-03"] == (212.0, 229.0)
    assert bounds["run-04"] == (312.0, 329.0)
    for i in range(len(RUNS) - 1):
        assert bounds[RUNS[i]][1] <= bounds[RUNS[i + 1]][0]

    rng = np.random.default_rng(7)
    eeg50 = rng.standard_normal((60, 400 * 50)).astype(np.float64)
    sliced = slice_and_scale_run_signals(eeg50, bounds)
    assert set(sliced.keys()) == set(RUNS)
    for run in RUNS:
        arr, s_sec, e_sec = sliced[run]
        assert arr.shape[0] == 60 and arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert e_sec > s_sec


def test_lpphk_end_to_end_protocol_b_configs_preroll_and_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "derived"
    artifacts = _write_synthetic_lpphk_cache(cache_root)
    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("BRAINDECODING_RESULTS_DIR", str(tmp_path / "results"))

    # 验证 d'Ascoli 80/10/10 派生切分与零文本泄漏
    derived_report = derive_dascoli_event_table_file(dataset="lpphk", force=True)
    dascoli_csv = Path(derived_report["output_event_table"])
    assert dascoli_csv.is_file()
    assert derived_report["cross_split_sentence_text_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    assert canonical_subjects_for_dataset("lpphk") == ("sub-HK001", "sub-HK002")

    # 校验 Stage-1 B1 与 Stage-2 V1_NoShift 官方 YAML 不被覆写为 t5-large
    b1_cfg_path = PROJECT_ROOT / "configs/training/lpphk_dascoli_word_encoder.yaml"
    v1_cfg_path = PROJECT_ROOT / "configs/training/lpphk_protocol_b_salience_additive_noshift.yaml"
    cfg_b1, _ = build_workflow_config(
        "lpphk", config_path=b1_cfg_path, seed=0, subject="all"
    )
    cfg_v1, _ = build_workflow_config(
        "lpphk", config_path=v1_cfg_path, seed=0, subject="all"
    )
    assert cfg_b1["text_embedding"]["model_name"] == "BAAI/bge-m3"
    assert cfg_v1["text_embedding"]["model_name"] == "BAAI/bge-m3"
    assert cfg_b1["dataset"]["expected_meg_channel_count"] == 60
    assert resolve_siamese_debiased_config(cfg_v1)["enabled"] is False
    assert resolve_siamese_debiased_config(cfg_v1)["preextract_frozen_cnn"] is True

    verified = verify_cache_ready(cfg_b1, splits=("train", "val", "test"))
    assert verified["verified_recording_count"] == 8

    sig_p, meta_p = resolve_run_signal_paths(
        artifacts["sig_dir"], "sub-HK001", "run-01", dataset_id="lpphk"
    )
    assert sig_p.is_file() and meta_p.is_file()

    # 验证 WordWindowDataset 正常切窗与 Pre-Roll 错位
    all_df = meg_word_task.load_event_table(dascoli_csv, trainable_only=False)
    test_df = meg_word_task.load_event_table(dascoli_csv, split="test", trainable_only=True)
    ds_clean = meg_word_task.build_dataset(cfg_b1, test_df)
    assert isinstance(ds_clean, WordWindowDataset)
    sample = ds_clean[0]
    assert tuple(sample["meg"].shape) == (60, 150)
    assert tuple(sample["text_embedding"].shape) == (1024,)
    assert float(sample["meg"].abs().max()) <= 5.0 + 1e-5

    ds_preroll = meg_word_task.build_dataset(
        cfg_b1,
        test_df,
        temporal_shift_seconds=-10.0,
        shift_mode="preroll",
        preroll_seconds=55.0,
        preroll_source_table=all_df,
    )
    assert tuple(ds_preroll[0]["meg"].shape) == (60, 150)

    # 验证 B1 与 V1_NoShift 前向与官方评估脚本打通
    model_b1 = build_brain_embedding_model(
        channel_count=ds_clean.channel_count,
        channel_positions=ds_clean.channel_positions,
        subject_count=ds_clean.subject_count,
        config=cfg_b1["model"],
    ).eval()
    model_v1 = build_brain_embedding_model(
        channel_count=ds_clean.channel_count,
        channel_positions=ds_clean.channel_positions,
        subject_count=ds_clean.subject_count,
        config=cfg_v1["model"],
    ).eval()

    b1_ckpt = tmp_path / "b1.pt"
    v1_ckpt = tmp_path / "v1.pt"
    for ckpt_p, mdl, cfg_i in ((b1_ckpt, model_b1, cfg_b1), (v1_ckpt, model_v1, cfg_v1)):
        torch.save(
            {
                "epoch": 1,
                "config": cfg_i,
                "model_state": mdl.state_dict(),
                "subject_map": ds_clean.subject_map,
                "channel_positions": ds_clean.channel_positions.tolist(),
                "text_embedding_config": cfg_i["text_embedding"],
                "window_seconds": 3.0,
                "baseline_seconds": 0.5,
                "clamp": 5.0,
            },
            ckpt_p,
        )

    rep = run_dascoli_comparison_evaluation(
        dataset="lpphk",
        model_specs=[("B1_BrainModule", b1_ckpt), ("B4_V1_NoShift", v1_ckpt)],
        event_table=dascoli_csv,
        protocol_name="test_lpphk",
        split="test",
        seed=0,
        vocab_sizes=(10,),
        shift_seconds=(-10.0,),
        preroll_seconds=55.0,
        min_gap_seconds=10.0,
        precision="fp32",
        include_full_vocab=True,
    )
    assert len(rep["summary_table"]) == 2
    assert rep["full_vocab"] is not None


def test_lpphk_missing_sentence_trigger_preserves_material_fingerprint() -> None:
    """验证单个受试者漏掉个别句触发时，仍保留同序材料文本行并显式标不可训练以通过事件表校验。"""
    from braindecoding.data.event_table import validate_event_table

    words_df = pd.DataFrame(
        [
            {"sid_clean": "1.003", "run": "run-01", "onset_rel_all": 0.1, "dur_clean": 0.3, "word_clean": "我", "normalized_word": "我", "raw_word_row": 0, "sent_order_idx": 0},
            {"sid_clean": "1.004", "run": "run-01", "onset_rel_all": 0.1, "dur_clean": 0.3, "word_clean": "好", "normalized_word": "好", "raw_word_row": 1, "sent_order_idx": 1},
            {"sid_clean": "1.117", "run": "run-02", "onset_rel_all": 0.1, "dur_clean": 0.3, "word_clean": "係", "normalized_word": "係", "raw_word_row": 2, "sent_order_idx": 2},
            {"sid_clean": "2.118", "run": "run-03", "onset_rel_all": 0.1, "dur_clean": 0.3, "word_clean": "佢", "normalized_word": "佢", "raw_word_row": 3, "sent_order_idx": 3},
            {"sid_clean": "4.001", "run": "run-04", "onset_rel_all": 0.1, "dur_clean": 0.3, "word_clean": "人", "normalized_word": "人", "raw_word_row": 4, "sent_order_idx": 4},
        ]
    )
    contract = word_window_contract()
    sc_full = {
        "run-01": {"duration_seconds": 30.0, "output_sample_count": 1500, "sentence_latencies_seconds": {"1.003": 5.0, "1.004": 10.0}},
        "run-02": {"duration_seconds": 30.0, "output_sample_count": 1500, "sentence_latencies_seconds": {"1.117": 5.0}},
        "run-03": {"duration_seconds": 30.0, "output_sample_count": 1500, "sentence_latencies_seconds": {"2.118": 5.0}},
        "run-04": {"duration_seconds": 30.0, "output_sample_count": 1500, "sentence_latencies_seconds": {"4.001": 5.0}},
    }
    sc_missing = {
        **sc_full,
        "run-01": {"duration_seconds": 30.0, "output_sample_count": 1500, "sentence_latencies_seconds": {"1.003": 5.0}},
    }
    rows_a, _ = build_subject_event_rows("sub-HK001", sc_full, words_df, contract=contract)
    rows_b, _ = build_subject_event_rows("sub-HK005", sc_missing, words_df, contract=contract)
    df = pd.DataFrame(rows_a + rows_b)
    df["是否可训练"] = df["是否可训练"].astype(bool)
    validate_event_table(df)
    missed = df[(df["受试者"] == "sub-HK005") & (~df["是否可训练"])]
    assert len(missed) == 1
    assert missed.iloc[0]["排除原因"] == "missing_sentence_trigger"
