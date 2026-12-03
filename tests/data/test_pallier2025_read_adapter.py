"""LittlePrinceRead (OpenNeuro ds007524 / pallier2025_read) 适配器、配置与双协议流程测试。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from braindecoding import cli
from braindecoding.config import PROJECT_ROOT
from braindecoding.data.dascoli_sequence_split import (
    derive_dascoli_event_table_file,
    ensure_pallier_extra_info_files,
)
from braindecoding.data.derived_cache import canonical_cache_paths
from braindecoding.data.pnpl_dataset_adapter import (
    PALLIER2025_OPENNEURO_S3_BASE,
    PALLIER2025_READ_OPENNEURO_S3_BASE,
    SUPPORTED_DATASETS,
    _normalize_dataset_name,
    _normalize_token,
    _pallier_openneuro_url,
    _read_raw_fif_continuous_meg,
    _read_raw_fif_sti101_triggers,
    _resolve_pallier_subject_run_keys,
    align_pallier_read_words_to_sti101,
    align_pallier_words_to_extra_info,
    extract_run_word_events,
    load_pallier_extra_info_file,
    materialize_pnpl_dataset,
    open_pnpl_dataset,
    recording_identifier,
    resolve_split_and_unit,
)
from braindecoding.training.workflow_runner import (
    DATASETS,
    build_workflow_config,
    canonical_subjects_for_dataset,
    run_cache_workflow,
    verify_cache_ready,
)
from scripts import cache_archive


def test_pallier2025_read_registration_and_s3_urls() -> None:
    assert "pallier2025_read" in SUPPORTED_DATASETS
    assert "pallier2025_read" in DATASETS
    assert "pallier2025_read" in cli.MEG_DATASET_CHOICES
    assert cache_archive.MODALITY_TO_DATASET["pallier2025_read"] == "pallier2025_read"
    assert cache_archive.MODALITY_TO_DATASET["littleprince_read"] == "pallier2025_read"

    for alias in ("pallier2025_read", "pallier_read", "littleprince_read"):
        assert _normalize_dataset_name(alias) == "pallier2025_read"

    paths = canonical_cache_paths("pallier2025_read")
    assert paths["event_table"] == "data/cache/derived/pallier2025_read/events/events.csv"
    assert paths["meg_dir"] == "data/cache/derived/pallier2025_read/signals/meg_50hz"
    assert (
        paths["text_embeddings"]
        == "data/cache/derived/pallier2025_read/text/t5_large_layer_0_5/embeddings.npz"
    )

    fallback_subs = canonical_subjects_for_dataset(
        "pallier2025_read", event_table_path=Path("/nonexistent/events.csv")
    )
    assert len(fallback_subs) == 50
    assert fallback_subs[0] == "sub-01"
    assert fallback_subs[-1] == "sub-50"

    assert _pallier_openneuro_url(
        "sourcedata/task-read_run-01_extra_info.tsv",
        dataset_name="pallier2025_read",
    ) == f"{PALLIER2025_READ_OPENNEURO_S3_BASE}/sourcedata/task-read_run-01_extra_info.tsv"
    assert _pallier_openneuro_url(
        "sourcedata/task-listen_run-01_extra_info.tsv",
    ) == f"{PALLIER2025_OPENNEURO_S3_BASE}/sourcedata/task-listen_run-01_extra_info.tsv"

    rks = _resolve_pallier_subject_run_keys(
        "sub-01",
        sessions=None,
        runs=None,
        tasks=None,
        include_run_keys=None,
        exclude_run_keys=None,
        default_task="read",
    )
    assert len(rks) == 9
    assert rks[0] == ("01", "01", "read", "01")
    assert recording_identifier("pallier2025_read", rks[0]) == "pallier2025_read|sub-01|run-01"
    assert resolve_split_and_unit("pallier2025_read", ("01", "01", "read", "01")) == (
        "train",
        "pallier2025_read|run-01",
    )
    assert resolve_split_and_unit("pallier2025_read", ("01", "01", "read", "07")) == (
        "val",
        "pallier2025_read|run-07",
    )
    assert resolve_split_and_unit("pallier2025_read", ("01", "01", "read", "09")) == (
        "test",
        "pallier2025_read|run-09",
    )

    with pytest.raises(ValueError, match="ds007524"):
        open_pnpl_dataset("pallier2025_read", Path("."), download=False)


def test_pallier2025_read_punctuation_and_extra_info_alignment(tmp_path: Path) -> None:
    assert _normalize_token("Lorsque", preserve_accents=True, strip_punctuation=True) == "lorsque"
    assert _normalize_token("j'avais", preserve_accents=True, strip_punctuation=True) == "j'avais"
    assert _normalize_token("ans,", preserve_accents=True, strip_punctuation=True) == "ans"
    assert _normalize_token("vécues.", preserve_accents=True, strip_punctuation=True) == "vécues"
    assert _normalize_token("peut-être,", preserve_accents=True, strip_punctuation=True) == "peut-être"
    assert _normalize_token("«—»", preserve_accents=True, strip_punctuation=True) == ""
    # Listen 默认口径保持原样不变
    assert _normalize_token("forêt", preserve_accents=True) == "forêt"

    raw_root = tmp_path / "raw_read"
    meg_dir = raw_root / "sub-01" / "ses-01" / "meg"
    src_dir = raw_root / "sourcedata"
    meg_dir.mkdir(parents=True)
    src_dir.mkdir(parents=True)

    events_path = meg_dir / "sub-01_ses-01_task-read_run-01_events.tsv"
    pd.DataFrame(
        {
            "onset": [0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 3.0, 3.3],
            "duration": [0.27] * 8,
            "trial_type": ["word"] * 8,
            "stimulus": [
                "Lorsque",
                "j'avais",
                "six",
                "ans,",
                "vécues.",
                "«",
                "Ça",
                "représentait",
            ],
        }
    ).to_csv(events_path, sep="\t", index=False)

    extra_path = src_dir / "task-read_run-01_extra_info.tsv"
    pd.DataFrame(
        {
            "word": ["Lorsque", "javais", "six", "ans", "vécues", "Ça", "représentait"],
            "onset": [0.7, 1.05, 1.4, 1.75, 2.1, 2.45, 2.8],
            "duration": [0.3] * 7,
            "sequence_id": [0, 0, 0, 0, 0, 1, 1],
        }
    ).to_csv(extra_path, index=False)

    extra_df = load_pallier_extra_info_file(extra_path)
    assert extra_df is not None
    align_ok = align_pallier_words_to_extra_info(
        ["lorsque", "j'avais", "six", "ans", "vécues", "ça", "représentait"],
        extra_df,
        ignore_apostrophe_hyphen=True,
    )
    assert align_ok["aligned"] is True
    assert align_ok["match_ratio"] == pytest.approx(1.0)
    assert align_ok["sequence_ids"] == [0, 0, 0, 0, 0, 1, 1]

    raw_stimuli = [
        "Lorsque",
        "j'avais",
        "six",
        "ans,",
        "vécues.",
        "«",
        "Ça",
        "représentait",
    ]
    # 模拟真实 ds007524：first_samp=22000 (22s)、+2048 偏移、开场标记 code=1，真实 SOA=267ms（而非 events.tsv 的假 0.7..3.3s）
    trig_samples = [23132] + [23752 + idx * 267 for idx in range(len(raw_stimuli))]
    trig_codes = [2049] + [2048 + len(w) for w in raw_stimuli]
    sidecar = {
        "source_first_samp": 22000,
        "source_sampling_rate_hz": 1000.0,
        "output_sampling_rate_hz": 50.0,
        "output_sample_count": 500,
        "sti101_triggers": {
            "channel": "STI101",
            "present": True,
            "sfreq": 1000.0,
            "first_samp": 22000,
            "samples": trig_samples,
            "codes": [c - 2048 for c in trig_codes],
            "count": len(trig_samples),
        },
    }
    # 缺少 STI101 触发元数据时必须硬拒绝，防止误用 ds007524 静态模板时间轴
    with pytest.raises(ValueError, match="STI101"):
        extract_run_word_events(
            "pallier2025_read",
            events_path,
            run_key=("01", "01", "read", "01"),
            split="train",
            split_unit="pallier2025_read|run-01",
            signal_metadata={k: v for k, v in sidecar.items() if k != "sti101_triggers"},
            signal_relpath="sub-01/sub-01_ses-01_task-read_run-01_meg.npy",
            corpus_name="littleprince_read",
            pnpl_dataset=SimpleNamespace(data_path=str(raw_root)),
        )

    frame = extract_run_word_events(
        "pallier2025_read",
        events_path,
        run_key=("01", "01", "read", "01"),
        split="train",
        split_unit="pallier2025_read|run-01",
        signal_metadata=sidecar,
        signal_relpath="sub-01/sub-01_ses-01_task-read_run-01_meg.npy",
        corpus_name="littleprince_read",
        pnpl_dataset=SimpleNamespace(data_path=str(raw_root)),
    )
    assert frame["标准词"].tolist() == [
        "lorsque",
        "j'avais",
        "six",
        "ans",
        "vécues",
        "",
        "ça",
        "représentait",
    ]
    assert frame["开始时间"].iloc[0] == pytest.approx(23.752)
    assert frame["开始时间"].iloc[1] == pytest.approx(24.019)
    assert frame["是否可训练"].tolist() == [True, True, True, True, True, False, True, True]
    assert frame["上下文编号"].iloc[0] == "pallier2025_read|run-01|sent-0000"
    assert frame["上下文编号"].iloc[6] == "pallier2025_read|run-01|sent-0001"
    assert frame["上下文编号"].iloc[7] == "pallier2025_read|run-01|sent-0001"


def test_pallier2025_read_sti101_real_fif_extraction_and_unaligned_guard(
    tmp_path: Path,
) -> None:
    import mne

    sfreq = 1000.0
    n_samples = 6000
    rng = np.random.default_rng(7)
    meg_data = rng.standard_normal((4, n_samples)) * 1e-12
    # 模拟 bit-11 (2048) 常高基线 + 开场脉冲 (2049) + 12 个词触发脉冲（其中第 10 个词模拟引号长度差异）
    words = [
        "Lorsque",
        "j'avais",
        "six",
        "ans,",
        "j'ai",
        "vu,",
        "une",
        "fois,",
        "une",
        'loin..."',
        "dans",
        "un",
    ]
    stim = np.full((1, n_samples), 2048.0, dtype=np.float64)
    stim[0, 300:310] = 2049.0  # run start marker (code=1)
    expected_word_samples: list[int] = []
    for idx, word in enumerate(words):
        pos = 800 + idx * 267
        expected_word_samples.append(pos)
        code = 11 if word == 'loin..."' else len(word)
        stim[0, pos : pos + 10] = float(2048 + code)

    info = mne.create_info(
        ch_names=["MEG0111", "MEG0112", "MEG0121", "MEG0122", "STI101"],
        sfreq=sfreq,
        ch_types=["mag", "grad", "mag", "grad", "stim"],
    )
    raw = mne.io.RawArray(np.vstack([meg_data, stim]), info, first_samp=1500, verbose="ERROR")
    fif_path = tmp_path / "sub-02_ses-01_task-read_run-01_meg.fif"
    raw.save(fif_path, overwrite=True, verbose="ERROR")

    data_meg, meta = _read_raw_fif_continuous_meg(fif_path, include_sti101=True)
    assert data_meg.shape == (4, n_samples)
    assert meta["source_first_samp"] == 1500
    assert "sti101_triggers" in meta
    trig_only = _read_raw_fif_sti101_triggers(fif_path)
    assert trig_only["samples"] == meta["sti101_triggers"]["samples"]
    assert trig_only["codes"] == meta["sti101_triggers"]["codes"]
    assert trig_only["first_samp"] == 1500
    assert trig_only["raw_code_max"] == 2048 + 11

    align = align_pallier_read_words_to_sti101(words, trig_only)
    assert align["aligned"] is True
    assert align["matched_count"] == 11
    assert align["total_words"] == 12
    assert align["matched_mask"][9] is False
    assert all(align["matched_mask"][i] for i in range(12) if i != 9)
    assert align["onsets_seconds"][0] == pytest.approx((1500 + expected_word_samples[0]) / sfreq)
    assert align["onsets_seconds"][11] == pytest.approx((1500 + expected_word_samples[11]) / sfreq)
    # 未命中词的展示时间戳保持严格单调递增
    assert np.all(np.diff(align["onsets_seconds"]) > 0.0)

    # 匹配率低于 90% 时必须拒绝整条录音，避免错位训练
    bad_align = align_pallier_read_words_to_sti101(
        words,
        {"samples": [1500, 1800], "codes": [7, 7], "sfreq": 1000.0},
    )
    assert bad_align["aligned"] is False
    assert bad_align["onsets_seconds"] is None

    ev_path = tmp_path / "sub-02_ses-01_task-read_run-01_events.tsv"
    pd.DataFrame(
        {
            "onset": [0.7 + 0.3 * i for i in range(len(words))],
            "duration": [0.225] * len(words),
            "trial_type": ["word"] * len(words),
            "stimulus": words,
        }
    ).to_csv(ev_path, sep="\t", index=False)
    with pytest.warns(RuntimeWarning, match="STI101 触发对齐率不足"):
        bad_frame = extract_run_word_events(
            "pallier2025_read",
            ev_path,
            run_key=("02", "01", "read", "01"),
            split="train",
            split_unit="pallier2025_read|run-01",
            signal_metadata={
                "source_first_samp": 1500,
                "source_sampling_rate_hz": 1000.0,
                "output_sampling_rate_hz": 50.0,
                "output_sample_count": 300,
                "sti101_triggers": {"samples": [1500, 1800], "codes": [7, 7], "sfreq": 1000.0},
            },
            signal_relpath="sub-02/sub-02_ses-01_task-read_run-01_meg.npy",
        )
    assert not bad_frame["是否可训练"].any()
    assert all("STI101 触发对齐率不足" in r for r in bad_frame["排除原因"].tolist())


def test_pallier2025_read_offline_materialize_and_dascoli_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_root = tmp_path / "raw_ds007524"
    out_root = tmp_path / "derived" / "pallier2025_read"
    src_dir = raw_root / "sourcedata"
    src_dir.mkdir(parents=True)

    words_by_run = {
        "01": [
            ("Lorsque", "Lorsque", 0),
            ("j'avais", "javais", 0),
            ("six", "six", 0),
            ("ans,", "ans", 0),
            ("Ça", "Ça", 1),
            ("représentait", "représentait", 1),
            ("un", "un", 1),
            ("boa.", "boa", 1),
        ],
        "07": [
            ("Dessine-moi", "Dessinemoi", 0),
            ("un", "un", 0),
            ("mouton,", "mouton", 0),
            ("dit-il.", "ditil", 0),
            ("J'ai", "Jai", 1),
            ("sauté", "sauté", 1),
            ("sur", "sur", 1),
            ("pied.", "pied", 1),
        ],
        "08": [
            ("Les", "Les", 0),
            ("grandes", "grandes", 0),
            ("personnes", "personnes", 0),
            ("aiment", "aiment", 0),
            ("les", "les", 1),
            ("chiffres.", "chiffres", 1),
            ("C'est", "Cest", 1),
            ("ainsi.", "ainsi", 1),
        ],
    }

    for rn, tokens in words_by_run.items():
        pd.DataFrame(
            {
                "word": [t[1] for t in tokens],
                "onset": [0.7 + 0.35 * idx for idx in range(len(tokens))],
                "duration": [0.3] * len(tokens),
                "sequence_id": [t[2] for t in tokens],
            }
        ).to_csv(src_dir / f"task-read_run-{rn}_extra_info.tsv", index=False)

    for sub in ("01", "02"):
        meg_dir = raw_root / f"sub-{sub}" / "ses-01" / "meg"
        meg_dir.mkdir(parents=True)
        for rn, tokens in words_by_run.items():
            raw_fif = meg_dir / f"sub-{sub}_ses-01_task-read_run-{rn}_meg.fif"
            raw_fif.write_bytes(b"FAKE_FIF")
            ev_tsv = meg_dir / f"sub-{sub}_ses-01_task-read_run-{rn}_events.tsv"
            pd.DataFrame(
                {
                    "onset": [0.7 + 0.3 * idx for idx in range(len(tokens))],
                    "duration": [0.27] * len(tokens),
                    "trial_type": ["word"] * len(tokens),
                    "stimulus": [t[0] for t in tokens],
                }
            ).to_csv(ev_tsv, sep="\t", index=False)

    def _fake_sti101_for_fif(fif_path: str | Path) -> dict[str, object]:
        name = Path(fif_path).name
        run_num = next(rn for rn in words_by_run if f"run-{rn}_" in name)
        tokens = words_by_run[run_num]
        # 构造与 events.tsv 模板时间完全不同的真实硬件触发（first_samp=1000 @ 50Hz => 20.0s，SOA=0.26s）
        samples = [1005] + [1025 + idx * 13 for idx in range(len(tokens))]
        codes = [1] + [len(t[0]) for t in tokens]
        return {
            "channel": "STI101",
            "present": True,
            "sfreq": 50.0,
            "first_samp": 1000,
            "samples": samples,
            "codes": codes,
            "raw_code_max": max(codes),
            "count": len(samples),
        }

    def _fake_read_raw_fif(fif_path: str | Path, *, include_sti101: bool = False):
        rng = np.random.default_rng(123)
        data = rng.standard_normal((8, 600)).astype(np.float64)
        ch_names = [f"MEG{i + 1:04d}" for i in range(8)]
        meta = {
            "source_h5_path": str(Path(fif_path).resolve()),
            "source_sampling_rate_hz": 50.0,
            "source_sample_count": 600,
            "source_first_samp": 1000,
            "source_highpass_hz": 0.1,
            "source_lowpass_hz": 40.0,
            "channel_count": 8,
            "channel_names": ch_names,
            "channel_types": ["mag"] * 8,
            "channel_names_sha256": "fake_sha",
            "sensor_xyz": None,
        }
        if include_sti101:
            meta["sti101_triggers"] = _fake_sti101_for_fif(fif_path)
        return data, meta

    monkeypatch.setattr(
        "braindecoding.data.pnpl_dataset_adapter._read_raw_fif_continuous_meg",
        _fake_read_raw_fif,
    )

    summary = materialize_pnpl_dataset(
        "pallier2025_read",
        raw_root,
        out_root,
        split_policy="simpleb2t",
        subjects=["sub-01", "sub-02"],
        runs=["01", "07", "08"],
        download=False,
        cleanup_raw=True,
        show_progress=False,
    )
    assert summary["dataset"] == "pallier2025_read"
    assert summary["recording_count"] == 6
    assert summary["cleaned_raw_files"] == 6
    assert summary["backfilled_sti101_recordings"] == 0
    events_csv = out_root / "events" / "events.csv"
    assert events_csv.is_file()
    df = pd.read_csv(events_csv, keep_default_na=False)
    assert sorted(df["受试者"].unique().tolist()) == ["sub-01", "sub-02"]
    assert set(df["数据划分"].unique().tolist()) == {"train", "val", "test"}
    assert "j'avais" in set(df["标准词"].tolist())
    assert "ans" in set(df["标准词"].tolist())
    assert not any(w.endswith((",", ".")) for w in df["标准词"].tolist())
    # 验证开始时间已采用 STI101 真实触发（1025 / 50.0 = 20.5s），而非 events.tsv 假模板 0.7s
    assert df["开始时间"].min() == pytest.approx(20.5)
    assert df["是否可训练"].astype(bool).all()

    # 验证旧版缓存（已有 50Hz .npy 但 sidecar 缺 sti101_triggers）走零重滤快速回补路径
    sidecars = sorted((out_root / "signals" / "meg_50hz").rglob("*_meg.json"))
    assert len(sidecars) == 6
    orig_npy_shas = {}
    for sc_path in sidecars:
        payload = json.loads(sc_path.read_text(encoding="utf-8"))
        assert "sti101_triggers" in payload
        orig_npy_shas[sc_path.name] = payload["output_sha256"]
        payload.pop("sti101_triggers")
        sc_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for sub in ("01", "02"):
        meg_dir = raw_root / f"sub-{sub}" / "ses-01" / "meg"
        for rn in words_by_run:
            (meg_dir / f"sub-{sub}_ses-01_task-read_run-{rn}_meg.fif").write_bytes(b"FAKE_FIF")

    def _forbid_full_meg_read(*args, **kwargs):
        raise AssertionError("已有 50Hz .npy 时不应重新加载/滤波 306 路 MEG 数据")

    monkeypatch.setattr(
        "braindecoding.data.pnpl_dataset_adapter._read_raw_fif_continuous_meg",
        _forbid_full_meg_read,
    )
    monkeypatch.setattr(
        "braindecoding.data.pnpl_dataset_adapter._read_raw_fif_sti101_triggers",
        _fake_sti101_for_fif,
    )

    backfill_summary = materialize_pnpl_dataset(
        "pallier2025_read",
        raw_root,
        out_root,
        split_policy="simpleb2t",
        subjects=["sub-01", "sub-02"],
        runs=["01", "07", "08"],
        download=False,
        cleanup_raw=True,
        show_progress=False,
    )
    assert backfill_summary["materialized_recordings"] == 0
    assert backfill_summary["reused_recordings"] == 6
    assert backfill_summary["backfilled_sti101_recordings"] == 6
    assert backfill_summary["cleaned_raw_files"] == 6
    for sc_path in sidecars:
        payload = json.loads(sc_path.read_text(encoding="utf-8"))
        assert "sti101_triggers" in payload
        assert payload["output_sha256"] == orig_npy_shas[sc_path.name]

    found_extra = ensure_pallier_extra_info_files(
        src_dir, runs=("01", "07", "08"), dataset="pallier2025_read"
    )
    assert sorted(found_extra.keys()) == ["01", "07", "08"]

    derived = derive_dascoli_event_table_file(
        dataset="pallier2025_read",
        source_event_table=events_csv,
        extra_info_dir=src_dir,
        update_source_event_table=True,
        force=True,
    )
    assert derived["status"] == "created"
    assert derived["extra_info_repair"]["recordings_unaligned_fallback"] == 0
    assert derived["cross_split_sentence_text_overlap"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }


def test_pallier2025_read_run_cache_workflow_triggers_backfill_when_sti101_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root_dir = tmp_path / "cache"
    read_root = cache_root_dir / "pallier2025_read"
    meg_dir = read_root / "signals" / "meg_50hz" / "sub-01"
    events_dir = read_root / "events"
    text_dir = read_root / "text" / "t5_large_layer_0_5"
    meg_dir.mkdir(parents=True)
    events_dir.mkdir(parents=True)
    text_dir.mkdir(parents=True)

    # 写入已有 events.csv、.npy、embeddings.npz，但 sidecar 缺少 sti101_triggers（模拟旧版归档解包）
    npy_path = meg_dir / "sub-01_ses-01_task-read_run-01_meg.npy"
    np.save(npy_path, np.zeros((4, 200), dtype=np.float32))
    sc_path = npy_path.with_suffix(".json")
    sc_path.write_text(
        json.dumps({"recording_id": "pallier2025_read|sub-01|run-01"}, ensure_ascii=False),
        encoding="utf-8",
    )
    events_path = events_dir / "events.csv"
    pd.DataFrame(
        {
            "事件编号": ["e0", "e1"],
            "受试者": ["sub-01", "sub-01"],
            "记录编号": ["pallier2025_read|sub-01|run-01"] * 2,
            "材料编号": ["pallier2025_read|run-01"] * 2,
            "划分单元": ["pallier2025_read|run-01", "pallier2025_read|run-07"],
            "记录内序号": [0, 1],
            "词": ["Lorsque", "six"],
            "标准词": ["lorsque", "six"],
            "开始时间": [0.7, 1.0],
            "结束时间": [0.97, 1.27],
            "上下文编号": ["pallier2025_read|run-01|sent-0000"] * 2,
            "数据划分": ["train", "val"],
            "是否可训练": [True, True],
            "排除原因": ["", ""],
            "信号相对路径": ["sub-01/sub-01_ses-01_task-read_run-01_meg.npy"] * 2,
        }
    ).to_csv(events_path, index=False)

    monkeypatch.setenv("BRAINDECODING_CACHE_DIR", str(cache_root_dir))
    monkeypatch.setenv("BRAINDECODING_RESULTS_DIR", str(tmp_path / "results"))
    cfg, _ = build_workflow_config(
        "pallier2025_read",
        config_path="configs/training/pallier2025_read_word_encoder.yaml",
        subjects=["sub-01"],
        mode="cache",
    )
    from braindecoding.data import text_embeddings as text_data

    emb_path = Path(cfg["cache"]["text_embeddings"])
    text_data.save_text_embedding_cache(
        emb_path,
        ["lorsque", "six"],
        np.ones((2, 1024), dtype=np.float32),
        cfg["text_embedding"],
    )

    # verify_cache_ready 必须因缺少 STI101 硬件触发拒绝直接进入训练
    with pytest.raises(FileNotFoundError, match="STI101"):
        verify_cache_ready(cfg, splits=("train", "val"))

    # run_cache_workflow 不可因旧 events.csv 存在而短路，必须调用 materialize_pnpl_dataset(force=False)
    called: list[dict] = []

    def _fake_materialize(ds_name, raw_root, out_root, **kwargs):
        called.append({"ds_name": ds_name, "force": kwargs.get("force")})
        sc_obj = json.loads(sc_path.read_text(encoding="utf-8"))
        sc_obj["sti101_triggers"] = {
            "channel": "STI101",
            "present": True,
            "sfreq": 1000.0,
            "first_samp": 0,
            "samples": [700, 1000],
            "codes": [7, 3],
            "count": 2,
        }
        sc_path.write_text(json.dumps(sc_obj, ensure_ascii=False), encoding="utf-8")
        return {"recording_count": 1, "backfilled_sti101_recordings": 1}

    monkeypatch.setattr(
        "braindecoding.data.pnpl_dataset_adapter.materialize_pnpl_dataset",
        _fake_materialize,
    )
    report = run_cache_workflow(
        "pallier2025_read",
        subjects=["sub-01"],
        pnpl_root=tmp_path / "raw",
        download=False,
        cleanup_raw=True,
        show_progress=False,
    )
    assert len(called) == 1
    assert called[0] == {"ds_name": "pallier2025_read", "force": False}
    assert report["status"] == "cache_ready"
    assert report["cache_verification"]["verified_recording_count"] == 1


def test_pallier2025_read_configs_and_colab_notebook() -> None:
    cfg_a_word, _ = build_workflow_config(
        "pallier2025_read",
        config_path="configs/training/pallier2025_read_word_encoder.yaml",
        seed=0,
    )
    assert cfg_a_word["experiment"]["dataset"] == "pallier2025_read"
    assert cfg_a_word["dataset"]["window_seconds"] == pytest.approx(1.0)
    assert cfg_a_word["training"]["early_stop_metric"] == "vocab250"
    assert "pallier2025_read" in cfg_a_word["cache"]["event_table"]
    assert "pallier2025_full" not in cfg_a_word["cache"]["event_table"]

    cfg_b_word, _ = build_workflow_config(
        "pallier2025_read",
        config_path="configs/training/pallier2025_read_dascoli_word_encoder.yaml",
        seed=0,
    )
    assert cfg_b_word["experiment"]["dataset"] == "pallier2025_read"
    assert cfg_b_word["dataset"]["window_seconds"] == pytest.approx(3.0)
    assert cfg_b_word["training"]["precision"] == "fp32"
    assert cfg_b_word["training"]["batch_size"] == 128
    assert cfg_b_word["training"]["learning_rate"] == pytest.approx(1.0e-4)
    assert cfg_b_word["training"]["early_stop_metric"] == "vocab250"
    assert Path(cfg_b_word["cache"]["event_table"]).as_posix().endswith(
        "pallier2025_read/events/events_dascoli_80_10_10.csv"
    )

    for cfg_rel, expected_win in (
        ("configs/training/siamese_debiased/pallier2025_read_salience_additive_context.yaml", 1.0),
        ("configs/training/siamese_debiased/pallier2025_read_dascoli_salience_additive_context.yaml", 3.0),
    ):
        cfg_ctx, _ = build_workflow_config(
            "pallier2025_read",
            config_path=cfg_rel,
            siamese_debiased=False,
            seed=0,
        )
        assert cfg_ctx["experiment"]["dataset"] == "pallier2025_read"
        assert cfg_ctx["dataset"]["window_seconds"] == pytest.approx(expected_win)
        assert cfg_ctx["model"]["transformer"]["architecture"] == "salience_gated_additive"
        assert cfg_ctx["training"]["early_stop_metric"] == "vocab250"
        assert cfg_ctx["siamese_debiased"]["enabled"] is False
        assert cfg_ctx["siamese_debiased"]["preextract_frozen_cnn"] is True
        assert "pallier2025_read" in cfg_ctx["cache"]["meg_dir"]
        assert "pallier2025_full" not in cfg_ctx["cache"]["meg_dir"]

    for ds_name, cfg_rel, parent_rel in (
        (
            "pallier2025_full",
            "configs/training/pallier2025_full_protocol_b_salience_additive_noshift.yaml",
            "configs/training/siamese_debiased/pallier2025_full_dascoli_salience_additive_context.yaml",
        ),
        (
            "pallier2025_read",
            "configs/training/pallier2025_read_protocol_b_salience_additive_noshift.yaml",
            "configs/training/siamese_debiased/pallier2025_read_dascoli_salience_additive_context.yaml",
        ),
    ):
        cfg_primary, _ = build_workflow_config(
            ds_name,
            config_path=cfg_rel,
            seed=0,
        )
        cfg_parent_noshift, _ = build_workflow_config(
            ds_name,
            config_path=parent_rel,
            seed=0,
            siamese_debiased=False,
        )
        assert cfg_primary["experiment"]["dataset"] == ds_name
        assert cfg_primary["dataset"]["split_policy"] == "dascoli_sequence_hash"
        assert cfg_primary["dataset"]["window_seconds"] == pytest.approx(3.0)
        assert cfg_primary["dataset"]["baseline_seconds"] == pytest.approx(0.5)
        assert cfg_primary["dataset"]["clamp"] == pytest.approx(5.0)
        assert cfg_primary["model"]["transformer"]["architecture"] == "salience_gated_additive"
        assert cfg_primary["model"]["transformer"]["residual_max_norm"] == pytest.approx(0.65)
        assert cfg_primary["training"]["early_stop_metric"] == "vocab250"
        assert cfg_primary["training"]["freeze_brain_encoder_epochs"] >= cfg_primary["training"]["epochs"]
        assert cfg_primary["siamese_debiased"]["enabled"] is False
        assert cfg_primary["siamese_debiased"]["preextract_frozen_cnn"] is True
        assert cfg_primary["siamese_debiased"] == cfg_parent_noshift["siamese_debiased"]
        assert cfg_primary["model"] == cfg_parent_noshift["model"]
        assert cfg_primary["dataset"] == cfg_parent_noshift["dataset"]
        assert Path(cfg_primary["cache"]["event_table"]).as_posix().endswith(
            f"{ds_name}/events/events_dascoli_80_10_10.csv"
        )
        # 显式 CLI 传入 debias_mode 仍优先覆写 YAML enabled: false
        cfg_cli_override, _ = build_workflow_config(
            ds_name,
            config_path=cfg_rel,
            seed=0,
            debias_mode="null_space",
        )
        assert cfg_cli_override["siamese_debiased"]["enabled"] is True

    nb_path = PROJECT_ROOT / "scripts" / "colab" / "train_pallier_read.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    by_id = {c["id"]: "".join(c.get("source", [])) for c in nb["cells"]}
    assert "features_pallier2025_read_n10.tar" in by_id["pr-a3-cache-n10"]
    assert "sti101_triggers" in by_id["pr-a3-cache-n10"]
    assert "sync && sleep 15" in by_id["pr-a3-cache-n10"]
    assert "features_pallier2025_read_n50.tar" in by_id["pr-a4-cache-n50-resumable"]
    assert "sti101_triggers" in by_id["pr-a4-cache-n50-resumable"]
    assert "sync && sleep 15" in by_id["pr-a4-cache-n50-resumable"]
    assert "flush_and_unmount" in by_id["pr-a5-flush-drive"]
    assert "sti101_triggers" in by_id["pr-b3-unpack-and-split"]
    assert "--no-siamese-debiased" in by_id["pr-b4-train-protocol-b"]
    assert "--no-siamese-debiased" in by_id["pr-b5-train-protocol-a"]
    assert "--dataset pallier2025_read" in by_id["pr-b6-eval-dual-protocol"]
