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
    _resolve_pallier_subject_run_keys,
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

    sidecar = {
        "source_first_samp": 0,
        "source_sampling_rate_hz": 1000.0,
        "output_sampling_rate_hz": 50.0,
        "output_sample_count": 500,
    }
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
    assert frame["是否可训练"].tolist() == [True, True, True, True, True, False, True, True]
    assert frame["上下文编号"].iloc[0] == "pallier2025_read|run-01|sent-0000"
    assert frame["上下文编号"].iloc[6] == "pallier2025_read|run-01|sent-0001"
    assert frame["上下文编号"].iloc[7] == "pallier2025_read|run-01|sent-0001"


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

    def _fake_read_raw_fif(fif_path: str | Path):
        rng = np.random.default_rng(123)
        data = rng.standard_normal((8, 600)).astype(np.float64)
        ch_names = [f"MEG{i + 1:04d}" for i in range(8)]
        return data, {
            "source_h5_path": str(Path(fif_path).resolve()),
            "source_sampling_rate_hz": 50.0,
            "source_sample_count": 600,
            "source_first_samp": 0,
            "source_highpass_hz": 0.1,
            "source_lowpass_hz": 40.0,
            "channel_count": 8,
            "channel_names": ch_names,
            "channel_types": ["mag"] * 8,
            "channel_names_sha256": "fake_sha",
            "sensor_xyz": None,
        }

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
    events_csv = out_root / "events" / "events.csv"
    assert events_csv.is_file()
    df = pd.read_csv(events_csv, keep_default_na=False)
    assert sorted(df["受试者"].unique().tolist()) == ["sub-01", "sub-02"]
    assert set(df["数据划分"].unique().tolist()) == {"train", "val", "test"}
    assert "j'avais" in set(df["标准词"].tolist())
    assert "ans" in set(df["标准词"].tolist())
    assert not any(w.endswith((",", ".")) for w in df["标准词"].tolist())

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

    nb_path = PROJECT_ROOT / "scripts" / "colab" / "train_pallier_read.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    by_id = {c["id"]: "".join(c.get("source", [])) for c in nb["cells"]}
    assert "features_pallier2025_read_n10.tar" in by_id["pr-a3-cache-n10"]
    assert "features_pallier2025_read_n50.tar" in by_id["pr-a4-cache-n50-resumable"]
    assert "--no-siamese-debiased" in by_id["pr-b4-train-protocol-b"]
    assert "--no-siamese-debiased" in by_id["pr-b5-train-protocol-a"]
    assert "--dataset pallier2025_read" in by_id["pr-b6-eval-dual-protocol"]
