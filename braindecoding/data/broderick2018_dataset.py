"""Broderick 2018 自然语音 128 导联 BioSemi EEG 数据集精简物化与清单模块。

运行时词窗切取、Pre-Roll 因果错位与 BioSemi-128 坐标解析统一复用
``braindecoding.data.word_window_dataset.WordWindowDataset``；本模块仅保留：
1. 冻结常量、``run_split.json`` 校验与信号预处理契约；
2. 从 Dryad ``doi:10.5061/dryad.070jc``（``Subject1..19_Run1..20.mat``）与
   Gentle 对齐 / 标点原文重建标准 50 Hz 派生缓存的物化入口，与云盘已有
   ``features_broderick2018.tar`` 保持完全同构。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from braindecoding.config import PROJECT_ROOT
from braindecoding.data import text_embeddings as text_data
from braindecoding.data.derived_cache import (
    sha256_file,
    stable_sha256,
    write_event_product,
)
from braindecoding.data.event_table import (
    CORE_EVENT_COLUMNS,
    align_text_sequences,
    validate_event_table,
)
from braindecoding.data.sensor_coordinates import (
    BIOSEMI128_CHANNEL_NAMES,
    biosemi128_channel_positions,
)
from braindecoding.data.word_window_dataset import (
    broderick_eeg_signal_paths,
    channel_names_sha256,
)

DATASET_ID = "broderick2018"
RAW_DATASET_NAME = "Broderick2018-NaturalSpeech-EEG"
DRYAD_DOI = "10.5061/dryad.070jc"
CORE_SCOPE = "broderick2018_all_subjects_word_v1"
RUN_SPLIT_SALT = "broderick2018-main-run-split-v1"

SUBJECTS: tuple[str, ...] = tuple(f"sub-{index:02d}" for index in range(1, 20))
RUNS: tuple[str, ...] = tuple(f"run-{index:02d}" for index in range(1, 21))
EXPECTED_RUN_COUNT = 20
TRAIN_RUN_COUNT = 16
VAL_RUN_COUNT = 2
TEST_RUN_COUNT = 2

EEG_CHANNEL_COUNT = 128
MASTOID_CHANNEL_COUNT = 2
CHANNEL_NAMES_SHA256 = channel_names_sha256(BIOSEMI128_CHANNEL_NAMES)

SOURCE_SAMPLING_RATE_HZ = 128.0
TARGET_SAMPLING_RATE_HZ = 50.0
FILTER_LOW_HZ = 0.1
FILTER_HIGH_HZ = 40.0

WINDOW_CONTRACT_VERSION = "word_1s_support_3s_baseline_0p5_v1"
WINDOW_START_OFFSET_SECONDS = 0.0
WINDOW_SECONDS = 3.0
ELIGIBILITY_WINDOW_SECONDS = 3.0
BASELINE_SECONDS = 0.5
CLAMP = 5.0

DEFAULT_MAX_CONTEXT_WORDS = 128
DEFAULT_SILENCE_GAP_SECONDS = 0.45
DEFAULT_MIN_MATCHED_WORDS = 450

PERSISTED_COLUMNS: tuple[str, ...] = (
    *CORE_EVENT_COLUMNS,
    "运行编号",
    "时长",
    "窗口开始",
    "窗口结束",
    "对齐词索引",
    "原始句子编号",
    "是否内容词",
)

_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])(?:["\'\)\]]+)?\s+')
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)
    return target


def _write_array_atomic(path: str | Path, array: np.ndarray) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp.npy")
    np.save(temporary, np.ascontiguousarray(array))
    os.replace(temporary, target)
    return target


def _validate_self_hash(payload: Mapping[str, Any], *, path: str | Path) -> dict[str, Any]:
    body = dict(payload)
    recorded = body.pop("manifest_sha256", None) or body.pop("artifact_sha256", None)
    if stable_sha256(body) != recorded:
        raise ValueError(f"文件自摘要不一致：{path}")
    return dict(payload)


def normalize_english_word(word: Any) -> str:
    """规范化英文词型：仅保留字母数字、连字符 '-' 与撇号 '\'' 并转小写。"""
    if pd.isna(word):
        return ""
    return text_data.normalize_word(str(word))


def subject_to_raw_name(subject: str) -> str:
    """将标准受试者编号 ``sub-01`` 转换为 Dryad 目录名 ``Subject1``。"""
    text = str(subject).strip()
    if text.startswith("sub-"):
        return f"Subject{int(text.split('-', 1)[1])}"
    if text.startswith("Subject"):
        return text
    raise ValueError(f"无法识别 Broderick2018 subject：{subject!r}")


def run_to_raw_index(run: str) -> int:
    """将标准运行编号 ``run-01`` 转换为 1-based 整数 ``1``。"""
    text = str(run).strip()
    if text.startswith("run-"):
        return int(text.split("-", 1)[1])
    if text.startswith("Run"):
        return int(text[3:])
    raise ValueError(f"无法识别 Broderick2018 run：{run!r}")


def _resolve_existing_candidate(candidates: Sequence[Path]) -> Path:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def recording_paths(raw_root: str | Path, subject: str, run: str) -> dict[str, Path | None]:
    """解析 Broderick2018 单个 ``(subject, run)`` 的原始 ``.mat``、align JSON 与原文 txt 路径。"""
    root = Path(raw_root)
    raw_subject = subject_to_raw_name(subject)
    raw_run = run_to_raw_index(run)
    mat_candidates = (
        root / "Natural Speech" / "EEG" / raw_subject / f"{raw_subject}_Run{raw_run}.mat",
        root / "EEG" / raw_subject / f"{raw_subject}_Run{raw_run}.mat",
        root / raw_subject / f"{raw_subject}_Run{raw_run}.mat",
    )
    align_candidates = (
        root / "private" / f"align{raw_run}.json",
        root / f"align{raw_run}.json",
        root / "Natural Speech" / "private" / f"align{raw_run}.json",
    )
    text_candidates = (
        root / "private" / f"oldman_run{raw_run}.txt",
        root / f"oldman_run{raw_run}.txt",
        root / "Natural Speech" / "private" / f"oldman_run{raw_run}.txt",
    )
    resolved_text = next((path for path in text_candidates if path.is_file()), None)
    return {
        "eeg_mat": _resolve_existing_candidate(mat_candidates),
        "align_json": _resolve_existing_candidate(align_candidates),
        "text_txt": resolved_text,
    }


def deterministic_run_split(
    runs: Sequence[str] = RUNS, *, salt: str = RUN_SPLIT_SALT
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """根据 run 标识加盐 SHA-256 排序生成 16 Train / 2 Val / 2 Test 确定性划分。"""
    ranked = sorted(
        (
            hashlib.sha256(f"{salt}|{run}".encode("utf-8")).hexdigest(),
            str(run),
        )
        for run in runs
    )
    if len(ranked) != EXPECTED_RUN_COUNT or len({run for _, run in ranked}) != EXPECTED_RUN_COUNT:
        raise ValueError("Broderick2018 主 split 需要 20 个唯一 run。")
    split_by_run = {
        run: (
            "train"
            if rank < TRAIN_RUN_COUNT
            else "val"
            if rank < TRAIN_RUN_COUNT + VAL_RUN_COUNT
            else "test"
        )
        for rank, (_, run) in enumerate(ranked)
    }
    ranking = [
        {"rank": rank, "run": run, "sha256": digest, "split": split_by_run[run]}
        for rank, (digest, run) in enumerate(ranked)
    ]
    return split_by_run, ranking


def load_run_split(path: str | Path) -> dict[str, str]:
    """读取并严格校验冻结的 Broderick2018 Run 级划分清单。"""
    payload = _validate_self_hash(_read_json(path), path=path)
    if payload.get("dataset") != DATASET_ID:
        raise ValueError(f"split manifest 数据集不是 {DATASET_ID}：{path}")
    assignments = payload.get("assignments", {})
    split_by_run = {
        run: split
        for split in ("train", "val", "test")
        for run in assignments.get(split, ())
    }
    if set(split_by_run) != set(RUNS):
        raise ValueError("Broderick2018 split 必须恰好覆盖 run-01 至 run-20。")
    counts = [len(assignments.get(split, ())) for split in ("train", "val", "test")]
    if counts != [TRAIN_RUN_COUNT, VAL_RUN_COUNT, TEST_RUN_COUNT]:
        raise ValueError("Broderick2018 主 split 必须是 16 train / 2 val / 2 test。")
    expected_split, expected_ranking = deterministic_run_split(
        RUNS, salt=payload["strategy"]["salt"]
    )
    if split_by_run != expected_split or payload.get("hash_ranking") != expected_ranking:
        raise ValueError("Broderick2018 split 与冻结 deterministic 算法不一致。")
    return split_by_run


def word_window_contract(dataset_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """返回 Broderick2018 词级 EEG 窗口与基线扣除合同。"""
    config = dict(dataset_config or {})
    if isinstance(config.get("dataset"), Mapping) and "window_seconds" not in config:
        config = dict(config["dataset"])
    sampling_rate = float(config.get("target_sampling_rate_hz", TARGET_SAMPLING_RATE_HZ))
    window_seconds = float(config.get("window_seconds", WINDOW_SECONDS))
    baseline_seconds = float(config.get("baseline_seconds", BASELINE_SECONDS))
    contract = {
        "version": str(config.get("window_contract_version", WINDOW_CONTRACT_VERSION)),
        "window_start_offset_seconds": float(
            config.get("window_start_offset_seconds", WINDOW_START_OFFSET_SECONDS)
        ),
        "window_seconds": window_seconds,
        "eligibility_window_seconds": float(
            config.get("eligibility_window_seconds", ELIGIBILITY_WINDOW_SECONDS)
        ),
        "baseline_seconds": baseline_seconds,
        "clamp": float(config.get("clamp", CLAMP)),
        "sampling_rate_hz": sampling_rate,
        "window_samples": int(round(window_seconds * sampling_rate)),
        "baseline_samples": int(round(baseline_seconds * sampling_rate)),
        "continuous_signal_includes_baseline": False,
        "continuous_signal_includes_clamp": False,
    }
    if contract["window_samples"] <= 0:
        raise ValueError(f"Broderick2018 窗口样本数必须为正整数：{contract['window_samples']}")
    if contract["baseline_samples"] < 0:
        raise ValueError("Broderick2018 baseline 样本数不能为负数。")
    if contract["eligibility_window_seconds"] != 3.0:
        raise ValueError("Broderick2018 正式事件资格窗口必须为 3 秒。")
    return contract


def signal_preprocessing_contract(dataset_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """生成与 ``features_broderick2018.tar`` 兼容的 EEG 连续信号预处理合同签名。"""
    config = dict(dataset_config or {})
    body: dict[str, Any] = {
        "dataset": DATASET_ID,
        "channel_count": EEG_CHANNEL_COUNT,
        "channel_names_sha256": CHANNEL_NAMES_SHA256,
        "expected_source_sampling_rate_hz": float(
            config.get("expected_source_sampling_rate_hz", SOURCE_SAMPLING_RATE_HZ)
        ),
        "output_sampling_rate_hz": float(
            config.get("target_sampling_rate_hz", TARGET_SAMPLING_RATE_HZ)
        ),
        "bandpass_hz": [
            float(config.get("filter_low_hz", FILTER_LOW_HZ)),
            float(config.get("filter_high_hz", FILTER_HIGH_HZ)),
        ],
        "scaler": str(config.get("scaler", "RobustScaler")),
        "mastoid_rereference": bool(config.get("mastoid_rereference", False)),
        "dtype": "float32",
    }
    body["preprocessing_contract_sha256"] = stable_sha256(body)
    return body


def _inspect_mat_metadata(mat_path: Path) -> tuple[float, int]:
    import scipy.io

    try:
        entries = {name: shape for name, shape, _ in scipy.io.whosmat(str(mat_path))}
        if "eegData" not in entries or "fs" not in entries:
            raise ValueError(f"Broderick2018 .mat 缺少 eegData 或 fs：{mat_path}")
        mat = scipy.io.loadmat(str(mat_path), variable_names=["fs"])
        fs_hz = float(np.asarray(mat["fs"]).squeeze())
        eeg_shape = entries["eegData"]
        if len(eeg_shape) != 2 or int(eeg_shape[1]) != EEG_CHANNEL_COUNT:
            raise ValueError(f"Broderick2018 eegData 形状应为 [T, 128]，实际为 {eeg_shape}")
        return fs_hz, int(eeg_shape[0])
    except NotImplementedError:
        import h5py

        with h5py.File(str(mat_path), "r") as handle:
            fs_hz = float(np.asarray(handle["fs"]).squeeze())
            shape = tuple(handle["eegData"].shape)
            if len(shape) != 2:
                raise ValueError(f"Broderick2018 HDF5 eegData 维度无效：{shape}")
            sample_count = shape[1] if shape[0] == EEG_CHANNEL_COUNT else shape[0]
            return fs_hz, int(sample_count)


def _load_mat_eeg_and_mastoids(
    mat_path: Path, *, load_mastoids: bool = False
) -> tuple[np.ndarray, np.ndarray | None, float]:
    import scipy.io

    variables = ["eegData", "fs"] + (["mastoids"] if load_mastoids else [])
    try:
        mat = scipy.io.loadmat(str(mat_path), variable_names=variables)
        fs_hz = float(np.asarray(mat["fs"]).squeeze())
        eeg_data = np.asarray(mat["eegData"], dtype=np.float64)
        mastoids = (
            np.asarray(mat["mastoids"], dtype=np.float64)
            if load_mastoids and "mastoids" in mat
            else None
        )
    except NotImplementedError:
        import h5py

        with h5py.File(str(mat_path), "r") as handle:
            fs_hz = float(np.asarray(handle["fs"]).squeeze())
            raw_eeg = np.asarray(handle["eegData"], dtype=np.float64)
            eeg_data = raw_eeg.T if raw_eeg.shape[0] == EEG_CHANNEL_COUNT else raw_eeg
            mastoids = None
            if load_mastoids and "mastoids" in handle:
                raw_m = np.asarray(handle["mastoids"], dtype=np.float64)
                mastoids = raw_m.T if raw_m.shape[0] == MASTOID_CHANNEL_COUNT else raw_m

    if eeg_data.ndim != 2 or eeg_data.shape[1] != EEG_CHANNEL_COUNT:
        raise ValueError(f"Broderick2018 eegData 形状应为 [T, 128]，实际为 {eeg_data.shape}")
    if load_mastoids:
        if mastoids is None:
            raise ValueError(f"启用 mastoid_rereference=true 但 .mat 缺少 mastoids：{mat_path}")
        if mastoids.shape[0] != eeg_data.shape[0] or mastoids.shape[1] < 1:
            raise ValueError(
                f"Broderick2018 mastoids 形状与 eegData 不匹配：{mastoids.shape} vs {eeg_data.shape}"
            )
    return eeg_data, mastoids, fs_hz


def _parse_gentle_align_words(align_path: Path) -> list[dict[str, Any]]:
    payload = _read_json(align_path)
    raw_words = payload.get("words", []) if isinstance(payload, dict) else list(payload)
    cleaned: list[dict[str, Any]] = []
    for raw_idx, item in enumerate(raw_words):
        if item.get("case") != "success":
            continue
        aligned_word = str(item.get("alignedWord", "")).strip()
        if not aligned_word or aligned_word == "<unk>":
            continue
        word_text = str(item.get("word") or aligned_word).strip()
        normalized = normalize_english_word(word_text)
        if not normalized:
            continue
        onset = float(item["start"])
        offset = float(item["end"])
        cleaned.append(
            {
                "raw_align_index": int(raw_idx),
                "word": word_text,
                "normalized_word": normalized,
                "onset_seconds": onset,
                "offset_seconds": offset,
                "duration_seconds": max(0.0, offset - onset),
            }
        )
    if not cleaned:
        raise ValueError(f"Broderick2018 align JSON 未包含任何有效对齐词：{align_path}")
    return cleaned


def _split_text_to_sentences(text: str) -> list[list[str]]:
    collapsed = re.sub(r"\s+", " ", str(text or "")).strip()
    if not collapsed:
        return []
    sentences: list[list[str]] = []
    for chunk in _SENTENCE_SPLIT_RE.split(collapsed):
        tokens = [
            normalize_english_word(tok) for tok in _WORD_TOKEN_RE.findall(chunk)
        ]
        tokens = [tok for tok in tokens if tok]
        if tokens:
            sentences.append(tokens)
    return sentences


def _align_sentence_ids_to_events(
    event_words: list[str],
    sentences: list[list[str]],
    *,
    min_matched_words: int = DEFAULT_MIN_MATCHED_WORDS,
    source_label: str = "",
) -> list[int]:
    text_tokens: list[str] = []
    text_sent_ids: list[int] = []
    for sent_id, words in enumerate(sentences):
        for word in words:
            text_tokens.append(word)
            text_sent_ids.append(sent_id)

    alignment = align_text_sequences(text_tokens, event_words)
    if int(alignment["matches"]) < int(min_matched_words):
        raise ValueError(
            f"Broderick2018 原文与 Gentle 对齐匹配词数不足 ({source_label}): "
            f"{alignment['matches']} < {min_matched_words}"
        )

    left_n, right_n = len(text_tokens), len(event_words)
    dp = [list(range(right_n + 1))]
    for i, lw in enumerate(text_tokens, start=1):
        prev = dp[-1]
        row = [i] + [0] * right_n
        for j, rw in enumerate(event_words, start=1):
            row[j] = min(
                prev[j] + 1,
                row[j - 1] + 1,
                prev[j - 1] + int(lw != rw),
            )
        dp.append(row)

    mapped: list[int | None] = [None] * right_n
    i, j = left_n, right_n
    while i > 0 or j > 0:
        cur = dp[i][j]
        if i > 0 and j > 0 and text_tokens[i - 1] == event_words[j - 1] and cur == dp[i - 1][j - 1]:
            mapped[j - 1] = text_sent_ids[i - 1]
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and cur == dp[i - 1][j - 1] + 1:
            mapped[j - 1] = text_sent_ids[i - 1]
            i -= 1
            j -= 1
        elif i > 0 and cur == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1

    last_seen = 0
    for idx, value in enumerate(mapped):
        if value is not None:
            last_seen = int(value)
        else:
            mapped[idx] = last_seen
    return [int(v) for v in mapped]


def _chunk_sentence_ids(
    raw_sentence_ids: list[int],
    *,
    run: str,
    max_context_words: int = DEFAULT_MAX_CONTEXT_WORDS,
) -> list[str]:
    limit = int(max_context_words)
    if limit <= 0:
        raise ValueError("Broderick2018 max_context_words 必须为正整数。")
    context_ids: list[str] = []
    prev_sent: int | None = None
    sent_counter = -1
    chunk_idx = 0
    count_in_chunk = 0
    for sent_id in raw_sentence_ids:
        if prev_sent is None or sent_id != prev_sent:
            sent_counter += 1
            chunk_idx = 0
            count_in_chunk = 0
            prev_sent = sent_id
        elif count_in_chunk >= limit:
            chunk_idx += 1
            count_in_chunk = 0
        count_in_chunk += 1
        suffix = f"-c{chunk_idx:02d}" if chunk_idx > 0 else ""
        context_ids.append(f"{DATASET_ID}|{run}|sequence-{sent_counter:04d}{suffix}")
    return context_ids


def _fallback_silence_sentence_ids(
    events: list[dict[str, Any]], *, gap_seconds: float = DEFAULT_SILENCE_GAP_SECONDS
) -> list[int]:
    sent_ids: list[int] = []
    current_sent = 0
    prev_offset: float | None = None
    for event in events:
        if prev_offset is not None and (float(event["onset_seconds"]) - prev_offset) >= float(
            gap_seconds
        ):
            current_sent += 1
        sent_ids.append(current_sent)
        prev_offset = float(event["offset_seconds"])
    return sent_ids


def _run_sequence_ids(
    align_path: Path,
    text_path: Path | None,
    *,
    run: str,
    max_context_words: int,
    silence_gap_seconds: float,
    min_matched_words: int,
) -> tuple[list[dict[str, Any]], list[int], list[str], str]:
    events = _parse_gentle_align_words(align_path)
    event_words = [item["normalized_word"] for item in events]
    if text_path is not None and text_path.is_file():
        text_content = text_path.read_text(encoding="utf-8", errors="replace")
        sentences = _split_text_to_sentences(text_content)
        raw_sent_ids = _align_sentence_ids_to_events(
            event_words,
            sentences,
            min_matched_words=min_matched_words,
            source_label=f"{run}:{text_path.name}",
        )
        source_mode = "gentle_align_with_text_sentences"
    else:
        raw_sent_ids = _fallback_silence_sentence_ids(
            events, gap_seconds=silence_gap_seconds
        )
        source_mode = "gentle_align_silence_gap_fallback"
    context_ids = _chunk_sentence_ids(
        raw_sent_ids, run=run, max_context_words=max_context_words
    )
    return events, raw_sent_ids, context_ids, source_mode


def build_event_table(dataset_config: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """从 Broderick2018 原始 ``.mat``、Gentle align JSON 与原文构建标准事件表。"""
    from braindecoding.evaluation.sequence_decoding_evaluation import is_content_word

    config = dict(dataset_config)
    raw_root = config.get("raw_root") or config.get("root")
    if not raw_root:
        raise ValueError("Broderick2018 build_event_table 需要配置 dataset.raw_root / dataset.root。")
    split_manifest = Path(
        config.get("split_manifest")
        or config.get("run_split_path")
        or PROJECT_ROOT / "data/manifests/broderick2018/run_split.json"
    )
    split_by_run = load_run_split(split_manifest)
    subjects = tuple(config.get("subjects") or SUBJECTS)
    runs = tuple(config.get("runs") or RUNS)
    max_context_words = int(config.get("max_context_words", DEFAULT_MAX_CONTEXT_WORDS))
    silence_gap = float(
        config.get("silence_sentence_gap_seconds", DEFAULT_SILENCE_GAP_SECONDS)
    )
    min_matched = int(config.get("min_matched_words", DEFAULT_MIN_MATCHED_WORDS))
    expected_source_rate = float(
        config.get("expected_source_sampling_rate_hz", SOURCE_SAMPLING_RATE_HZ)
    )
    contract = word_window_contract(config)

    run_cache: dict[str, tuple[list[dict[str, Any]], list[int], list[str], str]] = {}
    frames: list[pd.DataFrame] = []
    source_modes: dict[str, str] = {}
    recording_stats: list[dict[str, Any]] = []

    for run in runs:
        split = split_by_run[run]
        for subject in subjects:
            paths = recording_paths(raw_root, subject, run)
            eeg_mat = Path(paths["eeg_mat"])  # type: ignore[arg-type]
            align_json = Path(paths["align_json"])  # type: ignore[arg-type]
            text_txt = paths["text_txt"]
            if not eeg_mat.is_file():
                raise FileNotFoundError(f"Broderick2018 原始 EEG 文件缺失：{eeg_mat}")
            if not align_json.is_file():
                raise FileNotFoundError(f"Broderick2018 align JSON 缺失：{align_json}")

            if run not in run_cache:
                run_cache[run] = _run_sequence_ids(
                    align_json,
                    text_txt,
                    run=run,
                    max_context_words=max_context_words,
                    silence_gap_seconds=silence_gap,
                    min_matched_words=min_matched,
                )
            events, raw_sent_ids, context_ids, mode = run_cache[run]
            source_modes[run] = mode

            fs_hz, num_samples = _inspect_mat_metadata(eeg_mat)
            if abs(float(fs_hz) - expected_source_rate) > 1e-3:
                raise ValueError(
                    f"Broderick2018 .mat fs 异常 ({eeg_mat}): 期望 {expected_source_rate} Hz，实际 {fs_hz} Hz。"
                )
            duration_seconds = float(num_samples) / float(fs_hz)
            rec_id = f"{DATASET_ID}|{subject}|{run}"

            rows = []
            for idx, (ev, raw_sent, ctx_uid) in enumerate(
                zip(events, raw_sent_ids, context_ids)
            ):
                onset = float(ev["onset_seconds"])
                offset = max(onset, float(ev["offset_seconds"]))
                win_start = onset + float(contract["window_start_offset_seconds"])
                win_end = win_start + float(contract["window_seconds"])
                elig_end = win_start + float(contract["eligibility_window_seconds"])
                in_bounds = win_start >= 0.0 and elig_end <= duration_seconds
                trainable = bool(in_bounds and ev["normalized_word"])
                exclusion_reason = (
                    ""
                    if trainable
                    else ("window_out_of_bounds" if not in_bounds else "empty_word")
                )
                rows.append(
                    {
                        "事件编号": f"{rec_id}|{idx:06d}",
                        "受试者": subject,
                        "记录编号": rec_id,
                        "材料编号": f"{DATASET_ID}|{run}",
                        "划分单元": f"{DATASET_ID}|{run}",
                        "记录内序号": idx,
                        "词": ev["word"],
                        "标准词": ev["normalized_word"],
                        "开始时间": onset,
                        "结束时间": offset,
                        "上下文编号": ctx_uid,
                        "数据划分": split,
                        "是否可训练": trainable,
                        "排除原因": exclusion_reason,
                        "运行编号": run,
                        "时长": float(ev["duration_seconds"]),
                        "窗口开始": win_start,
                        "窗口结束": win_end,
                        "对齐词索引": int(ev["raw_align_index"]),
                        "原始句子编号": int(raw_sent),
                        "是否内容词": bool(
                            is_content_word(ev["normalized_word"], "en")
                        ),
                    }
                )
            frames.append(pd.DataFrame(rows))
            recording_stats.append(
                {
                    "recording_id": rec_id,
                    "subject": subject,
                    "run": run,
                    "split": split,
                    "source_sampling_rate_hz": float(fs_hz),
                    "source_sample_count": int(num_samples),
                    "duration_seconds": duration_seconds,
                    "event_count": len(rows),
                    "trainable_count": int(sum(1 for row in rows if row["是否可训练"])),
                }
            )

    table = pd.concat(frames, ignore_index=True)[list(PERSISTED_COLUMNS)].reset_index(drop=True)
    table["是否可训练"] = table["是否可训练"].astype(bool)
    table["排除原因"] = table["排除原因"].astype(str)
    validate_event_table(table)
    audit = {
        "dataset": DATASET_ID,
        "raw_dataset_name": RAW_DATASET_NAME,
        "dryad_doi": DRYAD_DOI,
        "scope": CORE_SCOPE,
        "subject_count": len(subjects),
        "run_count": len(runs),
        "recording_count": len(recording_stats),
        "total_events": int(len(table)),
        "trainable_events": int(table["是否可训练"].astype(bool).sum()),
        "unique_normalized_words": int(table["标准词"].nunique()),
        "sentence_segmentation_modes": source_modes,
        "recordings": recording_stats,
    }
    return table, audit


def _process_eeg_array(
    eeg_data: np.ndarray,
    *,
    source_sampling_rate_hz: float,
    dataset_config: Mapping[str, Any] | None = None,
    mastoids: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """执行 0.1–40 Hz 带通滤波、50 Hz 重采样、可选乳突重参考与逐通道 RobustScaler。"""
    import mne
    from sklearn.preprocessing import RobustScaler

    config = dict(dataset_config or {})
    contract = signal_preprocessing_contract(config)
    expected_rate = float(contract["expected_source_sampling_rate_hz"])
    if abs(float(source_sampling_rate_hz) - expected_rate) > 1e-3:
        raise ValueError(
            f"Broderick2018 source_sampling_rate_hz 应为 {expected_rate} Hz，实际为 {source_sampling_rate_hz} Hz。"
        )
    data_tc = np.asarray(eeg_data, dtype=np.float64)
    if data_tc.ndim != 2 or data_tc.shape[1] != EEG_CHANNEL_COUNT:
        raise ValueError(
            f"Broderick2018 eegData 形状应为 [T, {EEG_CHANNEL_COUNT}]，实际为 {data_tc.shape}。"
        )
    if bool(contract["mastoid_rereference"]):
        if mastoids is None:
            raise ValueError("启用 mastoid_rereference=true 时必须提供 mastoids 数组。")
        ref = np.asarray(mastoids, dtype=np.float64).mean(axis=1, keepdims=True)
        data_tc = data_tc - ref

    data_ct = np.ascontiguousarray(data_tc.T, dtype=np.float64)
    info = mne.create_info(
        list(BIOSEMI128_CHANNEL_NAMES),
        sfreq=float(source_sampling_rate_hz),
        ch_types="eeg",
    )
    raw = mne.io.RawArray(data_ct, info, verbose=False)
    n_jobs = int(config.get("mne_n_jobs", 1))
    low_hz, high_hz = contract["bandpass_hz"]
    raw.filter(low_hz, high_hz, n_jobs=n_jobs, verbose=False)
    raw = raw.resample(
        float(contract["output_sampling_rate_hz"]), n_jobs=n_jobs, verbose=False
    )
    scaled = RobustScaler().fit_transform(raw._data.T).T.astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Broderick2018 预处理后的信号包含非有限值 (NaN/Inf)。")
    meta = {
        "source_first_samp": 0,
        "source_sampling_rate_hz": float(source_sampling_rate_hz),
        "output_first_samp": int(raw.first_samp),
        "output_sampling_rate_hz": float(raw.info["sfreq"]),
        "output_sample_count": int(scaled.shape[1]),
    }
    return scaled, meta


def _valid_signal_product(output_path: Path, expected_contract: Mapping[str, Any]) -> bool:
    sidecar_path = output_path.with_suffix(".json")
    if not output_path.is_file() or not sidecar_path.is_file():
        return False
    try:
        sidecar = _read_json(sidecar_path)
    except Exception:
        return False
    return all(sidecar.get(k) == v for k, v in expected_contract.items())


def materialize_recording_signal(
    *,
    raw_root: str | Path,
    subject: str,
    run: str,
    cache_dir: str | Path,
    dataset_config: Mapping[str, Any] | None = None,
    split: str = "",
    force: bool = False,
) -> Path:
    """将单条 Broderick2018 ``.mat`` 信号物化为 50 Hz ``.npy`` 与 ``.json`` sidecar。"""
    paths = recording_paths(raw_root, subject, run)
    mat_path = Path(paths["eeg_mat"])  # type: ignore[arg-type]
    if not mat_path.is_file():
        raise FileNotFoundError(f"Broderick2018 原始 .mat 不存在：{mat_path}")
    contract = signal_preprocessing_contract(dataset_config)
    signal_path, sidecar_path = broderick_eeg_signal_paths(cache_dir, subject, run)
    rec_id = f"{DATASET_ID}|{subject}|{run}"
    expected_contract = {
        "dataset": DATASET_ID,
        "recording_id": rec_id,
        "channel_count": EEG_CHANNEL_COUNT,
        "channel_names_sha256": CHANNEL_NAMES_SHA256,
        "output_sampling_rate_hz": float(contract["output_sampling_rate_hz"]),
        "dtype": "float32",
        "mastoid_rereference": bool(contract["mastoid_rereference"]),
        "preprocessing_contract_sha256": contract["preprocessing_contract_sha256"],
    }
    if not force and _valid_signal_product(signal_path, expected_contract):
        return signal_path

    eeg_data, mastoids, fs_hz = _load_mat_eeg_and_mastoids(
        mat_path, load_mastoids=bool(contract["mastoid_rereference"])
    )
    scaled, meta = _process_eeg_array(
        eeg_data,
        source_sampling_rate_hz=fs_hz,
        dataset_config=dataset_config,
        mastoids=mastoids,
    )
    _write_array_atomic(signal_path, scaled)
    sidecar = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "recording_id": rec_id,
        "subject": subject,
        "run": run,
        "split": split,
        "source_file": str(mat_path),
        "signal_file": signal_path.name,
        "signal_file_sha256": sha256_file(signal_path),
        "channel_count": EEG_CHANNEL_COUNT,
        "channel_names": list(BIOSEMI128_CHANNEL_NAMES),
        "channel_names_sha256": CHANNEL_NAMES_SHA256,
        "dtype": "float32",
        "mastoid_rereference": bool(contract["mastoid_rereference"]),
        "preprocessing_contract_sha256": contract["preprocessing_contract_sha256"],
        **meta,
    }
    _write_json_atomic(sidecar_path, sidecar)
    return signal_path


def materialize_broderick2018_dataset(
    raw_root: str | Path,
    output_root: str | Path,
    *,
    dataset_config: Mapping[str, Any] | None = None,
    text_embedding_config: Mapping[str, Any] | None = None,
    subjects: Sequence[str] | None = None,
    runs: Sequence[str] | None = None,
    materialize_text: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """从原始 Dryad ``.mat`` + Gentle JSON 完整物化 ``events.csv``、50 Hz EEG 与词向量缓存。"""
    ds_cfg = dict(dataset_config or {})
    ds_cfg["raw_root"] = str(raw_root)
    if subjects is not None:
        ds_cfg["subjects"] = list(subjects)
    if runs is not None:
        ds_cfg["runs"] = list(runs)

    out_dir = Path(output_root)
    event_path = out_dir / "events" / "events.csv"
    signal_dir = out_dir / "signals" / "eeg_50hz"
    text_path = out_dir / "text" / "t5_large_layer_0_5" / "embeddings.npz"

    table, audit = build_event_table(ds_cfg)
    split_manifest = Path(
        ds_cfg.get("split_manifest")
        or PROJECT_ROOT / "data/manifests/broderick2018/run_split.json"
    )
    write_event_product(
        table,
        event_path,
        manifest_kwargs={
            "dataset": DATASET_ID,
            "project_root": PROJECT_ROOT,
            "source_raw_roots": [raw_root],
            "artifact_dependencies": [str(split_manifest)],
            "context_definition": "gentle_align_with_text_sentences_max128",
            "window_contract": word_window_contract(ds_cfg),
            "source_contract": signal_preprocessing_contract(ds_cfg),
            "audit": audit,
            "builder_sources": [Path(__file__)],
        },
    )

    materialized_signals: list[str] = []
    for subj, run, split in (
        table[["受试者", "运行编号", "数据划分"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        sig_p = materialize_recording_signal(
            raw_root=raw_root,
            subject=str(subj),
            run=str(run),
            cache_dir=signal_dir,
            dataset_config=ds_cfg,
            split=str(split),
            force=force,
        )
        materialized_signals.append(str(sig_p))

    text_cfg = dict(
        text_embedding_config
        or {
            "model_name": "t5-large",
            "layer_fraction": 0.5,
            "token_aggregation": "mean",
            "add_special_tokens": False,
            "embedding_dimension": 1024,
            "batch_size": 32,
            "device": "cpu",
            "local_files_only": False,
            "word_normalization": "canonical_standard_word",
        }
    )
    if materialize_text:
        if force and text_path.is_file():
            text_path.unlink(missing_ok=True)
        words = sorted(set(table.loc[table["是否可训练"].astype(bool), "标准词"].astype(str)))
        text_data.ensure_text_embedding_cache(words, text_cfg, text_path)
    return {
        "dataset": DATASET_ID,
        "event_table": str(event_path),
        "signal_dir": str(signal_dir),
        "text_embeddings": str(text_path),
        "recording_count": len(materialized_signals),
        "trainable_events": int(audit["trainable_events"]),
    }


__all__ = [
    "BIOSEMI128_CHANNEL_NAMES",
    "CHANNEL_NAMES_SHA256",
    "DATASET_ID",
    "EEG_CHANNEL_COUNT",
    "RUNS",
    "SOURCE_SAMPLING_RATE_HZ",
    "SUBJECTS",
    "TARGET_SAMPLING_RATE_HZ",
    "biosemi128_channel_positions",
    "broderick_eeg_signal_paths",
    "build_event_table",
    "deterministic_run_split",
    "load_run_split",
    "materialize_broderick2018_dataset",
    "materialize_recording_signal",
    "normalize_english_word",
    "recording_paths",
    "signal_preprocessing_contract",
    "word_window_contract",
]
