"""LPPHK（OpenNeuro ds004718）粤语自然语音 60 导联 Neuroscan EEG 数据集物化与清单模块。

运行时词窗切取、Pre-Roll 因果错位与 Neuroscan-60 头皮坐标解析统一复用
``braindecoding.data.word_window_dataset.WordWindowDataset``；本模块负责：
1. 冻结常量、60 导联通道顺序与信号预处理契约（0.1–40 Hz + FastICA 去眼电 + 50 Hz + 分段 RobustScaler）；
2. 修复官方 ``lppHK_timing_word_information.xlsx`` 中 31.4% 句内相对时间倒退与 2.020..2.024 句号
   自动填充缺陷，通过 ``word_id == 1`` 严格 1:1 对齐 535 条故事句硬件 STIM2 触发并按 4 次问答
   自然边界切分为 ``run-01..run-04``（保障 d'Ascoli 80/10/10 句级哈希下全被试严格前置 Pre-Roll >= 60 s）；
3. 支持流式并发 Range 下载与预取重叠（download(i+1) || preprocess(i)）、自动 QC 隔离损坏原始
   ``.fdt`` 文件（如 ``sub-HK042``）、生成标准 14 列中文事件表与 ``BAAI/bge-m3`` 词嵌入缓存。
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
import zipfile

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
    validate_event_table,
)
from braindecoding.data.sensor_coordinates import (
    LPPHK_NEUROSCAN60_CHANNEL_NAMES,
    lpphk_neuroscan60_channel_positions,
)
from braindecoding.data.word_window_dataset import (
    broderick_eeg_signal_paths,
    channel_names_sha256,
)

DATASET_ID = "lpphk"
RAW_DATASET_NAME = "LPPHK-Cantonese-EEG-ds004718"
OPENNEURO_DATASET_ID = "ds004718"
OPENNEURO_S3_BUCKET = "https://s3.amazonaws.com/openneuro.org"
CORE_SCOPE = "lpphk_all_subjects_word_v1"

# OpenNeuro ds004718 全部 51 名含原始 EEG (.set/.fdt) 的受试者（sub-HK031 无原始 EEG；sub-HK042 原始 .fdt 截断将由 QC 自动跳过）
SUBJECTS: tuple[str, ...] = tuple(
    f"sub-HK{idx:03d}" for idx in range(1, 53) if idx != 31
)
RUNS: tuple[str, ...] = ("run-01", "run-02", "run-03", "run-04")
DEFAULT_RUN_SPLIT: dict[str, str] = {
    "run-01": "train",
    "run-02": "train",
    "run-03": "val",
    "run-04": "test",
}

EEG_CHANNEL_COUNT = 60
CHANNEL_NAMES_SHA256 = channel_names_sha256(LPPHK_NEUROSCAN60_CHANNEL_NAMES)
EXCLUDE_RAW_CHANNELS: frozenset[str] = frozenset(
    {"VEO", "HEO", "TRIGGER", "M1", "M2", "CB1", "CB2"}
)

SOURCE_SAMPLING_RATE_HZ = 1000.0
ICA_SAMPLING_RATE_HZ = 100.0
TARGET_SAMPLING_RATE_HZ = 50.0
FILTER_LOW_HZ = 0.1
FILTER_HIGH_HZ = 40.0
ICA_FIT_LOW_HZ = 1.0
ICA_N_COMPONENTS = 20
ICA_RANDOM_STATE = 42
ICA_MAX_ITER = 200
EOG_ZSCORE_THRESHOLD = 2.5
MAX_EOG_ICS = 6

RUN1_MAX_LEAD_IN_SECONDS = 15.0
INTER_BLOCK_LEAD_IN_SECONDS = 8.0
BLOCK_TAIL_PAD_SECONDS = 4.0
MIN_MATCHED_SENTENCES = 500

WINDOW_CONTRACT_VERSION = "word_3s_baseline_0p5_lpphk_v1"
WINDOW_START_OFFSET_SECONDS = 0.0
WINDOW_SECONDS = 3.0
ELIGIBILITY_WINDOW_SECONDS = 3.0
BASELINE_SECONDS = 0.5
CLAMP = 5.0

TRIGGER_XLSX_S3_KEY = "ds004718/sourcedata/annotation/EEG_trigger_and_sentence_number.xlsx"
WORD_XLSX_S3_KEY = "ds004718/sourcedata/annotation/lppHK_timing_word_information.xlsx"
PARTICIPANTS_TSV_S3_KEY = "ds004718/participants.tsv"

DEFAULT_TEXT_EMBEDDING_CONFIG: dict[str, Any] = {
    "model_name": "BAAI/bge-m3",
    "revision": "5617a9f61b028005a4858fdac845db406aefb181",
    "backend": "auto_model",
    "layer_fraction": 1.0,
    "token_aggregation": "first",
    "add_special_tokens": True,
    "normalize_embeddings": True,
    "embedding_dimension": 1024,
    "max_length": 64,
    "batch_size": 64,
    "dtype": "float16",
    "device": "auto",
    "local_files_only": False,
    "word_normalization": "canonical_standard_word",
}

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

_EXCEL_HEX_ESCAPE_RE = re.compile(r"_x([0-9A-Fa-f]{4})_")
_EXCEL_CELL_COL_RE = re.compile(r"^([A-Z]+)")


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


def decode_excel_surrogate_escapes(text: str) -> str:
    """还原 Excel/openpyxl 遗留的 ``_xHHHH_`` 转义（含正序/反序 UTF-16 代理对，如 ``_xDEF9__xD843_`` -> ``𠻹``）。"""
    raw = str(text)
    if "_x" not in raw:
        return raw
    matches = list(_EXCEL_HEX_ESCAPE_RE.finditer(raw))
    if not matches:
        return raw

    out: list[str] = []
    pos = 0
    idx = 0
    while idx < len(matches):
        m = matches[idx]
        out.append(raw[pos : m.start()])
        code1 = int(m.group(1), 16)
        consumed_pair = False
        if idx + 1 < len(matches) and matches[idx + 1].start() == m.end():
            code2 = int(matches[idx + 1].group(1), 16)
            if 0xD800 <= code1 <= 0xDBFF and 0xDC00 <= code2 <= 0xDFFF:
                cp = 0x10000 + ((code1 - 0xD800) << 10) + (code2 - 0xDC00)
                out.append(chr(cp))
                pos = matches[idx + 1].end()
                idx += 2
                consumed_pair = True
            elif 0xDC00 <= code1 <= 0xDFFF and 0xD800 <= code2 <= 0xDBFF:
                cp = 0x10000 + ((code2 - 0xD800) << 10) + (code1 - 0xDC00)
                out.append(chr(cp))
                pos = matches[idx + 1].end()
                idx += 2
                consumed_pair = True
        if not consumed_pair:
            if not (0xD800 <= code1 <= 0xDFFF):
                out.append(chr(code1))
            pos = m.end()
            idx += 1
    out.append(raw[pos:])
    return "".join(out)


def normalize_cantonese_word(word: Any) -> str:
    """规范化粤语词型：还原 Excel 代理对转义，保留汉字与字母数字并统一小写。"""
    if pd.isna(word):
        return ""
    decoded = decode_excel_surrogate_escapes(str(word)).strip()
    return text_data.normalize_word(decoded)


def _excel_col_to_index(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _read_xlsx_stdlib(path: Path) -> pd.DataFrame:
    """零第三方依赖的纯标准库 ``.xlsx`` 首工作表解析兜底（兼容无 openpyxl 的 Colab 环境）。"""
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("main:si", ns):
                parts = [t.text or "" for t in si.findall(".//main:t", ns)]
                shared_strings.append("".join(parts))

        sheet_candidates = [
            name for name in sorted(zf.namelist())
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")
        ]
        if not sheet_candidates:
            raise ValueError(f"XLSX 文件缺少工作表：{path}")
        sheet_root = ET.fromstring(zf.read(sheet_candidates[0]))

    rows_dict: list[dict[int, Any]] = []
    max_col = 0
    for row_elem in sheet_root.findall(".//main:sheetData/main:row", ns):
        row_vals: dict[int, Any] = {}
        fallback_col = 0
        for cell in row_elem.findall("main:c", ns):
            ref = cell.attrib.get("r", "")
            col_m = _EXCEL_CELL_COL_RE.match(ref)
            col_idx = _excel_col_to_index(col_m.group(1)) if col_m else fallback_col
            fallback_col = col_idx + 1
            max_col = max(max_col, col_idx + 1)
            cell_type = cell.attrib.get("t", "")
            val: Any = None
            if cell_type == "s":
                v_elem = cell.find("main:v", ns)
                if v_elem is not None and v_elem.text is not None:
                    val = shared_strings[int(v_elem.text)]
            elif cell_type == "inlineStr":
                parts = [t.text or "" for t in cell.findall(".//main:t", ns)]
                val = "".join(parts)
            else:
                v_elem = cell.find("main:v", ns)
                if v_elem is not None and v_elem.text is not None:
                    raw_text = v_elem.text
                    if cell_type in {"str", "b", "e"}:
                        val = raw_text
                    else:
                        try:
                            num = float(raw_text)
                            val = int(num) if num.is_integer() else num
                        except ValueError:
                            val = raw_text
            row_vals[col_idx] = val
        if row_vals:
            rows_dict.append(row_vals)

    if not rows_dict:
        return pd.DataFrame()
    header_map = rows_dict[0]
    headers = [
        str(header_map.get(c, f"Unnamed: {c}")).strip()
        if header_map.get(c) is not None
        else f"Unnamed: {c}"
        for c in range(max_col)
    ]
    data_rows = [
        [r.get(c, None) for c in range(max_col)]
        for r in rows_dict[1:]
    ]
    return pd.DataFrame(data_rows, columns=headers)


def _read_excel_table(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    try:
        return pd.read_excel(file_path, engine="openpyxl")
    except ImportError:
        return _read_xlsx_stdlib(file_path)


def word_window_contract(dataset_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """返回 LPPHK 词级 EEG 窗口与基线扣除合同。"""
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
        raise ValueError(f"LPPHK 窗口样本数必须为正整数：{contract['window_samples']}")
    if contract["baseline_samples"] < 0:
        raise ValueError("LPPHK baseline 样本数不能为负数。")
    if contract["eligibility_window_seconds"] != 3.0:
        raise ValueError("LPPHK 正式事件资格窗口必须为 3 秒。")
    return contract


def signal_preprocessing_contract(dataset_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """生成 LPPHK 连续 EEG 信号预处理合同签名。"""
    config = dict(dataset_config or {})
    body: dict[str, Any] = {
        "dataset": DATASET_ID,
        "openneuro_dataset": OPENNEURO_DATASET_ID,
        "channel_count": EEG_CHANNEL_COUNT,
        "channel_names_sha256": CHANNEL_NAMES_SHA256,
        "expected_source_sampling_rate_hz": float(
            config.get("source_sampling_rate_hz", SOURCE_SAMPLING_RATE_HZ)
        ),
        "ica_sampling_rate_hz": float(ICA_SAMPLING_RATE_HZ),
        "output_sampling_rate_hz": float(
            config.get("target_sampling_rate_hz", TARGET_SAMPLING_RATE_HZ)
        ),
        "reference": "common_average_60ch",
        "bandpass_hz": [
            float(config.get("filter_low_hz", FILTER_LOW_HZ)),
            float(config.get("filter_high_hz", FILTER_HIGH_HZ)),
        ],
        "ica_eog": {
            "method": "fastica",
            "fit_bandpass_hz": [float(ICA_FIT_LOW_HZ), float(FILTER_HIGH_HZ)],
            "n_components": int(ICA_N_COMPONENTS),
            "random_state": int(ICA_RANDOM_STATE),
            "zscore_threshold": float(EOG_ZSCORE_THRESHOLD),
            "max_eog_ics": int(MAX_EOG_ICS),
        },
        "block_segmentation": {
            "policy": "quiz_delimited_4_runs",
            "run1_max_lead_in_seconds": float(RUN1_MAX_LEAD_IN_SECONDS),
            "inter_block_lead_in_seconds": float(INTER_BLOCK_LEAD_IN_SECONDS),
            "tail_pad_seconds": float(BLOCK_TAIL_PAD_SECONDS),
        },
        "scaler": str(config.get("scaler", "RobustScaler")),
        "scaler_scope": "per_run",
        "dtype": "float32",
    }
    body["preprocessing_contract_sha256"] = stable_sha256(body)
    return body


def load_trigger_and_word_annotations(
    trigger_xlsx: str | Path,
    word_xlsx: str | Path,
) -> tuple[list[tuple[str, str]], list[list[str]], pd.DataFrame]:
    """解析触发对照表与词级时间表，修复句内时间倒退与句号 autofill 缺陷并返回 4 个问答分段。

    返回：
    - ``trigger_sequence``: 全部 555 条 ``(trigger_code_str, clean_id_str)``；
    - ``blocks``: 4 个问答自然分段对应的干净句子 ID 列表（共 535 句）；
    - ``words_df``: 修复后的词级 DataFrame（含 ``sid_clean``、``run``、``onset_rel_all``、``dur_clean``、``word_clean``、``normalized_word``、``raw_word_row``）。
    """
    trig_df = _read_excel_table(trigger_xlsx)
    words_df = _read_excel_table(word_xlsx)

    id_col = next(
        (c for c in trig_df.columns if "sentence" in str(c).lower() or "question" in str(c).lower()),
        trig_df.columns[0],
    )
    trig_col = next(
        (c for c in trig_df.columns if "trigger" in str(c).lower()),
        trig_df.columns[1],
    )

    trigger_sequence: list[tuple[str, str]] = []
    blocks: list[list[str]] = []
    current_block: list[str] = []
    for _, row in trig_df.iterrows():
        raw_id = str(row[id_col]).strip()
        raw_code = str(int(float(row[trig_col])))
        clean_id = raw_id.replace(".wav", "").strip()
        trigger_sequence.append((raw_code, clean_id))
        if "question" in raw_id.lower() or "png" in raw_id.lower():
            if current_block:
                blocks.append(current_block)
                current_block = []
        else:
            current_block.append(clean_id)
    if current_block:
        blocks.append(current_block)

    if len(blocks) != len(RUNS):
        raise ValueError(
            f"LPPHK 问答分段数异常：期望 {len(RUNS)} 段，实际 {len(blocks)} 段。"
        )
    sent_ids = [sid for block in blocks for sid in block]
    sid_to_run = {
        sid: RUNS[bi] for bi, block in enumerate(blocks) for sid in block
    }
    sid_to_idx = {sid: idx for idx, sid in enumerate(sent_ids)}

    clean_words = words_df.copy()
    clean_words["raw_word_row"] = np.arange(len(clean_words), dtype=np.int64)
    clean_words["word_id_int"] = pd.to_numeric(clean_words["word_id"], errors="raise").astype(int)
    clean_words["onset_all_f"] = pd.to_numeric(clean_words["onset_all"], errors="raise").astype(float)
    clean_words["offset_all_f"] = pd.to_numeric(clean_words["offset_all"], errors="raise").astype(float)

    # 通过 word_id == 1 严格划分连续句子，避开官方 Excel 的 2.020..2.024 句号 autofill 错误与
    # onset_in_sentence 在 31.4% 句子中倒退的缺陷。
    clean_words["blk"] = (clean_words["word_id_int"] == 1).cumsum() - 1
    if int(clean_words["blk"].nunique()) != len(sent_ids):
        raise ValueError(
            f"LPPHK word_id==1 句数 ({int(clean_words['blk'].nunique())}) "
            f"与非问答触发句数 ({len(sent_ids)}) 不一致。"
        )
    clean_words["sid_clean"] = clean_words["blk"].map(lambda b: sent_ids[int(b)])
    clean_words["sent_order_idx"] = clean_words["sid_clean"].map(sid_to_idx).astype(int)
    clean_words["run"] = clean_words["sid_clean"].map(sid_to_run)

    blk_end = clean_words.groupby("blk")["offset_all_f"].max()
    prev_end = clean_words["blk"].map(blk_end.shift(1, fill_value=0.0))
    clean_words["onset_rel_all"] = (clean_words["onset_all_f"] - prev_end).clip(lower=0.0)
    clean_words["dur_clean"] = (clean_words["offset_all_f"] - clean_words["onset_all_f"]).clip(lower=0.0)
    clean_words["word_clean"] = clean_words["word"].map(
        lambda v: decode_excel_surrogate_escapes(str(v)).strip()
    )
    clean_words["normalized_word"] = clean_words["word_clean"].map(normalize_cantonese_word)
    return trigger_sequence, blocks, clean_words


def match_hardware_triggers(
    events: Sequence[tuple[str, float]],
    trigger_sequence: Sequence[tuple[str, str]],
) -> dict[str, float]:
    """按严格单调顺序将 EEG 事件流对齐至 555 条硬件触发（快路径贪心 + DP LCS 兜底）。"""
    # 快路径：全部 555 条触发无缺失时线性匹配
    j = 0
    greedy: dict[str, float] = {}
    n_ev = len(events)
    for code, sid in trigger_sequence:
        while j < n_ev and events[j][0] != code:
            j += 1
        if j < n_ev:
            greedy[sid] = float(events[j][1])
            j += 1
    if len(greedy) == len(trigger_sequence):
        return greedy

    # 兜底：存在漏触发或杂散按键触发时用严格最长公共子序列（LCS）对齐
    n = len(trigger_sequence)
    m = len(events)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(n - 1, -1, -1):
        code = trigger_sequence[i][0]
        for jj in range(m - 1, -1, -1):
            if events[jj][0] == code:
                dp[i, jj] = 1 + dp[i + 1, jj + 1]
            else:
                dp[i, jj] = dp[i + 1, jj] if dp[i + 1, jj] >= dp[i, jj + 1] else dp[i, jj + 1]

    matched: dict[str, float] = {}
    i, jj = 0, 0
    while i < n and jj < m:
        if events[jj][0] == trigger_sequence[i][0] and dp[i, jj] == 1 + dp[i + 1, jj + 1]:
            matched[trigger_sequence[i][1]] = float(events[jj][1])
            i += 1
            jj += 1
        elif dp[i + 1, jj] >= dp[i, jj + 1]:
            i += 1
        else:
            jj += 1
    return matched


def compute_block_time_bounds(
    tmap: Mapping[str, float],
    blocks: Sequence[Sequence[str]],
    sent_max_offset: Mapping[str, float],
    total_duration_seconds: float,
    *,
    run1_max_lead_in_seconds: float = RUN1_MAX_LEAD_IN_SECONDS,
    inter_block_lead_in_seconds: float = INTER_BLOCK_LEAD_IN_SECONDS,
    tail_pad_seconds: float = BLOCK_TAIL_PAD_SECONDS,
) -> dict[str, tuple[float, float]]:
    """为 4 个自然问答分段计算互不重叠的全局起止时间窗口（秒）。"""
    bounds: dict[str, tuple[float, float]] = {}
    prev_end = 0.0
    for bi, block in enumerate(blocks):
        run = RUNS[bi]
        matched_sids = [sid for sid in block if sid in tmap]
        if not matched_sids:
            raise ValueError(f"LPPHK 分段 {run} 未匹配到任何硬件句触发。")
        first_t = min(float(tmap[sid]) for sid in matched_sids)
        last_end_t = max(
            float(tmap[sid]) + float(sent_max_offset.get(sid, 0.0))
            for sid in matched_sids
        )
        lead_in = (
            float(run1_max_lead_in_seconds)
            if bi == 0
            else float(inter_block_lead_in_seconds)
        )
        run_start = max(prev_end, first_t - lead_in)
        run_end = min(float(total_duration_seconds), last_end_t + float(tail_pad_seconds))
        if run_end <= run_start:
            raise ValueError(
                f"LPPHK 分段 {run} 时间区间无效：[{run_start:.3f}, {run_end:.3f}] s。"
            )
        bounds[run] = (float(run_start), float(run_end))
        prev_end = float(run_end)
    return bounds


def list_openneuro_raw_subjects(
    *,
    bucket: str = OPENNEURO_S3_BUCKET,
    timeout: int = 30,
) -> dict[str, dict[str, tuple[str, int]]]:
    """从 OpenNeuro S3 列出 ``ds004718`` 全部同时包含 ``.set`` 与 ``.fdt`` 的受试者键及大小。"""
    token: str | None = None
    keys: list[tuple[str, int]] = []
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    while True:
        url = f"{bucket}?list-type=2&prefix={OPENNEURO_DATASET_ID}/sub-HK&max-keys=1000"
        if token:
            url += f"&continuation-token={urllib.parse.quote(token)}"
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            root = ET.fromstring(resp.read())
        for elem in root.findall("s3:Contents", ns):
            k_elem = elem.find("s3:Key", ns)
            s_elem = elem.find("s3:Size", ns)
            if k_elem is None or s_elem is None or not k_elem.text:
                continue
            key = k_elem.text
            size = int(s_elem.text or "0")
            if "/eeg/" in key and (key.endswith(".set") or key.endswith(".fdt")):
                keys.append((key, size))
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            tok_elem = root.find("s3:NextContinuationToken", ns)
            token = tok_elem.text if tok_elem is not None else None
            if not token:
                break
        else:
            break

    by_sub: dict[str, dict[str, tuple[str, int]]] = {}
    for key, size in keys:
        parts = key.split("/")
        if len(parts) < 2:
            continue
        sub = parts[1]
        by_sub.setdefault(sub, {})[Path(key).suffix.lower()] = (key, size)
    return {
        sub: info
        for sub, info in sorted(by_sub.items())
        if ".set" in info and ".fdt" in info
    }


def _download_single_s3_file(
    s3_key: str,
    dst_path: str | Path,
    *,
    bucket: str = OPENNEURO_S3_BUCKET,
    timeout: int = 60,
    retries: int = 4,
) -> Path:
    dst = Path(dst_path)
    if dst.is_file() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{bucket}/{urllib.parse.quote(s3_key, safe='/')}"
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                data = resp.read()
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            return dst
        except Exception as exc:
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"下载 {url} 失败：{last_exc}") from last_exc


def download_parallel_ranges(
    s3_key: str,
    dst_path: str | Path,
    total_size: int,
    *,
    bucket: str = OPENNEURO_S3_BUCKET,
    chunk_mb: int = 16,
    workers: int = 8,
    timeout: int = 60,
    retries: int = 6,
) -> tuple[Path, float]:
    """使用并发 HTTP Range 分块下载大体积 OpenNeuro S3 ``.fdt/.set`` 文件，规避单流卡死。"""
    dst = Path(dst_path)
    if dst.is_file() and dst.stat().st_size == int(total_size):
        return dst, 0.0
    dst.parent.mkdir(parents=True, exist_ok=True)
    url = f"{bucket}/{urllib.parse.quote(s3_key, safe='/')}"
    chunk_sz = max(1, int(chunk_mb)) * 1024 * 1024
    ranges = [
        (start, min(start + chunk_sz - 1, int(total_size) - 1))
        for start in range(0, int(total_size), chunk_sz)
    ]
    t0 = time.time()

    def _fetch_chunk(item: tuple[int, tuple[int, int]]) -> tuple[int, bytes]:
        idx, (a, b) = item
        expected_len = b - a + 1
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    buf = resp.read()
                if len(buf) == expected_len:
                    return idx, buf
                last_err = RuntimeError(
                    f"分块字节数不匹配：{len(buf)} vs {expected_len}"
                )
            except Exception as exc:
                last_err = exc
            time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"下载分块 {idx} 失败（{s3_key}）：{last_err}")

    chunks: list[bytes | None] = [None] * len(ranges)
    n_workers = max(1, min(int(workers), len(ranges)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_fetch_chunk, (i, r)) for i, r in enumerate(ranges)]
        for fut in concurrent.futures.as_completed(futs):
            idx, buf = fut.result()
            chunks[idx] = buf

    tmp = dst.with_suffix(dst.suffix + ".part")
    with tmp.open("wb") as handle:
        for buf in chunks:
            assert buf is not None
            handle.write(buf)
    os.replace(tmp, dst)
    return dst, time.time() - t0


def ensure_annotation_files(
    raw_root: str | Path,
    *,
    download: bool = True,
    bucket: str = OPENNEURO_S3_BUCKET,
) -> tuple[Path, Path]:
    """定位或自动下载 LPPHK 官方触发对照表与词级时间戳 Excel。"""
    root = Path(raw_root)
    ann_dir = root / "sourcedata" / "annotation"
    trig_candidates = (
        ann_dir / "EEG_trigger_and_sentence_number.xlsx",
        root / "EEG_trigger_and_sentence_number.xlsx",
    )
    word_candidates = (
        ann_dir / "lppHK_timing_word_information.xlsx",
        root / "lppHK_timing_word_information.xlsx",
    )
    trig_path = next((p for p in trig_candidates if p.is_file()), trig_candidates[0])
    word_path = next((p for p in word_candidates if p.is_file()), word_candidates[0])
    if not trig_path.is_file():
        if not download:
            raise FileNotFoundError(f"LPPHK 触发对照表缺失：{trig_path}")
        _download_single_s3_file(TRIGGER_XLSX_S3_KEY, trig_path, bucket=bucket)
    if not word_path.is_file():
        if not download:
            raise FileNotFoundError(f"LPPHK 词级时间戳表缺失：{word_path}")
        _download_single_s3_file(WORD_XLSX_S3_KEY, word_path, bucket=bucket)
    return trig_path, word_path


def preprocess_lpphk_continuous_eeg(
    raw_ct: np.ndarray,
    channel_names: Sequence[str],
    *,
    source_sampling_rate_hz: float = SOURCE_SAMPLING_RATE_HZ,
    mne_n_jobs: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """执行 LPPHK 慢波保全 EEG 预处理：CAR -> 100 Hz -> 0.1–40 Hz -> FastICA 去眼电 -> 50 Hz。"""
    import mne
    from scipy.signal import resample_poly

    data = np.asarray(raw_ct, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] != len(channel_names):
        raise ValueError(
            f"LPPHK 原始信号形状 {data.shape} 与通道名数量 {len(channel_names)} 不一致。"
        )
    ch_to_idx = {str(name).strip().upper(): idx for idx, name in enumerate(channel_names)}
    missing_ch = [c for c in LPPHK_NEUROSCAN60_CHANNEL_NAMES if c not in ch_to_idx]
    if missing_ch:
        raise ValueError(f"LPPHK 原始记录缺少规范头皮通道：{missing_ch[:5]}")

    scalp_idx = [ch_to_idx[c] for c in LPPHK_NEUROSCAN60_CHANNEL_NAMES]
    x_scalp = data[scalp_idx]
    x_scalp = x_scalp - np.mean(x_scalp, axis=0, keepdims=True)

    sr = float(source_sampling_rate_hz)
    decim = int(round(sr / float(ICA_SAMPLING_RATE_HZ)))
    if decim < 1 or abs(sr - decim * float(ICA_SAMPLING_RATE_HZ)) > 1e-3:
        raise ValueError(
            f"LPPHK 原始采样率 {sr} Hz 无法整除至 {ICA_SAMPLING_RATE_HZ} Hz。"
        )
    x100 = resample_poly(x_scalp, 1, decim, axis=1)

    eog_arrays: list[np.ndarray] = []
    eog_names: list[str] = []
    for eog_ch in ("VEO", "HEO"):
        if eog_ch in ch_to_idx:
            eog_arrays.append(resample_poly(data[ch_to_idx[eog_ch]], 1, decim))
            eog_names.append(eog_ch)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info = mne.create_info(
            list(LPPHK_NEUROSCAN60_CHANNEL_NAMES) + eog_names,
            sfreq=float(ICA_SAMPLING_RATE_HZ),
            ch_types=["eeg"] * EEG_CHANNEL_COUNT + ["eog"] * len(eog_names),
        )
        stacked = (
            np.vstack([x100] + eog_arrays) * 1e-6 if eog_arrays else (x100 * 1e-6)
        )
        raw_pb = mne.io.RawArray(stacked, info, verbose=False)
        raw_pb.filter(
            float(FILTER_LOW_HZ),
            float(FILTER_HIGH_HZ),
            n_jobs=int(mne_n_jobs),
            verbose=False,
        )

        eog_inds: list[int] = []
        if eog_names:
            raw_fit = raw_pb.copy().filter(
                float(ICA_FIT_LOW_HZ),
                float(FILTER_HIGH_HZ),
                n_jobs=int(mne_n_jobs),
                verbose=False,
            )
            ica = mne.preprocessing.ICA(
                n_components=int(ICA_N_COMPONENTS),
                random_state=int(ICA_RANDOM_STATE),
                method="fastica",
                max_iter=int(ICA_MAX_ITER),
            )
            ica.fit(raw_fit, picks="eeg", verbose=False)
            found_inds, _ = ica.find_bads_eog(
                raw_fit,
                ch_name=eog_names,
                threshold=float(EOG_ZSCORE_THRESHOLD),
                verbose=False,
            )
            eog_inds = [int(i) for i in list(found_inds)[: int(MAX_EOG_ICS)]]
            ica.exclude = list(eog_inds)
            ica.apply(raw_pb, verbose=False)

    x100_clean = raw_pb.get_data(picks="eeg") * 1e6
    down_50 = int(round(float(ICA_SAMPLING_RATE_HZ) / float(TARGET_SAMPLING_RATE_HZ)))
    x50 = resample_poly(x100_clean, 1, down_50, axis=1)
    meta = {
        "n_eog_ics": len(eog_inds),
        "eog_ic_indices": eog_inds,
        "eog_channels_used": eog_names,
    }
    return x50, meta


def slice_and_scale_run_signals(
    eeg_50hz: np.ndarray,
    block_bounds: Mapping[str, tuple[float, float]],
    *,
    output_sampling_rate_hz: float = TARGET_SAMPLING_RATE_HZ,
) -> dict[str, tuple[np.ndarray, float, float]]:
    """按 4 个分段边界切取 50 Hz 信号并执行逐段通道级 RobustScaler。"""
    from sklearn.preprocessing import RobustScaler

    total_samples = int(eeg_50hz.shape[1])
    sr = float(output_sampling_rate_hz)
    outputs: dict[str, tuple[np.ndarray, float, float]] = {}
    for run in RUNS:
        start_sec, end_sec = block_bounds[run]
        s0 = max(0, min(total_samples - 1, int(round(start_sec * sr))))
        s1 = max(s0 + 1, min(total_samples, int(round(end_sec * sr))))
        seg = np.asarray(eeg_50hz[:, s0:s1], dtype=np.float64)
        scaled = RobustScaler().fit_transform(seg.T).T.astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError(f"LPPHK {run} RobustScaler 输出包含非有限值 (NaN/Inf)。")
        actual_start_sec = float(s0) / sr
        actual_end_sec = float(s1) / sr
        outputs[run] = (scaled, actual_start_sec, actual_end_sec)
    return outputs


def _inspect_cached_subject_runs(
    signal_dir: Path,
    subject: str,
    expected_contract_sha: str,
) -> dict[str, dict[str, Any]] | None:
    """检查受试者 4 段信号与 sidecar 是否均已完整物化且契约一致。"""
    sidecars: dict[str, dict[str, Any]] = {}
    for run in RUNS:
        sig_p, meta_p = broderick_eeg_signal_paths(signal_dir, subject, run)
        if not sig_p.is_file() or not meta_p.is_file():
            return None
        try:
            sc = _read_json(meta_p)
        except Exception:
            return None
        if sc.get("dataset") != DATASET_ID:
            return None
        if sc.get("preprocessing_contract_sha256") != expected_contract_sha:
            return None
        if int(sc.get("channel_count", -1)) != EEG_CHANNEL_COUNT:
            return None
        if not isinstance(sc.get("sentence_latencies_seconds"), Mapping):
            return None
        sidecars[run] = sc
    return sidecars


def _fetch_raw_subject_files(
    subject: str,
    raw_root: Path,
    s3_info: Mapping[str, tuple[str, int]] | None,
    *,
    download: bool,
    bucket: str,
    range_workers: int,
) -> tuple[Path, Path | None, bool, bool, float, dict[str, Any] | None]:
    """获取单个受试者的 ``.set`` 与 ``.fdt`` 本地路径；先验 ``.set`` 字节契约避免无效下载截断 ``.fdt``。"""
    import scipy.io as sio

    eeg_dir = raw_root / subject / "eeg"
    local_set = eeg_dir / f"{subject}_task-lppHK_eeg.set"
    local_fdt = eeg_dir / f"{subject}_task-lppHK_eeg.fdt"
    cleanup_set = False
    cleanup_fdt = False
    dl_sec = 0.0

    if s3_info is not None:
        k_set, sz_set = s3_info[".set"]
        k_fdt, sz_fdt = s3_info[".fdt"]
        if not (local_set.is_file() and local_set.stat().st_size == int(sz_set)):
            if not download:
                raise FileNotFoundError(f"LPPHK 原始 .set 缺失：{local_set}")
            _, dt = download_parallel_ranges(
                k_set, local_set, sz_set, bucket=bucket, chunk_mb=8, workers=min(4, range_workers)
            )
            dl_sec += dt
            cleanup_set = True

        # 先读 200 KB .set 头信息核验 S3 上的 .fdt 长度，提前秒级拦截截断损坏文件
        mat = sio.loadmat(str(local_set), squeeze_me=True, struct_as_record=False)
        expected_fdt_bytes = int(mat["nbchan"]) * int(mat["pnts"]) * 4
        if int(sz_fdt) != expected_fdt_bytes:
            return (
                local_set,
                None,
                cleanup_set,
                False,
                dl_sec,
                {
                    "status": "excluded",
                    "subject": subject,
                    "reason": "corrupted_fdt_size_mismatch",
                    "expected_bytes": expected_fdt_bytes,
                    "actual_bytes": int(sz_fdt),
                },
            )

        if not (local_fdt.is_file() and local_fdt.stat().st_size == int(sz_fdt)):
            if not download:
                raise FileNotFoundError(f"LPPHK 原始 .fdt 缺失：{local_fdt}")
            _, dt = download_parallel_ranges(
                k_fdt, local_fdt, sz_fdt, bucket=bucket, chunk_mb=16, workers=range_workers
            )
            dl_sec += dt
            cleanup_fdt = True
    else:
        if not local_set.is_file() or not local_fdt.is_file():
            raise FileNotFoundError(f"LPPHK 本地原始文件缺失：{local_set} / {local_fdt}")

    return local_set, local_fdt, cleanup_set, cleanup_fdt, dl_sec, None


def _materialize_subject_from_raw(
    *,
    subject: str,
    set_path: Path,
    fdt_path: Path,
    signal_dir: Path,
    trigger_sequence: Sequence[tuple[str, str]],
    blocks: Sequence[Sequence[str]],
    sent_max_offset: Mapping[str, float],
    contract: Mapping[str, Any],
    mne_n_jobs: int = 1,
) -> dict[str, Any]:
    """从单受试者原始 ``.set/.fdt`` 校验、去眼电滤波、切分 4 段并原子写出 ``.npy/.json``。"""
    import scipy.io as sio

    mat = sio.loadmat(str(set_path), squeeze_me=True, struct_as_record=False)
    srate = float(mat["srate"])
    nbchan = int(mat["nbchan"])
    pnts = int(mat["pnts"])
    expected_fdt_bytes = nbchan * pnts * 4
    actual_fdt_bytes = int(fdt_path.stat().st_size)
    if actual_fdt_bytes != expected_fdt_bytes:
        return {
            "status": "excluded",
            "subject": subject,
            "reason": "corrupted_fdt_size_mismatch",
            "expected_bytes": expected_fdt_bytes,
            "actual_bytes": actual_fdt_bytes,
        }

    ch_names = [str(c.labels).strip() for c in mat["chanlocs"]]
    events = [
        (
            str(getattr(e, "type", "")).strip(),
            (float(getattr(e, "latency", 0.0)) - 1.0) / srate,
        )
        for e in mat["event"]
    ]
    tmap = match_hardware_triggers(events, trigger_sequence)
    all_story_sids = [sid for block in blocks for sid in block]
    matched_story_sents = sum(1 for sid in all_story_sids if sid in tmap)
    if matched_story_sents < int(MIN_MATCHED_SENTENCES):
        return {
            "status": "excluded",
            "subject": subject,
            "reason": "insufficient_matched_story_triggers",
            "matched_sents": int(matched_story_sents),
            "required_sents": int(MIN_MATCHED_SENTENCES),
        }

    raw_f32 = np.fromfile(str(fdt_path), dtype="<f4")
    if raw_f32.size != nbchan * pnts:
        return {
            "status": "excluded",
            "subject": subject,
            "reason": "corrupted_fdt_float_count",
            "expected_floats": int(nbchan * pnts),
            "actual_floats": int(raw_f32.size),
        }
    raw_ct = raw_f32.reshape((pnts, nbchan)).T
    total_dur = float(pnts) / srate
    block_bounds = compute_block_time_bounds(
        tmap, blocks, sent_max_offset, total_dur
    )

    eeg_50hz, ica_meta = preprocess_lpphk_continuous_eeg(
        raw_ct,
        ch_names,
        source_sampling_rate_hz=srate,
        mne_n_jobs=mne_n_jobs,
    )
    run_outputs = slice_and_scale_run_signals(
        eeg_50hz,
        block_bounds,
        output_sampling_rate_hz=float(contract["output_sampling_rate_hz"]),
    )

    sidecars: dict[str, dict[str, Any]] = {}
    for bi, run in enumerate(RUNS):
        scaled, run_start_sec, run_end_sec = run_outputs[run]
        sig_path, sidecar_path = broderick_eeg_signal_paths(signal_dir, subject, run)
        _write_array_atomic(sig_path, scaled)
        rec_id = f"{DATASET_ID}|{subject}|{run}"
        run_sids = blocks[bi]
        run_latencies = {
            sid: round(float(tmap[sid] - run_start_sec), 6)
            for sid in run_sids
            if sid in tmap
        }
        sidecar = {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "recording_id": rec_id,
            "subject": subject,
            "run": run,
            "split": DEFAULT_RUN_SPLIT[run],
            "source_file": set_path.name,
            "signal_file": sig_path.name,
            "signal_file_sha256": sha256_file(sig_path),
            "channel_count": EEG_CHANNEL_COUNT,
            "channel_names": list(LPPHK_NEUROSCAN60_CHANNEL_NAMES),
            "channel_names_sha256": CHANNEL_NAMES_SHA256,
            "source_first_samp": 0,
            "source_sampling_rate_hz": float(srate),
            "output_first_samp": 0,
            "output_sampling_rate_hz": float(contract["output_sampling_rate_hz"]),
            "output_sample_count": int(scaled.shape[1]),
            "duration_seconds": float(scaled.shape[1]) / float(contract["output_sampling_rate_hz"]),
            "global_run_start_seconds": round(float(run_start_sec), 6),
            "global_run_end_seconds": round(float(run_end_sec), 6),
            "matched_story_sentences_total": int(matched_story_sents),
            "matched_run_sentences": int(len(run_latencies)),
            "sentence_latencies_seconds": run_latencies,
            "dtype": "float32",
            "preprocessing_contract_sha256": str(contract["preprocessing_contract_sha256"]),
            **ica_meta,
        }
        _write_json_atomic(sidecar_path, sidecar)
        sidecars[run] = sidecar

    return {
        "status": "ok",
        "subject": subject,
        "matched_sents": int(matched_story_sents),
        "n_eog_ics": int(ica_meta["n_eog_ics"]),
        "sidecars": sidecars,
    }


def build_subject_event_rows(
    subject: str,
    sidecars_by_run: Mapping[str, Mapping[str, Any]],
    words_df: pd.DataFrame,
    *,
    contract: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """根据受试者 4 段 sidecar 与修复后词级表构建标准 14 列事件行与记录审计信息。"""
    from braindecoding.evaluation.sequence_decoding_evaluation import is_content_word

    rows: list[dict[str, Any]] = []
    rec_stats: list[dict[str, Any]] = []
    win_off = float(contract["window_start_offset_seconds"])
    win_sec = float(contract["window_seconds"])
    elig_sec = float(contract["eligibility_window_seconds"])

    for run in RUNS:
        sc = sidecars_by_run[run]
        rec_id = f"{DATASET_ID}|{subject}|{run}"
        split = DEFAULT_RUN_SPLIT[run]
        duration_sec = float(sc["duration_seconds"])
        latencies = sc["sentence_latencies_seconds"]
        run_words = words_df[words_df["run"].eq(run)]

        rec_idx = 0
        trainable_cnt = 0
        for row in run_words.itertuples(index=False):
            sid = str(row.sid_clean)
            norm_word = str(row.normalized_word)
            dur = max(0.0, float(row.dur_clean))
            if sid not in latencies:
                # 保留缺失触发句的原始文本行并显式标不可训练，保证跨被试材料文本指纹严格一致
                onset = 0.0
                offset = 0.0
                win_start = 0.0
                win_end = 0.0
                trainable = False
                exclusion_reason = "missing_sentence_trigger"
            else:
                onset = float(latencies[sid]) + float(row.onset_rel_all)
                offset = onset + dur
                win_start = onset + win_off
                win_end = win_start + win_sec
                elig_end = win_start + elig_sec
                in_bounds = win_start >= 0.0 and elig_end <= duration_sec
                trainable = bool(in_bounds and norm_word)
                exclusion_reason = (
                    ""
                    if trainable
                    else ("window_out_of_bounds" if not in_bounds else "empty_word")
                )
            if trainable:
                trainable_cnt += 1
            rows.append(
                {
                    "事件编号": f"{rec_id}|{rec_idx:06d}",
                    "受试者": subject,
                    "记录编号": rec_id,
                    "材料编号": f"{DATASET_ID}|{run}",
                    "划分单元": f"{DATASET_ID}|{run}",
                    "记录内序号": rec_idx,
                    "词": str(row.word_clean),
                    "标准词": norm_word,
                    "开始时间": round(onset, 6),
                    "结束时间": round(offset, 6),
                    "上下文编号": f"{DATASET_ID}|{run}|sent-{sid}",
                    "数据划分": split,
                    "是否可训练": trainable,
                    "排除原因": exclusion_reason,
                    "运行编号": run,
                    "时长": round(dur, 6),
                    "窗口开始": round(win_start, 6),
                    "窗口结束": round(win_end, 6),
                    "对齐词索引": int(row.raw_word_row),
                    "原始句子编号": int(row.sent_order_idx),
                    "是否内容词": bool(is_content_word(norm_word, "zh")),
                }
            )
            rec_idx += 1

        rec_stats.append(
            {
                "recording_id": rec_id,
                "subject": subject,
                "run": run,
                "split": split,
                "duration_seconds": round(duration_sec, 4),
                "output_sample_count": int(sc["output_sample_count"]),
                "matched_run_sentences": int(sc.get("matched_run_sentences", 0)),
                "n_eog_ics": int(sc.get("n_eog_ics", 0)),
                "event_count": int(rec_idx),
                "trainable_count": int(trainable_cnt),
            }
        )
    return rows, rec_stats


def materialize_lpphk_dataset(
    raw_root: str | Path,
    output_root: str | Path,
    *,
    dataset_config: Mapping[str, Any] | None = None,
    text_embedding_config: Mapping[str, Any] | None = None,
    subjects: Sequence[str] | None = None,
    download: bool = True,
    cleanup_raw: bool = True,
    materialize_text: bool = True,
    force: bool = False,
    mne_n_jobs: int = 1,
    range_workers: int = 8,
    show_progress: bool = True,
) -> dict[str, Any]:
    """流式物化 LPPHK (ds004718) 全部有效受试者的 4 段 50 Hz EEG、标准事件表与 BGE-M3 词向量缓存。"""
    ds_cfg = dict(dataset_config or {})
    raw_dir = Path(raw_root)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(output_root)
    event_path = out_dir / "events" / "events.csv"
    signal_dir = out_dir / "signals" / "eeg_50hz"
    text_path = out_dir / "text" / "bge_m3_cls_normalized" / "embeddings.npz"
    signal_dir.mkdir(parents=True, exist_ok=True)

    trig_xlsx, word_xlsx = ensure_annotation_files(raw_dir, download=download)
    trigger_sequence, blocks, words_df = load_trigger_and_word_annotations(
        trig_xlsx, word_xlsx
    )
    sent_max_offset = (
        (words_df["onset_rel_all"] + words_df["dur_clean"])
        .groupby(words_df["sid_clean"])
        .max()
        .to_dict()
    )

    s3_subs_map: dict[str, dict[str, tuple[str, int]]] | None = None
    if download:
        s3_subs_map = list_openneuro_raw_subjects()
        available_subjects = tuple(sorted(s3_subs_map.keys()))
    else:
        available_subjects = tuple(
            sorted(
                p.name
                for p in raw_dir.glob("sub-HK*")
                if (p / "eeg" / f"{p.name}_task-lppHK_eeg.set").is_file()
            )
        )
        if not available_subjects:
            available_subjects = SUBJECTS

    if subjects is not None:
        target_subjects = [str(s) for s in subjects]
    else:
        target_subjects = list(available_subjects)

    contract = signal_preprocessing_contract(ds_cfg)
    contract_sha = str(contract["preprocessing_contract_sha256"])
    win_contract = word_window_contract(ds_cfg)

    subject_sidecars: dict[str, dict[str, dict[str, Any]]] = {}
    excluded_subjects: list[dict[str, Any]] = []
    pending_subjects: list[str] = []

    for sub in target_subjects:
        if not force:
            cached = _inspect_cached_subject_runs(signal_dir, sub, contract_sha)
            if cached is not None:
                subject_sidecars[sub] = cached
                if show_progress:
                    print(
                        f"  [LPPHK CACHED] {sub}: 4 runs ready "
                        f"(sents={cached['run-01'].get('matched_story_sentences_total', '?')}/535, "
                        f"eog_ics={cached['run-01'].get('n_eog_ics', '?')})",
                        flush=True,
                    )
                continue
        if s3_subs_map is not None and sub not in s3_subs_map:
            excluded_subjects.append(
                {"subject": sub, "reason": "missing_raw_eeg_on_openneuro_s3"}
            )
            continue
        pending_subjects.append(sub)

    # 流水线预取：单线程后台下载下一受试者的 .set/.fdt，主线程串行执行 MNE 滤波与 FastICA（零线程竞争）
    if pending_subjects:
        if show_progress:
            print(
                f"[LPPHK] 流式物化 {len(pending_subjects)}/{len(target_subjects)} 名受试者 "
                f"（已缓存 {len(subject_sidecars)} 名，cleanup_raw={cleanup_raw}）",
                flush=True,
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            next_future: concurrent.futures.Future | None = prefetch_pool.submit(
                _fetch_raw_subject_files,
                pending_subjects[0],
                raw_dir,
                s3_subs_map[pending_subjects[0]] if s3_subs_map is not None else None,
                download=download,
                bucket=OPENNEURO_S3_BUCKET,
                range_workers=range_workers,
            )
            for idx, sub in enumerate(pending_subjects):
                assert next_future is not None
                t_start = time.time()
                preflight_excl: dict[str, Any] | None = None
                try:
                    set_p, fdt_p, clean_set, clean_fdt, dl_sec, preflight_excl = next_future.result()
                except Exception as exc:
                    excluded_subjects.append(
                        {"subject": sub, "reason": f"download_error: {exc}"}
                    )
                    if show_progress:
                        print(f"  [LPPHK SKIP] {sub}: download_error ({exc})", flush=True)
                    set_p = fdt_p = None  # type: ignore[assignment]
                    clean_set = clean_fdt = False
                    dl_sec = 0.0

                # 在主线程执行当前受试者预处理的同时，预取下一名受试者原始文件
                if idx + 1 < len(pending_subjects):
                    nxt_sub = pending_subjects[idx + 1]
                    next_future = prefetch_pool.submit(
                        _fetch_raw_subject_files,
                        nxt_sub,
                        raw_dir,
                        s3_subs_map[nxt_sub] if s3_subs_map is not None else None,
                        download=download,
                        bucket=OPENNEURO_S3_BUCKET,
                        range_workers=range_workers,
                    )
                else:
                    next_future = None

                if preflight_excl is not None:
                    excluded_subjects.append(preflight_excl)
                    if show_progress:
                        print(
                            f"  [LPPHK QC-SKIP {idx + 1}/{len(pending_subjects)}] {sub}: "
                            f"{preflight_excl['reason']}",
                            flush=True,
                        )
                    if cleanup_raw and clean_set and set_p is not None:
                        set_p.unlink(missing_ok=True)
                    continue

                if set_p is None or fdt_p is None:
                    continue
                try:
                    t_proc = time.time()
                    result = _materialize_subject_from_raw(
                        subject=sub,
                        set_path=set_p,
                        fdt_path=fdt_p,
                        signal_dir=signal_dir,
                        trigger_sequence=trigger_sequence,
                        blocks=blocks,
                        sent_max_offset=sent_max_offset,
                        contract=contract,
                        mne_n_jobs=mne_n_jobs,
                    )
                    proc_sec = time.time() - t_proc
                    if result["status"] == "ok":
                        subject_sidecars[sub] = result["sidecars"]
                        if show_progress:
                            print(
                                f"  [LPPHK DONE {idx + 1}/{len(pending_subjects)}] {sub}: "
                                f"dl={dl_sec:.1f}s proc={proc_sec:.1f}s | "
                                f"sents={result['matched_sents']}/535 eog_ics={result['n_eog_ics']}",
                                flush=True,
                            )
                    else:
                        excluded_subjects.append(result)
                        if show_progress:
                            print(
                                f"  [LPPHK QC-SKIP {idx + 1}/{len(pending_subjects)}] {sub}: "
                                f"{result['reason']}",
                                flush=True,
                            )
                except Exception as exc:
                    excluded_subjects.append(
                        {"subject": sub, "reason": f"preprocess_error: {exc}"}
                    )
                    if show_progress:
                        print(
                            f"  [LPPHK ERROR {idx + 1}/{len(pending_subjects)}] {sub}: {exc}",
                            flush=True,
                        )
                finally:
                    if cleanup_raw:
                        if clean_fdt:
                            fdt_p.unlink(missing_ok=True)
                        if clean_set:
                            set_p.unlink(missing_ok=True)
                        try:
                            if fdt_p.parent.is_dir() and not any(fdt_p.parent.iterdir()):
                                fdt_p.parent.rmdir()
                            if fdt_p.parent.parent.is_dir() and not any(fdt_p.parent.parent.iterdir()):
                                fdt_p.parent.parent.rmdir()
                        except OSError:
                            pass
                del t_start

    valid_subjects = [sub for sub in target_subjects if sub in subject_sidecars]
    if not valid_subjects:
        raise RuntimeError(
            f"LPPHK 未成功物化任何受试者（excluded={excluded_subjects}）。"
        )

    all_rows: list[dict[str, Any]] = []
    recording_stats: list[dict[str, Any]] = []
    for sub in valid_subjects:
        sub_rows, sub_stats = build_subject_event_rows(
            sub,
            subject_sidecars[sub],
            words_df,
            contract=win_contract,
        )
        all_rows.extend(sub_rows)
        recording_stats.extend(sub_stats)

    table = pd.DataFrame(all_rows)[list(PERSISTED_COLUMNS)].reset_index(drop=True)
    table["是否可训练"] = table["是否可训练"].astype(bool)
    table["排除原因"] = table["排除原因"].astype(str)
    validate_event_table(table)

    audit = {
        "dataset": DATASET_ID,
        "raw_dataset_name": RAW_DATASET_NAME,
        "openneuro_dataset_id": OPENNEURO_DATASET_ID,
        "scope": CORE_SCOPE,
        "requested_subject_count": len(target_subjects),
        "valid_subject_count": len(valid_subjects),
        "excluded_subject_count": len(excluded_subjects),
        "excluded_subjects": excluded_subjects,
        "run_count": len(RUNS),
        "recording_count": len(recording_stats),
        "total_events": int(len(table)),
        "trainable_events": int(table["是否可训练"].astype(bool).sum()),
        "unique_normalized_words": int(table["标准词"].nunique()),
        "recordings": recording_stats,
    }
    write_event_product(
        table,
        event_path,
        manifest_kwargs={
            "dataset": DATASET_ID,
            "project_root": PROJECT_ROOT,
            "source_raw_roots": [raw_dir],
            "artifact_dependencies": [str(trig_xlsx), str(word_xlsx)],
            "context_definition": "lpphk_535_sentences_quiz_delimited_4_runs_onset_rel_all_fixed",
            "window_contract": win_contract,
            "source_contract": contract,
            "audit": audit,
            "builder_sources": [Path(__file__)],
        },
    )

    text_cfg = dict(DEFAULT_TEXT_EMBEDDING_CONFIG)
    if text_embedding_config:
        text_cfg.update(dict(text_embedding_config))
    if materialize_text:
        if force and text_path.is_file():
            text_path.unlink(missing_ok=True)
        words = sorted(
            set(table.loc[table["是否可训练"].astype(bool), "标准词"].astype(str))
        )
        text_data.ensure_text_embedding_cache(words, text_cfg, text_path)

    return {
        "dataset": DATASET_ID,
        "event_table": str(event_path),
        "signal_dir": str(signal_dir),
        "text_embeddings": str(text_path),
        "valid_subjects": valid_subjects,
        "excluded_subjects": excluded_subjects,
        "recording_count": len(recording_stats),
        "trainable_events": int(audit["trainable_events"]),
    }


__all__ = [
    "CHANNEL_NAMES_SHA256",
    "DATASET_ID",
    "DEFAULT_RUN_SPLIT",
    "DEFAULT_TEXT_EMBEDDING_CONFIG",
    "EEG_CHANNEL_COUNT",
    "EXCLUDE_RAW_CHANNELS",
    "LPPHK_NEUROSCAN60_CHANNEL_NAMES",
    "OPENNEURO_DATASET_ID",
    "RUNS",
    "SOURCE_SAMPLING_RATE_HZ",
    "SUBJECTS",
    "TARGET_SAMPLING_RATE_HZ",
    "build_subject_event_rows",
    "compute_block_time_bounds",
    "decode_excel_surrogate_escapes",
    "download_parallel_ranges",
    "ensure_annotation_files",
    "list_openneuro_raw_subjects",
    "load_trigger_and_word_annotations",
    "lpphk_neuroscan60_channel_positions",
    "match_hardware_triggers",
    "materialize_lpphk_dataset",
    "normalize_cantonese_word",
    "preprocess_lpphk_continuous_eeg",
    "signal_preprocessing_contract",
    "slice_and_scale_run_signals",
    "word_window_contract",
]
