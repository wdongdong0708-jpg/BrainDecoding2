"""d'Ascoli et al. (Nat. Commun. 2025) 80/10/10 句级确定性哈希划分派生模块。

严格复用已物化 ``pallier2025_full/events/events.csv`` 派生同构的
``events_dascoli_80_10_10.csv``，无需重新下载或重滤波原始 MEG 信号：
1. 复现官方 ``neuralset.splitting.DeterministicSplitter``（SHA-256 + ``random.Random(hashed + seed)``，
   比例 ``train=0.8 / val=0.1 / test=0.1``，默认 ``seed=0.0``）；
2. 通过 ``(主体无关句编号, 规范化句文本)`` 连通分量合并，确保：
   - 跨受试者听到的同一句（即便个别被试漏掉 1 词触发）强制落入同一划分；
   - 跨章节完全重复的相同句子文本强制落入同一划分，实现零跨划分句文本泄漏；
3. 完整保留全部事件行与 ``记录内序号`` 连续性，并通过 ``validate_event_table`` 契约校验。
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from braindecoding.config import project_path
from braindecoding.data.derived_cache import (
    canonical_cache_paths,
    event_manifest_path,
    sha256_file,
    stable_sha256,
)
from braindecoding.data.event_table import validate_event_table
from braindecoding.data.pnpl_dataset_adapter import (
    DEFAULT_PAUSE_GAP_SECONDS,
    PALLIER_EXTRA_INFO_MIN_MATCH_RATIO,
    _download_single_http_file,
    _group_context_indices,
    _pallier_openneuro_url,
    align_pallier_words_to_extra_info,
    load_pallier_extra_info_file,
)
from braindecoding.data.word_window_dataset import (
    DEFAULT_MAX_CONTEXT_WORDS,
    parse_bool_value,
)


DEFAULT_DASCOLI_RATIOS: dict[str, float] = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1,
}
DEFAULT_DASCOLI_SPLIT_SEED: float = 0.0
DEFAULT_DERIVED_FILENAME = "events_dascoli_80_10_10.csv"
_PART_SUFFIX_RE = re.compile(r"(?:-part-\d+|-c\d+)$")
_SUBJECT_SEGMENT_RE = re.compile(r"(?:^|\|)sub-[^|]+(?=\||$)")
_RUN_NUMBER_RE = re.compile(r"run-(\d+)", re.IGNORECASE)


class DascoliDeterministicSplitter:
    """与 ``dascoli_code/neuralset/splitting.py`` 逐位一致的确定性哈希划分器。"""

    def __init__(
        self,
        ratios: Mapping[str, float] | None = None,
        *,
        seed: float = DEFAULT_DASCOLI_SPLIT_SEED,
    ) -> None:
        resolved = dict(ratios or DEFAULT_DASCOLI_RATIOS)
        if not resolved or any(float(v) <= 0.0 for v in resolved.values()):
            raise ValueError(f"划分比例必须全为正数：{resolved}")
        total = float(sum(float(v) for v in resolved.values()))
        if not np.isclose(total, 1.0, atol=1e-8):
            raise ValueError(f"划分比例之和必须为 1.0，当前为 {total}")
        self.ratios: dict[str, float] = {str(k): float(v) for k, v in resolved.items()}
        self.seed = float(seed)
        self._names = list(self.ratios.keys())
        self._cdf = np.cumsum([self.ratios[name] for name in self._names])

    def __call__(self, uid: str) -> str:
        hashed = int(hashlib.sha256(str(uid).encode("utf-8")).hexdigest(), 16)
        rng = random.Random(hashed + self.seed)
        score = rng.random()
        for idx, cdf_val in enumerate(self._cdf):
            if score < float(cdf_val):
                return self._names[idx]
        return self._names[-1]


def canonical_subject_invariant_sentence_key(context_uid: str) -> str:
    """剥离受试者段与超长句 ``-part-XX`` 切分后缀，提取跨受试者共享的句级标识。"""
    text = str(context_uid).strip()
    if not text:
        raise ValueError("上下文编号不能为空。")
    text = _PART_SUFFIX_RE.sub("", text)
    # 若上下文编号意外包含 |sub-XX|，剥离受试者段确保同句跨受试者对齐
    parts = [p for p in text.split("|") if p and not p.lower().startswith("sub-")]
    if not parts:
        cleaned = _SUBJECT_SEGMENT_RE.sub("", text).strip("|")
        return cleaned or text
    return "|".join(parts)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def derive_dascoli_sequence_split_table(
    table: pd.DataFrame,
    *,
    ratios: Mapping[str, float] | None = None,
    seed: float = DEFAULT_DASCOLI_SPLIT_SEED,
    unify_identical_sentence_text: bool = True,
    min_sentence_words_for_text_unify: int = 2,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """从规范中文事件表派生 d'Ascoli 80/10/10 句级哈希划分事件表与审计摘要。"""
    work = table.copy()
    for col in ("是否可训练", "是否内容词", "是否序列末词"):
        if col in work.columns:
            work[col] = work[col].map(lambda v, f=col: parse_bool_value(v, field=f))
    validate_event_table(work)

    if len(work) == 0:
        raise ValueError("事件表为空，无法派生 d'Ascoli 句级划分。")

    # 为每个 (记录编号, 上下文编号) 组提取跨受试者句键与规范化句文本
    group_keys: list[tuple[str, str]] = []
    group_row_indices: list[np.ndarray] = []
    group_base_sent_keys: list[str] = []
    group_sent_texts: list[str] = []

    for (rec_id, ctx_uid), grp in work.groupby(
        ["记录编号", "上下文编号"], sort=False, dropna=False
    ):
        ordered_grp = grp.sort_values("记录内序号", kind="stable")
        words = [
            str(w).strip()
            for w in ordered_grp["标准词"].tolist()
            if str(w).strip()
        ]
        sent_text = " ".join(words)
        base_key = canonical_subject_invariant_sentence_key(str(ctx_uid))
        group_keys.append((str(rec_id), str(ctx_uid)))
        group_row_indices.append(grp.index.to_numpy(dtype=np.int64))
        group_base_sent_keys.append(base_key)
        group_sent_texts.append(sent_text)

    uf = _UnionFind(len(group_keys))
    first_by_base_key: dict[str, int] = {}
    first_by_text: dict[str, int] = {}
    for idx, (base_key, sent_text) in enumerate(
        zip(group_base_sent_keys, group_sent_texts)
    ):
        if base_key in first_by_base_key:
            uf.union(first_by_base_key[base_key], idx)
        else:
            first_by_base_key[base_key] = idx
        if (
            unify_identical_sentence_text
            and sent_text
            and len(sent_text.split()) >= int(min_sentence_words_for_text_unify)
        ):
            if sent_text in first_by_text:
                uf.union(first_by_text[sent_text], idx)
            else:
                first_by_text[sent_text] = idx

    # 为每个连通分量选定确定性字典序最小的 base_key 作为哈希输入，确保与行顺序无关
    comp_members: dict[int, list[int]] = {}
    for idx in range(len(group_keys)):
        comp_members.setdefault(uf.find(idx), []).append(idx)

    splitter = DascoliDeterministicSplitter(ratios=ratios, seed=seed)
    new_splits = np.empty(len(work), dtype=object)
    new_split_units = np.empty(len(work), dtype=object)

    comp_split_counter: Counter[str] = Counter()
    texts_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}

    for root, members in comp_members.items():
        del root
        canonical_key = min(group_base_sent_keys[m] for m in members)
        assigned_split = splitter(canonical_key)
        unit_id = f"dascoli_seq|{canonical_key}"
        comp_split_counter[assigned_split] += 1
        for m in members:
            rows = group_row_indices[m]
            new_splits[rows] = assigned_split
            new_split_units[rows] = unit_id
            st = group_sent_texts[m]
            if st and len(st.split()) >= int(min_sentence_words_for_text_unify):
                texts_by_split.setdefault(assigned_split, set()).add(st)

    work["数据划分"] = new_splits
    work["划分单元"] = new_split_units
    validate_event_table(work)

    # 防泄漏硬核审计
    train_val_overlap = sorted(texts_by_split["train"] & texts_by_split["val"])
    train_test_overlap = sorted(texts_by_split["train"] & texts_by_split["test"])
    val_test_overlap = sorted(texts_by_split["val"] & texts_by_split["test"])
    if unify_identical_sentence_text and (
        train_val_overlap or train_test_overlap or val_test_overlap
    ):
        raise RuntimeError(
            "派生的 d'Ascoli 句级划分存在跨划分重复句子文本泄漏："
            f"train∩val={len(train_val_overlap)}, train∩test={len(train_test_overlap)}, "
            f"val∩test={len(val_test_overlap)}"
        )

    trainable = work["是否可训练"].astype(bool)
    event_counts = {
        sp: int((work["数据划分"].eq(sp) & trainable).sum())
        for sp in ("train", "val", "test")
    }
    total_trainable = max(1, sum(event_counts.values()))
    per_subject_splits: dict[str, dict[str, int]] = {}
    for subj, grp in work[trainable].groupby("受试者", sort=True):
        per_subject_splits[str(subj)] = {
            sp: int(grp["数据划分"].eq(sp).sum()) for sp in ("train", "val", "test")
        }

    summary: dict[str, Any] = {
        "split_policy": "dascoli_sequence_hash_80_10_10",
        "ratios": dict(splitter.ratios),
        "seed": float(splitter.seed),
        "unify_identical_sentence_text": bool(unify_identical_sentence_text),
        "min_sentence_words_for_text_unify": int(min_sentence_words_for_text_unify),
        "total_rows": int(len(work)),
        "trainable_rows": int(trainable.sum()),
        "sentence_components_total": int(len(comp_members)),
        "sentence_components_by_split": {
            sp: int(comp_split_counter.get(sp, 0)) for sp in ("train", "val", "test")
        },
        "trainable_events_by_split": event_counts,
        "trainable_ratios_by_split": {
            sp: round(event_counts[sp] / total_trainable, 4)
            for sp in ("train", "val", "test")
        },
        "cross_split_sentence_text_overlap": {
            "train_val": len(train_val_overlap),
            "train_test": len(train_test_overlap),
            "val_test": len(val_test_overlap),
        },
        "subject_count": int(len(per_subject_splits)),
        "per_subject_trainable_events": per_subject_splits,
    }
    return work, summary


def _extract_run_num_from_row(run_value: str, recording_id: str) -> str | None:
    for raw in (run_value, recording_id):
        text = str(raw or "").strip()
        if not text:
            continue
        m = _RUN_NUMBER_RE.search(text)
        if m:
            return m.group(1).zfill(2)
        if text.isdigit():
            return text.zfill(2)
    return None


def ensure_pallier_extra_info_files(
    extra_info_dir: str | Path,
    *,
    runs: Sequence[str] = tuple(f"{idx:02d}" for idx in range(1, 10)),
    download_if_missing: bool = False,
    dataset: str = "pallier2025_full",
    task: str | None = None,
) -> dict[str, Path]:
    """定位（并可选从 OpenNeuro S3 轻量化补拉）Pallier2025（Listen ds007523 / Read ds007524）``extra_info.tsv`` 文件。"""
    base_dir = Path(extra_info_dir)
    search_dirs = [base_dir, base_dir / "sourcedata"]
    resolved_ds = str(dataset or "pallier2025_full").strip().lower()
    resolved_task = (
        str(task).strip().lower()
        if task
        else ("read" if resolved_ds == "pallier2025_read" else "listen")
    )
    resolved: dict[str, Path] = {}
    for raw_run in runs:
        run_num = str(raw_run).strip().lower().removeprefix("run-").zfill(2)
        fname = f"task-{resolved_task}_run-{run_num}_extra_info.tsv"
        found = next(
            (cand / fname for cand in search_dirs if (cand / fname).is_file()),
            None,
        )
        if found is None and download_if_missing:
            dest = (
                base_dir / fname
                if base_dir.name.lower() == "sourcedata"
                else base_dir / "sourcedata" / fname
            )
            url = _pallier_openneuro_url(
                f"sourcedata/{fname}",
                dataset_name=(
                    "pallier2025_read" if resolved_task == "read" else "pallier2025_full"
                ),
            )
            if _download_single_http_file(url, dest) and dest.is_file():
                found = dest
        if found is not None:
            resolved[run_num] = found
    return resolved


def repair_pallier_event_table_contexts_with_extra_info(
    table: pd.DataFrame,
    extra_info_dir: str | Path,
    *,
    min_match_ratio: float = PALLIER_EXTRA_INFO_MIN_MATCH_RATIO,
    max_context_words: int = DEFAULT_MAX_CONTEXT_WORDS,
    pause_gap_seconds: float = DEFAULT_PAUSE_GAP_SECONDS,
    download_if_missing: bool = False,
    dataset: str | None = None,
    task: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """基于官方 ``extra_info.tsv`` 的 SequenceMatcher 序列对齐修复事件表 ``上下文编号``。

    对匹配率 ``>= min_match_ratio``（默认 0.95）的每条录音赋予官方 ``sequence_id``
    （未对齐边界词按最近已对齐邻词继承）；无法对齐的孤立异常录音则施加录音隔离前缀
    ``unaligned-sub-XX-sent-XXXX``，彻底杜绝与官方 ``sent-XXXX`` 编号碰撞导致并查集串并。
    """
    work = table.copy()
    for col in ("是否可训练", "是否内容词", "是否序列末词"):
        if col in work.columns:
            work[col] = work[col].map(lambda v, f=col: parse_bool_value(v, field=f))
    validate_event_table(work)

    has_run_col = "运行编号" in work.columns
    has_pos_col = "词性" in work.columns
    has_content_col = "是否内容词" in work.columns

    inferred_task = str(task or "").strip().lower()
    if not inferred_task:
        if str(dataset or "").strip().lower() == "pallier2025_read":
            inferred_task = "read"
        elif "任务" in work.columns and len(work) > 0:
            task_vals = {
                str(v).strip().lower()
                for v in work["任务"].dropna().unique().tolist()
                if str(v).strip()
            }
            if task_vals == {"read"}:
                inferred_task = "read"
        if not inferred_task and len(work) > 0:
            first_rec = str(work["记录编号"].iloc[0]).strip().lower()
            if first_rec.startswith("pallier2025_read|"):
                inferred_task = "read"
    resolved_task = inferred_task or "listen"
    resolved_ds = str(
        dataset or ("pallier2025_read" if resolved_task == "read" else "pallier2025_full")
    ).strip().lower()

    observed_runs: set[str] = set()
    rec_to_run: dict[str, str | None] = {}
    for rec_id, grp in work.groupby("记录编号", sort=False, dropna=False):
        run_val = str(grp["运行编号"].iloc[0]) if has_run_col else ""
        r_num = _extract_run_num_from_row(run_val, str(rec_id))
        rec_to_run[str(rec_id)] = r_num
        if r_num is not None:
            observed_runs.add(r_num)

    extra_files = ensure_pallier_extra_info_files(
        extra_info_dir,
        runs=sorted(observed_runs) if observed_runs else tuple(f"{i:02d}" for i in range(1, 10)),
        download_if_missing=download_if_missing,
        dataset=resolved_ds,
        task=resolved_task,
    )
    if not extra_files:
        raise FileNotFoundError(
            f"在 {extra_info_dir} 下未找到任何 Pallier2025 (task={resolved_task}) extra_info.tsv 文件"
            f"（download_if_missing={download_if_missing}）。"
        )

    extra_dfs: dict[str, pd.DataFrame] = {}
    extra_hashes: dict[str, str] = {}
    for run_num, path in sorted(extra_files.items()):
        df_ex = load_pallier_extra_info_file(path)
        if df_ex is not None:
            extra_dfs[run_num] = df_ex
            extra_hashes[run_num] = sha256_file(path)

    new_contexts = work["上下文编号"].astype(str).to_numpy(dtype=object, copy=True)
    new_pos = (
        work["词性"].astype(str).to_numpy(dtype=object, copy=True)
        if has_pos_col
        else None
    )
    new_content = (
        work["是否内容词"].astype(bool).to_numpy(dtype=bool, copy=True)
        if has_content_col
        else None
    )

    recordings_total = 0
    recordings_exact = 0
    recordings_seq_aligned = 0
    recordings_unaligned = 0
    recordings_missing_extra = 0
    min_aligned_ratio = 1.0
    unaligned_recordings: list[dict[str, Any]] = []

    mat_prefix = "pallier2025_read" if resolved_task == "read" else "pallier2025"

    for rec_id, grp in work.groupby("记录编号", sort=False, dropna=False):
        recordings_total += 1
        rec_str = str(rec_id)
        run_num = rec_to_run.get(rec_str)
        if run_num is None or run_num not in extra_dfs:
            recordings_missing_extra += 1
            continue

        ordered = grp.sort_values("记录内序号", kind="stable")
        row_positions = ordered.index.to_numpy(dtype=np.int64)
        sub_id = str(ordered["受试者"].iloc[0]).strip()
        norm_words = ordered["标准词"].fillna("").astype(str).str.strip().tolist()
        onsets = pd.to_numeric(ordered["开始时间"], errors="coerce").to_numpy(dtype=np.float64)
        ends = pd.to_numeric(ordered["结束时间"], errors="coerce").to_numpy(dtype=np.float64)
        canonical_material_prefix = f"{mat_prefix}|run-{run_num}"

        alignment = align_pallier_words_to_extra_info(
            norm_words,
            extra_dfs[run_num],
            min_match_ratio=min_match_ratio,
            ignore_apostrophe_hyphen=(resolved_task == "read"),
        )
        if alignment.get("aligned") and "sequence_ids" in alignment:
            ratio = float(alignment["match_ratio"])
            min_aligned_ratio = min(min_aligned_ratio, ratio)
            if alignment.get("mode") == "exact":
                recordings_exact += 1
            else:
                recordings_seq_aligned += 1
            suffixes = _group_context_indices(
                onsets,
                ends,
                explicit_sentence_ids=alignment["sequence_ids"],
                pause_gap_seconds=pause_gap_seconds,
                max_context_words=max_context_words,
            )
            new_contexts[row_positions] = [
                f"{canonical_material_prefix}|{s}" for s in suffixes
            ]
            if new_pos is not None and "pos" in alignment:
                new_pos[row_positions] = alignment["pos"]
            if new_content is not None and "content_word" in alignment:
                new_content[row_positions] = np.asarray(
                    alignment["content_word"], dtype=bool
                )
        else:
            recordings_unaligned += 1
            unaligned_recordings.append(
                {
                    "recording_id": rec_str,
                    "subject": sub_id,
                    "run": f"run-{run_num}",
                    "match_ratio": round(float(alignment.get("match_ratio", 0.0)), 4),
                }
            )
            suffixes = _group_context_indices(
                onsets,
                ends,
                explicit_sentence_ids=None,
                pause_gap_seconds=pause_gap_seconds,
                max_context_words=max_context_words,
            )
            new_contexts[row_positions] = [
                f"{canonical_material_prefix}|unaligned-{sub_id}-{s}" for s in suffixes
            ]

    changed_rows = int(
        np.sum(new_contexts != work["上下文编号"].astype(str).to_numpy(dtype=object))
    )
    work["上下文编号"] = new_contexts
    if new_pos is not None:
        work["词性"] = new_pos
    if new_content is not None:
        work["是否内容词"] = new_content
    validate_event_table(work)

    audit: dict[str, Any] = {
        "extra_info_dir": str(Path(extra_info_dir)),
        "min_match_ratio": float(min_match_ratio),
        "extra_info_runs_loaded": sorted(extra_dfs.keys()),
        "extra_info_sha256_by_run": extra_hashes,
        "extra_info_signature": stable_sha256(
            {
                "hashes": extra_hashes,
                "min_match_ratio": float(min_match_ratio),
                "max_context_words": int(max_context_words),
            }
        ),
        "recordings_total": int(recordings_total),
        "recordings_exact": int(recordings_exact),
        "recordings_sequence_aligned": int(recordings_seq_aligned),
        "recordings_unaligned_fallback": int(recordings_unaligned),
        "recordings_missing_extra_info": int(recordings_missing_extra),
        "min_aligned_match_ratio": round(float(min_aligned_ratio), 6),
        "changed_rows": int(changed_rows),
        "unaligned_recordings": unaligned_recordings[:20],
    }
    return work, audit


def derive_dascoli_event_table_file(
    *,
    dataset: str = "pallier2025_full",
    source_event_table: str | Path | None = None,
    output_event_table: str | Path | None = None,
    ratios: Mapping[str, float] | None = None,
    seed: float = DEFAULT_DASCOLI_SPLIT_SEED,
    extra_info_dir: str | Path | None = None,
    download_extra_info_if_missing: bool = False,
    update_source_event_table: bool = False,
    min_match_ratio: float = PALLIER_EXTRA_INFO_MIN_MATCH_RATIO,
    force: bool = False,
) -> dict[str, Any]:
    """读取源 ``events.csv``（可选先用 ``extra_info.tsv`` 序列对齐修复句编号）并原子写出 ``events_dascoli_80_10_10.csv``。"""
    src_path = (
        project_path(source_event_table)
        if source_event_table is not None
        else project_path(canonical_cache_paths(dataset)["event_table"])
    )
    if not src_path.is_file():
        raise FileNotFoundError(
            f"源事件表不存在：{src_path}（请先解包 features_{dataset}.tar 或运行缓存物化）。"
        )
    out_path = (
        project_path(output_event_table)
        if output_event_table is not None
        else src_path.parent / DEFAULT_DERIVED_FILENAME
    )
    summary_path = out_path.with_suffix(".summary.json")
    src_sha = sha256_file(src_path)

    resolved_extra_dir: Path | None = None
    expected_extra_sig: str | None = None
    extra_task = "read" if str(dataset).strip().lower() == "pallier2025_read" else "listen"
    if extra_info_dir is not None or download_extra_info_if_missing:
        resolved_extra_dir = (
            Path(extra_info_dir)
            if extra_info_dir is not None
            else (src_path.parent / "extra_info")
        )
        extra_files = ensure_pallier_extra_info_files(
            resolved_extra_dir,
            download_if_missing=bool(download_extra_info_if_missing),
            dataset=dataset,
            task=extra_task,
        )
        if extra_files:
            extra_hashes = {
                run_num: sha256_file(path) for run_num, path in sorted(extra_files.items())
            }
            expected_extra_sig = stable_sha256(
                {
                    "hashes": extra_hashes,
                    "min_match_ratio": float(min_match_ratio),
                    "max_context_words": int(DEFAULT_MAX_CONTEXT_WORDS),
                }
            )
        else:
            raise FileNotFoundError(
                f"指定的 extra_info 目录不含任何 task-{extra_task}_run-XX_extra_info.tsv：{resolved_extra_dir}"
            )

    if not force and out_path.is_file() and summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            existing_extra_sig = (
                existing.get("extra_info_repair", {}).get("extra_info_signature")
                if isinstance(existing.get("extra_info_repair"), dict)
                else None
            )
            extra_sig_ok = (
                expected_extra_sig is None or existing_extra_sig == expected_extra_sig
            )
            source_update_ok = (
                not update_source_event_table
                or bool(existing.get("source_event_table_updated", False))
                or (
                    isinstance(existing.get("extra_info_repair"), dict)
                    and int(existing["extra_info_repair"].get("changed_rows", 1)) == 0
                )
            )
            if (
                existing.get("source_event_table_sha256") == src_sha
                and existing.get("split_policy") == "dascoli_sequence_hash_80_10_10"
                and float(existing.get("seed", -1.0)) == float(seed)
                and extra_sig_ok
                and source_update_ok
            ):
                return {
                    "status": "reused",
                    "source_event_table": str(src_path),
                    "output_event_table": str(out_path),
                    "summary_path": str(summary_path),
                    **existing,
                }
        except Exception:
            pass

    raw_table = pd.read_csv(src_path, keep_default_na=False)
    extra_repair_audit: dict[str, Any] | None = None
    source_updated = False
    if resolved_extra_dir is not None:
        raw_table, extra_repair_audit = repair_pallier_event_table_contexts_with_extra_info(
            raw_table,
            resolved_extra_dir,
            min_match_ratio=min_match_ratio,
            download_if_missing=bool(download_extra_info_if_missing),
            dataset=dataset,
            task=extra_task,
        )
        if update_source_event_table and int(extra_repair_audit["changed_rows"]) > 0:
            tmp_src = src_path.with_suffix(".csv.tmp")
            raw_table.to_csv(tmp_src, index=False, encoding="utf-8", lineterminator="\n")
            tmp_src.replace(src_path)
            src_sha = sha256_file(src_path)
            source_updated = True
            src_manifest_path = event_manifest_path(src_path)
            if src_manifest_path.is_file():
                try:
                    src_manifest = json.loads(
                        src_manifest_path.read_text(encoding="utf-8")
                    )
                    if isinstance(src_manifest, dict):
                        src_manifest.pop("manifest_sha256", None)
                        src_manifest["event_table_sha256"] = src_sha
                        if isinstance(src_manifest.get("audit"), dict):
                            src_manifest["audit"]["extra_info_repair"] = {
                                "extra_info_signature": extra_repair_audit[
                                    "extra_info_signature"
                                ],
                                "changed_rows": int(extra_repair_audit["changed_rows"]),
                                "recordings_exact": int(
                                    extra_repair_audit["recordings_exact"]
                                ),
                                "recordings_sequence_aligned": int(
                                    extra_repair_audit["recordings_sequence_aligned"]
                                ),
                                "recordings_unaligned_fallback": int(
                                    extra_repair_audit["recordings_unaligned_fallback"]
                                ),
                            }
                        src_manifest["manifest_sha256"] = stable_sha256(src_manifest)
                        tmp_manifest = src_manifest_path.with_suffix(".json.tmp")
                        tmp_manifest.write_text(
                            json.dumps(src_manifest, ensure_ascii=False, indent=2)
                            + "\n",
                            encoding="utf-8",
                        )
                        tmp_manifest.replace(src_manifest_path)
                except Exception:
                    pass

    derived_table, summary = derive_dascoli_sequence_split_table(
        raw_table,
        ratios=ratios,
        seed=seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_path.with_suffix(".csv.tmp")
    derived_table.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(out_path)

    payload: dict[str, Any] = {
        "dataset": str(dataset),
        "source_event_table": str(src_path),
        "source_event_table_sha256": src_sha,
        "source_event_table_updated": bool(source_updated),
        "output_event_table": str(out_path),
        "output_event_table_sha256": sha256_file(out_path),
        **summary,
    }
    if extra_repair_audit is not None:
        payload["extra_info_repair"] = extra_repair_audit
    tmp_json = summary_path.with_suffix(".json.tmp")
    tmp_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_json.replace(summary_path)
    return {"status": "created", "summary_path": str(summary_path), **payload}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "基于已物化的 events.csv 零重下派生 d'Ascoli et al. (2025) "
            "80/10/10 句级确定性哈希划分事件表。"
        )
    )
    parser.add_argument(
        "--dataset",
        default="pallier2025_full",
        help="数据集名称（默认：pallier2025_full；亦支持 pallier2025_read、broderick2018 与 lpphk）。",
    )
    parser.add_argument(
        "--source-event-table",
        default=None,
        help="可选：显式指定源 events.csv 路径（默认从 BRAINDECODING_CACHE_DIR 自动解析）。",
    )
    parser.add_argument(
        "--output-event-table",
        default=None,
        help="可选：显式指定输出 CSV 路径（默认写出同目录 events_dascoli_80_10_10.csv）。",
    )
    parser.add_argument(
        "--seed",
        type=float,
        default=DEFAULT_DASCOLI_SPLIT_SEED,
        help="DeterministicSplitter 随机种子（默认 0.0，与论文官方代码一致）。",
    )
    parser.add_argument(
        "--extra-info-dir",
        default=None,
        help="可选：Pallier2025 extra_info.tsv 所在目录（或其父目录，自动探测 sourcedata/），启用 SequenceMatcher 句编号修复。",
    )
    parser.add_argument(
        "--download-extra-info",
        action="store_true",
        help="若本地缺少 task-{listen|read}_run-XX_extra_info.tsv，自动从 OpenNeuro (ds007523/ds007524) 轻量化补拉（每章 ~150 KB）。",
    )
    parser.add_argument(
        "--update-source-events",
        action="store_true",
        help="启用 extra_info 修复时同步原子回写修正后的源 events.csv（让 Protocol A 与 Protocol B 共享精准句边界）。",
    )
    parser.add_argument(
        "--min-match-ratio",
        type=float,
        default=PALLIER_EXTRA_INFO_MIN_MATCH_RATIO,
        help="SequenceMatcher 与 extra_info.tsv 的最小词匹配率阈值（默认 0.95，对齐官方 pallier2023.py）。",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制覆盖重建已有派生事件表。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = derive_dascoli_event_table_file(
        dataset=args.dataset,
        source_event_table=args.source_event_table,
        output_event_table=args.output_event_table,
        seed=float(args.seed),
        extra_info_dir=args.extra_info_dir,
        download_extra_info_if_missing=bool(args.download_extra_info),
        update_source_event_table=bool(args.update_source_events),
        min_match_ratio=float(args.min_match_ratio),
        force=bool(args.force),
    )
    ratios = report["trainable_ratios_by_split"]
    counts = report["trainable_events_by_split"]
    comps = report["sentence_components_by_split"]
    repair = report.get("extra_info_repair")
    repair_line = ""
    if isinstance(repair, dict):
        repair_line = (
            f"  extra_info_repair: exact={repair['recordings_exact']}, "
            f"seq_aligned={repair['recordings_sequence_aligned']}, "
            f"unaligned_fallback={repair['recordings_unaligned_fallback']} "
            f"(min_ratio={repair['min_aligned_match_ratio']:.4f}, "
            f"changed_rows={repair['changed_rows']}, "
            f"source_updated={report.get('source_event_table_updated', False)})\n"
        )
    print(
        f"[d'Ascoli 80/10/10 Split] status={report['status']} | "
        f"output={report['output_event_table']}\n"
        f"{repair_line}"
        f"  sentences: train={comps['train']} / val={comps['val']} / test={comps['test']} "
        f"(total={report['sentence_components_total']})\n"
        f"  trainable_events: train={counts['train']} ({ratios['train']*100:.1f}%) / "
        f"val={counts['val']} ({ratios['val']*100:.1f}%) / "
        f"test={counts['test']} ({ratios['test']*100:.1f}%)\n"
        f"  cross_split_sentence_overlap={report['cross_split_sentence_text_overlap']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
