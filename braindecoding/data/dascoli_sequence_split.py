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
from braindecoding.data.derived_cache import canonical_cache_paths, sha256_file
from braindecoding.data.event_table import validate_event_table
from braindecoding.data.word_window_dataset import parse_bool_value


DEFAULT_DASCOLI_RATIOS: dict[str, float] = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1,
}
DEFAULT_DASCOLI_SPLIT_SEED: float = 0.0
DEFAULT_DERIVED_FILENAME = "events_dascoli_80_10_10.csv"
_PART_SUFFIX_RE = re.compile(r"-part-\d+$")
_SUBJECT_SEGMENT_RE = re.compile(r"(?:^|\|)sub-[^|]+(?=\||$)")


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


def derive_dascoli_event_table_file(
    *,
    dataset: str = "pallier2025_full",
    source_event_table: str | Path | None = None,
    output_event_table: str | Path | None = None,
    ratios: Mapping[str, float] | None = None,
    seed: float = DEFAULT_DASCOLI_SPLIT_SEED,
    force: bool = False,
) -> dict[str, Any]:
    """读取源 ``events.csv`` 并在同目录下原子写出 ``events_dascoli_80_10_10.csv`` 及审计摘要。"""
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

    if not force and out_path.is_file() and summary_path.is_file():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                existing.get("source_event_table_sha256") == src_sha
                and existing.get("split_policy") == "dascoli_sequence_hash_80_10_10"
                and float(existing.get("seed", -1.0)) == float(seed)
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
    derived_table, summary = derive_dascoli_sequence_split_table(
        raw_table,
        ratios=ratios,
        seed=seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_path.with_suffix(".csv.tmp")
    derived_table.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(out_path)

    payload = {
        "dataset": str(dataset),
        "source_event_table": str(src_path),
        "source_event_table_sha256": src_sha,
        "output_event_table": str(out_path),
        "output_event_table_sha256": sha256_file(out_path),
        **summary,
    }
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
        help="数据集名称（默认：pallier2025_full）。",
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
        force=bool(args.force),
    )
    ratios = report["trainable_ratios_by_split"]
    counts = report["trainable_events_by_split"]
    comps = report["sentence_components_by_split"]
    print(
        f"[d'Ascoli 80/10/10 Split] status={report['status']} | "
        f"output={report['output_event_table']}\n"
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
