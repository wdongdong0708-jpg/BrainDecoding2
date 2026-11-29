"""薄层 CLI 入口：LittlePrinceListen 双协议 V=250/V=50 极简核心对比评估。"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from braindecoding.evaluation.dascoli_comparison_evaluation import (  # noqa: E402
    build_parser,
    format_dascoli_comparison_table,
    main,
    run_dascoli_comparison_evaluation,
)

__all__ = [
    "build_parser",
    "format_dascoli_comparison_table",
    "main",
    "run_dascoli_comparison_evaluation",
]


if __name__ == "__main__":
    raise SystemExit(main())
