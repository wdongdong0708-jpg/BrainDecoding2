"""薄层 CLI 入口：派生 d'Ascoli et al. (2025) 80/10/10 句级哈希划分事件表。"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from braindecoding.data.dascoli_sequence_split import (  # noqa: E402
    build_parser,
    derive_dascoli_event_table_file,
    main,
)

__all__ = ["build_parser", "derive_dascoli_event_table_file", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
