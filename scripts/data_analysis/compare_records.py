"""Where two records' shared methods differ on test (src/eval/analysis.py), e.g. a rerun.

    uv run python scripts/data_analysis/compare_records.py exp_records/main/<a> exp_records/main/<b>

Prints every (method, K, seed) whose largest task difference exceeds 0.05 points.
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.eval.analysis import compare, scores_of, signed

TOLERANCE = 0.05


def main() -> None:
    rows = compare(scores_of(Path(sys.argv[1])), scores_of(Path(sys.argv[2])))
    for r in rows:
        if r["max_task"] > TOLERANCE:
            print(f"{r['method']} K={r['k']} seed {r['seed']}: largest task {r['max_task']:.2f}, "
                  f"Avg {signed(r['avg'])}")
    print(f"shared: {sorted({r['method'] for r in rows})}; largest task difference "
          f"{max((r['max_task'] for r in rows), default=0):.2f}")


if __name__ == "__main__":
    main()
