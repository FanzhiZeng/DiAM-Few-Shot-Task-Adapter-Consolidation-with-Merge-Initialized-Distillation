"""Paired per-seed differences of test Avg between methods (src/eval/analysis.py).

    uv run python scripts/data_analysis/pairs.py exp_records/main/<record> 50 a:b [a:b ...]

``a:b`` prints a − b; ``a:b@exp_records/main/<other>`` takes b from another record (another
setup's, say), seed by seed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.eval.analysis import diff_cell, paired, per_seed, scores_of, signed


def main() -> None:
    record, k, pairs = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    scores = scores_of(record)
    for pair in pairs:
        a, b = pair.split(":")
        b, other = b.split("@") if "@" in b else (b, None)
        p = paired(scores, a, b, k, scores_of(Path(other)) if other else None)
        print(f"{a} − {b}: {diff_cell(p, cola=False)}, mean {signed(p.mean)}"
              f" | w/o CoLA {per_seed(p.without_cola)} ({p.verdict_without_cola})"
              f" | carried by {p.carried or '-'} | tasks "
              + " ".join(f"{t} {signed(v, 1)}" for t, v in p.tasks.items()))


if __name__ == "__main__":
    main()
