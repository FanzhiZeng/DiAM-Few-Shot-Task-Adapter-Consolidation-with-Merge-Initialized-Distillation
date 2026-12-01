"""Paired comparisons across a record's methods, or between records, and the cells they
print as: paired per-seed differences, "unproven" when the sign flips across seeds, and
the task that carries a macro average. Reads only records' files.

Scores are percentages here (main metric x 100). Seeds are written in ascending order, as
the records' tables write them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.constants import TASKS
from src.eval.report import carried_by, main_scores, read_csv, verdict

MINUS = "−"

Scores = dict   # {(method, k): {seed: {task: main metric}}}, as report.main_scores


def scores_of(record: Path, split: str = "test") -> Scores:
    return main_scores(read_csv(Path(record) / "outputs" / "results.csv"), split)


@dataclass(frozen=True)
class Paired:
    """``a - b`` for each seed both have, in points."""

    diffs: dict[int, float]          # Avg
    without_cola: dict[int, float]   # Avg over the other six tasks
    by_task: dict[str, dict[int, float]]

    @property
    def tasks(self) -> dict[str, float]:
        """Each task's mean over seeds."""
        return {t: float(np.mean(list(d.values()))) for t, d in self.by_task.items()}

    @property
    def mean(self) -> float:
        return float(np.mean(list(self.diffs.values())))

    @property
    def verdict(self) -> str:
        return verdict(list(self.diffs.values()))

    @property
    def verdict_without_cola(self) -> str:
        return verdict(list(self.without_cola.values()))

    @property
    def carried(self) -> str | None:
        return carried_by(self.tasks)


def paired(scores: Scores, a: str, b: str, k: int, scores_b: Scores | None = None,
           k_b: int | None = None) -> Paired:
    """``a`` minus ``b`` at budget ``k``; ``b`` from another record with ``scores_b``."""
    sa, sb = scores[(a, k)], (scores_b or scores)[(b, k if k_b is None else k_b)]
    seeds = sorted(set(sa) & set(sb))
    tasks = [t for t in TASKS if t in sa[seeds[0]]]
    def avg(s: dict, drop=()):
        return 100 * float(np.mean([s[t] for t in tasks if t not in drop]))
    return Paired({s: avg(sa[s]) - avg(sb[s]) for s in seeds},
                  {s: avg(sa[s], ("cola",)) - avg(sb[s], ("cola",)) for s in seeds},
                  {t: {s: 100 * (sa[s][t] - sb[s][t]) for s in seeds} for t in tasks})


def signed(x: float, digits: int = 2) -> str:
    return f"{x:+.{digits}f}".replace("-", MINUS)


def sign(verdict_: str) -> str:
    """``report.verdict`` as printed: ``+``, ``−`` or ``unproven``."""
    return MINUS if verdict_ == "-" else verdict_


def per_seed(values: dict[int, float], digits: int = 2) -> str:
    """``+0.35 / +0.86 / −0.10``, seeds ascending."""
    return " / ".join(signed(values[s], digits) for s in sorted(values))


def diff_cell(p: Paired, digits: int = 2, cola: bool = True) -> str:
    """The per-seed differences and their sign; without CoLA too when that sign differs, and
    the task that carries the mean when one does."""
    text = f"{per_seed(p.diffs, digits)} ({sign(p.verdict)})"
    if cola and p.verdict_without_cola != p.verdict:
        text += f"; w/o CoLA {per_seed(p.without_cola, digits)} ({sign(p.verdict_without_cola)})"
    if p.carried and p.verdict != "unproven":
        text += f"; carried by {p.carried}"
    return text


def compare(a: Scores, b: Scores) -> list[dict]:
    """Per method, budget and seed both records ran: the largest task difference and the
    Avg difference, in points."""
    out = []
    for key in sorted(set(a) & set(b)):
        for s in sorted(set(a[key]) & set(b[key])):
            d = {t: 100 * (a[key][s][t] - b[key][s][t]) for t in a[key][s]}
            out.append({"method": key[0], "k": key[1], "seed": s,
                        "max_task": max(abs(v) for v in d.values()),
                        "avg": float(np.mean(list(d.values())))})
    return out
