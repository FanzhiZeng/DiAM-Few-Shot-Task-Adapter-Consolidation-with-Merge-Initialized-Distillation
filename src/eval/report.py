"""A record's summary: means over seeds and paired per-seed differences.

Everything here reads ``outputs/results.csv`` (long rows ``method, seed, k, task, split,
metric, value, n``), ``outputs/selection.csv`` and ``outputs/checkpoints.csv``, so every
number the README shows comes
from a file in the record. A difference whose sign flips across seeds is "unproven"; a
mean difference whose sign one task decides is marked "carried by" that task; one seed
gives no sign at all.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.constants import TASK_DISPLAY

TEST = "test"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main_scores(rows: list[dict[str, str]], split: str = TEST) -> dict:
    """``{(method, k): {seed: {task: main metric}}}`` on ``split``."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["split"] == split and r["metric"] == "main":
            out[(r["method"], int(r["k"]))][int(r["seed"])][r["task"]] = float(r["value"])
    return out


def verdict(diffs: list[float]) -> str:
    if len(diffs) < 2:
        return "one seed"
    if all(d > 0 for d in diffs):
        return "+"
    if all(d < 0 for d in diffs):
        return "-"
    return "unproven"


def carried_by(task_diffs: dict[str, float]) -> str | None:
    """The task without which the mean difference changes sign (the largest such)."""
    n, total = len(task_diffs), sum(task_diffs.values())
    if n < 2 or total == 0:
        return None
    flips = [t for t, d in task_diffs.items() if (total - d) * total <= 0]
    return max(flips, key=lambda t: abs(task_diffs[t])) if flips else None


def summarize(rows: list[dict[str, str]], methods: list[str], tasks: tuple[str, ...],
              reference: str, split: str = TEST) -> tuple[list[dict], list[dict]]:
    """Rows of summary.csv (mean and std over seeds) and paired.csv (vs ``reference``)."""
    scores = main_scores(rows, split)
    summary, paired = [], []
    for (method, k) in sorted(scores, key=lambda mk: (mk[1], methods.index(mk[0]))):
        per_seed = scores[(method, k)]
        seeds = sorted(per_seed)
        avg = {s: float(np.mean([per_seed[s][t] for t in tasks])) for s in seeds}
        for task in (*tasks, "avg"):
            values = [avg[s] if task == "avg" else per_seed[s][task] for s in seeds]
            summary.append({"method": method, "k": k, "task": task, "n_seeds": len(seeds),
                            "mean": float(np.mean(values)),
                            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0})
        ref = scores.get((reference, k))
        if method == reference or ref is None:
            continue
        common = [s for s in seeds if s in ref]
        diffs = [avg[s] - float(np.mean([ref[s][t] for t in tasks])) for s in common]
        task_diffs = {t: float(np.mean([per_seed[s][t] - ref[s][t] for s in common]))
                      for t in tasks}
        paired.append({"method": method, "reference": reference, "k": k,
                       **{f"seed{s}": d for s, d in zip(common, diffs, strict=True)},
                       "mean": float(np.mean(diffs)), "verdict": verdict(diffs),
                       "carried_by": carried_by(task_diffs) or ""})
    return summary, paired


def gaps(rows: list[dict[str, str]], reference: str, against: tuple[str, ...],
         tasks: tuple[str, ...], split: str = TEST) -> list[dict]:
    """Rows of gaps.csv: ``reference`` minus each method of ``against``, task by task and
    seed by seed, with the Avg as one more task."""
    scores = main_scores(rows, split)
    out = []
    for (method, k) in sorted(scores, key=lambda mk: (mk[1], mk[0])):
        ref = scores.get((reference, k))
        if method not in against or ref is None:
            continue
        for seed in sorted(s for s in scores[(method, k)] if s in ref):
            diff = {t: ref[seed][t] - scores[(method, k)][seed][t] for t in tasks}
            diff["avg"] = float(np.mean(list(diff.values())))
            out += [{"method": reference, "against": method, "k": k, "seed": seed, "task": t,
                     "diff": d} for t, d in diff.items()]
    return out


def gaps_markdown(rows: list[dict], display: dict[str, str], tasks: tuple[str, ...],
                  split: str = TEST) -> str:
    """One table per (method against, K): a row per seed, their mean and sign."""
    out = []
    for k, against in sorted({(r["k"], r["against"]) for r in rows}):
        diff = {(r["seed"], r["task"]): r["diff"] for r in rows
                if r["k"] == k and r["against"] == against}
        seeds, cols = sorted({s for s, _ in diff}), (*tasks, "avg")
        reference = next(r["method"] for r in rows)
        out += [f"### {split}, {display[reference]} − {display[against]}, task by task "
                f"(K = {k})", "",
                "| | " + " | ".join(TASK_DISPLAY.get(t, t) for t in tasks) + " | Avg |",
                "|---" * (len(cols) + 1) + "|"]
        out += [f"| seed {s} | " + " | ".join(f"{diff[(s, t)] * 100:+.1f}" for t in cols) + " |"
                for s in seeds]
        out += ["| mean | " + " | ".join(
                    f"{np.mean([diff[(s, t)] for s in seeds]) * 100:+.1f}" for t in cols) + " |",
                "| sign across seeds | " + " | ".join(
                    verdict([diff[(s, t)] for s in seeds]) for t in cols) + " |", ""]
    return "\n".join(out)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}"


def results_markdown(rows: list[dict[str, str]], selection: list[dict[str, str]],
                     checkpoints: list[dict[str, str]], methods: list[str],
                     display: dict[str, str], tasks: tuple[str, ...], reference: str,
                     split: str = TEST) -> tuple[str, list[dict], list[dict]]:
    """The README's Results tables, with the summary.csv and paired.csv rows they show."""
    summary, paired = summarize(rows, methods, tasks, reference, split)
    out = []
    for k in sorted({r["k"] for r in summary}):
        cell = {(r["method"], r["task"]): _pct(r["mean"]) + (f" ± {_pct(r['std'])}"
                                                             if r["n_seeds"] > 1 else "")
                for r in summary if r["k"] == k}
        out += [f"### {split}, main metric, mean ± std over seeds (K = {k})", "",
                "| Method | " + " | ".join(TASK_DISPLAY.get(t, t) for t in tasks) + " | Avg |",
                "|---" * (len(tasks) + 2) + "|"]
        out += [f"| {display[m]} | " + " | ".join(cell[(m, t)] for t in (*tasks, "avg")) + " |"
                for m in methods if (m, "avg") in cell]
        mism = main_scores(rows, "test_mismatched")
        if any(key[1] == k for key in mism):
            out += ["", "MNLI mismatched (not in Avg): " + ", ".join(
                f"{display[m]} {_pct(np.mean([v['mnli'] for v in mism[(m, k)].values()]))}"
                for m in methods if (m, k) in mism)]
        lines = [r for r in paired if r["k"] == k]
        if lines:
            seeds = [c for c in lines[0] if c.startswith("seed")]
            out += ["", f"### Paired difference of Avg vs {display[reference]} (K = {k})", "",
                    "| Method | " + " | ".join(seeds) + " | mean | sign across seeds |",
                    "|---" * (len(seeds) + 3) + "|"]
            for r in lines:
                note = r["verdict"] + (f", carried by {TASK_DISPLAY[r['carried_by']]}"
                                       if r["carried_by"] else "")
                out.append(f"| {display[r['method']]} | "
                           + " | ".join(f"{r[s] * 100:+.1f}" for s in seeds)
                           + f" | {r['mean'] * 100:+.1f} | {note} |")
        chosen = [r for r in selection if r["k"] == str(k) and r["chosen"] == "1"]
        if chosen:
            seeds = sorted({int(r["seed"]) for r in chosen})
            lam = {(r["method"], int(r["seed"])): r["candidate"] + ("*" if r["at_edge"] == "1"
                                                                    else "")
                   for r in chosen}
            out += ["", f"### λ selected on each seed's val (K = {k}; * = at a grid edge)", "",
                    "| Method | " + " | ".join(f"seed {s}" for s in seeds) + " |",
                    "|---" * (len(seeds) + 1) + "|"]
            out += [f"| {display[m]} | " + " | ".join(lam.get((m, s), "—") for s in seeds)
                    + " |" for m in methods if any((m, s) in lam for s in seeds)]
        chosen = [r for r in checkpoints if r["k"] == str(k) and r["chosen"] == "1"]
        if chosen:
            seeds = sorted({int(r["seed"]) for r in chosen})
            epoch = {(r["method"], int(r["seed"])): f"{r['epoch']} ({_pct(float(r['val_score']))})"
                     for r in chosen if not r.get("task")}
            for m in {r["method"] for r in chosen if r.get("task")}:   # one run per task
                for s in seeds:
                    per = {r["task"]: r["epoch"] for r in chosen
                           if r["method"] == m and int(r["seed"]) == s}
                    epoch[(m, s)] = "/".join(per[t] for t in tasks if t in per) + " (per task)"
            out += ["", f"### Epoch selected on each seed's val, with its val Avg (K = {k})", "",
                    "| Method | " + " | ".join(f"seed {s}" for s in seeds) + " |",
                    "|---" * (len(seeds) + 1) + "|"]
            out += [f"| {display[m]} | " + " | ".join(epoch.get((m, s), "—") for s in seeds)
                    + " |" for m in methods if any((m, s) in epoch for s in seeds)]
        out.append("")
    return "\n".join(out), summary, paired
