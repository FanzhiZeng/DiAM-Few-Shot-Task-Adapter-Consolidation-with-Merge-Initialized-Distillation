"""What the data is (the data table, docs/experiments.md): the splits' sizes, their label
counts, and how many of a split's inputs also occur in a test set, read from dataset/ as the
experiments read it."""

from __future__ import annotations

from collections import Counter

from datasets import Dataset

from src.constants import MAIN_METRIC, NUM_LABELS, TASK_DISPLAY, TASK_FIELDS, TASKS

METRIC = {"matthews_correlation": "Matthews correlation", "accuracy": "accuracy",
          "combined_score": "(accuracy + F1) / 2"}


def label_counts(data: Dataset, task: str) -> list[int]:
    """Examples of each class, 0 .. C - 1."""
    counts = Counter(data["label"])
    if set(counts) - set(range(NUM_LABELS[task])):
        raise ValueError(f"{task}: labels {sorted(counts)} outside 0..{NUM_LABELS[task] - 1}.")
    return [counts.get(c, 0) for c in range(NUM_LABELS[task])]


def inputs(data: Dataset, task: str) -> list[tuple[str, str | None]]:
    """Each example's input text, (text_a, text_b), text_b None for one-sentence tasks."""
    a, b = TASK_FIELDS[task]
    return list(zip(data[a], data[b] if b else [None] * len(data), strict=True))


def overlap(data: Dataset, other: Dataset, task: str) -> int:
    """Examples of ``data`` whose input text, exactly, is also an input of ``other``."""
    seen = set(inputs(other, task))
    return sum(x in seen for x in inputs(data, task))


def _labels(row: dict, task: str) -> str:
    return " / ".join(str(row[f"c{c}"]) for c in range(NUM_LABELS[task]))


def tables(tests: list[dict], splits: list[dict], seeds: tuple[int, ...],
           ks: tuple[int, ...]) -> str:
    """The README's Results from the rows of test.csv and splits.csv."""
    def split(t, seed, k, s):
        return next(r for r in splits
                    if (r["task"], r["seed"], r["k"], r["split"]) == (t, seed, k, s))

    first = seeds[0]
    lines = [f"### Table 1 (test sets; split sizes of seed {first})", "",
             "| Task | Classes | Main metric | Test n | Test label counts | K = 50 train / val "
             "| Experts' train / val |", "|---" * 7 + "|"]
    for t in TASKS:
        test = next(r for r in tests if r["task"] == t and r["split"] == "test")
        lines.append(f"| {TASK_DISPLAY[t]} | {NUM_LABELS[t]} | {METRIC[MAIN_METRIC[t]]} | "
                     f"{test['n']:,} | {_labels(test, t)} | {split(t, first, 50, 'train')['n']} / "
                     f"{split(t, first, 50, 'val')['n']} | "
                     f"{split(t, first, 'full', 'train')['n']:,} / "
                     f"{split(t, first, 'full', 'val')['n']:,} |")
    lines += ["", "MNLI mismatched: " + ", ".join(
        f"n {r['n']:,}, label counts {_labels(r, 'mnli')}" for r in tests
        if r["split"] == "test_mismatched"), "",
        "### Label counts of the K = 50 splits (train · val; classes 0 / 1 / 2)", "",
        "| Task | " + " | ".join(f"seed {s}" for s in seeds) + " |", "|---" * (len(seeds) + 1) + "|"]
    for t in TASKS:
        lines.append(f"| {TASK_DISPLAY[t]} | " + " | ".join(
            f"{_labels(split(t, s, 50, 'train'), t)} · {_labels(split(t, s, 50, 'val'), t)}"
            for s in seeds) + " |")
    missing = [r for r in splits if r["k"] != "full" and r["split"] == "val"
               and 0 in [r[f"c{c}"] for c in range(NUM_LABELS[r["task"]])]]
    lines += ["", f"### Few-shot val splits that miss a class ({len(missing)} of "
              f"{len(TASKS) * len(seeds) * len(ks)})", "",
              "| Task | Seed | K | val label counts |", "|---|---|---|---|"]
    lines += [f"| {TASK_DISPLAY[r['task']]} | {r['seed']} | {r['k']} | {_labels(r, r['task'])} |"
              for r in missing]
    lines += ["", "### Overlap: examples whose input also occurs in the test set or the "
              "experts' split (sum over seeds and K = 10 … 400; the experts' rows per seed)", "",
              "| Task | few-shot n | in test | in experts' train | in experts' val | "
              "experts' train in test (per seed) |", "|---" * 6 + "|"]
    for t in TASKS:
        few = [r for r in splits if r["task"] == t and r["k"] != "full"]
        full = [r for r in splits if r["task"] == t and r["k"] == "full" and r["split"] == "train"]
        lines.append(f"| {TASK_DISPLAY[t]} | {sum(r['n'] for r in few):,} | "
                     f"{sum(r['in_test'] for r in few)} | {sum(r['in_full_train'] for r in few):,} | "
                     f"{sum(r['in_full_val'] for r in few)} | "
                     + " / ".join(str(r["in_test"]) for r in full) + " |")
    return "\n".join(lines + [""])
