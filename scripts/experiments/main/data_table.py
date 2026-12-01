"""The data table (docs/experiments.md): the tasks, their metrics and test sets, and the
few-shot splits' sizes and label counts, read from dataset/; also how many of a split's
inputs occur in the test set or in the experts' splits. CPU only.

    uv run python scripts/experiments/main/data_table.py
"""

from __future__ import annotations

from src.constants import NUM_LABELS, SEEDS, TASKS
from src.data.describe import label_counts, overlap, tables
from src.data.glue import load_split, split_dir
from src.eval.report import write_csv
from src.experiment import command_line, finish, new_record

KS = (10, 20, 50, 100, 200, 400)   # every K an experiment of the paper uses
QUESTION = ("What are the tasks, their metrics and test sets, and what "
            "do the few-shot splits hold?")


def main() -> None:
    config = {"question": QUESTION, "tasks": list(TASKS), "seeds": list(SEEDS), "k": list(KS)}
    record = new_record("main", "data_table", config, command_line())
    print(f"record: {record}", flush=True)
    tests, splits = [], []
    try:
        for t in TASKS:
            test = load_split(t, "test")
            for name in ("test", "test_mismatched"):
                if split_dir(t, name).exists():
                    d = load_split(t, name)
                    tests.append({"task": t, "split": name, "n": len(d),
                                  **_counts(label_counts(d, t))})
            for seed in SEEDS:
                full = {s: load_split(t, s, seed, "full") for s in ("train", "val")}
                for k in (*KS, "full"):
                    for s in ("train", "val"):
                        d = full[s] if k == "full" else load_split(t, s, seed, k)
                        splits.append({"task": t, "seed": seed, "k": k, "split": s, "n": len(d),
                                       **_counts(label_counts(d, t)),
                                       "in_test": overlap(d, test, t),
                                       "in_full_train": overlap(d, full["train"], t),
                                       "in_full_val": overlap(d, full["val"], t)})
            print(f"{t} done", flush=True)
    except BaseException as e:
        finish(record, f"failed: {type(e).__name__}: {e}")
        raise
    write_csv(record / "outputs" / "test.csv", tests)
    write_csv(record / "outputs" / "splits.csv", splits)
    lines = [f"# {record.name}", "", "## Question", "", QUESTION, "", "## Setup", "",
             "- Every split as `src/data/glue.py` loads it: `dataset/share/` for the test sets "
             "(GLUE validation; MNLI validation_matched, and validation_mismatched apart), "
             "`dataset/processed/` for each (task, seed, K) and for the experts' full split.",
             "- **Overlap**: examples of a split whose input text (both sentences for pair "
             "tasks) is exactly an input of the other split. Command and commit in `meta.json`.",
             "", "## Results", "", tables(tests, splits, SEEDS, KS), "## Conclusion", "",
             "_Written after reading the results._", ""]
    (record / "README.md").write_text("\n".join(lines), encoding="utf-8")
    finish(record, "finished")


def _counts(counts: list[int]) -> dict[str, int | str]:
    return {f"c{c}": counts[c] if c < len(counts) else "" for c in range(max(NUM_LABELS.values()))}


if __name__ == "__main__":
    main()
