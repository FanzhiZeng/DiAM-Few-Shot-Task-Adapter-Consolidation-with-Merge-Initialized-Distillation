"""The teacher analysis (docs/experiments.md): what the teachers give KD, on each seed's
K = 50 train examples and the test sets.

    uv run python scripts/experiments/main/teacher_analysis.py
    uv run python scripts/experiments/main/teacher_analysis.py --dry-run   # explore, test_mini, one seed

The weightings are table 6's methods' KD terms, read from their method files, so 7a and 7b
describe the targets those methods trained on. 7b reads DiAM's (MDRE + SFT + KD).
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer

from src.common.structs import to_dict
from src.config import load_index, load_method, load_setup, method_hash
from src.constants import SEEDS
from src.data.glue import Collator, encode, load_split
from src.eval.report import write_csv
from src.experiment import command_line, finish, new_record
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import load_expert
from src.training.teacher_analysis import analyse, tables

K = 50
WEIGHTINGS = ("mdre_sft_kd", "mdre_sft_kd_uniform", "mdre_sft_kd_max_conf", "mdre_sft_kd_own")
QUESTION = ("Do the cross-task teachers' confidences mean "
            "anything, how good is each weighting's fused target, and which teachers does the "
            "confidence weighting actually lean on?")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    dry = p.parse_args().dry_run
    setup, index = load_setup("bert_seqbn_glue"), load_index()
    methods = [load_method(m, index) for m in WEIGHTINGS]
    kds = {m.name: m.recipe.objective.kd for m in methods}
    seeds, split = (SEEDS[:1], "test_mini") if dry else (SEEDS, "test")
    config = {"question": QUESTION, "setup": to_dict(setup), "seeds": list(seeds), "k": K,
              "test": split, "weightings": {m.name: {"sha256": method_hash(m),
                                                     "kd": to_dict(kds[m.name])} for m in methods}}
    record = new_record("explore" if dry else "main", "teacher_analysis", config,
                        command_line(), dry_run=dry)
    print(f"record: {record}", flush=True)
    rows: dict[str, list[dict]] = {"quality": [], "weights": [], "top_own": [], "cross": []}
    try:
        tok = AutoTokenizer.from_pretrained(setup.backbone)
        collator = Collator(tok, setup.tasks)
        model = EncoderClassifier(setup, torch.device("cuda"))
        test = {t: encode(t, load_split(t, split), tok) for t in setup.tasks}
        for seed in seeds:
            experts = {t: load_expert(setup, t, seed) for t in setup.tasks}
            train = {t: encode(t, load_split(t, "train", seed, K), tok) for t in setup.tasks}
            for name, new in analyse(model, experts, train, test, kds, WEIGHTINGS[0], collator,
                                     seed).items():
                rows[name] += new
            print(f"[seed {seed}] done", flush=True)
    except BaseException as e:
        finish(record, f"failed: {type(e).__name__}: {e}")
        raise
    for name, r in rows.items():
        write_csv(record / "outputs" / f"{name}.csv", r)
    results = tables(rows, setup.tasks, {m.name: m.display for m in methods}, split)
    lines = [f"# {record.name}", "", "## Question", "", QUESTION, "", "## Setup", "",
             "- **Models**: `bert-base-uncased` × `seq_bn` (rf 16); each seed's 7 experts. "
             f"**Seeds** {', '.join(map(str, seeds))}; **K** {K} (each seed's 7 × 40 train "
             "examples, the ones KD trains on).",
             "- **Teachers** as KD reads them: expert j's adapter with task t's expert head on "
             "task t's examples, in eval mode, fp32 (`teachers.py`).",
             "- **7a**: each weighting's P̄ with its method's τ₂, tempered as trained on. The "
             "weights read the gold label, so the agreement is not a held-out accuracy.",
             f"- **7b**: the weights of `{WEIGHTINGS[0]}`'s KD (DiAM's Confidence).",
             f"- **7c**: every adapter with every task's expert head, on `{split}`; the "
             "diagonal is the experts.",
             "- **Weightings**, their KD terms and method hashes in `config.yaml`; command and "
             "commit in `meta.json`."]
    if dry:
        lines.append(f"- **Dry run**: `{split}` and one seed only. These numbers are not "
                     "results and are never cited.")
    lines += ["", "## Results", "", results, "## Conclusion", "",
              "_Written after reading the results._", ""]
    (record / "README.md").write_text("\n".join(lines), encoding="utf-8")
    finish(record, "finished")


if __name__ == "__main__":
    main()
