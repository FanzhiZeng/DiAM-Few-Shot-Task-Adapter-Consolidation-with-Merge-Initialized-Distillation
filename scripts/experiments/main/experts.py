"""θ0 and the 7 experts of one setup, each seed, written to models/ (src/training/experts.py).

    uv run python scripts/experiments/main/experts.py --config configs/setups/roberta_seqbn_glue.yaml
    uv run python scripts/experiments/main/experts.py --config ... --dry-run   # explore, 200 rows/task

An expert already stored is not trained again, so a run that stopped resumes; a stored θ0 is
used only if a seeded slot gives it bit for bit. The released BERT experts were trained with
this recipe by an earlier version of this code; download them to reproduce the paper (README).
"""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoTokenizer, TrainerCallback

from src.common.paths import CONFIGS, MODELS
from src.common.structs import to_dict
from src.config import DEFAULT_SETUP, record_name, setup_file
from src.constants import EXPERT_EPOCHS, SEEDS
from src.data.glue import Collator, load_encoded
from src.eval.report import write_csv
from src.experiment import command_line, finish, new_record
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import expert_dir, save_expert
from src.training.experts import EXPERT, expert_spec, stored, theta0, train_expert

QUESTION = "The experts of this setup: what does each reach on its task's full val split?"


class _Progress(TrainerCallback):
    def __init__(self, label: str) -> None:
        self.label, self.start = label, time.time()

    def on_epoch_end(self, args, state, control, **kwargs):
        print(f"[{self.label}] epoch {round(state.epoch)} ({(time.time() - self.start) / 60:.0f} "
              "min)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=CONFIGS / "setups" / f"{DEFAULT_SETUP}.yaml")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    name, setup = setup_file(args.config)
    seeds, rows = (SEEDS[:1], 200) if args.dry_run else (SEEDS, None)
    config = {"question": QUESTION, "setup": to_dict(setup), "seeds": list(seeds),
              "train": {t: to_dict(expert_spec(t)) for t in setup.tasks}, "rows_per_task": rows}
    record = new_record("explore" if args.dry_run else "main", record_name("experts", name),
                        config, command_line(), dry_run=args.dry_run)
    root = record / "outputs" if args.dry_run else MODELS
    print(f"record: {record}", flush=True)
    curve, summary = [], []
    try:
        tok = AutoTokenizer.from_pretrained(setup.backbone)
        collator, model = Collator(tok, setup.tasks), EncoderClassifier(setup, torch.device("cuda"))
        inits = {seed: theta0(model, setup, seed, root) for seed in seeds}   # θ0 first
        for seed, (init, made) in inits.items():
            print(f"[seed {seed}] θ0 {'made' if made else 'stored, checked'}", flush=True)
            for task in setup.tasks:
                row = {"seed": seed, "task": task, "theta0": "made" if made else "checked"}
                if (saved := stored(setup, task, seed, root)) is not None:
                    summary.append(row | {"status": f"stored ({saved.get('record')})",
                                          "epoch": saved.get("epoch"), "val": saved.get("val")})
                    continue
                data, val = (load_encoded(task, s, tok, seed, "full", rows) for s in ("train", "val"))
                start = time.time()
                result = train_expert(model, task, seed, init, data, val, collator,
                                      callbacks=[_Progress(f"seed {seed} {task}")])
                best = dict(result.history)[result.best]
                save_expert(setup, task, seed, model.slots.get(EXPERT),
                            model.heads[task].state_dict(), root, epoch=result.best, val=best,
                            record=record.name)
                curve += [{"seed": seed, "task": task, "epoch": e, "val": v,
                           "chosen": int(e == result.best)} for e, v in result.history]
                summary.append(row | {"status": "trained", "epoch": result.best, "val": best,
                                      "train": len(data), "val_rows": len(val),
                                      "minutes": round((time.time() - start) / 60, 1)})
                print(f"[seed {seed} {task}] epoch {result.best}, val {best * 100:.2f}", flush=True)
    except BaseException as e:
        write_csv(record / "outputs" / "experts.csv", summary)
        finish(record, f"failed: {type(e).__name__}: {e}")
        raise
    write_csv(record / "outputs" / "checkpoints.csv", curve)
    write_csv(record / "outputs" / "experts.csv", summary)
    (record / "README.md").write_text(readme(record, setup, seeds, summary, root), encoding="utf-8")
    finish(record, "finished")


def readme(record, setup, seeds, summary, root) -> str:
    cell = {(r["seed"], r["task"]): r for r in summary}
    lines = [f"# {record.name}", "", "## Question", "", QUESTION, "", "## Setup", "",
             f"- `{setup.backbone}` × `{setup.peft.KIND}` ({to_dict(setup.peft)}); each seed's θ0 "
             "is the slot the library initialises after `torch.manual_seed(seed)`.",
             "- Each expert: from θ0 with a fresh head (normal, std 0.02), CE on its task's full "
             "train split for its epochs, the full val split's main metric every epoch "
             f"selects the epoch (`src/training/experts.py`). Epochs: {EXPERT_EPOCHS}.",
             f"- Weights: `{expert_dir(setup, setup.tasks[0], seeds[0], root).parents[1]}`. Sizes, "
             "times and stored experts in `outputs/experts.csv`; command and commit in `meta.json`.",
             "", "## Results", "", "### Selected epoch and val main metric", "",
             "| Task | " + " | ".join(f"seed {s}" for s in seeds) + " |",
             "|---" * (len(seeds) + 1) + "|"]
    lines += [f"| {t} | " + " | ".join(f"{cell[(s, t)]['epoch']} ({cell[(s, t)]['val'] * 100:.2f})"
                                       for s in seeds) + " |" for t in setup.tasks]
    return "\n".join(lines + ["", "## Conclusion", "", "_Written after reading the results._", ""])


if __name__ == "__main__":
    main()
