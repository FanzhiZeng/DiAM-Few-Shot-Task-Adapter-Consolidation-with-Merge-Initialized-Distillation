"""MTL Expert: one shared adapter trained on every task's full split, the upper-bound
reference beside the experts (docs/method.md 6), written to models/ beside them.

    uv run python scripts/experiments/main/mtl_expert.py   # configs/setups/bert_seqbn_glue.yaml
    uv run python scripts/experiments/main/mtl_expert.py --config configs/setups/<setup>.yaml
    uv run python scripts/experiments/main/mtl_expert.py --dry-run   # explore, 200 rows/task

From each seed's θ0 with fresh heads, as the experts started. One pass over a stream in
which each task's examples appear EXPERT_EPOCHS[task] times, the passes its expert made.
The val Avg on the full val split every 5,000 steps and at the end selects
the checkpoint. Every other training setting is every method's (TrainSpec).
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
from src.modeling.store import load_theta0, mtl_expert_dir, save_mtl_expert
from src.training.objective import CE, Objective
from src.training.trainer import TrainSpec, train

SLOT = "mtl_expert"
QUESTION = ("What does one shared adapter reach when trained on every task's full split, "
            "with each task seen as often as its expert saw it?")


class _Progress(TrainerCallback):
    def __init__(self, seed: int) -> None:
        self.seed, self.start = seed, time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 1000 == 0:
            print(f"[seed {self.seed}] step {state.global_step}/{state.max_steps} "
                  f"({(time.time() - self.start) / 60:.0f} min)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=CONFIGS / "setups" / f"{DEFAULT_SETUP}.yaml")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    dry = args.dry_run
    (name, setup), device = setup_file(args.config), torch.device("cuda")
    seeds, rows = (SEEDS[:1], 200) if dry else (SEEDS, None)
    spec = TrainSpec(epochs=1, eval_every_steps=20 if dry else 5000)
    config = {"question": QUESTION, "setup": to_dict(setup), "seeds": list(seeds),
              "train": to_dict(spec), "repeats": EXPERT_EPOCHS, "rows_per_task": rows}
    record = new_record("explore" if dry else "main", record_name("mtl_expert", name), config,
                        command_line(), dry_run=dry)
    root = record / "outputs" if dry else MODELS
    print(f"record: {record}", flush=True)
    try:
        curve, exposure = [], []
        tok = AutoTokenizer.from_pretrained(setup.backbone)
        collator, model = Collator(tok, setup.tasks), EncoderClassifier(setup, device)
        model.slots.add(SLOT)
        for seed in seeds:
            data = {t: load_encoded(t, "train", tok, seed, "full", rows) for t in setup.tasks}
            val = {t: load_encoded(t, "val", tok, seed, "full", rows) for t in setup.tasks}
            exposure += [{"seed": seed, "task": t, "train": len(d), "val": len(val[t]),
                          "repeats": EXPERT_EPOCHS[t], "presentations": len(d) * EXPERT_EPOCHS[t]}
                         for t, d in data.items()]
            model.slots.set(SLOT, load_theta0(setup, seed))
            model.fresh_heads(seed)
            result = train(model, SLOT, data, val, Objective(ce=CE(1.0)), spec, seed, collator,
                           repeats=EXPERT_EPOCHS, callbacks=[_Progress(seed)])
            curve += [{"seed": seed, "step": s, "val_score": v, "chosen": int(s == result.best)}
                      for s, v in result.history]
            best = dict(result.history)[result.best]
            path = save_mtl_expert(setup, seed, model.slots.get(SLOT),
                                   {t: model.heads[t].state_dict() for t in setup.tasks}, root,
                                   step=result.best, val_score=best, record=record.name)
            print(f"[seed {seed}] chosen step {result.best}, val {best * 100:.1f} -> {path}",
                  flush=True)
    except BaseException as e:
        finish(record, f"failed: {type(e).__name__}: {e}")
        raise
    write_csv(record / "outputs" / "checkpoints.csv", curve)
    write_csv(record / "outputs" / "exposure.csv", exposure)
    (record / "README.md").write_text(readme(record, setup, curve, exposure, spec, root),
                                      encoding="utf-8")
    finish(record, "finished")


def readme(record, setup, curve, exposure, spec, root) -> str:
    seeds = sorted({r["seed"] for r in curve}, key=SEEDS.index)
    first = [r for r in exposure if r["seed"] == seeds[0]]
    total = sum(r["presentations"] for r in first)
    steps = sorted({r["step"] for r in curve})
    score = {(r["seed"], r["step"]): r["val_score"] for r in curve}
    chosen = {r["seed"]: r["step"] for r in curve if r["chosen"]}
    lines = [f"# {record.name}", "", "## Question", "", QUESTION, "", "## Setup", "",
             f"- `{setup.backbone}` × `{setup.peft.KIND}` ({to_dict(setup.peft)}); one shared "
             "adapter from each seed's θ0 and fresh heads (normal, std 0.02), as the experts "
             "started.",
             f"- Data: each task's full train split, its examples repeated as often as its "
             f"expert's epochs, one shuffled pass: {total:,} presentations (seed {seeds[0]}; "
             "`outputs/exposure.csv`). Selected on the full val split.",
             f"- Training: {to_dict(spec)}; CE; the val Avg every {spec.eval_every_steps} "
             "steps and at the end selects the checkpoint. Every other method scores every 3 "
             "epochs; one pass has one epoch, and this val is 188k rows, not 10 per task.",
             f"- Weights: `{mtl_expert_dir(setup, seeds[0], root).parent}`. "
             "Test scores are in the records that read it. Command and commit in `meta.json`.",
             "", "## Results", "", "### val Avg by step (* = chosen)", "",
             "| step | " + " | ".join(f"seed {s}" for s in seeds) + " |",
             "|---" * (len(seeds) + 1) + "|"]
    for st in steps:
        lines.append(f"| {st} | " + " | ".join(
            f"{score[(s, st)] * 100:.2f}" + ("*" if chosen[s] == st else "")
            if (s, st) in score else "" for s in seeds) + " |")
    return "\n".join(lines + ["", "## Conclusion", "", "_Written after reading the results._",
                              ""])


if __name__ == "__main__":
    main()
