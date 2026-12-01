"""What the teachers give KD (the teacher analysis, docs/experiments.md).

KD's teachers for task t are the experts' adapters read with expert t's head
(``teachers.py``); their logits on the K train examples are what every weighting mixes.

- 7a ``target_quality``: a weighting's P̄, the target the student is trained on (tempered
  by tau2), against the gold label: how often its argmax is the label, and -log P̄(y).
- 7b ``weight_profile``: a weighting's w averaged over one task's examples (it sums to 1),
  and the share of the examples whose largest weight is on the task's own expert (ties to
  the earlier teacher, as argmax).
- 7c ``cross_scores``: adapter i read with task t's expert head and scored on task t's test
  split, for every (i, t): how good each cross-task teacher is by itself.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from src.constants import TASK_DISPLAY
from src.data.glue import Collator, Encoded
from src.eval.classification import score
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import Expert
from src.training.objective import KD
from src.training.teachers import teacher_logits

SLOT = "cross"


def target_quality(kd: KD, teachers: Tensor, labels: Tensor, own: int) -> dict[str, float]:
    """``{"agreement", "ce"}`` of one task's P̄: teacher logits (n, T, C), labels (n,)."""
    p = kd.targets(teachers, labels, own)
    gold = p.gather(-1, labels[:, None]).squeeze(-1)
    return {"agreement": (p.argmax(-1) == labels).float().mean().item(),
            "ce": -gold.log().mean().item()}


def weight_profile(kd: KD, teachers: Tensor, labels: Tensor, own: int) -> tuple[Tensor, float]:
    """(T,) mean weight of each teacher over one task's examples, and the share of the
    examples whose largest weight is on teacher ``own``."""
    w = kd.weights(teachers, labels, own)
    return w.mean(0), (w.argmax(-1) == own).float().mean().item()


def cross_scores(model: EncoderClassifier, experts: dict[str, Expert], test: dict[str, Encoded],
                 collator: Collator) -> dict[tuple[str, str], float]:
    """``{(i, t): main metric}`` of expert i's adapter read with expert t's head on
    ``test[t]``. Leaves the experts' heads on their tasks."""
    if SLOT not in model.slots.names:
        model.slots.add(SLOT)
    for t in test:
        model.heads[t].load_state_dict(experts[t].head)
    model.slots.activate(SLOT)
    out = {}
    for i, e in experts.items():
        model.slots.set(SLOT, e.adapter)
        for t, d in test.items():
            out[(i, t)] = score(model, d, collator).metrics["main"]
    return out


def analyse(model: EncoderClassifier, experts: dict[str, Expert], train: dict[str, Encoded],
            test: dict[str, Encoded], kds: dict[str, KD], profiled: str, collator: Collator,
            seed: int) -> dict[str, list[dict]]:
    """One seed's rows of quality.csv (every weighting in ``kds``), weights.csv and
    top_own.csv (the weighting ``profiled``) and cross.csv."""
    teachers = teacher_logits(model, experts, train, collator)
    own = {t: i for i, t in enumerate(experts)}   # teachers are in experts' order
    rows: dict[str, list[dict]] = {"quality": [], "weights": [], "top_own": []}
    for t, d in train.items():
        labels = torch.as_tensor(d.labels)
        rows["quality"] += [{"seed": seed, "task": t, "weighting": w,
                             **target_quality(kd, teachers[t], labels, own[t])}
                            for w, kd in kds.items()]
        mean_w, share = weight_profile(kds[profiled], teachers[t], labels, own[t])
        rows["weights"] += [{"seed": seed, "task": t, "adapter": i, "weight": mean_w[j].item()}
                            for i, j in own.items()]
        rows["top_own"].append({"seed": seed, "task": t, "top_is_own": share})
    rows["cross"] = [{"seed": seed, "adapter": i, "task": t, "main": v}
                     for (i, t), v in cross_scores(model, experts, test, collator).items()]
    return rows


def own_rank(cross: dict[tuple[str, str], float], task: str) -> int:
    """1 + the number of adapters strictly better than task's own expert on its test split."""
    mine = cross[(task, task)]
    return 1 + sum(v > mine for (i, t), v in cross.items() if t == task and i != task)


def tables(rows: dict[str, list[dict]], tasks: tuple[str, ...], display: dict[str, str],
           split: str) -> str:
    """The README's Results from the rows of quality.csv, weights.csv, top_own.csv and
    cross.csv: means over seeds, per seed where a share or a rank is read."""
    quality, profile, top, cross = (rows[n] for n in ("quality", "weights", "top_own", "cross"))
    seeds = sorted({r["seed"] for r in quality})
    head = " | ".join(TASK_DISPLAY[t] for t in tasks)
    rule = "|---" * (len(tasks) + 2) + "|"

    def mean(rows: list[dict], key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    out = []
    for key, title, scale in (("agreement", "argmax of P̄ = gold label (%)", 100),
                              ("ce", "−log P̄(y), nats", 1)):
        out += [f"### 7a: {title}, K train examples, mean over seeds", "",
                f"| Weighting | {head} | Avg (per seed {' / '.join(map(str, seeds))}) |", rule]
        for w in display:
            rows = [r for r in quality if r["weighting"] == w]
            cells = [mean([r for r in rows if r["task"] == t], key) * scale for t in tasks]
            per_seed = [mean([r for r in rows if r["seed"] == s], key) * scale for s in seeds]
            out.append(f"| {display[w]} | " + " | ".join(f"{c:.2f}" for c in cells)
                       + f" | {np.mean(cells):.2f} ({' / '.join(f'{v:.2f}' for v in per_seed)}) |")
        out.append("")
    out += ["### 7b: mean weight of adapter i (row) on task t's train examples (column), "
            "mean over seeds; last column: share of task i's examples whose largest weight "
            "is on expert i (per seed)", "",
            f"| Adapter | {head} | Top is own |", rule]
    for i in tasks:
        cells = [mean([r for r in profile if r["adapter"] == i and r["task"] == t], "weight")
                 for t in tasks]
        shares = [next(r["top_is_own"] for r in top if r["task"] == i and r["seed"] == s)
                  for s in seeds]
        out.append(f"| {TASK_DISPLAY[i]} | " + " | ".join(f"{c:.3f}" for c in cells)
                   + f" | {' / '.join(f'{v * 100:.0f}%' for v in shares)} |")
    out += ["", f"### 7c: adapter i (row) with task t's expert head, {split} main metric of "
            "task t (column), mean over seeds; last row: the own expert's rank (per seed)", "",
            f"| Adapter | {head} |", "|---" * (len(tasks) + 1) + "|"]
    for i in tasks:
        out.append(f"| {TASK_DISPLAY[i]} | " + " | ".join(
            f"{mean([r for r in cross if r['adapter'] == i and r['task'] == t], 'main') * 100:.1f}"
            for t in tasks) + " |")
    by_seed = {s: {(r["adapter"], r["task"]): r["main"] for r in cross if r["seed"] == s}
               for s in seeds}
    out += ["| Own expert's rank | " + " | ".join(
        " / ".join(str(own_rank(by_seed[s], t)) for s in seeds) for t in tasks) + " |", ""]
    return "\n".join(out)
