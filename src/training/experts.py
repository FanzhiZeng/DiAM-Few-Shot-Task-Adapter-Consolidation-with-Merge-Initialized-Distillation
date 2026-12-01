"""theta_0 and the experts of a setup (docs/protocol.md 2). The released BERT experts were
trained with this recipe by an earlier version of this code; the RoBERTa ones by this file.

theta_0 is the slot the library initialises right after ``torch.manual_seed(seed)``
(``Slots.add``). An expert starts from it with a fresh head and trains, with CE, on its task's
full train split for ``EXPERT_EPOCHS[task]`` epochs; the full val split's main metric, every
epoch, selects the epoch (ties go to the earlier). Every other setting is ``TrainSpec``'s:
lr 1e-4, batch 32, warmup 0.06, no weight decay.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from src.common.io import read_json
from src.common.params import ParamSet
from src.common.paths import MODELS
from src.common.setup import Setup
from src.constants import EXPERT_EPOCHS
from src.data.glue import Collator, Encoded
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import expert_dir, init_dir, load_theta0, save_theta0
from src.training.objective import CE, Objective
from src.training.trainer import TrainResult, TrainSpec, train

#: The slot an expert trains in.
EXPERT = "expert"


def theta0(model: EncoderClassifier, setup: Setup, seed: int,
           root: Path = MODELS) -> tuple[ParamSet, bool]:
    """This seed's theta_0 and whether it was made now: the stored one, refused unless a
    seeded slot gives it bit for bit, or else that slot's weights, saved."""
    slot = f"theta0_seed{seed}"
    if slot not in model.slots.names:
        model.slots.add(slot, seed=seed)
    fresh = model.slots.get(slot)
    if init_dir(setup, seed, root).exists():
        saved = load_theta0(setup, seed, root)
        if not all(torch.equal(fresh[k], saved[k]) for k in saved):
            raise ValueError(f"{init_dir(setup, seed, root)} is not what seed {seed} gives.")
        return saved, False
    save_theta0(setup, seed, fresh, root)
    return fresh, True


def stored(setup: Setup, task: str, seed: int, root: Path = MODELS) -> dict | None:
    """This expert's saved config.json (written last), or None if it is not saved."""
    path = expert_dir(setup, task, seed, root) / "config.json"
    return read_json(path) if path.exists() else None


def expert_spec(task: str) -> TrainSpec:
    return dataclasses.replace(TrainSpec(), epochs=EXPERT_EPOCHS[task], eval_every=1)


def train_expert(model: EncoderClassifier, task: str, seed: int, init: ParamSet,
                 data: Encoded, val: Encoded, collator: Collator, **kwargs) -> TrainResult:
    """Train ``task``'s expert in slot ``EXPERT`` from ``init``; the slot and the task's head
    then hold the selected epoch. ``kwargs`` go to ``train`` (callbacks)."""
    if EXPERT not in model.slots.names:
        model.slots.add(EXPERT)
    model.slots.set(EXPERT, init)
    model.fresh_heads(seed)
    return train(model, EXPERT, {task: data}, {task: val}, Objective(ce=CE(1.0)),
                 expert_spec(task), seed, collator, **kwargs)
