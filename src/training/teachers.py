"""The teachers (docs/method.md 3.3).

KD: teacher j on task t's examples is expert j's adapter read with expert t's head, so
every teacher speaks task t's labels. The teachers are frozen, so their logits are computed
once per (seed, K) before training, in eval mode, and every recipe of that (seed, K) shares
them. FusionKD (AdapterDistil) reads the teachers' [CLS] states the same way.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from src.common.params import ParamSet
from src.data.glue import Collator, Encoded
from src.eval.classification import logits, states
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import Expert

SLOT = "teacher"


def teacher_logits(model: EncoderClassifier, experts: dict[str, Expert],
                   data: dict[str, Encoded], collator: Collator) -> dict[str, Tensor]:
    """``{task: (n_t, T, C_t)}``: teachers in the order of ``experts``. Leaves the experts'
    heads on their tasks, which is where every trained recipe starts."""
    if SLOT not in model.slots.names:
        model.slots.add(SLOT)
    for t, e in experts.items():
        model.heads[t].load_state_dict(e.head)
    model.slots.activate(SLOT)
    out: dict[str, list[Tensor]] = {t: [] for t in data}
    for e in experts.values():
        model.slots.set(SLOT, e.adapter)
        for t, d in data.items():
            out[t].append(logits(model, d, collator))
    return {t: torch.stack(v, dim=1) for t, v in out.items()}


def teacher_states(model: EncoderClassifier, adapters: Sequence[ParamSet],
                   data: dict[str, Encoded], collator: Collator) -> dict[str, Tensor]:
    """``{task: (n_t, N, D)}``: the [CLS] state of each of ``adapters``, in order."""
    if SLOT not in model.slots.names:
        model.slots.add(SLOT)
    model.slots.activate(SLOT)
    out: dict[str, list[Tensor]] = {t: [] for t in data}
    for adapter in adapters:
        model.slots.set(SLOT, adapter)
        for t, d in data.items():
            out[t].append(states(model, d, collator))
    return {t: torch.stack(v, dim=1) for t, v in out.items()}
