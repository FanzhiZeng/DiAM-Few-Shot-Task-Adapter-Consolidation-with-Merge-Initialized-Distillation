"""A merge's lam, selected on val as X_Only.

Each candidate is the merge itself (experts' frozen heads, no training) scored on val.
The drop masks depend only on seed and task, so the candidates differ only in lam.
X + SFT, X + KD and X + SFT + KD start from the lam X_Only selects.
"""

from __future__ import annotations

import dataclasses

from src.common.params import ParamSet
from src.data.glue import Collator, Encoded
from src.eval.classification import macro_score
from src.eval.selection import Choice, choose
from src.merging.merge import Merge, merge
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import Expert


def select_lam(model: EncoderClassifier, slot: str, theta0: ParamSet,
               experts: dict[str, Expert], spec: Merge, seed: int,
               val: dict[str, Encoded], collator: Collator) -> Choice:
    """Score every lam in ``spec.lam_grid`` on ``val``; leaves the chosen merge in
    ``slot``, active, with the experts' heads on their tasks."""
    if not spec.lam_grid:
        raise ValueError("this merge has no lam_grid to select from.")
    adapters = {t: e.adapter for t, e in experts.items()}
    for t, e in experts.items():
        model.heads[t].load_state_dict(e.head)
    model.slots.activate(slot)

    def put(lam: float) -> None:
        model.slots.set(slot, merge(theta0, adapters, dataclasses.replace(spec, lam=lam), seed))

    scores = {}
    for lam in spec.lam_grid:
        put(lam)
        scores[lam] = macro_score(model, val, collator)
    choice = choose(scores)
    put(choice.value)
    return choice
