"""Putting a method into the model for one (seed, K).

``prepare`` leaves the model ready to score: which slot each task reads, and the task
heads. Slots are added once and overwritten per method, so the backbone loads once. A
recipe with an objective then trains from that start: the shared slot and the heads, or
(Fewshot) each task's slot and head on that task alone. One with KD first reads the
teachers, once per (seed, K). Every trained shared student is kept in the context, so a
later method can start after it (AdapterDistil after MTL).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from src.common.params import ParamSet
from src.data.glue import Collator, Encoded
from src.eval.selection import Choice
from src.merging.merge import merge
from src.methods.recipe import Method
from src.methods.select_lam import select_lam
from src.modeling.encoder import EncoderClassifier
from src.modeling.store import Expert, MTLExpert
from src.training.objective import Fused
from src.training.teachers import teacher_logits, teacher_states
from src.training.trainer import TrainResult, train

SHARED = "shared"


@dataclass
class Context:
    """What every method of one (seed, K) starts from."""

    seed: int
    k: int
    theta0: ParamSet
    experts: dict[str, Expert]
    train: dict[str, Encoded]
    val: dict[str, Encoded]
    mtl_expert: MTLExpert | None = None
    teachers: dict[str, torch.Tensor] = field(default_factory=dict)   # filled on first need
    students: dict[str, ParamSet] = field(default_factory=dict)       # method -> its student


@dataclass
class Prepared:
    slots: dict[str, str]   # task -> the slot its examples are read with
    lam: Choice | None      # how lam was selected, if it was
    trained: dict[str, TrainResult] = field(default_factory=dict)   # task, or "" if shared


def prepare(model: EncoderClassifier, method: Method, ctx: Context,
            collator: Collator) -> Prepared:
    recipe = method.recipe
    for t, e in ctx.experts.items():
        model.heads[t].load_state_dict(e.head)
    if recipe.adapters == "per_task":
        slots = {t: f"task_{t}" for t in ctx.experts}
        for t, slot in slots.items():
            _ensure(model, slot)
            model.slots.set(slot, ctx.experts[t].adapter if recipe.init == "expert"
                            else ctx.theta0)
        trained = {t: train(model, slot, {t: ctx.train[t]}, {t: ctx.val[t]}, recipe.objective,
                            recipe.train, ctx.seed, collator, train_heads=recipe.heads is None)
                   for t, slot in slots.items()} if recipe.objective is not None else {}
        return Prepared(slots, None, trained)
    _ensure(model, SHARED)
    slots = {t: SHARED for t in ctx.experts}
    if recipe.init == "mtl_expert":
        if ctx.mtl_expert is None:
            raise ValueError(f"method {method.name!r} needs the MTL Expert in the context.")
        model.slots.set(SHARED, ctx.mtl_expert.adapter)
        for t, head in ctx.mtl_expert.heads.items():
            model.heads[t].load_state_dict(head)
        return Prepared(slots, None)
    choice = None
    if recipe.init == "after":
        if recipe.after not in ctx.students:
            raise ValueError(f"method {method.name!r} starts after {recipe.after!r}, which has "
                             "not trained in this (seed, K): list it first.")
        model.slots.set(SHARED, ctx.students[recipe.after])
    elif method.merge.lam_grid:
        choice = select_lam(model, SHARED, ctx.theta0, ctx.experts, method.merge, ctx.seed,
                            ctx.val, collator)
    else:
        adapters = {t: e.adapter for t, e in ctx.experts.items()}
        model.slots.set(SHARED, merge(ctx.theta0, adapters, method.merge, ctx.seed))
    trained, objective = {}, recipe.objective
    if objective is not None:
        targets, modules = {}, []
        if objective.kd is not None:
            if not ctx.teachers:
                ctx.teachers.update(teacher_logits(model, ctx.experts, ctx.train, collator))
            own = {t: i for i, t in enumerate(ctx.experts)}   # teachers are in experts' order
            targets["kd"] = {t: objective.kd.targets(ctx.teachers[t], torch.as_tensor(d.labels),
                                                     own[t])
                             for t, d in ctx.train.items()}
        if objective.fusion_kd is not None:   # the experts and the student's start
            teachers = [*(e.adapter for e in ctx.experts.values()), model.slots.get(SHARED)]
            module = objective.fusion_kd.module(model.backbone.config.hidden_size, ctx.seed)
            targets["fusion_kd"] = Fused(teacher_states(model, teachers, ctx.train, collator),
                                         module)
            modules.append(module)
        trained[""] = train(model, SHARED, ctx.train, ctx.val, objective, recipe.train,
                            ctx.seed, collator, targets, modules,
                            train_heads=recipe.heads is None)
        ctx.students[method.name] = model.slots.get(SHARED)
    return Prepared(slots, choice, trained)


def _ensure(model: EncoderClassifier, slot: str) -> None:
    if slot not in model.slots.names:
        model.slots.add(slot)
