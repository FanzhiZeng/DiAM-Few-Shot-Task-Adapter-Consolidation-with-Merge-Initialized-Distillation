"""Training a student: the one HF ``Trainer`` subclass.

``train`` trains one slot and every task head on the mixed few-shot train split, scores
the student on val every ``eval_every`` epochs and at the end, and leaves the best of
those in the model (kept in memory, nothing written to disk).

Library quirks handled here, each with a test (tests/test_training.py):
- with gradient accumulation, transformers >= 4.46 counts the labels of a whole
  accumulation window (``num_items_in_batch``) only for models it thinks take loss kwargs,
  and otherwise divides each micro-batch's loss by the number of micro-batches, which is
  wrong for a short last window. The objective is a mean over examples, so
  ``compute_loss`` sums the per-example losses and divides by the window's example count;
- accelerate prepares a model once: the first Trainer with ``bf16=True`` replaces
  ``model.forward`` by a bf16 autocast wrapper in place, marks the model prepared and
  never undoes it, and later Trainers of that model skip the preparation. So the precision
  of a model's first Trainer sticks: after a bf16 run every forward, evaluation included,
  is bf16; after an fp32 run a "bf16" run is fp32. So the Trainer never hears of bf16:
  ``compute_loss`` autocasts the training forward itself, and scoring stays fp32.
  (``TrainingArguments`` also falls back to ``ACCELERATE_MIXED_PRECISION``, so ``train``
  clears it.)
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from transformers import Trainer, TrainerCallback, TrainingArguments

from src.data.glue import Collator, Encoded
from src.eval.classification import macro_score
from src.modeling.encoder import EncoderClassifier
from src.training.objective import Objective, Targets

#: Where ``train`` attaches the objective's modules, so the Trainer optimises them.
EXTRA = "objective_modules"


@dataclass(frozen=True)
class TrainSpec:
    """The same for every method and seed; only a merge's lam is selected on val."""

    lr: float = 1e-4
    batch_size: int = 32
    grad_accumulation: int = 1   # micro-batch = batch_size / grad_accumulation, same result
    epochs: int = 30
    warmup: float = 0.06         # fraction of the steps, then linear decay
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0   # the HF default, as the experts were trained; 0 turns it off
    eval_every: int = 3          # epochs between scores on val; the last epoch is scored too
    bf16: bool = True            # autocast of the training forward; scoring is always fp32
    eval_every_steps: int | None = None   # score by optimiser step instead (MTL Expert)

    def __post_init__(self) -> None:
        if self.batch_size % self.grad_accumulation:
            raise ValueError(f"batch {self.batch_size} is not a multiple of "
                             f"{self.grad_accumulation} micro-batches.")
        if self.epochs < 1 or self.eval_every < 1:
            raise ValueError("epochs and eval_every must be at least 1.")
        if self.eval_every_steps is not None and self.eval_every_steps < 1:
            raise ValueError("eval_every_steps must be at least 1.")


@dataclass
class TrainResult:
    history: list[tuple[int, float]]   # (epoch, val score) at every scoring; steps with
    best: int                          # eval_every_steps. The one the model now holds


def train(model: EncoderClassifier, slot: str, data: dict[str, Encoded],
          val: dict[str, Encoded], objective: Objective, spec: TrainSpec, seed: int,
          collator: Collator, targets: Targets | None = None,
          modules: Sequence[nn.Module] = (), repeats: dict[str, int] | None = None,
          callbacks: Sequence[TrainerCallback] = (), train_heads: bool = True) -> TrainResult:
    """Train ``slot`` and the task heads on ``data``. ``targets`` are the terms' targets,
    indexed like ``data[task]``; ``modules`` train alongside and are dropped after
    (FusionKD's FusionModule); ``repeats`` puts each of a task's examples that many times
    in one epoch (MTL Expert); ``callbacks`` observe (tests); ``train_heads=False`` keeps
    the heads as they are (appendix B)."""
    features = [{**f, "task": task, "example_id": i}
                for task, d in data.items() for _ in range((repeats or {}).get(task, 1))
                for i, f in enumerate(d.features)]
    if targets is not None:
        targets = {name: {t: v.to(model.device) for t, v in v.items()} if isinstance(v, dict)
                   else v.to(model.device) for name, v in targets.items()}
    model.add_module(EXTRA, nn.ModuleList(modules).to(model.device))   # in the optimizer
    model.slots.activate(slot)
    model.slots.train_only(slot)
    for p in model.heads.parameters():
        p.requires_grad_(train_heads)
    keep = _KeepBest(model, slot, val, collator, spec)
    os.environ["ACCELERATE_MIXED_PRECISION"] = "no"   # the Trainer runs fp32; see above
    with tempfile.TemporaryDirectory() as out:
        args = TrainingArguments(
            output_dir=out, seed=seed, data_seed=seed,
            per_device_train_batch_size=spec.batch_size // spec.grad_accumulation,
            gradient_accumulation_steps=spec.grad_accumulation,
            num_train_epochs=spec.epochs, learning_rate=spec.lr, warmup_ratio=spec.warmup,
            lr_scheduler_type="linear", weight_decay=spec.weight_decay,
            max_grad_norm=spec.max_grad_norm, bf16=False,
            eval_strategy="no", save_strategy="no", logging_strategy="no",
            report_to="none", disable_tqdm=True, remove_unused_columns=False)
        trainer = _Trainer(objective, targets, spec.bf16, model=model, args=args,
                           train_dataset=features, data_collator=collator,
                           callbacks=[keep, *callbacks])
        trainer.train()
    delattr(model, EXTRA)
    model.slots.train_only(None)
    return TrainResult(keep.history, keep.best_at)


class _Trainer(Trainer):
    def __init__(self, objective: Objective, targets: Targets | None, bf16: bool,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.objective, self.targets, self.bf16 = objective, targets, bf16
        # Makes the Trainer count num_items_in_batch over the accumulation window and
        # stops training_step dividing the loss by the number of micro-batches.
        self.model_accepts_loss_kwargs = True

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if num_items_in_batch is None:
            raise RuntimeError("the Trainer did not count the examples of this window.")
        with torch.autocast(self.args.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            preds = model(inputs)
        loss = self.objective(preds, inputs, self.targets).sum() / num_items_in_batch
        return (loss, preds) if return_outputs else loss


class _KeepBest(TrainerCallback):
    """Scores on val every ``eval_every`` epochs (or ``eval_every_steps`` steps) and at the
    end; keeps the best weights (ties go to the earlier) and puts them back at the end."""

    def __init__(self, model: EncoderClassifier, slot: str, val: dict[str, Encoded],
                 collator: Collator, spec: TrainSpec) -> None:
        self.model, self.slot, self.val, self.collator = model, slot, val, collator
        self.every, self.last, self.steps = spec.eval_every, spec.epochs, spec.eval_every_steps
        self.history: list[tuple[int, float]] = []
        self.best_score, self.best_at, self.best = -math.inf, 0, None

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = round(state.epoch)
        if self.steps is None and (epoch % self.every == 0 or epoch == self.last):
            self._score(epoch)

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if self.steps is not None and (step % self.steps == 0 or step == state.max_steps):
            self._score(step)

    def _score(self, at: int) -> None:
        score = macro_score(self.model, self.val, self.collator)
        self.history.append((at, score))
        if score > self.best_score:
            self.best_score, self.best_at = score, at
            self.best = (self.model.slots.get(self.slot),
                         {k: v.detach().clone() for k, v in self.model.heads.state_dict().items()})

    def on_train_end(self, args, state, control, **kwargs):
        adapter, heads = self.best
        self.model.slots.set(self.slot, adapter)
        self.model.heads.load_state_dict(heads)
