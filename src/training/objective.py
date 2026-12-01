"""The training objective: named terms, each a loss per example.

An objective maps term names to weighted terms, as a recipe writes it
(``objective: {ce: {alpha: 1.0}, kd: {...}}``). Every term returns one loss per example of
the batch, whatever task the example is from, so the trainer averages over examples. A term's targets are computed before training and passed under the term's
name: KD's P̄, FusionKD's teacher states and FusionModule. They are read per example by
``example_id``, the example's index in its task's train split, so a target does not depend
on where the example sits in a batch. Every term is computed in fp32 from the bf16 logits.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.modeling.prediction import Prediction

#: Each term's targets, under the term's name: KD's {task: (n_t, C_t) P̄}, FusionKD's Fused.
Targets = dict[str, Any]


def _per_example(preds: dict[str, Prediction], n: int, loss) -> Tensor:
    """(n,): ``loss(task, prediction)`` of each task's slice, put back at the slice's rows."""
    device = next(iter(preds.values())).logits.device
    out = torch.zeros(n, device=device)
    for task, p in preds.items():
        out = out.index_copy(0, p.rows, loss(task, p).float())
    return out


@dataclass(frozen=True)
class CE:
    """Cross-entropy with the gold label (SFT, method.md 3.6)."""

    alpha: float

    def __call__(self, preds: dict[str, Prediction], batch: dict, targets: None) -> Tensor:
        return _per_example(preds, len(batch["labels"]), lambda task, p: F.cross_entropy(
            p.logits.float(), p.target, reduction="none"))


@dataclass(frozen=True)
class Confidence:
    """w = softmax(s / tau1) over the teachers, s_j = log P_j(y | x) (method.md 3.4).
    Every weighting maps the scores (n, T) and the own expert's index to weights (n, T)."""

    KIND: ClassVar[str] = "confidence"
    tau1: float

    def __call__(self, scores: Tensor, own: int) -> Tensor:
        return torch.softmax(scores / self.tau1, dim=-1)


@dataclass(frozen=True)
class Uniform:
    """w_j = 1 / T, Confidence's limit as tau1 -> inf (table 6)."""

    KIND: ClassVar[str] = "uniform"

    def __call__(self, scores: Tensor, own: int) -> Tensor:
        return torch.full_like(scores, 1 / scores.shape[-1])


@dataclass(frozen=True)
class MaxConfidence:
    """All weight on the teacher with the highest s_j, ties to the earlier teacher:
    Confidence's limit as tau1 -> 0 (table 6)."""

    KIND: ClassVar[str] = "max_confidence"

    def __call__(self, scores: Tensor, own: int) -> Tensor:
        return F.one_hot(scores.argmax(dim=-1), scores.shape[-1]).to(scores.dtype)


@dataclass(frozen=True)
class OwnExpert:
    """All weight on the task's own expert, whatever the scores: single-teacher KD (table 6)."""

    KIND: ClassVar[str] = "own_expert"

    def __call__(self, scores: Tensor, own: int) -> Tensor:
        w = torch.zeros_like(scores)
        w[:, own] = 1
        return w


Weighting = Confidence | Uniform | MaxConfidence | OwnExpert


@dataclass(frozen=True)
class KD:
    """tau2^2 KL(P̄ || softmax(z_S / tau2)), P̄ = sum_j w_j softmax(z_j / tau2) (method.md 3.5-3.6)."""

    alpha: float
    tau2: float
    weighting: Weighting

    def __post_init__(self) -> None:
        if self.tau2 <= 0:
            raise ValueError(f"tau2 must be positive, got {self.tau2}.")

    def weights(self, teachers: Tensor, labels: Tensor, own: int) -> Tensor:
        """(n, T) w from teacher logits (n, T, C), gold labels (n,) and the index of the
        task's own expert among the teachers. The confidence score uses the teachers'
        untempered probabilities, so tau1 and tau2 do not interact."""
        log_p = torch.log_softmax(teachers.float(), dim=-1)
        scores = log_p.gather(-1, labels[:, None, None].expand(-1, teachers.shape[1], 1))
        return self.weighting(scores.squeeze(-1), own)

    def targets(self, teachers: Tensor, labels: Tensor, own: int) -> Tensor:
        """(n, C) P̄ = sum_j w_j softmax(z_j / tau2), with ``weights``' w."""
        w = self.weights(teachers, labels, own)
        return (w[..., None] * torch.softmax(teachers.float() / self.tau2, dim=-1)).sum(1)

    def __call__(self, preds: dict[str, Prediction], batch: dict,
                 targets: dict[str, Tensor] | None) -> Tensor:
        """``targets``: {task: (n_t, C_t)}, row i the P̄ of the example with example_id i."""
        if targets is None:
            raise ValueError("KD needs the teachers' targets.")
        ids = batch["example_id"].to(next(iter(preds.values())).logits.device)

        def loss(task: str, p: Prediction) -> Tensor:
            target = targets[task][ids[p.rows]]
            log_s = torch.log_softmax(p.logits.float() / self.tau2, dim=-1)
            return self.tau2 ** 2 * F.kl_div(log_s, target, reduction="none").sum(-1)

        return _per_example(preds, len(batch["labels"]), loss)


class FusionModule(nn.Module):
    """Attention over the teachers' [CLS] states, queried by the student's (AdapterDistil):
    softmax(W_q s · W_k h_j / sqrt(d_k)) weights W_v h_j. Trained with the student and
    dropped after it."""

    def __init__(self, hidden: int, d_k: int) -> None:
        super().__init__()
        self.scale = d_k ** -0.5
        self.w_q = nn.Linear(hidden, d_k, bias=False)
        self.w_k = nn.Linear(hidden, d_k, bias=False)
        self.w_v = nn.Linear(hidden, hidden, bias=False)

    def forward(self, student: Tensor, teachers: Tensor) -> Tensor:
        """(B, D) from the student's (B, D) and the teachers' (B, N, D)."""
        q, k = self.w_q(student)[:, None], self.w_k(teachers)            # (B, 1, d_k), (B, N, d_k)
        attn = torch.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)  # (B, 1, N)
        return (attn @ self.w_v(teachers)).squeeze(1)


@dataclass
class Fused:
    """FusionKD's targets: the teachers' [CLS] states per task, (n_t, N, D) with row i for
    example_id i, and the FusionModule that mixes them."""

    states: dict[str, Tensor]
    module: FusionModule

    def to(self, device: torch.device) -> Fused:
        return Fused({t: v.to(device) for t, v in self.states.items()}, self.module.to(device))


@dataclass(frozen=True)
class FusionKD:
    """MSE between the student's [CLS] and the FusionModule's mix of the teachers'
    (AdapterDistil). Gradients reach the student both as the
    MSE's input and through the query, and the FusionModule through the target."""

    alpha: float
    d_k: int

    def module(self, hidden: int, seed: int) -> FusionModule:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return FusionModule(hidden, self.d_k)

    def __call__(self, preds: dict[str, Prediction], batch: dict, targets: Fused | None) -> Tensor:
        if targets is None:
            raise ValueError("FusionKD needs the teachers' states.")
        ids = batch["example_id"].to(next(iter(preds.values())).logits.device)

        def loss(task: str, p: Prediction) -> Tensor:
            student = p.cls.float()
            fused = targets.module(student, targets.states[task][ids[p.rows]])
            return ((student - fused) ** 2).mean(-1)

        return _per_example(preds, len(batch["labels"]), loss)


@dataclass(frozen=True)
class Objective:
    ce: CE | None = None
    kd: KD | None = None
    fusion_kd: FusionKD | None = None

    @property
    def terms(self) -> dict[str, CE | KD | FusionKD]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                if getattr(self, f.name) is not None}

    def __call__(self, preds: dict[str, Prediction], batch: dict,
                 targets: Targets | None = None) -> Tensor:
        """(n,): sum over terms of alpha times the term's loss, for each example."""
        if not self.terms:
            raise ValueError("an objective without terms trains nothing.")
        return sum(t.alpha * t(preds, batch, (targets or {}).get(name))
                   for name, t in self.terms.items())
