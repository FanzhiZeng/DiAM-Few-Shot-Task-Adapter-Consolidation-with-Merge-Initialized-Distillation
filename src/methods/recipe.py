"""Recipes and methods.

A recipe says how a method's adapters are laid out, where they start and, if it trains,
its objective and training spec; a method is a recipe plus, for ``init: merged``, a merge.
A recipe that trains trains its adapters and the task heads, starting from the experts'
heads (protocol 3), unless it says ``heads: frozen`` (appendix B: the experts' heads kept
as they are); Experts and X_Only read the experts' frozen heads, MTL Expert its own.

Starts: ``merged`` (the method's merge), ``after`` (the trained student of the method
named by ``after``, same seed and K: AdapterDistil after MTL) and ``mtl_expert`` (read from
models/) for the shared adapter; ``expert`` (each task's own) and ``theta0`` (Fewshot) for
one adapter per task.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.merging.merge import Merge
from src.training.objective import Objective
from src.training.trainer import TrainSpec

STARTS = {"shared": ("merged", "after", "mtl_expert"), "per_task": ("expert", "theta0")}
#: The starts a recipe trains from; the others are read from disk as they are.
TRAINED = ("merged", "after", "theta0")


@dataclass(frozen=True)
class Recipe:
    adapters: Literal["shared", "per_task"]   # one adapter for every task, or one per task
    init: Literal["merged", "after", "mtl_expert", "expert", "theta0"]
    objective: Objective | None = None        # None: nothing is trained
    train: TrainSpec | None = None            # given exactly with an objective
    after: str | None = None                  # init "after": the method it starts after
    heads: Literal["frozen"] | None = None    # None: trained with the adapters (protocol 3)

    def __post_init__(self) -> None:
        if self.init not in STARTS[self.adapters]:
            raise ValueError(f"adapters {self.adapters!r} cannot start from {self.init!r}.")
        if (self.objective is None) != (self.train is None):
            raise ValueError("a recipe gives a training spec exactly when it has an objective.")
        if self.objective is not None and self.init not in TRAINED:
            raise ValueError(f"init {self.init!r} is read as it is: it takes no objective.")
        if self.objective is None and self.init in ("after", "theta0"):
            raise ValueError(f"init {self.init!r} needs an objective.")
        if (self.init == "after") != (self.after is not None):
            raise ValueError("a recipe names the method it starts after exactly with init 'after'.")
        if self.heads is not None and self.objective is None:
            raise ValueError("heads: frozen is for a recipe that trains; one that does not "
                             "keeps its heads as they are.")


@dataclass(frozen=True)
class Method:
    name: str
    display: str
    recipe: Recipe
    merge: Merge | None

    def __post_init__(self) -> None:
        if (self.recipe.init == "merged") != (self.merge is not None):
            raise ValueError(f"method {self.name!r}: a merge is given exactly when the recipe "
                             f"starts from one (init: merged).")
