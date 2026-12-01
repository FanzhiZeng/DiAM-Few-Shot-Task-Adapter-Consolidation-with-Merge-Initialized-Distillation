"""A setup: backbone x PEFT x tasks. Named setups live in configs/setups/."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from src.constants import TASKS


@dataclass(frozen=True)
class SeqBn:
    """Bottleneck adapter after each FFN sublayer (`seq_bn`), no own normalisation."""

    KIND: ClassVar[str] = "seq_bn"
    reduction_factor: int = 16
    init: str = "mam_adapter"   # W_down Kaiming uniform, W_up = 0: identity at init


PeftSpec = SeqBn   # the PEFT kinds a setup can name


@dataclass(frozen=True)
class Setup:
    backbone: str
    peft: PeftSpec
    tasks: tuple[str, ...] = TASKS

    def __post_init__(self) -> None:
        unknown = [t for t in self.tasks if t not in TASKS]
        if unknown:
            raise ValueError(f"unknown task(s) {unknown}; known: {list(TASKS)}.")

    @property
    def tag(self) -> str:
        """The directory name under models/adapters/, e.g. ``bert-base-uncased__seq_bn``."""
        return f"{self.backbone.replace('/', '__')}__{self.peft.KIND}"
