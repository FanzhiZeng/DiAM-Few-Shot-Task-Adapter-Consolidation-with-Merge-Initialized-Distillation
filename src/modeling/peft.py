"""Slots: named adapters on one backbone. The only module that imports ``adapters``.

The student and every teacher share the backbone and differ only in which slot is
active. Parameters go in and out as ParamSets under canonical names, so nothing outside
this file depends on how the library names or stores them.

Library quirks handled here, each with a test (tests/test_peft.py):
- a slot added after the model was moved to a device stays partly on the CPU, so
  ``add`` moves the backbone again;
- a slot's parameters are found by diffing ``named_parameters`` around ``add_adapter``,
  not by guessing the library's naming scheme;
- ``set_active_adapters`` resets the adapters before the new setup is active and logs a
  false "none are activated" warning, so ``activate`` silences that one call.
"""

from __future__ import annotations

import logging

import adapters
import torch
from adapters import SeqBnConfig
from torch import nn

from src.common.params import ParamSet, canonical, check_same_keys
from src.common.setup import PeftSpec, SeqBn

_MIXIN_LOG = logging.getLogger("adapters.model_mixin")


def library_config(spec: PeftSpec):
    if isinstance(spec, SeqBn):
        return SeqBnConfig(reduction_factor=spec.reduction_factor, init_weights=spec.init)
    raise TypeError(f"no adapters config for {spec!r}")


class Slots:
    """Named adapter slots on ``backbone``, all of the same PEFT ``spec``."""

    def __init__(self, backbone: nn.Module, spec: PeftSpec, device: torch.device) -> None:
        adapters.init(backbone)
        self.backbone = backbone
        self.spec = spec
        self.device = device
        self._params: dict[str, dict[str, nn.Parameter]] = {}
        for p in backbone.parameters():
            p.requires_grad_(False)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._params)

    def add(self, name: str, seed: int | None = None) -> None:
        """Add slot ``name`` at the library's initialisation; ``seed`` fixes it:
        theta_0 is the slot made right after ``torch.manual_seed(seed)``."""
        if name in self._params:
            raise ValueError(f"slot {name!r} exists.")
        before = set(dict(self.backbone.named_parameters()))
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(seed)
            self.backbone.add_adapter(name, config=library_config(self.spec))
        added = {n: p for n, p in self.backbone.named_parameters() if n not in before}
        if not added:
            raise RuntimeError(f"adding slot {name!r} created no parameters.")
        self._params[name] = {canonical(n, name): p for n, p in sorted(added.items())}
        for p in added.values():
            p.requires_grad_(False)
        self.backbone.to(self.device)

    def get(self, name: str) -> ParamSet:
        """A detached CPU copy of slot ``name``."""
        return {n: p.detach().cpu().clone() for n, p in self._slot(name).items()}

    def set(self, name: str, params: ParamSet) -> None:
        """Overwrite slot ``name`` with ``params`` (same names and shapes)."""
        slot = self._slot(name)
        check_same_keys(params, slot, f"params for slot {name!r}")
        with torch.no_grad():
            for n, p in slot.items():
                p.copy_(params[n])

    def activate(self, name: str | None) -> None:
        """Route the forward pass through slot ``name``; None is the bare backbone."""
        if name is not None:
            self._slot(name)
        level = _MIXIN_LOG.level
        _MIXIN_LOG.setLevel(logging.ERROR)
        try:
            self.backbone.set_active_adapters(name)
        finally:
            _MIXIN_LOG.setLevel(level)

    def train_only(self, name: str | None) -> None:
        """Make slot ``name`` the only trainable backbone parameters (None: none)."""
        for slot in self._params:
            for p in self._params[slot].values():
                p.requires_grad_(slot == name)

    def _slot(self, name: str) -> dict[str, nn.Parameter]:
        if name not in self._params:
            raise KeyError(f"no slot {name!r}; slots: {list(self._params)}.")
        return self._params[name]
