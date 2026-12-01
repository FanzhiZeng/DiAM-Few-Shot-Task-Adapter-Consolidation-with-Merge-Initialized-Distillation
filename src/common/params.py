"""ParamSet: an adapter's parameters under canonical names, and their arithmetic.

A canonical name is a parameter name with its slot segment ``.{slot}.`` removed, so the
same tensor of two adapters has the same name whatever the slots were called.
"""

from __future__ import annotations

from pathlib import Path

from safetensors.torch import load_file, save_file
from torch import Tensor

ParamSet = dict[str, Tensor]


def canonical(name: str, slot: str) -> str:
    """``name`` without its ``.{slot}.`` segment, which must occur exactly once."""
    segment = f".{slot}."
    if name.count(segment) != 1:
        raise ValueError(f"{name!r} does not contain {segment!r} exactly once.")
    return name.replace(segment, ".")


def check_same_keys(a: ParamSet, b: ParamSet, what: str = "parameter sets") -> None:
    """Fail unless ``a`` and ``b`` have the same names and shapes."""
    if a.keys() != b.keys():
        only_a = sorted(set(a) - set(b))[:3]
        only_b = sorted(set(b) - set(a))[:3]
        raise ValueError(f"{what} differ in names: only in the first {only_a}, "
                         f"only in the second {only_b}.")
    for name, value in a.items():
        if value.shape != b[name].shape:
            raise ValueError(f"{what} differ at {name}: {tuple(value.shape)} vs "
                             f"{tuple(b[name].shape)}.")


def sub(a: ParamSet, b: ParamSet) -> ParamSet:
    """``a - b``, e.g. a task vector ``theta_t - theta_0``."""
    check_same_keys(a, b)
    return {name: a[name] - b[name] for name in sorted(a)}


def add(a: ParamSet, b: ParamSet) -> ParamSet:
    """``a + b``, e.g. ``theta_0 + delta``."""
    check_same_keys(a, b)
    return {name: a[name] + b[name] for name in sorted(a)}


def save_params(path: Path, params: ParamSet) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: t.detach().cpu().contiguous() for name, t in params.items()}, str(path))


def load_params(path: Path) -> ParamSet:
    return dict(sorted(load_file(str(path)).items()))
