"""theta_0 and the experts under models/adapters/<setup tag>/ (README.md, Layout).

    init/seed<n>/{adapter.safetensors, config.json}
    experts/<task>/seed<n>/{adapter.safetensors, head.safetensors, config.json}
    mtl_expert/seed<n>/{adapter.safetensors, heads.safetensors, config.json}

Adapters are ParamSets under canonical names. ``config.json`` records the backbone and
PEFT the weights belong to; loading refuses weights saved for another setup.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch import Tensor

from src.common.io import read_json, write_json
from src.common.params import ParamSet, check_same_keys, load_params, save_params
from src.common.paths import MODELS
from src.common.setup import Setup
from src.common.structs import to_dict

FORMAT = 1


def adapter_root(setup: Setup, root: Path = MODELS) -> Path:
    return root / "adapters" / setup.tag


def init_dir(setup: Setup, seed: int, root: Path = MODELS) -> Path:
    return adapter_root(setup, root) / "init" / f"seed{seed}"


def expert_dir(setup: Setup, task: str, seed: int, root: Path = MODELS) -> Path:
    return adapter_root(setup, root) / "experts" / task / f"seed{seed}"


def mtl_expert_dir(setup: Setup, seed: int, root: Path = MODELS) -> Path:
    return adapter_root(setup, root) / "mtl_expert" / f"seed{seed}"


@dataclass
class Expert:
    task: str
    seed: int
    adapter: ParamSet
    head: dict[str, Tensor]


def _stamp(setup: Setup, seed: int, **extra: Any) -> dict[str, Any]:
    return {"format": FORMAT, "backbone": setup.backbone, "peft": to_dict(setup.peft),
            "seed": seed, **extra}


def _check_stamp(path: Path, setup: Setup, seed: int) -> dict[str, Any]:
    config = read_json(path / "config.json")
    want = _stamp(setup, seed)
    got = {k: config.get(k) for k in want}
    if got != want:
        raise ValueError(f"{path} holds weights for {got}, not {want}.")
    return config


def save_theta0(setup: Setup, seed: int, params: ParamSet, root: Path = MODELS,
                **extra: Any) -> Path:
    path = init_dir(setup, seed, root)
    save_params(path / "adapter.safetensors", params)
    write_json(path / "config.json", _stamp(setup, seed, **extra))
    return path


def load_theta0(setup: Setup, seed: int, root: Path = MODELS) -> ParamSet:
    path = init_dir(setup, seed, root)
    _check_stamp(path, setup, seed)
    return load_params(path / "adapter.safetensors")


def save_expert(setup: Setup, task: str, seed: int, adapter: ParamSet,
                head: dict[str, Tensor], root: Path = MODELS, **extra: Any) -> Path:
    path = expert_dir(setup, task, seed, root)
    save_params(path / "adapter.safetensors", adapter)
    save_params(path / "head.safetensors", head)
    write_json(path / "config.json", _stamp(setup, seed, task=task, **extra))
    return path


def load_expert(setup: Setup, task: str, seed: int, root: Path = MODELS) -> Expert:
    """An expert, checked against its setup and against this seed's theta_0."""
    path = expert_dir(setup, task, seed, root)
    config = _check_stamp(path, setup, seed)
    if config.get("task") != task:
        raise ValueError(f"{path} holds the expert of {config.get('task')!r}, not {task!r}.")
    adapter = load_params(path / "adapter.safetensors")
    check_same_keys(adapter, load_theta0(setup, seed, root), f"{path} and theta_0")
    return Expert(task, seed, adapter, load_params(path / "head.safetensors"))


@dataclass
class MTLExpert:
    seed: int
    adapter: ParamSet
    heads: dict[str, dict[str, Tensor]]   # task -> head state


def save_mtl_expert(setup: Setup, seed: int, adapter: ParamSet,
                    heads: dict[str, dict[str, Tensor]], root: Path = MODELS,
                    **extra: Any) -> Path:
    path = mtl_expert_dir(setup, seed, root)
    save_params(path / "adapter.safetensors", adapter)
    save_params(path / "heads.safetensors",
                {f"{t}.{k}": v for t, head in heads.items() for k, v in head.items()})
    write_json(path / "config.json", _stamp(setup, seed, **extra))
    return path


def load_mtl_expert(setup: Setup, seed: int, root: Path = MODELS) -> MTLExpert:
    """The MTL Expert, checked against its setup and against this seed's theta_0."""
    path = mtl_expert_dir(setup, seed, root)
    _check_stamp(path, setup, seed)
    adapter = load_params(path / "adapter.safetensors")
    check_same_keys(adapter, load_theta0(setup, seed, root), f"{path} and theta_0")
    heads: dict[str, dict[str, Tensor]] = {}
    for key, value in load_params(path / "heads.safetensors").items():
        task, name = key.split(".", 1)
        heads.setdefault(task, {})[name] = value
    return MTLExpert(seed, adapter, heads)
