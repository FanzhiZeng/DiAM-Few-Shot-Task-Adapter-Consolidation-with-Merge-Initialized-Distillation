"""Loading the named configs under configs/.

A method file names a recipe and, for ``init: merged``, a merge; ``configs/index.yaml``
is the list of methods and their display names. A variant overrides values of its recipe
or merge by dotted path (``merge.drop.uniform.p: 0.3``) on the YAML dicts before they are
built: only keys that exist, so a typo is an error, not a new field.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.common.io import read_yaml
from src.common.paths import CONFIGS
from src.common.setup import Setup
from src.common.structs import from_dict, to_dict
from src.merging.merge import Merge
from src.methods.recipe import Method, Recipe


@dataclass(frozen=True)
class Entry:
    """A method's line in configs/index.yaml."""

    display: str
    group: str
    desc: str


@dataclass(frozen=True)
class MethodFile:
    recipe: str
    merge: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)   # "recipe.…" / "merge.…" -> value


@dataclass(frozen=True)
class ExperimentFile:
    question: str
    setup: str
    seeds: tuple[int, ...]
    k: tuple[int, ...]
    methods: tuple[str, ...]
    reference: str
    notes: str = ""   # Setup bullets for the record README: what this experiment holds fixed
    gaps: tuple[str, ...] = ()   # methods the reference is compared to task by task (gaps.csv)


@dataclass(frozen=True)
class Experiment:
    name: str
    file: ExperimentFile
    setup: Setup
    methods: tuple[Method, ...]
    index: dict[str, Entry]


def names(folder: str) -> list[str]:
    return sorted(p.stem for p in (CONFIGS / folder).glob("*.yaml"))


def _read(folder: str, name: str) -> Any:
    path = CONFIGS / folder / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no {folder[:-1]} {name!r}; known: {names(folder)}.")
    return read_yaml(path)


def _load(folder: str, name: str, cls: type):
    return from_dict(cls, _read(folder, name), where=f"{folder}/{name}")


def _override(dicts: dict[str, Any], path: str, value: Any, where: str) -> None:
    """Set ``path`` (``recipe.…`` or ``merge.…``) in ``dicts`` to ``value``; every key on
    the path must already exist."""
    keys, node = path.split("."), dicts
    for i, key in enumerate(keys):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"{where}: override {path!r} names no existing key "
                           f"{'.'.join(keys[:i + 1])!r}.")
        if i < len(keys) - 1:
            node = node[key]
    node[keys[-1]] = value


def load_setup(name: str) -> Setup:
    return _load("setups", name, Setup)


#: The setup of every unprefixed experiment and record; another setup's carry its name.
DEFAULT_SETUP = "bert_seqbn_glue"


def setup_file(path: Path) -> tuple[str, Setup]:
    """The setup a file under configs/setups/ names (the ``--config`` of the scripts that
    train a setup's models), and its name."""
    path = Path(path)
    if path.suffix != ".yaml" or path.resolve().parent != (CONFIGS / "setups").resolve():
        raise ValueError(f"{path} is not a file under {CONFIGS / 'setups'}.")
    return path.stem, load_setup(path.stem)


def record_name(base: str, setup: str) -> str:
    """``base`` for the default setup, ``<setup>_<base>`` for any other."""
    return base if setup == DEFAULT_SETUP else f"{setup}_{base}"


def load_merge(name: str) -> Merge:
    return _load("merges", name, Merge)


def load_index() -> dict[str, Entry]:
    return from_dict(dict[str, Entry], read_yaml(CONFIGS / "index.yaml"), where="index")


def load_method(name: str, index: dict[str, Entry] | None = None) -> Method:
    index = load_index() if index is None else index
    if name not in index:
        raise KeyError(f"method {name!r} is not in configs/index.yaml.")
    file = _load("methods", name, MethodFile)
    dicts = {"recipe": _read("recipes", file.recipe),
             "merge": _read("merges", file.merge) if file.merge is not None else None}
    for path, value in file.overrides.items():
        _override(dicts, path, value, where=f"methods/{name}")
    merge = (from_dict(Merge, dicts["merge"], where=f"merges/{file.merge}")
             if file.merge is not None else None)
    recipe = from_dict(Recipe, dicts["recipe"], where=f"recipes/{file.recipe}")
    return Method(name, index[name].display, recipe, merge)


def load_experiment(path: Path) -> Experiment:
    file = from_dict(ExperimentFile, read_yaml(path), where=path.stem)
    if file.reference not in file.methods or len(set(file.methods)) != len(file.methods):
        raise ValueError(f"{path.stem}: methods must be distinct and include the reference "
                         f"{file.reference!r}.")
    if not set(file.gaps) <= set(file.methods) - {file.reference}:
        raise ValueError(f"{path.stem}: gaps must be methods of the experiment other than the "
                         "reference.")
    index = load_index()
    return Experiment(path.stem, file, load_setup(file.setup),
                      tuple(load_method(m, index) for m in file.methods), index)


def method_hash(method: Method) -> str:
    """Fingerprint of a method's resolved fields: two records with the same name and a
    different hash ran different methods."""
    text = json.dumps(to_dict(method), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]
