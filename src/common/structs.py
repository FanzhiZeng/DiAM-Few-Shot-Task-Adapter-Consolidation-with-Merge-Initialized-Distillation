"""Strict conversion between frozen dataclasses and plain dicts (YAML, JSON).

``from_dict`` builds a dataclass from a dict by its type hints and refuses anything it
cannot place: an unknown key, a missing field, a value of the wrong type. A field typed
as a union of dataclasses takes a one-key dict naming the member by its ``KIND``, e.g.
``{"seq_bn": {"reduction_factor": 16}}``; ``X | None`` is ``None`` or an ``X``. ``to_dict``
is the inverse. It leaves out a field that is None by default and None now, so adding such
an optional field changes neither the dict of an object that does not use it nor its
hash (``src/config.py``).
"""

from __future__ import annotations

import dataclasses
import types
import typing
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


class StructError(ValueError):
    """A dict that does not describe the dataclass it is read as."""


def from_dict(cls: type, data: Any, where: str = "") -> Any:
    """``data`` read as ``cls``; ``where`` is the dotted path used in error messages."""
    return _build(cls, data, where or cls.__name__)


def to_dict(obj: Any) -> Any:
    """``obj`` as plain dicts, lists and scalars, readable back with :func:`from_dict`."""
    if dataclasses.is_dataclass(obj):
        fields = {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)
                  if not (f.default is None and getattr(obj, f.name) is None)}
        kind = getattr(type(obj), "KIND", None)
        return {kind: fields} if kind else fields
    if isinstance(obj, (tuple, list)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def _build(tp: Any, data: Any, where: str) -> Any:
    origin = get_origin(tp)
    if dataclasses.is_dataclass(tp):
        kind = getattr(tp, "KIND", None)
        if kind is None:
            return _build_dataclass(tp, data, where)
        if not (isinstance(data, dict) and list(data) == [kind]):
            raise StructError(f"{where}: expected {{{kind}: ...}}, got {data!r}.")
        return _build_dataclass(tp, data[kind], f"{where}.{kind}")
    if origin in (Union, types.UnionType):
        return _build_union(tp, data, where)
    if origin is Literal:
        if data not in get_args(tp):
            raise StructError(f"{where}: {data!r} is not one of {list(get_args(tp))}.")
        return data
    if origin is tuple:
        item = get_args(tp)[0]
        return tuple(_build(item, v, f"{where}[{i}]") for i, v in enumerate(_seq(data, where)))
    if origin is list:
        item = get_args(tp)[0]
        return [_build(item, v, f"{where}[{i}]") for i, v in enumerate(_seq(data, where))]
    if origin is dict:
        key_tp, value_tp = get_args(tp)
        if not isinstance(data, dict):
            raise StructError(f"{where}: expected a mapping, got {type(data).__name__}.")
        return {_build(key_tp, k, where): _build(value_tp, v, f"{where}.{k}")
                for k, v in data.items()}
    if tp is typing.Any:
        return data
    if tp is float and isinstance(data, int) and not isinstance(data, bool):
        return float(data)
    if tp in (int, float, str, bool, type(None)):
        if type(data) is not tp:
            raise StructError(f"{where}: expected {tp.__name__}, got {data!r}.")
        return data
    raise StructError(f"{where}: cannot read type {tp!r}.")


def _build_dataclass(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise StructError(f"{where}: expected a mapping for {cls.__name__}, got {data!r}.")
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise StructError(f"{where}: unknown key(s) {unknown} for {cls.__name__}; "
                          f"known: {sorted(fields)}.")
    kwargs = {}
    for name, field in fields.items():
        if name in data:
            kwargs[name] = _build(hints[name], data[name], f"{where}.{name}")
        elif (field.default is dataclasses.MISSING
              and field.default_factory is dataclasses.MISSING):
            raise StructError(f"{where}: missing required key {name!r}.")
    return cls(**kwargs)


def _build_union(tp: Any, data: Any, where: str) -> Any:
    members = get_args(tp)
    if data is None and type(None) in members:
        return None
    if len(members) == 2 and type(None) in members:
        return _build(next(m for m in members if m is not type(None)), data, where)
    classes = [m for m in members if dataclasses.is_dataclass(m)]
    others = [m for m in members if m not in classes and m is not type(None)]
    if classes and isinstance(data, dict) and len(data) == 1:
        kind, body = next(iter(data.items()))
        for cls in classes:
            if getattr(cls, "KIND", None) == kind:
                return _build_dataclass(cls, body, f"{where}.{kind}")
    for other in others:
        try:
            return _build(other, data, where)
        except StructError:
            pass
    kinds = [getattr(c, "KIND", c.__name__) for c in classes]
    raise StructError(f"{where}: {data!r} matches none of {kinds + [repr(o) for o in others]}.")


def _seq(data: Any, where: str) -> list:
    if not isinstance(data, (list, tuple)):
        raise StructError(f"{where}: expected a list, got {data!r}.")
    return list(data)
