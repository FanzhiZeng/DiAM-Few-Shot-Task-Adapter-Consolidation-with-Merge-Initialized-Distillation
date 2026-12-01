"""Named random streams: one generator per name, independent of every other stream.

``rng(seed, "drop", task)`` gives the same numbers whatever else was drawn before it, so
a task's drop mask does not depend on which experts are merged with it or in what order.
"""

from __future__ import annotations

import hashlib

import torch


def rng(seed: int, *names: str) -> torch.Generator:
    """A CPU generator seeded from ``seed`` and ``names``."""
    key = ":".join([str(seed), *names]).encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") & (2**63 - 1)
    return torch.Generator().manual_seed(value)
