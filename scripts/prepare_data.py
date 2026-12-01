"""Download GLUE and build dataset/ (src/data/prepare.py), then check every split against
dataset/checksums.json: the splits the paper's numbers come from.

    uv run python scripts/prepare_data.py

A split already on disk is not built again, only checked.
"""

from __future__ import annotations

import time

from src.common.io import read_json
from src.constants import TASKS
from src.data.prepare import CHECKSUMS, build, checksums


def main() -> None:
    start = time.time()
    for task in TASKS:
        written = build(task)
        print(f"[{task}] {len(written)} splits written ({(time.time() - start) / 60:.0f} min)",
              flush=True)
    expected, found = read_json(CHECKSUMS), checksums()
    bad = sorted(p for p in expected if found.get(p) != expected[p])
    for path in bad:
        print(f"differs from {CHECKSUMS.name}: dataset/{path}")
    if bad:
        raise SystemExit(f"{len(bad)} of {len(expected)} splits differ from the paper's.")
    print(f"All {len(expected)} splits match {CHECKSUMS.name}.")


if __name__ == "__main__":
    main()
