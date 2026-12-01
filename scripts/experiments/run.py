"""Run one experiment file into a new record under exp_records/.

    uv run python scripts/experiments/run.py --config configs/experiments/<name>.yaml
    uv run python scripts/experiments/run.py --config ... --dry-run   # test_mini, one seed

A dry run writes to exp_records/explore/ and is never cited.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.config import load_experiment
from src.experiment import command_line, create_record, run


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    exp = load_experiment(args.config)
    kind = "explore" if args.dry_run else "main"
    record = create_record(exp, kind, command_line(), dry_run=args.dry_run)
    print(f"record: {record}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run(exp, record, device, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
