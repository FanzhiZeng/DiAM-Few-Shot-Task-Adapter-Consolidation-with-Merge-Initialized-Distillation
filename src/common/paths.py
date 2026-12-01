"""Where things live on disk (README.md, Layout)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset"
CONFIGS = ROOT / "configs"
MODELS = ROOT / "models"
EXP_RECORDS = ROOT / "exp_records"
