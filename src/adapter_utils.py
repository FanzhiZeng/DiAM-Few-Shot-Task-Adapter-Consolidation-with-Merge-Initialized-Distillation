"""Shared utilities for loading and saving adapter weights.

Used by baseline merge scripts (simple_avg, ties, dare) to avoid code
duplication in the load/save pipeline.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch


_ADAPTER_PLACEHOLDER = "__adapter__"


def _normalize_keys(
    state_dict: dict[str, torch.Tensor], task_name: str
) -> dict[str, torch.Tensor]:
    """Replace task_name in keys with a canonical placeholder."""
    return {k.replace(f".{task_name}.", f".{_ADAPTER_PLACEHOLDER}."): v
            for k, v in state_dict.items()}


def _restore_keys(
    state_dict: dict[str, torch.Tensor], adapter_name: str
) -> dict[str, torch.Tensor]:
    """Replace the canonical placeholder back with adapter_name."""
    return {k.replace(f".{_ADAPTER_PLACEHOLDER}.", f".{adapter_name}."): v
            for k, v in state_dict.items()}


def load_adapter_state_dict(adapter_path: Path, task_name: str) -> dict[str, torch.Tensor]:
    """Load adapter weights from pytorch_adapter.bin, normalizing keys.

    Task-specific key segments (e.g. '.cola.') are replaced with a canonical
    placeholder so state dicts from different tasks can be merged directly.
    """
    bin_path = adapter_path / "pytorch_adapter.bin"
    if not bin_path.exists():
        raise FileNotFoundError(f"Adapter weights not found: {bin_path}")
    raw = torch.load(bin_path, map_location="cpu")
    return _normalize_keys(raw, task_name)


def save_merged_adapter(
    merged_state_dict: dict[str, torch.Tensor],
    source_adapter_path: Path,
    output_path: Path,
    adapter_name: str = "merged",
) -> None:
    """Save a merged state dict as a new adapter.

    Copies adapter_config.json from source_adapter_path, renames the adapter
    to adapter_name, and writes pytorch_adapter.bin.  Head files are NOT copied
    (merged adapters are evaluated with explicit --head-path).

    Args:
        merged_state_dict: Parameter dict to save.
        source_adapter_path: Path to any expert adapter used as config template.
        output_path: Destination directory for the new adapter.
        adapter_name: Name written into adapter_config.json.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    # Copy and patch adapter config.
    config_src = source_adapter_path / "adapter_config.json"
    config = json.loads(config_src.read_text(encoding="utf-8"))
    config["name"] = adapter_name
    (output_path / "adapter_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Restore keys: replace placeholder with the final adapter name.
    restored = _restore_keys(merged_state_dict, adapter_name)

    # Save merged weights.
    torch.save(restored, output_path / "pytorch_adapter.bin")
