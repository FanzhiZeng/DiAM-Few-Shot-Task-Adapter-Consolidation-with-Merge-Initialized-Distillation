#!/usr/bin/env python3
"""Download a Hugging Face dataset or subset and save it locally.

Examples:
    uv run python scripts/download_dataset__01.py --dataset nyu-mll/glue --subset sst2
    uv run python scripts/download_dataset__01.py --dataset nyu-mll/glue --subset mnli
    uv run python scripts/download_dataset__01.py --dataset ag_news
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from datasets import DownloadConfig, load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a dataset from Hugging Face and save it to disk.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name on Hugging Face, for example 'nyu-mll/glue'.",
    )
    parser.add_argument(
        "--subset",
        default=None,
        help="Subset/config name, for example 'sst2'.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/raw"),
        help="Root directory used to store downloaded datasets.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/raw/.hf_cache"),
        help="Local Hugging Face cache directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the target directory if it already exists.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Forward trust_remote_code=True to datasets.load_dataset if needed.",
    )
    return parser.parse_args()


def normalize_dataset_name(dataset: str) -> str:
    return dataset.replace("/", "__")


def build_output_dir(output_root: Path, dataset: str, subset: str | None) -> Path:
    dataset_dir = output_root / normalize_dataset_name(dataset)
    if subset:
        return dataset_dir / subset
    return dataset_dir


def remove_existing_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def summarize_dataset(dataset_obj: object) -> str:
    if hasattr(dataset_obj, "keys"):
        parts = []
        for split in dataset_obj.keys():
            split_dataset = dataset_obj[split]
            parts.append(f"{split}={split_dataset.num_rows}")
        return ", ".join(parts)
    if hasattr(dataset_obj, "num_rows"):
        return f"rows={dataset_obj.num_rows}"
    return "summary_unavailable"


def main() -> None:
    args = parse_args()

    output_dir = build_output_dir(args.output_root, args.dataset, args.subset)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    if output_dir.exists():
        if not args.overwrite:
            print(f"[skip] target already exists: {output_dir}")
            return
        print(f"[remove] deleting existing directory: {output_dir}")
        remove_existing_dir(output_dir)

    print(f"[download] dataset={args.dataset}")
    print(f"[download] subset={args.subset}")
    print(f"[download] cache_dir={args.cache_dir}")

    dataset_obj = load_dataset(
        path=args.dataset,
        name=args.subset,
        cache_dir=str(args.cache_dir),
        trust_remote_code=args.trust_remote_code,
        download_config=DownloadConfig(resume_download=True),
    )

    print(f"[save] target={output_dir}")
    print(f"[save] {summarize_dataset(dataset_obj)}")
    dataset_obj.save_to_disk(str(output_dir))
    print("[done]")


if __name__ == "__main__":
    main()
