#!/usr/bin/env python3
"""Analyze a local Hugging Face dataset saved with save_to_disk().

Examples:
    uv run python scripts/analyze_dataset__03.py --path data/raw/nyu-mll__glue/sst2
    uv run python scripts/analyze_dataset__03.py --path data/processed/sst2_seed42_k50
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, load_from_disk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a local Hugging Face dataset directory.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        required=True,
        help="Path to a local dataset saved by Hugging Face save_to_disk().",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Sample index shown for each split. Default: 0.",
    )
    parser.add_argument(
        "--max-value-length",
        type=int,
        default=200,
        help="Maximum printed length for each sample value.",
    )
    parser.add_argument(
        "--label-column",
        default="label",
        help="Label column used to analyze label distribution. Default: label.",
    )
    return parser.parse_args()


def truncate_value(value: object, max_value_length: int) -> object:
    if isinstance(value, str) and len(value) > max_value_length:
        return value[:max_value_length] + "...(truncated)"
    return value


def format_sample(sample: dict[str, object], max_value_length: int) -> str:
    normalized = {
        key: truncate_value(value, max_value_length)
        for key, value in sample.items()
    }
    return json.dumps(normalized, ensure_ascii=False, indent=2)


def format_label_name(feature: object, label_value: object) -> str:
    if isinstance(feature, ClassLabel) and isinstance(label_value, int):
        if 0 <= label_value < len(feature.names):
            return feature.names[label_value]
    return str(label_value)


def print_label_distribution(dataset: Dataset, label_column: str) -> None:
    if label_column not in dataset.column_names:
        print(f"label_distribution=<skip: column '{label_column}' not found>")
        return

    labels = dataset[label_column]
    if len(labels) == 0:
        print("label_distribution=<empty split>")
        return

    counts = Counter(labels)
    feature = dataset.features.get(label_column)
    total = len(labels)

    print("label_distribution=")
    for label_value, count in sorted(counts.items(), key=lambda item: item[0]):
        ratio = count / total
        label_name = format_label_name(feature, label_value)
        print(
            f"  - value={label_value}, name={label_name}, "
            f"count={count}, ratio={ratio:.4f}"
        )


def analyze_split(
    name: str,
    dataset: Dataset,
    sample_index: int,
    max_value_length: int,
    label_column: str,
) -> None:
    print(f"[split] {name}")
    print(f"rows={dataset.num_rows}")
    print(f"columns={dataset.column_names}")
    print(f"features={dataset.features}")
    print_label_distribution(dataset, label_column)

    if dataset.num_rows == 0:
        print("sample=<empty split>")
        print()
        return

    safe_index = min(sample_index, dataset.num_rows - 1)
    sample = dataset[safe_index]
    print(f"sample_index={safe_index}")
    print("sample=")
    print(format_sample(sample, max_value_length))
    print()


def main() -> None:
    args = parse_args()
    if not args.path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {args.path}")

    dataset_obj = load_from_disk(str(args.path))

    print(f"path={args.path}")
    print(f"type={type(dataset_obj).__name__}")
    print()

    if isinstance(dataset_obj, DatasetDict):
        print(f"splits={list(dataset_obj.keys())}")
        print()
        for split_name in dataset_obj.keys():
            analyze_split(
                split_name,
                dataset_obj[split_name],
                args.sample_index,
                args.max_value_length,
                args.label_column,
            )
        return

    if isinstance(dataset_obj, Dataset):
        analyze_split(
            "dataset",
            dataset_obj,
            args.sample_index,
            args.max_value_length,
            args.label_column,
        )
        return

    raise TypeError(f"Unsupported dataset object type: {type(dataset_obj).__name__}")


if __name__ == "__main__":
    main()
