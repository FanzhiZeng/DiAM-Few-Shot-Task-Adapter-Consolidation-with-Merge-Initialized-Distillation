#!/usr/bin/env python3
"""Preprocess a local Hugging Face dataset into few-shot train/val/test splits.

Examples:
    uv run python scripts/preprocess_dataset__02.py \
      --dataset nyu-mll/glue --subset sst2 --seeds 42 3407 --ks 10 50 100

    uv run python scripts/preprocess_dataset__02.py \
      --dataset nyu-mll/glue --subset mnli --seeds 42 --ks 50 --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from datasets import Dataset, DatasetDict, ClassLabel, load_from_disk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess a local dataset into few-shot train/val/test splits.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset name used during download, for example 'nyu-mll/glue'.",
    )
    parser.add_argument(
        "--subset",
        default=None,
        help="Subset/config name, for example 'sst2'.",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("data/raw"),
        help="Root directory containing downloaded raw datasets.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed"),
        help="Root directory used to store processed datasets.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        required=True,
        help="Random seeds used to build few-shot splits.",
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        required=True,
        help="Few-shot train sizes to generate, for example 10 20 50 100.",
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=200,
        help="Validation set size sampled from the raw train split.",
    )
    parser.add_argument(
        "--label-column",
        default="label",
        help="Label column used for stratified sampling when possible.",
    )
    parser.add_argument(
        "--no-stratify",
        action="store_true",
        help="Disable stratified sampling even if the label column allows it.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite an output directory if it already exists.",
    )
    return parser.parse_args()


def normalize_dataset_name(dataset: str) -> str:
    return dataset.replace("/", "__")


def resolve_raw_dir(input_root: Path, dataset: str, subset: str | None) -> Path:
    base = input_root / normalize_dataset_name(dataset)
    if subset:
        return base / subset
    return base


def resolve_output_prefix(dataset: str, subset: str | None) -> str:
    if subset:
        return subset
    return normalize_dataset_name(dataset)


def remove_existing_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def supports_stratify(dataset: Dataset, label_column: str) -> bool:
    if label_column not in dataset.column_names:
        return False
    feature = dataset.features.get(label_column)
    return isinstance(feature, ClassLabel)


def split_train_and_val(
    train_dataset: Dataset,
    *,
    seed: int,
    val_size: int,
    label_column: str,
    stratify: bool,
) -> tuple[Dataset, Dataset]:
    if val_size <= 0:
        raise ValueError("--val-size must be positive.")
    if val_size >= train_dataset.num_rows:
        raise ValueError(
            f"val_size={val_size} must be smaller than train size={train_dataset.num_rows}."
        )

    split_kwargs = {
        "test_size": val_size,
        "seed": seed,
        "shuffle": True,
    }
    if stratify and supports_stratify(train_dataset, label_column):
        split_kwargs["stratify_by_column"] = label_column

    split_dataset = train_dataset.train_test_split(**split_kwargs)
    train_pool = split_dataset["train"]
    val_dataset = split_dataset["test"]
    return train_pool, val_dataset


def sample_few_shot_train(
    train_pool: Dataset,
    *,
    k: int,
    seed: int,
    label_column: str,
    stratify: bool,
) -> Dataset:
    if k <= 0:
        raise ValueError("Each k must be positive.")
    if k > train_pool.num_rows:
        raise ValueError(f"k={k} is larger than remaining train pool size={train_pool.num_rows}.")

    if k == train_pool.num_rows:
        return train_pool

    split_kwargs = {
        "train_size": k,
        "seed": seed,
        "shuffle": True,
    }
    if stratify and supports_stratify(train_pool, label_column):
        split_kwargs["stratify_by_column"] = label_column

    sampled = train_pool.train_test_split(**split_kwargs)
    return sampled["train"]


def resolve_test_splits(raw_dataset: DatasetDict, subset: str | None) -> dict[str, Dataset]:
    if subset == "mnli":
        if "validation_matched" not in raw_dataset:
            raise ValueError("MNLI raw dataset is missing 'validation_matched'.")

        result = {"test": raw_dataset["validation_matched"]}
        if "validation_mismatched" in raw_dataset:
            result["test_mismatched"] = raw_dataset["validation_mismatched"]
        return result

    if "validation" not in raw_dataset:
        raise ValueError("Raw dataset is missing a 'validation' split.")

    return {"test": raw_dataset["validation"]}


def build_processed_dir(output_root: Path, prefix: str, seed: int, k: int) -> Path:
    return output_root / f"{prefix}_seed{seed}_k{k}"


def save_metadata(
    output_dir: Path,
    *,
    dataset: str,
    subset: str | None,
    seed: int,
    k: int,
    val_size: int,
    label_column: str,
    stratify: bool,
    split_sizes: dict[str, int],
) -> None:
    metadata = {
        "dataset": dataset,
        "subset": subset,
        "seed": seed,
        "k": k,
        "val_size": val_size,
        "label_column": label_column,
        "stratify": stratify,
        "split_sizes": split_sizes,
    }
    metadata_path = output_dir / "meta.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()

    raw_dir = resolve_raw_dir(args.input_root, args.dataset, args.subset)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory does not exist: {raw_dir}. "
            "Please run download_dataset__01.py first."
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    raw_dataset = load_from_disk(str(raw_dir))
    if "train" not in raw_dataset:
        raise ValueError(f"Raw dataset at {raw_dir} does not contain a 'train' split.")

    output_prefix = resolve_output_prefix(args.dataset, args.subset)
    test_splits = resolve_test_splits(raw_dataset, args.subset)
    use_stratify = not args.no_stratify

    print(f"[load] raw_dir={raw_dir}")
    print(f"[load] output_prefix={output_prefix}")
    print(f"[load] seeds={' '.join(str(seed) for seed in args.seeds)}")
    print(f"[load] ks={' '.join(str(k) for k in args.ks)}")
    print(f"[load] val_size={args.val_size}")
    print(f"[load] stratify={use_stratify}")

    for seed in args.seeds:
        train_pool, val_dataset = split_train_and_val(
            raw_dataset["train"],
            seed=seed,
            val_size=args.val_size,
            label_column=args.label_column,
            stratify=use_stratify,
        )
        print(
            f"[split] seed={seed} train_pool={train_pool.num_rows} val={val_dataset.num_rows}"
        )

        for k in args.ks:
            few_shot_train = sample_few_shot_train(
                train_pool,
                k=k,
                seed=seed,
                label_column=args.label_column,
                stratify=use_stratify,
            )
            output_dir = build_processed_dir(args.output_root, output_prefix, seed, k)

            if output_dir.exists():
                if not args.overwrite:
                    print(f"[skip] existing directory: {output_dir}")
                    continue
                print(f"[remove] deleting existing directory: {output_dir}")
                remove_existing_dir(output_dir)

            processed = DatasetDict(
                {
                    "train": few_shot_train,
                    "val": val_dataset,
                    **test_splits,
                }
            )
            split_sizes = {
                split_name: processed[split_name].num_rows for split_name in processed.keys()
            }

            print(
                f"[save] seed={seed} k={k} target={output_dir} "
                f"sizes={split_sizes}"
            )
            processed.save_to_disk(str(output_dir))
            save_metadata(
                output_dir,
                dataset=args.dataset,
                subset=args.subset,
                seed=seed,
                k=k,
                val_size=args.val_size,
                label_column=args.label_column,
                stratify=use_stratify,
                split_sizes=split_sizes,
            )

    print("[done]")


if __name__ == "__main__":
    main()
