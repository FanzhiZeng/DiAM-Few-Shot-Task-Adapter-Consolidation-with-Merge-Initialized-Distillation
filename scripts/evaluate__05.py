#!/usr/bin/env python3
"""Unified evaluation script for adapter checkpoints on GLUE tasks.

Works for any method: expert / simple_avg / dare / ties / mtl / diam / etc.

Examples:
    # Evaluate expert adapter
    uv run python scripts/evaluate__05.py \\
        --adapter-path outputs/experts/sst2/seed42/adapter \\
        --task sst2 --method expert --exp-id seed42

    # Evaluate MNLI mismatched split
    uv run python scripts/evaluate__05.py \\
        --adapter-path outputs/experts/mnli/seed42/adapter \\
        --task mnli --method expert --exp-id seed42 --split test_mismatched

    # Evaluate merged adapter with explicit head
    uv run python scripts/evaluate__05.py \\
        --adapter-path outputs/merged/dare/adapter \\
        --head-path outputs/experts/sst2/seed42/head \\
        --task sst2 --method dare --exp-id seed42_drop0.5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from adapters import AutoAdapterModel
from datasets import Dataset, load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import TASK_MAIN_METRIC, compute_metrics

TASK_FIELDS: dict[str, tuple[str, str | None]] = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an adapter checkpoint on a GLUE task.",
    )
    parser.add_argument("--adapter-path", type=Path, required=True,
                        help="Path to adapter directory saved by save_adapter().")
    parser.add_argument("--task", choices=sorted(TASK_FIELDS.keys()), required=True)
    parser.add_argument("--method", required=True,
                        help="Method name, e.g. expert / dare / ties / diam.")
    parser.add_argument("--exp-id", required=True,
                        help="Experiment identifier, e.g. seed42 / seed42_k50_drop0.5.")
    parser.add_argument("--head-path", type=Path, default=None,
                        help="Path to head directory. Required when the adapter was saved "
                             "without a head (e.g. merged adapters).")
    parser.add_argument("--split", default="test",
                        help="Dataset split to evaluate. Default: test. "
                             "Use 'test_mismatched' for MNLI mismatched.")
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=64)
    return parser.parse_args()


def load_split(
    processed_root: Path, task: str, data_seed: int, k: int, split: str
) -> Dataset:
    data_dir = processed_root / f"{task}_seed{data_seed}_k{k}"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {data_dir}\n"
            "Run preprocess_dataset__02.py first."
        )
    dataset_dict = load_from_disk(str(data_dir))
    if split not in dataset_dict:
        raise ValueError(
            f"Split '{split}' not found in {data_dir}. "
            f"Available splits: {list(dataset_dict.keys())}"
        )
    return dataset_dict[split]


def tokenize_dataset(
    dataset: Dataset, task: str, tokenizer: AutoTokenizer, max_length: int
) -> Dataset:
    text_a, text_b = TASK_FIELDS[task]

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        encoded = tokenizer(
            batch[text_a],
            batch[text_b] if text_b is not None else None,
            truncation=True,
            max_length=max_length,
        )
        encoded["labels"] = batch["label"]
        return encoded

    return dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {task}",
    )


def load_model(
    model_name: str,
    adapter_path: Path,
    head_path: Path | None,
    task: str,
) -> AutoAdapterModel:
    model = AutoAdapterModel.from_pretrained(model_name)

    # Load adapter. If the adapter was saved with with_head=True, the head
    # config and weights are also inside adapter_path and will be loaded too.
    adapter_name = model.load_adapter(str(adapter_path))

    # If head is not bundled with the adapter, load it from an explicit path.
    if head_path is not None:
        model.load_head(str(head_path))
    elif not (adapter_path / "head_config.json").exists():
        raise FileNotFoundError(
            f"No head found inside {adapter_path} and --head-path was not provided.\n"
            "Pass --head-path to specify the task head separately."
        )

    model.set_active_adapters(adapter_name)
    model.active_head = task
    return model


def run_inference(
    model: AutoAdapterModel,
    tokenized_dataset: Dataset,
    tokenizer: AutoTokenizer,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    model.to(device)

    format_cols = [
        c for c in ["input_ids", "attention_mask", "token_type_ids", "labels"]
        if c in tokenized_dataset.column_names
    ]
    tokenized_dataset.set_format(type="torch", columns=format_cols)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    loader = DataLoader(tokenized_dataset, batch_size=batch_size, collate_fn=collator)

    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").numpy()
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels)

    return np.concatenate(all_preds), np.concatenate(all_labels)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    return value


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Data ──────────────────────────────────────────────────────────────────
    dataset = load_split(args.processed_root, args.task, args.data_seed, args.k, args.split)

    # Prefer tokenizer saved alongside the adapter; fall back to model_name.
    tokenizer_path = args.adapter_path.parent / "tokenizer"
    if tokenizer_path.exists():
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    tokenized = tokenize_dataset(dataset, args.task, tokenizer, args.max_length)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = load_model(args.model_name, args.adapter_path, args.head_path, args.task)

    # ── Inference ─────────────────────────────────────────────────────────────
    preds, labels = run_inference(
        model, tokenized, tokenizer, args.per_device_eval_batch_size, device
    )

    # ── Metrics ───────────────────────────────────────────────────────────────
    metrics = compute_metrics(args.task, preds, labels)
    main_metric = TASK_MAIN_METRIC[args.task]

    # ── Save ──────────────────────────────────────────────────────────────────
    output_dir = args.output_root / args.method / args.task / args.exp_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use split-aware filenames so test and test_mismatched don't overwrite each other.
    suffix = "" if args.split == "test" else f"_{args.split}"
    metrics_file = output_dir / f"metrics{suffix}.json"
    predictions_file = output_dir / f"predictions{suffix}.json"

    predictions = [
        {"index": int(i), "prediction": int(p), "label": int(l)}
        for i, (p, l) in enumerate(zip(preds, labels))
    ]
    predictions_file.write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    metrics_record = {
        "method": args.method,
        "task": args.task,
        "exp_id": args.exp_id,
        "split": args.split,
        "data_seed": args.data_seed,
        "k": args.k,
        "adapter_path": str(args.adapter_path),
        "head_path": str(args.head_path) if args.head_path else str(args.adapter_path),
        "num_samples": int(len(preds)),
        "metrics": to_jsonable(metrics),
        "main_metric": main_metric,
        "main_metric_value": to_jsonable(metrics[main_metric]),
    }
    metrics_file.write_text(
        json.dumps(metrics_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(metrics_record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
