#!/usr/bin/env python3
"""Train a single-task BERT expert adapter on raw GLUE data.

Examples:
    uv run python scripts/train_expert__04.py --task sst2 --max-steps 20 --max-train-samples 256 --max-eval-samples 256
    uv run python scripts/train_expert__04.py --task mrpc --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from adapters import AdapterTrainer, AutoAdapterModel
from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoTokenizer, DataCollatorWithPadding, TrainingArguments, set_seed

TASK_FIELDS: dict[str, tuple[str, str | None]] = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
}

TASK_MAIN_METRIC: dict[str, str] = {
    "cola": "matthews_correlation",
    "mnli": "accuracy",
    "mrpc": "combined_score",
    "qnli": "accuracy",
    "qqp": "combined_score",
    "rte": "accuracy",
    "sst2": "accuracy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one BERT expert adapter on a raw GLUE task.")
    parser.add_argument("--task", choices=sorted(TASK_FIELDS.keys()), required=True)
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/nyu-mll__glue"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experts"))
    parser.add_argument("--adapter-config", default="seq_bn")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--per-device-train-batch-size", type=int, default=32)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--num-train-epochs", type=float, default=6.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--bf16", action="store_true", help="Enable bf16 mixed precision training (recommended for Ampere+ GPUs).")
    parser.add_argument("--overwrite-output-dir", action="store_true")
    return parser.parse_args()


def load_raw_task(raw_root: Path, task: str) -> DatasetDict:
    dataset_path = raw_root / task
    if not dataset_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {dataset_path}")
    dataset = load_from_disk(str(dataset_path))
    if not isinstance(dataset, DatasetDict):
        raise TypeError(f"Expected DatasetDict at {dataset_path}, got {type(dataset).__name__}")
    return dataset


def select_eval_split(raw_dataset: DatasetDict, task: str) -> Dataset:
    if task == "mnli":
        return raw_dataset["validation_matched"]
    return raw_dataset["validation"]


def maybe_truncate(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None or limit >= len(dataset):
        return dataset
    return dataset.select(range(limit))


def preprocess_dataset(
    raw_dataset: DatasetDict,
    task: str,
    tokenizer,
    max_length: int,
    max_train_samples: int | None,
    max_eval_samples: int | None,
) -> tuple[Dataset, Dataset, Dataset | None]:
    text_a, text_b = TASK_FIELDS[task]
    train_dataset = maybe_truncate(raw_dataset["train"], max_train_samples)
    eval_dataset = maybe_truncate(select_eval_split(raw_dataset, task), max_eval_samples)
    mismatched_dataset = None
    if task == "mnli":
        mismatched_dataset = maybe_truncate(raw_dataset["validation_mismatched"], max_eval_samples)

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        first = batch[text_a]
        second = batch[text_b] if text_b is not None else None
        encoded = tokenizer(first, second, truncation=True, max_length=max_length)
        encoded["labels"] = batch["label"]
        return encoded

    tokenized_train = train_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=train_dataset.column_names,
        desc=f"Tokenizing {task} train",
    )
    tokenized_eval = eval_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=eval_dataset.column_names,
        desc=f"Tokenizing {task} eval",
    )
    tokenized_mismatched = None
    if mismatched_dataset is not None:
        tokenized_mismatched = mismatched_dataset.map(
            tokenize_batch,
            batched=True,
            remove_columns=mismatched_dataset.column_names,
            desc=f"Tokenizing {task} eval_mismatched",
        )

    return tokenized_train, tokenized_eval, tokenized_mismatched


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_macro_prf(preds: np.ndarray, labels: np.ndarray, num_labels: int) -> tuple[float, float, float]:
    precisions = []
    recalls = []
    f1s = []
    for label in range(num_labels):
        tp = int(np.sum((preds == label) & (labels == label)))
        fp = int(np.sum((preds == label) & (labels != label)))
        fn = int(np.sum((preds != label) & (labels == label)))
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def compute_binary_f1(preds: np.ndarray, labels: np.ndarray, positive_label: int = 1) -> float:
    tp = int(np.sum((preds == positive_label) & (labels == positive_label)))
    fp = int(np.sum((preds == positive_label) & (labels != positive_label)))
    fn = int(np.sum((preds != positive_label) & (labels == positive_label)))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def compute_binary_mcc(preds: np.ndarray, labels: np.ndarray, positive_label: int = 1) -> float:
    tp = int(np.sum((preds == positive_label) & (labels == positive_label)))
    tn = int(np.sum((preds != positive_label) & (labels != positive_label)))
    fp = int(np.sum((preds == positive_label) & (labels != positive_label)))
    fn = int(np.sum((preds != positive_label) & (labels == positive_label)))
    numerator = tp * tn - fp * fn
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float(safe_div(numerator, denominator))


def build_metrics_fn(task: str, num_labels: int):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        labels_np = np.asarray(labels)
        preds_np = np.asarray(preds)
        accuracy = float(np.mean(preds_np == labels_np))
        precision_macro, recall_macro, f1_macro = compute_macro_prf(preds_np, labels_np, num_labels)
        metrics = {
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
        }
        if task in {"mrpc", "qqp"}:
            f1_binary = compute_binary_f1(preds_np, labels_np)
            metrics["f1"] = f1_binary
            metrics["combined_score"] = float((accuracy + f1_binary) / 2.0)
        if task == "cola":
            metrics["matthews_correlation"] = compute_binary_mcc(preds_np, labels_np)
        return metrics

    return compute_metrics


def to_jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: to_jsonable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [to_jsonable(val) for val in value]
    return value


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    raw_dataset = load_raw_task(args.raw_root, args.task)
    train_split = raw_dataset["train"]
    label_feature = train_split.features["label"]
    label_names = getattr(label_feature, "names", None)
    num_labels = len(label_names) if label_names is not None else len(set(train_split["label"]))

    run_dir = args.output_root / args.task / f"seed{args.seed}"
    trainer_dir = run_dir / "trainer"
    adapter_dir = run_dir / "adapter"
    head_dir = run_dir / "head"
    tokenizer_dir = run_dir / "tokenizer"
    run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoAdapterModel.from_pretrained(args.model_name)
    model.add_classification_head(args.task, num_labels=num_labels)
    model.add_adapter(args.task, config=args.adapter_config)
    model.train_adapter(args.task)
    model.set_active_adapters(args.task)
    model.active_head = args.task

    train_dataset, eval_dataset, mismatched_dataset = preprocess_dataset(
        raw_dataset=raw_dataset,
        task=args.task,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
    )

    training_args = TrainingArguments(
        output_dir=str(trainer_dir),
        overwrite_output_dir=args.overwrite_output_dir,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=TASK_MAIN_METRIC[args.task],
        greater_is_better=True,
        max_steps=args.max_steps,
        bf16=args.bf16,
        report_to=[],
        remove_unused_columns=False,
        seed=args.seed,
    )

    trainer = AdapterTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=build_metrics_fn(args.task, num_labels),
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)
    metrics = {
        "task": args.task,
        "seed": args.seed,
        "model_name": args.model_name,
        "train_samples": len(train_dataset),
        "eval_samples": len(eval_dataset),
        "label_names": label_names,
        "train": to_jsonable(train_result.metrics),
        "eval": to_jsonable(eval_metrics),
    }
    if mismatched_dataset is not None:
        mismatched_metrics = trainer.evaluate(eval_dataset=mismatched_dataset, metric_key_prefix="eval_mismatched")
        metrics["eval_mismatched"] = to_jsonable(mismatched_metrics)

    tokenizer.save_pretrained(tokenizer_dir)
    model.save_adapter(str(adapter_dir), args.task, with_head=True)
    model.save_head(str(head_dir), args.task)
    trainer.save_state()
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
