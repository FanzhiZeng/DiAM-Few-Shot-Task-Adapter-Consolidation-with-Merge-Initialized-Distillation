"""Offline confidence weight precomputation for DiAM.

For each training sample (x, y) from task i, computes the log-probability
of the true label under every teacher adapter j (using adapter j + head i),
then normalises via softmax to produce per-sample teacher weights.

These weights are computed once before training and stored in memory
(and optionally on disk), so that training only needs a table lookup.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from adapters import AutoAdapterModel
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding


def precompute_confidence_weights(
    model: AutoAdapterModel,
    tasks: list[str],
    train_datasets_per_task: dict[str, Dataset],
    temperature: float,
    per_device_eval_batch_size: int,
    tokenizer: AutoTokenizer,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Compute per-sample teacher confidence weights for all tasks.

    For task i and teacher j:
        s_j^(i)(x, y) = log p_{BERT + A_j + C_i}(y | x)

    Weights are normalised:
        w_j^(i)(x, y) = softmax(s^(i)(x, y) / temperature)_j

    Args:
        model: AutoAdapterModel with all expert adapters and heads loaded.
        tasks: Ordered list of task names (defines teacher index j).
        train_datasets_per_task: {task: tokenized train Dataset}.
            Sample order must match sample_idx (i.e. no pre-shuffle).
        temperature: Softmax temperature τ for weight sharpness.
        per_device_eval_batch_size: Batch size for inference.
        tokenizer: Tokenizer for DataCollatorWithPadding.
        device: Target device for inference.

    Returns:
        confidence_weights: {task_i: Tensor(N_i, M)} of normalised weights,
            stored on CPU. confidence_weights[task][i] gives the M-dim weight
            vector for the i-th training sample of that task.
    """
    model.eval()
    confidence_weights: dict[str, torch.Tensor] = {}

    for task_i in tasks:
        dataset = train_datasets_per_task[task_i]
        N_i = len(dataset)

        # Build a DataLoader with only the model input fields + labels.
        keep = [c for c in ["input_ids", "attention_mask", "token_type_ids", "labels"]
                if c in dataset.column_names]
        ds_eval = dataset.remove_columns(
            [c for c in dataset.column_names if c not in keep]
        )
        ds_eval = ds_eval.with_format(type="torch", columns=keep)

        loader = DataLoader(
            ds_eval,
            batch_size=per_device_eval_batch_size,
            shuffle=False,  # must preserve sample_idx order
            collate_fn=DataCollatorWithPadding(tokenizer=tokenizer),
        )

        all_scores: list[torch.Tensor] = []

        for batch in loader:
            labels = batch.pop("labels").to(device)  # (b,)
            batch = {k: v.to(device) for k, v in batch.items()}
            b = labels.shape[0]

            batch_scores = torch.zeros(b, len(tasks), device=device)

            for j, task_j in enumerate(tasks):
                # Teacher j uses adapter task_j + head task_i
                model.set_active_adapters(task_j)
                model.active_head = task_i
                with torch.no_grad():
                    out = model(**batch)
                log_p = F.log_softmax(out.logits, dim=-1)  # (b, n_classes)
                # Score = log P(y | x; BERT + A_j + C_i)
                batch_scores[:, j] = log_p.gather(
                    1, labels.unsqueeze(1)
                ).squeeze(1)

            all_scores.append(batch_scores.cpu())

        scores = torch.cat(all_scores, dim=0)  # (N_i, M)
        assert scores.shape[0] == N_i, (
            f"Score count mismatch for task {task_i}: "
            f"expected {N_i}, got {scores.shape[0]}"
        )

        weights = F.softmax(scores / temperature, dim=-1)  # (N_i, M)
        confidence_weights[task_i] = weights

        print(
            f"  [{task_i}] confidence weights computed: "
            f"shape={tuple(weights.shape)}, "
            f"mean_max={weights.max(dim=1).values.mean():.3f}"
        )

    model.train()
    return confidence_weights
