"""Distillation loss functions for DiAM."""

from __future__ import annotations

import torch


def masked_hidden_mse(
    teacher_hidden: torch.Tensor,
    student_hidden: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE loss over non-padding token positions.

    Computes the mean squared error between teacher and student last-layer
    hidden states, averaged over non-padding token positions AND the hidden
    dimension D.  Dividing by D makes L_KD dimensionless (per-token per-dim
    MSE), which keeps it naturally balanced with the CE-based L_SFT term and
    avoids the need for a large lambda_sft to compensate for scale difference.

    Args:
        teacher_hidden: Fused teacher hidden states, shape (B, L, D).
        student_hidden: Student hidden states, shape (B, L, D).
        attention_mask: Binary mask, shape (B, L). 1 for real tokens, 0 for padding.

    Returns:
        Scalar MSE loss averaged over all non-padding token positions and D.
    """
    # (B, L, D) → element-wise squared diff
    diff_sq = (teacher_hidden - student_hidden) ** 2  # (B, L, D)

    # Mask out padding positions: expand mask to (B, L, 1) for broadcasting
    mask = attention_mask.unsqueeze(-1).float()  # (B, L, 1)

    # Mean over non-padding tokens AND hidden dimension D
    D = teacher_hidden.shape[-1]
    loss = (diff_sq * mask).sum() / (mask.sum().clamp(min=1.0) * D)
    return loss
