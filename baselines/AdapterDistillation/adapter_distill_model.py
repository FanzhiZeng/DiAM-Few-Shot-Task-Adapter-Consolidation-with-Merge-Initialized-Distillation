"""Model construction for AdapterDistillation baseline.

Adapter layout in the single AutoAdapterModel instance:
  - <task> (×7)      : frozen expert adapters + expert heads
  - stage1_teacher   : frozen copy of the stage-1 (MTL) adapter, used as the
                       8th teacher in Stage 2 distillation
  - student_ad       : trainable student adapter, initialised from stage-1 weights

FusionModule is a separate nn.Module (not inside AutoAdapterModel) that learns
context-dependent attention weights over the N teacher CLS representations.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from adapters import AutoAdapterModel


class FusionModule(nn.Module):
    """Context-dependent attention fusion over N teacher [CLS] hidden states.

    The query is derived from the student's current [CLS] representation;
    keys and values come from the (frozen) teacher [CLS] representations.
    Output is a fused teacher target that the student adapter is trained to
    match via MSE distillation loss.

    Args:
        d_h: Hidden dimension of the backbone (768 for bert-base-uncased).
        d_k: Projection dimension for query / key attention (bottleneck).
    """

    def __init__(self, d_h: int = 768, d_k: int = 64) -> None:
        super().__init__()
        self.scale = d_k ** -0.5
        self.W_q = nn.Linear(d_h, d_k, bias=False)
        self.W_k = nn.Linear(d_h, d_k, bias=False)
        self.W_v = nn.Linear(d_h, d_h, bias=False)

    def forward(
        self,
        student_cls: torch.Tensor,        # (B, d_h)
        teacher_cls_stack: torch.Tensor,  # (B, N, d_h)  — already detached
    ) -> torch.Tensor:                    # (B, d_h)
        q = self.W_q(student_cls).unsqueeze(1)           # (B, 1, d_k)
        k = self.W_k(teacher_cls_stack)                   # (B, N, d_k)
        v = self.W_v(teacher_cls_stack)                   # (B, N, d_h)
        attn = torch.softmax(
            q @ k.transpose(-1, -2) * self.scale, dim=-1
        )                                                  # (B, 1, N)
        return (attn @ v).squeeze(1)                       # (B, d_h)


def build_model(
    model_name: str,
    tasks: list[str],
    expert_root: Path,
    expert_seed: int,
    adapter_config: str,
    stage1_adapter_path: Path,
    fusion_d_k: int = 64,
) -> tuple[AutoAdapterModel, FusionModule]:
    """Build the Stage-2 AdapterDistillation model.

    Loads expert adapters/heads (frozen), the stage-1 adapter twice—once as a
    frozen teacher slot ("stage1_teacher") and once as the trainable student
    slot ("student_ad") with the same initial weights—and constructs the
    FusionModule.

    Args:
        model_name: HuggingFace model id, e.g. "bert-base-uncased".
        tasks: Ordered GLUE task names.
        expert_root: Root directory for expert checkpoints.
        expert_seed: Seed used when training expert adapters.
        adapter_config: Adapter architecture string, e.g. "seq_bn".
        stage1_adapter_path: Path to a saved adapter directory produced by
            Stage 1 (i.e. an MTL run), e.g. outputs/mtl/seed42_k50/adapter.
        fusion_d_k: Bottleneck dimension for Q/K in the FusionModule.

    Returns:
        (model, fusion_module): AutoAdapterModel with only student_ad
        trainable, and the separate FusionModule (on CPU, trainable).
    """
    model = AutoAdapterModel.from_pretrained(model_name)

    # ── Expert adapters + heads (frozen) ──────────────────────────────────────
    for task in tasks:
        path = expert_root / task / f"seed{expert_seed}" / "adapter"
        model.load_adapter(str(path))
        model.load_head(str(path))

    for name, param in model.named_parameters():
        if any(f".{task}." in name for task in tasks):
            param.requires_grad_(False)
    for head in model.heads.values():
        for p in head.parameters():
            p.requires_grad_(False)

    # ── Stage-1 adapter as frozen teacher ─────────────────────────────────────
    model.load_adapter(str(stage1_adapter_path), load_as="stage1_teacher")
    for name, param in model.named_parameters():
        if ".stage1_teacher." in name:
            param.requires_grad_(False)

    # ── Stage-1 adapter as trainable student (same initial weights) ───────────
    model.load_adapter(str(stage1_adapter_path), load_as="student_ad")
    model.train_adapter("student_ad")
    # train_adapter may leave heads partially trainable; re-freeze explicitly.
    for head in model.heads.values():
        for p in head.parameters():
            p.requires_grad_(False)
    model.set_active_adapters("student_ad")

    # ── Fusion module (separate nn.Module, on CPU) ────────────────────────────
    d_h: int = model.config.hidden_size
    fusion_module = FusionModule(d_h=d_h, d_k=fusion_d_k)

    return model, fusion_module
