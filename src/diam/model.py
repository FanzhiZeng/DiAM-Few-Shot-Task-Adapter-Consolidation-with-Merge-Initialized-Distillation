"""Model construction and adapter/head routing helpers for DiAM.

The DiAM model contains a single AutoAdapterModel instance with:
  - 7 frozen expert adapters (one per GLUE task, named by task name)
  - 7 frozen expert classification heads (one per GLUE task)
  - 1 trainable student adapter ("student"), initialised from DARE-TIES merge

Routing helpers activate_teacher / activate_student encapsulate all
adapter-switching logic so that no ad-hoc calls appear in training code.
"""

from __future__ import annotations

from pathlib import Path

import torch
from adapters import AutoAdapterModel


# ── Routing helpers ───────────────────────────────────────────────────────────

def activate_teacher(model: AutoAdapterModel, teacher_task: str, target_head: str) -> None:
    """Activate a teacher adapter and the specified classification head.

    Args:
        teacher_task: Name of the expert adapter to activate (e.g. "cola").
        target_head: Name of the classification head to activate (e.g. "mnli").
            This is the head of the *target task*, used for confidence scoring.
    """
    model.set_active_adapters(teacher_task)
    model.active_head = target_head


def activate_student(model: AutoAdapterModel, task: str) -> None:
    """Activate the student adapter and the specified task head."""
    model.set_active_adapters("student")
    model.active_head = task


# ── Model builder ─────────────────────────────────────────────────────────────

def build_model(
    model_name: str,
    tasks: list[str],
    expert_root: Path,
    expert_seed: int,
    adapter_config: str,
    merged_student_state: dict[str, torch.Tensor] | None,
) -> AutoAdapterModel:
    """Build the DiAM model with all expert adapters, heads, and student adapter.

    Args:
        model_name: HuggingFace model identifier (e.g. "bert-base-uncased").
        tasks: Ordered list of GLUE task names.
        expert_root: Root directory for expert checkpoints.
        expert_seed: Seed used when training experts.
        adapter_config: Adapter architecture string (e.g. "seq_bn").
        merged_student_state: Merged state dict (placeholder-normalised keys,
            i.e. containing ".__adapter__.") to initialise the student adapter.
            Pass None to keep the student adapter's default random initialisation.

    Returns:
        Configured AutoAdapterModel with only student adapter trainable.
    """
    model = AutoAdapterModel.from_pretrained(model_name)

    # ── Load expert adapters and classification heads, then freeze ────────────
    for task in tasks:
        adapter_path = expert_root / task / f"seed{expert_seed}" / "adapter"

        # load_adapter reads adapter_config.json + pytorch_adapter.bin and
        # registers the adapter under its saved name (i.e. the task name).
        model.load_adapter(str(adapter_path))

        # load_head reads pytorch_model_head.bin from the same directory.
        model.load_head(str(adapter_path))

    # Freeze all expert adapter parameters
    for name, param in model.named_parameters():
        if any(f".{task}." in name for task in tasks):
            param.requires_grad_(False)

    # Freeze all classification heads (expert heads only; no student head)
    for head in model.heads.values():
        for param in head.parameters():
            param.requires_grad_(False)

    # ── Add and initialise student adapter ────────────────────────────────────
    model.add_adapter("student", config=adapter_config)

    if merged_student_state is not None:
        # Inject merged weights: replace placeholder with "student"
        student_state = {
            k.replace(".__adapter__.", ".student."): v
            for k, v in merged_student_state.items()
        }
        missing, unexpected = model.load_state_dict(student_state, strict=False)
        if unexpected:
            raise RuntimeError(
                f"Unexpected keys when loading student adapter weights:\n{unexpected}"
            )
        # Verify that every student adapter slot in the model was covered.
        # Any uncovered slot would silently keep its random initialisation from
        # add_adapter(), invalidating the initialisation scheme.
        model_student_keys = {k for k in model.state_dict() if ".student." in k}
        uncovered = model_student_keys - set(student_state.keys())
        if uncovered:
            raise RuntimeError(
                f"Init incomplete: {len(uncovered)} student adapter keys "
                f"were not loaded (retained random init).\n"
                f"First few: {sorted(uncovered)[:5]}"
            )
    # else: random init — keep add_adapter() default weights as-is

    # Mark only student adapter as trainable; freeze everything else.
    # train_adapter() freezes backbone + all other adapters automatically.
    model.train_adapter("student")

    # Re-freeze heads explicitly: train_adapter may not exclude them.
    for head in model.heads.values():
        for param in head.parameters():
            param.requires_grad_(False)

    # Ensure student is the active adapter at the start of training.
    model.set_active_adapters("student")

    return model
