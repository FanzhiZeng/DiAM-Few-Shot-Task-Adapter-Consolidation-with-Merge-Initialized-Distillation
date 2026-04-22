"""DiAMTrainer: multi-teacher distillation training loop.

Overrides compute_loss to implement:
  1. Teacher forward passes (all adapters, full batch, eval mode, no_grad)
  2. Weighted fusion of teacher hidden states using precomputed confidence weights
  3. Student forward per-task (train mode) → KD loss + SFT loss
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from adapters import AdapterTrainer, AutoAdapterModel

from src.diam.loss import masked_hidden_mse
from src.diam.model import activate_student


class DiAMTrainer(AdapterTrainer):
    """AdapterTrainer subclass for DiAM multi-teacher distillation.

    Required attributes (set after construction, same pattern as MTLTrainer):
        tasks (list[str]): Ordered task names.
        confidence_weights (dict[str, torch.Tensor]):
            {task_name: Tensor(N_i, M)} of precomputed teacher weights on CPU.
        lambda_kd (float): Weight for hidden-state MSE KD loss. Set to 0 to ablate.
        lambda_sft (float): Weight for SFT cross-entropy loss. Set to 0 to ablate.
    """

    # Declared here for IDE/type-checking clarity; set externally after init.
    tasks: list[str]
    confidence_weights: dict[str, torch.Tensor]
    lambda_kd: float
    lambda_sft: float

    def compute_loss(
        self,
        model: AutoAdapterModel,
        inputs: dict,
        return_outputs: bool = False,
        **kwargs,
    ):
        # ── Step 1: Extract meta-fields from batch ────────────────────────────
        task_ids = inputs.pop("task_id")           # (B,)  LongTensor
        sample_indices = inputs.pop("sample_idx")  # (B,)  LongTensor
        labels = inputs.pop("labels")              # (B,)  LongTensor
        device = labels.device
        B = labels.shape[0]

        # ── Step 2: Teacher forward passes (eval, no_grad, full batch) ────────
        # Switch to eval so that dropout is disabled for teacher paths.
        model.eval()
        H_teachers: list[torch.Tensor] = []
        with torch.no_grad():
            for task_j in self.tasks:
                model.set_active_adapters(task_j)
                # Use any valid head (logits are discarded; only hidden_states needed).
                model.active_head = self.tasks[0]
                out = model(**inputs, output_hidden_states=True)
                # hidden_states[-1]: last transformer-layer output, shape (B, L, D)
                H_teachers.append(out.hidden_states[-1].detach())
        # Restore training mode for student forward.
        model.train()

        # ── Step 3: Weighted fusion of teacher hidden states ──────────────────
        # Build weight matrix W: (B, M) — look up per-sample precomputed weights.
        M = len(self.tasks)
        W = torch.zeros(B, M, device=device)
        for task_idx, task_name in enumerate(self.tasks):
            mask_t = task_ids == task_idx
            if not mask_t.any():
                continue
            idxs = sample_indices[mask_t]  # (n,) indices into confidence_weights[task_name]
            W[mask_t] = self.confidence_weights[task_name][idxs.cpu()].to(device)

        # H_teacher: (B, L, D) — weighted sum of teacher hidden states
        H_teacher = torch.zeros_like(H_teachers[0])
        for j, H_j in enumerate(H_teachers):
            H_teacher = H_teacher + W[:, j].view(B, 1, 1) * H_j

        # ── Step 4: Student forward per-task + loss computation ───────────────
        total_loss = torch.tensor(0.0, device=device)
        total_samples = 0

        for task_idx, task_name in enumerate(self.tasks):
            mask = task_ids == task_idx
            if not mask.any():
                continue

            n = int(mask.sum().item())
            task_inputs = {k: v[mask] for k, v in inputs.items()}
            task_labels = labels[mask]

            activate_student(model, task_name)
            out = model(**task_inputs, output_hidden_states=True)
            H_student_i = out.hidden_states[-1]  # (n, L, D)

            # KD loss: masked MSE over non-padding token positions
            l_kd = masked_hidden_mse(
                H_teacher[mask], H_student_i, task_inputs["attention_mask"]
            )

            # SFT loss: CE using frozen expert head on student representations
            l_sft = F.cross_entropy(out.logits, task_labels)

            total_loss = total_loss + (self.lambda_kd * l_kd + self.lambda_sft * l_sft) * n
            total_samples += n

        loss = total_loss / total_samples
        return (loss, None) if return_outputs else loss
