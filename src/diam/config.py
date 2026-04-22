"""DiAM configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


TASKS_DEFAULT = ["cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2"]


@dataclass
class DiAMConfig:
    # ── Experiment identity ────────────────────────────────────────────────
    exp_id: str = "seed42_k50"

    # ── Paths ──────────────────────────────────────────────────────────────
    expert_root: Path = Path("outputs/experts")
    processed_root: Path = Path("data/processed")
    output_root: Path = Path("outputs/diam")

    # ── Tasks ──────────────────────────────────────────────────────────────
    tasks: list[str] = field(default_factory=lambda: list(TASKS_DEFAULT))

    # ── Model ──────────────────────────────────────────────────────────────
    model_name: str = "bert-base-uncased"
    adapter_config: str = "seq_bn"

    # ── Seeds ──────────────────────────────────────────────────────────────
    expert_seed: int = 42
    data_seed: int = 42
    seed: int = 42

    # ── Data ───────────────────────────────────────────────────────────────
    k: int = 50
    max_length: int = 256

    # ── 初始化方法 ─────────────────────────────────────────────────────────
    # "dare_ties" | "mdre" | "random"
    # ablations: "mdre_no_magnitude_drop" | "mdre_no_rescale" | "mdre_no_elect"
    init_method: str = "mdre"

    # ── DiAM-specific hyperparams ──────────────────────────────────────────
    dare_drop_rate: float = 0.9
    ties_density: float = 0.2
    temperature: float = 1.0
    lambda_kd: float = 1.0        # weight for hidden-state MSE KD loss
    lambda_sft: float = 1.0       # weight for SFT cross-entropy loss
    # "confidence" | "uniform" | "top1"
    teacher_weight_mode: str = "confidence"

    # ── MDRE hyperparams (only used when init_method="mdre") ───────────────
    mdre_base_drop_rate: float = 0.3    # ΔP
    mdre_epsilon: float = 0.15          # ε, must satisfy ΔP ± ε ∈ [0, 1)

    # ── Training ───────────────────────────────────────────────────────────
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    num_train_epochs: float = 30.0
    warmup_ratio: float = 0.06
    per_device_train_batch_size: int = 32
    per_device_eval_batch_size: int = 64
    logging_steps: int = 10
    bf16: bool = False

    # ── Debug / smoke test ─────────────────────────────────────────────────
    max_steps: int = -1
