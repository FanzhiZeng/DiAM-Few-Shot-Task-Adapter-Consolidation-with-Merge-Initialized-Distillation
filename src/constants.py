"""Constants of the protocol (docs/protocol.md). Changing one changes every experiment."""

from __future__ import annotations

#: The 7 GLUE tasks, in canonical (alphabetical) order.
TASKS: tuple[str, ...] = ("cola", "mnli", "mrpc", "qnli", "qqp", "rte", "sst2")

#: (text_a, text_b) column names; text_b is None for single-sentence tasks.
TASK_FIELDS: dict[str, tuple[str, str | None]] = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
}

#: How tables write each task.
TASK_DISPLAY: dict[str, str] = {
    "cola": "CoLA", "mnli": "MNLI", "mrpc": "MRPC", "qnli": "QNLI", "qqp": "QQP",
    "rte": "RTE", "sst2": "SST-2",
}

NUM_LABELS: dict[str, int] = {
    "cola": 2, "mnli": 3, "mrpc": 2, "qnli": 2, "qqp": 2, "rte": 2, "sst2": 2,
}

#: The metric every table reports per task (protocol 6).
MAIN_METRIC: dict[str, str] = {
    "cola": "matthews_correlation",
    "mnli": "accuracy",
    "mrpc": "combined_score",   # (accuracy + binary F1) / 2
    "qnli": "accuracy",
    "qqp": "combined_score",
    "rte": "accuracy",
    "sst2": "accuracy",
}

#: Three end-to-end replicates; one seed drives a whole replicate (protocol 6).
SEEDS: tuple[int, ...] = (42, 3407, 100)

#: Splits stored once per task under dataset/share/ (protocol 5). ``test_mini`` never
#: reaches the paper.
SHARED_SPLITS: tuple[str, ...] = ("test", "test_mismatched", "test_mini")

#: The epochs each expert was trained for on its task's full split. MTL Expert puts each
#: task's examples this many times in its one pass, so every task gets the exposure its
#: expert got.
EXPERT_EPOCHS: dict[str, int] = {
    "cola": 10, "mnli": 3, "mrpc": 10, "qnli": 4, "qqp": 3, "rte": 10, "sst2": 4,
}

#: Tokenisation and inference, as the experts were trained and scored.
MAX_LENGTH = 256
EVAL_BATCH_SIZE = 64
