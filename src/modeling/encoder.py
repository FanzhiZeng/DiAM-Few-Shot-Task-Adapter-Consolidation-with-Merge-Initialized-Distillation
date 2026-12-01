"""EncoderClassifier: an encoder (BERT, RoBERTa) + adapter slots + one MLP head per task,
reading the first token ([CLS], or RoBERTa's <s>)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from transformers import AutoModel

from src.common.params import ParamSet
from src.common.setup import Setup
from src.constants import NUM_LABELS
from src.modeling.heads import ClassificationHead
from src.modeling.peft import Slots
from src.modeling.prediction import Prediction

#: Batch keys the encoder reads, those the tokenizer gives (RoBERTa's gives no
#: token_type_ids); the rest (labels, task_ids) are routing and targets.
ENCODER_INPUTS = ("input_ids", "attention_mask", "token_type_ids")


class EncoderClassifier(nn.Module):
    """The encoder runs once per batch; each task's rows then go through its own head."""

    def __init__(self, setup: Setup, device: torch.device, head_dropout: float = 0.1) -> None:
        super().__init__()
        self.tasks = setup.tasks
        self.device = device
        self.backbone = AutoModel.from_pretrained(setup.backbone, add_pooling_layer=False)
        self.slots = Slots(self.backbone, setup.peft, device)
        hidden = self.backbone.config.hidden_size
        self.heads = nn.ModuleDict({
            t: ClassificationHead(hidden, NUM_LABELS[t], head_dropout) for t in self.tasks})
        self.to(device)

    def load_expert(self, slot: str, adapter: ParamSet, task: str,
                    head: dict[str, Tensor]) -> None:
        """Put an expert's adapter in ``slot`` (added if missing) and its head on ``task``."""
        if slot not in self.slots.names:
            self.slots.add(slot)
        self.slots.set(slot, adapter)
        self.heads[task].load_state_dict(head)

    def fresh_heads(self, seed: int) -> None:
        """New task heads, initialised as BERT and RoBERTa initialise a linear layer (normal
        with the backbone's initializer_range, zero bias), from ``seed``."""
        g = torch.Generator(self.device).manual_seed(seed)
        std = self.backbone.config.initializer_range
        with torch.no_grad():
            for t in self.tasks:
                for m in self.heads[t].modules():
                    if isinstance(m, nn.Linear):
                        m.weight.normal_(0.0, std, generator=g)
                        m.bias.zero_()

    def encode(self, batch: dict[str, Tensor]) -> Tensor:
        """(B, D): the last layer at the first token under the active slot."""
        inputs = {k: batch[k].to(self.device) for k in ENCODER_INPUTS if k in batch}
        return self.backbone(**inputs).last_hidden_state[:, 0]

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Prediction]:
        cls = self.encode(batch)
        task_ids = batch["task_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        out = {}
        for i, task in enumerate(self.tasks):
            rows = torch.nonzero(task_ids == i).squeeze(1)
            if rows.numel() == 0:
                continue
            out[task] = Prediction(self.heads[task](cls[rows]), labels[rows], rows, cls[rows])
        return out
