"""Generic transformer + softmax head token classifier."""
from typing import Optional
import os
import torch
import torch.nn as nn
import transformers
from transformers import AutoConfig, AutoModel

from models.losses import FocalLoss
from models.serialization import SafeStateDictMixin


def _load_backbone(backbone: str):
    if os.path.isdir(backbone) and os.path.exists(os.path.join(backbone, "config.json")):
        config = AutoConfig.from_pretrained(backbone, local_files_only=True)
        return AutoModel.from_config(config)
    dtype_arg = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
    return AutoModel.from_pretrained(backbone, **{dtype_arg: torch.float32})


class TokenClassifier(SafeStateDictMixin, nn.Module):
    """Backbone + dropout + linear head. HF-Trainer compatible forward()."""

    def __init__(
        self,
        backbone: str,
        num_labels: int,
        dropout: float = 0.1,
        loss_type: str = "ce",
        focal_gamma: float = 2.0,
        focal_alpha: Optional[list] = None,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.num_labels = num_labels
        self.encoder = _load_backbone(backbone)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, num_labels)

        if loss_type == "focal":
            alpha = torch.tensor(focal_alpha, dtype=torch.float) if focal_alpha is not None else None
            self.loss_fn = FocalLoss(gamma=focal_gamma, alpha=alpha, ignore_index=-100)
        else:
            self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        enc_kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        outputs = self.encoder(**enc_kwargs)
        hidden = outputs.last_hidden_state
        hidden = self.dropout(hidden)
        logits = self.classifier(hidden)
        loss = None
        if labels is not None:
            if isinstance(self.loss_fn, nn.CrossEntropyLoss):
                loss = self.loss_fn(logits.reshape(-1, self.num_labels), labels.reshape(-1))
            else:
                loss = self.loss_fn(logits, labels)
        return {"loss": loss, "logits": logits}

    def save_pretrained(self, save_directory: str):
        import os, json, torch as _t
        os.makedirs(save_directory, exist_ok=True)
        _t.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        with open(os.path.join(save_directory, "head_config.json"), "w") as f:
            json.dump({
                "backbone": self.backbone_name,
                "num_labels": self.num_labels,
                "decoder": "softmax",
            }, f)
        self.encoder.config.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, save_directory: str, **overrides):
        import os, json, torch as _t
        with open(os.path.join(save_directory, "head_config.json")) as f:
            hc = json.load(f)
        model = cls(backbone=save_directory, num_labels=hc["num_labels"], **overrides)
        model.backbone_name = hc["backbone"]
        state = _t.load(os.path.join(save_directory, "pytorch_model.bin"), map_location="cpu")
        model.load_state_dict(state)
        return model
