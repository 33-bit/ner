"""Transformer + linear emissions + CRF token classifier."""
from typing import Optional
import torch
import torch.nn as nn
from torchcrf import CRF

from models.serialization import SafeStateDictMixin
from models.token_classifier import _load_backbone


class CRFTokenClassifier(SafeStateDictMixin, nn.Module):
    """Training: CRF NLL. Inference: Viterbi decode.

    forward() returns {"loss", "logits"} where logits are padded decoded
    label ids (int tensor), not raw scores. `preprocess_logits_for_metrics`
    in the trainer must handle this.
    """

    def __init__(self, backbone: str, num_labels: int, dropout: float = 0.1, **_):
        super().__init__()
        self.backbone_name = backbone
        self.num_labels = num_labels
        self.encoder = _load_backbone(backbone)
        hidden = self.encoder.config.hidden_size if hasattr(self.encoder.config, "hidden_size") \
            else self.encoder.config.d_model
        self.dropout = nn.Dropout(dropout)
        self.emissions = nn.Linear(hidden, num_labels)
        self.crf = CRF(num_labels, batch_first=True)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.dropout(outputs.last_hidden_state)
        emissions = self.emissions(hidden)  # (B, T, C)

        if attention_mask is None:
            attention_mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)
        crf_mask = attention_mask.bool()
        # First timestep must be True for torchcrf; it already is (CLS / first token).

        loss = None
        if labels is not None:
            # CRF cannot handle -100; replace with 0 and rely on mask to exclude them.
            # But the mask above covers only padding — continuation-subword positions
            # (label=-100, mask=1) still need to contribute nothing. Build a stricter mask.
            valid = (labels != -100) & crf_mask
            # Ensure first timestep per row is valid for CRF: shift labels so CLS (label=-100)
            # is also masked. torchcrf requires mask[:, 0] = True, so we build a contiguous
            # prefix-valid mask by including CLS but with label 0 (O) — it does not affect
            # gradient much and keeps shapes consistent.
            safe_labels = labels.clone()
            safe_labels[safe_labels == -100] = 0
            # Force mask[:, 0] = True
            mask_for_crf = valid.clone()
            mask_for_crf[:, 0] = True
            safe_labels[:, 0] = torch.where(valid[:, 0], safe_labels[:, 0], torch.zeros_like(safe_labels[:, 0]))
            loss = -self.crf(emissions, safe_labels, mask=mask_for_crf, reduction="mean")

        # Decode. Force mask[:, 0] = True so CRF accepts it.
        decode_mask = crf_mask.clone()
        decode_mask[:, 0] = True
        decoded = self.crf.decode(emissions, mask=decode_mask)  # list of variable-length lists

        # Pad to fixed (B, T) int tensor — use -100 as pad (metrics will ignore).
        B, T = emissions.shape[:2]
        padded = torch.full((B, T), -100, dtype=torch.long, device=emissions.device)
        for i, seq in enumerate(decoded):
            L = min(len(seq), T)
            padded[i, :L] = torch.tensor(seq[:L], dtype=torch.long, device=emissions.device)

        return {"loss": loss, "logits": padded}

    def save_pretrained(self, save_directory: str):
        import os, json, torch as _t
        os.makedirs(save_directory, exist_ok=True)
        _t.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        with open(os.path.join(save_directory, "head_config.json"), "w") as f:
            json.dump({
                "backbone": self.backbone_name,
                "num_labels": self.num_labels,
                "decoder": "crf",
            }, f)
        self.encoder.config.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, save_directory: str, **overrides):
        import os, json, torch as _t
        with open(os.path.join(save_directory, "head_config.json")) as f:
            hc = json.load(f)
        model = cls(backbone=save_directory, num_labels=hc["num_labels"])
        model.backbone_name = hc["backbone"]
        state = _t.load(os.path.join(save_directory, "pytorch_model.bin"), map_location="cpu")
        model.load_state_dict(state)
        return model
