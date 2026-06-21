"""Focal Loss for token classification."""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t).

    When gamma=0 and alpha=None, matches standard CrossEntropyLoss
    (with ignore_index) exactly in reduction='mean'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction
        if alpha is not None and not torch.is_tensor(alpha):
            alpha = torch.tensor(alpha, dtype=torch.float)
        self.register_buffer("alpha", alpha, persistent=False) if alpha is not None else setattr(self, "alpha", None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (..., C), targets: (...)
        logits = logits.reshape(-1, logits.size(-1))
        targets = targets.reshape(-1)
        mask = targets != self.ignore_index
        if mask.sum() == 0:
            return logits.sum() * 0.0
        logits = logits[mask]
        targets = targets[mask]

        logp = F.log_softmax(logits, dim=-1)
        logp_t = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t

        if self.alpha is not None:
            a = self.alpha.to(logits.device)[targets]
            loss = a * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
