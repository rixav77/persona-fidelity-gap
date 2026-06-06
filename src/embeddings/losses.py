"""
Loss functions for pairwise preference learning.
Adapted from PAL (ICLR 2025) loss_function.py.

All losses take (score_preferred, score_non_preferred) and return a scalar.
Pairs are canonicalized: item_a is always the preferred item.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BPRLoss(nn.Module):
    """Bayesian Personalized Ranking: -log(sigma(s_pos - s_neg))."""

    def forward(self, s_pos: torch.Tensor, s_neg: torch.Tensor) -> torch.Tensor:
        return -F.logsigmoid(s_pos - s_neg).mean()


class HingeLoss(nn.Module):
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, s_pos: torch.Tensor, s_neg: torch.Tensor) -> torch.Tensor:
        return F.relu(self.margin - (s_pos - s_neg)).mean()


class SmoothHingeLoss(nn.Module):
    """Quadratically smoothed hinge from PAL codebase."""

    def __init__(self, margin: float = 1.0, gamma: float = 5.0):
        super().__init__()
        self.margin = margin
        self.gamma = gamma

    def forward(self, s_pos: torch.Tensor, s_neg: torch.Tensor) -> torch.Tensor:
        diff = s_pos - s_neg
        ty = diff  # targets are implicitly +1 (canonicalized pairs)
        mask_smooth = ty >= (self.margin - self.gamma)
        loss_smooth = 0.5 / self.gamma * torch.clamp(self.margin - ty, min=0) ** 2
        loss_linear = self.margin - 0.5 * self.gamma - ty
        loss = torch.where(mask_smooth, loss_smooth, loss_linear)
        return loss.mean()


class PairwiseCELoss(nn.Module):
    """Cross-entropy over [s_pos, s_neg] logits. Target is always class 0."""

    def forward(self, s_pos: torch.Tensor, s_neg: torch.Tensor) -> torch.Tensor:
        logits = torch.stack([s_pos, s_neg], dim=-1)  # (bs, 2)
        targets = torch.zeros(len(logits), dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, targets)


def get_loss_fn(loss_type: str, **kwargs) -> nn.Module:
    if loss_type == "bpr":
        return BPRLoss()
    elif loss_type == "hinge":
        return HingeLoss(margin=kwargs.get("margin", 1.0))
    elif loss_type == "smooth_hinge":
        return SmoothHingeLoss(
            margin=kwargs.get("margin", 1.0),
            gamma=kwargs.get("gamma", 5.0),
        )
    elif loss_type == "ce":
        return PairwiseCELoss()
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
