"""
Preference Learner combining UserLearner and ItemLearner.
Supports angle-based and distance-based scoring.

Score(u, item) = cos(u_prime, item_prime) * logit_scale   (angle)
               = -||u_prime - item_prime||_2               (dist)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from .user_learner import UserLearnerAmazon
from .item_learner import ItemLearnerAmazon


class PrefLearnerAmazon(nn.Module):

    def __init__(
        self,
        n_users: int,
        k: int = 8,
        d_input: int = 384,
        d_pref: int = 128,
        proj_hidden: int = 256,
        proj_layers: int = 2,
        dropout: float = 0.0,
        score_type: str = "angle",
        sfx_temperature: float = 1.0,
    ):
        super().__init__()
        self.score_type = score_type

        self.user_learner = UserLearnerAmazon(
            n_users=n_users, k=k, d_input=d_input, d_pref=d_pref,
            proj_hidden=proj_hidden, proj_layers=proj_layers,
            dropout=dropout, sfx_temperature=sfx_temperature,
        )
        self.item_learner = ItemLearnerAmazon(
            d_input=d_input, d_pref=d_pref,
            proj_hidden=proj_hidden, proj_layers=proj_layers,
            dropout=dropout,
        )

        # Learnable logit scale for angle scoring
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def score(
        self,
        u_prime: torch.Tensor,    # (bs, d_pref)
        item_prime: torch.Tensor,  # (bs, d_pref)
    ) -> torch.Tensor:
        """Compute preference score. Higher = more preferred."""
        if self.score_type == "angle":
            u_norm = F.normalize(u_prime, dim=-1)
            i_norm = F.normalize(item_prime, dim=-1)
            scale = torch.clamp(self.logit_scale.exp(), max=100)
            return (u_norm * i_norm).sum(dim=-1) * scale  # (bs,)
        elif self.score_type == "dist":
            return -torch.linalg.norm(item_prime - u_prime, dim=-1)  # (bs,)
        else:
            raise ValueError(f"Unknown score_type: {self.score_type}")

    def forward(
        self,
        user_idx: torch.Tensor,     # (bs,) int64
        context_emb: torch.Tensor,   # (bs, d_input)
        item_a_emb: torch.Tensor,    # (bs, d_input)
        item_b_emb: torch.Tensor,    # (bs, d_input)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (score_a, score_b) where higher = more preferred.
        """
        u_prime = self.user_learner(user_idx, context_emb)
        a_prime = self.item_learner(item_a_emb)
        b_prime = self.item_learner(item_b_emb)

        score_a = self.score(u_prime, a_prime)
        score_b = self.score(u_prime, b_prime)
        return score_a, score_b
