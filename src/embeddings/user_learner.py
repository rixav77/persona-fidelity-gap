"""
UserLearner adapted for Amazon Reviews with precomputed text embeddings.

Key difference from PAL's UserLearner:
- PAL passes raw tokens through a shared LLM backbone at each forward pass
- We use precomputed 384-dim text embeddings (frozen MiniLM output)
- Uses nn.Embedding(n_users, K) instead of ParameterDict for O(1) lookup
- Only the K projector MLPs and per-user weights are trainable
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UserLearnerAmazon(nn.Module):

    def __init__(
        self,
        n_users: int,
        k: int,
        d_input: int = 384,
        d_pref: int = 128,
        proj_hidden: int = 256,
        proj_layers: int = 2,
        dropout: float = 0.0,
        sfx_temperature: float = 1.0,
    ):
        super().__init__()
        self.k = k
        self.d_pref = d_pref
        self.n_users = n_users
        self.sfx_temperature = sfx_temperature

        # Per-user weight vector over K prototypes: (n_users, K)
        self.user_weights = nn.Embedding(n_users, k)
        nn.init.zeros_(self.user_weights.weight)  # uniform softmax at init

        # K projector MLPs: each maps d_input -> d_pref
        self.projectors = nn.ModuleList([
            self._build_projector(d_input, d_pref, proj_hidden, proj_layers, dropout)
            for _ in range(k)
        ])

    def _build_projector(
        self, in_dim: int, out_dim: int, hidden_dim: int,
        n_layers: int, dropout: float,
    ) -> nn.Sequential:
        layers = []
        current_dim = in_dim
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, out_dim))
        return nn.Sequential(*layers)

    def get_softmax_weights(self, user_idx: torch.Tensor) -> torch.Tensor:
        """Get softmaxed user weights. Returns (batch_size, k)."""
        w = self.user_weights(user_idx)  # (bs, k)
        return F.softmax(w / self.sfx_temperature, dim=-1)

    def forward(
        self,
        user_idx: torch.Tensor,        # (bs,) int64 user indices
        text_embeddings: torch.Tensor,  # (bs, d_input) precomputed
    ) -> torch.Tensor:
        """
        Compute user ideal points.
        Returns: (bs, d_pref)
        """
        # Project through each of K projectors: (bs, d_input) -> (bs, K, d_pref)
        projected = torch.stack(
            [proj(text_embeddings) for proj in self.projectors],
            dim=1,
        )

        # Weighted sum over prototypes
        w = self.get_softmax_weights(user_idx)  # (bs, k)
        w = w.unsqueeze(-1)                      # (bs, k, 1)
        user_ideal_points = (w * projected).sum(dim=1)  # (bs, d_pref)

        return user_ideal_points

    def extract_all_embeddings(
        self,
        reference_embedding: torch.Tensor,  # (d_input,) or (1, d_input)
    ) -> torch.Tensor:
        """
        Extract embeddings for ALL users using a fixed reference embedding.
        Returns: (n_users, d_pref)
        """
        if reference_embedding.dim() == 1:
            reference_embedding = reference_embedding.unsqueeze(0)

        device = reference_embedding.device
        with torch.no_grad():
            # Project reference through all K projectors: (1, K, d_pref)
            projected = torch.stack(
                [proj(reference_embedding) for proj in self.projectors],
                dim=1,
            )  # (1, K, d_pref)

            # Get all user weights
            all_idx = torch.arange(self.n_users, device=device)
            all_w = F.softmax(
                self.user_weights(all_idx) / self.sfx_temperature, dim=-1
            )  # (n_users, K)
            all_w = all_w.unsqueeze(-1)  # (n_users, K, 1)

            # Broadcast: (n_users, K, 1) * (1, K, d_pref) -> (n_users, K, d_pref)
            all_embs = (all_w * projected).sum(dim=1)  # (n_users, d_pref)

        return all_embs
