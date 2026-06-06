"""
Item encoder for Amazon Reviews.
Uses precomputed MiniLM text embeddings + a trainable MLP projector.
No per-item parameters — items are represented purely by their text.
New items can be scored at inference without retraining.
"""
import torch
import torch.nn as nn


class ItemLearnerAmazon(nn.Module):

    def __init__(
        self,
        d_input: int = 384,
        d_pref: int = 128,
        proj_hidden: int = 256,
        proj_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers = []
        current_dim = d_input
        for _ in range(proj_layers):
            layers.extend([
                nn.Linear(current_dim, proj_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            current_dim = proj_hidden
        layers.append(nn.Linear(current_dim, d_pref))
        self.projector = nn.Sequential(*layers)

    def forward(self, item_emb: torch.Tensor) -> torch.Tensor:
        """Project item embedding into preference space. (bs, d_input) -> (bs, d_pref)"""
        return self.projector(item_emb)
