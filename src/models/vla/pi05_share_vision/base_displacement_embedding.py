"""Base Displacement Embedding for dual-robot collaboration.

Encodes 4 normalized displacement scalars into prefix tokens:
[self_dx, self_dy, peer_dx, peer_dy] → [B, 4, width]

Structure:
- Shared scalar MLP: Linear(1→hidden_dim) + SiLU + Linear(hidden_dim→width)
- Slot embedding: Embedding(4, width) to distinguish the 4 input positions
- Output: (MLP + slot_embedding) * sqrt(width)

No LayerNorm, dropout, or additional projection.
"""

import torch
from torch import nn


class BaseDisplacementEmbedding(nn.Module):
    """Embed 4 normalized displacement scalars into prefix tokens.

    Args:
        width: Output embedding dimension (must match PaliGemma width, typically 2048)
        hidden_dim: Hidden dimension of the scalar MLP (typically 128)
    """

    def __init__(self, width: int = 2048, hidden_dim: int = 128):
        super().__init__()
        self.scalar_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, width),
        )
        self.slot_embedding = nn.Embedding(4, width)
        self.embedding_scale = width ** 0.5

    def forward(self, displacement: torch.Tensor) -> torch.Tensor:
        """
        Args:
            displacement: [B, 4] normalized displacement (z-score)
                         Order: [self_dx, self_dy, peer_dx, peer_dy]

        Returns:
            [B, 4, width] prefix embeddings
        """
        if displacement.ndim != 2 or displacement.shape[1] != 4:
            raise ValueError(
                f"base_displacement must have shape (B, 4), got {displacement.shape}"
            )
        if not torch.isfinite(displacement).all():
            raise ValueError("base_displacement contains non-finite values")

        # Cast to MLP dtype
        values = displacement.to(dtype=self.scalar_mlp[0].weight.dtype)

        # Slot indices [0, 1, 2, 3]
        slots = torch.arange(4, device=values.device)

        # MLP: [B, 4] → [B, 4, 1] → [B, 4, width]
        # Slot: [4] → [4, width] → [1, 4, width]
        # Sum and scale
        return (
            self.scalar_mlp(values.unsqueeze(-1))
            + self.slot_embedding(slots)[None]
        ) * self.embedding_scale
