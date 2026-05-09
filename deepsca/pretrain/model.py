"""Circuit GNN encoder for pretraining node embeddings on AIG graphs.

Node features (3-bit binary vector):
    PI:           [0, 0, 0]
    AND:          [1, left_neg, right_neg]

No NOT nodes — negation is encoded in the AND node's feature flags.

Reference: DeepGate2 (Shi et al., ICCAD 2023).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeepGateEncoder(nn.Module):
    """Topological-level GNN for AIG circuits (no NOT nodes).

    Input:
        node_feat:       [N, 3]    binary flag vector
        parent_left:     [N]       left parent index, -1 for PI
        parent_right:    [N]       right parent index, -1 for PI
        forward_level:   [N]       topological level (0 = PI)

    For each AND node at level L:
        msg = concat(embed[left_parent], embed[right_parent])
        embed[node] += FFN([old_embed, msg])  (+ residual + layernorm)
    """

    def __init__(
        self,
        dim_hidden: int = 128,
        num_rounds: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_rounds = num_rounds

        self.feat_proj = nn.Linear(3, dim_hidden)                        # binary flags → embedding

        self.aggr = nn.Sequential(
            nn.Linear(dim_hidden * 2, dim_hidden),
            nn.GELU(),
            nn.Linear(dim_hidden, dim_hidden),
        )

        self.update = nn.Sequential(
            nn.Linear(dim_hidden * 2, dim_hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_hidden * 4, dim_hidden),
        )
        self.ln = nn.LayerNorm(dim_hidden)

    def forward(
        self,
        node_feat: torch.Tensor,           # [N, 3]
        parent_left: torch.Tensor,         # [N]  -1 for PI
        parent_right: torch.Tensor,        # [N]  -1 for PI
        forward_level: torch.Tensor,       # [N]
    ) -> torch.Tensor:
        """Returns node embeddings [N, dim_hidden]."""
        num_levels = int(forward_level.max().item()) + 1
        x = self.feat_proj(node_feat.float())                            # [N, d]

        # precompute parent lookup with zero-vector fallback for PIs
        has_left = parent_left >= 0
        has_right = parent_right >= 0
        z = x.new_zeros(1, x.shape[-1])                                  # single zero row
        parent_left_safe = parent_left.clamp(min=0)
        parent_right_safe = parent_right.clamp(min=0)

        for _ in range(self.num_rounds):
            for level in range(1, num_levels):
                nodes = torch.where(forward_level == level)[0]
                K = len(nodes)
                if K == 0:
                    continue

                # [K, d] — pad parents that don't exist with zero row
                left_emb = torch.where(
                    has_left[nodes].unsqueeze(-1),
                    x[parent_left_safe[nodes]],
                    z,
                )
                right_emb = torch.where(
                    has_right[nodes].unsqueeze(-1),
                    x[parent_right_safe[nodes]],
                    z,
                )

                msg = self.aggr(torch.cat([left_emb, right_emb], dim=-1))  # [K, d]
                old = x[nodes]                                               # [K, d]
                new = self.update(torch.cat([old, msg], dim=-1))             # [K, d]
                x[nodes] = self.ln(old + new)                                # residual

        return x


class PretrainHeads(nn.Module):
    """Predict reconvergence labels (binary) from node embeddings."""

    def __init__(self, dim_hidden: int = 128):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(dim_hidden, dim_hidden // 2),
            nn.GELU(),
            nn.Linear(dim_hidden // 2, 1),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        """emb: [N, d] → logits: [N, 1]"""
        return self.head(emb)
