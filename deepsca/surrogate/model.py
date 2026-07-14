"""Surrogate predictor: estimate polynomial-size change from node embeddings.

Given frozen pretrain embeddings and the current reduction state, predicts
log(s_next + 1) / log(s_cur + 1) for a candidate node.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class SurrogatePredictor(nn.Module):
    """Predict log-size ratio for a candidate node.

    Input:
        h_f  = mean(emb[frontier])           -- frontier global feature
        h_v  = emb[chosen_node]              -- candidate embedding
        s    = [log(poly_size+1), t/n, |F|/n] -- scalar context

    Output:
        log(poly_next + 1) / log(poly_cur + 1)
    """

    def __init__(self, dim_hidden: int = 128, dim_mlp: int = 256, dropout: float = 0.1):
        super().__init__()
        self.scalar_proj = nn.Linear(3, dim_hidden)
        self.net = nn.Sequential(
            nn.Linear(dim_hidden * 3, dim_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_mlp, dim_mlp),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_mlp, dim_mlp // 2),
            nn.GELU(),
            nn.Linear(dim_mlp // 2, 1),
        )

    def forward(
        self,
        node_emb: torch.Tensor,       # [N, D]
        frontier_nodes: list[int],   # node indices in current frontier
        chosen_node: int,            # candidate node index
        poly_size: int,
        step: int,
        total_steps: int,
    ) -> torch.Tensor:
        """Return predicted log-ratio scalar."""
        dev = node_emb.device

        # frontier mean pool
        f_idx = torch.tensor(frontier_nodes, device=dev)
        h_f = node_emb[f_idx].mean(dim=0)                            # [D]

        # chosen node embedding
        h_v = node_emb[chosen_node]                                   # [D]

        # scalar features → projection
        scalars = torch.tensor([
            math.log(poly_size + 1),
            step / max(total_steps, 1),
            len(frontier_nodes) / max(total_steps, 1),
        ], device=dev)                                                # [3]
        s = self.scalar_proj(scalars)                                 # [D]

        feat = torch.cat([h_f, h_v, s])                               # [3*D]
        return self.net(feat).squeeze(-1)
