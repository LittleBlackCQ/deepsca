from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.distributions import Categorical

from deepsca.pretrain import DeepGateEncoder


class ActorCritic(nn.Module):
    """Actor-critic for frontier node selection.

    Node embeddings come from a frozen DeepGateEncoder. The RL loss only updates
    the actor/critic heads. Frontier ids are padded with 0, while real graph node
    indices are expected to be shifted by +1.
    """

    def __init__(
        self,
        *,
        graph: dict,
        pretrain_ckpt: str | Path | None = None,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_rounds: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        encoder = DeepGateEncoder(embed_dim, num_rounds, dropout)
        if pretrain_ckpt is not None:
            state = self._load_encoder_state(pretrain_ckpt, torch.device("cpu"))
            encoder.load_state_dict(state)
        encoder.eval()
        with torch.no_grad():
            encoded = encoder(
                graph["node_feat"].float(),
                graph["parent_left"].long(),
                graph["parent_right"].long(),
                graph["forward_level"].long(),
            )
            padding = encoded.new_zeros(1, encoded.shape[-1])
            self.register_buffer("node_table", torch.cat([padding, encoded.detach()], dim=0))

        self.actor_self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.actor_ln = nn.LayerNorm(embed_dim)
        self.actor_query = nn.Linear(embed_dim, embed_dim)

        self.critic_self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.critic_ln = nn.LayerNorm(embed_dim)
        self.critic = nn.Sequential(
            self._ortho_init(nn.Linear(embed_dim, embed_dim)),
            nn.ReLU(),
            self._ortho_init(nn.Linear(embed_dim, embed_dim)),
            nn.ReLU(),
            self._ortho_init(nn.Linear(embed_dim, 1), gain=1.0),
        )

    @staticmethod
    def _ortho_init(layer: nn.Linear, gain: float = 2**0.5, bias_const: float = 0.0) -> nn.Linear:
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.constant_(layer.bias, bias_const)
        return layer

    @staticmethod
    def _load_encoder_state(path: str | Path, device: torch.device) -> dict[str, torch.Tensor]:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "encoder" in ckpt:
            return ckpt["encoder"]
        return ckpt

    def forward(
        self,
        frontier: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """frontier: [B, max_frontier], padded with 0."""
        if frontier.dtype != torch.long:
            frontier = frontier.long()
        mask = frontier == 0

        node_emb = self.node_table[frontier.clamp(min=0, max=self.node_table.shape[0] - 1)]

        n = mask.logical_not().sum(dim=1, keepdim=True).clamp(min=1).to(node_emb.dtype)
        valid = node_emb.masked_fill(mask.unsqueeze(-1), 0.0)
        pooled = valid.sum(dim=1) / n

        actor_ctx, _ = self.actor_self_attn(node_emb, node_emb, node_emb, key_padding_mask=mask)
        actor_ctx = self.actor_ln(actor_ctx + node_emb)

        query = self.actor_query(pooled).unsqueeze(-1)
        logits = torch.bmm(actor_ctx, query).squeeze(-1) / math.sqrt(self.embed_dim)
        logits = logits.masked_fill(mask, -1e9)

        dist = Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else dist.sample()

        critic_ctx, _ = self.critic_self_attn(node_emb, node_emb, node_emb, key_padding_mask=mask)
        critic_ctx = self.critic_ln(critic_ctx + node_emb)
        critic_valid = critic_ctx.masked_fill(mask.unsqueeze(-1), 0.0)
        critic_pooled = critic_valid.sum(dim=1) / n
        value = self.critic(critic_pooled).squeeze(-1)
        return action, dist.log_prob(action), dist.entropy(), value
