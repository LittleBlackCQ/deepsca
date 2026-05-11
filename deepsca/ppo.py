from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PPOHparams:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    num_epochs: int = 4
    batch_size: int = 64
    num_steps: int = 128
    num_envs: int = 1


class RolloutBuffer:
    def __init__(
        self,
        num_steps: int,
        max_frontier: int,
        num_envs: int = 1,
        device: torch.device | str = "cpu",
    ):
        self.device = torch.device(device)
        self.num_steps = num_steps
        self.num_envs = num_envs
        self._frontier = torch.zeros(num_steps, num_envs, max_frontier, dtype=torch.long, device=self.device)
        self._actions = torch.zeros(num_steps, num_envs, dtype=torch.long, device=self.device)
        self._log_probs = torch.zeros(num_steps, num_envs, device=self.device)
        self._rewards = torch.zeros(num_steps, num_envs, device=self.device)
        self._dones = torch.zeros(num_steps, num_envs, device=self.device)
        self._values = torch.zeros(num_steps, num_envs, device=self.device)
        self.pos = 0

    def push(self, frontier, action, log_prob, reward, done, value) -> None:
        if self.pos >= self._frontier.shape[0]:
            raise IndexError("rollout buffer is full")
        i = self.pos
        self._frontier[i] = torch.as_tensor(frontier, dtype=torch.long, device=self.device)
        self._actions[i] = torch.as_tensor(action, dtype=torch.long, device=self.device)
        self._log_probs[i] = torch.as_tensor(log_prob, device=self.device).detach()
        self._rewards[i] = torch.as_tensor(reward, device=self.device)
        self._dones[i] = torch.as_tensor(done, device=self.device, dtype=torch.float)
        self._values[i] = torch.as_tensor(value, device=self.device).detach()
        self.pos = i + 1

    def data(self):
        n = self.pos
        return (
            self._frontier[:n],
            self._actions[:n],
            self._log_probs[:n],
            self._rewards[:n],
            self._dones[:n],
            self._values[:n],
        )

    def clear(self) -> None:
        self.pos = 0

    def __len__(self) -> int:
        return self.pos * self.num_envs


@torch.no_grad()
def compute_gae(rewards, values, dones, last_value, gamma, gae_lambda):
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        next_val = values[t + 1] if t < rewards.shape[0] - 1 else last_value
        delta = rewards[t] + gamma * next_val * (1 - dones[t]) - values[t]
        gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


class PPOTrainer:
    def __init__(self, ac: nn.Module, hparams: PPOHparams | None = None):
        self.ac = ac
        self.hp = hparams or PPOHparams()
        self.params = [p for p in ac.parameters() if p.requires_grad]
        self.optim = torch.optim.Adam(self.params, lr=self.hp.lr)

    def update(self, buffer: RolloutBuffer, last_frontier: torch.Tensor) -> dict[str, float]:
        hp = self.hp
        obs, actions, old_log_probs, rewards, dones, values = buffer.data()
        total = len(buffer)
        if total == 0:
            return {}

        device = next(self.ac.parameters()).device
        obs = obs.to(device)
        actions = actions.to(device)
        old_log_probs = old_log_probs.to(device)
        rewards = rewards.to(device)
        dones = dones.to(device)
        values = values.to(device)
        last_frontier = last_frontier.to(device)

        with torch.no_grad():
            _, _, _, last_val = self.ac(last_frontier)
            advantages, returns = compute_gae(
                rewards, values, dones, last_val, hp.gamma, hp.gae_lambda,
            )
            if total > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        obs = obs.flatten(0, 1)
        actions = actions.flatten()
        old_log_probs = old_log_probs.flatten()
        advantages = advantages.flatten()
        returns = returns.flatten()

        stats: dict[str, float] = {}
        updates = 0
        for _ in range(hp.num_epochs):
            perm = torch.randperm(total, device=device)
            for start in range(0, total, hp.batch_size):
                idx = perm[start:start + hp.batch_size]
                _, new_log_prob, entropy, pred_values = self.ac(obs[idx], actions[idx])

                ratio = (new_log_prob - old_log_probs[idx]).exp()
                surr1 = ratio * advantages[idx]
                surr2 = ratio.clamp(1 - hp.clip_coef, 1 + hp.clip_coef) * advantages[idx]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = nn.functional.mse_loss(pred_values, returns[idx])
                entropy_loss = entropy.mean()
                loss = policy_loss + hp.value_coef * value_loss - hp.entropy_coef * entropy_loss

                self.optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, hp.max_grad_norm)
                self.optim.step()

                updates += 1
                stats = {
                    "loss": float(loss.detach().cpu()),
                    "policy_loss": float(policy_loss.detach().cpu()),
                    "value_loss": float(value_loss.detach().cpu()),
                    "entropy": float(entropy_loss.detach().cpu()),
                }

        stats["updates"] = float(updates)
        return stats
