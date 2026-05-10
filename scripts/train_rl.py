from __future__ import annotations

import argparse
import dataclasses
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import torch
import wandb
from tqdm import tqdm

from deepsca.env import SCAEnv
from deepsca.models import ActorCritic
from deepsca.ppo import PPOHparams, RolloutBuffer, PPOTrainer
from deepsca.pretrain import meta_to_graph


@dataclass
class ModelConfig:
    embed_dim: int = 128
    num_heads: int = 4
    num_rounds: int = 2
    dropout: float = 0.1


@dataclass
class RLConfig:
    aig: str = "examples/mul.aig"
    arisca: str = "arisca"
    pretrain_ckpt: str = "pretrain/best.pt"
    max_frontier: int = 64
    total_steps: int = 10_000
    log_interval: int = 100
    wandb_project: str = "deepsca-rl"
    device: str = "auto"
    timeout: float = 30.0
    ppo: PPOHparams = field(default_factory=PPOHparams)
    model: ModelConfig = field(default_factory=ModelConfig)

    @classmethod
    def from_toml(cls, path: str | Path) -> RLConfig:
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        ppo = PPOHparams(**data.pop("ppo", {}))
        model = ModelConfig(**data.pop("model", {}))
        return cls(**data, ppo=ppo, model=model)


def load_config() -> RLConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/rl.toml"))
    args = parser.parse_args()
    return RLConfig.from_toml(args.config)


def main() -> None:
    cfg = load_config()
    device = torch.device(
        "cuda" if cfg.device == "auto" and torch.cuda.is_available()
        else "cpu" if cfg.device == "auto"
        else cfg.device
    )
    wandb.init(project=cfg.wandb_project, config=dataclasses.asdict(cfg))

    env = SCAEnv(cfg.aig, arisca=cfg.arisca, max_frontier=cfg.max_frontier, timeout=cfg.timeout)
    try:
        graph = meta_to_graph(env.circuit_meta)
        node_to_idx = graph["node_to_idx"].long().to(device)

        ckpt = Path(cfg.pretrain_ckpt)
        pretrain_ckpt = ckpt if ckpt.exists() else None
        if pretrain_ckpt is None:
            print(f"pretrain checkpoint not found: {ckpt}; using frozen random graph encoder")

        ac = ActorCritic(
            graph=graph,
            pretrain_ckpt=pretrain_ckpt,
            embed_dim=cfg.model.embed_dim,
            num_heads=cfg.model.num_heads,
            num_rounds=cfg.model.num_rounds,
            dropout=cfg.model.dropout,
        ).to(device)
        buf = RolloutBuffer(cfg.ppo.num_steps, cfg.max_frontier, device=device)
        trainer = PPOTrainer(ac, cfg.ppo)

        obs = env.observation
        episodes = 0
        pbar = tqdm(range(1, cfg.total_steps + 1), desc="train-rl", dynamic_ncols=True)
        for step in pbar:
            stats = {}
            frontier = torch.zeros(len(obs.frontier), dtype=torch.long, device=device)
            raw_frontier = torch.tensor(obs.frontier[:obs.frontier_size], dtype=torch.long, device=device)
            if raw_frontier.numel() and (raw_frontier.min() < 0 or raw_frontier.max() >= node_to_idx.numel()):
                raise IndexError("frontier contains node outside node_to_idx mapping")
            frontier[:raw_frontier.numel()] = node_to_idx[raw_frontier] + 1
            with torch.no_grad():
                action, log_prob, _, value = ac(frontier.unsqueeze(0))

            next_obs, reward, done, _, _ = env.step(int(action.item()))
            buf.push(frontier, action.squeeze(0), log_prob.squeeze(0), reward, done, value.squeeze(0))

            if done:
                episodes += 1
                last_frontier = torch.zeros(len(next_obs.frontier), dtype=torch.long, device=device)
                raw_frontier = torch.tensor(next_obs.frontier[:next_obs.frontier_size], dtype=torch.long, device=device)
                if raw_frontier.numel() and (raw_frontier.min() < 0 or raw_frontier.max() >= node_to_idx.numel()):
                    raise IndexError("frontier contains node outside node_to_idx mapping")
                last_frontier[:raw_frontier.numel()] = node_to_idx[raw_frontier] + 1
                stats = trainer.update(buf, last_frontier)
                buf.clear()

                env.close()
                env = SCAEnv(cfg.aig, arisca=cfg.arisca, max_frontier=cfg.max_frontier, timeout=cfg.timeout)
                obs = env.observation
                graph = meta_to_graph(env.circuit_meta)
                node_to_idx = graph["node_to_idx"].long().to(device)
            else:
                obs = next_obs

            if step % cfg.ppo.num_steps == 0 and len(buf) > 0:
                last_frontier = torch.zeros(len(obs.frontier), dtype=torch.long, device=device)
                raw_frontier = torch.tensor(obs.frontier[:obs.frontier_size], dtype=torch.long, device=device)
                if raw_frontier.numel() and (raw_frontier.min() < 0 or raw_frontier.max() >= node_to_idx.numel()):
                    raise IndexError("frontier contains node outside node_to_idx mapping")
                last_frontier[:raw_frontier.numel()] = node_to_idx[raw_frontier] + 1
                stats = trainer.update(buf, last_frontier)
                buf.clear()

            if step % cfg.log_interval == 0 or stats:
                log_data = {
                    "step": step,
                    "episodes": episodes,
                    "reward": reward,
                    "frontier_size": obs.frontier_size,
                    "buffer_len": len(buf),
                }
                if stats:
                    log_data.update({f"ppo/{k}": v for k, v in stats.items()})
                wandb.log(log_data)

            if step % cfg.log_interval == 0:
                postfix = {
                    "episodes": episodes,
                    "buf": len(buf),
                    "reward": f"{reward:.3f}",
                    "frontier": obs.frontier_size,
                }
                if stats:
                    postfix["loss"] = f"{stats.get('loss', float('nan')):.4f}"
                pbar.set_postfix(postfix)
    finally:
        env.close()
        wandb.finish()


if __name__ == "__main__":
    main()
