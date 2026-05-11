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


def encode_frontier(obs, node_to_idx: torch.Tensor, device: torch.device) -> torch.Tensor:
    frontier = torch.zeros(len(obs.frontier), dtype=torch.long, device=device)
    raw_frontier = torch.tensor(obs.frontier[:obs.frontier_size], dtype=torch.long, device=device)
    if raw_frontier.numel():
        if raw_frontier.min() < 0 or raw_frontier.max() >= node_to_idx.numel():
            raise IndexError("frontier contains node outside node_to_idx mapping")
        mapped = node_to_idx[raw_frontier]
        if (mapped < 0).any():
            raise IndexError("frontier contains unmapped node")
        frontier[:raw_frontier.numel()] = mapped + 1
    return frontier


@torch.no_grad()
def evaluate_policy(cfg: RLConfig, ac: ActorCritic, device: torch.device) -> dict[str, float | int | str | bool | None]:
    env = SCAEnv(cfg.aig, arisca=cfg.arisca, max_frontier=cfg.max_frontier, timeout=cfg.timeout)
    try:
        graph = meta_to_graph(env.circuit_meta)
        node_to_idx = graph["node_to_idx"].long().to(device)
        obs = env.observation
        total_reward = 0.0
        done = False
        info = {}
        eval_step = 0
        max_poly_size = 0

        while not done:
            eval_step += 1
            frontier = encode_frontier(obs, node_to_idx, device)
            action, _, _, _ = ac(frontier.unsqueeze(0), deterministic=True)
            obs, reward, done, _, info = env.step(int(action.item()))
            total_reward += float(reward)
            if info.get("poly_size") is not None:
                max_poly_size = max(max_poly_size, int(info["poly_size"]))

        returncode = info.get("returncode")
        success = bool(done and returncode == 0)
        return {
            "reward": total_reward,
            "success": success,
            "done": done,
            "steps": eval_step,
            "max_poly_size": max_poly_size,
            "returncode": returncode,
            "termination_reason": info.get("termination_reason"),
        }
    finally:
        env.close()


def main() -> None:
    cfg = load_config()
    device = torch.device(
        "cuda" if cfg.device == "auto" and torch.cuda.is_available()
        else "cpu" if cfg.device == "auto"
        else cfg.device
    )
    wandb.init(project=cfg.wandb_project, config=dataclasses.asdict(cfg))

    def make_env() -> SCAEnv:
        return SCAEnv(cfg.aig, arisca=cfg.arisca, max_frontier=cfg.max_frontier, timeout=cfg.timeout)

    envs = [make_env() for _ in range(cfg.ppo.num_envs)]
    try:
        graph = meta_to_graph(envs[0].circuit_meta)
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
        buf = RolloutBuffer(cfg.ppo.num_steps, cfg.max_frontier, num_envs=cfg.ppo.num_envs, device=device)
        trainer = PPOTrainer(ac, cfg.ppo)

        observations = [env.observation for env in envs]
        episodes = 0
        last_eval: dict[str, float | int | str | bool | None] = {}
        next_log_step = cfg.log_interval
        pbar = tqdm(total=cfg.total_steps, desc="train-rl", dynamic_ncols=True)
        step = 0
        while step < cfg.total_steps:
            stats = {}
            rollout_reward = 0.0
            rollout_dones = 0
            rollout_frontier = 0
            rollout_transitions = 0

            for _ in range(cfg.ppo.num_steps):
                if step >= cfg.total_steps:
                    break

                frontier = torch.stack([
                    encode_frontier(obs, node_to_idx, device)
                    for obs in observations
                ])
                with torch.no_grad():
                    actions, log_probs, _, values = ac(frontier)

                rewards, dones = [], []
                for env_i, env in enumerate(envs):
                    next_obs, reward, done, _, _ = env.step(int(actions[env_i].item()))
                    rewards.append(reward)
                    dones.append(done)
                    rollout_reward += float(reward)
                    rollout_frontier += next_obs.frontier_size
                    rollout_transitions += 1

                    if done:
                        episodes += 1
                        rollout_dones += 1
                        env.close()
                        envs[env_i] = make_env()
                        observations[env_i] = envs[env_i].observation
                    else:
                        observations[env_i] = next_obs

                buf.push(frontier, actions, log_probs, rewards, dones, values)
                step = min(step + cfg.ppo.num_envs, cfg.total_steps)
                pbar.update(min(cfg.ppo.num_envs, cfg.total_steps - pbar.n))

            last_frontier = torch.stack([
                encode_frontier(obs, node_to_idx, device)
                for obs in observations
            ])
            stats = trainer.update(buf, last_frontier)
            buf.clear()

            should_log = step >= next_log_step
            if should_log or stats:
                eval_metrics = None
                if should_log:
                    last_eval = evaluate_policy(cfg, ac, device)
                    eval_metrics = last_eval
                    while next_log_step <= step:
                        next_log_step += cfg.log_interval
                log_data = {"train/episodes": episodes}
                if stats:
                    log_data.update({f"ppo/{k}": v for k, v in stats.items()})
                if eval_metrics:
                    log_data.update({
                        "eval/reward": eval_metrics["reward"],
                        "eval/success": int(bool(eval_metrics["success"])),
                        "eval/steps": eval_metrics["steps"],
                        "eval/done": int(bool(eval_metrics["done"])),
                        "eval/max_poly_size": eval_metrics["max_poly_size"],
                    })
                wandb.log(log_data, step=step)

            if should_log:
                denom = max(rollout_transitions, 1)
                postfix = {
                    "episodes": episodes,
                    "rollout_done": rollout_dones,
                    "rollout_reward": f"{rollout_reward / denom:.3f}",
                    "frontier": f"{rollout_frontier / denom:.1f}",
                }
                if stats:
                    postfix["loss"] = f"{stats.get('loss', float('nan')):.4f}"
                if last_eval:
                    postfix["eval_reward"] = f"{float(last_eval['reward']):.3f}"
                    postfix["eval_success"] = int(bool(last_eval["success"]))
                pbar.set_postfix(postfix)
        pbar.close()
    finally:
        for env in envs:
            env.close()
        wandb.finish()


if __name__ == "__main__":
    main()
