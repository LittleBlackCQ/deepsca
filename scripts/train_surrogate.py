"""Train surrogate predictor on arisca elimination traces.

Usage:
    uv run python scripts/train_surrogate.py --config configs/surrogate.toml
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import wandb
from tqdm import tqdm

from deepsca.pretrain import DeepGateEncoder, meta_to_graph
from deepsca.surrogate import SurrogatePredictor, build_training_samples


@dataclass
class SurrogateConfig:
    data_dir: str = "surrogate/data"
    pretrain_ckpt: str = "pretrain/best.pt"
    work_dir: str = "surrogate"
    wandb_project: str = "deepsca-surrogate"
    device: str = "auto"
    epochs: int = 50
    lr: float = 1e-4
    val_split: float = 0.1
    accum_steps: int = 4
    log_interval: int = 500
    dim_hidden: int = 128
    dim_mlp: int = 256
    dropout: float = 0.1

    @classmethod
    def from_toml(cls, path: str | Path) -> SurrogateConfig:
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        return cls(**data)


def _cache_path(json_path: Path, cache_dir: Path) -> Path:
    h = hashlib.sha256(str(json_path.resolve()).encode()).hexdigest()[:16]
    return cache_dir / f"{json_path.stem}_{h}.emb.pt"


def load_one(path: Path, encoder: DeepGateEncoder, device: torch.device,
             cache_dir: Path) -> dict | None:
    """Load one circuit, compute embedding (or hit cache), build samples."""
    cache = _cache_path(path, cache_dir)
    if cache.exists():
        data = torch.load(cache, map_location="cpu", weights_only=False)
        return data  # {"emb": ..., "samples": ..., "name": ...}

    meta = json.loads(path.read_text())
    if "global_seq" not in meta or "poly_sizes" not in meta:
        return None

    try:
        g = meta_to_graph(meta)
    except Exception:
        return None

    with torch.no_grad():
        emb = encoder(
            g["node_feat"].to(device),
            g["parent_left"].to(device),
            g["parent_right"].to(device),
            g["forward_level"].to(device),
        ).cpu()

    samples = build_training_samples(meta, g["node_to_idx"].tolist())
    if not samples:
        return None

    data = {"emb": emb, "samples": samples, "name": path.stem}
    torch.save(data, cache)
    return data


def compute_target(s: dict) -> float:
    cur = max(s["poly_size"], 1)
    return math.log(s["poly_size_next"] + 1) - math.log(cur + 1)


def train(cfg: SurrogateConfig):
    device = torch.device(
        "cuda" if cfg.device == "auto" and torch.cuda.is_available()
        else "cpu" if cfg.device == "auto"
        else cfg.device
    )

    # find all valid json files
    json_files = sorted(Path(cfg.data_dir).glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"no JSON files in {cfg.data_dir}")

    # encoder (frozen, shared across circuits)
    encoder = DeepGateEncoder(cfg.dim_hidden).to(device)
    ckpt_path = Path(cfg.pretrain_ckpt)
    if ckpt_path.exists():
        encoder.load_state_dict(
            torch.load(ckpt_path, map_location=device, weights_only=False))
    encoder.eval()

    cache_dir = Path(cfg.work_dir) / "emb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    model = SurrogatePredictor(cfg.dim_hidden, cfg.dim_mlp, cfg.dropout).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    os.makedirs(cfg.work_dir, exist_ok=True)
    last_path = os.path.join(cfg.work_dir, "last.pt")
    best_path = os.path.join(cfg.work_dir, "best.pt")

    # resume
    run_id, start_epoch, best_val = None, 0, float("inf")
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val = ckpt.get("best_val", float("inf"))
        run_id = ckpt.get("run_id", None)
        print(f"resumed epoch {start_epoch} (run_id={run_id})")

    wandb.init(
        project=cfg.wandb_project,
        config=dataclasses.asdict(cfg),
        id=run_id,
        resume="allow",
    )
    if run_id is None:
        run_id = wandb.run.id

    global_step = 0

    for epoch in (pbar := tqdm(range(start_epoch, cfg.epochs), desc="surrogate",
                                dynamic_ncols=True)):
        random.shuffle(json_files)

        # ---- train ----
        model.train()
        train_loss = 0.0
        train_n = 0

        for path in tqdm(json_files, desc=f"epoch {epoch+1} train", leave=False):
            c = load_one(path, encoder, device, cache_dir)
            if c is None:
                continue

            emb = c["emb"].to(device)
            for s in c["samples"]:
                pred = model(emb, s["frontier"], s["chosen_node"],
                             s["poly_size"], s["step"], s["total_steps"])
                target = torch.tensor(compute_target(s), device=device)
                loss = loss_fn(pred, target)
                loss.backward()

                train_loss += loss.item()
                train_n += 1
                global_step += 1

                if global_step % cfg.accum_steps == 0:
                    optim.step()
                    optim.zero_grad()

                if global_step % cfg.log_interval == 0:
                    wandb.log({"train_loss_step": train_loss / max(train_n, 1)},
                              step=global_step)

        optim.step()
        optim.zero_grad()
        train_loss /= max(train_n, 1)

        # ---- val ----
        model.eval()
        val_loss = 0.0
        val_n = 0

        with torch.no_grad():
            for path in tqdm(json_files, desc=f"epoch {epoch+1} val", leave=False):
                c = load_one(path, encoder, device, cache_dir)
                if c is None:
                    continue

                emb = c["emb"].to(device)
                for s in c["samples"]:
                    pred = model(emb, s["frontier"], s["chosen_node"],
                                 s["poly_size"], s["step"], s["total_steps"])
                    target = torch.tensor(compute_target(s), device=device)
                    val_loss += loss_fn(pred, target).item()
                    val_n += 1

        val_loss /= max(val_n, 1)

        wandb.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss},
                  step=global_step)
        pbar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}")

        torch.save({
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "epoch": epoch,
            "best_val": min(best_val, val_loss),
            "run_id": run_id,
        }, last_path)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), best_path)

    wandb.finish()
    print(f"best val_loss={best_val:.4f}, saved to {cfg.work_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/surrogate.toml"))
    cfg = SurrogateConfig.from_toml(parser.parse_args().config)
    train(cfg)


if __name__ == "__main__":
    main()
