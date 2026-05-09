"""Pretrain DeepGateEncoder for circuit node embeddings.

Env vars (override dataclass defaults):
    PRETRAIN_DATA_DIR    path to circuit_meta JSON / AIGER files
    PRETRAIN_CACHE_DIR   cache directory (default: system temp)
    PRETRAIN_LOAD_WORKERS  number of parallel workers for loading (default: 1)
    PRETRAIN_SAVE_PATH   output checkpoint path
    WANDB_MODE           set to "disabled" to skip wandb logging

Usage:
    PRETRAIN_DATA_DIR=./data PRETRAIN_SAVE_PATH=./encoder.pt \
        python scripts/pretrain_encoder.py
"""

from __future__ import annotations

import hashlib
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import wandb
from tqdm import tqdm

from deepsca.pretrain import DeepGateEncoder, PretrainHeads


@dataclass
class PretrainConfig:
    data_dir: str = "pretrain/data"
    cache_dir: str = ""
    save_path: str = "pretrain/checkpoints/encoder.pt"
    load_workers: int = 1
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-4
    dim_hidden: int = 128
    num_rounds: int = 2
    dropout: float = 0.1
    val_split: float = 0.1

    @classmethod
    def from_env(cls) -> PretrainConfig:
        """Construct from environment variables, falling back to dataclass defaults."""
        overrides = {}
        for field in cls.__dataclass_fields__:
            env_key = f"PRETRAIN_{field.upper()}"
            if env_key not in os.environ:
                continue
            raw = os.environ[env_key]
            default = cls.__dataclass_fields__[field].default
            if isinstance(default, int):
                overrides[field] = int(raw)
            elif isinstance(default, float):
                overrides[field] = float(raw)
            else:
                overrides[field] = raw
        return cls(**overrides)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

SUFFIX_SET = {'.json', '.aig', '.aag'}


def _cache_path(source: Path, cache_dir: Path) -> Path:
    """Deterministic cache path, keyed by hash of the absolute source path."""
    h = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:16]
    return cache_dir / f'{source.stem}_{h}.graph.pt'


def _process_one(src: str, cache: str, suffix: str) -> dict:
    """Parse a single circuit file → graph dict, write cache.  Self-contained for pickling."""
    import json
    from pathlib import Path

    import torch
    from deepsca.pretrain import aig_to_graph, meta_to_graph

    path = Path(src)
    cache_path = Path(cache)

    if suffix in ('.aig', '.aag'):
        graph = aig_to_graph(str(path))
    else:
        graph = meta_to_graph(json.loads(path.read_text()))

    torch.save(graph, str(cache_path))
    return graph


def load_data(data_dir: str, cache_dir: str = "", load_workers: int = 1) -> list[dict]:
    """Recursively find .json / .aig / .aag files, convert via frontend.

    Cache hits are loaded directly.  Misses are processed in parallel
    (the reconvergence computation is CPU-bound).
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cache_root = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / 'deepsca_pretrain_cache'
    cache_root.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for p in Path(data_dir).rglob('*'):
        if p.is_file() and p.suffix in SUFFIX_SET:
            paths.append(p)

    hits: list[tuple[Path, Path]] = []
    misses: list[tuple[Path, Path, str]] = []
    for path in paths:
        cp = _cache_path(path, cache_root)
        if cp.exists() and cp.stat().st_mtime >= path.stat().st_mtime:
            hits.append((path, cp))
        else:
            misses.append((path, cp, path.suffix))

    graphs, skipped = [], 0

    for _, cache_path in hits:
        try:
            graphs.append(torch.load(cache_path, weights_only=False))
        except Exception:
            skipped += 1
            tqdm.write(f'  corrupt cache {cache_path}, skipped')

    if misses:
        workers = load_workers
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_process_one, str(src), str(cp), suffix): src
                for src, cp, suffix in misses
            }
            for fut in tqdm(
                as_completed(futures), desc='process circuits', dynamic_ncols=True,
                total=len(futures),
            ):
                src = futures[fut]
                try:
                    graphs.append(fut.result())
                except Exception as e:
                    skipped += 1
                    tqdm.write(f'  skip {src}: {e}')

    if not graphs:
        raise FileNotFoundError(f'no valid circuit files found in {data_dir}')
    print(f'Loaded {len(graphs)} circuits ({len(hits)} cached, {len(misses)} processed)'
          + (f', skipped {skipped}' if skipped else ''))
    return graphs


# ---------------------------------------------------------------------------
# Batch collation
# ---------------------------------------------------------------------------

def collate(batch: list[dict]) -> dict:
    B = len(batch)
    max_nodes = max(g['N'] for g in batch)

    node_feat = torch.zeros(B, max_nodes, 3)
    parent_left = torch.full((B, max_nodes), -1, dtype=torch.long)
    parent_right = torch.full((B, max_nodes), -1, dtype=torch.long)
    forward_level = torch.zeros(B, max_nodes, dtype=torch.long)
    is_rc = torch.zeros(B, max_nodes, dtype=torch.float)
    mask = torch.ones(B, max_nodes, dtype=torch.bool)

    for b, g in enumerate(batch):
        N = g['N']
        node_feat[b, :N] = g['node_feat']
        parent_left[b, :N] = g['parent_left']
        parent_right[b, :N] = g['parent_right']
        forward_level[b, :N] = g['forward_level']
        is_rc[b, :N] = g['is_rc']
        mask[b, :N] = False

    return {
        'node_feat': node_feat.view(-1, 3),
        'parent_left': parent_left.view(-1),
        'parent_right': parent_right.view(-1),
        'forward_level': forward_level.view(-1),
        'is_rc': is_rc.view(-1),
        'mask': mask.view(-1),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_epoch(encoder, head, graphs, batch_size, loss_fn, optim, device, training=True):
    encoder.train(training); head.train(training)
    total_loss = 0.0

    it = range(0, len(graphs), batch_size)
    if training:
        it = tqdm(it, desc='train', leave=False, dynamic_ncols=True)

    with torch.set_grad_enabled(training):
        for i in it:
            batch = collate(graphs[i:i + batch_size])

            emb = encoder(
                batch['node_feat'].to(device),
                batch['parent_left'].to(device),
                batch['parent_right'].to(device),
                batch['forward_level'].to(device),
            )
            logits = head(emb)

            target = batch['is_rc'].to(device)
            mask = ~batch['mask'].to(device)
            loss = loss_fn(logits[mask].squeeze(-1), target[mask])

            if training:
                optim.zero_grad()
                loss.backward()
                optim.step()

            total_loss += loss.item()

    return total_loss / len(graphs)


def train(cfg: PretrainConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    graphs = load_data(cfg.data_dir, cfg.cache_dir, cfg.load_workers)
    random.shuffle(graphs)
    split = max(1, int(len(graphs) * (1 - cfg.val_split)))
    train_set, val_set = graphs[:split], graphs[split:]

    encoder = DeepGateEncoder(cfg.dim_hidden, cfg.num_rounds, cfg.dropout).to(device)
    head = PretrainHeads(cfg.dim_hidden).to(device)
    optim = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=cfg.lr,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    wandb.init(
        project='deepsca-pretrain',
        config={f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()},
    )
    wandb.watch(encoder, log='gradients', log_freq=50)

    best_val = float('inf')
    for epoch in (pbar := tqdm(range(cfg.epochs), desc='pretrain', dynamic_ncols=True)):
        train_loss = run_epoch(encoder, head, train_set, cfg.batch_size, loss_fn, optim, device, training=True)
        val_loss = float('inf')
        if val_set:
            val_loss = run_epoch(encoder, head, val_set, cfg.batch_size, loss_fn, optim, device, training=False)

        wandb.log({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})

        if val_loss < best_val:
            best_val = val_loss
            os.makedirs(os.path.dirname(cfg.save_path) or '.', exist_ok=True)
            torch.save(encoder.state_dict(), cfg.save_path)

        pbar.set_postfix(train=f'{train_loss:.4f}', val=f'{val_loss:.4f}')

    wandb.finish()
    print(f'best val_loss={best_val:.4f}, saved to {cfg.save_path}')


def main():
    cfg = PretrainConfig.from_env()
    train(cfg)


if __name__ == '__main__':
    main()
