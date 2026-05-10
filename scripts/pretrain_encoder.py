"""Pretrain DeepGateEncoder for circuit node embeddings.

Env vars (override dataclass defaults):
    PRETRAIN_DATA_DIR    path to circuit source files (.json / .aig / .aag)
    PRETRAIN_WORK_DIR    working directory for cache & checkpoints (cache/ best.pt last.pt)
    PRETRAIN_LOAD_WORKERS  number of parallel workers for loading (default: 1)
    WANDB_MODE           set to "disabled" to skip wandb logging

Usage:
    PRETRAIN_DATA_DIR=./data PRETRAIN_WORK_DIR=./work \
        python scripts/pretrain_encoder.py
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import wandb
from tqdm import tqdm

from deepsca.pretrain import DeepGateEncoder, PretrainHeads


@dataclass
class PretrainConfig:
    data_dir: str = "data"
    work_dir: str = "pretrain"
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


def load_data(data_dir: str, cache_dir: str, load_workers: int = 1) -> list[dict]:
    """Recursively find .json / .aig / .aag files from data_dir,
    cache processed graphs to cache_dir.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    data_root = Path(data_dir)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    paths: list[Path] = []
    for p in data_root.rglob('*'):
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
        raise FileNotFoundError(f'no valid circuit files found in {data_root}')
    print(f'Loaded {len(graphs)} circuits ({len(hits)} cached, {len(misses)} processed)'
          + (f', skipped {skipped}' if skipped else ''))
    return graphs


# ---------------------------------------------------------------------------
# Training — gradient accumulation over individual circuits
# ---------------------------------------------------------------------------

def _forward_one(g: dict, encoder, head, loss_fn, device):
    emb = encoder(
        g['node_feat'].to(device),
        g['parent_left'].to(device),
        g['parent_right'].to(device),
        g['forward_level'].to(device),
    )
    logits = head(emb).squeeze(-1)
    target = g['is_rc'].to(device)
    loss = loss_fn(logits, target)
    pred = (logits > 0).float()
    correct = (pred == target).sum()
    return loss, correct, target.numel()


def run_epoch(encoder, head, graphs, batch_size, loss_fn, optim, device, training=True):
    encoder.train(training); head.train(training)
    total_loss, total_correct, total_nodes = 0.0, 0.0, 0

    it = tqdm(range(0, len(graphs), batch_size), desc='train' if training else 'val',
              leave=False, dynamic_ncols=True)
    with torch.set_grad_enabled(training):
        for i in it:
            batch = graphs[i:i + batch_size]
            batch_loss, batch_correct = 0.0, 0.0
            batch_nodes = sum(g['N'] for g in batch)

            if training:
                optim.zero_grad()
                for g in batch:
                    loss, correct, _ = _forward_one(g, encoder, head, loss_fn, device)
                    (loss / max(batch_nodes, 1)).backward()
                    batch_loss += loss.item()
                    batch_correct += correct.item()
                optim.step()
                # per-batch metrics
                batch_loss /= max(batch_nodes, 1)
                batch_acc = batch_correct / max(batch_nodes, 1)
                total_loss += batch_loss * batch_nodes
                total_correct += batch_correct
                total_nodes += batch_nodes
                wandb.log({'train_loss': batch_loss})
            else:
                with torch.no_grad():
                    for g in batch:
                        loss, correct, _ = _forward_one(g, encoder, head, loss_fn, device)
                        batch_loss += loss.item()
                        batch_correct += correct.item()
                    batch_loss /= max(batch_nodes, 1)
                    batch_acc = batch_correct / max(batch_nodes, 1)
                    total_loss += batch_loss * batch_nodes
                    total_correct += batch_correct
                    total_nodes += batch_nodes

            it.set_postfix(loss=f'{batch_loss:.3f}', acc=f'{batch_acc:.3f}')

    return total_loss / max(total_nodes, 1), total_correct / max(total_nodes, 1)


def split_train_val(graphs: list[dict], val_split: float) -> tuple[list[dict], list[dict]]:
    if not 0.0 <= val_split < 1.0:
        raise ValueError(f'val_split must be in [0, 1), got {val_split}')
    if len(graphs) <= 1 or val_split == 0:
        return graphs, []

    val_count = max(1, round(len(graphs) * val_split))
    val_count = min(val_count, len(graphs) - 1)
    split = len(graphs) - val_count
    return graphs[:split], graphs[split:]


def train(cfg: PretrainConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    cache_dir = os.path.join(cfg.work_dir, 'cache')
    graphs = load_data(cfg.data_dir, cache_dir, cfg.load_workers)
    random.shuffle(graphs)
    train_set, val_set = split_train_val(graphs, cfg.val_split)
    monitor_name = 'val_loss' if val_set else 'train_loss'

    encoder = DeepGateEncoder(cfg.dim_hidden, cfg.num_rounds, cfg.dropout).to(device)
    head = PretrainHeads(cfg.dim_hidden).to(device)
    optim = torch.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()), lr=cfg.lr,
    )
    loss_fn = nn.BCEWithLogitsLoss(reduction='sum')

    # resume
    run_id, start_epoch, best_val = None, 0, float('inf')
    os.makedirs(cfg.work_dir, exist_ok=True)
    last_path = os.path.join(cfg.work_dir, 'last.pt')
    best_path = os.path.join(cfg.work_dir, 'best.pt')
    if os.path.exists(last_path):
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        encoder.load_state_dict(ckpt['encoder'])
        head.load_state_dict(ckpt['head'])
        optim.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt.get('epoch', 0) + 1
        best_val = ckpt.get('best_val', float('inf'))
        run_id = ckpt.get('run_id', None)
        print(f'resumed epoch {start_epoch} (run_id={run_id})')

    wandb.init(
        project='deepsca-pretrain',
        config={f.name: getattr(cfg, f.name) for f in cfg.__dataclass_fields__.values()},
        id=run_id,
        resume='allow',
    )
    if run_id is None:
        run_id = wandb.run.id
    for epoch in (pbar := tqdm(range(start_epoch, cfg.epochs), desc='pretrain', dynamic_ncols=True)):
        train_loss, _ = run_epoch(encoder, head, train_set, cfg.batch_size, loss_fn, optim, device, training=True)
        val_loss = None
        val_acc = None
        epoch_log = {'epoch': epoch}
        if val_set:
            val_loss, val_acc = run_epoch(encoder, head, val_set, cfg.batch_size, loss_fn, optim, device, training=False)
            epoch_log.update({'val_loss': val_loss, 'val_acc': val_acc})
        wandb.log(epoch_log)

        monitor_loss = val_loss if val_loss is not None else train_loss

        torch.save({
            'encoder': encoder.state_dict(),
            'head': head.state_dict(),
            'optimizer': optim.state_dict(),
            'epoch': epoch,
            'best_val': min(best_val, monitor_loss),
            'monitor_name': monitor_name,
            'run_id': run_id,
        }, last_path)

        if monitor_loss < best_val:
            best_val = monitor_loss
            torch.save(encoder.state_dict(), best_path)

        val_text = f'{val_loss:.3f}' if val_loss is not None else 'n/a'
        pbar.set_postfix(train=f'{train_loss:.3f}', val=val_text)

    wandb.finish()
    print(f'best {monitor_name}={best_val:.4f}, saved to {cfg.work_dir}/')


def main():
    cfg = PretrainConfig.from_env()
    train(cfg)


if __name__ == '__main__':
    main()
