# DeepSCA

Reinforcement learning for Symbolic Computer Algebra, built on arisca.

## Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Or via pip:

```bash
pip install uv
```

Then install dependencies:

```bash
uv sync
```

## arisca

DeepSCA relies on arisca's **interactive reduction mode**. Build arisca from source:

```bash
git clone https://github.com/LittleBlackCQ/arisca.git /path/to/arisca
cd /path/to/arisca
git switch feature/deepsca
cargo build --release
```

The binary will be at `/path/to/arisca/target/release/arisca`. Point the `arisca`
config key in `configs/rl.toml` to this path.

## Config

### Pretrain

`configs/pretrain.toml`:

```toml
data_dir = "data"                                # path to training data (AIG files)
work_dir = "pretrain"                            # output directory for checkpoints & logs
wandb_project = "deepsca-pretrain"               # wandb project name (set WANDB_MODE=disabled to skip)
device = "auto"                                  # "auto", "cuda", or "cpu"
load_workers = 1
epochs = 100
batch_size = 8
lr = 1e-4
dim_hidden = 128
num_rounds = 2
dropout = 0.1
val_split = 0.1                                 # fraction of data held out for validation
```

### RL

`configs/rl.toml`:

```toml
aig = "examples/mul.aig"              # input circuit (AIG file)
arisca = "arisca"                       # arisca binary (interactive mode, see above)
pretrain_ckpt = "pretrain/best.pt"      # pretrained encoder checkpoint
max_frontier = 64
total_steps = 10000
log_interval = 100
wandb_project = "deepsca-rl"
device = "auto"
timeout = 30.0                                  # seconds before episode is terminated

[ppo]
lr = 3e-4
gamma = 0.99
gae_lambda = 0.95
clip_coef = 0.2
value_coef = 0.5
entropy_coef = 0.01
max_grad_norm = 0.5
num_epochs = 4
batch_size = 64
num_steps = 32
num_envs = 16

[model]
embed_dim = 128
num_heads = 4
num_rounds = 2
dropout = 0.1
```

## Train

```bash
uv run pretrain-encoder --config configs/pretrain.toml
uv run train-rl --config configs/rl.toml
```

To disable wandb for a single run:

```bash
WANDB_MODE=disabled uv run train-rl --config configs/rl.toml
WANDB_MODE=disabled uv run pretrain-encoder --config configs/pretrain.toml
```

## Test

Run the env interactively:

```bash
AIG_PATH=examples/mul.aig ARISCA=arisca uv run pytest tests/test_env_run.py -vs
```
