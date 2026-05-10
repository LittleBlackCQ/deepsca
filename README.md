# DeepSCA

Reinforcement learning for Symbolic Computer Algebra, built on arisca.

## Install

```bash
uv sync
```

## Environment

```python
from deepsca import SCAEnv

with SCAEnv("examples/mul.aig", arisca="/path/to/arisca") as env:
    print(env.circuit_meta)
    obs = env.observation
    done = False

    while not done:
        obs, reward, done, truncated, info = env.step(0)
```

`SCAEnv` wraps arisca's interactive reduction mode — arisca exposes circuit
nodes for node picking, deepsca feeds actions back and collects observations.

Terminal tool outcomes are folded back into the RL episode instead of crashing
the training loop during `step()`:

- timeout: `done=True`, reward `-10.0`
- arisca exits with non-zero return code: `done=True`, reward `-10.0`
- arisca exits successfully with return code `0`: `done=True`, reward `+1.0`

The returned `info` includes `termination_reason`, `returncode`, `stderr_path`,
and `stdout_path` for debugging terminal episodes.

## Train

```bash
uv run pretrain-encoder --config configs/pretrain.toml
uv run train-rl --config configs/rl.toml
```

To disable wandb for a single run, set `WANDB_MODE=disabled` only on that
command:

```bash
WANDB_MODE=disabled uv run train-rl --config configs/rl.toml
WANDB_MODE=disabled uv run pretrain-encoder --config configs/pretrain.toml
```
