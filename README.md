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

    while not obs.done:
        obs, reward, done, truncated, info = env.step(0)
```

`SCAEnv` wraps arisca's interactive reduction mode — arisca exposes circuit
nodes for node picking, deepsca feeds actions back and collects observations.

## Run tests

```bash
ARISCA=/path/to/arisca AIG_PATH=examples/mul.aig uv run pytest tests/ -v -s
```
