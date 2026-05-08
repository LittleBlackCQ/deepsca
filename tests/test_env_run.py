import os
from deepsca.env import SCAEnv


def test_run_until_done():
    arisca = os.environ.get("ARISCA", "arisca")
    aig = os.environ.get("AIG_PATH", "")

    if not aig or not os.path.exists(aig):
        import pytest
        pytest.skip("AIG_PATH not set or does not exist")

    env = SCAEnv(aig, arisca=arisca)
    try:
        obs = env.observation
        print(f"initial: step={obs.step} poly_size={obs.poly_size} frontier_size={len(obs.frontier)}")

        total_steps = 0
        while not obs.done:
            action = 0
            chosen = obs.frontier[action]
            print(f"step {total_steps}: action=0 -> node {chosen}")

            obs, _, done, _, _ = env.step(action)
            total_steps += 1

            print(f"  -> step={obs.step} poly_size={obs.poly_size} frontier={obs.frontier[:5]}{'...' if len(obs.frontier) > 5 else ''} done={done}")

        print(f"finished after {total_steps} steps")
    finally:
        env.close()
