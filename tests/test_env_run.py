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
        print(f"initial: frontier_size={obs.frontier_size} nodes={obs.frontier[:obs.frontier_size]}")

        done = False
        total_steps = 0
        while not done:
            action = 0
            chosen = obs.frontier[action]
            print(f"step {total_steps}: action=0 -> node {chosen}")

            obs, reward, done, _, _ = env.step(action)
            total_steps += 1

            valid = obs.frontier[:obs.frontier_size]
            print(f"  -> frontier={valid} reward={reward:+.3f} done={done}")

        print(f"finished after {total_steps} steps")
    finally:
        env.close()
