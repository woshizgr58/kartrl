"""Part 6 of the guide: make sure the environment works before training anything.

Usage:  python tools/check_env.py
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kartrl import make_env, ACTION_NAMES


def run_episode(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    while not done:
        obs, r, term, trunc, info = env.step(policy(obs))
        total += r
        steps += 1
        done = term or trunc
    return total, steps, info


if __name__ == "__main__":
    env = make_env()
    print("observation shape:", env.observation_space.shape)
    print("actions:", dict(enumerate(ACTION_NAMES)))
    # basic API checks
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and obs.dtype == np.float32
    assert np.all(np.isfinite(obs)), "observation contains NaN/inf"
    obs, r, term, trunc, info = env.step(0)
    assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)
    for key in ("finished", "stuck", "lap_time_s", "progress_m"):
        assert key in info, f"missing info key {key}"
    print("basic checks: OK")

    tests = {
        "random": lambda o: env.action_space.sample(),
        "always straight": lambda o: 0,
    }
    for name, policy in tests.items():
        ret, steps, info = run_episode(env, policy, seed=0)
        print(f"{name:16s} return={ret:7.1f}  steps={steps:4d}  progress={info['progress_m']:6.1f} m  "
              f"finished={bool(info['finished'])}  stuck={bool(info['stuck'])}")

    # speed test
    env.reset(seed=1)
    n, t0 = 2000, time.time()
    for _ in range(n):
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    sps = n / (time.time() - t0)
    print(f"speed: {sps:.0f} steps/second  ->  1M steps takes about {1e6 / sps / 60:.0f} minutes")
    env.close()
