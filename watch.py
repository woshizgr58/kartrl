"""Watch an agent drive in a game window (run this on your own computer, not a server).

Examples:
  python watch.py --kind ppo --path checkpoints/ppo_s0/final.zip
  python watch.py --kind ai            # watch the built-in AI
"""
import argparse
from evaluate import load_policy
from kartrl import make_env
from kartrl import config as C

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ppo", "dqn", "bc", "random", "ai"])
    ap.add_argument("--path", default=None)
    ap.add_argument("--track", default=C.TRACK)
    ap.add_argument("--laps", type=int, default=3, help="how many episodes to show")
    ap.add_argument("--seed", type=int, default=0,
                    help="first episode seed; subsequent episodes use seed + 1, seed + 2, etc. (default: 0)")
    ap.add_argument("--obs-stats", help="override checkpoint normalization")
    a = ap.parse_args()
    from kartrl.experiment import checkpoint_context
    if a.laps < 1:
        ap.error("--laps must be positive")
    if a.seed < 0 or a.seed + a.laps - 1 > 2**32 - 1:
        ap.error("episode seeds must be between 0 and 4294967295")
    stats, metadata = checkpoint_context(a.path, a.obs_stats)

    env = make_env(track=a.track, use_ai=(a.kind == "ai"), render=True, obs_stats=stats,
                   guard_progress=metadata.get("guard_progress", False))
    try:
        policy = load_policy(a.kind, a.path, env)
        for ep in range(a.laps):
            seed = a.seed + ep
            env.action_space.seed(seed)
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(policy(obs))
                done = term or trunc
            print(f"episode {ep + 1} (seed={seed}): finished={bool(info['finished'])}, lap time={info['lap_time_s']:.1f}s")
    finally:
        env.close()
