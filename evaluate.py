"""Part 10 of the guide: evaluate a trained agent on fresh episodes and save the results.

Examples:
  python evaluate.py --kind ppo --path checkpoints/ppo_s0/final.zip --label ppo_s0
  python evaluate.py --kind dqn --path checkpoints/dqn_s0/final.pt  --label dqn_s0
  python evaluate.py --kind bc  --path checkpoints/bc_policy.pt     --label bc
  python evaluate.py --kind random --label random
  python evaluate.py --kind ai --label builtin_ai
Add --track zengarden to test on a track the agent never trained on.
"""
import argparse, json, os
import numpy as np
import torch
from stable_baselines3 import PPO
from kartrl import make_env
from kartrl import config as C


def load_policy(kind, path, env):
    if kind == "ppo":
        model = PPO.load(path, device="cpu")
        return lambda obs: int(model.predict(obs, deterministic=True)[0])
    if kind == "bc":
        from pretrain_bc import SpacesOnly
        from train_ppo import PPO_KWARGS
        model = PPO("MlpPolicy", SpacesOnly(), device="cpu", **PPO_KWARGS)
        model.policy.load_state_dict(torch.load(path, map_location="cpu"))
        return lambda obs: int(model.predict(obs, deterministic=True)[0])
    if kind == "dqn":
        from train_dqn import QNetwork
        q = QNetwork(env.observation_space.shape[0], env.action_space.n)
        q.load_state_dict(torch.load(path, map_location="cpu"))
        q.eval()
        def act(obs):
            with torch.no_grad():
                return int(q(torch.as_tensor(obs)[None]).argmax())
        return act
    if kind in ("random", "ai"):
        return lambda obs: env.action_space.sample()   # ignored by the env when the AI drives
    raise ValueError(kind)



def evaluate_track(kind, path, track, n_episodes=20, label="evaluation", render=False,
                   obs_stats=C.OBS_STATS, policy=None):
    if n_episodes < 1:
        raise ValueError("n_episodes must be positive")
    env = make_env(track=track, use_ai=(kind == "ai"), render=render, guard_progress=True, obs_stats=obs_stats)
    try:
        policy = policy or load_policy(kind, path, env)

        episodes = []
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=10_000 + ep)     # evaluation seeds differ from training
            total, done = 0.0, False
            while not done:
                obs, r, term, trunc, info = env.step(policy(obs))
                total += r
                done = term or trunc
            episodes.append(dict(ret=total, finished=info["finished"],
                                 lap_time_s=info["lap_time_s"], progress_m=info["progress_m"]))

    finally:
        env.close()

    laps = [e["lap_time_s"] for e in episodes if e["finished"]]
    summary = dict(
        label=label, kind=kind, track=track, episodes=n_episodes,
        mean_return=float(np.mean([e["ret"] for e in episodes])),
        completion_rate=float(np.mean([e["finished"] for e in episodes])),
        mean_lap_time_s=float(np.mean(laps)) if laps else None,
        best_lap_time_s=float(np.min(laps)) if laps else None,
        mean_progress_m=float(np.mean([e["progress_m"] for e in episodes])),
    )
    return summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ppo", "dqn", "bc", "random", "ai"])
    ap.add_argument("--path", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--track", default=C.TRACK)
    ap.add_argument("--render", action="store_true", help="open a window and watch")
    ap.add_argument("--out", default="results/eval.jsonl",
                    help="results file (use your own, e.g. results/eval_kevin.jsonl, to avoid Git conflicts)")
    ap.add_argument("--tracks", nargs="+", help="evaluate each listed track")
    ap.add_argument("--split", choices=["train", "validation", "test"], help="tracks from checkpoint manifest")
    ap.add_argument("--obs-stats", help="override checkpoint normalization")
    a = ap.parse_args()
    from kartrl.experiment import checkpoint_context, track_split
    if a.episodes < 1:
        ap.error("--episodes must be positive")
    if a.split and a.tracks:
        ap.error("choose --split or --tracks")
    stats, metadata = checkpoint_context(a.path, a.obs_stats)
    tracks = metadata.get(f"{a.split}_tracks", []) if a.split else (a.tracks or [a.track])
    if not tracks:
        ap.error("No tracks configured for this split")
    summaries = []
    for track in tracks:
        row = evaluate_track(a.kind, a.path, track, a.episodes, a.label, a.render, stats)
        row["split"] = track_split(track, metadata)
        summaries.append(row)
        print(json.dumps(row, indent=2))
    print("Mean track completion:", np.mean([r["completion_rate"] for r in summaries]))
    print("Worst track completion:", min(r["completion_rate"] for r in summaries))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for row in summaries:
            f.write(json.dumps(row) + "\n")

