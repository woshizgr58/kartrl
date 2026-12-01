"""Part 6 of the guide: let the game's built-in AI drive, and record what it sees and does.

Saves two files:
  data/demos.npz      observations + the AI's action (as one of our 7 actions)
  data/obs_stats.npz  mean / std of every observation number (used to normalize)

Usage:  python tools/collect_demos.py --laps 30
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kartrl import make_env, ACTION_NAMES
from kartrl import config as C

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=30, help="number of AI laps to record")
    ap.add_argument("--random-episodes", type=int, default=10,
                    help="extra random-driving episodes, only used for normalization stats")
    ap.add_argument("--track", default=C.TRACK)
    ap.add_argument("--tracks", nargs="+", help="collect equal episode counts on each training track")
    ap.add_argument("--out-dir", help="separate directory for demos and normalization")
    a = ap.parse_args()
    if a.laps < 1 or a.random_episodes < 0:
        ap.error("--laps must be positive and --random-episodes nonnegative")
    tracks = a.tracks or [a.track]
    if len(tracks) != len(set(tracks)):
        ap.error("Tracks must be unique")
    out_dir = a.out_dir or ("data/multitrack" if a.tracks else "data")
    demos_path = os.path.join(out_dir, "demos.npz")
    stats_path = os.path.join(out_dir, "obs_stats.npz")
    if a.tracks and (os.path.exists(demos_path) or os.path.exists(stats_path)):
        ap.error("Output already exists; choose a fresh --out-dir")
    os.makedirs(out_dir, exist_ok=True)

    obs_list, act_list, extra, sample_tracks = [], [], [], []
    for track in tracks:
        # 1) the AI drives
        env = make_env(track=track, use_ai=True, normalize=False, guard_progress=True)
        for lap in range(a.laps):
            obs, info = env.reset(seed=lap)
            done = False
            while not done:
                label = info["expert_action"]          # what the AI is doing in this state
                obs_list.append(obs)
                obs, r, term, trunc, info = env.step(0)  # action ignored while the AI drives
                act_list.append(label)
                sample_tracks.append(track)
                done = term or trunc
            print(f"AI lap {lap + 1}/{a.laps}: finished={bool(term)}, lap time {info['lap_time_s']:.1f}s")
        env.close()

        # 2) a few random episodes, so the normalization also covers "bad driving" states
        env = make_env(track=track, use_ai=False, normalize=False, guard_progress=True)
        for ep in range(a.random_episodes):
            obs, _ = env.reset(seed=1000 + ep)
            done = False
            while not done:
                extra.append(obs)
                obs, r, term, trunc, _ = env.step(env.action_space.sample())
                done = term or trunc
        env.close()

    obs_arr = np.array(obs_list, dtype=np.float32)
    act_arr = np.array(act_list, dtype=np.int64)
    everything = np.concatenate([obs_arr, np.asarray(extra, dtype=np.float32).reshape(-1, obs_arr.shape[1])])
    mean = everything.mean(0)
    std = everything.std(0)
    std = np.where(std < 1e-6, 1.0, std)       # constant features: leave them unscaled

    np.savez_compressed(demos_path, obs=obs_arr, acts=act_arr, tracks=np.asarray(sample_tracks))
    np.savez(stats_path, mean=mean.astype(np.float32), std=std.astype(np.float32), tracks=np.asarray(tracks))
    counts = np.bincount(act_arr, minlength=len(ACTION_NAMES))
    print(f"saved {len(act_arr)} demo steps to {demos_path} and stats to {stats_path}")
    for name, c in zip(ACTION_NAMES, counts):
        print(f"  {name:12s} {c:6d}  ({100 * c / len(act_arr):.1f}%)")
