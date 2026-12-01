"""Parts 7 and 9 of the guide: train a PPO agent (Stable-Baselines3).

Examples:
  python train_ppo.py --seed 0                                  # PPO from scratch
  python train_ppo.py --name bcppo --seed 0 --init checkpoints/bc_policy.pt   # BC -> PPO
  python train_ppo.py --name ppo_default --reward-mode default --seed 0      # reward ablation
"""
import argparse, os, json, shutil, sys
from pathlib import Path
from functools import partial
import numpy as np
from kartrl import config as C
from kartrl.experiment import validate_splits, checkpoint_context
from kartrl.validation import TrackValidationCallback
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback
from kartrl import make_env

PPO_KWARGS = dict(
    n_steps=256,          # steps per env before each update (x n_envs = batch of experience)
    batch_size=512,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=[256, 256]),
)


def build_vec_env(n_envs, reward_mode, log_dir=None, track=None, guard_progress=False, tracks=None, obs_stats=C.OBS_STATS):
    # macOS uses independent game subprocesses, recreated on episode reset.
    parallel = n_envs > 1 and sys.platform != "darwin"
    kwargs = dict(reward_mode=reward_mode, in_worker=parallel, guard_progress=guard_progress,
                  tracks=tracks, obs_stats=obs_stats)
    if track:
        kwargs["track"] = track
    fns = [partial(make_env, **kwargs) for _ in range(n_envs)]
    venv = SubprocVecEnv(fns, start_method="spawn") if parallel else DummyVecEnv(fns)
    return VecMonitor(venv, filename=log_dir, info_keywords=("finished", "lap_time_s", "progress_m", "track"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="ppo", help="run name (folder under runs/ and checkpoints/)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000, help="total environment steps")
    ap.add_argument("--n-envs", type=int, default=8, help="game copies (parallel workers on Linux)")
    ap.add_argument("--reward-mode", default="shaped", choices=["shaped", "default"])
    ap.add_argument("--init", default=None, help="BC weights (checkpoints/bc_policy.pt) to start from")
    ap.add_argument("--lr", type=float, default=PPO_KWARGS["learning_rate"])
    ap.add_argument("--track", default=None, help="override the track in kartrl/config.py")
    ap.add_argument("--guard-progress", action="store_true",
                    help="cancel impossible progress jumps (fixes the drive-backwards-over-the-line exploit)")
    ap.add_argument("--tracks", nargs="+", help="sample a training track each episode")
    ap.add_argument("--validation-tracks", nargs="+", default=[])
    ap.add_argument("--test-tracks", nargs="+", default=[], help="record only; never used for training/selection")
    ap.add_argument("--obs-stats", default=C.OBS_STATS)
    ap.add_argument("--eval-every", type=int, default=50000, help="environment steps between validation checks")
    ap.add_argument("--eval-episodes", type=int, default=5, help="episodes per validation track")
    a = ap.parse_args()
    if a.track and a.tracks:
        ap.error("choose --track or --tracks")
    if min(a.steps, a.n_envs, a.eval_every, a.eval_episodes) < 1:
        ap.error("steps, environments and evaluation counts must be positive")
    tracks = a.tracks or [a.track or C.TRACK]
    validate_splits(tracks, a.validation_tracks, a.test_tracks)
    if not Path(a.obs_stats).is_file():
        ap.error("Collect observation statistics first")
    if a.tracks:
        with np.load(a.obs_stats) as stats:
            if "tracks" not in stats or set(stats["tracks"].tolist()) != set(tracks):
                ap.error("Multi-track normalization must be collected from exactly the training tracks")
    if a.init:
        init_stats, _ = checkpoint_context(a.init)
        with np.load(init_stats) as old, np.load(a.obs_stats) as new:
            if not all(np.array_equal(old[k], new[k]) for k in ("mean", "std")):
                ap.error("BC initialization and training must use identical observation normalization")
    guard = a.guard_progress or bool(a.tracks)


    run = f"{a.name}_s{a.seed}"
    log_dir = os.path.join("runs", run) + "/"
    directory = Path("checkpoints") / run
    if directory.exists() or Path(log_dir).exists():
        ap.error(f"Run {run} already exists; use a new --name to preserve its models and logs")
    directory.mkdir(parents=True)
    os.makedirs(log_dir)
    shutil.copyfile(a.obs_stats, directory / "obs_stats.npz")
    stats_path = str(directory / "obs_stats.npz")
    metadata = dict(train_tracks=tracks, validation_tracks=a.validation_tracks,
                    test_tracks=a.test_tracks, obs_stats="obs_stats.npz", guard_progress=guard,
                    seed=a.seed, requested_steps=a.steps, reward_mode=a.reward_mode,
                    action_set="seven_steering_actions", learning_rate=a.lr)
    (directory / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")

    venv = build_vec_env(a.n_envs, a.reward_mode, log_dir, track=tracks[0], guard_progress=guard,
                         tracks=tracks if a.tracks else None, obs_stats=stats_path)
    model = PPO("MlpPolicy", venv, seed=a.seed, verbose=1, tensorboard_log="tb",
                **{**PPO_KWARGS, "learning_rate": a.lr})
    if a.init:
        model.policy.load_state_dict(torch.load(a.init, map_location=model.device))
        print(f"loaded starting weights from {a.init}")

    checkpoint = CheckpointCallback(save_freq=max(1, 100_000 // a.n_envs),
                                    save_path=os.path.join("checkpoints", run), name_prefix="ppo")
    callbacks = [checkpoint]
    if a.validation_tracks:
        callbacks.append(TrackValidationCallback(a.validation_tracks, stats_path, directory,
                                                a.eval_every, a.eval_episodes))
    try:
        model.learn(total_timesteps=a.steps, callback=callbacks, tb_log_name=run)
        model.save(str(directory / "final"))
        metadata["actual_steps"] = model.num_timesteps
        (directory / "experiment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    finally:
        venv.close()
    print(f"done. model saved to checkpoints/{run}/final.zip")
