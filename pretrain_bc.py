"""Part 9 of the guide: behavior cloning. Teach the PPO policy network to copy the built-in AI.

Reads data/demos.npz (from tools/collect_demos.py), trains with cross-entropy,
and saves the network weights to checkpoints/bc_policy.pt.

Usage:  python pretrain_bc.py --epochs 30
"""
import argparse, os
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from kartrl import ACTION_NAMES
from kartrl import config as C
from kartrl.env import OBS_DIM
from train_ppo import PPO_KWARGS


class SpacesOnly(gym.Env):
    """A fake env with the same spaces as the real one, so we can build a PPO model offline."""
    observation_space = spaces.Box(-10.0, 10.0, (OBS_DIM,), np.float32)
    action_space = spaces.Discrete(len(ACTION_NAMES))

    def reset(self, seed=None, options=None):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, True, False, {}


def normalize(obs):
    stats = np.load(C.OBS_STATS)
    return np.clip((obs - stats["mean"]) / stats["std"], -10, 10).astype(np.float32)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/bc_policy.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    data = np.load(C.DEMOS)
    obs, acts = normalize(data["obs"]), data["acts"]
    n_val = len(acts) // 10                               # last 10% = validation (never trained on)
    train_idx, val_idx = np.arange(len(acts) - n_val), np.arange(len(acts) - n_val, len(acts))
    print(f"{len(train_idx)} training samples, {len(val_idx)} validation samples")

    policy = PPO("MlpPolicy", SpacesOnly(), seed=a.seed, **PPO_KWARGS).policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

    def accuracy(idx):
        with torch.no_grad():
            o, _ = policy.obs_to_tensor(obs[idx])
            pred = policy.get_distribution(o).distribution.probs.argmax(1).cpu().numpy()
        return (pred == acts[idx]).mean()

    for epoch in range(a.epochs):
        perm = np.random.permutation(train_idx)
        losses = []
        for i in range(0, len(perm), 256):
            batch = perm[i:i + 256]
            o, _ = policy.obs_to_tensor(obs[batch])
            target = torch.as_tensor(acts[batch], device=policy.device)
            loss = -policy.get_distribution(o).log_prob(target).mean()   # cross-entropy
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch % 5 == 0 or epoch == a.epochs - 1:
            print(f"epoch {epoch:3d}  loss {np.mean(losses):.3f}  "
                  f"train acc {accuracy(train_idx):.3f}  val acc {accuracy(val_idx):.3f}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(policy.state_dict(), a.out)
    print(f"saved BC policy to {a.out}")
