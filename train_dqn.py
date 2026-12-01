"""Part 8 of the guide: Double DQN, written from scratch in PyTorch (Lecture 10).

Pieces: Q-network, experience replay, target network, epsilon-greedy exploration,
Huber loss, and the Double-DQN target (online net picks the next action,
target net scores it).

Example:  python train_dqn.py --seed 0 --steps 500000
"""
import argparse, csv, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from kartrl import make_env
from kartrl import config as C


class QNetwork(nn.Module):
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Fixed-size circular buffer of (obs, action, reward, next_obs, done)."""

    def __init__(self, capacity, obs_dim):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.actions = np.zeros(capacity, np.int64)
        self.rewards = np.zeros(capacity, np.float32)
        self.dones = np.zeros(capacity, np.float32)
        self.capacity, self.i, self.full = capacity, 0, False

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.i], self.actions[self.i], self.rewards[self.i] = obs, action, reward
        self.next_obs[self.i], self.dones[self.i] = next_obs, done
        self.i = (self.i + 1) % self.capacity
        self.full = self.full or self.i == 0

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.capacity if self.full else self.i, batch_size)
        to = lambda x: torch.as_tensor(x[idx], device=device)
        return to(self.obs), to(self.actions), to(self.rewards), to(self.next_obs), to(self.dones)


def linear_epsilon(step, start=1.0, end=0.05, duration=100_000):
    return max(end, start - (start - end) * step / duration)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dqn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--reward-mode", default="shaped", choices=["shaped", "default"])
    ap.add_argument("--buffer", type=int, default=200_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--train-every", type=int, default=4)
    ap.add_argument("--target-update", type=int, default=2_000, help="copy online -> target every N steps")
    ap.add_argument("--eps-duration", type=int, default=100_000)
    ap.add_argument("--track", default=None, help="override the track in kartrl/config.py")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run = f"{a.name}_s{a.seed}"
    os.makedirs(f"runs/{run}", exist_ok=True)
    os.makedirs(f"checkpoints/{run}", exist_ok=True)
    writer = SummaryWriter(f"tb/{run}")
    log_file = open(f"runs/{run}/monitor.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["r", "l", "finished", "lap_time_s", "progress_m"])

    env = make_env(track=a.track or C.TRACK, reward_mode=a.reward_mode)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n
    q = QNetwork(obs_dim, n_actions).to(device)
    q_target = QNetwork(obs_dim, n_actions).to(device)
    q_target.load_state_dict(q.state_dict())
    optimizer = torch.optim.Adam(q.parameters(), lr=a.lr)
    buffer = ReplayBuffer(a.buffer, obs_dim)

    obs, _ = env.reset(seed=a.seed)
    ep_return, ep_len, episodes, t0 = 0.0, 0, 0, time.time()
    for step in range(a.steps):
        # 1) choose an action: random with probability epsilon, otherwise greedy
        eps = linear_epsilon(step, duration=a.eps_duration)
        if random.random() < eps:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = int(q(torch.as_tensor(obs, device=device)[None]).argmax())

        # 2) act and store the transition
        next_obs, reward, terminated, truncated, info = env.step(action)
        # bootstrap through time-outs; only a real ending (finished lap) has no future value
        buffer.add(obs, action, reward, next_obs, float(terminated))
        obs = next_obs
        ep_return += reward
        ep_len += 1

        if terminated or truncated:
            episodes += 1
            log.writerow([ep_return, ep_len, info["finished"], info["lap_time_s"], info["progress_m"]])
            log_file.flush()
            writer.add_scalar("charts/episodic_return", ep_return, step)
            writer.add_scalar("charts/finished", info["finished"], step)
            writer.add_scalar("charts/epsilon", eps, step)
            if episodes % 20 == 0:
                print(f"step {step:>8d} | episode {episodes:>5d} | return {ep_return:6.1f} | "
                      f"finished {bool(info['finished'])} | eps {eps:.2f} | {step / (time.time() - t0):.0f} steps/s")
            obs, _ = env.reset()
            ep_return, ep_len = 0.0, 0

        # 3) learn from a random batch of past transitions
        if step >= a.learning_starts and step % a.train_every == 0:
            o, act, r, o2, d = buffer.sample(a.batch_size, device)
            with torch.no_grad():
                best_next = q(o2).argmax(dim=1, keepdim=True)                 # online net chooses
                next_value = q_target(o2).gather(1, best_next).squeeze(1)     # target net evaluates
                target = r + a.gamma * (1.0 - d) * next_value
            predicted = q(o).gather(1, act[:, None]).squeeze(1)
            loss = F.smooth_l1_loss(predicted, target)                        # Huber loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            optimizer.step()
            if step % 1000 == 0:
                writer.add_scalar("losses/td_loss", loss.item(), step)
                writer.add_scalar("losses/q_values", predicted.mean().item(), step)

        # 4) refresh the target network now and then
        if step % a.target_update == 0:
            q_target.load_state_dict(q.state_dict())
        if step > 0 and step % 100_000 == 0:
            torch.save(q.state_dict(), f"checkpoints/{run}/q_{step}.pt")

    torch.save(q.state_dict(), f"checkpoints/{run}/final.pt")
    env.close()
    print(f"done. model saved to checkpoints/{run}/final.pt")
