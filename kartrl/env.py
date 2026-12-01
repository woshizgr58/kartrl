"""The SuperTuxKart environment used by every script in this project.

make_env() returns a standard Gymnasium environment with:
  * observation: one flat vector of numbers (track ahead, speed, items, ...)
  * action: one of 7 driving commands (see ACTIONS)
  * reward: the game's built-in progress reward, optionally with extra shaping
  * episode end: lap finished (terminated) or time limit / stuck (truncated)
"""
import os
import sys
from functools import partial
import warnings

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pystk2_gymnasium import AgentSpec

from . import config as C

# ---------------------------------------------------------------------------
# Actions. Acceleration is always full; the agent only decides how to steer.
# In SuperTuxKart, steer < 0 turns LEFT and steer > 0 turns RIGHT.
# ---------------------------------------------------------------------------
ACTIONS = [
    # (name,        steer, drift)
    ("straight",     0.0, 0),
    ("left",        -0.5, 0),
    ("right",        0.5, 0),
    ("hard left",   -1.0, 0),
    ("hard right",   1.0, 0),
    ("drift left",  -1.0, 1),
    ("drift right",  1.0, 1),
]
ACTION_NAMES = [a[0] for a in ACTIONS]
MAX_STEP_PROGRESS = 20.0   # metres; a kart covers about 3 m per 0.1 s step, so more is a glitch


def ai_action_to_index(ai_action):
    """Map the built-in AI's action (continuous steer + drift) to our nearest action index."""
    steer = float(np.asarray(ai_action["steer"]).ravel()[0])
    drift = int(np.asarray(ai_action["drift"]).ravel()[0])
    if drift:
        return 5 if steer < 0 else 6
    if steer < -0.6:
        return 3
    if steer < -0.2:
        return 1
    if steer > 0.6:
        return 4
    if steer > 0.2:
        return 2
    return 0


# ---------------------------------------------------------------------------
# Observations: turn the game's dictionary of readings into one fixed-size vector.
# All positions are relative to the kart: x = left, y = up, z = forward.
# ---------------------------------------------------------------------------
VECTOR_KEYS = ["center_path", "center_path_distance", "front", "velocity",
               "max_steer_angle", "skeed_factor", "energy"]          # 13 numbers
N_PATHS = 8         # track segments ahead of the kart (current one first)
N_ITEMS = 5         # nearest item boxes / bananas / etc.
NUM_ITEM_TYPES = 7
ONE_HOT_KEYS = {"jumping": 2, "phase": 4, "powerup_type": 11}
OBS_DIM = 13 + N_PATHS * 9 + N_ITEMS * (3 + NUM_ITEM_TYPES) + sum(ONE_HOT_KEYS.values())  # 152


def _one_hot(index, n):
    v = np.zeros(n, dtype=np.float32)
    v[int(index)] = 1.0
    return v


def obs_to_vector(obs):
    parts = [np.asarray(obs[k], dtype=np.float32).ravel() for k in VECTOR_KEYS]

    # the next N_PATHS track segments: start point, end point, width, distances
    paths = np.zeros((N_PATHS, 9), dtype=np.float32)
    for i in range(min(N_PATHS, len(obs["paths_start"]))):
        paths[i] = np.concatenate([np.ravel(obs["paths_start"][i]), np.ravel(obs["paths_end"][i]),
                                   np.ravel(obs["paths_width"][i]), np.ravel(obs["paths_distance"][i])])
    parts.append(paths.ravel())

    # the N_ITEMS nearest items: position + one-hot type
    items = np.zeros((N_ITEMS, 3 + NUM_ITEM_TYPES), dtype=np.float32)
    if len(obs["items_position"]) > 0:
        pos = np.array([np.ravel(p) for p in obs["items_position"]], dtype=np.float32)
        nearest = np.argsort(np.linalg.norm(pos, axis=1))[:N_ITEMS]
        for row, j in enumerate(nearest):
            items[row, :3] = pos[j]
            items[row, 3:] = _one_hot(obs["items_type"][j], NUM_ITEM_TYPES)
    parts.append(items.ravel())

    for key, n in ONE_HOT_KEYS.items():
        parts.append(_one_hot(obs[key], n))

    vec = np.concatenate(parts)
    return np.nan_to_num(vec, nan=0.0, posinf=1e3, neginf=-1e3).astype(np.float32)


class KartWrapper(gym.Wrapper):
    def __init__(self, env, use_ai=False, reward_mode="shaped", normalize=True, guard_progress=False,
                 obs_stats=C.OBS_STATS, tracks=None, restart_factory=None):
        super().__init__(env)
        self.restart_factory = restart_factory
        self.has_reset = False
        self.tracks = tuple(tracks or ())
        self.track_rng = np.random.default_rng()
        self.use_ai = use_ai
        # guard_progress: cancel impossible jumps in track distance. Without it, an agent can
        # drive backwards over the start line, the game's distance wraps to ~a full lap, and the
        # built-in reward pays ~+99 in one step (reward hacking found on Snowtuxpeak).
        self.guard_progress = guard_progress
        self.reward_mode = reward_mode
        self.action_space = spaces.Discrete(len(ACTIONS))

        self.mean, self.std = None, None
        if normalize:
            if os.path.exists(obs_stats):
                with np.load(obs_stats) as stats:
                    self.mean, self.std = stats["mean"], stats["std"]
                if (self.mean.shape != (OBS_DIM,) or self.std.shape != (OBS_DIM,)
                        or not np.all(np.isfinite(self.mean))
                        or not np.all(np.isfinite(self.std)) or np.any(self.std <= 0)):
                    raise ValueError(f"Invalid observation statistics: {obs_stats}")
            else:
                warnings.warn(f"{obs_stats} not found: observations are NOT normalized. "
                              "Run tools/collect_demos.py first.")
        bound = 10.0 if self.mean is not None else np.inf
        self.observation_space = spaces.Box(-bound, bound, (OBS_DIM,), np.float32)

    def _process(self, obs):
        vec = obs_to_vector(obs)
        if self.mean is not None:
            vec = np.clip((vec - self.mean) / self.std, -10.0, 10.0).astype(np.float32)
        return vec

    def reset(self, *, seed=None, options=None):
        if self.has_reset and self.restart_factory is not None:
            self.env.close()
            self.env = self.restart_factory()
        self.has_reset = True
        if self.tracks:
            if seed is not None:
                self.track_rng = np.random.default_rng(seed)
            # pystk2-gymnasium reads default_track when reset_race builds the race.
            self.env.unwrapped.default_track = str(self.track_rng.choice(self.tracks))
        obs, info = self.env.reset(seed=seed, options=options)
        info["track"] = self.env.unwrapped.current_track
        self.t = 0
        self.best_distance = 0.0
        self.last_distance = 0.0
        self.position = 0.0
        self.no_progress = 0
        if self.use_ai:
            info["expert_action"] = ai_action_to_index(obs["action"])
        return self._process(obs), info

    def step(self, action):
        steer, drift = ACTIONS[int(action)][1:]
        game_action = {
            "acceleration": np.array([1.0], dtype=np.float32),
            "steer": np.array([steer], dtype=np.float32),
            "brake": 0, "drift": drift, "fire": 0, "nitro": 0, "rescue": 0,
        }
        obs, reward, terminated, truncated, info = self.env.step(game_action)
        self.t += 1

        # progress bookkeeping (info["distance"] = metres driven along the track)
        raw = float(info["distance"])
        jump = raw - self.last_distance
        self.last_distance = raw
        if self.guard_progress and abs(jump) > MAX_STEP_PROGRESS:
            reward -= 0.1 * jump      # cancel the built-in reward for the impossible jump
            jump = 0.0                # and do not count it as movement
        self.position += jump         # distance along the track, counting only real movement
        distance = self.position if self.guard_progress else raw
        if distance > self.best_distance + 0.1:
            self.best_distance = distance
            self.no_progress = 0
        else:
            self.no_progress += 1
        stuck = (not terminated) and self.no_progress >= C.STUCK_STEPS

        if self.reward_mode == "shaped":
            half_width = float(np.ravel(obs["paths_width"][0])[0]) / 2.0 if len(obs["paths_width"]) else 5.0
            off_center = abs(float(np.asarray(obs["center_path_distance"]).ravel()[0]))
            if off_center > half_width:      # outside the track edges
                reward -= 0.1
            if stuck:
                reward -= 2.0
        # reward_mode == "default": keep the game's built-in reward unchanged

        info["track"] = self.env.unwrapped.current_track
        info["finished"] = float(terminated)
        info["stuck"] = float(stuck)
        info["lap_time_s"] = self.t * C.STEP_SECONDS if terminated else float("nan")
        info["progress_m"] = self.best_distance
        if self.use_ai:
            info["expert_action"] = ai_action_to_index(obs["action"])
        return self._process(obs), float(reward), terminated, truncated or stuck, info


def make_env(track=C.TRACK, use_ai=False, reward_mode="shaped", normalize=True, render=False,
             in_worker=False, guard_progress=False, obs_stats=C.OBS_STATS, tracks=None):
    """in_worker=True when the env is created inside a SubprocVecEnv worker process
    (the game then runs in that worker instead of starting yet another process)."""
    # The macOS engine can segfault in RichPresence when restarting a race.
    # Isolate each episode in a fresh native process on that platform.
    restart = sys.platform == "darwin" and not in_worker
    factory = partial(gym.make,
        "supertuxkart/full-v0",
        agent=AgentSpec(use_ai=use_ai),
        num_kart=C.NUM_KART,
        track=track,
        laps=C.LAPS,
        render_mode="human" if render else None,
        use_subprocess=not in_worker,
    )
    env = factory()
    requested = list(tracks or [track])
    unknown = set(requested) - set(env.unwrapped.TRACKS)
    if unknown:
        env.close()
        raise ValueError(f"Unknown tracks: {sorted(unknown)}")
    return KartWrapper(env, use_ai=use_ai, reward_mode=reward_mode, normalize=normalize,
                       guard_progress=guard_progress, obs_stats=obs_stats, tracks=tracks,
                       restart_factory=factory if restart else None)
