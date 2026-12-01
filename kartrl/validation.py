"""Select checkpoints using held-out validation completion, never test tracks."""
import json
from pathlib import Path
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class TrackValidationCallback(BaseCallback):
    def __init__(self, tracks, obs_stats, directory, every=50000, episodes=5):
        super().__init__()
        self.tracks, self.obs_stats = tracks, obs_stats
        self.directory = Path(directory)
        self.every, self.episodes = every, episodes
        self.next_eval = every
        self.best = None
        self.last_eval = -1

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval = self.num_timesteps + self.every
        self._evaluate()
        return True

    def _on_training_end(self):
        # The final gradient update happens after the last step callback.
        self._evaluate()

    def _evaluate(self):
        self.last_eval = self.num_timesteps
        from evaluate import evaluate_track
        policy = lambda obs: int(self.model.predict(obs, deterministic=True)[0])
        rows = [evaluate_track('ppo', None, t, self.episodes, obs_stats=self.obs_stats,
                               policy=policy) for t in self.tracks]
        rates = [r['completion_rate'] for r in rows]
        # Completion dominates speed. Missing lap times never look like fast laps.
        lap_times = [r['mean_lap_time_s'] for r in rows if r['mean_lap_time_s'] is not None]
        score = (float(np.mean(rates)), min(rates), -float(np.mean(lap_times)) if lap_times else -float('inf'))
        with (self.directory / 'validation.jsonl').open('a') as f:
            f.write(json.dumps({'steps': self.num_timesteps, 'tracks': rows}) + '\n')
        self.logger.record('validation/mean_completion', score[0])
        self.logger.record('validation/worst_completion', score[1])
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(str(self.directory / 'best'))
        return True
