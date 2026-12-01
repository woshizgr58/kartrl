import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import gymnasium as gym
import numpy as np
from kartrl.env import KartWrapper, OBS_DIM
from kartrl.experiment import checkpoint_context, validate_splits, track_split
from tools.summarize_tracks import summarize
from evaluate import evaluate_track


class FakeGame(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (OBS_DIM,), np.float32)
    action_space = gym.spaces.Discrete(7)
    default_track = 'a'
    def reset(self, **kwargs):
        self.current_track = self.default_track
        return np.zeros(OBS_DIM, np.float32), {}


class MultiTrackTests(unittest.TestCase):
    def test_sampling_is_seeded_and_reaches_both_tracks(self):
        env = KartWrapper(FakeGame(), normalize=False, tracks=['a', 'b'])
        with patch('kartrl.env.obs_to_vector', side_effect=lambda o: o):
            first = [env.reset(seed=42)[1]['track']]
            first += [env.reset()[1]['track'] for _ in range(30)]
            second = [env.reset(seed=42)[1]['track']]
            second += [env.reset()[1]['track'] for _ in range(30)]
        self.assertEqual(first, second)
        self.assertEqual(set(first), {'a', 'b'})

    def test_episode_restart_closes_old_game_and_keeps_track_sampling(self):
        from unittest.mock import Mock
        first, second = FakeGame(), FakeGame()
        first.close = Mock()
        factory = Mock(return_value=second)
        env = KartWrapper(first, normalize=False, tracks=['b'], restart_factory=factory)
        with patch('kartrl.env.obs_to_vector', side_effect=lambda o: o):
            env.reset(seed=0)
            factory.assert_not_called()
            _, info = env.reset()
        first.close.assert_called_once()
        factory.assert_called_once()
        self.assertEqual(info['track'], 'b')
        self.assertIs(env.env, second)

    def test_splits_reject_leakage_and_duplicates(self):
        validate_splits(['a'], ['b'], ['c'])
        for groups in [(['a'], ['a'], []), (['a', 'a'], [], []), (['a'], ['b'], ['b'])]:
            with self.assertRaises(ValueError):
                validate_splits(*groups)

    def test_checkpoint_uses_bundled_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            np.savez(p / 'obs_stats.npz', mean=np.zeros(OBS_DIM), std=np.ones(OBS_DIM))
            (p / 'experiment.json').write_text(json.dumps({'obs_stats': 'obs_stats.npz', 'train_tracks': ['a']}))
            stats, meta = checkpoint_context(p / 'final.zip')
            self.assertEqual(stats, str(p / 'obs_stats.npz'))
            self.assertEqual(track_split('a', meta), 'train')
            self.assertEqual(track_split('b', meta), 'unspecified')
            (p / 'obs_stats.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                checkpoint_context(p / 'final.zip')

    def test_summary_deduplicates_and_keeps_weak_tracks(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'eval.jsonl'
            rows = [dict(label='ppo_s0', track=t, split='test', completion_rate=r,
                         mean_lap_time_s=40 if r else None) for t, r in [('a', 1), ('b', 0), ('a', 1)]]
            p.write_text('\n'.join(json.dumps(r) for r in rows))
            per_track, overall = summarize([p], tmp)
            self.assertEqual(len(per_track), 2)
            self.assertEqual(overall.iloc[0]['mean_completion'], .5)
            self.assertEqual(overall.iloc[0]['worst_track_completion'], 0)
            self.assertEqual(overall.iloc[0]['runs'], 1)

    def test_validation_selects_completion_before_speed(self):
        from kartrl.validation import TrackValidationCallback
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            callback = TrackValidationCallback(['heldout'], 'unused', tmp, every=10)
            callback.model = Mock()
            callback.model.logger = Mock()
            for completion, lap in [(0.5, 20), (1.0, 40), (0.5, 10)]:
                with patch('evaluate.evaluate_track', return_value={
                        'completion_rate': completion, 'mean_lap_time_s': lap}) as evaluate:
                    callback._evaluate()
                    self.assertEqual(evaluate.call_args.args[2], 'heldout')
            self.assertEqual(callback.model.save.call_count, 2)
            self.assertEqual(callback.best[0], 1.0)

    def test_evaluation_closes_game_on_policy_error(self):
        game = FakeGame()
        with patch('evaluate.make_env', return_value=game), patch.object(game, 'close') as close:
            with self.assertRaises(RuntimeError):
                evaluate_track('ppo', None, 'a', policy=lambda obs: (_ for _ in ()).throw(RuntimeError('test')))
            close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
