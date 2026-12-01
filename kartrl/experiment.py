"""Checkpoint metadata and normalization shared by training, watching and evaluation."""
import json
from pathlib import Path
from . import config as C


def checkpoint_context(path=None, obs_stats=None):
    directory = Path(path).parent if path else None
    manifest = directory / 'experiment.json' if directory else None
    metadata = json.loads(manifest.read_text()) if manifest and manifest.exists() else {}
    if obs_stats is None:
        obs_stats = str(directory / metadata['obs_stats']) if metadata else C.OBS_STATS
    if not Path(obs_stats).is_file():
        raise FileNotFoundError(f'Observation statistics not found: {obs_stats}')
    return obs_stats, metadata


def track_split(track, metadata):
    for split in ('train', 'validation', 'test'):
        if track in metadata.get(f'{split}_tracks', []):
            return split
    return 'unspecified'


def validate_splits(train, validation, test):
    groups = [train, validation, test]
    for group in groups:
        if len(group) != len(set(group)):
            raise ValueError('Track lists must not contain duplicates')
    for i, group in enumerate(groups):
        for other in groups[i + 1:]:
            if set(group) & set(other):
                raise ValueError('Training, validation and test tracks must be disjoint')
