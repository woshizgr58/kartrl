"""Summarize explicit evaluation files without mixing in the original experiments."""
import argparse
import json
from pathlib import Path
import pandas as pd


def summarize(paths, out_dir):
    rows = [json.loads(line) for path in paths for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError('No evaluation results')
    df = pd.DataFrame(rows)
    if 'split' not in df:
        df['split'] = 'unspecified'
    df['split'] = df['split'].fillna('unspecified')
    # Repeating an evaluation must not silently increase the number of training seeds.
    df = df.drop_duplicates(['label', 'track', 'split'], keep='last')
    df['group'] = df['label'].str.replace(r'_s\d+$', '', regex=True)
    per_track = df.groupby(['group', 'split', 'track']).agg(
        runs=('label', 'count'), completion_mean=('completion_rate', 'mean'),
        completion_std=('completion_rate', 'std'), lap_mean=('mean_lap_time_s', 'mean'),
        lap_std=('mean_lap_time_s', 'std')).reset_index()
    # First aggregate equally across tracks within each checkpoint, then across seeds.
    per_run = df.groupby(['group', 'split', 'label']).agg(
        tracks=('track', 'nunique'), mean_completion=('completion_rate', 'mean'),
        worst_completion=('completion_rate', 'min')).reset_index()
    for _, group in df.groupby(['group', 'split']):
        sets = group.groupby('label')['track'].agg(lambda x: frozenset(x))
        if len(set(sets)) > 1:
            raise ValueError('All seeds in a group must evaluate the same tracks')
    overall = per_run.groupby(['group', 'split']).agg(
        runs=('label', 'count'), tracks=('tracks', 'first'),
        mean_completion=('mean_completion', 'mean'),
        mean_completion_std=('mean_completion', 'std'),
        worst_track_completion=('worst_completion', 'mean')).reset_index()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_track.to_csv(out / 'per_track.csv', index=False)
    overall.to_csv(out / 'generalization.csv', index=False)
    print(per_track.to_string(index=False))
    print(overall.to_string(index=False))
    return per_track, overall


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+')
    parser.add_argument('--out-dir', default='results/multitrack_summary')
    args = parser.parse_args()
    summarize(args.files, args.out_dir)
