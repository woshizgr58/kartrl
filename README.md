# KartRL: learning to race in SuperTuxKart with deep RL (CS 175)

Three agents on the same environment:

* **Double DQN**, written from scratch in PyTorch (`train_dqn.py`)
* **PPO**, from Stable-Baselines3 (`train_ppo.py`)
* **BC -> PPO**: behavior cloning on the game's built-in AI (`pretrain_bc.py`), then PPO

This folder includes the trained models, logs and results from the full experiment run
(`checkpoints/`, `runs/`, `results/`), so you can evaluate, plot and watch without retraining.

## Quick start (macOS, Linux or Windows; Python 3.10-3.13)

    python3 -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

    # watch a trained agent (opens a game window; first run downloads the game, ~1 GB)
    python watch.py --kind ppo --path checkpoints/ppo_s0/final.zip
    python watch.py --kind ai            # the game's built-in AI, for comparison

## Reproduce everything

    python tools/collect_demos.py --laps 30      # AI demos + normalization stats (already in data/)
    python tools/check_env.py                    # sanity checks + speed test
    bash run_all.sh                              # main matrix: PPO, DQN, BC->PPO, reward ablation x 3 seeds (Lighthouse, 150k steps)
    bash run_stretch.sh                          # harder track: Snowtuxpeak, 300k steps
    bash run_guard.sh                            # Snowtuxpeak again with the progress-jump guard (+ evaluation)
    bash run_eval.sh                             # evaluate all Lighthouse models + unseen Zen Garden
    bash run_eval_snow.sh                        # evaluate the Snowtuxpeak models
    python plot.py ppo dqn bcppo
    python plot.py ppo ppo_default --out results/reward_ablation.png
    python plot.py ppo_snow ppo_snow_guard dqn_snow --out results/snowtuxpeak.png
    python tools/summarize.py ppo dqn bcppo ppo_default ppo_snow ppo_snow_guard dqn_snow

On a Mac, prefix long runs with `caffeinate -i` so the laptop does not sleep.

## Layout

    kartrl/config.py         track, laps, stuck limit, file paths
    kartrl/env.py            make_env(): observation vector, 7 actions, reward, stuck detection,
                             optional progress-jump guard (guard_progress=True)
    tools/collect_demos.py   built-in AI demonstrations + observation normalization stats
    tools/check_env.py       sanity checks and speed test
    tools/summarize.py       mean/std tables and steps-to-90%-completion from the logs
    train_ppo.py             PPO (also BC -> PPO, reward ablation, --guard-progress)
    train_dqn.py             Double DQN from scratch
    pretrain_bc.py           behavior cloning
    evaluate.py              test episodes -> results/*.jsonl (always uses the progress guard)
    plot.py                  learning curves + results table
    watch.py                 watch an agent drive in a game window
    run_*.sh                 the exact experiment scripts used for the report

    data/          demos.npz, obs_stats.npz    (keep these: all models depend on obs_stats.npz)
    runs/          monitor.csv per run         (training logs used for the plots)
    checkpoints/   trained models              (final.zip / final.pt per run; bc_policy.pt)
    results/       evaluation files, summary tables, plots

## Note on the progress guard

On Snowtuxpeak one PPO seed learned to drive backwards over the start line: the game's
track distance wraps to almost a full lap, and the built-in reward pays about +99 in a
single step, more than an honest lap earns. `guard_progress=True` cancels any progress
jump larger than 20 m in one 0.1 s step. It does not change honest driving (checked on
Lighthouse and Snowtuxpeak policies). `evaluate.py` always uses it; training uses it only
with `--guard-progress`. The Lighthouse experiments were trained without it and never
triggered the exploit (every Lighthouse model finishes its laps honestly).

## Multi-track PPO: learning transferable driving

This pipeline trains one shared policy while choosing a training track uniformly at each
episode reset. It keeps the existing 152 observations and seven steering actions to isolate
the effect of training diversity. Braking, continuous controls, DAgger and randomized
starting positions remain future experiments. Generalization must be measured after training.

Run from this folder with the virtual environment active. `python tools/list_tracks.py`
prints installed track IDs. Here is a complete example with four training tracks,
Zen Garden for validation (already examined in the original project), and two other
tracks reserved for final testing. These example splits are not matched for difficulty.

### Collect normalization from training tracks only

```bash
python tools/collect_demos.py --tracks lighthouse snowtuxpeak hacienda sandtrack --laps 30 --random-episodes 10 --out-dir data/multitrack
```

Episode counts are per track. The collector saves combined demonstrations, per-example
track labels, and fixed statistics with their source track list. It preserves the original
`data/obs_stats.npz`. Choose a fresh output directory when repeating multi-track collection.
Do not include validation or test tracks in normalization data.

### Train

```bash
caffeinate -i python train_ppo.py --name ppo_multitrack --tracks lighthouse snowtuxpeak hacienda sandtrack --validation-tracks zengarden --test-tracks minigolf cornfield_crossing --obs-stats data/multitrack/obs_stats.npz --steps 1000000 --n-envs 4 --seed 0
```

Multi-track mode automatically enables the progress guard. Track lists must be unique
and disjoint. Normalization must come from exactly the training track set. Repeat with
`--seed 1` and `--seed 2` for independent runs. Existing run directories are rejected;
use a new name to repeat an experiment. The step budget is shared across tracks and
game copies, not allocated per track. On macOS, games run in isolated processes
that restart between episodes to avoid a native engine crash during race restart;
vector steps are collected sequentially. Linux uses parallel PPO workers. PPO completes whole rollouts, so actual steps can
slightly exceed the requested budget.

Every 50,000 steps, five episodes per validation track select `best.zip` by mean
completion, then worst-track completion, then completed-lap time. Validation also runs
at the end. Configure frequency and sample size with `--eval-every` and `--eval-episodes`.
Test tracks are recorded but never run during training or checkpoint selection.

Each `checkpoints/ppo_multitrack_s0/` directory contains:

- `final.zip`: final trained model.
- `best.zip`: best validation checkpoint, if validation tracks were supplied.
- `obs_stats.npz`: this model's frozen input normalization.
- `experiment.json`: track splits, seed, reward configuration and requested budget.
- `validation.jsonl`: per-track validation history.

Keep the statistics and manifest with the model when moving it. Watching and evaluation
load them automatically. Original checkpoints without manifests still use
`data/obs_stats.npz`. BC initialization requires identical normalization to the new run.

### Evaluate and watch

Once model and hyperparameter choices are fixed, run the held-out test:

```bash
python evaluate.py --kind ppo --path checkpoints/ppo_multitrack_s0/best.zip --label ppo_multitrack_s0 --split test --episodes 20 --out results/multitrack_test.jsonl
python tools/summarize_tracks.py results/multitrack_test.jsonl
python watch.py --kind ppo --path checkpoints/ppo_multitrack_s0/best.zip --track minigolf --laps 3
```

Use `--split train`, `--split validation`, or explicit `--tracks lighthouse snowtuxpeak`
for other evaluations. Rows include the manifest split, or `unspecified` for unlisted tracks.
Evaluation always uses the progress guard. Summaries write
`results/multitrack_summary/per_track.csv` and `generalization.csv`. They report each
track's completion, equal-weight mean completion across tracks, and worst-track completion.
Repeated label/track/split rows use the last evaluation, rather than inflating seed counts.
Across seeds, worst-track completion is the mean of each seed's minimum. Lap times use
successful laps only, so inspect completion first. Supply only the relevant JSONL files
to this summarizer to keep original and new experiments separate.

For a controlled baseline, train fresh single-track PPO with the same total budget,
`--guard-progress`, shared normalization and validation/test lists, but use
`--track lighthouse` (singular) and a different run name. This baseline intentionally
shares training-pool normalization; no held-out track contributes statistics. Compare
equal budgets before increasing the multi-track budget.

A target such as 90% completion on every held-out track across three seeds is an
acceptance criterion to test, not a guaranteed outcome.

### Check the implementation

```bash
python -m unittest discover -s tests -v
```

Tests cover reproducible track sampling, split leakage, checkpoint normalization,
per-track summaries and evaluation cleanup. A short training smoke test verifies the
pipeline but cannot establish driving quality.
