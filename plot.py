"""Part 10 of the guide: learning curves (mean +/- std over seeds) and a results table.

Usage:
  python plot.py ppo dqn bcppo            # compares runs/ppo_s*, runs/dqn_s*, runs/bcppo_s*
  python plot.py ppo ppo_default --out results/reward_ablation.png
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+", help="run names without the _s<seed> suffix")
ap.add_argument("--out", default="results/learning_curves.png")
ap.add_argument("--window", type=int, default=20, help="rolling average over this many episodes")
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)

panels = [("r", "Episode return"), ("finished", "Lap completion rate"), ("lap_time_s", "Lap time (s), finished laps only")]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for name in a.names:
    files = sorted(glob.glob(f"runs/{name}_s[0-9]*/monitor.csv"))
    if not files:
        print(f"no runs found for {name}")
        continue
    runs = [pd.read_csv(f, comment="#") for f in files]
    end = min(df["l"].sum() for df in runs)
    grid = np.linspace(0, end, 300)
    for ax, (col, title) in zip(axes, panels):
        curves = []
        for df in runs:
            x = df["l"].cumsum().to_numpy()
            y = df[col].rolling(a.window, min_periods=1).mean().to_numpy()
            ok = ~np.isnan(y)
            curves.append(np.interp(grid, x[ok], y[ok]) if ok.sum() > 1 else np.full_like(grid, np.nan))
        curves = np.array(curves)
        mean, std = np.nanmean(curves, 0), np.nanstd(curves, 0)
        line, = ax.plot(grid, mean, label=f"{name} ({len(runs)} seeds)")
        ax.fill_between(grid, mean - std, mean + std, alpha=0.2, color=line.get_color())
for ax, (_, title) in zip(axes, panels):
    ax.set_title(title)
    ax.set_xlabel("environment steps")
    ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout()
plt.savefig(a.out, dpi=150)
print(f"saved {a.out}")

# results table from evaluate.py (all results/*.jsonl files)
rows = [json.loads(line) for path in sorted(glob.glob("results/*.jsonl")) for line in open(path)]
if rows:
    table = pd.DataFrame(rows)[["label", "track", "completion_rate", "mean_lap_time_s",
                                "best_lap_time_s", "mean_return", "mean_progress_m"]]
    print(table.round(2).to_string(index=False))
    table.round(2).to_csv("results/eval_table.csv", index=False)
