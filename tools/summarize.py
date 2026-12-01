"""Turn the raw logs into the numbers used in the report.

1) Evaluation summary: mean +/- std across seeds of every agent in results/*.jsonl
   (labels like ppo_s0, ppo_s1, ppo_s2 are grouped as "ppo").
2) Sample efficiency: first training step where the 20-episode rolling lap completion
   rate reaches 90%, per run (from runs/<name>_s<seed>/monitor.csv).

Usage:  python tools/summarize.py ppo dqn bcppo ppo_default
Writes results/summary_eval.csv and results/summary_efficiency.csv
"""
import glob, json, os, re, sys
import numpy as np
import pandas as pd

names = sys.argv[1:]
os.makedirs("results", exist_ok=True)

# 1) evaluation summary
rows = [json.loads(line) for path in sorted(glob.glob("results/*.jsonl")) for line in open(path)]
ev = pd.DataFrame(rows)
ev["group"] = ev["label"].str.replace(r"_s\d+$", "", regex=True)
agg = ev.groupby(["group", "track"]).agg(
    runs=("label", "count"),
    completion_mean=("completion_rate", "mean"), completion_std=("completion_rate", "std"),
    lap_mean=("mean_lap_time_s", "mean"), lap_std=("mean_lap_time_s", "std"),
    best_lap=("best_lap_time_s", "min"),
    return_mean=("mean_return", "mean"), return_std=("mean_return", "std"),
).reset_index()
print(agg.round(2).to_string(index=False))
agg.round(3).to_csv("results/summary_eval.csv", index=False)

# 2) sample efficiency
eff = []
for name in names:
    for f in sorted(glob.glob(f"runs/{name}_s[0-9]*/monitor.csv")):
        df = pd.read_csv(f, comment="#")
        steps = df["l"].cumsum().to_numpy()
        rate = df["finished"].rolling(20, min_periods=20).mean().to_numpy()
        hit = np.where(rate >= 0.9)[0]
        seed = int(re.search(r"_s(\d+)/", f).group(1))
        last = df.tail(50)
        eff.append(dict(run=name, seed=seed,
                        steps_to_90pct=int(steps[hit[0]]) if len(hit) else None,
                        final_completion_last50=float(last["finished"].mean()),
                        final_lap_time_last50=float(last["lap_time_s"].mean()),
                        total_steps=int(steps[-1])))
eff = pd.DataFrame(eff)
print(eff.to_string(index=False))
eff.to_csv("results/summary_efficiency.csv", index=False)
if len(eff):
    print(eff.groupby("run")[["steps_to_90pct", "final_completion_last50", "final_lap_time_last50"]]
          .agg(["mean", "std"]).round(2).to_string())
