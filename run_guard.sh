#!/bin/bash
# Snowtuxpeak again, with the progress-jump guard that blocks the backwards-over-the-line exploit.
set -e
for s in 0 1 2; do
  python train_ppo.py --name ppo_snow_guard --track snowtuxpeak --guard-progress --seed $s --steps 300000 --n-envs 4
done
for s in 0 1 2; do
  python evaluate.py --kind ppo --path checkpoints/ppo_snow_guard_s$s/final.zip --label ppo_snow_guard_s$s --track snowtuxpeak --out results/eval_snow.jsonl
done
echo GUARD DONE
