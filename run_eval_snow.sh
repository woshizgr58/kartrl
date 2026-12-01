#!/bin/bash
# Evaluate the Snowtuxpeak (harder track) models + the built-in AI there.
set -e
for s in 0 1 2; do
  python evaluate.py --kind ppo --path checkpoints/ppo_snow_s$s/final.zip --label ppo_snow_s$s --track snowtuxpeak --out results/eval_snow.jsonl
done
python evaluate.py --kind dqn --path checkpoints/dqn_snow_s0/final.pt --label dqn_snow_s0 --track snowtuxpeak --out results/eval_snow.jsonl
python evaluate.py --kind ai --label ai_snow --track snowtuxpeak --out results/eval_snow.jsonl
echo SNOW EVAL DONE
