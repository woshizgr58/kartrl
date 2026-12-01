#!/bin/bash
# Evaluate every Lighthouse model + baselines on 20 test episodes each.
set -e
python evaluate.py --kind random --label random
python evaluate.py --kind ai --label builtin_ai
python evaluate.py --kind bc --path checkpoints/bc_policy.pt --label bc
for s in 0 1 2; do
  python evaluate.py --kind ppo --path checkpoints/ppo_s$s/final.zip --label ppo_s$s
  python evaluate.py --kind dqn --path checkpoints/dqn_s$s/final.pt --label dqn_s$s
  python evaluate.py --kind ppo --path checkpoints/bcppo_s$s/final.zip --label bcppo_s$s
  python evaluate.py --kind ppo --path checkpoints/ppo_default_s$s/final.zip --label ppo_default_s$s
done
# generalization: Lighthouse-trained PPO on the unseen Zen Garden track (+ the AI there for reference)
for s in 0 1 2; do
  python evaluate.py --kind ppo --path checkpoints/ppo_s$s/final.zip --label ppo_on_zen_s$s --track zengarden --out results/eval_generalization.jsonl
done
python evaluate.py --kind ai --label ai_zen --track zengarden --out results/eval_generalization.jsonl
echo EVAL DONE
