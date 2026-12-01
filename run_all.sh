#!/bin/bash
# Runs every main experiment (Lighthouse, 150k steps per run, 3 seeds).
# On a Mac:  caffeinate -i bash run_all.sh
set -e
STEPS=150000
python pretrain_bc.py
for s in 0 1 2; do
  python train_ppo.py --name ppo --seed $s --steps $STEPS --n-envs 4
  python train_dqn.py --name dqn --seed $s --steps $STEPS --eps-duration 50000 --learning-starts 5000
  python train_ppo.py --name bcppo --seed $s --steps $STEPS --n-envs 4 --init checkpoints/bc_policy.pt --lr 1e-4
  python train_ppo.py --name ppo_default --reward-mode default --seed $s --steps $STEPS --n-envs 4
done
echo ALL DONE
