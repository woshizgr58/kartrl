#!/bin/bash
# Stretch goal: the harder Snowtuxpeak track (300k steps per run).
set -e
for s in 0 1 2; do
  python train_ppo.py --name ppo_snow --track snowtuxpeak --seed $s --steps 300000 --n-envs 4
done
python train_dqn.py --name dqn_snow --track snowtuxpeak --seed 0 --steps 300000 --eps-duration 100000 --learning-starts 5000
echo STRETCH DONE
