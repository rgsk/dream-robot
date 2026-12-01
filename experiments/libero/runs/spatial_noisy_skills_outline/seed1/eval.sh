#!/bin/bash
# seed 1 of the 94 run, step 3 of 3: official eval, 10 per task, 2 workers, local.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy PYTHONUNBUFFERED=1
MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py experiments/libero/runs/spatial_noisy_skills_outline/seed1 weights.pt 10 2 > experiments/libero/runs/spatial_noisy_skills_outline/seed1/rollout_weights.log 2>&1
echo EVAL_DONE >> experiments/libero/runs/spatial_noisy_skills_outline/seed1/rollout_weights.log
