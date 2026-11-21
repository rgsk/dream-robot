#!/bin/bash
# wait for training's done:, then the official 100 (rollout.py) and the per-step agreement with the expert
cd /home/rahul/Documents/codes/ml/dream-robot
until grep -qE "^done:|Traceback" experiments/libero/runs/spatial_skills_human_expert_5050_local/seed0/job.log; do sleep 30; done
grep -q "^done:" experiments/libero/runs/spatial_skills_human_expert_5050_local/seed0/job.log || exit 1
VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl PYTHONUNBUFFERED=1 envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py experiments/libero/runs/spatial_skills_human_expert_5050_local/seed0 weights.pt 10 2 > experiments/libero/runs/spatial_skills_human_expert_5050_local/seed0/rollout_weights.log 2>&1
VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl PYTHONUNBUFFERED=1 envs/libero/.venv/bin/python experiments/libero/scripts/expert_agreement.py experiments/libero/runs/spatial_skills_human_expert_5050_local/seed0 weights.pt 10 > experiments/libero/runs/spatial_skills_human_expert_5050_local/seed0/agreement.log 2>&1
