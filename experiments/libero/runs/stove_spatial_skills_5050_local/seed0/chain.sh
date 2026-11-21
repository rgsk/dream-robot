#!/bin/bash
# stove_spatial_5050 (2026-11-21): stage 1 (5k, free) -> stage 2 (20k, free, in-run evals at 5k, 10k, 15k, final) -> rollout, 10 per task x 14
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=stove_spatial_5050 VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 PYTHONUNBUFFERED=1
[ -f experiments/libero/runs/stove_spatial_point_free/seed0/weights.pt ] || .venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero; libero.stage1_job(Path('experiments/libero/runs/stove_spatial_point_free/seed0'), 5000, 0, 'free')" > experiments/libero/runs/stove_spatial_point_free/seed0/job.log 2>&1 || exit 1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero; libero.stage2_job(Path('experiments/libero/runs/stove_spatial_skills_5050_local/seed0'), Path('experiments/libero/runs/stove_spatial_point_free/seed0'), 20000, 0, 'free')" > experiments/libero/runs/stove_spatial_skills_5050_local/seed0/job.log 2>&1 || exit 1
MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py experiments/libero/runs/stove_spatial_skills_5050_local/seed0 weights.pt 10 2 > experiments/libero/runs/stove_spatial_skills_5050_local/seed0/rollout_weights.log 2>&1
