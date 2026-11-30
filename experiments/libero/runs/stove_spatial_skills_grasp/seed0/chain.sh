#!/bin/bash
# grasp component (2026-11-30): as stove_spatial_skills_5050_local (109/140) + the grasp head (libero_grasp.py):
# stage 1 point + grasp (5k, free) -> stage 2 + grasp loss (20k, free, in-run evals at 5k, 10k, 15k, final) -> rollout, 10 per task x 14
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=stove_spatial_5050 VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/stove_spatial_grasp_free/seed0
S2=experiments/libero/runs/stove_spatial_skills_grasp/seed0
[ -f $S1/weights.pt ] || .venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage1_job(Path('$S1'), 5000, 0)" > $S1/job.log 2>&1 || exit 1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_job(Path('$S2'), Path('$S1'), 20000, 0)" > $S2/job.log 2>&1 || exit 1
MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py $S2 weights.pt 10 2 > $S2/rollout_weights.log 2>&1
