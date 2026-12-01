#!/bin/bash
# average-spot grasp head, stage 2 (2026-12-01): from spatial_noisy_grasp_mean_near16_free (stage 1: last-8-step
# grasp 0.9 cm held out vs 2.3 for per-demo labels) -> stage 2 + grasp loss (20k, free) -> rollout, 10 per task.
# Compare: spatial_skills_noisy_local 79/100 (no grasp head); spatial_noisy_skills_grasp_release_near16 75 (per-demo labels + release)
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/spatial_noisy_grasp_mean_near16_free/seed0
S2=experiments/libero/runs/spatial_noisy_skills_grasp_mean_near16/seed0
[ -f $S2/weights.pt ] || .venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_job(Path('$S2'), Path('$S1'), 20000, 0, near=16, spot='mean')" > $S2/job.log 2>&1 || exit 1
MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py $S2 weights.pt 10 2 > $S2/rollout_weights.log 2>&1
echo CHAIN_DONE >> $S2/job.log
