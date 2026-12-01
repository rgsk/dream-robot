#!/bin/bash
# seed 1 of the 94 run, step 2 of 3 (2026-12-01): policy from the point-only stage 1 (seed0 init, as the 90/91 runs),
# outline + grasp inputs from the frozen seed-1 outline model, pointing loss on, gate > 0.3, 20k. Local, compiled.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('experiments/libero/runs/spatial_noisy_skills_outline/seed1'), Path('experiments/libero/runs/spatial_point_free/seed0'), Path('experiments/libero/runs/spatial_noisy_outline_model_10k/seed1'), 20000, 1, threshold=0.3)" > experiments/libero/runs/spatial_noisy_skills_outline/seed1/job.log 2>&1
echo CHAIN_DONE >> experiments/libero/runs/spatial_noisy_skills_outline/seed1/job.log
