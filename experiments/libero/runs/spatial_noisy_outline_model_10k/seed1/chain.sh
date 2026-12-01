#!/bin/bash
# seed 1 of the 94 run, step 1 of 3 (2026-12-01): outline component model, 10k, as seed 0 (outline, mean spot, gate). Local, compiled.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage1_job(Path('experiments/libero/runs/spatial_noisy_outline_model_10k/seed1'), 10000, 1, near=16, spot='mean', gate=True, outline=True)" > experiments/libero/runs/spatial_noisy_outline_model_10k/seed1/job.log 2>&1
echo CHAIN_DONE >> experiments/libero/runs/spatial_noisy_outline_model_10k/seed1/job.log
