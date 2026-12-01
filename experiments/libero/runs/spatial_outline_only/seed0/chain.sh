#!/bin/bash
# outline-only POLICY stage 1 (2026-12-01): no pointing anywhere. Video side trained on the 8 x 8 outline loss only
# (human rows with masks), 10k, compiled; init for the outline components policy with position=0 in stage 2.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_FRAMES_ON_CPU=1 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/spatial_outline_only/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.outline_stage1_job(Path('$S1'), 10000, 0)" > $S1/job.log 2>&1
