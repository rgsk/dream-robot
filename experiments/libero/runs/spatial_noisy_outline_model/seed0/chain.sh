#!/bin/bash
# outline component model (2026-12-01): stage 1 outline head (8 x 8 per camera, linear, BCE on the mask fractions, human
# rows) in place of the point + average-spot grasp offset (near 16) + gate, 5k, compiled. Frozen afterwards.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_FRAMES_ON_CPU=1 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/spatial_noisy_outline_model/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage1_job(Path('$S1'), 5000, 0, near=16, spot='mean', gate=True, outline=True)" > $S1/job.log 2>&1
