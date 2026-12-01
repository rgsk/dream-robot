#!/bin/bash
# grasp model for the grasp-input policy (2026-12-01): stage 1 point + average-spot offset (human demos, near 16) +
# gate (close within 16 steps, every training row), 5k, free. Frozen afterwards; the policy reads it at rollout.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_FRAMES_ON_CPU=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/spatial_noisy_grasp_model_gate/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage1_job(Path('$S1'), 5000, 0, near=16, spot='mean', gate=True)" > $S1/job.log 2>&1
