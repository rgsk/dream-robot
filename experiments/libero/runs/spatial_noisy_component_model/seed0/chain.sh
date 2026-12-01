#!/bin/bash
# component model (2026-12-01): stage 1 point (+ visibility per camera) + average-spot offset (human demos, near 16) +
# gate (close within 16 steps), 5k, free, compiled. Frozen afterwards; the components policy reads all of it.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_FRAMES_ON_CPU=1 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/spatial_noisy_component_model/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage1_job(Path('$S1'), 5000, 0, near=16, spot='mean', gate=True, seen=True)" > $S1/job.log 2>&1
