#!/bin/bash
# outline components, NO policy stage 1 (2026-12-01): the policy's video side starts untrained, no pointing loss
# (position 0); inputs = the frozen outline component model's 260 (outlines + grasp offset + gate > 0.3). 20k compiled.
# One step: training only; the eval is its own step.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S2=experiments/libero/runs/spatial_noisy_skills_outline_noinit/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('$S2'), None, Path('experiments/libero/runs/spatial_noisy_outline_model_10k/seed0'), 20000, 0, threshold=0.3, position=0.0)" > $S2/job.log 2>&1
