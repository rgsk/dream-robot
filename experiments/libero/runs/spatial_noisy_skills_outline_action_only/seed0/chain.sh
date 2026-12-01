#!/bin/bash
# outlines everywhere, inputs to the ACTION side only (2026-12-01): as spatial_noisy_skills_outline_full (88) but the
# video side gets the 260 component inputs as zeros (patches = the policy's own vision only). Init the outline-only
# stage 1 (head kept), stage-2 outline loss 1, position 0, outline component model 10k, gate > 0.3. 20k compiled.
# One step: training only.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S2=experiments/libero/runs/spatial_noisy_skills_outline_action_only/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('$S2'), Path('experiments/libero/runs/spatial_outline_only/seed0'), Path('experiments/libero/runs/spatial_noisy_outline_model_10k/seed0'), 20000, 0, threshold=0.3, position=0.0, outline=1.0, action_only=True)" > $S2/job.log 2>&1
