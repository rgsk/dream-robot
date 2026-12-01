#!/bin/bash
# outline in the policy's patches only + grasp input (2026-12-01): init the outline-only stage 1 (spatial_outline_only,
# head kept), stage 2 with the outline loss (weight 1) in place of pointing (position 0); the only input = grasp offset +
# gate (training: the demo's own close + 0.5 cm noise, true gate within 16; rollout: the frozen outline component
# model's grasp heads, gate > 0.3). 20k compiled. One step: training only.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S2=experiments/libero/runs/spatial_noisy_skills_outline_aux_grasp/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_input_job(Path('$S2'), Path('experiments/libero/runs/spatial_outline_only/seed0'), Path('experiments/libero/runs/spatial_noisy_outline_model_10k/seed0'), 20000, 0, threshold=0.3, position=0.0, outline=1.0)" > $S2/job.log 2>&1
