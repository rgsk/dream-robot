#!/bin/bash
# outline everywhere, no pointing (2026-12-01): init the outline-only stage 1 (head kept), stage-2 outline loss weight 1,
# position 0; inputs = the frozen outline component model's 260 (outlines + grasp offset + gate > 0.3), training on its
# precomputed outputs (offset: the demo's own close + noise). = the 94 run with pointing replaced by outlines.
# 20k compiled. One step: training only.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S2=experiments/libero/runs/spatial_noisy_skills_outline_full/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('$S2'), Path('experiments/libero/runs/spatial_outline_only/seed0'), Path('experiments/libero/runs/spatial_noisy_outline_model_10k/seed0'), 20000, 0, threshold=0.3, position=0.0, outline=1.0)" > $S2/job.log 2>&1
