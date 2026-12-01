#!/bin/bash
# as spatial_noisy_skills_points_grasp_aux (84) but the 16 component inputs on BOTH sides again (2026-12-01): init the
# points component model's own weights (grasp heads kept), side losses pointing 1 + grasp (offset + gate) 1. vs the
# 90 / 91 runs (no grasp side loss, point-only stage 1 init). 20k compiled. One step: training only.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S2=experiments/libero/runs/spatial_noisy_skills_points_grasp_aux_both/seed0
M=experiments/libero/runs/spatial_noisy_component_model/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('$S2'), Path('$M'), Path('$M'), 20000, 0, threshold=0.3, position=1.0, outline=0.0, action_only=False, grasp_aux=1.0)" > $S2/job.log 2>&1
