#!/bin/bash
# the 86 run (grasp-pretrained patches) with outline -> pointing everywhere (2026-12-01): init the points component
# model's own weights (point + visibility + grasp offset + gate; grasp heads kept), stage-2 side losses pointing 1 +
# grasp (offset to the average spot near the close + gate) 1; the 16 component inputs (bowl + plate points with
# visibility + grasp) to the ACTION side only. 20k compiled. One step: training only.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S2=experiments/libero/runs/spatial_noisy_skills_points_grasp_aux/seed0
M=experiments/libero/runs/spatial_noisy_component_model/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('$S2'), Path('$M'), Path('$M'), 20000, 0, threshold=0.3, position=1.0, outline=0.0, action_only=True, grasp_aux=1.0)" > $S2/job.log 2>&1
