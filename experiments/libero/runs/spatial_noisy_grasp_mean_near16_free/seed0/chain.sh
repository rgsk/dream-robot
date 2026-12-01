#!/bin/bash
# average-spot grasp head (2026-12-01): human + noisy replays (as spatial_skills_noisy_local, 79/100); grasp labels on
# human demos only = the task's average grip on the bowl (data/libero/grasp_spots.json), offset only (no steps), near 16
# stage 1 point + grasp (5k, free). Stage 2 only after the stage-1 check.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/spatial_noisy_grasp_mean_near16_free/seed0
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage1_job(Path('$S1'), 5000, 0, near=16, spot='mean')" > $S1/job.log 2>&1
