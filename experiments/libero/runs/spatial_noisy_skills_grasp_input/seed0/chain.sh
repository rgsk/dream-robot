#!/bin/bash
# grasp as an INPUT (2026-12-01): policy from the point-only stage 1 (spatial_point_free, as the base 79/100), state +
# [offset, gate]; training feeds the demo's own close (+0.5 cm noise), rollout the frozen grasp model's average spot
# (spatial_noisy_grasp_model_gate) when its gate > 0.3. 20k, no grasp loss, no in-run evals -> rollout 10 per task.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 PYTHONUNBUFFERED=1
GM=experiments/libero/runs/spatial_noisy_grasp_model_gate/seed0
S2=experiments/libero/runs/spatial_noisy_skills_grasp_input/seed0
[ -f $S2/weights.pt ] || .venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_input_job(Path('$S2'), Path('experiments/libero/runs/spatial_point_free/seed0'), Path('$GM'), 20000, 0, threshold=0.3)" > $S2/job.log 2>&1 || exit 1
MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py $S2 weights.pt 10 2 > $S2/rollout_weights.log 2>&1
echo CHAIN_DONE >> $S2/job.log
