#!/bin/bash
# components as inputs (2026-12-01): policy from the point-only stage 1 (spatial_point_free, as base 79 / grasp input 83),
# state + 16: live bowl + plate points with visibility (top, wrist) + grasp offset + gate, from the frozen component model
# (spatial_noisy_component_model). Training feeds the model's precomputed outputs (offset: the demo's own close + noise);
# gate > 0.3. 20k, compiled, no in-run evals -> rollout 10 per task.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
M=experiments/libero/runs/spatial_noisy_component_model/seed0
S2=experiments/libero/runs/spatial_noisy_skills_components/seed0
[ -f $S2/weights.pt ] || .venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('$S2'), Path('experiments/libero/runs/spatial_point_free/seed0'), Path('$M'), 20000, 0, threshold=0.3)" > $S2/job.log 2>&1 || exit 1
MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py $S2 weights.pt 10 2 > $S2/rollout_weights.log 2>&1
echo CHAIN_DONE >> $S2/job.log
