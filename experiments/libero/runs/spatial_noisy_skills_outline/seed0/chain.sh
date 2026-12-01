#!/bin/bash
# outline components (2026-12-01): outline component model 10k (5k run was still improving: IoU 0.72 / 0.67) ->
# policy from the point-only stage 1 (as the 90 / 91 runs), state + 260 (bowl, plate outlines 8 x 8 x top, wrist +
# grasp offset + gate) from the frozen model, gate > 0.3, 20k -> rollout 10 per task. Compiled.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_LIBERO_SUITE=libero_spatial_noisy VERNE_SNAPSHOT_EVERY=5000 VERNE_FRAMES_ON_CPU=1 VERNE_EVAL=0 VERNE_COMPILE=1 PYTHONUNBUFFERED=1
S1=experiments/libero/runs/spatial_noisy_outline_model_10k/seed0
S2=experiments/libero/runs/spatial_noisy_skills_outline/seed0
[ -f $S1/weights.pt ] || .venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage1_job(Path('$S1'), 10000, 0, near=16, spot='mean', gate=True, outline=True)" > $S1/job.log 2>&1 || exit 1
[ -f $S2/weights.pt ] || .venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import libero_grasp as G; G.stage2_components_job(Path('$S2'), Path('experiments/libero/runs/spatial_point_free/seed0'), Path('$S1'), 20000, 0, threshold=0.3)" > $S2/job.log 2>&1 || exit 1
MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py $S2 weights.pt 10 2 > $S2/rollout_weights.log 2>&1
echo CHAIN_DONE >> $S2/job.log
