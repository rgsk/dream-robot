#!/bin/bash
# input-off checks on the components policy: plate points off, then bowl points off (eval only)
cd /home/rahul/Documents/codes/ml/dream-robot
S2=experiments/libero/runs/spatial_noisy_skills_components/seed0
for o in plate bowl; do
  VERNE_COMPONENTS_OFF=$o VERNE_LIBERO_SUITE=libero_spatial_noisy MUJOCO_GL=egl PYTHONUNBUFFERED=1 envs/libero/.venv/bin/python experiments/libero/scripts/rollout.py $S2 weights.pt 10 2 > $S2/rollout_weights_off$o.log 2>&1
done
echo OFFS_DONE >> $S2/rollout_weights_offbowl.log
