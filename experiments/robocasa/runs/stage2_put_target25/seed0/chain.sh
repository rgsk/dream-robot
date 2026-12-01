#!/bin/bash
# RoboCasa step 9 (2026-12-01): density only. Stage 2 'put' as step 4, on the target split: 25 human demos per kitchen
# x 10 kitchens (+ the eval's 5 held out). From stage1_point_20k, 20k, compiled; in-run evals at the 5k snapshots on
# 2 workers (target = held-out demos in seen kitchens, pretrain = unseen kitchens). Local, nothing else running.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_COMPILE=1 VERNE_EVAL_WORKERS=2 PYTHONUNBUFFERED=1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import kitchen as K; K.stage2_job(Path('experiments/robocasa/runs/stage2_put_target25/seed0'), Path('experiments/robocasa/runs/stage1_point_20k/seed0'), 20000, 0, datasets=K.TARGET25)" > experiments/robocasa/runs/stage2_put_target25/seed0/job.log 2>&1
echo CHAIN_DONE >> experiments/robocasa/runs/stage2_put_target25/seed0/job.log
