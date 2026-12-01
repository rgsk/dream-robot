#!/bin/bash
# RoboCasa step 8 (2026-12-01): stage 2 'put' as step 4 (stage2_put: 1/10), on human + noisy replays. From
# stage1_point_20k, 20k steps, in-run evals at the 5k snapshots (as step 4). Local, compiled (~39 s / 1000 steps vs 60).
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_COMPILE=1 PYTHONUNBUFFERED=1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import kitchen as K; K.stage2_job(Path('experiments/robocasa/runs/stage2_put_noisy/seed0'), Path('experiments/robocasa/runs/stage1_point_20k/seed0'), 20000, 0, datasets=K.NOISY)" > experiments/robocasa/runs/stage2_put_noisy/seed0/job.log 2>&1
echo CHAIN_DONE >> experiments/robocasa/runs/stage2_put_noisy/seed0/job.log
