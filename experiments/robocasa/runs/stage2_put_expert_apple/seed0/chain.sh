#!/bin/bash
# RoboCasa step 12b (2026-12-02): stage 2 'put' on the 100 expert apple demos (one kitchen, apple, cab_3, bare), from
# stage1_point_expert_apple (5k: 0.09 patches, 93% right). 20k compiled; in-run evals at the 5k snapshots on 20 fresh
# scene starts (eval_snapshots scene set, 4 workers). Local.
cd /home/rahul/Documents/codes/ml/dream-robot
export VERNE_COMPILE=1 VERNE_EVAL_WORKERS=4 PYTHONUNBUFFERED=1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import kitchen as K; K.stage2_job(Path('experiments/robocasa/runs/stage2_put_expert_apple/seed0'), Path('experiments/robocasa/runs/stage1_point_expert_apple/seed0'), 20000, 0, datasets=K.EXPERT_APPLE)" > experiments/robocasa/runs/stage2_put_expert_apple/seed0/job.log 2>&1
echo CHAIN_DONE >> experiments/robocasa/runs/stage2_put_expert_apple/seed0/job.log
