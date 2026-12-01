#!/bin/bash
# RoboCasa step 12a (2026-12-02): stage 1 (follow a point) on the 100 expert apple demos only (one kitchen, apple,
# cab_3, bare): 5k steps (user: only an apple and a shelf to point at; the human-data stage 1 needed 20k). Local.
cd /home/rahul/Documents/codes/ml/dream-robot
export PYTHONUNBUFFERED=1
.venv/bin/python -c "from pathlib import Path; from dream_robot.policies.verne import kitchen as K; K.stage1_job(Path('experiments/robocasa/runs/stage1_point_expert_apple/seed0'), 5000, 0, datasets=K.EXPERT_APPLE)" > experiments/robocasa/runs/stage1_point_expert_apple/seed0/job.log 2>&1
echo CHAIN_DONE >> experiments/robocasa/runs/stage1_point_expert_apple/seed0/job.log
