#!/bin/bash
# wait for the PickPlaceCounterToCabinet download to exit, then film 4 MimicGen + 4 target-human demos
cd /home/rahul/Documents/codes/ml/dream-robot
while pgrep -f "download_datasets.py --tasks PickPlaceCounterToCabinet" > /dev/null; do sleep 30; done
D=envs/robocasa/src/robocasa/datasets/v1.0
python3 experiments/robocasa/scripts/film_demos.py $D/pretrain/atomic/PickPlaceCounterToCabinet/20250819/mg/demo/2025-08-20-21-56-25/lerobot scratch_nov/robocasa/demos/counter_to_cabinet_mimicgen 4
python3 experiments/robocasa/scripts/film_demos.py $D/target/atomic/PickPlaceCounterToCabinet/20250811/lerobot scratch_nov/robocasa/demos/counter_to_cabinet_human_target 4
echo '------ FINISHED ------'
