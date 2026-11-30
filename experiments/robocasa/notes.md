# RoboCasa365 with the LIBERO recipe

## Step 0 · data (2026-11-21)
- Task PickPlaceCounterToCabinet. Downloaded (scripts/download_datasets.py, envs/robocasa/src/robocasa/datasets/v1.0):
  human pretrain 108 eps (161-309 steps), MimicGen 9,880 (173-321), human target 502 (148-638). 20 Hz, 3 cameras
  256 px (left, right, wrist). Films: scratch_nov/robocasa/demos/ (scripts/film_demos.py).
- Actions: 12 numbers; arm OSC_POSE deltas in the robot BASE frame (0.05 m / 0.5 rad), gripper, base 4 (nonzero on
  2% of steps, median travel 0.5 mm per episode), control mode (constant). So effectively a fixed arm, as LIBERO.

## Step 1 · replay check (2026-11-22, scripts/replay_check.py)
- One target demo (ep 0, honey bottle, 246 steps): recorded commands success, path 0.6 mm; option-B aim poses
  driven from the live hand success, path 0.1 mm. Controller goal mode 'achieved' (delta from the live hand).
- Decision (user): one passing demo is enough; aim poses work here. Full 3 x 10 check skipped.

## Step 2 · object split + benchmark rules (2026-11-23; docs/benchmarking/*.md, kitchen_object_utils.py)
- Objects: 198 categories, 3,134 instances. Split is WITHIN each category: pretrain = all but the last ≤5 (at least
  half), target = the rest (1,232). Target = unseen INSTANCES of seen categories -> a word per category is enough
  for the pointer (narrow CLIP with a category vocabulary).
- Scenes: pretrain split = 2,500 kitchens + pretrain objects; target split = 10 disjoint kitchens + target objects.
  Target human demos are recorded IN the target split (their dataset_meta: obj split target, layouts 1-10).
- Leaderboard = multi-task benchmark: train on human pretrain data only (300 tasks x 100 demos), eval in PRETRAIN
  scenes, 50 rollouts per task. Published baselines (atomic-seen): DP 15.7, pi0 34.6, pi0.5 39.6, GR00T N1.5 43.0.
- Foundation-model benchmark: pretrain (human 300 tasks + MimicGen 60 atomic) then fine-tune on target human demos;
  eval in TARGET scenes.
- (Correction: eval_utils.py's split 'B' + 5 layouts is an older protocol, not v1.0's.)

## Step 3 · stage 1: follow a point (2026-11-23, kitchen.stage1_job; runs/stage1_point*)
- Input: current + FIRST-frame left/right/wrist (6 x 64 tokens); points = marks on first-frame patches (slot A pick,
  B put), every camera where the item is visible; no jitter. Target: the item's centre in each current camera.
- 5k steps: chance (right 0.33) until step 3000, then a jump; ended err 0.72 patches, right 0.71.
- 20k steps: err 0.47, right 0.79 (flat from 13k; train loss 0.01 = memorising ~100 kitchens). Still items (place,
  cab, distr_cab) 0.2-0.3 = LIBERO level; the moving obj 0.6-0.8 (side), 1.4 (wrist). Wall-blind cams 0.78 / 72%.

## Step 4 · stage 2: put (2026-11-23, kitchen.stage2_job; runs/stage2_put/seed0)
- From stage1_point_20k; 'put' + obj point (A) + place point (B), all visible cams; option-B aim chunks; + position
  loss. 20k steps, ~20 min. Eval = demo scenes (scripts/eval_snapshots.py): reset to the demo, its first-frame points
  (place = where the demo's object came to rest); 5 held-out pretrain + 5 target scenes, 500 steps.
- Held-out action loss: best 0.36 at 6-9k, then up to 0.75-0.84 at 20k (overfitting). Pointing kept (0.45, 0.80).
- Success: 5k 1/10 (target 1/5), 10k 0/10, 15k 0/10, final 0/10. Films: arm wanders into contorted poses.
- Check (scratch_nov/robocasa/sim_vs_npz.py): the eval's images, joints, hand match the training row exactly; the
  first chunk is sensible (aims within 1-6 cm of the demo's). So no plumbing bug: it drifts off the demo path and
  can't recover. 107 human demos, each a new kitchen, are too few (as LIBERO human-only, before the expert demos).

## Step 5 · stage 1: outlines (2026-11-30, kitchen_outline.stage1_job; runs/stage1_outline/seed0)
- Idea: give / predict the object's SHAPE, not a point (does shape help grasping? stage 2 later, after expert demos).
- Outlines from the sim's segmentation render (scripts/masks_npz.py): per row, object, camera a 32 x 32 grid of
  4 px cells, visible surface only. Objects obj, distr_counter, distr_cab; place stays a point; cab dropped; no
  random camera dropping (all first-frame marks given, as stage 2 will).
- 20k steps, ~13 min (4060). Held-out IoU 0.33 (flat from 12k; train loss still falling = memorising, as points).
  obj IoU L/R/W 0.22/0.24/0.39; distr_cab (still) 0.66/0.54; obj centre err 1.00/0.52/0.96 patches (point run
  0.61/0.76/1.36). Wrist outlines of the held object good; small side-camera objects often missed or misplaced.
- place point err 0.94/0.81 vs point run 0.21/0.23: much worse. Open: why (fewer place examples? no cab twin?).

## Step 6 · stage 2 on the outline model (2026-11-30, kitchen_outline.stage2_job; runs/stage2_put_outline/seed0)
- As step 4, but slot A = obj's first-frame outline, slot B = place point. 20k steps; eval scripts/eval_snapshots.py
  (picks the outline Runner from meta.json 'variant').
- Success (pretrain held-out 5 + target 5): 5k 0/10, 10k 0/10, 15k 0/10, final 1/10 (target 1/5). Point run: 1/10,
  0, 0, 0. Same as points = both ~0 on 107 human demos; no read on shape until the expert demos.
