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

## Step 7 · noisy replays of the human demos (2026-12-01, scripts/noisy_replays.py; LIBERO's 63 -> 79 data)
- Each training demo (not the 5 held out) replayed once in its kitchen with the aim driver + one push (side / ahead /
  back / up / down, 10 steps, ~4-8 cm): 40% along the approach (the drift the human-only policy showed), 30% before
  the grasp, 30% before the release. Clock paused till the hand is back within 4 mm; labels = the held aims.
- Smoke (3 demos): an up-push before the release jammed the held object under the cabinet; the hand froze ~5 mm off
  the path and the clock never resumed (2 FAIL at the cap). Jam rule: still < 0.5 mm/step for 10 steps -> resume
  from the nearest path point. Then 6/6 kept.
- Full: 100 replays of 103 demos (110 tries; demos 33, 65, 79 failed twice), 22.8k rows (human 24.2k);
  approach 41 / grasp 35 / place 24. Jam rule used in 39 tries. 4 shards on 4 cores, 12.5 min (1 core: ~38 min).
  -> data/robocasa365/npz/PickPlaceCounterToCabinet_pretrain_noisy.npz (3.4 GB, not committed). Films (first 4):
  scratch_dec/robocasa/noisy/PickPlaceCounterToCabinet_pretrain_noisy/.

## Step 8 · stage 2 on human + noisy replays (2026-12-01, runs/stage2_put_noisy/seed0)
- As step 4 (from stage1_point_20k, 20k, point loss on), data = human 107 + noisy 100 (46.7k rows; val = the same
  5 human demos). VERNE_COMPILE=1 now in kitchen.stage2 too: 39-48 s / 1000 steps vs 60 uncompiled.
- Held-out action loss best 0.297 at 5k, then up to 0.588 at 20k (human-only 0.36 -> 0.755): milder overfit, same shape.
- Success (pretrain held-out 5 + target 5): 5k 0/10, 10k 0/10, 15k 0/10, final 0/10 (human-only 1, 0, 0, 0).
- Films (5k): target ep0 goes down to the jar (wrist view right on it), then rises to the cabinet EMPTY and wanders;
  pretrain ep0 heads up to the cabinet without picking anything. Reaches but doesn't grasp, then the put half runs.
- Read: replays add recovery around a path, not kitchens; each demo is its own kitchen (107 kitchens, 1 demo each),
  LIBERO had ~45 demos per scene. Target split = 10 kitchens x ~50 human demos = LIBERO's density.

## Step 9 · density only: target split, 25 demos per kitchen (2026-12-01, runs/stage2_put_target25/seed0)
- 250 human target demos (10 kitchens x 25) + the eval's 5 held out (to_npz.py --per-kitchen 25, 4 shards, 67k rows,
  9.9 GB). Stage 2 as step 4, compiled, 20k; held-out action best ~0.36, 0.457 at 20k; pointing 88% right.
- Evals (unseen kitchens / held-out demos in SEEN kitchens): 5k 1/5 0/5, 10k 0/5 0/5, 15k 0/5 1/5, final 0/5 0/5.
- Changed at once vs step 4: density (25 per kitchen), count (250 vs 107), eval (seen kitchens). Still ~0.
- Recorded data can't be narrowed: target = 106 object categories in 502 demos (most: fish 14), pretrain 68 in 108.
- Eval now on worker processes (eval_snapshots --workers, VERNE_EVAL_WORKERS): 366 s -> 101 s with 4.
- OOM at 23:19: 4 converters + 4 eval workers on 31 GB killed VS Code. ~4 heavy RoboCasa processes max at once.

## Step 10 · narrowed scene for a scripted expert (2026-12-01, scripts/scene_check.py)
- One kitchen (layout 1, style 1), one category (apple), only the start random. The task also picks the CABINET per
  episode (cab_main / cab_1 / cab_2 / cab_3 in 6 resets) -> pinned cab_id='cab_3_main_group'.
- Arm frame (controller origin): apple 0.37-0.57 m ahead, -0.17..+0.19 m side, 0.25 m up; shelf floor ~0.6 ahead,
  0.72 up; hand starts at (0.25, 0, 0.6). Robot base placement jitters a few cm per reset.

## Step 11 · scripted expert, apple in kitchen 1 (2026-12-02, scripts/expert.py; scene_check.make_env bare)
- Bare scene (user): clutter_mode 0 (the dataset's 1 put 3 glass cups in cab_3) + no task distractors; cab_3 pinned.
- v0 hand straight down to the shelf centre: stalled at full reach. v1 (human demos: release 0.43-0.57 ahead,
  0.74-0.83 up, gripper tilted 47-73 deg): tilt 55 deg while carrying, release 4 cm short of the centre: 3/10, but the
  7 fails had the apple ON the shelf: success also needs the gripper >= 25 cm away -> retreat home: 9/10, ~480 steps.
- v1c stall rule (< 2 mm in 5 steps = reached, tol 2 cm): ~250 steps (human pace), 8/10.
- v1d grasp twist by free-space rays + higher carry: 5/10 (turned grasps missed; rays blind to the hand body). Reverted.
- v1e (user): the apple starts UNDER the cabinet's front; lifting in place hit it. Close -> rise 5 cm -> back to
  25 cm before the shelf -> lift + tilt there -> in: **9/10**, ~260 steps, every lift 61-63 cm. Only fail: ep 7, the
  apple against the toaster (the hand body can't come down beside it).

## Step 12 · policy on the expert apple demos (2026-12-02, runs/stage1_point_expert_apple, stage2_put_expert_apple)
- Data: expert_demos.py, 100 successes of 120 tries (4 shards, env seeds 1-4, ~5 min), 25.2k rows.
- Stage 1 (user: 5k is enough, one apple + one shelf): 0.09 patches, 93% right in 2.5 min (human 20k: 0.47, 79%).
- Stage 2 from it, 20k compiled: held-out action 0.229 at 1k, 0.063-0.086 from 10k on, no climb (human best ~0.30).
- In-run evals crashed: CUDA OOM (training + 4 eval workers on the 8 GB 4060). Evals after training from now on.
- Eval (eval_snapshots scene set: 20 fresh starts, scene seeds 100000+, place = the expert's release spot):
  final weights **17/20** (expert 45/50). 3 fails ran to the 500-step cap. 55 s on 4 workers.
