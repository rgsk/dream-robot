# LIBERO

Next rung (2026-11-20): one Verne policy on many short LIBERO-90 skills; the LLM (MCP) chains them for
LIBERO-10's long tasks. Published LIBERO numbers are saturated (~97-99% for big VLAs, trained per suite on the
test tasks); ours is a different protocol: skills -> chained long tasks, small model from scratch.

## Step 1 · install + film demos
- envs/libero/setup.sh: Python 3.11 venv, hf-libero (robosuite 1.4.0, mujoco 3.8.1); torch 2.7.1 hard-linked from
  RoboCasa's venv (uv's cache couldn't reuse it, 3.5 GB at 0.1 MB/s otherwise); repo-local LIBERO config
  (envs/libero/config/, LIBERO_CONFIG_PATH) since ~/.libero points at robot-vla. Object assets: ~/.cache/libero
  (was a partial copy, completed from HF: 586 files, 409 MB).
- Data: data/libero/libero_90/, 3 tasks of 50 human demos each (HF yifengzhu-hf/LIBERO-datasets):
  open the top drawer (67-177 steps, mean 95), turn on the stove (80-105, mean 93), moka pot on the stove
  (126-218, mean 151). Obs: agentview + wrist 128x128, joints 7, gripper 2, ee pose; actions 7 (ee delta + grip);
  20 Hz.
- Replay of demo_0 in our sim from its saved first state: **success on all 3**. scripts/film_demos.py; films in
  scratch_nov/libero/films/.
- Scene 8 "turn off the stove" (only turn-off task in LIBERO; same flat stove, two moka pots, no pan): 50 demos,
  101-283 steps (mean 176); replay success.

## Scene 3 plan (2026-11-20)
- Skills (LIBERO-90, scene 3): turn on the stove; moka pot on the stove; frying pan on the stove. Turn off from
  scene 8 (cross-scene). Chains never trained, LLM-driven: "turn on the stove and put the frying pan on it"
  (LIBERO-90), "turn on the stove and put the moka pot on it" (LIBERO-10).
- All 5 scene-3 tasks have the same bddl init: stove, pan, moka in the same regions, stove off. Goals differ only.
  So skill 1 of a chain starts in-distribution; skill 2 starts with the stove ON and the arm wherever skill 1 left
  it (the T5 second-move question again).

## Design · skill calls with fixed vocabularies (2026-11-20)
- The LLM picks from dropdowns; free language stays on the LLM side. One MCP tool per verb, so the schema only
  allows sensible combinations:
  `turn_on(object: stove)`, `turn_off(object: stove)`, `open/close(object: top_drawer | bottom_drawer | microwave)`,
  `put(object: moka_pot | frying_pan | bowl | ..., target: stove | plate | top_drawer | basket | ...)`.
- Policy input: 3 tokens, verb + object + target (target empty except put), each a learned embedding (fixed
  vocab; a new word = a new row) + a role embedding; the patches read them by cross-attention. No CLIP for now.
- Each object / target slot gets its own position target (step 22's spread loss, one per slot): the item's centre
  per camera, labelled from the sim's object poses. What the slots name is what the patches must mark.
- Start: scenes 3 + 8. Verbs turn_on, turn_off, put; objects stove, moka_pot, frying_pan; target stove. Skills:
  turn_on(stove), turn_off(stove) [scene 8], put(moka_pot, stove), put(frying_pan, stove).
- Limit, fine for now: two of the same object (scene 8's two moka pots, scene 2's three bowls) need a qualifier
  or a point-in-image slot later.
- Later tests: recombination (put(frying_pan, stove) in scene 3 from pan seen in scene 9), cross-scene verbs
  (turn_off from scene 8 used in scene 3), point slots for unnamed objects.

## Step 2 · demos -> npz with position labels (scripts/to_npz.py, LIBERO venv)
- data/libero/npz/<task>.npz: top + wrist 128x128 (upright), joints, gripper, ee pose, 7-d actions, episode,
  skill tokens (verb, object, target), and for EVERY name in the scene its centre per camera + an in-view flag
  (own projection: robosuite's rounds and clamps off-image points to the edge). Names: stove_knob (what turn
  on/off press), stove (cook region, a put target), moka_pot, frying_pan; scene 8's two moka pots unlabelled.
- turn_on 4645 steps, moka 7563, pan 9979, turn_off (scene 8) 8795; 50 demos each. In view: top 100% for all;
  wrist varies (the task's own object 98-100%, except the pan 29%: the camera looks along its handle).
- Check films (scratch_nov/libero/npz_check/): dots on the right objects in both cameras after two fixes (no row
  flip; wrist matrix per step). The pan's label is its body centre; the hand grasps the handle.

## Step 3 · VAE on LIBERO frames (runs/vae_modal)
- Verne's canvas VAE (top | wrist 128x256 -> 4x16x32), 14,039 train frames (every 2nd, 45 demos per skill),
  147 val (5 held-out demos per skill). Cosine lr (250 warmup, peak 5e-4), clip 1.0, 10k steps (vae.train got
  schedule='cosine'; WSD runs on T1/T5 spiked in their constant phase).
- Modal H100: 36 s / 500 steps, 12 min, ~$0.8 (99.7% util, 10.6 GB, 535 W); local 4060 330 s / 500 (stopped
  at 1500). Val recon 0.3625 -> 0.0050 (2k) -> 0.0031 (6k) -> **0.0028** (10k), no spikes; KL 1.34. T5's: 0.0017.
- recon: objects, arm, knob kept; the stove's red glow when on survives (turn_on's visible result); fine
  burner rings blur away in the top view. Good enough for pointing at stove / pan / moka.

## Step 4 · stage 1 on LIBERO: point at a named object, spread, pixels (runs/position_spread/seed0)
- dream_robot/policies/verne/libero.py: vocab 3 verbs + 4 names + 4 'to_<name>' (11 words); state 9; demo frames
  (31k, demos 0-4 of each task held out); every frame asked about any name in view; spread per camera, cameras
  where the name is out of view skipped. Verne(n_words, state_dim, frames) (T5 defaults unchanged). Modal
  libero_position (H100, 5k steps).
- Held-out (err patches / right = nearer the named object than every other object in view), step 5000:
  **all 0.54 / 97.2%**; stove_knob 0.54 / 97%, stove 0.60 / 98%, moka_pot 0.52 / 95%, frying_pan 0.45 / 98%.
  Moka lagged early (right 29% at 1k, 52% at 2k, 94% at 2.5k). position.png: crosses on the right objects in both
  cameras, arm anywhere, incl. stove-on frames and scene 8 (knob + cook region only).
- Occluded objects still count as in view (a knob hidden under the pan keeps its label).

## Step 5 · option B (Verne's hand-pose actions) on LIBERO: can hand poses drive the arm? (scripts/hand_check.py)
- Controller (env_args): OSC_POSE, control_delta, a in [-1, 1]: Δp = 0.05·a[:3] m, R_goal = exp(0.5·a[3:])·R_now.
  Driver: a[:3] = clip((p − p_now)/0.05), a[3:] = clip(rotvec(R·R_nowᵀ)/0.5), gripper = the recorded command.
  Hand pose = the controller's ee (recorded obs ee_pos is ~8 mm off it: don't use the stored one).
- Replay from each demo's first state, 5 demos per skill: recorded commands vs driving to the NEXT recorded hand pose
  each step (closed loop): turn_on 5/5 vs 5/5, moka 4/5 vs 5/5, pan 5/5 vs 5/5, turn_off 3/5 vs **1/5**.
  Total 17/20 vs 16/20. The hand trails the recorded path by 12-18 mm (commands: 5-6 mm): a one-step target
  is reached only partly per step (OSC lag). Turn-off (a knob turn) suffers most. Even recorded commands replay
  imperfectly (3/5 turn_off): the sim isn't fully deterministic from a saved state.
- Aim-ahead (target = recorded hand pose 1 / 2 / 3 steps ahead), 10 demos per skill, success · path distance:
  turn_on cmds 10/10 · 6.6 mm | +1 10/10 · 16.7 | +2 9/10 · 11.7 | +3 9/10 · 8.0
  moka    cmds  9/10 · 4.4    | +1 10/10 · 17.4 | +2 10/10 · 12.0 | +3 10/10 · 6.9
  pan     cmds 10/10 · 6.4    | +1  9/10 · 18.4 | +2  9/10 · 12.4 | +3  9/10 · 6.7
  turn_off cmds 9/10 · 6.2    | +1  7/10 · 13.6 | +2  6/10 · 10.1 | +3  6/10 · 6.4
- Read: +3 puts the hand back on the path (6-8 mm) but turn_off stays 6-7/10 vs 9/10: the miss isn't lag. A
  knob turn needs the hand pushed PAST where it ends up (contact); the achieved pose drops that push. T5 step 20
  labelled with the hand at each recorded joint TARGET (the goal), not the achieved hand. LIBERO's goal is
  recoverable: p_goal = p_t + 0.05·a[:3], R_goal = exp(0.5·a[3:])·R_t.
- Goal poses (target = the recorded command applied to the recorded hand), 10 demos per skill, success · path:
  turn_off cmds 7/10 · 6.5 mm | goal 7/10 · 3.7    turn_on cmds 10/10 · 5.5 | goal 10/10 · 3.3
  moka     cmds 9/10 · 4.4    | goal 10/10 · 0.6   pan     cmds 10/10 · 6.4 | goal 10/10 · 0.6
  Goal = commands on every skill (37/40 vs 36/40), path closer than the commands' own replay. turn_off's
  commands scored 9/10 last run and 7/10 now: replaying a saved state isn't repeatable; 10 demos is noisy.
- Decision: option B with GOAL poses as the training targets (as T5 step 20: the hand at the recorded target).
- to_npz.py now also stores the controller hand (hand_pos/rot) and the aiming pose (goal_pos/rot) per step.
  Aim vs the hand one step later: median 13-21 mm, 95% 24-35 mm, while the hand moves 2-6 mm per step (median):
  the demos always aim ~2 cm ahead and the hand covers a fraction each step (OSC kp 150), everywhere, not only at
  contact. Why aiming 3 steps ahead already put the hand on the path.

## Step 6 · stage 2 on LIBERO (runs/skills_spread/seed0) + rollouts (scripts/rollout.py)
- libero.py stage 2: skill words + option-B targets (aiming poses relative to the chunk start, grip, progress),
  demo B 32, position loss on (B 64, weight 1), lr 3e-4 cosine, init stage 1 seed 0, 20k steps (Modal H100);
  weights-only snapshots every 2k, full ckpt every 5k; stats.pt written before training.
- rollout.py (LIBERO venv, local 4060): LIBERO's own pruned init states, 10 settle steps, chunk every 8 steps,
  driver to the live hand, max 400 steps, task's own success check.
- **10k snapshot, 20 episodes per skill: 56/80.** turn_on **20/20** (78-103 steps), turn_off (scene 8) **15/20**,
  pan **15/20**, moka **6/20**. Moka fail film (ep0): reaches the pot, closes beside it, carries nothing to the
  stove and hovers there (T5's old failure: missed grasp, no retry).
- **20k (final), 20 episodes per skill: 66/80** (10k: 56/80). turn_on 20/20, turn_off 17/20 (15), pan 17/20 (15),
  moka **12/20** (6). Training: held-out action loss 0.209 (10k) -> 0.199 (20k), pointing right 98.5 -> 98.8%.
  Late training helped the arm, moka most; 20k stays the default for LIBERO stage 2. One seed.

## Step 7 · free readout on LIBERO (runs/position_free, runs/skills_free)
- libero.py readout option ('spread' / 'free'; free: squared distance per camera, out-of-view skipped).
- Stage 1 free seed 0, step 5000: **err 0.12 patches, right 99.6%** (every name 99-100%; moka 0.15 / 100%).
  Spread: 0.54 / 97.2% (moka 95%). Free reached 98.9% (moka 99%) by step 1000, spread 79.6% (moka 29%).
  position.png: crosses dead on, both cameras.
- Free stage 2 seed 0 (init free stage 1, free position loss on, 20k, Modal). **10k snapshot: 67/80** (spread 10k:
  56/80): turn_on 20/20, moka **15/20** (spread 6), pan 15/20 (15), turn_off 17/20 (15).
- **Free 20k (final): 70/80** (spread 20k: 66/80): turn_on 20/20, moka **17/20** (12), pan 17/20 (17), turn_off 16/20
  (17). Pointing at the end: free 0.11 patches / 99.6%, spread 0.48 / 98.8%.
- Odd: free's held-out action loss ends at 0.444 vs spread's 0.199, yet its arm is better. Not understood yet
  (both use the same val rows); check its log curve before trusting the loss as a guide.
- Read (one seed each): on LIBERO's multi-patch objects free beats spread, mostly on the moka pot (17 vs 12 at 20k,
  15 vs 6 at 10k): the opposite of T5's one-patch cubes. Your hunch held.
- Action-loss puzzle (log curves): free OVERFITS the demos from ~8k: train 0.12 -> 0.04, held-out 0.225 (8k, its
  best) -> 0.444 (20k); its position loss falls to 0.0013 (stage 1 already solved it). Spread: train ~0.13-0.16,
  held-out flat 0.19-0.21; its position loss stays ~0.12 (spread can't go below its snap floor), so the aux
  gradient never stops. Guess: that steady aux gradient regularises spread; free's vanishes. The arm doesn't
  suffer (free 10k 67, 20k 70): the held-out loss scores exact demo actions on 5 unseen demos per task, not
  closed-loop success.
- LIBERO's eval init states are NOT the demos' starts (checked moka / turn_on / pan): robot joints differ, the
  gripper starts less open (0.021 vs 0.034), objects in a narrower spread (only a few object entries vary). So
  the rollout scores are on fresh starts.

## Step 8 · LLM-facing MCP server (dream_robot/agent/libero_server.py, experiments/libero/mcp_libero.json)
- Tools: reset(episode) -> the long task's instruction; look(scene | agentview | wrist); home() (driver back to the
  reset hand pose, 40 steps); turn_on(stove), turn_off(stove), put(moka_pot | frying_pan, stove): 3 s of policy each,
  agentview image back. Referee (task's own check) + film to scratch_nov/libero_llm/episodes after every call.
  Policy runtime moved into libero.Runner. Default: LIBERO-90 "turn on the stove and put the frying pan on it"
  (libero-moka server: LIBERO-10's moka version); weights skills_free 20k.
- Scripted smoke (no LLM): turn_on x4 then put(pan) x8 without home: stove on, but the pan skill never starts
  (arm parked at the knob, stove glowing: a start no pan demo has). With home() between: **episodes 0 and 1 both
  succeed** (9 / 8 calls, 520 / 460 steps). Skills trained alone chain into the LIBERO-90 long task.

## Step 9 · LIBERO-Spatial, the first benchmark suite (2026-11-20)
- Pivot: publish a standard LIBERO number (train on the suite's own demos, official init states, 50 eps / task).
  All 4 suites downloaded (original HDF5 with sim states, data/libero/<suite>/, 32 GB; data/libero/download_suites.sh).
  Grid films of demo_0 per task: scratch_nov/libero/suites/<suite>.mp4. Ultimate target: LIBERO-Plus / PRO.
- Spatial first: every task is bowl_1 -> plate_1 in its own layout; the instruction phrase only says which of two
  identical black bowls (T5's colour word, but by relation). Recipe unchanged: each phrase is one name word
  (bowl_<phrase>), plus 'plate' as the target; pointing labels from the sim states.
- to_npz.py: Spatial names + skills; bddl looked up by our file's name (the suites' HDF5s record older bddl names);
  suites -> data/libero/npz/<suite>/. 10 tasks, 500 demos, 62k steps, 5.8 GB. Bowl in view top 100%, wrist 87-100%;
  label film checked (red on the named bowl, blue on the plate, both cameras).
- verne/libero.py: VERNE_LIBERO_SUITE ('libero_90' default | 'libero_spatial') picks folder, names, targets;
  npz columns and tokens mapped by name. modal_app libero_position / libero_skills take suite=.
- VERNE_FRAMES_ON_CPU=1: frames stay in CPU memory, each batch moved (the 4060 can't hold Spatial's 6 GB of frames).
- Stage 1 free, Spatial, seed 0 (runs/spatial_position_free/seed0, LOCAL 4060, 5k steps in ~2 min): **err 0.10
  patches, right 96.2%** (every name 0.09-0.20 / 94-99%; worst bowl_on_the_wooden_cabinet 0.20). 'right' here only
  separates bowl vs plate (the other bowl isn't labelled), and misses are mostly the bowl sitting on the plate.
  position.png (mid-demo frames, held bowl): crosses on the named bowl and the plate, both cameras.
- Two bowls (user, 2026-11-20): each task's layout is unique (bowl_1 + bowl_2 spots differ per task), so a policy can
  read the task off the layout and skip the instruction; the phrases are relations (needs spatial language).
  Decision: the LLM points at the bowl, Verne executes. Self-test of LLM pointing (me, 10 first frames at 512 px with
  ticks, scratch_nov/libero/llm_point/): right bowl 10/10, off 5.4 px of 128 (0.34 patches), mostly a steady ~5 px
  row offset (the sim label = body origin, lower than the visible centre); sideways ~1 px.
- Spatial redone: words put / plate / bowl / to_plate only; labels plate, bowl (the task's), other_bowl. Point input
  (row, col, given) joins the state (STATE 12). Point = the bowl's top-camera centre in the demo's FIRST frame + 0.5
  patch jitter, held all episode. Stage 1 asks plate (no point), bowl + point at bowl, bowl + point at other_bowl.
  Stage 2 gives every Spatial row its bowl point. Old per-phrase run (spatial_position_free) superseded.
- Stage 1, point, free, seed 0 (runs/spatial_point_free/seed0, local 4060, 5k steps): err **0.16 patches**; right
  plate 94%, bowl 93%, **other_bowl 100%**. 'bowl' + point at the task's bowl -> nearest the OTHER bowl in 1 of 1265
  top-camera frames; its misses (123) are all the plate, late in the demo (progress > 0.5, bowl sitting on the
  plate). The point alone picks the bowl.
- Next: combined suite (scene 3 + Spatial, one vocabulary) after Spatial stage 2 + rollouts.
- Stage 2 on Modal (runs/spatial_skills_point_free, H100, 20k): **0/100** at 10k (arm hovers above the bowl, never
  descends; progress head stuck ~0.29 on any frame). Its weights don't fit the local data (action loss 3.0 vs logged
  0.08): Modal's action stats differ from the same files read locally (a_std ~3x, grip / progress means off). npz
  byte-identical, code unchanged, a second Modal launch (L40S) reproduced the stats exactly -> deterministic, cause
  on Modal's side, NOT found yet. Modal LIBERO stage 2 untrusted until it is.
- Stage 2 LOCAL (runs/spatial_skills_point_free_local/seed0, 4060, 20k in ~13 min, local stats): held-out action
  0.270, pointing right 96.8%. 10k snapshot 2/10 (1 ep / task). **20k: 63/100** (10 official init states per task,
  sim's bowl point, 220 steps): table_center 10, on_stove 10, between 9, cookie_box-next 7, on_cookie_box 7,
  next_to_ramekin 6, drawer 5, next_to_plate 4, on_wooden_cabinet 4, **on_ramekin 1**. One seed.
- eval_watch.sh (snapshot evals alongside training) written, cancelled: too slow sharing the GPU with training.
- Point at the OTHER bowl (rollout.py ... other; same 10 init states; success = bowl_2 on the plate, never demoed
  in that scene), final weights: **34/100**, wrong bowl (the task's own) 15/100. Per task (other / wrong):
  on_ramekin 9/0, on_wooden_cabinet 9/0, next_to_ramekin 7/0, on_stove 4/0, cookie_box-next 2/0, on_cookie_box 2/0,
  table_center 1/0, drawer 0/1, between 0/7, next_to_plate 0/7. The point steers the arm in most scenes (85 of 100
  episodes didn't take the trained bowl); it loses to the layout where the two bowls sit close (between, next_to_plate).
  on_ramekin: other bowl 9/10 vs its own (stacked) bowl 1/10.
- Failure modes (rollout.py now prints them, as T5's: no_grasp / dropped / missed_plate / still_holding / wrong_bowl),
  final local weights, same 100 episodes (63/100 again): **missed_plate 19, no_grasp 14, dropped 4**. no_grasp mostly
  on_ramekin 5 (stacked bowl) and drawer 4; missed_plate spread (wooden_cabinet 5, next_to_plate 4, next_to_ramekin 3).
  The 7 filmed failures were all placement; the full count says both. -> noisy replays: pushes before the grasp
  and before the release, none mid-carry.
- Noisy replays v1 (approach 60 / carry 40) stopped after 5 tasks: 34-39 of 45 demos kept per task (~55% of tries),
  carry pushes rarely survive the success filter.
- Noisy replays v2 (scripts/noisy_replays.py: one per training demo, push 50% before the grasp / 50% before the
  release, clock paused till the hand rejoins within 4 mm, labels = the driver's aims, success-filtered with one retry):
  369 of 450 kept (30-43 per task; 192 grasp, 177 place), 44.6k rows. Suite libero_spatial_noisy = clean + noisy;
  load fills one preallocated frame array (107k rows, ~10.5 GB, fits; training ~2x slower, memory-bound).
- Stage 2 clean + noisy, local (runs/spatial_skills_noisy_local/seed0, same recipe / init as the 63 run): held-out
  action 0.239 (clean 0.270). **79/100** (clean 63): failures missed_plate **7** (19), no_grasp 13 (14), dropped **0**
  (4), still_holding 1. Per task (clean -> noisy): on_ramekin 1 -> 5, wooden_cabinet 4 -> 8, on_cookie_box 7 -> 10,
  next_to_plate 4 -> 6, next_to_ramekin 6 -> 8, cookie_box-next 7 -> 8, drawer 5 -> 5, between 9, center 10, stove 10.
  The place-phase pushes fixed placement; misses at the grasp barely moved (drawer 5 no_grasp, ramekin 4). One seed.
- no_grasp films (noisy run; drawer ep3/4 re-filmed with scratch_nov/libero/dart/film_episodes.py, ramekin ep0/1):
  drawer: hand stops above the drawer rim, closes on nothing, carries an empty hand to the plate. Ramekin: closes
  off-centre on the raised bowl's rim, tips it off the ramekin. Both bowls sit at unusual heights (in the drawer /
  on the ramekin); no retry after a miss (demos never show one).
- RL on Verne's own weights, ramekin (2026-11-21; dream_robot/policies/verne/flow_rl.py + scripts/rl_collect.py,
  rl_train.py): noise sigma at each of the 4 flow steps -> a chunk's log-prob (check: -351 vs -352 expected); ramekin
  official 10 at sigma 0 / 0.05 / 0.1 / 0.2: 5 / 4 / 3 / 3 -> sigma 0.2. Collector: 8 sims in lockstep, 32 episodes
  in 36 s. Group PPO: 16 training-demo starts x 8 runs per round, advantage = (r - group mean) / (group std + 0.1),
  clip 0.2, lr 3e-6, 2 epochs, + demo flow loss (BC 1.0, ramekin clean + noisy). Eval = 50 official init states,
  sigma 0. One seed each.
  - runs/rl_ramekin: eval 18 -> 20, 24, 27, **33**, 27 /50 (rounds 0-10); dropped 10 -> 2-3, no_grasp 17 -> 11-13.
  - Control runs/rl_ramekin_bc_only (PG=0: same loop, demo loss only): 18 -> 12, 16, 17, 12, **11**; no_grasp 17 -> 27.
    PPO buys the gain; the demo term alone hurts. KL 0.4-0.7 / clip 0.75-0.84 in the control vs 0.2-0.3 / 0.7 with
    PPO: the big per-plan likelihood moves come from the demo term. No start state all-fail in any round.
  - The evals above were UNSEEDED (the sigma-0 sampler still draws its starting noise): RL round 8 scored 3/8 and
    1/8 on the same 8 states. Fixed (Collector.collect seed: one generator per episode, EVAL_SEED 1000). Seeded
    re-eval, 50 official: start 24, RL rounds 4 / 8 / 10 -> 25 / 29 / **33**, demo-only round 10 **14**.
    RL +9, demo-only -10.
  - Demo weight (local / Modal, seeded, own baselines): BC 0.1 21 -> 27 (+6), BC 0.3 22 -> 28 (+6), vs BC 1.0 +9.
  - lr 1e-6 (Modal, 16 sims, 20 rounds, BC 1.0): clip 0.70 -> 0.35, KL 0.25 -> 0.05; eval 26 -> 26 25 28 28 29 30 28
    29 32 25. Same slow climb, round-to-round swings +-4. PPO parked: real but small (+6-9 on one task in ~1300 eps).
- DAgger round 1 (2026-11-21; scripts/dagger_label.py + dagger_collect.py, demo-anchored labels, proof-run filter):
  450 episodes in 11 min; policy alone 384/450; off the path 444 (the 1.5 cm windows catch its own route even on
  successes); proof runs ok 243 (55%; cookie-box-next 15, drawer 19 lowest); 55k rows kept.
  Retrain clean + noisy + DAgger (runs/spatial_skills_dagger_local): held-out action 0.177 (noisy run 0.239) but
  rollout.py official 100: **45/100** (79 before), no_grasp 45 (13). Cause: off-path label = gripper OPEN; rows with
  the fingers closed labelled open: clean 11%, noisy 4%, DAgger 21% -> it learned not to close. Held-out loss lied.
- Chunked collector (one round trip + render per 8-step chunk): local no gain (34 vs 36 s / 32 eps), Modal L40S 16
  sims 85 vs 96 s per round, and the same seeded eval 23 vs 24 (not identical) -> not worth it.
  - lr 1e-6 + BC 0.1 (Modal L4, 16 sims; 172 s/round vs L40S 96 s): 23 -> 22 28 29 27 29 27, stopped at round 12
    (plateau, like every PPO variant).
- Scripted expert (2026-11-21; scripts/expert_stats.py -> data/libero/expert_stats.json, scripts/expert.py): reads the
  sim (bowl, plate, held), per-task demo numbers (grasp offset ~4-5 cm on the rim, side per task; orientation;
  release offset; post-grasp lift vector), phases approach > descend > close > lift > carry > lower > release, any
  loss -> reopen and approach the bowl where it is now. Alone, 10 training starts per task: 6 -> 80 -> 87 -> 93 ->
  **100/100**. Fixes on the way: aim 4.5 cm ahead (the arm covers ~1/4 per step; 1.2 cm crawled), judge a grasp only
  after a 3 cm rise, held = gripper closed + bowl within 9 cm of the hand (height-based checks let go of bowls
  carried DOWN from the drawer / cabinet: contacts showed no collision before 15 of 19 losses; a held bowl tilts,
  offset direction drifts 3.4 cm), lift along the demos' lift vector (straight up hit the cabinet top from the drawer).
- State-only expert (expert.StatelessExpert: decides from the current state; grasped = finger gap 3-13 mm + bowl within
  9 cm; closing near the bowl = keep closing): 100/100 alone; finishes from Verne's states at steps 30/60/90 on the 4
  hardest tasks 113/120 (demo-anchored labeller ~1 in 3).
- Expert-DAgger r1 (scripts/expert_dagger_collect.py, runs/expert_dagger_r1): 450 eps, Verne alone 384; 56k rows; rim
  hold labelled open 0% (demo-DAgger 7%), closed-on-air labelled open 100%.
  Arm A = human clean + noisy + expert-DAgger ALL episodes (runs/spatial_skills_expert_local): held-out 0.172,
  official 100 **58/100** (79 before): ramekin 5->7, cookie-box-next 8->10, but stove 10->3, drawer 5->1,
  next_to_ramekin 8->4. In-run evals (new, evals.log) 1-10/20 all run. Read: two teachers (expert style vs human) on
  states Verne already handled. Untested: A' = failures-only.
- In-run evals: libero.stage2 launches scripts/eval_snapshots.py (LIBERO venv child) at each 2k snapshot, 2 official
  inits per task seeded, lines echoed into job.log (VERNE_EVAL=0 off).
- Arm B data (scripts/expert_demos.py, runs/expert_demos): expert from fresh random scenes, 50 clean + 50 DART
  (N(0, 1.5 cm) on executed aims, clean labels) per task, ~92-100% kept. Decision (user): train B on NOISY only.
  Suite libero_spatial_expert_noisy (libero.py: per-file kept() / is_val() rows, filtered before sizing the frames):
  train = expert NOISY episodes 7000+ only (57k rows, 466 eps), held out = expert CLEAN 6000-6004 (5k rows; other
  scenes: seeds i vs 10000 + i). No human demos.
- Arm B (runs/spatial_skills_expert_noisy_local): held-out 0.075 (expert clean, not comparable). In-run evals /20:
  3 3 7 11 10 18 18 20 20, final 16 (Arm A peaked 11). Official 100 (rollout.py): **92/100** (79 human + noisy,
  58 Arm A): drawer 5 -> 10, on_ramekin 5 -> 10, next_to_plate 6 -> 9; failures 21 -> 8 (no_grasp 13 -> 3).
  One consistent teacher beats mixing teachers. One seed. In-run evals cost ~25% training speed (13 vs 10.7 min).
  Step 18000 snapshot official 100: **93/100** (final 92): no_grasp 5, dropped 2; per task within +-2 of final.
  Re-filming the final's 8 failures (scripts/film_failures.py, same seeds): 3 of 8 succeed on replay -> episodes are
  not bit-reproducible; failures are borderline, not systematic.
- Arm C baseline (runs/spatial_skills_human_expert_noisy_local; suite libero_spatial_human_expert_noisy, no source
  word): human clean + noisy replays + expert noisy. In-run /20: 4 2 4 5 6 8 13 10 18, final 16. Official 100:
  **84/100** (79 human + noisy, 92 expert only). Drawer stays 5 (expert alone 10), next_to_plate 9, on_ramekin 9.
  Mixing helps human (+5) but costs vs expert alone (-8): the teachers conflict. Next: + source word.
- **Modal LIBERO bug FOUND + fixed** (stats_fingerprint.py, searchsorted_check.py; modal_app libero_stats_check):
  load()'s `progress = ... np.maximum(last - first, 1)` wrote last - first INTO `last` on Modal. numpy 2.2.6 (held by
  lerobot 0.5.1's <2.3) 'elides temporaries' by refcount; on Python 3.14 a local can look like a temporary. Local uv
  Python is static (no libpython.so) -> numpy never elides; Modal's is shared -> it does (pinning 3.14.5 didn't help).
  Fix: libero_train_image = numpy 2.4.6 for the LIBERO functions only. Full-data fingerprint now matches local
  (last, targets, a_std; only reduction-order bits differ). Modal LIBERO stage 2 trustworthy again. The noisy-replay
  and expert-demos folders still need uploading to the data Volume.
- Which teacher does C follow? (scripts/expert_agreement.py: policy drives the official 100, the state-only expert
  labels each step; cosine of aim directions, gripper sign agreement, per expert phase). Overall cos: human-trained
  0.35, **C 0.46**, expert-trained B 0.68 -> C sits nearer the human side. Approach (42% of steps): 0.37 / 0.42 /
  0.65 = human-like; carry 0.43 / 0.68 / 0.94 = halfway; drawer 0.17 / 0.25 / 0.81 = human-like (C 5/10, like the
  human 5). Reopen (closed on air) steps 15% / 8% / 5%. Pace (aim distance) C 2.96 cm ~ B 2.89, human 3.38.
  Read: the mix takes the human route to the bowl and the grasp, the expert's pace and partly its carry.

### 50/50 rebalance (2026-11-21, `spatial_skills_human_expert_5050_local/seed0`)
- Batch = half expert-noisy rows, half human rows (~28% clean + ~22% noisy replays). Same data as C, only the sampling changed.
- Official 100: **88** (C 84, B 92). Drawer 6/10 (C 5, B 10); other 9 tasks 82/90 (C 79, B 82).
- Failures: no_grasp 10 (drawer 4), missed_plate 1, dropped 1.
- In-run: step 16000 17/20, final 15/20.
- Agreement with the expert, overall cos 0.53 (C 0.46, B 0.68). Approach 0.50 (C 0.42, B 0.65); carry 0.81 (C 0.68, B 0.94); drawer task 0.26 (C 0.25, B 0.81); reopen share 11% (C 8%, B 5%).
- Takeaway: rebalancing moves the policy partway toward the expert on every phase, but the drawer grasp still follows the human demos. One seed: 84 vs 88 is within noise.

## Scale-up: one policy for stove (scenes 3 + 8) + Spatial 50/50 (2026-11-21, `stove_spatial_skills_5050_local/seed0`)
- Suite stove_spatial_5050: 15 words, 4 stove skills (no point) + Spatial human/expert. Batch per task: 9 stove : 12 expert : 11 human of 32.
- Stage 1 (`stove_spatial_point_free`, 5k, free): err 0.16 / 97.7% right; stove names 0.20 / 99%, bowl 0.18 / 96%.
- Stage 2 20k: held-out action 0.185 (Spatial 50/50: 0.193). In-run (Spatial /20, stove /8): 5k 2 / 2, 10k 12 / 4, 15k 14 / 4, final 16 / 7.
- Official, 10 per task: **109/140**. Spatial **79/100** (alone 88): drawer 4, next_to_plate 6, next_to_ramekin 7.
  Stove **30/40** (alone 70/80 at 20 each): turn_on 10, moka 7, pan 6, turn_off 7.
- Read: sharing one policy cost both sides at the same 20k steps. Per step Spatial now sees 23 rows (alone 32), stove 9
  (alone 32): each task gets fewer updates. One seed, 10 eps per stove skill.

## Outline stage 1 on the stove skills (2026-11-30, libero_outline.py; runs/position_outline/seed0)
- Question: does stage 1 drawing the named thing's OUTLINE (not its centre) give a better stage 2 (words only)?
  Baseline = position_free + skills_free: 70/80.
- Outlines from the demos' saved states, segmentation render (scripts/masks_npz.py -> data/libero/masks/): knob =
  button, stove = burner, moka / pan = whole object (pan with handle). LIBERO's robosuite seg render overflows
  under numpy 2: decoded in int32 in the script.
- 5k steps, ~2 min (4060). Held-out IoU 0.83 (top/wrist: knob 0.73/0.69, stove 0.98/0.76, moka 0.88/0.80, pan
  0.93/0.85); outline centre err 0.18 patches (point run 0.12, slightly different target). outline.png: shapes
  incl. the pan handle drawn right in both cameras.
- Stage 2 words only, outline loss on (runs/skills_outline/seed0, 20k local ~15 min): held-out action 0.23 (5k) ->
  0.45 (18k), memorising like free points. Rollouts 20/skill: **10k 66/80** (point free 67): turn_on 20, moka 15,
  pan 13, turn_off 18. **20k 74/80** (point free 70): turn_on 20, moka **19** (17), pan 17 (17), turn_off **18** (16).
  One seed: +4 is within noise; not worse, maybe better. Outline head here is LOCAL (per patch, like 'spread'), not
  free. Next: free outline readout (FREE_K bottleneck, 4.2M head) and/or seeds.
- FREE outline readout (runs/position_outline_free + skills_outline_free, FREE_K 32 bottleneck, 4.2M head): stage 1
  IoU 0.82, centre err 0.15 (local 0.18). Rollouts: **10k 62/80** (moka 7), **20k 67/80**: turn_on 20, moka 14,
  pan 18, turn_off 15.
- All at 20k, one seed each: point free 70, outline local 74, outline free 67. Spread 7 = noise level; outline is
  no worse than points, no clear gain either; the pan (the shape case) 17/17/18. Real read needs seeds 1-2.

## Stove failure types in the combined run (2026-11-30, `stove_spatial_skills_5050_local/seed0`, weights.pt)
- rollout.py now labels stove failures: put -> no_grasp / still_holding / missed_stove / dropped; knob -> untouched /
  touched_not_turned / turned_partly. film_failures.py takes a task filter and calls use(task) (it ran stove at 220 steps before).
- Re-filmed the 10 stove failures: 4 succeed on replay (borderline). The 6 left: pan no_grasp 2 + dropped 1, moka no_grasp 2, turn_off turned_partly 1.
- Films: the put failures pick the WRONG object or switch skill. Pan ep0 goes to the moka pot and tips it; pan ep3 moves
  between moka and pan; moka ep2 presses the knob (stove turns red) instead of fetching the pot. Stove skills get no point.
- Read: the stove failures are about which object to take, not grasping. Spatial's 15 no_grasp are the grasp component.

## Grasp-target component (2026-11-30, `stove_spatial_grasp_free` -> `stove_spatial_skills_grasp`, libero_grasp.py)
- Stage 1 adds a grasp head: offset to where the hand closes (in the hand frame) + steps until the close, labelled
  on every open frame. 'free' linear readout, then kept on in stage 2. Otherwise as the 109/140 base.
- Stage 1 (5k): grasp 2.3 cm (mean guess 13.4), steps 8.7; pointing 97.4% (base 97.7). In stage 2 it held 2.2 cm, pointing 98.3%.
- By distance to the close (scratch_nov/libero/grasp/near_far.py): 0-8 steps 1.9 cm while 3.0 cm remains (only a
  little better than "close here"); moka / pan near the close are WORSE than that; 32+ steps 2.8 of 27 cm. Steps
  0-8: off 6.3. A constant ~2 cm error, so the loss was mostly spent on far frames.
- Official, 10 per task: **109/140** (= base). Spatial 75 (79), no_grasp 17 (15), drawer 7 (4); stove 34/40 (30).
  In-run 20-episode evals lagged the base (0, 3, 14, 15 vs 2, 12, 14, 16).
- Read: the component isn't good near the close, where grasps fail, so this neither confirms nor refutes. Next = labels only
  within 16 steps of the close + a two-layer head (Modal).

## Grasp near 16 (2026-12-01, `stove_spatial_grasp_near16_free` -> `stove_spatial_skills_grasp_near16`, run B)
- Grasp labels only within 16 steps of the close, linear head. Stage 1 (local, 5k): 0-8 steps 1.6 cm while 3.0 cm
  remains (first run 1.9), steps off 2.0 (6.3); 8-16 steps 1.8 cm (9.0 remains); pointing 97.2%. Training fits about 0.5 cm:
  part of the 1.6 cm is where the human chose to grip the rim.
- Stage 2 on Modal (20k): seed 0 on an A100 with frames in host memory (~1.6 min / 1000 steps), seed 1 on an L40S with frames
  on the GPU (63 s / 1000; local 4060 ~50). End of stage 2: 0-8 steps 1.5 cm (2.5 remains), pointing 98.1%.
- Official, 10 per task (seed 0 rolled out on Modal, seed 1 locally):
  | | base s0 | near16 s0 | near16 s1 |
  | total | 109 | **114** | **116** |
  | Spatial | 79 | 82 | 83 |
  | Spatial no_grasp | 15 | 12 | 10 |
  | drawer | 4 | 6 | 7 |
  | stove | 30 | 32 | 33 |
- Read: both seeds beat the base on every row and no_grasp falls. Each gain is small (10 eps/task), but the two seeds
  agree. The grasp component worked once it was accurate near the close (all-frames run: 109, no gain).
- Seed 0's 26 failures re-filmed locally (film_failures.py): 8 succeed on replay. Spatial no_grasp (8 of them): right bowl, but the grip
  is off: drawer x3 closes and lifts away with the bowl still in the drawer; ramekin / cookie box: the rim tilts or slides out.
  Pan no_grasp x3: goes to the MOKA POT (no point for stove skills). Pan dropped / still_holding, turn_off hovers over the
  burner, missed_plate x3 releases at the plate's edge.
  Next levers: a point for the stove skills, a sharper grasp spot (two-layer head, run A), destination pointing.
- VERNE_COMPILE=1 (stage 2 and grasp stage 1 steps compiled as CUDA graphs, fused AdamW; off by default): local 4060,
  3000 steps of stage 2 + grasp: 160 s -> 129 s including compile, same loss curves. Not yet timed on Modal.

## Grasp + release components on human-only data (2026-12-01, `spatial_noisy_grasp_release_near16_free` -> `spatial_noisy_skills_grasp_release_near16`)
- Base: spatial_skills_noisy_local 79/100 (human + noisy replays; no_grasp 13: drawer 5, ramekin 4; missed_plate 7).
- New release head (libero_grasp.py, release=True): the mirror of the grasp head. Held rows within 16 steps of the
  open -> the offset to where the hand will open + the steps until then. Linear readout, stage 1 with point + grasp.
- Stage 1 (5k, local ~5 min): grasp last 8 steps 2.3 cm (3.5 to go); release last 8 steps 1.8 cm vs 1.3 to go
  (WORSE than "open here"), 8-16 steps 2.2 vs 6.7; pointing 94.9%. Grasp training loss ~mm vs held-out 2.6 cm: overfit.
- Stage 2 (20k local ~22 min): in-run /20: 7, 10, 14, 13. End: grasp 0-8 2.1 cm (4.0 to go), release 0-8 1.8 (1.4).
- Official, 10 per task: **75/100** (79). Without the ramekin 74/90 = base 74/90; no_grasp 14 (13), missed_plate 6 (7).
  on_ramekin **1/10** (5): all 9 fail again on replay; films: fingers land off-centre on the raised bowl's rim and tip
  it off the ramekin (6 no_grasp), or hold it tilted and miss the plate (3).
- Read: on human-only labels neither component got accurate where the failures happen, so no gain (as the thesis
  predicts). The ramekin drop may be one seed, or the grasp target pulling toward the average grip height. Spatial
  50/50 stage 1 (spatial_grasp_near16_free, same day): expert grips 1.0 cm in the last 8 steps vs human 2.1 -> expert-only labels next.

## Expert-only data + grasp head (2026-12-01, `spatial_expert_grasp_near16_free` -> `spatial_expert_skills_grasp_near16`)
- Release head dropped on expert data: the expert's demos never open (episode ends at success, bowl still gripped);
  its only "opens" are re-grasps after a miss -> a release head trained there learns the wrong event (the 50/50 run
  spatial_grasp_release_near16_expert_free has that flaw: grasp 0.7 cm on expert / 2.8 human, unused).
- Stage 1 (expert noisy demos only, point + grasp near 16, 5k local): grasp last 8 steps **0.6 cm** (3.2 to go),
  8-16 steps 0.7 (8.3); pointing 99.8%. The sharpest component yet: one consistent teacher.
- Stage 2 (as the 92 base: 20k, init from the new stage 1): in-run /20: 7, 14, 19, final 20 (base 16 at the end).
  End: grasp 0-8 0.5 cm, steps 1.3; pointing 99.9%.
- Official, 10 per task: **96/100** (base 92, its best checkpoint 93). 8 tasks 10/10; failures between_plate_and_ramekin
  3 (no_grasp 2, dropped 1) + next_to_plate 1 (no_grasp). missed_plate 2 -> 0. One seed.
- Read (today's three grasp runs): the gain follows how accurate the component is near the close: ~2 cm none, 1.5 cm
  +5-7, 0.5 cm +4 on a 92 base. Next: seed 1; the 'between' task's failures.

## Average-spot grasp labels on human data (2026-12-01, `spatial_noisy_grasp_mean_near16_free` -> `spatial_noisy_skills_grasp_mean_near16`)
- Check (scratch_dec/grasp_modes): human grips are ONE cluster per task (~60° arc of the rim, sd 1-2 cm + 1.5 cm
  height), so MSE averaging lands on the rim (0.3-0.7 cm from a real grip): averaging was not the problem.
- The per-demo human head memorised its training demos (0.5 cm) and on held-out demos did worse than the task's
  average grip (2.5 vs 2.3 cm, 8 steps out): the 1-2 cm per-demo scatter is not readable from the frame.
- Change (libero_grasp spot='mean', data/libero/grasp_spots.json from grasp_spots.py): label = the task's average grip
  on the bowl seen from each frame's hand; 3 numbers, no steps; human demos with one close only; no release head.
- Stage 1: held-out last-8-step 0.9 cm (per-demo labels 2.3, expert 0.6). End of stage 2: 0.8 cm.
- Official, 10 per task: **81/100** vs base 79 (no grasp head), per-demo labels + release 75. no_grasp **5** vs 13 / 14
  (drawer 8/10 vs 5); dropped 5 (0) and missed_plate 9 (7) rose; ramekin still 4/10 (dropped 3). One seed.
- Read: the grip itself got much better; the total gain is small because failures moved downstream (dropped, plate).
- Drop films (film_failures.py ... dropped; replays not exact: 2 drop again, 1 no_grasp, 2 succeed): both repeats are
  grip failures, not carry slips: ramekin = rim caught, bowl tips off the raised ramekin; cabinet = closes off-centre,
  bowl rises and slides out. no_grasp + dropped = 10 vs base 13. Next = the grasp spot as an action INPUT.

## Grasp as an INPUT (2026-12-01, `spatial_noisy_grasp_model_gate` -> `spatial_noisy_skills_grasp_input`)
- Grasp model (own net, frozen): stage 1 point + average-spot offset + gate ("close within 16 steps", BCE on every
  row). Held-out: offset last 8 steps 1.0 cm; gate acc 97.6%, recall 89%, precision 93% at 0.5. Misses are half
  boundary (15-17 steps: 58%), half inside (5-9% of 0-12 steps); at 0.3: 93-97% inside, calls at 20-24 steps 10%.
- Policy (libero_grasp.GraspInputVerne): state + [offset / 5 cm, gate] (into the one state token); trained on the
  demo's OWN close + 0.5 cm noise; rollout feeds the grasp model's average spot when gate > 0.3. Init the point-only
  stage 1 (as base 79), new state columns zero, no grasp loss, 20k, no in-run evals, uncompiled.
- Official, 10 per task: **83/100** vs base 79, average spot as training-only target 81. no_grasp 9 (base 13, 81-run 5),
  dropped 2 (0 / 5), missed_plate 6 (7 / 9); ramekin 3/10 still the weak task. One seed.
- Action val 0.212 (base / 81-run ~0.25) is not comparable: val rows get the demo's own close as input.
- Input forced off (VERNE_GRASP_THRESHOLD=2, same weights): **41/100**, no_grasp 53 (between_plate_ramekin 0/10,
  on_ramekin 0/10, next_to_plate / next_to_ramekin / on_cookie_box 2/10). The policy relies on the input: off = "far
  from the close" in training. Films (between_plate_ramekin ep0, next_to_plate ep0): the hand reaches above the right
  bowl by ~step 40, then hovers there, fingers open, for the rest of the 220 steps: never descends, never closes.
  The input drives the final descent + close ("go" signal), not only the spot.
- Gate threshold 0.2 (same weights): **82/100** (0.3: 83), per task within 1 of 0.3, no_grasp 10 (9). The threshold
  barely matters: the remaining no_grasps are not gate misses.

## Components as inputs (2026-12-01, `spatial_noisy_component_model` -> `spatial_noisy_skills_components`)
- Component model (frozen): the grasp model + a visibility output per camera for the asked object (BCE on the seen
  labels). Held-out: pointing 95.0% right, offset last 8 steps 0.9 cm, gate 97.6% (recall 91%), visible top 100% /
  wrist 97.0%. Compiled: 16 s / 500 steps (23 uncompiled).
- Policy: state + 16 = bowl + plate x top + wrist x [row, col, visible] (zeros when not visible) + grasp [offset, gate].
  Training feeds the model's OWN precomputed outputs (points, visibility, gate; offset = the demo's own close + noise).
  Train vs held-out outputs: bowl err 0.19/0.22 vs 0.21/0.27 patches (top/wrist), plate 0.06/0.17 vs 0.08/0.23: no
  memorisation gap. 20k compiled at ~20 s / 1000 steps.
- Official, 10 per task: **90/100** vs grasp input 83, base 79. no_grasp 7, dropped 2, missed_plate **1** (6 / 7);
  ramekin 6/10 (3), 7 tasks 9/10, 3 tasks 10/10. One seed.
- Input-off checks (same weights, VERNE_COMPONENTS_OFF): plate points off **9/100** (missed_plate 45, still_holding 20,
  no_grasp 14, dropped 12); bowl points off **16/100** (no_grasp 76). The policy depends on both live points: the plate
  point drives the place / release, the live bowl point the grasp (the start point + grasp input alone no longer suffice).
- Seed 1 (Modal training, scripts/modal_app.py::libero_components, ~9 s / 1000 steps on the card compiled; eval
  local): **91/100** (seed 0: 90). no_grasp 4, missed_plate 3, dropped 2; ramekin 6/10 again (both seeds), drawer 8.
  Component model seed 1 matches seed 0 (held-out bowl err 0.20/0.27 patches, gate 97.2%). Two seeds: 90.5.

## Outlines in place of points (2026-12-01, `spatial_noisy_outline_model_10k` -> `spatial_noisy_skills_outline`)
- Labels: masks_npz.py on the 10 Spatial tasks (bowl, other_bowl, plate; human demos only, ~1 min for all), summed to
  8 x 8 per camera (fraction of each patch). At 8 x 8 a top-camera bowl touches ~4 patches, none half-covered (71% of
  frames): the top outline is a soft blob; the shape lives in the wrist view (~16 patches). Metric: soft IoU.
- Component model: outline head (per camera linear 64 tokens -> 64 logits, BCE on fractions) replaces the pointing loss;
  + average-spot grasp offset + gate. 5k: IoU top 0.72 / wrist 0.67, still rising -> 10k: 0.75 / 0.71, centre err
  0.18 / 0.36 patches; offset last 8 steps 0.9 cm; gate 96.8% (recall 85% vs 91% with points). Films of the outlines
  (scratch_dec/masks/outlines_pred.png): right bowl every time, wrist shapes close, faint on small edge objects.
- Precompute check: held-out soft IoU bowl top 0.66 / wrist 0.79, plate 0.88 / 0.70; gate 99.7% on training rows vs
  96.9% held-out (the gate's training-row outputs are too good: a small train/test gap).
- Policy: state + 260 (bowl, plate outlines x top, wrist + grasp offset + gate), else as the 90 runs (point-only
  stage 1 init, stage-2 pointing loss still on), 20k compiled local.
- Official, 10 per task: **94/100** (points: 90, 91). no_grasp 4, dropped 2, missed_plate **0**; 7 tasks 10/10;
  ramekin 6/10 again (all three runs), drawer 9, next_to_plate 9. One seed.
- Pointing loss off in stage 2 (`spatial_noisy_skills_outline_nopoint`, position=0, same init + inputs; trained on
  Modal A10, ~14 s / 1000 steps, ~5 min): **87/100** vs 94 with it on. no_grasp 9 (4), dropped 4 (2), missed_plate 0;
  ramekin 4/10, drawer 8. Action val 0.236 vs 0.229. One seed each, but the loss is all at the grip: the policy's own
  pointing still helps the grasp even with the outlines fed in.
- Outline-only POLICY stage 1 (`spatial_outline_only`, outline loss only, 10k, ~2 min): IoU top 0.85 / wrist 0.79,
  centre err 0.11 / 0.24 (sharper than the component model's 0.75 / 0.71: no grasp heads sharing the trunk). Not used
  yet: the user asked why the policy needs object training at all when the components feed it.
- NO policy stage 1 (`spatial_noisy_skills_outline_noinit`: video side untrained, position 0, same 260 inputs, 20k):
  action val 0.235 (94-run 0.229), official **85/100**. no_grasp 10, dropped 4, missed_plate 1; ramekin 3/10.
  vs pointing stage 1 + pointing loss 94, pointing loss off 87. The components carry placing (missed_plate ~0 in all);
  the GRIP still wants the policy's own object-trained video features. One seed each.
- libero.stage2: position 0 now skips the pointing batch entirely (faster) and drops the pointing columns from the log.
- Outline only in the policy's PATCHES + grasp input (`spatial_noisy_skills_outline_aux_grasp`: init the outline-only
  stage 1 with its head, stage-2 outline loss weight 1, no pointing; only input = grasp offset + gate, true values in
  training, the outline component model's grasp heads at rollout, gate > 0.3): outline IoU held 0.83 / 0.79 through
  stage 2; action val 0.266 (highest of the day). Official **86/100**: 9 tasks 86/90 (94-run 88/90, 83-run 80/90;
  drawer 10/10, first time), but on_ramekin **0/10** (no_grasp 7, wrong_bowl 3: goes to the other bowl). One seed.
- Outlines EVERYWHERE, no pointing (`spatial_noisy_skills_outline_full`: outline-only stage 1 + stage-2 outline loss +
  outline and grasp inputs from the component model; = the 94 run with pointing -> outlines): own outline IoU held
  0.83 / 0.79, action val 0.258. Official **88/100**: the 9 other tasks 87/90 (94-run 88/90), drawer 8, 7 tasks 10/10;
  on_ramekin **1/10** (no_grasp 6, dropped 3; 94-run 6/10). Outline inputs fixed the wrong-bowl (0) but not the
  ramekin grip. Note: the inputs also enter the VIDEO side's state token, so in action batches the patches can copy the
  fed outline; the stage-2 outline loss is computed with the inputs zeroed. Next: inputs to the action side only.
- Inputs to the ACTION side only (`spatial_noisy_skills_outline_action_only`, else as the 88 run; video side verified
  blind to the 260 inputs): action val 0.257, own outline IoU 0.83 / 0.79 (same as 88). Official **83/100**: 9 others
  81/90 (88-run 87/90), no_grasp 14; on_ramekin 2/10 (no_grasp 8). One seed: the video side reading the inputs was
  helping, mostly the grip.
- Grasp-pretrained patches (`spatial_noisy_skills_outline_grasp_aux`: init the outline component model's own weights,
  heads kept; stage-2 side losses outline + grasp offset + gate; inputs action side only): action val **0.217** (lowest
  of the day), own outline 0.77 / 0.75, own grasp 0.9 cm, gate 96.5%; ~40 s / 1000 steps (3 side batches). Official
  **86/100** (same setup without grasp pretraining: 83): no_grasp 8 (14), missed_plate 3, still_holding 2, dropped 1;
  on_ramekin 3/10, wooden_cabinet 7. One seed.
- Day's outline table (seed 0, one each): pointing 94 | outline everywhere 88 | outline in patches + grasp input 86 |
  grasp-pretrained patches, action-side inputs 86 | no policy stage 1 85 | action-side inputs 83. Spread ~6 below the
  pointing run; the ramekin (1-6/10) is most of it. Seeds needed before reading 83-88 differences.
- Ramekin: pointing (94-run) vs outline-everywhere (88-run), all 10 episodes replayed with the hand-minus-bowl offset at
  the first close (scratch_dec/ramekin_compare/replay.py; replays not exact: 8/10 vs 1/10). Pointing closes at
  [2.7, -2.2, 2.8] cm (sd 1.7 / 1.9 / 0.5), bowl tilt max median 18 deg (resting 13.7 on the ramekin), 1.5 closes;
  outline closes at [5.3, -1.5, 2.5] (+2.6 cm in x: beyond the bowl), tilt 52 deg, 3.2 closes (re-tries). Human demos
  [1.8, -4.7, 3.8]. Wrist films: pointing's hand is right over the near rim (bowl fills the view); outline's bowl sits
  small at the bottom edge: the fingers close on the far edge from beyond and tip the raised bowl off.
- The 86 run with outline -> POINTING everywhere (`spatial_noisy_skills_points_grasp_aux`: init the points component
  model's own weights, side losses pointing + grasp + gate, 16 inputs action side only): own pointing 96.4% (0.11
  patches), grasp 0.9 cm, action val 0.242. Official **84/100** (predicted ~90, ramekin 5-7): 9 others 82/90, no_grasp
  11, missed_plate 4; on_ramekin **2/10**. Pointing in the patches did NOT bring the ramekin back here: the common
  factor of the low runs is the inputs on the action side only (83, 86, 84) vs both sides (88, 90, 91, 94).
- Same with inputs on BOTH sides (`spatial_noisy_skills_points_grasp_aux_both`): training numbers = the 84 run's
  (val 0.234, pointing 96.3%, grasp 0.9 cm). Official **86/100**: 9 others 83/90, no_grasp 8, missed_plate 5;
  on_ramekin 3/10. So input wiring is NOT the whole story: this run differs from the 90 / 91 runs (both sides,
  ramekin 6/10) by its init (the component model's trunk instead of the point-only stage 1) and the grasp side loss.
  Suspect: starting the policy from the component model's weights. One seed each throughout.

## The 94 recipe, seed 1 (2026-12-01, local, 4060)
- Recipe: outline + grasp inputs (frozen outline component model) to both patches and actions; policy init = point-only
  stage 1; stage-2 pointing loss on; data = human + noisy replays (libero_spatial_noisy).
- Component model seed 1 (`spatial_noisy_outline_model_10k/seed1`, 10k): IoU 0.74 / 0.71 (seed 0 0.75 / 0.71), gate
  acc 97.5% recall 89%. Policy seed 1 (`spatial_noisy_skills_outline/seed1`, 20k): val 0.250 (seed 0 0.229).
- Official, 10 per task: **94/100** (seed 0 94). no_grasp 5, dropped 1, missed_plate 0; ramekin 7/10, next_to_plate
  8, drawer 9, 7 tasks 10/10. Two seeds: 94, 94 (points as inputs: 90, 91).
- Bug fixed on the way: stage2_components_job overwrote its `outline` loss weight with the model's kind, so an outline
  model forced the policy's outline head + loss on (init load failed). Seed 0 predates it; the other outline runs
  passed outline=1.0 explicitly, so their records stand. Eval outside a chain needs VERNE_LIBERO_SUITE set.
