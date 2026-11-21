# A scripted expert for LIBERO-Spatial's put(bowl, plate) (2026-11-21): it reads the sim (bowl, plate, whether the
# bowl is held) and the task's demo-measured numbers (expert_stats.py -> data/libero/expert_stats.json: grasp offset
# from the bowl, gripper orientation, release offset over the plate, hand speed). It decides from the CURRENT state
# every step, so it can answer from anywhere (a policy's mistake, a moved or dropped bowl): the teacher for DAgger.
# Sim state is used to make labels only; the policy still sees cameras + its own joints.
#
# Phases: approach (above the grasp spot) -> descend -> close -> lift -> carry (above the release spot) -> lower ->
# release -> retreat. Any phase that needs the bowl in hand and finds it not held -> reopen (open, rise, approach).
# Each step's aim = the hand + (target - hand) capped at STEP (the demos' ~1 cm/step), the task's grasp orientation.
#
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/expert.py [n per task] [films per task]
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402

BOWL, PLATE = 'akita_black_bowl_1_main', 'plate_1_main'
STATS = R.REPO / 'data/libero/expert_stats.json'
STEP = 0.045  # how far ahead each step AIMS (the arm covers ~1/4 of it per step: 0.045 -> ~1 cm/step, the demos'
# pace; 0.012 crawled at ~0.27 cm/step and timed out, 2026-11-21)
CARRY_STEP = 0.03  # gentler with the bowl in hand (at 0.045 the high bowls - drawer, cabinet top - slipped out mid-carry)
import os as _os

HELD_TOL = 0.09
LIFT_CHECK = 0.03  # the grasp is judged once the hand has risen this far (judged 6 steps in, a slow good lift
# looked empty and reopened)
ABOVE, LIFT, CARRY = 0.08, 0.12, 0.10  # approach height over the grasp spot, lift, carry height over the release spot
NEAR, NEAR_FINE = 0.01, 0.006
CLOSE_STEPS, OPEN_STEPS = 12, 10


class Expert:
    def __init__(self, stem: str):
        s = json.loads(STATS.read_text())[stem]
        self.g_off, self.r_off = np.array(s['grasp_off']), np.array(s['release_off'])
        self.lift = np.array(s['lift_vec'])  # how the demos' hand leaves with the bowl (15 steps after it rises):
        # up AND toward the plate; straight up hit the cabinet's top lifting out of the drawer (contacts, demos 7 / 11)
        self.rot = Rotation.from_quat(s['grasp_quat']).as_matrix()

    def reset(self, env):
        self.phase, self.k, self.z0 = 'approach', 0, R.body_pos(env, BOWL)[2]
        self.closed_at = None

    def held(self, env, grip_closed: bool) -> bool:
        # gripper closed and the bowl within HELD_TOL of the hand: true at any height. Measured (held_trace): a held
        # bowl stays 5.8-7.3 cm from the hand, but tilts in the fingers, so its offset DIRECTION drifts up to 3.4 cm
        # (a 3 cm offset check reopened on good grasps). Height checks ("1 cm above where it closed") read a bowl
        # carried DOWN from the drawer / cabinet top as lost and the expert let go itself (contacts: no collision
        # before 15 of 19 losses)
        b, h = R.body_pos(env, BOWL), R.hand(env)[0]
        return grip_closed and np.linalg.norm(h - b) < HELD_TOL

    def act(self, env) -> tuple[np.ndarray, np.ndarray, float]:
        # -> this step's aim (pos, rot) and gripper (+1 close / -1 open); advances the phase
        h = R.hand(env)[0]
        bowl, plate = R.body_pos(env, BOWL), R.body_pos(env, PLATE)
        grasp = bowl + self.g_off
        release = plate + self.r_off
        up = np.array([0, 0, 1.0])
        ph = self.phase
        holding = self.held(env, ph in ('lift', 'carry', 'lower'))
        judged = ph in ('carry', 'lower') or (ph == 'lift' and h[2] - self.closed_at[2] > LIFT_CHECK)
        if judged and not holding:
            ph = self.phase = 'reopen'
            self.k = 0
        if ph == 'approach':
            target, g = grasp + ABOVE * up, -1.0
            if np.linalg.norm(target - h) < NEAR:
                self.phase, self.k = 'descend', 0
        elif ph == 'descend':
            target, g = grasp, -1.0
            if np.linalg.norm(target - h) < NEAR_FINE or self.k > 30:
                self.phase, self.k = 'close', 0
        elif ph == 'close':
            target, g = grasp, 1.0
            if self.k >= CLOSE_STEPS:
                self.phase, self.k, self.closed_at = 'lift', 0, h.copy()
        elif ph == 'lift':
            target, g = self.closed_at + self.lift, 1.0
            if np.linalg.norm(target - h) < NEAR:
                self.phase, self.k = 'carry', 0
        elif ph == 'carry':
            target, g = release + CARRY * up, 1.0
            if np.linalg.norm(target - h) < NEAR:
                self.phase, self.k = 'lower', 0
        elif ph == 'lower':
            target, g = release, 1.0
            if np.linalg.norm(target - h) < NEAR_FINE or self.k > 30:
                self.phase, self.k = 'release', 0
        elif ph == 'release':
            target, g = release, -1.0
            if self.k >= OPEN_STEPS:
                self.phase, self.k = 'retreat', 0
        elif ph == 'reopen':  # open and rise, then approach again
            target, g = h + 0.05 * up, -1.0
            if self.k >= OPEN_STEPS:
                self.phase, self.k = 'approach', 0
        else:  # retreat
            target, g = release + ABOVE * up, -1.0
        self.k += 1
        d = target - h
        n = np.linalg.norm(d)
        step = CARRY_STEP if ph in ('carry', 'lower') else STEP
        return h + (d if n <= step else d * step / n), self.rot, g


GAP_EMPTY, GAP_OPEN = 0.003, 0.013  # finger gap (m): closed on air settles to 1-3 mm, on the rim 4-11 mm, open ~79;
# 25 mm caught the fingers still CLOSING (lifted before they reached the rim, then closed on air: smoke test)


class StatelessExpert(Expert):
    # The same moves, decided from the CURRENT state only (no phase memory), so it can label any state a policy
    # drives into: a phase-tracking expert lags the world when it isn't the one driving (it would still say
    # "descend, open" after the policy grasped: DAgger round 1's failure). Grasped = finger gap 3-25 mm and the bowl
    # within HELD_TOL of the hand.
    def reset(self, env):
        self.phase, self.b0 = 'start', R.body_pos(env, BOWL)  # the bowl's start: lift along the demos' vector near it

    def act(self, env, gap: float) -> tuple[np.ndarray, np.ndarray, float]:
        h = R.hand(env)[0]
        bowl, plate = R.body_pos(env, BOWL), R.body_pos(env, PLATE)
        spot, release = bowl + self.g_off, plate + self.r_off
        up = np.array([0, 0, 1.0])
        grasped = np.linalg.norm(h - bowl) < HELD_TOL and GAP_EMPTY < gap < GAP_OPEN
        if grasped:
            over = np.linalg.norm((h - release)[:2]) < 0.02
            if over and h[2] - release[2] < 0.01:
                target, g, self.phase = release, -1.0, 'release'
            elif over:
                target, g, self.phase = release, 1.0, 'lower'
            elif np.linalg.norm(bowl - self.b0) < 0.10:  # just picked up: leave the way the demos do (the drawer:
                # up and out, not into the cabinet's top; a high bowl skipped a height-based lift rule, smoke test)
                target, g, self.phase = h + self.lift / np.linalg.norm(self.lift) * 0.1, 1.0, 'lift'
            else:
                target, g, self.phase = release + CARRY * up, 1.0, 'carry'
        else:
            at_spot = np.linalg.norm(h - spot) < 0.015
            if at_spot and gap > GAP_EMPTY:
                target, g, self.phase = spot, 1.0, 'close'
            elif gap <= GAP_EMPTY or (gap < 0.07 and np.linalg.norm(h - bowl) >= HELD_TOL):
                # closed on nothing, or closing away from the bowl: open and rise
                target, g, self.phase = h + 0.05 * up, -1.0, 'reopen'
            elif gap < 0.07:  # closing within reach of the bowl, not at OUR spot: let that grasp finish (a policy's
                # own grasp 2 cm off our spot must not be labelled "open": DAgger round 1's failure)
                target, g, self.phase = h, 1.0, 'close'
            elif np.linalg.norm((h - spot)[:2]) < 0.01 and spot[2] - 0.005 < h[2] < spot[2] + ABOVE + 0.01:
                target, g, self.phase = spot, -1.0, 'descend'
            else:
                target, g, self.phase = spot + ABOVE * up, -1.0, 'approach'
        d = target - h
        n = np.linalg.norm(d)
        step = CARRY_STEP if self.phase in ('carry', 'lower') else STEP
        return h + (d if n <= step else d * step / n), self.rot, g


def gap_of(obs) -> float:
    q = obs['robot0_gripper_qpos']
    return float(q[0] - q[1])


def check(n: int = 10, films: int = 2, *tasks: str):
    # the expert alone from each task's training-demo start states (demos 5..), the eval's settle and step budget
    import h5py
    import imageio.v3 as iio

    import to_npz

    out_dir = R.REPO / 'scratch_nov/libero/expert'
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for stem in [s for s in R.TASKS if not tasks or any(t in s for t in tasks)]:
        with h5py.File(R.REPO / f'data/libero/libero_spatial/{stem}_demo.hdf5') as f:
            env = to_npz.make_env(f, stem)
            stateless = __import__('os').environ.get('EXPERT', 'stateless') == 'stateless'
            ex = StatelessExpert(stem) if stateless else Expert(stem)
            res = []
            t0 = time.time()
            for d in range(5, 5 + n):
                env.reset()
                obs = env.set_init_state(f['data'][f'demo_{d}']['states'][0])
                for _ in range(10):
                    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
                ex.reset(env)
                film = [] if len(res) < films else None
                ok, phases = False, []
                for t in range(R.MAX_STEPS):
                    p, r, g = ex.act(env, gap_of(obs)) if stateless else ex.act(env)
                    p_now, r_now = R.hand(env)
                    obs, _, _, _ = env.step(R.command(p_now, r_now, p, r, g))
                    if not phases or phases[-1] != ex.phase:
                        phases.append(ex.phase)
                    if film is not None:
                        film.append(np.kron(np.concatenate([obs['agentview_image'][::-1],
                                                            obs['robot0_eye_in_hand_image'][::-1]], 1),
                                            np.ones((3, 3, 1), np.uint8)))
                    if env.check_success():
                        ok = True
                        break
                res.append(ok)
                if film is not None:
                    iio.imwrite(out_dir / f'{stem[23:60]}_demo{d}_{"success" if ok else "fail"}.mp4', np.stack(film),
                                fps=20, macro_block_size=1)
                if not ok:
                    print(f'  demo{d} fail: phases {" > ".join(phases)}', flush=True)
            env.close()
        total += sum(res)
        print(f'{stem[23:]}: {sum(res)}/{n}  ({time.time() - t0:.0f} s)', flush=True)
    print(f'total {total}', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    check(int(a[0]), int(a[1]), *a[2:])
