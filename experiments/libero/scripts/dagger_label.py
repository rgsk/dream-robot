# The demo-anchored DAgger labeller (2026-11-21), as one object so the parallel collector (dagger_collect.py) and the
# single-sim check (dagger_replays.py, its original home: the rules' history is in its comments and notes.md) share it.
# Per step: Labeller.label(env) -> the demo's aim (goal pose), the gripper command, on/off the path. Its state can be
# copied and restored with the sim, for the proof runs.
#
# The rules (tuned on 12 episodes / 5 failures; takeover check 4 of 5 recover):
#   demo clock i; the nearest demo point in [i, i + WINDOW] whose phase (0 bowl resting, 1 carried, 2 released)
#   matches the world's; on the path -> follow it, the clock moves >= 1 step per step; off -> "go to the nearest demo
#   point", gripper open (closed if carried), the clock holds.
#   Corrections only before the grasp and in the last PLACE demo steps before the release; TRACK 4 cm, TRACK_GRASP
#   1.5 cm within NEAR_GRASP steps of the close and of the release. The grasp = the demo's last close before its lift.
#   Grasp failed = the hand LIFT_CHECK above where it closed, bowl still down -> the clock rewinds 2 * NEAR_GRASP
#   before the grasp. Bowl down: the clock never runs past the lift + LIFT_SLACK.
import copy

import numpy as np

import rollout as R
import to_npz

WINDOW, TRACK, TRACK_GRASP, NEAR_GRASP, PLACE = 40, 0.04, 0.015, 10, 25
LIFTED, LIFT_SLACK, LIFT_CHECK, MOVED = 0.01, 30, 0.03, 0.02
BOWL = 'akita_black_bowl_1_main'


class Labeller:
    def __init__(self, env, demo):
        # the demo's hand path, aims, grip and phase per step (replayed through the sim's states)
        sim = env.env.sim
        acts, states = demo['actions'][()], demo['states'][()]
        hp, hr, bowl = [], [], []
        for s in states:
            sim.set_state_from_flattened(s)
            sim.forward()
            p, r = R.hand(env)
            hp.append(p)
            hr.append(r)
            bowl.append(R.body_pos(env, BOWL))
        self.path, bowl = np.array(hp), np.array(bowl)
        self.g_pos, self.g_rot = to_npz.goals(self.path, np.array(hr), acts)
        self.grip = acts[:, 6]
        up = bowl[:, 2] > bowl[0, 2] + LIFTED
        n = len(up)
        self.first_up = int(np.argmax(up)) if up.any() else n
        last_up = n - 1 - int(np.argmax(up[::-1])) if up.any() else n
        self.phase = np.where(np.arange(n) < self.first_up, 0, np.where(np.arange(n) <= last_up, 1, 2))
        self.release = int(np.argmax(self.phase == 2)) if (self.phase == 2).any() else n
        onsets = np.flatnonzero((self.grip > 0) & (np.r_[-1.0, self.grip[:-1]] <= 0))
        onsets = onsets[onsets < self.first_up]
        self.grasp = int(onsets[-1]) if len(onsets) else int(np.argmax(self.grip > 0))
        self.start_state = states[0]

    def start(self, env):
        # after the reset + settle: the episode's state
        b0 = R.body_pos(env, BOWL)
        self.s = dict(i=0, carried=False, close_z=None, retries=0, last_g=-1.0, run_off=0, off=0, moved=None, t=0,
                      b0=b0, z0=b0[2])

    def state(self) -> dict:
        return copy.deepcopy(self.s)

    def restore(self, s: dict):
        self.s = copy.deepcopy(s)

    def label(self, env) -> tuple[np.ndarray, np.ndarray, float, bool]:
        # this step's label from the current sim state -> goal pos, goal rot, grip, on the path
        s, path = self.s, self.path
        p_now = R.hand(env)[0]
        b = R.body_pos(env, BOWL)
        carried_now = s['last_g'] > 0 and b[2] > s['z0'] + LIFTED and np.linalg.norm(b - p_now) < 0.1
        ph = 1 if carried_now else (2 if s['carried'] else 0)
        s['carried'] |= ph == 1
        if s['moved'] is None and ph == 0 and np.linalg.norm(b - s['b0']) > MOVED:
            s['moved'] = s['t']
        if ph == 0 and s['close_z'] is not None and p_now[2] - s['close_z'] > LIFT_CHECK:  # the grasp failed
            s['i'], s['retries'], s['close_z'] = max(self.grasp - 2 * NEAR_GRASP, 0), s['retries'] + 1, None
        js = np.arange(s['i'], min(s['i'] + WINDOW, len(path)))
        ok = (self.phase[js] == ph) | ((ph == 0) & (js < self.first_up + LIFT_SLACK))
        js = js[ok] if ok.any() else js[:1]
        d = np.linalg.norm(path[js] - p_now, axis=1)
        j = int(js[d.argmin()])
        correct = (ph == 0 and not s['carried']) or (ph == 1 and j >= self.release - PLACE)
        tight = (ph == 0 and self.grasp - NEAR_GRASP <= j <= self.grasp + NEAR_GRASP) or (
            ph == 1 and j >= self.release - NEAR_GRASP)
        on = bool(d.min() < (TRACK_GRASP if tight else TRACK) or not correct)
        if on:
            cap = min(self.first_up + LIFT_SLACK, len(path)) - 1 if ph == 0 else len(path) - 1
            s['i'] = j = min(max(j, s['i'] + 1), cap)
            g = float(self.grip[j])
            if ph == 0 and g > 0 and s['close_z'] is None:
                s['close_z'] = p_now[2]
            elif ph == 0 and g < 0:
                s['close_z'] = None
            s['run_off'] = 0
        else:
            s['off'] += 1
            s['run_off'] += 1
            g = 1.0 if ph == 1 else -1.0
        s['t'] += 1
        return self.g_pos[j], self.g_rot[j], g, on

    def executed(self, grip: float):
        # the gripper command actually sent this step (whoever drove)
        self.s['last_g'] = grip
