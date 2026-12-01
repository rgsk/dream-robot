# RoboCasa scripted expert v0 (2026-12-01) for the narrowed scene (scene_check.py: one kitchen, one object category,
# one cabinet; only the object's start random). Reads the sim (object pose + size, the cabinet's bottom-shelf box) to
# plan waypoints in the arm's frame (the controller origin), then drives them with the policy's own aim driver
# (replay_check.drive): each step aims STEP toward the current waypoint, the start orientation (gripper down) held.
#
# Waypoints: above (object top + ABOVE) -> down (object centre) -> close (GRIP_STEPS) -> lift (carry height: the
# object's bottom CLEAR over the shelf floor) -> front (shelf centre, FRONT back toward the robot) -> in (shelf
# centre) -> lower (object bottom DROP over the floor) -> open (GRIP_STEPS) -> out (front again) -> home (the start
# pose: success also needs the gripper >= 25 cm from the object; 'out' alone left it ~17 cm away, v1b 2026-12-01). A waypoint is
# reached within TOL, or skipped after PHASE_MAX steps. Success = RoboCasa's own check, any step.
#
# Prints per episode: success, steps, phase reached, the object's height when lifted; films the first FILMS episodes
# (left | right | wrist) to scratch_dec/robocasa/expert/.
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/expert.py [n] [obj] [layout] [style] [cab]
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_check as RC  # noqa: E402
import scene_check as SC  # noqa: E402
import to_npz as T  # noqa: E402

STEP, TOL, PHASE_MAX, GRIP_STEPS = 0.03, 0.02, 120, 25
STALL, STALL_STEPS = 0.002, 5  # v1c: a waypoint the hand stops approaching (< 2 mm in 5 steps) counts as reached:
# v1b waited out PHASE_MAX holding the apple where the tilted hand / the cups kept it > 1 cm off
ABOVE, LOW, FRONT, CARRY_UP, RISE = 0.10, 0.01, 0.25, 0.17, 0.05  # v1d: carry 0.12 -> 0.17 over the floor (2 of 10 knocked
# off on the shelf's front edge going in; the ceiling is 0.27 over the floor)
# v1e (user): the object starts UNDER the cabinet's front (0.37-0.57 ahead, shelf from ~0.45): lifting in place drove
# it into the cabinet. Now: close -> rise RISE -> back to the front point (FRONT before the shelf) -> lift + tilt
# there -> in. Lift is measured at the front point.
RAY = 0.15  # v1d: free space looked for along the fingers' closing line (ep 7: the toaster blocked one finger)
# v1 (2026-12-01, from the human target demos: release with the hand 0.43-0.57 m ahead, 0.74-0.83 up, the gripper
# tilted 47-73 deg forward from down; v0's straight-down hand at the shelf centre stalled at full reach):
TILT, RELEASE_BACK, RELEASE_UP = 55.0, 0.04, 0.06  # v1b: 0.08 / 0.08 let the apple roll off the edge  # carry tilted; release before the shelf centre, over the floor
FILMS = int(__import__("os").environ.get("FILMS", 1))  # the first FILMS episodes saved; every failure is saved


def obj_box(env):
    # the object's centre, bottom and top in the arm frame
    o = env.objects['obj']
    p = env.sim.data.body_xpos[env.sim.model.body_name2id(o.root_body)]
    bot, top = SC.to_base(env, p + o.bottom_offset), SC.to_base(env, p + o.top_offset)
    return (bot + top) / 2, bot[2], top[2]


def free_space(env, axis):
    # metres of free space from the object's centre along +axis and -axis (arm frame, horizontal), up to RAY: rays
    # that skip the object itself
    import mujoco

    o = env.objects['obj']
    bid = env.sim.model.body_name2id(o.root_body)
    p = env.sim.data.body_xpos[bid] + (np.array(o.bottom_offset) + np.array(o.top_offset)) / 2
    c = RC.osc(env)
    a = c.origin_ori @ np.r_[axis[:2], 0]
    a /= np.linalg.norm(a) + 1e-9
    out = []
    for sgn in (1, -1):
        gid = np.zeros(1, np.int32)
        d = mujoco.mj_ray(env.sim.model._model, env.sim.data._data, p, sgn * a, None, 1, bid, gid)
        out.append(RAY if d < 0 else min(d, RAY))
    return min(out)


def grasp_twist(env, r0):
    # the hand orientation for the grasp: r0, or r0 turned 90 deg about the vertical, whichever leaves more free space
    # on both sides of the object along the fingers' closing line (the hand's y axis) -> (rotation, free m, turned)
    from scipy.spatial.transform import Rotation

    r90 = Rotation.from_euler('z', 90, degrees=True).as_matrix() @ r0
    f0, f90 = free_space(env, r0[:, 1]), free_space(env, r90[:, 1])
    return (r90, f90, True) if f90 > f0 + 0.01 else (r0, f0, False)


def shelf(env):
    # the cabinet's bottom shelf: floor centre and ceiling height, arm frame
    sites = env.cab.get_int_sites(all_points=True, relative=False)
    pts = np.array([SC.to_base(env, q) for q in sites.get('level0', next(iter(sites.values())))])
    return np.r_[pts[:, :2].mean(0), pts[:, 2].min()], pts[:, 2].max()


def plan(env):
    # waypoints (name, hand position, grip, tilted) in the arm frame
    c, bot, top = obj_box(env)
    floor, ceiling = shelf(env)
    grasp = c - np.r_[0, 0, LOW]
    carry = floor[2] + CARRY_UP
    rel = np.r_[floor[0] - RELEASE_BACK, floor[1], floor[2] + RELEASE_UP]
    front = np.r_[floor[0] - FRONT, floor[1], carry]
    up = grasp + np.r_[0, 0, RISE]
    back = np.r_[front[:2], up[2]]
    return [('above', np.r_[c[:2], top + ABOVE], -1, False), ('down', grasp, -1, False), ('close', grasp, 1, False),
            ('rise', up, 1, False), ('back', back, 1, False), ('lift', front, 1, True),
            ('in', np.r_[rel[:2], carry], 1, True), ('lower', rel, 1, True), ('open', rel, -1, True),
            ('out', front, -1, True), ('home', RC.hand(env)[0], -1, False)], \
        dict(obj_top=top, obj_h=top - bot, floor=floor[2], ceiling=ceiling, carry=carry)


def episode(env, film, log=None):
    # log: a list to get, per step BEFORE it, (sim state, aim position, aim rotation, the 12 commands): expert_demos.py
    env.reset()
    wps, info = plan(env)
    _, r_start = RC.hand(env)
    from scipy.spatial.transform import Rotation
    r0 = r_start  # v1e: grasp_twist removed (v1d: turned grasps missed, rays blind to the hand body)
    r_tilt = Rotation.from_euler('y', -TILT, degrees=True).as_matrix() @ r0  # gripper axis pitched forward (+x)
    k, n_in, ok, lifted, spent, trail = 0, 0, False, None, [], []
    for t in range(len(wps) * PHASE_MAX):
        name, target, grip, tilted = wps[k]
        p_now, r_now = RC.hand(env)
        aim = p_now + np.clip(target - p_now, -STEP, STEP)
        rec = np.zeros(12)
        rec[6], rec[11] = grip, -1.0
        r_aim = r_tilt if tilted else r0
        if log is not None:
            log.append((env.sim.get_state().flatten().copy(), aim.copy(), r_aim.copy(), rec.copy()))
        env.step(RC.drive(p_now, r_now, aim, r_aim, rec))
        if film is not None and t % 2 == 0:
            film.append(np.concatenate([env.sim.render(width=128, height=128, camera_name=c)[::-1] for c in T.CAMS], 1))
        if env._check_success():
            ok = True
            break
        n_in += 1
        h = RC.hand(env)[0]
        trail.append(h)
        stalled = n_in > STALL_STEPS and np.linalg.norm(h - trail[-1 - STALL_STEPS]) < STALL
        done = n_in >= GRIP_STEPS if name in ('close', 'open') else (np.linalg.norm(h - target) < TOL or stalled)
        if done or n_in >= PHASE_MAX:
            if name == 'lift':
                lifted = obj_box(env)[1] - info['obj_top'] + info['obj_h']  # bottom now minus bottom at the start
            spent.append(f'{name} {n_in}')
            if k == len(wps) - 1:
                break
            k, n_in = k + 1, 0
    info['spent'] = ', '.join(spent)
    info['end'] = obj_box(env)[0]  # where the object ended (arm frame)
    return ok, t + 1, wps[k][0], lifted, info


def main(n=10, obj='apple', layout=1, style=1, cab='cab_3_main_group'):
    import imageio.v3 as iio

    env = SC.make_env(obj, layout, style, cab=cab)
    out = SC.OUT / f'expert_{obj}_L{layout}S{style}'
    out.mkdir(parents=True, exist_ok=True)
    wins = 0
    for e in range(n):
        film = []  # every episode filmed; saved if it failed (or among the first FILMS)
        ok, steps, phase, lifted, info = episode(env, film)
        wins += ok
        lift = 'n/a' if lifted is None else f'{100 * lifted:.1f} cm'
        print(f'ep {e}: {"success" if ok else "FAIL"}  {steps} steps  last phase {phase}  object raised {lift}  '
              f'(obj h {100 * info["obj_h"]:.1f} cm, shelf floor {info["floor"]:.2f} ceiling {info["ceiling"]:.2f}, '
              f'carry {info["carry"]:.2f})  object ends at {np.round(info["end"], 2)}\n    steps per phase: {info["spent"]}', flush=True)
        if film and (not ok or e < FILMS):
            iio.imwrite(out / f'ep{e}_{"success" if ok else "fail"}.mp4', np.stack(film), fps=20)
    env.close()
    print(f'{wins}/{n} success\nfilms: {out}\n------ FINISHED ------', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(int(a[0]) if a else 10, a[1] if len(a) > 1 else 'apple', int(a[2]) if len(a) > 2 else 1,
         int(a[3]) if len(a) > 3 else 1, a[4] if len(a) > 4 else 'cab_3_main_group')
