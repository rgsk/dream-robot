# DAgger with the demos as the expert (2026-11-21). Our policy DRIVES from a training demo's start state (episodes
# 5-49; the official 50 init states stay the test) and makes its own mistakes; every step is labelled from that same
# demo, DART-style: "carry on along the demo from the nearest point" when the hand is near the demo's path, "go back
# to it, gripper open" when it isn't. No scripted expert: the demo already knows the rim, the plate, when to close.
#
# The demo clock i: each step, the nearest demo point in [i, i + WINDOW] whose phase (0 bowl resting, 1 carried,
# 2 released) matches the world's. Within TRACK of it -> on path: label = the demo's aim there and its grip, the clock
# moves to it. Farther -> off path: label = the demo's aim at that point, grip OPEN unless the bowl is carried (a close
# on air or on the wrong rim -> "open, go back"); the clock holds.
# Corrections ("go back") only in two windows: before the grasp (bowl never carried yet) and the last PLACE demo steps
# before the release; elsewhere (lift, carry, after release) the label is always "carry on from the nearest demo point".
# Within NEAR_GRASP demo steps of the close the threshold is TRACK_GRASP (precise), else TRACK.
# On the path the clock runs at least one step per step (the demo pauses ~15 steps while closing). It may run
# LIFT_SLACK steps into the demo's lift with the bowl still down; the hand LIFT_CHECK above where it closed with the
# bowl down -> the grasp failed: the clock rewinds to 2 * NEAR_GRASP before the close (open, back up, grasp again).
# The bowl moving before it is carried is only logged (bowl_moved_at), never cut.
#
# -> data/libero/npz/<suite>_dagger/<task>.npz (to_npz.py's keys), episode ids 3000 + demo index. FILM=n films the
# first n per task into scratch_nov/libero/dagger/ (top | wrist; red dot = the policy's point, blue = the label's aim;
# border green follow / red go back; caption: who drives, follow / GO BACK, open / close).
# TAKEOVER=1 (check mode, nothing saved): after 5 off-path steps in a row the LABELS drive, to see they recover.
# DEMOS=5,7 only those demos; LIMIT=n only the first n training demos.
#
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/dagger_replays.py \
#       experiments/libero/runs/spatial_skills_noisy_local/seed0 weights.pt data/libero/libero_spatial/X_demo.hdf5 ...
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402
import to_npz  # noqa: E402
from dream_robot.policies.verne import hand as hand_mod  # noqa: E402
from dream_robot.policies.verne import libero as L  # noqa: E402
from dream_robot.policies.verne.model import Verne, sample  # noqa: E402

WINDOW, TRACK, MOVED, LIFTED, PLACE = 40, 0.04, 0.02, 0.01, 25  # TRACK 2 -> 4 cm: ramekin successes were 45% "off"
TAKEOVER = os.environ.get('TAKEOVER') == '1'
TRACK_GRASP, NEAR_GRASP = 0.015, 10  # within 10 demo steps of the close: 1.5 cm (4 cm called the drawer hover "on")
LIFT_SLACK, LIFT_CHECK = 30, 0.03  # demo steps into the lift the clock may run with the bowl still down; failed-grasp rise
FIRST_TRAIN = 5
OUT = to_npz.REPO / 'data/libero/npz'
FILMS = to_npz.REPO / 'scratch_nov/libero/dagger'
BOWL, PLATE = 'akita_black_bowl_1_main', 'plate_1_main'


def demo_track(env, e):
    # the demo's hand path, aims, grip, bowl position and phase per step
    sim = env.env.sim
    acts, states = e['actions'][()], e['states'][()]
    hp, hr, bowl = [], [], []
    for s in states:
        sim.set_state_from_flattened(s)
        sim.forward()
        p, r = R.hand(env)
        hp.append(p)
        hr.append(r)
        bowl.append(R.body_pos(env, BOWL))
    path, bowl = np.array(hp), np.array(bowl)
    g_pos, g_rot = to_npz.goals(path, np.array(hr), acts)
    up = bowl[:, 2] > bowl[0, 2] + LIFTED
    first_up = int(np.argmax(up)) if up.any() else len(up)
    last_up = len(up) - 1 - int(np.argmax(up[::-1])) if up.any() else len(up)
    phase = np.where(np.arange(len(up)) < first_up, 0, np.where(np.arange(len(up)) <= last_up, 1, 2))
    return path, g_pos, g_rot, acts[:, 6], bowl, phase


def world_phase(env, z0, was_carried, closed):
    # carried = up, near the hand AND the gripper commanded closed: a bowl let go onto the plate's rim sits 1.3 cm up
    # beside the hand and read as carried forever (TRACE, ramekin demo7: clock stuck at the demo's last carry step)
    b = R.body_pos(env, BOWL)
    carried = closed and b[2] > z0 + LIFTED and np.linalg.norm(b - R.hand(env)[0]) < 0.1
    return 1 if carried else (2 if was_carried else 0)


def episode(net, st, ins, env, e, where, film=None) -> tuple[dict, dict]:
    path, g_pos, g_rot, grip, d_bowl, d_phase = demo_track(env, e)
    env.reset()
    obs = env.set_init_state(e['states'][0])
    sim = env.env.sim
    for _ in range(10):  # settle as the eval does
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    canvas, state = R.observe(obs)
    prev, plan = state, []
    point = R.sim_point(env)
    pt = L.point_input(torch.tensor([point], dtype=torch.float32).cuda() / 16)
    b0 = R.body_pos(env, BOWL)
    z0 = b0[2]
    release = int(np.argmax(d_phase == 2)) if (d_phase == 2).any() else len(path)
    first_up = int(np.argmax(d_phase == 1)) if (d_phase == 1).any() else len(path)
    # the REAL grasp: the last close before the lift (a human may close in the air first and reopen: ramekin demo7
    # closes at 29, lifts at 81; rewinding to before 29 sent the hand far back up the approach)
    onsets = np.flatnonzero((grip > 0) & (np.r_[-1.0, grip[:-1]] <= 0))
    onsets = onsets[onsets < first_up]
    grasp = int(onsets[-1]) if len(onsets) else int(np.argmax(grip > 0))
    retries, close_z, last_g = 0, None, -1.0
    rows = {k: [] for k in ('top', 'wrist', 'joints', 'gripper', 'hand_pos', 'hand_rot', 'goal_pos', 'goal_rot', 'grip',
                            'pix', 'seen')}
    i, carried, off, end, moved, run_off, took = 0, False, 0, 'timeout', None, 0, None
    for t in range(R.MAX_STEPS):
        p_now, r_now = R.hand(env)
        ph = world_phase(env, z0, carried, last_g > 0)
        carried |= ph == 1
        if moved is None and ph == 0 and not carried and np.linalg.norm(R.body_pos(env, BOWL) - b0) > MOVED:
            moved = t  # logged only, no cut (2026-11-21: run the episode through)
        # label from the demo
        # the grasp failed = the hand has risen LIFT_CHECK above where it closed and the bowl is still down (physical;
        # the clock-based check, 5 demo steps into the lift, fired on good grasps whose slow early lift hadn't raised
        # the bowl 1 cm yet: the bowl hopped, 4-5 false retries per episode)
        if ph == 0 and close_z is not None and p_now[2] - close_z > LIFT_CHECK:
            i, retries, close_z = max(grasp - 2 * NEAR_GRASP, 0), retries + 1, None  # -> open, back up, grasp again
        js = np.arange(i, min(i + WINDOW, len(path)))
        ok = (d_phase[js] == ph) | ((ph == 0) & (js < first_up + LIFT_SLACK))  # into the demo's lift: the bowl may follow
        js = js[ok] if ok.any() else js[:1]
        d = np.linalg.norm(path[js] - p_now, axis=1)
        j = int(js[d.argmin()])
        correct = (ph == 0 and not carried) or (ph == 1 and j >= release - PLACE)  # grasp / release windows
        tight = (ph == 0 and grasp - NEAR_GRASP <= j <= grasp + NEAR_GRASP) or (ph == 1 and j >= release - NEAR_GRASP)
        # the close and the let-go: precise (TRACE, ramekin demo7: let go 2-4 cm off the demo's spot, still "on" at
        # 4 cm, the bowl landed on the plate's rim)
        on = d.min() < (TRACK_GRASP if tight else TRACK) or not correct
        if on:  # the clock runs at least one step per step: where the demo PAUSES (closing at the grasp, ~15 steps
            # on one spot) "nearest point" can't tell time and froze the clock (TRACE, ramekin demo5: stuck at 38 for 180 steps)
            cap = min(first_up + LIFT_SLACK, len(path)) - 1 if ph == 0 else len(path) - 1  # bowl down: never past the lift
            i = j = min(max(j, i + 1), cap)
            g = grip[j]
            if ph == 0 and g > 0 and close_z is None:
                close_z = p_now[2]  # where this grasp attempt closed
            elif ph == 0 and g < 0:
                close_z = None  # the demo opened again (its own re-grasp: ramekin demo7 closes at 29 in the air, lifts at 81)
            run_off = 0
        else:
            off += 1
            run_off += 1
            g = 1.0 if ph == 1 else -1.0
        if os.environ.get('TRACE') and t % 4 == 0:  # TRACE=1: the labeller's state every 4 steps
            print(f'    t{t} i{i} j{j} ph{ph} d{100 * d.min():.1f}cm on{int(on)} g{g:+.0f} '
                  f'bowl_dz{100 * (R.body_pos(env, BOWL)[2] - z0):.1f} hand_z{100 * p_now[2]:.1f} '
                  f'path_z{100 * path[j][2]:.1f} grasp{grasp} up{first_up} took{took} retries{retries}', flush=True)
        if TAKEOVER and run_off >= 5 and took is None:
            took = t  # from here the LABELS drive (a check that following them recovers; no data saved)
        rows['top'].append(obs['agentview_image'][::-1])
        rows['wrist'].append(obs['robot0_eye_in_hand_image'][::-1])
        rows['joints'].append(obs['robot0_joint_pos'].astype(np.float32))
        rows['gripper'].append(obs['robot0_gripper_qpos'].astype(np.float32))
        rows['hand_pos'].append(p_now)
        rows['hand_rot'].append(r_now)
        rows['goal_pos'].append(g_pos[j])
        rows['goal_rot'].append(g_rot[j])
        rows['grip'].append(g)
        pix = np.full((len(to_npz.NAMES), 2, 2), np.nan, np.float32)
        seen = np.zeros((len(to_npz.NAMES), 2), bool)
        for k, n in enumerate(to_npz.NAMES):
            if n in where:
                pix[k], seen[k] = to_npz.pixels(sim, to_npz.world_point(sim, where[n]))
        rows['pix'].append(pix)
        rows['seen'].append(seen)
        if film is not None:
            aim = to_npz.pixels(sim, g_pos[j])[0][0]
            film.append(frame(rows, (40, 200, 40) if on else (220, 40, 40), point, aim,
                              ('labels drive' if took is not None else 'policy drives') + (' | follow' if on else
                              ' | GO BACK') + (' | close' if g > 0 else ' | open')))
        # the POLICY acts (as rollout.episode)
        if not plan:
            fr = torch.from_numpy(canvas)[None].cuda().float() / 127.5 - 1
            s = L.join(torch.from_numpy(prev)[None].cuda(), torch.from_numpy(state)[None].cuda(), st['s_mean'],
                       st['s_std'], pt)
            raw = (sample(net, fr, s, ins) * st['a_std'] + st['a_mean'])[0].cpu().numpy()
            pos, rot = hand_mod.absolute(p_now[None], r_now[None], raw[:, :9])
            plan = [(pos[k], rot[k], raw[k, 9]) for k in range(R.N_EXEC)]
        p, r, gc = plan.pop(0)
        if took is not None:
            p, r, gc = g_pos[j], g_rot[j], g
            plan = []
        obs, _, _, _ = env.step(R.command(p_now, r_now, p, r, gc))
        last_g = gc
        prev, (canvas, state) = state, R.observe(obs)
        if env.check_success():
            end = 'success'
            break
    out = {k: np.stack(v) for k, v in rows.items()} if rows['top'] else None
    return out, {'end': end, 'steps': len(rows['top']), 'off': off, 'bowl_moved_at': moved, 'takeover_at': took,
                 'retries': retries}


def frame(rows, colour, point, aim=None, text=''):
    # top | wrist, red dot = the policy's point, blue dot = the label's aim, border green follow / red go back
    import cv2

    top = rows['top'][-1].copy()
    for (r, c), col in [(point, (255, 0, 0))] + ([(aim, (0, 90, 255))] if aim is not None else []):
        r, c = int(round(r)), int(round(c))
        if 0 <= r < top.shape[0] and 0 <= c < top.shape[1]:
            top[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = col
    f = np.pad(np.concatenate([top, rows['wrist'][-1]], 1), ((4, 4), (4, 4), (0, 0)))
    f[:4], f[-4:], f[:, :4], f[:, -4:] = [colour] * 4
    f = np.ascontiguousarray(np.kron(f, np.ones((3, 3, 1), np.uint8)))
    if text:
        cv2.putText(f, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return f


def convert(net, st, path: Path) -> None:
    import imageio.v3 as iio

    stem = path.name.removesuffix('_demo.hdf5')
    verb, obj, target = to_npz.SKILLS[stem]
    where = to_npz.WHERE[stem]
    ins = L.skill_words(R.TASKS[stem])[None].cuda()
    n_film = int(os.environ.get('FILM', 0))
    FILMS.mkdir(parents=True, exist_ok=True)
    parts, log = [], []
    with h5py.File(path) as f:
        env = to_npz.make_env(f, stem)
        demos = sorted(f['data'], key=lambda s: int(s.split('_')[1]))
        demos = demos[:FIRST_TRAIN + int(os.environ.get('LIMIT', 10**6))]
        if os.environ.get('DEMOS'):  # e.g. DEMOS=5,7: only these
            demos = [f'demo_{x}' for x in os.environ['DEMOS'].split(',')]
        for key in demos:
            n = int(key.split('_')[1])
            if n < FIRST_TRAIN:
                continue
            torch.manual_seed(n)
            film = [] if len(log) < n_film else None
            r, info = episode(net, st, ins, env, f['data'][key], where, film)
            log.append(info)
            print(f'  demo{n}: {info}', flush=True)
            if film:
                name = f'{stem[23:60]}_demo{n}_{"takeover_" if TAKEOVER else ""}{info["end"].split("@")[0]}.mp4'
                iio.imwrite(FILMS / name, np.stack(film), fps=20, macro_block_size=1)
                print('  film', FILMS / name, flush=True)
            if r is not None:
                r['episode'] = np.full(len(r['top']), 3000 + n, np.int32)
                parts.append(r)
        env.close()
    if TAKEOVER:
        return
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    N = len(cat['top'])
    action = np.zeros((N, 7), np.float32)
    action[:, 6] = cat.pop('grip')
    out = OUT / f'{path.parent.name}_dagger'
    out.mkdir(parents=True, exist_ok=True)
    tokens = np.array([to_npz.VERBS.index(verb), to_npz.NAMES.index(obj), to_npz.NAMES.index(target)], np.int64)
    np.savez(out / f'{stem}.npz', top=cat['top'], wrist=cat['wrist'], joints=cat['joints'], gripper=cat['gripper'],
             ee_pos=np.zeros((N, 3), np.float32), ee_ori=np.zeros((N, 3), np.float32), action=action,
             episode=cat['episode'], pix=cat['pix'], seen=cat['seen'],
             hand_pos=cat['hand_pos'].astype(np.float32), hand_rot=cat['hand_rot'].astype(np.float32),
             goal_pos=cat['goal_pos'].astype(np.float32), goal_rot=cat['goal_rot'].astype(np.float32),
             tokens=tokens, verbs=to_npz.VERBS, names=to_npz.NAMES,
             skill=f'{verb}({obj}{", " + target if target != "none" else ""})')
    ends = [x['end'].split('@')[0] for x in log]
    print(f'{stem}: {len(log)} episodes {dict((k, ends.count(k)) for k in sorted(set(ends)))}, {N} rows, '
          f'off-path {sum(x["off"] for x in log)}', flush=True)


if __name__ == '__main__':
    run, weights = Path(sys.argv[1]), sys.argv[2]
    st = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    net = Verne(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels').cuda().eval()
    net.load_state_dict(torch.load(run / weights))
    for p in sys.argv[3:]:
        convert(net, st, Path(p))
