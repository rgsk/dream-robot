# RoboCasa noisy replays (DART-style, 2026-12-01; as experiments/libero/scripts/noisy_replays.py, the data behind
# LIBERO's 63 -> 79 -> 94). Each TRAINING demo (not the first kitchen.VAL_DEMOS) replayed once in its own kitchen
# with our aim-pose driver (replay_check.drive, option B), with one push that knocks the hand off the demo's path; the
# demo's clock pauses from the push until the hand is back (within HOLD of one of its next path points, never jumping
# past a grip change). Labels = what the driver AIMED at each step (the held demo aim while paused), never the push:
# a frame off the path -> "go back". Kept only if RoboCasa's own success check passes (one retry with a fresh push).
#
# Push: a direction (side / ahead along the hand's travel / back / up / down, robot base frame), PUSH_STEPS steps of
# PUSH (x 5 cm per step at most): anywhere along the approach (40%), ending ~5 steps before the grasp (30%) or before
# the release (30%). Jam rule: a hand that stops short of the path (STUCK steps) resumes from its nearest point.
#
# Rows: to_npz.py's keys (3 cameras at 128 px rendered live, joints, hand, aims, pix / seen / vis of obj, place, cab,
# distractors), action = the recorded 12 numbers at the held demo step; episode = 1000 + demo index; + cases.
# Films: the first FILMS replays (left | right | wrist, red border while pushed) to scratch_dec/robocasa/noisy/.
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/noisy_replays.py LEROBOT_DIR OUT.npz [n_demos]
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_check as RC  # noqa: E402
import to_npz as T  # noqa: E402

PUSH_STEPS, PUSH, HOLD = 10, 0.6, 0.004
STILL, STUCK = 0.0005, 10  # held off the path and moving < 0.5 mm a step for 10 steps: jammed, resume anyway
WAYS = ('side', 'ahead', 'back', 'up', 'down')
# where the push lands (user, 2026-12-01): approach = the drift the human-only policy showed (wandering from the start);
# LIBERO's place pushes fixed placement, its grasp pushes barely moved grasp misses
PHASES, PHASE_P = ('approach', 'grasp', 'place'), (0.4, 0.3, 0.3)
VAL_DEMOS = 5  # = kitchen.VAL_DEMOS: the first demos of the dataset are held out, no replays of them
FILMS = 4


def label_row(env, place, bodies):
    # to_npz.convert's per-state labels: each name's centre per camera, in view, visible
    cen = T.centres(env, place)
    pix = np.full((len(T.NAMES), len(T.CAMS), 2), np.nan)
    seen = np.zeros((len(T.NAMES), len(T.CAMS)), bool)
    vis = np.zeros((len(T.NAMES), len(T.CAMS)), bool)
    for ci, cam in enumerate(T.CAMS):
        have = [n for n in T.NAMES if n in cen]
        rc, ok = T.project(env, cam, np.array([cen[n] for n in have]))
        for n, x, o in zip(have, rc, ok):
            j = T.NAMES.index(n)
            pix[j, ci], seen[j, ci] = x, o
            vis[j, ci] = o and T.visible(env, cam, x, bodies[n])
    return pix, seen, vis


def replay(env, ep, rng, film):
    # one noisy replay of a demo -> its rows (to_npz's keys) + case, or None if the task wasn't solved
    states, xml, meta, acts, _ = ep
    RC.reset_to(env, xml, meta, states[0])
    bodies = T.item_bodies(env)
    env.sim.set_state_from_flattened(states[-1])  # the placement point, as to_npz
    env.sim.forward()
    place = env.sim.data.body_xpos[env.sim.model.body_name2id(env.objects['obj'].root_body)].copy()
    pos, rot = RC.recorded_hands(env, states)
    g_pos, g_rot = RC.aims(pos, rot, acts)
    grip = np.sign(acts[:, 6])
    grasp = int(np.argmax(acts[:, 6] > 0))
    release = grasp + int(np.argmax(acts[grasp:, 6] < 0)) if (acts[grasp:, 6] < 0).any() else len(acts) - 1
    way = WAYS[rng.integers(len(WAYS))]
    phase = rng.choice(PHASES, p=PHASE_P)
    if phase == 'approach':  # anywhere on the way to the object, clear of the grasp window
        at = int(rng.integers(10, max(grasp - PUSH_STEPS - 20, 11)))
    else:
        at = (grasp if phase == 'grasp' else release) - PUSH_STEPS - 5 + int(rng.integers(-5, 6))
    at = int(np.clip(at, 1, len(acts) - PUSH_STEPS - 1))
    travel = pos[min(at + 5, len(pos) - 1)] - pos[at]
    travel /= np.linalg.norm(travel) + 1e-9
    side = np.cross(travel, [0, 0, 1.0])
    side /= np.linalg.norm(side) + 1e-9
    side *= rng.choice([-1, 1])
    d = {'side': side, 'ahead': travel, 'back': -travel, 'up': np.array([0, 0, 1.0]), 'down': np.array([0, 0, -1.0])}[way]

    RC.reset_to(env, xml, meta, states[0])
    rows = {k: [] for k in ('left', 'right', 'wrist', 'joints', 'gripper', 'hand_pos', 'hand_rot', 'goal_pos',
                            'goal_rot', 'action', 'pix', 'seen', 'vis')}
    i, ok, recovering, off = 0, False, False, 0.0
    still, stuck, last = 0, 0, np.zeros(3)
    for t in range(len(acts) + 150):
        if i >= len(acts):
            break
        p_now, r_now = RC.hand(env)
        imgs = [env.sim.render(width=T.SIZE, height=T.SIZE, camera_name=c)[::-1] for c in T.CAMS]
        for k, im in zip(('left', 'right', 'wrist'), imgs):
            rows[k].append(im)
        j, g = T.joints(env)
        rows['joints'].append(j)
        rows['gripper'].append(g)
        rows['hand_pos'].append(p_now)
        rows['hand_rot'].append(r_now)
        rows['goal_pos'].append(g_pos[i])  # the driver's aim this step (held while the clock is paused)
        rows['goal_rot'].append(g_rot[i])
        rows['action'].append(acts[i])
        for k, v in zip(('pix', 'seen', 'vis'), label_row(env, place, bodies)):
            rows[k].append(v)
        pushing = at <= t < at + PUSH_STEPS
        cmd = RC.drive(p_now, r_now, g_pos[i], g_rot[i], acts[i])
        if pushing:
            cmd[:3] = np.clip(PUSH * d, -1, 1)
        if film is not None:
            canvas = np.concatenate(imgs, 1).copy()
            if pushing:
                for edge in (np.s_[:3], np.s_[-3:], np.s_[:, :3], np.s_[:, -3:]):
                    canvas[edge] = (255, 0, 0)
            film.append(canvas)
        env.step(cmd)
        if pushing:
            recovering = True
            off = max(off, float(np.linalg.norm(RC.hand(env)[0] - pos[i])))
        elif not recovering:
            i += 1  # on the path: the demo's clock runs as recorded
        else:  # after the push: hold until the hand is back on one of the next path points, then resume from there;
            # or, if it stopped moving short of the path (jammed, e.g. the held object against the cabinet: ep 7,
            # 2026-12-01), resume from the nearest one anyway
            h = RC.hand(env)[0]
            still = still + 1 if np.linalg.norm(h - last) < STILL else 0
            last = h
            nxt = np.flatnonzero(grip[i:] != grip[i])
            near = np.linalg.norm(pos[i:i + min(40, nxt[0] if len(nxt) else 40) + 1] - h, axis=1)
            if near.min() < HOLD or still >= STUCK:
                stuck += still >= STUCK and near.min() >= HOLD
                i += int(near.argmin()) + 1
                recovering, still = False, 0
        if env._check_success():
            ok = True
            break
    case = f'{way}_{phase}'
    if not ok:
        return None, case, off, t + 1, stuck
    return {k: np.array(v) for k, v in rows.items()}, case, off, t + 1, stuck


def main(ds: Path, dst: Path, n: int | None = None, seed: int = 0, shard: int = 0, shards: int = 1):
    # shard k of n: demos k, k+n, ... -> dst with .shardk; merge(dst, n) joins them (one process = one core)
    import imageio.v3 as iio

    rng = np.random.default_rng([seed, shard])
    env = RC.make_env(ds)
    eps = [json.loads(line)['episode_index'] for line in (ds / 'meta/episodes.jsonl').read_text().splitlines()]
    eps = eps[VAL_DEMOS:]
    eps = (eps[:n] if n else eps)[shard::shards]
    films_left = FILMS if shard == 0 else 0
    if shards > 1:
        dst = dst.with_suffix(f'.shard{shard}.npz')
    films = RC.REPO / 'scratch_dec/robocasa/noisy' / dst.name.split('.')[0]
    films.mkdir(parents=True, exist_ok=True)
    parts, cases, tries, filmed = [], [], 0, 0
    for i in eps:
        ep = RC.episode(ds, i)
        for attempt in range(2):  # one retry with a fresh push
            tries += 1
            film = [] if filmed < films_left else None
            r, case, off, steps, stuck = replay(env, ep, rng, film)
            if film:
                filmed += 1
                iio.imwrite(films / f'ep{i:06d}_try{attempt}_{case}_{"success" if r else "fail"}.mp4', np.stack(film), fps=20)
            print(f'ep {i:6d} try {attempt}: {case:12s} pushed {100 * off:.1f} cm off  {steps} steps (demo '
                  f'{len(ep[3])})  {"ok" if r else "FAIL"}{"  (jam rule used)" if stuck else ""}', flush=True)
            if r is not None:
                r['episode'] = np.full(len(r['action']), 1000 + i)
                parts.append(r)
                cases.append(case)
                break
    env.close()
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **cat, names=np.array(T.NAMES), cams=np.array(T.CAMS), cases=np.array(cases),
             episodes=np.array([int(p['episode'][0]) for p in parts]),  # kept replays, one per case
             task=json.loads((ds / 'extras/dataset_meta.json').read_text())['env'])
    kinds = {c: cases.count(c) for c in sorted(set(cases))}
    print(f'{len(parts)} replays kept of {tries} tries ({len(eps)} demos), {len(cat["action"])} rows -> {dst}; {kinds}\n'
          f'films: {films}\n------ FINISHED ------', flush=True)


def merge(dst: Path, shards: int):
    # the shards' npz -> one dst (rows in demo order), shards deleted
    zs = [np.load(dst.with_suffix(f'.shard{k}.npz')) for k in range(shards)]
    order = np.argsort(np.concatenate([z['episodes'] for z in zs]), kind='stable')
    rows = [k for k in zs[0].files if k not in ('names', 'cams', 'cases', 'episodes', 'task')]
    out = {k: np.concatenate([z[k] for z in zs]) for k in rows}
    ep_order = np.argsort(out['episode'], kind='stable')
    out = {k: v[ep_order] for k, v in out.items()}
    cases = np.concatenate([z['cases'] for z in zs])[order]
    np.savez(dst, **out, names=zs[0]['names'], cams=zs[0]['cams'], cases=cases,
             episodes=np.concatenate([z['episodes'] for z in zs])[order], task=zs[0]['task'])
    for k in range(shards):
        dst.with_suffix(f'.shard{k}.npz').unlink()
    print(f'merged {shards} shards: {len(out["action"])} rows, {len(cases)} replays -> {dst}', flush=True)


if __name__ == '__main__':
    # ... LEROBOT_DIR OUT.npz [n_demos] [shard shards]  |  merge OUT.npz shards
    a = sys.argv[1:]
    if a[0] == 'merge':
        merge(Path(a[1]), int(a[2]))
    else:
        main(Path(a[0]), Path(a[1]), int(a[2]) if len(a) > 2 and a[2] != '0' else None, seed=int(os.environ.get('SEED', 0)),
             shard=int(a[3]) if len(a) > 3 else 0, shards=int(a[4]) if len(a) > 4 else 1)
