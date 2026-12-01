# RoboCasa365 demos -> one npz per dataset for Verne (2026-11-23, as experiments/libero/scripts/to_npz.py).
#
# Per demo (lerobot: extras/episode_*/ states.npz, model.xml.gz, ep_meta.json; data/*.parquet actions): rebuild its
# kitchen, then for every saved state: set it, render the 3 cameras at 128 px from the sim (what a rollout sees, not
# the dataset's 256 px videos), and read
#   joints [7], gripper [2]               the arm (the base stands still in these demos)
#   hand_pos [3], hand_rot [3, 3]         the controller's hand in the robot BASE frame (replay_check.hand)
#   goal_pos, goal_rot                    the aim: the recorded delta applied to the hand (replay_check.aims)
#   action [12]                           robosuite order: eef pos 3, eef rot 3, gripper 1, base 4, mode 1
#   pix [names, 3 cams, 2], seen [names, 3]  each name's centre in each camera (row, col, upright 128 px), in view
#   vis [names, 3]                        and actually visible there (its own surface within 3 px, segmentation)
# names: 'obj' (the object to pick), 'place' (where the demo's object came to rest: its body at the last state, held
# all episode; the target point for any put task), 'cab' (the floor centre of the cabinet's bottom shelf), the distractors ('distr_counter',
# 'distr_cab'); cats: each name's category ('cereal', 'cabinet', ...). Projection = robosuite's camera matrix without
# its rounding / clamping (an off-image point is out of view, not on the edge).
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/to_npz.py LEROBOT_DIR OUT.npz [n_demos]
# Check film: scratch_nov/robocasa/npz_check/<out stem>.mp4 (first 2 demos, dots: obj red, place green, cab blue).
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_check as RC  # noqa: E402

REPO = RC.REPO
CAMS = RC.CAMS  # left, right, wrist
SIZE = 128
NAMES = ('obj', 'place', 'cab', 'distr_counter', 'distr_cab')
DOT = {'obj': (255, 0, 0), 'place': (0, 200, 0), 'cab': (0, 80, 255)}


def centres(env, place: np.ndarray) -> dict:
    # world centre of each name: an object's body, the cabinet's interior box (mean of its interior sites' corners)
    sim, out = env.sim, {}
    out['place'] = place
    for n in NAMES:
        if n == 'place':
            continue
        if n == 'cab':  # the bottom shelf's floor centre (where the object goes; the whole interior of a wall
            # cabinet sits above the side cameras' view)
            sites = env.cab.get_int_sites(all_points=True, relative=False)
            pts = np.array(sites.get('level0', next(iter(sites.values()))) if sites else [env.cab.pos])
            out[n] = np.r_[pts[:, :2].mean(0), pts[:, 2].min()]
        elif n in env.objects:
            out[n] = sim.data.body_xpos[sim.model.body_name2id(env.objects[n].root_body)].copy()
    return out


def project(env, cam: str, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # world points [k, 3] -> (row, col) in the upright SIZE px image [k, 2], in view [k]
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    m = get_camera_transform_matrix(env.sim, cam, SIZE, SIZE)
    h = np.c_[pts, np.ones(len(pts))] @ m.T
    z = h[:, 2]
    uv = h[:, :2] / np.where(np.abs(z) > 1e-9, z, 1e-9)[:, None]
    rc = uv[:, ::-1]  # (row, col)
    seen = (z > 0) & (rc[:, 0] >= 0) & (rc[:, 0] < SIZE) & (rc[:, 1] >= 0) & (rc[:, 1] < SIZE)
    return rc, seen


def item_bodies(env) -> dict:
    # body ids that belong to each name: an object = every body under its root body; the cabinet = its fixture's
    # bodies (by name prefix)
    m = env.sim.model
    out = {}
    for n in NAMES:
        if n == 'place':
            continue
        if n == 'cab':
            pre = env.cab.naming_prefix
            out[n] = np.array([b for b in range(m.nbody) if (m.body(b).name or '').startswith(pre)])
        elif n in env.objects:
            root = m.body_name2id(env.objects[n].root_body)
            out[n] = np.flatnonzero(m.body_rootid == m.body_rootid[root])
    out['place'] = np.r_[out.get('obj', []), out.get('cab', [])].astype(int)  # visible = the object or the cabinet
    return out


def visible(env, cam: str, rc: np.ndarray, bodies: np.ndarray, r: int = 3) -> bool:
    # the item's own surface shows within r px of its labelled pixel (segmentation render: not hidden by a wall, the
    # arm, a door)
    import mujoco

    seg = env.sim.render(width=SIZE, height=SIZE, camera_name=cam, segmentation=True)[::-1]
    y, x = int(round(rc[0])), int(round(rc[1]))
    win = seg[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1].reshape(-1, 2)
    geoms = win[win[:, 0] == int(mujoco.mjtObj.mjOBJ_GEOM), 1]
    return bool(np.isin(env.sim.model.geom_bodyid[geoms], bodies).any()) if len(geoms) else False


def joints(env) -> tuple[np.ndarray, np.ndarray]:
    r = env.robots[0]
    q = env.sim.data.qpos
    return q[r._ref_joint_pos_indexes].copy(), q[r._ref_gripper_joint_pos_indexes['right']].copy()


def convert(env, ds: Path, i: int, film: list | None):
    states, xml, meta, acts, _ = RC.episode(ds, i)
    RC.reset_to(env, xml, meta, states[0])
    cats = {c['name']: c['info']['cat'] for c in meta['object_cfgs'] if 'info' in c} | {'cab': 'cabinet', 'place': 'cabinet'}
    rows = {k: [] for k in ('left', 'right', 'wrist', 'joints', 'gripper', 'hand_pos', 'hand_rot', 'pix', 'seen',
                            'vis')}
    bodies = item_bodies(env)
    # the placement point: where the demo's object came to rest (its body at the last state), held all episode
    env.sim.set_state_from_flattened(states[-1])
    env.sim.forward()
    place = env.sim.data.body_xpos[env.sim.model.body_name2id(env.objects['obj'].root_body)].copy()
    for s in states:
        env.sim.set_state_from_flattened(s)
        env.sim.forward()
        imgs = [env.sim.render(width=SIZE, height=SIZE, camera_name=c)[::-1] for c in CAMS]
        for k, im in zip(('left', 'right', 'wrist'), imgs):
            rows[k].append(im)
        j, g = joints(env)
        rows['joints'].append(j)
        rows['gripper'].append(g)
        p, r = RC.hand(env)
        rows['hand_pos'].append(p)
        rows['hand_rot'].append(r)
        cen = centres(env, place)
        pix = np.full((len(NAMES), len(CAMS), 2), np.nan)
        seen = np.zeros((len(NAMES), len(CAMS)), bool)
        vis = np.zeros((len(NAMES), len(CAMS)), bool)
        for ci, cam in enumerate(CAMS):
            have = [n for n in NAMES if n in cen]
            rc, ok = project(env, cam, np.array([cen[n] for n in have]))
            for n, x, o in zip(have, rc, ok):
                j = NAMES.index(n)
                pix[j, ci], seen[j, ci] = x, o
                vis[j, ci] = o and visible(env, cam, x, bodies[n])
        rows['pix'].append(pix)
        rows['seen'].append(seen)
        rows['vis'].append(vis)
        if film is not None:
            canvas = np.concatenate(imgs, 1).copy()
            for n, col in DOT.items():
                for ci in range(len(CAMS)):
                    if seen[NAMES.index(n), ci]:
                        r_, c_ = (int(v) for v in pix[NAMES.index(n), ci])
                        canvas[max(r_ - 2, 0):r_ + 3, ci * SIZE + max(c_ - 2, 0):ci * SIZE + c_ + 3] = col
            film.append(canvas)
    out = {k: np.array(v) for k, v in rows.items()}
    out['goal_pos'], out['goal_rot'] = RC.aims(out['hand_pos'], out['hand_rot'], acts)
    out['action'] = acts
    out['episode'] = np.full(len(acts), i)
    return out, [cats.get(n, '') for n in NAMES], meta.get('lang', '')


def per_kitchen(ds: Path, eps: list, k: int, held: int = 5) -> list:
    # the first `held` demos (the eval's target demos: kitchen.VAL_DEMOS holds them out) + the first k of every
    # kitchen (layout_id) among the rest (2026-12-01: target split = 10 kitchens x 40-59 demos, LIBERO's density)
    lay = {i: json.loads((ds / f'extras/episode_{i:06d}/ep_meta.json').read_text())['layout_id'] for i in eps}
    out, count = list(eps[:held]), {}
    for i in eps[held:]:
        if count.get(lay[i], 0) < k:
            out.append(i)
            count[lay[i]] = count.get(lay[i], 0) + 1
    return out


def main(ds: Path, dst: Path, n: int | None = None, k: int | None = None, shard: int = 0, shards: int = 1):
    # n: the first n demos; k: per_kitchen instead; shard of shards: every shards-th demo -> dst.shard<i>.npz (merge)
    import imageio.v3 as iio

    env = RC.make_env(ds)
    eps = [json.loads(line)['episode_index'] for line in (ds / 'meta/episodes.jsonl').read_text().splitlines()]
    eps = per_kitchen(ds, eps, k) if k else (eps[:n] if n else eps)
    eps = eps[shard::shards]
    if shards > 1:
        dst = dst.with_suffix(f'.shard{shard}.npz')
    parts, cats, langs = [], [], []
    check = REPO / 'scratch_nov/robocasa/npz_check'
    check.mkdir(parents=True, exist_ok=True)
    for j, i in enumerate(eps):
        film = [] if j < 2 and shard == 0 else None
        part, c, lang = convert(env, ds, i, film)
        parts.append(part)
        cats.append(c)
        langs.append(lang)
        if film:
            iio.imwrite(check / f'{dst.stem}_ep{i:06d}.mp4', np.stack(film), fps=20)
        seen, vis = part['seen'].mean(0), part['vis'].mean(0)  # [names, cams]
        print(f'ep {i:6d} {len(part["episode"])} steps  {lang}  in view / visible L,R,W: obj '
              f'{np.round(seen[0], 2).tolist()} / {np.round(vis[0], 2).tolist()}  place {np.round(seen[1], 2).tolist()} / '
              f'{np.round(vis[1], 2).tolist()}', flush=True)
    env.close()
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **cat, names=np.array(NAMES), cams=np.array(CAMS), cats=np.array(cats), langs=np.array(langs),
             episodes=np.array(eps), task=json.loads((ds / 'extras/dataset_meta.json').read_text())['env'])
    print(f'{len(cat["episode"])} rows, {len(eps)} demos -> {dst}\n------ FINISHED ------', flush=True)


def merge(dst: Path, shards: int):
    # the shards -> one dst in demo order (rows sorted by episode), shards deleted
    zs = [np.load(dst.with_suffix(f'.shard{i}.npz')) for i in range(shards)]
    per = ('cats', 'langs', 'episodes')
    order = np.argsort(np.concatenate([z['episodes'] for z in zs]), kind='stable')
    rows = [k for k in zs[0].files if k not in per + ('names', 'cams', 'task')]
    out = {k: np.concatenate([z[k] for z in zs]) for k in rows}
    o = np.argsort(out['episode'], kind='stable')
    out = {k: v[o] for k, v in out.items()}
    out |= {k: np.concatenate([z[k] for z in zs])[order] for k in per}
    np.savez(dst, **out, names=zs[0]['names'], cams=zs[0]['cams'], task=zs[0]['task'])
    for i in range(shards):
        dst.with_suffix(f'.shard{i}.npz').unlink()
    print(f'merged {shards} shards: {len(out["episode"])} rows, {len(out["episodes"])} demos -> {dst}', flush=True)


if __name__ == '__main__':
    # ... LEROBOT_DIR OUT.npz [n_demos] [--per-kitchen K] [--shard I N]  |  merge OUT.npz N
    a = sys.argv[1:]
    if a[0] == 'merge':
        merge(Path(a[1]), int(a[2]))
    else:
        opt = lambda f, i=1: a[a.index(f) + i] if f in a else None  # noqa: E731
        pos = [x for x in a if not x.startswith('--')]
        main(Path(a[0]), Path(a[1]), int(a[2]) if len(a) > 2 and not a[2].startswith('--') else None,
             k=int(opt('--per-kitchen')) if opt('--per-kitchen') else None,
             shard=int(opt('--shard')) if opt('--shard') else 0, shards=int(opt('--shard', 2)) if opt('--shard') else 1)
