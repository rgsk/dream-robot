# RoboCasa evals of a Verne kitchen stage-2 policy (2026-11-23), in the RoboCasa venv; kitchen.stage2 launches one per
# weights snapshot (--file), as LIBERO's eval_snapshots.
#
# Scenes = demo scenes: reset to a demo's saved kitchen + first state; the points are that demo's first-frame labels
# (to_npz's: obj = the object's body, place = where the demo's object came to rest), in every first-frame camera
# where the item is visible. The policy drives; RoboCasa's own success check, any step (the episode stops there).
#   pretrain  the held-out pretrain demos (kitchen.VAL_DEMOS, never trained on), each with SEEDS sampling seeds
#   target    the first TARGET target-split demos (10 unseen kitchens, unseen object instances), one seed each
# -> RUN_DIR/evals.log, one line per weights file; films of the first rollout of each set: RUN_DIR/films/<weights>/
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/eval_snapshots.py RUN_DIR --file W
#       [--seeds 1] [--target 5] [--max-steps 500] [--films 1] [--workers 4]
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_check as RC  # noqa: E402
import to_npz as TN  # noqa: E402

DS = RC.REPO / 'envs/robocasa/src/robocasa/datasets/v1.0'
PRETRAIN = DS / 'pretrain/atomic/PickPlaceCounterToCabinet/20250819/lerobot'
TARGET = DS / 'target/atomic/PickPlaceCounterToCabinet/20250811/lerobot'
SEED = 1000
# the narrowed scene (2026-12-02, expert_demos.py): a run trained on an expert_* dataset is scored on SCENE_N fresh
# starts of that scene instead (scene seeds SCENE_SEED0.., never used for demos: those use env seeds 0-4)
SCENE = dict(obj='apple', layout=1, style=1, cab='cab_3_main_group')
SCENE_SEED0, SCENE_N = 100000, int(os.environ.get('VERNE_EVAL_SCENE_N', 20))


def demo_ids(ds: Path) -> list[int]:
    return sorted(json.loads(line)['episode_index'] for line in (ds / 'meta/episodes.jsonl').read_text().splitlines())


def render(env) -> np.ndarray:  # [3, 128, 128, 3] uint8, upright (as to_npz)
    return np.stack([env.sim.render(width=TN.SIZE, height=TN.SIZE, camera_name=c)[::-1] for c in TN.CAMS])


def labels(env, place) -> tuple[np.ndarray, np.ndarray]:
    # the first frame's points: centre [ITEMS, 3, 2] in patches, vis [ITEMS, 3] (kitchen.ITEMS order)
    from dream_robot.policies.verne import kitchen as K

    cen, bodies = TN.centres(env, place), TN.item_bodies(env)
    centre, vis = np.zeros((len(K.ITEMS), 3, 2), np.float32), np.zeros((len(K.ITEMS), 3), bool)
    for j, n in enumerate(K.ITEMS):
        if n not in cen:
            continue
        for c, cam in enumerate(TN.CAMS):
            rc, ok = TN.project(env, cam, cen[n][None])
            if ok[0] and TN.visible(env, cam, rc[0], bodies[n]):
                centre[j, c], vis[j, c] = rc[0] / 16, True
    return centre, vis


def scene_reset(env, scene_seed: int) -> np.ndarray:
    # a fresh start of the narrowed scene -> the place point (world): where the expert releases (RELEASE_BACK short of
    # the shelf centre) at the object's centre height over the floor (training labels: where it came to rest)
    import expert as X

    env.rng = np.random.default_rng(scene_seed)
    env.reset()
    floor, _ = X.shelf(env)
    c, bot, _ = X.obj_box(env)
    p = np.r_[floor[0] - X.RELEASE_BACK, floor[1], floor[2] + (c[2] - bot)]
    o = RC.osc(env)
    return o.origin_pos + o.origin_ori @ p


def rollout(env, runner, ep, seed: int, max_steps: int, film: list | None) -> tuple[bool, int]:
    if isinstance(ep, int):  # the narrowed scene: ep = its scene seed
        place = scene_reset(env, ep)
    else:
        states, xml, meta, _, _ = ep
        RC.reset_to(env, xml, meta, states[-1])  # where the demo's object came to rest = the place point
        place = env.sim.data.body_xpos[env.sim.model.body_name2id(env.objects['obj'].root_body)].copy()
        RC.reset_to(env, xml, meta, states[0])
    first = render(env)
    centre, vis = labels(env, place)
    if getattr(runner, 'outline', False):  # the outline variant: obj's first-frame outline too
        import masks_npz as MN
        runner.reset(first, centre, vis, MN.masks(env, TN.item_bodies(env))[0])
    else:
        runner.reset(first, centre, vis)
    torch.manual_seed(seed)
    now = first
    for t in range(max_steps):
        j, g = TN.joints(env)
        p_now, r_now = RC.hand(env)
        p, r, grip = runner.act(now, np.r_[j, g].astype(np.float32), p_now, r_now)
        rec = np.zeros(12)
        rec[6], rec[11] = (1.0 if grip > 0 else -1.0), -1.0  # gripper; base still; arm mode
        env.step(RC.drive(p_now, r_now, p, r, rec))
        now = render(env)
        if film is not None and t % 2 == 0:
            film.append(np.concatenate(list(now), 1))
        if env._check_success():
            return True, t + 1
    return False, max_steps


_W = {}  # per worker process: the runner and one env per dataset, built once


def _one(job):
    # one rollout in a worker: (run, w, name, ds, i, seed, max_steps, film_path or None) -> (name, i, s, good, steps)
    import imageio.v3 as iio

    from dream_robot.policies.verne import kitchen as K

    run, w, name, ds, i, s, max_steps, film_path = job
    if 'runner' not in _W:
        if json.loads((run / 'meta.json').read_text()).get('variant') == 'outline':
            from dream_robot.policies.verne import kitchen_outline as O
            _W['runner'] = O.Runner(run, weights=w)
            _W['runner'].outline = True
        else:
            _W['runner'] = K.Runner(run, weights=w)
    if ds not in _W:
        if ds == 'SCENE':
            import scene_check as SC
            _W[ds] = SC.make_env(SCENE['obj'], SCENE['layout'], SCENE['style'], cab=SCENE['cab'])
        else:
            _W[ds] = RC.make_env(ds)
    film = [] if film_path else None
    ep = i if ds == 'SCENE' else RC.episode(ds, i)
    good, steps = rollout(_W[ds], _W['runner'], ep, SEED + 100 * i + s, max_steps, film)
    if film:
        film_path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(film_path.with_name(f'{film_path.name}_{"success" if good else "fail"}.mp4'), np.stack(film), fps=10)
    print(f'{w.name} {name} ep {i} seed {s}: {"success" if good else "fail"} ({steps} steps)', flush=True)
    return name, good


def score(run: Path, w: Path, seeds: int = 2, n_target: int = 10, max_steps: int = 500, films: int = 1,
          workers: int = 4) -> str:
    # every rollout is independent: a pool of `workers` processes (2026-12-01: one process took ~6 min for 10
    # failing episodes of 500 steps, longer than 5k training steps), each with its own runner + envs
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from dream_robot.policies.verne import kitchen as K

    out = run / 'films' / w.stem
    jobs, names = [], []
    sets = (('pretrain', PRETRAIN, [i for i in demo_ids(PRETRAIN) if ('PickPlaceCounterToCabinet', i) not in K.DROP][:K.VAL_DEMOS], seeds),
            ('target', TARGET, demo_ids(TARGET)[:n_target], 1))
    if any('expert_' in Path(d).name for d in json.loads((run / 'meta.json').read_text()).get('datasets', [])):
        sets = (('scene', 'SCENE', list(range(SCENE_SEED0, SCENE_SEED0 + SCENE_N)), 1),)
    for name, ds, ids, n_seeds in sets:
        names.append(name)
        k = 0
        for i in ids:
            for s in range(n_seeds):
                film = out / f'{name}_ep{i:06d}_s{s}' if k < films else None
                jobs.append((run, w, name, ds, i, s, max_steps, film))
                k += 1
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=mp.get_context('spawn')) as ex:
        res = list(ex.map(_one, jobs))
    return '  '.join(f'{n} {sum(g for m, g in res if m == n)}/{sum(m == n for m, _ in res)}' for n in names)


def main(a: list[str]):
    run = Path(a[0])
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d  # noqa: E731
    w = Path(a[a.index('--file') + 1])
    t0 = time.time()
    line = score(run, w, opt('--seeds', 1), opt('--target', 5), opt('--max-steps', 500), opt('--films', 1),
                 opt('--workers', int(os.environ.get('VERNE_EVAL_WORKERS', 4))))
    line = f'{w.name} {line} ({time.time() - t0:.0f} s)'
    with (run / 'evals.log').open('a') as f:
        f.write(line + '\n')
    print(line, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
