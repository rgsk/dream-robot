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
#       [--seeds 1] [--target 5] [--max-steps 500] [--films 1]
import json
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


def rollout(env, runner, ep, seed: int, max_steps: int, film: list | None) -> tuple[bool, int]:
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


def score(run: Path, w: Path, seeds: int = 2, n_target: int = 10, max_steps: int = 500, films: int = 1) -> str:
    import imageio.v3 as iio

    from dream_robot.policies.verne import kitchen as K

    if json.loads((run / 'meta.json').read_text()).get('variant') == 'outline':
        from dream_robot.policies.verne import kitchen_outline as O
        runner = O.Runner(run, weights=w)
        runner.outline = True
    else:
        runner = K.Runner(run, weights=w)
    out = run / 'films' / w.stem
    parts = []
    for name, ds, ids, n_seeds in (
        ('pretrain', PRETRAIN, [i for i in demo_ids(PRETRAIN) if ('PickPlaceCounterToCabinet', i) not in K.DROP][:K.VAL_DEMOS], seeds),
        ('target', TARGET, demo_ids(TARGET)[:n_target], 1),
    ):
        env = RC.make_env(ds)
        ok, total, k = 0, 0, 0
        for i in ids:
            ep = RC.episode(ds, i)
            for s in range(n_seeds):
                film = [] if k < films else None
                good, steps = rollout(env, runner, ep, SEED + 100 * i + s, max_steps, film)
                ok, total = ok + good, total + 1
                if film:
                    out.mkdir(parents=True, exist_ok=True)
                    iio.imwrite(out / f'{name}_ep{i:06d}_s{s}_{"success" if good else "fail"}.mp4', np.stack(film),
                                fps=10)
                print(f'{w.name} {name} ep {i} seed {s}: {"success" if good else "fail"} ({steps} steps)', flush=True)
                k += 1
        env.close()
        parts.append(f'{name} {ok}/{total}')
    return '  '.join(parts)


def main(a: list[str]):
    run = Path(a[0])
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d  # noqa: E731
    w = Path(a[a.index('--file') + 1])
    t0 = time.time()
    line = score(run, w, opt('--seeds', 1), opt('--target', 5), opt('--max-steps', 500), opt('--films', 1))
    line = f'{w.name} {line} ({time.time() - t0:.0f} s)'
    with (run / 'evals.log').open('a') as f:
        f.write(line + '\n')
    print(line, flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
