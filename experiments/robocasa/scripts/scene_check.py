# RoboCasa narrowed scene (2026-12-01): PickPlaceCounterToCabinet in ONE kitchen (layout, style fixed) with ONE object
# category, only the object's start random (LIBERO-like). Step 1 of the scripted expert: look at the scene.
# Env settings = the target dataset's (robot, controller, cameras), with layout / style / obj_groups overridden.
#
# Per seed: reset, render left | right | wrist at 256 px, print the object, the cabinet shelf centre and the hand
# (robot base frame, the frame the arm is driven in). Sheet -> scratch_dec/robocasa/expert/scene_<obj>_L<l>S<s>.png
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/scene_check.py [obj] [layout] [style] [n]
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_check as RC  # noqa: E402
import to_npz as T  # noqa: E402

TARGET = RC.REPO / 'envs/robocasa/src/robocasa/datasets/v1.0/target/atomic/PickPlaceCounterToCabinet/20250811/lerobot'
OUT = RC.REPO / 'scratch_dec/robocasa/expert'


def make_env(obj: str, layout: int, style: int, seed: int = 0, cab: str | None = None, bare: bool = True):
    # bare (2026-12-01, user: the shelf should be empty): no layout clutter (the dataset runs clutter_mode 1: glass
    # cups in cab_3) and no task distractors (distr_counter, distr_cab): only the object
    import robocasa  # noqa: F401
    import robosuite
    from robocasa.environments.kitchen.atomic import kitchen_pick_place as KP

    if bare and not hasattr(KP.PickPlaceCounterToCabinet, '_all_obj_cfgs'):
        KP.PickPlaceCounterToCabinet._all_obj_cfgs = KP.PickPlaceCounterToCabinet._get_obj_cfgs
        KP.PickPlaceCounterToCabinet._get_obj_cfgs = lambda self: [c for c in self._all_obj_cfgs() if c['name'] == 'obj']

    kw = dict(json.loads((TARGET / 'extras/dataset_meta.json').read_text())['env_args']['env_kwargs'])
    kw.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, layout_ids=layout,
              style_ids=style, obj_groups=obj, seed=seed, clutter_mode=0 if bare else 1)
    if cab:
        kw['cab_id'] = cab  # one cabinet: else the task picks one per episode
    kw.pop('layout_and_style_ids', None)
    return robosuite.make(**kw)


def to_base(env, p):
    # a world point -> the arm controller's origin frame (the frame its commands and RC.hand use)
    RC.hand(env)  # refreshes the controller's origin
    c = RC.osc(env)
    return c.origin_ori.T @ (p - c.origin_pos)


def main(obj='apple', layout=1, style=1, n=4, cab=None):
    import imageio.v3 as iio

    env = make_env(obj, layout, style, cab=cab)
    rows = []
    for s in range(n):
        env.reset()
        cen = T.centres(env, np.zeros(3))
        o = env.sim.data.body_xpos[env.sim.model.body_name2id(env.objects['obj'].root_body)]
        cat = env.get_ep_meta().get('lang', '')
        print(f'seed {s}: {cat}  cabinet {env.cab.name}\n  obj  world {np.round(o, 3)}  base {np.round(to_base(env, o), 3)}\n'
              f'  cab  base {np.round(to_base(env, cen["cab"]), 3)}\n  hand base {np.round(RC.hand(env)[0], 3)}',
              flush=True)
        rows.append(np.concatenate([env.sim.render(width=256, height=256, camera_name=c)[::-1] for c in T.CAMS], 1))
    env.close()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f'scene_{obj}_L{layout}S{style}.png'
    iio.imwrite(path, np.concatenate(rows, 0))
    print(f'sheet: {path}\n------ FINISHED ------', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(a[0] if a else 'apple', *(int(x) for x in a[1:4]), cab=a[4] if len(a) > 4 else None)
