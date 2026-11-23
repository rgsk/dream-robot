# RoboCasa replay check (2026-11-22, as LIBERO step 5 / scripts/hand_check.py): before training anything, do the
# demos replay, and can the arm be driven by AIM POSES (option B) instead of the recorded per-step deltas?
#
# Per demo (lerobot dataset: extras/episode_*/ states.npz, model.xml.gz, ep_meta.json): rebuild its kitchen from the
# saved model, set the first saved state, then run every recorded step two ways and score RoboCasa's own success
# check (success at any step counts, as an episode would stop there):
#   commands  the recorded 12 numbers as they are (the reference: how well the sim replays its own demo)
#   aim       the demo's aim pose at that step, driven from the LIVE hand by our driver; gripper / base / mode as
#             recorded (base is ~0: the robot stands still)
#
# The arm is OSC_POSE, deltas in the robot BASE frame (input_ref_frame 'base'), output_max 0.05 m / 0.5 rad.
# Hand = the controller's end effector in that frame (osc.goal_origin_to_eef_pose). Aim, per step (achieved mode):
#     p_aim = p_t + 0.05 · a[:3],   R_aim = exp(0.5 · a[3:6]) · R_t
# Driver, to reach (p, R) from the live hand (p_now, R_now):
#     a[:3] = clip((p − p_now) / 0.05),   a[3:6] = clip(axis_angle(R · R_nowᵀ) / 0.5)
#
# Prints per demo and in total: success per mode, the hand's mean distance from the recorded path (mm). Films the
# first FILMS demos per mode (left | right | wrist) to scratch_nov/robocasa/replay/<dataset>/.
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/replay_check.py LEROBOT_DIR [n_demos]
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[3]
POS_MAX, ROT_MAX = 0.05, 0.5
FILMS = 2
CAMS = ('robot0_agentview_left', 'robot0_agentview_right', 'robot0_eye_in_hand')
# lerobot action columns -> robosuite's (hdf5) order: eef pos 3, eef rot 3, gripper 1, base 4, mode 1
LEROBOT_TO_HDF5 = [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4]


def make_env(ds: Path):
    import robocasa  # noqa: F401  (registers the kitchen envs)
    import robosuite

    kw = dict(json.loads((ds / 'extras/dataset_meta.json').read_text())['env_args']['env_kwargs'])
    kw.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False)
    return robosuite.make(**kw)


def episode(ds: Path, i: int):
    ex = ds / f'extras/episode_{i:06d}'
    states = np.load(ex / 'states.npz')['states']
    with gzip.open(ex / 'model.xml.gz', 'rb') as f:
        xml = f.read().decode()
    meta = json.loads((ex / 'ep_meta.json').read_text())
    df = pd.read_parquet(next(ds.glob(f'data/*/episode_{i:06d}.parquet')))
    acts = np.stack(df['action'].to_list())[:, LEROBOT_TO_HDF5]
    return states, xml, meta, acts, df['task_index'].iloc[0] if 'task_index' in df else None


def reset_to(env, xml: str, meta: dict, state: np.ndarray):
    # RoboCasa's playback_dataset.reset_to: the episode's kitchen from its saved model, then its first state
    env.set_ep_meta(meta)
    env.reset()
    env.reset_from_xml_string(env.edit_model_xml(xml))
    env.sim.reset()
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    env.update_state()


def osc(env):
    return env.robots[0].composite_controller.part_controllers['right']


def hand(env) -> tuple[np.ndarray, np.ndarray]:
    # the controller's end effector in its reference (robot base) frame: position [3], rotation [3, 3]
    env.robots[0].composite_controller.update_state()
    c = osc(env)
    c.update(force=True)
    pose = c.goal_origin_to_eef_pose()
    return pose[:3, 3].copy(), pose[:3, :3].copy()


def recorded_hands(env, states):
    pos, rot = [], []
    for s in states:
        env.sim.set_state_from_flattened(s)
        env.sim.forward()
        p, r = hand(env)
        pos.append(p)
        rot.append(r)
    return np.array(pos), np.array(rot)


def aims(pos, rot, acts):
    gp = pos + POS_MAX * acts[:, :3]
    gr = Rotation.from_rotvec(ROT_MAX * acts[:, 3:6]).as_matrix() @ rot
    return gp, gr


def drive(p_now, r_now, p, r, rec):
    a = rec.copy()
    a[:3] = np.clip((p - p_now) / POS_MAX, -1, 1)
    a[3:6] = np.clip(Rotation.from_matrix(r @ r_now.T).as_rotvec() / ROT_MAX, -1, 1)
    return a


def frame(env):
    return np.concatenate([env.sim.render(width=256, height=256, camera_name=c)[::-1] for c in CAMS], 1)


def run(env, ep, mode, pos, rot, aim, film):
    states, xml, meta, acts, _ = ep
    reset_to(env, xml, meta, states[0])
    ok, dist = False, []
    for t, a in enumerate(acts):
        if mode == 'aim':
            p_now, r_now = hand(env)
            a = drive(p_now, r_now, aim[0][t], aim[1][t], a)
        env.step(a)
        dist.append(np.linalg.norm(hand(env)[0] - pos[min(t + 1, len(pos) - 1)]))
        ok = ok or bool(env._check_success())
        if film is not None and t % 2 == 0:
            film.append(frame(env))
    return ok, 1000 * float(np.mean(dist))


def main(ds: Path, n: int = 10):
    import imageio.v3 as iio

    env = make_env(ds)
    eps = [json.loads(line) for line in (ds / 'meta/episodes.jsonl').read_text().splitlines()]
    pick = [eps[round(k * (len(eps) - 1) / max(n - 1, 1))]['episode_index'] for k in range(n)]
    out = REPO / 'scratch_nov/robocasa/replay' / f'{ds.parents[1].name}_{ds.parent.name}'
    out.mkdir(parents=True, exist_ok=True)
    res = {'commands': [], 'aim': []}
    for k, i in enumerate(pick):
        ep = episode(ds, i)
        states, xml, meta, acts, _ = ep
        reset_to(env, xml, meta, states[0])
        if k == 0:  # the robot exists only after a reset
            print(f'goal_update_mode {osc(env)._goal_update_mode}', flush=True)
        pos, rot = recorded_hands(env, states)
        aim = aims(pos, rot, acts)
        line = []
        for mode in res:
            film = [] if k < FILMS else None
            ok, d = run(env, ep, mode, pos, rot, aim, film)
            res[mode].append((ok, d))
            line.append(f'{mode} {"ok" if ok else "FAIL"} {d:.1f} mm')
            if film:
                iio.imwrite(out / f'ep{i:06d}_{mode}_{"success" if ok else "fail"}.mp4', np.stack(film), fps=10)
        lang = meta.get('lang', '')
        print(f'ep {i:6d} ({len(acts)} steps, {lang}): ' + '   '.join(line), flush=True)
    env.close()
    print('total  ' + '   '.join(f'{m}: {sum(o for o, _ in r)}/{len(r)} (path {np.mean([d for _, d in r]):.1f} mm)'
                                  for m, r in res.items()), flush=True)
    print(f'films: {out}\n------ FINISHED ------', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), int(a[1]) if len(a) > 1 else 10)
