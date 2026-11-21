# Per LIBERO-Spatial task, from its training demos (5-49): where the hand grasps relative to the bowl, its orientation
# there, where it lets go relative to the plate, and how fast it moves -> data/libero/expert_stats.json, the scripted
# expert's (expert.py) numbers. Grasp = the demo's last close before the bowl lifts; release = its first open after.
#   MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/expert_stats.py
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402
import to_npz  # noqa: E402

BOWL, PLATE = 'akita_black_bowl_1_main', 'plate_1_main'
out = {}
for stem in R.TASKS:
    with h5py.File(R.REPO / f'data/libero/libero_spatial/{stem}_demo.hdf5') as f:
        env = to_npz.make_env(f, stem)
        sim = env.env.sim
        g_off, g_rot, r_off, speed, pre, lift = [], [], [], [], [], []
        for k in sorted(f['data'], key=lambda s: int(s.split('_')[1])):
            if int(k.split('_')[1]) < 5:
                continue
            e = f['data'][k]
            acts, states = e['actions'][()], e['states'][()]
            hp, hr, bowl, plate = [], [], [], []
            for s in states:
                sim.set_state_from_flattened(s)
                sim.forward()
                p, r = R.hand(env)
                hp.append(p); hr.append(r); bowl.append(R.body_pos(env, BOWL)); plate.append(R.body_pos(env, PLATE))
            hp, bowl, plate = np.array(hp), np.array(bowl), np.array(plate)
            up = bowl[:, 2] > bowl[0, 2] + 0.01
            if not up.any():
                continue
            first_up = int(np.argmax(up))
            grip = acts[:, 6]
            on = np.flatnonzero((grip > 0) & (np.r_[-1.0, grip[:-1]] <= 0))
            on = on[on < first_up]
            if not len(on):  # the bowl rose before any close (bumped): no clean grasp in this demo
                continue
            g = int(on[-1])
            offs = np.flatnonzero((grip < 0) & (np.r_[1.0, grip[:-1]] > 0))
            offs = offs[offs > first_up]
            if not len(offs):
                continue
            rl = int(offs[0])
            g_off.append(hp[g] - bowl[g]); g_rot.append(Rotation.from_matrix(hr[g]).as_quat())
            r_off.append(hp[rl] - plate[rl]); pre.append(hp[max(g - 15, 0)] - bowl[g])
            lift.append(hp[min(first_up + 15, len(hp) - 1)] - hp[first_up])  # how the hand leaves with the bowl
            speed.append(np.linalg.norm(np.diff(hp, axis=0), axis=1))
        env.close()
    q = np.array(g_rot)
    q *= np.sign(q @ q[0])[:, None]  # one hemisphere before averaging
    sp = np.concatenate(speed)
    out[stem] = {'grasp_off': np.median(g_off, 0).tolist(), 'grasp_off_std': np.std(g_off, 0).tolist(),
                 'grasp_quat': (q.mean(0) / np.linalg.norm(q.mean(0))).tolist(),
                 'release_off': np.median(r_off, 0).tolist(), 'release_off_std': np.std(r_off, 0).tolist(),
                 'pregrasp_off': np.median(pre, 0).tolist(), 'lift_vec': np.median(lift, 0).tolist(), 'speed_p50': float(np.percentile(sp, 50)),
                 'speed_p90': float(np.percentile(sp, 90)), 'n': len(g_off)}
    o = out[stem]
    print(f'{stem[23:60]:38s} grasp {np.round(100 * np.array(o["grasp_off"]), 1)} cm (sd {np.round(100 * np.array(o["grasp_off_std"]), 1)}) '
          f'release {np.round(100 * np.array(o["release_off"]), 1)} cm  lift {np.round(100 * np.array(o["lift_vec"]), 1)} cm  speed p50 {100 * o["speed_p50"]:.2f} p90 {100 * o["speed_p90"]:.2f} cm/step  n {o["n"]}', flush=True)
(R.REPO / 'data/libero/expert_stats.json').write_text(json.dumps(out, indent=1))
