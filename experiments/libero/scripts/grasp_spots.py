# Per LIBERO-Spatial human demo: where the hand closed for the grasp (the last close before the bowl lifts), relative
# to the bowl centre at that moment (world axes, metres), and per task the average of that over the training demos
# (5-49, one close before the lift) -> data/libero/grasp_spots.json, the labels of libero_grasp's spot='mean'.
#   MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/grasp_spots.py
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402
import to_npz  # noqa: E402

BOWL = 'akita_black_bowl_1_main'
out = {}
for path in sorted((R.REPO / 'data/libero/libero_spatial').glob('*_demo.hdf5')):
    stem = path.name[:-len('_demo.hdf5')]
    with h5py.File(path) as f:
        env = to_npz.make_env(f, stem)
        sim = env.env.sim
        demos = {}
        for k in sorted(f['data'], key=lambda s: int(s.split('_')[1])):
            e = f['data'][k]
            acts, states = e['actions'][()], e['states'][()]
            hp, bowl = [], []
            for s in states:
                sim.set_state_from_flattened(s)
                sim.forward()
                hp.append(R.hand(env)[0])
                bowl.append(R.body_pos(env, BOWL))
            hp, bowl = np.array(hp), np.array(bowl)
            up = bowl[:, 2] > bowl[0, 2] + 0.01
            if not up.any():
                continue
            first_up = int(np.argmax(up))
            grip = acts[:, 6]
            on = np.flatnonzero((grip > 0) & (np.r_[-1.0, grip[:-1]] <= 0))
            on = on[on < first_up]
            if not len(on):
                continue
            g = int(on[-1])
            demos[int(k.split('_')[1])] = {'off': (hp[g] - bowl[g]).tolist(), 'closes_before_lift': len(on)}
        env.close()
    train = [v['off'] for k, v in demos.items() if k >= 5 and v['closes_before_lift'] == 1]
    out[stem] = {'mean': np.mean(train, 0).tolist(), 'n_mean': len(train), 'demos': demos}
    print(f'{stem[:60]:60s} mean {np.round(100 * np.mean(train, 0), 1)} cm  sd {np.round(100 * np.std(train, 0), 1)}  '
          f'n {len(train)} of {len(demos)}', flush=True)
(R.REPO / 'data/libero/grasp_spots.json').write_text(json.dumps(out))
print('done')
