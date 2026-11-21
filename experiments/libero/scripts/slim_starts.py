# Slim copies of LIBERO demo hdf5s for jobs that only need each demo's START state (RL collection, 2026-11-21):
# the data group's attrs (env_args: to_npz.make_env reads them) + every demo's first sim state. ~MB instead of ~GB,
# so they're cheap to upload to Modal. -> data/libero/starts/<suite>/<same name>
#   envs/libero/.venv/bin/python experiments/libero/scripts/slim_starts.py data/libero/libero_spatial/X_demo.hdf5 ...
import sys
from pathlib import Path

import h5py

for p in map(Path, sys.argv[1:]):
    out = p.parents[1] / 'starts' / p.parent.name / p.name
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(p) as f, h5py.File(out, 'w') as g:
        d = g.create_group('data')
        for k, v in f['data'].attrs.items():
            d.attrs[k] = v
        for k in f['data']:
            d.create_group(k).create_dataset('states', data=f['data'][k]['states'][:1])
    print(out, f'{out.stat().st_size / 1e6:.1f} MB', flush=True)
