# Re-run and film a rollout.py result's failed episodes (episodes are seeded by their index, so the same run replays).
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python \
#       experiments/libero/scripts/film_failures.py RUN_DIR WEIGHTS [task substring, e.g. KITCHEN] [failure type, e.g. dropped]
# -> scratch_nov/libero/rollouts/<run>_<weights stem>_failures/<task>_ep<i>_<now: success|fail>_<mode then>.mp4
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import torch

import rollout as R

run, weights = Path(sys.argv[1]), sys.argv[2]
only = sys.argv[3] if len(sys.argv) > 3 else ''
kind = sys.argv[4] if len(sys.argv) > 4 else ''  # only this failure type
res = json.loads((run / f'rollouts_{Path(weights).stem}.json').read_text())
st = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
net = R.Verne(n_words=len(R.L.WORDS), state_dim=R.L.STATE, frames='pixels').cuda().eval()
net.load_state_dict({k: v for k, v in torch.load(run / weights).items() if not k.startswith(('outline_out.', 'grasp_out'))})
out = R.REPO / 'scratch_nov/libero/rollouts' / f'{run.parent.name}_{run.name}_{Path(weights).stem}_failures'
out.mkdir(parents=True, exist_ok=True)
for task, tokens in R.TASKS.items():
    fails = [i for i, r in enumerate(res[task]) if not r[0] and kind in (r[-1] or '')]
    if not fails or only not in task:
        continue
    R.use(task)  # per-task step limit, point, failure types
    env, init = R.make_env(task)
    ins = R.L.skill_words(tokens)[None].cuda()
    for i in fails:
        film = []
        ok, n, _, mode = R.episode(net, st, env, init[i], ins, seed=i, film=film)
        name = f'{task}_ep{i}_{"success" if ok else "fail_" + mode}.mp4'
        iio.imwrite(out / name, np.stack(film), fps=20)
        print(f'{name}  now {mode}', flush=True)
    env.close()
print(f'films: {out}\n------ FINISHED ------', flush=True)
