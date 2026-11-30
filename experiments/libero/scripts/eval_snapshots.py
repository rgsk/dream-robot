# Short evals DURING a LIBERO stage-2 run (2026-11-21): watch RUN_DIR/ckpt/ for weights snapshots (stage2 writes one
# every 2000 steps) and score each on the first N official init states per task (seeded, noise-free, parallel sims via
# rl_collect.Collector), so a run isn't blind until its end (DAgger round 1 went 79 -> 45 unseen for 40 min). Runs
# beside the training, in the LIBERO venv; training is untouched. -> RUN_DIR/evals.log (one line per snapshot).
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/eval_snapshots.py RUN_DIR [N] [--once]
# It stops after weights.pt (the final weights) has been scored. --file PATH: score that one snapshot and exit (what
# libero.stage2 launches at each snapshot, 2026-11-21).
import os
import re
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault('N_ENVS', '2')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_collect  # noqa: E402
import rollout as R  # noqa: E402

SEED = 1000


def score(run: Path, w: Path, n: int, stats) -> tuple[int, int, dict]:
    from dream_robot.policies.verne import libero as L
    from dream_robot.policies.verne.model import Verne

    net = Verne(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels').cuda().eval()
    net.load_state_dict({k: v for k, v in torch.load(w, map_location='cuda').items()
                         if not k.startswith(('outline_out.', 'grasp_out'))})
    ok, total, modes = 0, 0, {}
    for stem in R.SPATIAL:
        col = rl_collect.Collector(stem, n_envs=min(n, int(os.environ['N_ENVS'])))
        ins = L.skill_words(R.TASKS[stem])[None].cuda()
        res = col.collect(net, stats, ins, [(f'init{i}', col.official[i]) for i in range(n)], 0.0, keep=False,
                          quiet=True, seed=SEED)
        col.close()
        ok += int(res['reward'].sum())
        total += n
        for m in res['mode']:
            if m != 'none':
                modes[m] = modes.get(m, 0) + 1
    # the stove skills (stove_spatial_5050): rollout.py's own episode, one sim, in turn (rl_collect is bowl-only);
    # their count goes in modes as 'stove': 'k/n'
    stove = 0
    for stem in R.STOVE:
        R.use(stem)
        env, init = R.make_env(stem)
        ins = L.skill_words(R.TASKS[stem])[None].cuda()
        stove += sum(R.episode(net, stats, env, init[i], ins, seed=SEED + i, film=None)[0] for i in range(n))
        env.close()
    R.use(next(iter(R.SPATIAL)))  # back to Spatial's limits for the next snapshot's collectors
    if R.STOVE:
        modes['stove'] = f'{stove}/{n * len(R.STOVE)}'
    return ok, total, modes


def one(run: Path, w: Path, n: int):
    stats = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    t0 = time.time()
    ok, total, modes = score(run, w, n, stats)
    with (run / 'evals.log').open('a') as f:
        f.write(f'{w.name} {ok}/{total} {modes} ({time.time() - t0:.0f} s)\n')


def main(run: Path, n: int = 2, once: bool = False):
    stats = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    log = run / 'evals.log'
    done = set(re.findall(r'^(\S+)', log.read_text(), re.M)) if log.exists() else set()
    while True:
        snaps = sorted((run / 'ckpt').glob('weights_step*.pt'), key=lambda p: int(re.findall(r'\d+', p.name)[0]))
        final = run / 'weights.pt'
        todo = [p for p in snaps + ([final] if final.exists() else []) if p.name not in done]
        for p in todo:
            time.sleep(5)  # let the write finish
            t0 = time.time()
            ok, total, modes = score(run, p, n, stats)
            line = f'{p.name} {ok}/{total} {modes} ({time.time() - t0:.0f} s)'
            with log.open('a') as f:
                f.write(line + '\n')
            print(line, flush=True)
            done.add(p.name)
        if once or 'weights.pt' in done:
            return
        time.sleep(30)


if __name__ == '__main__':
    a = sys.argv[1:]
    n = int(a[1]) if len(a) > 1 and a[1].isdigit() else 2
    if '--file' in a:
        one(Path(a[0]), Path(a[a.index('--file') + 1]), n)
    else:
        main(Path(a[0]), n, '--once' in a)
