# RL step 1 check (2026-11-21): does per-step noise (flow_rl.sample_noisy) leave Verne's success alone?
# (a) log_prob sanity: under the same weights, a sampled chain's log-prob = -1/2 Σ ε² -> mean -D·steps/2.
# (b) ramekin, the official 10 init states, sigma in SIGMAS, same seeds; final noisy-run weights.
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rl_noise_check.py
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402
from dream_robot.policies.verne import flow_rl  # noqa: E402
from dream_robot.policies.verne import libero as L  # noqa: E402
from dream_robot.policies.verne.model import Verne  # noqa: E402

RUN = Path('experiments/libero/runs/spatial_skills_noisy_local/seed0')
TASK = 'pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate'
SIGMAS = (0.0, 0.05, 0.1, 0.2)

st = {k: v.cuda() for k, v in torch.load(RUN / 'stats.pt').items()}
net = Verne(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels').cuda().eval()
net.load_state_dict(torch.load(RUN / 'weights.pt'))
env, init = R.make_env(TASK)
ins = L.skill_words(R.TASKS[TASK])[None].cuda()

# (a) one real observation, 64 chains
env.reset()
obs = env.set_init_state(init[0])
canvas, state = R.observe(obs)
fr = (torch.from_numpy(canvas)[None].cuda().float() / 127.5 - 1).expand(64, -1, -1, -1)
s = L.join(torch.from_numpy(state)[None].cuda(), torch.from_numpy(state)[None].cuda(), st['s_mean'], st['s_std'],
           L.point_input(torch.tensor([R.sim_point(env)], dtype=torch.float32).cuda() / 16)).expand(64, -1)
x, chain = flow_rl.sample_noisy(net, fr, s, ins.expand(64, -1), sigma=0.1)
with torch.no_grad():
    lp = flow_rl.log_prob(net, fr, s, ins.expand(64, -1), chain, sigma=0.1)
D = x[0].numel()
print(f'log_prob mean {lp.mean():.1f} (expected {-D * 4 / 2:.1f}), std {lp.std():.1f} (expected {np.sqrt(D * 4 / 2):.1f})',
      flush=True)

# (b) success vs sigma
for sigma in SIGMAS:
    R.sample = lambda net, f, s, i, sigma=sigma: flow_rl.sample_noisy(net, f, s, i, sigma)[0]
    res = [R.episode(net, st, env, init[i], ins, seed=i, film=None) for i in range(10)]
    modes = [m for ok, n, p, m in res if not ok]
    print(f'sigma {sigma}: {sum(ok for ok, *_ in res)}/10  failures {dict((m, modes.count(m)) for m in set(modes))}',
          flush=True)
