# Does a policy act like the scripted expert or like the human demos? (2026-11-21, Arm C = human + expert mixed)
# The policy drives from the official init states exactly as rollout.py does; at every step the state-only expert
# (expert.StatelessExpert) says what IT would do there. Per expert phase: direction agreement (cosine between the
# policy's aim - hand and the expert's aim - hand), gripper agreement (same sign), and how far ahead each aims (cm).
# Run it on human-only, mixed and expert-only models and see where the mix sits.
#
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python \
#       experiments/libero/scripts/expert_agreement.py RUN_DIR WEIGHTS [episodes per task] [task substrings ...]
# -> RUN_DIR/agreement_<weights stem>.json (per task: per phase sums; per episode success)
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402
from expert import StatelessExpert, gap_of  # noqa: E402


def episode(net, st, env, init_state, ins, seed, ex, acc):
    torch.manual_seed(seed)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(10):
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    ex.reset(env)
    canvas, state = R.observe(obs)
    prev, plan = state, []
    point = R.sim_point(env)
    pt = R.L.point_input(torch.tensor([point], dtype=torch.float32).cuda() / 16)
    for t in range(R.MAX_STEPS):
        if not plan:
            frame = torch.from_numpy(canvas)[None].cuda().float() / 127.5 - 1
            s = R.L.join(torch.from_numpy(prev)[None].cuda(), torch.from_numpy(state)[None].cuda(), st['s_mean'],
                         st['s_std'], pt)
            raw = (R.sample(net, frame, s, ins) * st['a_std'] + st['a_mean'])[0].cpu().numpy()
            p0, r0 = R.hand(env)
            pos, rot = R.hand_mod.absolute(p0[None], r0[None], raw[:, :9])
            plan = [(pos[k], rot[k], raw[k, 9]) for k in range(R.N_EXEC)]
        p, r, g = plan.pop(0)
        p_now, r_now = R.hand(env)
        ep, _, eg = ex.act(env, gap_of(obs))  # the expert's view of this state (it does not drive)
        a, b = p - p_now, ep - p_now
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        q = acc[ex.phase]
        q['n'] += 1
        q['cos'] += float(a @ b / (na * nb)) if na > 1e-4 and nb > 1e-4 else 0.0
        q['grip'] += float(np.sign(g) == np.sign(eg))
        q['ahead_policy'] += 100 * na
        q['ahead_expert'] += 100 * nb
        obs, _, done, _ = env.step(R.command(p_now, r_now, p, r, g))
        prev, (canvas, state) = state, R.observe(obs)
        if done or R.solved(env):
            return True, t + 1
    return False, R.MAX_STEPS


def main(run: Path, weights: str, episodes: int = 10, *subs: str):
    st = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    net = R.Verne(n_words=len(R.L.WORDS), state_dim=R.L.STATE, frames='pixels').cuda().eval()
    net.load_state_dict(torch.load(run / weights))
    out = {}
    for task, tokens in R.SPATIAL.items():
        if subs and not any(s in task for s in subs):
            continue
        env, init = R.make_env(task)
        ins = R.L.skill_words(tokens)[None].cuda()
        ex = StatelessExpert(task)
        acc = defaultdict(lambda: defaultdict(float))
        res = [episode(net, st, env, init[i], ins, i, ex, acc) for i in range(min(episodes, len(init)))]
        env.close()
        out[task] = {'phases': {k: dict(v) for k, v in acc.items()}, 'episodes': res}
        tot = {k: sum(v[k] for v in acc.values()) for k in ('n', 'cos', 'grip', 'ahead_policy', 'ahead_expert')}
        print(f'{task}: {sum(r[0] for r in res)}/{len(res)}  steps {int(tot["n"])}  cos {tot["cos"] / tot["n"]:.2f}  '
              f'grip agree {tot["grip"] / tot["n"]:.0%}  ahead policy {tot["ahead_policy"] / tot["n"]:.2f} cm, '
              f'expert {tot["ahead_expert"] / tot["n"]:.2f} cm', flush=True)
    (run / f'agreement_{Path(weights).stem}.json').write_text(json.dumps(out, indent=1))
    print('------ FINISHED ------', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), a[1], int(a[2]) if len(a) > 2 else 10, *a[3:])
