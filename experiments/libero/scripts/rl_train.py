# RL step 3 (2026-11-21): fine-tune Verne's own weights on one LIBERO-Spatial task with group-relative PPO on the
# noisy sampler (flow_rl). Each round:
#   1. collect: GROUP runs (sigma 0.2) from each of STARTS training-demo start states (rl_collect.Collector)
#   2. advantage per run = (reward - its group's mean) / (group std + 0.1); groups all-success / all-fail -> 0
#      (dropped: nothing to compare)
#   3. EPOCHS passes over the decisions with a nonzero advantage, minibatch B:
#        ratio = exp(log π_new(chain) - log π_old(chain))   (flow_rl.log_prob; old = the weights that collected)
#        loss  = -mean(min(ratio·A, clip(ratio, 1 ± CLIP_EPS)·A))  +  BC · flow loss on a batch of the task's demos
#      (the demo term keeps Verne near what it already does well)
#   4. every EVAL_EVERY rounds: the official init states, sigma 0 (the deterministic sampler = the published eval),
#      one run each -> success; weights saved.
# Log: per round collect success, groups used, approx KL (mean log π_old - log π_new), clip fraction, losses.
#
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rl_train.py \
#       RUN_DIR WEIGHTS TASK OUT_DIR [rounds]
# e.g. experiments/libero/runs/spatial_skills_noisy_local/seed0 weights.pt on_the_ramekin experiments/libero/runs/rl_ramekin/seed0 10
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_collect  # noqa: E402
import rollout as R  # noqa: E402

STARTS, GROUP = 16, 8  # 128 episodes per round
SIGMA = rl_collect.SIGMA
EPOCHS, B, CLIP_EPS = 2, 16, 0.2
LR = float(os.environ.get('LR', 3e-6))
BC, BC_B = float(os.environ.get('BC', 1.0)), 16  # weight and batch of the demo flow loss
EVAL_EVERY, N_EVAL = 2, 50  # official init states per eval (the protocol's 50)
EVAL_SEED = 1000  # the eval's starting noises: fixed (Collector.collect), the same for every run and round
SEED = int(os.environ.get('SEED', 0))
PG = float(os.environ.get('PG', 1))  # 0: the control (2026-11-21) - same loop, steps and evals, demo loss only


def demo_data(stem: str):
    # the task's clean + noisy-replay npz only (libero.load reads whole folders: link the two files into temp ones)
    from dream_robot.policies.verne import libero as L

    tmp = Path(tempfile.mkdtemp())
    folders = []
    for src in L.FOLDERS:
        dst = tmp / src.name
        dst.mkdir()
        if (src / f'{stem}.npz').exists():
            (dst / f'{stem}.npz').symlink_to(src / f'{stem}.npz')
            folders.append(dst)
    L.FOLDERS = tuple(folders)
    return L.load('cuda')


def evaluate(col, net, st, ins) -> dict:
    starts = [(f'init{i}', col.official[i]) for i in range(min(N_EVAL, len(col.official)))]
    res = col.collect(net, st, ins, starts, 0.0, keep=False, quiet=True, seed=EVAL_SEED)
    modes = [m for m in res['mode'] if m != 'none']
    return {'success': int(res['reward'].sum()), 'of': len(starts),
            'failures': {m: modes.count(m) for m in sorted(set(modes))}}


def main(run: Path, weights: str, task: str, out: Path, rounds: int = 10):
    from dream_robot.policies.verne import flow_rl
    from dream_robot.policies.verne import libero as L
    from dream_robot.policies.verne.model import Verne, loss as action_loss

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    (out / 'films').mkdir(parents=True, exist_ok=True)
    st = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    torch.save({k: v.cpu() for k, v in st.items()}, out / 'stats.pt')
    net = Verne(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels').cuda().eval()
    net.load_state_dict(torch.load(run / weights))
    col = rl_collect.Collector(task)
    ins = L.skill_words(R.TASKS[col.stem])[None].cuda()
    d = demo_data(col.stem)
    d.s_mean, d.s_std = st['s_mean'], st['s_std']  # the run's own normalisation, not this subset's
    demo_rows = np.flatnonzero(~d.val)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
    (out / 'meta.json').write_text(json.dumps({
        'from': str(run / weights), 'task': col.stem, 'starts': STARTS, 'group': GROUP, 'sigma': SIGMA,
        'epochs': EPOCHS, 'B': B, 'lr': LR, 'clip': CLIP_EPS, 'bc': BC, 'bc_B': BC_B, 'seed': SEED, 'pg': PG,
        'gpu': torch.cuda.get_device_name(), 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    log = []
    ev = evaluate(col, net, st, ins)
    log.append({'round': 0, 'eval': ev})
    print(f'round 0  eval {ev["success"]}/{ev["of"]} {ev["failures"]}', flush=True)
    for rnd in range(1, rounds + 1):
        t0 = time.time()
        pool = sorted(col.demo_start)
        pool = [s for s in pool if s >= rl_collect.FIRST_TRAIN]
        picks = rng.choice(pool, STARTS, replace=False)
        starts = [(f'demo{s}', col.demo_start[s]) for s in picks for _ in range(GROUP)]
        net.eval()
        res = col.collect(net, st, ins, starts, SIGMA, films=2 if rnd in (1, rounds) else 0,
                          film_prefix=out / 'films' / f'round{rnd}.mp4', quiet=True)
        r = res['reward'].view(STARTS, GROUP)
        adv_ep = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 0.1)).flatten()
        adv = adv_ep[res['ep']]
        use = torch.nonzero(adv != 0).flatten()
        frame, state, chain = res['frame'][use], res['state'][use], res['chain'][use]
        adv = adv[use].cuda()
        with torch.no_grad():  # old log-probs: the collecting weights
            lp_old = torch.cat([flow_rl.log_prob(net, frame[i:i + 64].cuda().float() / 127.5 - 1,
                                                 state[i:i + 64].cuda(), ins.expand(len(frame[i:i + 64]), -1),
                                                 chain[i:i + 64].cuda(), SIGMA) for i in range(0, len(use), 64)])
        kls, clips, pgs, bcs = [], [], [], []
        for _ in range(EPOCHS):
            for idx in torch.randperm(len(use)).split(B):
                lp = flow_rl.log_prob(net, frame[idx].cuda().float() / 127.5 - 1, state[idx].cuda(),
                                      ins.expand(len(idx), -1), chain[idx].cuda(), SIGMA)
                ratio = torch.exp(lp - lp_old[idx])
                a = adv[idx]
                pg = -torch.min(ratio * a, ratio.clamp(1 - CLIP_EPS, 1 + CLIP_EPS) * a).mean()
                fr, s, i_, acts = L.demo_batch(d, torch.tensor(rng.choice(demo_rows, BC_B), device='cuda'),
                                               st['a_mean'], st['a_std'])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    bc = action_loss(net, fr, s, i_, acts)
                opt.zero_grad()
                (PG * pg + BC * bc).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                kls.append((lp_old[idx] - lp).mean().item())
                clips.append(((ratio - 1).abs() > CLIP_EPS).float().mean().item())
                pgs.append(pg.item())
                bcs.append(bc.item())
        groups = int(((r.sum(1) > 0) & (r.sum(1) < GROUP)).sum())
        all_win, all_fail = int((r.sum(1) == GROUP).sum()), int((r.sum(1) == 0).sum())
        row = {'round': rnd, 'collect': float(r.mean()), 'groups_used': groups, 'all_win': all_win, 'all_fail': all_fail,
               'per_start': dict(zip(map(int, picks), r.sum(1).int().tolist())), 'decisions': len(use),
               'kl': float(np.mean(kls)) if kls else 0.0, 'clip_frac': float(np.mean(clips)) if clips else 0.0,
               'pg': float(np.mean(pgs)) if pgs else 0.0, 'bc': float(np.mean(bcs)) if bcs else 0.0,
               'seconds': round(time.time() - t0)}
        msg = (f'round {rnd}  collect {r.sum():.0f}/{r.numel()}  groups used {groups}/{STARTS} (all-win {all_win}, all-fail {all_fail})  kl {row["kl"]:.4f}  '
               f'clip {row["clip_frac"]:.2f}  bc {row["bc"]:.3f}  {row["seconds"]} s')
        if rnd % EVAL_EVERY == 0 or rnd == rounds:
            ev = evaluate(col, net, st, ins)
            row['eval'] = ev
            msg += f'  | eval {ev["success"]}/{ev["of"]} {ev["failures"]}'
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / f'weights_round{rnd}.pt')
        log.append(row)
        (out / 'log.json').write_text(json.dumps(log, indent=1))
        print(msg, flush=True)
    col.close()
    print('done:', out, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), a[1], a[2], Path(a[3]), *[int(x) for x in a[4:]])
