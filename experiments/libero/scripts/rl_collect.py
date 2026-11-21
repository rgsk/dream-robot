# RL step 2 (2026-11-21): the rollout collector. Verne with per-step noise (flow_rl.sample_noisy, sigma) drives
# episodes from given start states, N_ENVS sims in parallel (one process each, kept alive across rounds), all stepping
# in lockstep so every chunk decision is one batched GPU call. Everything step 3 needs to recompute the chunk's
# log-probability is kept per decision: the frame, the joined state input, the noise chain x0..x4; per episode: its
# start label, reward (1 = the task's check, else 0), failure mode (rollout.failure_mode) and steps.
# Start states: a task's training demos (5-49; the official init states stay the test) or the official init states
# (the noise-free eval in rl_train.py).
#
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/rl_collect.py \
#       RUN_DIR WEIGHTS TASK OUT.pt [n_starts] [group] [films]
# e.g. experiments/libero/runs/spatial_skills_noisy_local/seed0 weights.pt on_the_ramekin scratch_nov/libero/rl/r0.pt 4 8 4
# (2026-11-21 smoke test: 32 episodes in 36 s, 21/32, per start [5, 6, 4, 6] of 8)
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402

SIGMA = 0.2  # 2026-11-21 check: 0 / 0.05 / 0.1 / 0.2 -> 5 / 4 / 3 / 3 of 10 on ramekin
N_ENVS = int(os.environ.get('N_ENVS', 8))
FIRST_TRAIN = 5
DATA = Path(os.environ.get('LIBERO_DEMO_DIR', R.REPO / 'data/libero/libero_spatial'))  # Modal: the slim starts (slim_starts.py)


CAMS = ('agentview_image', 'robot0_eye_in_hand_image')


def worker(conn, hdf5: str, stem: str):
    # one sim: ('reset', flat sim state) / ('chunk', (plan, film)) / ('close', None). A chunk = the plan's N_EXEC
    # steps run here in one go, the cameras rendered only on its last step (every step when filming): one round trip
    # and one render per decision, not per step (2026-11-21: per-step lockstep left ~half the cores idle waiting on
    # the main process; rendering was ~25% of a step)
    import h5py

    import to_npz

    with h5py.File(hdf5) as f:
        env = to_npz.make_env(f, stem)
    bowls = ('akita_black_bowl_1_main', 'akita_black_bowl_2_main')
    z0 = zmax = None

    def view(obs):
        canvas, state = R.observe(obs)
        p, r = R.hand(env)
        return {'canvas': canvas, 'state': state, 'hand': (p, r)}

    def cameras(on: bool):
        for c in CAMS:
            env.env.modify_observable(c, 'enabled', on)

    while True:
        cmd, arg = conn.recv()
        if cmd == 'reset':
            cameras(True)
            env.reset()
            obs = env.set_init_state(arg)
            for _ in range(10):  # settle as the eval does
                obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            z0 = {b: R.body_pos(env, b)[2] for b in bowls}
            zmax = dict(z0)
            conn.send({**view(obs), 'point': R.sim_point(env)})
        elif cmd == 'chunk':
            plan, filming = arg
            frames, ok, prev_state = [], False, None
            cameras(filming)
            for n, (p, r, g) in enumerate(plan):
                last = n == len(plan) - 1
                p_now, r_now = R.hand(env)
                obs, _, _, _ = env.step(R.command(p_now, r_now, p, r, g))
                for b in bowls:
                    zmax[b] = max(zmax[b], R.body_pos(env, b)[2])
                ok = bool(env.check_success())
                if filming:
                    frames.append(R.observe(obs)[0])
                if ok or last:
                    break
                prev_state = np.concatenate([obs['robot0_joint_pos'], obs['robot0_gripper_qpos']]).astype(np.float32)
            if not filming:  # the chunk's end: cameras back on and a FORCED render (re-enabled observables otherwise
                # return their image from before they were switched off: the eval fell 24 -> 12/50, 2026-11-21)
                cameras(True)
                obs = env.env._get_observations(force_update=True)
            conn.send({**view(obs), 'success': ok, 'steps': n + 1, 'prev': prev_state, 'frames': frames,
                       'mode': 'none' if ok else R.failure_mode(env, z0, zmax)})
        else:
            env.close()
            conn.close()
            return


class Collector:
    def __init__(self, task: str, n_envs: int = N_ENVS):
        import h5py

        self.stem = next(t for t in R.TASKS if task in t)
        hdf5 = str(DATA / f'{self.stem}_demo.hdf5')
        with h5py.File(hdf5) as f:  # training demos' start states, by demo index
            self.demo_start = {int(k.split('_')[1]): f['data'][k]['states'][0] for k in f['data']}
        from libero.libero import get_libero_path

        self.official = torch.load(Path(get_libero_path('init_states')) / R.bench(self.stem) / f'{self.stem}.pruned_init',
                                   weights_only=False)
        ctx = mp.get_context('spawn')
        self.pipes = []
        for _ in range(n_envs):
            a, b = ctx.Pipe()
            ctx.Process(target=worker, args=(b, hdf5, self.stem), daemon=True).start()
            self.pipes.append(a)

    def close(self):
        for p in self.pipes:
            p.send(('close', None))

    @torch.no_grad()
    def collect(self, net, st, ins, starts: list, sigma: float, films: int = 0, film_prefix: Path | None = None,
                keep: bool = True, quiet: bool = False, seed: int | None = None) -> dict:
        # starts: [(label, flat sim state)] one episode each -> the decisions (if keep) and per-episode results.
        # seed: each episode's starting noises come from its own generator, seeded seed + its index in starts, so an
        # eval (sigma 0) is repeatable and the same across runs and batch sizes (2026-11-21: unseeded, the same
        # weights scored 3/8 and more on the same start states)
        from dream_robot.policies.verne.model import ACTION, CHUNK
        from dream_robot.policies.verne import flow_rl
        from dream_robot.policies.verne import hand as hand_mod
        from dream_robot.policies.verne import libero as L

        frames, states, chains, eps = [], [], [], []
        reward, label, mode, steps = [], [], [], []
        t0 = time.time()
        for b0 in range(0, len(starts), len(self.pipes)):
            batch = starts[b0:b0 + len(self.pipes)]
            ids = list(range(len(reward), len(reward) + len(batch)))
            for k, (_, s) in enumerate(batch):
                self.pipes[k].send(('reset', s))
            views = [self.pipes[k].recv() for k in range(len(batch))]
            points = [v['point'] for v in views]
            prev = [v['state'] for v in views]
            pt = L.point_input(torch.tensor(points, dtype=torch.float32).cuda() / 16)
            film = {k: [] for k in range(len(batch)) if ids[k] < films}
            gens = None if seed is None else {
                k: torch.Generator(device='cuda').manual_seed(seed + b0 + k) for k in range(len(batch))}
            live, plans, t_of = set(range(len(batch))), {}, {k: 0 for k in range(len(batch))}
            end = {k: (False, R.MAX_STEPS, 'fail') for k in range(len(batch))}
            while live:
                need = sorted(live)
                if need:  # one batched decision for every live sim
                    fr = torch.from_numpy(np.stack([views[k]['canvas'] for k in need])).cuda().float() / 127.5 - 1
                    s = L.join(torch.from_numpy(np.stack([prev[k] for k in need])).cuda(),
                               torch.from_numpy(np.stack([views[k]['state'] for k in need])).cuda(),
                               st['s_mean'], st['s_std'], pt[need])
                    x0 = None if gens is None else torch.stack(
                        [torch.randn(CHUNK, ACTION, device='cuda', generator=gens[k]) for k in need])
                    x, chain = flow_rl.sample_noisy(net, fr, s, ins.expand(len(need), -1), sigma, x0=x0)
                    raw = (x * st['a_std'] + st['a_mean']).cpu().numpy()
                    for n, k in enumerate(need):
                        if keep:
                            frames.append(views[k]['canvas'])
                            states.append(s[n].cpu())
                            chains.append(chain[n].cpu())
                            eps.append(ids[k])
                        p0, r0 = views[k]['hand']
                        pos, rot = hand_mod.absolute(p0[None], r0[None], raw[n, :, :9])
                        n_steps = min(R.N_EXEC, R.MAX_STEPS - t_of[k])
                        plans[k] = [(pos[j], rot[j], raw[n, j, 9]) for j in range(n_steps)]
                for k in live:
                    self.pipes[k].send(('chunk', (plans[k], k in film)))
                for k in sorted(live):
                    v = self.pipes[k].recv()
                    # the policy's previous state = one control step before this one (the chunk's second-last step)
                    prev[k], views[k] = (v['prev'] if v['prev'] is not None else views[k]['state']), v
                    for fr in v['frames']:
                        top = fr.transpose(1, 2, 0).copy()
                        r, c = int(round(points[k][0])), int(round(points[k][1]))
                        top[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2] = (255, 0, 0)
                        film[k].append(np.kron(top, np.ones((3, 3, 1), np.uint8)))
                    t_of[k] += v['steps']
                    end[k] = (v['success'], t_of[k], v['mode'])
                    if v['success'] or t_of[k] >= R.MAX_STEPS:
                        live.discard(k)
            for k, (lab, _) in enumerate(batch):
                ok, n, m = end[k]
                reward.append(float(ok))
                label.append(lab)
                mode.append(m)
                steps.append(n)
            for k, fl in film.items():
                import imageio.v3 as iio

                name = film_prefix.with_name(
                    f'{film_prefix.stem}_ep{ids[k]}_{batch[k][0]}_{"success" if end[k][0] else end[k][2]}.mp4')
                iio.imwrite(name, np.stack(fl), fps=20, macro_block_size=1)
                print('film', name, flush=True)
            if not quiet:
                print(f'  {len(reward)}/{len(starts)} episodes, {sum(reward):.0f} successes, {time.time() - t0:.0f} s',
                      flush=True)
        out = {'reward': torch.tensor(reward), 'label': label, 'mode': mode, 'steps': torch.tensor(steps),
               'sigma': sigma, 'task': self.stem}
        if keep:
            out.update(frame=torch.from_numpy(np.stack(frames)), state=torch.stack(states), chain=torch.stack(chains),
                       ep=torch.tensor(eps))
        return out


def main(run: Path, weights: str, task: str, out: Path, n_starts: int = 4, group: int = 8, films: int = 4):
    from dream_robot.policies.verne import libero as L
    from dream_robot.policies.verne.model import Verne

    st = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    net = Verne(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels').cuda().eval()
    net.load_state_dict(torch.load(run / weights))
    col = Collector(task)
    ins = L.skill_words(R.TASKS[col.stem])[None].cuda()
    out.parent.mkdir(parents=True, exist_ok=True)
    starts = [(f'demo{s}', col.demo_start[s]) for s in range(FIRST_TRAIN, FIRST_TRAIN + n_starts) for _ in range(group)]
    res = col.collect(net, st, ins, starts, SIGMA, films, out)
    col.close()
    torch.save(res, out)
    r = res['reward'].numpy().reshape(n_starts, group)
    print(f'{col.stem}: {r.sum():.0f}/{r.size} successes; per start state {r.sum(1).astype(int).tolist()} of {group}; '
          f'decisions {len(res["ep"])} -> {out}', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), a[1], a[2], Path(a[3]), *[int(x) for x in a[4:]])
