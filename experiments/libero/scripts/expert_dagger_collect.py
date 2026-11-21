# Expert-DAgger round (2026-11-21): per LIBERO-Spatial task, from each training demo's start state (demos 5-49; the
# official init states stay the test) the POLICY drives (seeded, noise-free sampler, N_ENVS sims in lockstep) and every
# step is labelled by the state-only scripted expert (expert.StatelessExpert: 100/100 alone, finishes 113/120 from
# Verne's own states at steps 30/60/90). All rows kept (no proof runs: the teacher is verified).
# -> data/libero/npz/libero_spatial_expert/<task>.npz (to_npz.py's keys; episodes 5000 + demo), OUT_DIR/summary.json,
#    OUT_DIR/films/ (the first FILM episodes per task, caption = the expert's label).
#
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/expert_dagger_collect.py \
#       RUN_DIR WEIGHTS OUT_DIR [task substrings ...]
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402

N_ENVS = int(os.environ.get('N_ENVS', 6))  # 6: the 4060's 8 GB (8 sims + training OOM'd, 2026-11-21)
FILM = int(os.environ.get('FILM', 2))
LIMIT = int(os.environ.get('LIMIT', 10**6))  # training demos per task (a quick test)
FIRST_TRAIN = 5
TAKE_AFTER = 5  # off-path steps in a row -> the snapshot
DATA = R.REPO / 'data/libero/libero_spatial'
OUT_NPZ = R.REPO / 'data/libero/npz/libero_spatial_expert'
KEYS = ('top', 'wrist', 'joints', 'gripper', 'hand_pos', 'hand_rot', 'goal_pos', 'goal_rot', 'grip', 'pix', 'seen')


def worker(conn, hdf5: str, stem: str, parts: str):
    import h5py

    import to_npz
    from expert import StatelessExpert, gap_of

    f = h5py.File(hdf5)
    env = to_npz.make_env(f, stem)
    sim = lambda: env.env.sim  # noqa: E731  (reset rebuilds it)
    where = to_npz.WHERE[stem]
    bowls = ('akita_black_bowl_1_main', 'akita_black_bowl_2_main')

    def view(obs):
        canvas, state = R.observe(obs)
        return {'canvas': canvas, 'state': state, 'hand': R.hand(env)}

    def record(rows, obs, gp, gr, g):
        p_now, r_now = R.hand(env)
        rows['top'].append(obs['agentview_image'][::-1])
        rows['wrist'].append(obs['robot0_eye_in_hand_image'][::-1])
        rows['joints'].append(obs['robot0_joint_pos'].astype(np.float32))
        rows['gripper'].append(obs['robot0_gripper_qpos'].astype(np.float32))
        rows['hand_pos'].append(p_now)
        rows['hand_rot'].append(r_now)
        rows['goal_pos'].append(gp)
        rows['goal_rot'].append(gr)
        rows['grip'].append(g)
        pix = np.full((len(to_npz.NAMES), 2, 2), np.nan, np.float32)
        seen = np.zeros((len(to_npz.NAMES), 2), bool)
        for k, n in enumerate(to_npz.NAMES):
            if n in where:
                pix[k], seen[k] = to_npz.pixels(sim(), to_npz.world_point(sim(), where[n]))
        rows['pix'].append(pix)
        rows['seen'].append(seen)

    ex = StatelessExpert(stem)
    rows = obs = None
    labels = []
    k = t = 0
    z0 = zmax = None
    while True:
        cmd, arg = conn.recv()
        if cmd == 'reset':
            k, t = arg, 0
            env.reset()
            obs = env.set_init_state(f['data'][f'demo_{k}']['states'][0])
            for _ in range(10):  # settle as the eval does
                obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            ex.reset(env)
            rows, labels = {key: [] for key in KEYS}, []
            z0 = {b: R.body_pos(env, b)[2] for b in bowls}
            zmax = dict(z0)
            conn.send({**view(obs), 'point': R.sim_point(env)})
        elif cmd == 'step':  # label the current state, then execute the POLICY's command
            gp, gr, g = ex.act(env, gap_of(obs))
            record(rows, obs, gp, gr, g)
            labels.append(ex.phase)
            p, r, gc = arg
            p_now, r_now = R.hand(env)
            obs, _, _, _ = env.step(R.command(p_now, r_now, p, r, gc))
            t += 1
            for b in bowls:
                zmax[b] = max(zmax[b], R.body_pos(env, b)[2])
            ok = bool(env.check_success())
            conn.send({**view(obs), 'success': ok, 'mode': 'none' if ok else R.failure_mode(env, z0, zmax)})
        elif cmd == 'finish':  # write this episode's rows
            success, mode = arg
            out = {key: np.stack(rows[key]) for key in KEYS}
            out['episode'] = np.full(len(rows['top']), 5000 + k, np.int32)
            out['phase'] = np.array(labels)
            np.savez(Path(parts) / f'{k}.npz', **out)
            counts = {p_: labels.count(p_) for p_ in sorted(set(labels))}
            conn.send({'demo': k, 'success': success, 'mode': mode, 'steps': t, 'labels': counts})
        else:
            env.close()
            conn.close()
            return


def run_task(net, st, stem: str, out_dir: Path) -> list[dict]:
    import h5py

    from dream_robot.policies.verne import flow_rl
    from dream_robot.policies.verne import hand as hand_mod
    from dream_robot.policies.verne import libero as L
    from dream_robot.policies.verne.model import ACTION, CHUNK

    import to_npz

    hdf5 = str(DATA / f'{stem}_demo.hdf5')
    with h5py.File(hdf5) as f:
        demos = sorted(int(k.split('_')[1]) for k in f['data'])
    demos = [d for d in demos if d >= FIRST_TRAIN][:LIMIT]
    parts = tempfile.mkdtemp()
    ctx = mp.get_context('spawn')
    pipes = []
    for _ in range(min(N_ENVS, len(demos))):
        a, b = ctx.Pipe()
        ctx.Process(target=worker, args=(b, hdf5, stem, parts), daemon=True).start()
        pipes.append(a)
    ins = L.skill_words(R.TASKS[stem])[None].cuda()
    log = []
    for b0 in range(0, len(demos), len(pipes)):
        batch = demos[b0:b0 + len(pipes)]
        for n, d in enumerate(batch):
            pipes[n].send(('reset', d))
        views = [pipes[n].recv() for n in range(len(batch))]
        pt = L.point_input(torch.tensor([v['point'] for v in views], dtype=torch.float32).cuda() / 16)
        prev = [v['state'] for v in views]
        gens = {n: torch.Generator(device='cuda').manual_seed(1000 + d) for n, d in enumerate(batch)}
        live, plans = set(range(len(batch))), {}
        end = {n: (False, 'fail') for n in range(len(batch))}
        for t in range(R.MAX_STEPS):
            if not live:
                break
            need = sorted(n for n in live if not plans.get(n))
            if need:
                with torch.no_grad():
                    fr = torch.from_numpy(np.stack([views[n]['canvas'] for n in need])).cuda().float() / 127.5 - 1
                    s = L.join(torch.from_numpy(np.stack([prev[n] for n in need])).cuda(),
                               torch.from_numpy(np.stack([views[n]['state'] for n in need])).cuda(),
                               st['s_mean'], st['s_std'], pt[need])
                    x0 = torch.stack([torch.randn(CHUNK, ACTION, device='cuda', generator=gens[n]) for n in need])
                    x, _ = flow_rl.sample_noisy(net, fr, s, ins.expand(len(need), -1), 0.0, x0=x0)
                raw = (x * st['a_std'] + st['a_mean']).cpu().numpy()
                for m, n in enumerate(need):
                    p0, r0 = views[n]['hand']
                    pos, rot = hand_mod.absolute(p0[None], r0[None], raw[m, :, :9])
                    plans[n] = [(pos[j], rot[j], raw[m, j, 9]) for j in range(R.N_EXEC)]
            for n in live:
                pipes[n].send(('step', plans[n].pop(0)))
            for n in sorted(live):
                v = pipes[n].recv()
                prev[n], views[n] = views[n]['state'], v
                end[n] = (v['success'], v['mode'])
                if v['success']:
                    live.discard(n)
        for n in range(len(batch)):
            pipes[n].send(('finish', end[n]))
        for n in range(len(batch)):
            log.append(pipes[n].recv())
    for p in pipes:
        p.send(('close', None))

    # this task's npz (to_npz's keys) + films of the first FILM proof runs
    files = [Path(parts) / f'{i["demo"]}.npz' for i in log]
    zs = [dict(np.load(p)) for p in files]
    cat = {key: np.concatenate([z[key] for z in zs]) for key in zs[0] if key != 'phase'}
    N = len(cat['top'])
    action = np.zeros((N, 7), np.float32)
    action[:, 6] = cat.pop('grip')
    verb, obj, target = to_npz.SKILLS[stem]
    tokens = np.array([to_npz.VERBS.index(verb), to_npz.NAMES.index(obj), to_npz.NAMES.index(target)], np.int64)
    OUT_NPZ.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_NPZ / f'{stem}.npz', top=cat['top'], wrist=cat['wrist'], joints=cat['joints'],
             gripper=cat['gripper'], ee_pos=np.zeros((N, 3), np.float32), ee_ori=np.zeros((N, 3), np.float32),
             action=action, episode=cat['episode'], pix=cat['pix'], seen=cat['seen'],
             hand_pos=cat['hand_pos'].astype(np.float32), hand_rot=cat['hand_rot'].astype(np.float32),
             goal_pos=cat['goal_pos'].astype(np.float32), goal_rot=cat['goal_rot'].astype(np.float32),
             tokens=tokens, verbs=to_npz.VERBS, names=to_npz.NAMES,
             skill=f'{verb}({obj}{", " + target if target != "none" else ""})')
    import imageio.v3 as iio

    (out_dir / 'films').mkdir(parents=True, exist_ok=True)
    import cv2

    for i, z in list(zip(log, zs))[:FILM]:
        fr = []
        for top, wr, ph, gg in zip(z['top'], z['wrist'], z['phase'], z['action'][:, 6] if 'action' in z else z['grip']):
            f_ = np.ascontiguousarray(np.kron(np.concatenate([top, wr], 1), np.ones((3, 3, 1), np.uint8)))
            cv2.putText(f_, f'Verne drives | expert says: {ph} ({"close" if gg > 0 else "open"})', (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            fr.append(f_)
        iio.imwrite(out_dir / 'films' / f'{stem[23:60]}_demo{i["demo"]}_{"success" if i["success"] else i["mode"]}.mp4',
                    np.stack(fr), fps=20, macro_block_size=1)
    return log, N


def main(run: Path, weights: str, out_dir: Path, *tasks: str):
    from dream_robot.policies.verne import libero as L
    from dream_robot.policies.verne.model import Verne

    out_dir.mkdir(parents=True, exist_ok=True)
    st = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    net = Verne(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels').cuda().eval()
    net.load_state_dict(torch.load(run / weights))
    stems = [s for s in R.TASKS if not tasks or any(t in s for t in tasks)]
    summary = {}
    for stem in stems:
        t0 = time.time()
        log, N = run_task(net, st, stem, out_dir)
        summary[stem] = log
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
        lab = {}
        for i in log:
            for p_, c in i['labels'].items():
                lab[p_] = lab.get(p_, 0) + c
        print(f'{stem[23:]}: {len(log)} episodes, policy {sum(i["success"] for i in log)} ok; rows {N}; expert labels '
              f'{lab}; {time.time() - t0:.0f} s', flush=True)
    print('done:', out_dir, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), a[1], Path(a[2]), *a[3:])
