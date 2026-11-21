# Expert-only demos for LIBERO-Spatial (2026-11-21, "Arm B": train without human demos). Per task, from FRESH random
# scenes (env.reset() samples a new layout; numpy seeded per episode; the 50 official init states are not used), the
# state-only scripted expert (expert.StatelessExpert, 100/100 alone) drives:
#   clean: as is                                         -> episodes 6000 + i
#   noisy: DART, N(0, SIGMA) on every executed aim; the label is still the expert's clean aim -> episodes 7000 + i
# Only successful episodes are kept. -> data/libero/npz/libero_spatial_expert_demos/<task>.npz (to_npz.py's keys),
# OUT_DIR/films/ (the first FILM of each kind per task).
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/expert_demos.py \
#       OUT_DIR n_clean n_noisy [task substrings ...]
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402

N_ENVS = int(os.environ.get('N_ENVS', 6))
SIGMA = float(os.environ.get('EXPERT_SIGMA', 0.015))  # m, on each executed aim (DART)
FILM = int(os.environ.get('FILM', 2))
OUT_NPZ = R.REPO / 'data/libero/npz/libero_spatial_expert_demos'
KEYS = ('top', 'wrist', 'joints', 'gripper', 'hand_pos', 'hand_rot', 'goal_pos', 'goal_rot', 'grip', 'pix', 'seen')
_env = _stem = None


def init(stem):
    global _env, _stem
    import h5py

    import to_npz

    with h5py.File(R.REPO / f'data/libero/libero_spatial/{stem}_demo.hdf5') as f:
        _env = to_npz.make_env(f, stem)
    _stem = stem


def episode(job):
    import to_npz
    from expert import StatelessExpert, gap_of

    i, noisy = job
    env, stem = _env, _stem
    where = to_npz.WHERE[stem]
    rng = np.random.default_rng(10_000 * noisy + i)
    np.random.seed(10_000 * noisy + i)  # LIBERO's placement samplers draw from numpy's global RNG
    obs = env.reset()
    for _ in range(10):  # settle as the eval does
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    ex = StatelessExpert(stem)
    ex.reset(env)
    rows = {k: [] for k in KEYS}
    ok = False
    sim = env.env.sim
    for t in range(R.MAX_STEPS):
        p_now, r_now = R.hand(env)
        gp, gr, g = ex.act(env, gap_of(obs))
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
                pix[k], seen[k] = to_npz.pixels(sim, to_npz.world_point(sim, where[n]))
        rows['pix'].append(pix)
        rows['seen'].append(seen)
        aim = gp + (rng.normal(0, SIGMA, 3) if noisy else 0)
        obs, _, _, _ = env.step(R.command(p_now, r_now, aim, gr, g))
        if env.check_success():
            ok = True
            break
    out = {k: np.stack(v) for k, v in rows.items()} if ok else None
    return i, noisy, ok, out


def main(out_dir: Path, n_clean: int, n_noisy: int, *tasks: str):
    import imageio.v3 as iio

    import to_npz

    (out_dir / 'films').mkdir(parents=True, exist_ok=True)
    OUT_NPZ.mkdir(parents=True, exist_ok=True)
    summary = {}
    for stem in [s for s in R.TASKS if not tasks or any(t in s for t in tasks)]:
        t0 = time.time()
        jobs = [(i, 0) for i in range(n_clean)] + [(i, 1) for i in range(n_noisy)]
        with mp.get_context('spawn').Pool(N_ENVS, initializer=init, initargs=(stem,)) as pool:
            res = pool.map(episode, jobs, chunksize=1)
        kept = [r for r in res if r[2]]
        filmed = {0: 0, 1: 0}
        for i, noisy, ok, z in kept:
            if filmed[noisy] < FILM:
                frames = np.kron(np.concatenate([z['top'], z['wrist']], 2), np.ones((1, 3, 3, 1), np.uint8))
                iio.imwrite(out_dir / 'films' / f'{stem[23:60]}_{"noisy" if noisy else "clean"}{i}.mp4', frames, fps=20,
                            macro_block_size=1)
                filmed[noisy] += 1
        cat = {k: np.concatenate([z[k] for *_, z in kept]) for k in KEYS}
        episode_ids = np.concatenate([np.full(len(z['top']), (7000 if noisy else 6000) + i, np.int32)
                                      for i, noisy, _, z in kept])
        N = len(cat['top'])
        action = np.zeros((N, 7), np.float32)
        action[:, 6] = cat.pop('grip')
        verb, obj, target = to_npz.SKILLS[stem]
        tokens = np.array([to_npz.VERBS.index(verb), to_npz.NAMES.index(obj), to_npz.NAMES.index(target)], np.int64)
        np.savez(OUT_NPZ / f'{stem}.npz', top=cat['top'], wrist=cat['wrist'], joints=cat['joints'],
                 gripper=cat['gripper'], ee_pos=np.zeros((N, 3), np.float32), ee_ori=np.zeros((N, 3), np.float32),
                 action=action, episode=episode_ids, pix=cat['pix'], seen=cat['seen'],
                 hand_pos=cat['hand_pos'].astype(np.float32), hand_rot=cat['hand_rot'].astype(np.float32),
                 goal_pos=cat['goal_pos'].astype(np.float32), goal_rot=cat['goal_rot'].astype(np.float32),
                 tokens=tokens, verbs=to_npz.VERBS, names=to_npz.NAMES,
                 skill=f'{verb}({obj}{", " + target if target != "none" else ""})')
        c = sum(1 for r in res if r[2] and not r[1])
        n = sum(1 for r in res if r[2] and r[1])
        summary[stem] = {'clean': [c, n_clean], 'noisy': [n, n_noisy], 'rows': N}
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1))
        print(f'{stem[23:]}: clean {c}/{n_clean}, noisy {n}/{n_noisy} kept; {N} rows; {time.time() - t0:.0f} s', flush=True)
    print('done:', out_dir, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), int(a[1]), int(a[2]), *a[3:])
