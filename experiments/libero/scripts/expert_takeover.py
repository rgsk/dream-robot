# Can the state-only expert (expert.StatelessExpert) finish from states VERNE drives into? (2026-11-21, the check
# before expert-DAgger.) Verne drives from a training-demo start state (seeded, noise-free) for K steps, then the
# expert drives to the end of the 220-step budget. Films: top | wrist, caption who drives + the expert's phase.
#   VERNE_LIBERO_SUITE=libero_spatial MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/expert_takeover.py \
#       RUN_DIR WEIGHTS n_starts K[,K...] films task_substring ...
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402
import to_npz  # noqa: E402
from expert import StatelessExpert, gap_of  # noqa: E402


def frame(obs, text):
    import cv2

    f = np.concatenate([obs['agentview_image'][::-1], obs['robot0_eye_in_hand_image'][::-1]], 1)
    f = np.ascontiguousarray(np.kron(f, np.ones((3, 3, 1), np.uint8)))
    cv2.putText(f, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return f


def main(run: Path, weights: str, n: int, ks: str, films: int, *tasks: str):
    import imageio.v3 as iio

    from dream_robot.policies.verne import flow_rl
    from dream_robot.policies.verne import hand as hand_mod
    from dream_robot.policies.verne import libero as L
    from dream_robot.policies.verne.model import ACTION, CHUNK, Verne

    st = {k: v.cuda() for k, v in torch.load(run / 'stats.pt').items()}
    net = Verne(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels').cuda().eval()
    net.load_state_dict(torch.load(run / weights))
    out = R.REPO / 'scratch_nov/libero/expert_takeover'
    out.mkdir(parents=True, exist_ok=True)
    for stem in [s for s in R.TASKS if any(t in s for t in tasks)]:
        ins = L.skill_words(R.TASKS[stem])[None].cuda()
        with h5py.File(R.REPO / f'data/libero/libero_spatial/{stem}_demo.hdf5') as f:
            env = to_npz.make_env(f, stem)
            ex = StatelessExpert(stem)
            for K in map(int, ks.split(',')):
                res, filmed = [], 0
                for d in range(5, 5 + n):
                    env.reset()
                    obs = env.set_init_state(f['data'][f'demo_{d}']['states'][0])
                    for _ in range(10):
                        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
                    ex.reset(env)
                    canvas, state = R.observe(obs)
                    prev, plan = state, []
                    pt = L.point_input(torch.tensor([R.sim_point(env)], dtype=torch.float32).cuda() / 16)
                    gen = torch.Generator(device='cuda').manual_seed(1000 + d)
                    film = [] if filmed < films else None
                    ok, verne_ok = False, False
                    for t in range(R.MAX_STEPS):
                        p_now, r_now = R.hand(env)
                        if t < K:  # Verne drives
                            if not plan:
                                with torch.no_grad():
                                    fr = torch.from_numpy(canvas)[None].cuda().float() / 127.5 - 1
                                    s = L.join(torch.from_numpy(prev)[None].cuda(), torch.from_numpy(state)[None].cuda(),
                                               st['s_mean'], st['s_std'], pt)
                                    x0 = torch.randn(1, CHUNK, ACTION, device='cuda', generator=gen)
                                    x, _ = flow_rl.sample_noisy(net, fr, s, ins, 0.0, x0=x0)
                                raw = (x * st['a_std'] + st['a_mean'])[0].cpu().numpy()
                                pos, rot = hand_mod.absolute(p_now[None], r_now[None], raw[:, :9])
                                plan = [(pos[j], rot[j], raw[j, 9]) for j in range(R.N_EXEC)]
                            p, r, g = plan.pop(0)
                            who = f'Verne (expert from step {K})'
                        else:  # the expert drives
                            p, r, g = ex.act(env, gap_of(obs))
                            who = f'expert: {ex.phase}'
                        obs, _, _, _ = env.step(R.command(p_now, r_now, p, r, g))
                        prev, (canvas, state) = state, R.observe(obs)
                        if film is not None:
                            film.append(frame(obs, who))
                        if env.check_success():
                            ok, verne_ok = True, t < K
                            break
                    res.append((ok, verne_ok))
                    if film is not None:
                        iio.imwrite(out / f'{stem[23:60]}_K{K}_demo{d}_{"success" if ok else "fail"}.mp4', np.stack(film),
                                    fps=20, macro_block_size=1)
                        filmed += 1
                done = sum(o for o, _ in res)
                print(f'{stem[23:]} K={K}: {done}/{n} succeeded ({sum(v for _, v in res)} by Verne before the '
                      f'takeover)', flush=True)
            env.close()


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), a[1], int(a[2]), a[3], int(a[4]), *a[5:])
