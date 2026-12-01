# Expert demos for the narrowed RoboCasa scene (2026-12-02): expert.py's episodes (one kitchen, one object category,
# one cabinet, bare), each success saved as training rows in to_npz.py's format, so kitchen.load reads it as is.
#
# Per success: the episode's logged sim states are replayed (as to_npz: set state, render the 3 cameras at 128 px,
# joints, hand, labels); goal_pos / goal_rot = what the expert's driver AIMED at that step (option B labels, as the
# noisy replays); action = its 12 commands (gripper at 6). 'place' = where the object came to rest (last state).
# Failures are dropped. Episode ids 10000 + 1000 * shard + k (k-th kept). Each shard its own env seed (SEED0 + shard;
# the 10-episode checks and expert.py use seed 0, so these scenes differ from them).
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/expert_demos.py OUT.npz N [shard shards]
#   ... merge OUT.npz shards
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expert as X  # noqa: E402
import noisy_replays as NR  # noqa: E402
import replay_check as RC  # noqa: E402
import scene_check as SC  # noqa: E402
import to_npz as T  # noqa: E402

SEED0 = 1
OBJ, LAYOUT, STYLE, CAB = 'apple', 1, 1, 'cab_3_main_group'


def rows_of(env, log):
    # the logged states -> to_npz rows (+ goal_pos / goal_rot / action from the log)
    states = [s for s, *_ in log]
    bodies = T.item_bodies(env)
    env.sim.set_state_from_flattened(states[-1])
    env.sim.forward()
    place = env.sim.data.body_xpos[env.sim.model.body_name2id(env.objects['obj'].root_body)].copy()
    rows = {k: [] for k in ('left', 'right', 'wrist', 'joints', 'gripper', 'hand_pos', 'hand_rot', 'pix', 'seen', 'vis')}
    for s in states:
        env.sim.set_state_from_flattened(s)
        env.sim.forward()
        for k, c in zip(('left', 'right', 'wrist'), T.CAMS):
            rows[k].append(env.sim.render(width=T.SIZE, height=T.SIZE, camera_name=c)[::-1])
        j, g = T.joints(env)
        rows['joints'].append(j)
        rows['gripper'].append(g)
        p, r = RC.hand(env)
        rows['hand_pos'].append(p)
        rows['hand_rot'].append(r)
        for k, v in zip(('pix', 'seen', 'vis'), NR.label_row(env, place, bodies)):
            rows[k].append(v)
    out = {k: np.array(v) for k, v in rows.items()}
    out['goal_pos'] = np.array([a for _, a, _, _ in log])
    out['goal_rot'] = np.array([r for _, _, r, _ in log])
    out['action'] = np.array([c for *_, c in log])
    return out


def main(dst: Path, n: int, shard: int = 0, shards: int = 1):
    env = SC.make_env(OBJ, LAYOUT, STYLE, seed=SEED0 + shard, cab=CAB)
    parts, tries = [], 0
    while len(parts) < n:
        log = []
        ok, steps, *_ = X.episode(env, None, log)
        tries += 1
        if ok:
            r = rows_of(env, log)
            r['episode'] = np.full(len(r['action']), 10000 + 1000 * shard + len(parts))
            parts.append(r)
        print(f'try {tries}: {"kept" if ok else "FAIL"} ({steps} steps)  {len(parts)}/{n}', flush=True)
    env.close()
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out = dst.with_suffix(f'.shard{shard}.npz') if shards > 1 else dst
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **cat, names=np.array(T.NAMES), cams=np.array(T.CAMS), episodes=np.unique(cat['episode']),
             task='PickPlaceCounterToCabinet')
    print(f'{len(parts)} demos kept of {tries} tries, {len(cat["action"])} rows -> {out}\n------ FINISHED ------', flush=True)


def merge(dst: Path, shards: int):
    zs = [np.load(dst.with_suffix(f'.shard{i}.npz')) for i in range(shards)]
    rows = [k for k in zs[0].files if k not in ('names', 'cams', 'episodes', 'task')]
    out = {k: np.concatenate([z[k] for z in zs]) for k in rows}  # shard 0 first: its first demos are the held-out ones
    np.savez(dst, **out, names=zs[0]['names'], cams=zs[0]['cams'], episodes=np.concatenate([z['episodes'] for z in zs]),
             task=zs[0]['task'])
    for i in range(shards):
        dst.with_suffix(f'.shard{i}.npz').unlink()
    print(f'merged {shards} shards: {len(out["action"])} rows, {len(np.unique(out["episode"]))} demos -> {dst}', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'merge':
        merge(Path(a[1]), int(a[2]))
    else:
        main(Path(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 0, int(a[3]) if len(a) > 3 else 1)
