# Outlines for stage 1 (outline variant, 2026-11-30): replay every demo of a to_npz file's dataset, same rows in the same
# order, and per row, per object, per camera store which parts of the 128 px image show that object.
#
#   masks [N, 3 objects, 3 cams, 32, 32] uint8   how many of the 4x4 pixels in each cell are the object (0-16);
#                                                visible surface only (segmentation render: the arm or a door hides)
#   objects: obj (the one to pick), distr_counter, distr_cab   cams: left, right, wrist   episode [N]
#
#   MUJOCO_GL=egl envs/robocasa/.venv/bin/python experiments/robocasa/scripts/masks_npz.py LEROBOT_DIR SRC.npz OUT.npz [n_demos]
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_check as RC  # noqa: E402
import to_npz as TN  # noqa: E402

OBJECTS = ('obj', 'distr_counter', 'distr_cab')
S, CELL = TN.SIZE, 4


def masks(env, bodies: dict) -> np.ndarray:
    out = np.zeros((len(OBJECTS), len(TN.CAMS), S // CELL, S // CELL), np.uint8)
    for c, cam in enumerate(TN.CAMS):
        seg = env.sim.render(width=S, height=S, camera_name=cam, segmentation=True)[::-1]
        geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
        body = np.where(geom, env.sim.model.geom_bodyid[np.clip(seg[..., 1], 0, None)], -1)
        for j, n in enumerate(OBJECTS):
            if n in bodies:
                m = np.isin(body, bodies[n])
                out[j, c] = m.reshape(S // CELL, CELL, S // CELL, CELL).sum((1, 3))
    return out


def main(ds: Path, src: Path, dst: Path, n: int | None = None):
    z = np.load(src, mmap_mode='r')
    eps, ep_rows = [int(e) for e in z['episodes']][:n], z['episode']
    env = RC.make_env(ds)
    parts = []
    for k, i in enumerate(eps):
        states, xml, meta, _, _ = RC.episode(ds, i)
        RC.reset_to(env, xml, meta, states[0])
        bodies = TN.item_bodies(env)
        part = []
        for s in states:
            env.sim.set_state_from_flattened(s)
            env.sim.forward()
            part.append(masks(env, bodies))
        part = np.stack(part)
        assert len(part) == (ep_rows == i).sum(), (i, len(part))
        parts.append(part)
        area = (part > 0).sum((3, 4)).mean(0)  # [objects, cams] cells per row
        print(f'{k + 1}/{len(eps)} ep {i} {len(part)} rows  {meta.get("lang", "")}  mean cells L/R/W: obj '
              f'{np.round(area[0], 1).tolist()}  distr_counter {np.round(area[1], 1).tolist()}  distr_cab '
              f'{np.round(area[2], 1).tolist()}', flush=True)
    env.close()
    allm = np.concatenate(parts)
    np.savez(dst, masks=allm, episode=np.concatenate([np.full(len(p), e) for p, e in zip(parts, eps)]),
             objects=np.array(OBJECTS), cams=np.array(TN.CAMS))
    print(f'{len(allm)} rows -> {dst}\n------ FINISHED ------', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), Path(a[1]), Path(a[2]), int(a[3]) if len(a) > 3 else None)
