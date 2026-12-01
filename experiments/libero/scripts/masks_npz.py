# Outlines for LIBERO stage 1, outline variant (2026-11-30): replay each task's demos (same demos, same rows, same order
# as to_npz.py) and per row, per name, per camera store which parts of the 128 px image show that name.
#
#   masks [N, len(NAMES), 2 cams, 32, 32] uint8   how many of the 4 x 4 pixels in each cell are the name (0-16);
#                                                visible surface only (segmentation render: the arm hides)
#   names: to_npz.NAMES (all-zero where the scene lacks the name)   cams: top, wrist   episode [N]
# What a name covers (PARTS): an object = its whole body tree; stove_knob = the stove's button; stove (a put target,
# to_npz's cook-region site) = the burner and its plate.
# -> data/libero/masks/<stem>.npz (its own folder: libero.load globs data/libero/npz/*.npz as tasks)
#
#   MUJOCO_GL=egl envs/libero/.venv/bin/python experiments/libero/scripts/masks_npz.py data/libero/libero_90/X_demo.hdf5 ...
#       [--demos N]
import sys
from pathlib import Path

import h5py
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import to_npz as TN  # noqa: E402

OUT = TN.REPO / 'data/libero/masks'
S, CELL = TN.HW, 4
PARTS = {
    'KITCHEN_SCENE3': {'stove_knob': ['flat_stove_1_button'], 'stove': ['flat_stove_1_burner'],
                       'moka_pot': ['moka_pot_1_main'], 'frying_pan': ['chefmate_8_frypan_1_main']},
    'KITCHEN_SCENE8': {'stove_knob': ['flat_stove_1_button'], 'stove': ['flat_stove_1_burner']},
}
# LIBERO-Spatial (2026-12-01, components-as-inputs outline variant): every task's scene has the two bowls and the plate;
# bowl = bowl_1 (the task's, as to_npz's 'bowl'), other_bowl = bowl_2
SPATIAL = {'bowl': ['akita_black_bowl_1_main'], 'other_bowl': ['akita_black_bowl_2_main'], 'plate': ['plate_1_main']}


def subtree(m, roots: list[str]) -> np.ndarray:
    # the named bodies and every body below them
    ids = {m.body_name2id(n) for n in roots}
    grew = True
    while grew:
        more = {b for b in range(m.nbody) if m.body_parentid[b] in ids} - ids
        ids |= more
        grew = bool(more)
    return np.array(sorted(ids))


def segment(sim, cam: str) -> np.ndarray:
    # robosuite's sim.render(segmentation=True), decoded in int32: the LIBERO venv's robosuite adds its uint8 colour
    # channels in uint8 and overflows under numpy 2. -> [S, S, 2] (object type, id) per pixel, as robosuite's
    if sim._render_context_offscreen is None:
        sim.render(width=S, height=S, camera_name=cam)  # makes the offscreen context
    ctx = sim._render_context_offscreen
    ctx.render(width=S, height=S, camera_id=sim.model.camera_name2id(cam), segmentation=True)
    rgb = np.empty((S, S, 3), np.uint8)
    mujoco.mjr_readPixels(rgb=rgb, depth=None, viewport=mujoco.MjrRect(0, 0, S, S), con=ctx.con)
    seg = rgb[..., 0].astype(np.int32) + rgb[..., 1].astype(np.int32) * 256 + rgb[..., 2].astype(np.int32) * 65536
    seg[seg >= ctx.scn.ngeom + 1] = 0
    ids = np.full((ctx.scn.ngeom + 1, 2), -1, np.int32)
    for i in range(ctx.scn.ngeom):
        g = ctx.scn.geoms[i]
        if g.segid != -1:
            ids[g.segid + 1] = g.objtype, g.objid
    return ids[seg]


def masks(sim, bodies: dict) -> np.ndarray:
    out = np.zeros((len(TN.NAMES), len(TN.CAMERAS), S // CELL, S // CELL), np.uint8)
    for c, cam in enumerate(TN.CAMERAS):
        seg = segment(sim, cam)[::-1]
        geom = seg[..., 0] == int(mujoco.mjtObj.mjOBJ_GEOM)
        body = np.where(geom, sim.model.geom_bodyid[np.clip(seg[..., 1], 0, None)], -1)
        for name, ids in bodies.items():
            out[TN.NAMES.index(name), c] = np.isin(body, ids).reshape(S // CELL, CELL, S // CELL, CELL).sum((1, 3))
    return out


def convert(path: Path, n_demos: int | None = None) -> None:
    stem = path.name.removesuffix('_demo.hdf5')
    parts = SPATIAL if stem.startswith('pick_up_the_black_bowl') else \
        PARTS.get(stem) or PARTS[stem[:stem.index('_', len('KITCHEN_SCENE'))]]
    with h5py.File(path) as f:
        env = TN.make_env(f, stem)
        sim = env.env.sim
        bodies = {n: subtree(sim.model, b) for n, b in parts.items()}
        d = f['data']
        demos = sorted(d, key=lambda s: int(s.split('_')[1]))[:n_demos]
        allm, eps = [], []
        for i, k in enumerate(demos):
            for s in d[k]['states'][()]:
                sim.set_state_from_flattened(s)
                sim.forward()
                allm.append(masks(sim, bodies))
            eps.append(np.full(d[k]['actions'].shape[0], i, np.int32))
        env.close()
    allm, eps = np.stack(allm), np.concatenate(eps)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'{stem}.npz', masks=allm, episode=eps, names=np.array(TN.NAMES), cams=np.array(['top', 'wrist']))
    shows = (allm.reshape(*allm.shape[:3], -1).max(-1) > 0).mean(0)  # [names, cams]
    print(f'{stem}: {len(demos)} demos, {len(eps)} rows; shown top/wrist: ' + ', '.join(
        f'{n} {shows[TN.NAMES.index(n), 0]:.0%}/{shows[TN.NAMES.index(n), 1]:.0%}' for n in parts), flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    n = int(a[a.index('--demos') + 1]) if '--demos' in a else None
    for p in [x for x in a if x.endswith('.hdf5')]:
        convert(Path(p), n)
