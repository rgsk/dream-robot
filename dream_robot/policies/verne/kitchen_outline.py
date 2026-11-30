"""RoboCasa stage 1, outline variant (2026-11-30): an OBJECT (obj, distr_counter, distr_cab) is given as its outline on
the first frame and the model draws its outline in the current frame; the LOCATION place stays a point in, point
out, as kitchen.py's point variant (same images, state, rows, held-out demos). One item per example, any of the
four; both kinds share the network, each with its own marks and readout. These are exactly stage 2's marks: the
object's outline in slot A, place's point in slot B.

**Outlines.** masks_npz.py: per row, per object (obj, distr_counter, distr_cab), per camera a 32 x 32 grid over the
128 px image, each cell = the fraction of its 4 x 4 pixels that show the object (visible surface only).

**Outlines as marks.** One 16 px patch holds 4 x 4 cells. A first-frame patch adds  Σ_j cell_j · W[slot, j]  to its
token (W [2 slots, 16 cells, D]): a patch the object misses adds nothing, and which part of the patch it fills picks
the vector, so the full 32 x 32 outline goes in, not just which patches it touches. Every first-frame camera that
shows the item gets its mark (no random dropping).

**Readout.** Each CURRENT token -> 16 logits (its 4 x 4 cells), one linear layer per camera: a 32 x 32 outline per
camera. Loss per camera:  BCE(logits, cells)  over all 1024 cells (an empty target = the object is hidden or out of
view, still a target), plus soft Dice  1 − 2Σ p·y / (Σ p + Σ y)  where the target has the object (an object fills
~1-15% of a side camera, so BCE alone is happy with an empty answer).
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from . import kitchen as K
from . import lr as lr_mod
from .model import D_VIDEO, LAYERS, PX

OBJECTS = ('obj', 'distr_counter', 'distr_cab')
CELLS = 32  # outline grid per camera (4 px cells)
SUB = CELLS // K.GRID  # 4 x 4 cells per patch
MASKS = {p: p.with_name(p.stem + '_masks.npz') for p in K.DATASETS}


class OutlineKitchen(K.VerneKitchen):
    def __init__(self):
        super().__init__()  # keeps the point marks (self.marks) and point readout (self.pos_cams): place
        self.outline_in = nn.Parameter(0.02 * torch.randn(2, SUB * SUB, D_VIDEO))  # [slot, cell in patch, D]
        self.outline_out = nn.ModuleList([nn.Linear(D_VIDEO, SUB * SUB) for _ in K.CAMS])

    def kitchen_side(self, images: Tensor, marks, state: Tensor, ins: Tensor):
        # marks = (points [B, 2, 384] as kitchen.marks, outlines [B, 2, 384, 16]: per slot, per token, its 4 x 4 cells)
        pm, om = marks
        x = self.pixel_in(rearrange(images, 'b i c (h p) (w q) -> b (i h w) (p q c)', p=PX, q=PX))
        x = x + torch.einsum('bks,kd->bsd', pm.to(x.dtype), self.marks.to(x.dtype))
        x = x + torch.einsum('bksj,kjd->bsd', om.to(x.dtype), self.outline_in.to(x.dtype))
        rows, rmask = self.rows(ins, state)
        kvs = []
        for i, block in enumerate(self.video):
            q, k, v = block.qkv_of(x, self.kitchen_angles)
            kvs.append((k, v))
            if i < LAYERS - 1:
                x = block.finish(x, q, k, v, rows, rmask)
        return kvs, x

    def both(self, images, marks, state, ins):
        # -> outline logits [B, 3, 32, 32], point [B, 3, 2] (row, col in patches) per current camera
        x = self.kitchen_side(images, marks, state, ins)[1]
        cur = x[:, : 3 * K.GRID * K.GRID].unflatten(1, (3, K.GRID * K.GRID))
        out = torch.stack([self.outline_out[c](cur[:, c]).float() for c in range(3)], 1)  # [B, 3, 64, 16]
        pts = torch.stack([self.pos_cams[c](cur[:, c].flatten(1)).float() for c in range(3)], 1)
        return rearrange(out, 'b c (h w) (p q) -> b c (h p) (w q)', h=K.GRID, p=SUB), pts

    def outline(self, images, outline_marks, state, ins) -> Tensor:
        return self.both(images, (no_points(outline_marks), outline_marks), state, ins)[0]

    def locate(self, images, point_marks, state, ins) -> Tensor:  # kitchen.val_numbers / picture call this
        return self.both(images, (point_marks, no_outlines(point_marks)), state, ins)[1]


def no_points(om: Tensor) -> Tensor:
    return om.new_zeros(om.shape[:3])


def no_outlines(pm: Tensor) -> Tensor:
    return pm.new_zeros(*pm.shape, SUB * SUB)


def load(dev: str = 'cuda', limit: int | None = None):
    # kitchen.load + masks [N, OBJECTS, 3, 32, 32] uint8 (0-16) on dev, rows in the same order
    d = K.load(dev, limit)
    parts = []
    for path in K.DATASETS:
        z, m = np.load(path, mmap_mode='r'), np.load(MASKS[path])
        task, ep = str(z['task']), m['episode']
        demos = [e for e in np.unique(z['episode']) if (task, int(e)) not in K.DROP][:limit]
        keep = np.isin(ep, demos)
        assert (ep[keep] == d.episode[sum(len(p) for p in parts):][: keep.sum()]).all()
        parts.append(m['masks'][keep])
    d.masks = torch.tensor(np.concatenate(parts), device=dev)
    d.has = d.masks.flatten(3).amax(3) > 0  # [N, OBJECTS, 3] the object shows in that camera
    return d


def cells(d, rows: Tensor, item: Tensor) -> Tensor:
    return d.masks[rows, item].float() / (SUB * SUB)  # [B, 3, 32, 32] in [0, 1]


def marks(outlines: Tensor, given: Tensor, slot: Tensor) -> Tensor:
    # outlines [B, 3, 32, 32] (first frame), given [B, 3] bool, slot [B] -> [B, 2, 384, 16] (first-frame tokens 192-383)
    B = len(outlines)
    per_tok = rearrange(outlines * given[..., None, None], 'b c (h p) (w q) -> b (c h w) (p q)', p=SUB, q=SUB)
    out = torch.zeros(B, 2, K.IMAGES * K.GRID * K.GRID, SUB * SUB, device=outlines.device)
    out[torch.arange(B), slot, 3 * K.GRID * K.GRID:] = per_tok
    return out


LOCATIONS = ('place',)  # 2026-11-30: cab dropped (stage 2 never marks it; a few cm from place on the same shelf)
LOC = [K.ITEMS.index(n) for n in LOCATIONS]  # their columns in kitchen's centre / seen / vis


def queries(d, rows: Tensor, rng: np.random.Generator):
    # per row one of the 4 items, uniformly among the usable ones: an object shown in some first-frame camera
    # (outline), or place, visible in some first-frame camera and in the image of some current one (point, as
    # kitchen.queries). Its mark in EVERY first-frame camera that shows it (2026-11-30: no random dropping, as stage 2
    # and the eval give them all), a random slot
    # -> item [B] (0-2 objects, 3 place), (point marks [B, 2, 384], outline marks [B, 2, 384, 16])
    f, dev = d.first[rows], rows.device
    b = torch.arange(len(rows), device=dev)
    shown = torch.cat([d.has[f], d.vis[f][:, LOC]], 1)  # [B, 4, 3] first-frame cameras with a mark
    ok = torch.cat([d.has[f].any(2), d.vis[f][:, LOC].any(2) & d.seen[rows][:, LOC].any(2)], 1)
    item = (torch.tensor(rng.random(ok.shape), device=dev) * ok).argmax(1)
    given = shown[b, item]
    slot = torch.tensor(rng.integers(0, 2, len(rows)), device=dev)
    obj = item < len(OBJECTS)
    om = marks(cells(d, f, item.clamp(max=len(OBJECTS) - 1)), given & obj[:, None], slot)
    loc = torch.tensor(LOC, device=dev)[(item - len(OBJECTS)).clamp(min=0)]
    pm = K.marks(d.centre[f, loc], given & ~obj[:, None], slot)
    return item, (pm, om)


def outline_loss(logits: Tensor, y: Tensor) -> Tensor:
    # logits, y [B, 3, 32, 32] -> BCE over every cell + soft Dice on cameras where the object shows
    if not len(y):
        return logits.sum() * 0
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = logits.sigmoid().flatten(2)
    yy = y.flatten(2)
    shows = yy.sum(-1) > 0
    dice = 1 - 2 * (p * yy).sum(-1) / (p.sum(-1) + yy.sum(-1)).clamp(min=1e-6)
    return bce + (dice * shows).sum() / shows.sum().clamp(min=1)


def position_loss(net, d, rows, rng) -> Tensor:
    # outline loss on the object rows + kitchen's point loss (squared distance, patches, cameras in view) on the
    # location rows, each the mean over its own rows, added
    item, m = queries(d, rows, rng)
    ins = torch.zeros(len(rows), len(K.WORDS), device=rows.device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits, pts = net.both(K.images(d, rows), m, K.states(d, rows), ins)
    obj = item < len(OBJECTS)
    lo = outline_loss(logits[obj], cells(d, rows[obj], item[obj]))
    r, loc = rows[~obj], torch.tensor(LOC, device=rows.device)[item[~obj] - len(OBJECTS)]
    s = d.seen[r, loc].float()
    lp = (((pts[~obj] - d.centre[r, loc]) ** 2).sum(-1) * s).sum() / s.sum().clamp(min=1)
    return lo + lp


def centroid(w: Tensor) -> Tensor:
    # [n, 32, 32] weights -> (row, col) in patches [n, 2]
    g = (torch.arange(CELLS, device=w.device) + 0.5) / SUB
    s = w.sum((1, 2)).clamp(min=1e-6)
    return torch.stack([(w.sum(2) * g).sum(1) / s, (w.sum(1) * g).sum(1) / s], 1)


@torch.no_grad()
def val_numbers(net, d, every: int = 10) -> dict:
    # held-out rows (every `every`-th) x every object shown in a first-frame camera, ALL its first-frame outlines, slot
    # A. Per (object, camera) where the object shows now: IoU (prediction > 0.5 vs cells ≥ half object) and the
    # predicted outline's centre vs the true one, in patches (compare: the point variant's 0.47)
    net.eval()
    rows_all = torch.tensor(np.flatnonzero(d.val)[::every], device=d.state.device)
    out, tot = {}, {'iou': [], 'err': []}
    for j, name in enumerate(OBJECTS):
        r = rows_all[d.has[d.first[rows_all], j].any(1) & d.has[rows_all, j].any(1)]
        if not len(r):
            continue
        ious, errs = [[] for _ in K.CAMS], [[] for _ in K.CAMS]
        for i in range(0, len(r), 128):
            b = r[i : i + 128]
            jj = torch.full((len(b),), j, device=b.device)
            m = marks(cells(d, d.first[b], jj), d.has[d.first[b], j], torch.zeros(len(b), dtype=torch.long,
                                                                                   device=b.device))
            ins = torch.zeros(len(b), len(K.WORDS), device=b.device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                p = net.outline(K.images(d, b), m, K.states(d, b), ins).sigmoid()
            y = cells(d, b, jj)
            for c in range(3):
                ok = d.has[b, j, c]
                pp, yy = p[ok, c], y[ok, c]
                pb, yb = pp > 0.5, yy >= 0.5
                ious[c].append((pb & yb).sum((1, 2)) / (pb | yb).sum((1, 2)).clamp(min=1))
                errs[c].append((centroid(pp) - centroid(yy)).norm(dim=1))
        for c, cam in enumerate(K.CAMS):
            iu, e = torch.cat(ious[c]), torch.cat(errs[c])
            if len(iu):
                out[f'iou_{name}_{cam}'], out[f'err_{name}_{cam}'] = iu.mean().item(), e.mean().item()
                tot['iou'].append(iu)
                tot['err'].append(e)
    out['iou'] = torch.cat(tot['iou']).mean().item()
    out['err'] = torch.cat(tot['err']).mean().item()
    # the locations: kitchen.val_numbers through net.locate (point marks only); keep place's numbers
    pv = K.val_numbers(net, d, every)
    for n in LOCATIONS:
        for c in K.CAMS:
            for k in (f'err_{n}_{c}', f'right_{n}_{c}'):
                if k in pv:
                    out[k] = pv[k]
    net.train()
    return out


def stage1(d, steps: int, B: int = 32, lr: float = 3e-4, seed: int = 0, ckpt: Path | None = None,
           every: int = 500) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = d.state.device
    train_rows = np.flatnonzero(~d.val)
    net = OutlineKitchen().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    start, log = lr_mod.resume(ckpt, steps, net, opt, rng)
    for step in range(start, steps + 1):
        lr_mod.checkpoint(ckpt, step, steps, 1000, net, opt, step, rng, log)
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        rows = torch.tensor(rng.choice(train_rows, B), device=dev)
        loss = position_loss(net, d, rows, rng)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % every == 0:
            v = val_numbers(net, d)
            log.append({'step': step, 'train': loss.item()} | v)
            per = '  '.join(f'{n} ' + '/'.join(f'{v.get(f"iou_{n}_{c}", float("nan")):.2f}' for c in K.CAMS)
                            for n in OBJECTS)
            loc = '  '.join(f'{n} ' + '/'.join(f'{v.get(f"err_{n}_{c}", float("nan")):.2f}' for c in K.CAMS)
                            for n in LOCATIONS)
            print(f'step {step:5d}  train {loss.item():.4f}  val iou {v["iou"]:.3f} centre err {v["err"]:.2f}  '
                  f'[iou L/R/W: {per}]  [point err L/R/W: {loc}]', flush=True)
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


@torch.no_grad()
def picture(net, d, n: int = 6) -> np.ndarray:
    # held-out rows (mid-demo, n demos), obj only: per row two strips, the first frame with the given outline (green)
    # and the current frame with the true outline (yellow edge) and the prediction (red fill), 3 cameras, 2x size
    net.eval()
    eps = np.unique(d.episode[d.val])[:n]
    tiles = []
    for e in eps:
        ids = np.flatnonzero(d.val & (d.episode == e))
        r = torch.tensor([int(ids[len(ids) // 2])], device=d.state.device)
        f, j = d.first[r], torch.zeros(1, dtype=torch.long, device=r.device)
        im = ((K.images(d, r)[0] + 1) * 127.5).clamp(0, 255).permute(0, 2, 3, 1).cpu().numpy()  # [6, 128, 128, 3]
        given = d.has[f, 0]
        m = marks(cells(d, f, j), given, j)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = net.outline(K.images(d, r), m, K.states(d, r), torch.zeros(1, len(K.WORDS), device=r.device))
        p = p.sigmoid()[0].cpu().numpy()
        y0, y = cells(d, f, j)[0].cpu().numpy(), cells(d, r, j)[0].cpu().numpy()
        up = lambda a: a.repeat(SUB, 0).repeat(SUB, 1)  # noqa: E731
        first, cur = [], []
        for c in range(3):
            a = im[3 + c].copy()
            if given[0, c]:
                g = up(y0[c])[..., None]
                a = a * (1 - 0.6 * g) + 0.6 * g * np.array([0, 255, 0])
            first.append(a)
            b = im[c].copy()
            pr = up(p[c])[..., None]
            b = b * (1 - 0.6 * pr) + 0.6 * pr * np.array([255, 0, 0])
            t = up(y[c]) >= 0.5
            edge = t & ~(np.roll(t, 1, 0) & np.roll(t, -1, 0) & np.roll(t, 1, 1) & np.roll(t, -1, 1))
            b[edge] = [255, 255, 0]
            cur.append(b)
        strip = np.concatenate([np.concatenate(first, 1), np.concatenate(cur, 1)], 0)
        tiles.append(strip.repeat(2, 0).repeat(2, 1).astype(np.uint8))
    net.train()
    return np.concatenate(tiles, 0)


def stage1_job(out: Path, steps: int = 20000, seed: int = 0, limit: int | None = None, every: int = 500) -> None:
    import imageio.v3 as iio

    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed,
            'datasets': [str(p) for p in K.DATASETS], 'masks': [str(p) for p in MASKS.values()], 'objects': OBJECTS, 'locations': LOCATIONS,
            'limit': limit, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = load(limit=limit)
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out), {len(np.unique(d.episode))} demos', flush=True)
    if (out / 'weights.pt').exists():
        weights = torch.load(out / 'weights.pt')
    else:
        run = stage1(d, steps, seed=seed, ckpt=out / 'ckpt', every=every)
        weights = run['weights']
        (out / 'log.json').write_text(json.dumps(run['log']))
        torch.save(weights, out / 'weights.pt')
    net = OutlineKitchen().cuda()
    net.load_state_dict(weights)
    iio.imwrite(out / 'outline.png', picture(net, d))
    print(f'done: {out}\n------ FINISHED ------', flush=True)


# --- stage 2: put, with the object's OUTLINE in slot A and place's point in slot B ----------------------------------
#
# As kitchen.stage2 (option-B aim chunks, flow matching, + stage 1's position loss weight 1, snapshots evaluated in
# the RoboCasa venv by eval_snapshots.py), but the marks are the stage-1 outline variant's: slot A = obj's outline in
# every first-frame camera that shows it, slot B = place's point in every first-frame camera where it is visible.


def task_marks(obj_outline: Tensor, obj_has: Tensor, centre_first: Tensor, vis_first: Tensor):
    # obj_outline [B, 3, 32, 32] (first frame, 0-1), obj_has [B, 3], centre_first [B, ITEMS, 3, 2], vis_first
    # [B, ITEMS, 3] -> (point marks [B, 2, 384], outline marks [B, 2, 384, 16])
    B, dev = len(obj_outline), obj_outline.device
    zero, one = torch.zeros(B, dtype=torch.long, device=dev), torch.ones(B, dtype=torch.long, device=dev)
    p = K.ITEMS.index('place')
    return K.marks(centre_first[:, p], vis_first[:, p], one), marks(obj_outline, obj_has, zero)


def demo_batch(d, rows: Tensor, a_mean: Tensor, a_std: Tensor):
    f = d.first[rows]
    o = torch.zeros(len(rows), dtype=torch.long, device=rows.device)  # obj
    ins = torch.ones(len(rows), len(K.WORDS), device=rows.device)  # 'put'
    m = task_marks(cells(d, f, o), d.has[f, 0], d.centre[f], d.vis[f])
    return K.images(d, rows), m, K.states(d, rows), ins, (K.chunk_targets(d, rows) - a_mean) / a_std


def stage2(d, init: dict, steps: int, B: int = 32, pB: int = 32, position: float = 1.0, lr: float = 3e-4,
           seed: int = 0, ckpt: Path | None = None, on_stats=None, every: int = 1000) -> dict:
    torch.manual_seed(seed)
    rng, val_rng = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    dev = d.state.device
    net = OutlineKitchen().to(dev)
    fresh = ('action', 'time_in', 'time_out')
    missing, unexpected = net.load_state_dict({k: v for k, v in init.items() if not k.startswith(fresh)}, strict=False)
    assert not unexpected and all(k.startswith(fresh) for k in missing), (missing, unexpected)
    a_mean, a_std = K.action_stats(d)
    if on_stats is not None:
        on_stats(a_mean, a_std)
    train_rows, val_rows = np.flatnonzero(~d.val), np.flatnonzero(d.val)
    val = [demo_batch(d, torch.tensor(val_rng.choice(val_rows, 32), device=dev), a_mean, a_std) for _ in range(4)]
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    start, log = lr_mod.resume(ckpt, steps, net, opt, rng)
    eval_seen = []
    for step in range(start, steps + 1):
        lr_mod.checkpoint(ckpt, step, steps, K.FULL_EVERY, net, opt, step, rng, log)
        if ckpt is not None and 0 < step < steps and step % K.SNAPSHOT_EVERY == 0:
            ckpt.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ckpt / f'weights_step{step}.pt')
            K.launch_eval(ckpt.parent, ckpt / f'weights_step{step}.pt')
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        batch = demo_batch(d, torch.tensor(rng.choice(train_rows, B), device=dev), a_mean, a_std)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            la = K.action_loss(net, *batch)
        lp = position_loss(net, d, torch.tensor(rng.choice(train_rows, pB), device=dev), rng)
        opt.zero_grad()
        (la + position * lp).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % every == 0:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                lv = float(np.mean([K.action_loss(net, *v).item() for v in val]))
            pv = val_numbers(net, d, every=20)
            obj = '/'.join(f'{pv.get(f"iou_obj_{c}", float("nan")):.2f}' for c in K.CAMS)
            place = '/'.join(f'{pv.get(f"err_place_{c}", float("nan")):.2f}' for c in K.CAMS[:2])
            log.append({'step': step, 'train': la.item(), 'val': lv, 'position': lp.item()} | pv)
            print(f'step {step:6d}   action train {la.item():.3f}  val {lv:.3f}   position {lp.item():.4f}   '
                  f'obj iou L/R/W {obj}   place err L/R {place}', flush=True)
            if ckpt is not None:
                K.echo_evals(ckpt.parent, eval_seen)
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


def stage2_job(out: Path, init: Path, steps: int = 20000, seed: int = 0, limit: int | None = None,
               every: int = 1000) -> None:
    # stage 2 into out/: meta.json (variant 'outline': eval_snapshots picks this file's Runner), stats.pt, ckpt/,
    # log.json, weights.pt, evals.log
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'variant': 'outline', 'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed,
            'init': str(init), 'limit': limit, 'datasets': [str(p) for p in K.DATASETS], 'words': K.WORDS,
            'position': 1.0, 'actions': 'option B: aim poses relative to the chunk start + grip + progress',
            'marks': 'obj outline slot A + place point slot B, every first-frame camera that shows it',
            'snapshot_every': K.SNAPSHOT_EVERY, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = load(limit=limit)
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out), {len(np.unique(d.episode))} demos', flush=True)

    def save_stats(a_mean, a_std):
        torch.save({'a_mean': a_mean.cpu(), 'a_std': a_std.cpu(), 's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()},
                   out / 'stats.pt')

    run = stage2(d, torch.load(init / 'weights.pt'), steps, seed=seed, ckpt=out / 'ckpt', on_stats=save_stats,
                 every=every)
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    proc = K.launch_eval(out, out / 'weights.pt')
    if proc is not None:
        proc.wait()
        K.echo_evals(out, [])
    print(f'done: {out}\n------ FINISHED ------', flush=True)


class Runner(K.Runner):
    # kitchen.Runner with the outline variant's net and marks; reset also takes obj's first-frame outline
    # (masks_npz.masks(env, ...)[0]: [3 cams, 32, 32] uint8 0-16)
    def __init__(self, run_dir: Path, weights: Path | None = None):
        net = OutlineKitchen().cuda().eval()
        net.load_state_dict(torch.load(weights or run_dir / 'weights.pt', map_location='cuda'))
        super().__init__(run_dir, net=net)

    def reset(self, first: np.ndarray, centre: np.ndarray, vis: np.ndarray, outline: np.ndarray) -> None:
        self.first = torch.from_numpy(first).permute(0, 3, 1, 2).cuda()
        o = torch.tensor(outline, dtype=torch.float32).cuda()[None] / (SUB * SUB)
        self.m = task_marks(o, o.flatten(2).amax(2) > 0, torch.tensor(centre, dtype=torch.float32).cuda()[None],
                            torch.tensor(vis).cuda()[None])
        self.plan, self.prev = [], None
