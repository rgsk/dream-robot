"""LIBERO stove skills, stage 1 outline variant (2026-11-30): a word -> the named thing's OUTLINE in each camera,
instead of its centre (libero.py's stage 1). Stage 2 stays words only (no point, no outline in), so the only
difference from the 70/80 point run (runs/position_free + runs/skills_free) is what stage 1 learns to draw.

Suite libero_90 only (VERNE_LIBERO_SUITE unset): scene 3 turn_on / moka / pan + scene 8 turn_off, human demos.

**Outlines.** experiments/libero/scripts/masks_npz.py -> data/libero/masks/<task>.npz: per row, per name, per camera
(top, wrist) a 32 x 32 grid over the 128 px image, each cell = the fraction of its 4 x 4 pixels showing the name
(visible surface only). stove_knob = the stove's button, stove = the burner, moka_pot / frying_pan = the whole object
(the pan with its handle).

**Readout** (of the tokens entering the last video layer), per camera, two kinds:
  'local'  each patch's token -> 16 logits, its own 4 x 4 cells (one linear layer; like the point's 'spread': the
           named thing's own patches must carry it)
  'free'   (2026-11-30, the point's winning 'free' readout for outlines) all 64 tokens -> all 32 x 32 cells, any patch
           can draw anywhere: each token squeezed to FREE_K numbers (linear D -> FREE_K), the 64 · FREE_K flattened,
           then linear -> 1024 logits. Still one linear map (rank-limited per token): a plain 64·256 -> 1024 layer would
           be 16.8M weights per camera, 2x the whole model; this one is 2.1M. Loss = kitchen_outline.outline_loss (BCE over every cell +
soft Dice where the name shows). Queries as libero.queries, but 'in view' = the name SHOWS in the camera (its
outline is not empty), and 'stove' asked as 'to_stove' half the time.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn

from . import libero as L
from . import lr as lr_mod
from .kitchen_outline import centroid, outline_loss
from .model import CAMERAS, D_VIDEO, Verne

assert L.SUITE == 'libero_90', L.SUITE
MASKS = L.REPO / 'data/libero/masks'
CELLS, SUB = 32, 4
FREE_K = 32  # 'free': numbers kept per token


class OutlineVerne(Verne):
    # the outline head is always called outline_out (rollout.py drops it by that name: the policy never uses it)
    def __init__(self, readout: str = 'local'):
        super().__init__(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels')
        self.readout = readout
        if readout == 'local':
            self.outline_out = nn.ModuleList([nn.Linear(D_VIDEO, SUB * SUB) for _ in CAMERAS])
        else:
            self.outline_out = nn.ModuleList([nn.Sequential(nn.Linear(D_VIDEO, FREE_K), nn.Flatten(1),
                                                            nn.Linear(64 * FREE_K, CELLS * CELLS)) for _ in CAMERAS])

    def outline(self, frame: Tensor, state: Tensor, ins: Tensor) -> Tensor:
        # -> logits [B, 2 cams (top, wrist), 32, 32]
        x = self.video_side(frame, state, ins)[1].view(len(frame), 8, 16, D_VIDEO)
        cams = [x[:, :, cols] for cols in CAMERAS.values()]  # [B, 8, 8, D] each
        if self.readout == 'free':
            out = [self.outline_out[i](c.flatten(1, 2)).float().view(-1, CELLS, CELLS) for i, c in enumerate(cams)]
            return torch.stack(out, 1)
        out = [self.outline_out[i](c).float() for i, c in enumerate(cams)]  # [B, 8, 8, 16]
        return rearrange(torch.stack(out, 1), 'b c h w (p q) -> b c (h p) (w q)', p=SUB, q=SUB)


def load(dev: str = 'cuda'):
    # libero.load + masks [N, LABELS, 2, 32, 32] uint8 (0-16) and has [N, LABELS, 2] (the name shows), same rows
    d = L.load(dev)
    parts = []
    for name in d.tasks:
        m = np.load(MASKS / f'{name}.npz')
        mn = [str(n) for n in m['names']]
        parts.append(m['masks'][:, [mn.index(n) for n in L.LABELS]])
        assert len(parts[-1]) == (d.task == len(parts) - 1).sum(), name
    d.masks = torch.tensor(np.concatenate(parts), device=dev)
    d.has = d.masks.flatten(3).amax(3) > 0
    return d


def cells(d, rows: Tensor, labels: Tensor) -> Tensor:
    return d.masks[rows, labels].float() / (SUB * SUB)  # [B, 2, 32, 32] in [0, 1]


def queries(d, rows: Tensor, rng: np.random.Generator) -> tuple[Tensor, Tensor]:
    # per row a random label shown in at least one camera; a TARGETS label asked as 'to_<name>' half the time
    ok = d.has[rows].any(2)
    labels = (torch.tensor(rng.random(ok.shape), device=rows.device) * ok).argmax(1)
    can_target = torch.tensor([n in L.TARGETS for n in L.LABELS], device=rows.device)[labels]
    return labels, can_target & torch.tensor(rng.random(len(rows)) < 0.5, device=rows.device)


def position_loss(net: OutlineVerne, d, rows: Tensor, labels: Tensor, as_target: Tensor) -> Tensor:
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = net.outline(L.frames(d, rows), L.states(d, rows), L.label_words(labels, as_target))
    return outline_loss(logits, cells(d, rows, labels))


@torch.no_grad()
def val_numbers(net: OutlineVerne, d, every: int = 10) -> dict:
    # every `every`-th held-out row x every name shown: per (name, camera) where it shows, IoU (prediction > 0.5 vs
    # cells ≥ half) and the predicted outline's centre vs the true one (patches; the point run ended at 0.12)
    net.eval()
    rows = torch.tensor(np.flatnonzero(d.val)[::every], device=d.state.device)
    out, tot = {}, {'iou': [], 'err': []}
    for j, name in enumerate(L.LABELS):
        r = rows[d.has[rows, j].any(1)]
        if not len(r):
            continue
        ious, errs = [[], []], [[], []]
        for i in range(0, len(r), 256):
            b = r[i : i + 256]
            jj = torch.full_like(b, j)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                p = net.outline(L.frames(d, b), L.states(d, b), L.label_words(jj, torch.zeros_like(b, dtype=torch.bool)))
            p, y = p.sigmoid(), cells(d, b, jj)
            for c in range(2):
                ok = d.has[b, j, c]
                pb, yb = p[ok, c] > 0.5, y[ok, c] >= 0.5
                ious[c].append((pb & yb).sum((1, 2)) / (pb | yb).sum((1, 2)).clamp(min=1))
                errs[c].append((centroid(p[ok, c]) - centroid(y[ok, c])).norm(dim=1))
        for c, cam in enumerate(CAMERAS):
            iu, e = torch.cat(ious[c]), torch.cat(errs[c])
            if len(iu):
                out[f'iou_{name}_{cam}'], out[f'err_{name}_{cam}'] = iu.mean().item(), e.mean().item()
                tot['iou'].append(iu)
                tot['err'].append(e)
    out['iou'] = torch.cat(tot['iou']).mean().item()
    out['err'] = torch.cat(tot['err']).mean().item()
    net.train()
    return out


def summary(v: dict) -> str:
    per = '  '.join(f'{n} ' + '/'.join(f'{v.get(f"iou_{n}_{c}", float("nan")):.2f}' for c in CAMERAS)
                    for n in L.LABELS)
    return f'val iou {v["iou"]:.3f} centre err {v["err"]:.2f}  [iou top/wrist: {per}]'


def stage1(d, steps: int, B: int = 64, lr: float = 3e-4, seed: int = 0, ckpt: Path | None = None,
           readout: str = 'local') -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = d.state.device
    train_rows = np.flatnonzero(~d.val & d.has.any((1, 2)).cpu().numpy())
    net = OutlineVerne(readout).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    start, log = lr_mod.resume(ckpt, steps, net, opt, rng)
    for step in range(start, steps + 1):
        lr_mod.checkpoint(ckpt, step, steps, 1000, net, opt, step, rng, log)
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        rows = torch.tensor(rng.choice(train_rows, B), device=dev)
        loss = position_loss(net, d, rows, *queries(d, rows, rng))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % 500 == 0:
            v = val_numbers(net, d)
            log.append({'step': step, 'train': loss.item()} | v)
            print(f'step {step:5d}  train {loss.item():.4f}  {summary(v)}', flush=True)
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


@torch.no_grad()
def picture(net: OutlineVerne, d, n_per_task: int = 2) -> np.ndarray:
    # held-out frames (n per task, mid-demo), each name shown asked in turn: its prediction filled in its colour,
    # the true outline's edge in white; top | wrist, 2x size
    net.eval()
    colours = {'stove_knob': (255, 200, 0), 'stove': (0, 80, 255), 'moka_pot': (255, 0, 0), 'frying_pan': (0, 200, 0)}
    tiles = []
    for t in range(len(d.tasks)):
        ids = np.flatnonzero(d.val & (d.task == t))
        for row in ids[np.linspace(len(ids) // 4, 3 * len(ids) // 4, n_per_task).astype(int)]:
            r = torch.tensor([row], device=d.state.device)
            im = d.frame[row].permute(1, 2, 0).cpu().numpy().astype(float)  # [128, 256, 3]
            edges = np.zeros(im.shape[:2], bool)
            for j, name in enumerate(L.LABELS):
                if not d.has[row, j].any():
                    continue
                jj = torch.tensor([j], device=r.device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    p = net.outline(L.frames(d, r), L.states(d, r), L.label_words(jj, torch.zeros_like(jj, dtype=torch.bool)))
                p = p.sigmoid()[0].cpu().numpy()  # [2, 32, 32]
                y = cells(d, r, jj)[0].cpu().numpy()
                for c in range(2):
                    pr = p[c].repeat(SUB, 0).repeat(SUB, 1)[..., None]
                    sl = np.s_[:, 128 * c:128 * (c + 1)]
                    im[sl] = im[sl] * (1 - 0.6 * pr) + 0.6 * pr * np.array(colours[name])
                    tm = y[c].repeat(SUB, 0).repeat(SUB, 1) >= 0.5
                    edges[sl] |= tm & ~(np.roll(tm, 1, 0) & np.roll(tm, -1, 0) & np.roll(tm, 1, 1) & np.roll(tm, -1, 1))
            im[edges] = 255
            tiles.append(np.pad(im.astype(np.uint8).repeat(2, 0).repeat(2, 1), ((0, 6), (0, 0), (0, 0)),
                                constant_values=255))
    net.train()
    return np.concatenate(tiles, 0)


def stage1_job(out: Path, steps: int = 5000, seed: int = 0, readout: str = 'local') -> None:
    import imageio.v3 as iio

    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'readout': f'outline_{readout}', 'suite': L.SUITE,
            'masks': str(MASKS), 'words': L.WORDS, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = load()
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out) from {len(d.tasks)} tasks', flush=True)
    if (out / 'weights.pt').exists():
        weights = torch.load(out / 'weights.pt')
    else:
        run = stage1(d, steps, seed=seed, ckpt=out / 'ckpt', readout=readout)
        weights = run['weights']
        (out / 'log.json').write_text(json.dumps(run['log']))
        torch.save(weights, out / 'weights.pt')
    net = OutlineVerne(readout).cuda()
    net.load_state_dict(weights)
    iio.imwrite(out / 'outline.png', picture(net, d))
    print(f'done: {out}\n------ FINISHED ------', flush=True)


# --- stage 2: skills, words only (libero.stage2 with this stage 1's outline loss kept on, weight 1) ----------------


def stage2(d, init: dict, steps: int, B: int = 32, pB: int = 64, position: float = 1.0, lr: float = 3e-4,
           seed: int = 0, ckpt: Path | None = None, on_stats=None, readout: str = 'local') -> dict:
    torch.manual_seed(seed)
    rng, val_rng = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    dev = d.state.device
    net = OutlineVerne(readout).to(dev)
    fresh = ('action', 'time_in', 'time_out')
    missing, unexpected = net.load_state_dict({k: v for k, v in init.items() if not k.startswith(fresh)}, strict=False)
    assert not unexpected and all(k.startswith(fresh) for k in missing), (missing, unexpected)
    a_mean, a_std = L.action_stats(d)
    if on_stats is not None:
        on_stats(a_mean, a_std)
    train_rows = np.flatnonzero(~d.val)
    outline_rows = np.flatnonzero(~d.val & d.has.any((1, 2)).cpu().numpy())
    val_rows = np.flatnonzero(d.val)
    val = [L.demo_batch(d, torch.tensor(val_rng.choice(val_rows, 64), device=dev), a_mean, a_std) for _ in range(4)]
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    start, log = lr_mod.resume(ckpt, steps, net, opt, rng)
    for step in range(start, steps + 1):
        lr_mod.checkpoint(ckpt, step, steps, L.FULL_EVERY, net, opt, step, rng, log)
        if ckpt is not None and 0 < step < steps and step % L.SNAPSHOT_EVERY == 0:
            ckpt.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ckpt / f'weights_step{step}.pt')
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        frame, state, ins, acts = L.demo_batch(d, torch.tensor(rng.choice(train_rows, B), device=dev), a_mean, a_std)
        prow = torch.tensor(rng.choice(outline_rows, pB), device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            la = L.action_loss(net, frame, state, ins, acts)
        lp = position_loss(net, d, prow, *queries(d, prow, rng))
        opt.zero_grad()
        (la + position * lp).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % 1000 == 0:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                lv = float(np.mean([L.action_loss(net, *v).item() for v in val]))
            pv = val_numbers(net, d, every=20)
            log.append({'step': step, 'train': la.item(), 'val': lv, 'position': lp.item()} | pv)
            print(f'step {step:6d}   action train {la.item():.3f}  val {lv:.3f}   outline {lp.item():.4f}   '
                  f'{summary(pv)}', flush=True)
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


def stage2_job(out: Path, init: Path, steps: int = 20000, seed: int = 0, readout: str = 'local') -> None:
    # stage 2 into out/: meta.json, stats.pt (before training), ckpt/ (weights_step<N>.pt every SNAPSHOT_EVERY),
    # log.json, weights.pt. Roll out with experiments/libero/scripts/rollout.py (drops the unused outline head)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'init': str(init), 'suite': L.SUITE,
            'position': 1.0, 'readout': f'outline_{readout}', 'words': L.WORDS,
            'actions': 'option B: aiming hand poses relative to the chunk start + grip + progress',
            'snapshot_every': L.SNAPSHOT_EVERY, 'full_every': L.FULL_EVERY,
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = load()
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out) from {len(d.tasks)} tasks; skills {sorted(set(d.skills))}',
          flush=True)

    def save_stats(a_mean, a_std):
        torch.save({'a_mean': a_mean.cpu(), 'a_std': a_std.cpu(), 's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()},
                   out / 'stats.pt')

    run = stage2(d, torch.load(init / 'weights.pt'), steps, seed=seed, ckpt=out / 'ckpt', on_stats=save_stats,
                 readout=readout)
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    print(f'done: {out}\n------ FINISHED ------', flush=True)
