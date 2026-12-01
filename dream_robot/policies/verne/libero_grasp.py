"""LIBERO grasp-target component (2026-11-30): stage 1 learns WHERE the fingers will close, next to the point.

The combined stove + Spatial run (runs/stove_spatial_skills_5050_local, 109/140) fails Spatial mostly at the grasp:
no_grasp 15 of 21 (drawer: hand stops above the rim; ramekin: closes off-centre). Pointing says which bowl; nothing
says where on it, or how high, to close. So a second component, pretrained in stage 1 with the point (the action head
does not read a feature that forms after it), kept on in stage 2.

**Label** (free from the demos): a row whose gripper is open, and the demo's next close (open -> close command) at
row c, same demo:

    offset = R_now^T (p_c − p_now)      (the hand's position at the close, in the hand's frame now; metres)
    steps  = c − now

Rows already closed, or with no close ahead, get no label. Targets in std units of the
training rows (4 numbers).

**Head** ('free', as the point's winning readout): per camera one linear layer on its 64 tokens flattened (of the
tokens entering the last video layer) -> 4 numbers; the two cameras' outputs summed. Inputs as stage 2's demo rows:
frame, [previous, now] joints + fingers (+ the point for Spatial), the skill words.

    grasp loss = ‖grasp(frame, state, skill) − target‖² / 4      (std units)

Stage 1: point loss (libero.py, free) + grasp loss, 64 + 64 rows a step. Stage 2: libero.stage2 + the grasp loss.

Near variant (2026-11-30, after the first run: a constant ~2 cm error at every distance, so within 8 steps of the close
only a little better than "close here", and steps useless there): near=N labels only frames within N steps of the
close (pointing covers the far part); hidden=H puts a two-layer head (per camera linear -> H, summed, GELU, -> 4) in
place of the linear one, so it can combine distance and speed (steps ≈ distance / speed).

Expert labels (2026-12-01): source='expert' trains the grasp head on the scripted expert's rows only (episodes 6000+),
whose grip on the rim is consistent; human grips vary (held-out 1.6 cm vs ~0.5 cm in training). Held-out numbers
still cover both teachers, and the near-close error is also given per teacher.

Release head (2026-12-01, against missed_plate: the bowl let go at the plate's edge): the mirror of the grasp head.
A held row (gripper closed) within `near` steps of the demo's next OPEN (close -> open command) at row o:
offset = R_now^T (p_o − p_now), steps = o − now; its own linear free readout (grasp_out_release: rollouts drop every
grasp_out* head), pretrained in stage 1 beside the point and grasp, kept on in stage 2. release=True turns it on.

Average spot (2026-12-01, spot='mean'): a human-trained head memorised each training demo's grip (0.5 cm) and on
held-out demos did worse than the task's average grip (2.5 vs 2.3 cm): human grips scatter 1-2 cm around one spot
per task, with nothing in the frame saying where. So the label becomes the task's AVERAGE grip on the bowl
(data/libero/grasp_spots.json, from the sim states: the hand minus the bowl centre at the close, averaged over
training demos 5-49), seen from each frame's hand:

    offset = R_now^T (p_c − off_demo + off_task − p_now)      (3 numbers; no steps: "when" = offset reaches 0)

Only human demos with one close before the lift carry it (the others: no label).

Grasp as an INPUT (2026-12-01): the heads above only shape the shared tokens and are dropped at rollout. Here the
grasp component is its own model and the policy reads its answer every chunk, as it reads the point:
- Grasp model: a GraspVerne stage 1 (point + average-spot offset + gate=True: a 4th output, the logit of "the next
  close is within `near` steps", trained by BCE on every training row, both teachers). Frozen; grasp_stats.pt holds
  its label stats.
- Policy (GraspInputVerne): the state gets 4 more numbers per side, [offset / 5 cm (hand frame), gate], zeros when the
  gate is off. Training feeds the demo's OWN close (spot='demo', so the input explains its actions) + 0.5 cm noise per
  axis, gate = within `near` steps; rollout feeds the grasp model's offset to the AVERAGE spot when its gate > 0.5.
  The point-loss batches carry no grasp input (zeros: the padding). Init: a point-only stage 1, the state layer's new
  columns zero.

Components as inputs (2026-12-01, after grasp input 83 / input off 41): the frozen model also feeds its POINTING
every chunk, both cameras, bowl and plate, each with a visibility output (seen=True: per camera one linear layer on its
tokens -> the logit of "the object is in this camera", BCE on the stage-1 seen labels, trained on the pointing
batches). Policy input (COMP_IN = 16): per object (bowl, plate) per camera (top, wrist) [row, col in [-1, 1], visible]
(zeros when visibility < 0.5), then the grasp input [offset / 5 cm, gate]. Training feeds the frozen model's OWN
outputs (precomputed once over all rows) for the points, visibility and gate; the offset stays the demo's own close
(+ noise), so it explains the actions. Bowl query: 'bowl' + the start point; plate query: 'plate', no point.

Outlines in place of points (2026-12-01, after components 90 / 91): the component model draws each object's OUTLINE
instead of pointing at it, and the policy reads the outline exactly as it read the points (in the state). Labels:
experiments/libero/scripts/masks_npz.py (32 x 32 cells per camera, human demos only), summed to the 8 x 8 patch grid:
per patch the fraction showing the object. Head (outline=True): per camera one linear layer on its 64 tokens flattened
-> 64 logits (as pos_free), BCE against the fractions, on stage 1's pointing queries (human rows); no pointing loss.
Policy input (OUTLINE_IN = 260): bowl, plate x top, wrist x 64 probabilities, then the grasp input.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import libero as L
from . import lr as lr_mod
from .model import CAMERAS, D_VIDEO, Verne

HEADS = ('outline_out.', 'grasp_out')  # grasp_out., grasp_out2.  # training-only heads: rollouts drop them


class GraspVerne(Verne):
    def __init__(self, hidden: int = 0, release: bool = False, n_out: int = 4, seen: bool = False, outline: bool = False):
        # n_out: the label numbers (4: offset + steps; 3: spot='mean') + 1 with the gate; seen: the visibility head
        super().__init__(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels')
        if seen:
            self.pos_seen = nn.ModuleList([nn.Linear(64 * D_VIDEO, 1) for _ in CAMERAS])
        if outline:  # not 'outline_out' (rollout.py drops that name from policy weights): 'outline8'
            self.outline8 = nn.ModuleList([nn.Linear(64 * D_VIDEO, 64) for _ in CAMERAS])
        self.grasp_out = nn.ModuleList([nn.Linear(64 * D_VIDEO, hidden or n_out) for _ in CAMERAS])
        if hidden:
            self.grasp_out2 = nn.Sequential(nn.GELU(), nn.Linear(hidden, n_out))
        if release:
            self.grasp_out_release = nn.ModuleList([nn.Linear(64 * D_VIDEO, 4) for _ in CAMERAS])
        self.hidden = hidden

    def release(self, frame, state, ins):
        # -> [B, 4] std units: offset to where the hand will open (hand frame), steps to the open
        x = self.video_side(frame, state, ins)[1].view(len(frame), 8, 16, D_VIDEO)
        return sum(self.grasp_out_release[i](x[:, :, cols].flatten(1)).float() for i, cols in enumerate(CAMERAS.values()))

    def point_seen(self, frame, state, ins):
        # the named object's centre [B, 4] (top row, col, wrist row, col; patches) + visibility logits [B, 2] (top, wrist)
        x = self.video_side(frame, state, ins)[1].view(len(frame), 8, 16, D_VIDEO)
        flat = [x[:, :, cols].flatten(1) for cols in CAMERAS.values()]
        pos = torch.cat([self.pos_free[i](f).float() for i, f in enumerate(flat)], 1)
        return pos, torch.cat([self.pos_seen[i](f).float() for i, f in enumerate(flat)], 1)

    def outline(self, frame, state, ins):
        # the named object's outline: logits [B, 2 cams, 64] (8 x 8 patches, row-major), per patch "shows the object"
        x = self.video_side(frame, state, ins)[1].view(len(frame), 8, 16, D_VIDEO)
        return torch.stack([self.outline8[i](x[:, :, cols].flatten(1)).float() for i, cols in enumerate(CAMERAS.values())], 1)

    def grasp(self, frame, state, ins):
        # -> [B, 4] std units: offset (x, y, z in the hand frame), steps to the close ([B, 3], no steps: spot='mean')
        x = self.video_side(frame, state, ins)[1].view(len(frame), 8, 16, D_VIDEO)
        h = sum(self.grasp_out[i](x[:, :, cols].flatten(1)).float() for i, cols in enumerate(CAMERAS.values()))
        return self.grasp_out2(h) if self.hidden else h


def event_labels(d, k: str, closing: bool, near: int = 0, source: str = 'all', spot: str = 'demo'):
    # the next gripper event per row (closing: open -> close, from open rows; else close -> open, from closed rows)
    # -> d.<k>_raw [N, 4] (offset m in the hand frame, steps), d.<k>_has, d.<k>_mean / _std (training rows),
    # d.<k>_rows (train), d.<k>_val_rows (held out)
    grip = d.grip.cpu().numpy()
    first, last = d.first.cpu().numpy(), d.last.cpu().numpy()
    n = len(grip)
    i = np.arange(n)
    now_ok = grip <= 0 if closing else grip > 0
    prev = np.r_[grip[:1], grip[:-1]]
    events = np.flatnonzero((i != first) & ((grip > 0) & (prev <= 0) if closing else (grip <= 0) & (prev > 0)))
    j = np.searchsorted(events, i)
    c = events[np.minimum(j, len(events) - 1)]
    has = now_ok & (j < len(events)) & (c <= last)
    if near:
        has &= (c - i) <= near
    shift = np.zeros((n, 3), np.float32)  # world: the demo's grip -> the task's average grip (spot='mean')
    if spot == 'mean':
        spots = json.loads((L.REPO / 'data/libero/grasp_spots.json').read_text())
        ok = np.zeros(n, bool)
        for t, name in enumerate(d.tasks):
            if name not in spots:
                continue
            for ep, v in spots[name]['demos'].items():
                m = (d.task == t) & (d.episode == int(ep))
                if v['closes_before_lift'] == 1 and m.any():
                    ok |= m
                    shift[m] = np.array(spots[name]['mean']) - np.array(v['off'])
        has &= ok
    c = np.where(has, c, i)
    ct = torch.tensor(c, device=d.state.device)
    it = torch.tensor(i, device=d.state.device)
    target = d.hand_pos[ct] + torch.tensor(shift, device=d.state.device)
    rel = (d.hand_rot[it].transpose(-1, -2) @ (target - d.hand_pos[it])[..., None])[..., 0]
    raw = torch.cat([rel, (ct - it).float()[:, None]], 1)
    tr = has & ~d.val
    train_src = (d.episode >= 6000) if source == 'expert' else np.ones(n, bool)
    for name, v in (('raw', raw), ('has', has), ('mean', raw[torch.tensor(tr)].mean(0)),
                    ('std', raw[torch.tensor(tr)].std(0).clamp(min=1e-6)), ('rows', np.flatnonzero(tr & train_src)),
                    ('val_rows', np.flatnonzero(has & d.val))):
        setattr(d, f'{k}_{name}', v)
    setattr(d, f'{k}_dims', 3 if spot == 'mean' else 4)  # the head's outputs: the first dims of raw
    return d


def gate_labels(d, near: int = 16):
    # d.gate [N] float: 1 where the gripper is open and the demo's next close is within `near` steps (any demo, any
    # teacher), else 0; d.gate_rows: the training rows (all of them)
    grip = d.grip.cpu().numpy()
    first, last = d.first.cpu().numpy(), d.last.cpu().numpy()
    i = np.arange(len(grip))
    prev = np.r_[grip[:1], grip[:-1]]
    events = np.flatnonzero((i != first) & (grip > 0) & (prev <= 0))
    j = np.searchsorted(events, i)
    c = events[np.minimum(j, len(events) - 1)]
    on = (grip <= 0) & (j < len(events)) & (c <= last) & (c - i <= near)
    d.gate = torch.tensor(on, dtype=torch.float32, device=d.state.device)
    d.gate_rows = np.flatnonzero(~d.val)
    d.gate_val_rows = np.flatnonzero(d.val)
    return d


def grasp_labels(d, near: int = 0, source: str = 'all', release: bool = False, spot: str = 'demo', gate: bool = False):
    # grasp: d.g_* (the next close); release=True also d.r_* (the next open); both trained on `source`'s rows;
    # spot='mean': the grasp label is the task's average grip, offset only (module docstring)
    event_labels(d, 'g', True, near, source, spot)
    if gate:
        gate_labels(d, near)
    if release:
        event_labels(d, 'r', False, near, source)
    return d


def grasp_inputs(d, rows):
    # stage 2's demo inputs (frame, state with the point where the task points, skill words), no action targets
    task = torch.as_tensor(d.task[rows.cpu().numpy()], device=rows.device)
    point = None
    if L.POINT:
        obj = d.task_words[task][:, len(L.VERBS):len(L.VERBS) + len(L.NAMES)].argmax(1)
        point = L.points(d, rows, obj) * d.task_point[task][:, None]
    return L.frames(d, rows), L.states(d, rows, point), d.task_words[task]


def grasp_batch(d, rows):
    # (frame, state, words, target in std units): the gathering, outside any compiled step
    return (*grasp_inputs(d, rows), ((d.g_raw[rows] - d.g_mean) / d.g_std)[:, :d.g_dims])


def grasp_loss_of(net, f, s, ins, target):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = net.grasp(f, s, ins)[:, :target.shape[1]]
    return ((pred.float() - target) ** 2).mean()


def gate_batch(d, rows):
    return (*grasp_inputs(d, rows), d.gate[rows])


def gate_loss_of(net, f, s, ins, target):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logit = net.grasp(f, s, ins)[:, -1]
    return nn.functional.binary_cross_entropy_with_logits(logit.float(), target)


@torch.no_grad()
def gate_val(net, d, every: int = 10) -> dict:
    # held-out rows: accuracy, and recall / precision of "near"
    net.eval()
    rows = d.gate_val_rows[::every]
    out = []
    for i in range(0, len(rows), 256):
        r = torch.tensor(rows[i:i + 256], device=d.state.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out.append(net.grasp(*grasp_inputs(d, r))[:, -1].float() > 0)
    net.train()
    p, t = torch.cat(out).cpu().numpy(), d.gate[torch.tensor(rows, device=d.state.device)].cpu().numpy() > 0.5
    return {'gate_acc': float((p == t).mean()), 'gate_recall': float(p[t].mean()), 'gate_precision': float(t[p].mean()) if p.any() else 0.0}


def grasp_loss(net, d, rows):
    return grasp_loss_of(net, *grasp_batch(d, rows))


def release_batch(d, rows):
    return (*grasp_inputs(d, rows), (d.r_raw[rows] - d.r_mean) / d.r_std)


def release_loss_of(net, f, s, ins, target):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = net.release(f, s, ins)
    return ((pred.float() - target) ** 2).mean()


def skill_group(d, rows):
    # per row: 'drawer' (Spatial's drawer task), 'bowl' (the other Spatial tasks), 'moka', 'pan'
    names = np.array(d.tasks)[d.task[rows]]
    return np.where(np.char.find(names.astype(str), 'drawer') >= 0, 'drawer',
                    np.where(np.char.find(names.astype(str), 'moka') >= 0, 'moka',
                             np.where(np.char.find(names.astype(str), 'frying_pan') >= 0, 'pan', 'bowl')))


@torch.no_grad()
def grasp_val(net, d, every: int = 10, k: str = 'g') -> dict:
    # held-out labelled rows: offset error (cm, the 3D distance) and steps error (|Δ|), overall and per group; and
    # the same for guessing the training mean (what a head that learned nothing scores)
    net.eval()
    rows = getattr(d, f'{k}_val_rows')[::every]
    head = net.grasp if k == 'g' else net.release
    mean, std = getattr(d, f'{k}_mean'), getattr(d, f'{k}_std')
    dims = getattr(d, f'{k}_dims', 4)
    preds = []
    for i in range(0, len(rows), 256):
        r = torch.tensor(rows[i:i + 256], device=d.state.device)
        f, s, ins = grasp_inputs(d, r)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            preds.append(head(f, s, ins)[:, :dims].float() * std[:dims] + mean[:dims])
    net.train()
    pred, true = torch.cat(preds), getattr(d, f'{k}_raw')[torch.tensor(rows, device=d.state.device)]
    cm = ((pred[:, :3] - true[:, :3]).norm(dim=1) * 100).cpu().numpy()
    st = (pred[:, 3] - true[:, 3]).abs().cpu().numpy() if dims == 4 else np.full(len(rows), np.nan)
    cm0 = ((mean[:3] - true[:, :3]).norm(dim=1) * 100).cpu().numpy()
    out = {'grasp_cm': float(cm.mean()), 'grasp_steps': float(st.mean()), 'mean_guess_cm': float(cm0.mean())}
    # by distance to the close: within 8 steps, where the grasp is decided; 'here' = the "close where you are" guess
    togo = true[:, 3].cpu().numpy()
    here = (true[:, :3].norm(dim=1) * 100).cpu().numpy()
    for lo, hi in ((0, 8), (8, 16)):
        m = (togo >= lo) & (togo < hi)
        if m.any():
            out[f'near{lo}_cm'], out[f'near{lo}_here_cm'] = float(cm[m].mean()), float(here[m].mean())
            out[f'near{lo}_steps'] = float(st[m].mean())
    expert = d.episode[rows] >= 6000
    m = (togo < 8) & expert
    if m.any() and (~expert).any():  # the last 8 steps per teacher: which grip did the head learn?
        out['near0_cm_expert'] = float(cm[m].mean())
        out['near0_cm_human'] = float(cm[(togo < 8) & ~expert].mean())
    g = skill_group(d, rows)
    for name in ('drawer', 'bowl', 'moka', 'pan'):
        if (g == name).any():
            out[f'cm_{name}'] = float(cm[g == name].mean())
    return out


def show(v: dict, name: str = 'grasp') -> str:
    groups = '  '.join(f'{k[3:]} {v[k]:.1f}' for k in v if k.startswith('cm_'))
    near = '  '.join(f'{lo}-{lo + 8}: {v[f"near{lo}_cm"]:.1f} cm (here {v[f"near{lo}_here_cm"]:.1f}) '
                     f'{v[f"near{lo}_steps"]:.1f} st' for lo in (0, 8) if f'near{lo}_cm' in v)
    teach = f'  [0-8 expert {v["near0_cm_expert"]:.1f} human {v["near0_cm_human"]:.1f}]' if 'near0_cm_expert' in v else ''
    return (f'{name} {v["grasp_cm"]:.1f} cm (mean guess {v["mean_guess_cm"]:.1f}), {v["grasp_steps"]:.1f} steps  '
            f'[{groups}]  [{near}]{teach}')


def outline_labels(d):
    # d.mask8 [N, LABELS, 2, 64] float16: per patch the fraction showing each label (human rows, masks_npz.py), zeros
    # elsewhere; d.o_rows / d.o_val_rows: rows with masks (train / held out)
    n = len(d.val)
    d.mask8 = torch.zeros(n, len(L.LABELS), 2, 64, dtype=torch.float16)
    has = np.zeros(n, bool)
    for t, name in enumerate(d.tasks):
        rows = np.flatnonzero(d.task == t)
        path = L.REPO / f'data/libero/masks/{name}.npz'
        if not path.exists() or d.episode[rows].max() >= 1000:  # noisy replays: no sim states, no masks
            continue
        z = np.load(path)
        names = [str(x) for x in z['names']]
        m = z['masks'][:, [names.index(k) for k in L.LABELS]]  # [R, LABELS, 2, 32, 32] 0-16
        assert len(m) == len(rows), name
        m = m.reshape(len(m), len(L.LABELS), 2, 8, 4, 8, 4).sum((4, 6)) / 256  # -> 8 x 8 patch fractions
        d.mask8[rows] = torch.tensor(m.reshape(len(m), len(L.LABELS), 2, 64), dtype=torch.float16)
        has[rows] = True
    d.mask8 = d.mask8.to(d.state.device)
    d.o_rows = np.flatnonzero(has & ~d.val & d.seen.any((1, 2)).cpu().numpy())
    d.o_val_rows = np.flatnonzero(has & d.val & d.seen.any((1, 2)).cpu().numpy())
    return d


def outline_inputs(d, rows, rng):
    # stage 1's pointing queries on rows with masks -> (frame, state, words, target [B, 2, 64])
    labels, as_target = L.queries(d, rows, rng)
    return (L.frames(d, rows), L.states(d, rows, L.points(d, rows, labels)), L.label_words(labels, as_target),
            d.mask8[rows, labels].float())


def outline_loss_of(net, f, s, ins, target):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logit = net.outline(f, s, ins)
    return nn.functional.binary_cross_entropy_with_logits(logit.float(), target)


@torch.no_grad()
def outline_val(net, d, n: int = 1024, seed: int = 0) -> dict:
    # held-out queries: soft IoU (sum min(p, t) / sum max(p, t): the fractions are mostly < 0.5 at 8 x 8, a bowl in the
    # top camera touches ~4 patches) per camera, where the label shows; and the outline's
    # centre error (patches, probability-weighted mean vs the fraction-weighted mean)
    net.eval()
    rng = np.random.default_rng(seed)
    rows = torch.tensor(rng.choice(d.o_val_rows, n), device=d.state.device)
    ious, errs = [[], []], [[], []]
    at = torch.stack(torch.meshgrid(torch.arange(8.), torch.arange(8.), indexing='ij'), -1).view(64, 2).to(rows.device) + 0.5
    for i in range(0, n, 256):
        f, s_, ins, t = outline_inputs(d, rows[i:i + 256], rng)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = torch.sigmoid(net.outline(f, s_, ins).float())
        for c in range(2):
            shows = t[:, c].sum(1) > 0
            a, b = p[shows, c], t[shows, c]
            ious[c].append((torch.minimum(a, b).sum(1) / torch.maximum(a, b).sum(1).clamp(min=1e-6)).cpu())
            cp = (p[shows, c, :, None] * at).sum(1) / p[shows, c].sum(1, keepdim=True).clamp(min=1e-6)
            ct = (t[shows, c, :, None] * at).sum(1) / t[shows, c].sum(1, keepdim=True)
            errs[c].append((cp - ct).norm(dim=1).cpu())
    net.train()
    out = {}
    for c, cam in enumerate(('top', 'wrist')):
        out[f'outline_iou_{cam}'] = float(torch.cat(ious[c]).mean())
        out[f'outline_err_{cam}'] = float(torch.cat(errs[c]).mean())
    return out


@torch.no_grad()
def seen_val(net, d, n: int = 1024, seed: int = 0) -> dict:
    # held-out (row, label) queries as stage 1 asks them: visibility accuracy per camera
    net.eval()
    rng = np.random.default_rng(seed)
    rows = torch.tensor(rng.choice(np.flatnonzero(d.val & d.seen.any((1, 2)).cpu().numpy()), n), device=d.state.device)
    names, as_target = L.queries(d, rows, rng)
    hits = []
    for i in range(0, n, 256):
        f, st_, ins, _, vis = L.position_inputs(d, rows[i:i + 256], names[i:i + 256], as_target[i:i + 256])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logit = net.point_seen(f, st_, ins)[1]
        hits.append((logit > 0) == vis)
    net.train()
    h = torch.cat(hits).float().mean(0)
    return {'seen_acc_top': float(h[0]), 'seen_acc_wrist': float(h[1])}


def stage1(d, steps: int, B: int = 64, gB: int = 64, lr: float = 3e-4, seed: int = 0, ckpt=None,
           hidden: int = 0, release: bool = False, seen: bool = False, outline: bool = False) -> dict:
    # libero.stage1 (free readout) + the grasp loss on gB labelled demo rows a step (+ the gate loss on gB training
    # rows, when grasp_labels made d.gate; + the visibility loss on the pointing batch, seen=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = d.state.device
    train_rows = np.flatnonzero(~d.val & d.seen.any((1, 2)).cpu().numpy())
    gate = hasattr(d, 'gate')
    net = GraspVerne(hidden, release, d.g_dims + gate, seen, outline).to(dev)
    opt = L.optimizer(net, lr)
    start, log = lr_mod.resume(ckpt, steps, net, opt, rng)
    t_last = time.time()

    def step_terms(net, pin, gin, rin, tin):  # one compiled graph with VERNE_COMPILE=1 (libero.py)
        lr_ = release_loss_of(net, *rin) if rin is not None else None
        lt = gate_loss_of(net, *tin) if tin is not None else None
        if outline:  # the outline in place of the point
            lp = outline_loss_of(net, *pin)
        elif seen:  # one forward for the point and its visibility
            f, st_, ins, target, vis = pin
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pos, logit = net.point_seen(f, st_, ins)
            lp = L.free_loss(pos.view(-1, 2, 2), target, vis) + \
                nn.functional.binary_cross_entropy_with_logits(logit, vis.float())
        else:
            lp = L.position_loss_of(net, *pin, 'free')
        return lp, grasp_loss_of(net, *gin), lr_, lt

    terms = L.compiled(step_terms)
    for step in range(start, steps + 1):
        lr_mod.checkpoint(ckpt, step, steps, 1000, net, opt, step, rng, log)
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        rows = torch.tensor(rng.choice(d.o_rows if outline else train_rows, B), device=dev)
        if outline:
            pin = outline_inputs(d, rows, rng)
        else:
            names, as_target = L.queries(d, rows, rng)
            pin = L.position_inputs(d, rows, names, as_target)
        rin = release_batch(d, torch.tensor(rng.choice(d.r_rows, gB), device=dev)) if release else None
        tin = gate_batch(d, torch.tensor(rng.choice(d.gate_rows, gB), device=dev)) if gate else None
        lp, lg, lr_, lt = terms(net, pin,
                                grasp_batch(d, torch.tensor(rng.choice(d.g_rows, gB), device=dev)), rin, tin)
        opt.zero_grad()
        (lp + lg + (lr_ if lr_ is not None else 0) + (lt if lt is not None else 0)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % 500 == 0:
            v = outline_val(net, d) if outline else L.val_numbers(net, d, readout='free')
            g = grasp_val(net, d)
            r = grasp_val(net, d, k='r') if release else {}
            t = (gate_val(net, d) if gate else {}) | (seen_val(net, d) if seen else {})
            log.append({'step': step, 'position': lp.item(), 'grasp': lg.item()} | v | g
                       | {f'release_{a}': b for a, b in r.items()} | t)
            rel = f'   {show(r, "release")}' if release else ''
            if gate:
                rel += f'   gate {lt.item():.3f} acc {t["gate_acc"]:.3f} recall {t["gate_recall"]:.3f} precision {t["gate_precision"]:.3f}'
            if outline:
                rel += (f'   outline IoU top {v["outline_iou_top"]:.3f} wrist {v["outline_iou_wrist"]:.3f}  centre err '
                        f'{v["outline_err_top"]:.2f} / {v["outline_err_wrist"]:.2f}')
            if seen:
                rel += f'   visible acc top {t["seen_acc_top"]:.3f} wrist {t["seen_acc_wrist"]:.3f}'
            pv = '' if outline else f'pointing err {v["err"]:.2f} right {v["right"]:.3f}'
            print(f'step {step:5d}  position {lp.item():.4f} grasp {lg.item():.4f}   {pv}   {show(g)}{rel}   ({time.time() - t_last:.0f} s)', flush=True)
            t_last = time.time()
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


def stage1_job(out: Path, steps: int = 5000, seed: int = 0, near: int = 0, hidden: int = 0, source: str = 'all',
               release: bool = False, spot: str = 'demo', gate: bool = False, seen: bool = False,
               outline: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'readout': 'free', 'grasp': 'free',
            'near': near, 'hidden': hidden, 'source': source, 'release': release, 'spot': spot, 'gate': gate, 'seen': seen, 'outline': outline, 'compile': L.COMPILE,
            'suite': L.SUITE, 'words': L.WORDS, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = grasp_labels(L.load(), near, source, release, spot, gate)
    # what a rollout needs to use this net as a grasp model (GraspInput)
    torch.save({'g_mean': d.g_mean.cpu(), 'g_std': d.g_std.cpu(), 'dims': d.g_dims, 'gate': gate, 'hidden': hidden, 'seen': seen, 'outline': outline,
                's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()}, out / 'grasp_stats.pt')
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out); grasp-labelled {len(d.g_rows)} train, '
          f'{len(d.g_val_rows)} held out; label mean {d.g_mean.tolist()} std {d.g_std.tolist()}', flush=True)
    if release:
        print(f'release-labelled {len(d.r_rows)} train, {len(d.r_val_rows)} held out', flush=True)
    if outline:
        outline_labels(d)
        print(f'outline-labelled rows: {len(d.o_rows)} train, {len(d.o_val_rows)} held out', flush=True)
    run = stage1(d, steps, seed=seed, ckpt=out / 'ckpt', hidden=hidden, release=release, seen=seen, outline=outline)
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    print(f'done: {out}\n------ FINISHED ------', flush=True)


def stage2_job(out: Path, init: Path, steps: int = 20000, seed: int = 0, gB: int = 64, near: int = 0,
               hidden: int = 0, source: str = 'all', release: bool = False, spot: str = 'demo') -> None:
    # libero.stage2_job + the grasp loss (+ the release loss) (weight 1, gB rows a step), the grasp numbers logged every 1000 steps
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'init': str(init), 'suite': L.SUITE,
            'position': 1.0, 'grasp': 1.0, 'readout': 'free', 'near': near, 'hidden': hidden, 'source': source,
            'release': release, 'spot': spot, 'compile': L.COMPILE,
            'actions': 'option B: aiming hand poses relative to the chunk start + grip + progress', 'words': L.WORDS,
            'snapshot_every': L.SNAPSHOT_EVERY, 'full_every': L.FULL_EVERY,
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = grasp_labels(L.load(), near, source, release, spot)
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out) from {len(d.tasks)} files; grasp-labelled '
          f'{len(d.g_rows)} train', flush=True)

    def save_stats(a_mean, a_std):
        torch.save({'a_mean': a_mean.cpu(), 'a_std': a_std.cpu(), 's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()},
                   out / 'stats.pt')

    dev = d.state.device
    if release:  # inputs (grasp batch, release batch) -> the two losses summed
        extra = (lambda rng: (grasp_batch(d, torch.tensor(rng.choice(d.g_rows, gB), device=dev)),
                              release_batch(d, torch.tensor(rng.choice(d.r_rows, gB), device=dev))),
                 lambda net, gin, rin: grasp_loss_of(net, *gin) + release_loss_of(net, *rin))
    else:
        extra = (lambda rng: grasp_batch(d, torch.tensor(rng.choice(d.g_rows, gB), device=dev)), grasp_loss_of)

    def extra_val(net):
        g = grasp_val(net, d, every=20)
        if not release:
            return g, show(g)
        r = grasp_val(net, d, every=20, k='r')
        return g | {f'release_{a}': b for a, b in r.items()}, f'{show(g)}   {show(r, "release")}'

    run = L.stage2(d, torch.load(init / 'weights.pt'), steps, seed=seed, ckpt=out / 'ckpt', on_stats=save_stats,
                   readout='free', make_net=lambda: GraspVerne(hidden, release, d.g_dims), extra=extra, extra_val=extra_val)
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    proc = L.launch_eval(out, out / 'weights.pt')
    if proc is not None:
        proc.wait()
        L.echo_evals(out, [])
    print(f'done: {out}\n------ FINISHED ------', flush=True)


# --- grasp as an input (module docstring) ---------------------------------------------------------------------------

GRASP_IN = 4  # [offset x, y, z / OFFSET_SCALE (hand frame), gate]
OFFSET_SCALE = 0.05  # metres -> input units
INPUT_NOISE = 0.005  # training: per-axis noise on the demo's own offset, metres


class GraspInputVerne(Verne):
    # the policy: state [previous, (point), now, (point), grasp, grasp] (2 · (STATE + GRASP_IN)). A narrower state
    # (the point-loss batches, join()'s) is zero-padded on the right: no grasp input
    def __init__(self, n_in: int = GRASP_IN, outline: bool = False, action_only: bool = False, grasp_head: bool = False):
        # n_in: the extra inputs per side (GRASP_IN; COMP_IN for the components policy); outline: the policy's own
        # outline head (an auxiliary loss in stage 2, never read by the actions); action_only (2026-12-01): the extra
        # inputs reach the ACTION side only, the video side always gets them as zeros (as in stage 1 and the outline
        # loss batches), so the patches stay the policy's own vision and can't copy a fed outline
        super().__init__(n_words=len(L.WORDS), state_dim=L.STATE + n_in, frames='pixels')
        self.width = 2 * (L.STATE + n_in)
        self.action_only = action_only
        if grasp_head:  # the policy's own grasp head (offset to the average spot + gate logit): an auxiliary loss only
            self.grasp_out = nn.ModuleList([nn.Linear(64 * D_VIDEO, 4) for _ in CAMERAS])
            self.hidden = 0
        if outline:
            self.outline8 = nn.ModuleList([nn.Linear(64 * D_VIDEO, 64) for _ in CAMERAS])

    outline = GraspVerne.outline
    grasp = GraspVerne.grasp

    def pad(self, state):
        return nn.functional.pad(state, (0, self.width - state.shape[1]))

    def video_side(self, frame, state, ins):
        if self.action_only:
            state = state[:, :2 * L.STATE]  # join()'s part only; pad() zeroes the extra inputs
        return super().video_side(frame, self.pad(state), ins)

    def velocity(self, kvs, x, tau, ins, state):
        return super().velocity(kvs, x, tau, ins, self.pad(state))


def grasp_input(offset, gate):
    # offset [B, 3] metres (hand frame), gate [B] bool -> [B, GRASP_IN]; zeros where the gate is off
    g = gate.float()[:, None]
    return torch.cat([offset / OFFSET_SCALE * g, g], 1)


def with_grasp(state, gi):
    # join()'s state [B, 2 · STATE] + the grasp input [B, GRASP_IN] -> [B, 2 · (STATE + GRASP_IN)]
    return torch.cat([state, gi, gi], 1)


def input_batch(d, rows, a_mean, a_std):
    # libero.demo_batch + the grasp input: the demo's own next close (d.p_*, spot='demo'), noised, gate = labelled
    frame, state, words, acts = L.demo_batch(d, rows, a_mean, a_std)
    has = d.p_has_t[rows]
    off = d.p_raw[rows, :3] + INPUT_NOISE * torch.randn_like(d.p_raw[rows, :3])
    return frame, with_grasp(state, grasp_input(off, has)), words, acts


def widen_init(init: dict, n_in: int = GRASP_IN, keep_outline: bool = False, keep_grasp: bool = False) -> dict:
    # a stage 1's weights -> GraspInputVerne's: the video state layer's new input columns zero; a component-style stage
    # 1's extra heads (outline8 unless keep_outline, grasp_out*, pos_seen) dropped
    drop = ('pos_seen.', 'grasp_out_release') + (() if keep_outline else ('outline8.',)) + \
        (() if keep_grasp else ('grasp_out',))
    w = {k: v for k, v in init.items() if not k.startswith(drop)}
    k = 'video_state.0.weight'
    w[k] = nn.functional.pad(w[k], (0, 2 * n_in))
    return w


def stage2_input_job(out: Path, init: Path, grasp_model: Path, steps: int = 20000, seed: int = 0, near: int = 16,
                     threshold: float = 0.5, position: float = 1.0, outline: float = 0.0) -> None:
    # libero.stage2 with GraspInputVerne and input_batch (no grasp loss: the grasp model is separate and frozen);
    # out/grasp_model.json names the grasp model the rollout feeds from and its gate threshold (rollout only: edit it to
    # score the same policy at another threshold). No in-run evals (eval_snapshots' collector
    # doesn't feed the grasp input): run with VERNE_EVAL=0, score with rollout.py after. position: the policy's own
    # pointing loss weight; outline: its own outline loss weight (2026-12-01: outline info only in the policy's
    # patches, init an outline-only stage 1 whose head is kept), logged as outline IoU every 1000 steps
    out.mkdir(parents=True, exist_ok=True)
    (out / 'grasp_model.json').write_text(json.dumps({'run': str(grasp_model), 'threshold': threshold}))
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'init': str(init), 'suite': L.SUITE,
            'position': position, 'outline': outline, 'readout': 'free', 'grasp_input': True,
            'grasp_model': str(grasp_model), 'near': near,
            'input_noise_m': INPUT_NOISE, 'offset_scale_m': OFFSET_SCALE, 'compile': L.COMPILE,
            'actions': 'option B: aiming hand poses relative to the chunk start + grip + progress', 'words': L.WORDS,
            'snapshot_every': L.SNAPSHOT_EVERY, 'full_every': L.FULL_EVERY,
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = L.load()
    event_labels(d, 'p', True, near)  # the demo's own next close, within `near` steps
    d.p_has_t = torch.tensor(d.p_has, device=d.state.device)
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out) from {len(d.tasks)} files; grasp input on '
          f'{int(d.p_has.sum())} rows', flush=True)

    def save_stats(a_mean, a_std):
        torch.save({'a_mean': a_mean.cpu(), 'a_std': a_std.cpu(), 's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()},
                   out / 'stats.pt')

    extra = extra_val = None
    if outline:
        outline_labels(d)
        extra = (lambda rng: outline_inputs(d, torch.tensor(rng.choice(d.o_rows, 64), device=d.state.device), rng),
                 lambda net, f, s_, ins, t: outline * outline_loss_of(net, f, s_, ins, t))

        def extra_val(net):
            v = outline_val(net, d, n=512)
            return v, (f'outline IoU top {v["outline_iou_top"]:.3f} wrist {v["outline_iou_wrist"]:.3f}  centre err '
                       f'{v["outline_err_top"]:.2f} / {v["outline_err_wrist"]:.2f}')
    run = L.stage2(d, widen_init(torch.load(init / 'weights.pt'), keep_outline=bool(outline)), steps, seed=seed,
                   ckpt=out / 'ckpt', position=position, on_stats=save_stats, readout='free',
                   make_net=lambda: GraspInputVerne(GRASP_IN, outline=bool(outline)), batch_fn=input_batch,
                   extra=extra, extra_val=extra_val)
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    print(f'done: {out}\n------ FINISHED ------', flush=True)


class GraspInput:
    # rollout side: the frozen grasp model -> the policy's state. Called once per chunk with join()'s state
    def __init__(self, grasp_run: Path, threshold: float = 0.5):
        self.threshold = threshold  # gate probability above which the grasp input is on
        st = torch.load(Path(grasp_run) / 'grasp_stats.pt')
        self.mean, self.std = st['g_mean'][:3].cuda(), st['g_std'][:3].cuda()
        self.outline = st.get('outline', False)
        self.net = GraspVerne(st['hidden'], False, st['dims'] + 1, st.get('seen', False), self.outline).cuda().eval()
        w = torch.load(Path(grasp_run) / 'weights.pt')
        self.net.load_state_dict({k: v for k, v in w.items() if not k.startswith('grasp_out_release')})
        self.last = None  # (offset metres [3], gate prob): for films / debugging

    @torch.no_grad()
    def __call__(self, frame, state, ins):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = self.net.grasp(frame, state, ins).float()
        off, p = out[:, :3] * self.std + self.mean, torch.sigmoid(out[:, 3])
        self.last = (off[0].cpu().numpy(), float(p[0]))
        return with_grasp(state, grasp_input(off, p > self.threshold))


# --- components as inputs (module docstring) -------------------------------------------------------------------------

COMP_POINTS = 12  # bowl, plate x top, wrist x [row, col, visible]
COMP_IN = COMP_POINTS + GRASP_IN
OUTLINE_IN = 256 + GRASP_IN  # bowl, plate x top, wrist x 64 patch probabilities


def point_part(pos, logit):
    # pos [B, 4] patches (top row, col, wrist row, col), visibility logits [B, 2] -> [B, 6] per camera [row, col in
    # [-1, 1], visible], zeros where not visible
    v = (logit > 0).float()
    rc = (pos.view(-1, 2, 2) / 4 - 1) * v[..., None]
    return torch.cat([rc, v[..., None]], -1).flatten(1)


def query_words(name: str, n: int, dev) -> torch.Tensor:
    # the pointing query for one object name ('bowl', 'plate'), as stage 1 asks it (not as a target)
    return L.words(torch.full((n,), L.NAMES.index(name), device=dev), torch.zeros(n, dtype=torch.bool, device=dev))


def no_point(state):
    # join()'s state with the point slots zeroed ([prev, point, now, point]: the plate query has no point)
    s = state.clone()
    n = L.STATE
    s[:, n - 3:n] = 0
    s[:, 2 * n - 3:] = 0
    return s


@torch.no_grad()
def component_outputs(net, frame, state, ins, outline: bool = False):
    # the frozen model's answers for one batch -> points [B, 12] (bowl, plate; outline=True: outlines [B, 256]), grasp
    # offset [B, 3] (std units of the model's labels), gate logit [B]. state: join()'s, with the start point; ins: the
    # task's words
    n, dev = len(frame), frame.device
    with torch.autocast('cuda', dtype=torch.bfloat16):
        g = net.grasp(frame, state, ins).float()
        if outline:
            bowl = torch.sigmoid(net.outline(frame, state, query_words('bowl', n, dev)).float()).flatten(1)
            plate = torch.sigmoid(net.outline(frame, no_point(state), query_words('plate', n, dev)).float()).flatten(1)
        else:
            bowl = point_part(*net.point_seen(frame, state, query_words('bowl', n, dev)))
            plate = point_part(*net.point_seen(frame, no_point(state), query_words('plate', n, dev)))
    return torch.cat([bowl, plate], 1), g[:, :3], g[:, 3]


@torch.no_grad()
def precompute_components(d, model_dir: Path, cache: Path):
    # every row's component outputs from the frozen model (as the rollout will see them) -> d.comp_pts [N, 12],
    # d.comp_gate [N] (logit); prints the model's pointing error / visibility accuracy / gate accuracy on training vs
    # held-out rows (it has seen the training rows: a gap means its training-row outputs are too good)
    st = torch.load(model_dir / 'grasp_stats.pt')
    outline = st.get('outline', False)
    if cache.exists():
        c = torch.load(cache)
    else:
        net = GraspVerne(st['hidden'], False, st['dims'] + 1, st.get('seen', False), outline).cuda().eval()
        net.load_state_dict(torch.load(model_dir / 'weights.pt'))
        pts, gate = [], []
        t0 = time.time()
        for i in range(0, len(d.val), 256):
            r = torch.arange(i, min(i + 256, len(d.val)), device=d.state.device)
            p, _, g = component_outputs(net, *grasp_inputs(d, r), outline=outline)
            pts.append(p.half().cpu() if outline else p.cpu())
            gate.append(g.cpu())
        c = {'pts': torch.cat(pts), 'gate': torch.cat(gate)}
        torch.save(c, cache)
        print(f'components precomputed for {len(d.val)} rows ({time.time() - t0:.0f} s)', flush=True)
    d.comp_pts, d.comp_gate = c['pts'].to(d.state.device), c['gate'].to(d.state.device)
    if outline:
        return outline_split_check(d)
    # train vs held-out: bowl / plate pointing error (patches, where seen) and visibility accuracy, gate accuracy
    lab = {'bowl': L.LABELS.index('bowl'), 'plate': L.LABELS.index('plate')}
    pts = d.comp_pts.view(-1, 2, 2, 3)  # [N, object, camera, (row, col, visible)]
    for split, m in (('train', ~d.val), ('held-out', d.val)):
        m = torch.tensor(m, device=d.state.device)
        line = []
        for o, (name, k) in enumerate(lab.items()):
            seen = d.seen[:, k] & m[:, None]  # [N, 2]
            pred_v = pts[:, o, :, 2] > 0.5
            acc = (pred_v == d.seen[:, k])[m].float().mean(0)
            both = seen & pred_v
            err = ((pts[:, o, :, :2] + 1) * 4 - d.centre[:, k]).norm(dim=-1)  # patches
            e = [float(err[:, c][both[:, c]].mean()) for c in range(2)]
            line.append(f'{name} err top {e[0]:.2f} wrist {e[1]:.2f} vis acc {float(acc[0]):.3f}/{float(acc[1]):.3f}')
        if hasattr(d, 'gate'):
            line.append(f'gate acc {float(((d.comp_gate > 0) == (d.gate > 0.5))[m].float().mean()):.3f}')
        print(f'components {split}: ' + '   '.join(line), flush=True)
    return d


def outline_split_check(d):
    # the precomputed outlines vs the masks, training vs held-out human rows: soft IoU per object and camera; gate accuracy
    outline_labels(d)
    o = d.comp_pts.view(-1, 2, 2, 64).float()  # [N, object, camera, 64]
    for split, rows in (('train', d.o_rows), ('held-out', d.o_val_rows)):
        r = torch.tensor(rows, device=d.state.device)
        line = []
        for k, name in enumerate(('bowl', 'plate')):
            t = d.mask8[r, L.LABELS.index(name)].float()  # [R, 2, 64]
            for c, cam in enumerate(('top', 'wrist')):
                shows = t[:, c].sum(1) > 0
                a, b = o[r, k, c][shows], t[shows, c]
                iou = (torch.minimum(a, b).sum(1) / torch.maximum(a, b).sum(1).clamp(min=1e-6)).mean()
                line.append(f'{name} {cam} IoU {float(iou):.3f}')
        if hasattr(d, 'gate'):
            line.append(f'gate acc {float(((d.comp_gate[r] > 0) == (d.gate[r] > 0.5)).float().mean()):.3f}')
        print(f'outline components {split}: ' + '   '.join(line), flush=True)
    return d


def component_batch(d, rows, a_mean, a_std, threshold: float = 0.3):
    # libero.demo_batch + the components input: the frozen model's precomputed points / visibility / gate, the demo's
    # own next close (noised) as the offset
    frame, state, words, acts = L.demo_batch(d, rows, a_mean, a_std)
    on = (torch.sigmoid(d.comp_gate[rows]) > threshold) & d.p_has_t[rows]
    off = d.p_raw[rows, :3] + INPUT_NOISE * torch.randn_like(d.p_raw[rows, :3])
    x = torch.cat([d.comp_pts[rows].float(), grasp_input(off, on)], 1)
    return frame, with_grasp(state, x), words, acts


def stage2_components_job(out: Path, init: Path, model: Path, steps: int = 20000, seed: int = 0,
                          threshold: float = 0.3, position: float = 1.0, outline: float = 0.0,
                          action_only: bool = False, grasp_aux: float = 0.0) -> None:
    # as stage2_input_job with COMP_IN inputs (module docstring: components as inputs); an outline model (its
    # grasp_stats.pt says outline) -> OUTLINE_IN inputs. position: the policy's own pointing loss weight (0: off).
    # init None: no stage 1, the policy's video side starts untrained (the components carry where things are).
    # outline: the policy's own outline loss weight (init an outline-only stage 1, its head kept; as stage2_input_job).
    # grasp_aux: the policy's own grasp loss weight (offset to the average spot near the close + gate, as the component
    # model's; init a stage 1 that has those heads, e.g. the outline component model itself, heads kept)
    out.mkdir(parents=True, exist_ok=True)
    is_outline = torch.load(Path(model) / 'grasp_stats.pt').get('outline', False)  # the MODEL's kind (not the loss weight)
    n_in = OUTLINE_IN if is_outline else COMP_IN
    kind = 'outline' if is_outline else 'components'
    (out / 'grasp_model.json').write_text(json.dumps({'run': str(model), 'threshold': threshold, 'kind': kind,
                                                      'action_only': action_only}))
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'init': str(init), 'suite': L.SUITE,
            'position': position, 'outline': outline, 'action_only': action_only, 'grasp_aux': grasp_aux,
            'readout': 'free',
            'component_inputs': n_in, 'kind': kind,
            'model': str(model),
            'threshold': threshold, 'input_noise_m': INPUT_NOISE, 'offset_scale_m': OFFSET_SCALE, 'compile': L.COMPILE,
            'actions': 'option B: aiming hand poses relative to the chunk start + grip + progress', 'words': L.WORDS,
            'snapshot_every': L.SNAPSHOT_EVERY, 'full_every': L.FULL_EVERY,
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = L.load()
    gate_labels(d, 16)
    event_labels(d, 'p', True, 0)  # the demo's own next close, every open row (the predicted gate decides when)
    d.p_has_t = torch.tensor(d.p_has, device=d.state.device)
    precompute_components(d, model, out / 'components.pt')

    def save_stats(a_mean, a_std):
        torch.save({'a_mean': a_mean.cpu(), 'a_std': a_std.cpu(), 's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()},
                   out / 'stats.pt')

    if init is None:
        torch.manual_seed(seed)
        w0 = GraspInputVerne(n_in, outline=bool(outline), action_only=action_only, grasp_head=bool(grasp_aux)).state_dict()
    else:
        w0 = widen_init(torch.load(init / 'weights.pt'), n_in, keep_outline=bool(outline), keep_grasp=bool(grasp_aux))
    extra = extra_val = None
    if outline or grasp_aux:  # the policy's own side losses: outline and / or grasp offset + gate
        if outline and not hasattr(d, 'o_rows'):
            outline_labels(d)
        if grasp_aux:
            grasp_labels(d, near=16, spot='mean', gate=True)  # d.g_* (average spot, human rows), d.gate
        dev = d.state.device
        pick = lambda rows, rng, n=64: torch.tensor(rng.choice(rows, n), device=dev)  # noqa: E731

        def extra_in(rng):
            oin = outline_inputs(d, pick(d.o_rows, rng), rng) if outline else None
            gin = grasp_batch(d, pick(d.g_rows, rng)) if grasp_aux else None
            tin = gate_batch(d, pick(d.gate_rows, rng)) if grasp_aux else None
            return oin, gin, tin

        def extra_loss(net, oin, gin, tin):
            total = 0
            if oin is not None:
                total = total + outline * outline_loss_of(net, *oin)
            if gin is not None:
                total = total + grasp_aux * (grasp_loss_of(net, *gin) + gate_loss_of(net, *tin))
            return total
        extra = (extra_in, extra_loss)

        def extra_val(net):
            v, parts = {}, []
            if outline:
                v |= outline_val(net, d, n=512)
                parts.append(f'outline IoU top {v["outline_iou_top"]:.3f} wrist {v["outline_iou_wrist"]:.3f}  centre err '
                             f'{v["outline_err_top"]:.2f} / {v["outline_err_wrist"]:.2f}')
            if grasp_aux:
                g = grasp_val(net, d, every=20)
                t = gate_val(net, d, every=20)
                v |= g | t
                parts.append(f'grasp 0-8: {g.get("near0_cm", float("nan")):.1f} cm  gate acc {t["gate_acc"]:.3f} '
                             f'recall {t["gate_recall"]:.3f}')
            return v, '   '.join(parts)
    run = L.stage2(d, w0, steps, seed=seed, ckpt=out / 'ckpt', extra=extra, extra_val=extra_val,
                   position=position, on_stats=save_stats, readout='free',
                   make_net=lambda: GraspInputVerne(n_in, outline=bool(outline), action_only=action_only,
                                                    grasp_head=bool(grasp_aux)),
                   batch_fn=lambda d_, r, m, s: component_batch(d_, r, m, s, threshold))
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    print(f'done: {out}\n------ FINISHED ------', flush=True)


class ComponentInput(GraspInput):
    # rollout side of the components policy: points + visibility (bowl, plate) + the grasp input, once per chunk
    @torch.no_grad()
    def __call__(self, frame, state, ins):
        pts, g, logit = component_outputs(self.net, frame, state, ins, outline=self.outline)
        # VERNE_COMPONENTS_OFF=bowl / plate / bowl,plate: those objects' points + visibility fed as zeros (input-off checks)
        w = pts.shape[1] // 2  # per object: 6 (points) or 128 (outlines)
        for name in filter(None, os.environ.get('VERNE_COMPONENTS_OFF', '').split(',')):
            k = ('bowl', 'plate').index(name)
            pts[:, w * k:w * k + w] = 0
        off, p = g * self.std + self.mean, torch.sigmoid(logit)
        self.last = (pts[0].cpu().numpy(), off[0].cpu().numpy(), float(p[0]))
        return with_grasp(state, torch.cat([pts, grasp_input(off, p > self.threshold)], 1))


# --- outline-only stage 1 for the POLICY (2026-12-01): no pointing anywhere ----------------------------------------


def outline_stage1_job(out: Path, steps: int = 5000, seed: int = 0, B: int = 64, lr: float = 3e-4) -> None:
    # the policy's stage 1 with the outline loss only (in place of libero.stage1's point loss): the video side learns
    # to draw the asked object's 8 x 8 outline per camera (human rows with masks). -> out/weights.pt, log.json; init
    # for stage2_components_job (widen_init drops the outline head). Pair with position=0 in stage 2.
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'outline_only': True, 'suite': L.SUITE,
            'compile': L.COMPILE, 'words': L.WORDS, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = outline_labels(L.load())
    print(f'{len(d.val)} rows; outline-labelled {len(d.o_rows)} train, {len(d.o_val_rows)} held out', flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GraspVerne(0, False, 4, False, True).to(d.state.device)
    opt = L.optimizer(net, lr)
    start, log = lr_mod.resume(out / 'ckpt', steps, net, opt, rng)
    terms = L.compiled(lambda net, pin: outline_loss_of(net, *pin))
    t_last = time.time()
    for step in range(start, steps + 1):
        lr_mod.checkpoint(out / 'ckpt', step, steps, 1000, net, opt, step, rng, log)
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        rows = torch.tensor(rng.choice(d.o_rows, B), device=d.state.device)
        lo = terms(net, outline_inputs(d, rows, rng))
        opt.zero_grad()
        lo.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % 500 == 0:
            v = outline_val(net, d)
            log.append({'step': step, 'outline': lo.item()} | v)
            print(f'step {step:5d}  outline {lo.item():.4f}   IoU top {v["outline_iou_top"]:.3f} wrist '
                  f'{v["outline_iou_wrist"]:.3f}  centre err {v["outline_err_top"]:.2f} / {v["outline_err_wrist"]:.2f}'
                  f'   ({time.time() - t_last:.0f} s)', flush=True)
            t_last = time.time()
    (out / 'log.json').write_text(json.dumps(log))
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / 'weights.pt')
    print(f'done: {out}\n------ FINISHED ------', flush=True)
