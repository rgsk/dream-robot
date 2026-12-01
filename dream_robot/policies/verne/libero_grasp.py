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
"""

import json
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
    def __init__(self, hidden: int = 0, release: bool = False, n_out: int = 4):
        # n_out: the label numbers (4: offset + steps; 3: spot='mean') + 1 with the gate
        super().__init__(n_words=len(L.WORDS), state_dim=L.STATE, frames='pixels')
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


def stage1(d, steps: int, B: int = 64, gB: int = 64, lr: float = 3e-4, seed: int = 0, ckpt=None,
           hidden: int = 0, release: bool = False) -> dict:
    # libero.stage1 (free readout) + the grasp loss on gB labelled demo rows a step (+ the gate loss on gB training
    # rows, when grasp_labels made d.gate)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = d.state.device
    train_rows = np.flatnonzero(~d.val & d.seen.any((1, 2)).cpu().numpy())
    gate = hasattr(d, 'gate')
    net = GraspVerne(hidden, release, d.g_dims + gate).to(dev)
    opt = L.optimizer(net, lr)
    start, log = lr_mod.resume(ckpt, steps, net, opt, rng)
    t_last = time.time()

    def step_terms(net, pin, gin, rin, tin):  # one compiled graph with VERNE_COMPILE=1 (libero.py)
        lr_ = release_loss_of(net, *rin) if rin is not None else None
        lt = gate_loss_of(net, *tin) if tin is not None else None
        return L.position_loss_of(net, *pin, 'free'), grasp_loss_of(net, *gin), lr_, lt

    terms = L.compiled(step_terms)
    for step in range(start, steps + 1):
        lr_mod.checkpoint(ckpt, step, steps, 1000, net, opt, step, rng, log)
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        rows = torch.tensor(rng.choice(train_rows, B), device=dev)
        names, as_target = L.queries(d, rows, rng)
        rin = release_batch(d, torch.tensor(rng.choice(d.r_rows, gB), device=dev)) if release else None
        tin = gate_batch(d, torch.tensor(rng.choice(d.gate_rows, gB), device=dev)) if gate else None
        lp, lg, lr_, lt = terms(net, L.position_inputs(d, rows, names, as_target),
                                grasp_batch(d, torch.tensor(rng.choice(d.g_rows, gB), device=dev)), rin, tin)
        opt.zero_grad()
        (lp + lg + (lr_ if lr_ is not None else 0) + (lt if lt is not None else 0)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % 500 == 0:
            v = L.val_numbers(net, d, readout='free')
            g = grasp_val(net, d)
            r = grasp_val(net, d, k='r') if release else {}
            t = gate_val(net, d) if gate else {}
            log.append({'step': step, 'position': lp.item(), 'grasp': lg.item()} | v | g
                       | {f'release_{a}': b for a, b in r.items()} | t)
            rel = f'   {show(r, "release")}' if release else ''
            if gate:
                rel += f'   gate {lt.item():.3f} acc {t["gate_acc"]:.3f} recall {t["gate_recall"]:.3f} precision {t["gate_precision"]:.3f}'
            print(f'step {step:5d}  position {lp.item():.4f} grasp {lg.item():.4f}   pointing err {v["err"]:.2f} '
                  f'right {v["right"]:.3f}   {show(g)}{rel}   ({time.time() - t_last:.0f} s)', flush=True)
            t_last = time.time()
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


def stage1_job(out: Path, steps: int = 5000, seed: int = 0, near: int = 0, hidden: int = 0, source: str = 'all',
               release: bool = False, spot: str = 'demo', gate: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'readout': 'free', 'grasp': 'free',
            'near': near, 'hidden': hidden, 'source': source, 'release': release, 'spot': spot, 'gate': gate, 'compile': L.COMPILE,
            'suite': L.SUITE, 'words': L.WORDS, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = grasp_labels(L.load(), near, source, release, spot, gate)
    # what a rollout needs to use this net as a grasp model (GraspInput)
    torch.save({'g_mean': d.g_mean.cpu(), 'g_std': d.g_std.cpu(), 'dims': d.g_dims, 'gate': gate, 'hidden': hidden,
                's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()}, out / 'grasp_stats.pt')
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out); grasp-labelled {len(d.g_rows)} train, '
          f'{len(d.g_val_rows)} held out; label mean {d.g_mean.tolist()} std {d.g_std.tolist()}', flush=True)
    if release:
        print(f'release-labelled {len(d.r_rows)} train, {len(d.r_val_rows)} held out', flush=True)
    run = stage1(d, steps, seed=seed, ckpt=out / 'ckpt', hidden=hidden, release=release)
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
    def __init__(self):
        super().__init__(n_words=len(L.WORDS), state_dim=L.STATE + GRASP_IN, frames='pixels')
        self.width = 2 * (L.STATE + GRASP_IN)

    def pad(self, state):
        return nn.functional.pad(state, (0, self.width - state.shape[1]))

    def video_side(self, frame, state, ins):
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


def widen_init(init: dict) -> dict:
    # a point-only stage 1's weights -> GraspInputVerne's: the video state layer's new input columns zero
    w = dict(init)
    k = 'video_state.0.weight'
    w[k] = nn.functional.pad(w[k], (0, 2 * GRASP_IN))
    return w


def stage2_input_job(out: Path, init: Path, grasp_model: Path, steps: int = 20000, seed: int = 0, near: int = 16,
                     threshold: float = 0.5) -> None:
    # libero.stage2 with GraspInputVerne and input_batch (no grasp loss: the grasp model is separate and frozen);
    # out/grasp_model.json names the grasp model the rollout feeds from and its gate threshold (rollout only: edit it to
    # score the same policy at another threshold). No in-run evals (eval_snapshots' collector
    # doesn't feed the grasp input): run with VERNE_EVAL=0, score with rollout.py after
    out.mkdir(parents=True, exist_ok=True)
    (out / 'grasp_model.json').write_text(json.dumps({'run': str(grasp_model), 'threshold': threshold}))
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'init': str(init), 'suite': L.SUITE,
            'position': 1.0, 'readout': 'free', 'grasp_input': True, 'grasp_model': str(grasp_model), 'near': near,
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

    run = L.stage2(d, widen_init(torch.load(init / 'weights.pt')), steps, seed=seed, ckpt=out / 'ckpt',
                   on_stats=save_stats, readout='free', make_net=GraspInputVerne, batch_fn=input_batch)
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    print(f'done: {out}\n------ FINISHED ------', flush=True)


class GraspInput:
    # rollout side: the frozen grasp model -> the policy's state. Called once per chunk with join()'s state
    def __init__(self, grasp_run: Path, threshold: float = 0.5):
        self.threshold = threshold  # gate probability above which the grasp input is on
        st = torch.load(Path(grasp_run) / 'grasp_stats.pt')
        self.mean, self.std = st['g_mean'][:3].cuda(), st['g_std'][:3].cuda()
        self.net = GraspVerne(st['hidden'], False, st['dims'] + 1).cuda().eval()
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
