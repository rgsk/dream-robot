"""RoboCasa365 for Verne (2026-11-23): the demos from data/robocasa365/npz (experiments/robocasa/scripts/to_npz.py),
the model variant that reads 6 images and points as marks, and stage 1: follow a point.

**Input.** The current left, right and wrist images and the episode's FIRST left, right and wrist images (held all
episode: the simplest memory, and what the points are drawn on, so a point never goes stale), 128 px each, 16 px
patches: 6 x 64 = 384 tokens. RoPE places: (frame 0 current / 1 first, row, column), the three cameras side by
side (columns 0-23). State: 7 joints + 2 fingers, [previous, now].

**Points are marks.** A point (row, col) on a first-frame image adds a learned vector (slot A: what to pick, slot
B: where to put) to the patches under it, split bilinearly over the 4 nearest patch centres. An item gets a point
in every first-frame camera where it is visible (segmentation, to_npz 'vis'), held all episode; none where it is
hidden. No jitter (2026-11-23: the pointer is trained on the same labels; the eval checks shifted points instead).

**Stage 1.** One item per example (obj, place, cab, distr_counter, distr_cab), its first-frame points (each kept
with P_KEEP, at least one), a random slot -> the item's centre in each CURRENT camera, in patches of its 8 x 8
grid; free readout (one linear layer per camera on its 64 current tokens). Loss: squared distance, cameras where
the centre is outside the image skipped (hidden but in the image still counts: the policy keeps track of what the
arm covers). Distractors make the point, not the layout, pick the item (LIBERO's 'other bowl').
"""

import os
import time
from pathlib import Path
from types import SimpleNamespace as namespace

import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn

from . import lr as lr_mod
from .model import D_VIDEO, LAYERS, PX, ROPE_PARTS, Verne, rope_angles

REPO = Path(__file__).resolve().parents[3]
NPZ = REPO / 'data/robocasa365/npz'
DATASETS = (NPZ / 'PickPlaceCounterToCabinet_pretrain_human.npz',)
# + noisy replays of the human demos (2026-12-01, experiments/robocasa/scripts/noisy_replays.py; LIBERO's 63 -> 79)
NOISY = DATASETS + (NPZ / 'PickPlaceCounterToCabinet_pretrain_noisy.npz',)
# the target split, 25 demos per kitchen (10 kitchens) + the eval's 5 (held out): LIBERO's density (2026-12-01)
TARGET25 = (NPZ / 'PickPlaceCounterToCabinet_target_human25.npz',)
# the narrowed scene (2026-12-02): 100 scripted-expert demos, apple, kitchen layout 1 style 1, cab_3, bare
EXPERT_APPLE = (NPZ / 'expert_apple_L1S1_cab3.npz',)
DROP = {('PickPlaceCounterToCabinet', 79)}  # 2026-11-23: the only demo whose base drives (picks from the side)
VERBS = ('put',)
WORDS = VERBS
STATE = 9  # 7 joints + 2 fingers
CAMS = ('left', 'right', 'wrist')
IMAGES = 6  # current left, right, wrist, then first left, right, wrist
GRID = 8  # patches per side of one 128 px image
ITEMS = ('obj', 'place', 'cab', 'distr_counter', 'distr_cab')
PAIRED = {'place': 'cab', 'cab': 'place'}  # a few cm apart on the same shelf: not each other's rival in 'right'
P_KEEP = 0.7  # stage 1: each visible first-frame point kept with this chance (at least one)
VAL_DEMOS = 5  # of each dataset: the first demos held out


def kitchen_angles() -> Tensor:
    # [IMAGES · 64, HEAD_DIM / 2]: token (image i, row r, col c) -> places (frame: 0 current / 1 first, r, camera·8 + c)
    i, r, c = torch.meshgrid(torch.arange(IMAGES), torch.arange(GRID), torch.arange(GRID), indexing='ij')
    places = ((i // 3).flatten(), r.flatten(), ((i % 3) * GRID + c).flatten())
    return torch.cat([rope_angles(d, pl) for d, pl in zip(ROPE_PARTS, places)], 1)


class VerneKitchen(Verne):
    # Verne with the kitchen's video side: 6 images, point marks (2 slots), free readout per current camera. The
    # action side (velocity, loss, sample) is Verne's, on this video side's keys and values
    def __init__(self, n_words: int = len(WORDS), state_dim: int = STATE):
        super().__init__(n_words=n_words, state_dim=state_dim, frames='pixels')
        self.register_buffer('kitchen_angles', kitchen_angles(), persistent=False)
        self.marks = nn.Parameter(0.02 * torch.randn(2, D_VIDEO))  # slot A (pick), slot B (put)
        self.pos_cams = nn.ModuleList([nn.Linear(GRID * GRID * D_VIDEO, 2) for _ in CAMS])

    def kitchen_side(self, images: Tensor, marks: Tensor, state: Tensor, ins: Tensor):
        # images [B, 6, 3, 128, 128] in [-1, 1], marks [B, 2, 384] (weight per slot per token), state [B, 2·STATE],
        # ins [B, n_words] -> each layer's keys / values, and the tokens entering the last layer [B, 384, D_VIDEO]
        x = self.pixel_in(rearrange(images, 'b i c (h p) (w q) -> b (i h w) (p q c)', p=PX, q=PX))
        x = x + torch.einsum('bks,kd->bsd', marks.to(x.dtype), self.marks.to(x.dtype))
        rows, rmask = self.rows(ins, state)
        kvs = []
        for i, block in enumerate(self.video):
            q, k, v = block.qkv_of(x, self.kitchen_angles)
            kvs.append((k, v))
            if i < LAYERS - 1:
                x = block.finish(x, q, k, v, rows, rmask)
        return kvs, x

    def rows(self, ins, state):
        from .model import rows_of

        return rows_of(self.video_words, self.video_state, ins, state)

    def see_kitchen(self, images, marks, state, ins):
        return self.kitchen_side(images, marks, state, ins)[0]

    def locate(self, images, marks, state, ins) -> Tensor:
        # the marked item's centre in each current camera [B, 3, 2] (row, col in patches)
        x = self.kitchen_side(images, marks, state, ins)[1]
        cur = x[:, : 3 * GRID * GRID].unflatten(1, (3, GRID * GRID))
        return torch.stack([self.pos_cams[c](cur[:, c].flatten(1)).float() for c in range(3)], 1)


# --- data ------------------------------------------------------------------------------------------------------------


def load(dev: str = 'cuda', limit: int | None = None, datasets: tuple = DATASETS) -> namespace:
    # the datasets -> one table: images [N, 3 cams, 3, 128, 128] uint8 (CPU), state [N, 9], prev / first [N] (row one
    # step back / the demo's first row), centre [N, ITEMS, 3, 2] patches, seen / vis [N, ITEMS, 3], episode, task,
    # val [N] (first VAL_DEMOS demos of each dataset; none of a _noisy one: its replays are of training demos only).
    # limit: demos per dataset (a quick check)
    parts = []
    for path in datasets:
        z = np.load(path)
        task = str(z['task'])
        ep = z['episode']
        demos = [e for e in np.unique(ep) if (task, int(e)) not in DROP][:limit]
        keep = np.isin(ep, demos)
        names = [str(n) for n in z['names']]
        cols = [names.index(n) for n in ITEMS]
        imgs = np.stack([z[c][keep] for c in CAMS], 1).transpose(0, 1, 4, 2, 3)  # [n, 3, 3, 128, 128]
        parts.append(dict(images=imgs, state=np.concatenate([z['joints'][keep], z['gripper'][keep]], 1),
                          centre=z['pix'][keep][:, cols] / 16, seen=z['seen'][keep][:, cols],
                          vis=z['vis'][keep][:, cols], episode=ep[keep], task=np.full(keep.sum(), len(parts)),
                          val=np.isin(ep[keep], demos[:VAL_DEMOS]) & (not path.stem.endswith('_noisy'))))
        for k in ('hand_pos', 'hand_rot', 'goal_pos', 'goal_rot'):
            parts[-1][k] = z[k][keep]
        parts[-1]['grip'] = z['action'][keep][:, 6]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    start = np.r_[True, (np.diff(cat['episode']) != 0) | (np.diff(cat['task']) != 0)]
    idx = np.arange(len(start))
    prev = idx - 1
    prev[start] = idx[start]
    first = np.maximum.accumulate(np.where(start, idx, 0))
    end = np.flatnonzero(np.r_[start[1:], True])
    last = end[np.searchsorted(end, idx)]
    state = torch.tensor(cat['state'], device=dev, dtype=torch.float32)
    tr = torch.tensor(~cat['val'], device=dev)
    t = lambda x: torch.tensor(x, device=dev, dtype=torch.float32)  # noqa: E731
    return namespace(
        images=torch.from_numpy(cat['images']), state=state, prev=torch.tensor(prev, device=dev),
        first=torch.tensor(first, device=dev), last=torch.tensor(last, device=dev),
        centre=torch.tensor(np.nan_to_num(cat['centre']), device=dev, dtype=torch.float32),
        seen=torch.tensor(cat['seen'], device=dev), vis=torch.tensor(cat['vis'], device=dev),
        episode=cat['episode'], task=cat['task'], val=cat['val'],
        hand_pos=t(cat['hand_pos']), hand_rot=t(cat['hand_rot']), goal_pos=t(cat['goal_pos']),
        goal_rot=t(cat['goal_rot']), grip=t(cat['grip']),
        progress=t((idx - first) / np.maximum(last - first, 1)),
        s_mean=state[tr].mean(0), s_std=state[tr].std(0).clamp(min=1e-6),
    )


def images(d: namespace, rows: Tensor) -> Tensor:
    # [B, 6, 3, 128, 128] in [-1, 1]: the row's 3 cameras, then its demo's first 3
    r = rows.cpu()
    both = torch.cat([d.images[r], d.images[d.first[rows].cpu()]], 1)
    return both.to(rows.device, non_blocking=True).float() / 127.5 - 1


def states(d: namespace, rows: Tensor) -> Tensor:
    return torch.cat([(d.state[d.prev[rows]] - d.s_mean) / d.s_std, (d.state[rows] - d.s_mean) / d.s_std], 1)


def marks(points: Tensor, given: Tensor, slot: Tensor) -> Tensor:
    # points [B, 3, 2] (row, col in patches, on the FIRST frame's left / right / wrist), given [B, 3] bool, slot [B]
    # (0 A, 1 B) -> [B, 2, 384]: bilinear weights over the 4 patch centres nearest each given point, in that
    # first-frame image's tokens (images 3-5), in the slot's row
    B = len(points)
    out = torch.zeros(B, 2, IMAGES * GRID * GRID, device=points.device)
    p = points - 0.5  # patch-centre coordinates (centre of patch k at k + 0.5)
    lo = p.floor()
    f = p - lo
    for dr in (0, 1):
        for dc in (0, 1):
            w = (f[..., 0] if dr else 1 - f[..., 0]) * (f[..., 1] if dc else 1 - f[..., 1])  # [B, 3]
            r = (lo[..., 0] + dr).clamp(0, GRID - 1).long()
            c = (lo[..., 1] + dc).clamp(0, GRID - 1).long()
            tok = (3 + torch.arange(3, device=points.device)) * GRID * GRID + r * GRID + c  # [B, 3]
            out[torch.arange(B)[:, None].expand(B, 3), slot[:, None].expand(B, 3), tok] += w * given
    return out


def queries(d: namespace, rows: Tensor, rng: np.random.Generator, keep: float = P_KEEP):
    # per row: an item visible in some first-frame camera and in the image of some current one; its first-frame
    # points (each visible one kept with `keep`, at least one), a random slot -> item [B], marks [B, 2, 384]
    f = d.first[rows]
    vis0 = d.vis[f]  # [B, ITEMS, 3]
    ok = vis0.any(2) & d.seen[rows].any(2)
    score = torch.tensor(rng.random(ok.shape), device=rows.device) * ok
    item = score.argmax(1)
    b = torch.arange(len(rows), device=rows.device)
    given = vis0[b, item] & torch.tensor(rng.random((len(rows), 3)) < keep, device=rows.device)
    none = ~given.any(1)
    if none.any():  # keep one visible point
        pick = (vis0[b, item].float() * torch.tensor(rng.random((len(rows), 3)), device=rows.device)).argmax(1)
        given[none, pick[none]] = True
    slot = torch.tensor(rng.integers(0, 2, len(rows)), device=rows.device)
    return item, marks(d.centre[f, item], given, slot)


def position_inputs(d: namespace, rows: Tensor, rng: np.random.Generator) -> tuple:
    # one pointing batch, gathered (outside any compiled step): images, marks, state, words, target [B, 3, 2], seen [B, 3]
    item, m = queries(d, rows, rng)
    ins = torch.zeros(len(rows), len(WORDS), device=rows.device)
    return images(d, rows), m, states(d, rows), ins, d.centre[rows, item], d.seen[rows, item].float()


def position_loss_of(net: VerneKitchen, imgs, m, state, ins, target, s) -> Tensor:
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = net.locate(imgs, m, state, ins)
    per_cam = ((pred - target) ** 2).sum(-1)
    return (per_cam * s).sum() / s.sum().clamp(min=1)


def position_loss(net: VerneKitchen, d: namespace, rows: Tensor, rng: np.random.Generator) -> Tensor:
    return position_loss_of(net, *position_inputs(d, rows, rng))


@torch.no_grad()
def val_numbers(net: VerneKitchen, d: namespace, every: int = 10) -> dict:
    # held-out rows (every `every`-th) x every item visible in a first-frame camera, ALL its visible points given,
    # slot A: per (item, camera) the error (patches) where the item is in the image, and 'right' = the prediction is
    # nearer that item than any other item in the image (its PAIRED partner excepted)
    net.eval()
    rows_all = torch.tensor(np.flatnonzero(d.val)[::every], device=d.state.device)
    out, tot, blind = {}, {'err': [], 'right': []}, {'err': [], 'right': []}
    for j, name in enumerate(ITEMS):
        r = rows_all[d.vis[d.first[rows_all], j].any(1) & d.seen[rows_all, j].any(1)]
        if not len(r):
            continue
        errs, rights, saw = [[] for _ in CAMS], [[] for _ in CAMS], [[] for _ in CAMS]
        rivals = [k for k, n in enumerate(ITEMS) if n != PAIRED.get(name)]
        for i in range(0, len(r), 128):
            b = r[i : i + 128]
            m = marks(d.centre[d.first[b], j], d.vis[d.first[b], j], torch.zeros(len(b), dtype=torch.long,
                                                                                 device=b.device))
            ins = torch.zeros(len(b), len(WORDS), device=b.device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = net.locate(images(d, b), m, states(d, b), ins)  # [b, 3, 2]
            dist = (pred[:, None] - d.centre[b][:, rivals]).norm(dim=-1)  # [b, rivals, 3]
            dist = torch.where(d.seen[b][:, rivals], dist, torch.inf)
            own = rivals.index(j)
            for c in range(3):
                ok = d.seen[b, j, c]
                errs[c].append(dist[ok, own, c])
                rights[c].append((dist[ok, :, c].argmin(1) == own).float())
                saw[c].append(d.vis[d.first[b], j, c][ok])  # this camera saw the item at the first frame
        # main numbers: cameras that saw the item at the first frame; 'blind' = the rest (a wall hid it from the start)
        for c, cam in enumerate(CAMS):
            e, rt, s = torch.cat(errs[c]), torch.cat(rights[c]), torch.cat(saw[c])
            if s.any():
                out[f'err_{name}_{cam}'], out[f'right_{name}_{cam}'] = e[s].mean().item(), rt[s].mean().item()
                tot['err'].append(e[s])
                tot['right'].append(rt[s])
            if (~s).any():
                blind['err'].append(e[~s])
                blind['right'].append(rt[~s])
    out['err'] = torch.cat(tot['err']).mean().item()
    out['right'] = torch.cat(tot['right']).mean().item()
    if blind['err']:
        e = torch.cat(blind['err'])
        out['err_blind'], out['right_blind'], out['n_blind'] = e.mean().item(), torch.cat(blind['right']).mean().item(), len(e)
    net.train()
    return out


def stage1(d: namespace, steps: int, B: int = 32, lr: float = 3e-4, seed: int = 0, ckpt: Path | None = None,
           every: int = 500) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = d.state.device
    train_rows = np.flatnonzero(~d.val)
    net = VerneKitchen().to(dev)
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
            per = '  '.join(f'{n} ' + '/'.join(f'{v.get(f"err_{n}_{c}", float("nan")):.2f}' for c in CAMS)
                            for n in ITEMS)
            print(f'step {step:5d}  train {loss.item():.4f}  val err {v["err"]:.2f} right {v["right"]:.3f}  '
                  f'[err L/R/W: {per}]  blind: err {v.get("err_blind", float("nan")):.2f} right '
                  f'{v.get("right_blind", float("nan")):.3f} (n {v.get("n_blind", 0)})', flush=True)
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


@torch.no_grad()
def picture(net: VerneKitchen, d: namespace, n: int = 6) -> np.ndarray:
    # held-out rows (mid-demo, n demos): per row two strips, first frame (with the given points as squares) and the
    # current frame (target thin cross, prediction thick), 3 cameras each; item obj (red) and place (green), 2x size
    from PIL import Image, ImageDraw

    net.eval()
    colours = {'obj': (255, 0, 0), 'place': (0, 200, 0)}
    eps = np.unique(d.episode[d.val])[:n]
    tiles = []
    for e in eps:
        ids = np.flatnonzero(d.val & (d.episode == e))
        row = int(ids[len(ids) // 2])
        r = torch.tensor([row], device=d.state.device)
        im = images(d, r)[0]  # [6, 3, 128, 128]
        strips = [((im[k] + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy() for k in range(6)]
        first = Image.fromarray(np.concatenate(strips[3:], 1)).resize((768, 256), Image.NEAREST)
        cur = Image.fromarray(np.concatenate(strips[:3], 1)).resize((768, 256), Image.NEAREST)
        df, dc = ImageDraw.Draw(first), ImageDraw.Draw(cur)
        for name, col in colours.items():
            j = ITEMS.index(name)
            f = d.first[r]
            given = d.vis[f, j][0]
            if not given.any():
                continue
            m = marks(d.centre[f, j], d.vis[f, j], torch.zeros(1, dtype=torch.long, device=r.device))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = net.locate(images(d, r), m, states(d, r), torch.zeros(1, len(WORDS), device=r.device))[0]
            for c in range(3):
                if given[c]:
                    y, x = (d.centre[f, j, c][0] * 32).tolist()
                    df.rectangle([x + 256 * c - 5, y - 5, x + 256 * c + 5, y + 5], outline=col, width=3)
                if d.seen[row, j, c]:
                    for (yy, xx), wd in (((d.centre[row, j, c] * 32).tolist(), 1), ((pred[c] * 32).tolist(), 4)):
                        xx += 256 * c
                        dc.line([xx - 9, yy, xx + 9, yy], fill=col, width=wd)
                        dc.line([xx, yy - 9, xx, yy + 9], fill=col, width=wd)
        tiles.append(np.concatenate([np.array(first), np.array(cur)], 0))
    net.train()
    return np.concatenate(tiles, 0)


def stage1_job(out: Path, steps: int = 5000, seed: int = 0, limit: int | None = None, every: int = 500,
               datasets: tuple = DATASETS) -> None:
    import json
    import time

    import imageio.v3 as iio

    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'datasets': [str(p) for p in datasets],
            'items': ITEMS, 'p_keep': P_KEEP, 'limit': limit, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = load(limit=limit, datasets=datasets)
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out), {len(np.unique(d.episode))} demos', flush=True)
    if (out / 'weights.pt').exists():
        weights = torch.load(out / 'weights.pt')
    else:
        run = stage1(d, steps, seed=seed, ckpt=out / 'ckpt', every=every)
        weights = run['weights']
        (out / 'log.json').write_text(json.dumps(run['log']))
        torch.save(weights, out / 'weights.pt')
    net = VerneKitchen().cuda()
    net.load_state_dict(weights)
    iio.imwrite(out / 'position.png', picture(net, d))
    print(f'done: {out}\n------ FINISHED ------', flush=True)


# --- stage 2: put (verb word + obj point in slot A + place point in slot B -> option-B aim chunks) ------------------
#
# Every visible first-frame point of the object (slot A) and of the place (slot B), always (2026-11-23: the eval gives
# all of them too). Actions = LIBERO's option B: the next CHUNK steps' aim poses relative to the hand at the chunk
# start (9), the gripper command, progress. Loss = flow matching on the actions + stage 1's position loss (weight 1).

from . import hand as hand_mod  # noqa: E402
from .data import ACTION, CHUNK  # noqa: E402

SNAPSHOT_EVERY = int(os.environ.get('VERNE_SNAPSHOT_EVERY', 5000))
# VERNE_COMPILE=1 (2026-12-01, as libero.py): stage 2's step (action + position loss) compiled, replayed as a CUDA
# graph; fused AdamW; the batch gathering stays outside the graph
COMPILE = os.environ.get('VERNE_COMPILE', '0') == '1'
FULL_EVERY = 5000
EVAL_PY = REPO / 'envs/robocasa/.venv/bin/python'
EVAL_SCRIPT = REPO / 'experiments/robocasa/scripts/eval_snapshots.py'


def task_marks(centre_first: Tensor, vis_first: Tensor) -> Tensor:
    # the put task's marks: centre_first [B, ITEMS, 3, 2], vis_first [B, ITEMS, 3] -> [B, 2, 384]: obj in slot A,
    # place in slot B, every visible camera
    B, dev = len(centre_first), centre_first.device
    zero, one = torch.zeros(B, dtype=torch.long, device=dev), torch.ones(B, dtype=torch.long, device=dev)
    o, p = ITEMS.index('obj'), ITEMS.index('place')
    return marks(centre_first[:, o], vis_first[:, o], zero) + marks(centre_first[:, p], vis_first[:, p], one)


def chunk_targets(d: namespace, now: Tensor) -> Tensor:
    rows = torch.minimum(now[:, None] + torch.arange(CHUNK, device=now.device), d.last[now][:, None])
    rel = hand_mod.relative_t(d.hand_pos[now][:, None], d.hand_rot[now][:, None], d.goal_pos[rows], d.goal_rot[rows])
    return torch.cat([rel, d.grip[rows][..., None], d.progress[rows][..., None]], -1)


def action_stats(d: namespace, every: int = 5) -> tuple[Tensor, Tensor]:
    rows = torch.tensor(np.flatnonzero(~d.val)[::every], device=d.state.device)
    raw = torch.cat([chunk_targets(d, rows[i : i + 4096]) for i in range(0, len(rows), 4096)])
    return raw.mean((0, 1)), raw.std((0, 1)).clamp(min=1e-6)


def demo_batch(d: namespace, rows: Tensor, a_mean: Tensor, a_std: Tensor):
    f = d.first[rows]
    ins = torch.ones(len(rows), len(WORDS), device=rows.device)  # 'put'
    return (images(d, rows), task_marks(d.centre[f], d.vis[f]), states(d, rows), ins,
            (chunk_targets(d, rows) - a_mean) / a_std)


def action_loss(net: VerneKitchen, imgs, m, state, ins, acts) -> Tensor:
    import torch.nn.functional as F

    noise = torch.randn_like(acts)
    tau = torch.rand(len(acts), device=acts.device)
    x = (1 - tau[:, None, None]) * noise + tau[:, None, None] * acts
    return F.mse_loss(net.velocity(net.see_kitchen(imgs, m, state, ins), x, tau, ins, state), acts - noise)


def launch_eval(run_dir: Path, weights: Path):
    # a short eval of a snapshot in the RoboCasa venv, in the background -> run_dir/evals.log
    import subprocess

    if os.environ.get('VERNE_EVAL', '1') == '0' or not EVAL_PY.exists():
        return None
    env = {**os.environ, 'MUJOCO_GL': 'egl', 'PYTHONUNBUFFERED': '1'}
    return subprocess.Popen([str(EVAL_PY), str(EVAL_SCRIPT), str(run_dir), '--file', str(weights)], env=env,
                            stdout=subprocess.DEVNULL, stderr=open(run_dir / 'evals.err', 'a'),
                            start_new_session=True)


def echo_evals(run_dir: Path, seen: list) -> None:
    log = run_dir / 'evals.log'
    if log.exists():
        for line in log.read_text().splitlines()[len(seen):]:
            print(f'eval  {line}', flush=True)
            seen.append(line)


def stage2(d: namespace, init: dict, steps: int, B: int = 32, pB: int = 32, position: float = 1.0, lr: float = 3e-4,
           seed: int = 0, ckpt: Path | None = None, on_stats=None, every: int = 1000) -> dict:
    torch.manual_seed(seed)
    rng, val_rng = np.random.default_rng(seed), np.random.default_rng(1000 + seed)
    dev = d.state.device
    net = VerneKitchen().to(dev)
    fresh = ('action', 'time_in', 'time_out')
    missing, unexpected = net.load_state_dict({k: v for k, v in init.items() if not k.startswith(fresh)}, strict=False)
    assert not unexpected and all(k.startswith(fresh) for k in missing), (missing, unexpected)
    a_mean, a_std = action_stats(d)
    if on_stats is not None:
        on_stats(a_mean, a_std)
    train_rows, val_rows = np.flatnonzero(~d.val), np.flatnonzero(d.val)
    val = [demo_batch(d, torch.tensor(val_rng.choice(val_rows, 32), device=dev), a_mean, a_std) for _ in range(4)]
    opt = torch.optim.AdamW(net.parameters(), lr=lr, fused=COMPILE)
    start, log = lr_mod.resume(ckpt, steps, net, opt, rng)
    eval_seen = []

    def step_terms(net, batch, pin):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            la = action_loss(net, *batch)
        return la, position_loss_of(net, *pin)

    terms = torch.compile(step_terms, mode='reduce-overhead') if COMPILE else step_terms
    t_last = time.time()
    for step in range(start, steps + 1):
        lr_mod.checkpoint(ckpt, step, steps, FULL_EVERY, net, opt, step, rng, log)
        if ckpt is not None and 0 < step < steps and step % SNAPSHOT_EVERY == 0:
            ckpt.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ckpt / f'weights_step{step}.pt')
            launch_eval(ckpt.parent, ckpt / f'weights_step{step}.pt')
        lr_mod.set_lr(opt, lr * lr_mod.cosine(step, steps))
        batch = demo_batch(d, torch.tensor(rng.choice(train_rows, B), device=dev), a_mean, a_std)
        pin = position_inputs(d, torch.tensor(rng.choice(train_rows, pB), device=dev), rng)
        la, lp = terms(net, batch, pin)
        opt.zero_grad()
        (la + position * lp).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), lr_mod.CLIP)
        opt.step()
        if step % every == 0:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                lv = float(np.mean([action_loss(net, *v).item() for v in val]))
            pv = val_numbers(net, d, every=20)
            log.append({'step': step, 'train': la.item(), 'val': lv, 'position': lp.item(), 'point_err': pv['err'],
                        'point_right': pv['right']})
            print(f'step {step:6d}   action train {la.item():.3f}  val {lv:.3f}   position {lp.item():.4f}   '
                  f'pointing err {pv["err"]:.2f} right {pv["right"]:.3f}      ({time.time() - t_last:.0f} s)', flush=True)
            t_last = time.time()
            if ckpt is not None:
                echo_evals(ckpt.parent, eval_seen)
    return {'weights': {k: v.cpu() for k, v in net.state_dict().items()}, 'log': log}


def stage2_job(out: Path, init: Path, steps: int = 20000, seed: int = 0, limit: int | None = None,
               every: int = 1000, datasets: tuple = DATASETS) -> None:
    # stage 2 into out/: meta.json, stats.pt (before training), ckpt/, log.json, weights.pt, evals.log
    import json
    import time

    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'meta.json').exists():
        (out / 'meta.json').write_text(json.dumps({
            'gpu': torch.cuda.get_device_name(), 'steps': steps, 'seed': seed, 'init': str(init), 'limit': limit,
            'datasets': [str(p) for p in datasets], 'words': WORDS, 'position': 1.0, 'compile': COMPILE,
            'actions': 'option B: aim poses relative to the chunk start + grip + progress',
            'points': 'obj slot A + place slot B, every visible first-frame camera', 'snapshot_every': SNAPSHOT_EVERY,
            'started': time.strftime('%Y-%m-%d %H:%M:%S')}, indent=1))
    d = load(limit=limit, datasets=datasets)
    print(f'{len(d.val)} rows ({int(d.val.sum())} held out), {len(np.unique(d.episode))} demos', flush=True)

    def save_stats(a_mean, a_std):
        torch.save({'a_mean': a_mean.cpu(), 'a_std': a_std.cpu(), 's_mean': d.s_mean.cpu(), 's_std': d.s_std.cpu()},
                   out / 'stats.pt')

    run = stage2(d, torch.load(init / 'weights.pt'), steps, seed=seed, ckpt=out / 'ckpt', on_stats=save_stats,
                 every=every)
    (out / 'log.json').write_text(json.dumps(run['log']))
    torch.save(run['weights'], out / 'weights.pt')
    proc = launch_eval(out, out / 'weights.pt')
    if proc is not None:
        proc.wait()
        echo_evals(out, [])
    print(f'done: {out}\n------ FINISHED ------', flush=True)


# --- run time (the RoboCasa venv) ------------------------------------------------------------------------------------


class Runner:
    # a stage-2 VerneKitchen driving RoboCasa's arm. Every N_EXEC steps it samples a chunk from the 6 images, [prev,
    # now] state, 'put' and the episode's marks -> 16 aim poses relative to the hand now -> poses in the robot base
    # frame; each step the driver (replay_check.drive) turns that step's pose into an OSC delta from the LIVE hand
    N_EXEC = 8

    def __init__(self, run_dir: Path, weights: Path | None = None, net: VerneKitchen | None = None, stats=None):
        self.st = stats or {k: v.cuda() for k, v in torch.load(run_dir / 'stats.pt').items()}
        if net is None:
            net = VerneKitchen().cuda().eval()
            net.load_state_dict(torch.load(weights or run_dir / 'weights.pt', map_location='cuda'))
        self.net = net.eval()

    def reset(self, first: np.ndarray, centre: np.ndarray, vis: np.ndarray) -> None:
        # first [3, 128, 128, 3] uint8 (left, right, wrist, upright), centre [ITEMS, 3, 2] patches, vis [ITEMS, 3]
        self.first = torch.from_numpy(first).permute(0, 3, 1, 2).cuda()
        self.m = task_marks(torch.tensor(centre, dtype=torch.float32).cuda()[None],
                            torch.tensor(vis).cuda()[None])
        self.plan, self.prev = [], None

    @torch.no_grad()
    def act(self, now: np.ndarray, state: np.ndarray, p0: np.ndarray, r0: np.ndarray):
        # now [3, 128, 128, 3] uint8, state [9], hand (p0, r0) in the base frame -> the target pose (p, R) and grip
        prev = state if self.prev is None else self.prev
        self.prev = state
        if not self.plan:
            imgs = torch.cat([torch.from_numpy(now).permute(0, 3, 1, 2).cuda(), self.first])[None].float() / 127.5 - 1
            s = torch.tensor(np.r_[prev, state], dtype=torch.float32).cuda()[None]
            s = torch.cat([(s[:, :STATE] - self.st['s_mean']) / self.st['s_std'],
                           (s[:, STATE:] - self.st['s_mean']) / self.st['s_std']], 1)
            ins = torch.ones(1, len(WORDS)).cuda()
            kvs = self.net.see_kitchen(imgs, self.m, s, ins)
            raw = sample_kvs(self.net, kvs, s, ins)[0] * self.st['a_std'] + self.st['a_mean']
            raw = raw.cpu().numpy()
            pos, rot = hand_mod.absolute(p0[None], r0[None], raw[:, :9])
            self.plan = [(pos[k], rot[k], raw[k, 9]) for k in range(self.N_EXEC)]
        return self.plan.pop(0)


@torch.no_grad()
def sample_kvs(net, kvs, state, ins, steps: int = 4, shift: float = 1.5) -> Tensor:
    # model.sample with the video side already run (the kitchen's see_kitchen)
    B, dev = len(state), state.device
    x = torch.randn(B, CHUNK, ACTION, device=dev)
    u = torch.linspace(1.0, 0.0, steps + 1, device=dev)
    tau = 1 - shift * u / (1 + (shift - 1) * u)
    for i in range(steps):
        x = x + net.velocity(kvs, x, tau[i].expand(B), ins, state) * (tau[i + 1] - tau[i])
    return x
