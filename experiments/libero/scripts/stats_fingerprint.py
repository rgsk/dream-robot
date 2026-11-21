# fingerprint of libero.load(limit) + action_stats, to diff local vs Modal (2026-11-21: Modal's a_std ~3x)
import hashlib
import sys

import numpy as np
import torch


def fp(name, x):
    a = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    h = hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()[:10]
    f = a.astype(np.float64)
    print(f'{name:12s} {str(a.dtype):8s} {str(a.shape):22s} sum {np.nansum(f):.6e}  md5 {h}', flush=True)


def synthetic():
    # load()'s tail on fake episodes (~124 rows each): numpy -> several torch.tensor(..., device='cuda') in a row
    n = 62250
    start = np.zeros(n, bool); start[::124] = True
    end = np.r_[start[1:], True]
    first = np.maximum.accumulate(np.where(start, np.arange(n), 0))
    last = np.flatnonzero(end)[np.searchsorted(np.flatnonzero(end), np.arange(n))]
    progress = (np.arange(n) - first) / np.maximum(last - first, 1)
    tl, tf, tp = torch.tensor(last, device='cuda'), torch.tensor(first, device='cuda'), torch.tensor(progress, device='cuda')
    print('synthetic: last ok', bool((tl.cpu().numpy() == last).all()), 'first ok', bool((tf.cpu().numpy() == first).all()),
          'progress ok', bool((tp.cpu().numpy() == progress).all()), flush=True)


def main(limit=400):  # limit 0 / None: the full suite
    import scipy
    from dream_robot.policies.verne import libero as L
    print('torch', torch.__version__, 'numpy', np.__version__, 'scipy', scipy.__version__, 'py', sys.version.split()[0])
    synthetic()
    d = L.load(limit=limit)
    for k in ('state', 'hand_pos', 'hand_rot', 'goal_pos', 'goal_rot', 'grip', 'progress', 'last', 'first', 'prev',
              'episode', 'val', 's_mean', 's_std'):
        if hasattr(d, k):
            fp(k, getattr(d, k))
    # `last` step by step, as load() builds it (Modal's full-size `last` differed, 2026-11-21)
    ep, task = d.episode, d.task
    start = np.r_[True, (np.diff(ep) != 0) | (np.diff(task) != 0)]
    end = np.r_[start[1:], True]
    ends = np.flatnonzero(end)
    ss = np.searchsorted(ends, np.arange(len(end)))
    last = ends[ss]
    print('dtypes', ep.dtype, task.dtype, start.dtype, end.dtype, ends.dtype, ss.dtype)
    fp('start', start); fp('ends', ends); fp('ss', ss); fp('last_np', last)
    fp('last_rep', np.repeat(ends, np.diff(np.r_[-1, ends])))
    fp('last_d', d.last.cpu())
    first = d.first.cpu().numpy()
    dl = d.last.cpu().numpy()
    print('d.last == last', int((dl == last).sum()), '| == last - first', int((dl == last - first).sum()), 'of', len(dl))
    print('fresh torch.tensor(last, cuda) ok', bool((torch.tensor(last, device='cuda').cpu().numpy() == last).all()))
    rows = torch.tensor(np.flatnonzero(~d.val)[:64], device=d.state.device)
    fp('targets64', L.chunk_targets(d, rows))
    m, s = L.action_stats(d)
    fp('a_mean', m); fp('a_std', s)
    print('a_std', np.round(s.cpu().numpy(), 4))


if __name__ == '__main__':
    main(int(sys.argv[1]) or None if len(sys.argv) > 1 else 400)
