# 2026-11-21: libero.load()'s `last` (np.searchsorted over episode ends) came out wrong on Modal at full size only
import numpy as np


def elision(n=62250):
    # load()'s progress line: does `last - first` write into `last` (numpy temporary elision misjudging a local)?
    first = np.repeat(np.arange(0, n, 125), 125)[:n]
    last = np.minimum(first + 124, n - 1)
    keep = last.copy()
    progress = (np.arange(n) - first) / np.maximum(last - first, 1)  # noqa: F841
    return bool((last == keep).all())


def main():
    import subprocess
    print(subprocess.run("lscpu | grep -E 'Model name|Flags' | cut -c1-120", shell=True, capture_output=True, text=True).stdout)
    import sys
    print('python', sys.version.split()[0], 'numpy', np.__version__, '| last intact after the progress line:', elision(), flush=True)
    for n, step in ((4000, 200), (62250, 120), (200000, 120), (62250, 7)):
        end = np.zeros(n, bool); end[step - 1::step] = True; end[-1] = True
        ends = np.flatnonzero(end)
        a = ends[np.searchsorted(ends, np.arange(n))]
        b = np.repeat(ends, np.diff(np.r_[-1, ends]))
        print(f'n {n} ends {len(ends)}: searchsorted wrong at {int((a != b).sum())} rows', flush=True)


if __name__ == '__main__':
    main()
