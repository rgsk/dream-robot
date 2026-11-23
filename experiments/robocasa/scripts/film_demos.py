# Film a few RoboCasa365 demos (2026-11-21): a lerobot dataset's 3 cameras side by side (left | right | wrist, 256 px
# each), one mp4 per episode named by its instruction. Episodes spread evenly over the dataset.
#   python experiments/robocasa/scripts/film_demos.py DATASET_LEROBOT_DIR OUT_DIR [n]
import json
import subprocess
import sys
from pathlib import Path

CAMS = ('robot0_agentview_left', 'robot0_agentview_right', 'robot0_eye_in_hand')


def main(ds: Path, out: Path, n: int = 4):
    out.mkdir(parents=True, exist_ok=True)
    eps = [json.loads(line) for line in (ds / 'meta/episodes.jsonl').read_text().splitlines()]
    pick = [eps[round(i * (len(eps) - 1) / max(n - 1, 1))] for i in range(n)]
    for e in pick:
        i = e['episode_index']
        chunk = i // 1000
        ins = [str(ds / f'videos/chunk-{chunk:03d}/observation.images.{c}/episode_{i:06d}.mp4') for c in CAMS]
        words = e['tasks'][0].lower().rstrip('.').replace(' ', '_')[:70]
        dst = out / f'ep{i:06d}_{e["length"]}steps_{words}.mp4'
        cmd = ['ffmpeg', '-y', '-loglevel', 'error'] + sum((['-i', p] for p in ins), []) + [
            '-filter_complex', 'hstack=inputs=3', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(dst)]
        subprocess.run(cmd, check=True)
        print(dst, flush=True)
    print(f'{len(eps)} episodes, lengths {min(e["length"] for e in eps)}-{max(e["length"] for e in eps)}', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    main(Path(a[0]), Path(a[1]), int(a[2]) if len(a) > 2 else 4)
