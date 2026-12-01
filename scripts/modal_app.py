"""dream-robot jobs on Modal: a GPU per call, billed per second, nothing while idle.

From the repo root:

    uv run modal run scripts/modal_app.py::check                     # GPU, torch, headless MuJoCo
    uv run modal run scripts/modal_app.py::job --step 07_instruction --task t5 --seed 0
    uv run modal run scripts/modal_app.py::pretrain --step 15_erase_pretrain --seed 0

The image is the project's uv.lock (exported without the dev group) plus the EGL loader and ffmpeg that MuJoCo and
the video decoder need (as scripts/runpod_setup.sh). The package code is copied in at each run, so
an edit needs no rebuild. Data and run folders live on two Modal Volumes mounted where the package
expects them (REPO = /root/dream-robot):

    dream-robot-data  -> /root/dream-robot/data                 (datasets; upload once)
    dream-robot-runs  -> /root/dream-robot/experiments/verne/runs  (run folders; pull with
                                                                    `modal volume get`)
"""

import subprocess

import modal

R = '/root/dream-robot'
REQS = 'scratch/modal_requirements.txt'
if modal.is_local():
    # the lock's runtime dependencies as a pip list: uv sync on the lock itself fails remotely, since
    # the dev group's ruffgrid is a path dependency on this machine
    subprocess.run(
        ['uv', 'export', '--no-dev', '--frozen', '--no-emit-project', '--no-hashes', '-o', REQS],
        check=True,
        capture_output=True,
    )
    # what run.py's meta.json records as the code version (the image has no .git)
    with open('scratch/modal_synced_from.json', 'w') as f:
        subprocess.run(
            ['uv', 'run', 'python', '-m', 'dream_robot.policies.verne.run', 'synced-from'],
            check=True,
            stdout=f,
        )
base = (
    modal.Image.debian_slim(python_version='3.14')
    .apt_install(
        'libegl1', 'libgl1', 'libglvnd0', 'ffmpeg', 'gcc'
    )  # gcc: torch.compile's triton builds its launcher
    .uv_pip_install(requirements=[REQS])
    .env(
        {
            'MUJOCO_GL': 'egl',
            'PYOPENGL_PLATFORM': 'egl',
            'PYTHONUNBUFFERED': '1',
            'HF_HUB_OFFLINE': '1',
        }
    )
)


def with_code(img):  # the code goes in last: an edit needs no rebuild
    return (
        img.add_local_dir('dream_robot', f'{R}/dream_robot', ignore=['**/__pycache__'])
        .add_local_dir('experiments/libero/scripts', f'{R}/experiments/libero/scripts', ignore=['**/__pycache__'])
        .add_local_file('scratch/modal_synced_from.json', f'{R}/synced_from.json')
    )


image = with_code(base)
# LIBERO Verne training (2026-11-21): numpy 2.4.6 on top. The lock's numpy 2.2.6 (held by lerobot 0.5.1's <2.3) on
# Modal's shared-library Python 3.14 'elides temporaries' into live locals: libero.load()'s
# np.maximum(last - first, 1) wrote last - first INTO last -> wrong chunk targets, a_std ~3x, 0/100. Local uv Python is
# static, where numpy never elides. numpy >= 2.3 doesn't elide on 3.14. LIBERO jobs don't import lerobot.
libero_train_image = with_code(base.uv_pip_install('numpy==2.4.6'))
# the first free one, in order (L40S ran out once, 2026-11-19); all are plenty for a 4.5M-param Verne
GPUS = ['L40S', 'A100-40GB', 'A10', 'L4']
# fast cards only, no slow fallback (2026-11-19: the A100 fallback ran ~3x slower than wanted)
FAST_GPUS = ['H100', 'L40S']
# jobs that render robosuite scenes (rollouts, EGL): no H100, whose graphics engine faulted (XID 31 / 109,
# 2026-11-19); L40S renders, the A100 rendered steps 17-18's seeds
# L40S only (user, 2026-11-19): the A100 fallback is slower
RENDER_GPUS = ['L40S']
data = modal.Volume.from_name('dream-robot-data', create_if_missing=True)
runs = modal.Volume.from_name('dream-robot-runs', create_if_missing=True)
app = modal.App('dream-robot', image=image)
VOLUMES = {f'{R}/data': data, f'{R}/experiments/verne/runs': runs}
# LIBERO (2026-11-20): its runs on their own Volume, mounted where experiments/libero/scripts write;
# data/libero/npz/ (to_npz.py's output) uploaded once to the data Volume at /libero/npz
libero_runs = modal.Volume.from_name('dream-robot-libero-runs', create_if_missing=True)
LIBERO_VOLUMES = {f'{R}/data': data, f'{R}/experiments/libero/runs': libero_runs}


@app.function(gpu=GPUS, timeout=600)
def check():
    # the GPU, torch on it, and one headless render of the T5 scene
    import os
    import subprocess
    import sys
    import time

    sys.path.insert(0, R)
    os.chdir(R)
    print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout.strip())
    print('cpus', os.cpu_count())
    import torch

    x = torch.randn(4096, 4096, device='cuda')
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(50):
        x @ x
    torch.cuda.synchronize()
    print(f'torch {torch.__version__}, 50 matmuls 4096^2: {time.time() - t:.3f} s')
    from dream_robot.policies.verne import rollouts

    t = time.time()
    env = rollouts.make_env('t5')
    obs = env.reset(seed=1000)
    print(f'T5 env + reset {time.time() - t:.1f} s: "{env.prompt}", top {obs.images["top"].shape}')
    t = time.time()
    for _ in range(30):
        env.step(obs.state.copy())
    print(f'30 sim steps with rendering: {time.time() - t:.2f} s')
    env.close()


# cpu=8: the default container had 1 CPU (nproc) for the training loop and the rollout workers; memory 32 GB:
# frames='pixels' builds 38k raw T5 canvases in RAM (3.8 GB, ~8 GB while concatenating)
@app.function(gpu=RENDER_GPUS, volumes=VOLUMES, timeout=4 * 3600, cpu=8, memory=32768)
def job(
    step: str,
    task: str,
    seed: int,
    workers: int = 8,
    vae: str = '',
    init: str = '',
    cotrain: float = 0.0,
    future_by: str = 'all',
    paired: bool = False,
    steps: int = 10000,  # = run.STEPS
    early: float = 0.0,
    erase: float = 0.0,
    position: float = 0.0,
    readout: str = 'patch',
    frames: str = 'latent',
):
    # frames: what the policy sees, 'latent' (the VAE's) or 'pixels' (raw canvas; vae.INPUT via VERNE_INPUT,
    # set before the package is imported; rollout workers inherit it)
    # run.py's job (train, sweeps at n_exec 8 and 16, probe) into the runs Volume; vae: another VAE's
    # weights under the runs Volume for this run only, e.g. '03_vae_latents/vae/weights.pt'; init: a run
    # folder on the runs Volume to start training from, e.g. '15_erase_pretrain/pretrain/seed0'
    import os
    import sys

    if vae:
        os.environ['VERNE_VAE_WEIGHTS'] = f'{R}/experiments/verne/runs/{vae}'
    os.environ['VERNE_INPUT'] = frames

    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import run

    try:
        run.job(
            step,
            task,
            seed,
            workers,
            init,
            cotrain,
            future_by,
            paired,
            steps,
            early,
            erase,
            position,
            readout,
        )
    finally:
        runs.commit()  # whatever finished, even if a later part failed


@app.function(image=libero_train_image, gpu=FAST_GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600)
def libero_vae(name: str = 'vae', steps: int = 10000):
    # experiments/libero/scripts/train_vae.py into the LIBERO runs Volume at <name>/ (weights.pt, log.json,
    # recon.png, ckpt/); pull: modal volume get --force dream-robot-libero-runs /<name> experiments/libero/runs/
    import os
    import sys
    from pathlib import Path

    sys.path.insert(0, R)
    sys.path.insert(0, f'{R}/experiments/libero/scripts')
    os.chdir(R)
    import train_vae

    try:
        train_vae.main(Path(f'{R}/experiments/libero/runs/{name}'), steps)
    finally:
        libero_runs.commit()


@app.function(gpu=GPUS, volumes=VOLUMES, timeout=4 * 3600)
def pretrain(step: str, seed: int = 0):
    # run.py's pretrain_job (step 15 stage 1: erase the cube a colour word names, on T5 reset scenes;
    # binding probe, edit.png) into the runs Volume
    import os
    import sys

    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import run

    try:
        run.pretrain_job(step, seed)
    finally:
        runs.commit()


@app.function(image=libero_train_image, gpu=GPUS, volumes=LIBERO_VOLUMES, timeout=900, memory=32768)
def libero_stats_check(suite: str = 'libero_spatial', limit: int = 400):
    # experiments/libero/scripts/stats_fingerprint.py here, to diff against the same script run locally
    # (2026-11-21: Modal stage 2's action stats came out ~3x the local ones from byte-identical npz)
    import os
    import sys

    sys.path.insert(0, R)
    sys.path.insert(0, f'{R}/experiments/libero/scripts')
    os.chdir(R)
    os.environ['VERNE_LIBERO_SUITE'] = suite
    import stats_fingerprint

    os.environ['VERNE_FRAMES_ON_CPU'] = '1'
    stats_fingerprint.main(limit or None)


@app.function(image=libero_train_image, timeout=300)
def searchsorted_check():
    import sys

    sys.path.insert(0, f'{R}/experiments/libero/scripts')
    import searchsorted_check

    searchsorted_check.main()


@app.function(image=libero_train_image, gpu=GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600, memory=32768)  # small steps: an L40S is as fast (2026-11-20)
def libero_position(name: str = 'position_spread', steps: int = 5000, seed: int = 0, readout: str = 'spread', suite: str = 'libero_90'):
    # LIBERO stage 1 (verne/libero.py: a name -> that object's centre per camera, spread, pixels) into the LIBERO
    # runs Volume at <name>/seed<k>/ (log.json, weights.pt, ckpt/, position.png). Training only: H100 is fine
    import os
    import sys
    from pathlib import Path

    os.environ['VERNE_LIBERO_SUITE'] = suite  # before the import (libero.py reads it there)
    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import libero

    try:
        libero.stage1_job(Path(f'{R}/experiments/libero/runs/{name}/seed{seed}'), steps, seed, readout)
    finally:
        libero_runs.commit()


@app.function(image=libero_train_image, gpu=GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600, memory=32768)  # small steps: an L40S is as fast (2026-11-20)
def libero_skills(name: str = 'skills_spread', init: str = 'position_spread/seed0', steps: int = 20000, seed: int = 0,
                  readout: str = 'spread', suite: str = 'libero_90'):
    # LIBERO stage 2 (verne/libero.py: skill words + option-B actions, position loss on) from a stage-1 run on the
    # LIBERO runs Volume -> <name>/seed<k>/ (log.json, weights.pt, stats.pt, ckpt/). Training only: H100 is fine
    import os
    import sys
    from pathlib import Path

    os.environ['VERNE_LIBERO_SUITE'] = suite  # before the import (libero.py reads it there)
    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import libero

    runs_dir = Path(f'{R}/experiments/libero/runs')
    try:
        libero.stage2_job(runs_dir / name / f'seed{seed}', runs_dir / init, steps, seed, readout)
    finally:
        libero_runs.commit()


# grasp component (2026-11-30, verne/libero_grasp.py): stage 1 point + grasp, stage 2 + grasp loss. The combined suite
# loads ~20 GB of frames: kept in host memory (VERNE_FRAMES_ON_CPU=1, as on the 4060), so memory 64 GB.
# near: only frames within `near` steps of the close carry a grasp label (0 = every open frame, the first run's);
# hidden: a two-layer grasp head of that width (0 = linear, the first run's).
@app.function(image=libero_train_image, gpu=GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600, memory=65536)
def libero_grasp_position(name: str = 'stove_spatial_grasp_free', steps: int = 5000, seed: int = 0, near: int = 0,
                          hidden: int = 0, suite: str = 'stove_spatial_5050', source: str = 'all'):
    # -> <name>/seed<k>/ on the LIBERO runs Volume (job log in the dashboard, log.json, weights.pt, ckpt/)
    import os
    from pathlib import Path

    os.environ.update(VERNE_LIBERO_SUITE=suite, VERNE_FRAMES_ON_CPU='1')  # before the import (libero.py reads them)
    import sys

    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import libero_grasp

    try:
        libero_grasp.stage1_job(Path(f'{R}/experiments/libero/runs/{name}/seed{seed}'), steps, seed, near=near, hidden=hidden, source=source)
    finally:
        libero_runs.commit()


@app.function(image=libero_train_image, gpu=GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600, memory=65536)
def libero_grasp_skills(name: str = 'stove_spatial_skills_grasp', init: str = 'stove_spatial_grasp_free/seed0',
                        steps: int = 20000, seed: int = 0, near: int = 0, hidden: int = 0,
                        suite: str = 'stove_spatial_5050', source: str = 'all'):
    # -> <name>/seed<k>/ (log.json, weights.pt, stats.pt, ckpt/ with weights_step<N>.pt every 5000). No in-run evals
    # here (no LIBERO venv in this image): score with libero_rollout after
    import os
    from pathlib import Path

    os.environ.update(VERNE_LIBERO_SUITE=suite, VERNE_FRAMES_ON_CPU='1', VERNE_SNAPSHOT_EVERY='5000')
    import sys

    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import libero_grasp


    runs_dir = Path(f'{R}/experiments/libero/runs')
    try:
        libero_grasp.stage2_job(runs_dir / name / f'seed{seed}', runs_dir / init, steps, seed, near=near, hidden=hidden, source=source)
    finally:
        libero_runs.commit()


BIG_GPUS = ['A100-40GB', 'L40S', 'A100-80GB']  # >= 40 GB: the combined suite's frames fit on the card


@app.function(image=libero_train_image, gpu=BIG_GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600, memory=65536)
def libero_grasp_skills_gpu(name: str = 'stove_spatial_skills_grasp', init: str = 'stove_spatial_grasp_free/seed0',
                        steps: int = 20000, seed: int = 0, near: int = 0, hidden: int = 0,
                        suite: str = 'stove_spatial_5050', source: str = 'all'):
    # as libero_grasp_skills, but the ~20 GB of frames on the GPU (2026-12-01: on the A100 with frames in host memory
    # the GPU sat at ~35%, 2.3 GB used, ~1.6 min / 1000 steps vs ~0.85 on the local 4060). Big cards only.
    # -> <name>/seed<k>/ (log.json, weights.pt, stats.pt, ckpt/ with weights_step<N>.pt every 5000). No in-run evals
    # here (no LIBERO venv in this image): score with libero_rollout after
    import os
    from pathlib import Path

    os.environ.update(VERNE_LIBERO_SUITE=suite, VERNE_FRAMES_ON_CPU='0', VERNE_SNAPSHOT_EVERY='5000')
    import sys

    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import libero_grasp


    runs_dir = Path(f'{R}/experiments/libero/runs')
    try:
        libero_grasp.stage2_job(runs_dir / name / f'seed{seed}', runs_dir / init, steps, seed, near=near, hidden=hidden, source=source)
    finally:
        libero_runs.commit()


# components as inputs (2026-12-01, verne/libero_grasp.py): the component model's stage 1 (point + visibility +
# average-spot grasp offset + gate) then the components policy's stage 2, one container, compiled, frames on the card
# (libero_spatial_noisy ~11 GB). Needs data/libero/grasp_spots.json on the data Volume. Score with libero_rollout
# (suite libero_spatial_noisy) on <policy>/seed<k> after.
@app.function(image=libero_train_image, gpu=BIG_GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600, memory=65536)
def libero_components(seed: int = 1, model: str = 'spatial_noisy_component_model', policy: str = 'spatial_noisy_skills_components',
                      init: str = 'spatial_point_free/seed0', steps1: int = 5000, steps2: int = 20000, threshold: float = 0.3):
    import os
    from pathlib import Path

    os.environ.update(VERNE_LIBERO_SUITE='libero_spatial_noisy', VERNE_FRAMES_ON_CPU='0', VERNE_SNAPSHOT_EVERY='5000',
                      VERNE_COMPILE='1', VERNE_EVAL='0')
    import sys

    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import libero_grasp

    runs_dir = Path(f'{R}/experiments/libero/runs')
    m = runs_dir / model / f'seed{seed}'
    try:
        if not (m / 'weights.pt').exists():
            libero_grasp.stage1_job(m, steps1, seed, near=16, spot='mean', gate=True, seen=True)
            libero_runs.commit()
        libero_grasp.stage2_components_job(runs_dir / policy / f'seed{seed}', runs_dir / init,
                                           Path(f'experiments/libero/runs/{model}/seed{seed}'), steps2, seed, threshold=threshold)
    finally:
        libero_runs.commit()


# the components policy alone (its component model already on the Volume), on a 24 GB card: the A100 sat at ~40%
# (host-bound small model), so L4 first ($0.80/h vs $2.10). position: the policy's own pointing loss weight (0: off)
SMALL_GPUS = ['L4', 'A10', 'L40S']


@app.function(image=libero_train_image, gpu=SMALL_GPUS, volumes=LIBERO_VOLUMES, timeout=4 * 3600, memory=65536)
def libero_components_policy(policy: str, model: str, seed: int = 0, init: str = 'spatial_point_free/seed0',
                             steps: int = 20000, threshold: float = 0.3, position: float = 1.0, outline: float = 0.0,
                             action_only: bool = False):
    # outline: the policy's own outline loss weight (init an outline-only stage 1); action_only: the component inputs
    # reach the action side only
    import os
    from pathlib import Path

    os.environ.update(VERNE_LIBERO_SUITE='libero_spatial_noisy', VERNE_FRAMES_ON_CPU='0', VERNE_SNAPSHOT_EVERY='5000',
                      VERNE_COMPILE='1', VERNE_EVAL='0')
    import sys

    sys.path.insert(0, R)
    os.chdir(R)
    import torch

    print(f'gpu: {torch.cuda.get_device_name()}', flush=True)
    from dream_robot.policies.verne import libero_grasp

    runs_dir = Path(f'{R}/experiments/libero/runs')
    try:
        libero_grasp.stage2_components_job(runs_dir / policy / f'seed{seed}', runs_dir / init,
                                           Path(f'experiments/libero/runs/{model}'), steps, seed, threshold=threshold,
                                           position=position, outline=outline, action_only=action_only)
    finally:
        libero_runs.commit()


@app.function(gpu=GPUS, volumes=VOLUMES, timeout=4 * 3600, memory=32768)
def position(step: str, seed: int = 0, readout: str = 'patch', steps: int = 5000, frames: str = 'latent'):
    # run.py's position_job (step 22 stage 1: the named cube's centre per camera; probes, position.png). frames
    # 'pixels': raw canvases in (VERNE_INPUT, before the import); the pixel reset scenes are rendered once into the
    # data Volume (data/robosuite/t5_scenes/*_pixels_colours.npz), labels still from the latent erase renders
    import os
    import sys

    os.environ['VERNE_INPUT'] = frames
    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import run

    try:
        run.position_job(step, seed, readout, steps)
    finally:
        runs.commit()
        data.commit()  # the scene renders it cached


# cpu=8: the default container had 1 CPU (nproc) for the training loop and the rollout workers
@app.function(gpu=FAST_GPUS, volumes=VOLUMES, timeout=4 * 3600, cpu=8)
def clips(step: str, seed: int = 0, steps: int = 20000, future_by: str = 'all', early: float = 0.0):
    # run.py's clips_job (step 19 stage 1: clip denoising on the T5 demos' clips; binding probe every 4000
    # steps and at the end, films.png) into the runs Volume
    import os
    import sys

    sys.path.insert(0, R)
    os.chdir(R)
    from dream_robot.policies.verne import run

    try:
        run.clips_job(step, seed, steps, future_by, early)
    finally:
        runs.commit()


@app.local_entrypoint()
def jobs(step: str, tasks: str, seeds: str = '0', workers: int = 8):
    # every (task, seed) at once, a GPU each:
    #   uv run modal run --detach scripts/modal_app.py::jobs --step 07_instruction --tasks t5,t1-wide-low
    pairs = [(step, t, int(s), workers) for t in tasks.split(',') for s in seeds.split(',')]
    for (_, t, s, _), _ in zip(pairs, job.starmap(pairs, return_exceptions=True)):
        print(f'{t} seed {s}: finished')


# LIBERO's own sim on Modal (2026-11-21): envs/libero's environment as a second image (Python 3.11, hf-libero with
# robosuite 1.4.0 / mujoco 3.8.1, torch 2.7.1, the versions installed locally), for jobs that run the sim AND a GPU
# in one container (RL: rl_train.py). LIBERO's config is written at build (its import asks interactively when it's
# missing) and its scene assets (~400 MB, Hugging Face) downloaded at build, so the job itself never needs the network.
LIBERO_CONFIG = '/root/libero_config'
# the LIBERO jobs' GPU, chosen at launch: LIBERO_GPU=L4 uv run modal run ... (the RL job is CPU-bound, the L40S sat at
# ~20%: an L4, $0.80/h vs $1.95/h, if it renders)
import os as _os

LIBERO_GPU = [_os.environ['LIBERO_GPU']] if _os.environ.get('LIBERO_GPU') else RENDER_GPUS
libero_image = (
    modal.Image.debian_slim(python_version='3.11')
    .apt_install('libegl1', 'libgl1', 'libglvnd0', 'ffmpeg', 'gcc')
    .uv_pip_install('hf-libero==0.1.5', 'torch==2.7.1', 'robosuite==1.4.0', 'mujoco==3.8.1', 'numpy==2.4.6', 'h5py',
                    'imageio[ffmpeg]', 'pillow', 'pyyaml', 'frozendict', 'einops', 'scipy')
    .env({'LIBERO_CONFIG_PATH': LIBERO_CONFIG, 'MUJOCO_GL': 'egl', 'PYOPENGL_PLATFORM': 'egl', 'PYTHONUNBUFFERED': '1'})
    .run_commands(
        'python - <<PY\n'
        'import os, sysconfig\n'
        'pkg = os.path.join(sysconfig.get_paths()["purelib"], "libero", "libero")\n'
        f'os.makedirs("{LIBERO_CONFIG}", exist_ok=True)\n'
        f'open("{LIBERO_CONFIG}/config.yaml", "w").write(\n'
        '    f"benchmark_root: {pkg}\\nbddl_files: {pkg}/bddl_files\\ninit_states: {pkg}/init_files\\n"\n'
        f'    f"datasets: {R}/data/libero\\nassets: {{pkg}}/assets\\n")\n'
        'PY',
        'python -c "from libero.libero import get_assets_path; print(get_assets_path())"',
    )
    .env({'HF_HUB_OFFLINE': '1', 'PYTHONPATH': R, 'VERNE_LIBERO_SUITE': 'libero_spatial',
          'LIBERO_DEMO_DIR': f'{R}/data/libero/starts/libero_spatial'})
    .add_local_dir('dream_robot', f'{R}/dream_robot', ignore=['**/__pycache__'])
    .add_local_dir('experiments/libero/scripts', f'{R}/experiments/libero/scripts', ignore=['**/__pycache__'])
)


@app.function(image=libero_image, gpu=LIBERO_GPU, volumes=LIBERO_VOLUMES, timeout=600)
def libero_check(task: str = 'on_the_ramekin'):
    # the LIBERO sim renders on the GPU and our policy loads: one ramekin start state, settle, 20 random steps
    import sys
    import time

    import numpy as np

    sys.path.insert(0, f'{R}/experiments/libero/scripts')
    import rl_collect
    import rollout

    stem = next(t for t in rollout.TASKS if task in t)
    import h5py
    import to_npz

    t = time.time()
    with h5py.File(f'{rl_collect.DATA}/{stem}_demo.hdf5') as f:
        env = to_npz.make_env(f, stem)
        obs = env.set_init_state(f['data/demo_5/states'][0])
    for _ in range(20):
        obs, _, _, _ = env.step(np.r_[np.random.uniform(-0.3, 0.3, 6), -1.0])
    print(f'env + 20 steps {time.time() - t:.1f} s; top {obs["agentview_image"].shape} mean {obs["agentview_image"].mean():.1f}')


# cpu 16 + 16 sims (2026-11-21): collection is CPU-bound (the L40S sat at ~20%)
@app.function(image=libero_image, gpu=LIBERO_GPU, volumes=LIBERO_VOLUMES, timeout=4 * 3600, cpu=16, memory=32768)
def libero_rl(name: str = 'rl_ramekin_modal', init: str = 'spatial_skills_noisy_local/seed0', weights: str = 'weights.pt',
              task: str = 'on_the_ramekin', rounds: int = 10, bc: float = 1.0, pg: float = 1.0, seed: int = 0,
              lr: float = 3e-6, n_envs: int = 16):
    # rl_train.py (group PPO on Verne's noisy sampler + the demo flow loss) from a run on the LIBERO runs Volume ->
    # <name>/seed<k>/ (job.log-like stdout in the dashboard, log.json, meta.json, weights_round<N>.pt, films/).
    # Pull: modal volume get --force dream-robot-libero-runs /<name> experiments/libero/runs/
    import os
    import sys
    from pathlib import Path

    os.environ.update(BC=str(bc), PG=str(pg), SEED=str(seed), LR=str(lr), N_ENVS=str(n_envs))  # before the import (rl_train reads them there)
    sys.path.insert(0, f'{R}/experiments/libero/scripts')
    os.chdir(R)
    import rl_train

    runs_dir = Path(f'{R}/experiments/libero/runs')
    try:
        rl_train.main(runs_dir / init, weights, task, runs_dir / name / f'seed{seed}', rounds)
    finally:
        libero_runs.commit()


@app.function(image=libero_image, gpu=LIBERO_GPU, volumes=LIBERO_VOLUMES, timeout=4 * 3600)
def libero_rollout(run: str = 'stove_spatial_skills_grasp/seed0', weights: str = 'weights.pt', episodes: int = 10,
                   films: int = 2, suite: str = 'stove_spatial_5050'):
    # rollout.py on a run of the LIBERO runs Volume (LIBERO's official start states, `episodes` per task) ->
    # <run>/rollouts_<weights stem>.json + films in <run>/films_<weights stem>/ (VERNE_FILM_DIR). Pull the run folder.
    import os
    import sys
    from pathlib import Path

    run_dir = Path(f'{R}/experiments/libero/runs/{run}')
    os.environ.update(VERNE_LIBERO_SUITE=suite, VERNE_FILM_DIR=str(run_dir / f'films_{Path(weights).stem}'))
    sys.path.insert(0, f'{R}/experiments/libero/scripts')
    os.chdir(R)
    import rollout

    try:
        rollout.main(run_dir, weights, episodes, films)
    finally:
        libero_runs.commit()
