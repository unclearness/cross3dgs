"""Run the standard_quality desktop config (30k steps) with A/B flags and
collect bench + per-pass profile (profiling from step 29000).

usage: run_sweep.py ROOT OUT SCENE CONFIGS [IMAGE_DIR] [SEED] [EXTRA_ARGS] [TAG]

EXTRA_ARGS are appended to every config, e.g. vendor emulation on a desktop
GPU (see docs/perf_survey_experiment_log.md). SWEEP_BUILD selects the build
directory (default: build). Note: PC 'fast' here includes --pixel-stride 2,
unlike the Android 'fast' (perf_flags 7).

The log's numbers were taken before the speed modes existed. The flags now
add to the trainer's speed mode (default fast); pass
`--speed-mode quality` in EXTRA_ARGS for the smallest bundle. 'base' is no
longer the camera-ready behavior.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCENE = sys.argv[3]
CONFIGS = sys.argv[4].split(',')
IMAGE_DIR = sys.argv[5] if len(sys.argv) > 5 else 'images_4'
SEED = sys.argv[6] if len(sys.argv) > 6 else '42'
EXTRA = sys.argv[7].split() if len(sys.argv) > 7 else []
TAG = sys.argv[8] if len(sys.argv) > 8 else (
    SCENE if IMAGE_DIR == 'images_4' else SCENE + '_' + IMAGE_DIR)
if SEED != '42':
    TAG += '_s' + SEED
import os
EXE = ROOT / os.environ.get('SWEEP_BUILD', 'build') / 'tools/train_cli/Release/cross_3dgs_train.exe'

VARIANTS = {
    'base': [],
    'base2': [],
    'fds': ['--full-depth-sort'],
    'cull': ['--exact-tile-cull'],
    'sparse': ['--sparse-adam'],
    'bf16': ['@bf16'],
    'bf16sr': ['@bf16sr'],
    'all': ['--exact-tile-cull', '--sparse-adam', '@bf16sr'],
    'allfds': ['--exact-tile-cull', '--sparse-adam', '@bf16sr', '--full-depth-sort'],
    'base3': [],
    'sp1': ['--sparse-adam-mode', '1'],
    'sp2': ['--sparse-adam-mode', '2'],
    'sp3': ['--sparse-adam-mode', '3'],
    'xbase': [],
    'chunk8': ['--chunked-raster-backward', '8'],
    'chunk16': ['--chunked-raster-backward', '16'],
    'chunk32': ['--chunked-raster-backward', '32'],
    'tile': ['--tile-ssim'],
    'stride': ['--pixel-stride', '2'],
    'stridetile': ['--pixel-stride', '2', '--tile-ssim'],
    'safe': ['--exact-tile-cull', '@bf16sr'],
    'fast': ['--exact-tile-cull', '@bf16sr', '--pixel-stride', '2', '--tile-ssim'],
}

config = json.loads((ROOT / 'configs/standard_quality.json').read_text())
base_args = config['desktop']['arguments']


def build_args(name, run_dir):
    extra = VARIANTS[name]
    moments = 'fp32'
    flags = []
    for e in extra:
        if e.startswith('@'):
            moments = e[1:]
        else:
            flags.append(e)
    values = {'dataset_root': str(ROOT / 'data/360_v2'), 'scene': SCENE,
              'image_dir': IMAGE_DIR, 'iterations': '30000', 'seed': SEED,
              'output': str(run_dir)}
    args = []
    skip = False
    for i, a in enumerate(base_args):
        if skip:
            skip = False
            continue
        if a in ('--evaluation-image-dir', '--output-ply', '--candidate-ledger-json'):
            skip = True
            continue
        args.append(a.format(**values))
    i = args.index('--adam-moments')
    args[i + 1] = moments
    args += flags + EXTRA + ['--pass-profiling-from', '29000']
    if name == 'base' and SEED == '42' and not EXTRA:
        args += ['--output-checkpoint', str(run_dir / 'model.ckpt')]
    return [str(EXE)] + args


summary = []
for name in CONFIGS:
    run_dir = OUT / TAG / name
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / 'summary.json'
    if done.exists() and json.loads(done.read_text()).get('rc') == 0:
        row = json.loads(done.read_text())
        summary.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'passes'}), flush=True)
        continue
    cmd = build_args(name, run_dir)
    (run_dir / 'cmd.txt').write_text(' '.join(cmd))
    with open(run_dir / 'train.log', 'w', encoding='utf-8') as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
    text = (run_dir / 'train.log').read_text(encoding='utf-8', errors='replace')
    passes = {m.group(1): float(m.group(2))
              for m in re.finditer(r'^mean_pass=(\S+) gpu_ms=([\d.eE+-]+)', text, re.M)}
    total = re.search(r'mean_pass_total_gpu_ms=([\d.eE+-]+)', text)
    bench = {}
    if (run_dir / 'bench.json').exists():
        bench = json.loads((run_dir / 'bench.json').read_text())
    row = {
        'config': name, 'rc': rc,
        'train_s': bench.get('total_train_seconds'),
        'median_step_ms': bench.get('median_step_ms'),
        'psnr': bench.get('evaluation_psnr'),
        'l1': bench.get('evaluation_mean_l1'),
        'final_gaussians': bench.get('final_gaussian_count'),
        'peak_pairs': bench.get('peak_pair_count'),
        'gpu_total_ms_profiled': float(total.group(1)) if total else None,
        'passes': passes,
    }
    (run_dir / 'summary.json').write_text(json.dumps(row, indent=1))
    summary.append(row)
    print(json.dumps({k: v for k, v in row.items() if k != 'passes'}), flush=True)

(OUT / TAG / f'summary_{"_".join(CONFIGS)}.json').write_text(json.dumps(summary, indent=1))
