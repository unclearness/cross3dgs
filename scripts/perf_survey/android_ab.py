"""A/B the opt-in speedups on an Android device from a trained checkpoint.

usage: android_ab.py ROOT OUT SERIAL CKPT_SHA256 CONFIGS [ITERATIONS] [ROUNDS]

Each config is (adam_moments, perf_flags); see VARIANTS and
docs/perf_survey_experiment_log.md. Every run starts from desktop_base.ckpt
(a desktop bicycle checkpoint from `cross_3dgs_train --output-checkpoint`,
pushed to the app's files directory; fixed density, 1M Gaussians) after the
battery cools to COOL_LIMIT_C (env, default 31.0). Finished runs
(summary.json) are skipped, so an interrupted sweep resumes by re-running the
same command. ANDROID_PACKAGE (env) selects the app; the default is the
training app.

The log's numbers were taken before the speed modes existed. perf_flags now
add to the app's speed mode (default fast), so "base" is no longer the
camera-ready behavior.
"""
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT, OUT, SERIAL, SHA = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
CONFIGS = sys.argv[5].split(',')
ITERATIONS = int(sys.argv[6]) if len(sys.argv) > 6 else 3500
ROUNDS = int(sys.argv[7]) if len(sys.argv) > 7 else 1
PACKAGE = os.environ.get('ANDROID_PACKAGE', 'org.unclearness.cross3dgs')

VARIANTS = {  # name: (adam_moments, perf_flags)
    'base': ('fp32', 0), 'cull': ('fp32', 1), 'tile': ('fp32', 2),
    'bf16': ('bf16', 0), 'bf16sr': ('bf16', 4), 'safe': ('bf16', 5),
    'fast': ('bf16', 7), 'base_bf16': ('bf16', 0),
    'stride': ('fp32', 16), 'stridetile': ('fp32', 18), 'faststride': ('bf16', 23),
    'prof': ('fp32', 32), 'proffast': ('bf16', 55),
    'chunk': ('fp32', 64), 'fastchunk': ('bf16', 87),
    'faststridesp': ('bf16', 31), 'proffastsp': ('bf16', 63),
    'chunk8': ('fp32', 128), 'chunk4': ('fp32', 192),
    'proffastchunk': ('bf16', 119), 'proffastchunksp': ('bf16', 127),
}


def battery_temp_c():
    out = subprocess.run(['adb', '-s', SERIAL, 'shell', 'dumpsys', 'battery'],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if 'temperature:' in line:
            return int(line.split(':')[1]) / 10.0
    return None


def cool_down(limit=float(os.environ.get('COOL_LIMIT_C', '31.0')), timeout=1800):
    start = time.time()
    while time.time() - start < timeout:
        t = battery_temp_c()
        if t is not None and t <= limit:
            return t
        time.sleep(30)
    return battery_temp_c()


rows = []
for round_index in range(ROUNDS):
    for name in CONFIGS:
        moments, flags = VARIANTS[name]
        run_dir = OUT / f'{name}_r{round_index}'
        if (run_dir / 'summary.json').exists():
            rows.append(json.loads((run_dir / 'summary.json').read_text()))
            continue
        start_temp = cool_down()
        cmd = [sys.executable, str(ROOT / 'scripts/benchmark_android.py'),
               '--serial', SERIAL, '--package', PACKAGE, '--scene', 'bicycle',
               '--output', str(run_dir), '--iterations', str(ITERATIONS),
               '--expected-checkpoint-sha256', SHA, '--preserve-other-apps',
               '--extra', 'init_checkpoint=desktop_base.ckpt',
               '--extra', 'density_strategy=fixed',
               '--extra', 'gaussian_capacity=0',
               '--extra', f'adam_moments={moments}',
               '--extra', f'perf_flags={flags}']
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        row = {'config': name, 'round': round_index, 'rc': rc,
               'start_battery_temp_c': start_temp}
        bench_path = run_dir / 'bench.json'
        if rc == 0 and bench_path.exists():
            bench = json.loads(bench_path.read_text())
            row.update({k: bench.get(k) for k in (
                'median_step_ms', 'total_train_seconds', 'evaluation_psnr',
                'perf_flags', 'adam_moments', 'peak_pair_count')})
            row['schedule'] = bench.get('schedule_ir', {}).get('schedule_candidate_id')
            steps = []
            with open(run_dir / 'step_times_ms.csv') as f:
                for r in csv.DictReader(f):
                    try:
                        steps.append((int(r['iteration']), float(r['step_ms'])))
                    except (ValueError, KeyError, TypeError):
                        pass
            late = [ms for step, ms in steps if step >= 3000]
            if late:
                row['median_step_ms_after3000'] = statistics.median(late)
        (run_dir).mkdir(parents=True, exist_ok=True)
        (run_dir / 'summary.json').write_text(json.dumps(row, indent=1))
        rows.append(row)
        print(json.dumps(row), flush=True)
(OUT / 'summary.json').write_text(json.dumps(rows, indent=1))
