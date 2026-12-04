"""Run one schedule/conformance probe on an Android device and fetch its result.

usage: android_probe.py SERIAL MODE OUT_DIR [TIMEOUT_S]
"""
import subprocess
import sys
import time
from pathlib import Path

SERIAL, MODE, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
TIMEOUT = int(sys.argv[4]) if len(sys.argv) > 4 else 600
PACKAGE = 'org.unclearness.cross3dgs.perf'
ACTIVITY = f'{PACKAGE}/org.unclearness.cross3dgs.MainActivity'


def adb(*args, check=False):
    return subprocess.run(['adb', '-s', SERIAL, *args], capture_output=True,
                          text=True, encoding='utf-8', errors='replace',
                          check=check).stdout or ''


OUT.mkdir(parents=True, exist_ok=True)
adb('shell', 'am', 'force-stop', PACKAGE)
adb('logcat', '-c')
remote = f'files/out/probe_{MODE}/probe_result.json'
adb('shell', f'run-as {PACKAGE} rm -f {remote}')
adb('shell', 'am', 'start', '-n', ACTIVITY, '--es', 'probe_mode', MODE)
start = time.time()
status = 'timeout'
while time.time() - start < TIMEOUT:
    time.sleep(5)
    log = adb('logcat', '-d')
    if f'schedule_probe result mode={MODE}' in log or \
            f'schedule probe {MODE}:' in log or 'raised:' in log:
        status = 'finished'
        break
    if 'FATAL' in log or 'DEVICE_LOST' in log.upper():
        status = 'fatal'
        break
time.sleep(2)
(OUT / 'logcat.txt').write_text(adb('logcat', '-d'), encoding='utf-8')
result = adb('shell', f'run-as {PACKAGE} cat {remote}')
(OUT / 'probe_result.json').write_text(result, encoding='utf-8')
print('status', status, 'elapsed', round(time.time() - start, 1))
print(result[-1500:])
for line in adb('logcat', '-d').splitlines():
    if 'schedule probe' in line or 'conformance' in line.lower() or \
            'raised' in line or 'VK_ERROR' in line or 'hang' in line.lower():
        print(line[-300:])
adb('shell', 'am', 'force-stop', PACKAGE)
