"""Aggregate PC sweep results (7 scenes x seeds 42/s1/s2) for base/safe/fast.

usage: agg_pc.py ROOT
"""
import json
import statistics as st
import sys
from pathlib import Path

root = Path(sys.argv[1]) / 'out/sweep'
scenes = ['bicycle', 'bonsai', 'counter', 'garden', 'kitchen', 'room', 'stump']
cfgs = ['base', 'safe', 'fast']
res = {}
for sc in scenes:
    for tag in [sc, sc + '_s1', sc + '_s2']:
        for cfg in cfgs:
            f = root / tag / cfg / 'summary.json'
            if f.exists():
                s = json.loads(f.read_text())
                res.setdefault((sc, cfg), []).append((s['median_step_ms'], s['psnr']))
print('| scene | base ms | safe ms | fast ms | base PSNR | safe PSNR | fast PSNR |')
agg = {c: [] for c in cfgs}
for sc in scenes:
    m = {c: (st.mean(x[0] for x in res[(sc, c)]), st.mean(x[1] for x in res[(sc, c)]),
             len(res[(sc, c)])) for c in cfgs}
    for c in cfgs:
        agg[c].append(m[c])
    print('| %s | %s | %s | n=%s' % (sc, ' | '.join('%.2f' % m[c][0] for c in cfgs),
                                    ' | '.join('%.2f' % m[c][1] for c in cfgs),
                                    [m[c][2] for c in cfgs]))
for c in cfgs:
    print(c, 'avg ms %.3f psnr %.3f' % (st.mean(x[0] for x in agg[c]),
                                       st.mean(x[1] for x in agg[c])))
