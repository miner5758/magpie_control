#!/usr/bin/env python3
"""V1 pre-training dataset audit: run BEFORE pushing a dataset to the cluster.

Moved from notebook cell 11 in rollout step 9 (cell 11 now runs this file).
Usage:  python3 tools/data/audit_dataset.py
The audit code below is the cell's, unchanged apart from its three data paths,
which now come from config/robot.yaml (paths.lerobot_v1_attempts,
paths.v1_coverage, paths.lerobot_v1).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from magpie_control import config as robot_config  # noqa: E402

# ============ V1 PRE-TRAINING AUDIT — run BEFORE pushing to the cluster ============
# DATA_STANDARD step 4: three checks that catch dataset poisoning in 10 minutes.
# V0's 42/62-at-90° would have failed check (1) instantly.
import json as _aj, glob as _ag, numpy as _anp, pathlib as _apl
import pandas as _apd

print('═'*62)
recs = [_aj.loads(l) for l in open(_apl.Path(robot_config.value('paths.lerobot_v1_attempts')).expanduser()) if l.strip()]
kept = [r for r in recs if r.get('kept')]
print(f'episodes: {len(kept)} kept / {len(recs)} attempts')

# (1) executed grasp-angle histogram — should be ~uniform over the 7 bins
angs = _anp.array([r['grasp_angle_deg'] for r in kept if r.get('grasp_angle_deg') is not None])
print('\n(1) ANGLE HISTOGRAM (want ~uniform):')
_bins = [0, 7.5, 22.5, 37.5, 52.5, 67.5, 82.5, 90.001]
_lbls = ['0', '15', '30', '45', '60', '75', '90']
_h, _ = _anp.histogram(angs, bins=_bins)
_exp = len(angs) / 7.
for l, n in zip(_lbls, _h):
    _flag = '  ⚠ LOW' if n < 0.6 * _exp else ('  ⚠ HIGH' if n > 1.6 * _exp else '')
    print(f'   {l:>3}°: {"█" * int(n)} {n}{_flag}')

# (2) per-cell coverage from the ledger
led = _aj.load(open(_apl.Path(robot_config.value('paths.v1_coverage')).expanduser()))
print('\n(2) GRID COVERAGE (done/total per cell):')
import collections as _ac
_cells = _ac.defaultdict(lambda: [0, 0])
for c in led:
    k = (round(c['dx'], 3), round(c['dy'], 3))
    _cells[k][1] += 1
    if c['done']: _cells[k][0] += 1
_ys = sorted({k[1] for k in _cells}, reverse=True)
_xs = sorted({k[0] for k in _cells})
for y in _ys:
    row = '   ' + ' '.join(f'{_cells[(x,y)][0]:2d}/{_cells[(x,y)][1]:<2d}' for x in _xs)
    print(row)
_holes = [k for k, v in _cells.items() if v[0] == 0]
print(f'   holes (0 done): {_holes if _holes else "NONE ✓"}')

# (3) episode length distribution — tight, no carry-tail outliers
files = sorted(_ag.glob(str(_apl.Path(robot_config.value('paths.lerobot_v1') + '/data/chunk-*/file-*.parquet').expanduser())))
lens = [len(_apd.read_parquet(f)) for f in files]
if lens:
    lens = _anp.array(lens)
    print(f'\n(3) EPISODE LENGTH: n={len(lens)}  median={_anp.median(lens):.0f} frames '
          f'({_anp.median(lens)/10:.0f}s)  p95={_anp.percentile(lens,95):.0f}  max={lens.max()}')
    _long = int((lens > _anp.median(lens) * 1.8).sum())
    print(f'   outliers >1.8x median: {_long}' + ('  ⚠ investigate' if _long else '  ✓'))
print('═'*62)
print('All three clean → push to DeltaAI per docs/guides/DELTAAI_TRAINING.md (dataset root: lerobot_v1)')
