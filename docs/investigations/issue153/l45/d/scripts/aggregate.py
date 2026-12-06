#!/usr/bin/env python3
"""Aggregate L5-D run dirs -> one CSV (issue #153 evidence table source)."""
import csv
import re
import sys
from pathlib import Path

runs = Path(sys.argv[1])
out = Path(sys.argv[2])

ROW = re.compile(r'^qcqp_ball_\w+|^\w+,')
rows = []
for d in sorted(runs.iterdir()):
    so = d / 'stdout.csv'
    if not so.exists():
        continue
    lines = [l for l in so.read_text().splitlines() if l and not l.startswith('problem,')]
    rec = {'run': d.name}
    if lines:
        p = lines[-1].split(',')
        rec.update(problem=p[0], status=p[1],
                   objective=p[2], iters=p[3], solver_time_sec=p[4])
    meta = d / 'meta.txt'
    txt = meta.read_text() if meta.exists() else ''
    m = re.search(r'Maximum resident set size \(kbytes\): (\d+)', txt)
    if m:
        rec['rss_kb'] = m.group(1)
    m = re.search(r'Elapsed \(wall clock\) time[^:]*: (\S+)', txt)
    if m:
        rec['wall'] = m.group(1)
    f1 = re.search(r'\[q153f1\] (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)', txt)
    if f1:
        rec['f1_jdet_calls'], rec['f1_exact_fb'] = f1.group(2), f1.group(3)
        rec['f1_pct'], rec['f1_nonfinite'] = f1.group(4), f1.group(5)
        rec['f1_roots'], rec['f1_root_linear'] = f1.group(6), f1.group(7)
    p_ = re.search(r'\[q153p\] \S+ (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)', txt)
    if p_:
        keys = ['perf_factor_calls', 'perf_factor_ms', 'perf_rungs_ladder',
                'perf_ladder_fail', 'perf_equil', 'perf_dd', 'perf_minres',
                'perf_nnzL_avg', 'perf_nnzL_max']
        rec.update(zip(keys, p_.groups()))
    dump = d / 'dump.txt.unscaled'
    rec['has_dump'] = str(dump.exists()).lower()
    rows.append(rec)

keys = ['run', 'problem', 'status', 'objective', 'iters', 'solver_time_sec',
        'wall', 'rss_kb', 'perf_factor_calls', 'perf_factor_ms',
        'perf_rungs_ladder', 'perf_ladder_fail', 'perf_equil', 'perf_dd',
        'perf_minres', 'perf_nnzL_avg', 'perf_nnzL_max',
        'f1_jdet_calls', 'f1_exact_fb', 'f1_pct', 'f1_nonfinite', 'f1_roots',
        'f1_root_linear', 'has_dump']
with out.open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(f'{len(rows)} runs -> {out}')
