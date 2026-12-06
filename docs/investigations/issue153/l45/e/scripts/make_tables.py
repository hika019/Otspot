#!/usr/bin/env python3
"""WP-E: run dirs (d-style meta/stdout) + 検証 jsonl → フェーズ CSV。
Usage: make_tables.py RUNS_DIR VERIFY_JSONL OUT_CSV
"""
import csv
import json
import re
import sys
from pathlib import Path

runs = Path(sys.argv[1])
ver = {}
p = Path(sys.argv[2])
if p.exists():
    for line in open(p):
        r = json.loads(line)
        ver[r['run']] = r
out = Path(sys.argv[3])
keys = ['run', 'problem', 'status', 'objective', 'iters', 'solver_time_sec',
        'wall', 'rss_kb', 'perf_factor_calls', 'perf_factor_ms',
        'perf_rungs_ladder', 'perf_ladder_fail', 'perf_equil', 'perf_dd',
        'perf_minres', 'perf_nnzL_avg', 'perf_nnzL_max', 'rc',
        'has_dump', 'verified', 'verified_eps', 'rp_inf', 'rd_inf',
        'rp_rel_l2', 'rd_rel_l2', 'sz', 'pobj', 'dobj', 'sz_identity',
        's_eq_maxabs', 'z_free_maxabs', 's_soc_margin_min', 's_soc_head_min',
        's_qr_margin_min', 'z_qr_margin_min', 'clarabel_obj', 'clarabel_status',
        'oracle_rel', 'gate_mode', 'dump_layout', 'x_min_Lplus',
        'coord_soc_margin_min', 'coord_qr_margin_min', 'error']
rows = []
for d in sorted(runs.iterdir() if runs.exists() else []):
    so = d / 'stdout.csv'
    if not so.exists():
        continue
    lines = [l for l in so.read_text().splitlines()
             if l and not l.startswith('problem,')]
    rec = {'run': d.name}
    if lines:
        pr = lines[-1].split(',')
        rec.update(problem=pr[0], status=pr[1],
                   objective=pr[2] if len(pr) > 2 else '',
                   iters=pr[3] if len(pr) > 3 else '',
                   solver_time_sec=pr[4] if len(pr) > 4 else '')
    txt = (d / 'meta.txt').read_text() if (d / 'meta.txt').exists() else ''
    m = re.search(r'Maximum resident set size \(kbytes\): (\d+)', txt)
    if m:
        rec['rss_kb'] = m.group(1)
    m = re.search(r'Elapsed \(wall clock\) time[^:]*: (\S+)', txt)
    if m:
        rec['wall'] = m.group(1)
    m = re.search(r'^rc=(\S+)', txt, re.M)
    if m:
        rec['rc'] = m.group(1)
    m = re.search(r'\[q153p\] \S+ (factor_calls=\S+) (factor_ms=\S+) '
                  r'(rungs_ladder=\S+) (ladder_fail=\S+) (equil=\S+) '
                  r'(dd=\S+) (minres=\S+) (nnzL_avg=\S+) (nnzL_max=\S+)', txt)
    if m:
        for k, g in zip(keys[8:17], m.groups()):
            rec[k] = g.split('=')[1]
    rec['has_dump'] = str((d / 'dump.txt.unscaled').exists()).lower()
    v = ver.get(d.name, {})
    for k in ('verified', 'verified_eps', 'rp_inf', 'rd_inf', 'rp_rel_l2',
              'rd_rel_l2', 'sz', 'pobj', 'dobj', 'sz_identity',
              's_eq_maxabs', 'z_free_maxabs', 's_soc_margin_min',
              's_soc_head_min', 's_qr_margin_min', 'z_qr_margin_min',
              'clarabel_obj', 'clarabel_status', 'oracle_rel', 'error'):
        if k in v:
            rec[k] = v[k]
    rows.append(rec)
with out.open('w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(f'{len(rows)} runs -> {out}')
