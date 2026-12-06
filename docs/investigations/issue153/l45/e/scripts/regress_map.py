#!/usr/bin/env python3
"""D run 名 → (input cbf, eps) 対応表生成 (E-1 回帰突合用)。

D の verify_all 内の name→入力解決 (エイリアス b50k/b100k/s3100k/b1k と
x_* フォールバック) を再現するが、eps 判定も同じ規則 (run 名に 'b1k' →
1e-10、それ以外 1e-6)。解決不能な run は map から除外し stderr に申告。
"""
import json
import sys
from pathlib import Path

A1 = '/home/whisky/develop/evidence/issue153/l45/a1/inputs'
INPUTS = {
    's2b1000': f'{A1}/qcqp_ball_s2_b1000.cbf',
    's2b50000': f'{A1}/qcqp_ball_s2_b50000.cbf',
    's2b85000': f'{A1}/qcqp_ball_s2_b85000.cbf',
    's2b100000': f'{A1}/qcqp_ball_s2_b100000.cbf',
    's3b100000': f'{A1}/qcqp_ball_s3_b100000.cbf',
    's2b70000': '/home/whisky/develop/evidence/issue153/l45/d/inputs/'
                'qcqp_ball_s2_b70000.cbf',
}
KEYS = sorted(INPUTS, key=len, reverse=True)
ALIAS = {'b50k': 's2b50000', 'b100k': 's2b100000',
         's3100k': 's3b100000', 'b1k': 's2b1000'}


def resolve(name):
    flat = name.replace('_', '').replace('d2', '').replace('d1', '')
    for src, dst in ALIAS.items():
        flat = flat.replace(src, dst)
    if 's2b' not in flat and 's3b' not in flat:
        for k in ('b100000', 'b70000', 'b85000', 'b50000', 'b1000'):
            if k in flat:
                flat = flat.replace(k, 's2' + k)
                break
    for k in KEYS:
        if k in flat:
            return INPUTS[k]
    return None


runs = Path(sys.argv[1])
out = {}
missing = []
for d in sorted(p for p in runs.iterdir() if p.is_dir()):
    if not (d / 'stdout.csv').exists():
        continue
    cbf = resolve(d.name)
    if cbf is None:
        missing.append(d.name)
        continue
    eps = 1e-10 if 'b1k' in d.name.replace('_', '') else 1e-6
    out[d.name] = {'cbf': cbf, 'eps': eps}
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
print(f'mapped={len(out)} missing={missing}', file=sys.stderr)
