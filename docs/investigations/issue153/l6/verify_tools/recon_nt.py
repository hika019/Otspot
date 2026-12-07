#!/usr/bin/env python3
"""Reconstruct production NT scaling (diag/qcqp-153-bench cone.rs, naive path)
from stage checkpoint s/z vectors and verify bit-for-bit vs a1 blocks.jsonl.

Operation order is a literal transcription of:
  jdet:            tail = fold(+, 0.0, [fl(a*a)]);  j = fl(fl(v0*v0) - tail)
  nt_scaling:      ssr=sqrt(ss); sbar_k = fl(sb_k/ssr);
                   dot  = fold(+,0.0,[fl(sbar_k*zbar_k)])
                   gamma= sqrt(fl(fl(1+dot)/2.0))
                   t2 = fl(2*gamma); wbar0=fl(fl(sbar0+zbar0)/t2);
                   wbark=fl(fl(sbar_k-zbar_k)/t2)
                   eta = powf(fl(ss/zz), 0.25)
  w2 det_w:        w_k = fl(wbar_k*eta); det_w = fl(fl(w0*w0) - fold(+,0.0,[fl(wk*wk)]))
"""
import json, struct, math
import numpy as np

D = 27

def jdet_ref(v):
    # v: list of float, production order. Rust fold starting at 0.0.
    tail = 0.0
    for a in v[1:]:
        tail = tail + a * a   # numpy/python float64 == IEEE rn
    return v[0] * v[0] - tail

def nt_block(sb, zb):
    ss = jdet_ref(sb); zz = jdet_ref(zb)
    ssr = math.sqrt(ss); zzr = math.sqrt(zz)
    sbar = [x / ssr for x in sb]
    zbar = [x / zzr for x in zb]
    dot = 0.0
    for a, b in zip(sbar, zbar):
        dot = dot + a * b
    gamma = math.sqrt((1.0 + dot) / 2.0)
    t2 = 2.0 * gamma
    wbar = [(sbar[0] + zbar[0]) / t2]
    for k in range(1, D):
        wbar.append((sbar[k] - zbar[k]) / t2)
    eta = (ss / zz) ** 0.25   # candidate; checked bit-vs-blocks below
    return dict(ss=ss, zz=zz, dot=dot, gamma=gamma, eta=eta,
                wbar=wbar, ssr=ssr, zzr=zzr)

def bits(x):
    return struct.pack('<d', x).hex()

def main(stage_dir, blocks_jsonl, its=(13, 14)):
    # offsets from blocks.jsonl
    offs = {}
    for line in open(blocks_jsonl):
        q = json.loads(line)
        if q['it'] == its[0]:
            offs[q['bi']] = (q['off'], q['d'], q)
        if q['it'] > its[-1]:
            break
    byit = {}
    for line in open(blocks_jsonl):
        q = json.loads(line)
        byit.setdefault(q['it'], {})[q['bi']] = q
    for it in its:
        s = np.fromfile(f'{stage_dir}/it{it}_s', dtype='<f8')
        z = np.fromfile(f'{stage_dir}/it{it}_z', dtype='<f8')
        nmatch = {'ss': 0, 'zz': 0, 'dot': 0, 'gamma': 0, 'eta': 0,
                  'w0bar': 0, 'det_w': 0}
        mismatches = []
        for bi, (off, d, _) in sorted(offs.items()):
            ref = byit[it][bi]
            assert d == D
            sb = [float(x) for x in s[off:off + d]]
            zb = [float(x) for x in z[off:off + d]]
            r = nt_block(sb, zb)
            w = [x * r['eta'] for x in r['wbar']]
            det_w = jdet_ref(w)
            vals = dict(ss=r['ss'], zz=r['zz'], dot=r['dot'],
                        gamma=r['gamma'], eta=r['eta'], w0bar=r['wbar'][0],
                        det_w=det_w)
            for k, v in vals.items():
                refv = {'ss': 'js', 'zz': 'jz'}.get(k, k)
                if bits(v) == bits(ref[refv]):
                    nmatch[k] += 1
                elif len(mismatches) < 5:
                    mismatches.append((it, bi, k, v, ref[refv]))
        print(f'it={it} n_blocks={len(offs)} bitmatch/400:', nmatch)
        for m in mismatches:
            print('  MISMATCH', m)

if __name__ == '__main__':
    main('data/qcqp_ball_s2_b50000/stage',
         'data/qcqp_ball_s2_b50000/r1/blocks.jsonl', its=(8, 11, 13, 14))
