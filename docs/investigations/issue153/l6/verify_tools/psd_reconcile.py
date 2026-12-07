#!/usr/bin/env python3
"""Item-2 reconciliation: b50000 negative-Rayleigh counts under 4 definitions.

  A: stored det_w < 0                     (scalar calibration, a1 det_w field)
  B: rounded dense W^2 (f64 entries, exact arithmetic) NOT PSD   <-- progress claim
  Bf: same, fused (mul_add) entry formation variant
  C: exact-real P(w) with the stored w bits NOT PSD (Fraction jdet(w) <= 0)
  E: numpy f64 eigvalsh(M~) < 0 (non-exact numeric check)

Data: stage checkpoints it0..it14 (full s/z vectors), NT reconstructed
bit-exactly (validated by recon_nt.py)."""
import json, sys, time
sys.path.insert(0, 'scripts')
import numpy as np
from fractions import Fraction as F
from exact_psd import psd_decision, dense_w2_entries
from recon_nt import nt_block, jdet_ref, D

STAGE = 'data/qcqp_ball_s2_b50000/stage'
BJ = 'data/qcqp_ball_s2_b50000/r1/blocks.jsonl'

# offsets
offs = {}
for line in open(BJ):
    q = json.loads(line)
    if q['it'] == 0:
        offs[q['bi']] = q['off']

def f64_probe_neg(M, rng_seed, nprobe=1):
    """f64 Rayleigh-quotient probes: q = x.(Mx)/(x.x) computed in float64.
    Returns number of probes with q < 0."""
    import random
    rnd = random.Random(rng_seed)
    d = len(M)
    neg = 0
    for _ in range(nprobe):
        x = [rnd.gauss(0, 1) for _ in range(d)]
        # naive f64 quadratic form: y = M x, q = x·y
        y = [sum(M[i][j] * x[j] for j in range(d)) for i in range(d)]
        q = sum(x[i] * y[i] for i in range(d))
        xx = sum(xi * xi for xi in x)
        if q / xx < 0.0:
            neg += 1
    return neg


def analyse(it, do_exact=True, do_fused=False):
    s = np.fromfile(f'{STAGE}/it{it}_s', dtype='<f8')
    z = np.fromfile(f'{STAGE}/it{it}_z', dtype='<f8')
    cnt = dict(det_w_neg=0, dense_exact_neg=0, dense_fused_neg=0,
               exact_real_neg=0, eig_f64_neg=0, probe10_f64_neg_blocks=0)
    detail = []
    for bi, off in sorted(offs.items()):
        sb = [float(x) for x in s[off:off + D]]
        zb = [float(x) for x in z[off:off + D]]
        r = nt_block(sb, zb)
        eta = r['eta']
        w = [x * eta for x in r['wbar']]
        det_w = jdet_ref(w)
        if det_w < 0:
            cnt['det_w_neg'] += 1
        # C: exact jdet(w) on stored w bits
        jw = sum(F(x) * F(x) for x in [w[0]]) - sum(F(x) * F(x) for x in w[1:])
        if jw <= 0:
            cnt['exact_real_neg'] += 1
        M = dense_w2_entries(w, det_w)
        ev = np.linalg.eigvalsh(np.array(M))
        if ev[0] < 0:
            cnt['eig_f64_neg'] += 1
        if f64_probe_neg(M, bi * 977 + it) > 0:
            cnt['probe10_f64_neg_blocks'] += 1
        if do_exact:
            dec = psd_decision(M)
            if dec == 'neg':
                cnt['dense_exact_neg'] += 1
                detail.append((bi, det_w, float(ev[0])))
        if do_fused:
            Mf = dense_w2_entries(w, det_w, fused=True)
            dec = psd_decision(Mf)
            if dec == 'neg':
                cnt['dense_fused_neg'] += 1
    return cnt, detail

if __name__ == '__main__':
    its = [int(a) for a in sys.argv[1:]] or list(range(15))
    for it in its:
        t0 = time.time()
        cnt, detail = analyse(it, do_exact=True, do_fused=(it in (13, 14)))
        print(it, cnt, f'[{time.time()-t0:.1f}s]')
        if detail and it in (13, 14):
            print('   neg blocks (bi, det_w, eig_f64_min):',
                  [(b, f'{d:.3e}', f'{e:.3e}') for b, d, e in detail[:12]],
                  '...' if len(detail) > 12 else '')
