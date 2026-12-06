#!/usr/bin/env python3
"""Item-2 reconciliation v2: b50000 "400 blocks / 30 negative Rayleigh"
claim vs a1 blocks.jsonl, under every distinguishable definition, using the
CORRECT exact inertia oracle (exact_inertia.inertia_exact; the earlier
exact_psd.psd_decision had a Bareiss zero-pivot restart that broke the
exact-division invariant -> false 'neg' verdicts).

Definitions counted per iteration (400 blocks):
  D1  stored det_w < 0                          (scalar calibration)
  D2  exact W^2 = 2ww^T - det_w J, EXACT arithmetic (w bits, det scalar)
  D3  rounded dense W^2, non-fused entries fl(fl(2*w_r)*w_c - det*j_rc)
  D4  rounded dense W^2, fused entries fl(fma(2*w_r, w_c, -det*j_rc))
  D5  numpy f64 eigvalsh(M_rounded) < 0
  D6  instrumented closed form w2_min_eig < 0 (stored field), plus ==0
  D7  exact jdet(w) <= 0 on stored w bits
plus: noise-level classification of D3/D4 negatives (Weyl bound vs
exact Rayleigh quotient of numpy eigenvector).
"""
import json, sys, time
sys.path.insert(0, 'scripts')
import numpy as np
from fractions import Fraction as F
from exact_inertia import inertia_exact
from recon_nt import nt_block, jdet_ref, D

U = 2.0 ** -52
STAGE = 'data/qcqp_ball_s2_b50000/stage'
BJ = 'data/qcqp_ball_s2_b50000/r1/blocks.jsonl'


def entries(w, det_w, fused=False):
    d = len(w)
    M = [[0.0] * d for _ in range(d)]
    if fused:
        import ctypes
        _libm = ctypes.CDLL('libm.so.6')
        _libm.fma.restype = ctypes.c_double
        _libm.fma.argtypes = [ctypes.c_double] * 3
        fma = _libm.fma
    for c in range(d):
        for r in range(c + 1):
            j = 0.0 if r != c else (1.0 if r == 0 else -1.0)
            v = (fma(2.0 * w[r], w[c], -det_w * j) if fused
                 else 2.0 * w[r] * w[c] - det_w * j)
            M[r][c] = v
            M[c][r] = v
    return M


offs = {}
for line in open(BJ):
    q = json.loads(line)
    if q['it'] == 0:
        offs[q['bi']] = q['off']


def rref(M, x):
    """exact Rayleigh quotient x^T M x / x^T x, dyadic x, exact M."""
    n = len(M)
    xf = [F(v) for v in x]
    q = F(0)
    for i in range(n):
        if xf[i] == 0:
            continue
        s = F(0)
        for jj in range(n):
            if M[i][jj] != 0.0 and xf[jj] != 0:
                s += F(M[i][jj]) * xf[jj]
        q += xf[i] * s
    xx = sum(v * v for v in xf)
    return q / xx


def main(its):
    print('== b50000 psd reconcile v2 (correct exact oracle) ==')
    byit = {}
    for line in open(BJ):
        q = json.loads(line)
        byit.setdefault(q['it'], {})[q['bi']] = q
    t00 = time.time()
    for it in its:
        s = np.fromfile(f'{STAGE}/it{it}_s', dtype='<f8')
        z = np.fromfile(f'{STAGE}/it{it}_z', dtype='<f8')
        cnt = dict(D1=0, D2=0, D3=0, D4=0, D5=0, D6=0, D6zero=0, D7=0)
        details = []
        for bi, off in sorted(offs.items()):
            ref = byit[it][bi]
            sb = [float(x) for x in s[off:off + D]]
            zb = [float(x) for x in z[off:off + D]]
            r = nt_block(sb, zb)
            w = [x * r['eta'] for x in r['wbar']]
            det_w = jdet_ref(w)
            if det_w < 0:
                cnt['D1'] += 1
            jw = F(w[0]) * F(w[0]) - sum(F(x) * F(x) for x in w[1:])
            if jw <= 0:
                cnt['D7'] += 1
            if ref['w2_min_eig'] < 0:
                cnt['D6'] += 1
            elif ref['w2_min_eig'] == 0:
                cnt['D6zero'] += 1
            M2 = entries(w, det_w, fused=False)   # exact arithmetic object
            # D2: exact 2 w w^T - det J -> compare via analytic + oracle
            # (analytic: orth eigenvalues det_w, 2x2 a+-sqrt(a^2-det^2))
            a = w[0] * w[0] + sum(x * x for x in w[1:])
            # exact check with oracle (float entries of exact products are
            # in general NOT representable: build via Fractions is needed.
            # Do oracle on Fraction matrix directly:
            d = len(w)
            wf = [F(x) for x in w]
            detf = F(det_w)
            Mx = [[(2 * wf[r] * wf[c] - detf * (F(1) if r == c and r == 0
                    else (F(-1) if r == c else F(0))))
                   for c in range(d)] for r in range(d)]
            if inertia_exact(Mx)[0] > 0:
                cnt['D2'] += 1
            M3 = M2
            neg3 = inertia_exact(M3)[0] > 0
            if neg3:
                cnt['D3'] += 1
            M4 = entries(w, det_w, fused=True)
            neg4 = inertia_exact(M4)[0] > 0
            if neg4:
                cnt['D4'] += 1
            ev = np.linalg.eigvalsh(np.array(M3))
            if ev[0] < 0:
                cnt['D5'] += 1
            if neg3 or neg4:
                ev2, vec = np.linalg.eigh(np.array(M3))
                rq = rref(M3 if neg3 else M4, list(vec[:, 0]))
                Mref = M3 if neg3 else M4
                mx = max(abs(x) for row in Mref for x in row)
                details.append(dict(
                    bi=bi, det_w=det_w, lam_np=float(ev2[0]),
                    rq_exact=float(rq), weyl=float(-D * U * mx),
                    naive=neg3, fused=neg4))
        print(f'it={it}: {cnt}  neg_detail={len(details)} '
              f'[{time.time()-t00:.0f}s]')
        for dd in details:
            print('   ', {k: (f'{v:.4e}' if isinstance(v, float)
                              else v) for k, v in dd.items()})
    print(f'total {time.time()-t00:.0f}s')


if __name__ == '__main__':
    its = [int(a) for a in sys.argv[1:]] or list(range(15))
    main(its)
