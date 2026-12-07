#!/usr/bin/env python3
"""Quantify the rounded-dense-W2 negatives at b50000 it13/14:
- rigorous dyadic bisection of lambda_min using the exact psd_decision oracle
  (lambda_min(M - tI) sign = sign(lambda_min(M) - t))
- compare with the rounding-noise scale u*lambda_max
- control b85000: exact decisions on the 16 selected blocks/iter (from bits).
"""
import sys, json, struct
sys.path.insert(0, 'scripts')
import numpy as np
from fractions import Fraction as F
from exact_psd import psd_decision, dense_w2_entries
from recon_nt import nt_block, jdet_ref, D
from psd_reconcile import offs

U = 2.0 ** -52
STAGE = 'data/qcqp_ball_s2_b50000/stage'
BJ = 'data/qcqp_ball_s2_b50000/r1/blocks.jsonl'


def block_w(it, bi, s, z):
    off = offs[bi]
    sb = [float(x) for x in s[off:off + D]]
    zb = [float(x) for x in z[off:off + D]]
    r = nt_block(sb, zb)
    w = [x * r['eta'] for x in r['wbar']]
    return w, jdet_ref(w), r


def psd_decision_int(A):
    """psd_decision body but on a ready integer matrix."""
    n = len(A)
    p_prev = 1
    i = 0
    while i < n:
        piv = A[i][i]
        coupled = any(A[i][j] != 0 for j in range(i + 1, n))
        if piv == 0:
            if coupled:
                return 'neg'
            p_prev = 1
            i += 1
            continue
        if piv < 0:
            return 'neg'
        pp = p_prev
        rowi = A[i]
        for j in range(i + 1, n):
            aji = rowi[j]
            rowj = A[j]
            for k in range(j, n):
                rowj[k] = (piv * rowj[k] - aji * rowi[k]) // pp
        p_prev = piv
        i += 1
    return 'psd'


def to_int_scaled(M, mid_f, k_m):
    k = max(mid_f.denominator.bit_length() - 1, k_m)
    S = 1 << k
    A = [[int(F(x) * S) for x in row] for row in M]
    a = int(F(mid_f) * S)
    for i in range(len(A)):
        A[i][i] -= a
    return A


def max_den_k(M):
    k = 0
    for row in M:
        for x in row:
            if x == 0.0:
                continue
            num, den = F(x).as_integer_ratio() if False else F(x).as_integer_ratio()
            k = max(k, den.bit_length() - 1)
    return k


def lam_min_bisect(M, hi0, lo0, steps=30):
    """bisect lambda_min in [lo0, hi0] (float bounds), exact oracle."""
    k_m = max_den_k(M)
    lo = F(lo0)
    hi = F(hi0)
    for _ in range(steps):
        mid = (lo + hi) / 2
        A = to_int_scaled(M, mid, k_m)
        if psd_decision_int(A) == 'psd':
            hi = mid
        else:
            lo = mid
    return lo, hi


def main():
    byit = {}
    for line in open(BJ):
        q = json.loads(line)
        byit.setdefault(q['it'], {})[q['bi']] = q
    print('== b50000 negative-block lambda_min brackets (exact bisection) ==')
    for it in (13, 14):
        s = np.fromfile(f'{STAGE}/it{it}_s', dtype='<f8')
        z = np.fromfile(f'{STAGE}/it{it}_z', dtype='<f8')
        rows = []
        for bi, off in sorted(offs.items()):
            w, det_w, r = block_w(it, bi, s, z)
            M = dense_w2_entries(w, det_w)
            if psd_decision(M) == 'psd':
                continue
            ev = np.linalg.eigvalsh(np.array(M))
            lmax = float(ev[-1])
            lo, hi = lam_min_bisect(M, 0.0, -1e-3 * max(abs(ev).max(), 1e-30),
                                    steps=28)
            lm = float((lo + hi) / 2)
            taub = sum(x * x for x in r['wbar'][1:]) ** 0.5
            kap = (r['wbar'][0] + taub) ** 4
            rows.append((bi, lm, U * lmax, lmax, kap))
        rows.sort(key=lambda t: t[1])
        print(f'it={it}: {len(rows)} neg blocks')
        for bi, lm, noise, lmax, kap in rows[:8]:
            print(f'  bi={bi:3d} lam_min={lm:.3e} u*lmax={noise:.3e} '
                  f'lmax={lmax:.3e} kappa={kap:.3e} |lm|/noise={abs(lm)/noise:.2e}')
        import statistics
        print('  |lam_min| median', f'{statistics.median([abs(r[1]) for r in rows]):.2e}',
              ' u*lmax median', f'{statistics.median([r[2] for r in rows]):.2e}')
        print('  kappa min among neg', f'{min(r[4] for r in rows):.3e}',
              ' kappa max', f'{max(r[4] for r in rows):.3e}')


if __name__ == '__main__':
    main()
