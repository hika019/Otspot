#!/usr/bin/env python3
"""Exact inertia for symmetric dyadic matrices.

Correct replacement for the Bareiss-restart oracle (exact_psd.psd_decision),
whose zero-pivot restart breaks the exact-division invariant and whose
bisection wrapper returned bracket artifacts (all |lam_min| pinned to
1e-3*lam_max = the initial lo bracket).

Method: symmetric congruence elimination with 1x1 / 2x2 pivots
(Bunch-Kaufman structure) over exact Fractions.
  * 1x1 pivot p = A[i][i] != 0: contributes sign(p) to the inertia;
    Schur update A'[j][k] = A[j][k] - A[j][i]A[i][k]/p.
  * all diagonals zero, offdiag b = A[i][j] != 0: 2x2 block
    B = [[0,b],[b,d]], det(B) = -b^2 < 0 -> exactly one negative and one
    positive eigenvalue; eliminate both by the 2x2 Schur update
    A'[k][k'] = A[k][k'] - A[k][:2] B^{-1} A[:2][k'].
  * all remaining entries zero: nullity.
Congruence preserves inertia (Sylvester). All arithmetic exact (Fractions
over dyadic inputs).
"""
from fractions import Fraction as F


def inertia_exact(M):
    n = len(M)
    A = [[F(x) for x in row] for row in M]
    alive = list(range(n))          # remaining indices
    nneg = npos = nzero = 0

    def entry(r, c):
        # upper triangle is authoritative; lower side is never updated
        return A[r][c] if r <= c else A[c][r]

    while alive:
        # --- 1x1 pivot: first nonzero diagonal
        piv = None
        for i in alive:
            if A[i][i] != 0:
                piv = i
                break
        if piv is not None:
            p = A[piv][piv]
            npos += (p > 0)
            nneg += (p < 0)
            rest = [j for j in alive if j != piv]
            for j in rest:
                aji = entry(j, piv)
                if aji == 0:
                    continue
                rowj = A[j]
                for k in rest:
                    if k < j:
                        continue
                    pk = entry(piv, k)
                    if pk != 0:
                        rowj[k] -= aji * pk / p
            alive = rest
            continue
        # --- 2x2 pivot: all diagonals zero, some offdiagonal nonzero
        pr = None
        m = len(alive)
        for x in range(m):
            i = alive[x]
            for y in range(x + 1, m):
                j = alive[y]
                if entry(i, j) != 0:
                    pr = (i, j)
                    break
            if pr:
                break
        if pr is None:
            nzero += m
            break
        i, j = pr
        b = entry(i, j)
        d = A[j][j]                     # == 0 by construction here
        # B = [[0,b],[b,d]]: det = -b^2 < 0 -> one neg, one pos eigenvalue
        nneg += 1
        npos += 1
        detB = -b * b                   # det(B), nonzero
        # Binv = [[d, -b], [-b, 0]] / detB  for general d:
        # inv([[a,b],[b,d]]) = [[d,-b],[-b,a]]/det with a=0
        rest = [k for k in alive if k not in (i, j)]
        col_i = [entry(k, i) for k in rest]
        col_j = [entry(k, j) for k in rest]
        # A'[k][k'] = A[k][k'] - [ci cj] Binv [ci cj]^T
        #           = A - ( d*ci^2 - 2*b*ci*cj + 0*cj^2 ) / detB
        for aidx in range(len(rest)):
            k = rest[aidx]
            if col_i[aidx] == 0 and col_j[aidx] == 0:
                continue
            rowk = A[k]
            for bidx in range(aidx, len(rest)):
                kp = rest[bidx]
                ci, cj = col_i[aidx], col_j[aidx]
                ci2, cj2 = col_i[bidx], col_j[bidx]
                num = d * ci * ci2 - b * (ci * cj2 + cj * ci2)
                if num != 0:
                    rowk[kp] -= num / detB
        alive = rest
    return nneg, npos, nzero


def inertia_neg(M):
    """True iff the exact symmetric matrix M has >=1 negative eigenvalue."""
    return inertia_exact(M)[0] > 0


if __name__ == '__main__':
    import numpy as np
    import random
    rng = random.Random(153)
    bad = 0
    for trial in range(400):
        n = rng.choice([1, 2, 3, 4, 5, 8])
        s = 10.0 ** rng.randint(-8, 8)
        A = [[float(rng.gauss(0, 1) * s) for _ in range(n)] for _ in range(n)]
        M = [[A[i][j] if i <= j else A[j][i] for j in range(n)]
             for i in range(n)]
        M = [[M[i][j] for i in range(j + 1)] + [0.0] * (n - j - 1)
             for j in range(n)]
        M = [[(M[i][j] if j >= i else M[j][i]) for j in range(n)]
             for i in range(n)]
        ev = np.linalg.eigvalsh(np.array(M))
        tol = 1e-9 * max(abs(ev).max(), 1e-300)
        nneg_ref = int((ev < -tol).sum())
        ambiguous = bool(((ev > -tol) & (ev < tol)).any())
        nneg = inertia_exact([[M[i][j] for j in range(n)] for i in range(n)])[0]
        if not ambiguous and nneg != nneg_ref:
            bad += 1
            print('DISAGREE', n, nneg, nneg_ref, ev)
    # structured cases
    struct = [
        ('zero-eig PSD', [[1.0, 1.0], [1.0, 1.0]], 0),
        ('diag zero', [[0.0, 0.0], [0.0, 1.0]], 0),
        ('offdiag only', [[0.0, 1.0], [1.0, 0.0]], 1),
        ('offdiag 3x3', [[0.0, 1.0, 0.0], [1.0, 0.0, 2.0], [0.0, 2.0, 0.0]], 1),
        ('all zero', [[0.0, 0.0], [0.0, 0.0]], 0),
        ('PSD rank1 big', [[4.0, 2.0], [2.0, 1.0]], 0),
        ('tiny neg', [[1e-9, 0.0], [0.0, -2e-12]], 1),
    ]
    for name, M, want in struct:
        got = inertia_exact(M)[0]
        ok = got == want
        print(f'  {name}: nneg={got} want={want} {"OK" if ok else "FAIL"}')
        if not ok:
            bad += 1
    print('bad:', bad)
