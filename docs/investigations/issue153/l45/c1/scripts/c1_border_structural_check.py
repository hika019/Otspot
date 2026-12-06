"""Structural validation of the rank-1 border KKT builder vs the dense W^2
system (C-1 §2 numerical proof fixture, well-conditioned synthetic state).

Checks, in exact (mpmath) arithmetic:
  (a) Schur elimination of [aux_u, aux_v] from the border matrix reproduces
      the dense augmented matrix on the [dx, dz] core to rounding of the
      float-stored entries (equality of the *reals represented* by f64).
  (b) Solving border-full vs Schur-reduced gives identical (dx, dz).
  (c) Identity I + 2 wbar wbar^T - 2 e0 e0^T == 2 w w^T - jdet(w) J / eta^2
      holds exactly when jdet(wbar)=1 is enforced; measure the f64 gap.
"""
import sys
import os
import math
import random
import numpy as np
import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2_checkpoint_replay as C  # noqa: E402

mp.mp.dps = 60


def col(vals):
    v = mp.matrix(len(vals), 1)
    for i, x in enumerate(vals):
        v[i] = mp.mpf(x)
    return v


def main():
    rng = np.random.default_rng(7)
    blk_l, soc = 4, [6, 5]
    m = blk_l + sum(soc)
    s = np.array([1.0] * blk_l + [2.0] * sum(soc)) + 0.1 * rng.random(m)
    z = np.array([1.5] * blk_l + [1.5] * sum(soc)) + 0.1 * rng.random(m)
    for off in (blk_l, blk_l + 6):
        s[off] += 3.0
        z[off] += 3.0
    g = rng.standard_normal((m, blk_l))
    g = np.where(rng.random((m, blk_l)) < 0.5, 0.0, g)
    gtrip = [(int(r), int(c), float(g[r, c])) for r in range(m)
             for c in range(blk_l) if g[r, c] != 0]
    nt = C.NTf64(blk_l, soc, list(s), list(z))
    assert nt.dead() is None
    Ad, tot_d, n_e_d, _, _ = C.build_kkt_matrix(
        nt, blk_l, soc, 'dense_baseline', gtrip, 1e-10, False)
    Ab, tot_b, n_e_b, _, nb = C.build_kkt_matrix(
        nt, blk_l, soc, 'dense_baseline', gtrip, 1e-10, True)
    Ad, Ab = np.array(Ad), np.array(Ab)
    core_b = list(range(blk_l)) + list(range(n_e_b, n_e_b + m))
    aux = list(range(blk_l, n_e_b)) + list(range(n_e_b + m, tot_b))
    core_d = list(range(blk_l)) + list(range(n_e_d, n_e_d + m))
    core = core_b  # border-side ordering for reporting
    P = Ab[np.ix_(core_b + aux, core_b + aux)]
    nc, na = len(core), len(aux)
    Pcc, Pca, Paa = P[:nc, :nc], P[:nc, nc:], P[nc:, nc:]
    # Paa = diag(+1..+1, -1..-1) exactly -> Paa^{-1} == Paa; Schur step is
    # exact sign flips/outer products on float-stored entries.
    S = Pcc - Pca @ Paa @ Pca.T
    Dcore = Ad[np.ix_(core_d, core_d)]
    err = np.max(np.abs(S - Dcore))
    scale = np.max(np.abs(Dcore))
    print(f'(a) Schur(border) - dense : maxdiff={err:.3e} scale={scale:.3e}')

    random.seed(3)
    rc = [random.uniform(-1, 1) for _ in range(m)]
    wrc = nt.apply_w(rc)
    rhs_d = np.zeros(tot_d)
    for i in range(blk_l):
        rhs_d[i] = -0.3 * (i + 1)
    for i in range(m):
        rhs_d[n_e_d + i] = -(0.2 * (i + 1)) - wrc[i]
    rhs_b = np.zeros(tot_b)
    for i in range(blk_l):
        rhs_b[i] = rhs_d[i]
    for i in range(m):
        rhs_b[n_e_b + i] = rhs_d[n_e_d + i]
    rb = rhs_b[core + aux]
    sol = np.array([float(v) for v in mp.lu_solve(
        mp.matrix(S.tolist()), col(rb[:nc]))])
    sb = mp.lu_solve(mp.matrix(Ab.tolist()), col(rhs_b.tolist()))
    sb_core = np.array([float(sb[i]) for i in core])
    print(f'(b) border-full vs reduced: maxdiff='
          f'{np.max(np.abs(sb_core - sol)):.3e} scale='
          f'{np.max(np.abs(sol)):.3e}')

    # (c) identity gap jdet(wbar)-1 -> border vs dense W^2
    for bi, sc in enumerate(nt.soc):
        wb = sc['wbar']
        eta = sc['eta']
        jd = wb[0] * wb[0] - sumfold(wb[1:])
        d = len(wb)
        border = [[eta * eta * ((1 if i == j else 0) + 2 * wb[i] * wb[j]
                                - (2 if i == j == 0 else 0))
                   for j in range(d)] for i in range(d)]
        w = [v * eta for v in wb]
        dw = w[0] * w[0] - sumfold(w[1:])
        dense = [[2 * w[i] * w[j] - dw * ((1 if i == j == 0 else
                                          (-1 if i == j else 0)))
                  for j in range(d)] for i in range(d)]
        diff = max(abs(border[i][j] - dense[i][j])
                   for i in range(d) for j in range(d))
        print(f'(c) cone{bi}: jdet(wbar)-1={jd - 1.0:.3e} '
              f'dense-vs-border W2 maxdiff={diff:.3e} scale='
              f'{max(abs(v) for r in dense for v in r):.3e}')


def sumfold(vs):
    t = 0.0
    for v in vs:
        t += v * v
    return t


main()
