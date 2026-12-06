#!/usr/bin/env python3
"""C-1: symbolic/mathematical verification of the rank-1 border KKT
representation vs the dense W^2 representation (Otspot issue #153, L5).

Verifies, WITHOUT relying on the Rust code being correct:
  (1) P(w) = 2 w w^T - jdet(w) J  ==  eta^2 (I + u u^T - v v^T),
      u = sqrt(2) wbar, v = sqrt(2) e0, w = eta*wbar, jdet(wbar)=1.
  (2) bordered system (aux_u corner +1, aux_v corner -1) Schur-eliminates to
      EXACTLY the dense system: equal solutions (dx,dz), det ratio 1.
  (3) RHS/inertia: inertia shifts by (+1,+n_border / -1,*n_border).
  (4) direction recovery: ds primal form == complementarity form at the exact
      solution.
  (5) jdet -> 0 asymptotics of the border factors (blowup rate).
Outputs JSON to stdout/evidence dir.
"""
import json
import sympy as sp

OUT = {}

# ---------------------------------------------------------------- (1) identity
def check_identity():
    r = {}
    d = 3
    w1, w2, eta = sp.symbols('w1 w2 eta', real=True)
    # wbar0 = sqrt(1 + w1^2 + w2^2) enforces jdet(wbar) = 1 exactly
    w0 = sp.sqrt(1 + w1**2 + w2**2)
    wbar = sp.Matrix([w0, w1, w2])
    w = eta * wbar
    J = sp.diag(1, -1, -1)
    jdet = (w * w.T)[0] if False else (w[0]**2 - sum(x**2 for x in w[1:]))
    P = 2 * (w * w.T) - jdet * J
    u = sp.sqrt(2) * wbar
    v = sp.sqrt(2) * sp.Matrix([1, 0, 0])
    I = sp.eye(3)
    Q = eta**2 * (I + u * u.T - v * v.T)
    diff = sp.simplify(P - Q)
    r['identity_simplified_zero'] = all(x == 0 for x in diff)
    # also the det-free expansion P = eta^2(I + 2 wbar wbar^T - 2 e0 e0^T)
    e0 = sp.Matrix([1, 0, 0])
    Q2 = eta**2 * (I + 2 * wbar * wbar.T - 2 * e0 * e0.T)
    r['identity_alt_zero'] = all(x == 0 for x in sp.simplify(P - Q2))
    # general d with unconstrained wbar: P(w) uses its OWN det (no eta^2 assumption)
    a0, a1, a2 = sp.symbols('a0 a1 a2')
    a = sp.Matrix([a0, a1, a2])
    ja = a[0]**2 - a[1]**2 - a[2]**2
    Pa = 2 * (a * a.T) - ja * sp.diag(1, -1, -1)
    # eigen-form closed form: P(w) = lam_+^2 c+c+^T + lam_-^2 c-c-^T
    #                              + jdet(w)(I - c+c+^T - c-c-^T)
    nrm = sp.sqrt(a1**2 + a2**2)
    lam_p, lam_m = a0 + nrm, a0 - nrm
    ehat = sp.Matrix([0, a1 / nrm, a2 / nrm])
    cp = (sp.Matrix([1, 0, 0]) + ehat) / sp.sqrt(2)
    cm = (sp.Matrix([1, 0, 0]) - ehat) / sp.sqrt(2)
    I3 = sp.eye(3)
    Pe = (lam_p**2) * (cp * cp.T) + (lam_m**2) * (cm * cm.T) \
        + ja * (I3 - cp * cp.T - cm * cm.T)
    Pe_num = Pe.evalf(40).subs({a0: sp.sqrt(sp.Rational(13, 5)),
                                a1: sp.Rational(2, 3), a2: sp.Rational(4, 7)})
    Pa_num = Pa.evalf(40).subs({a0: sp.sqrt(sp.Rational(13, 5)),
                                a1: sp.Rational(2, 3), a2: sp.Rational(4, 7)})
    r['identity_eigendecomp_maxdiff_40dp'] = float(
        max(abs(x) for x in (Pe_num - Pa_num)))
    # PD of P(w) when jdet(w)>0: eigenvalues lam_+^2, lam_-^2, jdet(w) > 0
    r['identity_eigendecomp_positive'] = 'lam_pm^2>0, jdet>0 by construction'
    OUT['1_identity'] = r


# --------------------------------------------------- (2) Schur equivalence
def build_bordered(D, G, eta, wbar, dense_P=None):
    """Original layout [dx, aux_u | dy(empty) | dz, aux_v]. p=0."""
    n, m = D.shape[0], G.shape[0]
    d = len(wbar)
    tot = n + 1 + m + 1
    M = sp.zeros(tot, tot)
    M[:n, :n] = D
    M[n, n] = 1  # aux_u corner +1
    M[n + 1:n + 1 + m, :n] = G
    M[:n, n + 1:n + 1 + m] = G.T
    # border core diag -eta^2 I
    for k in range(m):
        M[n + 1 + k, n + 1 + k] = -eta**2
    eu = eta * sp.sqrt(2) * wbar  # coupling col aux_u (full support on the cone rows)
    ev = sp.zeros(m, 1)
    ev[0] = eta * sp.sqrt(2)
    for k in range(d):
        M[n + 1 + k, n] = eu[k]
        M[n, n + 1 + k] = eu[k]
    M[n + 1, n + 1 + m] = ev[0]
    M[n + 1 + m, n + 1] = ev[0]
    M[n + 1 + m, n + 1 + m] = -1  # aux_v corner -1
    return M


def build_dense(D, G, Pmat):
    n, m = D.shape[0], G.shape[0]
    M = sp.zeros(n + m, n + m)
    M[:n, :n] = D
    M[n:, :n] = G
    M[:n, n:] = G.T
    M[n:, n:] = -Pmat
    return M


def eig_sign(M):
    import numpy as np
    ev = np.linalg.eigvalsh(np.array(M.tolist(), dtype=float))
    scale = max(abs(ev).max(), 1e-300) * 1e-9
    return (int((ev > scale).sum()), int((ev < -scale).sum()),
            int((abs(ev) <= scale).sum()))


def check_schur():
    r = {}
    # rational random instances (probability-1 argument): n=2, cone d=3, m=d
    ok_sol, ok_det, inertia_pairs = True, True, []
    for trial in range(6):
        n, d = 2, 3
        delta = sp.Rational(trial + 2, 5)
        D = delta * sp.eye(n)
        G = sp.Matrix([[sp.Rational(__import__('random').Random(100 + trial * 10 + i * 3 + j)
                                    .randint(-9, 9), 11)
                        for j in range(n)] for i in range(d)])
        # random wbar with jdet = 1: parametrize
        w1 = sp.Rational(__import__('random').Random(200 + trial).randint(-4, 9), 9)
        w2 = sp.Rational(__import__('random').Random(300 + trial).randint(-4, 9), 9)
        w0 = sp.sqrt(1 + w1**2 + w2**2)
        wbar = sp.Matrix([w0, w1, w2])
        eta = sp.Rational(trial + 3, 4)
        w = eta * wbar
        J = sp.diag(1, -1, -1)
        jd = w[0]**2 - sum(x**2 for x in w[1:])
        Pmat = 2 * (w * w.T) - jd * J
        Mb = build_bordered(D, G, eta, wbar)
        Md = build_dense(D, G, Pmat)
        # random rhs [f; g; 0; 0]
        rng = __import__('random').Random(500 + trial)
        f = sp.Matrix([sp.Rational(rng.randint(-9, 9), 13) for _ in range(n)])
        g = sp.Matrix([sp.Rational(rng.randint(-9, 9), 13) for _ in range(d)])
        rhs_b = sp.Matrix(list(f) + [0] + list(g) + [0])
        rhs_d = sp.Matrix(list(f) + list(g))
        sol_b = Mb.solve(rhs_b)
        sol_d = Md.solve(rhs_d)
        dx_b, dz_b = sol_b[:n], sol_b[n + 1:n + 1 + d]
        if any(sp.simplify(x - y) != 0 for x, y in zip(list(dx_b) + list(dz_b),
                                                      list(sol_d[:n]) + list(sol_d[n:]))):
            ok_sol = False
        dtr = sp.simplify(Mb.det() / Md.det())
        if dtr != -1:  # det(border) = det(dense) * (+1) * (-1)
            ok_det = False
        inertia_pairs.append((eig_sign(Md), eig_sign(Mb)))
    r['solutions_equal'] = ok_sol
    r['det_ratio_is_-1'] = ok_det
    r['inertia_dense_vs_border'] = [list(map(str, a)) + list(map(str, b))
                                    for a, b in inertia_pairs]
    # (4) ds recovery: primal form vs complementarity form at exact solution
    # rows: G dx + ds = -rz ; W^-1 ds + W dz = rc ; dx-row: delta dx + G^T dz = -rx
    # Show algebraically: from KKT dz row G dx - W^2 dz = -rz - W rc, and
    # ds := W(rc - W dz):  G dx + ds = G dx + W rc - W^2 dz = -rz  (primal form)
    r['ds_recovery_note'] = ('ds=W(rc-Wdz) => Gdx+ds = Gdx+Wrc-W^2dz = -rz '
                             'iff dz-row holds; verified numerically next.')
    # numeric spot check: What (arrow+rank-1, code's closed form) is built from
    # wbar (the eta=1 NT point, jdet(wbar)=1); W = eta*What must satisfy
    # W*W == P(w) with w = eta*wbar. Symbolic simplify does not close over
    # sqrt(1+w1^2+w2^2), so evaluate at 40 dp at the trial point.
    wb0s, wb1s, wb2s = wbar
    What = sp.Matrix([[wb0s, wb1s, wb2s],
                      [wb1s, 1 + wb1s**2 / (1 + wb0s), wb1s * wb2s / (1 + wb0s)],
                      [wb2s, wb1s * wb2s / (1 + wb0s), 1 + wb2s**2 / (1 + wb0s)]])
    W = eta * What
    num = {w1: sp.Rational(11, 23), w2: sp.Rational(-7, 13),
           eta: sp.Rational(3, 2)}
    dnum = (W * W - Pmat).evalf(40).subs(num)
    r['What_squared_equals_P_maxdiff_40dp'] = float(max(abs(x) for x in dnum))
    OUT['2_schur'] = r


# -------------------------------------------- (5) jdet -> 0 asymptotics
def check_boundary_asymptotics():
    eps = sp.Symbol('eps', positive=True)
    # s -> boundary along (1+eps, 1, 0); z fixed interior (2,1,0)
    s = sp.Matrix([1 + eps, 1, 0])
    z = sp.Matrix([2, 1, 0])
    ds_, dz_ = s[0]**2 - s[1]**2 - s[2]**2, z[0]**2 - z[1]**2 - z[2]**2
    sb = s / sp.sqrt(ds_)
    zb = z / sp.sqrt(dz_)
    dot = (sb * zb)[0] if False else sum(a * b for a, b in zip(sb, zb))
    gam = sp.sqrt((1 + dot) / 2)
    wbar = sp.Matrix([ (sb[0] + zb[0]) / (2 * gam),
                       (sb[1] - zb[1]) / (2 * gam),
                       (sb[2] - zb[2]) / (2 * gam)])
    eta = (ds_ / dz_)**sp.Rational(1, 4)
    w = eta * wbar
    jdw = sp.simplify(w[0]**2 - w[1]**2 - w[2]**2)
    try:
        eta_series = sp.series(eta, eps, 0, 2).removeO().__str__()
        wb0_series = sp.series(wbar[0], eps, 0, 0).removeO().__str__()
        wn2_series = sp.series(sum(x**2 for x in wbar), eps, 0, 0).removeO().__str__()
    except Exception as exc:
        eta_series = wb0_series = wn2_series = f'series failed: {exc}'
    r = {
        'eta_series': eta_series,
        'eta_leading': 'eps^(1/4) * const',
        'jdet_w_exact': sp.simplify(jdw).__str__(),
        'wbar0_series_leading': wb0_series,
        'wbar_norm2_series': wn2_series,
        'border_factor_scale': 'eta*sqrt(2)*wbar ~ (det s)^(-1/4)*(det z)^(-1/4)*O(1)',
        'note': ('border entries ~ eta*wbar_i; W^2 entries ~ eta^2*wbar_i*wbar_j; '
                 'both blow up at the SAME rate as det(s)->0 (factor sqrt), but the '
                 'border never re-evaluates det(w); dense recomputes det_w in f64'),
    }
    # explicit leading exponents numerically
    import mpmath as mp
    mp.mp.dps = 50
    rows = []
    for e in ('1e-2', '1e-6', '1e-10', '1e-14'):
        E = mp.mpf(e)
        ss = (1 + E)**2 - 1
        sz = mp.mpf(2)**2 - 1
        eta_v = mp.sqrt(mp.sqrt(ss / sz))
        sbv = [(1 + E) / mp.sqrt(ss), 1 / mp.sqrt(ss), mp.mpf(0)]
        sbz = [2 / mp.sqrt(sz), 1 / mp.sqrt(sz), mp.mpf(0)]
        dot = mp.fsum(a * b for a, b in zip(sbv, sbz))
        g = mp.sqrt((1 + dot) / 2)
        wb = [(sbv[0] + sbz[0]) / (2 * g), (sbv[1] - sbz[1]) / (2 * g), mp.mpf(0)]
        rows.append({'eps': e, 'eta': float(eta_v),
                     'border_entry_eta_sqrt2_wbar0': float(eta_v * mp.sqrt(2) * wb[0]),
                     'w2_entry_eta2_2wbar0sq': float(eta_v**2 * 2 * wb[0]**2)})
    r['blowup_table'] = rows
    OUT['5_boundary'] = r


# --------------------------- (6) mpmath randomized verification (both claims)
def randomized_mpmath():
    import mpmath as mp
    mp.mp.dps = 60
    rng = __import__('random').Random(153)
    worst_sol = mp.mpf(0)
    worst_id = mp.mpf(0)
    worst_ds = mp.mpf(0)
    for _ in range(30):
        d = rng.randint(2, 9)
        n = rng.randint(1, 4)
        # random wbar on jdet=1 manifold
        t = [mp.mpf(rng.randint(-50, 500)) / 100 for _ in range(d - 1)]
        w0 = mp.sqrt(1 + mp.fsum(x * x for x in t))
        wbar = [w0] + t
        eta = mp.mpf(rng.randint(1, 40)) / 7
        w = [v * eta for v in wbar]
        jd = w[0]**2 - mp.fsum(x * x for x in w[1:])
        # identity P(w) = eta^2(I + 2 wbar wbar^T - 2 e0 e0^T)
        for i in range(d):
            for j in range(d):
                jrc = (1 if i == 0 else -1) if i == j else 0
                p_ij = 2 * w[i] * w[j] - jd * jrc
                q_ij = eta**2 * ((1 if i == j else 0) + 2 * wbar[i] * wbar[j]
                                 - (2 if i == j == 0 else 0))
                scale = mp.fabs(p_ij) + eta**2
                worst_id = max(worst_id, mp.fabs(p_ij - q_ij) / scale)
        # bordered solve == dense solve, random G, D=delta I, random rhs
        delta = mp.mpf(rng.randint(1, 9)) / 9
        m = d
        G = mp.matrix(m, n, [mp.mpf(rng.randint(-90, 90)) / 31 for _ in range(m * n)])
        tot = n + 1 + m + 1
        M = mp.zeros(tot)
        for i in range(n):
            M[i, i] = delta
        M[n, n] = 1
        M[tot - 1, tot - 1] = -1
        eu = [eta * mp.sqrt(2) * v for v in wbar]
        for k in range(m):
            M[n + 1 + k, n + 1 + k] = -eta**2
            M[n + 1 + k, n] = eu[k]
            M[n, n + 1 + k] = eu[k]
            for j in range(n):
                M[n + 1 + k, j] = G[k, j]
                M[j, n + 1 + k] = G[k, j]
        M[n + 1, tot - 1] = eta * mp.sqrt(2)
        M[tot - 1, n + 1] = eta * mp.sqrt(2)
        Md = mp.zeros(n + m)
        for i in range(n):
            Md[i, i] = delta
        for k in range(m):
            for j in range(n):
                Md[n + k, j] = G[k, j]
                Md[j, n + k] = G[k, j]
        for i in range(m):
            for j in range(m):
                jrc = (1 if i == 0 else -1) if i == j else 0
                Md[n + i, n + j] = -(2 * w[i] * w[j] - jd * jrc)
        f = [mp.mpf(rng.randint(-90, 90)) / 17 for _ in range(n)]
        g = [mp.mpf(rng.randint(-90, 90)) / 17 for _ in range(m)]
        rb = mp.matrix(f + [0] + g + [0])
        rd = mp.matrix(f + g)
        sb_ = mp.lu_solve(M, rb)
        sd_ = mp.lu_solve(Md, rd)
        den = mp.fsum(x * x for x in sd_) ** mp.mpf('0.5') + 1
        err = mp.fsum((sb_[i] - sd_[i])**2 for i in range(n)) \
            + mp.fsum((sb_[n + 1 + k] - sd_[n + k])**2 for k in range(m))
        worst_sol = max(worst_sol, err ** mp.mpf('0.5') / den)
        # ds recovery: primal form vs complementarity form at the exact solve
        What = mp.zeros(d)
        for i in range(d):
            What[i, i] = 1 if i else wbar[0]
        for i in range(1, d):
            What[0, i] = What[i, 0] = wbar[i]
        for i in range(1, d):
            for j in range(1, d):
                What[i, j] += wbar[i] * wbar[j] / (1 + wbar[0])
        Wm = eta * What
        rc = mp.matrix([mp.mpf(rng.randint(-90, 90)) / 13 for _ in range(m)])
        rzv = mp.matrix([mp.mpf(rng.randint(-90, 90)) / 19 for _ in range(m)])
        rhs_d2 = mp.matrix(f + [-(rzv[k] + (Wm * rc)[k]) for k in range(m)])
        sol2 = mp.lu_solve(Md, rhs_d2)
        dx2 = mp.matrix([sol2[i] for i in range(n)])
        dz2 = mp.matrix([sol2[n + k] for k in range(m)])
        ds1 = mp.matrix([-rzv[k] - (G * dx2)[k] for k in range(m)])
        Wdz = Wm * dz2
        ds2 = Wm * (rc - Wdz)
        den2 = mp.fsum(x * x for x in ds1) ** mp.mpf('0.5') + 1
        worst_ds = max(worst_ds, (mp.fsum((ds1[k] - ds2[k])**2 for k in range(m))
                                  ** mp.mpf('0.5')) / den2)
    return {'worst_rel_identity_60dp': float(worst_id),
            'worst_rel_solution_60dp': float(worst_sol),
            'worst_rel_ds_form_diff_60dp': float(worst_ds)}


if __name__ == '__main__':
    check_identity()
    check_schur()
    check_boundary_asymptotics()
    OUT['6_randomized_mpmath_60dp'] = randomized_mpmath()
    print(json.dumps(OUT, indent=1, default=str))
