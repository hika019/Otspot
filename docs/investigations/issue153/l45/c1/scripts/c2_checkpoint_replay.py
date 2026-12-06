#!/usr/bin/env python3
"""C-2: representation comparison on saved checkpoints (issue #153, L5).

Inputs (read-only): /tmp/opencode/q153-h4/small-base (b1000 baseline capture:
scaled problem + per-iteration f64 state), /tmp/opencode/q153-h4/small-border
(AMD order for the bordered skeleton), CAP/input.cbf (QR dims 8x27).

Same captured state (it20/21/22), same captured f64 rx/rz, same regularization
(delta=1e-10 -- matches the checkpoint record; theta=0.99), one predictor/
corrector pass per KKT *representation*; every direction is then evaluated
against the ORIGINAL Newton equations in high precision.

Representations (f64, mirroring otspot-core/src/conic operation order):
  dense_baseline  W^2 = 2ww^T - det_w J, det_w = f64 re-eval (main code path)
  dense_eta       det_w := eta^2            (Q153_WDET=eta diagnostic)
  dense_comp      det_w = jdet_compensated(w) (instrumentation patch)
  round_exact     exact arrow-square W^2 from the same f64 wbar/eta -> f64
  eigen_jordan    W^2 = l_+^2 c+c+^T + l_-^2 c-c-^T + jdet(wbar)(I - P) * eta^2
  border          rank-1 border, aux pinned last (292 dims), captured border AMD
NT-stage policies: baseline jdet(s,z) vs compensated jdet(s,z).
References: full mpmath pipeline at dps 60/80/120 (convergence check) and an
exact solve on the f64-NT geometry (rounding-free 'same system' reference for
forward error of the KKT representation alone).
"""
import json
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np

CAP = Path('/tmp/opencode/q153-h4/small-base')
CAPB = Path('/tmp/opencode/q153-h4/small-border')
CBF = CAP / 'input.cbf'
DELTA = 1e-10
THETA = 0.99
SQRT2 = math.sqrt(2.0)
LDLT_CLAMP = 1e-13          # otspot-num ldl.rs LDLT_REG_EPSILON
LDLT_CLAMP_DELTA = 1e-8     # ..._DELTA
# production escalation ladder (kkt.rs REG_DELTA_INIT/REG_GROWTH/REG_CEILING)
DELTA_LADDER = [10.0 ** k for k in range(-10, 1)]


def raw(path):
    b = path.read_bytes()
    return list(struct.unpack(f'<{len(b) // 8}d', b))


def fma(a, b, c):
    return float(Fraction(a) * Fraction(b) + Fraction(c))


def sumfold_sq(vs):
    t = 0.0
    for v in vs:
        t += v * v
    return t


def jdet_f(v):
    return v[0] * v[0] - sumfold_sq(v[1:])


def jdet_comp_f(v):
    s = v[0] * v[0]
    corr = fma(v[0], v[0], -s)
    for x in v[1:]:
        term = -x * x
        nxt = s + term
        rec = nxt - s
        corr += (s - (nxt - rec)) + (term - rec)
        corr += fma(-x, x, -term)
        s = nxt
    return s + corr


def offsets(blk_l, soc):
    offs, o = [], blk_l
    for d in soc:
        offs.append(o)
        o += d
    return offs


class NTf64:
    """cone::nt_scaling f64 reproduction with pluggable jdet(s,z) policy.

    Domain-invalid dets yield NaN (Rust: sqrt(negative) -> NaN -> dead rep),
    never an exception; dead() classifies."""

    def __init__(self, blk_l, soc, s, z, det=jdet_f):
        self.blk_l, self.soc_dims = blk_l, soc
        self.lw = [math.sqrt(s[i] / z[i]) for i in range(blk_l)]
        self.lwinv = [1.0 / w for w in self.lw]
        self.soc = []
        for off, d in zip(offsets(blk_l, soc), soc):
            sb, zb = s[off:off + d], z[off:off + d]
            ss, zz = det(sb), det(zb)
            ssr = math.sqrt(ss) if ss > 0.0 else float('nan')
            zzr = math.sqrt(zz) if zz > 0.0 else float('nan')
            if not (ssr > 0.0 and zzr > 0.0 and math.isfinite(ssr)
                    and math.isfinite(zzr)):
                self.soc.append({'eta': float('nan'), 'wbar': None,
                                 'ss': ss, 'zz': zz})
                continue
            sbar = [v / ssr for v in sb]
            zbar = [v / zzr for v in zb]
            dot = 0.0
            for a, b in zip(sbar, zbar):
                dot += a * b
            argg = (1.0 + dot) / 2.0
            if not (argg > 0.0 and math.isfinite(argg)):
                self.soc.append({'eta': float('nan'), 'wbar': None,
                                 'ss': ss, 'zz': zz})
                continue
            gamma = math.sqrt(argg)
            wbar = [(sbar[0] + zbar[0]) / (2.0 * gamma)]
            wbar += [(sbar[k] - zbar[k]) / (2.0 * gamma) for k in range(1, d)]
            eta = (ss / zz) ** 0.25
            self.soc.append({'eta': eta, 'wbar': wbar, 'ss': ss, 'zz': zz})

    def dead(self):
        for i, sc in enumerate(self.soc):
            if not (sc['ss'] > 0.0 and sc['zz'] > 0.0
                    and sc['eta'] > 0.0 and math.isfinite(sc['eta'])):
                return (i, float(sc['ss']), float(sc['zz']))
        for w in self.lw:
            if not (w > 0.0 and math.isfinite(w)):
                return ('orth', None, None)
        return None

    def apply(self, v, inverse):
        out = [0.0] * len(v)
        diag = self.lwinv if inverse else self.lw
        for i in range(self.blk_l):
            out[i] = diag[i] * v[i]
        sign = -1.0 if inverse else 1.0
        for bi, off in enumerate(offsets(self.blk_l, self.soc_dims)):
            sc = self.soc[bi]
            d = self.soc_dims[bi]
            w0 = sc['wbar'][0]
            w1 = sc['wbar'][1:]
            scale = (1.0 / sc['eta']) if inverse else sc['eta']
            v0 = v[off]
            dot = 0.0
            for k in range(d - 1):
                dot += w1[k] * v[off + 1 + k]
            corr = dot / (1.0 + w0)
            for k in range(d - 1):
                out[off + 1 + k] = (sign * w1[k] * v0 + v[off + 1 + k]
                                    + w1[k] * corr) * scale
            out[off] = (w0 * v0 + sign * dot) * scale
        return out

    def apply_w(self, v):
        return self.apply(v, False)

    def apply_winv(self, v):
        return self.apply(v, True)


def jprod_f(blk_l, soc, x, y):
    out = [0.0] * len(x)
    for i in range(blk_l):
        out[i] = x[i] * y[i]
    for off, d in zip(offsets(blk_l, soc), soc):
        dot = 0.0
        for k in range(d):
            dot += x[off + k] * y[off + k]
        out[off] = dot
        for k in range(1, d):
            out[off + k] = x[off] * y[off + k] + y[off] * x[off + k]
    return out


def jdiv_f(blk_l, soc, lam, tgt):
    out = [0.0] * len(tgt)
    for i in range(blk_l):
        out[i] = tgt[i] / lam[i]
    for off, d in zip(offsets(blk_l, soc), soc):
        l0 = lam[off]
        rho = l0 * l0 - sumfold_sq(lam[off + 1:off + d])
        l1v1 = 0.0
        for k in range(1, d):
            l1v1 += lam[off + k] * tgt[off + k]
        u0 = (l0 * tgt[off] - l1v1) / rho
        out[off] = u0
        for k in range(1, d):
            out[off + k] = (tgt[off + k] - u0 * lam[off + k]) / l0
    return out


def root_f(a, b, c):
    eps = 1e-14
    if abs(a) < eps:
        if abs(b) < eps:
            return None
        x = -c / b
        return x if x > 0.0 else None
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    r1 = (-b - sq) / (2.0 * a)
    r2 = (-b + sq) / (2.0 * a)
    best = None
    for r in (r1, r2):
        if r > 0.0 and (best is None or r < best):
            best = r
    return best


def max_step_f(blk_l, soc, w, dw, cap=1e16):
    alpha = cap
    for i in range(blk_l):
        if dw[i] < 0.0:
            a = -w[i] / dw[i]
            if a < alpha:
                alpha = a
    for off, d in zip(offsets(blk_l, soc), soc):
        w0, dw0 = w[off], dw[off]
        aa = dw0 * dw0
        bb = 2.0 * w0 * dw0
        cc = w0 * w0
        for k in range(1, d):
            aa -= dw[off + k] * dw[off + k]
            bb -= 2.0 * w[off + k] * dw[off + k]
            cc -= w[off + k] * w[off + k]
        r = root_f(aa, bb, cc)
        if r is not None and r < alpha:
            alpha = r
        if dw0 < 0.0:
            a = -w0 / dw0
            if a < alpha:
                alpha = a
    return max(alpha, 0.0)


def round_exact_block(sc, dps=60):
    with mp.workdps(dps):
        wbar = [mp.mpf(v) for v in sc['wbar']]
        eta = mp.mpf(sc['eta'])
        d = len(wbar)
        What = mp.zeros(d)
        What[0, 0] = wbar[0]
        for i in range(1, d):
            What[0, i] = What[i, 0] = wbar[i]
            What[i, i] = 1
            for j in range(1, d):
                What[i, j] = What[i, j] + wbar[i] * wbar[j] / (1 + wbar[0])
        W = eta * What
        P = W * W
        return [[float(P[i, j]) for j in range(d)] for i in range(d)]


def w2_blocks(nt, policy):
    """Per-SOC W^2 blocks per construction policy. 'border_expanded' is the
    Schur expansion the border system stands for."""
    blocks = []
    for sc in nt.soc:
        d = len(sc['wbar'])
        w = [v * sc['eta'] for v in sc['wbar']]
        B = [[0.0] * d for _ in range(d)]
        if policy == 'border_expanded':
            for i in range(d):
                for j in range(d):
                    B[i][j] = sc['eta'] * sc['eta'] * (
                        (1.0 if i == j else 0.0)
                        + 2 * sc['wbar'][i] * sc['wbar'][j]
                        - (2.0 if i == j == 0 else 0.0))
        elif policy == 'round_exact':
            B = round_exact_block(sc)
        elif policy == 'eigen_jordan':
            wbar = sc['wbar']
            r2 = sumfold_sq(wbar[1:])
            r = math.sqrt(r2)
            lp, lm = wbar[0] + r, wbar[0] - r
            jd = wbar[0] * wbar[0] - r2
            inv = 1.0 / (math.sqrt(2.0) * r) if r > 0 else 0.0
            cp = [1.0 / math.sqrt(2.0)] + [wbar[k] * inv for k in range(1, d)]
            cm = [1.0 / math.sqrt(2.0)] + [-wbar[k] * inv for k in range(1, d)]
            e2 = sc['eta'] * sc['eta']
            for i in range(d):
                for j in range(d):
                    B[i][j] = e2 * ((lp * lp) * cp[i] * cp[j]
                                    + (lm * lm) * cm[i] * cm[j]
                                    + jd * ((1.0 if i == j else 0.0)
                                           - cp[i] * cp[j] - cm[i] * cm[j]))
        else:
            if policy == 'dense_baseline':
                det_w = jdet_f(w)
            elif policy == 'dense_eta':
                det_w = sc['eta'] * sc['eta']
            elif policy == 'dense_comp':
                det_w = jdet_comp_f(w)
            else:
                raise ValueError(policy)
            for i in range(d):
                for j in range(d):
                    jrc = 0.0 if i != j else (1.0 if i == 0 else -1.0)
                    B[i][j] = 2.0 * w[i] * w[j] - det_w * jrc
        blocks.append(B)
    return blocks


def build_kkt_matrix(nt, blk_l, soc, w2pol, gtrip, delta, border):
    n = blk_l
    m = blk_l + sum(soc)
    nb = len(soc) if border else 0
    n_e = n + nb
    total = n_e + m + nb
    A = np.zeros((total, total))
    for i in range(n):
        A[i, i] = delta
    # orthant dz diagonals: -(W^2)_ii = -l_w[i]^2  (cone.rs w2_values:
    # `self.l_w[i] * self.l_w[i]`; border representation keeps these dense)
    for i in range(blk_l):
        A[n_e + i, n_e + i] = -nt.lw[i] * nt.lw[i]
    for bi in range(nb):
        A[n + bi, n + bi] = 1.0
    for (row, col, val) in gtrip:
        A[n_e + row, col] = val
        A[col, n_e + row] = val
    offs = offsets(blk_l, soc)
    if border:
        for bi, off in enumerate(offs):
            sc = nt.soc[bi]
            d = soc[bi]
            eta = sc['eta']
            for k in range(d):
                A[n_e + off + k, n_e + off + k] = -eta * eta
                A[n_e + off + k, n + bi] = eta * SQRT2 * sc['wbar'][k]
                A[n + bi, n_e + off + k] = eta * SQRT2 * sc['wbar'][k]
            A[n_e + off, n_e + m + bi] = eta * SQRT2
            A[n_e + m + bi, n_e + off] = eta * SQRT2
            A[n_e + m + bi, n_e + m + bi] = -1.0
    else:
        for bi, off in enumerate(offs):
            B = w2_blocks(nt, w2pol)[bi]
            d = soc[bi]
            sub = np.array(B)
            A[n_e + off:n_e + off + d, n_e + off:n_e + off + d] = -sub
    return A, total, n_e, m, nb


def ldlt_nopivot(A):
    """Unpivoted LDL^T with faer LdltRegularization semantics (ldl.rs:328).

    Expected sign per node = extract_diagonal_signs: -1 iff stored diagonal
    < 0.0 (0.0/-0.0/missing -> +1).  A pivot with sign*d < LDLT_CLAMP is
    replaced by sign*LDLT_CLAMP_DELTA (matches dynamic_regularization_*
    used by factorize_kkt_pre_permuted_cached_par).  d_pre records the raw
    (pre-regularization) pivots for diagnostics."""
    n = A.shape[0]
    L = np.zeros((n, n))
    d = np.zeros(n)
    d_pre = np.zeros(n)
    n_reg = 0
    signs = np.where(np.diag(A) < 0.0, -1, 1)
    for j in range(n):
        for i in range(j):
            q = (A[j, i] - L[j, :i] @ (d[:i] * L[i, :i])) / d[i]
            L[j, i] = q
            if not math.isfinite(q):
                return None, d, (j, 'growth'), d_pre, n_reg
        dj = A[j, j] - L[j, :j] @ (d[:j] * L[j, :j])
        d_pre[j] = dj
        if signs[j] * dj < LDLT_CLAMP:
            dj = signs[j] * LDLT_CLAMP_DELTA
            n_reg += 1
        d[j] = dj
        if not math.isfinite(dj):
            return None, d, (j, 'zero-or-nonfinite-pivot'), d_pre, n_reg
    return L, d, None, d_pre, n_reg


def ldlt_solve(L, d, b):
    n = len(d)
    z = np.empty(n)
    for j in range(n):
        z[j] = b[j] - L[j, :j] @ z[:j]
    x = z / d
    for j in range(n - 1, -1, -1):
        x[:j] -= L[j, :j] * x[j]
    return x


def solve_ldlt(A, rhs):
    L, d, fail, d_pre, n_reg = ldlt_nopivot(A)
    if fail:
        return None, d, fail, d_pre, n_reg
    return ldlt_solve(L, d, rhs), d, None, d_pre, n_reg


def spmv_f(gtrip, m, x):
    out = [0.0] * m
    for (row, col, val) in gtrip:
        out[row] += val * x[col]
    return out


def parse_dims(path):
    dims = []
    for l in path.read_text().splitlines():
        f = l.split()
        if f and f[0] == 'QR':
            dims.append(int(f[1]))
    return dims


def rel(a, b):
    num = math.sqrt(sum(float(x - y) ** 2 for x, y in zip(a, b)))
    den = math.sqrt(sum(float(y) ** 2 for y in b)) + 1e-300
    return num / den


def maxrel(a, b):
    return max(abs(float(x - y)) / (abs(float(y)) + 1e-300) for x, y in zip(a, b))


# -------------------------------------------------------------- mpmath refs
def mp_vec(vs):
    return mp.matrix([mp.mpf(v) for v in vs])


class ExactSys:
    """Exact Newton system (mpmath) for a block geometry and rhs vectors.
    geometry: list of per-cone (W, Wi) mp matrices + blk_l identity diag;
    solve via reduced Schur (delta I invertible)."""

    def __init__(self, blk_l, dims, G, rx, rz, W, Wi, orth_w, orth_winv):
        self.blk_l, self.dims = blk_l, dims
        self.G, self.rx, self.rz = G, rx, rz
        self.W, self.Wi = W, Wi
        self.orth_w, self.orth_winv = orth_w, orth_winv
        self.m = blk_l + sum(dims)
        self.n = G.cols if hasattr(G, 'cols') else blk_l
        self.DI = DELTA * mp.eye(self.n)

    def mul(self, mats, v):
        out = mp.zeros(self.m, 1)
        orth = self.orth_winv if mats is self.Wi else self.orth_w
        for i in range(self.blk_l):
            out[i] = orth[i] * v[i]
        off = self.blk_l
        for mat, d in zip(mats, self.dims):
            out[off:off + d, 0] = mat * v[off:off + d, 0]
            off += d
        return out

    def jprod(self, a, b):
        out = mp.zeros(self.m, 1)
        for i in range(self.blk_l):
            out[i] = a[i] * b[i]
        off = self.blk_l
        for d in self.dims:
            av, bv = a[off:off + d, 0], b[off:off + d, 0]
            out[off] = mp.fdot(av, bv)
            for i in range(1, d):
                out[off + i] = av[0] * bv[i] + bv[0] * av[i]
            off += d
        return out

    def jdiv_mp(self, lam, tgt):
        out = mp.zeros(self.m, 1)
        for i in range(self.blk_l):
            out[i] = tgt[i] / lam[i]
        off = self.blk_l
        for d in self.dims:
            lv, tv = lam[off:off + d, 0], tgt[off:off + d, 0]
            jd = lv[0] ** 2 - mp.fsum(w ** 2 for w in lv[1:])
            out[off] = (lv[0] * tv[0] - mp.fdot(lv[1:], tv[1:])) / jd
            for i in range(1, d):
                out[off + i] = (tv[i] - out[off] * lv[i]) / lv[0]
            off += d
        return out

    def jd(self, v):
        return v[0] ** 2 - mp.fsum(w ** 2 for w in v[1:])

    def step_bound(self, point, direction):
        best, idx = mp.mpf('1e16'), -1
        for i in range(self.blk_l):
            if direction[i] < 0:
                r = -point[i] / direction[i]
                if 0 < r < best:
                    best, idx = r, i
        off = 0
        for bi, d in enumerate(self.dims):
            start = self.blk_l + off
            v = mp.matrix([point[k] for k in range(start, start + d)])
            dv = mp.matrix([direction[k] for k in range(start, start + d)])
            roots = []
            if dv[0] < 0:
                roots.append(-v[0] / dv[0])
            a = self.jd(dv)
            b = 2 * (v[0] * dv[0] - mp.fsum(v[i] * dv[i] for i in range(1, d)))
            c0 = self.jd(v)
            if not a or abs(a) == 0:
                if b:
                    roots.append(-c0 / b)
            else:
                disc = b * b - 4 * a * c0
                if disc >= 0:
                    roots.extend(((-b - mp.sqrt(disc)) / (2 * a),
                                  (-b + mp.sqrt(disc)) / (2 * a)))
            for r in roots:
                if 0 < r < best:
                    best, idx = r, self.blk_l + bi
            off += d
        return best, idx

    def solve(self, rc):
        """exact dx, dz, ds for RHS (-rx, -rz - W rc); ds primal form."""
        Wrc = self.mul(self.W, rc)
        rhsq = self.rz + Wrc
        q = self.mul(self.Wi, self.mul(self.Wi, rhsq))
        UG = mp.zeros(self.m, self.n)
        for i in range(self.n):
            UG[:, i] = self.mul(self.Wi, self.mul(self.Wi, self.G[:, i]))
        normal = self.DI + self.G.T * UG
        dx = mp.lu_solve(normal, -self.rx - self.G.T * q)
        dz = UG * dx + q
        ds = -self.rz - self.G * dx
        return dx, dz, ds

    def residual(self, rc, dx, dz, ds, dx_mp=True):
        """residuals of the ORIGINAL Newton equations (inf-norm):
        dual (delta dx + G^T dz + rx), primal (G dx + ds + rz),
        complementarity-linearization (W^-1 ds + W dz - rc)."""
        dx = mp.matrix(dx) if not dx_mp else dx
        dz = mp.matrix(dz) if not isinstance(dz, mp.matrix) else dz
        ds = mp.matrix(ds) if not isinstance(ds, mp.matrix) else ds
        e1 = self.DI * dx + self.G.T * dz + self.rx
        e2 = self.G * dx + ds + self.rz
        e3 = self.mul(self.Wi, ds) + self.mul(self.W, dz) - rc
        return (float(mp.norm(e1, mp.inf)), float(mp.norm(e2, mp.inf)),
                float(mp.norm(e3, mp.inf)))


def geom_from_f64nt(nt, blk_l, dims):
    """(W, Wi) blocks built from the f64 eta/wbar (exact cast, exact ops)."""
    W, Wi = [], []
    for sc in nt.soc:
        wbar = [mp.mpf(v) for v in sc['wbar']]
        eta = mp.mpf(sc['eta'])
        d = len(wbar)
        Wh = mp.zeros(d)
        Wh[0, 0] = wbar[0]
        for i in range(1, d):
            Wh[0, i] = Wh[i, 0] = wbar[i]
            Wh[i, i] = 1
            for j in range(1, d):
                Wh[i, j] = Wh[i, j] + wbar[i] * wbar[j] / (1 + wbar[0])
        W.append(eta * Wh)
        Whi = mp.zeros(d)
        Whi[0, 0] = wbar[0]
        for i in range(1, d):
            Whi[0, i] = Whi[i, 0] = -wbar[i]
            Whi[i, i] = 1
            for j in range(1, d):
                Whi[i, j] = Whi[i, j] + wbar[i] * wbar[j] / (1 + wbar[0])
        Wi.append(Whi / eta)
    return W, Wi


def geom_exact(s, z, blk_l, dims, floor=None):
    """(W, Wi) from exact NT formula at the (already mp-cast) state.

    floor: if set, nonpositive Jordan determinants are raised to `floor`
    (reproduces the checkpoint '1e-14-root' policy; NOT the raw system)."""
    W, Wi = [], []
    off = blk_l
    for d in dims:
        sv = s[off:off + d]
        zv = z[off:off + d]
        off += d
        js = sv[0] ** 2 - mp.fsum(w ** 2 for w in sv[1:])
        jz = zv[0] ** 2 - mp.fsum(w ** 2 for w in zv[1:])
        if js <= 0 or jz <= 0:
            if floor is None:
                raise ValueError(f'nt det nonpositive {js} {jz}')
            if js <= 0:
                js = floor
            if jz <= 0:
                jz = floor
        a = sv / mp.sqrt(js)
        b = zv / mp.sqrt(jz)
        gam = mp.sqrt((1 + mp.fdot(a, b)) / 2)
        wb = mp.matrix([(a[i] + b[i] * (1 if i == 0 else -1)) / (2 * gam)
                        for i in range(d)])
        eta = mp.sqrt(mp.sqrt(js / jz))
        Wh = mp.eye(d)
        Wh[0, 0] = wb[0]
        Whi = mp.eye(d)
        Whi[0, 0] = wb[0]
        for i in range(1, d):
            Wh[i, 0] = Wh[0, i] = wb[i]
            Whi[i, 0] = Whi[0, i] = -wb[i]
            Wh[i, i] = 1
            Whi[i, i] = 1
            for j in range(1, d):
                Wh[i, j] = Wh[i, j] + wb[i] * wb[j] / (1 + wb[0])
                Whi[i, j] = Whi[i, j] + wb[i] * wb[j] / (1 + wb[0])
        W.append(eta * Wh)
        Wi.append(Whi / eta)
    return W, Wi


def exact_pipeline(sysx, s, z, dps):
    """full predictor/corrector pass in exact arithmetic; returns summary
    + vectors (as python lists) for later comparison."""
    nu = mp.mpf(sysx.blk_l + len(sysx.dims))
    e = mp.zeros(sysx.m, 1)
    for i in range(sysx.blk_l):
        e[i] = 1
    off = sysx.blk_l
    for d in sysx.dims:
        e[off] = 1
        off += d
    lam = sysx.mul(sysx.Wi, s)
    rc_aff = -lam
    dxa, dza, dsa = sysx.solve(rc_aff)
    asa, _ = sysx.step_bound(s, dsa)
    aza, _ = sysx.step_bound(z, dza)
    aa = min(mp.mpf(1), asa, aza)
    mu = mp.fdot(s, z) / nu
    mu_aff = mp.fdot(s + aa * dsa, z + aa * dza) / nu
    sigma = (mu_aff / mu) ** 3
    dsw = sysx.mul(sysx.Wi, dsa)
    dzw = sysx.mul(sysx.W, dza)
    corr = sysx.jprod(dsw, dzw)
    ll = sysx.jprod(lam, lam)
    tgt = mp.matrix([sigma * mu * e[i] - ll[i] - corr[i] for i in range(sysx.m)])
    rc = sysx.jdiv_mp(lam, tgt)
    dxc, dzc, dsc = sysx.solve(rc)
    ast, _ = sysx.step_bound(s, dsc)
    azt, _ = sysx.step_bound(z, dzc)
    ac = min(mp.mpf(1), mp.mpf(THETA) * min(ast, azt))
    mu_after = mp.fdot(s + ac * dsc, z + ac * dzc) / nu
    aff_res = sysx.residual(rc_aff, dxa, dza, dsa)
    cor_res = sysx.residual(rc, dxc, dzc, dsc)
    return {'alpha_aff': aa, 'alpha': ac, 'sigma': sigma, 'mu': mu,
            'mu_aff': mu_aff, 'mu_after': mu_after,
            'aff_resid_inf': max(aff_res), 'cor_resid_inf': max(cor_res),
            'lam': lam, 'rc_aff': rc_aff, 'rc': rc,
            'dxa': dxa, 'dza': dza, 'dsa': dsa,
            'dxc': dxc, 'dzc': dzc, 'dsc': dsc}


# ------------------------------------------------------------- main harness
def f64_pipeline(nt, w2pol, border, blk_l, soc, gtrip, s, z, rx, rz, perm,
                 delta=DELTA):
    n = blk_l
    m = blk_l + sum(soc)
    nu = blk_l + len(soc)
    lam = nt.apply_winv(s)
    A, total, n_e, m2, nb = build_kkt_matrix(nt, blk_l, soc, w2pol, gtrip,
                                             delta, border)
    assert m2 == m and total == len(perm)
    Ap = A[np.ix_(perm, perm)]

    def solve_dir(rc):
        w_rc = nt.apply_w(rc)
        rhs = [0.0] * total
        for i in range(n):
            rhs[i] = -rx[i]
        for i in range(m):
            rhs[n_e + i] = (-rz[i]) - w_rc[i]
        sol, piv, fail, piv_pre, nreg = solve_ldlt(Ap, np.array(rhs)[perm])
        if fail:
            return None, None, None, None, None, None, None, fail
        nat = np.empty(total)
        for pj, ni in enumerate(perm):
            nat[ni] = sol[pj]
        dx = list(nat[0:n])
        dz = list(nat[n_e:n_e + m])
        gdx = spmv_f(gtrip, m, dx)
        ds = [(-rz[i]) - gdx[i] for i in range(m)]
        return dx, dz, ds, rhs, piv, piv_pre, nreg, None

    rc_aff = [-v for v in lam]
    dx_a, dz_a, ds_a, rhs_a, piv_a, pivpre_a, nreg_a, fail = solve_dir(rc_aff)
    if fail:
        return {'status': f'ldl_fail_affine:{fail}'}
    alpha_aff = min(max_step_f(blk_l, soc, s, ds_a),
                    max_step_f(blk_l, soc, z, dz_a), 1.0)
    mu = sum(a * b for a, b in zip(s, z)) / nu
    mu_aff = sum((s[i] + alpha_aff * ds_a[i]) * (z[i] + alpha_aff * dz_a[i])
                 for i in range(m)) / nu
    r = mu_aff / mu
    sigma = r * r * r
    dsw = nt.apply_winv(ds_a)
    dzw = nt.apply_w(dz_a)
    corr = jprod_f(blk_l, soc, dsw, dzw)
    ll = jprod_f(blk_l, soc, lam, lam)
    e = [0.0] * m
    for i in range(blk_l):
        e[i] = 1.0
    for off in offsets(blk_l, soc):
        e[off] = 1.0
    target = [(sigma * mu) * e[i] - ll[i] - corr[i] for i in range(m)]
    rc = jdiv_f(blk_l, soc, lam, target)
    dx, dz, ds, rhs_c, piv_c, pivpre_c, nreg_c, fail = solve_dir(rc)
    if fail:
        return {'status': f'ldl_fail_corrector:{fail}', 'alpha_aff': alpha_aff}
    alpha = min(THETA * min(max_step_f(blk_l, soc, s, ds),
                            max_step_f(blk_l, soc, z, dz)), 1.0)
    mu_after = sum((s[i] + alpha * ds[i]) * (z[i] + alpha * dz[i])
                   for i in range(m)) / nu
    piv = np.concatenate([piv_a, piv_c])
    piv_pre = np.concatenate([pivpre_a, pivpre_c])
    berr_n = berr_c = None
    L, d, failf, d_pre_f, nreg_f = ldlt_nopivot(Ap)
    if L is not None:
        x_c = ldlt_solve(L, d, np.array(rhs_c))
        r_c = np.abs(Ap @ x_c - np.array(rhs_c))
        berr_n = float(np.max(r_c) / (np.linalg.norm(Ap, ord=np.inf)
                                      * np.linalg.norm(x_c, ord=np.inf)
                                      + np.linalg.norm(np.array(rhs_c),
                                                      ord=np.inf)))
        den = np.abs(Ap) @ np.abs(x_c) + np.abs(np.array(rhs_c))
        berr_c = float(np.max(r_c / np.maximum(den, 1e-300)))
    return {'status': 'ok', 'lam': lam, 'rc_aff': rc_aff, 'rc_corr': rc,
            'alpha_aff': alpha_aff, 'alpha': alpha, 'sigma': sigma,
            'mu': mu, 'mu_aff': mu_aff, 'mu_after': mu_after,
            'dx_a': dx_a, 'dz_a': dz_a, 'ds_a': ds_a,
            'dx': dx, 'dz': dz, 'ds': ds,
            'piv_min_abs': float(np.min(np.abs(piv_pre))),
            'piv_max_abs': float(np.max(np.abs(piv))),
            'piv_reg_count': int(nreg_a + nreg_c),
            'piv_aux_min_abs': (float(np.min(np.abs(np.concatenate(
                [pivpre_a[total - 2 * nb:], pivpre_c[total - 2 * nb:]]))))
                if border else None),
            'bwd_norm_corrector': berr_n, 'bwd_comp_corrector': berr_c}


def interior_margins(sysx, s, z, ds, dz, alpha):
    """exact jdet margins of s+alpha*ds, z+alpha*dz per cone."""
    ms, mz = [], []
    off = sysx.blk_l
    for d in sysx.dims:
        vs = mp.matrix([s[k] + alpha * ds[k] for k in range(off, off + d)])
        vz = mp.matrix([z[k] + alpha * dz[k] for k in range(off, off + d)])
        ms.append(float(sysx.jd(vs)))
        mz.append(float(sysx.jd(vz)))
        off += d
    return ms, mz


def main():
    iters = [int(a) for a in sys.argv[1:]] or [20, 21, 22]
    dims = parse_dims(CBF)
    blk_l = len(raw(CAP / 'scaled_c'))
    soc = dims
    m = blk_l + sum(soc)
    h = raw(CAP / 'scaled_h')
    gcol, grow, gval = (raw(CAP / f'scaled_g_{k}') for k in ('col', 'row', 'val'))
    gtrip = []
    for j in range(blk_l):
        for k in range(int(gcol[j]), int(gcol[j + 1])):
            gtrip.append((int(grow[k]), j, gval[k]))
    assert len(gtrip) == len(gval)
    perm_dense = [int(v) for v in raw(CAP / 'kkt_order')]
    perm_border = [int(v) for v in raw(CAPB / 'kkt_order')]
    out = {}
    for it in iters:
        s, z, x = (raw(CAP / f'it{it}_{v}') for v in ('s', 'z', 'x'))
        rx64, rz64 = raw(CAP / f'it{it}_rx'), raw(CAP / f'it{it}_rz')
        res = {'iteration': it, 'delta': DELTA, 'theta': THETA}
        if (CAP / f'it{it}_alpha').exists():
            aa, ac = raw(CAP / f'it{it}_alpha')
            res['captured'] = {'alpha_aff': aa, 'alpha': ac,
                               'dx_a': raw(CAP / f'it{it}_dx_a'),
                               'dx': raw(CAP / f'it{it}_dx'),
                               'dz': raw(CAP / f'it{it}_dz'),
                               'ds': raw(CAP / f'it{it}_ds')}
        mp.mp.dps = 140
        s_mp, z_mp = mp_vec(s), mp_vec(z)
        Gmp = mp.zeros(m, blk_l)
        for (row, col, val) in gtrip:
            Gmp[row, col] = mp.mpf(val)
        cmp_ = mp_vec(raw(CAP / 'scaled_c'))
        hmp = mp_vec(h)
        x_mp = mp_vec(x)
        rx_ex = cmp_ + Gmp.T * z_mp
        rz_ex = Gmp * x_mp + s_mp - hmp
        res['rhs_f64_vs_exact'] = {
            'rx_maxabsdiff': float(mp.norm(rx_ex - mp_vec(rx64), mp.inf)),
            'rz_maxabsdiff': float(mp.norm(rz_ex - mp_vec(rz64), mp.inf))}
        # exact references (convergence).  If raw Jordan dets are
        # nonpositive the raw Newton system is undefined over the reals
        # (Rust: NaN -> dead).  Fall back to the checkpoint's own
        # "1e-14-root" policy (sqrt arg floored at 1e-14) and LABEL it.
        refs, floor_note = {}, None
        try:
            geom_exact(s_mp, z_mp, blk_l, dims)
        except ValueError as exc:
            floor_note = str(exc)
        res['exact_ref_floor_policy'] = floor_note or 'none(raw)'

        def _geom(dps):
            try:
                return geom_exact(s_mp, z_mp, blk_l, dims)
            except ValueError:
                return geom_exact(s_mp, z_mp, blk_l, dims,
                                  floor=mp.mpf('1e-14'))
        for dps in (60, 80, 120):
            mp.mp.dps = dps
            W, Wi = _geom(dps)
            ow = mp.matrix([mp.sqrt(s_mp[i] / z_mp[i]) for i in range(blk_l)])
            owi = mp.matrix([1 / v for v in ow])
            sysx = ExactSys(blk_l, dims, Gmp, rx_ex, rz_ex, W, Wi, ow, owi)
            refs[dps] = exact_pipeline(sysx, s_mp, z_mp, dps)
        def flt(p, k):
            return float(p[k])
        res['exact'] = {
            'dps': {d: {'alpha_aff': flt(refs[d], 'alpha_aff'),
                        'alpha': flt(refs[d], 'alpha'),
                        'sigma': flt(refs[d], 'sigma'),
                        'mu': flt(refs[d], 'mu'),
                        'mu_aff': flt(refs[d], 'mu_aff'),
                        'mu_after': flt(refs[d], 'mu_after'),
                        'aff_resid_inf': flt(refs[d], 'aff_resid_inf'),
                        'cor_resid_inf': flt(refs[d], 'cor_resid_inf')}
                    for d in (60, 80, 120)}}
        mp.mp.dps = 80
        res['exact_convergence'] = {
            '60_vs_80': {
                'alpha_aff': abs(flt(refs[60], 'alpha_aff') - flt(refs[80], 'alpha_aff')),
                'alpha': abs(flt(refs[60], 'alpha') - flt(refs[80], 'alpha')),
                'dx_rel_l2': rel([float(v) for v in refs[60]['dxc']],
                                 [float(v) for v in refs[80]['dxc']]),
                'dsa_rel_l2': rel([float(v) for v in refs[60]['dsa']],
                                  [float(v) for v in refs[80]['dsa']])},
            '80_vs_120': {
                'alpha_aff': abs(flt(refs[80], 'alpha_aff') - flt(refs[120], 'alpha_aff')),
                'alpha': abs(flt(refs[80], 'alpha') - flt(refs[120], 'alpha')),
                'dx_rel_l2': rel([float(v) for v in refs[80]['dxc']],
                                 [float(v) for v in refs[120]['dxc']]),
                'dsa_rel_l2': rel([float(v) for v in refs[80]['dsa']],
                                  [float(v) for v in refs[120]['dsa']])}}
        R80 = refs[80]
        reps_all = {}
        for ntpol, det in (('baseline', jdet_f), ('compensated', jdet_comp_f)):
            nt = NTf64(blk_l, soc, s, z, det)
            dead = nt.dead()
            if dead:
                reps_all[ntpol] = {'nt_dead': list(dead) if not isinstance(
                    dead[0], str) else ['orth', None, None]}
                continue
            # NT-stage table (f64 vs exact det(s), det(z); eta, wbar err)
            Wex, Wiex = _geom(0)
            ow_ex = mp.matrix([mp.sqrt(s_mp[i] / z_mp[i])
                               for i in range(blk_l)])
            owi_ex = mp.matrix([1 / v for v in ow_ex])
            nttab = []
            for bi, sc in enumerate(nt.soc):
                ssx = s_mp[blk_l + sum(soc[:bi]):blk_l + sum(soc[:bi + 1])]
                zzx = z_mp[blk_l + sum(soc[:bi]):blk_l + sum(soc[:bi + 1])]
                jd_s = ssx[0] ** 2 - mp.fsum(w ** 2 for w in ssx[1:])
                jd_z = zzx[0] ** 2 - mp.fsum(w ** 2 for w in zzx[1:])
                w = [v * sc['eta'] for v in sc['wbar']]
                nttab.append({
                    'block': bi,
                    'jdet_s_f64': sc['ss'], 'jdet_s_exact': float(jd_s),
                    'jdet_z_f64': sc['zz'], 'jdet_z_exact': float(jd_z),
                    'det_w_f64': jdet_f(w), 'det_w_comp': jdet_comp_f(w),
                    'eta2': sc['eta'] * sc['eta']})
            # f64-geometry exact reference (representation-neutral target)
            Wf64, Wi64 = geom_from_f64nt(nt, blk_l, dims)
            owf = mp.matrix([mp.mpf(v) for v in nt.lw])
            owif = mp.matrix([mp.mpf(v) for v in nt.lwinv])
            sysf = ExactSys(blk_l, dims, Gmp, mp_vec(rx64), mp_vec(rz64),
                            Wf64, Wi64, owf, owif)
            reps = {}
            for w2pol, border, tag in (
                    ('dense_baseline', False, 'dense_baseline'),
                    ('dense_eta', False, 'dense_eta'),
                    ('dense_comp', False, 'dense_comp'),
                    ('round_exact', False, 'round_exact'),
                    ('eigen_jordan', False, 'eigen_jordan'),
                    (None, True, 'border')):
                perm = perm_border if border else perm_dense
                st, ladder = None, {}
                for delta in DELTA_LADDER:
                    st1 = f64_pipeline(nt, w2pol, border, blk_l, soc, gtrip,
                                       s, z, rx64, rz64, perm, delta=delta)
                    if st1.get('status') == 'ok':
                        st = st1
                        st['delta_used'] = delta
                        break
                    ladder[f'{delta:.0e}'] = str(st1.get('status'))
                if st is None:
                    reps[tag] = {'status': 'all_rungs_fail',
                                 'delta_ladder': ladder}
                    continue
                st['delta_ladder_fails'] = ladder
                st['fwd_aff_rel_l2_vs_exact'] = rel(
                    st['dx_a'] + st['dz_a'] + st['ds_a'],
                    [float(v) for v in R80['dxa']] + [float(v) for v in
                                                      R80['dza']]
                    + [float(v) for v in R80['dsa']])
                st['fwd_cor_rel_l2_vs_exact'] = rel(
                    st['dx'] + st['dz'] + st['ds'],
                    [float(v) for v in R80['dxc']] + [float(v) for v in
                                                      R80['dzc']]
                    + [float(v) for v in R80['dsc']])
                st['alpha_aff_err_vs_exact'] = abs(
                    st['alpha_aff'] - float(R80['alpha_aff']))
                st['alpha_err_vs_exact'] = abs(st['alpha']
                                               - float(R80['alpha']))
                if st.get('status') != 'ok':
                    reps[tag] = st
                    continue
                lam_mp = mp_vec(st['lam'])
                rca_mp = mp_vec(st['rc_aff'])
                dcc_mp = mp_vec(st['rc_corr'])
                dxa_f, dza_f, dsa_f = sysf.solve(rca_mp)
                dxc_f, dzc_f, dsc_f = sysf.solve(dcc_mp)
                st['fwd_aff_rel_l2'] = rel(
                    st['dx_a'] + st['dz_a'] + st['ds_a'],
                    [float(v) for v in dxa_f] + [float(v) for v in dza_f]
                    + [float(v) for v in dsa_f])
                st['fwd_aff_maxrel'] = maxrel(st['dx'],
                                              [float(v) for v in dxa_f])
                st['fwd_cor_rel_l2'] = rel(
                    st['dx'] + st['dz'] + st['ds'],
                    [float(v) for v in dxc_f] + [float(v) for v in dzc_f]
                    + [float(v) for v in dsc_f])
                # residual of ORIGINAL (exact-geometry, exact-rhs) Newton eqs
                sysR = ExactSys(blk_l, dims, Gmp, rx_ex, rz_ex, Wex, Wiex,
                                ow_ex, owi_ex)
                st['resid_orig_affine'] = sysR.residual(
                    R80['rc_aff'], mp_vec(st['dx_a']), mp_vec(st['dz_a']),
                    mp_vec(st['ds_a']))
                st['resid_orig_corrector_ownrc'] = sysf.residual(
                    dcc_mp, mp_vec(st['dx']), mp_vec(st['dz']), mp_vec(st['ds']))
                st['resid_orig_corrector_refrc'] = sysR.residual(
                    R80['rc'], mp_vec(st['dx']), mp_vec(st['dz']),
                    mp_vec(st['ds']))
                # exact boundary along own direction & interior at alpha
                bnd_s, _ = sysR.step_bound(s_mp, mp_vec(st['ds']))
                bnd_z, _ = sysR.step_bound(z_mp, mp_vec(st['dz']))
                st['exact_bound_s_on_dir'] = float(bnd_s)
                st['exact_bound_z_on_dir'] = float(bnd_z)
                bnd_sa, _ = sysR.step_bound(s_mp, mp_vec(st['ds_a']))
                bnd_za, _ = sysR.step_bound(z_mp, mp_vec(st['dz_a']))
                st['exact_bound_s_on_dir_aff'] = float(bnd_sa)
                st['exact_bound_z_on_dir_aff'] = float(bnd_za)
                ms, mz = interior_margins(sysR, s_mp, z_mp, mp_vec(st['ds']),
                                          mp_vec(st['dz']), mp.mpf(st['alpha']))
                st['cone_jdet_margins_after'] = [ms, mz]
                # representation-level W2 matrix error vs exact W2(f64 nt)
                if not border:
                    blocks = w2_blocks(nt, w2pol)
                else:
                    blocks = w2_blocks(nt, 'border_expanded')
                errs = []
                for bi, (Wb, d) in enumerate(zip(Wf64, dims)):
                    Pex = Wb * Wb
                    B = np.array(blocks[bi])
                    num = 0.0
                    den = 0.0
                    for i in range(d):
                        for j in range(d):
                            num += float(Pex[i, j] - mp.mpf(B[i, j])) ** 2
                            den += float(Pex[i, j]) ** 2
                    ev = np.linalg.eigvalsh(B)
                    errs.append({'block': bi,
                                 'rel_fro_err': math.sqrt(num) / math.sqrt(den),
                                 'min_eig': float(ev.min())})
                st['w2_err_vs_f64nt'] = errs
                # capture cross-check (dense_baseline only)
                if tag == 'dense_baseline' and 'captured' in res:
                    cap = res['captured']
                    st['vs_captured'] = {
                        'alpha_aff_rel': abs(st['alpha_aff'] - cap['alpha_aff'])
                        / cap['alpha_aff'],
                        'alpha_rel': abs(st['alpha'] - cap['alpha']) / cap['alpha']
                        if cap['alpha'] > 0 else None,
                        'dx_a_rel_l2': rel(st['dx_a'], cap['dx_a']),
                        'dx_rel_l2': rel(st['dx'], cap['dx']),
                        'ds_rel_l2': rel(st['ds'], cap['ds'])}
                # prune huge vectors for JSON size
                for k in ('lam', 'rc_aff', 'rc_corr'):
                    st.pop(k, None)
                reps[tag] = st
            reps_all[ntpol] = {'nt_table': nttab, 'reps': reps}
        out[f'it{it}'] = {'res': res, 'reps': reps_all}
    return out


if __name__ == '__main__':
    data = main()
    print(json.dumps(data, indent=1, default=str))
