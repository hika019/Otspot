#!/usr/bin/env python3
"""Compute primal and dual KKT quantities independently from raw QR CBF and dumps."""

import json
import math
import sys
from decimal import Decimal, getcontext
from pathlib import Path

getcontext().prec = 60
ZERO = Decimal(0)
ONE = Decimal(1)
SQRT2 = Decimal(2).sqrt()


def rows(path):
    lines = iter(line.strip() for line in path.open()
                 if line.strip() and not line.startswith('#'))
    assert next(lines) == 'VER'
    assert next(lines) == '1'
    assert next(lines) == 'OBJSENSE'
    assert next(lines) == 'MIN'
    assert next(lines) == 'VAR'
    variables, cones = map(int, next(lines).split())
    assert cones == 1 and next(lines) == f'L+ {variables}'
    assert next(lines) == 'CON'
    constraints, cones = map(int, next(lines).split())
    dimensions = []
    for _ in range(cones):
        kind, dim = next(lines).split()
        assert kind == 'QR'
        dimensions.append(int(dim))
    assert sum(dimensions) == constraints
    coefficients = [ZERO] * variables
    rhs = [ZERO] * constraints
    matrix = [[] for _ in range(constraints)]
    for section in lines:
        count = int(next(lines))
        for _ in range(count):
            fields = next(lines).split()
            value = Decimal(fields[-1])
            if section == 'OBJACOORD':
                coefficients[int(fields[0])] += value
            elif section == 'ACOORD':
                matrix[int(fields[0])].append((int(fields[1]), value))
            elif section == 'BCOORD':
                rhs[int(fields[0])] += value
            else:
                raise ValueError(section)
    return coefficients, matrix, rhs, dimensions


def dump(path):
    with path.open() as handle:
        header = next(handle).strip()
        data = {}
        for line in handle:
            _, tag = line.split()
            data[tag] = [Decimal.from_float(float(v)) for v in next(handle).split()]
    return header, data


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def l2(vector):
    return dot(vector, vector).sqrt()


def left_fold(values):
    total = 0.0
    for value in values:
        total += value
    return total


def from_soc(vector, dim, offset):
    h, t = vector[offset:offset + 2]
    return [(h + t) / SQRT2, (h - t) / SQRT2] + vector[offset + 2:offset + dim]


def qmargin(vector):
    return 2 * vector[0] * vector[1] - dot(vector[2:], vector[2:])


def det_errors(values, dims, start):
    worst = (ZERO,)
    for index, dimension in enumerate(dims):
        block = values[start:start + dimension]
        exact = block[0] * block[0] - dot(block[1:], block[1:])
        h, *tail = map(float, block)
        computed = h * h - left_fold(v * v for v in tail)
        if exact:
            candidate = (abs(Decimal.from_float(computed) - exact) / abs(exact),
                         index, exact, computed)
            worst = max(worst, candidate)
        start += dimension
    return worst


def metrics(cbf_path, dump_path):
    c, matrix, b, dims = rows(cbf_path)
    status, vals = dump(dump_path)
    x, s, z = vals['x'], vals['s'], vals['z']
    n = len(c)
    assert len(x) == n and len(s) == len(z) == n + len(b) and not vals['y']
    af = [offset + sum(coeff * x[j] for j, coeff in row)
          for offset, row in zip(b, matrix)]
    ss, zz, sq, zq, aq = [], [], [], [], []
    run = n
    for dim in dims:
        ss.append(from_soc(s, dim, run))
        zz.append(from_soc(z, dim, run))
        sq.append(qmargin(ss[-1]))
        zq.append(qmargin(zz[-1]))
        aq.append(qmargin(af[run - n:run - n + dim]))
        run += dim
    s_qr = [v for cone in ss for v in cone]
    z_qr = [v for cone in zz for v in cone]
    rd = [cj - zj for cj, zj in zip(c, z[:n])]
    for row, zi in zip(matrix, z_qr):
        for j, a in row:
            rd[j] -= a * zi
    rp = [a - v for a, v in zip(af, s_qr)] + [a - v for a, v in zip(x, s[:n])]
    pobj = dot(c, x)
    dobj = -dot(b, z_qr)
    sz = dot(s, z)
    ordinary = left_fold(float(a) * float(b) for a, b in zip(s, z))
    compensated = math.fsum(float(a) * float(b) for a, b in zip(s, z))
    cone_gaps = [dot(sb, zb) for sb, zb in zip(ss, zz)]
    return {
        'status': status, 'x_min': min(x), 'z_domain_min': min(z[:n]),
        's_domain_min': min(s[:n]),
        'raw_qr_min_head': min(min(af[o], af[o + 1]) for o in range(0, len(af), dims[0])),
        's_qr_min_head': min(min(block[:2]) for block in ss),
        'z_qr_min_head': min(min(block[:2]) for block in zz),
        'raw_qr_min_det': min(aq), 's_qr_min_det': min(sq), 'z_qr_min_det': min(zq),
        'raw_qr_negative_det_count': sum(v < ZERO for v in aq),
        's_qr_negative_det_count': sum(v < ZERO for v in sq),
        'z_qr_negative_det_count': sum(v < ZERO for v in zq),
        'rp_inf': max(map(abs, rp)), 'rp_rel_l2': l2(rp) / (ONE + l2(b)),
        'rd_inf': max(map(abs, rd)), 'rd_rel_l2': l2(rd) / (ONE + l2(c)),
        'pobj': pobj, 'dobj': dobj, 'pobj_minus_dobj': pobj - dobj,
        'objective_gap_rel': (pobj - dobj) / (ONE + abs(pobj)),
        'sz': sz, 'sz_rel': sz / (ONE + abs(pobj)),
        'sz_float_error': Decimal.from_float(ordinary) - sz,
        'sz_fsum_error': Decimal.from_float(compensated) - sz,
        'sz_abs_prod_sum': sum(abs(a * b) for a, b in zip(s, z)),
        'sz_orth': dot(s[:n], z[:n]),
        'sz_largest_cone': max(cone_gaps), 'sz_smallest_cone': min(cone_gaps),
        'worst_jdet_s': det_errors(s, dims, n), 'worst_jdet_z': det_errors(z, dims, n),
    }


def nt_block(s, z, policy):
    jds = s[0] * s[0] - dot(s[1:], s[1:])
    jdz = z[0] * z[0] - dot(z[1:], z[1:])
    if policy != 'full_decimal':
        s, z = list(map(float, s)), list(map(float, z))
        if policy in ('exact_input_det', 'exact_input_and_w_det'):
            jds, jdz = float(jds), float(jdz)
        else:
            jds = s[0] * s[0] - left_fold(v * v for v in s[1:])
            jdz = z[0] * z[0] - left_fold(v * v for v in z[1:])
    if jds <= 0 or jdz <= 0:
        return None, (jds, jdz)
    if policy == 'full_decimal':
        sqrt, q, summer = Decimal.sqrt, Decimal('0.25'), sum
    else:
        sqrt, q, summer = math.sqrt, 0.25, left_fold
    rs, rz = sqrt(jds), sqrt(jdz)
    bs = [v / rs for v in s]
    bz = [v / rz for v in z]
    gamma = sqrt((1 + summer(a * b for a, b in zip(bs, bz))) / 2)
    eta = (jds / jdz) ** q
    w = [((a + (b if i == 0 else -b)) / (2 * gamma)) * eta
         for i, (a, b) in enumerate(zip(bs, bz))]
    if policy == 'exact_input_and_w_det':
        det_w = eta * eta
    else:
        det_w = w[0] * w[0] - summer(v * v for v in w[1:])
    matrix = [2 * wr * wc - (det_w * (1 if r == 0 else -1) if r == c else 0)
              for r, wr in enumerate(w) for c, wc in enumerate(w)]
    return matrix, (jds, jdz, det_w, eta * eta)


def nt_audit(cbf_path, dump_path):
    c, _, _, dims = rows(cbf_path)
    status, vals = dump(dump_path)
    s, z = vals['s'], vals['z']
    off = len(c)
    policies = ['baseline', 'exact_input_det', 'exact_input_and_w_det']
    result = {policy: {'nonfinite': [], 'worst_rel_w2_fro': (ZERO,),
                       'worst_rel_w2z': (ZERO,), 'worst_rel_w_det': (ZERO,)}
              for policy in policies}
    for block, dim in enumerate(dims):
        sb, zb = s[off:off + dim], z[off:off + dim]
        truth, truths = nt_block(sb, zb, 'full_decimal')
        if truth is None:
            raise ValueError((block, truths))
        for policy, measures in result.items():
            matrix, data = nt_block(sb, zb, policy)
            if matrix is None:
                measures['nonfinite'].append((block, data, truths))
                continue
            matrix = list(map(Decimal.from_float, matrix))
            det_w = abs(Decimal.from_float(data[2]) - truths[3]) / truths[3]
            err = l2([x - y for x, y in zip(matrix, truth)]) / l2(truth)
            resid = [dot(matrix[i * dim:(i + 1) * dim], zb) - v
                     for i, v in enumerate(sb)]
            measures['worst_rel_w_det'] = max(measures['worst_rel_w_det'], (det_w, block, data, truths))
            measures['worst_rel_w2_fro'] = max(measures['worst_rel_w2_fro'], (err, block, data, truths))
            measures['worst_rel_w2z'] = max(measures['worst_rel_w2z'], (l2(resid) / l2(sb), block, data, truths))
        off += dim
    return {'status': status, **result}


def active_audit(cbf_path, dump_path):
    import mpmath as mp
    import numpy as np

    mp.mp.dps = 60
    cv = lambda x: mp.mpf(str(x))
    c, matrix, b, dims = rows(cbf_path)
    _, vals = dump(dump_path)
    n = len(c)
    assert n <= 40 and len(dims) <= 10
    f = mp.matrix(list(map(cv, c)))
    constraints = []
    for i in range(n):
        linear = mp.zeros(n, 1)
        linear[i] = -1
        constraints.append((f'L+{i}', mp.zeros(n), linear, mp.mpf(0), vals['z'][i]))
    qr = []
    off = 0
    for idx, dim in enumerate(dims):
        M = mp.zeros(dim, n)
        for i, row in enumerate(matrix[off:off + dim]):
            for j, a in row:
                M[i, j] += cv(a)
        d = mp.matrix(list(map(cv, b[off:off + dim])))
        F = mp.eye(dim)
        F[0, 0] = F[1, 1] = 0
        F[0, 1] = F[1, 0] = -1
        u, v, *_ = (M * mp.matrix(list(map(cv, vals['x']))) + d)
        dual = from_soc(vals['z'], dim, off + n)
        constraints.append((f'QR{idx}', 2 * (M.T * F * M), 2 * (M.T * F * d),
                            (d.T * F * d)[0], cv(dual[0]) / (2 * v)))
        qr.append((M, d))
        off += dim
    threshold = mp.mpf('1e-6')
    chosen = [i for i, (_, _, _, _, lam) in enumerate(constraints) if cv(lam) > threshold]
    x = mp.matrix(list(map(cv, vals['x'])))
    lambdas = [cv(constraints[i][4]) for i in chosen]

    def kkt(x, lam):
        H = mp.zeros(n)
        g = mp.matrix(f)
        G = mp.zeros(len(chosen), n)
        r = []
        for row, (i, mult) in enumerate(zip(chosen, lam)):
            _, h, a, b0, _ = constraints[i]
            grad = h * x + a
            g += mult * grad
            H += mult * h
            for j in range(n):
                G[row, j] = grad[j]
            r.append((x.T * h * x)[0] / 2 + (a.T * x)[0] + b0)
        J = mp.zeros(n + len(chosen))
        J[:n, :n] = H
        J[n:, :n] = G
        J[:n, n:] = G.T
        return mp.matrix(list(g) + r), J, G

    errors = []
    for _ in range(8):
        residual, J, gradient = kkt(x, lambdas)
        errors.append(float(mp.norm(residual, mp.inf)))
        if errors[-1] < 1e-55:
            break
        step = mp.lu_solve(J, -residual)
        x += step[:n, 0]
        lambdas = [v + step[n + i] for i, v in enumerate(lambdas)]
    primal = [(x.T * h * x)[0] / 2 + (a.T * x)[0] + b0
              for _, h, a, b0, _ in constraints]
    sigma = np.linalg.svd(np.array(gradient.tolist(), dtype=float), compute_uv=False)
    dual_map = dict(zip(chosen, lambdas))
    strict_domain = min(x[i] + dual_map.get(i, 0) for i in range(n))
    strict_soc = []
    for i, (M, d) in enumerate(qr):
        u, v, *w = M * x + d
        lam = dual_map.get(n + i, 0)
        uvw = [u + 2 * lam * v, v + 2 * lam * u] + [t - 2 * lam * t for t in w]
        head, tail = (uvw[0] + uvw[1]) / mp.sqrt(2), (uvw[0] - uvw[1]) / mp.sqrt(2)
        strict_soc.append(head - mp.norm([tail] + uvw[2:]))
    return {'active': [constraints[i][0] for i in chosen], 'newton_inf': errors,
            'obj': float((f.T * x)[0]), 'inactive_max_g': float(max(v for i, v in enumerate(primal) if i not in chosen)),
            'active_dual_min': float(min(lambdas)), 'sigma_min': float(sigma[-1]), 'sigma_max': float(sigma[0]),
            'min_domain_x_plus_z': float(strict_domain), 'min_soc_s_plus_z_margin': float(min(strict_soc))}


def large_active_audit(cbf_path, dump_path):
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    from threadpoolctl import threadpool_limits

    c, matrix, b, dims = rows(cbf_path)
    _, vals = dump(dump_path)
    n = len(c)
    c, b = np.array(c, dtype=float), np.array(b, dtype=float)
    x = np.array(vals['x'], dtype=float)
    orth_mult = np.array(vals['z'][:n], dtype=float)
    off = 0
    cones = []
    for dim in dims:
        rows_, cols, entries = [], [], []
        for i, row in enumerate(matrix[off:off + dim]):
            for j, value in row:
                rows_.append(i)
                cols.append(j)
                entries.append(float(value))
        M = sp.csr_matrix((entries, (rows_, cols)), shape=(dim, n))
        F = sp.eye(dim, format='lil')
        F[0, 0] = F[1, 1] = 0
        F[0, 1] = F[1, 0] = -1
        F = F.tocsr()
        d = b[off:off + dim]
        affine = M @ x + d
        lam = float(from_soc(vals['z'], dim, n + off)[0]) / (2 * affine[1])
        cones.append((M, d, F, lam, affine @ F @ affine))
        off += dim
    fixed = orth_mult > x
    active = [i for i, (_, _, _, lam, fun) in enumerate(cones) if lam > -fun]
    chosen = [cones[i] for i in active]
    free = np.flatnonzero(~fixed)
    nx, nc = len(free), len(active)
    X = x.copy()
    X[fixed] = 0
    lag = np.array([cone[3] for cone in chosen])
    aff_free = [M[:, free] for M, *_ in chosen]
    HX = [(2 * R.T @ F @ R).tocsc() for R, (_, _, F, _, _) in zip(aff_free, chosen)]
    rhs_hist = []
    for _ in range(10):
        affine = [M @ X + d for M, d, *_ in chosen]
        G = sp.vstack([sp.csr_matrix(2 * R.T @ F @ ax) for R, (_, _, F, _, _), ax
                       in zip(aff_free, chosen, affine)], format='csc')
        g = np.array([ax @ F @ ax for (_, _, F, _, _), ax in zip(chosen, affine)])
        rhs = -np.concatenate([c[free] + G.T @ lag, g])
        rhs_hist.append(float(np.max(np.abs(rhs))))
        if rhs_hist[-1] < 1e-11:
            break
        H = sum(mult * mat for mult, mat in zip(lag, HX))
        J = sp.bmat([[H, G.T], [G, sp.csc_matrix((nc, nc))]], format='csc')
        step = spsolve(J, rhs)
        X[free] += step[:nx]
        lag += step[nx:]
    lagmap = dict(zip(active, lag))
    rd = c.copy()
    cone_margins = []
    cone_values = []
    for i, (M, d, F, _, _) in enumerate(cones):
        ax = M @ X + d
        lam = lagmap.get(i, 0)
        grad = 2 * F @ ax
        rd += lam * (M.T @ grad)
        sz_sum = ax - lam * grad
        head = (sz_sum[0] + sz_sum[1]) / math.sqrt(2)
        tail = np.concatenate(([(sz_sum[0] - sz_sum[1]) / math.sqrt(2)], sz_sum[2:]))
        cone_margins.append(float(head - np.linalg.norm(tail)))
        cone_values.append(float(ax @ F @ ax))
    with threadpool_limits(limits=1):
        sigma = np.linalg.svd(G.toarray(), compute_uv=False)
    return {'n': n, 'active_orth': int(fixed.sum()), 'active_qr': nc, 'n_free': nx,
            'newton_inf': rhs_hist, 'obj': float(c @ X), 'sigma_min_free': float(sigma[-1]),
            'sigma_max_free': float(sigma[0]), 'x_min_free': float(X[free].min()),
            'min_multiplier_orth': float(rd[fixed].min()), 'min_multiplier_qr': float(lag.min()),
            'inactive_qr_max_g': max(v for i, v in enumerate(cone_values) if i not in lagmap),
            'min_soc_s_plus_z_margin': min(cone_margins)}


def replay_captured(cbf_path, capture, iteration):
    import mpmath as mp
    import struct

    mp.mp.dps = 60
    def raw(name):
        data = (capture / name).read_bytes()
        return [mp.mpf(v) for v in struct.unpack(f'<{len(data) // 8}d', data)]

    def state(name):
        return mp.matrix(raw(f'it{iteration}_{name}'))

    c, G_rhs = mp.matrix(raw('scaled_c')), mp.matrix(raw('scaled_h'))
    n, m = len(c), len(G_rhs)
    c_cbf, _, _, dim_qr = rows(cbf_path)
    assert len(c_cbf) == n and n + sum(dim_qr) == m and not raw('scaled_a_val')
    col, row, val = map(raw, ('scaled_g_col', 'scaled_g_row', 'scaled_g_val'))
    G = mp.zeros(m, n)
    for j in range(n):
        for k in range(int(col[j]), int(col[j + 1])):
            G[int(row[k]), j] = val[k]
    x, s, z = map(state, ('x', 's', 'z'))
    rx, rz = c + G.T * z, G * x + s - G_rhs
    e = mp.zeros(m, 1)
    ranges = []
    off = 0
    for dim in [1] * n + dim_qr:
        ids = slice(off, off + dim)
        ranges.append(ids)
        e[off] = 1
        off += dim

    def jd(v):
        return v[0] ** 2 - mp.fsum(w ** 2 for w in v[1:])

    def geom(sv, zv, policy):
        if len(sv) == 1:
            t = mp.sqrt(sv[0] / zv[0])
            return mp.matrix([[t]]), mp.matrix([[1 / t]])
        if policy == 'f64-input-det':
            js, jz = (mp.mpf(float(v[0]) ** 2 - left_fold(float(t) ** 2 for t in v[1:]))
                      for v in (sv, zv))
        else:
            js, jz = jd(sv), jd(zv)
        if js <= 0 or jz <= 0:
            raise ValueError(f'NT determinant(s) nonpositive: {float(js), float(jz)}')
        a, b = sv / mp.sqrt(js), zv / mp.sqrt(jz)
        gam = mp.sqrt((1 + mp.fdot(a, b)) / 2)
        wb = mp.matrix([(a[i] + b[i] * (1 if i == 0 else -1)) / (2 * gam)
                        for i in range(len(a))])
        eta = mp.sqrt(mp.sqrt(js / jz))
        W, inv = mp.eye(len(a)), mp.eye(len(a))
        W[0, 0] = inv[0, 0] = wb[0]
        for i in range(1, len(a)):
            W[i, 0] = W[0, i] = wb[i]
            inv[i, 0] = inv[0, i] = -wb[i]
            for j in range(1, len(a)):
                W[i, j] += wb[i] * wb[j] / (1 + wb[0])
                inv[i, j] = W[i, j]
        return eta * W, inv / eta

    def blkmul(mats, vect):
        out = mp.zeros(m, 1)
        for ids, mat in zip(ranges, mats):
            out[ids, 0] = mat * vect[ids, 0]
        return out

    def prod(a, b):
        out = mp.zeros(m, 1)
        for ids in ranges:
            av, bv = a[ids, 0], b[ids, 0]
            out[ids.start] = mp.fdot(av, bv)
            for i in range(1, len(av)):
                out[ids.start + i] = av[0] * bv[i] + bv[0] * av[i]
        return out

    def divide(lam, target):
        out = mp.zeros(m, 1)
        for ids in ranges:
            lv, tv = lam[ids, 0], target[ids, 0]
            out[ids.start] = (lv[0] * tv[0] - mp.fdot(lv[1:], tv[1:])) / jd(lv)
            for i in range(1, len(lv)):
                out[ids.start + i] = (tv[i] - out[ids.start] * lv[i]) / lv[0]
        return out

    def step_length(point, direction, exact_root):
        cap = mp.mpf('1e16')
        eps = mp.mpf(0) if exact_root else mp.mpf('1e-14')
        best = (cap, -1)
        for idx, ids in enumerate(ranges):
            v, d = point[ids, 0], direction[ids, 0]
            roots = []
            if d[0] < 0:
                roots.append(-v[0] / d[0])
            if len(v) > 1:
                a, b, c0 = jd(d), 2 * (v[0] * d[0] - mp.fdot(v[1:], d[1:])), jd(v)
                if not a or abs(a) < eps:
                    if b and abs(b) >= eps:
                        roots.append(-c0 / b)
                else:
                    disc = b * b - 4 * a * c0
                    if disc >= 0:
                        roots.extend(((-b - mp.sqrt(disc)) / (2 * a), (-b + mp.sqrt(disc)) / (2 * a)))
            for value in roots:
                if 0 < value < best[0]:
                    best = (value, idx)
        return best

    nu = len(ranges)
    mu = mp.fdot(s, z) / nu
    delta, theta = mp.mpf(float(1e-10)), mp.mpf(float(.99))

    def exact_step(policy, exact_root, w2_policy='exact'):
        W, Wi = zip(*(geom(s[ids, 0], z[ids, 0], policy) for ids in ranges))
        inverse_w2 = []
        for ids, wh, wih in zip(ranges, W, Wi):
            if w2_policy == 'exact':
                inverse_w2.append(wih * wih)
                continue
            d = len(wh.tolist())
            if w2_policy == 'round_exact' or d == 1:
                rounded = [[mp.mpf(float(v)) for v in row] for row in (wh * wh).tolist()]
            else:
                sb = [Decimal.from_float(float(v)) for v in s[ids, 0]]
                zb = [Decimal.from_float(float(v)) for v in z[ids, 0]]
                entries, dets = nt_block(sb, zb, w2_policy)
                if entries is None:
                    raise ValueError(f'{w2_policy} nonpositive det: {dets}')
                rounded = [[mp.mpf(entries[i * d + j]) for j in range(d)] for i in range(d)]
            inverse_w2.append(mp.matrix(rounded) ** -1)
        U_G = mp.zeros(m, n)
        for ids, inv in zip(ranges, inverse_w2):
            U_G[ids, :] = inv * G[ids, :]
        normal = delta * mp.eye(n) + G.T * U_G
        lam = blkmul(W, z)

        def solve(rc):
            rhs = rz + blkmul(W, rc)
            q = blkmul(inverse_w2, rhs)
            dx = mp.lu_solve(normal, -rx - G.T * q)
            dz = U_G * dx + q
            ds = -rz - G * dx
            err = [delta * dx + G.T * dz + rx, G * dx + ds + rz,
                   blkmul(Wi, ds) + blkmul(W, dz) - rc]
            return dx, dz, ds, max(mp.norm(v, mp.inf) for v in err)

        dxa, dza, dsa, aff_err = solve(-lam)
        asa, aza = step_length(s, dsa, exact_root), step_length(z, dza, exact_root)
        aa = min(1, asa[0], aza[0])
        mu_aff = mp.fdot(s + aa * dsa, z + aa * dza) / nu
        sigma = (mu_aff / mu) ** 3
        corr = prod(blkmul(Wi, dsa), blkmul(W, dza))
        rc = divide(lam, sigma * mu * e - prod(lam, lam) - corr)
        dx, dz, ds, cor_err = solve(rc)
        ast, azt = step_length(s, ds, exact_root), step_length(z, dz, exact_root)
        ac = min(1, theta * min(ast[0], azt[0]))
        return {'alpha_aff': aa, 'alpha': ac, 'sigma': sigma,
                'bound_aff_s': asa, 'bound_aff_z': aza, 'bound_s': ast, 'bound_z': azt,
                'mu_after': mp.fdot(s + ac * ds, z + ac * dz) / nu,
                'aff_resid_inf': aff_err, 'cor_resid_inf': cor_err,
                'dx_aff_norm': mp.norm(dxa), 'dx_norm': mp.norm(dx),
                'dz_norm': mp.norm(dz), 'ds_norm': mp.norm(ds)}

    result = {'iteration': iteration, 'delta': delta, 'theta': theta, 'mu': mu}
    if (capture / f'it{iteration}_alpha').exists():
        ca, cc = state('alpha')
        dxa, dx, dz, ds = map(state, ('dx_a', 'dx', 'dz', 'ds'))
        result['captured_f64'] = {'alpha_aff': ca, 'alpha': cc, 'dx_aff_norm': mp.norm(dxa),
                                  'dx_norm': mp.norm(dx), 'dz_norm': mp.norm(dz), 'ds_norm': mp.norm(ds),
                                  'S_exact_bound_on_f64_direction': step_length(s, ds, True),
                                  'Z_exact_bound_on_f64_direction': step_length(z, dz, True),
                                  'mu_after': mp.fdot(s + cc * ds, z + cc * dz) / nu,
                                  'cor_dual_linear_resid_inf': mp.norm(delta * dx + G.T * dz + rx, mp.inf),
                                  'cor_primal_linear_resid_inf': mp.norm(G * dx + ds + rz, mp.inf)}
    cases = [('exact', False, 'exact'), ('exact', True, 'exact'), ('f64-input-det', False, 'exact'),
             ('exact', False, 'round_exact'), ('exact', False, 'baseline'),
             ('exact', False, 'exact_input_and_w_det')]
    for policy, root, w2_policy in cases:
        key = f'{policy}/{"quadratic" if root else "1e-14-root"}'
        if w2_policy != 'exact':
            key += f'/W2:{w2_policy}'
        try:
            result[key] = exact_step(policy, root, w2_policy)
        except (ValueError, ZeroDivisionError) as err:
            result[key] = str(err)
    return result


if __name__ == '__main__':
    operations = {'--active': active_audit, '--nt': nt_audit, '--large-active': large_active_audit}
    action = sys.argv[3] if sys.argv[3:] else ''
    inputs = Path(sys.argv[1]), Path(sys.argv[2])
    if action == '--replay':
        payload = replay_captured(*inputs, int(sys.argv[4]))
    else:
        payload = operations.get(action, metrics)(*inputs)
    rendered = json.dumps(payload, default=float, indent=2)
    if '--save' in sys.argv:
        Path(sys.argv[sys.argv.index('--save') + 1]).write_text(rendered + '\n')
    print(rendered)
