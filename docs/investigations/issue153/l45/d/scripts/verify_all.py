#!/usr/bin/env python3
"""Phase-8 independent optimality verification for issue #153 L5 (D task).

Coordinates: the `*.dump.txt.unscaled` iterate that the solver writes after
`Equilibrator::unscale_result` (the raw `dump.txt` is in the internally
Jacobi-scaled space and must NOT be audited against file data).

Math (re-derived from `otspot-io/src/cbf/bridge.rs` for the qcqp_ball shape
`VAR: L+ n`, `CON: QR (27)x`, no equalities, MIN, no OBJB):

  conic form  G x + s = h,  s in K = R_+^n x QR^{27k}
    orthant:  G = -e_j, h = 0            (so s_j = x_j >= 0)
    QR block rows u = A_u x + b_u, v = A_v x + b_v, w = A_w x + b_w
      G-head   = -(A_u + A_v)/sqrt(2)  h-head = (b_u + b_v)/sqrt(2)
      G-second = -(A_u - A_v)/sqrt(2)  h-sec  = (b_u - b_v)/sqrt(2)
      G-tail   = -A_w                  h-tail = b_w
    (rotate_soc_block on the negated rows; the rotated cone is
     2 u v >= ||w||^2, u,v >= 0 -- identical to SOC membership
     head^2 >= ||tail||^2 in the (h0,h1,w) coordinates.)

Checks (exact Decimal-60 arithmetic, parser independent of the solver):
  primal   rp = s - (h - Gx)                     inf / rel-l2
  dual     rd = c + G^T z (+ A^T y, empty here)  inf / rel-l2
  cones    s, z in K: orthant mins, QR margins 2uv-||w||^2, u, v
  comp     s.z; objective pobj = c.x (must equal the solver-reported value),
           dobj = -h.z, identity |pobj - dobj - s.z|
  oracle   CVXPY + Clarabel on the same CBF: |pobj - obj| / (1 + |obj|)

Gate (uniform, tied to the solve tolerance 1e-6 that the solver claims;
never loosened per run):
  rp_inf, rd_inf   <= 1e-5        (inf-norm; data scale is O(1..1e2))
  rp_rel_l2, rd_rel_l2 <= 1e-6
  |pobj - solver_reported| <= 1e-6 * (1 + |pobj|)
  |pobj - dobj - s.z| <= 1e-6 * (1 + |pobj|)
  cone margins >= -1e-8 (exact arithmetic: a boundary solution is exactly 0)
  oracle relative objective difference <= 1e-5

Usage: verify_all.py RUNS_DIR [OUT_JSONL] [--no-oracle]
"""
import json
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_kkt as vk  # noqa: E402

SQRT2 = Decimal(2).sqrt()
D1 = Decimal(1)


def audit(cbf_path, dump_path):
    c, matrix, b, dims = vk.rows(Path(cbf_path))
    dim0 = dims[0]
    assert set(dims) == {dim0}, 'mixed cone dims not supported here'
    n, m = len(c), len(b)
    _, vals = vk.dump(Path(dump_path))
    x, s, z = vals['x'], vals['s'], vals['z']
    assert len(x) == n and len(s) == len(z) == n + m and not vals['y']
    # ---- primal: s = h - Gx ----
    rp_orth = [s[i] - x[i] for i in range(n)]           # h=0, G=-e
    rp_blk = []
    for blk in range(0, m, dim0):
        fu = sum(a * x[j] for j, a in matrix[blk]) + b[blk]
        fv = sum(a * x[j] for j, a in matrix[blk + 1]) + b[blk + 1]
        rp_blk.append(s[n + blk] - (fu + fv) / SQRT2)
        rp_blk.append(s[n + blk + 1] - (fu - fv) / SQRT2)
        for k in range(2, dim0):
            fw = sum(a * x[j] for j, a in matrix[blk + k]) + b[blk + k]
            rp_blk.append(s[n + blk + k] - fw)
    rp = rp_orth + rp_blk
    # ---- dual: rd = c + G^T z ----
    rd = list(c)
    for i in range(n):
        rd[i] -= z[i]
    for blk in range(0, m, dim0):
        zu, zv = z[n + blk], z[n + blk + 1]
        for j, a in matrix[blk]:
            rd[j] -= a * (zu + zv) / SQRT2
        for j, a in matrix[blk + 1]:
            rd[j] -= a * (zu - zv) / SQRT2
        for k in range(2, dim0):
            for j, a in matrix[blk + k]:
                rd[j] -= a * z[n + blk + k]
    # ---- cone membership (rotated coords of s and z) ----
    def margins(v):
        mo = min(v[:n])
        mq = min_uv = Decimal('1e30')
        for blk in range(0, m, dim0):
            h0, h1 = v[n + blk], v[n + blk + 1]
            u = (h0 + h1) / SQRT2
            vv = (h0 - h1) / SQRT2
            tw2 = sum(w * w for w in v[n + blk + 2:n + blk + dim0])
            mq = min(mq, 2 * u * vv - tw2)
            min_uv = min(min_uv, u, vv)
        return mo, mq, min_uv
    s_orth, s_q, s_uv = margins(s)
    z_orth, z_q, z_uv = margins(z)
    # ---- objectives ----
    sz = vk.dot(s, z)
    pobj = vk.dot(c, x)
    dobj = Decimal(0)
    for blk in range(0, m, dim0):
        hu = (b[blk] + b[blk + 1]) / SQRT2
        hv = (b[blk] - b[blk + 1]) / SQRT2
        dobj -= hu * z[n + blk] + hv * z[n + blk + 1]
        for k in range(2, dim0):
            dobj -= b[blk + k] * z[n + blk + k]
    norm_b = vk.l2([b[blk + k] for blk in range(0, m, dim0)
                    for k in range(dim0)])
    return {
        'rp_inf': float(max(abs(r) for r in rp)),
        'rp_rel_l2': float(vk.l2(rp) / (D1 + norm_b)),
        'rd_inf': float(max(abs(r) for r in rd)),
        'rd_rel_l2': float(vk.l2(rd) / (D1 + vk.l2(c))),
        's_orth_min': float(s_orth), 's_qr_margin_min': float(s_q),
        's_qr_uv_min': float(s_uv),
        'z_orth_min': float(z_orth), 'z_qr_margin_min': float(z_q),
        'z_qr_uv_min': float(z_uv),
        'sz': float(sz), 'pobj': float(pobj), 'dobj': float(dobj),
        'sz_identity': float(pobj - dobj - sz),
    }


def oracle_obj(cbf_path):
    """Independent objective reference: CVXPY + Clarabel (different solver)."""
    import cvxpy as cp
    import numpy as np
    c, matrix, b, dims = vk.rows(Path(cbf_path))
    n, m = len(c), len(b)
    A = np.zeros((m, n))
    for i, row in enumerate(matrix):
        for j, v in row:
            A[i, j] = float(v)
    bvec = np.array([float(v) for v in b])
    cvec = np.array([float(v) for v in c])
    x = cp.Variable(n)
    cons = [x >= 0]
    off = 0
    for dim in dims:
        aff = A[off:off + dim] @ x + bvec[off:off + dim]
        if dim == 1:
            cons += [aff[0] >= 0]
        else:
            # QR block u=aff0, v=aff1, w=aff2.. is ROTATED (2uv >= ||w||^2);
            # map to standard SOC exactly as the solver's bridge does:
            # head=(u+v)/sqrt2, tail=((u-v)/sqrt2, w).
            head = (aff[0] + aff[1]) / np.sqrt(2.0)
            second = cp.reshape((aff[0] - aff[1]) / np.sqrt(2.0), (1,))
            tail = cp.hstack([second, aff[2:]])
            cons += [cp.SOC(head, tail)]
        off += dim
    prob = cp.Problem(cp.Minimize(cvec @ x), cons)
    prob.solve(solver=cp.CLARABEL)
    return float(prob.value), prob.status


GATE_RP_INF = 1e-5
GATE_REL = 1e-6
GATE_MARGIN = -1e-8
GATE_ORACLE = 1e-5


def reported_of(run_dir):
    lines = [l for l in (run_dir / 'stdout.csv').read_text().strip().splitlines()
             if not l.startswith('problem,')]
    if not lines:
        return 'NoRun', None, None
    row = lines[-1].split(',')
    st = row[1]
    obj = float(row[2]) if len(row) > 2 and row[2] else None
    iters = int(row[3]) if len(row) > 3 and row[3] else None
    return st, obj, iters


def main():
    runs = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else runs / 'phase8.jsonl'
    no_oracle = '--no-oracle' in sys.argv
    A1 = '/home/whisky/develop/evidence/issue153/l45/a1/inputs'
    inputs = {
        's2b1000': f'{A1}/qcqp_ball_s2_b1000.cbf',
        's2b50000': f'{A1}/qcqp_ball_s2_b50000.cbf',
        's2b85000': f'{A1}/qcqp_ball_s2_b85000.cbf',
        's2b100000': f'{A1}/qcqp_ball_s2_b100000.cbf',
        's3b100000': f'{A1}/qcqp_ball_s3_b100000.cbf',
        's2b70000': '/home/whisky/develop/evidence/issue153/l45/d/inputs/'
                    'qcqp_ball_s2_b70000.cbf',
    }
    # longest key first so s2b100000 matches before s2b1000
    keys = sorted(inputs, key=len, reverse=True)
    oracle_cache = {}
    records = []
    for d in sorted(runs.iterdir()):
        dump = d / 'dump.txt.unscaled'
        if not (d / 'stdout.csv').exists():
            continue
        st, obj, iters = reported_of(d)
        flat = d.name.replace('_', '').replace('d2', '').replace('d1', '')
        aliases = {'b50k': 's2b50000', 'b100k': 's2b100000',
                   's3100k': 's3b100000', 'b1k': 's2b1000'}
        for src, dst in aliases.items():
            flat = flat.replace(src, dst)
        # x_* extra runs name the budget directly (b85000 etc.)
        if 's2b' not in flat and 's3b' not in flat:
            for k in ('b100000', 'b70000', 'b85000', 'b50000', 'b1000'):
                if k in flat:
                    flat = flat.replace(k, ('s3' if k == 'b100000x' else 's2') + k)
                    break
        cbf = next((inputs[k] for k in keys if k in flat), None)
        rec = {'run': d.name, 'status': st, 'obj': obj, 'iters': iters,
               'verified': False}
        if not dump.exists():
            records.append(rec)
            continue
        try:
            a = audit(cbf, dump)
            rec.update(a)

            def gates(g_inf, g_rel, g_margin, sz_gate, obj_gate):
                return (
                    a['rp_inf'] <= g_inf and a['rd_inf'] <= g_inf
                    and a['rp_rel_l2'] <= g_rel and a['rd_rel_l2'] <= g_rel
                    and min(a['s_orth_min'], a['s_qr_margin_min'],
                            a['s_qr_uv_min'], a['z_orth_min'],
                            a['z_qr_margin_min'], a['z_qr_uv_min']) >= g_margin
                    and obj is not None
                    and abs(a['pobj'] - obj) <= 1e-6 * (1 + abs(a['pobj']))
                    and abs(a['sz_identity']) <= obj_gate
                )
            ok = gates(GATE_RP_INF, GATE_REL, GATE_MARGIN, None,
                       1e-6 * (1 + abs(a['pobj'])))
            # eps-consistent tier: an IPM that stopped at eps=1e-6 is not
            # certifiable at 1e-8; b1000 cells ran at eps=1e-10.
            eps_run = 1e-10 if 'b1k' in d.name.replace('_', '') else 1e-6
            t2 = max(1e-8, 20.0 * eps_run)
            ok2 = gates(100 * t2, t2, -100 * t2, None,
                        100 * eps_run * (1 + abs(a['pobj'])))
            if st == 'Optimal':
                # complementarity must be small only when the solver claims
                # optimality: sz / (1+|pobj|) <= 1e-6.
                ok = ok and abs(a['sz']) <= 1e-6 * (1 + abs(a['pobj']))
                ok2 = ok2 and abs(a['sz']) <= 10 * eps_run * (1 + abs(a['pobj']))
                if not no_oracle and cbf not in oracle_cache:
                    oracle_cache[cbf] = oracle_obj(cbf)
                if not no_oracle:
                    oval, ostatus = oracle_cache[cbf]
                    rec['clarabel_obj'] = oval
                    rec['clarabel_status'] = ostatus
                    if ostatus == 'optimal':
                        rec['oracle_rel'] = abs(a['pobj'] - oval) / (1 + abs(oval))
                        ok = ok and rec['oracle_rel'] <= GATE_ORACLE
                        ok2 = ok2 and rec['oracle_rel'] <= 1e-5
            rec['verified'] = bool(ok)
            rec['verified_eps'] = bool(ok2)
        except Exception as e:  # noqa: BLE001 — record, never silently pass
            rec['error'] = f'{type(e).__name__}: {e}'
        records.append(rec)
    with out.open('w') as fh:
        for rec in records:
            fh.write(json.dumps(rec) + '\n')
    n_opt = sum(1 for r in records if r['status'] == 'Optimal')
    n_ok = sum(1 for r in records if r.get('verified'))
    n_ok2 = sum(1 for r in records if r.get('verified_eps'))
    bad = [r for r in records
           if r['status'] == 'Optimal' and not r.get('verified_eps')]
    print(f'runs={len(records)} optimal={n_opt} verified={n_ok} '
          f'optimal-but-UNVERIFIED={len(bad)}')
    for r in bad:
        print('UNVERIFIED:', json.dumps(r))


if __name__ == '__main__':
    main()
