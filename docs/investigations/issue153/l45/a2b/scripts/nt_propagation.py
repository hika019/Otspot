#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B(5)(6): NT 中間演算への誤差伝播 (60桁参照) と境界距離 (fraction-to-boundary)
との整合。加えて README の「現行 jdet ≤0 / 厳密 >0」メカニズムの再現例生成。

 Chains: naive / neum / fma / eft(+adapt sqrt) / dd / fact(sqrt 因子形)。
 参照: mp_chain (mpmath dps=60, 格納 f64 ビットに対する厳密パイプライン)。
 状態: (i) checkpoint 相当の近傍状態 (ξ_s ∈ [1e-3, 1e2] を対数グリッド,
       z は中間条件), (ii) README 再現 (naive ≤ 0 < exact かつ scale ~ README).
 境界根: code の smallest_positive_root (naive) と stable 版 (q 公式 + dd disc +
       相対 eps) を mpmath 根と比較。
"""
import math
import random
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f1_lib as F
import mpmath
from fractions import Fraction as Fr

U = 2**-52
DPS = 60

CHAINS = {
    'a_naive': dict(jdetfn=F.jdet_naive, dotfn=F.dot_naive, sqrtj=None),
    'c_neum': dict(jdetfn=F.jdet_neumaier, dotfn=F.dot_neumaier, sqrtj=None),
    'b_fma': dict(jdetfn=F.jdet_fma, dotfn=F.dot_eft, sqrtj=None),
    'd_eft': dict(jdetfn=lambda v: F.jdet_eft(v)[0], dotfn=F.dot_eft, sqrtj=None),
    'd_eft_adapt': dict(jdetfn=lambda v: (lambda t: t[0] if abs(t[0]) > t[1]
                                          else float(F.jdet_exact_int(v)))
                        (F.jdet_eft(v)),
                        dotfn=F.dot_eft,
                        sqrtj=lambda v: F.sqrt_jdet_factored(v)[0]),
    'e_dd': dict(jdetfn=F.jdet_dd, dotfn=F.dot_dd, sqrtj=None),
    'f_fact': dict(jdetfn=F.jdet_factored, dotfn=F.dot_neumaier,
                   sqrtj=lambda v: F.sqrt_jdet_factored(v)[0]),
}


def rel(a, b):
    """|a-b|/|b| with mp or float inputs."""
    b = float(b)
    a = float(a)
    if b == 0 or not math.isfinite(a) or not math.isfinite(b):
        return None
    return abs(a - b) / abs(b)


def chain_errors(s, z):
    ref = F.mp_chain(s, z, dps=DPS)
    row = {}
    if ref['domain_fail']:
        return None
    lam_ref = float(ref['eta'] ** 2 * (ref['w0'] - ref['t']) ** 2)
    for name, cfg in CHAINS.items():
        ch = F.nt_chain(s, z, **cfg)
        if ch.get('domain_fail'):
            row[name] = {'domain_fail': True, 'ss': ch['ss'], 'zz': ch['zz']}
            continue
        # lambda_min from stored w (as the dense KKT block sees it):
        w = ch['w']
        det_w = ch['det_w']
        # 2x2-reduced eigenvalues of stored P(w) with *stored* det_w:
        t = ch['t']
        w0 = ch['w0']
        tr = 2 * (w0 * w0 + t * t)
        detB = det_w * (2 * (w0 * w0 - t * t) - det_w)
        disc = tr * tr - 4 * detB
        eig_lo = (tr - math.sqrt(max(disc, 0.0))) / 2
        lam_stored = min(det_w if len(w) >= 3 else float('inf'), eig_lo)
        row[name] = {
            'relerr_ss': rel(ch['ss'], ref['ss']),
            'relerr_zz': rel(ch['zz'], ref['zz']),
            'relerr_gamma': rel(ch['gamma'], ref['gamma']),
            'relerr_eta': rel(ch['eta'], ref['eta']),
            'relerr_wbar0': rel(ch['wbar'][0], ref['wbar'][0]),
            'relerr_wbar1': max((rel(ch['wbar'][k], ref['wbar'][k]) or 0.0)
                                for k in range(1, len(w))),
            'relerr_det_w': rel(det_w, ref['det_w']),
            'lam_min_stored_vs_true': (None if lam_ref == 0 else
                                       (lam_stored - lam_ref) / lam_ref),
            'lam_min_ref': lam_ref,
            'neg_lam_stored': lam_stored < 0,
        }
    return {'ref': {'ss': float(ref['ss']), 'zz': float(ref['zz']),
                    'lam_min': lam_ref}, 'chains': row}


def states():
    rng = random.Random(3)
    out = []
    for ixi in range(-3, 3):        # xi_s from 1e-3 to 1e2 (log steps x10)
        for rep in range(4):
            d = rng.choice([3, 5, 9])
            ts = [rng.gauss(0, 1) for _ in range(d - 1)]
            Ts = sum(t * t for t in ts)
            xi = 10.0 ** ixi
            hs = math.sqrt(Ts * (1 + 2 * xi * U))
            s = [hs] + ts
            tz = [rng.gauss(0, 1) for _ in range(d - 1)]
            Tz = sum(t * t for t in tz)
            xiz = 10.0 ** rng.randint(-2, 2)
            hz = math.sqrt(Tz * (1 + 2 * xiz * U))
            z = [hz] + tz
            out.append((f'xi_s=1e{ixi}', s, z))
    # extreme: tiny z-side det like checkpoint z_qr_min_det ~1.4e-24
    for rep in range(4):
        d = 4
        ts = [rng.gauss(0, 1) for _ in range(d - 1)]
        Ts = sum(t * t for t in ts)
        s = [math.sqrt(Ts * (1 + 2 * 3.0 * U))] + ts
        t2 = [0.6, 0.8, 0.0]  # exact |t|=1
        hz = 1.0 + 1.5 * 2**-52
        z = [hz] + t2
        out.append(('zdet~1e-16scale', s, z))
    return out


def readme_mechanism_repro(ntries=60000):
    """README: naive jdet <= 0 while exact jdet > 0, magnitude ~1e-15.
    Build s with two-term tail and search mantissas reproducing the
    *mechanism* (not the exact checkpoint bits)."""
    rng = random.Random(5)
    found = []
    tries = 0
    while len(found) < 12 and tries < ntries:
        tries += 1
        t1 = rng.gauss(0, 1)
        t2 = rng.gauss(0, 1)
        T = t1 * t1 + t2 * t2
        s0 = math.sqrt(T + rng.uniform(0.01, 1.0) * U * 2 * T)
        v = [s0, t1, t2]
        nv = F.jdet_naive(v)
        ex = F.jdet_exact(v)
        if nv <= 0 and ex > 0:
            s0sq = Fr(v[0]) * Fr(v[0])
            scale = s0sq + (s0sq - ex)
            xi = float(ex / (Fr(U) * scale))
            found.append({'naive': nv, 'exact': float(ex), 'xi': xi,
                          's': v})
    return {'tries': tries, 'flips': found[:12]}


# ---- boundary root (B6) ----
def code_root(a, b, c):
    """literal port of cone.rs smallest_positive_root."""
    eps = 1e-14
    if abs(a) < eps:
        if abs(b) < eps:
            return None
        x = -c / b
        return x if x > 0 else None
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    r1 = (-b - sq) / (2.0 * a)
    r2 = (-b + sq) / (2.0 * a)
    cands = [r for r in (r1, r2) if r > 0]
    return min(cands) if cands else None


def stable_root(a, b, c):
    """q-form + dd dot products + RELATIVE eps on coefficients."""
    scale = max(abs(a), abs(b), abs(c), 1.0)
    eps = 8 * U * scale
    if abs(a) < eps:
        if abs(b) < eps:
            return None
        x = -c / b
        return x if x > 0 else None
    ddisc = F.two_prod(b, b)
    p, l = F.two_prod(4.0 * a, c)
    disc = F.dd_to_f64(F.dd_add(ddisc, F.dd_neg((p, l))))
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    if b == 0:
        r1 = -sq / (2 * a)
        r2 = sq / (2 * a)
    else:
        q = -(b + math.copysign(sq, b)) / 2.0
        r1 = q / a
        r2 = c / q if q != 0 else None
    cands = [r for r in (r1, r2) if r is not None and r > 0]
    return min(cands) if cands else None


def mp_root(a, b, c):
    mpmath.mp.dps = DPS
    A, B, C = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(c)
    if A == 0:
        return None if B == 0 else (-C / B if -C / B > 0 else None)
    disc = B * B - 4 * A * C
    if disc < 0:
        return None
    sq = mpmath.sqrt(disc)
    rs = [(-B - sq) / (2 * A), (-B + sq) / (2 * A)]
    rs = [r for r in rs if r > 0]
    return min(rs) if rs else None


def root_suite(n=3000, seed=21):
    rng = random.Random(seed)
    stats = {'code': [], 'stable': [], 'code_none_when_true': 0,
             'stable_none_when_true': 0, 'code_pos_when_true_none': 0,
             'scale_dep_hits': 0}
    for _ in range(n):
        d = rng.choice([3, 5])
        w1 = [rng.gauss(0, 1) for _ in range(d - 1)]
        T1 = sum(t * t for t in w1)
        # w near boundary (cc small) like the stall regime
        xi = 10.0 ** rng.uniform(-14, 2)
        w0 = math.sqrt(T1 * (1 + 2 * xi * U))
        w = [w0] + w1
        dw1 = [rng.gauss(0, 1) * 0.01 for _ in range(d - 1)]
        dw0 = -abs(rng.gauss(0, 1)) * 0.1 - 0.01
        dw = [dw0] + dw1
        aa = dw0 * dw0
        bb = 2 * w0 * dw0
        cc = w0 * w0
        for k in range(1, d):
            aa -= dw[k] * dw[k]
            bb -= 2 * w[k] * dw[k]
            cc -= w[k] * w[k]
        rtrue = mp_root(aa, bb, cc)
        rc = code_root(aa, bb, cc)
        rs = stable_root(aa, bb, cc)
        if rtrue is not None:
            rt = float(rtrue)
            if rc is not None:
                stats['code'].append(abs(rc - rt) / rt)
            else:
                stats['code_none_when_true'] += 1
            if rs is not None:
                stats['stable'].append(abs(rs - rt) / rt)
            else:
                stats['stable_none_when_true'] += 1
        else:
            if rc is not None:
                stats['code_pos_when_true_none'] += 1
        # absolute-eps scale dependence probe: scale (w,dw) by 2^-30
        f = 2.0**-30
        w2 = [x * f for x in w]
        dw2 = [x * f for x in dw]
        rc2 = code_root(*_quad(w2, dw2))
        if (rc is None) != (rc2 is None):
            stats['scale_dep_hits'] += 1
    for k in ('code', 'stable'):
        v = sorted(stats[k]) or [0.0]
        stats[k + '_relerr'] = {
            'max': v[-1], 'p99': v[int(0.99 * (len(v) - 1))],
            'median': v[len(v) // 2]}
        del stats[k]
    return stats


def _quad(w, dw):
    d = len(w)
    aa = dw[0] * dw[0]
    bb = 2 * w[0] * dw[0]
    cc = w[0] * w[0]
    for k in range(1, d):
        aa -= dw[k] * dw[k]
        bb -= 2 * w[k] * dw[k]
        cc -= w[k] * w[k]
    return aa, bb, cc


def main():
    import time
    t0 = time.time()
    print('[nt] repro start', flush=True)
    repro = readme_mechanism_repro()
    print(f'[nt] repro done {time.time()-t0:.1f}s flips={len(repro["flips"])}', flush=True)
    t1 = time.time()
    root = root_suite()
    print(f'[nt] root done {time.time()-t1:.1f}s', flush=True)
    res = {'states': {}, 'readme_repro': repro, 'root': root}
    agg = {}
    for tag, s, z in states():
        r = chain_errors(s, z)
        if r is None:
            continue
        for name, row in r['chains'].items():
            d = agg.setdefault(name, {'n': 0, 'domain_fail': 0,
                                      'neg_lam_stored': 0,
                                      'relerr_ss': [], 'relerr_zz': [],
                                      'relerr_gamma': [], 'relerr_eta': [],
                                      'relerr_wbar0': [], 'relerr_wbar1': [],
                                      'relerr_det_w': [],
                                      'lam_rel': []})
            d['n'] += 1
            if row.get('domain_fail'):
                d['domain_fail'] += 1
                continue
            d['neg_lam_stored'] += 1 if row['neg_lam_stored'] else 0
            for kk in ('relerr_ss', 'relerr_zz', 'relerr_gamma', 'relerr_eta',
                       'relerr_wbar0', 'relerr_wbar1', 'relerr_det_w'):
                if row[kk] is not None:
                    d[kk].append(row[kk])
            if row['lam_min_stored_vs_true'] is not None:
                d['lam_rel'].append(row['lam_min_stored_vs_true'])
    summary = {}
    for name, d in agg.items():
        entry = {k: (max(d[k]) if d[k] else None)
                 for k in d if isinstance(d[k], list)}
        entry['n'] = d['n']
        entry['domain_fail'] = d['domain_fail']
        entry['neg_lam_stored'] = d['neg_lam_stored']
        summary[name] = entry
    res['chain_summary_maxrelerr'] = summary
    return res


if __name__ == '__main__':
    res = main()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'nt_propagation.json'), 'w') as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res['chain_summary_maxrelerr'], indent=1, default=str))
    print('ROOT:', json.dumps(res['root']))
