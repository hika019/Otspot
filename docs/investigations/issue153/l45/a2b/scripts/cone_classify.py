#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B(1)(2)(3)(4): jdet 候補の円錐判定正誤スイート.

真値系を2つ分離:
  stored : 格納 f64 ビットの厳密 jdet 符号 (Fraction/oracle)。
           → 「評価誤差」のみの分離。exact-int が 100% 出るべき。
  pre    : f64 丸め前の真実数状態の jdet 符号 (丸め情報で失われた分)。
           → どの f64 入力ベース手法にも到達不能な下限があることを示す。

ケース構成:
 exact-grid : (3,4,5) ピタゴラス三つ組 + 2進 dyadic head で
              stored==true (丸めゼロ)、dist を ulp 単位グリッドで振る。
 random     : 連続量から f64 へ丸めて stored ≠ true、ξ = jdet/(u(s0²+T)) を
              ±[0, 0.1, 0.5, 1, 2, 8, 64, 2^12] 帯で層化。
 scale-sweep: 全ベクトル ldexp 2^k, k ∈ [-537, 496] (overflow/underflow 域含む)。
 subnormal  : tail ~ 2^-1070 級。
出力: results/cone_classify.json
"""
import math
import random
import json
import sys
from fractions import Fraction as Fr

sys.path.insert(0, __file__.rsplit('/', 1)[0])
import f1_lib as F

U = 2**-52
KERN = {
    'a_naive':    lambda v: F.jdet_naive(v),
    'b_fma':      lambda v: F.jdet_fma(v),
    'c_neumaier': lambda v: F.jdet_neumaier(v),
    'd_eft':      lambda v: F.jdet_eft(v)[0],
    'e_dd':       lambda v: F.jdet_dd(v),
    'f_factored': lambda v: F.jdet_factored(v),
    'g_exactint': lambda v: (lambda a: float(a) if abs(a) < 1e308 else a)(F.jdet_exact_int(v)),
}
SIGN = {
    'a_naive':    lambda v: sgn(F.jdet_naive(v)),
    'b_fma':      lambda v: sgn(F.jdet_fma(v)),
    'c_neumaier': lambda v: sgn(F.jdet_neumaier(v)),
    'd_eft':      lambda v: sgn(F.jdet_eft(v)[0]),
    'd_eft_adapt': None,   # filled below (err-bound switch to exact)
    'e_dd':       lambda v: sgn(F.jdet_dd(v)),
    'f_factored': lambda v: sgn(F.jdet_factored(v)),
    'g_exactint': lambda v: sgn(F.jdet_exact_int(v)),
}


def sgn(x):
    if isinstance(x, float) and math.isnan(x):
        return 0   # NaN behaves as "nonpositive" downstream (sqrt fails first)
    return 0 if x == 0 else (1 if x > 0 else -1)


def eft_adapt_sign(v):
    val, err = F.jdet_eft(v)
    if abs(val) > err:
        return sgn(val)
    return sgn(F.jdet_exact_int(v))


SIGN['d_eft_adapt'] = lambda v: eft_adapt_sign(v)
KERN['d_eft_adapt'] = lambda v: (
    lambda t: t[0] if abs(t[0]) > t[1] else
    ((lambda a: float(a) if abs(a) < 1e308 else a)(F.jdet_exact_int(v))))(F.jdet_eft(v))


def exact_jdet(v):
    return F.jdet_exact(v)


def rel_err(val, exact):
    try:
        e = float(exact)
        v = float(val)
    except (OverflowError, ValueError):
        return None
    if e == 0 or not math.isfinite(v):
        return None
    return abs(v - e) / abs(e)


def _safe_xi(jx, scale):
    if scale == 0:
        return float('nan')
    try:
        return float(jx / (Fr(U) * scale))
    except OverflowError:
        return float('inf') if jx > 0 else float('-inf')


# ---------------- case builders ----------------
def grid_cases():
    """exact dyadic cases; ulp-grid dist. exactness of the head addition is
    asserted per case; cases where f64 cannot hold head0+delta exactly are
    re-tagged 'grid-rounded' (ground truth stays = stored bits)."""
    cases = []
    for p in (3, 17, 40, 60):     # tail size
        m = 91  # k of 3-4-5 triple
        q = 5 * m                  # exact |tail| numerator
        for c in (0, 1, 2, 4, 16, 64, 4096, 2**20):
            for sgnv in (1, -1):
                if c == 0 and sgnv < 0:
                    continue
                head0 = q / 2**p
                eh = math.frexp(head0)[1]          # head0 ~ 2^(eh-1)
                delta = sgnv * c * 2.0 ** (eh - 53)
                head = head0 + delta
                tail = [3 * m / 2**p, 4 * m / 2**p] + [0.0] * (p - 2)
                v = [head] + tail
                tag = 'grid' if Fr(head0) + Fr(delta) == Fr(head) else 'grid-rounded'
                cases.append((tag, v))
                # same construction shifted to extreme scales
                for k in (-520, 500):
                    v2 = [math.ldexp(x, k) if x != 0 else 0.0 for x in v]
                    cases.append((tag + f'-shift{k}', v2))
    return cases


def random_cases(n=4000, seed=7):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        xi_band = rng.choice([0.0, 0.3, 0.7, 1.3, 3.0, 10.0, 100.0, 1e4])
        sgnv = rng.choice([1, -1])
        d = rng.choice([2, 3, 5, 9, 17])
        scale = 2.0 ** rng.randint(-40, 40)
        # random tail, then set head to hit xi target
        tail = [rng.gauss(0, 1) for _ in range(d - 1)]
        T = sum(t * t for t in tail)
        if T == 0:
            continue
        # jdet target: xi*U*(head^2+T) with head^2 ~ T + jdet  => head ~ sqrt(T)
        jd = sgnv * xi_band * U * 2 * T
        head_exact = math.sqrt(T + jd) if T + jd > 0 else 0.0
        if not math.isfinite(head_exact) or head_exact == 0:
            continue
        v = [head_exact * scale] + [t * scale for t in tail]
        out.append(('rand', v))
    return out


def scale_sweep_cases():
    out = []
    v0 = [1.0 + 2**-30, 1.0 - 2**-40, 0.5, 0.25]
    for k in range(-537, 497, 37):
        v = [math.ldexp(x, k) for x in v0]
        out.append(('scale', v))
    # subnormal tails
    out.append(('sub', [1.0, 2.0**-536, 2.0**-536, 0.0]))
    out.append(('sub', [2.0**-540, 2.0**-1072, 2.0**-1072, 2.0**-1073]))
    # overflow regime: squares exceed f64
    out.append(('over', [math.ldexp(1.0, 600), math.ldexp(1.0, 599), 0.0]))
    out.append(('over', [1e308, 1e308, 1e308]))
    return out


def main():
    cases = grid_cases() + random_cases() + scale_sweep_cases()
    res = {name: {'stored': {'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0, 'zeroed_pos': 0,
                             'nonfinite': 0},
                 'pre': {'tp': 0, 'tn': 0, 'fp': 0, 'fn': 0},
                 'relerr_pos_stored': [], 'relerr_pos_pre': [],
                 'xi_flip_band_misclass': {}, 'adaptive_fallback_hits': 0}
           for name in SIGN}
    band_tot = {}
    n_cases = 0
    for kind, v in cases:
        jx = exact_jdet(v)                 # stored ground truth (exact)
        ss = sgn(jx)
        n_cases += 1
        # pre-rounding truth: perturb by a fraction of an ulp to recover
        # "the real state before rounding" (upper bound on its info loss).
        # Only for random cases: re-derive from unrounded construction:
        # (skipped here; handled separately by pre_rounding_experiment)
        s0sq = Fr(v[0]) * Fr(v[0])
        T = s0sq - jx                      # exact tail sum
        xi = _safe_xi(jx, s0sq + T)
        for name, fn in SIGN.items():
            if fn is None:
                continue
            got = fn(v)
            if name == 'd_eft_adapt':
                if got != sgn(F.jdet_eft(v)[0]):
                    res[name]['adaptive_fallback_hits'] += 1
            # value-based kernels
            val = KERN[name](v)
            nf = (isinstance(val, float) and not math.isfinite(val))
            if nf:
                res[name]['stored']['nonfinite'] += 1
            key = 'stored'
            if ss == 1:
                if got == 1:
                    res[name][key]['tp'] += 1
                elif got == -1:
                    res[name][key]['fn'] += 1
                else:
                    res[name][key]['zeroed_pos'] += 1
            elif ss == -1:
                if got == -1:
                    res[name][key]['tn'] += 1
                elif got == 1:
                    res[name][key]['fp'] += 1
                else:
                    res[name][key]['fn'] += 1
            else:
                if got != 0:
                    # exact zero: any nonzero sign is a (benign) decision diff
                    res[name][key]['fp'] += 1 if got == 1 else 0
                    res[name][key]['fn'] += 1 if got == -1 else 0
            if jx > 0 and isinstance(val, float) and math.isfinite(val) and val > 0:
                re = rel_err(val, jx)
                if re is not None:
                    res[name]['relerr_pos_stored'].append(re)
            band = None
            a = abs(xi)
            for lo, hi in ((0, 1), (1, 2), (2, 10), (10, 100), (100, float('inf'))):
                if lo <= a < hi:
                    band = f'|xi|[{lo},{hi})'
                    break
            if band:
                d = res[name]['xi_flip_band_misclass'].setdefault(band, [0, 0])
                d[1] += 1
                if got != ss:
                    d[0] += 1
    summary = {}
    for name, r in res.items():
        rel = r['relerr_pos_stored']
        rel_sorted = sorted(rel) if rel else [0.0]
        summary[name] = {
            'stored_sign_confusion': r['stored'],
            'xi_band_misclass': {k: f'{a}/{b}' for k, (a, b) in sorted(r['xi_flip_band_misclass'].items())},
            'relerr_pos_stored_max': rel_sorted[-1],
            'relerr_pos_stored_p99': rel_sorted[int(0.99 * (len(rel_sorted) - 1))],
            'relerr_pos_stored_median': rel_sorted[len(rel_sorted) // 2],
            'adaptive_fallback_hits': r['adaptive_fallback_hits'],
        }
    result = {'n_cases': n_cases, 'kernels': summary}
    print(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def pre_rounding_experiment(n=20000, seed=11):
    """丸め前真状態 vs 格納ビット情報だけの最良判定 (exact-on-stored) の分離。
    真状態 = 格納 f64 の丸め前実数 (丸め逆像から一様)。丸め逆像の大きさが
    ulp で決まるので、jdet の真符号が stored 判定と食い違う率 =
    f64 保存が失う情報の尺度 (どの f64 入力ベース手法にも到達不能)。"""
    rng = random.Random(seed)
    band_tot = {}
    for _ in range(n):
        d = 3
        tail = [rng.gauss(0, 1) for _ in range(d - 1)]
        T = sum(t * t for t in tail)
        xi = rng.choice([0.1, 0.5, 0.9, 2.0, 8.0]) * rng.choice([1, -1])
        head_f = math.sqrt(T + xi * U * 2 * T)
        if head_f == 0:
            continue
        v = [head_f] + tail
        s0sq = Fr(v[0]); Tt = sum(Fr(t) ** 2 for t in tail)
        jx = s0sq * s0sq - Tt
        stored_sign = sgn(jx)
        scale = s0sq + Tt
        xi_st = float(jx / (Fr(U) * scale)) if scale != 0 else float('nan')
        # one preimage point: perturb head by up to 1/2 ulp (rounding is exactly
        # the map true -> head_f; a uniform preimage point is a fair draw)
        ulp = math.ulp(v[0])
        head_t = Fr(v[0]) + Fr(rng.uniform(-0.5, 0.5)) * Fr(ulp)
        true_j = head_t * head_t - Tt
        true_sign = sgn(true_j)
        a = abs(xi_st)
        band = ('0' if a == 0 else
                '[0,1)' if a < 1 else '[1,2)' if a < 2 else '[2,10)' if a < 10 else
                '[10,100)' if a < 100 else '[100,inf)')
        rec = band_tot.setdefault(band, [0, 0])
        rec[1] += 1
        if true_sign != stored_sign:
            rec[0] += 1
    return {'n': n, 'disagree_rate_exact_on_stored_vs_pre_rounding_by_xi':
            {k: f'{a}/{b}={a/b:.3f}' for k, (a, b) in sorted(band_tot.items())}}


if __name__ == '__main__':
    out = main()
    pre = pre_rounding_experiment()
    full = out
    full['pre_rounding_lower_bound'] = pre
    import os
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'cone_classify.json'), 'w') as f:
        json.dump(full, f, indent=1, ensure_ascii=False)
    print('PRE-ROUNDING:', json.dumps(pre))
