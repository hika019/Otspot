#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A-2(4)(5): jdet 符号反転の閾値法則と反転確率の規模則 (Monte Carlo) +
README/small-checkpoints 実数値との突合.

記号: j = s0^2 - T (T = |t|^2, 真値), A = fl(s0^2), B = fl-sum(t^2)。
 naive 評価 = fl(A - B)。打ち消し誤差 |E| = |naive - j| は
   |E| <= u*s0^2 + gamma_{d-1}*T + u*|A-B|,  gamma_k = k*u/(1-k*u)
 → 符号保存の十分条件: |j| > u*s0^2 + gamma_{d-1}*T (→ xi := j/(u(s0^2+T)) > ~1)。
 反転は |j| <= u(s0^2+T) のときだけ起こり得る (規模則)。
実測: xi を対数グリッドで振った random 状態で P(naive 符号 != 真符号)。
一様丸めモデルの予測 P = (1-|xi|)/2 (0<=xi<=1) と比較。
README 数値突合: checkpoint の (naive, exact) ペアから implied xi 上限を計算。
"""
import math
import random
import json
import sys
import os
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f1_lib as F

U = 2**-52
GAM = lambda k: k * U / (1 - k * U)


def sgn(x):
    if isinstance(x, float) and math.isnan(x):
        return 0
    return 0 if x == 0 else (1 if x > 0 else -1)


def bound_check(n=20000, seed=31):
    """|E| <= u s0^2 + gamma_{d-1} T + u |A-B| の成立検証."""
    rng = random.Random(seed)
    viol = 0
    worst = 0.0
    for _ in range(n):
        d = rng.choice([2, 3, 5, 9, 17])
        t = [rng.gauss(0, 1) for _ in range(d - 1)]
        T = sum(x * x for x in t)
        xi = 10.0 ** rng.uniform(-3, 2) * rng.choice([1, -1])
        s0 = math.sqrt(T * (1 + 2 * xi * U) / max(1 - 2 * abs(xi) * U, 1e-9))
        v = [s0] + t
        jx = F.jdet_exact(v)
        naive = F.jdet_naive(v)
        A = v[0] * v[0]
        B = sum(x * x for x in t)  # same naive order as cone.rs loop
        E = abs(float(jx) - naive) if math.isfinite(naive) else 0.0
        rhs = U * A + GAM(d - 1) * B + U * abs(naive)
        ratio = E / rhs if rhs > 0 else 0.0
        worst = max(worst, ratio)
        if E > rhs:
            viol += 1
    return {'n': n, 'violations': viol, 'worst_E_over_rhs': worst}


def flip_probability(xi_grid=None, reps=4000, seed=41):
    """P(naive sign != stored-exact sign | xi) by construction."""
    rng = random.Random(seed)
    xi_grid = xi_grid or [-2.0, -1.2, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5,
                          0.75, 0.9, 1.0, 1.1, 1.5, 2.0, 4.0, 16.0]
    out = {}
    for xi in xi_grid:
        flips = 0
        n = 0
        for _ in range(reps):
            d = 3
            t = [rng.gauss(0, 1), rng.gauss(0, 1)]
            T = t[0] * t[0] + t[1] * t[1]
            # exact-real s0 with jdet_stored ~ xi*u*(s0^2+T):
            s0 = math.sqrt(T * (1 + xi * U) / max(1 - xi * U, 1e-12))
            v = [s0] + t
            jx = F.jdet_exact(v)          # stored truth (f64 bits)
            if jx == 0:
                continue
            n += 1
            if sgn(F.jdet_naive(v)) != sgn(jx):
                flips += 1
        model = max(0.0, (1 - abs(xi)) / 2.0)
        out[str(xi)] = {'n': n, 'flips': flips, 'p_emp': flips / n if n else 0,
                        'p_uniform_model': model}
    return out


def readme_crosscheck():
    """README の checkpoint 数値からの implied xi 上限.
    naive = exact + E, |E| <= ~u(s0^2+T) => s0^2+T >= |E|/u * (1/(1+eps))
    => xi = exact/(u(s0^2+T)) <= exact/|E| (符号保存則との整合のみ検証)."""
    cases = [
        ('s2_b100000 SOC#550', 0.0, 1.4134957176669318e-15),
        ('s3_b100000 SOC#656', -7.105427357601002e-15, 1.0178662741928515e-15),
        ('s2_b1000 SOC#7', -1.7763568394002505e-15, 6.462098948779684e-17),
    ]
    out = {}
    for name, naive, exact in cases:
        E = abs(naive - exact)
        # from |E| <= u*(s0^2+T)*(1+u): scale >= |E|/u
        scale_min = E / U if E > 0 else float('nan')
        xi_upper = exact / (U * scale_min) if scale_min > 0 else float('nan')
        flip_consistent = (sgn(naive) != 1 or exact <= 0) and xi_upper <= 1.0 + 1e-9
        out[name] = {
            'naive': naive, 'exact': exact, 'E': E,
            'implied_s0sq_plus_T_min': scale_min,
            'implied_xi_upper': xi_upper,
            'flip_possible_under_threshold_law': bool(xi_upper <= 1.0),
        }
    # small-checkpoints z-side near-boundary block
    zdet = 1.398580212362927e-24
    for head in (0.5, 1.0):
        xi_z = zdet / (U * 2 * head * head)
        out[f'z_qr_min_det(head={head})'] = {
            'exact_zdet': zdet, 'xi': xi_z,
            'naive_sign_is_coinflip': xi_z < 1.0}
    return out


if __name__ == '__main__':
    res = {
        'error_bound_check': bound_check(),
        'flip_probability_vs_xi': flip_probability(),
        'readme_crosscheck': readme_crosscheck(),
    }
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'cancellation.json'), 'w') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))
