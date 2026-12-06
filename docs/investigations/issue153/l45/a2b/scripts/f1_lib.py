#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F1 候補: SOC jdet と NT scaling 構成演算の安定評価バリアント一式 (純 f64 実装).

丸めはすべて IEEE754 binary64 round-to-nearest (Python float と Rust f64 は同一;
math.fma は f64 への正しい丸めを返す)。厳密比較には mpmath / Fraction を使う。

バリアント:
 (a) naive    : 現行 Rust 実装の写像 (逐次加算 s0^2 - sum(t^2))
 (b) fma      : TwoProd(fma)+Kahan 補償ドット積で sum(t^2), s0^2 は TwoProd 残差補正
 (c) neumaier : naive 積 + Neumaier 補償和
 (d) eft      : 全積を TwoProd(fma) で厳密二分、hi を Neumaier、lo も Neumaier で
                合成。誤差境界 ERR を返す (|真値-res|<=ERR の検証可能な上界)。
                境界内のときだけ exact (int 展開) にフォールバック = 適応精度。
 (e) dd       : double-double (fma による TwoProd/Tenex 系 add/sub/mul/sqrt)。
                ffdd 型相当。mpmath prec 2 系 (dps=34) との差も検証。
 (f) factored : jdet = (s0-|t|)(s0+|t|)、|t| は Neumaier で作った T の正丸め sqrt。
                2^e プレスケイル版 (frexp で 2^-512..2^512 に寄せる) を併用可。
 oracle       : Fraction で格納 f64 ビットに対する厳密 jdet (符号の決定論)。

各バリアントは (value, err_bound_or_None) を返す設計。NT チェーンは
compute_chain(variant) で ss,zz,sbar,zbar,dot,gamma,wbar,eta,W2,lambda_min。
"""
import math
from fractions import Fraction
from decimal import Decimal

u2 = 0.5 * 2**-52        # unit round-off 2^-53
u = 2**-52


def fma(a, b, c):
    """IEEE fma with Rust-like silent semantics (Python raises instead)."""
    try:
        return math.fma(a, b, c)
    except OverflowError:
        return math.copysign(math.inf, a * b if a != 0 and b != 0 else c)


# ---------- error-free primitives (fma based) ----------
def two_prod(a, b):
    """Exact split a*b = hi + lo (valid when the product is normal)."""
    hi = a * b
    lo = fma(a, b, -hi) if math.isfinite(hi) and hi != 0.0 else (
        0.0 if math.isinf(hi) else lo_underflow(a, b, hi))
    return hi, lo


def lo_underflow(a, b, hi):
    # product underflows to zero/subnormal: exactness not representable
    try:
        return fma(a, b, -hi)
    except OverflowError:
        return 0.0


def two_sum(a, b):
    s = a + b
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    return s, err


def fma_two_sum(a, b):
    """FMA variant of two_sum, valid for any magnitudes."""
    s = a + b
    ahi = s - b
    err = (a - ahi) + (b - (s - ahi))
    return s, err


# ---------- (a) naive (current Rust cone.rs) ----------
def jdet_naive(v):
    tail = 0.0
    for a in v[1:]:
        tail += a * a
    return v[0] * v[0] - tail


def dot_naive(a, b):
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


# ---------- (c) Neumaier compensated sum over naive products ----------
def jdet_neumaier(v):
    s = 0.0
    c = 0.0
    n = len(v)
    terms = [v[0] * v[0]] + [-(a * a) for a in v[1:]]
    for t in terms:
        t2 = s + t
        if abs(s) >= abs(t):
            c += (s - t2) + t
        else:
            c += (t - t2) + s
        s = t2
    return s + c


# ---------- (b) fma: Kahan with fma for the tail dot + two-prod head ----------
def jdet_fma(v):
    s = 0.0
    c = 0.0
    for a in v[1:]:
        y = fma(a, a, -c)   # exact a*a minus compensation
        t = s + y
        c = (t - s) - y
        s = t
    h = v[0] * v[0]
    r, e = two_sum(h, -s)
    return r + e


# ---------- (d) EFT: every product split exactly, compensated hi+lo ----------
def jdet_eft(v):
    """returns (j, err_bound). Products exact (TwoProd); hi-sums and lo-sums
    compensated (Neumaier). Residual error is the rounding of the final
    3 additions: |true - j| <= ~2*u*|j| + u*|errsum| + 2*eps_of_lo."""
    hi_h, lo_h = two_prod(v[0], v[0])
    hi_s = [hi_h]
    lo_s = [lo_h]
    for a in v[1:]:
        hi, lo = two_prod(a, a)
        hi_s.append(-hi)
        lo_s.append(-lo)
    hi_sum, c1 = _neumaier_list(hi_s)
    lo_sum, c2 = _neumaier_list(lo_s)
    j, e1 = two_sum(hi_sum, lo_sum)
    corr, e2 = two_sum(c1, c2)
    j, e3 = two_sum(j, corr)
    val = j + e3
    scale = math.fsum([hi_h] + [x * x for x in v[1:]])
    err = 2 * u * abs(val) + 2 * u2 * (u * scale) + abs(e1) + abs(e2) + abs(e3) + 4 * u * abs(corr)
    return val, err


def _neumaier_list(xs):
    s = 0.0
    c = 0.0
    for t in xs:
        t2 = s + t
        if abs(s) >= abs(t):
            c += (s - t2) + t
        else:
            c += (t - t2) + s
        s = t2
    return s, c


def dot_neumaier(a, b):
    s = 0.0
    c = 0.0
    for x, y in zip(a, b):
        t = x * y
        t2 = s + t
        if abs(s) >= abs(t):
            c += (s - t2) + t
        else:
            c += (t - t2) + s
        s = t2
    return s + c


def dot_eft(a, b):
    his, los = [], []
    for x, y in zip(a, b):
        hi, lo = two_prod(x, y)
        his.append(hi)
        los.append(lo)
    h, c1 = _neumaier_list(his)
    l, c2 = _neumaier_list(los)
    s, e1 = two_sum(h, l)
    corr, e2 = two_sum(c1, c2)
    s, e3 = two_sum(s, corr)
    return s + e3


# ---------- (e) double-double (ffdd-style, fma based) ----------
# dd = (hi, lo) with hi = fl(value), lo = correction, |lo| <= u2*|hi|
def dd_from_pair(hi, lo):
    # Dekker renorm via TwoSum (correct; NOT (s, lo+err))
    return two_sum(hi, lo)


def dd_add(a, b):
    hi, lo = a
    hi2, lo2 = b
    s = hi + hi2
    if abs(hi) >= abs(hi2):
        err = ((hi - s) + hi2) + lo
    else:
        err = ((hi2 - s) + hi) + lo
    err += lo2
    return dd_from_pair(s, err)


def dd_neg(a):
    return (-a[0], -a[1])


def dd_sub(a, b):
    return dd_add(a, dd_neg(b))


def dd_mul(a, b):
    # 2ProdEx (fma): hi exact, lo collects cross terms
    hi = a[0] * b[0]
    if not math.isfinite(hi) or hi == 0.0:
        return (hi, 0.0)
    lo = fma(a[0], b[0], -hi)
    lo = fma(a[0], b[1], lo)
    lo = fma(a[1], b[0], lo)
    lo = fma(a[1], b[1], lo)
    return dd_from_pair(hi, lo)


def dd_sqrt(a):
    """sqrt of dd a (a >= 0). Newton: x = sqrt(hi); r = (a - x^2)/(2x)."""
    hi, lo = a
    if hi == 0.0:
        return (0.0, 0.0)
    x = math.sqrt(hi)
    p = dd_mul((x, 0.0), (x, 0.0))
    r = dd_sub(a, p)
    corr = (r[0] / (2 * x), r[1] / (2 * x))
    return dd_from_pair(x + corr[0], corr[1])


D1 = (1.0, 0.0)


def dd_to_f64(a):
    return a[0] + a[1]


def jdet_dd(v):
    acc = dd_mul((v[0], 0.0), (v[0], 0.0))
    for a in v[1:]:
        acc = dd_sub(acc, dd_mul((a, 0.0), (a, 0.0)))
    return dd_to_f64(acc)


def norm_dd(v):
    """|v| via dd sum of squares, correctly-rounded-ish sqrt then f64."""
    acc = (0.0, 0.0)
    for a in v:
        acc = dd_add(acc, dd_mul((a, 0.0), (a, 0.0)))
    s = dd_sqrt(acc)
    return dd_to_f64(s)


def dot_dd(a, b):
    acc = (0.0, 0.0)
    for x, y in zip(a, b):
        acc = dd_add(acc, dd_mul((x, 0.0), (y, 0.0)))
    return dd_to_f64(acc)


# ---------- (f) factored: (s0-|t|)(s0+|t|), |t| from compensated T + sqrt ----------
def norm_neum(v):
    T = 0.0
    c = 0.0
    for a in v:
        t = a * a
        t2 = T + t
        if abs(T) >= abs(t):
            c += (T - t2) + t
        else:
            c += (t - t2) + T
        T = t2
    return math.sqrt(T + c)


def norm_naive(v):
    T = 0.0
    for a in v:
        T += a * a
    return math.sqrt(T)


def norm_scaled(v):
    """ldexp prescale then Neumaier; exact exponent bookkeeping."""
    m = 0.0
    for a in v:
        m = max(m, abs(a))
    if m == 0.0:
        return 0.0
    _, e = math.frexp(m)
    # ldexp per element (exact while normal; harmless subnormal flush of
    # terms < 2^-1074 * 2^e, whose squares are below 2^-2148 * 2^{2e})
    return safe_ldexp(norm_neum([safe_ldexp(a, -e) for a in v]), e)


def safe_ldexp(x, k):
    try:
        return math.ldexp(x, k)
    except OverflowError:
        return math.copysign(math.inf, x)


def jdet_factored(v, prescale=True):
    s0 = abs(v[0])  # sign of det invariant under s0 -> -s0
    t = norm_scaled(v[1:]) if prescale else norm_neum(v[1:])
    if prescale:
        # scale everything by same 2^k: choose k so max(|s0|,t) in [0.5,1)
        m = max(s0, t)
        if m == 0.0:
            return 0.0
        if not math.isfinite(t):
            return -math.inf
        _, e = math.frexp(m)
        k = -e
        h = safe_ldexp(s0, k)
        tt = safe_ldexp(t, k)
        return safe_ldexp((h - tt) * (h + tt), -2 * k)
    return (s0 - t) * (s0 + t)


def sqrt_jdet_factored(v, prescale=True):
    """sqrt(max(jdet,0)) as sqrt(s0-t)*sqrt(s0+t) -- NO cancellation.
    Returns (sqrt value, det sign category) -- sign decision via t vs s0."""
    s0 = abs(v[0])
    t = norm_scaled(v[1:])
    if s0 < t:
        return math.nan, -1
    if s0 == t:
        return 0.0, 0
    if prescale:
        m = max(s0, t)
        if m == 0.0:
            return 0.0, 0
        _, e = math.frexp(m)
        k = -e // 2
        h = math.ldexp(s0, k)
        tt = math.ldexp(t, k)
        return math.ldexp(math.sqrt(h - tt) * math.sqrt(h + tt), -k), 1
    return math.sqrt(s0 - t) * math.sqrt(s0 + t), 1


# ---------- exact oracle on stored f64 bits ----------
def jdet_exact(v):
    f = Fraction(v[0])
    acc = f * f
    for a in v[1:]:
        g = Fraction(a)
        acc -= g * g
    return acc


def jdet_exact_int(v):
    """integer-only exact sign (portable to Rust as u128/big-int)."""
    # common exponent: scale each float to integer with e_min
    fr = [Fraction(a) for a in v]
    den_lcm = 1
    for f in fr:
        den_lcm = den_lcm * f.denominator // math.gcd(den_lcm, f.denominator)
    ints = [int(f * den_lcm) for f in fr]
    acc = ints[0] * ints[0] - sum(x * x for x in ints[1:])
    return acc


# ---------- NT chain ----------
def nt_chain(s, z, jdetfn=jdet_naive, dotfn=dot_naive, sqrtj=None):
    """One SOC block NT scaling exactly as cone.rs, pluggable kernels.
    sqrtj(v) -> sqrt(jdet(v)) (default: sqrt(jdetfn(v))).
    Returns dict or {'domain_fail': True}."""
    ss = jdetfn(s)
    zz = jdetfn(z)
    if not (math.isfinite(ss) and math.isfinite(zz)) or ss <= 0.0 or zz <= 0.0:
        return {'domain_fail': True, 'ss': ss, 'zz': zz}
    ssr = sqrtj(s) if sqrtj else math.sqrt(ss)
    zzr = sqrtj(z) if sqrtj else math.sqrt(zz)
    # consistency guard: a sqrt-path may report 0 while the det kernel
    # reports >0 (different rounding paths). Fall back to sqrt(det).
    if not ssr or math.isnan(ssr):
        ssr = math.sqrt(ss)
    if not zzr or math.isnan(zzr):
        zzr = math.sqrt(zz)
    if not ssr or not zzr:
        return {'domain_fail': True, 'ss': ss, 'zz': zz, 'sqrtj_zero': True}
    sbar = [a / ssr for a in s]
    zbar = [b / zzr for b in z]
    dot = dotfn(sbar, zbar)
    gg = (1.0 + dot) / 2.0
    if gg <= 0.0:
        return {'domain_fail': True, 'ss': ss, 'zz': zz, 'gamma_arg': gg}
    gamma = math.sqrt(gg)
    d = len(s)
    wbar = [0.0] * d
    wbar[0] = (sbar[0] + zbar[0]) / (2.0 * gamma)
    for k in range(1, d):
        wbar[k] = (sbar[k] - zbar[k]) / (2.0 * gamma)
    eta = (ss / zz) ** 0.25
    w = [x * eta for x in wbar]
    det_w = w[0] * w[0] - sum(x * x for x in w[1:])
    t = math.sqrt(sum(x * x for x in w[1:]))
    return {'domain_fail': False, 'ss': ss, 'zz': zz, 'ssr': ssr, 'zzr': zzr,
            'dot': dot, 'gamma': gamma, 'wbar': wbar, 'eta': eta, 'w': w,
            'det_w': det_w, 'w0': w[0], 't': t}


# ---------- mpmath reference chain (60+ digit, exact on stored f64 bits) ----------
def mp_chain(s, z, dps=60):
    import mpmath
    mpmath.mp.dps = dps
    def M(x):
        return mpmath.mpf(x)  # exact from f64
    def jdv(v):
        r = M(v[0]) ** 2
        for a in v[1:]:
            r -= M(a) ** 2
        return r
    ss = jdv(s)
    zz = jdv(z)
    if ss <= 0 or zz <= 0:
        return {'domain_fail': True, 'ss': ss, 'zz': zz}
    ssr = mpmath.sqrt(ss)
    zzr = mpmath.sqrt(zz)
    sbar = [M(a) / ssr for a in s]
    zbar = [M(b) / zzr for b in z]
    dot = sum(a * b for a, b in zip(sbar, zbar))
    gamma = mpmath.sqrt((1 + dot) / 2)
    wbar = [sbar[0] + zbar[0]] + [sbar[k] - zbar[k] for k in range(1, len(s))]
    wbar = [x / (2 * gamma) for x in wbar]
    eta = mpmath.power(ss / zz, 0.25)
    w = [x * eta for x in wbar]
    jd = w[0] ** 2 - sum(x * x for x in w[1:])
    t = mpmath.sqrt(sum(x * x for x in w[1:]))
    return {'domain_fail': False, 'ss': ss, 'zz': zz, 'dot': dot,
            'gamma': gamma, 'wbar': wbar, 'eta': eta, 'w': w, 'det_w': jd,
            'w0': w[0], 't': t}


if __name__ == '__main__':
    # smoke test on a pathological near-boundary block
    v = [1.0, 1.0 - 2**-52, 2**-26, 0.0]
    ex = jdet_exact(v)
    print('exact  ', float(ex), ex > 0)
    print('naive  ', jdet_naive(v))
    print('neum   ', jdet_neumaier(v))
    print('fma    ', jdet_fma(v))
    print('eft    ', jdet_eft(v))
    print('dd     ', jdet_dd(v))
    print('fact   ', jdet_factored(v))
    print('sqrt_f ', sqrt_jdet_factored(v))
