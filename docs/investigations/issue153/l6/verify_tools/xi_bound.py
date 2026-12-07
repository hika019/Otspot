#!/usr/bin/env python3
"""Item 1: rigorous backward error for production jdet order
    tail_0=0; tail_k = fl(tail_{k-1} + fl(v_k*v_k));  j = fl(fl(v0*v0) - tail)
and the sign-flip threshold law as a function of cone dimension d.

(1) closed-form bound   |E| <= (u*s0^2 + gamma_{d-1} T)/(1-u),  gamma_k=ku/(1-ku)
(2) model-free interval check: for each f64 result y, the exact rounded value
    lies in pre(y) = [y - h-(y), y + h+(y)], h- = 1/2 ulp(y - side),
    h+ = 1/2 ulp(nextafter side); propagate with exact Fractions.
(3) checkpoint recheck (b100000 blk550 it22, s3 blk656 it18, b1000 blk7 it22):
    exact jdet from stored bits, xi_true = j_exact / (u*(s0^2+T)).
(4) constructive counterexamples: sign flip with 1 < xi <= xi_max(d,rho),
    which the old "|xi| <= 1" claim forbids.
"""
import sys, json, struct, math, random
import numpy as np
from fractions import Fraction as F

U = 2.0 ** -52


def jdet_ref(v):
    tail = 0.0
    for a in v[1:]:
        tail = tail + a * a
    return v[0] * v[0] - tail


def jdet_ops(v):
    """return list of f64 intermediate results of production order"""
    q = [x * x for x in v]
    ts = []
    t = 0.0
    for k in range(1, len(v)):
        t = t + q[k]
        ts.append(t)
    j = q[0] - t
    return q, ts, j


def half_ulps(y):
    """exact dyadic half-ulp bounds (below, above) for the preimage of y:
    any exact x with fl(x)==y satisfies y - h_minus <= x <= y + h_plus."""
    if y == 0.0 or not math.isfinite(y):
        h = F(2) ** -1074 if y == 0.0 else F(0)
        return h, h
    yl = math.nextafter(y, -math.inf)
    yu = math.nextafter(y, math.inf)
    return (F(y) - F(yl)) / 2, (F(yu) - F(y)) / 2


def interval_bound(v):
    """Model-free per-op enclosure of j_exact for stored bits v.
    Soundness: exact products/sums satisfy the same op chain; each rounding
    of a value x to f64 y forces x in [y-h-, y+h+]. Dependencies are
    over-approximated by interval arithmetic (sound, may overestimate)."""
    q, ts, j = jdet_ops(v)
    # exact v_k^2 in pre(q_k)
    boxes = []
    for x in q:
        hm, hp = half_ulps(x)
        boxes.append((F(x) - hm, F(x) + hp))
    # sequential sums: t_k = fl(t_{k-1} + q_k) -> exact in pre(ts[k-1])
    lo = F(0.0)
    hi = F(0.0)
    tboxes = []
    for k in range(1, len(v)):
        lo = max(lo + boxes[k][0], F(ts[k - 1]) - half_ulps(ts[k - 1])[0])
        hi = min(hi + boxes[k][1], F(ts[k - 1]) + half_ulps(ts[k - 1])[1])
        # NOTE: take the INTERSECTION for soundness of both constraints
        if lo > hi:   # numerical guard: should not happen
            lo, hi = F(ts[k - 1]) - half_ulps(ts[k - 1])[0], \
                     F(ts[k - 1]) + half_ulps(ts[k - 1])[1]
        tboxes.append((lo, hi))
    if not tboxes:
        tlo = thi = F(0.0)
    else:
        tlo, thi = tboxes[-1]
    q0lo, q0hi = boxes[0]
    jlo = q0lo - thi
    jhi = q0hi - tlo
    # final rounding also constrains j_exact in pre(j):
    hm, hp = half_ulps(j)
    jlo = max(jlo, F(j) - hm)
    jhi = min(jhi, F(j) + hp)
    jx = j_exact(v)
    B = max(abs(jlo - j), abs(jhi - j))
    return B, (jlo, jhi), jx


def j_exact(v):
    s = F(v[0]) * F(v[0])
    for x in v[1:]:
        s -= F(x) * F(x)
    return s


def closed_bound(v):
    q = [x * x for x in v]  # not needed exact
    s0 = abs(v[0])
    T = sum(x * x for x in v[1:])  # real-valued; conservative upper ok
    d = len(v)
    k = d - 1
    gam = k * U / (1 - k * U) if k * U < 1 else 1.0
    return (U * s0 * s0 + gam * T) / (1 - U)


def xi_max(d, s0, T):
    k = d - 1
    gam = k * U / (1 - k * U)
    return (U * s0 * s0 + gam * T) / (1 - U) / (U * (s0 * s0 + T))


def main():
    rng = random.Random(153)
    # (A) bound verification over random vectors, d=2..27
    print('== closed-form bound & interval bound verification ==')
    for d in (2, 3, 4, 8, 27):
        worst = 0.0
        worst_i = 0.0
        flips_xi_gt1 = []
        for trial in range(4000):
            # near-wall vectors: s0 = tau*(1+eps)
            t1 = [rng.uniform(-1, 1) for _ in range(d - 1)]
            tau = math.sqrt(sum(x * x for x in t1))
            if tau == 0:
                continue
            s0 = tau * (1 + 10 ** rng.uniform(-17, -1))
            if rng.random() < 0.5:
                s0 = -s0
            v = [s0] + t1
            j = jdet_ref(v)
            je = j_exact(v)
            if je > 0 and j <= 0 or je < 0 and j >= 0:
                s0s = v[0] ** 2
                T = sum(x * x for x in v[1:])
                xi = float(je) / (U * (s0s + T))
                flips_xi_gt1.append((xi, d))
            Bc = closed_bound(v)
            E = abs(F(j) - je)
            r = float(E) / Bc
            if r > worst:
                worst = r
            B, box, _ = interval_bound(v)
            ri = float(E) / float(B) if B > 0 else 0.0
            if ri > worst_i:
                worst_i = ri
        gx = [f for f in flips_xi_gt1 if abs(f[0]) > 1.0]
        print(f'  d={d:2d}: worst |E|/closed-form = {worst:.3f}, '
              f'worst |E|/interval = {worst_i:.3f}, '
              f'flips total={len(flips_xi_gt1)}, flips |xi|>1: '
              f'{[(round(x,3)) for x,_ in gx][:8]}')
    # (B) checkpoints from a1 dumps
    print('== checkpoint xi recompute (stored bits) ==')
    ck = [('qcqp_ball_s2_b100000', 22, 550), ('qcqp_ball_s3_b100000', 18, 656),
          ('qcqp_ball_s2_b1000', 22, 7)]
    for prob, it, bi in ck:
        found = None
        for line in open(f'data/{prob}/r1/blocks.jsonl'):
            q = json.loads(line)
            if q['it'] == it and q['bi'] == bi and 's_bits' in q:
                found = q
                break
        if found is None:
            print(f'  {prob} it{it} blk{bi}: NO BIT RECORD')
            continue
        sv = [struct.unpack('>d', bytes.fromhex(t))[0]
              for t in found['s_bits'].split()]
        je = j_exact(sv)
        s0 = sv[0]
        T = sum(x * x for x in sv[1:])
        d = len(sv)
        Tfrac = sum(F(x) * F(x) for x in sv[1:])
        T2 = float(F(s0) * F(s0) + Tfrac)
        xi = float(je) / (U * T2)
        xmax = xi_max(d, abs(s0), T)
        print(f'  {prob} it{it} blk{bi} d={d}: j_exact={float(je):+.6e} '
              f'j_f64={found["js"]:+.6e} xi_true={xi:.4f} '
              f'xi_max(d,rho)={xmax:.3f} rho={float(Tfrac)/(float(F(s0)*F(s0))+float(Tfrac)):.4f}')
        flipped = ((je > 0) != (found['js'] > 0))
        print(f'     flip(naive vs exact sign incl zero): {flipped} '
              f'(naive {found["js"]:+.4e} vs exact {float(je):+.4e}); '
              f'inside corrected band |xi|<=xi_max: {abs(xi) <= xmax}')


if __name__ == '__main__':
    main()
