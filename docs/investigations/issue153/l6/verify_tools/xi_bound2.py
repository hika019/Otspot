#!/usr/bin/env python3
"""Item-1: rigorous backward-error correction of the xi threshold law.

Production order (cone.rs jdet + instrumented scan_block):
    q_k = fl(a_k*a_k);  t = fold(+, 0.0, [q_1..q_{d-1}]);  j = fl(q0 - t)
Derivation (u = 2^-52, gamma_m = m*u/(1-m*u), rho = T/(s0^2+T)):
  |q0 - s0^2|      <= u/(1-u) * s0^2
  |t - sum q_k|    <= gamma_{d-2} * sum q_k      (0+q_1 is exact)
  |sum q_k - T|    <= u/(1-u) * T
  |j - (q0 - t)|   <= u/(1-u) * |j|
  => |E| <= [u s0^2 + (gamma_{d-2}+u) T]/(1-u)/(1-2u)  +  u J/((1-u)(1-2u))
  flip (|j| <= ... opposite sign / zero) => J <= |E| =>
    J <= [u s0^2 + (gamma_{d-2}+u) T] / ((1-u)(1-3u))     (guaranteed zone)
  xi_g(d, rho) = [(1-rho) + rho*(gamma_{d-2}/u + 1)] / (1-3u)
  d=2: gamma_0 = 0  => xi_g = 1/(1-3u): the old "|xi|<=1" law is exact
  d=3: gamma_1/u = 1 => xi_g <= (1 + 2 rho... ) <= ~2 + O(u)
  d=27, rho=1/2: xi_g ~ 13.5  (NOT 1+O(gamma))

Checks performed (all with exact Fractions against stored-bit inputs):
 (A) guaranteed-zone theorem: every observed flip has J <= xi_g*u*(s0^2+T)
 (B) sound model-free preimage bound B_mf (sum of half-ulps + exact op
     residuals) with |E| <= B_mf, worst ratio over MC
 (C) flip statistics oversampling xi in [0.3, 30] (previous MC's xi density
     was log-uniform over 16 decades -> almost no mass in (1, xi_g])
 (D) constructive adversarial search for a flip with 1 < xi <= xi_g:
     the direct counterexample to "|xi|<=1 only"
 (E) d=2 structured adversarial mantissa/exponent grid: flips only with
     xi <= 1/(1-3u)
 (F) the three production checkpoints (b100000 blk550 it22, s3 blk656
     it18, b1000 blk7 it22): xi recomputed from stored bits
"""
import math
import random
import json
import struct
from fractions import Fraction as F

U = F(2) ** -52
UF = 2.0 ** -52


def jf(v):
    """production f64 jdet order."""
    q = [x * x for x in v]
    t = 0.0
    for k in range(1, len(v)):
        t = t + q[k]
    return q, t, q[0] - t


def J_exact(v):
    s = F(v[0]) * F(v[0])
    for x in v[1:]:
        s -= F(x) * F(x)
    return s


def half_ulp(y):
    if y == 0.0:
        return F(2) ** -1074
    return (F(math.nextafter(y, math.inf)) - F(y)) / 2


def model_free_bound(v):
    """sound: |E| <= B_mf for every exact input with these f64 bits."""
    q, t, j = jf(v)
    B = half_ulp(q[0]) + half_ulp(t) if t != 0 or True else 0
    # |q0 - s0^2| <= half_ulp(q0); |q_k - a_k^2| <= half_ulp(q_k)
    B = half_ulp(q[0])
    for k in range(1, len(v)):
        B += half_ulp(q[k])
    # addition residuals e_k = fl(t_prev + q_k) - (t_prev + q_k), exact:
    tp = 0.0
    for k in range(1, len(v)):
        tn = tp + q[k]
        e = F(tn) - (F(tp) + F(q[k]))
        B += abs(e)
        tp = tn
    # final subtraction rounding: |j - fl... | j - (q0 - t) <= half_ulp(c)
    c = q[0] - t
    B += abs(F(j) - (F(q[0]) - F(t)))
    return B


def gamma(m):
    if m <= 0:
        return 0.0
    return m * UF / (1 - m * UF)


def xi_g(d, rho):
    g = gamma(d - 2)
    return ((1 - rho) + rho * (g / UF + 1)) / (1 - 3 * UF)


def stats(v):
    q, t, j = jf(v)
    Jx = J_exact(v)
    s0sq = F(v[0]) * F(v[0])
    T = s0sq * 0 + sum(F(x) * F(x) for x in v[1:])
    scale = s0sq + T
    rho = float(T / scale)
    xi = float(Jx) / (UF * float(scale))
    E = abs(F(j) - Jx)
    flip = (Jx > 0 and j <= 0) or (Jx < 0 and j >= 0)
    return dict(j=j, Jx=Jx, xi=xi, rho=rho, E=E, flip=flip,
                scale=float(scale), sg=xi_g(len(v), rho))


def sample_near_wall(d, rng, target_xi=None, rho_target=None):
    t1 = [rng.uniform(-1, 1) for _ in range(d - 1)]
    tau = math.sqrt(sum(x * x for x in t1))
    if tau == 0:
        return None
    if rho_target is not None:
        # keep rho ~ rho_target by scaling: rho depends on s0 vs tau only
        pass
    if target_xi is None:
        s0 = tau * (1 + 10 ** rng.uniform(-17, -1))
    else:
        # J ~ s0^2 - tau^2 = 2 tau^2 eps for s0 = tau(1+eps):
        # xi = J/(u(s0^2+T)) ~ 2 tau^2 eps/(u*2 tau^2) = eps/u
        eps = target_xi * UF
        s0 = tau * (1 + eps)
    return [s0] + t1


def main():
    rng = random.Random(153)
    print('== (A)+(B) bound verification & oversampled xi MC ==')
    for d in (2, 3, 4, 8, 27):
        worst_mf = 0.0
        viol_zone = 0
        nflip = 0
        flips_gt1 = []
        for trial in range(3000):
            tgt = 10 ** rng.uniform(math.log10(0.3), math.log10(30))
            v = sample_near_wall(d, rng, target_xi=tgt)
            if v is None:
                continue
            st = stats(v)
            Bmf = model_free_bound(v)
            if Bmf > 0:
                worst_mf = max(worst_mf, float(st['E']) / float(Bmf))
            if st['flip']:
                nflip += 1
                if st['xi'] > 1.0 + 10 * UF:
                    flips_gt1.append((st['xi'], st['sg']))
                if st['Jx'] > 0 and st['Jx'] > st['sg'] * UF * st['scale']:
                    viol_zone += 1
                if st['Jx'] < 0 and -st['Jx'] > st['sg'] * UF * st['scale']:
                    viol_zone += 1
        print(f'  d={d:2d}: nflip={nflip} worst|E|/B_mf={worst_mf:.3f} '
              f'guaranteed-zone violations={viol_zone} '
              f'flips xi>1: {sorted(set((round(x,2),round(s,1)) for x,s in flips_gt1))[:6]}')

    print('== (D) constructive adversarial flip with 1 < xi <= xi_g ==')
    for d in (3, 4, 27):
        best = None
        for trial in range(60):
            v = sample_near_wall(d, rng,
                                 target_xi=rng.uniform(1.05, 0.95 * xi_g(d, 0.5)))
            if v is None:
                continue
            v = [x if i == 0 else x for i, x in enumerate(v)]
            st = stats(v)
            for it in range(2000):
                i = rng.randrange(d)
                if st['flip'] and st['xi'] > 1.0:
                    if best is None or st['xi'] > best[1]:
                        best = (list(v), st['xi'], st['j'], float(st['Jx']),
                                st['sg'])
                # hill-climb: nudge coordinate i by +-1 ulp, prefer making
                # f64 jdet smaller while exact jdet stays positive
                x = v[i]
                xp = math.nextafter(x, math.inf)
                xm = math.nextafter(x, -math.inf)
                cand = [x if c is x else xp for c in v]
                cand2 = [x if c is x else xm for c in v]
                s1, s2 = stats(cand), stats(cand2)
                cur = st['j']
                for snew, vc in ((s1, cand), (s2, cand2)):
                    if snew['Jx'] > 0 and (snew['j'] < cur
                                           or (snew['j'] <= 0
                                               and 1.0 < snew['xi']
                                               and snew['xi'] > st['xi'])):
                        v, st = vc, snew
                if rng.random() < 0.05:
                    v = sample_near_wall(d, rng,
                                         target_xi=rng.uniform(1.0, 1.3))
                    st = stats(v)
        if best:
            v, xi, j, Jx, sg = best
            st = stats(v)
            print(f'  d={d}: {"FLIP" if st["flip"] else "no-flip"} '
                  f'xi={xi:.4f} xi_g={sg:.2f} rho={st["rho"]:.3f} '
                  f'j_f64={st["j"]:.6e} J_exact={float(st["Jx"]):.6e}')
            print(f'    bits: ' + ' '.join(f'{x!r}' for x in v[:4]) +
                  (' ...' if d > 4 else ''))
        else:
            print(f'  d={d}: no constructive flip found')

    print('== (E) d=2 structured adversarial grid ==')
    max_xi_flip = 0.0
    nflip = 0
    mants = [0, 1, 2, -(2 ** 52), -(2 ** 52) + 1, -(2 ** 52) - 1,
             2 ** 52, 2 ** 52 - 1, 2 ** 52 + 1, 2 ** 53 - 1]
    for es in range(-3, 4):
        for ea in range(-3, 4):
            for ms in mants:
                for ma in mants:
                    s0 = math.ldexp(1.0 + ms / 2.0 ** 53, es)
                    a1 = math.ldexp(1.0 + ma / 2.0 ** 53, ea)
                    if s0 <= 0:
                        continue
                    st = stats([s0, a1])
                    if st['flip']:
                        nflip += 1
                        max_xi_flip = max(max_xi_flip, st['xi'])
    print(f'  grid n_flip={nflip}, max xi among flips = {max_xi_flip:.17g} '
          f'(bound 1/(1-3u) = {1 / (1 - 3 * UF):.17g})')

    print('== (F) production checkpoints (stored bits) ==')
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
        st = stats(sv)
        print(f'  {prob} it{it} blk{bi} d={len(sv)}: J_exact='
              f'{float(st["Jx"]):+.6e} j_f64(stored)={found["js"]:+.6e} '
              f'xi_true={st["xi"]:.4f} xi_g={st["sg"]:.2f} '
              f'flip={st["flip"]} inside_band={abs(st["xi"]) <= st["sg"]}')


if __name__ == '__main__':
    main()
