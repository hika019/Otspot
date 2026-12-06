#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A-2(3)(7)(8): W^2 摂動 → KKT 条件数 → 方向 forward error の増幅と、
正則化・平衡化の効力境界、負 Rayleigh 商の予測能限界の数理的位置づけ.

モデル: K = [[δp I_n, 0, G1^T], [0, -δd I_p, G2^T], [G1, G2, -W2]]
 (kkt.rs の (1,1)=+δp, (2,2)=-δd, (3,3)=-W^2 と同じ符号構造)。
実験:
 E1  厳密 W2 → f64 解 vs 60桁解: 増幅度 ‖δd‖/‖d‖ vs κ(K)·η_in
    (η_in = f64 格納 W2 の相対誤差, 入力側)。
 E2  摂動 W2 (相対 η = u·κ_s 相当, jdet 評価誤差の実スケール) → 同測定量。
 E3  平衡化 D K D (Jacobi): 解 d は合同変形で不変 (入力誤差を修復しない) ことを数値で。
 E4  W2 正則化 +ρI: 数値的正則性は回復するが方向の bias は Ω(‖E‖/σ) の床。
 E5  負 Rayleigh 商判定の予測能: 同一 λ_min 規模で「成功」「失敗」を作る
    (RHS/方向の v_min への角度で決まる)。指標 margin と harm H を定義・計算。
"""
import math
import os
import sys
import json

import numpy as np
import mpmath

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f1_lib as F

rng = np.random.default_rng(7)


def build_K(n, p, W2, G1, G2, dp=1e-10, dd=1e-10):
    N = n + p + W2.shape[0]
    K = np.zeros((N, N))
    K[:n, :n] = dp * np.eye(n)
    K[n:n + p, n:n + p] = -dd * np.eye(p)
    K[:n, n + p:] = G1.T
    K[n:n + p, n + p:] = G2.T
    K[n + p:, :n] = G1
    K[n + p:, n:n + p] = G2
    K[n + p:, n + p:] = -W2
    return K


def mp_solve(K, r, dps=80):
    mpmath.mp.dps = dps
    A = mpmath.matrix([[mpmath.mpf(v) for v in row] for row in K])
    b = [mpmath.mpf(v) for v in r]
    sol = mpmath.lu_solve(A, b)
    return np.array([float(x) for x in sol], dtype=object), A, b


def mp_solve_f64ref(K, r, dps=80):
    x, A, b = mp_solve(K, r, dps)
    return np.array([mpmath.fabs(x[i]) for i in range(len(x))])


def mp_normdiff(K1, K2, r, dps=80):
    """||d1 - d2|| / ||d1|| with mp arithmetic; K1,K2 are f64 arrays."""
    mpmath.mp.dps = dps
    x1, _, _ = mp_solve(K1, r, dps)
    x2, _, _ = mp_solve(K2, r, dps)
    num = mpmath.sqrt(sum((x1[i] - x2[i]) ** 2 for i in range(len(x1))))
    den = mpmath.sqrt(sum(x1[i] ** 2 for i in range(len(x1))))
    return float(num / den)


def w2_from_nt(s, z, noise=0.0, seed=0):
    """dense stored W^2 from nt_chain (f64), entries as the KKT sees them.
    Optional extra relative perturbation (simulates larger jdet eval error)."""
    ch = F.nt_chain(s, z)
    assert not ch.get('domain_fail')
    w = np.array(ch['w'])
    d = len(w)
    J = np.diag([1.0] + [-1.0] * (d - 1))
    det = ch['det_w']
    M = 2 * np.outer(w, w) - det * J
    if noise > 0:
        rs = np.random.default_rng(seed)
        E = np.zeros_like(M)
        idx = np.triu_indices(d)
        E[idx] = noise * np.abs(M[idx]) * (1 - 2 * rs.random(len(idx[0])))
        M = M + E + E.T - np.diag(np.diag(E))
    return M, w, det


def soc_state(kappa_target=1e8, seed=0):
    """SOC block state with kappa(W^2) ~ kappa_target ((w0+t)/(w0-t))^4."""
    rs = np.random.default_rng(seed)
    d = 5
    rho = kappa_target ** 0.25
    a = math.log(rho) / 2  # wbar0+|wbar1| = e^a? (w0+t)=rho, (w0-t)=1/rho
    wbar0 = math.cosh(a)
    w1 = np.zeros(4)
    w1[0] = math.sinh(a)
    wbar = np.concatenate(([wbar0], w1))
    # pick s from wbar and mu; z = W^{-2} s scaled
    eta = 1.0
    w = wbar  # eta=1
    J = np.diag([1.0] + [-1.0] * (d - 1))
    W2 = 2 * np.outer(w, w) - (w[0] ** 2 - w[1:] @ w[1:]) * J
    # sample z in int(Q); s = W2 z keeps NT point = wbar by construction
    b = rs.uniform(0.3, 2.0)
    dirv = rs.normal(size=4)
    dirv /= np.linalg.norm(dirv)
    z = np.concatenate(([math.cosh(b)], math.sinh(b) * dirv))
    s = W2 @ z
    return s.tolist(), z.tolist(), W2


def main():
    res = {}
    # --- E1/E2/E3/E4 ---
    for kap in (1e6, 1e10, 1e14):
        s, z, W2_exact = soc_state(kappa_target=kap, seed=11)
        # recomputed pipeline W2 (as stored): rebuild via f64 chain of s,z
        W2_stored, w, det = w2_from_nt(s, z)
        n, p = 3, 2
        G1 = rng.normal(size=(W2_stored.shape[0], n))
        G2 = rng.normal(size=(W2_stored.shape[0], p))
        K_stored = build_K(n, p, W2_stored, G1, G2)
        K_exact = build_K(n, p, W2_exact, G1, G2)
        m = W2_stored.shape[0]
        r = np.concatenate([rng.normal(size=n), rng.normal(size=p),
                            rng.normal(size=m)])
        kappa_K = np.linalg.cond(K_stored)
        # input relative error of stored W2 vs exact:
        eta_in = np.max(np.abs(W2_stored - W2_exact)) / np.max(np.abs(W2_exact))
        dE1 = mp_normdiff(K_stored, K_exact, r)
        # noise injection at the jdet-eval-error scale: u*kappa_cone
        s0sq = s[0] ** 2
        Tt = sum(x * x for x in s[1:])
        jdet_s = s0sq - Tt
        kcone = (s0sq + Tt) / jdet_s if jdet_s > 0 else float('inf')
        noise = min(1e-2, 2.0 ** -52 * kcone * 4)   # u*kappa_cone (x4 slack)
        W2_noisy, _, _ = w2_from_nt(s, z, noise=noise, seed=5)
        K_noisy = build_K(n, p, W2_noisy, G1, G2)
        dE2 = mp_normdiff(K_stored, K_noisy, r)
        # E3 equilibration: D K D congruence -> same solution recovered
        Ddiag = 1.0 / np.sqrt(np.abs(np.diag(K_stored)) + 1e-300)
        KD = K_stored * Ddiag[:, None] * Ddiag[None, :]
        rD = Ddiag * r

        # solve both exactly; recover x = D y
        mpmath.mp.dps = 60

        def solve(M, b):
            A = mpmath.matrix([[mpmath.mpf(v) for v in row] for row in M])
            return np.array([float(v) for v in mpmath.lu_solve(A, [mpmath.mpf(v) for v in b])])
        y1 = solve(K_stored, r)
        y2 = solve(KD, rD)
        congruence_err = float(np.max(np.abs(y1 - y2 * Ddiag)) / np.max(np.abs(y1)))
        # E4 regularization on (3,3): K + diag(0,0,rho I on W2 block)
        rho = noise * np.max(np.abs(W2_stored))
        K_reg = K_stored.copy()
        idx = slice(n + p, n + p + m)
        # adding -rho I to -W2 == +rho to SPD W2 -> numerically psd block
        K_reg[idx, idx] -= rho * np.eye(m)
        dE4 = mp_normdiff(K_stored, K_reg, r)
        res[f'kappa_target_{kap:g}'] = {
            'kappa_W2_stored': float(np.linalg.cond(W2_stored)),
            'kappa_K': float(kappa_K),
            'eta_input_stored_vs_exact': float(eta_in),
            'kappa_cone_s': float(kcone),
            'noise_level_used': float(noise),
            'fwd_err_exact_vs_stored': float(dE1),
            'fwd_err_noisy_vs_stored': float(dE2),
            'pred_kcond_times_noise': float(min(kappa_K * noise, 9e9)),
            'fwd_err_rho_reg_vs_stored': float(dE4),
            'congruence_recovery_relerr': congruence_err,
        }
    # --- E5: negative Rayleigh quotient predictive power ---
    # construct blocks with equal |lambda_min| ~ noise scale; vary the angle
    # between direction rhs and v_min.
    rows = []
    for seed in range(8):
        rs = np.random.default_rng(seed + 100)
        d = 5
        a = rs.uniform(12, 16)  # cosh/sinh -> kappa = e^{4a}
        wbar = np.concatenate(([math.cosh(a)], [math.sinh(a)] + [0.0] * 3))
        w = wbar  # eta=1
        J = np.diag([1.0] + [-1.0] * (d - 1))
        W2 = 2 * np.outer(w, w) - (w[0] ** 2 - w[1:] @ w[1:]) * J
        # stored noise: componentwise u*|M|
        E = np.zeros_like(W2)
        idx = np.triu_indices(d)
        E[idx] = 2**-52 * np.abs(W2[idx]) * rs.choice([-1, 1], size=len(idx[0]))
        M = W2 + E + E.T - np.diag(np.diag(E))
        evals, evecs = np.linalg.eigh(M)
        lmin = evals[0]
        noise_norm = np.linalg.norm(E, 2)
        margin = lmin / noise_norm
        # directions: rhs at angle theta to v_min
        v0 = evecs[:, 0]
        for cosang in (0.0, 0.3, 0.7, 1.0):
            q = np.zeros(d)
            q[1] = 1.0
            q = q - (q @ v0) * v0
            q /= np.linalg.norm(q)
            r_ = cosang * v0 + math.sqrt(1 - cosang ** 2) * q
            harm = sum((v @ r_) ** 2 / abs(l) for l, v in zip(evals, evecs.T)
                       if l < 0) / (np.linalg.norm(M, 2))
            rows.append({'seed': seed, 'lmin': float(lmin),
                         'noise': float(noise_norm), 'margin': float(margin),
                         'cosang_vmin': cosang, 'harm': float(harm),
                         'has_neg_RQ': bool(lmin < 0)})
    res['E5_negative_RQ'] = rows
    return res


if __name__ == '__main__':
    res = main()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'kkt_amplify.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
