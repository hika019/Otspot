#!/usr/bin/env python3
"""Weyl 閾値の独立再導出の数値検証 (issue #153 §5 rayleigh_reconcile 訂正)。

主張 (訂正後): 要素別相対丸め |δM_ij| ≤ u·|M_ij| (M 対称正定) のもと、
  (a) 十分条件:  u·c(d)·κ₂(M) < 1, c(d) = ‖ |M| ‖₂/λ_max(M) ≤ √d
      ⟹ M+δM は正定 (SPD 保持)。
  (b) 必要条件:  M+δM が不定化するには λ_min ≤ u·‖ |M| ‖₂、すなわち
      κ₂(M) ≥ 1/(u·c(M))、c(M) = ‖ |M| ‖₂/λ_max (実問題の実測値)。
従って閾値は **κ ~ 1/u のオーダー** (d 依存は乗数 c(d) ≤ √d で 1 桁未満)。
初版 rayleigh_reconcile.md の「κ(W²) ≳ 1/√u ≈ 7e7」は移記誤り:
λ_min < u·‖W²‖₂ (=λ_max) の同値変形は κ > 1/u ≈ 4.5e15 であり、
1/√u は u·√κ ≈ 1 (NT 連鎖の κ^{1/2} 増幅の別主張) との混同。

このスクリプトは (1) 同値変形の直接検算、(2) ランダム SPD 行列で境界
κ をまたいだ spd-保持/喪失の発生、(3) c(M) の取值範囲 (rank-1 で 1、
ランダム直交相似で √d に近い値) を実証する。

Usage: /usr/bin/python3 weyl_threshold_check.py
"""
import numpy as np

U = 2.0 ** -52  # f64 丸め単位 (rounding unit, |fl(x)-x| ≤ u|x|)


def rand_spd(d, kappa, rng):
    """指定条件数 κ の SPD 行列 (対角固有値 1..κ をランダム直交相似)。"""
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    lam = np.geomspace(1.0, kappa, d)
    return (q * lam) @ q.T


def entrywise_rel_perturb(M, rng, scale=1.0):
    """|δM_ij| ≤ scale·u·|M_ij| を飽和気味に満たす対称符号ランダム摂動。"""
    E = rng.choice([-1.0, 1.0], size=M.shape) * np.abs(M)
    E = (E + E.T) / 2.0
    return scale * U * E


def main():
    rng = np.random.default_rng(153)
    print(f"u = 2^-52 = {U:.3e};  1/u = {1/U:.3e};  1/sqrt(u) = {1/np.sqrt(U):.3e}")

    # (1) 同値変形の検算: λmin < u·λmax ⟺ κ > 1/u
    for kappa in (1e15, 1e16, 1e18):
        lhs = 1.0 < U * kappa          # λmin=1, λmax=κ のスケーリングで
        print(f"  κ={kappa:.0e}: λmin<u·λmax is {lhs}, κ>1/u is "
              f"{kappa > 1/U}  (一致: {lhs == (kappa > 1/U)})")

    # (2) 境界をまたぐ実験 (d=27): κ < 1/(u√d) では負化せず、
    #     κ > 1/(u·c_emp) では負化する。1/√u=6.7e7 では一切分離できない。
    d = 27
    sqrt_d = np.sqrt(d)
    thr_lo = 1.0 / (U * sqrt_d)        # 十分条件側閾値 (~8.7e14)
    print(f"d={d}: 1/(u·√d) = {thr_lo:.3e}")
    for kappa in (1e12, 1e14, 1e18):
        M = rand_spd(d, kappa, rng)
        c_emp = np.linalg.norm(np.abs(M), 2) / np.linalg.eigvalsh(M)[-1]
        negs = 0
        for _ in range(20):
            Mp = M + entrywise_rel_perturb(M, rng)
            if np.linalg.eigvalsh(Mp)[0] < 0:
                negs += 1
        pred = kappa * U * c_emp > 1.0
        print(f"  κ={kappa:.0e}: c_emp={c_emp:.2f} (≤√d={sqrt_d:.2f}), "
              f"u·c·κ={kappa*U*c_emp:.2f}, 予測(不定化しうる)={pred}, "
              f"実測 20 試行中負化 {negs}")

    # (3) c(M) の取值: rank-1 (非負成分) では c=1、直交相似ランダムでは √d 気味
    v = rng.standard_normal(d)
    M1 = np.outer(v, v)
    M2 = np.abs(M1) * np.sign(rng.choice([-1, 1], size=M1.shape))
    M2 = M2 @ M2.T + np.eye(d) * 1e-3 * np.trace(M2) / d
    c1 = np.linalg.norm(np.abs(M1), 2) / np.linalg.eigvalsh(M1)[-1]
    c2 = np.linalg.norm(np.abs(M2), 2) / np.linalg.eigvalsh(M2)[-1]
    print(f"  c(rank-1 非負)={c1:.3f}, c(ランダム SPD)={c2:.3f} "
          f"(√d={sqrt_d:.2f} 以下か: {c2 <= sqrt_d * 1.01})")
    print("結論: 閾値は κ ≳ 1/(u·c(d)) — 1/u オーダー (c(d)≤√d)。"
          " 1/√u は分離能を持たない (全 κ で予測と無関係)。")


if __name__ == "__main__":
    main()
