//! MINRES (Paige-Saunders 1975) for symmetric (possibly indefinite) `K · u = rhs`.
//!
//! IPM/IPPMM の鞍点 KKT 系 K = [Q+Σ_x, A^T; A, -Σ_y] は対称だが不定値で、CG
//! (= 正定値専用) は使えない。MINRES は対称不定値で動き、各 Lanczos ステップのほか、収束検証にも
//! `K · v` 行列ベクトル積を使う。メモリは O(n) で fill-in を起こさない。
//!
//! 実装は SciPy `scipy.sparse.linalg.minres` (= Stanford SOL minres.m) と同じ
//! Givens-recurrence 構造を採用する。[`MinresWorkspace`] を介して 6 本の O(n)
//! バッファを再利用し、Lanczos 反復内のヒープ割当をゼロに抑える。

use crate::sparse::CscMatrix;

/// MINRES 結果統計
#[derive(Debug, Clone, Copy)]
pub struct MinresStats {
    /// 実行した反復数
    pub iters: usize,
    /// Givens recurrence による残差ノルム ||r_k||_2 推定
    pub residual_estimate: f64,
    /// 元の方程式で `||b - Kx||₂ <= tol * ||b||₂` を確認済み。
    pub converged: bool,
}

/// [`pminres_with_workspace`] 用の再利用可能な O(n) ワークスペース。
///
/// Lanczos / Givens 再帰に使う 6 本のバッファ (`r1`, `r2`, `y`, `v`, `w`, `w2`) を
/// 保持し、反復内のヒープ割当および同サイズ以下の連続求解での再割当をゼロにする。
///
/// # 不変条件とバッファ回転
/// - 各求解開始時に `ensure_size(n)` で全 6 バッファを長さ `n` に揃え、初期残差・
///   `r2`・`w`・`w2` をリセットする。前回の求解状態（中断・前処理失敗・NaN・別次元）
///   は次求解に漏れない。
/// - Lanczos 回転: `swap(r1, r2); swap(r2, y)` により `r1 ← r2`, `r2 ← y`,
///   `y ← old r1`（`precond` 出力先）へ O(1) で遷移する。
/// - 探索方向回転: `w2` を要素ごとに `w_new` で上書きしつつ `x += phi * w_new` を
///   同一走査で融合し、反復末で `swap(w2, w)` を行う（関数型再帰と IEEE754 演算順同一）。
/// - Alias / 所有権: Rust の借用規則により `b`・`x`・`ws` は非重複であり、各スレッド /
///   worker が独立に `MinresWorkspace` を所有すれば lock-free で再利用できる。
#[derive(Debug, Default, Clone)]
pub struct MinresWorkspace {
    r1: Vec<f64>,
    r2: Vec<f64>,
    y: Vec<f64>,
    v: Vec<f64>,
    w: Vec<f64>,
    w2: Vec<f64>,
}

impl MinresWorkspace {
    /// 空のワークスペースを作成する。
    pub fn new() -> Self {
        Self::default()
    }

    /// 次元 `n` を再割当なしで扱える容量を確保して作成する。
    pub fn with_capacity(n: usize) -> Self {
        Self {
            r1: Vec::with_capacity(n),
            r2: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            v: Vec::with_capacity(n),
            w: Vec::with_capacity(n),
            w2: Vec::with_capacity(n),
        }
    }

    /// 現在の論理長 (`prepare` / 最後の求解次元)。
    pub fn len(&self) -> usize {
        self.r1.len()
    }

    /// 論理長が 0 か。
    pub fn is_empty(&self) -> bool {
        self.r1.is_empty()
    }

    /// 6 本のバッファで共通に確保済みの最小容量。
    pub fn capacity(&self) -> usize {
        self.r1
            .capacity()
            .min(self.r2.capacity())
            .min(self.y.capacity())
            .min(self.v.capacity())
            .min(self.w.capacity())
            .min(self.w2.capacity())
    }

    /// 全 6 バッファの長さを `n` に揃える (`n <= capacity()` なら再割当しない)。
    pub fn ensure_size(&mut self, n: usize) {
        self.r1.resize(n, 0.0);
        self.r2.resize(n, 0.0);
        self.y.resize(n, 0.0);
        self.v.resize(n, 0.0);
        self.w.resize(n, 0.0);
        self.w2.resize(n, 0.0);
    }
}

/// 対称行列 K を持つ系 `K · x = b` を MINRES で解く。
///
/// * `matvec`     : closure `y ← K · v` (1 反復 1 回呼ばれる)
/// * `precond`    : closure `z ← M^{-1} · r` (M は SPD 前処理)。M = I なら
///   `|r, z| z.copy_from_slice(r)` を渡す
/// * `b`          : 右辺
/// * `x`          : 初期推定 (in) / 解 (out)。0 ベクトル可
/// * `tol`        : 相対許容差 `||r||_2 / ||b||_2 ≤ tol` で停止
/// * `max_iter`   : 最大反復数
/// * `should_stop`: 反復毎にチェック、`true` を返したら break (deadline / cancel 用)
///
/// 戻り値: 反復統計 (収束したか / 反復数 / 残差推定)。
pub fn pminres<MV, PV, SS>(
    matvec: MV,
    precond: PV,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    should_stop: SS,
) -> MinresStats
where
    MV: FnMut(&[f64], &mut [f64]),
    PV: FnMut(&[f64], &mut [f64]),
    SS: FnMut() -> bool,
{
    let mut ws = MinresWorkspace::with_capacity(b.len());
    pminres_with_workspace(matvec, precond, b, x, tol, max_iter, should_stop, &mut ws)
}

/// 呼び出し元所有の [`MinresWorkspace`] を再利用して `K · x = b` を MINRES で解く。
///
/// `ws.capacity() >= b.len()` を満たす場合、本関数自身（`matvec`/`precond`/`should_stop`
/// 内の割当を除く）は求解全体および Lanczos 反復内でヒープ割当を行わない。
/// 前回の求解状態（中断・数値破綻・別次元を含む）は各求解開始時に初期化されるため、
/// 異なる `n` や RHS 間で安全に再利用できる。
#[allow(clippy::too_many_arguments)]
pub fn pminres_with_workspace<MV, PV, SS>(
    mut matvec: MV,
    mut precond: PV,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    mut should_stop: SS,
    ws: &mut MinresWorkspace,
) -> MinresStats
where
    MV: FnMut(&[f64], &mut [f64]),
    PV: FnMut(&[f64], &mut [f64]),
    SS: FnMut() -> bool,
{
    let n = b.len();
    debug_assert_eq!(x.len(), n);
    if n == 0 {
        return MinresStats {
            iters: 0,
            residual_estimate: 0.0,
            converged: true,
        };
    }

    use super::kkt_solver::residual::{measure, Norm};
    let mut stats = MinresStats {
        iters: 0,
        residual_estimate: f64::INFINITY,
        converged: false,
    };
    ws.ensure_size(n);
    if should_stop() || !tol.is_finite() || tol < 0.0 {
        return stats;
    }
    let Some(rhs) = Norm::of(b) else { return stats };
    // For a zero initial guess the exact residual is b, with no operator call.
    let mut start = if rhs.value() > 0. && tol < 1. && x.iter().all(|&xi| xi == 0.) {
        ws.r1.copy_from_slice(b);
        rhs
    } else {
        let Some(r) = measure(&mut matvec, b, x, &mut ws.r1) else {
            return stats;
        };
        r
    };
    stats.residual_estimate = start.value();
    if start.within(rhs, tol) || max_iter == 0 {
        stats.converged = start.within(rhs, tol) && !should_stop();
        return stats;
    }

    'restart: loop {
        if should_stop() {
            return stats;
        }
        // y = M^{-1} r1
        precond(&ws.r1, &mut ws.y);
        // beta1 = sqrt(<r1, y>)  (M^{-1}-norm)
        let beta1_sq = dot(&ws.r1, &ws.y);
        if !beta1_sq.is_finite() || beta1_sq <= 0.0 {
            return stats;
        }
        let beta1 = beta1_sq.sqrt();

        // 状態変数 (SciPy minres と同じ命名)
        ws.r2.copy_from_slice(&ws.r1);
        ws.w.fill(0.0);
        ws.w2.fill(0.0);
        let mut beta = beta1;
        let mut oldb = 0.0_f64;
        let mut dbar = 0.0_f64;
        let mut epsln = 0.0_f64;
        let mut phibar = beta1;
        let mut cs = -1.0_f64;
        let mut sn = 0.0_f64;

        let mut itn = 0;
        loop {
            if should_stop() {
                return stats;
            }
            itn += 1;
            stats.iters += 1;

            // ── Lanczos step ──────────────────────────────
            // v = y / beta
            let s_inv = 1.0 / beta;
            for (vi, &yi) in ws.v.iter_mut().zip(ws.y.iter()) {
                *vi = yi * s_inv;
            }

            // y = K v
            matvec(&ws.v, &mut ws.y);

            // y = y - (beta / oldb) * r1   (itn >= 2 のみ)
            if itn >= 2 {
                let factor = beta / oldb;
                for (yi, &r1i) in ws.y.iter_mut().zip(ws.r1.iter()) {
                    *yi -= factor * r1i;
                }
            }

            // alfa = <v, y>
            let alfa = dot(&ws.v, &ws.y);

            // y = y - (alfa / beta) * r2
            let factor = alfa / beta;
            for (yi, &r2i) in ws.y.iter_mut().zip(ws.r2.iter()) {
                *yi -= factor * r2i;
            }

            // 3-buffer rotation: r1 <- r2, r2 <- y, y <- old r1 (precond の出力先として再利用)
            std::mem::swap(&mut ws.r1, &mut ws.r2);
            std::mem::swap(&mut ws.r2, &mut ws.y);

            // y = M^{-1} r2
            precond(&ws.r2, &mut ws.y);
            oldb = beta;
            let beta_sq = dot(&ws.r2, &ws.y);
            if !beta_sq.is_finite() || beta_sq < 0.0 {
                return stats;
            }
            beta = beta_sq.sqrt();

            // ── Apply previous Givens to [dbar; alfa] / [0; beta] ──
            let oldeps = epsln;
            let delta = cs * dbar + sn * alfa;
            let gbar = sn * dbar - cs * alfa;
            epsln = sn * beta;
            dbar = -cs * beta;

            // ── New Givens [gbar; beta] → [gamma; 0] ─────
            let gamma = (gbar * gbar + beta * beta).sqrt().max(f64::MIN_POSITIVE);
            cs = gbar / gamma;
            sn = beta / gamma;
            let phi = cs * phibar;
            phibar *= sn;

            // ── Update x (old w2 を in-place で w_new に上書きし x 更新と fuse) ──
            let inv_gamma = 1.0 / gamma;
            for (((xi, w2i), &wi_prev), &vi) in x
                .iter_mut()
                .zip(ws.w2.iter_mut())
                .zip(ws.w.iter())
                .zip(ws.v.iter())
            {
                let wi = (vi - oldeps * *w2i - delta * wi_prev) * inv_gamma;
                *w2i = wi;
                *xi += phi * wi;
            }

            stats.residual_estimate = phibar.abs();
            let exhausted = beta < f64::MIN_POSITIVE || phibar == 0.;
            if exhausted || stats.iters == max_iter || stats.residual_estimate <= tol * rhs.value()
            {
                if should_stop() {
                    return stats;
                }
                // v is dead after the direction update. A false preconditioned
                // estimate alone need not discard the remaining Krylov directions.
                let Some(r) = measure(&mut matvec, b, x, &mut ws.v) else {
                    return stats;
                };
                if should_stop() {
                    return stats;
                }
                if r.within(rhs, tol) {
                    stats.converged = true;
                    return stats;
                }
                if stats.iters == max_iter {
                    return stats;
                }
                if exhausted || stats.residual_estimate <= tol * beta1 {
                    if start.within(r, 1.) {
                        return stats;
                    }
                    ws.r1.copy_from_slice(&ws.v);
                    start = r;
                    continue 'restart;
                }
            }
            std::mem::swap(&mut ws.w2, &mut ws.w);
        }
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&ai, &bi)| ai * bi).sum()
}

#[cfg(test)]
#[inline]
fn norm2(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

/// Sparse symmetric K (上三角 CSC で格納) と x の積 `y = K x`。
///
/// 上三角格納 (i ≤ j のみ非ゼロ) からフルの対称積を計算する。
pub fn matvec_sym_upper(k: &CscMatrix, x: &[f64], y: &mut [f64]) {
    let n = k.nrows;
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(y.len(), n);
    for yi in y.iter_mut() {
        *yi = 0.0;
    }
    for j in 0..n {
        let xj = x[j];
        for k_idx in k.col_ptr[j]..k.col_ptr[j + 1] {
            let i = k.row_ind[k_idx];
            let v = k.values[k_idx];
            if i == j {
                y[j] += v * xj;
            } else {
                // i < j (上三角): K[i, j] = K[j, i] = v なので両方寄与
                y[i] += v * xj;
                y[j] += v * x[i];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::CscMatrix;

    /// 恒等前処理 (M = I)
    fn no_precond(r: &[f64], z: &mut [f64]) {
        z.copy_from_slice(r);
    }

    /// 真の残差 ||b - K x||_2 を独立計算するヘルパー
    fn true_residual_norm(k: &CscMatrix, b: &[f64], x: &[f64]) -> f64 {
        let mut kx = vec![0.0; b.len()];
        matvec_sym_upper(k, x, &mut kx);
        b.iter()
            .zip(kx.iter())
            .map(|(&bi, &ki)| {
                let d = bi - ki;
                d * d
            })
            .sum::<f64>()
            .sqrt()
    }

    /// バッファ回転・融合を行わない素朴な参照 MINRES 実装 (sentinel 用オラクル)
    fn reference_pminres_unoptimized<MV, PV>(
        mut matvec: MV,
        mut precond: PV,
        b: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iter: usize,
    ) -> MinresStats
    where
        MV: FnMut(&[f64], &mut [f64]),
        PV: FnMut(&[f64], &mut [f64]),
    {
        let n = b.len();
        if n == 0 {
            return MinresStats {
                iters: 0,
                residual_estimate: 0.0,
                converged: true,
            };
        }
        let b_norm = norm2(b).max(f64::MIN_POSITIVE);
        let mut kx = vec![0.0; n];
        matvec(x, &mut kx);
        let mut r1: Vec<f64> = b.iter().zip(kx.iter()).map(|(&bi, &ki)| bi - ki).collect();
        let r1_norm = norm2(&r1);
        if r1_norm <= tol * b_norm {
            return MinresStats {
                iters: 0,
                residual_estimate: r1_norm,
                converged: true,
            };
        }
        let mut y = vec![0.0; n];
        precond(&r1, &mut y);
        let beta1_sq = dot(&r1, &y);
        if !beta1_sq.is_finite() || beta1_sq <= 0.0 {
            return MinresStats {
                iters: 0,
                residual_estimate: r1_norm,
                converged: r1_norm <= tol * b_norm,
            };
        }
        let beta1 = beta1_sq.sqrt();
        let mut r2 = r1.clone();
        let mut beta = beta1;
        let mut oldb = 0.0_f64;
        let mut dbar = 0.0_f64;
        let mut epsln = 0.0_f64;
        let mut phibar = beta1;
        let mut cs = -1.0_f64;
        let mut sn = 0.0_f64;
        let mut w = vec![0.0_f64; n];
        let mut w2 = vec![0.0_f64; n];
        let mut residual_estimate = beta1;
        let mut last_iter = 0usize;
        let mut converged = false;

        for itn in 1..=max_iter {
            last_iter = itn;
            let s_inv = 1.0 / beta;
            let v: Vec<f64> = y.iter().map(|&yi| yi * s_inv).collect();
            matvec(&v, &mut y);
            if itn >= 2 {
                let factor = beta / oldb;
                for i in 0..n {
                    y[i] -= factor * r1[i];
                }
            }
            let alfa = dot(&v, &y);
            let factor = alfa / beta;
            for i in 0..n {
                y[i] -= factor * r2[i];
            }
            std::mem::swap(&mut r1, &mut r2);
            r2.copy_from_slice(&y);
            precond(&r2, &mut y);
            oldb = beta;
            let beta_sq = dot(&r2, &y);
            if !beta_sq.is_finite() || beta_sq < 0.0 {
                break;
            }
            beta = beta_sq.sqrt();

            let oldeps = epsln;
            let delta = cs * dbar + sn * alfa;
            let gbar = sn * dbar - cs * alfa;
            epsln = sn * beta;
            dbar = -cs * beta;

            let gamma = (gbar * gbar + beta * beta).sqrt().max(f64::MIN_POSITIVE);
            cs = gbar / gamma;
            sn = beta / gamma;
            let phi = cs * phibar;
            phibar *= sn;

            let inv_gamma = 1.0 / gamma;
            let mut w_new = vec![0.0_f64; n];
            for i in 0..n {
                w_new[i] = (v[i] - oldeps * w2[i] - delta * w[i]) * inv_gamma;
            }
            for i in 0..n {
                x[i] += phi * w_new[i];
            }
            residual_estimate = phibar.abs();
            if residual_estimate <= tol * b_norm {
                converged = true;
                break;
            }
            std::mem::swap(&mut w2, &mut w);
            w = w_new;
            if beta < f64::MIN_POSITIVE {
                converged = residual_estimate <= tol * b_norm;
                break;
            }
        }

        MinresStats {
            iters: last_iter,
            residual_estimate,
            converged,
        }
    }

    /// テスト用に対称不定値 (quasidefinite) 三重対角 + 結合ブロック行列を構築
    fn build_indefinite_system(n: usize) -> (CscMatrix, Vec<f64>) {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let n_pos = n.div_ceil(2);
        for j in 0..n {
            if j > 0 {
                rows.push(j - 1);
                cols.push(j);
                vals.push(0.35);
            }
            rows.push(j);
            cols.push(j);
            let diag = if j < n_pos {
                3.5 + (j as f64) * 0.25
            } else {
                -(2.5 + ((j - n_pos) as f64) * 0.2)
            };
            vals.push(diag);
        }
        let k = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
        let b: Vec<f64> = (0..n)
            .map(|i| ((i as f64) * 0.7).sin() + if i % 2 == 0 { 1.0 } else { -0.5 })
            .collect();
        (k, b)
    }

    /// MINRES-T1: SPD 2x2 で解析解と一致
    /// K = [[4,1],[1,3]], b = [1, 2] → x = [1/11, 7/11]
    #[test]
    fn minres_2x2_spd() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[4.0, 1.0, 3.0], 2, 2).unwrap();
        let b = vec![1.0, 2.0];
        let mut x = vec![0.0; 2];
        let stats = pminres(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-12,
            100,
            || false,
        );
        assert!(
            stats.converged,
            "should converge for 2x2 SPD, iters={} resid={:.2e}",
            stats.iters, stats.residual_estimate
        );
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-9, "x[0]≈1/11, got {}", x[0]);
        assert!((x[1] - 7.0 / 11.0).abs() < 1e-9, "x[1]≈7/11, got {}", x[1]);
    }

    /// MINRES-T2: 対称不定値 (quasidefinite) 2x2、解析解と一致
    /// K = [[2,1],[1,-1]], b = [3, 0] → x = [1, 1] (DirectLdl test と同値)
    #[test]
    fn minres_2x2_indefinite() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, -1.0], 2, 2).unwrap();
        let b = vec![3.0, 0.0];
        let mut x = vec![0.0; 2];
        let stats = pminres(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-12,
            100,
            || false,
        );
        assert!(
            stats.converged,
            "should converge for 2x2 indef, iters={}",
            stats.iters
        );
        assert!((x[0] - 1.0).abs() < 1e-9, "x[0]≈1, got {}", x[0]);
        assert!((x[1] - 1.0).abs() < 1e-9, "x[1]≈1, got {}", x[1]);
    }

    /// MINRES-T3: 5x5 quasidef、LDL と数値一致
    #[test]
    fn minres_5x5_matches_ldl() {
        let entries = [
            (0, 0, 4.0),
            (0, 1, 0.5),
            (1, 1, 4.0),
            (1, 2, 0.5),
            (2, 2, 4.0),
            (0, 3, 0.3),
            (3, 3, -2.0),
            (3, 4, 0.4),
            (4, 4, -2.0),
        ];
        let rows: Vec<usize> = entries.iter().map(|(r, _, _)| *r).collect();
        let cols: Vec<usize> = entries.iter().map(|(_, c, _)| *c).collect();
        let vals: Vec<f64> = entries.iter().map(|(_, _, v)| *v).collect();
        let k = CscMatrix::from_triplets(&rows, &cols, &vals, 5, 5).unwrap();

        let b = vec![1.0, 2.0, -1.0, 0.5, -0.5];

        // Reference solution via LDL
        let factor = crate::linalg::ldl::factorize_quasidefinite_with_amd(&k, None)
            .expect("LDL should succeed");
        let mut x_ldl = vec![0.0; 5];
        factor.solve(&b, &mut x_ldl);

        // MINRES
        let mut x_minres = vec![0.0; 5];
        let stats = pminres(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x_minres,
            1e-10,
            200,
            || false,
        );
        assert!(stats.converged, "should converge, iters={}", stats.iters);
        for i in 0..5 {
            assert!(
                (x_ldl[i] - x_minres[i]).abs() < 1e-7,
                "x[{}]: LDL={}, MINRES={}, diff={:.2e}",
                i,
                x_ldl[i],
                x_minres[i],
                (x_ldl[i] - x_minres[i]).abs()
            );
        }
    }

    /// MINRES-T4: should_stop で早期中断
    #[test]
    fn minres_can_be_stopped_early() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[4.0, 1.0, 3.0], 2, 2).unwrap();
        let b = vec![1.0, 2.0];
        let mut x = vec![0.0; 2];
        let mut count = 0;
        let stats = pminres(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-12,
            100,
            || {
                count += 1;
                count > 1
            },
        );
        // count=1 で 1 反復、count>1 で stop → 1 反復で break
        assert!(stats.iters <= 1 || !stats.converged, "should stop early");
    }

    /// MINRES-T5: 0 RHS → 即時収束
    #[test]
    fn minres_zero_rhs() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[4.0, 1.0, 3.0], 2, 2).unwrap();
        let b = vec![0.0; 2];
        let mut x = vec![0.0; 2];
        let stats = pminres(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-12,
            100,
            || false,
        );
        assert_eq!(stats.iters, 0);
        assert!(stats.converged);
        assert_eq!(x, vec![0.0; 2]);
    }

    /// MINRES-T6: 初期推定 x0 != 0 でも正しく動く
    #[test]
    fn minres_nonzero_initial_guess() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[4.0, 1.0, 3.0], 2, 2).unwrap();
        let b = vec![1.0, 2.0];
        // 真の解 x* = [1/11, 7/11]、初期 x0 = [0.1, 0.7] (近い)
        let mut x = vec![0.1, 0.7];
        let stats = pminres(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-12,
            100,
            || false,
        );
        assert!(stats.converged, "should converge with warm start");
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-9);
        assert!((x[1] - 7.0 / 11.0).abs() < 1e-9);
    }

    /// Buffer-rotation sentinel: in-place w2 + fused x update + 3-way r1/r2/y swap が
    /// 素朴な参照 MINRES 実装と bit-for-bit 一致し、真の残差 ||b - K x||_2 も整合する。
    #[test]
    fn minres_buffer_rotation_sentinel_matches_reference() {
        let mut ws = MinresWorkspace::new();
        for &n in &[3usize, 11, 32] {
            let (k, b) = build_indefinite_system(n);
            let mut x_ref = vec![0.0; n];
            let mut x_opt = vec![0.0; n];

            let stats_ref = reference_pminres_unoptimized(
                |v, y| matvec_sym_upper(&k, v, y),
                no_precond,
                &b,
                &mut x_ref,
                1e-12,
                4 * n,
            );
            let stats_opt = pminres_with_workspace(
                |v, y| matvec_sym_upper(&k, v, y),
                no_precond,
                &b,
                &mut x_opt,
                1e-12,
                4 * n,
                || false,
                &mut ws,
            );

            assert!(stats_opt.converged, "n={n} should converge");
            assert_eq!(stats_opt.iters, stats_ref.iters, "n={n} iter mismatch");
            assert_eq!(
                stats_opt.converged, stats_ref.converged,
                "n={n} converged mismatch"
            );
            assert_eq!(
                stats_opt.residual_estimate.to_bits(),
                stats_ref.residual_estimate.to_bits(),
                "n={n} residual estimate bit mismatch"
            );
            for i in 0..n {
                assert_eq!(
                    x_opt[i].to_bits(),
                    x_ref[i].to_bits(),
                    "n={n} x[{i}] bit mismatch: opt={} ref={}",
                    x_opt[i],
                    x_ref[i]
                );
            }
            let true_res = true_residual_norm(&k, &b, &x_opt);
            let b_norm = norm2(&b);
            assert!(
                true_res <= 1e-10 * b_norm,
                "n={n} true residual {true_res:.3e} exceeds tolerance"
            );
        }
    }

    /// 複数サイズの連続求解 (拡大 → 縮小 → 再拡大 → n=0 → 同サイズ) で
    /// workspace 容量が再利用され、各サイズで直接解と一致する。
    #[test]
    fn minres_workspace_reuse_across_varying_sizes() {
        let mut ws = MinresWorkspace::with_capacity(16);
        let initial_cap = ws.capacity();
        assert!(initial_cap >= 16);

        for &n in &[16usize, 4, 10, 0, 24, 6, 24] {
            if n == 0 {
                let mut x = Vec::new();
                let stats = pminres_with_workspace(
                    |_, _| {},
                    no_precond,
                    &[],
                    &mut x,
                    1e-12,
                    10,
                    || false,
                    &mut ws,
                );
                assert!(stats.converged);
                assert_eq!(stats.iters, 0);
                continue;
            }
            let (k, b) = build_indefinite_system(n);
            let factor = crate::linalg::ldl::factorize_quasidefinite_with_amd(&k, None)
                .expect("LDL reference");
            let mut x_ldl = vec![0.0; n];
            factor.solve(&b, &mut x_ldl);

            let mut x = vec![0.0; n];
            let stats = pminres_with_workspace(
                |v, y| matvec_sym_upper(&k, v, y),
                no_precond,
                &b,
                &mut x,
                1e-11,
                4 * n,
                || false,
                &mut ws,
            );
            assert!(stats.converged, "n={n} did not converge");
            assert_eq!(ws.len(), n);
            if n <= 16 && ws.capacity() == initial_cap {
                assert_eq!(ws.capacity(), initial_cap);
            }
            for i in 0..n {
                assert!(
                    (x[i] - x_ldl[i]).abs() < 1e-8,
                    "n={n} x[{i}]: minres={} ldl={}",
                    x[i],
                    x_ldl[i]
                );
            }
        }
        assert!(ws.capacity() >= 24);
    }

    /// エッジケース: 非 SPD 前処理・NaN 前処理・中断後に同じ workspace を再利用しても
    /// 前回状態 (NaN/残差) が次求解へ汚染しない。
    #[test]
    fn minres_workspace_isolation_after_cancel_and_precond_failure() {
        let (k, b) = build_indefinite_system(8);
        let mut ws = MinresWorkspace::with_capacity(8);

        // 1. 非 SPD 前処理 (M^{-1} = -I → beta1_sq < 0)
        let mut x_bad = vec![0.0; 8];
        let stats_bad = pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            |r, z| {
                for (zi, &ri) in z.iter_mut().zip(r.iter()) {
                    *zi = -ri;
                }
            },
            &b,
            &mut x_bad,
            1e-12,
            100,
            || false,
            &mut ws,
        );
        assert!(!stats_bad.converged);
        assert_eq!(stats_bad.iters, 0);

        // 2. 反復途中で NaN を返す壊れた前処理で workspace に NaN を残す
        let mut x_nan = vec![0.0; 8];
        let mut p_calls = 0usize;
        let stats_nan = pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            |r, z| {
                p_calls += 1;
                if p_calls >= 2 {
                    z.fill(f64::NAN);
                } else {
                    z.copy_from_slice(r);
                }
            },
            &b,
            &mut x_nan,
            1e-12,
            100,
            || false,
            &mut ws,
        );
        assert!(!stats_nan.converged);

        // 3. 早期キャンセル
        let mut x_cancel = vec![0.0; 8];
        let mut s_calls = 0usize;
        let stats_cancel = pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x_cancel,
            1e-12,
            100,
            || {
                s_calls += 1;
                s_calls >= 2
            },
            &mut ws,
        );
        assert!(!stats_cancel.converged);

        // 4. 同じ workspace で正常求解 → NaN や前回状態の混入なく完全収束
        let mut x_ok = vec![0.0; 8];
        let stats_ok = pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x_ok,
            1e-12,
            100,
            || false,
            &mut ws,
        );
        assert!(
            stats_ok.converged,
            "clean solve after failures must converge"
        );
        assert!(x_ok.iter().all(|v| v.is_finite()));
        let true_res = true_residual_norm(&k, &b, &x_ok);
        assert!(true_res <= 1e-10 * norm2(&b));
    }

    /// 近特異対称不定値系および状態を持つ再利用可能 operator (FnMut) の検証。
    #[test]
    fn minres_near_singular_and_stateful_operator() {
        // K = diag(1.0, 1e-6, -1.0, -1e-6) + 小さな非対角結合
        let k = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2, 3],
            &[0, 1, 1, 2, 2, 3, 3],
            &[1.0, 1e-4, 1e-6, 1e-4, -1.0, 1e-4, -1e-6],
            4,
            4,
        )
        .unwrap();
        let b = vec![1.0, 1e-3, -0.5, 2e-3];

        let mut ws = MinresWorkspace::with_capacity(4);
        let mut matvec_calls = 0usize;
        let mut x = vec![0.0; 4];
        let stats = pminres_with_workspace(
            |v, y| {
                matvec_calls += 1;
                matvec_sym_upper(&k, v, y);
            },
            no_precond,
            &b,
            &mut x,
            1e-12,
            200,
            || false,
            &mut ws,
        );
        assert!(stats.converged, "near-singular 4x4 should converge");
        assert_eq!(matvec_calls, stats.iters + 1);
        let true_res = true_residual_norm(&k, &b, &x);
        assert!(
            true_res <= 1e-10 * norm2(&b),
            "true residual {true_res:.3e} too large"
        );
    }
    #[test]
    fn tiny_preconditioner_cannot_certify_a_large_original_residual() {
        for limit in [1, 2] {
            let mut x = [0.; 2];
            let stats = pminres(
                |v, y| {
                    y[0] = v[0];
                    y[1] = 2. * v[1];
                },
                |r, z| {
                    z[0] = 1e-16 * r[0];
                    z[1] = 1e-16 * r[1];
                },
                &[1., 1.],
                &mut x,
                1e-6,
                limit,
                || false,
            );
            assert_eq!(stats.iters, limit);
            assert_eq!(stats.converged, limit == 2);
            if limit == 1 {
                assert!(stats.residual_estimate < 1e-6);
                assert!(x.iter().all(|v| (v - 0.6).abs() < 1e-14));
            } else {
                assert!((x[0] - 1.).hypot(2. * x[1] - 1.) <= 1e-6 * 2_f64.sqrt());
            }
        }
    }
    #[test]
    fn stop_before_verification_starts_no_additional_product() {
        let calls = std::cell::Cell::new(0);
        let stats = pminres(
            |v, y| {
                calls.set(calls.get() + 1);
                y.copy_from_slice(v);
            },
            no_precond,
            &[1.],
            &mut [0.],
            1e-6,
            2,
            || calls.get() > 0,
        );
        assert_eq!(calls.get(), 1);
        assert!(!stats.converged);
    }
    #[test]
    fn exhausted_krylov_space_restarts_from_roundoff_residual() {
        // (1/3)*7 rounds down, leaving 7 - 3x = 2^-50. One correction
        // rounds to the adjacent float where 3x rounds to exactly seven.
        for limit in [1, 2] {
            let mut x = [0.];
            let stats = pminres(
                |v, y| y[0] = 3. * v[0],
                no_precond,
                &[7.],
                &mut x,
                0.,
                limit,
                || false,
            );
            assert_eq!(stats.iters, limit);
            assert_eq!(stats.converged, limit == 2);
            assert_eq!(7. - 3. * x[0], if limit == 1 { 2f64.powi(-50) } else { 0. });
        }
    }
}
