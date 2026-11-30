//! Gershgorin 円定理ベースの λ_min(Q) 下界 helper。
//!
//! 対称行列 `Q` に対し `λ_min(Q) ≥ min_j (Q[j,j] − R_j)`、
//! `R_j = Σ_{k≠j} |Q[j,k]|`。α-BB 凸化と IPM 慣性修正で共有。
//!
//! 入力 CSC は full-symmetric / 三角 / mixed いずれも許容。off-diag は
//! `(min(r,c), max(r,c))` canonical pair に dedup し、両側値が異なる場合は
//! `max(|v|)` を採用 (PSD 側に保守的)。

use crate::sparse::CscMatrix;
use std::collections::HashMap;

/// `Q` の Gershgorin λ_min 下界から、PSD 化に必要な非負シフト
/// `max(0, max_j(R_j − Q[j,j])) = max(0, −λ_min_lower(Q))` を返す。
///
/// 戻り値 0 は「Gershgorin が `λ_min ≥ 0` を保証した = 何もシフト不要」を意味する
/// (Q が真に indefinite でも Gershgorin が保守的に non-negative を返す PSD 偽陽性は
/// 別途 `is_q_psd_by_cholesky` 等で扱う; 本 helper は素の Gershgorin に専念)。
pub fn psd_shift_from_gershgorin(q: &CscMatrix) -> f64 {
    let n = q.nrows;
    if n == 0 {
        return 0.0;
    }
    let mut diag = vec![0.0_f64; n];
    // 各 off-diag entry を (min(r,c), max(r,c)) canonical pair に集約。
    // upper/lower/full/mixed-asymmetric いずれの layout でも unordered pair
    // ごとに 1 度だけ R に反映。旧 `has_upper && has_lower → 1/2` heuristic は
    // 非対称 mixed (例: (0,1) upper と (2,1) lower で対称 pair なし) を full と
    // 誤認し誤値を返したため、canonical dedup に置換。
    let mut canonical: HashMap<(usize, usize), f64> = HashMap::new();
    for col in 0..n {
        for k in q.col_ptr[col]..q.col_ptr[col + 1] {
            let row = q.row_ind[k];
            let val = q.values[k];
            if row == col {
                diag[col] = val;
            } else {
                let key = if row < col { (row, col) } else { (col, row) };
                let abs_val = val.abs();
                let entry = canonical.entry(key).or_insert(0.0);
                if abs_val > *entry {
                    *entry = abs_val;
                }
            }
        }
    }
    let mut row_offdiag_sum = vec![0.0_f64; n];
    // `canonical` (HashMap) の走査順は seed 依存で、float 加算の結合順がプロセス毎に
    // 揺れ psd shift が ±1-2 ulp 非決定となる (Issue #70: VALUES knife-edge で
    // STALLED/MAXITER が 82%/18% で分岐)。canonical 値自体は max 集約なので順序
    // 非依存だが、加算側を (i, j) 昇順の全順序に固定して決定論化する。
    let mut pairs: Vec<((usize, usize), f64)> = canonical.into_iter().collect();
    pairs.sort_unstable_by_key(|&(key, _)| key);
    for ((i, j), abs_val) in pairs {
        row_offdiag_sum[i] += abs_val;
        row_offdiag_sum[j] += abs_val;
    }
    let mut shift = 0.0_f64;
    for j in 0..n {
        let lower = diag[j] - row_offdiag_sum[j];
        if lower < 0.0 {
            shift = shift.max(-lower);
        }
    }
    shift
}

/// Tests live in `gershgorin/tests.rs` (module path `gershgorin::tests` は変更なし)。
/// 分割理由: CI の sentinel overlay 契約は「test fn を定義するファイルが production
/// code を含んでいてはならない」ため、inline `mod tests` では `/// sentinel:` マーカーが
/// UNVERIFIABLE 扱いで gate fail する。
#[cfg(test)]
mod tests;
