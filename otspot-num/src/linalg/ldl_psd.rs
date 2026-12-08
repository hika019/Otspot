//! Exact PSD certification helpers for symmetric CSC matrices.
//!
//! Separated from `ldl.rs` to keep the core LDL^T factorization module under
//! the architecture line limit while providing positive-shift-free PSD
//! certification for soundness-critical callers (e.g. MIQCP root bound
//! propagation).

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::ldlt::factor::LdltRegularization;
use faer::reborrow::Reborrow;
use faer::sparse::linalg::cholesky::{simplicial, supernodal, SymbolicCholeskyRaw};

use crate::sparse::CscMatrix;

use super::ldl::{build_symbolic_hl, csc_upper_to_faer_upper};

/// Check whether a square CSC matrix is exactly symmetric (`M == M^T`).
///
/// Assumes canonical CSC (ascending `row_ind` per column, as produced by
/// `CscMatrix::from_triplets` and `CscMatrix::transpose`).
pub fn is_csc_symmetric(m: &CscMatrix) -> bool {
    if m.nrows != m.ncols {
        return false;
    }
    let mt = m.transpose();
    m.col_ptr == mt.col_ptr && m.row_ind == mt.row_ind && m.values == mt.values
}

/// Extract the upper-triangular CSC of the active principal submatrix formed by
/// columns where `active_map[col] = Some(new_idx)` and add `diag_shift` to
/// every diagonal entry, preserving all coefficients without applying
/// `CscMatrix::from_triplets`'s `DROP_TOL` filtering.
fn extract_active_upper_tri_shifted(
    q: &CscMatrix,
    active_map: &[Option<usize>],
    k_act: usize,
    diag_shift: f64,
) -> CscMatrix {
    let mut col_ptr = Vec::with_capacity(k_act + 1);
    let mut row_ind = Vec::new();
    let mut values = Vec::new();
    col_ptr.push(0);

    for (col, &mapped_col) in active_map.iter().enumerate() {
        let Some(new_col) = mapped_col else {
            continue;
        };
        let mut diag_val = diag_shift;
        let mut col_entries: Vec<(usize, f64)> = Vec::new();
        for k in q.col_ptr[col]..q.col_ptr[col + 1] {
            let row = q.row_ind[k];
            if row > col {
                continue;
            }
            let Some(new_row) = active_map[row] else {
                continue;
            };
            let v = q.values[k];
            if new_row == new_col {
                diag_val += v;
            } else if v != 0.0 {
                if let Some(last) = col_entries.last_mut() {
                    if last.0 == new_row {
                        last.1 += v;
                        continue;
                    }
                }
                col_entries.push((new_row, v));
            }
        }
        for (r, v) in col_entries {
            if v != 0.0 {
                row_ind.push(r);
                values.push(v);
            }
        }
        if diag_val != 0.0 {
            row_ind.push(new_col);
            values.push(diag_val);
        }
        col_ptr.push(row_ind.len());
    }

    CscMatrix::from_raw_parts(k_act, k_act, col_ptr, row_ind, values)
}

/// Run unregularized LDL^T on an upper-triangular CSC matrix and return `true`
/// iff factorization succeeds with every pivot strictly positive (`D[j] > 0`).
fn ldlt_all_pivots_positive(q_upper: &CscMatrix) -> bool {
    let n = q_upper.nrows;
    let a_upper = csc_upper_to_faer_upper(q_upper);
    let symbolic = match build_symbolic_hl(&a_upper) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let reg: LdltRegularization<f64> = LdltRegularization::default();
    let mut l_values = vec![0.0f64; symbolic.len_val()];
    match symbolic.raw() {
        SymbolicCholeskyRaw::Simplicial(simp_sym) => {
            let scratch_ldlt =
                simplicial::factorize_simplicial_numeric_ldlt_scratch::<usize, f64>(n);
            let scratch_solve = simp_sym.solve_in_place_scratch::<f64>(1);
            let mut mem = MemBuffer::new(StackReq::any_of(&[scratch_ldlt, scratch_solve]));
            let stack = MemStack::new(&mut mem);
            let res = simplicial::factorize_simplicial_numeric_ldlt::<usize, f64>(
                &mut l_values,
                a_upper.rb(),
                reg,
                simp_sym,
                stack,
            );
            let col_ptr = simp_sym.col_ptr();
            res.is_ok() && (0..n).all(|j| l_values[col_ptr[j]] > 0.0)
        }
        SymbolicCholeskyRaw::Supernodal(sn_sym) => {
            let scratch =
                symbolic.factorize_numeric_ldlt_scratch::<f64>(faer::Par::Seq, Default::default());
            let mut mem = MemBuffer::new(scratch);
            let stack = MemStack::new(&mut mem);
            let res = symbolic.factorize_numeric_ldlt(
                &mut l_values,
                a_upper.rb(),
                faer::Side::Upper,
                reg,
                faer::Par::Seq,
                stack,
                Default::default(),
            );
            if res.is_err() {
                return false;
            }
            let ldlt_ref = supernodal::SupernodalLdltRef::<usize, f64>::new(sn_sym, &l_values);
            let n_sn = sn_sym.n_supernodes();
            let sn_begin = sn_sym.supernode_begin();
            let sn_end = sn_sym.supernode_end();
            (0..n_sn).all(|s| {
                let s_ncols = sn_end[s] - sn_begin[s];
                let ls = ldlt_ref.supernode(s).val();
                (0..s_ncols).all(|j| ls[(j, j)] > 0.0)
            })
        }
    }
}

/// Certify that a full-symmetric CSC matrix `q` is mathematically positive
/// semidefinite (`x^T q x >= 0` for all `x`), with **no** positive diagonal
/// shift that could admit slightly indefinite matrices.
///
/// Used where soundness requires an exact PSD guarantee (e.g. linearizing a
/// quadratic `<=` constraint into `a^T x <= b` for MIP bound propagation,
/// where an uncertified `-η` eigenvalue scales as `-η ||x||^2` on large boxes).
///
/// Certification hierarchy:
/// 1. Exact symmetry (`q == q^T`) and finite values.
/// 2. O(nnz) Gershgorin / diagonal dominance: every column is either decoupled
///    with `diag >= 0` (exact, covers all diagonal PSD matrices including
///    singular ones) or strictly diagonally dominant beyond rounding error.
/// 3. Rump (2006) negative-shifted Cholesky on the active principal submatrix:
///    factorizes `Q_act - τ I` (`τ = max(4·(k+1)·ε·tr(Q_act), 4·ε)`) with zero
///    regularization and requires all `D[j] > 0`, preserving all small
///    coefficients without drop-tolerance filtering.
pub fn is_q_certified_psd(q: &CscMatrix) -> bool {
    let n = q.nrows;
    if n != q.ncols || q.values.iter().any(|v| !v.is_finite()) {
        return false;
    }
    if n == 0 || q.values.iter().all(|&v| v == 0.0) {
        return true;
    }
    if !is_csc_symmetric(q) {
        return false;
    }
    let mut diag = vec![0.0_f64; n];
    let mut off_abs = vec![0.0_f64; n];
    let mut off_cnt = vec![0usize; n];
    for col in 0..n {
        for k in q.col_ptr[col]..q.col_ptr[col + 1] {
            let row = q.row_ind[k];
            let v = q.values[k];
            if row == col {
                diag[col] += v;
            } else if v != 0.0 {
                off_abs[col] += v.abs();
                off_cnt[col] += 1;
            }
        }
        if diag[col] < 0.0 || (diag[col] == 0.0 && off_cnt[col] > 0) {
            return false;
        }
    }
    // Fast O(nnz) Gershgorin / diagonal-dominance certificate.
    let gersh_margin = 1.0 + 4.0 * (n as f64) * f64::EPSILON;
    let gersh_ok = (0..n)
        .all(|j| off_cnt[j] == 0 || (diag[j] > off_abs[j] && diag[j] >= off_abs[j] * gersh_margin));
    if gersh_ok {
        return true;
    }
    // General Rump-certified negative-shifted LDL^T on active principal submatrix.
    let mut active_map = vec![None; n];
    let mut k_act = 0usize;
    let mut trace_act = 0.0_f64;
    for j in 0..n {
        if diag[j] > 0.0 {
            active_map[j] = Some(k_act);
            k_act += 1;
            trace_act += diag[j];
        }
    }
    if k_act == 0 {
        return true;
    }
    if ((k_act + 1) as f64) * f64::EPSILON >= 0.125 || !trace_act.is_finite() {
        return false;
    }
    let tau = (4.0 * ((k_act + 1) as f64) * f64::EPSILON * trace_act).max(4.0 * f64::EPSILON);
    let q_neg_shifted = extract_active_upper_tri_shifted(q, &active_map, k_act, -tau);
    ldlt_all_pivots_positive(&q_neg_shifted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::ldl::is_q_psd_by_cholesky;

    #[test]
    fn is_q_certified_psd_rejects_jitter_indefinite_and_asymmetric() {
        // Strictly indefinite Q = [[1, 1+eta], [1+eta, 1]] with eta = 4e-15:
        // accepted by shifted is_q_psd_by_cholesky, MUST be rejected by is_q_certified_psd.
        let eta = 4.0e-15_f64;
        let q_jitter = CscMatrix::from_triplets(
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1.0 + eta, 1.0 + eta, 1.0],
            2,
            2,
        )
        .unwrap();
        assert!(
            is_q_psd_by_cholesky(&q_jitter),
            "precondition: shifted Cholesky accepts eta=4e-15 jitter-band indefinite"
        );
        assert!(
            !is_q_certified_psd(&q_jitter),
            "is_q_certified_psd must reject slightly indefinite matrix"
        );

        // Rank-deficient off-diagonal PSD [[1, 1], [1, 1]] is uncertified in f64.
        let q_rank1 =
            CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], 2, 2)
                .unwrap();
        assert!(!is_q_certified_psd(&q_rank1));

        // Asymmetric lower-triangular-only matrix must be rejected.
        let q_asym =
            CscMatrix::from_triplets(&[0, 1, 1], &[0, 0, 1], &[1.0, -10.0, 1.0], 2, 2).unwrap();
        assert!(!is_csc_symmetric(&q_asym));
        assert!(!is_q_certified_psd(&q_asym));
    }

    #[test]
    fn is_q_certified_psd_accepts_diagonal_dd_and_rump_pd_with_inactive_vars() {
        // Zero matrix and singular diagonal PSD diag(4, 0).
        assert!(is_q_certified_psd(&CscMatrix::new(2, 2)));
        let q_diag_sing = CscMatrix::from_triplets(&[0], &[0], &[4.0], 2, 2).unwrap();
        assert!(is_q_certified_psd(&q_diag_sing));

        // Strictly diagonally dominant [[2, 1], [1, 2]].
        let q_dd =
            CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[2.0, 1.0, 1.0, 2.0], 2, 2)
                .unwrap();
        assert!(is_q_certified_psd(&q_dd));

        // Non-diagonally-dominant strictly PD [[1, 1.5], [1.5, 3]] embedded in 3x3
        // (var 2 inactive): eigenvalues of active block are 2 +/- sqrt(3.25) > 0.
        let q_pd_inactive =
            CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.5, 1.5, 3.0], 3, 3)
                .unwrap();
        assert!(is_q_certified_psd(&q_pd_inactive));
    }

    #[test]
    fn is_q_certified_psd_rejects_sub_drop_tol_indefinite_matrix() {
        // Symmetric 4x4 with diag = 2e-15 and every off-diagonal = -9e-16:
        // for x = (1, 1, 1, 1), x^T Q x = 4 * (2e-15 - 2.7e-15) = -2.8e-15 < 0.
        // Preserving sub-DROP_TOL entries avoids falsely certifying this matrix.
        let n = 4usize;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_ind = Vec::with_capacity(n * n);
        let mut values = Vec::with_capacity(n * n);
        col_ptr.push(0);
        for c in 0..n {
            for r in 0..n {
                row_ind.push(r);
                values.push(if r == c { 2.0e-15 } else { -9.0e-16 });
            }
            col_ptr.push(row_ind.len());
        }
        let q = CscMatrix::from_raw_parts(n, n, col_ptr, row_ind, values);
        assert!(is_csc_symmetric(&q));
        assert!(
            !is_q_certified_psd(&q),
            "sub-DROP_TOL off-diagonals must be preserved so indefinite Q is rejected"
        );
    }
}
