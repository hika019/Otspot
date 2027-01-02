//! Bounded-path dispatch logic for dual advanced solver.

use super::bounded_core::{
    bump_eq_ub_dispatch_count, iterate as bounded_iterate, solve_bounded_dual, BoundedDualState,
};
use super::pipeline::{finish_bounded, run_phase1_then_phase2, AugmentedStart};
use super::{fallback_profile_enabled, feasible_warm_costs, CRASH_INFEASIBLE_FALLBACKS};
use crate::basis::{BasisManager, LuBasis};
use crate::presolve::{LpEquilibration, LpScalingResult};
use crate::problem::{LpProblem, SolverResult};
use crate::simplex::phase_basis::PhaseBasis;
use otspot_num::sparse::{CscMatrix, SparseVec};
use std::sync::atomic::Ordering;

use super::super::{scale_upper_bounds, BoundedStandardForm};
use crate::options::SolverOptions;

fn scale_bounded_standard_form(
    bsf: &BoundedStandardForm,
    options: &SolverOptions,
) -> Option<LpScalingResult> {
    if options.use_ruiz_scaling {
        LpEquilibration::scale_with_deadline(&bsf.a, &bsf.b, &bsf.c, options.deadline)
    } else {
        Some((
            bsf.a.clone(),
            bsf.b.clone(),
            bsf.c.clone(),
            vec![1.0; bsf.m],
            vec![1.0; bsf.n_total],
        ))
    }
}

/// Try to solve a bounded (finite-UB) LP via the bounded terminal-verify +
/// primal Phase 2 path.
///
/// Returns `Some(result)` on success or definite failure (Infeasible / Timeout /
/// NumericalError). Returns `None` when `BoundedOutcome::UbViolationOutOfScope`
/// is reached, signalling the caller to fall back to the legacy path.
pub(super) fn try_bounded(
    bsf: &BoundedStandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
) -> Option<SolverResult> {
    if options.external_stop_requested() {
        return Some(SolverResult::timeout());
    }
    let Some((a, b, c, row_scale, col_scale)) = scale_bounded_standard_form(bsf, options) else {
        return Some(SolverResult::timeout());
    };
    let ubs = scale_upper_bounds(&bsf.upper_bounds, &col_scale);
    // total_iters is always assigned before read (warm branch overwrites before
    // passing &mut to finish_bounded; cold path overwrites before return).
    let mut total_iters: usize;
    let mut phase = PhaseBasis::new(&a);

    // Warm start: reuse a previously-saved bounded-path basis when the index
    // space matches (basis.len() == bsf.m, all indices < bsf.n_total). Warm
    // starts from the legacy path have basis.len() == sf.m > bsf.m when UBs
    // are present, so they fall through to cold start automatically.
    if let Some(warm) = &options.warm_start {
        if warm.basis.len() == bsf.m && warm.basis.iter().all(|&idx| idx < bsf.n_total) {
            if let Ok(basis_mgr) = phase.fresh(&warm.basis, options) {
                let mut x_b_sv = SparseVec::from_dense(&b);
                basis_mgr.ftran(&mut x_b_sv);
                let x_b = x_b_sv.to_dense();
                // Bounded-path warm-start: has_lb_violation 時は cold-start fallback。
                // Reason: bounded dual `iterate` は終端検証 + mint 専用で、lb 違反を
                // 修復する機構を持たない (issue 149 で priced iteration 本体を削除;
                // 削除前の BFRT も lower-bound 列のみ選択・sign flip equivalent なしで
                // lb_violation を repair 不可、cycle→timeout — 過去のレビューパスで
                // 確認済み)。真因対処 (`WarmStartBasis` に `at_upper` 状態を持たせた
                // bounded reoptimization) は issue 123 (persistent SolverSession /
                // incremental relaxation) のスコープ (issue 157 で要件整理済み)。
                // それまではこの cold-start fallback が正。
                //
                // Also fall through when the warm basis is dual-infeasible under
                // the new cost vector c: the dual simplex would exit immediately as
                // Optimal with a wrong objective value.
                let has_lb_violation = super::super::has_lb_violation(&x_b, options.primal_tol);
                let is_basic_bounded: Vec<bool> = {
                    let mut v = vec![false; bsf.n_total];
                    for &j in &warm.basis {
                        v[j] = true;
                    }
                    v
                };
                if !has_lb_violation
                    && feasible_warm_costs(
                        &a,
                        &c,
                        basis_mgr,
                        &warm.basis,
                        &is_basic_bounded,
                        options,
                    )
                    .is_some()
                {
                    let state = BoundedDualState {
                        basis: warm.basis.clone(),
                        at_upper: vec![false; bsf.n_total],
                        x_b,
                        is_basic: is_basic_bounded,
                        iterations: 0,
                        price_start: 0,
                    };
                    let (dual_out, dual_state) =
                        bounded_iterate(state, bsf, &mut phase, &b, &c, options, &ubs);
                    total_iters = dual_state.iterations;
                    let result = finish_bounded(
                        dual_out,
                        dual_state,
                        bsf,
                        &mut phase,
                        &b,
                        &c,
                        &row_scale,
                        &col_scale,
                        &ubs,
                        problem,
                        options,
                        &mut total_iters,
                    );
                    if result.is_some() {
                        return result;
                    }
                    // UbViolationOutOfScope → cold start
                } // dual-infeasibility: fall through to cold start
            }
            // Singular warm basis → cold start
        }
    }

    // Cold start.
    let (dual_out, dual_state) = solve_bounded_dual(bsf, &mut phase, &b, &c, options, &ubs);
    total_iters = dual_state.iterations;
    finish_bounded(
        dual_out,
        dual_state,
        bsf,
        &mut phase,
        &b,
        &c,
        &row_scale,
        &col_scale,
        &ubs,
        problem,
        options,
        &mut total_iters,
    )
}

/// Build the augmented matrix `[bsf.a | I_art]` for the Eq+UB Phase I path.
/// Returns `(a_aug, art_col_of_row, n_art)`. `art_col_of_row[i] = Some(col)` iff
/// `needs_artificial[i]`; `col` indexes into `[bsf.n_total, n_aug)`.
fn build_a_aug_for_eq(
    bsf: &BoundedStandardForm,
    a_scaled: &CscMatrix,
    needs_artificial: &[bool],
) -> (CscMatrix, Vec<Option<usize>>, usize) {
    let m = bsf.m;
    let n_total = bsf.n_total;
    let mut art_col_of_row: Vec<Option<usize>> = vec![None; m];
    let mut n_art = 0usize;
    for i in 0..m {
        if needs_artificial[i] {
            art_col_of_row[i] = Some(n_total + n_art);
            n_art += 1;
        }
    }
    let a_aug = super::super::standard_form::append_artificials(
        a_scaled,
        n_art,
        needs_artificial
            .iter()
            .enumerate()
            .filter_map(|(i, &flag)| flag.then_some(i)),
    );
    (a_aug, art_col_of_row, n_art)
}

/// Initial basic values `x_B = B^{-1} b` for the slack/artificial starting
/// basis. That basis is structurally diagonal — each slack column and each
/// artificial column has its single nonzero at its own row — but after Ruiz
/// scaling the Le-slack diagonals are non-unit, so `x_B[i] = b[i] / diag_i`,
/// not `b[i]`. Artificial columns have `diag = 1`. Negative results are clamped
/// to 0: the bounded primal starts inside the box and a feasible slack/art
/// basis yields `x_B ≥ 0` (the clamp is a no-op there and only guards roundoff).
pub(super) fn diag_basis_initial_x_b(a_aug: &CscMatrix, basis: &[usize], b: &[f64]) -> Vec<f64> {
    let m = basis.len();
    let mut x_b = vec![0.0f64; m];
    for i in 0..m {
        let (rows, vals) = a_aug.column(basis[i]);
        let mut diag = 0.0f64;
        for (k, &r) in rows.iter().enumerate() {
            if r == i {
                diag = vals[k];
                break;
            }
        }
        debug_assert!(
            diag != 0.0,
            "slack/artificial starting basis must be diagonal (nonzero pivot at its own row)"
        );
        let v = b[i] / diag;
        x_b[i] = if v < 0.0 { 0.0 } else { v };
    }
    x_b
}

/// Eq+UB cold start: augment with artificials, run primal Phase I (minimise
/// sum of artificials), then primal Phase II on the augmented matrix with
/// pricing restricted to structural columns.
///
/// Returns `None` to signal "fall through to legacy" when Phase I evidence is
/// inconclusive (e.g. Phase I Timeout on a possibly-feasible LP) — Big-M /
/// primal Phase I in the legacy path may still resolve it.
pub(super) fn try_bounded_phase1_eq(
    bsf: &BoundedStandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
) -> Option<SolverResult> {
    if options.external_stop_requested() {
        return Some(SolverResult::timeout());
    }
    let Some((a, b, c, row_scale, col_scale)) = scale_bounded_standard_form(bsf, options) else {
        return Some(SolverResult::timeout());
    };
    let ubs = scale_upper_bounds(&bsf.upper_bounds, &col_scale);

    bump_eq_ub_dispatch_count();

    let build_start = |mut basis: Vec<usize>, needs_artificial: &[bool]| {
        let (matrix, art_col_of_row, n_art) = build_a_aug_for_eq(bsf, &a, needs_artificial);
        let n_aug = bsf.n_total + n_art;
        let mut upper = vec![f64::INFINITY; n_aug];
        upper[..bsf.n_total].copy_from_slice(&ubs);
        let mut is_basic = vec![false; n_aug];
        for (col, art) in basis.iter_mut().zip(&art_col_of_row) {
            if let Some(j) = art {
                *col = *j;
            }
            is_basic[*col] = true;
        }
        let state = BoundedDualState {
            basis,
            is_basic,
            at_upper: vec![false; n_aug],
            x_b: Vec::new(),
            iterations: 0,
            price_start: 0,
        };
        AugmentedStart {
            matrix,
            factor: None,
            art_col_of_row,
            ubs: upper,
            state,
        }
    };
    let identity_start = || build_start(bsf.initial_basis.clone(), &bsf.needs_artificial);
    let mut start = if options.use_lp_crash_basis {
        let (basis, needs_artificial, _) = super::super::crash::compute_crash_basis(
            &a,
            &b,
            bsf.m,
            bsf.n_shifted,
            &bsf.initial_basis,
            &bsf.needs_artificial,
            options.deadline,
        );
        let mut start = build_start(basis, &needs_artificial);
        if needs_artificial != bsf.needs_artificial {
            match LuBasis::new_with_options(&start.matrix, &start.state.basis, options) {
                Ok(mut bm) => {
                    let mut sv = SparseVec::from_dense(&b);
                    bm.ftran(&mut sv);
                    start.state.x_b = sv.to_dense();
                    // The bounded primal Phase I cannot repair a crash basis outside the box.
                    if start
                        .state
                        .x_b
                        .iter()
                        .zip(&start.state.basis)
                        .any(|(&v, &j)| {
                            let ub = start.ubs[j];
                            v < -options.primal_tol
                                || (ub.is_finite() && v > ub + options.primal_tol)
                        })
                    {
                        if fallback_profile_enabled() {
                            CRASH_INFEASIBLE_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                        }
                        return None;
                    }
                    start.factor = Some(bm);
                }
                Err(_) => {
                    drop(start);
                    start = identity_start();
                }
            }
        }
        start
    } else {
        identity_start()
    };
    if start.factor.is_none() {
        start.state.x_b = diag_basis_initial_x_b(&start.matrix, &start.state.basis, &b);
    }
    run_phase1_then_phase2(bsf, problem, options, start, &b, &c, &row_scale, &col_scale)
}
