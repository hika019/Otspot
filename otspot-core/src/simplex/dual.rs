//! Dual Simplex. Maintains dual feasibility (r_j ≥ 0) and restores primal
//! feasibility (x_B ≥ 0). Primary use: warm-start re-optimization after RHS
//! changes (e.g. SQP).

use super::dual_common::{
    basic_obj, btran_unit_into, compute_reduced_costs, ftran_column_into, lp_unbounded_ray_witness,
    outcome_to_result,
};
use super::pricing::{DualLeavingStrategy, MostInfeasibleLeaving, SteepestEdgePricing};
use super::trace::IterTrace;
use super::unbounded_ray::lp_ray_payload;
use super::{stop_result_with_incumbent, SimplexOutcome, StandardForm};
use crate::basis::{BasisManager, LuBasis, RefactorFailureReason};
use crate::options::SolverOptions;
use crate::problem::{LpProblem, SolveStatus, SolverResult};
use crate::simplex::phase_basis::{PhaseBasis, PhaseInput};
use crate::tolerances::*;
use otspot_num::sparse::{CscMatrix, SparseVec};
// Cancellation checked via SolverOptions::cancel_requested.

#[cfg(test)]
thread_local! {
    static ETA_UPDATE_DISABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ETA_REJECT_ATOMIC_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reject_eta_for_test(alpha: &mut SparseVec) {
    if ETA_UPDATE_DISABLE.get() {
        alpha.clear();
    }
}

#[cfg(not(test))]
#[inline(always)]
fn reject_eta_for_test(_: &mut SparseVec) {}

/// Two-phase dual simplex entry point. Warm-start path recomputes x_B from the
/// supplied basis; cold-start uses cost perturbation to gain dual feasibility,
/// then runs primal Phase II.
pub(crate) fn two_phase_dual_simplex(
    sf: &StandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
) -> SolverResult {
    let Some((a, b, c, row_scale, col_scale)) = super::legacy_scale_triple(sf, options) else {
        return SolverResult {
            status: SolveStatus::Timeout,
            objective: f64::INFINITY,
            ..Default::default()
        };
    };
    two_phase_dual_simplex_scaled(sf, problem, options, &a, &b, &c, &row_scale, &col_scale)
}

/// Same solve on a caller-materialized equilibration. `dual_advanced` hoists
/// the single scale its Ge branch needs so the unscaled standard-form matrix
/// can be released before this window; bit-for-bit identical because the
/// wrapper's `legacy_scale_triple` is the same deterministic construction.
pub(super) fn two_phase_dual_simplex_scaled(
    sf: &StandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
    a: &CscMatrix,
    b: &[f64],
    c: &[f64],
    row_scale: &[f64],
    col_scale: &[f64],
) -> SolverResult {
    let m = sf.m;

    if let Some(warm) = &options.warm_start {
        if warm.basis.len() == m && warm.basis.iter().all(|&idx| idx < sf.n_total) {
            let mut basis = warm.basis.clone();

            // Singular basis falls through to cold start.
            let mut phase = PhaseBasis::new(a);
            if let Ok(basis_mgr) = phase.fresh(&basis, options) {
                // x_B = B^{-1} b_new
                let mut x_b_sv = SparseVec::from_dense(b);
                basis_mgr.ftran(&mut x_b_sv);
                let mut x_b = x_b_sv.to_dense();

                // WarmStartBasis lacks at_upper, so nonbasic variables are assumed
                // at lb=0. For the "up" branch, the branched variable's lb is raised
                // above its parent value → x_b becomes negative (lb violation).
                // The legacy dual simplex has no cost-perturbation anti-cycling;
                // starting from an lb-violating point leads to cycling/Timeout.
                // Fall through to cold start when any lb violation is present.
                if !super::has_lb_violation(&x_b, options.primal_tol) {
                    let mut total_iters: usize = 0;
                    let outcome = dual_simplex_core(
                        &mut phase,
                        &mut x_b,
                        c,
                        b,
                        &mut basis,
                        m,
                        sf.n_total,
                        options,
                        &mut total_iters,
                    );

                    let mut result = outcome_to_result(
                        outcome, sf, problem, &basis, &x_b, col_scale, row_scale, true, options,
                    );
                    result.iterations = total_iters;
                    return result;
                }
            }
        }
    }

    cold_start_dual(sf, problem, options, a, b, c, row_scale, col_scale)
}

/// Cost-perturbation cold start: Dual Phase I restores primal feasibility,
/// then Primal Phase II optimizes the original objective.
#[allow(clippy::too_many_arguments)]
fn cold_start_dual(
    sf: &StandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
    a: &CscMatrix,
    b: &[f64],
    c: &[f64],
    row_scale: &[f64],
    col_scale: &[f64],
) -> SolverResult {
    let m = sf.m;

    // Ge/Eq → slack basis is singular; fall back to primal simplex. The
    // triple this call already holds is threaded through: re-scaling inside
    // `two_phase_simplex` used to mint a third matrix copy next to the
    // caller's, all bit-equal under the deterministic equilibration.
    if sf.num_artificial > 0 {
        return super::two_phase_simplex(sf, problem, options, a, b, c, row_scale, col_scale);
    }

    // Le-only: B=I, x_B = b ≥ 0 after standard-form transform.
    let mut basis = sf.initial_basis.clone();
    let mut x_b = b.to_vec();

    // Perturb costs to c̃_j = max(c_j, 0) so r̃_j = c̃_j ≥ 0 (slack basis ⇒ y=0).
    let c_perturbed: Vec<f64> = c.iter().map(|&v| v.max(0.0)).collect();

    let mut total_iters: usize = 0;
    let mut phase = PhaseBasis::new(a);
    let phase1_outcome = dual_simplex_core(
        &mut phase,
        &mut x_b,
        &c_perturbed,
        b,
        &mut basis,
        m,
        sf.n_total,
        options,
        &mut total_iters,
    );

    match phase1_outcome {
        SimplexOutcome::Unbounded => {
            // Dual-unbounded ⇒ primal-infeasible.
            return SolverResult {
                status: SolveStatus::Infeasible,
                objective: f64::INFINITY,
                solution: vec![],
                dual_solution: vec![],
                reduced_costs: vec![],
                slack: vec![],
                warm_start_basis: None,
                ..Default::default()
            };
        }
        SimplexOutcome::Timeout(_) | SimplexOutcome::Stalled(_) => {
            return stop_result_with_incumbent(
                sf,
                problem,
                &basis,
                &x_b,
                col_scale,
                total_iters,
                options,
            );
        }
        SimplexOutcome::SingularBasis => {
            return SolverResult::numerical_error();
        }
        SimplexOutcome::Optimal(_, _) => {}
    }

    let mut pricing = SteepestEdgePricing::new(sf.n_total);
    let phase2_outcome = super::revised_simplex_core(
        &mut phase,
        &mut x_b,
        c,
        b,
        &mut basis,
        m,
        sf.n_total,
        sf.n_total,
        &mut pricing,
        options,
        &mut total_iters,
        false,
        None,
        false,
        None,
    );

    // Gate a Phase II `Unbounded` on a re-derived recession ray (same verified
    // gate as the Big-M path). An eta-drift false-Unbounded becomes an honest
    // Stalled instead of a wrong verdict (pilot-ja reaches here via the Big-M →
    // dual-fallback handoff). A verified witness additionally mints the
    // original-space `ray_certificate` payload (see `unbounded_ray` module doc).
    let (phase2_outcome, ray_witness) = match phase2_outcome {
        SimplexOutcome::Unbounded => {
            match lp_unbounded_ray_witness(
                &mut phase, &basis, c, m, sf.n_total, sf.n_total, options,
            ) {
                Some(w) => (SimplexOutcome::Unbounded, Some(w)),
                None => (SimplexOutcome::Stalled(basic_obj(c, &basis, &x_b)), None),
            }
        }
        other => (other, None),
    };

    let mut result = outcome_to_result(
        phase2_outcome,
        sf,
        problem,
        &basis,
        &x_b,
        col_scale,
        row_scale,
        false,
        options,
    );
    if let Some(w) = &ray_witness {
        result.ray_certificate = lp_ray_payload(problem, sf, &basis, &x_b, col_scale, w);
    }
    result.iterations = total_iters;
    result
}

/// Dual simplex core. Caller must establish dual feasibility (warm-start or
/// cost perturbation) before invocation.
pub(super) fn dual_simplex_core<'m>(
    input: impl PhaseInput<'m>,
    x_b: &mut [f64],
    c: &[f64],
    b_rhs: &[f64],
    basis: &mut [usize],
    m: usize,
    n_price: usize,
    options: &SolverOptions,
    iter_count_out: &mut usize,
) -> SimplexOutcome {
    let max_iter = usize::MAX; // timeout is the real guard

    let mut input = input.phases();
    let phase = input.as_mut();
    let a = phase.matrix;
    let basis_mgr = match phase.fresh(basis, options) {
        Ok(bm) => bm,
        Err(otspot_num::SolverError::SingularBasis { .. }) => {
            return SimplexOutcome::SingularBasis;
        }
        Err(_) => {
            let obj: f64 = basic_obj(c, basis, x_b);
            return SimplexOutcome::Timeout(obj);
        }
    };

    let mut is_basic = vec![false; n_price];
    for &b in basis.iter() {
        if b < n_price {
            is_basic[b] = true;
        }
    }

    // r_j = c_j - y^T a_j, y = B^{-T} c_B
    let mut reduced_costs = compute_reduced_costs(
        a,
        c,
        basis_mgr,
        &is_basic,
        n_price,
        m,
        basis,
        options.effective_threads(),
    );

    let mut leaving_strategy = MostInfeasibleLeaving;
    let mut rho_dense = vec![0.0f64; m];
    let mut trow = vec![0.0f64; n_price];
    let mut alpha_dense = vec![0.0f64; m];
    let mut trace = IterTrace::new("dual-legacy");

    for _ in 0..max_iter {
        if let Err(stop) = super::standard_form::begin_iteration(options, iter_count_out, || {
            basic_obj(c, basis, x_b)
        }) {
            return stop;
        }

        if let Some(t) = trace.as_mut() {
            let obj = basic_obj(c, basis, x_b);
            t.log(*iter_count_out, obj, basis, false);
        }

        let leaving_row = match leaving_strategy.select_leaving(x_b, options.primal_tol, basis) {
            // Dual-feasible candidate optimum: verify primal feasibility on a
            // fresh exact x_b before declaring victory (bug-hunt P1).
            None => {
                return super::dual_common::mint_optimal_after_fresh_reverify(
                    a, x_b, c, b_rhs, basis, basis_mgr, m, options,
                )
            }
            Some(p) => p,
        };

        // BTRAN: ρ = B^{-T} e_p
        btran_unit_into(basis_mgr, leaving_row, &mut rho_dense);

        // PRICE: trow[j] = ρ^T a_j  (non-basic columns)
        for j in 0..n_price {
            if is_basic[j] {
                trow[j] = 0.0;
                continue;
            }
            let (rows, vals) = a.column(j);
            let mut dot = 0.0;
            for (k, &row) in rows.iter().enumerate() {
                dot += rho_dense[row] * vals[k];
            }
            trow[j] = dot;
        }

        let (entering_col, theta) =
            match dual_ratio_test(&trow, &reduced_costs, &is_basic, n_price, PIVOT_TOL) {
                None => return SimplexOutcome::Unbounded,
                Some(result) => result,
            };

        // FTRAN: α = B^{-1} a_q
        let (col_rows, col_vals) = a.column(entering_col);
        ftran_column_into(basis_mgr, col_rows, col_vals, &mut alpha_dense);

        let pivot_element = alpha_dense[leaving_row];
        if !pivot_element.is_finite() || pivot_element.abs() < PIVOT_TOL {
            if let Err(reason) = refresh_unstable_pivot(basis_mgr, a, basis, options) {
                if reason.is_singular_or_numerical() {
                    return SimplexOutcome::SingularBasis;
                }
                let obj: f64 = basic_obj(c, basis, x_b);
                return SimplexOutcome::Timeout(obj);
            }
            reduced_costs = compute_reduced_costs(
                a,
                c,
                basis_mgr,
                &is_basic,
                n_price,
                m,
                basis,
                options.effective_threads(),
            );
            continue;
        }

        // Commit the eta while every externally observable simplex state still
        // describes the old basis. A rejected numerical pivot must not publish
        // a new x_B, reduced-cost vector, or basis-membership map.
        #[cfg(test)]
        let atomic_snapshot = (
            x_b.to_vec(),
            reduced_costs.clone(),
            is_basic.clone(),
            basis.to_vec(),
        );
        let mut alpha_sv = SparseVec::from_dense(&alpha_dense);
        reject_eta_for_test(&mut alpha_sv);
        match basis_mgr.update(entering_col, leaving_row, &alpha_sv) {
            Ok(()) => {}
            Err(otspot_num::SolverError::SingularBasis { .. }) => {
                #[cfg(test)]
                {
                    assert_eq!(x_b, atomic_snapshot.0);
                    assert_eq!(reduced_costs, atomic_snapshot.1);
                    assert_eq!(is_basic, atomic_snapshot.2);
                    assert_eq!(basis, atomic_snapshot.3);
                    ETA_REJECT_ATOMIC_COUNT.set(ETA_REJECT_ATOMIC_COUNT.get().saturating_add(1));
                }
                return SimplexOutcome::SingularBasis;
            }
            Err(otspot_num::SolverError::DeadlineExceeded) => {
                return SimplexOutcome::Timeout(basic_obj(c, basis, x_b))
            }
            Err(err) => panic!("internal dual-simplex eta invariant violated: {err}"),
        }

        // x_B update; step = x_B[p] / α[p] (negative).
        let step = x_b[leaving_row] / pivot_element;
        for i in 0..m {
            x_b[i] -= alpha_dense[i] * step;
        }
        x_b[leaving_row] = step;

        for val in x_b.iter_mut() {
            if val.abs() < options.clamp_tol {
                *val = 0.0;
            }
        }

        // r_j_new = r_j - θ * trow[j] for non-basic j; r_{leaving_col} = -θ.
        let leaving_col = basis[leaving_row];
        for j in 0..n_price {
            if !is_basic[j] {
                reduced_costs[j] -= theta * trow[j];
            }
        }
        if leaving_col < n_price {
            reduced_costs[leaving_col] = -theta;
        }

        if leaving_col < n_price {
            is_basic[leaving_col] = false;
        }
        is_basic[entering_col] = true;

        basis[leaving_row] = entering_col;

        if basis_mgr.needs_refactor() {
            if let Err(reason) = basis_mgr.refactor_if_needed_timed(a, basis, options.deadline) {
                if reason.is_singular_or_numerical() {
                    return SimplexOutcome::SingularBasis;
                }
                let obj: f64 = basic_obj(c, basis, x_b);
                return SimplexOutcome::Timeout(obj);
            }
            reduced_costs = compute_reduced_costs(
                a,
                c,
                basis_mgr,
                &is_basic,
                n_price,
                m,
                basis,
                options.effective_threads(),
            );
        }
    }

    let obj: f64 = basic_obj(c, basis, x_b);
    SimplexOutcome::Timeout(obj)
}

/// A fresh factor would repeat exactly the same candidate. Only an eta
/// chain can benefit from a rebuild, even below the regular threshold.
fn refresh_unstable_pivot(
    basis_mgr: &mut LuBasis,
    a: &CscMatrix,
    basis: &[usize],
    options: &SolverOptions,
) -> Result<(), RefactorFailureReason> {
    if options.external_stop_requested() {
        return Err(RefactorFailureReason::DeadlineExceeded);
    }
    if basis_mgr.is_fresh_factor_for(basis) {
        return Err(RefactorFailureReason::NumericalError);
    }
    basis_mgr.force_refactor_timed(a, basis, options.deadline)
}

/// θ = min_{j: trow[j] > ε} r_j / trow[j].  None ⇒ dual unbounded.
fn dual_ratio_test(
    trow: &[f64],
    reduced_costs: &[f64],
    is_basic: &[bool],
    n_price: usize,
    pivot_tol: f64,
) -> Option<(usize, f64)> {
    let mut min_ratio = f64::INFINITY;
    let mut entering = None;

    for j in 0..n_price {
        if is_basic[j] {
            continue;
        }

        if trow[j] > pivot_tol {
            let ratio = reduced_costs[j] / trow[j];
            if ratio < min_ratio - pivot_tol {
                min_ratio = ratio;
                entering = Some(j);
            } else if (ratio - min_ratio).abs() <= pivot_tol {
                // Bland's rule for ties.
                if let Some(prev_j) = entering {
                    if j < prev_j {
                        entering = Some(j);
                    }
                }
            }
        }
    }

    entering.map(|j| (j, min_ratio))
}

#[cfg(test)]
mod tests {
    use crate::options::{SimplexMethod, SolverOptions};
    use crate::problem::{LpProblem, SolveStatus};
    use crate::simplex::solve_with;
    use crate::test_kkt::{assert_kkt_optimal_with, dfeas_rel_bound, pfeas_abs, EPS_KKT};
    use crate::tolerances::PIVOT_TOL;
    use otspot_num::sparse::CscMatrix;

    #[test]
    fn unstable_pivot_forces_refresh_before_regular_eta_limit() {
        use crate::basis::{BasisManager, LuBasis};
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1., 2.], 1, 2).unwrap();
        let mut lu = LuBasis::new(&a, &[0], 2).unwrap();
        lu.update(1, 0, &otspot_num::sparse::SparseVec::from_dense(&[2.]))
            .unwrap();
        assert!(!lu.needs_refactor());
        super::refresh_unstable_pivot(&mut lu, &a, &[1], &SolverOptions::default()).unwrap();
        assert!(lu.is_fresh_factor_for(&[1]));
        let mut b = [6.];
        lu.ftran_dense(&mut b);
        assert_eq!(b, [3.]);
        let stopped = SolverOptions {
            deadline: Some(std::time::Instant::now()),
            ..Default::default()
        };
        assert!(matches!(
            super::refresh_unstable_pivot(&mut lu, &a, &[1], &stopped),
            Err(crate::basis::RefactorFailureReason::DeadlineExceeded)
        ));
    }

    #[test]
    fn unstable_duplicate_column_does_not_repeat_a_fresh_basis() {
        // B = [[1,1],[0,M]], a_q = B[:,1]. Exact FTRAN pivot is zero.
        // BTRAN drops -1/M, making row pricing report a spurious 1.
        let scale = 2.0 / crate::tolerances::ZERO_TOL;
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 0, 1],
            &[0, 1, 1, 2, 2],
            &[1.0, 1.0, scale, 1.0, scale],
            2,
            3,
        )
        .unwrap();
        let mut x = [-1.0, 1.0];
        let mut basis = [0, 1];
        let mut iters = 0;
        let options = SolverOptions {
            max_iters: Some(4),
            ..Default::default()
        };
        let result = super::dual_simplex_core(
            &a,
            &mut x,
            &[0.0; 3],
            &[0.0, scale],
            &mut basis,
            2,
            3,
            &options,
            &mut iters,
        );
        assert_eq!(iters, 1, "must not retry an unchanged fresh LU");
        assert!(matches!(result, super::SimplexOutcome::SingularBasis));
        assert_eq!(x, [-1.0, 1.0]);
        assert_eq!(basis, [0, 1]);
    }

    #[test]
    fn warm_basis_reuses_lu_for_both_dual_methods() {
        use crate::basis::INITIAL_FACTORS;
        use crate::problem::ConstraintType;
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Le],
            vec![(0.0, f64::INFINITY)],
            None,
        )
        .unwrap();
        let mut counts = Vec::new();
        for method in [SimplexMethod::Dual, SimplexMethod::DualAdvanced] {
            let opts = SolverOptions {
                simplex_method: method,
                presolve: false,
                warm_start: Some(crate::options::WarmStartBasis {
                    basis: vec![1],
                    x_b: vec![],
                }),
                ..Default::default()
            };
            INITIAL_FACTORS.set(0);
            let result = solve_with(&lp, &opts);
            assert_eq!(result.status, SolveStatus::Optimal);
            assert_eq!(result.solution, [0.0]);
            counts.push(INITIAL_FACTORS.get());
        }
        assert_eq!(counts, [1, 1]);
    }

    #[test]
    fn bounded_warm_and_crash_keep_the_verified_factor() {
        use crate::basis::INITIAL_FACTORS;
        use crate::options::WarmStartBasis;
        use crate::problem::ConstraintType;
        // min x, 0 <= x <= 5, with x <= 2 (slack basis) or x = 2 (crash).
        let mut counts = Vec::new();
        for (kind, warm_start, expected) in [
            (
                ConstraintType::Le,
                Some(WarmStartBasis {
                    basis: vec![1],
                    x_b: Vec::new(),
                }),
                0.0,
            ),
            (ConstraintType::Eq, None, 2.0),
        ] {
            let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
            let lp =
                LpProblem::new_general(vec![1.0], a, vec![2.0], vec![kind], vec![(0.0, 5.0)], None)
                    .unwrap();
            let opts = SolverOptions {
                simplex_method: SimplexMethod::DualAdvanced,
                presolve: false,
                use_lp_crash_basis: true,
                warm_start,
                ..Default::default()
            };
            INITIAL_FACTORS.set(0);
            let result = solve_with(&lp, &opts);
            assert_eq!(result.status, SolveStatus::Optimal);
            assert_eq!(result.solution, [expected]);
            assert_eq!(result.objective, expected);
            counts.push(INITIAL_FACTORS.get());
        }
        assert_eq!(counts, [1, 1]);
    }

    struct EtaRejectGuard(bool);

    impl EtaRejectGuard {
        fn new() -> Self {
            super::ETA_REJECT_ATOMIC_COUNT.set(0);
            Self(super::ETA_UPDATE_DISABLE.replace(true))
        }
    }

    impl Drop for EtaRejectGuard {
        fn drop(&mut self) {
            super::ETA_UPDATE_DISABLE.set(self.0);
        }
    }

    #[test]
    fn rejected_eta_leaves_legacy_dual_state_atomic() {
        // basis {col 0}, x_B=-1; the legacy ratio convention selects col 1=e
        // and forces one otherwise-valid dual pivot.
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let mut x_b = vec![-1.0];
        let mut basis = vec![0usize];
        let old_x_b = x_b.clone();
        let old_basis = basis.clone();
        let mut iters = 0;
        let _guard = EtaRejectGuard::new();

        let outcome = super::dual_simplex_core(
            &a,
            &mut x_b,
            &[0.0, 0.0],
            &[-1.0],
            &mut basis,
            1,
            2,
            &SolverOptions::default(),
            &mut iters,
        );

        assert!(matches!(
            outcome,
            crate::simplex::SimplexOutcome::SingularBasis
        ));
        assert_eq!(x_b, old_x_b);
        assert_eq!(basis, old_basis);
        assert_eq!(super::ETA_REJECT_ATOMIC_COUNT.get(), 1);
    }

    /// SENTINEL (task 10 / bug-hunt P1): `dual_simplex_core` must NOT mint
    /// `Optimal` off a stale `x_b` that disagrees with a fresh `B^{-1}
    /// b_rhs` recomputation — it must re-derive `x_b` from `b_rhs` via a
    /// forced refactor before declaring victory, exactly like its sibling
    /// `primal::core::revised_simplex_core`
    /// (`tests.rs::test_phase2_infeasible_vertex_bail_is_stalled` uses this
    /// EXACT SAME LP: min 0·x s.t. x = -1 (singleton row), x ≥ 0 — genuinely
    /// infeasible — and bails `Stalled`).
    ///
    /// Independent oracle: `LuBasis::ftran_dense` (the same primitive the
    /// solver itself uses for FTRAN, invoked here directly by the test, not
    /// by the function under test) on `b_true = [-1.0]` against basis `{0}`
    /// (B is the 1×1 identity) reproduces `x_b_true = [-1.0]`, matching the
    /// primal-side sentinel's premise exactly.
    ///
    /// The function is handed `x_b_given = [0.0]` — standing in for whatever
    /// an eta-accumulated incremental update (or any other upstream drift)
    /// could have left behind — which merely *looks* feasible to
    /// `select_leaving` (0.0 ≥ -primal_tol) but disagrees with `b_rhs`.
    ///
    /// No-op / revert-fail proof: reverting the force-refactor, fresh-FTRAN
    /// and `min_basic < -primal_tol` guard in `dual_simplex_core` (i.e.
    /// restoring the pre-fix `None => Optimal` short-circuit) makes this
    /// test FAIL with `Optimal` instead of `Stalled` — confirmed manually
    /// against the pre-fix code during this task (see bug-hunt session
    /// report for the P1 repro that motivated this fix).
    #[test]
    fn dual_simplex_core_rejects_stale_x_b_inconsistent_with_b_rhs() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let c = vec![0.0];
        let basis_true = vec![0usize];

        // Independent oracle: fresh LU solve of B^{-1} * b_true via the
        // solver's own FTRAN primitive, computed by the TEST, not trusted
        // from the function under test.
        let b_true = vec![-1.0];
        let mut oracle_x_b = b_true.clone();
        let mut bm = crate::basis::LuBasis::new(&a, &basis_true, 50).unwrap();
        {
            use crate::basis::BasisManager;
            bm.ftran_dense(&mut oracle_x_b);
        }
        assert!(
            oracle_x_b[0] < -PIVOT_TOL,
            "oracle premise: true B^-1 b_true must be infeasible (matches \
             tests.rs::test_phase2_infeasible_vertex_bail_is_stalled's \
             premise), got {:?}",
            oracle_x_b
        );

        // Corrupted / drifted x_b handed to the function under test: looks
        // feasible (0.0 >= -primal_tol) even though it does not match the
        // oracle B^-1 b_true for this exact basis + b_rhs.
        let mut x_b_given = vec![0.0];
        let mut basis = basis_true.clone();
        let mut iters = 0usize;
        let opts = SolverOptions::default();
        let outcome = super::dual_simplex_core(
            &a,
            &mut x_b_given,
            &c,
            &b_true,
            &mut basis,
            1,
            1,
            &opts,
            &mut iters,
        );

        assert!(
            matches!(outcome, super::SimplexOutcome::Stalled(_)),
            "dual_simplex_core must re-derive x_b from b_rhs and honestly bail \
             Stalled (not Optimal) when the fresh recomputation is infeasible; \
             got {:?} (stale x_b_given={:?}, oracle x_b_true={:?})",
            outcome,
            x_b_given,
            oracle_x_b,
        );
    }

    fn make_lp(
        c: Vec<f64>,
        rows: &[usize],
        cols: &[usize],
        vals: &[f64],
        nrows: usize,
        ncols: usize,
        b: Vec<f64>,
    ) -> LpProblem {
        let a = CscMatrix::from_triplets(rows, cols, vals, nrows, ncols).unwrap();
        LpProblem::new(c, a, b).unwrap()
    }

    #[test]
    fn test_dual_basic_nonneg_cost() {
        // min x1 + 2*x2 s.t. x1+x2 ≤ 4, x1 ≤ 3, x2 ≤ 3 → x1=x2=0, obj=0
        let lp = make_lp(
            vec![1.0, 2.0],
            &[0, 0, 1, 2],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0],
            3,
            2,
            vec![4.0, 3.0, 3.0],
        );
        let opts = SolverOptions {
            simplex_method: SimplexMethod::Dual,
            ..SolverOptions::default()
        };
        assert_kkt_optimal_with(&lp, 0.0, "test_dual_basic_nonneg_cost", &opts);
    }

    /// Primal/Dual converge to the same KKT optimum (objective + residuals).
    #[test]
    fn test_dual_matches_primal() {
        // min -x1 - 2*x2 s.t. x1+x2 ≤ 4, x1 ≤ 3, x2 ≤ 3 → x1=1, x2=3, obj=-7
        let lp = make_lp(
            vec![-1.0, -2.0],
            &[0, 0, 1, 2],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0],
            3,
            2,
            vec![4.0, 3.0, 3.0],
        );

        let primal_opts = SolverOptions {
            simplex_method: SimplexMethod::Primal,
            ..SolverOptions::default()
        };
        let dual_opts = SolverOptions {
            simplex_method: SimplexMethod::Dual,
            ..SolverOptions::default()
        };

        assert_kkt_optimal_with(&lp, -7.0, "test_dual_matches_primal/primal", &primal_opts);
        assert_kkt_optimal_with(&lp, -7.0, "test_dual_matches_primal/dual", &dual_opts);

        let result_p = solve_with(&lp, &primal_opts);
        let result_d = solve_with(&lp, &dual_opts);
        assert!(
            (result_p.objective - result_d.objective).abs() < 1e-6,
            "Primal obj={}, Dual obj={}",
            result_p.objective,
            result_d.objective
        );
    }

    /// Warm-start with RHS-only change must satisfy full KKT (obj match alone
    /// would miss dfeas degradation on the warm-start path).
    #[test]
    fn test_dual_warm_start_rhs_change() {
        // LP1: min -x1 - 2*x2 s.t. x1+x2 ≤ 4; -x1+x2 ≤ 2; x1-x2 ≤ 2
        // x1,x2 in [0,inf). Optimal: x1=1, x2=3, obj=-7.
        let lp1 = make_lp(
            vec![-1.0, -2.0],
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 0, 1, 0, 1],
            &[1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
            3,
            2,
            vec![4.0, 2.0, 2.0],
        );

        let result1 = solve_with(&lp1, &SolverOptions::default());
        assert_eq!(result1.status, SolveStatus::Optimal);
        assert!(result1.warm_start_basis.is_some());

        // LP2: same structure, b=[5,2,2] → x1=1.5, x2=3.5, obj=-8.5
        let lp2 = make_lp(
            vec![-1.0, -2.0],
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 0, 1, 0, 1],
            &[1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
            3,
            2,
            vec![5.0, 2.0, 2.0],
        );

        let opts_warm = SolverOptions {
            warm_start: result1.warm_start_basis.clone(),
            simplex_method: SimplexMethod::Dual,
            ..SolverOptions::default()
        };
        assert_kkt_optimal_with(&lp2, -8.5, "test_dual_warm_start_rhs_change", &opts_warm);
    }

    #[test]
    fn test_dual_simplex_method_option() {
        // min -x1 - x2 s.t. x1+x2 ≤ 4, x1 ≤ 3, x2 ≤ 3 → obj=-4
        let lp = make_lp(
            vec![-1.0, -1.0],
            &[0, 0, 1, 2],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0],
            3,
            2,
            vec![4.0, 3.0, 3.0],
        );
        let opts = SolverOptions {
            simplex_method: SimplexMethod::Dual,
            ..SolverOptions::default()
        };
        assert_kkt_optimal_with(&lp, -4.0, "test_dual_simplex_method_option", &opts);
    }

    /// Warm-start asserts bound-aware dfeas_rel_bound and pfeas_abs directly;
    /// `rc ≥ 0` alone would miss pfeas / bound-aware dfeas degradation.
    #[test]
    fn test_dual_warm_start_preserves_dual_feasibility() {
        // LP1: min x1 + x2 s.t. x1+x2 ≤ 6, x1 ≤ 4, x2 ≤ 4 → x1=x2=0, obj=0
        let lp1 = make_lp(
            vec![1.0, 1.0],
            &[0, 0, 1, 2],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0],
            3,
            2,
            vec![6.0, 4.0, 4.0],
        );

        // Opt-in to postsolve warm-basis recovery: lp1 is dual-fixed → presolve
        // reduces to zero vars → simplex returns warm_start_basis=None, and the
        // default path skips the postsolve synthesis for performance.
        let opts1 = SolverOptions {
            recover_warm_start_basis: true,
            ..SolverOptions::default()
        };
        let result1 = solve_with(&lp1, &opts1);
        assert_eq!(result1.status, SolveStatus::Optimal);
        assert!(result1.warm_start_basis.is_some());

        // LP2: b=[5,3,3] (狭めた)。c≥0 なので最適は依然 x=0, obj=0
        let lp2 = make_lp(
            vec![1.0, 1.0],
            &[0, 0, 1, 2],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0],
            3,
            2,
            vec![5.0, 3.0, 3.0],
        );

        let opts_warm = SolverOptions {
            warm_start: result1.warm_start_basis.clone(),
            simplex_method: SimplexMethod::Dual,
            ..SolverOptions::default()
        };
        let result2 = solve_with(&lp2, &opts_warm);
        assert_eq!(result2.status, SolveStatus::Optimal);

        let pf = pfeas_abs(&lp2.a, &lp2.b, &lp2.constraint_types, &result2.solution);
        assert!(pf < EPS_KKT, "pfeas={:.3e} > {:.3e}", pf, EPS_KKT);

        let df = dfeas_rel_bound(
            &lp2.c,
            &lp2.bounds,
            &result2.solution,
            &result2.reduced_costs,
        );
        assert!(df < EPS_KKT, "dfeas_rel_bound={:.3e} > {:.3e}", df, EPS_KKT);

        for &rc in &result2.reduced_costs {
            assert!(rc >= -PIVOT_TOL, "rc={} < -PIVOT_TOL", rc);
        }
    }

    #[test]
    fn test_dual_simplex_timeout() {
        let n = 200usize;
        let m = 100usize;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..m {
            for j in 0..n {
                rows.push(i);
                cols.push(j);
                vals.push(1.0);
            }
        }
        let lp = make_lp(vec![-1.0; n], &rows, &cols, &vals, m, n, vec![1.0; m]);
        let opts = SolverOptions {
            simplex_method: SimplexMethod::Dual,
            deadline: Some(std::time::Instant::now() - std::time::Duration::from_secs(1)),
            ..SolverOptions::default()
        };
        let result = solve_with(&lp, &opts);
        assert_eq!(result.status, SolveStatus::Timeout);
    }

    /// Singular initial basis must not yield a spurious Optimal.
    #[test]
    fn test_dual_singular_basis_not_optimal() {
        use crate::simplex::dual::dual_simplex_core;
        use crate::simplex::SimplexOutcome;

        // Duplicate basis column → B singular → LuBasis::new fails.
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 2, 2).unwrap();
        let c = vec![0.0, 0.0];
        let mut x_b = vec![1.0, 0.0];
        let mut basis = vec![0usize, 0];
        let opts = SolverOptions::default();
        let mut iters = 0usize;
        let b_rhs = vec![1.0, 0.0];
        let outcome = dual_simplex_core(
            &a, &mut x_b, &c, &b_rhs, &mut basis, 2, 2, &opts, &mut iters,
        );
        assert!(!matches!(outcome, SimplexOutcome::Optimal(..)));
        assert!(matches!(
            outcome,
            SimplexOutcome::Timeout(..) | SimplexOutcome::SingularBasis
        ));
    }
}
