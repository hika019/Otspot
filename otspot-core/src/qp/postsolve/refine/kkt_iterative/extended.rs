//! Extended-precision iterative refinement using TwoFloat accumulation.
//!
//! Standard Krylov IR (iterative.rs) computes residuals in DD but updates x, y
//! in f64. When corrections are at the ULP level of the current solution, the
//! f64 update `x + dx` rounds the correction away, stalling the IR.
//!
//! This module maintains the running solution (x, y) as TwoFloat vectors,
//! accumulating f64 corrections without rounding loss. The f64 LDL factorization
//! is reused as-is; only the solution accumulation and residual computation
//! benefit from extended precision.

use super::bound_refit::refit_bound_duals_kkt_at;
use crate::qp::ipm_solver::kkt::primal_residual_rel;
use crate::qp::ipm_solver::outcome::ProblemView;
use crate::qp::kkt_resid;
use crate::qp::postsolve::FixedQx;
use crate::qp::problem::QpProblem;
use crate::tolerances::{any_nonfinite, FX_TOL};
use twofloat::TwoFloat;

// The loop is primarily governed by EXT_REL_STALL/EXT_PROGRESS_EPS below; this
// cap prevents pathological ill-conditioned systems from monopolizing postsolve.
const MAX_EXTENDED_ITERS: usize = 200;

/// Relative stall threshold for extended IR score.
const EXT_REL_STALL: f64 = 1e-10;
/// Absolute floor for near-zero scores.
const EXT_PROGRESS_EPS: f64 = 1e-14;

fn ext_score_made_progress(score_cur: f64, score_new: f64) -> bool {
    let threshold = (EXT_REL_STALL * score_cur.abs()).max(EXT_PROGRESS_EPS);
    score_new + threshold < score_cur
}

#[cfg(test)]
fn optimality_worst_residual(
    problem: &QpProblem,
    result: &crate::problem::SolverResult,
    eliminated_cols: &[bool],
) -> f64 {
    let view = ProblemView {
        eliminated_cols,
        ..ProblemView::from_problem(problem)
    };
    let fixed = FixedQx::new(problem, &result.solution);
    worst_at(
        &view,
        result,
        fixed.stationarity(&view, result),
        primal_residual_rel(&view, &result.solution),
    )
}

fn worst_at(
    view: &ProblemView,
    result: &crate::problem::SolverResult,
    stationarity: f64,
    primal: f64,
) -> f64 {
    stationarity
        .max(primal)
        .max(crate::qp::ipm_solver::kkt::bound_violation(
            view.bounds,
            &result.solution,
        ))
        .max(crate::qp::ipm_solver::kkt::complementarity_residual_rel(
            view,
            &result.solution,
            &result.dual_solution,
            &result.bound_duals,
        ))
        .max(
            crate::qp::ipm_solver::kkt::complementarity_componentwise_rel(
                view,
                &result.solution,
                &result.dual_solution,
                &result.bound_duals,
            ),
        )
        .max(kkt_resid::dual_sign_violation(
            view.constraint_types,
            &result.dual_solution,
            view.bounds,
            &result.bound_duals,
        ))
}

/// Q * x_ext: CSC SpMV with TwoFloat solution vector.
fn qx_ext(q: &otspot_num::sparse::CscMatrix, x_ext: &[TwoFloat]) -> Vec<TwoFloat> {
    let n = q.nrows();
    let mut out = vec![TwoFloat::from(0.0); n];
    for col in 0..q.ncols() {
        let xv = x_ext[col];
        for k in q.col_ptr()[col]..q.col_ptr()[col + 1] {
            let row = q.row_ind()[k];
            out[row] += TwoFloat::from(q.values()[k]) * xv;
        }
    }
    out
}

/// A^T * y_ext: CSC transpose SpMV with TwoFloat dual vector.
fn aty_ext(a: &otspot_num::sparse::CscMatrix, y_ext: &[TwoFloat], n: usize) -> Vec<TwoFloat> {
    let mut out = vec![TwoFloat::from(0.0); n];
    if a.nrows() == 0 || y_ext.is_empty() {
        return out;
    }
    for col in 0..a.ncols() {
        for k in a.col_ptr()[col]..a.col_ptr()[col + 1] {
            let row = a.row_ind()[k];
            out[col] += TwoFloat::from(a.values()[k]) * y_ext[row];
        }
    }
    out
}

/// A * x_ext: CSC SpMV with TwoFloat solution vector.
fn ax_ext(a: &otspot_num::sparse::CscMatrix, x_ext: &[TwoFloat]) -> Vec<TwoFloat> {
    if a.nrows() == 0 {
        return Vec::new();
    }
    let mut out = vec![TwoFloat::from(0.0); a.nrows()];
    for col in 0..a.ncols() {
        let xv = x_ext[col];
        for k in a.col_ptr()[col]..a.col_ptr()[col + 1] {
            out[a.row_ind()[k]] += TwoFloat::from(a.values()[k]) * xv;
        }
    }
    out
}

#[cfg(test)]
fn refine_kkt_extended_precision(
    problem: &QpProblem,
    result: &mut crate::problem::SolverResult,
    eliminated_cols: &[bool],
    target_pf: f64,
    opts: &crate::SolverOptions,
) -> usize {
    refine_extended(
        problem,
        result,
        eliminated_cols,
        target_pf,
        opts,
        &mut super::SaddleSystem::new(problem),
        None,
    )
}

/// Extended-precision iterative refinement.
///
/// Maintains (x, y) as TwoFloat vectors and accumulates f64 LDL corrections
/// in extended precision. Returns the number of accepted refinement steps.
///
/// Safety guarantee: the original solution is preserved if extended IR doesn't
/// improve the optimality-classification score
/// `max(stationarity, primal feasibility, bound violation, complementarity, dual sign)`,
/// where complementarity is the max of problem-level and componentwise metrics.
pub(crate) fn refine_extended(
    problem: &QpProblem,
    result: &mut crate::problem::SolverResult,
    eliminated_cols: &[bool],
    target_pf: f64,
    opts: &crate::SolverOptions,
    system: &mut super::SaddleSystem<'_>,
    initial: Option<(FixedQx, f64, f64)>,
) -> usize {
    use crate::problem::ConstraintType;

    if opts.external_stop_requested() {
        return 0;
    }

    let n = problem.num_vars;
    let m = problem.num_constraints;
    if m == 0 || result.solution.len() != n || result.dual_solution.len() != m {
        return 0;
    }
    if n + m > crate::tolerances::LARGE_PROBLEM_THRESHOLD {
        return 0;
    }

    // Exclude FX / eliminated columns from stationarity evaluation.
    let use_elim_mask = eliminated_cols.len() == n;
    let exclude_var: Vec<bool> = (0..n)
        .map(|j| {
            let (lb, ub) = problem.bounds[j];
            if lb.is_finite() && ub.is_finite() && (lb - ub).abs() < FX_TOL {
                return true;
            }
            if use_elim_mask && eliminated_cols[j] {
                return true;
            }
            false
        })
        .collect();

    // Initialize extended-precision solution vectors.
    let mut x_ext: Vec<TwoFloat> = result.solution.iter().map(|&v| TwoFloat::from(v)).collect();
    let mut y_ext: Vec<TwoFloat> = result
        .dual_solution
        .iter()
        .map(|&v| TwoFloat::from(v))
        .collect();

    // Compute residuals using extended-precision x, y.
    let compute_residuals_ext =
        |x_e: &[TwoFloat], y_e: &[TwoFloat], z: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let qx_dd = qx_ext(&problem.q, x_e);
            let aty_dd = aty_ext(&problem.a, y_e, n);
            let bc_vec = kkt_resid::bound_contrib(&problem.bounds, z);

            let mut r_d = vec![0.0_f64; n];
            for j in 0..n {
                if exclude_var[j] {
                    continue;
                }
                let r =
                    qx_dd[j] + TwoFloat::from(problem.c[j]) + aty_dd[j] + TwoFloat::from(bc_vec[j]);
                r_d[j] = f64::from(r);
            }

            let ax_dd = ax_ext(&problem.a, x_e);
            let mut r_p = vec![0.0_f64; m];
            for i in 0..m {
                let raw = f64::from(ax_dd[i] - TwoFloat::from(problem.b[i]));
                #[allow(unreachable_patterns)]
                let v = match problem.constraint_types[i] {
                    ConstraintType::Eq => raw,
                    ConstraintType::Ge if raw < 0.0 => raw,
                    ConstraintType::Le if raw > 0.0 => raw,
                    _ => 0.0,
                };
                r_p[i] = v;
            }

            (r_d, r_p)
        };

    let view = ProblemView {
        eliminated_cols,
        ..ProblemView::from_problem(problem)
    };
    let (fixed, stationarity, primal) = initial.unwrap_or_else(|| {
        let fixed = FixedQx::new(problem, &result.solution);
        let stat = fixed.stationarity(&view, result);
        (fixed, stat, primal_residual_rel(&view, &result.solution))
    });
    let original_score = worst_at(&view, result, stationarity, primal);
    if original_score < target_pf {
        return 0;
    }
    let mut current = result.clone();
    refit_bound_duals_kkt_at(&fixed, problem, &mut current, target_pf);
    let mut score_cur = if current.bound_duals == result.bound_duals {
        original_score
    } else {
        worst_at(&view, &current, fixed.stationarity(&view, &current), primal)
    };
    drop(fixed);
    if score_cur < target_pf {
        result.bound_duals = current.bound_duals;
        return 1;
    }
    let Some(factor) = system.factor(&result.solution, opts) else {
        return 0;
    };
    let mut accepted = 0;
    for _iter in 0..MAX_EXTENDED_ITERS {
        if opts.external_stop_requested() {
            break;
        }
        let (r_d, r_p) = compute_residuals_ext(&x_ext, &y_ext, &current.bound_duals);
        // Build RHS for correction system: [−r_d; −r_p].
        let mut rhs = vec![0.0_f64; n + m];
        for j in 0..n {
            rhs[j] = -r_d[j];
        }
        for i in 0..m {
            rhs[n + i] = -r_p[i];
        }

        // Solve K * [dx; dy] = -[r_d; r_p] in f64.
        let mut sol = vec![0.0_f64; n + m];
        if factor
            .solve_with_deadline(&rhs, &mut sol, opts.deadline)
            .is_err()
        {
            break;
        }
        if any_nonfinite(&sol) {
            break;
        }

        // Accumulate corrections in TwoFloat (the key innovation).
        let mut x_new = x_ext.clone();
        let mut y_new = y_ext.clone();
        for j in 0..n {
            x_new[j] += TwoFloat::from(sol[j]);
            // Clip to bounds in TwoFloat.
            let (lb, ub) = problem.bounds[j];
            let x_f = f64::from(x_new[j]);
            if lb.is_finite() && x_f < lb {
                x_new[j] = TwoFloat::from(lb);
            }
            if ub.is_finite() && x_f > ub {
                x_new[j] = TwoFloat::from(ub);
            }
        }
        for i in 0..m {
            y_new[i] += TwoFloat::from(sol[n + i]);
        }

        // Evaluate new score with refitted bound duals.
        let x_new_f64: Vec<f64> = x_new.iter().map(|&v| f64::from(v)).collect();
        let y_new_f64: Vec<f64> = y_new.iter().map(|&v| f64::from(v)).collect();
        let mut new_result = crate::problem::SolverResult {
            solution: x_new_f64,
            dual_solution: y_new_f64,
            bound_duals: current.bound_duals.clone(),
            ..Default::default()
        };
        let next = FixedQx::new(problem, &new_result.solution);
        refit_bound_duals_kkt_at(&next, problem, &mut new_result, target_pf);

        let score_new = worst_at(
            &view,
            &new_result,
            next.stationarity(&view, &new_result),
            primal_residual_rel(&view, &new_result.solution),
        );

        if !ext_score_made_progress(score_cur, score_new) {
            break;
        }
        x_ext = x_new;
        y_ext = y_new;
        current = new_result;
        accepted += 1;
        score_cur = score_new;
        if score_cur < target_pf {
            break;
        }
    }

    // Every accepted correction strictly lowers the same composite score.
    if accepted > 0 && score_cur < original_score {
        result.solution = current.solution;
        result.dual_solution = current.dual_solution;
        result.bound_duals = current.bound_duals;
        accepted
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{ConstraintType, SolverResult};
    use crate::qp::problem::QpProblem;
    use otspot_num::sparse::CscMatrix;

    fn complementarity(problem: &QpProblem, result: &SolverResult) -> f64 {
        let view = crate::qp::ipm_solver::outcome::ProblemView {
            q: &problem.q,
            a: &problem.a,
            c: &problem.c,
            b: &problem.b,
            bounds: &problem.bounds,
            constraint_types: &problem.constraint_types,
            eliminated_cols: &[],
        };
        crate::qp::ipm_solver::kkt::complementarity_residual_rel(
            &view,
            &result.solution,
            &result.dual_solution,
            &result.bound_duals,
        )
    }

    fn componentwise_complementarity(problem: &QpProblem, result: &SolverResult) -> f64 {
        let view = crate::qp::ipm_solver::outcome::ProblemView {
            q: &problem.q,
            a: &problem.a,
            c: &problem.c,
            b: &problem.b,
            bounds: &problem.bounds,
            constraint_types: &problem.constraint_types,
            eliminated_cols: &[],
        };
        crate::qp::ipm_solver::kkt::complementarity_componentwise_rel(
            &view,
            &result.solution,
            &result.dual_solution,
            &result.bound_duals,
        )
    }

    /// Sentinel: extended-precision IR must reduce the KKT residual on an
    /// ill-conditioned QP where the initial dual has large cancellation error.
    ///
    /// Problem: min 0.5 ||x||^2, s.t. Ax = b, x free.
    ///   A = [[1, 1+d], [1-d, 1]]  with d = 1e-4
    ///   b = [2+d, 2-d]            (x*=[1,1] is primal feasible)
    ///   cond(A A^T) ~ 4/d^4 = 4e16
    ///
    /// True optimal: x=[1,1], y=[-1/d, 1/d]=[-1e4, 1e4].
    ///
    /// Starting point: x=[1,1] (exact primal), y=[-1e4+2, 1e4-2] (dual with O(1) error).
    /// The initial stationarity residual is O(1)/O(1e4) ~ O(1e-4) >> eps=1e-6.
    ///
    /// Extended IR must reduce the residual below 1e-4. The test FAILS if extended IR
    /// is a no-op (returns 0 / no improvement).
    #[test]
    fn extended_ir_reduces_residual_on_ill_conditioned_qp() {
        let d = 1e-4_f64;
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0_f64, 1.0], 2, 2).unwrap();
        // A = [[1, 1+d], [1-d, 1]] in CSC (column-major)
        let a = CscMatrix::from_triplets(
            &[0, 1, 0, 1],                 // row indices
            &[0, 0, 1, 1],                 // col indices
            &[1.0, 1.0 - d, 1.0 + d, 1.0], // values
            2,
            2,
        )
        .unwrap();
        let c = vec![0.0_f64, 0.0];
        let b = vec![2.0 + d, 2.0 - d];
        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 2];
        let ct = vec![ConstraintType::Eq; 2];

        let problem = QpProblem::new(q, c, a, b, bounds, ct).unwrap();

        // Dual with controlled error: y_true = [-1/d, 1/d], perturbed by +2, -2.
        let y_true_0 = -1.0 / d;
        let y_true_1 = 1.0 / d;
        let y_init = vec![y_true_0 + 2.0, y_true_1 - 2.0];

        let mut result = SolverResult {
            solution: vec![1.0, 1.0],
            dual_solution: y_init,
            bound_duals: vec![],
            ..Default::default()
        };

        let view = crate::qp::ipm_solver::outcome::ProblemView {
            q: &problem.q,
            a: &problem.a,
            c: &problem.c,
            b: &problem.b,
            bounds: &problem.bounds,
            constraint_types: &problem.constraint_types,
            eliminated_cols: &[],
        };

        let kkt_before = crate::qp::ipm_solver::kkt::kkt_residual_rel(
            &view,
            &result.solution,
            &result.dual_solution,
            &result.bound_duals,
        );
        assert!(
            kkt_before > 1e-5,
            "fixture: initial KKT residual must be large, got {kkt_before:.3e}"
        );

        let steps = refine_kkt_extended_precision(
            &problem,
            &mut result,
            &[],
            1e-6,
            &crate::qp::test_options(),
        );

        let kkt_after = crate::qp::ipm_solver::kkt::kkt_residual_rel(
            &view,
            &result.solution,
            &result.dual_solution,
            &result.bound_duals,
        );

        assert!(
            steps > 0,
            "extended IR must accept at least one step (steps={steps})"
        );
        assert!(
            kkt_after < kkt_before,
            "extended IR must reduce KKT residual: {kkt_before:.3e} -> {kkt_after:.3e}"
        );
        assert!(
            kkt_after < 1e-5,
            "extended IR must bring residual well below initial {kkt_before:.3e}, got {kkt_after:.3e}"
        );
    }

    /// Safety sentinel: extended IR must NEVER worsen a correct result.
    ///
    /// Start from the exact optimal of a well-conditioned QP. Extended IR
    /// must return 0 steps (already below target) or preserve the solution.
    #[test]
    fn extended_ir_does_not_worsen_exact_optimal() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0_f64, 1.0], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0_f64, 1.0], 1, 2).unwrap();
        let c = vec![0.0_f64, 0.0];
        let b = vec![2.0_f64];
        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 2];
        let ct = vec![ConstraintType::Eq];

        let problem = QpProblem::new(q, c, a, b, bounds, ct).unwrap();

        // Exact optimal: x=[1,1], y=-1.
        let mut result = SolverResult {
            solution: vec![1.0, 1.0],
            dual_solution: vec![-1.0],
            bound_duals: vec![],
            ..Default::default()
        };

        let view = crate::qp::ipm_solver::outcome::ProblemView {
            q: &problem.q,
            a: &problem.a,
            c: &problem.c,
            b: &problem.b,
            bounds: &problem.bounds,
            constraint_types: &problem.constraint_types,
            eliminated_cols: &[],
        };

        let kkt_before = crate::qp::ipm_solver::kkt::kkt_residual_rel(
            &view,
            &result.solution,
            &result.dual_solution,
            &result.bound_duals,
        );

        let _steps = refine_kkt_extended_precision(
            &problem,
            &mut result,
            &[],
            1e-6,
            &crate::qp::test_options(),
        );

        let kkt_after = crate::qp::ipm_solver::kkt::kkt_residual_rel(
            &view,
            &result.solution,
            &result.dual_solution,
            &result.bound_duals,
        );

        assert!(
            kkt_after <= kkt_before + 1e-15,
            "extended IR must not worsen exact optimal: {kkt_before:.3e} -> {kkt_after:.3e}"
        );
    }

    /// Safety-net sentinel for P1: an inactive inequality can receive a large
    /// dual update that improves stationarity while making complementarity much
    /// worse. Such a candidate must be rejected by the same composite residual
    /// used for optimality classification.
    #[test]
    fn extended_ir_rejects_stationarity_gain_that_worsens_inequality_complementarity() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0e-12_f64, 1.0e6], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 2).unwrap();
        let c = vec![-1.0_f64, 0.0];
        let b = vec![100.0_f64];
        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 2];
        let ct = vec![ConstraintType::Le];
        let problem = QpProblem::new(q, c, a, b, bounds, ct).unwrap();

        let mut result = SolverResult {
            solution: vec![0.0, 0.0],
            dual_solution: vec![0.0],
            bound_duals: vec![],
            ..Default::default()
        };
        let original = result.clone();

        let comp_before = complementarity(&problem, &result);
        let worst_before = optimality_worst_residual(&problem, &result, &[]);
        assert_eq!(comp_before, 0.0, "fixture starts complementarity-clean");
        assert!(
            worst_before > 1e-2,
            "fixture must need refinement, got worst={worst_before:.3e}"
        );

        let steps = refine_kkt_extended_precision(
            &problem,
            &mut result,
            &[],
            1e-6,
            &crate::qp::test_options(),
        );

        let comp_after = complementarity(&problem, &result);
        let worst_after = optimality_worst_residual(&problem, &result, &[]);
        assert_eq!(
            steps, 0,
            "candidate that worsens complementarity must be rejected"
        );
        assert_eq!(
            result.solution, original.solution,
            "rejected candidate must restore primal solution"
        );
        assert_eq!(
            result.dual_solution, original.dual_solution,
            "rejected candidate must restore constraint duals"
        );
        assert!(
            comp_after <= comp_before + 1e-15,
            "complementarity must not worsen: {comp_before:.3e} -> {comp_after:.3e}"
        );
        assert!(
            worst_after <= worst_before + 1e-15,
            "composite optimality residual must not worsen: {worst_before:.3e} -> {worst_after:.3e}"
        );
    }

    /// Multi-row P1 sentinel: problem-level complementarity can hide a single
    /// inactive inequality dual when unrelated equality rows make the global
    /// scale large. The safety net must use the componentwise classifier metric
    /// too, so this stationarity-improving candidate is reverted.
    #[test]
    fn extended_ir_rejects_componentwise_complementarity_hidden_by_global_scale() {
        let scale_rows = 24_usize;
        let n = scale_rows + 1;
        let m = scale_rows + 1;
        let big_x = 1.0e6_f64;
        let big_y = 1.0e6_f64;

        let mut q_rows = Vec::with_capacity(n);
        let mut q_cols = Vec::with_capacity(n);
        let mut q_vals = Vec::with_capacity(n);
        q_rows.push(0);
        q_cols.push(0);
        q_vals.push(1.0e-12);
        for j in 1..n {
            q_rows.push(j);
            q_cols.push(j);
            q_vals.push(1.0);
        }
        let q = CscMatrix::from_triplets(&q_rows, &q_cols, &q_vals, n, n).unwrap();

        let mut a_rows = Vec::with_capacity(m);
        let mut a_cols = Vec::with_capacity(m);
        let mut a_vals = Vec::with_capacity(m);
        a_rows.push(0);
        a_cols.push(0);
        a_vals.push(1.0);
        for i in 1..m {
            a_rows.push(i);
            a_cols.push(i);
            a_vals.push(1.0);
        }
        let a = CscMatrix::from_triplets(&a_rows, &a_cols, &a_vals, m, n).unwrap();

        let mut c = vec![-1.0_f64; n];
        let mut b = vec![100.0_f64; m];
        let mut solution = vec![0.0_f64; n];
        let mut dual_solution = vec![0.0_f64; m];
        let mut ct = vec![ConstraintType::Le; m];
        for i in 1..m {
            c[i] = -(big_x + big_y);
            b[i] = big_x;
            solution[i] = big_x;
            dual_solution[i] = big_y;
            ct[i] = ConstraintType::Eq;
        }

        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n];
        let problem = QpProblem::new(q, c, a, b, bounds, ct).unwrap();

        let mut result = SolverResult {
            solution,
            dual_solution,
            bound_duals: vec![],
            ..Default::default()
        };
        let original = result.clone();

        let comp_before = complementarity(&problem, &result);
        let comp_component_before = componentwise_complementarity(&problem, &result);
        let worst_before = optimality_worst_residual(&problem, &result, &[]);
        assert_eq!(comp_before, 0.0, "fixture starts problem-level clean");
        assert_eq!(
            comp_component_before, 0.0,
            "fixture starts componentwise clean"
        );
        assert!(
            worst_before > 1e-1,
            "fixture must need stationarity refinement, got worst={worst_before:.3e}"
        );

        let steps = refine_kkt_extended_precision(
            &problem,
            &mut result,
            &[],
            1e-6,
            &crate::qp::test_options(),
        );

        let comp_after = complementarity(&problem, &result);
        let comp_component_after = componentwise_complementarity(&problem, &result);
        let worst_after = optimality_worst_residual(&problem, &result, &[]);
        assert_eq!(
            steps, 0,
            "candidate hidden by global complementarity scale must be rejected"
        );
        assert_eq!(
            result.solution, original.solution,
            "rejected candidate must restore primal solution"
        );
        assert_eq!(
            result.dual_solution, original.dual_solution,
            "rejected candidate must restore constraint duals"
        );
        assert!(
            comp_after <= comp_before + 1e-15,
            "problem-level complementarity must not worsen: {comp_before:.3e} -> {comp_after:.3e}"
        );
        assert!(
            comp_component_after <= comp_component_before + 1e-15,
            "componentwise complementarity must not worsen: {comp_component_before:.3e} -> {comp_component_after:.3e}"
        );
        assert!(
            worst_after <= worst_before + 1e-15,
            "composite optimality residual must not worsen: {worst_before:.3e} -> {worst_after:.3e}"
        );
    }

    /// Dual-sign sentinel: a Le row can receive a stationarity-improving
    /// negative dual update. Extended IR must reject that candidate because the
    /// adoption score matches optimality classification and includes dual sign.
    #[test]
    fn extended_ir_rejects_candidate_that_worsens_dual_sign() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[0.0_f64], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let c = vec![1.0_f64];
        let b = vec![10.0_f64];
        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY)];
        let ct = vec![ConstraintType::Le];
        let problem = QpProblem::new(q, c, a, b, bounds, ct).unwrap();

        let mut result = SolverResult {
            solution: vec![0.0],
            dual_solution: vec![0.0],
            bound_duals: vec![],
            ..Default::default()
        };
        let original = result.clone();

        let sign_before = kkt_resid::dual_sign_violation(
            &problem.constraint_types,
            &result.dual_solution,
            &problem.bounds,
            &result.bound_duals,
        );
        let worst_before = optimality_worst_residual(&problem, &result, &[]);
        assert_eq!(sign_before, 0.0, "fixture starts dual-sign clean");
        assert!(
            worst_before > 1e-2,
            "fixture must need stationarity refinement, got worst={worst_before:.3e}"
        );

        let steps = refine_kkt_extended_precision(
            &problem,
            &mut result,
            &[],
            1e-6,
            &crate::qp::test_options(),
        );

        let sign_after = kkt_resid::dual_sign_violation(
            &problem.constraint_types,
            &result.dual_solution,
            &problem.bounds,
            &result.bound_duals,
        );
        let worst_after = optimality_worst_residual(&problem, &result, &[]);
        assert_eq!(steps, 0, "wrong-sign dual candidate must be rejected");
        assert_eq!(
            result.solution, original.solution,
            "rejected candidate must restore primal solution"
        );
        assert_eq!(
            result.dual_solution, original.dual_solution,
            "rejected candidate must restore constraint duals"
        );
        assert!(
            sign_after <= sign_before + 1e-15,
            "dual sign must not worsen: {sign_before:.3e} -> {sign_after:.3e}"
        );
        assert!(
            worst_after <= worst_before + 1e-15,
            "composite optimality residual must not worsen: {worst_before:.3e} -> {worst_after:.3e}"
        );
    }

    /// Stall detection: extended IR must terminate when corrections are
    /// at the noise floor.
    #[test]
    fn extended_ir_stall_detection() {
        assert!(
            !ext_score_made_progress(1e-1, 1e-1 - 1e-13),
            "sub-noise-floor drops must be detected as stall"
        );
        assert!(
            ext_score_made_progress(1e-1, 5e-2),
            "large drops must be recognized as progress"
        );
    }
}
