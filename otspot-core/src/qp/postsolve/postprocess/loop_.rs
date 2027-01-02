//! refine 系を組み合わせた KKT 改善ループ。

use crate::qp::postsolve::bound_dual::{project_duals_at, zero_inactive_inequality_duals};
use crate::qp::postsolve::refine::kkt_iterative::refit_bound_duals_kkt_at;
use crate::qp::postsolve::refine::projected_gradient::refine_dual_projected_gradient_at;
use crate::qp::postsolve::refine::worst_active::refine_dual_worst_active_block_at;
use crate::qp::problem::QpProblem;

#[cfg(test)]
pub(crate) fn run_dual_recovery_postprocess(
    problem: &QpProblem,
    view: &crate::qp::ipm_solver::outcome::ProblemView<'_>,
    result: &mut crate::problem::SolverResult,
    opts: &crate::SolverOptions,
    comp_tol: f64,
    threads: usize,
) -> f64 {
    if result.solution.len() != problem.num_vars {
        return f64::INFINITY;
    }
    let qx = crate::qp::postsolve::FixedQx::new(problem, &result.solution);
    run_dual_recovery_postprocess_at(&qx, problem, view, result, opts, comp_tol, threads)
}

pub(crate) fn run_dual_recovery_postprocess_at(
    fixed: &crate::qp::postsolve::FixedQx,
    problem: &QpProblem,
    view: &crate::qp::ipm_solver::outcome::ProblemView<'_>,
    result: &mut crate::problem::SolverResult,
    opts: &crate::SolverOptions,
    comp_tol: f64,
    threads: usize,
) -> f64 {
    let eliminated_cols = view.eliminated_cols;
    let pre_cleanup = result.clone();
    let kkt_before_cleanup = fixed.stationarity(view, result);
    zero_inactive_inequality_duals(problem, result);
    project_duals_at(fixed, problem, result);
    refine_dual_projected_gradient_at(
        fixed,
        problem,
        result,
        eliminated_cols,
        opts.deadline,
        threads,
    );
    refine_dual_worst_active_block_at(fixed, problem, result, eliminated_cols, opts);

    let pre_z = result.bound_duals.clone();
    let pre_refit_kkt = fixed.stationarity(view, result);
    refit_bound_duals_kkt_at(fixed, problem, result, comp_tol);
    let post_refit_kkt = fixed.stationarity(view, result);
    let kkt_after_cleanup = if post_refit_kkt > pre_refit_kkt {
        result.bound_duals = pre_z;
        pre_refit_kkt
    } else {
        post_refit_kkt
    };
    if kkt_after_cleanup > kkt_before_cleanup {
        *result = pre_cleanup;
        kkt_before_cleanup
    } else {
        kkt_after_cleanup
    }
}
