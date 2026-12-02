//! QP ソルバー: min 1/2 x'Qx + c'x  s.t. Ax (≤|=|≥) b, lb ≤ x ≤ ub
//! (OSQP/qpOASES 標準の「1/2 あり」規約)

pub(crate) mod aat;
pub mod certificate;
/// P0 timing/attempt diagnostics (dev-bin 可視、求解の公開契約ではない)。
pub mod diagnostics;
pub mod global;
pub(crate) mod ipm_core;
pub mod ipm_solver;
pub mod kkt_resid;
pub(crate) mod lp_dispatch;
pub mod multistart;
pub(crate) mod postsolve;
mod problem;
pub mod qcqp_route;
pub use global::{solve_qp_global, solve_qp_global_with_stats, GlobalStats};
#[doc(hidden)]
/// Returns `true` when an LP of size `(n, m)` will be routed via IPM-first
/// in `solve_as_lp` (used by diagnostic tests for routing assertions).
pub(crate) use lp_dispatch::solve_as_lp;
pub(crate) use postsolve::bound_dual::{
    project_duals_from_singleton_columns, remap_bound_duals_to_orig, zero_inactive_inequality_duals,
};
#[cfg(test)]
pub(crate) use postsolve::postprocess::compute_lsq_dual_y;
pub(crate) use postsolve::refine::kkt_iterative::{
    refine_kkt_extended_precision, refine_kkt_iterative, refit_bound_duals_kkt,
};
pub(crate) use postsolve::refine::lsq::{refine_dual_lsq, refine_dual_lsq_irls};
pub(crate) use postsolve::refine::primal_lsq::refine_primal_lsq;
pub(crate) use postsolve::refine::projected_gradient::refine_dual_projected_gradient;
pub(crate) use postsolve::refine::worst_active::refine_dual_worst_active_block;
pub use problem::{QcqpMatrix, QpProblem, QpProblemError, QpWarmStart};

use crate::options::SolverOptions;
use crate::problem::SolverResult;
#[cfg(test)]
use otspot_num::sparse::CscMatrix;

/// Q (上三角 CSC) が PSD か。n>CHECK_SIZE_LIMIT は O(n³) を避けスキップ (true 返却)。
/// 対角負値は ‖Q‖_max 相対許容、Cholesky regularization は QPS 6 桁丸めを救う。
#[cfg(test)]
pub(crate) fn check_q_positive_semidefinite(q: &CscMatrix) -> bool {
    let n = q.nrows();
    if n == 0 {
        return true;
    }

    let mut q_abs_max = 0.0_f64;
    for &v in q.values().iter() {
        let a = v.abs();
        if a > q_abs_max {
            q_abs_max = a;
        }
    }

    const QPS_NEG_TOL_RATIO: f64 = 1e-6;
    let neg_tol = (q_abs_max * QPS_NEG_TOL_RATIO).max(1e-12);
    for col in 0..n {
        for k in q.col_ptr()[col]..q.col_ptr()[col + 1] {
            if q.row_ind()[k] == col && q.values()[k] < -neg_tol {
                return false;
            }
        }
    }

    const CHECK_SIZE_LIMIT: usize = 1000;
    if n > CHECK_SIZE_LIMIT {
        return true;
    }

    const CHOL_EPS_RATIO: f64 = 1e-4;
    let eps = (q_abs_max * CHOL_EPS_RATIO).max(1e-8);

    let mut a = vec![0.0f64; n * n];
    for col in 0..n {
        for k in q.col_ptr()[col]..q.col_ptr()[col + 1] {
            let row = q.row_ind()[k];
            if row <= col {
                let v = q.values()[k];
                a[row * n + col] = v;
                if row != col {
                    a[col * n + row] = v;
                }
            }
        }
    }
    for i in 0..n {
        a[i * n + i] += eps;
    }

    // 密 L L^T 分解。負ピボット → non-PSD。
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d <= 0.0 {
            return false;
        }
        let sqrt_d = d.sqrt();
        a[j * n + j] = sqrt_d;
        for i in (j + 1)..n {
            let mut l_ij = a[i * n + j];
            for k in 0..j {
                l_ij -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = l_ij / sqrt_d;
        }
    }
    true
}

/// QP をデフォルト設定で解く。
pub fn solve_qp(problem: &QpProblem) -> SolverResult {
    solve_qp_with(problem, &SolverOptions::default())
}

/// Required stack size for the QP solver thread (8 MiB).
///
/// faer supernodal Cholesky requires more stack than Rust's default 2 MiB thread stack
/// on large problems (e.g. BOYD1, n=93261). Callers spawning solver threads should
/// use this constant to ensure no stack overflow.
#[doc(hidden)]
pub const SOLVE_STACK_SIZE: usize = 8 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    /// [`solve_qp_with`] の solver thread spawn に対する test 専用障害注入。
    /// `true` の間、spawn は OS に拒否されたものとして扱う (本番コードには
    /// コストを与えない)。`thread_local` は並列テストが互いの状態を壊さない
    /// ため (`mip::parallel::SPAWN_FAIL_AFTER` と同一の動機)。
    static SOLVER_SPAWN_FAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// QP をカスタム設定で解く (8 MB scoped thread で stack overflow を防ぐ)。
///
/// `options.multistart.is_some() && n_starts >= 2` のとき multi-start に委譲する。
/// multistart 内部の各 solve は同じ entry に戻るが options.multistart を None に剥がして
/// 再入を断ち切る。
///
/// Returns [`crate::SolveStatus::NumericalError`] immediately if `options` fails
/// validation (invalid tolerance, zero threads, etc.). Returns
/// [`crate::SolveStatus::ResourceExhausted`] when the OS refuses to create the
/// solver thread (`RLIMIT_NPROC`, pid cgroup cap, stack memory shortfall) — a
/// resource shortfall, not a numerical breakdown.
pub fn solve_qp_with(problem: &QpProblem, options: &SolverOptions) -> SolverResult {
    if options.validate().is_err() {
        return SolverResult::numerical_error();
    }
    if let Some(cfg) = options.multistart.as_ref() {
        if cfg.n_starts >= 2 {
            return multistart::solve_qp_multistart(problem, options, cfg);
        }
    }
    #[cfg(test)]
    let inject_spawn_failure = SOLVER_SPAWN_FAIL.with(|f| f.get());
    #[cfg(not(test))]
    let inject_spawn_failure = false;

    std::thread::scope(|s| {
        let spawned = if inject_spawn_failure {
            Err(std::io::Error::other(
                "injected QP solver thread spawn failure",
            ))
        } else {
            std::thread::Builder::new()
                .stack_size(SOLVE_STACK_SIZE)
                .spawn_scoped(s, || {
                    let r = dispatch_solve_qp(problem, options);
                    // 診断スナップショットは solve 完了スレッド (この scoped thread) の
                    // TLS に載る。スレッド消滅前に caller 側へ引き継ぐ。
                    (r, diagnostics::last_qp_solve_diagnostics())
                })
        };
        match spawned {
            Ok(handle) => {
                // worker 内 panic は solve 本体の invariant 違反なので propagate の
                // ままにする (OS 資源不足との区別は `mip::parallel` の確立前例と同様)。
                let (result, diag) = handle.join().expect("QP solver thread panicked");
                diagnostics::publish_last_qp_solve_diagnostics(diag);
                result
            }
            Err(_) => {
                // 生成失敗したので solve は一度も走っていない。LAST を「直に見た
                // solve の診断」とする契約 (diagnostics.rs) に従い None を publish
                // し、前 solve の診断の誤帰属を防ぐ。
                diagnostics::publish_last_qp_solve_diagnostics(None);
                SolverResult {
                    status: crate::problem::SolveStatus::ResourceExhausted,
                    objective: f64::INFINITY,
                    ..SolverResult::default()
                }
            }
        }
    })
}

/// Q=0 forwards to the LP entry (kept for backward compat — callers
/// should prefer `crate::lp::solve_lp_with` directly); Q≠0 goes to IPPMM.
///
/// QCQP (non-empty `quadratic_constraints`) routes to the conic bridge —
/// see [`qcqp_route::solve_qcqp_via_conic`]. `QpProblem` never carries
/// integrality information, so this dispatch only ever sees continuous
/// problems; mixed-integer QCQP is out of scope here.
fn dispatch_solve_qp(problem: &QpProblem, options: &SolverOptions) -> SolverResult {
    use crate::problem::{SolveRoute, SolveStatus};
    // Materialize timeout_secs → deadline HERE so the deadline_triggered clock
    // check below sees the deadline the solve ran against (all three branches
    // resolve timeout_secs to the same derived deadline internally).
    let materialized = options.materialize_deadline();
    let options = materialized.as_ref().unwrap_or(options);
    // Presolve-independent bound-consistency guard: an empty box (lb > ub) is
    // trivially infeasible and must be reported before any branch, since the QP
    // IPM initial point assumes lb <= ub (midpoint / clamp) and presolve — the
    // only other detector — is skipped for large problems or when disabled.
    if crate::problem::first_infeasible_bound(&problem.bounds).is_some() {
        let mut result = SolverResult::infeasible();
        result.stats.route = if problem.has_qcqp_constraints() {
            SolveRoute::ConicQcqpConvex
        } else if problem.is_zero_q() {
            SolveRoute::LpForwardedFromQp
        } else {
            SolveRoute::QpIpm
        };
        return result;
    }
    if problem.has_qcqp_constraints() {
        return qcqp_route::solve_qcqp_via_conic(problem, options);
    }
    if problem.is_zero_q() {
        return solve_as_lp(problem, options);
    }
    let mut result = ipm_solver::solve_ipm(problem, options);
    result.stats.route = SolveRoute::QpIpm;
    result.stats.deadline_triggered =
        matches!(result.status, SolveStatus::Timeout) && options.external_stop_requested();
    result
}

pub(crate) use crate::tolerances::FX_TOL;

#[cfg(test)]
mod tests;
