//! Conic optimization (SOCP/QCQP, incl. mixed-integer). [`solve_socp`] solves
//! the standard primal form `min c^T x  s.t.  A x = b,  G x + s = h, s in K`,
//! with cone `K = R_+^l x Q_{m_1} x ... x Q_{m_k}` (`Q_m = {(t,u): ||u|| <= t}`)
//! — rows ordered `l` orthant rows then each SOC block (`cone.soc`).

mod cone;
mod equil;
mod ipm;
mod kkt;
mod misocp;
mod nonconvex;
mod optimality;
mod qcqp;
mod qcqp_classify;
mod qcqp_fbbt;
#[cfg(test)]
mod tests;

pub use misocp::{
    solve_miqcp, solve_miqcp_with_context, solve_misocp, solve_misocp_with_context, BbOptions,
    MisocpProblem, MisocpResult,
};
#[cfg(test)]
pub(crate) use nonconvex::solve_global_compact_qcqp;
pub use nonconvex::{
    solve_global_miqcp, solve_global_miqcp_with_context, solve_global_qcqp,
    solve_global_qcqp_with_context, GQuadConstraint, GlobalOptions, GlobalResult, GlobalSeed,
    NonconvexQcqp,
};
pub(crate) use nonconvex::{solve_projected_compact_qcqp, CompactRow, GlobalProblem};
pub use qcqp::{
    qcqp_from_qp_problem, solve_qcqp, solve_qcqp_with_context, solve_qp_problem_as_qcqp,
    solve_qp_problem_as_qcqp_with_context, to_conic, QcqpProblem, QcqpResult, QuadConstraint,
};
pub(crate) use qcqp::{qcqp_matrix_to_csc, solve_qp_problem_as_qcqp_in_context};
pub(crate) use qcqp_classify::effective_rows;
pub use qcqp_classify::{
    classify_bound_requirements, effective_bound_requirement, require_finite_bounds,
    BoundRequirement,
};
pub(crate) use qcqp_classify::{
    coo_quad_row_diag_support, effective_bound_requirement_from_coo,
    require_finite_bounds_from_coo, CooQuadRow,
};
pub(crate) use qcqp_fbbt::derive_box;
pub use qcqp_fbbt::{derive_root_box, RootFbbtBox, ROOT_FBBT_MAX_ROUNDS, ROOT_FBBT_ULP_SLACK};

use crate::problem::SolveStatus;
use otspot_num::sparse::CscMatrix;

#[cfg(test)]
thread_local! {
    /// Test-only cancel injection for `solve_socp`'s post-unscale backstop:
    /// counts calls to `test_maybe_cancel_after_ipm_solve`
    /// (invoked right after `ipm::solve` returns, before
    /// `Equilibrator::unscale_result`); once the count reaches
    /// `CANCEL_AFTER_POST_SOLVE_COMMIT`, flips the real `cancel_flag`
    /// `AtomicBool` a test threads through `ConicOptions::cancel_flag`, so
    /// the backstop's `opts.stop_requested()` observes a freshly-fired
    /// cancellation from within the equilibration/unscale window, without
    /// racing wall-clock time. Mirrors `misocp::DEADLINE_AFTER_NODE`'s
    /// fault-injection pattern.
    static POST_SOLVE_COMMIT_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CANCEL_AFTER_POST_SOLVE_COMMIT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn test_maybe_cancel_after_ipm_solve(opts: &ConicOptions) {
    let count = POST_SOLVE_COMMIT_COUNT.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if CANCEL_AFTER_POST_SOLVE_COMMIT.with(std::cell::Cell::get) == Some(count) {
        if let Some(flag) = &opts.cancel_flag {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Cone specification: nonnegative orthant of dimension `l`, then SOCs with dims in `soc`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConeSpec {
    /// Dimension of the leading nonnegative orthant `R_+^l`.
    pub l: usize,
    /// Dimensions of the second-order cones (each `>= 1`).
    pub soc: Vec<usize>,
}

impl ConeSpec {
    /// Total dimension of the cone (number of conic rows).
    pub fn dim(&self) -> usize {
        self.l + self.soc.iter().sum::<usize>()
    }

    /// Barrier degree `nu = l + (number of second-order cones)`.
    pub fn degree(&self) -> usize {
        self.l + self.soc.len()
    }
}

/// A second-order cone program in standard conic form.
#[derive(Debug, Clone)]
pub struct ConicProblem {
    /// Objective coefficients (length `n`).
    pub c: Vec<f64>,
    /// Equality matrix `A` (`p x n`); use zero rows when there are no equalities.
    pub a: CscMatrix,
    /// Equality right-hand side (length `p`).
    pub b: Vec<f64>,
    /// Conic inequality matrix `G` (`m x n`), `m == cone.dim()`.
    pub g: CscMatrix,
    /// Conic right-hand side (length `m`).
    pub h: Vec<f64>,
    /// Cone specification.
    pub cone: ConeSpec,
}

impl ConicProblem {
    /// Number of variables `n`.
    pub fn n(&self) -> usize {
        self.c.len()
    }
    /// Number of equality rows `p`.
    pub fn p(&self) -> usize {
        self.b.len()
    }
    /// Number of conic rows `m`.
    pub fn m(&self) -> usize {
        self.h.len()
    }

    /// Validate dimensional consistency and finiteness.
    ///
    /// Column counts are checked unconditionally even with zero rows (a
    /// mismatched `A` there previously reached a `debug_assert_eq!` panic
    /// deeper in the KKT solve; PR #25 review 36).
    pub fn validate(&self) -> Result<(), String> {
        if self.a.ncols() != self.n() {
            return Err("A column count != n".into());
        }
        if self.g.ncols() != self.n() {
            return Err("G column count != n".into());
        }
        if self.a.nrows() != self.p() {
            return Err("A row count != b length".into());
        }
        if self.g.nrows() != self.m() {
            return Err("G row count != h length".into());
        }
        if self.cone.dim() != self.m() {
            return Err("cone dim != m".into());
        }
        for &d in &self.cone.soc {
            if d == 0 {
                return Err("second-order cone dim must be >= 1".into());
            }
        }
        find_non_finite("c", &self.c)?;
        find_non_finite("b", &self.b)?;
        find_non_finite("h", &self.h)?;
        find_non_finite("A", self.a.values())?;
        find_non_finite("G", self.g.values())?;
        Ok(())
    }
}

/// Returns `Err` naming the first non-finite (NaN/±inf) entry of `xs`, if any.
fn find_non_finite(field: &str, xs: &[f64]) -> Result<(), String> {
    if let Some((i, v)) = xs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!("{field}[{i}] is not finite: {v}"));
    }
    Ok(())
}

/// Result of a conic solve. On `ResourceExhausted`, all four candidate vectors are empty.
#[derive(Debug, Clone)]
pub struct ConicResult {
    /// Solve status.
    pub status: SolveStatus,
    /// Primal objective `c^T x`.
    pub objective: f64,
    /// Primal solution `x` (length `n`).
    pub x: Vec<f64>,
    /// Equality dual `y` (length `p`).
    pub y: Vec<f64>,
    /// Conic dual `z` (length `m`), lies in the dual cone (self-dual here).
    pub z: Vec<f64>,
    /// Conic slack `s = h - G x` (length `m`), lies in `K`.
    pub s: Vec<f64>,
    /// Iterations performed.
    pub iterations: usize,
    /// Final `(primal_res, dual_res, duality_gap)` relative metrics.
    pub residuals: (f64, f64, f64),
    /// Unboundedness certificate: improving ray `d` with `A d ≈ 0`, `-G d ∈
    /// K` (asymptotically), `c^T d < 0`. `Some` only when `status == Unbounded`.
    pub primal_ray: Option<Vec<f64>>,
    /// Farkas infeasibility certificate `(y,z)`: `A^T y + G^T z ≈ 0`, `z ∈
    /// K^*`, `b^T y + h^T z < 0`. `Some` only when `status == Infeasible`.
    pub infeas_cert: Option<(Vec<f64>, Vec<f64>)>,
}

/// Default IPM iteration budget for a from-scratch conic solve (PR #25 review
/// #27). The conic IPM is a single Mehrotra predictor-corrector attempt with
/// no equivalent to the QP path's multi-attempt retry loop: when the caller
/// leaves `IpmOptions::max_iter` at its `usize::MAX` default,
/// `qp::ipm_solver::attempt` runs up to ~10 restart attempts (different Ruiz/
/// tightening combinations) each capped at `MAX_ITER_PER_ATTEMPT = 500`
/// iterations — a ~5,000-iteration practical ceiling, with the wall-clock
/// deadline as the actual guard for hard problems. The old default of `100`
/// was far below that ceiling: a hard QCQP/SOCP needing more than 100
/// iterations hit `MaxIterations` here while the identical problem solved
/// through the QP path kept going. This matches that practical ceiling
/// instead, so the conic IPM gets comparable room to converge while
/// `stop_requested` (checked every iteration, see
/// `ConicOptions::stop_requested`) stays the primary guard and this remains
/// only a finite safety net when no deadline is set.
pub const DEFAULT_CONIC_MAX_ITER: usize = 5_000;

/// Options controlling the conic interior-point solver.
#[derive(Debug, Clone)]
pub struct ConicOptions {
    /// Convergence tolerance on relative primal/dual residual and gap.
    pub tol: f64,
    /// Maximum interior-point iterations. Default: [`DEFAULT_CONIC_MAX_ITER`]
    /// -- the wall-clock `deadline`/`cancel_flag` (checked every iteration via
    /// `stop_requested`) is the primary guard for a hard problem, not this cap.
    pub max_iter: usize,
    /// Fraction-to-boundary step damping (`(0,1)`).
    pub step_frac: f64,
    /// Wall-clock deadline, checked once per IPM iteration or B&B node; `None` disables it.
    pub deadline: Option<std::time::Instant>,
    /// Shared cancellation flag mirroring `SolverOptions::cancel_flag`. The
    /// IPM iteration loop checks this alongside `deadline` (see
    /// `stop_requested`) so a flag fired from another thread stops a
    /// solve already in flight, not only one that starts after the flag is
    /// already set. `None` disables it (default).
    pub cancel_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Additional live cancellation sources inherited from [`otspot_num::SolveContext`].
    #[doc(hidden)]
    pub extra_cancel_flags: Vec<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Default for ConicOptions {
    fn default() -> Self {
        Self {
            tol: 1e-9,
            max_iter: DEFAULT_CONIC_MAX_ITER,
            step_frac: 0.99,
            deadline: None,
            cancel_flag: None,
            extra_cancel_flags: Vec::new(),
        }
    }
}

impl ConicOptions {
    /// Validate option ranges the IPM assumes but never checks itself.
    ///
    /// `max_iter == 0` is deliberately **not** rejected: it is a legitimate
    /// (if extreme) budget, used by tests to force an immediate
    /// `MaxIterations` without a certificate (see
    /// `misocp_unresolved_nodes_do_not_prove_infeasibility`).
    pub fn validate(&self) -> Result<(), String> {
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(format!("tol must be finite and > 0, got {}", self.tol));
        }
        if !self.step_frac.is_finite() || self.step_frac <= 0.0 || self.step_frac >= 1.0 {
            return Err(format!(
                "step_frac must be finite and in (0, 1), got {}",
                self.step_frac
            ));
        }
        Ok(())
    }

    /// Whether an external stop condition fired: wall-clock deadline expired
    /// or the cancel flag was set. Mirrors
    /// `SolverOptions::external_stop_requested` for the conic IPM loop.
    pub(crate) fn stop_requested(&self) -> bool {
        self.deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
            || self
                .cancel_flag
                .as_ref()
                .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
            || self
                .extra_cancel_flags
                .iter()
                .any(|f| f.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Build a [`otspot_num::ScopeBudget`] reflecting this option set's
    /// deadline and iteration (`max_iter`) budget.
    pub fn to_scope_budget(&self) -> otspot_num::ScopeBudget {
        let mut budget = otspot_num::ScopeBudget::new().with_work_limit(self.max_iter as u64);
        if let Some(deadline) = self.deadline {
            budget = budget.with_deadline(deadline);
        }
        budget
    }

    /// Create a root [`otspot_num::SolveContext`] backed by [`otspot_num::SystemClock`]
    /// from these conic options (issue 125).
    pub fn to_solve_context(&self) -> otspot_num::SolveContext {
        self.to_solve_context_with_clock(std::sync::Arc::new(otspot_num::SystemClock))
    }

    /// Create a root [`otspot_num::SolveContext`] with an explicit clock.
    pub fn to_solve_context_with_clock(
        &self,
        clock: std::sync::Arc<dyn otspot_num::Clock>,
    ) -> otspot_num::SolveContext {
        otspot_num::SolveContext::root_with_cancel_flags(
            self.to_scope_budget()
                .project_system_deadline(clock.as_ref()),
            clock,
            self.cancel_flag.clone(),
            &self.extra_cancel_flags,
        )
    }

    /// Derive a child [`otspot_num::SolveContext`] under `parent`, strictly
    /// bounded by both `parent` and `self` (issue 125).
    pub fn child_context(&self, parent: &otspot_num::SolveContext) -> otspot_num::SolveContext {
        parent.child_from_system_budget(
            self.to_scope_budget(),
            self.cancel_flag
                .iter()
                .chain(&self.extra_cancel_flags)
                .cloned(),
        )
    }

    /// Project a [`otspot_num::SolveContext`] onto a cloned [`ConicOptions`]
    /// without ever widening or resetting parent budgets (issue 125).
    /// Use [`solve_socp_with_context`] for live work, worker and KKT memory accounting.
    pub fn with_context(&self, ctx: &otspot_num::SolveContext) -> Self {
        let mut out = self.clone();

        out.deadline = match (self.deadline, ctx.system_deadline()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };

        if let Some(rem) = ctx.remaining_work() {
            let rem_usize = usize::try_from(rem).unwrap_or(usize::MAX);
            out.max_iter = self.max_iter.min(rem_usize);
        }

        if out.cancel_flag.is_none() {
            out.cancel_flag = Some(ctx.local_cancel_flag());
        }
        for flag in ctx.all_cancel_flags() {
            let dup_primary = out
                .cancel_flag
                .as_ref()
                .is_some_and(|f| std::sync::Arc::ptr_eq(f, &flag));
            let dup_extra = out
                .extra_cancel_flags
                .iter()
                .any(|f| std::sync::Arc::ptr_eq(f, &flag));
            if !dup_primary && !dup_extra {
                out.extra_cancel_flags.push(flag);
            }
        }

        out
    }
}

/// Solve a second-order cone program in standard form.
///
/// Equilibrates the data first (cone-block-respecting Ruiz scaling) so the
/// IPM sees well-conditioned magnitudes, then maps the
/// solution/duals/certificates back to `problem`'s original space. Exact up
/// to rounding — changes neither optimum nor feasible set.
pub fn solve_socp(problem: &ConicProblem, opts: &ConicOptions) -> ConicResult {
    solve_socp_with_context(problem, opts, &opts.to_solve_context())
}

impl ConicOptions {
    /// Root for a search or convex-to-global fallback. The IPM iteration
    /// cap applies separately to each relaxation, not to the entire tree.
    pub fn search_context(&self) -> otspot_num::SolveContext {
        otspot_num::SolveContext::root_with_cancel_flags(
            otspot_num::ScopeBudget {
                memory_limit_bytes: Some(
                    otspot_num::linalg::kkt_solver::DEFAULT_MEMORY_BUDGET_BYTES,
                ),
                deadline: self.deadline,
                ..Default::default()
            },
            std::sync::Arc::new(otspot_num::SystemClock),
            self.cancel_flag.clone(),
            &self.extra_cancel_flags,
        )
    }

    // Acquire one worker for the whole call. Nested LP and IPM solves
    // borrow that lease and charge the same live parent.
    fn admit(
        &self,
        parent: &otspot_num::SolveContext,
    ) -> Result<(Self, crate::SolverOptions), SolveStatus> {
        self.validate().map_err(SolveStatus::NotSupported)?;
        let control = crate::SolverOptions {
            threads: 1,
            deadline: self.deadline,
            cancel_flag: self.cancel_flag.clone(),
            extra_cancel_flags: self.extra_cancel_flags.clone(),
            ..Default::default()
        }
        .with_context(parent)
        .map_err(SolveStatus::from_stop_reason)?;
        Ok((self.with_context(parent), control))
    }
}

/// Solve with the parent's live cancellation, deadline and iteration limits.
/// LDL charges the parent memory budget for factorization, solves and verification.
pub fn solve_socp_with_context(
    problem: &ConicProblem,
    opts: &ConicOptions,
    parent: &otspot_num::SolveContext,
) -> ConicResult {
    match opts.admit(parent) {
        Ok((opts, control)) => solve_socp_in_context(problem, &opts, control.kkt_context()),
        Err(status) => invalid_result(
            problem,
            problem
                .validate()
                .err()
                .map(SolveStatus::NotSupported)
                .unwrap_or(status),
        ),
    }
}

fn timed_out(memory: &otspot_num::SolveContext) -> bool {
    matches!(
        memory.check_cancel_and_deadline(),
        Err(otspot_num::StopReason::Cancelled | otspot_num::StopReason::DeadlineExceeded)
    )
}

fn solve_socp_in_context(
    problem: &ConicProblem,
    opts: &ConicOptions,
    memory: otspot_num::SolveContext,
) -> ConicResult {
    // Validate before equilibrating: the Ruiz sweeps assume `validate()`'s
    // shape invariants, so reject an invalid problem here (ipm::solve keeps
    // its own guard as second line of defense).
    if let Err(e) = problem.validate() {
        return invalid_result(problem, SolveStatus::NotSupported(e));
    }
    if let Err(e) = opts.validate() {
        return invalid_result(problem, SolveStatus::NotSupported(e));
    }
    // Check the stop condition before paying for equilibration (`O(EQUIL_SWEEPS
    // * nnz)` Ruiz sweeps) and `ipm::solve`'s KKT symbolic factorization: an
    // already-expired deadline or a preset cancel flag must return `Timeout`
    // immediately, not after that up-front work runs on data nobody will use
    // (PR #25 review: on a 2M-variable orthant problem this up-front work
    // alone measured multi-second wall time before this check existed).
    if opts.stop_requested() || timed_out(&memory) {
        return invalid_result(problem, SolveStatus::Timeout);
    }
    if memory.remaining_work() == Some(0) {
        return invalid_result(problem, SolveStatus::MaxIterations);
    }
    let eq = equil::Equilibrator::compute(problem);
    let scaled = eq.scale_problem(problem);
    let res = ipm::solve_in_context(&scaled, opts, true, memory.clone(), (problem, &eq));
    #[cfg(test)]
    test_maybe_cancel_after_ipm_solve(opts);
    let mut res = eq.unscale_result(problem, opts.tol, res);
    // API 境界 backstop: equilibration/unscale/再検証
    // (`unscale_result`) は `ipm::solve` 内の受理直前チェックより後の、追加の
    // 実処理時間を持つ窓 -- ここで外部停止が観測されていれば、certificate が
    // original-space 再検証を通っていても Timeout を優先する (正直化: 検証済み
    // 証明を捨てる保守的選択)。親の時計も結果確定まで監視する。
    // A committed optimum remains valid when cancellation arrives during unscaling.
    if res.status != SolveStatus::Optimal && (opts.stop_requested() || timed_out(&memory)) {
        res.status = SolveStatus::Timeout;
        res.primal_ray = None;
        res.infeas_cert = None;
    }
    // Canonicalize only statuses whose `x` is not a usable iterate
    // (PR #25 review 40): `Infeasible` -> `+inf`, `Unbounded` -> `-inf`.
    // Inconclusive statuses keep `dot(c, x)` of the real iterate in `res.x`;
    // `NotSupported` keeps its `NaN`.
    res.objective = match res.status {
        SolveStatus::ResourceExhausted => {
            res.x.clear();
            res.y.clear();
            res.z.clear();
            res.s.clear();
            res.primal_ray = None;
            res.infeas_cert = None;
            f64::INFINITY
        }
        SolveStatus::Infeasible => f64::INFINITY,
        SolveStatus::Unbounded => f64::NEG_INFINITY,
        _ => res.objective,
    };
    res
}

/// `ConicResult` for a problem/options pair that failed validation, before
/// any solve is attempted. Mirrors `ipm::solve`'s own `failed()` (private to
/// that module) so `solve_socp` can reject invalid shapes up front, ahead of
/// equilibration's row/col sweeps.
fn invalid_result(problem: &ConicProblem, status: SolveStatus) -> ConicResult {
    let (n, p, m, objective) = if status == SolveStatus::ResourceExhausted {
        (0, 0, 0, f64::INFINITY)
    } else {
        (problem.n(), problem.p(), problem.m(), f64::NAN)
    };
    ConicResult {
        status,
        objective,
        x: vec![0.0; n],
        y: vec![0.0; p],
        z: vec![0.0; m],
        s: vec![0.0; m],
        iterations: 0,
        residuals: (0.0, 0.0, 0.0),
        primal_ray: None,
        infeas_cert: None,
    }
}

#[cfg(test)]
mod context_bridge_tests {
    use super::*;
    use otspot_num::{MockClock, ScopeBudget, SolveContext, StopReason};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    fn min_x_at_least_one() -> ConicProblem {
        ConicProblem {
            c: vec![1.],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::from_triplets(&[0], &[0], &[-1.], 1, 1).unwrap(),
            h: vec![-1.],
            cone: ConeSpec { l: 1, soc: vec![] },
        }
    }

    #[test]
    fn post_ipm_cancel_keeps_committed_socp_optimum() {
        let flag = Arc::new(AtomicBool::new(false));
        let opts = ConicOptions {
            cancel_flag: Some(flag.clone()),
            ..Default::default()
        };
        POST_SOLVE_COMMIT_COUNT.set(0);
        CANCEL_AFTER_POST_SOLVE_COMMIT.set(Some(1));
        let result = solve_socp(&min_x_at_least_one(), &opts);
        CANCEL_AFTER_POST_SOLVE_COMMIT.set(None);
        assert!(flag.load(Ordering::Acquire));
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.objective - 1.).abs() <= opts.tol * (1. + result.objective.abs()));
    }

    #[test]
    fn socp_context_projects_remaining_time_across_clock_origins() {
        #[derive(Debug)]
        struct FixedClock(std::time::Instant);
        impl otspot_num::Clock for FixedClock {
            fn now(&self) -> std::time::Instant {
                self.0
            }
        }
        let now = std::time::Instant::now();
        let timeout = Duration::from_secs(60);
        let problem = min_x_at_least_one();
        for origin in [now - 2 * timeout, now + 2 * timeout] {
            let parent = SolveContext::root_with_clock(
                ScopeBudget::new().with_timeout(timeout),
                Arc::new(FixedClock(origin)),
                None,
            );
            let mut opts = ConicOptions {
                deadline: Some(now + timeout),
                ..Default::default()
            };
            let result = solve_socp_with_context(&problem, &opts, &parent);
            assert_eq!(result.status, SolveStatus::Optimal);
            opts.deadline = Some(now);
            let expired = solve_socp_with_context(&problem, &opts, &parent);
            assert_eq!(expired.status, SolveStatus::Timeout);
            assert_eq!(expired.iterations, 0);
        }
    }

    #[test]
    fn context_deadline_during_ldl_reservation_returns_timeout() {
        #[derive(Debug)]
        struct ExpireOnReservation {
            start: std::time::Instant,
            parent: std::sync::Weak<SolveContext>,
        }
        impl otspot_num::Clock for ExpireOnReservation {
            fn now(&self) -> std::time::Instant {
                if self
                    .parent
                    .upgrade()
                    .is_some_and(|p| p.memory_peak_bytes() != 0)
                {
                    self.start + Duration::from_secs(60)
                } else {
                    self.start
                }
            }
        }
        let parent = Arc::new_cyclic(|weak| {
            SolveContext::root_with_clock(
                ScopeBudget::new().with_timeout(Duration::from_secs(60)),
                Arc::new(ExpireOnReservation {
                    start: std::time::Instant::now(),
                    parent: weak.clone(),
                }),
                None,
            )
        });
        let problem = ConicProblem {
            c: vec![1.],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::from_triplets(&[0], &[0], &[-1.], 1, 1).unwrap(),
            h: vec![-1.],
            cone: ConeSpec { l: 1, soc: vec![] },
        };
        let result = solve_socp_with_context(&problem, &ConicOptions::default(), &parent);
        assert!(parent.memory_peak_bytes() > 0);
        assert_eq!(parent.memory_used_bytes(), 0);
        assert_eq!(result.status, SolveStatus::Timeout);
        assert!(result.infeas_cert.is_none() && result.primal_ray.is_none());
        let expired = solve_socp_with_context(&problem, &ConicOptions::default(), &parent);
        assert_eq!(expired.status, SolveStatus::Timeout);
        assert_eq!(expired.iterations, 0);
    }

    #[test]
    fn socp_context_charges_and_releases_parent_ldl_memory() {
        // min x subject to -x + s = -1, s >= 0.
        let problem = ConicProblem {
            c: vec![1.],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::from_triplets(&[0], &[0], &[-1.], 1, 1).unwrap(),
            h: vec![-1.],
            cone: ConeSpec { l: 1, soc: vec![] },
        };
        let parent = SolveContext::default();
        let options = ConicOptions::default();
        let result = solve_socp_with_context(&problem, &options, &parent);
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.objective - 1.).abs() <= options.tol * (1. + result.objective.abs()));
        assert!(parent.memory_peak_bytes() > 0);
        assert_eq!(parent.memory_used_bytes(), 0);
    }

    #[test]
    fn conic_exhausted_kkt_budget_is_not_numerical_failure() {
        let problem = ConicProblem {
            c: vec![1.],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::from_triplets(&[0], &[0], &[-1.], 1, 1).unwrap(),
            h: vec![-1.],
            cone: ConeSpec { l: 1, soc: vec![] },
        };
        let parent = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(0));
        let result = solve_socp_with_context(&problem, &ConicOptions::default(), &parent);
        assert_eq!(result.status, SolveStatus::ResourceExhausted);
        assert!(result.primal_ray.is_none() && result.infeas_cert.is_none());
        assert_eq!(parent.memory_peak_bytes(), 0);
        assert_eq!(parent.stop_reason(), None);
    }

    #[test]
    fn conic_options_context_bridge_narrows_deadline_work_and_cancel() {
        let clock = Arc::new(MockClock::new());
        let flag = Arc::new(AtomicBool::new(false));
        let root = SolveContext::root_with_clock(
            ScopeBudget::new()
                .with_timeout(Duration::from_secs(15))
                .with_work_limit(50),
            clock.clone(),
            Some(flag.clone()),
        );
        let root_dl = root.deadline().unwrap();
        assert_eq!(root.charge_work(20), Ok(20));

        // ConicOptions with later deadline and larger max_iter must be strictly clamped.
        let conic_opts = ConicOptions {
            max_iter: 500,
            deadline: Some(root_dl + Duration::from_secs(60)),
            ..Default::default()
        };
        let child = conic_opts.child_context(&root);
        assert_eq!(child.deadline(), Some(root_dl));
        assert_eq!(child.work_limit(), Some(30));

        let projected = conic_opts.with_context(&child);
        assert_eq!(projected.deadline, Some(root_dl));
        assert_eq!(projected.max_iter, 30);
        assert!(!projected.stop_requested());

        // External cancel propagates to projected ConicOptions.
        flag.store(true, Ordering::Release);
        assert_eq!(child.check(), Err(StopReason::Cancelled));
        assert!(projected.stop_requested());

        // Local child cancel (both pre- and post-projection) sets stop_requested on projected ConicOptions.
        let clean = SolveContext::root(ScopeBudget::new().with_work_limit(10));
        let sub = clean.child(ScopeBudget::new());
        let proj_local = ConicOptions::default().with_context(&sub);
        assert!(!proj_local.stop_requested());
        sub.cancel();
        assert!(proj_local.stop_requested());
        assert_eq!(clean.check(), Ok(()));

        // Late-fired options cancel_flag propagates into child_context, and distinct
        // options/context external flags remain independently live after with_context.
        let ctx_ext = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let opt_ext = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let root_live = SolveContext::root_with_cancel(ScopeBudget::new(), Some(ctx_ext.clone()));
        let opts_live = ConicOptions {
            cancel_flag: Some(opt_ext.clone()),
            ..Default::default()
        };
        let child_live = opts_live.child_context(&root_live);
        let proj_live = opts_live.with_context(&root_live);
        assert!(!child_live.is_cancelled());
        assert!(!proj_live.stop_requested());
        opt_ext.store(true, Ordering::Release);
        assert!(child_live.is_cancelled());
        assert!(proj_live.stop_requested());
    }

    #[test]
    fn projected_flags_survive_root_and_child_roundtrips() {
        use otspot_num::{ScopeBudget, SolveContext, StopReason};
        for trigger in 0..3 {
            let flags = [(); 3].map(|_| Arc::new(AtomicBool::new(false)));
            let source = SolveContext::root_with_cancel(ScopeBudget::new(), Some(flags[1].clone()));
            let opts = ConicOptions {
                cancel_flag: Some(flags[0].clone()),
                extra_cancel_flags: vec![flags[2].clone()],
                ..Default::default()
            }
            .with_context(&source);
            let root = opts.to_solve_context();
            let parent = SolveContext::root(ScopeBudget::new());
            let child = opts.child_context(&parent);
            let grandchild = child.child(ScopeBudget::new());
            assert_eq!(root.check(), Ok(()));
            assert_eq!(grandchild.check(), Ok(()));
            flags[trigger].store(true, std::sync::atomic::Ordering::Release);
            for ctx in [&root, &child, &grandchild] {
                assert_eq!(ctx.check(), Err(StopReason::Cancelled));
            }
            assert_eq!(parent.check(), Ok(()));
        }
    }

    #[test]
    fn projected_socp_siblings_share_iteration_budget() {
        let parent = SolveContext::root(ScopeBudget::new().with_work_limit(2));
        let opts = ConicOptions {
            max_iter: 1,
            ..Default::default()
        };
        let problem = min_x_at_least_one();
        for left in [1, 0] {
            let result = solve_socp_with_context(&problem, &opts, &parent);
            assert_eq!(result.iterations, 1);
            assert_eq!(parent.remaining_work(), Some(left));
            assert_eq!(parent.memory_used_bytes(), 0);
        }
        let stopped = solve_socp_with_context(&problem, &opts, &parent);
        assert_eq!(stopped.status, SolveStatus::MaxIterations);
        assert_eq!(stopped.iterations, 0);
        parent.cancel();
        let cancelled = solve_socp_with_context(&problem, &opts, &parent);
        assert_eq!(cancelled.status, SolveStatus::Timeout);
    }

    #[test]
    fn projected_socp_zero_work_skips_ldl_reservation() {
        let parent = SolveContext::root(ScopeBudget::new().with_work_limit(0));
        let stopped =
            solve_socp_with_context(&min_x_at_least_one(), &ConicOptions::default(), &parent);
        assert_eq!(stopped.status, SolveStatus::MaxIterations);
        assert_eq!(parent.memory_peak_bytes(), 0);
    }

    #[test]
    fn socp_worker_is_reserved_before_any_iteration_and_released() {
        let root = SolveContext::root(ScopeBudget::new().with_worker_limit(1).with_work_limit(50));
        let busy = root.try_acquire_workers(1).unwrap();
        let run =
            || solve_socp_with_context(&min_x_at_least_one(), &ConicOptions::default(), &root);
        let denied = run();
        assert_eq!(denied.status, SolveStatus::ResourceExhausted);
        assert_eq!(denied.objective, f64::INFINITY);
        assert!(denied.x.is_empty() && denied.y.is_empty());
        assert!(denied.s.is_empty() && denied.z.is_empty());
        assert_eq!(root.work_used(), 0);
        assert_eq!(root.memory_peak_bytes(), 0);
        drop(busy);
        assert_eq!(run().status, SolveStatus::Optimal);
        assert_eq!(root.active_workers(), 0);
    }
}
