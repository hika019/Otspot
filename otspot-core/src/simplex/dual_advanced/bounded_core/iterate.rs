//! Core dual simplex iteration loop for bounded standard form.

use super::extract::bounded_obj;
use super::pricing::compute_reduced_costs_into_timed;
use super::{BoundedDualState, BoundedOutcome};
use crate::basis::{BasisManager, LuBasis};
use crate::options::SolverOptions;
use crate::tolerances::PIVOT_TOL;
use otspot_num::linalg::timeout::deadline_reached;
use otspot_num::sparse::{CscMatrix, SparseVec};
use std::sync::atomic::Ordering;

use super::super::super::dual_common::{
    basic_obj, compute_dual_vars_into, made_progress_with_floor, recompute_gamma_truth,
    NO_PROGRESS_MIN, NO_PROGRESS_TRIGGER_FACTOR,
};
use super::super::super::pricing::DualLeavingStrategy;
use super::super::super::standard_form::BoundedStandardForm;
use super::super::super::trace::IterTrace;
use super::super::bound_flip::{bfrt_select_entering, ColBound};

#[cfg(test)]
thread_local! {
    static FLIP_APPLY_DISABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ETA_UPDATE_DISABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FLIP_DELTA_PATH_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn set_flip_apply_disabled(v: bool) -> bool {
    FLIP_APPLY_DISABLE.with(|c| c.replace(v))
}

#[cfg(test)]
pub(crate) fn set_eta_update_disabled(v: bool) -> bool {
    ETA_UPDATE_DISABLE.with(|c| c.replace(v))
}

#[cfg(test)]
pub(crate) fn reset_flip_delta_path_count() {
    FLIP_DELTA_PATH_COUNT.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn flip_delta_path_count() -> u64 {
    FLIP_DELTA_PATH_COUNT.with(std::cell::Cell::get)
}

#[cfg(test)]
fn eta_update_disabled() -> bool {
    ETA_UPDATE_DISABLE.with(|c| c.get())
}

#[cfg(not(test))]
#[inline(always)]
fn eta_update_disabled() -> bool {
    false
}

#[cfg(test)]
fn flip_apply_disabled() -> bool {
    FLIP_APPLY_DISABLE.with(|c| c.get())
}

#[cfg(not(test))]
#[inline(always)]
fn flip_apply_disabled() -> bool {
    false
}

/// Per-iteration scratch buffers. Allocated once and reused across iters.
struct IterBuffers {
    rho: Vec<f64>,
    trow: Vec<f64>,
    alpha: Vec<f64>,
    alpha_flip: Vec<f64>,
    flip_delta: Vec<f64>,
    sigma: Vec<f64>,
    col_bounds: Vec<ColBound>,
    y: Vec<f64>,
}

impl IterBuffers {
    fn new(m: usize, n_total: usize, upper_bounds: &[f64]) -> Self {
        let col_bounds = (0..n_total)
            .map(|j| ColBound {
                upper: upper_bounds[j],
                at_upper: false,
            })
            .collect();
        Self {
            rho: vec![0.0; m],
            trow: vec![0.0; n_total],
            alpha: vec![0.0; m],
            alpha_flip: vec![0.0; m],
            flip_delta: vec![0.0; m],
            sigma: vec![0.0; m],
            col_bounds,
            y: vec![0.0; m],
        }
    }
}

/// `Some(Timeout(obj))` once the deadline expires, cancellation is
/// requested, or `options.max_iters`'s per-solve cap is reached — the last
/// of these is Codex round 3 (P1): this loop never checked `max_iters` at
/// all, so a sub-MIP's remaining `MipConfig::max_lp_iters` budget went
/// unenforced whenever a node relaxation dispatched to the bounded-dual path
/// specifically (see `dual_advanced::core`'s equivalent check).
/// `BoundedOutcome::Timeout`'s own doc allows "deadline or hard iteration
/// cap", and the caller's clock-recheck (`honest_stall_result`/
/// `stop_status`) already re-derives `MaxIterations`/`SuboptimalSolution`
/// from `options` whenever this wasn't a genuine deadline/cancel, so reusing
/// this one variant for all three causes is honest.
fn loop_stop_timeout(
    options: &SolverOptions,
    state: &BoundedDualState,
    c: &[f64],
    ubs: &[f64],
) -> Option<BoundedOutcome> {
    let timed_out = deadline_reached(options.deadline);
    let cancelled = options
        .cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(Ordering::Relaxed));
    let capped = options
        .max_iters
        .is_some_and(|limit| state.iterations as u64 >= limit);
    (timed_out || cancelled || capped).then(|| {
        BoundedOutcome::Timeout(bounded_obj(
            c,
            &state.basis,
            &state.x_b,
            &state.at_upper,
            &state.is_basic,
            ubs,
        ))
    })
}

/// Inner iteration loop. Accepts a pre-populated state — tests use this to
/// inject synthetic primal infeasibilities; production cold/warm-start callers
/// supply the matching basis. Cost perturbation is applied here so callers
/// don't have to pre-perturb `c`.
///
/// `ubs` is the effective per-column upper bound slice used for bound-violation
/// checks and flip weights. Pass `&bsf.upper_bounds` when the matrices are
/// unscaled; pass Ruiz-scaled bounds (`u_j / col_scale[j]`) when scaled.
pub(crate) fn iterate(
    mut state: BoundedDualState,
    bsf: &BoundedStandardForm,
    a: &CscMatrix,
    b_rhs: &[f64],
    c: &[f64],
    options: &SolverOptions,
    ubs: &[f64],
    leaving: &mut dyn DualLeavingStrategy,
) -> (BoundedOutcome, BoundedDualState) {
    let m = bsf.m;
    let n_total = bsf.n_total;
    debug_assert_eq!(state.basis.len(), m);
    debug_assert_eq!(state.x_b.len(), m);
    debug_assert_eq!(state.at_upper.len(), n_total);
    debug_assert_eq!(state.is_basic.len(), n_total);

    let mut basis_mgr =
        match LuBasis::new_timed(a, &state.basis, options.max_etas, options.deadline) {
            Ok(bm) => bm,
            Err(otspot_num::SolverError::SingularBasis { .. }) => {
                return (BoundedOutcome::SingularBasis, state);
            }
            Err(_) => {
                let obj = bounded_obj(
                    c,
                    &state.basis,
                    &state.x_b,
                    &state.at_upper,
                    &state.is_basic,
                    ubs,
                );
                return (BoundedOutcome::Timeout(obj), state);
            }
        };

    // Early-exit before O(m²) γ init; prevents budget overrun on large warm-start solves.
    if deadline_reached(options.deadline)
        || options
            .cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    {
        let obj = bounded_obj(
            c,
            &state.basis,
            &state.x_b,
            &state.at_upper,
            &state.is_basic,
            ubs,
        );
        return (BoundedOutcome::Timeout(obj), state);
    }

    let needs_sigma = leaving.needs_sigma();
    if needs_sigma {
        match recompute_gamma_truth(
            &mut basis_mgr,
            m,
            options.deadline,
            options.cancel_flag.as_deref(),
        ) {
            None => {
                let obj = bounded_obj(
                    c,
                    &state.basis,
                    &state.x_b,
                    &state.at_upper,
                    &state.is_basic,
                    ubs,
                );
                return (BoundedOutcome::Timeout(obj), state);
            }
            Some(gamma_truth) => leaving.set_initial_gamma(&gamma_truth),
        }
    }

    // Cost perturbation: c̃_j = max(c_j, 0). With slack initial basis (y = 0)
    // every reduced cost is ≥ 0 ⇒ dual feasible. The perturbation is local
    // to this loop; the caller restores the original cost in Phase 2 primal.
    let c_perturbed: Vec<f64> = c.iter().map(|&v| v.max(0.0)).collect();

    let mut buf = IterBuffers::new(m, n_total, ubs);

    // Initial reduced costs (r_j = c̃_j − y^T a_j with y = B^{-T} c̃_B).
    if !compute_reduced_costs_into_timed(
        a,
        &c_perturbed,
        &mut basis_mgr,
        &state.is_basic,
        n_total,
        &state.basis,
        &mut buf.y,
        &mut state.reduced_costs,
        options.deadline,
    ) {
        let obj = bounded_obj(
            c,
            &state.basis,
            &state.x_b,
            &state.at_upper,
            &state.is_basic,
            ubs,
        );
        return (BoundedOutcome::Timeout(obj), state);
    }

    // Anti-cycling: track progress; switch to Bland's rule when stalled.
    let k_trigger = (NO_PROGRESS_TRIGGER_FACTOR * m).max(NO_PROGRESS_MIN);
    let mut best_infeas = leaving.progress_metric(&state.x_b, &state.basis);
    let mut iters_since_progress: usize = 0;
    let mut bland_mode = false;
    let mut trace = IterTrace::new("bounded-dual");
    // Env gate for the O(m) rho-support scan, read once per `iterate` call.
    let track_rho = lp_bounded_dual_work_stats_enabled();

    loop {
        let iteration_before = state.iterations;
        state.iterations = state.iterations.saturating_add(1);
        if let Some(outcome) = loop_stop_timeout(options, &state, c, ubs) {
            return (outcome, state);
        }

        if let Some(t) = trace.as_mut() {
            let obj = bounded_obj(
                c,
                &state.basis,
                &state.x_b,
                &state.at_upper,
                &state.is_basic,
                ubs,
            );
            t.log(state.iterations, obj, &state.basis, bland_mode);
        }

        // ub-violation scan (separate from lb-violation leaving selection).
        let ub_violation_row = match scan_ub_violations(c, &state, ubs, options) {
            Ok(row) => row,
            Err(obj) => return (BoundedOutcome::Timeout(obj), state),
        };
        let leaving_row = if bland_mode {
            leaving.bland_leaving(&state.x_b, options.primal_tol, &state.basis)
        } else {
            leaving.select_leaving(&state.x_b, options.primal_tol, &state.basis)
        };
        if leaving_row.is_none() {
            if let Some(row) = ub_violation_row {
                return (BoundedOutcome::UbViolationOutOfScope { row }, state);
            }
            // Dual-feasible candidate: re-verify on a fresh x_b (bug-hunt P1).
            let outcome = mint_bounded_optimal_after_fresh_reverify(
                a,
                b_rhs,
                c,
                &c_perturbed,
                ubs,
                &mut state,
                &mut basis_mgr,
                m,
                options,
            );
            return (outcome, state);
        }
        let r = leaving_row.unwrap();

        // BTRAN ρ = B^{-T} e_r.
        for slot in buf.rho.iter_mut() {
            *slot = 0.0;
        }
        buf.rho[r] = 1.0;
        basis_mgr.btran_dense(&mut buf.rho);
        BTRAN_CALLS.set(BTRAN_CALLS.get() + 1);
        if track_rho {
            record_rho_support(&buf.rho, m);
        }

        // σ = B^{-1} ρ (needed by DSE after_pivot weight update).
        if needs_sigma {
            buf.sigma.copy_from_slice(&buf.rho);
            basis_mgr.ftran_dense(&mut buf.sigma);
            FTRAN_SIGMA_CALLS.set(FTRAN_SIGMA_CALLS.get() + 1);
        }

        // PRICE trow[j] = ρ^T a_j on non-basic columns.
        if let Err(obj) = price_nonbasic_trow(a, c, ubs, &state, &buf.rho, &mut buf.trow, options) {
            return (BoundedOutcome::Timeout(obj), state);
        }

        // Refresh `col_bounds.at_upper` (uppers themselves never change).
        if let Err(obj) = refresh_at_upper_cols(c, ubs, &state, &mut buf.col_bounds, options) {
            return (BoundedOutcome::Timeout(obj), state);
        }

        let leaving_residual = state.x_b[r]; // negative; BFRT uses |·|
        let bfrt = match bfrt_select_entering(
            &buf.trow,
            &state.reduced_costs,
            &state.is_basic,
            &buf.col_bounds,
            n_total,
            PIVOT_TOL,
            leaving_residual,
        ) {
            None => {
                return (BoundedOutcome::Unbounded, state);
            }
            Some(res) => res,
        };

        let entering_col = bfrt.entering_col;
        let theta = bfrt.theta;
        let entering_at_upper = state.at_upper[entering_col];

        // Compute the complete BFRT RHS adjustment against the old basis,
        // but keep it local until the entering eta has been accepted.
        let apply_flip = !flip_apply_disabled();
        let has_applied_flips = apply_flip && !bfrt.flips.is_empty();
        if has_applied_flips {
            buf.flip_delta.fill(0.0);
            let mut flip_ftrans: u64 = 0;
            for &k in &bfrt.flips {
                let u_k = ubs[k];
                debug_assert!(u_k.is_finite(), "BFRT must not return infinite-upper flips");
                ftran_column(a, &mut basis_mgr, k, m, &mut buf.alpha_flip);
                flip_ftrans += 1;
                let direction = if state.at_upper[k] { -1.0 } else { 1.0 };
                let weight = direction * u_k;
                for i in 0..m {
                    buf.flip_delta[i] += buf.alpha_flip[i] * weight;
                }
            }
            FTRAN_FLIP_CALLS.set(FTRAN_FLIP_CALLS.get() + flip_ftrans);
        }

        // FTRAN α_q = B^{-1} a_q.
        ftran_column(a, &mut basis_mgr, entering_col, m, &mut buf.alpha);
        FTRAN_ALPHA_CALLS.set(FTRAN_ALPHA_CALLS.get() + 1);
        let pivot_element = buf.alpha[r];
        if pivot_element.abs() < PIVOT_TOL {
            basis_mgr.refactor_if_needed_timed(a, &state.basis, options.deadline);
            if basis_mgr.refactor_failed {
                if basis_mgr.singular_basis {
                    return (BoundedOutcome::SingularBasis, state);
                }
                let obj = bounded_obj(
                    c,
                    &state.basis,
                    &state.x_b,
                    &state.at_upper,
                    &state.is_basic,
                    ubs,
                );
                return (BoundedOutcome::Timeout(obj), state);
            }
            leaving.after_refactor(m);
            if !compute_reduced_costs_into_timed(
                a,
                &c_perturbed,
                &mut basis_mgr,
                &state.is_basic,
                n_total,
                &state.basis,
                &mut buf.y,
                &mut state.reduced_costs,
                options.deadline,
            ) {
                let obj = bounded_obj(
                    c,
                    &state.basis,
                    &state.x_b,
                    &state.at_upper,
                    &state.is_basic,
                    ubs,
                );
                return (BoundedOutcome::Timeout(obj), state);
            }
            continue;
        }

        if deadline_reached(options.deadline) {
            let obj = bounded_obj(
                c,
                &state.basis,
                &state.x_b,
                &state.at_upper,
                &state.is_basic,
                ubs,
            );
            return (BoundedOutcome::Timeout(obj), state);
        }

        // Validate and commit the LU update before mutating the externally
        // returned solver state. A rejected eta must leave the whole state at
        // the last valid basis.
        let (col_rows, col_vals) = a.column(entering_col);
        let mut alpha_sv_for_update =
            SparseVec::from_raw_parts(col_rows.to_vec(), col_vals.to_vec(), m);
        basis_mgr.ftran(&mut alpha_sv_for_update);
        FTRAN_ETA_CALLS.set(FTRAN_ETA_CALLS.get() + 1);
        if eta_update_disabled() {
            alpha_sv_for_update.clear();
        }
        match basis_mgr.update(entering_col, r, &alpha_sv_for_update) {
            Ok(()) => PIVOT_COMMITS.set(PIVOT_COMMITS.get() + 1),
            Err(otspot_num::SolverError::SingularBasis { .. }) => {
                state.iterations = iteration_before;
                return (BoundedOutcome::SingularBasis, state);
            }
            Err(err) => panic!("internal bounded-dual eta invariant violated: {err}"),
        }

        // From the successful LU commit through basis bookkeeping there are
        // no early returns: publish BFRT flips and the pivot as one coherent
        // state transition. FTRAN depends only on the unchanged basis, so the
        // entering column was safely validated before these state mutations.
        for &k in &bfrt.flips {
            let u_k = ubs[k];
            debug_assert!(u_k.is_finite(), "BFRT must not return infinite-upper flips");
            state.at_upper[k] = !state.at_upper[k];
        }
        if has_applied_flips {
            #[cfg(test)]
            FLIP_DELTA_PATH_COUNT.with(|c| c.set(c.get().saturating_add(1)));
            for i in 0..m {
                state.x_b[i] -= buf.flip_delta[i];
            }
        }

        // Standard column-swap pivot update of x_B.
        let step = state.x_b[r] / pivot_element;
        for i in 0..m {
            state.x_b[i] -= buf.alpha[i] * step;
        }
        state.x_b[r] = step;
        if entering_at_upper {
            let u_q = ubs[entering_col];
            debug_assert!(u_q.is_finite(), "at_upper entering must be finite");
            state.x_b[r] += u_q;
        }
        for val in state.x_b.iter_mut() {
            if val.abs() < options.clamp_tol {
                *val = 0.0;
            }
        }

        // Reduced-cost increment: r_j_new = r_j − θ trow[j] for non-basic j.
        let leaving_col = state.basis[r];
        let mut rc_updates: u64 = 0;
        for j in 0..n_total {
            if !state.is_basic[j] {
                state.reduced_costs[j] -= theta * buf.trow[j];
                rc_updates += 1;
            }
        }
        RC_COLS_UPDATED.set(RC_COLS_UPDATED.get() + rc_updates);
        if leaving_col < n_total {
            state.reduced_costs[leaving_col] = -theta;
        }

        // Basis bookkeeping.
        state.is_basic[entering_col] = true;
        state.at_upper[entering_col] = false;
        if leaving_col < n_total {
            state.is_basic[leaving_col] = false;
            state.at_upper[leaving_col] = false;
        }

        state.basis[r] = entering_col;

        leaving.after_pivot(r, &buf.alpha, &buf.sigma, pivot_element);

        // Anti-cycling progress check.
        if !bland_mode {
            let current = leaving.progress_metric(&state.x_b, &state.basis);
            if made_progress_with_floor(best_infeas, current, 0.0) {
                best_infeas = current;
                iters_since_progress = 0;
            } else {
                iters_since_progress += 1;
                if iters_since_progress >= k_trigger {
                    bland_mode = true;
                }
            }
        }

        // Refactor + reduced-cost refresh on the LU's request (eta cap).
        if basis_mgr.needs_refactor() {
            basis_mgr.refactor_if_needed_timed(a, &state.basis, options.deadline);
            if basis_mgr.refactor_failed {
                if basis_mgr.singular_basis {
                    return (BoundedOutcome::SingularBasis, state);
                }
                let obj = bounded_obj(
                    c,
                    &state.basis,
                    &state.x_b,
                    &state.at_upper,
                    &state.is_basic,
                    ubs,
                );
                return (BoundedOutcome::Timeout(obj), state);
            }
            leaving.after_refactor(m);
            if !compute_reduced_costs_into_timed(
                a,
                &c_perturbed,
                &mut basis_mgr,
                &state.is_basic,
                n_total,
                &state.basis,
                &mut buf.y,
                &mut state.reduced_costs,
                options.deadline,
            ) {
                let obj = bounded_obj(
                    c,
                    &state.basis,
                    &state.x_b,
                    &state.at_upper,
                    &state.is_basic,
                    ubs,
                );
                return (BoundedOutcome::Timeout(obj), state);
            }
        }
    }
}

// ── Bounded-dual work counters (issue 118 Phase A instrumentation) ─────────
//
// Thread-local `Cell<u64>` counters following this module's
// `FLIP_DELTA_PATH_COUNT` precedent (and the MIP `build_rows` work-counter
// design, issues 121/130): the inner loops bump register-class local
// integers and the cells are touched a constant number of times per
// iteration. No counter value feeds pivot selection, pricing, or step
// lengths, so solve results are bit-identical to the uninstrumented build.
// Thread-locality gives exact per-solve attribution even in test binaries
// that run other solves concurrently; the reading side (bench binaries)
// must reset, solve and snapshot on one thread (`--threads 1`). The O(m)
// rho-support scan is additionally env-gated via `OTSPOT_LP_WORK_STATS`
// (read once per `iterate` call).

/// rho support counts as hyper-sparse when `nnz(rho) <= m / DEN`; 10 matches
/// the classic hyper-sparse-BTRAN cutoff (10% of the basis dimension) the
/// issue proposes as the scatter-PRICE switch threshold.
pub const RHO_HYPERSPARSE_DEN: u64 = 10;

/// rho support counts as dense when `nnz(rho) > m / DEN` (support above half
/// the basis dimension, where a CSR scatter cannot beat the CSC dot).
pub const RHO_DENSE_DEN: u64 = 2;

thread_local! {
    /// `btran_dense` invocations in the dual loop (one per priced iteration).
    static BTRAN_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Dense FTRAN of the entering column for the pivot direction (`alpha`).
    static FTRAN_ALPHA_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Dense FTRAN `sigma = B^{-1} rho` (DSE weight maintenance).
    static FTRAN_SIGMA_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Dense FTRAN per BFRT flip column (`alpha_flip`).
    static FTRAN_FLIP_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Sparse FTRAN of the *same* entering column for the eta update (the second FTRAN the
    /// issue's double-FTRAN observation targets).
    static FTRAN_ETA_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Terminal fresh-reverify FTRAN (`mint_bounded_optimal_after_fresh_reverify`).
    static FTRAN_REVERIFY_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// LU refactorizations actually executed inside the terminal reverify mint
    /// (issue 140: zero exactly when the mint reused the fresh factorization).
    static REVERIFY_REFACTORS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Successful `LuBasis::update` commits (accepted pivots).
    static PIVOT_COMMITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Non-basic columns dot-priced (PRICE `trow` loop).
    static PRICE_COLS_SCANNED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// A-matrix entries read by those dots.
    static PRICE_NNZ_VISITED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// `deadline_reached` calls inside the PRICE column loop.
    static PRICE_DEADLINE_CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// `deadline_reached` calls inside the ub-violation row scan.
    static UBSCAN_DEADLINE_CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Columns refreshed in the full `at_upper` copy. One deadline check accompanies every
    /// refreshed column, so this width also counts the at_upper clock checks.
    static ATUPPER_REFRESH_COLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Non-basic reduced-cost entries updated (`r_j -= theta * trow_j`).
    static RC_COLS_UPDATED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Priced iterations with rho support recorded (env gate).
    static RHO_ITERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Sum of `nnz(rho)` over recorded iterations (mean = sum / iters).
    static RHO_NNZ_SUM: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Largest single `nnz(rho)` seen since reset.
    static RHO_NNZ_MAX: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Recorded iterations with hyper-sparse rho (see `RHO_HYPERSPARSE_DEN`).
    static RHO_HYPERSPARSE_ITERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Recorded iterations with mid support (neither hyper-sparse nor dense).
    static RHO_MID_ITERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Recorded iterations with dense rho (see `RHO_DENSE_DEN`).
    static RHO_DENSE_ITERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Snapshot of the bounded-dual work counters for the calling thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LpBoundedDualWorkSnapshot {
    /// BTRAN invocations in the dual loop.
    pub btran_calls: u64,
    /// Entering-column dense FTRAN invocations.
    pub ftran_alpha_calls: u64,
    /// DSE sigma FTRAN invocations.
    pub ftran_sigma_calls: u64,
    /// BFRT flip-column FTRAN invocations.
    pub ftran_flip_calls: u64,
    /// Entering-column sparse FTRAN invocations for the eta update.
    pub ftran_eta_calls: u64,
    /// Terminal reverify FTRAN invocations.
    pub ftran_reverify_calls: u64,
    /// LU refactorizations executed inside the terminal reverify mint. Zero
    /// means every mint reused the factorization its `iterate` already built
    /// (fresh-basis mint skip, issue 140).
    pub reverify_refactor_calls: u64,
    /// Accepted pivot commits.
    pub pivot_commits: u64,
    /// Non-basic columns dot-priced.
    pub price_cols_scanned: u64,
    /// A entries read while dot-pricing.
    pub price_nnz_visited: u64,
    /// Deadline checks inside the PRICE loop.
    pub price_deadline_checks: u64,
    /// Deadline checks inside the ub-violation scan.
    pub ubscan_deadline_checks: u64,
    /// Columns refreshed by the full `at_upper` copy.
    pub atupper_refresh_cols: u64,
    /// Non-basic reduced-cost entries updated.
    pub rc_cols_updated: u64,
    /// Iterations with rho support recorded (env gate).
    pub rho_iters: u64,
    /// Sum of recorded rho supports.
    pub rho_nnz_sum: u64,
    /// Max recorded rho support.
    pub rho_nnz_max: u64,
    /// Recorded iterations with hyper-sparse rho.
    pub rho_hypersparse_iters: u64,
    /// Recorded iterations with mid rho support.
    pub rho_mid_iters: u64,
    /// Recorded iterations with dense rho.
    pub rho_dense_iters: u64,
}

/// Reads the calling thread's bounded-dual work counters. Reset, the measured solve and this read
/// must share one thread for exact single-solve attribution.
pub fn lp_bounded_dual_work_snapshot() -> LpBoundedDualWorkSnapshot {
    LpBoundedDualWorkSnapshot {
        btran_calls: BTRAN_CALLS.get(),
        ftran_alpha_calls: FTRAN_ALPHA_CALLS.get(),
        ftran_sigma_calls: FTRAN_SIGMA_CALLS.get(),
        ftran_flip_calls: FTRAN_FLIP_CALLS.get(),
        ftran_eta_calls: FTRAN_ETA_CALLS.get(),
        ftran_reverify_calls: FTRAN_REVERIFY_CALLS.get(),
        reverify_refactor_calls: REVERIFY_REFACTORS.get(),
        pivot_commits: PIVOT_COMMITS.get(),
        price_cols_scanned: PRICE_COLS_SCANNED.get(),
        price_nnz_visited: PRICE_NNZ_VISITED.get(),
        price_deadline_checks: PRICE_DEADLINE_CHECKS.get(),
        ubscan_deadline_checks: UBSCAN_DEADLINE_CHECKS.get(),
        atupper_refresh_cols: ATUPPER_REFRESH_COLS.get(),
        rc_cols_updated: RC_COLS_UPDATED.get(),
        rho_iters: RHO_ITERS.get(),
        rho_nnz_sum: RHO_NNZ_SUM.get(),
        rho_nnz_max: RHO_NNZ_MAX.get(),
        rho_hypersparse_iters: RHO_HYPERSPARSE_ITERS.get(),
        rho_mid_iters: RHO_MID_ITERS.get(),
        rho_dense_iters: RHO_DENSE_ITERS.get(),
    }
}

/// Zeroes the calling thread's bounded-dual work counters. Consumers reset before the measured
/// solve so the after-solve snapshot covers exactly one solve.
pub fn reset_lp_bounded_dual_work_counters() {
    BTRAN_CALLS.set(0);
    FTRAN_ALPHA_CALLS.set(0);
    FTRAN_SIGMA_CALLS.set(0);
    FTRAN_FLIP_CALLS.set(0);
    FTRAN_ETA_CALLS.set(0);
    FTRAN_REVERIFY_CALLS.set(0);
    REVERIFY_REFACTORS.set(0);
    PIVOT_COMMITS.set(0);
    PRICE_COLS_SCANNED.set(0);
    PRICE_NNZ_VISITED.set(0);
    PRICE_DEADLINE_CHECKS.set(0);
    UBSCAN_DEADLINE_CHECKS.set(0);
    ATUPPER_REFRESH_COLS.set(0);
    RC_COLS_UPDATED.set(0);
    RHO_ITERS.set(0);
    RHO_NNZ_SUM.set(0);
    RHO_NNZ_MAX.set(0);
    RHO_HYPERSPARSE_ITERS.set(0);
    RHO_MID_ITERS.set(0);
    RHO_DENSE_ITERS.set(0);
}

/// Env gate for the O(m) rho-support scan and for *printing* the counters from bench/diag
/// binaries (`1` or `true`). The remaining counters are always-on (their cost argument is in the
/// header note above).
pub fn lp_bounded_dual_work_stats_enabled() -> bool {
    std::env::var("OTSPOT_LP_WORK_STATS")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Structurally-nonzero entry count of a dense BTRAN result.
pub(super) fn rho_support_nnz(rho: &[f64]) -> u64 {
    rho.iter().filter(|&&v| v != 0.0).count() as u64
}

/// Records one priced iteration's rho support (only called under the `OTSPOT_LP_WORK_STATS` gate;
/// see `lp_bounded_dual_work_stats_enabled`).
fn record_rho_support(rho: &[f64], m: usize) {
    let nnz = rho_support_nnz(rho);
    let m64 = m as u64;
    RHO_ITERS.set(RHO_ITERS.get() + 1);
    RHO_NNZ_SUM.set(RHO_NNZ_SUM.get() + nnz);
    RHO_NNZ_MAX.set(RHO_NNZ_MAX.get().max(nnz));
    if nnz * RHO_HYPERSPARSE_DEN <= m64 {
        RHO_HYPERSPARSE_ITERS.set(RHO_HYPERSPARSE_ITERS.get() + 1);
    } else if nnz * RHO_DENSE_DEN > m64 {
        RHO_DENSE_ITERS.set(RHO_DENSE_ITERS.get() + 1);
    } else {
        RHO_MID_ITERS.set(RHO_MID_ITERS.get() + 1);
    }
}

/// Objective value at a deadline exit from one of the priced scan helpers.
fn timeout_objective(c: &[f64], state: &BoundedDualState, ubs: &[f64]) -> f64 {
    bounded_obj(
        c,
        &state.basis,
        &state.x_b,
        &state.at_upper,
        &state.is_basic,
        ubs,
    )
}

/// Upper-bound violation row scan (separate from the lb-violation leaving
/// selection). Deadline expiry yields the timeout objective as `Err`; the
/// scan's deadline-check counter flushes only on a completed pass, matching
/// the pre-extraction flush (an aborted scan contributes nothing).
fn scan_ub_violations(
    c: &[f64],
    state: &BoundedDualState,
    ubs: &[f64],
    options: &SolverOptions,
) -> Result<Option<usize>, f64> {
    let m = state.x_b.len();
    let mut ub_violation_row: Option<usize> = None;
    let mut ubscan_checks: u64 = 0;
    for i in 0..m {
        ubscan_checks += 1;
        if deadline_reached(options.deadline) {
            return Err(timeout_objective(c, state, ubs));
        }
        let xi = state.x_b[i];
        let ub_i = ubs[state.basis[i]];
        if ub_i.is_finite() && xi > ub_i + options.primal_tol {
            ub_violation_row.get_or_insert(i);
        }
    }
    UBSCAN_DEADLINE_CHECKS.set(UBSCAN_DEADLINE_CHECKS.get() + ubscan_checks);
    Ok(ub_violation_row)
}

/// PRICE `trow[j] = rho^T a_j` over the non-basic columns (dense CSC column
/// dot). Deadline expiry yields the timeout objective as `Err`; the price
/// scan counters flush only on a completed pass, as before extraction.
fn price_nonbasic_trow(
    a: &CscMatrix,
    c: &[f64],
    ubs: &[f64],
    state: &BoundedDualState,
    rho: &[f64],
    trow: &mut [f64],
    options: &SolverOptions,
) -> Result<(), f64> {
    let mut price_checks: u64 = 0;
    let mut price_cols: u64 = 0;
    let mut price_nnz: u64 = 0;
    for j in 0..trow.len() {
        price_checks += 1;
        if deadline_reached(options.deadline) {
            return Err(timeout_objective(c, state, ubs));
        }
        if state.is_basic[j] {
            trow[j] = 0.0;
            continue;
        }
        let (rows, vals) = a.column(j);
        price_cols += 1;
        price_nnz += rows.len() as u64;
        let mut dot = 0.0;
        for (k, &row) in rows.iter().enumerate() {
            dot += rho[row] * vals[k];
        }
        trow[j] = dot;
    }
    PRICE_DEADLINE_CHECKS.set(PRICE_DEADLINE_CHECKS.get() + price_checks);
    PRICE_COLS_SCANNED.set(PRICE_COLS_SCANNED.get() + price_cols);
    PRICE_NNZ_VISITED.set(PRICE_NNZ_VISITED.get() + price_nnz);
    Ok(())
}

/// Refresh `col_bounds.at_upper` (the uppers themselves never change).
/// Deadline expiry yields the timeout objective as `Err`; the refresh width
/// counter flushes only on a completed pass, as before extraction.
fn refresh_at_upper_cols(
    c: &[f64],
    ubs: &[f64],
    state: &BoundedDualState,
    col_bounds: &mut [ColBound],
    options: &SolverOptions,
) -> Result<(), f64> {
    let mut atup_refresh: u64 = 0;
    for j in 0..col_bounds.len() {
        atup_refresh += 1;
        if deadline_reached(options.deadline) {
            return Err(timeout_objective(c, state, ubs));
        }
        col_bounds[j].at_upper = state.at_upper[j];
    }
    ATUPPER_REFRESH_COLS.set(ATUPPER_REFRESH_COLS.get() + atup_refresh);
    Ok(())
}

/// Verify primal feasibility (both bounds, accounting for at-upper nonbasic
/// contributions to the RHS) on a fresh exact `x_b`, then mint the outcome
/// for a dual-feasible candidate — mirrors `primal::core::
/// revised_simplex_core` and the (now-fixed) legacy/advanced dual cores
/// (bug-hunt P1). Same RHS-adjustment formula as
/// `reconcile_bounded_terminal_state` (mod.rs), reusing the caller's own
/// `basis_mgr` rather than a second independent LU factorization.
#[allow(clippy::too_many_arguments)]
fn mint_bounded_optimal_after_fresh_reverify(
    a: &CscMatrix,
    b_rhs: &[f64],
    c: &[f64],
    c_perturbed: &[f64],
    ubs: &[f64],
    state: &mut BoundedDualState,
    basis_mgr: &mut LuBasis,
    m: usize,
    options: &SolverOptions,
) -> BoundedOutcome {
    // Duplicate-factorization guard: `force_refactor_timed` re-factorizes
    // unconditionally, but the etas are appended only by `LuBasis::update`
    // (pivot commit) and cleared only by a refactor against the *current*
    // basis — so `eta_count() == 0` means the live LU is already the exact
    // factorization of `state.basis` (iterate's `LuBasis::new_timed`). A
    // refactor there recomputes the identical LU. The cold-start first-exit
    // mint always lands in exactly that state (no pivots are possible, see
    // issue 140 measurement), so this skip removes one full LU factorization
    // per bounded-dispatch LP solve. The fresh FTRAN below still recomputes
    // `x_b` from scratch on the clean factorization — verification strength
    // is unchanged whenever any eta was ever applied.
    if basis_mgr.eta_count() > 0 {
        basis_mgr.force_refactor_timed(a, &state.basis, options.deadline);
        REVERIFY_REFACTORS.set(REVERIFY_REFACTORS.get() + 1);
        if basis_mgr.refactor_failed {
            if basis_mgr.singular_basis {
                return BoundedOutcome::SingularBasis;
            }
            return BoundedOutcome::Timeout(basic_obj(c, &state.basis, &state.x_b));
        }
    }
    let mut rhs = b_rhs.to_vec();
    for (j, &at_ub) in state.at_upper.iter().enumerate() {
        if state.is_basic[j] || !at_ub {
            continue;
        }
        let ub_j = ubs[j];
        if !ub_j.is_finite() {
            continue;
        }
        let (rows, vals) = a.column(j);
        for (k, &row) in rows.iter().enumerate() {
            rhs[row] -= vals[k] * ub_j;
        }
    }
    state.x_b = rhs;
    basis_mgr.ftran_dense(&mut state.x_b);
    FTRAN_REVERIFY_CALLS.set(FTRAN_REVERIFY_CALLS.get() + 1);
    for v in state.x_b.iter_mut() {
        if v.abs() < options.clamp_tol {
            *v = 0.0;
        }
    }
    for (i, &x_i) in state.x_b.iter().enumerate() {
        let ub_i = ubs[state.basis[i]];
        let violated =
            x_i < -options.primal_tol || (ub_i.is_finite() && x_i > ub_i + options.primal_tol);
        if violated {
            return BoundedOutcome::Timeout(basic_obj(c, &state.basis, &state.x_b));
        }
    }
    let obj = basic_obj(c, &state.basis, &state.x_b);
    let mut y = vec![0.0; m];
    compute_dual_vars_into(c_perturbed, basis_mgr, &state.basis, &mut y);
    BoundedOutcome::Optimal(obj, y)
}

/// Test-only window onto the terminal mint so the refactor guard can be
/// driven with a hand-committed eta (production routing cannot reach a
/// non-empty eta file at the mint — issue 139 measurement).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mint_bounded_optimal_for_test(
    a: &CscMatrix,
    b_rhs: &[f64],
    c: &[f64],
    c_perturbed: &[f64],
    ubs: &[f64],
    state: &mut BoundedDualState,
    basis_mgr: &mut LuBasis,
    m: usize,
    options: &SolverOptions,
) -> BoundedOutcome {
    mint_bounded_optimal_after_fresh_reverify(
        a,
        b_rhs,
        c,
        c_perturbed,
        ubs,
        state,
        basis_mgr,
        m,
        options,
    )
}

/// FTRAN a column of `a` and dump into `out` (length `m`).
pub(super) fn ftran_column(
    a: &CscMatrix,
    basis_mgr: &mut LuBasis,
    col: usize,
    m: usize,
    out: &mut [f64],
) {
    debug_assert_eq!(out.len(), m);
    out.fill(0.0);
    let (rows, vals) = a.column(col);
    for (i, &row) in rows.iter().enumerate() {
        out[row] = vals[i];
    }
    basis_mgr.ftran_dense(out);
}
