//! Bounded-dispatch terminal verification for the dual phase.
//!
//! Issue 149 removed the priced dual iteration body (BTRAN rho, PRICE,
//! BFRT entering selection, LU eta commits, DSE weight updates and the
//! anti-cycling fallback that guarded them). Issue 157 re-verified the
//! threshold boundary of issue 139's argument: previously, a `Ge` row with
//! `-PIVOT_TOL <= b < 0` and `options.primal_tol < |b|` could enter the old
//! priced loop (where its sign-inverted cold `x_b = b` caused false
//! `Infeasible` or cycling), and `0 < b <= PIVOT_TOL` with
//! `options.primal_tol < b` skipped Phase I and stalled at mint. With
//! `standard_form` now negating all `Ge` rows with `b < 0.0` and gating
//! near-zero RHS on `primal_tol.min(PIVOT_TOL)`, `num_artificial == 0`
//! genuinely guarantees `B^{-1} b >= -primal_tol` for every `primal_tol > 0`,
//! while `dispatch.rs` rejects lb-violating warm bases (see issue 123 for
//! `at_upper`-aware bounded reoptimization). Measured
//! `lpw_pivot_commits = 0` / `lpw_price_cols_scanned = 0` across netlib
//! 9x2 methods, 7 generated LP classes and MIP 5 problems (600k+ nodes).
//!
//! What remains is what actually runs on every bounded-dispatch LP solve:
//! the LU factorization of the start basis, the upper-bound violation scan
//! (`UbViolationOutOfScope` routing to the legacy core), and the terminal
//! fresh-reverify mint (`mint_bounded_optimal_after_fresh_reverify`,
//! issues 140/148) that verifies `x_b` on a recomputed `B^{-1} rhs` before
//! minting `Optimal`. A negative `x_b` slipping past the dispatch filters
//! is caught by the same mint bound check and reported honestly as
//! `Timeout` (no repair machinery is claimed for it).

use super::extract::bounded_obj;
use super::{BoundedDualState, BoundedOutcome};
use crate::basis::{BasisManager, LuBasis};
use crate::options::SolverOptions;
use otspot_num::linalg::timeout::deadline_reached;
use otspot_num::sparse::CscMatrix;
use std::sync::atomic::Ordering;

use super::super::super::dual_common::basic_obj;
use super::super::super::standard_form::BoundedStandardForm;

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

/// Terminal verification pass over a caller-supplied bounded state.
///
/// Accepts a pre-populated state — production callers supply the cold
/// (`x_b = b`) or dispatch-filtered warm basis. The mint's bound check also
/// catches an lb-violating `x_b` that slipped past the dispatch filters and
/// reports it honestly as `Timeout`; no repair is attempted (there is no
/// repair machinery after issue 149, and reporting a wrong `Optimal` is the
/// failure mode this pass exists to prevent).
///
/// `ubs` is the effective per-column upper bound slice used for
/// bound-violation checks. Pass `&bsf.upper_bounds` when the matrices are
/// unscaled; pass Ruiz-scaled bounds (`u_j / col_scale[j]`) when scaled.
pub(crate) fn iterate(
    mut state: BoundedDualState,
    bsf: &BoundedStandardForm,
    a: &CscMatrix,
    b_rhs: &[f64],
    c: &[f64],
    options: &SolverOptions,
    ubs: &[f64],
) -> (BoundedOutcome, BoundedDualState) {
    let m = bsf.m;
    debug_assert_eq!(state.basis.len(), m);
    debug_assert_eq!(state.x_b.len(), m);
    debug_assert_eq!(state.at_upper.len(), bsf.n_total);
    debug_assert_eq!(state.is_basic.len(), bsf.n_total);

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

    // Early-exit before the verification pass; prevents budget overrun on
    // large warm-start solves.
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

    // One verification pass counts as one iteration (the pre-149 priced loop
    // incremented its counter before minting, and `iterations` flows into
    // the reported `SolverResult::iterations`).
    state.iterations = state.iterations.saturating_add(1);
    if let Some(outcome) = loop_stop_timeout(options, &state, c, ubs) {
        return (outcome, state);
    }

    // ub-violation scan (the lb side is verified inside the mint's fresh
    // recomputation; see `mint_bounded_optimal_after_fresh_reverify`).
    let ub_violation_row = match scan_ub_violations(c, &state, ubs, options) {
        Ok(row) => row,
        Err(obj) => return (BoundedOutcome::Timeout(obj), state),
    };
    if let Some(row) = ub_violation_row {
        return (BoundedOutcome::UbViolationOutOfScope { row }, state);
    }

    // Dual-feasible candidate: re-verify on a fresh x_b (bug-hunt P1).
    let outcome = mint_bounded_optimal_after_fresh_reverify(
        a,
        b_rhs,
        c,
        ubs,
        &mut state,
        &mut basis_mgr,
        options,
    );
    (outcome, state)
}

// ── Bounded-dual work counters (issue 118 Phase A instrumentation) ─────────
//
// Thread-local `Cell<u64>` counters following the MIP `build_rows`
// work-counter design (issues 121/130): the reading side (bench binaries)
// must reset, solve and snapshot on one thread (`--threads 1`). Thread-
// locality gives exact per-solve attribution even in test binaries that run
// other solves concurrently. The priced-loop counters (BTRAN / PRICE / BFRT
// FTRAN / eta / pivot commits / rho support, issue 118 Phase B) were removed
// with the priced body itself (issue 149); what remains counts the terminal
// verification that actually runs on every bounded-dispatch LP solve.

thread_local! {
    /// Terminal fresh-reverify FTRAN (`mint_bounded_optimal_after_fresh_reverify`).
    static FTRAN_REVERIFY_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// LU refactorizations actually executed inside the terminal reverify mint
    /// (issue 140: zero exactly when the mint reused the fresh factorization).
    static REVERIFY_REFACTORS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// `deadline_reached` calls inside the ub-violation row scan.
    static UBSCAN_DEADLINE_CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Snapshot of the bounded-dual work counters for the calling thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LpBoundedDualWorkSnapshot {
    /// Terminal reverify FTRAN invocations.
    pub ftran_reverify_calls: u64,
    /// LU refactorizations executed inside the terminal reverify mint. Zero
    /// means every mint reused the factorization its `iterate` already built
    /// (fresh-basis mint skip, issue 140).
    pub reverify_refactor_calls: u64,
    /// Deadline checks inside the ub-violation scan.
    pub ubscan_deadline_checks: u64,
}

/// Reads the calling thread's bounded-dual work counters. Reset, the measured solve and this read
/// must share one thread for exact single-solve attribution.
pub fn lp_bounded_dual_work_snapshot() -> LpBoundedDualWorkSnapshot {
    LpBoundedDualWorkSnapshot {
        ftran_reverify_calls: FTRAN_REVERIFY_CALLS.get(),
        reverify_refactor_calls: REVERIFY_REFACTORS.get(),
        ubscan_deadline_checks: UBSCAN_DEADLINE_CHECKS.get(),
    }
}

/// Zeroes the calling thread's bounded-dual work counters. Consumers reset before the measured
/// solve so the after-solve snapshot covers exactly one solve.
pub fn reset_lp_bounded_dual_work_counters() {
    FTRAN_REVERIFY_CALLS.set(0);
    REVERIFY_REFACTORS.set(0);
    UBSCAN_DEADLINE_CHECKS.set(0);
}

/// Env gate for *printing* the counters from bench/diag binaries
/// (`1` or `true`). The counters themselves are always-on (their cost
/// argument is in the header note above).
pub fn lp_bounded_dual_work_stats_enabled() -> bool {
    std::env::var("OTSPOT_LP_WORK_STATS")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// Objective value at a deadline exit from one of the verification scans.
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

/// Upper-bound violation row scan. Deadline expiry yields the timeout
/// objective as `Err`; the scan's deadline-check counter flushes only on a
/// completed pass, matching the pre-extraction flush (an aborted scan
/// contributes nothing).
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
    ubs: &[f64],
    state: &mut BoundedDualState,
    basis_mgr: &mut LuBasis,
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
    if options
        .cancel_flag
        .as_ref()
        .is_some_and(|f| f.load(Ordering::Relaxed))
    {
        return BoundedOutcome::Timeout(basic_obj(c, &state.basis, &state.x_b));
    }
    if !basis_mgr.is_fresh_factor_for(&state.basis) {
        let refactor_res = basis_mgr.force_refactor_timed(a, &state.basis, options.deadline);
        REVERIFY_REFACTORS.set(REVERIFY_REFACTORS.get() + 1);
        if let Err(reason) = refactor_res {
            if reason.is_singular_or_numerical() {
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
    BoundedOutcome::Optimal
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
    ubs: &[f64],
    state: &mut BoundedDualState,
    basis_mgr: &mut LuBasis,
    options: &SolverOptions,
) -> BoundedOutcome {
    mint_bounded_optimal_after_fresh_reverify(a, b_rhs, c, ubs, state, basis_mgr, options)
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
