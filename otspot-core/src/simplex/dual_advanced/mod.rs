//! Dual Simplex 法（dual.rs 拡張版）
//!
//! 既存dual.rs（warm-start基盤）を拡張し、Harris ratio test、
//! Dual Steepest Edge、Big-M Phase Iを備えたDual Simplexを提供する。
//!

use super::dual_common::outcome_to_result;
use super::pricing::{DualLeavingStrategy, MostInfeasibleLeaving};
use super::{build_bounded_standard_form_with_deadline_and_tol, BoundedStandardForm};
use super::{extract_dual_info, extract_solution, SimplexOutcome, StandardForm};
use crate::basis::{BasisManager, LuBasis};
use crate::options::{DualPricing, SolverOptions};
use crate::presolve::LpScalingResult;
use crate::problem::{LpProblem, SolveStatus, SolverResult};
use bounded_core::extract::bounded_obj;
use bounded_core::BoundedDualState;
use otspot_num::sparse::{CscMatrix, SparseVec};
use std::sync::atomic::{AtomicU64, Ordering};

pub mod bound_flip;
mod bounded_core;
mod core;
mod dispatch;
mod phase1;
mod pipeline;
pub mod ratio_test;
mod steepest_edge;

// Bounded-dual work counters (issue 118): expose through `crate::diag` for
// bench/diag binaries and the integration sentinel test.
pub use bounded_core::iterate::{
    lp_bounded_dual_work_snapshot, lp_bounded_dual_work_stats_enabled,
    reset_lp_bounded_dual_work_counters, LpBoundedDualWorkSnapshot,
};

static UB_VIOLATION_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static PHASE1_BOUND_VIOLATION_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static CRASH_INFEASIBLE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

fn fallback_profile_enabled() -> bool {
    crate::presolve::scaling::lp_scale_profile_enabled()
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SimplexFallbackSnapshot {
    pub ub_violation_out_of_scope: u64,
    pub phase1_bound_violation: u64,
    pub crash_infeasible: u64,
}

pub(crate) fn reset_fallback_profile() {
    UB_VIOLATION_FALLBACKS.store(0, Ordering::Relaxed);
    PHASE1_BOUND_VIOLATION_FALLBACKS.store(0, Ordering::Relaxed);
    CRASH_INFEASIBLE_FALLBACKS.store(0, Ordering::Relaxed);
}

pub(crate) fn fallback_profile_snapshot() -> SimplexFallbackSnapshot {
    SimplexFallbackSnapshot {
        ub_violation_out_of_scope: UB_VIOLATION_FALLBACKS.load(Ordering::Relaxed),
        phase1_bound_violation: PHASE1_BOUND_VIOLATION_FALLBACKS.load(Ordering::Relaxed),
        crash_infeasible: CRASH_INFEASIBLE_FALLBACKS.load(Ordering::Relaxed),
    }
}

pub(crate) fn fallback_profile_delta(
    before: SimplexFallbackSnapshot,
    after: SimplexFallbackSnapshot,
) -> SimplexFallbackSnapshot {
    SimplexFallbackSnapshot {
        ub_violation_out_of_scope: after
            .ub_violation_out_of_scope
            .saturating_sub(before.ub_violation_out_of_scope),
        phase1_bound_violation: after
            .phase1_bound_violation
            .saturating_sub(before.phase1_bound_violation),
        crash_infeasible: after
            .crash_infeasible
            .saturating_sub(before.crash_infeasible),
    }
}

// ── Legacy-path warm-start dispatch counters (sentinel tests only) ─────────
//
// Track whether a `warm_start` supplied to the *legacy* (non-bounded, `sf.m`
// -shaped) path above is actually accepted (dual-feasible, non-singular,
// correctly-shaped basis → `core::dual_simplex_core_advanced` runs) versus
// silently dropped to a cold start for any of its three reasons: shape/range
// mismatch (`warm.basis.len() != m` or an out-of-range index — falls through
// the outer `if` with no attempt at all), a singular basis
// (`LuBasis::new_timed` fails), or dual infeasibility under the new cost
// vector. Callers whose warm basis is built in this exact space (e.g.
// `mip::cuts`'s in-tree separation, via `disable_bounded_dispatch`) use
// these to prove their warm start is genuinely taken, not quietly
// discarded — [`legacy_warm_start_cold_fallback_total_count`] sums all three
// so "zero cold fallbacks" is a single check rather than three.

#[cfg(test)]
thread_local! {
    static LEGACY_WARM_START_ACCEPTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static LEGACY_WARM_START_SINGULAR_FALLBACK: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static LEGACY_WARM_START_SHAPE_MISMATCH_FALLBACK: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
    static LEGACY_WARM_START_DUAL_INFEASIBLE_FALLBACK: std::cell::Cell<u64> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_legacy_warm_start_counts() {
    LEGACY_WARM_START_ACCEPTED.with(|c| c.set(0));
    LEGACY_WARM_START_SINGULAR_FALLBACK.with(|c| c.set(0));
    LEGACY_WARM_START_SHAPE_MISMATCH_FALLBACK.with(|c| c.set(0));
    LEGACY_WARM_START_DUAL_INFEASIBLE_FALLBACK.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn legacy_warm_start_accepted_count() -> u64 {
    LEGACY_WARM_START_ACCEPTED.with(|c| c.get())
}

#[cfg(test)]
pub(crate) fn legacy_warm_start_singular_fallback_count() -> u64 {
    LEGACY_WARM_START_SINGULAR_FALLBACK.with(|c| c.get())
}

#[cfg(test)]
pub(crate) fn legacy_warm_start_shape_mismatch_fallback_count() -> u64 {
    LEGACY_WARM_START_SHAPE_MISMATCH_FALLBACK.with(|c| c.get())
}

#[cfg(test)]
pub(crate) fn legacy_warm_start_dual_infeasible_fallback_count() -> u64 {
    LEGACY_WARM_START_DUAL_INFEASIBLE_FALLBACK.with(|c| c.get())
}

/// Sum of all three ways a supplied `warm_start` falls back to a cold start
/// on the legacy path instead of being accepted — see this section's doc.
#[cfg(test)]
pub(crate) fn legacy_warm_start_cold_fallback_total_count() -> u64 {
    legacy_warm_start_singular_fallback_count()
        .saturating_add(legacy_warm_start_shape_mismatch_fallback_count())
        .saturating_add(legacy_warm_start_dual_infeasible_fallback_count())
}

#[cfg(test)]
fn bump_legacy_warm_start_accepted() {
    LEGACY_WARM_START_ACCEPTED.with(|c| c.set(c.get().saturating_add(1)));
}
#[cfg(not(test))]
#[inline(always)]
fn bump_legacy_warm_start_accepted() {}

#[cfg(test)]
fn bump_legacy_warm_start_singular_fallback() {
    LEGACY_WARM_START_SINGULAR_FALLBACK.with(|c| c.set(c.get().saturating_add(1)));
}
#[cfg(not(test))]
#[inline(always)]
fn bump_legacy_warm_start_singular_fallback() {}

#[cfg(test)]
fn bump_legacy_warm_start_shape_mismatch_fallback() {
    LEGACY_WARM_START_SHAPE_MISMATCH_FALLBACK.with(|c| c.set(c.get().saturating_add(1)));
}
#[cfg(not(test))]
#[inline(always)]
fn bump_legacy_warm_start_shape_mismatch_fallback() {}

#[cfg(test)]
fn bump_legacy_warm_start_dual_infeasible_fallback() {
    LEGACY_WARM_START_DUAL_INFEASIBLE_FALLBACK.with(|c| c.set(c.get().saturating_add(1)));
}
#[cfg(not(test))]
#[inline(always)]
fn bump_legacy_warm_start_dual_infeasible_fallback() {}

/// Applies deterministic per-row upward jitter to `x_B` with magnitude `mag`.
/// Row 0 always has frac=0 (Knuth PRNG: `0 * SPREAD_MULT = 0`), so the first
/// element is never modified; the jitter remains upward-only and keeps the
/// starting point primal-feasible (`x_B ≥ 0`).
fn perturb_x_b_with_mag(x_b: &mut [f64], mag: f64) {
    /// Odd 32-bit multiplier (Knuth LCG) spreading per-row jitter deterministically.
    const SPREAD_MULT: u64 = 2_654_435_761;
    for (i, v) in x_b.iter_mut().enumerate() {
        let frac = ((i as u64).wrapping_mul(SPREAD_MULT) & 0xFFFF_FFFF) as f64 / 4_294_967_296.0;
        *v += mag * (v.abs() + 1.0) * frac;
    }
}

// Test-only thread-local: when Some(mag), `maybe_perturb_initial_xb` applies
// the jitter with that explicit magnitude, bypassing the env-gated OnceLock.
// Set and restored via ScopedDisable; never leaks across test boundaries.
#[cfg(test)]
thread_local! {
    static PERTURB_MAG_OVERRIDE: std::cell::Cell<Option<f64>> =
        const { std::cell::Cell::new(None) };
}

/// Set the per-thread perturbation magnitude override (test use only).
#[cfg(test)]
pub(crate) fn set_perturb_mag_override(v: Option<f64>) {
    PERTURB_MAG_OVERRIDE.with(|c| c.set(v));
}

/// Apply the production jitter formula to `x_b` with explicit `mag`.
/// Bypasses the env-gated `OnceLock`; used by sentinels that need a
/// before/after-reconcile comparison at a known magnitude.
#[cfg(test)]
pub(crate) fn test_apply_perturb_with_mag(x_b: &mut [f64], mag: f64) {
    perturb_x_b_with_mag(x_b, mag);
}

/// Env-gated (`OTSPOT_PERTURB=1`) anti-degeneracy experiment: perturb the initial
/// basic values by a small per-row deterministic jitter. Because the bounded
/// primal core carries `x_B` forward incrementally, this is equivalent to an RHS
/// perturbation `b ← b + ξ` that breaks degenerate ties (`B⁻¹b` avoids exact
/// zeros) without touching the iteration logic. The terminal `reconcile`
/// recomputes `x_B = B⁻¹b` against the *true* `b` and validates feasibility, so a
/// perturbation that pushes the optimal basis infeasible falls back safely rather
/// than returning a wrong answer. Off by default — measurement only, not yet
/// bench-validated across the full LP suite.
fn maybe_perturb_initial_xb(x_b: &mut [f64]) {
    #[cfg(test)]
    if let Some(test_mag) = PERTURB_MAG_OVERRIDE.with(|c| c.get()) {
        perturb_x_b_with_mag(x_b, test_mag);
        return;
    }

    use std::sync::OnceLock;
    const PERTURB_MAG_DEFAULT: f64 = 1e-7;
    static MAG: OnceLock<Option<f64>> = OnceLock::new();
    let mag = *MAG.get_or_init(|| {
        let on = std::env::var("OTSPOT_PERTURB")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if !on {
            return None;
        }
        let m = std::env::var("OTSPOT_PERTURB_MAG")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|&v| v > 0.0)
            .unwrap_or(PERTURB_MAG_DEFAULT);
        Some(m)
    });
    let Some(mag) = mag else { return };
    perturb_x_b_with_mag(x_b, mag);
}

fn bounded_obj_from_state(c: &[f64], ubs: &[f64], state: &BoundedDualState) -> f64 {
    bounded_obj(
        c,
        &state.basis,
        &state.x_b,
        &state.at_upper,
        &state.is_basic,
        ubs,
    )
}

enum BoundedTerminalReconcile {
    Optimal(f64),
    Timeout(f64),
    BoundViolation,
    SingularBasis,
}

// Test-only observability: forces the *Nth* call to
// `reconcile_bounded_terminal_state` to report `BoundViolation` immediately,
// end-to-end reachable through `solve_lp_with`, without needing to
// manufacture real eta-drift deterministically. Counted (not a flat bool)
// because Phase I's own reconcile call must succeed normally first — forcing
// call 1 (Phase I) makes `run_phase1_then_phase2` bail to the legacy path
// before ever reaching call 2 (Phase II, the one the P1 honesty fix covers).
// Proves the fix end-to-end, not just at the unit level. `#[cfg(test)]`-only,
// zero production footprint.
#[cfg(test)]
thread_local! {
    static FORCE_BOUND_VIOLATION_ON_CALL: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static RECONCILE_CALL_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn test_force_bound_violation() -> bool {
    let n = RECONCILE_CALL_COUNT.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    FORCE_BOUND_VIOLATION_ON_CALL.with(std::cell::Cell::get) == Some(n)
}

fn reconcile_bounded_terminal_state(
    a: &CscMatrix,
    b: &[f64],
    c: &[f64],
    ubs: &[f64],
    state: &mut BoundedDualState,
    options: &SolverOptions,
) -> BoundedTerminalReconcile {
    #[cfg(test)]
    if test_force_bound_violation() {
        return BoundedTerminalReconcile::BoundViolation;
    }
    let mut rhs = b.to_vec();
    for (j, &at_ub) in state.at_upper.iter().enumerate() {
        if state.is_basic[j] || !at_ub {
            continue;
        }
        let ub = ubs[j];
        if !ub.is_finite() {
            continue;
        }
        let (rows, vals) = a.column(j);
        for (k, &row) in rows.iter().enumerate() {
            rhs[row] -= vals[k] * ub;
        }
    }

    let mut basis_mgr = match LuBasis::new_with_options(a, &state.basis, options) {
        Ok(bm) => bm,
        Err(otspot_num::SolverError::DeadlineExceeded) => {
            return BoundedTerminalReconcile::Timeout(bounded_obj_from_state(c, ubs, state));
        }
        Err(_) => return BoundedTerminalReconcile::SingularBasis,
    };
    let mut x_b_sv = SparseVec::from_dense(&rhs);
    basis_mgr.ftran(&mut x_b_sv);
    state.x_b = x_b_sv.to_dense();
    for v in state.x_b.iter_mut() {
        if v.abs() < options.clamp_tol {
            *v = 0.0;
        }
    }

    for (i, &x_i) in state.x_b.iter().enumerate() {
        if x_i < -options.primal_tol {
            return BoundedTerminalReconcile::BoundViolation;
        }
        let ub = ubs[state.basis[i]];
        if ub.is_finite() && x_i > ub + options.primal_tol {
            return BoundedTerminalReconcile::BoundViolation;
        }
    }
    let obj = bounded_obj_from_state(c, ubs, state);
    BoundedTerminalReconcile::Optimal(obj)
}

/// Builds a [`DualLeavingStrategy`] from `pricing`; DSE initialises *m* weights to 1.
fn make_leaving_strategy(pricing: DualPricing, m: usize) -> Box<dyn DualLeavingStrategy> {
    match pricing {
        DualPricing::MostInfeasible => Box::new(MostInfeasibleLeaving),
        DualPricing::SteepestEdge => Box::new(steepest_edge::DualSteepestEdgeLeaving::new(m)),
    }
}

/// Returns `true` when the given warm basis is dual-feasible under cost vector `c`,
/// i.e. all reduced costs r_j = c_j − y^T a_j ≥ −dual_tol for non-basic j.
///
/// A basis optimal for LP1 may be dual-infeasible if only `c` changes (not `b`).
/// Passing a dual-infeasible basis to the dual simplex causes it to exit as
/// "Optimal" (no lb-violations in x_B) with a wrong objective value.
fn warm_basis_is_dual_feasible(
    a: &otspot_num::sparse::CscMatrix,
    c: &[f64],
    basis_mgr: &mut LuBasis,
    basis: &[usize],
    is_basic: &[bool],
    n_price: usize,
    m: usize,
    dual_tol: f64,
    threads: usize,
) -> bool {
    let rc = super::dual_common::compute_reduced_costs(
        a, c, basis_mgr, is_basic, n_price, m, basis, threads,
    );
    rc.iter()
        .enumerate()
        .all(|(j, &r)| is_basic[j] || r >= -dual_tol)
}

/// Dual Simplex強化版エントリポイント
///
/// warm-start提供時: 基底からx_Bを再計算し、dual_simplex_core_advancedを実行
/// cold-start (Le-only): コスト摂動でDual実行可能性を確保し、Harris ratio testで最適化
/// cold-start (Ge/Eq含む): dual::two_phase_dual_simplexにフォールバック
pub(crate) fn solve_dual_advanced(
    mut sf: StandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
) -> SolverResult {
    // The first basis check preserves the initial objective on cancellation.
    if options.local_deadline_expired() {
        return SolverResult::timeout();
    }
    // Bounded path: problems with finite upper bounds use BFRT-aware iteration.
    // Two sub-paths gated on the BSF shape:
    //   - Le-only (num_artificial == 0)        → `try_bounded` (dual BFRT then primal).
    //   - Has artificials (num_artificial > 0) → `try_bounded_phase1_eq` (augmented
    //     primal Phase I+II); preserves m (no UB-row blow-up).
    // Le / Ge / Eq rows are handled uniformly: the constraint sense only sets the
    // standard-form slack sign and `needs_artificial`, both already baked into
    // `bsf`. Phase I minimises Σ artificials independent of the original sense, so
    // Ge needs no special path. A spurious "Optimal" is still caught by
    // `guard_lp_optimal` at the entry, so opening Ge cannot return a wrong answer.
    // `options.disable_bounded_dispatch` forces the legacy (sf.m-shaped) path
    // below unconditionally — used by callers whose warm-start basis was built
    // in that larger space (see the field's doc) and by this module's own
    // no-op-proof tests.
    if !options.disable_bounded_dispatch && problem.bounds.iter().any(|&(_, ub)| ub.is_finite()) {
        let Some(bsf) = build_bounded_standard_form_with_deadline_and_tol(
            problem,
            options.deadline,
            options.primal_tol,
        ) else {
            return SolverResult::timeout();
        };
        if bsf.num_artificial == 0 {
            if let Some(result) = try_bounded(&bsf, problem, options) {
                return result;
            }
            // UbViolationOutOfScope → fall through to legacy path
        } else if let Some(result) = try_bounded_phase1_eq(&bsf, problem, options) {
            return result;
            // Phase I infeasibility undecided → fall through to legacy path
        }
    }

    let m = sf.m;
    // Legacy-path scale triple, materialized only in the branches that
    // consume it (`legacy_scale_triple`). The previous eager pre-warm
    // position pinned a full scaled copy across the entire legacy window
    // even on the Ge/Eq two-phase branch — which consumes its own
    // equilibration further down and never reads the pre-warm copy — so
    // there the copy was pure idle residency next to the standard-form
    // matrix and the deeper pass's working copy.

    if let Some(warm) = &options.warm_start {
        // Warm start: 提供された基底でx_Bを新しいRHSから再計算
        if warm.basis.len() == m && warm.basis.iter().all(|&idx| idx < sf.n_total) {
            let Some((a, b, c, row_scale, col_scale)) = super::legacy_scale_triple(&sf, options)
            else {
                return SolverResult::timeout();
            };
            let mut basis = warm.basis.clone();

            match LuBasis::new_with_options(&a, &basis, options) {
                Ok(mut basis_mgr) => {
                    // x_B = B^{-1} b_new (FTRANで計算)
                    let mut x_b_sv = SparseVec::from_dense(&b);
                    basis_mgr.ftran(&mut x_b_sv);
                    let mut x_b = x_b_sv.to_dense();

                    // Guard: dual simplex requires r_j ≥ 0 for all non-basic j.
                    // A basis optimal for LP1 is dual-infeasible when only c changes,
                    // causing dual simplex to exit as Optimal with wrong objective.
                    // Fall through to cold start if the basis is dual-infeasible.
                    let is_basic: Vec<bool> = {
                        let mut v = vec![false; sf.n_total];
                        for &j in &basis {
                            v[j] = true;
                        }
                        v
                    };
                    if !warm_basis_is_dual_feasible(
                        &a,
                        &c,
                        &mut basis_mgr,
                        &basis,
                        &is_basic,
                        sf.n_total,
                        m,
                        options.dual_tol,
                        options.effective_threads(),
                    ) {
                        // dual infeasible under new c → cold start
                        bump_legacy_warm_start_dual_infeasible_fallback();
                    } else {
                        let mut leaving = make_leaving_strategy(options.dual_pricing, m);
                        let mut total_iters: usize = 0;
                        let outcome = core::dual_simplex_core_advanced(
                            &a,
                            &mut x_b,
                            &c,
                            &b,
                            &mut basis,
                            m,
                            sf.n_total,
                            sf.n_total,
                            false, // warm-start: classical Bland, no fallback ⇒ never yield
                            options,
                            leaving.as_mut(),
                            &mut total_iters,
                        );

                        let mut result = outcome_to_result(
                            outcome, &sf, problem, &basis, &x_b, &col_scale, &row_scale, true,
                            options,
                        );
                        result.iterations = total_iters;
                        bump_legacy_warm_start_accepted();
                        return result;
                    }
                }
                Err(_) => {
                    // 基底が特異 → cold-startにフォールバック
                    bump_legacy_warm_start_singular_fallback();
                }
            }
        } else {
            // 基底長/範囲不一致 (bounded fast path 等、別空間の基底) →
            // cold-startにフォールバック
            bump_legacy_warm_start_shape_mismatch_fallback();
        }
    }

    // cold-start: Le-only問題（人工変数不要）はHarris dual simplexを使用
    if sf.num_artificial == 0 {
        let Some((a, b, c, row_scale, col_scale)) = super::legacy_scale_triple(&sf, options) else {
            return SolverResult::timeout();
        };
        return cold_start_advanced(&sf, problem, options, &a, &b, &c, &row_scale, &col_scale);
    }

    // Cold-start with Ge/Eq constraints: try the standard two-phase simplex
    // path first. On feasible-but-degenerate LPs (d6cube/pds-10 class), Big-M
    // Phase I can spend the whole budget in its augmented Phase II even though
    // the regular primal path quickly finds a feasible incumbent and may finish.
    //
    // Big-M remains the fallback for cases where primal Phase I never produced
    // a feasible incumbent, or where primal reported Infeasible without a
    // verifiable Farkas ray.
    //
    // The single equilibration that this branch's deeper passes always
    // built themselves internally, hoisted to the caller so the unscaled
    // standard-form matrix can be released before the LU + iteration window
    // below. The None-timeout mirrors the shape the deeper pass minted when
    // its own scaling lost the deadline.
    let Some(inputs) = super::legacy_scale_triple(&sf, options) else {
        return SolverResult {
            status: SolveStatus::Timeout,
            objective: f64::INFINITY,
            ..Default::default()
        };
    };
    if options.use_ruiz_scaling {
        // Both attempts consume the same scaled inputs.
        sf.a = CscMatrix::new(sf.m, sf.n_total);
    }
    let (a, b, c, row_scale, col_scale) = &inputs;
    let primal_result = super::dual::two_phase_dual_simplex_scaled(
        &sf, problem, options, a, b, c, row_scale, col_scale,
    );
    finish_two_phase(&sf, problem, options, &inputs, primal_result)
}

fn finish_two_phase(
    sf: &StandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
    inputs: &LpScalingResult,
    primal_result: SolverResult,
) -> SolverResult {
    let (a, b, c, row_scale, col_scale) = inputs;
    let retry = || {
        big_m_retry(
            sf,
            problem,
            options,
            a,
            b,
            c,
            row_scale,
            col_scale,
            primal_result.iterations,
        )
    };
    match primal_result.status {
        SolveStatus::Timeout | SolveStatus::MaxIterations if primal_result.solution.is_empty() => {
            let Some(bigm_result) = retry() else {
                return primal_result;
            };
            if bigm_result.status == SolveStatus::Timeout {
                SolverResult {
                    iterations: bigm_result.iterations,
                    ..primal_result
                }
            } else {
                bigm_result
            }
        }
        SolveStatus::Infeasible if primal_result.dual_solution.is_empty() => {
            let Some(bigm_result) = retry() else {
                return infeasible_without_ray_after_exhausted_retry(primal_result, options);
            };
            if bigm_result.status == SolveStatus::Timeout {
                SolverResult {
                    status: SolveStatus::Timeout,
                    iterations: bigm_result.iterations,
                    ..primal_result
                }
            } else {
                bigm_result
            }
        }
        _ => primal_result,
    }
}

/// `primal_result`'s `Infeasible` claim (no Farkas ray — the caller's
/// sibling arm already claimed the verified case) when the Big-M retry
/// never ran because the shared budget was exhausted first (Opus review
/// follow-up, P2-2). Reporting `Infeasible` here would mint an unverified
/// certificate purely because a resource cap happened to bind before
/// verification could occur; the honest status is `stop_status`'s
/// clock-recheck, the same one every other resource-limited dead-end in
/// this module family uses.
fn infeasible_without_ray_after_exhausted_retry(
    primal_result: SolverResult,
    options: &SolverOptions,
) -> SolverResult {
    SolverResult {
        status: super::stop_status(!primal_result.solution.is_empty(), options),
        ..primal_result
    }
}

/// Runs the Big-M cold-start retry for an inconclusive primal-path result
/// (`primal_iterations` is that attempt's own already-spent iteration
/// count). Mirrors `solve_relaxation_with_scaling_retry`'s established
/// first-attempt accounting (Codex round 3, P1): the retry re-solves the
/// *same* relaxation the primal attempt already spent `primal_iterations`
/// on, so it must not receive a fresh copy of `options.max_iters` — handing
/// it the same limit again would let one relaxation solve spend up to 2x its
/// allowance whenever the primal path exhausts its budget without
/// converging. `None` once nothing remains of the shared cap: an attempt
/// that stalled at exactly the remaining budget gains nothing from a Big-M
/// retry that would immediately hit the same (now zero) cap. The returned
/// result's `iterations` always includes `primal_iterations` — both
/// attempts genuinely ran, regardless of the retry's own outcome (mirrors
/// the scaling-retry's P3-F fix, which folded it in unconditionally rather
/// than only on a Timeout-carrying path).
#[allow(clippy::too_many_arguments)]
fn big_m_retry(
    sf: &StandardForm,
    problem: &LpProblem,
    options: &SolverOptions,
    a: &CscMatrix,
    b: &[f64],
    c: &[f64],
    row_scale: &[f64],
    col_scale: &[f64],
    primal_iterations: usize,
) -> Option<SolverResult> {
    let mut capped_options;
    let bigm_options = match options.max_iters {
        Some(cap) => {
            let remaining = cap.saturating_sub(primal_iterations as u64);
            if remaining == 0 {
                return None;
            }
            capped_options = options.clone();
            capped_options.max_iters = Some(remaining);
            &capped_options
        }
        None => options,
    };
    let mut bigm_result =
        phase1::big_m_cold_start_observed(sf, problem, bigm_options, a, b, c, row_scale, col_scale);
    bigm_result.iterations = bigm_result.iterations.saturating_add(primal_iterations);
    Some(bigm_result)
}

// ── Bounded (BFRT) path ───────────────────────────────────────────────────────

#[cfg(test)]
use dispatch::diag_basis_initial_x_b;
use dispatch::{try_bounded, try_bounded_phase1_eq};
use pipeline::cold_start_advanced;

// ── Wiring sentinels ──────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::{SolverOptions, WarmStartBasis};
    use crate::problem::{ConstraintType, LpProblem, SolveStatus};
    use crate::simplex::dual_advanced::bound_flip::{
        bfrt_flip_invocations, reset_bfrt_flip_invocations,
    };
    use crate::simplex::standard_form::build_standard_form;

    /// min -x0 - x1, x0+x1 ≤ 6, x0-x1 ≤ 2, 0 ≤ x0 ≤ 4, 0 ≤ x1 ≤ 4
    /// Known optimal: x0=4, x1=2, obj=-6.
    fn lp_2x2_boxed() -> LpProblem {
        use otspot_num::sparse::CscMatrix;
        let a =
            CscMatrix::from_triplets(&[0, 1, 0, 1], &[0, 0, 1, 1], &[1.0, 1.0, 1.0, -1.0], 2, 2)
                .unwrap();
        LpProblem::new_general(
            vec![-1.0, -1.0],
            a,
            vec![6.0, 2.0],
            vec![ConstraintType::Le, ConstraintType::Le],
            vec![(0.0, 4.0), (0.0, 4.0)],
            None,
        )
        .unwrap()
    }

    /// min -x0 - 3*x1, x0+x1 ≤ 5, 0 ≤ x0 ≤ 4, 0 ≤ x1 ≤ 2.
    /// Pricing scores: x1=3 > x0=1, so x1 enters first. The ratio test gives
    /// min_step=5 but ub_x1=2 < 5, triggering a Phase 2 primal BFRT flip.
    /// After the flip, x0 enters the basis at value 3.
    /// Optimal: x0=3 (basic), x1=2 (non-basic at ub), obj=-3-6=-9.
    fn lp_flip_trigger() -> LpProblem {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        LpProblem::new_general(
            vec![-1.0, -3.0],
            a,
            vec![5.0],
            vec![ConstraintType::Le],
            vec![(0.0, 4.0), (0.0, 2.0)],
            None,
        )
        .unwrap()
    }

    fn lp_no_ub() -> LpProblem {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        LpProblem::new_general(
            vec![1.0, 2.0],
            a,
            vec![5.0],
            vec![ConstraintType::Le],
            vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
            None,
        )
        .unwrap()
    }

    /// Unscaled `(a, b, c, row_scale, col_scale)` for `lp`'s standard form —
    /// the identity-scaling tuple `solve_dual_advanced` itself builds when
    /// `use_ruiz_scaling` is false, reused here so `big_m_retry` tests don't
    /// need the full Ruiz-equilibration machinery.
    fn unscaled_form(sf: &StandardForm) -> (CscMatrix, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        (
            sf.a.clone(),
            sf.b.clone(),
            sf.c.clone(),
            vec![1.0; sf.m],
            vec![1.0; sf.n_total],
        )
    }

    #[test]
    fn lp_reuse_big_m_requires_no_new_scaling_even_at_the_work_limit() {
        use crate::simplex::{legacy_scale_triple, LEGACY_SCALE_CALLS};
        let lp = LpProblem::new_general(
            vec![3.],
            CscMatrix::from_triplets(&[0], &[0], &[4.], 1, 1).unwrap(),
            vec![8.],
            vec![ConstraintType::Eq],
            vec![(0., f64::INFINITY)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let mut calls = Vec::new();
        for ruiz in [true, false] {
            for cap in [100, 1] {
                for status in [
                    SolveStatus::MaxIterations,
                    SolveStatus::Timeout,
                    SolveStatus::Infeasible,
                ] {
                    let options = SolverOptions {
                        max_iters: Some(cap),
                        use_ruiz_scaling: ruiz,
                        ..Default::default()
                    };
                    let raw = SolverResult {
                        status: status.clone(),
                        iterations: 1,
                        ..Default::default()
                    };
                    LEGACY_SCALE_CALLS.set(0);
                    let inputs = legacy_scale_triple(&sf, &options).unwrap();
                    let result = finish_two_phase(&sf, &lp, &options, &inputs, raw);
                    if cap == 1 {
                        let expected = if status == SolveStatus::Infeasible {
                            SolveStatus::MaxIterations
                        } else {
                            status
                        };
                        assert_eq!(result.status, expected);
                        assert_eq!(result.iterations, 1);
                    } else {
                        // 4x=8 fixes x at 2, independent of scaling.
                        assert_eq!(result.status, SolveStatus::Optimal);
                        assert_eq!(result.solution, [2.]);
                        assert_eq!(result.objective, 6.);
                    }
                    calls.push(LEGACY_SCALE_CALLS.get());
                }
            }
        }
        assert_eq!(calls, [1; 12]);
    }

    /// SENTINEL (Codex round 3, P1): the Big-M retry's own `max_iters` is
    /// `cap - primal_iterations`, not a fresh copy of `options.max_iters` —
    /// mirrors `solve_relaxation_with_scaling_retry`'s established
    /// first-attempt accounting. Also checks the returned result's
    /// `iterations` includes `primal_iterations` by comparing against a
    /// direct, unmerged `big_m_cold_start` call with the same reduced cap.
    ///
    /// Sentinel: passing `options` (the uncapped original) straight through
    /// to `phase1::big_m_cold_start` instead of `bigm_options` makes the
    /// observed `max_iters` assertion fail; dropping the final
    /// `saturating_add` makes the iteration-count assertion fail.
    #[test]
    fn big_m_retry_pre_charges_the_primal_attempts_iterations() {
        let lp = lp_no_ub();
        let sf = build_standard_form(&lp);
        let (a, b, c, row_scale, col_scale) = unscaled_form(&sf);
        const CAP: u64 = 1_000;
        const PRIMAL_ITERS: usize = 7;
        let options = SolverOptions {
            use_ruiz_scaling: false,
            max_iters: Some(CAP),
            ..SolverOptions::default()
        };

        let direct = phase1::big_m_cold_start(
            &sf,
            &lp,
            &SolverOptions {
                max_iters: Some(CAP - PRIMAL_ITERS as u64),
                ..options.clone()
            },
            &a,
            &b,
            &c,
            &row_scale,
            &col_scale,
        );

        let result = big_m_retry(
            &sf,
            &lp,
            &options,
            &a,
            &b,
            &c,
            &row_scale,
            &col_scale,
            PRIMAL_ITERS,
        )
        .expect("budget remains, retry must proceed");

        let observed_max_iters = phase1::last_big_m_cold_start_max_iters();
        assert_eq!(
            observed_max_iters,
            Some(CAP - PRIMAL_ITERS as u64),
            "the retry's own max_iters must be cap - primal_iterations"
        );
        assert_eq!(
            result.iterations,
            direct.iterations + PRIMAL_ITERS,
            "the returned iterations must include the primal attempt's count"
        );
    }

    /// SENTINEL (Codex round 3, P1): once the primal attempt already
    /// consumed the entire shared cap, the Big-M retry must be skipped
    /// outright (`None`), not run with a zero/negative-then-saturated cap.
    ///
    /// Sentinel: replacing the `remaining == 0` check with `false` (always
    /// retry) makes this return `Some(_)` instead of `None`.
    #[test]
    fn big_m_retry_skips_when_the_shared_cap_is_exhausted() {
        let lp = lp_no_ub();
        let sf = build_standard_form(&lp);
        let (a, b, c, row_scale, col_scale) = unscaled_form(&sf);
        let options = SolverOptions {
            use_ruiz_scaling: false,
            max_iters: Some(50),
            ..SolverOptions::default()
        };

        let result = big_m_retry(&sf, &lp, &options, &a, &b, &c, &row_scale, &col_scale, 50);

        assert!(
            result.is_none(),
            "a primal attempt that already spent the entire cap must skip the retry"
        );
    }

    /// Companion: when `options.max_iters` is `None` (no shared cap
    /// configured at all), the retry must not introduce an artificial one.
    #[test]
    fn big_m_retry_does_not_introduce_a_cap_when_none_is_configured() {
        let lp = lp_no_ub();
        let sf = build_standard_form(&lp);
        let (a, b, c, row_scale, col_scale) = unscaled_form(&sf);
        let options = SolverOptions {
            use_ruiz_scaling: false,
            max_iters: None,
            ..SolverOptions::default()
        };

        let result = big_m_retry(&sf, &lp, &options, &a, &b, &c, &row_scale, &col_scale, 123);
        assert!(result.is_some());

        let observed_max_iters = phase1::last_big_m_cold_start_max_iters();
        assert_eq!(
            observed_max_iters,
            Some(u64::MAX),
            "no configured cap must not gain one from the retry accounting"
        );
    }

    /// SENTINEL (Opus review follow-up, P2-2): an `Infeasible` primal result
    /// with no Farkas ray, whose Big-M retry never ran because the shared
    /// budget was already exhausted, must not self-report as `Infeasible` —
    /// that claim was never corroborated, so reporting it would mint an
    /// unverified certificate purely because a resource cap bound first.
    /// The honest fallback is `stop_status`'s clock-recheck: `MaxIterations`
    /// with no incumbent and no external stop active (this test's case), or
    /// `Timeout` had a genuine deadline/cancel actually fired.
    ///
    /// Sentinel: reverting to `primal_result` unchanged (dropping the
    /// `stop_status` reclassification) leaves `status == Infeasible`,
    /// failing both assertions below.
    #[test]
    fn infeasible_without_ray_after_exhausted_retry_does_not_self_report_as_infeasible() {
        let primal_result = SolverResult {
            status: SolveStatus::Infeasible,
            solution: vec![],
            dual_solution: vec![],
            iterations: 10,
            ..SolverResult::default()
        };
        let options = SolverOptions::default();
        assert!(
            options.deadline.is_none() && options.cancel_flag.is_none(),
            "test premise: no external stop condition must be active"
        );

        let r = infeasible_without_ray_after_exhausted_retry(primal_result, &options);

        assert_ne!(
            r.status,
            SolveStatus::Infeasible,
            "an uncorroborated Infeasible claim must not survive a budget-exhausted retry skip"
        );
        assert_eq!(
            r.status,
            SolveStatus::MaxIterations,
            "no incumbent and no external stop must classify as MaxIterations, got {:?}",
            r.status
        );
    }

    #[test]
    fn bound_violation_timeout_objective_uses_restored_incumbent() {
        use otspot_num::sparse::CscMatrix;

        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let b = vec![1.0];
        let c = vec![10.0, 1.0];
        let ubs = vec![3.0, 10.0];
        let mut state = BoundedDualState {
            basis: vec![1],
            at_upper: vec![true, false],
            x_b: vec![0.5],
            is_basic: vec![false, true],
            iterations: 0,
            price_start: 0,
        };
        let pre_reconcile_x_b = state.x_b.clone();

        assert!(matches!(
            reconcile_bounded_terminal_state(
                &a,
                &b,
                &c,
                &ubs,
                &mut state,
                &SolverOptions::default()
            ),
            BoundedTerminalReconcile::BoundViolation
        ));
        let invalid_obj = bounded_obj_from_state(&c, &ubs, &state);
        state.x_b = pre_reconcile_x_b;
        let timeout_obj = bounded_obj_from_state(&c, &ubs, &state);
        let restored_solution = [ubs[0], state.x_b[0]];
        let recomputed_obj: f64 = c
            .iter()
            .zip(restored_solution.iter())
            .map(|(&c_j, &x_j)| c_j * x_j)
            .sum();

        assert_ne!(invalid_obj, timeout_obj);
        assert_eq!(timeout_obj, recomputed_obj);
    }

    /// **Flip > 0 sentinel**: solving a boxed LP via `solve_dual_advanced`
    /// must exercise at least one Phase 2 primal BFRT flip (entering variable
    /// hits its upper bound before any basis row leaves).
    ///
    /// No-op proof: `bfrt_wiring_flip_count_positive_noop_proof` verifies that
    /// disabling the bounded dispatch makes flip count = 0.
    #[test]
    fn bfrt_wiring_flip_count_positive() {
        let lp = lp_flip_trigger();
        let sf = build_standard_form(&lp);
        reset_bfrt_flip_invocations();
        let result = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        let flips = bfrt_flip_invocations();
        assert_eq!(
            result.status,
            SolveStatus::Optimal,
            "expected Optimal, got {:?}",
            result.status
        );
        assert!(
            (result.objective - (-9.0)).abs() < 1e-5,
            "expected obj=-9, got {:.6e}",
            result.objective
        );
        assert!(
            flips > 0,
            "bfrt_wiring_flip_count_positive: flip count = 0, bounded path not exercised"
        );
    }

    /// **No-op proof**: disabling bounded dispatch causes flip count = 0.
    /// This sentinel must FAIL whenever the bounded path is bypassed.
    #[test]
    fn bfrt_wiring_flip_count_positive_noop_proof() {
        let lp = lp_flip_trigger();
        let sf = build_standard_form(&lp);
        let options = SolverOptions {
            disable_bounded_dispatch: true,
            ..SolverOptions::default()
        };
        reset_bfrt_flip_invocations();
        let result = solve_dual_advanced(sf.clone(), &lp, &options);
        let flips_disabled = bfrt_flip_invocations();
        assert_eq!(
            flips_disabled, 0,
            "noop proof: expected 0 flips with bounded dispatch disabled, got {flips_disabled}"
        );
        assert_eq!(result.status, SolveStatus::Optimal);
    }

    /// **Multi-pattern coverage**: three LP shapes all reach Optimal.
    /// Pattern 2 (flip-trigger, finite UBs) asserts flip count > 0 as a
    /// load-bearing sentinel — fails if bounded dispatch is bypassed.
    #[test]
    fn bfrt_wiring_multi_pattern_correct() {
        // Pattern 1: 2x2 boxed — bounded path, Phase 2 converges without BFRT flip.
        {
            let lp = lp_2x2_boxed();
            let sf = build_standard_form(&lp);
            let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
            assert_eq!(r.status, SolveStatus::Optimal, "pattern 1 status");
            assert!(
                (r.objective - (-6.0)).abs() < 1e-5,
                "pattern 1 obj={}",
                r.objective
            );
        }
        // Pattern 2: flip-trigger LP — entering variable hits its UB before leaving
        // row. Flip count > 0 confirms the BFRT flip path in Phase 2 is reachable.
        {
            let lp = lp_flip_trigger();
            let sf = build_standard_form(&lp);
            reset_bfrt_flip_invocations();
            let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
            let flips = bfrt_flip_invocations();
            assert_eq!(r.status, SolveStatus::Optimal, "pattern 2 status");
            assert!(
                (r.objective - (-9.0)).abs() < 1e-5,
                "pattern 2 obj={}",
                r.objective
            );
            assert!(
                flips > 0,
                "pattern 2: flip count = 0, bounded path not exercised"
            );
        }
        // Pattern 3: no UBs → legacy path, no flip assertion.
        {
            let lp = lp_no_ub();
            let sf = build_standard_form(&lp);
            let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
            assert_eq!(r.status, SolveStatus::Optimal, "pattern 3 status");
        }
    }

    /// **Ge + UB bounded path (sentinel):** a `Ge`-constrained LP with finite
    /// upper bounds must solve via the bounded Phase I path, not the legacy
    /// UB-row-expanded path. The bounded path emits a `warm_start_basis`; the
    /// legacy `two_phase_dual_simplex` cold path does not.
    ///
    /// No-op proof: re-adding the `!has_ge` gate in `solve_dual_advanced` routes
    /// this LP to the legacy path, which returns `warm_start_basis = None`,
    /// failing the `is_some()` assertion. The objective check guards correctness
    /// of the opened path (a wrong dual sign would be demoted by guard_lp_optimal
    /// upstream, but here we assert the raw Optimal value directly).
    #[test]
    fn ge_with_ub_solves_via_bounded_path_with_warm_basis() {
        use otspot_num::sparse::CscMatrix;
        // min x + y  s.t.  x + y >= 3 (Ge),  0 <= x,y <= 4.
        // Optimal: x + y = 3 (any split), obj = 3.
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 4.0), (0.0, 4.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(
            r.status,
            SolveStatus::Optimal,
            "Ge+UB status: {:?}",
            r.status
        );
        assert!(
            (r.objective - 3.0).abs() < 1e-6,
            "Ge+UB obj={} expected 3",
            r.objective
        );
        assert!(
            r.warm_start_basis.is_some(),
            "Ge+UB must route to the bounded path (emits warm_start_basis); \
             None means it fell back to the legacy path (has_ge gate re-added)"
        );
    }

    /// **Ge infeasible (sentinel):** a Ge-constrained LP whose Ge bound exceeds the
    /// variable's upper bound must solve to Infeasible via the bounded path.
    ///
    /// LP: min x  s.t. x ≥ 5 (Ge),  0 ≤ x ≤ 3.
    /// The Ge constraint requires x ≥ 5 but the UB forces x ≤ 3; infeasible.
    /// The finite UB causes the bounded Phase I path to be taken.
    ///
    /// No-op proof: if Phase I incorrectly declares artificials = 0 for an
    /// infeasible Ge system, the solver returns Optimal or SuboptimalSolution,
    /// failing the Infeasible assertion.
    #[test]
    fn ge_infeasible_bounded_path_returns_infeasible() {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0],
            a,
            vec![5.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 3.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(
            r.status,
            SolveStatus::Infeasible,
            "Ge infeasible LP (x>=5, UB=3) must be Infeasible, got {:?} (obj={:.6e})",
            r.status,
            r.objective
        );
    }

    /// **Ge at-upper-bound (sentinel):** in a Ge LP whose optimal places a
    /// variable non-basic at its upper bound, `extract_solution_bounded` must
    /// apply the `at_upper` correction so the solution and objective are correct.
    ///
    /// LP: min -x  s.t. x ≥ 2 (Ge),  0 ≤ x ≤ 3.
    /// Optimal: x = 3 (at UB, non-basic), obj = -3.
    ///
    /// No-op proof: `bounded_core::set_at_upper_apply_disabled(true)` causes
    /// `extract_solution_bounded` to leave x at 0 instead of its upper bound,
    /// yielding obj = 0 ≠ -3 and failing the objective assertion.
    #[test]
    fn ge_at_upper_bound_solution_extracted_correctly() {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![-1.0],
            a,
            vec![2.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 3.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(
            r.status,
            SolveStatus::Optimal,
            "Ge at-UB LP status: {:?}",
            r.status
        );
        assert!(
            (r.objective - (-3.0)).abs() < 1e-6,
            "Ge at-UB obj={:.6e} expected -3 (x should be at UB=3); \
             disabled at_upper correction would yield obj=0",
            r.objective
        );
        assert!(
            r.solution.first().copied().unwrap_or(0.0) > 2.5,
            "Ge at-UB solution[0]={:.6e} expected ≈3 (at upper bound)",
            r.solution.first().copied().unwrap_or(0.0)
        );
    }

    /// **Ge + Eq + Le mixed (sentinel):** a LP with all three constraint kinds
    /// (multiple artificials) must solve correctly via the bounded Phase I path.
    ///
    /// LP: min x + y + z
    ///       x + y ≥ 2  (Ge)
    ///       x     = 1  (Eq)
    ///       y + z ≤ 3  (Le)
    ///       0 ≤ x,y,z ≤ 4
    ///
    /// Optimal (by hand): x=1 (Eq), y=1 (Ge binding, minimize y+z with z≥0),
    /// z=0, obj=2.
    ///
    /// No-op proof: if Ge or Eq artificials are mishandled (wrong Phase I
    /// placement or incorrect basis injection), the solver returns a wrong
    /// status or objective, failing the assertions below.
    #[test]
    fn ge_eq_le_mixed_types_solve_correctly() {
        use crate::test_kkt::assert_solver_invariants_lp;
        use otspot_num::sparse::CscMatrix;
        // rows=[0,0,1,2,2], cols=[0,1,0,1,2]:
        //   Row 0 (Ge): x + y >= 2
        //   Row 1 (Eq): x     = 1
        //   Row 2 (Le): y + z <= 3
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 2, 2],
            &[0, 1, 0, 1, 2],
            &[1.0, 1.0, 1.0, 1.0, 1.0],
            3,
            3,
        )
        .unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0, 1.0],
            a,
            vec![2.0, 1.0, 3.0],
            vec![ConstraintType::Ge, ConstraintType::Eq, ConstraintType::Le],
            vec![(0.0, 4.0), (0.0, 4.0), (0.0, 4.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(
            r.status,
            SolveStatus::Optimal,
            "Ge+Eq+Le mixed LP must be Optimal, got {:?}",
            r.status
        );
        assert!(
            (r.objective - 2.0).abs() < 1e-6,
            "Ge+Eq+Le obj={:.6e} expected 2.0",
            r.objective
        );
        assert_solver_invariants_lp(&r, &lp);
    }

    /// **Ge dual sign (sentinel):** for a min LP with a binding Ge constraint,
    /// `dual_solution[i]` must be ≥ 0 (LP simplex convention: Ge dual ≥ 0).
    ///
    /// LP: min x + y  s.t. x + y ≥ 3 (Ge),  0 ≤ x,y ≤ 4.
    /// Optimal: x + y = 3 (binding), obj = 3.
    /// KKT stationarity: 1 - 1·y0 = 0 ⟹ y0 = 1 > 0. ✓
    ///
    /// No-op proof: if `extract_dual_info_bounded` applies the wrong negation
    /// for a `row_negated` Ge row, `dual_solution[0]` becomes ≤ −1, failing
    /// both the sign assertion and `assert_solver_invariants_lp` dual-sign check.
    #[test]
    fn ge_dual_sign_nonnegative_in_min_problem() {
        use crate::test_kkt::assert_solver_invariants_lp;
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 4.0), (0.0, 4.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(
            r.status,
            SolveStatus::Optimal,
            "Ge dual status: {:?}",
            r.status
        );
        assert!(
            (r.objective - 3.0).abs() < 1e-6,
            "Ge dual obj={:.6e} expected 3",
            r.objective
        );
        assert!(
            !r.dual_solution.is_empty(),
            "dual_solution must be non-empty for Ge dual sign check"
        );
        assert!(
            r.dual_solution[0] >= -1e-6,
            "Ge dual (LP simplex convention) must be ≥ 0 for binding Ge in min LP, \
             got {:.6e}; wrong row_negated sign in extract_dual_info_bounded would yield ≤ -1",
            r.dual_solution[0]
        );
        // Quantitative check: KKT stationarity gives y0 = 1 for this LP.
        assert!(
            r.dual_solution[0] > 0.5,
            "Ge dual expected ≈1.0 (KKT stationarity: 1 - y0 = 0), got {:.6e}",
            r.dual_solution[0]
        );
        assert_solver_invariants_lp(&r, &lp);
    }

    /// **P2-B** — Warm start is accepted even when the warm basis has
    /// lb-violations after a b-perturbation (legacy path, no finite UBs).
    ///
    /// LP: min -3x0 - x1, x0+x1≤4, x0≤3, x1≤2, x0,x1 ≥ 0.
    /// Cold optimal: x0=3, x1=1, obj=-10. Warm basis = {x0, x1, s2}.
    /// Perturb b=[1,3,2]: B⁻¹·[1,3,2] = [3, -2, 4] → lb-violation at x1.
    /// After guard removal the dual simplex repairs x1 and converges
    /// to the perturbed-LP optimal x0=1, x1=0, obj=-3.
    ///
    /// If `has_lb_violation` were re-added to the legacy path, the warm
    /// solve would fall through to cold start and still produce Optimal.
    /// The definitive iteration-level sentinel is
    /// `dse_iter_count_matches_or_beats_most_infeasible` in
    /// `tests/diag_dse_pivot_selection.rs`.
    #[test]
    fn legacy_warm_start_lb_violation_repairs_and_converges() {
        use otspot_num::sparse::CscMatrix;
        const OBJ_TOL: f64 = 1e-5;

        // No finite UBs → legacy dual path.
        // LP: min -3x0 - x1, x0+x1≤b[0], x0≤b[1], x1≤b[2], x0,x1≥0
        let make_lp = |b: Vec<f64>| {
            LpProblem::new_general(
                vec![-3.0, -1.0],
                CscMatrix::from_triplets(&[0, 0, 1, 2], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], 3, 2)
                    .unwrap(),
                b,
                vec![ConstraintType::Le, ConstraintType::Le, ConstraintType::Le],
                vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
                None,
            )
            .unwrap()
        };

        // Cold solve: b=[4,3,2], optimal x0=3, x1=1, obj=-10.
        let lp_orig = make_lp(vec![4.0, 3.0, 2.0]);
        let sf_orig = build_standard_form(&lp_orig);
        let r_cold = solve_dual_advanced(sf_orig.clone(), &lp_orig, &SolverOptions::default());
        assert_eq!(
            r_cold.status,
            SolveStatus::Optimal,
            "cold: {:?}",
            r_cold.status
        );
        assert!(
            (r_cold.objective - (-10.0)).abs() < OBJ_TOL,
            "cold obj={:.6e} expected -10",
            r_cold.objective
        );
        let warm = r_cold
            .warm_start_basis
            .expect("cold solve must return warm_start_basis");

        // Perturbed LP: b=[1,3,2]. Warm basis has x1=-2 (lb-violation).
        // Dual simplex must repair and converge to x0=1, x1=0, obj=-3.
        let lp_p = make_lp(vec![1.0, 3.0, 2.0]);
        let sf_p = build_standard_form(&lp_p);
        let r_warm = solve_dual_advanced(
            sf_p.clone(),
            &lp_p,
            &SolverOptions {
                warm_start: Some(warm),
                ..SolverOptions::default()
            },
        );
        assert_eq!(
            r_warm.status,
            SolveStatus::Optimal,
            "warm re-solve: {:?} — guard still present?",
            r_warm.status
        );
        assert!(
            (r_warm.objective - (-3.0)).abs() < OBJ_TOL,
            "warm re-solve obj={:.6e} expected -3",
            r_warm.objective
        );

        // Consistency: cold re-solve agrees.
        let r_cold_p = solve_dual_advanced(sf_p.clone(), &lp_p, &SolverOptions::default());
        assert_eq!(r_cold_p.status, SolveStatus::Optimal);
        assert!(
            (r_cold_p.objective - r_warm.objective).abs() < OBJ_TOL,
            "warm {:.6e} != cold {:.6e}",
            r_warm.objective,
            r_cold_p.objective
        );
    }

    /// Warm start from a bounded-path solve is accepted and reused.
    /// Uses the flip-trigger LP so that the cold solve exercises the BFRT flip
    /// path and flip count > 0 becomes a load-bearing sentinel.
    #[test]
    fn bfrt_wiring_warm_start_reuse() {
        let lp = lp_flip_trigger();
        let sf = build_standard_form(&lp);
        reset_bfrt_flip_invocations();
        let r1 = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        let flips = bfrt_flip_invocations();
        assert_eq!(r1.status, SolveStatus::Optimal);
        assert!(
            flips > 0,
            "warm_start_reuse cold solve: flip count = 0, bounded path not exercised"
        );
        let ws = r1
            .warm_start_basis
            .expect("bounded path must return warm_start_basis");
        let r2 = solve_dual_advanced(
            sf.clone(),
            &lp,
            &SolverOptions {
                warm_start: Some(ws),
                ..SolverOptions::default()
            },
        );
        assert_eq!(
            r2.status,
            SolveStatus::Optimal,
            "warm restart: {:?}",
            r2.status
        );
        assert!(
            (r2.objective - r1.objective).abs() < 1e-5,
            "warm restart obj drift: {} vs {}",
            r2.objective,
            r1.objective
        );
    }

    /// **Sentinel**: warm-start with a basis that is dual-infeasible under the
    /// new cost vector must NOT return the wrong objective.
    ///
    /// LP1: `min x0+x1, x0+x1 ≤ 3, x0,x1 ≥ 0` → optimal basis {slack}, obj=0.
    /// LP2: `min -x0-x1, x0+x1 ≤ 3` — same structure, c flipped.
    /// The warm basis {slack} has x_B=[3] ≥ 0 (no lb-violation), but r_x0=r_x1=-1
    /// (dual infeasible under LP2's cost). Without the guard, dual simplex exits
    /// immediately as Optimal with obj=0 (WRONG). With the guard, falls through to
    /// cold start → obj=-3 (correct).
    ///
    /// no-op proof: if `warm_basis_is_dual_feasible` always returns `true` (guard
    /// is a no-op), the dual simplex warm-start uses the dual-infeasible basis and
    /// returns obj≈0 instead of -3 → assertion fails.
    #[test]
    fn warm_start_dual_infeasible_cost_change_falls_through_to_cold_start() {
        use otspot_num::sparse::CscMatrix;
        const OBJ_TOL: f64 = 1e-6;

        // LP1: min x0+x1, x0+x1 ≤ 3, x0,x1 ≥ 0.
        // No finite UBs → legacy dual path.
        let make_lp = |c: Vec<f64>| {
            let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
            LpProblem::new_general(
                c,
                a,
                vec![3.0],
                vec![ConstraintType::Le],
                vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
                None,
            )
            .unwrap()
        };

        // Cold solve LP1: optimal basis is {slack=col 2}, x_B=[3], obj=0.
        let lp1 = make_lp(vec![1.0, 1.0]);
        let sf1 = build_standard_form(&lp1);
        let r1 = solve_dual_advanced(sf1.clone(), &lp1, &SolverOptions::default());
        assert_eq!(
            r1.status,
            SolveStatus::Optimal,
            "LP1 cold solve: {:?}",
            r1.status
        );
        assert!(
            r1.objective.abs() < OBJ_TOL,
            "LP1 obj={:.6e} expected 0",
            r1.objective
        );
        let ws = r1
            .warm_start_basis
            .expect("LP1 must return warm_start_basis");

        // Warm-solve LP2: min -x0-x1 (cost flipped). The LP1 optimal warm basis
        // {slack} is dual-infeasible: r_x0=r_x1=-1 < 0 under LP2's cost.
        // Guard must fall through to cold start → correct obj=-3.
        let lp2 = make_lp(vec![-1.0, -1.0]);
        let sf2 = build_standard_form(&lp2);
        reset_legacy_warm_start_counts();
        let r2 = solve_dual_advanced(
            sf2.clone(),
            &lp2,
            &SolverOptions {
                warm_start: Some(ws),
                ..SolverOptions::default()
            },
        );
        assert_eq!(
            r2.status,
            SolveStatus::Optimal,
            "LP2 warm-solve status: {:?} (expected Optimal)",
            r2.status
        );
        assert!(
            (r2.objective - (-3.0)).abs() < OBJ_TOL,
            "LP2 warm-solve obj={:.6e} expected -3 (got 0 = guard missing)",
            r2.objective
        );
        // Codex review (P2-4): this scenario is exactly the dual-infeasible
        // cold-fallback path — confirm it is actually counted, not just
        // that the final objective happens to be correct regardless.
        assert_eq!(
            legacy_warm_start_dual_infeasible_fallback_count(),
            1,
            "the dual-infeasibility guard firing here must be counted"
        );
        assert_eq!(legacy_warm_start_accepted_count(), 0);
        assert_eq!(legacy_warm_start_singular_fallback_count(), 0);
        assert_eq!(legacy_warm_start_shape_mismatch_fallback_count(), 0);

        // Consistency: cold re-solve of LP2 must agree.
        let r2_cold = solve_dual_advanced(sf2.clone(), &lp2, &SolverOptions::default());
        assert_eq!(r2_cold.status, SolveStatus::Optimal);
        assert!(
            (r2_cold.objective - r2.objective).abs() < OBJ_TOL,
            "cold {:.6e} != warm {:.6e}",
            r2_cold.objective,
            r2.objective
        );
    }

    /// **SENTINEL** (Codex review, P2-4): a `warm_start` whose basis has the
    /// wrong length for `sf.m` (e.g. a caller mixing up basis spaces) must
    /// fall through to a cold start via the shape/range-mismatch branch —
    /// the two previously-uncounted legacy-path exits before this review —
    /// and that fallback must be counted, not silently invisible to callers
    /// like `mip::cuts` that assert zero cold fallbacks.
    ///
    /// Sentinel: this exercises the outer `if warm.basis.len() == m && ...`
    /// check's `else` branch specifically (as opposed to the `Err(_)` /
    /// dual-infeasible branches inside it, covered by the tests above/below)
    /// — removing `bump_legacy_warm_start_shape_mismatch_fallback()` from
    /// that `else` makes this FAIL while the solve itself still silently
    /// succeeds (correct answer, wrong/missing accounting).
    #[test]
    fn legacy_warm_start_shape_mismatch_is_counted() {
        use otspot_num::sparse::CscMatrix;

        // No finite UBs → legacy dual path (matches the dual-infeasible test
        // above); a warm basis one element too long can never satisfy
        // `warm.basis.len() == m` regardless of its contents.
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Le],
            vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        assert_eq!(sf.m, 1, "test premise");

        reset_legacy_warm_start_counts();
        let result = solve_dual_advanced(
            sf.clone(),
            &lp,
            &SolverOptions {
                warm_start: Some(WarmStartBasis {
                    basis: vec![0, 1], // length 2 != sf.m (1)
                    x_b: Vec::new(),
                }),
                ..SolverOptions::default()
            },
        );
        assert_eq!(
            result.status,
            SolveStatus::Optimal,
            "the mismatched warm start must still fall through to a correct \
             cold solve: {:?}",
            result.status
        );
        assert_eq!(
            legacy_warm_start_shape_mismatch_fallback_count(),
            1,
            "the shape-mismatch branch firing here must be counted"
        );
        assert_eq!(legacy_warm_start_accepted_count(), 0);
        assert_eq!(legacy_warm_start_singular_fallback_count(), 0);
        assert_eq!(legacy_warm_start_dual_infeasible_fallback_count(), 0);
    }

    /// Sentinel: Ge/Eq cold-start (primal-first dispatch) must solve optimally.
    ///
    /// dc658d4 changed dispatch order: primal is tried first for Ge/Eq problems.
    /// Big-M is the fallback only when primal fails (Timeout with empty solution).
    /// This sentinel validates the end-to-end correctness of the new dispatch.
    ///
    /// no-op proof: removing the Ge/Eq dispatch branch (e.g. routing all Ge/Eq
    /// to Big-M and skipping primal) causes `Optimal` with wrong objective when
    /// Big-M stalls; a strict obj check would catch that.
    #[test]
    fn ge_eq_cold_start_primal_first_dispatch_solves_optimally() {
        use otspot_num::sparse::CscMatrix;
        const OBJ_TOL: f64 = 1e-6;

        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Eq],
            vec![(0.0, f64::INFINITY); 2],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);

        let result = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());

        assert_eq!(result.status, SolveStatus::Optimal);
        assert!(
            (result.objective - 3.0).abs() < OBJ_TOL,
            "Ge/Eq LP should have obj=3.0, got {:.6e}",
            result.objective
        );
    }

    /// Sentinel: warm basis from a previously-bounded Optimal solve must not mask
    /// a genuinely-infeasible next LP. LP2 has `num_artificial != 0` so the bounded
    /// dispatch gate is bypassed and the warm leg is routed through the legacy path;
    /// this guards that the Farkas-Infeasible return is preserved.
    ///
    /// no-op proof: replacing the `Infeasible` return in `two_phase_dual_simplex`
    /// with `Optimal` causes this assertion to FAIL.
    #[test]
    fn warm_basis_from_bounded_dispatch_does_not_mask_farkas_infeasibility() {
        use otspot_num::sparse::CscMatrix;
        const OBJ_TOL: f64 = 1e-6;

        let make_lp = |b_rhs: f64| {
            let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
            LpProblem::new_general(
                vec![-1.0, -3.0],
                a,
                vec![b_rhs],
                vec![ConstraintType::Le],
                vec![(0.0, 4.0), (0.0, 2.0)],
                None,
            )
            .unwrap()
        };

        // Cold solve LP1 via bounded dispatch (Le-only, finite UBs).
        let lp1 = make_lp(5.0);
        let sf1 = build_standard_form(&lp1);
        let r1 = solve_dual_advanced(sf1.clone(), &lp1, &SolverOptions::default());
        assert_eq!(r1.status, SolveStatus::Optimal, "LP1 cold: {:?}", r1.status);
        assert!(
            (r1.objective - (-9.0)).abs() < OBJ_TOL,
            "LP1 obj={:.6e} expected -9",
            r1.objective
        );
        let warm = r1
            .warm_start_basis
            .expect("bounded cold solve must return warm_start_basis");

        // LP2: x0+x1 ≤ -1 is infeasible since x0,x1 ≥ 0.
        let lp2 = make_lp(-1.0);
        let sf2 = build_standard_form(&lp2);
        let r2 = solve_dual_advanced(
            sf2.clone(),
            &lp2,
            &SolverOptions {
                warm_start: Some(warm),
                ..SolverOptions::default()
            },
        );
        assert_eq!(
            r2.status,
            SolveStatus::Infeasible,
            "LP2 (x0+x1 ≤ -1, finite UBs) must be Infeasible; got {:?}",
            r2.status
        );

        // Cold solve of LP2 must also return Infeasible.
        let r2_cold = solve_dual_advanced(sf2.clone(), &lp2, &SolverOptions::default());
        assert_eq!(
            r2_cold.status,
            SolveStatus::Infeasible,
            "LP2 cold: expected Infeasible, got {:?}",
            r2_cold.status
        );
    }

    #[test]
    fn warm_start_with_expired_deadline_returns_timeout() {
        let lp = lp_2x2_boxed();
        let sf = build_standard_form(&lp);
        let options = SolverOptions {
            warm_start: Some(WarmStartBasis {
                basis: sf.initial_basis.clone(),
                x_b: vec![],
            }),
            deadline: Some(std::time::Instant::now() - std::time::Duration::from_millis(1)),
            ..SolverOptions::default()
        };

        let result = solve_dual_advanced(sf.clone(), &lp, &options);
        assert_eq!(result.status, SolveStatus::Timeout);
    }

    // ── Eq + UB Phase I (new path) sentinels ─────────────────────────────────

    /// `min  x0 + x1  s.t.  x0 + x1 = 3,  0 ≤ x0 ≤ 2,  0 ≤ x1 ≤ 2`.
    /// Unique optimal: x0=2 (at UB), x1=1, obj=3. Eq row forces an artificial;
    /// the finite UB on x0 means the Eq+UB Phase I path is dispatched and the
    /// at-upper state on x0 is exercised end-to-end.
    fn lp_eq_with_finite_ubs() -> LpProblem {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Eq],
            vec![(0.0, 2.0), (0.0, 2.0)],
            None,
        )
        .unwrap()
    }

    /// **Dispatch sentinel**: solving an Eq+UB LP via `solve_dual_advanced`
    /// must increment `eq_ub_dispatch_count` (the new path was taken).
    ///
    /// No-op proof: `eq_ub_dispatch_noop_proof` disables the bounded dispatch
    /// hook and asserts the counter stays at 0.
    #[test]
    fn eq_ub_dispatch_count_positive() {
        let lp = lp_eq_with_finite_ubs();
        let sf = build_standard_form(&lp);
        bounded_core::reset_eq_ub_dispatch_count();
        let result = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(result.status, SolveStatus::Optimal, "expected Optimal");
        assert!(
            (result.objective - 3.0).abs() < 1e-6,
            "expected obj=3, got {:.6e}",
            result.objective
        );
        let count = bounded_core::eq_ub_dispatch_count();
        assert!(
            count > 0,
            "eq_ub_dispatch_count_positive: counter = 0, new path not exercised"
        );
    }

    /// **No-op proof**: disabling bounded dispatch keeps the counter at 0 and
    /// the legacy path still produces the correct answer.
    #[test]
    fn eq_ub_dispatch_noop_proof() {
        let lp = lp_eq_with_finite_ubs();
        let sf = build_standard_form(&lp);
        let options = SolverOptions {
            disable_bounded_dispatch: true,
            ..SolverOptions::default()
        };
        bounded_core::reset_eq_ub_dispatch_count();
        let result = solve_dual_advanced(sf.clone(), &lp, &options);
        let count = bounded_core::eq_ub_dispatch_count();
        assert_eq!(
            count, 0,
            "noop proof: expected 0 dispatches with bounded disabled, got {count}"
        );
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.objective - 3.0).abs() < 1e-6);
    }

    /// **Optimality + at-upper correctness** under the new path. x0 sits at
    /// its upper bound (=2) in the optimum; if the at-upper accounting in
    /// `extract_solution_bounded` were broken, x0 would come back as 0 and
    /// `c·x = 1` (not 3).
    #[test]
    fn eq_ub_phase1_solution_recovers_at_upper_variable() {
        let lp = lp_eq_with_finite_ubs();
        let sf = build_standard_form(&lp);
        let result = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(result.status, SolveStatus::Optimal);
        assert_eq!(result.solution.len(), 2);
        // x0 at UB = 2, x1 = 1.
        assert!(
            (result.solution[0] - 2.0).abs() < 1e-6,
            "expected x0=2, got {:.6e}",
            result.solution[0]
        );
        assert!(
            (result.solution[1] - 1.0).abs() < 1e-6,
            "expected x1=1, got {:.6e}",
            result.solution[1]
        );
    }

    /// Infeasible Eq+UB: the Phase I path must declare Infeasible without
    /// falling back when `min sum(artificials) > 0`.
    ///
    /// `x0 + x1 = 10, 0 ≤ x0 ≤ 2, 0 ≤ x1 ≤ 2` — sum is bounded by 4, cannot
    /// reach 10.
    #[test]
    fn eq_ub_phase1_detects_infeasibility() {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![10.0],
            vec![ConstraintType::Eq],
            vec![(0.0, 2.0), (0.0, 2.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let result = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert_eq!(
            result.status,
            SolveStatus::Infeasible,
            "expected Infeasible, got {:?}",
            result.status
        );
    }

    /// Multi-pattern coverage of the Eq+UB Phase I path:
    /// - Eq + boxed at corner (already covered by lp_eq_with_finite_ubs)
    /// - Eq with one half-bounded variable
    /// - Mixed Le + Eq with finite UBs
    #[test]
    fn eq_ub_phase1_multi_pattern_correct() {
        use otspot_num::sparse::CscMatrix;
        // Pattern A: Eq + one half-bounded var.
        // min x0 + x1, x0 + x1 = 5, 0 ≤ x0 ≤ 3, 0 ≤ x1 (no ub)
        // Optimal: x0=3 (or any split summing to 5), obj=5.
        {
            let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
            let lp = LpProblem::new_general(
                vec![1.0, 1.0],
                a,
                vec![5.0],
                vec![ConstraintType::Eq],
                vec![(0.0, 3.0), (0.0, f64::INFINITY)],
                None,
            )
            .unwrap();
            let sf = build_standard_form(&lp);
            let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
            assert_eq!(r.status, SolveStatus::Optimal, "pattern A");
            assert!(
                (r.objective - 5.0).abs() < 1e-6,
                "pattern A obj={}",
                r.objective
            );
        }
        // Pattern B: Le + Eq + finite UBs.
        // min -x0 - x1, x0 + x1 = 4, x0 ≤ 5, 0 ≤ x0 ≤ 3, 0 ≤ x1 ≤ 3
        // Optimal: x0=3, x1=1, obj=-4. (Equivalent: x0=1, x1=3.)
        {
            let a =
                CscMatrix::from_triplets(&[0, 1, 0, 1], &[0, 0, 1, 1], &[1.0, 1.0, 1.0, 1.0], 2, 2)
                    .unwrap();
            let lp = LpProblem::new_general(
                vec![-1.0, -1.0],
                a,
                vec![5.0, 4.0],
                vec![ConstraintType::Le, ConstraintType::Eq],
                vec![(0.0, 3.0), (0.0, 3.0)],
                None,
            )
            .unwrap();
            let sf = build_standard_form(&lp);
            let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
            assert_eq!(r.status, SolveStatus::Optimal, "pattern B");
            assert!(
                (r.objective - (-4.0)).abs() < 1e-6,
                "pattern B obj={}",
                r.objective
            );
        }
    }

    /// **Direct sentinel** for the scaled-slack initial value (codex review
    /// P1). The starting slack/artificial basis is diagonal, but after Ruiz
    /// scaling the Le-slack diagonal is not 1, so `x_B = B^{-1} b` must divide
    /// by that diagonal — `b.clone()` is wrong whenever `diag ≠ 1`. Here the
    /// basis columns have diagonals 2 and 4, so `x_B` must be `[5, 3]`, not
    /// `[10, 12]`. Returns the raw RHS (fails) if the division is dropped.
    #[test]
    fn diag_basis_initial_x_b_divides_by_diagonal() {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 4.0], 2, 2).unwrap();
        let x_b = diag_basis_initial_x_b(&a, &[0, 1], &[10.0, 12.0]);
        assert!(
            (x_b[0] - 5.0).abs() < 1e-12,
            "row0: expected b/diag=5, got {}",
            x_b[0]
        );
        assert!(
            (x_b[1] - 3.0).abs() < 1e-12,
            "row1: expected b/diag=3, got {}",
            x_b[1]
        );
    }

    // ── P2-b: perturbation sentinels ─────────────────────────────────────────

    /// Degenerate 2-Eq + UB LP for perturbation sentinels.
    ///
    /// `min x0+x1+x2`, `x0+x1=1` (Eq), `x1+x2=1` (Eq), `0 ≤ xᵢ ≤ 1`.
    /// Unique optimal: `x0=0, x1=1, x2=0`, `obj=1`. Two Eq rows → two initial
    /// artificials (crash disabled), so `perturb_x_b_with_mag` affects row 1
    /// (frac₁ ≈ 0.618 ≠ 0).
    fn lp_degenerate_2eq() -> LpProblem {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 1, 2], &[1.0, 1.0, 1.0, 1.0], 2, 3)
            .unwrap();
        LpProblem::new_general(
            vec![1.0, 1.0, 1.0],
            a,
            vec![1.0, 1.0],
            vec![ConstraintType::Eq, ConstraintType::Eq],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            None,
        )
        .unwrap()
    }

    /// Sentinel (P2-b): perturbation ON (mag ∈ {1e-7, 1e-2}) and OFF reach
    /// the same optimal status, objective, and solution.
    ///
    /// `maybe_perturb_initial_xb` jitters the initial `x_B` before Phase I of
    /// the Eq+UB path. `reconcile_bounded_terminal_state` then recomputes
    /// `x_B = B⁻¹b` (true `b`) at the end of Phase I and Phase II, removing
    /// the jitter before the solution is reported.
    ///
    /// No-op proof: see `perturb_noop_proof_reconcile_removes_perturbation`.
    #[test]
    fn perturb_on_off_same_optimal_degenerate_eq_ub() {
        let lp = lp_degenerate_2eq();
        let sf = build_standard_form(&lp);
        const OBJ_TOL: f64 = 1e-6;

        // Reference: perturbation OFF.
        let opts_off = SolverOptions {
            use_lp_crash_basis: false,
            ..SolverOptions::default()
        };
        let r_off = solve_dual_advanced(sf.clone(), &lp, &opts_off);
        assert_eq!(
            r_off.status,
            SolveStatus::Optimal,
            "OFF: expected Optimal, got {:?}",
            r_off.status
        );
        assert!(
            (r_off.objective - 1.0).abs() < OBJ_TOL,
            "OFF: obj={:.9e} expected 1.0",
            r_off.objective
        );
        assert_eq!(r_off.solution.len(), 3);
        assert!(
            (r_off.solution[1] - 1.0).abs() < OBJ_TOL,
            "OFF: x1={:.6e}",
            r_off.solution[1]
        );

        for &mag in &[1e-7_f64, 1e-2_f64] {
            let _g = crate::ScopedDisable::new(
                || set_perturb_mag_override(Some(mag)),
                || set_perturb_mag_override(None),
            );
            let opts_on = SolverOptions {
                use_lp_crash_basis: false,
                ..SolverOptions::default()
            };
            let r_on = solve_dual_advanced(sf.clone(), &lp, &opts_on);
            assert_eq!(
                r_on.status,
                SolveStatus::Optimal,
                "mag={mag:.0e}: expected Optimal, got {:?}",
                r_on.status
            );
            assert!(
                (r_on.objective - r_off.objective).abs() < OBJ_TOL,
                "mag={mag:.0e}: perturbed obj={:.9e} != off obj={:.9e} (reconcile did not remove perturbation)",
                r_on.objective,
                r_off.objective
            );
            assert!(
                (r_on.solution[1] - 1.0).abs() < OBJ_TOL,
                "mag={mag:.0e}: x1={:.6e} expected 1.0",
                r_on.solution[1]
            );
        }
    }

    /// No-op proof (P2-b): applying perturbation to a known-optimal `x_B`
    /// yields a wrong objective *before* reconcile, and the true objective
    /// *after* reconcile.
    ///
    /// Design: if this test's first `assert!` (perturbation changes obj) were
    /// removed and `reconcile_bounded_terminal_state` were also skipped, the
    /// second `assert!` (reconciled obj = true) would fail — proving that
    /// reconcile is the mechanism that removes the perturbation.
    ///
    /// System: `A = diag(1,1)`, `b = [2, 3]`, `c = [1, 1]`, `ubs = [∞, ∞]`.
    /// Optimal basis = {x0, x1}, `x_B = [2, 3]`, `obj = 5`.
    /// After `perturb_x_b_with_mag(x_b, 0.01)`: row 0 unchanged (frac₀=0),
    /// row 1 shifted by ≈ 0.0247 → `obj ≈ 5.025 ≠ 5`.
    #[test]
    fn perturb_noop_proof_reconcile_removes_perturbation() {
        use otspot_num::sparse::CscMatrix;
        const TRUE_OBJ: f64 = 5.0;
        const OBJ_TOL: f64 = 1e-6;
        const MAG: f64 = 0.01;

        let a = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 1.0], 2, 2).unwrap();
        let b = vec![2.0_f64, 3.0];
        let c = vec![1.0_f64, 1.0];
        let ubs = vec![f64::INFINITY; 2];

        // Optimal state with PERTURBED x_b (simulates pre-reconcile state).
        let mut x_b = vec![2.0_f64, 3.0];
        test_apply_perturb_with_mag(&mut x_b, MAG);
        // frac[0]=0 → x_b[0] unchanged; frac[1]≈0.618 → x_b[1] ≈ 3.025.

        let mut state = BoundedDualState {
            basis: vec![0, 1],
            at_upper: vec![false, false],
            x_b: x_b.clone(),
            is_basic: vec![true, true],
            iterations: 0,
            price_start: 0,
        };

        // Before reconcile: perturbed x_b gives wrong objective.
        let before_obj = bounded_obj_from_state(&c, &ubs, &state);
        assert!(
            (before_obj - TRUE_OBJ).abs() > OBJ_TOL,
            "no-op proof precondition: perturbation must change obj \
             ({before_obj:.9e} vs {TRUE_OBJ:.9e}); if this fails, \
             `perturb_x_b_with_mag` is broken"
        );

        // After reconcile: x_b = B⁻¹b (true b) → correct objective.
        let after_obj = match reconcile_bounded_terminal_state(
            &a,
            &b,
            &c,
            &ubs,
            &mut state,
            &SolverOptions::default(),
        ) {
            BoundedTerminalReconcile::Optimal(obj) => obj,
            _ => panic!("reconcile must succeed on a valid optimal state"),
        };
        assert!(
            (after_obj - TRUE_OBJ).abs() < OBJ_TOL,
            "reconcile must restore true obj: expected {TRUE_OBJ:.9e}, got {after_obj:.9e}"
        );
    }

    /// Integration smoke: mixed Eq+Le with a large Le coefficient solves
    /// correctly through the new path. Ruiz usually equilibrates the slack
    /// diagonal back to ≈1 here, so this is coverage rather than a strict
    /// no-op proof of the division (that is the direct test above).
    ///
    /// LP: `min -x1`, `x0 - x1 = 0` (Eq → artificial → new path),
    /// `100 x1 ≤ 100` (Le), `0 ≤ x0 ≤ 2`, `0 ≤ x1 ≤ 2`. Optimum: x0=x1=1, obj=-1.
    #[test]
    fn eq_ub_phase1_scaled_le_slack_feasible() {
        use otspot_num::sparse::CscMatrix;
        // row 0 Eq: x0 - x1 = 0 ; row 1 Le: 100 x1 <= 100
        let a =
            CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1.0, -1.0, 100.0], 2, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![0.0, -1.0],
            a,
            vec![0.0, 100.0],
            vec![ConstraintType::Eq, ConstraintType::Le],
            vec![(0.0, 2.0), (0.0, 2.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        bounded_core::reset_eq_ub_dispatch_count();
        let r = solve_dual_advanced(sf.clone(), &lp, &SolverOptions::default());
        assert!(
            bounded_core::eq_ub_dispatch_count() > 0,
            "new Eq+UB path not dispatched"
        );
        assert_eq!(
            r.status,
            SolveStatus::Optimal,
            "feasible LP misreported as {:?} (scaled-slack init bug)",
            r.status
        );
        assert!(
            (r.objective - (-1.0)).abs() < 1e-6,
            "expected obj=-1, got {:.6e}",
            r.objective
        );
        // Eq constraint x0 - x1 = 0 must hold on the returned solution.
        assert!(
            (r.solution[0] - r.solution[1]).abs() < 1e-6,
            "Eq x0-x1=0 violated: x0={}, x1={}",
            r.solution[0],
            r.solution[1]
        );
    }

    /// **BFRT flip count > 0 under the new path** — confirms the at-upper
    /// flip path inside `primal_simplex_aug` is reachable. Eq forces an
    /// artificial; the structural entering variable must hit its UB before
    /// the artificial leaves at lb to trigger a flip.
    ///
    /// LP: `min -3 x0 - x1`, `x0 + x1 = 4`, `0 ≤ x0 ≤ 2`, `0 ≤ x1 ≤ 3`.
    /// Optimal: x0=2 (UB), x1=2, obj=-8. x0 enters first (largest |rc|);
    /// ratio test: leaving via artificial at row 0 gives step = 4 (artificial
    /// hits lb at 4), but x0's UB = 2 < 4 → flip x0 to UB. Then x1 enters
    /// and pushes the artificial out at step=2.
    ///
    /// Crash is disabled so the new path runs from identity start — with
    /// crash on, the crash basis would put a structural column in the row
    /// and overshoot its UB, triggering the legacy fall-through.
    #[test]
    fn eq_ub_phase1_bfrt_flip_count_positive() {
        use otspot_num::sparse::CscMatrix;
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![-3.0, -1.0],
            a,
            vec![4.0],
            vec![ConstraintType::Eq],
            vec![(0.0, 2.0), (0.0, 3.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        let opts = SolverOptions {
            use_lp_crash_basis: false,
            ..SolverOptions::default()
        };
        reset_bfrt_flip_invocations();
        let r = solve_dual_advanced(sf.clone(), &lp, &opts);
        let flips = bfrt_flip_invocations();
        assert_eq!(r.status, SolveStatus::Optimal);
        assert!(
            (r.objective - (-8.0)).abs() < 1e-6,
            "expected obj=-8, got {:.6e}",
            r.objective
        );
        assert!(
            flips > 0,
            "eq_ub_phase1_bfrt_flip_count_positive: flip count = 0, BFRT not exercised in new path"
        );
    }

    // P1-hypothesis: degenerate Phase I leaves a basic artificial at 0; in
    // Phase II a structural entering column has a NEGATIVE eta in the artificial
    // row, ratio-test skips it (ub=∞), and the step grows the artificial back
    // positive — yielding a solution violating the Eq constraint.
    //
    // LP: min -x1; x0-x1=0 (Eq, b=0); x1≤3 (Le); 0≤x0≤2, 0≤x1≤3.
    // True optimum: x0=x1=2, obj=-2. Bug returns x0=0, x1=3, obj=-3 (Eq=-3≠0).
    // Asserts (a) Eq satisfaction and (b) correct objective.
    #[test]
    fn p1_hypothesis_art_goes_positive_in_phase2() {
        use otspot_num::sparse::CscMatrix;
        // x0 - x1 = 0 (row 0 Eq), x1 <= 3 (row 1 Le)
        let a = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1.0, -1.0, 1.0], 2, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![0.0, -1.0],
            a,
            vec![0.0, 3.0],
            vec![ConstraintType::Eq, ConstraintType::Le],
            vec![(0.0, 2.0), (0.0, 3.0)],
            None,
        )
        .unwrap();
        let sf = build_standard_form(&lp);
        // Disable crash so identity-start is used (crash might sidestep the
        // degenerate artificial).
        let opts = SolverOptions {
            use_lp_crash_basis: false,
            ..SolverOptions::default()
        };
        // Verify the new path is taken.
        bounded_core::reset_eq_ub_dispatch_count();
        let result = solve_dual_advanced(sf.clone(), &lp, &opts);
        let dispatch_count = bounded_core::eq_ub_dispatch_count();
        assert!(
            dispatch_count > 0,
            "new Eq+UB path was NOT dispatched (count=0), test is not exercising the new code"
        );
        // Must be Optimal.
        assert_eq!(
            result.status,
            SolveStatus::Optimal,
            "expected Optimal, got {:?}",
            result.status
        );
        assert_eq!(result.solution.len(), 2, "solution length wrong");
        let x0 = result.solution[0];
        let x1 = result.solution[1];
        // Eq constraint: x0 - x1 = 0 must hold.
        assert!(
            (x0 - x1).abs() < 1e-6,
            "Eq constraint violated: x0={x0:.6e}, x1={x1:.6e}, diff={:.6e}",
            (x0 - x1).abs()
        );
        // True optimal: x0 = x1 = 2, obj = -2.
        assert!(
            (result.objective - (-2.0)).abs() < 1e-6,
            "expected obj=-2, got {:.6e}",
            result.objective
        );
    }

    /// Resets the forced-BoundViolation hook on drop (including on panic),
    /// so a failing assertion can never leak the flag into whichever other
    /// test happens to reuse this thread next.
    struct ForceBoundViolationGuard;

    impl ForceBoundViolationGuard {
        fn new(on_call: usize) -> Self {
            RECONCILE_CALL_COUNT.with(|c| c.set(0));
            FORCE_BOUND_VIOLATION_ON_CALL.with(|c| c.set(Some(on_call)));
            Self
        }
    }

    impl Drop for ForceBoundViolationGuard {
        fn drop(&mut self) {
            FORCE_BOUND_VIOLATION_ON_CALL.with(|c| c.set(None));
        }
    }

    /// P2-1 (Opus review): end-to-end sentinel for the P1 honesty fix — a
    /// forced `BoundedTerminalReconcile::BoundViolation` on Phase II's
    /// reconcile call, reached through the real public `solve_lp_with`
    /// entry point (not just at the unit level), must not self-report as
    /// `Timeout` when no deadline/cancel is active.
    ///
    /// `x = 3`, `x in [0, 10]`, minimize `x`: a single Eq row needing one
    /// artificial, forcing the Eq/UB bounded path
    /// (`try_bounded_phase1_eq`/`run_phase1_then_phase2`). Phase I's own
    /// reconcile (call 1) must succeed normally — forcing *that* call
    /// instead would make `run_phase1_then_phase2` bail to the legacy path
    /// before Phase II's reconcile (call 2, the one the fix covers) ever
    /// runs — so `ForceBoundViolationGuard::new(2)` targets call 2 exactly.
    ///
    /// Sentinel: reverting the Phase II `BoundedTerminalReconcile::
    /// BoundViolation` arm in `pipeline.rs::run_phase1_then_phase2` back to
    /// a raw `SolveStatus::Timeout` literal makes this assertion fail.
    #[test]
    fn forced_bound_violation_end_to_end_does_not_self_report_as_timeout() {
        use otspot_num::sparse::CscMatrix;

        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Eq],
            vec![(0.0, 10.0)],
            None,
        )
        .unwrap();
        let options = SolverOptions {
            presolve: false,
            ..SolverOptions::default()
        };
        assert!(
            options.deadline.is_none() && options.cancel_flag.is_none(),
            "test premise: no external stop condition must be active"
        );

        let _guard = ForceBoundViolationGuard::new(2);
        let result = crate::lp::solve_lp_with(&lp, &options);

        // The hook itself must have actually fired call 2 (Phase II's
        // reconcile) — otherwise a future dispatch change could route this
        // fixture away from `run_phase1_then_phase2` entirely (e.g. a
        // presolve reduction, or a different bounded-path selection) and
        // this test would keep "passing" for the wrong reason (no forced
        // BoundViolation ever happened) instead of catching the drift.
        let calls_seen = RECONCILE_CALL_COUNT.with(std::cell::Cell::get);
        assert!(
            calls_seen >= 2,
            "test premise: reconcile_bounded_terminal_state must be called at least \
             twice (Phase I, then Phase II) for the hook to have forced call 2; \
             only saw {calls_seen} call(s) — dispatch may have changed",
        );

        // `SolverResult::numerical_error()`, not a stall status: a bound
        // violation has no verified basis to report a diagnostic
        // solution/objective from (mirrors `SingularBasis`, see P3-1).
        assert_eq!(
            result.status,
            SolveStatus::NumericalError,
            "a forced BoundViolation with no deadline/cancel must report \
             NumericalError (SingularBasis-style honesty), not {:?}",
            result.status
        );
    }
}
