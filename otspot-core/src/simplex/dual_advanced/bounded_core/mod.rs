//! Bounded simplex core consuming `BoundedStandardForm`.
//!
//! Companion to `core.rs`. Unlike the legacy core (which sees variable upper
//! bounds as auxiliary `x_j + s = u_j` rows), the bounded representation
//! keeps the upper bound as a non-basic state flag (`at_upper[j]`). The
//! dual side (`iterate`) is a terminal verification + mint pass only — the
//! priced dual iteration body was removed in issue 149 (structurally
//! unreachable under production routing, issue 139 measurement); the
//! optimization work runs in the bounded primal cores (`primal.rs`) with
//! two-sided ratio tests (`leaving.rs`) and cyclic partial pricing
//! (`pricing.rs`).

pub(super) mod extract;
pub(super) mod iterate;
pub(super) mod leaving;
pub(super) mod pricing;
pub(super) mod primal;

#[cfg(test)]
mod tests;

// ── Re-exports for dual_advanced consumers ──────────────────────────────────

pub(crate) use extract::{extract_dual_info_bounded, extract_solution_bounded};
pub(crate) use iterate::iterate;
pub(crate) use primal::phase2_primal_bounded;

// Re-exports for tests (available via `use super::*` in tests.rs)
#[cfg(test)]
use extract::bounded_obj;
#[cfg(test)]
use iterate::ftran_column;
#[cfg(test)]
use leaving::{bland_entering, select_leaving_bland_bounded, select_leaving_bounded, BoundedLeave};
#[cfg(test)]
use pricing::{partial_price_entering, PartialPrice, DEADLINE_CHECK_INTERVAL};

#[cfg(test)]
pub(crate) use extract::set_at_upper_apply_disabled;
#[cfg(test)]
pub(crate) use pricing::{
    partial_price_cols_scanned, reset_partial_price_cols_scanned, set_partial_price_chunk_override,
    set_partial_price_single_window, RC_DEADLINE_CHECK_COUNT,
};
#[cfg(test)]
use primal::{obj_plateau_should_bail, OBJ_PLATEAU_CHECK_INTERVAL};
#[cfg(test)]
pub(crate) use primal::{set_primal_alpha_sv_disabled, set_primal_force_bland};

use super::super::standard_form::{BoundedStandardForm, SimplexOutcome};
use crate::options::SolverOptions;
use crate::simplex::phase_basis::PhaseInput;

// Re-export items that tests obtain via `use super::*` (previously file-level imports)
#[cfg(test)]
use super::super::dual_common::basic_obj;
#[cfg(test)]
use extract::project_reduced_costs_to_active_bounds;

/// Terminal status of the bounded dual verification pass.
///
/// Distinct from the shared `SimplexOutcome`: the `UbViolationOutOfScope`
/// variant lets the wiring layer route to the legacy core deterministically
/// without confusing genuine deadlines with "this pass doesn't handle that
/// state". `Timeout` retains its usual meaning.
#[derive(Debug)]
pub(crate) enum BoundedOutcome {
    /// Terminal dual-feasible candidate verified on a fresh `x_b`. The
    /// objective is re-minted downstream by the Phase 2 primal pass, so no
    /// payload is carried here.
    Optimal,
    /// Deadline or hard iteration cap. Carries the latest objective.
    Timeout(f64),
    SingularBasis,
    /// `x_B[r] > u_{basis[r]}` reached; the bounded cores do not repair
    /// upper-bound overshoots, so the wiring layer routes to the legacy core.
    /// `row` is diagnostic (read by sentinels, not by the routing itself).
    #[allow(dead_code)]
    UbViolationOutOfScope {
        row: usize,
    },
}

/// Internal state of the bounded simplex cores.
///
/// Field invariants:
/// - `basis.len() == m`, `x_b.len() == m`.
/// - `at_upper.len() == is_basic.len() == n_total`.
/// - For each basic column `j in basis`, `is_basic[j] == true`,
///   `at_upper[j] == false` (basic vars have no bound state).
/// - Non-basic vars: `at_upper[j]` indicates current bound; the non-basic
///   value is `0` (lb) or `upper_bounds[j]` (ub).
/// - `x_b[i] = (B^{-1} (b - sum_{k at_upper non-basic} u_k * a_k))[i]`,
///   reflecting the flip-applied effective RHS.
#[derive(Clone)]
pub(crate) struct BoundedDualState {
    pub(crate) basis: Vec<usize>,
    pub(crate) at_upper: Vec<bool>,
    pub(crate) x_b: Vec<f64>,
    pub(crate) is_basic: Vec<bool>,
    pub(crate) iterations: usize,
    /// Cyclic partial-pricing cursor for the bounded primal cores.
    pub(crate) price_start: usize,
}

impl BoundedDualState {
    /// Cold-start state from a `BoundedStandardForm`: slacks in the basis,
    /// every non-basic variable at its lower bound, `x_B = b`, dual feasibility
    /// achieved by cost perturbation `c_j = max(c_j, 0)` evaluated at `y = 0`.
    pub(crate) fn cold(bsf: &BoundedStandardForm, b_scaled: &[f64]) -> Self {
        let m = bsf.m;
        let n_total = bsf.n_total;
        assert_eq!(bsf.initial_basis.len(), m);
        let mut is_basic = vec![false; n_total];
        for &j in bsf.initial_basis.iter() {
            if j < n_total {
                is_basic[j] = true;
            }
        }
        Self {
            basis: bsf.initial_basis.clone(),
            at_upper: vec![false; n_total],
            x_b: b_scaled.to_vec(),
            is_basic,
            iterations: 0,
            price_start: 0,
        }
    }
}

/// Entry point: drives the bounded dual terminal verification on a Le-only
/// `BoundedStandardForm` cold start.
pub(crate) fn solve_bounded_dual<'m>(
    bsf: &BoundedStandardForm,
    a: impl PhaseInput<'m>,
    b: &[f64],
    c: &[f64],
    options: &SolverOptions,
    ubs: &[f64],
) -> (BoundedOutcome, BoundedDualState) {
    let state = BoundedDualState::cold(bsf, b);
    iterate::iterate(state, bsf, a, b, c, options, ubs)
}

// ── Eq+UB dispatch counter (sentinel tests only) ────────────────────────────

#[cfg(test)]
thread_local! {
    static EQ_UB_DISPATCH_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_eq_ub_dispatch_count() {
    EQ_UB_DISPATCH_COUNT.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn eq_ub_dispatch_count() -> u64 {
    EQ_UB_DISPATCH_COUNT.with(|c| c.get())
}

#[cfg(test)]
pub(super) fn bump_eq_ub_dispatch_count() {
    EQ_UB_DISPATCH_COUNT.with(|c| c.set(c.get().saturating_add(1)));
}

#[cfg(not(test))]
#[inline(always)]
pub(super) fn bump_eq_ub_dispatch_count() {}

// ── Augmented bounded primal thin wrappers ──────────────────────────────────

/// Bounded primal simplex Phase I on augmented matrix.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bounded_primal_phase1<'m>(
    a_aug: impl PhaseInput<'m>,
    c_aug: &[f64],
    ubs_aug: &[f64],
    n_struct: usize,
    state: &mut BoundedDualState,
    options: &SolverOptions,
    iters: &mut usize,
) -> SimplexOutcome {
    primal::primal_simplex_aug(
        a_aug,
        c_aug,
        ubs_aug,
        n_struct,
        state,
        options,
        iters,
        Some(n_struct),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn bounded_primal_phase2_aug<'m>(
    a_aug: impl PhaseInput<'m>,
    c_aug: &[f64],
    ubs_aug: &[f64],
    n_struct: usize,
    state: &mut BoundedDualState,
    options: &SolverOptions,
    iters: &mut usize,
) -> SimplexOutcome {
    primal::primal_simplex_aug(a_aug, c_aug, ubs_aug, n_struct, state, options, iters, None)
}
