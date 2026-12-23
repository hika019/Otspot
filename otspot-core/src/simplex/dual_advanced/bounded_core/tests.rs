use super::*;
use crate::basis::{BasisManager, LuBasis};
use crate::diag::{lp_bounded_dual_work_snapshot, reset_lp_bounded_dual_work_counters};
use crate::options::SolverOptions;
use crate::problem::{ConstraintType, LpProblem};
use crate::simplex::dual_advanced::bound_flip::{
    bfrt_flip_invocations, reset_bfrt_flip_invocations,
};
use crate::simplex::standard_form::build_bounded_standard_form;
use crate::tolerances::PIVOT_TOL;
use otspot_num::sparse::{CscMatrix, SparseVec};

/// Small boxed-var LP with `c̃ = max(c,0) ≡ 0` (every `c` is negative).
/// The dual phase on the cost-perturbed LP has *all reduced costs zero*,
/// which keeps the loop in a degenerate stall once an lb-violation is
/// injected — useful for cold-start sanity but *not* for Optimal-only
/// convergence assertions. Used for dimension / immediate-terminate tests.
///
///     min  -x0 - x1
///     s.t.  x0 + x1 ≤ 6
///           x0 - x1 ≤ 2
///           0 ≤ x0 ≤ 4, 0 ≤ x1 ≤ 4
/// Original optimum: x0=2, x1=4, obj=-6 (unused here — the cost-perturbed
/// dual phase, not the original LP, drives the loop).
fn lp_boxed_2x2_degenerate() -> LpProblem {
    let rows = vec![0, 0, 1, 1];
    let cols = vec![0, 1, 0, 1];
    let vals = vec![1.0, 1.0, 1.0, -1.0];
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, 2, 2).unwrap();
    let b = vec![6.0, 2.0];
    let c = vec![-1.0, -1.0];
    let ctypes = vec![ConstraintType::Le, ConstraintType::Le];
    let bounds = vec![(0.0, 4.0), (0.0, 4.0)];
    LpProblem::new_general(c, a, b, ctypes, bounds, None).unwrap()
}

/// Mixed bounds: boxed + half-finite + fixed. Fixed vars have ub = 0
/// after the lb-shift, so BFRT must early-skip (weight = 0). All `c < 0`
/// → degenerate dual phase (`c̃ = 0`); used to exercise the
/// fixed-variable handling, not optimality.
/// Fixture descriptor: an LP and a list of synthetic primal
/// infeasibilities to inject into the cold-start `x_B` before running
/// `iterate`. Positive costs (`c̃ = max(c, 0) = c`) keep reduced costs
/// dual-feasible at cold start so BFRT has multiple breakpoints to walk
/// when the loop tries to recover from the injection.
struct InvariantFixture {
    problem: LpProblem,
}

/// 1-row, 2 boxed positive-cost vars — minimal shape that still walks
/// past one breakpoint when the residual is large enough.
///     min  x0 + 2 x1
///     s.t. x0 + x1 ≤ 5
///          0 ≤ x0 ≤ 4, 0 ≤ x1 ≤ 3
fn fixture_one_row_two_boxed() -> InvariantFixture {
    let rows = vec![0, 0];
    let cols = vec![0, 1];
    let vals = vec![1.0, 1.0];
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, 1, 2).unwrap();
    let b = vec![5.0];
    let c = vec![1.0, 2.0];
    let ctypes = vec![ConstraintType::Le];
    let bounds = vec![(0.0, 4.0), (0.0, 3.0)];
    let problem = LpProblem::new_general(c, a, b, ctypes, bounds, None).unwrap();
    InvariantFixture { problem }
}

/// 2 rows, 3 boxed vars with distinct positive costs and tight upper
/// bounds. Designed so BFRT crosses multiple breakpoints during the
/// infeasibility recovery (`|residual| > u_0 · trow[0]`).
///     min  x0 + 3 x1 + 5 x2
///     s.t. x0 + x1 + x2 ≤ 7
///          0.5 x0 + x1 + 2 x2 ≤ 6
///          0 ≤ x0 ≤ 2, 0 ≤ x1 ≤ 2, 0 ≤ x2 ≤ 1
fn fixture_two_rows_three_boxed() -> InvariantFixture {
    let rows = vec![0, 0, 0, 1, 1, 1];
    let cols = vec![0, 1, 2, 0, 1, 2];
    let vals = vec![1.0, 1.0, 1.0, 0.5, 1.0, 2.0];
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, 2, 3).unwrap();
    let b = vec![7.0, 6.0];
    let c = vec![1.0, 3.0, 5.0];
    let ctypes = vec![ConstraintType::Le, ConstraintType::Le];
    let bounds = vec![(0.0, 2.0), (0.0, 2.0), (0.0, 1.0)];
    let problem = LpProblem::new_general(c, a, b, ctypes, bounds, None).unwrap();
    InvariantFixture { problem }
}

/// Reconstruct the full primal vector from `(basis, x_b, at_upper)` and
/// compute the algebraic residual `A · x_full − b_effective`. The flip-
/// apply step is exactly what keeps this residual at zero: when `at_upper`
#[test]
fn cold_state_from_bsf_has_consistent_dimensions() {
    let lp = lp_boxed_2x2_degenerate();
    let bsf = build_bounded_standard_form(&lp);
    let state = BoundedDualState::cold(&bsf, &bsf.b);
    assert_eq!(state.basis.len(), bsf.m);
    assert_eq!(state.x_b.len(), bsf.m);
    assert_eq!(state.at_upper.len(), bsf.n_total);
    assert_eq!(state.is_basic.len(), bsf.n_total);
    for j in 0..bsf.n_shifted {
        assert!(!state.is_basic[j]);
        assert!(!state.at_upper[j]);
    }
    assert_eq!(state.x_b, bsf.b);
}

/// Cold-start dual phase on Le-only b≥0 input terminates immediately
/// (x_B = b ≥ 0 already primal-feasible). No iterations beyond the
/// optimality probe.
#[test]
fn cold_dual_le_only_terminates_immediately() {
    let lp = lp_boxed_2x2_degenerate();
    let bsf = build_bounded_standard_form(&lp);
    let opts = SolverOptions::default();
    let (outcome, state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    match outcome {
        BoundedOutcome::Optimal => {}
        other => panic!("expected Optimal, got {:?}", other),
    }
    assert_eq!(state.iterations, 1);
}

/// SENTINEL (task 10 / bug-hunt P1): `iterate` must NOT mint `Optimal` off
/// a stale `state.x_b` that disagrees with a fresh `B^{-1} b_rhs`
/// recomputation (accounting for at-upper contributions). Same construction
/// as `dual::tests::dual_simplex_core_rejects_stale_x_b_inconsistent_with_
/// b_rhs`, applied to the bounded core's own `iterate` loop.
///
/// LP: min 0·x s.t. x ≤ -1 (singleton Le row), 0 ≤ x ≤ 5 — genuinely
/// infeasible (finite ub=5 forces the bounded/BFRT dispatch path).
/// `build_bounded_standard_form` row-negates a Le row with negative RHS,
/// flipping the slack's coefficient and `bsf.b` — so the true `x_B` is NOT
/// simply `bsf.b`; it is independently recomputed below via
/// `LuBasis::ftran_dense` on `bsf.initial_basis`, the same primitive
/// `iterate` itself uses, invoked here directly by the test.
///
/// `state.x_b` is corrupted to `[0.0]` (standing in for eta-accumulated
/// drift) — looks feasible to the leaving-row scan but disagrees with the
/// oracle. `BoundedOutcome` has no `Stalled` variant, so the honest bail is
/// `Timeout` (mirroring `finish_bounded`'s `BoundViolation` → `Timeout`
/// precedent for this same enum).
///
/// No-op / revert-fail proof: reverting the fix (restoring the pre-fix
/// immediate `Optimal` on `leaving_row.is_none()`) makes this test FAIL
/// with `Optimal` instead of `Timeout` — confirmed manually against the
/// pre-fix code during the bug-hunt session that produced this fix.
#[test]
fn iterate_rejects_stale_x_b_inconsistent_with_b_rhs() {
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
    let lp = LpProblem::new_general(
        vec![0.0],
        a,
        vec![-1.0],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0)],
        None,
    )
    .unwrap();
    let bsf = build_bounded_standard_form(&lp);
    assert!(
        bsf.upper_bounds.iter().any(|&u| u.is_finite()),
        "test premise: a finite upper bound must be present to force bounded dispatch"
    );

    // Independent oracle: fresh LU solve of B^{-1} * bsf.b on the loop's own
    // initial basis (matches whatever row-negation / slack-sign convention
    // build_bounded_standard_form chose — not assumed, computed).
    let mut oracle_x_b = bsf.b.clone();
    let mut bm = LuBasis::new(&bsf.a, &bsf.initial_basis, 50).unwrap();
    bm.ftran_dense(&mut oracle_x_b);
    assert!(
        oracle_x_b[0] < -PIVOT_TOL,
        "oracle premise: true B^-1 bsf.b must be infeasible, got {:?}",
        oracle_x_b
    );

    let mut state = BoundedDualState::cold(&bsf, &bsf.b);
    // Corrupt x_b: stands in for eta-accumulated drift. Looks feasible but
    // disagrees with the oracle B^-1 bsf.b computed above.
    state.x_b[0] = 0.0;

    let opts = SolverOptions::default();
    let (outcome, _final_state) = iterate(
        state,
        &bsf,
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &opts,
        &bsf.upper_bounds,
    );

    assert!(
        matches!(outcome, BoundedOutcome::Timeout(_)),
        "iterate must re-derive x_b from b_rhs and honestly bail Timeout \
         (no Stalled variant exists for BoundedOutcome) when the fresh \
         recomputation is infeasible; got {:?}",
        outcome
    );
}

/// UbViolationOutOfScope must be reachable: inject `x_B[r] > u_basis[r]`
/// with no lb-violation present. The loop must return the specialised
/// variant (not `Timeout`) so the wiring layer can route deterministically.
#[test]
fn ub_violation_returns_specialised_outcome() {
    let fx = fixture_two_rows_three_boxed();
    let bsf = build_bounded_standard_form(&fx.problem);
    let mut state = BoundedDualState::cold(&bsf, &bsf.b);
    // The slack basis column for row 0 has upper = +∞ in the bounded form
    // (slacks have no finite ub by construction). To trigger the
    // ub-violation branch we need a basis row whose basic column carries a
    // finite ub; pivot a structural boxed var into the basis manually by
    // overwriting state.basis[0] = 2 (col index of x2, ub=1), set x_b[0]
    // beyond x2's ub, and leave x_b[1] feasible. No lb violation ⇒
    // pricing exits the loop at the ub-violation check.
    let target_col = 2; // x2 with ub = 1.0 (post-shift).
    assert!(bsf.upper_bounds[target_col].is_finite());
    state.basis[0] = target_col;
    state.is_basic[target_col] = true;
    // Keep the second basis row's slack basic; clear the original slack
    // for row 0 from the basic flag set (the LU will see an inconsistent
    // basis but iterate must still terminate on the pricing check before
    // FTRAN gets invoked).
    let prev_slack = bsf.initial_basis[0];
    if prev_slack != target_col {
        state.is_basic[prev_slack] = false;
    }
    state.x_b[0] = bsf.upper_bounds[target_col] + 1.5; // strictly above ub
    state.x_b[1] = state.x_b[1].max(0.0);
    let opts = SolverOptions {
        deadline: Some(std::time::Instant::now() + std::time::Duration::from_millis(200)),
        ..SolverOptions::default()
    };
    let (outcome, _post) = iterate(
        state,
        &bsf,
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &opts,
        &bsf.upper_bounds,
    );
    match outcome {
        BoundedOutcome::UbViolationOutOfScope { row, .. } => {
            assert_eq!(row, 0);
        }
        // Singular-basis is also acceptable: the synthetic basis swap
        // may not factor. Either way, Timeout would mean the ub-violation
        // detection failed to short-circuit, which is the regression we
        // are guarding against.
        BoundedOutcome::SingularBasis => {}
        other => panic!(
            "expected UbViolationOutOfScope or SingularBasis, got {:?}",
            other
        ),
    }
}

// ── extract_solution_bounded / extract_dual_info_bounded tests ────────

/// RAII guard for `AT_UPPER_APPLY_DISABLE`.
struct AtUpperApplyGuard(bool);
impl AtUpperApplyGuard {
    fn disabled() -> Self {
        Self(set_at_upper_apply_disabled(true))
    }
}
impl Drop for AtUpperApplyGuard {
    fn drop(&mut self) {
        set_at_upper_apply_disabled(self.0);
    }
}

#[test]
fn reduced_cost_projection_zeros_inactive_bound_duals() {
    let a = CscMatrix::from_triplets(&[0, 0, 0], &[0, 1, 2], &[1.0, 1.0, 1.0], 1, 3).unwrap();
    let problem = LpProblem::new_general(
        vec![0.0; 3],
        a,
        vec![10.0],
        vec![ConstraintType::Le],
        vec![(0.0, 100.0), (0.0, 5.0), (0.0, 5.0)],
        None,
    )
    .unwrap();
    let solution = vec![2.0, 0.0, 5.0];
    let mut rc = vec![-1.0e-8, -2.0, 3.0];

    project_reduced_costs_to_active_bounds(&problem, &solution, &mut rc);

    assert_eq!(
        rc[0], 0.0,
        "inactive upper-bound roundoff must not become a positive z_ub"
    );
    assert_eq!(
        rc[1], 0.0,
        "negative lower-bound reduced cost is an active z_lb and must be projected to zero"
    );
    assert_eq!(
        rc[2], 0.0,
        "positive upper-bound reduced cost must not be hidden by z_lb"
    );
}

/// Table-driven fixture for extract_solution_bounded.
///
/// Each row: expected solution after manually placing at least one
/// non-basic variable at its upper bound (at_upper = true).
struct ExtractFixture {
    name: &'static str,
    problem: LpProblem,
    /// Columns to flip to at_upper in the cold-start state.
    flip_to_upper: Vec<usize>,
    /// Expected solution after the flip.
    expected: Vec<f64>,
}

/// Fixture: lb=0, ub=∞ — no variable at upper; extract_solution_bounded
/// must match extract_solution on the same cold-start state.
fn fixture_unbounded_compat() -> ExtractFixture {
    // min x0 + 2 x1, x0 + x1 ≤ 3, x0,x1 ≥ 0 (no UB)
    // Optimal (perturbed = original since c > 0): x0=x1=0
    let rows = vec![0, 0];
    let cols = vec![0, 1];
    let vals = vec![1.0, 1.0];
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, 1, 2).unwrap();
    let problem = LpProblem::new_general(
        vec![1.0, 2.0],
        a,
        vec![3.0],
        vec![ConstraintType::Le],
        vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
        None,
    )
    .unwrap();
    ExtractFixture {
        name: "unbounded_compat",
        problem,
        flip_to_upper: vec![], // nothing at upper
        expected: vec![0.0, 0.0],
    }
}

/// Fixture: lb=0, ub=1 — x0 manually placed at ub=1.
fn fixture_boxed_ub1() -> ExtractFixture {
    // min x0 + x1, x0 + x1 ≤ 5, 0 ≤ x0 ≤ 1, 0 ≤ x1 ≤ 1
    // build_bounded: n_shifted=2, upper_bounds=[1,1,∞]
    // manual: at_upper[0]=true (x0=1), x1=0 (at lb)
    // expected: x0=1, x1=0
    let rows = vec![0, 0];
    let cols = vec![0, 1];
    let vals = vec![1.0, 1.0];
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, 1, 2).unwrap();
    let problem = LpProblem::new_general(
        vec![1.0, 1.0],
        a,
        vec![5.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 1.0)],
        None,
    )
    .unwrap();
    ExtractFixture {
        name: "boxed_ub1",
        problem,
        flip_to_upper: vec![0], // x0 at ub=1
        expected: vec![1.0, 0.0],
    }
}

/// Fixture: lb=−5, ub=5 — shifted variable at ub=10 (post-shift), orig=5.
fn fixture_nonzero_lb() -> ExtractFixture {
    // min x0 + x1, x0 + x1 ≤ 5, -5 ≤ x0 ≤ 5, -5 ≤ x1 ≤ 5
    // build_bounded: x0_shifted = x0 + 5, ub_shifted=10, offset=-5
    // manual: at_upper[0]=true (x0_shifted=10 → x0=5)
    // expected: x0=5, x1=-5 (x1 at lb default)
    let rows = vec![0, 0];
    let cols = vec![0, 1];
    let vals = vec![1.0, 1.0];
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, 1, 2).unwrap();
    let problem = LpProblem::new_general(
        vec![1.0, 1.0],
        a,
        vec![5.0],
        vec![ConstraintType::Le],
        vec![(-5.0, 5.0), (-5.0, 5.0)],
        None,
    )
    .unwrap();
    ExtractFixture {
        name: "nonzero_lb",
        problem,
        flip_to_upper: vec![0], // x0_shifted at ub=10 → x0=5
        expected: vec![5.0, -5.0],
    }
}

/// Build a `BoundedDualState` that reflects `flip_to_upper` columns being
/// at their upper bounds. Adjusts `x_b` (single basic slack) so that
/// `A * x_full = b` holds.
fn state_with_flips(bsf: &BoundedStandardForm, flip_cols: &[usize]) -> BoundedDualState {
    let mut state = BoundedDualState::cold(bsf, &bsf.b);
    for &j in flip_cols {
        assert!(!state.is_basic[j], "can only flip non-basic columns");
        assert!(
            bsf.upper_bounds[j].is_finite(),
            "flip target must have finite ub"
        );
        state.at_upper[j] = true;
        // Adjust x_b[i] for each basic row: x_b[i] -= upper_bounds[j] * A[i,j]
        let (rows, vals) = bsf.a.get_column(j).unwrap();
        for (k, &row) in rows.iter().enumerate() {
            if row < bsf.m {
                state.x_b[row] -= vals[k] * bsf.upper_bounds[j];
            }
        }
    }
    state
}

/// Table-driven correctness: three bound patterns each check that the
/// expected original-variable value is recovered after placing one or
/// more variables at their upper bound.
#[test]
fn extract_solution_bounded_multi_fixture() {
    let fixtures = [
        fixture_unbounded_compat(),
        fixture_boxed_ub1(),
        fixture_nonzero_lb(),
    ];
    const EPS: f64 = 1e-10;
    for fx in &fixtures {
        let bsf = build_bounded_standard_form(&fx.problem);
        let state = state_with_flips(&bsf, &fx.flip_to_upper);
        let sol = extract_solution_bounded(&bsf, &state, &[]);
        assert_eq!(
            sol.len(),
            fx.expected.len(),
            "{}: solution length mismatch",
            fx.name
        );
        for (i, (&got, &want)) in sol.iter().zip(fx.expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < EPS,
                "{}: solution[{}] = {got:.6e}, expected {want:.6e}",
                fx.name,
                i
            );
        }
    }
}

/// Equivalence: for the unbounded-compat fixture (all at_upper false),
/// extract_solution_bounded must give the same result as the unbounded
/// `extract_solution` on the same state — they only diverge when at_upper
/// is true.
#[test]
fn extract_solution_bounded_matches_unbounded_when_no_at_upper() {
    use crate::simplex::primal::extract_solution;
    use crate::simplex::standard_form::build_standard_form;
    const EPS: f64 = 1e-10;
    let fx = fixture_unbounded_compat();
    let bsf = build_bounded_standard_form(&fx.problem);
    let sf = build_standard_form(&fx.problem);
    // Run bounded dual (terminates immediately; no at_upper set).
    let opts = SolverOptions::default();
    let (outcome, state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(
        matches!(outcome, BoundedOutcome::Optimal),
        "expected Optimal, got {:?}",
        outcome
    );
    // All non-basics must be at lb for the equivalence to hold.
    let any_upper = state
        .at_upper
        .iter()
        .enumerate()
        .any(|(j, &u)| u && !state.is_basic[j]);
    assert!(
        !any_upper,
        "unexpected at_upper set in unbounded-compat fixture"
    );

    let sol_bounded = extract_solution_bounded(&bsf, &state, &[]);
    // For the unscaled standard form, basis and x_b come directly from bsf initial state.
    let sol_std = extract_solution(&sf, &state.basis, &state.x_b, &[]);
    for (i, (&a, &b)) in sol_bounded.iter().zip(sol_std.iter()).enumerate() {
        assert!(
            (a - b).abs() < EPS,
            "bounded[{}]={a:.3e} vs unbounded[{}]={b:.3e}",
            i,
            i
        );
    }
}

/// No-op proof: disabling the at_upper correction in
/// extract_solution_bounded causes the boxed-ub1 sentinel to produce a
/// wrong solution. The no-op result must differ from the correct result
/// by more than EPS.
#[test]
fn extract_solution_bounded_noop_proof() {
    const EPS: f64 = 1e-6;
    let fx = fixture_boxed_ub1();
    let bsf = build_bounded_standard_form(&fx.problem);
    let state = state_with_flips(&bsf, &fx.flip_to_upper);

    let sol_correct = extract_solution_bounded(&bsf, &state, &[]);
    let sol_noop = {
        let _guard = AtUpperApplyGuard::disabled();
        extract_solution_bounded(&bsf, &state, &[])
    };

    // Correct: x0=1 (at ub). No-op: x0=0 (at_upper correction skipped).
    assert!(
        (sol_correct[0] - 1.0).abs() < EPS,
        "correct solution[0] should be 1.0, got {}",
        sol_correct[0]
    );
    assert!(
        sol_noop[0].abs() < EPS,
        "noop solution[0] should be 0.0 (correction disabled), got {}",
        sol_noop[0]
    );
    let max_diff = sol_correct
        .iter()
        .zip(sol_noop.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff > EPS,
        "no-op proof FAILED: correct and noop solutions are identical (diff={max_diff:.3e}) \
         — the at_upper correction is not load-bearing in this fixture"
    );
}

/// #149 再構成 (AGENTS「既存テストの assert・ロジックは変更しない」準拠):
/// 旧 `extract_dual_info_bounded_smoke` (solver 返却の dual ペイロードを
/// 消費する契約) は mint の `Optimal` からペイロードが消えたことで契約ごと
/// 削除し、外部供給 dual (y = B^{-T} max(c,0)_B) による bounded/legacy 同等性
/// 検証という新契約の名前として再導入した。
#[test]
fn extract_dual_info_bounded_matches_legacy_via_rebuilt_duals() {
    use crate::simplex::standard_form::build_standard_form;
    use crate::simplex::standard_form::extract_dual_info;
    let fx = fixture_unbounded_compat();
    let bsf = build_bounded_standard_form(&fx.problem);
    let sf = build_standard_form(&fx.problem);
    let opts = SolverOptions::default();
    let (outcome, state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(
        matches!(outcome, BoundedOutcome::Optimal),
        "expected Optimal, got {outcome:?}",
    );
    // Issue 149: the mint no longer carries dual variables (`Optimal` lost
    // its payload — `finish_bounded` discarded them, Phase 2 re-mints its
    // own). Rebuild exactly the vector the pre-149 mint produced
    // (`y = B^{-T} max(c,0)_B`) so the extraction-comparison intent of this
    // test survives unchanged.
    let c_perturbed: Vec<f64> = bsf.c.iter().map(|&v| v.max(0.0)).collect();
    let mut y_std = vec![0.0f64; bsf.m];
    let mut y_bm = LuBasis::new(&bsf.a, &state.basis, 50).unwrap();
    crate::simplex::dual_common::compute_dual_vars_into(
        &c_perturbed,
        &mut y_bm,
        &state.basis,
        &mut y_std,
    );
    let solution = extract_solution_bounded(&bsf, &state, &[]);
    let (dual_b, rc_b, slack_b) =
        extract_dual_info_bounded(&bsf, &fx.problem, &y_std, &solution, &[]);
    // Compare with the legacy path on the equivalent standard form.
    let (dual_s, rc_s, slack_s) = extract_dual_info(
        &sf,
        &fx.problem,
        &y_std[..sf.m.min(y_std.len())],
        &solution,
        &[],
    );
    // For a Le-only non-negated problem the row_negated flags are all false;
    // the dual vectors must match entry for entry.
    const EPS: f64 = 1e-8;
    for i in 0..dual_b.len() {
        assert!(
            (dual_b[i] - dual_s[i]).abs() < EPS,
            "dual[{}]: bounded={:.3e}, std={:.3e}",
            i,
            dual_b[i],
            dual_s[i]
        );
    }
    for j in 0..rc_b.len() {
        assert!(
            (rc_b[j] - rc_s[j]).abs() < EPS,
            "rc[{}]: bounded={:.3e}, std={:.3e}",
            j,
            rc_b[j],
            rc_s[j]
        );
    }
    for i in 0..slack_b.len() {
        assert!(
            (slack_b[i] - slack_s[i]).abs() < EPS,
            "slack[{}]: bounded={:.3e}, std={:.3e}",
            i,
            slack_b[i],
            slack_s[i]
        );
    }
}

// ── phase2_primal_bounded tests ────────────────────────────────────────

/// End-to-end Phase 2: start from bounded dual Optimal (perturbed costs),
/// run phase2_primal_bounded with original costs, verify the known optimal.
///
/// LP: min -x0 - x1, x0+x1 ≤ 6, x0-x1 ≤ 2, 0 ≤ x0 ≤ 4, 0 ≤ x1 ≤ 4
/// Known optimal: x0=4, x1=2, obj=-6.
#[test]
fn phase2_primal_bounded_reaches_known_optimal() {
    let lp = lp_boxed_2x2_degenerate();
    let bsf = build_bounded_standard_form(&lp);
    let opts = SolverOptions::default();
    // Bounded dual: c̃ = max(c,0) = [0,0] → terminates immediately with slack basis.
    let (dual_outcome, dual_state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(matches!(dual_outcome, BoundedOutcome::Optimal));

    let mut iters = 0usize;
    let (p2_outcome, p2_state) = phase2_primal_bounded(
        &bsf,
        dual_state,
        &bsf.a,
        &bsf.c,
        &opts,
        &mut iters,
        &bsf.upper_bounds,
    );
    assert!(
        matches!(p2_outcome, SimplexOutcome::Optimal(..)),
        "Phase 2 did not reach Optimal: {:?}",
        p2_outcome
    );
    let sol = extract_solution_bounded(&bsf, &p2_state, &[]);
    let obj: f64 = lp.c.iter().zip(sol.iter()).map(|(c, x)| c * x).sum();
    assert!(
        (obj - (-6.0)).abs() < 1e-6,
        "expected obj=-6.0, got {obj:.6e}"
    );
    assert!(
        (sol[0] - 4.0).abs() < 1e-6 && (sol[1] - 2.0).abs() < 1e-6,
        "expected x=(4,2), got ({:.3e},{:.3e})",
        sol[0],
        sol[1]
    );
    assert!(iters > 0, "phase2 should have made at least one iteration");
}

/// Phase 2 with no original-cost improvement needed: perturbed ≡ original
/// (all c ≥ 0). The loop must return Optimal on the very first pricing pass.
#[test]
fn phase2_primal_bounded_noop_when_already_optimal() {
    let fx = fixture_one_row_two_boxed(); // c = [1, 2] (all positive)
    let bsf = build_bounded_standard_form(&fx.problem);
    let opts = SolverOptions::default();
    let (dual_outcome, dual_state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(matches!(dual_outcome, BoundedOutcome::Optimal));
    let mut iters = 0usize;
    let (p2_outcome, _) = phase2_primal_bounded(
        &bsf,
        dual_state,
        &bsf.a,
        &bsf.c,
        &opts,
        &mut iters,
        &bsf.upper_bounds,
    );
    assert!(
        matches!(p2_outcome, SimplexOutcome::Optimal(..)),
        "expected Optimal, got {:?}",
        p2_outcome
    );
    // c = [1,2] ≥ 0 so c̃ = c; dual already optimal for original costs.
    assert_eq!(
        iters, 1,
        "should terminate after one pricing pass (no improvement)"
    );
}

// ── bounded_obj Timeout sentinel ─────────────────────────────────────────

/// Sentinel: `iterate` Phase 1 dual Timeout returns the bounded objective,
/// including non-basic at-upper-bound contributions.
///
/// Table-driven over two fixtures. Each pre-sets one structural variable at
/// its upper bound via `state_with_flips`, then triggers a deadline Timeout
/// on the first iteration (already-expired deadline). The test asserts
/// `returned_obj ≈ bounded_obj` within 1e-10.
///
/// No-op proof is embedded: `|bounded_obj − basic_obj| ≥ MIN_CONTRIBUTION`
/// guarantees the test fails if the Timeout path were reverted to
/// `basic_obj` (diff > MIN_CONTRIBUTION >> 1e-10).
#[test]
fn phase1_dual_timeout_obj_matches_bounded_obj() {
    const EPS: f64 = 1e-10;
    const MIN_CONTRIBUTION: f64 = 0.5;

    let p1_problem = fixture_one_row_two_boxed().problem;
    let p2_problem = fixture_two_rows_three_boxed().problem;
    let bsfs = [
        (
            "one_row_two_boxed_x1_at_upper",
            build_bounded_standard_form(&p1_problem),
            1usize,
        ),
        (
            "two_rows_three_boxed_x0_at_upper",
            build_bounded_standard_form(&p2_problem),
            0usize,
        ),
    ];

    for (name, bsf, flip_col) in &bsfs {
        let state = state_with_flips(bsf, &[*flip_col]);

        let exp_bounded = bounded_obj(
            &bsf.c,
            &state.basis,
            &state.x_b,
            &state.at_upper,
            &state.is_basic,
            &bsf.upper_bounds,
        );
        let exp_basic = basic_obj(&bsf.c, &state.basis, &state.x_b);

        assert!(
            (exp_bounded - exp_basic).abs() >= MIN_CONTRIBUTION,
            "{name}: fixture degenerate — bounded_obj={exp_bounded:.6e} \
             basic_obj={exp_basic:.6e} differ by {:.3e} < {MIN_CONTRIBUTION:.1e}",
            (exp_bounded - exp_basic).abs()
        );

        let deadline = std::time::Instant::now() - std::time::Duration::from_millis(1);
        let opts = SolverOptions {
            deadline: Some(deadline),
            ..SolverOptions::default()
        };
        let (outcome, _) = iterate(state, bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
        match outcome {
            BoundedOutcome::Timeout(obj) => {
                assert!(
                    (obj - exp_bounded).abs() < EPS,
                    "{name}: Phase 1 dual Timeout obj={obj:.6e} differs from \
                     bounded_obj={exp_bounded:.6e} by {:.3e}; \
                     basic_obj={exp_basic:.6e} — at_upper contributions missing",
                    (obj - exp_bounded).abs()
                );
            }
            other => panic!("{name}: expected Timeout (expired deadline), got {other:?}"),
        }
    }
}

/// Sentinel: `phase2_primal_bounded` Timeout returns the bounded objective,
/// including non-basic at-upper-bound contributions.
///
/// Pre-sets x0 at ub=1 in a primal-feasible state and forces a deadline
/// Timeout on the first iteration. Asserts returned obj ≈ bounded_obj.
/// No-op proof embedded: diff from basic_obj ≥ MIN_CONTRIBUTION.
#[test]
fn phase2_primal_timeout_obj_matches_bounded_obj() {
    const EPS: f64 = 1e-10;
    const MIN_CONTRIBUTION: f64 = 0.5;

    let problem = fixture_boxed_ub1().problem;
    let bsf = build_bounded_standard_form(&problem);
    let state = state_with_flips(&bsf, &[0]); // x0 at ub=1

    let exp_bounded = bounded_obj(
        &bsf.c,
        &state.basis,
        &state.x_b,
        &state.at_upper,
        &state.is_basic,
        &bsf.upper_bounds,
    );
    let exp_basic = basic_obj(&bsf.c, &state.basis, &state.x_b);

    assert!(
        (exp_bounded - exp_basic).abs() >= MIN_CONTRIBUTION,
        "fixture degenerate — bounded_obj={exp_bounded:.6e} \
         basic_obj={exp_basic:.6e} differ by {:.3e} < {MIN_CONTRIBUTION:.1e}",
        (exp_bounded - exp_basic).abs()
    );

    let deadline = std::time::Instant::now() - std::time::Duration::from_millis(1);
    let opts = SolverOptions {
        deadline: Some(deadline),
        ..SolverOptions::default()
    };
    let mut iters = 0usize;
    let (outcome, _) = phase2_primal_bounded(
        &bsf,
        state,
        &bsf.a,
        &bsf.c,
        &opts,
        &mut iters,
        &bsf.upper_bounds,
    );
    match outcome {
        SimplexOutcome::Timeout(obj) => {
            assert!(
                (obj - exp_bounded).abs() < EPS,
                "Phase 2 primal Timeout obj={obj:.6e} differs from \
                 bounded_obj={exp_bounded:.6e} by {:.3e}; \
                 basic_obj={exp_basic:.6e} — at_upper contributions missing",
                (obj - exp_bounded).abs()
            );
        }
        other => panic!("expected Timeout (expired deadline), got {other:?}"),
    }
}

/// Sentinel: `bounded_obj` panics in debug mode when a variable is
/// simultaneously in `at_upper` and `is_basic` (invariant violation).
///
/// No-op proof: removing the `debug_assert!(!is_basic[j], ...)` inside
/// `bounded_obj` makes this test NOT panic → `#[should_panic]` causes FAIL.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "invariant at_upper")]
fn bounded_obj_invariant_violation_panics_in_debug() {
    let c = vec![1.0, 2.0];
    let basis = vec![0usize];
    let x_b = vec![0.0];
    let at_upper = vec![false, true]; // var 1 at upper
    let is_basic = vec![true, true]; // var 1 ALSO basic → invariant violation
    let ubs = vec![5.0, 3.0];
    let _ = bounded_obj(&c, &basis, &x_b, &at_upper, &is_basic, &ubs);
}

/// Reference implementation of the OLD strict-min-ratio bounded ratio test
/// (`step < min_step`, first eligible row wins on a tie). Used only to prove
/// the sentinel below bites: reverting `select_leaving_bounded` to this rule
/// reselects the near-zero pivot under degeneracy.
fn old_strict_min_leaving(
    alpha: &[f64],
    dir: f64,
    x_b: &[f64],
    basis: &[usize],
    ubs: &[f64],
    ub_q: f64,
    m: usize,
) -> Option<usize> {
    let mut min_step = f64::INFINITY;
    let mut leaving_row: Option<usize> = None;
    for i in 0..m {
        let eff = alpha[i] * dir;
        let xi = x_b[i];
        let ub_i = ubs[basis[i]];
        if eff > PIVOT_TOL {
            let step = (xi / eff).max(0.0);
            if step < min_step {
                min_step = step;
                leaving_row = Some(i);
            }
        } else if eff < -PIVOT_TOL && ub_i.is_finite() {
            let step = ((ub_i - xi) / (-eff)).max(0.0);
            if step < min_step {
                min_step = step;
                leaving_row = Some(i);
            }
        }
    }
    if ub_q.is_finite() && ub_q < min_step {
        return None; // flip
    }
    leaving_row
}

/// Sentinel (no-op proof) for the grow22 regression: under full degeneracy
/// (every basic variable at a zero ratio) the bounded ratio test must select
/// the row with the *largest* pivot for numerical stability. The previous
/// strict-min-ratio rule kept the first eligible row regardless of pivot
/// magnitude; on grow22's all-`Eq` Phase II this repeatedly chose pivots of
/// order 1e-8, accumulating LU error until the basis turned singular and the
/// solve returned NumericalError.
///
/// Three rows share ratio 0 with pivots `10·PIVOT_TOL` (row 0, just above
/// the eligibility floor), 50 (row 1), and 1.0 (row 2).
/// `select_leaving_bounded` must pick row 1 (largest |pivot|). Reverting to
/// `old_strict_min_leaving` picks row 0 (the tiny pivot), so the
/// `assert_eq!(row, 1)` below FAILs — proving the fix is load-bearing.
#[test]
fn select_leaving_bounded_picks_large_pivot_under_degeneracy() {
    let tiny = PIVOT_TOL * 10.0; // eligible (> floor) but ill-conditioned
    let alpha = [tiny, 50.0, 1.0];
    let dir = 1.0;
    let x_b = [0.0, 0.0, 0.0]; // fully degenerate vertex
    let basis = [0usize, 1, 2];
    let ubs = [f64::INFINITY; 3];
    let ub_q = f64::INFINITY;
    let m = 3;

    match select_leaving_bounded(
        &alpha, dir, &x_b, &basis, &ubs, ub_q, m, PIVOT_TOL, PIVOT_TOL, None,
    ) {
        BoundedLeave::Pivot { row, step, .. } => {
            assert_eq!(row, 1, "must pick the largest pivot (row 1, |α|=50)");
            assert_eq!(step, 0.0, "degenerate vertex ⇒ zero step");
        }
        other => panic!("expected a Pivot, got {other:?}"),
    }

    // No-op proof: the old strict-min rule selects the tiny-pivot row 0.
    let old = old_strict_min_leaving(&alpha, dir, &x_b, &basis, &ubs, ub_q, m);
    assert_eq!(
        old,
        Some(0),
        "old strict-min rule must select the tiny-pivot row 0 (proves the sentinel bites)"
    );
}

/// The upper-bound leaving branch must also obey largest-pivot selection.
/// Two basic variables sit exactly at their upper bound (room 0, ratio 0)
/// with increasing direction; pivots are 1e-8 (row 0) and 8.0 (row 1).
#[test]
fn select_leaving_bounded_picks_large_pivot_at_upper_bound() {
    // dir·alpha < 0 ⇒ basic variable increases toward its ub.
    let alpha = [-(PIVOT_TOL * 10.0), -8.0];
    let dir = 1.0;
    let x_b = [5.0, 5.0]; // already at ub ⇒ room 0 ⇒ degenerate
    let basis = [0usize, 1];
    let ubs = [5.0, 5.0];
    let ub_q = f64::INFINITY;
    let m = 2;

    match select_leaving_bounded(
        &alpha, dir, &x_b, &basis, &ubs, ub_q, m, PIVOT_TOL, PIVOT_TOL, None,
    ) {
        BoundedLeave::Pivot { row, at_ub, .. } => {
            assert_eq!(row, 1, "must pick the largest ub-pivot (row 1, |α|=8)");
            assert!(at_ub, "leaving variable hits its upper bound");
        }
        other => panic!("expected a Pivot, got {other:?}"),
    }
}

/// Phase I artificial preference (ON vs OFF) for `select_leaving_bounded`.
/// The tie-band (ratio ≤ θ) holds a structural row (basis 2, larger pivot)
/// and an artificial row (basis 5 ≥ threshold, smaller pivot), both at the
/// degenerate vertex (ratio 0). `art_threshold = Some(5)` drives the
/// artificial out; `None` keeps the largest-pivot structural choice. θ —
/// hence the step (0 here) and feasibility — is identical for both.
#[test]
fn select_leaving_bounded_phase1_prefers_artificial() {
    let alpha = [4.0, 1.0];
    let dir = 1.0;
    let x_b = [0.0, 0.0];
    let basis = [2usize, 5usize];
    let ubs = [f64::INFINITY; 6];
    let ub_q = f64::INFINITY;
    let m = 2;

    // OFF: largest pivot (structural row 0).
    let off = select_leaving_bounded(
        &alpha, dir, &x_b, &basis, &ubs, ub_q, m, PIVOT_TOL, PIVOT_TOL, None,
    );
    match off {
        BoundedLeave::Pivot { row, .. } => assert_eq!(row, 0, "OFF picks structural row 0"),
        other => panic!("expected Pivot, got {other:?}"),
    }

    // ON: artificial row 1 (basis 5 ≥ 5) leaves first.
    let on = select_leaving_bounded(
        &alpha,
        dir,
        &x_b,
        &basis,
        &ubs,
        ub_q,
        m,
        PIVOT_TOL,
        PIVOT_TOL,
        Some(5),
    );
    match on {
        BoundedLeave::Pivot { row, step, .. } => {
            assert_eq!(row, 1, "ON drives the artificial (row 1) out first");
            assert_eq!(step, 0.0, "degenerate vertex ⇒ zero step (θ unchanged)");
        }
        other => panic!("expected Pivot, got {other:?}"),
    }
}

/// No-op proof: an artificial row OUTSIDE the tie-band (ratio 1 ≫ θ) is never
/// preferred — the preference reorders only within θ and never changes the
/// min ratio. `Some(threshold)` matches `None` here.
#[test]
fn select_leaving_bounded_phase1_artificial_outside_band_noop() {
    let alpha = [1.0, 1.0];
    let dir = 1.0;
    let x_b = [0.0, 1.0]; // row 0 ratio 0 (in band), row 1 artificial ratio 1
    let basis = [2usize, 5usize];
    let ubs = [f64::INFINITY; 6];
    let ub_q = f64::INFINITY;
    let m = 2;

    let off = select_leaving_bounded(
        &alpha, dir, &x_b, &basis, &ubs, ub_q, m, PIVOT_TOL, PIVOT_TOL, None,
    );
    let on = select_leaving_bounded(
        &alpha,
        dir,
        &x_b,
        &basis,
        &ubs,
        ub_q,
        m,
        PIVOT_TOL,
        PIVOT_TOL,
        Some(5),
    );
    let off_row = match off {
        BoundedLeave::Pivot { row, .. } => row,
        other => panic!("expected Pivot, got {other:?}"),
    };
    let on_row = match on {
        BoundedLeave::Pivot { row, .. } => row,
        other => panic!("expected Pivot, got {other:?}"),
    };
    assert_eq!(on_row, 0, "out-of-band artificial must NOT be selected");
    assert_eq!(
        on_row, off_row,
        "preference is a no-op outside the tie-band"
    );
}

// ── sentinel: single-FTRAN primal update ─────────────────────────────────

/// RAII guard for `PRIMAL_ALPHA_SV_DISABLE`. Restores the flag on drop so
/// a panicking test cannot leak the disabled state to sibling tests.
struct PrimalAlphaSvGuard(bool);
impl PrimalAlphaSvGuard {
    fn disabled() -> Self {
        Self(set_primal_alpha_sv_disabled(true))
    }
}
impl Drop for PrimalAlphaSvGuard {
    fn drop(&mut self) {
        set_primal_alpha_sv_disabled(self.0);
    }
}

/// (a) Numerical equivalence: `SparseVec::from_dense(&alpha)` matches the
/// result of applying `basis_mgr.ftran` directly to the original column data.
/// This is the invariant that makes the single-FTRAN path correct.
///
/// Algebraic no-op proof embedded: a zero sparse vector does NOT match the
/// correct FTRAN result — proving that using `from_dense` is non-trivially
/// different from using an empty vector.
#[test]
fn primal_ftran_alpha_sv_numerical_equiv() {
    use crate::basis::BasisManager;

    // 2-row LP: slacks as initial basis. Structural cols 0,1 have
    // non-trivial FTRAN images (not just identity columns).
    let m = 2;
    // Matrix [1 1 1 0; 0.5 1 0 1] (struct + slacks)
    let a = CscMatrix::from_triplets(
        &[0, 0, 1, 1, 0, 1],
        &[0, 1, 0, 1, 2, 3],
        &[1.0, 1.0, 0.5, 1.0, 1.0, 1.0],
        m,
        4,
    )
    .unwrap();
    let basis = vec![2usize, 3]; // slack basis
    let opts = SolverOptions {
        max_etas: 50,
        ..SolverOptions::default()
    };
    let mut basis_mgr = LuBasis::new_timed(&a, &basis, opts.max_etas, None).unwrap();

    for col in 0..2usize {
        // Dense alpha via ftran_column (what the modified loop uses).
        let mut alpha = vec![0.0f64; m];
        ftran_column(&a, &mut basis_mgr, col, m, &mut alpha);

        // Sparse alpha via the old code path (raw column → ftran).
        let (cr, cv) = a.get_column(col).unwrap();
        let mut alpha_sv_old = SparseVec::from_raw_parts(cr.to_vec(), cv.to_vec(), m);
        basis_mgr.ftran(&mut alpha_sv_old);

        // New code path: from_dense.
        let alpha_sv_new = SparseVec::from_dense(&alpha);

        // Must match within 1e-10 (both compute B^{-1} a_q; rounding is negligible).
        let d_old = alpha_sv_old.to_dense();
        let d_new = alpha_sv_new.to_dense();
        for i in 0..m {
            assert!(
                (d_old[i] - d_new[i]).abs() < 1e-10,
                "col {col} row {i}: old_ftran={:.6e} from_dense={:.6e}",
                d_old[i],
                d_new[i]
            );
        }

        // Algebraic no-op proof: a zero sparse vector must differ from the
        // correct FTRAN result, proving `from_dense` is non-trivially correct.
        let zero_sv = SparseVec::from_raw_parts(vec![], vec![], m);
        let d_zero = zero_sv.to_dense();
        let max_diff: f64 = (0..m)
            .map(|i| (d_old[i] - d_zero[i]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff > 1e-6,
            "col {col}: no-op proof FAILED — zero sv matches FTRAN result (max_diff={max_diff:.3e}); \
             choose a column with non-trivial FTRAN image"
        );
    }
}

/// (b) Optimality invariant for `phase2_primal_bounded` (Site 2): the LP
///     must reach the known optimal with the single-FTRAN path active.
///
/// LP: min -x0-x1, x0+x1≤6, x0-x1≤2, 0≤x0≤4, 0≤x1≤4
/// Known optimal: x0=4, x1=2, obj=-6.
#[test]
fn phase2_primal_bounded_single_ftran_reaches_known_optimal() {
    let lp = lp_boxed_2x2_degenerate();
    let bsf = build_bounded_standard_form(&lp);
    let opts = SolverOptions::default();
    let (dual_outcome, dual_state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(matches!(dual_outcome, BoundedOutcome::Optimal));

    let mut iters = 0usize;
    let (outcome, p2_state) = phase2_primal_bounded(
        &bsf,
        dual_state,
        &bsf.a,
        &bsf.c,
        &opts,
        &mut iters,
        &bsf.upper_bounds,
    );
    match outcome {
        SimplexOutcome::Optimal(obj, _) => {
            assert!(
                (obj - (-6.0)).abs() < 1e-6,
                "expected obj=-6.0 (x0=4,x1=2), got {obj:.6e}"
            );
        }
        other => panic!("expected Optimal, got {other:?}"),
    }
    let sol = extract_solution_bounded(&bsf, &p2_state, &[]);
    assert!(
        (sol[0] - 4.0).abs() < 1e-6 && (sol[1] - 2.0).abs() < 1e-6,
        "expected (x0,x1)=(4,2), got ({:.3e},{:.3e})",
        sol[0],
        sol[1]
    );
    assert!(iters > 0, "phase2 must make at least one iteration");
}

/// (c) No-op proof for `phase2_primal_bounded` (Site 2): with
/// `PRIMAL_ALPHA_SV_DISABLE` forced on, the LU update receives a zero sparse
/// vector (inv_pivot = ∞), corrupting the eta matrix. The corrupt BTRAN in the
/// next iteration produces ∞ → NaN reduced costs → wrong pivot selection →
/// wrong final x_b → wrong objective (-4 instead of -6).
///
/// Sentinel design: if the fix is REVERTED, the hook has no effect and the
/// solve returns the correct obj = -6 → the assertion below FAILS.
#[test]
fn phase2_primal_bounded_single_ftran_noop_proof() {
    let lp = lp_boxed_2x2_degenerate();
    let bsf = build_bounded_standard_form(&lp);
    let opts = SolverOptions::default();
    let (dual_outcome, dual_state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(matches!(dual_outcome, BoundedOutcome::Optimal));

    let _guard = PrimalAlphaSvGuard::disabled();
    let expected_basis = dual_state.basis.clone();
    let expected_x_b = dual_state.x_b.clone();
    let expected_at_upper = dual_state.at_upper.clone();
    let expected_is_basic = dual_state.is_basic.clone();
    let mut iters = 0usize;
    let (outcome, rejected_state) = phase2_primal_bounded(
        &bsf,
        dual_state,
        &bsf.a,
        &bsf.c,
        &opts,
        &mut iters,
        &bsf.upper_bounds,
    );
    assert!(matches!(&outcome, SimplexOutcome::SingularBasis));
    assert_eq!(rejected_state.basis, expected_basis);
    assert_eq!(rejected_state.x_b, expected_x_b);
    assert_eq!(rejected_state.at_upper, expected_at_upper);
    assert_eq!(rejected_state.is_basic, expected_is_basic);
    let obj = match outcome {
        SimplexOutcome::Optimal(o, _) => o,
        // Non-optimal outcomes also demonstrate that the corrupt eta broke the solve.
        _ => return,
    };
    assert!(
        (obj - (-6.0)).abs() > 1e-3,
        "no-op proof FAILED: corrupt (zero) alpha_sv still yields correct obj={obj:.6e}; \
         the from_dense conversion is NOT load-bearing (fix had no effect on this path)"
    );
}

/// (b') Optimality invariant for `bounded_primal_phase1` / `primal_simplex_aug`
///     (Site 3): Phase I on a 2-row Eq LP must drive art_sum to zero.
///
/// LP: x0+x1=4, x0+2*x1=5, 0≤x0≤3, 0≤x1≤∞.
/// Unique solution: x0=3, x1=1. Phase I optimal iff art_sum ≈ 0.
#[test]
fn primal_simplex_aug_single_ftran_reaches_feasible() {
    // Augmented matrix: [x0 x1 art0 art1], 2 rows.
    // art0 for row 0 (x0+x1=4), art1 for row 1 (x0+2x1=5).
    let a_aug = CscMatrix::from_triplets(
        &[0, 1, 0, 1, 0, 1],
        &[0, 0, 1, 1, 2, 3],
        &[1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
        2,
        4,
    )
    .unwrap();
    let n_struct = 2usize;
    let ubs_aug = vec![3.0f64, f64::INFINITY, f64::INFINITY, f64::INFINITY];
    let c_p1 = vec![0.0f64, 0.0, 1.0, 1.0]; // minimize art_sum

    let mut state = BoundedDualState {
        basis: vec![2usize, 3],
        at_upper: vec![false; 4],
        x_b: vec![4.0f64, 5.0],
        is_basic: vec![false, false, true, true],
        iterations: 0,
        price_start: 0,
    };
    let opts = SolverOptions::default();
    let mut iters = 0usize;
    let outcome = bounded_primal_phase1(
        &a_aug, &c_p1, &ubs_aug, n_struct, &mut state, &opts, &mut iters,
    );

    match outcome {
        SimplexOutcome::Optimal(art_sum, _) => {
            assert!(
                art_sum.abs() < 1e-6,
                "Phase I must reach art_sum≈0 (LP feasible); got {art_sum:.6e}"
            );
        }
        other => panic!("expected Phase I Optimal, got {other:?}"),
    }
    assert!(iters > 0, "Phase I must make at least one pivot");
}

/// (c') No-op proof for `primal_simplex_aug` (Site 3): with
/// `PRIMAL_ALPHA_SV_DISABLE` forced on, the corrupt eta causes wrong BTRAN
/// in the next iteration, producing NaN reduced costs. All NaN violations are
/// treated as non-entering, so Phase I exits early with a residual artificial
/// (art_sum > 0 — feasible LP declared infeasible-looking).
///
/// Sentinel design: if the fix is REVERTED, the hook has no effect and Phase I
/// correctly reaches art_sum ≈ 0 → the assertion below FAILS.
#[allow(clippy::single_match)]
#[test]
fn primal_simplex_aug_single_ftran_noop_proof() {
    let a_aug = CscMatrix::from_triplets(
        &[0, 1, 0, 1, 0, 1],
        &[0, 0, 1, 1, 2, 3],
        &[1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
        2,
        4,
    )
    .unwrap();
    let n_struct = 2usize;
    let ubs_aug = vec![3.0f64, f64::INFINITY, f64::INFINITY, f64::INFINITY];
    let c_p1 = vec![0.0f64, 0.0, 1.0, 1.0];

    let mut state = BoundedDualState {
        basis: vec![2usize, 3],
        at_upper: vec![false; 4],
        x_b: vec![4.0f64, 5.0],
        is_basic: vec![false, false, true, true],
        iterations: 0,
        price_start: 0,
    };
    let opts = SolverOptions::default();
    let mut iters = 0usize;
    let expected_basis = state.basis.clone();
    let expected_x_b = state.x_b.clone();
    let expected_at_upper = state.at_upper.clone();
    let expected_is_basic = state.is_basic.clone();

    let _guard = PrimalAlphaSvGuard::disabled();
    let outcome = bounded_primal_phase1(
        &a_aug, &c_p1, &ubs_aug, n_struct, &mut state, &opts, &mut iters,
    );

    assert!(matches!(&outcome, SimplexOutcome::SingularBasis));
    assert_eq!(state.basis, expected_basis);
    assert_eq!(state.x_b, expected_x_b);
    assert_eq!(state.at_upper, expected_at_upper);
    assert_eq!(state.is_basic, expected_is_basic);

    match outcome {
        SimplexOutcome::Optimal(art_sum, _) => {
            assert!(
                art_sum > 1e-6,
                "no-op proof FAILED: corrupt (zero) alpha_sv still reaches art_sum≈0 ({art_sum:.6e}); \
                 the from_dense conversion is NOT load-bearing (fix had no effect on this path)"
            );
        }
        // Any non-Optimal outcome also demonstrates corruption.
        _ => {}
    }
}

// ── anti-degeneracy (Bland) sentinels ────────────────────────────────────

/// RAII guard for the test-only `FORCE_BLAND` hook (restores on unwind).
struct ForceBlandGuard(bool);
impl ForceBlandGuard {
    fn on() -> Self {
        Self(set_primal_force_bland(true))
    }
}
impl Drop for ForceBlandGuard {
    fn drop(&mut self) {
        set_primal_force_bland(self.0);
    }
}

/// Degenerate Eq+UB augmented Phase I instance shared by the Bland sentinels.
///
/// LP: min x0+x1+x2  s.t. x0+x1=1, x1+x2=1, 0≤xi≤1. Unique optimum x=(0,1,0),
/// obj=1; degenerate because a single basic x1 covers both rows (x0,x2 sit at
/// 0). Returns `(a_aug, ubs_aug, n_struct)` with artificials in cols [3,4].
fn degenerate_phase1_aug() -> (CscMatrix, Vec<f64>, usize) {
    // cols: x0,x1,x2,art0,art1.  x1 spans both rows; artificials are identity.
    let a_aug = CscMatrix::from_triplets(
        &[0, 0, 1, 1, 0, 1],
        &[0, 1, 1, 2, 3, 4],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        2,
        5,
    )
    .unwrap();
    let ubs_aug = vec![1.0f64, 1.0, 1.0, f64::INFINITY, f64::INFINITY];
    (a_aug, ubs_aug, 3)
}

fn fresh_phase1_state() -> BoundedDualState {
    BoundedDualState {
        basis: vec![3usize, 4],
        at_upper: vec![false; 5],
        x_b: vec![1.0f64, 1.0],
        is_basic: vec![false, false, false, true, true],
        iterations: 0,
        price_start: 0,
    }
}

/// Run both phases of the bounded primal core on `degenerate_phase1_aug` and
/// return the true objective `c·x` at the optimum.
fn solve_degenerate_via_core(opts: &SolverOptions) -> f64 {
    let (a_aug, mut ubs_aug, n_struct) = degenerate_phase1_aug();
    let c_p1 = vec![0.0f64, 0.0, 0.0, 1.0, 1.0];
    let mut state = fresh_phase1_state();
    let mut iters = 0usize;
    match bounded_primal_phase1(
        &a_aug, &c_p1, &ubs_aug, n_struct, &mut state, opts, &mut iters,
    ) {
        SimplexOutcome::Optimal(art_sum, _) => {
            assert!(art_sum.abs() < 1e-9, "Phase I art_sum {art_sum:.3e} ≠ 0");
        }
        other => panic!("Phase I expected Optimal, got {other:?}"),
    }
    // Pin artificials out for Phase II, then minimise the true objective.
    for col in n_struct..ubs_aug.len() {
        ubs_aug[col] = 0.0;
    }
    let c_p2 = vec![1.0f64, 1.0, 1.0, 0.0, 0.0];
    match bounded_primal_phase2_aug(
        &a_aug, &c_p2, &ubs_aug, n_struct, &mut state, opts, &mut iters,
    ) {
        SimplexOutcome::Optimal(_, _) => {}
        other => panic!("Phase II expected Optimal, got {other:?}"),
    }
    bounded_obj(
        &c_p2,
        &state.basis,
        &state.x_b,
        &state.at_upper,
        &state.is_basic,
        &ubs_aug,
    )
}

/// Forcing Bland from iteration 0 reaches the *same* optimum as Devex on the
/// degenerate LP — anti-cycling must never change the solution. No-op proof:
/// a Bland rule that stepped past a blocking row (or mis-priced) would land
/// on a different objective, breaking the `obj_bland == obj_devex == 1`
/// assertion. Routes through the production core (no presolve short-circuit).
#[test]
fn force_bland_reaches_same_optimum_as_devex() {
    let opts = SolverOptions::default();
    let obj_devex = solve_degenerate_via_core(&opts);
    let obj_bland = {
        let _g = ForceBlandGuard::on();
        solve_degenerate_via_core(&opts)
    };
    assert!(
        (obj_devex - 1.0).abs() < 1e-9,
        "Devex optimum must be 1.0, got {obj_devex:.9}"
    );
    assert!(
        (obj_bland - obj_devex).abs() < 1e-9,
        "Bland changed the optimum: devex={obj_devex:.9} bland={obj_bland:.9}"
    );
}

/// Bland leaving picks the smallest basic-variable index among min-ratio
/// ties — *not* the largest pivot. No-op proof: reverting
/// `select_leaving_bland_bounded` to the largest-pivot rule (==
/// `select_leaving_bounded`) makes the Bland row equal the Harris row, so the
/// `bland_row == 1` / `assert_ne!` checks FAIL.
#[test]
fn bland_leaving_breaks_ties_by_smallest_index() {
    // Two rows tie at ratio 1.0: row 0 has the larger pivot (2.0), row 1 the
    // smaller basic index (3 < 5).
    let alpha = [2.0f64, 1.0];
    let x_b = [2.0f64, 1.0];
    let basis = [5usize, 3];
    let ubs = vec![f64::INFINITY; 6];
    let inf = f64::INFINITY;

    let bland_row =
        match select_leaving_bland_bounded(&alpha, 1.0, &x_b, &basis, &ubs, inf, 2, PIVOT_TOL) {
            BoundedLeave::Pivot { row, .. } => row,
            other => panic!("expected Bland Pivot, got {other:?}"),
        };
    let harris_row = match select_leaving_bounded(
        &alpha, 1.0, &x_b, &basis, &ubs, inf, 2, PIVOT_TOL, 1e-9, None,
    ) {
        BoundedLeave::Pivot { row, .. } => row,
        other => panic!("expected Harris Pivot, got {other:?}"),
    };
    assert_eq!(
        bland_row, 1,
        "Bland must take the smallest-index row (basis 3)"
    );
    assert_eq!(
        harris_row, 0,
        "Harris must take the largest-pivot row (pivot 2.0)"
    );
    assert_ne!(
        bland_row, harris_row,
        "the two rules must diverge on this tie"
    );
}

/// SENTINEL: the Bland leaving-rule tie band must be tight enough to exclude
/// a row that is *not* genuinely tied for the minimum ratio, even though it
/// would fall inside the old (too-loose) `PIVOT_TOL`-sized absolute band.
///
/// Row 0 (basis 10) has the true minimum ratio (1.0). Row 1 (basis 3, a
/// *smaller* basic index) has ratio `1.0 + 5e-9` — outside
/// `BLAND_TIE_REL_TOL` (1e-9 relative) but inside the old `PIVOT_TOL` (1e-8
/// absolute) band. Bland's finite-termination rule requires selecting among
/// rows at the *exact* minimum; admitting row 1 as a false tie and then
/// picking it for its smaller index (the old, reverted behavior) is exactly
/// the defect that let one pk1 (MIPLIB) B&B node relaxation revisit 592
/// distinct bases for ~5,000,000 consecutive degenerate pivots.
///
/// No-op proof: reverting the tie band from `BLAND_TIE_REL_TOL` back to
/// `PIVOT_TOL` makes this test select row 1 (basis 3) instead of row 0 (basis
/// 10), failing the `row == 0` / `step == 1.0` assertions below.
#[test]
fn bland_leaving_tie_band_excludes_non_exact_near_ties() {
    let alpha = [1.0f64, 1.0];
    let x_b = [1.0f64, 1.0 + 5e-9];
    let basis = [10usize, 3];
    let ubs = vec![f64::INFINITY; 11];
    let inf = f64::INFINITY;

    match select_leaving_bland_bounded(&alpha, 1.0, &x_b, &basis, &ubs, inf, 2, PIVOT_TOL) {
        BoundedLeave::Pivot { row, step, .. } => {
            assert_eq!(
                row, 0,
                "must select the true minimizer (basis 10), not the near-tie \
                 row with the smaller index (basis 3): a PIVOT_TOL-sized band \
                 falsely admits the near-tie row"
            );
            assert!(
                (step - 1.0).abs() < 1e-12,
                "step must be the exact minimum ratio (1.0), got {step}"
            );
        }
        other => panic!("expected Pivot, got {other:?}"),
    }
}

/// Bland entering returns the smallest *improving* column index, skipping
/// non-improving columns — never the most-improving. No-op proof: an
/// argmax-violation rule would return column 2 (violation 5 > 1), failing the
/// `Some(0)` / `Some(1)` assertions.
#[test]
fn bland_entering_returns_smallest_improving_index() {
    // 1 row, 3 cols, all coeff 1, zero duals ⇒ rc_j = c_j.
    let a = CscMatrix::from_triplets(&[0, 0, 0], &[0, 1, 2], &[1.0, 1.0, 1.0], 1, 3).unwrap();
    let y = [0.0f64];
    let is_basic = [false, false, false];
    let at_upper = [false, false, false];

    // cols 0 and 2 improving at lb (rc<0), col 2 most-improving.
    let c0 = [-1.0f64, 0.5, -5.0];
    assert_eq!(
        bland_entering(&a, &c0, &is_basic, &at_upper, &y, 3, PIVOT_TOL),
        Some(0),
        "smallest improving index is 0, not the most-improving col 2"
    );

    // col 0 non-improving (rc>0 at lb) ⇒ skip to col 1.
    let c1 = [5.0f64, -1.0, -5.0];
    assert_eq!(
        bland_entering(&a, &c1, &is_basic, &at_upper, &y, 3, PIVOT_TOL),
        Some(1),
        "must skip non-improving col 0 and take col 1"
    );
}

// ── obj_plateau_should_bail sentinels ──────────────────────────────────────
//
// `obj_plateau_should_bail` backs the `primal_simplex_aug` /
// `phase2_primal_bounded` give-up: since it is a pure function of
// (best_obj, current_obj, iters_since_obj_progress, progress_check_interval,
// giveup_trigger), these exercise its no-progress/progress/exact-boundary
// behavior directly without needing to hand-construct an LP that genuinely
// cycles. `progress_check_interval = 1` below reproduces the original
// per-iteration semantics exactly; `obj_plateau_bail_advances_by_check_interval_
// per_sampled_call` separately covers the real (`OBJ_PLATEAU_CHECK_INTERVAL`)
// sampling interval used in production.

/// A frozen objective must trigger the give-up at exactly `giveup_trigger`
/// calls — not before, not after.
///
/// No-op proof: an off-by-one in `obj_plateau_should_bail` (e.g. comparing
/// with `>` instead of `>=`, or incrementing before vs. after the compare)
/// shifts the stop point by one, failing one of the per-iteration asserts.
#[test]
fn obj_plateau_bail_fires_exactly_at_trigger_with_frozen_objective() {
    let mut best_obj = 5.0f64;
    let mut iters_since_obj_progress = 0usize;
    let giveup_trigger = 7usize;
    for i in 1..=giveup_trigger {
        let stop = obj_plateau_should_bail(
            &mut best_obj,
            5.0,
            &mut iters_since_obj_progress,
            1,
            giveup_trigger,
        );
        if i < giveup_trigger {
            assert!(
                !stop,
                "must not stop before reaching the trigger (iter {i})"
            );
        } else {
            assert!(stop, "must stop exactly at the trigger (iter {i})");
        }
    }
}

/// SENTINEL: a repeated, sub-threshold "improvement" must not count as real
/// progress — the give-up must still fire. This is what let a bounded-variable
/// cycle that periodically routes through a `Flip` (a genuine, but often
/// tiny, objective change) dodge an earlier bland-mode/step-gated give-up
/// indefinitely: pk1 (MIPLIB) had two RENS sub-MIP node relaxations each run
/// 872,044 100%-degenerate pivots, interleaved with a flip roughly every 34
/// pivots, before the give-up was changed to this plain objective-plateau
/// check with a deliberately coarse noise floor.
///
/// No-op proof: loosening `OBJ_PLATEAU_PROGRESS_REL_TOL` from `1e-9` to
/// `dual_common::NO_PROGRESS_REL_EPS`-scale (`1e-12`) would let the 1e-9
/// absolute wiggle here (1e-11 relative to `best_obj=100.0`... concretely
/// `1e-9 > 100.0 * 1e-12`) register as genuine progress, resetting the
/// counter every call and never firing — failing the `stopped` assertion.
#[test]
fn obj_plateau_bail_ignores_sub_threshold_noise_and_stops() {
    let mut best_obj = 100.0f64;
    let mut iters_since_obj_progress = 0usize;
    let giveup_trigger = 10usize;
    let mut stopped = false;
    for _ in 0..giveup_trigger {
        // 1e-9 absolute is far below OBJ_PLATEAU_PROGRESS_REL_TOL's
        // threshold at this scale (100.0 * 1e-9 = 1e-7).
        let current_obj = best_obj - 1e-9;
        if obj_plateau_should_bail(
            &mut best_obj,
            current_obj,
            &mut iters_since_obj_progress,
            1,
            giveup_trigger,
        ) {
            stopped = true;
            break;
        }
    }
    assert!(
        stopped,
        "sub-threshold noise must not count as progress; give-up must fire \
         within {giveup_trigger} calls"
    );
}

/// A genuinely improving objective (each step exceeds the noise floor) must
/// never trigger the give-up, however many iterations it takes.
#[test]
fn obj_plateau_bail_never_fires_on_genuine_progress() {
    let mut best_obj = 100.0f64;
    let mut iters_since_obj_progress = 0usize;
    let giveup_trigger = 10usize;
    for i in 1..=1_000usize {
        // 1e-3 absolute per step is far above the 1e-7 noise floor at this scale.
        let current_obj = 100.0 - i as f64 * 1e-3;
        let stop = obj_plateau_should_bail(
            &mut best_obj,
            current_obj,
            &mut iters_since_obj_progress,
            1,
            giveup_trigger,
        );
        assert!(
            !stop,
            "genuine per-iteration progress must never give up (iter {i})"
        );
    }
}

/// SENTINEL (P2-2): a step that clears the noise floor by only a small
/// margin (`OBJ_PLATEAU_PROGRESS_REL_TOL * 1.5`, not orders of magnitude
/// above it) must still count as real progress and never trigger the
/// give-up, however many such steps it takes. This is the boundary case
/// `obj_plateau_bail_never_fires_on_genuine_progress` (1e-3 absolute, ~1e4x
/// the floor) doesn't exercise: a genuinely-but-barely-converging solve
/// sitting just above the threshold, not comfortably above it.
///
/// No-op proof: an off-by-direction error in the improvement comparison
/// (e.g. `>=` treated as `>` combined with floating-point rounding at a
/// 1.5x margin, or a regression that widens the effective floor toward this
/// margin) would eventually misclassify one of these many near-boundary
/// steps as non-progress, incrementing the never-reset counter until it
/// crosses `giveup_trigger` — failing the `!stop` assertion.
#[test]
fn obj_plateau_bail_never_fires_when_each_step_is_just_above_noise_floor() {
    let mut best_obj = 1.0e6_f64;
    let mut iters_since_obj_progress = 0usize;
    let giveup_trigger = 5_000usize;
    // Fixed margin, deliberately independent of the live
    // `OBJ_PLATEAU_PROGRESS_REL_TOL` constant (computing it as
    // `OBJ_PLATEAU_PROGRESS_REL_TOL * 1.5` would make this test tautological
    // — it would always land 1.5x above whatever the constant currently is,
    // unable to fail if the constant itself regressed). `1.5e-9` is 1.5x the
    // *documented* threshold (1e-9) relative to the starting `best_obj`
    // scale (1e6); `best_obj` drifts by at most ~150 absolute over all
    // 100_000 steps below (0.015% of 1e6), far too little to change which
    // side of the (recomputed-per-call) threshold this fixed margin falls
    // on.
    let margin = 1.0e6_f64 * 1.5e-9;
    for i in 1..=100_000usize {
        let current_obj = best_obj - margin;
        let stop = obj_plateau_should_bail(
            &mut best_obj,
            current_obj,
            &mut iters_since_obj_progress,
            1,
            giveup_trigger,
        );
        assert!(
            !stop,
            "a step just above the documented noise floor (1.5x the 1e-9 \
             OBJ_PLATEAU_PROGRESS_REL_TOL) must count as genuine progress \
             and never give up (iter {i})"
        );
    }
}

/// SENTINEL: the give-up counter must advance by `OBJ_PLATEAU_CHECK_INTERVAL` per
/// no-progress call — matching how the real loops only sample the objective
/// every `OBJ_PLATEAU_CHECK_INTERVAL` iterations, not every iteration (see its
/// doc comment: computing `bounded_obj` on every iteration purely to feed
/// this rarely-firing backstop measured as a 2-10% wall-clock regression on
/// MIPLIB problems that never come close to giving up). With
/// `giveup_trigger = 3 * OBJ_PLATEAU_CHECK_INTERVAL`, a frozen objective must
/// trigger on exactly the 3rd sampled call.
///
/// No-op proof: reverting `obj_plateau_should_bail`'s no-progress branch to
/// `iters_since_obj_progress.saturating_add(1)` (ignoring
/// `progress_check_interval`) would need `3 * OBJ_PLATEAU_CHECK_INTERVAL` calls to
/// reach the same trigger; this test only ever calls it 3 times, so it would
/// finish without ever stopping — failing the `stopped` assertion.
#[test]
fn obj_plateau_bail_advances_by_check_interval_per_sampled_call() {
    let mut best_obj = 5.0f64;
    let mut iters_since_obj_progress = 0usize;
    let giveup_trigger = 3 * OBJ_PLATEAU_CHECK_INTERVAL;
    let mut stopped = false;
    for i in 1..=3usize {
        let stop = obj_plateau_should_bail(
            &mut best_obj,
            5.0,
            &mut iters_since_obj_progress,
            OBJ_PLATEAU_CHECK_INTERVAL,
            giveup_trigger,
        );
        if i < 3 {
            assert!(
                !stop,
                "must not stop before 3 sampled no-progress calls (iter {i})"
            );
        } else {
            stopped = stop;
        }
    }
    assert!(
        stopped,
        "must stop on exactly the 3rd sampled call when \
         giveup_trigger == 3 * OBJ_PLATEAU_CHECK_INTERVAL"
    );
}

// ── partial pricing sentinels ────────────────────────────────────────────

/// Override `PARTIAL_PRICE_CHUNK` for the lifetime of the guard. Restores the
/// production constant (override = 0) on drop, even across a panic unwind.
struct PartialPriceChunkGuard(usize);
impl PartialPriceChunkGuard {
    fn set(chunk: usize) -> Self {
        Self(set_partial_price_chunk_override(chunk))
    }
}
impl Drop for PartialPriceChunkGuard {
    fn drop(&mut self) {
        set_partial_price_chunk_override(self.0);
    }
}

/// Engage the broken single-window mode (declares Optimal after one window
/// without the full sweep). Restores the correct behaviour on drop.
struct PartialPriceSingleWindowGuard(bool);
impl PartialPriceSingleWindowGuard {
    fn enabled() -> Self {
        Self(set_partial_price_single_window(true))
    }
}
impl Drop for PartialPriceSingleWindowGuard {
    fn drop(&mut self) {
        set_partial_price_single_window(self.0);
    }
}

/// Window override that forces a single full-sweep window on any LP in this
/// file (`≥ n_price`, clamped by `partial_price_chunk`).
const FULL_PRICE: usize = 1_000_000;

/// Boxed LP whose unique optimum places `x1` at its UPPER bound, so Phase 2
/// must execute a primal bound-flip (`BoundedLeave::Flip`).
/// min −2x0 − 3x1 ; x0 + x1 ≤ 5 ; 0 ≤ x0 ≤ 2, 0 ≤ x1 ≤ 4.
/// Optimum: x0 = 1, x1 = 4, obj = −14.
fn lp2_boxed_flip() -> LpProblem {
    let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
    LpProblem::new_general(
        vec![-2.0, -3.0],
        a,
        vec![5.0],
        vec![ConstraintType::Le],
        vec![(0.0, 2.0), (0.0, 4.0)],
        None,
    )
    .unwrap()
}

/// Run `lp`'s Phase 2 from its bounded-dual terminal state with the given
/// partial-pricing chunk override. Returns the objective recomputed from the
/// recovered solution against `lp.c` (independent of the solver's reported
/// obj), the iteration count, and the Phase-2 primal bound-flip count.
fn solve_phase2_obj(lp: &LpProblem, chunk: usize) -> (f64, usize, u64) {
    let bsf = build_bounded_standard_form(lp);
    let opts = SolverOptions::default();
    let (dual_outcome, dual_state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(matches!(dual_outcome, BoundedOutcome::Optimal));
    let _chunk = PartialPriceChunkGuard::set(chunk);
    reset_bfrt_flip_invocations();
    let mut iters = 0usize;
    let (outcome, state) = phase2_primal_bounded(
        &bsf,
        dual_state,
        &bsf.a,
        &bsf.c,
        &opts,
        &mut iters,
        &bsf.upper_bounds,
    );
    let flips = bfrt_flip_invocations();
    assert!(
        matches!(outcome, SimplexOutcome::Optimal(..)),
        "phase2 not Optimal: {outcome:?}"
    );
    let sol = extract_solution_bounded(&bsf, &state, &[]);
    let obj: f64 = lp.c.iter().zip(sol.iter()).map(|(c, x)| c * x).sum();
    (obj, iters, flips)
}

/// **Same-obj sentinel + BFRT-flip preservation.** Partial pricing (1-column
/// windows) and full pricing must reach the SAME externally-known optimum on
/// boxed/degenerate LPs, and any fixture whose full-pricing solve executes a
/// primal bound-flip must still flip under partial pricing (the flip path is
/// not dropped by windowing the entering scan). Breaking partial pricing into
/// a single-window false-optimal (or dropping flips) diverges the objective.
#[test]
fn partial_pricing_phase2_matches_full_and_preserves_flips() {
    let cases: [(LpProblem, f64); 2] =
        [(lp_boxed_2x2_degenerate(), -6.0), (lp2_boxed_flip(), -14.0)];
    let mut any_flip = false;
    for (lp, known) in &cases {
        let (obj_full, _, flips_full) = solve_phase2_obj(lp, FULL_PRICE);
        let (obj_partial, _, flips_partial) = solve_phase2_obj(lp, 1);
        assert!(
            (obj_full - known).abs() < 1e-6,
            "full pricing obj {obj_full:.6e} != known {known:.6e}"
        );
        assert!(
            (obj_partial - known).abs() < 1e-6,
            "partial pricing obj {obj_partial:.6e} != known {known:.6e}"
        );
        assert!(
            (obj_partial - obj_full).abs() < 1e-9,
            "partial {obj_partial:.6e} != full {obj_full:.6e}"
        );
        if flips_full > 0 {
            assert!(
                flips_partial > 0,
                "primal bound-flip dropped under partial pricing \
                 (full flips={flips_full}, partial flips={flips_partial})"
            );
            any_flip = true;
        }
    }
    assert!(
        any_flip,
        "no fixture exercised a primal bound-flip — flip coverage is vacuous"
    );
}

/// **False-optimal no-op proof (the most important sentinel).** Optimality
/// must be declared ONLY after a full `n_price` sweep finds no improving
/// column. At the cold Phase-2 vertex of this LP the first column (x0) is
/// non-improving while x1 is improving and at_ub at the optimum. With
/// 1-column windows starting at `price_start = 0`, the full-sweep (correct)
/// run skips the empty first window and prices x1, reaching the true optimum
/// −6; the single-window (broken) run prices only the first window, finds
/// nothing, and WRONGLY declares Optimal at the cold objective 0.
///
/// The broken obj must differ from the known optimum; if the full-sweep
/// requirement were removed, the correct run would also miss −6 and its
/// assertion would fail.
#[test]
fn partial_pricing_false_optimal_requires_full_sweep_noop_proof() {
    const KNOWN: f64 = -6.0;
    let lp = LpProblem::new_general(
        vec![1.0, -2.0],
        CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap(),
        vec![4.0],
        vec![ConstraintType::Le],
        vec![(0.0, 3.0), (0.0, 3.0)],
        None,
    )
    .unwrap();

    let solve = |single_window: bool| -> f64 {
        let bsf = build_bounded_standard_form(&lp);
        let opts = SolverOptions::default();
        let (_d, dual_state) =
            solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
        let _chunk = PartialPriceChunkGuard::set(1);
        let _sw = single_window.then(PartialPriceSingleWindowGuard::enabled);
        let mut iters = 0usize;
        let (out, state) = phase2_primal_bounded(
            &bsf,
            dual_state,
            &bsf.a,
            &bsf.c,
            &opts,
            &mut iters,
            &bsf.upper_bounds,
        );
        assert!(
            matches!(out, SimplexOutcome::Optimal(..)),
            "expected Optimal, got {out:?}"
        );
        let sol = extract_solution_bounded(&bsf, &state, &[]);
        lp.c.iter().zip(sol.iter()).map(|(c, x)| c * x).sum()
    };

    let correct = solve(false);
    let broken = solve(true);
    assert!(
        (correct - KNOWN).abs() < 1e-6,
        "full-sweep partial pricing must reach {KNOWN}, got {correct:.6e}"
    );
    assert!(
        (broken - KNOWN).abs() > 1e-3,
        "no-op proof FAILED: single-window (no full sweep) still reached the \
         optimum (got {broken:.6e}); the full-sweep optimality requirement is \
         not load-bearing — a false-optimal would slip through"
    );
}

/// **Pricing-scan reduction (effectiveness, with no-op anchor).** Full
/// pricing reduced-cost-prices every column every iteration (exactly
/// `iters * n_price`). Partial pricing must price strictly fewer — it stops
/// each non-final iteration at the first improving window. The full-pricing
/// `== iters*n_price` equality is the no-op anchor: if windowing were
/// disabled, the partial run would hit the same product and the strict-`<`
/// assertion would fail.
#[test]
fn partial_pricing_reduces_per_iteration_scan() {
    let lp = lp_boxed_2x2_degenerate();
    let bsf = build_bounded_standard_form(&lp);
    let n_price = bsf.n_total;
    let opts = SolverOptions::default();

    let run = |chunk: usize| -> (u64, usize) {
        let (_d, dual_state) =
            solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
        let _g = PartialPriceChunkGuard::set(chunk);
        reset_partial_price_cols_scanned();
        let mut iters = 0usize;
        let (out, _s) = phase2_primal_bounded(
            &bsf,
            dual_state,
            &bsf.a,
            &bsf.c,
            &opts,
            &mut iters,
            &bsf.upper_bounds,
        );
        assert!(matches!(out, SimplexOutcome::Optimal(..)));
        (partial_price_cols_scanned(), iters)
    };

    let (scanned_partial, iters_partial) = run(1);
    let (scanned_full, iters_full) = run(FULL_PRICE);

    assert_eq!(
        scanned_full,
        (iters_full * n_price) as u64,
        "full pricing must price all {n_price} cols on each of {iters_full} iters"
    );
    assert!(
        scanned_partial < (iters_partial * n_price) as u64,
        "partial pricing scanned {scanned_partial} cols over {iters_partial} iters \
         (≥ full {iters_partial}*{n_price}); windowing is not active"
    );
}

/// Partial pricing must also preserve correctness on the augmented Phase I
/// core (`primal_simplex_aug`). Eq LP x0+x1=4, x0+2x1=5, 0≤x0≤3, x1≥0;
/// Phase I must drive the artificial sum to zero under both full and
/// partial pricing.
#[test]
fn partial_pricing_aug_phase1_matches_full() {
    let a_aug = CscMatrix::from_triplets(
        &[0, 1, 0, 1, 0, 1],
        &[0, 0, 1, 1, 2, 3],
        &[1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
        2,
        4,
    )
    .unwrap();
    let n_struct = 2usize;
    let ubs_aug = vec![3.0f64, f64::INFINITY, f64::INFINITY, f64::INFINITY];
    let c_p1 = vec![0.0f64, 0.0, 1.0, 1.0];
    let opts = SolverOptions::default();

    let build_state = || BoundedDualState {
        basis: vec![2usize, 3],
        at_upper: vec![false; 4],
        x_b: vec![4.0f64, 5.0],
        is_basic: vec![false, false, true, true],
        iterations: 0,
        price_start: 0,
    };

    let run = |chunk: usize| -> f64 {
        let _g = PartialPriceChunkGuard::set(chunk);
        let mut state = build_state();
        let mut iters = 0usize;
        match bounded_primal_phase1(
            &a_aug, &c_p1, &ubs_aug, n_struct, &mut state, &opts, &mut iters,
        ) {
            SimplexOutcome::Optimal(art_sum, _) => art_sum,
            other => panic!("expected Phase I Optimal, got {other:?}"),
        }
    };

    let art_full = run(FULL_PRICE);
    let art_partial = run(1);
    assert!(art_full.abs() < 1e-6, "full Phase I art_sum {art_full:.6e}");
    assert!(
        art_partial.abs() < 1e-6,
        "partial Phase I art_sum {art_partial:.6e} — partial pricing broke Phase I feasibility"
    );
}

// ── anti-degeneracy: phase2_primal_bounded Bland sentinels ───────────────────

/// Bland mode in `phase2_primal_bounded` must reach the *same* optimum as the
/// default Devex pricing on the existing Le-only fixtures. No-op proof: a Bland
/// implementation that mispriced or stepped past a blocking row would land on a
/// different objective value, failing the equality assertion.
#[test]
fn phase2_primal_bland_matches_devex() {
    let cases: [(LpProblem, f64); 2] =
        [(lp_boxed_2x2_degenerate(), -6.0), (lp2_boxed_flip(), -14.0)];
    for (lp, known) in &cases {
        let (obj_devex, _, _) = solve_phase2_obj(lp, FULL_PRICE);
        let (obj_bland, _, _) = {
            let _g = ForceBlandGuard::on();
            solve_phase2_obj(lp, FULL_PRICE)
        };
        assert!(
            (obj_devex - known).abs() < 1e-9,
            "Devex optimum {obj_devex:.9} ≠ known {known}"
        );
        assert!(
            (obj_bland - obj_devex).abs() < 1e-9,
            "Bland changed phase2_primal_bounded optimum: devex={obj_devex:.9} bland={obj_bland:.9}"
        );
    }
}

/// Highly degenerate Le-only LP that exercises `phase2_primal_bounded` with
/// many degenerate pivots. All variables share a tight total-capacity constraint,
/// creating near-zero slacks and extensive degeneracy in Phase 2.
///
/// With Bland anti-cycling, Phase 2 must converge to the known optimum.
/// The LP structure (unit-cost min with tight box + linking constraints)
/// forces the solver through the degenerate region of the feasible polytope.
#[test]
fn phase2_primal_degenerate_lp_converges() {
    // n vars, n+1 Le constraints. Row j: x_j <= cap_j. Row n: sum(x_j) <= S.
    // Optimum: each x_j = cap_j, obj = -sum(cap_j). All n+1 constraints
    // active at the optimum -> degenerate vertex.
    let n = 50;
    let m = n + 1;

    let mut trip_rows: Vec<usize> = Vec::new();
    let mut trip_cols: Vec<usize> = Vec::new();
    let mut trip_vals: Vec<f64> = Vec::new();
    let mut b = Vec::with_capacity(m);
    let mut c = Vec::with_capacity(n);

    let mut sum_cap = 0.0f64;
    for j in 0..n {
        // Row j: x_j <= cap_j
        let cap_j = 1.0 + 0.01 * (j as f64);
        trip_rows.push(j);
        trip_cols.push(j);
        trip_vals.push(1.0);
        b.push(cap_j);
        sum_cap += cap_j;

        // Linking row (n): sum(x_j) <= sum(cap_j)
        trip_rows.push(n);
        trip_cols.push(j);
        trip_vals.push(1.0);

        c.push(-1.0);
    }
    b.push(sum_cap);

    let a = CscMatrix::from_triplets(&trip_rows, &trip_cols, &trip_vals, m, n).unwrap();
    let ctypes = vec![ConstraintType::Le; m];
    let bounds: Vec<(f64, f64)> = (0..n).map(|j| (0.0, 1.0 + 0.01 * (j as f64))).collect();
    let lp = LpProblem::new_general(c.clone(), a, b, ctypes, bounds, None).unwrap();

    let bsf = build_bounded_standard_form(&lp);
    let opts = SolverOptions::default();
    let (dual_outcome, dual_state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(
        matches!(dual_outcome, BoundedOutcome::Optimal),
        "dual phase must complete: {dual_outcome:?}"
    );
    let mut iters = 0usize;
    let (outcome, state) = phase2_primal_bounded(
        &bsf,
        dual_state,
        &bsf.a,
        &bsf.c,
        &opts,
        &mut iters,
        &bsf.upper_bounds,
    );
    assert!(
        matches!(outcome, SimplexOutcome::Optimal(..)),
        "degenerate Phase 2 must reach Optimal: {outcome:?} (iters={iters})"
    );

    let sol = extract_solution_bounded(&bsf, &state, &[]);
    let obj: f64 = lp.c.iter().zip(sol.iter()).map(|(&ci, &xi)| ci * xi).sum();
    assert!(
        (obj - (-sum_cap)).abs() < 1e-6,
        "degenerate LP obj {obj:.9e} ≠ expected {:.9e}",
        -sum_cap
    );
}

/// 重複因子化スキップ (issue 140) の両側 sentinel。
///
/// 終端 mint を test-window から直接駆動する:
/// * eta 空 (cold 基底のまま): `iterate` が構築済みの fresh 因子分解を
///   再利用しなければならず、mint 内の LU 再因子分解は 0 回。ガードの
///   skip 文を revert すると refactor == 1 で落ちる。
/// * eta 非空 (pivot を 1 回 `update` でコミット済み): reverify 1 回に
///   つき再因子分解ちょうど 1 回。ガードを「常に skip」へ悪用すると
///   refactor == 0 で落ちる。eta を手で積むのは、production 経路が
///   mint 時点で eta 非空になれないため (issue 139 実測: priced loop が
///   全 corpus で 0 pivot)。fresh 再計算が bound 違反なら outcome は
///   Timeout になるが、refactor/reverify の対応関係は変わらない。
#[test]
fn bounded_mint_refactor_guard_both_sides() {
    let fx = fixture_one_row_two_boxed();
    let bsf = build_bounded_standard_form(&fx.problem);
    let opts = SolverOptions::default();

    // -- eta 空: mint は既存因子分解を再利用する --
    reset_lp_bounded_dual_work_counters();
    let mut state = BoundedDualState::cold(&bsf, &bsf.b);
    let mut bm = LuBasis::new_timed(&bsf.a, &state.basis, opts.max_etas, None).unwrap();
    let outcome = iterate::mint_bounded_optimal_for_test(
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &bsf.upper_bounds,
        &mut state,
        &mut bm,
        &opts,
    );
    let s = lp_bounded_dual_work_snapshot();
    assert!(
        matches!(outcome, BoundedOutcome::Optimal),
        "cold slack basis is fresh-feasible; mint must mint Optimal, got {outcome:?}"
    );
    assert_eq!(
        s.ftran_reverify_calls, 1,
        "one mint → one fresh FTRAN (s{s:?})"
    );
    assert_eq!(
        s.reverify_refactor_calls, 0,
        "eta 空の mint は再因子分解してはならない (s{s:?})"
    );

    // -- eta 非空: 再因子分解は走る --
    reset_lp_bounded_dual_work_counters();
    let (col_rows, col_vals) = bsf.a.column(0);
    let mut alpha_sv = SparseVec::from_raw_parts(col_rows.to_vec(), col_vals.to_vec(), bsf.m);
    bm.ftran(&mut alpha_sv);
    bm.update(0, 0, &alpha_sv).expect("hand pivot must commit");
    assert_eq!(bm.eta_count(), 1, "eta must be non-empty at the mint");
    state.basis[0] = 0;
    state.is_basic[0] = true;
    state.is_basic[fx.problem.num_vars] = false;
    state.x_b[0] = 0.0;
    let outcome = iterate::mint_bounded_optimal_for_test(
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &bsf.upper_bounds,
        &mut state,
        &mut bm,
        &opts,
    );
    let s = lp_bounded_dual_work_snapshot();
    assert!(
        matches!(
            outcome,
            BoundedOutcome::Optimal | BoundedOutcome::Timeout(..)
        ),
        "synthetic basis must mint Optimal or honest Timeout, got {outcome:?}"
    );
    assert!(s.ftran_reverify_calls >= 1, "mint ran once (s{s:?})");
    assert_eq!(
        s.reverify_refactor_calls, s.ftran_reverify_calls,
        "eta 非空なら reverify ごとに再因子分解 1 回 (s{s:?})"
    );
    assert!(
        s.reverify_refactor_calls >= 1,
        "eta 非空の mint は必ず再因子分解する (s{s:?})"
    );
}

// ── issue 149 replacements for removed priced-loop sentinels ───────────────

/// 期限切れ deadline は検証パス本体 (iterations 加算) に戻る前 Early-exit し、
/// `Timeout(bounded_obj)` を返す。削除前の同名セマンティクス
/// (`dse_expired_deadline_returns_timeout_before_gamma_init` の surviving
/// assertion: Timeout obj == bounded_obj、iterations == 0) を、DSE gamma init
/// 除去後の現機構 (早期 deadline ガード) に対してそのまま表現し直す。
/// live deadline では Optimal (no-op proof)。
/// sentinel: deadline 期限切れの早期終了 (Timeout・iterations==0) — 早期
/// deadline ガードを外すと検証パスが走り iterations/obj の assert が fail。
#[test]
fn expired_deadline_early_exits_before_verification_with_bounded_obj() {
    let fx = fixture_one_row_two_boxed();
    let bsf = build_bounded_standard_form(&fx.problem);
    const EPS: f64 = 1e-10;

    // ── production run (live deadline) must NOT be Timeout ──────────────
    let opts_live = SolverOptions {
        deadline: Some(std::time::Instant::now() + std::time::Duration::from_millis(500)),
        ..SolverOptions::default()
    };
    let (live_outcome, _) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts_live, &bsf.upper_bounds);
    match live_outcome {
        BoundedOutcome::Optimal => {}
        other => panic!("no-op proof: expected Optimal with live deadline, got {other:?}"),
    }

    // ── sentinel (expired deadline) must return Timeout immediately ─────
    let expired = std::time::Instant::now() - std::time::Duration::from_millis(1);
    let opts_expired = SolverOptions {
        deadline: Some(expired),
        ..SolverOptions::default()
    };
    let (outcome, state_out) = solve_bounded_dual(
        &bsf,
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &opts_expired,
        &bsf.upper_bounds,
    );
    match outcome {
        BoundedOutcome::Timeout(obj) => {
            let exp = bounded_obj(
                &bsf.c,
                &state_out.basis,
                &state_out.x_b,
                &state_out.at_upper,
                &state_out.is_basic,
                &bsf.upper_bounds,
            );
            assert!(
                (obj - exp).abs() < EPS,
                "Timeout obj={obj:.6e} ≠ bounded_obj={exp:.6e}; delta={:.3e}",
                (obj - exp).abs()
            );
            assert_eq!(
                state_out.iterations, 0,
                "expected 0 iterations (early-exit before the verification pass), got {}",
                state_out.iterations
            );
        }
        other => panic!("expected Timeout with expired deadline, got {other:?}"),
    }
}

/// `SolverOptions::max_iters` の per-solve cap は検証パスでも強制される
/// (cap 照会 `loop_stop_timeout` を削除すると cap 実行が Optimal になり
/// 落ちる sentinel)。削除前の `iterate_honours_max_iters_cap` は合成 lb 注入
// で priced ループを回すテストだったが、priced ループ自体が削除されたため、
/// 到達する検証パス側の同じ契約 (iterations 加算 → cap 照会 → Timeout) を
/// 独立に検証する。
/// sentinel: 検証パスの max_iters cap 遵守 (cap 地点で厳密 Timeout) — cap 照会
/// を外すと検証が完走し Timeout が返らず fail。
#[test]
fn verify_pass_honours_max_iters_cap() {
    let fx = fixture_one_row_two_boxed();
    let bsf = build_bounded_standard_form(&fx.problem);

    // Premise (no-op proof): uncapped, the same cold state mints Optimal.
    let (base_outcome, base_state) = solve_bounded_dual(
        &bsf,
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &SolverOptions::default(),
        &bsf.upper_bounds,
    );
    assert!(
        matches!(base_outcome, BoundedOutcome::Optimal),
        "test premise: uncapped cold verification must mint Optimal, got {base_outcome:?}"
    );
    assert_eq!(
        base_state.iterations, 1,
        "premise: the pass counts as one iteration"
    );

    // Capped at 1: the cap check (iterations 1 >= 1) must stop the pass
    // BEFORE the mint, reporting Timeout per `BoundedOutcome::Timeout`'s doc.
    let capped_opts = SolverOptions {
        max_iters: Some(1),
        ..SolverOptions::default()
    };
    let (capped_outcome, capped_state) = solve_bounded_dual(
        &bsf,
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &capped_opts,
        &bsf.upper_bounds,
    );
    assert!(
        matches!(capped_outcome, BoundedOutcome::Timeout(_)),
        "an iteration-cap stop must report Timeout (deadline-or-cap), got {capped_outcome:?}",
    );
    assert_eq!(
        capped_state.iterations, 1,
        "cap must trigger exactly at the capped iteration count"
    );
}

/// Sentinel (再構成): `partial_price_entering` の RC window は deadline
/// チェックを列ごとではなく `DEADLINE_CHECK_INTERVAL` chunk ごとに発行する。
/// 削除された `compute_reduced_costs_into_timed` 版センチネル
/// (`rc_timed_deadline_checks_are_chunked_not_per_column`) が測っていた
/// chunk 戦略は `compute_reduced_costs_window` 経由で有界 primal cores の
/// pricing で依然到達するため、到達する呼び出し口 (partial pricing sweep)
/// から同じ契約を検証する。per-column へ revert すると checks == n となり
/// fail (no-op FAIL)。
/// sentinel: RC window の deadline 照会チャンク化 (checks ≪ n) — per-column
/// 照会へ戻すと checks == n で fail。
#[test]
fn rc_window_deadline_checks_are_chunked_not_per_column() {
    let n_synthetic = DEADLINE_CHECK_INTERVAL * 4 + 100;
    let m = 3usize;

    // Unit columns only: column j has its single 1.0 at row j % m.
    let mut rows_t: Vec<usize> = Vec::new();
    let mut cols_t: Vec<usize> = Vec::new();
    let mut vals_t: Vec<f64> = Vec::new();
    for j in 0..n_synthetic {
        rows_t.push(j % m);
        cols_t.push(j);
        vals_t.push(1.0);
    }
    let a = CscMatrix::from_triplets(&rows_t, &cols_t, &vals_t, m, n_synthetic).unwrap();
    let c: Vec<f64> = (0..n_synthetic).map(|j| j as f64).collect();
    let is_basic: Vec<bool> = (0..n_synthetic).map(|j| j < m).collect();
    let mut rc_out = vec![0.0f64; n_synthetic];
    // The priced cores pass precomputed duals `y`; for the unit-row layout
    // the reference dual vector is `c` on the first m columns, which is what
    // the cores hand to `compute_reduced_costs_window`.
    let y: Vec<f64> = (0..m).map(|i| c[i]).collect();

    let before = RC_DEADLINE_CHECK_COUNT.with(|v| v.get());
    let _chunk_guard = PartialPriceChunkGuard::set(n_synthetic);
    let deadline_far = Some(std::time::Instant::now() + std::time::Duration::from_secs(60));
    let outcome = partial_price_entering(
        &a,
        &c,
        &is_basic,
        &y,
        &mut rc_out,
        n_synthetic,
        0,
        &SolverOptions {
            deadline: deadline_far,
            ..Default::default()
        },
        |_j, _rc| Option::<f64>::None,
    );
    assert!(
        matches!(outcome, PartialPrice::Optimal { .. }),
        "no improving column configured; full sweep must end Optimal"
    );

    let after = RC_DEADLINE_CHECK_COUNT.with(|v| v.get());
    let checks = after - before;
    let max_expected = n_synthetic.div_ceil(DEADLINE_CHECK_INTERVAL);
    assert!(
        checks <= max_expected,
        "chunked RC loop issued {checks} deadline checks for n={n_synthetic}, \
         expected ≤ {max_expected} (= ceil(n/INTERVAL)). \
         Reverting to per-column checks would make this > {max_expected}."
    );
    assert!(
        checks < n_synthetic,
        "must issue far fewer deadline checks than columns: \
         {checks} checks for {n_synthetic} columns. Per-column regression detected."
    );

    // Correctness: the chunked window must produce the same reduced costs
    // as the reference scalar computation rc[j] = c[j] − yᵀa_j.
    for j in m..n_synthetic {
        let expected = c[j] - y[j % m];
        assert!(
            (rc_out[j] - expected).abs() < 1e-10,
            "rc[{j}] = {} expected {expected} (correctness check)",
            rc_out[j]
        );
    }
}

/// Issue 150 revert-then-fail sentinel (bounded mint):
/// 1) 過去の deadline 超過失敗 -> 回復 -> eta 非空 -> bounded mint が偽 Timeout にならないこと。
/// 2) 過去の特異失敗 -> 基底回復 -> eta 非空 -> bounded mint が偽 SingularBasis にならないこと。
/// 3) 真の expired deadline / cancel_flag は確実に Timeout を返すこと。
#[test]
fn issue150_bounded_mint_fail_recover_update_and_true_stop_contract() {
    use crate::basis::RefactorFailureReason;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    // Simple feasible bounded LP: min -x0 s.t. x0 <= 1, 0 <= x0 <= 2.
    // Standard form: x0 + s0 = 1, ubs = [2.0, inf]. Basis [0] gives x0 = 1.0 in [0, 2].
    let lp = LpProblem::new_general(
        vec![-1.0],
        CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap(),
        vec![1.0],
        vec![ConstraintType::Le],
        vec![(0.0, 2.0)],
        None,
    )
    .unwrap();
    let bsf = build_bounded_standard_form(&lp);
    let opts = SolverOptions::default();

    // 1) Past deadline failure -> recovery -> hand pivot (eta == 1) -> mint MUST return Optimal
    // (old sticky refactor_failed would emit false Timeout here).
    let mut state = BoundedDualState::cold(&bsf, &bsf.b);
    let mut bm = LuBasis::new_timed(&bsf.a, &state.basis, opts.max_etas, None).unwrap();
    let past = Instant::now() - Duration::from_secs(1);
    assert_eq!(
        bm.force_refactor_timed(&bsf.a, &state.basis, Some(past)),
        Err(RefactorFailureReason::DeadlineExceeded)
    );
    assert!(bm.ever_refactor_failed());
    bm.force_refactor_timed(&bsf.a, &state.basis, None).unwrap();

    let (col_rows, col_vals) = bsf.a.column(0);
    let mut alpha_sv = SparseVec::from_raw_parts(col_rows.to_vec(), col_vals.to_vec(), bsf.m);
    bm.ftran(&mut alpha_sv);
    bm.update(0, 0, &alpha_sv).unwrap();
    assert_eq!(bm.eta_count(), 1);
    state.basis[0] = 0;
    state.is_basic[0] = true;
    state.is_basic[1] = false;
    state.x_b[0] = 1.0;

    let outcome = iterate::mint_bounded_optimal_for_test(
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &bsf.upper_bounds,
        &mut state,
        &mut bm,
        &opts,
    );
    assert!(
        matches!(outcome, BoundedOutcome::Optimal),
        "recovered valid basis with non-empty eta must mint Optimal (not false Timeout); got {outcome:?}"
    );
    assert!(
        (state.x_b[0] - 1.0).abs() < 1e-9,
        "fresh certificate x0=1.0; got {:?}",
        state.x_b
    );
    assert!(bm.is_fresh_factor_for(&state.basis));
    assert!(bm.ever_refactor_failed());

    // 2) True expired deadline at eta non-empty mint must return Timeout.
    let mut state_dl = BoundedDualState::cold(&bsf, &bsf.b);
    let mut bm_dl = LuBasis::new_timed(&bsf.a, &state_dl.basis, opts.max_etas, None).unwrap();
    let mut alpha_sv2 = SparseVec::from_raw_parts(col_rows.to_vec(), col_vals.to_vec(), bsf.m);
    bm_dl.ftran(&mut alpha_sv2);
    bm_dl.update(0, 0, &alpha_sv2).unwrap();
    state_dl.basis[0] = 0;
    state_dl.is_basic[0] = true;
    state_dl.is_basic[1] = false;
    let expired_opts = SolverOptions {
        deadline: Some(Instant::now() - Duration::from_secs(1)),
        ..SolverOptions::default()
    };
    let out_dl = iterate::mint_bounded_optimal_for_test(
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &bsf.upper_bounds,
        &mut state_dl,
        &mut bm_dl,
        &expired_opts,
    );
    assert!(
        matches!(out_dl, BoundedOutcome::Timeout(_)),
        "true expired deadline must yield Timeout; got {out_dl:?}"
    );

    // 3) Preset cancel_flag=true must return Timeout even when eta == 0.
    let mut state_c = BoundedDualState::cold(&bsf, &bsf.b);
    let mut bm_c = LuBasis::new_timed(&bsf.a, &state_c.basis, opts.max_etas, None).unwrap();
    let cancel_opts = SolverOptions {
        cancel_flag: Some(Arc::new(AtomicBool::new(true))),
        ..SolverOptions::default()
    };
    let out_c = iterate::mint_bounded_optimal_for_test(
        &bsf.a,
        &bsf.b,
        &bsf.c,
        &bsf.upper_bounds,
        &mut state_c,
        &mut bm_c,
        &cancel_opts,
    );
    assert!(
        matches!(out_c, BoundedOutcome::Timeout(_)),
        "preset cancel_flag must yield Timeout; got {out_c:?}"
    );
}

// ── Issue 157: threshold-boundary & warm-start soundness regressions ─────────

fn make_ge_active_fixture_157(b_val: f64) -> LpProblem {
    // min -x0 - 2 x1  s.t. x0 - x1 >= b_val, x0 + 2 x1 <= 4, 0 <= x0,x1 <= 3
    let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, -1.0, 1.0, 2.0], 2, 2)
        .unwrap();
    LpProblem::new_general(
        vec![-1.0, -2.0],
        a,
        vec![b_val, 4.0],
        vec![ConstraintType::Ge, ConstraintType::Le],
        vec![(0.0, 3.0), (0.0, 3.0)],
        None,
    )
    .unwrap()
}

fn make_ge_minpos_fixture_157(b_val: f64) -> LpProblem {
    // min x0 + 2 x1  s.t. x0 + x1 >= b_val, x0 + 3 x1 <= 5, 2 x0 + x1 <= 5, 0 <= x0,x1 <= 2
    let a = CscMatrix::from_triplets(
        &[0, 0, 1, 1, 2, 2],
        &[0, 1, 0, 1, 0, 1],
        &[1.0, 1.0, 1.0, 3.0, 2.0, 1.0],
        3,
        2,
    )
    .unwrap();
    LpProblem::new_general(
        vec![1.0, 2.0],
        a,
        vec![b_val, 5.0, 5.0],
        vec![ConstraintType::Ge, ConstraintType::Le, ConstraintType::Le],
        vec![(0.0, 2.0), (0.0, 2.0)],
        None,
    )
    .unwrap()
}

fn max_orig_constraint_violation_157(lp: &LpProblem, x: &[f64]) -> f64 {
    let ax = lp.a.mat_vec_mul(x).unwrap();
    let mut max_v = 0.0f64;
    for i in 0..lp.num_constraints {
        let v = match lp.constraint_types[i] {
            ConstraintType::Le => (ax[i] - lp.b[i]).max(0.0),
            ConstraintType::Ge => (lp.b[i] - ax[i]).max(0.0),
            ConstraintType::Eq => (ax[i] - lp.b[i]).abs(),
        };
        max_v = max_v.max(v);
    }
    max_v
}

/// Sentinel (issue 157): a `Ge` row with `-PIVOT_TOL <= b < 0` must negate to
/// positive slack (`slack_coeff = +1`, `b > 0`, `num_artificial == 0`) so
/// cold-start `x_b = b >= 0` holds unconditionally and every simplex method
/// solves to `Optimal` even when `primal_tol < |b|`.
///
/// Revert-then-fail: reverting `if b[i] < 0.0` back to `if b[i] < -PIVOT_TOL`
/// in `standard_form.rs` leaves `b[0] = -5e-9` and `slack_coeff = -1`, failing
/// both the `bsf.b[0] > 0.0` invariant and the `Legacy`/`Dual` `Optimal` checks.
#[test]
fn ge_neg_sub_pivot_tol_rhs_negates_to_positive_slack_without_artificial() {
    use crate::lp::solve_lp_with;
    use crate::options::SimplexMethod;
    use crate::problem::SolveStatus;
    use crate::simplex::build_bounded_standard_form_with_deadline_and_tol;

    let lp_min = make_ge_minpos_fixture_157(-5e-9);
    let lp_act = make_ge_active_fixture_157(-5e-9);

    let bsf = build_bounded_standard_form_with_deadline_and_tol(&lp_min, None, 1e-9).unwrap();
    assert_eq!(bsf.num_artificial, 0);
    assert!(bsf.row_negated[0], "Ge with b=-5e-9 must negate row");
    assert!(bsf.b[0] > 0.0, "negated Ge RHS must be strictly positive");
    let cold = BoundedDualState::cold(&bsf, &bsf.b);
    assert!(
        cold.x_b.iter().all(|&v| v >= 0.0),
        "cold x_b must be nonnegative: {:?}",
        cold.x_b
    );

    for (lp, expected_obj) in [(&lp_min, 0.0), (&lp_act, -4.0)] {
        for &(method, disable_bounded) in &[
            (SimplexMethod::DualAdvanced, false),
            (SimplexMethod::DualAdvanced, true),
            (SimplexMethod::Primal, false),
            (SimplexMethod::Dual, false),
        ] {
            for &presolve in &[false, true] {
                for &ruiz in &[false, true] {
                    let opts = SolverOptions {
                        simplex_method: method,
                        disable_bounded_dispatch: disable_bounded,
                        primal_tol: 1e-9,
                        presolve,
                        use_ruiz_scaling: ruiz,
                        timeout_secs: Some(2.0),
                        ..Default::default()
                    };
                    let res = solve_lp_with(lp, &opts);
                    assert_eq!(
                        res.status, SolveStatus::Optimal,
                        "method={method:?} disable_bounded={disable_bounded} pre={presolve} ruiz={ruiz}"
                    );
                    assert!(
                        (res.objective - expected_obj).abs() < 1e-7,
                        "obj={} expected={expected_obj}",
                        res.objective
                    );
                    assert!(
                        max_orig_constraint_violation_157(lp, &res.solution) <= 1e-9,
                        "orig constraint violation exceeded primal_tol"
                    );
                }
            }
        }
    }
}

/// Sentinel (issue 157): a `Ge` row with `0 < b <= PIVOT_TOL` must require an
/// artificial variable whenever `options.primal_tol < b`, routing to Phase I
/// instead of stalling at terminal mint with `SuboptimalSolution`.
///
/// Revert-then-fail: reverting `rhs_tol = primal_tol.min(PIVOT_TOL)` back to
/// hardcoded `PIVOT_TOL` in `standard_form.rs` skips Phase I for `b = 5e-9,
/// primal_tol = 1e-9`, causing `Bounded`/`Legacy`/`Dual` to return
/// `SuboptimalSolution` instead of `Optimal`.
#[test]
fn ge_pos_sub_pivot_tol_rhs_respects_tighter_primal_tol_via_phase1() {
    use crate::lp::solve_lp_with;
    use crate::options::SimplexMethod;
    use crate::problem::SolveStatus;
    use crate::simplex::build_bounded_standard_form_with_deadline_and_tol;

    let lp_min = make_ge_minpos_fixture_157(5e-9);
    let lp_act = make_ge_active_fixture_157(5e-9);

    let bsf_tight = build_bounded_standard_form_with_deadline_and_tol(&lp_min, None, 1e-9).unwrap();
    assert_eq!(
        bsf_tight.num_artificial, 1,
        "b=5e-9 > primal_tol=1e-9 must require an artificial"
    );
    let bsf_default =
        build_bounded_standard_form_with_deadline_and_tol(&lp_min, None, 1e-8).unwrap();
    assert_eq!(
        bsf_default.num_artificial, 0,
        "b=5e-9 <= primal_tol=1e-8 may skip the artificial"
    );

    for (lp, expected_obj) in [(&lp_min, 5e-9), (&lp_act, -4.0)] {
        for &(method, disable_bounded) in &[
            (SimplexMethod::DualAdvanced, false),
            (SimplexMethod::DualAdvanced, true),
            (SimplexMethod::Primal, false),
            (SimplexMethod::Dual, false),
        ] {
            for &presolve in &[false, true] {
                for &ruiz in &[false, true] {
                    let opts = SolverOptions {
                        simplex_method: method,
                        disable_bounded_dispatch: disable_bounded,
                        primal_tol: 1e-9,
                        presolve,
                        use_ruiz_scaling: ruiz,
                        ..Default::default()
                    };
                    let res = solve_lp_with(lp, &opts);
                    assert_eq!(
                        res.status, SolveStatus::Optimal,
                        "method={method:?} disable_bounded={disable_bounded} pre={presolve} ruiz={ruiz}"
                    );
                    assert!(
                        (res.objective - expected_obj).abs() < 1e-7,
                        "obj={} expected={expected_obj}",
                        res.objective
                    );
                    assert!(
                        max_orig_constraint_violation_157(lp, &res.solution) <= 1e-9,
                        "orig constraint violation exceeded primal_tol"
                    );
                }
            }
        }
    }
}

/// Sentinel (issue 157): a `Le` row with `-PIVOT_TOL <= b < -primal_tol` must
/// not be silently clamped to `0.0` when the caller sets `primal_tol < |b|`.
///
/// Revert-then-fail: reverting `if b[i] < -rhs_tol` back to `if b[i] < -PIVOT_TOL`
/// clamps `x0 + x1 <= -5e-9` to `<= 0` and reports false `Optimal` at `primal_tol = 1e-9`.
#[test]
fn le_neg_sub_pivot_tol_rhs_respects_tighter_primal_tol_infeasibility() {
    use crate::lp::solve_lp_with;
    use crate::options::SimplexMethod;
    use crate::problem::SolveStatus;

    let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
    let lp = LpProblem::new_general(
        vec![1.0, 2.0],
        a,
        vec![-5e-9],
        vec![ConstraintType::Le],
        vec![(0.0, 2.0), (0.0, 2.0)],
        None,
    )
    .unwrap();

    for &disable_bounded in &[false, true] {
        let opts_tight = SolverOptions {
            simplex_method: SimplexMethod::DualAdvanced,
            disable_bounded_dispatch: disable_bounded,
            primal_tol: 1e-9,
            presolve: false,
            use_ruiz_scaling: false,
            ..Default::default()
        };
        let res_tight = solve_lp_with(&lp, &opts_tight);
        if !disable_bounded {
            assert_eq!(
                res_tight.status,
                SolveStatus::Infeasible,
                "bounded path: x0+x1 <= -5e-9 must be Infeasible at primal_tol=1e-9"
            );
        } else {
            assert_ne!(
                res_tight.status,
                SolveStatus::Optimal,
                "legacy path: x0+x1 <= -5e-9 must not silently clamp to Optimal at primal_tol=1e-9"
            );
        }

        let mut opts_default = opts_tight.clone();
        opts_default.primal_tol = 1e-8;
        let res_default = solve_lp_with(&lp, &opts_default);
        assert_eq!(
            res_default.status, SolveStatus::Optimal,
            "disable_bounded={disable_bounded}: x0+x1 <= -5e-9 remains Optimal within default primal_tol=1e-8"
        );
    }
}

/// Regression (issue 157): warm-starting the bounded path with a parent basis
/// whose optimum has non-basic variables at their upper bound safely falls back
/// to cold start (without `at_upper` in `WarmStartBasis`) and matches the exact
/// cold-start optimum after bound tightening.
#[test]
fn bounded_warm_start_with_at_upper_falls_back_safely_on_bound_tightening() {
    use crate::lp::solve_lp_with;
    use crate::options::SimplexMethod;
    use crate::problem::SolveStatus;

    // min -3 x0 - 2 x1 - x2  s.t. x0 + x1 + x2 <= 4.5, 0 <= x_j <= 2
    // Optimum: x0 = 2 (at_upper), x1 = 2 (at_upper), x2 = 0.5 (basic), obj = -10.5
    let a = CscMatrix::from_triplets(&[0, 0, 0], &[0, 1, 2], &[1.0, 1.0, 1.0], 1, 3).unwrap();
    let root_lp = LpProblem::new_general(
        vec![-3.0, -2.0, -1.0],
        a,
        vec![4.5],
        vec![ConstraintType::Le],
        vec![(0.0, 2.0), (0.0, 2.0), (0.0, 2.0)],
        None,
    )
    .unwrap();

    let base_opts = SolverOptions {
        simplex_method: SimplexMethod::DualAdvanced,
        presolve: false,
        use_ruiz_scaling: false,
        ..Default::default()
    };
    let root_res = solve_lp_with(&root_lp, &base_opts);
    assert_eq!(root_res.status, SolveStatus::Optimal);
    assert!((root_res.objective - (-10.5)).abs() < 1e-9);
    let ws = root_res
        .warm_start_basis
        .expect("bounded Optimal must return a warm_start_basis");

    // Tighten x0 UB from 2.0 -> 1.0 (child optimum: x0=1, x1=2, x2=1.5, obj=-8.5)
    let mut child_lp = root_lp.clone();
    child_lp.bounds[0].1 = 1.0;

    let cold_res = solve_lp_with(&child_lp, &base_opts);
    let mut warm_opts = base_opts.clone();
    warm_opts.warm_start = Some(ws);
    let warm_res = solve_lp_with(&child_lp, &warm_opts);

    assert_eq!(cold_res.status, SolveStatus::Optimal);
    assert_eq!(warm_res.status, SolveStatus::Optimal);
    assert!((cold_res.objective - (-8.5)).abs() < 1e-9);
    assert!((warm_res.objective - cold_res.objective).abs() < 1e-9);
    assert!(max_orig_constraint_violation_157(&child_lp, &warm_res.solution) <= 1e-8);
}

#[test]
fn verify_pass_can_complete_on_the_last_shared_unit() {
    use otspot_num::{ScopeBudget, SolveContext};
    let fx = fixture_one_row_two_boxed();
    let bsf = build_bounded_standard_form(&fx.problem);
    let parent = SolveContext::root(ScopeBudget::new().with_work_limit(1));
    let opts = SolverOptions::default().with_context(&parent).unwrap();
    for first in [true, false] {
        let (outcome, state) =
            solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
        if first {
            assert!(matches!(outcome, BoundedOutcome::Optimal));
        } else {
            assert!(matches!(outcome, BoundedOutcome::Timeout(_)));
        }
        assert_eq!(state.iterations, usize::from(first));
        assert_eq!(parent.work_used(), 1);
    }
}

#[test]
fn verify_pass_obeys_a_tighter_node_cap_before_minting() {
    use otspot_num::{ScopeBudget, SolveContext};
    let fx = fixture_one_row_two_boxed();
    let bsf = build_bounded_standard_form(&fx.problem);
    let parent = SolveContext::root(ScopeBudget::new().with_work_limit(2));
    let mut opts = SolverOptions::default().with_context(&parent).unwrap();
    opts.max_iters = Some(1);
    let (outcome, state) =
        solve_bounded_dual(&bsf, &bsf.a, &bsf.b, &bsf.c, &opts, &bsf.upper_bounds);
    assert!(matches!(outcome, BoundedOutcome::Timeout(_)));
    assert_eq!(state.iterations, 1);
    assert_eq!(parent.remaining_work(), Some(1));
}
