//! Per-step LP presolve sentinels. Each step submodule (`bounds`, `doubleton`,
//! `free`, `substitution`) is exercised directly with multiple data patterns so
//! a no-op rewrite of a step body produces a visible FAIL.

use super::bounds::step5_bounds_tightening;
use super::doubleton::step6_doubleton_equation;
use super::empty_redundant::{step3a_empty_row, step3b_empty_column, step4_redundant_constraint};
use super::fixed::step1_fixed_variable;
use super::free::{step7_free_var_substitution, step8_free_singleton_col};
use super::singleton::step2_singleton_row;
use super::state::{PostsolveStep, PresolveState, PresolveStatus};
use super::substitution::fill_in_exceeds_budget;
use crate::problem::{ConstraintType, LpProblem};
use otspot_num::sparse::CscMatrix;

fn make_state(
    c: Vec<f64>,
    rows: &[usize],
    cols: &[usize],
    vals: &[f64],
    nrows: usize,
    ncols: usize,
    b: Vec<f64>,
    cts: Vec<ConstraintType>,
    bounds: Vec<(f64, f64)>,
) -> PresolveState {
    let a = CscMatrix::from_triplets(rows, cols, vals, nrows, ncols).unwrap();
    let lp = LpProblem::new_general(c, a, b, cts, bounds, None).unwrap();
    PresolveState::from_problem(&lp)
}

fn count_bounds_tightened(st: &PresolveState) -> usize {
    st.postsolve_stack
        .iter()
        .filter(|s| matches!(s, PostsolveStep::BoundsTightened))
        .count()
}

fn count_linear_subst(st: &PresolveState) -> usize {
    st.postsolve_stack
        .iter()
        .filter(|s| matches!(s, PostsolveStep::LinearSubstitution { .. }))
        .count()
}

// -----------------------------------------------------------
// PresolveState sparse-entry update hot path
// -----------------------------------------------------------

#[test]
fn add_to_entry_preserves_sub_zero_tol_and_prunes_at_drop_tol() {
    let mut st = make_state(
        vec![0.0; 3],
        &[0, 0, 1],
        &[0, 1, 1],
        &[1.0, 2.0, 3.0],
        2,
        3,
        vec![0.0; 2],
        vec![ConstraintType::Eq, ConstraintType::Le],
        vec![(0.0, 10.0); 3],
    );

    st.add_to_entry(0, 1, 0.5);
    assert_eq!(st.coeff(0, 1), 2.5);
    assert!(st.row_entries[0].contains(&(1, 2.5)));
    assert!(st.col_entries[1].contains(&(0, 2.5)));

    st.add_to_entry(1, 2, -4.0);
    assert_eq!(st.coeff(1, 2), -4.0);
    assert!(st.row_entries[1].contains(&(2, -4.0)));
    assert!(st.col_entries[2].contains(&(1, -4.0)));

    st.add_to_entry(0, 1, -2.5);
    assert_eq!(st.coeff(0, 1), 0.0);
    assert!(!st.row_entries[0].iter().any(|&(j, _)| j == 1));
    assert!(!st.col_entries[1].iter().any(|&(i, _)| i == 0));

    // Sub-ZERO_TOL but above DROP_TOL must be preserved.
    let tiny = 1e-13;
    st.add_to_entry(0, 2, tiny);
    assert_eq!(st.coeff(0, 2), tiny);
    assert!(st.row_entries[0].contains(&(2, tiny)));
    assert!(st.col_entries[2].contains(&(0, tiny)));

    // Exact cancellation below DROP_TOL prunes the entry from both sides.
    st.add_to_entry(0, 2, -tiny);
    assert_eq!(st.coeff(0, 2), 0.0);
    assert!(!st.row_entries[0].iter().any(|&(j, _)| j == 2));
    assert!(!st.col_entries[2].iter().any(|&(i, _)| i == 0));
}

// -----------------------------------------------------------
// step5_bounds_tightening
// -----------------------------------------------------------

#[test]
fn step5_le_positive_coeff_tightens_ub() {
    // x + 2y <= 4, x in [0,1], y in [0,10] → y_ub becomes (4 - 0) / 2 = 2.
    let mut st = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 2.0],
        1,
        2,
        vec![4.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 10.0)],
    );
    let mut fixed = 0usize;
    step5_bounds_tightening(&mut st, &mut fixed, None).unwrap();
    let (lb_y, ub_y) = st.bounds[1];
    assert_eq!(lb_y, 0.0);
    assert!(
        (ub_y - 2.0).abs() < 1e-10,
        "y_ub should tighten to 2, got {ub_y}"
    );
    assert!(count_bounds_tightened(&st) >= 1);
}

/// `revert_redundant_added_bounds` must drop a presolve-added implied ub that a
/// retained row already forces, while preserving genuine original model bounds.
///
/// x + y <= 5 with x in [0, +inf) and y in [0, 2]. step5 derives an implied
/// ub = 5 for the originally-unbounded x; that bound is redundant (the retained
/// Le row enforces it), so the reversion must restore x's ub to +inf. y's ub is
/// an original model bound and must survive.
///
/// No-op proof: deleting the reversion leaves x's ub = 5, which the simplex
/// standard form would materialize as an explicit UB row — the osa-60 row-blowup
/// this guards against.
#[test]
fn revert_redundant_added_bounds_restores_infinite_ub_but_keeps_original() {
    let mut st = make_state(
        vec![-1.0, -1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![5.0],
        vec![ConstraintType::Le],
        vec![(0.0, f64::INFINITY), (0.0, 2.0)],
    );
    let mut fixed = 0usize;
    step5_bounds_tightening(&mut st, &mut fixed, None).unwrap();
    assert!(
        st.bounds[0].1.is_finite(),
        "precondition: step5 must add a finite implied ub to the unbounded x, got {}",
        st.bounds[0].1
    );

    super::bounds::revert_redundant_added_bounds(&mut st);

    assert_eq!(
        st.bounds[0].1,
        f64::INFINITY,
        "redundant implied ub on originally-unbounded x must revert to +inf"
    );
    assert_eq!(st.bounds[0].0, 0.0, "x lower bound must be untouched");
    assert_eq!(
        st.bounds[1],
        (0.0, 2.0),
        "original model ub on y must be preserved, not reverted"
    );
}

/// Companion lb-side branch: a presolve-added implied *lower* bound on an
/// originally `-inf` variable that a retained row forces must revert to `-inf`,
/// while an original finite lb survives.
///
/// x + y >= 3 with x in (-inf, +inf) and y in [0, 5]. step5 derives implied
/// lb_x = (3 - y_ub)/1 = -2 (independent oracle). The retained Ge row enforces
/// x >= 3 - y >= 3 - 5 = -2, so that bound is redundant and reverts to -inf.
///
/// No-op proof: deleting the lb branch in `revert_redundant_added_bounds` leaves
/// x's lb at -2, failing the `-inf` assertion.
#[test]
fn revert_redundant_added_bounds_restores_infinite_lb_but_keeps_original() {
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![3.0],
        vec![ConstraintType::Ge],
        vec![(f64::NEG_INFINITY, f64::INFINITY), (0.0, 5.0)],
    );
    let mut fixed = 0usize;
    step5_bounds_tightening(&mut st, &mut fixed, None).unwrap();
    assert!(
        (st.bounds[0].0 - (-2.0)).abs() < 1e-10,
        "precondition: step5 must add implied lb = -2 to x, got {}",
        st.bounds[0].0
    );

    super::bounds::revert_redundant_added_bounds(&mut st);

    assert_eq!(
        st.bounds[0].0,
        f64::NEG_INFINITY,
        "redundant implied lb on originally-unbounded-below x must revert to -inf"
    );
    assert_eq!(
        st.bounds[0].1,
        f64::INFINITY,
        "x upper bound must be untouched"
    );
    assert_eq!(
        st.bounds[1].0, 0.0,
        "original model lb on y must be preserved"
    );
}

/// Safety-valve branch: an added upper bound that *no retained row implies* must
/// be KEPT. This is load-bearing — reverting it would enlarge the feasible region.
///
/// x + y <= 5 (row 0) and x + y >= 0 (row 1), x,y in [0, +inf). step5 derives
/// ub = 5 for x and y from row 0. Row 0 is then removed (as `step4` does when a
/// row is redundant *given* the tightened bounds), making x's ub the only thing
/// enforcing x <= 5. The remaining Ge row implies no finite ub (implied_ub = +inf
/// > 5), so the reversion must keep x's ub at 5; dropping it would let x → +inf.
///
/// No-op proof: making the ub reversion unconditional (removing the
/// `implied_ub[j] <= ub` guard) reverts x's ub to +inf, failing the assertion —
/// this is the guard that preserves the feasible region.
#[test]
fn revert_redundant_added_bounds_keeps_ub_no_retained_row_implies() {
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0, 1, 1],
        &[0, 1, 0, 1],
        &[1.0, 1.0, 1.0, 1.0],
        2,
        2,
        vec![5.0, 0.0],
        vec![ConstraintType::Le, ConstraintType::Ge],
        vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
    );
    let mut fixed = 0usize;
    step5_bounds_tightening(&mut st, &mut fixed, None).unwrap();
    assert!(
        (st.bounds[0].1 - 5.0).abs() < 1e-10,
        "precondition: step5 must add ub = 5 to x from the Le row, got {}",
        st.bounds[0].1
    );
    // Simulate step4 removing the source row; the added ub is now load-bearing.
    st.removed_rows[0] = true;

    super::bounds::revert_redundant_added_bounds(&mut st);

    assert_eq!(
        st.bounds[0].1, 5.0,
        "an added ub no retained row implies must be KEPT (reverting would unbound x)"
    );
}

/// Fixing-skip branch: a variable fixed by tightening (`lb == ub`) must never be
/// reverted, even when a retained row implies the bound.
///
/// x in [0, +inf) with the row x <= 3. x is fixed to [3, 3] (as dual-fixing /
/// step1 would). The row implies x <= 3, but the `ub - lb <= ZERO_TOL` guard must
/// skip the fixed box so it survives intact.
///
/// No-op proof: removing the fixing skip reverts x's ub to +inf, turning the
/// fixed [3,3] into [3, +inf) and failing the assertion.
#[test]
fn revert_redundant_added_bounds_skips_fixed_variable() {
    let mut st = make_state(
        vec![1.0],
        &[0],
        &[0],
        &[1.0],
        1,
        1,
        vec![3.0],
        vec![ConstraintType::Le],
        vec![(0.0, f64::INFINITY)],
    );
    st.bounds[0] = (3.0, 3.0);

    super::bounds::revert_redundant_added_bounds(&mut st);

    assert_eq!(
        st.bounds[0],
        (3.0, 3.0),
        "a variable fixed by tightening (lb == ub) must not be reverted"
    );
}

#[test]
fn step5_ge_positive_coeff_tightens_lb() {
    // 2x + y >= 6, x in [0,2], y in [0,5] → rest_ub_x = 5, implied_lb_x = (6-5)/2 = 0.5.
    let mut st = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[2.0, 1.0],
        1,
        2,
        vec![6.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 2.0), (0.0, 5.0)],
    );
    let mut fixed = 0usize;
    step5_bounds_tightening(&mut st, &mut fixed, None).unwrap();
    let (lb_x, _) = st.bounds[0];
    assert!(
        (lb_x - 0.5).abs() < 1e-10,
        "x_lb should tighten to 0.5, got {lb_x}"
    );
    assert!(count_bounds_tightened(&st) >= 1);
}

#[test]
fn step5_le_infeasible_negative_rhs() {
    // x + y <= -1, x in [0,5], y in [0,5] → implied_ub for x = -1 < lb 0.
    let mut st = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![-1.0],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let mut fixed = 0usize;
    let res = step5_bounds_tightening(&mut st, &mut fixed, None);
    assert_eq!(res, Err(PresolveStatus::Infeasible));
}

#[test]
fn step5_eq_tightens_finite_ub() {
    // x + y = 3, both in [0,10] → both tightened to ub=3 in same pass.
    let mut st = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![3.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 10.0), (0.0, 10.0)],
    );
    let mut fixed = 0usize;
    step5_bounds_tightening(&mut st, &mut fixed, None).unwrap();
    assert!((st.bounds[0].1 - 3.0).abs() < 1e-10);
    assert!((st.bounds[1].1 - 3.0).abs() < 1e-10);
    assert!(count_bounds_tightened(&st) >= 2);
}

// -----------------------------------------------------------
// step6_doubleton_equation
// -----------------------------------------------------------

#[test]
fn step6_basic_eliminates_one_var() {
    // x + y = 5, both in [0,10]. Equal magnitudes → first picked as pivot.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![5.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 10.0), (0.0, 10.0)],
    );
    let mut subst = 0usize;
    step6_doubleton_equation(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 1);
    assert!(st.removed_cols[0]);
    assert!(st.removed_rows[0]);
    assert_eq!(count_linear_subst(&st), 1);
}

#[test]
fn step6_prefers_free_pivot() {
    // 2x + 3y = 6, x bounded, y free. Code picks y (free) even though |a_y|=3 > |a_x|.
    // Both branches "free side" select the free col; symmetric proof.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[2.0, 3.0],
        1,
        2,
        vec![6.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 10.0), (f64::NEG_INFINITY, f64::INFINITY)],
    );
    let mut subst = 0usize;
    step6_doubleton_equation(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 1);
    assert!(
        st.removed_cols[1],
        "free col y should be pivot, not bounded x"
    );
    assert!(!st.removed_cols[0]);
}

#[test]
fn step6_infeasible_when_doubleton_impossible() {
    // x + y = 10, both in [0,3]. Implied other-bound = max(0, 10-3)=7 > 3 → Infeasible.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![10.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 3.0), (0.0, 3.0)],
    );
    let mut subst = 0usize;
    let res = step6_doubleton_equation(&mut st, &mut subst, None);
    assert_eq!(res, Err(PresolveStatus::Infeasible));
}

// -----------------------------------------------------------
// step7_free_var_substitution
// -----------------------------------------------------------

#[test]
fn step7_eliminates_free_var_with_eq_row() {
    // x + y + z = 5 (Eq), x + y <= 10 (Le). z free; step7 picks z, eliminates Eq row.
    let mut st = make_state(
        vec![1.0, 1.0, 1.0],
        &[0, 0, 0, 1, 1],
        &[0, 1, 2, 0, 1],
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        2,
        3,
        vec![5.0, 10.0],
        vec![ConstraintType::Eq, ConstraintType::Le],
        vec![(0.0, 10.0), (0.0, 10.0), (f64::NEG_INFINITY, f64::INFINITY)],
    );
    let mut subst = 0usize;
    step7_free_var_substitution(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 1);
    assert!(st.removed_cols[2]);
    assert!(st.removed_rows[0]);
    assert_eq!(count_linear_subst(&st), 1);
}

#[test]
fn step7_skips_free_var_when_no_eq_row() {
    // z free, but the only row is Le → step7 must skip; col_entries Eq scan empty.
    let mut st = make_state(
        vec![1.0, 1.0, 1.0],
        &[0, 0, 0],
        &[0, 1, 2],
        &[1.0, 1.0, 1.0],
        1,
        3,
        vec![5.0],
        vec![ConstraintType::Le],
        vec![(0.0, 10.0), (0.0, 10.0), (f64::NEG_INFINITY, f64::INFINITY)],
    );
    let mut subst = 0usize;
    step7_free_var_substitution(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 0, "no Eq row → free var stays");
    assert!(!st.removed_cols[2]);
}

#[test]
fn step7_picks_largest_magnitude_pivot() {
    // Two Eq rows both containing free z. Coefs 1.0 vs 3.0 → step7 picks the |3|.
    // Verifying postsolve LinearSubstitution.pivot magnitude = 3.0.
    let mut st = make_state(
        vec![0.0, 0.0, 0.0],
        &[0, 0, 1, 1],
        &[0, 2, 1, 2],
        &[1.0, 1.0, 1.0, 3.0],
        2,
        3,
        vec![4.0, 12.0],
        vec![ConstraintType::Eq, ConstraintType::Eq],
        vec![(0.0, 10.0), (0.0, 10.0), (f64::NEG_INFINITY, f64::INFINITY)],
    );
    let mut subst = 0usize;
    step7_free_var_substitution(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 1);
    let pivot_mag = st.postsolve_stack.iter().find_map(|s| match s {
        PostsolveStep::LinearSubstitution {
            pivot, orig_col, ..
        } if *orig_col == 2 => Some(pivot.abs()),
        _ => None,
    });
    assert!(pivot_mag.is_some(), "free col z should be eliminated");
    assert!(
        (pivot_mag.unwrap() - 3.0).abs() < 1e-10,
        "should pick |3| over |1|"
    );
}

#[test]
fn step7_respects_expired_deadline() {
    // no-op proof: with a live deadline, Step7 performs one substitution.
    let mut st_live = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[2.0, 1.0],
        1,
        2,
        vec![4.0],
        vec![ConstraintType::Eq],
        vec![(f64::NEG_INFINITY, f64::INFINITY), (0.0, 10.0)],
    );
    let mut subst_live = 0usize;
    step7_free_var_substitution(
        &mut st_live,
        &mut subst_live,
        Some(std::time::Instant::now() + std::time::Duration::from_millis(200)),
    )
    .unwrap();
    assert_eq!(subst_live, 1, "live deadline should allow substitution");

    // Sentinel: expired deadline must return before mutating state.
    let mut st_expired = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[2.0, 1.0],
        1,
        2,
        vec![4.0],
        vec![ConstraintType::Eq],
        vec![(f64::NEG_INFINITY, f64::INFINITY), (0.0, 10.0)],
    );
    let mut subst_expired = 0usize;
    step7_free_var_substitution(
        &mut st_expired,
        &mut subst_expired,
        Some(std::time::Instant::now() - std::time::Duration::from_millis(1)),
    )
    .unwrap();
    assert_eq!(subst_expired, 0);
    assert!(
        !st_expired.removed_cols[0] && !st_expired.removed_rows[0],
        "expired deadline must short-circuit before elimination",
    );
}

// -----------------------------------------------------------
// step8_free_singleton_col
// -----------------------------------------------------------

#[test]
fn step8_eliminates_free_singleton_eq() {
    // z appears only in row 1 (Eq), free. step8 must eliminate z + remove row 1.
    let mut st = make_state(
        vec![1.0, 1.0, 1.0],
        &[0, 0, 1, 1],
        &[0, 1, 0, 2],
        &[1.0, 1.0, 1.0, 1.0],
        2,
        3,
        vec![3.0, 7.0],
        vec![ConstraintType::Ge, ConstraintType::Eq],
        vec![(0.0, 10.0), (0.0, 10.0), (f64::NEG_INFINITY, f64::INFINITY)],
    );
    let mut subst = 0usize;
    step8_free_singleton_col(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 1);
    assert!(st.removed_cols[2]);
    assert!(st.removed_rows[1]);
}

#[test]
fn step8_skips_free_singleton_in_le_row() {
    // z free + singleton col, but the row is Le not Eq → step8 refuses.
    let mut st = make_state(
        vec![1.0, 1.0, 1.0],
        &[0, 0, 1, 1],
        &[0, 1, 0, 2],
        &[1.0, 1.0, 1.0, 1.0],
        2,
        3,
        vec![3.0, 7.0],
        vec![ConstraintType::Ge, ConstraintType::Le],
        vec![(0.0, 10.0), (0.0, 10.0), (f64::NEG_INFINITY, f64::INFINITY)],
    );
    let mut subst = 0usize;
    step8_free_singleton_col(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 0);
    assert!(!st.removed_cols[2]);
}

#[test]
fn step8_skips_non_free_singleton() {
    // z is singleton col + Eq row, but bounded → step8 must not eliminate.
    let mut st = make_state(
        vec![1.0, 1.0, 1.0],
        &[0, 0, 1, 1],
        &[0, 1, 0, 2],
        &[1.0, 1.0, 1.0, 1.0],
        2,
        3,
        vec![3.0, 7.0],
        vec![ConstraintType::Ge, ConstraintType::Eq],
        vec![(0.0, 10.0), (0.0, 10.0), (0.0, 5.0)],
    );
    let mut subst = 0usize;
    step8_free_singleton_col(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 0);
    assert!(!st.removed_cols[2]);
}

// -----------------------------------------------------------
// substitution::fill_in_exceeds_budget
// -----------------------------------------------------------

#[test]
fn fill_in_budget_allows_dense_pivot_with_few_targets() {
    // Pivot row 0 = x+y+z=2 (Eq), only one other row touches x.
    // piv_others=2, col_j_others=1 → Markowitz fill 1*2=2 ≤ removed 1+2+1=4 → allowed.
    let st = make_state(
        vec![0.0; 3],
        &[0, 0, 0, 1],
        &[0, 1, 2, 0],
        &[1.0, 1.0, 1.0, 1.0],
        2,
        3,
        vec![2.0, 5.0],
        vec![ConstraintType::Eq, ConstraintType::Le],
        vec![(0.0, 10.0); 3],
    );
    assert!(
        !fill_in_exceeds_budget(&st, 0, 0),
        "low fill-in must not be skipped"
    );
}

#[test]
fn fill_in_budget_blocks_high_fill() {
    // Pivot row 0: x0+x1+x2+x3+x4+x5+x6+x7=8 (Eq, 8 cols including x0).
    // Rows 1..8: x0+x_(k+7)=k (Le, only x0 and one disjoint col each).
    // piv_others=7 (x1..x7), col_j_others=7 (rows 1..7) → Markowitz fill 7*7=49.
    // removed_nnz = 1+7+7=15. 49 > 15 → blocked.
    let n_extra = 7usize; // x1..x7
    let n_rows_extra = 7usize; // rows 1..7
    let n_cols = 1 + n_extra + n_rows_extra;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for j in 0..=n_extra {
        rows.push(0);
        cols.push(j);
        vals.push(1.0);
    }
    for r in 1..=n_rows_extra {
        rows.push(r);
        cols.push(0);
        vals.push(1.0);
        rows.push(r);
        cols.push(n_extra + r);
        vals.push(1.0);
    }
    let m = 1 + n_rows_extra;
    let mut cts = vec![ConstraintType::Eq];
    cts.extend(std::iter::repeat_n(ConstraintType::Le, n_rows_extra));
    let mut b = vec![8.0];
    b.extend((1..=n_rows_extra).map(|k| k as f64));
    let bounds = vec![(0.0, 10.0); n_cols];
    let st = make_state(
        vec![0.0; n_cols],
        &rows,
        &cols,
        &vals,
        m,
        n_cols,
        b,
        cts,
        bounds,
    );
    assert!(
        fill_in_exceeds_budget(&st, 0, 0),
        "dense disjoint fill should exceed budget"
    );
}

// -----------------------------------------------------------
// step1_fixed_variable — negative fix value, multi-row b update, obj_offset sign
// -----------------------------------------------------------

#[test]
fn step1_fixed_negative_value_updates_b_and_offset() {
    // x0 fixed at -3 (lb==ub), appears in row0 (coef 1, b=10) and row1 (coef 4, b=20).
    // After fixing: b0 = 10 - 1*(-3) = 13, b1 = 20 - 4*(-3) = 32, offset = c0*(-3) = 2*(-3) = -6.
    let mut st = make_state(
        vec![2.0, 0.0],
        &[0, 1, 1],
        &[0, 0, 1],
        &[1.0, 4.0, 1.0],
        2,
        2,
        vec![10.0, 20.0],
        vec![ConstraintType::Le, ConstraintType::Le],
        vec![(-3.0, -3.0), (0.0, 10.0)],
    );
    step1_fixed_variable(&mut st, None).unwrap();
    assert!(st.removed_cols[0], "fixed col must be removed");
    assert!(
        (st.b[0] - 13.0).abs() < 1e-12,
        "b0 expected 13, got {}",
        st.b[0]
    );
    assert!(
        (st.b[1] - 32.0).abs() < 1e-12,
        "b1 expected 32, got {}",
        st.b[1]
    );
    assert!(
        (st.obj_offset - (-6.0)).abs() < 1e-12,
        "offset expected -6, got {}",
        st.obj_offset
    );
}

#[test]
fn step1_detects_lb_gt_ub() {
    // Bound inconsistency injected post-construction → step1 must report Infeasible.
    let mut st = make_state(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        1,
        vec![],
        vec![],
        vec![(0.0, 1.0)],
    );
    st.bounds[0] = (3.0, 2.0);
    assert_eq!(
        step1_fixed_variable(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

// -----------------------------------------------------------
// step2_singleton_row — negative coefficient, Le-row skip
// -----------------------------------------------------------

#[test]
fn step2_singleton_negative_coeff_solves_negative_value() {
    // Eq row0: -2*x0 = 6 → x0 = -3 (in [-5,0]). x0 also in Le row1 (coef 1, b=10).
    // After: b1 = 10 - 1*(-3) = 13, offset = c0*(-3) = 1*(-3) = -3.
    let mut st = make_state(
        vec![1.0, 0.0],
        &[0, 1, 1],
        &[0, 0, 1],
        &[-2.0, 1.0, 1.0],
        2,
        2,
        vec![6.0, 10.0],
        vec![ConstraintType::Eq, ConstraintType::Le],
        vec![(-5.0, 0.0), (0.0, 10.0)],
    );
    step2_singleton_row(&mut st, None).unwrap();
    assert!(st.removed_cols[0] && st.removed_rows[0]);
    assert!(
        (st.b[1] - 13.0).abs() < 1e-12,
        "b1 expected 13, got {}",
        st.b[1]
    );
    assert!(
        (st.obj_offset - (-3.0)).abs() < 1e-12,
        "offset expected -3, got {}",
        st.obj_offset
    );
}

#[test]
fn step2_singleton_infeasible_out_of_bounds() {
    // 2*x0 = 6 → x0 = 3, but x0 in [0,1] → Infeasible.
    let mut st = make_state(
        vec![1.0],
        &[0],
        &[0],
        &[2.0],
        1,
        1,
        vec![6.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 1.0)],
    );
    assert_eq!(
        step2_singleton_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

// -----------------------------------------------------------
// step3a_empty_row — Eq / Ge feasibility branches (Le covered in tests.rs)
// -----------------------------------------------------------

/// Build a 2-row state where row1 is structurally empty (no column touches it).
fn empty_second_row_state(ct1: ConstraintType, b1: f64) -> PresolveState {
    make_state(
        vec![1.0],
        &[0],
        &[0],
        &[1.0],
        2,
        1,
        vec![5.0, b1],
        vec![ConstraintType::Le, ct1],
        vec![(0.0, f64::INFINITY)],
    )
}

#[test]
fn step3a_empty_eq_row_nonzero_rhs_infeasible() {
    // Empty Eq row with b != 0 → 0 == b infeasible.
    let mut st = empty_second_row_state(ConstraintType::Eq, 5.0);
    assert_eq!(
        step3a_empty_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

#[test]
fn step3a_empty_eq_row_zero_rhs_feasible() {
    // Empty Eq row with b == 0 → 0 == 0 feasible, row removed.
    let mut st = empty_second_row_state(ConstraintType::Eq, 0.0);
    step3a_empty_row(&mut st, None).unwrap();
    assert!(st.removed_rows[1], "empty 0==0 row must be removed");
}

#[test]
fn step3a_empty_ge_row_positive_rhs_infeasible() {
    // Empty Ge row: 0 >= b with b > 0 → infeasible.
    let mut st = empty_second_row_state(ConstraintType::Ge, 5.0);
    assert_eq!(
        step3a_empty_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

#[test]
fn step3a_empty_ge_row_nonpositive_rhs_feasible() {
    // Empty Ge row: 0 >= b with b <= 0 → feasible, removed.
    let mut st = empty_second_row_state(ConstraintType::Ge, -2.0);
    step3a_empty_row(&mut st, None).unwrap();
    assert!(st.removed_rows[1]);
}

// -----------------------------------------------------------
// step3b_empty_column — cost-sign × bound branches
// -----------------------------------------------------------

/// Build a 2-col state where col1 is structurally empty (no row touches it).
fn empty_second_col_state(c1: f64, bounds1: (f64, f64)) -> PresolveState {
    make_state(
        vec![0.0, c1],
        &[0],
        &[0],
        &[1.0],
        1,
        2,
        vec![5.0],
        vec![ConstraintType::Le],
        vec![(0.0, 10.0), bounds1],
    )
}

#[test]
fn step3b_empty_col_positive_cost_no_lower_bound_unbounded() {
    // c1 > 0, lb = -inf → minimizing drives x1 → -inf → Unbounded.
    let mut st = empty_second_col_state(1.0, (f64::NEG_INFINITY, 10.0));
    assert_eq!(
        step3b_empty_column(&mut st, None),
        Err(PresolveStatus::Unbounded)
    );
}

#[test]
fn step3b_empty_col_negative_cost_fixes_at_upper_bound() {
    // c1 < 0, ub finite → x1 = ub = 5, offset += c1*ub = -2*5 = -10.
    let mut st = empty_second_col_state(-2.0, (0.0, 5.0));
    step3b_empty_column(&mut st, None).unwrap();
    assert!(st.removed_cols[1]);
    assert!(
        (st.obj_offset - (-10.0)).abs() < 1e-12,
        "offset expected -10, got {}",
        st.obj_offset
    );
}

#[test]
fn step3b_empty_col_zero_cost_finite_lb_fixes_at_lower_bound() {
    // c1 == 0, lb finite → x1 = lb = 3, offset unchanged.
    let mut st = empty_second_col_state(0.0, (3.0, 10.0));
    step3b_empty_column(&mut st, None).unwrap();
    assert!(st.removed_cols[1]);
    assert!(st.obj_offset.abs() < 1e-12, "zero-cost col adds no offset");
    let value = st.postsolve_stack.iter().find_map(|s| match s {
        PostsolveStep::EmptyColumn { orig_col: 1, value } => Some(*value),
        _ => None,
    });
    assert!(
        value.is_some_and(|v| (v - 3.0).abs() < 1e-12),
        "empty col value must default to finite lb=3"
    );
}

#[test]
fn step3b_empty_col_zero_cost_free_fixes_at_zero() {
    // c1 == 0, both bounds infinite (free) → x1 = 0.
    let mut st = empty_second_col_state(0.0, (f64::NEG_INFINITY, f64::INFINITY));
    step3b_empty_column(&mut st, None).unwrap();
    assert!(st.removed_cols[1]);
    let value = st.postsolve_stack.iter().find_map(|s| match s {
        PostsolveStep::EmptyColumn { orig_col: 1, value } => Some(*value),
        _ => None,
    });
    assert!(
        value.is_some_and(|v| v.abs() < 1e-12),
        "free zero-cost col value must default to 0"
    );
}

// -----------------------------------------------------------
// step4_redundant_constraint — Ge / Eq branches (Le covered in tests.rs)
// -----------------------------------------------------------

#[test]
fn step4_ge_constraint_redundant_when_activity_floor_dominates() {
    // x0 + x1 >= 1, x0,x1 in [1,5] → row activity min = 2 >= 1 → redundant.
    let mut st = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![1.0],
        vec![ConstraintType::Ge],
        vec![(1.0, 5.0), (1.0, 5.0)],
    );
    step4_redundant_constraint(&mut st, None).unwrap();
    assert!(
        st.removed_rows[0],
        "Ge with activity floor >= rhs must be redundant"
    );
}

#[test]
fn step4_ge_constraint_not_redundant_when_floor_below_rhs() {
    // x0 + x1 >= 3, x0,x1 in [0,5] → activity min = 0 < 3 → NOT redundant.
    let mut st = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![3.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    step4_redundant_constraint(&mut st, None).unwrap();
    assert!(!st.removed_rows[0]);
}

#[test]
fn step4_eq_constraint_redundant_when_activity_pins_rhs() {
    // x0 + x1 = 4 with x0,x1 fixed at 2 → activity range [4,4] == rhs → redundant.
    let mut st = make_state(
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![4.0],
        vec![ConstraintType::Eq],
        vec![(2.0, 2.0), (2.0, 2.0)],
    );
    step4_redundant_constraint(&mut st, None).unwrap();
    assert!(
        st.removed_rows[0],
        "Eq pinned to rhs by fixed vars must be redundant"
    );
}

// -----------------------------------------------------------
// step5_bounds_tightening — fixed-variable counting branch
// -----------------------------------------------------------

#[test]
fn step5_tightening_to_point_increments_new_fixed() {
    // x0 <= 0 with x0 in [0,10] → implied ub = 0, collapsing bounds to [0,0].
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[1.0],
        1,
        1,
        vec![0.0],
        vec![ConstraintType::Le],
        vec![(0.0, 10.0)],
    );
    let mut fixed = 0usize;
    step5_bounds_tightening(&mut st, &mut fixed, None).unwrap();
    assert_eq!(
        fixed, 1,
        "tightening that pins lb==ub must count as a new fix"
    );
    let (lb, ub) = st.bounds[0];
    assert!(
        lb.abs() < 1e-12 && ub.abs() < 1e-12,
        "bounds collapsed to [0,0]"
    );
}

// -----------------------------------------------------------
// step6_doubleton_equation — opposite-sign coefficients (ratio < 0)
// -----------------------------------------------------------

#[test]
fn step6_opposite_sign_coeffs_tightens_other_bound() {
    // x0 - x1 = 2, x0,x1 in [0,10]. Equal magnitudes, a1=1 >= a2=-1 → pivot=x0.
    // ratio = 1/(-1) = -1 < 0 branch. bo = 2/(-1) = -2.
    //   other_lb_impl = bo - ratio*lb_p = -2 - (-1)*0 = -2
    //   other_ub_impl = bo - ratio*ub_p = -2 - (-1)*10 = 8
    // x1 tightened: [max(0,-2), min(10,8)] = [0, 8]. Then x0 eliminated.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, -1.0],
        1,
        2,
        vec![2.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 10.0), (0.0, 10.0)],
    );
    let mut subst = 0usize;
    step6_doubleton_equation(&mut st, &mut subst, None).unwrap();
    assert_eq!(subst, 1);
    assert!(
        st.removed_cols[0] && st.removed_rows[0],
        "pivot x0 eliminated"
    );
    let (lb1, ub1) = st.bounds[1];
    assert!(lb1.abs() < 1e-12, "x1 lb stays 0, got {lb1}");
    assert!((ub1 - 8.0).abs() < 1e-12, "x1 ub tightened to 8, got {ub1}");
    assert!(count_linear_subst(&st) >= 1);
    assert!(
        count_bounds_tightened(&st) >= 1,
        "ratio<0 must tighten other bound"
    );
}

// -----------------------------------------------------------
// step2_singleton_row — Le / Ge inequality extensions
// -----------------------------------------------------------

#[test]
fn step2_singleton_le_positive_coeff_tightens_ub() {
    // 3x <= 6, x in [0,10] → x <= 2. Row removed.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[3.0],
        1,
        1,
        vec![6.0],
        vec![ConstraintType::Le],
        vec![(0.0, 10.0)],
    );
    step2_singleton_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0], "singleton Le row must be removed");
    assert!(!st.removed_cols[0], "column stays active");
    let (lb, ub) = st.bounds[0];
    assert!((lb - 0.0).abs() < 1e-12);
    assert!((ub - 2.0).abs() < 1e-12, "ub tightened to 2, got {ub}");
}

#[test]
fn step2_singleton_le_negative_coeff_tightens_lb() {
    // -2x <= -6, x in [0,10] → x >= 3. Row removed.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[-2.0],
        1,
        1,
        vec![-6.0],
        vec![ConstraintType::Le],
        vec![(0.0, 10.0)],
    );
    step2_singleton_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    let (lb, _ub) = st.bounds[0];
    assert!((lb - 3.0).abs() < 1e-12, "lb tightened to 3, got {lb}");
}

#[test]
fn step2_singleton_ge_positive_coeff_tightens_lb() {
    // 4x >= 8, x in [0,10] → x >= 2. Row removed.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[4.0],
        1,
        1,
        vec![8.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 10.0)],
    );
    step2_singleton_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    let (lb, ub) = st.bounds[0];
    assert!((lb - 2.0).abs() < 1e-12, "lb tightened to 2, got {lb}");
    assert!((ub - 10.0).abs() < 1e-12);
}

#[test]
fn step2_singleton_ge_negative_coeff_tightens_ub() {
    // -5x >= -15, x in [0,10] → x <= 3. Row removed.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[-5.0],
        1,
        1,
        vec![-15.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 10.0)],
    );
    step2_singleton_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    let (lb, ub) = st.bounds[0];
    assert!((lb - 0.0).abs() < 1e-12);
    assert!((ub - 3.0).abs() < 1e-12, "ub tightened to 3, got {ub}");
}

#[test]
fn step2_singleton_le_infeasible() {
    // 2x <= 1, x in [3,10] → implied ub = 0.5 < lb = 3. Infeasible.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[2.0],
        1,
        1,
        vec![1.0],
        vec![ConstraintType::Le],
        vec![(3.0, 10.0)],
    );
    assert_eq!(
        step2_singleton_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

#[test]
fn step2_singleton_ge_infeasible() {
    // -1x >= 5, x in [0,2] → implied ub = -5 < lb = 0. Infeasible.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[-1.0],
        1,
        1,
        vec![5.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 2.0)],
    );
    assert_eq!(
        step2_singleton_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

#[test]
fn step2_singleton_le_redundant_no_tightening() {
    // 2x <= 30, x in [0,10] → implied ub=15 > current ub=10. No tightening, row still removed.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[2.0],
        1,
        1,
        vec![30.0],
        vec![ConstraintType::Le],
        vec![(0.0, 10.0)],
    );
    step2_singleton_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    let (lb, ub) = st.bounds[0];
    assert!((lb - 0.0).abs() < 1e-12);
    assert!((ub - 10.0).abs() < 1e-12, "ub unchanged at 10, got {ub}");
}

#[test]
fn step2_singleton_le_free_variable() {
    // 1x <= 5, x in (-inf, +inf) → ub tightened to 5.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[1.0],
        1,
        1,
        vec![5.0],
        vec![ConstraintType::Le],
        vec![(f64::NEG_INFINITY, f64::INFINITY)],
    );
    step2_singleton_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    let (lb, ub) = st.bounds[0];
    assert_eq!(lb, f64::NEG_INFINITY);
    assert!((ub - 5.0).abs() < 1e-12, "ub tightened to 5, got {ub}");
}

// -----------------------------------------------------------
// step2b_forcing_row
// -----------------------------------------------------------

use super::forcing::step2b_forcing_row;

#[test]
fn step2b_forcing_le_all_positive() {
    // x + y <= 3, x in [0,1], y in [0,2]. min = 0+0 = 0 < 3. max = 1+2 = 3.
    // a_min=0 < rhs=3 but a_max=3 = rhs → redundant, NOT forcing.
    // For forcing: a_min >= rhs. Let's use: x + y <= 0, x in [0,1], y in [0,2].
    // a_min=0 >= 0. Forcing from min: x→0, y→0.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![0.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 2.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    assert!(st.removed_cols[0] && st.removed_cols[1]);
    assert!(
        matches!(
            st.postsolve_stack.last(),
            Some(PostsolveStep::ForcingRow { .. })
        ),
        "must push ForcingRow"
    );
}

#[test]
fn step2b_forcing_ge_all_positive() {
    // x + y >= 3, x in [0,1], y in [0,2]. max = 1+2 = 3 <= rhs=3. Forcing from max: x→1, y→2.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![3.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 1.0), (0.0, 2.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    assert!(st.removed_cols[0] && st.removed_cols[1]);
}

#[test]
fn step2b_forcing_le_mixed_signs() {
    // 2x - y <= -1, x in [0,1], y in [0,3].
    // min = 2*0 + (-1)*3 = -3. -3 < -1 → not forcing.
    // Use: 2x - y <= -3. min = -3 >= -3 → forcing from min. x→0 (pos coeff), y→3 (neg coeff).
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[2.0, -1.0],
        1,
        2,
        vec![-3.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 3.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    assert!(st.removed_cols[0] && st.removed_cols[1]);
}

#[test]
fn step2b_forcing_eq_forced_from_below() {
    // x + y = 0, x in [0,1], y in [0,2]. min = 0+0 = 0 >= 0. Forced from below.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![0.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 1.0), (0.0, 2.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    assert!(st.removed_cols[0] && st.removed_cols[1]);
}

#[test]
fn step2b_forcing_eq_forced_from_above() {
    // x + y = 3, x in [0,1], y in [0,2]. max = 1+2 = 3 <= 3. Forced from above.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![3.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 1.0), (0.0, 2.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    assert!(st.removed_cols[0] && st.removed_cols[1]);
}

#[test]
fn step2b_forcing_single_var_skip() {
    // Singleton rows are handled by step2, step2b requires len >= 2.
    let mut st = make_state(
        vec![1.0],
        &[0],
        &[0],
        &[1.0],
        1,
        1,
        vec![0.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(
        !st.removed_rows[0],
        "singleton should not be caught by forcing"
    );
}

#[test]
fn step2b_near_forcing_no_trigger() {
    // x + y <= 1, x in [0,1], y in [0,2]. min=0 < 1. NOT forcing.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![1.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 2.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(!st.removed_rows[0], "near-forcing should NOT trigger");
}

#[test]
fn step2b_forcing_unbounded_var_skip() {
    // x + y <= 0, x in [0,1], y in (-inf,2]. min involves -inf, so lb_fin=false. Skip.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![0.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (f64::NEG_INFINITY, 2.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    // lb_fin is false due to y's lower bound being -inf, so activity_range min is not finite.
    // The forcing condition lb_fin && row_lb >= rhs fails.
    assert!(
        !st.removed_rows[0],
        "unbounded contributing bound must skip"
    );
}

#[test]
fn step2b_forcing_ge_mixed_signs() {
    // -x + 2y >= 4, x in [0,1], y in [0,2].
    // max = (-1)*0 + 2*2 = 4 <= 4. Forcing from max: x→0 (neg coeff→lb), y→2 (pos coeff→ub).
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[-1.0, 2.0],
        1,
        2,
        vec![4.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 1.0), (0.0, 2.0)],
    );
    step2b_forcing_row(&mut st, None).unwrap();
    assert!(st.removed_rows[0]);
    assert!(st.removed_cols[0] && st.removed_cols[1]);
}

// -----------------------------------------------------------
// step2_singleton_row — Ge infeasible
// -----------------------------------------------------------

#[test]
fn step2_singleton_ge_infeasible_lb_exceeds_ub() {
    // 2x >= 6, x in [0, 2] -> implied lb = 6/2 = 3 > ub = 2 -> Infeasible.
    let mut st = make_state(
        vec![0.0],
        &[0],
        &[0],
        &[2.0],
        1,
        1,
        vec![6.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 2.0)],
    );
    assert_eq!(
        step2_singleton_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

// -----------------------------------------------------------
// step2b_forcing_row — infeasible (min activity > rhs)
// -----------------------------------------------------------

#[test]
fn step2b_forcing_le_infeasible_min_exceeds_rhs() {
    // x + y <= -1, x,y in [0,1]. min activity = 0+0 = 0 > rhs = -1 -> Infeasible.
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![-1.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 1.0)],
    );
    assert_eq!(
        step2b_forcing_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

#[test]
fn step2b_forcing_le_infeasible_unbounded_ub() {
    // x + y <= -1, x,y in [0, +inf). lb_fin=true, ub_fin=false.
    // min activity = 0 > rhs = -1 -> Infeasible (lb_fin alone suffices for Le).
    let mut st = make_state(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        2,
        vec![-1.0],
        vec![ConstraintType::Le],
        vec![(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
    );
    assert_eq!(
        step2b_forcing_row(&mut st, None),
        Err(PresolveStatus::Infeasible)
    );
}

// -----------------------------------------------------------
// Step 12: dependent Eq-row removal (rank discovery)
// -----------------------------------------------------------

#[cfg(test)]
mod step12_dependent_eq {
    //! Direct-call sentinels for `dependent_eq::step12_dependent_equations`.
    //! Each test exercises one decision of the rank pass: remove on a proven
    //! dependency with consistent RHS, keep (fail-open) when the RHS or the
    //! rank verdict is ambiguous, never touch inequalities, respect the fill
    //! budget, and a driver-level flag sentinel proving the step gates on
    //! `PresolveFlags::enable_dependent_eq`.
    use super::super::dependent_eq::{step12_dependent_equations, work_over_budget};
    use super::super::driver::run_presolve_with_flags;
    use super::super::state::{PostsolveStep, PresolveFlags};
    use super::make_state;
    use crate::lp::solve_lp_with;
    use crate::options::SolverOptions;
    use crate::problem::{ConstraintType, LpProblem, SolveStatus};
    use otspot_num::sparse::CscMatrix;

    const INF: f64 = f64::INFINITY;

    fn count_dependent(st: &super::super::state::PresolveState) -> Vec<usize> {
        st.postsolve_stack
            .iter()
            .filter_map(|s| match s {
                PostsolveStep::DependentEquation { orig_row } => Some(*orig_row),
                _ => None,
            })
            .collect()
    }

    fn lp3x3(c: Vec<f64>, b: Vec<f64>) -> super::super::state::PresolveState {
        // r0: x0 + x1        = 2
        // r1:      x1 + x2   = 3
        // r2: x0 + 2x1 + x2  = b2  (row r0 + row r1 + [0 0 0 | b2-5])
        make_state(
            c,
            &[0, 0, 1, 1, 2, 2, 2],
            &[0, 1, 1, 2, 0, 1, 2],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0],
            3,
            3,
            b,
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 3],
        )
    }

    #[test]
    fn step12_removes_dependent_eq_row_keeps_witnesses() {
        let mut st = lp3x3(vec![0.0, 0.0, -1.0], vec![2.0, 3.0, 5.0]);
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(
            !st.removed_rows[0] && !st.removed_rows[1],
            "witness rows must survive"
        );
        assert!(st.removed_rows[2], "r2 = r0 + r1 must be removed");
        assert_eq!(count_dependent(&st), vec![2]);
    }

    #[test]
    fn step12_keeps_dependent_row_with_inconsistent_rhs() {
        // Same dependency in A but b2 = 6 (combination wants 5): the system is
        // (truly) infeasible; step12 must keep the row and stay Ok — proving
        // infeasibility is the simplex stage's job (fail-open).
        let mut st = lp3x3(vec![0.0, 0.0, -1.0], vec![2.0, 3.0, 6.0]);
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(
            !st.removed_rows.iter().any(|&r| r),
            "ambiguous/inconsistent rows must never be removed"
        );
        assert!(count_dependent(&st).is_empty());
    }

    #[test]
    fn step12_keeps_independent_eq_rows() {
        // r0/r1/r2: x0+x1=2, x1+x2=3, x0+x2=4 — full rank 3.
        let mut st = make_state(
            vec![0.0; 3],
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 1, 2, 0, 2],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            3,
            3,
            vec![2.0, 3.0, 4.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 3],
        );
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(!st.removed_rows.iter().any(|&r| r));
    }

    #[test]
    fn step12_never_removes_inequality_rows() {
        // r0 Eq x0+x1=2; r1 Le x0+x1<=5 (span-consistent as an equation but a
        // Le row — removable only as an Eq); r2 Eq duplicate of r0.
        let mut st = make_state(
            vec![0.0; 2],
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            3,
            2,
            vec![2.0, 5.0, 2.0],
            vec![ConstraintType::Eq, ConstraintType::Le, ConstraintType::Eq],
            vec![(0.0, INF); 2],
        );
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(
            !st.removed_rows[1],
            "Le row must never be removed by step12"
        );
        assert_eq!(
            count_dependent(&st),
            vec![2],
            "duplicate Eq row must be removed"
        );
    }

    #[test]
    fn step12_removes_scaled_combination_row() {
        // r2 = 1000*(r0 + r1): rank tolerance is relative to the running row
        // scale, so a large-multiple witness must still cancel.
        let mut st = make_state(
            vec![0.0; 3],
            &[0, 0, 1, 1, 2, 2, 2],
            &[0, 1, 1, 2, 0, 1, 2],
            &[1.0, 1.0, 1.0, 1.0, 1000.0, 2000.0, 1000.0],
            3,
            3,
            vec![2.0, 3.0, 5000.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 3],
        );
        step12_dependent_equations(&mut st, None).unwrap();
        assert_eq!(count_dependent(&st), vec![2]);
    }

    #[test]
    fn step12_keeps_near_dependent_row_outside_tolerance() {
        // r2 differs from r0+r1 by 1e-7 on x3: far above the 1e-9 relative
        // rank tolerance, so the row is genuinely independent and must stay.
        let mut st = make_state(
            vec![0.0; 4],
            &[0, 0, 1, 1, 2, 2, 2, 2],
            &[0, 1, 1, 2, 0, 1, 2, 3],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1e-7],
            3,
            4,
            vec![2.0, 3.0, 5.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 4],
        );
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(
            !st.removed_rows.iter().any(|&r| r),
            "a 1e-7 relative perturbation must NOT be classified as dependent"
        );
    }

    fn reviewer_state(w_ub: f64) -> super::super::state::PresolveState {
        // The reviewer's P1 repro: min -w, x,y,z,w >= 0,
        //   r0: x -  y +  z          = 0
        //   r1: x - 2y + 3z          = 0
        //   r2: 2x - 3y + 4z + 1e-10*w = 0    (r0 + r1 = 2x - 3y + 4z)
        make_state(
            vec![0.0, 0.0, 0.0, -1.0],
            &[0, 0, 0, 1, 1, 1, 2, 2, 2, 2],
            &[0, 1, 2, 0, 1, 2, 0, 1, 2, 3],
            &[1.0, -1.0, 1.0, 1.0, -2.0, 3.0, 2.0, -3.0, 4.0, 1e-10],
            3,
            4,
            vec![0.0, 0.0, 0.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF), (0.0, INF), (0.0, INF), (0.0, w_ub)],
        )
    }

    fn reviewer_lp() -> LpProblem {
        let a = CscMatrix::from_triplets(
            &[0, 0, 0, 1, 1, 1, 2, 2, 2, 2],
            &[0, 1, 2, 0, 1, 2, 0, 1, 2, 3],
            &[1.0, -1.0, 1.0, 1.0, -2.0, 3.0, 2.0, -3.0, 4.0, 1e-10],
            3,
            4,
        )
        .unwrap();
        LpProblem::new_general(
            vec![0.0, 0.0, 0.0, -1.0],
            a,
            vec![0.0, 0.0, 0.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 4],
            None,
        )
        .unwrap()
    }

    #[test]
    // SolverOptions is #[non_exhaustive]: mutation is the only way to flip
    // `presolve` (same workaround as qp/ipm_solver/core precedent).
    #[allow(clippy::field_reassign_with_default)]
    fn step12_bound_aware_keeps_row_with_small_residual_on_unbounded_var() {
        // Sentinel (reviewer's P1 repro): eliminating r0/r1 from r2 leaves a
        // 1e-10 residual coefficient on unbounded `w`. The coefficient-only
        // rank test called that dependent and removed the row, turning a
        // mathematically bounded LP (r0 + r1 - r2 forces w = 0, oracle opt 0)
        // into a truly unbounded reduced problem whose Err(Unbounded)
        // bypasses the postsolve feasibility check. The bound-aware
        // criterion keeps the row because |a| * range_w is infinite.
        // NOTE: the end-to-end Optimal-0 check lives in
        // `step12_bound_aware_scaled_equivalent_solves_optimal_zero` — on
        // THIS exact LP the revised simplex reports Unbounded for BOTH
        // presolve sides (a 1e-10 entering column is below PIVOT_TOL=1e-8,
        // an independent simplex limitation outside step12), so the
        // step12-level assertions below are the fail-on-revert evidence here.
        let mut st = reviewer_state(INF);
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(
            !st.removed_rows.iter().any(|&r| r),
            "residual 1e-10 on an unbounded variable must keep the row"
        );
        assert!(count_dependent(&st).is_empty());
        let lp = reviewer_lp();
        let on = run_presolve_with_flags(&lp, None, 3, None, PresolveFlags::default()).unwrap();
        let off = run_presolve_with_flags(
            &lp,
            None,
            3,
            None,
            PresolveFlags {
                enable_dependent_eq: false,
                ..PresolveFlags::default()
            },
        )
        .unwrap();
        assert_eq!(
            on.reduced_problem.num_constraints, off.reduced_problem.num_constraints,
            "step12 must not drop the r2 row through the full driver either"
        );
        // Whatever the simplex's status on this sub-pivot-tolerance LP,
        // step12 must not make its answer differ from presolve-off.
        let r_on = solve_lp_with(&lp, &SolverOptions::default());
        let mut r_off_opts = SolverOptions::default();
        r_off_opts.presolve = false;
        let r_off = solve_lp_with(&lp, &r_off_opts);
        assert_eq!(
            r_on.status, r_off.status,
            "step12 must preserve solve-status invariance on the reviewer LP"
        );
    }

    #[test]
    fn step12_bound_aware_scaled_equivalent_solves_optimal_zero() {
        // Same feasible set as the reviewer's LP with r2 scaled by 1e8 (exact
        // row scaling; residual coefficient 1e-2 stays far below the
        // rank tolerance *relative* to the 4e8 row scale, and range_w is
        // still infinite). With the bound-aware criterion the row survives
        // presolve and the simplex — now able to see the 1e-2 entering
        // column — proves the LP bounded: Optimal with objective 0 (oracle:
        // w = 0 forced, x = y = z = w = 0 feasible). Reverting to the
        // coefficient-only test removes r2, the reduced LP is TRULY
        // unbounded along w, and both assertions below fail with Unbounded.
        let a = CscMatrix::from_triplets(
            &[0, 0, 0, 1, 1, 1, 2, 2, 2, 2],
            &[0, 1, 2, 0, 1, 2, 0, 1, 2, 3],
            &[1.0, -1.0, 1.0, 1.0, -2.0, 3.0, 2e8, -3e8, 4e8, 1e-2],
            3,
            4,
        )
        .unwrap();
        let lp = LpProblem::new_general(
            vec![0.0, 0.0, 0.0, -1.0],
            a,
            vec![0.0, 0.0, 0.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 4],
            None,
        )
        .unwrap();
        let on = run_presolve_with_flags(&lp, None, 3, None, PresolveFlags::default()).unwrap();
        let off = run_presolve_with_flags(
            &lp,
            None,
            3,
            None,
            PresolveFlags {
                enable_dependent_eq: false,
                ..PresolveFlags::default()
            },
        )
        .unwrap();
        assert_eq!(
            on.reduced_problem.num_constraints, off.reduced_problem.num_constraints,
            "row-scaled reviewer LP: step12 must keep r2 (unbounded-variable residual)"
        );
        let res = solve_lp_with(&lp, &SolverOptions::default());
        assert_eq!(
            res.status,
            SolveStatus::Optimal,
            "bounded LP (w forced to 0) must solve Optimal, not {:?}",
            res.status
        );
        assert!(
            res.objective.abs() < 1e-6,
            "oracle opt = 0, got {}",
            res.objective
        );
        assert!(
            res.solution[3].abs() < 1e-6,
            "r2 forces w = 0, got w = {}",
            res.solution[3]
        );
    }

    #[test]
    fn step12_preserves_exact_objective_on_a_bounded_residual_variable() {
        // r2 - r0 - r1 gives 1e-10 w = 0. Thus min -w is zero.
        // Without r2, (0,0,0,1) would be feasible with objective -1.
        let mut st = reviewer_state(1.);
        let lost_point = [0., 0., 0., 1.];
        assert_eq!(st.c[3] * lost_point[3], -1.);
        step12_dependent_equations(&mut st, None).unwrap();
        let violates = |i| {
            st.active_row_entries(i)
                .iter()
                .map(|&(j, v)| v * lost_point[j])
                .sum::<f64>()
                != st.b[i]
        };
        assert!((0..3).any(|i| !st.removed_rows[i] && violates(i)));
        assert!(count_dependent(&st).is_empty());
    }

    #[test]
    fn step12_one_ulp_rhs_disagreement_is_not_dependence() {
        let mut st = lp3x3(vec![0.; 3], vec![2., 3., 5f64.next_up()]);
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(count_dependent(&st).is_empty());
    }

    #[test]
    fn step12_rounded_normalization_or_multiplication_cannot_prove_dependence() {
        let eps = 2f64.powi(-27);
        // Determinants are respectively -2^-54 and +2^-54.
        for vals in [[3., 1., 1., 1. / 3.], [1., 1. - eps, 1. + eps, 1.]] {
            let mut st = make_state(
                vec![0.; 2],
                &[0, 0, 1, 1],
                &[0, 1, 0, 1],
                &vals,
                2,
                2,
                vec![0.; 2],
                vec![ConstraintType::Eq; 2],
                vec![(0., INF); 2],
            );
            step12_dependent_equations(&mut st, None).unwrap();
            assert!(count_dependent(&st).is_empty(), "{vals:?}");
        }
    }

    #[test]
    fn step12_lost_unit_during_subtraction_cannot_justify_deletion() {
        // r2 - 2^54 r0 + 2^54 r1 = z, but rounding 1-2^54 loses the unit.
        let n = 2f64.powi(54);
        let mut st = make_state(
            vec![0.; 3],
            &[0, 0, 1, 1, 2, 2, 2],
            &[0, 2, 1, 2, 0, 1, 2],
            &[1., 1., 1., 1., n, -n, 1.],
            3,
            3,
            vec![0.; 3],
            vec![ConstraintType::Eq; 3],
            vec![(0., INF); 3],
        );
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(count_dependent(&st).is_empty());
    }

    #[test]
    fn step12_work_budget_uses_factor_and_abs_cap() {
        // Factor branch: small rows budget at 8x their nnz.
        assert!(!work_over_budget(8 * 3, 3));
        assert!(work_over_budget(8 * 3 + 1, 3));
        // Abs-cap branch: long rows are still capped at DEP_EQ_ABS_WORK_CAP=4096.
        assert!(!work_over_budget(4096, 100_000));
        assert!(work_over_budget(4097, 100_000));
    }

    fn driver_lp() -> LpProblem {
        // Every Eq row has nnz >= 3: steps 2/6 cannot touch it, no pair is
        // parallel, so ONLY step12 can reduce this LP.
        // r0: x0+x1+x2 = 3; r1: x0+x2+x3 = 4; r2: 2x0+x1+2x2+x3 = 7 (= r0+r1).
        let a = CscMatrix::from_triplets(
            &[0, 0, 0, 1, 1, 1, 2, 2, 2, 2],
            &[0, 1, 2, 0, 2, 3, 0, 1, 2, 3],
            &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0],
            3,
            4,
        )
        .unwrap();
        LpProblem::new_general(
            vec![1.0, 0.0, 0.0, 0.0],
            a,
            vec![3.0, 4.0, 7.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 4],
            None,
        )
        .unwrap()
    }

    #[test]
    fn step12_flag_gate_reduces_row_count_only_when_enabled() {
        let lp = driver_lp();
        let on = run_presolve_with_flags(&lp, None, 3, None, PresolveFlags::default()).unwrap();
        let off = run_presolve_with_flags(
            &lp,
            None,
            3,
            None,
            PresolveFlags {
                enable_dependent_eq: false,
                ..PresolveFlags::default()
            },
        )
        .unwrap();
        assert_eq!(
            off.reduced_problem.num_constraints, 3,
            "with the flag off no step here can touch the LP (baseline)"
        );
        assert_eq!(
            on.reduced_problem.num_constraints, 2,
            "flag on must drop the dependent row (r2 = r0 + r1)"
        );
    }

    #[test]
    fn step12_e2e_solve_satisfies_removed_row_and_zeroes_its_dual() {
        // Oracle (hand-computed): min x0 s.t. the driver_lp rows, x >= 0.
        // r2 is redundant, so x0 >= 0 and x0 = 0 is attainable
        // (x = (0, 3, 0, 4) or the basis-equivalent the simplex picks): opt = 0.
        let lp = driver_lp();
        let res = solve_lp_with(&lp, &SolverOptions::default());
        assert_eq!(res.status, SolveStatus::Optimal);
        assert!(
            res.objective.abs() < 1e-6,
            "optimal objective must be 0, got {}",
            res.objective
        );
        // Primal: the REMOVED dependent row must still hold after postsolve.
        let mut ax = [0.0f64; 3];
        for j in 0..4 {
            let (rows, vals) = lp.a.column(j);
            for (k, &row) in rows.iter().enumerate() {
                ax[row] += vals[k] * res.solution[j];
            }
        }
        for i in 0..3 {
            assert!(
                (ax[i] - lp.b[i]).abs() < 1e-6,
                "row {i} violated after postsolve: Ax={} b={}",
                ax[i],
                lp.b[i]
            );
        }
        // Dual of the rank-removed row must be exactly 0 (postsolve contract).
        assert!(
            res.dual_solution[2].abs() < 1e-9,
            "dual of dependent removed row must be 0, got {}",
            res.dual_solution[2]
        );
        assert!(
            res.postsolve_dfeas.unwrap_or(f64::INFINITY) <= 1e-6,
            "postsolve dual must be feasible, got {:?}",
            res.postsolve_dfeas
        );
    }

    #[test]
    // SolverOptions is #[non_exhaustive]: mutation is the only way to flip
    // `presolve` (same workaround as `step12_bound_aware_...` precedent).
    #[allow(clippy::field_reassign_with_default)]
    fn step12_rhs_rounding_model_rejects_inconsistent_1e12_rhs() {
        // Sentinel (F2 repro): min -z, x,y,z >= 0,
        //   r0:  x -  y +  z =  1e12
        //   r1:  x - 2y + 3z = -1e12
        //   r2: 2x - 3y + 4z =  1
        // Oracle: r0 + r1 - r2 gives 0 = -1, so the system is Infeasible.
        // Reducing r2 against r0/r1 cancels the matrix EXACTLY and leaves
        // b_acc = 1.0 over an accumulated RHS scale of ~4e12. The old
        // `1e-9 * (1 + rhs_scale)` limit (~4000) called that consistent,
        // removed r2, and the reduced LP is truly Unbounded along (1,2,1) —
        // a status that bypasses postsolve acceptance, so the user silently
        // got Unbounded for an Infeasible LP. The rounding-error model
        // (`rhs_rounding_bound`) bounds |b_acc| at ~7e-3 on this scale, so
        // the row survives and the simplex reports the truth. Reverting the
        // RHS threshold flips every ON-side assertion below to Unbounded.
        let st = make_state(
            vec![0.0, 0.0, -1.0],
            &[0, 0, 0, 1, 1, 1, 2, 2, 2],
            &[0, 1, 2, 0, 1, 2, 0, 1, 2],
            &[1.0, -1.0, 1.0, 1.0, -2.0, 3.0, 2.0, -3.0, 4.0],
            3,
            3,
            vec![1e12, -1e12, 1.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 3],
        );
        let mut st = st;
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(
            !st.removed_rows.iter().any(|&r| r),
            "residual 1.0 over scale 4e12 is ~2 orders above the rounding bound; \
             the row must survive (step12 must not call this RHS consistent)"
        );
        assert!(count_dependent(&st).is_empty());

        let a = CscMatrix::from_triplets(
            &[0, 0, 0, 1, 1, 1, 2, 2, 2],
            &[0, 1, 2, 0, 1, 2, 0, 1, 2],
            &[1.0, -1.0, 1.0, 1.0, -2.0, 3.0, 2.0, -3.0, 4.0],
            3,
            3,
        )
        .unwrap();
        let lp = LpProblem::new_general(
            vec![0.0, 0.0, -1.0],
            a,
            vec![1e12, -1e12, 1.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 3],
            None,
        )
        .unwrap();
        let on = run_presolve_with_flags(&lp, None, 3, None, PresolveFlags::default()).unwrap();
        let off = run_presolve_with_flags(
            &lp,
            None,
            3,
            None,
            PresolveFlags {
                enable_dependent_eq: false,
                ..PresolveFlags::default()
            },
        )
        .unwrap();
        assert_eq!(
            on.reduced_problem.num_constraints, off.reduced_problem.num_constraints,
            "step12 must keep the inconsistent row through the full driver too"
        );
        let res_on = solve_lp_with(&lp, &SolverOptions::default());
        assert_eq!(
            res_on.status,
            SolveStatus::Infeasible,
            "oracle: r0 + r1 - r2 forces 0 = -1, got {:?}",
            res_on.status
        );
        let mut off_opts = SolverOptions::default();
        off_opts.presolve = false;
        let res_off = solve_lp_with(&lp, &off_opts);
        assert_eq!(
            res_off.status,
            SolveStatus::Infeasible,
            "presolve-off agrees with the hand oracle, got {:?}",
            res_off.status
        );
    }

    #[test]
    // SolverOptions is #[non_exhaustive]: mutation is the only way to flip
    // `presolve` (same workaround as `step12_bound_aware_...` precedent).
    #[allow(clippy::field_reassign_with_default)]
    fn step12_exact_witness_registration_solves_f3_repro_optimal_zero() {
        // Sentinel (F3 repro): min -w, x,y,z,w >= 0,
        //   r0: 1e8*x - 1e8*y + 0.01*w = 0
        //   r1: x - 2y + z = 0
        //   r2: 2x - 3y + z = 0
        // Oracle: r2 - r1 gives x = y; r0 then forces 0.01*w = 0, so w = 0
        // is the optimum (objective 0, attained at the origin) — bounded.
        // The old registration truncated r0's witness to {x:1, y:-1}: the
        // 0.01/1e8 = 1e-10 entry sat below the cut (rank tol 1e-9 × row
        // scale 1e8 → 0.1), so against that mangled witness the exactly
        // independent r2 reduced to zero and was removed — the reduced LP
        // is truly Unbounded along w. Exact registration keeps the 1e-10
        // coefficient, r2's reduction leaves a -1e-10 residual on the
        // unbounded w column, and `removal_effect_bounded` fails open.
        // Reverting exact registration flips every assertion below to Unbounded.
        let st = make_state(
            vec![0.0, 0.0, 0.0, -1.0],
            &[0, 0, 0, 1, 1, 1, 2, 2, 2],
            &[0, 1, 3, 0, 1, 2, 0, 1, 2],
            &[1e8, -1e8, 0.01, 1.0, -2.0, 1.0, 2.0, -3.0, 1.0],
            3,
            4,
            vec![0.0, 0.0, 0.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 4],
        );
        let mut st = st;
        step12_dependent_equations(&mut st, None).unwrap();
        assert!(
            !st.removed_rows.iter().any(|&r| r),
            "r2 is exactly independent (w coefficient of r0 must be in its \
             witness span); no row may be removed on this LP"
        );
        assert!(count_dependent(&st).is_empty());

        let a = CscMatrix::from_triplets(
            &[0, 0, 0, 1, 1, 1, 2, 2, 2],
            &[0, 1, 3, 0, 1, 2, 0, 1, 2],
            &[1e8, -1e8, 0.01, 1.0, -2.0, 1.0, 2.0, -3.0, 1.0],
            3,
            4,
        )
        .unwrap();
        let lp = LpProblem::new_general(
            vec![0.0, 0.0, 0.0, -1.0],
            a,
            vec![0.0, 0.0, 0.0],
            vec![ConstraintType::Eq; 3],
            vec![(0.0, INF); 4],
            None,
        )
        .unwrap();
        let on = run_presolve_with_flags(&lp, None, 3, None, PresolveFlags::default()).unwrap();
        let off = run_presolve_with_flags(
            &lp,
            None,
            3,
            None,
            PresolveFlags {
                enable_dependent_eq: false,
                ..PresolveFlags::default()
            },
        )
        .unwrap();
        assert_eq!(
            on.reduced_problem.num_constraints, off.reduced_problem.num_constraints,
            "step12 must keep r2 (its reduction residual sits on unbounded w)"
        );
        let res_on = solve_lp_with(&lp, &SolverOptions::default());
        let mut off_opts = SolverOptions::default();
        off_opts.presolve = false;
        let res_off = solve_lp_with(&lp, &off_opts);
        assert_eq!(
            res_on.status,
            SolveStatus::Optimal,
            "w = 0 is forced (bounded LP), ON got {:?}",
            res_on.status
        );
        assert_eq!(
            res_off.status,
            SolveStatus::Optimal,
            "presolve-off oracle status",
        );
        assert!(
            res_on.objective.abs() < 1e-6 && res_off.objective.abs() < 1e-6,
            "oracle opt = 0, got ON={} OFF={}",
            res_on.objective,
            res_off.objective
        );
        assert!(
            res_on.solution[3].abs() < 1e-6,
            "r0 + (r2 - r1) forces w = 0, got w = {}",
            res_on.solution[3]
        );
    }
}

#[test]
fn step12_proves_the_input_identity_before_substitution() {
    use super::driver::run_presolve_with_flags;
    use super::state::PresolveFlags;
    // (z+y+w=3) + (x+y=2) - (z+x=1) gives 2y+w=4. A tiny
    // additional x coefficient survives in the original system.
    for extra in [0., f64::EPSILON / 8.] {
        // Triplet assembly would drop the sub-tolerance coefficient.
        let a = CscMatrix::from_raw_parts(
            4,
            4,
            vec![0, 2, 5, 8, 10],
            vec![0, 1, 0, 1, 2, 1, 2, 3, 1, 3],
            vec![1., 1., 1., extra, 1., 1., 1., 2., 1., 1.],
        );
        assert_eq!(a.mat_vec_mul(&[0., 1., 0., 0.]).unwrap()[1], extra);
        let lp = LpProblem::new_general(
            vec![0.; 4],
            a,
            vec![1., 3., 2., 4.],
            vec![ConstraintType::Eq; 4],
            vec![(0., f64::INFINITY); 4],
            None,
        )
        .unwrap();
        let result = run_presolve_with_flags(&lp, None, 1, None, PresolveFlags::default()).unwrap();
        let dependent = result
            .postsolve_stack
            .iter()
            .filter(|s| matches!(s, PostsolveStep::DependentEquation { .. }))
            .count();
        assert_eq!(dependent, usize::from(extra == 0.));
    }
}

#[test]
fn step12_matches_only_exact_augmented_residuals() {
    // x=2^54 and x=1 leave the same constant as y=2^54 and y=1.
    // A binary64 subtraction loses the unit, hiding a change from 1 to 0.
    let big = 2_f64.powi(54);
    for last in [1., 0.] {
        let mut st = make_state(
            vec![0.; 2],
            &[0, 1, 2, 3],
            &[0, 0, 1, 1],
            &[1.; 4],
            4,
            2,
            vec![big, 1., big, last],
            vec![ConstraintType::Eq; 4],
            vec![(0., f64::INFINITY); 2],
        );
        super::dependent_eq::step12_dependent_equations(&mut st, None).unwrap();
        assert_eq!(st.removed_rows, [false, false, false, last == 1.]);
    }
}
