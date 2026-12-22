use super::*;
use crate::problem::LpProblem;
use otspot_num::sparse::CscMatrix;

fn state(vals: [f64; 4], b: [f64; 2], sense: ConstraintType) -> PresolveState {
    let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &vals, 2, 2).unwrap();
    let lp = LpProblem::new_general(
        vec![1., 1.],
        a,
        b.to_vec(),
        vec![sense; 2],
        vec![(0., f64::INFINITY); 2],
        None,
    )
    .unwrap();
    PresolveState::from_problem(&lp)
}

#[test]
fn lp_independent_equations_with_one_ulp_pivot_gap_are_not_inconsistent() {
    // Both equations hold at (0,2^52), but removing one admits (2^52,0).
    let n = 2f64.powi(52);
    let mut st = state(
        [1., 1., 1., 1f64.next_up()],
        [n, n + 1.],
        ConstraintType::Eq,
    );
    step9_parallel_row(&mut st, Default::default()).unwrap();
    assert_eq!(st.removed_rows, [false, false]);
    assert!(st.postsolve_stack.is_empty());
}

#[test]
fn lp_same_lhs_distinct_rhs_cannot_be_rounded_to_an_equality() {
    let mut st = state([1.; 4], [1., 1f64.next_up()], ConstraintType::Eq);
    assert_eq!(
        step9_parallel_row(&mut st, Default::default()),
        Err(PresolveStatus::Infeasible)
    );
    assert_eq!(st.removed_rows, [false, false]);
}

#[test]
fn lp_column_unit_cost_gap_accumulates_to_one() {
    // x+y=2^34. The cheaper y achieves 2^34. Fixing y to zero costs one more.
    let n = 2f64.powi(34);
    let mut st = state([1.; 4], [n, n], ConstraintType::Eq);
    st.c[0] += 1. / n;
    assert_eq!(st.c[0] * n - n, 1.);
    let mut fixed = 0;
    step10_dup_dom_col(&mut st, &mut fixed, Default::default()).unwrap();
    assert_eq!(st.bounds, [(0., 0.), (0., f64::INFINITY)]);
    assert_eq!(fixed, 1);
}

#[test]
fn lp_column_one_ulp_residual_prevents_absorption() {
    let n = 2f64.powi(52);
    let mut st = state(
        [1., 1., 1., 1f64.next_up()],
        [n, n + 1.],
        ConstraintType::Eq,
    );
    let mut fixed = 0;
    step10_dup_dom_col(&mut st, &mut fixed, Default::default()).unwrap();
    assert_eq!(fixed, 0);
    assert!(st.postsolve_stack.is_empty());
}

#[test]
fn lp_proportional_pair_needs_matching_direction_and_unlimited_capacity() {
    let mut st = state([1., 1., -2., -2.], [2., -1.], ConstraintType::Le);
    step9_parallel_row(&mut st, Default::default()).unwrap();
    assert_eq!(st.removed_rows, [false, false]);
    st.bounds.fill((0., 1.));
    let mut fixed = 0;
    step10_dup_dom_col(&mut st, &mut fixed, Default::default()).unwrap();
    assert_eq!(fixed, 0);
    let mut mixed = state([1.; 4], [1., 1.], ConstraintType::Le);
    mixed.constraint_types[1] = ConstraintType::Ge;
    step9_parallel_row(&mut mixed, Default::default()).unwrap();
    assert_eq!(mixed.removed_rows, [false, false]);
}

#[test]
fn lp_compensated_rhs_is_not_a_proven_duplicate() {
    let mut st = state([1.; 4], [1.; 2], ConstraintType::Le);
    st.sub_rhs(1, 2f64.powi(-55), 1.);
    assert_eq!(st.b, [1.; 2]);
    assert_ne!(st.b_dd[1].lo(), 0.);
    step9_parallel_row(&mut st, Default::default()).unwrap();
    assert_eq!(st.removed_rows, [false, false]);
}

#[test]
fn lp_order_uses_exact_cross_products_even_when_rounded_rhs_ties() {
    let n = 2f64.powi(27);
    // (n+1)/n < n/(n-1) since (n+1)(n-1)=n²-1.
    // Put the looser row first to distinguish strict ordering from a tie.
    let mut st = state([n - 1., n - 1., n, n], [n, n + 1.], ConstraintType::Le);
    step9_parallel_row(&mut st, Default::default()).unwrap();
    assert_eq!(st.removed_rows, [true, false]);
    assert!(matches!(
        st.postsolve_stack.as_slice(),
        [PostsolveStep::RedundantConstraint { orig_row: 0 }]
    ));
}

#[test]
fn lp_strongest_survivor_is_invariant_under_row_permutation_and_rescaling() {
    for order in [[0, 1, 2], [2, 1, 0], [1, 2, 0]] {
        let mut vals = vec![];
        let mut rhs = vec![];
        for i in order {
            let scale = [1., 8., 0.25][i];
            vals.extend([scale, -2. * scale]);
            rhs.push(scale * [3., 1., 2.][i]);
        }
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1, 2, 2], &[0, 1, 0, 1, 0, 1], &vals, 3, 2)
            .unwrap();
        let lp = LpProblem::new(vec![0.; 2], a, rhs).unwrap();
        let mut st = PresolveState::from_problem(&lp);
        step9_parallel_row(&mut st, Default::default()).unwrap();
        assert_eq!(st.removed_rows, order.map(|i| i != 1));
        assert_eq!(st.postsolve_stack.len(), 2);
    }
}

#[test]
fn lp_dominance_respects_live_cancel_during_index_build() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Cancel(AtomicUsize);
    impl otspot_num::kkt::Cancellation for Cancel {
        fn is_cancelled(&self) -> bool {
            self.0.fetch_add(1, Ordering::Relaxed) >= 1
        }
    }
    let signal = Cancel(AtomicUsize::new(0));
    let control = SolveControl {
        cancel: Some(&signal),
        deadline: None,
    };
    let mut st = state([1.; 4], [1.; 2], ConstraintType::Le);
    step9_parallel_row(&mut st, control).unwrap();
    assert_eq!(signal.0.swap(0, Ordering::Relaxed), 2);
    let mut fixed = 0;
    step10_dup_dom_col(&mut st, &mut fixed, control).unwrap();
    assert_eq!(signal.0.load(Ordering::Relaxed), 2);
    assert_eq!(fixed, 0);
    assert_eq!(st.removed_rows, [false, false]);
    assert!(st.postsolve_stack.is_empty());
}

#[test]
fn lp_substitution_rounding_is_not_an_equality_contradiction() {
    // 3z=1, x+y+w-z=0, 3(x+y+w)=1. x=z=1/3, y=w=0 is feasible.
    let a = CscMatrix::from_triplets(
        &[0, 1, 1, 1, 1, 2, 2, 2],
        &[3, 0, 1, 2, 3, 0, 1, 2],
        &[3., 1., 1., 1., -1., 3., 3., 3.],
        3,
        4,
    )
    .unwrap();
    let p = LpProblem::new_general(
        vec![0.; 4],
        a,
        vec![1., 0., 1.],
        vec![ConstraintType::Eq; 3],
        vec![(0., f64::INFINITY); 4],
        None,
    )
    .unwrap();
    let flags = crate::presolve::PresolveFlags {
        enable_parallel_row: true,
        ..crate::presolve::PresolveFlags::all_off()
    };
    let result = crate::presolve::run_presolve_with_flags(&p, None, 1, None, flags);
    assert!(result.is_ok());
}

#[test]
fn lp_rounded_coefficient_update_is_not_a_column_certificate() {
    // x+y=1 and (1+2^-55)x+y=1 require x=0, y=1 even when x is cheaper.
    let mut st = state([1.; 4], [1.; 2], ConstraintType::Eq);
    st.c[0] = 0.;
    st.add_to_entry(1, 0, 2f64.powi(-55));
    assert_eq!(st.coeff(1, 0), 1.);
    let mut fixed = 0;
    step10_dup_dom_col(&mut st, &mut fixed, Default::default()).unwrap();
    assert_eq!(fixed, 0);
    assert_eq!(st.bounds, [(0., f64::INFINITY); 2]);
}
