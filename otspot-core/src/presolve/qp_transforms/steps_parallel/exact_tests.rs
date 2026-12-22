use super::*;
use crate::problem::ConstraintType;
use otspot_num::sparse::CscMatrix;

fn qp(vals: [f64; 4], b: [f64; 2], sense: ConstraintType) -> QpProblem {
    let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &vals, 2, 2).unwrap();
    let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2., 2.], 2, 2).unwrap();
    QpProblem::new(
        q,
        vec![0.; 2],
        a,
        b.to_vec(),
        vec![(0., f64::INFINITY); 2],
        vec![sense; 2],
    )
    .unwrap()
}

#[test]
fn qp_tighter_inequality_survives_even_one_ulp_apart() {
    for (sense, rhs) in [
        (ConstraintType::Le, 1f64.next_down()),
        (ConstraintType::Ge, 1f64.next_up()),
    ] {
        let p = qp([1.; 4], [1., rhs], sense);
        let mut ws = Workspace::from_problem(&p);
        assert!(step8_parallel_row(&p, &mut ws, &SolverOptions::default()).is_ok());
        assert_eq!(ws.removed_rows, [true, false]);
    }
}

#[test]
fn qp_nearly_parallel_rows_still_constrain_distinct_points() {
    let n = 2f64.powi(52);
    let p = qp(
        [1., 1., 1., 1f64.next_up()],
        [n, n + 1.],
        ConstraintType::Eq,
    );
    let mut ws = Workspace::from_problem(&p);
    assert!(step8_parallel_row(&p, &mut ws, &SolverOptions::default()).is_ok());
    assert_eq!(ws.removed_rows, [false, false]);
}

#[test]
fn qp_pending_rhs_compensation_prevents_deletion() {
    let p = qp([1.; 4], [1.; 2], ConstraintType::Le);
    let mut ws = Workspace::from_problem(&p);
    ws.b_comp[1] = -f64::EPSILON;
    assert!(step8_parallel_row(&p, &mut ws, &SolverOptions::default()).is_ok());
    assert_eq!(ws.removed_rows, [false, false]);
}

#[test]
fn qp_subnormal_terms_are_not_deleted_by_ratio_underflow() {
    let p = qp([1.; 4], [1.; 2], ConstraintType::Le);
    let mut ws = Workspace::from_problem(&p);
    for i in 0..2 {
        ws.row_entries[i] = vec![(0, f64::MAX), (1, f64::from_bits((i + 1) as u64))];
    }
    assert!(step8_parallel_row(&p, &mut ws, &SolverOptions::default()).is_ok());
    assert_eq!(ws.removed_rows, [false, false]);
}
