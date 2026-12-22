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

fn rounded_fixed_equations(opposites: bool) -> QpProblem {
    let mut rows = vec![];
    let mut cols = vec![];
    let mut vals = vec![];
    let mut b = vec![];
    let base: &[[f64; 3]] = if opposites {
        &[[1., 1., 1.], [1., -1., 1.], [3., 1., 3.]]
    } else {
        &[[1., 1., 1.], [3., 3., 3.]]
    };
    for row in base {
        for s in [1., -1.].into_iter().take(if opposites { 2 } else { 1 }) {
            for (j, &v) in row.iter().enumerate() {
                rows.push(b.len());
                cols.push(j);
                vals.push(s * v);
            }
            b.push(0.);
        }
    }
    let q = CscMatrix::from_triplets(&[0, 1, 2], &[0, 1, 2], &[1.; 3], 3, 3).unwrap();
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, b.len(), 3).unwrap();
    let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 3];
    bounds[2] = (0.1, 0.1);
    let sense = if opposites {
        ConstraintType::Le
    } else {
        ConstraintType::Eq
    };
    QpProblem::new(q, vec![0.; 3], a, b.clone(), bounds, vec![sense; b.len()]).unwrap()
}

#[test]
fn qp_substitution_rounding_is_not_an_equality_contradiction() {
    // (-z,0,z) satisfies both equations for every real z, including binary64 0.1.
    let p = rounded_fixed_equations(false);
    let result = crate::presolve::run_qp_presolve_phase1(&p, &SolverOptions::default());
    assert_eq!(
        result.presolve_status,
        crate::presolve::qp_transforms::QpPresolveStatus::Feasible
    );
}

#[test]
fn qp_substitution_rounding_is_not_a_rank_contradiction() {
    // The third equation is twice the first plus the second before z is fixed.
    let p = rounded_fixed_equations(true);
    for use_ruiz_scaling in [false, true] {
        let opts = SolverOptions {
            use_ruiz_scaling,
            ..Default::default()
        };
        let first = crate::presolve::run_qp_presolve_phase1(&p, &opts);
        let result = crate::presolve::run_qp_presolve_phase2(first, &opts);
        assert_eq!(
            result.presolve_status,
            crate::presolve::qp_transforms::QpPresolveStatus::Feasible
        );
        assert_eq!(result.reduced.num_constraints, 6);
    }
}
