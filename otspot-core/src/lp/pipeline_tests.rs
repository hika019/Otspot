use super::*;
use crate::problem::ConstraintType;
use crate::qp::{solve_qp_with, QpProblem};
use otspot_num::sparse::CscMatrix;

fn solve_both(lp: &LpProblem, presolve: bool) -> [SolverResult; 2] {
    let mut qp = QpProblem::new(
        CscMatrix::new(lp.num_vars, lp.num_vars),
        lp.c.clone(),
        (*lp.a).clone(),
        lp.b.clone(),
        lp.bounds.clone(),
        lp.constraint_types.clone(),
    )
    .unwrap();
    qp.obj_offset = lp.obj_offset;
    let opts = SolverOptions {
        presolve,
        ..Default::default()
    };
    let direct = solve_lp_with(lp, &opts);
    let forwarded = solve_qp_with(&qp, &opts);
    assert_eq!(direct.stats.route, SolveRoute::LpDirect);
    assert_eq!(forwarded.stats.route, SolveRoute::LpForwardedFromQp);
    [direct, forwarded]
}

#[test]
fn lp_pipeline_never_exports_reduced_ray() {
    // x0 = 5 and x1 = x2 = x3 = t >= 0 is feasible with objective -3t.
    let a = CscMatrix::from_triplets(
        &[0, 1, 1, 1, 2, 2, 3, 3],
        &[0, 0, 1, 2, 2, 3, 3, 1],
        &[1., 1., 1., -1., 1., -1., 1., -1.],
        4,
        4,
    )
    .unwrap();
    let lp = LpProblem::new_general(
        vec![0., -1., -1., -1.],
        a,
        vec![5., 6., 1., 1.],
        vec![
            ConstraintType::Eq,
            ConstraintType::Le,
            ConstraintType::Le,
            ConstraintType::Le,
        ],
        vec![(0., f64::INFINITY); 4],
        None,
    )
    .unwrap();
    let reduced = crate::presolve::run_presolve(&lp, None).unwrap();
    assert_eq!(reduced.reduced_problem.num_vars, 3);
    for result in solve_both(&lp, true) {
        assert_eq!(result.status, SolveStatus::Unbounded);
        assert!(
            result.ray_certificate.is_none(),
            "{:?}",
            result.ray_certificate
        );
        assert!(result.solution.is_empty());
    }
    for result in solve_both(&lp, false) {
        assert_eq!(result.status, SolveStatus::Unbounded);
        let cert = result.ray_certificate.expect("verified original-space ray");
        let x = cert.base_point;
        let d = cert.direction;
        assert_eq!((x.len(), d.len()), (4, 4));
        assert_eq!((x[0], d[0]), (5., 0.));
        assert!(x.iter().all(|&v| v >= 0.) && d.iter().all(|&v| v >= 0.));
        for (i, j) in [(1, 2), (2, 3), (3, 1)] {
            assert!(x[i] - x[j] <= 1.);
            assert!(d[i] <= d[j]);
        }
        assert!(d[1] + d[2] + d[3] > 0.);
    }
}

#[test]
fn lp_pipeline_restores_cost_and_fixed_column_once() {
    // x=2, y+z>=3, cost 4x+y+2z+7 >= 18. Equality requires y=3,z=0.
    let a = CscMatrix::from_triplets(&[0, 0, 0], &[0, 1, 2], &[1., 1., 1.], 1, 3).unwrap();
    let mut lp = LpProblem::new_general(
        vec![4., 1., 2.],
        a,
        vec![5.],
        vec![ConstraintType::Ge],
        vec![(2., 2.), (0., 10.), (0., 10.)],
        None,
    )
    .unwrap();
    lp.obj_offset = 7.;
    let reduced = crate::presolve::run_presolve(&lp, None).unwrap();
    assert!(reduced.was_reduced);
    for result in solve_both(&lp, true) {
        assert_eq!(result.status, SolveStatus::Optimal);
        assert_eq!(result.solution, [2., 3., 0.]);
        assert_eq!(result.objective, 18.);
    }
}

#[test]
fn lp_pipeline_rejects_failed_or_nonfinite_recovery_and_retains_stop_point() {
    use crate::presolve::transforms::PresolveResult;
    use otspot_num::{ScopeBudget, SolveContext};
    let lp = LpProblem::new_general(
        vec![1.],
        CscMatrix::identity(1),
        vec![2.],
        vec![ConstraintType::Eq],
        vec![(0., 3.)],
        None,
    )
    .unwrap();
    let map = PresolveResult::no_reduction(&lp);
    let assess = |solution: Vec<f64>, objective: f64, options: &SolverOptions| {
        let raw = SolverResult {
            status: SolveStatus::Optimal,
            iterations: 7,
            solution,
            objective,
            dual_solution: vec![1.],
            reduced_costs: vec![0.],
            ..Default::default()
        };
        pipeline::Reduced {
            raw,
            map: &map,
            original: &lp,
            timing: Default::default(),
        }
        .assess(options, false)
        .result
    };
    let opts = SolverOptions::default();
    assert_eq!(assess(vec![2.], 2., &opts).status, SolveStatus::Optimal);
    for (x, obj) in [
        (vec![], 2.),
        (vec![f64::NAN], 2.),
        (vec![2.], f64::INFINITY),
    ] {
        let r = assess(x, obj, &opts);
        assert_eq!(r.status, SolveStatus::NumericalError);
        assert_eq!(r.iterations, 7);
        assert!(r.solution.is_empty());
    }
    let parent = SolveContext::root(ScopeBudget::new().with_worker_limit(2).with_work_limit(1));
    let projected = opts.with_context(&parent).unwrap();
    parent.charge_work(1).unwrap();
    for expected in [SolveStatus::MaxIterations, SolveStatus::Timeout] {
        if expected == SolveStatus::Timeout {
            parent.cancel();
        }
        let r = assess(vec![1.], 1., &projected);
        assert_eq!(r.status, expected);
        assert_eq!(r.solution, [1.]);
        assert_eq!(r.iterations, 7);
        assert_eq!(parent.work_used(), 1);
        assert_eq!(r.stats.deadline_triggered, expected == SolveStatus::Timeout);
    }
    let mut failed = SolverResult {
        status: SolveStatus::ResourceExhausted,
        ..Default::default()
    };
    pipeline::project_stop(&mut failed, &projected);
    assert_eq!(failed.status, SolveStatus::Timeout);
    assert!(failed.stats.deadline_triggered);
}
