use super::*;
use crate::mip::{
    measure_strong_branch_scores, solve_mip_core, solve_relaxation_with_scaling_retry, MilpProblem,
    MipStats, MiqpProblem, PseudocostState,
};
use crate::problem::{node_model::NODE_COPIES, SolveStatus};
use std::sync::{atomic::AtomicBool, Arc, Barrier};

const FREE_UPPER: (f64, f64) = (0., f64::INFINITY);
const DOWN: [(f64, f64); 2] = [(0., 1.), FREE_UPPER];
const UP: [(f64, f64); 2] = [(2., f64::INFINITY), FREE_UPPER];

/// min y with y >= |x - 1.5|. Both children raise the LP bound by 0.5.
fn valley() -> MilpProblem {
    let a =
        CscMatrix::from_triplets(&[0, 1, 0, 1], &[0, 0, 1, 1], &[1., -1., -1., -1.], 2, 2).unwrap();
    MilpProblem::new(
        LpProblem::new(vec![0., 1.], a, vec![1.5, -1.5]).unwrap(),
        vec![0],
    )
    .unwrap()
}

fn check_lp(r: &SolverResult, x: f64) {
    assert_eq!(r.status, SolveStatus::Optimal);
    let y = (x - 1.5).abs();
    assert!((r.solution[0] - x).abs() < 1e-7);
    assert!((r.solution[1] - y).abs() < 1e-7);
    assert!((r.objective - y).abs() < 1e-7);
}

#[test]
fn serial_search_builds_one_private_model_across_both_children() {
    let p = valley();
    let config = MipConfig {
        tree_cuts: false,
        rins_enabled: false,
        rens_enabled: false,
        local_branching_enabled: false,
        ..Default::default()
    };
    NODE_COPIES.set(0);
    let (r, stats) = solve_mip_core(
        &p,
        &SolverOptions::default(),
        &config,
        vec![true, false],
        None,
    );
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - 0.5).abs() < 1e-7);
    assert!(stats.nodes_processed >= 3);
    assert_eq!(NODE_COPIES.get(), 1);
}

#[test]
fn branch_trials_retry_and_cancellation_leave_parent_box_intact() {
    let p = valley();
    let worker = Session::new(&p);
    let opts = SolverOptions {
        presolve: false,
        ..Default::default()
    };
    NODE_COPIES.set(0);
    let root = worker.solve(p.root_bounds(), &opts);
    check_lp(&root, 1.5);
    assert_eq!(NODE_COPIES.get(), 0);
    let mut stats = MipStats::default();
    let scores = measure_strong_branch_scores(
        &worker,
        p.root_bounds(),
        &root.solution,
        root.objective,
        &[0],
        &[(0, 0)].into(),
        &opts,
        None,
        &mut PseudocostState::new(1),
        &mut stats,
    );
    assert_eq!(stats.strong_branch_lp_solves, 2);
    assert!((scores[&0] - 0.5).abs() < 1e-7);
    assert_eq!(NODE_COPIES.get(), 1);
    // Inject a stop only into the fast attempt so the scaled retry must
    // reconstruct the node from its own options and the same complete box.
    let stopped = SolverOptions {
        use_ruiz_scaling: false,
        cancel_flag: Some(Arc::new(AtomicBool::new(true))),
        ..opts.clone()
    };
    let mut fresh = p.lp.clone();
    fresh.bounds = UP.to_vec();
    let cancelled = worker.solve(&UP, &stopped);
    assert_eq!(cancelled.status, SolveStatus::Timeout);
    assert_eq!(
        cancelled.status,
        crate::lp::solve_lp_with(&fresh, &stopped).status
    );
    let retry = solve_relaxation_with_scaling_retry(&worker, &UP, &stopped, &opts);
    check_lp(&retry, 2.);
    check_lp(&crate::lp::solve_lp_with(&fresh, &opts), 2.);
    check_lp(&worker.solve(&DOWN, &opts), 1.);
    check_lp(&worker.solve(p.root_bounds(), &opts), 1.5);
    assert_eq!(NODE_COPIES.get(), 1);
}

#[test]
fn parallel_siblings_revisit_fixed_and_one_sided_qp_boxes_in_reverse_order() {
    // min x^2 + y^2 subject to x + y >= 3. Unrestricted x* = 1.5.
    let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2., 2.], 2, 2).unwrap();
    let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1., 1.], 1, 2).unwrap();
    let qp = QpProblem::new(
        q,
        vec![0., 0.],
        a,
        vec![3.],
        vec![FREE_UPPER; 2],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    let p = MiqpProblem::new(qp, vec![0]).unwrap();
    let gate = Barrier::new(2);
    std::thread::scope(|scope| {
        for (first, second) in [((DOWN, 1.), (UP, 2.)), ((UP, 2.), (DOWN, 1.))] {
            let (p, gate) = (&p, &gate);
            scope.spawn(move || {
                gate.wait();
                let session = Session::new(p);
                let opts = SolverOptions::default();
                NODE_COPIES.set(0);
                let point = session.solve(&[(1., 1.), (2., 2.)], &opts);
                assert_eq!(point.status, SolveStatus::Optimal);
                assert_eq!(point.objective, 5.);
                assert_eq!(NODE_COPIES.get(), 0);
                for (bounds, x) in [
                    first,
                    ([(0., 0.), FREE_UPPER], 0.),
                    second,
                    ([FREE_UPPER; 2], 1.5),
                    first,
                ] {
                    let mut fresh = p.qp.clone();
                    fresh.bounds = bounds.to_vec();
                    let reference = crate::qp::solve_qp_with(&fresh, &opts);
                    let r = session.solve(&bounds, &opts);
                    assert_eq!(r.status, reference.status);
                    assert_eq!(r.status, SolveStatus::Optimal);
                    assert_eq!(r.objective, reference.objective);
                    let y = 3. - x;
                    assert!((r.solution[0] - x).abs() < 1e-4);
                    assert!((r.solution[1] - y).abs() < 1e-4);
                    assert!((r.objective - x * x - y * y).abs() < 1e-4);
                }
                assert_eq!(NODE_COPIES.get(), 1);
            });
        }
    });
    assert_eq!(p.qp.bounds, [FREE_UPPER; 2]);
}
