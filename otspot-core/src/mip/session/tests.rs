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

fn integer_valley() -> MiqpProblem {
    let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2., 2.], 2, 2).unwrap();
    let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1., 1.], 1, 2).unwrap();
    let qp = QpProblem::new(
        q,
        vec![0., 0.],
        a,
        vec![3.],
        vec![(0., 5.); 2],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    MiqpProblem::new(qp, vec![0]).unwrap()
}

#[test]
fn one_qp_stack_per_integer_search() {
    use crate::qp::{diagnostics::last_qp_solve_diagnostics, SOLVER_SPAWNS};
    let p = integer_valley();
    SOLVER_SPAWNS.set(0);
    let (r, stats) =
        crate::mip::solve_miqp_with_stats(&p, &SolverOptions::default(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - 5.).abs() < 1e-4);
    assert!(stats.nodes_processed >= 3);
    assert!(last_qp_solve_diagnostics().is_some());
    assert_eq!(SOLVER_SPAWNS.get(), 1);
}

#[test]
fn miqp_spawn_refusal_does_not_process_a_node_or_publish_a_bound() {
    use crate::qp::{diagnostics::last_qp_solve_diagnostics, SOLVER_SPAWN_FAIL};
    let p = integer_valley();
    let opts = SolverOptions::default();
    assert_eq!(
        crate::qp::solve_qp_with(&p.qp, &opts).status,
        SolveStatus::Optimal
    );
    assert!(last_qp_solve_diagnostics().is_some());
    SOLVER_SPAWN_FAIL.set(true);
    let (r, stats) = crate::mip::solve_miqp_with_stats(&p, &opts, &MipConfig::default());
    SOLVER_SPAWN_FAIL.set(false);
    assert_eq!(r.status, SolveStatus::ResourceExhausted);
    assert!(r.solution.is_empty() && !r.objective.is_finite() && r.bound_gap_cert.is_none());
    assert!(last_qp_solve_diagnostics().is_none());
    assert_eq!(stats.nodes_processed, 0);
}

#[test]
fn qp_stack_survives_failed_and_cancelled_trials_and_clears_last_diagnostics() {
    use crate::qp::{
        diagnostics::last_qp_solve_diagnostics, SearchStack, SOLVER_SPAWNS, SOLVER_SPAWN_FAIL,
    };
    let p = integer_valley();
    let opts = SolverOptions::default();
    let invalid = SolverOptions {
        threads: 0,
        ..opts.clone()
    };
    let stopped = SolverOptions {
        cancel_flag: Some(Arc::new(AtomicBool::new(true))),
        ..opts.clone()
    };
    let boxes = [DOWN, [(0., 0.), FREE_UPPER], UP, [(0., 5.); 2], DOWN];
    let fresh = |bounds: &Bounds, options: &SolverOptions| {
        let mut qp = p.qp.clone();
        qp.bounds = bounds.to_vec();
        crate::qp::solve_qp_with(&qp, options)
    };
    let reference = boxes.map(|bounds| fresh(&bounds, &opts));
    assert!(last_qp_solve_diagnostics().is_some());
    assert_eq!(fresh(&UP, &invalid).status, SolveStatus::NumericalError);
    assert!(last_qp_solve_diagnostics().is_none());
    let cancelled = fresh(&UP, &stopped);
    assert_eq!(cancelled.status, SolveStatus::Timeout);
    SearchStack::run(
        |stack| {
            SOLVER_SPAWN_FAIL.set(true);
            let session = Session::on_stack(&p, stack);
            assert_eq!(session.solve(&DOWN, &opts).status, SolveStatus::Optimal);
            assert!(last_qp_solve_diagnostics().is_some());
            assert_eq!(
                session.solve(&DOWN, &invalid).status,
                SolveStatus::NumericalError
            );
            assert!(last_qp_solve_diagnostics().is_none());
            assert_eq!(session.solve(&UP, &opts).status, SolveStatus::Optimal);
            assert!(last_qp_solve_diagnostics().is_some());
            assert_eq!(session.solve(&UP, &stopped).status, cancelled.status);
            for (bounds, r) in boxes.iter().zip(&reference) {
                let actual = session.solve(bounds, &opts);
                assert_eq!(actual.status, SolveStatus::Optimal);
                assert_eq!(
                    (&actual.status, actual.objective, &actual.solution),
                    (&r.status, r.objective, &r.solution)
                );
            }
            assert!(last_qp_solve_diagnostics().is_some());
            assert_eq!(
                session.solve(&[(2., 1.), FREE_UPPER], &opts).status,
                SolveStatus::Infeasible
            );
            assert!(last_qp_solve_diagnostics().is_none());
            assert_eq!(SOLVER_SPAWNS.get(), 0);
        },
        |_| panic!("failed to start MIQP stack"),
    );
    assert!(last_qp_solve_diagnostics().is_none());
}

#[test]
fn nested_qp_and_parallel_searches_use_independent_stacks() {
    use crate::qp::{SearchStack, SOLVER_SPAWNS};
    let p = integer_valley();
    let gate = Barrier::new(2);
    std::thread::scope(|scope| {
        for (bounds, x) in [(DOWN, 1.), (UP, 2.)] {
            let (p, gate) = (&p, &gate);
            scope.spawn(move || {
                gate.wait();
                SearchStack::run(
                    |stack| {
                        let opts = SolverOptions::default();
                        let session = Session::on_stack(p, stack);
                        let first = session.solve(&bounds, &opts);
                        assert_eq!(first.status, SolveStatus::Optimal);
                        assert!((first.solution[0] - x).abs() < 1e-4);
                        let root = session.solve(p.root_bounds(), &opts);
                        assert_eq!(root.status, SolveStatus::Optimal);
                        let mut stats = MipStats::default();
                        let scores = measure_strong_branch_scores(
                            &session,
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
                        assert!((scores[&0] - 0.5).abs() < 1e-4);
                        assert_eq!(SOLVER_SPAWNS.get(), 0);
                        let inner = crate::mip::solve_miqp(p, &opts, &MipConfig::default());
                        assert_eq!(inner.status, SolveStatus::Optimal);
                        assert!((inner.objective - 5.).abs() < 1e-4);
                        assert_eq!(SOLVER_SPAWNS.get(), 1);
                        assert_eq!(session.solve(&bounds, &opts).solution, first.solution);
                    },
                    |_| panic!("failed to start MIQP stack"),
                )
            });
        }
    });
}

#[test]
fn cancelled_and_fixed_roots_need_no_stack() {
    use crate::qp::{SOLVER_SPAWNS, SOLVER_SPAWN_FAIL};
    let mut p = integer_valley();
    SOLVER_SPAWNS.set(0);
    SOLVER_SPAWN_FAIL.set(true);
    let cfg = MipConfig::default();
    let opts = SolverOptions {
        cancel_flag: Some(Arc::new(AtomicBool::new(true))),
        ..SolverOptions::default()
    };
    let stopped = crate::mip::solve_miqp(&p, &opts, &cfg);
    p.qp.bounds = vec![(1., 1.), (2., 2.)];
    let fixed = crate::mip::solve_miqp(&p, &SolverOptions::default(), &cfg);
    SOLVER_SPAWN_FAIL.set(false);
    assert_eq!(stopped.status, SolveStatus::Timeout);
    assert_eq!(fixed.status, SolveStatus::Optimal);
    assert_eq!(fixed.objective, 5.);
    assert_eq!(SOLVER_SPAWNS.get(), 0);
}
