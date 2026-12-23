use super::*;
use crate::{mip, qp, CscMatrix, SolveStatus};

fn lp() -> crate::problem::LpProblem {
    crate::problem::LpProblem::new_general(
        vec![1.],
        CscMatrix::new(0, 1),
        vec![],
        vec![],
        vec![(0., 1.)],
        None,
    )
    .unwrap()
}

fn quadratic() -> qp::QpProblem {
    qp::QpProblem::new_all_le(
        CscMatrix::identity(1),
        vec![-1.],
        CscMatrix::new(0, 1),
        vec![],
        vec![(0., 1.)],
    )
    .unwrap()
}

fn spent() -> SolverOptions {
    SolverOptions {
        max_iters: Some(0),
        ..Default::default()
    }
}

fn check_spent(r: crate::SolverResult) {
    assert_eq!(r.status, SolveStatus::MaxIterations);
    assert_eq!(r.iterations, 0);
    assert!(r.solution.is_empty());
}

#[test]
fn plain_lp_skips_closed_form_after_work_exhaustion() {
    check_spent(crate::solve_with(&lp(), &spent()));
}

#[test]
fn plain_qp_checks_work_before_spawning() {
    check_spent(qp::solve_qp_with(&quadratic(), &spent()));
}

#[test]
fn plain_milp_checks_work_before_root_reduction() {
    let p = mip::MilpProblem::new(lp(), vec![0]).unwrap();
    check_spent(mip::solve_milp(&p, &spent(), &MipConfig::default()));
}

#[test]
fn plain_miqp_checks_work_before_root_reduction() {
    let p = mip::MiqpProblem::new(quadratic(), vec![0]).unwrap();
    check_spent(mip::solve_miqp(&p, &spent(), &MipConfig::default()));
}
#[test]
fn projected_children_keep_one_reservation_and_shorten_local_deadlines() {
    use std::{borrow::Cow, time::Duration};
    let opts = SolverOptions {
        threads: 2,
        timeout_secs: Some(60.),
        max_iters: Some(3),
        ..Default::default()
    };
    let entry = opts.for_solve();
    let scope = entry.solve_context.as_ref().unwrap().clone();
    assert_eq!(scope.active_workers(), 2);
    assert_eq!(scope.remaining_work(), Some(3));
    assert_eq!(entry.timeout_secs, None);
    let second = entry.for_solve();
    assert!(matches!(second, Cow::Borrowed(_)));
    second.charge_iteration().unwrap();
    assert_eq!(scope.remaining_work(), Some(2));
    let mut child = second.into_owned();
    child.threads = 4;
    child.timeout_secs = Some(1.);
    let projected = child.for_solve();
    assert_eq!(projected.threads, 2);
    let deadline = projected.deadline.unwrap();
    assert!(deadline <= Instant::now() + Duration::from_secs(1));
    assert!(deadline < entry.deadline.unwrap());
    assert_eq!(scope.active_workers(), 2);
    projected.charge_iteration().unwrap();
    assert_eq!(entry.remaining_work(), Some(1));
    drop(projected);
    drop(child);
    drop(entry);
    assert_eq!(scope.active_workers(), 0);
    assert_eq!(scope.work_used(), 2);
    // The caller is reusable; a separate top-level call gets its own root.
    assert_eq!(opts.for_solve().remaining_work(), Some(3));
}

#[test]
fn plain_qp_specialized_entries_check_the_same_budget() {
    let q = quadratic();
    check_spent(qp::ipm_solver::solve_ipm(&q, &spent()));
    check_spent(qp::solve_qp_global(
        &q,
        &spent(),
        &GlobalOptimizationConfig::default(),
    ));
    let multi = MultiStartConfig {
        n_starts: 2,
        seed: 1,
        strategy: StartStrategy::RandomBox,
    };
    check_spent(qp::multistart::solve_qp_multistart(&q, &spent(), &multi));
}

#[test]
fn unrepresentable_timeout_cannot_remove_a_local_deadline() {
    let opts = SolverOptions {
        timeout_secs: Some(f64::MAX),
        ..Default::default()
    };
    assert!(opts.for_solve().external_stop_requested());
    assert_eq!(
        opts.to_solve_context().check(),
        Err(otspot_num::StopReason::DeadlineExceeded)
    );
    let root = otspot_num::SolveContext::root(Default::default());
    assert_eq!(
        opts.with_context(&root).err(),
        Some(otspot_num::StopReason::DeadlineExceeded)
    );
    assert_eq!(root.active_workers(), 0);
}

#[test]
fn unlimited_parent_records_work_from_separate_qp_calls() {
    let parent = otspot_num::SolveContext::root(Default::default());
    // min x² - 2x has x = 1. Each direct solve requires exactly one factor.
    let p = qp::QpProblem::new_all_le(
        CscMatrix::from_triplets(&[0], &[0], &[2.], 1, 1).unwrap(),
        vec![-2.],
        CscMatrix::new(0, 1),
        vec![],
        vec![(f64::NEG_INFINITY, f64::INFINITY)],
    )
    .unwrap();
    for expected in 1..=2 {
        let opts = SolverOptions {
            presolve: false,
            ..Default::default()
        }
        .with_context(&parent)
        .unwrap();
        let result = qp::solve_qp_with(&p, &opts);
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.solution[0] - 1.).abs() < opts.ipm_eps());
        assert_eq!(parent.work_used(), expected);
        assert_eq!(parent.memory_used_bytes(), 0);
        drop(opts);
        assert_eq!(parent.active_workers(), 0);
    }
}
