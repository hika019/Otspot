use super::*;
use otspot_num::{MockClock, ScopeBudget, SolveContext};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::Duration;

fn incumbent() -> SolverResult {
    SolverResult {
        status: SolveStatus::Optimal,
        objective: 1.,
        solution: vec![1.],
        ..Default::default()
    }
}

#[derive(Default)]
struct Leaf(AtomicUsize);
impl Relaxation for Leaf {
    fn num_vars(&self) -> usize {
        1
    }
    fn root_bounds(&self) -> &[(f64, f64)] {
        &[(0., 1.)]
    }
    fn integer_vars(&self) -> &[usize] {
        &[0]
    }
    fn solve(&self, _: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
        self.0.fetch_add(1, Ordering::SeqCst);
        assert_eq!(opts.threads, 1);
        incumbent()
    }
}

#[test]
fn projected_threads_cannot_reopen_worker_slots() {
    let ctx = SolveContext::root(ScopeBudget::new().with_worker_limit(1));
    let mut opts = SolverOptions::default().with_context(&ctx).unwrap();
    opts.threads = 2;
    parallel::SPAWN_FAIL_AFTER.with(|at| at.set(Some(0)));
    let (r, _) = solve_mip_dispatch(
        &Leaf::default(),
        &opts,
        &MipConfig::default(),
        vec![true],
        None,
    );
    parallel::SPAWN_FAIL_AFTER.with(|at| at.set(None));
    assert_eq!(r.status, SolveStatus::Optimal);
    assert_eq!(ctx.active_workers(), 1);
    drop(opts);
    assert_eq!(ctx.active_workers(), 0);
}

#[test]
fn failed_spawn_preserves_initial_incumbent_without_proof() {
    let ctx = SolveContext::root(ScopeBudget::new().with_worker_limit(2));
    let opts = SolverOptions {
        threads: 2,
        ..Default::default()
    }
    .with_context(&ctx)
    .unwrap();
    parallel::SPAWN_FAIL_AFTER.with(|at| at.set(Some(0)));
    let (r, _) = solve_mip_dispatch(
        &Leaf::default(),
        &opts,
        &MipConfig::default(),
        vec![true],
        Some(incumbent()),
    );
    parallel::SPAWN_FAIL_AFTER.with(|at| at.set(None));
    assert_eq!(r.status, SolveStatus::ResourceExhausted);
    assert_eq!(r.solution, vec![1.]);
    assert_eq!(r.objective, 1.);
    assert!(r.bound_gap_cert.is_none());
    assert!(ctx.check().is_ok());
    drop(opts);
    assert_eq!(ctx.active_workers(), 0);
}

#[test]
fn exhausted_parent_work_stops_before_serial_and_parallel_relaxations() {
    for threads in [1, 2] {
        let ctx = SolveContext::root(
            ScopeBudget::new()
                .with_worker_limit(threads)
                .with_work_limit(1),
        );
        let opts = SolverOptions {
            threads,
            ..Default::default()
        }
        .with_context(&ctx)
        .unwrap();
        ctx.charge_work(1).unwrap();
        let leaf = Leaf::default();
        let (r, _) = solve_mip_dispatch(
            &leaf,
            &opts,
            &MipConfig::default(),
            vec![true],
            Some(incumbent()),
        );
        assert_eq!(leaf.0.load(Ordering::SeqCst), 0);
        assert_eq!(r.status, SolveStatus::MaxIterations);
        assert_eq!(r.solution, vec![1.]);
        assert!(r.bound_gap_cert.is_none());
        ctx.cancel();
        let (r, _) = solve_mip_dispatch(&leaf, &opts, &MipConfig::default(), vec![true], None);
        assert_eq!(r.status, SolveStatus::Timeout);
        drop(opts);
        assert_eq!(ctx.active_workers(), 0);
    }
}

#[test]
fn root_infeasibility_cannot_hide_expired_projected_clock() {
    let clock = Arc::new(MockClock::new());
    let ctx = SolveContext::root_with_clock(
        ScopeBudget::new().with_timeout(Duration::from_secs(60)),
        clock.clone(),
        None,
    );
    let opts = SolverOptions::default().with_context(&ctx).unwrap();
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
    let lp = crate::problem::LpProblem::new_general(
        vec![1.],
        a.clone(),
        vec![2.],
        vec![ConstraintType::Ge],
        vec![(0., 1.)],
        None,
    )
    .unwrap();
    let qp = crate::qp::QpProblem::new(
        a.clone(),
        vec![1.],
        a,
        vec![2.],
        vec![(0., 1.)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    let lp = MilpProblem::new(lp, vec![0]).unwrap();
    let qp = MiqpProblem::new(qp, vec![0]).unwrap();
    clock.advance(Duration::from_secs(61));
    let cfg = MipConfig::default();
    let results = [solve_milp(&lp, &opts, &cfg), solve_miqp(&qp, &opts, &cfg)];
    for result in results {
        assert_eq!(result.status, SolveStatus::Timeout);
        assert!(result.solution.is_empty());
        assert!(result.objective.is_infinite());
    }
}

#[test]
fn spent_work_prevents_scaled_retry() {
    struct Retry(AtomicUsize);
    impl Relaxation for Retry {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &[(0., 1.)]
        }
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn solve(&self, _: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                opts.charge_iteration().unwrap();
                no_solution_result(SolveStatus::Stalled)
            } else {
                incumbent()
            }
        }
    }
    let ctx = SolveContext::root(ScopeBudget::new().with_work_limit(1));
    let retry = SolverOptions::default().with_context(&ctx).unwrap();
    let fast = SolverOptions {
        use_ruiz_scaling: false,
        ..retry.clone()
    };
    let p = Retry(AtomicUsize::new(0));
    let _ = solve_relaxation_with_scaling_retry(&p, p.root_bounds(), &fast, &retry);
    assert_eq!(p.0.load(Ordering::SeqCst), 1);
}

#[test]
fn last_iteration_on_a_worker_distinguishes_proof_from_unresolved_node() {
    struct LastUnit(bool);
    impl Relaxation for LastUnit {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &[(0., 1.)]
        }
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn solve(&self, _: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            assert_eq!(opts.threads, 1);
            opts.charge_iteration().unwrap();
            if self.0 {
                incumbent()
            } else {
                no_solution_result(SolveStatus::MaxIterations)
            }
        }
    }
    for completed in [false, true] {
        let ctx = SolveContext::root(ScopeBudget::new().with_worker_limit(2).with_work_limit(1));
        let opts = SolverOptions {
            threads: 2,
            ..Default::default()
        }
        .with_context(&ctx)
        .unwrap();
        let (r, stats) = solve_mip_dispatch(
            &LastUnit(completed),
            &opts,
            &MipConfig::default(),
            vec![true],
            Some(incumbent()),
        );
        assert_eq!(stats.nodes_processed, 1);
        assert_eq!(ctx.work_used(), 1);
        assert_eq!(r.solution, vec![1.]);
        assert_eq!(
            r.status,
            if completed {
                SolveStatus::Optimal
            } else {
                SolveStatus::MaxIterations
            }
        );
        assert_eq!(r.bound_gap_cert.is_some(), completed);
        drop(opts);
        assert_eq!(ctx.active_workers(), 0);
    }
}

#[test]
fn sub_mip_iteration_cap_only_tightens_the_remaining_parent_budget() {
    let ctx = SolveContext::root(ScopeBudget::new().with_work_limit(3));
    let opts = SolverOptions::default().with_context(&ctx).unwrap();
    ctx.charge_work(1).unwrap();
    for (local, expected) in [(Some(7), 2), (Some(1), 1), (None, 2)] {
        let cfg = MipConfig {
            max_lp_iters: local,
            ..Default::default()
        };
        let mut stats = MipStats::default();
        let p = Leaf::default();
        let node = MipNode::root(p.root_bounds().to_vec(), f64::NEG_INFINITY);
        let (_, used) = solve_node_relaxation(&p, &opts, &cfg, p.root_bounds(), &node, &mut stats);
        assert_eq!(used.max_iters, Some(expected));
    }
    assert_eq!(ctx.work_used(), 1);
}
