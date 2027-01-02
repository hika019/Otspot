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
fn uncached_node_iteration_cap_only_tightens_the_remaining_parent_budget() {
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
        let (_, used) = solve_node_relaxation(
            &p,
            &opts,
            &cfg,
            p.root_bounds(),
            &node,
            &mut stats,
            &Mutex::new(None),
        );
        assert_eq!(used.max_iters, Some(expected));
    }
    assert_eq!(ctx.work_used(), 1);
}

#[test]
fn mip_parent_cancel_at_finalization_records_external_stop() {
    // min -x (or x²/2 - x), 0 <= x <= 1 integer. A cancelled
    // parent prevents either search from processing the feasible root.
    let bounds = vec![(0., 1.)];
    let a = CscMatrix::identity(1);
    let lp = crate::problem::LpProblem::new_general(
        vec![-1.],
        a.clone(),
        vec![1.],
        vec![ConstraintType::Le],
        bounds.clone(),
        None,
    )
    .unwrap();
    let qp = crate::qp::QpProblem::new_all_le(a.clone(), vec![-1.], a, vec![1.], bounds).unwrap();
    let lp = MilpProblem::new(lp, vec![0]).unwrap();
    let qp = MiqpProblem::new(qp, vec![0]).unwrap();
    for cancel in [false, true] {
        let parent = SolveContext::root(ScopeBudget::new().with_work_limit(1));
        let opts = SolverOptions::default().with_context(&parent).unwrap();
        parent.charge_work(1).unwrap();
        if cancel {
            parent.cancel();
        }
        let cfg = MipConfig::default();
        let results = [
            solve_milp_with_stats(&lp, &opts, &cfg),
            solve_miqp_with_stats(&qp, &opts, &cfg),
        ];
        drop(opts);
        assert_eq!(parent.active_workers(), 0);
        assert_eq!(parent.work_used(), 1);
        for (r, stats) in results {
            assert_eq!(stats.nodes_processed, 0);
            assert!(r.solution.is_empty() && r.bound_gap_cert.is_none());
            assert_eq!(
                r.status,
                if cancel {
                    SolveStatus::Timeout
                } else {
                    SolveStatus::MaxIterations
                }
            );
            assert_eq!(r.stats.deadline_triggered, cancel);
        }
    }
}

#[test]
fn mip_parent_cancel_at_finalization_precedes_worker_resource_error() {
    struct FailingChild;
    impl Relaxation for FailingChild {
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
            let child = opts.kkt_context();
            assert_eq!(
                child.try_reserve_memory(1).unwrap_err(),
                otspot_num::StopReason::MemoryBudgetExceeded
            );
            opts.cancel_flag
                .as_ref()
                .unwrap()
                .store(true, Ordering::Release);
            no_solution_result(SolveStatus::ResourceExhausted)
        }
    }
    for threads in [1, 2] {
        let parent = SolveContext::root(
            ScopeBudget::new()
                .with_worker_limit(threads)
                .with_memory_limit_bytes(0),
        );
        let opts = SolverOptions {
            threads,
            ..Default::default()
        }
        .with_context(&parent)
        .unwrap();
        let (r, stats) = solve_mip_dispatch(
            &FailingChild,
            &opts,
            &MipConfig::default(),
            vec![true],
            Some(incumbent()),
        );
        drop(opts);
        assert_eq!(stats.nodes_processed, 1);
        assert!(parent.is_cancelled());
        assert_eq!(parent.active_workers(), 0);
        assert_eq!(parent.memory_used_bytes(), 0);
        assert_eq!(r.solution, vec![1.]);
        assert_eq!(r.objective, 1.);
        assert!(r.bound_gap_cert.is_none());
        assert_eq!(r.status, SolveStatus::Timeout);
        assert!(r.stats.deadline_triggered);
    }
}

#[test]
fn pump_relaxation_is_reused_once_in_serial_and_parallel_search() {
    for threads in [1, 2] {
        let p = Leaf::default();
        let opts = SolverOptions {
            threads,
            ..Default::default()
        };
        let seed = SearchSeed {
            incumbent: None,
            root: Some(incumbent()),
            ..Default::default()
        };
        let (result, stats) =
            solve_mip_dispatch(&p, &opts, &MipConfig::default(), vec![true], seed);
        assert_eq!(result.status, SolveStatus::Optimal);
        assert_eq!(result.solution, vec![1.]);
        assert_eq!(stats.nodes_processed, 1);
        assert_eq!(p.0.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn pump_relaxation_is_discarded_after_domain_propagation() {
    let p = Leaf::default();
    let tightened = [(1., 1.)];
    let node = MipNode::root(tightened.to_vec(), f64::NEG_INFINITY);
    let (result, _) = solve_node_relaxation(
        &p,
        &SolverOptions::default(),
        &MipConfig::default(),
        &tightened,
        &node,
        &mut MipStats::default(),
        &Mutex::new(Some(incumbent())),
    );
    assert_eq!(result.solution, vec![1.]);
    assert_eq!(p.0.load(Ordering::SeqCst), 1);
}
