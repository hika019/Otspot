use super::*;
use crate::{ScopeBudget, SolveContext};
use std::sync::Arc;

fn matrix() -> CscMatrix {
    CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2., 1., -1.], 2, 2).unwrap()
}

fn budget(bytes: usize) -> SolveContext {
    SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(bytes))
}

fn factor(
    k: &CscMatrix,
    ctx: &SolveContext,
    cached: Option<&KktFactor>,
) -> Result<KktFactor, KktError> {
    factorize_kkt_pre_permuted_cached_par_with_context(
        k,
        k,
        &[0, 1],
        None,
        &KktConfig::default(),
        Some(1),
        cached.and_then(KktFactor::symbolic_arc),
        faer::Par::Seq,
        ctx,
    )
}

fn expected(k: &CscMatrix) -> (usize, usize) {
    let symbolic =
        crate::linalg::ldl::build_symbolic_hl(crate::linalg::ldl::csc_upper_to_faer_upper(k))
            .unwrap();
    let scratch =
        symbolic.factorize_numeric_ldlt_scratch::<f64>(faer::Par::Seq, Default::default());
    let values = symbolic.len_val() * size_of::<f64>();
    let held = values + size_of::<[usize; 2]>();
    let peak = values + size_of::<[i8; 2]>() + scratch.size_bytes();
    assert!(peak > held);
    (peak, held)
}

#[test]
fn exact_peak_accepts_and_one_byte_less_falls_back() {
    let k = matrix();
    let (peak, held) = expected(&k);
    let small = budget(peak - 1);
    let fallback = factor(&k, &small, None).unwrap();
    assert!(fallback.is_iterative());
    assert_eq!(small.memory_used_bytes(), 0);
    assert_eq!(small.stop_reason(), None);
    let root = budget(peak);
    let f = factor(&k, &root, None).unwrap();
    assert!(matches!(f, KktFactor::Direct(_)));
    assert_eq!(root.memory_peak_bytes(), peak);
    assert_eq!(root.memory_used_bytes(), held);
    for solver in [&fallback, &f] {
        let mut x = [0.; 2];
        solver.solve(&[3., 0.], &mut x).unwrap();
        for v in x {
            assert!((v - 1.).abs() < 1e-10);
        }
    }
    drop(f);
    assert_eq!(root.memory_used_bytes(), 0);
}

#[test]
fn concurrent_sibling_rolls_back_and_retries_after_drop() {
    let k = matrix();
    let (peak, held) = expected(&k);
    let root = budget(peak + held - 1);
    let sibling = root.child(ScopeBudget::new());
    let first = factor(&k, &root, None).unwrap();
    let symbolic = first.symbolic_arc().unwrap();
    std::thread::scope(|s| {
        s.spawn(|| {
            let denied = factor(&k, &sibling, Some(&first)).unwrap();
            assert!(denied.is_iterative());
            assert_eq!(sibling.memory_used_bytes(), 0);
            assert_eq!(sibling.stop_reason(), None);
        });
    });
    assert_eq!(root.memory_used_bytes(), held);
    assert_eq!(root.stop_reason(), None);
    drop(first);
    let retry = factorize_kkt_pre_permuted_cached_par_with_context(
        &k,
        &k,
        &[0, 1],
        None,
        &KktConfig::default(),
        Some(1),
        Some(symbolic),
        faer::Par::Seq,
        &sibling,
    )
    .unwrap();
    assert!(matches!(retry, KktFactor::Direct(_)));
    assert_eq!(root.memory_used_bytes(), held);
    assert_eq!(sibling.memory_used_bytes(), held);
    drop(retry);
    assert_eq!(root.memory_used_bytes(), 0);
    assert_eq!(sibling.memory_used_bytes(), 0);
}

#[test]
fn stop_precedes_memory_fallback() {
    let k = matrix();
    let root = budget(0);
    let child = root.child(ScopeBudget::new());
    root.cancel();
    assert!(matches!(
        factor(&k, &child, None),
        Err(KktError::DeadlineExceeded)
    ));
    assert_eq!(root.memory_peak_bytes(), 0);
    let expired = SolveContext::root(
        ScopeBudget::new()
            .with_memory_limit_bytes(0)
            .with_deadline(Instant::now()),
    );
    assert!(matches!(
        factor(&k, &expired, None),
        Err(KktError::DeadlineExceeded)
    ));
    assert_eq!(expired.memory_peak_bytes(), 0);
}

#[test]
fn deadline_after_reservation_releases_work_and_factor() {
    #[derive(Debug)]
    struct ExpireWhenHeld {
        start: Instant,
        state: std::sync::Mutex<(Option<SolveContext>, bool)>,
    }
    impl crate::Clock for ExpireWhenHeld {
        fn now(&self) -> Instant {
            let mut state = self.state.lock().unwrap();
            if state.0.as_ref().is_some_and(|c| c.memory_used_bytes() > 0) {
                state.1 = true;
            }
            if state.1 {
                self.start + std::time::Duration::from_secs(1)
            } else {
                self.start
            }
        }
    }
    let k = matrix();
    let clock = Arc::new(ExpireWhenHeld {
        start: Instant::now(),
        state: std::sync::Mutex::new((None, false)),
    });
    let ctx = SolveContext::root_with_clock(
        ScopeBudget::new().with_timeout(std::time::Duration::from_secs(1)),
        clock.clone(),
        None,
    );
    clock.state.lock().unwrap().0 = Some(ctx.clone());
    let result = factor(&k, &ctx, None);
    clock.state.lock().unwrap().0.take();
    assert!(matches!(result, Err(KktError::DeadlineExceeded)));
    assert_eq!(ctx.memory_peak_bytes(), expected(&k).0);
    assert_eq!(ctx.memory_used_bytes(), 0);
}

/// A star has 2n-1 stored entries. Eliminating its hub first fills the entire
/// triangle, whereas eliminating the leaves first creates no fill.
const STAR_N: usize = 32;
const COUNT_BYTES: usize = 2 * STAR_N * size_of::<usize>();
const STAR_ENTRIES: usize = 2 * STAR_N - 1;
const DENSE_ENTRIES: usize = STAR_N * (STAR_N + 1) / 2;

fn arrowhead(hub: usize) -> CscMatrix {
    let mut rows = vec![hub];
    let mut cols = vec![hub];
    let mut vals = vec![1.];
    for i in 0..STAR_N {
        if i != hub {
            rows.extend([i, i.min(hub)]);
            cols.extend([i, i.max(hub)]);
            vals.extend([-1., 1.]);
        }
    }
    CscMatrix::from_triplets(&rows, &cols, &vals, STAR_N, STAR_N).unwrap()
}

fn star_factor(
    ctx: &SolveContext,
    hub_first: bool,
    max_l_nnz: usize,
    cached: Option<&KktFactor>,
) -> Result<KktFactor, KktError> {
    let mut perm: Vec<_> = (0..STAR_N).collect();
    if !hub_first {
        perm.reverse();
    }
    factorize_kkt_pre_permuted_cached_par_with_context(
        &arrowhead(perm[0]),
        &arrowhead(0),
        &perm,
        None,
        &KktConfig {
            max_l_nnz,
            ..Default::default()
        },
        Some(1),
        cached.and_then(KktFactor::symbolic_arc),
        faer::Par::Seq,
        ctx,
    )
}

fn check_star_solution(factor: &mut KktFactor) {
    // K e_0 = 1. Recompute every component of Kx in original order.
    let mut x = [0.; STAR_N];
    factor.set_iterative_tol(1e-12);
    factor.solve(&[1.; STAR_N], &mut x).unwrap();
    assert!((x.iter().sum::<f64>() - 1.).abs() < 1e-10);
    for &leaf in &x[1..] {
        assert!((x[0] - leaf - 1.).abs() < 1e-10);
    }
}

#[test]
fn symbolic_preflight_rejects_dense_fill_but_accepts_reordered_star() {
    let parent = SolveContext::default();
    let mut dense = star_factor(&parent, true, STAR_ENTRIES, None).unwrap();
    assert!(dense.is_iterative());
    assert_eq!(parent.memory_peak_bytes(), COUNT_BYTES);
    assert_eq!(parent.memory_used_bytes(), 0);
    assert_eq!(parent.stop_reason(), None);
    check_star_solution(&mut dense);

    let mut sparse = star_factor(&parent, false, STAR_ENTRIES, None).unwrap();
    assert!(matches!(sparse, KktFactor::Direct(_)));
    check_star_solution(&mut sparse);
    drop(sparse);
    assert_eq!(parent.memory_used_bytes(), 0);
}

#[test]
fn symbolic_preflight_counts_permutation_against_busy_parent_and_skips_cache_hits() {
    let reference = SolveContext::default();
    let direct = star_factor(&reference, true, DENSE_ENTRIES, None).unwrap();
    assert!(matches!(direct, KktFactor::Direct(_)));
    let peak = reference.memory_peak_bytes();
    let retained = DENSE_ENTRIES * size_of::<f64>() + STAR_N * size_of::<usize>();
    assert_eq!(reference.memory_used_bytes(), retained);

    let parent = budget(peak);
    let child = parent.child(ScopeBudget::new());
    // Leave enough room for L alone, one byte short of L plus its permutation.
    let held = parent.try_reserve_memory(peak - (retained - 1)).unwrap();
    let mut denied = star_factor(&child, true, DENSE_ENTRIES, None).unwrap();
    assert!(denied.is_iterative());
    assert_eq!(child.memory_peak_bytes(), COUNT_BYTES);
    assert_eq!(parent.memory_peak_bytes(), held.bytes() + COUNT_BYTES);
    assert_eq!(parent.memory_used_bytes(), held.bytes());
    assert_eq!(child.memory_used_bytes(), 0);
    assert_eq!(child.stop_reason(), None);
    assert_eq!(parent.stop_reason(), None);
    check_star_solution(&mut denied);

    let cached = parent.child(ScopeBudget::new().with_memory_limit_bytes(retained - 1));
    let denied = star_factor(&cached, true, DENSE_ENTRIES, Some(&direct)).unwrap();
    assert!(denied.is_iterative());
    assert_eq!(cached.memory_peak_bytes(), 0);
    drop(held);
    let mut retry = star_factor(&child, true, DENSE_ENTRIES, None).unwrap();
    assert!(matches!(retry, KktFactor::Direct(_)));
    assert_eq!(parent.memory_used_bytes(), retained);
    check_star_solution(&mut retry);
    drop(retry);
    assert_eq!(parent.memory_used_bytes(), 0);
    assert_eq!(child.memory_used_bytes(), 0);
}

#[test]
fn symbolic_preflight_deadline_releases_count_workspace_before_fallback() {
    use std::time::Duration;

    #[derive(Debug)]
    struct ExpireOnCount {
        expired: std::sync::atomic::AtomicBool,
        parent: std::sync::Weak<SolveContext>,
        start: Instant,
    }
    impl crate::Clock for ExpireOnCount {
        fn now(&self) -> Instant {
            if self
                .parent
                .upgrade()
                .is_some_and(|c| c.memory_used_bytes() == COUNT_BYTES)
            {
                self.expired
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            if self.expired.load(std::sync::atomic::Ordering::Relaxed) {
                self.start + Duration::from_secs(1)
            } else {
                self.start
            }
        }
    }
    let parent = Arc::new_cyclic(|weak| {
        SolveContext::root_with_clock(
            ScopeBudget::new().with_timeout(Duration::from_secs(1)),
            Arc::new(ExpireOnCount {
                expired: std::sync::atomic::AtomicBool::new(false),
                parent: weak.clone(),
                start: Instant::now(),
            }),
            None,
        )
    });
    let result = star_factor(&parent, true, STAR_ENTRIES, None);
    assert!(matches!(result, Err(KktError::DeadlineExceeded)));
    assert_eq!(parent.memory_peak_bytes(), COUNT_BYTES);
    assert_eq!(parent.memory_used_bytes(), 0);
}

fn solve_bytes(f: &KktFactor) -> usize {
    let plan = f.symbolic_arc().unwrap();
    let scratch = plan.solve_in_place_scratch::<f64>(1, faer::Par::Seq);
    size_of::<[f64; 2]>() + scratch.size_bytes()
}

#[test]
fn solve_ledger_exact_boundary_and_atomic_denial_all_entry_points() {
    let ctx = budget(1 << 20);
    let f = factor(&matrix(), &ctx, None).unwrap();
    let held = ctx.memory_used_bytes();
    let work = solve_bytes(&f);
    let mut ws = PreconditionedMinresWorkspace::new();
    for route in 0..3 {
        let mut solve = |out: &mut [f64]| match route {
            0 => f.solve(&[4., -1.], out),
            1 => f.solve_with_deadline(&[4., -1.], out, None),
            _ => f.solve_with_deadline_and_workspace(&[4., -1.], out, None, &mut ws),
        };
        let mut out = [-7., -8.];
        let mut busy = ctx
            .try_reserve_memory(ctx.remaining_memory_bytes().unwrap() - work + 1)
            .unwrap();
        assert!(matches!(solve(&mut out), Err(KktError::WouldExceedMemory)));
        assert_eq!(out, [-7., -8.]);
        assert_eq!(ctx.stop_reason(), None);
        assert_eq!(ctx.memory_used_bytes(), held + busy.bytes());
        busy.shrink(busy.bytes() - 1);
        solve(&mut out).unwrap();
        assert_eq!(out, [1., 2.]);
        assert_eq!(ctx.memory_used_bytes(), held + busy.bytes());
    }
    assert_eq!(ctx.memory_used_bytes(), held);
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), 0);
}

#[test]
fn solve_ledger_cancel_beats_insufficient_remaining_memory() {
    let parent = budget(1 << 20);
    let ctx = parent.child(ScopeBudget::new());
    let f = factor(&matrix(), &ctx, None).unwrap();
    let busy = parent
        .try_reserve_memory(parent.remaining_memory_bytes().unwrap())
        .unwrap();
    let mut out = [-7., -8.];
    parent.cancel();
    assert!(matches!(
        f.solve(&[4., -1.], &mut out),
        Err(KktError::DeadlineExceeded)
    ));
    assert_eq!(out, [-7., -8.]);
    drop((busy, f));
    assert_eq!(parent.memory_used_bytes(), 0);
}

#[test]
fn solve_ledger_reusable_reservation_is_idempotent_and_released() {
    let ctx = budget(1 << 20);
    let mut f = factor(&matrix(), &ctx, None).unwrap();
    let held = ctx.memory_used_bytes();
    let work = solve_bytes(&f);
    let mut busy = ctx
        .try_reserve_memory(ctx.remaining_memory_bytes().unwrap() - work + 1)
        .unwrap();
    assert!(matches!(
        f.reserve_solve_workspace(),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(ctx.stop_reason(), None);
    busy.shrink(busy.bytes() - 1);
    for _ in 0..2 {
        f.reserve_solve_workspace().unwrap();
        assert_eq!(ctx.memory_used_bytes(), held + busy.bytes() + work);
        let mut out = [0.; 2];
        f.solve(&[4., -1.], &mut out).unwrap();
        assert_eq!(out, [1., 2.]);
    }
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), busy.bytes());
}

fn overlapping_solves(prepaid: bool) {
    use std::sync::{Mutex, Weak};
    use std::time::Duration;
    // Launch the second solve during the first solve's stop check, after
    // reserving its workspace. No sleeps or inter-thread timing assumptions.
    #[derive(Debug)]
    struct DuringSolve {
        start: Instant,
        root: Weak<SolveContext>,
        trigger: Mutex<Option<(usize, Weak<KktFactor>)>>,
    }
    impl crate::Clock for DuringSolve {
        fn now(&self) -> Instant {
            if let Some(root) = self.root.upgrade() {
                let fire = self
                    .trigger
                    .lock()
                    .unwrap()
                    .take_if(|(bytes, _)| *bytes == root.memory_used_bytes());
                if let Some((_, f)) = fire {
                    std::thread::spawn(move || {
                        let mut out = [8., 9.];
                        assert!(matches!(
                            f.upgrade().unwrap().solve(&[4., -1.], &mut out),
                            Err(KktError::WouldExceedMemory)
                        ));
                        assert_eq!(out, [8., 9.]);
                    })
                    .join()
                    .unwrap();
                }
            }
            self.start
        }
    }
    let clock = std::sync::OnceLock::new();
    let parent = Arc::new_cyclic(|weak| {
        let c = Arc::new(DuringSolve {
            start: Instant::now(),
            root: weak.clone(),
            trigger: Mutex::new(None),
        });
        clock.set(c.clone()).unwrap();
        SolveContext::root_with_clock(
            ScopeBudget::new()
                .with_memory_limit_bytes(1 << 20)
                .with_timeout(Duration::from_secs(1)),
            c,
            None,
        )
    });
    let mut f = factor(&matrix(), &parent, None).unwrap();
    let work = solve_bytes(&f);
    let busy = parent
        .try_reserve_memory(parent.remaining_memory_bytes().unwrap() - 2 * work + 1)
        .unwrap();
    let baseline = parent.memory_used_bytes();
    if prepaid {
        f.reserve_solve_workspace().unwrap();
    }
    let f = Arc::new(f);
    *clock.get().unwrap().trigger.lock().unwrap() = Some((baseline + work, Arc::downgrade(&f)));
    let mut out = [0.; 2];
    f.solve(&[4., -1.], &mut out).unwrap();
    assert!(clock.get().unwrap().trigger.lock().unwrap().is_none());
    assert_eq!(out, [1., 2.]);
    assert_eq!(
        parent.memory_used_bytes(),
        baseline + usize::from(prepaid) * work
    );
    assert_eq!(parent.stop_reason(), None);
    drop((busy, f));
    assert_eq!(parent.memory_used_bytes(), 0);
}

#[test]
fn solve_ledger_concurrent_calls_reserve_independently() {
    overlapping_solves(false);
}

#[test]
fn solve_ledger_concurrent_call_cannot_reuse_busy_reservation() {
    overlapping_solves(true);
}

#[test]
fn solve_ledger_busy_parent_releases_direct_before_ipm_probe() {
    let k = matrix();
    let root = budget(expected(&k).0);
    let direct = factor(&k, &root, None).unwrap();
    let busy = root
        .try_reserve_memory(root.remaining_memory_bytes().unwrap())
        .unwrap();
    let f = reserved_solve::reserve_or_fallback(
        direct,
        &k,
        Some(1),
        &KktConfig::default(),
        None,
        &root,
    )
    .unwrap();
    assert!(f.is_iterative());
    assert_eq!(root.memory_used_bytes(), busy.bytes());
    assert_eq!(root.stop_reason(), None);
    let mut out = [0.; 2];
    f.solve(&[4., -1.], &mut out).unwrap();
    assert!((out[0] - 1.).abs() < 1e-10 && (out[1] - 2.).abs() < 1e-10);
    drop(busy);
    assert_eq!(root.memory_used_bytes(), 0);
}
