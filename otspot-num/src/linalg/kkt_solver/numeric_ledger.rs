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

// Two columns, three upper entries, two-vector solve.
const CSC_TWO: usize = size_of::<[usize; 6]>() + size_of::<[f64; 3]>();

#[test]
fn checked_ldl_exact_peak_and_one_byte_short_rollback() {
    let k = matrix();
    let (peak, numeric) = expected(&k);
    let retained = numeric + CSC_TWO + size_of::<[f64; 2]>();
    let peak = peak.max(retained);
    let short = budget(peak - 1);
    assert!(matches!(
        factor(&k, &short, None),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(short.memory_used_bytes(), 0);
    assert_eq!(short.stop_reason(), None);
    let ctx = budget(peak);
    let f = factor(&k, &ctx, None).unwrap();
    assert!(matches!(f, KktFactor::Direct(_)));
    assert_eq!(ctx.memory_used_bytes(), retained);
    assert_eq!(ctx.memory_peak_bytes(), peak);
    let mut x = [0.; 2];
    f.solve(&[3., 0.], &mut x).unwrap();
    assert!(x.iter().all(|v| (v - 1.).abs() < 1e-10));
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), 0);
    assert_eq!(ctx.stop_reason(), None);
}

#[test]
fn cached_ldl_retry_succeeds_after_busy_sibling_releases_storage() {
    let k = matrix();
    let (peak, numeric) = expected(&k);
    let held = numeric + CSC_TWO + size_of::<[f64; 2]>();
    let root = budget(peak.max(held) + held - 1);
    let child = root.child(ScopeBudget::new());
    let first = factor(&k, &root, None).unwrap();
    let plan = first.symbolic_arc().unwrap();
    std::thread::scope(|s| {
        s.spawn(|| {
            assert!(matches!(
                factor(&k, &child, Some(&first)),
                Err(KktError::WouldExceedMemory)
            ));
            assert_eq!(child.memory_used_bytes(), 0);
            assert_eq!(root.memory_used_bytes(), held);
            assert_eq!(child.stop_reason(), None);
        });
    });
    assert_eq!(child.memory_used_bytes(), 0);
    assert_eq!(root.memory_used_bytes(), held);
    drop(first);
    let retry = factorize_kkt_pre_permuted_cached_par_with_context(
        &k,
        &k,
        &[0, 1],
        None,
        &KktConfig::default(),
        Some(plan),
        faer::Par::Seq,
        &child,
    )
    .unwrap();
    assert!(matches!(retry, KktFactor::Direct(_)));
    assert_eq!(root.memory_used_bytes(), held);
    assert_eq!(child.memory_used_bytes(), held);
    drop(retry);
    assert_eq!(root.memory_used_bytes(), 0);
    assert_eq!(child.memory_used_bytes(), 0);
    assert_eq!(root.stop_reason(), None);
}

#[test]
fn stop_precedes_factor_budget_denial() {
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
        cached.and_then(KktFactor::symbolic_arc),
        faer::Par::Seq,
        ctx,
    )
}

fn check_star_solution(factor: &KktFactor) {
    // K e_0 = 1. Recompute every component of Kx in original order.
    let mut x = [0.; STAR_N];
    factor.solve(&[1.; STAR_N], &mut x).unwrap();
    assert!((x.iter().sum::<f64>() - 1.).abs() < 1e-10);
    for &leaf in &x[1..] {
        assert!((x[0] - leaf - 1.).abs() < 1e-10);
    }
}

const STAR_CSC: usize =
    (STAR_N + 1 + STAR_ENTRIES) * size_of::<usize>() + STAR_ENTRIES * size_of::<f64>();

#[test]
fn sparse_order_solves_star_at_exact_structural_cap() {
    let ctx = SolveContext::default();
    let f = star_factor(&ctx, false, STAR_ENTRIES, None).unwrap();
    assert!(matches!(f, KktFactor::Direct(_)));
    check_star_solution(&f);
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), 0);
    assert_eq!(ctx.stop_reason(), None);
}

#[test]
fn star_releases_symbolic_and_numeric_reservations_on_denial_and_retry() {
    let reference = SolveContext::default();
    let direct = star_factor(&reference, true, DENSE_ENTRIES, None).unwrap();
    assert!(matches!(direct, KktFactor::Direct(_)));
    let numeric = DENSE_ENTRIES * size_of::<f64>() + STAR_N * size_of::<usize>();
    let retained = numeric + STAR_CSC + STAR_N * size_of::<f64>();
    assert_eq!(reference.memory_used_bytes(), retained);
    let peak = reference.memory_peak_bytes();
    let parent = budget(peak.max(retained + solve_bytes(&direct)));
    let child = parent.child(ScopeBudget::new());
    let busy = parent
        .try_reserve_memory(parent.remaining_memory_bytes().unwrap() - (numeric - 1))
        .unwrap();
    // A cached plan bypasses the count. The child's numeric reservation
    // succeeds locally before the busy parent rolls it back.
    let scratch = direct
        .symbolic_arc()
        .unwrap()
        .factorize_numeric_ldlt_scratch::<f64>(faer::Par::Seq, Default::default());
    let numeric_peak =
        DENSE_ENTRIES * size_of::<f64>() + STAR_N * size_of::<i8>() + scratch.size_bytes();
    for (plan, child_peak) in [(None, COUNT_BYTES), (Some(&direct), numeric_peak)] {
        assert!(matches!(
            star_factor(&child, true, DENSE_ENTRIES, plan),
            Err(KktError::WouldExceedMemory)
        ));
        assert_eq!(child.memory_peak_bytes(), child_peak);
        assert_eq!(parent.memory_peak_bytes(), busy.bytes() + COUNT_BYTES);
        assert_eq!(parent.memory_used_bytes(), busy.bytes());
        assert_eq!(child.memory_used_bytes(), 0);
        assert_eq!(child.stop_reason(), None);
    }
    let capped = parent.child(ScopeBudget::new().with_memory_limit_bytes(numeric_peak - 1));
    assert!(matches!(
        star_factor(&capped, true, DENSE_ENTRIES, Some(&direct)),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(capped.memory_peak_bytes(), 0);
    drop(busy);
    let retry = star_factor(&child, true, DENSE_ENTRIES, None).unwrap();
    assert!(matches!(retry, KktFactor::Direct(_)));
    assert_eq!(parent.memory_used_bytes(), retained);
    check_star_solution(&retry);
    drop(retry);
    assert_eq!(parent.stop_reason(), None);
    assert_eq!(parent.memory_used_bytes(), 0);
    assert_eq!(child.memory_used_bytes(), 0);
}

#[test]
fn symbolic_preflight_deadline_releases_count_workspace() {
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
fn direct_solve_exact_budget_and_atomic_denial_with_and_without_deadline() {
    let ctx = budget(1 << 20);
    let f = factor(&matrix(), &ctx, None).unwrap();
    let held = ctx.memory_used_bytes();
    let work = solve_bytes(&f);
    for use_deadline in [false, true] {
        let solve = |out: &mut [f64]| {
            if use_deadline {
                f.solve_with_deadline(
                    &[4., -1.],
                    out,
                    Some(Instant::now() + std::time::Duration::from_secs(1)),
                )
            } else {
                f.solve(&[4., -1.], out)
            }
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
        skip_check: std::sync::atomic::AtomicBool,
    }
    impl crate::Clock for DuringSolve {
        fn now(&self) -> Instant {
            if let Some(root) = self.root.upgrade() {
                if self
                    .skip_check
                    .swap(false, std::sync::atomic::Ordering::Relaxed)
                {
                    return self.start;
                }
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
            skip_check: std::sync::atomic::AtomicBool::new(false),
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
    // Verification now polls once before the direct solve acquires the prepaid slot.
    clock
        .get()
        .unwrap()
        .skip_check
        .store(prepaid, std::sync::atomic::Ordering::Relaxed);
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
fn verified_concurrent_calls_reserve_independently() {
    overlapping_solves(false);
}

#[test]
fn verified_solve_cannot_reuse_busy_reservation() {
    overlapping_solves(true);
}

#[test]
fn busy_parent_denies_reserved_solve_in_both_precisions_without_leaks() {
    let k = matrix();
    let root = budget(1 << 20);
    let busy = root
        .try_reserve_memory(root.remaining_memory_bytes().unwrap())
        .unwrap();
    for dd_ldl in [false, true] {
        let cfg = KktConfig {
            dd_ldl,
            ..Default::default()
        };
        assert!(matches!(
            factorize_kkt_with_reserved_solve(
                &k,
                &k,
                &[0, 1],
                None,
                &cfg,
                None,
                faer::Par::Seq,
                &root
            ),
            Err(KktError::WouldExceedMemory)
        ));
        assert_eq!(root.memory_used_bytes(), busy.bytes());
        assert_eq!(root.stop_reason(), None);
    }
    drop(busy);
    assert_eq!(root.memory_used_bytes(), 0);
}

#[test]
fn cached_permutation_honors_shared_byte_and_structural_limits_in_both_precisions() {
    let k = matrix();
    for dd_ldl in [false, true] {
        let attempt = |ctx: &SolveContext, max_l_nnz| {
            factorize_kkt_with_cached_perm_par_with_context(
                &k,
                &[1, 0],
                None,
                &KktConfig { dd_ldl, max_l_nnz },
                faer::Par::Seq,
                ctx,
            )
        };
        let baseline = budget(1 << 20);
        let f = attempt(&baseline, 3).unwrap();
        let peak = baseline.memory_peak_bytes();
        let mut out = [0.; 2];
        f.solve(&[4., -1.], &mut out).unwrap();
        assert_eq!(baseline.memory_peak_bytes(), peak);
        assert!((out[0] - 1.).abs() < 1e-10 && (out[1] - 2.).abs() < 1e-10);
        drop(f);
        assert_eq!(baseline.memory_used_bytes(), 0);
        for (limit, entries) in [(0, 3), (peak - 1, 3), (peak, 1)] {
            let ctx = budget(limit);
            assert!(matches!(
                attempt(&ctx, entries),
                Err(KktError::WouldExceedMemory)
            ));
            assert_eq!(ctx.memory_used_bytes(), 0);
            assert_eq!(ctx.stop_reason(), None);
        }
    }
}

#[test]
fn direct_precisions_solve_the_same_permuted_saddle_point_and_stop_after_cancel() {
    // K = [[2,1],[1,-1]]. Hand-computed RHS for [1,2] and [-2,3].
    let k = matrix();
    for dd_ldl in [false, true] {
        let ctx = budget(1 << 20);
        let cfg = KktConfig {
            dd_ldl,
            max_l_nnz: 3,
        };
        let factor = factorize_kkt_with_cached_perm_par_with_context(
            &k,
            &[1, 0],
            None,
            &cfg,
            faer::Par::Seq,
            &ctx,
        )
        .unwrap();
        assert_eq!(matches!(factor, KktFactor::DirectDd(_)), dd_ldl);
        for (rhs, answer) in [([4., -1.], [1., 2.]), ([-1., -5.], [-2., 3.])] {
            let mut x = [0.; 2];
            factor.solve(&rhs, &mut x).unwrap();
            let residual = (2. * x[0] + x[1] - rhs[0]).hypot(x[0] - x[1] - rhs[1]);
            assert!(residual < 1e-12);
            assert!((x[0] - answer[0]).abs().max((x[1] - answer[1]).abs()) < 1e-12);
        }
        ctx.cancel();
        let mut out = [7., 8.];
        assert!(matches!(
            factor.solve(&[1., 2.], &mut out),
            Err(KktError::DeadlineExceeded)
        ));
        assert_eq!(out, [7., 8.]);
        drop(factor);
        assert_eq!(ctx.memory_used_bytes(), 0);
    }
}

#[test]
fn manually_wrapped_factors_reject_a_clamped_pivot() {
    use crate::linalg::{ldl, ldl_dd};
    let k = CscMatrix::from_triplets(&[0], &[0], &[1e-20], 1, 1).unwrap();
    let factors = [
        KktFactor::Direct(ldl::factorize_quasidefinite_with_amd(&k, None).unwrap()),
        KktFactor::Direct(
            ldl::factorize_quasidefinite_pre_permuted_cached_par(
                &k,
                &[0],
                None,
                None,
                None,
                faer::Par::Seq,
            )
            .unwrap(),
        ),
        KktFactor::DirectDd(
            ldl_dd::factorize_quasidefinite_with_cached_perm_dd(&k, &[0], None).unwrap(),
        ),
    ];
    for f in factors {
        assert!(matches!(
            f.solve(&[1.], &mut [0.]),
            Err(KktError::DidNotConverge)
        ));
    }
}

#[test]
fn direct_precisions_reject_wrong_dimensions_before_reserving_workspace() {
    let k = matrix();
    let ctx = budget(1 << 20);
    for cfg in [
        KktConfig::default(),
        KktConfig {
            dd_ldl: true,
            ..Default::default()
        },
    ] {
        let factor = factorize_kkt_with_reserved_solve(
            &k,
            &k,
            &[0, 1],
            None,
            &cfg,
            None,
            faer::Par::Seq,
            &ctx,
        )
        .unwrap();
        let mut out = [7.; 3];
        let peak = ctx.memory_peak_bytes();
        assert!(factor.solve(&[0.; 3], &mut out).is_err());
        assert_eq!(out, [7.; 3]);
        assert_eq!(peak, ctx.memory_peak_bytes());
    }
    assert!(matches!(
        factorize_kkt_with_cached_perm_par_with_context(
            &CscMatrix::new(2, 1),
            &[0, 1],
            None,
            &KktConfig::default(),
            faer::Par::Seq,
            &ctx
        ),
        Err(KktError::SingularOrIndefinite)
    ));
    assert_eq!(ctx.memory_used_bytes(), 0);
}

#[test]
fn direction_verification_respects_live_cancel_and_expiry_after_matvec() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;
    #[derive(Debug)]
    struct ExpireOnSecondPoll {
        base: Instant,
        armed: AtomicBool,
        polled: AtomicBool,
    }
    impl crate::Clock for ExpireOnSecondPoll {
        fn now(&self) -> Instant {
            if self.armed.load(Ordering::SeqCst) && self.polled.swap(true, Ordering::SeqCst) {
                self.base + Duration::from_secs(1)
            } else {
                self.base
            }
        }
    }
    let k = matrix();
    for cancel in [true, false] {
        let clock = Arc::new(ExpireOnSecondPoll {
            base: Instant::now(),
            armed: AtomicBool::new(false),
            polled: AtomicBool::new(false),
        });
        let ctx = SolveContext::root_with_clock(
            ScopeBudget::new().with_timeout(Duration::from_secs(1)),
            clock.clone(),
            None,
        );
        let f = factor(&k, &ctx, None).unwrap();
        let mut work = [7.; 2];
        if cancel {
            ctx.cancel();
        } else {
            clock.armed.store(true, Ordering::SeqCst);
        }
        assert!(matches!(
            f.verify_direction(&k, &[4., -1.], &[1., 2.], &mut work, None),
            Err(KktError::DeadlineExceeded)
        ));
        assert_eq!(work, if cancel { [7.; 2] } else { [0.; 2] });
    }
}

#[test]
fn symbolic_cap_rejects_dense_order_without_retaining_any_storage() {
    let ctx = SolveContext::default();
    assert!(matches!(
        star_factor(&ctx, true, STAR_ENTRIES, None),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(ctx.memory_peak_bytes(), COUNT_BYTES);
    assert_eq!(ctx.memory_used_bytes(), 0);
    assert_eq!(ctx.stop_reason(), None);
}

#[test]
fn workspace_lease_outlives_factor_and_honors_ancestor_cancellation() {
    let root = budget(1 << 20);
    let child = root.child(ScopeBudget::new());
    let f = factor(&matrix(), &child, None).unwrap();
    let held = root.memory_used_bytes();
    assert!(matches!(
        f.workspace(usize::MAX, None),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(root.memory_used_bytes(), held);
    let mut first = f.workspace(4, None).unwrap();
    first.as_mut_slice().fill(1.);
    let mut second = f.workspace(4, None).unwrap();
    assert_eq!(second.as_mut_slice(), &[0.; 4]);
    let bytes = size_of::<[f64; 4]>();
    assert_eq!(root.memory_used_bytes(), held + 2 * bytes);
    root.cancel();
    assert!(matches!(
        f.workspace(1, None),
        Err(KktError::DeadlineExceeded)
    ));
    drop((f, second));
    assert_eq!(root.memory_used_bytes(), bytes);
    assert_eq!(first.as_mut_slice(), &[1.; 4]);
    drop(first);
    assert_eq!(root.memory_used_bytes(), 0);
    assert_eq!(child.memory_used_bytes(), 0);
}

#[test]
fn kkt_pivot_sign_retry_preserves_original_equations() {
    // The second Schur pivot is 1 - a², despite its positive input diagonal.
    // Forcing it to +1e-8 makes the third pivot -1 - a²/1e-8 overflow.
    let a = 2_f64.powi(504);
    let k = CscMatrix::from_triplets(
        &[0, 0, 1, 1, 2],
        &[0, 1, 1, 2, 2],
        &[1., a, 1., a, -1.],
        3,
        3,
    )
    .unwrap();
    use crate::linalg::ldl;
    // Raw LDL callers do not verify a recovered factor against the original K.
    assert!(matches!(
        ldl::factorize_quasidefinite_pre_permuted_cached_par(
            &k,
            &[0, 1, 2],
            None,
            None,
            None,
            faer::Par::Seq,
        ),
        Err(ldl::LdlError::SingularOrIndefinite)
    ));
    let ctx = budget(1 << 20);
    // The default path leaves recovery to the caller's regularization ladder.
    assert!(matches!(
        factorize_kkt_with_reserved_solve(
            &k,
            &k,
            &[0, 1, 2],
            None,
            &KktConfig::default(),
            None,
            faer::Par::Seq,
            &ctx,
        ),
        Err(KktError::SingularOrIndefinite)
    ));
    assert_eq!(ctx.memory_used_bytes(), 0);
    let f = PivotPolicy::RetryWithPivotSigns
        .factorize_with_reserved_solve(
            &k,
            &k,
            &[0, 1, 2],
            None,
            &KktConfig::default(),
            None,
            faer::Par::Seq,
            &ctx,
        )
        .unwrap();
    let mut out = [0.; 3];
    f.solve(&[1., a, 0.], &mut out).unwrap();
    assert_eq!(out, [1., 0., 0.]);
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), 0);
}
