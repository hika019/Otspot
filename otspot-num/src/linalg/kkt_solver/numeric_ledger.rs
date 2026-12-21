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

// Two columns, three upper entries, two-vector solve.
const CSC_TWO: usize = size_of::<[usize; 6]>() + size_of::<[f64; 3]>();
const ITER_TWO: usize = CSC_TWO + 7 * size_of::<[f64; 2]>();

#[test]
fn checked_factor_exact_peak_and_charged_fallback() {
    let k = matrix();
    let (peak, numeric) = expected(&k);
    let retained = numeric + CSC_TWO + size_of::<[f64; 2]>();
    let peak = peak.max(retained);
    for (limit, bytes, direct) in [(peak - 1, ITER_TWO, false), (peak, retained, true)] {
        let ctx = budget(limit);
        let f = factor(&k, &ctx, None).unwrap();
        assert_eq!(matches!(f, KktFactor::Direct(_)), direct);
        assert_eq!(ctx.memory_used_bytes(), bytes);
        if direct {
            assert_eq!(ctx.memory_peak_bytes(), peak);
        }
        let mut x = [0.; 2];
        f.solve(&[3., 0.], &mut x).unwrap();
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-10));
        assert_eq!(ctx.stop_reason(), None);
        drop(f);
        assert_eq!(ctx.memory_used_bytes(), 0);
    }
}

#[test]
fn checked_sibling_releases_minres_and_retries_with_cached_plan() {
    let k = matrix();
    let (peak, numeric) = expected(&k);
    let held = numeric + CSC_TWO + size_of::<[f64; 2]>();
    let root = budget(peak.max(held) + held - 1);
    let child = root.child(ScopeBudget::new());
    let first = factor(&k, &root, None).unwrap();
    let plan = first.symbolic_arc().unwrap();
    std::thread::scope(|s| {
        s.spawn(|| {
            let it = factor(&k, &child, Some(&first)).unwrap();
            assert!(it.is_iterative());
            assert_eq!(child.memory_used_bytes(), ITER_TWO);
            assert_eq!(root.memory_used_bytes(), held + ITER_TWO);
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
        Some(1),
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

const STAR_CSC: usize =
    (STAR_N + 1 + STAR_ENTRIES) * size_of::<usize>() + STAR_ENTRIES * size_of::<f64>();
const STAR_ITER: usize = STAR_CSC + 7 * STAR_N * size_of::<f64>();
#[test]
fn star_order_selects_charged_backend() {
    for hub_first in [true, false] {
        let parent = SolveContext::default();
        let mut f = star_factor(&parent, hub_first, STAR_ENTRIES, None).unwrap();
        if hub_first {
            assert!(f.is_iterative());
            assert_eq!(parent.memory_peak_bytes(), STAR_ITER);
            assert_eq!(parent.memory_used_bytes(), STAR_ITER);
        } else {
            assert!(matches!(f, KktFactor::Direct(_)));
        }
        check_star_solution(&mut f);
        drop(f);
        assert_eq!(parent.memory_used_bytes(), 0);
        assert_eq!(parent.stop_reason(), None);
    }
}

#[test]
fn star_cached_and_uncached_charge_fallback_and_release_before_retry() {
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
    for (plan, child_peak) in [
        (None, STAR_ITER),
        (Some(&direct), numeric_peak.max(STAR_ITER)),
    ] {
        let mut it = star_factor(&child, true, DENSE_ENTRIES, plan).unwrap();
        assert!(it.is_iterative());
        assert_eq!(child.memory_peak_bytes(), child_peak);
        assert_eq!(parent.memory_peak_bytes(), busy.bytes() + STAR_ITER);
        assert_eq!(parent.memory_used_bytes(), busy.bytes() + STAR_ITER);
        check_star_solution(&mut it);
        drop(it);
        assert_eq!(child.memory_used_bytes(), 0);
        assert_eq!(child.stop_reason(), None);
    }
    let capped = parent.child(ScopeBudget::new().with_memory_limit_bytes(STAR_ITER - 1));
    assert!(matches!(
        star_factor(&capped, true, DENSE_ENTRIES, Some(&direct)),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(capped.memory_peak_bytes(), 0);
    drop(busy);
    let mut retry = star_factor(&child, true, DENSE_ENTRIES, None).unwrap();
    assert!(matches!(retry, KktFactor::Direct(_)));
    assert_eq!(parent.memory_used_bytes(), retained);
    check_star_solution(&mut retry);
    drop(retry);
    assert_eq!(parent.stop_reason(), None);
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
fn solve_ledger_busy_parent_denies_both_backends_without_leaks() {
    let k = matrix();
    let root = budget(1 << 20);
    let busy = root
        .try_reserve_memory(root.remaining_memory_bytes().unwrap())
        .unwrap();
    assert!(matches!(
        factorize_kkt_with_reserved_solve(
            &k,
            &k,
            &[0, 1],
            None,
            &KktConfig::default(),
            Some(1),
            None,
            faer::Par::Seq,
            &root
        ),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(root.memory_used_bytes(), busy.bytes());
    assert_eq!(root.stop_reason(), None);
    drop(busy);
    assert_eq!(root.memory_used_bytes(), 0);
}

fn force_minres(ctx: &SolveContext, ir: usize) -> Result<KktFactor, KktError> {
    let k = matrix();
    factorize_kkt_pre_permuted_cached_par_with_context(
        &k,
        &k,
        &[0, 1],
        None,
        &KktConfig {
            max_l_nnz: 1,
            minres_ir: ir,
            ..Default::default()
        },
        Some(1),
        None,
        faer::Par::Seq,
        ctx,
    )
}

#[test]
fn minres_ledger_zero_limit_never_bypasses_budget() {
    let ctx = budget(0);
    assert!(matches!(
        force_minres(&ctx, 0),
        Err(KktError::WouldExceedMemory)
    ));
    assert_eq!(ctx.memory_used_bytes(), 0);
    assert_eq!(ctx.stop_reason(), None);
}

#[test]
fn minres_ledger_exact_peak_and_concurrent_workspace() {
    for ir in [0, 1] {
        let workspace = (6 + 2 * ir) * size_of::<[f64; 2]>();
        let held = size_of::<[usize; 6]>() + size_of::<[f64; 5]>() + workspace;
        let root = budget(held + workspace);
        let mut busy = root.try_reserve_memory(workspace + 1).unwrap();
        assert!(matches!(
            force_minres(&root, ir),
            Err(KktError::WouldExceedMemory)
        ));
        busy.shrink(workspace);
        let KktFactor::Iterative(f) = force_minres(&root, ir).unwrap() else {
            panic!()
        };
        assert_eq!(root.memory_used_bytes(), held + workspace);
        let guard = f.workspace.lock().unwrap();
        let mut out = [7., 8.];
        assert!(matches!(
            f.solve(&[3., 0.], &mut out, None),
            Err(KktError::WouldExceedMemory)
        ));
        assert_eq!(out, [7., 8.]);
        drop(busy);
        f.solve(&[3., 0.], &mut out, None).unwrap();
        assert!(out.iter().all(|x| (x - 1.).abs() < 1e-9));
        assert_eq!(root.memory_used_bytes(), held);
        drop(guard);
        drop(f);
        assert_eq!(root.memory_used_bytes(), 0);
        assert_eq!(root.stop_reason(), None);
    }
}

#[test]
fn minres_ledger_refactor_is_atomic_and_honors_stop() {
    let ctx = budget(1 << 20);
    let KktFactor::Iterative(mut f) = force_minres(&ctx, 0).unwrap() else {
        panic!()
    };
    let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[3., -2.], 2, 2).unwrap();
    let busy = ctx
        .try_reserve_memory(ctx.remaining_memory_bytes().unwrap())
        .unwrap();
    assert!(matches!(
        f.refactor(&k, None),
        Err(KktError::WouldExceedMemory)
    ));
    let mut out = [0.; 2];
    f.solve(&[3., 0.], &mut out, None).unwrap();
    assert!(out.iter().all(|x| (x - 1.).abs() < 1e-9));
    drop(busy);
    f.refactor(&k, None).unwrap();
    f.solve(&[3., -2.], &mut out, None).unwrap();
    assert!(out.iter().all(|x| (x - 1.).abs() < 1e-9));
    ctx.cancel();
    assert!(matches!(
        f.refactor(&matrix(), None),
        Err(KktError::DeadlineExceeded)
    ));
    assert!(matches!(
        f.solve(&[3., -2.], &mut out, None),
        Err(KktError::DeadlineExceeded)
    ));
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), 0);
}

#[test]
fn common_selection_charges_cached_perm_and_auto_fallback() {
    let k = matrix();
    for limit in [0, ITER_TWO - 1, ITER_TWO] {
        let ctx = budget(limit);
        let cfg = KktConfig {
            max_l_nnz: 1,
            ..Default::default()
        };
        let solved = factorize_kkt_with_cached_perm_par_with_context(
            &k,
            &[1, 0],
            None,
            &cfg,
            Some(1),
            faer::Par::Seq,
            &ctx,
        );
        if limit < ITER_TWO {
            assert!(matches!(solved, Err(KktError::WouldExceedMemory)));
        } else {
            let f = solved.unwrap();
            assert!(f.is_iterative());
            assert_eq!(ctx.memory_used_bytes(), ITER_TWO);
            let mut out = [0.; 2];
            f.solve(&[4., -1.], &mut out).unwrap();
            assert!((out[0] - 1.).abs() < 1e-10 && (out[1] - 2.).abs() < 1e-10);
        }
        assert_eq!(ctx.memory_used_bytes(), 0);
        let mut auto = AutoKktSolver::with_context(2, 1, &ctx);
        let status = auto.refactor(&k, None);
        if limit < ITER_TWO {
            assert!(matches!(status, Err(KktError::WouldExceedMemory)));
            assert_eq!(auto.last_backend(), None);
        } else {
            status.unwrap();
            assert_eq!(auto.last_backend(), Some(KktBackend::Iterative));
            assert_eq!(ctx.memory_used_bytes(), ITER_TWO);
            let mut out = [0.; 2];
            auto.solve(&[3., 0.], &mut out, None).unwrap();
            assert!(out.iter().all(|v| (v - 1.).abs() < 1e-10));
        }
        assert_eq!(ctx.stop_reason(), None);
        drop(auto);
        assert_eq!(ctx.memory_used_bytes(), 0);
    }
}

#[test]
fn minres_ledger_deadline_and_external_workspace_do_not_expand_storage() {
    let ctx = budget(ITER_TWO);
    let f = force_minres(&ctx, 0).unwrap();
    let mut ws = PreconditionedMinresWorkspace::new();
    let mut out = [5., 6.];
    assert!(matches!(
        f.solve_with_deadline_and_workspace(&[3., 0.], &mut out, Some(Instant::now()), &mut ws),
        Err(KktError::DeadlineExceeded)
    ));
    assert_eq!(out, [5., 6.]);
    f.solve_with_deadline_and_workspace(&[3., 0.], &mut out, None, &mut ws)
        .unwrap();
    assert_eq!(ws.minres_capacity(), 0);
    assert!(out.iter().all(|v| (v - 1.).abs() < 1e-10));
    assert_eq!(ctx.memory_peak_bytes(), ITER_TWO);
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), 0);
}

#[test]
fn minres_ledger_independent_factor_overwrite_needs_both_matrix_copies() {
    let replacement = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[3., -2.], 2, 2).unwrap();
    let new_matrix_and_diag = size_of::<[usize; 5]>() + size_of::<[f64; 4]>();
    let ctx = budget(ITER_TWO + new_matrix_and_diag);
    let KktFactor::Iterative(mut f) = force_minres(&ctx, 0).unwrap() else {
        panic!()
    };
    f.refactor(&replacement, None).unwrap();
    assert_eq!(ctx.memory_peak_bytes(), ITER_TWO + new_matrix_and_diag);
    let held = new_matrix_and_diag + size_of::<[f64; 12]>();
    assert_eq!(ctx.memory_used_bytes(), held);
    for _ in 0..2 {
        f.refactor(&matrix(), None).unwrap();
        assert_eq!(ctx.memory_used_bytes(), ITER_TWO);
        f.refactor(&replacement, None).unwrap();
        assert_eq!(ctx.memory_used_bytes(), held);
    }
    drop(f);
    assert_eq!(ctx.memory_used_bytes(), 0);
}

#[test]
fn all_backends_solve_the_same_permuted_saddle_point_and_stop_after_cancel() {
    // K = [[2,1],[1,-1]]. Hand-computed RHS for [1,2] and [-2,3].
    let k = matrix();
    for (dd_ldl, max_l_nnz) in [(false, 3), (true, 3), (false, 0)] {
        let ctx = budget(1 << 20);
        let cfg = KktConfig {
            dd_ldl,
            max_l_nnz,
            ..Default::default()
        };
        let factor = factorize_kkt_with_cached_perm_par_with_context(
            &k,
            &[1, 0],
            None,
            &cfg,
            Some(1),
            faer::Par::Seq,
            &ctx,
        )
        .unwrap();
        assert_eq!(factor.is_iterative(), max_l_nnz == 0);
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
fn checked_solve_rejects_wrong_dimensions_before_growing_workspace() {
    let k = matrix();
    let ctx = budget(1 << 20);
    for cfg in [
        KktConfig::default(),
        KktConfig {
            dd_ldl: true,
            ..Default::default()
        },
        KktConfig {
            max_l_nnz: 0,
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
    assert!(
        PreconditionedMinres::with_context(&CscMatrix::new(2, 1), None, 1e-6, 0, None, &ctx)
            .is_err()
    );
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
