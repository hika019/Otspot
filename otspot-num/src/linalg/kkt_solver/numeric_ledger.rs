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
