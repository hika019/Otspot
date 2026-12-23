use super::*;
use crate::options::SolverOptions;
use otspot_num::{ScopeBudget, SolveContext, StopReason};

fn projected(memory: usize) -> (SolveContext, SolverOptions) {
    let parent = SolveContext::root(
        ScopeBudget::new()
            .with_memory_limit_bytes(memory)
            .with_work_limit(1),
    );
    let options = SolverOptions::default().with_context(&parent).unwrap();
    (parent, options)
}

#[test]
fn simplex_lu_does_not_run_without_a_memory_reservation() {
    let (root, opts) = projected(0);
    let a = CscMatrix::identity(2);
    assert!(LuBasis::new_with_options(&a, &[0, 1], &opts).is_err());
    assert_eq!(
        opts.solve_context.as_ref().unwrap().stop_reason(),
        Some(StopReason::MemoryBudgetExceeded)
    );
    assert_eq!(root.memory_peak_bytes(), 0);
    assert_eq!(root.work_used(), 0);
}

#[test]
fn simplex_lu_retains_storage_and_rolls_back_a_refused_refactor() {
    let a =
        CscMatrix::from_triplets(&[0, 1, 1, 0], &[0, 0, 1, 2], &[2., 1., 3., 4.], 2, 3).unwrap();
    let (root, opts) = projected(1 << 20);
    let mut lu = LuBasis::new_with_options(&a, &[0, 1], &opts).unwrap();
    let held = root.memory_used_bytes();
    assert!(held > 0);
    let busy = root.try_reserve_memory((1 << 20) - held).unwrap();
    assert!(lu.force_refactor_timed(&a, &[2, 1], None).is_err());
    assert_eq!(root.memory_used_bytes(), 1 << 20);
    drop(busy);
    let mut rhs = [4., 11.];
    lu.ftran_dense(&mut rhs);
    assert_eq!(rhs, [2., 3.]);
    assert_eq!(root.memory_used_bytes(), held);
    lu.force_refactor_timed(&a, &[2, 1], None).unwrap();
    let mut rhs = [4., 9.];
    lu.btran_dense(&mut rhs);
    assert_eq!(rhs, [1., 3.]);
    assert_eq!(root.work_used(), 0);
    drop(lu);
    assert_eq!(root.memory_used_bytes(), 0);
}

#[test]
fn simplex_lu_cancellation_reaches_existing_basis() {
    let (root, opts) = projected(1 << 20);
    let a = CscMatrix::identity(2);
    let mut lu = LuBasis::new_with_options(&a, &[0, 1], &opts).unwrap();
    root.cancel();
    assert!(matches!(
        lu.force_refactor_timed(&a, &[0, 1], None),
        Err(RefactorFailureReason::DeadlineExceeded)
    ));
    drop(lu);
    assert_eq!(root.memory_used_bytes(), 0);
}

#[test]
fn eta_reservation_is_atomic_and_released_on_refactor() {
    let (root, opts) = projected(1 << 20);
    let a = CscMatrix::identity(2);
    let mut lu = LuBasis::new_with_options(&a, &[0, 1], &opts).unwrap();
    let held = root.memory_used_bytes();
    let pivot = SparseVec::from_dense(&[2., 1.]);
    let busy = root.try_reserve_memory((1 << 20) - held).unwrap();
    assert!(lu.update(2, 0, &pivot).is_err());
    assert!(lu.is_fresh_factor_for(&[0, 1]));
    drop(busy);
    lu.update(2, 0, &pivot).unwrap();
    assert!(root.memory_used_bytes() > held);
    let mut rhs = [4., 5.];
    lu.ftran_dense(&mut rhs);
    assert_eq!(rhs, [2., 3.]);
    lu.force_refactor_timed(&a, &[0, 1], None).unwrap();
    assert_eq!(root.memory_used_bytes(), held);
    drop(lu);
    assert_eq!(root.memory_used_bytes(), 0);
}

#[test]
fn connected_banded_lu_fits_a_linear_budget_and_rejects_one_byte_short() {
    const N: usize = 4096;
    // Unit lower bidiagonal. L contains at most one additional entry per column.
    let indices: Vec<_> = (0..N).collect();
    let rows: Vec<_> = (0..N).chain(1..N).collect();
    let cols: Vec<_> = (0..N).chain(0..N - 1).collect();
    let matrix = CscMatrix::from_triplets(&rows, &cols, &vec![1.; rows.len()], N, N).unwrap();
    let (root, opts) = projected(1 << 22);
    let lu = LuBasis::new_with_options(&matrix, &indices, &opts).unwrap();
    let peak = root.memory_peak_bytes();
    let retained = root.memory_used_bytes();
    assert!(retained > 0 && peak >= retained);
    drop(lu);
    assert_eq!(root.memory_used_bytes(), 0);
    let (tight, opts) = projected(peak - 1);
    assert!(LuBasis::new_with_options(&matrix, &indices, &opts).is_err());
    assert_eq!(tight.memory_used_bytes(), 0);
}

#[test]
fn live_local_cancellation_reaches_a_projected_refactor() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    let flag = Arc::new(AtomicBool::new(false));
    let (root, mut opts) = projected(1 << 20);
    opts.extra_cancel_flags.push(flag.clone());
    let a = CscMatrix::identity(2);
    let mut lu = LuBasis::new_with_options(&a, &[0, 1], &opts).unwrap();
    flag.store(true, Ordering::Release);
    assert!(matches!(
        lu.update(2, 0, &SparseVec::from_dense(&[2., 1.])),
        Err(SolverError::DeadlineExceeded)
    ));
    assert!(lu.is_fresh_factor_for(&[0, 1]));
    assert_eq!(
        lu.force_refactor_timed(&a, &[0, 1], None),
        Err(RefactorFailureReason::DeadlineExceeded)
    );
    assert_eq!(root.check(), Ok(()));
}
