//! Counting-allocator verification that MINRES Lanczos iterations,
//! workspace reuse, iterative refinement, and KKT refactor perform zero heap
//! allocations (issue 119).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use otspot_num::linalg::kkt_solver::{
    KktSolver, PreconditionedMinres, PreconditionedMinresWorkspace,
};
use otspot_num::linalg::minres::{
    matvec_sym_upper, pminres, pminres_with_workspace, MinresWorkspace,
};
use otspot_num::sparse::CscMatrix;

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc(size: usize) {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + size));
        }
    });
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

struct TrackingGuard;

impl TrackingGuard {
    fn start() -> Self {
        // Touch thread-locals before enabling tracking so TLS init is excluded.
        TRACKING.with(|t| t.set(false));
        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACKING.with(|t| t.set(true));
        Self
    }

    fn stop_and_read(self) -> (usize, usize) {
        TRACKING.with(|t| t.set(false));
        let count = ALLOC_COUNT.with(Cell::get);
        let bytes = ALLOC_BYTES.with(Cell::get);
        std::mem::forget(self);
        (count, bytes)
    }
}

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        TRACKING.with(|t| t.set(false));
    }
}

fn measure_allocs<F, R>(f: F) -> (usize, usize, R)
where
    F: FnOnce() -> R,
{
    let guard = TrackingGuard::start();
    let res = f();
    let (count, bytes) = guard.stop_and_read();
    (count, bytes, res)
}

fn no_precond(r: &[f64], z: &mut [f64]) {
    z.copy_from_slice(r);
}

fn build_spd_tridiag(n: usize) -> (CscMatrix, Vec<f64>) {
    let mut rows = Vec::with_capacity(2 * n);
    let mut cols = Vec::with_capacity(2 * n);
    let mut vals = Vec::with_capacity(2 * n);
    for j in 0..n {
        if j > 0 {
            rows.push(j - 1);
            cols.push(j);
            vals.push(-0.4);
        }
        rows.push(j);
        cols.push(j);
        vals.push(4.0 + (j % 7) as f64 * 0.2);
    }
    let k = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 0.5).collect();
    (k, b)
}

fn build_indefinite_saddle(n_top: usize, m_bot: usize, scale: f64) -> (CscMatrix, Vec<f64>) {
    let dim = n_top + m_bot;
    let mut rows = Vec::with_capacity(dim * 3);
    let mut cols = Vec::with_capacity(dim * 3);
    let mut vals = Vec::with_capacity(dim * 3);

    for j in 0..n_top {
        if j > 0 {
            rows.push(j - 1);
            cols.push(j);
            vals.push(0.2 * scale);
        }
        rows.push(j);
        cols.push(j);
        vals.push((3.5 + (j % 11) as f64 * 0.15) * scale);
    }
    for i in 0..m_bot {
        let col = n_top + i;
        // Couple bottom block to top block via sparse A^T entries
        let r0 = i % n_top;
        let r1 = (i * 3 + 1) % n_top;
        if r0 < r1 {
            rows.push(r0);
            cols.push(col);
            vals.push(0.45 * scale);
            rows.push(r1);
            cols.push(col);
            vals.push(-0.25 * scale);
        } else if r1 < r0 {
            rows.push(r1);
            cols.push(col);
            vals.push(-0.25 * scale);
            rows.push(r0);
            cols.push(col);
            vals.push(0.45 * scale);
        } else {
            rows.push(r0);
            cols.push(col);
            vals.push(0.45 * scale);
        }
        rows.push(col);
        cols.push(col);
        vals.push(-(2.5 + (i % 9) as f64 * 0.15) * scale);
    }

    let k = CscMatrix::from_triplets(&rows, &cols, &vals, dim, dim).unwrap();
    let b: Vec<f64> = (0..dim)
        .map(|i| ((i as f64) * 0.53).cos() + if i % 2 == 0 { 1.0 } else { -0.75 })
        .collect();
    (k, b)
}

fn relative_true_residual(k: &CscMatrix, b: &[f64], x: &[f64]) -> f64 {
    let mut kx = vec![0.0; b.len()];
    matvec_sym_upper(k, x, &mut kx);
    let res_norm = b
        .iter()
        .zip(kx.iter())
        .map(|(&bi, &ki)| (bi - ki).powi(2))
        .sum::<f64>()
        .sqrt();
    let b_norm = b.iter().map(|&bi| bi * bi).sum::<f64>().sqrt();
    if b_norm == 0.0 {
        res_norm
    } else {
        res_norm / b_norm
    }
}

/// Preallocated MinresWorkspace performs zero allocations across the entire solve
/// for both SPD and symmetric indefinite systems.
#[test]
fn pminres_with_workspace_zero_alloc_spd_and_indefinite() {
    let (k_spd, b_spd) = build_spd_tridiag(64);
    let mut ws = MinresWorkspace::with_capacity(512);
    let mut x_spd = vec![0.0; 64];

    let (allocs, bytes, stats) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k_spd, v, y),
            no_precond,
            &b_spd,
            &mut x_spd,
            1e-11,
            256,
            || false,
            &mut ws,
        )
    });
    assert!(stats.converged, "SPD solve must converge");
    assert!(stats.iters > 1, "must execute Lanczos iterations");
    assert_eq!(
        allocs, 0,
        "expected 0 allocs for SPD, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
    assert!(relative_true_residual(&k_spd, &b_spd, &x_spd) <= 1e-9);

    let (k_indef, b_indef) = build_indefinite_saddle(320, 192, 1.0);
    let mut x_indef = vec![0.0; 512];
    let (allocs, bytes, stats) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k_indef, v, y),
            no_precond,
            &b_indef,
            &mut x_indef,
            1e-10,
            1024,
            || false,
            &mut ws,
        )
    });
    assert!(stats.converged, "indefinite solve must converge");
    assert!(stats.iters > 5, "must execute multiple Lanczos iterations");
    assert_eq!(
        allocs, 0,
        "expected 0 allocs for indefinite solve, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
    assert!(relative_true_residual(&k_indef, &b_indef, &x_indef) <= 1e-8);
}

/// Even when starting from `pminres` (no caller workspace) or an empty
/// `MinresWorkspace::new()`, zero heap allocations occur inside Lanczos iterations.
#[test]
fn pminres_zero_alloc_inside_lanczos_iterations_without_prealloc() {
    let (k, b) = build_indefinite_saddle(48, 32, 1.0);

    // 1. Plain `pminres`: enable tracking after initial K*x0 matvec (call 1)
    let mut x = vec![0.0; 80];
    let mut mv_calls = 0usize;
    TRACKING.with(|t| t.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    let stats = pminres(
        |v, y| {
            mv_calls += 1;
            matvec_sym_upper(&k, v, y);
            if mv_calls == 1 {
                TRACKING.with(|t| t.set(true));
            }
        },
        no_precond,
        &b,
        &mut x,
        1e-10,
        300,
        || false,
    );
    TRACKING.with(|t| t.set(false));
    let iter_allocs = ALLOC_COUNT.with(Cell::get);
    let iter_bytes = ALLOC_BYTES.with(Cell::get);
    assert!(stats.converged);
    assert!(stats.iters > 5);
    assert_eq!(
        iter_allocs, 0,
        "Lanczos loop must perform 0 allocs, got {iter_allocs} ({iter_bytes} B)"
    );
    assert_eq!(iter_bytes, 0);

    // 2. Empty MinresWorkspace::new() warms up on first solve, then 0 allocs on reuse
    let mut ws = MinresWorkspace::new();
    let mut x1 = vec![0.0; 80];
    let s1 = pminres_with_workspace(
        |v, y| matvec_sym_upper(&k, v, y),
        no_precond,
        &b,
        &mut x1,
        1e-10,
        300,
        || false,
        &mut ws,
    );
    assert!(s1.converged);

    let b2: Vec<f64> = b.iter().map(|&v| -0.5 * v + 0.25).collect();
    let mut x2 = vec![0.0; 80];
    let (allocs, bytes, s2) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b2,
            &mut x2,
            1e-10,
            300,
            || false,
            &mut ws,
        )
    });
    assert!(s2.converged);
    assert_eq!(allocs, 0, "reused workspace must do 0 allocs");
    assert_eq!(bytes, 0);
    assert!(relative_true_residual(&k, &b2, &x2) <= 1e-8);
}

/// Zero RHS, early cancellation, and preconditioner failure followed by clean reuse
/// all perform zero allocations with a preallocated workspace.
#[test]
fn pminres_with_workspace_zero_alloc_edge_cases() {
    let (k, b) = build_indefinite_saddle(20, 12, 1.0);
    let n = b.len();
    let mut ws = MinresWorkspace::with_capacity(n);

    // Zero RHS
    let b_zero = vec![0.0; n];
    let mut x = vec![0.0; n];
    let (allocs, bytes, s_zero) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b_zero,
            &mut x,
            1e-12,
            100,
            || false,
            &mut ws,
        )
    });
    assert!(s_zero.converged);
    assert_eq!(s_zero.iters, 0);
    assert_eq!((allocs, bytes), (0, 0));

    // Early cancel
    let mut checks = 0usize;
    let (allocs, bytes, s_cancel) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-12,
            100,
            || {
                checks += 1;
                checks >= 3
            },
            &mut ws,
        )
    });
    assert!(!s_cancel.converged);
    assert_eq!((allocs, bytes), (0, 0));

    // Preconditioner failure (non-SPD)
    x.fill(0.0);
    let (allocs, bytes, s_bad) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            |r, z| {
                for (zi, &ri) in z.iter_mut().zip(r.iter()) {
                    *zi = -ri;
                }
            },
            &b,
            &mut x,
            1e-12,
            100,
            || false,
            &mut ws,
        )
    });
    assert!(!s_bad.converged);
    assert_eq!((allocs, bytes), (0, 0));

    // Clean recovery on the same workspace
    x.fill(0.0);
    let (allocs, bytes, s_ok) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-10,
            200,
            || false,
            &mut ws,
        )
    });
    assert!(s_ok.converged);
    assert_eq!((allocs, bytes), (0, 0));
    assert!(relative_true_residual(&k, &b, &x) <= 1e-8);
}

/// PreconditionedMinres: solve_with_workspace, sequential KktSolver::solve (internal
/// workspace reuse), iterative refinement, and same-pattern refactor all do zero allocs.
#[test]
fn preconditioned_minres_kkt_solve_ir_and_refactor_zero_alloc() {
    let n_top = 40;
    let m_bot = 24;
    let dim = n_top + m_bot;
    let (k1, rhs1) = build_indefinite_saddle(n_top, m_bot, 1.0);
    let (k2, rhs2) = build_indefinite_saddle(n_top, m_bot, 1.75);

    let mut solver = PreconditionedMinres::with_block_diag_inexact(k1.clone(), n_top, 1e-5, 2);
    let mut ws = PreconditionedMinresWorkspace::with_capacity(dim);
    let mut sol = vec![0.0; dim];

    // 1. Caller-owned workspace with IR=2
    let (allocs, bytes, res) =
        measure_allocs(|| solver.solve_with_workspace(&rhs1, &mut sol, None, &mut ws));
    res.expect("solve_with_workspace should converge");
    assert_eq!(
        allocs, 0,
        "solve_with_workspace (IR=2) expected 0 allocs, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
    assert!(relative_true_residual(&k1, &rhs1, &sol) <= 1e-8);

    // 2. Sequential KktSolver::solve (&self internal workspace reuse: predictor + corrector)
    let (allocs, bytes, res1) = measure_allocs(|| solver.solve(&rhs1, &mut sol, None));
    res1.expect("first KktSolver::solve should converge");
    assert_eq!((allocs, bytes), (0, 0));

    let (allocs, bytes, res2) = measure_allocs(|| solver.solve(&rhs2, &mut sol, None));
    res2.expect("second KktSolver::solve should converge");
    assert_eq!((allocs, bytes), (0, 0));

    // 3. Same-pattern refactor reuses m_inv_diag and CSC buffers with 0 allocs
    let (allocs, bytes, ref_res) = measure_allocs(|| solver.refactor(&k2, None));
    ref_res.expect("refactor should succeed");
    assert_eq!(
        allocs, 0,
        "same-pattern refactor expected 0 allocs, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);

    // 4. Post-refactor solve still performs 0 allocs and achieves tight true residual
    let (allocs, bytes, res3) =
        measure_allocs(|| solver.solve_with_workspace(&rhs2, &mut sol, None, &mut ws));
    res3.expect("post-refactor solve should converge");
    assert_eq!((allocs, bytes), (0, 0));
    assert!(relative_true_residual(&k2, &rhs2, &sol) <= 1e-8);
}

/// Worker-local workspaces run concurrently across threads with zero per-thread allocs.
#[test]
fn pminres_worker_local_workspaces_zero_alloc_in_parallel() {
    let (k, b) = build_indefinite_saddle(60, 40, 1.0);
    let n = b.len();

    let mut ref_ws = MinresWorkspace::with_capacity(n);
    let mut x_ref = vec![0.0; n];
    let s_ref = pminres_with_workspace(
        |v, y| matvec_sym_upper(&k, v, y),
        no_precond,
        &b,
        &mut x_ref,
        1e-10,
        400,
        || false,
        &mut ref_ws,
    );
    assert!(s_ref.converged);

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..4 {
            let k_ref = &k;
            let b_ref = &b;
            let x_expected = &x_ref;
            handles.push(scope.spawn(move || {
                let mut ws = MinresWorkspace::with_capacity(n);
                let mut x = vec![0.0; n];
                let (allocs, bytes, stats) = measure_allocs(|| {
                    pminres_with_workspace(
                        |v, y| matvec_sym_upper(k_ref, v, y),
                        no_precond,
                        b_ref,
                        &mut x,
                        1e-10,
                        400,
                        || false,
                        &mut ws,
                    )
                });
                assert!(stats.converged);
                assert_eq!((allocs, bytes), (0, 0));
                for i in 0..n {
                    assert_eq!(x[i].to_bits(), x_expected[i].to_bits());
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
    });
}

/// Large-scale (n = 10_000) sparse symmetric indefinite solve performs zero allocations
/// with a preallocated workspace and achieves tight true residual.
#[test]
fn pminres_large_scale_n10000_zero_alloc() {
    let (k, b) = build_indefinite_saddle(6_000, 4_000, 1.0);
    let n = b.len();
    assert_eq!(n, 10_000);

    let mut ws = MinresWorkspace::with_capacity(n);
    let mut x = vec![0.0; n];

    let (allocs, bytes, stats) = measure_allocs(|| {
        pminres_with_workspace(
            |v, y| matvec_sym_upper(&k, v, y),
            no_precond,
            &b,
            &mut x,
            1e-10,
            2_000,
            || false,
            &mut ws,
        )
    });
    assert!(
        stats.converged,
        "n=10000 should converge (iters={}, res={:.3e})",
        stats.iters, stats.residual_estimate
    );
    assert!(stats.iters > 5);
    assert_eq!(
        allocs, 0,
        "n=10000 solve expected 0 allocs, got {allocs} ({bytes} B)"
    );
    assert_eq!(bytes, 0);
    let rel_res = relative_true_residual(&k, &b, &x);
    assert!(
        rel_res <= 1e-8,
        "n=10000 true relative residual {rel_res:.3e} exceeds 1e-8"
    );
}
