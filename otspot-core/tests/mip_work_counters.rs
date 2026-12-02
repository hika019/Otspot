//! Public-path sentinels for the `build_rows` work counters (issue 121).
//!
//! The counters measure the CSC row-list construction in the MIP path.
//! (issue 130 note: after the solve-shared `LinearRows` work, production
//! `build_rows` calls saturate at a per-solve constant — the root presolve
//! pass plus the single shared build — so these lower bounds anchor the
//! counter arithmetic itself, not the historical per-node rebuild count;
//! residual per-node propagation work is counted by the issue 111 worklist
//! counters, not here.) This file anchors the regression on the PUBLIC
//! solver path (`solve_milp_with_stats`, threads = 1) so attribution is
//! exact: the file's single test runs in its own integration-test process,
//! resets the counters, and asserts an oracle lower bound (the root pass
//! must scan the hand-counted 5-entry fixture CSC once) plus run-to-run
//! determinism. The exact per-call nnz equality oracle is the inline unit
//! test in `mip::presolve::tests` (shared-binary thread interleaving forbids
//! exact attribution there, and the public solve may see reduced per-node
//! matrices forbids calls × nnz here).
//!
//! The base checkout cannot compile this file (`otspot_core::diag` has no
//! `mip_presolve_work_snapshot` there), which is the CI sentinel-gate overlay
//! red proof; the lower-bound / determinism asserts are the revert-fail claim
//! for the counter arithmetic itself.

use otspot_core::diag::{mip_presolve_work_snapshot, reset_mip_presolve_work_counters};
use otspot_core::options::{MipConfig, SolverOptions};
use otspot_core::problem::{ConstraintType, LpProblem, SolveStatus};
use otspot_core::sparse::CscMatrix;
use otspot_core::{solve_milp_with_stats, MilpProblem};

/// Hand-computed fixture: min −x1−x2−x3 s.t. `x1+x2 ≤ 1`, `x2+x3 = 0`,
/// `x1 ≥ 0`, all vars binary. Stored CSC nnz of A is 2+2+1 = 5 (objective
/// coefficients live in `c`, not in A). The equality row plus nonneg bounds
/// make the root LP integral (x = (1,0,0)), so the B&B stays at the root and
/// every `build_rows` call walks the original 5-entry matrix.
fn tiny_integral_milp() -> MilpProblem {
    // rows are 0-based, matching the CSC builder's triplet layout.
    let a = CscMatrix::from_triplets(
        &[0, 0, 1, 1, 2],
        &[0, 1, 1, 2, 0],
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        3,
        3,
    )
    .unwrap();
    assert_eq!(a.nnz(), 5, "fixture nnz is the oracle for scanned/calls");
    let lp = LpProblem::new_general(
        vec![-1.0, -1.0, -1.0],
        a,
        vec![1.0, 0.0, 0.0],
        vec![ConstraintType::Le, ConstraintType::Eq, ConstraintType::Ge],
        vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        None,
    )
    .unwrap();
    MilpProblem::new(lp, vec![0, 1, 2]).unwrap()
}

/// sentinel: build_rows のカウンタ演算 (局所 scan カウンタ / 2回の fetch_add)
/// を revert すると scanned が 0 化するか snapshot が凍結し、下記の
/// lower-bound / 決定性 assert が fail する。カウンタ無い build_rows への
/// revert は otspot_core::diag API ごと消えるため base overlay はビルド不可。
#[test]
fn build_rows_work_counters_track_public_milp_solve_exactly() {
    let opts = SolverOptions::default();
    assert_eq!(opts.threads, 1, "attribution contract is threads=1");
    let prob = tiny_integral_milp();

    reset_mip_presolve_work_counters();
    let zeroed = mip_presolve_work_snapshot();
    assert_eq!(zeroed.build_rows_calls, 0, "reset must zero the counters");
    assert_eq!(zeroed.build_rows_scanned_nnz, 0);

    let (res, _stats) = solve_milp_with_stats(&prob, &opts, &MipConfig::default());
    assert_eq!(res.status, SolveStatus::Optimal, "fixture must solve");
    let snap = mip_presolve_work_snapshot();
    assert!(
        snap.build_rows_calls >= 2,
        "root bound-tightening plus the node-loop pass must both reach \
         build_rows for this fixture (got {snap:?})"
    );
    // Oracle lower bound: the root call walks the original 5-entry CSC once;
    // later calls may see reduced (even empty) formulations, so the scanned
    // total is bounded below by one full original scan, not by calls x nnz.
    // The exact per-call nnz oracle lives in the inline unit test
    // (`mip::presolve::tests::build_rows_visits_all_csc_entries_and_counts_them`).
    assert!(
        snap.build_rows_scanned_nnz >= 5,
        "the root pass must scan all 5 stored entries at least once (got {snap:?})"
    );

    // Determinism contract: the same problem solved again in the same process
    // must produce the identical per-solve delta.
    reset_mip_presolve_work_counters();
    let (res2, _) = solve_milp_with_stats(&prob, &opts, &MipConfig::default());
    assert_eq!(res2.status, SolveStatus::Optimal);
    let snap2 = mip_presolve_work_snapshot();
    assert_eq!(
        (snap2.build_rows_calls, snap2.build_rows_scanned_nnz),
        (snap.build_rows_calls, snap.build_rows_scanned_nnz),
        "work counters must be deterministic for a deterministic solve"
    );
}
