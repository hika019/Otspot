//! Public-path sentinels for the bounded-dual work counters (issue 118).
//!
//! The counters instrument the `bounded_core::iterate` loop (BTRAN/FTRAN
//! call sites, pricing scan widths, deadline-check frequency, rho support)
//! as THREAD-LOCAL cells. This file anchors the wiring on the PUBLIC solve
//! path in the file's own integration-test process with `threads = 1`
//! (same attribution contract as `mip_work_counters.rs`).
//!
//! What the Phase A corpus measurement (issue 118) established: on a cold
//! bounded-dispatch solve the loop MINTS Optimal after its first iteration
//! — the cold BSF basis carries no primal infeasibility to repair, so the
//! priced path (BTRAN/PRICE/at_upper/RC) never runs. The strict per
//! priced-iteration counter equalities therefore live in the inline unit
//! test `bounded_dual_work_counters_count_loop_sites_exactly` (which drives
//! `iterate` directly with an injected infeasibility), while this file
//! proves (a) the mint-side counter fires through the public path, and
//! (b) the priced-side counters stay exactly zero for this cold solve —
//! the no-op proof for the dispatch-policy observation above.
//!
//! Revert-fail story: removing the reverify increment makes (a) fail;
//! moving any priced-side increment to a site that runs before a priced
//! iteration exists (e.g. hoisting it out of its loop) makes (b) fail.

use otspot_core::diag::{
    lp_bounded_dual_work_snapshot, lp_bounded_dual_work_stats_enabled,
    reset_lp_bounded_dual_work_counters, LpBoundedDualWorkSnapshot,
};
use otspot_core::options::SolverOptions;
use otspot_core::problem::{ConstraintType, LpProblem, SolveStatus};
use otspot_core::solve_lp_with;
use otspot_core::sparse::CscMatrix;

/// Boxed LP (finite upper bounds force the bounded/BFRT dispatch) with a
/// primal-feasible slack cold basis after the builder's row negation:
/// min −3x0−2x1−x2−4x3 s.t. −x0−x1 ≤ −2, x1+x2 ≤ 6, x2+x3 ≤ 10, all
/// variables in [0, 10]. Independent oracle: x0 only appears in the ≥ row
/// so x0 = 10; for the rest, 2x1+x2+4x3 under x1+x2 ≤ 6, x2+x3 ≤ 10 equals
/// 52−5·x2 (x1 = 6−x2, x3 = 10), maximised at x2 = 0 → 52. Hand optimum
/// x = (10, 6, 0, 10), obj = −(30+12+0+40) = −82.
fn boxed_chain_lp() -> LpProblem {
    let a = CscMatrix::from_triplets(
        &[0, 0, 1, 1, 2, 2],
        &[0, 1, 1, 2, 2, 3],
        &[-1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        3,
        4,
    )
    .unwrap();
    LpProblem::new_general(
        vec![-3.0, -2.0, -1.0, -4.0],
        a,
        vec![-2.0, 6.0, 10.0],
        vec![ConstraintType::Le; 3],
        vec![(0.0, 10.0); 4],
        None,
    )
    .unwrap()
}

fn solve_once() {
    let opts = SolverOptions::default();
    assert_eq!(opts.threads, 1, "attribution contract is threads=1");
    // Presolve stays ON (production default): the bounded dispatch is
    // entered from the presolve-reduced shape; the raw boxed shape with
    // `presolve = false` solves on the non-bounded path and the mint
    // counter never fires.
    let res = solve_lp_with(&boxed_chain_lp(), &opts);
    assert!(
        matches!(res.status, SolveStatus::Optimal),
        "fixture must terminate Optimal; got {:?}",
        res.status
    );
    assert!(
        (res.objective - (-82.0)).abs() < 1e-6,
        "hand oracle: x = (10, 6, 0, 10) gives obj −82; got {}",
        res.objective
    );
}

#[test]
fn bounded_dual_work_counters_track_public_lp_solve() {
    std::env::remove_var("OTSPOT_LP_WORK_STATS");
    assert!(!lp_bounded_dual_work_stats_enabled());

    reset_lp_bounded_dual_work_counters();
    assert_eq!(
        lp_bounded_dual_work_snapshot(),
        LpBoundedDualWorkSnapshot::default(),
        "reset must zero every counter"
    );

    solve_once();
    let a = lp_bounded_dual_work_snapshot();
    // (a) Wiring: the bounded dispatch minted its Optimal through the
    // fresh-reverify FTRAN in `mint_bounded_optimal_after_fresh_reverify`.
    assert!(
        a.ftran_reverify_calls >= 1,
        "bounded Optimal mint must fire on the public path (snapshot {a:?})"
    );
    // (b) First-exit proof of the bounded-dispatch observation: a cold
    // bounded solve with a primal-feasible initial x_B exits the dual loop
    // in its first iteration (`leaving_row.is_none()` right after the
    // ub-scan), so every *priced-side* counter stays 0. The ub-violation
    // scan runs before the leaving selection and completes, so it honestly
    // contributes one full row scan (its deadline-check count is > 0 even
    // though the iteration mints Optimal without pricing).
    assert_eq!(
        a.btran_calls, 0,
        "cold feasible start must not price (snapshot {a:?})"
    );
    assert_eq!(a.price_cols_scanned, 0);
    assert_eq!(a.price_deadline_checks, 0);
    assert_eq!(a.atupper_refresh_cols, 0);
    assert!(
        a.ubscan_deadline_checks > 0,
        "the terminal iteration completes its ub row scan (snapshot {a:?})"
    );
    assert_eq!(a.ftran_alpha_calls, 0);
    assert_eq!(a.ftran_eta_calls, 0);
    assert_eq!(a.pivot_commits, 0);
    assert_eq!(a.rc_cols_updated, 0);
    // Env gate: without OTSPOT_LP_WORK_STATS the O(m) rho scan never runs.
    assert_eq!(
        a.rho_iters, 0,
        "rho scan must stay off without the env gate"
    );

    // Determinism: same input, same build → identical counter snapshots.
    reset_lp_bounded_dual_work_counters();
    solve_once();
    assert_eq!(
        lp_bounded_dual_work_snapshot(),
        a,
        "two identical solves must produce identical counters"
    );
}

/// Issue 140 sentinel (public path): the cold bounded solve commits zero
/// pivots, so `eta_count() == 0` at the terminal mint and the fresh
/// factorization `iterate` already built must be *reused* — no LU
/// refactorization may run inside the mint. Reverting the `eta_count() > 0`
/// guard in `mint_bounded_optimal_after_fresh_reverify` makes the last
/// assertion fail (refactors would equal the reverify mint count ≥ 1).
#[test]
fn bounded_mint_reuses_fresh_factorization_when_no_pivots() {
    std::env::remove_var("OTSPOT_LP_WORK_STATS");
    reset_lp_bounded_dual_work_counters();
    solve_once();
    let s = lp_bounded_dual_work_snapshot();
    assert!(
        s.ftran_reverify_calls >= 1,
        "premise: the mint ran (snapshot {s:?})"
    );
    assert_eq!(s.pivot_commits, 0, "premise: no eta was ever appended");
    assert_eq!(
        s.reverify_refactor_calls, 0,
        "zero-eta mint must not re-factorize (snapshot {s:?})"
    );
}
