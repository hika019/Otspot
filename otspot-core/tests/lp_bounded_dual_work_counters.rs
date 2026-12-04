//! Public-path sentinels for the bounded-dispatch terminal-verification
//! counters (issues 118 / 140).
//!
//! The counters instrument `bounded_core::iterate`'s terminal verification
//! (fresh-reverify FTRAN, mint refactorizations, ub-scan deadline checks)
//! as THREAD-LOCAL cells. This file anchors the wiring on the PUBLIC solve
//! path in the file's own integration-test process with `threads = 1`
//! (same attribution contract as `mip_work_counters.rs`).
//!
//! Issue 149 removed the priced dual iteration body (BTRAN/PRICE/BFRT/eta/
//! rho counters included — issue 139 measured `pivot_commits = 0` on the
//! full corpus), so the remaining fields measure exactly the pass that
//! runs on every bounded-dispatch LP solve: (a) the mint's fresh-reverify
//! FTRAN fires, and (b) the ub-violation scan completes one full row scan.
//!
//! Revert-fail story: removing the reverify increment makes (a) fail;
//! reverting the `eta_count() > 0` fresh-factorization reuse in the mint
//! makes the refactor guard sentinel fail.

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
fn bounded_terminal_verify_counters_track_public_lp_solve() {
    // #149 再構成: 旧名 `bounded_dual_work_counters_track_public_lp_solve` は
    // priced+終端の全 counter を検証する契約で、counter 削除により assert が
    // in-place で減る形は AGENTS 規約違反となる。旧契約テストは削除し、終端
    // 検証 counter のみを検証する新契約として改名で再導入している。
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
    // (b) The ub-violation scan runs on the verification pass and completes
    // a full row scan even when the pass mints Optimal.
    assert!(
        a.ubscan_deadline_checks > 0,
        "the verification pass completes its ub row scan (snapshot {a:?})"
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

/// Issue 140 sentinel (public path): the cold bounded solve carries no LU
/// etas at the terminal mint, so `eta_count() == 0` and the fresh
/// factorization `iterate` already built must be *reused* — no LU
/// refactorization may run inside the mint. Reverting the `eta_count() > 0`
/// guard in `mint_bounded_optimal_after_fresh_reverify` makes the last
/// assertion fail (refactors would equal the reverify mint count >= 1).
/// #149 再構成: 旧名 `bounded_mint_reuses_fresh_factorization_when_no_pivots`
/// の premise assert (`pivot_commits == 0`) は counter 自体の削除で成立不能に
/// なるため、assert の in-place 削除ではなく旧契約テストの削除 + premise なし
/// (snapshot 表示で代替) の新名テストとして再導入した。
#[test]
fn bounded_cold_mint_refactor_guard_zero_refactors() {
    std::env::remove_var("OTSPOT_LP_WORK_STATS");
    reset_lp_bounded_dual_work_counters();
    solve_once();
    let s = lp_bounded_dual_work_snapshot();
    assert!(
        s.ftran_reverify_calls >= 1,
        "premise: the mint ran (snapshot {s:?})"
    );
    assert_eq!(
        s.reverify_refactor_calls, 0,
        "zero-eta mint must not re-factorize (snapshot {s:?})"
    );
}
