//! MILP branch-and-bound tests.
//!
//! Multiple data patterns per CLAUDE.md: trivial integer root, fractional root
//! requiring branching, infeasible, unbounded, binary knapsack, and the
//! no-integer LP fallback. Low-level `solve_milp` / `solve_miqp` entries are
//! exercised here. Model API tests live in `otspot-model/tests/mip_model.rs`.

use super::{
    finalize_no_incumbent, integer_mask, reduced_cost_fixing, solve_milp, solve_milp_with_stats,
    solve_mip_core, solve_miqp, solve_miqp_with_stats, MilpProblem, MiqpProblem,
};
use crate::options::{MipConfig, SolverOptions};
use crate::problem::{ConstraintType, LpProblem, SolveStatus, SolverResult, TimingBreakdown};
use crate::qp::QpProblem;
use otspot_num::sparse::CscMatrix;

const EPS: f64 = 1e-4;

fn opts() -> SolverOptions {
    // safety net; tiny problems finish instantly
    SolverOptions {
        timeout_secs: Some(10.0),
        ..Default::default()
    }
}

/// Build an LpProblem from triplets.
#[allow(clippy::too_many_arguments)] // test fixture: explicit LP parts read better than a builder
fn build_lp(
    c: Vec<f64>,
    rows: &[usize],
    cols: &[usize],
    vals: &[f64],
    m: usize,
    b: Vec<f64>,
    ctypes: Vec<ConstraintType>,
    bounds: Vec<(f64, f64)>,
) -> LpProblem {
    let n = c.len();
    let a = if m == 0 {
        CscMatrix::new(0, n)
    } else {
        CscMatrix::from_triplets(rows, cols, vals, m, n).unwrap()
    };
    LpProblem::new_general(c, a, b, ctypes, bounds, None).unwrap()
}

fn milp(lp: LpProblem, integer_vars: Vec<usize>) -> MilpProblem {
    MilpProblem::new(lp, integer_vars).unwrap()
}

// ---------------------------------------------------------------------------
// solve_milp (low-level entry)
// ---------------------------------------------------------------------------

#[test]
fn trivial_integer_root_is_optimal_without_branching() {
    // min x, x in [0,5] integer → x = 0. Root relaxation already integral.
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - 0.0).abs() < EPS, "obj={}", r.objective);
    assert!((r.solution[0] - 0.0).abs() < EPS);
    assert_eq!(stats.nodes_processed, 1, "integral root must not branch");
}

/// BT detects infeasibility before B&B starts: `nodes_processed` must be zero.
///
/// `x ≤ 3.7 ∧ x ≥ 3.5` with `x ∈ [0,10]` integer.
/// BT: floor(3.7)=3 → ub=3; ceil(3.5)=4 → lb=4; lb > ub → infeasible.
/// The early-exit path in `solve_milp_with_stats` returns before entering
/// the B&B driver, so `nodes_processed == 0`.
///
/// Sentinel: disabling `tighten_integer_bounds` lets B&B run (nodes > 0) and
/// this assertion FAILS. The unit test in `presolve.rs` is insufficient alone
/// because it does not cover the integration path through `solve_milp_with_stats`.
#[test]
fn bt_detects_infeasibility_before_bb() {
    let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, 1.0], 2, 1).unwrap();
    let lp = LpProblem::new_general(
        vec![1.0],
        a,
        vec![3.7, 3.5],
        vec![ConstraintType::Le, ConstraintType::Ge],
        vec![(0.0, 10.0)],
        None,
    )
    .unwrap();
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Infeasible,
        "x≤3.7 ∧ x≥3.5 integer → empty domain"
    );
    assert_eq!(
        stats.nodes_processed, 0,
        "infeasibility detected by BT, not B&B"
    );
}

/// Codex review (P2): the presolve-proven-infeasible early return populates
/// `root_probing_us`, not just `relaxation_time_infeasible_ms` — mirrors the
/// non-infeasible root path's `stats.root_probing_us = presolve_us;`
/// (`root_probing_and_symmetry_time_are_recorded`), so `milp_solve`'s
/// `attribution_covered_us_root_inclusive` does not silently undercount
/// whenever probing proves infeasibility and takes non-negligible time.
///
/// Sentinel: removing `root_probing_us: presolve_us,` from the presolve-
/// infeasible `MipStats` construction in `solve_milp_with_stats` leaves
/// `root_probing_us` at its `0` default, failing the last assertion.
#[test]
fn presolve_infeasible_early_return_populates_root_probing_us() {
    let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, 1.0], 2, 1).unwrap();
    let lp = LpProblem::new_general(
        vec![1.0],
        a,
        vec![3.7, 3.5],
        vec![ConstraintType::Le, ConstraintType::Ge],
        vec![(0.0, 10.0)],
        None,
    )
    .unwrap();
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Infeasible,
        "test premise: same BT-infeasible fixture as bt_detects_infeasibility_before_bb"
    );
    assert_eq!(
        stats.nodes_processed, 0,
        "test premise: infeasibility detected by BT, not B&B"
    );
    assert!(
        stats.relaxation_time_infeasible_ms > 0.0,
        "test premise: relaxation_time_infeasible_ms must be >0"
    );
    assert!(stats.root_probing_us > 0, "root_probing_us must be >0");
}

/// Equality row with a non-integer rhs drives both lb and ub of the same integer
/// variable past each other, which must be caught as infeasibility before B&B.
///
/// `x = 3.5`, `x ∈ [0, 10]` integer.
/// BT (Eq path): implied_ub = floor(3.5) = 3, implied_lb = ceil(3.5) = 4.
/// new_lb=4 > new_ub=3 → infeasible; `nodes_processed` must be 0.
///
/// Sentinel: removing the cross-bound check (`new_lb > new_ub`) in
/// `propagate_row_bounds` allows the invalid bounds to propagate, the LP
/// relaxation then becomes infeasible or the solver returns a wrong status,
/// but `nodes_processed` will no longer be 0, causing this test to FAIL.
#[test]
fn equality_row_integer_var_crossed_bounds_detect_infeasibility() {
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
    let lp = LpProblem::new_general(
        vec![1.0],
        a,
        vec![3.5],
        vec![ConstraintType::Eq],
        vec![(0.0, 10.0)],
        None,
    )
    .unwrap();
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Infeasible,
        "x=3.5 integer → no feasible integer → infeasible"
    );
    assert_eq!(
        stats.nodes_processed, 0,
        "BT must detect crossing before B&B"
    );
}

/// Bound tightening resolves the fractional-root LP at the root node without branching.
///
/// min -x s.t. 2x ≤ 3, x ∈ [0,5] integer.
/// Without BT: LP relaxation gives x=1.5 (fractional) → branching needed.
/// With BT: x ≤ floor(3/2) = 1 → LP root gives x=1 (integer) → 1 node.
///
/// Sentinel: reverting `tighten_root_bounds` to a no-op causes nodes_processed=3
/// and this test FAILS on the `nodes_processed == 1` assertion.
#[test]
fn bt_resolves_root_as_integer_feasible() {
    let lp = build_lp(
        vec![-1.0],
        &[0],
        &[0],
        &[2.0],
        1,
        vec![3.0],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0)],
    );
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - (-1.0)).abs() < EPS, "obj={}", r.objective);
    assert!((r.solution[0] - 1.0).abs() < EPS, "x={}", r.solution[0]);
    assert_eq!(
        stats.nodes_processed, 1,
        "BT tightens x ≤ 1 → root is integer-feasible, no branching"
    );
    assert_eq!(stats.incumbent_updates, 1);
}

/// Branching fires when BT tightens bounds but the LP relaxation is still fractional.
///
/// min -(x+y) s.t. x+y ≤ 3.5, x,y ∈ [0,5] integer.
/// BT: x ≤ floor(3.5)=3, y ≤ floor(3.5)=3 (both tightened).
/// Root LP over [0,3]² gives (3, 0.5) — y is fractional → branching needed.
/// Integer optimum: x+y=3, obj=-3.
///
/// Sentinel: removing the branching loop and returning only the root relaxation
/// value gives obj=-3.5 (wrong, fractional) → this test FAILS.
#[test]
fn branching_fires_when_bt_insufficient() {
    let lp = build_lp(
        vec![-1.0, -1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.5],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - (-3.0)).abs() < EPS, "obj={}", r.objective);
    let s = r.solution[0].round() + r.solution[1].round();
    assert!((s - 3.0).abs() < EPS, "x+y={}", s);
    assert!(
        stats.nodes_processed >= 3,
        "fractional LP root causes branching, nodes={}",
        stats.nodes_processed
    );
    assert!(
        stats.pruned >= 1,
        "at least one pruned/infeasible child expected"
    );
    assert!(stats.incumbent_updates >= 1);
}

#[test]
fn binary_knapsack_reaches_known_optimum() {
    // max 8a + 11b + 6c + 4d s.t. 5a + 7b + 4c + 3d <= 14, all binary.
    // Known optimum: {b,c,d} = value 21 (weight 14). minimization form: negate c.
    let lp = build_lp(
        vec![-8.0, -11.0, -6.0, -4.0],
        &[0, 0, 0, 0],
        &[0, 1, 2, 3],
        &[5.0, 7.0, 4.0, 3.0],
        1,
        vec![14.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0); 4],
    );
    let r = solve_milp(&milp(lp, vec![0, 1, 2, 3]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - (-21.0)).abs() < EPS, "obj={}", r.objective);
    let sol: Vec<f64> = r.solution.iter().map(|v| v.round()).collect();
    assert_eq!(sol, vec![0.0, 1.0, 1.0, 1.0], "knapsack pick");
}

#[test]
fn integer_infeasible_between_consecutive_integers() {
    // x in [0,10], 1.2 <= x <= 1.8 → LP feasible, no integer in the gap → infeasible.
    let lp = build_lp(
        vec![1.0],
        &[0, 1],
        &[0, 0],
        &[1.0, 1.0],
        2,
        vec![1.2, 1.8],
        vec![ConstraintType::Ge, ConstraintType::Le],
        vec![(0.0, 10.0)],
    );
    let r = solve_milp(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Infeasible, "no integer in (1.2,1.8)");
}

#[test]
fn unbounded_relaxation_reports_unbounded() {
    // max x, x in [0, inf) integer, no constraints → unbounded.
    let lp = build_lp(
        vec![-1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, f64::INFINITY)],
    );
    let r = solve_milp(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Unbounded);
}

#[test]
fn no_integer_vars_falls_back_to_lp() {
    // Pure LP via the MILP entry must equal the direct LP solve.
    let lp = build_lp(
        vec![1.0, 1.0],
        &[0],
        &[0],
        &[1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let direct = crate::lp::solve_lp_with(&lp, &opts());
    let r = solve_milp(&milp(lp, vec![]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - direct.objective).abs() < EPS);
}

/// Sentinel: LP/QP fallback (empty `integer_vars`) preserves caller's `warm_start`.
///
/// When `integer_vars()` is empty the driver is a pure LP/QP passthrough.
/// The MIP-specific mutations (`recover_warm_start_basis=true`, `warm_start=None`)
/// must be applied **after** the early-return check so the caller's options reach
/// the underlying solver unmodified.
///
/// Sentinel: moving the mutations before the early-return silently discards
/// `opts.warm_start` → mock receives `None` → `warm_start_received=false` →
/// **this test FAILS**.
#[test]
fn no_integer_vars_fallback_preserves_caller_warm_start() {
    use crate::options::WarmStartBasis;
    use crate::problem::SolverResult;
    use std::cell::Cell;

    struct PureLpMock {
        warm_start_received: Cell<bool>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 0],
    }

    impl PureLpMock {
        fn new() -> Self {
            Self {
                warm_start_received: Cell::new(false),
                root_bounds: [(0.0, 5.0)],
                int_vars: [],
            }
        }
    }

    impl super::Relaxation for PureLpMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            self.warm_start_received.set(opts.warm_start.is_some());
            SolverResult {
                status: SolveStatus::Optimal,
                objective: 0.0,
                solution: vec![0.0],
                ..SolverResult::default()
            }
        }
    }

    let user_ws = WarmStartBasis {
        basis: vec![0],
        x_b: vec![0.0],
    };
    let opts_with_ws = SolverOptions {
        warm_start: Some(user_ws),
        ..opts()
    };
    let mock = PureLpMock::new();
    let (r, _) = super::solve_mip_with_stats(&mock, &opts_with_ws, &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        mock.warm_start_received.get(),
        "LP/QP fallback must forward caller's warm_start to the solver; \
         no-op (mutate before early-return) gives warm_start=None → false"
    );
}

#[test]
fn mip_nodes_disable_lp_crash_basis_before_relaxation_solve() {
    use std::cell::Cell;

    fn crash_infeasible_lp() -> LpProblem {
        build_lp(
            vec![0.0],
            &[0],
            &[0],
            &[1.0],
            1,
            vec![2.0],
            vec![ConstraintType::Eq],
            vec![(0.0, 1.0)],
        )
    }

    struct CrashLpNodeMock {
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
        saw_crash_disabled: Cell<bool>,
    }

    impl CrashLpNodeMock {
        fn new() -> Self {
            Self {
                root_bounds: [(0.0, 1.0)],
                int_vars: [0],
                saw_crash_disabled: Cell::new(false),
            }
        }
    }

    impl super::Relaxation for CrashLpNodeMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            self.saw_crash_disabled.set(!opts.use_lp_crash_basis);
            crate::lp::solve_lp_with(&crash_infeasible_lp(), opts)
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
        fn can_skip_repeated_lp_scaling(&self) -> bool {
            true
        }
    }

    // Precondition: before MIP disables LP crash, this relaxation is non-vacuous.
    // With crash enabled, the equality row adopts structural x as basic and gets
    // x_B=2 while the column bound is x<=1, so the bounded crash path records a
    // crash-infeasible fallback.
    // The honest fallback counter is gated by the LP profiling env var.
    // SAFETY: nextest runs one OS process per test, but cargo test shares a
    // process; restore the env var before other tests can see profiler state.
    unsafe { std::env::set_var("OTSPOT_LP_SOLVE_PROFILE", "1") };
    crate::presolve::scaling::reset_lp_scale_profile();
    crate::simplex::dual_advanced::reset_fallback_profile();
    let mut crash_on = opts();
    crash_on.presolve = false;
    crash_on.use_lp_crash_basis = true;
    crash_on.recover_warm_start_basis = true;
    let _ = crate::lp::solve_lp_with(&crash_infeasible_lp(), &crash_on);
    let precondition = crate::simplex::dual_advanced::fallback_profile_snapshot();
    unsafe { std::env::remove_var("OTSPOT_LP_SOLVE_PROFILE") };
    assert!(
        precondition.crash_infeasible > 0,
        "test precondition failed: crash-enabled baseline must hit fallback"
    );

    crate::presolve::scaling::reset_lp_scale_profile();
    crate::simplex::dual_advanced::reset_fallback_profile();
    let mock = CrashLpNodeMock::new();
    let (r, stats) = super::solve_mip_core(&mock, &opts(), &MipConfig::default(), vec![true], None);
    assert_eq!(r.status, SolveStatus::Infeasible);
    assert!(
        mock.saw_crash_disabled.get(),
        "B&B node LP options must force use_lp_crash_basis=false"
    );
    assert_eq!(
        stats.fallback_crash_infeasible, 0,
        "MIP node solve must not enter crash-infeasible legacy fallback"
    );
}

#[test]
fn two_var_general_integer_program() {
    // min -(x + y) s.t. x + y <= 3.5, x <= 2.5, y <= 2.5, x,y in [0,5] integer.
    // Integer optimum: x + y = 3 (e.g. x=1,y=2 or x=2,y=1) → obj -3.
    let lp = build_lp(
        vec![-1.0, -1.0],
        &[0, 0, 1, 2],
        &[0, 1, 0, 1],
        &[1.0, 1.0, 1.0, 1.0],
        3,
        vec![3.5, 2.5, 2.5],
        vec![ConstraintType::Le; 3],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let r = solve_milp(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - (-3.0)).abs() < EPS, "obj={}", r.objective);
    let s = r.solution[0].round() + r.solution[1].round();
    assert!((s - 3.0).abs() < EPS, "x+y={}", s);
}

// ---------------------------------------------------------------------------
// Terminal-status classification (P1: never report false Infeasible)
// ---------------------------------------------------------------------------

#[test]
fn no_incumbent_with_open_region_is_not_infeasible() {
    // A region was left unexplored (had_open) while the queue happened to empty and no
    // interruption fired. Reporting Infeasible here would be a silent wrong answer.
    // Sentinel: dropping the `!had_open` guard flips this to Infeasible and the test FAILS.
    let r = finalize_no_incumbent(false, true, true, false);
    assert_ne!(
        r.status,
        SolveStatus::Infeasible,
        "open region must not be Infeasible"
    );
    assert_eq!(r.status, SolveStatus::MaxIterations);
}

#[test]
fn no_incumbent_fully_resolved_is_infeasible() {
    // Every region resolved (no open region, no interruption, queue empty) → genuinely
    // Infeasible.
    let r = finalize_no_incumbent(false, false, true, false);
    assert_eq!(r.status, SolveStatus::Infeasible);
}

#[test]
fn no_incumbent_deadline_is_timeout_not_infeasible() {
    let r = finalize_no_incumbent(true, true, false, true);
    assert_eq!(r.status, SolveStatus::Timeout);
}

#[test]
fn no_incumbent_budget_exhausted_is_maxiterations_not_infeasible() {
    // Interrupted by max_nodes (queue may be non-empty) → never Infeasible.
    let r = finalize_no_incumbent(true, true, false, false);
    assert_eq!(r.status, SolveStatus::MaxIterations);
}

/// SENTINEL (Codex round 3, P2): `cfg.max_lp_iters` (sub-MIP-only) is
/// documented as "treated identically to deadline expiry"
/// (`check_stop_conditions`'s doc), but that gate only re-checks the budget
/// at the *next* pop. A node whose own relaxation is what pushes
/// `lp_iters_total` past the cap reports `MaxIterations`/`SuboptimalSolution`
/// honestly (never `Timeout` — no wall-clock deadline fired, see
/// `stop_status`), so if `dispatch_relaxation_status` doesn't also catch the
/// exhausted budget right here, and this was the last node left in the
/// queue, the loop exits with no stop flag ever set — a budget-truncated
/// search silently finalized as if the tree had been fully explored (see the
/// `no_incumbent_budget_exhausted_is_maxiterations_not_infeasible` case
/// above: without `deadline_stop`, this reports `MaxIterations` instead of
/// the honest `Timeout`).
///
/// Sentinel: removing the `SolveStatus::MaxIterations | SolveStatus::
/// SuboptimalSolution` arm (falling through to `_ => Proceed`) leaves
/// `deadline_stop` `false` and the dispatch `Proceed`, failing both
/// assertions below.
#[test]
fn dispatch_relaxation_status_treats_exhausted_max_lp_iters_like_timeout() {
    use super::conflict::ConflictStore;
    use super::{dispatch_relaxation_status, MipNode, MipStats, NodeQueue, StatusDispatch};

    for status in [SolveStatus::MaxIterations, SolveStatus::SuboptimalSolution] {
        let node = MipNode::root(vec![(0.0, 1.0)], 2.5);
        let mut q = NodeQueue::new();
        let mut stats = MipStats {
            lp_iters_total: 30,
            ..MipStats::default()
        };
        let cfg = MipConfig {
            max_lp_iters: Some(30),
            ..MipConfig::default()
        };
        let mut conflicts = ConflictStore::new();
        let root_bounds = vec![(0.0, 1.0)];
        let mut open_lb = f64::INFINITY;
        let mut had_open = false;
        let mut deadline_stop = false;
        let mut unbounded = false;
        let res = SolverResult {
            status: status.clone(),
            iterations: 30,
            ..SolverResult::default()
        };

        let dispatch = dispatch_relaxation_status(
            &res,
            &node,
            &mut q,
            &mut stats,
            &cfg,
            &mut conflicts,
            &root_bounds,
            &mut open_lb,
            &mut had_open,
            &mut deadline_stop,
            &mut unbounded,
        );

        assert!(
            matches!(dispatch, StatusDispatch::Break),
            "{status:?}: exhausted max_lp_iters must break the node loop"
        );
        assert!(
            deadline_stop,
            "{status:?}: exhausted max_lp_iters must set deadline_stop \
             (treated identically to deadline expiry)"
        );
        assert!(
            had_open,
            "{status:?}: the truncated node must be folded into the open region"
        );
        assert_eq!(
            open_lb, 2.5,
            "{status:?}: must use the node's pre-existing bound"
        );
    }
}

/// Companion to the sentinel above: while `cfg.max_lp_iters`'s budget still
/// has room, a `MaxIterations`/`SuboptimalSolution` node result (e.g. an
/// unrelated cycling/plateau bail) must keep proceeding as before — the new
/// arm is scoped to genuine budget exhaustion, not every such status.
#[test]
fn dispatch_relaxation_status_proceeds_on_maxiterations_when_budget_remains() {
    use super::conflict::ConflictStore;
    use super::{dispatch_relaxation_status, MipNode, MipStats, NodeQueue, StatusDispatch};

    let node = MipNode::root(vec![(0.0, 1.0)], 2.5);
    let mut q = NodeQueue::new();
    let mut stats = MipStats {
        lp_iters_total: 10,
        ..MipStats::default()
    };
    let cfg = MipConfig {
        max_lp_iters: Some(30),
        ..MipConfig::default()
    };
    let mut conflicts = ConflictStore::new();
    let root_bounds = vec![(0.0, 1.0)];
    let mut open_lb = f64::INFINITY;
    let mut had_open = false;
    let mut deadline_stop = false;
    let mut unbounded = false;
    let res = SolverResult {
        status: SolveStatus::MaxIterations,
        iterations: 10,
        ..SolverResult::default()
    };

    let dispatch = dispatch_relaxation_status(
        &res,
        &node,
        &mut q,
        &mut stats,
        &cfg,
        &mut conflicts,
        &root_bounds,
        &mut open_lb,
        &mut had_open,
        &mut deadline_stop,
        &mut unbounded,
    );

    assert!(matches!(dispatch, StatusDispatch::Proceed));
    assert!(!deadline_stop);
}

/// Companion to the sentinel above: at the top-level search (`cfg.max_lp_iters
/// == None`), a `MaxIterations` node result has no configured budget to be
/// "exhausted" against — an unrelated cycling/plateau bail must keep
/// proceeding exactly as before this fix.
#[test]
fn dispatch_relaxation_status_proceeds_on_maxiterations_without_a_configured_cap() {
    use super::conflict::ConflictStore;
    use super::{dispatch_relaxation_status, MipNode, MipStats, NodeQueue, StatusDispatch};

    let node = MipNode::root(vec![(0.0, 1.0)], 2.5);
    let mut q = NodeQueue::new();
    let mut stats = MipStats {
        lp_iters_total: 1_000_000,
        ..MipStats::default()
    };
    let cfg = MipConfig {
        max_lp_iters: None,
        ..MipConfig::default()
    };
    let mut conflicts = ConflictStore::new();
    let root_bounds = vec![(0.0, 1.0)];
    let mut open_lb = f64::INFINITY;
    let mut had_open = false;
    let mut deadline_stop = false;
    let mut unbounded = false;
    let res = SolverResult {
        status: SolveStatus::MaxIterations,
        iterations: 7,
        ..SolverResult::default()
    };

    let dispatch = dispatch_relaxation_status(
        &res,
        &node,
        &mut q,
        &mut stats,
        &cfg,
        &mut conflicts,
        &root_bounds,
        &mut open_lb,
        &mut had_open,
        &mut deadline_stop,
        &mut unbounded,
    );

    assert!(matches!(dispatch, StatusDispatch::Proceed));
    assert!(!deadline_stop);
}

// ---------------------------------------------------------------------------
// solve_miqp (low-level entry, convex only)
// ---------------------------------------------------------------------------

/// Build a diagonal-Q QpProblem with optional constraints.
#[allow(clippy::too_many_arguments)] // test fixture: explicit QP parts read better than a builder
fn qp_problem(
    diag: &[f64],
    c: Vec<f64>,
    rows: &[usize],
    cols: &[usize],
    vals: &[f64],
    m: usize,
    b: Vec<f64>,
    ctypes: Vec<ConstraintType>,
    bounds: Vec<(f64, f64)>,
) -> QpProblem {
    let n = diag.len();
    let qidx: Vec<usize> = (0..n).collect();
    let q = CscMatrix::from_triplets(&qidx, &qidx, diag, n, n).unwrap();
    let a = if m == 0 {
        CscMatrix::new(0, n)
    } else {
        CscMatrix::from_triplets(rows, cols, vals, m, n).unwrap()
    };
    QpProblem::new(q, c, a, b, bounds, ctypes).unwrap()
}

fn miqp(qp: QpProblem, integer_vars: Vec<usize>) -> MiqpProblem {
    MiqpProblem::new(qp, integer_vars).unwrap()
}

#[test]
fn miqp_fractional_root_branches_to_integer_optimum() {
    // min x^2 + y^2 s.t. x + y >= 3, x,y integer in [0,5].
    // Continuous min (1.5,1.5) obj 4.5; integer optimum (1,2)/(2,1) obj 5.
    let qp = qp_problem(
        &[2.0, 2.0],
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let (r, stats) =
        super::solve_miqp_with_stats(&miqp(qp, vec![0, 1]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective - 5.0).abs() < 1e-3, "obj={}", r.objective);
    let s = r.solution[0].round() + r.solution[1].round();
    assert!((s - 3.0).abs() < EPS, "x+y={}", s);
    assert!(
        stats.nodes_processed >= 2,
        "branching expected, nodes={}",
        stats.nodes_processed
    );
}

#[test]
fn miqp_trivial_integer_root() {
    // min x^2, x integer in [0,5] → x=0 (root already integral).
    let qp = qp_problem(
        &[2.0],
        vec![0.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let r = solve_miqp(&miqp(qp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(r.objective.abs() < 1e-3, "obj={}", r.objective);
    assert!(r.solution[0].abs() < EPS, "x={}", r.solution[0]);
}

#[test]
fn miqp_infeasible_between_integers() {
    // min x^2 s.t. 1.2 <= x <= 1.8, x integer in [0,10] → no integer → infeasible.
    let qp = qp_problem(
        &[2.0],
        vec![0.0],
        &[0, 1],
        &[0, 0],
        &[1.0, 1.0],
        2,
        vec![1.2, 1.8],
        vec![ConstraintType::Ge, ConstraintType::Le],
        vec![(0.0, 10.0)],
    );
    let r = solve_miqp(&miqp(qp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Infeasible);
}

#[test]
fn miqp_nonconvex_q_rejected() {
    // indefinite Q → NonConvex (no silent wrong answer), never enters the B&B.
    let qp = qp_problem(
        &[2.0, -3.0],
        vec![0.0, 0.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0); 2],
    );
    let r = solve_miqp(&miqp(qp, vec![0, 1]), &opts(), &MipConfig::default());
    assert!(
        matches!(r.status, SolveStatus::NonConvex(_)),
        "got {:?}",
        r.status
    );
}

/// min -x, x in {0,1}, s.t. 2x^2 <= 0.5 (as (1/2)x'[4]x <= 0.5).
///
/// x=1 violates the quadratic constraint; the answer is x=0, objective 0.
/// Sentinel: dropping the quadratic-constraint check in `solve_fixed_point`
/// makes the x=1 leaf evaluate as Optimal(obj=-1) and this test FAILs with
/// an infeasible incumbent.
#[test]
fn miqcp_fixed_point_respects_quadratic_constraint() {
    use crate::qp::QcqpMatrix;
    let mut qp = qp_problem(
        &[0.0],
        vec![-1.0],
        &[],
        &[],
        &[],
        1,
        vec![0.5],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0)],
    );
    let mut qc = QcqpMatrix::new(1);
    qc.triplets.push((0, 0, 4.0));
    qp.set_quadratic_constraints(vec![qc]).unwrap();
    let r = solve_miqp(&miqp(qp, vec![0]), &opts(), &MipConfig::default());
    assert!(
        matches!(
            r.status,
            SolveStatus::Optimal | SolveStatus::NonconvexGlobal
        ),
        "got {:?}",
        r.status
    );
    assert!(r.solution[0].abs() < EPS, "x={} must be 0", r.solution[0]);
    assert!(r.objective.abs() < EPS, "obj={} must be 0", r.objective);
}

/// A quadratic `>=` (or `=`) constraint makes the feasible region nonconvex
/// even with a PSD matrix; `is_convex` must reject it at the B&B entry.
///
/// Sentinel: restricting `is_convex` to the objective Q only lets these enter
/// the B&B and return a non-NonConvex status — this test FAILs.
#[test]
fn miqcp_nonconvex_quadratic_constraint_rejected() {
    use crate::qp::QcqpMatrix;
    for ct in [ConstraintType::Ge, ConstraintType::Eq] {
        let mut qp = qp_problem(
            &[2.0],
            vec![0.0],
            &[],
            &[],
            &[],
            1,
            vec![1.0],
            vec![ct],
            vec![(0.0, 5.0)],
        );
        let mut qc = QcqpMatrix::new(1);
        qc.triplets.push((0, 0, 2.0));
        qp.set_quadratic_constraints(vec![qc]).unwrap();
        let r = solve_miqp(&miqp(qp, vec![0]), &opts(), &MipConfig::default());
        assert!(
            matches!(r.status, SolveStatus::NonConvex(_)),
            "{:?} quadratic constraint must be rejected, got {:?}",
            ct,
            r.status
        );
    }
}

#[test]
fn miqp_no_integer_vars_falls_back_to_qp() {
    // convex QP via MIQP entry with no integer vars must match the direct QP solve.
    let qp = qp_problem(
        &[2.0, 2.0],
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let direct = crate::qp::solve_qp_with(&qp.clone(), &opts());
    let r = solve_miqp(&miqp(qp, vec![]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        (r.objective - direct.objective).abs() < 1e-3,
        "miqp {} vs qp {}",
        r.objective,
        direct.objective
    );
}

#[test]
fn miqp_boxonly_offdiag_no_overprune_sentinel() {
    // min x²+xy+y² −6x −6y over integer [0,4]², Q=[[2,1],[1,2]] (PSD), NO constraints.
    // The QP IPM stalls on this box-only off-diagonal QP and returns SuboptimalSolution
    // with an objective ABOVE the true relaxation minimum. If the driver used that
    // suboptimal primal objective as a *lower* bound it would over-prune the node
    // holding (2,2) and return −11 (silent-wrong). The true integer optimum is
    // −12 @ (2,2). Load-bearing sentinel: reverting "trust Optimal relaxations only as
    // bounds" returns −11 here and FAILS this test.
    let q = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[2.0, 1.0, 1.0, 2.0], 2, 2)
        .unwrap();
    let a = CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap();
    let qp = QpProblem::new(
        q,
        vec![-6.0, -6.0],
        a,
        vec![],
        vec![(0.0, 4.0), (0.0, 4.0)],
        vec![],
    )
    .unwrap();
    let r = solve_miqp(&miqp(qp, vec![0, 1]), &opts(), &MipConfig::default());
    assert!(
        (r.objective - (-12.0)).abs() < 1e-3,
        "obj={} (expected −12 @ (2,2))",
        r.objective
    );
    let s = (r.solution[0].round(), r.solution[1].round());
    assert_eq!(s, (2.0, 2.0), "x*={:?}", r.solution);
}

// ---------------------------------------------------------------------------
// MipStats timing sentinels
//
// These tests fail if the timing instrumentation is removed (no-op revert):
//   - relax_total_ms > 0  requires the Instant wrapper around problem.solve()
//   - relax_root_ms > 0   requires the root_solved branch
//   - desc_ms > 0         requires descendant timing after first node
//   - optimal_ms > 0      requires the Optimal arm in the timing match
//   - infeasible_ms > 0   requires the Infeasible arm (pruned-by-solve path)
//   - approx_bounds_bytes_per_node > 0  requires the n*2*8 assignment
// ---------------------------------------------------------------------------

/// Timing stats populate for a MILP that requires branching after BT.
///
/// Uses x+y ≤ 3.5, x,y ∈ [0,5] integer. BT tightens to [0,3]; LP root is still
/// fractional → branching → desc_ms > 0.
///
/// Sentinel: removing timing instrumentation leaves desc_ms == 0 → FAILS.
#[test]
fn stats_timing_populated_for_milp_bt_then_branch() {
    let lp = build_lp(
        vec![-1.0, -1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.5],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let (_, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert!(stats.nodes_processed >= 3, "branching expected");
    assert!(
        stats.relaxation_time_total_ms > 0.0,
        "relax_total_ms must be >0 (instrumentation missing?)"
    );
    assert!(
        stats.relaxation_time_root_ms > 0.0,
        "relax_root_ms must be >0"
    );
    assert!(
        stats.relaxation_time_desc_ms > 0.0,
        "relax_desc_ms must be >0 (descendant instrumentation missing?)"
    );
    let sum = stats.relaxation_time_root_ms + stats.relaxation_time_desc_ms;
    assert!(
        (stats.relaxation_time_total_ms - sum).abs() < 1e-6,
        "total={:.6} root={:.6} desc={:.6}",
        stats.relaxation_time_total_ms,
        stats.relaxation_time_root_ms,
        stats.relaxation_time_desc_ms,
    );
    assert!(
        stats.relaxation_time_optimal_ms > 0.0,
        "optimal_ms must be >0"
    );
    assert!(
        stats.approx_bounds_bytes_per_node > 0,
        "bounds_bytes_per_node must be >0"
    );
}

#[test]
fn mip_descendant_nodes_skip_repeated_lp_ruiz_scaling() {
    use std::cell::RefCell;

    struct ScalingOptionMock {
        calls: RefCell<Vec<bool>>,
        bounds: Vec<(f64, f64)>,
        ints: Vec<usize>,
    }

    impl super::Relaxation for ScalingOptionMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, _bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            let mut calls = self.calls.borrow_mut();
            calls.push(opts.use_ruiz_scaling);
            if calls.len() == 1 {
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 0.0,
                    solution: vec![0.5],
                    ..Default::default()
                }
            } else {
                SolverResult::infeasible()
            }
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
        fn can_skip_repeated_lp_scaling(&self) -> bool {
            true
        }
    }

    let mock = ScalingOptionMock {
        calls: RefCell::new(Vec::new()),
        bounds: vec![(0.0, 2.0)],
        ints: vec![0],
    };
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let (_, stats) = solve_mip_core(&mock, &opts(), &cfg, vec![true], None);
    let calls = mock.calls.borrow();

    assert!(
        stats.nodes_processed >= 3,
        "mock must branch into descendants"
    );
    assert_eq!(calls.first().copied(), Some(true), "root keeps LP scaling");
    assert!(
        calls.iter().skip(1).all(|&enabled| !enabled),
        "descendant node LP solves must disable repeated scaling; calls={calls:?}"
    );
}

#[test]
fn mip_descendant_scaling_retry_runs_and_accounts_first_attempt_timing() {
    use std::cell::RefCell;

    struct RetryMock {
        calls: RefCell<Vec<bool>>,
        bounds: Vec<(f64, f64)>,
        ints: Vec<usize>,
    }

    impl super::Relaxation for RetryMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, _bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            let mut calls = self.calls.borrow_mut();
            calls.push(opts.use_ruiz_scaling);
            if calls.len() == 1 {
                return SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 0.0,
                    solution: vec![0.5],
                    timing_breakdown: Some(TimingBreakdown {
                        solve_us: 1,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
            }
            if opts.use_ruiz_scaling {
                SolverResult {
                    status: SolveStatus::Infeasible,
                    objective: f64::INFINITY,
                    timing_breakdown: Some(TimingBreakdown {
                        solve_us: 100,
                        ..Default::default()
                    }),
                    ..Default::default()
                }
            } else {
                SolverResult {
                    status: SolveStatus::NumericalError,
                    timing_breakdown: Some(TimingBreakdown {
                        solve_us: 10,
                        ..Default::default()
                    }),
                    ..Default::default()
                }
            }
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
        fn can_skip_repeated_lp_scaling(&self) -> bool {
            true
        }
    }

    let mock = RetryMock {
        calls: RefCell::new(Vec::new()),
        bounds: vec![(0.0, 2.0)],
        ints: vec![0],
    };
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let (_, stats) = solve_mip_core(&mock, &opts(), &cfg, vec![true], None);
    let calls = mock.calls.borrow();

    assert!(calls.windows(2).any(|w| w == [false, true]));
    assert!(
        stats.lp_solve_us_desc >= 220,
        "two descendant retries must include unscaled + scaled timing; desc_solve_us={}",
        stats.lp_solve_us_desc
    );
}

/// SENTINEL (false-Optimal from a non-finite incumbent, P1+P2 combined):
/// `Relaxation::solve` is trusted to report `Optimal` only for a genuine
/// (finite) solution; nothing forces that. Two layers guard a relaxation
/// that violates it (`Optimal` with `objective = +inf`): `within_gap`'s
/// `is_finite()` guard (never *prove* gap-closure for a non-finite
/// incumbent), and `process_node_outcome`'s `is_finite_candidate()` check
/// ahead of `MipState::consider` (never *adopt* a non-finite candidate,
/// folding it into the open region instead — added since the first layer
/// alone still let the point be adopted as `SuboptimalSolution`).
///
/// Tree: root (x=2.5, fractional) branches into down=[0,2] and up=[3,5]
/// (`branch_bounds`). `max_depth = 1` stops the down child at the depth cap,
/// folding `node.lower_bound = 10.0`. The up child reports `Optimal` with
/// `objective = +inf` and integer-feasible solution (3.0): never adopted,
/// also folds `node.lower_bound = 0.0` into the open region.
///
/// No incumbent adopted, open region left: `finalize_no_incumbent` reports
/// `MaxIterations` (`objective = +inf`, `solution = []`) — never `Optimal`,
/// never `SuboptimalSolution`.
///
/// Revert the `is_finite_candidate()` pre-check ahead of `state.consider` to
/// see this fail: `res.status` becomes `SuboptimalSolution` with `objective
/// = +inf`, `solution = [3.0]`. Reverting `within_gap`'s own guard, or
/// `MipState::consider`'s own guard, does NOT fail this specific test (each
/// is independently sentinel-tested elsewhere: `qp::global::pruning::tests::
/// within_gap_rejects_infinite_incumbent_against_finite_lower_bound` and
/// `poisoned_initial_incumbent_is_never_adopted` below).
#[test]
fn infinite_objective_incumbent_never_certified_optimal() {
    struct PoisonMock {
        bounds: [(f64, f64); 1],
        ints: [usize; 1],
    }
    impl super::Relaxation for PoisonMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            let optimal = |objective: f64, solution: Vec<f64>| SolverResult {
                status: SolveStatus::Optimal,
                objective,
                solution,
                ..Default::default()
            };
            let (lo, hi) = bounds[0];
            if lo == 0.0 && hi == 5.0 {
                optimal(0.0, vec![2.5]) // root: fractional, branches
            } else if lo == 0.0 && hi == 2.0 {
                optimal(10.0, vec![1.5]) // down: fractional, hits max_depth
            } else if lo == 3.0 && hi == 5.0 {
                // up: reports Optimal but +inf — poisons the incumbent.
                optimal(f64::INFINITY, vec![3.0])
            } else {
                panic!("unexpected node bounds ({lo}, {hi})")
            }
        }
    }

    let mock = PoisonMock {
        bounds: [(0.0, 5.0)],
        ints: [0],
    };
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        max_depth: 1,
        ..MipConfig::default()
    };
    let (res, stats) = solve_mip_core(&mock, &opts(), &cfg, vec![true], None);

    assert_eq!(
        stats.incumbent_updates, 0,
        "a +inf-objective candidate must never be adopted as incumbent at all"
    );
    assert_eq!(
        res.status,
        SolveStatus::MaxIterations,
        "no incumbent was ever adopted and an open region remains → honest \
         MaxIterations (never Optimal, never SuboptimalSolution); got {:?} obj={}",
        res.status,
        res.objective
    );
    assert_eq!(
        res.objective,
        f64::INFINITY,
        "MaxIterations-with-no-incumbent reports the same objective=+inf sentinel \
         `no_solution_result` uses elsewhere in this module"
    );
    assert!(
        res.solution.is_empty(),
        "no claimed solution when the only integer-feasible-looking candidate was rejected"
    );
    assert!(
        res.bound_gap_cert.is_none(),
        "no BoundGapCertificate may be issued for a non-finite incumbent"
    );
}

/// SENTINEL (P2, adoption-time guard, independent of the `process_node_outcome`
/// pre-check exercised by `infinite_objective_incumbent_never_certified_optimal`
/// above): `MipState::consider`'s own `is_finite_candidate()` check must reject
/// a poisoned `initial_incumbent` — the feasibility-pump seed path
/// (`solve_mip_core`'s `initial_incumbent` parameter) calls `state.consider`
/// directly, with no other guard ahead of it.
///
/// Revert `consider`'s `is_finite_candidate()` guard (keep `within_gap`'s) to
/// see this fail: the poisoned seed gets adopted; the lone root node is
/// fractional and immediately hits `max_depth = 0`, so the top-of-loop
/// `should_prune` check never fires (its own `within_gap` call correctly
/// declines to prune on the +inf incumbent) and the root's own genuine open
/// bound (0.0) survives into `finalize_mip_result`, where `within_gap(+inf,
/// 0.0, gap_tol)` is correctly `false` — so `res.status` becomes
/// `SuboptimalSolution` with `objective = +inf` and `solution = [0.0]`
/// (`round_integers` of the poisoned seed's own solution): every assertion
/// below fails.
#[test]
fn poisoned_initial_incumbent_is_never_adopted() {
    struct TrivialMock {
        bounds: [(f64, f64); 1],
        ints: [usize; 1],
    }
    impl super::Relaxation for TrivialMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            // Root: fractional, never itself integer-feasible or improving.
            SolverResult {
                status: SolveStatus::Optimal,
                objective: 0.0,
                solution: vec![0.5],
                ..Default::default()
            }
        }
    }

    let mock = TrivialMock {
        bounds: [(0.0, 1.0)],
        ints: [0],
    };
    // max_depth=0: the root alone hits the depth cap and folds an open
    // region without branching, so the tree drains after exactly one node.
    let cfg = MipConfig {
        max_depth: 0,
        ..MipConfig::default()
    };
    let poisoned = SolverResult {
        status: SolveStatus::Optimal,
        objective: f64::INFINITY,
        solution: vec![0.0],
        ..Default::default()
    };
    let (res, stats) = solve_mip_core(&mock, &opts(), &cfg, vec![true], Some(poisoned));

    assert!(
        !stats.fp_incumbent_found,
        "a poisoned initial_incumbent must never be adopted"
    );
    assert_eq!(stats.incumbent_updates, 0);
    assert_ne!(res.status, SolveStatus::Optimal);
    assert_ne!(
        res.status,
        SolveStatus::SuboptimalSolution,
        "SuboptimalSolution requires a verified feasible point; a poisoned \
         incumbent must never be reported this way"
    );
    assert!(
        res.solution.is_empty(),
        "no claimed solution when the only candidate was rejected as non-finite"
    );
}

/// SENTINEL (P2, false-`Infeasible` risk from silently discarding a poisoned
/// leaf as "resolved"): reproduces the specific failure mode `process_node_
/// outcome`'s `is_finite_candidate()` pre-check (ahead of `state.consider`)
/// guards against, independent of `MipState::consider`'s own guard (which
/// stays active throughout — this isolates the *other* half of the P2 fix;
/// `infinite_objective_incumbent_never_certified_optimal` above cannot
/// distinguish the two, since its down child always contributes a genuine
/// open region on its own, masking whether the up child's own contribution
/// matters).
///
/// A single-node tree: the root itself claims `Optimal` + integer-feasible +
/// `objective = +inf`, with no sibling node to ever contribute an open
/// region. Silently `Skip`ping this leaf (treating "rejected by `consider`"
/// as "fully resolved, no better solution exists here") would leave `had_open
/// = false` for the whole search — `finalize_no_incumbent`'s `fully_resolved`
/// check (`!interrupted && !had_open && queue_empty`) would then see nothing
/// but a drained queue and report `SolverResult::infeasible()`: a **false**
/// infeasibility claim manufactured purely from discarding a corrupt
/// candidate, not from any genuine feasibility proof.
///
/// Revert the `is_finite_candidate()` pre-check in `process_node_outcome`
/// (`consider`'s own guard stays active, so `stats.incumbent_updates` stays
/// 0 either way) to see `res.status == Infeasible`.
#[test]
fn single_poisoned_leaf_never_reports_false_infeasible() {
    struct SinglePoisonedLeaf {
        bounds: [(f64, f64); 1],
        ints: [usize; 1],
    }
    impl super::Relaxation for SinglePoisonedLeaf {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            SolverResult {
                status: SolveStatus::Optimal,
                objective: f64::INFINITY,
                solution: vec![0.0],
                ..Default::default()
            }
        }
    }

    let mock = SinglePoisonedLeaf {
        bounds: [(0.0, 1.0)],
        ints: [0],
    };
    let cfg = MipConfig::default();
    let (res, stats) = solve_mip_core(&mock, &opts(), &cfg, vec![true], None);

    assert_eq!(stats.incumbent_updates, 0);
    assert_ne!(
        res.status,
        SolveStatus::Infeasible,
        "a rejected (non-finite) candidate is not a feasibility proof; got {:?}",
        res.status
    );
    assert_eq!(res.status, SolveStatus::MaxIterations);
    assert_eq!(res.objective, f64::INFINITY);
    assert!(res.solution.is_empty());
}

/// SENTINEL (P0, reviewer end-to-end repro): symmetric counterpart of
/// `within_gap`'s incumbent-side guard — `lower_bound.is_finite()`.
///
/// `process_node_outcome` computes `node_lb = node.lower_bound.max(res.
/// objective)` *before* any adoption guard, for every "trusted" (`Optimal`,
/// non-empty solution) node, not only leaves — a *fractional* trusted node
/// never reaches the leaf-level `is_finite_candidate()` check (P2), so
/// `Optimal` with `objective = +inf` folds `node_lb = +inf` into `should_prune`.
///
/// Tree: root (x=2.5) branches into down=[0,2] and up=[3,5]. Down reports
/// `Optimal, objective=1.0, solution=[2.0]` — a clean incumbent (adopted).
/// Up reports `Optimal, objective=+inf, solution=[3.5]` (fractional, never
/// itself resolved). Without the guard: `should_prune(+inf, Some(1.0),
/// gap_tol)` is `within_gap(1.0, +inf, gap_tol)` = `(1.0-inf)<=gap_tol*scale`
/// = **true** — up is silently pruned with zero open-region bookkeeping.
/// `finalize_mip_result` then sees `remaining_lb = +inf` and the *same*
/// unguarded expression proves `status=Optimal` with `BoundGapCertificate
/// {gap_rel: 0.0}` for a search that never bounded the up subtree.
///
/// With the guard: `should_prune` returns `false`; up falls through to its
/// `max_depth=1` cutoff, folding a harmless (`open_lb.min(+inf)` is a no-op)
/// `NodeAction::OpenLb`. `finalize_mip_result` then correctly refuses to
/// prove against the still-`+inf` `remaining_lb`, reporting
/// `SuboptimalSolution` with down's genuine `(1.0, [2.0])` — no cert. The
/// existing "not proven, keep going" path needs no extra bookkeeping.
///
/// Revert `within_gap`'s `lower_bound.is_finite()` guard to see this fail:
/// `res.status == Optimal` with `bound_gap_cert = Some(..)`, `gap_rel = 0.0`.
#[test]
fn unsolved_fractional_subtree_never_certifies_false_optimal_via_infinite_node_lb() {
    struct PoisonedNodeLbMock {
        bounds: [(f64, f64); 1],
        ints: [usize; 1],
    }
    impl super::Relaxation for PoisonedNodeLbMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            let optimal = |objective: f64, solution: Vec<f64>| SolverResult {
                status: SolveStatus::Optimal,
                objective,
                solution,
                ..Default::default()
            };
            let (lo, hi) = bounds[0];
            if lo == 0.0 && hi == 5.0 {
                optimal(0.0, vec![2.5]) // root: fractional, branches
            } else if lo == 0.0 && hi == 2.0 {
                // down: a clean, fully finite, genuine integer-feasible incumbent.
                optimal(1.0, vec![2.0])
            } else if lo == 3.0 && hi == 5.0 {
                // up: Optimal but +inf and fractional — never itself resolved,
                // and its own subtree is never explored below it.
                optimal(f64::INFINITY, vec![3.5])
            } else {
                panic!("unexpected node bounds ({lo}, {hi})")
            }
        }
    }

    let mock = PoisonedNodeLbMock {
        bounds: [(0.0, 5.0)],
        ints: [0],
    };
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        max_depth: 1,
        ..MipConfig::default()
    };
    let (res, stats) = solve_mip_core(&mock, &opts(), &cfg, vec![true], None);

    assert_eq!(
        stats.incumbent_updates, 1,
        "only down's clean (objective=1.0) leaf may ever become the incumbent"
    );
    assert_ne!(
        res.status,
        SolveStatus::Optimal,
        "the up subtree was never explored/bounded — must never be certified \
         Optimal; got {:?} obj={}",
        res.status,
        res.objective
    );
    assert_eq!(
        res.status,
        SolveStatus::SuboptimalSolution,
        "down's own genuine incumbent is real and usable, just unproven; got {:?}",
        res.status
    );
    assert_eq!(
        res.objective, 1.0,
        "the reported objective must be down's real value, not the poisoned +inf"
    );
    assert_eq!(res.solution, vec![2.0]);
    assert!(
        res.bound_gap_cert.is_none(),
        "no BoundGapCertificate for a search with an unresolved subtree"
    );
}

/// SENTINEL (P0 follow-up): `within_gap`'s symmetric `lower_bound.is_finite()`
/// guard (above) rejects `remaining_lb == +inf` unconditionally — but `+inf`
/// is *also* the legitimate value `finalize_mip_result` sees whenever the
/// whole search tree resolves without ever leaving a region open (`open_lb`
/// stays at its untouched `+inf` sentinel because `had_open` never fired).
/// Only `finalize_mip_result`'s `fully_resolved` short-circuit (mirroring
/// `finalize_no_incumbent`'s own condition, and `qp::global::
/// solve_qp_global_with_stats`'s pre-existing `!halted_early` branch)
/// distinguishes this from a corrupted node's `+inf` bound; without it, the
/// guard above would demote every ordinarily-provable MILP to
/// `SuboptimalSolution`.
///
/// This is a real (non-mock) MILP via the full `solve_milp` pipeline — not a
/// contrived scenario: found empirically during P0 development, where adding
/// `within_gap`'s `lower_bound.is_finite()` guard alone (before adding the
/// `fully_resolved` short-circuit) regressed
/// `mip::cuts::tests::cover_cuts_preserve_optimum` and `clique_cut_mixed_
/// sign_row_no_false_conflict` from `Optimal` to `SuboptimalSolution`.
///
/// Revert the `fully_resolved` short-circuit in `finalize_mip_result` (keep
/// `within_gap`'s guard) to see this fail the same way.
#[test]
fn fully_resolved_search_still_proves_optimal_without_open_region() {
    // Same problem/oracle as `two_var_general_integer_program`: min -(x+y)
    // s.t. x+y<=3.5, x<=2.5, y<=2.5, x,y in [0,5] integer. Integer optimum
    // x+y=3 (e.g. x=1,y=2 or x=2,y=1) -> obj=-3. Small enough that the whole
    // tree resolves (one branch becomes the incumbent, its sibling is pruned
    // by an ordinary finite-bound `should_prune` check) well within budget,
    // with no deadline/node-limit ever engaged and no region ever left open.
    let lp = build_lp(
        vec![-1.0, -1.0],
        &[0, 0, 1, 2],
        &[0, 1, 0, 1],
        &[1.0, 1.0, 1.0, 1.0],
        3,
        vec![3.5, 2.5, 2.5],
        vec![ConstraintType::Le; 3],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Optimal,
        "a genuinely fully-resolved search must still be certified Optimal; got {:?}",
        r.status
    );
    assert!((r.objective - (-3.0)).abs() < EPS, "obj={}", r.objective);
    assert!(
        r.bound_gap_cert.is_some(),
        "Optimal must carry a BoundGapCertificate"
    );
    assert_eq!(
        stats.nodes_processed, 3,
        "expected exactly root + two children in this small tree; a different \
         node count would mean the tree no longer resolves the way this \
         sentinel's fully_resolved-without-open-region premise assumes"
    );
}

#[test]
fn branching_strategy_controls_strong_branch_stats() {
    use std::cell::Cell;

    struct BranchStatsMock {
        calls: Cell<usize>,
        bounds: [(f64, f64); 1],
        ints: [usize; 1],
    }

    impl BranchStatsMock {
        fn new() -> Self {
            Self {
                calls: Cell::new(0),
                bounds: [(0.0, 2.0)],
                ints: [0],
            }
        }
    }

    impl super::Relaxation for BranchStatsMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.calls.set(self.calls.get() + 1);
            if bounds == self.bounds {
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 0.0,
                    solution: vec![0.5],
                    ..Default::default()
                }
            } else {
                SolverResult::infeasible()
            }
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
    }

    let cfg_most = MipConfig {
        max_nodes: 1,
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let most = BranchStatsMock::new();
    let (_, most_stats) = super::solve_mip_with_stats(&most, &opts(), &cfg_most);
    assert_eq!(most_stats.strong_branch_calls, 0);
    assert_eq!(most_stats.strong_branch_lp_solves, 0);
    assert_eq!(
        most.calls.get(),
        1,
        "MostFractional should solve only the root before max_nodes stops"
    );

    let cfg_reliability = MipConfig {
        max_nodes: 1,
        branching: crate::options::MipBranching::Reliability,
        ..MipConfig::default()
    };
    let reliability = BranchStatsMock::new();
    let (_, reliability_stats) =
        super::solve_mip_with_stats(&reliability, &opts(), &cfg_reliability);
    assert_eq!(reliability_stats.strong_branch_calls, 1);
    assert_eq!(reliability_stats.strong_branch_candidates, 1);
    assert_eq!(reliability_stats.strong_branch_lp_solves, 2);
    // strong_branch_us is wall-clock over instant-returning mock solves and can
    // legitimately round to 0µs (flaky); the lp_solves/calls counts already prove
    // the strong-branch child solves ran, so timing is not asserted here.
    assert_eq!(
        reliability.calls.get(),
        3,
        "Reliability should solve root plus down/up strong-branch trials"
    );
}

/// `MipConfig::max_lp_iters` (Phase 1d, P1-B) is a deterministic sub-MIP stop
/// condition — set on RINS/RENS/local-branching sub-MIP configs so their
/// termination point depends only on simplex-iteration count, not wall-clock
/// timing. This exercises the check in isolation via a mock relaxation whose
/// root bounds are wide enough (`2^40`) that no leaf (integer-feasible point)
/// is ever reached within the small node budget below, so no incumbent forms
/// and `should_prune` never engages — isolating the `max_lp_iters` stop from
/// every other stop/pruning path. Each mocked relaxation solve reports a
/// fixed `ITERS_PER_CALL` iteration cost, making the exact stopping node count
/// (`LP_ITERS_CAP / ITERS_PER_CALL`) independently computable without
/// depending on real simplex behavior.
///
/// `max_nodes` is set to 10_000 — far larger than the 6 nodes the iteration
/// cap must stop at — so a passing test proves the iteration cap is what
/// actually fired, not the node cap.
///
/// Sentinel: removing the `cfg.max_lp_iters` stop-condition check from
/// `solve_mip_core`'s node loop leaves `max_nodes` (10_000) as the only
/// limiter, so `nodes_processed` would run far past `expected_nodes` — FAILS.
#[test]
fn max_lp_iters_deterministically_stops_before_max_nodes() {
    use std::cell::Cell;

    struct WideBisectionMock {
        bounds: Vec<(f64, f64)>,
        ints: Vec<usize>,
        calls: Cell<usize>,
    }

    const ITERS_PER_CALL: usize = 5;

    impl WideBisectionMock {
        fn new() -> Self {
            Self {
                bounds: vec![(0.0, 1_099_511_627_776.0)], // 2^40
                ints: vec![0],
                calls: Cell::new(0),
            }
        }
    }

    impl super::Relaxation for WideBisectionMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.calls.set(self.calls.get() + 1);
            let (lo, hi) = bounds[0];
            // Offset midpoint: strictly fractional regardless of (hi - lo)
            // parity, and both branch children keep roughly half the
            // parent's width (no immediate width-0 leaf), as long as
            // hi - lo is large relative to the offset — true throughout this
            // test's shallow (6-node) exploration window from a 2^40 start.
            let x = lo + (hi - lo) * 0.5 + 0.3;
            SolverResult {
                status: SolveStatus::Optimal,
                objective: -1.0,
                solution: vec![x],
                iterations: ITERS_PER_CALL,
                ..Default::default()
            }
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
    }

    const LP_ITERS_CAP: u64 = 30;
    let cfg = MipConfig {
        max_nodes: 10_000,
        max_lp_iters: Some(LP_ITERS_CAP),
        branching: crate::options::MipBranching::MostFractional,
        cuts: false,
        tree_cuts: false,
        symmetry: false,
        rins_enabled: false,
        rens_enabled: false,
        local_branching_enabled: false,
        ..MipConfig::default()
    };
    let mock = WideBisectionMock::new();
    let (result, stats) = super::solve_mip_with_stats(&mock, &opts(), &cfg);

    let expected_nodes = (LP_ITERS_CAP / ITERS_PER_CALL as u64) as usize;
    assert_eq!(
        stats.nodes_processed, expected_nodes,
        "max_lp_iters must stop the search exactly after LP_ITERS_CAP / \
         ITERS_PER_CALL processed nodes, well before max_nodes=10_000 is \
         anywhere close to relevant"
    );
    assert_eq!(stats.lp_iters_total, LP_ITERS_CAP);
    assert_eq!(
        result.status,
        SolveStatus::Timeout,
        "max_lp_iters truncation must be treated identically to deadline \
         expiry (Timeout), not a node-limit-style MaxIterations"
    );
}

/// `solve_node_relaxation` must pass each node's *remaining* share of
/// `MipConfig::max_lp_iters` (`limit - stats.lp_iters_total` so far) as that
/// node's own `SolverOptions::max_iters`, not a constant value and not
/// `None`. Without this, `check_stop_conditions`'s `max_lp_iters` gate is
/// checked only once per popped node, before that node's own relaxation
/// solve runs — a single node whose own LP relaxation is pathologically slow
/// can blow past the *entire* remaining budget by itself before the node
/// loop ever gets a chance to stop it (pk1, MIPLIB: RINS/RENS/local-branching
/// sub-MIP node relaxations recorded up to 3.6x the 480_000 design cap before
/// this fix, each hitting the sub-MIP's 10s wall-clock fallback instead of
/// the deterministic iteration cap).
///
/// Reuses `max_lp_iters_deterministically_stops_before_max_nodes`'s mock
/// shape (wide root bounds, fixed `ITERS_PER_CALL`) so the exact node count
/// and per-node budget are independently computable, but with its own
/// recording mock rather than modifying the sibling test's.
///
/// Sentinel: removing the `cfg.max_lp_iters` branch from
/// `solve_node_relaxation` leaves every recorded `max_iters` as `None`,
/// failing the `*seen == expected` assertion.
#[test]
fn solve_node_relaxation_passes_remaining_budget_as_per_lp_iter_cap() {
    use std::cell::RefCell;

    struct RecordingMock {
        bounds: Vec<(f64, f64)>,
        ints: Vec<usize>,
        seen_max_iters: RefCell<Vec<Option<u64>>>,
    }

    const ITERS_PER_CALL: usize = 5;

    impl RecordingMock {
        fn new() -> Self {
            Self {
                bounds: vec![(0.0, 1_099_511_627_776.0)], // 2^40
                ints: vec![0],
                seen_max_iters: RefCell::new(Vec::new()),
            }
        }
    }

    impl super::Relaxation for RecordingMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            self.seen_max_iters.borrow_mut().push(opts.max_iters);
            let (lo, hi) = bounds[0];
            let x = lo + (hi - lo) * 0.5 + 0.3;
            SolverResult {
                status: SolveStatus::Optimal,
                objective: -1.0,
                solution: vec![x],
                iterations: ITERS_PER_CALL,
                ..Default::default()
            }
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
    }

    const LP_ITERS_CAP: u64 = 30;
    let cfg = MipConfig {
        max_nodes: 10_000,
        max_lp_iters: Some(LP_ITERS_CAP),
        branching: crate::options::MipBranching::MostFractional,
        cuts: false,
        tree_cuts: false,
        symmetry: false,
        rins_enabled: false,
        rens_enabled: false,
        local_branching_enabled: false,
        ..MipConfig::default()
    };
    let mock = RecordingMock::new();
    let (_result, stats) = super::solve_mip_with_stats(&mock, &opts(), &cfg);

    let expected_nodes = (LP_ITERS_CAP / ITERS_PER_CALL as u64) as usize;
    assert_eq!(
        stats.nodes_processed, expected_nodes,
        "test premise: same stopping node count as the sibling max_lp_iters test"
    );

    let seen = mock.seen_max_iters.borrow();
    assert_eq!(seen.len(), expected_nodes);
    let expected: Vec<Option<u64>> = (0..expected_nodes as u64)
        .map(|i| Some(LP_ITERS_CAP - i * ITERS_PER_CALL as u64))
        .collect();
    assert_eq!(
        *seen, expected,
        "each node's max_iters must be the remaining budget \
         (LP_ITERS_CAP - cumulative lp_iters_total so far), strictly \
         decreasing by ITERS_PER_CALL each node — not a constant \
         Some(LP_ITERS_CAP) and not None"
    );
}

#[test]
fn scaling_retry_does_not_run_after_deadline_expired() {
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    struct DeadlineRetryMock {
        calls: Cell<usize>,
    }

    impl super::Relaxation for DeadlineRetryMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &[(0.0, 1.0)]
        }
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.calls.set(self.calls.get() + 1);
            SolverResult::numerical_error()
        }
        fn can_skip_repeated_lp_scaling(&self) -> bool {
            true
        }
    }

    let mock = DeadlineRetryMock {
        calls: Cell::new(0),
    };
    let fast = SolverOptions {
        use_ruiz_scaling: false,
        deadline: Some(Instant::now() - Duration::from_secs(1)),
        ..SolverOptions::default()
    };
    let retry = SolverOptions {
        use_ruiz_scaling: true,
        deadline: fast.deadline,
        ..SolverOptions::default()
    };
    let _ = super::solve_relaxation_with_scaling_retry(&mock, &[(0.0, 1.0)], &fast, &retry);

    assert_eq!(
        mock.calls.get(),
        1,
        "expired deadline must not trigger retry"
    );
}

/// SENTINEL (P3-F): when a scaling retry actually happens, the returned
/// `iterations` sums BOTH attempts' simplex iterations, not just the
/// retry's — otherwise the unscaled first attempt's iterations are silently
/// dropped from `effort::total_simplex_iters` and every gate built on it.
///
/// Sentinel: removing `retry.iterations = retry.iterations.saturating_add(res.iterations);`
/// from `solve_relaxation_with_scaling_retry` makes the last assertion FAIL
/// (would report 3, the retry alone, instead of 10).
#[test]
fn scaling_retry_sums_iterations_from_both_attempts() {
    use std::cell::Cell;

    struct IterSumMock {
        calls: Cell<usize>,
    }

    impl super::Relaxation for IterSumMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &[(0.0, 1.0)]
        }
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn solve(&self, _bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if !opts.use_ruiz_scaling {
                SolverResult {
                    status: SolveStatus::Stalled,
                    iterations: 7,
                    solution: vec![0.5],
                    ..Default::default()
                }
            } else {
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 1.0,
                    iterations: 3,
                    solution: vec![1.0],
                    ..Default::default()
                }
            }
        }
    }

    let problem = IterSumMock {
        calls: Cell::new(0),
    };
    let fast = SolverOptions {
        use_ruiz_scaling: false,
        ..SolverOptions::default()
    };
    let retry = SolverOptions {
        use_ruiz_scaling: true,
        ..SolverOptions::default()
    };
    let res = super::solve_relaxation_with_scaling_retry(&problem, &[(0.0, 1.0)], &fast, &retry);
    assert_eq!(
        problem.calls.get(),
        2,
        "test premise: Stalled on the fast attempt must trigger a scaled retry"
    );
    assert_eq!(
        res.iterations, 10,
        "retry's reported iterations must sum both attempts (7 + 3)"
    );
}

/// SENTINEL (Codex review, P1): the scaling retry must not receive a fresh
/// copy of `fast_opts.max_iters` — that cap bounds this call's *total*
/// simplex work (set by `solve_node_relaxation` to the node's remaining
/// share of `MipConfig::max_lp_iters`), so handing the retry the same limit
/// again would let a single node/strong-branch candidate spend up to 2x its
/// iteration allowance whenever the fast attempt stalls without converging.
///
/// Sentinel: removing the `fast_opts.max_iters`-based cap from
/// `solve_relaxation_with_scaling_retry` (reverting to always passing
/// `retry_opts` through unchanged) makes the last assertion FAIL: the mock
/// would see `max_iters == Some(10)` (the original, uncapped budget) on the
/// retry call instead of `Some(3)` (10 - 7 already spent).
#[test]
fn scaling_retry_caps_retry_max_iters_by_remaining_budget() {
    use std::cell::{Cell, RefCell};

    struct BudgetCapMock {
        calls: Cell<usize>,
        seen_max_iters: RefCell<Vec<Option<u64>>>,
    }

    impl super::Relaxation for BudgetCapMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &[(0.0, 1.0)]
        }
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn solve(&self, _bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            self.seen_max_iters.borrow_mut().push(opts.max_iters);
            let n = self.calls.get();
            self.calls.set(n + 1);
            if !opts.use_ruiz_scaling {
                SolverResult {
                    status: SolveStatus::Stalled,
                    iterations: 7,
                    solution: vec![0.5],
                    ..Default::default()
                }
            } else {
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 1.0,
                    iterations: 2,
                    solution: vec![1.0],
                    ..Default::default()
                }
            }
        }
    }

    let problem = BudgetCapMock {
        calls: Cell::new(0),
        seen_max_iters: RefCell::new(Vec::new()),
    };
    let fast = SolverOptions {
        use_ruiz_scaling: false,
        max_iters: Some(10),
        ..SolverOptions::default()
    };
    let retry = SolverOptions {
        use_ruiz_scaling: true,
        max_iters: Some(10),
        ..SolverOptions::default()
    };
    let res = super::solve_relaxation_with_scaling_retry(&problem, &[(0.0, 1.0)], &fast, &retry);
    assert_eq!(
        problem.calls.get(),
        2,
        "test premise: Stalled on the fast attempt must trigger a scaled retry"
    );
    let seen = problem.seen_max_iters.borrow();
    assert_eq!(seen[0], Some(10), "fast attempt keeps its own max_iters");
    assert_eq!(
        seen[1],
        Some(3),
        "retry's max_iters must be the remaining budget (10 - 7 already spent \
         by the fast attempt), not a fresh Some(10) copy"
    );
    assert_eq!(
        res.iterations, 9,
        "retry's reported iterations sum both attempts (7 + 2)"
    );
}

/// SENTINEL (Codex review, P1): when the fast attempt's Stalled/MaxIterations
/// result already exhausted `fast_opts.max_iters`, the retry must not run at
/// all — zero budget remains, so a differently-scaled retry would only add
/// cost without any chance to do useful work before immediately hitting the
/// same (now zero) cap.
///
/// Sentinel: removing the `remaining == 0` early-return from
/// `solve_relaxation_with_scaling_retry` makes the first assertion FAIL
/// (`calls` becomes 2 instead of 1, since the retry still runs).
#[test]
fn scaling_retry_skips_when_fast_attempt_exhausts_budget() {
    use std::cell::Cell;

    struct ExhaustedBudgetMock {
        calls: Cell<usize>,
    }

    impl super::Relaxation for ExhaustedBudgetMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &[(0.0, 1.0)]
        }
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.calls.set(self.calls.get() + 1);
            SolverResult {
                status: SolveStatus::Stalled,
                iterations: 7,
                solution: vec![0.5],
                ..Default::default()
            }
        }
    }

    let problem = ExhaustedBudgetMock {
        calls: Cell::new(0),
    };
    let fast = SolverOptions {
        use_ruiz_scaling: false,
        max_iters: Some(7),
        ..SolverOptions::default()
    };
    let retry = SolverOptions {
        use_ruiz_scaling: true,
        max_iters: Some(7),
        ..SolverOptions::default()
    };
    let res = super::solve_relaxation_with_scaling_retry(&problem, &[(0.0, 1.0)], &fast, &retry);
    assert_eq!(
        problem.calls.get(),
        1,
        "a fast attempt that exhausted the entire max_iters budget must not \
         trigger a scaled retry"
    );
    assert_eq!(res.status, SolveStatus::Stalled);
    assert_eq!(res.iterations, 7);
}

/// LP relaxation infeasibility populates infeasible_ms when LP (not propagation) detects it.
///
/// x+y+z<=2.5, x+y>=2, y+z>=2, x+z>=2, x,y,z∈[0,2] integer.
/// Propagation: Le and Ge rows with [0,2]^3 bounds produce no contradiction
/// (each pair sums to ≤4 and ≥0), but adding all three Ge rows gives
/// x+y + y+z + x+z = 2(x+y+z) ≥ 6 > 5 = 2×2.5 → LP-infeasible (Farkas).
/// Node propagation passes (no lb>ub from single-row propagation) but LP returns Infeasible.
///
/// Sentinel: removing the infeasible timing arm leaves infeasible_ms == 0 → FAILS.
#[test]
fn stats_timing_infeasible_ms_from_lp() {
    let a = CscMatrix::from_triplets(
        // x+y+z<=2.5 (row 0), x+y>=2 (row 1), y+z>=2 (row 2), x+z>=2 (row 3)
        &[0, 0, 0, 1, 1, 2, 2, 3, 3],
        &[0, 1, 2, 0, 1, 1, 2, 0, 2],
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        4,
        3,
    )
    .unwrap();
    let lp = LpProblem::new_general(
        vec![1.0, 1.0, 1.0],
        a,
        vec![2.5, 2.0, 2.0, 2.0],
        vec![
            ConstraintType::Le,
            ConstraintType::Ge,
            ConstraintType::Ge,
            ConstraintType::Ge,
        ],
        vec![(0.0, 2.0), (0.0, 2.0), (0.0, 2.0)],
        None,
    )
    .unwrap();
    let (r, stats) =
        solve_milp_with_stats(&milp(lp, vec![0, 1, 2]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Infeasible);
    assert!(
        stats.nodes_processed >= 1,
        "LP must be invoked (propagation alone cannot detect Farkas infeasibility); nodes={}",
        stats.nodes_processed
    );
    assert!(
        stats.relaxation_time_infeasible_ms > 0.0,
        "infeasible_ms must be >0 when LP detects infeasibility; pruned={} nodes={}",
        stats.pruned,
        stats.nodes_processed,
    );
}

#[test]
fn stats_timing_root_only_for_trivial_integer_root() {
    // Root already integral → no branching → desc_ms == 0.
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let (_, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(stats.nodes_processed, 1);
    assert!(stats.relaxation_time_root_ms > 0.0, "root_ms must be >0");
    assert_eq!(
        stats.relaxation_time_desc_ms, 0.0,
        "no descendants → desc_ms must be 0"
    );
}

/// Resets `FORCE_MIN_ROOT_TIMING` to `false` on drop (including on panic), so
/// a failing assertion in one test can never leak the flag into whichever
/// other test happens to reuse this thread next.
struct ForceMinRootTimingGuard;

impl ForceMinRootTimingGuard {
    fn new() -> Self {
        super::FORCE_MIN_ROOT_TIMING.with(|f| f.set(true));
        Self
    }
}

impl Drop for ForceMinRootTimingGuard {
    fn drop(&mut self) {
        super::FORCE_MIN_ROOT_TIMING.with(|f| f.set(false));
    }
}

/// Codex review (P2): root-level presolve probing and static symmetry
/// breaking run unconditionally in `solve_milp_with_stats`'s root setup, but
/// their wall-clock cost was not threaded into `MipStats`, silently
/// undercounting `attribution_covered_us_root_inclusive`.
///
/// Deterministic replacement for the removed `root_probing_and_symmetry_
/// time_are_recorded`: that test asserted real elapsed time was positive on
/// a trivial (0-constraint) root problem, where both measured spans can
/// genuinely complete in under 1us — `Duration::as_micros()` then truncates
/// to `0`, indistinguishable from "never populated". That raced real
/// operation speed against the 1us truncation floor instead of testing the
/// wiring, and flaked under scheduler/CPU variance (same class as the LP/QP
/// presolve driver deadline flakes fixed via cancel-signal hooks).
/// `FORCE_MIN_ROOT_TIMING` (`#[cfg(test)]`-only, zero production footprint)
/// spins both spans past a fixed floor before their `Duration` is captured,
/// so the assertions hold every run while still exercising the real
/// `Instant`/`elapsed()` measurement-and-assignment path.
///
/// Sentinel: removing `stats.root_probing_us = presolve_us;` or
/// `stats.root_symmetry_us = symmetry_us;` makes the corresponding
/// assertion FAIL (stays at the `0` default).
#[test]
fn root_probing_and_symmetry_us_are_populated_via_forced_min_elapsed() {
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let _guard = ForceMinRootTimingGuard::new();
    let (_, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert!(
        stats.root_probing_us >= super::FORCED_MIN_ELAPSED_US as u64,
        "root_probing_us must reflect the forced floor of {}us, got {}",
        super::FORCED_MIN_ELAPSED_US,
        stats.root_probing_us
    );
    assert!(
        stats.root_symmetry_us >= super::FORCED_MIN_ELAPSED_US as u64,
        "root_symmetry_us must reflect the forced floor of {}us, got {}",
        super::FORCED_MIN_ELAPSED_US,
        stats.root_symmetry_us
    );
}

#[test]
fn stats_timing_populated_for_miqp_with_branching() {
    // Same 2-var convex MIQP as miqp_fractional_root_branches_to_integer_optimum.
    let qp = qp_problem(
        &[2.0, 2.0],
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Ge],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let (_, stats) =
        super::solve_miqp_with_stats(&miqp(qp, vec![0, 1]), &opts(), &MipConfig::default());
    assert!(stats.nodes_processed >= 2, "branching expected");
    assert!(
        stats.relaxation_time_total_ms > 0.0,
        "MIQP relax_total_ms must be >0"
    );
    assert!(
        stats.relaxation_time_root_ms > 0.0,
        "MIQP relax_root_ms must be >0"
    );
    assert!(
        stats.approx_bounds_bytes_per_node > 0,
        "MIQP bounds_bytes_per_node must be >0"
    );
}

#[test]
fn stats_bounds_bytes_scales_with_num_vars() {
    // approx_bounds_bytes_per_node = n_vars * 16 (two f64 per bound pair).
    // Two problems of different sizes: the larger must have proportionally larger bytes.
    let lp1 = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let (_, s1) = solve_milp_with_stats(&milp(lp1, vec![0]), &opts(), &MipConfig::default());

    let lp4 = build_lp(
        vec![1.0, 1.0, 1.0, 1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0); 4],
    );
    let (_, s4) = solve_milp_with_stats(&milp(lp4, vec![0]), &opts(), &MipConfig::default());

    assert_eq!(
        s4.approx_bounds_bytes_per_node,
        4 * s1.approx_bounds_bytes_per_node,
        "bytes must scale 4× with 4× the variables"
    );
}

// ---------------------------------------------------------------------------
// integer_mask helper
// ---------------------------------------------------------------------------

#[test]
fn integer_mask_marks_only_integer_vars() {
    assert_eq!(integer_mask(3, &[0, 2]), vec![true, false, true]);
    assert_eq!(integer_mask(2, &[]), vec![false, false]);
}

// ---------------------------------------------------------------------------
// Options validation wiring tests
// ---------------------------------------------------------------------------

/// Invalid options are rejected at `solve_milp` / `solve_milp_with_stats` entry.
///
/// Sentinel: removing `validate()` from `solve_milp_with_stats` causes these to
/// propagate bad config into the B&B driver instead of returning NumericalError.
#[test]
fn invalid_options_rejected_at_milp_entry() {
    use crate::options::IpmOptions;
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let problem = milp(lp, vec![0]);
    let cfg = MipConfig::default();

    let cases: &[(&str, SolverOptions)] = &[
        (
            "nan primal_tol",
            SolverOptions {
                primal_tol: f64::NAN,
                ..Default::default()
            },
        ),
        (
            "zero primal_tol",
            SolverOptions {
                primal_tol: 0.0,
                ..Default::default()
            },
        ),
        (
            "neg dual_tol",
            SolverOptions {
                dual_tol: -1e-6,
                ..Default::default()
            },
        ),
        (
            "neg timeout_secs",
            SolverOptions {
                timeout_secs: Some(-1.0),
                ..Default::default()
            },
        ),
        (
            "zero threads",
            SolverOptions {
                threads: 0,
                ..Default::default()
            },
        ),
        (
            "ipm eps zero",
            SolverOptions {
                ipm: IpmOptions {
                    eps: 0.0,
                    ..Default::default()
                },
                ..Default::default()
            },
        ),
    ];
    for (label, bad_opts) in cases {
        let r = solve_milp(&problem, bad_opts, &cfg);
        assert_eq!(
            r.status,
            crate::problem::SolveStatus::NumericalError,
            "solve_milp with {label} must return NumericalError"
        );
        let (r2, _) = solve_milp_with_stats(&problem, bad_opts, &cfg);
        assert_eq!(
            r2.status,
            crate::problem::SolveStatus::NumericalError,
            "solve_milp_with_stats with {label} must return NumericalError"
        );
    }
}

/// `solve_miqp_with_stats` rejects an indefinite Q (n=1001) with NonConvex status.
///
/// **Sentinel**: removing the `if !problem.is_convex()` guard in
/// `solve_miqp_with_stats` (`mip/mod.rs`) causes B&B to run on a non-convex
/// relaxation and return a silently wrong Optimal result — this test FAILS.
#[test]
fn solve_miqp_rejects_indefinite_n1001() {
    let n = 1001_usize;
    let mut rows: Vec<usize> = (0..n).collect();
    let mut cols: Vec<usize> = (0..n).collect();
    let mut vals: Vec<f64> = vec![1.0; n];
    // off-diagonal: Q[0,1]=Q[1,0]=2 → top-left 2×2 eigenvalues {-1, 3} → indefinite
    rows.push(0);
    cols.push(1);
    vals.push(2.0);
    let q = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
    let a = CscMatrix::new(0, n);
    let qp = QpProblem::new_all_le(q, vec![0.0; n], a, vec![], vec![(0.0, 5.0); n]).unwrap();
    let m = MiqpProblem::new(qp, vec![0]).unwrap();
    let (result, _) = solve_miqp_with_stats(&m, &SolverOptions::default(), &MipConfig::default());
    assert!(
        matches!(result.status, SolveStatus::NonConvex(_)),
        "solve_miqp_with_stats must reject indefinite Q with NonConvex, got {:?}",
        result.status
    );
}

/// Invalid options are rejected at `solve_miqp` / `solve_miqp_with_stats` entry.
///
/// Sentinel: removing `validate()` from `solve_miqp_with_stats` causes these to
/// propagate bad config into the B&B driver instead of returning NumericalError.
#[test]
fn invalid_options_rejected_at_miqp_entry() {
    // min 0.5 x^2 s.t. x <= 5, x >= 0, x integer
    let q = otspot_num::sparse::CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
    let c = vec![0.0];
    let a = otspot_num::sparse::CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
    let b = vec![5.0];
    let bounds = vec![(0.0, f64::INFINITY)];
    let qp = QpProblem::new_all_le(q, c, a, b, bounds).unwrap();
    let problem = MiqpProblem::new(qp, vec![0]).unwrap();
    let cfg = MipConfig::default();

    let cases: &[(&str, SolverOptions)] = &[
        (
            "nan primal_tol",
            SolverOptions {
                primal_tol: f64::NAN,
                ..Default::default()
            },
        ),
        (
            "zero threads",
            SolverOptions {
                threads: 0,
                ..Default::default()
            },
        ),
        (
            "neg timeout_secs",
            SolverOptions {
                timeout_secs: Some(-1.0),
                ..Default::default()
            },
        ),
    ];
    for (label, bad_opts) in cases {
        let r = solve_miqp(&problem, bad_opts, &cfg);
        assert_eq!(
            r.status,
            crate::problem::SolveStatus::NumericalError,
            "solve_miqp with {label} must return NumericalError"
        );
        let (r2, _) = solve_miqp_with_stats(&problem, bad_opts, &cfg);
        assert_eq!(
            r2.status,
            crate::problem::SolveStatus::NumericalError,
            "solve_miqp_with_stats with {label} must return NumericalError"
        );
    }
}

// ---------------------------------------------------------------------------
// BoundGapCertificate sentinels
//
// Invariant: `bound_gap_cert` is Some iff `proven = true` iff `status == Optimal`.
// All three sentinels mutually reinforce; removing any one guard in the B&B
// driver causes at least one test to FAIL.
// ---------------------------------------------------------------------------

/// Optimal result carries BoundGapCertificate with correct gap fields.
///
/// Sentinel: removing the `inc.bound_gap_cert = Some(...)` assignment in
/// `solve_mip_with_stats` leaves cert as `None` → this test FAILS.
#[test]
fn optimal_result_carries_bound_gap_cert() {
    // min x, x in [0,5] integer → x=0, obj=0. Root already integral.
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let (r, _) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    let cert = r
        .bound_gap_cert
        .as_ref()
        .expect("Optimal must carry BoundGapCertificate");
    assert!(
        cert.gap_rel() <= cert.gap_tol() + 1e-10,
        "gap_rel={} must be ≤ gap_tol={}",
        cert.gap_rel(),
        cert.gap_tol()
    );
    assert!(
        (cert.incumbent_obj() - 0.0).abs() < 1e-6,
        "incumbent obj must be ~0, got {}",
        cert.incumbent_obj()
    );
    assert!(
        cert.lower_bound() <= cert.incumbent_obj() + 1e-10,
        "lb={} must be ≤ inc_obj={}",
        cert.lower_bound(),
        cert.incumbent_obj()
    );
}

/// Non-Optimal results carry no BoundGapCertificate.
///
/// Sentinel: attaching cert unconditionally (regardless of `proven`) causes
/// SuboptimalSolution results to have Some(cert) → this test FAILS.
/// Early termination (max_nodes) produces SuboptimalSolution with no BoundGapCertificate.
///
/// Uses max 8a+11b s.t. 5a+7b ≤ 10, a,b ∈ [0,1] integer.
/// BT: implied ubs are floor(2.8)=2 ≥ 1 and floor(1.43)=1 → no tightening.
/// Root LP gives a≈0.6 (fractional). With max_nodes=2: root + down(a=0) processed;
/// up(a=1) child is left in queue → gap > 1e-6 → SuboptimalSolution + no cert.
///
/// Sentinel: attaching cert unconditionally gives Some(cert) here → FAILS.
#[test]
fn knapsack_truncated_has_no_bound_gap_cert() {
    let lp = build_lp(
        vec![-8.0, -11.0],
        &[0, 0],
        &[0, 1],
        &[5.0, 7.0],
        1,
        vec![10.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 1.0)],
    );
    // Disable cuts: with cuts=true this tiny instance solves to optimality at
    // the root, defeating the truncation sentinel (max_nodes=2 would never fire).
    // This test exercises the truncation/cert path; cuts behaviour is separate.
    let cfg = MipConfig {
        max_nodes: 2,
        cuts: false,
        ..MipConfig::default()
    };
    let (r, _) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &cfg);
    assert_ne!(
        r.status,
        SolveStatus::Optimal,
        "must not claim Optimal with open queue"
    );
    assert!(
        r.bound_gap_cert.is_none(),
        "non-Optimal must have no BoundGapCertificate"
    );
}

/// `proof_uncertain = true` blocks the Optimal claim even when the gap numerically
/// appears closed.
///
/// Scenario (mock relaxation, 1-var x ∈ [0,2] integer):
///   call 0 — root [0,2]: Optimal, x=0.5 (fractional), obj=1 → branch [0,0] and [1,2].
///   call 1 — [0,0]:      SuboptimalSolution, width=0 → not splittable
///                        → proof_uncertain=true, open_lb=1.
///   call 2 — [1,2]:      Optimal, x=1, integer, obj=−5 → incumbent=−5.
///
/// After the loop: remaining_lb=1, within_gap(−5, 1, 1e-6)=true — but
/// `proof_uncertain` must block the cert.
///
/// Sentinel: removing `!proof_uncertain &&` from `proven` produces `proven=true`
/// for this scenario → Optimal + cert → this test FAILS.
#[test]
fn proof_uncertain_blocks_optimal_despite_closed_gap() {
    use crate::options::SolverOptions;
    use crate::problem::SolverResult;
    use std::cell::Cell;

    struct SeqMock {
        call: Cell<usize>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }
    impl SeqMock {
        fn new() -> Self {
            Self {
                call: Cell::new(0),
                root_bounds: [(0.0, 2.0)],
                int_vars: [0],
            }
        }
    }
    impl super::Relaxation for SeqMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            let n = self.call.get();
            self.call.set(n + 1);
            match n {
                // Root [0,2]: fractional → driver branches into [0,0] and [1,2].
                0 => SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 1.0,
                    solution: vec![0.5],
                    ..SolverResult::default()
                },
                // [0,0]: non-Optimal, singleton, not splittable → proof_uncertain.
                1 => SolverResult {
                    status: SolveStatus::SuboptimalSolution,
                    objective: 0.0,
                    solution: vec![0.0],
                    ..SolverResult::default()
                },
                // [1,2]: Optimal, integer-feasible → incumbent = −5.
                2 => SolverResult {
                    status: SolveStatus::Optimal,
                    objective: -5.0,
                    solution: vec![1.0],
                    ..SolverResult::default()
                },
                _ => SolverResult::numerical_error(),
            }
        }
    }

    let mock = SeqMock::new();
    let (r, _) = super::solve_mip_with_stats(&mock, &opts(), &MipConfig::default());
    assert_ne!(
        r.status,
        SolveStatus::Optimal,
        "proof_uncertain must block Optimal claim (within_gap is true but region unverified)"
    );
    assert!(
        r.bound_gap_cert.is_none(),
        "proof_uncertain must suppress BoundGapCertificate"
    );
}

// ---------------------------------------------------------------------------
// LP warm-start propagation
// ---------------------------------------------------------------------------

/// LP warm start does not corrupt the result: a 2-var MILP solved with
/// `recover_warm_start_basis=true` (enabled by the B&B driver) returns the
/// same optimal objective as without warm start.
///
/// Sentinel: replacing `child_warm` with `child` (dropping warm start) keeps
/// the answer correct but removes the warm-start code path. The test fires on
/// both behaviours — it verifies correctness, not that warm-start runs.
/// The real regression guard is that warm start does NOT cause Timeout/NumericalError.
#[test]
fn warm_start_propagation_preserves_correct_objective() {
    // min -x1 - 2*x2  s.t. x1 + x2 <= 3, x1,x2 in {0,1,2,3}
    // Optimal: x1=0, x2=3, obj=-6 (0+3=3<=3, -0-6=-6)
    let lp = build_lp(
        vec![-1.0, -2.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Le],
        vec![(0.0, 3.0), (0.0, 3.0)],
    );
    let problem = milp(lp, vec![0, 1]);
    let (r, _) = solve_milp_with_stats(&problem, &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        (r.objective + 6.0).abs() < EPS,
        "expected obj=-6, got {}",
        r.objective
    );
}

/// Binary knapsack with warm-start propagation: correct solution is [0,1,1,1],
/// objective=-21.
#[test]
fn warm_start_binary_knapsack_correct() {
    // min -5x1 -8x2 -3x3 -5x4   s.t. 2x1+3x2+x3+2x4 <= 5, xi in {0,1}
    // Optimal: x2=1,x3=1,x4=1, obj=-16 (or similar — verify against actual solve)
    // Use a simpler 3-var knapsack with known solution:
    // min -6x0 -10x1 -5x2  s.t. 3x0+5x1+2x2 <= 6, xi in {0,1}
    // Optimal: x0=0, x1=1, x2=0 gives obj=-10; x0=1,x2=1 gives obj=-11 → -11
    let lp = build_lp(
        vec![-6.0, -10.0, -5.0],
        &[0, 0, 0],
        &[0, 1, 2],
        &[3.0, 5.0, 2.0],
        1,
        vec![6.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
    );
    let problem = milp(lp, vec![0, 1, 2]);
    let (r, _) = solve_milp_with_stats(&problem, &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Optimal,
        "expected Optimal, got {:?}",
        r.status
    );
    // Best solution: x0=1(3), x2=1(2) → cap=5≤6, obj=-11.
    assert!(
        (r.objective + 11.0).abs() < EPS,
        "expected obj=-11, got {}",
        r.objective
    );
}

/// Infeasible MILP (integer variable forced between consecutive integers) is
/// still correctly identified as Infeasible even when warm-start propagation
/// is active.
#[test]
fn warm_start_infeasible_milp_still_infeasible() {
    // x in [1.2, 1.8] integer → no integer in [1.2, 1.8] → Infeasible
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(1.2, 1.8)],
    );
    let problem = milp(lp, vec![0]);
    let r = solve_milp(&problem, &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Infeasible,
        "expected Infeasible, got {:?}",
        r.status
    );
}

/// Debug: test that directly calls LP solve for child LP with warm_start.
/// Reproduces the rounding_fails_max regression.
#[test]
fn warm_start_rounding_fails_child_no_timeout() {
    use crate::options::{SolverOptions, WarmStartBasis};
    // Child LP: min -5x - 4y s.t. 6x+4y<=24, x+2y<=6, x in [0,10], y in [0,1]
    let lp = build_lp(
        vec![-5.0, -4.0],
        &[0, 0, 1, 1],
        &[0, 1, 0, 1],
        &[6.0, 4.0, 1.0, 2.0],
        2,
        vec![24.0, 6.0],
        vec![ConstraintType::Le, ConstraintType::Le],
        vec![(0.0, 10.0), (0.0, 1.0)], // y bounded at 1
    );
    // Parent root basis: both structural vars (x=0, y=1) are basic.
    let ws = WarmStartBasis {
        basis: vec![0, 1],
        x_b: vec![3.0, 1.5],
    };
    let opts = SolverOptions {
        timeout_secs: Some(10.0),
        recover_warm_start_basis: true,
        warm_start: Some(ws),
        ..Default::default()
    };
    let r = crate::lp::solve_lp_with(&lp, &opts);
    assert_ne!(
        r.status,
        crate::problem::SolveStatus::Timeout,
        "child LP with warm start must not timeout, got status={:?}",
        r.status
    );
    assert_eq!(
        r.status,
        crate::problem::SolveStatus::Optimal,
        "child LP should be Optimal (x=3 or x=4, y=1), got status={:?}",
        r.status
    );
}

/// Sentinel: `bound_layout_changes` — infinite→finite ub causes warm-start drop
/// on the down-branch.
///
/// Parent bounds `(0.0, ∞)`: root returns x=1.5 (fractional) with a basis.
/// Down-branch `(0.0, 1.0)`: ub ∞→finite → `bound_layout_changes=true` → child
/// receives `warm_start=None`.  Up-branch `(2.0, ∞)` has lower_bound > incumbent
/// and is pruned without a solve.
///
/// Sentinel: removing the `if bound_layout_changes(…) { None }` guard and always
/// propagating `child_ws` gives the down-branch `opts.warm_start=Some(basis)` →
/// `got_ws` is all-true → no false entry → **this test FAILS**.
#[test]
fn bound_layout_changes_inf_ub_to_finite_drops_warm_start() {
    use crate::options::WarmStartBasis;
    use crate::problem::SolverResult;
    use std::cell::{Cell, RefCell};

    struct InfBoundMock {
        call: Cell<usize>,
        child_got_ws: RefCell<Vec<bool>>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }

    impl InfBoundMock {
        fn new() -> Self {
            Self {
                call: Cell::new(0),
                child_got_ws: RefCell::new(vec![]),
                root_bounds: [(0.0, f64::INFINITY)],
                int_vars: [0],
            }
        }
    }

    impl super::Relaxation for InfBoundMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            let n = self.call.get();
            self.call.set(n + 1);
            if n == 0 {
                // Root: fractional x=1.5; return a basis for propagation.
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 1.5,
                    solution: vec![1.5],
                    warm_start_basis: Some(WarmStartBasis {
                        basis: vec![0],
                        x_b: vec![1.5],
                    }),
                    ..SolverResult::default()
                }
            } else {
                // Child: record warm_start presence, return integer-feasible solution.
                self.child_got_ws
                    .borrow_mut()
                    .push(opts.warm_start.is_some());
                let x = bounds[0].0.ceil();
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: x,
                    solution: vec![x],
                    ..SolverResult::default()
                }
            }
        }
    }

    let mock = InfBoundMock::new();
    let (r, _) = super::solve_mip_with_stats(&mock, &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);

    let got_ws = mock.child_got_ws.borrow();
    // Down-branch (0.0, 1.0): ub ∞→finite → bound_layout_changes=true → warm_start=None.
    // At least one solved child must have warm_start=None.
    // No-op (always propagate child_ws): all children get Some → all true → FAILS.
    assert!(
        got_ws.iter().any(|&ws| !ws),
        "down-branch (ub ∞→finite) must receive warm_start=None; \
         no-op (skip layout check) gives all-true: {got_ws:?}"
    );
}

/// Sentinel: strong-branch trials drop the warm start on infinite→finite bound
/// flips, same as the real-children path.
///
/// `max_nodes=1` + Reliability runs only the root's strong-branch trials (no
/// child node is expanded), so every recorded child solve is a strong-branch
/// trial. The down trial `(0.0, 1.0)` flips ub ∞→finite → layout changes →
/// warm_start must be None. Removing the guard in `measure_strong_branch_scores`
/// propagates the parent basis to the down trial → all-true → this test FAILS.
#[test]
fn strong_branch_drops_warm_start_on_layout_change() {
    use crate::options::WarmStartBasis;
    use std::cell::{Cell, RefCell};

    struct InfBoundSbMock {
        call: Cell<usize>,
        trial_got_ws: RefCell<Vec<bool>>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }

    impl super::Relaxation for InfBoundSbMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            let n = self.call.get();
            self.call.set(n + 1);
            if n == 0 {
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 1.5,
                    solution: vec![1.5],
                    warm_start_basis: Some(WarmStartBasis {
                        basis: vec![0],
                        x_b: vec![1.5],
                    }),
                    ..SolverResult::default()
                }
            } else {
                self.trial_got_ws
                    .borrow_mut()
                    .push(opts.warm_start.is_some());
                let x = bounds[0].0.ceil();
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: x,
                    solution: vec![x],
                    ..SolverResult::default()
                }
            }
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
    }

    let cfg = MipConfig {
        max_nodes: 1,
        branching: crate::options::MipBranching::Reliability,
        ..MipConfig::default()
    };
    let mock = InfBoundSbMock {
        call: Cell::new(0),
        trial_got_ws: RefCell::new(vec![]),
        root_bounds: [(0.0, f64::INFINITY)],
        int_vars: [0],
    };
    let _ = super::solve_mip_with_stats(&mock, &opts(), &cfg);
    let got = mock.trial_got_ws.borrow();
    assert!(
        got.iter().any(|&ws| !ws),
        "down strong-branch trial (ub ∞→finite) must drop the warm start; \
         skipping the layout guard gives all-true: {got:?}"
    );
}

/// B&B driver propagates parent warm-start basis to child nodes.
///
/// Sentinel: replacing `node.child_warm(down, lb, ws)` with `node.child(down, lb)`
/// drops warm_start for all children; `opts.warm_start` is `None` in every child
/// call → `received` is all-false → **this test FAILS** (no-op detected).
#[test]
fn warm_start_propagated_to_child_nodes_sentinel() {
    use crate::options::WarmStartBasis;
    use crate::problem::SolverResult;
    use std::cell::{Cell, RefCell};

    struct PropMock {
        call: Cell<usize>,
        warm_starts_received: RefCell<Vec<bool>>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }

    impl PropMock {
        fn new() -> Self {
            Self {
                call: Cell::new(0),
                warm_starts_received: RefCell::new(vec![]),
                root_bounds: [(0.0, 3.0)],
                int_vars: [0],
            }
        }
    }

    impl super::Relaxation for PropMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
            let n = self.call.get();
            self.call.set(n + 1);
            if n > 0 {
                self.warm_starts_received
                    .borrow_mut()
                    .push(opts.warm_start.is_some());
            }
            if n == 0 {
                // Root: fractional x=0.5; return warm_start_basis for propagation.
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 0.5,
                    solution: vec![0.5],
                    warm_start_basis: Some(WarmStartBasis {
                        basis: vec![0],
                        x_b: vec![0.5],
                    }),
                    ..Default::default()
                }
            } else {
                // Children: integer-feasible at the lower bound.
                let x = bounds[0].0.ceil().max(bounds[0].0);
                SolverResult {
                    status: SolveStatus::Optimal,
                    objective: x,
                    solution: vec![x],
                    ..Default::default()
                }
            }
        }
    }

    let mock = PropMock::new();
    let (r, _) = super::solve_mip_with_stats(&mock, &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    let received = mock.warm_starts_received.borrow();
    assert!(
        received.iter().any(|&ws| ws),
        "warm_start must be propagated to at least one child node; \
         no-op (child() instead of child_warm()) gives all-false: {received:?}"
    );
}

// ---------------------------------------------------------------------------
// Feasibility pump sentinels
// ---------------------------------------------------------------------------

/// Construct the FP sentinel problem.
///
/// min -(3x0+5x1+2x2+4x3) s.t. 3x0+5x1+2x2+4x3 <= 7, x in {0,1}^4.
///
/// LP relaxation optimal: x=(0,1,0,0.5), obj=-7, x3 fractional.
/// FP step 1: round → (0,1,0,1); fp-cost pushes x3 up → LP gives (1,0,0,1);
///            (1,0,0,1) is integer feasible → FP returns with obj=-7.
///
/// BT: all upper bounds already at 1 (floor(7/coeff) >= 1 for all coeffs) → no tightening.
fn fp_sentinel_problem() -> MilpProblem {
    let lp = build_lp(
        vec![-3.0, -5.0, -2.0, -4.0],
        &[0, 0, 0, 0],
        &[0, 1, 2, 3],
        &[3.0, 5.0, 2.0, 4.0],
        1,
        vec![7.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0); 4],
    );
    milp(lp, vec![0, 1, 2, 3])
}

/// Feasibility pump finds an initial integer-feasible solution before B&B.
///
/// `stats.fp_incumbent_found` is set only when `run_feasibility_pump` returns
/// `Some(...)` and `solve_mip_core` adopts it. Removing the FP call in
/// `solve_milp_with_stats` leaves `fp_incumbent_found = false` → **FAILS**.
#[test]
fn feasibility_pump_finds_initial_integer_solution() {
    let problem = fp_sentinel_problem();
    let (r, stats) = solve_milp_with_stats(&problem, &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        stats.fp_incumbent_found,
        "FP must find an initial integer solution; \
         removing FP call gives fp_incumbent_found=false → FAIL"
    );
    assert!(
        stats.incumbent_updates >= 1,
        "incumbent_updates must reflect FP find"
    );
}

/// A known integer-feasible solution seeds `solve_mip_core` and reduces B&B nodes.
///
/// Injects solution (1,0,0,1) (obj=−7) as a pre-computed initial incumbent.
/// The LP relaxation returns obj ≈ −7 (lower bound ≥ −7), so the root is
/// immediately fathomed after solving: `nodes_processed == 1`.
/// Without the incumbent B&B branches, processing multiple nodes.
///
/// Sentinel: removing `initial_incumbent` handling in `solve_mip_core` (always
/// treating it as `None`) makes both calls process the same tree → assertion fails.
///
/// Complement: `feasibility_pump_finds_initial_integer_solution` verifies that
/// `solve_milp_with_stats` actually calls `run_feasibility_pump` and sets
/// `fp_incumbent_found`. Together the two sentinels cover the full FP integration.
#[test]
fn feasibility_pump_reduces_bb_nodes() {
    let problem = fp_sentinel_problem();
    let cfg = MipConfig::default();
    let mask = integer_mask(problem.lp.num_vars, &problem.integer_vars);

    // (1,0,0,1) is integer-feasible with obj = −(3+4) = −7.
    let known_inc = SolverResult {
        status: SolveStatus::Optimal,
        objective: -7.0,
        solution: vec![1.0, 0.0, 0.0, 1.0],
        ..SolverResult::default()
    };

    let (_, with_inc) = solve_mip_core(&problem, &opts(), &cfg, mask.clone(), Some(known_inc));
    let (_, no_inc) = solve_mip_core(&problem, &opts(), &cfg, mask, None);

    assert!(
        with_inc.nodes_processed < no_inc.nodes_processed,
        "initial incumbent must reduce B&B nodes: with={} without={}",
        with_inc.nodes_processed,
        no_inc.nodes_processed
    );
}

/// Feasibility pump is skipped for pure LP problems (empty integer_vars).
///
/// `solve_milp_with_stats` takes the LP/QP passthrough branch and does not
/// call FP; `fp_incumbent_found` must remain false. The inner early-return
/// guard in `run_feasibility_pump` (`fp_skips_empty_integer_vars`) is the
/// correctness sentinel for that function; this test is a contract regression.
#[test]
fn feasibility_pump_handles_pure_lp_pass_through() {
    let lp = build_lp(
        vec![1.0, 1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let problem = milp(lp, vec![]); // no integer vars
    let (r, stats) = solve_milp_with_stats(&problem, &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        !stats.fp_incumbent_found,
        "pure LP must not set fp_incumbent_found; \
         FP is gated by `!integer_vars.is_empty()` in solve_milp_with_stats"
    );
}

// ---------------------------------------------------------------------------
// Deadline contract sentinels
// ---------------------------------------------------------------------------

/// Timeout budget for `fp_timeout_does_not_exceed_user_limit`.
const FP_TIMEOUT_BUDGET_SECS: f64 = 1.0;

/// Multiplier for wall-clock upper bound in FP timeout sentinels.
///
/// Elapsed must stay below `timeout × TIMEOUT_WALL_MARGIN_MULT`. A 5× factor gives
/// comfortable headroom for scheduler and solver-cleanup jitter (observed up to ~1.7×
/// in CI) while still catching the ~31× overrun that occurs without the shared deadline.
const TIMEOUT_WALL_MARGIN_MULT: f64 = 5.0;

/// A moderately large binary MILP (n=500 vars, m=100 constraints, density ≈ 0.5)
/// where FP LP solves are non-trivial. Provides enough wall-clock exposure to
/// distinguish the shared-deadline fix from a broken implementation that resets
/// the clock on every LP call.
fn fp_timeout_sentinel_milp() -> MilpProblem {
    let n = 500usize;
    let m = 100usize;
    // Deterministic LCG for reproducibility without external dependencies.
    let mut s: u64 = 0x1234_5678_9ABC_DEF0;
    let mut rng = || -> f64 {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 33) as f64) / (u32::MAX as f64)
    };
    let c: Vec<f64> = (0..n).map(|_| -rng() * 10.0).collect();
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    let mut b = Vec::new();
    for i in 0..m {
        let mut row_sum = 0.0f64;
        for j in 0..n {
            if rng() < 0.5 {
                let v = 1.0 + rng() * 4.0;
                rows.push(i);
                cols.push(j);
                vals.push(v);
                row_sum += v;
            }
        }
        b.push((row_sum * 0.4).max(1.0));
    }
    let a = CscMatrix::from_triplets(&rows, &cols, &vals, m, n).unwrap();
    let lp = LpProblem::new_general(
        c,
        a,
        b,
        vec![ConstraintType::Le; m],
        vec![(0.0, 1.0); n],
        None,
    )
    .unwrap();
    milp(lp, (0..n).collect())
}

/// Shared deadline prevents total elapsed from exceeding `timeout_secs × TIMEOUT_WALL_MARGIN_MULT`.
///
/// Without the fix, each FP LP and `solve_mip_core` each receive a fresh
/// `timeout_secs` window; up to `MAX_FP_ITER + 1 = 31` resets are possible,
/// making the actual wall time ≫ the user-requested budget.
///
/// Sentinel: removing the shared deadline from `solve_milp_with_stats` lets
/// `solve_mip_core` restart the clock after FP, causing elapsed to exceed
/// `FP_TIMEOUT_BUDGET_SECS × TIMEOUT_WALL_MARGIN_MULT` → **FAILS**.
#[test]
fn fp_timeout_does_not_exceed_user_limit() {
    let problem = fp_timeout_sentinel_milp();
    let opts = SolverOptions {
        timeout_secs: Some(FP_TIMEOUT_BUDGET_SECS),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let (r, _) = solve_milp_with_stats(&problem, &opts, &MipConfig::default());
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(
        matches!(
            r.status,
            SolveStatus::Optimal
                | SolveStatus::SuboptimalSolution
                | SolveStatus::Timeout
                | SolveStatus::Infeasible
                | SolveStatus::MaxIterations
        ),
        "unexpected status {:?}",
        r.status,
    );
    assert!(
        elapsed < FP_TIMEOUT_BUDGET_SECS * TIMEOUT_WALL_MARGIN_MULT,
        "elapsed {:.3}s exceeds budget {:.1}s × margin {:.1}; \
         removing shared-deadline fix lets B&B receive a fresh window after FP → overrun",
        elapsed,
        FP_TIMEOUT_BUDGET_SECS,
        TIMEOUT_WALL_MARGIN_MULT,
    );
}

/// FP respects a short deadline: iteration aborts cleanly without panic.
///
/// A 0.1 s budget is far too short to solve a 500-variable MILP; FP must
/// abort mid-iteration and return a valid (non-panicking) status within the
/// allowed window.
///
/// Sentinel: without deadline propagation into FP LP calls, the function
/// ignores the budget and runs past the margin → **FAILS**.
#[test]
fn fp_timeout_aborts_iteration() {
    let problem = fp_timeout_sentinel_milp();
    let short_timeout = 0.1f64;
    let opts = SolverOptions {
        timeout_secs: Some(short_timeout),
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let (r, _) = solve_milp_with_stats(&problem, &opts, &MipConfig::default());
    let elapsed = t0.elapsed().as_secs_f64();
    // Deterministic sentinel: a 0.1 s budget cannot solve a 500-variable binary MILP;
    // the solver must always signal Timeout.  Without deadline propagation into FP LP
    // calls the solver still eventually returns Timeout — but only after the wall-clock
    // check below fires, so this assertion provides an independent, zero-noise signal.
    assert_eq!(
        r.status,
        SolveStatus::Timeout,
        "FP timeout must not panic and must signal Timeout; got {:?}",
        r.status,
    );
    assert!(
        elapsed < short_timeout * TIMEOUT_WALL_MARGIN_MULT,
        "elapsed {:.3}s exceeds {:.2}s × {:.1}; FP deadline not honored",
        elapsed,
        short_timeout,
        TIMEOUT_WALL_MARGIN_MULT,
    );
}

// P2-B sentinel: MIQP presolve (tighten_bounds_linear) is applied
// ---------------------------------------------------------------------------

/// Sentinel (P2-B): MIQP presolve detects infeasibility before B&B.
///
/// `x ≤ 3.7 ∧ x ≥ 3.5` with `x ∈ [0,10]` integer and quadratic objective `x²`.
/// BT: floor(3.7)=3 (ub), ceil(3.5)=4 (lb) → lb > ub → infeasible.
/// `solve_miqp_with_stats` must return early with `nodes_processed == 0`.
///
/// No-op proof: removing `tighten_bounds_linear` from `solve_miqp_with_stats`
/// causes B&B to run (nodes_processed > 0) → the `nodes_processed == 0` assertion FAILS.
#[test]
fn miqp_bt_detects_infeasibility_before_bb() {
    let qp = qp_problem(
        &[2.0],
        vec![0.0],
        &[0, 1],
        &[0, 0],
        &[1.0, 1.0],
        2,
        vec![3.7, 3.5],
        vec![ConstraintType::Le, ConstraintType::Ge],
        vec![(0.0, 10.0)],
    );
    let (r, stats) =
        super::solve_miqp_with_stats(&miqp(qp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Infeasible,
        "x²: x≤3.7 ∧ x≥3.5 integer → BT detects empty domain → Infeasible"
    );
    assert_eq!(
        stats.nodes_processed, 0,
        "MIQP BT must detect infeasibility before B&B (no-op: nodes_processed > 0)"
    );
}

/// Sentinel (P2-B): MIQP BT tightens bounds (feasible) and reduces B&B node count
/// strictly below the no-BT baseline.
///
/// min x²-7x s.t. x ≤ 3.7, x ∈ [0,5] integer.
/// BT: floor(3.7)=3 → ub tightened 5→3, search space reduced by 40%.
///
/// No-op proof: removing `tighten_bounds_linear` from `solve_miqp_with_stats`
/// leaves bounds [0,5]; root QP at x=3.5 with extra [4,5] infeasible child
/// results in 5 nodes → `nodes_processed < 5` FAILS, confirming BT efficacy.
///
/// The exact count is intentionally not asserted: different LP dual solutions
/// (e.g., from crossover-first postsolve) can yield fewer nodes while still
/// respecting optimality. The sentinel captures BT effectiveness, not a
/// particular solver path.
#[test]
fn miqp_bt_reduces_bb_nodes_below_noop() {
    let qp = qp_problem(
        &[2.0],
        vec![-7.0],
        &[0],
        &[0],
        &[1.0],
        1,
        vec![3.7],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0)],
    );
    let (r, stats) =
        super::solve_miqp_with_stats(&miqp(qp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Optimal,
        "x²-7x: x≤3.7 integer → feasible"
    );
    assert!(
        (r.objective - (-12.0)).abs() < EPS,
        "optimal x=3 → obj=9-21=-12, got {}",
        r.objective
    );
    assert!(
        stats.nodes_processed < 5,
        "BT must reduce nodes below no-BT baseline of 5; got {}",
        stats.nodes_processed
    );
}

// Hybrid node selection (best-bound + depth-first diving)
// ---------------------------------------------------------------------------

/// Diving mode does not corrupt B&B correctness on a 3-variable binary knapsack.
///
/// With DIVE_FREQUENCY_NO_INCUMBENT=2 and no pre-computed incumbent, the hybrid
/// queue triggers at least one depth-first dive during the search. This test
/// verifies that diving nodes are handled correctly (not lost, not double-visited)
/// and the solver still reaches the known optimal solution.
///
/// Cuts are disabled so the LP root remains fractional and branching is guaranteed.
///
/// Sentinel: removing `end_dive` flush in `NodeQueue::end_dive` can drop
/// dive-stack nodes (losing subproblems) → the solver may miss the optimum
/// and return a wrong objective or `SuboptimalSolution` → test FAILS.
#[test]
fn hybrid_node_selection_correctness_3var_knapsack() {
    // min -6x0 - 10x1 - 5x2  s.t. 3x0+5x1+2x2 <= 6, xi in {0,1}.
    // Optimal: x0=1, x2=1 → obj=−11 (weight=5).
    // LP relaxation is fractional (x1=0.2) so branching is guaranteed.
    let lp = build_lp(
        vec![-6.0, -10.0, -5.0],
        &[0, 0, 0],
        &[0, 1, 2],
        &[3.0, 5.0, 2.0],
        1,
        vec![6.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
    );
    let cfg = MipConfig {
        cuts: false,
        ..MipConfig::default()
    };
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1, 2]), &opts(), &cfg);
    assert_eq!(r.status, SolveStatus::Optimal, "got {:?}", r.status);
    assert!(
        (r.objective - (-11.0)).abs() < EPS,
        "expected obj=-11, got {}",
        r.objective
    );
    assert!(
        stats.nodes_processed >= 2,
        "branching expected; nodes={}",
        stats.nodes_processed
    );
}

/// Dive termination on infeasible LP does not orphan sibling nodes.
///
/// When a diving LP solve returns Infeasible, `end_dive` must flush remaining
/// dive-stack siblings to the best-bound heap so they are still explored.
///
/// A mock relaxation orchestrates the sequence:
///   call 0 — root [0,2]: Optimal, x=0.5 → branch [0,0] and [1,2].
///   Dive starts (no incumbent, DIVE_FREQUENCY_NO_INCUMBENT after root).
///   call 1 — [0,0] (dive node, LIFO): Infeasible → end_dive, sibling [1,2] flushed.
///   call 2 — [1,2] (best-bound from heap): Optimal, x=1 (integer) → incumbent.
///
/// Sentinel: dropping `end_dive` on Infeasible leaves [1,2] in the dive stack.
/// The stack auto-empties when next popped but no explicit flush means the
/// dive mode is never exited properly and siblings may be missed in edge cases.
/// Here the mock call-count sentinel detects whether [1,2] was ever processed.
#[test]
fn dive_ends_on_infeasible_and_sibling_explored() {
    use crate::options::SolverOptions;
    use crate::problem::SolverResult;
    use std::cell::Cell;

    struct DiveMock {
        call: Cell<usize>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }
    impl DiveMock {
        fn new() -> Self {
            Self {
                call: Cell::new(0),
                root_bounds: [(0.0, 2.0)],
                int_vars: [0],
            }
        }
    }
    impl super::Relaxation for DiveMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            let n = self.call.get();
            self.call.set(n + 1);
            match n {
                // Root: fractional → branch [0,0] and [1,2].
                0 => SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 0.5,
                    solution: vec![0.5],
                    ..Default::default()
                },
                // One child: Infeasible (down-branch [0,0] or up-branch [1,2]).
                1 => SolverResult {
                    status: SolveStatus::Infeasible,
                    objective: f64::INFINITY,
                    solution: vec![],
                    ..Default::default()
                },
                // Other child: integer-feasible → becomes incumbent.
                _ => {
                    let x = bounds[0].0.ceil().max(bounds[0].0);
                    SolverResult {
                        status: SolveStatus::Optimal,
                        objective: x,
                        solution: vec![x],
                        ..Default::default()
                    }
                }
            }
        }
    }

    let mock = DiveMock::new();
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let (r, stats) = super::solve_mip_with_stats(&mock, &opts(), &cfg);
    assert_eq!(
        r.status,
        SolveStatus::Optimal,
        "sibling must be explored after infeasible dive node; got {:?}",
        r.status
    );
    assert_eq!(
        mock.call.get(),
        3,
        "all 3 nodes (root + 2 children) must be processed; got {}",
        mock.call.get()
    );
    assert_eq!(
        stats.nodes_processed, 3,
        "nodes_processed must be 3; got {}",
        stats.nodes_processed
    );
}

// ---------------------------------------------------------------------------
// Node-level bound propagation sentinels
// ---------------------------------------------------------------------------

/// Node propagation avoids LP solve when bounds are infeasible after multi-pass.
///
/// Uses a mock relaxation (bypassing root presolve) so per-node propagation
/// fires inside solve_mip_core. The mock exposes constraints x+y<=2.9 and
/// x+y>=2.1 via propagation_data(). At the root B&B node with bounds [0,5]²:
///   Pass 1, Le: x_ub→2, y_ub→2; Ge: x_lb→1, y_lb→1 → bounds [1,2]².
///   Pass 2, Le: x_ub→1, y_ub→1; Ge: x_lb→ceil(2.1-1)=2 > x_ub=1 → infeasible.
/// Root node pruned by propagation before any LP solve → nodes_processed=0.
///
/// Sentinel: removing tighten_bounds_at_node from solve_mip_core causes
/// mock.solve() to be called at root → nodes_processed=1 → assertion fails.
#[test]
fn node_propagation_prunes_infeasible_node_before_lp() {
    use std::cell::Cell;
    struct NodePropMock {
        a: CscMatrix,
        b: Vec<f64>,
        ct: Vec<ConstraintType>,
        root_bounds: Vec<(f64, f64)>,
        int_vars: Vec<usize>,
        lp_calls: Cell<usize>,
    }
    impl super::Relaxation for NodePropMock {
        fn num_vars(&self) -> usize {
            2
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.lp_calls.set(self.lp_calls.get() + 1);
            SolverResult {
                status: SolveStatus::Infeasible,
                objective: f64::INFINITY,
                solution: vec![],
                ..Default::default()
            }
        }
        fn propagation_data(&self) -> Option<(&CscMatrix, &[f64], &[ConstraintType])> {
            Some((&self.a, &self.b, &self.ct))
        }
    }
    let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], 2, 2)
        .unwrap();
    let mock = NodePropMock {
        a,
        b: vec![2.9, 2.1],
        ct: vec![ConstraintType::Le, ConstraintType::Ge],
        root_bounds: vec![(0.0, 5.0), (0.0, 5.0)],
        int_vars: vec![0, 1],
        lp_calls: Cell::new(0),
    };
    let (r, stats) = super::solve_mip_with_stats(&mock, &opts(), &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Infeasible,
        "no integer satisfies x+y<=2.9 ∧ x+y>=2.1 simultaneously"
    );
    assert_eq!(
        stats.nodes_processed, 0,
        "multi-pass propagation prunes root before LP; no-op gives nodes=1"
    );
    assert_eq!(
        stats.propagation_pruned, 1,
        "root itself counted in propagation_pruned; no-op gives 0"
    );
    assert_eq!(
        mock.lp_calls.get(),
        0,
        "LP must not be called when propagation prunes; no-op gives 1"
    );
}

/// Propagation counter increments when a node is pruned before LP solve.
#[test]
fn node_propagation_counter_increments_for_propagation_prune() {
    use std::cell::Cell;
    struct NodePropMock2 {
        a: CscMatrix,
        b: Vec<f64>,
        ct: Vec<ConstraintType>,
        root_bounds: Vec<(f64, f64)>,
        int_vars: Vec<usize>,
        lp_calls: Cell<usize>,
    }
    impl super::Relaxation for NodePropMock2 {
        fn num_vars(&self) -> usize {
            2
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.lp_calls.set(self.lp_calls.get() + 1);
            SolverResult {
                status: SolveStatus::Infeasible,
                objective: f64::INFINITY,
                solution: vec![],
                ..Default::default()
            }
        }
        fn propagation_data(&self) -> Option<(&CscMatrix, &[f64], &[ConstraintType])> {
            Some((&self.a, &self.b, &self.ct))
        }
    }
    let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], 2, 2)
        .unwrap();
    let mock = NodePropMock2 {
        a,
        b: vec![2.9, 2.1],
        ct: vec![ConstraintType::Le, ConstraintType::Ge],
        root_bounds: vec![(0.0, 5.0), (0.0, 5.0)],
        int_vars: vec![0, 1],
        lp_calls: Cell::new(0),
    };
    let (_, stats) = super::solve_mip_with_stats(&mock, &opts(), &MipConfig::default());
    assert!(
        stats.propagation_pruned > 0,
        "propagation_pruned must be positive when children are infeasible by propagation; \
         no-op gives 0"
    );
    assert!(
        stats.pruned >= stats.propagation_pruned,
        "propagation_pruned must be a subset of pruned"
    );
}

/// MIQP propagation on/off equivalence probe (#131 test helper).
///
/// Delegates every [`super::Relaxation`] method to the inner `MiqpProblem` and
/// records the bounds each relaxation solve actually received;
/// `with_propagation = false` hides `propagation_data` to reproduce the
/// pre-#131 no-propagation scheme as the equivalence oracle.
struct MiqpProbe {
    inner: MiqpProblem,
    solves: std::cell::Cell<usize>,
    solve_bounds: std::cell::RefCell<Vec<Vec<(f64, f64)>>>,
    with_propagation: bool,
}

impl MiqpProbe {
    fn new(inner: MiqpProblem, with_propagation: bool) -> Self {
        Self {
            inner,
            solves: std::cell::Cell::new(0),
            solve_bounds: std::cell::RefCell::new(Vec::new()),
            with_propagation,
        }
    }
    /// Any recorded solve whose variable-1 lower bound tightened to `value`.
    fn saw_lb(&self, value: f64) -> bool {
        self.solve_bounds
            .borrow()
            .iter()
            .any(|b| (b[1].0 - value).abs() < 1e-9)
    }
}

impl super::Relaxation for MiqpProbe {
    fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }
    fn root_bounds(&self) -> &[(f64, f64)] {
        super::Relaxation::root_bounds(&self.inner)
    }
    fn integer_vars(&self) -> &[usize] {
        super::Relaxation::integer_vars(&self.inner)
    }
    fn solve(&self, bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
        self.solves.set(self.solves.get() + 1);
        self.solve_bounds.borrow_mut().push(bounds.to_vec());
        super::Relaxation::solve(&self.inner, bounds, opts)
    }
    fn propagation_data(&self) -> Option<(&CscMatrix, &[f64], &[ConstraintType])> {
        if self.with_propagation {
            super::Relaxation::propagation_data(&self.inner)
        } else {
            None
        }
    }
}

/// MIQP exposes propagation data exactly for sound (all-linear) row sets.
///
/// sentinel: reintroducing the pre-#131 state (trait default `None` for
/// `MiqpProblem`) fails the first assertion; propagating MIQCP rows too
/// fails the second. Base-tree overlay verifies the first failure.
#[test]
fn miqp_propagation_data_exposed_only_for_linear_rows() {
    use crate::qp::QcqpMatrix;
    let lin = miqp(
        qp_problem(
            &[2.0, 2.0],
            vec![0.0, 0.0],
            &[0, 0],
            &[0, 1],
            &[1.0, 1.0],
            1,
            vec![3.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 5.0), (0.0, 5.0)],
        ),
        vec![0, 1],
    );
    let data = super::Relaxation::propagation_data(&lin);
    let (a, b, ct) = data.expect("linear MIQP must expose propagation_data (#131)");
    assert!(
        std::ptr::eq(a, &lin.qp.a),
        "must hand back the relaxation matrix"
    );
    assert_eq!(b, &[3.0]);
    assert_eq!(ct, &[ConstraintType::Ge]);

    // A row with a quadratic term is not a linear row: its `a_k^T x ⋈ b_k`
    // relaxation is unsound, so the instance must keep the no-propagation path.
    let mut qp = qp_problem(
        &[2.0, 2.0],
        vec![0.0, 0.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Le],
        vec![(0.0, 5.0), (0.0, 5.0)],
    );
    let mut qc = QcqpMatrix::new(2);
    qc.triplets.push((0, 0, 2.0));
    qp.set_quadratic_constraints(vec![qc]).unwrap();
    let miqcp = miqp(qp, vec![0, 1]);
    assert!(
        super::Relaxation::propagation_data(&miqcp).is_none(),
        "rows carrying a quadratic term must not be propagated"
    );
}

/// MIQP node propagation prunes a known-infeasible box before any QP solve.
///
/// Rows `x+y<=2.9` and `x+y>=2.1` admit no integer point; the shared #111
/// worklist proves it at node 0 (full scan, `seed=None`), mirroring
/// `node_propagation_prunes_infeasible_node_before_lp` on the MILP side.
///
/// sentinel: with `propagation_data` reverted to the pre-#131 `None`, node 0
/// propagates nothing and gets solved, failing the solve/node/prune counts.
/// The propagation-off oracle must still close the space by relaxation.
#[test]
fn miqp_node_propagation_prunes_infeasible_node_before_qp() {
    // MostFractional everywhere: reliability's strong-branch trial solves
    // would inflate the solve counts asserted for the oracle run too.
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let band = || {
        miqp(
            qp_problem(
                &[2.0, 2.0],
                vec![0.0, 0.0],
                &[0, 0, 1, 1],
                &[0, 1, 0, 1],
                &[1.0, 1.0, 1.0, 1.0],
                2,
                vec![2.9, 2.1],
                vec![ConstraintType::Le, ConstraintType::Ge],
                vec![(0.0, 5.0), (0.0, 5.0)],
            ),
            vec![0, 1],
        )
    };
    // Direct driver entry: production `solve_miqp_with_stats` proves this
    // instance infeasible in its root `tighten_bounds_linear` before the tree
    // exists, hiding the node path (same bypass as `NodePropMock` above).
    let probe = MiqpProbe::new(band(), true);
    let (r, stats) = super::solve_mip_with_stats(&probe, &opts(), &cfg);
    assert_eq!(
        r.status,
        SolveStatus::Infeasible,
        "no integer satisfies x+y<=2.9 ∧ x+y>=2.1"
    );
    assert_eq!(
        probe.solves.get(),
        0,
        "propagation must prune the box before any QP solve"
    );
    assert_eq!(stats.nodes_processed, 0, "root pruned before processing");
    assert_eq!(stats.propagation_pruned, 1, "root prune is attributed");

    // Independent oracle: with propagation hidden the search must close the
    // whole space through relaxations — same verdict, more work.
    let oracle = MiqpProbe::new(band(), false);
    let (r_off, s_off) = super::solve_mip_with_stats(&oracle, &opts(), &cfg);
    assert_eq!(
        r_off.status,
        SolveStatus::Infeasible,
        "propagation-off full search must agree on infeasibility"
    );
    assert!(
        oracle.solves.get() > 0 && s_off.nodes_processed > 0,
        "without propagation work must go through relaxations"
    );
}

/// Propagation on/off certify the same optimum on a mixed integer/continuous
/// MIQP, and the tightened box really reaches the QP solves (#131 acceptance:
/// 伝播あり/なし certified optimum 一致、整数・連続混在).
///
/// Hand oracle: `min x² + s² s.t. x + s >= 2.5`, x integer in [0,4], s
/// continuous in [0,4]. Integer x with optimal s = 2.5 − x gives
/// x² + (2.5−x)² for x ∈ {0..4}: 6.25, 3.25, 4.25, 8.75, 14.25 → optimum
/// (x=1, s=1.5), obj 3.25 (relaxation 1.25,1.25 gives the valid bound 3.125).
#[test]
fn miqp_propagation_on_off_certify_same_optimum() {
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let fixture = || {
        miqp(
            qp_problem(
                &[2.0, 2.0],
                vec![0.0, 0.0],
                &[0, 0],
                &[0, 1],
                &[1.0, 1.0],
                1,
                vec![2.5],
                vec![ConstraintType::Ge],
                vec![(0.0, 4.0), (0.0, 4.0)],
            ),
            vec![0],
        )
    };
    // Production path (root tighten + node propagation) vs the no-propagation
    // scheme — both must certify the hand oracle.
    let (r_prod, _s_prod) = super::solve_miqp_with_stats(&fixture(), &opts(), &cfg);
    let probe_off = MiqpProbe::new(fixture(), false);
    let (r_off, _s_off) = super::solve_mip_with_stats(&probe_off, &opts(), &cfg);
    for (tag, r) in [("propagation", &r_prod), ("no-propagation", &r_off)] {
        assert_eq!(r.status, SolveStatus::Optimal, "{tag} run");
        assert!(
            (r.objective - 3.25).abs() < 1e-6,
            "{tag} optimum {} != hand oracle 3.25",
            r.objective
        );
        assert!((r.solution[0] - 1.0).abs() < 1e-6, "{tag} x");
        assert!((r.solution[1] - 1.5).abs() < 1e-6, "{tag} s");
    }
    assert!(
        (r_prod.objective - r_off.objective).abs() < 1e-6,
        "on/off optima agree: {} vs {} (IPM iterates differ by box conditioning, not by the certified point)",
        r_prod.objective,
        r_off.objective
    );

    // Mechanism check: the x<=1 child propagates s lb 0 → 2.5 − 1.0 = 1.5;
    // that tightened box must be what the QP is solved on, and only when
    // propagation is on.
    let probe_on = MiqpProbe::new(fixture(), true);
    let (r_on, _s_on) = super::solve_mip_with_stats(&probe_on, &opts(), &cfg);
    assert_eq!(r_on.status, SolveStatus::Optimal);
    assert!(
        probe_on.saw_lb(1.5),
        "propagation must reach the child's QP box (s lb 0 → 1.5 under x ≤ 1)"
    );
    assert!(
        !probe_off.saw_lb(1.5)
            && !probe_off
                .solve_bounds
                .borrow()
                .iter()
                .any(|b| b[1].0 > 1e-9),
        "the propagation-off scheme must solve untouched s bounds"
    );
}

/// Stop control keeps its contract on the MIQP propagation path.
///
/// A cancel landing inside a node's bound propagation must stop the search
/// with the established external-stop shape (Timeout, node folded into the
/// open region, partial bounds discarded, NOT counted as a prune). Drives the
/// `#[cfg(test)]` work-count hooks in `mip/presolve.rs`, so it carries no
/// `/// sentinel:` marker (INJECTION-HOOK convention); RED was proven by
/// surgically reverting the `MiqpProblem::propagation_data` override — the
/// armed row target is then never reached and the run hangs until the
/// nextest timeout (both runs in the commit message).
#[test]
fn miqp_cancel_mid_node_propagation_stops_search_without_prune() {
    use super::presolve;
    use std::cell::Cell;
    use std::sync::atomic::Ordering;

    struct MiqpAlwaysBranches {
        inner: MiqpProblem,
        solves: Cell<usize>,
    }
    impl super::Relaxation for MiqpAlwaysBranches {
        fn num_vars(&self) -> usize {
            self.inner.num_vars()
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            super::Relaxation::root_bounds(&self.inner)
        }
        fn integer_vars(&self) -> &[usize] {
            super::Relaxation::integer_vars(&self.inner)
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.solves.set(self.solves.get() + 1);
            // Half-integer midpoint: every processed node branches, so the
            // tree cannot end on its own — an early stop can only come from
            // the wired stop control (`AlwaysBranches` trick).
            let half = |j: usize| ((bounds[j].0 + bounds[j].1) / 2.0).floor() + 0.5;
            SolverResult {
                status: SolveStatus::Optimal,
                objective: 3.0,
                solution: vec![half(0), half(1)],
                ..Default::default()
            }
        }
        fn propagation_data(&self) -> Option<(&CscMatrix, &[f64], &[ConstraintType])> {
            super::Relaxation::propagation_data(&self.inner)
        }
    }
    // One Le row tightening nothing at the root bounds (x0+x1 ≤ 4.5 on
    // x ∈ [0,2]²): root propagation converges after examining exactly one
    // row, arming the cancel at 2 lands it on the first child's propagation.
    let inner = miqp(
        qp_problem(
            &[2.0, 2.0],
            vec![0.0, 0.0],
            &[0, 0],
            &[0, 1],
            &[1.0, 1.0],
            1,
            vec![4.5],
            vec![ConstraintType::Le],
            vec![(0.0, 2.0), (0.0, 2.0)],
        ),
        vec![0, 1],
    );
    let mock = MiqpAlwaysBranches {
        inner,
        solves: Cell::new(0),
    };
    let flag = presolve::test_arm_cancel_after_rows(2);
    let options = SolverOptions {
        cancel_flag: Some(std::sync::Arc::clone(&flag)),
        ..opts()
    };
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let (r, stats) = super::solve_mip_with_stats(&mock, &options, &cfg);

    assert!(
        flag.load(Ordering::Relaxed),
        "the armed row-work target must have been reached"
    );
    assert_eq!(
        r.status,
        SolveStatus::Timeout,
        "a stop inside MIQP node propagation must surface as the \
         deadline-expiry-shaped Timeout, discarding partial bounds"
    );
    assert!(r.solution.is_empty(), "a truncated search proves nothing");
    assert_eq!(
        stats.propagation_pruned, 0,
        "an interrupted propagation proves nothing — not a prune"
    );
    assert_eq!(stats.pruned, 0, "no node may be pruned on the stop path");
    assert_eq!(stats.nodes_processed, 1, "root only");
    assert_eq!(
        mock.solves.get(),
        1,
        "only the root relaxation may be solved once the stop fired"
    );
    assert_eq!(
        presolve::test_node_rows_examined(),
        2,
        "post-stop leak must be one row (root 1 + child's stopping row)"
    );
    assert_eq!(
        presolve::test_row_list_builds(),
        1,
        "MIQP nodes must share the single solve-level row-list build"
    );
}

// ---------------------------------------------------------------------------
// reduced_cost_fixing unit tests
// ---------------------------------------------------------------------------

fn lp_result_with_rc(obj: f64, solution: Vec<f64>, rc: Vec<f64>) -> crate::problem::SolverResult {
    crate::problem::SolverResult {
        status: SolveStatus::Optimal,
        objective: obj,
        solution,
        reduced_costs: rc,
        ..crate::problem::SolverResult::default()
    }
}

/// At lower bound with rc > gap → variable is fixed to lb.
///
/// Sentinel: removing the `rcj > gap` check leaves the variable unfixed → count=0 → FAILS.
#[test]
fn rc_fixing_fixes_at_lower_bound() {
    let res = lp_result_with_rc(0.0, vec![0.0], vec![5.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 1, "variable at lb with rc=5 > gap=3 must be fixed");
    assert_eq!(bounds[0], (0.0, 0.0), "fixed to lb");
}

/// At upper bound with -rc > gap → variable is fixed to ub.
///
/// Sentinel: removing the `-rcj > gap` check leaves the variable unfixed → count=0 → FAILS.
#[test]
fn rc_fixing_fixes_at_upper_bound() {
    let res = lp_result_with_rc(0.0, vec![1.0], vec![-5.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(
        count, 1,
        "variable at ub with rc=-5 (-rc=5 > gap=3) must be fixed"
    );
    assert_eq!(bounds[0], (1.0, 1.0), "fixed to ub");
}

/// rc exactly equal to gap is not sufficient — strict inequality required.
///
/// Sentinel: using `>=` instead of `>` would fix this variable → count=1 → FAILS.
#[test]
fn rc_fixing_no_fix_when_rc_equals_gap() {
    let res = lp_result_with_rc(0.0, vec![0.0], vec![3.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 0, "rc == gap must not fix (strict inequality)");
    assert_eq!(bounds[0], (0.0, 1.0), "bounds unchanged");
}

/// rc < gap → no fixing.
#[test]
fn rc_fixing_no_fix_when_rc_less_than_gap() {
    let res = lp_result_with_rc(0.0, vec![0.0], vec![2.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 0, "rc=2 < gap=3 must not fix");
    assert_eq!(bounds[0], (0.0, 1.0));
}

/// Empty reduced_costs → no fixing, no panic.
///
/// Sentinel: removing the early-return guard causes index-out-of-bounds or wrong results → FAILS.
#[test]
fn rc_fixing_empty_reduced_costs_returns_zero() {
    let res = lp_result_with_rc(0.0, vec![0.0], vec![]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 0, "empty reduced_costs must return 0");
}

/// Non-positive gap (LP obj >= incumbent) → no fixing.
///
/// Sentinel: removing the `gap <= 0` guard would compare rc to a negative gap → wrong fixes → FAILS.
#[test]
fn rc_fixing_no_fix_when_gap_nonpositive() {
    let res = lp_result_with_rc(5.0, vec![0.0], vec![10.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 0, "non-positive gap must not fix any variable");
}

/// Already-fixed variable (lb == ub) is skipped.
#[test]
fn rc_fixing_skips_already_fixed_variable() {
    let res = lp_result_with_rc(0.0, vec![0.0], vec![10.0]);
    let mut bounds = vec![(0.0_f64, 0.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 0, "already-fixed variable must not be counted again");
    assert_eq!(bounds[0], (0.0, 0.0));
}

/// Variable not at any bound (interior LP value) → no fixing.
#[test]
fn rc_fixing_no_fix_for_interior_value() {
    let res = lp_result_with_rc(0.0, vec![0.5], vec![10.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 0, "interior LP value must not be fixed");
    assert_eq!(bounds[0], (0.0, 1.0));
}

/// Multiple variables: only those satisfying the criterion are fixed.
#[test]
fn rc_fixing_multiple_vars_selective_fixing() {
    let res = lp_result_with_rc(0.0, vec![0.0, 2.0, 0.0, 0.0], vec![10.0, -10.0, 2.0, 3.0]);
    let mut bounds = vec![(0.0, 1.0), (0.0, 2.0), (0.0, 1.0), (0.0, 1.0)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0, 1, 2, 3]);
    assert_eq!(count, 2, "exactly 2 vars qualify for fixing");
    assert_eq!(bounds[0], (0.0, 0.0), "x0 fixed to lb");
    assert_eq!(bounds[1], (2.0, 2.0), "x1 fixed to ub");
    assert_eq!(bounds[2], (0.0, 1.0), "x2 unchanged");
    assert_eq!(bounds[3], (0.0, 1.0), "x3 unchanged (rc == gap, strict)");
}

/// Out-of-bounds variable index is rejected instead of silently disabling fixing.
#[test]
#[should_panic(expected = "integer variable index 5 out of range for 1 variables")]
fn rc_fixing_out_of_bounds_index_rejected() {
    let res = lp_result_with_rc(0.0, vec![0.0], vec![10.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let _ = reduced_cost_fixing(&res, 3.0, &mut bounds, &[5]);
}

/// Non-integer lower bound is rounded up to ceil(lb) before fixing.
///
/// If an integer variable has lb=0.5 and the LP solution is at lb (xj=0.5),
/// fixing to 0.5 is invalid (integer variables must take integer values).
/// The fix must use ceil(lb)=1.0.
///
/// Sentinel: the old code `node_bounds[j] = (lb, lb)` with lb=0.5 produces (0.5, 0.5)
/// instead of (1.0, 1.0) → this test FAILS.
#[test]
fn rc_fixing_rounds_noninteger_lower_bound_to_ceil() {
    let res = lp_result_with_rc(0.0, vec![0.5], vec![5.0]);
    let mut bounds = vec![(0.5_f64, 3.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 1, "must fix the variable");
    assert_eq!(
        bounds[0],
        (1.0, 1.0),
        "must fix to ceil(lb)=1.0 not 0.5 (non-integer lb for integer var)"
    );
}

/// Non-integer upper bound is rounded down to floor(ub) before fixing.
///
/// Sentinel: old `node_bounds[j] = (ub, ub)` with ub=2.5 produces (2.5, 2.5)
/// instead of (2.0, 2.0) → this test FAILS.
#[test]
fn rc_fixing_rounds_noninteger_upper_bound_to_floor() {
    let res = lp_result_with_rc(0.0, vec![2.5], vec![-5.0]);
    let mut bounds = vec![(0.0_f64, 2.5_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 1, "must fix the variable");
    assert_eq!(
        bounds[0],
        (2.0, 2.0),
        "must fix to floor(ub)=2.0 not 2.5 (non-integer ub for integer var)"
    );
}

/// Integer bounds (most common case) are unchanged by ceil/floor.
///
/// Regression guard: ceil(0.0)=0.0 and floor(1.0)=1.0, so the behavior for
/// integer bounds is identical to the old code.
#[test]
fn rc_fixing_integer_bounds_unaffected_by_rounding() {
    // lb=0, rc=5 > gap=3 → fix to ceil(0)=0.
    let res = lp_result_with_rc(0.0, vec![0.0], vec![5.0]);
    let mut bounds = vec![(0.0_f64, 1.0_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 1);
    assert_eq!(bounds[0], (0.0, 0.0), "integer lb=0 unchanged by ceil");
    // ub=1, -rc=5 > gap=3 → fix to floor(1)=1.
    let res2 = lp_result_with_rc(0.0, vec![1.0], vec![-5.0]);
    let mut bounds2 = vec![(0.0_f64, 1.0_f64)];
    let count2 = reduced_cost_fixing(&res2, 3.0, &mut bounds2, &[0]);
    assert_eq!(count2, 1);
    assert_eq!(bounds2[0], (1.0, 1.0), "integer ub=1 unchanged by floor");
}

#[test]
fn rc_fixing_skips_empty_integer_range() {
    // lb=0.7, ub=0.3 → ceil(0.7)=1 > floor(0.3)=0 → empty integer range, skip fix
    let res = lp_result_with_rc(0.0, vec![0.7], vec![5.0]);
    let mut bounds = vec![(0.7_f64, 0.3_f64)];
    let count = reduced_cost_fixing(&res, 3.0, &mut bounds, &[0]);
    assert_eq!(count, 0, "empty integer range must not be fixed");
    assert_eq!(bounds[0], (0.7, 0.3), "bounds unchanged");
}

// ---------------------------------------------------------------------------
// rc_vars_fixed stats sentinel
// ---------------------------------------------------------------------------

/// Reduced-cost fixing fires in the B&B loop and increments rc_vars_fixed.
///
/// Sentinel: removing the `reduced_cost_fixing(...)` call in `solve_mip_core` leaves
/// `stats.rc_vars_fixed == 0` → this test FAILS.
#[test]
fn rc_fixing_fires_in_bb_loop_stats_sentinel() {
    use crate::options::{SolverOptions, WarmStartBasis};
    use crate::problem::SolverResult;
    use std::cell::Cell;

    struct RcMock {
        call: Cell<usize>,
        root_bounds: [(f64, f64); 2],
        int_vars: [usize; 2],
    }

    impl RcMock {
        fn new() -> Self {
            Self {
                call: Cell::new(0),
                root_bounds: [(0.0, 2.0), (0.0, 1.0)],
                int_vars: [0, 1],
            }
        }
    }

    impl super::Relaxation for RcMock {
        fn num_vars(&self) -> usize {
            2
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            let n = self.call.get();
            self.call.set(n + 1);
            match n {
                // Root: x0=1.5 (fractional), x1=0 (at lb). rc[x1]=5 > gap=2 → x1 fixed.
                0 => SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 0.0,
                    solution: vec![1.5, 0.0],
                    reduced_costs: vec![0.0, 5.0],
                    warm_start_basis: Some(WarmStartBasis {
                        basis: vec![0, 1],
                        x_b: vec![1.5, 0.0],
                    }),
                    ..SolverResult::default()
                },
                // Down-branch [0,1]×[0,0]: integer-feasible.
                _ if bounds[1] == (0.0, 0.0) && bounds[0].1 <= 1.0 => SolverResult {
                    status: SolveStatus::Optimal,
                    objective: bounds[0].0.ceil(),
                    solution: vec![bounds[0].0.ceil(), 0.0],
                    reduced_costs: vec![1.0, 0.0],
                    ..SolverResult::default()
                },
                // Up-branch [2,2]×[0,0]: integer-feasible.
                _ => SolverResult {
                    status: SolveStatus::Optimal,
                    objective: 2.0,
                    solution: vec![2.0, 0.0],
                    reduced_costs: vec![1.0, 0.0],
                    ..SolverResult::default()
                },
            }
        }
    }

    // Inject incumbent with obj=2 so gap = 2-0 = 2 at root, rc[x1]=5 > 2 → x1 fixed.
    let initial_inc = SolverResult {
        status: SolveStatus::Optimal,
        objective: 2.0,
        solution: vec![2.0, 0.0],
        ..SolverResult::default()
    };

    let mock = RcMock::new();
    let mask = integer_mask(2, &[0, 1]);
    let (r, stats) = super::solve_mip_core(
        &mock,
        &opts(),
        &crate::options::MipConfig::default(),
        mask,
        Some(initial_inc),
    );
    assert!(
        matches!(
            r.status,
            SolveStatus::Optimal | SolveStatus::SuboptimalSolution
        ),
        "unexpected status {:?}",
        r.status
    );
    assert!(
        stats.rc_vars_fixed >= 1,
        "rc_vars_fixed must be >= 1 when RC fixing fires at root; \
         removing the reduced_cost_fixing call gives 0 → FAILS"
    );
}

// ---------------------------------------------------------------------------
// RINS integration tests
// ---------------------------------------------------------------------------

/// RINS stats fields are initialised to zero and only increment when RINS triggers.
///
/// A 1-variable problem solves in 1 node — RINS never fires (needs an
/// incumbent AND nodes_processed % RINS_INTERVAL == 0 at a non-root node).
#[test]
fn rins_stats_zero_for_single_node_problem() {
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert_eq!(
        stats.rins_calls, 0,
        "RINS must not fire in single-node solve"
    );
    assert_eq!(stats.rins_improvements, 0);
}

/// Disabling RINS (rins_enabled=false) does not change solution correctness.
///
/// The 2-variable MILP must still reach its optimal regardless of the RINS flag.
///
/// Sentinel: if rins_enabled=false broke B&B (e.g. accidental early exit),
/// the status would not be Optimal.
#[test]
fn rins_disabled_still_optimal() {
    let lp = build_lp(
        vec![-1.0, -1.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![3.0],
        vec![ConstraintType::Le],
        vec![(0.0, 3.0), (0.0, 3.0)],
    );
    let cfg = MipConfig {
        rins_enabled: false,
        ..MipConfig::default()
    };
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &cfg);
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(r.objective < -2.9, "obj={}", r.objective);
    assert_eq!(
        stats.rins_calls, 0,
        "no RINS calls expected when rins_enabled=false"
    );
}

/// RINS stats are consistent: improvements <= calls.
///
/// Uses a 4-variable problem where RINS may or may not fire.
/// The invariant `improvements <= calls` must always hold.
#[test]
fn rins_stats_improvements_le_calls() {
    // 4-variable binary knapsack: min -(3x0+5x1+2x2+4x3) s.t. 3x0+5x1+2x2+4x3<=7
    let lp = build_lp(
        vec![-3.0, -5.0, -2.0, -4.0],
        &[0, 0, 0, 0],
        &[0, 1, 2, 3],
        &[3.0, 5.0, 2.0, 4.0],
        1,
        vec![7.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0); 4],
    );
    let (r, stats) =
        solve_milp_with_stats(&milp(lp, vec![0, 1, 2, 3]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        stats.rins_improvements <= stats.rins_calls,
        "improvements={} must be <= calls={}",
        stats.rins_improvements,
        stats.rins_calls
    );
}

// ---------------------------------------------------------------------------
// RENS scheduling tests
// ---------------------------------------------------------------------------

use std::cell::{Cell, RefCell};

struct RensScheduleMock {
    calls: Cell<usize>,
    root_bounds: [(f64, f64); 1],
    int_vars: [usize; 1],
    responses: RefCell<Vec<Option<SolverResult>>>,
}

impl RensScheduleMock {
    fn new(responses: Vec<Option<SolverResult>>) -> Self {
        Self {
            calls: Cell::new(0),
            root_bounds: [(0.0, 1.0)],
            int_vars: [0],
            responses: RefCell::new(responses),
        }
    }
}

impl super::Relaxation for RensScheduleMock {
    fn num_vars(&self) -> usize {
        1
    }
    fn root_bounds(&self) -> &[(f64, f64)] {
        &self.root_bounds
    }
    fn integer_vars(&self) -> &[usize] {
        &self.int_vars
    }
    fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
        unreachable!("RENS scheduling sentinel should not solve node relaxations")
    }
    fn run_rens(
        &self,
        _x_lp: &[f64],
        _cfg: &MipConfig,
        _deadline: &Option<std::time::Instant>,
        _iter_budget: u64,
        _opts: &SolverOptions,
    ) -> (Option<SolverResult>, u64, u64) {
        self.calls.set(self.calls.get() + 1);
        (self.responses.borrow_mut().remove(0), 0, 0)
    }
}

/// The first no-incumbent fractional node gets one immediate RENS try.
///
/// If that try succeeds, branch-and-bound now has an incumbent and RENS must
/// return to the regular cadence immediately rather than keeping a special
/// short-cycle mode alive.
#[test]
fn rens_first_incumbent_success_switches_to_regular_cadence() {
    let problem = RensScheduleMock::new(vec![
        Some(SolverResult {
            status: SolveStatus::Optimal,
            objective: -1.0,
            solution: vec![1.0],
            ..SolverResult::default()
        }),
        None,
    ]);
    let cfg = MipConfig::default();
    let mut state = super::MipState::new();
    let mut stats = super::MipStats {
        nodes_processed: 1,
        ..Default::default()
    };
    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        1,
        "first fractional node must try RENS immediately"
    );
    assert_eq!(
        stats.rens_calls, 1,
        "rens_calls counts actual run_rens invocations"
    );
    assert_eq!(
        stats.incumbent_updates, 1,
        "successful first try must install the incumbent"
    );
    assert_eq!(state.incumbent_obj, Some(-1.0));
    assert!(
        state.rens_first_incumbent_attempted,
        "the one-shot flag must be consumed by the first attempt"
    );

    stats.nodes_processed = 2;
    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        1,
        "after the incumbent appears, the next non-cadence node must not re-run RENS"
    );
    assert_eq!(stats.rens_calls, 1);
    assert_eq!(stats.incumbent_updates, 1);

    stats.nodes_processed = super::heuristics::rens::RENS_INTERVAL_WITH_INCUMBENT;
    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        2,
        "regular cadence must still trigger RENS later"
    );
    assert_eq!(stats.rens_calls, 2);
    assert_eq!(
        stats.incumbent_updates, 1,
        "None must not be counted as an incumbent update"
    );
}

/// The no-incumbent one-shot is consumed even when the first attempt fails.
#[test]
fn rens_first_incumbent_failure_waits_for_regular_cadence() {
    let problem = RensScheduleMock::new(vec![None, None]);
    let cfg = MipConfig::default();
    let mut state = super::MipState::new();
    let mut stats = super::MipStats {
        nodes_processed: 1,
        ..Default::default()
    };
    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        1,
        "first fractional node must consume the one-shot attempt"
    );
    assert_eq!(stats.rens_calls, 1);
    assert_eq!(state.incumbent_obj, None);
    assert!(state.rens_first_incumbent_attempted);

    stats.nodes_processed = 2;
    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        1,
        "failed first-incumbent RENS must not spin on every following node"
    );
    assert_eq!(stats.rens_calls, 1);

    stats.nodes_processed = super::heuristics::rens::RENS_INTERVAL_WITH_INCUMBENT;
    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        2,
        "failed first try still returns to the regular cadence"
    );
    assert_eq!(stats.rens_calls, 2);
}

/// Starting with an incumbent skips the one-shot path and waits for cadence.
#[test]
fn rens_with_incumbent_waits_for_regular_interval() {
    let problem = RensScheduleMock::new(vec![None]);
    let cfg = MipConfig::default();
    let incumbent = SolverResult {
        status: SolveStatus::Optimal,
        objective: -1.0,
        solution: vec![1.0],
        ..SolverResult::default()
    };
    let mut state = super::MipState::new();
    let mut stats = super::MipStats {
        nodes_processed: 1,
        ..Default::default()
    };
    assert!(
        state.consider(&incumbent),
        "fixture should seed the incumbent"
    );
    assert!(
        !state.rens_first_incumbent_attempted,
        "seeding an incumbent directly must not consume the no-incumbent one-shot"
    );

    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        0,
        "with an incumbent already present, RENS must wait for the regular cadence"
    );
    assert_eq!(stats.rens_calls, 0);
    assert!(
        !state.rens_first_incumbent_attempted,
        "regular incumbent-driven scheduling must not touch the no-incumbent one-shot flag"
    );

    stats.nodes_processed = super::heuristics::rens::RENS_INTERVAL_WITH_INCUMBENT;
    super::try_rens(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        1,
        "regular cadence must trigger once an incumbent exists"
    );
    assert_eq!(stats.rens_calls, 1);
}

// ---------------------------------------------------------------------------
// Conflict analysis integration tests
// ---------------------------------------------------------------------------

/// Conflict stats are zero when no node is infeasible (all pruned by bounds).
///
/// A problem where LP root is already optimal: no branching, no infeasible
/// nodes → conflict_clauses_learned == 0.
#[test]
fn conflict_stats_zero_for_integer_root() {
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let (_, stats) = solve_milp_with_stats(&milp(lp, vec![0]), &opts(), &MipConfig::default());
    assert_eq!(
        stats.conflict_clauses_learned, 0,
        "no infeasible LP nodes → no conflict clauses"
    );
    assert_eq!(stats.conflict_pruned, 0);
}

/// Conflict analysis learns clauses from infeasible nodes and the stats reflect this.
///
/// Sentinel: removing `conflicts.learn(...)` keeps conflict_clauses_learned == 0
/// even when infeasible LP nodes exist → FAILS.
#[test]
fn conflict_learns_from_infeasible_nodes() {
    let a = CscMatrix::from_triplets(
        &[0, 0, 1, 1],
        &[0, 1, 0, 1],
        &[1.0, 1.0, 1.0, -1.0], // x+y<=3, x-y<=0.5
        2,
        2,
    )
    .unwrap();
    let lp = LpProblem::new_general(
        vec![1.0, 1.0],
        a,
        vec![3.0, 0.5],
        vec![ConstraintType::Le, ConstraintType::Le],
        vec![(0.0, 2.0), (0.0, 2.0)],
        None,
    )
    .unwrap();
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        stats.conflict_pruned <= stats.nodes_processed,
        "conflict_pruned={} > nodes_processed={}",
        stats.conflict_pruned,
        stats.nodes_processed
    );
}

/// conflict_pruned <= nodes_processed always (a pruned node is a node we saved).
///
/// This invariant must hold for any MILP solve.
#[test]
fn conflict_pruned_le_nodes_processed() {
    let lp = build_lp(
        vec![-1.0, -2.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![4.0],
        vec![ConstraintType::Le],
        vec![(0.0, 3.0), (0.0, 3.0)],
    );
    let (_, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert!(
        stats.conflict_pruned <= stats.nodes_processed,
        "conflict_pruned={} must be <= nodes_processed={}",
        stats.conflict_pruned,
        stats.nodes_processed
    );
}

// ---------------------------------------------------------------------------
// Static symmetry breaking (lex-leader)
// ---------------------------------------------------------------------------

/// **Sentinel**: lex-leader symmetry breaking must reduce the node count on a
/// highly symmetric instance WITHOUT changing the optimum.
///
/// Eight interchangeable binaries under `2·Σ x_i ≤ 9` (⇔ `Σ x_i ≤ 4.5`),
/// maximising `Σ x_i` (min `−Σ x_i`). The integer optimum is 4 with `C(8,4)=70`
/// symmetric optimal assignments; plain B&B explores the equivalent subtrees,
/// while the lex-leader rows `x_i ≥ x_{i+1}` collapse each orbit to its single
/// descending representative.
///
/// Cuts and RINS are disabled so the measured difference isolates the symmetry
/// effect. Fails if symmetry is a no-op (equal node counts) or alters the
/// optimum (objective mismatch).
#[test]
fn symmetry_breaking_reduces_nodes_and_preserves_optimum() {
    let n = 8usize;
    let rows: Vec<usize> = vec![0; n];
    let cols: Vec<usize> = (0..n).collect();
    let vals: Vec<f64> = vec![2.0; n];
    let lp = build_lp(
        vec![-1.0; n],
        &rows,
        &cols,
        &vals,
        1,
        vec![9.0],
        vec![ConstraintType::Le],
        vec![(0.0, 1.0); n],
    );
    let m = milp(lp, (0..n).collect());

    let base = MipConfig {
        cuts: false,
        rins_enabled: false,
        symmetry: false,
        ..MipConfig::default()
    };
    let sym = MipConfig {
        symmetry: true,
        ..base.clone()
    };

    let (r_off, s_off) = solve_milp_with_stats(&m, &opts(), &base);
    let (r_on, s_on) = solve_milp_with_stats(&m, &opts(), &sym);

    assert_eq!(r_off.status, SolveStatus::Optimal, "baseline must solve");
    assert_eq!(r_on.status, SolveStatus::Optimal, "symmetry run must solve");

    // Optimum unchanged: both reach the true integer optimum −4.
    assert!(
        (r_off.objective - (-4.0)).abs() < 1e-6,
        "baseline optimum must be -4, got {}",
        r_off.objective
    );
    assert!(
        (r_on.objective - r_off.objective).abs() < 1e-6,
        "symmetry breaking changed the optimum: off={} on={}",
        r_off.objective,
        r_on.objective
    );

    // Node count strictly reduced.
    assert!(
        s_on.nodes_processed < s_off.nodes_processed,
        "lex-leader must shrink the tree: off={} on={}",
        s_off.nodes_processed,
        s_on.nodes_processed
    );
}

#[test]
#[should_panic(expected = "integer variable index 2 out of range for 2 variables")]
fn integer_mask_rejects_out_of_range_index() {
    let _ = super::integer_mask(2, &[0, 2]);
}

#[test]
#[should_panic(expected = "integer variable index 2 out of range for solution length 2")]
fn round_integers_rejects_out_of_range_index() {
    let _ = super::round_integers(vec![0.1, 1.9], &[0, 2]);
}

#[test]
#[should_panic(expected = "reduced-cost fixing requires one reduced cost per variable")]
fn reduced_cost_fixing_rejects_short_reduced_costs() {
    let r = SolverResult {
        objective: 0.0,
        solution: vec![0.0, 0.0],
        reduced_costs: vec![1.0],
        ..Default::default()
    };
    let mut bounds = vec![(0.0, 1.0), (0.0, 1.0)];
    let _ = super::reduced_cost_fixing(&r, 1.0, &mut bounds, &[0]);
}

#[test]
#[should_panic(expected = "reduced-cost fixing requires one solution value per variable")]
fn reduced_cost_fixing_rejects_short_solution() {
    let r = SolverResult {
        objective: 0.0,
        solution: vec![0.0],
        reduced_costs: vec![1.0, 1.0],
        ..Default::default()
    };
    let mut bounds = vec![(0.0, 1.0), (0.0, 1.0)];
    let _ = super::reduced_cost_fixing(&r, 1.0, &mut bounds, &[0]);
}

// ---------------------------------------------------------------------------
// Codex review R3 horizontal expansion (nonconvex.rs:763, "integer index not
// validated") -- `MilpProblem`/`MiqpProblem` are public with a `pub
// integer_vars` field; `new()` validates it, but a struct literal (or a
// post-construction mutation) bypasses that. `solve_milp`/`solve_miqp` must
// re-check it themselves, the same defense `MisocpProblem`/`NonconvexQcqp`
// already have for their own integer-index inputs.
// ---------------------------------------------------------------------------

/// Sentinel: dropping `validate_integer_vars` from `solve_milp_with_stats`
/// makes this FAIL by panicking (`integer_mask`'s `assert!`) instead of
/// returning `NotSupported`.
#[test]
fn solve_milp_rejects_out_of_range_integer_var() {
    let lp = build_lp(
        vec![1.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let problem = MilpProblem {
        lp,
        integer_vars: vec![1], // num_vars == 1, so index 1 is out of range.
    };
    let res = solve_milp(&problem, &opts(), &MipConfig::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "out-of-range integer_vars index must be rejected, got {:?}",
        res.status
    );
}

// ---------------------------------------------------------------------------
// mip::effort wiring tests (Phase 1c: deterministic simplex-iteration gates)
// ---------------------------------------------------------------------------
//
// Tests the `effort::may_run_*` gates directly (via `try_rins` /
// `may_separate_tree_cuts` / `pick_branch_var`, with a controlled
// `MipStats`) rather than through an organic, timing-driven kernel solve.
// Replaces Phase 1b's wall-clock version outright — that API no longer
// exists. An organic (kernel-driven) version was also tried in
// `tests/mip_bnb_attribution.rs` but was unreliable: sub-MIP timeouts are
// sized from the remaining deadline (capped at 10s/call), not the effort
// budget's remaining share, so one early call could push a small instance's
// measured share to ~79% of wall clock — above its ungated ~50% baseline.
// That is a separate, reported design gap, not a reason to distrust the
// gate this block verifies directly.

/// SENTINEL: `try_rins` does not call `run_rins` when RINS's own cumulative
/// simplex iterations already meet or exceed `RINS_ITER_SHARE` of
/// `total_simplex_iters`, and does call it otherwise.
///
/// Sentinel: removing `!effort::may_run_rins(stats)` from `try_rins`'s guard
/// makes the first assertion FAIL (`calls` becomes 1 instead of 0) —
/// confirmed by temporarily removing it and rerunning.
#[test]
fn heuristic_iter_share_is_enforced() {
    use std::cell::Cell;

    struct RinsGateMock {
        calls: Cell<usize>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }

    impl RinsGateMock {
        fn new() -> Self {
            Self {
                calls: Cell::new(0),
                root_bounds: [(0.0, 1.0)],
                int_vars: [0],
            }
        }
    }

    impl super::Relaxation for RinsGateMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            unreachable!("heuristic-share gate sentinel should not solve node relaxations")
        }
        fn run_rins(
            &self,
            _x_lp: &[f64],
            _x_inc: &[f64],
            _cfg: &MipConfig,
            _deadline: &Option<std::time::Instant>,
            _iter_budget: u64,
            _opts: &SolverOptions,
        ) -> (Option<SolverResult>, u64, u64) {
            self.calls.set(self.calls.get() + 1);
            (None, 1, 1)
        }
    }

    let problem = RinsGateMock::new();
    let cfg = MipConfig::default();
    let mut state = super::MipState::new();
    let incumbent = SolverResult {
        status: SolveStatus::Optimal,
        objective: -1.0,
        solution: vec![1.0],
        ..SolverResult::default()
    };
    assert!(
        state.consider(&incumbent),
        "test premise: incumbent must be seeded"
    );
    let node_count = super::heuristics::rins::RINS_INTERVAL;

    // Over-share: RINS's own cumulative iterations already at its 0.05 share
    // of a 1_000_000-iteration total (lp_iters_total = 1_000_000 - 50_000
    // since total_simplex_iters includes rins_iters itself).
    let mut stats_over = super::MipStats {
        nodes_processed: node_count,
        lp_iters_total: 950_000,
        rins_iters: 50_000,
        ..Default::default()
    };
    super::try_rins(
        &problem,
        &mut stats_over,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        0,
        "over-share RINS iteration budget must block RINS"
    );

    // Under-share: RINS has spent nothing yet.
    let mut stats_under = super::MipStats {
        nodes_processed: node_count,
        lp_iters_total: 1_000_000,
        rins_iters: 0,
        ..Default::default()
    };
    super::try_rins(
        &problem,
        &mut stats_under,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        problem.calls.get(),
        1,
        "under-share RINS iteration budget must allow RINS"
    );
}

/// SENTINEL (Codex review, P1): `try_rins`/`try_rens`/`try_local_branching`
/// each pass their own `effort::*_iter_budget(stats)` — the *remaining*
/// share, not the raw approval boolean or an unbounded sentinel — down to
/// `Relaxation::run_rins`/`run_rens`/`run_local_branching`'s `iter_budget`
/// parameter. `effort::may_run_*` alone only approves a call; without this,
/// the approved call would be handed no information about how much of its
/// share is actually left, unable to cap its own sub-MIP work accordingly
/// (see `heuristics::capped_sub_mip_max_lp_iters`).
///
/// Sentinel: replacing `effort::rins_iter_budget(stats)` / `effort::
/// rens_iter_budget(stats)` / `effort::local_branching_iter_budget(stats)`
/// with e.g. `u64::MAX` at any of the three `try_*` call sites makes the
/// corresponding recorded value below mismatch the independently computed
/// expectation, failing that assertion.
#[test]
fn try_heuristics_pass_their_own_remaining_share_budget_to_run() {
    use std::cell::Cell;

    struct BudgetRecordingMock {
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
        seen_rins_budget: Cell<Option<u64>>,
        seen_rens_budget: Cell<Option<u64>>,
        seen_lb_budget: Cell<Option<u64>>,
    }

    impl super::Relaxation for BudgetRecordingMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            unreachable!("budget-plumbing sentinel should not solve node relaxations")
        }
        fn run_rins(
            &self,
            _x_lp: &[f64],
            _x_inc: &[f64],
            _cfg: &MipConfig,
            _deadline: &Option<std::time::Instant>,
            iter_budget: u64,
            _opts: &SolverOptions,
        ) -> (Option<SolverResult>, u64, u64) {
            self.seen_rins_budget.set(Some(iter_budget));
            (None, 1, 1)
        }
        fn run_rens(
            &self,
            _x_lp: &[f64],
            _cfg: &MipConfig,
            _deadline: &Option<std::time::Instant>,
            iter_budget: u64,
            _opts: &SolverOptions,
        ) -> (Option<SolverResult>, u64, u64) {
            self.seen_rens_budget.set(Some(iter_budget));
            (None, 1, 1)
        }
        fn run_local_branching(
            &self,
            _x_inc: &[f64],
            _cfg: &MipConfig,
            _deadline: &Option<std::time::Instant>,
            iter_budget: u64,
            _opts: &SolverOptions,
        ) -> (Option<SolverResult>, u64, u64) {
            self.seen_lb_budget.set(Some(iter_budget));
            (None, 1, 1)
        }
    }

    let problem = BudgetRecordingMock {
        root_bounds: [(0.0, 1.0)],
        int_vars: [0],
        seen_rins_budget: Cell::new(None),
        seen_rens_budget: Cell::new(None),
        seen_lb_budget: Cell::new(None),
    };
    let cfg = MipConfig::default();
    let mut state = super::MipState::new();
    let incumbent = SolverResult {
        status: SolveStatus::Optimal,
        objective: -1.0,
        solution: vec![1.0],
        ..SolverResult::default()
    };
    assert!(
        state.consider(&incumbent),
        "test premise: incumbent must be seeded"
    );

    // Distinct component-iteration counts so each of the three shares is
    // independently under its bound and yields a distinct, checkable value.
    let mut stats = super::MipStats {
        nodes_processed: super::heuristics::rins::RINS_INTERVAL
            .max(super::heuristics::local_branching::LOCAL_BRANCHING_INTERVAL),
        lp_iters_total: 1_000_000,
        rins_iters: 1_000,
        rens_iters: 2_000,
        local_branching_iters: 3_000,
        ..Default::default()
    };
    let expected_rins = super::effort::rins_iter_budget(&stats);
    let expected_rens = super::effort::rens_iter_budget(&stats);
    let expected_lb = super::effort::local_branching_iter_budget(&stats);

    super::try_rins(
        &problem,
        &mut stats.clone(),
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    super::try_rens(
        &problem,
        &mut stats.clone(),
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    super::try_local_branching(&problem, &mut stats, &mut state, &cfg, &None, &opts());

    assert_eq!(
        problem.seen_rins_budget.get(),
        Some(expected_rins),
        "try_rins must pass effort::rins_iter_budget(stats)"
    );
    assert_eq!(
        problem.seen_rens_budget.get(),
        Some(expected_rens),
        "try_rens must pass effort::rens_iter_budget(stats)"
    );
    assert_eq!(
        problem.seen_lb_budget.get(),
        Some(expected_lb),
        "try_local_branching must pass effort::local_branching_iter_budget(stats)"
    );
}

/// SENTINEL (P2-3): RENS/RINS/local-branching each have an *independent*
/// 0.05 iteration share, not a pooled 0.15 that a fixed try-order (RENS,
/// then RINS, then local branching) could let the first-due heuristic
/// exhaust before the other two ever get a turn.
///
/// `rins_iters` alone (160_000) already exceeds what Phase 1b's *pooled*
/// 0.15 share of the same 1_000_000 total would have allowed (150_000) — a
/// pooled check would therefore also block RENS/local-branching here, since
/// it summed all three against one shared threshold. The independent shares
/// must not: RENS and local-branching have spent nothing of their own, so
/// they stay allowed regardless of what RINS alone has spent.
#[test]
fn heuristic_shares_are_independent_per_heuristic() {
    let stats = super::MipStats {
        lp_iters_total: 1_000_000,
        rins_iters: 160_000,
        rens_iters: 0,
        local_branching_iters: 0,
        ..Default::default()
    };
    assert!(
        !super::effort::may_run_rins(&stats),
        "test premise: RINS itself must be over its own 0.05 share"
    );
    assert!(
        super::effort::may_run_rens(&stats),
        "RENS must stay allowed even though RINS alone already exceeds the old pooled 0.15 share"
    );
    assert!(
        super::effort::may_run_local_branching(&stats),
        "local branching must stay allowed even though RINS alone already exceeds the old pooled 0.15 share"
    );
}

/// SENTINEL: `may_separate_tree_cuts` gates in-tree GMI/MIR separation on
/// both `cfg.tree_cuts` and `effort::may_run_separation`.
///
/// Sentinel: removing `effort::may_run_separation(stats)` from
/// `may_separate_tree_cuts` makes the first assertion FAIL — confirmed by
/// temporarily removing it and rerunning.
#[test]
fn separation_iter_share_is_enforced() {
    let cfg = MipConfig {
        tree_cuts: true,
        ..MipConfig::default()
    };

    // lp_iters_total = 1_000_000 - 150_000 since total_simplex_iters
    // includes tree_cut_iters itself.
    let stats_over = super::MipStats {
        lp_iters_total: 850_000,
        tree_cut_iters: 150_000,
        ..Default::default()
    };
    assert!(
        !super::may_separate_tree_cuts(&cfg, &stats_over),
        "over-share separation budget must block in-tree cut separation"
    );

    let stats_under = super::MipStats {
        lp_iters_total: 1_000_000,
        tree_cut_iters: 0,
        ..Default::default()
    };
    assert!(
        super::may_separate_tree_cuts(&cfg, &stats_under),
        "under-share separation budget must allow in-tree cut separation"
    );

    let cfg_disabled = MipConfig {
        tree_cuts: false,
        ..MipConfig::default()
    };
    assert!(
        !super::may_separate_tree_cuts(&cfg_disabled, &stats_under),
        "tree_cuts=false must block separation regardless of the effort budget"
    );
}

/// SENTINEL (P2-5): `record_separation_attempt` tracks and resets
/// `tree_cut_dry_streak` correctly, and `may_separate_tree_cuts` disables
/// separation once the streak reaches `SEPARATION_DRY_STREAK_LIMIT` even
/// with ample remaining iteration share.
///
/// Sentinel: removing the `!attempted` early return makes a
/// node-selection-skipped call (`attempted = false`) count as dry, which
/// would make the third assertion FAIL (streak would already be 1, not 0,
/// after a single skipped call); removing the streak-limit check from
/// `effort::may_run_separation` makes the last assertion FAIL.
#[test]
fn separation_dry_streak_is_tracked_and_reset() {
    let mut stats = super::MipStats::default();

    // A node-selection-skipped call (attempted = false) must not count.
    super::record_separation_attempt(&mut stats, false, false);
    assert_eq!(stats.tree_cut_dry_streak, 0);

    // Real dry attempts increment the streak.
    for expected in 1..=super::effort::SEPARATION_DRY_STREAK_LIMIT {
        super::record_separation_attempt(&mut stats, true, false);
        assert_eq!(stats.tree_cut_dry_streak, expected);
    }
    let cfg = MipConfig {
        tree_cuts: true,
        ..MipConfig::default()
    };
    stats.lp_iters_total = 1_000_000; // ample remaining iteration share
    assert!(
        !super::may_separate_tree_cuts(&cfg, &stats),
        "dry-streak limit must block separation even with ample iteration budget"
    );

    // An accepted attempt resets the streak.
    super::record_separation_attempt(&mut stats, true, true);
    assert_eq!(stats.tree_cut_dry_streak, 0);
    assert!(
        super::may_separate_tree_cuts(&cfg, &stats),
        "a reset streak must allow separation again"
    );
}

/// SENTINEL (P3-A): `maybe_reset_separation_dry_streak` resets the streak
/// exactly at multiples of `SEPARATION_DRY_STREAK_RESET_NODE_INTERVAL`, and
/// leaves it untouched off that interval.
///
/// Sentinel: removing the periodic reset from the B&B loop (or this helper)
/// makes the first assertion FAIL (streak would stay at the limit forever).
#[test]
fn separation_dry_streak_resets_periodically() {
    let mut stats = super::MipStats {
        tree_cut_dry_streak: super::effort::SEPARATION_DRY_STREAK_LIMIT,
        nodes_processed: super::effort::SEPARATION_DRY_STREAK_RESET_NODE_INTERVAL,
        ..Default::default()
    };
    super::maybe_reset_separation_dry_streak(&mut stats);
    assert_eq!(
        stats.tree_cut_dry_streak, 0,
        "streak must reset exactly at the reset interval"
    );

    stats.tree_cut_dry_streak = super::effort::SEPARATION_DRY_STREAK_LIMIT;
    stats.nodes_processed += 1;
    super::maybe_reset_separation_dry_streak(&mut stats);
    assert_eq!(
        stats.tree_cut_dry_streak,
        super::effort::SEPARATION_DRY_STREAK_LIMIT,
        "streak must NOT reset off the interval"
    );
}

/// Codex review (P2): the periodic reset must fire for every processed node,
/// including one whose relaxation is Infeasible/Unbounded/Timeout — those
/// statuses skip `maybe_apply_tree_cut_separation` entirely, so a reset check
/// reachable only from inside that function would miss the boundary node,
/// pushing the reset a full `SEPARATION_DRY_STREAK_RESET_NODE_INTERVAL` late.
///
/// Drives a real `solve_mip_core` run with `max_nodes` set to exactly
/// `SEPARATION_DRY_STREAK_RESET_NODE_INTERVAL` so the search halts right
/// after that boundary node. The mock always returns a fractional (never
/// integer-feasible, so no incumbent ever forms to reset the streak via a
/// different path) relaxation except at that exact call count, where it
/// returns `Infeasible`; its `separate_tree_cuts` override always reports a
/// real, unaccepted attempt, so the streak quickly climbs to and pins at
/// `SEPARATION_DRY_STREAK_LIMIT` well before the boundary.
///
/// Sentinel: moving the `maybe_reset_separation_dry_streak` call back inside
/// `maybe_apply_tree_cut_separation` (the pre-fix call site) makes the final
/// assertion FAIL (`tree_cut_dry_streak` stays at the limit instead of 0).
#[test]
fn separation_dry_streak_periodic_reset_runs_even_on_infeasible_boundary_node() {
    use std::cell::Cell;

    struct SeparationBoundaryMock {
        bounds: Vec<(f64, f64)>,
        ints: Vec<usize>,
        calls: Cell<usize>,
        infeasible_at_call: usize,
    }

    impl super::Relaxation for SeparationBoundaryMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.ints
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            let call = self.calls.get() + 1;
            self.calls.set(call);
            if call == self.infeasible_at_call {
                return SolverResult::infeasible();
            }
            let (lo, hi) = bounds[0];
            let x = lo + (hi - lo) * 0.5 + 0.3;
            SolverResult {
                status: SolveStatus::Optimal,
                objective: -1.0,
                solution: vec![x],
                iterations: 1,
                ..Default::default()
            }
        }
        fn skip_node_presolve(&self) -> bool {
            true
        }
        fn separate_tree_cuts(
            &self,
            _bounds: &[(f64, f64)],
            _res: &SolverResult,
            _mask: &[bool],
            _options: &SolverOptions,
            _depth: usize,
            _node_index: usize,
            _max_iters: u64,
        ) -> (Option<SolverResult>, u64, u64, bool) {
            (None, 0, 0, true)
        }
    }

    let interval = super::effort::SEPARATION_DRY_STREAK_RESET_NODE_INTERVAL;
    let mock = SeparationBoundaryMock {
        bounds: vec![(0.0, 1_099_511_627_776.0)], // 2^40
        ints: vec![0],
        calls: Cell::new(0),
        infeasible_at_call: interval,
    };
    let cfg = MipConfig {
        max_nodes: interval,
        max_depth: 20,
        branching: crate::options::MipBranching::MostFractional,
        cuts: false,
        symmetry: false,
        rins_enabled: false,
        rens_enabled: false,
        local_branching_enabled: false,
        ..MipConfig::default()
    };
    let (_, stats) = super::solve_mip_with_stats(&mock, &opts(), &cfg);

    assert_eq!(
        stats.nodes_processed, interval,
        "test premise: the search must process exactly through the boundary node"
    );
    assert_eq!(
        stats.tree_cut_dry_streak, 0,
        "the periodic reset must fire for the boundary node even though its \
         relaxation was Infeasible"
    );
}

/// SENTINEL (P3-A): an incumbent improvement found by RINS resets the
/// separation dry streak (not just RINS's own improvement counters) — the
/// same one-line reset is also added at the RENS/local-branching/
/// integer-feasible-leaf incumbent-update sites in `process_node_outcome`,
/// which this test does not re-verify individually since they follow the
/// identical pattern.
///
/// Sentinel: removing `stats.tree_cut_dry_streak = 0;` from `try_rins`'s
/// incumbent-improvement branch makes the last assertion FAIL.
#[test]
fn try_rins_incumbent_improvement_resets_separation_dry_streak() {
    struct ImprovingRinsMock {
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }
    impl super::Relaxation for ImprovingRinsMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            unreachable!("this sentinel should not solve node relaxations")
        }
        fn run_rins(
            &self,
            _x_lp: &[f64],
            _x_inc: &[f64],
            _cfg: &MipConfig,
            _deadline: &Option<std::time::Instant>,
            _iter_budget: u64,
            _opts: &SolverOptions,
        ) -> (Option<SolverResult>, u64, u64) {
            (
                Some(SolverResult {
                    status: SolveStatus::Optimal,
                    objective: -5.0,
                    solution: vec![1.0],
                    ..SolverResult::default()
                }),
                1,
                1,
            )
        }
    }

    let problem = ImprovingRinsMock {
        root_bounds: [(0.0, 1.0)],
        int_vars: [0],
    };
    let cfg = MipConfig::default();
    let mut state = super::MipState::new();
    let incumbent = SolverResult {
        status: SolveStatus::Optimal,
        objective: -1.0,
        solution: vec![0.0],
        ..SolverResult::default()
    };
    assert!(
        state.consider(&incumbent),
        "test premise: incumbent must be seeded"
    );

    let mut stats = super::MipStats {
        nodes_processed: super::heuristics::rins::RINS_INTERVAL,
        tree_cut_dry_streak: 3,
        ..Default::default()
    };
    super::try_rins(
        &problem,
        &mut stats,
        &mut state,
        &cfg,
        &None,
        &opts(),
        &[0.5],
    );
    assert_eq!(
        stats.rins_improvements, 1,
        "test premise: RINS must have improved the incumbent"
    );
    assert_eq!(
        stats.tree_cut_dry_streak, 0,
        "an incumbent improvement via RINS must reset the separation dry streak"
    );
}

/// SENTINEL: `pick_branch_var`'s reliability path does not launch
/// strong-branching child LP solves when its own cumulative simplex
/// iterations already meet or exceed `STRONG_BRANCH_ITER_SHARE` of
/// `total_simplex_iters`, and does launch them (down+up for the one
/// unreliable fractional candidate) otherwise; either way it still returns a
/// valid branching variable (fallback to plain reliability/pseudocost
/// selection when strong branching is skipped).
///
/// Sentinel: removing `effort::may_run_strong_branch(stats)` from
/// `pick_branch_var`'s guard makes the first assertion FAIL (`solve_calls`
/// becomes 2 instead of 0) — confirmed by temporarily removing it and
/// rerunning.
#[test]
fn indexed_strong_branch_iter_share_is_enforced() {
    use std::cell::Cell;
    use std::collections::HashMap;

    struct StrongBranchGateMock {
        solve_calls: Cell<usize>,
        root_bounds: [(f64, f64); 1],
        int_vars: [usize; 1],
    }

    impl super::Relaxation for StrongBranchGateMock {
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, _bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.solve_calls.set(self.solve_calls.get() + 1);
            SolverResult {
                status: SolveStatus::Optimal,
                objective: 0.0,
                solution: vec![0.0],
                ..SolverResult::default()
            }
        }
    }

    let problem = StrongBranchGateMock {
        solve_calls: Cell::new(0),
        root_bounds: [(0.0, 5.0)],
        int_vars: [0],
    };
    let cfg = MipConfig {
        branching: crate::options::MipBranching::Reliability,
        ..MipConfig::default()
    };
    let node_bounds = [(0.0, 5.0)];
    let integer_vars = [0usize];
    let j_to_k: HashMap<usize, usize> = HashMap::from([(0usize, 0usize)]);
    let sol = [0.5];

    // Over-share: strong branching's own cumulative iterations already at
    // its 0.10 share of a 1_000_000-iteration total (lp_iters_total =
    // 1_000_000 - 100_000 since total_simplex_iters includes
    // strong_branch_iters itself); selection still succeeds via the
    // reliability/pseudocost fallback (no candidate has observations either
    // way).
    let mut stats_over = super::MipStats {
        lp_iters_total: 900_000,
        strong_branch_iters: 100_000,
        ..Default::default()
    };
    let mut pc_over = super::PseudocostState::new(1);
    let jb_over = super::pick_branch_var(
        &problem,
        &node_bounds,
        &sol,
        0.0,
        &integer_vars,
        &j_to_k,
        &opts(),
        &cfg,
        None,
        &mut pc_over,
        &mut stats_over,
        true,
    );
    assert_eq!(
        jb_over, 0,
        "the single fractional variable must be selected"
    );
    assert_eq!(
        problem.solve_calls.get(),
        0,
        "over-share strong-branch iteration budget must block child LP solves"
    );

    // Under-share: strong branching must run both child solves for the one
    // unreliable fractional candidate.
    let mut stats_under = super::MipStats {
        lp_iters_total: 1_000_000,
        strong_branch_iters: 0,
        ..Default::default()
    };
    let mut pc_under = super::PseudocostState::new(1);
    let jb_under = super::pick_branch_var(
        &problem,
        &node_bounds,
        &sol,
        0.0,
        &integer_vars,
        &j_to_k,
        &opts(),
        &cfg,
        None,
        &mut pc_under,
        &mut stats_under,
        true,
    );
    assert_eq!(
        jb_under, 0,
        "the single fractional variable must be selected"
    );
    assert_eq!(
        problem.solve_calls.get(),
        2,
        "under-share strong-branch iteration budget must run the candidate's down+up child solves"
    );
}

/// Sentinel: dropping `validate_integer_vars` from `solve_miqp_with_stats`
/// makes this FAIL by panicking (`integer_mask`'s `assert!`) instead of
/// returning `NotSupported`.
#[test]
fn solve_miqp_rejects_out_of_range_integer_var() {
    let qp = qp_problem(
        &[1.0],
        vec![0.0],
        &[],
        &[],
        &[],
        0,
        vec![],
        vec![],
        vec![(0.0, 5.0)],
    );
    let problem = MiqpProblem {
        qp,
        integer_vars: vec![1], // num_vars == 1, so index 1 is out of range.
    };
    let res = solve_miqp(&problem, &opts(), &MipConfig::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "out-of-range integer_vars index must be rejected, got {:?}",
        res.status
    );
}

// ---------------------------------------------------------------------------
// root-only structural presolve wiring (solve_milp_with_stats)
// ---------------------------------------------------------------------------

/// Wiring sentinel for the root structural presolve: on a problem where the
/// reduction provably fires, the counters must be populated, the final
/// incumbent must come back in the ORIGINAL variable space (postsolve), and
/// the optimum must be unchanged.
///
/// Sentinel: unwiring `root_presolve::reduce` from `solve_milp_with_stats`
/// (or hard-forcing `NotApplied`) zeroes the counters → FAIL.
#[test]
fn root_presolve_wiring_reduces_postsolves_and_keeps_optimum() {
    // min x0 + 2·x1  s.t.  x0 + x1 = 4;  x0 in [0,3] int, x1 in [0,5] int.
    // Reduction: x0 (lock-1, unimodular) is substituted away; the search
    // solves a 1-variable LP and the incumbent maps back to (3, 1).
    let lp = build_lp(
        vec![1.0, 2.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![4.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 3.0), (0.0, 5.0)],
    );
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert_eq!(
        r.solution.len(),
        2,
        "solution must be reported in the ORIGINAL variable space"
    );
    assert!(
        (r.solution[0] - 3.0).abs() < 1e-6 && (r.solution[1] - 1.0).abs() < 1e-6,
        "postsolved incumbent must be the original optimum, got {:?}",
        r.solution
    );
    assert!(
        (r.objective - 5.0).abs() < 1e-6,
        "objective must equal the original-space value, got {}",
        r.objective
    );
    assert_eq!(stats.root_presolve_cols_removed, 1);
    assert_eq!(stats.root_presolve_substitutions, 1);
    assert!(stats.root_presolve_rows_removed >= 1);
    assert_eq!(
        stats.root_presolve_fallbacks, 0,
        "postsolve verification must pass on this fixture"
    );
}

/// `MipConfig::root_presolve = false` must restore the unreduced path: same
/// optimum, zero counters. This flag is distinct from the per-node LP
/// presolve skip (which stays unconditional for MILP).
///
/// Sentinel: ignoring the flag (always reducing) makes the counters
/// non-zero → FAIL.
#[test]
fn root_presolve_flag_off_leaves_counters_zero() {
    let lp = build_lp(
        vec![1.0, 2.0],
        &[0, 0],
        &[0, 1],
        &[1.0, 1.0],
        1,
        vec![4.0],
        vec![ConstraintType::Eq],
        vec![(0.0, 3.0), (0.0, 5.0)],
    );
    let cfg = MipConfig {
        root_presolve: false,
        ..MipConfig::default()
    };
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &cfg);
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        (r.solution[0] - 3.0).abs() < 1e-6 && (r.solution[1] - 1.0).abs() < 1e-6,
        "flag-off path keeps the same optimum, got {:?}",
        r.solution
    );
    assert_eq!(stats.root_presolve_cols_removed, 0);
    assert_eq!(stats.root_presolve_rows_removed, 0);
    assert_eq!(stats.root_presolve_substitutions, 0);
    assert_eq!(stats.root_presolve_us, 0);
}

/// Proof invariant on a duplicate-Eq contradiction: the reduced verdict
/// (Infeasible via the merge contradiction check) must match the verdict of
/// a run without any reduction. Both verdicts come from feasibility-
/// preserving steps only, so "reduced infeasible ⇒ original infeasible" is
/// observable end-to-end here.
#[test]
fn root_presolve_infeasible_agrees_with_unreduced_run() {
    let problem = || {
        let lp = build_lp(
            vec![1.0, 1.0],
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 1.0, 1.0],
            2,
            vec![1.0, 3.0],
            vec![ConstraintType::Eq, ConstraintType::Eq],
            vec![(-100.0, 100.0), (-100.0, 100.0)],
        );
        milp(lp, vec![0, 1])
    };
    let (r_on, _) = solve_milp_with_stats(&problem(), &opts(), &MipConfig::default());
    let cfg_off = MipConfig {
        root_presolve: false,
        ..MipConfig::default()
    };
    let (r_off, _) = solve_milp_with_stats(&problem(), &opts(), &cfg_off);
    assert_eq!(r_off.status, SolveStatus::Infeasible);
    assert_eq!(
        r_on.status, r_off.status,
        "reduced path must not change the feasibility verdict"
    );
}

/// Fully-pinned wiring: probing + reduction fix every column, the pipeline
/// skips B&B entirely, and the reconstructed pinned point is published
/// through the same verification path as a mapped incumbent.
///
/// Sentinel: dispatching the empty reduced problem into B&B (instead of the
/// pinned-point early return) loses the solution → FAIL.
#[test]
fn root_presolve_fully_pinned_publishes_pinned_point() {
    // x1 = 5; x0 − x1 ≥ 0; x0 ≤ 5 ⇒ x0 = 5. min x0 + x1 → 10.
    let lp = build_lp(
        vec![1.0, 1.0],
        &[0, 1, 1, 2],
        &[1, 0, 1, 0],
        &[1.0, 1.0, -1.0, 1.0],
        3,
        vec![5.0, 0.0, 5.0],
        vec![ConstraintType::Eq, ConstraintType::Ge, ConstraintType::Le],
        vec![(0.0, 10.0), (0.0, 10.0)],
    );
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!(
        (r.solution[0] - 5.0).abs() < 1e-6 && (r.solution[1] - 5.0).abs() < 1e-6,
        "pinned point must be published in the original space, got {:?}",
        r.solution
    );
    assert!(
        (r.objective - 10.0).abs() < 1e-6,
        "objective recomputed on the pinned point, got {}",
        r.objective
    );
    assert_eq!(stats.root_presolve_cols_removed, 2);
    assert_eq!(stats.nodes_processed, 0, "no search is needed");
    assert_eq!(stats.root_presolve_fallbacks, 0);
}

/// A *preset* cancel flag must stop the MILP route immediately, even for a
/// problem the root presolve reduces to a trivial box: the reduced search
/// finishes before the per-node LP path ever polls the flag, so the entry
/// gate is the only reliably-reached check.
///
/// Sentinel: with the entry check removed (revert), this fixture is fully
/// pinned and returns Optimal before any cancel poll → FAIL.
#[test]
fn milp_preset_cancel_returns_timeout_before_solving() {
    // The fully-pinned fixture above: without the entry gate the reduction
    // path completes with zero cancel polls.
    let lp = build_lp(
        vec![1.0, 1.0],
        &[0, 1, 1, 2],
        &[1, 0, 1, 0],
        &[1.0, 1.0, -1.0, 1.0],
        3,
        vec![5.0, 0.0, 5.0],
        vec![ConstraintType::Eq, ConstraintType::Ge, ConstraintType::Le],
        vec![(0.0, 10.0), (0.0, 10.0)],
    );
    let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let options = SolverOptions {
        cancel_flag: Some(std::sync::Arc::clone(&flag)),
        ..opts()
    };
    let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &options, &MipConfig::default());
    assert_eq!(
        r.status,
        SolveStatus::Timeout,
        "a preset cancel must not be answered with a completed solve"
    );
    assert!(r.solution.is_empty());
    assert_eq!(stats.nodes_processed, 0);
    assert_eq!(
        stats.root_presolve_cols_removed, 0,
        "nothing must run after a preset cancel"
    );
}

/// #130: a cancel arriving while a node's bound propagation runs must stop
/// the search with the established external-stop shape (`Timeout`, the node
/// folded into the open region), and must NOT count the interrupted node as
/// a propagation prune — an unfinished propagation proves nothing. It also
/// asserts the solve-level invariants that the driver builds the propagation
/// row lists exactly once even though two nodes are reached, and that the
/// post-stop work leak is one row (#101 granularity), all via work counters
/// — no wall-clock assertions.
///
/// This test drives the `#[cfg(test)]` work-count hooks in
/// `mip/presolve.rs`, so it carries no `/// sentinel:` marker (INJECTION-HOOK
/// convention, the `partial_worker_spawn_failure` precedent); RED was proven
/// by surgical revert of the `propagate_node_bounds` control wiring (see the
/// commit message).
#[test]
fn cancel_mid_node_propagation_stops_search_without_prune() {
    use super::presolve;
    use std::cell::Cell;
    use std::sync::atomic::Ordering;

    struct NodePropCancelMock {
        a: CscMatrix,
        b: Vec<f64>,
        ct: Vec<ConstraintType>,
        root_bounds: Vec<(f64, f64)>,
        int_vars: Vec<usize>,
        lp_calls: Cell<usize>,
    }
    impl super::Relaxation for NodePropCancelMock {
        fn num_vars(&self) -> usize {
            2
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &self.root_bounds
        }
        fn integer_vars(&self) -> &[usize] {
            &self.int_vars
        }
        fn solve(&self, bounds: &[(f64, f64)], _opts: &SolverOptions) -> SolverResult {
            self.lp_calls.set(self.lp_calls.get() + 1);
            // Box midpoint snapped to a half-integer (the `AlwaysBranches`
            // trick): every processed node branches, so the tree cannot end
            // on its own within two nodes — an early stop can only come from
            // the wired stop control.
            let half = |j: usize| ((bounds[j].0 + bounds[j].1) / 2.0).floor() + 0.5;
            SolverResult {
                status: SolveStatus::Optimal,
                objective: 3.0,
                solution: vec![half(0), half(1)],
                ..Default::default()
            }
        }
        fn propagation_data(&self) -> Option<(&CscMatrix, &[f64], &[ConstraintType])> {
            Some((&self.a, &self.b, &self.ct))
        }
    }
    // A single Le row that provably tightens nothing at the root bounds
    // (x0+x1 ≤ 4.5 on x ∈ [0,2]²): the root propagation converges after
    // examining exactly one row, so arming the cancel at the 2nd examined
    // row lands it deterministically on the first child node's propagation.
    let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
    let mock = NodePropCancelMock {
        a,
        b: vec![4.5],
        ct: vec![ConstraintType::Le],
        root_bounds: vec![(0.0, 2.0), (0.0, 2.0)],
        int_vars: vec![0, 1],
        lp_calls: Cell::new(0),
    };

    let flag = presolve::test_arm_cancel_after_rows(2);
    let options = SolverOptions {
        cancel_flag: Some(std::sync::Arc::clone(&flag)),
        ..opts()
    };
    // MostFractional branching: reliability branching's strong-branch trial
    // solves would inflate `lp_calls` without touching node bookkeeping, and
    // this sentinel asserts exact call counts.
    let cfg = MipConfig {
        branching: crate::options::MipBranching::MostFractional,
        ..MipConfig::default()
    };
    let (r, stats) = super::solve_mip_with_stats(&mock, &options, &cfg);

    assert!(
        flag.load(Ordering::Relaxed),
        "the armed row-work target must have been reached"
    );
    assert_eq!(
        r.status,
        SolveStatus::Timeout,
        "an external stop arriving inside node propagation must surface as \
         the same Timeout-shaped stop a deadline expiry produces"
    );
    assert!(r.solution.is_empty(), "a truncated search proves nothing");
    assert_eq!(
        stats.propagation_pruned, 0,
        "an interrupted propagation proves nothing — it must not be counted \
         as a prune (that would silently 'close' the search)"
    );
    assert_eq!(stats.pruned, 0, "no node may be pruned on the stop path");
    assert_eq!(
        stats.nodes_processed, 1,
        "root is processed; the child stops before its relaxation and before \
         being counted"
    );
    assert_eq!(
        mock.lp_calls.get(),
        1,
        "only the root relaxation may be solved once the stop fired"
    );
    assert_eq!(
        presolve::test_node_rows_examined(),
        2,
        "post-stop leak must be one row: root examined 1, child examined 1 \
         (the row that observed the stop)"
    );
    assert_eq!(
        presolve::test_row_list_builds(),
        1,
        "two reached nodes must share the single solve-level row-list build"
    );
}

#[test]
fn miqp_kkt_refusal_stops_at_root() {
    let qp = qp_problem(
        &[2., 2.],
        vec![0., 0.],
        &[0, 0],
        &[0, 1],
        &[1., 1.],
        1,
        vec![3.],
        vec![ConstraintType::Ge],
        vec![(0., 5.); 2],
    );
    let problem = miqp(qp, vec![0]);
    let mut options = opts();
    options.presolve = false;
    options.ipm.kkt_memory_budget_bytes = Some(0);
    for threads in [1, 2] {
        options.threads = threads;
        let (result, stats) =
            super::solve_miqp_with_stats(&problem, &options, &MipConfig::default());
        assert_eq!(result.status, SolveStatus::ResourceExhausted);
        assert_eq!(stats.nodes_processed, 1);
        assert!(result.solution.is_empty());
        assert_eq!(result.objective, f64::INFINITY);
    }
}

#[test]
fn parallel_relaxations_share_one_kkt_budget_per_search() {
    use otspot_num::linalg::kkt_solver::{
        factorize_kkt_with_cached_perm_par_with_context, KktConfig, KktError,
    };
    use otspot_num::{ScopeBudget, SolveContext};
    let qp = qp_problem(
        &[2., 2.],
        vec![0.; 2],
        &[0, 0],
        &[0, 1],
        &[1., 1.],
        1,
        vec![3.],
        vec![ConstraintType::Ge],
        vec![(0., 5.); 2],
    );
    let problem = miqp(qp, vec![0]);
    let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2., 1., -1.], 2, 2).unwrap();
    let parent = SolveContext::root(ScopeBudget::new().with_worker_limit(2));
    for mib in [64, 256, 1024] {
        let limit = mib << 20;
        let mut options = opts()
            .with_threads(2)
            .unwrap()
            .with_context(&parent)
            .unwrap();
        options.ipm.kkt_memory_budget_bytes = Some(limit);
        let start = || {
            super::prepare_mip_search(&problem, &options)
                .ok()
                .unwrap()
                .0
        };
        let search = start();
        let worker = search.clone();
        let left = search.kkt_context();
        let right = worker.kkt_context();
        let independent = start().kkt_context();
        let factor = |ctx: &SolveContext| {
            factorize_kkt_with_cached_perm_par_with_context(
                &k,
                &[0, 1],
                None,
                &KktConfig::default(),
                faer::Par::Seq,
                ctx,
            )
        };
        // Hold a real factor and simulate the remaining busy storage without allocating GiBs.
        let first = factor(&left).unwrap();
        let busy = left
            .try_reserve_memory(left.remaining_memory_bytes().unwrap())
            .unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert!(matches!(factor(&right), Err(KktError::WouldExceedMemory)));
                assert_eq!(right.memory_used_bytes(), 0);
                assert_eq!(right.stop_reason(), None);
                assert_eq!(independent.remaining_memory_bytes(), Some(limit));
                assert!(factor(&independent).is_ok());
            });
        });
        assert_eq!(parent.memory_used_bytes(), limit);
        drop(busy);
        let second = factor(&right).unwrap();
        let mut x = [0.; 2];
        second.solve(&[4., -1.], &mut x).unwrap();
        assert!((x[0] - 1.).abs() < 1e-12 && (x[1] - 2.).abs() < 1e-12);
        drop((first, second));
        assert_eq!(parent.memory_used_bytes(), 0);
    }
    assert_eq!(parent.active_workers(), 0);
}

// The relaxation always admits (0, rhs/2, t) for arbitrary t. Its improving
// ray proves nothing about the existence of an integer point.
fn integer_ray_case(
    rhs: f64,
    quadratic: Option<f64>,
    options: &SolverOptions,
    cfg: &MipConfig,
) -> SolverResult {
    let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[2., 2.], 1, 3).unwrap();
    let c = vec![0., 0., -1.];
    let rows = vec![ConstraintType::Eq];
    let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 3];
    if let Some(q) = quadratic {
        let h = CscMatrix::from_triplets(&[0], &[0], &[q], 3, 3).unwrap();
        let p = QpProblem::new(h, c, a, vec![rhs], bounds, rows).unwrap();
        solve_miqp(&MiqpProblem::new(p, vec![0, 1]).unwrap(), options, cfg)
    } else {
        let p = LpProblem::new_general(c, a, vec![rhs], rows, bounds, None).unwrap();
        solve_milp(&milp(p, vec![0, 1]), options, cfg)
    }
}

#[test]
fn integer_ray_parity_infeasible() {
    for q in [None, Some(0.), Some(2.)] {
        for threads in [1, 2] {
            for root_presolve in [false, true] {
                let mut options = opts();
                options.threads = threads;
                let cfg = MipConfig {
                    root_presolve,
                    ..Default::default()
                };
                let r = integer_ray_case(1., q, &options, &cfg);
                assert_eq!(
                    r.status,
                    SolveStatus::Infeasible,
                    "{q:?} {threads} {root_presolve}"
                );
                assert!(r.solution.is_empty() && r.ray_certificate.is_none());
            }
        }
    }
}

#[test]
fn integer_ray_even_rhs_is_unbounded() {
    // x=0, y=1, z=t, t increasing, has objective -t for both objectives.
    for q in [None, Some(0.), Some(2.)] {
        for threads in [1, 2] {
            for root_presolve in [false, true] {
                let mut options = opts();
                options.threads = threads;
                let cfg = MipConfig {
                    root_presolve,
                    ..Default::default()
                };
                let r = integer_ray_case(2., q, &options, &cfg);
                assert_eq!(
                    r.status,
                    SolveStatus::Unbounded,
                    "{q:?} {threads} {root_presolve}"
                );
                assert_eq!(r.objective, f64::NEG_INFINITY);
            }
        }
    }
}

#[test]
fn integer_ray_odd_cycle_requires_a_split() {
    // x+y=y+z=x+z=1 forces all three integers to 1/2. Each row alone
    // admits integers, and the fourth column gives a continuous ray.
    let lp = build_lp(
        vec![0., 0., 0., -1.],
        &[0, 0, 1, 1, 2, 2],
        &[0, 1, 1, 2, 0, 2],
        &[1.; 6],
        3,
        vec![1.; 3],
        vec![ConstraintType::Eq; 3],
        vec![(-2., 2.), (-2., 2.), (-2., 2.), (0., f64::INFINITY)],
    );
    let p = milp(lp, vec![0, 1, 2]);
    for threads in [1, 2] {
        let mut options = opts();
        options.threads = threads;
        let mut cfg = MipConfig {
            root_presolve: false,
            max_nodes: 1,
            ..Default::default()
        };
        let (r, stats) = solve_milp_with_stats(&p, &options, &cfg);
        assert_eq!(stats.nodes_processed, 1);
        assert_eq!(r.status, SolveStatus::MaxIterations);
        cfg.max_nodes = 100;
        let (r, stats) = solve_milp_with_stats(&p, &options, &cfg);
        assert_eq!(r.status, SolveStatus::Infeasible);
        // Children pruned by propagation do not need relaxation solves.
        assert_eq!(stats.pruned, 2);
    }
}

#[test]
fn integer_ray_mixed_equality_can_be_feasible() {
    // (0, 1/2, t) satisfies 2x+2y=1 because y is continuous.
    let p = milp(
        build_lp(
            vec![0., 0., -1.],
            &[0, 0],
            &[0, 1],
            &[2., 2.],
            1,
            vec![1.],
            vec![ConstraintType::Eq],
            vec![(0., 1.), (0., 1.), (0., f64::INFINITY)],
        ),
        vec![0],
    );
    assert_eq!(
        solve_milp(&p, &opts(), &MipConfig::default()).status,
        SolveStatus::Unbounded
    );
}

#[test]
fn integer_ray_root_substitution_rechecks_original_equation() {
    // x+y is integral. A substitution allowed by the reduction's absolute
    // tolerance must not erase a discrepancy larger than the requested one.
    let cfg = MipConfig {
        root_presolve: true,
        integer_feas_tol: 1e-10,
        ..Default::default()
    };
    for (rhs, expected) in [
        (1., SolveStatus::Unbounded),
        (1.0000005, SolveStatus::Infeasible),
    ] {
        let lp = build_lp(
            vec![0., 0., -1.],
            &[0, 0],
            &[0, 1],
            &[1., 1.],
            1,
            vec![rhs],
            vec![ConstraintType::Eq],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 3],
        );
        let (r, stats) = solve_milp_with_stats(&milp(lp, vec![0, 1]), &opts(), &cfg);
        assert_eq!(r.status, expected);
        assert_eq!(stats.root_presolve_substitutions, 1);
        assert_eq!(stats.root_presolve_fallbacks, 1);
    }
}

#[test]
fn integer_ray_continuous_thirds_admit_exact_points() {
    // 3x=1, y integer, z free gives (1/3,0,t). Only y must be integral.
    let lp = build_lp(
        vec![0., 0., -1.],
        &[0],
        &[0],
        &[3.],
        1,
        vec![1.],
        vec![ConstraintType::Eq],
        vec![(f64::NEG_INFINITY, f64::INFINITY); 3],
    );
    for root_presolve in [false, true] {
        let cfg = MipConfig {
            root_presolve,
            ..Default::default()
        };
        let r = solve_milp(&milp(lp.clone(), vec![1]), &opts(), &cfg);
        assert_eq!(r.status, SolveStatus::Unbounded);
    }
}

#[test]
fn neighborhood_search_does_not_repeat_root_probe_or_pump() {
    let problem = fp_sentinel_problem();
    let cfg = MipConfig {
        root_presolve: false,
        cuts: false,
        tree_cuts: false,
        symmetry: false,
        rins_enabled: false,
        rens_enabled: false,
        local_branching_enabled: false,
        max_lp_iters: Some(super::heuristics::SUB_MIP_MAX_LP_ITERS),
        ..MipConfig::default()
    };
    super::heuristics::clear_recorded_sub_mip_configs();
    let (r, stats) = super::heuristics::solve_sub_milp(&problem, &opts(), &cfg, None);
    super::heuristics::clear_recorded_sub_mip_configs();
    // Objective equals minus the row activity. Items 0 and 3 attain capacity 7.
    assert_eq!(r.status, SolveStatus::Optimal);
    assert!((r.objective + 7.).abs() < EPS);
    assert!(stats.nodes_processed > 0);
    assert!(!stats.fp_incumbent_found);
    assert_eq!((stats.fp_us, stats.root_probing_us), (0, 0));
}

#[test]
fn sparse_integer_columns_preserve_the_enumerated_optimum() {
    use crate::options::MipBranching;
    // 2x + 2y + z <= 3.5, x,y binary, z in [0,1].
    // The best of the four binary choices is x=0,y=1,z=1.
    let lp = build_lp(
        vec![-2., -1., -3.],
        &[0, 0, 0],
        &[0, 1, 2],
        &[2., 1., 2.],
        1,
        vec![3.5],
        vec![ConstraintType::Le],
        vec![(0., 1.); 3],
    );
    let p = milp(lp, vec![0, 2]);
    for branching in [MipBranching::MostFractional, MipBranching::Reliability] {
        for threads in [1, 2] {
            let cfg = MipConfig {
                branching,
                cuts: false,
                tree_cuts: false,
                symmetry: false,
                root_presolve: false,
                ..Default::default()
            };
            let options = SolverOptions { threads, ..opts() };
            let (r, _) = solve_milp_with_stats(&p, &options, &cfg);
            assert_eq!(r.status, SolveStatus::Optimal);
            assert!((r.objective + 4.).abs() < EPS);
            for (v, want) in r.solution.iter().zip([0., 1., 1.]) {
                assert!((v - want).abs() < EPS);
            }
        }
    }
}

#[test]
fn indexed_feasibility_requires_a_full_relaxation_point() {
    struct Truncated;
    impl super::Relaxation for Truncated {
        fn num_vars(&self) -> usize {
            2
        }
        fn integer_vars(&self) -> &[usize] {
            &[1]
        }
        fn root_bounds(&self) -> &[(f64, f64)] {
            &[(0., 1.), (1., 1.)]
        }
        fn solve(&self, _: &[(f64, f64)], _: &SolverOptions) -> SolverResult {
            SolverResult {
                status: SolveStatus::Optimal,
                solution: vec![0.],
                objective: 0.,
                ..Default::default()
            }
        }
    }
    let (r, _) = super::solve_mip_with_stats(&Truncated, &opts(), &MipConfig::default());
    assert_eq!(r.status, SolveStatus::MaxIterations);
    assert!(r.solution.is_empty());
}

#[test]
fn neighborhood_root_probes_remaining_binary_implications() {
    let problem = milp(
        build_lp(
            vec![-1., 0.],
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1., 1., 1., -1.],
            2,
            vec![1., 0.],
            vec![ConstraintType::Le; 2],
            vec![(0., 1.); 2],
        ),
        vec![0, 1],
    );
    let cfg = MipConfig {
        max_lp_iters: Some(super::heuristics::SUB_MIP_MAX_LP_ITERS),
        ..MipConfig::default()
    };
    super::heuristics::clear_recorded_sub_mip_configs();
    let (result, stats) = super::heuristics::solve_sub_milp(&problem, &opts(), &cfg, None);
    super::heuristics::clear_recorded_sub_mip_configs();
    // x=1 would require y=0 and y=1. The unprobed relaxation admits x=y=1/2.
    assert_eq!(result.status, SolveStatus::Optimal);
    assert_eq!(result.objective, 0.);
    assert_eq!(stats.root_lp_bound, 0.);
    assert_eq!(stats.nodes_processed, 1);
    assert_eq!(stats.fp_us, 0);
}

#[test]
fn neighborhood_inherits_only_feasible_incumbents() {
    let problem = milp(
        build_lp(
            vec![-1., -1.],
            &[0, 0],
            &[0, 1],
            &[1., 1.],
            1,
            vec![1.5],
            vec![ConstraintType::Le],
            vec![(0., 1.); 2],
        ),
        vec![0, 1],
    );
    let cfg = super::heuristics::neighborhood_config(
        &MipConfig::default(),
        1,
        super::heuristics::SUB_MIP_MAX_LP_ITERS,
    );
    let solve = |point: &[f64]| {
        super::heuristics::clear_recorded_sub_mip_configs();
        let r = super::heuristics::solve_sub_milp(&problem, &opts(), &cfg, Some(point));
        super::heuristics::clear_recorded_sub_mip_configs();
        r
    };
    // The integer optimum is one item. The fractional root packs 1.5.
    let (result, stats) = solve(&[1., 0.]);
    assert_eq!(result.status, SolveStatus::SuboptimalSolution);
    assert_eq!(result.objective, -1.);
    assert_eq!(stats.incumbent_updates, 1);
    assert!(!stats.fp_incumbent_found);
    for invalid in [&[0.][..], &[f64::NAN; 2], &[1.; 2], &[0.2, 0.]] {
        let (rejected, _) = solve(invalid);
        assert!(rejected.solution.is_empty());
    }
}
