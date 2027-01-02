//! Local-branching primal heuristic for MILP (Fischetti & Lodi, 2003).
//!
//! Given an incumbent `x_inc`, the binary neighborhood
//! `{ x : Δ(x, x_inc) <= k }` — where `Δ` is the Hamming distance over the
//! binary variables — is searched by adding the single linear *local-branching*
//! constraint to the model and solving the resulting sub-MIP. The incumbent
//! itself satisfies the constraint (Hamming distance 0), so the sub-MIP is
//! always feasible; any better point it finds strictly improves the incumbent.
//!
//! The local-branching cut for binaries split by their incumbent value into
//! `S0 = {j : x_inc[j] = 0}` and `S1 = {j : x_inc[j] = 1}` is
//!
//! ```text
//!   Σ_{j∈S0} x_j + Σ_{j∈S1} (1 − x_j) ≤ k
//! ⇔ Σ_{j∈S0} x_j − Σ_{j∈S1} x_j      ≤ k − |S1|.
//! ```

use crate::mip::{MilpProblem, MipConfig};
use crate::options::SolverOptions;
use crate::problem::{ConstraintType, LpProblem, SolverResult};
use crate::tolerances::INT_ROUND_TOL;
use otspot_num::sparse::CscMatrix;
use std::time::Instant;

/// Run local branching every this many B&B nodes.
pub(crate) const LOCAL_BRANCHING_INTERVAL: usize = 200;

/// Neighborhood radius `k`: maximum Hamming distance (number of flipped
/// binaries) explored around the incumbent. The classic Fischetti–Lodi default.
pub(crate) const LOCAL_BRANCHING_K: usize = 20;

/// Node limit for the local-branching sub-MIP.
const LOCAL_BRANCHING_NODE_LIMIT: usize = 2_000;

/// Fixed sub-MIP wall-clock timeout (seconds).
///
/// Phase 1c/1d (P1-A): previously scaled as `(remaining_secs * 0.10).min(10.0)`;
/// see `rins::RINS_MAX_TIME_SECS` for why this was changed to a fixed value
/// (a wall-clock-scaled sub-MIP budget makes the returned incumbent, and
/// hence the parent search's trajectory, run-timing dependent). Phase 1d
/// (P1-B): this cap is exactly the one Phase 1d's determinism re-check found
/// still binding in practice for `khb05250` (`local_branching_us` pegged at
/// essentially exactly `10.0s` on every repeat, with the parent search's
/// `nodes_processed` then varying across repeats due to timing jitter) —
/// `sub_cfg.max_lp_iters` (see `heuristics::SUB_MIP_MAX_LP_ITERS`) is now the
/// primary, deterministic stop; this wall-clock cap is expected to stay
/// dormant for the wide majority of calls and fire only as a final safety
/// valve against pathologically slow per-iteration LP solves.
const LOCAL_BRANCHING_MAX_TIME_SECS: f64 = 10.0;

/// Minimum remaining budget below which local branching is skipped.
const LOCAL_BRANCHING_MIN_REMAINING_SECS: f64 = 1.0;

/// Run the local-branching heuristic around incumbent `x_inc`.
///
/// Uses the [`LOCAL_BRANCHING_K`] neighborhood radius and the module budget
/// constants. Returns a feasible sub-MIP `SolverResult` (which may or may not
/// improve the incumbent; the caller's incumbent test decides), or `None` when
/// there are no binary variables, the deadline has passed, or the sub-MIP
/// produced no usable point — together with the sub-MIP's `nodes_processed`
/// and its own recursive `total_simplex_iters` (see `effort`), both reported
/// whenever a sub-MIP solve was actually attempted (0 when skipped before
/// that point).
///
/// `iter_budget` is local branching's own remaining share of `effort::
/// total_simplex_iters` (see `Relaxation::run_local_branching`'s doc); the
/// sub-MIP's `max_lp_iters` is capped at `min(heuristics::
/// SUB_MIP_MAX_LP_ITERS, iter_budget)`, skipping the call outright when
/// `iter_budget` is below `heuristics::SUB_MIP_MIN_LP_ITERS` (see
/// `heuristics::capped_sub_mip_max_lp_iters`).
pub(crate) fn run_local_branching(
    problem: &MilpProblem,
    x_inc: &[f64],
    cfg: &MipConfig,
    deadline: &Option<Instant>,
    iter_budget: u64,
    parent_opts: &SolverOptions,
) -> (Option<SolverResult>, u64, u64) {
    local_branching_with_k(
        problem,
        x_inc,
        LOCAL_BRANCHING_K,
        cfg,
        deadline,
        iter_budget,
        parent_opts,
    )
}

/// Core implementation parameterized by the neighborhood radius `k`, so tests
/// can drive a controlled radius while the public entry point uses the named
/// default constant.
fn local_branching_with_k(
    problem: &MilpProblem,
    x_inc: &[f64],
    k: usize,
    cfg: &MipConfig,
    deadline: &Option<Instant>,
    iter_budget: u64,
    parent_opts: &SolverOptions,
) -> (Option<SolverResult>, u64, u64) {
    let remaining_secs = remaining_budget(deadline);
    if remaining_secs < LOCAL_BRANCHING_MIN_REMAINING_SECS {
        return (None, 0, 0);
    }
    let Some(max_lp_iters) = super::capped_sub_mip_max_lp_iters(iter_budget) else {
        return (None, 0, 0);
    };

    // Binary variables = integer variables with a [0,1] box.
    let binaries: Vec<usize> = problem
        .integer_vars
        .iter()
        .copied()
        .filter(|&j| {
            j < x_inc.len() && {
                let (lb, ub) = problem.lp.bounds[j];
                (lb - 0.0).abs() <= INT_ROUND_TOL && (ub - 1.0).abs() <= INT_ROUND_TOL
            }
        })
        .collect();
    if binaries.is_empty() {
        return (None, 0, 0);
    }

    let sub_lp = augment_with_local_branching_cut(&problem.lp, &binaries, x_inc, k);
    let sub_problem = MilpProblem {
        lp: sub_lp,
        integer_vars: problem.integer_vars.clone(),
    };
    let sub_cfg = super::neighborhood_config(cfg, LOCAL_BRANCHING_NODE_LIMIT, max_lp_iters);
    let sub_opts =
        super::neighborhood_options(parent_opts, deadline, LOCAL_BRANCHING_MAX_TIME_SECS);
    let (result, sub_stats) = super::solve_sub_milp(&sub_problem, &sub_opts, &sub_cfg, Some(x_inc));
    let sub_mip_nodes = sub_stats.nodes_processed as u64;
    let sub_mip_iters = crate::mip::effort::total_simplex_iters(&sub_stats);
    (
        super::usable_sub_mip_result_for_original(problem, result, cfg.integer_feas_tol),
        sub_mip_nodes,
        sub_mip_iters,
    )
}

/// Append the local-branching Hamming-distance row to a copy of `lp`.
///
/// The new row follows every existing row in each CSC column.
fn augment_with_local_branching_cut(
    lp: &LpProblem,
    binaries: &[usize],
    x_inc: &[f64],
    k: usize,
) -> LpProblem {
    let new_row = lp.num_constraints;

    let mut coeff = vec![0.; lp.num_vars];
    let mut s1_count = 0usize;
    for &j in binaries {
        if x_inc[j].round() >= 0.5 {
            coeff[j] -= 1.;
            s1_count += 1;
        } else {
            coeff[j] += 1.;
        }
    }
    let mut ptr = Vec::with_capacity(lp.num_vars + 1);
    let mut rows = Vec::with_capacity(lp.a.values().len() + binaries.len());
    let mut vals = Vec::with_capacity(rows.capacity());
    ptr.push(0);
    for (col, a) in coeff.into_iter().enumerate() {
        let (rs, vs) = lp.a.column(col);
        rows.extend_from_slice(rs);
        vals.extend_from_slice(vs);
        if a != 0. {
            rows.push(new_row);
            vals.push(a);
        }
        ptr.push(rows.len());
    }
    let a = CscMatrix::from_raw_parts(new_row + 1, lp.num_vars, ptr, rows, vals);

    let mut b = lp.b.clone();
    b.push(k as f64 - s1_count as f64);
    let mut constraint_types = lp.constraint_types.clone();
    constraint_types.push(ConstraintType::Le);

    let mut new_lp = LpProblem::new_general(
        lp.c.clone(),
        a,
        b,
        constraint_types,
        lp.bounds.clone(),
        lp.name.clone(),
    )
    .expect(
        "c/a/b/constraint_types/bounds dimensions and finiteness all carried over from \
         the already-valid `lp`, plus one finite appended row (see fn doc)",
    );
    new_lp.obj_offset = lp.obj_offset;
    new_lp
}

fn remaining_budget(deadline: &Option<Instant>) -> f64 {
    match deadline {
        None => f64::INFINITY,
        Some(d) => {
            let now = Instant::now();
            if now >= *d {
                0.0
            } else {
                (*d - now).as_secs_f64()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::ConstraintType;
    use otspot_num::sparse::CscMatrix;

    /// min c·x  s.t.  Σx <= b,  x ∈ {0,1}^n.
    fn binary_knapsack(c: Vec<f64>, b: f64) -> MilpProblem {
        let n = c.len();
        let rows = vec![0usize; n];
        let cols: Vec<usize> = (0..n).collect();
        let a = CscMatrix::from_triplets(&rows, &cols, &vec![1.0; n], 1, n).unwrap();
        let lp = LpProblem::new_general(
            c,
            a,
            vec![b],
            vec![ConstraintType::Le],
            vec![(0.0, 1.0); n],
            None,
        )
        .unwrap();
        let int_vars: Vec<usize> = (0..n).collect();
        MilpProblem::new(lp, int_vars).unwrap()
    }

    /// SENTINEL: local branching STRICTLY improves a planted suboptimal incumbent.
    ///
    /// Problem: min −(x0+x1+x2) s.t. x0+x1+x2 <= 2, x ∈ {0,1}^3. Optimum −2.
    /// Planted incumbent (1,0,0), obj −1 (suboptimal). With k=2 the neighborhood
    /// reaches (1,1,0) at Hamming distance 1 → obj −2.
    ///
    /// A no-op heuristic (always `None`) fails `.expect`; a heuristic that merely
    /// echoes the incumbent fails the strict-improvement assertion.
    #[test]
    fn local_branching_strictly_improves_planted_incumbent() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];
        let inc_obj = -1.0;

        let (res, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let res = res.expect("local branching must return a feasible neighborhood solution");
        assert!(
            res.objective < inc_obj - 1e-6,
            "local branching must strictly improve incumbent {inc_obj}; got {}",
            res.objective
        );
        assert!(
            (res.objective - (-2.0)).abs() < 1e-6,
            "neighborhood optimum is -2; got {}",
            res.objective
        );
    }

    /// NEW (Phase 0): an attempted local-branching sub-MIP solve reports its
    /// node count.
    ///
    /// Sentinel: a Phase 0 revert (the `run_local_branching`/`solve_sub_milp`
    /// return type change stripped back to `Option<SolverResult>`) has no way
    /// to expose this count, so `sub_mip_nodes_total` would stay 0 — this test
    /// would fail.
    #[test]
    fn local_branching_reports_sub_mip_nodes_processed() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        let (res, sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        assert!(
            res.is_some(),
            "test premise: local branching must attempt a sub-MIP"
        );
        assert!(
            sub_mip_nodes > 0,
            "an attempted sub-MIP solve must report at least one processed node; got {sub_mip_nodes}"
        );
    }

    /// NEW (Phase 1c): an attempted local-branching sub-MIP solve also
    /// reports its own recursive `total_simplex_iters` (the unit
    /// `effort::may_run_local_branching` gates on), not just its node count.
    ///
    /// Sentinel: a Phase 1c revert (the `run_local_branching` return type
    /// stripped back to `(Option<SolverResult>, u64)`) has no way to expose
    /// this count, so `local_branching_iters` would stay 0 — this test would
    /// fail.
    #[test]
    fn local_branching_reports_sub_mip_iters_processed() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        let (res, _sub_mip_nodes, sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        assert!(
            res.is_some(),
            "test premise: local branching must attempt a sub-MIP"
        );
        assert!(
            sub_mip_iters > 0,
            "an attempted sub-MIP solve must report at least one simplex iteration; got {sub_mip_iters}"
        );
    }

    #[test]
    fn local_branching_run_path_accepts_feasible_timeout_incumbent() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];
        super::super::set_next_sub_mip_result(SolverResult {
            status: crate::problem::SolveStatus::Timeout,
            objective: -1.0e100,
            solution: vec![1.0, 1.0, 0.0],
            ..SolverResult::default()
        });

        let (result, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let result =
            result.expect("local branching must keep feasible timeout incumbent from sub-MIP");

        assert_eq!(result.solution, vec![1.0, 1.0, 0.0]);
        assert_eq!(result.objective, -2.0);
    }

    /// SENTINEL: the local-branching constraint is load-bearing — radius `k`
    /// genuinely restricts the search, it is not silently dropped.
    ///
    /// Problem: min −(x0+x1+x2) s.t. x0+x1+x2 <= 3 (non-binding), x ∈ {0,1}^3.
    /// Global optimum is (1,1,1) = −3. Incumbent (0,0,0). With k=1 only a single
    /// flip is allowed → best reachable is −1, NOT −3. If the cut were dropped the
    /// sub-MIP would return −3, failing this assertion.
    #[test]
    fn local_branching_radius_restricts_neighborhood() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 3.0);
        let cfg = MipConfig::default();
        let x_inc = vec![0.0, 0.0, 0.0];

        let (res, _sub_mip_nodes, _sub_mip_iters) = local_branching_with_k(
            &problem,
            &x_inc,
            1,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let res = res.expect("k=1 neighborhood is feasible (contains the incumbent)");
        assert!(
            (res.objective - (-1.0)).abs() < 1e-6,
            "k=1 caps improvement at one flip (-1), not the global -3; got {}. \
             A dropped local-branching cut would return -3.",
            res.objective
        );
    }

    /// k=0 pins the search to the incumbent itself (no flip allowed).
    #[test]
    fn local_branching_k_zero_returns_incumbent() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 3.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        let (res, _sub_mip_nodes, _sub_mip_iters) = local_branching_with_k(
            &problem,
            &x_inc,
            0,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let res = res.expect("k=0 neighborhood still contains the incumbent");
        assert!(
            (res.objective - (-1.0)).abs() < 1e-6,
            "k=0 must keep the incumbent objective -1; got {}",
            res.objective
        );
    }

    /// Returns `None` when there are no binary variables (general-integer model).
    #[test]
    fn local_branching_skips_without_binaries() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![-1.0],
            a,
            vec![5.0],
            vec![ConstraintType::Le],
            vec![(0.0, 5.0)], // not [0,1] → not binary
            None,
        )
        .unwrap();
        let problem = MilpProblem::new(lp, vec![0]).unwrap();
        let cfg = MipConfig::default();
        assert!(
            run_local_branching(
                &problem,
                &[3.0],
                &cfg,
                &None,
                u64::MAX,
                &SolverOptions::default()
            )
            .0
            .is_none(),
            "local branching requires binary variables"
        );
    }

    /// NEW (Phase 1a): the disabled tree-cuts/symmetry flags reach the
    /// recursive sub-MIP solve.
    ///
    /// Sentinel: removing `sub_cfg.tree_cuts = false` or
    /// `sub_cfg.symmetry = false` from `local_branching_with_k` fails this
    /// test via the recorded sub-MIP config.
    #[test]
    fn local_branching_run_path_disables_tree_cuts_and_symmetry_recursively() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig {
            max_nodes: 99_999,
            tree_cuts: true,
            symmetry: true,
            ..MipConfig::default()
        };
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_some(),
            "test premise: local branching must call the recursive sub-MIP"
        );
        assert_eq!(
            configs.len(),
            1,
            "local branching run path must solve exactly one sub-MIP"
        );
        let sub_cfg = &configs[0];
        assert!(!sub_cfg.tree_cuts, "recursive tree cuts must be disabled");
        assert!(
            !sub_cfg.symmetry,
            "recursive symmetry breaking must be disabled"
        );
    }

    /// NEW (root presolve): the root structural presolve flag is also turned
    /// off for the recursive sub-MIP.
    ///
    /// Sentinel: removing `sub_cfg.root_presolve = false` from
    /// `local_branching_with_k` fails this test via the recorded sub-MIP
    /// config.
    #[test]
    fn local_branching_run_path_disables_root_presolve_recursively() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig {
            max_nodes: 99_999,
            ..MipConfig::default()
        };
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_some(),
            "test premise: local branching must call the recursive sub-MIP"
        );
        assert_eq!(
            configs.len(),
            1,
            "local branching must solve exactly one sub-MIP"
        );
        assert!(
            !configs[0].root_presolve,
            "sub-MIP root presolve must be disabled"
        );
    }

    /// NEW (Phase 1c/P2-1): the sub-MIP config also disables root cut
    /// generation, reaching the recursive sub-MIP solve.
    ///
    /// Sentinel: removing `sub_cfg.cuts = false` from `local_branching_with_k`
    /// fails this test via the recorded sub-MIP config.
    #[test]
    fn local_branching_run_path_disables_root_cuts_recursively() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig {
            max_nodes: 99_999,
            cuts: true,
            ..MipConfig::default()
        };
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_some(),
            "test premise: local branching must call the recursive sub-MIP"
        );
        assert_eq!(
            configs.len(),
            1,
            "local branching run path must solve exactly one sub-MIP"
        );
        assert!(
            !configs[0].cuts,
            "recursive root cut generation must be disabled"
        );
    }

    #[test]
    fn local_branching_run_path_passes_recursive_sub_mip_config() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig {
            max_nodes: 99_999,
            rins_enabled: true,
            rens_enabled: true,
            local_branching_enabled: true,
            ..MipConfig::default()
        };
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_some(),
            "test premise: local branching must call the recursive sub-MIP"
        );
        assert_eq!(
            configs.len(),
            1,
            "local branching run path must solve exactly one sub-MIP"
        );
        let sub_cfg = &configs[0];
        assert_eq!(sub_cfg.max_nodes, LOCAL_BRANCHING_NODE_LIMIT);
        assert!(!sub_cfg.rins_enabled, "recursive RINS must be disabled");
        assert!(!sub_cfg.rens_enabled, "recursive RENS must be disabled");
        assert!(
            !sub_cfg.local_branching_enabled,
            "recursive local branching must be disabled"
        );
    }

    /// Phase 1d (P1-B): the local-branching sub-MIP config carries the
    /// deterministic `max_lp_iters` cap, not just the node limit.
    ///
    /// Sentinel: removing `sub_cfg.max_lp_iters = ...` from
    /// `local_branching_with_k`'s sub-MIP config construction fails this test.
    #[test]
    fn local_branching_sub_mip_sets_deterministic_lp_iters_cap() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            u64::MAX,
            &SolverOptions::default(),
        );
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_some(),
            "test premise: local branching must call the recursive sub-MIP"
        );
        assert_eq!(configs.len(), 1);
        assert_eq!(
            configs[0].max_lp_iters,
            Some(crate::mip::heuristics::SUB_MIP_MAX_LP_ITERS)
        );
    }

    /// SENTINEL (Codex review, P1): `run_local_branching`'s sub-MIP
    /// `max_lp_iters` is capped by local branching's own remaining
    /// iteration-share budget (`iter_budget`), not just the flat
    /// `SUB_MIP_MAX_LP_ITERS` constant — an "approved" (`effort::
    /// may_run_local_branching == true`) call could otherwise still hand the
    /// sub-MIP up to `SUB_MIP_MAX_LP_ITERS` iterations regardless of how
    /// little share was actually left. `50_000` is above `heuristics::
    /// SUB_MIP_MIN_LP_ITERS` (30_000), so this exercises the
    /// share-caps-below-the-flat-constant path rather than the skip path
    /// (see `local_branching_skips_when_remaining_share_budget_is_below_min`).
    ///
    /// Sentinel: reverting `local_branching_with_k`'s `sub_cfg.max_lp_iters`
    /// assignment back to the flat `super::SUB_MIP_MAX_LP_ITERS` constant
    /// (ignoring `iter_budget`) makes this assert `Some(SUB_MIP_MAX_LP_ITERS)`
    /// instead of `Some(50_000)`, failing.
    #[test]
    fn local_branching_sub_mip_max_lp_iters_is_capped_by_remaining_share_budget() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, _sub_mip_nodes, _sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            50_000,
            &SolverOptions::default(),
        );
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_some(),
            "test premise: local branching must call the recursive sub-MIP"
        );
        assert_eq!(configs.len(), 1);
        assert_eq!(
            configs[0].max_lp_iters,
            Some(50_000),
            "remaining share budget (50_000) must win over the larger flat \
             SUB_MIP_MAX_LP_ITERS cap"
        );
    }

    /// SENTINEL (markshare_4_0 regression fix): a small but *nonzero*
    /// remaining share budget below `heuristics::SUB_MIP_MIN_LP_ITERS` must
    /// skip local branching outright rather than attempt it with a truncated
    /// `max_lp_iters` — see that constant's doc for why a truncated call is
    /// worse than no call.
    ///
    /// Sentinel: removing the `SUB_MIP_MIN_LP_ITERS` floor from
    /// `capped_sub_mip_max_lp_iters` (reverting to skip only at exactly 0)
    /// makes `result.is_some()` and fails the recorded-config assertions.
    #[test]
    fn local_branching_skips_when_remaining_share_budget_is_below_min() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, sub_mip_nodes, sub_mip_iters) = run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &None,
            crate::mip::heuristics::SUB_MIP_MIN_LP_ITERS - 1,
            &SolverOptions::default(),
        );
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_none(),
            "a remaining share below SUB_MIP_MIN_LP_ITERS must skip local \
             branching"
        );
        assert_eq!(configs.len(), 0, "the sub-MIP must never be attempted");
        assert_eq!(sub_mip_nodes, 0);
        assert_eq!(sub_mip_iters, 0);
    }

    /// SENTINEL (Codex review, P1): a remaining share budget of exactly 0
    /// skips the sub-MIP call outright — it is never attempted, not
    /// attempted with `Some(0)`.
    ///
    /// Sentinel: removing the `capped_sub_mip_max_lp_iters` early-return from
    /// `local_branching_with_k` calls `solve_sub_milp` anyway, failing the
    /// recorded-config count assertion.
    #[test]
    fn local_branching_skips_when_remaining_share_budget_is_zero() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        super::super::clear_recorded_sub_mip_configs();
        let (result, sub_mip_nodes, sub_mip_iters) =
            run_local_branching(&problem, &x_inc, &cfg, &None, 0, &SolverOptions::default());
        let configs = super::super::take_recorded_sub_mip_configs();

        assert!(
            result.is_none(),
            "zero remaining share budget must skip local branching"
        );
        assert_eq!(configs.len(), 0, "the sub-MIP must never be attempted");
        assert_eq!(sub_mip_nodes, 0);
        assert_eq!(sub_mip_iters, 0);
    }

    /// Codex review (P1): the sub-MIP's `SolverOptions::deadline` must be
    /// `min(parent deadline, LOCAL_BRANCHING_MAX_TIME_SECS)`, not always
    /// `now + LOCAL_BRANCHING_MAX_TIME_SECS` regardless of how little of the
    /// parent's own budget remains — the latter let the sub-MIP run up to
    /// `LOCAL_BRANCHING_MAX_TIME_SECS` past the user's requested overall
    /// timeout.
    ///
    /// Sentinel: reverting to `sub_opts.deadline = None` (with only
    /// `sub_opts.timeout_secs = Some(sub_timeout)`) fails the near-deadline
    /// case here, since the recorded deadline would then be `None`.
    #[test]
    fn local_branching_sub_mip_deadline_is_min_of_parent_and_fixed_cap() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];

        // Far parent deadline: the fixed LOCAL_BRANCHING_MAX_TIME_SECS cap
        // must win.
        super::super::clear_recorded_sub_mip_configs();
        let before = Instant::now();
        let far_parent_deadline = before + std::time::Duration::from_secs(1000);
        run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &Some(far_parent_deadline),
            u64::MAX,
            &SolverOptions::default(),
        );
        let deadlines = super::super::take_recorded_sub_mip_deadlines();
        assert_eq!(deadlines.len(), 1, "test premise: exactly one sub-MIP call");
        let recorded = deadlines[0].expect("sub-MIP deadline must be set");
        assert!(
            recorded < before + std::time::Duration::from_secs(20),
            "far parent deadline must not override the fixed LOCAL_BRANCHING_MAX_TIME_SECS cap"
        );

        // Near parent deadline (< LOCAL_BRANCHING_MAX_TIME_SECS away,
        // > LOCAL_BRANCHING_MIN_REMAINING_SECS): the parent deadline must
        // win over the fixed cap.
        super::super::clear_recorded_sub_mip_configs();
        let before = Instant::now();
        let near_parent_deadline = before + std::time::Duration::from_secs(2);
        run_local_branching(
            &problem,
            &x_inc,
            &cfg,
            &Some(near_parent_deadline),
            u64::MAX,
            &SolverOptions::default(),
        );
        let deadlines = super::super::take_recorded_sub_mip_deadlines();
        assert_eq!(deadlines.len(), 1, "test premise: exactly one sub-MIP call");
        let recorded = deadlines[0].expect("sub-MIP deadline must be set");
        assert!(
            recorded <= near_parent_deadline + std::time::Duration::from_millis(50),
            "sub-MIP deadline must not exceed the near parent deadline"
        );
        assert!(
            recorded < before + std::time::Duration::from_secs(9),
            "near parent deadline must win over the fixed LOCAL_BRANCHING_MAX_TIME_SECS cap"
        );
    }

    /// Skips when the deadline is already past (no work after expiry).
    #[test]
    fn local_branching_skips_on_expired_deadline() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 2.0);
        let cfg = MipConfig::default();
        let x_inc = vec![1.0, 0.0, 0.0];
        let past = Instant::now() - std::time::Duration::from_secs(1);
        assert!(
            run_local_branching(
                &problem,
                &x_inc,
                &cfg,
                &Some(past),
                u64::MAX,
                &SolverOptions::default()
            )
            .0
            .is_none(),
            "local branching must not run after the deadline"
        );
    }

    /// The augmented cut row encodes the Hamming distance exactly: rhs = k − |S1|
    /// and coefficients ±1 split by incumbent value.
    #[test]
    fn cut_row_encodes_hamming_distance() {
        let problem = binary_knapsack(vec![-1.0, -1.0, -1.0], 3.0);
        let x_inc = vec![1.0, 0.0, 1.0]; // S1 = {0,2}, |S1| = 2
        let k = 2;
        let lp = augment_with_local_branching_cut(&problem.lp, &[0, 1, 2], &x_inc, k);
        assert_eq!(lp.num_constraints, problem.lp.num_constraints + 1);
        let new_row = problem.lp.num_constraints;
        assert!(
            (lp.b[new_row] - (k as f64 - 2.0)).abs() < 1e-12,
            "rhs must be k - |S1| = 0; got {}",
            lp.b[new_row]
        );
        // Hamming distance of incumbent to itself is 0 ≤ rhs ⇒ feasible.
        // Verify coefficient signs via a dense row read.
        let ax = lp.a.mat_vec_mul(&x_inc).unwrap();
        // For x = x_inc: Σ_{S0} 0 − Σ_{S1} 1 = −|S1| = −2 ≤ rhs(0). distance term.
        assert!(
            (ax[new_row] - (-2.0)).abs() < 1e-12,
            "incumbent row activity must be -|S1| = -2; got {}",
            ax[new_row]
        );
    }

    #[test]
    fn sparse_hamming_row_matches_enumeration_and_preserves_empty_columns() {
        let a = CscMatrix::from_triplets(&[0, 1, 1], &[0, 0, 3], &[2., -1., 3.], 2, 4).unwrap();
        let mut lp = LpProblem::new_general(
            vec![0.; 4],
            a,
            vec![2., 1.],
            vec![ConstraintType::Le, ConstraintType::Ge],
            vec![(0., 1.); 4],
            None,
        )
        .unwrap();
        lp.obj_offset = 17.;
        let cut = augment_with_local_branching_cut(&lp, &[0, 2, 3], &[1., 0., 0., 1.], 1);
        assert_eq!(cut.obj_offset, 17.);
        assert_eq!(cut.a.col_ptr(), &[0, 3, 3, 4, 6]);
        for bits in 0u32..16 {
            let x: Vec<_> = (0..4).map(|j| f64::from((bits >> j) & 1)).collect();
            let activity = cut.a.mat_vec_mul(&x).unwrap();
            assert_eq!(activity[..2], [2. * x[0], -x[0] + 3. * x[3]]);
            let distance = ((bits ^ 0b1001) & 0b1101).count_ones();
            assert_eq!(activity[2] <= cut.b[2], distance <= 1);
        }
    }
}
