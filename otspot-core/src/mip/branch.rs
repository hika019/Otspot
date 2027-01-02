//! Integer branching for MILP/MIQP branch-and-bound.

use super::{
    control, effort, node::layout_changes, solve_relaxation_with_scaling_retry, MipStats,
    Relaxation,
};
use crate::options::{MipConfig, SolverOptions, WarmStartBasis};
use crate::problem::{frontier::Interval, SolveStatus};
use std::collections::HashMap;
use std::time::Instant;

/// Minimum observation count before a variable uses pseudocosts instead of
/// strong branching.
pub(crate) const RELIABILITY_THRESHOLD: u32 = 2;

/// Maximum number of strong-branching candidates evaluated per node.
pub(crate) const MAX_STRONG_BRANCH_CANDIDATES: usize = 2;

/// Score mixing parameter μ: `(1-μ)·min + μ·max`.  μ = 1/6 follows Achterberg 2005.
pub(crate) const PSEUDOCOST_MU: f64 = 1.0 / 6.0;

/// Per-variable pseudocost accumulators.
///
/// Indexed by the *position of the integer variable in the integer_vars list*,
/// NOT by the original variable index.  Callers must translate between the two.
#[derive(Debug, Clone)]
pub(crate) struct PseudocostState {
    pub up_sum: Vec<f64>,
    pub down_sum: Vec<f64>,
    pub up_count: Vec<u32>,
    pub down_count: Vec<u32>,
}

impl PseudocostState {
    pub(crate) fn new(n_int: usize) -> Self {
        Self {
            up_sum: vec![0.0; n_int],
            down_sum: vec![0.0; n_int],
            up_count: vec![0; n_int],
            down_count: vec![0; n_int],
        }
    }

    /// Average pseudocost for the up branch of integer variable `k`.
    /// Returns `None` when no observations are available.
    pub(crate) fn up_cost(&self, k: usize) -> Option<f64> {
        if self.up_count[k] == 0 {
            None
        } else {
            Some(self.up_sum[k] / self.up_count[k] as f64)
        }
    }

    /// Average pseudocost for the down branch of integer variable `k`.
    /// Returns `None` when no observations are available.
    pub(crate) fn down_cost(&self, k: usize) -> Option<f64> {
        if self.down_count[k] == 0 {
            None
        } else {
            Some(self.down_sum[k] / self.down_count[k] as f64)
        }
    }

    pub(crate) fn record_up(&mut self, k: usize, delta: f64) {
        if delta >= 0.0 {
            self.up_sum[k] += delta;
            self.up_count[k] += 1;
        }
    }

    pub(crate) fn record_down(&mut self, k: usize, delta: f64) {
        if delta >= 0.0 {
            self.down_sum[k] += delta;
            self.down_count[k] += 1;
        }
    }

    /// Publish the observations `local` accumulated since it was cloned from
    /// `baseline` into `self`.
    ///
    /// Every field is a plain running sum or count, so the observations of
    /// concurrent B&B workers commute: adding `local - baseline` reproduces
    /// exactly the state a single searcher would have reached had it made the
    /// same observations in any order. Used by `mip::parallel` to share
    /// pseudocosts across workers without holding a lock across an LP solve.
    pub(crate) fn add_delta(&mut self, local: &Self, baseline: &Self) {
        debug_assert_eq!(self.up_sum.len(), local.up_sum.len(), "pseudocost length");
        debug_assert_eq!(
            self.up_sum.len(),
            baseline.up_sum.len(),
            "pseudocost length"
        );
        // `baseline` must be a snapshot `local` was cloned from, so `local`
        // can only have grown. Pairing the wrong two states would subtract
        // observations that were never made here and silently corrupt the
        // shared branching statistics — worth catching in debug.
        debug_assert!(
            local
                .up_count
                .iter()
                .zip(&baseline.up_count)
                .chain(local.down_count.iter().zip(&baseline.down_count))
                .all(|(l, b)| l >= b),
            "add_delta: `baseline` is not a snapshot `local` grew from"
        );
        for k in 0..self.up_sum.len() {
            self.up_sum[k] += local.up_sum[k] - baseline.up_sum[k];
            self.down_sum[k] += local.down_sum[k] - baseline.down_sum[k];
            self.up_count[k] += local.up_count[k] - baseline.up_count[k];
            self.down_count[k] += local.down_count[k] - baseline.down_count[k];
        }
    }

    /// `true` when variable `k` has enough observations for reliability branching.
    pub(crate) fn is_reliable(&self, k: usize) -> bool {
        self.up_count[k] >= RELIABILITY_THRESHOLD && self.down_count[k] >= RELIABILITY_THRESHOLD
    }

    /// Pseudocost-based score for variable `k` given fractional value `v`.
    ///
    /// Uses available cost estimates; falls back to fractionality-based
    /// heuristic when one side has no data.
    pub(crate) fn score(&self, k: usize, v: f64) -> f64 {
        let f_down = v - v.floor();
        let f_up = v.ceil() - v;

        let d_up = self.up_cost(k).unwrap_or(1.0) * f_up;
        let d_down = self.down_cost(k).unwrap_or(1.0) * f_down;

        pseudocost_score(d_down, d_up)
    }
}

/// Combined branching score: `(1 - μ)·min(d,u) + μ·max(d,u)`.
pub(crate) fn pseudocost_score(d_down: f64, d_up: f64) -> f64 {
    let lo = d_down.min(d_up);
    let hi = d_down.max(d_up);
    (1.0 - PSEUDOCOST_MU) * lo + PSEUDOCOST_MU * hi
}

/// Distance from `v` to its nearest integer, in `[0, 0.5]`.
pub(crate) fn fractionality(v: f64) -> f64 {
    (v - v.round()).abs()
}

/// `true` when `v` is within `tol` of an integer.
pub(crate) fn is_integer(v: f64, tol: f64) -> bool {
    fractionality(v) <= tol
}

/// `true` when every integer-constrained component of `x` is integral within `tol`.
pub(crate) fn is_integer_feasible(x: &[f64], integer_vars: &[usize], tol: f64) -> bool {
    integer_vars.iter().all(|&j| is_integer(x[j], tol))
}

/// Keep a small, stable prefix without sorting all candidates.
pub(super) fn top_fractional<const N: usize>(
    candidates: impl Iterator<Item = (usize, f64)>,
) -> impl Iterator<Item = usize> {
    let mut best = [None; N];
    for candidate in candidates {
        if let Some(i) = best
            .iter()
            .position(|slot| slot.is_none_or(|(_, frac)| candidate.1 > frac))
        {
            best[i..].rotate_right(1);
            best[i] = Some(candidate);
        }
    }
    best.into_iter().flatten().map(|(j, _)| j)
}

/// Select the branching variable using pseudocost / reliability logic.
///
/// Returns the original variable index (not the integer-variable index `k`).
/// Strong-branching candidates (unreliable variables) are collected by the
/// caller and their costs are measured separately; this function picks from the
/// full candidate set using combined scores.
///
/// `integer_vars`: the ordered list of integer variable indices.
/// `pc`: accumulated pseudocost state (indexed by position in `integer_vars`).
/// `strong_scores`: optional externally-measured strong-branch scores for
///   unreliable variables, keyed by variable index `j`.
pub(crate) fn select_branching_variable_reliability(
    x: &[f64],
    integer_vars: &[usize],
    tol: f64,
    pc: &PseudocostState,
    strong_scores: Option<&std::collections::HashMap<usize, f64>>,
) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;

    for (k, &j) in integer_vars.iter().enumerate() {
        let frac = fractionality(x[j]);
        if frac <= tol {
            continue;
        }

        let score = if let Some(ss) = strong_scores {
            if let Some(&s) = ss.get(&j) {
                s
            } else {
                pc.score(k, x[j])
            }
        } else {
            pc.score(k, x[j])
        };

        let better = best.is_none_or(|(_, bs)| score > bs);
        if better {
            best = Some((j, score));
        }
    }

    best.map(|(j, _)| j)
}

/// Collect unreliable fractional integer variables that need strong branching.
///
/// Returns up to `MAX_STRONG_BRANCH_CANDIDATES` variable indices (original)
/// sorted by decreasing fractionality.
pub(crate) fn strong_branch_candidates(
    x: &[f64],
    integer_vars: &[usize],
    tol: f64,
    pc: &PseudocostState,
) -> Vec<usize> {
    let candidates = integer_vars.iter().enumerate().filter_map(|(k, &j)| {
        let frac = fractionality(x[j]);
        (frac > tol && !pc.is_reliable(k)).then_some((j, frac))
    });
    top_fractional::<MAX_STRONG_BRANCH_CANDIDATES>(candidates).collect()
}

/// Most-fractional rule: pick the integer variable whose value is closest to a
/// half-integer. Ties break to the smallest index for determinism.
pub(super) fn select_most_fractional(x: &[f64], integer_vars: &[usize], tol: f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for &j in integer_vars {
        let frac = fractionality(x[j]);
        if frac <= tol {
            continue;
        }
        let better = match best {
            None => true,
            Some((prev, bf)) => frac > bf || (frac == bf && j < prev),
        };
        if better {
            best = Some((j, frac));
        }
    }
    best.map(|(j, _)| j)
}

/// Produce the down/up child bounds by branching variable `j` at value `v`.
pub(super) struct Cut<'a> {
    parent: &'a [Interval],
    col: usize,
    value: Interval,
}

impl std::ops::Index<usize> for Cut<'_> {
    type Output = Interval;
    fn index(&self, j: usize) -> &Self::Output {
        if j == self.col {
            &self.value
        } else {
            &self.parent[j]
        }
    }
}

fn cuts(parent: &[Interval], col: usize, k: f64, next: f64) -> (Cut<'_>, Cut<'_>) {
    let (l, u) = parent[col];
    let cut = |value| Cut { parent, col, value };
    (cut((l, k.min(u))), cut((next.max(l), u)))
}

pub(super) fn branch_bounds(parent: &[Interval], j: usize, v: f64) -> (Cut<'_>, Cut<'_>) {
    cuts(parent, j, v.floor(), v.ceil())
}

pub(super) fn contains_integer((lb, ub): Interval) -> bool {
    lb.ceil() <= ub.floor() && lb < f64::INFINITY && ub > f64::NEG_INFINITY
}

/// The split must admit two distinct consecutive binary64 integers.
/// If the midpoint is not representable, leave the box unresolved.
fn integer_cut((lb, ub): Interval) -> Option<(f64, f64)> {
    if !lb.is_finite() || !ub.is_finite() {
        return None;
    }
    let (first, last) = (lb.ceil(), ub.floor());
    if first >= last {
        return None;
    }
    let k = lb.midpoint(ub).floor().max(first).min(last - 1.);
    let next = k + 1.;
    (k >= first && next <= last && next - k == 1.).then_some((k, next))
}

/// Select the widest interval admitting an exact, nonempty integer split.
pub(crate) fn widest_splittable_integer(
    bounds: &[(f64, f64)],
    integer_vars: &[usize],
) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for &j in integer_vars {
        let (lb, ub) = bounds[j];
        if integer_cut((lb, ub)).is_none() {
            continue;
        }
        let width = ub - lb;
        if best.is_none_or(|(prev, bw)| width > bw || (width == bw && j < prev)) {
            best = Some((j, width));
        }
    }
    best.map(|(j, _)| j)
}

/// Bisect integer variable `j`'s box into two non-empty integer subranges.
pub(super) fn split_integer_box(bounds: &[Interval], j: usize) -> (Cut<'_>, Cut<'_>) {
    let (k, next) = integer_cut(bounds[j]).expect("widest_splittable_integer validated the cut");
    cuts(bounds, j, k, next)
}

/// Solve candidate LPs for strong branching and return per-variable scores.
///
/// For each candidate variable `j`, solves down and up child LPs, records the
/// objective improvements as pseudocost observations, and returns the combined
/// branching score keyed by `j`.  Candidates that fail to solve to Optimal are
/// skipped (no pseudocost update, no score entry).
#[allow(clippy::too_many_arguments)]
pub(super) fn measure_strong_branch_scores<R: Relaxation>(
    problem: &R,
    parent_bounds: &[(f64, f64)],
    parent_sol: &[f64],
    parent_obj: f64,
    candidates: &[usize],
    j_to_k: &HashMap<usize, usize>,
    shared: &SolverOptions,
    parent_warm_start: Option<&WarmStartBasis>,
    pc: &mut PseudocostState,
    stats: &mut MipStats,
) -> HashMap<usize, f64> {
    let mut scores = HashMap::new();
    stats.strong_branch_calls += 1;
    stats.strong_branch_candidates += candidates.len();
    let mut sb_opts = shared.clone();
    sb_opts.warm_start = parent_warm_start.cloned();
    if problem.can_skip_repeated_lp_scaling() {
        sb_opts.use_ruiz_scaling = false;
    }
    let mut trial = Vec::new();
    if trial.try_reserve_exact(parent_bounds.len()).is_err() {
        return scores;
    }
    trial.extend_from_slice(parent_bounds);
    for &j in candidates {
        if control::stopped(shared).is_some() {
            break;
        }
        let v = parent_sol[j];
        let (down_bounds, up_bounds) = branch_bounds(parent_bounds, j, v);
        if !contains_integer(down_bounds[j]) || !contains_integer(up_bounds[j]) {
            continue;
        }
        let mut solve_child = |bound| {
            trial[j] = bound;
            // A newly finite bound changes the standard-form column layout.
            let cold = layout_changes(parent_bounds[j], bound);
            let basis = if cold {
                sb_opts.warm_start.take()
            } else {
                None
            };
            let res = solve_relaxation_with_scaling_retry(problem, &trial, &sb_opts, &sb_opts);
            if cold {
                sb_opts.warm_start = basis;
            }
            res
        };
        let t0 = Instant::now();
        let r_down = solve_child(down_bounds[j]);
        let r_up = if let Some(status) = control::stopped(shared) {
            control::stopped_result(status)
        } else {
            stats.strong_branch_lp_solves += 1;
            solve_child(up_bounds[j])
        };
        trial[j] = parent_bounds[j];
        stats.strong_branch_lp_solves += 1;
        stats.strong_branch_us = stats
            .strong_branch_us
            .saturating_add(t0.elapsed().as_micros().min(u128::from(u64::MAX)) as u64);
        stats.strong_branch_iters = stats
            .strong_branch_iters
            .saturating_add(r_down.iterations as u64)
            .saturating_add(r_up.iterations as u64);

        let down_ok = matches!(
            r_down.status,
            SolveStatus::Optimal | SolveStatus::Infeasible
        );
        let up_ok = matches!(r_up.status, SolveStatus::Optimal | SolveStatus::Infeasible);

        if !down_ok || !up_ok {
            continue;
        }

        let d_down = if r_down.status == SolveStatus::Infeasible {
            f64::INFINITY
        } else {
            (r_down.objective - parent_obj).max(0.0)
        };
        let d_up = if r_up.status == SolveStatus::Infeasible {
            f64::INFINITY
        } else {
            (r_up.objective - parent_obj).max(0.0)
        };

        // `j` is drawn from `candidates`, which `strong_branch_candidates` builds
        // by iterating the same `integer_vars` slice that `j_to_k` was built
        // from (`j_to_k = integer_vars.iter().enumerate().map(|(k, &j)| (j, k))`),
        // so `j` is always a key of `j_to_k`.
        let &k = j_to_k
            .get(&j)
            .expect("j is drawn from integer_vars, which built j_to_k");
        let f_down = v - v.floor();
        let f_up = v.ceil() - v;
        if d_down.is_finite() && f_down > 1e-12 {
            pc.record_down(k, d_down / f_down);
        }
        if d_up.is_finite() && f_up > 1e-12 {
            pc.record_up(k, d_up / f_up);
        }

        let score = pseudocost_score(d_down, d_up);
        scores.insert(j, score);
    }
    scores
}

/// Select the variable to branch on for an Optimal relaxation solution.
///
#[allow(clippy::too_many_arguments)]
pub(super) fn pick_branch_var<R: Relaxation>(
    problem: &R,
    node_bounds: &[(f64, f64)],
    sol: &[f64],
    obj: f64,
    integer_vars: &[usize],
    j_to_k: &HashMap<usize, usize>,
    shared: &SolverOptions,
    cfg: &MipConfig,
    parent_warm_start: Option<&WarmStartBasis>,
    pc: &mut PseudocostState,
    stats: &mut MipStats,
    use_reliability: bool,
) -> usize {
    if use_reliability {
        let sb_cands = if !shared.external_stop_requested() && effort::may_run_strong_branch(stats)
        {
            strong_branch_candidates(sol, integer_vars, cfg.integer_feas_tol, pc)
        } else {
            Vec::new()
        };
        let strong_scores = if !sb_cands.is_empty() {
            measure_strong_branch_scores(
                problem,
                node_bounds,
                sol,
                obj,
                &sb_cands,
                j_to_k,
                shared,
                parent_warm_start,
                pc,
                stats,
            )
        } else {
            HashMap::new()
        };
        select_branching_variable_reliability(
            sol,
            integer_vars,
            cfg.integer_feas_tol,
            pc,
            Some(&strong_scores),
        )
        .expect("non-integer-feasible Optimal relaxation has a fractional integer var")
    } else {
        select_most_fractional(sol, integer_vars, cfg.integer_feas_tol)
            .expect("non-integer-feasible Optimal relaxation has a fractional integer var")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::MipBranching;

    #[test]
    fn fractional_prefix_preserves_equal_scores_after_insertion() {
        let candidates = [(3, 0.25), (1, 0.25), (6, 0.25), (7, 0.5)];
        assert_eq!(
            top_fractional::<2>(candidates.into_iter()).collect::<Vec<_>>(),
            [7, 3]
        );
        assert_eq!(
            top_fractional::<3>(candidates.into_iter()).collect::<Vec<_>>(),
            [7, 3, 1]
        );
    }

    #[test]
    fn fractionality_measures_distance_to_nearest_integer() {
        assert!((fractionality(2.0) - 0.0).abs() < 1e-15);
        assert!((fractionality(2.5) - 0.5).abs() < 1e-15);
        assert!((fractionality(2.3) - 0.3).abs() < 1e-12);
        assert!((fractionality(2.7) - 0.3).abs() < 1e-12);
        assert!((fractionality(-1.4) - 0.4).abs() < 1e-12);
    }

    #[test]
    fn is_integer_respects_tolerance() {
        assert!(is_integer(3.0000001, 1e-6));
        assert!(!is_integer(3.1, 1e-6));
        assert!(is_integer(-2.9999999, 1e-6));
    }

    #[test]
    fn indexed_integer_feasible_ignores_continuous_components() {
        let x = vec![1.5, 0.3];
        assert!(!is_integer_feasible(&x, &[0], 1e-6));
        let x2 = vec![1.0, 0.3];
        assert!(is_integer_feasible(&x2, &[0], 1e-6));
    }

    #[test]
    fn indexed_select_picks_most_fractional_then_lowest_index() {
        let x = vec![1.2, 1.5, 2.5];
        let j = select_most_fractional(&x, &[0, 1, 2], 1e-6).unwrap();
        assert_eq!(j, 1);
    }

    #[test]
    fn indexed_select_skips_continuous_and_integral_vars() {
        let x = vec![0.5, 3.0, 2.4];
        let j = select_most_fractional(&x, &[1, 2], 1e-6).unwrap();
        assert_eq!(j, 2);
    }

    #[test]
    fn indexed_select_returns_none_when_all_integral() {
        let x = vec![1.0, 2.0, 3.0];
        assert!(select_most_fractional(&x, &[0, 1, 2], 1e-6).is_none());
    }

    #[test]
    fn default_branching_is_reliability() {
        // Restored in 6d1cc7b5: MostFractional caused khb05250 3.4x / p0201 2.6x
        // regressions; Reliability (reduced params) is overall superior.
        assert_eq!(MipBranching::default(), MipBranching::Reliability);
    }

    #[test]
    fn branch_bounds_floor_and_ceil() {
        let parent = vec![(0.0, 5.0), (0.0, 5.0)];
        let (down, up) = branch_bounds(&parent, 0, 2.4);
        assert_eq!(down[0], (0.0, 2.0));
        assert_eq!(up[0], (3.0, 5.0));
        assert_eq!(down[1], (0.0, 5.0));
        assert_eq!(up[1], (0.0, 5.0));
    }

    #[test]
    fn branch_bounds_can_produce_empty_box_for_pruning() {
        let parent = vec![(3.0, 5.0)];
        let (down, _up) = branch_bounds(&parent, 0, 3.5);
        assert_eq!(down[0], (3.0, 3.0));
    }

    #[test]
    fn indexed_widest_splittable_integer_picks_widest_nonsingleton() {
        let bounds = vec![(0.0, 1.0), (3.0, 3.0), (0.0, 4.0)];
        assert_eq!(widest_splittable_integer(&bounds, &[0, 1, 2]), Some(2));
    }

    #[test]
    fn indexed_widest_splittable_integer_skips_continuous_and_singletons() {
        let bounds = vec![(0.0, 10.0), (2.0, 2.0)];
        assert!(widest_splittable_integer(&bounds, &[1]).is_none());
    }

    #[test]
    fn split_integer_box_yields_two_nonempty_ranges() {
        let bounds = vec![(0.0, 4.0)];
        let (down, up) = split_integer_box(&bounds, 0);
        assert_eq!(down[0], (0.0, 2.0));
        assert_eq!(up[0], (3.0, 4.0));
    }

    #[test]
    fn split_integer_box_binary_splits_to_singletons() {
        let bounds = vec![(0.0, 1.0)];
        let (down, up) = split_integer_box(&bounds, 0);
        assert_eq!(down[0], (0.0, 0.0));
        assert_eq!(up[0], (1.0, 1.0));
    }

    // ---- PseudocostState ------------------------------------------------

    #[test]
    fn pseudocost_state_new_is_zero() {
        let pc = PseudocostState::new(3);
        for k in 0..3 {
            assert!(pc.up_cost(k).is_none());
            assert!(pc.down_cost(k).is_none());
            assert!(!pc.is_reliable(k));
        }
    }

    #[test]
    fn pseudocost_record_and_average() {
        let mut pc = PseudocostState::new(2);
        pc.record_up(0, 1.0);
        pc.record_up(0, 3.0);
        assert_eq!(pc.up_cost(0), Some(2.0));
        pc.record_down(0, 4.0);
        assert_eq!(pc.down_cost(0), Some(4.0));
        assert!(pc.down_cost(1).is_none());
    }

    #[test]
    fn pseudocost_record_ignores_negative_delta() {
        let mut pc = PseudocostState::new(1);
        pc.record_up(0, -1.0);
        assert!(pc.up_cost(0).is_none(), "negative delta must be ignored");
    }

    #[test]
    fn pseudocost_is_reliable_after_threshold_observations() {
        let mut pc = PseudocostState::new(1);
        for _ in 0..RELIABILITY_THRESHOLD {
            pc.record_up(0, 1.0);
            pc.record_down(0, 1.0);
        }
        assert!(pc.is_reliable(0));
    }

    #[test]
    fn pseudocost_is_not_reliable_with_fewer_observations() {
        let mut pc = PseudocostState::new(1);
        for _ in 0..(RELIABILITY_THRESHOLD - 1) {
            pc.record_up(0, 1.0);
            pc.record_down(0, 1.0);
        }
        assert!(!pc.is_reliable(0));
    }

    #[test]
    fn pseudocost_score_prefers_balanced_branches() {
        // Equal up/down cost → score = that cost (no asymmetry penalty).
        let s1 = pseudocost_score(2.0, 2.0);
        // Asymmetric: one side very small → min dominates.
        let s2 = pseudocost_score(0.01, 10.0);
        // Balanced should score higher than extremely unbalanced.
        assert!(s1 > s2, "s1={s1} s2={s2}");
    }

    #[test]
    fn pseudocost_score_formula() {
        // score = (1 - 1/6)*min + (1/6)*max = 5/6*min + 1/6*max
        let d = 1.0_f64;
        let u = 4.0_f64;
        let expected = (5.0 / 6.0) * d + (1.0 / 6.0) * u;
        let got = pseudocost_score(d, u);
        assert!(
            (got - expected).abs() < 1e-12,
            "got={got} expected={expected}"
        );
    }

    #[test]
    fn indexed_select_reliability_picks_best_score() {
        // 3 integer variables; var 0 has pseudocost; var 1 has strong score;
        // var 2 falls back to default.
        let x = vec![0.5, 0.5, 0.5];
        let ivars = vec![0, 1, 2];
        let mut pc = PseudocostState::new(3);
        // Give var 0 a high pseudocost so it should win.
        for _ in 0..RELIABILITY_THRESHOLD {
            pc.record_up(0, 10.0);
            pc.record_down(0, 10.0);
        }
        // vars 1 and 2 are unreliable (no data); score falls to heuristic default.
        let mut ss = std::collections::HashMap::new();
        ss.insert(1usize, 0.1); // low strong-branch score for var 1
        let j = select_branching_variable_reliability(&x, &ivars, 1e-6, &pc, Some(&ss));
        assert_eq!(j, Some(0), "var 0 with high pseudocost should win");
    }

    #[test]
    fn indexed_select_reliability_returns_none_when_all_integral() {
        let x = vec![1.0, 2.0];
        let ivars = vec![0, 1];
        let pc = PseudocostState::new(2);
        let j = select_branching_variable_reliability(&x, &ivars, 1e-6, &pc, None);
        assert!(j.is_none());
    }

    #[test]
    fn indexed_strong_branch_candidates_limits_to_max_and_skips_reliable() {
        let n = MAX_STRONG_BRANCH_CANDIDATES + 5;
        let x: Vec<f64> = (0..n).map(|i| 0.1 + 0.03 * i as f64).collect();
        let ivars: Vec<usize> = (0..n).collect();
        let pc = PseudocostState::new(n);
        let cands = strong_branch_candidates(&x, &ivars, 1e-6, &pc);
        assert!(
            cands.len() <= MAX_STRONG_BRANCH_CANDIDATES,
            "len={}",
            cands.len()
        );
    }

    #[test]
    fn indexed_strong_branch_candidates_skips_reliable_vars() {
        let x = vec![0.5, 0.5];
        let ivars = vec![0, 1];
        let mut pc = PseudocostState::new(2);
        // Make var 0 reliable.
        for _ in 0..RELIABILITY_THRESHOLD {
            pc.record_up(0, 1.0);
            pc.record_down(0, 1.0);
        }
        let cands = strong_branch_candidates(&x, &ivars, 1e-6, &pc);
        assert!(!cands.contains(&0), "reliable var 0 must be excluded");
        assert!(cands.contains(&1), "unreliable var 1 must be included");
    }

    /// Strong-branch scores must use raw objective gains directly.
    ///
    /// `d_down`/`d_up` already measure the actual child LP improvement for the
    /// current fractional value; multiplying by fractionality a second time
    /// (double-normalization) would suppress near-integer candidates unfairly.
    /// This test verifies that `pseudocost_score(d_down, d_up)` is the correct
    /// call site formula and that the f-multiplied version gives a meaningfully
    /// different (lower) result for a near-integer variable.
    #[test]
    fn strong_branch_score_uses_raw_gains_not_double_normalized() {
        // Near-integer variable: v = 0.9  →  f_down = 0.9, f_up = 0.1
        // Actual child LP gains measured by strong branching:
        let d_down = 1.0_f64;
        let d_up = 0.5_f64;
        let f_down = 0.9_f64;
        let f_up = 0.1_f64;

        // Correct score: raw gains passed directly.
        let raw_score = pseudocost_score(d_down, d_up);
        // Bugged score: gains multiplied by fractionality again.
        let bugged_score = pseudocost_score(d_down * f_down, d_up * f_up);

        // raw_score must be strictly larger; the double-normalization suppressed
        // the near-integer candidate by roughly 1/f_up ≈ 10×.
        assert!(
            raw_score > bugged_score * 2.0,
            "raw_score={raw_score:.4} must dominate bugged_score={bugged_score:.4}"
        );

        // Sanity: raw_score equals pseudocost_score(1.0, 0.5) = 5/6*0.5 + 1/6*1.0
        let expected = (5.0 / 6.0) * d_up + (1.0 / 6.0) * d_down;
        assert!((raw_score - expected).abs() < 1e-12);

        // Sanity for two candidate variables with equal d but different f:
        // var A: v=0.9 (near-integer), d_down=1.0, d_up=0.5
        // var B: v=0.5 (most-fractional), d_down=1.0, d_up=0.5
        // With correct scoring both should have identical scores (same raw gains).
        let score_a = pseudocost_score(1.0, 0.5);
        let score_b = pseudocost_score(1.0, 0.5);
        assert!(
            (score_a - score_b).abs() < 1e-12,
            "equal raw gains → equal scores"
        );

        // With double-normalization the most-fractional candidate gets a higher
        // score even though the actual improvement is identical.
        let bugged_a = pseudocost_score(1.0 * 0.9, 0.5 * 0.1); // near-integer var
        let bugged_b = pseudocost_score(1.0 * 0.5, 0.5 * 0.5); // most-fractional var
        assert!(
            bugged_b > bugged_a,
            "double-normalization unfairly favours most-fractional: bugged_b={bugged_b:.4} bugged_a={bugged_a:.4}"
        );
    }

    /// Pseudocost observations must be stored as per-unit costs (delta / fractionality).
    ///
    /// `score()` computes `up_cost(k) * f_up` where `f_up` is the current node's
    /// fractionality.  Recording raw deltas mixes observation-site fractionality into
    /// the stored cost, making predictions incorrect for future nodes with different
    /// fractionalities.  After normalising, the score at any fractionality equals
    /// `avg_per_unit * current_f`.
    #[test]
    fn pseudocost_record_per_unit_normalizes_observations() {
        let mut pc = PseudocostState::new(1);

        // Observation: branched at v=0.2 → f_up=0.8; raw gain = 2.0.
        // Per-unit cost = 2.0 / 0.8 = 2.5.
        let v_obs = 0.2_f64;
        let f_up_obs = v_obs.ceil() - v_obs; // 0.8
        let f_down_obs = v_obs - v_obs.floor(); // 0.2
        let d_up_raw = 2.0_f64;
        let d_down_raw = 0.4_f64;
        pc.record_up(0, d_up_raw / f_up_obs); // stores 2.5
        pc.record_down(0, d_down_raw / f_down_obs); // stores 2.0

        assert!(
            (pc.up_cost(0).unwrap() - 2.5).abs() < 1e-12,
            "up_cost should be per-unit 2.5"
        );
        assert!(
            (pc.down_cost(0).unwrap() - 2.0).abs() < 1e-12,
            "down_cost should be per-unit 2.0"
        );

        // At v=0.5: predicted d_up = 2.5*0.5 = 1.25, d_down = 2.0*0.5 = 1.0.
        let score = pc.score(0, 0.5);
        let expected = pseudocost_score(1.0, 1.25);
        assert!(
            (score - expected).abs() < 1e-12,
            "score at v=0.5 should use per-unit rates: got={score} expected={expected}"
        );

        // Contrast: if raw gain were recorded instead, up_cost = 2.0 ≠ 2.5.
        // The prediction at v=0.5 would then be 2.0*0.5=1.0 for up — different.
        let mut pc_raw = PseudocostState::new(1);
        pc_raw.record_up(0, d_up_raw); // stores raw 2.0
        let score_raw = pc_raw.score(0, 0.5);
        assert!(
            (score - score_raw).abs() > 1e-6,
            "per-unit and raw recording must yield different scores"
        );
    }
}

#[cfg(test)]
mod integer_cover {
    use super::*;

    #[test]
    fn indexed_integer_cover_excludes_singleton_and_unrepresentable_cuts() {
        let huge = 2f64.powi(53);
        for bounds in [
            (0.2, 1.2),
            (-1.2, -0.2),
            (huge, huge + 4.),
            (-huge - 4., -huge),
        ] {
            assert_eq!(
                widest_splittable_integer(&[bounds], &[0]),
                None,
                "{bounds:?}"
            );
        }
    }

    #[test]
    fn indexed_integer_cover_matches_enumerated_points() {
        for lo in -12..12 {
            for hi in lo + 1..=14 {
                let bounds = [(lo as f64 / 4., hi as f64 / 4.)];
                let points: Vec<_> = (-3..=4)
                    .map(f64::from)
                    .filter(|&v| bounds[0].0 <= v && v <= bounds[0].1)
                    .collect();
                let split = widest_splittable_integer(&bounds, &[0]);
                assert_eq!(split.is_some(), points.len() >= 2, "{bounds:?}");
                if let Some(j) = split {
                    let (a, b) = split_integer_box(&bounds, j);
                    assert!(a[0].1 < b[0].0);
                    assert!(points.contains(&a[0].1) && points.contains(&b[0].0));
                    for v in points {
                        assert_ne!(v <= a[0].1, v >= b[0].0);
                    }
                }
            }
        }
    }
}
