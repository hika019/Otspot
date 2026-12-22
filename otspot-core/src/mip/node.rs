//! MILP/MIQP branch-and-bound node.
//!
//! A node is one relaxation subproblem: the parent variable bounds tightened by
//! integer branching (`x_j <= floor(v)` / `x_j >= ceil(v)`). `lower_bound` is the
//! parent relaxation objective (a valid lower bound on every descendant, since
//! tightening bounds can only raise the minimum). `depth` is the branching depth.

use super::{branch::contains_integer, NodeAction};
use crate::options::WarmStartBasis;
use crate::problem::frontier::{Interval, NodeBounds};
use std::sync::Arc;

/// Per-variable `(lower, upper)` bounds for a relaxation subproblem.
pub(crate) type VarBounds = Vec<(f64, f64)>;

#[derive(Debug)]
pub(super) struct SharedBasis {
    generation: Arc<()>,
    pub(super) snapshot: WarmStartBasis,
}

#[derive(Debug, Clone)]
pub(crate) struct MipNode {
    generation: Arc<()>,
    /// Variable bounds for this subproblem's relaxation.
    pub var_bounds: NodeBounds,
    /// Lower bound inherited from the parent relaxation objective.
    pub lower_bound: f64,
    /// Branching depth (root = 0).
    pub depth: usize,
    /// LP basis for warm-starting the child LP. `None` at root, after MIQP
    /// nodes, or when the standard-form layout changes (bound-type mismatch).
    pub(super) warm_start: Option<Arc<SharedBasis>>,
    /// Variable (original index) branched on to reach this node. `None` at root.
    pub branch_var: Option<usize>,
    /// `true` = up branch (`x_j >= ceil(v)`), `false` = down branch.
    pub branch_up: bool,
    /// Parent relaxation LP objective; used for pseudocost update on arrival.
    pub parent_obj: f64,
    /// Parent solution value at `branch_var`; used to derive fractionality for
    /// per-unit pseudocost normalization. `0.0` when `branch_var` is `None`.
    pub branch_parent_val: f64,
    /// Differential node-propagation seed (issue 111): columns whose bounds
    /// differ between this node's bounds and the parent's *propagated* bounds
    /// (branch cut plus reduced-cost fixings taken at split time). `Some` for
    /// every branched/split child, `None` at the root and for nodes pushed
    /// without a recorded diff — `None` keeps the full-scan propagation path
    /// (see `presolve::tighten_bounds_at_node_diff`).
    pub prop_seed: Option<Vec<usize>>,
}

impl MipNode {
    /// Attach a differential-propagation seed (builder style, see
    /// [`MipNode::prop_seed`]).
    pub fn with_seed(mut self, seed: Vec<usize>) -> Self {
        self.prop_seed = Some(seed);
        self
    }

    pub fn root(var_bounds: VarBounds, lower_bound: f64) -> Self {
        Self {
            generation: Arc::new(()),
            var_bounds: var_bounds.into(),
            lower_bound,
            depth: 0,
            warm_start: None,
            branch_var: None,
            branch_up: false,
            parent_obj: f64::NEG_INFINITY,
            branch_parent_val: 0.0,
            prop_seed: None,
        }
    }

    pub fn child(&self, new_bounds: impl Into<NodeBounds>, lower_bound: f64) -> Self {
        self.child_warm(new_bounds, lower_bound, None)
    }

    fn child_warm(
        &self,
        new_bounds: impl Into<NodeBounds>,
        lower_bound: f64,
        warm_start: Option<Arc<SharedBasis>>,
    ) -> Self {
        Self {
            generation: self.generation.clone(),
            var_bounds: new_bounds.into(),
            lower_bound,
            depth: self.depth + 1,
            warm_start,
            branch_var: None,
            branch_up: false,
            parent_obj: f64::NEG_INFINITY,
            branch_parent_val: 0.0,
            prop_seed: None,
        }
    }

    fn child_branched(
        &self,
        new_bounds: impl Into<NodeBounds>,
        lower_bound: f64,
        warm_start: Option<Arc<SharedBasis>>,
        branch_var: usize,
        branch_up: bool,
        parent_obj: f64,
        branch_parent_val: f64,
    ) -> Self {
        Self {
            generation: self.generation.clone(),
            var_bounds: new_bounds.into(),
            lower_bound,
            depth: self.depth + 1,
            warm_start,
            branch_var: Some(branch_var),
            branch_up,
            parent_obj,
            branch_parent_val,
            prop_seed: None,
        }
    }
}

pub(super) fn layout_changes((l, u): Interval, (a, b): Interval) -> bool {
    l.is_finite() != a.is_finite() || u.is_finite() != b.is_finite() || (l == u) != (a == b)
}

impl MipNode {
    pub(super) fn basis(&self) -> Option<&WarmStartBasis> {
        self.warm_start
            .as_deref()
            .filter(|b| Arc::ptr_eq(&b.generation, &self.generation))
            .map(|b| &b.snapshot)
    }

    pub(super) fn apply_propagation(
        &mut self,
        next: VarBounds,
    ) -> Result<(), std::collections::TryReserveError> {
        if self.warm_start.is_some()
            && self
                .var_bounds
                .iter()
                .zip(&next)
                .any(|(&a, &b)| layout_changes(a, b))
        {
            self.warm_start = None;
        }
        self.var_bounds.update(next)
    }

    /// The model and standard-form policy are immutable within one search.
    /// Cut separation clears its result basis; RC fixes invalidate it too.
    pub(super) fn split(
        &self,
        j: usize,
        (down, up): (Interval, Interval),
        lb: f64,
        branch: Option<(f64, f64)>,
        basis: Option<WarmStartBasis>,
        fixed: Vec<usize>,
        end_dive: bool,
    ) -> NodeAction {
        // RC fixing can consume the proposed cut. Re-solve only when a
        // fix actually tightened this box; an unchanged box is unresolved.
        let single = match (contains_integer(down), contains_integer(up)) {
            (false, false) => return NodeAction::Skip { end_dive: true },
            (true, false) => Some((down, false)),
            (false, true) => Some((up, true)),
            (true, true) => None,
        };
        if let Some((interval, _)) = single {
            if self.var_bounds[j] == interval {
                if fixed.is_empty() {
                    return NodeAction::OpenLb {
                        node_lb: lb,
                        uncertain: true,
                        end_dive: true,
                    };
                }
                let child = self.child(self.var_bounds.clone(), lb).with_seed(fixed);
                return NodeAction::PushOne {
                    child: Box::new(child),
                    end_dive,
                };
            }
        }
        let Ok((left, right)) = self.var_bounds.split(j, down, up) else {
            return NodeAction::AllocationFailed;
        };
        let warm = basis.map(|snapshot| {
            Arc::new(SharedBasis {
                generation: self.generation.clone(),
                snapshot,
            })
        });
        let make = |bounds: NodeBounds, interval, up| {
            let mut seed = Vec::new();
            seed.try_reserve_exact(fixed.len() + 1).ok()?;
            seed.extend_from_slice(&fixed);
            if self.var_bounds[j] != interval {
                if let Err(k) = seed.binary_search(&j) {
                    seed.insert(k, j);
                }
            }
            let child = if let Some((obj, v)) = branch {
                let ws = warm
                    .as_ref()
                    .filter(|_| !layout_changes(self.var_bounds[j], interval))
                    .cloned();
                self.child_branched(bounds, lb, ws, j, up, obj, v)
            } else {
                self.child(bounds, lb)
            };
            Some(child.with_seed(seed))
        };
        if let Some((interval, is_up)) = single {
            let Some(child) = make(if is_up { right } else { left }, interval, is_up) else {
                return NodeAction::AllocationFailed;
            };
            return NodeAction::PushOne {
                child: Box::new(child),
                end_dive,
            };
        }
        let (Some(a), Some(b)) = (make(left, down, false), make(right, up, true)) else {
            return NodeAction::AllocationFailed;
        };
        NodeAction::PushChildren {
            children: Box::new((a, b)),
            end_dive,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_has_depth_zero() {
        let r = MipNode::root(vec![(0.0, 1.0), (0.0, 3.0)], -2.0);
        assert_eq!(r.depth, 0);
        assert_eq!(r.lower_bound, -2.0);
        assert_eq!(r.var_bounds.len(), 2);
    }

    #[test]
    fn child_increments_depth() {
        let r = MipNode::root(vec![(0.0, 3.0)], -2.0);
        let c = r.child(vec![(0.0, 1.0)], -1.0);
        assert_eq!(c.depth, 1);
        assert_eq!(c.var_bounds, vec![(0.0, 1.0)]);
        assert_eq!(c.lower_bound, -1.0);
    }
}

#[cfg(test)]
mod frontier_tests {
    use super::*;
    use crate::mip::{solve_mip_with_stats, NodeQueue, Relaxation};
    use crate::options::{MipConfig, SolverOptions};
    use crate::problem::{SolveStatus, SolverResult};
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn frontier_dive_keeps_sparse_siblings_and_rejects_stale_basis() {
        let mut root = MipNode::root(vec![(0., 4.); 32], 0.);
        let mut fixed = root.var_bounds.copy_values().unwrap();
        fixed[2] = (3., 3.);
        root.var_bounds.update(fixed).unwrap();
        let basis = WarmStartBasis {
            basis: vec![1],
            x_b: vec![1.],
        };
        let NodeAction::PushChildren { children, .. } = root.split(
            0,
            ((0., 1.), (2., 4.)),
            1.,
            Some((1., 1.5)),
            Some(basis),
            vec![],
            false,
        ) else {
            panic!("no children")
        };
        let (left, right) = *children;
        let mut q = NodeQueue::new();
        q.start_dive();
        q.push(left);
        q.push(right);
        drop(root);
        let right = q.pop().unwrap();
        q.end_dive();
        let mut left = q.pop().unwrap();
        assert!(!right.var_bounds.materialized() && !left.var_bounds.materialized());
        assert!(Arc::ptr_eq(
            right.warm_start.as_ref().unwrap(),
            left.warm_start.as_ref().unwrap()
        ));
        let mut other = MipNode::root(vec![(0., 4.); 32], 0.);
        other.warm_start = left.warm_start.clone();
        assert!(other.basis().is_none());
        let mut t = left.var_bounds.copy_values().unwrap();
        t[1] = (1., 1.);
        left.apply_propagation(t).unwrap();
        assert!(left.basis().is_none());
        assert!(right.basis().is_some());
        assert_eq!(
            right.var_bounds.restore().unwrap()[..3],
            [(2., 4.), (0., 4.), (3., 3.)]
        );
    }

    #[test]
    fn frontier_rc_seed_starts_at_the_propagated_parent() {
        let mut root = MipNode::root(vec![(0., 5.); 16], 0.);
        let mut propagated = root.var_bounds.copy_values().unwrap();
        propagated[4] = (1., 4.);
        root.apply_propagation(propagated).unwrap();
        let mut res = SolverResult {
            objective: 1.,
            solution: vec![0.; 16],
            reduced_costs: vec![0.; 16],
            ..Default::default()
        };
        res.solution[0] = 5.;
        res.reduced_costs[0] = -3.;
        res.reduced_costs[8] = 4.;
        let edits = crate::mip::rc_fixing::plan(&res, 3., &root.var_bounds, &[8, 0]).unwrap();
        let fixed = edits.iter().map(|e| e.0).collect();
        root.var_bounds.apply(edits).unwrap();
        let NodeAction::PushChildren { children, .. } = root.split(
            1,
            ((0., 1.), (2., 5.)),
            1.,
            Some((1., 1.5)),
            None,
            fixed,
            false,
        ) else {
            panic!("no children")
        };
        let (a, b) = *children;
        for (child, cut) in [(a, (0., 1.)), (b, (2., 5.))] {
            let mut expected = vec![(0., 5.); 16];
            expected[0] = (5., 5.);
            expected[1] = cut;
            expected[4] = (1., 4.);
            expected[8] = (0., 0.);
            assert_eq!(child.var_bounds.restore().unwrap(), expected);
            assert_eq!(child.prop_seed, Some(vec![0, 1, 8]));
        }
    }

    struct Unsolved {
        interval: [Interval; 1],
        cancel: bool,
    }
    impl Relaxation for Unsolved {
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[Interval] {
            &self.interval
        }
        fn solve(&self, bounds: &[Interval], opts: &SolverOptions) -> SolverResult {
            assert_eq!(bounds, self.interval);
            if self.cancel {
                opts.cancel_flag
                    .as_ref()
                    .unwrap()
                    .store(true, Ordering::Release);
            }
            SolverResult {
                status: SolveStatus::MaxIterations,
                ..Default::default()
            }
        }
    }

    #[test]
    fn frontier_interrupted_or_unsplittable_box_is_never_a_proof() {
        let huge = 2_f64.powi(53);
        for (interval, cancel, reject, expected) in [
            ((0.2, 1.2), false, false, SolveStatus::MaxIterations),
            ((huge, huge + 4.), false, false, SolveStatus::MaxIterations),
            ((0., 4.), true, false, SolveStatus::Timeout),
            ((0., 4.), false, true, SolveStatus::ResourceExhausted),
        ] {
            crate::problem::frontier::FAIL_RESTORE.with(|f| f.set(reject));
            let opts = SolverOptions {
                cancel_flag: Some(Arc::new(AtomicBool::new(false))),
                ..Default::default()
            };
            let (r, _) = solve_mip_with_stats(
                &Unsolved {
                    interval: [interval],
                    cancel,
                },
                &opts,
                &MipConfig::default(),
            );
            assert_eq!(r.status, expected);
            assert!(r.bound_gap_cert.is_none());
        }
    }
}

#[cfg(test)]
mod one_sided_tests {
    use super::*;
    use crate::mip::{solve_mip_core, Relaxation};
    use crate::options::{MipBranching, MipConfig, SolverOptions};
    use crate::problem::{SolveStatus, SolverResult};
    use std::cell::RefCell;

    struct SingleInteger {
        seen: RefCell<Vec<Interval>>,
    }
    impl Relaxation for SingleInteger {
        fn integer_vars(&self) -> &[usize] {
            &[0]
        }
        fn num_vars(&self) -> usize {
            1
        }
        fn root_bounds(&self) -> &[Interval] {
            &[(0.2, 1.2)]
        }
        fn solve(&self, bounds: &[Interval], _: &SolverOptions) -> SolverResult {
            let (l, u) = bounds[0];
            assert!(l.ceil() <= u.floor(), "no integer point in {bounds:?}");
            self.seen.borrow_mut().push(bounds[0]);
            SolverResult {
                status: SolveStatus::Optimal,
                objective: l,
                solution: vec![l],
                reduced_costs: vec![1.],
                ..Default::default()
            }
        }
    }

    fn solve_one_sided(branching: MipBranching, fix: bool) -> Vec<Interval> {
        let m = SingleInteger {
            seen: RefCell::new(Vec::new()),
        };
        let cfg = MipConfig {
            branching,
            rens_enabled: false,
            rins_enabled: false,
            local_branching_enabled: false,
            ..Default::default()
        };
        let incumbent = fix.then(|| SolverResult {
            status: SolveStatus::Optimal,
            objective: 1.,
            solution: vec![1.],
            ..Default::default()
        });
        let (result, stats) =
            solve_mip_core(&m, &SolverOptions::default(), &cfg, vec![true], incumbent);
        assert_eq!(result.status, SolveStatus::Optimal);
        assert_eq!(result.solution, [1.]);
        assert_eq!(stats.nodes_processed, 2);
        m.seen.into_inner()
    }
    #[test]
    fn one_sided_trusted_split_omits_empty_sibling() {
        assert_eq!(
            solve_one_sided(MipBranching::MostFractional, false),
            [(0.2, 1.2), (1., 1.2)]
        );
    }
    #[test]
    fn one_sided_strong_branch_skips_empty_trial() {
        assert_eq!(
            solve_one_sided(MipBranching::Reliability, false),
            [(0.2, 1.2), (1., 1.2)]
        );
    }
    #[test]
    fn one_sided_rc_fix_resolves_the_only_remaining_point() {
        assert_eq!(
            solve_one_sided(MipBranching::Reliability, true),
            [(0.2, 1.2), (1., 1.)]
        );
    }
}

#[test]
fn frontier_ruiz_toggle_recomputes_basic_values_and_checks_feasibility() {
    use crate::lp::solve_lp_with;
    use crate::options::{SimplexMethod, SolverOptions};
    use crate::problem::{ConstraintType, LpProblem, SolveStatus};
    use otspot_num::sparse::CscMatrix;
    // min -x, 128x <= 192. Moving the lower bound from zero to
    // one changes the shifted basic value; moving to two is infeasible.
    for ub in [4., f64::INFINITY] {
        let mut lp = LpProblem::new_general(
            vec![-1.],
            CscMatrix::from_triplets(&[0], &[0], &[128.], 1, 1).unwrap(),
            vec![192.],
            vec![ConstraintType::Le],
            vec![(0., ub)],
            None,
        )
        .unwrap();
        for scaled in [true, false] {
            lp.bounds[0].0 = 0.;
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: scaled,
                simplex_method: SimplexMethod::DualAdvanced,
                recover_warm_start_basis: true,
                ..Default::default()
            };
            let parent = solve_lp_with(&lp, &opts);
            assert_eq!(parent.status, SolveStatus::Optimal);
            let mut ws = parent.warm_start_basis.unwrap();
            ws.x_b.fill(1e12);
            opts.warm_start = Some(ws);
            opts.use_ruiz_scaling = !scaled;
            lp.bounds[0].0 = 1.;
            let child = solve_lp_with(&lp, &opts);
            assert_eq!(child.status, SolveStatus::Optimal);
            assert!((child.solution[0] - 1.5).abs() < 1e-8 && (child.objective + 1.5).abs() < 1e-8);
            lp.bounds[0].0 = 2.;
            assert_eq!(solve_lp_with(&lp, &opts).status, SolveStatus::Infeasible);
        }
    }
}
