//! Per-worker storage for repeated changes to the original variable box.
//! A session borrows exactly one immutable model. Solvers see a shared
//! reference only and rebuild derived coordinates and factors on each call.

use super::{ConstraintType, CscMatrix, MipConfig, Relaxation, SolverOptions, SolverResult};
use crate::problem::node_model::NodeModel;
use crate::{problem::LpProblem, qp::QpProblem};
use std::time::Instant;

type Bounds = [(f64, f64)];

pub(crate) enum WorkerModel<'a> {
    Lp(NodeModel<'a, LpProblem>),
    Qp(NodeModel<'a, QpProblem>),
    Custom,
}

pub(crate) struct Session<'a, R> {
    source: &'a R,
    model: WorkerModel<'a>,
}

impl<'a, R: Relaxation> Session<'a, R> {
    pub(crate) fn new(source: &'a R) -> Self {
        Self {
            source,
            model: source.worker_model(),
        }
    }
}

impl<R: Relaxation> Relaxation for Session<'_, R> {
    fn solve(&self, bounds: &Bounds, opts: &SolverOptions) -> SolverResult {
        match &self.model {
            WorkerModel::Lp(lp) => lp.with_bounds(bounds, |m| crate::lp::solve_lp_with(m, opts)),
            WorkerModel::Qp(qp) => {
                if let Some(result) = super::problem::solve_fixed_point(qp.root(), bounds) {
                    return result;
                }
                qp.with_bounds(bounds, |m| crate::qp::solve_qp_with(m, opts))
            }
            WorkerModel::Custom => self.source.solve(bounds, opts),
        }
    }

    fn separate_tree_cuts(
        &self,
        bounds: &Bounds,
        res: &SolverResult,
        mask: &[bool],
        opts: &SolverOptions,
        depth: usize,
        node_index: usize,
        max_iters: u64,
    ) -> (Option<SolverResult>, u64, u64, bool) {
        if let WorkerModel::Lp(lp) = &self.model {
            lp.with_bounds(bounds, |m| {
                super::cuts::separate_tree_cuts(m, mask, opts, res, depth, node_index, max_iters)
            })
        } else {
            self.source
                .separate_tree_cuts(bounds, res, mask, opts, depth, node_index, max_iters)
        }
    }

    fn num_vars(&self) -> usize {
        self.source.num_vars()
    }
    fn root_bounds(&self) -> &Bounds {
        self.source.root_bounds()
    }
    fn integer_vars(&self) -> &[usize] {
        self.source.integer_vars()
    }
    fn skip_node_presolve(&self) -> bool {
        self.source.skip_node_presolve()
    }
    fn can_skip_repeated_lp_scaling(&self) -> bool {
        self.source.can_skip_repeated_lp_scaling()
    }
    fn propagation_data(&self) -> Option<(&CscMatrix, &[f64], &[ConstraintType])> {
        self.source.propagation_data()
    }

    // Recursive heuristics always start from the immutable root.
    fn run_rins(
        &self,
        x_lp: &[f64],
        x_inc: &[f64],
        cfg: &MipConfig,
        deadline: &Option<Instant>,
        iter_budget: u64,
        opts: &SolverOptions,
    ) -> (Option<SolverResult>, u64, u64) {
        self.source
            .run_rins(x_lp, x_inc, cfg, deadline, iter_budget, opts)
    }
    fn run_rens(
        &self,
        x_lp: &[f64],
        cfg: &MipConfig,
        deadline: &Option<Instant>,
        iter_budget: u64,
        opts: &SolverOptions,
    ) -> (Option<SolverResult>, u64, u64) {
        self.source.run_rens(x_lp, cfg, deadline, iter_budget, opts)
    }
    fn run_local_branching(
        &self,
        x_inc: &[f64],
        cfg: &MipConfig,
        deadline: &Option<Instant>,
        iter_budget: u64,
        opts: &SolverOptions,
    ) -> (Option<SolverResult>, u64, u64) {
        self.source
            .run_local_branching(x_inc, cfg, deadline, iter_budget, opts)
    }
}

#[cfg(test)]
mod tests;
