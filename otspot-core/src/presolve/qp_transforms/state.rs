//! QP presolve types: status enum, postsolve metadata, and the public result struct.

use crate::qp::QpProblem;
use otspot_num::linalg::ruiz::RuizScaler;

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QpPresolveStatus {
    Feasible,
    Infeasible,
    Unbounded,
}

#[derive(Debug, Clone)]
pub(crate) enum QpPostsolveStep {
    FixedVar {
        idx: usize,
        val: f64,
    },
    /// Singleton Eq row `A[i,j]·x[j] = b[i]`; `row` lets postsolve recover `y[row]`.
    SingletonRow {
        row: usize,
        col: usize,
        val: f64,
    },
    /// Singleton Le/Ge row `A[i,j]·x[j] ≤/≥ b[i]` absorbed into variable bounds.
    /// `ct` is Le or Ge for dual sign recovery.
    SingletonIneqToBound {
        row: usize,
        col: usize,
        ct: crate::problem::ConstraintType,
    },
    EmptyCol {
        idx: usize,
        val: f64,
    },
    /// Per-row scaling factor used to unscale the dual after large-coefficient rescaling.
    LargeCoeffRowScale {
        row_scales: Vec<f64>,
    },
}

pub(crate) struct QpPostsolveStack {
    pub(crate) steps: Vec<QpPostsolveStep>,
}

impl QpPostsolveStack {
    pub(crate) fn new() -> Self {
        Self { steps: Vec::new() }
    }
    pub(crate) fn push(&mut self, step: QpPostsolveStep) {
        self.steps.push(step);
    }
}

pub struct QpPresolveResult {
    pub reduced: QpProblem,
    /// orig col index → reduced col index (None = removed).
    pub col_map: Vec<Option<usize>>,
    pub col_map_inv: Vec<usize>,
    /// orig row index → reduced row index (None = removed).
    pub row_map: Vec<Option<usize>>,
    pub obj_offset: f64,
    pub q_linear_adjust: Vec<f64>,
    pub(crate) postsolve_stack: QpPostsolveStack,
    pub was_reduced: bool,
    pub orig_num_vars: usize,
    pub orig_num_constraints: usize,
    pub presolve_status: QpPresolveStatus,
    pub is_diagonal_q: bool,
    /// Number of independent variable blocks (1 = not separable).
    pub block_components: usize,
    pub ruiz_scaler: Option<RuizScaler>,
    pub(crate) substituted_rows: Vec<bool>,
    /// Move the pre-scaling constraints into Phase 2 for exact rank proofs.
    pub(crate) rank_source: Option<(otspot_num::sparse::CscMatrix, Vec<f64>)>,
    /// `true` when phase-1's fixpoint loop exhausted `presolve_max_pass`
    /// passes without reaching a stable fixpoint. `reduced` is valid either
    /// way — this only flags that further passes might have reduced it more.
    /// Always `false` for phase-2 results (a separate, non-iterative pass).
    pub pass_limit_hit: bool,
}

impl QpPresolveResult {
    pub fn no_reduction(prob: &QpProblem) -> Self {
        let n = prob.num_vars;
        let m = prob.num_constraints;
        QpPresolveResult {
            reduced: prob.clone(),
            col_map: (0..n).map(Some).collect(),
            col_map_inv: (0..n).collect(),
            row_map: (0..m).map(Some).collect(),
            obj_offset: prob.obj_offset,
            q_linear_adjust: vec![0.0; n],
            postsolve_stack: QpPostsolveStack::new(),
            was_reduced: false,
            orig_num_vars: n,
            orig_num_constraints: m,
            presolve_status: QpPresolveStatus::Feasible,
            is_diagonal_q: false,
            block_components: 1,
            ruiz_scaler: None,
            substituted_rows: Vec::new(),
            rank_source: None,
            pass_limit_hit: false,
        }
    }

    pub fn infeasible(prob: &QpProblem) -> Self {
        let mut r = Self::no_reduction(prob);
        r.presolve_status = QpPresolveStatus::Infeasible;
        r
    }

    pub fn unbounded(prob: &QpProblem) -> Self {
        let mut r = Self::no_reduction(prob);
        r.presolve_status = QpPresolveStatus::Unbounded;
        r
    }
}

/// Mutable working state threaded through every step. Owned values (not
/// references) so steps can mutate without lifetime gymnastics.
pub(super) struct Workspace {
    pub(super) c: Vec<f64>,
    pub(super) b: Vec<f64>,
    pub(super) c_comp: Vec<f64>,
    pub(super) substituted_rows: Vec<bool>,
    pub(super) b_comp: Vec<f64>,
    pub(super) bounds: Vec<(f64, f64)>,
    pub(super) removed_cols: Vec<bool>,
    pub(super) removed_rows: Vec<bool>,
    pub(super) obj_offset: f64,
    pub(super) obj_offset_comp: f64,
    pub(super) postsolve_stack: QpPostsolveStack,
    pub(super) row_entries: Vec<Vec<(usize, f64)>>,
}

impl Workspace {
    #[cfg(test)]
    pub(super) fn from_problem(prob: &QpProblem) -> Self {
        Self::from_problem_controlled(prob, &crate::SolverOptions::default()).unwrap()
    }

    pub(super) fn from_problem_controlled(
        prob: &QpProblem,
        opts: &crate::SolverOptions,
    ) -> Option<Self> {
        /// Check for cancellation at least once per page of adjacency data.
        const POLL: usize = 4096 / size_of::<(usize, f64)>();
        let n = prob.num_vars;
        let m = prob.num_constraints;

        let mut counts = vec![0usize; m];
        for (idx, &row) in prob.a.row_ind().iter().enumerate() {
            if idx.is_multiple_of(POLL) && opts.external_stop_requested() {
                return None;
            }
            counts[row] += 1;
        }
        let mut row_entries: Vec<_> = counts.into_iter().map(Vec::with_capacity).collect();
        for j in 0..n {
            if j.is_multiple_of(POLL) && opts.external_stop_requested() {
                return None;
            }
            let start = prob.a.col_ptr()[j];
            let end = prob.a.col_ptr()[j + 1];
            for idx in start..end {
                if idx.is_multiple_of(POLL) && opts.external_stop_requested() {
                    return None;
                }
                let row = prob.a.row_ind()[idx];
                row_entries[row].push((j, prob.a.values()[idx]));
            }
        }

        Some(Self {
            c: prob.c.clone(),
            b: prob.b.clone(),
            c_comp: vec![0.0; n],
            substituted_rows: vec![false; m],
            b_comp: vec![0.0; m],
            bounds: prob.bounds.clone(),
            removed_cols: vec![false; n],
            removed_rows: vec![false; m],
            obj_offset: prob.obj_offset,
            obj_offset_comp: 0.0,
            postsolve_stack: QpPostsolveStack::new(),
            row_entries,
        })
    }
}
