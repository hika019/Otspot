//! MILP / MIQP problem definitions.
//!
//! A MILP/MIQP is a continuous LP/QP **relaxation** plus a set of variables
//! constrained to integer values. We deliberately wrap the existing
//! [`LpProblem`] / [`QpProblem`] rather than adding an integrality field to them:
//! the continuous solvers stay untouched (zero regression surface), and each
//! branch-and-bound node solves the relaxation by swapping `bounds` — the same
//! mechanism the spatial QP B&B already uses for box subproblems.

use super::session::{Session, WorkerModel};
use super::Relaxation;
use crate::options::SolverOptions;
use crate::problem::{ConstraintType, LpProblem, SolveStatus, SolverResult};
use crate::qp::QpProblem;
use crate::tolerances::{FIXED_POINT_FEAS_TOL, INT_ROUND_TOL};
use otspot_num::linalg::ldl::{is_csc_symmetric, is_q_certified_psd, is_q_psd_by_cholesky};

/// Construction error for [`MilpProblem`] / [`MiqpProblem`].
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum MipProblemError {
    /// An integer-variable index is out of range for the relaxation.
    InvalidIntegerVar { index: usize, num_vars: usize },
}

impl std::fmt::Display for MipProblemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MipProblemError::InvalidIntegerVar { index, num_vars } => write!(
                f,
                "integer variable index {} out of range (num_vars = {})",
                index, num_vars
            ),
        }
    }
}

impl std::error::Error for MipProblemError {}

/// Sort, de-duplicate and range-check the integer-variable index set.
fn normalize_integer_vars(
    mut integer_vars: Vec<usize>,
    num_vars: usize,
) -> Result<Vec<usize>, MipProblemError> {
    integer_vars.sort_unstable();
    integer_vars.dedup();
    if let Some(&j) = integer_vars.last() {
        if j >= num_vars {
            return Err(MipProblemError::InvalidIntegerVar { index: j, num_vars });
        }
    }
    Ok(integer_vars)
}

/// Mixed-Integer Linear Program: minimize `c^T x` over the [`LpProblem`]
/// feasible region with `x[j]` integral for every `j` in `integer_vars`.
#[derive(Debug, Clone)]
pub struct MilpProblem {
    /// Continuous LP relaxation (objective, constraints, bounds).
    pub lp: LpProblem,
    /// Sorted, de-duplicated indices of variables required to be integral.
    pub integer_vars: Vec<usize>,
}

impl MilpProblem {
    /// Build a MILP from an LP relaxation and the integer-variable indices.
    ///
    /// `integer_vars` is sorted and de-duplicated. An empty set is permitted and
    /// means the problem is a plain LP (the solver falls back to the LP path).
    pub fn new(lp: LpProblem, integer_vars: Vec<usize>) -> Result<Self, MipProblemError> {
        let integer_vars = normalize_integer_vars(integer_vars, lp.num_vars)?;
        Ok(Self { lp, integer_vars })
    }

    /// Number of decision variables.
    pub fn num_vars(&self) -> usize {
        self.lp.num_vars
    }
}

impl Relaxation for MilpProblem {
    fn worker_model(&self) -> WorkerModel<'_> {
        WorkerModel::Lp((&self.lp).into())
    }
    fn num_vars(&self) -> usize {
        self.lp.num_vars
    }
    fn root_bounds(&self) -> &[(f64, f64)] {
        &self.lp.bounds
    }
    fn integer_vars(&self) -> &[usize] {
        &self.integer_vars
    }
    fn solve(&self, bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
        Session::new(self).solve(bounds, opts)
    }
    fn skip_node_presolve(&self) -> bool {
        true
    }
    fn can_skip_repeated_lp_scaling(&self) -> bool {
        true
    }
    fn propagation_data(
        &self,
    ) -> Option<(
        &otspot_num::sparse::CscMatrix,
        &[f64],
        &[crate::problem::ConstraintType],
    )> {
        Some((&self.lp.a, &self.lp.b, &self.lp.constraint_types))
    }
    fn separate_tree_cuts(
        &self,
        bounds: &[(f64, f64)],
        res: &SolverResult,
        mask: &[bool],
        opts: &SolverOptions,
        depth: usize,
        node_index: usize,
        max_iters: u64,
    ) -> (Option<SolverResult>, u64, u64, bool) {
        Session::new(self).separate_tree_cuts(bounds, res, mask, opts, depth, node_index, max_iters)
    }
    fn run_rins(
        &self,
        x_lp: &[f64],
        x_inc: &[f64],
        cfg: &crate::options::MipConfig,
        deadline: &Option<std::time::Instant>,
        iter_budget: u64,
        opts: &crate::options::SolverOptions,
    ) -> (Option<crate::problem::SolverResult>, u64, u64) {
        if !cfg.rins_enabled {
            return (None, 0, 0);
        }
        crate::mip::heuristics::rins::run_rins(self, x_lp, x_inc, cfg, deadline, iter_budget, opts)
    }
    fn run_rens(
        &self,
        x_lp: &[f64],
        cfg: &crate::options::MipConfig,
        deadline: &Option<std::time::Instant>,
        iter_budget: u64,
        opts: &crate::options::SolverOptions,
    ) -> (Option<crate::problem::SolverResult>, u64, u64) {
        if !cfg.rens_enabled {
            return (None, 0, 0);
        }
        crate::mip::heuristics::rens::run_rens(self, x_lp, cfg, deadline, iter_budget, opts)
    }
    fn run_local_branching(
        &self,
        x_inc: &[f64],
        cfg: &crate::options::MipConfig,
        deadline: &Option<std::time::Instant>,
        iter_budget: u64,
        opts: &crate::options::SolverOptions,
    ) -> (Option<crate::problem::SolverResult>, u64, u64) {
        if !cfg.local_branching_enabled {
            return (None, 0, 0);
        }
        crate::mip::heuristics::local_branching::run_local_branching(
            self,
            x_inc,
            cfg,
            deadline,
            iter_budget,
            opts,
        )
    }
}

/// Mixed-Integer **convex** Quadratic Program: minimize `1/2 x^T Q x + c^T x`
/// over the [`QpProblem`] feasible region with `x[j]` integral for every `j` in
/// `integer_vars`. Only convex (`Q` PSD) instances are in scope — see
/// [`MiqpProblem::is_convex`].
#[derive(Debug, Clone)]
pub struct MiqpProblem {
    /// Continuous QP relaxation (objective, constraints, bounds).
    pub qp: QpProblem,
    /// Sorted, de-duplicated indices of variables required to be integral.
    pub integer_vars: Vec<usize>,
}

impl MiqpProblem {
    /// Build an MIQP from a QP relaxation and the integer-variable indices.
    ///
    /// Convexity is **not** enforced here; [`solve_miqp`] calls [`MiqpProblem::is_convex`]
    /// and rejects non-PSD `Q`. `integer_vars` is sorted and de-duplicated; an empty
    /// set means a plain QP (the solver falls back to the QP path).
    ///
    /// [`solve_miqp`]: crate::solve_miqp
    pub fn new(qp: QpProblem, integer_vars: Vec<usize>) -> Result<Self, MipProblemError> {
        let integer_vars = normalize_integer_vars(integer_vars, qp.num_vars)?;
        Ok(Self { qp, integer_vars })
    }

    /// Number of decision variables.
    pub fn num_vars(&self) -> usize {
        self.qp.num_vars
    }

    /// Whether the continuous relaxation is convex: `Q` positive semidefinite
    /// **and** every quadratic constraint convex (`<=` with PSD matrix, `>=`
    /// with NSD matrix; a quadratic equality is always nonconvex). The QP
    /// relaxation is a valid lower bound only when this holds; a non-convex
    /// MIQP/MIQCP is out of scope.
    pub fn is_convex(&self) -> bool {
        if !is_q_psd_by_cholesky(&self.qp.q) {
            return false;
        }
        self.qp
            .quadratic_constraints
            .iter()
            .zip(&self.qp.constraint_types)
            .all(|(qc, &ct)| {
                if qc.nnz() == 0 {
                    return true;
                }
                let p = crate::conic::qcqp_matrix_to_csc(qc);
                if !is_csc_symmetric(&p) {
                    return false;
                }
                match ct {
                    ConstraintType::Le => is_q_psd_by_cholesky(&p),
                    ConstraintType::Ge => is_q_psd_by_cholesky(&p.scale_values(-1.0)),
                    ConstraintType::Eq => false,
                }
            })
    }

    /// Per-row soundness mask for root linear bound propagation (`tighten_bounds_linear`).
    ///
    /// Returns `None` when `quadratic_constraints` is empty (pure MIQP: every row is
    /// linear and safe to propagate with zero overhead). Otherwise returns `Some(mask)`
    /// where `mask[k]` is `true` iff `a_k^T x {<=,>=,=} b_k` is a mathematically
    /// certified necessary condition for row `k`:
    /// - linear rows (`qc.nnz() == 0` or all stored values zero): always `true`,
    /// - quadratic `Le` row: `is_q_certified_psd(&Q_k)` (zero positive shift),
    /// - quadratic `Ge` row: `is_q_certified_psd(&(-Q_k))`,
    /// - quadratic `Eq` row: `false`.
    pub(crate) fn root_propagation_row_mask(&self) -> Option<Vec<bool>> {
        if self.qp.quadratic_constraints.is_empty() {
            return None;
        }
        let mask = self
            .qp
            .quadratic_constraints
            .iter()
            .zip(&self.qp.constraint_types)
            .map(|(qc, &ct)| {
                if qc.nnz() == 0 {
                    return true;
                }
                let p = crate::conic::qcqp_matrix_to_csc(qc);
                if p.nnz() == 0 {
                    return true;
                }
                match ct {
                    ConstraintType::Le => is_q_certified_psd(&p),
                    ConstraintType::Ge => is_q_certified_psd(&p.scale_values(-1.0)),
                    ConstraintType::Eq => false,
                }
            })
            .collect();
        Some(mask)
    }
}

impl Relaxation for MiqpProblem {
    fn worker_model(&self) -> WorkerModel<'_> {
        WorkerModel::Qp((&self.qp).into())
    }
    fn num_vars(&self) -> usize {
        self.qp.num_vars
    }
    fn root_bounds(&self) -> &[(f64, f64)] {
        &self.qp.bounds
    }
    fn integer_vars(&self) -> &[usize] {
        &self.integer_vars
    }
    fn solve(&self, bounds: &[(f64, f64)], opts: &SolverOptions) -> SolverResult {
        Session::new(self).solve(bounds, opts)
    }
    /// Node bound propagation over the linear rows, independent of `Q` (issue 131).
    ///
    /// Propagation reads only `A x {<=,>=,=} b` plus the node box, so it is
    /// objective-independent: every removed value is excluded by a linear row
    /// exactly as for MILP, and the node's integer-feasible set (hence the
    /// QP relaxation's validity as a lower bound) is unchanged — sound side
    /// only, capped semantics, both inherited from the #111 worklist.
    ///
    /// A QCQP row (`quadratic_constraints[k]` with a quadratic term) is **not**
    /// a linear row: `a_k^T x {<=,>=,=} b_k` need not hold at a feasible point
    /// once its `1/2 x^T Q_k x` term is accounted for, so propagating its
    /// linear part would be unsound. Instances containing any such row keep
    /// `None` (no node propagation); pure-MIQP instances (all rows linear)
    /// share the MILP infrastructure. The matrix/rhs/types are immutable for
    /// the whole search, satisfying the [`Relaxation::propagation_data`]
    /// contract. The gate tests stored-entry counts (`nnz`), so a row with a
    /// stored-but-zero triplet also keeps `None` — conservative, sound side.
    ///
    /// [`Relaxation::propagation_data`]: super::Relaxation::propagation_data
    fn propagation_data(
        &self,
    ) -> Option<(
        &otspot_num::sparse::CscMatrix,
        &[f64],
        &[crate::problem::ConstraintType],
    )> {
        if self.qp.quadratic_constraints.iter().any(|qc| qc.nnz() != 0) {
            return None;
        }
        Some((&self.qp.a, &self.qp.b, &self.qp.constraint_types))
    }
}

/// `1/2 x'Q_k x` for one QCQP constraint's symmetrized COO triplets.
fn qcqp_quad_term(qc: &crate::qp::QcqpMatrix, x: &[f64]) -> f64 {
    0.5 * qc
        .triplets
        .iter()
        .map(|&(i, j, v)| v * x[i] * x[j])
        .sum::<f64>()
}

pub(super) fn fixed_box(bounds: &[(f64, f64)]) -> bool {
    bounds.iter().all(|&(l, u)| u - l <= INT_ROUND_TOL)
}

/// Solve the relaxation when **every** variable is fixed to a point (zero-width
/// box). The QP IPM cannot (no interior), so evaluate the single candidate `x`
/// directly: check constraint feasibility (including any quadratic terms), then
/// return its exact objective `1/2 x'Qx + c'x + offset`. Returns `None` when any
/// variable is still free (the IPM handles those, including partially-fixed boxes).
pub(super) fn solve_fixed_point(qp: &QpProblem, bounds: &[(f64, f64)]) -> Option<SolverResult> {
    // INT_ROUND_TOL: a fixed variable has width 0; this small tolerance guards float round-off.
    if !fixed_box(bounds) {
        return None;
    }
    // Empty box (lower meaningfully above upper) → infeasible subproblem.
    if bounds.iter().any(|&(l, u)| l - u > INT_ROUND_TOL) {
        return Some(SolverResult::infeasible());
    }
    let x: Vec<f64> = bounds.iter().map(|&(l, u)| 0.5 * (l + u)).collect();

    if qp.num_constraints > 0 {
        let lhs = match qp.a.mat_vec_mul(&x) {
            Ok(v) => v,
            Err(_) => return Some(SolverResult::numerical_error()),
        };
        let has_qc = !qp.quadratic_constraints.is_empty();
        for (k, ((&lin_k, &ct), &b_k)) in
            lhs.iter().zip(&qp.constraint_types).zip(&qp.b).enumerate()
        {
            // Full QCQP row k: 1/2 x'Q_k x + a_k'x {<=,=,>=} b_k.
            let lhs_k = lin_k
                + if has_qc {
                    qcqp_quad_term(&qp.quadratic_constraints[k], &x)
                } else {
                    0.0
                };
            if !lhs_k.is_finite() {
                return Some(SolverResult::numerical_error());
            }
            let feasible = match ct {
                ConstraintType::Le => lhs_k <= b_k + FIXED_POINT_FEAS_TOL,
                ConstraintType::Ge => lhs_k >= b_k - FIXED_POINT_FEAS_TOL,
                ConstraintType::Eq => (lhs_k - b_k).abs() <= FIXED_POINT_FEAS_TOL,
            };
            if !feasible {
                return Some(SolverResult::infeasible());
            }
        }
    }

    // Objective 1/2 x'Qx + c'x + offset (Q is full-symmetric CSC storage).
    let qx = match qp.q.mat_vec_mul(&x) {
        Ok(v) => v,
        Err(_) => return Some(SolverResult::numerical_error()),
    };
    let quad: f64 = 0.5 * x.iter().zip(&qx).map(|(xi, qxi)| xi * qxi).sum::<f64>();
    let lin: f64 = qp.c.iter().zip(&x).map(|(ci, xi)| ci * xi).sum::<f64>();
    let objective = quad + lin + qp.obj_offset;
    if !objective.is_finite() {
        return Some(SolverResult::numerical_error());
    }
    Some(SolverResult {
        status: SolveStatus::Optimal,
        objective,
        solution: x,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_point_reports_nonfinite_activity_as_numerical_error() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[-1e308], 1, 1).unwrap();
        let qp =
            QpProblem::new_all_le(qp_diag(&[1.]).q, vec![0.], a, vec![0.], vec![(0., 2.)]).unwrap();
        assert_eq!(
            solve_fixed_point(&qp, &[(2., 2.)]).unwrap().status,
            SolveStatus::NumericalError
        );
    }

    use crate::problem::ConstraintType;
    use otspot_num::sparse::CscMatrix;

    fn lp_2var() -> LpProblem {
        // trivial 2-var LP, bounds [0,5]^2, one <= constraint
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![5.0],
            vec![ConstraintType::Le],
            vec![(0.0, 5.0), (0.0, 5.0)],
            None,
        )
        .unwrap()
    }

    fn qp_diag(diag: &[f64]) -> QpProblem {
        let n = diag.len();
        let idx: Vec<usize> = (0..n).collect();
        let q = CscMatrix::from_triplets(&idx, &idx, diag, n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        QpProblem::new_all_le(q, vec![0.0; n], a, vec![], vec![(0.0, 5.0); n]).unwrap()
    }

    /// `skip_node_presolve` must return `true` unconditionally for all `MilpProblem` instances.
    ///
    /// Per-node presolve is disabled to preserve warm-start basis propagation.
    /// Sentinel: reintroducing the Le-only condition (Bug 2) returns `false` for Ge
    /// problems, re-enabling per-node presolve, which regresses mas76 nocuts from a
    /// valid incumbent (~67932) to garbage (~1e12).
    #[test]
    fn skip_node_presolve_unconditional() {
        let a_le = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp_le = LpProblem::new_general(
            vec![1.0, 1.0],
            a_le,
            vec![5.0],
            vec![ConstraintType::Le],
            vec![(0.0, 5.0), (0.0, 5.0)],
            None,
        )
        .unwrap();
        let milp_le = MilpProblem::new(lp_le, vec![0]).unwrap();
        assert!(milp_le.skip_node_presolve(), "Le: skip must be true");

        let a_ge = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp_ge = LpProblem::new_general(
            vec![1.0, 1.0],
            a_ge,
            vec![1.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 5.0), (0.0, 5.0)],
            None,
        )
        .unwrap();
        let milp_ge = MilpProblem::new(lp_ge, vec![0]).unwrap();
        assert!(
            milp_ge.skip_node_presolve(),
            "Ge: skip must also be true (Bug 2 regression guard)"
        );
    }

    #[test]
    fn new_sorts_and_dedups_integer_vars() {
        let m = MilpProblem::new(lp_2var(), vec![1, 0, 1]).unwrap();
        assert_eq!(m.integer_vars, vec![0, 1]);
    }

    #[test]
    fn new_rejects_out_of_range_index() {
        let err = MilpProblem::new(lp_2var(), vec![0, 2]).unwrap_err();
        assert_eq!(
            err,
            MipProblemError::InvalidIntegerVar {
                index: 2,
                num_vars: 2
            }
        );
    }

    #[test]
    fn empty_integer_vars_allowed() {
        let m = MilpProblem::new(lp_2var(), vec![]).unwrap();
        assert!(m.integer_vars.is_empty());
    }

    #[test]
    fn miqp_new_validates_indices() {
        let err = MiqpProblem::new(qp_diag(&[2.0, 2.0]), vec![2]).unwrap_err();
        assert_eq!(
            err,
            MipProblemError::InvalidIntegerVar {
                index: 2,
                num_vars: 2
            }
        );
    }

    #[test]
    fn psd_diagonal_q_is_convex() {
        let m = MiqpProblem::new(qp_diag(&[2.0, 4.0]), vec![0, 1]).unwrap();
        assert!(m.is_convex(), "positive diagonal Q must be PSD");
    }

    #[test]
    fn indefinite_q_is_not_convex() {
        let m = MiqpProblem::new(qp_diag(&[2.0, -3.0]), vec![0, 1]).unwrap();
        assert!(
            !m.is_convex(),
            "negative eigenvalue must be detected as non-convex"
        );
    }

    #[test]
    fn zero_q_is_convex() {
        // Q = 0 (LP-like) is trivially PSD.
        let m = MiqpProblem::new(qp_diag(&[0.0, 0.0]), vec![0]).unwrap();
        assert!(m.is_convex());
    }

    #[test]
    fn fixed_point_evaluates_objective_exactly() {
        // min x^2 (Q=2) with x fixed to 2 → obj = 1/2·2·4 = 4, no IPM needed.
        let qp = qp_diag(&[2.0]);
        let r = solve_fixed_point(&qp, &[(2.0, 2.0)]).expect("all fixed → Some");
        assert_eq!(r.status, SolveStatus::Optimal);
        assert!((r.objective - 4.0).abs() < 1e-12, "obj={}", r.objective);
        assert_eq!(r.solution, vec![2.0]);
    }

    #[test]
    fn fixed_point_returns_none_when_a_var_is_free() {
        let qp = qp_diag(&[2.0, 2.0]);
        assert!(solve_fixed_point(&qp, &[(2.0, 2.0), (0.0, 5.0)]).is_none());
    }

    #[test]
    fn fixed_point_infeasible_constraint() {
        // x fixed to 2 but constraint x >= 5 → infeasible.
        let q = CscMatrix::from_triplets(&[0], &[0], &[2.0], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let qp = QpProblem::new(
            q,
            vec![0.0],
            a,
            vec![5.0],
            vec![(2.0, 2.0)],
            vec![ConstraintType::Ge],
        )
        .unwrap();
        let r = solve_fixed_point(&qp, &[(2.0, 2.0)]).expect("all fixed → Some");
        assert_eq!(r.status, SolveStatus::Infeasible);
    }

    #[test]
    fn fixed_point_empty_box_infeasible() {
        let qp = qp_diag(&[2.0]);
        let r = solve_fixed_point(&qp, &[(3.0, 2.0)]).expect("empty box → Some");
        assert_eq!(r.status, SolveStatus::Infeasible);
    }

    #[test]
    fn fixed_point_dim_mismatch_q_returns_numerical_error() {
        // 2-var QP but only 1 bound: x.len()=1 != Q.ncols=2 → mat_vec_mul error.
        // Must return Some(NumericalError), not None (which would silently fall to IPM).
        let qp = qp_diag(&[2.0, 2.0]);
        let r = solve_fixed_point(&qp, &[(1.0, 1.0)]);
        assert!(
            r.is_some(),
            "dim mismatch must not return None (IPM fallback)"
        );
        assert_eq!(r.unwrap().status, SolveStatus::NumericalError);
    }

    #[test]
    fn fixed_point_dim_mismatch_a_returns_numerical_error() {
        // 2-var QP with a constraint: x.len()=1 but A.ncols=2 → A mat_vec_mul error.
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let qp =
            QpProblem::new_all_le(q, vec![0.0, 0.0], a, vec![5.0], vec![(0.0, 5.0); 2]).unwrap();
        let r = solve_fixed_point(&qp, &[(1.0, 1.0)]);
        assert!(
            r.is_some(),
            "dim mismatch must not return None (IPM fallback)"
        );
        assert_eq!(r.unwrap().status, SolveStatus::NumericalError);
    }

    #[test]
    fn psd_with_off_diagonal_detected() {
        // Q = [[2,1],[1,2]] (full-symmetric storage) is PSD (eigenvalues 1, 3).
        let q = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[2.0, 1.0, 1.0, 2.0], 2, 2)
            .unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap();
        let qp = QpProblem::new_all_le(q, vec![0.0, 0.0], a, vec![], vec![(0.0, 5.0); 2]).unwrap();
        assert!(MiqpProblem::new(qp, vec![0, 1]).unwrap().is_convex());

        // Q = [[1,2],[2,1]] is indefinite (eigenvalues -1, 3).
        let q2 =
            CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 2.0, 2.0, 1.0], 2, 2)
                .unwrap();
        let a2 = CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap();
        let qp2 =
            QpProblem::new_all_le(q2, vec![0.0, 0.0], a2, vec![], vec![(0.0, 5.0); 2]).unwrap();
        assert!(!MiqpProblem::new(qp2, vec![0, 1]).unwrap().is_convex());
    }

    // ── Large-n (n > former PSD_DENSE_LIMIT=1000) sentinels ──────────────────

    /// Build an n×n MIQP with diagonal 1.0 and Q[0,1]=Q[1,0]=2.0.
    /// The top-left 2×2 block has eigenvalues {-1, 3} → matrix is indefinite.
    fn large_n_indefinite_miqp(n: usize) -> MiqpProblem {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(1.0_f64);
        }
        // off-diagonal: Q[0,1]=Q[1,0]=2 makes the 2×2 block eigenvalues {-1,3}
        rows.push(0);
        cols.push(1);
        vals.push(2.0);
        rows.push(1);
        cols.push(0);
        vals.push(2.0);
        let q = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        let qp = QpProblem::new_all_le(q, vec![0.0; n], a, vec![], vec![(0.0, 5.0); n]).unwrap();
        MiqpProblem::new(qp, vec![0]).unwrap()
    }

    /// Build an n×n MIQP with strictly positive diagonal Q (identity × 2) → PSD.
    fn large_n_psd_miqp(n: usize) -> MiqpProblem {
        let idx: Vec<usize> = (0..n).collect();
        let vals: Vec<f64> = vec![2.0; n];
        let q = CscMatrix::from_triplets(&idx, &idx, &vals, n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        let qp = QpProblem::new_all_le(q, vec![0.0; n], a, vec![], vec![(0.0, 5.0); n]).unwrap();
        MiqpProblem::new(qp, vec![0]).unwrap()
    }

    /// **Sentinel**: n>1000, diagonal≥0, off-diagonal indefinite → nonconvex.
    ///
    /// No-op proof: if `is_convex` reverts to `return true` for n > 1000
    /// (the old PSD_DENSE_LIMIT path), this assertion fails, exposing the
    /// false-Optimal bug.
    #[test]
    fn large_n_off_diag_indefinite_is_not_convex() {
        let m = large_n_indefinite_miqp(1001);
        assert!(
            !m.is_convex(),
            "n=1001 indefinite MIQP (diag≥0, off-diag λ_min=-1) must be detected as \
             nonconvex; `return true` for n>1000 produces false-Optimal (sentinel)"
        );
    }

    /// **Regression guard**: large-n truly PSD Q must still pass the convexity gate.
    /// Verifies no over-rejection (false negatives) after the fix.
    #[test]
    fn large_n_diagonal_psd_is_convex() {
        // n=1001 diagonal-2 Q (strictly PD) must be convex.
        let m = large_n_psd_miqp(1001);
        assert!(
            m.is_convex(),
            "large-n diagonal PSD Q must not be over-rejected"
        );
    }

    /// Regression guard: large-n Q=0 (LP case) is trivially convex.
    #[test]
    fn large_n_zero_q_is_convex() {
        let n = 1001usize;
        let q = CscMatrix::from_triplets(&[], &[], &[], n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        let qp = QpProblem::new_all_le(q, vec![0.0; n], a, vec![], vec![(0.0, 5.0); n]).unwrap();
        let m = MiqpProblem::new(qp, vec![0]).unwrap();
        assert!(m.is_convex(), "large-n zero Q (LP) must be convex");
    }

    /// Regression guard: large-n PSD-but-singular Q (rank-deficient PSD) is convex.
    #[test]
    fn large_n_psd_singular_is_convex() {
        // Q: identity except last diagonal is 0 → rank n-1, λ_min=0 (PSD).
        let n = 1001usize;
        let mut rows: Vec<usize> = Vec::new();
        let mut cols: Vec<usize> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        for i in 0..n - 1 {
            rows.push(i);
            cols.push(i);
            vals.push(1.0);
        }
        let q = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        let qp = QpProblem::new_all_le(q, vec![0.0; n], a, vec![], vec![(0.0, 5.0); n]).unwrap();
        let m = MiqpProblem::new(qp, vec![0]).unwrap();
        assert!(
            m.is_convex(),
            "large-n PSD-singular Q must be accepted as convex"
        );
    }

    /// `is_convex` detects indefinite Q (n=1001) via Cholesky.
    ///
    /// **Sentinel**: replacing `is_q_psd_by_cholesky` with `true` causes this to FAIL.
    #[test]
    fn is_convex_detects_indefinite_n1001() {
        let n = 1001_usize;
        let mut rows = vec![];
        let mut cols = vec![];
        let mut vals = vec![];
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(1.0_f64);
        }
        rows.push(0);
        cols.push(1);
        vals.push(2.0_f64);
        let q = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        let qp = QpProblem::new_all_le(q, vec![0.0; n], a, vec![], vec![(0.0, 5.0); n]).unwrap();
        let m = MiqpProblem::new(qp, vec![0]).unwrap();
        assert!(
            !m.is_convex(),
            "n=1001 indefinite Q must be detected as non-PSD"
        );
    }

    /// PR #25 review horizontal spread ("Validate QCQP vector length before
    /// indexing"), third site: `solve_fixed_point` indexes
    /// `quadratic_constraints[k]` for `k < num_constraints` at the
    /// all-integer-fixed B&B leaf (`mip/problem.rs:284`). `QpProblem::
    /// quadratic_constraints` is public, so a caller can assign a non-empty
    /// vector shorter than `num_constraints`, bypassing
    /// `set_quadratic_constraints`. Before the central `QpProblem::validate`
    /// guard at the `solve_miqp` entry, branching to a fixed leaf panicked
    /// with "index out of bounds" (confirmed repro: len 1, num_constraints 2,
    /// panic at mip/problem.rs:284).
    ///
    /// Independent oracle: the setter's documented invariant ("length must be
    /// 0 or num_constraints"); the entry returns `NumericalError`, never
    /// panics.
    ///
    /// Sentinel: removing the `problem.qp.validate()` check in
    /// `solve_miqp_with_stats` makes this panic (index out of bounds) at the
    /// fixed leaf instead of returning `NumericalError`.
    #[test]
    fn solve_miqp_rejects_short_quadratic_constraints_without_panicking() {
        use crate::options::{MipConfig, SolverOptions};
        use crate::qp::QcqpMatrix;

        let n = 1usize;
        // PSD objective so is_convex passes and the search proceeds to B&B.
        let q = CscMatrix::from_triplets(&[0], &[0], &[2.0], n, n).unwrap();
        // 2 linear Le rows (x <= 5, x <= 5): num_constraints = 2.
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, 1.0], 2, n).unwrap();
        let b = vec![5.0, 5.0];
        // Integer variable in [0, 1] so B&B branches to an all-fixed leaf.
        let bounds = vec![(0.0, 1.0)];
        let ctypes = vec![ConstraintType::Le, ConstraintType::Le];
        let mut qp = QpProblem::new(q, vec![0.0], a, b, bounds, ctypes).unwrap();
        // SHORT non-empty quad vec (len 1 < num_constraints 2), assigned
        // directly to the public field, bypassing set_quadratic_constraints.
        let mut qc0 = QcqpMatrix::new(n);
        qc0.triplets.push((0, 0, 2.0));
        qp.quadratic_constraints = vec![qc0];

        let miqp = MiqpProblem::new(qp, vec![0]).unwrap();
        let r = crate::mip::solve_miqp(&miqp, &SolverOptions::default(), &MipConfig::default());
        assert_eq!(
            r.status,
            SolveStatus::NumericalError,
            "malformed MIQP must return NumericalError, not panic: {:?}",
            r.status
        );
    }
}
