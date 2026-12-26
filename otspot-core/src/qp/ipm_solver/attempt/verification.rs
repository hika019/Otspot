//! A proof borrows both the recovered iterate and the model used to verify it.
//! Changing either requires verification again. No retry or bound policy here.

use super::{IpmOutcome, IpmTermination, ProblemView, SolveStatus};
use crate::problem::certificate::{NotProven, OptimalCertificate};
use crate::qp::certificate::prove_optimal;
use crate::qp::ipm_solver::core::gap_from_view;
use crate::qp::kkt_resid::bound_dual_len;

/// Coordinates are those of the problem entering the ladder, before presolve
/// and inner Ruiz. The optional outer Q-diagonal change of variables is separate.
pub(super) struct Recovered<'a> {
    outcome: &'a IpmOutcome,
    view: &'a ProblemView<'a>,
    user_eps: f64,
    complete_dual: bool,
}

/// The private proof cannot outlive its input. It carries no global lower bound.
pub(super) struct Verified<'a> {
    point: Recovered<'a>,
    _proof: OptimalCertificate,
}

pub(super) enum Assessment<'a> {
    Verified(Verified<'a>),
    Rejected,
    OutsideTolerance,
}

impl<'a> Recovered<'a> {
    pub(super) fn new(
        outcome: &'a IpmOutcome,
        view: &'a ProblemView<'a>,
        user_eps: f64,
    ) -> Option<Self> {
        if outcome.numerical_failure
            || outcome.termination == IpmTermination::ResourceExhausted
            || outcome.solution.is_empty()
            || outcome.solution.len() != view.bounds.len()
            || !outcome.objective.is_finite()
            || !outcome
                .solution
                .iter()
                .chain(&outcome.dual_solution)
                .chain(&outcome.bound_duals)
                .all(|v| v.is_finite())
        {
            return None;
        }
        Some(Self {
            outcome,
            view,
            user_eps,
            complete_dual: outcome.dual_solution.len() == view.a.nrows()
                && outcome.bound_duals.len() == bound_dual_len(view.bounds),
        })
    }

    // A missing dual does not invalidate a finite diagnostic primal iterate.
    pub(super) fn has_complete_dual(&self) -> bool {
        self.complete_dual
    }

    // Neither a stale small cached gap nor a failed cached check can
    // promote a point. Negative and non-finite inputs must reach the verifier.
    fn certificate(&self) -> Result<OptimalCertificate, NotProven> {
        let o = self.outcome;
        let cached = o.duality_gap_rel;
        let gap = if cached.is_finite() && cached >= 0. && cached <= self.user_eps {
            cached.max(gap_from_view(
                self.view,
                &o.solution,
                &o.dual_solution,
                &o.bound_duals,
            ))
        } else {
            cached
        };
        prove_optimal(
            self.view,
            &o.solution,
            &o.dual_solution,
            &o.bound_duals,
            gap,
            self.user_eps,
        )
    }

    pub(super) fn assess(self) -> Assessment<'a> {
        if !self.outcome.satisfies_eps(self.user_eps) {
            return Assessment::OutsideTolerance;
        }
        if !self.complete_dual {
            return Assessment::Rejected;
        }
        match self.certificate() {
            Ok(proof) => Assessment::Verified(Verified {
                point: self,
                _proof: proof,
            }),
            Err(_) => Assessment::Rejected,
        }
    }

    // Ranking still evaluates residuals outside the acceptance gate. Neither
    // a zero score nor a successful inner termination can publish a status.
    pub(super) fn score(&self) -> f64 {
        if !self.complete_dual {
            return f64::INFINITY;
        }
        match self.certificate() {
            Ok(_) => 0.0,
            Err(failure) => self
                .outcome
                .quality_score()
                .max(failure.stationarity_rel.abs())
                .max(failure.primal_residual_rel.abs())
                .max(failure.bound_violation.abs())
                .max(failure.complementarity_rel.abs())
                .max(failure.duality_gap_rel.abs())
                .max(failure.dual_sign_violation.abs()),
        }
    }
}

impl Verified<'_> {
    pub(super) fn status(self) -> SolveStatus {
        if self.point.outcome.is_locally_optimal {
            SolveStatus::LocallyOptimal
        } else {
            SolveStatus::Optimal
        }
    }
}

/// Only the corresponding validated kernel claim can take this shortcut.
/// NonConvex is a separate inertia diagnostic, with neither certificate bit.
pub(super) enum Structural<'a> {
    Farkas,
    Ray,
    NonConvex(&'a str),
}

pub(super) fn structural(outcome: &IpmOutcome) -> Option<Structural<'_>> {
    match outcome.infeasibility_status.as_ref()? {
        SolveStatus::NonConvex(reason) => Some(Structural::NonConvex(reason)),
        SolveStatus::Infeasible if outcome.infeasibility_proven => Some(Structural::Farkas),
        SolveStatus::Unbounded if outcome.infeasibility_proven => Some(Structural::Ray),
        _ => None,
    }
}

/// Column scaling changes the additive unit in relative KKT residuals.
/// A certificate in those coordinates cannot certify the restored iterate.
pub(super) fn verify_unscaled(
    result: super::SolverResult,
    problem: &super::QpProblem,
    eliminated_cols: &[bool],
    options: &super::SolverOptions,
) -> super::SolverResult {
    let mut checked = check_unscaled(result, problem, eliminated_cols, options);
    // A scaled proof can become inconclusive after recovery. At that point
    // a stop observed by the parent must also be visible to the caller.
    super::apply_projected_stop(&mut checked, options);
    checked
}

fn check_unscaled(
    mut result: super::SolverResult,
    problem: &super::QpProblem,
    eliminated_cols: &[bool],
    options: &super::SolverOptions,
) -> super::SolverResult {
    if !matches!(
        result.status,
        SolveStatus::Optimal | SolveStatus::LocallyOptimal | SolveStatus::SuboptimalSolution
    ) {
        return result;
    }
    if !result.objective.is_finite()
        || result.solution.len() != problem.bounds.len()
        || result.dual_solution.len() != problem.b.len()
        || result.bound_duals.len() != bound_dual_len(&problem.bounds)
        || !result
            .solution
            .iter()
            .chain(&result.dual_solution)
            .chain(&result.bound_duals)
            .all(|v| v.is_finite())
    {
        return super::SolverResult {
            iterations: result.iterations,
            ..super::SolverResult::numerical_error()
        };
    }
    let view = ProblemView {
        eliminated_cols,
        ..ProblemView::from_problem(problem)
    };
    let eps = options.ipm_eps();
    let check = |point: &super::SolverResult| {
        let x = &point.solution;
        let y = &point.dual_solution;
        let z = &point.bound_duals;
        prove_optimal(&view, x, y, z, gap_from_view(&view, x, y, z), eps)
    };
    let mut proof = check(&result);
    if let Err(failure) = &proof {
        if failure.stationarity_rel > eps && options.stop_status().is_none() {
            let saved = result.dual_solution.clone();
            crate::qp::refine_dual_lsq(problem, &mut result, eliminated_cols, options);
            if result.dual_solution != saved {
                proof = check(&result);
                if proof.is_err() {
                    result.dual_solution = saved;
                }
            }
        }
    }
    if proof.is_ok() && eps <= super::QP_GUARD_CATASTROPHIC_TOL {
        return result;
    }
    result = super::guard_qp_optimal(result, problem, eliminated_cols);
    if proof.is_err() && result.status != SolveStatus::NumericalError {
        result.status = SolveStatus::Stalled;
    }
    result
}
