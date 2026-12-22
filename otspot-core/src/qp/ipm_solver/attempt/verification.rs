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
