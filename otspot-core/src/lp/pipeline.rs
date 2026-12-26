//! The presolve map is consumed before a candidate can be checked for publication.
use super::{LpProblem, SolveStatus, SolverOptions, SolverResult};
use crate::presolve::{postsolve::run_postsolve_for_options, transforms::PresolveResult};
use crate::problem::TimingBreakdown;
use crate::qp::certificate::guard_lp_optimal;
use crate::qp::ipm_solver::kkt::bound_violation;
use crate::qp::kkt_resid::f64_impl::primal_residual_rel;

/// A basis in original coordinates cannot be reused after presolve renumbering.
pub(crate) fn reduced_options(options: &SolverOptions) -> SolverOptions {
    SolverOptions {
        presolve: false,
        warm_start: None,
        warm_start_lp: None,
        ..options.clone()
    }
}

pub(crate) struct Reduced<'a> {
    pub raw: SolverResult,
    pub map: &'a PresolveResult,
    pub original: &'a LpProblem,
    pub timing: TimingBreakdown,
}

struct Recovered<'a> {
    point: SolverResult,
    original: &'a LpProblem,
}

pub(crate) struct Assessment {
    pub result: SolverResult,
    pub needs_repair: bool,
}

fn terminal_status(raw: &SolverResult, map: &PresolveResult, expired: bool) -> Option<SolveStatus> {
    if expired
        || matches!(
            raw.status,
            SolveStatus::Infeasible
                | SolveStatus::Unbounded
                | SolveStatus::NumericalError
                | SolveStatus::ResourceExhausted
        )
    {
        return Some(raw.status.clone());
    }
    let claims_point = matches!(
        raw.status,
        SolveStatus::Optimal | SolveStatus::SuboptimalSolution
    );
    if !claims_point && raw.solution.is_empty() && map.reduced_problem.num_vars != 0 {
        return Some(raw.status.clone());
    }
    if raw.solution.len() != map.reduced_problem.num_vars
        || !raw.solution.iter().all(|v| v.is_finite())
        || (claims_point && !(raw.objective + map.obj_offset).is_finite())
    {
        return Some(
            if matches!(
                raw.status,
                SolveStatus::Timeout | SolveStatus::MaxIterations
            ) {
                raw.status.clone()
            } else {
                SolveStatus::NumericalError
            },
        );
    }
    None
}

impl Reduced<'_> {
    pub fn assess(self, options: &SolverOptions, deadline_expired: bool) -> Assessment {
        let Self {
            raw,
            map,
            original,
            mut timing,
        } = self;
        let expired = raw.status == SolveStatus::Timeout && deadline_expired;
        if let Some(status) = terminal_status(&raw, map, expired) {
            // Neither ray nor basis coordinates can be copied from the reduced model.
            let mut result = SolverResult {
                objective: if status == SolveStatus::Unbounded {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
                status,
                iterations: raw.iterations,
                stats: raw.stats,
                timing_breakdown: Some(timing),
                ..Default::default()
            };
            result.stats.deadline_triggered = expired
                || (result.status == SolveStatus::Timeout && options.external_stop_requested());
            project_stop(&mut result, options);
            return Assessment {
                result,
                needs_repair: false,
            };
        }
        let start = std::time::Instant::now();
        let mut point = run_postsolve_for_options(&raw, map, original, options);
        point.stats = raw.stats;
        point.stats.deadline_triggered =
            point.status == SolveStatus::Timeout && options.external_stop_requested();
        point.iterations = raw.iterations;
        let mut checked = Recovered { point, original }.verify(options);
        timing.postsolve_us = start.elapsed().as_micros() as u64;
        checked.result.timing_breakdown = Some(timing);
        checked
    }
}

impl Recovered<'_> {
    fn verify(self, options: &SolverOptions) -> Assessment {
        let mut result = guard_lp_optimal(self.point, self.original);
        let needs_repair = postsolved_lp_needs_direct_retry(&result, self.original, options);
        if result.status == SolveStatus::Optimal && needs_repair {
            result.status = SolveStatus::SuboptimalSolution;
        }
        crate::simplex::apply_recovered_warm_start_basis(&mut result, self.original, options);
        project_stop(&mut result, options);
        Assessment {
            result,
            needs_repair,
        }
    }
}

pub(crate) fn project_stop(result: &mut SolverResult, options: &SolverOptions) {
    if result.status == SolveStatus::ResourceExhausted && options.external_stop_requested() {
        result.status = SolveStatus::Timeout;
        result.stats.deadline_triggered = true;
    } else if matches!(
        result.status,
        SolveStatus::Stalled
            | SolveStatus::SuboptimalSolution
            | SolveStatus::MaxIterations
            | SolveStatus::NumericalError
    ) {
        if let Some(stop) = options.projected_stop_status() {
            result.stats.deadline_triggered = stop == SolveStatus::Timeout;
            result.status = stop;
        }
    }
}

pub(crate) fn lp_original_primal_bad(result: &SolverResult, lp: &LpProblem, tol: f64) -> bool {
    let x = &result.solution;
    x.len() != lp.num_vars
        || !(primal_residual_rel(&lp.a, &lp.b, &lp.constraint_types, x) <= tol
            && bound_violation(&lp.bounds, x) <= tol)
}

pub(crate) fn postsolved_lp_needs_direct_retry(
    result: &SolverResult,
    lp: &LpProblem,
    options: &SolverOptions,
) -> bool {
    match result.status {
        SolveStatus::Optimal => {
            !result.objective.is_finite()
                || !result
                    .postsolve_dfeas
                    .is_none_or(|d| d <= options.lp_accept_dual_tol())
                || lp_original_primal_bad(result, lp, options.lp_accept_primal_tol())
        }
        SolveStatus::SuboptimalSolution | SolveStatus::Stalled | SolveStatus::MaxIterations => true,
        _ => false,
    }
}
