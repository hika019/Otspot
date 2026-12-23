pub(crate) mod activity;
pub mod postsolve;
pub mod qp_phase2;
pub mod qp_postsolve;
pub mod qp_transforms;
pub mod scaling;
pub mod transforms;
pub mod transforms_dominance;

pub use qp_phase2::run_qp_presolve_phase2;
pub use qp_postsolve::postsolve_qp_with_dual_recovery;
pub(crate) use qp_postsolve::recover_y_for_singleton_row_with_bound;
pub use qp_transforms::{run_qp_presolve_phase1, QpPresolveResult};
pub use scaling::{LpEquilibration, LpScalingResult};

pub use transforms::{run_presolve, run_presolve_with_flags, PresolveFlags, PresolveStatus};

mod workspace;

impl otspot_num::kkt::Cancellation for crate::options::SolverOptions {
    fn is_cancelled(&self) -> bool {
        self.cancel_requested() || self.projected_stop_requested()
    }
}

pub(crate) fn run_presolve_for_options(
    problem: &crate::problem::LpProblem,
    options: &crate::options::SolverOptions,
    flags: PresolveFlags,
) -> Result<transforms::PresolveResult, PresolveStatus> {
    let Some(_workspace) = workspace::Layout::Linear.reserve(options, &problem.a) else {
        return Ok(transforms::PresolveResult::no_reduction(problem));
    };
    transforms::run_presolve_controlled(
        problem,
        otspot_num::SolveControl {
            deadline: options.deadline,
            cancel: Some(options),
        },
        options.presolve_max_pass,
        flags,
    )
}

#[cfg(test)]
mod scope_tests;
