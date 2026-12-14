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
pub(crate) use transforms::run_presolve_with_extra_cancel;
pub use transforms::{run_presolve, run_presolve_with_flags, PresolveFlags, PresolveStatus};

pub(crate) fn run_presolve_for_options(
    problem: &crate::problem::LpProblem,
    options: &crate::options::SolverOptions,
    flags: PresolveFlags,
) -> Result<transforms::PresolveResult, PresolveStatus> {
    run_presolve_with_extra_cancel(
        problem,
        options.deadline,
        options.presolve_max_pass,
        options.cancel_flag.as_deref(),
        &options.extra_cancel_flags,
        flags,
    )
}
