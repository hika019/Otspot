use super::*;
use crate::{problem::LpProblem, QpProblem, SolverOptions};
use otspot_num::{sparse::CscMatrix, ScopeBudget, SolveContext};

#[test]
fn shared_presolve_workspace_releases_parent_reservations() {
    // The single row x <= 2 reduces to a bound.
    let lp = LpProblem::new_general(
        vec![-1.],
        CscMatrix::identity(1),
        vec![2.],
        vec![crate::problem::ConstraintType::Le],
        vec![(0., 10.)],
        None,
    )
    .unwrap();
    let qp = QpProblem::new_all_le(
        CscMatrix::identity(1),
        vec![-1.],
        CscMatrix::identity(1),
        vec![2.],
        vec![(0., 10.)],
    )
    .unwrap();
    for bytes in [0, 1 << 20] {
        for linear in [true, false] {
            let parent = SolveContext::root(
                ScopeBudget::new()
                    .with_memory_limit_bytes(bytes)
                    .with_work_limit(1),
            );
            let opts = SolverOptions::default().with_context(&parent).unwrap();
            let reduced = if linear {
                run_presolve_for_options(&lp, &opts, PresolveFlags::default())
                    .unwrap()
                    .was_reduced
            } else {
                run_qp_presolve_phase1(&qp, &opts).was_reduced
            };
            assert_eq!(reduced, bytes > 0, "linear={linear}");
            assert_eq!(parent.memory_peak_bytes() > 0, bytes > 0);
            assert_eq!(parent.memory_used_bytes(), 0);
            assert_eq!(parent.work_used(), 0);
            assert!(parent.check().is_ok());
        }
    }
}
