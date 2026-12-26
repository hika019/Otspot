use super::*;
use crate::{mip, qp, SolverOptions};
use otspot_num::{ScopeBudget, SolveContext};

#[test]
fn all_routes_observe_a_sibling_spending_the_last_unit_then_cancellation() {
    let root = SolveContext::root(ScopeBudget::new().with_worker_limit(2).with_work_limit(1));
    let options = SolverOptions::default().with_context(&root).unwrap();
    let conic = ConicOptions::default();
    let bb = BbOptions::default();
    let global = GlobalOptions::default();
    let mixed = half_int_lp();
    let (qcqp, _) = box_diag_qcqp(2);
    let spatial = NonconvexQcqp {
        n: 1,
        p0: None,
        q0: vec![1.],
        quad: vec![],
        g_lin: CscMatrix::new(0, 1),
        h_lin: vec![],
        a_eq: CscMatrix::new(0, 1),
        b_eq: vec![],
        lb: vec![0.],
        ub: vec![1.],
    };
    let lp = LpProblem::new_general(
        vec![-1.],
        CscMatrix::identity(1),
        vec![1.],
        vec![ConstraintType::Le],
        vec![(0., 2.)],
        None,
    )
    .unwrap();
    let q = qp::QpProblem::new_all_le(
        CscMatrix::identity(1),
        vec![-1.],
        CscMatrix::identity(1),
        vec![1.],
        vec![(0., 2.)],
    )
    .unwrap();
    let milp = mip::MilpProblem::new(lp.clone(), vec![0]).unwrap();
    let miqp = mip::MiqpProblem::new(q.clone(), vec![0]).unwrap();

    // One IPM step is insufficient for the half-integer relaxation.
    let result = solve_socp_with_context(&mixed.base, &conic, &root);
    assert_eq!(result.status, SolveStatus::MaxIterations);
    assert_eq!(root.work_used(), 1);
    assert_eq!(root.active_workers(), 1);
    for expected in [SolveStatus::MaxIterations, SolveStatus::Timeout] {
        if expected == SolveStatus::Timeout {
            root.cancel();
        }
        let statuses = [
            crate::solve_lp_with(&lp, &options).status,
            crate::solve_qp_with(&q, &options).status,
            crate::solve_qp_global(&q, &options, &Default::default()).status,
            mip::solve_milp(&milp, &options, &Default::default()).status,
            mip::solve_miqp(&miqp, &options, &Default::default()).status,
            solve_socp_with_context(&mixed.base, &conic, &root).status,
            solve_misocp_with_context(&mixed, &conic, &bb, &root).status,
            solve_qcqp_with_context(&qcqp, &conic, &root).status,
            solve_miqcp_with_context(&qcqp, &[0], &[0.], &[1.], &conic, &bb, &root).status,
            solve_global_qcqp_with_context(&spatial, &conic, &global, None, &root).status,
            solve_global_miqcp_with_context(&spatial, &[0], &conic, &global, None, &root).status,
        ];
        assert!(statuses.iter().all(|s| *s == expected), "{statuses:?}");
        assert_eq!(root.work_used(), 1);
        assert_eq!(root.active_workers(), 1);
        assert_eq!(root.memory_used_bytes(), 0);
    }
    drop(options);
    assert_eq!(root.active_workers(), 0);
}

#[test]
fn lu_refusal_is_reported_consistently_by_direct_and_forwarded_lp() {
    // min -x-y with x+y <= 1. Both routes need a basis without presolve.
    let a = csc(&[vec![1., 1.]], 1, 2);
    let lp = LpProblem::new_general(
        vec![-1.; 2],
        a.clone(),
        vec![1.],
        vec![ConstraintType::Le],
        vec![(0., 2.); 2],
        None,
    )
    .unwrap();
    let q = qp::QpProblem::new_all_le(
        CscMatrix::new(2, 2),
        vec![-1.; 2],
        a,
        vec![1.],
        vec![(0., 2.); 2],
    )
    .unwrap();
    for bytes in [0, 1 << 20] {
        let root = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(bytes));
        let opts = SolverOptions {
            presolve: false,
            ..Default::default()
        }
        .with_context(&root)
        .unwrap();
        for r in [
            crate::solve_lp_with(&lp, &opts),
            crate::solve_qp_with(&q, &opts),
        ] {
            if bytes == 0 {
                assert_eq!(r.status, SolveStatus::ResourceExhausted);
                assert!(r.solution.is_empty() && !r.stats.deadline_triggered);
                assert_eq!(r.objective, f64::INFINITY);
            } else {
                assert_eq!(r.status, SolveStatus::Optimal);
                assert!((r.objective + 1.).abs() < opts.primal_tol);
                assert!(root.memory_peak_bytes() > 0);
            }
            assert_eq!(root.memory_used_bytes(), 0);
            assert!(root.check().is_ok());
        }
    }
}

#[test]
fn mixed_parent_cancel_at_finalization_precedes_limits() {
    // min x, integer 1/2 <= x <= 2. The second node supplies x = 1,
    // while one work unit alone cannot finish the first relaxation.
    for with_incumbent in [false, true] {
        let mut budget = ScopeBudget::new().with_worker_limit(1);
        if !with_incumbent {
            budget = budget.with_work_limit(1);
        }
        let parent = SolveContext::root(budget);
        let opts = ConicOptions {
            cancel_flag: Some(parent.local_cancel_flag()),
            ..Default::default()
        };
        let bb = BbOptions {
            max_nodes: 2,
            ..Default::default()
        };
        misocp::FINAL_CLASSIFICATION_COMMIT_COUNT.with(|c| c.set(0));
        misocp::CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT.with(|c| c.set(Some(1)));
        let r = solve_misocp_with_context(&half_int_lp(), &opts, &bb, &parent);
        misocp::CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT.with(|c| c.set(None));
        assert!(parent.is_cancelled());
        assert_eq!(parent.active_workers(), 0);
        assert_eq!(parent.memory_used_bytes(), 0);
        if with_incumbent {
            assert_eq!(r.nodes, 2);
            assert_eq!(r.x, vec![1.]);
            assert_eq!(r.objective, 1.);
        } else {
            assert_eq!(r.nodes, 1);
            assert!(r.x.is_empty());
            assert_eq!(parent.work_used(), 1);
        }
        assert_eq!(r.status, SolveStatus::Timeout);
    }
}
