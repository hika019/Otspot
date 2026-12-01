//! issue 129 sentinel: QP solver thread の生成失敗は panic ではなく
//! `SolveStatus::ResourceExhausted` で返る。
//!
//! Sentinel: `solve_qp_with` の spawn Err 分岐を revert (旧実装の
//! `.expect("spawn QP solver thread")` = panic に戻す) とこのテストは fail する。

use super::super::diagnostics;
use super::super::SOLVER_SPAWN_FAIL;
use super::super::{solve_qp_with, QpProblem};
use crate::options::SolverOptions;
use crate::problem::SolveStatus;
use otspot_num::sparse::CscMatrix;

/// min ‖x−1‖² 相当の小凸 QP (box 制約のみ、IPM 経路)。
fn small_convex_qp() -> QpProblem {
    let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], 2, 2).unwrap();
    let c = vec![-2.0, -2.0];
    let a = CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap();
    let bounds = vec![(-5.0, 5.0); 2];
    QpProblem::new(q, c, a, vec![], bounds, vec![]).unwrap()
}

#[test]
fn solver_thread_spawn_failure_returns_resource_exhausted() {
    let problem = small_convex_qp();
    let opts = SolverOptions::default();

    // 前提固定: 正常経路は Optimal + IPM 診断が caller へ引き継がれる。
    let ok = solve_qp_with(&problem, &opts);
    assert_eq!(
        ok.status,
        SolveStatus::Optimal,
        "normal path must stay Optimal"
    );
    assert!(
        ok.objective.is_finite() && !ok.solution.is_empty(),
        "normal path must return a solution"
    );
    assert!(
        diagnostics::last_qp_solve_diagnostics().is_some(),
        "IPM path must publish diagnostics onto the caller thread"
    );

    // 注入: OS が solver thread を拒否した経路は panic でなく ResourceExhausted。
    SOLVER_SPAWN_FAIL.with(|f| f.set(true));
    let failed = solve_qp_with(&problem, &opts);
    SOLVER_SPAWN_FAIL.with(|f| f.set(false));

    assert_eq!(
        failed.status,
        SolveStatus::ResourceExhausted,
        "an OS refusal to create the solver thread is a resource shortfall, \
         not a panic and not a numerical breakdown"
    );
    assert!(
        !failed.objective.is_finite() && failed.solution.is_empty(),
        "a solve that never ran must not claim a solution"
    );
    // 診断契約 (diagnostics.rs): 走っていない solve として前 solve の残値を
    // 返してはならない (誤帰属防止)。
    assert!(
        diagnostics::last_qp_solve_diagnostics().is_none(),
        "spawn failure must clear LAST so the previous solve's diagnostics \
         are not misattributed to this failed solve"
    );

    // 注入解除後は正常経路が復旧する (per-solve 契約の維持)。
    let recovered = solve_qp_with(&problem, &opts);
    assert_eq!(
        recovered.status,
        SolveStatus::Optimal,
        "path must recover after an injected spawn failure"
    );
}
