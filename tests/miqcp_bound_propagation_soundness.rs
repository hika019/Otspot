//! issue 147: Soundness of MIQCP root/node linear bound propagation.
//!
//! Covers:
//! - Revert-then-fail sentinels for jitter-band indefinite `Le`/`Ge` matrices
//!   accepted by shifted `is_q_psd_by_cholesky` (preventing false Infeasible and
//!   false Optimum at root) and asymmetric lower-triangular-only `QcqpMatrix`.
//! - Positive controls confirming certified-PSD `Le` and certified-NSD `Ge`
//!   quadratic rows still tighten bounds at root (`nodes_processed == 0`) rather
//!   than being unconditionally skipped.
//! - Non-convex rejection, boundary triplets (empty / stored-zero / duplicate
//!   symmetric), and malformed `quadratic_constraints` rejection.

use otspot::mip::{solve_miqp, solve_miqp_with_stats, MiqpProblem};
use otspot::options::{MipConfig, SolverOptions};
use otspot::problem::{ConstraintType, SolveStatus};
use otspot::qp::{QcqpMatrix, QpProblem};
use otspot::sparse::CscMatrix;

fn default_opts() -> SolverOptions {
    SolverOptions::default()
}

fn default_cfg() -> MipConfig {
    MipConfig::default()
}

/// Sentinel 1 (revert-then-fail): `Q_0 = [[1, 1+η], [1+η, 1]]` (`η = 4e-15`) is
/// strictly indefinite (`λ_min = -η`), yet passes `is_q_psd_by_cholesky` due to
/// diagonal shift. At `x = (1e8, -1e8)`:
///   `1/2 x^T Q_0 x = -η * 1e16 = -40.0`,
///   `a_0^T x = 1e8`,
///   exact LHS = `99_999_960 <= 99_999_990 = b_0` (strictly feasible, slack +30).
///
/// Revert-then-fail: removing `root_propagation_row_mask` / `build_filtered`
/// makes root `tighten_bounds_linear` enforce `x_0 <= 99_999_990` against
/// `x_0 >= 1e8` and return false `SolveStatus::Infeasible` (`nodes == 0`).
#[test]
fn sentinel_jitter_indefinite_le_no_false_infeasible() {
    let eta = 4.0e-15_f64;
    let t = 1.0e8_f64;
    let q_obj = CscMatrix::new(2, 2);
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap();
    let mut qp = QpProblem::new(
        q_obj,
        vec![0.0, 0.0],
        a,
        vec![t - 10.0],
        vec![(t, t), (-t, -t)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    let mut qc = QcqpMatrix::new(2);
    qc.triplets = vec![
        (0, 0, 1.0),
        (0, 1, 1.0 + eta),
        (1, 0, 1.0 + eta),
        (1, 1, 1.0),
    ];
    qp.set_quadratic_constraints(vec![qc]).unwrap();

    let miqp = MiqpProblem::new(qp, vec![0, 1]).unwrap();
    let (res, _) = solve_miqp_with_stats(&miqp, &default_opts(), &default_cfg());
    assert_eq!(
        res.status,
        SolveStatus::Optimal,
        "strictly feasible integer point (1e8, -1e8) must not be pruned as Infeasible: {res:?}"
    );
    assert!((res.solution[0] - t).abs() < 1e-6);
    assert!((res.solution[1] + t).abs() < 1e-6);
}

/// Sentinel 2 (revert-then-fail): False Optimum prevention on `Le`.
///
/// `min -x_0` s.t. `1/2 x^T Q_0 x + x_0 <= 1e8 - 10`, `x_0 + x_1 == 0`,
/// `x_0 in [0, 1e8]`, `x_1 in [-1e8, 0]`, `x_0, x_1 in Z`.
/// The integer point `(1e8, -1e8)` is strictly feasible (LHS = 99_999_960 <=
/// 99_999_990) with objective `-1e8`.
///
/// Revert-then-fail: without the certified-PSD row filter, root
/// `tighten_bounds_linear` shrinks `x_0 <= 99_999_990` and `solve_miqp` returns
/// false `Optimal` at `x_0 = 99_999_990` (`obj ≈ -99_999_990`).
#[test]
fn sentinel_jitter_indefinite_le_no_false_optimum() {
    let eta = 4.0e-15_f64;
    let t = 1.0e8_f64;
    let q_obj = CscMatrix::new(2, 2);
    let a = CscMatrix::from_triplets(&[0, 1, 1], &[0, 0, 1], &[1.0, 1.0, 1.0], 2, 2).unwrap();
    let mut qp = QpProblem::new(
        q_obj,
        vec![-1.0, 0.0],
        a,
        vec![t - 10.0, 0.0],
        vec![(0.0, t), (-t, 0.0)],
        vec![ConstraintType::Le, ConstraintType::Eq],
    )
    .unwrap();
    let mut qc0 = QcqpMatrix::new(2);
    qc0.triplets = vec![
        (0, 0, 1.0),
        (0, 1, 1.0 + eta),
        (1, 0, 1.0 + eta),
        (1, 1, 1.0),
    ];
    qp.set_quadratic_constraints(vec![qc0, QcqpMatrix::new(2)])
        .unwrap();

    let miqp = MiqpProblem::new(qp, vec![0, 1]).unwrap();
    let res = solve_miqp(&miqp, &default_opts(), &default_cfg());
    assert!(
        matches!(
            res.status,
            SolveStatus::Optimal | SolveStatus::NonconvexGlobal
        ),
        "expected Optimal/NonconvexGlobal, got {:?}",
        res.status
    );
    assert!(
        (res.objective - (-t)).abs() < 1.0,
        "must not prune (1e8, -1e8): expected obj -1e8, got {} (sol={:?})",
        res.objective,
        res.solution
    );
}

/// Sentinel 3 (revert-then-fail): Symmetric `Ge` jitter-band indefinite case.
///
/// `Q_0 = [[-1, -(1+η)], [-(1+η), -1]]` (`-Q_0` indefinite), `Ge` row
/// `1/2 x^T Q_0 x - x_0 >= -(1e8 - 10)`. At `(1e8, -1e8)`, exact LHS =
/// `-99_999_960 >= -99_999_990` (strictly feasible, slack +30).
#[test]
fn sentinel_jitter_indefinite_ge_no_false_infeasible() {
    let eta = 4.0e-15_f64;
    let t = 1.0e8_f64;
    let q_obj = CscMatrix::new(2, 2);
    let a = CscMatrix::from_triplets(&[0], &[0], &[-1.0], 1, 2).unwrap();
    let mut qp = QpProblem::new(
        q_obj,
        vec![0.0, 0.0],
        a,
        vec![-(t - 10.0)],
        vec![(t, t), (-t, -t)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    let mut qc = QcqpMatrix::new(2);
    qc.triplets = vec![
        (0, 0, -1.0),
        (0, 1, -(1.0 + eta)),
        (1, 0, -(1.0 + eta)),
        (1, 1, -1.0),
    ];
    qp.set_quadratic_constraints(vec![qc]).unwrap();

    let miqp = MiqpProblem::new(qp, vec![0, 1]).unwrap();
    let res = solve_miqp(&miqp, &default_opts(), &default_cfg());
    assert_eq!(
        res.status,
        SolveStatus::Optimal,
        "strictly feasible Ge integer point must not be pruned as Infeasible: {res:?}"
    );
    assert!((res.solution[0] - t).abs() < 1e-6);
    assert!((res.solution[1] + t).abs() < 1e-6);
}

/// Sentinel 4 (revert-then-fail): Asymmetric lower-triangular-only `QcqpMatrix`.
///
/// `[(0,0,1), (1,0,-10), (1,1,1)]` has no upper off-diagonal entry; without the
/// symmetry guard in `MiqpProblem::is_convex`, `q_to_upper_triangular` drops
/// `(1,0,-10)`, `is_convex` returns `true`, and root tightening returns false
/// `Infeasible` even though `solve_fixed_point` sees LHS = `-3 <= 0` at `(1,1)`.
#[test]
fn sentinel_asymmetric_lower_only_qcqp_rejected_as_nonconvex() {
    let q_obj = CscMatrix::new(2, 2);
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap();
    let mut qp = QpProblem::new(
        q_obj,
        vec![0.0, 0.0],
        a,
        vec![0.0],
        vec![(1.0, 1.0), (1.0, 1.0)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    let mut qc = QcqpMatrix::new(2);
    qc.triplets = vec![(0, 0, 1.0), (1, 0, -10.0), (1, 1, 1.0)];
    qp.set_quadratic_constraints(vec![qc]).unwrap();

    let miqp = MiqpProblem::new(qp, vec![0, 1]).unwrap();
    assert!(
        !miqp.is_convex(),
        "asymmetric QcqpMatrix must be rejected by is_convex"
    );
    let res = solve_miqp(&miqp, &default_opts(), &default_cfg());
    assert!(
        matches!(res.status, SolveStatus::NonConvex(_)),
        "expected NonConvex, got {:?}",
        res.status
    );
}

/// Positive control: certified-PSD `Le` rows (diagonal PSD and non-diagonal
/// strictly PD with an inactive variable) MUST still tighten bounds at root
/// (`nodes_processed == 0` on linearly-infeasible box) rather than being skipped.
#[test]
fn certified_psd_le_rows_still_tighten_at_root() {
    // Case A: diagonal PSD Q = diag(2, 2), Le row: x0^2 + x1^2 + x0 <= 2, x0 in [3, 5].
    // Since Q >= 0, x0 <= 2 is exact necessary condition -> infeasible at root (nodes == 0).
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap();
    let mut qp = QpProblem::new(
        CscMatrix::new(2, 2),
        vec![0.0, 0.0],
        a,
        vec![2.0],
        vec![(3.0, 5.0), (0.0, 5.0)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    let mut qc = QcqpMatrix::new(2);
    qc.triplets = vec![(0, 0, 2.0), (1, 1, 2.0)];
    qp.set_quadratic_constraints(vec![qc]).unwrap();
    let (res, stats) = solve_miqp_with_stats(
        &MiqpProblem::new(qp, vec![0, 1]).unwrap(),
        &default_opts(),
        &default_cfg(),
    );
    assert_eq!(res.status, SolveStatus::Infeasible);
    assert_eq!(
        stats.nodes_processed, 0,
        "certified diagonal PSD Le row must prove infeasibility at root"
    );

    // Case B: non-diagonally-dominant strictly PD [[1, 1.5], [1.5, 3]] embedded in 3 vars
    // (x2 inactive in Q_0), Le row: 1/2 x^T Q_0 x + x2 <= 2, x2 in [3, 5].
    let a3 = CscMatrix::from_triplets(&[0], &[2], &[1.0], 1, 3).unwrap();
    let mut qp3 = QpProblem::new(
        CscMatrix::new(3, 3),
        vec![0.0, 0.0, 0.0],
        a3,
        vec![2.0],
        vec![(0.0, 5.0), (0.0, 5.0), (3.0, 5.0)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    let mut qc3 = QcqpMatrix::new(3);
    qc3.triplets = vec![(0, 0, 1.0), (0, 1, 1.5), (1, 0, 1.5), (1, 1, 3.0)];
    qp3.set_quadratic_constraints(vec![qc3]).unwrap();
    let (res3, stats3) = solve_miqp_with_stats(
        &MiqpProblem::new(qp3, vec![0, 1, 2]).unwrap(),
        &default_opts(),
        &default_cfg(),
    );
    assert_eq!(res3.status, SolveStatus::Infeasible);
    assert_eq!(
        stats3.nodes_processed, 0,
        "Rump-certified PD Le row (with inactive var) must prove infeasibility at root"
    );
}

/// Positive control: certified-NSD `Ge` row still tightens bounds at root and
/// solves feasible instances to the exact integer optimum.
#[test]
fn certified_nsd_ge_row_tightens_at_root_and_solves_feasible() {
    // Infeasible case: -x0^2 + x0 >= 5 with x0 in [0, 4] -> x0 >= 5 contradicts ub=4 at root.
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
    let mut qp = QpProblem::new(
        CscMatrix::new(1, 1),
        vec![0.0],
        a,
        vec![5.0],
        vec![(0.0, 4.0)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    let mut qc = QcqpMatrix::new(1);
    qc.triplets = vec![(0, 0, -2.0)];
    qp.set_quadratic_constraints(vec![qc]).unwrap();
    let (res, stats) = solve_miqp_with_stats(
        &MiqpProblem::new(qp, vec![0]).unwrap(),
        &default_opts(),
        &default_cfg(),
    );
    assert_eq!(res.status, SolveStatus::Infeasible);
    assert_eq!(
        stats.nodes_processed, 0,
        "certified NSD Ge row must prove infeasibility at root"
    );

    // Feasible case: min -x0 s.t. -x0^2 + 3*x0 >= 2, x0 in [0, 5] integer.
    // Integer feasible points: x0=1 (-1+3=2>=2) and x0=2 (-4+6=2>=2). Optimum: x0=2, obj=-2.
    let a2 = CscMatrix::from_triplets(&[0], &[0], &[3.0], 1, 1).unwrap();
    let mut qp2 = QpProblem::new(
        CscMatrix::new(1, 1),
        vec![-1.0],
        a2,
        vec![2.0],
        vec![(0.0, 5.0)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    let mut qc2 = QcqpMatrix::new(1);
    qc2.triplets = vec![(0, 0, -2.0)];
    qp2.set_quadratic_constraints(vec![qc2]).unwrap();
    let res2 = solve_miqp(
        &MiqpProblem::new(qp2, vec![0]).unwrap(),
        &default_opts(),
        &default_cfg(),
    );
    assert!(matches!(
        res2.status,
        SolveStatus::Optimal | SolveStatus::NonconvexGlobal
    ));
    assert!(
        (res2.solution[0] - 2.0).abs() < 1e-5,
        "got {:?}",
        res2.solution
    );
    assert!(
        (res2.objective - (-2.0)).abs() < 1e-4,
        "got {}",
        res2.objective
    );
}

/// Non-convex quadratic constraints (indefinite Le, PSD Ge, nonzero Eq) must be
/// rejected with `NonConvex`.
#[test]
fn nonconvex_quadratic_constraints_rejected() {
    // 1. Indefinite Le: Q = [[1, 2], [2, 1]] (eigenvalues -1, 3)
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap();
    let mut qp = QpProblem::new(
        CscMatrix::new(2, 2),
        vec![0.0, 0.0],
        a,
        vec![5.0],
        vec![(0.0, 5.0), (0.0, 5.0)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    let mut qc = QcqpMatrix::new(2);
    qc.triplets = vec![(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 1.0)];
    qp.set_quadratic_constraints(vec![qc]).unwrap();
    let r = solve_miqp(
        &MiqpProblem::new(qp, vec![0, 1]).unwrap(),
        &default_opts(),
        &default_cfg(),
    );
    assert!(matches!(r.status, SolveStatus::NonConvex(_)));

    // 2. PSD Ge and PSD Eq
    for ct in [ConstraintType::Ge, ConstraintType::Eq] {
        let a1 = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let mut qp1 = QpProblem::new(
            CscMatrix::new(1, 1),
            vec![0.0],
            a1,
            vec![1.0],
            vec![(0.0, 5.0)],
            vec![ct],
        )
        .unwrap();
        let mut qc1 = QcqpMatrix::new(1);
        qc1.triplets = vec![(0, 0, 2.0)];
        qp1.set_quadratic_constraints(vec![qc1]).unwrap();
        let r1 = solve_miqp(
            &MiqpProblem::new(qp1, vec![0]).unwrap(),
            &default_opts(),
            &default_cfg(),
        );
        assert!(matches!(r1.status, SolveStatus::NonConvex(_)));
    }
}

/// Boundary contracts: empty `QcqpMatrix`, stored-zero triplets on `Le`/`Ge`,
/// and duplicate symmetric triplets (summed by `from_triplets`).
#[test]
fn boundary_empty_zero_and_duplicate_symmetric_triplets() {
    // Stored-zero triplet on Le row behaves as a linear row and tightens at root.
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
    let mut qp = QpProblem::new(
        CscMatrix::new(1, 1),
        vec![0.0],
        a,
        vec![2.0],
        vec![(3.0, 5.0)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    let mut qc_zero = QcqpMatrix::new(1);
    qc_zero.triplets = vec![(0, 0, 0.0)];
    qp.set_quadratic_constraints(vec![qc_zero]).unwrap();
    let (r_zero, s_zero) = solve_miqp_with_stats(
        &MiqpProblem::new(qp, vec![0]).unwrap(),
        &default_opts(),
        &default_cfg(),
    );
    assert_eq!(r_zero.status, SolveStatus::Infeasible);
    assert_eq!(s_zero.nodes_processed, 0);

    // Duplicate symmetric triplets: (0,1,0.5) + (0,1,0.5) == (1,0,1.0) -> symmetric [[2,1],[1,2]].
    let a2 = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap();
    let mut qp2 = QpProblem::new(
        CscMatrix::new(2, 2),
        vec![0.0, 0.0],
        a2,
        vec![2.0],
        vec![(3.0, 5.0), (0.0, 5.0)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    let mut qc_dup = QcqpMatrix::new(2);
    qc_dup.triplets = vec![
        (0, 0, 2.0),
        (0, 1, 0.5),
        (0, 1, 0.5),
        (1, 0, 1.0),
        (1, 1, 2.0),
    ];
    qp2.set_quadratic_constraints(vec![qc_dup]).unwrap();
    let m2 = MiqpProblem::new(qp2, vec![0, 1]).unwrap();
    assert!(m2.is_convex());
    let (r_dup, s_dup) = solve_miqp_with_stats(&m2, &default_opts(), &default_cfg());
    assert_eq!(r_dup.status, SolveStatus::Infeasible);
    assert_eq!(s_dup.nodes_processed, 0);
}

/// Malformed `quadratic_constraints` (direct public-field mutation bypassing setter)
/// must be rejected with `NumericalError`, never panic.
#[test]
fn malformed_quadratic_constraints_rejected_with_numerical_error() {
    let base = || {
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, 1.0], 2, 1).unwrap();
        QpProblem::new(
            CscMatrix::new(1, 1),
            vec![0.0],
            a,
            vec![5.0, 5.0],
            vec![(0.0, 2.0)],
            vec![ConstraintType::Le, ConstraintType::Le],
        )
        .unwrap()
    };

    // Wrong length (1 != 2)
    let mut qp_len = base();
    qp_len.quadratic_constraints = vec![QcqpMatrix::new(1)];
    assert_eq!(
        solve_miqp(
            &MiqpProblem::new(qp_len, vec![0]).unwrap(),
            &default_opts(),
            &default_cfg()
        )
        .status,
        SolveStatus::NumericalError
    );

    // Wrong matrix dimension (n=2 != 1)
    let mut qp_dim = base();
    qp_dim.quadratic_constraints = vec![QcqpMatrix::new(2), QcqpMatrix::new(1)];
    assert_eq!(
        solve_miqp(
            &MiqpProblem::new(qp_dim, vec![0]).unwrap(),
            &default_opts(),
            &default_cfg()
        )
        .status,
        SolveStatus::NumericalError
    );

    // Out-of-bounds triplet index
    let mut qp_oob = base();
    let mut bad_oob = QcqpMatrix::new(1);
    bad_oob.triplets.push((1, 0, 1.0));
    qp_oob.quadratic_constraints = vec![bad_oob, QcqpMatrix::new(1)];
    assert_eq!(
        solve_miqp(
            &MiqpProblem::new(qp_oob, vec![0]).unwrap(),
            &default_opts(),
            &default_cfg()
        )
        .status,
        SolveStatus::NumericalError
    );

    // NaN triplet value
    let mut qp_nan = base();
    let mut bad_nan = QcqpMatrix::new(1);
    bad_nan.triplets.push((0, 0, f64::NAN));
    qp_nan.quadratic_constraints = vec![bad_nan, QcqpMatrix::new(1)];
    assert_eq!(
        solve_miqp(
            &MiqpProblem::new(qp_nan, vec![0]).unwrap(),
            &default_opts(),
            &default_cfg()
        )
        .status,
        SolveStatus::NumericalError
    );
}
