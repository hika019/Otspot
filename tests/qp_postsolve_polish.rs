//! Maros original-space KKT regressions. References come from
//! data/baseline_objectives/maros_meszaros.csv.

use otspot::io::qps::parse_qps;
use otspot::options::{SolverOptions, Tolerance};
use otspot::problem::SolveStatus;
use otspot::qp::certificate::prove_optimal;
use otspot::qp::ipm_solver::outcome::ProblemView;
use otspot::qp::solve_qp_with;
use std::path::Path;

const EPS: f64 = 1e-6;

fn assert_mapped_certificate(name: &str, status: SolveStatus, objective: f64) {
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("data/maros_meszaros")
        .join(format!("{name}.QPS"));
    let p = parse_qps(&input).expect("Maros input");
    let mut opts = SolverOptions::default();
    opts.ipm.eps = EPS;
    opts.tolerance = Some(Tolerance::Custom(EPS));
    opts.timeout_secs = Some(120.);
    let result = solve_qp_with(&p, &opts);
    assert_eq!(result.status, status, "{name}");
    assert!(
        (result.objective - objective).abs() <= EPS * objective.abs().max(1.),
        "{name}: {}",
        result.objective
    );
    assert!(result.stats.postsolve_krylov_ir_skipped, "{name}");
    // The selected iterate can skip Krylov even after earlier retries
    // ran it. Include the cumulative timing across attempts.
    assert_eq!(
        result
            .timing_breakdown
            .expect("IPM timing")
            .postsolve_krylov_ir_us,
        0,
        "{name}"
    );
    let x = &result.solution;
    let y = &result.dual_solution;
    let z = &result.bound_duals;
    let ax = p.a.mat_vec_mul(x).unwrap();
    let qx = p.q.mat_vec_mul(x).unwrap();
    let aty = p.a.transpose().mat_vec_mul(y).unwrap();
    let mut gap = 0.;
    let mut lb = 0;
    let mut ub = p.bounds.iter().filter(|(lo, _)| lo.is_finite()).count();
    // Sum x times stationarity plus signed slack products. For a fixed
    // variable the implicit multiplier equals its unconstrained gradient.
    for (j, &(lo, hi)) in p.bounds.iter().enumerate() {
        let mut stat = qx[j] + p.c[j] + aty[j];
        if lo.is_finite() {
            gap += (x[j] - lo) * z[lb];
            stat -= z[lb];
            lb += 1;
        }
        if hi.is_finite() {
            gap += (hi - x[j]) * z[ub];
            stat += z[ub];
            ub += 1;
        }
        if lo != hi {
            gap += x[j] * stat;
        }
    }
    for ((&rhs, &activity), &lambda) in p.b.iter().zip(&ax).zip(y) {
        gap += (rhs - activity) * lambda;
    }
    let relative = gap.abs() / (result.objective - p.obj_offset).abs().max(1.);
    prove_optimal(&ProblemView::from_problem(&p), x, y, z, relative, EPS)
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
}

#[test]
fn active_lower_bound_aug2dcqp() {
    assert_mapped_certificate("AUG2DCQP", SolveStatus::Optimal, 6.498134739496e6);
}

#[test]
fn large_row_duals_qpcboei2() {
    assert_mapped_certificate("QPCBOEI2", SolveStatus::Optimal, 8.171962244331e6);
}

#[test]
fn cancellation_in_active_rows_stadat1() {
    assert_mapped_certificate("STADAT1", SolveStatus::Optimal, -2.852686404498e7);
}

#[test]
fn preserve_mapped_certificate_qshell() {
    assert_mapped_certificate("QSHELL", SolveStatus::Optimal, 1.572636842999e12);
}

#[test]
fn indefinite_values_remains_local() {
    assert_mapped_certificate("VALUES", SolveStatus::LocallyOptimal, -1.396621144714);
}
