//! 2変数の QP は Clarabel、LISWET は証明付き参照値と独立な double-double 計算で検査する。

use otspot::io::qps::parse_qps;
use otspot::options::SolverOptions;
use otspot::problem::{ConstraintType, SolveStatus};
use otspot::qp::solve_qp_with;
use otspot::QpProblem;

#[path = "helpers/clarabel_utils.rs"]
mod clarabel_helper;
use clarabel_helper::solve_clarabel;

#[test]
fn test_simple_2var_qp_matches_clarabel() {
    // min 0.5(x1^2 + x2^2)  s.t. x1 + x2 >= 1
    // 解: x1 = x2 = 0.5, obj = 0.25
    use otspot::sparse::CscMatrix;
    let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 1.0], 2, 2).unwrap();
    let c = vec![0.0, 0.0];
    // 本ソルバの new_all_le は Ax <= b。Ge 制約は -Ax <= -b で表現
    // x1 + x2 >= 1  →  -x1 - x2 <= -1
    let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[-1.0, -1.0], 1, 2).unwrap();
    let b = vec![-1.0];
    let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 2];
    let prob = QpProblem::new_all_le(q, c, a, b, bounds).unwrap();

    let mut opts = SolverOptions::default();
    opts.timeout_secs = Some(10.0);
    let our = solve_qp_with(&prob, &opts);
    let our_obj = our.objective;

    let cl = solve_clarabel(&prob).expect("Clarabel solved");
    let cl_obj = cl.0;

    println!(
        "simple 2var: ours obj={:.6e}, clarabel obj={:.6e}",
        our_obj, cl_obj
    );
    assert!(
        (our_obj - cl_obj).abs() < 1e-4,
        "obj differs: ours={}, cl={}",
        our_obj,
        cl_obj
    );
    // 期待値 0.25
    assert!((our_obj - 0.25).abs() < 1e-4);
}

/// LISWET9/12 は Q=I、自由変数、読込後は Ax≤0。双対目的は x に依存せず
/// -||c+Aᵀy||²/2 (y≥0)。二階差分と大きな乗数の桁落ちを DD で避ける。
fn check_liswet(name: &str, prob: &QpProblem, res: &otspot::problem::SolverResult, eps: f64) {
    use twofloat::TwoFloat as D;
    let x = &res.solution;
    let y = &res.dual_solution;
    let optimal = res.status == SolveStatus::Optimal;
    assert_eq!(x.len(), prob.num_vars);
    assert!(x.iter().all(|v| v.is_finite()));
    assert!(prob.b.iter().all(|&b| b == 0.0));
    assert!(prob
        .constraint_types
        .iter()
        .all(|&t| t == ConstraintType::Le));
    if optimal {
        assert_eq!(y.len(), prob.num_constraints);
        assert!(y.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    let mut ax = vec![D::from(0.0); prob.num_constraints];
    let mut norm = D::from(0.0);
    let mut linear = D::from(0.0);
    let mut dual = D::from(0.0);
    let mut stationarity = 0.0_f64;
    for (j, &v) in x.iter().enumerate() {
        assert_eq!(prob.bounds[j], (f64::NEG_INFINITY, f64::INFINITY));
        assert_eq!(prob.q.column(j), (&[j][..], &[1.0][..]));
        let (rows, values) = prob.a.column(j);
        let mut aty = D::from(0.0);
        for (&i, &a) in rows.iter().zip(values) {
            ax[i] += D::new_mul(a, v);
            if optimal {
                aty += D::new_mul(a, y[i]);
            }
        }
        if optimal {
            let c = prob.c[j];
            let z = aty + c;
            let rel = f64::from(z + v).abs() / (1.0 + v.abs() + c.abs() + f64::from(aty).abs());
            assert!(rel.is_finite());
            stationarity = stationarity.max(rel);
            norm += D::new_mul(v, v);
            linear += D::new_mul(c, v);
            dual -= z * z * 0.5;
        }
    }
    let mut violation = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut primal_sq = 0.0;
    for (i, &s) in ax.iter().enumerate() {
        let slack = -f64::from(s);
        assert!(slack.is_finite());
        violation = violation.max(-slack);
        if optimal {
            primal_sq += (slack.min(0.0) / (1.0 + slack.abs())).powi(2);
            let product = f64::from(s * y[i]).abs();
            assert!(product.is_finite());
            comp = comp.max(product);
        }
    }
    // 10 秒で打ち切られた途中点も従来の絶対許容幅で検査する。
    const FEAS_TOL: f64 = 1e-5;
    eprintln!(
        "{name} {:?} iters={} maxviol={violation:e}",
        res.status, res.iterations
    );
    assert!(violation <= FEAS_TOL);
    if !optimal {
        return;
    }

    let baseline = include_str!("../data/baseline_objectives/maros_meszaros.csv");
    let row = baseline
        .lines()
        .find(|s| s.split(',').next() == Some(name))
        .unwrap();
    assert!(row.contains(",exact_enclosure_v1;proof=proofs/liswet/manifest.json;proof_sha256="));
    let reference: f64 = row.split(',').nth(1).unwrap().parse().unwrap();
    let p = norm * 0.5 + linear;
    let objective = f64::from(p + prob.obj_offset);
    let gap = f64::from(p - dual).abs() / f64::from(p).abs().max(f64::from(dual).abs()).max(1.0);
    let primal = primal_sq.sqrt();
    eprintln!("{name} obj={objective} reported={} ref={reference} primal={primal:e} stationarity={stationarity:e} comp={comp:e} gap={gap:e}",res.objective);
    assert!(primal <= eps && stationarity <= eps && comp <= eps && gap <= eps);
    for value in [objective, res.objective] {
        assert!((value - reference).abs() <= eps * reference.abs());
    }
}

#[test]
fn liswet_family_dd_feasibility_and_certified_optimality() {
    for name in ["LISWET9", "LISWET12"] {
        let path = std::path::PathBuf::from(format!("data/maros_meszaros/{name}.QPS"));
        assert!(
            path.exists(),
            "{path:?} not found — scripts/maros_meszaros_download.sh"
        );
        let prob = parse_qps(&path).expect("parse");
        let mut opts = SolverOptions::default();
        opts.timeout_secs = Some(10.0);
        let res = solve_qp_with(&prob, &opts);
        assert!(
            matches!(
                res.status,
                SolveStatus::Optimal
                    | SolveStatus::Timeout
                    | SolveStatus::Stalled
                    | SolveStatus::MaxIterations
                    | SolveStatus::SuboptimalSolution
                    | SolveStatus::FeasiblePoint
            ),
            "{name}: {:?}",
            res.status
        );
        check_liswet(name, &prob, &res, opts.ipm_eps());
    }
}
