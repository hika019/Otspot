use super::*;

/// min -8x subject to x² <= 1/64. The rotated cone contains (1/64, 1/2, x).
#[test]
fn qcqp_ball_original_gap_and_complementarity() {
    let t = std::f64::consts::FRAC_1_SQRT_2;
    let radius_sq = 1.0 / 64.0;
    let p = ConicProblem {
        c: vec![-8.0],
        a: CscMatrix::new(0, 1),
        b: vec![],
        g: csc(&[vec![0.0], vec![0.0], vec![-1.0]], 3, 1),
        h: vec![t * (radius_sq + 0.5), t * (radius_sq - 0.5), 0.0],
        cone: ConeSpec {
            l: 0,
            soc: vec![3],
            extra: vec![],
        },
    };
    let opts = ConicOptions {
        tol: 1e-6,
        ..Default::default()
    };
    let r = solve_socp(&p, &opts);
    assert_eq!(r.status, SolveStatus::Optimal);
    // Undo the orthogonal rotation independently for primal and dual slacks.
    let inverse = |v: &[f64]| (t * (v[0] + v[1]), t * (v[0] - v[1]), v[2]);
    let (u, v, w) = inverse(&r.z);
    let (a, b, c) = inverse(&r.s);
    let primal = -8.0 * r.x[0];
    let dual = -radius_sq * u - 0.5 * v;
    let scale = primal.abs().max(dual.abs()).max(1.0);
    let gap = (primal - dual).abs() / scale;
    let comp = (a * u + b * v + c * w).abs() / scale;
    assert!(
        gap <= opts.tol && comp <= opts.tol,
        "gap={gap:e} comp={comp:e}"
    );
    assert!((primal + 1.0).abs() <= opts.tol);
}

/// A fully invested portfolio with two nonnegative weights and a risk epigraph.
#[test]
fn socp_portfolio_original_gap_and_complementarity() {
    let p = ConicProblem {
        c: vec![0.0, 0.0, 1.0],
        a: csc(&[vec![1.0, 1.0, 0.0]], 1, 3),
        b: vec![1.0],
        g: csc(
            &[
                vec![-1.0, 0.0, 0.0],
                vec![0.0, -1.0, 0.0],
                vec![0.0, 0.0, -1.0],
                vec![-8.0, 0.0, 0.0],
                vec![0.0, -1.0, 0.0],
            ],
            5,
            3,
        ),
        h: vec![0.0; 5],
        cone: ConeSpec {
            l: 2,
            soc: vec![3],
            extra: vec![],
        },
    };
    let opts = ConicOptions {
        tol: 1e-6,
        ..Default::default()
    };
    let r = solve_socp(&p, &opts);
    assert_eq!(r.status, SolveStatus::Optimal);
    let primal = r.x[2];
    let dual = -r.y[0];
    let scale = primal.abs().max(dual.abs()).max(1.0);
    let gap = (primal - dual).abs() / scale;
    let product = |i: usize| r.s[i] * r.z[i];
    let comp = (product(0).abs() + product(1).abs() + (product(2) + product(3) + product(4)).abs())
        / scale;
    assert!(
        gap <= opts.tol && comp <= opts.tol,
        "gap={gap:e} comp={comp:e}"
    );
    // min sqrt(64 x² + (1-x)²) occurs at x=1/65.
    assert!((primal - 8.0 / 65.0_f64.sqrt()).abs() <= opts.tol);
}
