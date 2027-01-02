//! Correctness tests for the conic (SOCP/QCQP) solver.

use super::*;
use crate::problem::{ConstraintType, LpProblem, SolveStatus};
use otspot_num::sparse::CscMatrix;

fn csc(rows: &[Vec<f64>], nrows: usize, ncols: usize) -> CscMatrix {
    let mut r = Vec::new();
    let mut c = Vec::new();
    let mut v = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            if val != 0.0 {
                r.push(i);
                c.push(j);
                v.push(val);
            }
        }
    }
    CscMatrix::from_triplets(&r, &c, &v, nrows, ncols).unwrap()
}

struct Lcg(u64);
impl Lcg {
    fn next_f(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((self.0 >> 11) as f64) / ((1u64 << 53) as f64);
        lo + (hi - lo) * u
    }
}

#[test]
fn tiny_socp_hand_optimum() {
    // min x0 s.t. ||x1|| <= x0, x1 = 1  => x0* = 1.
    let g = csc(&[vec![-1.0, 0.0], vec![0.0, -1.0]], 2, 2);
    let a = csc(&[vec![0.0, 1.0]], 1, 2);
    let prob = ConicProblem {
        c: vec![1.0, 0.0],
        a,
        b: vec![1.0],
        g,
        h: vec![0.0, 0.0],
        cone: ConeSpec {
            l: 0,
            soc: vec![2],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!((res.objective - 1.0).abs() < 1e-6, "obj={}", res.objective);
    assert!((res.x[0] - 1.0).abs() < 1e-5);
}

#[test]
fn lp_as_socp_matches_simplex() {
    for seed in 0..6u64 {
        let mut rng = Lcg(seed.wrapping_mul(2654435761).wrapping_add(12345));
        let n = 3usize;
        let mineq = 2usize;
        let ub = 5.0;
        let c: Vec<f64> = (0..n).map(|_| rng.next_f(-2.0, 2.0)).collect();
        let mut arows = Vec::new();
        let mut b = Vec::new();
        for _ in 0..mineq {
            let row: Vec<f64> = (0..n).map(|_| rng.next_f(0.0, 1.0)).collect();
            arows.push(row);
            b.push(rng.next_f(3.0, 6.0));
        }
        // LP reference: min c^T x s.t. A x <= b, 0 <= x <= ub.
        let a_lp = csc(&arows, mineq, n);
        let lp = LpProblem::new_general(
            c.clone(),
            a_lp,
            b.clone(),
            vec![ConstraintType::Le; mineq],
            vec![(0.0, ub); n],
            None,
        )
        .unwrap();
        let lp_res = crate::lp::solve_lp_with(&lp, &crate::options::SolverOptions::default());
        assert_eq!(lp_res.status, SolveStatus::Optimal, "seed {seed}");

        // Conic: orthant rows [A x <= b ; x <= ub ; -x <= 0].
        let mut grows = Vec::new();
        let mut h = Vec::new();
        for i in 0..mineq {
            grows.push(arows[i].clone());
            h.push(b[i]);
        }
        for j in 0..n {
            let mut row = vec![0.0; n];
            row[j] = 1.0;
            grows.push(row);
            h.push(ub);
        }
        for j in 0..n {
            let mut row = vec![0.0; n];
            row[j] = -1.0;
            grows.push(row);
            h.push(0.0);
        }
        let m = grows.len();
        let g = csc(&grows, m, n);
        let prob = ConicProblem {
            c: c.clone(),
            a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            b: vec![],
            g,
            h,
            cone: ConeSpec {
                l: m,
                soc: vec![],
                extra: vec![],
            },
        };
        let res = solve_socp(&prob, &ConicOptions::default());
        assert_eq!(
            res.status,
            SolveStatus::Optimal,
            "seed {seed} conic {res:?}"
        );
        assert!(
            (res.objective - lp_res.objective).abs() < 1e-5,
            "seed {seed}: conic {} vs lp {}",
            res.objective,
            lp_res.objective
        );
    }
}

#[test]
fn convex_qp_box_matches_closed_form() {
    // min (1/2) sum p_j x_j^2 + q_j x_j, 0 <= x <= ub, unconstrained opt interior.
    for seed in 0..5u64 {
        let mut rng = Lcg(seed.wrapping_mul(97).wrapping_add(7));
        let n = 3usize;
        let ub = 10.0;
        let mut pdiag = vec![0.0; n];
        let mut q = vec![0.0; n];
        let mut xstar = vec![0.0; n];
        for j in 0..n {
            let pj = rng.next_f(0.5, 3.0);
            let xj = rng.next_f(1.0, 4.0); // interior target
            pdiag[j] = pj;
            q[j] = -pj * xj; // so unconstrained min at x = xj
            xstar[j] = xj;
        }
        let mut prows = vec![vec![0.0; n]; n];
        for j in 0..n {
            prows[j][j] = pdiag[j];
        }
        // linear ineq: x <= ub, -x <= 0
        let mut grows = Vec::new();
        let mut h = Vec::new();
        for j in 0..n {
            let mut r = vec![0.0; n];
            r[j] = 1.0;
            grows.push(r);
            h.push(ub);
        }
        for j in 0..n {
            let mut r = vec![0.0; n];
            r[j] = -1.0;
            grows.push(r);
            h.push(0.0);
        }
        let qp = QcqpProblem {
            n,
            p0: Some(csc(&prows, n, n)),
            q0: q.clone(),
            quad: vec![],
            g_lin: csc(&grows, grows.len(), n),
            h_lin: h,
            a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            b_eq: vec![],
        };
        let res = solve_qcqp(&qp, &ConicOptions::default());
        assert_eq!(res.status, SolveStatus::Optimal, "seed {seed}: {res:?}");
        let mut obj_star = 0.0;
        for j in 0..n {
            obj_star += 0.5 * pdiag[j] * xstar[j] * xstar[j] + q[j] * xstar[j];
        }
        assert!(
            (res.objective - obj_star).abs() < 1e-4,
            "seed {seed}: qcqp {} vs closed {}",
            res.objective,
            obj_star
        );
        for j in 0..n {
            assert!((res.x[j] - xstar[j]).abs() < 1e-3, "seed {seed} x{j}");
        }
    }
}

/// The `box_diag_{n}` QCQP family from `bench_conic_suite`: diagonal box QP
/// with a closed-form optimum. Returns the problem and the analytic optimal
/// objective.
fn box_diag_qcqp(n: usize) -> (QcqpProblem, f64) {
    let mut rng = Lcg((n as u64) * 7919 + 3);
    let mut prows = vec![vec![0.0; n]; n];
    let mut q = vec![0.0; n];
    let mut expected = 0.0;
    for j in 0..n {
        let pj = rng.next_f(0.5, 3.0);
        let xj = rng.next_f(1.0, 4.0);
        prows[j][j] = pj;
        q[j] = -pj * xj;
        expected += 0.5 * pj * xj * xj + q[j] * xj;
    }
    let mut grows = Vec::new();
    let mut h = Vec::new();
    for j in 0..n {
        let mut r = vec![0.0; n];
        r[j] = 1.0;
        grows.push(r);
        h.push(10.0);
        let mut r2 = vec![0.0; n];
        r2[j] = -1.0;
        grows.push(r2);
        h.push(0.0);
    }
    let qp = QcqpProblem {
        n,
        p0: Some(csc(&prows, n, n)),
        q0: q,
        quad: vec![],
        g_lin: csc(&grows, grows.len(), n),
        h_lin: h,
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
    };
    (qp, expected)
}

/// Sentinel for `conic::ipm`'s KKT solve path: this exact case
/// (`box_diag_32` in `bench_conic_suite`) originally converged with a dense
/// KKT + dense LU but hit catastrophic cancellation near mu -> 0
/// (NumericalError) when a fill-reducing sparse LU ran on the fully dense
/// QCQP-bridge KKT matrix (the 55eb7243-class regression); Phase 3a
/// (conic-oom) replaced both with the sparse augmented quasidefinite system
/// in `conic::kkt` (probe -> retry -> equilibration -> DD ladder,
/// no dense KKT anywhere). `bench_conic_suite` is `#[ignore]`d and only runs
/// in the non-gating heavy CI job, so this extraction keeps this numerical
/// stress case guarded by the default CI profile.
#[test]
fn qcqp_box_diag_n32_stays_optimal() {
    let (qp, expected) = box_diag_qcqp(32);
    assert!(
        (expected - (-197.143_159_117_050_7)).abs() < 1e-9,
        "generator drift: expected objective changed to {expected}"
    );
    let res = solve_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        (res.objective - expected).abs() < 1e-3,
        "obj {} vs closed-form {expected}",
        res.objective
    );
}

/// The QCQP-to-SOCP bridge emits one large SOC block per quadratic term
/// (the objective's epigraph here), so its would-be Schur-complement Gram
/// block `H = G^T W^{-2} G` is fully dense: at the IPM's initial iterate
/// (`s = z = e`, NT scaling = identity) the pattern of `H` equals that of
/// `G^T G`, and the SOC epigraph row carries the full `q0` vector, whose
/// outer product alone fills every entry. Runtime NT scaling only mixes
/// further, so density 1.0 here is a lower bound for every iteration. This
/// is exactly the "single huge SOC" case whose normal-equations Gram is dense
/// (`d x d`, `d = nvar` here) however `W^2` is represented -- which is why
/// `conic::kkt` solves the augmented system with the `O(d)` border instead.
#[test]
fn qcqp_bridge_kkt_gram_is_fully_dense() {
    for n in [3usize, 8, 16, 32] {
        let (qp, _) = box_diag_qcqp(n);
        let (conic, nvar, _) = to_conic(&qp).unwrap();
        let mut gd = vec![vec![0.0; nvar]; conic.h.len()];
        let cp = conic.g.col_ptr();
        let ri = conic.g.row_ind();
        let va = conic.g.values();
        for j in 0..nvar {
            for k in cp[j]..cp[j + 1] {
                gd[ri[k]][j] = va[k];
            }
        }
        let mut nnz = 0usize;
        for i in 0..nvar {
            for j in 0..nvar {
                let hij: f64 = gd.iter().map(|row| row[i] * row[j]).sum();
                if hij != 0.0 {
                    nnz += 1;
                }
            }
        }
        assert_eq!(
            nnz,
            nvar * nvar,
            "n={n}: G^T G expected fully dense, got {nnz}/{}",
            nvar * nvar
        );
    }
}

#[test]
fn convex_qcqp_ball_constraint() {
    // min -x0 - x1  s.t.  x0^2 + x1^2 <= 1.  Optimum at (1/sqrt2, 1/sqrt2), obj = -sqrt2.
    let n = 2usize;
    // (1/2) x^T (2 I) x - 1 <= 0  => P = 2I, q = 0, r = -1.
    let p = csc(&[vec![2.0, 0.0], vec![0.0, 2.0]], 2, 2);
    let qp = QcqpProblem {
        n,
        p0: None,
        q0: vec![-1.0, -1.0],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0, 0.0],
            r: -1.0,
        }],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
    };
    let res = solve_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    let want = -(2.0_f64).sqrt();
    assert!(
        (res.objective - want).abs() < 1e-4,
        "obj={} want={}",
        res.objective,
        want
    );
}

#[test]
fn unbounded_lp_detected() {
    // min -x0 s.t. x0 >= 0  (orthant: -x0 <= 0)  => unbounded below.
    let g = csc(&[vec![-1.0]], 1, 1);
    let prob = ConicProblem {
        c: vec![-1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![0.0],
        cone: ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Unbounded, "{res:?}");
}

#[test]
fn infeasible_lp_detected() {
    // x0 <= -1 (row x0 + s = -1, s>=0) and x0 >= 0 (-x0 + s = 0) => infeasible.
    let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
    let prob = ConicProblem {
        c: vec![0.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![-1.0, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
}

/// (キャンセル後の false Infeasible/Unbounded): `solve_socp`'s
/// post-unscale backstop sentinel. Cancel racing in between `ipm::solve`
/// returning (already `SolveStatus::Infeasible`, no in-loop race) and
/// `Equilibrator::unscale_result` finishing must still yield `Timeout`.
///
/// Sentinel: reverting the `opts.stop_requested()` check placed after
/// `unscale_result` in `solve_socp` makes this FAIL with `Infeasible`
/// instead of `Timeout`.
#[test]
fn cancel_race_during_unscale_window_prefers_timeout_over_infeasible() {
    POST_SOLVE_COMMIT_COUNT.with(|c| c.set(0));
    CANCEL_AFTER_POST_SOLVE_COMMIT.with(|c| c.set(Some(1)));

    // Same shape as `infeasible_lp_detected`.
    let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
    let prob = ConicProblem {
        c: vec![0.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![-1.0, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opts = ConicOptions {
        cancel_flag: Some(std::sync::Arc::clone(&cancel)),
        ..ConicOptions::default()
    };
    let res = solve_socp(&prob, &opts);
    CANCEL_AFTER_POST_SOLVE_COMMIT.with(|c| c.set(None));

    assert_eq!(
        res.status,
        SolveStatus::Timeout,
        "cancel racing in during the unscale/re-verify window must yield Timeout, got {res:?}"
    );
}

#[test]
fn misocp_ball_integer_optimum() {
    // max x0 + x1  (min -x0 -x1)  s.t. ||(x0,x1)|| <= sqrt(2.5), x in {0,1,2}^2.
    // Continuous opt ~ (1.118,1.118); integer opt (1,1), obj = -2.
    let n = 2usize;
    let r = 2.5_f64.sqrt();
    // SOC dim 3: s = (r, x0, x1) in Q3.
    let g = csc(&[vec![0.0, 0.0], vec![-1.0, 0.0], vec![0.0, -1.0]], 3, 2);
    let base = ConicProblem {
        c: vec![-1.0, -1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b: vec![],
        g,
        h: vec![r, 0.0, 0.0],
        cone: ConeSpec {
            l: 0,
            soc: vec![3],
            extra: vec![],
        },
    };
    let prob = MisocpProblem {
        base,
        integers: vec![0, 1],
        int_lb: vec![0.0, 0.0],
        int_ub: vec![2.0, 2.0],
    };
    let res = solve_misocp(&prob, &ConicOptions::default(), &BbOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective - (-2.0)).abs() < 1e-4,
        "obj={}",
        res.objective
    );
    assert!((res.x[0] - 1.0).abs() < 1e-4 && (res.x[1] - 1.0).abs() < 1e-4);
}

#[test]
fn miqcp_integer_ball_matches_enumeration() {
    // min -x0 - 2 x1  s.t. x0^2 + x1^2 <= 5, x integer in [0,3]^2.
    // Enumerate: feasible ints with x0^2+x1^2<=5; maximise x0+2x1.
    let n = 2usize;
    let p = csc(&[vec![2.0, 0.0], vec![0.0, 2.0]], 2, 2); // (1/2)x^T(2I)x = x0^2+x1^2
    let qp = QcqpProblem {
        n,
        p0: None,
        q0: vec![-1.0, -2.0],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0, 0.0],
            r: -5.0,
        }],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
    };
    // brute force reference
    let mut best = f64::INFINITY;
    for x0 in 0..=3 {
        for x1 in 0..=3 {
            if (x0 * x0 + x1 * x1) as f64 <= 5.0 {
                let obj = -(x0 as f64) - 2.0 * (x1 as f64);
                if obj < best {
                    best = obj;
                }
            }
        }
    }
    let res = solve_miqcp(
        &qp,
        &[0, 1],
        &[0.0, 0.0],
        &[3.0, 3.0],
        &ConicOptions::default(),
        &BbOptions::default(),
    );
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective - best).abs() < 1e-3,
        "miqcp {} vs brute {}",
        res.objective,
        best
    );
}

/// Benchmark suite across SOCP / QCQP / MISOCP / MIQCP. Writes a CSV report to
/// `/tmp/conic_bench_results.csv`. Run with `--ignored`.
#[test]
#[ignore = "benchmark: run with --ignored; writes /tmp/conic_bench_results.csv"]
fn bench_conic_suite() {
    use std::fmt::Write as _;
    use std::time::Instant;

    let mut csv = String::from(
        "class,name,n,m,status,objective,expected,iters_or_nodes,pres,dres,gap,micros\n",
    );

    // ---- SOCP: min c^T x s.t. ||x||_2 <= 1  => obj = -||c||. ----
    for &n in &[2usize, 5, 10, 20, 40] {
        let mut rng = Lcg((n as u64) * 1009 + 1);
        let c: Vec<f64> = (0..n).map(|_| rng.next_f(-1.0, 1.0)).collect();
        let mut grows = Vec::new();
        let mut h = Vec::new();
        grows.push(vec![0.0; n]);
        h.push(1.0);
        for j in 0..n {
            let mut r = vec![0.0; n];
            r[j] = -1.0;
            grows.push(r);
            h.push(0.0);
        }
        let g = csc(&grows, n + 1, n);
        let prob = ConicProblem {
            c: c.clone(),
            a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            b: vec![],
            g,
            h,
            cone: ConeSpec {
                l: 0,
                soc: vec![n + 1],
                extra: vec![],
            },
        };
        let t0 = Instant::now();
        let res = solve_socp(&prob, &ConicOptions::default());
        let us = t0.elapsed().as_micros();
        let expected = -(c.iter().map(|v| v * v).sum::<f64>().sqrt());
        assert_eq!(res.status, SolveStatus::Optimal, "socp n={n}");
        assert!((res.objective - expected).abs() < 1e-5, "socp n={n}");
        writeln!(
            csv,
            "SOCP,unit_ball_{n},{n},{},{:?},{:.6},{:.6},{},{:.2e},{:.2e},{:.2e},{}",
            prob.m(),
            res.status,
            res.objective,
            expected,
            res.iterations,
            res.residuals.0,
            res.residuals.1,
            res.residuals.2,
            us
        )
        .unwrap();
    }

    // ---- QCQP: diagonal box QP, closed-form optimum. ----
    for &n in &[3usize, 8, 16, 32] {
        let (qp, expected) = box_diag_qcqp(n);
        let t0 = Instant::now();
        let res = solve_qcqp(&qp, &ConicOptions::default());
        let us = t0.elapsed().as_micros();
        assert_eq!(res.status, SolveStatus::Optimal, "qcqp n={n}");
        assert!((res.objective - expected).abs() < 1e-3, "qcqp n={n}");
        writeln!(
            csv,
            "QCQP,box_diag_{n},{n},-,{:?},{:.6},{:.6},{},-,-,-,{}",
            res.status, res.objective, expected, res.iterations, us
        )
        .unwrap();
    }

    // ---- MISOCP / MIQCP: integer point in a ball, brute-force reference. ----
    for &(r2, k) in &[(5.0f64, 3i64), (8.0, 3), (13.0, 4)] {
        let n = 2usize;
        let p = csc(&[vec![2.0, 0.0], vec![0.0, 2.0]], 2, 2);
        let qp = QcqpProblem {
            n,
            p0: None,
            q0: vec![-1.0, -2.0],
            quad: vec![QuadConstraint {
                p,
                q: vec![0.0, 0.0],
                r: -r2,
            }],
            g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            h_lin: vec![],
            a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            b_eq: vec![],
        };
        let mut best = f64::INFINITY;
        for x0 in 0..=k {
            for x1 in 0..=k {
                if (x0 * x0 + x1 * x1) as f64 <= r2 {
                    let obj = -(x0 as f64) - 2.0 * (x1 as f64);
                    if obj < best {
                        best = obj;
                    }
                }
            }
        }
        let t0 = Instant::now();
        let res = solve_miqcp(
            &qp,
            &[0, 1],
            &[0.0, 0.0],
            &[k as f64, k as f64],
            &ConicOptions::default(),
            &BbOptions::default(),
        );
        let us = t0.elapsed().as_micros();
        assert_eq!(res.status, SolveStatus::Optimal, "miqcp r2={r2}");
        assert!((res.objective - best).abs() < 1e-3, "miqcp r2={r2}");
        writeln!(
            csv,
            "MIQCP,int_ball_r2_{r2},{n},-,{:?},{:.6},{:.6},{},-,-,-,{}",
            res.status, res.objective, best, res.nodes, us
        )
        .unwrap();
    }

    std::fs::write("/tmp/conic_bench_results.csv", &csv).unwrap();
}

#[test]
fn nonconvex_bilinear_box_global_min() {
    use super::nonconvex::*;
    // min x0*x1  over [-1,1]^2.  (1/2)x^T P x with P=[[0,1],[1,0]] = x0*x1.
    // Global min = -1 at (-1,1) or (1,-1).
    let n = 2usize;
    let p = csc(&[vec![0.0, 1.0], vec![1.0, 0.0]], 2, 2);
    let qp = NonconvexQcqp {
        n,
        p0: Some(p),
        q0: vec![0.0, 0.0],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![-1.0, -1.0],
        ub: vec![1.0, 1.0],
    };
    let res = solve_global_qcqp(
        &qp,
        &ConicOptions::default(),
        &GlobalOptions::default(),
        None,
    );
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective - (-1.0)).abs() < 1e-3,
        "obj={}",
        res.objective
    );
}

#[test]
fn nonconvex_concave_max_box() {
    use super::nonconvex::*;
    // min -x0^2 over [0,1]  => global min -1 at x0=1.  P0 = [[-2]] => (1/2)(-2)x^2 = -x^2.
    let n = 1usize;
    let p = csc(&[vec![-2.0]], 1, 1);
    let qp = NonconvexQcqp {
        n,
        p0: Some(p),
        q0: vec![0.0],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![0.0],
        ub: vec![1.0],
    };
    let res = solve_global_qcqp(
        &qp,
        &ConicOptions::default(),
        &GlobalOptions::default(),
        None,
    );
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective - (-1.0)).abs() < 1e-3,
        "obj={}",
        res.objective
    );
}

#[test]
fn nonconvex_constraint_hyperbola() {
    use super::nonconvex::*;
    // min x0 + x1 s.t. x0*x1 >= 1, x in [0.1,3]^2.  Global min = 2 at (1,1).
    // x0*x1 >= 1  <=>  -x0*x1 + 1 <= 0.  P = [[0,-1],[-1,0]] => (1/2)x^TPx = -x0*x1.
    let n = 2usize;
    let p = csc(&[vec![0.0, -1.0], vec![-1.0, 0.0]], 2, 2);
    let qp = NonconvexQcqp {
        n,
        p0: None,
        q0: vec![1.0, 1.0],
        quad: vec![GQuadConstraint {
            p,
            q: vec![0.0, 0.0],
            r: 1.0,
        }],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![0.1, 0.1],
        ub: vec![3.0, 3.0],
    };
    let res = solve_global_qcqp(
        &qp,
        &ConicOptions::default(),
        &GlobalOptions::default(),
        None,
    );
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!((res.objective - 2.0).abs() < 5e-3, "obj={}", res.objective);
}

#[test]
fn qp_problem_bridge_solves_convex_qcqp_constraint() {
    use crate::qp::{QcqpMatrix, QpProblem};
    // min -x0-x1  s.t. x0^2+x1^2 <= 1, x>=0.  Optimum (1/sqrt2,1/sqrt2).
    let n = 2usize;
    let q_obj = CscMatrix::new(n, n);
    let c = vec![-1.0, -1.0];
    // one linear row is zero; the quadratic matrix carries the true constraint.
    let a = CscMatrix::from_triplets(&[], &[], &[], 1, n).unwrap();
    let b = vec![1.0];
    let bounds = vec![(0.0, f64::INFINITY); n];
    let mut qc = QcqpMatrix::new(n);
    // constraint uses 1/2 x^T Qc x <= 1, so Qc = 2I.
    qc.triplets.push((0, 0, 2.0));
    qc.triplets.push((1, 1, 2.0));
    let mut qp = QpProblem::new(q_obj, c, a, b, bounds, vec![ConstraintType::Le]).unwrap();
    qp.set_quadratic_constraints(vec![qc]).unwrap();
    let res = solve_qp_problem_as_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective + 2.0_f64.sqrt()).abs() < 1e-4,
        "obj={}",
        res.objective
    );
}

#[test]
fn qp_problem_bridge_rejects_quadratic_ge() {
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 1usize;
    let q_obj = CscMatrix::new(n, n);
    let a = CscMatrix::from_triplets(&[], &[], &[], 1, n).unwrap();
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, 2.0));
    let mut qp = QpProblem::new(
        q_obj,
        vec![0.0],
        a,
        vec![1.0],
        vec![(0.0, 2.0)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    qp.set_quadratic_constraints(vec![qc]).unwrap();
    let res = solve_qp_problem_as_qcqp(&qp, &ConicOptions::default());
    assert!(matches!(res.status, SolveStatus::NotSupported(_)));
}

#[test]
fn nonconvex_miqcp_integer_bilinear() {
    use super::nonconvex::*;
    // min x0*x1  s.t. x0,x1 integer in [-2,2].  Global min = -4 at (-2,2)/(2,-2).
    let n = 2usize;
    let p = csc(&[vec![0.0, 1.0], vec![1.0, 0.0]], 2, 2); // (1/2)x^TPx = x0*x1
    let qp = NonconvexQcqp {
        n,
        p0: Some(p),
        q0: vec![0.0, 0.0],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![-2.0, -2.0],
        ub: vec![2.0, 2.0],
    };
    let res = solve_global_miqcp(
        &qp,
        &[0, 1],
        &ConicOptions::default(),
        &GlobalOptions::default(),
        None,
    );
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective - (-4.0)).abs() < 1e-3,
        "obj={}",
        res.objective
    );
    for k in 0..2 {
        assert!(
            (res.x[k] - res.x[k].round()).abs() < 1e-6,
            "x{k} not integral"
        );
    }
}

/// Codex review R3 (nonconvex.rs:58, "NonconvexQcqp numeric finiteness
/// validation missing"): `NonconvexQcqp::validate` checked dimensions and
/// `lb`/`ub` finiteness but not the objective/constraint data itself.
/// `q0`/`quad[].q`/`quad[].r`/RHS/matrix-coefficient NaN or inf is
/// dimensionally valid, so none of the existing checks catch it, and it
/// flows straight into `build_static`'s node relaxations (`solve_relax_lp`'s
/// `LpProblem::new_general(..).unwrap()`).
///
/// Sentinel: reverting the finiteness checks in `NonconvexQcqp::validate`
/// makes this FAIL by panicking (`LpProblem::new_general` rejects the NaN
/// with `NonFiniteCoefficient` and `solve_relax_lp`'s `.unwrap()` propagates
/// it as a panic) instead of returning `NotSupported`.
#[test]
fn nonconvex_qcqp_rejects_non_finite_q0() {
    use super::nonconvex::*;
    let n = 1usize;
    let qp = NonconvexQcqp {
        n,
        p0: None,
        q0: vec![f64::NAN],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![0.0],
        ub: vec![1.0],
    };
    let res = solve_global_qcqp(
        &qp,
        &ConicOptions::default(),
        &GlobalOptions::default(),
        None,
    );
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "NaN q0 must be rejected, got {res:?}"
    );
    assert!(res.x.is_empty());
}

/// Codex review R3 (nonconvex.rs:58): non-finite `quad[].r` (the quadratic
/// constraint's constant term) is dimension-invisible too and must be
/// rejected the same way as `q0`.
///
/// Sentinel: reverting the `quad[k].r` finiteness check makes this FAIL --
/// `r` reaches `build_relax`'s `h.push(1.0 - r)` as NaN/inf, then
/// `solve_relax_lp`'s `.unwrap()` panics on the resulting non-finite `h`.
#[test]
fn nonconvex_qcqp_rejects_non_finite_quad_constant() {
    use super::nonconvex::*;
    let n = 1usize;
    let p = csc(&[vec![1.0]], 1, 1);
    let qp = NonconvexQcqp {
        n,
        p0: None,
        q0: vec![0.0],
        quad: vec![GQuadConstraint {
            p,
            q: vec![0.0],
            r: f64::INFINITY,
        }],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![0.0],
        ub: vec![1.0],
    };
    let res = solve_global_qcqp(
        &qp,
        &ConicOptions::default(),
        &GlobalOptions::default(),
        None,
    );
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "infinite quad[].r must be rejected, got {res:?}"
    );
    assert!(res.x.is_empty());
}

/// Codex review R3 (nonconvex.rs:809, "solve_global_qcqp does not call
/// opts.validate()"): asymmetric with `solve_misocp`, which validates `prob`,
/// `opts`, and `bb` before touching the search. A NaN `tol` (or any other
/// invalid `ConicOptions`) previously reached the search unrejected.
///
/// Sentinel: dropping `opts.validate()` from `global_core`'s validation chain
/// makes this FAIL -- with no error to reject on, the search runs to
/// completion (`opts.tol` is unused by the LP-relaxation node solve) and
/// returns `Optimal`, not `NotSupported`.
#[test]
fn nonconvex_global_qcqp_rejects_invalid_conic_options() {
    use super::nonconvex::*;
    let n = 1usize;
    let p = csc(&[vec![-2.0]], 1, 1);
    let qp = NonconvexQcqp {
        n,
        p0: Some(p),
        q0: vec![0.0],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![0.0],
        ub: vec![1.0],
    };
    let bad_opts = ConicOptions {
        tol: f64::NAN,
        ..ConicOptions::default()
    };
    let res = solve_global_qcqp(&qp, &bad_opts, &GlobalOptions::default(), None);
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "NaN ConicOptions::tol must be rejected, got {res:?}"
    );
    assert!(res.x.is_empty());
}

/// Codex review R3 (nonconvex.rs:763, "solve_global_miqcp integer index not
/// validated"): `integers` is a bare `&[usize]`, not a validated struct
/// field, so an out-of-range index previously reached `global_core`'s
/// per-node fractional-branching scan (`x[k]` for `k` in `integers`) and
/// panicked on the first root-node relaxation.
///
/// Sentinel: dropping the `validate_integers` call from `global_core`'s
/// validation chain makes this FAIL by panicking (index out of bounds
/// indexing `x[k]`, `x.len() == qp.n == 1`) instead of returning
/// `NotSupported`.
#[test]
fn nonconvex_miqcp_rejects_out_of_range_integer_index() {
    use super::nonconvex::*;
    let n = 1usize;
    let qp = NonconvexQcqp {
        n,
        p0: None,
        q0: vec![1.0],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
        lb: vec![0.0],
        ub: vec![1.0],
    };
    let res = solve_global_miqcp(
        &qp,
        &[1], // qp.n == 1, so index 1 is out of range.
        &ConicOptions::default(),
        &GlobalOptions::default(),
        None,
    );
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "out-of-range integer index must be rejected, got {res:?}"
    );
    assert!(res.x.is_empty());
}

#[test]
fn unbounded_certificate_is_improving_ray() {
    // min -x0 s.t. x0 >= 0  => unbounded; ray d has c·d < 0.
    let g = csc(&[vec![-1.0]], 1, 1);
    let prob = ConicProblem {
        c: vec![-1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![0.0],
        cone: ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Unbounded);
    let d = res.primal_ray.expect("unbounded must carry a ray");
    let cd: f64 = prob.c.iter().zip(&d).map(|(a, b)| a * b).sum();
    assert!(cd < -1e-6, "ray must be improving: c·d={cd}");
}

#[test]
fn infeasible_certificate_is_farkas() {
    // x0 <= -1 and x0 >= 0  => infeasible.  Certificate (y,z): b·y + h·z < 0,
    // A^T y + G^T z ≈ 0, z >= 0.
    let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
    let prob = ConicProblem {
        c: vec![0.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![-1.0, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Infeasible);
    let (_y, z) = res
        .infeas_cert
        .expect("infeasible must carry a Farkas certificate");
    // z in orthant dual (>= 0).
    for &zi in &z {
        assert!(zi >= -1e-6, "z must lie in K*: {zi}");
    }
    // h·z < 0 (b empty here) certifies infeasibility direction.
    let hz: f64 = prob.h.iter().zip(&z).map(|(a, b)| a * b).sum();
    assert!(hz < 1e-6, "Farkas value h·z should be <= 0-ish: {hz}");
}

// ---------------------------------------------------------------------------
// MISOCP branch-and-bound status classification sentinels.
//
// These pin the state table of `solve_misocp`: an inconclusive search (node
// numerical failures, node limit, deadline) must never be promoted to a
// proven `Infeasible` / `Optimal`.
// ---------------------------------------------------------------------------

/// `min x` s.t. `x >= 1/2`, integer `x ∈ [0, 2]`. The root relaxation is
/// fractional (x = 1/2); the down child (x fixed to 0) is infeasible and the
/// up child yields the integer optimum x = 1.
fn half_int_lp() -> MisocpProblem {
    let g = csc(&[vec![-1.0]], 1, 1);
    let base = ConicProblem {
        c: vec![1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![-0.5],
        cone: ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        },
    };
    MisocpProblem {
        base,
        integers: vec![0],
        int_lb: vec![0.0],
        int_ub: vec![2.0],
    }
}

/// `x0 <= -1` and `x0 >= 0` (proven infeasible) with one integer variable.
fn infeasible_int_lp() -> MisocpProblem {
    let g = csc(&[vec![1.0, 0.0], vec![-1.0, 0.0]], 2, 2);
    let base = ConicProblem {
        c: vec![0.0, 0.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
        b: vec![],
        g,
        h: vec![-1.0, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    MisocpProblem {
        base,
        integers: vec![1],
        int_lb: vec![0.0],
        int_ub: vec![5.0],
    }
}

#[test]
fn misocp_unresolved_nodes_do_not_prove_infeasibility() {
    // max_iter = 0 makes every node relaxation return MaxIterations without a
    // certificate: nothing was proven, so the empty search must report
    // NumericalError, never a false Infeasible (the pre-fix behaviour).
    let opts = ConicOptions {
        max_iter: 0,
        ..ConicOptions::default()
    };
    let res = solve_misocp(&half_int_lp(), &opts, &BbOptions::default());
    assert_eq!(res.status, SolveStatus::NumericalError, "{res:?}");
    assert!(res.x.is_empty());
}

/// (キャンセル後の false Infeasible/Unbounded): MISOCP 最終分類の
/// stop check sentinel. Cancel racing in right after the root node's Farkas
/// certificate prunes the stack empty (proven, no per-node race) must still
/// yield `Timeout`, not the global `Infeasible` the exhaustive-but-cancelled
/// search would otherwise report.
///
/// Sentinel: reverting the `opts.stop_requested()` branch added right before
/// `debug_assert!(proven); SolveStatus::Infeasible` in `solve_misocp` makes
/// this FAIL with `Infeasible` instead of `Timeout`.
#[test]
fn cancel_race_before_misocp_final_infeasible_classification_prefers_timeout() {
    misocp::FINAL_CLASSIFICATION_COMMIT_COUNT.with(|c| c.set(0));
    misocp::CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT.with(|c| c.set(Some(1)));

    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opts = ConicOptions {
        cancel_flag: Some(std::sync::Arc::clone(&cancel)),
        ..ConicOptions::default()
    };
    let res = solve_misocp(&infeasible_int_lp(), &opts, &BbOptions::default());
    misocp::CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT.with(|c| c.set(None));

    assert_eq!(
        res.status,
        SolveStatus::Timeout,
        "cancel racing in right before the final Infeasible classification must yield Timeout, got {res:?}"
    );
    assert!(res.x.is_empty());
}

#[test]
fn misocp_certified_infeasible_returns_infeasible() {
    // Every leaf is pruned by a Farkas certificate: Infeasible is proven.
    let res = solve_misocp(
        &infeasible_int_lp(),
        &ConicOptions::default(),
        &BbOptions::default(),
    );
    assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
    assert!(res.x.is_empty());
}

#[test]
fn misocp_exhaustive_search_without_failures_is_optimal() {
    // Incumbent + fully exhausted search + zero node failures => Optimal.
    let res = solve_misocp(
        &half_int_lp(),
        &ConicOptions::default(),
        &BbOptions::default(),
    );
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!((res.objective - 1.0).abs() < 1e-6, "obj={}", res.objective);
    assert!((res.x[0] - 1.0).abs() < 1e-6);
}

#[test]
fn misocp_node_limit_with_incumbent_is_suboptimal() {
    // Node order: root (fractional), then the up child (integer incumbent
    // x = 1); the down child is still pending when max_nodes = 2 hits, so the
    // incumbent is not proven optimal.
    let bb = BbOptions {
        max_nodes: 2,
        ..BbOptions::default()
    };
    let res = solve_misocp(&half_int_lp(), &ConicOptions::default(), &bb);
    assert_eq!(res.status, SolveStatus::SuboptimalSolution, "{res:?}");
    assert!((res.x[0] - 1.0).abs() < 1e-6);
}

#[test]
fn misocp_node_limit_without_incumbent_is_max_iterations() {
    // max_nodes = 0 explores nothing; even on an infeasible instance the
    // search proved nothing, so it must report MaxIterations, never a false
    // Infeasible (the pre-fix behaviour).
    let bb = BbOptions {
        max_nodes: 0,
        ..BbOptions::default()
    };
    let res = solve_misocp(&infeasible_int_lp(), &ConicOptions::default(), &bb);
    assert_eq!(res.status, SolveStatus::MaxIterations, "{res:?}");
    assert_eq!(res.nodes, 0);
    assert!(res.x.is_empty());
}

/// Queue `plan` as `misocp`'s per-node relaxation-status fault plan, run `f`,
/// then clear it (so a panic inside `f` cannot leak state into other tests).
/// Mirrors `nonconvex::tests::with_relax_plan`.
fn with_node_plan<R>(plan: Vec<Option<SolveStatus>>, f: impl FnOnce() -> R) -> R {
    misocp::NODE_STATUS_PLAN.with(|p| *p.borrow_mut() = std::collections::VecDeque::from(plan));
    let out = f();
    misocp::NODE_STATUS_PLAN.with(|p| p.borrow_mut().clear());
    out
}

#[test]
fn misocp_incumbent_with_failed_node_is_suboptimal() {
    // Incumbent found, but one node relaxation failed without a certificate:
    // the search is not exhaustive, so Optimal must not be claimed.
    //
    // `half_int_lp` visits three nodes deterministically (down pushed before up,
    // LIFO): node 1 root (x0 = 0.5, fractional), node 2 up child (integer
    // incumbent x0 = 1, obj = 1), node 3 down child (normally Farkas-pruned).
    // The plan forces node 3 to fail *without* a certificate -- a deterministic
    // node failure that does not depend on any per-node iteration count -- so
    // `numerical_failures > 0` while the node-2 incumbent stands.
    let plan = vec![None, None, Some(SolveStatus::NumericalError)];
    let res = with_node_plan(plan, || {
        solve_misocp(
            &half_int_lp(),
            &ConicOptions::default(),
            &BbOptions::default(),
        )
    });
    assert_eq!(res.status, SolveStatus::SuboptimalSolution, "{res:?}");
    assert_eq!(res.nodes, 3, "all three nodes must be visited");
    assert!((res.objective - 1.0).abs() < 1e-6, "obj={}", res.objective);
    assert!((res.x[0] - 1.0).abs() < 1e-6, "x0={}", res.x[0]);
}

#[test]
fn misocp_expired_deadline_returns_timeout() {
    // A deadline that has already passed stops the search before any node:
    // Timeout, no incumbent, and definitely not Infeasible.
    let bb = BbOptions {
        deadline: Some(std::time::Instant::now()),
        ..BbOptions::default()
    };
    let res = solve_misocp(&half_int_lp(), &ConicOptions::default(), &bb);
    assert_eq!(res.status, SolveStatus::Timeout, "{res:?}");
    assert_eq!(res.nodes, 0);
    assert!(res.x.is_empty());
}

#[test]
fn misocp_preset_cancel_returns_before_first_node() {
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let opts = ConicOptions {
        cancel_flag: Some(cancel),
        ..ConicOptions::default()
    };
    let res = solve_misocp(&half_int_lp(), &opts, &BbOptions::default());
    assert_eq!(res.status, SolveStatus::Timeout, "{res:?}");
    assert_eq!(res.nodes, 0);
}

/// (キャンセル後の false Infeasible/Unbounded): `RayVerdict::Unbounded`
/// の直接 return 直前 stop check sentinel. Same fixture as
/// `unbounded_ray_with_all_integers_already_fixed_keeps_x_empty` (all
/// integers already fixed at the root, verified ray certifies the
/// mixed-integer problem unbounded immediately). Cancel racing in right
/// before the hard `return MisocpResult { status: Unbounded, .. }` must
/// still yield `Timeout`.
///
/// Sentinel: reverting the `opts.stop_requested()` check added right before
/// that `return` in `solve_misocp` makes this FAIL with `Unbounded` instead
/// of `Timeout`.
#[test]
fn cancel_race_before_misocp_unbounded_return_prefers_timeout() {
    misocp::UNBOUNDED_RETURN_COMMIT_COUNT.with(|c| c.set(0));
    misocp::CANCEL_AFTER_UNBOUNDED_RETURN_COMMIT.with(|c| c.set(Some(1)));

    let n = 2usize;
    let base = ConicProblem {
        c: vec![-1.0, 0.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b: vec![],
        g: csc(&[vec![-1.0, 0.0]], 1, n),
        h: vec![0.0],
        cone: ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        },
    };
    let prob = MisocpProblem {
        base,
        integers: vec![1],
        int_lb: vec![0.0],
        int_ub: vec![0.0],
    };
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opts = ConicOptions {
        cancel_flag: Some(std::sync::Arc::clone(&cancel)),
        ..ConicOptions::default()
    };
    let res = solve_misocp(&prob, &opts, &BbOptions::default());
    misocp::CANCEL_AFTER_UNBOUNDED_RETURN_COMMIT.with(|c| c.set(None));

    assert_eq!(
        res.status,
        SolveStatus::Timeout,
        "cancel racing in right before the RayVerdict::Unbounded return must yield Timeout, got {res:?}"
    );
    assert!(res.x.is_empty());
}

/// P2-A (レビュー指摘): `solve_misocp` の最終分類は Infeasible と
/// Optimal の両方が同一の `proven` (探索木完全消尽) シグナルに支えられており、
/// 一方だけ backstop すると非対称になる。`half_int_lp` (同じ fixture が
/// `misocp_exhaustive_search_without_failures_is_optimal` で使われている,
/// 通常は Optimal を返す) で、最終分類直前に cancel が観測されれば
/// incumbent が真に最適であっても Timeout を優先すること。
///
/// Sentinel: `solve_misocp` の `proven && opts.stop_requested()` 分岐
/// (incumbent-あり側) を revert すると `Optimal` が返り FAIL する。
#[test]
fn cancel_race_before_misocp_optimal_classification_prefers_timeout() {
    misocp::FINAL_CLASSIFICATION_COMMIT_COUNT.with(|c| c.set(0));
    misocp::CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT.with(|c| c.set(Some(1)));

    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let opts = ConicOptions {
        cancel_flag: Some(std::sync::Arc::clone(&cancel)),
        ..ConicOptions::default()
    };
    let res = solve_misocp(&half_int_lp(), &opts, &BbOptions::default());
    misocp::CANCEL_AFTER_FINAL_CLASSIFICATION_COMMIT.with(|c| c.set(None));

    assert_eq!(
        res.status,
        SolveStatus::Timeout,
        "cancel racing in right before the final Optimal classification must yield Timeout even though the incumbent is truly optimal, got {res:?}"
    );
    assert!(
        !res.x.is_empty(),
        "incumbent must still be reported under Timeout"
    );
}

#[test]
fn misocp_rounds_and_rechecks_integer_incumbent() {
    // The relaxation optimum is x=0.9999995, within int_tol of 1, but the
    // rounded point violates x<=0.9999995. The only integer-feasible point is
    // x=0, so the near-integer relaxation must be branched rather than
    // reported as the optimum.
    let base = ConicProblem {
        c: vec![-1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g: CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 1).unwrap(),
        h: vec![0.999_999_5, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    let prob = MisocpProblem {
        base,
        integers: vec![0],
        int_lb: vec![0.0],
        int_ub: vec![1.0],
    };
    let res = solve_misocp(&prob, &ConicOptions::default(), &BbOptions::default());
    assert!(
        matches!(
            res.status,
            SolveStatus::Optimal | SolveStatus::SuboptimalSolution
        ),
        "{res:?}"
    );
    assert_eq!(res.x, vec![0.0]);
    assert_eq!(res.objective, 0.0);
}

#[test]
fn misocp_mid_search_deadline_keeps_incumbent() {
    // Wider instance (37 nodes): max x0+x1+x2 in a ball of r^2 = 30, integers
    // in [0, 5]^3; the incumbent lands by node 2 of 37. The mid-search
    // deadline is injected by node count via `misocp::DEADLINE_AFTER_NODE`, not
    // a wall-clock `Instant`: B&B is single-threaded and its node sequence
    // depends only on `prob`/`opts` (a node relaxation never sees the
    // deadline), so re-running visits the same nodes in the same order.
    // Forcing the deadline at a fixed node count reproduces "deadline hit mid-
    // search, incumbent kept" with zero timing dependence. The previous wall-
    // clock version (deadline = full-run time / 2) flaked under competing CPU
    // load (2/10 runs), because the deadline run's per-node cost relative to
    // the calibration run's is not guaranteed under OS/CPU jitter.
    let n = 3usize;
    let r2 = 30.0_f64;
    let mut grows = vec![vec![0.0; n]];
    let mut h = vec![r2.sqrt()];
    for j in 0..n {
        let mut row = vec![0.0; n];
        row[j] = -1.0;
        grows.push(row);
        h.push(0.0);
    }
    let g = csc(&grows, n + 1, n);
    let base = ConicProblem {
        c: vec![-1.0; n],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b: vec![],
        g,
        h,
        cone: ConeSpec {
            l: 0,
            soc: vec![n + 1],
            extra: vec![],
        },
    };
    let prob = MisocpProblem {
        base,
        integers: vec![0, 1, 2],
        int_lb: vec![0.0; n],
        int_ub: vec![5.0; n],
    };
    let full = solve_misocp(&prob, &ConicOptions::default(), &BbOptions::default());
    assert!(!full.x.is_empty(), "calibration run must find an incumbent");
    assert!(
        full.nodes >= 4,
        "instance too small to test a mid-search cut: {full:?}"
    );
    // Cut after the incumbent lands (node 2) but well before exhaustion
    // (node full.nodes), so the injected deadline lands mid-search.
    let cut = full.nodes / 2;
    let _guard = misocp::DeadlineAfterNodeGuard::new(cut);
    let res = solve_misocp(&prob, &ConicOptions::default(), &BbOptions::default());
    drop(_guard);
    assert_eq!(res.status, SolveStatus::Timeout, "{res:?}");
    assert!(!res.x.is_empty(), "incumbent must be preserved on timeout");
    assert_eq!(
        res.nodes, cut,
        "deadline hook must cut exactly at the injected node count"
    );
    assert!(
        res.nodes < full.nodes,
        "deadline must actually cut the search"
    );
}

/// PR #25 review (misocp.rs, "Don't certify MISOCP unbounded from fractional
/// relaxations"): an unbounded *relaxation* only proves the mixed-integer
/// problem unbounded once every integer variable is already fixed in that
/// node -- otherwise the ray says nothing about integer-feasibility.
///
/// `x0` is integer in `{0,1}` but pinned to `0.5` by two opposing base-problem
/// orthant rows (`x0 <= 0.5`, `-x0 <= -0.5`) unrelated to branching, so no
/// integer `x0` is feasible; `x1` is free with objective `-x1` (one active row
/// `x1 >= 0`, exactly `unbounded_lp_detected`'s shape), so the *relaxation*
/// (ignoring integrality) is genuinely unbounded along `x1` at the root.
/// Independent oracle: `x0 = 0.5` has no integer solution, so the true problem
/// has an empty feasible set — correct status `Infeasible`, never `Unbounded`.
///
/// (Pinning `x0` via an `A`-equality row instead of two `G` rows also proves
/// the point, but empirically stalls the IPM at `MaxIterations` before any
/// certificate forms, so the `G`-only construction is used — it reaches a
/// clean verified ray in 5 iterations.)
///
/// Sentinel: reverting to an unconditional `SolveStatus::Unbounded` return on
/// the root's verified ray (the pre-fix behaviour) makes this FAIL with
/// `Unbounded` instead of `Infeasible`.
#[test]
fn misocp_unbounded_relaxation_before_integer_fixing_does_not_certify_unbounded() {
    let n = 2usize;
    let base = ConicProblem {
        c: vec![0.0, -1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b: vec![],
        g: csc(&[vec![1.0, 0.0], vec![-1.0, 0.0], vec![0.0, -1.0]], 3, n),
        h: vec![0.5, -0.5, 0.0],
        cone: ConeSpec {
            l: 3,
            soc: vec![],
            extra: vec![],
        },
    };
    let prob = MisocpProblem {
        base,
        integers: vec![0],
        int_lb: vec![0.0],
        int_ub: vec![1.0],
    };
    let res = solve_misocp(&prob, &ConicOptions::default(), &BbOptions::default());
    assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
    assert!(res.x.is_empty());
}

/// PR #25 review (misocp.rs, "Reject NaN integrality tolerances before
/// branching"): `int_tol = NaN` must be rejected up front, not silently
/// break the fractional-vs-integer comparisons in the B&B loop.
///
/// `half_int_lp` (`min x` s.t. `x >= 1/2`, integer `x` in `[0, 2]`) has root
/// relaxation `x = 0.5` (fractional) and true integer optimum `x = 1`. With
/// `int_tol = NaN`, `worst = bb.int_tol` starts at `NaN` and every
/// `dist > worst` comparison is `false` (NaN comparisons are never `true`),
/// so `branch` never gets set and the fractional root is silently accepted
/// as if integer-feasible.
///
/// Sentinel: dropping the `bb.validate()` call in `solve_misocp` makes this
/// FAIL with `MisocpResult { status: Optimal, x: [0.5], .. }` (a fractional
/// point certified as the integer optimum), instead of `NotSupported`.
#[test]
fn misocp_nan_int_tol_is_rejected_not_silently_accepted() {
    let bb = BbOptions {
        int_tol: f64::NAN,
        ..BbOptions::default()
    };
    let res = solve_misocp(&half_int_lp(), &ConicOptions::default(), &bb);
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "NaN int_tol must be rejected, got {res:?}"
    );
    assert!(res.x.is_empty());
}

// ---------------------------------------------------------------------------
// IPM Farkas-certificate sentinels for degenerate (fixed-variable) nodes.
// ---------------------------------------------------------------------------

/// Verify a Farkas certificate `(y, z)`: `z ∈ K*`, `A^T y + G^T z ≈ 0`, and
/// `b·y + h·z < 0`.
fn assert_farkas(prob: &ConicProblem, y: &[f64], z: &[f64]) {
    let tol = 1e-6;
    for (i, &zi) in z.iter().enumerate().take(prob.cone.l) {
        assert!(zi >= -tol, "z[{i}] = {zi} must lie in K*");
    }
    let mut off = prob.cone.l;
    for &d in &prob.cone.soc {
        let nr = z[off + 1..off + d]
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        assert!(z[off] >= nr - tol, "SOC block at {off} not in K*");
        off += d;
    }
    let mut ray = vec![0.0; prob.n()];
    let at = prob.a.transpose();
    let gt = prob.g.transpose();
    let aty = at.mat_vec_mul(y).unwrap();
    let gtz = gt.mat_vec_mul(z).unwrap();
    for i in 0..prob.n() {
        ray[i] = aty[i] + gtz[i];
    }
    let res = ray.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(res < tol, "A^T y + G^T z must vanish, got {res}");
    let val = prob.b.iter().zip(y).map(|(a, b)| a * b).sum::<f64>()
        + prob.h.iter().zip(z).map(|(a, b)| a * b).sum::<f64>();
    assert!(val < -tol, "b·y + h·z must be negative, got {val}");
}

#[test]
fn socp_degenerate_fixed_var_infeasible_gets_certificate() {
    // B&B down-child shape: x fixed to 0 by branching bounds while the base
    // problem requires x >= 1/2. Before the per-iteration certificate check
    // the IPM diverged to non-finite iterates and reported MaxIterations /
    // NumericalError, so branch-and-bound could not prune this node soundly.
    let g = csc(&[vec![-1.0], vec![1.0], vec![-1.0]], 3, 1);
    let prob = ConicProblem {
        c: vec![1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![-0.5, 0.0, 0.0],
        cone: ConeSpec {
            l: 3,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
    let (y, z) = res.infeas_cert.expect("must carry a Farkas certificate");
    assert_farkas(&prob, &y, &z);
}

#[test]
fn socp_fixed_var_soc_infeasible_gets_certificate() {
    // B&B up-child shape: x0 fixed to 2 by branching bounds while the SOC
    // ball only allows x0 <= sqrt(2.5). Same failure mode as above but with
    // the conflict inside the SOC block.
    let r = 2.5_f64.sqrt();
    let rows = vec![
        vec![1.0, 0.0],
        vec![-1.0, 0.0],
        vec![0.0, 1.0],
        vec![0.0, -1.0],
        vec![0.0, 0.0],
        vec![-1.0, 0.0],
        vec![0.0, -1.0],
    ];
    let h = vec![2.0, -2.0, 2.0, 0.0, r, 0.0, 0.0];
    let g = csc(&rows, 7, 2);
    let prob = ConicProblem {
        c: vec![-1.0, -1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
        b: vec![],
        g,
        h,
        cone: ConeSpec {
            l: 4,
            soc: vec![3],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
    let (y, z) = res.infeas_cert.expect("must carry a Farkas certificate");
    assert_farkas(&prob, &y, &z);
}

#[test]
fn cone_membership_check_covers_all_branches() {
    let blk = super::cone::Blocks::new(&ConeSpec {
        l: 2,
        soc: vec![3],
        extra: vec![],
    });
    let tol = 1e-9;
    // Interior point: inside.
    assert!(super::cone::in_cone(&blk, &[1.0, 2.0, 2.0, 1.0, 1.0], tol));
    // Orthant violation.
    assert!(!super::cone::in_cone(
        &blk,
        &[-1.0, 2.0, 2.0, 1.0, 1.0],
        tol
    ));
    // SOC violation (head < ||rest||).
    assert!(!super::cone::in_cone(&blk, &[1.0, 2.0, 1.0, 1.0, 1.0], tol));
    // Boundary within tolerance: accepted.
    assert!(super::cone::in_cone(&blk, &[0.0, 0.0, 1.0, 1.0, 0.0], tol));
}

/// NaN / ±inf な slack は `vi < -tol` / `v0 < nr - tol` 比較で偽になり
/// 「cone 内」と誤認される欠陥を検証する。到達経路: `misocp.rs::conic_feasible`
/// の conic 行は `in_cone` を直接通る (overflow は SOC rest の二乗和が inf に
/// 立、sqrt で inf、二乗和内の inf+(-inf) は NaN)。手計算オラクル: NaN >= t は
/// 常に偽。
/// sentinel: 各比較を `<` 形に戻すと NaN slack が素通りし FAIL。
#[test]
fn cone_membership_rejects_non_finite_slack() {
    let blk = super::cone::Blocks::new(&ConeSpec {
        l: 2,
        soc: vec![3],
        extra: vec![],
    });
    let tol = 1e-9;
    // Orthant component NaN。
    assert!(!super::cone::in_cone(
        &blk,
        &[f64::NAN, 2.0, 2.0, 1.0, 1.0],
        tol
    ));
    // Orthant component +inf は従来同様 cone 内扱い (`inf < -tol` は偽)。
    assert!(super::cone::in_cone(
        &blk,
        &[f64::INFINITY, 2.0, 2.0, 1.0, 1.0],
        tol
    ));
    // SOC head −inf: reject (従来同様)。
    assert!(!super::cone::in_cone(
        &blk,
        &[0.0, 0.0, f64::NEG_INFINITY, 1.0, 1.0],
        tol
    ));
    // SOC rest の二乗和が overflow → nr = inf → reject (旧実装は
    // `v0 < inf` が偽で素通り: この手の点は帯内/帯外どちらとも扱えない)。
    assert!(!super::cone::in_cone(
        &blk,
        &[0.0, 2.0, 1e200, 1e200, 1.0],
        tol
    ));
    // SOC head NaN。
    assert!(!super::cone::in_cone(
        &blk,
        &[0.0, f64::NAN, 2.0, 1.0, 1.0],
        tol
    ));
}

// ---------------------------------------------------------------------------
// Scale-invariance sentinels for the certificate checks. The Farkas /
// improving-ray tests must be immune to problem data scale: a large bound V
// must neither fake a certificate (false Infeasible / Unbounded) nor mask a
// genuine one.
// ---------------------------------------------------------------------------

/// `min -x` s.t. `0 <= x <= v` (optimal x = v, objective -v).
fn box_lp(v: f64) -> ConicProblem {
    let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
    ConicProblem {
        c: vec![-1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![v, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    }
}

#[test]
fn socp_large_bound_box_scale_sweep_is_optimal() {
    for v in [1e6f64, 1e9, 1e10] {
        let res = solve_socp(&box_lp(v), &ConicOptions::default());
        assert_eq!(res.status, SolveStatus::Optimal, "V={v:e}: {res:?}");
        assert!(
            (res.objective + v).abs() <= 1e-6 * v,
            "V={v:e}: obj={}",
            res.objective
        );
    }
}

#[test]
fn socp_extreme_scale_never_falsely_conclusive() {
    // At V >= 1e12 the dense IPM stalls short of the 1e-9 relative tolerance
    // (measured: objective approaches -V monotonically, MaxIterations). The
    // stall is honest; what must never happen is a fake proof: the old
    // magnitude heuristics (cx < -1e11 && ||x|| > 1e8) declared these
    // trivially bounded boxes Unbounded.
    for v in [1e12f64, 1e14] {
        let res = solve_socp(&box_lp(v), &ConicOptions::default());
        assert_ne!(res.status, SolveStatus::Unbounded, "V={v:e}: {res:?}");
        assert_ne!(res.status, SolveStatus::Infeasible, "V={v:e}: {res:?}");
        assert!(res.primal_ray.is_none(), "V={v:e}: unproven ray");
        assert!(res.infeas_cert.is_none(), "V={v:e}: unproven cert");
    }
}

#[test]
fn misocp_fixed_integer_at_large_scale_solves() {
    // Feasible root with the integer fixed at 1e10 by its bounds. The fixed
    // pair used to be encoded as `x <= v`, `-x <= -v` orthant rows whose
    // empty slack interior stalled the IPM, and the scale-dependent Farkas
    // ratio then promoted the stall to a false Infeasible.
    let v = 1e10f64;
    let g = csc(&[vec![1.0]], 1, 1);
    let base = ConicProblem {
        c: vec![1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![2.0 * v],
        cone: ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        },
    };
    let mp = MisocpProblem {
        base,
        integers: vec![0],
        int_lb: vec![v],
        int_ub: vec![v],
    };
    let res = solve_misocp(&mp, &ConicOptions::default(), &BbOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.x[0] - v).abs() <= 1e-6 * v,
        "x={} want {v:e}",
        res.x[0]
    );
}

#[test]
fn socp_large_scale_true_infeasible_gets_certificate() {
    // Reverse-direction sentinel: tightening the Farkas verification must not
    // blind it. `x <= V` vs `x >= V + margin` at V = 1e10, with the margin at
    // 1e-6 relative (well above the 1e-9 verification tolerance) and at 1e0
    // relative.
    let v = 1e10f64;
    for margin in [1e-6 * v, v] {
        let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
        let prob = ConicProblem {
            c: vec![0.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
            b: vec![],
            g,
            h: vec![v, -(v + margin)],
            cone: ConeSpec {
                l: 2,
                soc: vec![],
                extra: vec![],
            },
        };
        let res = solve_socp(&prob, &ConicOptions::default());
        assert_eq!(
            res.status,
            SolveStatus::Infeasible,
            "margin={margin:e}: {res:?}"
        );
        let (y, z) = res
            .infeas_cert
            .expect("true infeasibility must carry a certificate");
        assert_farkas(&prob, &y, &z);
    }
}

#[test]
fn nt_scaling_block_diagonal_invariants() {
    // Independent recomputation of the Nesterov--Todd scaling invariants for
    // the block-diagonal `Scaling` representation: `W z = Winv s = lambda`,
    // `W` and `Winv` are mutual inverses, and `s = W^2 z` (equivalently
    // `z = Winv^2 s`). Exercises the orthant part and two differently-sized
    // SOC blocks so both the diagonal and the SOC code paths are checked.
    use super::cone::{self, Blocks};

    let cone_spec = ConeSpec {
        l: 2,
        soc: vec![3, 4],
        extra: vec![],
    };
    let blk = Blocks::new(&cone_spec);
    // Strictly interior points: orthant coordinates > 0, SOC blocks with
    // `s[0] > ||s[1:]||` (and likewise for z).
    let s = vec![2.0, 5.0, 3.0, 0.5, 0.4, 4.0, 1.0, 0.5, 0.3];
    let z = vec![1.0, 3.0, 1.0, 0.2, 0.1, 2.0, 0.3, 0.2, 0.1];
    assert_eq!(s.len(), blk.dim());
    assert_eq!(z.len(), blk.dim());

    let sc = cone::nt_scaling(&blk, &s, &z);

    // W z == Winv s == lambda.
    let wz = sc.apply_w(&blk, &z);
    let winv_s = sc.apply_winv(&blk, &s);
    for i in 0..blk.dim() {
        assert!(
            (wz[i] - winv_s[i]).abs() < 1e-9,
            "W z != Winv s at {i}: {} vs {}",
            wz[i],
            winv_s[i]
        );
    }

    // W and Winv are mutual inverses on arbitrary vectors.
    let probe = vec![1.0, -2.0, 0.5, 3.0, -1.0, 2.0, -0.5, 1.5, -2.5];
    let roundtrip_1 = sc.apply_w(&blk, &sc.apply_winv(&blk, &probe));
    let roundtrip_2 = sc.apply_winv(&blk, &sc.apply_w(&blk, &probe));
    for i in 0..blk.dim() {
        assert!(
            (roundtrip_1[i] - probe[i]).abs() < 1e-8,
            "W(Winv v) != v at {i}"
        );
        assert!(
            (roundtrip_2[i] - probe[i]).abs() < 1e-8,
            "Winv(W v) != v at {i}"
        );
    }

    // s == W^2 z: applying the linear operator `W` twice is `W^2` exactly.
    let w2z = sc.apply_w(&blk, &sc.apply_w(&blk, &z));
    for i in 0..blk.dim() {
        assert!(
            (w2z[i] - s[i]).abs() < 1e-8,
            "W^2 z != s at {i}: {} vs {}",
            w2z[i],
            s[i]
        );
    }

    // z == Winv^2 s, the complementary identity.
    let winv2s = sc.apply_winv(&blk, &sc.apply_winv(&blk, &s));
    for i in 0..blk.dim() {
        assert!(
            (winv2s[i] - z[i]).abs() < 1e-8,
            "Winv^2 s != z at {i}: {} vs {}",
            winv2s[i],
            z[i]
        );
    }
}

/// Checks the NT-scaling invariants `W z == Winv s`, `s == W^2 z`, and
/// `z == Winv^2 s` for a given cone configuration and interior pair.
fn assert_nt_invariants(cone_spec: &ConeSpec, s: &[f64], z: &[f64]) {
    use super::cone::{self, Blocks};

    let blk = Blocks::new(cone_spec);
    assert_eq!(s.len(), blk.dim());
    assert_eq!(z.len(), blk.dim());
    let sc = cone::nt_scaling(&blk, s, z);
    let wz = sc.apply_w(&blk, z);
    let winv_s = sc.apply_winv(&blk, s);
    let w2z = sc.apply_w(&blk, &wz);
    let winv2s = sc.apply_winv(&blk, &winv_s);
    for i in 0..blk.dim() {
        assert!(
            (wz[i] - winv_s[i]).abs() < 1e-9,
            "W z != Winv s at {i}: {} vs {}",
            wz[i],
            winv_s[i]
        );
        assert!(
            (w2z[i] - s[i]).abs() < 1e-8,
            "W^2 z != s at {i}: {} vs {}",
            w2z[i],
            s[i]
        );
        assert!(
            (winv2s[i] - z[i]).abs() < 1e-8,
            "Winv^2 s != z at {i}: {} vs {}",
            winv2s[i],
            z[i]
        );
    }
}

#[test]
fn nt_scaling_invariants_edge_configs() {
    // Orthant-only: no SOC blocks, purely diagonal scaling.
    assert_nt_invariants(
        &ConeSpec {
            l: 3,
            soc: vec![],
            extra: vec![],
        },
        &[2.0, 0.5, 7.0],
        &[1.0, 4.0, 0.25],
    );
    // SOC-only: no orthant part.
    assert_nt_invariants(
        &ConeSpec {
            l: 0,
            soc: vec![3],
            extra: vec![],
        },
        &[3.0, 1.0, 0.5],
        &[2.0, 0.4, 0.3],
    );
    // dim=1 SOC blocks: Q_1 = R_+, degenerate tail-free case.
    assert_nt_invariants(
        &ConeSpec {
            l: 0,
            soc: vec![1, 1],
            extra: vec![],
        },
        &[4.0, 0.5],
        &[1.0, 2.0],
    );
    // Mixed with a dim=1 SOC between larger blocks.
    assert_nt_invariants(
        &ConeSpec {
            l: 1,
            soc: vec![2, 1, 3],
            extra: vec![],
        },
        &[3.0, 2.0, 1.0, 5.0, 2.5, 0.5, 1.0],
        &[0.5, 1.5, 0.5, 0.25, 1.0, 0.2, 0.3],
    );
    // Empty cone (m = 0): all operators act on the empty vector.
    assert_nt_invariants(
        &ConeSpec {
            l: 0,
            soc: vec![],
            extra: vec![],
        },
        &[],
        &[],
    );
}

// ---------------------------------------------------------------------------
// Phase 2 (conic-oom): NT scaling `O(d)` arrow+rank-one representation.
//
// `cone::Scaling`'s SOC blocks used to materialise a dense `d x d` matrix per
// block; for one huge SOC block (the QCQP->SOCP bridge emits one of dimension
// `n+2` per quadratic term) that is `O(d^2)` memory, OOMing before the IPM's
// own dense-KKT assembly. The tests below check the `O(d)` arrow+rank-one
// replacement two ways: (1) numerical equivalence vs dense matrices from the
// NT-scaling closed form across dimensions/seeds, cross-checked via the Jordan
// quadratic-representation formula; (2) a large-`d` time-budget sentinel
// catching a regression to the dense representation.
// ---------------------------------------------------------------------------

/// Random strictly-interior second-order-cone point of dimension `d`:
/// `v[1..]` uniform in `[-1, 1]`, `v[0] = ||v[1..]|| + margin` with
/// `margin >= 0.3`, so `jdet(v) = v0^2 - ||v1||^2 > 0` with comfortable
/// headroom from the boundary for every `d` (including `d=1`, where the tail
/// is empty and `v[0]` is just the margin).
fn random_interior_soc_point(rng: &mut Lcg, d: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    let mut norm_sq = 0.0;
    for k in 1..d {
        v[k] = rng.next_f(-1.0, 1.0);
        norm_sq += v[k] * v[k];
    }
    let margin = rng.next_f(0.3, 1.5);
    v[0] = norm_sq.sqrt() + margin;
    v
}

/// Independent dense-matrix reconstruction of the second-order-cone NT
/// scaling operator from the NT-scaling closed form (Nesterov & Todd 1997;
/// see also Alizadeh & Goldfarb, "Second-order cone programming", 2003,
/// Sec. 4), written fresh here -- it does not call `cone::nt_scaling` --  as
/// a numerical cross-check for the `O(d)` `apply_soc` implementation.
/// `jdet(v) = v0^2 - ||v1||^2`; `sbar = s/sqrt(jdet(s))`,
/// `zbar = z/sqrt(jdet(z))`; `gamma = sqrt((1+<sbar,zbar>)/2)`;
/// `wbar = (sbar + J zbar)/(2 gamma)` (`J` flips the tail sign);
/// `eta = (jdet(s)/jdet(z))^(1/4)`. The scaling matrix is `W = eta * What`,
/// `What = [[w0, w1^T],[w1, I + w1 w1^T/(1+w0)]]` (`w0 = wbar[0]`,
/// `w1 = wbar[1..]`); `Winv = J What J / eta`. Returns `(w, winv)`, both
/// row-major `d x d`.
fn oracle_nt_dense(s: &[f64], z: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let d = s.len();
    let jdet = |v: &[f64]| v[0] * v[0] - v[1..].iter().map(|a| a * a).sum::<f64>();
    let ss = jdet(s);
    let zz = jdet(z);
    let sbar: Vec<f64> = s.iter().map(|v| v / ss.sqrt()).collect();
    let zbar: Vec<f64> = z.iter().map(|v| v / zz.sqrt()).collect();
    let dot: f64 = sbar.iter().zip(&zbar).map(|(a, b)| a * b).sum();
    let gamma = ((1.0 + dot) / 2.0).sqrt();
    let mut wbar = vec![0.0; d];
    wbar[0] = (sbar[0] + zbar[0]) / (2.0 * gamma);
    for k in 1..d {
        wbar[k] = (sbar[k] - zbar[k]) / (2.0 * gamma);
    }
    let eta = (ss / zz).powf(0.25);
    let w0 = wbar[0];
    let denom = 1.0 + w0;
    let mut w = vec![0.0; d * d];
    let mut winv = vec![0.0; d * d];
    for r in 0..d {
        for c in 0..d {
            let what = if r == 0 && c == 0 {
                w0
            } else if r == 0 {
                wbar[c]
            } else if c == 0 {
                wbar[r]
            } else {
                (if r == c { 1.0 } else { 0.0 }) + wbar[r] * wbar[c] / denom
            };
            w[r * d + c] = eta * what;
            let flip = (r == 0) ^ (c == 0);
            winv[r * d + c] = (if flip { -what } else { what }) / eta;
        }
    }
    (w, winv)
}

fn dense_matvec(mat: &[f64], d: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; d];
    for (r, out_r) in out.iter_mut().enumerate() {
        let row = &mat[r * d..r * d + d];
        *out_r = row.iter().zip(v).map(|(a, b)| a * b).sum();
    }
    out
}

#[test]
fn nt_scaling_soc_matches_independent_dense_oracle() {
    use super::cone::{self, Blocks};
    for &d in &[1usize, 2, 3, 5, 20, 50] {
        for seed in [1u64, 2, 3, 4, 5] {
            let mut rng = Lcg(seed * 1000 + d as u64);
            let s = random_interior_soc_point(&mut rng, d);
            let z = random_interior_soc_point(&mut rng, d);
            let (w_dense, winv_dense) = oracle_nt_dense(&s, &z);

            let cone_spec = ConeSpec {
                l: 0,
                soc: vec![d],
                extra: vec![],
            };
            let blk = Blocks::new(&cone_spec);
            let sc = cone::nt_scaling(&blk, &s, &z);

            for probe_seed in [11u64, 12, 13] {
                let mut prng = Lcg(probe_seed * 100 + d as u64 + seed);
                let v: Vec<f64> = (0..d).map(|_| prng.next_f(-2.0, 2.0)).collect();

                let w_oracle = dense_matvec(&w_dense, d, &v);
                let w_impl = sc.apply_w(&blk, &v);
                for i in 0..d {
                    let rel = (w_impl[i] - w_oracle[i]).abs() / w_oracle[i].abs().max(1.0);
                    assert!(
                        rel < 1e-10,
                        "d={d} seed={seed}: W mismatch at {i}: impl={} oracle={}",
                        w_impl[i],
                        w_oracle[i]
                    );
                }

                let winv_oracle = dense_matvec(&winv_dense, d, &v);
                let winv_impl = sc.apply_winv(&blk, &v);
                for i in 0..d {
                    let rel = (winv_impl[i] - winv_oracle[i]).abs() / winv_oracle[i].abs().max(1.0);
                    assert!(
                        rel < 1e-10,
                        "d={d} seed={seed}: Winv mismatch at {i}: impl={} oracle={}",
                        winv_impl[i],
                        winv_oracle[i]
                    );
                }
            }
        }
    }
}

#[test]
fn nt_scaling_soc_w_squared_matches_quadratic_representation() {
    // Cross-check via a structurally different closed form: the Jordan-
    // algebra quadratic representation `P(w) x = 2<w,x> w - det(w) J x`
    // (Faraut & Koranyi, "Analysis on Symmetric Cones", 1994; or Alizadeh &
    // Goldfarb 2003 Sec. 2) satisfies `W^2 = P(w)` for the NT scaling
    // operator `W`, where `w = eta * wbar` is the *unnormalised* NT scaling
    // point. Unlike `oracle_nt_dense` (which shares the arrow+rank-one
    // `What` closed form with the implementation, just as a dense oracle
    // matrix), `P(w)`'s "2<w,x> w - det(w) J x" form has no arrow/rank-one
    // structure in common with `apply_soc` at all, so this catches sign or
    // index bugs that the same-formula oracle above would not.
    use super::cone::{self, Blocks};
    for &d in &[1usize, 2, 3, 5, 20, 50] {
        for seed in [7u64, 8, 9] {
            let mut rng = Lcg(seed * 5000 + d as u64);
            let s = random_interior_soc_point(&mut rng, d);
            let z = random_interior_soc_point(&mut rng, d);

            let jdet = |v: &[f64]| v[0] * v[0] - v[1..].iter().map(|a| a * a).sum::<f64>();
            let ss = jdet(&s);
            let zz = jdet(&z);
            let sbar: Vec<f64> = s.iter().map(|v| v / ss.sqrt()).collect();
            let zbar: Vec<f64> = z.iter().map(|v| v / zz.sqrt()).collect();
            let dot: f64 = sbar.iter().zip(&zbar).map(|(a, b)| a * b).sum();
            let gamma = ((1.0 + dot) / 2.0).sqrt();
            let mut wbar = vec![0.0; d];
            wbar[0] = (sbar[0] + zbar[0]) / (2.0 * gamma);
            for k in 1..d {
                wbar[k] = (sbar[k] - zbar[k]) / (2.0 * gamma);
            }
            let eta = (ss / zz).powf(0.25);
            let w: Vec<f64> = wbar.iter().map(|x| x * eta).collect();
            let det_w = jdet(&w);

            let cone_spec = ConeSpec {
                l: 0,
                soc: vec![d],
                extra: vec![],
            };
            let blk = Blocks::new(&cone_spec);
            let sc = cone::nt_scaling(&blk, &s, &z);

            for probe_seed in [21u64, 22] {
                let mut prng = Lcg(probe_seed * 100 + d as u64 + seed);
                let v: Vec<f64> = (0..d).map(|_| prng.next_f(-2.0, 2.0)).collect();

                let wv: f64 = w.iter().zip(&v).map(|(a, b)| a * b).sum();
                let mut jv = v.clone();
                for jv_k in jv.iter_mut().skip(1) {
                    *jv_k = -*jv_k;
                }
                let pw_v: Vec<f64> = (0..d).map(|i| 2.0 * wv * w[i] - det_w * jv[i]).collect();

                let w2v = sc.apply_w(&blk, &sc.apply_w(&blk, &v));
                for i in 0..d {
                    let rel = (w2v[i] - pw_v[i]).abs() / pw_v[i].abs().max(1.0);
                    assert!(
                        rel < 1e-8,
                        "d={d} seed={seed}: W^2 v != P(w) v at {i}: {} vs {}",
                        w2v[i],
                        pw_v[i]
                    );
                }
            }
        }
    }
}

/// Independent-oracle check of the rank-1-border expansion
/// (derivation in `cone::Scaling::border_values`): `-W^2 = -eta^2 I -
/// u u^T + v v^T` (`u = sqrt(2) wbar`, `v = sqrt(2) e0`). Builds the KKT
/// `(dz,dz)` block's `(d+2)`-dim border-augmented form
/// `[[-eta^2 I, b_u, b_v], [b_u^T, +1, 0], [b_v^T, 0, -1]]`
/// (`b_u = eta*sqrt(2)*wbar`, `b_v = eta*sqrt(2)*e0`) from scratch,
/// Schur-eliminates the 2x2 corner (its own inverse, no solver needed),
/// and compares to `-1` times an independently recomputed dense `W^2`
/// closed form (not via `cone::Scaling::apply_w`).
///
/// Deliberately bypasses all production border-assembly code: this is a pure
/// algebra check at small `d`; `conic_kkt_direction_matches_dense_schur_oracle`'s
/// `single_large_soc_border` case exercises the production assembly.
#[test]
fn soc_border_expansion_matches_dense_w2() {
    for &d in &[1usize, 2, 3, 5, 20] {
        for seed in [101u64, 202, 303] {
            let mut rng = Lcg(seed * 7919 + d as u64);
            let s = random_interior_soc_point(&mut rng, d);
            let z = random_interior_soc_point(&mut rng, d);

            let jdet = |v: &[f64]| v[0] * v[0] - v[1..].iter().map(|a| a * a).sum::<f64>();
            let ss = jdet(&s);
            let zz = jdet(&z);
            let sbar: Vec<f64> = s.iter().map(|v| v / ss.sqrt()).collect();
            let zbar: Vec<f64> = z.iter().map(|v| v / zz.sqrt()).collect();
            let dot: f64 = sbar.iter().zip(&zbar).map(|(a, b)| a * b).sum();
            let gamma = ((1.0 + dot) / 2.0).sqrt();
            let mut wbar = vec![0.0; d];
            wbar[0] = (sbar[0] + zbar[0]) / (2.0 * gamma);
            for k in 1..d {
                wbar[k] = (sbar[k] - zbar[k]) / (2.0 * gamma);
            }
            let eta = (ss / zz).powf(0.25);
            let w: Vec<f64> = wbar.iter().map(|v| v * eta).collect();
            let det_w = jdet(&w);

            // Dense W^2, independent closed form.
            let mut w2_dense = vec![vec![0.0; d]; d];
            for i in 0..d {
                for j in 0..d {
                    let j_ij = if i != j {
                        0.0
                    } else if i == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    w2_dense[i][j] = 2.0 * w[i] * w[j] - det_w * j_ij;
                }
            }

            // Border-augmented reconstruction of `-W^2` (the actual KKT
            // `(dz,dz)` block, matching `kkt::build_skeleton`'s raw diagonal
            // `-eta^2` plus Schur-eliminating the 2x2 `diag(c_u=+1,c_v=-1)`
            // corner): `A - b_u b_u^T / c_u - b_v b_v^T / c_v`
            //         `= -eta^2 I - b_u b_u^T + b_v b_v^T`.
            let sqrt2 = std::f64::consts::SQRT_2;
            let b_u: Vec<f64> = wbar.iter().map(|v| eta * sqrt2 * v).collect();
            let mut b_v = vec![0.0; d];
            b_v[0] = eta * sqrt2;
            let mut recon = vec![vec![0.0; d]; d];
            for i in 0..d {
                recon[i][i] = -eta * eta;
                for j in 0..d {
                    recon[i][j] -= b_u[i] * b_u[j];
                    recon[i][j] += b_v[i] * b_v[j];
                }
            }

            for i in 0..d {
                for j in 0..d {
                    let (a, b) = (recon[i][j], -w2_dense[i][j]);
                    let err = (a - b).abs();
                    assert!(
                        err < 1e-12,
                        "d={d} seed={seed} ({i},{j}): border(-W^2)={a} dense(-W^2)={b} err={err:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn nt_scaling_soc_w_is_self_adjoint() {
    // NT scaling operators must be symmetric: `<W u, v> == <u, W v>` for all
    // `u, v` (likewise `Winv`). Checked via random probes rather than by
    // asserting on a materialised matrix, since the point of the `O(d)`
    // representation is that no dense matrix is ever built.
    use super::cone::{self, Blocks};
    for &d in &[1usize, 2, 3, 5, 20, 50] {
        let mut rng = Lcg(31 + d as u64);
        let s = random_interior_soc_point(&mut rng, d);
        let z = random_interior_soc_point(&mut rng, d);
        let cone_spec = ConeSpec {
            l: 0,
            soc: vec![d],
            extra: vec![],
        };
        let blk = Blocks::new(&cone_spec);
        let sc = cone::nt_scaling(&blk, &s, &z);

        let u: Vec<f64> = (0..d).map(|_| rng.next_f(-2.0, 2.0)).collect();
        let v: Vec<f64> = (0..d).map(|_| rng.next_f(-2.0, 2.0)).collect();

        let wu = sc.apply_w(&blk, &u);
        let wv = sc.apply_w(&blk, &v);
        let lhs: f64 = wu.iter().zip(&v).map(|(a, b)| a * b).sum();
        let rhs: f64 = u.iter().zip(&wv).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() < 1e-9 * lhs.abs().max(rhs.abs()).max(1.0),
            "d={d}: <Wu,v> != <u,Wv>: {lhs} vs {rhs}"
        );

        let winv_u = sc.apply_winv(&blk, &u);
        let winv_v = sc.apply_winv(&blk, &v);
        let lhs2: f64 = winv_u.iter().zip(&v).map(|(a, b)| a * b).sum();
        let rhs2: f64 = u.iter().zip(&winv_v).map(|(a, b)| a * b).sum();
        assert!(
            (lhs2 - rhs2).abs() < 1e-9 * lhs2.abs().max(rhs2.abs()).max(1.0),
            "d={d}: <Winv u,v> != <u,Winv v>: {lhs2} vs {rhs2}"
        );
    }
}

/// Sentinel: NT scaling construction + application for a single huge SOC
/// block must stay `O(d)` in time (and therefore memory: `cone::Scaling`
/// never allocates a `d x d` buffer). This is the scale that historically
/// OOM'd: the QCQP->SOCP bridge emits one SOC block of dimension `n+2` per
/// quadratic term (Phase 1, `conic/qcqp.rs`), so `n` in the low 1e5s produces
/// a single SOC block near this size. The old dense `w_block`/`winv_block`
/// representation would need `2 * D^2 * 8` bytes here (~160 GB) -- too large
/// to actually execute, so this sentinel's revert-check was done at a
/// reduced `d` instead of by reverting and running this exact test (see the
/// task report for the measured old-vs-new timing at that reduced `d`).
#[test]
fn nt_scaling_huge_single_soc_block_stays_linear_time() {
    const D: usize = 100_000;
    /// Measured (this machine, `cargo nextest run --release`):
    /// `nt_scaling` + one `apply_w` + `apply_winv` round trip ~1.6ms total.
    /// Budget below is a ~60x margin over that; the O(d^2) dense path this
    /// replaces cannot even be run to completion at `D` (see doc comment).
    const TIME_BUDGET_SECS: f64 = 0.1;

    use super::cone::{self, Blocks};
    let mut rng = Lcg(424_242);
    let s = random_interior_soc_point(&mut rng, D);
    let z = random_interior_soc_point(&mut rng, D);
    let cone_spec = ConeSpec {
        l: 0,
        soc: vec![D],
        extra: vec![],
    };
    let blk = Blocks::new(&cone_spec);
    let v: Vec<f64> = (0..D).map(|i| ((i % 7) as f64) - 3.0).collect();

    let t0 = std::time::Instant::now();
    let sc = cone::nt_scaling(&blk, &s, &z);
    let w_v = sc.apply_w(&blk, &v);
    let winv_v = sc.apply_winv(&blk, &w_v);
    let elapsed = t0.elapsed().as_secs_f64();

    assert!(
        elapsed < TIME_BUDGET_SECS,
        "nt_scaling + apply_w + apply_winv at d={D} took {elapsed:.3}s \
         (budget {TIME_BUDGET_SECS}s) -- SOC NT scaling is no longer O(d)"
    );
    // Winv(W v) round-trips to v (also uses the result, so the computation
    // cannot be folded away).
    for i in 0..D {
        assert!(
            (winv_v[i] - v[i]).abs() < 1e-6 * v[i].abs().max(1.0),
            "round-trip mismatch at {i}: {} vs {}",
            winv_v[i],
            v[i]
        );
    }
}

#[test]
fn empty_cone_equality_only_socp() {
    // m = 0: purely equality-constrained problem passes through the conic
    // IPM with every cone-block loop empty.
    // min x0 + x1 s.t. x0 = 3, x1 = 4.
    let prob = ConicProblem {
        c: vec![1.0, 1.0],
        a: CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 1.0], 2, 2).unwrap(),
        b: vec![3.0, 4.0],
        g: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
        h: vec![],
        cone: ConeSpec {
            l: 0,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&prob, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!((res.objective - 7.0).abs() < 1e-6, "obj={}", res.objective);
    assert!((res.x[0] - 3.0).abs() < 1e-6);
    assert!((res.x[1] - 4.0).abs() < 1e-6);
}

// ---------------------------------------------------------------------------
// Phase 1 (conic-oom): sparse QCQP->SOCP bridge equivalence + nnz sentinels.
//
// `to_conic` and `qcqp_from_qp_problem` build the SOCP from sparse `CscMatrix`
// inputs directly (no `Vec<Vec<f64>>` densification). The tests below check
// this two ways: (1) small-scale numerical equivalence against an
// independently hand-built dense reconstruction (not calling any of
// `sparse_cholesky_lower` / `widen_cols` / `append_quad`), and (2) a
// large-scale nnz sentinel that catches a regression back to O(n^2)
// construction.
// ---------------------------------------------------------------------------

/// Independent dense Cholesky oracle (natural order; does NOT call
/// `sparse_cholesky_lower`): a textbook Cholesky-Banachiewicz factorization
/// with the same pivot contract documented on `to_conic` — pivots in
/// `(-1e-9, 1e-14]` are a rank-deficient PSD direction whose factor column is
/// set to zero (flagging `clamped` only if the pivot was negative), pivots
/// below `-1e-9` reject the matrix as not PSD.
fn oracle_cholesky_upper(p: &[Vec<f64>], n: usize) -> Option<(Vec<Vec<f64>>, bool)> {
    const ZERO_TOL: f64 = 1e-14;
    const INDEFINITE_TOL: f64 = -1e-9;
    let mut l = vec![vec![0.0; n]; n];
    let mut clamped = false;
    for j in 0..n {
        // Diagonal pivot first, then the below-diagonal column entries.
        let mut sum = p[j][j];
        for k in 0..j {
            sum -= l[j][k] * l[j][k];
        }
        let ljj = if sum <= ZERO_TOL {
            if sum < INDEFINITE_TOL {
                return None;
            }
            if sum < 0.0 {
                clamped = true;
            }
            0.0
        } else {
            sum.sqrt()
        };
        l[j][j] = ljj;
        if ljj != 0.0 {
            for i in (j + 1)..n {
                let mut s = p[i][j];
                for k in 0..j {
                    s -= l[i][k] * l[j][k];
                }
                l[i][j] = s / ljj;
            }
        }
    }
    let mut r = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            r[j][i] = l[i][j];
        }
    }
    Some((r, clamped))
}

/// Independent SOC-embedding of one quadratic term, per the formula
/// documented on `to_conic`: `(1/2) x^T P x + q^T x + r <= 0` (or the
/// objective epigraph when `qt_coef = Some(t index)`) becomes `n+2` conic
/// rows: `[a+b; sqrt2 * R x; a-b]` with `P = R^T R`, `b = 1`.
fn oracle_quad_block(
    p: &[Vec<f64>],
    q: &[f64],
    r: f64,
    qt_coef: Option<usize>,
    n: usize,
    nvar: usize,
) -> Option<(Vec<Vec<f64>>, Vec<f64>, bool)> {
    let (rmat, clamped) = oracle_cholesky_upper(p, n)?;
    let mut rows = Vec::with_capacity(n + 2);
    let mut h = Vec::with_capacity(n + 2);

    let mut s0 = vec![0.0; nvar];
    s0[..n].copy_from_slice(q);
    if let Some(tj) = qt_coef {
        s0[tj] = -1.0;
    }
    rows.push(s0);
    h.push(1.0 - r);

    let s2 = std::f64::consts::SQRT_2;
    for i in 0..n {
        let mut row = vec![0.0; nvar];
        for (j, cell) in row.iter_mut().enumerate().take(n) {
            *cell = -s2 * rmat[i][j];
        }
        rows.push(row);
        h.push(0.0);
    }

    let mut slast = vec![0.0; nvar];
    slast[..n].copy_from_slice(q);
    if let Some(tj) = qt_coef {
        slast[tj] = -1.0;
    }
    rows.push(slast);
    h.push(-r - 1.0);

    Some((rows, h, clamped))
}

/// Independent (hand-built) dense reconstruction of the expected SOCP for a
/// small QCQP, for element-wise comparison against `to_conic`'s sparse
/// construction. `None` when a quadratic matrix is genuinely indefinite
/// (mirrors `to_conic`'s own rejection).
#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
fn oracle_to_conic(
    n: usize,
    p0: Option<&[Vec<f64>]>,
    q0: &[f64],
    quad: &[(Vec<Vec<f64>>, Vec<f64>, f64)],
    g_lin: &[Vec<f64>],
    h_lin: &[f64],
    a_eq: &[Vec<f64>],
    b_eq: &[f64],
) -> Option<(
    Vec<Vec<f64>>,
    Vec<f64>,
    Vec<f64>,
    Vec<Vec<f64>>,
    Vec<f64>,
    usize,
    Vec<usize>,
    bool,
)> {
    let has_quad_obj = p0.is_some();
    let nvar = n + if has_quad_obj { 1 } else { 0 };
    let mut c = vec![0.0; nvar];
    if has_quad_obj {
        c[n] = 1.0;
    } else {
        c[..n].copy_from_slice(q0);
    }
    let mut a_dense = vec![vec![0.0; nvar]; a_eq.len()];
    for (i, row) in a_eq.iter().enumerate() {
        a_dense[i][..n].copy_from_slice(row);
    }
    let mut g_rows: Vec<Vec<f64>> = Vec::new();
    let mut h: Vec<f64> = Vec::new();
    for (i, row) in g_lin.iter().enumerate() {
        let mut r = vec![0.0; nvar];
        r[..n].copy_from_slice(row);
        g_rows.push(r);
        h.push(h_lin[i]);
    }
    let ml = g_lin.len();
    let mut soc = Vec::new();
    let mut convexity_unproven = false;

    if let Some(p0d) = p0 {
        let (rows, hh, clamped) = oracle_quad_block(p0d, q0, 0.0, Some(n), n, nvar)?;
        convexity_unproven |= clamped;
        soc.push(rows.len());
        g_rows.extend(rows);
        h.extend(hh);
    }
    for (p, q, r) in quad {
        let (rows, hh, clamped) = oracle_quad_block(p, q, *r, None, n, nvar)?;
        convexity_unproven |= clamped;
        soc.push(rows.len());
        g_rows.extend(rows);
        h.extend(hh);
    }

    Some((
        g_rows,
        h,
        c,
        a_dense,
        b_eq.to_vec(),
        ml,
        soc,
        convexity_unproven,
    ))
}

fn assert_dense_close(actual: &[Vec<f64>], expected: &[Vec<f64>], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: row count");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.len(), e.len(), "{label}: row {i} col count");
        for (j, (&av, &ev)) in a.iter().zip(e).enumerate() {
            assert!(
                (av - ev).abs() < tol,
                "{label}: [{i}][{j}] actual={av} expected={ev}"
            );
        }
    }
}

/// `to_conic`'s sparse construction must produce a `ConicProblem` numerically
/// equivalent to an independently hand-built dense reconstruction, across
/// diagonal P, dense (non-diagonal) P, a rank-deficient PSD P, a jitter-band
/// pivot (clamped, not rejected), a clearly indefinite P (rejected), plus
/// linear inequalities/equalities/bounds.
#[test]
fn to_conic_matches_hand_built_dense_oracle() {
    struct Case {
        name: &'static str,
        n: usize,
        p0: Option<Vec<Vec<f64>>>,
        q0: Vec<f64>,
        quad: Vec<(Vec<Vec<f64>>, Vec<f64>, f64)>,
        g_lin: Vec<Vec<f64>>,
        h_lin: Vec<f64>,
        a_eq: Vec<Vec<f64>>,
        b_eq: Vec<f64>,
        expect_rejected: bool,
    }

    let mut cases = Vec::new();

    // Diagonal P0, box bounds as inequalities, one equality.
    cases.push(Case {
        name: "diagonal_p0_box_and_equality",
        n: 5,
        p0: Some({
            let mut m = vec![vec![0.0; 5]; 5];
            for (j, row) in m.iter_mut().enumerate() {
                row[j] = 1.0 + j as f64;
            }
            m
        }),
        q0: vec![-1.0, 2.0, -0.5, 0.3, 1.5],
        quad: vec![],
        g_lin: (0..5)
            .flat_map(|j| {
                let mut up = vec![0.0; 5];
                up[j] = 1.0;
                let mut down = vec![0.0; 5];
                down[j] = -1.0;
                vec![up, down]
            })
            .collect(),
        h_lin: (0..5).flat_map(|_| vec![10.0, 0.0]).collect(),
        a_eq: vec![vec![1.0, 1.0, 1.0, 1.0, 1.0]],
        b_eq: vec![3.0],
        expect_rejected: false,
    });

    // Non-diagonal SPD P0 (M^T M + eps I) with a diagonal quadratic constraint.
    {
        let n = 6usize;
        let mut rng = Lcg(4242);
        let mut mm = vec![vec![0.0; n]; n];
        for row in mm.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.next_f(-1.0, 1.0);
            }
        }
        let mut p0 = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for row in mm.iter() {
                    s += row[i] * row[j];
                }
                p0[i][j] = s;
            }
            p0[i][i] += 0.5; // ensure strictly PD
        }
        let mut qc_p = vec![vec![0.0; n]; n];
        for (j, row) in qc_p.iter_mut().enumerate() {
            row[j] = 0.2 + j as f64 * 0.1;
        }
        cases.push(Case {
            name: "dense_p0_plus_diag_quad_constraint",
            n,
            p0: Some(p0),
            q0: (0..n).map(|j| 0.1 * j as f64 - 0.3).collect(),
            quad: vec![(qc_p, vec![0.1; n], -2.0)],
            g_lin: (0..n)
                .map(|j| {
                    let mut r = vec![0.0; n];
                    r[j] = 1.0;
                    r
                })
                .collect(),
            h_lin: vec![5.0; n],
            a_eq: vec![],
            b_eq: vec![],
            expect_rejected: false,
        });
    }

    // Linear objective only (p0 = None) + rank-deficient PSD quadratic
    // constraint (a rank-1 outer product v v^T has a zero eigenvalue).
    {
        let n = 4usize;
        let v = [1.0, -2.0, 0.5, 3.0];
        let mut p = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                p[i][j] = v[i] * v[j];
            }
        }
        cases.push(Case {
            name: "linear_objective_rank_deficient_quad_constraint",
            n,
            p0: None,
            q0: vec![1.0, -1.0, 0.5, 0.0],
            quad: vec![(p, vec![0.0; n], -3.0)],
            g_lin: vec![],
            h_lin: vec![],
            a_eq: vec![],
            b_eq: vec![],
            expect_rejected: false,
        });
    }

    // Diagonal P0 with a tiny negative jitter pivot: must clamp, not reject.
    cases.push(Case {
        name: "jitter_band_clamped_diagonal",
        n: 4,
        p0: Some({
            let mut m = vec![vec![0.0; 4]; 4];
            m[0][0] = 1.0;
            m[1][1] = -1e-10; // inside (-1e-9, 1e-14]
            m[2][2] = 2.0;
            m[3][3] = 0.5;
            m
        }),
        q0: vec![1.0, 1.0, 1.0, 1.0],
        quad: vec![],
        g_lin: vec![],
        h_lin: vec![],
        a_eq: vec![],
        b_eq: vec![],
        expect_rejected: false,
    });

    // Diagonal P0 clearly indefinite: must be rejected (nonconvex).
    cases.push(Case {
        name: "clearly_indefinite_rejected",
        n: 3,
        p0: Some({
            let mut m = vec![vec![0.0; 3]; 3];
            m[0][0] = 1.0;
            m[1][1] = -1.0; // well below -1e-9
            m[2][2] = 2.0;
            m
        }),
        q0: vec![0.0, 0.0, 0.0],
        quad: vec![],
        g_lin: vec![],
        h_lin: vec![],
        a_eq: vec![],
        b_eq: vec![],
        expect_rejected: true,
    });

    for case in &cases {
        let n = case.n;
        let oracle = oracle_to_conic(
            n,
            case.p0.as_deref(),
            &case.q0,
            &case.quad,
            &case.g_lin,
            &case.h_lin,
            &case.a_eq,
            &case.b_eq,
        );

        let p0_csc = case.p0.as_ref().map(|m| csc(m, n, n));
        let quad_csc: Vec<QuadConstraint> = case
            .quad
            .iter()
            .map(|(p, q, r)| QuadConstraint {
                p: csc(p, n, n),
                q: q.clone(),
                r: *r,
            })
            .collect();
        let qp = QcqpProblem {
            n,
            p0: p0_csc,
            q0: case.q0.clone(),
            quad: quad_csc,
            g_lin: csc(&case.g_lin, case.g_lin.len(), n),
            h_lin: case.h_lin.clone(),
            a_eq: csc(&case.a_eq, case.a_eq.len(), n),
            b_eq: case.b_eq.clone(),
        };

        let actual = to_conic(&qp);

        if case.expect_rejected {
            assert!(oracle.is_none(), "{}: oracle should also reject", case.name);
            assert!(
                actual.is_err(),
                "{}: to_conic should reject indefinite P",
                case.name
            );
            continue;
        }

        let (og, oh, oc, oa, ob, oml, osoc, oclamp) =
            oracle.unwrap_or_else(|| panic!("{}: oracle unexpectedly rejected", case.name));
        let (conic, nvar, clamped) =
            actual.unwrap_or_else(|e| panic!("{}: to_conic rejected: {e}", case.name));

        assert_eq!(nvar, oc.len(), "{}: nvar", case.name);
        assert_eq!(clamped, oclamp, "{}: convexity_unproven", case.name);
        assert_eq!(conic.cone.l, oml, "{}: cone.l", case.name);
        assert_eq!(conic.cone.soc, osoc, "{}: cone.soc", case.name);

        const TOL: f64 = 1e-8;
        assert_eq!(conic.c.len(), oc.len(), "{}: c length", case.name);
        for (j, (&av, &ev)) in conic.c.iter().zip(&oc).enumerate() {
            assert!((av - ev).abs() < TOL, "{}: c[{j}] {av} vs {ev}", case.name);
        }
        assert_dense_close(
            &conic.a.to_dense_rows(),
            &oa,
            TOL,
            &format!("{}: A", case.name),
        );
        assert_eq!(conic.b.len(), ob.len(), "{}: b length", case.name);
        for (j, (&av, &ev)) in conic.b.iter().zip(&ob).enumerate() {
            assert!((av - ev).abs() < TOL, "{}: b[{j}] {av} vs {ev}", case.name);
        }
        assert_dense_close(
            &conic.g.to_dense_rows(),
            &og,
            TOL,
            &format!("{}: G", case.name),
        );
        assert_eq!(conic.h.len(), oh.len(), "{}: h length", case.name);
        for (j, (&av, &ev)) in conic.h.iter().zip(&oh).enumerate() {
            assert!((av - ev).abs() < TOL, "{}: h[{j}] {av} vs {ev}", case.name);
        }
    }
}

/// Randomized broad-coverage companion to `to_conic_matches_hand_built_dense_oracle`:
/// several seeds x {diagonal, dense-SPD} P0 x several `n`, checked the same way.
#[test]
fn to_conic_matches_dense_oracle_randomized() {
    const TOL: f64 = 1e-7;
    for &n in &[5usize, 15, 30] {
        for seed in 0..4u64 {
            let mut rng = Lcg(seed.wrapping_mul(104_729).wrapping_add(n as u64));
            let diagonal = seed % 2 == 0;
            let mut p0 = vec![vec![0.0; n]; n];
            if diagonal {
                for (j, row) in p0.iter_mut().enumerate() {
                    row[j] = rng.next_f(0.5, 3.0);
                }
            } else {
                let mut mm = vec![vec![0.0; n]; n];
                for row in mm.iter_mut() {
                    for v in row.iter_mut() {
                        *v = rng.next_f(-1.0, 1.0);
                    }
                }
                for i in 0..n {
                    for j in 0..n {
                        let mut s = 0.0;
                        for row in mm.iter() {
                            s += row[i] * row[j];
                        }
                        p0[i][j] = s;
                    }
                    p0[i][i] += 0.5;
                }
            }
            let q0: Vec<f64> = (0..n).map(|_| rng.next_f(-2.0, 2.0)).collect();
            let mut g_lin = Vec::new();
            let mut h_lin = Vec::new();
            for j in 0..n {
                let mut up = vec![0.0; n];
                up[j] = 1.0;
                g_lin.push(up);
                h_lin.push(8.0);
                let mut down = vec![0.0; n];
                down[j] = -1.0;
                g_lin.push(down);
                h_lin.push(8.0);
            }
            let a_eq = vec![(0..n).map(|_| rng.next_f(-1.0, 1.0)).collect::<Vec<f64>>()];
            let b_eq = vec![rng.next_f(-1.0, 1.0)];

            let oracle = oracle_to_conic(n, Some(&p0), &q0, &[], &g_lin, &h_lin, &a_eq, &b_eq)
                .expect("oracle: constructed P0 is PSD by design");
            let qp = QcqpProblem {
                n,
                p0: Some(csc(&p0, n, n)),
                q0: q0.clone(),
                quad: vec![],
                g_lin: csc(&g_lin, g_lin.len(), n),
                h_lin: h_lin.clone(),
                a_eq: csc(&a_eq, a_eq.len(), n),
                b_eq: b_eq.clone(),
            };
            let (conic, nvar, clamped) =
                to_conic(&qp).unwrap_or_else(|e| panic!("n={n} seed={seed} diag={diagonal}: {e}"));
            let (og, oh, oc, oa, ob, oml, osoc, oclamp) = oracle;

            let label = format!("n={n} seed={seed} diag={diagonal}");
            assert_eq!(nvar, oc.len(), "{label}: nvar");
            assert!(!clamped && !oclamp, "{label}: unexpected clamp");
            assert_eq!(conic.cone.l, oml, "{label}: cone.l");
            assert_eq!(conic.cone.soc, osoc, "{label}: cone.soc");
            for (j, (&av, &ev)) in conic.c.iter().zip(&oc).enumerate() {
                assert!((av - ev).abs() < TOL, "{label}: c[{j}]");
            }
            assert_dense_close(&conic.a.to_dense_rows(), &oa, TOL, &format!("{label}: A"));
            for (j, (&av, &ev)) in conic.b.iter().zip(&ob).enumerate() {
                assert!((av - ev).abs() < TOL, "{label}: b[{j}]");
            }
            assert_dense_close(&conic.g.to_dense_rows(), &og, TOL, &format!("{label}: G"));
            for (j, (&av, &ev)) in conic.h.iter().zip(&oh).enumerate() {
                assert!((av - ev).abs() < TOL, "{label}: h[{j}]");
            }
        }
    }
}

/// `qcqp_from_qp_problem`'s row transcription (Le/Ge/Eq split, `>=`
/// sign-flip, bounds-to-inequalities, quadratic-constraint extraction) must
/// match a hand-built expectation. Independent of `to_conic`'s SOC embedding
/// (no quadratic objective/constraint Cholesky is exercised here beyond a
/// trivial diagonal extraction).
#[test]
fn qcqp_from_qp_problem_matches_hand_built_split() {
    use crate::problem::ConstraintType;
    use crate::qp::{QcqpMatrix, QpProblem};

    let n = 3usize;
    let q = CscMatrix::from_triplets(&[0, 1, 2], &[0, 1, 2], &[2.0, 4.0, 6.0], n, n).unwrap();
    let c = vec![1.0, -1.0, 0.5];
    // Row 0 (Le): x0 + x1 <= 5
    // Row 1 (Ge): x1 - x2 >= -2   =>  sign-flipped: -x1 + x2 <= 2
    // Row 2 (Eq): x0 + x2 = 1
    // Row 3 (Le, quadratic): (1/2)*2*x0^2 + x0 <= 3
    let a = CscMatrix::from_triplets(
        &[0, 0, 1, 1, 2, 2, 3],
        &[0, 1, 1, 2, 0, 2, 0],
        &[1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0],
        4,
        n,
    )
    .unwrap();
    let b = vec![5.0, -2.0, 1.0, 3.0];
    let bounds = vec![(0.0, 10.0), (f64::NEG_INFINITY, 4.0), (-1.0, f64::INFINITY)];
    let ctypes = vec![
        ConstraintType::Le,
        ConstraintType::Ge,
        ConstraintType::Eq,
        ConstraintType::Le,
    ];
    let mut problem = QpProblem::new(q, c.clone(), a, b, bounds, ctypes).unwrap();
    let mut qc3 = QcqpMatrix::new(n);
    qc3.triplets.push((0, 0, 2.0));
    problem
        .set_quadratic_constraints(vec![
            QcqpMatrix::new(n),
            QcqpMatrix::new(n),
            QcqpMatrix::new(n),
            qc3,
        ])
        .unwrap();

    let qp = qcqp_from_qp_problem(&problem).unwrap();

    // Quadratic constraint: row 3 extracted, r = -3.0, q = [1,0,0].
    assert_eq!(qp.quad.len(), 1);
    assert_eq!(qp.quad[0].r, -3.0);
    assert_eq!(qp.quad[0].q, vec![1.0, 0.0, 0.0]);
    assert_eq!(
        qp.quad[0].p.to_dense_rows(),
        vec![
            vec![2.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0],
        ]
    );

    // Linear rows, per-variable bound order (upper then lower, j=0..n):
    // row 0 (Le, unchanged), row 1 (Ge, sign-flipped), x0<=10, -x0<=0 (x0>=0),
    // x1<=4 (x1 has no finite lower bound), -x2<=1 (x2>=-1, no finite upper).
    let expected_g_rows = vec![
        vec![1.0, 1.0, 0.0],
        vec![0.0, -1.0, 1.0],
        vec![1.0, 0.0, 0.0],
        vec![-1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, -1.0],
    ];
    let expected_h = vec![5.0, 2.0, 10.0, 0.0, 4.0, 1.0];
    assert_eq!(qp.g_lin.to_dense_rows(), expected_g_rows);
    assert_eq!(qp.h_lin, expected_h);

    assert_eq!(qp.a_eq.to_dense_rows(), vec![vec![1.0, 0.0, 1.0]]);
    assert_eq!(qp.b_eq, vec![1.0]);

    assert_eq!(
        qp.p0.unwrap().to_dense_rows(),
        vec![
            vec![2.0, 0.0, 0.0],
            vec![0.0, 4.0, 0.0],
            vec![0.0, 0.0, 6.0],
        ]
    );
    assert_eq!(qp.q0, c);
}

/// Sentinel: `to_conic`'s sparse construction must stay near-linear in time
/// and (final) nnz for a large diagonal-`P0` QCQP — the QPLIB DCQ shape
/// (diagonal objective) that drove the bridge OOM.
///
/// Note on the metric: `Triplets::push` drops exact zeros, so the *final*
/// `G.nnz()` is small either way here — a diagonal Cholesky factor has no
/// off-diagonal fill whether it is computed sparsely or via a dense
/// intermediate. What actually blew up was the *transient* O(n^2)/O(n^3)
/// memory and time of `dense(p0)` + the dense `cholesky_upper` triple loop
/// (which processes every `(i,j,k)` pivot triple regardless of sparsity).
/// `CONSTRUCTION_TIME_BUDGET` therefore does the real work: measured fixed-
/// code time at `N` is low single-digit ms; the dense `O(n^3)` Cholesky it
/// replaces measures ~2-4s at this `N` (confirmed by reverting and
/// re-running, see the task report), so the budget below fails clearly on
/// revert with over an order of magnitude of margin in both directions.
/// `SPARSE_NNZ_FACTOR` is kept as a basic sanity bound on the output shape.
#[test]
fn to_conic_sparse_construction_is_near_linear_nnz() {
    const N: usize = 5000;
    const SPARSE_NNZ_FACTOR: usize = 20;
    /// Generous vs. the fixed code's measured ~low-tens-of-ms at `N`; far
    /// below the ~13s the O(n^3) dense Cholesky it replaces measures here.
    const CONSTRUCTION_TIME_BUDGET_SECS: f64 = 3.0;

    let mut rng = Lcg(90210);
    let mut p0_r = Vec::with_capacity(N);
    let mut p0_c = Vec::with_capacity(N);
    let mut p0_v = Vec::with_capacity(N);
    for j in 0..N {
        p0_r.push(j);
        p0_c.push(j);
        p0_v.push(rng.next_f(0.5, 3.0));
    }
    let p0 = CscMatrix::from_triplets(&p0_r, &p0_c, &p0_v, N, N).unwrap();
    let q0: Vec<f64> = (0..N).map(|_| rng.next_f(-2.0, 2.0)).collect();

    let mut gl_r = Vec::with_capacity(2 * N);
    let mut gl_c = Vec::with_capacity(2 * N);
    let mut gl_v = Vec::with_capacity(2 * N);
    let mut h_lin = Vec::with_capacity(2 * N);
    for j in 0..N {
        gl_r.push(2 * j);
        gl_c.push(j);
        gl_v.push(1.0);
        h_lin.push(10.0);
        gl_r.push(2 * j + 1);
        gl_c.push(j);
        gl_v.push(-1.0);
        h_lin.push(0.0);
    }
    let g_lin = CscMatrix::from_triplets(&gl_r, &gl_c, &gl_v, 2 * N, N).unwrap();

    let qp = QcqpProblem {
        n: N,
        p0: Some(p0),
        q0,
        quad: vec![],
        g_lin,
        h_lin,
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, N).unwrap(),
        b_eq: vec![],
    };

    let input_nnz = qp.p0.as_ref().unwrap().nnz() + qp.g_lin.nnz();
    let t0 = std::time::Instant::now();
    let (conic, _nvar, _clamped) = to_conic(&qp).expect("diagonal PSD P0 must not be rejected");
    let elapsed = t0.elapsed().as_secs_f64();

    assert!(
        elapsed < CONSTRUCTION_TIME_BUDGET_SECS,
        "to_conic took {elapsed:.3}s (budget {CONSTRUCTION_TIME_BUDGET_SECS}s) — \
         construction is no longer O(nnz)"
    );
    assert!(
        conic.g.nnz() < SPARSE_NNZ_FACTOR * input_nnz,
        "G nnz={} exceeds {SPARSE_NNZ_FACTOR}x input nnz={input_nnz}",
        conic.g.nnz()
    );
}

/// Sentinel (full pipeline): `QpProblem -> qcqp_from_qp_problem -> to_conic`
/// must stay fast (and near-linear in final nnz) end-to-end for a large
/// sparse DCQ-shaped QP (diagonal `Q`, sparse `A`) — the exact QPLIB_8683
/// shape (diagonal `P`, large `A`) that OOM-killed the solver via the
/// unconditional `dense(&src.a)` in `qcqp_from_qp_problem` this replaces.
///
/// As in `to_conic_sparse_construction_is_near_linear_nnz`, the *final* nnz
/// is a weak metric here (zero-filtering keeps it small either way); the
/// time budget is what actually catches a regression back to `dense(&src.a)`
/// (`ad[k].clone()` per constraint row, O(n^2) time+memory) and the dense
/// `cholesky_upper` `to_conic` chains into afterward (O(n^3)).
#[test]
fn qp_problem_bridge_sparse_construction_is_near_linear_nnz() {
    use crate::problem::ConstraintType;
    use crate::qp::QpProblem;

    const N: usize = 5000;
    const SPARSE_NNZ_FACTOR: usize = 20;
    /// Generous vs. the fixed pipeline's measured ~low-tens-of-ms at `N`;
    /// far below the dense `ad[k].clone()` + `cholesky_upper` pipeline this
    /// replaces (dominated by the O(n^3) Cholesky, ~13s at this `N`).
    const PIPELINE_TIME_BUDGET_SECS: f64 = 3.0;

    let mut rng = Lcg(24601);
    let mut q_v = Vec::with_capacity(N);
    for _ in 0..N {
        q_v.push(rng.next_f(0.5, 3.0));
    }
    let idx: Vec<usize> = (0..N).collect();
    let q = CscMatrix::from_triplets(&idx, &idx, &q_v, N, N).unwrap();
    let c: Vec<f64> = (0..N).map(|_| rng.next_f(-2.0, 2.0)).collect();
    // A: one row per variable, x_j <= bound (sparse, nnz(A) = N).
    let a = CscMatrix::from_triplets(&idx, &idx, &vec![1.0; N], N, N).unwrap();
    let b: Vec<f64> = (0..N).map(|_| rng.next_f(1.0, 10.0)).collect();
    let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); N];
    let ctypes = vec![ConstraintType::Le; N];
    let problem = QpProblem::new(q, c, a, b, bounds, ctypes).unwrap();

    let input_nnz = problem.q.nnz() + problem.a.nnz();
    let t0 = std::time::Instant::now();
    let qp = qcqp_from_qp_problem(&problem).expect("diagonal PSD Q must not be rejected");
    let (conic, _nvar, _clamped) = to_conic(&qp).expect("diagonal PSD P0 must not be rejected");
    let elapsed = t0.elapsed().as_secs_f64();

    assert!(
        elapsed < PIPELINE_TIME_BUDGET_SECS,
        "qcqp_from_qp_problem + to_conic took {elapsed:.3}s \
         (budget {PIPELINE_TIME_BUDGET_SECS}s) — bridge is no longer O(nnz)"
    );
    assert!(
        qp.g_lin.nnz() < SPARSE_NNZ_FACTOR * input_nnz,
        "g_lin nnz={} exceeds {SPARSE_NNZ_FACTOR}x input nnz={input_nnz}",
        qp.g_lin.nnz()
    );
    assert!(
        conic.g.nnz() < SPARSE_NNZ_FACTOR * input_nnz,
        "G nnz={} exceeds {SPARSE_NNZ_FACTOR}x input nnz={input_nnz}",
        conic.g.nnz()
    );
}

// ---------------------------------------------------------------------------
// Phase 3a (conic-oom): sparse augmented KKT (`conic::kkt`) vs an independent
// dense Schur-complement oracle, written fresh here (not sharing code with
// `conic::kkt` or the removed pre-Phase-3a dense implementation).
// ---------------------------------------------------------------------------

/// Regularization used by [`oracle_solve_dir_dense_schur`]'s dense KKT.
/// Matches `conic::kkt`'s `REG_DELTA_INIT` -- both are the *initial* static
/// regularization, and every problem below is well-conditioned enough that
/// neither side's retry ladder ever needs to grow it (checked by the
/// equivalence assertions themselves: a mismatched regularization would show
/// up as a `dx`/`dy` discrepancy above the tolerance).
const ORACLE_REG_DELTA: f64 = 1e-10;

/// Partial-pivot Gaussian elimination, for use as an independent solver
/// oracle. Deliberately not shared with any production code path.
fn oracle_gauss_solve(mut m: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Vec<f64> {
    let n = rhs.len();
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for r in (col + 1)..n {
            let v = m[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != col {
            m.swap(col, piv);
            rhs.swap(col, piv);
        }
        let d = m[col][col];
        for r in (col + 1)..n {
            let f = m[r][col] / d;
            if f != 0.0 {
                for c in col..n {
                    m[r][c] -= f * m[col][c];
                }
                rhs[r] -= f * rhs[col];
            }
        }
    }
    let mut u = vec![0.0; n];
    for i in (0..n).rev() {
        let mut acc = rhs[i];
        for j in (i + 1)..n {
            acc -= m[i][j] * u[j];
        }
        u[i] = acc / m[i][i];
    }
    u
}

/// Dense Schur-complement Newton-direction oracle for one predictor/corrector
/// step: forms `B = W^{-1} G`, `H = B^T B` explicitly (dense), assembles the
/// classical 2-block quasidefinite KKT `[[H+deltaI, A^T],[A,-deltaI]]`, and
/// solves it by Gaussian elimination -- textbook Schur-complement elimination
/// of `dz`, independent of `conic::kkt`'s sparse augmented (unreduced) system
/// under test. `rc` is the complementarity target (`-lambda` for the affine
/// direction, `jdiv(lambda, target)` for the corrector).
#[allow(clippy::too_many_arguments)]
fn oracle_solve_dir_dense_schur(
    a: &CscMatrix,
    g: &CscMatrix,
    sc: &super::cone::Scaling,
    blk: &super::cone::Blocks,
    rx: &[f64],
    ry: &[f64],
    rz: &[f64],
    rc: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = g.ncols();
    let p = a.nrows();
    let m = g.nrows();
    let ad = a.to_dense_rows();
    let gd = g.to_dense_rows();

    // B = W^{-1} G (dense, m x n), built column-by-column.
    let mut bmat = vec![vec![0.0; n]; m];
    for j in 0..n {
        let col: Vec<f64> = (0..m).map(|i| gd[i][j]).collect();
        let bcol = sc.apply_winv(blk, &col);
        for i in 0..m {
            bmat[i][j] = bcol[i];
        }
    }
    // H = B^T B (dense, n x n) + regularization.
    let mut h = vec![vec![0.0; n]; n];
    for r in 0..m {
        for i in 0..n {
            let bi = bmat[r][i];
            if bi != 0.0 {
                for j in 0..n {
                    h[i][j] += bi * bmat[r][j];
                }
            }
        }
    }
    for (i, row) in h.iter_mut().enumerate() {
        row[i] += ORACLE_REG_DELTA;
    }

    let winv_rz = sc.apply_winv(blk, rz);
    let mut t: Vec<f64> = (0..m).map(|i| winv_rz[i] + rc[i]).collect();
    let mut bt_t = vec![0.0; n];
    for r in 0..m {
        let tr = t[r];
        if tr != 0.0 {
            for j in 0..n {
                bt_t[j] += bmat[r][j] * tr;
            }
        }
    }

    let total = n + p;
    let mut kkt = vec![vec![0.0; total]; total];
    for i in 0..n {
        for j in 0..n {
            kkt[i][j] = h[i][j];
        }
    }
    for q in 0..p {
        for i in 0..n {
            kkt[i][n + q] = ad[q][i];
            kkt[n + q][i] = ad[q][i];
        }
        kkt[n + q][n + q] = -ORACLE_REG_DELTA;
    }
    let mut rhs = vec![0.0; total];
    for i in 0..n {
        rhs[i] = -rx[i] - bt_t[i];
    }
    for i in 0..p {
        rhs[n + i] = -ry[i];
    }

    let sol = oracle_gauss_solve(kkt, rhs);
    let dx = sol[0..n].to_vec();
    let dy = sol[n..total].to_vec();

    let gdx: Vec<f64> = (0..m)
        .map(|i| gd[i].iter().zip(&dx).map(|(a, b)| a * b).sum())
        .collect();
    for i in 0..m {
        t[i] = gdx[i] + rz[i];
    }
    let w1 = sc.apply_winv(blk, &t);
    let inner: Vec<f64> = (0..m).map(|i| w1[i] + rc[i]).collect();
    let dz = sc.apply_winv(blk, &inner);
    let ds: Vec<f64> = (0..m).map(|i| -rz[i] - gdx[i]).collect();
    (dx, dy, dz, ds)
}

/// Mixed absolute/relative comparison: the `max(|old|, 1)` denominator means
/// components with `|old| <= 1` are held to *absolute* error `TOL` and larger
/// components to relative error `TOL`. Intentional -- the test problems'
/// direction components are `O(1)`-normalized by construction, and a pure
/// relative check would spuriously fail on near-zero components where both
/// solvers agree to machine precision in absolute terms.
#[allow(clippy::too_many_arguments)]
fn assert_dir_close(
    case: &str,
    phase: &str,
    dx_new: &[f64],
    dx_old: &[f64],
    dy_new: &[f64],
    dy_old: &[f64],
    dz_new: &[f64],
    dz_old: &[f64],
    ds_new: &[f64],
    ds_old: &[f64],
) {
    // 1e-5, not 1e-8: a single LDL solve (fixed AMD pivot order, no dynamic
    // pivoting) is measurably less accurate than partial-pivot Gaussian
    // elimination on some well-scaled-but-not-perfectly-conditioned cases
    // (observed up to ~2e-6 relative on `mixed_l2_soc3_soc2_p1`) -- expected
    // given the two use structurally different elimination strategies, not a
    // bug (a real algebra mismatch would show as an O(1) discrepancy, not
    // this). `conic_solve_matches_dense_schur_oracle_full_solve` below
    // checks that this per-step slack does not compound: full
    // multi-iteration solves still agree to `rel < 1e-8` in the final
    // iterate, since the outer IPM converges to the same KKT system
    // regardless of single-step precision.
    const TOL: f64 = 1e-5;
    let check = |label: &str, new: &[f64], old: &[f64]| {
        for (i, (&a, &b)) in new.iter().zip(old).enumerate() {
            let rel = (a - b).abs() / b.abs().max(1.0);
            assert!(
                rel < TOL,
                "{case} {phase} {label}[{i}]: new={a} old={b} rel={rel:e}"
            );
        }
    };
    check("dx", dx_new, dx_old);
    check("dy", dy_new, dy_old);
    check("dz", dz_new, dz_old);
    check("ds", ds_new, ds_old);
}

/// Newton-direction equivalence (affine and corrector) between the sparse
/// augmented KKT system (`conic::kkt::solve_dir`) and the independent dense
/// Schur-complement oracle above, across hand-built problems spanning
/// orthant-only, single-SOC, mixed orthant+multi-SOC, and randomized
/// orthant+multi-SOC structures. Evaluated at an arbitrary strictly-interior
/// `(x, y, s, z)` (not necessarily near-optimal): the equivalence being
/// tested is purely about the linear solve, which holds at any interior
/// point.
#[test]
fn conic_kkt_direction_matches_dense_schur_oracle() {
    use super::cone::{self, Blocks};
    use super::kkt;
    use otspot_num::linalg::kkt_solver::KktConfig;

    struct Case {
        name: &'static str,
        a: CscMatrix,
        g: CscMatrix,
        cone: ConeSpec,
        x: Vec<f64>,
        y: Vec<f64>,
        s: Vec<f64>,
        z: Vec<f64>,
    }

    let mut cases = vec![
        Case {
            name: "orthant_p1",
            a: csc(&[vec![1.0, 1.0]], 1, 2),
            g: csc(&[vec![-1.0, 0.0], vec![0.0, -1.0]], 2, 2),
            cone: ConeSpec {
                l: 2,
                soc: vec![],
                extra: vec![],
            },
            x: vec![0.3, 0.4],
            y: vec![0.1],
            s: vec![0.5, 0.6],
            z: vec![0.8, 0.7],
        },
        Case {
            name: "single_soc_p0",
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 3).unwrap(),
            g: csc(
                &[
                    vec![-1.0, 0.0, 0.0],
                    vec![0.0, -1.0, 0.0],
                    vec![0.0, 0.0, -1.0],
                ],
                3,
                3,
            ),
            cone: ConeSpec {
                l: 0,
                soc: vec![3],
                extra: vec![],
            },
            x: vec![0.2, 0.1, -0.05],
            y: vec![],
            s: vec![1.0, 0.2, -0.1],
            z: vec![1.2, -0.3, 0.15],
        },
        Case {
            name: "mixed_l2_soc3_soc2_p1",
            a: csc(&[vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], 1, 7),
            g: csc(
                &[
                    vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    vec![0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    vec![0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                    vec![0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0],
                    vec![0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
                    vec![0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
                    vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                ],
                7,
                7,
            ),
            cone: ConeSpec {
                l: 2,
                soc: vec![3, 2],
                extra: vec![],
            },
            x: vec![0.3, -0.2, 0.15, 0.1, -0.05, 0.4, 0.2],
            y: vec![0.05],
            s: vec![0.5, 0.6, 1.0, 0.2, -0.1, 1.0, 0.3],
            z: vec![0.4, 0.3, 1.3, -0.2, 0.15, 1.1, -0.25],
        },
    ];

    // Randomized orthant(l=2) + SOC(3,2) problems, G = -I, one equality row.
    for seed in [11u64, 22, 33] {
        let mut rng = Lcg(seed);
        let l = 2usize;
        let soc_dims = [3usize, 2usize];
        let m = l + soc_dims.iter().sum::<usize>();
        let n = m;
        let p = 1usize;

        let idx: Vec<usize> = (0..n).collect();
        let g = CscMatrix::from_triplets(&idx, &idx, &vec![-1.0; n], m, n).unwrap();
        let mut a_row = vec![0.0; n];
        a_row[0] = 1.0;
        a_row[n - 1] = 1.0;
        let a = csc(&[a_row], p, n);

        let x: Vec<f64> = (0..n).map(|_| rng.next_f(-0.5, 0.5)).collect();
        let y: Vec<f64> = (0..p).map(|_| rng.next_f(-0.5, 0.5)).collect();
        let mut s = vec![0.0; m];
        let mut z = vec![0.0; m];
        for si in s.iter_mut().take(l) {
            *si = rng.next_f(0.3, 2.0);
        }
        for zi in z.iter_mut().take(l) {
            *zi = rng.next_f(0.3, 2.0);
        }
        let mut off = l;
        for &d in &soc_dims {
            let sb = random_interior_soc_point(&mut rng, d);
            let zb = random_interior_soc_point(&mut rng, d);
            s[off..off + d].copy_from_slice(&sb);
            z[off..off + d].copy_from_slice(&zb);
            off += d;
        }

        cases.push(Case {
            name: "random_mixed",
            a,
            g,
            cone: ConeSpec {
                l,
                soc: soc_dims.to_vec(),
                extra: vec![],
            },
            x,
            y,
            s,
            z,
        });
    }

    // Randomized single large SOC (d=300) to exercise the rank-1-border
    // KKT representation end-to-end: `visit_border_pattern`/`border_values`,
    // `kkt::build_skeleton`'s auxiliary-variable assembly, AMD ordering, and
    // LDL factorization. `oracle_solve_dir_dense_schur` never materializes
    // `W^2` (only `apply_winv`/`apply_w`), so it is blind to which KKT
    // representation produced `sc` -- this is a genuine end-to-end
    // equivalence check, not a re-test of the algebra (that is
    // `soc_border_expansion_matches_dense_w2`, in isolation at small `d`).
    for seed in [44u64, 55] {
        let mut rng = Lcg(seed);
        let d = 300usize;
        let l = 0usize;
        let m = d;
        let n = m;
        let p = 1usize;

        let idx: Vec<usize> = (0..n).collect();
        let g = CscMatrix::from_triplets(&idx, &idx, &vec![-1.0; n], m, n).unwrap();
        let mut a_row = vec![0.0; n];
        a_row[0] = 1.0;
        a_row[n - 1] = 1.0;
        let a = csc(&[a_row], p, n);

        let x: Vec<f64> = (0..n).map(|_| rng.next_f(-0.5, 0.5)).collect();
        let y: Vec<f64> = (0..p).map(|_| rng.next_f(-0.5, 0.5)).collect();
        let s = random_interior_soc_point(&mut rng, d);
        let z = random_interior_soc_point(&mut rng, d);

        cases.push(Case {
            name: "single_large_soc_border",
            a,
            g,
            cone: ConeSpec {
                l,
                soc: vec![d],
                extra: vec![],
            },
            x,
            y,
            s,
            z,
        });
    }

    for case in &cases {
        let blk = Blocks::new(&case.cone);
        let n = case.g.ncols();
        let p = case.a.nrows();
        let m = case.g.nrows();

        let aty = kkt::spmtv(&case.a, &case.y);
        let gtz = kkt::spmtv(&case.g, &case.z);
        let rx: Vec<f64> = (0..n).map(|i| aty[i] + gtz[i]).collect();
        let ax = kkt::spmv(&case.a, &case.x);
        let ry: Vec<f64> = ax;
        let gx = kkt::spmv(&case.g, &case.x);
        let rz: Vec<f64> = (0..m).map(|i| gx[i] + case.s[i]).collect();

        let sc = cone::nt_scaling(&blk, &case.s, &case.z);
        let lambda = sc.apply_winv(&blk, &case.s);

        let mut caches = kkt::build_kkt_caches(&case.a, &case.g, &blk, n, p, None);
        let cfg = KktConfig::default();

        // Affine direction (rc = -lambda).
        let rc_aff: Vec<f64> = lambda.iter().map(|v| -v).collect();
        let probe_rhs = kkt::build_rhs(&sc, &blk, n, p, m, &rx, &ry, &rz, &rc_aff);
        let factor = kkt::factorize_with_retry(&mut caches, &sc, &blk, &probe_rhs, None, &cfg)
            .unwrap_or_else(|| panic!("{}: affine factorize failed", case.name));
        let (dx_a, dy_a, dz_a, ds_a) = kkt::solve_dir(
            &factor, &case.g, &sc, &blk, n, p, m, &rx, &ry, &rz, &rc_aff, None,
        )
        .expect("affine KKT solve failed");
        let (dx_a_o, dy_a_o, dz_a_o, ds_a_o) =
            oracle_solve_dir_dense_schur(&case.a, &case.g, &sc, &blk, &rx, &ry, &rz, &rc_aff);
        assert_dir_close(
            case.name, "affine", &dx_a, &dx_a_o, &dy_a, &dy_a_o, &dz_a, &dz_a_o, &ds_a, &ds_a_o,
        );

        // Corrector direction: a plausible sigma*mu target using the
        // affine direction just computed, exercising jprod/jdiv the same
        // way `conic::ipm::solve` does.
        let e = cone::identity(&blk);
        let mu = 0.3_f64;
        let sigma = 0.4_f64;
        let dsw = sc.apply_winv(&blk, &ds_a);
        let dzw = sc.apply_w(&blk, &dz_a);
        let corr = cone::jprod(&blk, &dsw, &dzw);
        let ll = cone::jprod(&blk, &lambda, &lambda);
        let target: Vec<f64> = (0..m)
            .map(|i| sigma * mu * e[i] - ll[i] - corr[i])
            .collect();
        let rc = cone::jdiv(&blk, &lambda, &target);
        let probe_rhs2 = kkt::build_rhs(&sc, &blk, n, p, m, &rx, &ry, &rz, &rc);
        let factor2 = kkt::factorize_with_retry(&mut caches, &sc, &blk, &probe_rhs2, None, &cfg)
            .unwrap_or_else(|| panic!("{}: corrector factorize failed", case.name));
        let (dx_c, dy_c, dz_c, ds_c) = kkt::solve_dir(
            &factor2, &case.g, &sc, &blk, n, p, m, &rx, &ry, &rz, &rc, None,
        )
        .expect("corrector KKT solve failed");
        let (dx_c_o, dy_c_o, dz_c_o, ds_c_o) =
            oracle_solve_dir_dense_schur(&case.a, &case.g, &sc, &blk, &rx, &ry, &rz, &rc);
        assert_dir_close(
            case.name,
            "corrector",
            &dx_c,
            &dx_c_o,
            &dy_c,
            &dy_c_o,
            &dz_c,
            &dz_c_o,
            &ds_c,
            &ds_c_o,
        );
    }
}

/// A from-scratch reference IPM (predictor-corrector, same NT scaling / step
/// control / convergence criteria as `conic::ipm::solve`) that uses
/// [`oracle_solve_dir_dense_schur`] for every Newton solve instead of
/// `conic::kkt`. Only handles the "converges to Optimal" path (the problems
/// below are feasible and bounded); no certificate detection, since that
/// machinery is unchanged by Phase 3a and already covered elsewhere in this
/// file.
fn reference_ipm_solve(
    problem: &ConicProblem,
    opts: &ConicOptions,
) -> (Vec<f64>, f64, bool, usize) {
    use super::cone::{self, Blocks};

    let blk = Blocks::new(&problem.cone);
    let n = problem.n();
    let p = problem.p();
    let m = problem.m();
    let nu = problem.cone.degree().max(1) as f64;
    let c = &problem.c;
    let bvec = &problem.b;
    let hvec = &problem.h;
    let nb = 1.0 + bvec.iter().map(|v| v * v).sum::<f64>().sqrt();
    let nc = 1.0 + c.iter().map(|v| v * v).sum::<f64>().sqrt();

    let e = cone::identity(&blk);
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; p];
    let mut z = e.clone();
    let mut s = e.clone();
    let mut converged = false;
    let mut iters = 0;

    for it in 0..opts.max_iter {
        iters = it + 1;
        let ad = problem.a.to_dense_rows();
        let gd = problem.g.to_dense_rows();
        let aty: Vec<f64> = (0..n)
            .map(|j| (0..p).map(|i| ad[i][j] * y[i]).sum::<f64>())
            .collect();
        let gtz: Vec<f64> = (0..n)
            .map(|j| (0..m).map(|i| gd[i][j] * z[i]).sum::<f64>())
            .collect();
        let rx: Vec<f64> = (0..n).map(|i| c[i] + aty[i] + gtz[i]).collect();
        let ax: Vec<f64> = (0..p)
            .map(|i| (0..n).map(|j| ad[i][j] * x[j]).sum::<f64>())
            .collect();
        let ry: Vec<f64> = (0..p).map(|i| ax[i] - bvec[i]).collect();
        let gx: Vec<f64> = (0..m)
            .map(|i| (0..n).map(|j| gd[i][j] * x[j]).sum::<f64>())
            .collect();
        let rz: Vec<f64> = (0..m).map(|i| gx[i] + s[i] - hvec[i]).collect();

        let sz: f64 = s.iter().zip(&z).map(|(a, b)| a * b).sum();
        let mu = sz / nu;
        let cx: f64 = c.iter().zip(&x).map(|(a, b)| a * b).sum();
        let pres = ry.iter().map(|v| v * v).sum::<f64>().sqrt() / nb;
        let dres = rx.iter().map(|v| v * v).sum::<f64>().sqrt() / nc;
        let gap = sz / (1.0 + cx.abs());
        if pres < opts.tol && dres < opts.tol && gap < opts.tol {
            converged = true;
            break;
        }

        let sc = cone::nt_scaling(&blk, &s, &z);
        let lambda = sc.apply_winv(&blk, &s);

        let rc_aff: Vec<f64> = lambda.iter().map(|v| -v).collect();
        let (_dx_a, _dy_a, dz_a, ds_a) =
            oracle_solve_dir_dense_schur(&problem.a, &problem.g, &sc, &blk, &rx, &ry, &rz, &rc_aff);
        let a_s = cone::max_step(&blk, &s, &ds_a, 1e16);
        let a_z = cone::max_step(&blk, &z, &dz_a, 1e16);
        let alpha_aff = a_s.min(a_z).min(1.0);
        let s_aff: Vec<f64> = (0..m).map(|i| s[i] + alpha_aff * ds_a[i]).collect();
        let z_aff: Vec<f64> = (0..m).map(|i| z[i] + alpha_aff * dz_a[i]).collect();
        let mu_aff: f64 = s_aff.iter().zip(&z_aff).map(|(a, b)| a * b).sum::<f64>() / nu;
        let sigma = if mu > 0.0 { (mu_aff / mu).powi(3) } else { 0.0 };

        let dsw = sc.apply_winv(&blk, &ds_a);
        let dzw = sc.apply_w(&blk, &dz_a);
        let corr = cone::jprod(&blk, &dsw, &dzw);
        let ll = cone::jprod(&blk, &lambda, &lambda);
        let target: Vec<f64> = (0..m)
            .map(|i| sigma * mu * e[i] - ll[i] - corr[i])
            .collect();
        let rc = cone::jdiv(&blk, &lambda, &target);
        let (dx, dy, dz, ds) =
            oracle_solve_dir_dense_schur(&problem.a, &problem.g, &sc, &blk, &rx, &ry, &rz, &rc);

        let a_s = cone::max_step(&blk, &s, &ds, 1e16);
        let a_z = cone::max_step(&blk, &z, &dz, 1e16);
        let alpha = (opts.step_frac * a_s.min(a_z)).min(1.0);
        if !alpha.is_finite() || alpha <= 0.0 {
            break;
        }
        for i in 0..n {
            x[i] += alpha * dx[i];
        }
        for i in 0..p {
            y[i] += alpha * dy[i];
        }
        for i in 0..m {
            z[i] += alpha * dz[i];
            s[i] += alpha * ds[i];
        }
    }

    let objective: f64 = c.iter().zip(&x).map(|(a, b)| a * b).sum();
    (x, objective, converged, iters)
}

/// Full-solve equivalence between `solve_socp` (sparse augmented KKT) and
/// the from-scratch [`reference_ipm_solve`] (dense Schur-complement oracle,
/// same outer predictor-corrector loop): `(x, obj, converged, iters)` must
/// match to `rel < 1e-6` on well-conditioned, feasible-and-bounded problems.
/// A looser tolerance than the single-step direction check above since this
/// compounds many Newton steps.
#[test]
fn conic_solve_matches_dense_schur_oracle_full_solve() {
    let opts = ConicOptions::default();

    let mut problems: Vec<(&'static str, ConicProblem)> = vec![
        (
            "tiny_socp",
            ConicProblem {
                c: vec![1.0, 0.0],
                a: csc(&[vec![0.0, 1.0]], 1, 2),
                b: vec![1.0],
                g: csc(&[vec![-1.0, 0.0], vec![0.0, -1.0]], 2, 2),
                h: vec![0.0, 0.0],
                cone: ConeSpec {
                    l: 0,
                    soc: vec![2],
                    extra: vec![],
                },
            },
        ),
        (
            "orthant_box",
            ConicProblem {
                c: vec![1.0, 2.0],
                a: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
                b: vec![],
                g: csc(
                    &[
                        vec![-1.0, 0.0],
                        vec![1.0, 0.0],
                        vec![0.0, -1.0],
                        vec![0.0, 1.0],
                    ],
                    4,
                    2,
                ),
                h: vec![0.0, 3.0, 0.0, 3.0],
                cone: ConeSpec {
                    l: 4,
                    soc: vec![],
                    extra: vec![],
                },
            },
        ),
    ];

    for seed in [7u64, 8] {
        let mut rng = Lcg(seed * 131 + 17);
        let n = 3usize;
        let m = n;
        let idx: Vec<usize> = (0..n).collect();
        let g = CscMatrix::from_triplets(&idx, &idx, &vec![-1.0; n], m, n).unwrap();
        let h = vec![0.0; m];
        let c: Vec<f64> = (0..n).map(|_| rng.next_f(-1.0, 1.0)).collect();
        let a = csc(&[vec![1.0, 0.0, 1.0]], 1, n);
        let b = vec![rng.next_f(1.0, 3.0)];
        problems.push((
            "random_soc3",
            ConicProblem {
                c,
                a,
                b,
                g,
                h,
                cone: ConeSpec {
                    l: 0,
                    soc: vec![3],
                    extra: vec![],
                },
            },
        ));
    }

    for (name, problem) in &problems {
        let res = solve_socp(problem, &opts);
        let (x_ref, obj_ref, converged_ref, iters_ref) = reference_ipm_solve(problem, &opts);

        assert_eq!(
            res.status == SolveStatus::Optimal,
            converged_ref,
            "{name}: convergence mismatch, new={:?} old_converged={converged_ref}",
            res.status
        );
        if converged_ref {
            let obj_scale = obj_ref.abs().max(1.0);
            assert!(
                (res.objective - obj_ref).abs() / obj_scale < 1e-8,
                "{name}: objective mismatch new={} old={}",
                res.objective,
                obj_ref
            );
            for (i, (&xn, &xo)) in res.x.iter().zip(&x_ref).enumerate() {
                let rel = (xn - xo).abs() / xo.abs().max(1.0);
                assert!(rel < 1e-8, "{name}: x[{i}] new={xn} old={xo} rel={rel:e}");
            }
            assert!(
                res.iterations.abs_diff(iters_ref) <= 2,
                "{name}: iteration count diverged new={} old={iters_ref}",
                res.iterations
            );
        }
    }
}

/// QPLIB_8585-shaped convex QCQP smoke through the *real* bridge
/// (`solve_qcqp` -> `to_conic` -> border-path conic KKT): `n = 99,999`,
/// diagonal objective `P0 = diag(4e-5)` (8585's objective scale), one
/// full-support ball constraint -- the bridge emits two SOCs of dimension
/// `n+2 = 100,001`. Closed form by symmetry (`x_i = t`, ball active):
/// `t = sqrt(2/n)`, `obj = 4e-5 - sqrt(2/n)`. (The actual QPLIB_8585 cannot
/// exercise this path: its quadratic *equality* constraints route it to the
/// nonconvex spatial B&B, which rejects its infinite bounds before any
/// conic bridge runs. This synthetic twin keeps the scale/structure while
/// staying convex.)
///
/// Measured (release, this machine): Optimal in 9 iterations, 0.70s,
/// ~172 MB cgroup peak RSS -- default-tier viable only because of the
/// border representation (a dense `W^2` for one of these cones alone would
/// be an 80 GB allocation).
#[test]
#[allow(clippy::print_stderr)] // reports the measured iters/time for the doc comment
fn qcqp_bridge_huge_diag_smoke() {
    const N: usize = 99_999;
    const P0_DIAG: f64 = 4e-5;
    let idx: Vec<usize> = (0..N).collect();
    let p0 = CscMatrix::from_triplets(&idx, &idx, &vec![P0_DIAG; N], N, N).unwrap();
    let ball_p = CscMatrix::from_triplets(&idx, &idx, &vec![1.0; N], N, N).unwrap();
    let prob = QcqpProblem {
        n: N,
        p0: Some(p0),
        q0: vec![-1.0 / N as f64; N],
        quad: vec![QuadConstraint {
            p: ball_p,
            q: vec![0.0; N],
            r: -1.0,
        }],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, N).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, N).unwrap(),
        b_eq: vec![],
    };
    let t0 = std::time::Instant::now();
    let r = solve_qcqp(&prob, &ConicOptions::default());
    let dt = t0.elapsed().as_secs_f64();
    let t = (2.0 / N as f64).sqrt();
    let expected = 0.5 * P0_DIAG * 2.0 - t; // (1/2) t^2 P0 n - (1/n) t n, with (n t^2)/2 = 1
    eprintln!(
        "huge bridge smoke: status={:?} obj={:.9} expected={:.9} iters={} time={dt:.2}s",
        r.status, r.objective, expected, r.iterations
    );
    assert_eq!(r.status, SolveStatus::Optimal);
    let rel = (r.objective - expected).abs() / expected.abs().max(1.0);
    assert!(
        rel < 1e-4,
        "obj={} expected={expected} rel={rel:e}",
        r.objective
    );
}

/// `O(d)` fill fence for the border representation at the `L`-factor level:
/// factorizes one Newton system for a single `d = 100,000` SOC and asserts
/// `nnz(L)` stays linear in `d`. With the aux columns pinned to the tail of
/// the AMD order (`kkt::amd_pinned`, or the border candidate, whose AMD defers such
/// high-degree auxiliaries to the end alike), each dense border column
/// contributes `O(d)` entries to `L` and nothing else fills, so `nnz(L)` is
/// a small multiple of `d` (measured: `nnz(L) = 400,008 = 4.00 * d` for
/// this problem; a dense `W^2` block would force
/// `nnz(L) >= d(d+1)/2 = 5.0e9`). The `8 * d` budget gives 2x headroom
/// over the measured value while sitting 4 orders of magnitude below the
/// dense regression.
#[test]
#[allow(clippy::print_stderr)] // reports the measured nnz(L) for the doc comment
fn conic_border_l_fill_stays_linear() {
    use super::cone::{self, Blocks};
    use super::kkt;
    use otspot_num::linalg::kkt_solver::KktConfig;

    const D: usize = 100_000;
    let n = D;
    let p = 1usize;
    let m = D;
    let mut rng = Lcg(4242);
    let idx: Vec<usize> = (0..n).collect();
    let g = CscMatrix::from_triplets(&idx, &idx, &vec![-1.0; n], m, n).unwrap();
    let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], p, n).unwrap();
    let s = random_interior_soc_point(&mut rng, D);
    let z = random_interior_soc_point(&mut rng, D);
    let x = vec![0.0; n];
    let y = vec![0.0; p];
    let cone_spec = ConeSpec {
        l: 0,
        soc: vec![D],
        extra: vec![],
    };
    let blk = Blocks::new(&cone_spec);

    let aty = kkt::spmtv(&a, &y);
    let gtz = kkt::spmtv(&g, &z);
    let rx: Vec<f64> = (0..n).map(|i| aty[i] + gtz[i]).collect();
    let ry = kkt::spmv(&a, &x);
    let gx = kkt::spmv(&g, &x);
    let rz: Vec<f64> = (0..m).map(|i| gx[i] + s[i]).collect();
    let sc = cone::nt_scaling(&blk, &s, &z);
    let lambda = sc.apply_winv(&blk, &s);
    let rc: Vec<f64> = lambda.iter().map(|v| -v).collect();

    let mut caches = kkt::build_kkt_caches(&a, &g, &blk, n, p, None);
    let probe_rhs = kkt::build_rhs(&sc, &blk, n, p, m, &rx, &ry, &rz, &rc);
    let factor = kkt::factorize_with_retry(
        &mut caches,
        &sc,
        &blk,
        &probe_rhs,
        None,
        &KktConfig::default(),
    )
    .expect("factorize failed");
    let nnz_l = factor
        .nnz_l()
        .expect("huge single SOC must factor on the direct LDL path");
    eprintln!("d={D} nnz_l={nnz_l} ({:.2} * d)", nnz_l as f64 / D as f64);
    assert!(
        nnz_l <= 8 * D,
        "border L fill nnz_l={nnz_l} exceeds 8*d={} -- aux tail pinning or \
         border sparsity regressed",
        8 * D
    );
}

/// Direct border-vs-dense-Schur-oracle equivalence for every ordering
/// candidate: `k = 16` cones of dimension `d = 8` get their production Newton
/// directions (affine, via the full `build_kkt_caches` / `build_kkt_caches_forced`
/// -> `factorize_with_retry` -> `solve_dir` pipeline) under the border, pinned
/// and auto orders, compared against the independent dense-Schur oracle on the
/// same problem structure and seed. A slot-placement or assembly bug specific
/// to one ordering branch shows up as O(1) divergence on that branch only (the
/// aux-after-`dz` precedence itself is fenced by
/// `kkt::tests::aux_order_precedence_*`).
#[test]
fn conic_kkt_ordering_strategies_direction_equivalence() {
    use super::cone::{self, Blocks};
    use super::kkt::{self, Candidate};
    use otspot_num::linalg::kkt_solver::KktConfig;

    for strategy in [Some(Candidate::Border), Some(Candidate::Pinned), None] {
        let (d, k) = (8usize, 16usize);
        let mut rng = Lcg(4455);
        let l = 0usize;
        let m = k * d;
        let n = m;
        let p = 1usize;

        let idx: Vec<usize> = (0..n).collect();
        let g = CscMatrix::from_triplets(&idx, &idx, &vec![-1.0; n], m, n).unwrap();
        let mut a_row = vec![0.0; n];
        a_row[0] = 1.0;
        a_row[n - 1] = 1.0;
        let a = csc(&[a_row], p, n);

        let x: Vec<f64> = (0..n).map(|_| rng.next_f(-0.5, 0.5)).collect();
        let y: Vec<f64> = (0..p).map(|_| rng.next_f(-0.5, 0.5)).collect();
        let s: Vec<f64> = (0..k)
            .flat_map(|_| random_interior_soc_point(&mut rng, d))
            .collect();
        let z: Vec<f64> = (0..k)
            .flat_map(|_| random_interior_soc_point(&mut rng, d))
            .collect();

        let cone_spec = ConeSpec {
            l,
            soc: vec![d; k],
            extra: vec![],
        };
        let blk = Blocks::new(&cone_spec);

        let aty = kkt::spmtv(&a, &y);
        let gtz = kkt::spmtv(&g, &z);
        let rx: Vec<f64> = (0..n).map(|i| aty[i] + gtz[i]).collect();
        let ry = kkt::spmv(&a, &x);
        let gx = kkt::spmv(&g, &x);
        let rz: Vec<f64> = (0..m).map(|i| gx[i] + s[i]).collect();

        let sc = cone::nt_scaling(&blk, &s, &z);
        let lambda = sc.apply_winv(&blk, &s);
        let rc_aff: Vec<f64> = lambda.iter().map(|v| -v).collect();

        let mut caches = match strategy {
            Some(c) => kkt::build_kkt_caches_forced(&a, &g, &blk, n, p, c),
            None => kkt::build_kkt_caches(&a, &g, &blk, n, p, None),
        };
        let probe_rhs = kkt::build_rhs(&sc, &blk, n, p, m, &rx, &ry, &rz, &rc_aff);
        let factor = kkt::factorize_with_retry(
            &mut caches,
            &sc,
            &blk,
            &probe_rhs,
            None,
            &KktConfig::default(),
        )
        .unwrap_or_else(|| panic!("{strategy:?}: factorize failed"));
        let (dx, dy, dz, ds) = kkt::solve_dir(
            &factor, &g, &sc, &blk, n, p, m, &rx, &ry, &rz, &rc_aff, None,
        )
        .expect("border KKT solve failed");
        let (dx_o, dy_o, dz_o, ds_o) =
            oracle_solve_dir_dense_schur(&a, &g, &sc, &blk, &rx, &ry, &rz, &rc_aff);
        // 1e-4, not `assert_dir_close`'s 1e-5: at `m ~ 144` the oracle's
        // partial-pivot Gaussian elimination and the production LDL each
        // accumulate more rounding than on that helper's O(10)-dim cases,
        // while the bug class this test guards -- ordering-branch-specific
        // assembly errors -- shows up as O(1) divergence on that branch
        // only.
        const TOL: f64 = 1e-4;
        let check = |label: &str, new_v: &[f64], old_v: &[f64]| {
            for (i, (&a_, &b_)) in new_v.iter().zip(old_v).enumerate() {
                let rel = (a_ - b_).abs() / b_.abs().max(1.0);
                assert!(
                    rel < TOL,
                    "{strategy:?} {label}[{i}]: new={a_} old={b_} rel={rel:e}"
                );
            }
        };
        check("dx", &dx, &dx_o);
        check("dy", &dy, &dy_o);
        check("dz", &dz, &dz_o);
        check("ds", &ds, &ds_o);
    }
}

// ---------------------------------------------------------------------------
// PR #25 review findings: QCQP bridge repros (memo 22/23/24/32/37).
// ---------------------------------------------------------------------------

fn empty_mat(nrows: usize, ncols: usize) -> CscMatrix {
    CscMatrix::from_triplets(&[], &[], &[], nrows, ncols).unwrap()
}

/// memo 22 (P1): a rank-deficient PSD quadratic constraint must keep the
/// untouched direction unbounded. `min x0  s.t.  x1^2 <= 1, x0 <= 0` is
/// unbounded below; a clamped zero pivot instead adds ~1e-14*x0^2 curvature
/// to the constraint, bounding x0 at ~ -1.4e7 and reporting a clean Optimal.
#[test]
fn rank_deficient_quad_constraint_keeps_unbounded_direction() {
    let n = 2;
    let p = csc(&[vec![0.0, 0.0], vec![0.0, 2.0]], n, n);
    let qp = QcqpProblem {
        n,
        p0: None,
        q0: vec![1.0, 0.0],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0; n],
            r: -1.0,
        }],
        g_lin: csc(&[vec![1.0, 0.0]], 1, n),
        h_lin: vec![0.0],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    let (_, _, unproven) = to_conic(&qp).expect("PSD rank-deficient must be accepted");
    assert!(
        !unproven,
        "exact zero-pivot factorization must not flag convexity_unproven"
    );
    let res = solve_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Unbounded, "res={res:?}");
}

/// memo 22 equivalence: a rank-deficient PSD matrix with off-diagonal fill,
/// `P = [[1,1],[1,1]] = L L^T` with `L = [[1,0],[1,0]]` (second pivot exactly
/// zero), must factor exactly: the zero-pivot column of `L` is all-zero, so
/// the corresponding SOC row vanishes and no curvature is invented.
/// Independent oracle: the factor is written out by hand above; the solve is
/// checked against the closed form of `min (1/2)(x0+x1)^2 - (x0+x1)` on
/// `[0,2]^2` (optimum along `x0+x1 = 1`, objective `-1/2`).
#[test]
fn to_conic_rank_deficient_fill_factors_exactly() {
    let n = 2;
    let p0 = csc(&[vec![1.0, 1.0], vec![1.0, 1.0]], n, n);
    let g_lin = csc(
        &[
            vec![1.0, 0.0],
            vec![-1.0, 0.0],
            vec![0.0, 1.0],
            vec![0.0, -1.0],
        ],
        4,
        n,
    );
    let qp = QcqpProblem {
        n,
        p0: Some(p0),
        q0: vec![-1.0, -1.0],
        quad: vec![],
        g_lin,
        h_lin: vec![2.0, 0.0, 2.0, 0.0],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    let (conic, nvar, unproven) = to_conic(&qp).expect("rank-deficient PSD accepted");
    assert!(!unproven, "exact factorization must not flag unproven");
    assert_eq!(nvar, 3);
    let gd = conic.g.to_dense_rows();
    // SOC block rows 4..8: [s0; sqrt2 R x (2 rows); s_last].
    let s2 = std::f64::consts::SQRT_2;
    let expect_r0 = [-s2, -s2, 0.0]; // -sqrt2 * R row0 = -sqrt2*[1,1]
    for (j, &e) in expect_r0.iter().enumerate() {
        assert!(
            (gd[5][j] - e).abs() < 1e-12,
            "R row0 col{j}: {} vs {e}",
            gd[5][j]
        );
    }
    for (j, &v) in gd[6].iter().enumerate() {
        assert_eq!(
            v, 0.0,
            "zero-pivot R row1 col{j} must be exactly zero, got {v}"
        );
    }
    let res = solve_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        (res.objective - (-0.5)).abs() < 1e-5,
        "closed-form objective -0.5, got {}",
        res.objective
    );
}

// ---------------------------------------------------------------------------
// PR #25 review (P1): `sparse_cholesky_lower` dropped the whole Schur-complement
// row below a zero/jitter-band pivot unconditionally, even when that row's
// off-diagonal entries were *not* zero. For a symmetric matrix a zero pivot
// `M[j][j] = 0` forces `M[r][j] = 0` for every `r` (2x2 minor degenerates to
// `-M[r][j]^2`, PSD only at `M[r][j] = 0`); dropping a nonzero `M[r][j]` instead
// of rejecting turned a nonconvex QCQP into a "certified convex" SOCP over a
// different feasible region. The tests exercise both call sites — `to_conic`
// (`sparse_cholesky_lower`) and `solve_qp_problem_as_qcqp` (`touched_cholesky`)
// — with every expected outcome derived independently (determinant sign /
// eigenvalues, or a closed-form optimum), never from the impl under test.
// ---------------------------------------------------------------------------

/// `Q = [[0,1],[1,0]]` is indefinite: `det(Q) = 0*0 - 1*1 = -1 < 0`, and a
/// symmetric matrix with a negative determinant has an odd number of
/// negative eigenvalues, so it cannot be PSD. `to_conic` must reject it via
/// the quadratic-constraint Cholesky (`sparse_cholesky_lower`), not silently
/// factor it as if the off-diagonal 1 were zero.
#[test]
fn qcqp_indefinite_offdiagonal_rejected_via_to_conic() {
    let n = 2;
    let p = csc(&[vec![0.0, 1.0], vec![1.0, 0.0]], n, n);
    let qp = QcqpProblem {
        n,
        p0: None,
        q0: vec![0.0, 0.0],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0; n],
            r: -1.0,
        }],
        g_lin: empty_mat(0, n),
        h_lin: vec![],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    let err = to_conic(&qp).expect_err("indefinite Q=[[0,1],[1,0]] must be rejected");
    assert!(
        err.contains("not PSD"),
        "expected a not-PSD rejection, got: {err}"
    );
}

/// Same `Q = [[0,1],[1,0]]` matrix, through the *other* Cholesky call site:
/// `solve_qp_problem_as_qcqp` -> `qp_problem_to_conic` -> `touched_cholesky`.
/// This is the lead's exact reproduction: `2*x0*x1 <= 1` reported
/// `status=Optimal objective=2.05e-15 convexity_unproven=false` before the
/// fix (the SOC row for the cross term vanished, leaving an unconstrained
/// problem trivially solved at the origin). It must now be rejected.
#[test]
fn qcqp_indefinite_offdiagonal_rejected_via_touched_cholesky() {
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 2;
    let q_obj = CscMatrix::new(n, n);
    let c = vec![0.0, 0.0];
    let a = CscMatrix::from_triplets(&[], &[], &[], 1, n).unwrap();
    let b = vec![1.0]; // (1/2) x^T Q x <= 1  =>  x0*x1 <= 1
    let bounds = vec![(-10.0, 10.0); n];
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 1, 1.0));
    qc.triplets.push((1, 0, 1.0));
    let mut qp = QpProblem::new(q_obj, c, a, b, bounds, vec![ConstraintType::Le]).unwrap();
    qp.set_quadratic_constraints(vec![qc]).unwrap();

    let res = solve_qp_problem_as_qcqp(&qp, &ConicOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "nonconvex constraint must not be certified as a solved convex SOCP, got {res:?}"
    );
}

/// `Q = diag(1, 0)` is a genuine rank-deficient PSD matrix (eigenvalues `1`
/// and `0`, both `>= 0`): the zero pivot at column 1 has no off-diagonal
/// entries at all (structurally absent, not just numerically small), so it
/// must still factor exactly and pass, unaffected by the new off-diagonal
/// check. Exercises `sparse_cholesky_lower` via `to_conic`.
#[test]
fn qcqp_true_rank_deficient_diag_still_accepted_via_to_conic() {
    let n = 2;
    let p = csc(&[vec![1.0, 0.0], vec![0.0, 0.0]], n, n);
    let qp = QcqpProblem {
        n,
        p0: None,
        q0: vec![0.0, 0.0],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0; n],
            r: -1.0,
        }],
        g_lin: empty_mat(0, n),
        h_lin: vec![],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    let (conic, _nvar, unproven) = to_conic(&qp).expect("diag(1,0) is PSD, must be accepted");
    assert!(
        !unproven,
        "exact rank-deficient factorization must not flag unproven"
    );
    // SOC block rows are [s0; sqrt2 * R x (2 rows); s_last] starting at row 0
    // (no linear inequalities here); R row1 (the zero-pivot column) must be
    // exactly the zero vector.
    let gd = conic.g.to_dense_rows();
    assert_eq!(gd[1], vec![-std::f64::consts::SQRT_2, 0.0], "R row0");
    assert_eq!(
        gd[2],
        vec![0.0, 0.0],
        "R row1 (zero pivot) must vanish exactly"
    );
}

/// `Q = diag(1, 0)` through `touched_cholesky` (`solve_qp_problem_as_qcqp`):
/// same independent PSD justification as the `to_conic` case above.
#[test]
fn qcqp_true_rank_deficient_diag_still_accepted_via_touched_cholesky() {
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 2;
    let q_obj = CscMatrix::new(n, n);
    let c = vec![0.0, 0.0];
    let a = CscMatrix::from_triplets(&[], &[], &[], 1, n).unwrap();
    let b = vec![1.0];
    let bounds = vec![(-10.0, 10.0); n];
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, 1.0));
    let mut qp = QpProblem::new(q_obj, c, a, b, bounds, vec![ConstraintType::Le]).unwrap();
    qp.set_quadratic_constraints(vec![qc]).unwrap();

    let res = solve_qp_problem_as_qcqp(&qp, &ConicOptions::default());
    assert!(
        !matches!(res.status, SolveStatus::NotSupported(_)),
        "genuine rank-deficient PSD must not be rejected, got {res:?}"
    );
    assert!(
        !res.convexity_unproven,
        "exact factorization must not flag unproven"
    );
}

/// The all-zero matrix (`n=1` and `n=2`) is trivially PSD (both eigenvalues
/// 0): every pivot is exactly zero with no off-diagonal entries at all, so
/// it must be accepted with `convexity_unproven = false`.
#[test]
fn qcqp_zero_quadratic_matrix_accepted() {
    for n in [1usize, 2] {
        let p = csc(&vec![vec![0.0; n]; n], n, n);
        let qp = QcqpProblem {
            n,
            p0: None,
            q0: vec![0.0; n],
            quad: vec![QuadConstraint {
                p,
                q: vec![0.0; n],
                r: -1.0,
            }],
            g_lin: empty_mat(0, n),
            h_lin: vec![],
            a_eq: empty_mat(0, n),
            b_eq: vec![],
        };
        let (_, _, unproven) =
            to_conic(&qp).unwrap_or_else(|e| panic!("n={n}: zero matrix is PSD, rejected: {e}"));
        assert!(!unproven, "n={n}: zero matrix must not flag unproven");
    }
}

/// Helper: wrap a symmetric matrix `rows` as a single `<= r` quadratic
/// constraint over `n` variables (no objective / linear rows).
fn quad_only_qcqp(rows: &[Vec<f64>], n: usize, r: f64) -> QcqpProblem {
    QcqpProblem {
        n,
        p0: None,
        q0: vec![0.0; n],
        quad: vec![QuadConstraint {
            p: csc(rows, n, n),
            q: vec![0.0; n],
            r,
        }],
        g_lin: empty_mat(0, n),
        h_lin: vec![],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    }
}

/// Helper: build the rank-1 outer product `v v^T` as a dense matrix.
fn outer(v: &[f64]) -> Vec<Vec<f64>> {
    let n = v.len();
    (0..n)
        .map(|i| (0..n).map(|j| v[i] * v[j]).collect())
        .collect()
}

/// PR #25 review (new P1): the off-diagonal / pivot tolerances must be
/// *scale-relative*, not the earlier absolute `1e-9`. A rank-1 `v v^T` is
/// PSD at every scale (independent oracle: `x^T (v v^T) x = (v.x)^2 >= 0`,
/// and being rank 1 with `n >= 2` its smallest eigenvalue is exactly 0), so
/// it must be accepted regardless of `‖v‖`. The measured pure-rounding Schur
/// residual grows like `‖M‖·eps` (e.g. `1.56e-2` at `‖v‖~1e7`), so the old
/// absolute `1e-9` threshold falsely rejected the large-scale members.
///
/// Both the raw `v v^T` (residual usually exactly 0) and the lead's
/// `[s, 1.3s, 0.7s]` variant (nonzero `~1.56e-2` rounding residual) are
/// covered, across scales spanning `‖M‖ ~ 1e0 … 1e28`.
///
/// Sentinel: reverting the tolerances to absolute `1e-9` makes every
/// `s >= ~1e3` case FAIL (`to_conic` returns `Err`/`NotSupported`).
#[test]
fn qcqp_rank_one_psd_accepted_at_every_scale() {
    // Exercises both Cholesky call sites; residual is exactly 0 or pure
    // rounding, so a correct scale-relative factor keeps `unproven` clear.
    for &s in &[1.0f64, 1e3, 1e7, 1.1e7, 1e10, 1e14] {
        for v in [
            vec![s, s, 0.5 * s],       // integer-ratio: products often exact
            vec![s, 1.3 * s, 0.7 * s], // lead's variant: nonzero rounding residual
        ] {
            let n = v.len();
            let m = outer(&v);
            let qp = quad_only_qcqp(&m, n, -1.0);
            let (_, _, unproven) = to_conic(&qp)
                .unwrap_or_else(|e| panic!("v v^T is rank-1 PSD (s={s}), rejected: {e}"));
            assert!(
                !unproven,
                "s={s}: within-rounding rank-1 PSD must not flag convexity_unproven"
            );

            // Same matrix via the sparse per-constraint path.
            use crate::qp::{QcqpMatrix, QpProblem};
            let q_obj = CscMatrix::new(n, n);
            let a = CscMatrix::from_triplets(&[], &[], &[], 1, n).unwrap();
            let bounds = vec![(-1e15, 1e15); n];
            let mut qc = QcqpMatrix::new(n);
            for (i, row) in m.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    if val != 0.0 {
                        qc.triplets.push((i, j, val));
                    }
                }
            }
            let mut qp2 = QpProblem::new(
                q_obj,
                vec![0.0; n],
                a,
                vec![1.0],
                bounds,
                vec![ConstraintType::Le],
            )
            .unwrap();
            qp2.set_quadratic_constraints(vec![qc]).unwrap();
            let res = solve_qp_problem_as_qcqp(&qp2, &ConicOptions::default());
            assert!(
                !matches!(res.status, SolveStatus::NotSupported(_)),
                "s={s}: rank-1 PSD must not be rejected via touched_cholesky, got {res:?}"
            );
            assert!(
                !res.convexity_unproven,
                "s={s}: must not flag convexity_unproven"
            );
        }
    }
}

/// Companion to the scale sweep with irrational ratios (`v = [s, s·π,
/// s·e]`): still exactly rank-1 PSD (`λ_min = 0`), so accepted. The reviewer
/// noted this matrix has a *larger* absolute `λ_min` magnitude (`~ -0.18` at
/// `s = 1.1e7`) than some rejected ones, underscoring that accept/reject must
/// track the *relative* definiteness (`λ_min / ‖M‖ ≈ -eps`), not an absolute
/// residual size.
#[test]
fn qcqp_rank_one_psd_irrational_ratios_accepted() {
    let s = 1.1e7;
    let v = [s, s * std::f64::consts::PI, s * std::f64::consts::E];
    let m = outer(&v);
    let qp = quad_only_qcqp(&m, 3, -1.0);
    let (_, _, unproven) = to_conic(&qp).expect("v v^T with irrational ratios is rank-1 PSD");
    assert!(!unproven, "rank-1 PSD must not flag convexity_unproven");
}

/// A *relatively* indefinite matrix must be rejected at every scale: scaling
/// a matrix by `c > 0` scales all eigenvalues by `c`, so it cannot change the
/// sign of `λ_min`. Independent oracle: `det([[0,b],[b,0]]) = -b^2 < 0` for
/// any `b != 0`, and a symmetric matrix with negative determinant has an odd
/// number of negative eigenvalues, so it is not PSD — at any `b`.
///
/// This is the counterpart to `qcqp_rank_one_psd_accepted_at_every_scale`:
/// together they show the decision follows relative definiteness, rejecting
/// `[[0,1e-10],[1e-10,0]]` (`λ_min = -1e-10 = -‖M‖`, relatively as indefinite
/// as `[[0,1],[1,0]]`) precisely because the residual `1e-10` vastly exceeds
/// its rounding floor `‖M‖·eps ~ 1e-26`.
#[test]
fn qcqp_relatively_indefinite_rejected_at_every_scale() {
    for &b in &[1.0f64, 1e6, 1e-10] {
        let m = vec![vec![0.0, b], vec![b, 0.0]];
        let qp = quad_only_qcqp(&m, 2, -1.0);
        assert!(
            to_conic(&qp).is_err(),
            "b={b}: det = -b^2 < 0, not PSD, must be rejected at every scale"
        );
    }
}

/// 3x3 case where the zero pivot appears only after a Schur-complement
/// update (not on the raw input diagonal): `P = v v^T` with `v = (1, 1,
/// 0.5)`. Independent oracle: any outer product `v v^T` is PSD, since
/// `x^T (v v^T) x = (v.x)^2 >= 0` for every `x` -- no eigen-decomposition
/// needed. Column 0 eliminates to pivot `1`; column 1's Schur complement
/// (`P[1][1] - L[1][0]^2 = 1 - 1 = 0`, using exact binary fractions so this
/// is exact, not approximate) is the zero pivot under test, with the
/// *raw* `P[2][1] = 0.5` off-diagonal reducing to exactly `0` only after the
/// Schur update (`0.5 - L[2][0]*L[1][0] = 0.5 - 0.5*1 = 0`).
#[test]
fn qcqp_schur_complement_zero_pivot_rank_one_accepted() {
    let n = 3;
    let v = [1.0, 1.0, 0.5];
    let mut rows = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            rows[i][j] = v[i] * v[j];
        }
    }

    // Via `to_conic` (`sparse_cholesky_lower`).
    let p = csc(&rows, n, n);
    let qp = QcqpProblem {
        n,
        p0: None,
        q0: vec![0.0; n],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0; n],
            r: -1.0,
        }],
        g_lin: empty_mat(0, n),
        h_lin: vec![],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    let (_, _, unproven) = to_conic(&qp).expect("v v^T is PSD by construction, must be accepted");
    assert!(
        !unproven,
        "exact Schur-complement zero pivot must not flag unproven"
    );

    // Via `solve_qp_problem_as_qcqp` (`touched_cholesky`), with a closed-form
    // optimum as the independent oracle: minimize `v.x` subject to
    // `(1/2)(v.x)^2 <= 1` (i.e. `(v.x)^2 <= 2`) and finite box bounds.
    // `v.x` ranges freely down to `-sqrt(2)` (attainable since `x = -sqrt(2)
    // * v / ||v||^2` has each coordinate well within `[-5,5]`), so the
    // optimal objective is `-sqrt(2)`.
    use crate::qp::{QcqpMatrix, QpProblem};
    let q_obj = CscMatrix::new(n, n);
    let c = v.to_vec();
    let a = CscMatrix::from_triplets(&[], &[], &[], 1, n).unwrap();
    let b = vec![1.0];
    let bounds = vec![(-5.0, 5.0); n];
    let mut qc = QcqpMatrix::new(n);
    for i in 0..n {
        for j in 0..n {
            if rows[i][j] != 0.0 {
                qc.triplets.push((i, j, rows[i][j]));
            }
        }
    }
    let mut qp2 = QpProblem::new(q_obj, c, a, b, bounds, vec![ConstraintType::Le]).unwrap();
    qp2.set_quadratic_constraints(vec![qc]).unwrap();
    let res = solve_qp_problem_as_qcqp(&qp2, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        !res.convexity_unproven,
        "exact factorization must not flag unproven"
    );
    assert!(
        (res.objective - (-2.0_f64.sqrt())).abs() < 1e-5,
        "closed-form optimum -sqrt(2), got {}",
        res.objective
    );
}

/// 3x3 case where the *same* elimination pattern as
/// `qcqp_schur_complement_zero_pivot_rank_one_accepted` produces a nonzero
/// Schur-complement residual instead of an exact zero: `P[1][2] = 0.6`
/// instead of `0.5` (everything else unchanged). Independent oracle:
/// `det(P) = 1*(1*0.25 - 0.6*0.6) - 1*(1*0.25 - 0.6*0.5) + 0.5*(1*0.6 -
/// 1*0.5) = 1*(-0.11) - 1*(-0.05) + 0.5*(0.1) = -0.11 + 0.05 + 0.05 = -0.01
/// < 0`. A symmetric matrix with a strictly negative determinant has an odd
/// number of negative eigenvalues and cannot be PSD, independent of any
/// leading-principal-minor argument. Must be rejected through both call
/// sites.
#[test]
fn qcqp_schur_complement_zero_pivot_indefinite_rejected() {
    let n = 3;
    let rows: Vec<Vec<f64>> = vec![
        vec![1.0, 1.0, 0.5],
        vec![1.0, 1.0, 0.6],
        vec![0.5, 0.6, 0.25],
    ];

    // Sanity-check the independent oracle's determinant claim itself, so a
    // typo in the hand computation above cannot silently invalidate the test.
    let det: f64 = rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
        - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
        + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]);
    assert!((det - (-0.01)).abs() < 1e-12, "det(P) recompute: {det}");

    // Via `to_conic` (`sparse_cholesky_lower`).
    let p = csc(&rows, n, n);
    let qp = QcqpProblem {
        n,
        p0: None,
        q0: vec![0.0; n],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0; n],
            r: -1.0,
        }],
        g_lin: empty_mat(0, n),
        h_lin: vec![],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    to_conic(&qp).expect_err("det(P) = -0.01 < 0: P cannot be PSD, must be rejected");

    // Via `solve_qp_problem_as_qcqp` (`touched_cholesky`).
    use crate::qp::{QcqpMatrix, QpProblem};
    let q_obj = CscMatrix::new(n, n);
    let c = vec![0.0; n];
    let a = CscMatrix::from_triplets(&[], &[], &[], 1, n).unwrap();
    let b = vec![1.0];
    let bounds = vec![(-5.0, 5.0); n];
    let mut qc = QcqpMatrix::new(n);
    for i in 0..n {
        for j in 0..n {
            if rows[i][j] != 0.0 {
                qc.triplets.push((i, j, rows[i][j]));
            }
        }
    }
    let mut qp2 = QpProblem::new(q_obj, c, a, b, bounds, vec![ConstraintType::Le]).unwrap();
    qp2.set_quadratic_constraints(vec![qc]).unwrap();
    let res = solve_qp_problem_as_qcqp(&qp2, &ConicOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "det(P) < 0: nonconvex constraint must not be certified solved, got {res:?}"
    );
}

/// memo 37 (P1) / memo 24 (P2): public `QcqpProblem` with inconsistent
/// dimensions must be rejected as an error, not panic (q0 too short) and not
/// silently drop the quadratic objective (`qcqp_objective`'s zeroed
/// `mat_vec_mul` fallback for a mis-sized `p0`).
#[test]
fn qcqp_dimension_mismatches_rejected_without_panic() {
    let n = 2;
    let base = QcqpProblem {
        n,
        p0: None,
        q0: vec![1.0, 1.0],
        quad: vec![],
        g_lin: csc(&[vec![1.0, 1.0]], 1, n),
        h_lin: vec![1.0],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    let cases: Vec<(&str, QcqpProblem)> = vec![
        ("q0_short", {
            let mut q = base.clone();
            q.q0 = vec![1.0];
            q
        }),
        ("q0_long", {
            let mut q = base.clone();
            q.q0 = vec![1.0; 3];
            q
        }),
        ("p0_oversized", {
            let mut q = base.clone();
            q.p0 = Some(csc(
                &[
                    vec![1.0, 0.0, 0.0],
                    vec![0.0, 1.0, 0.0],
                    vec![0.0, 0.0, 1.0],
                ],
                3,
                3,
            ));
            q
        }),
        ("p0_undersized", {
            let mut q = base.clone();
            q.p0 = Some(csc(&[vec![1.0]], 1, 1));
            q
        }),
        ("quad_p_wrong", {
            let mut q = base.clone();
            q.quad = vec![QuadConstraint {
                p: csc(&[vec![1.0]], 1, 1),
                q: vec![0.0; n],
                r: 0.0,
            }];
            q
        }),
        ("quad_q_short", {
            let mut q = base.clone();
            q.quad = vec![QuadConstraint {
                p: csc(&[vec![1.0, 0.0], vec![0.0, 1.0]], n, n),
                q: vec![0.0],
                r: 0.0,
            }];
            q
        }),
        ("g_lin_rows_mismatch", {
            let mut q = base.clone();
            q.h_lin = vec![1.0, 2.0];
            q
        }),
        ("g_lin_cols_mismatch", {
            let mut q = base.clone();
            q.g_lin = csc(&[vec![1.0]], 1, 1);
            q
        }),
        ("a_eq_rows_mismatch", {
            let mut q = base.clone();
            q.b_eq = vec![1.0];
            q
        }),
        ("a_eq_cols_mismatch", {
            let mut q = base.clone();
            q.a_eq = csc(&[vec![1.0, 1.0, 1.0]], 1, 3);
            q.b_eq = vec![1.0];
            q
        }),
    ];
    for (name, qp) in &cases {
        assert!(
            to_conic(qp).is_err(),
            "{name}: to_conic must reject the dimension mismatch"
        );
        let res = solve_qcqp(qp, &ConicOptions::default());
        assert!(
            matches!(res.status, SolveStatus::NotSupported(_)),
            "{name}: solve_qcqp must return NotSupported, got {:?}",
            res.status
        );
    }
}

/// memo 32 (P1): a `QpProblem` with structurally zero `Q` is a *linear*
/// objective; the bridge must not wrap it in a quadratic epigraph (which,
/// combined with pivot handling, perturbs the objective).
#[test]
fn zero_q_qp_problem_bridges_to_linear_objective() {
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 1;
    let q_obj = CscMatrix::new(n, n);
    let a = empty_mat(1, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, 2.0)); // (1/2)*2*x^2 = x^2 <= 1
    let mut src = QpProblem::new(
        q_obj,
        vec![-1.0],
        a,
        vec![1.0],
        vec![(0.0, 2.0)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    src.set_quadratic_constraints(vec![qc]).unwrap();

    let qp = qcqp_from_qp_problem(&src).expect("bridge accepts convex QCQP");
    assert!(
        qp.p0.is_none(),
        "zero-Q objective must stay linear (no epigraph reformulation)"
    );
    let (_, nvar, unproven) = to_conic(&qp).unwrap();
    assert_eq!(nvar, n, "no epigraph variable for a linear objective");
    assert!(!unproven);
    let res = solve_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    assert!(
        (res.objective - (-1.0)).abs() < 1e-5,
        "min -x s.t. x^2<=1, 0<=x<=2 has optimum -1, got {}",
        res.objective
    );
}

/// memo 23 (P2): a fixed variable bound (`lb == ub`) must bridge to an
/// equality row, matching the MISOCP path — the pair `x <= v`, `-x <= -v`
/// has no strictly feasible slack for the interior-point method.
#[test]
fn fixed_variable_bound_bridges_to_equality_row() {
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 2;
    let q_obj = CscMatrix::new(n, n);
    let a = empty_mat(1, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, 2.0));
    qc.triplets.push((1, 1, 2.0)); // x0^2 + x1^2 <= 4
    let mut src = QpProblem::new(
        q_obj,
        vec![-1.0, 0.0],
        a,
        vec![4.0],
        vec![(0.0, 5.0), (1.5, 1.5)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    src.set_quadratic_constraints(vec![qc]).unwrap();

    let qp = qcqp_from_qp_problem(&src).expect("bridge accepts convex QCQP");
    assert_eq!(
        qp.b_eq,
        vec![1.5],
        "fixed bound must become an equality rhs"
    );
    assert_eq!(
        qp.a_eq.to_dense_rows(),
        vec![vec![0.0, 1.0]],
        "fixed bound must become an equality row"
    );
    assert_eq!(
        qp.h_lin,
        vec![5.0, 0.0],
        "only the free variable keeps inequality bound rows"
    );
    // Behavior: max x0 on the circle with x1 fixed at 1.5:
    // x0* = sqrt(4 - 2.25) = sqrt(1.75), objective -sqrt(1.75).
    let res = solve_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    let expect = -(1.75f64).sqrt();
    assert!(
        (res.objective - expect).abs() < 1e-5,
        "closed-form {expect}, got {}",
        res.objective
    );
    assert!(
        (res.x[1] - 1.5).abs() < 1e-6,
        "x1 fixed at 1.5: {:?}",
        res.x
    );
}

/// Same fixed-bound scenario as `fixed_variable_bound_bridges_to_equality_row`,
/// but through the actual *production* bridge (`qp_problem_to_conic`, called
/// by `solve_qp_problem_as_qcqp`/`solve_qp`) rather than the reference
/// `qcqp_from_qp_problem` + `to_conic` pipeline: this closes a coverage gap
/// where the production path had the same fixed-bound-to-equality fix but no
/// dedicated sentinel of its own.
#[test]
fn qp_problem_to_conic_bridges_fixed_bound_to_equality_row() {
    use crate::conic::qcqp::qp_problem_to_conic;
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 2;
    let q_obj = CscMatrix::new(n, n);
    let a = empty_mat(1, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, 2.0));
    qc.triplets.push((1, 1, 2.0)); // x0^2 + x1^2 <= 4
    let mut src = QpProblem::new(
        q_obj,
        vec![-1.0, 0.0],
        a,
        vec![4.0],
        vec![(0.0, 5.0), (1.5, 1.5)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    src.set_quadratic_constraints(vec![qc]).unwrap();

    let (conic, _nvar, clamped) = qp_problem_to_conic(&src).expect("bridge accepts convex QCQP");
    assert!(!clamped, "P is exactly PSD, no jitter clamp expected");
    assert_eq!(
        conic.b,
        vec![1.5],
        "fixed bound must become an equality rhs"
    );
    assert_eq!(
        conic.a.to_dense_rows(),
        vec![vec![0.0, 1.0]],
        "fixed bound must become an equality row"
    );

    let res = solve_qp_problem_as_qcqp(&src, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "res={res:?}");
    let expect = -(1.75f64).sqrt();
    assert!(
        (res.objective - expect).abs() < 1e-5,
        "closed-form {expect}, got {}",
        res.objective
    );
    assert!(
        (res.x[1] - 1.5).abs() < 1e-6,
        "x1 fixed at 1.5: {:?}",
        res.x
    );
}

// ---------------------------------------------------------------------------
// PR #25 review: public-API input validation (conic entry points).
// ---------------------------------------------------------------------------

/// A trivially feasible 1-variable box SOCP (`0 <= x0 <= 1`), used as the
/// dimensionally-consistent base for the finite-data validation sentinels
/// below (only individual entries are corrupted per case).
fn valid_box_socp() -> ConicProblem {
    let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
    ConicProblem {
        c: vec![1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![1.0, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    }
}

#[test]
fn conic_problem_validate_rejects_non_finite_c_b_h_and_matrix_values() {
    // `validate()` previously checked only dimensions, so NaN/Inf in c,
    // b, h, or the A/G matrix values passed straight through to the IPM,
    // which reported an opaque `NumericalError` instead of classifying the
    // input itself as invalid.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut p = valid_box_socp();
        p.c[0] = bad;
        assert!(p.validate().is_err(), "c={bad}");

        let mut p = valid_box_socp();
        p.h[0] = bad;
        assert!(p.validate().is_err(), "h={bad}");

        // `CscMatrix::from_triplets` already rejects non-finite entries at
        // construction (its own, separate finite-data guard), so mutate an
        // already-built matrix via `values_mut()` (otspot-num's encapsulated
        // accessor — the field itself is `pub(crate)` to otspot-num, not
        // reachable from here) to exercise `validate()`'s check independent
        // of that upstream one.
        let mut p = valid_box_socp();
        p.g.values_mut()[0] = bad;
        assert!(p.validate().is_err(), "G={bad}");

        let mut p = valid_box_socp();
        p.a = csc(&[vec![1.0]], 1, 1);
        p.b = vec![0.0];
        p.a.values_mut()[0] = bad;
        assert!(p.validate().is_err(), "A={bad}");

        let mut p = valid_box_socp();
        p.a = csc(&[vec![1.0]], 1, 1);
        p.b = vec![bad];
        assert!(p.validate().is_err(), "b={bad}");
    }
    assert!(
        valid_box_socp().validate().is_ok(),
        "sentinel base must be valid"
    );
}

#[test]
fn solve_socp_reports_not_supported_for_non_finite_input_instead_of_numerical_error() {
    // Sentinel: routes the finite-data-validation fix through `solve_socp` end-to-end. Before
    // the fix this reached the IPM and surfaced as `NumericalError` (a
    // solver-side failure classification), not `NotSupported` (invalid
    // input); reverting the `validate()` finite-data checks makes this fail.
    let mut p = valid_box_socp();
    p.c[0] = f64::NAN;
    let res = solve_socp(&p, &ConicOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "{:?}",
        res.status
    );
}

#[test]
fn conic_problem_validate_rejects_wrong_a_ncols_even_when_p_is_zero() {
    // Confirmed repro: `A.ncols() != n` was only checked when
    // `p() > 0`, so a 0-row `A` with the wrong column count passed
    // `validate()` and later hit `kkt.rs`'s `debug_assert_eq!(a.ncols(), n)`
    // panic inside `solve_socp`. Exact repro: `c.len()=2`, `A` is `0x0`, `b=[]`.
    let g = csc(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2, 2);
    let prob = ConicProblem {
        c: vec![1.0, 1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 0).unwrap(),
        b: vec![],
        g,
        h: vec![1.0, 1.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    assert!(prob.validate().is_err(), "0x0 A with n=2 must be rejected");
    // End-to-end: must classify as NotSupported, not panic.
    let res = solve_socp(&prob, &ConicOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "{:?}",
        res.status
    );
}

#[test]
fn conic_options_validate_rejects_bad_tol_and_step_frac() {
    // Negative/zero/NaN tol and step_frac outside (0,1) previously ran
    // straight into the IPM (e.g. `step_frac <= 0` degenerates to a
    // non-positive step length, caught deep inside the iteration loop as a
    // confusing `NumericalError` rather than classified as invalid input up
    // front).
    for bad_tol in [0.0, -1.0, f64::NAN, f64::NEG_INFINITY] {
        let opts = ConicOptions {
            tol: bad_tol,
            ..ConicOptions::default()
        };
        assert!(opts.validate().is_err(), "tol={bad_tol}");
    }
    for bad_sf in [0.0, -0.1, 1.0, 1.5, f64::NAN] {
        let opts = ConicOptions {
            step_frac: bad_sf,
            ..ConicOptions::default()
        };
        assert!(opts.validate().is_err(), "step_frac={bad_sf}");
    }
    // max_iter = 0 is a legitimate extreme budget (forces immediate
    // MaxIterations without a certificate; see
    // `misocp_unresolved_nodes_do_not_prove_infeasibility`), not invalid input.
    let opts = ConicOptions {
        max_iter: 0,
        ..ConicOptions::default()
    };
    assert!(opts.validate().is_ok(), "max_iter=0 must stay legal");
    assert!(ConicOptions::default().validate().is_ok());
}

#[test]
fn solve_socp_reports_not_supported_for_invalid_options() {
    let opts = ConicOptions {
        step_frac: 0.0,
        ..ConicOptions::default()
    };
    let res = solve_socp(&valid_box_socp(), &opts);
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "{:?}",
        res.status
    );
}

#[test]
fn solve_socp_canonicalizes_non_optimal_objective() {
    // Confirmed repro: `ipm::solve` always set `objective = c^T x` from
    // whatever iterate it stopped at, so an Infeasible/Unbounded result
    // carried a meaningless number (repro: an infeasible `x<=0,
    // x>=1` SOCP reported `objective=0.0`). Only the two conclusive
    // no-usable-iterate statuses are canonicalized to the sentinels used
    // across the codebase (`SolverResult::infeasible`/`unbounded`: `+inf` /
    // `-inf`); inconclusive statuses keep their real iterate value -- see
    // `solve_socp_preserves_real_iterate_objective_when_inconclusive`.
    let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
    let infeasible = ConicProblem {
        c: vec![0.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![-1.0, 0.0], // x0 <= -1 and x0 >= 0.
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&infeasible, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
    assert_eq!(res.objective, f64::INFINITY, "obj={}", res.objective);

    let g = csc(&[vec![-1.0]], 1, 1);
    let unbounded = ConicProblem {
        c: vec![-1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![0.0], // x0 >= 0, min -x0 => unbounded below.
        cone: ConeSpec {
            l: 1,
            soc: vec![],
            extra: vec![],
        },
    };
    let res = solve_socp(&unbounded, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Unbounded, "{res:?}");
    assert_eq!(res.objective, f64::NEG_INFINITY, "obj={}", res.objective);
}

#[test]
fn solve_socp_preserves_real_iterate_objective_when_inconclusive() {
    // review 40 follow-up (P1): objective canonicalization must fire ONLY for
    // the conclusive no-usable-iterate statuses (Infeasible/Unbounded). An
    // inconclusive status (MaxIterations here; Timeout/NumericalError share the
    // arm) returns a still-improving iterate in `res.x` whose `dot(c, x)` is
    // the convergence-tracking value callers rely on; clobbering it to `+inf`
    // (as an over-broad `_ => f64::INFINITY` arm did) contradicts `res.x` and
    // erases that tracking (`simplex::timeout_result_with_incumbent` keeps the
    // real `c·x`; `+inf` is reserved for the incumbent-less bare timeout).
    // `min c^T x` over the unit ball `||x|| <= 1` (optimum `-||c||`) with
    // `max_iter = 3`: the IPM is still strictly improving, nowhere near the
    // 1e-9 tolerance, so it stops at MaxIterations with `x` well off its `0`.
    let n = 5usize;
    let c = vec![0.7, -1.3, 0.4, 1.1, -0.6];
    let mut grows = vec![vec![0.0; n]]; // row 0: radius bound t = 1.
    let mut h = vec![1.0];
    for j in 0..n {
        let mut r = vec![0.0; n];
        r[j] = -1.0; // s_{1+j} = x_j.
        grows.push(r);
        h.push(0.0);
    }
    let prob = ConicProblem {
        c: c.clone(),
        a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b: vec![],
        g: csc(&grows, n + 1, n),
        h,
        cone: ConeSpec {
            l: 0,
            soc: vec![n + 1],
            extra: vec![],
        },
    };
    let opts = ConicOptions {
        max_iter: 3,
        ..ConicOptions::default()
    };
    let res = solve_socp(&prob, &opts);
    assert_eq!(res.status, SolveStatus::MaxIterations, "{res:?}");
    // The reported objective must equal `dot(c, res.x)` of the returned
    // iterate -- finite, and strictly better than the `x = 0` start (0.0),
    // never the `+inf` the buggy blanket arm produced.
    let recomputed: f64 = c.iter().zip(&res.x).map(|(a, b)| a * b).sum();
    assert!(res.objective.is_finite(), "obj={}", res.objective);
    assert_eq!(
        res.objective, recomputed,
        "objective must stay dot(c, x) of the returned iterate"
    );
    assert!(
        res.objective < -1e-6,
        "iterate must have improved past x=0 (obj={}); a spurious +inf/0 \
         would mean the real iterate value was discarded",
        res.objective
    );
}

fn valid_int_lp() -> MisocpProblem {
    let g = csc(&[vec![1.0], vec![-1.0]], 2, 1);
    let base = ConicProblem {
        c: vec![1.0],
        a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
        b: vec![],
        g,
        h: vec![5.0, 0.0],
        cone: ConeSpec {
            l: 2,
            soc: vec![],
            extra: vec![],
        },
    };
    MisocpProblem {
        base,
        integers: vec![0],
        int_lb: vec![0.0],
        int_ub: vec![5.0],
    }
}

#[test]
fn misocp_problem_validate_rejects_int_bound_length_mismatch() {
    // Confirmed repro: `int_lb`/`int_ub` shorter than `integers`
    // previously indexed out of bounds inside `build_relaxation` at the first
    // B&B node. Exact repro: `integers=[0]`, `int_lb=[]`, `int_ub=[]`.
    let mut p = valid_int_lp();
    p.int_lb = vec![];
    p.int_ub = vec![];
    assert!(p.validate().is_err());
    let res = solve_misocp(&p, &ConicOptions::default(), &BbOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "{:?}",
        res.status
    );
}

#[test]
fn misocp_problem_validate_rejects_out_of_range_integer_index() {
    // Confirmed repro: an integer index >= n previously indexed
    // `base.a/g` columns out of bounds inside `build_relaxation`. Exact
    // repro shape: `n=1`, `integers=[2]`.
    let mut p = valid_int_lp();
    p.integers = vec![2];
    assert!(p.validate().is_err());
    let res = solve_misocp(&p, &ConicOptions::default(), &BbOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "{:?}",
        res.status
    );
}

/// The MISOCP branch recomputes the objective from `x` (like the continuous
/// `solve_qcqp` and model-layer paths) rather than reporting the conic
/// relaxation's raw epigraph value `t`: `to_conic` minimizes `t` s.t.
/// `t >= (1/2) x^T P0 x + q0^T x`, and B&B stores the incumbent's conic
/// objective `c^T x_conic = t`. The IPM approaches that epigraph inequality
/// from above and stops a *positive* slack short of tight
/// (`t = f(x) + O(tol·‖R x‖)`), so `res.objective` (= `t`) differs from
/// `(1/2) x^T P0 x + q0^T x` at the returned `x`; the recompute replaces `t`
/// with the exact value from the caller's `P0`/`q0`.
///
/// Construction: `min x0^2 + x1^2 - 4·x1` (`P0 = 2I` PSD, `q0 = [0,-4]`) over
/// integer `x in [0,5]^2`. Continuous optimum `x1 = 2` is integer, so the
/// incumbent is `x ≈ (0,2)`, `f = -4`; it is also the unconstrained minimum of
/// `x1^2 - 4·x1`, so `f` is stationary and the recompute stays within `~1e-12`
/// of `-4` even at loose tolerance. Independent oracle: `x0^2 + x1^2 - 4·x1` by
/// hand (not via `qcqp_true_objective`). At `tol = 1e-6` the epigraph slack is
/// `~tol` (measured `t - f ≈ 5.3e-8`), so `< 1e-12` sits ~4 orders below loose
/// `t` (FAILS) and ~3 above the recompute's `~1e-15` rounding (PASSES) — a
/// wide, non-knife-edge window.
///
/// Sentinel (measured): deleting `res.objective = qcqp_true_objective(qp,
/// &res.x)` in `solve_miqcp` makes this FAIL (`res.objective` = loose `t`).
#[test]
fn miqcp_objective_recomputed_from_x_not_epigraph_bound() {
    let n = 2;
    let p0 = csc(&[vec![2.0, 0.0], vec![0.0, 2.0]], n, n);
    let qp = QcqpProblem {
        n,
        p0: Some(p0),
        q0: vec![0.0, -4.0],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
    };
    // Pin a deliberately loose conic tolerance rather than
    // `ConicOptions::default()`: `x` is fixed to the integer optimum `(0, 2)`
    // so the recompute is the exact `-4` regardless of `tol`, but the *failing*
    // side (the epigraph slack `t - f ~ tol` that appears if the recompute is
    // removed) scales with `tol`. Reading the default would make this sentinel
    // silently lose its teeth if that default were ever tightened below the
    // `1e-12` assertion window; `1e-6` keeps the slack ~6 orders above it.
    let opts = ConicOptions {
        tol: 1e-6,
        ..ConicOptions::default()
    };
    let res = solve_miqcp(
        &qp,
        &[0, 1],
        &[0.0, 0.0],
        &[5.0, 5.0],
        &opts,
        &BbOptions::default(),
    );
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    // Independent hand oracle: (1/2) x^T (2I) x + q0^T x = x0^2 + x1^2 - 4*x1,
    // written out directly rather than through `qcqp_true_objective`.
    let hand = res.x[0] * res.x[0] + res.x[1] * res.x[1] - 4.0 * res.x[1];
    assert!(
        (res.objective - hand).abs() < 1e-12,
        "objective must be the exact literal recompute at x ({hand}), not the \
         epigraph bound t (loose by ~tol); got {} (gap {:.3e})",
        res.objective,
        res.objective - hand
    );
    // Sanity: the incumbent is the expected integer optimum x ≈ (0, 2), f = -4.
    assert!(
        (res.x[0]).abs() < 1e-3 && (res.x[1] - 2.0).abs() < 1e-3,
        "incumbent x = {:?}, want ~(0, 2)",
        res.x
    );
    assert!(
        (res.objective - (-4.0)).abs() < 1e-6,
        "true optimum -4, got {}",
        res.objective
    );
}

/// PR #25 review (P2): `solve_miqcp` must refuse a MIQCP whose conic
/// reformulation is only approximate (`convexity_unproven`). A jitter-band
/// indefinite quadratic constraint `[[-2e-10]]` (`det < 0`, but within the
/// pivot rounding floor so `to_conic` clamps it rather than rejecting) would
/// otherwise be relaxed in branch-and-bound with no flag, so every node's
/// dual bound — hence every prune — is unsound. The fix propagates the flag
/// and returns `NotSupported`, mirroring the SOC-constrained Model path and
/// the continuous route's `is_clean_convex_outcome` gate.
///
/// Sentinel: dropping the `convexity_unproven` refusal in `solve_miqcp` makes
/// this FAIL (the clamped relaxation solves to a spurious `Optimal`).
#[test]
fn miqcp_convexity_unproven_is_refused() {
    let n = 1;
    // Confirm to_conic actually clamps this (the test's premise): a genuine
    // rejection (Err) would exercise a different path.
    let jitter = csc(&[vec![-2e-10]], n, n);
    let probe = QcqpProblem {
        n,
        p0: None,
        q0: vec![-1.0],
        quad: vec![QuadConstraint {
            p: jitter.clone(),
            q: vec![0.0],
            r: -1.0,
        }],
        g_lin: empty_mat(0, n),
        h_lin: vec![],
        a_eq: empty_mat(0, n),
        b_eq: vec![],
    };
    let (_, _, unproven) = to_conic(&probe).expect("jitter-band -2e-10 is clamped, not rejected");
    assert!(
        unproven,
        "test premise: to_conic must report convexity_unproven"
    );

    let res = solve_miqcp(
        &probe,
        &[0],
        &[0.0],
        &[3.0],
        &ConicOptions::default(),
        &BbOptions::default(),
    );
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "an unproven-convexity MIQCP must not be certified solved by B&B, got {res:?}"
    );
}

/// PR #25 review (qcqp.rs, "Validate QCQP vector length before indexing"):
/// `QpProblem::quadratic_constraints` is a public field, so a caller can
/// bypass `set_quadratic_constraints`'s "0 or num_constraints" length
/// invariant by assigning it directly (as the guard test
/// `empty_qcqp_matrices_not_rejected`'s pattern in `qp::tests::qcqp_guard`
/// already does for a *different* purpose). With a non-empty vector shorter
/// than `num_constraints`, both `qcqp_from_qp_problem` and the production
/// `qp_problem_to_conic` used to index `[k]` for every `k < num_constraints`
/// unconditionally and panic; they must instead return `Err`/`NotSupported`.
#[test]
fn qcqp_from_qp_problem_rejects_short_quadratic_constraints_vec() {
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 2;
    let q_obj = CscMatrix::new(n, n);
    let a = csc(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, 2.0));
    let mut src = QpProblem::new(
        q_obj,
        vec![-1.0, 0.0],
        a,
        vec![4.0, 4.0],
        vec![(0.0, 5.0), (0.0, 5.0)],
        vec![ConstraintType::Le, ConstraintType::Le],
    )
    .unwrap();
    // Bypass `set_quadratic_constraints`: 1 entry for 2 constraints.
    src.quadratic_constraints = vec![qc];

    let err = qcqp_from_qp_problem(&src)
        .expect_err("a quadratic_constraints vector shorter than num_constraints must be rejected");
    assert!(
        err.contains("quadratic_constraints"),
        "error should name the offending field: {err}"
    );
}

/// Same scenario through the production bridge (`qp_problem_to_conic`,
/// called by `solve_qp_problem_as_qcqp`) rather than the reference
/// `qcqp_from_qp_problem` pipeline: the review's panic was originally
/// observed reaching all the way through `solve_qp_with`, and this is the
/// path it actually takes.
///
/// (Routing this same short-vector problem through the top-level `solve_qp`
/// dispatcher instead of `solve_qp_problem_as_qcqp` directly rediscovers the
/// identical unchecked `src.quadratic_constraints[k]` index in
/// `qp::qcqp_route::nonconvex_from_qp_problem` -- the nonconvex fallback
/// this convex bridge's `NotSupported` result routes into. That fallback
/// function lives outside `otspot-core/src/conic/` and belongs to a
/// different PR #25 review item on `qcqp_route.rs`; flagged to the lead
/// rather than fixed here to avoid a concurrent-edit conflict with that
/// item's own subagent.)
#[test]
fn qp_problem_to_conic_rejects_short_quadratic_constraints_vec() {
    use crate::conic::qcqp::qp_problem_to_conic;
    use crate::conic::{solve_qp_problem_as_qcqp, ConicOptions};
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 2;
    let q_obj = CscMatrix::new(n, n);
    let a = csc(&[vec![1.0, 0.0], vec![0.0, 1.0]], 2, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, 2.0));
    let mut src = QpProblem::new(
        q_obj,
        vec![-1.0, 0.0],
        a,
        vec![4.0, 4.0],
        vec![(0.0, 5.0), (0.0, 5.0)],
        vec![ConstraintType::Le, ConstraintType::Le],
    )
    .unwrap();
    src.quadratic_constraints = vec![qc];

    let err = qp_problem_to_conic(&src)
        .expect_err("a quadratic_constraints vector shorter than num_constraints must be rejected");
    assert!(
        err.contains("quadratic_constraints"),
        "error should name the offending field: {err}"
    );

    let res = solve_qp_problem_as_qcqp(&src, &ConicOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "expected NotSupported, got {:?}",
        res.status
    );
}

/// PR #25 review (qcqp.rs, "Sign-flip convex quadratic `>=` rows"):
/// `min -x  s.t.  -x^2 >= -1` (i.e. `x^2 <= 1`), `x` otherwise **unbounded**.
///
/// `Q = [[-2]]` is negative-semidefinite, so this `>=` row's superlevel set
/// (`-x^2 >= -1`) is convex -- the sign-flipped matrix `-Q = [[2]]` is PSD.
/// Before the fix, `qcqp_from_qp_problem`/`qp_problem_to_conic` rejected
/// every quadratic `>=` row outright regardless of sign, forcing a fallback
/// to the McCormick global solver -- which itself requires finite variable
/// bounds and therefore *also* rejects this problem (`x` is unbounded here
/// on purpose, to make that fallback fail and isolate the convex bridge).
///
/// Independent oracle: `x^2 <= 1` bounds `x` to `[-1, 1]`; minimizing `-x`
/// over that interval gives `x* = 1`, objective `-1`.
///
/// Sentinel: reverting the `Ge` branch to unconditionally reject any
/// quadratic row (the pre-fix behaviour) makes this FAIL with
/// `NotSupported`.
#[test]
fn qp_problem_to_conic_sign_flips_convex_quadratic_ge_row() {
    use crate::conic::{solve_qp_problem_as_qcqp, ConicOptions};
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 1;
    let q_obj = CscMatrix::new(n, n);
    let a = csc(&[vec![0.0]], 1, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, -2.0)); // Q = [[-2]]: (1/2)x^T Q x = -x^2.
    let mut src = QpProblem::new(
        q_obj,
        vec![-1.0], // minimize -x
        a,
        vec![-1.0], // -x^2 >= -1
        vec![(f64::NEG_INFINITY, f64::INFINITY)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    src.set_quadratic_constraints(vec![qc]).unwrap();

    let res = solve_qp_problem_as_qcqp(&src, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective - (-1.0)).abs() < 1e-5,
        "objective={} want -1",
        res.objective
    );
    assert!((res.x[0] - 1.0).abs() < 1e-5, "x={:?} want [1.0]", res.x);
}

/// Same scenario through the reference `qcqp_from_qp_problem` + `to_conic`
/// pipeline, and directly inspecting the sign-flipped matrix/rhs (not just
/// the solved objective): `(1/2)x^T Q x + a^T x >= b <=> (1/2)x^T(-Q)x +
/// (-a)^T x + b <= 0`, so `P = -Q = [[2]]`, `q = -a = [0]`, `r = b = -1`.
#[test]
fn qcqp_from_qp_problem_sign_flips_convex_quadratic_ge_row() {
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 1;
    let q_obj = CscMatrix::new(n, n);
    let a = csc(&[vec![0.0]], 1, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 0, -2.0));
    let mut src = QpProblem::new(
        q_obj,
        vec![-1.0],
        a,
        vec![-1.0],
        vec![(f64::NEG_INFINITY, f64::INFINITY)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    src.set_quadratic_constraints(vec![qc]).unwrap();

    let qp = qcqp_from_qp_problem(&src).expect("convex Ge row must be accepted, not rejected");
    assert_eq!(qp.quad.len(), 1);
    assert_eq!(
        qp.quad[0].p.to_dense_rows(),
        vec![vec![2.0]],
        "sign-flipped P must be -Q = [[2]]"
    );
    assert_eq!(qp.quad[0].q, vec![0.0]);
    assert_eq!(qp.quad[0].r, -1.0, "r must equal src.b[k]");

    let res = solve_qcqp(&qp, &ConicOptions::default());
    assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
    assert!(
        (res.objective - (-1.0)).abs() < 1e-5,
        "objective={}",
        res.objective
    );
    assert!((res.x[0] - 1.0).abs() < 1e-5, "x={:?}", res.x);
}

/// A genuinely nonconvex quadratic `>=` row (`Q` indefinite, not just
/// negative) must still be rejected by the convex bridge, not accepted via
/// the new sign-flip path: `x0*x1 >= 1` has `Q = [[0,1],[1,0]]`
/// (eigenvalues `+-1`, indefinite), and so does `-Q` -- sign-flipping
/// doesn't launder indefiniteness into PSD-ness. This guards the exact
/// failure mode the fix must avoid (treating nonconvex as convex).
#[test]
fn qp_problem_to_conic_still_rejects_indefinite_quadratic_ge_row() {
    use crate::conic::{solve_qp_problem_as_qcqp, ConicOptions};
    use crate::qp::{QcqpMatrix, QpProblem};
    let n = 2;
    let q_obj = CscMatrix::new(n, n);
    let a = csc(&[vec![0.0, 0.0]], 1, n);
    let mut qc = QcqpMatrix::new(n);
    qc.triplets.push((0, 1, 1.0));
    qc.triplets.push((1, 0, 1.0)); // Q = [[0,1],[1,0]]: (1/2)x^TQx = x0*x1.
    let mut src = QpProblem::new(
        q_obj,
        vec![1.0, 1.0],
        a,
        vec![1.0],
        vec![(0.1, 3.0), (0.1, 3.0)],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    src.set_quadratic_constraints(vec![qc]).unwrap();

    let res = solve_qp_problem_as_qcqp(&src, &ConicOptions::default());
    assert!(
        matches!(res.status, SolveStatus::NotSupported(_)),
        "an indefinite quadratic >= row must still be rejected by the convex \
         bridge, got {:?}",
        res.status
    );
}

/// PR #25 review: `solve_socp` must check the stop condition (deadline /
/// cancel flag) BEFORE paying for Ruiz equilibration and the KKT symbolic
/// factorization inside `ipm::solve`, not only inside the IPM iteration loop
/// after that up-front work has already run.
///
/// A 2M-variable orthant problem makes the up-front cost measurable without
/// relying on IPM iterations (`n == 0` short-circuits `Equilibrator::compute`,
/// so this needs a real, nonzero-`n` problem). Confirmed repro before the fix
/// in `solve_socp`: this measured ~2.4s wall-clock despite the deadline
/// having already expired one second before the call. The threshold below
/// (500ms) leaves a >4x margin over that confirmed-buggy measurement while
/// staying far above the fixed path's expected sub-millisecond cost
/// (`problem.validate()` + `opts.stop_requested()`, both O(n)/O(1), no Ruiz
/// sweep and no KKT ordering).
///
/// Sentinel: reverting the `opts.stop_requested()` check in `solve_socp` (or
/// moving it after `equil::Equilibrator::compute`) makes this FAIL by wall
/// clock (multi-second, not under 500ms).
#[test]
fn solve_socp_checks_deadline_before_equilibration() {
    let n = 2_000_000usize;
    let rows: Vec<usize> = (0..n).collect();
    let cols: Vec<usize> = (0..n).collect();
    let vals: Vec<f64> = vec![-1.0; n];
    let g = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
    let h = vec![1.0; n];
    let c = vec![1.0; n];
    let problem = ConicProblem {
        c,
        a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b: vec![],
        g,
        h,
        cone: ConeSpec {
            l: n,
            soc: vec![],
            extra: vec![],
        },
    };
    // Already expired: one second in the past.
    let opts = ConicOptions {
        deadline: Some(std::time::Instant::now() - std::time::Duration::from_secs(1)),
        ..ConicOptions::default()
    };
    let start = std::time::Instant::now();
    let res = solve_socp(&problem, &opts);
    let elapsed = start.elapsed();
    assert_eq!(res.status, SolveStatus::Timeout, "{res:?}");
    assert_eq!(res.iterations, 0);
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "expired-deadline solve must bail before equilibration/KKT-ordering, \
         took {elapsed:?} (buggy pre-fix baseline: ~2.4s)"
    );
}

/// Same stop condition, driven by `cancel_flag` instead of `deadline` — the
/// two are checked together by `ConicOptions::stop_requested`, and a preset
/// cancel flag must get the same pre-equilibration short-circuit.
///
/// Sentinel: dropping `cancel_flag` from `ConicOptions::stop_requested` (or
/// from `solve_socp`'s check) makes this FAIL by wall clock, same as
/// `solve_socp_checks_deadline_before_equilibration`.
#[test]
fn solve_socp_checks_cancel_flag_before_equilibration() {
    let n = 2_000_000usize;
    let rows: Vec<usize> = (0..n).collect();
    let cols: Vec<usize> = (0..n).collect();
    let vals: Vec<f64> = vec![-1.0; n];
    let g = CscMatrix::from_triplets(&rows, &cols, &vals, n, n).unwrap();
    let h = vec![1.0; n];
    let c = vec![1.0; n];
    let problem = ConicProblem {
        c,
        a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b: vec![],
        g,
        h,
        cone: ConeSpec {
            l: n,
            soc: vec![],
            extra: vec![],
        },
    };
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let opts = ConicOptions {
        cancel_flag: Some(cancel),
        ..ConicOptions::default()
    };
    let start = std::time::Instant::now();
    let res = solve_socp(&problem, &opts);
    let elapsed = start.elapsed();
    assert_eq!(res.status, SolveStatus::Timeout, "{res:?}");
    assert_eq!(res.iterations, 0);
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "preset cancel_flag solve must bail before equilibration/KKT-ordering, \
         took {elapsed:?}"
    );
}

/// P2-3 (review of cc8d0069): pins the invariant several `expect()`s in
/// `qcqp.rs`/`model.rs`/`misocp.rs` lean on but that nothing in the repo
/// tested before this: `solve_socp`'s `x` always comes back at length
/// `problem.n()`, on *every* status, not just `Optimal` -- the trade cc8d0069
/// made (panic on dimension mismatch instead of silently zero-filling) is
/// only sound as long as this holds, and none of the 12 `should_panic`
/// sentinels added in cc8d0069 exercise `solve_socp` itself. These four tests
/// cover the two distinct `ConicResult`-construction sites reachable from
/// `solve_socp`: `mod.rs`'s `invalid_result` (validate failure, and the
/// pre-equilibration `stop_requested()` short-circuit) and `ipm.rs`'s own
/// unified post-loop return (a genuine `Infeasible` certificate, and a
/// genuine mid-loop `Timeout`) -- two tests per site. `ipm::solve`'s *other*
/// `ConicResult` site, its private `failed()` helper, is unreachable from
/// `solve_socp`: `mod.rs` already runs the same validate/`stop_requested()`
/// checks and returns through its own `invalid_result` first, so
/// `ipm::solve`'s own checks always pass by the time it is reached this way.
mod solve_socp_x_length_invariant {
    use super::*;

    #[test]
    fn not_supported_keeps_x_len_eq_n() {
        // `a`'s column count (2) disagrees with `c`'s length (3): `validate()`
        // rejects before any solve, returning through `invalid_result`.
        let n = 3usize;
        let prob = ConicProblem {
            c: vec![1.0; n],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
            b: vec![],
            g: CscMatrix::new(0, n),
            h: vec![],
            cone: ConeSpec {
                l: 0,
                soc: vec![],
                extra: vec![],
            },
        };
        let res = solve_socp(&prob, &ConicOptions::default());
        assert!(
            matches!(res.status, SolveStatus::NotSupported(_)),
            "{res:?}"
        );
        // Independent oracle: the literal `n = 3` the fixture was built with,
        // not `prob.n()` (which is just `c.len()` -- the same accessor
        // `invalid_result` itself uses to size `x`, so comparing against it
        // would not catch a bug shared by both sides).
        assert_eq!(res.x.len(), 3);
    }

    #[test]
    fn infeasible_keeps_x_len_eq_n() {
        // x0 <= -1 and x0 >= 0: infeasible (same construction as
        // `infeasible_lp_detected`), proven by the main loop's Farkas branch.
        let n = 1usize;
        let g = csc(&[vec![1.0], vec![-1.0]], 2, n);
        let prob = ConicProblem {
            c: vec![0.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            b: vec![],
            g,
            h: vec![-1.0, 0.0],
            cone: ConeSpec {
                l: 2,
                soc: vec![],
                extra: vec![],
            },
        };
        let res = solve_socp(&prob, &ConicOptions::default());
        assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
        // Independent oracle: literal `n = 1`, see the comment in
        // `not_supported_keeps_x_len_eq_n` above.
        assert_eq!(res.x.len(), 1);
    }

    #[test]
    fn stop_requested_pre_check_keeps_x_len_eq_n() {
        // Deadline already expired: `solve_socp`'s own pre-equilibration
        // `stop_requested()` gate (mod.rs, ahead of `ipm::solve`) returns
        // through `invalid_result` without ever entering the IPM loop.
        let n = 2usize;
        let g = csc(&[vec![-1.0, 0.0], vec![0.0, -1.0]], 2, n);
        let a = csc(&[vec![0.0, 1.0]], 1, n);
        let prob = ConicProblem {
            c: vec![1.0, 0.0],
            a,
            b: vec![1.0],
            g,
            h: vec![0.0, 0.0],
            cone: ConeSpec {
                l: 0,
                soc: vec![2],
                extra: vec![],
            },
        };
        let opts = ConicOptions {
            deadline: Some(std::time::Instant::now() - std::time::Duration::from_secs(1)),
            ..ConicOptions::default()
        };
        let res = solve_socp(&prob, &opts);
        assert_eq!(res.status, SolveStatus::Timeout, "{res:?}");
        assert_eq!(
            res.iterations, 0,
            "the pre-check path never enters the IPM loop"
        );
        // Independent oracle: literal `n = 2`, see the comment in
        // `not_supported_keeps_x_len_eq_n` above.
        assert_eq!(res.x.len(), 2);
    }

    /// Genuine mid-loop `Timeout`, distinct from the pre-check above: the real
    /// deadline/cancel_flag are both `None`, so `solve_socp`'s own
    /// `stop_requested()` gate lets the solve through into `ipm::solve`'s
    /// loop, which runs at least one real Newton step before
    /// `FORCE_TIMEOUT_AFTER_ITER` trips the loop's own per-iteration check --
    /// proving `x` still comes out at length `n` from that return path
    /// (`ipm.rs`'s final `ConicResult { ..., x, ... }` construction, not
    /// `invalid_result`/`failed`).
    #[test]
    fn mid_loop_timeout_keeps_x_len_eq_n() {
        let n = 2usize;
        let g = csc(&[vec![-1.0, 0.0], vec![0.0, -1.0]], 2, n);
        let a = csc(&[vec![0.0, 1.0]], 1, n);
        let prob = ConicProblem {
            c: vec![1.0, 0.0],
            a,
            b: vec![1.0],
            g,
            h: vec![0.0, 0.0],
            cone: ConeSpec {
                l: 0,
                soc: vec![2],
                extra: vec![],
            },
        };
        let _guard = ipm::ForceTimeoutGuard::new(1);
        let res = solve_socp(&prob, &ConicOptions::default());
        drop(_guard);
        assert_eq!(res.status, SolveStatus::Timeout, "{res:?}");
        assert!(
            res.iterations >= 1,
            "must have run at least one real IPM iteration before timing out: {res:?}"
        );
        // Independent oracle: literal `n = 2`, see the comment in
        // `not_supported_keeps_x_len_eq_n` above.
        assert_eq!(res.x.len(), 2);
    }
}

/// P2-3 (review of 7ccbb7d1, follow-up to cc8d0069's P2-3): pins the length
/// invariant `truncate_conic_solution`'s callers lean on for `solve_misocp`
/// specifically -- weaker than `solve_socp`'s "always `x.len() == n`,
/// whatever the status" above: `solve_misocp`'s `x` is either empty (callers
/// must check `is_empty()` separately -- `model.rs`'s conic-QCQP MISOCP
/// branch does `if r.x.is_empty() { Vec::new() } else {
/// truncate_conic_solution(&r.x, n) }`) or exactly `prob.base.n()` long,
/// never something shorter in between (which would make
/// `truncate_conic_solution`'s slice panic instead of silently truncating).
/// misocp.rs has exactly five `x: vec![]` construction sites: `solve_misocp`'s
/// own validate failure, its no-fully-fixed-integer Unbounded-ray return, and
/// its no-incumbent return (shared by Timeout/MaxIterations/NumericalError/
/// Infeasible); `solve_miqcp`'s `to_conic`-failure and `convexity_unproven`
/// returns. One test per site keeps `x` empty; a final test pins the other
/// half of the invariant, a genuine incumbent's `x.len() == n`.
mod solve_misocp_x_length_invariant {
    use super::*;

    #[test]
    fn own_validate_failure_keeps_x_empty() {
        // `int_lb.len()` (0) != `integers.len()` (1): `solve_misocp`'s own
        // `validate()` gate rejects before any node is visited, returning
        // through misocp.rs's first `x: vec![]` site.
        let base = ConicProblem {
            c: vec![0.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, 1).unwrap(),
            b: vec![],
            g: empty_mat(0, 1),
            h: vec![],
            cone: ConeSpec {
                l: 0,
                soc: vec![],
                extra: vec![],
            },
        };
        let prob = MisocpProblem {
            base,
            integers: vec![0],
            int_lb: vec![],
            int_ub: vec![0.0],
        };
        let res = solve_misocp(&prob, &ConicOptions::default(), &BbOptions::default());
        assert!(
            matches!(res.status, SolveStatus::NotSupported(_)),
            "{res:?}"
        );
        assert!(res.x.is_empty());
    }

    #[test]
    fn unbounded_ray_with_all_integers_already_fixed_keeps_x_empty() {
        // Column 0: `min -x0 s.t. x0 >= 0` (`unbounded_lp_detected`'s proven
        // shape) -- unbounded below. Column 1 is declared integer but its
        // domain is already a single point at the root (`int_lb == int_ub ==
        // 0`, referenced by no row), so `build_relaxation` adds zero rows for
        // it and the root node's own `find(|&k| lb[k] != ub[k])` finds
        // nothing: the verified ray certifies the mixed-integer problem
        // unbounded immediately, through misocp.rs's second `x: vec![]` site,
        // without ever bisecting.
        let n = 2usize;
        let base = ConicProblem {
            c: vec![-1.0, 0.0],
            a: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            b: vec![],
            g: csc(&[vec![-1.0, 0.0]], 1, n),
            h: vec![0.0],
            cone: ConeSpec {
                l: 1,
                soc: vec![],
                extra: vec![],
            },
        };
        let prob = MisocpProblem {
            base,
            integers: vec![1],
            int_lb: vec![0.0],
            int_ub: vec![0.0],
        };
        let res = solve_misocp(&prob, &ConicOptions::default(), &BbOptions::default());
        assert_eq!(res.status, SolveStatus::Unbounded, "{res:?}");
        assert!(res.x.is_empty());
    }

    #[test]
    fn no_incumbent_search_keeps_x_empty() {
        // Every leaf pruned by a Farkas certificate: proven `Infeasible`
        // with no incumbent ever found, through misocp.rs's third
        // `x: vec![]` site (shared by the Timeout/MaxIterations/
        // NumericalError/Infeasible no-incumbent outcomes).
        let res = solve_misocp(
            &infeasible_int_lp(),
            &ConicOptions::default(),
            &BbOptions::default(),
        );
        assert_eq!(res.status, SolveStatus::Infeasible, "{res:?}");
        assert!(res.x.is_empty());
    }

    #[test]
    fn miqcp_to_conic_failure_keeps_x_empty() {
        // `q0.len()` (0) != `n` (1): `to_conic`'s own `validate_dims` rejects
        // before any relaxation is built, through misocp.rs's fourth
        // `x: vec![]` site (`solve_miqcp`'s `to_conic` `Err` branch).
        let qp = QcqpProblem {
            n: 1,
            p0: None,
            q0: vec![],
            quad: vec![],
            g_lin: empty_mat(0, 1),
            h_lin: vec![],
            a_eq: empty_mat(0, 1),
            b_eq: vec![],
        };
        let res = solve_miqcp(
            &qp,
            &[0],
            &[0.0],
            &[1.0],
            &ConicOptions::default(),
            &BbOptions::default(),
        );
        assert!(
            matches!(res.status, SolveStatus::NotSupported(_)),
            "{res:?}"
        );
        assert!(res.x.is_empty());
    }

    #[test]
    fn miqcp_convexity_unproven_keeps_x_empty() {
        // Jitter-band indefinite quadratic (same fixture as
        // `miqcp_convexity_unproven_is_refused`): `to_conic` clamps rather
        // than rejects, so `solve_miqcp`'s own `convexity_unproven` refusal
        // fires, through misocp.rs's fifth `x: vec![]` site.
        let n = 1;
        let jitter = csc(&[vec![-2e-10]], n, n);
        let qp = QcqpProblem {
            n,
            p0: None,
            q0: vec![-1.0],
            quad: vec![QuadConstraint {
                p: jitter,
                q: vec![0.0],
                r: -1.0,
            }],
            g_lin: empty_mat(0, n),
            h_lin: vec![],
            a_eq: empty_mat(0, n),
            b_eq: vec![],
        };
        let res = solve_miqcp(
            &qp,
            &[0],
            &[0.0],
            &[3.0],
            &ConicOptions::default(),
            &BbOptions::default(),
        );
        assert!(
            matches!(res.status, SolveStatus::NotSupported(_)),
            "{res:?}"
        );
        assert!(res.x.is_empty());
    }

    #[test]
    fn genuine_incumbent_keeps_x_len_eq_n() {
        // `half_int_lp`: root fractional, up-child integer incumbent x = 1,
        // fully exhausted search => Optimal with a non-empty x. Independent
        // oracle: compares against the literal `n = 1` the fixture was built
        // with, not `prob.base.n()` (which would just mirror the same
        // accessor `MisocpResult`'s own construction leans on).
        let res = solve_misocp(
            &half_int_lp(),
            &ConicOptions::default(),
            &BbOptions::default(),
        );
        assert_eq!(res.status, SolveStatus::Optimal, "{res:?}");
        assert_eq!(res.x.len(), 1);
    }
}

/// Regression sentinel for the MIQCP branch-and-bound node relaxation. The
/// integer ball `x0^2 + x1^2 <= r2`, `x_i in {0..k}`, minimising `-x0 - 2 x1`,
/// has its optimum on a doubly-active vertex (SOC boundary *and* a box bound),
/// so one B&B node's SOCP relaxation sits at the tol=1e-9 precision floor.
///
/// The Mehrotra starting-point balancing (`ipm::balance_start`) roughly doubles
/// the starting `mu`; on this low-degree, tightly-bounded relaxation node that
/// overshoots and stalls the last iterations one part in `~1e-9` short of `tol`,
/// returning `NumericalError` for the node and hence `SuboptimalSolution` for
/// the whole MIQCP (measured before the fix: `SuboptimalSolution`, obj -7 vs the
/// true -8). Passing `balance = false` for the B&B node solve (the fix) lets the
/// node converge cleanly. Reverting that (`ipm::solve(&relax, opts, true)` in
/// `misocp::solve_misocp`) turns the `r2 = 13` case below back into
/// `SuboptimalSolution`, failing this test. The optimum -8 at `(2, 3)` is an
/// independent oracle (brute-force enumeration below), not the solver.
///
/// This is the default-profile guard for a regression that previously only the
/// `#[ignore]`d `bench_conic_suite` caught.
#[test]
fn miqcp_integer_ball_node_relaxation_reaches_optimal() {
    for &(r2, k) in &[(5.0f64, 3i64), (8.0, 3), (13.0, 4)] {
        let n = 2usize;
        let p = csc(&[vec![2.0, 0.0], vec![0.0, 2.0]], 2, 2);
        let qp = QcqpProblem {
            n,
            p0: None,
            q0: vec![-1.0, -2.0],
            quad: vec![QuadConstraint {
                p,
                q: vec![0.0, 0.0],
                r: -r2,
            }],
            g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            h_lin: vec![],
            a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
            b_eq: vec![],
        };
        // Independent oracle: brute-force the best integer point in the ball.
        let mut best = f64::INFINITY;
        for x0 in 0..=k {
            for x1 in 0..=k {
                if (x0 * x0 + x1 * x1) as f64 <= r2 {
                    best = best.min(-(x0 as f64) - 2.0 * (x1 as f64));
                }
            }
        }
        let res = solve_miqcp(
            &qp,
            &[0, 1],
            &[0.0, 0.0],
            &[k as f64, k as f64],
            &ConicOptions::default(),
            &BbOptions::default(),
        );
        assert_eq!(res.status, SolveStatus::Optimal, "miqcp r2={r2}");
        assert!(
            (res.objective - best).abs() < 1e-3,
            "miqcp r2={r2}: obj {} != brute {best}",
            res.objective
        );
    }
}

/// PR #25 review 27: the conic/QCQP path capped IPM iterations at the conic
/// default (`100`) with no user override, while the QP path runs bounded
/// only by the wall-clock deadline (`IpmOptions::max_iter` defaults to
/// `usize::MAX`). A conic solve legitimately needing more than 100
/// iterations -- here, throttled via `step_frac` far below its `0.99`
/// default, a real (if conservative) user setting, not a contrived edge
/// case -- was silently truncated to `MaxIterations` where an identical QP
/// would have kept going.
#[test]
fn conic_default_max_iter_no_longer_caps_a_slow_but_convergent_solve() {
    // min -x0 - x1 s.t. x0^2 + x1^2 <= 1. Optimum at (1/sqrt2, 1/sqrt2), obj = -sqrt2
    // (same closed-form problem as `convex_qcqp_ball_constraint`).
    let p = csc(&[vec![2.0, 0.0], vec![0.0, 2.0]], 2, 2);
    let qp = QcqpProblem {
        n: 2,
        p0: None,
        q0: vec![-1.0, -1.0],
        quad: vec![QuadConstraint {
            p,
            q: vec![0.0, 0.0],
            r: -1.0,
        }],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap(),
        b_eq: vec![],
    };

    // First, prove this solve genuinely needs more than 100 iterations at
    // this `step_frac`: explicitly capped at the old default, it must NOT
    // reach `Optimal`.
    let capped = ConicOptions {
        step_frac: 0.1,
        max_iter: 100,
        ..ConicOptions::default()
    };
    let res_capped = solve_qcqp(&qp, &capped);
    assert_eq!(
        res_capped.status,
        SolveStatus::MaxIterations,
        "{res_capped:?}"
    );
    assert_eq!(res_capped.iterations, 100);

    // Today's actual default (no `max_iter` override at all) must not
    // inherit that 100-iteration cap: it should converge instead.
    let today = ConicOptions {
        step_frac: 0.1,
        ..ConicOptions::default()
    };
    let res_today = solve_qcqp(&qp, &today);
    assert_eq!(res_today.status, SolveStatus::Optimal, "{res_today:?}");
    assert!(
        res_today.iterations > 100,
        "expected >100 iterations at step_frac=0.1, got {}",
        res_today.iterations
    );
    let want = -(2.0_f64).sqrt();
    assert!(
        (res_today.objective - want).abs() < 1e-6,
        "obj={}",
        res_today.objective
    );
}

/// PR #25 review INLINE-N: `solve_qcqp` called `to_conic` (sparse Cholesky +
/// cone build) unconditionally before checking `opts.stop_requested()`; the
/// `stop_requested` guard only protected `solve_socp`'s equilibration/IPM
/// afterward. An already-expired deadline must return `Timeout` promptly,
/// without paying for that up-front work -- proven here by timing an
/// unguarded `to_conic` call against the guarded `solve_qcqp` call on the
/// same (dense, `to_conic`-costly) problem.
#[test]
fn solve_qcqp_with_expired_deadline_skips_to_conic_cost() {
    let n = 400usize;
    let mut rng = Lcg(12345);
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = rng.next_f(-1.0, 1.0);
        }
    }
    // P = A^T A + n*I: dense, symmetric, positive definite -- `to_conic`'s
    // sparse Cholesky sees full fill-in, giving it real (tens-of-ms) cost.
    let mut rows = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a[k][i] * a[k][j];
            }
            rows[i][j] = s;
        }
        rows[i][i] += n as f64;
    }
    let p = csc(&rows, n, n);
    let qp = QcqpProblem {
        n,
        p0: Some(p),
        q0: vec![0.0; n],
        quad: vec![],
        g_lin: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        h_lin: vec![],
        a_eq: CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap(),
        b_eq: vec![],
    };

    let t_unguarded = std::time::Instant::now();
    let _ = to_conic(&qp);
    let unguarded = t_unguarded.elapsed();

    let opts = ConicOptions {
        deadline: Some(std::time::Instant::now() - std::time::Duration::from_secs(1)),
        ..ConicOptions::default()
    };
    let t_guarded = std::time::Instant::now();
    let res = solve_qcqp(&qp, &opts);
    let guarded = t_guarded.elapsed();

    assert_eq!(res.status, SolveStatus::Timeout, "{:?}", res.status);
    assert_eq!(res.iterations, 0);
    assert!(res.x.iter().all(|&v| v == 0.0));
    // `false`: `convexity_unproven` flags a Cholesky pivot clamp, which
    // cannot have happened when `to_conic` never ran.
    assert!(!res.convexity_unproven);
    assert!(
        guarded < unguarded / 4,
        "guarded solve ({guarded:?}) should skip to_conic's cost ({unguarded:?} unguarded), \
         not pay for it and then hit the stop check inside `solve_socp`"
    );
}

/// Same INLINE-N pattern applied to `solve_qp_problem_as_qcqp` (the sibling
/// entry point `qp::qcqp_route::solve_qcqp_via_conic`'s convex-bridge attempt
/// calls into): it ran `qp_problem_to_conic` -- the same sparse-Cholesky
/// cost, here for the quadratic *objective*'s epigraph reformulation --
/// unconditionally before checking `opts.stop_requested()`.
#[test]
fn solve_qp_problem_as_qcqp_with_expired_deadline_skips_conic_build_cost() {
    use crate::qp::QpProblem;

    let n = 400usize;
    let mut rng = Lcg(54321);
    let mut a_rand = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a_rand[i][j] = rng.next_f(-1.0, 1.0);
        }
    }
    // Dense PSD quadratic objective Q = A^T A + n*I, no quadratic constraints:
    // `qp_problem_to_conic` still epigraph-reformulates it via sparse
    // Cholesky (`has_quad_obj` in `qp_problem_to_conic`), so this is costly
    // the same way a dense `p0` is for `to_conic`.
    let mut rows = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a_rand[k][i] * a_rand[k][j];
            }
            rows[i][j] = s;
        }
        rows[i][i] += n as f64;
    }
    let q_obj = csc(&rows, n, n);
    let c = vec![0.0; n];
    let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
    let b = vec![];
    let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n];
    let src = QpProblem::new(q_obj, c, a, b, bounds, vec![]).unwrap();

    let t_unguarded = std::time::Instant::now();
    let _ = crate::conic::qcqp::qp_problem_to_conic(&src);
    let unguarded = t_unguarded.elapsed();

    let opts = ConicOptions {
        deadline: Some(std::time::Instant::now() - std::time::Duration::from_secs(1)),
        ..ConicOptions::default()
    };
    let t_guarded = std::time::Instant::now();
    let res = solve_qp_problem_as_qcqp(&src, &opts);
    let guarded = t_guarded.elapsed();

    assert_eq!(res.status, SolveStatus::Timeout, "{:?}", res.status);
    assert_eq!(res.iterations, 0);
    // See `solve_qcqp_with_expired_deadline_skips_to_conic_cost`.
    assert!(!res.convexity_unproven);
    assert!(
        guarded < unguarded / 4,
        "guarded solve ({guarded:?}) should skip qp_problem_to_conic's cost \
         ({unguarded:?} unguarded)"
    );
}

/// Sentinel (#153 §4-1): the SOC first-exit step of `max_step` must depend
/// only on the ray `(w, dw)` — invariant under rescaling both arguments by
/// any representable power of two and under the block dimension. For
/// `w=(2^k,0)`, `dw=(0,2*2^k)` the membership quadratic is
/// `f(t) = 2^{2k}(1-4t^2)`, so the first exit is exactly `0.5` for every `k`
/// and every `d >= 2`. The unnormalized coefficients `~2^{2k}` overflow at
/// `k=300` (NaN discriminant -> silently unconstrained) and fall through the
/// absolute-eps linear branch at `k=-300` (root lost -> unconstrained).
#[test]
fn max_step_soc_root_is_scale_and_dimension_invariant() {
    for k in [-300, 0, 300] {
        for d in [2usize, 400] {
            let blk = cone::Blocks::new(&ConeSpec {
                l: 0,
                soc: vec![d],
                extra: vec![],
            });
            let mut w = vec![0.0; d];
            let mut dw = vec![0.0; d];
            w[0] = 2f64.powi(k);
            dw[1] = 2.0 * 2f64.powi(k);
            assert_eq!(
                cone::max_step(&blk, &w, &dw, 1e16),
                0.5,
                "k={k} d={d}: first exit of (2^{k},0)+t(0,2*2^{k}) is 0.5"
            );
        }
    }
}

/// Sentinel (#153 §4-1): boundary semantics of `max_step` — on/outside the
/// cone the answer is exact (0 or the escape root), the exactly
/// quadratic-degenerate case keeps its linear root without any eps floor,
/// and non-finite directions fail closed instead of returning `cap`.
#[test]
fn max_step_on_or_outside_soc_boundary_is_exact() {
    let blk = cone::Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![2],
        extra: vec![],
    });
    // On the boundary, decreasing: f(t) = -4t - 4t^2 -> first exit 0.
    assert_eq!(cone::max_step(&blk, &[1.0, 1.0], &[0.0, 2.0], 1e16), 0.0);
    // On the boundary, escaping back in: f(t) = 4t - 4t^2 -> first exit 1.
    assert_eq!(cone::max_step(&blk, &[1.0, 1.0], &[0.0, -2.0], 1e16), 1.0);
    // Outside the cone with a zero direction: c = -3 -> already exited.
    assert_eq!(cone::max_step(&blk, &[1.0, 2.0], &[0.0, 0.0], 1e16), 0.0);
    // Exactly quadratic-degenerate (a = 0): f(t) = 3 - 4t -> 0.75.
    assert_eq!(cone::max_step(&blk, &[2.0, 1.0], &[-2.0, -2.0], 1e16), 0.75);
    // A non-finite direction must fail closed, never silently unconstrained.
    assert_eq!(
        cone::max_step(&blk, &[1.0, 0.0], &[0.0, f64::NAN], 1e16),
        0.0
    );
}

/// Sentinel (#153 §4-3): `jdet` must honor the compensated-Dot2 contract in
/// the ulp band — for blocks whose components share one binary exponent the
/// exact value of `v0^2 - v1^2 - ... - vd^2` is an integer multiple of
/// `2^{-104}`, and `jdet` must return it (correctly rounded) even when the
/// cancellation leaves `|jdet| ~ 2^{-52}` of `v0^2`. Naive accumulation has
/// absolute error `~2^{-52}` here — the same size as the true value, so it
/// loses (and can flip) the sign; the construction below (tail squared sum
/// truncated to just under a square) sits exactly in that band. The oracle
/// is pure integer arithmetic, independent of the kernel under test.
#[test]
fn jdet_compensated_matches_exact_integer_oracle_in_ulp_band() {
    fn isqrt(s: i128) -> i128 {
        if s <= 0 {
            return 0;
        }
        let mut x = (s as f64).sqrt() as i128 + 2;
        while x * x > s {
            x -= 1;
        }
        x
    }
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 15) as i128 % (1i128 << 49) + (1i128 << 52)
    };
    let mut naive_wrong = 0usize;
    for trial in 0..200 {
        let (m1, m2) = (next(), next());
        let s = m1 * m1 + m2 * m2;
        let mut m0 = isqrt(s);
        if m0 * m0 == s {
            m0 -= 1;
        }
        // All mantissas in [2^52, 2^53): shared exponent 2^-52.
        assert!((1i128 << 52..1i128 << 53).contains(&m0), "trial {trial}");
        let v: Vec<f64> = [m0, m1, m2]
            .iter()
            .map(|&m| m as f64 * 2f64.powi(-52))
            .collect();
        let j_int = m0 * m0 - m1 * m1 - m2 * m2;
        let exact = j_int as f64 * 2f64.powi(-104);
        assert_eq!(
            cone::jdet(&v),
            exact,
            "trial {trial}: jdet must equal the exact value {exact} (j_int={j_int})"
        );
        let naive = v[0] * v[0] - (v[1] * v[1] + v[2] * v[2]);
        if naive != exact {
            naive_wrong += 1;
        }
    }
    assert!(
        naive_wrong > 20,
        "the ulp-band construction must actually discriminate: {naive_wrong}/200"
    );
}

/// Sentinel (#153 §4-3): the documented out-of-contract behaviour of
/// `jdet`/`lorentz_dot` — non-finite components and products that overflow
/// f64 are outside the compensated-error guarantee; the kernel must then
/// propagate non-finite (inf or NaN) and never recover a plausible finite
/// value that downstream code would trust.
#[test]
fn jdet_propagates_non_finite_inputs() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!cone::jdet(&[1.0, bad, 1.0]).is_finite());
        assert!(!cone::jdet(&[bad, 1.0, 1.0]).is_finite());
    }
    // Products beyond the representable range: exact value may be perfectly
    // small (a cancelled square difference), but the kernel must refuse
    // loudly (non-finite), not silently return the cancelled finite value.
    let big = 1e200;
    assert!(!cone::jdet(&[big, big, 0.0]).is_finite());
    assert!(!cone::jdet(&[big, big, big]).is_finite());
}

/// Sentinel (#153 §4-2): `nt_scaling` must stay exact-range safe — every
/// expected output (`w_i = sqrt(s_i/z_i)`, `eta = (jdet s / jdet z)^{1/4}`,
/// the normalised `wbar`) is representable in f64 for the pair constructions
/// below, yet the naive forms overflow their *intermediates* (`s/z` at
/// 2^1200, `jdet` at 2^1200, `(ss/zz)` at 2^1600) and return inf / wrong
/// `wbar`. Expectations are exact dyadic values (independent derivation:
/// for axis points `s = (a, 0)`, `z = (c, 0)` all normalisations collapse to
/// `sbar = zbar = (1, 0)`, `gamma = 1`, `wbar = (1, 0)`, `eta = (a^2/c^2)^{1/4}`).
#[test]
fn nt_scaling_extreme_scale_pairs_are_exact_range_safe() {
    use super::cone::{self, Blocks};

    let blk = Blocks::new(&ConeSpec {
        l: 1,
        soc: vec![2],
        extra: vec![],
    });
    let p = |k: i32| 2f64.powi(k);

    // Orthant pair 2^300 / 2^-300 (true w = 2^300; naive ratio 2^600 under
    // the sqrt is inf) and SOC pair 2^400 / 2^-400 (true eta = 2^400;
    // intermediate ratio 2^1600 is inf).
    let s = vec![p(300), p(400), 0.0];
    let z = vec![p(-300), p(-400), 0.0];
    let sc = cone::nt_scaling(&blk, &s, &z);
    let wz = sc.apply_w(&blk, &z);
    let winv_s = sc.apply_winv(&blk, &s);
    for i in 0..blk.dim() {
        assert!(wz[i].is_finite(), "W z non-finite at {i}");
        let tol = 1e-12 * wz[i].abs().max(winv_s[i].abs()).max(1.0);
        assert!(
            (wz[i] - winv_s[i]).abs() <= tol,
            "W z != Winv s at {i}: {} vs {}",
            wz[i],
            winv_s[i]
        );
    }

    // Per-block exact expectations (l=1 dummy orthant + one SOC): for axis
    // pairs `W z = Winv s = lambda = (sqrt(a c), 0)` exactly.
    let axis_cases: [(i32, i32); 4] = [
        (400, -400), // jdet ratio 2^1600 overflows, eta 2^400 is representable
        (600, 0),    // jdet(s) = 2^1200 overflows, sbar naively collapses to 0
        (0, -600),   // jdet(z) = 2^-1200 underflows, eta naive = inf
        (401, 0),    // half-odd exponent restoration (2^200 * sqrt 2)
    ];
    for (ls, lz) in axis_cases {
        let sv = vec![1.0, p(ls), 0.0];
        let zv = vec![1.0, p(lz), 0.0];
        let sc = cone::nt_scaling(&blk, &sv, &zv);
        let wl = sc.apply_w(&blk, &zv);
        let wi = sc.apply_winv(&blk, &sv);
        // lambda = W z = Winv s has leading component sqrt(a * c) = 2^((ls+lz)/2).
        let m = ls + lz;
        let lam = if m % 2 == 0 {
            p(m / 2)
        } else {
            p((m - 1) / 2) * std::f64::consts::SQRT_2
        };
        for (v, tag) in [(&wl, "W z"), (&wi, "Winv s")] {
            let rel = 1e-14 * lam;
            assert!(
                (v[1] - lam).abs() <= rel,
                "case {ls}/{lz}: {tag} leading {} != exact lambda {lam}",
                v[1]
            );
            assert_eq!(v[2], 0.0, "case {ls}/{lz}: {tag} tail");
        }
    }
}

/// Sentinel (#153 §4-4): the NT `gamma` dot of a strictly interior mirror
/// pair `s = (1, c1, c2)`, `z = (1, -c1, -c2)` is *mathematically*
/// `dot = (1 - c1^2 - c2^2) / jdet = 1` (hence `gamma = 1` and
/// `wbar = s / sqrt(jdet(s))` exactly), yet the pair below sits so deep in
/// the boundary layer (`jdet ~ 2^-55`) that the normalised products are of
/// size `~2^55` and plain accumulation returns `dot = -3.5625` — a negative
/// `1 + dot`, NaN `gamma`, and a NaN `W z` poisoning the whole iterate.
/// Dot2 compensation keeps the error value-relative, restoring the exact
/// oracle. (Breaker pair found by random search over the f64 grid; oracle
/// derived by hand for mirror pairs, independent of the implementation.)
#[test]
fn nt_scaling_near_boundary_dot_is_compensated() {
    use super::cone::{self, Blocks};
    let blk = Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![3],
        extra: vec![],
    });
    let s = vec![
        1.0,
        -f64::from_bits((0x3FE << 52) | 0x0FDFFFAD467AAD), // -0x1.fdfffad467aadp-1
        f64::from_bits((0x3FB << 52) | 0x69B12B30EA748),   // 0x1.69b12b30ea748p-4
    ];
    let z = vec![1.0, -s[1], -s[2]];
    assert!(cone::jdet(&s) > 0.0, "pair must be strictly interior");
    let ssr = cone::jdet(&s).sqrt();

    let sc = cone::nt_scaling(&blk, &s, &z);
    let wz = sc.apply_w(&blk, &z);
    let wiv_s = sc.apply_winv(&blk, &s);
    for i in 0..3 {
        assert!(wz[i].is_finite(), "W z non-finite at {i}: {}", wz[i]);
        let tol = 1e-9 * wz[i].abs().max(wiv_s[i].abs());
        assert!(
            (wz[i] - wiv_s[i]).abs() <= tol,
            "NT identity W z == Winv s broken at {i}"
        );
    }

    // Exact oracle (mirror pair => eta = 1, gamma = 1, wbar = s / ssr):
    // apply the closed-form `What(wbar) z` to the *oracle* wbar.
    let w: Vec<f64> = s.iter().map(|v| v / ssr).collect();
    let dotw = w[1] * z[1] + w[2] * z[2];
    let corr = dotw / (1.0 + w[0]);
    let mut lam_e = [0.0; 3];
    lam_e[0] = w[0] * z[0] + dotw;
    for k in 1..3 {
        lam_e[k] = w[k] * z[0] + z[k] + w[k] * corr;
    }
    for k in 0..3 {
        let tol = 1e-9 * lam_e[k].abs().max(1e-30);
        assert!(
            (wz[k] - lam_e[k]).abs() <= tol,
            "w z != oracle What(s/sqrt(jdet s)) z at {k}: {} vs {}",
            wz[k],
            lam_e[k]
        );
    }
}

/// Sentinel (#153 §4-4): `jdiv` must stay exact-range safe. A block at
/// `2^400` scale has `jdet = 2^800 * 0.75` (overflowed as `inf`), and the
/// naive quotient collapses to `0` although every component of
/// `u = lambda^{-1} o v` is representable. Expectations are hand-derived
/// from the closed form `u0 = (l0 v0 - l1 v1)/rho`, `u1 = (v1 - u0 l1)/l0`
/// evaluated with the exponent arithmetic kept explicit (never forming
/// `2^800`), plus the exact axis case `lambda = (2^600, 0)` where `u =
/// v * 2^-600` exactly.
#[test]
fn jdiv_extreme_scale_blocks_are_scale_safe() {
    use super::cone::{self, Blocks};
    let blk = Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![3],
        extra: vec![],
    });
    let a = 2f64.powi(400);
    let lam = vec![a, 0.5 * a, 0.0];
    let v = vec![2f64.powi(-300), 2f64.powi(-300), 0.0];
    let u = cone::jdiv(&blk, &lam, &v);
    // u0 = (a*2^-300 - 0.5a*2^-300) / (0.75 * a^2) = 2^-701 / 0.75
    let u0e = 2f64.powi(-701) / 0.75;
    // u1 = (2^-300 - u0 * 0.5a) / a (all intermediates representable)
    let u1e = (2f64.powi(-300) - u0e * (0.5 * a)) / a;
    assert!(u0e.is_finite() && u1e.is_finite());
    for (got, exp, tag) in [(u[0], u0e, "u0"), (u[1], u1e, "u1"), (u[2], 0.0, "u2")] {
        assert!(got.is_finite(), "jdiv {tag} non-finite: {got}");
        let tol = 1e-12 * exp.abs().max(2f64.powi(-800));
        assert!(
            (got - exp).abs() <= tol,
            "jdiv {tag} = {got}, hand-derived oracle {exp}"
        );
    }

    // Exact axis case: lambda = (2^600, 0, 0) => u = v * 2^-600 componentwise.
    let lam2 = vec![2f64.powi(600), 0.0, 0.0];
    let v2 = vec![1.0, 3.0, -1.0];
    let u2 = cone::jdiv(&blk, &lam2, &v2);
    let q = 2f64.powi(-600);
    for k in 0..3 {
        assert!(
            (u2[k] - v2[k] * q).abs() <= 1e-15 * (v2[k] * q).abs(),
            "axis jdiv: {} vs {}",
            u2[k],
            v2[k] * q
        );
    }

    // Out of contract: non-finite lambda propagates, never a plausible value.
    let u3 = cone::jdiv(&blk, &[f64::INFINITY, 0.0, 0.0], &[1.0, 0.0, 0.0]);
    assert!(!u3[0].is_finite(), "inf lambda must not resolve finite");
}

/// Sentinel (#153 §4-4): the border coupling entry is `eta * sqrt(2) *
/// wbar[k]`; with `eta = 2^1023 * sqrt(2)` (pair `s = (MAX, 0..)` against
/// `z = (2^-1024, 0..)`, exponent difference 2047) the leading product
/// `eta * sqrt(2)` overflows to `inf`, so the naive order returns `inf *
/// wbar[k]` = NaN for every `wbar[k] = 0` although the true entry is
/// exactly `0`. Applying `sqrt(2)` last bounds every intermediate by the
/// entry itself.
#[test]
fn border_values_sqrt2_factor_applied_last() {
    use super::cone::{self, Blocks};
    let d = 256usize; // dense-node dimension; border is always-on either way
    let blk = Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![d],
        extra: vec![],
    });
    let mut s = vec![0.0; d];
    let mut z = vec![0.0; d];
    s[0] = f64::MAX; // frexp exponent 1024
    z[0] = 2f64.powi(-1024); // subnormal, frexp exponent -1023 => eta = 2^1023*sqrt2
    let sc = cone::nt_scaling(&blk, &s, &z);
    let bv = sc.border_values(&blk);
    assert_eq!(bv.len(), 2 * d + 1, "Diag d + CouplingU d + one CouplingV");
    for k in 1..d {
        assert_eq!(
            bv[d + k],
            0.0,
            "coupling entry k={k} is eta*sqrt2*0, must be exactly 0 (got {})",
            bv[d + k]
        );
    }
}

/// Contract test (#153 §4-5): an *expired* deadline at `build_kkt_caches`
/// time may only downgrade the ordering (AMD -> identity pinned layout),
/// never the numerics: the factorization still passes the health probe and
/// the affine direction matches the independent dense-Schur oracle. Pairs
/// with `test_amd_expired_deadline_identity_fallback` (otspot-num, asserts
/// the identity return itself) and `kkt_deadline_failure_is_timeout`
/// (deadline expiry in the solve loop surfaces as `Timeout`).
#[test]
fn expired_deadline_orders_identity_and_stays_healthy() {
    use super::cone::{self, Blocks};
    use super::kkt;
    use std::time::{Duration, Instant};

    let n = 6usize;
    let l = 2usize;
    let soc_dims = [2usize, 2];
    let m = l + soc_dims.iter().sum::<usize>();
    let p = 1usize;
    let idx: Vec<usize> = (0..n).collect();
    let g = CscMatrix::from_triplets(&idx, &idx, &vec![-1.0; n], m, n).unwrap();
    let mut a_row = vec![0.0; n];
    a_row[0] = 1.0;
    a_row[n - 1] = 1.0;
    let a = csc(&[a_row], p, n);

    let mut rng = Lcg(7);
    let x: Vec<f64> = (0..n).map(|_| rng.next_f(-0.5, 0.5)).collect();
    let y: Vec<f64> = (0..p).map(|_| rng.next_f(-0.5, 0.5)).collect();
    let mut s = vec![0.0; m];
    let mut z = vec![0.0; m];
    for si in s.iter_mut().take(l) {
        *si = rng.next_f(0.3, 2.0);
    }
    for zi in z.iter_mut().take(l) {
        *zi = rng.next_f(0.3, 2.0);
    }
    let mut off = l;
    for &d in &soc_dims {
        let sb = random_interior_soc_point(&mut rng, d);
        let zb = random_interior_soc_point(&mut rng, d);
        s[off..off + d].copy_from_slice(&sb);
        z[off..off + d].copy_from_slice(&zb);
        off += d;
    }

    let blk = Blocks::new(&ConeSpec {
        l,
        soc: soc_dims.to_vec(),
        extra: vec![],
    });
    let expired = Some(Instant::now() - Duration::from_secs(1));
    let mut caches = kkt::build_kkt_caches(&a, &g, &blk, n, p, expired);

    let sc = cone::nt_scaling(&blk, &s, &z);
    let lambda = sc.apply_winv(&blk, &s);
    let aty = kkt::spmtv(&a, &y);
    let gtz = kkt::spmtv(&g, &z);
    let rx: Vec<f64> = (0..n).map(|i| aty[i] + gtz[i]).collect();
    let ry = kkt::spmv(&a, &x);
    let gx = kkt::spmv(&g, &x);
    let rz: Vec<f64> = (0..m).map(|i| gx[i] + s[i]).collect();
    let rc: Vec<f64> = lambda.iter().map(|v| -v).collect();

    let probe = kkt::build_rhs(&sc, &blk, n, p, m, &rx, &ry, &rz, &rc);
    let cfg = otspot_num::linalg::kkt_solver::KktConfig::default();
    let factor = kkt::factorize_with_retry(&mut caches, &sc, &blk, &probe, None, &cfg)
        .expect("identity ordering from an expired deadline must stay factorizable/healthy");
    let (dx, dy, dz, ds) =
        kkt::solve_dir(&factor, &g, &sc, &blk, n, p, m, &rx, &ry, &rz, &rc, None)
            .expect("identity-ordered KKT solve failed");
    let (dx_o, dy_o, dz_o, ds_o) =
        oracle_solve_dir_dense_schur(&a, &g, &sc, &blk, &rx, &ry, &rz, &rc);
    assert_dir_close(
        "expired_deadline",
        "affine",
        &dx,
        &dx_o,
        &dy,
        &dy_o,
        &dz,
        &dz_o,
        &ds,
        &ds_o,
    );
}

/// Interior SOC point `scale * (cosh a, sinh a * e)` (`jdet = scale^2` up to
/// rounding) for a unit direction `e`.
fn soc_point_near_boundary(scale: f64, a: f64, e: &[f64]) -> Vec<f64> {
    let mut v = vec![scale * a.cosh()];
    v.extend(e.iter().map(|ei| scale * a.sinh() * ei));
    v
}

/// Issue 153 sentinel: Newton direction accuracy for a small SOC whose NT
/// point `wbar` is far into the boundary regime (`wbar0 = cosh(10..14)`).
///
/// The dense `W^2 = eta^2 (2 wbar wbar^T - J)` block of a small cone has
/// smallest eigenvalue `~eta^2 / (4 wbar0^2)`, below the `eps * 2 wbar0^2
/// eta^2` rounding error of its entries, so the factored matrix is not the
/// intended one and the direction violates the scaled-complementarity row
/// `W^{-1} ds + W dz = rc`. The oracle applies the `O(d)` operators
/// `apply_w`/`apply_winv` (independent of how `W^2` is stored in the KKT) to
/// the returned direction, with `ds` from `solve_dir` (the primal form on SOC
/// rows), so the residual vanishes iff the KKT `dz` row was solved accurately.
#[test]
fn conic_kkt_direction_accurate_for_soc_near_boundary() {
    use super::cone::{self, Blocks};
    use super::kkt;
    use otspot_num::linalg::kkt_solver::KktConfig;

    /// Relative scaled-complementarity residual budget. Even an exact-order
    /// border solve is conditioning-limited at `wbar0 ~ 6e5` (measured
    /// `6e-3` at `a = 14`); the dense `W^2` block measured `9` there.
    const RESIDUAL_BUDGET: f64 = 5e-2;
    let d = 8usize;
    // Only the first `n` cone rows couple to `dx`; the other `d - n` rows of
    // `dz` are determined by `W^2` alone, which is where an inexact `W^2`
    // shows up undamped by the `G dx` terms.
    let n = 2usize;
    let mut rng = Lcg(153);
    for (case, a_s, a_z) in [
        ("boundary_10", 10.0, 10.0),
        ("boundary_12", 12.0, 12.0),
        ("boundary_14", 14.0, 14.0),
    ] {
        let e: Vec<f64> = {
            let raw: Vec<f64> = (0..d - 1).map(|_| rng.next_f(-1.0, 1.0)).collect();
            let nrm = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
            raw.iter().map(|v| v / nrm).collect()
        };
        // z along -e so that `s + J z` aligns: wbar0 = cosh((a_s + a_z) / 2).
        let s = soc_point_near_boundary(1.0, a_s, &e);
        let neg_e: Vec<f64> = e.iter().map(|v| -v).collect();
        let z = soc_point_near_boundary(1.0, a_z, &neg_e);

        let cone = ConeSpec {
            l: 0,
            soc: vec![d],
            extra: vec![],
        };
        let blk = Blocks::new(&cone);
        let sc = cone::nt_scaling(&blk, &s, &z);
        let lambda = sc.apply_winv(&blk, &s);

        let rows: Vec<Vec<f64>> = (0..d)
            .map(|i| (0..n).map(|j| if i == j { -1.0 } else { 0.0 }).collect())
            .collect();
        let g = csc(&rows, d, n);
        let a = csc(&[vec![1.0; n]], 1, n);
        let rx: Vec<f64> = (0..n).map(|_| rng.next_f(-1.0, 1.0)).collect();
        let ry = vec![rng.next_f(-1.0, 1.0)];
        let rz: Vec<f64> = (0..d).map(|_| rng.next_f(-1.0, 1.0)).collect();
        let rc: Vec<f64> = lambda.iter().map(|v| -v).collect();

        let mut caches = kkt::build_kkt_caches(&a, &g, &blk, n, 1, None);
        let probe = kkt::build_rhs(&sc, &blk, n, 1, d, &rx, &ry, &rz, &rc);
        let factor =
            kkt::factorize_with_retry(&mut caches, &sc, &blk, &probe, None, &KktConfig::default())
                .unwrap_or_else(|| panic!("{case}: factorize failed"));
        let (dx, _dy, dz, ds) =
            kkt::solve_dir(&factor, &g, &sc, &blk, n, 1, d, &rx, &ry, &rz, &rc, None)
                .unwrap_or_else(|e| panic!("{case}: solve failed: {e:?}"));
        assert!(
            dx.iter().chain(&dz).all(|v| v.is_finite()),
            "{case}: non-finite"
        );

        let w_dz = sc.apply_w(&blk, &dz);
        let winv_ds = sc.apply_winv(&blk, &ds);
        let resid: f64 = (0..d)
            .map(|i| (winv_ds[i] + w_dz[i] - rc[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let scale: f64 = rc.iter().chain(&w_dz).map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            resid <= RESIDUAL_BUDGET * scale.max(1.0),
            "{case}: scaled-complementarity residual {resid:e} (scale {scale:e})"
        );
    }
}

/// Issue 153 sentinel: `jdet` must be evaluated without catastrophic
/// cancellation. Both SOC points are strictly interior in exact arithmetic
/// (exact `v0^2 - |v1|^2` of the binary64 entries via rationals:
/// `3.8178230130651857e-16` and `7.600432646980629e-17`, from the
/// `qcqp_ball_s2_b1000` / `s3_b100000` iterates):
/// - `b1000_it23_blk4`: the naive evaluation gives exactly `0`, so the NT
///   normalisation `s / sqrt(jdet)` becomes inf/NaN -- caught by the finiteness
///   assert.
/// - `s3_b100000_it23_blk656`: the naive value is `+1.776e-15` (positive, NT
///   finite) but 23x too large; this case is caught only by the accuracy assert
///   on `jdet(s)`.
#[test]
fn nt_scaling_finite_for_interior_soc_with_cancelling_jdet() {
    use super::cone::{self, Blocks};

    #[rustfmt::skip]
    let cases: [(&str, [u64; 27], [u64; 27], f64); 2] = [
        ("b1000_it23_blk4", [
            0x400b7352dab3fc60, 0x4009349f823b00ea, 0xbfe2b6a26e49b776, 0xbfb977afe854ca47, 0xbfac2e53d3e5128a, 0xbfc0730f70a0b519, 0x3fc412d76fa5b49c, 0x3fc0070e2f9bfa8b, 0x3fbdbe289b9078a2, 0x3fcd8e444273f686, 0xbfbe14c99fdcc577, 0x3fdf8958841b4667, 0x3f7404f63a5efb3b, 0x3fccc321982324f0, 0x3fd5cbf84e04a07c, 0x3fc723a934176f7c, 0x3fe5e2b397c49063, 0x3fbc6f9eae294a98, 0x3fb5799c5bab1b9f, 0xbfd06ebf1088607f, 0xbfb3614455ac7715, 0x3fc84d49e10124cd, 0x3fd5283e4e4d9cd4, 0x3fc07d43c65b1c6d, 0xbfc69c099e94c8db, 0x3fd44898ffd7ebf0, 0xbfcf712cc53e4cbe],
            [
            0x400376948a3e5b92, 0xc001df19d8c95e52, 0x3fda8968ae49da94, 0x3fb20ebefec5facf, 0x3fa3fb22a1bcd39f, 0x3fb75380d35ce99c, 0xbfbc773e50c03814, 0xbfb6ba3e52d5c189, 0xbfb516a2d470130f, 0xbfc4f4bb2297001b, 0x3fb55416cd3518cc, 0xbfd65c3e68142527, 0xbf6c6241a785c341, 0xbfc464ac873ee02f, 0xbfcee8b053ac2e6e, 0xbfc06809b462e25d, 0xbfdf08f630444a1d, 0xbfb4297084eccb23, 0xbfae73a2c4a2826a, 0x3fc74d6a35a83fe9, 0x3fab7b67a65b9dd2, 0xbfc13b13bcc3f7f5, 0xbfce008c88dce34d, 0xbfb76208063e8912, 0x3fc007e389585d18, 0xbfccc3635379db52, 0x3fc64b16fc30bfa9],
            3.8178230130651857e-16),
        ("s3_b100000_it23_blk656", [
            0x400a4504ce84fcf9, 0x400806517607617a, 0x3fd568a6a7241ef2, 0x3fcc7d3f3f11feaf, 0x3fc88068868bdf15, 0x3fd4109b06da4241, 0x3fcc97354f746ec1, 0x3fe104b612059bbc, 0xbfc187f54aaea43b, 0x3fd383762ee59e32, 0x3fd4b1a501084c6f, 0x3fd2b82ac3f92a8e, 0xbfa3b704224a5420, 0xbfb1d28bfce2a33c, 0xbfbe7359c7d1af01, 0x3f43c4630eb5bf43, 0xbfcdfb907ec8b164, 0xbfbf65067683b79b, 0xbfd5fd78811a566a, 0xbfb93e51b43a52a1, 0x3fda36d706fe5850, 0xbfd8abac4180eeae, 0x3fc95367293eebf8, 0x3fc39a885d21aa40, 0x3fd70762c5454386, 0x3fcb49feb65dba63, 0xbfcfa97ec2c576e5],
            [
            0x400cb2ea60eb02d5, 0xc00a3f11d914eee9, 0xbfd763736761bf08, 0xbfcf1fb41daad0dd, 0xbfcac47bdab47c75, 0xbfd5eb9d342ac21c, 0xbfcf3c1af691a139, 0xbfe2979a41edf88e, 0x3fc326fc156f14e8, 0xbfd55168aea8d50d, 0xbfd69b8704285770, 0xbfd4735455573a36, 0x3fa589bb27445b65, 0x3fb3786236facc07, 0x3fc0a21ae6366e9f, 0xbf4588c526bad5af, 0x3fd060b1c5353bf8, 0x3fc1262760788012, 0x3fd8061216a3a542, 0x3fbb93d651be77bf, 0xbfdca36ce3f071ed, 0x3fdaf3afa3733ebf, 0xbfcbaaf15d5313bf, 0xbfc56a9e1fe02f44, 0xbfd9288eca5b7538, 0xbfcdd00ac16ddca8, 0x3fd14b8715bdb045],
            7.600432646980629e-17),
    ];
    for (name, s_bits, z_bits, exact_jdet_s) in cases {
        let s: Vec<f64> = s_bits.iter().map(|&b| f64::from_bits(b)).collect();
        let z: Vec<f64> = z_bits.iter().map(|&b| f64::from_bits(b)).collect();
        let blk = Blocks::new(&ConeSpec {
            l: 0,
            soc: vec![27],
            extra: vec![],
        });
        let sc = cone::nt_scaling(&blk, &s, &z);
        let ws = sc.apply_winv(&blk, &s);
        assert!(
            ws.iter().all(|v| v.is_finite()),
            "{name}: NT scaling produced non-finite lambda {ws:?}"
        );
        // Compensated evaluation agrees with the exact (rational) value.
        let got = cone::jdet(&s);
        assert!(
            (got - exact_jdet_s).abs() <= 1e-9 * exact_jdet_s,
            "{name}: jdet(s) = {got:e}, exact {exact_jdet_s:e}"
        );
    }
}

/// Independent oracle for [`cone::max_step`] on one SOC: bisection on the
/// membership predicate `w0 + a dw0 >= ||w1 + a dw1||` (the largest `a` in
/// `[0, hi]` with the point still in the cone, assuming `a = 0` is inside and
/// the feasible set along the ray is an interval).
fn bisect_soc_step(w: &[f64], dw: &[f64], hi: f64) -> f64 {
    let inside = |a: f64| {
        let p: Vec<f64> = w.iter().zip(dw).map(|(x, d)| x + a * d).collect();
        let tail = p[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
        p[0] >= tail
    };
    if inside(hi) {
        return hi;
    }
    let (mut lo, mut up) = (0.0, hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + up);
        if inside(mid) {
            lo = mid;
        } else {
            up = mid;
        }
    }
    lo
}

/// `max_step` with a step nearly along the cone boundary (`|aa| ~ 5e-18`,
/// concave): the quadratic's true smallest root is `4.94e7`, while replacing
/// it by its linear limit `-cc/bb = 5e7` (the former `|a| < 1e-14` branch)
/// overshoots by 1.2% and leaves the cone.
#[test]
fn max_step_near_boundary_direction_does_not_overshoot_true_root() {
    use super::cone::{self, Blocks};
    let blk = Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![3],
        extra: vec![],
    });
    let w = [1.0, 0.0, 0.0];
    let dw = [-1e-8, 1.0246950765959598e-8, 0.0];
    let got = cone::max_step(&blk, &w, &dw, 1e16);
    let want = bisect_soc_step(&w, &dw, 1e9);
    assert!(
        (got - want).abs() <= 1e-6 * want,
        "max_step {got:e} vs bisection {want:e}"
    );
}

/// A point a rounding error outside the cone (`jdet < 0`, as left by
/// `s += 0.99 * max_step * ds` at relative `1e-16` from the boundary: measured
/// `c = -6.6e-7`) or exactly on it has no step budget in a direction that
/// leaves the cone, and keeps the exact exit root in a direction that enters
/// it. `w = (1, 1 + 1e-8, 0)` has `jdet = -2e-8 < 0`; `(1, 1, 0)` is on the
/// boundary. Hand-derived: for `dw = (1, 1/2, 2)` from the boundary,
/// `f(t) = (1+t)^2 - (1+t/2)^2 - 4t^2 = t - 3.25 t^2`, exit at `1/3.25`.
#[test]
fn max_step_from_boundary_or_outside_is_exact() {
    use super::cone::{self, Blocks};
    let blk = Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![3],
        extra: vec![],
    });
    let cap = 1e16;
    let outside = [1.0, 1.0 + 1e-8, 0.0];
    assert!(cone::jdet(&outside) < 0.0);
    for dw in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.5, 2.0]] {
        assert_eq!(
            cone::max_step(&blk, &outside, &dw, cap),
            0.0,
            "outside {dw:?}"
        );
    }
    let edge = [1.0, 1.0, 0.0];
    assert_eq!(cone::jdet(&edge), 0.0);
    assert_eq!(
        cone::max_step(&blk, &edge, &[0.0, 1.0, 0.0], cap),
        0.0,
        "outward"
    );
    assert_eq!(
        cone::max_step(&blk, &edge, &[-1.0, 0.0, 0.0], cap),
        0.0,
        "w0 shrinks"
    );
    assert_eq!(
        cone::max_step(&blk, &edge, &[0.0, 0.0, 1.0], cap),
        0.0,
        "tangent f=-t^2"
    );
    assert_eq!(
        cone::max_step(&blk, &edge, &[1.0, 0.0, 0.0], cap),
        cap,
        "inward"
    );
    let exit = cone::max_step(&blk, &edge, &[1.0, 0.5, 2.0], cap);
    assert!((exit - 1.0 / 3.25).abs() < 1e-15, "exit {exit}");
}

/// Randomised `max_step` vs the bisection oracle, concentrated on nearly
/// null directions at small step scale, where `aa = dw0^2 - |dw1|^2` falls
/// below the former linear-branch threshold `1e-14` while `bb` is small too
/// (`aa * cc / bb^2` stays `~1e-3..1e-6`, so the linear limit is off by far
/// more than the tolerance). Every third case is generic; the others scale
/// `dw` by `10^-(4..10)` and tune the null-ness by `10^-(1..5)`. Asserts that
/// a substantial share of cases actually has `|aa| < 1e-14`.
#[test]
fn max_step_matches_bisection_oracle_randomized() {
    use super::cone::{self, Blocks};
    let blk = Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![5],
        extra: vec![],
    });
    let mut rng = Lcg(2024);
    let mut tiny_aa = 0usize;
    for case in 0..300usize {
        let w = random_interior_soc_point(&mut rng, 5);
        let mut dw: Vec<f64> = (0..5).map(|_| rng.next_f(-1.0, 1.0)).collect();
        if case % 3 != 0 {
            let tail = dw[1..].iter().map(|v| v * v).sum::<f64>().sqrt();
            let nullness = rng.next_f(-1.0, 1.0) * 10f64.powi(-(1 + (case / 3 % 5) as i32));
            let scale = 10f64.powi(-(4 + (case / 15 % 7) as i32));
            dw[0] = -(tail * (1.0 + nullness));
            dw.iter_mut().for_each(|v| *v *= scale);
        }
        if cone::jdet(&dw).abs() < 1e-14 {
            tiny_aa += 1;
        }
        let hi = 1e14;
        let want = bisect_soc_step(&w, &dw, hi);
        let got = cone::max_step(&blk, &w, &dw, hi);
        assert!(
            (got - want).abs() <= 1e-6 * want.max(1e-3),
            "case {case}: max_step {got:e} vs bisection {want:e}"
        );
    }
    assert!(tiny_aa >= 50, "only {tiny_aa} cases with |aa| < 1e-14");
}

/// Sentinel (#153 review, (A) counterexample): relative-threshold root
/// finders mis-linearize a small-curvature exit. For `w = (1, 0)`,
/// `dw = (0, 1e-8)`, `cap = 1e16` the membership quadratic is
/// `f(t) = 1 - (1e-8 t)^2`, so the mathematical maximum step is exactly
/// `1e8`. The diagnostic F1 `q`-formula compares `|aa| = 1e-16` against the
/// relative threshold `8u(|aa|+|bb|+|cc|) = 8.9e-16`, treats `aa` as zero,
/// and with `bb = 0` reports "unbounded" — returning the full cap `1e16`,
/// a step `1e8` times past the cone (`f(1e16) = -1e16`). Production must
/// return the quadratic root at every coefficient scale (unit-band
/// normalization, EFT discriminant, cancellation-free root pair); this
/// pins the counterexample and its exact-power-of-two scalings.
#[test]
fn max_step_small_curvature_returns_quadratic_root_not_cap() {
    use super::cone::{self, Blocks};
    let blk = Blocks::new(&ConeSpec {
        l: 0,
        soc: vec![2],
        extra: vec![],
    });
    // (kw, kd): w = (2^kw, 0), dw = (0, 1e-8 * 2^kd) -> true root
    // 1e8 * 2^(kw - kd), always representable and below the cap used.
    for (kw, kd) in [
        (0, 0),
        (300, 0),
        (0, 300),
        (-300, 0),
        (0, -300),
        (-400, 200),
    ] {
        let w = [2f64.powi(kw), 0.0];
        let dw = [0.0, 1e-8 * 2f64.powi(kd)];
        let cap = if (kw, kd) == (0, 0) { 1e16 } else { f64::MAX };
        let want = 1e8 * 2f64.powi(kw - kd);
        let got = cone::max_step(&blk, &w, &dw, cap);
        assert!(
            (got - want).abs() <= 1e-9 * want,
            "k=({kw},{kd}): max_step {got:e}, true root {want:e} \
             (relative-eps linearization would answer the cap {cap:e})"
        );
        // The returned step itself must stay inside the cone.
        let upd = [w[0] + got * dw[0], w[1] + got * dw[1]];
        assert!(
            upd[0] > 0.0 && cone::jdet(&upd) >= 0.0,
            "k=({kw},{kd}): exit lands out"
        );
    }
}

/// Contract sentinel (#153 review, (A)): every IPM state update
/// `w += 0.99 * max_step(w, dw) * dw` used by the solver loop keeps the SOC
/// strictly interior (`head > 0`, `jdet > 0`) for all inputs whose interior
/// margin is representable — near-boundary points (`jdet ~ e^-2a` against
/// the coordinate magnitude, `a <= 12` keeps the margin above the update's
/// own rounding), random and nearly-null step directions, and iterate
/// scales down to `2^±300`. A root finder that mis-linearizes (see
/// [`max_step_small_curvature_returns_quadratic_root_not_cap`]) or
/// overestimates the exit root by more than the 1% fraction-to-boundary
/// margin fails this test; so does any regression that loses the
/// compensated-dot or unit-band normalization in `max_step`.
#[test]
fn fraction_to_boundary_update_keeps_cone_interior() {
    use super::cone::{self, Blocks};
    let mut rng = Lcg(0x153F_2C1E);
    for case in 0..600usize {
        let d = 2 + case % 6;
        let blk = Blocks::new(&ConeSpec {
            l: 0,
            soc: vec![d],
            extra: vec![],
        });
        let scale = 2f64.powi((rng.next_f(0.0, 1.0) * 601.0) as i32 - 300);
        let a = 1.0 + rng.next_f(0.0, 11.0);
        let mut e: Vec<f64> = (1..d).map(|_| rng.next_f(-1.0, 1.0)).collect();
        let nrm = e.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
        e.iter_mut().for_each(|x| *x /= nrm);
        let w = soc_point_near_boundary(scale, a, &e);
        assert!(
            w[0] > 0.0 && cone::jdet(&w) > 0.0,
            "case {case}: constructed point not interior (a={a}, d={d})"
        );
        let mut dw: Vec<f64> = (0..d).map(|_| rng.next_f(-1.0, 1.0)).collect();
        if case % 2 == 0 {
            // Near-null direction: `dw0 = -|dw1| (1 + nu)`, `nu ~ 10^-k`,
            // `|aa|` far below any relative eps threshold.
            let tail = dw[1..]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-300);
            let nu = rng.next_f(-1.0, 1.0) * 10f64.powi(-1 - (case % 12) as i32);
            dw[0] = -tail * (1.0 + nu);
        }
        dw.iter_mut()
            .for_each(|v| *v *= 2f64.powi((rng.next_f(0.0, 1.0) * 40.0) as i32 - 20));
        // The production default fraction (ConicOptions::validate enforces
        // step_frac in (0,1); the loop uses exactly this value by default)
        // and the loop's cap, so `alpha <= 1` always and the exit step is
        // never truncated: a cone-interior root `r` satisfies
        // `r * |dw| <= |w| + r |dw| < 2 * |w|_max`, far below the cap.
        let step = super::ConicOptions::default().step_frac * cone::max_step(&blk, &w, &dw, 1e16);
        assert!(step > 0.0, "case {case}: zero step from an interior point");
        let upd: Vec<f64> = w.iter().zip(&dw).map(|(wi, di)| wi + step * di).collect();
        assert!(
            upd.iter().all(|v| v.is_finite()) && upd[0] > 0.0 && cone::jdet(&upd) > 0.0,
            "case {case} (d={d}, a={a}, scale={scale:e}): 0.99-fraction step {step:e} \
             leaves the cone (head {}, jdet {:e})",
            upd[0],
            cone::jdet(&upd)
        );
    }
}

mod original_gap;

#[test]
fn misocp_resource_failure_keeps_incumbent_without_proof() {
    let result = with_node_plan(
        vec![None, None, Some(SolveStatus::ResourceExhausted)],
        || {
            solve_misocp(
                &half_int_lp(),
                &ConicOptions::default(),
                &BbOptions::default(),
            )
        },
    );
    assert_eq!(result.status, SolveStatus::ResourceExhausted);
    assert_eq!(result.x, vec![1.]);
    assert_eq!(result.objective, 1.);
}

#[test]
fn mixed_integer_search_shares_the_parent_across_relaxations() {
    use otspot_num::{ScopeBudget, SolveContext};
    let opts = ConicOptions::default();
    let parent = SolveContext::root(ScopeBudget::new().with_worker_limit(1).with_work_limit(1));
    let run = || solve_misocp_with_context(&half_int_lp(), &opts, &BbOptions::default(), &parent);
    let stopped = run();
    assert_eq!(stopped.status, SolveStatus::MaxIterations);
    assert_eq!(stopped.nodes, 1);
    assert_eq!(parent.work_used(), 1);
    assert_eq!(parent.active_workers(), 0);
    assert!(parent.memory_peak_bytes() > 0);
    assert_eq!(parent.memory_used_bytes(), 0);
    assert_eq!(run().nodes, 0);

    let search = opts.search_context();
    assert_eq!(search.remaining_work(), None);
    let solved = solve_misocp_with_context(&half_int_lp(), &opts, &BbOptions::default(), &search);
    assert_eq!(solved.status, SolveStatus::Optimal);
    assert_eq!(solved.x, vec![1.0]);
    assert_eq!(solved.nodes, 3);
    assert!(search.work_used() >= solved.nodes as u64);
    assert!(search.memory_peak_bytes() > 0);
    assert_eq!(search.memory_used_bytes(), 0);
}

#[test]
fn qcqp_and_miqcp_share_one_worker_and_refuse_zero_memory() {
    use otspot_num::{ScopeBudget, SolveContext};
    let opts = ConicOptions::default();
    let (qp, expected) = box_diag_qcqp(2);
    let parent = SolveContext::root(ScopeBudget::new().with_worker_limit(1));
    let held = parent.try_acquire_workers(1).unwrap();
    let run = || solve_qcqp_with_context(&qp, &opts, &parent);
    assert_eq!(run().status, SolveStatus::ResourceExhausted);
    drop(held);
    let result = run();
    assert_eq!(result.status, SolveStatus::Optimal);
    assert!((result.objective - expected).abs() < opts.tol * (1. + expected.abs()));
    assert_eq!(parent.active_workers(), 0);
    let small = parent.child(ScopeBudget::new().with_memory_limit_bytes(0));
    let denied = solve_miqcp_with_context(
        &qp,
        &[0],
        &[0.],
        &[10.],
        &opts,
        &BbOptions::default(),
        &small,
    );
    assert_eq!(denied.status, SolveStatus::ResourceExhausted);
    assert_eq!(denied.nodes, 1);
    assert_eq!(small.memory_used_bytes(), 0);
    assert_eq!(parent.active_workers(), 0);
}

#[test]
fn invalid_conic_inputs_precede_cancelled_search() {
    let opts = ConicOptions::default();
    let parent = opts.search_context();
    parent.cancel();
    let bb = BbOptions::default();
    let mut mixed = half_int_lp();
    mixed.int_lb.clear();
    assert!(matches!(
        solve_misocp_with_context(&mixed, &opts, &bb, &parent).status,
        SolveStatus::NotSupported(_)
    ));
    mixed.base.c.clear();
    assert!(matches!(
        solve_socp_with_context(&mixed.base, &opts, &parent).status,
        SolveStatus::NotSupported(_)
    ));
    let (mut qp, _) = box_diag_qcqp(1);
    assert!(matches!(
        solve_miqcp_with_context(&qp, &[1], &[0.], &[1.], &opts, &bb, &parent).status,
        SolveStatus::NotSupported(_)
    ));
    qp.q0.clear();
    assert!(matches!(
        solve_qcqp_with_context(&qp, &opts, &parent).status,
        SolveStatus::NotSupported(_)
    ));
    assert_eq!(parent.memory_peak_bytes(), 0);
}

mod shared;
