use super::*;
use crate::qp::QcqpMatrix;

fn product_problem(n: usize, m: usize) -> QpProblem {
    let mut qc = Vec::with_capacity(m);
    let mut cols = Vec::with_capacity(m);
    for k in 0..m {
        let i = k % n;
        let j = (i + n - 1) % n;
        cols.push(i);
        qc.push(QcqpMatrix {
            n,
            triplets: vec![(i, j, -1.0), (j, i, -1.0)],
        });
    }
    let a =
        CscMatrix::from_triplets(&(0..m).collect::<Vec<_>>(), &cols, &vec![1.0; m], m, n).unwrap();
    let mut src = QpProblem::new(
        CscMatrix::new(n, n),
        vec![-1.0; n],
        a,
        vec![0.0; m],
        vec![(0.0, 1.0); n],
        vec![ConstraintType::Le; m],
    )
    .unwrap();
    src.set_quadratic_constraints(qc).unwrap();
    src.obj_offset = 3.0;
    src
}

#[test]
fn root_box_storage_survives_dense_rejection() {
    let src = product_problem(100_000, 10_000);
    // The old dense conversion would need over 16 GB. Check only its sizing gate.
    assert!(dense_conversion_demand_bytes(&src) > 16_000_000_000);
    let (root, _) = build_nonconvex_with_root_box(&src, 1e-6).unwrap();
    assert_eq!(root.n, 100_000);
    assert_eq!(root.quad.len(), 10_000);
    assert_eq!(root.lb, vec![0.0; root.n]);
    assert_eq!(root.ub, vec![1.0; root.n]);
}

#[test]
fn constant_support_does_not_retain_global_column_pointers() {
    let src = product_problem(100_000, 10_000);
    let compact = build_compact_raw(&src).unwrap();
    assert_eq!(compact.quad.len(), src.num_constraints);
    for (k, row) in compact.quad.iter().enumerate() {
        let mut expected = [k, (k + src.num_vars - 1) % src.num_vars];
        expected.sort_unstable();
        assert_eq!(row.vars, expected);
        assert_eq!(row.local.p.col_ptr(), &[0, 1, 2]);
        assert_eq!(row.local.q.len(), 2);
    }
}

#[test]
fn compact_hessian_gradient_and_value_match_signed_polynomials() {
    // Dyadic coefficients give exact comparisons even after permutations.
    let n = 9;
    for k in 0..n {
        let i = (k + 5) % n;
        let j = (k + 2) % n;
        let x: Vec<_> = (0..n).map(|a| (a as f64 - 4.0) / 2.0).collect();
        let a = CscMatrix::from_triplets(&[0, 1, 2, 3], &[k; 4], &[2.0; 4], 4, n).unwrap();
        let mut src = QpProblem::new(
            CscMatrix::new(n, n),
            vec![0.0; n],
            a,
            vec![3.0; 4],
            vec![(-2.0, 2.0); n],
            vec![
                ConstraintType::Le,
                ConstraintType::Ge,
                ConstraintType::Eq,
                ConstraintType::Le,
            ],
        )
        .unwrap();
        let row = QcqpMatrix {
            n,
            triplets: vec![
                (i, j, 4.0),
                (j, i, 4.0),
                (i, i, -2.0),
                (j, i, -1.0),
                (i, j, -1.0),
                (k, k, 1.0),
                (k, k, -1.0),
                (0, 0, 0.0),
            ],
        };
        src.set_quadratic_constraints(vec![row.clone(), row.clone(), row, QcqpMatrix::new(n)])
            .unwrap();
        let dense = build_nonconvex_raw(&src).unwrap();
        let compact = build_compact_raw(&src).unwrap();
        assert_eq!(compact.g_lin.to_dense_rows(), dense.g_lin.to_dense_rows());
        assert_eq!(compact.h_lin, vec![3.0]);
        assert_eq!(compact.quad.len(), 4);
        for (r, sign) in [1.0, -1.0, 1.0, -1.0].into_iter().enumerate() {
            let view = &compact.quad[r];
            assert!(view.vars.windows(2).all(|p| p[0] < p[1]));
            let local = &view.local;
            let mut h = vec![vec![0.0; n]; n];
            let mut grad = vec![0.0; n];
            let mut value = local.r;
            for (col, &u) in view.vars.iter().enumerate() {
                let (rows, vals) = local.p.column(col);
                value += x[u] * local.q[col];
                grad[u] += local.q[col];
                for (&row, &v) in rows.iter().zip(vals) {
                    let w = view.vars[row];
                    h[w][u] += v;
                    grad[w] += v * x[u];
                    value += 0.5 * x[w] * v * x[u];
                }
            }
            let mut expected_h = vec![vec![0.0; n]; n];
            expected_h[i][i] = -2.0 * sign;
            expected_h[i][j] = 3.0 * sign;
            expected_h[j][i] = 3.0 * sign;
            let mut expected_grad = vec![0.0; n];
            expected_grad[i] = sign * (3.0 * x[j] - 2.0 * x[i]);
            expected_grad[j] = sign * 3.0 * x[i];
            expected_grad[k] = sign * 2.0;
            assert_eq!(h, expected_h);
            assert_eq!(h, dense.quad[r].p.to_dense_rows());
            assert_eq!(grad, expected_grad);
            assert_eq!(
                value,
                sign * (3.0 * x[i] * x[j] - x[i] * x[i] + 2.0 * x[k] - 3.0)
            );
        }
    }
}

#[test]
fn sparse_and_dense_global_recover_the_box_optimum() {
    let src = product_problem(7, 11);
    let dense = build_nonconvex_raw(&src).unwrap();
    let compact = build_compact_raw(&src).unwrap();
    let opts = ConicOptions::default();
    let g = GlobalOptions::default();
    // x_i - x_i*x_j <= 0 at all ones; -sum(x) >= -7 throughout the box.
    for result in [
        conic::solve_global_qcqp(&dense, &opts, &g, None),
        conic::solve_global_compact_qcqp(&compact, &opts, &g, None),
    ] {
        assert_eq!(result.status, SolveStatus::Optimal);
        assert!((result.objective + 7.0).abs() <= 1e-6);
        assert!((result.objective - result.gap + 7.0).abs() <= 1e-6);
        assert_eq!(result.x.len(), 7);
        assert!(result.x.iter().all(|v| (v - 1.0).abs() <= 1e-6));
    }
    let result = crate::qp::solve_qp_with(&src, &SolverOptions::default());
    assert_eq!(result.stats.route, SolveRoute::ConicQcqpNonconvex);
    assert_eq!(result.status, SolveStatus::Optimal);
    assert!((result.objective + 4.0).abs() <= 1e-6);
    assert_eq!(result.solution.len(), 7);
    for i in 0..7 {
        let x = &result.solution;
        assert!((x[i] - 1.0).abs() <= 1e-6);
        assert!(x[i] - x[i] * x[(i + 6) % 7] <= 1e-6);
    }
}

#[test]
fn compact_gate_tracks_support_and_rejects_one_byte_short() {
    let wide = product_problem(100_000, 100);
    let small = product_problem(100, 100);
    let need = compact::compact_conversion_demand_bytes(&wide);
    assert_eq!(need, compact::compact_conversion_demand_bytes(&small));
    assert!(need > 0 && need < dense_conversion_demand_bytes(&wide));
    assert!(matches!(
        compact::build_with_budget(&wide, need - 1),
        Err(QcqpConversionError::DenseBudgetExceeded(_))
    ));
    assert_eq!(
        compact::build_with_budget(&wide, need).unwrap().quad.len(),
        100
    );
}

#[test]
fn compact_ge_budgets_linear_only_columns_and_negates_merged_terms() {
    let n = 100_000;
    let cols: Vec<_> = (0..n).collect();
    let a = CscMatrix::from_triplets(&vec![0; n], &cols, &vec![1.0; n], 1, n).unwrap();
    let mut src = QpProblem::new(
        CscMatrix::new(n, n),
        vec![0.0; n],
        a,
        vec![7.0],
        vec![(0.0, 1.0); n],
        vec![ConstraintType::Ge],
    )
    .unwrap();
    src.set_quadratic_constraints(vec![QcqpMatrix {
        n,
        triplets: vec![(n - 1, n - 1, 3.0), (n - 1, n - 1, -1.0)],
    }])
    .unwrap();

    // Minimum charge for the map, CSC column offsets, q and pre-dedup endpoints.
    let floor = n * (3 * size_of::<usize>() + size_of::<f64>());
    assert!(matches!(
        compact::build_with_budget(&src, floor as u128 - 1),
        Err(QcqpConversionError::DenseBudgetExceeded(_))
    ));
    let model = build_compact_raw(&src).unwrap();
    let row = &model.quad[0];
    assert_eq!(row.vars, cols);
    assert_eq!(row.local.p.column(n - 1), (&[n - 1][..], &[-2.0][..]));
    assert_eq!(row.local.q, vec![-1.0; n]);
    assert_eq!(row.local.r, 7.0);
}

#[test]
fn compact_relaxations_spend_projected_work() {
    use otspot_num::{ScopeBudget, SolveContext};
    let problem = product_problem(7, 11);
    let parent = SolveContext::root(ScopeBudget::new().with_work_limit(1));
    let options = SolverOptions::default().with_context(&parent).unwrap();
    let result = solve_qcqp_via_conic(&problem, &options);
    assert_eq!(parent.remaining_work(), Some(0));
    assert_eq!(result.status, SolveStatus::MaxIterations);
    assert!(result.solution.is_empty());
}

#[test]
fn compact_qcqp_work_cutoffs_never_certify_a_feasible_problem_as_empty() {
    use otspot_num::{ScopeBudget, SolveContext};
    // x=-200000 attains the box lower bound and satisfies -1e-10 x² <= -0.1.
    let mut problem = QpProblem::new(
        CscMatrix::new(1, 1),
        vec![1.],
        CscMatrix::new(1, 1),
        vec![-0.1],
        vec![(-2e5, 2e5)],
        vec![ConstraintType::Le],
    )
    .unwrap();
    problem
        .set_quadratic_constraints(vec![QcqpMatrix {
            n: 1,
            triplets: vec![(0, 0, -2e-10)],
        }])
        .unwrap();
    let solve = |limit: u64| {
        let parent = SolveContext::root(ScopeBudget::new().with_work_limit(limit.max(1)));
        let options = SolverOptions::default().with_context(&parent).unwrap();
        if limit == 0 {
            parent.charge_work(1).unwrap();
        }
        let result = solve_qcqp_via_conic(&problem, &options);
        assert!(parent.work_used() <= limit.max(1));
        assert_ne!(result.status, SolveStatus::Infeasible, "limit={limit}");
        (result, parent.work_used())
    };
    let (full, units) = solve(u64::MAX);
    assert_eq!(full.status, SolveStatus::Optimal);
    assert!(units > 0);
    assert_eq!(solve(0).0.status, SolveStatus::MaxIterations);
    for limit in 1..units {
        let _ = solve(limit);
    }
    // The final pivot reports unconfirmed infeasibility. A fresh presolve
    // needs permission to start even when it solves without another pivot.
    assert_eq!(solve(units).0.status, SolveStatus::MaxIterations);
    let (last, used) = solve(units + 1);
    assert_eq!(used, units);
    assert_eq!(last.status, SolveStatus::Optimal);
    assert!((last.objective + 2e5).abs() < 1.);
}

// xy >= 1, repeated x <= 1. The linear rows force materialization but
// cannot supply a lower bound on x or either bound on y.
fn unboxed_product(rows: usize) -> QpProblem {
    let mut senses = vec![ConstraintType::Le; rows + 1];
    senses[0] = ConstraintType::Ge;
    let mut problem = QpProblem::new(
        CscMatrix::new(2, 2),
        vec![1.; 2],
        CscMatrix::from_triplets(
            &(1..=rows).collect::<Vec<_>>(),
            &vec![0; rows],
            &vec![1.; rows],
            rows + 1,
            2,
        )
        .unwrap(),
        vec![1.; rows + 1],
        vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        senses,
    )
    .unwrap();
    let mut qc = vec![QcqpMatrix::new(2); rows + 1];
    qc[0].triplets = vec![(0, 1, 1.), (1, 0, 1.)];
    problem.set_quadratic_constraints(qc).unwrap();
    assert!(sparse_root_box_rejection(&problem).is_none());
    problem
}

#[test]
fn root_fbbt_observes_parent_memory_before_rejection() {
    use otspot_num::{ScopeBudget, SolveContext};
    let problem = unboxed_product(1);
    let root = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(1 << 20));
    let options = SolverOptions::default().with_context(&root).unwrap();
    let busy = root
        .try_reserve_memory(root.remaining_memory_bytes().unwrap() - 1)
        .unwrap();
    let stopped = solve_qcqp_via_conic(&problem, &options);
    assert_eq!(stopped.status, SolveStatus::ResourceExhausted);
    assert_eq!(stopped.stats.route, SolveRoute::ConicQcqpNonconvex);
    assert_eq!(stopped.objective, f64::INFINITY);
    assert!(stopped.solution.is_empty() && !stopped.stats.deadline_triggered);
    assert_eq!(root.remaining_memory_bytes(), Some(1));
    drop(busy);
    let open = solve_qcqp_via_conic(&problem, &options);
    assert!(matches!(open.status, SolveStatus::NotSupported(_)));
    assert_eq!(root.memory_used_bytes(), 0);
    assert_eq!(root.work_used(), 0);
}

#[test]
fn root_fbbt_polls_parent_clock_before_rejecting_an_unbounded_box() {
    use otspot_num::{Clock, ScopeBudget, SolveContext};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use std::time::{Duration, Instant};

    #[derive(Debug)]
    struct ClockByPoll(Instant, AtomicUsize, usize);
    impl Clock for ClockByPoll {
        fn now(&self) -> Instant {
            let poll = self.1.fetch_add(1, Ordering::Relaxed);
            if poll >= self.2 {
                self.0 + Duration::from_secs(60)
            } else {
                self.0
            }
        }
    }
    let solve = |rows, limit| {
        let clock = Arc::new(ClockByPoll(Instant::now(), AtomicUsize::new(0), limit));
        let root = SolveContext::root_with_clock(
            ScopeBudget::new().with_timeout(Duration::from_secs(60)),
            clock.clone(),
            None,
        );
        let options = SolverOptions::default().with_context(&root).unwrap();
        let result = solve_qcqp_via_conic(&unboxed_product(rows), &options);
        assert_eq!(root.work_used(), 0);
        assert_eq!(root.memory_used_bytes(), 0);
        (result, clock.1.load(Ordering::Relaxed))
    };
    let (open, polls) = solve(1, usize::MAX);
    assert!(matches!(open.status, SolveStatus::NotSupported(_)));
    // One extra check per row during construction cannot consume this
    // allowance. Propagation itself must also poll within the pass.
    let (stopped, _) = solve(32, polls + 32);
    assert_eq!(stopped.status, SolveStatus::Timeout);
    assert!(stopped.stats.deadline_triggered && stopped.solution.is_empty());
    assert_eq!(stopped.objective, f64::INFINITY);
}

#[test]
fn root_fbbt_retains_only_local_rows_after_conversion() {
    let parent = otspot_num::SolveContext::default();
    let options = SolverOptions::default().with_context(&parent).unwrap();
    let src = product_problem(2, 1);
    let root = prepare_root(&src, 1e-6, &options).unwrap();
    // One two-column row with two nonzeros. The map, q, CSC offsets,
    // row indices and values must all remain live during the search.
    let minimum = size_of::<conic::CompactRow>() + 7 * size_of::<usize>() + 4 * size_of::<f64>();
    assert!(parent.memory_used_bytes() >= minimum);
    assert!(parent.memory_peak_bytes() > parent.memory_used_bytes());
    drop(root);
    assert_eq!(parent.memory_used_bytes(), 0);
}

#[test]
fn root_fbbt_merges_sibling_work_exhaustion_with_local_refusal_and_cancel() {
    use otspot_num::{ScopeBudget, SolveContext};
    use PreparationError::Stopped;
    let parent = SolveContext::root(ScopeBudget::new().with_work_limit(1));
    let options = SolverOptions::default().with_context(&parent).unwrap();
    parent.charge_work(1).unwrap();
    let refusal = || finish_preparation(Err(Stopped(SolveStatus::ResourceExhausted)), &options);
    assert!(matches!(
        refusal(),
        Err(Stopped(SolveStatus::ResourceExhausted))
    ));
    parent.cancel();
    assert!(matches!(refusal(), Err(Stopped(SolveStatus::Timeout))));
}
