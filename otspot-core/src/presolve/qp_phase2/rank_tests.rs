use super::*;

type Equation<'a> = (&'a [(usize, f64)], f64, f64);
fn problem(n: usize, rows: &[Equation<'_>]) -> QpProblem {
    let mut ri = Vec::new();
    let mut ci = Vec::new();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for &(entries, rhs, scale) in rows {
        for factor in [1., -scale] {
            for &(j, x) in entries {
                ri.push(b.len());
                ci.push(j);
                a.push(factor * x);
            }
            b.push(rhs * factor);
        }
    }
    QpProblem::new_all_le(
        CscMatrix::new(n, n),
        vec![0.; n],
        CscMatrix::from_triplets(&ri, &ci, &a, b.len(), n).unwrap(),
        b,
        vec![(f64::NEG_INFINITY, f64::INFINITY); n],
    )
    .unwrap()
}

fn rank_decision(p: &QpProblem) -> (bool, usize) {
    let mut removed = vec![false; p.num_constraints];
    let consistent = equality_constraint_qr(p, &mut removed, &SolverOptions::default());
    (consistent, removed.iter().filter(|&&x| x).count())
}

#[test]
fn near_dependency_does_not_relax_the_feasible_set() {
    // det = 2^-40, so the first two equations force x=y=0.
    let a = &[(0, 1.), (1, 1.)][..];
    let b = &[(0, 1.), (1, 1. + 2f64.powi(-40))][..];
    assert_eq!(
        rank_decision(&problem(2, &[(a, 0., 1.), (b, 0., 1.), (a, 0., 1.)])),
        (true, 2)
    );
}

#[test]
fn near_dependency_with_distinct_rhs_is_feasible() {
    // x=-2^40, y=2^40.
    let a = &[(0, 1.), (1, 1.)][..];
    let b = &[(0, 1.), (1, 1. + 2f64.powi(-40))][..];
    assert_eq!(
        rank_decision(&problem(2, &[(a, 0., 1.), (b, 1., 1.), (a, 0., 1.)])),
        (true, 2)
    );
}

#[test]
fn narrow_band_does_not_imply_an_equality() {
    let row = &[(0, 1.)][..];
    let mut p = problem(1, &[(row, 1., 1.), (row, 1., 1.)]);
    p.b[1] += 2f64.powi(-40);
    assert_eq!(rank_decision(&p), (true, 0));
}

#[test]
fn exact_rhs_gap_even_below_old_tolerance_is_a_contradiction() {
    let row = &[(0, 1.)][..];
    assert_eq!(
        rank_decision(&problem(
            1,
            &[(row, 1., 1.), (row, 1. + 2f64.powi(-40), 1.)]
        )),
        (false, 0)
    );
}

#[test]
fn non_unit_opposites_and_rational_dependency() {
    // 3x+6y=9, 5x+10y=15; the dependency multiplier is 5/3.
    assert_eq!(
        rank_decision(&problem(
            2,
            &[
                (&[(0, 3.), (1, 6.)], 9., 2.),
                (&[(0, 5.), (1, 10.)], 15., 4.),
                (&[(1, 1.)], 1., 1.),
            ],
        )),
        (true, 2)
    );
}

#[test]
fn sparse_chain_above_dense_limit() {
    let n = 8192;
    let chain: Vec<_> = (1..n).map(|j| [(j - 1, 1.), (j, -1.)]).collect();
    let rows: Vec<_> = chain
        .iter()
        .cycle()
        .take(2 * (n - 1))
        .map(|x| (&x[..], 0., 1.))
        .collect();
    assert_eq!(rank_decision(&problem(n, &rows)), (true, 2 * (n - 1)));
}

#[test]
fn ruiz_recovery_certifies_original_stationarity() {
    use crate::problem::{SolveStatus, SolverResult};
    use otspot_num::linalg::ruiz::RuizScaler;
    // min -x-2y subject to x=1, x=1, 2y=2, with Ruiz row scales 2,4,8.
    let mut p = problem(
        2,
        &[
            (&[(0, 2.)], 2., 1.),
            (&[(0, 4.)], 4., 1.),
            (&[(1, 16.)], 16., 1.),
        ],
    );
    p.c = vec![-1., -2.];
    let mut before = QpPresolveResult::no_reduction(&p);
    let mut scaler = RuizScaler::new(2, 6);
    scaler.e = vec![2., 2., 4., 4., 8., 8.];
    let raw = problem(
        2,
        &[
            (&[(0, 1.)], 1., 1.),
            (&[(0, 1.)], 1., 1.),
            (&[(1, 2.)], 2., 1.),
        ],
    );
    before.rank_source = Some((raw.a, raw.b));
    before.ruiz_scaler = Some(scaler);
    let after = run_qp_presolve_phase2(before, &SolverOptions::default());
    assert_eq!(
        after.row_map,
        vec![Some(0), Some(1), None, None, Some(2), Some(3)]
    );
    let (solution, dual_solution) = after
        .ruiz_scaler
        .as_ref()
        .unwrap()
        .unscale_solution(&[1., 1.], &[1., 0., 2., 0.]);
    let result = crate::presolve::qp_postsolve::postsolve_qp(
        &after,
        &SolverResult {
            solution,
            dual_solution,
            status: SolveStatus::Optimal,
            objective: -3.,
            ..Default::default()
        },
    );
    let y = result.dual_solution;
    assert_eq!(result.solution, [1., 1.]);
    assert_eq!(result.objective, -3.);
    assert!(y.iter().all(|v| *v >= 0.));
    assert_eq!(&y[2..4], &[0., 0.]);
    assert_eq!(y[0] - y[1] + y[2] - y[3], 1.);
    assert_eq!(2. * (y[4] - y[5]), 2.);
}

#[test]
fn exhausted_limits_discard_verified_prefix() {
    let row = &[(0, 1.)][..];
    let p = problem(1, &[(row, 1., 1.); 3]);
    let opts = SolverOptions::default();
    let fresh = || Budget::new(&opts, p.a.nnz());
    let mut baseline = fresh();
    let mut removed = [false; 6];
    assert_eq!(
        rank::reduce((&p).into(), &mut removed, &mut baseline),
        Some(true)
    );
    assert_eq!(removed, [false, false, true, true, true, true]);
    for limit in 0..4 {
        let mut budget = fresh();
        match limit {
            0 => budget.fill = 1,
            1 => budget.work -= baseline.work + 1,
            2 => budget.bytes -= baseline.bytes + 1,
            _ => budget.deadline = std::time::Instant::now(),
        }
        let mut removed = [false; 6];
        assert_eq!(rank::reduce((&p).into(), &mut removed, &mut budget), None);
        assert_eq!(removed, [false; 6]);
    }
}

#[test]
fn binary_products_do_not_round_or_overflow() {
    use dyadic::Dyadic as D;
    let t = D::from_finite(f64::from_bits(1));
    let z = D::from_finite(f64::MAX);
    assert_ne!(t.mul(t), Some(D::ZERO));
    assert!(z.mul(z).is_some());
    assert_eq!(z.add(t), None);
    let x = D::from_finite(1. + f64::EPSILON);
    let y = D::from_finite(1. - f64::EPSILON);
    assert_ne!(x.mul(y), Some(D::ONE));
}

#[test]
fn cancellation_after_a_verified_dependency_discards_entire_reduction() {
    use std::sync::{atomic::Ordering, Arc};
    let row = &[(0, 2.)][..];
    let p = problem(1, &[(row, 2., 1.); 3]);
    let cancel = Arc::new(AtomicBool::new(false));
    let opts = SolverOptions {
        cancel_flag: Some(cancel.clone()),
        ..Default::default()
    };
    let mut removed = [false; 6];
    rank::CANCEL_AFTER_PROOF.with(|trigger| trigger.replace(Some(cancel.clone())));
    assert_eq!(
        rank::reduce(
            (&p).into(),
            &mut removed,
            &mut Budget::new(&opts, p.a.nnz())
        ),
        None
    );
    assert!(cancel.swap(false, Ordering::SeqCst));
    assert_eq!(removed, [false; 6]);
    rank::CANCEL_AFTER_PROOF.with(|trigger| trigger.replace(Some(cancel.clone())));
    let result = run_qp_presolve_phase2(QpPresolveResult::no_reduction(&p), &opts);
    assert!(cancel.load(Ordering::Acquire));
    assert_eq!(result.reduced.a.values(), p.a.values());
    assert_eq!(result.reduced.b, p.b);
    assert_eq!(result.row_map, (0..6).map(Some).collect::<Vec<_>>());
    assert!(result.postsolve_stack.steps.is_empty());
}

#[test]
fn rounded_scaling_does_not_manufacture_a_dependency() {
    use otspot_num::linalg::ruiz::RuizScaler;
    // 0.1 times 3 and its successor round to the same binary64.
    let near = 3f64.next_up();
    let a = &[(0, 1.), (1, 3.)][..];
    let b = &[(0, 1.), (1, near)][..];
    let raw = problem(2, &[(a, 0., 1.), (b, 0., 1.), (a, 0., 1.)]);
    let mut scaled = raw.clone();
    for x in scaled.a.values_mut() {
        *x *= 0.1
    }
    assert_eq!(near * 0.1, 3. * 0.1);
    let mut before = QpPresolveResult::no_reduction(&scaled);
    let mut scaler = RuizScaler::new(2, 6);
    scaler.e.fill(0.1);
    before.ruiz_scaler = Some(scaler);
    before.rank_source = Some((raw.a, raw.b));
    let after = run_qp_presolve_phase2(before, &SolverOptions::default());
    assert_eq!(
        after.row_map,
        vec![Some(0), Some(1), Some(2), Some(3), None, None]
    );
}

#[test]
fn public_phase_one_edits_invalidate_the_unscaled_witness() {
    let row = &[(0, 3.), (1, 1.)][..];
    let p = problem(2, &[(row, 1., 1.); 3]);
    let opts = SolverOptions {
        presolve_max_pass: 0,
        ..Default::default()
    };
    let mut before = crate::presolve::run_qp_presolve_phase1(&p, &opts);
    assert!(before.rank_source.is_some());
    before.reduced.b[5] += 1.;
    let b = before.reduced.b.clone();
    let result = run_qp_presolve_phase2(before, &opts);
    assert_eq!(result.reduced.b, b);
    assert_eq!(result.reduced.num_constraints, 6);
    assert_eq!(result.presolve_status, QpPresolveStatus::Feasible);
}

#[test]
fn nonzero_tiny_pivot_is_independent_on_free_variables() {
    // x=0 and 2^-50 y=1 have a solution at y=2^50.
    let a = &[(0, 1.)][..];
    let mut p = problem(2, &[(a, 0., 1.), (&[(1, 1.)], 1., 1.), (a, 0., 1.)]);
    p.a.values_mut()[4..]
        .iter_mut()
        .for_each(|v| *v *= 2f64.powi(-50));
    assert_eq!(rank_decision(&p), (true, 2));
    let result = run_qp_presolve_phase2(
        QpPresolveResult::no_reduction(&p),
        &SolverOptions::default(),
    );
    assert_eq!(
        result.reduced.a.values(),
        &[1., -1., 2f64.powi(-50), -2f64.powi(-50)]
    );
}

#[test]
fn witness_overflow_keeps_the_unverified_pair() {
    // Subtracting unit size from 2^200 needs more than 128 bits.
    let a = &[(0, 1.), (1, 1.)][..];
    let b = &[(0, 1.), (1, 2f64.powi(200))][..];
    assert_eq!(
        rank_decision(&problem(2, &[(a, 0., 1.), (b, 1., 1.), (a, 0., 1.)])),
        (true, 2)
    );
}

#[test]
fn phase_one_rebuild_preserves_the_only_independent_coefficient() {
    // x=0, x+2^-50 y=1, x=0 has the exact solution (0,2^50).
    let a = &[(0, 1.)][..];
    let mut p = problem(
        2,
        &[(a, 0., 1.), (&[(0, 1.), (1, 1.)], 1., 1.), (a, 0., 1.)],
    );
    let tiny = 2f64.powi(-50);
    p.a.values_mut()[6..].copy_from_slice(&[tiny, -tiny]);
    let opts = SolverOptions {
        presolve_max_pass: 0,
        use_ruiz_scaling: false,
        ..Default::default()
    };
    let before = crate::presolve::run_qp_presolve_phase1(&p, &opts);
    let after = run_qp_presolve_phase2(before, &opts);
    assert_eq!(after.presolve_status, QpPresolveStatus::Feasible);
    assert_eq!(after.reduced.num_constraints, 4);
    assert_eq!(
        after.reduced.a.mat_vec_mul(&[0., 2f64.powi(50)]).unwrap(),
        after.reduced.b
    );
}

#[test]
fn phase_one_rebuild_keeps_tiny_quadratic_terms() {
    let mut p = problem(2, &[(&[(0, 1.), (1, 1.)], 0., 1.)]);
    let tiny = 2f64.powi(-50);
    p.q = CscMatrix::from_raw_parts(
        2,
        2,
        vec![0, 2, 4],
        vec![0, 1, 0, 1],
        vec![2. * tiny, tiny, tiny, 2. * tiny],
    );
    let opts = SolverOptions {
        presolve_max_pass: 0,
        use_ruiz_scaling: false,
        ..Default::default()
    };
    let before = crate::presolve::run_qp_presolve_phase1(&p, &opts);
    let after = run_qp_presolve_phase2(before, &opts);
    let s = 2f64.powi(25);
    let qx = after.reduced.q.mat_vec_mul(&[s, -s]).unwrap();
    assert_eq!((qx[0] - qx[1]) * s / 2., 1.);
}

#[test]
fn scaled_collision_keeps_the_only_remaining_independent_pair() {
    use otspot_num::linalg::ruiz::RuizScaler;
    // In exact input coordinates subtracting the first two equations
    // yields 2^-51 y=0. The scaled equations have identical coefficients.
    let raw = problem(
        2,
        &[
            (&[(0, 1.), (1, 3.)], 0., 1.),
            (&[(0, 1.), (1, 3f64.next_up())], 0., 1.),
            (&[(1, 1.)], 0., 1.),
        ],
    );
    let mut scaled = raw.clone();
    for v in scaled.a.values_mut() {
        *v *= 0.1;
    }
    assert_eq!(3f64.next_up() * 0.1, 3. * 0.1);
    let mut first = QpPresolveResult::no_reduction(&scaled);
    let mut scaler = RuizScaler::new(2, 6);
    scaler.e.fill(0.1);
    first.ruiz_scaler = Some(scaler);
    first.rank_source = Some((raw.a, raw.b));
    let after = run_qp_presolve_phase2(first, &SolverOptions::default());
    assert_eq!(after.presolve_status, QpPresolveStatus::Feasible);
    assert_eq!(after.row_map, (0..6).map(Some).collect::<Vec<_>>());
    // (-0.3..., 0.1) cancels both identical rows exactly. Only the
    // explicitly retained y=0 pair excludes it.
    let lhs = after.reduced.a.mat_vec_mul(&[-3. * 0.1, 0.1]).unwrap();
    assert_eq!(lhs[..4], [0.; 4]);
    assert!(lhs[4] > 0.);
}

#[test]
fn scaled_underflow_cannot_erase_a_surviving_pivot_after_rank_reduction() {
    // x=0, 4x+2^-1074 y=0 imply y=0. Multiplying the second equation by
    // 1/4 would make (0,1) feasible after removing the explicit y=0 pair.
    let mut p = problem(
        2,
        &[
            (&[(0, 1.)], 0., 1.),
            (&[(0, 4.), (1, 1.)], 0., 1.),
            (&[(1, 1.)], 0., 1.),
        ],
    );
    let tiny = f64::from_bits(1);
    p.a.values_mut()[4..6].copy_from_slice(&[tiny, -tiny]);
    let opts = SolverOptions {
        presolve_max_pass: 0,
        use_ruiz_scaling: false,
        ..Default::default()
    };
    let first = crate::presolve::run_qp_presolve_phase1(&p, &opts);
    let after = run_qp_presolve_phase2(first, &opts);
    assert_eq!(after.presolve_status, QpPresolveStatus::Feasible);
    assert_eq!(
        after.row_map,
        [Some(0), Some(1), Some(2), Some(3), None, None]
    );
    let lhs = after.reduced.a.mat_vec_mul(&[0., 1.]).unwrap();
    assert_eq!(lhs, [0., 0., tiny, -tiny]);
}

#[test]
fn scaled_reentry_after_interruption_has_no_reusable_raw_witness() {
    let row = &[(0, 3.), (1, 1.)][..];
    let p = problem(2, &[(row, 1., 1.); 3]);
    let opts = SolverOptions {
        presolve_max_pass: 0,
        ..Default::default()
    };
    let first = crate::presolve::run_qp_presolve_phase1(&p, &opts);
    assert!(first.rank_source.is_some() && first.ruiz_scaler.is_some());
    let original = first.reduced.a.values().to_vec();
    let cancelled = SolverOptions {
        cancel_flag: Some(std::sync::Arc::new(AtomicBool::new(true))),
        ..opts.clone()
    };
    let stopped = run_qp_presolve_phase2(first, &cancelled);
    assert!(stopped.rank_source.is_none());
    let retry = run_qp_presolve_phase2(stopped, &opts);
    assert_eq!(retry.reduced.a.values(), original);
    assert_eq!(retry.row_map, (0..6).map(Some).collect::<Vec<_>>());
}

#[test]
fn scaled_only_rhs_contradiction_cannot_prove_raw_infeasibility() {
    use otspot_num::linalg::ruiz::RuizScaler;
    // Raw: x=3 twice. Binary64 round(0.1 * 3) differs from exact 3/1 * binary64(0.1).
    let raw = problem(1, &[(&[(0, 1.)][..], 3., 1.); 2]);
    let mut scaled = raw.clone();
    for v in &mut scaled.a.values_mut()[2..] {
        *v *= 0.1;
    }
    for rhs in &mut scaled.b[2..] {
        *rhs *= 0.1;
    }
    let mut first = QpPresolveResult::no_reduction(&scaled);
    let mut scaler = RuizScaler::new(1, 4);
    scaler.e[2..].fill(0.1);
    first.ruiz_scaler = Some(scaler);
    first.rank_source = Some((raw.a, raw.b));
    let after = run_qp_presolve_phase2(first, &SolverOptions::default());
    assert_eq!(after.presolve_status, QpPresolveStatus::Feasible);
    assert_eq!(after.row_map, [Some(0), Some(1), Some(2), Some(3)]);
}

#[test]
fn scaled_rhs_underflow_rejects_the_whole_row_scale() {
    // 4x=2^-1074 and its duplicate cannot be replaced with x=0.
    let tiny = f64::from_bits(1);
    let p = problem(1, &[(&[(0, 4.)][..], tiny, 1.); 2]);
    let after = run_qp_presolve_phase2(
        QpPresolveResult::no_reduction(&p),
        &SolverOptions::default(),
    );
    assert_eq!(after.row_map, [Some(0), Some(1), None, None]);
    assert_eq!(after.reduced.a.values(), [4., -4.]);
    assert_eq!(after.reduced.b, [tiny, -tiny]);
}

#[test]
fn scaled_rows_without_rank_deletions_keep_nonzero_rhs_and_coefficients() {
    let tiny = f64::from_bits(1);
    let mut p = problem(2, &[(&[(0, 4.), (1, 1.)], 0., 1.), (&[(0, 4.)], tiny, 1.)]);
    p.a.values_mut()[4..6].copy_from_slice(&[tiny, -tiny]);
    let after = run_qp_presolve_phase2(
        QpPresolveResult::no_reduction(&p),
        &SolverOptions::default(),
    );
    assert_eq!(after.reduced.a.values(), p.a.values());
    assert_eq!(after.reduced.b, p.b);
    assert!(after.postsolve_stack.steps.is_empty());
}

#[test]
fn no_deletion_preconditioner_preserves_distinct_equations() {
    // Multiplication by 0.1 collapses the two y coefficients. Subtracting
    // the original equalities forces y=0, so (-0.300...,1) must fail.
    let near = 3f64.next_up();
    assert_eq!(3. * 0.1, near * 0.1);
    let p = problem(
        2,
        &[
            (&[(0, 10.), (1, 3.)], 0., 1.),
            (&[(0, 10.), (1, near)], 0., 1.),
        ],
    );
    let after = run_qp_presolve_phase2(
        QpPresolveResult::no_reduction(&p),
        &SolverOptions::default(),
    );
    assert_eq!(after.row_map, [Some(0), Some(1), Some(2), Some(3)]);
    let lhs = after.reduced.a.mat_vec_mul(&[-3. * 0.1, 1.]).unwrap();
    assert!(lhs.iter().any(|&v| v > 0.));
}

#[test]
fn no_deletion_preconditioner_verifies_rhs_ratio() {
    // The same coefficient ratio check must include the RHS. The point
    // x=0.1*3 exceeds the exact bound 3/10.
    let p = problem(1, &[(&[(0, 10.)], 3., 1.)]);
    let after = run_qp_presolve_phase2(
        QpPresolveResult::no_reduction(&p),
        &SolverOptions::default(),
    );
    let lhs = after.reduced.a.mat_vec_mul(&[0.1 * 3.]).unwrap();
    assert!(lhs[0] > after.reduced.b[0]);
}

#[test]
fn changed_opposite_partner_cannot_delete_half_a_pair() {
    use otspot_num::linalg::ruiz::RuizScaler;
    // Raw pairs: (0,1),(2,3). Scaling only row 3 perturbs its ratio
    // and changes the second pair to (2,4). Neither half can be committed.
    let raw = QpProblem::new_all_le(
        CscMatrix::new(1, 1),
        vec![0.],
        CscMatrix::from_raw_parts(
            5,
            1,
            vec![0, 5],
            vec![0, 1, 2, 3, 4],
            vec![3., -3., 3., -3., -3.],
        ),
        vec![1., -1., 1., -1., -1.],
        vec![(f64::NEG_INFINITY, f64::INFINITY)],
    )
    .unwrap();
    let mut scaled = raw.clone();
    scaled.a.values_mut()[3] *= 0.1;
    scaled.b[3] *= 0.1;
    let mut scaler = RuizScaler::new(1, 5);
    scaler.e[3] = 0.1;
    let mut first = QpPresolveResult::no_reduction(&scaled);
    first.ruiz_scaler = Some(scaler);
    first.rank_source = Some((raw.a, raw.b));
    let after = run_qp_presolve_phase2(first, &SolverOptions::default());
    assert_eq!(after.row_map, (0..5).map(Some).collect::<Vec<_>>());
    assert!(!after.was_reduced);
}

#[test]
fn rank_proof_honors_parent_memory_before_removing_rows() {
    let row = &[(0, 1.)][..];
    let p = problem(1, &[(row, 1., 1.); 3]);
    for bytes in [0, 1 << 20] {
        let parent = otspot_num::SolveContext::root(
            otspot_num::ScopeBudget::new().with_memory_limit_bytes(bytes),
        );
        let opts = SolverOptions::default().with_context(&parent).unwrap();
        let mut removed = [false; 6];
        assert!(equality_constraint_qr(&p, &mut removed, &opts));
        assert_eq!(
            removed.iter().filter(|&&b| b).count(),
            if bytes == 0 { 0 } else { 4 }
        );
        assert_eq!(parent.memory_peak_bytes() > 0, bytes > 0);
        assert_eq!(parent.memory_used_bytes(), 0);
        assert!(parent.check().is_ok());
    }
}
