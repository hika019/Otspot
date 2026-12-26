use super::*;
use otspot_num::sparse::CscMatrix;

// min x²/2 - 2x = (x-2)²/2 - 2, with no rows or finite bounds.
fn quadratic() -> QpProblem {
    QpProblem::new_all_le(
        CscMatrix::identity(1),
        vec![-2.],
        CscMatrix::new(0, 1),
        vec![],
        vec![(f64::NEG_INFINITY, f64::INFINITY)],
    )
    .unwrap()
}

fn view(p: &QpProblem) -> ProblemView<'_> {
    ProblemView {
        q: &p.q,
        a: &p.a,
        b: &p.b,
        c: &p.c,
        bounds: &p.bounds,
        constraint_types: &p.constraint_types,
        eliminated_cols: &[],
    }
}

fn clean() -> IpmOutcome {
    IpmOutcome {
        solution: vec![2.],
        objective: -2.,
        kkt_residual_rel: 0.,
        primal_residual_rel: 0.,
        bound_violation: 0.,
        complementarity_residual_rel: 0.,
        duality_gap_rel: 0.,
        termination: IpmTermination::Converged,
        ..IpmOutcome::empty()
    }
}

fn publish(out: IpmOutcome, cancelled: bool) -> SolverResult {
    finalize_outcome(out, 1e-6, 1, None, cancelled, &view(&quadratic()))
}

#[test]
fn structural_channel_cannot_mint_an_optimal_status() {
    for status in [SolveStatus::Optimal, SolveStatus::LocallyOptimal] {
        let forged = IpmOutcome {
            infeasibility_status: Some(status),
            infeasibility_proven: true,
            ..IpmOutcome::empty()
        };
        assert!(!infeasibility_is_final(&forged));
        assert_eq!(publish(forged, false).status, SolveStatus::NumericalError);
    }
}

#[test]
fn nonfinite_objective_cannot_reuse_clean_residuals() {
    for objective in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let broken = IpmOutcome {
            objective,
            ..clean()
        };
        assert!(!outcome_proves_optimal(&broken, &view(&quadratic()), 1e-6));
        assert_eq!(publish(broken, false).status, SolveStatus::NumericalError);
    }
}

#[test]
fn failed_recovery_cannot_publish_a_reduced_vector() {
    let broken = IpmOutcome {
        solution: vec![2., 0.],
        ..clean()
    };
    let result = publish(broken, false);
    assert_eq!(result.status, SolveStatus::NumericalError);
    assert!(result.solution.is_empty());
}

#[test]
fn real_presolve_recovers_fixed_variable_before_publishing_qp_optimum() {
    let problem = QpProblem::new_all_le(
        CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1., 2.], 2, 2).unwrap(),
        vec![-2., -6.],
        CscMatrix::new(0, 2),
        vec![],
        vec![(1., 1.), (f64::NEG_INFINITY, f64::INFINITY)],
    )
    .unwrap();
    let options = SolverOptions {
        presolve: true,
        ..SolverOptions::default()
    };
    let result = solve_ipm(&problem, &options);
    assert_eq!(result.status, SolveStatus::Optimal, "{result:?}");
    assert_eq!(result.solution[0], 1.);
    assert!((result.solution[1] - 3.).abs() <= 1e-6);
    assert!((result.objective + 10.5).abs() <= 1e-6);
}

#[test]
fn changing_a_recovered_iterate_requires_fresh_original_kkt_checks() {
    let problem = quadratic();
    let view = view(&problem);
    let mut out = clean();
    let proof = Recovered::new(&out, &view, 1e-6).unwrap().assess();
    let Assessment::Verified(proof) = proof else {
        panic!("x=2 solves x-2=0")
    };
    assert_eq!(proof.status(), SolveStatus::Optimal);

    // Preserve every cached residual and inner convergence flag. At x=1 the
    // true gradient is -1, so the iterate can be retained but never certified.
    out.solution[0] = 1.;
    out.objective = -1.5;
    assert!(matches!(
        Recovered::new(&out, &view, 1e-6).unwrap().assess(),
        Assessment::Rejected
    ));
    let retained = publish(out, false);
    assert_eq!(retained.status, SolveStatus::SuboptimalSolution);
    assert_eq!(retained.solution, [1.]);
    assert_eq!(retained.objective, -1.5);

    let local = IpmOutcome {
        is_locally_optimal: true,
        ..clean()
    };
    assert_eq!(publish(local, false).status, SolveStatus::LocallyOptimal);
}

#[test]
fn score_alone_does_not_promote_a_timed_out_candidate() {
    let out = IpmOutcome {
        kkt_residual_rel: 1.,
        ..clean()
    };
    let p = quadratic();
    assert_eq!(outcome_certificate_score(&out, &view(&p), 1e-6), 0.);
    assert!(!retry_accepts(&out, &view(&p), 1e-6, None));
    let result = publish(out, true);
    assert_eq!(result.status, SolveStatus::Timeout);
    assert_eq!(result.solution, [2.]);
    assert_eq!(result.objective, -2.);
    let stopped = IpmOutcome {
        termination: IpmTermination::ResourceExhausted,
        ..clean()
    };
    assert!(!retry_accepts(&stopped, &view(&p), 1e-6, None));
    assert_eq!(
        publish(stopped.clone(), false).status,
        SolveStatus::ResourceExhausted
    );
    assert_eq!(publish(stopped, true).status, SolveStatus::Timeout);
}

#[test]
fn retry_and_extension_verify_the_same_recovered_problem() {
    fn runner(
        _: &QpProblem,
        _: &QpPresolveResult,
        opts: &SolverOptions,
        user_eps: f64,
    ) -> IpmOutcome {
        assert_eq!(user_eps, 1e-6);
        if opts.ipm.max_iter > MAX_ITER_PER_ATTEMPT {
            return clean();
        }
        // At x=1, perfect cached metrics cannot stop the ladder. Only the
        // extension gets the remaining (uncapped) iteration budget.
        IpmOutcome {
            solution: vec![1.],
            objective: -1.5,
            iterations: opts.ipm.max_iter,
            termination: IpmTermination::IterationLimit,
            ..clean()
        }
    }
    let mut options = SolverOptions {
        presolve: false,
        use_ruiz_scaling: false,
        deadline: Some(Instant::now() + std::time::Duration::from_secs(60)),
        ..SolverOptions::default()
    };
    options.ipm.eps = 1e-6;
    options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 20;
    let ((result, _), diag) = crate::qp::diagnostics::capture_diagnostics(|| {
        solve_ipm_with_runner(&quadratic(), &options, runner)
    });
    let (last, retries) = diag.attempts.split_last().unwrap();
    assert!(retries.len() >= 2);
    assert!(retries
        .iter()
        .all(|a| a.kind == AttemptKind::Ladder && !a.published));
    assert_eq!(last.kind, AttemptKind::Extension);
    assert!(last.published);
    assert_eq!(result.status, SolveStatus::Optimal);
    assert_eq!(result.solution, [2.]);
    assert_eq!(result.objective, -2.);
}

#[test]
fn structural_proofs_cannot_cross_verdict_or_stop_boundaries() {
    for status in [SolveStatus::Infeasible, SolveStatus::Unbounded] {
        let claim = IpmOutcome::infeasibility(status.clone());
        assert_eq!(
            publish(claim.clone(), false).status,
            SolveStatus::NumericalError
        );
        let proven = IpmOutcome {
            infeasibility_proven: true,
            ..claim
        };
        let result = publish(proven.clone(), false);
        assert_eq!(result.status, status);
        assert_eq!(
            result.stats.unbounded_ray_certified,
            status == SolveStatus::Unbounded
        );
        assert_eq!(
            result.stats.infeasible_farkas_certified,
            status == SolveStatus::Infeasible
        );
        let stopped = publish(proven, true);
        assert_eq!(stopped.status, SolveStatus::Timeout);
        assert!(
            !stopped.stats.unbounded_ray_certified && !stopped.stats.infeasible_farkas_certified
        );
    }
}

#[test]
fn rejected_postsolve_cannot_displace_a_finite_diagnostic_candidate() {
    fn runner(_: &QpProblem, _: &QpPresolveResult, _: &SolverOptions, _: f64) -> IpmOutcome {
        thread_local! {static CALLS: Cell<usize> = const { Cell::new(0) };}
        let call = CALLS.replace(CALLS.get() + 1);
        if call == 0 {
            return IpmOutcome {
                solution: vec![1.],
                objective: -1.5,
                ..clean()
            };
        }
        IpmOutcome {
            solution: vec![2., 0.],
            ..clean()
        }
    }
    let opts = SolverOptions {
        presolve: false,
        use_ruiz_scaling: false,
        ..SolverOptions::default()
    };
    let ((result, _), diag) = crate::qp::diagnostics::capture_diagnostics(|| {
        solve_ipm_with_runner(&quadratic(), &opts, runner)
    });
    assert!(diag.attempts.len() > 1);
    assert!(diag.attempts[0].published);
    assert_eq!(result.status, SolveStatus::SuboptimalSolution);
    assert_eq!(result.solution, [1.]);
    assert_eq!(result.objective, -1.5);
}

#[test]
fn cached_zero_gap_cannot_prove_a_flat_quadratic() {
    let mut p = quadratic();
    p.q.values_mut()[0] = 1e-14;
    p.c[0] = 0.;
    // Qx=1e-7 satisfies loose stationarity. The objectives are +1/2
    // and -1/2, hence the independently known relative gap is one.
    let candidate = IpmOutcome {
        solution: vec![1e7],
        objective: 0.5,
        ..clean()
    };
    let v = view(&p);
    assert!(!retry_accepts(&candidate, &v, 1e-6, None));
    let result = finalize_outcome(candidate, 1e-6, 1, None, false, &v);
    assert_eq!(result.status, SolveStatus::SuboptimalSolution);
    assert_eq!(result.solution, [1e7]);
}

#[test]
fn malformed_dual_layout_cannot_win_by_nan_score_or_objective() {
    let p = quadratic();
    let v = view(&p);
    for (dual_solution, bound_duals) in [(vec![0.], vec![]), (vec![], vec![0.])] {
        let malformed = IpmOutcome {
            dual_solution,
            bound_duals,
            objective: -3.,
            ..clean()
        };
        assert!(outcome_certificate_score(&malformed, &v, 1e-6).is_infinite());
        assert!(!outcome_is_better_candidate(&malformed, &clean(), &v, 1e-6));
        assert!(!retry_accepts(&malformed, &v, 1e-6, None));
    }
}

#[test]
fn cancellation_discards_a_malformed_nonempty_iterate_without_claiming_failure() {
    for out in [
        IpmOutcome {
            solution: vec![f64::NAN],
            ..clean()
        },
        IpmOutcome {
            solution: vec![2., 0.],
            ..clean()
        },
    ] {
        let cancelled = publish(out.clone(), true);
        let expired = finalize_outcome(
            out,
            1e-6,
            1,
            Some(Instant::now()),
            false,
            &view(&quadratic()),
        );
        for result in [cancelled, expired] {
            assert_eq!(result.status, SolveStatus::Timeout);
            assert!(
                result.solution.is_empty()
                    && result.dual_solution.is_empty()
                    && result.bound_duals.is_empty()
            );
        }
    }
}

#[test]
fn missing_dual_keeps_only_the_finite_primal_as_a_diagnostic() {
    let mut p = quadratic();
    p.bounds[0] = (0., f64::INFINITY);
    let out = clean();
    let v = view(&p);
    assert!(outcome_certificate_score(&out, &v, 1e-6).is_infinite());
    assert!(!retry_accepts(&out, &v, 1e-6, None));
    for (cancelled, expected) in [
        (false, SolveStatus::SuboptimalSolution),
        (true, SolveStatus::Timeout),
    ] {
        let result = finalize_outcome(out.clone(), 1e-6, 1, None, cancelled, &v);
        assert_eq!(result.status, expected);
        assert_eq!(result.solution, [2.]);
        assert_eq!(result.objective, -2.);
        assert!(result.dual_solution.is_empty() && result.bound_duals.is_empty());
    }
}

#[test]
fn unusable_primal_cannot_outbid_a_missing_dual_at_infinite_score() {
    let mut p = quadratic();
    p.bounds[0] = (0., f64::INFINITY);
    let v = view(&p);
    let missing_dual = clean();
    let unrecovered = IpmOutcome {
        solution: vec![2., 0.],
        objective: -3.,
        ..clean()
    };
    for compare in [outcome_is_better_candidate, fallback_can_replace_unproven] {
        assert!(!compare(&unrecovered, &missing_dual, &v, 1e-6));
        assert!(compare(&missing_dual, &unrecovered, &v, 1e-6));
    }
}

// Eliminate w=1-s*x. The objective becomes (s*x)^2+v*x-1/2.
// Its minimum is -1/2-v²/(4s²) at x=-v/(2s²), w=1+v/(2s)>0.
#[test]
fn q_diagonal_optimal_requires_original_stationarity() {
    for presolve in [true, false] {
        for power in (10..=45).step_by(5) {
            for v in [0., 1., -1., 1e-4] {
                check_original_stationarity(presolve, 2f64.powi(power), v);
            }
        }
    }
}

fn check_original_stationarity(presolve: bool, s: f64, v: f64) {
    let mut options = SolverOptions {
        presolve,
        ..SolverOptions::default()
    };
    let eps = 1e-6;
    options.ipm.eps = eps;
    let problem = QpProblem::new(
        CscMatrix::from_triplets(&[0, 1], &[0, 1], &[s * s, 1.], 2, 2).unwrap(),
        vec![v, -1.],
        CscMatrix::from_triplets(&[0, 0], &[0, 1], &[s, 1.], 1, 2).unwrap(),
        vec![1.],
        vec![(f64::NEG_INFINITY, f64::INFINITY), (0., f64::INFINITY)],
        vec![crate::problem::ConstraintType::Eq],
    )
    .unwrap();
    let result = crate::qp::solve_qp_with(&problem, &options);
    assert_eq!(result.status, SolveStatus::Optimal, "{presolve}, {s}, {v}");
    let x = result.solution[0];
    let w = result.solution[1];
    let y = result.dual_solution[0];
    let z = result.bound_duals[0];
    let half_quad = ((s * x).powi(2) + w * w) / 2.;
    let primal = half_quad + v * x - w;
    assert!((s * x + w - 1.).abs() <= eps && w >= 0.);
    assert!(z >= -eps && (w * z).abs() <= eps);
    assert!((primal - result.objective).abs() <= eps);
    assert!((primal + 0.5 + v * v / (4. * s * s)).abs() <= eps);
    assert!((primal + half_quad + y).abs() <= eps);
    assert!((w - 1. + y - z).abs() <= eps);
    let original =
        (s * s * x + v + s * y).abs() / (1. + (s * s * x).abs() + v.abs() + (s * y).abs());
    assert!(
        original <= eps,
        "{presolve}, s={s}, v={v}, original={original:e}"
    );
}

#[test]
fn failed_unscaled_dual_repair_keeps_the_candidate_without_proof() {
    let problem = QpProblem::new(
        CscMatrix::identity(1),
        vec![-2.],
        CscMatrix::identity(1),
        vec![2.],
        vec![(f64::NEG_INFINITY, f64::INFINITY)],
        vec![crate::problem::ConstraintType::Eq],
    )
    .unwrap();
    // With x=2+1e-4, y=-1e-4 fixes stationarity but cannot restore x=2.
    let mut options = SolverOptions::default();
    options.ipm.eps = 1e-6;
    for status in [
        SolveStatus::Optimal,
        SolveStatus::LocallyOptimal,
        SolveStatus::SuboptimalSolution,
    ] {
        let candidate = SolverResult {
            status,
            solution: vec![2.0001],
            dual_solution: vec![0.],
            objective: -2. + 5e-9,
            ..Default::default()
        };
        let result = verification::verify_unscaled(candidate, &problem, &[], &options.for_solve());
        assert_eq!(result.status, SolveStatus::Stalled);
        assert_eq!(result.solution, vec![2.0001]);
        assert_eq!(result.dual_solution, vec![0.]);
        assert_eq!(result.objective, -2. + 5e-9);
    }
}

#[test]
fn q_diagonal_scaling_preserves_finite_bound_dual_slots() {
    let problem = QpProblem::new_all_le(
        CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1048576., 1.], 2, 2).unwrap(),
        vec![0., 0.],
        CscMatrix::new(0, 2),
        vec![],
        vec![(0., f64::MAX), (0., 1.)],
    )
    .unwrap();
    // The scaled upper bound MAX * 1024 cannot be represented as a finite f64.
    assert!(try_q_diagonal_scaling(&problem).is_none());
}

#[test]
fn q_diagonal_ray_uses_original_coordinates() {
    // s*x=1. Increasing z along (0,0,1) decreases the objective without
    // changing either the equality or the quadratic term.
    for s in [1024., 2048., 1. / 1024.] {
        let problem = QpProblem::new(
            CscMatrix::from_triplets(&[0, 1], &[0, 1], &[s * s, 1.], 3, 3).unwrap(),
            vec![0., 0., -5e-8],
            CscMatrix::from_triplets(&[0], &[0], &[s], 1, 3).unwrap(),
            vec![1.],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 3],
            vec![crate::problem::ConstraintType::Eq],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve: false,
            ..Default::default()
        };
        options.ipm.eps = 1e-8;
        let result = solve_ipm(&problem, &options);
        assert_eq!(result.status, SolveStatus::Unbounded);
        assert!(result.stats.unbounded_ray_certified && result.solution.is_empty());
        let ray = result.ray_certificate.unwrap();
        assert!((s * ray.base_point[0] - 1.).abs() < 1e-12, "{s}: {ray:?}");
        assert!(ray.direction[2] > 0.);
        assert!((s * s * ray.direction[0]).abs() < 1e-12 && ray.direction[1].abs() < 1e-12);
    }
}

#[test]
fn q_diagonal_rejection_preserves_the_parent_stop() {
    use otspot_num::{ScopeBudget, SolveContext};
    let problem = quadratic();
    for cancel in [false, true] {
        let parent = SolveContext::root(ScopeBudget::new().with_work_limit(1));
        let opts = SolverOptions::default().with_context(&parent).unwrap();
        parent.charge_work(1).unwrap();
        if cancel {
            parent.cancel();
        }
        // The gradient at the restored point is 1e-4, outside tolerance.
        let point = SolverResult {
            status: SolveStatus::Optimal,
            solution: vec![2.0001],
            objective: -2. + 5e-9,
            ..Default::default()
        };
        let result = verification::verify_unscaled(point, &problem, &[], &opts);
        let expected = if cancel {
            SolveStatus::Timeout
        } else {
            SolveStatus::MaxIterations
        };
        assert_eq!(result.status, expected);
        assert_eq!(result.stats.deadline_triggered, cancel);
        assert_eq!(result.solution, vec![2.0001]);
        assert_eq!(result.objective, -2. + 5e-9);
        assert!(result.opt_cert.is_none());
        assert_eq!(parent.remaining_work(), Some(0));
    }
}
