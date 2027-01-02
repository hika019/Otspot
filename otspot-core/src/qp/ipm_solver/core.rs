//! IPM 数値カーネル + 後処理 (Ruiz unscale, postsolve, bound clip, 元空間 KKT)。
//! IpmOutcome は元空間の解と残差のみ持ち、satisfies_eps(user_eps) は常に元空間判定。

mod duality_gap;
mod eps_tighten;
mod post_processing;
mod postsolve_dual;
mod warm_start;
mod working_set;

use super::kkt::{
    bound_violation, complementarity_componentwise_rel, complementarity_residual_rel,
    kkt_residual_rel, primal_residual_rel,
};
use super::outcome::{IpmOutcome, IpmTermination, ProblemView};
use crate::options::SolverOptions;
use crate::presolve::{postsolve_qp_with_dual_recovery, QpPresolveResult};
use crate::problem::{SolveStatus, TimingBreakdown};
use crate::qp::diagnostics::{with_ippmm_sink, PostsolveStage};
use crate::qp::problem::QpProblem;
use crate::tolerances::any_nonfinite;

pub(crate) use duality_gap::compute_duality_gap_rel;
pub(super) use duality_gap::gap_from_view;
use eps_tighten::tighten_ipm_eps_for_presolve_scale;
use post_processing::{
    allow_primal_projection, cleanup_inactive_dual_complementarity, kkt_already_passes,
    refine_krylov_and_projection, refine_post_processing,
};
use postsolve_dual::{refine_postsolve_dual_lsq, refine_postsolve_recovery};
use warm_start::translate_warm_start_for_presolve;

pub type InnerSolver = fn(&QpProblem, &SolverOptions) -> crate::problem::SolverResult;

/// 1 回の IPPMM 呼出 + 後処理。元空間の解と残差を返す。
///
/// Returns an [`IpmOutcome`] with `numerical_failure = true` immediately if
/// `opts` fails validation (negative timeout, zero threads, etc.).
pub fn run_ipm(
    orig_problem: &QpProblem,
    presolve_result: &QpPresolveResult,
    opts: &SolverOptions,
) -> IpmOutcome {
    run_ipm_with_user_eps(orig_problem, presolve_result, opts, opts.ipm_eps())
}

pub(super) fn run_ipm_with_user_eps(
    orig_problem: &QpProblem,
    presolve_result: &QpPresolveResult,
    opts: &SolverOptions,
    user_eps: f64,
) -> IpmOutcome {
    if opts.validate().is_err() {
        return IpmOutcome {
            numerical_failure: true,
            ..IpmOutcome::empty()
        };
    }
    run_ipm_with(
        orig_problem,
        presolve_result,
        opts,
        user_eps,
        crate::qp::ipm_core::solve_qp_ippmm,
    )
}

fn run_ipm_with(
    orig_problem: &QpProblem,
    presolve_result: &QpPresolveResult,
    opts: &SolverOptions,
    user_eps: f64,
    inner_solver: InnerSolver,
) -> IpmOutcome {
    let scoped = opts.for_solve();
    let opts = scoped.as_ref();
    let reduced = &presolve_result.reduced;
    let lp_crossover_will_certify = orig_problem.is_zero_q();

    // 診断: postsolve / verification の時間を attempt sink の排他的 bucket へ
    // 各 stage 完了時に積む。early return (dims mismatch など) までに走った
    // stage 分は失われない。
    let sink_postsolve = |stage, us| with_ippmm_sink(|s| s.record_postsolve(stage, us));
    let sink_verify = |us: u64| with_ippmm_sink(|s| s.verification_us += us);

    let mut opts_for_ipm = tighten_ipm_eps_for_presolve_scale(opts, presolve_result);
    translate_warm_start_for_presolve(&mut opts_for_ipm, presolve_result, reduced);

    let mut result = inner_solver(reduced, &opts_for_ipm);
    // A worker stopped before producing a point has nothing to postsolve.
    let stop = match result.status {
        SolveStatus::ResourceExhausted => Some(IpmTermination::ResourceExhausted),
        SolveStatus::Timeout if result.solution.is_empty() => Some(IpmTermination::Deadline),
        _ => None,
    };
    if let Some(termination) = stop {
        return IpmOutcome {
            termination,
            iterations: result.iterations,
            ..IpmOutcome::empty()
        };
    }

    // 確定的 Infeasible/Unbounded/NonConvex は outcome に保持して Timeout 隠蔽を避ける。
    if structural_infeasibility(&result.status) {
        return infeasibility_outcome(result, presolve_result);
    }

    // 不定 Q + 慣性修正 IPM 収束時は LocallyOptimal フラグを保持。
    // 後処理は Optimal と同パスで行うため一旦 Optimal に昇格。
    let is_locally_optimal = result.status == SolveStatus::LocallyOptimal;
    if is_locally_optimal {
        debug_assert!(
            !result.solution.is_empty(),
            "LocallyOptimal promotion requires a non-empty solution (IPM convergence invariant)"
        );
        result.status = SolveStatus::Optimal;
    }

    // 内部 IPM の終端条件を status から写像する (以後 status は後処理用に書き換わる)。
    // Infeasible/Unbounded/NonConvex は上で return 済み、NumericalError は下の
    // invalid 分岐が拾うため、ここに来る status は収束 / stall / 予算枯渇 / deadline。
    let termination = match result.status {
        SolveStatus::Optimal => IpmTermination::Converged,
        SolveStatus::MaxIterations => IpmTermination::IterationLimit,
        SolveStatus::Timeout => IpmTermination::Deadline,
        _ => IpmTermination::Stalled,
    };

    // n_reduced==0: presolve が全変数を除去した場合。solve_unconstrained は
    // solution=vec![] を返すが、これは正常 (postsolve が元空間を復元する)。
    // is_empty() / any(!finite()) を n_reduced>0 の場合のみ適用する。
    let n_reduced = reduced.num_vars;
    let invalid = matches!(result.status, SolveStatus::NumericalError)
        || (n_reduced > 0 && (result.solution.is_empty() || any_nonfinite(&result.solution)));
    if invalid {
        return IpmOutcome {
            numerical_failure: true,
            iterations: result.iterations,
            timing: result.timing_breakdown,
            termination,
            ..IpmOutcome::empty()
        };
    }

    // dual の LSQ refine は元空間に戻してから行う。scaled 空間で LSQ を回すと L2 ノルム
    // 最小化が scaled 残差分布に過剰適合し、unscale 後に元空間残差が悪化することがある。
    if let Some(scaler) = &presolve_result.ruiz_scaler {
        let (x, y) = scaler.unscale_solution(&result.solution, &result.dual_solution);
        result.solution = x;
        result.dual_solution = y;
        result.bound_duals = scaler.unscale_bound_duals(&result.bound_duals, &reduced.bounds);
    }

    // postsolve: reduced 空間 → 元問題空間。eliminated 行 / 固定変数の dual 復元込み。
    let t_postsolve_map = std::time::Instant::now();
    let mut final_sol = postsolve_qp_with_dual_recovery(presolve_result, &result, orig_problem);

    if presolve_result.was_reduced {
        final_sol.bound_duals = crate::qp::remap_bound_duals_to_orig(
            presolve_result,
            &orig_problem.bounds,
            &final_sol.bound_duals,
        );
    }
    let postsolve_map_us = t_postsolve_map.elapsed().as_micros() as u64;
    sink_postsolve(PostsolveStage::Map, postsolve_map_us);
    if final_sol.solution.len() != orig_problem.num_vars {
        return IpmOutcome {
            solution: Vec::new(),
            dual_solution: Vec::new(),
            bound_duals: Vec::new(),
            objective: f64::INFINITY,
            iterations: result.iterations,
            kkt_residual_rel: f64::INFINITY,
            primal_residual_rel: f64::INFINITY,
            bound_violation: f64::INFINITY,
            complementarity_residual_rel: f64::INFINITY,
            duality_gap_rel: f64::INFINITY,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: result.timing_breakdown,
            termination,
        };
    }

    let postsolve_refinement = refine_postsolve_solution(
        &PostsolveContext {
            orig_problem,
            presolve_result,
            opts,
            user_eps,
            lp_crossover_will_certify,
        },
        &result,
        &mut final_sol,
    );
    let PostsolveRefinement {
        eliminated_cols,
        postsolve_lsq_us,
        postsolve_recovery_us,
        postsolve_refine_us,
        postsolve_krylov_ir_us,
        krylov_ir_skipped,
    } = postsolve_refinement;

    // 診断: 元空間残差・gap・objective の再計算は「検証」であり attempt の
    // verification bucket (refine の改善操作ではない)。
    let t_verify_final = std::time::Instant::now();
    let view = ProblemView {
        q: &orig_problem.q,
        a: &orig_problem.a,
        c: &orig_problem.c,
        b: &orig_problem.b,
        bounds: &orig_problem.bounds,
        constraint_types: &orig_problem.constraint_types,
        eliminated_cols: &eliminated_cols,
    };
    let kkt_out = kkt_residual_rel(
        &view,
        &final_sol.solution,
        &final_sol.dual_solution,
        &final_sol.bound_duals,
    );

    let pres = primal_residual_rel(&view, &final_sol.solution);
    let bv = bound_violation(orig_problem.bounds.as_slice(), &final_sol.solution);
    let comp = complementarity_residual_rel(
        &view,
        &final_sol.solution,
        &final_sol.dual_solution,
        &final_sol.bound_duals,
    )
    .max(complementarity_componentwise_rel(
        &view,
        &final_sol.solution,
        &final_sol.dual_solution,
        &final_sol.bound_duals,
    ));
    let dual_gap = compute_duality_gap_rel(orig_problem, &final_sol);

    // Invariant: 報告 objective は返却 x で計算。post-processing 後の整合性を保証。
    let objective_recomputed = recompute_objective(orig_problem, &final_sol.solution);
    sink_verify(t_verify_final.elapsed().as_micros() as u64);
    // IPM inner solver が収集した KKT timing に postsolve timing を合算。
    let ipm_base = result.timing_breakdown.unwrap_or_default();
    let postsolve_total_us = postsolve_map_us
        + postsolve_lsq_us
        + postsolve_recovery_us
        + postsolve_refine_us
        + postsolve_krylov_ir_us;
    let combined_timing = TimingBreakdown {
        postsolve_us: postsolve_total_us,
        postsolve_map_us,
        postsolve_lsq_us,
        postsolve_recovery_us,
        postsolve_refine_us,
        postsolve_krylov_ir_us,
        ..ipm_base
    };

    IpmOutcome {
        solution: final_sol.solution,
        dual_solution: final_sol.dual_solution,
        bound_duals: final_sol.bound_duals,
        objective: objective_recomputed,
        iterations: result.iterations,
        kkt_residual_rel: kkt_out,
        primal_residual_rel: pres,
        bound_violation: bv,
        complementarity_residual_rel: comp,
        duality_gap_rel: dual_gap,
        numerical_failure: false,
        infeasibility_status: None,
        infeasibility_proven: false,
        ray_certificate: None,
        is_locally_optimal,
        postsolve_krylov_ir_skipped: krylov_ir_skipped,
        timing: Some(combined_timing),
        termination,
    }
}

struct PostsolveContext<'a> {
    orig_problem: &'a QpProblem,
    presolve_result: &'a QpPresolveResult,
    opts: &'a SolverOptions,
    user_eps: f64,
    lp_crossover_will_certify: bool,
}

struct PostsolveRefinement {
    eliminated_cols: Vec<bool>,
    postsolve_lsq_us: u64,
    postsolve_recovery_us: u64,
    postsolve_refine_us: u64,
    postsolve_krylov_ir_us: u64,
    krylov_ir_skipped: bool,
}

fn refine_postsolve_solution(
    ctx: &PostsolveContext<'_>,
    result: &crate::problem::SolverResult,
    final_sol: &mut crate::problem::SolverResult,
) -> PostsolveRefinement {
    let orig_problem = ctx.orig_problem;
    let presolve_result = ctx.presolve_result;
    let opts = ctx.opts;
    let user_eps = ctx.user_eps;
    let lp_crossover_will_certify = ctx.lp_crossover_will_certify;
    let sink_postsolve = |stage, us| with_ippmm_sink(|s| s.record_postsolve(stage, us));
    let sink_verify = |us: u64| with_ippmm_sink(|s| s.verification_us += us);

    // bounds clip (Ruiz unscale 増幅由来の微小違反補正)
    for (xi, &(lb, ub)) in final_sol
        .solution
        .iter_mut()
        .zip(orig_problem.bounds.iter())
    {
        if lb.is_finite() {
            *xi = xi.max(lb);
        }
        if ub.is_finite() {
            *xi = xi.min(ub);
        }
    }
    // orig 空間の KKT/refine では presolve で削除した列を skip する。
    let eliminated_cols: Vec<bool> = presolve_result
        .col_map
        .iter()
        .map(|c| c.is_none())
        .collect();

    // Preserve an existing full certificate before any dual-only projection.
    let t_joint = std::time::Instant::now();
    let can_polish = !lp_crossover_will_certify
        && result.iterations > 0
        && matches!(result.status, SolveStatus::Optimal | SolveStatus::Stalled)
        && orig_problem.num_constraints > 0
        && orig_problem.q.nnz() > 0
        && allow_primal_projection(orig_problem)
        && !opts.external_stop_requested()
        && working_set::variable_face(orig_problem);
    let recover_duals = !lp_crossover_will_certify
        && presolve_result.was_reduced
        && !presolve_result.postsolve_stack.steps.is_empty();
    let preserve =
        recover_duals && can_polish && working_set::certified(orig_problem, final_sol, user_eps);
    let mut joint_us = t_joint.elapsed().as_micros() as u64;
    // Reduced-space LSQ は元空間残差を悪化させるため、元空間へ戻してから dual を refine。
    let t_lsq = std::time::Instant::now();
    let mut postsolve_recovery_us = 0u64;
    if recover_duals && !preserve {
        refine_postsolve_dual_lsq(orig_problem, final_sol, &eliminated_cols, opts);
        let t_recovery = std::time::Instant::now();
        if result.iterations > 0 {
            refine_postsolve_recovery(
                orig_problem,
                presolve_result,
                &eliminated_cols,
                final_sol,
                opts,
            );
        }
        postsolve_recovery_us = t_recovery.elapsed().as_micros() as u64;
    }
    let postsolve_lsq_us = t_lsq.elapsed().as_micros() as u64 - postsolve_recovery_us;
    sink_postsolve(PostsolveStage::Lsq, postsolve_lsq_us);
    sink_postsolve(PostsolveStage::Recovery, postsolve_recovery_us);

    // Multipliers of eliminated rows determine which bounds are active.
    // Finish recovering them before solving a sequence of face systems.
    if can_polish {
        let start = std::time::Instant::now();
        let certified = preserve || working_set::polish(orig_problem, final_sol, opts, user_eps);
        joint_us += start.elapsed().as_micros() as u64;
        if certified {
            sink_postsolve(PostsolveStage::Refine, joint_us);
            return PostsolveRefinement {
                eliminated_cols,
                postsolve_lsq_us,
                postsolve_recovery_us,
                postsolve_refine_us: joint_us,
                postsolve_krylov_ir_us: 0,
                krylov_ir_skipped: true,
            };
        }
    }
    // Cancel/timeout 前に iterate していない場合、postsolve が独自解を作らない。
    let ipm_made_progress = result.iterations > 0;
    let allow_primal = allow_primal_projection(orig_problem);
    let t_gate1 = std::time::Instant::now();
    let kkt_already_pass = !lp_crossover_will_certify
        && kkt_already_passes(
            orig_problem,
            final_sol,
            &eliminated_cols,
            result.status == SolveStatus::Optimal,
            user_eps,
        );
    sink_verify(t_gate1.elapsed().as_micros() as u64);

    // Stage 1+2 は許容誤差を満たさない解に限って実行し、残差は後で再計算する。
    let t_refine = std::time::Instant::now();
    let kkt_after = if !final_sol.solution.is_empty()
        && orig_problem.num_constraints > 0
        && ipm_made_progress
        && !lp_crossover_will_certify
        && !kkt_already_pass
    {
        Some(refine_post_processing(
            orig_problem,
            final_sol,
            &eliminated_cols,
            opts,
            allow_primal,
        ))
    } else {
        None
    };
    let postsolve_refine_us = joint_us + t_refine.elapsed().as_micros() as u64;
    sink_postsolve(PostsolveStage::Refine, postsolve_refine_us);

    let t_gate2 = std::time::Instant::now();
    let kkt_pass_after_refine = kkt_already_pass
        || (result.status == SolveStatus::Optimal
            && kkt_after.is_some_and(|kkt| {
                let view = ProblemView {
                    eliminated_cols: &eliminated_cols,
                    ..ProblemView::from_problem(orig_problem)
                };
                post_processing::passes_at_stationarity(
                    orig_problem,
                    final_sol,
                    &view,
                    user_eps,
                    kkt,
                )
            }));
    sink_verify(t_gate2.elapsed().as_micros() as u64);

    // 既に許容誤差を満たす解では高コストな saddle-point Krylov IR を省略する。
    let run_krylov_ir = !lp_crossover_will_certify
        && should_run_krylov_ir(ipm_made_progress, kkt_pass_after_refine);
    let t_krylov = std::time::Instant::now();
    if run_krylov_ir {
        refine_krylov_and_projection(
            orig_problem,
            final_sol,
            &eliminated_cols,
            opts,
            allow_primal,
        );
    }
    let postsolve_krylov_ir_us = t_krylov.elapsed().as_micros() as u64;
    sink_postsolve(PostsolveStage::KrylovIr, postsolve_krylov_ir_us);
    let krylov_ir_skipped = ipm_made_progress && !run_krylov_ir;

    // Bound-only QP は慣性修正 delta による stationarity 残差を bound dual で補正する。
    if !final_sol.solution.is_empty() && orig_problem.num_constraints == 0 && ipm_made_progress {
        crate::qp::refit_bound_duals_kkt(orig_problem, final_sol, opts.ipm_eps());
    }
    if ipm_made_progress {
        cleanup_inactive_dual_complementarity(
            orig_problem,
            final_sol,
            &eliminated_cols,
            opts.ipm_eps(),
        );
    }

    PostsolveRefinement {
        eliminated_cols,
        postsolve_lsq_us,
        postsolve_recovery_us,
        postsolve_refine_us,
        postsolve_krylov_ir_us,
        krylov_ir_skipped,
    }
}

fn should_run_krylov_ir(ipm_made_progress: bool, kkt_pass_after_refine: bool) -> bool {
    ipm_made_progress && !kkt_pass_after_refine
}

/// Recomputes `0.5 x^T Q x + c^T x + obj_offset` from the returned solution
/// `x`, so the reported objective stays consistent with post-processing
/// (bound clip, dual refit, Krylov IR, ...) rather than trusting the IPM
/// 内側 IPM が構造判定 (Infeasible / Unbounded / NonConvex) を返したかの述語。
/// 確定応答化するかは `infeasibility_outcome` の proven フラグで決まる。
fn structural_infeasibility(status: &SolveStatus) -> bool {
    matches!(
        status,
        SolveStatus::Infeasible | SolveStatus::Unbounded | SolveStatus::NonConvex(_)
    )
}

/// 構造判定を `IpmOutcome` に変換する。proven (確定判定候補) は内側受理部の
/// 独立 ray / Farkas 検証を通過した判定のみ (`stats.unbounded_ray_certified`
/// = ray / `stats.infeasible_farkas_certified` = Farkas)。NonConvex は慣性
/// 修正による構造的主張であり ray/Farkas 系ではないため検証対象外 = proven
/// として扱う (finalize の ray 検証ゲートは通さない。どちらの証書フラグも
/// 立てない)。
///
/// ray ペイロードの空間ゲート: presolve 縮約や presolve 側 Ruiz が掛かると
/// 検証座標が元空間と異なり、置換変換を跨ぐ回収方向の写像は非自明のため
/// ペイロードを破棄する (判定自体は検証済みで有効)。IPM 側 Ruiz は
/// `scaling.rs::unscale_ipm_result` で元空間へ写像済みなので素通しする。
fn infeasibility_outcome(
    result: crate::problem::SolverResult,
    presolve_result: &QpPresolveResult,
) -> IpmOutcome {
    let proven = match result.status {
        SolveStatus::Unbounded => result.stats.unbounded_ray_certified,
        SolveStatus::Infeasible => result.stats.infeasible_farkas_certified,
        SolveStatus::NonConvex(_) => true,
        _ => false,
    };
    let forward_ray = matches!(result.status, SolveStatus::Unbounded)
        && proven
        && !presolve_result.was_reduced
        && presolve_result.ruiz_scaler.is_none();
    let mut out = IpmOutcome::infeasibility(result.status);
    out.iterations = result.iterations;
    out.timing = result.timing_breakdown;
    out.infeasibility_proven = proven;
    if forward_ray {
        out.ray_certificate = result.ray_certificate;
    }
    out
}

/// inner solver's own last-iterate objective.
fn recompute_objective(orig_problem: &QpProblem, solution: &[f64]) -> f64 {
    let qx = orig_problem.q.mat_vec_mul(solution).expect(
        "q.ncols() == solution.len() == num_vars: QpProblem::new() enforces \
         q.ncols() == num_vars (struct-literal construction bypasses this -- \
         all QpProblem fields are pub); callers must guard solution.len() == \
         num_vars before calling recompute_objective",
    );
    let xqx: f64 = qx.iter().zip(solution.iter()).map(|(&q, &x)| q * x).sum();
    let cx: f64 = orig_problem
        .c
        .iter()
        .zip(solution.iter())
        .map(|(&c, &x)| c * x)
        .sum();
    0.5 * xqx + cx + orig_problem.obj_offset
}

#[cfg(test)]
mod recompute_objective_tests {
    use super::recompute_objective;
    use crate::qp::problem::QpProblem;
    use otspot_num::sparse::CscMatrix;

    /// Constructed via struct literal (bypassing `QpProblem::new()`'s
    /// dimension check, all fields `pub`): `q` is 3x3 but `solution` has 2
    /// entries. Must panic, not silently zero-fill.
    #[test]
    #[should_panic(expected = "q.ncols() == solution.len() == num_vars")]
    fn recompute_objective_panics_on_dimension_mismatch() {
        let problem = QpProblem {
            q: CscMatrix::from_triplets(&[0, 1, 2], &[0, 1, 2], &[1.0, 1.0, 1.0], 3, 3).unwrap(),
            c: vec![0.0, 0.0],
            a: CscMatrix::new(0, 2),
            b: vec![],
            bounds: vec![(0.0, 1.0); 2],
            num_vars: 2,
            num_constraints: 0,
            constraint_types: vec![],
            quadratic_constraints: vec![],
            obj_offset: 0.0,
        };
        let solution = vec![1.0, 2.0];
        let _ = recompute_objective(&problem, &solution);
    }
}

#[cfg(test)]
mod postsolve_krylov_gate_tests {
    use super::should_run_krylov_ir;

    #[test]
    fn krylov_gate_uses_post_refine_pass_state() {
        assert!(
            !should_run_krylov_ir(true, true),
            "once refit/IRLS brings the original-space certificate under eps, \
             Krylov IR must be skipped; using the pre-refine gate here would run it"
        );
        assert!(
            should_run_krylov_ir(true, false),
            "IPM progress plus a still-failing certificate must run Krylov IR"
        );
        assert!(
            !should_run_krylov_ir(false, false),
            "no IPM progress must not let postsolve synthesize a solution"
        );
    }
}

#[cfg(test)]
mod extended_ir_postsolve_path_tests {
    use super::run_ipm_with;
    use crate::options::SolverOptions;
    use crate::presolve::QpPresolveResult;
    use crate::problem::{ConstraintType, SolveStatus, SolverResult};
    use crate::qp::certificate::prove_optimal;
    use crate::qp::ipm_solver::outcome::ProblemView;
    use crate::qp::kkt_resid::dual_sign_violation;
    use crate::qp::problem::QpProblem;
    use otspot_num::sparse::CscMatrix;

    #[test]
    fn cancel_after_worker_admission_returns_no_synthetic_primal() {
        // min x² - 2x has optimum x = 1. No iteration has constructed a point.
        let problem = QpProblem::new_all_le(
            CscMatrix::from_triplets(&[0], &[0], &[2.], 1, 1).unwrap(),
            vec![-2.],
            CscMatrix::new(0, 1),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let parent = otspot_num::SolveContext::root(Default::default());
        let opts = SolverOptions::default().with_context(&parent).unwrap();
        let outcome = run_ipm_with(
            &problem,
            &QpPresolveResult::no_reduction(&problem),
            &opts,
            opts.ipm_eps(),
            |p, o| {
                o.solve_context.as_ref().unwrap().cancel();
                crate::qp::ipm_core::ippmm::solve_ippmm_inner(p, o, o.ipm_eps())
            },
        );
        assert_eq!(outcome.termination, super::IpmTermination::Deadline);
        assert_eq!(outcome.iterations, 0);
        assert!(outcome.solution.is_empty(), "{:?}", outcome.solution);
        assert_eq!(outcome.objective, f64::INFINITY);
        assert!(!outcome.numerical_failure);
    }

    fn stationarity_requires_wrong_sign_le_inner(
        _problem: &QpProblem,
        _opts: &SolverOptions,
    ) -> SolverResult {
        SolverResult {
            status: SolveStatus::Optimal,
            solution: vec![0.0],
            dual_solution: vec![0.0],
            bound_duals: vec![],
            iterations: 1,
            ..Default::default()
        }
    }

    #[test]
    fn extended_ir_postsolve_path_does_not_hide_wrong_sign_dual_from_prove_optimal() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[0.0_f64], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let problem = QpProblem::new(
            q,
            vec![1.0_f64],
            a,
            vec![10.0_f64],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let presolve = QpPresolveResult::no_reduction(&problem);
        let mut opts = SolverOptions::default();
        opts.ipm.eps = 1e-6;
        opts.ipm.extended_ir = true;

        let outcome = run_ipm_with(
            &problem,
            &presolve,
            &opts,
            opts.ipm_eps(),
            stationarity_requires_wrong_sign_le_inner,
        );
        let view = ProblemView::from_problem(&problem);
        let proof = prove_optimal(
            &view,
            &outcome.solution,
            &outcome.dual_solution,
            &outcome.bound_duals,
            outcome.duality_gap_rel,
            opts.ipm_eps(),
        );
        let dsign = dual_sign_violation(
            &problem.constraint_types,
            &outcome.dual_solution,
            &problem.bounds,
            &outcome.bound_duals,
        );

        assert!(
            !outcome.satisfies_eps(opts.ipm_eps()),
            "extended_ir postsolve path must not accept the wrong-sign Le dual candidate as eps-satisfying"
        );
        assert!(
            proof.is_err(),
            "prove_optimal must reject the same postsolve outcome when the certificate is not met"
        );
        assert!(
            dsign <= opts.ipm_eps(),
            "postsolve must preserve dual-sign feasibility instead of trading it for stationarity, dsign={dsign:.3e}"
        );
    }
}

#[cfg(test)]
mod structural_verification_tests {
    use super::*;
    use crate::problem::{RayCertificate, SolveStats, SolverResult};
    use otspot_num::sparse::CscMatrix;

    #[test]
    fn opposite_proof_bits_cannot_certify_a_structural_claim_or_forward_a_ray() {
        let p = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0., f64::INFINITY)],
        )
        .unwrap();
        let pre = QpPresolveResult::no_reduction(&p);
        for status in [
            SolveStatus::Infeasible,
            SolveStatus::Unbounded,
            SolveStatus::NonConvex("indefinite".into()),
        ] {
            for (ray, farkas) in [(false, false), (true, false), (false, true)] {
                let input = SolverResult {
                    status: status.clone(),
                    stats: SolveStats {
                        unbounded_ray_certified: ray,
                        infeasible_farkas_certified: farkas,
                        ..Default::default()
                    },
                    ray_certificate: Some(RayCertificate {
                        direction: vec![1.],
                        base_point: vec![0.],
                    }),
                    ..Default::default()
                };
                let out = infeasibility_outcome(input, &pre);
                assert_eq!(
                    out.infeasibility_proven,
                    match status {
                        SolveStatus::Unbounded => ray,
                        SolveStatus::Infeasible => farkas,
                        _ => true,
                    }
                );
                assert_eq!(
                    out.ray_certificate.is_some(),
                    status == SolveStatus::Unbounded && ray
                );
            }
        }
    }
}
