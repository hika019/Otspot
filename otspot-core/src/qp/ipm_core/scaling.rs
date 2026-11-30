//! Ruiz スケーリングラッパーとアンスケール。
//!
//! status には一切触れない: 解品質の判定 (Optimal mint / 降格) は
//! `ipm_solver::attempt::finalize_outcome` の `prove_optimal` 一本に集約されている。
//! ここでは scaled 空間の解を元空間へ写像するだけ。

use crate::options::SolverOptions;
use crate::problem::SolverResult;
use crate::qp::problem::QpProblem;
use otspot_num::linalg::ruiz::RuizScaler;

/// `user_eps / amplification` の machine-noise floor。
/// `IPM_EPS_NOISE_FLOOR` (ipm_core/mod.rs) と整合: core.rs の σ-tightening と
/// scaling.rs の amp-tightening は両方とも IPM convergence eps の下押しで、
/// amp > 100 が起きると 1×EPS 旧 floor が core 側 floor を defeat してしまう。
pub(crate) const EPS_FLOOR: f64 = super::IPM_EPS_NOISE_FLOOR;

/// scaled 空間の inner solver に渡す eps (`EPS_FLOOR` 下限付き)。
///
/// unscale 後に元空間の user eps を保証するため、残差増幅率
/// (`compute_amplification`) だけ scaled 空間 eps を tighten する。
/// `user_eps` は `Tolerance::Custom` の validate が有限正値を保証するが、
/// `amplification` は 1 未満になりうる (係数 ~1e-8 の監査実測で ~1e-6) ため、
/// 商が `+inf` に溢れうる (例 `1e303 / 3.16e-6`)。`+inf` の内部 eps は
/// `converged` (`ippmm::state::ConvergenceMeasures`) を初期点で自明に成立させ、
/// 0 iterations の Optimal 試行になる。非有限の商では tighten を表現不能と
/// みなし amplification 前の `user_eps` へ退避する (tightening を捨げるのみで
/// user eps より緩めない)。有限経路は修正前と byte-identical の式 (bench-neutral)。
pub(crate) fn scaled_eps_for(user_eps: f64, amplification: f64) -> f64 {
    let tightened = user_eps / amplification;
    if tightened.is_finite() {
        tightened.max(EPS_FLOOR)
    } else {
        user_eps.max(EPS_FLOOR)
    }
}

/// solve_qp_ippmm 用の Ruiz スケーリングラッパー。
pub(crate) fn solve_with_ruiz_scaling<F>(
    problem: &QpProblem,
    options: &SolverOptions,
    inner_solver: F,
) -> SolverResult
where
    F: Fn(&QpProblem, &SolverOptions, f64) -> SolverResult,
{
    if options.use_ruiz_scaling && problem.num_vars > 0 {
        let n = problem.num_vars;
        let m = problem.num_constraints;

        // 診断: Ruiz scale 構築 + scaled problem 生成 + opts 調整は attempt の
        // init bucket (inner ループ前の準備)。unscale は solve 後の後始末なので
        // 意図的に計測せず attempt の other に残す (親から差で出る)。
        let t_prep = std::time::Instant::now();
        let mut scaler = RuizScaler::new(n, m);
        scaler.compute_with_rhs(&problem.q, &problem.a, &problem.c, &[]);

        let (q_s, a_s, c_s, b_s, bounds_s) = scaler.scale_problem(
            &problem.q,
            &problem.a,
            &problem.c,
            &problem.b,
            &problem.bounds,
        );

        match QpProblem::new(
            q_s,
            c_s,
            a_s,
            b_s,
            bounds_s,
            problem.constraint_types.clone(),
        ) {
            Err(err) => {
                log::warn!(
                    "Ruiz scaling produced a non-constructible QpProblem ({err}); \
                     solving unscaled instead"
                );
            }
            Ok(mut scaled_problem) => {
                scaled_problem.obj_offset = problem.obj_offset;
                // unscale 後に元空間 eps を保証するため scaled 空間 eps を amp 倍 tighten
                // (商の inf 溢れ退避は scaled_eps_for。doc 参照)。
                let amplification = compute_amplification(&scaler);
                let mut adjusted_opts = options.clone();
                adjusted_opts.ipm.eps = scaled_eps_for(options.ipm_eps(), amplification);
                // warm start: user 空間 (x, y) を scaled 空間に変換 (Ruiz: x = D·x_s, y = E·y_s/c)
                if let Some(ws) = adjusted_opts.warm_start_qp.as_mut() {
                    if ws.x.len() == n && ws.y.len() == m {
                        for j in 0..n {
                            ws.x[j] /= scaler.d[j];
                        }
                        for i in 0..m {
                            ws.y[i] = scaler.c * ws.y[i] / scaler.e[i];
                        }
                    } else {
                        log::warn!(
                            "warm_start_qp ignored: ruiz dim mismatch (x: {}/{}, y: {}/{})",
                            ws.x.len(),
                            n,
                            ws.y.len(),
                            m
                        );
                        adjusted_opts.warm_start_qp = None;
                    }
                }

                crate::qp::diagnostics::with_ippmm_sink(|s| {
                    s.init_us += t_prep.elapsed().as_micros() as u64;
                });
                let scaled_result =
                    inner_solver(&scaled_problem, &adjusted_opts, options.ipm_eps());
                return unscale_ipm_result(scaled_result, &scaler, problem);
            }
        }
    }

    inner_solver(problem, options, options.ipm_eps())
}

/// unscale 残差増幅率 = max(1/min(e), 1/(c·min(d)))。MIN_POSITIVE で div0 防護。
pub(crate) fn compute_amplification(scaler: &RuizScaler) -> f64 {
    let e_min = if scaler.e.is_empty() {
        1.0
    } else {
        scaler
            .e
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min)
            .max(f64::MIN_POSITIVE)
    };
    let d_min = if scaler.d.is_empty() {
        1.0
    } else {
        scaler
            .d
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min)
            .max(f64::MIN_POSITIVE)
    };
    (1.0 / e_min).max(1.0 / (scaler.c * d_min))
}

/// スケール済み IPM 結果を元スケールへ純粋に写像する (status は不変)。
///
/// 解を持たない結果 (NumericalError / Infeasible / Unbounded / 空 Timeout) は
/// そのまま返す。`final_residuals` は scaled 空間の診断値のまま残る (元空間の
/// 残差は `run_ipm_with` が独立に再計算する)。
pub(crate) fn unscale_ipm_result(
    result: SolverResult,
    scaler: &RuizScaler,
    problem: &QpProblem,
) -> SolverResult {
    if result.solution.is_empty() {
        return result;
    }
    let (x, y) = scaler.unscale_solution(&result.solution, &result.dual_solution);
    let bound_duals = if result.bound_duals.is_empty() {
        result.bound_duals
    } else {
        scaler.unscale_bound_duals(&result.bound_duals, &problem.bounds)
    };
    // ray 証書ペイロードは解空間と同じ対角写像 (x = D·x_s)。対角正則写像は
    // 後方誤差境界のゼロパターンと同次性を保存するため、検証成立は元空間の
    // 同型条件 (A·dx ≈ 0 / Q·dx ≈ 0 / cᵀdx < 0) へ正確に移像される。
    let ray_certificate = result.ray_certificate.as_ref().map(|ray| {
        debug_assert_eq!(ray.direction.len(), scaler.d.len());
        debug_assert_eq!(ray.base_point.len(), scaler.d.len());
        crate::problem::RayCertificate {
            direction: ray
                .direction
                .iter()
                .zip(scaler.d.iter())
                .map(|(v, d)| v * d)
                .collect(),
            base_point: ray
                .base_point
                .iter()
                .zip(scaler.d.iter())
                .map(|(v, d)| v * d)
                .collect(),
        }
    });
    SolverResult {
        objective: result.objective / scaler.c,
        solution: x,
        dual_solution: y,
        bound_duals,
        ray_certificate,
        ..result
    }
}

/// テスト定義は overlay 契約 (sentinel_red_green.py: `/// sentinel:` を置く
/// ファイルは本番コードを含んではならない) により同名列 tests.rs へ分離した。
/// tests.rs 側は `use super::*` で本モジュールのアイテムを取り込む。
#[cfg(test)]
mod tests;
