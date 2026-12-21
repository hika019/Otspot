//! KKT factorization with 3 段防御 (probe-based regularization retry + identity-perm fallback).

use super::state::{
    LDL_FALLBACK_DELTA_MIN, LDL_REG_CEILING, LDL_REG_GROWTH, LDL_REG_RETRY_MAX, REG_LIMIT_MIN,
};
use crate::qp::diagnostics::with_ippmm_sink;
use crate::qp::ipm_core::kkt::{build_augmented_cache, build_schur_system, AugmentedKktCache};
use crate::qp::problem::QpProblem;
use faer::Par;
use otspot_num::linalg::amd::amd_with_deadline;
use otspot_num::linalg::kkt_solver::{
    factorize_kkt_with_cached_perm_par_with_context, factorize_kkt_with_reserved_solve, KktConfig,
    KktError, KktFactor,
};
use otspot_num::linalg::timeout::TimeoutCtx;
use otspot_num::sparse::CscMatrix;

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssemblyTimingKind {
    OriginalMaterialize,
    Permutation,
    PermutedMaterialize,
    FactorizeWindowStarted,
    FactorizeWindowElapsed,
}

#[cfg(test)]
thread_local! {
    static ASSEMBLY_TIMING_TRACE: std::cell::RefCell<Vec<(AssemblyTimingKind, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn trace_assembly_timing(kind: AssemblyTimingKind, elapsed_us: u64) {
    ASSEMBLY_TIMING_TRACE.with(|trace| trace.borrow_mut().push((kind, elapsed_us)));
}

#[inline]
fn start_factorize_timer() -> std::time::Instant {
    #[cfg(test)]
    trace_assembly_timing(AssemblyTimingKind::FactorizeWindowStarted, 0);
    std::time::Instant::now()
}

/// 反復間で sparsity 不変な構造を保持する。
pub(super) struct FactorizeCaches {
    memory: otspot_num::SolveContext,
    pub(super) original: AugmentedKktCache,
    amd_perm: Option<Vec<usize>>,
    aug_permuted: Option<AugmentedKktCache>,
    symbolic_cholesky:
        Option<std::sync::Arc<faer::sparse::linalg::cholesky::SymbolicCholesky<usize>>>,
}

impl FactorizeCaches {
    #[cfg(test)]
    fn new(q: &CscMatrix, a_ext: &CscMatrix) -> Self {
        Self::in_context(q, a_ext, otspot_num::SolveContext::default())
    }

    pub(super) fn in_context(
        q: &CscMatrix,
        a_ext: &CscMatrix,
        memory: otspot_num::SolveContext,
    ) -> Self {
        Self {
            memory,
            original: build_augmented_cache(q, a_ext),
            amd_perm: None,
            aug_permuted: None,
            symbolic_cholesky: None,
        }
    }
}

// KktFactor is large but FactorizeOutcome is a short-lived per-iteration result;
// boxing would add allocation overhead on the hot IPM path.
#[allow(clippy::large_enum_variant)]
pub(super) enum FactorizeOutcome {
    Ok {
        factor: KktFactor,
        d_inv: Option<SchurRecovery>,
        /// この 1 iteration で発生した regularization retry 回数 (健全性プローブ失敗含む)。
        retry_count: u32,
        /// 採用された KktFactor が iterative (MINRES) backend か。
        used_iterative: bool,
        /// 数値 LDL 因子化の所要時間 (全 retry 合計、ナノ秒)。
        factorize_ns: u128,
    },
    Timeout,
    ResourceExhausted,
    Failure,
}

/// factorize_kkt_with_retry の入力一式 (1 iteration 分)。
/// caches は mut 参照で別経路、本 ctx は immutable view のみ束ねる。
pub(super) struct FactorizeContext<'a> {
    pub problem: &'a QpProblem,
    pub a_ext: &'a CscMatrix,
    pub sigma_vec: &'a [f64],
    pub is_eq_ext: &'a [bool],
    pub s: &'a [f64],
    pub r_d_pmm: &'a [f64],
    pub r_p_pmm: &'a [f64],
    pub rho_matrix: f64,
    pub delta_matrix: f64,
    pub inertia_correction: f64,
    pub use_schur: bool,
    pub timeout_ctx: &'a TimeoutCtx,
    pub par: Par,
    pub n: usize,
    /// KKT factorization/MINRES configuration from IpmOptions.
    pub kkt_cfg: KktConfig,
}

pub(super) struct SchurRecovery {
    pub inverse: Vec<f64>,
    pub rho: f64,
    pub delta: f64,
}

struct SchurSystem {
    matrix: CscMatrix,
    d_inv: Vec<f64>,
}

pub(super) fn factorize_kkt_with_retry(
    ctx: &FactorizeContext<'_>,
    caches: &mut FactorizeCaches,
) -> FactorizeOutcome {
    // 不定 Q 用に rho_retry を inertia_correction で下限し、Q+ρI を初回から PSD に。
    let stopped = |memory: &otspot_num::SolveContext| {
        ctx.timeout_ctx.should_stop() || memory.check_cancel_and_deadline().is_err()
    };
    let mut rho_retry = ctx.rho_matrix.max(ctx.inertia_correction);
    let ldl_reg_ceiling = LDL_REG_CEILING.max(ctx.inertia_correction);
    let mut delta_retry = ctx.delta_matrix;
    let mut fac_opt: Option<KktFactor> = None;
    let mut d_inv_opt: Option<SchurRecovery> = None;

    // 計測変数 (常時収集、prof flag 不要)。
    let mut retry_count: u32 = 0;
    let mut total_factorize_ns: u128 = 0;
    let mut used_iterative = false;

    for _retry in 0..LDL_REG_RETRY_MAX {
        if stopped(&caches.memory) {
            return FactorizeOutcome::Timeout;
        }
        let schur = prepare_factorization(ctx, caches, rho_retry, delta_retry);
        let mat_for_factor = schur
            .as_ref()
            .map_or_else(|| caches.original.matrix(), |system| &system.matrix);
        let use_pre_permuted = !ctx.use_schur && !ctx.kkt_cfg.dd_ldl;
        let perm = caches.amd_perm.as_ref().unwrap();
        let t_factor = start_factorize_timer();
        let factor_result = if use_pre_permuted {
            factorize_kkt_with_reserved_solve(
                caches.aug_permuted.as_ref().unwrap().matrix(),
                mat_for_factor,
                perm,
                ctx.timeout_ctx.deadline,
                &ctx.kkt_cfg,
                Some(ctx.n),
                caches.symbolic_cholesky.clone(),
                ctx.par,
                &caches.memory,
            )
        } else {
            // Schur / DD / (DD からの) 通常経路の wrapper は内部で
            // `permute_sym_upper` を実行するため factor_us 窓に置換コピーを
            // 含む (pre-permuted 経路との境界差 — diagnostics.rs doc に明記)。
            factorize_kkt_with_cached_perm_par_with_context(
                mat_for_factor,
                perm,
                ctx.timeout_ctx.deadline,
                &ctx.kkt_cfg,
                Some(ctx.n),
                ctx.par,
                &caches.memory,
            )
        };
        let iter_factorize = t_factor.elapsed();
        if stopped(&caches.memory) {
            return FactorizeOutcome::Timeout;
        }
        let iter_factorize_ns = iter_factorize.as_nanos();
        #[cfg(test)]
        trace_assembly_timing(
            AssemblyTimingKind::FactorizeWindowElapsed,
            iter_factorize.as_micros() as u64,
        );
        with_ippmm_sink(|s| {
            s.ipm.factor_us += iter_factorize.as_micros() as u64;
            s.counts.kkt_factorize_attempts += 1;
        });
        if use_pre_permuted && caches.symbolic_cholesky.is_none() {
            if let Ok(ref f) = factor_result {
                caches.symbolic_cholesky = f.symbolic_arc();
            }
        }
        match factor_result {
            Ok(f) => {
                total_factorize_ns += iter_factorize_ns;
                let healthy = probe_ldl_health(&f, mat_for_factor, ctx);
                if stopped(&caches.memory) {
                    return FactorizeOutcome::Timeout;
                }
                if !healthy {
                    retry_count += 1;
                    if rho_retry >= ldl_reg_ceiling {
                        break;
                    }
                    rho_retry = (rho_retry * LDL_REG_GROWTH).min(ldl_reg_ceiling);
                    delta_retry = (delta_retry * LDL_REG_GROWTH).min(ldl_reg_ceiling);
                    continue;
                }
                used_iterative = f.is_iterative();
                fac_opt = Some(f);
                d_inv_opt = schur.map(|system| SchurRecovery {
                    inverse: system.d_inv,
                    rho: rho_retry,
                    delta: delta_retry,
                });
                break;
            }
            Err(KktError::WouldExceedMemory) => return FactorizeOutcome::ResourceExhausted,
            Err(KktError::DeadlineExceeded) => {
                return FactorizeOutcome::Timeout;
            }
            Err(_) => {
                total_factorize_ns += iter_factorize_ns;
                retry_count += 1;
                if rho_retry >= ldl_reg_ceiling {
                    break;
                }
                rho_retry = (rho_retry * LDL_REG_GROWTH).min(ldl_reg_ceiling);
                delta_retry = (delta_retry * LDL_REG_GROWTH).min(ldl_reg_ceiling);
            }
        }
    }

    // 第3防御: identity perm + 大きな delta で再試行。
    if fac_opt.is_none() {
        if stopped(&caches.memory) {
            return FactorizeOutcome::Timeout;
        }
        caches.amd_perm = None;
        caches.aug_permuted = None;
        caches.symbolic_cholesky = None;
        let delta_fallback = LDL_FALLBACK_DELTA_MIN.max(rho_retry).max(delta_retry);
        let t_asm_fb = std::time::Instant::now();
        let aug_mat_fb = caches
            .original
            .materialize(ctx.sigma_vec, rho_retry, delta_fallback);
        let asm_fb_us = t_asm_fb.elapsed().as_micros() as u64;
        #[cfg(test)]
        trace_assembly_timing(AssemblyTimingKind::OriginalMaterialize, asm_fb_us);
        let identity_perm: Vec<usize> = (0..aug_mat_fb.nrows()).collect();
        let t_fb = std::time::Instant::now();
        let fb_result = factorize_kkt_with_cached_perm_par_with_context(
            aug_mat_fb,
            &identity_perm,
            ctx.timeout_ctx.deadline,
            &ctx.kkt_cfg,
            Some(ctx.n),
            ctx.par,
            &caches.memory,
        );
        let fb_elapsed = t_fb.elapsed();
        total_factorize_ns += fb_elapsed.as_nanos();
        // 第3防御の構築も元順序 materialize 1 回 + factorize 1 試行 (R1 監査:
        // assembly 窓の計時は上の t_asm_fb で factor 窓 (t_fb) と排他、回数も
        // 構築点で materialize_original_calls に計上 — 置換済みは構築しない)。
        with_ippmm_sink(|s| {
            s.record_materialize_original(asm_fb_us);
            s.ipm.factor_us += fb_elapsed.as_micros() as u64;
            s.counts.kkt_factorize_attempts += 1;
        });
        if stopped(&caches.memory) {
            return FactorizeOutcome::Timeout;
        }
        match fb_result {
            Ok(f) => {
                used_iterative = f.is_iterative();
                fac_opt = Some(f);
            }
            Err(KktError::WouldExceedMemory) => return FactorizeOutcome::ResourceExhausted,
            Err(KktError::DeadlineExceeded) => return FactorizeOutcome::Timeout,
            Err(_) => {}
        }
    }

    if stopped(&caches.memory) {
        return FactorizeOutcome::Timeout;
    }
    match fac_opt {
        Some(factor) => FactorizeOutcome::Ok {
            factor,
            d_inv: d_inv_opt,
            retry_count,
            used_iterative,
            factorize_ns: total_factorize_ns,
        },
        _ => FactorizeOutcome::Failure,
    }
}

fn prepare_factorization(
    ctx: &FactorizeContext<'_>,
    caches: &mut FactorizeCaches,
    rho_retry: f64,
    delta_retry: f64,
) -> Option<SchurSystem> {
    // 元順序組み立てを assembly の排他的計時・count 側計数へ積む。
    let t_asm = std::time::Instant::now();
    let schur = if ctx.use_schur {
        let (matrix, d_inv) = build_schur_system(
            &ctx.problem.q,
            ctx.a_ext,
            ctx.sigma_vec,
            rho_retry,
            delta_retry,
        );
        Some(SchurSystem { matrix, d_inv })
    } else {
        caches
            .original
            .materialize(ctx.sigma_vec, rho_retry, delta_retry);
        None
    };
    let matrix = schur
        .as_ref()
        .map_or_else(|| caches.original.matrix(), |system| &system.matrix);
    let asm_us = t_asm.elapsed().as_micros() as u64;
    #[cfg(test)]
    if !ctx.use_schur {
        trace_assembly_timing(AssemblyTimingKind::OriginalMaterialize, asm_us);
    }
    with_ippmm_sink(|s| {
        if ctx.use_schur {
            s.ipm.assembly_us += asm_us;
            s.counts.kkt_schur_builds += 1;
        } else {
            s.record_materialize_original(asm_us);
        }
    });

    if caches.amd_perm.is_none() {
        let t_amd = std::time::Instant::now();
        caches.amd_perm = Some(amd_with_deadline(
            matrix.nrows(),
            matrix.col_ptr(),
            matrix.row_ind(),
            ctx.timeout_ctx.deadline,
        ));
        let amd_us = t_amd.elapsed().as_micros() as u64;
        #[cfg(test)]
        trace_assembly_timing(AssemblyTimingKind::Permutation, amd_us);
        with_ippmm_sink(|s| s.ipm.assembly_us += amd_us);
    }
    let perm = caches.amd_perm.as_ref().unwrap();
    let use_pre_permuted = !ctx.use_schur && !ctx.kkt_cfg.dd_ldl;
    if use_pre_permuted && caches.aug_permuted.is_none() {
        let t_perm = std::time::Instant::now();
        caches.aug_permuted = Some(caches.original.permute(perm));
        let perm_us = t_perm.elapsed().as_micros() as u64;
        #[cfg(test)]
        trace_assembly_timing(AssemblyTimingKind::Permutation, perm_us);
        with_ippmm_sink(|s| s.ipm.assembly_us += perm_us);
    }
    if use_pre_permuted {
        materialize_permuted_in_assembly(ctx, caches, rho_retry, delta_retry);
    }
    schur
}

/// R1: 置換済み (AMD 順序) cache の materialize。行列組み立てであり数値分解
/// ではないため assembly の排他的計時へ入れ、構築回数を
/// `materialize_permuted_calls` に積む。呼び出し側はこれが返ってから factor
/// タイマーを開始する — これで factor_us 窓は wrapper 内部 (対角符号抽出・
/// CSC→faer 変換・初回のみ symbolic 解析・数値 LDL・MINRES fallback 構築。
/// 境界の詳細は `crate::qp::diagnostics::IpmPhaseTimes::factor_us` doc) と
/// 一致する。
fn materialize_permuted_in_assembly(
    ctx: &FactorizeContext<'_>,
    caches: &mut FactorizeCaches,
    rho_retry: f64,
    delta_retry: f64,
) {
    let permuted_cache = caches
        .aug_permuted
        .as_mut()
        .expect("caller が permute 後にのみ呼ぶ (use_pre_permuted 経路)");
    let t_perm_mat = std::time::Instant::now();
    permuted_cache.materialize(ctx.sigma_vec, rho_retry, delta_retry);
    let perm_mat_us = t_perm_mat.elapsed().as_micros() as u64;
    #[cfg(test)]
    trace_assembly_timing(AssemblyTimingKind::PermutedMaterialize, perm_mat_us);
    with_ippmm_sink(|s| s.record_materialize_permuted(perm_mat_us));
}

fn probe_ldl_health(f: &KktFactor, mat_for_factor: &CscMatrix, ctx: &FactorizeContext<'_>) -> bool {
    let t_probe = std::time::Instant::now();
    let n = ctx.n;
    let probe_dim = mat_for_factor.nrows();
    let mut probe_rhs = vec![0.0_f64; probe_dim];
    probe_rhs[..n].copy_from_slice(ctx.r_d_pmm);
    // 予測子 RHS 下半分: 不等式行は r_p + s、等式行は r_p。
    for (i, slot) in probe_rhs[n..].iter_mut().enumerate() {
        *slot = if ctx.is_eq_ext[i] {
            ctx.r_p_pmm[i]
        } else {
            ctx.r_p_pmm[i] + ctx.s[i]
        };
    }
    let healthy = otspot_num::linalg::verification::probe(
        f,
        mat_for_factor,
        &probe_rhs,
        ctx.timeout_ctx.deadline,
    );
    let probe_us = t_probe.elapsed().as_micros() as u64;
    with_ippmm_sink(|s| {
        s.ipm.probe_us += probe_us;
        s.counts.kkt_health_probes += 1;
    });
    healthy
}

/// Schur auto-detect (probe).
pub(crate) fn auto_schur_enabled(
    problem: &QpProblem,
    a_ext: &CscMatrix,
    m_ext: usize,
    options: &crate::options::SolverOptions,
    timeout_ctx: &TimeoutCtx,
    par: Par,
) -> bool {
    use crate::qp::ipm_core::kkt::build_augmented_system;
    let probe_sigma: Vec<f64> = vec![1.0; m_ext];
    // adaptive reg_limit の最終 floor (REG_LIMIT_MIN) で probe する。旧実装は
    // 廃止された固定 options.ipm.delta_min (1e-8) を使っていたが、実際の反復では
    // 正則化がそこまで下がりうるため、fill-in 予測が最悪ケースを反映するよう
    // 最小値で probe する。
    let probe_rho = REG_LIMIT_MIN;
    let probe_aug = build_augmented_system(&problem.q, a_ext, &probe_sigma, probe_rho, probe_rho);
    let probe_perm = amd_with_deadline(
        probe_aug.nrows(),
        probe_aug.col_ptr(),
        probe_aug.row_ind(),
        timeout_ctx.deadline,
    );
    let cfg = KktConfig {
        max_l_nnz: options.ipm.effective_max_l_nnz(),
        dd_ldl: options.ipm.dd_ldl,
        minres_ir: options.ipm.effective_minres_ir(),
    };
    match factorize_kkt_with_cached_perm_par_with_context(
        &probe_aug,
        &probe_perm,
        timeout_ctx.deadline,
        &cfg,
        Some(problem.num_vars),
        par,
        &options.kkt_context(),
    ) {
        Ok(factor) => factor.is_iterative(),
        Err(err) => matches!(err, KktError::WouldExceedMemory),
    }
}

#[cfg(test)]
mod r1_materialize_accounting_tests {
    //! R1 sentinel: 置換済み materialize の時間・回数計装。旧実装 (factor
    //! タイマー内で置換済み構築をし、回数を積まない) へ revert すると
    //! `materialize_permuted_calls` 系 assert が fail する。秒数の厳密一致は
    //! 検証しない (review §2: 計測境界はソース確認、実測差は diag 実行で)。

    use super::*;
    use crate::qp::diagnostics::{
        begin_attempt, capture_diagnostics, finish_attempt, AttemptKind, AttemptOutcomeBits,
    };
    use crate::qp::ipm_core::kkt::build_extended_constraints;
    use otspot_num::linalg::timeout::TimeoutCtx;

    struct Fixture {
        problem: QpProblem,
        a_ext: CscMatrix,
        sigma_vec: Vec<f64>,
        is_eq_ext: Vec<bool>,
        s: Vec<f64>,
        r_d_pmm: Vec<f64>,
        r_p_pmm: Vec<f64>,
    }

    fn fixture(rho_on_diag: bool) -> Fixture {
        // min (x-1)^2 + (y-2)^2 + 3x+y の対角 Q 版 (R1 経路検証用の手計算不要な
        // 小 QP: 健全経路は正則化不要、singular 検証は rho=0 で構成する)。
        let q_diag: f64 = if rho_on_diag { 1.0 } else { 0.0 };
        let q =
            otspot_num::sparse::CscMatrix::from_triplets(&[0, 1], &[0, 1], &[q_diag, q_diag], 2, 2)
                .unwrap();
        let a = otspot_num::sparse::CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![3.0, 1.0],
            a,
            vec![10.0],
            vec![(-10.0, 10.0), (-10.0, 10.0)],
        )
        .unwrap();
        let (a_ext, _b_ext, m_ext, _m_orig, _n_lb, is_eq_ext) =
            build_extended_constraints(&problem);
        Fixture {
            r_d_pmm: vec![1.0, 1.0],
            problem,
            a_ext,
            sigma_vec: vec![1.0; m_ext],
            is_eq_ext,
            s: vec![1.0; m_ext],
            r_p_pmm: vec![0.1; m_ext],
        }
    }

    fn factorize_once(
        fx: &Fixture,
        use_schur: bool,
        dd_ldl: bool,
        rho_matrix: f64,
    ) -> (
        FactorizeOutcome,
        crate::qp::diagnostics::AttemptDiagnostics,
        FactorizeCaches,
    ) {
        run(fx, use_schur, dd_ldl, rho_matrix, rho_matrix == 0.0)
    }

    fn run(
        fx: &Fixture,
        use_schur: bool,
        dd_ldl: bool,
        rho_matrix: f64,
        singular_setup: bool,
    ) -> (
        FactorizeOutcome,
        crate::qp::diagnostics::AttemptDiagnostics,
        FactorizeCaches,
    ) {
        let timeout_ctx = TimeoutCtx::new(None, None, None);
        let mut caches = FactorizeCaches::new(&fx.problem.q, &fx.a_ext);
        let cfg = KktConfig {
            dd_ldl,
            ..KktConfig::default()
        };
        // singular_setup: σ=0・delta=0・rho=0 で正則化成分を全ゼロにし、
        // rank 不足な拡張 A (境界行 5 > n=2) により K を恒久的 singular に
        // する (retry 計数忠実性テスト用)。
        let sigma_vec: Vec<f64> = if singular_setup {
            vec![0.0; fx.sigma_vec.len()]
        } else {
            fx.sigma_vec.clone()
        };
        let ((outcome, rec), _solve_diag) = capture_diagnostics(|| {
            let ctx = FactorizeContext {
                problem: &fx.problem,
                a_ext: &fx.a_ext,
                sigma_vec: &sigma_vec,
                is_eq_ext: &fx.is_eq_ext,
                s: &fx.s,
                r_d_pmm: &fx.r_d_pmm,
                r_p_pmm: &fx.r_p_pmm,
                rho_matrix,
                delta_matrix: if singular_setup { 0.0 } else { 1e-4 },
                inertia_correction: 0.0,
                use_schur,
                timeout_ctx: &timeout_ctx,
                par: faer::Par::Seq,
                n: fx.problem.num_vars,
                kkt_cfg: cfg,
            };
            let start = begin_attempt(AttemptKind::Ladder, false, 1.0);
            let out = factorize_kkt_with_retry(&ctx, &mut caches);
            let rec = finish_attempt(
                start,
                AttemptOutcomeBits {
                    termination: None,
                    iterations: 0,
                    numerical_failure: false,
                    infeasibility_claim: false,
                },
            );
            (out, rec)
        });
        (outcome, rec, caches)
    }

    /// pre-permuted 健全経路: 元順序と置換済みの両構築をカウンタが検知する
    /// (review §2 検証1)。factorize 1 試行 = 元順序 1 + 置換済み 1。
    #[test]
    fn pre_permuted_path_counts_both_materializes() {
        let fx = fixture(true);
        let (outcome, rec, _caches) = factorize_once(&fx, false, false, 1.0);
        assert!(matches!(outcome, FactorizeOutcome::Ok { .. }));
        let c = &rec.counts;
        assert_eq!(c.kkt_factorize_attempts, 1);
        assert_eq!(c.materialize_original_calls, 1, "元順序構築 1 回");
        assert_eq!(c.materialize_permuted_calls, 1, "置換済み構築 1 回 (R1)");
        assert_eq!(c.materialize_total_calls(), 2, "総計は導出値");
        assert_eq!(c.kkt_schur_builds, 0);
        assert_eq!(c.kkt_health_probes, 1, "健全プローブは 1 試行 1 回");
    }

    /// 実際の pre-permuted factorization を走らせ、両 materialize call-site の
    /// 別カウントと、それぞれの実測時間が assembly bucket に入り、factor 窓と
    /// 重ならないことを検証する。µs の個別値はクロックに依存するため、独立して
    /// 採取した各窓の和と突合する。
    #[test]
    fn pre_permuted_call_sites_attribute_original_and_permuted_time() {
        let fx = fixture(true);
        ASSEMBLY_TIMING_TRACE.with(|trace| trace.borrow_mut().clear());
        let (outcome, rec, _caches) = factorize_once(&fx, false, false, 1.0);
        assert!(matches!(outcome, FactorizeOutcome::Ok { .. }));
        assert_eq!(rec.counts.materialize_original_calls, 1);
        assert_eq!(rec.counts.materialize_permuted_calls, 1);
        assert_eq!(rec.counts.kkt_factorize_attempts, 1);

        let trace = ASSEMBLY_TIMING_TRACE.with(|trace| std::mem::take(&mut *trace.borrow_mut()));
        assert_eq!(
            trace
                .iter()
                .filter(|entry| entry.0 == AssemblyTimingKind::OriginalMaterialize)
                .count(),
            1,
            "実際の元順序 materialize 窓が 1 回"
        );
        assert_eq!(
            trace
                .iter()
                .filter(|entry| entry.0 == AssemblyTimingKind::PermutedMaterialize)
                .count(),
            1,
            "実際の置換済み materialize 窓が 1 回"
        );
        let permuted_index = trace
            .iter()
            .position(|entry| entry.0 == AssemblyTimingKind::PermutedMaterialize)
            .expect("置換済み materialize の計測イベント");
        let factor_start_index = trace
            .iter()
            .position(|entry| entry.0 == AssemblyTimingKind::FactorizeWindowStarted)
            .expect("factorize 窓の開始イベント");
        assert!(
            permuted_index < factor_start_index,
            "置換済み materialize は factorize 窓開始より前 (重複計上しない)"
        );
        let assembly_oracle: u64 = trace
            .iter()
            .filter(|entry| {
                matches!(
                    entry.0,
                    AssemblyTimingKind::OriginalMaterialize
                        | AssemblyTimingKind::Permutation
                        | AssemblyTimingKind::PermutedMaterialize
                )
            })
            .map(|entry| entry.1)
            .sum();
        assert_eq!(
            rec.ipm.assembly_us, assembly_oracle,
            "original/permuted materialize と permutation 構築の実測窓が assembly bucket に計上される"
        );
        let factorize_oracle: u64 = trace
            .iter()
            .filter(|entry| entry.0 == AssemblyTimingKind::FactorizeWindowElapsed)
            .map(|entry| entry.1)
            .sum();
        assert_eq!(
            rec.ipm.factor_us, factorize_oracle,
            "factor bucket は factorize 窓のみで、materialize 窓を重複計上しない"
        );
    }

    /// Schur 経路: 実行されていない構築 (元順序/置換済み) が加算されない
    /// (review §2 検証2)。Schur 構築のみが計上される。
    #[test]
    fn schur_path_counts_no_materialize_builds() {
        let fx = fixture(true);
        let (outcome, rec, caches) = factorize_once(&fx, true, false, 1.0);
        assert!(matches!(outcome, FactorizeOutcome::Ok { .. }));
        let c = &rec.counts;
        assert_eq!(c.kkt_schur_builds, 1);
        assert_eq!(
            c.materialize_original_calls, 0,
            "Schur は元順序を構築しない"
        );
        assert_eq!(
            c.materialize_permuted_calls, 0,
            "Schur は置換済みも構築しない"
        );
        assert!(caches.aug_permuted.is_none(), "pre-permuted cache 不構築");
    }

    /// DD-LDL 経路: wrapper が pre-permuted 非対応のため置換済み構築は
    /// 実行されず、元順序のみ計上 (review §2 検証2)。
    #[test]
    fn dd_path_counts_only_original_materialize() {
        let fx = fixture(true);
        let (outcome, rec, caches) = factorize_once(&fx, false, true, 1.0);
        assert!(
            matches!(outcome, FactorizeOutcome::Ok { .. }),
            "DD 健全経路は Ok"
        );
        let c = &rec.counts;
        assert_eq!(c.kkt_factorize_attempts, 1);
        assert_eq!(c.materialize_original_calls, 1);
        assert_eq!(
            c.materialize_permuted_calls, 0,
            "DD は置換済み構築を実行しない"
        );
        assert!(caches.aug_permuted.is_none());
    }

    /// 失敗 retry + identity fallback の回数忠実性: 正則化成分を全ゼロにした
    /// 恒久不良系で、ループ全試行と fallback が「実際に実行された構築」と
    /// 1:1 で計上されることを検証する (review §2 検証2・§2.2.4)。元順序は全
    /// factorize 試行 (loop+fallback) で 1:1、置換済みは loop 分のみ —
    /// fallback が元順序-only 構築であることも同時に pin する。
    #[test]
    fn retry_and_identity_fallback_count_builds_actually_run() {
        // σ=0・delta=0・rho=0 (rho_retry は 0*GROWTH で 0 のまま) で正則化
        // 成分が消え、rank 不足な拡張 A により K が恒久不良。loop の各試行は
        // 数値 LDL 上は Ok だが健全プローブが拒否して retry になる (LISWET7
        // 実測と同じ probe 由来 retry)。identity fallback は delta_fallback
        // (>= LDL_FALLBACK_DELTA_MIN) 入りの元順序再構築で救済し結果は Ok。
        let fx = fixture(false);
        let (outcome, rec, _caches) = factorize_once(&fx, false, false, 0.0);
        let retry_count = match outcome {
            FactorizeOutcome::Ok { retry_count, .. } => retry_count,
            FactorizeOutcome::Timeout
            | FactorizeOutcome::ResourceExhausted
            | FactorizeOutcome::Failure => {
                panic!("identity fallback で救済される想定 (Timeout/Failure は非期待)")
            }
        };
        let c = &rec.counts;
        // loop 10 試行 + fallback 1 試行 = 11。fallback は元順序のみ構築。
        assert_eq!(retry_count, LDL_REG_RETRY_MAX as u32);
        assert_eq!(c.kkt_factorize_attempts, LDL_REG_RETRY_MAX as u64 + 1);
        assert_eq!(
            c.materialize_original_calls, c.kkt_factorize_attempts,
            "元順序構築は全 factorize 試行と 1:1 (fallback 含む)"
        );
        assert_eq!(
            c.materialize_permuted_calls,
            c.kkt_factorize_attempts - 1,
            "置換済み構築は loop 実行分だけ (fallback 分を数えない)"
        );
        // loop の 10 試行は数値的に Ok を返すが健全プローブが全員拒否
        // (retry の出所は probe 失敗)。fallback 試行にプローブは走らない。
        assert_eq!(
            c.kkt_health_probes, LDL_REG_RETRY_MAX as u64,
            "プローブ拒否 10 回 = retry 回数と一致"
        );
    }

    #[test]
    fn identity_fallback_drops_rejected_ordering() {
        let fx = fixture(false);
        let (out, _, caches) = factorize_once(&fx, false, false, 0.);
        assert!(matches!(out, FactorizeOutcome::Ok { .. }));
        assert!(caches.amd_perm.is_none());
        assert!(caches.aug_permuted.is_none());
        assert!(caches.symbolic_cholesky.is_none());
    }

    #[test]
    fn schur_retry_cannot_pair_inverse_with_augmented_fallback() {
        let mut fx = fixture(true);
        // A_ext^T A_ext = diag(3,2). With D=I and rho at its ceiling the first Schur
        // matrix vanishes, while the fallback changes the constraint diagonal.
        fx.problem
            .q
            .values_mut()
            .copy_from_slice(&[-3. - LDL_REG_CEILING, -2. - LDL_REG_CEILING]);
        fx.sigma_vec.fill(1. - 1e-4);
        let (out, rec, _) = run(&fx, true, false, LDL_REG_CEILING, false);
        assert!(rec.counts.kkt_schur_builds > 0);
        assert_eq!(rec.counts.materialize_original_calls, 1);
        assert!(matches!(out, FactorizeOutcome::Ok { d_inv: None, .. }));
    }

    #[test]
    fn qp_retains_operator_workspace_and_factor_until_drop() {
        let fx = fixture(true);
        let (out, _, caches) = factorize_once(&fx, false, false, 1.);
        let FactorizeOutcome::Ok { factor, .. } = out else {
            panic!("regular QP fixture should factor");
        };
        let plan = factor.symbolic_arc().unwrap();
        let n = fx.problem.num_vars + fx.sigma_vec.len();
        let k = caches.original.matrix();
        let held = size_of_val(k.col_ptr())
            + size_of_val(k.row_ind())
            + size_of_val(k.values())
            + n * size_of::<f64>()
            + (plan.len_val() + n) * size_of::<f64>()
            + n * size_of::<usize>()
            + plan.solve_in_place_scratch::<f64>(1, Par::Seq).size_bytes();
        assert_eq!(caches.memory.memory_used_bytes(), held);
        drop(factor);
        assert_eq!(caches.memory.memory_used_bytes(), 0);
    }

    #[test]
    fn qp_probes_minres_before_newton_steps() {
        let fx = fixture(true);
        let live = TimeoutCtx::new(None, None, None);
        let mut caches = FactorizeCaches::new(&fx.problem.q, &fx.a_ext);
        let ctx = FactorizeContext {
            problem: &fx.problem,
            a_ext: &fx.a_ext,
            sigma_vec: &fx.sigma_vec,
            is_eq_ext: &fx.is_eq_ext,
            s: &fx.s,
            r_d_pmm: &fx.r_d_pmm,
            r_p_pmm: &fx.r_p_pmm,
            rho_matrix: 1.,
            delta_matrix: 1.,
            inertia_correction: 0.,
            use_schur: false,
            timeout_ctx: &live,
            par: Par::Seq,
            n: fx.problem.num_vars,
            kkt_cfg: KktConfig {
                max_l_nnz: 1,
                ..KktConfig::default()
            },
        };
        let ((out, rec), _) = capture_diagnostics(|| {
            let start = begin_attempt(AttemptKind::Ladder, false, 1.0);
            let out = factorize_kkt_with_retry(&ctx, &mut caches);
            let rec = finish_attempt(
                start,
                AttemptOutcomeBits {
                    termination: None,
                    iterations: 0,
                    numerical_failure: false,
                    infeasibility_claim: false,
                },
            );
            (out, rec)
        });
        assert!(matches!(
            out,
            FactorizeOutcome::Ok {
                used_iterative: true,
                ..
            }
        ));
        assert_eq!(rec.counts.kkt_health_probes, 1);
    }

    #[test]
    fn retained_factors_survive_cancel_and_diagonal_refresh() {
        use std::sync::{atomic::AtomicBool, Arc};
        let fx = fixture(true);
        let live = TimeoutCtx::new(None, None, None);
        let stopped = TimeoutCtx::new(None, None, Some(Arc::new(AtomicBool::new(true))));
        let mut caches = FactorizeCaches::new(&fx.problem.q, &fx.a_ext);
        let mut ctx = FactorizeContext {
            problem: &fx.problem,
            a_ext: &fx.a_ext,
            sigma_vec: &fx.sigma_vec,
            is_eq_ext: &fx.is_eq_ext,
            s: &fx.s,
            r_d_pmm: &fx.r_d_pmm,
            r_p_pmm: &fx.r_p_pmm,
            rho_matrix: 1.,
            delta_matrix: 1.,
            inertia_correction: 0.,
            use_schur: false,
            timeout_ctx: &live,
            par: Par::Seq,
            n: fx.problem.num_vars,
            kkt_cfg: KktConfig::default(),
        };
        let mut factors = Vec::new();
        // Force the iterative backend by allowing only one entry of L.
        for (rho, dd_ldl, max_l_nnz) in [
            (1., false, 100),
            (2., true, 100),
            (3., false, 1),
            (4., false, 100),
        ] {
            ctx.rho_matrix = rho;
            ctx.kkt_cfg.dd_ldl = dd_ldl;
            ctx.kkt_cfg.max_l_nnz = max_l_nnz;
            ctx.timeout_ctx = &stopped;
            assert!(matches!(
                factorize_kkt_with_retry(&ctx, &mut caches),
                FactorizeOutcome::Timeout
            ));
            ctx.timeout_ctx = &live;
            let FactorizeOutcome::Ok {
                mut factor,
                used_iterative,
                ..
            } = factorize_kkt_with_retry(&ctx, &mut caches)
            else {
                panic!("failed to factor regular fixture");
            };
            assert_eq!(used_iterative, max_l_nnz == 1);
            factor.set_iterative_tol(1e-12);
            factors.push((rho, factor));
        }
        // Independently formed K e_0 with A_ext = [1 0; -I; I].
        for (rho, factor) in factors {
            let mut x = [0.; 7];
            factor
                .solve(&[1. + rho, 0., 1., -1., 0., 1., 0.], &mut x)
                .unwrap();
            assert!((x[0] - 1.).abs() < 1e-10);
            assert!(x[1..].iter().all(|v| v.abs() < 1e-10));
        }
    }
}
