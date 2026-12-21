//! solve_ipm: 単一 retry 層 + API 境界 1 箇所での status 変換 + 元空間 KKT 直接判定。

use std::cell::Cell;
use std::time::Instant;

#[cfg(test)]
use crate::ScopedDisable;

use super::core::run_ipm_with_user_eps;
use super::kkt::{bound_violation, kkt_residual_rel, primal_residual_rel};
use super::outcome::{IpmOutcome, IpmTermination, ProblemView};
use crate::options::SolverOptions;
use crate::presolve::QpPresolveResult;
use crate::presolve::{
    qp_transforms::QpPresolveStatus, run_qp_presolve_phase1, run_qp_presolve_phase2,
};
use crate::problem::{SolveStatus, SolverResult};
use crate::qp::certificate::prove_optimal;
use crate::qp::diagnostics::{
    begin_attempt, finish_attempt, mark_published_attempt, record_attempt, with_solve_diag,
    AttemptKind, AttemptOutcomeBits, SolveDiagGuard,
};
use crate::qp::problem::QpProblem;
use crate::tolerances::{Q_DIAG_RANGE_TRIGGER, Q_OFFDIAG_REL, UNDERFLOW_GUARD};

/// Smallest positive diagonal eligible for optional numerical column scaling.
/// This gate never removes or changes an input Q coefficient.
const Q_DIAG_SCALING_MIN: f64 = 1e-10;

/// Residual threshold above which an Optimal/LocallyOptimal QP result is
/// considered catastrophically corrupt and demoted to NumericalError.
///
/// Set three orders of magnitude above typical convergence (1e-6) so that
/// only catastrophic failures (e.g. undetected postsolve corruption) trigger
/// this guard. Normal near-miss suboptimal results are handled by satisfies_eps.
const QP_GUARD_CATASTROPHIC_TOL: f64 = 1e-1;

thread_local! {
    static QP_GUARD_DISABLED: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with `guard_qp_optimal` bypassed.
///
/// Test-only: used as a no-op scope guard in `guard_qp_optimal_no_op_proof`.
/// Pass corrupt data through the guard while disabled and assert it is NOT
/// demoted. The load-bearing evidence lives in the paired test that does NOT
/// disable.
///
/// Thread-safe: affects only the current thread.
/// Panic-safe: the guard is re-enabled even if `f` panics.
#[cfg(test)]
pub(crate) fn with_qp_guard_disabled<F, R>(f: F) -> R
where
    F: FnOnce() -> R,
{
    let _guard = ScopedDisable::new(
        || QP_GUARD_DISABLED.with(|c| c.set(true)),
        || QP_GUARD_DISABLED.with(|c| c.set(false)),
    );
    f()
}

/// Downgrade false-Optimal/LocallyOptimal QP results with catastrophic residuals
/// to NumericalError. Defense-in-depth applied at the solve_ipm API boundary.
///
/// Recomputes KKT stationarity, primal feasibility, and bound violation from
/// the solution independently of the stored IpmOutcome residuals, so it catches
/// corruption that occurs after satisfies_eps has been evaluated.
///
/// `eliminated_cols` is the presolve elimination mask (col_map[j].is_none()). It
/// must match the mask used by `finalize_outcome`/`prove_optimal` so the guard
/// applies the same EmptyCol stationarity convention: a LP-style fully-isolated
/// EmptyCol (A 列空 AND Q 列空) carries the `bd=0` convention residual `c_j` that
/// is NOT corruption. Without the mask the guard re-demotes a valid presolved
/// Optimal that finalize just accepted (Optimal → NumericalError). The narrow
/// skip condition in `kkt_residual_rel` never hides a non-empty column's genuine
/// stationarity violation (= a real false-Optimal), so this stays sound.
/// Pass `&[]` to disable skipping (length != n is ignored downstream).
pub(crate) fn guard_qp_optimal(
    result: SolverResult,
    problem: &QpProblem,
    eliminated_cols: &[bool],
) -> SolverResult {
    if QP_GUARD_DISABLED.with(|c| c.get()) {
        return result;
    }
    if !matches!(
        result.status,
        SolveStatus::Optimal | SolveStatus::LocallyOptimal
    ) {
        return result;
    }
    if result.solution.is_empty() {
        return result;
    }
    let view = ProblemView {
        q: &problem.q,
        a: &problem.a,
        c: &problem.c,
        b: &problem.b,
        bounds: &problem.bounds,
        constraint_types: &problem.constraint_types,
        eliminated_cols,
    };
    let kkt = kkt_residual_rel(
        &view,
        &result.solution,
        &result.dual_solution,
        &result.bound_duals,
    );
    let pf = primal_residual_rel(&view, &result.solution);
    let bv = bound_violation(&problem.bounds, &result.solution);
    if kkt > QP_GUARD_CATASTROPHIC_TOL
        || pf > QP_GUARD_CATASTROPHIC_TOL
        || bv > QP_GUARD_CATASTROPHIC_TOL
    {
        SolverResult {
            status: SolveStatus::NumericalError,
            objective: f64::INFINITY,
            iterations: result.iterations,
            ..Default::default()
        }
    } else {
        result
    }
}

/// 1 attempt の IPM 反復上限。500 は Maros/QPLIB 全 PASS が収まる empirical sweet spot。
const MAX_ITER_PER_ATTEMPT: usize = 500;

/// No-presolve fallback: only run on problems this size or smaller. The fallback
/// re-solves the original (non-reduced) problem, bypassing the Ruiz amplification
/// that can stop the inner IPM from converging tightly enough. The cap bounds the
/// cost of re-solving without presolve reduction; it sits below
/// [`LARGE_PROBLEM_THRESHOLD`](crate::tolerances::LARGE_PROBLEM_THRESHOLD) (50_000),
/// so problems in between still get presolve+Ruiz but are deemed too large to
/// re-solve from scratch economically.
const NO_PRESOLVE_FALLBACK_LIMIT: usize = 10_000;

/// 同一 lane (use_ruiz) 内で bit 同一の outcome がこの回数連続したら決定的 stall
/// と断定し、残り attempt を打ち切る。
///
/// 根拠 (dfl001 netlib LP, 実測 trace): lane=true は tighten=100→1000 で 2 連続
/// bit 同一 (iter=115 のまま) だったが、tighten=10000 の 3 投目で iter=136 に
/// 変化し脱出できた。2 連続で打ち切ると、この 3 投目や反対 lane
/// (false,10000→Stalled iter=211) が best 候補になる機会を失い、crossover が
/// 完遂できず Optimal→Stalled に退化する (旧: PASS 365s → 退化後: STALLED 137s)。
/// QPLIB_0018 のような真の決定論的 stall は全 attempt が同一のため 3 連続でも
/// 検出・打ち切り可能 (実測: 3 attempt で break、旧 2 attempt から微増)。
const CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK: usize = 3;

type IpmRunner = fn(&QpProblem, &QpPresolveResult, &SolverOptions, f64) -> IpmOutcome;

/// tighten = ceil_pow10(user_eps / 1e-8) ∈ [1, 1000]。上限 1000 は IPM floor 制約。
///
/// `sigma_total` (minimum Ruiz / row-scale factor) was considered as an additional
/// divisor here, but bench showed it causes over-tightening that the no-presolve
/// fallback (below) must undo anyway. The fallback is the correct fix for ill-scaled
/// problems; removing sigma_total from this path is strictly simpler.
fn dynamic_base_tighten(user_eps: f64) -> f64 {
    const REF_EPS: f64 = 1e-8;
    let ratio = user_eps / REF_EPS;
    if ratio <= 1.0 {
        return 1.0;
    }
    let pow = ratio.log10().ceil();
    10_f64.powf(pow.min(3.0))
}

/// 2-lane ladder の深い側の inner target 絶対床。
///
/// ladder の深さは base 相対 (`base × 100`) ではなくこの絶対床から導く:
/// 最深 tighten = `max(user_eps / LADDER_DEEP_INNER_FLOOR, base × 100)`。
/// 床を 1e-10 = REF_EPS (1e-8, `dynamic_base_tighten` 参照) / 100 に置くのは、
/// これが 27e72910 で `user_eps ≤ 1e-6` の ladder が**既に到達している**最深
/// inner target だから。より緩い user_eps の ladder を同じ床まで伸ばすと、
/// inner target 集合の入れ子 (eps 単調性) が user_eps ≥ REF_EPS の領域で構成される:
/// 10 のべき乗の eps 遷移は仮数と rung 構成を保つので、この領域で任意の
/// user_eps に inner targets(user_eps) ⊇ inner targets(user_eps/10)。
/// user_eps < REF_EPS では base=1 に飽和し、`max(base × 100)` 項が床より深く
/// 掘る (inner target が user_eps と共に滑る別領域。入れ子は定義されない)。
/// `max(base × 100)` 項は旧 ladder の rung をどの user_eps でも drop しない
/// (rung drop は既存の収束事例を壊す)。
///
/// 実測根拠 (dfl001, lp_problems bench @1e-4): crossover 認証可能な
/// complementarity (comp 5.06e-6 ≤ LP_CERT_TOL 1e-4) は inner target 1e-10 の
/// attempt で初めて到達する (211 iters, @1e-6/1e-8 ladder で実測)。base 相対
/// 深度では user_eps=1e-4 → base=1000 → 最深 inner 1e-9 に止まり、緩い eps ほど
/// 深い床を持つ tighter eps より狭い探索域になって Stalled になる
/// (eps 単調性逆転) を修正する。
const LADDER_DEEP_INNER_FLOOR: f64 = 1e-10;

/// 深さ境界 (`user_eps / floor`) と deepen ループ比較用相対スラック。
/// tighten の 10 倍 rung 自体は f64 で厳密だが、mul/div は 10 乗境界で
/// ~1e-16 の相対 jitter を持つ。スラックなしだと境界 (例 1e-4/1e-10) の rung
/// 有無が丸めで反転し、ladder 形状が入力 eps のビットパターンに依存する。
const DEPTH_COMPARE_SLACK: f64 = 1e-9;

/// attempt loop の `(use_ruiz, tighten)` ladder を構築する。no-Ruiz only
/// (`no_ruiz_only`) なのは presolve が既に Ruiz-scaled 済み (二重 scale は誤り) か、
/// 呼び出し側が明示的に Ruiz を無効化した場合 (no-Ruiz fallback 経路など)。
///
/// ## eps 単調性不変条件 (use_ruiz_scaling=true の 2-lane ladder)
///
/// - 深い端は `LADDER_DEEP_INNER_FLOOR` まで (深さは絶対床から導く。const doc
///   参照)。user_eps ≥ REF_EPS で inner targets(user_eps) ⊇
///   inner targets(user_eps/10) が 10 乗刻みで入れ子に成立し、全 user_eps で
///   旧実装の rung 集合の superset。
/// - 順序はゆるい側受け start のまま: base (最も浅い tighten) から始め、
///   まず受理確率の高い深い側へ ×10 ずつ (受理済み attempt で break するため
///   成功経路は追加 rung のコストを払わない)、その後ゆるい側 base/10^j を
///   j = base の 1 まで全 decade 末尾に続ける。
///
/// no-Ruiz 単一 lane 分岐は上記の深さ拡張を適用しない (同 lane の深い lane は
/// lane death を介して same-lane の loose lane を skip させうる。below の
/// LISWET7 実測注記。この分岐の深い eps 救済は注記が指示する独立機構で、未実装)。
fn build_attempt_ladder(
    base_tighten: f64,
    user_eps: f64,
    no_ruiz_only: bool,
    use_ruiz_scaling: bool,
) -> Vec<(bool, f64)> {
    if no_ruiz_only || !use_ruiz_scaling {
        // 注意: ここに (base×100) lane を挟むと、深い 3 lane が bit-identical で
        // lane death を誘発し、後続の loose lane (base/10, 1) が skip される。
        // 実測 (2026-10-18 maros bench): LISWET7 が loose lane を証明に使っており
        // skip で PASS → STALLED に転落した (reg_retries=14485 の暴走)。
        // 深い eps への救済機構は現状存在しない。将来実装する場合もこの ladder への
        // 直接挿入ではなく明示的な機構で行うこと (挿入は
        // deep_lane_bit_identical_stall_does_not_skip_loose_lanes が bit 列で fail
        // として検出する)。
        let mut v = vec![(false, base_tighten), (false, base_tighten * 10.0)];
        if base_tighten > 10.0 {
            v.push((false, base_tighten / 10.0));
        }
        if base_tighten > 1.0 {
            v.push((false, 1.0));
        }
        v
    } else {
        let mut v = Vec::new();
        // 深い側: base から max(user_eps / LADDER_DEEP_INNER_FLOOR, base × 100)
        // まで ×10 ずつ。×100 項は旧 ladder の深度保存 (rung の drop なし)。
        // 絶対床から導く深さは「必要深さが f64 で表現可能」な領域で定義される。
        // `Tolerance::Custom` は有限正値なら任意の大きさを受理するため (例 1e300)、
        // user_eps / floor が inf になりうる。その場合 floor 派生深化は未定義
        // (入れ子単調性は表現可能領域の主張。const doc 参照) で、旧 ladder 形状
        // (base×100) に留め、ladder 長と rung 値の有限性を保証する。inf のまま
        // ループに入ると t も inf に到達し `t <= inf` が永远に真となって無限
        // 構成する (P2 レビュー指摘、sentinel: ladder_finite_for_degenerate_huge_eps)。
        let floor_depth = user_eps / LADDER_DEEP_INNER_FLOOR;
        let deep_limit = if floor_depth.is_finite() {
            floor_depth.max(base_tighten * 100.0)
        } else {
            base_tighten * 100.0
        } * (1.0 + DEPTH_COMPARE_SLACK);
        let mut t = base_tighten;
        while t <= deep_limit {
            v.push((true, t));
            v.push((false, t));
            t *= 10.0;
        }
        // ゆるい側: base/10 から 1 まで全 decade を降順で末尾に続ける。旧実装は
        // base/10 と 1 のみで中間 decade を欠いており (例 user_eps=1e-5 で
        // tighten=10 相当の inner target が無く)、1e-6 との inner 集合入れ子が
        // 成立しなかった (eps 単調性逆転のもう一方の穴)。
        let mut s = base_tighten;
        while s > 1.0 + DEPTH_COMPARE_SLACK {
            s /= 10.0;
            v.push((true, s));
            v.push((false, s));
        }
        v
    }
}

/// `IterationLimit` (per-attempt cap による強制打ち切り) で終わった attempt の
/// うち、証明書 score が最良のもの。`best` が浅い `Converged` に奪われても、
/// 延長すべき設定を失わないために別に保持する。
struct ProgressCandidate {
    config: (bool, f64),
    score: f64,
}

/// `attempts` ladder ((use_ruiz, tighten) の並び) を順に試し、`prove_optimal` を
/// 満たす最初の outcome で打ち切るか、決定的 stall (同一 lane 内で bit 同一な run が
/// `CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK` 回続く) と判定した lane の残り attempt を
/// スキップする (反対 lane は継続。両 lane dead で終了)。zero-Q (LP-forwarded)
/// solve では `lp_mint` による最終 mint 同一 predicate ゲートも受理条件に加わる
/// (`lp_mint_may_accept` の doc)。
/// `best`/`progress`/`iter_used` を更新する。
///
/// `best_src` は `best` を更新した直近 attempt の診断 id を保持する。実行した
/// 全 attempt (未採用・break 直前を含む) は `best` 選抜とは独立に診断 record
/// として必ず残る。公開 TimingBreakdown は postsolve と solve 窓の合計を持つが、
/// attempt ごとの wall / init / IPM / verification 内訳と回数はここに保持する
/// (plan §3.2)。
#[allow(clippy::too_many_arguments)]
fn run_attempt_ladder(
    problem: &QpProblem,
    presolve_result: &QpPresolveResult,
    runner: IpmRunner,
    opts: &mut SolverOptions,
    view: &ProblemView<'_>,
    user_eps: f64,
    user_max_iter: usize,
    total_deadline: Option<Instant>,
    attempts: &[(bool, f64)],
    lp_mint: Option<&crate::problem::LpProblem>,
    best: &mut Option<IpmOutcome>,
    progress: &mut Option<ProgressCandidate>,
    iter_used: &mut usize,
    best_src: &mut Option<u64>,
) {
    // use_ruiz ごとに直前 fingerprint を保持 (index: false=0, true=1)。attempts 列は
    // [(true,t),(false,t),(true,10t),(false,10t),...] と tighten 固定・use_ruiz 反転の
    // ペアを含むため、lane を跨いだ比較 (Ruiz flip のみのペア) は「tighten を変えても
    // 変化なし」の証拠にならない。同じ lane 内で tighten が異なる直前 attempt とのみ
    // 比較する。
    let mut prev_by_ruiz: [Option<(f64, AttemptFingerprint)>; 2] = [None, None];
    // 同一 lane 内で連続 bit 同一だった run の長さ (直近 attempt を含む)。tighten が
    // 変わって bit が変化したら 1 にリセットする。break は
    // CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK に到達したときのみ。
    let mut run_len_by_ruiz: [usize; 2] = [0, 0];
    // 決定的 stall と判定した lane は「その lane の残り attempt だけ」を飛ばす。
    // 打ち切りを ladder 全体 (両 lane) に効かせると、片方の lane
    // (例: use_ruiz=true) が bit 同一 stall に落ちただけで、まだ試していない
    // 反対 lane の attempt を巻き添えでスキップしてしまう。dfl001 はまさにこれで
    // 退化した: ruiz=true 側が tighten=1000/10000 で bit 同一 stall に潰れると、
    // 直後の唯一 certify 可能な (ruiz=false, tighten=10000) attempt (comp/kkt
    // ともに LP_CERT_TOL 以下) が実行されず Stalled になる。lane 単位に絞れば
    // 反対 lane は最後まで走る。両 lane が dead になった時のみ ladder を終える。
    let mut lane_dead = [false, false];

    for &(use_ruiz, tighten) in attempts.iter() {
        if let Some(d) = total_deadline {
            if Instant::now() >= d {
                break;
            }
        }
        if *iter_used >= user_max_iter {
            break;
        }
        // この lane は決定的 stall 済み: 残り attempt を飛ばす (反対 lane は継続)。
        if lane_dead[usize::from(use_ruiz)] {
            continue;
        }
        let remaining = user_max_iter.saturating_sub(*iter_used);
        let per_attempt_cap = MAX_ITER_PER_ATTEMPT.min(remaining);
        opts.deadline = total_deadline;
        opts.timeout_secs = None;
        opts.ipm.max_iter = per_attempt_cap;
        opts.use_ruiz_scaling = use_ruiz;
        opts.ipm.eps = (user_eps / tighten).max(crate::qp::ipm_core::IPM_EPS_NOISE_FLOOR);

        // 診断: runner 呼び出しを挟んで attempt record を必ず確定する。採用判定・
        // break より前に record するので、proven break や lane death でも未採用
        // attempt の時間・回数が取りこぼされない (plan §3.2)。
        let attempt_start = begin_attempt(AttemptKind::Ladder, use_ruiz, tighten);
        let rec_id = attempt_start.id;
        let outcome = runner(problem, presolve_result, opts, user_eps);
        let attempt_rec = finish_attempt(
            attempt_start,
            AttemptOutcomeBits {
                termination: Some(outcome.termination),
                iterations: outcome.iterations as u64,
                numerical_failure: outcome.numerical_failure,
                infeasibility_claim: outcome.infeasibility_status.is_some(),
            },
        );
        record_attempt(attempt_rec);
        if outcome.termination == IpmTermination::ResourceExhausted {
            record_resource_stop(outcome, rec_id, iter_used, best, best_src);
            break;
        }
        let outcome_satisfies = outcome.satisfies_eps(user_eps);
        // 受理 = satisfies_eps + native prove_optimal + (zero-Q 経路なら) 最終
        // mint と同一 predicate の LP ゲート (`lp_mint_may_accept` の doc)。
        let outcome_proven = outcome_satisfies
            && outcome_proves_optimal(&outcome, view, user_eps)
            && lp_mint_may_accept(lp_mint, &outcome);
        *iter_used = iter_used.saturating_add(charged_iterations(&outcome, per_attempt_cap));

        // `best` とは独立に、延長可能な (cap で切られた) attempt を保持する。
        // 浅い inner Converged が best になっても延長先を失わない (LISWET7)。
        if outcome.termination == IpmTermination::IterationLimit {
            let score = outcome_certificate_score(&outcome, view, user_eps);
            if progress
                .as_ref()
                .is_none_or(|p| score.total_cmp(&p.score).is_lt())
            {
                *progress = Some(ProgressCandidate {
                    config: (use_ruiz, tighten),
                    score,
                });
            }
        }

        if outcome_proven && finite_mint_may_replace(best) {
            // eps 許容の prove_optimal mint は、受理部で検証済み (ray/Farkas) の
            // 構造的判定を上書きできない (`finite_mint_may_replace` の doc)。
            *best = Some(outcome);
            *best_src = Some(rec_id);
            break;
        }
        // 同一 lane (use_ruiz) 内で tighten を変えても bit 同一な run が
        // CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK 回続いたら、その lane を
        // 決定的 stall と判定して残り attempt をスキップする (下の lane_dead)。
        // 2 連続だけでは早計 (dfl001: tighten=100→1000 で 2 連続
        // 同一でも 3 投目の tighten=10000 で iter が変化し脱出できた)。
        // termination==Converged (scaled 空間では収束したが元空間 eps に届かない
        // 精度床) は「inner eps を変えれば結果も変わる」が定義そのものなので run を
        // リセットし打ち切り対象から外す — tighten ladder はその救済機構。
        let lane = usize::from(use_ruiz);
        let is_converged = outcome.termination == IpmTermination::Converged;
        let bit_matches_prev = !is_converged
            && prev_by_ruiz[lane]
                .as_ref()
                .is_some_and(|(prev_tighten, prev)| {
                    *prev_tighten != tighten && attempts_bitwise_identical(prev, &outcome)
                });
        run_len_by_ruiz[lane] = if is_converged {
            0
        } else if bit_matches_prev {
            run_len_by_ruiz[lane] + 1
        } else {
            1
        };
        prev_by_ruiz[lane] = Some((tighten, AttemptFingerprint::of(&outcome)));
        match &*best {
            None => {
                *best = Some(outcome);
                *best_src = Some(rec_id);
            }
            Some(prev) if outcome_is_better_candidate(&outcome, prev, view, user_eps) => {
                *best = Some(outcome);
                *best_src = Some(rec_id);
            }
            _ => {}
        }
        if run_len_by_ruiz[lane] >= CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK {
            // この lane のみ dead 化。両 lane が dead になったら ladder 終了。
            lane_dead[lane] = true;
            if lane_dead.iter().all(|&d| d) {
                break;
            }
        }
    }
}

/// 1 attempt が `iter_used` (= `user_max_iter` 予算) に課金する反復数。
///
/// `IpmOutcome::iterations` は inner ループの実消費で、予算を使い切った場合のみ
/// `granted` と一致する (`solve_ippmm_inner_confined` は break 時に必ず
/// `iterations_consumed` を確定させ、break なしの終端でのみ `max_iter` を入れる)。
/// したがって成否によらずこれが正しい課金額であり、`granted` は上振れ clamp に
/// だけ使う。
///
/// 失敗 attempt に `granted` を丸ごと課金してはならない: `granted` は延長 attempt
/// では残予算全体 (既定の `max_iter = usize::MAX` では実質無限) なので、stall で
/// 早期終了した 1 回の延長が `iter_used` を飽和させ、下流の
/// `run_no_presolve_fallback` を無条件にスキップさせる。
fn charged_iterations(outcome: &IpmOutcome, granted: usize) -> usize {
    outcome.iterations.min(granted)
}

fn outcome_proves_optimal(outcome: &IpmOutcome, view: &ProblemView<'_>, user_eps: f64) -> bool {
    if !outcome.satisfies_eps(user_eps) {
        return false;
    }
    prove_optimal(
        view,
        &outcome.solution,
        &outcome.dual_solution,
        &outcome.bound_duals,
        outcome.duality_gap_rel,
        user_eps,
    )
    .is_ok()
}

/// LP-forwarded (zero-Q) 経路の ladder 受理に追加される LP mint ゲート。
///
/// zero-Q solve の最終 status は `certify_lp_ipm_with_crossover` +
/// `solve_lp_with_ipm_backend` 最終 `guard_lp_optimal` が **固定 LP_CERT_TOL と
/// payload 再構築後**の証明書で mint される。ladder 内部の native
/// `prove_optimal(user_eps)` はこれと別 predicate であり、実測で ken-18 @1e-4 は
/// 最初の rung が native で user_eps を証明して break した直後、payload 再構築後の
/// mint が同一 iterate を demote して SuboptimalSolution に落ちた (native comp
/// 1.03e-7 → 変換後 guard は残差 > LP_CERT_TOL で reject。/tmp/opencode/epsmono
/// /ken-18_ipm_1e-4b.log 実測 trace)。mint 実装と共有の
/// `lp_ipm_mint_accepts` に受理候補を通すことで、ladder は「最終 mint が棄てる
/// rung」で打ち切らずに探索を継続する。`lp_mint = None` (真 QP 経路: 最終 mint
/// はこのゲートを通らない) は常に受理を通す。
fn lp_mint_may_accept(lp_mint: Option<&crate::problem::LpProblem>, outcome: &IpmOutcome) -> bool {
    let Some(lp) = lp_mint else {
        return true;
    };
    let candidate = SolverResult {
        status: SolveStatus::Optimal,
        objective: outcome.objective,
        solution: outcome.solution.clone(),
        dual_solution: outcome.dual_solution.clone(),
        bound_duals: outcome.bound_duals.clone(),
        ..Default::default()
    };
    crate::qp::lp_dispatch::lp_ipm_mint_accepts(lp, &candidate)
}

/// `solve_ipm_with_runner` が受理ゲートに使う LP ミラーを構築する。zero-Q
/// (LP-forwarded) の solve は最終 status が lp_dispatch の crossover mint (payload
/// 再構築後・固定 LP_CERT_TOL) で mint され、ladder の native
/// prove_optimal(user_eps) とは別 predicate になる。受理を最終 mint と単一
/// certificate 化するため、この solve が最終 mint に使う LP ミラーを 1 回だけ
/// 構築して受理ゲートに渡す。真 QP は `None` (mint ゲートは通らない)。構築失敗
/// (QpProblem の検証を考えると発生しえない) は `None` = ゲートなしの旧受理意味へ
/// conservative に倒す。production で zero-Q の solve_ipm は lp_dispatch の lp-ipm
/// 路からしか到達しない (dispatch_solve_qp は is_zero_q を solve_as_lp へ forward
/// する)。
fn lp_mint_mirror(problem: &QpProblem) -> Option<crate::problem::LpProblem> {
    if !problem.is_zero_q() {
        return None;
    }
    crate::problem::LpProblem::new_general(
        problem.c.clone(),
        problem.a.clone(),
        problem.b.clone(),
        problem.constraint_types.clone(),
        problem.bounds.clone(),
        None,
    )
    .ok()
}

/// 現在の best が受理条件 (native prove_optimal + zero-Q なら `lp_mint_may_accept`
/// の最終 mint ゲート) を満たすか。
fn best_is_proven(
    best: &Option<IpmOutcome>,
    view: &ProblemView<'_>,
    user_eps: f64,
    lp_mint: Option<&crate::problem::LpProblem>,
) -> bool {
    best.as_ref().is_some_and(|b| {
        outcome_proves_optimal(b, view, user_eps) && lp_mint_may_accept(lp_mint, b)
    })
}

fn outcome_certificate_score(outcome: &IpmOutcome, view: &ProblemView<'_>, user_eps: f64) -> f64 {
    if outcome.solution.is_empty() || outcome.numerical_failure {
        return f64::INFINITY;
    }
    match prove_optimal(
        view,
        &outcome.solution,
        &outcome.dual_solution,
        &outcome.bound_duals,
        outcome.duality_gap_rel,
        user_eps,
    ) {
        Ok(_) => 0.0,
        Err(not_proven) => outcome
            .quality_score()
            .max(not_proven.stationarity_rel.abs())
            .max(not_proven.primal_residual_rel.abs())
            .max(not_proven.bound_violation.abs())
            .max(not_proven.complementarity_rel.abs())
            .max(not_proven.duality_gap_rel.abs())
            .max(not_proven.dual_sign_violation.abs()),
    }
}

/// `infeasibility_status` を「確定判定として扱うか」を返す。
///
/// 確定判定 = 独立 ray / Farkas 検証を通過した proven、または `NonConvex`
/// (慣性修正による構造的主張であり ray/Farkas 系ではないため検証ゲートの
/// 対象外)。未証明 (proven=false) の検出器ヒューリスティック判定は含まない。
fn infeasibility_is_final(outcome: &IpmOutcome) -> bool {
    match outcome.infeasibility_status {
        Some(crate::problem::SolveStatus::NonConvex(_)) => true,
        Some(_) => outcome.infeasibility_proven,
        None => false,
    }
}

/// 有限 (Optimal 系) outcome が現 `best` を上書きしてよいか。受理部で ray /
/// Farkas 検証を通過した構造的判定 (eps-free の証明) は、eps 許容の
/// `prove_optimal` mint では上書きできない — `outcome_is_better_candidate` の
/// 「検証済み判定は有限 iterate より絶対優先」と同じ審判順を、ladder の
/// proven break・延長 attempt・no-presolve fallback の 3 上書き点に一律適用する
/// (sentinel: tests/qp_truly_unbounded_ray_certified_consistency.rs。真に非有界な問題で
/// 別 lane の検証済み Unbounded を KKT 残差 ≤ eps の打刻が打ち消した)。
fn finite_mint_may_replace(best: &Option<IpmOutcome>) -> bool {
    !best.as_ref().is_some_and(infeasibility_is_final)
}

fn record_resource_stop(
    outcome: IpmOutcome,
    id: u64,
    used: &mut usize,
    best: &mut Option<IpmOutcome>,
    src: &mut Option<u64>,
) {
    *used = used.saturating_add(outcome.iterations);
    if finite_mint_may_replace(best) {
        *best = Some(outcome);
        *src = Some(id);
    }
}

/// `candidate` が `incumbent` に取って代わる最良候補か。
///
/// infeasibility status の優先は「検証済みかどうか」で決まる (2026-11 変更):
/// 検証済み (final) 判定は有限 iterate より絶対優先、未証明判定は score 比較に
/// 降ろす。旧実装は検出器由来の未証明判定にも絶対優先を与えていたが、受理部に
/// ray/Farkas 検証が無い状態で QFORPLAN@1e-8 の偽 Unbounded が fallback の真
/// 最適点より優先される誤報告が実測された (fallback_can_replace_unproven doc)。
fn outcome_is_better_candidate(
    candidate: &IpmOutcome,
    incumbent: &IpmOutcome,
    view: &ProblemView<'_>,
    user_eps: f64,
) -> bool {
    match (
        candidate.infeasibility_status.is_some(),
        incumbent.infeasibility_status.is_some(),
    ) {
        // 検証済み判定のみが有限 iterate に勝てる。未証明判定は有限候補を置換できない。
        (true, false) => return infeasibility_is_final(candidate),
        // 有限候補は未証明の infeasibility incumbent を置換できる。検証済み判定は守る。
        (false, true) => return !infeasibility_is_final(incumbent),
        // proven が unproven を置換可。同格 (both proven / both unproven) は現順位維持。
        (true, true) => {
            return infeasibility_is_final(candidate) && !infeasibility_is_final(incumbent)
        }
        (false, false) => {}
    }

    let candidate_score = outcome_certificate_score(candidate, view, user_eps);
    let incumbent_score = outcome_certificate_score(incumbent, view, user_eps);
    match candidate_score.total_cmp(&incumbent_score) {
        std::cmp::Ordering::Less => true,
        std::cmp::Ordering::Greater => false,
        std::cmp::Ordering::Equal => candidate.objective.total_cmp(&incumbent.objective).is_lt(),
    }
}

/// 2 連続 attempt が bit 同一の iterate で終わったか (決定的 stall の検出)。
///
/// tighten だけが違う attempt は、stall が inner eps に依存しない位置で起きると
/// 完全に同じ軌道をなぞる (QPLIB_0018: 6 attempt 全てが iter 61 で同一 stall)。
/// bit 同一なら以降の attempt も同じ結果にしかならないため打ち切る。
fn attempts_bitwise_identical(prev: &AttemptFingerprint, outcome: &IpmOutcome) -> bool {
    prev.iterations == outcome.iterations
        && prev.objective_bits == outcome.objective.to_bits()
        && slices_bitwise_equal(&prev.solution, &outcome.solution)
        && slices_bitwise_equal(&prev.dual_solution, &outcome.dual_solution)
}

fn slices_bitwise_equal(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// 直前 attempt の同一性判定に必要な最小コピー。
struct AttemptFingerprint {
    iterations: usize,
    objective_bits: u64,
    solution: Vec<f64>,
    dual_solution: Vec<f64>,
}

impl AttemptFingerprint {
    fn of(outcome: &IpmOutcome) -> Self {
        Self {
            iterations: outcome.iterations,
            objective_bits: outcome.objective.to_bits(),
            solution: outcome.solution.clone(),
            dual_solution: outcome.dual_solution.clone(),
        }
    }
}

/// no-presolve fallback が未証明 incumbent を置換してよいか。
///
/// ## 優先順位の意味 (2026-11 変更)
///
/// 旧実装は `incumbent.infeasibility_status` が有るだけで無条件に false を返し、
/// **未検証の構造判定を絶対優先**していた。しかしその判定の出所は検出器受理
/// (Newton 方向ヒューリスティック) であり ray/Farkas 検証を通っていない。
/// QFORPLAN@1e-8 の実測 (調査 REPORT /tmp/opencode/inv_eps_anom §1、HiGHS 1.15.1
/// オラクルが bounded + obj=7.4566314758e9 を証明済み) では、fallback が真の
/// 最適点 (obj=7.456631e9, kkt=3.9e-9, comp=3.945e-8) を 52 iter で発見してい
/// ながら、この絶対優先規則と satisfies_eps(1e-8) ゲート (comp 3.945e-8 > 1e-8)
/// の組み合わせで置換が拒否され、finalize が偽 Unbounded を確定応答として返した。
///
/// 新意味: 絶対優先するのは**検証済み確定判定** (独立 ray/Farkas 証明を通過した
/// proven、または NonConvex) のみ。未証明の infeasibility status は有限候補と
/// score 比較で競い、数値的に優れた有限候補が勝つ。これにより eps=1e-6/1e-8 で
/// 証明ゲートの偶然の合否だけが判定をフリップさせる構造を解消する。
fn fallback_can_replace_unproven(
    fallback: &IpmOutcome,
    incumbent: &IpmOutcome,
    view: &ProblemView<'_>,
    user_eps: f64,
) -> bool {
    if infeasibility_is_final(incumbent) {
        return false;
    }
    outcome_is_better_candidate(fallback, incumbent, view, user_eps)
        && fallback.objective.total_cmp(&incumbent.objective).is_le()
}

/// Q が対角なら s_j=1/√Q_jj の column scaling で Q'_jj=1 に均等化し、解後 x_orig=D·x_scaled で復元。
///
/// Returns [`SolverResult`] with [`SolveStatus::NumericalError`] immediately if
/// `options` fails validation (negative timeout, zero threads, etc.).
pub fn solve_ipm(problem: &QpProblem, options: &SolverOptions) -> SolverResult {
    if options.validate().is_err() {
        return SolverResult::numerical_error();
    }
    // 診断: solve_ipm 全体 (q-diag scaling・runner・unscale・外側 guard 含む) を
    // RAII ガードで計時する。drop が全 early return 経路を覆うため、診断は
    // いつの return でも取りこぼれない (plan §3.1/§3.2)。
    let _diag_guard = SolveDiagGuard::begin();
    // `eliminated_cols` is structural (q-diag column scaling preserves which columns
    // are A-empty/Q-empty and which presolve removes), so the mask derived inside
    // `solve_ipm_with_runner` on the scaled problem is valid for the guard on the
    // original problem after unscale.
    if let Some((scaled_problem, col_scales)) = try_q_diagonal_scaling(problem) {
        let scaled_options = scale_warm_start_for_q_diag(options, &col_scales);
        let (mut result, eliminated_cols) =
            solve_ipm_with_runner(&scaled_problem, &scaled_options, run_ipm_with_user_eps);
        unscale_q_diagonal(&mut result, &col_scales, problem);
        return guard_qp_optimal(result, problem, &eliminated_cols);
    }
    let (result, eliminated_cols) = solve_ipm_with_runner(problem, options, run_ipm_with_user_eps);
    guard_qp_optimal(result, problem, &eliminated_cols)
}

/// warm_start_qp.x を Q-diag column scaling (x_orig = D·x_scaled) の inverse で scaled 空間に翻訳。
/// y / mu は scaling 不変。長さ不一致は B-2 で扱うため drop + 警告。
fn scale_warm_start_for_q_diag(options: &SolverOptions, col_scales: &[f64]) -> SolverOptions {
    let mut scaled = options.clone();
    if let Some(ws) = scaled.warm_start_qp.as_mut() {
        if ws.x.len() == col_scales.len() {
            for j in 0..col_scales.len() {
                ws.x[j] /= col_scales[j];
            }
        } else {
            log::warn!(
                "warm_start_qp ignored: q_diag_scaling dim mismatch (x: {}, scales: {})",
                ws.x.len(),
                col_scales.len()
            );
            scaled.warm_start_qp = None;
        }
    }
    scaled
}

fn try_q_diagonal_scaling(problem: &QpProblem) -> Option<(QpProblem, Vec<f64>)> {
    let n = problem.num_vars;
    if n == 0 {
        return None;
    }

    let mut q_diag = vec![0.0_f64; n];
    for col in 0..n {
        let cs = problem.q.col_ptr()[col];
        let ce = problem.q.col_ptr()[col + 1];
        for k in cs..ce {
            if problem.q.row_ind()[k] == col {
                q_diag[col] = problem.q.values()[k];
            }
        }
    }

    // Gate 1: each off-diagonal entry is compared against the local diagonal scale
    // min(|Q_ii|, |Q_jj|) so that a dominant unrelated diagonal (e.g. Q_kk >> Q_ii)
    // cannot accept an off-diagonal that would be amplified by column scaling
    // (s_j = 1/√Q_jj amplifies Q_ij by 1/√(Q_ii·Q_jj)).
    for col in 0..n {
        let cs = problem.q.col_ptr()[col];
        let ce = problem.q.col_ptr()[col + 1];
        for k in cs..ce {
            let row = problem.q.row_ind()[k];
            if row != col {
                let local_scale = q_diag[row].abs().min(q_diag[col].abs());
                let offdiag_eps = Q_OFFDIAG_REL * local_scale + UNDERFLOW_GUARD;
                if problem.q.values()[k].abs() > offdiag_eps {
                    return None;
                }
            }
        }
    }

    // Gates 2 & 3: use Q_DIAG_SCALING_MIN as the floor for diagonal-positive
    // check. Scaling columns with Q_jj < Q_DIAG_SCALING_MIN produces extreme scale
    // factors (1/√Q_jj > 1e5) that destabilise the IPM.
    let mut q_pos_min = f64::INFINITY;
    let mut q_pos_max = 0.0_f64;
    for &v in &q_diag {
        if v > Q_DIAG_SCALING_MIN {
            q_pos_min = q_pos_min.min(v);
            q_pos_max = q_pos_max.max(v);
        }
    }
    if !q_pos_min.is_finite() || q_pos_max <= 0.0 {
        return None;
    }
    // Gate on Q diagonal range: only scale when range >= Q_DIAG_RANGE_TRIGGER, since
    // narrow-range Q does not benefit from diagonal scaling.
    if q_pos_max / q_pos_min < Q_DIAG_RANGE_TRIGGER {
        return None;
    }

    // s_j = 1/√Q_jj (Q_jj=0 の LP-like 列は s_j=1)、Q'_jj = 1。
    let mut col_scales = vec![1.0_f64; n];
    for j in 0..n {
        if q_diag[j] > Q_DIAG_SCALING_MIN {
            col_scales[j] = 1.0 / q_diag[j].sqrt();
        }
    }

    let mut q_s = problem.q.clone();
    for col in 0..n {
        let cs = q_s.col_ptr()[col];
        let ce = q_s.col_ptr()[col + 1];
        for k in cs..ce {
            let row = q_s.row_ind()[k];
            q_s.values_mut()[k] *= col_scales[row] * col_scales[col];
        }
    }

    // A' = A D (column-scale)
    let mut a_s = problem.a.clone();
    for col in 0..n {
        let cs = a_s.col_ptr()[col];
        let ce = a_s.col_ptr()[col + 1];
        let s = col_scales[col];
        for k in cs..ce {
            a_s.values_mut()[k] *= s;
        }
    }

    // c' = D c (column-scale)
    let c_s: Vec<f64> = problem
        .c
        .iter()
        .enumerate()
        .map(|(j, &v)| v * col_scales[j])
        .collect();

    // bounds' = bounds / D (s_j > 0 なので符号変わらず)
    let bounds_s: Vec<(f64, f64)> = problem
        .bounds
        .iter()
        .enumerate()
        .map(|(j, &(lb, ub))| (lb / col_scales[j], ub / col_scales[j]))
        .collect();

    // QpProblem を作る (b は不変、constraint_types も不変)。
    // obj_offset は scaling 不変なため orig から引き継ぐ。
    let mut scaled = match QpProblem::new(
        q_s,
        c_s,
        a_s,
        problem.b.clone(),
        bounds_s,
        problem.constraint_types.clone(),
    ) {
        Ok(p) => p,
        Err(err) => {
            log::warn!(
                "Q-diagonal scaling produced a non-constructible QpProblem ({err}); \
                 skipping diagonal scaling"
            );
            return None;
        }
    };
    scaled.obj_offset = problem.obj_offset;

    Some((scaled, col_scales))
}

/// `try_q_diagonal_scaling` で行った column scaling を逆変換する。
/// x_orig = D × x_scaled, y は不変, y_lb/y_ub /= D.
fn unscale_q_diagonal(result: &mut SolverResult, col_scales: &[f64], orig_problem: &QpProblem) {
    let n = orig_problem.num_vars;
    if result.solution.len() == n {
        for j in 0..n {
            result.solution[j] *= col_scales[j];
        }
    }
    // y は scaling 不変。bound_duals layout = [y_lb 群; y_ub 群]。
    if !result.bound_duals.is_empty() {
        let expected_bound_duals = orig_problem
            .bounds
            .iter()
            .filter(|&&(lb, _)| lb.is_finite())
            .count()
            + orig_problem
                .bounds
                .iter()
                .filter(|&&(_, ub)| ub.is_finite())
                .count();
        assert_eq!(
            result.bound_duals.len(),
            expected_bound_duals,
            "Q diagonal unscale requires one bound dual per finite bound"
        );
        let mut idx = 0_usize;
        for (j, &(lb, _)) in orig_problem.bounds.iter().enumerate() {
            if lb.is_finite() {
                result.bound_duals[idx] /= col_scales[j];
                idx += 1;
            }
        }
        for (j, &(_, ub)) in orig_problem.bounds.iter().enumerate() {
            if ub.is_finite() {
                result.bound_duals[idx] /= col_scales[j];
                idx += 1;
            }
        }
    }
}

/// Returns the solved `SolverResult` plus the presolve elimination mask
/// (`col_map[j].is_none()`). The mask is forwarded to `guard_qp_optimal` so the
/// outer guard applies the same EmptyCol stationarity convention as `finalize_outcome`.
fn solve_ipm_with_runner(
    problem: &QpProblem,
    options: &SolverOptions,
    runner: IpmRunner,
) -> (SolverResult, Vec<bool>) {
    let start_time = Instant::now();
    let mut opts = options.clone();
    let n_orig = problem.num_vars;

    // 巨大 QP の presolve 内 hot loop でも deadline を見られるよう先に固定。
    if opts.deadline.is_none() {
        if let Some(secs) = opts.timeout_secs {
            opts.deadline = Some(start_time + std::time::Duration::from_secs_f64(secs));
            opts.timeout_secs = None;
        }
    }
    let total_deadline = opts.deadline;
    let user_eps = opts.ipm_eps();
    // The requested accuracy is captured in `user_eps`; from here on `opts` is
    // the *inner* option set. A still-set `tolerance` would make every
    // downstream `ipm_eps()` (IPPMM convergence target, Ruiz eps adjustment)
    // return `user_eps` and silently bypass the attempt loop's
    // `opts.ipm.eps = user_eps / tighten` inner-target tightening — the IPM
    // then stops at user_eps aggregate accuracy, prove_optimal fails on the
    // stricter component-wise check, and postsolve refine burns the whole
    // budget grinding an under-converged iterate (POWELL20: 0.5s → 1000s).
    opts.tolerance = None;

    // presolve hot loop は deadline を見る (qp_transforms/driver.rs) が、巨大問題では
    // presolve だけで deadline 予算を食い切り IPM が走れなくなる。この上限は
    // 「presolve に予算を配分するか IPM に回すか」の予算配分ガード (時間予算 proxy)。
    // n か m のどちらかが上限超なら presolve を skip し IPM に予算を残す。
    // 診断: presolve はトップレベル排他的 bucket の子なので境界時計 1 組だけ
    // (QP route では元々未設定だった presolve 時間をここで初めて計上する)。
    let t_presolve = Instant::now();
    let presolve_result = if opts.presolve
        && problem.num_vars <= crate::tolerances::LARGE_PROBLEM_THRESHOLD
        && problem.num_constraints <= crate::tolerances::LARGE_PROBLEM_THRESHOLD
    {
        let phase1 = run_qp_presolve_phase1(problem, &opts);
        if opts.presolve_phase2 {
            run_qp_presolve_phase2(phase1, &opts)
        } else {
            phase1
        }
    } else {
        crate::presolve::QpPresolveResult::no_reduction(problem)
    };
    with_solve_diag(|d| d.presolve_us += t_presolve.elapsed().as_micros() as u64);
    // presolve が物理削除した col の mask (core.rs::run_ipm_with と同方式)。
    // finalize の prove_optimal と外側 guard_qp_optimal が orig 空間 stationarity を
    // 評価する際、LP-style 完全孤立 EmptyCol (A 列空 AND Q 列空) を kkt_residual_rel が
    // skip するために必要。これを欠くと IPM 解に含まれない EmptyCol の bd=0 慣例値が
    // spurious 残差を生み、valid presolved Optimal が false-demote される (kkt.rs の
    // narrow 条件は非空列の本物の stationarity 違反は決して skip しないため AFIRO 等は安全)。
    let eliminated_cols: Vec<bool> = presolve_result
        .col_map
        .iter()
        .map(|c| c.is_none())
        .collect();

    if presolve_result.presolve_status == QpPresolveStatus::Infeasible {
        return (SolverResult::infeasible(), eliminated_cols);
    }
    if presolve_result.presolve_status == QpPresolveStatus::Unbounded {
        return (SolverResult::unbounded(), eliminated_cols);
    }

    let view = ProblemView {
        q: &problem.q,
        a: &problem.a,
        c: &problem.c,
        b: &problem.b,
        bounds: &problem.bounds,
        constraint_types: &problem.constraint_types,
        eliminated_cols: &eliminated_cols,
    };

    if total_deadline.is_some_and(|d| Instant::now() >= d) {
        let t_final = Instant::now();
        let r = finalize_outcome(
            IpmOutcome::empty(),
            user_eps,
            n_orig,
            total_deadline,
            false,
            &view,
        );
        with_solve_diag(|d| d.final_verification_us += t_final.elapsed().as_micros() as u64);
        return (r, eliminated_cols);
    }

    // presolve Ruiz 済なら IPM 側で重ね掛けしない (二重 scale で誤収束する)。
    let presolve_did_ruiz = presolve_result.ruiz_scaler.is_some();
    let mut best: Option<IpmOutcome> = None;
    let mut progress: Option<ProgressCandidate> = None;
    // 診断: best を最後に入れた attempt の id。finalize が採用した outcome の
    // 発生元を published フラグで結ぶ (未採用 attempt と区別するため)。
    let mut best_src: Option<u64> = None;

    let user_max_iter = options.ipm.max_iter;
    let mut iter_used: usize = 0;

    // zero-Q (LP-forwarded) 経路の受理を最終 mint と単一 certificate 化する LP
    // ミラー (`lp_mint_mirror` の doc)。
    let lp_mint = lp_mint_mirror(problem);

    let base_tighten = dynamic_base_tighten(user_eps);
    let attempts = build_attempt_ladder(
        base_tighten,
        user_eps,
        presolve_did_ruiz,
        options.use_ruiz_scaling,
    );

    opts.schur_hint = Some(crate::qp::ipm_core::ippmm::probe_schur_decision(
        &presolve_result.reduced,
        &opts,
    ));

    run_attempt_ladder(
        problem,
        &presolve_result,
        runner,
        &mut opts,
        &view,
        user_eps,
        user_max_iter,
        total_deadline,
        &attempts,
        lp_mint.as_ref(),
        &mut best,
        &mut progress,
        &mut iter_used,
        &mut best_src,
    );

    let mut best_ok = best_is_proven(&best, &view, user_eps, lp_mint.as_ref());

    // 未証明のまま終わった場合、cap で切られた (IterationLimit) attempt が
    // あればその設定を 1 回だけ延長する。`best` 自体が IterationLimit とは
    // 限らない: LISWET7 @ eps=1e-6 では tighten=1 の浅い inner Converged
    // (元空間 comp≈4.8e-4) が証明書 score で深い IterationLimit
    // (comp≈5e-2) に勝ち best になるが、延長すべきなのは後者。
    // 延長は残り予算/deadline に有界で、受理は prove_optimal がゲートする。
    let ext_config = progress.as_ref().map(|p| p.config);
    let exhausted = |best: &Option<IpmOutcome>| {
        best.as_ref()
            .is_some_and(|o| o.termination == IpmTermination::ResourceExhausted)
    };
    let needs_extension = !best_ok && !exhausted(&best) && ext_config.is_some();
    if needs_extension {
        best_ok = extend_iteration_limit_attempt(
            problem,
            &presolve_result,
            runner,
            &mut opts,
            &view,
            user_eps,
            user_max_iter,
            total_deadline,
            ext_config,
            lp_mint.as_ref(),
            &mut best,
            &mut iter_used,
            &mut best_src,
        );
    }

    // No-presolve fallback: when presolve+Ruiz path fails for small problems, run
    // the inner IPM directly on the original problem. Size-gated to avoid overhead
    // on problems too large to re-solve without reduction. `best_ok` is preserved
    // correctly across the extension attempt above (stays false if still unproven).
    if !best_ok && !exhausted(&best) && presolve_did_ruiz && n_orig <= NO_PRESOLVE_FALLBACK_LIMIT {
        run_no_presolve_fallback(
            problem,
            runner,
            &mut opts,
            &view,
            user_eps,
            base_tighten,
            user_max_iter,
            total_deadline,
            lp_mint.as_ref(),
            &mut best,
            &mut iter_used,
            &mut best_src,
        );
    }

    let mut outcome = best.unwrap_or_else(IpmOutcome::empty);

    // 診断: finalize (受理判定・status 変換) + Ruiz 歪み guard の wall は
    // トップレベル final_verification bucket。early な deadline return 経路とは
    // 別経路なのでここで別途計上する。
    let t_final = Instant::now();
    // Ruiz 歪みで偽陽性した LocallyOptimal を、元問題 Q の Gershgorin PSD 判定で打ち消す。
    if outcome.is_locally_optimal {
        let ic = crate::qp::ipm_core::kkt::compute_inertia_correction(&problem.q);
        if ic == 0.0 {
            outcome.is_locally_optimal = false;
        }
    }

    let cancelled = options.cancel_requested();
    let mut r = finalize_outcome(outcome, user_eps, n_orig, total_deadline, cancelled, &view);
    with_solve_diag(|d| d.final_verification_us += t_final.elapsed().as_micros() as u64);
    // R3: QP 経路で未設定だった presolve/solve と受理 outcome 基準だった postsolve
    // fields を、診断スナップショットの全 attempt 集計で填充する。
    fill_public_timing_fields(&mut r);
    // 採用 attempt の id を結ぶ (best が無かった solve では何も立たない)。
    if let Some(src) = best_src {
        mark_published_attempt(src);
    }
    (r, eliminated_cols)
}

/// 公開 TimingBreakdown を診断の全 attempt 集計から填充する。postsolve は全 attempt
/// の段別累計を用い、公開合計と各 stage field の整合性を保つ。
///
/// - `solve_us` = 全 attempt wall 合計 − 全 attempt postsolve 合計。全 attempt
///   (未採用・延長・fallback 含む) の求解本体時間で、caller が「解にかかった
///   時間」として体感する値から postsolve を除いた窓。
/// - 公開 `postsolve_us` と各 postsolve stage は全 attempt の合計 (未採用・延長・
///   fallback 含む)。
fn fill_public_timing_fields(r: &mut crate::problem::SolverResult) {
    let mut qp_fill = (0u64, 0u64, 0u64);
    with_solve_diag(|d| {
        qp_fill.0 = d.presolve_us;
        qp_fill.1 = d.attempts_wall_sum_us();
        qp_fill.2 = d.attempts.iter().map(|a| a.postsolve_us).sum();
    });
    let (presolve_fill, attempts_wall_us, attempts_postsolve_us) = qp_fill;
    let postsolve = crate::qp::diagnostics::current_solve_postsolve_stages();
    debug_assert_eq!(postsolve.total_us(), attempts_postsolve_us);
    let tb = r
        .timing_breakdown
        .get_or_insert_with(crate::problem::TimingBreakdown::default);
    tb.presolve_us = presolve_fill;
    tb.solve_us = attempts_wall_us.saturating_sub(attempts_postsolve_us);
    tb.postsolve_us = postsolve.total_us();
    tb.postsolve_map_us = postsolve.map_us;
    tb.postsolve_lsq_us = postsolve.lsq_us;
    tb.postsolve_recovery_us = postsolve.recovery_us;
    tb.postsolve_refine_us = postsolve.refine_us;
    tb.postsolve_krylov_ir_us = postsolve.krylov_ir_us;
}

/// `solve_ipm_with_runner` の attempt ループを抜けた時点で best が未証明かつ
/// cap 打ち切り (IterationLimit。genuine な stall / 収束 / deadline ではない)
/// の attempt があれば、その (use_ruiz, tighten) のまま残り予算全部を使って
/// 1 回だけ延長する。呼び出し元は `needs_extension` を確認済みのときのみ呼ぶため、
/// 返り値は「延長を試みた結果の best_ok」であり、延長不発火時は常に `false`
/// (呼び出し前の `best_ok` と同値) を返す。
///
/// deadline と残 iter 予算の両方で有界 (無限ループ・多重延長なし):
/// `remaining_ext = user_max_iter - iter_used` を `opts.ipm.max_iter` に渡し、
/// `total_deadline` 到達済みなら発火しない。
#[allow(clippy::too_many_arguments)]
fn extend_iteration_limit_attempt(
    problem: &QpProblem,
    presolve_result: &QpPresolveResult,
    runner: IpmRunner,
    opts: &mut SolverOptions,
    view: &ProblemView<'_>,
    user_eps: f64,
    user_max_iter: usize,
    total_deadline: Option<Instant>,
    ext_config: Option<(bool, f64)>,
    lp_mint: Option<&crate::problem::LpProblem>,
    best: &mut Option<IpmOutcome>,
    iter_used: &mut usize,
    best_src: &mut Option<u64>,
) -> bool {
    let mut best_ok = false;
    if let (Some((ext_use_ruiz, ext_tighten)), Some(d)) = (ext_config, total_deadline) {
        let remaining_ext = user_max_iter.saturating_sub(*iter_used);
        if Instant::now() < d && remaining_ext > 0 {
            opts.deadline = total_deadline;
            opts.timeout_secs = None;
            opts.ipm.max_iter = remaining_ext;
            opts.use_ruiz_scaling = ext_use_ruiz;
            opts.ipm.eps = (user_eps / ext_tighten).max(crate::qp::ipm_core::IPM_EPS_NOISE_FLOOR);
            // 延長 attempt も ladder 試行と同じ診断経路に残す (plan §3.2:
            // 延長・fallback は採用診断から取りこぼれやすい)。
            let attempt_start = begin_attempt(AttemptKind::Extension, ext_use_ruiz, ext_tighten);
            let rec_id = attempt_start.id;
            let ext_outcome = runner(problem, presolve_result, opts, user_eps);
            let attempt_rec = finish_attempt(
                attempt_start,
                AttemptOutcomeBits {
                    termination: Some(ext_outcome.termination),
                    iterations: ext_outcome.iterations as u64,
                    numerical_failure: ext_outcome.numerical_failure,
                    infeasibility_claim: ext_outcome.infeasibility_status.is_some(),
                },
            );
            record_attempt(attempt_rec);
            if ext_outcome.termination == IpmTermination::ResourceExhausted {
                record_resource_stop(ext_outcome, rec_id, iter_used, best, best_src);
                return false;
            }
            let ext_satisfies = ext_outcome.satisfies_eps(user_eps);
            let ext_proven = ext_satisfies
                && outcome_proves_optimal(&ext_outcome, view, user_eps)
                && lp_mint_may_accept(lp_mint, &ext_outcome);
            *iter_used = iter_used.saturating_add(charged_iterations(&ext_outcome, remaining_ext));
            let ext_is_better = match best {
                None => true,
                Some(prev) => outcome_is_better_candidate(&ext_outcome, prev, view, user_eps),
            };
            if (ext_proven && finite_mint_may_replace(best)) || ext_is_better {
                *best = Some(ext_outcome);
                *best_src = Some(rec_id);
                best_ok = ext_proven;
            }
        }
    }
    best_ok
}

/// presolve+Ruiz 経路が未証明のまま終わった小問題向けフォールバック: presolve を
/// かけずに元問題を直接 IPM に通す。Ruiz equilibration は scaled convergence
/// threshold (eps * sigma_total) を課すことがあり、tighten attempts を尽くしても
/// 数値的に到達できないことがある。presolve なしなら元空間で解くため増幅が無く、
/// 通常 user_eps 以内に収束する。呼び出し元がサイズ上限 (`NO_PRESOLVE_FALLBACK_LIMIT`)
/// をゲートする。
///
/// inner target の tighten は main attempt loop と同じ理由 (IPM は
/// scale-aggregated complementarity で止まるが `prove_optimal` は component-wise
/// complementarity の方が厳しい) で `base_tighten` を用いる。受理はあくまで
/// `prove_optimal(user_eps)` がゲートする。
#[allow(clippy::too_many_arguments)]
fn run_no_presolve_fallback(
    problem: &QpProblem,
    runner: IpmRunner,
    opts: &mut SolverOptions,
    view: &ProblemView<'_>,
    user_eps: f64,
    base_tighten: f64,
    user_max_iter: usize,
    total_deadline: Option<Instant>,
    lp_mint: Option<&crate::problem::LpProblem>,
    best: &mut Option<IpmOutcome>,
    iter_used: &mut usize,
    best_src: &mut Option<u64>,
) {
    opts.schur_hint = None;
    let fallback_pre = QpPresolveResult::no_reduction(problem);
    for use_ruiz_fb in [false, true] {
        if total_deadline.is_some_and(|d| Instant::now() >= d) {
            break;
        }
        if *iter_used >= user_max_iter {
            break;
        }
        let remaining = user_max_iter.saturating_sub(*iter_used);
        let per_attempt_cap = MAX_ITER_PER_ATTEMPT.min(remaining);
        opts.deadline = total_deadline;
        opts.timeout_secs = None;
        opts.ipm.max_iter = per_attempt_cap;
        opts.use_ruiz_scaling = use_ruiz_fb;
        opts.ipm.eps = (user_eps / base_tighten).max(crate::qp::ipm_core::IPM_EPS_NOISE_FLOOR);
        // fallback も ladder と同じ診断経路 (presolve 空間が違うだけで実行された
        // 試行である事実は同じ)。
        let attempt_start =
            begin_attempt(AttemptKind::NoPresolveFallback, use_ruiz_fb, base_tighten);
        let rec_id = attempt_start.id;
        let fb = runner(problem, &fallback_pre, opts, user_eps);
        let attempt_rec = finish_attempt(
            attempt_start,
            AttemptOutcomeBits {
                termination: Some(fb.termination),
                iterations: fb.iterations as u64,
                numerical_failure: fb.numerical_failure,
                infeasibility_claim: fb.infeasibility_status.is_some(),
            },
        );
        record_attempt(attempt_rec);
        if fb.termination == IpmTermination::ResourceExhausted {
            record_resource_stop(fb, rec_id, iter_used, best, best_src);
            break;
        }
        let fb_satisfies = fb.satisfies_eps(user_eps);
        let fb_proven = fb_satisfies
            && outcome_proves_optimal(&fb, view, user_eps)
            && lp_mint_may_accept(lp_mint, &fb);
        *iter_used = iter_used.saturating_add(charged_iterations(&fb, per_attempt_cap));
        if fb_proven && finite_mint_may_replace(best) {
            *best = Some(fb);
            *best_src = Some(rec_id);
            break;
        }
        if best
            .as_ref()
            .is_some_and(|prev| fallback_can_replace_unproven(&fb, prev, view, user_eps))
        {
            *best = Some(fb);
            *best_src = Some(rec_id);
        }
    }
}

/// IpmOutcome → SolverResult。解品質を主張する status (Optimal / LocallyOptimal /
/// SuboptimalSolution) は品質ゲートを通った iterate のみが名乗る:
///
/// - `satisfies_eps(user_eps)` + `prove_optimal` Ok → Optimal / LocallyOptimal
///   (prove_optimal が唯一の Optimal mint 関数)
/// - `satisfies_eps(user_eps)` + `prove_optimal` Err → SuboptimalSolution
///   (eps 品質は検証済み、証明書 (dual_sign / gap ≤ user_eps) のみ未達)
/// - eps 未達 + 外部停止 → Timeout
/// - eps 未達 + 内部停止 → 終端条件どおり Stalled (停滞 / 精度床) または
///   MaxIterations (予算枯渇)。解品質は主張しない (solution は診断用 iterate)。
/// - 解無し → NumericalError (外部停止なら Timeout)
/// - 未検証 (未証明) の Infeasible/Unbounded → 確定応答にしない。有限 candidate
///   があれば attempt 層の比較で差し替え済み。無い場合は検証不能の解無し候補と
///   して上記の iterate / NumericalError 分岐で正直に報告する (検証済み判定のみ
///   確定応答)。
///
/// ## Gap 基準の意図的な厳格化
///
/// `IpmOutcome::satisfies_eps` は duality gap を `PROMOTION_GAP_TOL = 1e-1` (10 %) と比較する。
/// これは retry ループで *最良の iterate* を選ぶための構造的な緩い閾値であり、
/// 最終的な Optimal 判定には用いない。
/// `prove_optimal` はすべての KKT 条件 (gap 含む) を `user_eps` で検証するため、
/// gap が (user_eps, PROMOTION_GAP_TOL) の範囲にある解は SuboptimalSolution に降格する。
/// これはユーザが要求した精度での honest な Optimal 定義であり、意図的な supersede である。
fn finalize_outcome(
    outcome: IpmOutcome,
    user_eps: f64,
    n_orig: usize,
    total_deadline: Option<Instant>,
    cancelled: bool,
    view: &ProblemView<'_>,
) -> SolverResult {
    let krylov_ir_skipped = outcome.postsolve_krylov_ir_skipped;
    let timed_out = cancelled || total_deadline.is_some_and(|d| Instant::now() >= d);
    // SolveStatus は非 Copy (NonConvex がデータを持つ) ため、後続の iterate 分岐で
    // outcome をそのまま使う必要がある。infeasibility status は clone して扱い、
    // outcome の部分 move を発生させない。
    if outcome.termination == IpmTermination::ResourceExhausted {
        return SolverResult {
            status: if timed_out {
                SolveStatus::Timeout
            } else {
                SolveStatus::ResourceExhausted
            },
            objective: f64::INFINITY,
            iterations: outcome.iterations,
            ..Default::default()
        };
    }
    let infeas_final = infeasibility_is_final(&outcome);
    if let Some(infeas) = outcome.infeasibility_status.clone() {
        // API 境界 backstop: attempt ladder のどこかで観測された cancel/deadline
        // は、outcome にどんな Infeasible/Unbounded/NonConvex 証明が乗っていても
        // 優先する。反復内 (`iter.rs`) の受理直前チェックは反復先頭からの窓しか
        // 塞げないため、最終連続検出からここに到達するまでの窓は別途ここで塞ぐ
        // 必要がある。証明を握り潰す保守的な選択で正直化する: キャンセル要求が
        // 観測された以上、未検証になり得る Newton 方向ヒューリスティック証明より
        // Timeout を報告する。Optimal/SuboptimalSolution/MaxIterations 等の
        // 非 infeasibility outcome はこの判定に含めない (satisfies_eps 済みの
        // 解は cancel 有無と無関係に品質保証されているため、下の分岐が別途扱う)。
        if timed_out {
            return SolverResult {
                iterations: outcome.iterations,
                ..SolverResult::timeout()
            };
        }
        // 検証義務 (QFORPLAN@1e-8 誤判定修正): 独立 ray / Farkas 検証を通過して
        // いない Infeasible/Unbounded は確定応答として返さない。より良い有限候補が
        // あれば attempt 層の候補比較 (`outcome_is_better_candidate` /
        // `fallback_can_replace_unproven`) で既に `best` へ差し替え済みなので、
        // ここへ未証明 outcome が届いた時点で「保持すべき有限解が存在しない」こと
        // を意味する。その場合は下の有限 iterate / 正直な status 分岐へ落ちる
        // (solution 空 → NumericalError。品質ある iterate があれば satisfies_eps 判定で
        // Optimal / Stalled 側へ振るわれる)。LP 側 Phase I が
        // `farkas_infeasibility_certified` 失敗時に判定を撤回する契約との整合。
        if infeas_final {
            let objective = match infeas {
                SolveStatus::Infeasible => f64::INFINITY,
                SolveStatus::Unbounded => f64::NEG_INFINITY,
                _ => f64::NAN,
            };
            // stats を Default 再構築で失うと受理部の検証記録が消える (review P2)。
            // proven を最終 SolverResult へ引き継ぐ際も、検証を通過した証書の
            // 種類ごとのフラグに分離して立てる (ray = Unbounded、Farkas =
            // Infeasible)。NonConvex は ray/Farkas 系の主張ではないため
            // どちらも立たない (infeasibility_proven の doc 参照)。
            // `infeas` は status フィールドで move されるため先に読む。
            let ray_certified =
                outcome.infeasibility_proven && matches!(infeas, SolveStatus::Unbounded);
            let farkas_certified =
                outcome.infeasibility_proven && matches!(infeas, SolveStatus::Infeasible);
            return SolverResult {
                status: infeas,
                objective,
                iterations: outcome.iterations,
                stats: crate::problem::SolveStats {
                    unbounded_ray_certified: ray_certified,
                    infeasible_farkas_certified: farkas_certified,
                    ..Default::default()
                },
                // 検証済み Unbounded の ray 証書 (受理部検証 → outcome 経由、
                // finalize での再検証は行わない — proven フラグが検証済みの主張)。
                // 未証明・非 ray 系判定は None のまま (ペイロードは受理部のみ生成)。
                ray_certificate: outcome.ray_certificate,
                ..Default::default()
            };
        }
    }

    // numerical_failure は run_ipm の validate ガードまたは内部ソルバー失敗が
    // 明示セットする。solution.is_empty() に依存せず直接 NumericalError へ map
    // することで、numerical_failure=true かつ solution 非空の誤分類を防ぐ。
    if outcome.numerical_failure {
        return SolverResult {
            status: SolveStatus::NumericalError,
            objective: f64::INFINITY,
            solution: Vec::new(),
            dual_solution: Vec::new(),
            bound_duals: Vec::new(),
            iterations: outcome.iterations,
            ..Default::default()
        };
    }

    if outcome.solution.is_empty() {
        let status = if timed_out {
            SolveStatus::Timeout
        } else {
            SolveStatus::NumericalError
        };
        return SolverResult {
            status,
            objective: f64::INFINITY,
            solution: Vec::new(),
            dual_solution: Vec::new(),
            bound_duals: Vec::new(),
            iterations: outcome.iterations,
            ..Default::default()
        };
    }

    let status = if outcome.satisfies_eps(user_eps) {
        // prove_optimal: KKT 全条件 (stationarity / primal_feas / bound_feas /
        // complementarity / dual_sign / duality_gap) を tol=user_eps で再検証。
        // satisfies_eps が欠く dual_sign チェックを追加し、唯一の Optimal mint 経路にする。
        // z layout: [lb-half (z_lb≥0), ub-half (z_ub≥0)] = bound_contrib 規約に準拠。
        let proven = prove_optimal(
            view,
            &outcome.solution,
            &outcome.dual_solution,
            &outcome.bound_duals,
            outcome.duality_gap_rel,
            user_eps,
        );
        if proven.is_ok() {
            if outcome.is_locally_optimal {
                SolveStatus::LocallyOptimal
            } else {
                SolveStatus::Optimal
            }
        } else {
            // KKT または dual_sign が tol 超 → Optimal を主張しない。
            // satisfies_eps 済みなので「検証済み解 + 証明書なし」= SuboptimalSolution。
            SolveStatus::SuboptimalSolution
        }
    } else if timed_out {
        SolveStatus::Timeout
    } else {
        // eps 未達の非 timeout 終端。解品質を主張する status は使わず、
        // 内部終端条件をそのまま報告する。Converged (scaled 空間では収束したが
        // 元空間 user_eps に届かない精度床) は前進不能の一形態として Stalled。
        match outcome.termination {
            IpmTermination::IterationLimit => SolveStatus::MaxIterations,
            IpmTermination::Deadline => SolveStatus::Timeout,
            IpmTermination::ResourceExhausted => SolveStatus::ResourceExhausted,
            IpmTermination::Stalled | IpmTermination::Converged => SolveStatus::Stalled,
        }
    };

    debug_assert_eq!(
        outcome.solution.len(),
        n_orig,
        "outcome solution dimension mismatch"
    );

    let result = SolverResult {
        status,
        objective: outcome.objective,
        solution: outcome.solution,
        dual_solution: outcome.dual_solution,
        bound_duals: outcome.bound_duals,
        iterations: outcome.iterations,
        timing_breakdown: outcome.timing,
        stats: crate::problem::SolveStats {
            postsolve_krylov_ir_skipped: krylov_ir_skipped,
            ..Default::default()
        },
        ..Default::default()
    };
    debug_assert!(
        result.reduced_costs.is_empty(),
        "IPM SolverResult must never contain reduced_costs; got len={}",
        result.reduced_costs.len(),
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use otspot_num::sparse::CscMatrix;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static GAP_ACCEPTANCE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static INFEAS_RETRY_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn runner_gap_fail_then_proven(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        let call = GAP_ACCEPTANCE_CALLS.fetch_add(1, Ordering::SeqCst);
        IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: if call == 0 { 1e-3 } else { 0.0 },
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    thread_local! {
        static LANE_LOCAL_CALLS: std::cell::RefCell<Vec<(bool, i64)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    /// use_ruiz=true は全 tighten で bit 同一の非収束 Stalled (決定的 stall を作る)。
    /// use_ruiz=false は tighten ごとに objective を変え bit 同一化を避ける。
    /// 実行された (use_ruiz, tighten) を記録する。
    fn recording_stall_runner(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        options: &SolverOptions,
        user_eps: f64,
    ) -> IpmOutcome {
        let use_ruiz = options.use_ruiz_scaling;
        let tighten = (user_eps / options.ipm.eps).round() as i64;
        LANE_LOCAL_CALLS.with(|c| c.borrow_mut().push((use_ruiz, tighten)));
        let objective = if use_ruiz { 0.0 } else { tighten as f64 };
        IpmOutcome {
            solution: vec![1.0],
            dual_solution: vec![],
            bound_duals: vec![],
            objective,
            iterations: 7,
            kkt_residual_rel: 1.0,
            primal_residual_rel: 1.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 1.0,
            duality_gap_rel: 1.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Stalled,
        }
    }

    /// SENTINEL (dfl001 IPM-dispatch 退化の真因): 片 lane (use_ruiz=true) の
    /// 決定的 bit 同一 stall が、反対 lane (use_ruiz=false) の未実行 attempt を
    /// 巻き添えでスキップしてはならない。旧実装は決定的 stall を検出すると
    /// `run_attempt_ladder` の for ループを丸ごと break し、直後の唯一 certify
    /// 可能な (ruiz=false, tighten=10000) attempt を実行せず Stalled を返していた。
    /// lane 単位の打ち切りに直すと (false,10000) は必ず実行される。break を
    /// lane 全体へ戻す revert でこの test は FAIL する。
    #[test]
    fn deterministic_stall_in_one_lane_does_not_skip_other_lane() {
        let prob = QpProblem::new(
            CscMatrix::new(1, 1),
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![],
        )
        .unwrap();
        let presolve = QpPresolveResult::no_reduction(&prob);
        let view = ProblemView::from_problem(&prob);
        let mut opts = SolverOptions::default();
        let user_eps = 1e-2;
        // main の attempts 梯子と同じ interleave (true/false ペア)。
        let attempts = [
            (true, 100.0),
            (false, 100.0),
            (true, 1000.0),
            (false, 1000.0),
            (true, 10000.0),
            (false, 10000.0),
        ];
        LANE_LOCAL_CALLS.with(|c| c.borrow_mut().clear());
        let mut best = None;
        let mut progress = None;
        let mut iter_used = 0usize;
        run_attempt_ladder(
            &prob,
            &presolve,
            recording_stall_runner,
            &mut opts,
            &view,
            user_eps,
            usize::MAX,
            None,
            &attempts,
            None,
            &mut best,
            &mut progress,
            &mut iter_used,
            &mut None,
        );
        let calls = LANE_LOCAL_CALLS.with(|c| c.borrow().clone());
        // ruiz=true lane は 3 連続 bit 同一で決定的 stall と判定されるが、
        // ruiz=false lane の (false,10000) attempt は必ず実行されねばならない。
        assert!(
            calls.contains(&(false, 10000)),
            "lane-local break regression: (ruiz=false, tighten=10000) was skipped by a \
             deterministic stall in the ruiz=true lane; calls={calls:?}",
        );
    }

    #[test]
    #[should_panic(expected = "Q diagonal unscale requires one bound dual per finite bound")]
    fn unscale_q_diagonal_rejects_short_bound_duals() {
        let qp = QpProblem::new(
            CscMatrix::new(1, 1),
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, 1.0)],
            vec![],
        )
        .unwrap();
        let mut result = SolverResult {
            solution: vec![0.0],
            bound_duals: vec![0.0], // box variable requires lb and ub slots
            ..Default::default()
        };
        unscale_q_diagonal(&mut result, &[2.0], &qp);
    }

    fn runner_infeasible_then_fallback_suboptimal(
        _problem: &QpProblem,
        presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        if presolve.ruiz_scaler.is_some() {
            // 内側受理部の ray/Farkas 検証を通過した (stats の
            // unbounded_ray_certified / infeasible_farkas_certified)
            // 想定 outcome: run_ipm_with は内側 stats から proven を立てるが、テスト
            // runner は outcome を直接構成するため proven=true を明示して検証済み
            // 構造的判定をシミュレートする。未証明の infeasibility_status は
            // 2026-11 の優先順位変更で絶対優先ではなくなった (QFORPLAN@1e-8
            // 誤判定修正、fallback_can_replace_unproven の doc 参照)。
            return IpmOutcome {
                infeasibility_proven: true,
                ray_certificate: None,
                ..IpmOutcome::infeasibility(crate::problem::SolveStatus::Infeasible)
            };
        }
        IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0, 0.0],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-3,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    fn runner_infeasible_then_finite_retry(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        let call = INFEAS_RETRY_CALLS.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            return IpmOutcome::infeasibility(crate::problem::SolveStatus::Infeasible);
        }
        IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0, 0.0],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-3,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    fn runner_incumbent_then_worse_fallback(
        _problem: &QpProblem,
        presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        let is_fallback = presolve.ruiz_scaler.is_none();
        IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0, 0.0],
            objective: if is_fallback { 1.0e9 } else { 0.0 },
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: if is_fallback { 1e-3 } else { 1e-2 },
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    /// B.1 sentinel: IPM finalize_outcome must never set reduced_costs.
    /// The debug_assert fires if any code path were to populate this field.
    /// Verified by `..Default::default()` contract; sentinel catches future regressions.
    #[test]
    fn ipm_finalize_outcome_reduced_costs_empty() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[2.0], 1, 1).unwrap();
        let a = CscMatrix::new(0, 1);
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            a,
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let result = solve_ipm(&prob, &SolverOptions::default());
        assert!(
            result.reduced_costs.is_empty(),
            "IPM result must never contain reduced_costs (len={})",
            result.reduced_costs.len(),
        );
    }

    /// Case D fixture: 1 strictly-convex var + 1 LP-style isolated
    /// EmptyCol whose bound-dual recovery the masked postsolve guard reverts.
    ///
    /// min 0.5·x0² + x1  s.t. x0∈[−10,10], x1∈[0,5], NO linear constraints.
    /// Optimal: x0=0, x1=0 (lb), obj=0. x1 is A-empty AND Q-empty (EmptyCol),
    /// c1=1>0 so z_lb1=1. The IPM solves x0 (already exact), so the masked refit
    /// guard reverts x1's z to 0 → original-space stationarity for x1 = c1 = 1.
    fn make_convex_plus_empty_col_qp() -> QpProblem {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0], 2, 2).unwrap();
        let a = CscMatrix::new(0, 2);
        QpProblem::new_all_le(
            q,
            vec![0.0, 1.0],
            a,
            vec![],
            vec![(-10.0, 10.0), (0.0, 5.0)],
        )
        .unwrap()
    }

    /// End-to-end regression: solve_ipm must report Optimal for a valid presolved
    /// QP with an isolated EmptyCol. Before the eliminated_cols mask reached
    /// finalize_outcome/guard_qp_optimal, this false-demoted to SuboptimalSolution
    /// (cert) and then NumericalError (guard).
    #[test]
    fn empty_col_qp_solves_optimal_not_false_demoted() {
        let prob = make_convex_plus_empty_col_qp();
        let result = solve_ipm(&prob, &SolverOptions::default());
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::Optimal,
            "isolated EmptyCol QP must not be false-demoted (got {:?})",
            result.status,
        );
        assert!(
            (result.objective - 0.0).abs() < 1e-6,
            "obj={}",
            result.objective
        );
        assert!(result.solution[0].abs() < 1e-6, "x0={}", result.solution[0]);
        assert!(result.solution[1].abs() < 1e-6, "x1={}", result.solution[1]);
    }

    /// No-op proof for the eliminated_cols mask in finalize_outcome.
    ///
    /// Builds the exact IPM iterate the pipeline produces for the EmptyCol fixture
    /// (x1's z_lb reverted to 0). With the mask the EmptyCol stationarity (c1=1) is
    /// excluded → prove_optimal passes → Optimal. WITHOUT the mask (`&[]`) the same
    /// iterate exposes stationarity 0.5 → prove_optimal Err → SuboptimalSolution.
    ///
    /// **Sentinel**: dropping the mask at attempt.rs (reverting to `from_problem`)
    /// makes the masked branch return SuboptimalSolution → this test FAILs.
    #[test]
    fn empty_col_mask_noop_proof_in_finalize() {
        let prob = make_convex_plus_empty_col_qp();
        // bound_duals layout: n_lb=2 (both lb finite), n_ub=2 → [z_lb0, z_lb1, z_ub0, z_ub1].
        // z_lb1=0 reproduces the reverted EmptyCol dual (the bug state).
        let outcome = IpmOutcome {
            solution: vec![0.0, 0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0, 0.0, 0.0, 0.0],
            objective: 0.0,
            iterations: 5,
            // Stored residuals as computed by the masked core.rs path (EmptyCol excluded).
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };
        assert!(
            outcome.satisfies_eps(1e-6),
            "stored residuals must pass satisfies_eps"
        );

        // WITH mask: EmptyCol (col 1, A-empty AND Q-empty AND eliminated) skipped → Optimal.
        let mask = vec![false, true];
        let view_masked = ProblemView {
            q: &prob.q,
            a: &prob.a,
            c: &prob.c,
            b: &prob.b,
            bounds: &prob.bounds,
            constraint_types: &prob.constraint_types,
            eliminated_cols: &mask,
        };
        let r_masked = finalize_outcome(outcome.clone(), 1e-6, 2, None, false, &view_masked);
        assert_eq!(
            r_masked.status,
            crate::problem::SolveStatus::Optimal,
            "masked view must accept the valid presolved Optimal",
        );

        // WITHOUT mask: EmptyCol stationarity (c1=1, rel=0.5) exposed → demote.
        let view_unmasked = ProblemView::from_problem(&prob);
        let r_unmasked = finalize_outcome(outcome, 1e-6, 2, None, false, &view_unmasked);
        assert_eq!(
            r_unmasked.status,
            crate::problem::SolveStatus::SuboptimalSolution,
            "no-op proof: empty mask must false-demote (mask is load-bearing)",
        );
    }

    #[test]
    fn attempt_acceptance_requires_prove_optimal_gap() {
        let prob = make_convex_plus_empty_col_qp();
        let mask = vec![false, true];
        let view = ProblemView {
            q: &prob.q,
            a: &prob.a,
            c: &prob.c,
            b: &prob.b,
            bounds: &prob.bounds,
            constraint_types: &prob.constraint_types,
            eliminated_cols: &mask,
        };
        let outcome = IpmOutcome {
            solution: vec![0.0, 0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0, 1.0, 0.0, 0.0],
            objective: 0.0,
            iterations: 5,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-3,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };
        assert!(
            outcome.satisfies_eps(1e-6),
            "loose satisfies_eps still accepts gap below promotion tolerance"
        );
        assert!(
            !outcome_proves_optimal(&outcome, &view, 1e-6),
            "attempt acceptance must match prove_optimal gap<=user_eps"
        );
        assert!(
            outcome_certificate_score(&outcome, &view, 1e-6) >= 1e-3,
            "certificate score must include user-eps gap failure"
        );
    }

    #[test]
    fn attempt_acceptance_requires_prove_optimal_dual_sign() {
        use crate::problem::ConstraintType;

        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new(
            q,
            vec![0.0],
            a,
            vec![0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let view = ProblemView::from_problem(&prob);
        let outcome = IpmOutcome {
            solution: vec![1.0],
            dual_solution: vec![-1.0],
            bound_duals: vec![],
            objective: 0.5,
            iterations: 5,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };
        assert!(
            outcome.satisfies_eps(1e-6),
            "satisfies_eps intentionally has no dual-sign check"
        );
        assert!(
            !outcome_proves_optimal(&outcome, &view, 1e-6),
            "attempt acceptance must not stop on a dual-sign-invalid point"
        );
        assert!(
            outcome_certificate_score(&outcome, &view, 1e-6) > 0.0,
            "certificate score must include dual-sign failure"
        );
    }

    fn runner_extended_ir_dual_sign_invalid_but_metric_clean(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        IpmOutcome {
            solution: vec![1.0],
            dual_solution: vec![-1e-4],
            bound_duals: vec![0.0, 1.0 + 1e-4],
            objective: -1.5,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    #[test]
    fn solve_runner_extended_ir_still_demotes_dual_sign_invalid_postsolve_outcome() {
        use crate::problem::ConstraintType;

        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new(
            q,
            vec![-2.0_f64],
            a,
            vec![1.0_f64],
            vec![(0.0_f64, 1.0_f64)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let mut opts = SolverOptions::default();
        opts.ipm.eps = 1e-6;
        opts.ipm.max_iter = 1;
        opts.ipm.extended_ir = true;

        let (result, _mask) = solve_ipm_with_runner(
            &prob,
            &opts,
            runner_extended_ir_dual_sign_invalid_but_metric_clean,
        );

        assert_eq!(
            result.status,
            crate::problem::SolveStatus::SuboptimalSolution,
            "extended_ir=true solve path must let prove_optimal demote a metric-clean but dual-sign-invalid postsolve outcome"
        );
    }

    #[test]
    fn candidate_order_prefers_certificate_then_objective() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let view = ProblemView::from_problem(&prob);
        let mut incumbent = IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-2,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };
        let mut better_cert = incumbent.clone();
        better_cert.objective = 1.0e9;
        better_cert.duality_gap_rel = 1e-3;
        assert!(
            outcome_is_better_candidate(&better_cert, &incumbent, &view, 1e-6),
            "certificate residual improvement is the primary ordering key"
        );

        let mut better_obj = incumbent.clone();
        better_obj.objective = -1.0;
        incumbent.objective = 1.0;
        assert!(
            outcome_is_better_candidate(&better_obj, &incumbent, &view, 1e-6),
            "objective is the tie-breaker when certificate residuals are equal"
        );

        let mut worse_obj_better_cert = incumbent.clone();
        worse_obj_better_cert.objective = 1.0e9;
        worse_obj_better_cert.duality_gap_rel = 1e-3;
        assert!(
            !fallback_can_replace_unproven(&worse_obj_better_cert, &incumbent, &view, 1e-6),
            "unproven fallback must not replace an incumbent when objective gets worse"
        );
    }

    /// 検証済み (proven) infeasibility 判定の絶対優先を pin する新契約テスト
    /// (PR #66)。base の同名テスト `candidate_order_preserves_structural_status_
    /// over_unproven_iterate` は「未証明 status でも絶対優先」を pin していたが、
    /// QFORPLAN@1e-8 偽 Unbounded 誤判定 (/tmp/opencode/inv_eps_anom/REPORT.md)
    /// で契約自体が誤りだったため、AGENTS.md の既存テスト変更禁止規定に従い
    /// 削除 + 別名置き換えとする。未証明側の順位は
    /// `candidate_order_unproven_infeasibility_yields_to_finite_candidate` と
    /// `candidate_order_unproven_infeasibility_does_not_displace_finite_incumbent`
    /// が担う。
    ///
    /// `fallback_can_replace_unproven` の proven ゲートを除去 (検証済み判定でも
    /// 有限 fallback に譲る実装への変更) すると本テストは FAIL する。
    #[test]
    fn candidate_order_certified_infeasibility_outranks_finite_candidate() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let view = ProblemView::from_problem(&prob);
        // 検証済み判定: 内側受理部の独立 ray/Farkas 検証を通過した想定 (proven=true)。
        let certified = IpmOutcome {
            infeasibility_proven: true,
            ray_certificate: None,
            ..IpmOutcome::infeasibility(crate::problem::SolveStatus::Infeasible)
        };
        let finite_incumbent = IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-3,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };

        assert!(
            outcome_is_better_candidate(&certified, &finite_incumbent, &view, 1e-6),
            "a verified (proven) infeasibility verdict must outrank a finite iterate"
        );
        assert!(
            !outcome_is_better_candidate(&finite_incumbent, &certified, &view, 1e-6),
            "a finite iterate must not displace a verified (proven) infeasibility verdict"
        );
        assert!(
            !fallback_can_replace_unproven(&finite_incumbent, &certified, &view, 1e-6),
            "an unproven no-presolve fallback must not displace a certified infeasibility certificate"
        );
    }

    /// 未証明 infeasibility 候補は有限 incumbent を押し退けない (新契約の逆方向。
    /// `candidate_order_unproven_infeasibility_yields_to_finite_candidate` が
    /// 「有限候補が未証明 incumbent を上回る」側なので、こちらは候補側が未証明
    /// 判定の方向を pin する)。旧実装 (infeasibility_status 無条件絶対優先) へ
    /// の revert では本テストは通るが、無条件優先側を緩めた実装変更を
    /// `..._yields_to_finite_candidate` と `..._certified_...` の組で捕まえる。
    #[test]
    fn candidate_order_unproven_infeasibility_does_not_displace_finite_incumbent() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let view = ProblemView::from_problem(&prob);
        // retry-local: 検出器受理由来の未証明判定 (proven=false)。
        let retry_local = IpmOutcome::infeasibility(crate::problem::SolveStatus::Infeasible);
        let finite_incumbent = IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-3,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };

        assert!(
            !outcome_is_better_candidate(&retry_local, &finite_incumbent, &view, 1e-6),
            "an unproven infeasibility candidate must not displace a finite incumbent"
        );
    }

    /// 未証明 infeasibility incumbent と有限 candidate の優先順位反転を pin する
    /// (QFORPLAN@1e-8 実測パターンの unit 再現: ACCEPT-Unbounded (未証明)
    /// incumbent + 有限 fallback 最良候補)。
    ///
    /// `fallback_can_replace_unproven` / `outcome_is_better_candidate` の
    /// proven ゲート反転を旧実装 (infeasibility_status 無条件絶対優先) へ
    /// revert すると FAIL する sentinel。
    #[test]
    fn candidate_order_unproven_infeasibility_yields_to_finite_candidate() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let view = ProblemView::from_problem(&prob);
        // ladder が ACCEPT-Unbounded で終端した想定: 未証明・solution 空・objective 未設定。
        let unproven_unbounded = IpmOutcome::infeasibility(crate::problem::SolveStatus::Unbounded);
        // fallback が発見した有限候補 (QFORPLAN@1e-8 の実測と同型: 残差小さいが
        // satisfies_eps(1e-8) は comp 未達で false、という状態は 1e-6 で再現)。
        let finite_fallback = IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-3,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };

        assert!(
            outcome_is_better_candidate(&finite_fallback, &unproven_unbounded, &view, 1e-6),
            "a finite candidate must outrank an UNPROVEN unbounded verdict (score comparison, not absolute priority)"
        );
        assert!(
            fallback_can_replace_unproven(&finite_fallback, &unproven_unbounded, &view, 1e-6),
            "the no-presolve fallback must replace an UNPROVEN unbounded incumbent (QFORPLAN@1e-8 pattern)"
        );
    }

    fn runner_always_unproven_infeasible(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        IpmOutcome::infeasibility(crate::problem::SolveStatus::Infeasible)
    }

    fn runner_always_certified_unbounded(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        IpmOutcome {
            infeasibility_proven: true,
            ray_certificate: None,
            ..IpmOutcome::infeasibility(crate::problem::SolveStatus::Unbounded)
        }
    }

    fn unproven_gate_problem_and_opts() -> (QpProblem, SolverOptions) {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve: false,
            use_ruiz_scaling: false,
            ..SolverOptions::default()
        };
        options.ipm.eps = 1e-6;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4;
        (prob, options)
    }

    /// 検証義務 sentinel: 未証明 (proven=false) の infeasibility 判定だけで全 attempt
    /// が終端したとき、最終 answer は Infeasible/Unbounded になってはならない。
    /// 有限 iterate が存在しない場合は「解無し」として正直に報告する。
    /// finalize_outcome の infeasibility 分岐を無条件 return (旧実装) へ revert
    /// すると FAIL。
    #[test]
    fn finalize_withholds_unproven_infeasibility_verdict() {
        let (prob, options) = unproven_gate_problem_and_opts();
        let (result, _) = solve_ipm_with_runner(&prob, &options, runner_always_unproven_infeasible);
        assert!(
            !matches!(
                result.status,
                crate::problem::SolveStatus::Infeasible | crate::problem::SolveStatus::Unbounded
            ),
            "an UNVERIFIED infeasibility verdict must never be returned as the final answer, got {:?}",
            result.status
        );
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::NumericalError,
            "no finite iterate was ever produced, so the honest status is 解無し (NumericalError)"
        );
    }

    /// 検証義務 sentinel の反方向: 独立 ray/Farkas 検証を通過した proven 判定は
    /// 従来どおり確定応答として返る (検証義務は検出力の削減であってはならない)。
    #[test]
    fn finalize_returns_certified_unbounded_verdict() {
        let (prob, options) = unproven_gate_problem_and_opts();
        let (result, _) = solve_ipm_with_runner(&prob, &options, runner_always_certified_unbounded);
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::Unbounded,
            "a verified (proven) unbounded verdict must still be returned"
        );
        assert_eq!(result.objective, f64::NEG_INFINITY);
    }

    #[test]
    fn attempt_loop_does_not_stop_on_satisfies_only_gap_failure() {
        GAP_ACCEPTANCE_CALLS.store(0, Ordering::SeqCst);
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve: false,
            use_ruiz_scaling: false,
            ..SolverOptions::default()
        };
        options.ipm.eps = 1e-6;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT;

        let (result, _) = solve_ipm_with_runner(&prob, &options, runner_gap_fail_then_proven);

        assert_eq!(
            GAP_ACCEPTANCE_CALLS.load(Ordering::SeqCst),
            2,
            "first satisfies_eps-only outcome must not terminate the attempt loop"
        );
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::Optimal,
            "second proven outcome must be the accepted result"
        );
    }

    // ── R3: 公開 postsolve は全 attempt 合計 (sentinel) ─────────────────────
    //
    // 拒否された attempt と採用 attempt に決定的な段別値を注入し、公開合計が
    // 全件の和で、各 stage も同じ範囲を集計することを検証する。

    static R3_POSTSOLVE_CALLS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);
    const R3_POSTSOLVE_REJECTED: crate::qp::diagnostics::PostsolveStageTimes =
        crate::qp::diagnostics::PostsolveStageTimes {
            map_us: 1,
            lsq_us: 2,
            recovery_us: 3,
            refine_us: 4,
            krylov_ir_us: 5,
        };
    const R3_POSTSOLVE_ACCEPTED: crate::qp::diagnostics::PostsolveStageTimes =
        crate::qp::diagnostics::PostsolveStageTimes {
            map_us: 7,
            lsq_us: 11,
            recovery_us: 13,
            refine_us: 17,
            krylov_ir_us: 19,
        };
    /// 回数として sink へ注入する値 (µs 合計へ混入しないことの検査用)。
    const R3_COUNT_POLLUTION: u64 = 999;

    /// 1 回目: 受理ゲート不通過 (gap 失敗) + 段別時間を注入する棄却 attempt。
    /// 2 回目: 受理される段別時間注入 attempt。
    fn runner_postsolve_rejected_then_accepted(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        let call = R3_POSTSOLVE_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let stages = if call == 0 {
            R3_POSTSOLVE_REJECTED
        } else {
            R3_POSTSOLVE_ACCEPTED
        };
        crate::qp::diagnostics::with_ippmm_sink(|s| {
            use crate::qp::diagnostics::PostsolveStage;
            s.record_postsolve(PostsolveStage::Map, stages.map_us);
            s.record_postsolve(PostsolveStage::Lsq, stages.lsq_us);
            s.record_postsolve(PostsolveStage::Recovery, stages.recovery_us);
            s.record_postsolve(PostsolveStage::Refine, stages.refine_us);
            s.record_postsolve(PostsolveStage::KrylovIr, stages.krylov_ir_us);
            s.counts.kkt_reg_retries += R3_COUNT_POLLUTION;
        });
        IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0, 0.0],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: if call == 0 { 1e-3 } else { 0.0 },
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: Some(crate::problem::TimingBreakdown::default()),
            termination: IpmTermination::Converged,
        }
    }

    #[test]
    fn published_postsolve_sums_rejected_and_accepted_attempt_stages() {
        use crate::problem::SolveStatus;
        R3_POSTSOLVE_CALLS.store(0, std::sync::atomic::Ordering::SeqCst);
        // 内部最优 (x*=0, bounds (-10,10)) の 1 変数 QP: ゼロ dual・ゼロ残差の
        // fake outcome が本当に prove を通るので受理 attempt で break する
        // (helper の (0,∞) 版は境界 active で証明不可 → ladder が伸びる)。
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(-10.0, 10.0)],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve: false,
            use_ruiz_scaling: false,
            ..SolverOptions::default()
        };
        options.ipm.eps = 1e-6;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4;
        let ((result, _mask), diag) = crate::qp::diagnostics::capture_diagnostics(|| {
            solve_ipm_with_runner(&prob, &options, runner_postsolve_rejected_then_accepted)
        });
        assert_eq!(
            R3_POSTSOLVE_CALLS.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "1 件目 gap 失敗 → 2 件目受理の 2 attempt"
        );
        assert_eq!(
            result.status,
            SolveStatus::Optimal,
            "受理・証明済み iterate が Optimal でない"
        );

        // 全 attempt (棄却含む) が診断に残り、注入 postsolve が別々で保持される。
        assert_eq!(
            diag.attempts.len(),
            2,
            "棄却 attempt が診断から脱落している"
        );
        assert!(!diag.attempts[0].published && diag.attempts[1].published);
        assert_eq!(
            diag.attempts[0].postsolve_us,
            R3_POSTSOLVE_REJECTED.total_us()
        );
        assert_eq!(
            diag.attempts[1].postsolve_us,
            R3_POSTSOLVE_ACCEPTED.total_us()
        );
        let postsolve_all: u64 = diag.attempts.iter().map(|a| a.postsolve_us).sum();
        assert_eq!(
            postsolve_all,
            R3_POSTSOLVE_REJECTED.total_us() + R3_POSTSOLVE_ACCEPTED.total_us()
        );

        let tb = result
            .timing_breakdown
            .expect("QP solve は timing_breakdown");
        assert_eq!(
            tb.postsolve_us, postsolve_all,
            "公開 postsolve_us は棄却 attempt を含む全件合計"
        );
        assert_eq!(tb.postsolve_map_us, 8);
        assert_eq!(tb.postsolve_lsq_us, 13);
        assert_eq!(tb.postsolve_recovery_us, 16);
        assert_eq!(tb.postsolve_refine_us, 21);
        assert_eq!(tb.postsolve_krylov_ir_us, 24);
        assert_eq!(
            tb.postsolve_us,
            tb.postsolve_map_us
                + tb.postsolve_lsq_us
                + tb.postsolve_recovery_us
                + tb.postsolve_refine_us
                + tb.postsolve_krylov_ir_us,
            "公開合計と段別内訳が一致する"
        );

        // 回数 (reg retries) は µs 合計へ混入しない: 注入で全 attempt の
        // kkt_reg_retries は膨らむが、公開された段別時間は決め打ち値のまま。
        assert_eq!(
            diag.total_counts().kkt_reg_retries,
            2 * R3_COUNT_POLLUTION,
            "回数注入が診断側へ保持されていること (時間へは入らない)"
        );
    }

    static R3_ALL_ATTEMPT_CALLS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    fn runner_postsolve_across_extension_and_fallback(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        use crate::qp::diagnostics::PostsolveStage;
        let call = R3_ALL_ATTEMPT_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let call_value = call as u64;
        crate::qp::diagnostics::with_ippmm_sink(|s| {
            s.record_postsolve(PostsolveStage::Map, call_value + 1);
            s.record_postsolve(PostsolveStage::Lsq, call_value + 2);
            s.record_postsolve(PostsolveStage::Recovery, call_value + 3);
            s.record_postsolve(PostsolveStage::Refine, call_value + 4);
            s.record_postsolve(PostsolveStage::KrylovIr, call_value + 5);
        });
        IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![0.0, 0.0],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 1.0,
            primal_residual_rel: 1.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 1.0,
            duality_gap_rel: 1.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: Some(crate::problem::TimingBreakdown::default()),
            termination: if call < 7 {
                IpmTermination::IterationLimit
            } else {
                IpmTermination::Stalled
            },
        }
    }

    #[test]
    fn published_postsolve_includes_extension_and_fallback_attempts() {
        use crate::qp::diagnostics::AttemptKind;
        R3_ALL_ATTEMPT_CALLS.store(0, std::sync::atomic::Ordering::SeqCst);
        let (prob, mut options) = diag_gate_problem(true, true);
        options.ipm.eps = 1e-8;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4 + 2;
        options.deadline = Some(Instant::now() + std::time::Duration::from_secs(3600));

        let ((result, _), diag) = crate::qp::diagnostics::capture_diagnostics(|| {
            solve_ipm_with_runner(
                &prob,
                &options,
                runner_postsolve_across_extension_and_fallback,
            )
        });
        assert_eq!(
            R3_ALL_ATTEMPT_CALLS.load(std::sync::atomic::Ordering::SeqCst),
            5,
            "2 ladder + 1 extension + 2 no-presolve fallback attempts"
        );
        assert_eq!(diag.attempts.len(), 5);
        assert!(diag.attempts[..2]
            .iter()
            .all(|a| a.kind == AttemptKind::Ladder));
        assert_eq!(diag.attempts[2].kind, AttemptKind::Extension);
        assert!(diag.attempts[3..]
            .iter()
            .all(|a| a.kind == AttemptKind::NoPresolveFallback));

        for (index, attempt) in diag.attempts.iter().enumerate() {
            let call = index as u64;
            assert_eq!(attempt.postsolve_us, 5 * call + 15);
        }
        let tb = result
            .timing_breakdown
            .expect("QP solve は timing_breakdown");
        assert_eq!(tb.postsolve_map_us, 15);
        assert_eq!(tb.postsolve_lsq_us, 20);
        assert_eq!(tb.postsolve_recovery_us, 25);
        assert_eq!(tb.postsolve_refine_us, 30);
        assert_eq!(tb.postsolve_krylov_ir_us, 35);
        assert_eq!(tb.postsolve_us, 125);
        assert_eq!(
            tb.postsolve_us,
            diag.attempts.iter().map(|a| a.postsolve_us).sum(),
            "公開 postsolve 合計は ladder/extension/fallback 全件の合計"
        );
        assert_eq!(
            tb.postsolve_us,
            tb.postsolve_map_us
                + tb.postsolve_lsq_us
                + tb.postsolve_recovery_us
                + tb.postsolve_refine_us
                + tb.postsolve_krylov_ir_us,
            "公開 stage fields と postsolve 合計が一致"
        );
    }

    #[test]
    fn no_presolve_fallback_does_not_replace_certified_infeasible() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve: true,
            use_ruiz_scaling: true,
            ..SolverOptions::default()
        };
        options.ipm.eps = 1e-6;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4 + 2;

        let (result, _) =
            solve_ipm_with_runner(&prob, &options, runner_infeasible_then_fallback_suboptimal);

        assert_eq!(
            result.status,
            crate::problem::SolveStatus::Infeasible,
            "no-presolve fallback must not replace a structural infeasibility certificate with an unproven finite iterate"
        );
    }

    #[test]
    fn attempt_loop_keeps_finite_retry_over_infeasibility_status() {
        INFEAS_RETRY_CALLS.store(0, Ordering::SeqCst);
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve: false,
            use_ruiz_scaling: false,
            ..SolverOptions::default()
        };
        options.ipm.eps = 1e-6;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 2;

        let (result, _) =
            solve_ipm_with_runner(&prob, &options, runner_infeasible_then_finite_retry);

        assert!(
            INFEAS_RETRY_CALLS.load(Ordering::SeqCst) >= 2,
            "retry-local infeasibility must not terminate before a finite retry is considered"
        );
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::SuboptimalSolution,
            "finite unproven retry must be returned instead of a retry-local infeasibility status"
        );
        assert_eq!(result.objective, 0.0);
    }

    #[test]
    fn no_presolve_fallback_does_not_replace_better_objective_incumbent() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve: true,
            use_ruiz_scaling: true,
            ..SolverOptions::default()
        };
        options.ipm.eps = 1e-6;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4 + 2;

        let (result, _) =
            solve_ipm_with_runner(&prob, &options, runner_incumbent_then_worse_fallback);

        assert_eq!(
            result.status,
            crate::problem::SolveStatus::SuboptimalSolution
        );
        assert_eq!(
            result.objective, 0.0,
            "unproven fallback with a worse objective must not displace the incumbent"
        );
    }

    /// Safety sentinel: the narrow mask must NOT hide a genuine false-Optimal on a
    /// NON-empty (A-non-empty) column — mirrors AFIRO's structure (all columns have
    /// A entries; 0 structurally-empty cols). Even with eliminated_cols[j]=true, a
    /// column with A entries is never skipped, so a real stationarity violation
    /// still demotes to SuboptimalSolution.
    ///
    /// Fixture: min x  s.t. x = 5 (Eq, A col non-empty), x∈[0,10]. Provide a wrong
    /// iterate x=0 with y=0, z=0 → stationarity r = c + Aᵀy + bc = 1 ≠ 0. Mark the
    /// column eliminated (mask=true) to prove the mask does not hide it.
    #[test]
    fn mask_does_not_hide_nonempty_col_false_optimal() {
        use crate::problem::ConstraintType;
        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new(
            q,
            vec![1.0],
            a,
            vec![5.0],
            vec![(0.0, 10.0)],
            vec![ConstraintType::Eq],
        )
        .unwrap();

        // Wrong iterate: x=0 (violates x=5), y=0, z=0 → stationarity = c = 1, and
        // primal violation too. Stored residuals forced to 0 so satisfies_eps passes
        // and prove_optimal is the gate under test.
        let outcome = IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![0.0],
            bound_duals: vec![0.0, 0.0],
            objective: 0.0,
            iterations: 5,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };
        // mask=true on the A-non-empty col: narrow condition (a_empty) is false → not skipped.
        let mask = vec![true];
        let view = ProblemView {
            q: &prob.q,
            a: &prob.a,
            c: &prob.c,
            b: &prob.b,
            bounds: &prob.bounds,
            constraint_types: &prob.constraint_types,
            eliminated_cols: &mask,
        };
        let result = finalize_outcome(outcome, 1e-6, 1, None, false, &view);
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::SuboptimalSolution,
            "mask must NOT hide a non-empty column's genuine violation (AFIRO-safety)",
        );
    }

    /// Gate 1 sentinel: `try_q_diagonal_scaling` uses local diagonal scale
    /// `min(|Q_ii|, |Q_jj|)` for each off-diagonal entry, not the unrelated
    /// diagonal-scaling floor.
    ///
    /// Fixture: Q = diag([1e9, 1e3]) with off-diagonal 5e-10.
    /// - local_scale = min(1e9, 1e3) = 1e3
    /// - offdiag_eps = Q_OFFDIAG_REL × 1e3 = 1e-9
    /// - 5e-10 < 1e-9 → Gate 1 passes; range = 1e6 → Gate 3 passes → Some
    ///
    /// **Sentinel**: replacing Gate 1 with `Q_DIAG_SCALING_MIN = 1e-10`
    /// makes 5e-10 > 1e-10 → Gate 1 fails → None → this test FAILS.
    #[test]
    fn try_q_diagonal_scaling_gate1_local_scale_sentinel() {
        let q =
            CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1e9_f64, 5e-10, 1e3], 2, 2).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0, 0.0],
            CscMatrix::new(0, 2),
            vec![],
            vec![(0.0, 1.0), (0.0, 1.0)],
        )
        .unwrap();
        assert!(
            try_q_diagonal_scaling(&prob).is_some(),
            "Gate 1 local scale: 5e-10 < Q_OFFDIAG_REL×1e3=1e-9 → scaling must trigger"
        );
    }

    #[test]
    fn test_q_diagonal_scaling_skips_non_diagonal_q() {
        let q = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, 2.0], 2, 2).unwrap();
        let c = vec![0.0, 0.0];
        let a = CscMatrix::new(0, 2);
        let b = vec![];
        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 2];
        let prob = QpProblem::new_all_le(q, c, a, b, bounds).unwrap();
        assert!(try_q_diagonal_scaling(&prob).is_none());
    }

    #[test]
    fn test_q_diagonal_scaling_skips_uniform_diagonal() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 2.0], 2, 2).unwrap();
        let c = vec![0.0, 0.0];
        let a = CscMatrix::new(0, 2);
        let b = vec![];
        let bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); 2];
        let prob = QpProblem::new_all_le(q, c, a, b, bounds).unwrap();
        assert!(try_q_diagonal_scaling(&prob).is_none());
    }

    /// ill-cond diagonal Q で scaling/unscale が roundtrip する。
    #[test]
    fn test_q_diagonal_scaling_roundtrip() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1e-7, 2.0], 2, 2).unwrap();
        let c = vec![-3.0, -4.0];
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let b = vec![1.0];
        let bounds = vec![(0.0, 100.0), (0.0, 100.0)];
        let prob = QpProblem::new(
            q.clone(),
            c.clone(),
            a.clone(),
            b.clone(),
            bounds.clone(),
            vec![crate::problem::ConstraintType::Eq],
        )
        .unwrap();

        let (scaled, col_scales) =
            try_q_diagonal_scaling(&prob).expect("ill-cond diag Q must trigger");
        let q_s = &scaled.q;
        for col in 0..2 {
            for k in q_s.col_ptr()[col]..q_s.col_ptr()[col + 1] {
                if q_s.row_ind()[k] == col {
                    assert!(
                        (q_s.values()[k] - 1.0).abs() < 1e-12,
                        "got {} at col {}",
                        q_s.values()[k],
                        col
                    );
                }
            }
        }
        assert!((col_scales[0] - 1.0 / (1e-7_f64).sqrt()).abs() < 1e-3);
        assert!((col_scales[1] - 1.0 / 2.0_f64.sqrt()).abs() < 1e-12);
        assert!((scaled.bounds[0].1 - 100.0 / col_scales[0]).abs() < 1e-9);
        assert!((scaled.bounds[1].1 - 100.0 / col_scales[1]).abs() < 1e-6);
    }

    /// solve_ipm 経由でも unscale 後に元問題 primal feas を満たすこと。
    #[test]
    fn test_q_diagonal_scaling_unscale_roundtrip() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1e-12, 2.0], 2, 2).unwrap();
        let c = vec![-3.0, -4.0];
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let b = vec![1.0];
        let bounds = vec![(0.0, 100.0), (0.0, 100.0)];
        let prob =
            QpProblem::new(q, c, a, b, bounds, vec![crate::problem::ConstraintType::Eq]).unwrap();

        let opts = SolverOptions::default();
        let result = solve_ipm(&prob, &opts);
        assert_eq!(result.status, crate::problem::SolveStatus::Optimal);
        // Full KKT + primal + bound invariant check (P1-C: assert_solver_invariants_qp coverage).
        crate::test_kkt::assert_solver_invariants_qp(&result, &prob);
        let ax = prob.a.mat_vec_mul(&result.solution).unwrap();
        assert!((ax[0] - 1.0).abs() < 1e-6);
        for j in 0..2 {
            let (lb, ub) = prob.bounds[j];
            assert!(result.solution[j] >= lb - 1e-9);
            assert!(result.solution[j] <= ub + 1e-9);
        }
    }

    fn make_simple_eq_qp() -> QpProblem {
        // min x  s.t.  x = 1.0,  x >= 0
        // optimal: x=1, obj=1
        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        QpProblem::new(
            q,
            vec![1.0],
            a,
            vec![1.0],
            vec![(0.0, f64::INFINITY)],
            vec![crate::problem::ConstraintType::Eq],
        )
        .unwrap()
    }

    /// guard_qp_optimal demotes corrupt Optimal (x=1e12 violates x=1) to NumericalError.
    #[test]
    fn guard_qp_optimal_catches_catastrophic_result() {
        let prob = make_simple_eq_qp();
        let corrupt = SolverResult {
            status: crate::problem::SolveStatus::Optimal,
            objective: 1e12,
            solution: vec![1e12],
            dual_solution: vec![0.0],
            bound_duals: vec![],
            ..Default::default()
        };
        let guarded = guard_qp_optimal(corrupt, &prob, &[]);
        assert_eq!(
            guarded.status,
            crate::problem::SolveStatus::NumericalError,
            "guard must demote catastrophic QP result: primal violation 1e12-1 >> 1e-1"
        );
    }

    /// No-op proof: with_qp_guard_disabled bypasses guard; corrupt result passes through.
    ///
    /// Load-bearing evidence: guard_qp_optimal_catches_catastrophic_result proves the
    /// guard demotes the same corrupt data WITHOUT disabling. Together these tests form
    /// the no-op proof: removing the guard body breaks the first test.
    #[test]
    fn guard_qp_optimal_no_op_proof() {
        let prob = make_simple_eq_qp();
        let corrupt = SolverResult {
            status: crate::problem::SolveStatus::Optimal,
            objective: 1e12,
            solution: vec![1e12],
            dual_solution: vec![0.0],
            bound_duals: vec![],
            ..Default::default()
        };
        let unguarded = with_qp_guard_disabled(|| guard_qp_optimal(corrupt, &prob, &[]));
        assert_eq!(
            unguarded.status,
            crate::problem::SolveStatus::Optimal,
            "with_qp_guard_disabled must pass corrupt result through as Optimal"
        );
    }

    /// guard_qp_optimal passes through valid Optimal results unchanged.
    ///
    /// Uses a 2-variable convex QP that IPM solves without reducing to 0 variables.
    #[test]
    fn guard_qp_optimal_passthrough_valid() {
        // min x1^2 + x2^2 s.t. x1 + x2 = 1, x1,x2 in [0,100]
        // Optimal: x1=x2=0.5, obj=0.25. Strictly convex → IPM solves cleanly.
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let prob = QpProblem::new(
            q,
            vec![0.0, 0.0],
            a,
            vec![1.0],
            vec![(0.0, 100.0), (0.0, 100.0)],
            vec![crate::problem::ConstraintType::Eq],
        )
        .unwrap();
        let opts = SolverOptions::default();
        let result = solve_ipm(&prob, &opts);
        assert_eq!(result.status, crate::problem::SolveStatus::Optimal);
        // Re-run guard on the already-valid result — must remain Optimal.
        let re_guarded = guard_qp_optimal(result.clone(), &prob, &[]);
        assert_eq!(
            re_guarded.status,
            crate::problem::SolveStatus::Optimal,
            "guard must not demote a valid Optimal QP result"
        );
    }

    /// guard_qp_optimal passes through non-Optimal statuses unchanged.
    #[test]
    fn guard_qp_optimal_passthrough_non_optimal() {
        let prob = make_simple_eq_qp();
        for status in [
            crate::problem::SolveStatus::Infeasible,
            crate::problem::SolveStatus::Timeout,
            crate::problem::SolveStatus::NumericalError,
            crate::problem::SolveStatus::SuboptimalSolution,
        ] {
            let r = SolverResult {
                status: status.clone(),
                ..Default::default()
            };
            let out = guard_qp_optimal(r, &prob, &[]);
            assert_eq!(out.status, status, "guard must pass through {status:?}");
        }
    }

    /// prove_optimal が dual_sign 違反で Err を返す場合、finalize_outcome は
    /// SuboptimalSolution を返す (Optimal を主張しない)。
    ///
    /// 構成: A=[[1],[-1]], b=[1,-1] の cancelling-Le QP で x=1 は両制約が active。
    /// y_bad=[-v,-v] では stationarity = [1,-1]·[-v,-v] = -v+v = 0 (cancels)、
    /// comp = y_i·slack_i = (-v)·0 = 0 (active constraint)。
    /// よって kkt/primal/bound/comp はすべて 0 だが dual_sign は Le で y<0 → 違反。
    /// satisfies_eps はパスするが prove_optimal が dual_sign で Err → SuboptimalSolution。
    #[test]
    fn finalize_outcome_dual_sign_notproven_demotes_to_suboptimal() {
        use crate::problem::ConstraintType;
        use otspot_num::sparse::CscMatrix;

        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0usize, 1], &[0, 0], &[1.0_f64, -1.0], 2, 1).unwrap();
        let prob = QpProblem::new(
            q,
            vec![0.0],
            a,
            vec![1.0, -1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Le, ConstraintType::Le],
        )
        .unwrap();
        let view = ProblemView::from_problem(&prob);
        let user_eps = 1e-6_f64;

        // y=[-0.1,-0.1] は Le 制約で dual_sign 違反 (Le → y≥0 required)。
        // stationarity: A^T y = [1,-1]·[-0.1,-0.1] = -0.1+0.1 = 0 (キャンセル)。
        // comp: y_i·slack_i = (-0.1)·0 = 0 (x=1 で両制約が active)。
        let outcome = IpmOutcome {
            solution: vec![1.0],
            dual_solution: vec![-0.1, -0.1],
            bound_duals: vec![],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };

        assert!(
            outcome.satisfies_eps(user_eps),
            "satisfies_eps must pass: all residuals=0, gap=0 (dual_sign は未検査)"
        );
        let result = finalize_outcome(outcome, user_eps, 1, None, false, &view);
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::SuboptimalSolution,
            "dual_sign 違反 → prove_optimal が Err → SuboptimalSolution に降格すべき"
        );
    }

    /// finalize_outcome が prove_optimal を通過する正常ケースの確認。
    ///
    /// A=[[1],[-1]], b=[1,-1] で x=1、y=[v,v] (v>0, Le 符号正) は
    /// dual_sign を含む全条件を通過し Optimal が返る。
    #[test]
    fn finalize_outcome_dual_sign_valid_returns_optimal() {
        use crate::problem::ConstraintType;
        use otspot_num::sparse::CscMatrix;

        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0usize, 1], &[0, 0], &[1.0_f64, -1.0], 2, 1).unwrap();
        let prob = QpProblem::new(
            q,
            vec![0.0],
            a,
            vec![1.0, -1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Le, ConstraintType::Le],
        )
        .unwrap();
        let view = ProblemView::from_problem(&prob);
        let user_eps = 1e-6_f64;

        // y=[v,v] (v>0) は stationarity キャンセル + Le 符号正 → 全条件通過。
        let outcome = IpmOutcome {
            solution: vec![1.0],
            dual_solution: vec![0.1, 0.1],
            bound_duals: vec![],
            objective: 0.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };

        assert!(outcome.satisfies_eps(user_eps));
        let result = finalize_outcome(outcome, user_eps, 1, None, false, &view);
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::Optimal,
            "有効な dual は prove_optimal を通過し Optimal が返るべき"
        );
    }

    /// finalize_outcome は numerical_failure=true を solution 非空でも NumericalError へ map する。
    ///
    /// **Sentinel**: `finalize_outcome` の `numerical_failure` 明示チェックを削除すると、
    /// non-empty solution は `solution.is_empty()` を通過し `satisfies_eps` 判定に進む。
    /// `numerical_failure=true` は `satisfies_eps` を false にするため `SuboptimalSolution` が返り、
    /// このテストは FAIL する。
    #[test]
    fn finalize_outcome_numerical_failure_maps_to_numerical_error() {
        let prob = make_simple_eq_qp();
        let view = ProblemView::from_problem(&prob);
        // numerical_failure=true だが solution は非空 — solution.is_empty() では捕捉されない。
        let outcome = IpmOutcome {
            solution: vec![1.0],
            dual_solution: vec![0.0],
            bound_duals: vec![0.0, 0.0],
            objective: 1.0,
            iterations: 3,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: true,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        };
        let result = finalize_outcome(outcome, 1e-6, 1, None, false, &view);
        assert_eq!(
            result.status,
            crate::problem::SolveStatus::NumericalError,
            "numerical_failure=true は solution 非空でも NumericalError でなければならない",
        );
    }

    /// x = D·x_s、z_orig = z_s/D の逆変換を直接検証。
    #[test]
    fn unscale_q_diagonal_reverses_x_and_bound_duals() {
        use otspot_num::sparse::CscMatrix;
        let n = 3;
        let q = CscMatrix::from_triplets(&[0, 1, 2], &[0, 1, 2], &[1.0, 4.0, 9.0], n, n).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![1.0_f64; n],
            CscMatrix::new(0, n),
            vec![],
            vec![(0.0, 5.0), (0.0, f64::INFINITY), (f64::NEG_INFINITY, 3.0)],
        )
        .unwrap();
        let col_scales = vec![2.0_f64, 0.5, 4.0];
        let mut result = SolverResult {
            status: SolveStatus::Optimal,
            solution: vec![1.0, 2.0, 3.0],
            dual_solution: vec![],
            bound_duals: vec![10.0, 20.0, 30.0, 40.0],
            ..SolverResult::default()
        };
        unscale_q_diagonal(&mut result, &col_scales, &prob);
        assert!((result.solution[0] - 2.0).abs() < 1e-12);
        assert!((result.solution[1] - 1.0).abs() < 1e-12);
        assert!((result.solution[2] - 12.0).abs() < 1e-12);
        assert!((result.bound_duals[0] - 5.0).abs() < 1e-12);
        assert!((result.bound_duals[1] - 40.0).abs() < 1e-12);
        assert!((result.bound_duals[2] - 15.0).abs() < 1e-12);
        assert!((result.bound_duals[3] - 10.0).abs() < 1e-12);
    }

    /// `iter_used` は attempt が実際に消費した反復数 (`IpmOutcome::iterations`) を
    /// 課金する。granted (per-attempt cap / 残予算) を課金してはならない。
    ///
    /// - 予算を使い切った attempt (iterations == granted) では guard が発火する。
    /// - 予算を使い切らなかった attempt では残りが次 attempt に渡る。
    ///
    /// **Sentinel**: `charged_iterations` を granted 課金へ revert すると
    /// `unspent_budget_carries_to_the_next_attempt` が 1 call で止まり fail する。
    mod iter_guard_charges_actual_consumption {
        use super::*;
        use std::cell::Cell;

        thread_local! {
            static CALL_COUNT: Cell<usize> = const { Cell::new(0) };
            static REPORTED_ITERS: Cell<usize> = const { Cell::new(0) };
        }

        fn mock_runner(
            _: &QpProblem,
            _: &QpPresolveResult,
            _: &SolverOptions,
            _: f64,
        ) -> IpmOutcome {
            CALL_COUNT.with(|c| c.set(c.get() + 1));
            IpmOutcome {
                iterations: REPORTED_ITERS.with(|c| c.get()),
                ..IpmOutcome::empty()
            }
        }

        fn run_with(reported: usize, max_iter: usize) -> usize {
            let prob = make_simple_eq_qp();
            let mut opts = SolverOptions::default();
            opts.ipm.max_iter = max_iter;
            opts.presolve = false; // attempt loop を単離
            CALL_COUNT.with(|c| c.set(0));
            REPORTED_ITERS.with(|c| c.set(reported));
            let _ = solve_ipm_with_runner(&prob, &opts, mock_runner);
            CALL_COUNT.with(|c| c.get())
        }

        #[test]
        fn exhausted_budget_stops_the_attempt_loop() {
            assert_eq!(
                run_with(2, 2),
                1,
                "granted=2 を丸ごと消費した attempt の後は iter_used=2 >= max_iter=2 で \
                 ループが止まるべき"
            );
        }

        #[test]
        fn unspent_budget_carries_to_the_next_attempt() {
            assert_eq!(
                run_with(1, 2),
                2,
                "1 反復しか消費していない attempt が残予算 (2-1=1) を次 attempt へ \
                 渡すべき (granted を課金する実装へ revert すると 1 call で止まる)"
            );
        }
    }

    /// The attempt loop tightens `opts.ipm.eps` for the inner IPM solve, but
    /// postsolve/original-space gates must still evaluate against the user eps.
    #[test]
    fn runner_receives_user_eps_separate_from_attempt_eps() {
        use std::cell::Cell;
        thread_local! {
            static SEEN_ATTEMPT_EPS: Cell<f64> = const { Cell::new(f64::NAN) };
            static SEEN_USER_EPS: Cell<f64> = const { Cell::new(f64::NAN) };
        }

        fn mock_runner(
            _: &QpProblem,
            _: &QpPresolveResult,
            options: &SolverOptions,
            user_eps: f64,
        ) -> IpmOutcome {
            SEEN_ATTEMPT_EPS.with(|c| c.set(options.ipm.eps));
            SEEN_USER_EPS.with(|c| c.set(user_eps));
            IpmOutcome::empty()
        }

        let prob = make_simple_eq_qp();
        let mut opts = SolverOptions::default();
        opts.ipm.eps = 1e-6;
        opts.ipm.max_iter = 1;
        opts.presolve = false;
        SEEN_ATTEMPT_EPS.with(|c| c.set(f64::NAN));
        SEEN_USER_EPS.with(|c| c.set(f64::NAN));

        let _ = solve_ipm_with_runner(&prob, &opts, mock_runner);

        let attempt_eps = SEEN_ATTEMPT_EPS.with(|c| c.get());
        let user_eps = SEEN_USER_EPS.with(|c| c.get());
        assert!(
            attempt_eps < user_eps,
            "attempt eps must be tightened below user eps; attempt={attempt_eps:e} user={user_eps:e}"
        );
        assert_eq!(
            user_eps, 1e-6,
            "runner must receive the external user eps, not the tightened attempt eps"
        );
    }

    /// A caller-set `Tolerance::Custom` must not leak into the inner attempt
    /// options: the inner IPPMM convergence check reads `options.ipm_eps()`
    /// (ippmm/iter.rs), which returns the Custom value when `tolerance` is set
    /// and silently bypasses the attempt loop's `opts.ipm.eps = user_eps /
    /// tighten` inner-target tightening. The IPM then stops at user_eps
    /// aggregate accuracy and postsolve refine burns the remaining budget
    /// (POWELL20 0.5s → 1000s post_refine regression, daf7ab54).
    ///
    /// Sentinel: reverting the `opts.tolerance = None` clear in
    /// `solve_ipm_with_runner` makes the runner-observed `ipm_eps()` equal the
    /// user eps (untightened) and `tolerance` non-None → both asserts fail.
    #[test]
    fn attempt_loop_clears_tolerance_so_inner_eps_is_tightened() {
        use std::cell::Cell;
        thread_local! {
            static SEEN_TOLERANCE_SET: Cell<bool> = const { Cell::new(true) };
            static SEEN_EFFECTIVE_EPS: Cell<f64> = const { Cell::new(f64::NAN) };
        }

        fn mock_runner(
            _: &QpProblem,
            _: &QpPresolveResult,
            options: &SolverOptions,
            _: f64,
        ) -> IpmOutcome {
            SEEN_TOLERANCE_SET.with(|c| c.set(options.tolerance.is_some()));
            SEEN_EFFECTIVE_EPS.with(|c| c.set(options.ipm_eps()));
            IpmOutcome::empty()
        }

        let prob = make_simple_eq_qp();
        let mut opts = SolverOptions {
            tolerance: Some(crate::options::Tolerance::Custom(1e-6)),
            presolve: false,
            ..SolverOptions::default()
        };
        opts.ipm.eps = 1e-6;
        opts.ipm.max_iter = 1;
        SEEN_TOLERANCE_SET.with(|c| c.set(true));
        SEEN_EFFECTIVE_EPS.with(|c| c.set(f64::NAN));

        let _ = solve_ipm_with_runner(&prob, &opts, mock_runner);

        assert!(
            !SEEN_TOLERANCE_SET.with(|c| c.get()),
            "inner attempt options must have tolerance cleared"
        );
        let effective = SEEN_EFFECTIVE_EPS.with(|c| c.get());
        assert!(
            effective < 1e-6,
            "runner-observed ipm_eps() must be the tightened inner target, \
             not the Custom user eps; got {effective:e}"
        );
    }

    /// The no-presolve fallback clears `opts.tolerance` while keeping the inner
    /// IPM target tightened; the runner must still receive the external user eps.
    #[test]
    fn fallback_runner_receives_user_eps_after_tolerance_clear() {
        use std::cell::Cell;
        thread_local! {
            static FALLBACK_ATTEMPT_EPS: Cell<f64> = const { Cell::new(f64::NAN) };
            static FALLBACK_USER_EPS: Cell<f64> = const { Cell::new(f64::NAN) };
        }

        fn mock_runner(
            _: &QpProblem,
            presolve: &QpPresolveResult,
            options: &SolverOptions,
            user_eps: f64,
        ) -> IpmOutcome {
            if presolve.ruiz_scaler.is_none() {
                FALLBACK_ATTEMPT_EPS.with(|c| c.set(options.ipm.eps));
                FALLBACK_USER_EPS.with(|c| c.set(user_eps));
            }
            IpmOutcome {
                solution: vec![0.0],
                dual_solution: vec![],
                bound_duals: vec![0.0],
                objective: 0.0,
                iterations: 1,
                kkt_residual_rel: 0.0,
                primal_residual_rel: 0.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 0.0,
                duality_gap_rel: 1e-3,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Converged,
            }
        }

        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let mut opts = SolverOptions {
            presolve: true,
            use_ruiz_scaling: true,
            ..SolverOptions::default()
        };
        opts.ipm.eps = 1e-6;
        opts.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4 + 2;
        FALLBACK_ATTEMPT_EPS.with(|c| c.set(f64::NAN));
        FALLBACK_USER_EPS.with(|c| c.set(f64::NAN));

        let _ = solve_ipm_with_runner(&prob, &opts, mock_runner);

        let attempt_eps = FALLBACK_ATTEMPT_EPS.with(|c| c.get());
        let user_eps = FALLBACK_USER_EPS.with(|c| c.get());
        assert!(
            attempt_eps.is_finite() && attempt_eps < user_eps,
            "fallback attempt eps must be tightened below user eps; attempt={attempt_eps:e} user={user_eps:e}"
        );
        assert_eq!(
            user_eps, 1e-6,
            "fallback runner must receive the external user eps after tolerance is cleared"
        );
    }

    /// Q-diagonal scaling calls the same attempt runner on the scaled problem;
    /// the scaled path must keep user eps separate from the tightened attempt eps.
    #[test]
    fn q_diagonal_scaled_runner_receives_user_eps() {
        use std::cell::Cell;
        thread_local! {
            static SEEN_ATTEMPT_EPS: Cell<f64> = const { Cell::new(f64::NAN) };
            static SEEN_USER_EPS: Cell<f64> = const { Cell::new(f64::NAN) };
        }

        fn mock_runner(
            _: &QpProblem,
            _: &QpPresolveResult,
            options: &SolverOptions,
            user_eps: f64,
        ) -> IpmOutcome {
            SEEN_ATTEMPT_EPS.with(|c| c.set(options.ipm.eps));
            SEEN_USER_EPS.with(|c| c.set(user_eps));
            IpmOutcome::empty()
        }

        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1e-7_f64, 2.0], 2, 2).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0, 0.0],
            CscMatrix::new(0, 2),
            vec![],
            vec![(0.0, 1.0), (0.0, 1.0)],
        )
        .unwrap();
        let (scaled_prob, col_scales) =
            try_q_diagonal_scaling(&prob).expect("ill-conditioned diagonal Q must scale");
        let mut scaled_opts = scale_warm_start_for_q_diag(&SolverOptions::default(), &col_scales);
        scaled_opts.ipm.eps = 1e-6;
        scaled_opts.ipm.max_iter = 1;
        scaled_opts.presolve = false;
        SEEN_ATTEMPT_EPS.with(|c| c.set(f64::NAN));
        SEEN_USER_EPS.with(|c| c.set(f64::NAN));

        let _ = solve_ipm_with_runner(&scaled_prob, &scaled_opts, mock_runner);

        let attempt_eps = SEEN_ATTEMPT_EPS.with(|c| c.get());
        let user_eps = SEEN_USER_EPS.with(|c| c.get());
        assert!(
            attempt_eps < user_eps,
            "scaled attempt eps must be tightened below user eps; attempt={attempt_eps:e} user={user_eps:e}"
        );
        assert_eq!(
            user_eps, 1e-6,
            "Q-diagonal scaled runner must receive the external user eps"
        );
    }

    /// Sentinel: `opts.schur_hint` is set to `Some(...)` before the main attempt loop,
    /// then reset to `None` at the start of the no-presolve fallback.
    ///
    /// A mock runner records the `schur_hint` seen during the fallback invocation
    /// (identified by `presolve.ruiz_scaler.is_none()`). The reset ensures the
    /// fallback IPM re-probes Schur suitability on the original (non-reduced) problem
    /// rather than reusing the decision from the presolve-reduced problem.
    ///
    /// **Sentinel**: removing `opts.schur_hint = None` at line ~596 of
    /// `solve_ipm_with_runner` causes the fallback runner to see `Some(_)`, making
    /// `fallback_schur_hint.get()` non-None → this test FAILS.
    #[test]
    fn schur_hint_is_reset_before_fallback() {
        use std::cell::Cell;
        thread_local! {
            static FALLBACK_SCHUR_HINT_IS_NONE: Cell<bool> = const { Cell::new(false) };
            static FALLBACK_REACHED: Cell<bool> = const { Cell::new(false) };
        }

        fn mock_runner(
            _: &QpProblem,
            presolve: &QpPresolveResult,
            options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            if presolve.ruiz_scaler.is_none() {
                FALLBACK_REACHED.with(|c| c.set(true));
                FALLBACK_SCHUR_HINT_IS_NONE.with(|c| c.set(options.schur_hint.is_none()));
            }
            // Always return unproven to force the fallback path to run.
            IpmOutcome {
                solution: vec![0.0],
                dual_solution: vec![],
                bound_duals: vec![0.0],
                objective: 0.0,
                iterations: 1,
                kkt_residual_rel: 0.0,
                primal_residual_rel: 0.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 0.0,
                duality_gap_rel: 1e-3,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Converged,
            }
        }

        // Use a small convex QP that triggers the no-presolve fallback path:
        // presolve=true + use_ruiz_scaling=true causes Ruiz scaling, and when the
        // main attempts do not prove optimal (duality_gap_rel=1e-3 > user_eps), the
        // fallback is invoked on the original problem (ruiz_scaler=None).
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let mut opts = SolverOptions {
            presolve: true,
            use_ruiz_scaling: true,
            ..SolverOptions::default()
        };
        opts.ipm.eps = 1e-6;
        opts.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4 + 2;
        FALLBACK_REACHED.with(|c| c.set(false));
        FALLBACK_SCHUR_HINT_IS_NONE.with(|c| c.set(false));

        let _ = solve_ipm_with_runner(&prob, &opts, mock_runner);

        assert!(
            FALLBACK_REACHED.with(|c| c.get()),
            "no-presolve fallback must be reached for this test to be meaningful"
        );
        assert!(
            FALLBACK_SCHUR_HINT_IS_NONE.with(|c| c.get()),
            "opts.schur_hint must be None when the no-presolve fallback runner is called"
        );
    }
    /// 非収束 iterate をどう作っても SuboptimalSolution を名乗れないことの sentinel 群。
    ///
    /// 旧 finalize (`!satisfies_eps && !timed_out → SuboptimalSolution`) を revert
    /// すると 3 テストとも SuboptimalSolution が返り FAIL する。
    mod nonconverged_finalize_sentinels {
        use super::*;
        use crate::problem::SolveStatus;
        use crate::qp::ipm_solver::outcome::IpmTermination;

        /// kkt_max = 1.0 の完全非収束 iterate (QPLIB stall の縮小再現)。
        fn nonconverged_outcome(termination: IpmTermination) -> IpmOutcome {
            IpmOutcome {
                solution: vec![0.0],
                dual_solution: vec![0.0],
                bound_duals: vec![0.0],
                objective: 0.0,
                iterations: 61,
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination,
            }
        }

        #[test]
        fn stall_termination_reports_stalled_not_suboptimal() {
            let prob = make_simple_eq_qp();
            let view = ProblemView::from_problem(&prob);
            let r = finalize_outcome(
                nonconverged_outcome(IpmTermination::Stalled),
                1e-6,
                1,
                None,
                false,
                &view,
            );
            assert_eq!(r.status, SolveStatus::Stalled, "got {:?}", r.status);
            assert!(!r.solution.is_empty(), "診断 iterate は保持される");
        }

        #[test]
        fn iteration_budget_termination_reports_max_iterations() {
            let prob = make_simple_eq_qp();
            let view = ProblemView::from_problem(&prob);
            let r = finalize_outcome(
                nonconverged_outcome(IpmTermination::IterationLimit),
                1e-6,
                1,
                None,
                false,
                &view,
            );
            assert_eq!(r.status, SolveStatus::MaxIterations, "got {:?}", r.status);
        }

        /// scaled 空間で収束したが元空間 user_eps に届かない精度床 → Stalled。
        #[test]
        fn accuracy_floor_termination_reports_stalled() {
            let prob = make_simple_eq_qp();
            let view = ProblemView::from_problem(&prob);
            let r = finalize_outcome(
                nonconverged_outcome(IpmTermination::Converged),
                1e-6,
                1,
                None,
                false,
                &view,
            );
            assert_eq!(r.status, SolveStatus::Stalled, "got {:?}", r.status);
        }
    }

    /// (キャンセル後の false Infeasible/Unbounded): `finalize_outcome`
    /// の API 境界 backstop sentinel。`cancelled`/deadline は `infeasibility_status`
    /// の return より先に判定されなければならない -- 旧順序 (infeasibility を
    /// 先に return) を revert すると、cancelled=true でも Infeasible/Unbounded が
    /// そのまま返り、これらのテストは FAIL する。
    mod cancelled_infeasibility_backstop_sentinels {
        use super::*;
        use crate::problem::SolveStatus;

        #[test]
        fn cancelled_infeasible_outcome_reports_timeout_not_infeasible() {
            let prob = make_simple_eq_qp();
            let view = ProblemView::from_problem(&prob);
            let outcome = IpmOutcome {
                iterations: 7,
                ..IpmOutcome::infeasibility(SolveStatus::Infeasible)
            };
            let r = finalize_outcome(outcome, 1e-6, 1, None, /* cancelled */ true, &view);
            assert_eq!(
                r.status,
                SolveStatus::Timeout,
                "cancelled=true must discard the Infeasible certificate, got {:?}",
                r.status
            );
            assert_eq!(r.iterations, 7, "diagnostic iteration count must survive");
        }

        #[test]
        fn cancelled_unbounded_outcome_reports_timeout_not_unbounded() {
            let prob = make_simple_eq_qp();
            let view = ProblemView::from_problem(&prob);
            let outcome = IpmOutcome {
                iterations: 4,
                ..IpmOutcome::infeasibility(SolveStatus::Unbounded)
            };
            let r = finalize_outcome(outcome, 1e-6, 1, None, /* cancelled */ true, &view);
            assert_eq!(
                r.status,
                SolveStatus::Timeout,
                "cancelled=true must discard the Unbounded certificate, got {:?}",
                r.status
            );
        }

        /// Deadline (not the `cancelled` flag) must trigger the same backstop.
        #[test]
        fn expired_deadline_infeasible_outcome_reports_timeout() {
            let prob = make_simple_eq_qp();
            let view = ProblemView::from_problem(&prob);
            let outcome = IpmOutcome {
                iterations: 3,
                ..IpmOutcome::infeasibility(SolveStatus::Infeasible)
            };
            let expired = Some(Instant::now() - std::time::Duration::from_secs(1));
            let r = finalize_outcome(outcome, 1e-6, 1, expired, /* cancelled */ false, &view);
            assert_eq!(
                r.status,
                SolveStatus::Timeout,
                "expired deadline must discard the Infeasible certificate, got {:?}",
                r.status
            );
        }

        /// Control: cancel 無く deadline 失効も無いとき、**検証済み (proven)** の
        /// Infeasible はそのまま返る (backstop が無条件撤回でなく `timed_out`
        /// ゲートであることを確認)。
        ///
        /// base 同名テスト `uncancelled_infeasible_outcome_still_reports_infeasible`
        /// は未証明 outcome の「そのまま返る」を pin していたが、QFORPLAN@1e-8
        /// 誤判定修正でその契約自体が撤回された (未証明判定は proven ゲートで
        /// 差し戻し)。AGENTS.md の既存テスト変更禁止規定に従い削除 + 別名
        /// 置き換えとする。未証明判定の withholding 自体は
        /// `finalize_withholds_unproven_infeasibility_verdict` が別途 pin する。
        #[test]
        fn uncancelled_certified_infeasible_outcome_still_reports_infeasible() {
            let prob = make_simple_eq_qp();
            let view = ProblemView::from_problem(&prob);
            let outcome = IpmOutcome {
                infeasibility_proven: true,
                ray_certificate: None,
                iterations: 7,
                ..IpmOutcome::infeasibility(SolveStatus::Infeasible)
            };
            let r = finalize_outcome(outcome, 1e-6, 1, None, /* cancelled */ false, &view);
            assert_eq!(
                r.status,
                SolveStatus::Infeasible,
                "baseline (no cancel, no deadline): got {:?}",
                r.status
            );
            assert_eq!(r.objective, f64::INFINITY);
        }
    }

    /// solve_ipm 経由の e2e sentinel (PR #66 round 2 / P1-3): presolve 無効で
    /// Q の厳密ゼロ行を持つ真に unbounded な QP (min 0.5x₁² - x₂ s.t. x₁=0 を
    /// 両側不等式で表現、x₂ 自由) が `Unbounded` を返すこと。検出器平坦性が
    /// 正則化項 (Q+ρI)·dx を織り込んだ旧実装では、ゼロ行の componentwise tol=0
    /// に ρ·dx (ρ 床 ≥1e-14) が勝って検出器が fire せず、この status は
    /// 得られない (common.rs::verify_ray_accepts_exact_nullspace_direction_
    /// under_regularization と同機構の実機再現)。
    #[test]
    fn ipm_reports_unbounded_for_zero_q_row_ray_with_presolve_off() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 2).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            a,
            vec![0.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let opts = SolverOptions {
            presolve: false,
            ..Default::default()
        };
        let r = solve_ipm(&prob, &opts);
        assert_eq!(
            r.status,
            crate::problem::SolveStatus::Unbounded,
            "exact nullspace ray (e₂) must survive the detector under regularization, got {:?}",
            r.status
        );
    }

    /// solve_ipm 経由の e2e sentinel (PR #66 round 3 / P2): presolve 無効で
    /// 恒等ゼロ制約行 (0=0) を持つ真に unbounded な QP (min -x₂ s.t. x₁=0 を
    /// 両側不等式 + 0=0 行で表現) が `Unbounded` を返すこと。検出器の
    /// `>=` 棄却比較はゼロ行の残差 0 / tol 0 を棄却し検証到達を拒否するため
    /// この status は得られない (common.rs::verify_ray_accepts_unbounded_with_
    /// identically_zero_constraint_row と同機構の実機再現)。
    #[test]
    fn ipm_reports_unbounded_with_identically_zero_row_and_presolve_off() {
        let q = CscMatrix::new(2, 2);
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 3, 2).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            a,
            vec![0.0, 0.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let opts = SolverOptions {
            presolve: false,
            ..Default::default()
        };
        let r = solve_ipm(&prob, &opts);
        assert_eq!(
            r.status,
            crate::problem::SolveStatus::Unbounded,
            "an identically zero constraint row must not veto the unboundedness proof, got {:?}",
            r.status
        );
    }

    /// 実機経路の pin: `min -x, 0·x ≤ 0, x ≤ 1` (presolve 無効) は x* = 1, 目的値 -1 の
    /// 有界 LP であり、空疎行が残っても `Unbounded` を返してはならない (Codex P1 反例の
    /// 問題そのもの。検証器単体の反例は common.rs の
    /// `verify_ray_rejects_slack_noise_on_vacuous_row_excusing_bound_exit`)。
    #[test]
    fn ipm_does_not_report_unbounded_for_bounded_lp_with_vacuous_row_and_presolve_off() {
        let prob = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.0],
            CscMatrix::new(1, 1),
            vec![0.0],
            vec![(f64::NEG_INFINITY, 1.0)],
        )
        .unwrap();
        let opts = SolverOptions {
            presolve: false,
            ..Default::default()
        };
        let r = solve_ipm(&prob, &opts);
        assert_ne!(r.status, crate::problem::SolveStatus::Unbounded);
        assert_eq!(r.status, crate::problem::SolveStatus::Optimal);
        assert!(
            (r.objective + 1.0).abs() < 1e-6,
            "x* = 1 → obj = -1, got {}",
            r.objective
        );
    }

    /// 実機経路の pin (#69): `min -x, 0·x ≤ -1, x ≥ 0` は実行可能点を持たない。c が
    /// 降下方向を与えても `Unbounded` ではなく `Infeasible` を返す。
    #[test]
    fn ipm_reports_infeasible_for_zero_row_with_negative_rhs_and_presolve_off() {
        let prob = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.0],
            CscMatrix::new(1, 1),
            vec![-1.0],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let opts = SolverOptions {
            presolve: false,
            ..Default::default()
        };
        let r = solve_ipm(&prob, &opts);
        assert_eq!(r.status, crate::problem::SolveStatus::Infeasible);
    }

    /// 公開 API 経由の sentinel: 到達不能 eps では IPM は有限残差まで収束するが
    /// satisfies_eps は常に false → 解品質を主張する status を返してはならない。
    /// 旧 finalize (:778) を revert すると SuboptimalSolution が返り FAIL する。
    #[test]
    fn unreachable_eps_reports_stalled_via_public_api() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[-1.0, -1.0], 1, 2).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0, 0.0],
            a,
            vec![-1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let mut opts = SolverOptions::default();
        opts.ipm.eps = 1e-200;
        let r = solve_ipm(&prob, &opts);
        assert_eq!(
            r.status,
            crate::problem::SolveStatus::Stalled,
            "unreachable eps must not mint a solution-claiming status, got {:?}",
            r.status
        );
        assert!(!r.solution.is_empty(), "診断 iterate は保持される");
    }

    /// attempt loop の同一 outcome 早期打ち切り sentinel。
    ///
    /// runner が毎回 bit 同一の非収束 outcome を返す構成 (真の決定的 stall) では、
    /// attempt list (この構成で 4 attempt) を CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK
    /// (=3) attempt で打ち切る。dfl001 退化 (2 連続で打ち切ると 3 投目で脱出できる
    /// ケースを取り逃す) を受けて 2→3 に変更した。早期打ち切りを完全に revert すると
    /// 4 回呼ばれてこのテストが FAIL する。
    mod identical_attempt_early_break {
        use super::*;
        use crate::problem::SolveStatus;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static IDENTICAL_CALLS: AtomicUsize = AtomicUsize::new(0);

        fn runner_identical_stall(
            _problem: &QpProblem,
            _presolve: &QpPresolveResult,
            _options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            IDENTICAL_CALLS.fetch_add(1, Ordering::SeqCst);
            IpmOutcome {
                solution: vec![0.25],
                dual_solution: vec![0.5],
                bound_duals: vec![0.0],
                objective: 0.25,
                iterations: 61,
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Stalled,
            }
        }

        #[test]
        fn identical_consecutive_attempts_break_early() {
            let prob = make_simple_eq_qp();
            // presolve/Ruiz 無効 → attempts = [(false, 100), (false, 1000),
            // (false, 10), (false, 1)] の 4 attempt 構成、fallback loop なし。
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: false,
                ..Default::default()
            };
            opts.ipm.eps = 1e-6;

            IDENTICAL_CALLS.store(0, Ordering::SeqCst);
            let (result, _) = solve_ipm_with_runner(&prob, &opts, runner_identical_stall);
            let calls = IDENTICAL_CALLS.load(Ordering::SeqCst);
            assert_eq!(
                calls, 3,
                "bit 同一 stall は 3 連続 (CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK) で \
                 打ち切るべき (2 連続打ち切りに戻すと 2、早期打ち切り自体を revert すると 4)"
            );
            assert_eq!(
                result.status,
                SolveStatus::Stalled,
                "got {:?}",
                result.status
            );
        }
    }

    /// best が IterationLimit (MAX_ITER_PER_ATTEMPT による強制打ち切り、genuine
    /// な stall/収束/deadline ではない) のまま attempts 列を使い切って通常終了
    /// した場合の延長 attempt sentinel。
    ///
    /// 実測 (LISWET7/LISWET1 @ eps=1e-8): base_tighten=1.0 では attempts 列が
    /// [(false,1.0),(false,10.0)] の 2 要素しかなく、futility 閾値
    /// (CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK=3) に届く前に通常終了する。
    /// 「異なる tighten を試すのが無意味 (futility)」と「この設定のまま反復を
    /// 続けても無意味 (IterationLimit ではなく genuine stall)」は別の命題 —
    /// 後者のみが延長を正当化しない。deadline がある場合、ループ終了時点の
    /// best が IterationLimit なら 1 回だけ延長 attempt (新たな iteration cap
    /// を課さず、残り wall time を使い切る) を追加する。
    mod iteration_limit_extends_with_deadline {
        use super::*;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        static EXT_MAX_ITER_SEEN: AtomicUsize = AtomicUsize::new(0);
        static EXT_DEADLINE_SEEN: AtomicUsize = AtomicUsize::new(0);

        /// attempts 列 (2 要素、eps=1e-8) の両方が IterationLimit を返し、
        /// 3 call目 (延長) は渡された max_iter/deadline を記録してより良い
        /// 残差の outcome を返す。
        fn runner_iteration_limit_then_extends(
            _problem: &QpProblem,
            _presolve: &QpPresolveResult,
            options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            let call = CALLS.fetch_add(1, Ordering::SeqCst) + 1;
            if call <= 2 {
                IpmOutcome {
                    solution: vec![0.25],
                    dual_solution: vec![0.5],
                    bound_duals: vec![0.0],
                    objective: 0.25,
                    iterations: 500,
                    kkt_residual_rel: 1.0,
                    primal_residual_rel: 1.0,
                    bound_violation: 0.0,
                    complementarity_residual_rel: 1.0,
                    duality_gap_rel: 1.0,
                    numerical_failure: false,
                    infeasibility_status: None,
                    infeasibility_proven: false,
                    ray_certificate: None,
                    is_locally_optimal: false,
                    postsolve_krylov_ir_skipped: false,
                    timing: None,
                    termination: IpmTermination::IterationLimit,
                }
            } else {
                EXT_MAX_ITER_SEEN.store(options.ipm.max_iter, Ordering::SeqCst);
                EXT_DEADLINE_SEEN.store(usize::from(options.deadline.is_some()), Ordering::SeqCst);
                IpmOutcome {
                    solution: vec![0.1],
                    dual_solution: vec![0.2],
                    bound_duals: vec![0.0],
                    objective: 0.1,
                    iterations: 12_345,
                    kkt_residual_rel: 1e-3,
                    primal_residual_rel: 1e-3,
                    bound_violation: 0.0,
                    complementarity_residual_rel: 1e-3,
                    duality_gap_rel: 1e-3,
                    numerical_failure: false,
                    infeasibility_status: None,
                    infeasibility_proven: false,
                    ray_certificate: None,
                    is_locally_optimal: false,
                    postsolve_krylov_ir_skipped: false,
                    timing: None,
                    termination: IpmTermination::IterationLimit,
                }
            }
        }

        fn base_opts() -> SolverOptions {
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: false,
                ..Default::default()
            };
            // eps=1e-8 → dynamic_base_tighten の ratio<=1.0 分岐 → base_tighten=1.0
            // → attempts=[(false,1.0),(false,10.0)] のちょうど 2 要素。
            opts.ipm.eps = 1e-8;
            opts
        }

        #[test]
        fn extends_once_past_max_iter_per_attempt_when_deadline_present() {
            let prob = make_simple_eq_qp();
            let mut opts = base_opts();
            opts.deadline = Some(Instant::now() + Duration::from_secs(3600));

            CALLS.store(0, Ordering::SeqCst);
            EXT_MAX_ITER_SEEN.store(0, Ordering::SeqCst);
            EXT_DEADLINE_SEEN.store(0, Ordering::SeqCst);
            let (result, _) =
                solve_ipm_with_runner(&prob, &opts, runner_iteration_limit_then_extends);

            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                3,
                "attempts 列 (2 call) を IterationLimit のまま使い切った後、\
                 deadline がある場合は延長 attempt がちょうど1回追加で発火する \
                 べき (2 call のままなら延長が発火していない、4 call 以上なら \
                 複数回発火している)"
            );
            assert!(
                EXT_MAX_ITER_SEEN.load(Ordering::SeqCst) > MAX_ITER_PER_ATTEMPT,
                "延長 attempt には MAX_ITER_PER_ATTEMPT ({MAX_ITER_PER_ATTEMPT}) を \
                 超える max_iter が渡るべき (新たな固定 cap を課してはいけない), got {}",
                EXT_MAX_ITER_SEEN.load(Ordering::SeqCst)
            );
            assert_eq!(
                EXT_DEADLINE_SEEN.load(Ordering::SeqCst),
                1,
                "延長 attempt にも deadline が引き継がれるべき (genuine な終了条件)"
            );
            assert_eq!(
                result.iterations, 12_345,
                "延長 attempt の outcome (iterations=12345) が IterationLimit \
                 だった best (iterations=500) より優先されるべき、got iterations={}",
                result.iterations
            );
        }

        /// IterationLimit ではなく genuine な Stalled で attempts 列を使い切った
        /// 場合は延長してはいけない (「cap で打ち切られた」と「そもそも動けない」
        /// の区別)。
        #[test]
        fn does_not_extend_when_best_is_genuinely_stalled() {
            fn runner_stalled(
                _problem: &QpProblem,
                _presolve: &QpPresolveResult,
                _options: &SolverOptions,
                _user_eps: f64,
            ) -> IpmOutcome {
                CALLS.fetch_add(1, Ordering::SeqCst);
                IpmOutcome {
                    solution: vec![0.25],
                    dual_solution: vec![0.5],
                    bound_duals: vec![0.0],
                    objective: 0.25,
                    iterations: 61,
                    kkt_residual_rel: 1.0,
                    primal_residual_rel: 1.0,
                    bound_violation: 0.0,
                    complementarity_residual_rel: 1.0,
                    duality_gap_rel: 1.0,
                    numerical_failure: false,
                    infeasibility_status: None,
                    infeasibility_proven: false,
                    ray_certificate: None,
                    is_locally_optimal: false,
                    postsolve_krylov_ir_skipped: false,
                    timing: None,
                    termination: IpmTermination::Stalled,
                }
            }

            let prob = make_simple_eq_qp();
            let mut opts = base_opts();
            opts.deadline = Some(Instant::now() + Duration::from_secs(3600));

            CALLS.store(0, Ordering::SeqCst);
            let _ = solve_ipm_with_runner(&prob, &opts, runner_stalled);
            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                2,
                "genuine な Stalled (IterationLimit ではない) は deadline が \
                 あっても延長してはいけない, got {} calls",
                CALLS.load(Ordering::SeqCst)
            );
        }

        /// IterationLimit で attempts 列を使い切っても deadline が無ければ
        /// 延長は発火しない (無制限反復を許すことになるため)。
        #[test]
        fn does_not_extend_without_deadline() {
            let prob = make_simple_eq_qp();
            let mut opts = base_opts();
            opts.deadline = None;

            CALLS.store(0, Ordering::SeqCst);
            let _ = solve_ipm_with_runner(&prob, &opts, runner_iteration_limit_then_extends);
            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                2,
                "deadline が無ければ IterationLimit のまま attempts 列を使い切っても \
                 延長 attempt を追加してはいけない (genuine な終了条件が無いまま \
                 無制限反復を許すことになる)"
            );
        }
    }

    /// 浅い `Converged` が `best` を奪っても、cap で切られた深い
    /// `IterationLimit` の設定を延長することの sentinel。
    ///
    /// LISWET7 @ eps=1e-6 では tighten=1 の浅い inner Converged
    /// (元空間 comp≈4.8e-4) が証明書 score で深い IterationLimit に勝ち
    /// `best` になる。旧 `needs_extension` は best の termination だけを見たため
    /// 延長をスキップして Stalled に落ちた。progress を別追跡して延長先を
    /// 選ぶ修正を revert すると、延長が発火せず calls=2 / iterations=9 になる。
    mod iteration_limit_progress_extends_past_shallow_converged_best {
        use super::*;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        /// 延長 attempt が観測した tighten。0 は未観測。
        static EXT_TIGHTEN: AtomicUsize = AtomicUsize::new(0);
        static EXT_MAX_ITER: AtomicUsize = AtomicUsize::new(0);

        /// x=1−violation, y=−1 で stationarity を満たし、primal 残差だけを
        /// violation にした outcome (prove_optimal の再計算 score を制御する)。
        fn residual_outcome(violation: f64, termination: IpmTermination) -> IpmOutcome {
            IpmOutcome {
                solution: vec![1.0 - violation],
                dual_solution: vec![-1.0],
                bound_duals: vec![0.0],
                objective: 1.0 - violation,
                iterations: if termination == IpmTermination::Converged {
                    9
                } else {
                    500
                },
                kkt_residual_rel: 0.0,
                primal_residual_rel: violation,
                bound_violation: 0.0,
                complementarity_residual_rel: 0.0,
                duality_gap_rel: violation,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination,
            }
        }

        fn runner(
            _problem: &QpProblem,
            _presolve: &QpPresolveResult,
            options: &SolverOptions,
            user_eps: f64,
        ) -> IpmOutcome {
            CALLS.fetch_add(1, Ordering::SeqCst);
            let tighten = (user_eps / options.ipm.eps).round() as usize;
            if options.ipm.max_iter > MAX_ITER_PER_ATTEMPT {
                EXT_TIGHTEN.store(tighten, Ordering::SeqCst);
                EXT_MAX_ITER.store(options.ipm.max_iter, Ordering::SeqCst);
                return IpmOutcome {
                    solution: vec![1.0],
                    dual_solution: vec![-1.0],
                    bound_duals: vec![0.0],
                    objective: 1.0,
                    iterations: 12_345,
                    kkt_residual_rel: 0.0,
                    primal_residual_rel: 0.0,
                    bound_violation: 0.0,
                    complementarity_residual_rel: 0.0,
                    duality_gap_rel: 0.0,
                    numerical_failure: false,
                    infeasibility_status: None,
                    infeasibility_proven: false,
                    ray_certificate: None,
                    is_locally_optimal: false,
                    postsolve_krylov_ir_skipped: false,
                    timing: None,
                    termination: IpmTermination::Converged,
                };
            }
            if tighten == 1 {
                residual_outcome(1e-4, IpmTermination::Converged)
            } else {
                residual_outcome(1e-2, IpmTermination::IterationLimit)
            }
        }

        #[test]
        fn extension_uses_deep_iteration_limit_config_not_shallow_best() {
            let prob = make_simple_eq_qp();
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: false,
                ..Default::default()
            };
            opts.ipm.eps = 1e-8;
            opts.deadline = Some(Instant::now() + Duration::from_secs(3600));

            CALLS.store(0, Ordering::SeqCst);
            EXT_TIGHTEN.store(0, Ordering::SeqCst);
            EXT_MAX_ITER.store(0, Ordering::SeqCst);
            let (result, _) = solve_ipm_with_runner(&prob, &opts, runner);

            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                3,
                "深い IterationLimit が progress として延長されるべき \
                 (calls=2 なら shallow Converged best が延長を阻んでいる)"
            );
            assert_eq!(
                EXT_TIGHTEN.load(Ordering::SeqCst),
                10,
                "延長は best (tighten=1 の Converged) ではなく progress \
                 (tighten=10 の IterationLimit) の設定で走るべき"
            );
            assert!(
                EXT_MAX_ITER.load(Ordering::SeqCst) > MAX_ITER_PER_ATTEMPT,
                "延長には per-attempt cap を超える max_iter が渡るべき, got {}",
                EXT_MAX_ITER.load(Ordering::SeqCst)
            );
            assert_eq!(
                result.status,
                SolveStatus::Optimal,
                "got {:?}",
                result.status
            );
            assert_eq!(
                result.iterations, 12_345,
                "延長 outcome が best を置き換えるべき, got {}",
                result.iterations
            );
        }
    }

    /// 失敗した延長 attempt が `iter_used` 予算を食い潰し、下流の
    /// `run_no_presolve_fallback` を無条件にスキップさせないことの sentinel。
    ///
    /// 延長 attempt には残予算全部 (`options.ipm.max_iter` の既定は `usize::MAX`)
    /// が渡る。旧実装は「未収束なら granted を丸ごと課金」していたため、stall で
    /// 137 反復だけ使って早期終了した 1 回の延長が `iter_used` を飽和させ、
    /// no-presolve fallback の `iter_used >= user_max_iter` ガードに即座に
    /// 引っかかっていた。
    ///
    /// 実測 (QSHELL @ eps=1e-6, timeout=1000s, 床が QP にも掛かっていた
    /// 1babe8bc 時点): この経路で fallback が消え、元は fallback が 56 反復で
    /// 証明していた Optimal が Stalled/MaxIterations に退化した
    /// (PASS 13.9s → STALLED 19.4s)。床のゲート修正で QSHELL 自体はこの経路に
    /// 入らなくなった (`charged_iterations` 単独 revert では
    /// `qshell_reaches_optimal_through_the_no_presolve_fallback` は 18.89s PASS)
    /// ので、本 unit test が本修正の単独 sentinel である。
    ///
    /// Sentinel: `charged_iterations` を `if satisfies { outcome.iterations }
    /// else { granted }` に revert すると fallback が 0 回になり fail する。
    mod failed_extension_keeps_no_presolve_fallback_reachable {
        use super::*;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        static LADDER_CALLS: AtomicUsize = AtomicUsize::new(0);
        static FALLBACK_CALLS: AtomicUsize = AtomicUsize::new(0);
        static EXT_GRANTED: AtomicUsize = AtomicUsize::new(0);

        /// presolve+Ruiz lane: 最初の 3 call は bit 同一の IterationLimit
        /// (= 500 iter 強制打ち切り) を返して ladder を early-break させ、
        /// 4 call 目 (延長) は granted を記録した上で 137 反復で stall する。
        /// no-presolve fallback (`ruiz_scaler.is_none()`) は証明可能な最適解を返す。
        fn runner_extension_stalls_then_fallback_proves(
            _problem: &QpProblem,
            presolve: &QpPresolveResult,
            options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            if presolve.ruiz_scaler.is_none() {
                FALLBACK_CALLS.fetch_add(1, Ordering::SeqCst);
                return IpmOutcome {
                    solution: vec![0.0],
                    dual_solution: vec![],
                    bound_duals: vec![0.0],
                    objective: 0.0,
                    iterations: 56,
                    kkt_residual_rel: 0.0,
                    primal_residual_rel: 0.0,
                    bound_violation: 0.0,
                    complementarity_residual_rel: 0.0,
                    duality_gap_rel: 0.0,
                    numerical_failure: false,
                    infeasibility_status: None,
                    infeasibility_proven: false,
                    ray_certificate: None,
                    is_locally_optimal: false,
                    postsolve_krylov_ir_skipped: false,
                    timing: None,
                    termination: IpmTermination::Converged,
                };
            }
            let call = LADDER_CALLS.fetch_add(1, Ordering::SeqCst) + 1;
            if call <= CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK {
                return IpmOutcome {
                    solution: vec![0.25],
                    dual_solution: vec![],
                    bound_duals: vec![0.0, 0.0],
                    objective: 0.25,
                    iterations: MAX_ITER_PER_ATTEMPT,
                    kkt_residual_rel: 1.0,
                    primal_residual_rel: 1.0,
                    bound_violation: 0.0,
                    complementarity_residual_rel: 1.0,
                    duality_gap_rel: 1.0,
                    numerical_failure: false,
                    infeasibility_status: None,
                    infeasibility_proven: false,
                    ray_certificate: None,
                    is_locally_optimal: false,
                    postsolve_krylov_ir_skipped: false,
                    timing: None,
                    termination: IpmTermination::IterationLimit,
                };
            }
            EXT_GRANTED.store(options.ipm.max_iter, Ordering::SeqCst);
            IpmOutcome {
                solution: vec![0.3],
                dual_solution: vec![],
                bound_duals: vec![0.0, 0.0],
                objective: 0.3,
                iterations: 137,
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Stalled,
            }
        }

        #[test]
        fn stalled_extension_charges_only_what_it_consumed() {
            // min 0.5 x²  s.t. x >= 0 (最適 x=0, obj=0) — fallback の返す
            // solution=[0.0] が prove_optimal を通る最小構成。
            let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
            let prob = QpProblem::new_all_le(
                q,
                vec![0.0],
                CscMatrix::new(0, 1),
                vec![],
                vec![(0.0, f64::INFINITY)],
            )
            .unwrap();
            let mut opts = SolverOptions {
                presolve: true,
                use_ruiz_scaling: true,
                ..Default::default()
            };
            opts.ipm.eps = 1e-6;
            // 既定の max_iter (usize::MAX) を維持: 延長 attempt に渡る残予算が
            // 実質無限になる本番構成そのもの。
            assert_eq!(opts.ipm.max_iter, usize::MAX);
            opts.deadline = Some(Instant::now() + Duration::from_secs(3600));

            LADDER_CALLS.store(0, Ordering::SeqCst);
            FALLBACK_CALLS.store(0, Ordering::SeqCst);
            EXT_GRANTED.store(0, Ordering::SeqCst);
            let (result, _) =
                solve_ipm_with_runner(&prob, &opts, runner_extension_stalls_then_fallback_proves);

            assert!(
                EXT_GRANTED.load(Ordering::SeqCst) > MAX_ITER_PER_ATTEMPT,
                "延長 attempt には残予算全部が渡る前提が崩れている, granted={}",
                EXT_GRANTED.load(Ordering::SeqCst)
            );
            assert!(
                FALLBACK_CALLS.load(Ordering::SeqCst) >= 1,
                "137 反復で stall した延長 attempt が iter_used 予算を使い切っては \
                 ならない (no-presolve fallback が 1 度も呼ばれていない: \
                 charged_iterations が granted を課金する実装に revert している)"
            );
            assert_eq!(
                result.status,
                crate::problem::SolveStatus::Optimal,
                "fallback が証明した Optimal が返るべき, got {:?}",
                result.status
            );
        }
    }

    /// P3-2 sentinel (dual-lane 正方向): Ruiz 有効 (2 lane 交互) の attempts 列でも
    /// 「全 attempt が真に bit 同一の決定論的 stall」なら early-break が実際に
    /// 発火することを検証する。`identical_attempt_early_break` は no-Ruiz
    /// (単一 lane) 構成のみをカバーしており、dual-lane 構成での正方向 (打ち切る
    /// べきときに打ち切る) を検証する sentinel が欠けていた。
    ///
    /// 期待値の導出 (attempts 列構造 + CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK=3
    /// から独立に計算): presolve 無効 + use_ruiz_scaling=true, eps=1e-6 →
    /// base_tighten=100 → attempts = [(true,100),(false,100),(true,1000),
    /// (false,1000),(true,10000),(false,10000),(true,10),(false,10),(true,1),
    /// (false,1)] (10 要素、lane が true/false と交互)。runner が入力に関わらず
    /// 常に同一 bit を返す (真の決定論的 stall = 両 lane とも同一) とき、打ち切りは
    /// lane 単位: lane=true は出現 call#1,3,5 で run_len 1→2→3 に達し call#5 で
    /// dead 化、lane=false は call#2,4,6 で 1→2→3 に達し call#6 で dead 化する。
    /// 両 lane dead になった call#6 で ladder を終える → 実行 call 数は 6。
    /// (旧実装は片 lane が閾値到達で ladder 全体を break していたため 5 だった。
    /// early-break を完全削除すると 10 回全走し FAIL する。)
    mod dual_lane_true_stall_breaks_at_third_occurrence {
        use super::*;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);

        fn runner_always_identical(
            _problem: &QpProblem,
            _presolve: &QpPresolveResult,
            _options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            CALLS.fetch_add(1, Ordering::SeqCst);
            IpmOutcome {
                solution: vec![0.42],
                dual_solution: vec![0.7],
                bound_duals: vec![0.0],
                objective: 0.42,
                iterations: 61,
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Stalled,
            }
        }

        #[test]
        fn dual_lane_true_stall_breaks_at_expected_call_count() {
            let prob = make_simple_eq_qp();
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: true,
                ..Default::default()
            };
            opts.ipm.eps = 1e-6;

            CALLS.store(0, Ordering::SeqCst);
            let (result, _) = solve_ipm_with_runner(&prob, &opts, runner_always_identical);
            let calls = CALLS.load(Ordering::SeqCst);
            assert_eq!(
                calls, 6,
                "真の決定論的 stall (dual-lane) は各 lane が独立に 3rd occurrence に \
                 達し、両 lane dead になる全体 6 call 目で打ち切るべき, got {calls}"
            );
            assert_eq!(
                result.status,
                SolveStatus::Stalled,
                "got {:?}",
                result.status
            );
        }
    }

    /// P1-2 sentinel: Ruiz on/off だけが違う「tighten 同一」ペア (attempts 列先頭
    /// [(true,t),(false,t)]) が bit 同一でも、それは「Ruiz が no-op」なだけで
    /// tighten を上げても改善しないという証拠ではない。tighten ladder を丸ごと
    /// skip してはいけない。
    ///
    /// runner は options.ipm.eps (= tighten の写像) だけに依存する値を返す (Ruiz
    /// on/off を無視) — Ruiz が完全に no-op な問題を模擬する。lane 分離を revert
    /// すると (true,100) vs (false,100) が誤って「同一」判定され 2 attempt で
    /// 打ち切られる。
    mod ruiz_flip_pair_does_not_false_trigger_stall {
        use super::*;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);

        fn runner_tighten_keyed(
            _problem: &QpProblem,
            _presolve: &QpPresolveResult,
            options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            CALLS.fetch_add(1, Ordering::SeqCst);
            IpmOutcome {
                solution: vec![options.ipm.eps],
                dual_solution: vec![0.5],
                bound_duals: vec![0.0],
                objective: options.ipm.eps,
                iterations: 61,
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Stalled,
            }
        }

        #[test]
        fn ruiz_flip_pair_does_not_false_trigger_stall_break() {
            let prob = make_simple_eq_qp();
            // presolve 無効 + use_ruiz_scaling=true → attempts = [(true,100),
            // (false,100),(true,1000),(false,1000),(true,10000),(false,10000),
            // (true,10),(false,10),(true,1),(false,1)] の 10 attempt 構成
            // (eps=1e-6 → base_tighten=100)。
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: true,
                ..Default::default()
            };
            opts.ipm.eps = 1e-6;

            CALLS.store(0, Ordering::SeqCst);
            let _ = solve_ipm_with_runner(&prob, &opts, runner_tighten_keyed);
            let calls = CALLS.load(Ordering::SeqCst);
            assert_eq!(
                calls, 10,
                "Ruiz on/off だけが違う同一 tighten ペアで誤って打ち切ってはいけない \
                 (tighten ladder 全 10 attempt を尽くすべき), got {calls}"
            );
        }
    }

    /// P1-2 追加 sentinel (dfl001 退化の再現): 同一 lane 内で 2 連続 bit 一致した
    /// 後、3 投目で bit が変わる合成ケースでは打ち切ってはいけない (全 attempt を
    /// 尽くすべき)。
    ///
    /// 実測 trace (dfl001, netlib LP): lane=true は tighten=100→1000 で 2 連続
    /// bit 同一 (iter=115) だったが、tighten=10000 の 3 投目で iter=136 に変化し
    /// 脱出できた。2 連続で打ち切ると、この 3 投目や反対 lane の attempt
    /// (best 候補になり得た) を試す機会を失い、Optimal→Stalled に退化する。
    ///
    /// runner は tighten∈{100,1000} で同一 bit、tighten∈{10000,10,1} でそれぞれ
    /// 異なる bit を返す (Ruiz on/off に依存しない — 両 lane で同じパターン)。
    /// これにより両 lane とも run_len は最大 2 までしか伸びず、3 に到達しない。
    mod two_consecutive_match_then_diverge_does_not_break {
        use super::*;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);
        const USER_EPS: f64 = 1e-6;
        // tighten=100,1000 それぞれの inner eps。両者は同一 bit を返す (2 連続一致)。
        const EPS_TIGHTEN_100: f64 = USER_EPS / 100.0;
        const EPS_TIGHTEN_1000: f64 = USER_EPS / 1000.0;

        fn runner_two_match_then_diverge(
            _problem: &QpProblem,
            _presolve: &QpPresolveResult,
            options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            CALLS.fetch_add(1, Ordering::SeqCst);
            // tighten=100 と tighten=1000 は同一の診断値 (iter=115 相当) を返す。
            // それ以外 (10000, 10, 1) は options.ipm.eps ごとに異なる値を返す
            // (dfl001 の 3 投目で iter が変化した挙動を模擬)。
            let probe = if options.ipm.eps == EPS_TIGHTEN_100 || options.ipm.eps == EPS_TIGHTEN_1000
            {
                115.0
            } else {
                options.ipm.eps
            };
            IpmOutcome {
                solution: vec![probe],
                dual_solution: vec![0.5],
                bound_duals: vec![0.0],
                objective: probe,
                iterations: 61,
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Stalled,
            }
        }

        #[test]
        fn two_consecutive_match_then_diverge_runs_full_ladder() {
            let prob = make_simple_eq_qp();
            // presolve 無効 + use_ruiz_scaling=true → attempts = [(true,100),
            // (false,100),(true,1000),(false,1000),(true,10000),(false,10000),
            // (true,10),(false,10),(true,1),(false,1)] の 10 attempt 構成。
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: true,
                ..Default::default()
            };
            opts.ipm.eps = USER_EPS;

            CALLS.store(0, Ordering::SeqCst);
            let _ = solve_ipm_with_runner(&prob, &opts, runner_two_match_then_diverge);
            let calls = CALLS.load(Ordering::SeqCst);
            assert_eq!(
                calls, 10,
                "同一 lane 2 連続一致は決定的 stall の証拠にならない (3 投目で \
                 bit が変わりうる) — tighten ladder 全 10 attempt を尽くすべき, got {calls}"
            );
        }
    }

    /// P1-2 sentinel: termination==Converged (scaled 空間では収束したが元空間 eps
    /// に届かない精度床) は、tighten を変えても bit 同一の outcome を返しうるが、
    /// それは決定的 stall ではない (定義上 inner eps が変われば結果も変わるはずの
    /// ケース) ため打ち切ってはいけない。
    mod converged_termination_does_not_break_early {
        use super::*;
        use crate::qp::ipm_solver::outcome::IpmTermination;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);

        fn runner_static_converged(
            _problem: &QpProblem,
            _presolve: &QpPresolveResult,
            _options: &SolverOptions,
            _user_eps: f64,
        ) -> IpmOutcome {
            CALLS.fetch_add(1, Ordering::SeqCst);
            IpmOutcome {
                solution: vec![0.25],
                dual_solution: vec![0.5],
                bound_duals: vec![0.0],
                objective: 0.25,
                iterations: 61,
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Converged,
            }
        }

        #[test]
        fn converged_termination_runs_full_ladder() {
            let prob = make_simple_eq_qp();
            let mut opts = SolverOptions {
                presolve: false,
                use_ruiz_scaling: true,
                ..Default::default()
            };
            opts.ipm.eps = 1e-6;

            CALLS.store(0, Ordering::SeqCst);
            let _ = solve_ipm_with_runner(&prob, &opts, runner_static_converged);
            let calls = CALLS.load(Ordering::SeqCst);
            assert_eq!(
                calls, 10,
                "termination=Converged (精度床) は bit 同一でも打ち切ってはいけない \
                 (tighten ladder 全 10 attempt を尽くすべき), got {calls}"
            );
        }
    }

    /// SENTINEL (2026-10-18 LISWET7 maros bench 退化の再発防止)。
    ///
    /// guard 対象: no-ruiz ladder への深い lane (base×100) の sneaking 挿入。
    /// 深い lane が 3 つ (base, base×10, base×100) 連続で bit 同一 stall に落ちると
    /// `CONSECUTIVE_IDENTICAL_ATTEMPTS_TO_BREAK` (=3) で lane death が発火し、後続の
    /// loose lane (base/10, 1) が同一 lane (use_ruiz=false) の残り attempt として
    /// skip される。LISWET7 は loose lane で初めて証明に至るため、skip が起こると
    /// PASS していた問題が STALLED に転落する (2026-10-18 maros bench 実測、
    /// reg_retries=14485 の暴走)。深い eps への救済は現状未実装であり、将来実装
    /// する場合も ladder への直接挿入ではなく独立した機構 (Converged 終端 gate
    /// 付き) として行う。
    ///
    /// 検証は production の `build_attempt_ladder` (base_tighten=100 は LISWET7 の
    /// user_eps=1e-6 相当の実形) で組み立てた実 ladder を mock runner に通し、
    /// runner 呼び出し列 (tighten 順序列) を exhaust に pin する。深い lane が
    /// 挿入された実測では呼び出し列が [100, 1000, 10000] で止まり、loose lane が
    /// 呼ばれず lane death に潰れる — 本 sentinel はこれを bit 列で検出して fail
    /// する。
    #[test]
    fn deep_lane_bit_identical_stall_does_not_skip_loose_lanes() {
        use std::cell::RefCell;
        thread_local! {
            static DEATH_CALLS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        }

        fn runner_deep_stall_then_loose_diverge(
            _: &QpProblem,
            _: &QpPresolveResult,
            options: &SolverOptions,
            user_eps: f64,
        ) -> IpmOutcome {
            // runner 呼び出し時点の内部 eps から実装が組んだ tighten を復元する
            // (run_attempt_ladder は eps_i = user_eps / tighten を設定する)。
            let tighten = (user_eps / options.ipm.eps).round() as usize;
            DEATH_CALLS.with(|c| c.borrow_mut().push(tighten));
            // 深い lane (tighten >= base=100) は iterations 込みで bit 同一 stall
            // (AttemptFingerprint が完全一致する)。loose lane (<100) は iterations
            // を tighten 依存にして bit を切り替え、lane death の run リセットに
            // 相当する脱出を模写する。どちらも証明はしない (Stalled のまま)。
            let identical_deep_stall = tighten >= 100;
            IpmOutcome {
                solution: vec![1.0],
                dual_solution: vec![],
                bound_duals: vec![],
                objective: 0.0,
                iterations: if identical_deep_stall { 7 } else { 7 + tighten },
                kkt_residual_rel: 1.0,
                primal_residual_rel: 1.0,
                bound_violation: 0.0,
                complementarity_residual_rel: 1.0,
                duality_gap_rel: 1.0,
                numerical_failure: false,
                infeasibility_status: None,
                infeasibility_proven: false,
                ray_certificate: None,
                is_locally_optimal: false,
                postsolve_krylov_ir_skipped: false,
                timing: None,
                termination: IpmTermination::Stalled,
            }
        }

        let prob = make_simple_eq_qp();
        let presolve = QpPresolveResult::no_reduction(&prob);
        let view = ProblemView::from_problem(&prob);
        let user_eps = 1e-6_f64;
        // attempts はテスト側の hand-roll ではなく production の build_attempt_ladder
        // で組み立てる (ladder 構成の変更もこの実行で検出できる)。no-ruiz 分岐は
        // user_eps に依存しない深さ (base 相対) のまま。
        let attempts = build_attempt_ladder(100.0, user_eps, true, false);
        DEATH_CALLS.with(|c| c.borrow_mut().clear());
        let mut opts = SolverOptions {
            use_ruiz_scaling: false,
            ..Default::default()
        };
        let mut best = None;
        let mut best_config = None;
        let mut iter_used = 0usize;
        run_attempt_ladder(
            &prob,
            &presolve,
            runner_deep_stall_then_loose_diverge,
            &mut opts,
            &view,
            user_eps,
            usize::MAX,
            None,
            &attempts,
            None,
            &mut best,
            &mut best_config,
            &mut iter_used,
            &mut None,
        );
        let calls = DEATH_CALLS.with(|c| c.borrow().clone());
        // exhaust assertion: runner 呼び出し列を bit 列で pin する。深い lane の
        // 挿入・attempt の skip・並び替え・lane death の早発 (閾値緩和) はいずれも
        // ここで fail する (2026-10-18 実測: 深い lane 挿入状態では呼び出し列が
        // [100, 1000, 10000] で止まり loose lane が欠落)。
        assert_eq!(
            calls,
            vec![100, 1000, 10, 1],
            "no-ruiz ladder は深い lane を挿入しない限り loose lane (tighten=10, 1) まで \
             走るべき (LISWET7 の実走列): calls={calls:?}"
        );
        // exhaust pin に加えて、LISWET7 の証明 lane (tighten=10, 1) 生存を正面の
        // 特徴として明示的に pin する。
        assert!(
            calls.contains(&10) && calls.contains(&1),
            "深い 3 lane の bit 同一 stall で loose lane (tighten=10, 1) が skip された \
             (LISWET7 は loose lane で証明する): calls={calls:?}"
        );
    }

    // ── eps 単調性: ladder inner target の入れ子と LP mint 単一受理 ──────────

    /// ruiz (2-lane) ladder の inner target (user_eps/tighten) を 10 の指数で
    /// 返す。user_eps も tighten も 10 のべき乗なので整数表現は厳密。
    fn inner_target_exponents(eps_exp: i32) -> Vec<i32> {
        let user_eps = 10_f64.powi(-eps_exp);
        build_attempt_ladder(dynamic_base_tighten(user_eps), user_eps, false, true)
            .into_iter()
            .map(|(_, t)| eps_exp + t.log10().round() as i32)
            .collect()
    }

    #[test]
    fn ladder_inner_targets_nested_across_user_eps_decades() {
        // eps 単調性: 緩い user_eps の探索域 (inner target 集合) は常に tighter な
        // ものを内包しなければならない。27e72910 では dynamic_base_tighten の base
        // cap で user_eps=1e-4 の ladder が 1e-6 より深い床を持たず、緩い eps ほど
        // 狭い探索域になる逆転が実測された (dfl001 @1e-4 Stalled)。
        // 対象領域は user_eps ≥ REF_EPS (1e-8)。REF_EPS より tight な eps では
        // base=1 に飽和し、旧 ladder 保存の base×100 項が床より深く掘る
        // (inner target が user_eps と共に滑る領域で、入れ子は定義されない)。
        for e in 3..=8 {
            let looser = inner_target_exponents(e);
            assert!(
                looser.iter().max().copied().unwrap_or(0) >= 10,
                "user_eps=1e-{e} の ladder の最深 inner target が 1e-10 \
                 (LADDER_DEEP_INNER_FLOOR) に未達: {looser:?}"
            );
            if e < 8 {
                let tighter = inner_target_exponents(e + 1);
                let tighter_e = e + 1;
                for t in &tighter {
                    assert!(
                        looser.contains(t),
                        "eps 単調性違反: inner target 1e-{t} は user_eps=1e-{tighter_e} \
                         の ladder に在るが、より緩い user_eps=1e-{e} の ladder に無い \
                         (looser={looser:?} tighter={tighter:?})",
                    );
                }
            }
        }
    }

    #[test]
    fn ladder_finite_for_degenerate_huge_eps() {
        // P2 レビュー指摘: `Tolerance::Custom` は有限正値なら任意の大きさを受け付け
        // (SolverOptions::validate は 1e300 を受理)、`user_eps / LADDER_DEEP_INNER_FLOOR`
        // が inf に溢れる。deep_limit が inf のまま 2-lane 分岐のループに入ると
        // `t` も inf に到達して `t <= deep_limit` が永远に真となり、ladder が無限に
        // 構成されハングする。修正形状 (deep_limit の is_finite 分岐) では表現不能な
        // 深さは旧 ladder 形状 (base×100) に留まる。修正 revert 時は本テストが
        // ハングし、nextest slow-timeout の kill により fail する。
        for eps_exp in [300, 307, 308] {
            let user_eps = 10_f64.powi(eps_exp);
            let base = dynamic_base_tighten(user_eps);
            let ladder = build_attempt_ladder(base, user_eps, false, true);
            assert!(
                !ladder.is_empty() && ladder.len() <= 64,
                "degenerate user_eps=1e{eps_exp} で ladder 長が非有界: len={}",
                ladder.len()
            );
            let mut deepest = 0_f64;
            for &(ruiz, t) in &ladder {
                assert!(
                    t.is_finite(),
                    "rung tighten が非有限 (ruiz={ruiz}, t={t}, user_eps=1e{eps_exp})"
                );
                assert!(
                    (user_eps / t).is_finite(),
                    "inner target が非有限 (t={t}, user_eps=1e{eps_exp}) — 深さ境界が \
                     表現不能領域で floor 派生深化している"
                );
                deepest = deepest.max(t);
            }
            assert!(
                (deepest - base * 100.0).abs() <= deepest * 1e-9,
                "表現不能領域の最深 tighten は旧形状 base×100 のはず \
                 (deepest={deepest}, base={base})"
            );
        }
    }

    #[test]
    fn ladder_preserves_old_rungs_and_loose_first_order() {
        // 修正は旧 ladder (27e72910: base..base×100 + base/10 (base>10) + 1 (base>1))
        // の superset でなければならない (rung の drop は既存の収束事例を壊す)。
        // 先頭 rung は base のまま (受理 break する成功経路のコストは据え置き)。
        for (e, base) in [(4, 1000.0), (5, 1000.0), (6, 100.0), (7, 10.0), (8, 1.0)] {
            let user_eps = 10_f64.powi(-e);
            assert_eq!(dynamic_base_tighten(user_eps), base);
            let ladder = build_attempt_ladder(base, user_eps, false, true);
            let mut old: Vec<f64> = vec![base, base * 10.0, base * 100.0];
            if base > 10.0 {
                old.push(base / 10.0);
            }
            if base > 1.0 {
                old.push(1.0);
            }
            for t in &old {
                assert!(
                    ladder.contains(&(true, *t)) && ladder.contains(&(false, *t)),
                    "旧 ladder の rung (true/false, {t}) が user_eps=1e-{e} で失われた: \
                     {ladder:?}"
                );
            }
            assert_eq!(
                ladder[..2],
                [(true, base), (false, base)],
                "ladder 先頭が旧と同一 rung (base) でない — 成功経路のコストが変わる: \
                 {ladder:?}"
            );
        }
    }

    thread_local! {
        static MINT_GATE_CALLS: std::cell::RefCell<Vec<usize>> = const {
            std::cell::RefCell::new(Vec::new())
        };
    }

    /// `lp_mint_may_accept` の配線テスト用 LP: min -x, x ≤ 1, x ∈ [0, 2]。
    /// 真解は x=1, y_prove=1 (証明残差すべて 0)。
    fn mint_gate_lp() -> (QpProblem, crate::problem::LpProblem) {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let qp = QpProblem::new(
            CscMatrix::new(1, 1),
            vec![-1.0],
            a.clone(),
            vec![1.0],
            vec![(0.0, 2.0)],
            vec![crate::problem::ConstraintType::Le],
        )
        .unwrap();
        let lp = crate::problem::LpProblem::new_general(
            vec![-1.0],
            a,
            vec![1.0],
            vec![crate::problem::ConstraintType::Le],
            vec![(0.0, 2.0)],
            None,
        )
        .unwrap();
        (qp, lp)
    }

    /// dual を 1+eta にずらした outcome (x=1, bound_duals=0)。eta=1e-3 は
    /// stationarity rel ≈ 2.5e-4 を作り、user_eps=1e-3 の native prove は通るが
    /// 固定 LP_CERT_TOL=1e-4 の最終 mint では reject される (ken-18 @1e-4 の
    /// 「native で証明 → mint で demote」パターンの合成版)。
    fn mint_gate_outcome(eta: f64) -> IpmOutcome {
        IpmOutcome {
            solution: vec![1.0],
            dual_solution: vec![1.0 + eta],
            bound_duals: vec![0.0, 0.0],
            objective: -1.0,
            iterations: 1,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 0.0,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    fn mint_gate_runner(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        MINT_GATE_CALLS.with(|c| {
            let n = c.borrow().len() + 1;
            c.borrow_mut().push(n);
        });
        mint_gate_outcome(1e-3)
    }

    fn run_mint_gate_ladder(lp_mint: Option<&crate::problem::LpProblem>) -> Vec<usize> {
        let (qp, _lp) = mint_gate_lp();
        let presolve = QpPresolveResult::no_reduction(&qp);
        let view = ProblemView::from_problem(&qp);
        let mut opts = SolverOptions::default();
        let attempts = [(true, 1000.0), (false, 1000.0), (true, 1e4), (false, 1e4)];
        MINT_GATE_CALLS.with(|c| c.borrow_mut().clear());
        let mut best = None;
        let mut progress = None;
        let mut iter_used = 0usize;
        run_attempt_ladder(
            &qp,
            &presolve,
            mint_gate_runner,
            &mut opts,
            &view,
            1e-3,
            usize::MAX,
            None,
            &attempts,
            lp_mint,
            &mut best,
            &mut progress,
            &mut iter_used,
            &mut None,
        );
        MINT_GATE_CALLS.with(|c| c.borrow().clone())
    }

    #[test]
    fn lp_mint_gate_continues_ladder_when_final_mint_would_demote() {
        // 合成 ken-18: native では user_eps=1e-3 を証明する rung でも、最終 mint
        // (固定 LP_CERT_TOL + payload 再構築) が demote するなら ladder は break
        // してはならない → 4 attempt すべて実行される。
        let (_qp, lp) = mint_gate_lp();
        let calls = run_mint_gate_ladder(Some(&lp));
        assert_eq!(
            calls,
            vec![1, 2, 3, 4],
            "mint が demote する rung で ladder が break した (受理 = 最終 mint と \
             単一 certificate の不変条件が壊れた)"
        );
    }

    #[test]
    fn lp_mint_gate_passes_clean_certificate_and_true_qp_unaffected() {
        // (a) 真の証明書 (residual 0) は mint ゲートも通り、ladder は先頭 rung で
        // break する (深掘り強要ではないことの pin)。
        let (qp, lp) = mint_gate_lp();
        let presolve = QpPresolveResult::no_reduction(&qp);
        let view = ProblemView::from_problem(&qp);
        let mut opts = SolverOptions::default();
        let attempts = [(true, 1000.0), (false, 1000.0)];
        MINT_GATE_CALLS.with(|c| c.borrow_mut().clear());
        let mut best = None;
        let mut progress = None;
        let mut iter_used = 0usize;
        let clean_runner = |_p: &QpProblem, _pr: &QpPresolveResult, _o: &SolverOptions, _e: f64| {
            MINT_GATE_CALLS.with(|c| c.borrow_mut().push(1));
            mint_gate_outcome(0.0)
        };
        run_attempt_ladder(
            &qp,
            &presolve,
            clean_runner,
            &mut opts,
            &view,
            1e-3,
            usize::MAX,
            None,
            &attempts,
            Some(&lp),
            &mut best,
            &mut progress,
            &mut iter_used,
            &mut None,
        );
        assert_eq!(
            MINT_GATE_CALLS.with(|c| c.borrow().len()),
            1,
            "最終 mint も通る証明書で break していない"
        );
        // (b) 真 QP 経路 (lp_mint=None) は従来受理のまま: native 証明で break。
        let calls = run_mint_gate_ladder(None);
        assert_eq!(
            calls.len(),
            1,
            "lp_mint=None (真 QP) の受理がかわった (native prove のみの旧受理を維持)"
        );
    }

    // ── P0 診断: 全 attempt の記録 (plan §3 検証) ────────────────────────────

    static DIAG_LADDER_CALLS: AtomicUsize = AtomicUsize::new(0);
    static DIAG_FALLBACK_CALLS: AtomicUsize = AtomicUsize::new(0);

    /// 1 回目は gap 不合格 (未証明)、2 回目以降は証明済み outcome。
    fn runner_diag_fail_then_proven(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        let call = DIAG_LADDER_CALLS.fetch_add(1, Ordering::SeqCst);
        IpmOutcome {
            solution: vec![0.0],
            dual_solution: vec![],
            bound_duals: vec![],
            objective: 0.0,
            iterations: 2,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: if call == 0 { 1e-3 } else { 0.0 },
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    /// 初回だけ良い objective の未証明解、以降は悪い objective (fallback 相当)。
    fn runner_diag_incumbent_then_worse(
        _problem: &QpProblem,
        _presolve: &QpPresolveResult,
        _options: &SolverOptions,
        _user_eps: f64,
    ) -> IpmOutcome {
        let call = DIAG_FALLBACK_CALLS.fetch_add(1, Ordering::SeqCst);
        IpmOutcome {
            solution: vec![if call == 0 { 0.0 } else { 10.0 }],
            dual_solution: vec![],
            bound_duals: vec![],
            objective: if call == 0 { 0.0 } else { 10.0 },
            iterations: 3,
            kkt_residual_rel: 0.0,
            primal_residual_rel: 0.0,
            bound_violation: 0.0,
            complementarity_residual_rel: 0.0,
            duality_gap_rel: 1e-3,
            numerical_failure: false,
            infeasibility_status: None,
            infeasibility_proven: false,
            ray_certificate: None,
            is_locally_optimal: false,
            postsolve_krylov_ir_skipped: false,
            timing: None,
            termination: IpmTermination::Converged,
        }
    }

    fn diag_gate_problem(presolve: bool, ruiz: bool) -> (QpProblem, SolverOptions) {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 1, 1).unwrap();
        let prob = QpProblem::new_all_le(
            q,
            vec![0.0],
            CscMatrix::new(0, 1),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let mut options = SolverOptions {
            presolve,
            use_ruiz_scaling: ruiz,
            ..SolverOptions::default()
        };
        options.ipm.eps = 1e-6;
        options.ipm.max_iter = MAX_ITER_PER_ATTEMPT * 4 + 2;
        (prob, options)
    }

    /// 未採用 attempt も診断件数に残る (best 選択での脱落なし): gap 不合格 →
    /// 証明済みの 2 attempt 列で、件数・published 直結・kind 分類を検証する。
    #[test]
    fn diagnostics_record_all_attempts_including_unpublished() {
        DIAG_LADDER_CALLS.store(0, Ordering::SeqCst);
        let (prob, options) = diag_gate_problem(false, false);
        let ((result, _), diag) = crate::qp::diagnostics::capture_diagnostics(|| {
            solve_ipm_with_runner(&prob, &options, runner_diag_fail_then_proven)
        });
        assert_eq!(result.status, crate::problem::SolveStatus::Optimal);
        assert!(
            diag.attempts.len() >= 2,
            "未採用の 1 回目 attempt が診断から脱落している: n={}",
            diag.attempts.len()
        );
        assert_eq!(
            diag.attempts.iter().filter(|a| a.published).count(),
            1,
            "published は採用 attempt のちょうど 1 件"
        );
        let pub_id = diag.published_attempt().expect("採用 attempt あり");
        assert_eq!(
            diag.attempts[diag.attempts.len() - 1].id,
            pub_id,
            "証明済み (最後) attempt が published で結ばれること"
        );
        assert_eq!(diag.attempts[0].id, 0, "attempt id は solve 内で 0 始まり");
        assert!(diag
            .attempts
            .iter()
            .all(|a| a.kind == crate::qp::diagnostics::AttemptKind::Ladder));
        assert!(diag
            .attempts
            .iter()
            .all(|a| a.termination == Some(IpmTermination::Converged)));
        // 時間 bucket 合計は count を一切含まない (集計バグの sentinel は
        // diagnostics.rs の counts_never_enter_time_sums で正面から検証)。
        let _ = diag.total_counts();
    }

    /// no-presolve fallback attempt も診断に残り、kind で区別できる。
    #[test]
    fn diagnostics_record_fallback_attempt_classified() {
        DIAG_FALLBACK_CALLS.store(0, Ordering::SeqCst);
        let (prob, options) = diag_gate_problem(true, true);
        let ((result, _), diag) = crate::qp::diagnostics::capture_diagnostics(|| {
            solve_ipm_with_runner(&prob, &options, runner_diag_incumbent_then_worse)
        });
        assert_eq!(result.objective, 0.0, "incumbent (良い側) が採用されたこと");
        assert!(
            diag.attempts
                .iter()
                .any(|a| a.kind == crate::qp::diagnostics::AttemptKind::NoPresolveFallback),
            "no-presolve fallback が診断件数から見て取れない: kinds={:?}",
            diag.attempts.iter().map(|a| a.kind).collect::<Vec<_>>()
        );
        assert_eq!(
            diag.published_attempt(),
            Some(diag.attempts[0].id),
            "incumbent (最初の試行) が published として結ばれること"
        );
    }

    /// best が 1 つも成立しない solve でも、実行された attempt 診断は失われない
    /// (未証明 infeasibility 全滅経路)。
    #[test]
    fn diagnostics_survive_when_nothing_published() {
        let (prob, options) = unproven_gate_problem_and_opts();
        let ((result, _), diag) = crate::qp::diagnostics::capture_diagnostics(|| {
            solve_ipm_with_runner(&prob, &options, runner_always_unproven_infeasible)
        });
        assert_eq!(result.status, crate::problem::SolveStatus::NumericalError);
        assert!(
            !diag.attempts.is_empty(),
            "採用 attempt なしの solve でも実行 attempt は残る"
        );
        assert!(diag.attempts.iter().all(|a| a.infeasibility_claim));
        // 採用 candidate があっても published は高々 1 件 (二重 published なし)。
        assert!(diag.attempts.iter().filter(|a| a.published).count() <= 1);
    }
}
