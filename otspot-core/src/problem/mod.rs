//! LP問題定義モジュール
//!
//! 線形計画問題（LP）の構造定義・制約種別・ソルバー結果の表現を提供する。
//! 問題は標準形 `min c^T x  s.t.  Ax {<=,>=,=} b,  x in [lb, ub]` で定義される。

pub mod certificate;
use certificate::{BoundGapCertificate, OptimalCertificate};

use crate::options::WarmStartBasis;
use otspot_num::sparse::CscMatrix;
use otspot_num::SolverError;
use std::fmt;
use std::sync::Arc;

/// Returns `true` if `(lb, ub)` is a *well-formed* bound pair.
///
/// Valid means: neither endpoint is NaN, `lb < +∞`, and `ub > -∞`.
/// Note this deliberately does **not** require `lb <= ub`: a finite `lb > ub`
/// (or `lb > ub` with a legal infinite side) is a well-formed but trivially
/// infeasible box, which the solver must accept and report as `Infeasible`
/// rather than reject at construction. The `lb < +∞` / `ub > -∞` conditions
/// still reject the degenerate empty intervals `(+∞, +∞)` and `(-∞, -∞)`,
/// where a placeholder infinity is used as an actual bound value.
pub(crate) fn is_valid_bound_pair(lb: f64, ub: f64) -> bool {
    !lb.is_nan() && !ub.is_nan() && lb < f64::INFINITY && ub > f64::NEG_INFINITY
}

/// Returns the index of the first variable whose box is empty (`lb > ub + ZERO_TOL`),
/// or `None` if every box is consistent.
///
/// A well-formed `lb > ub` box is trivially infeasible. This is the single,
/// presolve-independent bound-consistency check placed at each solve entry so
/// that INFEASIBLE detection never depends on presolve running or on a
/// downstream kernel (e.g. the QP IPM initial point, which assumes `lb <= ub`)
/// behaving on an empty box. The tolerance matches the presolve steps that use
/// `lb > ub + ZERO_TOL`, so a box with `lb == ub` within `ZERO_TOL` is treated
/// as a fixed variable, not as infeasible.
pub(crate) fn first_infeasible_bound(bounds: &[(f64, f64)]) -> Option<usize> {
    bounds
        .iter()
        .position(|&(lb, ub)| lb > ub + crate::tolerances::ZERO_TOL)
}

/// LP問題における制約条件の種別
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConstraintType {
    /// 以下（<=）
    Le,
    /// 以上（>=）
    Ge,
    /// 等式（==）
    Eq,
}

/// Route taken by a solve call (populated per-result, race-free).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SolveRoute {
    /// Route not yet set (default for uninitialized results).
    #[default]
    Unknown,
    /// Called directly via `crate::lp::solve_lp_with`.
    LpDirect,
    /// LP forwarded from `solve_qp_with(Q=0)`.
    LpForwardedFromQp,
    /// QP solved via IPM (Q≠0).
    QpIpm,
    /// Convex QCQP solved via the conic (SOCP) bridge.
    ConicQcqpConvex,
    /// Nonconvex QCQP solved via spatial (McCormick) branch-and-bound.
    ConicQcqpNonconvex,
}

/// Per-solve routing and warm-start statistics (race-free, per-result).
///
/// Replaces process-global `AtomicU64` counters so parallel tests observe
/// independent stats without reset/race issues.
#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct SolveStats {
    /// Route taken for this solve.
    pub route: SolveRoute,
    /// Whether the solver stopped because the deadline (timeout_secs / deadline)
    /// was reached or the cancel flag fired.
    ///
    /// `true` iff `result.status == SolveStatus::Timeout` AND the stop condition
    /// was actually external (deadline expired / cancelled) — an internal stall
    /// bail never sets this. Deterministic sentinel for deadline-enforcement
    /// tests: assert this field instead of measuring wall time.
    pub deadline_triggered: bool,
    /// Whether the postsolve saddle-point Krylov IR was skipped because the solution
    /// already met the user tolerance (`kkt_already_pass`). Deterministic sentinel for
    /// the gate: removing the gate (always refine) flips this to `false`.
    pub postsolve_krylov_ir_skipped: bool,
    /// For LP solves via the QP dispatch (`LpForwardedFromQp`): `true` if the
    /// returned result came from the IPM, `false` if from simplex. Lets callers
    /// (e.g. benchmarks) label the actual route instead of a static size guess.
    pub lp_ipm_path: bool,
    /// LP simplex used the bounded-variable Eq+finite-UB Phase I path.
    ///
    /// This is a load-bearing route sentinel for large Netlib LPs whose upper
    /// bounds must stay as variable bounds instead of expanded UB rows.
    pub bounded_eq_ub_path: bool,
    /// 返された `Unbounded` status が IPM 検出器の受理点 (`ippmm::iter`) での
    /// 降下方向 dx に対する独立検証 `verify_unbounded_ray` を通過したときのみ
    /// `true`。`check_infeasible_or_unbounded` の Newton 方向ヒューリスティック
    /// だけで済んだ未証明判定は立たない。
    ///
    /// 主張しているのは **ray 証書** (目的関数の非有界性) であり、実行可能性の
    /// 主張ではない点に注意: 「非有界」は実行可能集合の空性の否定ですらない
    /// (`infeasible_farkas_certified` の doc 参照)。確定 status は単一なので
    /// 両フラグが同時に `true` になることはない。`Unbounded` 以外の status では
    /// 常に `false` (`NonConvex` は慣性修正による構造的主張であり ray/Farkas
    /// 系ではないため、どちらのフラグも立たない)。
    ///
    /// Load-bearing correctness sentinel (QFORPLAN false-Unbounded, 2026-11):
    /// `finalize_outcome` refuses to report an unverified structural status and
    /// falls back to the finite best iterate / an honest `Stalled` instead.
    /// Removing the verification gate flips `false` conclusions back to
    /// unverified hard verdicts, which the gate exists to prevent.
    pub unbounded_ray_certified: bool,
    /// LP 入口の独立連結成分分割が実際に求解した成分数。0 は分割不发火
    /// (単一成分、warm start / 初期 basis / presolve=false ガード発動、
    /// support 空行あり)。2 以上は LP を k 成分に分解して結合したことを
    /// 意味する (`lp_split` の結合規則表参照)。発火観測用の診断 field で、
    /// 求解意味・数値結果には影響しない。
    pub lp_split_components: usize,
    /// 返された `Infeasible` status が IPM 検出器の受理点 (`ippmm::iter`) での
    /// 双対方向 dy に対する独立検証 `verify_infeasible_farkas` (Farkas 代替定理
    /// = 実行可能集合が空であることの証書) を通過したときのみ `true`。
    /// 検出器ヒューリスティックだけの未証明判定は立たない。
    ///
    /// 主張しているのは **Farkas 証書** (実行不可能性) であり、目的関数の非有界性
    /// (`unbounded_ray_certified` の主張) とは無関係。両者は混同すると
    /// 「Unbounded なのに infeasibility が証明された」に見える誤読を生むため
    /// 分離されている (PR #71 review 指摘)。`Infeasible` 以外の status では常に
    /// `false`。
    ///
    /// Load-bearing correctness sentinel (QFORPLAN 誤判定修正、2026-11):
    /// `finalize_outcome` は検証を通っていない `Infeasible` を確定応答として
    /// 返さない (検証ゲートを外すと偽 Infeasible 確定が復活する)。
    pub infeasible_farkas_certified: bool,
}

/// ソルバーの求解結果ステータス
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum SolveStatus {
    /// 最適解が求まった
    Optimal,
    /// 局所的最適解（非凸QP: 慣性修正付きIPMが収束したKKT点）
    ///
    /// Q行列が不定（indefinite）の場合、大域的最適性は保証されないが、
    /// KKT条件を満たす局所最適解またはサドル点が返される。
    /// 慣性修正（Gershgorin 評価から導出した δI 加算）により IPM を収束させた。
    LocallyOptimal,
    /// 問題が実行不可能（infeasible）
    Infeasible,
    /// 問題が非有界（unbounded）
    Unbounded,
    /// 反復回数上限に到達した（要求精度 eps 未達、解品質の主張なし）。
    ///
    /// `solution` フィールドは best-so-far の診断用 iterate であり、有効解ではない。
    MaxIterations,
    /// 検証済みの解 (要求精度 eps を満たす feasible な点) だが、最適性証明なし。
    ///
    /// QP/IPM: 全 KKT 残差が user_eps を満たすが `prove_optimal` の証明書
    /// (dual_sign / duality_gap 含む) が完成しなかった。MIP/B&B: 整数実行可能な
    /// incumbent があるが gap 証明が未達。「解として使えるが Optimal を名乗れない」
    /// 状態のみがこの status を持つ。非収束 iterate は [`SolveStatus::Stalled`] /
    /// [`SolveStatus::MaxIterations`] であり、この status を名乗らない。
    ///
    /// LP: 公開経路 (`lp::solve_lp_with` / `solve_lp_forwarded_from_qp`) では
    /// `guard_lp_incumbent_claim` が元問題の primal 実行可能性を検証し、通らない
    /// 反復点は [`SolveStatus::Stalled`] へ降格する。simplex 内部が組み立てる
    /// 中間結果 (MIP の node LP 等) はこのゲートを通らないため、status を信用せず
    /// 呼び出し側で点を検証すること。
    SuboptimalSolution,
    /// ソルバーが時限・反復予算の枯渇によらず前進不能になり、要求精度 eps 未達の
    /// まま内部打ち切りした（解品質の主張なし）。
    ///
    /// IPM では α-stall / 残差停滞 / 方向発散からの best-so-far 復帰 / スケーリング
    /// 起因の精度床がここに入る。`solution` フィールドは best-so-far の診断用
    /// iterate であり、有効解ではない。
    Stalled,
    /// 実行可能性のみ検証済みの点 (目的値は有効な上界)。最適性・KKT 品質の主張なし。
    ///
    /// 非凸 B&B (`solve_qp_global`) が、品質ゲート (Optimal/LocallyOptimal/
    /// SuboptimalSolution) を通っていない incumbent — feasibility の点検証のみ
    /// 通過した診断 iterate 由来 — を返すときの status。eps 検証済み KKT 点である
    /// [`SolveStatus::SuboptimalSolution`] とも、有効解を持たない
    /// [`SolveStatus::Stalled`] とも区別される。
    FeasiblePoint,
    /// タイムアウト（timeout_secs を超過した）
    Timeout,
    /// 数値エラー（LDL分解失敗等、問題が数値的に解けない）
    NumericalError,
    /// OS のリソース (スレッド、メモリ等) を確保できず、solve を実行できなかった。
    ///
    /// `NumericalError` が「計算アルゴリズムの過程で生じた数値的な破綻」を指すのに対し、
    /// 本 variant は実行環境側の制限による起動失敗を明確に区別する。
    ResourceExhausted,
    /// Q行列が不定（非凸QP）。IPMはQ正半定値を前提とする。
    NonConvex(String),
    /// 非凸 QP の局所最適解 (= `solve_qp_global` 経由で incumbent あり、ε-global 証明なし)。
    ///
    /// BB driver が deadline / max_nodes / max_depth で打ち切られ、incumbent ある状態。
    ///
    /// 検証は一次条件 (KKT) のみで、二次の局所最適性証明 (reduced Hessian の
    /// 半正定値性) は含まない。indefinite Q では停留点である鞍点も一次条件を満たす
    /// ため、この status は「KKT 点であり大域証明は無い」ことまでを主張する。
    /// `LocallyOptimal` (= IPM inertia 補正後の単発解) と区別して、caller が「探索打切」
    /// vs「単発 KKT 収束」を識別できる。`Optimal` には**含めない** (= global proof なし)。
    NonconvexLocal,
    /// 非凸 QP の大域 ε-最適解 (= `solve_qp_global` で gap_tol まで証明済み + Q が indefinite)。
    ///
    /// `Optimal` は「Q が PSD で IPM/BB が global 達成」専用に維持し、indefinite Q の場合は
    /// 本 variant で明示分離する (caller が「global 証明済」かを fact で判別)。
    NonconvexGlobal,
    /// Problem type not supported by this solver.
    ///
    /// Returned when the caller passes a problem that cannot be handled, e.g.
    /// a QCQP (quadratic constraints present) submitted to the QP/LP entry.
    NotSupported(String),
}

impl SolveStatus {
    /// Map a hierarchical [`otspot_num::StopReason`] to the canonical
    /// caller-facing [`SolveStatus`] (issue 125).
    ///
    /// - `Cancelled` / `DeadlineExceeded` -> [`SolveStatus::Timeout`]
    /// - `MemoryBudgetExceeded` / `WorkerBudgetExceeded` -> [`SolveStatus::ResourceExhausted`]
    /// - `WorkBudgetExceeded` -> [`SolveStatus::MaxIterations`]
    /// - `NumericalError` -> [`SolveStatus::NumericalError`]
    #[cfg(test)]
    pub(crate) fn from_stop_reason(reason: otspot_num::StopReason) -> Self {
        match reason {
            otspot_num::StopReason::Cancelled | otspot_num::StopReason::DeadlineExceeded => {
                Self::Timeout
            }
            otspot_num::StopReason::MemoryBudgetExceeded
            | otspot_num::StopReason::WorkerBudgetExceeded => Self::ResourceExhausted,
            otspot_num::StopReason::WorkBudgetExceeded => Self::MaxIterations,
            otspot_num::StopReason::NumericalError => Self::NumericalError,
            _ => Self::NumericalError,
        }
    }
}

impl fmt::Display for SolveStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolveStatus::Optimal => write!(f, "Optimal"),
            SolveStatus::LocallyOptimal => write!(f, "LocallyOptimal"),
            SolveStatus::Infeasible => write!(f, "Infeasible"),
            SolveStatus::Unbounded => write!(f, "Unbounded"),
            SolveStatus::MaxIterations => write!(f, "MaxIterations"),
            SolveStatus::SuboptimalSolution => write!(f, "SuboptimalSolution"),
            SolveStatus::Stalled => write!(f, "Stalled"),
            SolveStatus::FeasiblePoint => write!(f, "FeasiblePoint"),
            SolveStatus::Timeout => write!(f, "Timeout"),
            SolveStatus::NumericalError => write!(f, "NumericalError"),
            SolveStatus::ResourceExhausted => write!(f, "ResourceExhausted"),
            SolveStatus::NonConvex(msg) => write!(f, "NonConvex({})", msg),
            SolveStatus::NonconvexLocal => write!(f, "NonconvexLocal"),
            SolveStatus::NonconvexGlobal => write!(f, "NonconvexGlobal"),
            SolveStatus::NotSupported(msg) => write!(f, "NotSupported({})", msg),
        }
    }
}

/// LP/QP共通求解結果型
///
/// LP求解（Simplex等）と QP求解（AS/IPM/Concurrent）の両方で使用できる統一結果型。
/// LP固有フィールド（`reduced_costs`, `slack`, `warm_start_basis`）は QP求解時は空/None。
/// QP固有フィールド（`bound_duals`, `iterations`）は LP求解時は空/0。
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SolverResult {
    /// 求解ステータス
    pub status: SolveStatus,
    /// 最適目的関数値（最適解が存在する場合）
    pub objective: f64,
    /// 解ベクトル（最適解が存在する場合）
    pub solution: Vec<f64>,
    /// 双対変数ベクトル（各制約の影価格、最適解が存在する場合）
    pub dual_solution: Vec<f64>,
    // --- LP固有フィールド ---
    /// 被縮小費用ベクトル（各決定変数に対して、最適解が存在する場合）
    pub reduced_costs: Vec<f64>,
    /// スラック変数ベクトル（各制約のスラック b_i - a_i^T x、最適解が存在する場合）
    pub slack: Vec<f64>,
    /// warm-start用の基底情報（Optimal時のみ Some）
    pub warm_start_basis: Option<WarmStartBasis>,
    // --- QP固有フィールド ---
    /// Bound dual values (shadow prices for variable bounds).
    ///
    /// Maps to original variable indices via col_map.
    /// Empty if no bound constraints are active.
    ///
    /// - 除去変数 (presolveで固定された変数) の bound_dual = 0.0 (近似)
    /// - presolve tightening で追加された境界の dual は報告しない（元問題基準）
    /// - 配列順: `[lb_dual(j0), ..., lb_dual(j_{n_lb-1}), ub_dual(j0), ..., ub_dual(j_{n_ub-1})]`
    pub bound_duals: Vec<f64>,
    /// 反復回数（WSR実績回数）
    pub iterations: usize,
    /// IPPMM が最終的に返す iterate の診断値
    /// `(primal residual infinity norm, dual residual infinity norm, mu)`。
    /// 発散や反復上限などで best-so-far iterate を採用した場合は、その iterate
    /// に対応する値を保持する。Ruiz scaling 経路では scaled 空間の値であり、
    /// postsolve も座標変換せずそのまま伝播する。IPPMM で残差を計測していない
    /// 経路では `None`。
    pub final_residuals: Option<(f64, f64, f64)>,
    /// 相対双対ギャップ (|p_obj - d_obj| / max(|p|,|d|,1))。
    /// IPPMM 内部の best-so-far に紐づく診断値。
    /// None = 未計測（LP simplex 等 gap を持たない経路）。
    pub duality_gap_rel: Option<f64>,
    /// 各 phase の所要時間 (LP simplex 経路のみ、None なら未計測)。
    /// 「どこに時間が掛かっているか」事実観測用 (CLAUDE.md「順調に収束に向けて探索」)。
    pub timing_breakdown: Option<TimingBreakdown>,
    /// Postsolve が最終的に採用した y_orig の dfeas violation (bound-aware sup ノルム).
    /// LP simplex + presolve 経路のみ Some。caller (solve_with) が値が `PIVOT_TOL` を
    /// 超えるとき presolve=off で再解する fallback gate に使う (greenbea-class 問題対策)。
    pub postsolve_dfeas: Option<f64>,
    /// Per-solve routing and warm-start statistics (race-free).
    pub stats: SolveStats,
    /// Branch-and-bound gap certificate.
    ///
    /// Present iff the solver completed a B&B search with a fully authenticated gap
    /// (no `proof_uncertain` region, `within_gap` satisfied). `None` for direct LP/QP solves.
    pub bound_gap_cert: Option<BoundGapCertificate>,
    /// KKT optimality certificate — minted by `prove_optimal` on the B&B incumbent.
    ///
    /// Set when `finalize_proven` verifies all KKT conditions on the returned point.
    /// `None` for demoted (LocallyOptimal/NonconvexLocal) or non-B&B results.
    pub opt_cert: Option<OptimalCertificate>,
    /// 検証済み Unbounded の ray 証書ペイロード (回収方向 + 実行可能基点)。
    ///
    /// 生成経路は 2 つ:
    ///
    /// - QP/IPM: `status == Unbounded` かつ `stats.unbounded_ray_certified
    ///   == true` かつ ray 基点が原始実行可能性検査 (`base_point_primal_feasible`、
    ///   componentwise 後方誤差境界) を通過したときのみ — IPM 受理点の eps-free
    ///   独立検証器 (`verify_unbounded_ray`) を通過し、かつ検証座標が
    ///   元問題空間と一致する (presolve 縮約・presolve 側 Ruiz が掛かると内部座標
    ///   が元空間と異なり、回収方向の写像は置換変換を跨ぐため非自明 → ペイロード
    ///   は破棄される) 場合に限定される。
    /// - LP simplex (`solve_lp*` / B&B 緩和): Phase II ray ゲート
    ///   (`simplex::dual_common::lp_unbounded_ray_witness`) を通過した基底から
    ///   回収方向を元問題空間へ写像し、IPM と同じ独立検証器へ `Q = 0` で通して
    ///   回収・降下・基点実行可能性のすべてを確認できたときのみ
    ///   (`simplex::unbounded_ray::lp_ray_payload` の doc 参照)。presolve 縮約
    ///   経由の Unbounded は縮約空間座標を露出させないため破棄 (IPM と同じ扱い)。
    ///
    /// 未証明判定・Stalled / Infeasible / Optimal 等はすべて None。
    ///
    /// 検証済み Infeasible の Farkas 証書は現状あえて公開しない: 検証器の dy は
    /// 拡張系 (元行 + 境界行) のソルバ内部行レイアウト・符号慣例で定義され、
    /// 消費者が独立再計算するにはそのレイアウト自体が公開 API である必要がある
    /// (ray 側の dx / 基点は長さ num_vars の元空間ベクトルでレイアウト非依存)。
    /// レイアウト安定化の API 設計なしに dy を渡すことは誤検証を招くため、
    /// ペイロードは ray に限定する。
    pub ray_certificate: Option<RayCertificate>,
}

/// 検証済み Unbounded の独立再計算可能ペイロード ([`SolverResult::ray_certificate`])。
///
/// IPM 受理点の独立検証器 (`verify_unbounded_ray`) が **eps-free な
/// componentwise 後方誤差境界**で成立を確認した量の組。検証は拡張系
/// `{A_ext·x + s = b_ext, s ≥ 0}` (境界行をスラック付き行へ展開した系) に対し
/// 行われており、対角スケーリング (Ruiz) は拡張系の行後方誤差のゼロパターンを
/// 保存するため、元空間座標へ写像した下記量も元問題に対して同じ意味で成立する:
///
/// - 退行実行可能性: 全等式行で `A_eq·dx ≈ 0`、全不等式行で `A_ineq·dx ≤ ≈0`、
///   境界について `dx_j ≈ 0` (固定)、`dx_j ≤ ≈0` (上側)、`dx_j ≥ ≈0` (下側)。
///   よって基点からray `x(t) = base + t·dx` は全 t ≥ 0 で実行可能域に留まる。
/// - 目的減少: 凸 QP では `Q·dx ≈ 0` (平坦性) かつ `cᵀdx < 0` が検証され、
///   `φ(x(t)) = ½xᵀQx + cᵀx` は t → ∞ で −∞ へ発散する。
///
/// 消費者はソルバを信用せず `direction` / `base_point` だけの純粋な線形代数で
/// 再検証できる (sentinel: `tests/qp_ray_certificate_payload.rs`)。
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct RayCertificate {
    /// 回収方向 dx (長さ = 決定変数数、元空間)。‖dx‖∞ ≥ 検証器の最小方向ノルム。
    pub direction: Vec<f64>,
    /// ray の基点 x₀ (長さ = 決定変数数、元空間)。検証時点の iterate であり、
    /// 受理ゲート (`base_point_primal_feasible`) により元制約・境界の違反が
    /// componentwise 後方誤差境界 `DETECT_REL_EPS·(‖a_i‖∞·‖x₀‖₁ + |b_i|)`
    /// 以内であることが検査済み (不等式行は violation 側のみ、等式行は両側)。
    /// 等式残差は `A_eq·dx ≈ 0` により ray 上不変、不等式・境界は退行条件
    /// (`A_ineq·dx ≤ ≈0` 等) で悪化しないため、この基点から ray 全体の実行
    /// 可能性が従う。目的関数の減少は基点 x₀ から保証される。
    pub base_point: Vec<f64>,
}

/// 各 phase 所要時間 (μs精度)。LP simplex と QP IPM の両経路で共用。
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TimingBreakdown {
    // ── LP simplex 経路 ───────────────────────────────────────────────────────
    /// Presolve 全体 (run_presolve)。QP IPM 経路でも計上 (run_attempt_ladder の
    /// presolve 窓 wall。以前は QP で未設定だった)。
    pub presolve_us: u64,
    /// 縮約後 simplex 本体 (solve_without_presolve)。QP IPM 経路では
    /// 全 attempt wall 合計 − 全 attempt postsolve 合計 (未採用・延長・
    /// fallback の attempt も含む求解本体。postsolve は全 attempt 分が
    /// この窓から除外される)。
    /// QP IPM 経路では下の公開 `postsolve_us` も全 attempt を含むため、
    /// `solve_us + postsolve_us` は attempt wall の合計に対応する。
    pub solve_us: u64,
    /// Postsolve 総計 — LP 経路: run_postsolve 全体の総計。QP IPM 経路:
    /// 全 attempt の postsolve 合計 (棄却・延長・fallback 含む。下記 5 field の合計)。
    pub postsolve_us: u64,

    // ── QP IPM 経路: IPM 反復内部 ────────────────────────────────────────────
    /// KKT 行列 LDL 数値因子化の累計 (全 iteration 合計)
    pub ipm_factorize_us: u64,
    /// KKT solve (predictor/corrector/Gondzio) の累計
    pub ipm_solve_us: u64,
    /// LDL regularization retry の累計回数 (健全性プローブ失敗含む)
    pub ipm_reg_retries: u32,
    /// MINRES (iterative) backend が 1 回以上使われたか
    pub ipm_used_iterative: bool,

    // ── QP IPM 経路: 全 attempt の postsolve 段階別 ────────────────────────────
    /// postsolve_qp_with_dual_recovery (reduced → orig 空間写像)
    pub postsolve_map_us: u64,
    /// refine_postsolve_dual_lsq (元空間 y LSQ refine)
    pub postsolve_lsq_us: u64,
    /// refine_postsolve_recovery (Stage 0: SingletonRow 後退代入)
    pub postsolve_recovery_us: u64,
    /// refine_post_processing (Stage 1+2: primal projection / y-z refit)
    pub postsolve_refine_us: u64,
    /// refine_krylov_and_projection (saddle-point Krylov IR)
    pub postsolve_krylov_ir_us: u64,
}

impl Default for SolverResult {
    fn default() -> Self {
        SolverResult {
            status: SolveStatus::NumericalError,
            objective: 0.0,
            solution: vec![],
            dual_solution: vec![],
            reduced_costs: vec![],
            slack: vec![],
            warm_start_basis: None,
            bound_duals: vec![],
            iterations: 0,
            final_residuals: None,
            duality_gap_rel: None,
            timing_breakdown: None,
            postsolve_dfeas: None,
            stats: SolveStats::default(),
            bound_gap_cert: None,
            opt_cert: None,
            ray_certificate: None,
        }
    }
}

impl SolverResult {
    /// Creates a bare-minimum Timeout result (no solution, objective = ∞).
    pub(crate) fn timeout() -> Self {
        Self {
            status: SolveStatus::Timeout,
            objective: f64::INFINITY,
            ..Self::default()
        }
    }

    /// Whether this result is safe to adopt as a B&B incumbent (MILP/MIQP
    /// `mip::MipState::consider`, nonconvex-QP `qp::global::SearchState`):
    /// `objective` and every `solution` component must be finite.
    ///
    /// Mirrors `qcqp_route::is_clean_convex_outcome`'s `Optimal` invariant
    /// (`objective.is_finite() && x.iter().all(finite)`). A result whose
    /// `status` claims a feasible/optimal outcome but fails this check is
    /// corrupt (e.g. a `+inf` objective sentinel that slipped through some
    /// upstream status-only trust boundary) and must never be reported as a
    /// genuine solution — see `within_gap`'s `is_finite()` guard, which this
    /// complements by stopping the poison at the point of *adoption* rather
    /// than only at the point of *gap-proving*.
    pub(crate) fn is_finite_candidate(&self) -> bool {
        self.objective.is_finite() && self.solution.iter().all(|v| v.is_finite())
    }
}

impl fmt::Display for SolverResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Status: {}, Objective: {}", self.status, self.objective)
    }
}

/// 線形計画問題: min c^T x + obj_offset  s.t.  Ax {op} b,  x in [lb, ub]
///
/// 目的関数・制約行列・右辺ベクトル・変数上下限をまとめて保持する。
/// 制約種別（`<=`, `>=`, `=`）と変数ごとの上下限を個別に指定できる。
///
/// `obj_offset` は MPS/QPS の N 行 RHS (objective constant) に対応する。
/// `LpProblem::new` / `new_general` では 0.0 に初期化される。
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LpProblem {
    /// 目的関数係数ベクトル（長さ: `num_vars`）
    pub c: Vec<f64>,
    /// 制約行列（CSC形式、サイズ: `num_constraints` x `num_vars`）
    pub a: Arc<CscMatrix>,
    /// 制約右辺ベクトル（長さ: `num_constraints`）
    pub b: Vec<f64>,
    /// 決定変数の数
    pub num_vars: usize,
    /// 制約式の数
    pub num_constraints: usize,
    /// 各制約の種別（長さ: `num_constraints`）
    pub constraint_types: Vec<ConstraintType>,
    /// 各変数の上下限 `(lower, upper)`（長さ: `num_vars`）
    pub bounds: Vec<(f64, f64)>,
    /// 問題名（オプション）
    pub name: Option<String>,
    /// 目的定数項 (MPS N-row RHS); 最適値 = c^T x* + obj_offset
    pub obj_offset: f64,
}

impl LpProblem {
    /// 新しいLP問題を検証付きで生成する（後方互換版）
    ///
    /// 標準形 `min c^T x  s.t.  Ax <= b,  x >= 0` を作成する。
    /// 全制約を `<=`、全変数の下限を 0・上限を `+∞` とする。
    ///
    /// # 引数
    /// * `c` - 目的関数係数ベクトル
    /// * `a` - 制約行列（CSC形式）
    /// * `b` - 制約右辺ベクトル
    ///
    /// # 戻り値
    /// * `Ok(LpProblem)` - 次元が有効な場合
    /// * `Err(String)` - 次元不一致などの検証エラー時
    pub fn new(c: Vec<f64>, a: CscMatrix, b: Vec<f64>) -> Result<Self, SolverError> {
        let num_vars = c.len();
        let num_constraints = b.len();

        // Set defaults for backward compatibility
        let constraint_types = vec![ConstraintType::Le; num_constraints];
        let bounds = vec![(0.0, f64::INFINITY); num_vars];
        let name = None;

        Self::new_general(c, a, b, constraint_types, bounds, name)
    }

    /// 制約種別と変数上下限を完全指定して新しいLP問題を生成する
    ///
    /// # 引数
    /// * `c` - 目的関数係数ベクトル
    /// * `a` - 制約行列（CSC形式）
    /// * `b` - 制約右辺ベクトル
    /// * `constraint_types` - 各制約の種別（`Le` / `Ge` / `Eq`）
    /// * `bounds` - 各変数の上下限 `(lower, upper)`
    /// * `name` - 問題名（オプション）
    ///
    /// # 戻り値
    /// * `Ok(LpProblem)` - 次元が有効な場合
    /// * `Err(String)` - 次元不一致などの検証エラー時
    pub fn new_general(
        c: Vec<f64>,
        a: CscMatrix,
        b: Vec<f64>,
        constraint_types: Vec<ConstraintType>,
        bounds: Vec<(f64, f64)>,
        name: Option<String>,
    ) -> Result<Self, SolverError> {
        // Validate dimensions
        if c.len() != a.ncols() {
            return Err(SolverError::DimensionMismatch {
                field: "c",
                expected: a.ncols(),
                got: c.len(),
            });
        }
        if b.len() != a.nrows() {
            return Err(SolverError::DimensionMismatch {
                field: "b",
                expected: a.nrows(),
                got: b.len(),
            });
        }
        if constraint_types.len() != b.len() {
            return Err(SolverError::DimensionMismatch {
                field: "constraint_types",
                expected: b.len(),
                got: constraint_types.len(),
            });
        }
        if bounds.len() != c.len() {
            return Err(SolverError::DimensionMismatch {
                field: "bounds",
                expected: c.len(),
                got: bounds.len(),
            });
        }
        for (i, &v) in c.iter().enumerate() {
            if !v.is_finite() {
                return Err(SolverError::NonFiniteCoefficient {
                    field: "c",
                    index: i,
                });
            }
        }
        for (i, &v) in b.iter().enumerate() {
            if !v.is_finite() {
                return Err(SolverError::NonFiniteCoefficient {
                    field: "b",
                    index: i,
                });
            }
        }
        for (i, &v) in a.values().iter().enumerate() {
            if !v.is_finite() {
                return Err(SolverError::NonFiniteCoefficient {
                    field: "A",
                    index: i,
                });
            }
        }
        for (i, &(lb, ub)) in bounds.iter().enumerate() {
            if !is_valid_bound_pair(lb, ub) {
                return Err(SolverError::InvalidBounds { index: i, lb, ub });
            }
        }

        Ok(LpProblem {
            num_vars: c.len(),
            num_constraints: b.len(),
            c,
            a: Arc::new(a),
            b,
            constraint_types,
            bounds,
            name,
            obj_offset: 0.0,
        })
    }
}

impl fmt::Display for LpProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LP: min c^T x, {} vars, {} constraints",
            self.num_vars, self.num_constraints
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use otspot_num::SolverError;

    #[test]
    fn test_lp_problem_new_valid() {
        // 2 variables, 2 constraints
        let c = vec![1.0, 2.0];
        let a = CscMatrix::new(2, 2);
        let b = vec![5.0, 6.0];

        let lp = LpProblem::new(c, a, b).unwrap();
        assert_eq!(lp.num_vars, 2);
        assert_eq!(lp.num_constraints, 2);
    }

    #[test]
    fn test_lp_problem_new_invalid_c_dimension() {
        // c.len() = 3, but a.ncols = 2
        let c = vec![1.0, 2.0, 3.0];
        let a = CscMatrix::new(2, 2);
        let b = vec![5.0, 6.0];

        let result = LpProblem::new(c, a, b);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            SolverError::DimensionMismatch { field: "c", .. }
        ));
    }

    #[test]
    fn test_lp_problem_new_invalid_b_dimension() {
        // b.len() = 3, but a.nrows = 2
        let c = vec![1.0, 2.0];
        let a = CscMatrix::new(2, 2);
        let b = vec![5.0, 6.0, 7.0];

        let result = LpProblem::new(c, a, b);
        assert!(result.is_err());
        assert!(matches!(
            result.unwrap_err(),
            SolverError::DimensionMismatch { field: "b", .. }
        ));
    }

    #[test]
    fn test_lp_problem_display() {
        let c = vec![1.0, 2.0];
        let a = CscMatrix::new(2, 2);
        let b = vec![5.0, 6.0];
        let lp = LpProblem::new(c, a, b).unwrap();

        let display = format!("{}", lp);
        assert_eq!(display, "LP: min c^T x, 2 vars, 2 constraints");
    }

    #[test]
    fn test_solve_status_display() {
        assert_eq!(format!("{}", SolveStatus::Optimal), "Optimal");
        assert_eq!(format!("{}", SolveStatus::Infeasible), "Infeasible");
        assert_eq!(format!("{}", SolveStatus::Unbounded), "Unbounded");
    }

    #[test]
    fn test_solver_result_display() {
        let result = SolverResult {
            status: SolveStatus::Optimal,
            objective: 42.5,
            solution: vec![1.0, 2.0],
            dual_solution: vec![],
            reduced_costs: vec![],
            slack: vec![],
            warm_start_basis: None,
            ..Default::default()
        };
        let display = format!("{}", result);
        assert_eq!(display, "Status: Optimal, Objective: 42.5");
    }

    #[test]
    fn solver_result_default_is_not_success() {
        let result = SolverResult::default();
        assert_eq!(result.status, SolveStatus::NumericalError);
        assert!(result.solution.is_empty());
    }

    fn make_lp(
        c: Vec<f64>,
        b: Vec<f64>,
        a_vals: Vec<f64>,
        bounds: Vec<(f64, f64)>,
    ) -> Result<LpProblem, SolverError> {
        let n = c.len();
        let m = b.len();
        let a = if a_vals.is_empty() {
            CscMatrix::new(m, n)
        } else {
            let rows = vec![0usize; n];
            let cols: Vec<usize> = (0..n).collect();
            CscMatrix::from_triplets(&rows, &cols, &a_vals, m, n).unwrap()
        };
        let ct = vec![ConstraintType::Le; m];
        LpProblem::new_general(c, a, b, ct, bounds, None)
    }

    #[test]
    fn lp_valid_accepted() {
        let res = make_lp(
            vec![1.0, 2.0],
            vec![5.0],
            vec![1.0, 1.0],
            vec![(0.0, f64::INFINITY), (0.0, 10.0)],
        );
        assert!(res.is_ok());
    }

    #[test]
    fn lp_nan_in_c_rejected() {
        let bad_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for bad in bad_vals {
            let res = make_lp(
                vec![bad, 1.0],
                vec![5.0],
                vec![1.0, 1.0],
                vec![(0.0, f64::INFINITY); 2],
            );
            assert!(
                matches!(
                    res,
                    Err(SolverError::NonFiniteCoefficient { field: "c", .. })
                ),
                "expected NonFiniteCoefficient for c={bad}"
            );
        }
    }

    #[test]
    fn lp_nan_in_b_rejected() {
        let bad_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for bad in bad_vals {
            let res = make_lp(
                vec![1.0, 2.0],
                vec![bad],
                vec![1.0, 1.0],
                vec![(0.0, f64::INFINITY); 2],
            );
            assert!(
                matches!(
                    res,
                    Err(SolverError::NonFiniteCoefficient { field: "b", .. })
                ),
                "expected NonFiniteCoefficient for b={bad}"
            );
        }
    }

    #[test]
    fn lp_nan_in_a_rejected() {
        let n = 2;
        let bad_vals = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for bad in bad_vals {
            // from_triplets drops NaN via DROP_TOL; inject bad value directly.
            let mut a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, n).unwrap();
            a.values_mut()[0] = bad;
            let res = LpProblem::new_general(
                vec![1.0, 2.0],
                a,
                vec![5.0],
                vec![ConstraintType::Le],
                vec![(0.0, f64::INFINITY); n],
                None,
            );
            assert!(
                matches!(
                    res,
                    Err(SolverError::NonFiniteCoefficient { field: "A", .. })
                ),
                "expected NonFiniteCoefficient for A val={bad}"
            );
        }
    }

    #[test]
    fn lp_nan_in_bounds_rejected() {
        let cases: Vec<(f64, f64)> = vec![(f64::NAN, 1.0), (0.0, f64::NAN), (f64::NAN, f64::NAN)];
        for (lb, ub) in cases {
            let res = make_lp(
                vec![1.0, 2.0],
                vec![5.0],
                vec![1.0, 1.0],
                vec![(lb, ub), (0.0, f64::INFINITY)],
            );
            assert!(
                matches!(res, Err(SolverError::InvalidBounds { index: 0, .. })),
                "expected InvalidBounds for ({lb},{ub})"
            );
        }
    }

    // A finite `lb > ub` (or `lb > ub` with a legal infinite side) is a
    // well-formed but trivially infeasible box: it must be ACCEPTED at
    // construction so the solver can report Infeasible. Only the degenerate
    // `(+∞, -∞)` pair — rejected because lb=+∞ and ub=-∞ are illegal bound
    // *values*, not because lb>ub — stays an error.
    #[test]
    fn lp_finite_lb_gt_ub_accepted() {
        let accepted: Vec<(f64, f64)> = vec![
            (5.0, 1.0),
            (1.0, 0.0),
            (0.1, 0.0),
            (0.0, -1.0),               // finite lb>ub
            (f64::NEG_INFINITY, -5.0), // legal: lb=-inf, ub finite (lb<ub, control)
        ];
        for (lb, ub) in accepted {
            let res = make_lp(
                vec![1.0, 2.0],
                vec![5.0],
                vec![1.0, 1.0],
                vec![(lb, ub), (0.0, f64::INFINITY)],
            );
            assert!(res.is_ok(), "expected Ok (accept) for lb={lb} ub={ub}");
        }
    }

    // `(+∞, -∞)` is still rejected: illegal bound values, not a lb>ub case.
    #[test]
    fn lp_plus_inf_lb_minus_inf_ub_rejected() {
        let res = make_lp(
            vec![1.0, 2.0],
            vec![5.0],
            vec![1.0, 1.0],
            vec![(f64::INFINITY, f64::NEG_INFINITY), (0.0, f64::INFINITY)],
        );
        assert!(
            matches!(res, Err(SolverError::InvalidBounds { index: 0, .. })),
            "expected InvalidBounds for (+inf,-inf)"
        );
    }

    // Direct unit test for the shared validator.
    #[test]
    fn is_valid_bound_pair_semantics() {
        // Finite lb>ub is now WELL-FORMED (accepted; infeasible handled downstream).
        assert!(is_valid_bound_pair(5.0, 1.0));
        assert!(is_valid_bound_pair(0.1, 0.0));
        assert!(is_valid_bound_pair(0.0, -1.0));
        // Legal infinite sides.
        assert!(is_valid_bound_pair(f64::NEG_INFINITY, 5.0));
        assert!(is_valid_bound_pair(0.0, f64::INFINITY));
        assert!(is_valid_bound_pair(f64::NEG_INFINITY, f64::INFINITY));
        // lb>ub with a legal infinite side: -inf..-5 is lb<ub; test 3.0 > -inf side.
        assert!(is_valid_bound_pair(3.0, f64::INFINITY)); // fine
                                                          // NaN endpoints are invalid.
        assert!(!is_valid_bound_pair(f64::NAN, 1.0));
        assert!(!is_valid_bound_pair(1.0, f64::NAN));
        assert!(!is_valid_bound_pair(f64::NAN, f64::NAN));
        // Degenerate same-infinity empty intervals are invalid (illegal values).
        assert!(!is_valid_bound_pair(f64::INFINITY, f64::INFINITY));
        assert!(!is_valid_bound_pair(f64::NEG_INFINITY, f64::NEG_INFINITY));
        // Lone illegal infinity: lb=+inf or ub=-inf.
        assert!(!is_valid_bound_pair(f64::INFINITY, 5.0));
        assert!(!is_valid_bound_pair(0.0, f64::NEG_INFINITY));
        assert!(!is_valid_bound_pair(f64::INFINITY, f64::NEG_INFINITY));
    }

    #[test]
    fn lp_inf_bounds_accepted() {
        let res = make_lp(
            vec![1.0, 2.0],
            vec![5.0],
            vec![1.0, 1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY), (0.0, f64::INFINITY)],
        );
        assert!(res.is_ok(), "±inf bounds should be valid");
    }

    // Bug C/D: (inf,inf) and (-inf,-inf) form empty intervals that lb>ub misses
    // because inf==inf and -inf==-inf. These must be rejected.
    #[test]
    fn lp_empty_interval_same_inf_rejected() {
        let cases: Vec<(f64, f64)> = vec![
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        ];
        for (lb, ub) in cases {
            let res = make_lp(
                vec![1.0, 2.0],
                vec![5.0],
                vec![1.0, 1.0],
                vec![(lb, ub), (0.0, f64::INFINITY)],
            );
            assert!(
                matches!(res, Err(SolverError::InvalidBounds { index: 0, .. })),
                "expected InvalidBounds for ({lb},{ub})"
            );
        }
    }

    // Sentinel: valid half-infinite and fixed-var bounds must be accepted.
    // If bound validation is replaced by a no-op, fixed-var or half-inf cases
    // would still be Ok (no rejection) — these are *positive* sentinels that
    // confirm the validator doesn't over-reject.  The reject sentinels above
    // ensure no-op → FAIL.
    #[test]
    fn lp_valid_bound_variants_accepted() {
        let valid_cases: Vec<Vec<(f64, f64)>> = vec![
            vec![(f64::NEG_INFINITY, 5.0), (0.0, f64::INFINITY)],
            vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)],
            vec![(3.0, 3.0), (0.0, 10.0)],
            vec![(0.0, 0.0), (0.0, 0.0)],
        ];
        for bounds in valid_cases {
            let res = make_lp(vec![1.0, 2.0], vec![5.0], vec![1.0, 1.0], bounds.clone());
            assert!(res.is_ok(), "expected Ok for bounds={bounds:?}");
        }
    }

    // Sentinel: lb=+inf (alone) and ub=-inf (alone) must each be rejected.
    #[test]
    fn lp_lone_inf_bound_rejected() {
        let cases: Vec<(f64, f64)> = vec![
            (f64::INFINITY, 5.0),
            (f64::INFINITY, f64::INFINITY),
            (0.0, f64::NEG_INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        ];
        for (lb, ub) in cases {
            let res = make_lp(
                vec![1.0, 2.0],
                vec![5.0],
                vec![1.0, 1.0],
                vec![(lb, ub), (0.0, f64::INFINITY)],
            );
            assert!(
                matches!(res, Err(SolverError::InvalidBounds { index: 0, .. })),
                "expected InvalidBounds for ({lb},{ub})"
            );
        }
    }

    #[test]
    fn solve_status_from_stop_reason_maps_every_variant() {
        use otspot_num::StopReason;
        assert_eq!(
            SolveStatus::from_stop_reason(StopReason::Cancelled),
            SolveStatus::Timeout
        );
        assert_eq!(
            SolveStatus::from_stop_reason(StopReason::DeadlineExceeded),
            SolveStatus::Timeout
        );
        assert_eq!(
            SolveStatus::from_stop_reason(StopReason::MemoryBudgetExceeded),
            SolveStatus::ResourceExhausted
        );
        assert_eq!(
            SolveStatus::from_stop_reason(StopReason::WorkerBudgetExceeded),
            SolveStatus::ResourceExhausted
        );
        assert_eq!(
            SolveStatus::from_stop_reason(StopReason::WorkBudgetExceeded),
            SolveStatus::MaxIterations
        );
        assert_eq!(
            SolveStatus::from_stop_reason(StopReason::NumericalError),
            SolveStatus::NumericalError
        );
    }
}
