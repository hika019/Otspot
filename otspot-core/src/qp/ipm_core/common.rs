//! IPM/IP-PMM 共通関数。

use super::kkt::{norm_inf, spmv};
use crate::problem::{RayCertificate, SolveStatus, SolverResult};
use crate::qp::ipm_solver::outcome::ProblemView;
use crate::qp::problem::QpProblem;
use crate::SolverOptions;
use otspot_num::linalg::ldl;
use otspot_num::sparse::CscMatrix;

/// 検出器・証明検査が使う componentwise 後方誤差境界の基準係数。
///
/// 旧実装の絶対定数 `EPS_INF = 1e-8` は ‖c‖∞ ~ 2.5e4 の問題 (QFORPLAN 実測) で
/// fp ノイズレベルの傾斜 (cᵀdx/‖dx‖∞ = -6.9e-8) を「単調減少 ray」と誤認した
/// (2026-11 調査 /tmp/opencode/inv_eps_anom/REPORT.md §1)。一方で global な
/// max(‖c‖, ‖b‖, ‖Q‖行和, ‖A‖行和) 基準のスケールは、検査する残差と**無関係な
/// 大係数**が tolerance を緩め偽証書を通す (PR #66 レビュー反例: Q=diag(1e10,1)
/// の 1e10 が dx=e₂ 成分の平坦性 tol を 100 にする)。そこで各残差を、それが
/// 計算された内積自体の後方誤差境界 `DETECT_REL_EPS * ‖オペランド_i‖ * ‖方向‖₁`
/// で成分ごとに判定する (行・列・方向局所)。Q・A_ext の行オペランドは行最大絶対値
/// ‖·‖∞ 基準 (後方誤差境界 ‖·‖₁・‖方向‖₁ より厳しい安全側)、列とベクトルは ‖·‖₁。
/// 1e-8 は eps_machine・内積成長率に対する安全係数として十分大きい。LP 側 Phase I の
/// `farkas_infeasibility_certified` (tol = dual_tol・max(1, ‖b‖∞)) は元来
/// ベクトル 1 本分のスケールであり、この構成と矛盾しない。
const DETECT_REL_EPS: f64 = 1e-8;

/// 内積 `operand_i・dir` の後方誤差境界基準として、行列の行最大絶対値・列和・
/// ベクトル和を solve 1 回分だけ事前計算するスケールパック (検出器は毎反復 O(nnz) を再計算しない)。
pub(crate) struct DetectionScales {
    /// ‖c‖₁。降下 (cᵀdx) の内積誤差基準。
    c1: f64,
    /// ‖b_ext‖₁。Farkas 厳密性 (b_extᵀy) の内積誤差基準。
    b1: f64,
    /// Q の行最大絶対値 ‖Q_i‖∞ (平坦性 ‖Q·dx‖ の成分ごと基準)。
    q_rows: Vec<f64>,
    /// A_ext の行最大絶対値 ‖A_ext_i‖∞ (退行実行可能性の行ごと基準)。
    a_rows: Vec<f64>,
    /// A_ext の列絶対値和 ‖A_ext^j‖₁ (停留・検出器 Aᵀ 条件の列ごと基準)。
    a_cols: Vec<f64>,
}

fn l1(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |acc, &x| acc + x.abs())
}

/// 内積残差の componentwise 許容値: `DETECT_REL_EPS * ‖オペランド_i‖ * ‖方向‖₁`。
#[inline]
fn dot_tol(operand_norm: f64, dir_l1: f64) -> f64 {
    DETECT_REL_EPS * operand_norm * dir_l1
}

/// 符号条件の許容値。値自体に cancellation は無く、方向ベクトルの絶対値和に対する
/// 相対ノイズ + 小問題の床 (1.0) で決める。
#[inline]
fn sign_tol(dir_l1: f64) -> f64 {
    DETECT_REL_EPS * (1.0 + dir_l1)
}

/// ray 検証 (退行実行可能性・非負性) 用の空疎行述語: 係数 ‖a_i‖∞ = 0 の不等式行は
/// スラック s_i = b_i ≥ 0 が定数で非負 (スラック修復論法)、等式行は b_i = 0 のとき
/// のみ無害。Round 3 ではこれを `b ≥ 0` 一律 (EQ 込み) とし実行不能系への証明を
/// 通した (round 4 sentinel `verify_ray_rejects_vacuous_eq_row_with_nonzero_rhs`)。
#[inline]
fn ray_row_vacuous(a_norm: f64, b_i: f64, is_eq: bool) -> bool {
    a_norm == 0.0 && if is_eq { b_i == 0.0 } else { b_i >= 0.0 }
}

/// 係数ゼロ行が系全体を実行不能にする: `0·x = b` (b ≠ 0) は満たす点が無く、
/// `0·x ≤ b` (b < 0) はスラック s_i = b_i が全点で負。どちらも実行可能点が存在せず
/// unboundedness の主張は不成立 (round 4 / #69)。
#[inline]
fn zero_row_unsatisfiable(a_norm: f64, b_i: f64, is_eq: bool) -> bool {
    a_norm == 0.0 && if is_eq { b_i != 0.0 } else { b_i < 0.0 }
}

/// Farkas 符号条件用の空疎行述語: 係数ゼロ行の乗数 dy_i は停留 (A_extᵀy) に
/// 無寄与だが、厳密性 b_extᵀy には `b_i·dy_i` で**寄与する**。符号自由化が安全なのは
/// 寄与が恒ゼロの b_i = 0 のみ (round 4 sentinel
/// `verify_farkas_rejects_sign_free_vacuous_row_with_positive_rhs`)。
#[inline]
fn farkas_row_sign_free(a_norm: f64, b_i: f64) -> bool {
    a_norm == 0.0 && b_i == 0.0
}

/// 行最大絶対値ベクトル ‖m_i‖∞ (`DETECT_REL_EPS` doc の行オペランド基準)。
fn row_max_abs(m: &CscMatrix) -> Vec<f64> {
    m.row_infinity_norms()
}

/// CSC 列絶対値和ベクトル (CSC は列スライス直接和)。
fn col_abs_sums(m: &CscMatrix) -> Vec<f64> {
    (0..m.ncols())
        .map(|j| {
            m.values()[m.col_ptr()[j]..m.col_ptr()[j + 1]]
                .iter()
                .fold(0.0_f64, |acc, &v| acc + v.abs())
        })
        .collect()
}

impl DetectionScales {
    pub(crate) fn compute(problem: &QpProblem, a_ext: &CscMatrix, b_ext: &[f64]) -> Self {
        Self::for_view(&ProblemView::from_problem(problem), a_ext, b_ext)
    }

    fn for_view(problem: &ProblemView<'_>, a_ext: &CscMatrix, b_ext: &[f64]) -> Self {
        Self {
            c1: l1(problem.c),
            b1: l1(b_ext),
            q_rows: row_max_abs(problem.q),
            a_rows: row_max_abs(a_ext),
            a_cols: col_abs_sums(a_ext),
        }
    }
}

/// ステップ方向 (Δx, Δy) から infeasibility / unboundedness を検出する。
///
/// 閾値は `DetectionScales` 経由の componentwise 後方誤差境界 (DETECT_REL_EPS doc 参照)。
/// 平坦性は**元の Q** で評価する (正則化項 ρ·dx を織り込まない — 平坦性側の注参照)。
/// 検出はヒューリスティックであり、確定判定には [`verify_unbounded_ray`] /
/// [`verify_infeasible_farkas`] の独立証明が別途必要 (受理ゲート側で強制)。
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_infeasible_or_unbounded(
    dx: &[f64],
    dy: &[f64],
    problem: &QpProblem,
    a_ext: &CscMatrix,
    m_orig: usize,
    m_ext: usize,
    iter: usize,
    scales: &DetectionScales,
) -> Option<SolveStatus> {
    const MIN_ITER: usize = 5;
    const MIN_DIR_NORM: f64 = 1e-3;

    if iter < MIN_ITER {
        return None;
    }

    let n = dx.len();

    if m_orig > 0 {
        let dy_orig = &dy[..m_orig];
        let dy1 = l1(dy_orig);
        if norm_inf(dy_orig) > MIN_DIR_NORM {
            let mut at_dy = vec![0.0f64; n];
            for (j, at_dy_j) in at_dy.iter_mut().enumerate() {
                for ptr in a_ext.col_ptr()[j]..a_ext.col_ptr()[j + 1] {
                    let row = a_ext.row_ind()[ptr];
                    if row < m_orig {
                        *at_dy_j += a_ext.values()[ptr] * dy_orig[row];
                    }
                }
            }
            // 停留近似: 全列で |Aᵀdy|_j がその列自身の後方誤差境界以内。
            let cond_a = (0..n).all(|j| at_dy[j].abs() <= dot_tol(scales.a_cols[j], dy1));
            let b_dy: f64 = problem
                .b
                .iter()
                .zip(dy_orig.iter())
                .map(|(&bi, &dyi)| bi * dyi)
                .sum();
            let cond_b = b_dy < -dot_tol(scales.b1, dy1);
            if cond_a && cond_b {
                return Some(SolveStatus::Infeasible);
            }
        }
    }

    if m_orig == 0 && m_ext > 0 {
        return None;
    }
    let norm_dx_inf = norm_inf(dx);
    if norm_dx_inf <= MIN_DIR_NORM {
        return None;
    }
    let dx1 = l1(dx);

    let is_lp = problem.q.values().iter().all(|&v| v == 0.0);
    let cond_obj = if is_lp {
        let c_dx: f64 = problem
            .c
            .iter()
            .zip(dx.iter())
            .map(|(&ci, &dxi)| ci * dxi)
            .sum();
        c_dx < -dot_tol(scales.c1, dx1)
    } else {
        let mut qdx = vec![0.0f64; n];
        spmv(&problem.q, dx, &mut qdx);
        // PR #66 round 2 (P1-3): 平坦性は元の Q で評価 (旧実装は (Q+ρI)·dx を
        // 織り込んでいた)。織り込みは Q 厳密ゼロ行 (componentwise tol =
        // 1e-8×0×‖dx‖₁ = ちょうど 0) に正則化アーティファクト ρ·dx — ρ 床
        // ≥1e-14 で常に非ゼロ — を持ち込み、真の nullspace 方向を検出器が
        // 棄却して検証器に届かない (tests 参照)。生 Q では真の退行行は
        // 正確に 0 なので tol=0 と両立する。
        let c_dx: f64 = problem
            .c
            .iter()
            .zip(dx.iter())
            .map(|(&ci, &dxi)| ci * dxi)
            .sum();
        let flat = (0..n).all(|i| qdx[i].abs() <= dot_tol(scales.q_rows[i], dx1));
        flat && c_dx < -dot_tol(scales.c1, dx1)
    };
    if !cond_obj {
        return None;
    }

    if m_orig > 0 {
        let mut a_dx = vec![0.0f64; m_orig];
        for (j, &dxj) in dx.iter().enumerate() {
            for ptr in a_ext.col_ptr()[j]..a_ext.col_ptr()[j + 1] {
                let row = a_ext.row_ind()[ptr];
                if row < m_orig {
                    a_dx[row] += a_ext.values()[ptr] * dxj;
                }
            }
        }
        // 棄却は tol の**厳密超過**のみ (PR #66 round 3 / P2): 恒等ゼロ行 (0=0) は
        // 残差 0・tol 1e-8×0×‖dx‖₁ = 0 で `0 >= 0` 棄却となり証明の検証到達を
        // 全て拒否した (旧絶対閾値は受理)。非ゼロ残差は tol 超過で従来通り棄却 —
        // 局所 tolerance 設計 (P1-1/P1-3) の棄却力は不変。
        if (0..m_orig).any(|i| a_dx[i].abs() > dot_tol(scales.a_rows[i], dx1)) {
            return None;
        }
    }

    Some(SolveStatus::Unbounded)
}

/// `verify_unbounded_ray` 条件 5 (非正曲率) のスラック係数。
///
/// 曲率 `q = dxᵀ·Q·dx` は spmv と内積の 2 段合計であり、その fp 後方誤差境界は
/// `γ·u·Σ|dxᵢ·Q_ij·dxⱼ|` (u = 機械精度、Σ = 演算子データのスケーリング)。
/// γ=256 は 1 次境界 u に対する 256 倍の余裕 (行長 n までの合計成長を含む) で、
/// 機械精度水準に留めることが本質: `DETECT_REL_EPS` 水準 (1e-8·Σ = 4e-8) の
/// スラックでは平坦性 tol とほぼ重複し、Codex PR #71 P1 の曲率 +1e-9 が
/// 素通りして正曲率が再び隠れる (実測)。機械精度なら正当 ray (実測 suite 全件で
/// 曲率はビット単位ちょうど 0.0) を棄却せず、`DETECT_REL_EPS` doc の
/// componentwise 後方誤差設計と同じ言語で語れる。
const CURV_BACKWARD_FACTOR: f64 = 256.0 * f64::EPSILON;

/// 検出器受理時に求める独立 ray 証明: 回収方向 (dx, ds) の ray
/// `(x + t·dx, s + t·ds)` が **全 t ≥ 0** で拡張系 `{A_ext x + s = b_ext, s ≥ 0}`
/// の実行可能性を保ち、目的関数が線形に減少することを検証する。
///
/// 条件 (すべて componentwise 後方誤差境界、`DETECT_REL_EPS` doc 参照):
/// 1. 平坦性: 全行で `|Q·dx|_i ≤ eps · ‖Q_i‖∞ · ‖dx‖₁` — **delta_p 正則化を
///    含まない生の Q** (正則化項は問題の Q ではなく PMM の足場であり証拠にならない)。
/// 2. 降下 `cᵀdx < -eps · ‖c‖₁ · ‖dx‖₁`。
/// 3. 退行実行可能性: 全 m_ext 行 (境界行を含む) で
///    `|a_ext_i·dx + ds_i| ≤ eps · (‖a_ext_i‖∞·‖dx‖₁ + ‖ds‖₁)`。
/// 4. 退行非負性: s ≥ 0 全行で `ds_i ≥ -sign_tol(‖ds‖₁)` — s(t) が全 t ≥ 0 で ≥ 0。
/// 5. 非正曲率: `dxᵀ·Q·dx ≤ CURV_BACKWARD_FACTOR · Σ|dxᵢ·Q_ij·dxⱼ|` — 平坦性 1. の tol は
///    近平な正定値の正曲率を隠すため (PR #71 P1)、機械精度スラックで別軸から弾く。
///
/// 3・4 の tol 用 ‖ds‖₁ は**検査対象行のみ**の和。空疎な不等式行 (`ray_row_vacuous`:
/// 係数恒ゼロ・RHS ≥ 0) は 3・4 から除外 — スラック s_i = b_i ≥ 0 が定数で退行実行
/// 可能性は dx・ds_i と無関係に成立し、空疎成分の ds_i (KKT 解ノイズ) への検査は真 ray
/// を棄却するだけ (round 3 / P2)。tol へ残すと他行の違反を免除する。
/// 実行不能な係数ゼロ行 (`zero_row_unsatisfiable`) があれば即 false。空疎 EQ 行
/// (b = 0) は同様に除外 (round 4)。
///
/// 検出器 (`check_infeasible_or_unbounded`) との独立点: 検出器は (a) 境界行を
/// 見ない (rows < m_orig のみ)、(b) ds を構築・検査しない (s(t) の退行非負性未検証)
/// — のいずれかが偽陽性の原因 (QFORPLAN 実測: ‖Q·dx‖∞ = 1.0e-14 の fp ノイズ、
/// cᵀdx/‖dx‖∞ = -6.9e-8 なのに ‖c‖∞ ~ 2.5e4)。LP 側 Phase I の
/// `farkas_infeasibility_certified` (検証失敗時は判定を撤回する) と同じ契約を
/// QP 側 unboundedness に導入したもの。
pub(crate) fn verify_unbounded_ray(
    dx: &[f64],
    ds: &[f64],
    problem: &QpProblem,
    a_ext: &CscMatrix,
    b_ext: &[f64],
    is_eq_ext: &[bool],
    scales: &DetectionScales,
) -> bool {
    verify_ray(
        dx,
        ds,
        &ProblemView::from_problem(problem),
        a_ext,
        b_ext,
        is_eq_ext,
        scales,
    )
}

fn verify_ray(
    dx: &[f64],
    ds: &[f64],
    problem: &ProblemView<'_>,
    a_ext: &CscMatrix,
    b_ext: &[f64],
    is_eq_ext: &[bool],
    scales: &DetectionScales,
) -> bool {
    const MIN_DIR_NORM: f64 = 1e-3;
    let n = dx.len();
    if norm_inf(dx) < MIN_DIR_NORM {
        return false;
    }
    let dx1 = l1(dx);
    let ds1: f64 = (0..a_ext.nrows())
        .filter(|&i| !ray_row_vacuous(scales.a_rows[i], b_ext[i], is_eq_ext[i]))
        .map(|i| ds[i].abs())
        .sum();

    if !dx1.is_finite() || !ds1.is_finite() {
        return false;
    }
    // 1. 平坦性: delta_p なしの Q·dx を行ごとに判定。
    let mut qdx = vec![0.0_f64; n];
    spmv(problem.q, dx, &mut qdx);
    if (0..n).any(|i| qdx[i].abs() > dot_tol(scales.q_rows[i], dx1)) {
        return false;
    }

    // 5. 非正曲率 (検査位置は平坦性直後: qdx を再利用し O(nnz(Q)) を追加 1 回)。
    //    平坦性 tol は近平な正定値方向の正曲率を隠すため、曲率を別軸から弾く
    //    (CURV_BACKWARD_FACTOR doc / 関数 doc 条件 5 参照)。
    let curvature: f64 = dx.iter().zip(&qdx).map(|(&a, &b)| a * b).sum();
    let mut curv_scale = 0.0_f64;
    for j in 0..n {
        for ptr in problem.q.col_ptr()[j]..problem.q.col_ptr()[j + 1] {
            let i = problem.q.row_ind()[ptr];
            curv_scale += dx[i].abs() * problem.q.values()[ptr].abs() * dx[j].abs();
        }
    }
    if !curvature.is_finite()
        || !curv_scale.is_finite()
        || curvature > CURV_BACKWARD_FACTOR * curv_scale
    {
        return false;
    }

    // 2. 降下。
    let c_dx: f64 = problem
        .c
        .iter()
        .zip(dx.iter())
        .map(|(&ci, &dxi)| ci * dxi)
        .sum();
    if !c_dx.is_finite() || c_dx >= -dot_tol(scales.c1, dx1) {
        return false;
    }

    // 3+4. 退行実行可能性 (全行) と退行非負性 (s ≥ 0 行)。
    let mut a_dx = vec![0.0_f64; a_ext.nrows()];
    for (j, &dxj) in dx.iter().enumerate() {
        for ptr in a_ext.col_ptr()[j]..a_ext.col_ptr()[j + 1] {
            a_dx[a_ext.row_ind()[ptr]] += a_ext.values()[ptr] * dxj;
        }
    }
    let ds_sign_tol = sign_tol(ds1);
    for i in 0..a_ext.nrows() {
        if zero_row_unsatisfiable(scales.a_rows[i], b_ext[i], is_eq_ext[i]) {
            return false;
        }
        if ray_row_vacuous(scales.a_rows[i], b_ext[i], is_eq_ext[i]) {
            continue;
        }
        // A large slack in another row cannot justify leaving this row
        // or a finite bound. Check the direction itself before the slack.
        let row_tol = dot_tol(scales.a_rows[i], dx1);
        let violation = if is_eq_ext[i] { a_dx[i].abs() } else { a_dx[i] };
        if !row_tol.is_finite() || !violation.is_finite() || violation > row_tol {
            return false;
        }
        if (a_dx[i] + ds[i]).abs() > row_tol + DETECT_REL_EPS * ds1 {
            return false;
        }
        if !is_eq_ext[i] && ds[i] < -ds_sign_tol {
            return false;
        }
    }
    true
}

/// ray 証書ペイロードの基点 x が元空間で原始実行可能か (componentwise
/// 後方誤差境界、`verify_unbounded_ray` の退行条件とは別の軸)。
///
/// 拡張系 `{A_ext x + s = b_ext, s ≥ 0}` は境界行を行へ展開した形であり、
/// 元制約・境界を一様に検査できる。反復中は s ≥ 0 が fraction-to-boundary
/// (solver_loop の 1e-12 クランプ) で構造保証されるため、基点の実行可能性は
/// x だけの条件へ書ける: `a_ext_i·x ≤ b_i` (等式行は両側) が後方誤差境界
/// `DETECT_REL_EPS · (‖a_ext_i‖∞·‖x‖₁ + |b_i|)` 以内。不等式行でスラックの
/// 反復残差を tol に含めないのは、実行可能性の主張が「ある s ≥ 0 と組で
/// 成立」であり、s_i の KKT ノイズは残差 s_i + r_i = b_i − a_i·x へ吸収
/// されるため (深い内点は viol < 0 で自動的に通る)。
///
/// 係数ゼロ行は特殊扱い不要: b ≥ 0 不等式行は viol = −b ≤ 0、b = 0 等式行は
/// |0| = 0 で通り、実行不能な係数ゼロ行 (b < 0 / b ≠ 0) はこの検査でも落ちる
/// (`zero_row_unsatisfiable` と同じ事実の x 側表現)。
///
/// 受理ゲート (iter.rs) が検証済み Unbounded のペイロード公開の条件に使う:
/// 退行 ray 証明は基点の実行可能性と組で初めて「ray 全体が実行可能域に
/// 留まる」主張を支持する (`RayCertificate` doc の契約の強制点)。
pub(crate) fn base_point_primal_feasible(
    x: &[f64],
    a_ext: &CscMatrix,
    b_ext: &[f64],
    is_eq_ext: &[bool],
    scales: &DetectionScales,
) -> bool {
    let x1 = l1(x);
    let mut a_x = vec![0.0_f64; a_ext.nrows()];
    for (j, &xj) in x.iter().enumerate() {
        for ptr in a_ext.col_ptr()[j]..a_ext.col_ptr()[j + 1] {
            a_x[a_ext.row_ind()[ptr]] += a_ext.values()[ptr] * xj;
        }
    }
    (0..a_ext.nrows()).all(|i| {
        let tol = dot_tol(scales.a_rows[i], x1) + DETECT_REL_EPS * b_ext[i].abs();
        let viol = a_x[i] - b_ext[i];
        if !viol.is_finite() || !tol.is_finite() {
            return false;
        }
        if is_eq_ext[i] {
            viol.abs() <= tol
        } else {
            viol <= tol
        }
    })
}

/// Validate a mapped payload against its destination model. Reconstruct
/// inequality slack motion there; equality rows must have zero motion.
pub(crate) fn verified_ray_payload(
    problem: &QpProblem,
    ray: RayCertificate,
) -> Option<RayCertificate> {
    verify_ray_payload(&ProblemView::from_problem(problem), ray)
}

pub(crate) fn verify_ray_payload(
    problem: &ProblemView<'_>,
    ray: RayCertificate,
) -> Option<RayCertificate> {
    if ray.direction.len() != problem.c.len()
        || ray.base_point.len() != problem.c.len()
        || !l1(&ray.direction).is_finite()
        || !l1(&ray.base_point).is_finite()
    {
        return None;
    }
    let (a, b, _, _, _, eq) = super::kkt::extended_constraints(problem);
    let scales = DetectionScales::for_view(problem, &a, &b);
    let mut ds = a.mat_vec_mul(&ray.direction).ok()?;
    for (v, &is_eq) in ds.iter_mut().zip(&eq) {
        *v = if is_eq { 0. } else { -*v };
    }
    (verify_ray(&ray.direction, &ds, problem, &a, &b, &eq, &scales)
        && base_point_primal_feasible(&ray.base_point, &a, &b, &eq, &scales))
    .then_some(ray)
}

/// 検出器受理時に求める独立 Farkas 証明: 方向 dy を**拡張系全体**
/// `{A_ext x + s = b_ext, s ≥ 0}` に対する Farkas 証書 y として検証する。
///
/// 条件 (componentwise 後方誤差境界):
/// 1. 符号: s ≥ 0 全行 (境界行を含む) で `y_i ≥ -sign_tol(‖y‖₁)`。等式行と
///    `farkas_row_sign_free` (係数ゼロ・**b_i = 0**) の行は自由。係数ゼロ行の
///    dy_i は停留 (条件 2) へは無寄与だが厳密性 (条件 3) へは `b_i·dy_i` で
///    寄与するため、b_i ≠ 0 の行の符号を自由化すると偽証書を通す (round 4)。
/// 2. 停留: 全列 j で `|A_extᵀy|_j ≤ eps · ‖A_ext^j‖₁ · ‖y‖₁` (列局所 —
///    無関係な大係数列が他列の残差を救わない)。
/// 3. 厳密性: `b_extᵀy < -eps · ‖b_ext‖₁ · ‖y‖₁` — 境界行の寄与を含む全行合計。
///
/// 最小方向ノルムと 1〜3 の tol 用 ‖y‖₁ は `farkas_row_sign_free` 行を除いて計算する:
/// その行の dy_i は条件 2・3 へ無寄与の KKT 解ノイズで、tol へ残すと他行の違反を
/// 免除し、真の証書を厳密性 tol に埋もれさせる。
///
/// 成立時は任意の実行可能点で bᵀy = yᵀ(Ax+s) = (Aᵀy)ᵀx + Σ yᵢsᵢ ≤ 0 となり、
/// 厳密性と矛盾 → 実行不可能。検出器 (rows < m_orig のみ・符号 unchecked・
/// b_orig のみ) より条件が厳しく、LP 側 `farkas_direction_certified` と同格の
/// 独立検証。
pub(crate) fn verify_infeasible_farkas(
    dy: &[f64],
    a_ext: &CscMatrix,
    b_ext: &[f64],
    is_eq_ext: &[bool],
    scales: &DetectionScales,
) -> bool {
    const MIN_DIR_NORM: f64 = 1e-3;
    let dy_checked_abs = || {
        (0..a_ext.nrows())
            .filter(|&i| !farkas_row_sign_free(scales.a_rows[i], b_ext[i]))
            .map(|i| dy[i].abs())
    };
    if dy_checked_abs().fold(0.0_f64, f64::max) < MIN_DIR_NORM {
        return false;
    }
    let y1: f64 = dy_checked_abs().sum();

    // 1. 符号: 不等式行 (s ≥ 0) の乗数は非負。
    let dy_sign_tol = sign_tol(y1);
    for (i, &dyi) in dy.iter().enumerate() {
        if farkas_row_sign_free(scales.a_rows[i], b_ext[i]) {
            continue;
        }
        if !is_eq_ext[i] && dyi < -dy_sign_tol {
            return false;
        }
    }

    // 2. 停留: A_extᵀy ≈ 0 を列ごとに判定。
    for j in 0..a_ext.ncols() {
        let mut aty = 0.0_f64;
        for ptr in a_ext.col_ptr()[j]..a_ext.col_ptr()[j + 1] {
            aty += a_ext.values()[ptr] * dy[a_ext.row_ind()[ptr]];
        }
        if aty.abs() > dot_tol(scales.a_cols[j], y1) {
            return false;
        }
    }

    // 3. 厳密性: b_extᵀy < 0 (境界行寄与込み)。
    let b_dy: f64 = b_ext
        .iter()
        .zip(dy.iter())
        .map(|(&bi, &dyi)| bi * dyi)
        .sum();
    b_dy < -dot_tol(scales.b1, y1)
}

/// α = min(1, τ · min_i { -v_i / Δv_i  for Δv_i < 0, skip_mask[i] == false } )
pub(crate) fn fraction_to_boundary_masked(
    v: &[f64],
    dv: &[f64],
    tau: f64,
    skip_mask: &[bool],
) -> f64 {
    let mut alpha = 1.0_f64;
    for (i, (&vi, &dvi)) in v.iter().zip(dv.iter()).enumerate() {
        if skip_mask[i] {
            continue;
        }
        if dvi < 0.0 {
            let step = tau * vi / (-dvi);
            if step < alpha {
                alpha = step;
            }
        }
    }
    alpha
}

/// 制約なし QP: Qx = -c（PD でなければ δ_p I で正則化）。
#[allow(clippy::needless_range_loop)]
pub(crate) fn solve_unconstrained(problem: &QpProblem, opts: &SolverOptions) -> SolverResult {
    let n = problem.num_vars;

    if opts.external_stop_requested() {
        return SolverResult::timeout();
    }

    if n == 0 {
        return SolverResult {
            status: SolveStatus::Optimal,
            objective: 0.0,
            solution: vec![],
            dual_solution: vec![],
            bound_duals: vec![],
            iterations: 0,
            ..Default::default()
        };
    }

    if let Err(status) = opts.charge_iteration() {
        return SolverResult {
            status,
            objective: f64::INFINITY,
            ..Default::default()
        };
    }
    let delta_p = 1e-7;
    let mut triplet_rows: Vec<usize> = Vec::new();
    let mut triplet_cols: Vec<usize> = Vec::new();
    let mut triplet_vals: Vec<f64> = Vec::new();
    let mut diag_added = vec![false; n];

    for col in 0..n {
        for k in problem.q.col_ptr()[col]..problem.q.col_ptr()[col + 1] {
            let row = problem.q.row_ind()[k];
            if row <= col {
                triplet_rows.push(row);
                triplet_cols.push(col);
                let v = problem.q.values()[k] + if row == col { delta_p } else { 0.0 };
                triplet_vals.push(v);
                if row == col {
                    diag_added[col] = true;
                }
            }
        }
    }
    for i in 0..n {
        if !diag_added[i] {
            triplet_rows.push(i);
            triplet_cols.push(i);
            triplet_vals.push(delta_p);
        }
    }

    let q_reg =
        CscMatrix::from_triplets(&triplet_rows, &triplet_cols, &triplet_vals, n, n).unwrap();

    match ldl::ScopedLdl::factorize(
        &q_reg,
        opts.ipm.effective_max_l_nnz(),
        opts.deadline,
        &opts.kkt_context(),
    ) {
        Ok(Some(mut fac)) => {
            let rhs: Vec<f64> = problem.c.iter().map(|&ci| -ci).collect();
            let mut x = vec![0.0f64; n];
            if fac.solve(&rhs, &mut x).is_err() {
                return SolverResult::timeout();
            }

            let mut qx = vec![0.0f64; n];
            spmv(&problem.q, &x, &mut qx);
            let objective = 0.5
                * qx.iter()
                    .zip(x.iter())
                    .map(|(&qi, &xi)| qi * xi)
                    .sum::<f64>()
                + problem
                    .c
                    .iter()
                    .zip(x.iter())
                    .map(|(&ci, &xi)| ci * xi)
                    .sum::<f64>();

            SolverResult {
                status: SolveStatus::Optimal,
                objective,
                solution: x,
                dual_solution: vec![],
                bound_duals: vec![],
                iterations: 1,
                ..Default::default()
            }
        }
        Err(ldl::LdlError::DeadlineExceeded) => SolverResult::timeout(),
        Ok(None) | Err(ldl::LdlError::WouldExceedBudget { .. }) => SolverResult {
            status: SolveStatus::ResourceExhausted,
            objective: f64::INFINITY,
            ..Default::default()
        },
        Err(_) => numerical_error_result(n),
    }
}

pub(crate) fn numerical_error_result(n: usize) -> SolverResult {
    SolverResult {
        status: SolveStatus::NumericalError,
        objective: f64::INFINITY,
        solution: vec![0.0; n],
        dual_solution: vec![],
        bound_duals: vec![],
        iterations: 0,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qp::ipm_core::kkt::build_extended_constraints;
    use crate::qp::problem::QpProblem;

    #[test]
    fn projected_qp_unconstrained_reserves_factor_and_charges_once() {
        let problem = QpProblem::new_all_le(
            CscMatrix::from_triplets(&[0], &[0], &[2.], 1, 1).unwrap(),
            vec![-2.],
            CscMatrix::new(0, 1),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        for limit in [0, 1 << 20] {
            let root = otspot_num::SolveContext::root(
                otspot_num::ScopeBudget::new()
                    .with_work_limit(1)
                    .with_memory_limit_bytes(limit),
            );
            let opts = crate::SolverOptions {
                presolve: false,
                ..Default::default()
            }
            .with_context(&root)
            .unwrap();
            let result = crate::qp::solve_qp_with(&problem, &opts);
            if limit == 0 {
                assert_eq!(result.status, SolveStatus::ResourceExhausted);
                assert!(result.solution.is_empty());
            } else {
                assert_eq!(result.status, SolveStatus::Optimal);
                assert!((result.solution[0] - 1.).abs() <= opts.ipm_eps());
                assert!((result.objective + 1.).abs() <= opts.ipm_eps());
                assert!(root.memory_peak_bytes() >= size_of::<f64>());
            }
            assert_eq!(root.work_used(), 1);
            assert_eq!(root.memory_used_bytes(), 0);
        }
    }

    fn lp_like(problem: &QpProblem) -> (CscMatrix, Vec<f64>, Vec<bool>, DetectionScales) {
        let (a_ext, b_ext, _m_ext, _m_orig, _n_lb, is_eq_ext) = build_extended_constraints(problem);
        let scales = DetectionScales::compute(problem, &a_ext, &b_ext);
        (a_ext, b_ext, is_eq_ext, scales)
    }

    #[test]
    fn verify_ray_rejects_bound_or_row_exit_hidden_by_another_slack() {
        // min -x with x <= 1 (or x = 1) is bounded below by -1. The
        // unrelated row -1e12 y <= 0 cannot authorize a positive dx.
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        for (kind, bound, ds) in [
            (Some(crate::problem::ConstraintType::Eq), free, 0.),
            (Some(crate::problem::ConstraintType::Le), free, -1.),
            (None, (f64::NEG_INFINITY, 1.), -1.),
        ] {
            let mut rows = vec![crate::problem::ConstraintType::Le];
            let mut rhs = vec![0.];
            let a = if let Some(ct) = kind {
                rows.push(ct);
                rhs.push(1.);
                CscMatrix::from_triplets(&[0, 1], &[1, 0], &[-1e12, 1.], 2, 2).unwrap()
            } else {
                CscMatrix::from_triplets(&[0], &[1], &[-1e12], 1, 2).unwrap()
            };
            let p = QpProblem::new(
                CscMatrix::new(2, 2),
                vec![-1., 0.],
                a,
                rhs,
                vec![bound, free],
                rows,
            )
            .unwrap();
            let (a, b, eq, scales) = lp_like(&p);
            assert!(!verify_unbounded_ray(
                &[1., 1.],
                &[1e12, ds],
                &p,
                &a,
                &b,
                &eq,
                &scales
            ));
        }
    }

    #[test]
    fn verify_ray_rejects_bound_or_row_exit_with_zero_or_tiny_equality() {
        // 0x=1 is impossible; 1e-30 x=0 fixes x=0. Neither allows d=1.
        for (a, rhs) in [
            (CscMatrix::new(1, 1), 1.),
            (
                CscMatrix::from_raw_parts(1, 1, vec![0, 1], vec![0], vec![1e-30]),
                0.,
            ),
        ] {
            let p = QpProblem::new(
                CscMatrix::new(1, 1),
                vec![-1.],
                a,
                vec![rhs],
                vec![(f64::NEG_INFINITY, f64::INFINITY)],
                vec![crate::problem::ConstraintType::Eq],
            )
            .unwrap();
            let (a, b, eq, scales) = lp_like(&p);
            assert!(!verify_unbounded_ray(
                &[1.],
                &[0.],
                &p,
                &a,
                &b,
                &eq,
                &scales
            ));
        }
    }

    /// 真 ray が通る: min -x₁ (s.t. x₂ ≥ 0 のみ)。dx = e₁ は実行可能性を保ち
    /// 目的関数を -1/iter 単位で単調減少させる。
    #[test]
    fn verify_ray_accepts_true_unbounded_ray() {
        let q = CscMatrix::new(2, 2);
        let problem = QpProblem::new_all_le(
            q,
            vec![-1.0, 0.0],
            CscMatrix::new(0, 2),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY), (0.0, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![1.0, 0.0];
        let ds = vec![0.0; a_ext.nrows()];
        assert!(verify_unbounded_ray(
            &dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales
        ));
    }

    /// QFORPLAN 型偽陽性を拒否: ‖c‖∞ = 2.5e4 の問題で降下率が
    /// cᵀdx/‖dx‖∞ = -6.9e-8 (fp ノイズレベル) では ray と認定しない。
    /// 旧絶対閾値 (1e-8) なら発火していた値。
    #[test]
    fn verify_ray_rejects_noise_level_descent_on_large_c() {
        let q = CscMatrix::new(2, 2);
        let problem = QpProblem::new_all_le(
            q,
            vec![-6.9e-8, 2.5e4],
            CscMatrix::new(0, 2),
            vec![],
            vec![
                (f64::NEG_INFINITY, f64::INFINITY),
                (f64::NEG_INFINITY, f64::INFINITY),
            ],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![1.0, 0.0];
        let ds = vec![0.0; a_ext.nrows()];
        assert!(!verify_unbounded_ray(
            &dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales
        ));
    }

    /// 有限上限からの退行不可: x₂ ≤ 1 に対し dx = e₂ (s₀=任意) は ray が有限境界を
    /// 突き破るため ds = -1 < 0 → 拒否。検出器は境界行の ds 符号を見ないため、
    /// この条件は受理時検証の独立性そのもの。
    #[test]
    fn verify_ray_rejects_direction_exiting_finite_bound() {
        let q = CscMatrix::new(2, 2);
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            CscMatrix::new(0, 2),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY), (f64::NEG_INFINITY, 1.0)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![0.0, 1.0];
        // 境界行 (x₂ ≤ 1) を dx = e₂ で突っ走る方向。ds 未補償なら残差で落ちる。
        let ds = vec![0.0; a_ext.nrows()];
        assert!(!verify_unbounded_ray(
            &dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales
        ));
        // 残差を補償した row-feasible な ds = -1 でも、退行非負性
        // (s(t) = s₀ - t ≥ 0 ∀t が成立しない) に反するため拒否。
        let ds_comp = vec![-1.0; a_ext.nrows()];
        assert!(!verify_unbounded_ray(
            &dx, &ds_comp, &problem, &a_ext, &b_ext, &is_eq_ext, &scales
        ));
    }

    /// 平坦性違反 (Q·dx ≠ 0) は ray でない: min x₁² s.t. x₂ free, c=-e₂ は
    /// x₂ 方向に平坦なので dx=e₂ は通るが、dx に e₁ 成分が混ざれば Q dx ≠ 0。
    #[test]
    fn verify_ray_rejects_nonflat_quadratic_direction() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[2.0], 2, 2).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            CscMatrix::new(0, 2),
            vec![],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let ds = vec![0.0; a_ext.nrows()];
        assert!(verify_unbounded_ray(
            &[0.0, 1.0],
            &ds,
            &problem,
            &a_ext,
            &b_ext,
            &is_eq_ext,
            &scales
        ));
        assert!(!verify_unbounded_ray(
            &[0.5, 1.0],
            &ds,
            &problem,
            &a_ext,
            &b_ext,
            &is_eq_ext,
            &scales
        ));
    }

    /// 真の Farkas 証書: {x ≤ 0, -x ≤ -1} (実行不可能) に y = (1, 1) ≥ 0、
    /// Aᵀy = 0、bᵀy = -1 < 0 が揃う。
    #[test]
    fn verify_farkas_accepts_valid_certificate() {
        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 1).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0],
            a,
            vec![0.0, -1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![1.0, 1.0];
        assert!(verify_infeasible_farkas(
            &dy, &a_ext, &b_ext, &is_eq_ext, &scales
        ));
    }

    /// 符号条件違反の疑似証書を拒否: dy = (-1, 1) は Aᵀy = 0・bᵀy < 0 を満たして
    /// 見えても Farkas 証書ではない (検出器は符号を検査しない = 独立検証の要点)。
    #[test]
    fn verify_farkas_rejects_negative_multiplier() {
        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 1).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0],
            a,
            vec![0.0, -1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![-1.0, 1.0];
        assert!(!verify_infeasible_farkas(
            &dy, &a_ext, &b_ext, &is_eq_ext, &scales
        ));
    }

    /// PR #66 レビュー (P1) 反例 a: global max(·‖Q‖行和) 基準では diag(1e10,1) の
    /// 無関係な 1e10 が dx=e₂ の平坦性 tolerance を 100 へ緩め、曲率 1 を持つ
    /// 方向が ray と誤認証される (min 0.5xᵀQx - x₂, x₁=0 は x₂*=1 で有限最小)。
    /// componentwise 行局所基準 (`dot_tol(‖Q_i‖∞, ‖dx‖₁)`) では行 2 の tol が 1e-8
    /// となり却下する。global 基準への revert で本テストは FAIL する sentinel。
    #[test]
    fn verify_ray_rejects_flatness_loosened_by_unrelated_huge_q_row() {
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1e10, 1.0], 2, 2).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            CscMatrix::new(0, 2),
            vec![],
            vec![(0.0, 0.0), (f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![0.0, 1.0];
        let ds = vec![0.0; a_ext.nrows()];
        assert!(
            !verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "column x2 has curvature 1 — e2 is not a recession direction; an unrelated \
             1e10 in row 1 must not loosen row 2's flatness tolerance"
        );
    }

    /// PR #66 レビュー (P1) 反例 b: global max(·‖A‖行和) 基準では diag(1e10,1) の
    /// 大係数が列 2 の停留残差 (Aᵀy)₂ = 1 を tol=100 で通し、実行可能系
    /// {1e10·x₁ ≤ 0, x₂ ≤ -1} (可行点 (0,-1)) が Infeasible と誤認証される。
    /// 列局所基準 (`dot_tol(‖A^j‖₁, ‖y‖₁)`) では列 2 の tol が 1e-8 で却下する。
    #[test]
    fn verify_farkas_rejects_stationarity_loosened_by_unrelated_huge_a_col() {
        let q = CscMatrix::new(2, 2);
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1e10, 1.0], 2, 2).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0, 0.0],
            a,
            vec![0.0, -1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![0.0, 1.0];
        assert!(
            !verify_infeasible_farkas(&dy, &a_ext, &b_ext, &is_eq_ext, &scales),
            "(Aᵀy)₂ = 1 is a real nonzero certificate residual — the unrelated 1e10 \
             in column 1 must not absorb it; (0,-1) is feasible"
        );
    }

    /// PR #66 round 2 review (P1-3) 反例: 検出器の平坦性残差に正則化項 (Q+ρI)·dx を
    /// 織り込むと、Q の厳密ゼロ行では componentwise tol = 1e-8 × ‖Q_i‖∞ × ‖dx‖₁ =
    /// **ちょうど 0** なのに、織り込み項 ρ·dx が IPPMM の ρ 床 (≥1e-14) で常に 0 を
    /// 超え、真の nullspace 方向が検出器を通過して検証器に一切届かない
    /// (旧絶対閾値 1e-8 では ρ<1e-8 で受理されていた)。
    ///
    /// Q=diag(1,0), c=(0,-1)、x₁=0 (両側不等式)、x₂ 自由は真に unbounded
    /// (dx=e₂ が厳密 nullspace の退行方向)。平坦性を元の Q で評価する修正では
    /// 検出器 fire → 検証器 (生 Q 基準) 認証の双方が成立する。
    /// 修正前のビルド (delta_p 織り込み) では検出器 assert が FAIL する sentinel。
    #[test]
    fn verify_ray_accepts_exact_nullspace_direction_under_regularization() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.0_f64], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 2).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            a,
            vec![0.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![0.0, 1.0];
        let dy = vec![0.0; a_ext.nrows()];
        assert_eq!(
            check_infeasible_or_unbounded(
                &dx,
                &dy,
                &problem,
                &a_ext,
                2,
                a_ext.nrows(),
                10,
                &scales,
            ),
            Some(SolveStatus::Unbounded),
            "e2 spans the exact nullspace of Q — the ρ (>= 1e-14) regularization artifact \
             must not veto it on the zero-Q row whose local tolerance is exactly 0"
        );
        let ds = vec![0.0; a_ext.nrows()];
        assert!(
            verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "verify_unbounded_ray evaluates raw Q and must certify the strict nullspace ray"
        );
    }

    /// PR #66 round 3 review (P2) 反例: 検出器の後退実行可能性検査が
    /// `|a_i·dx| >= tol` で棄却するため、係数が恒等的にゼロの原制約行 (0=0 行)
    /// では残差 0 と tolerance `1e-8×0×‖dx‖₁ = 0` が `0 >= 0` で棄却経路に乗り、
    /// unboundedness 証明の検証到達を全て拒否する (旧絶対閾値 `|a_i·dx| < 1e-8`
    /// は受理していた)。exact zero residual は zero tolerance を満たす
    /// (厳密超過のみ棄却) こと。
    ///
    /// 系: min -x₂ s.t. x₁=0 (両側不等式) + 0=0 行、変数自由。厳密後退方向
    /// dx=(0,1) は行 1・2・3 すべてで残差 0。修正前ビルドでは検出器 assert が
    /// FAIL する sentinel。
    #[test]
    fn verify_ray_accepts_unbounded_with_identically_zero_constraint_row() {
        let q = CscMatrix::new(2, 2);
        // rows: x₁ ≤ 0, -x₁ ≤ 0, [0 = 0] (第 3 行は係数・RHS とも恒等的にゼロ)
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 3, 2).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            a,
            vec![0.0, 0.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![0.0, 1.0];
        let dy = vec![0.0; a_ext.nrows()];
        assert_eq!(
            check_infeasible_or_unbounded(
                &dx,
                &dy,
                &problem,
                &a_ext,
                3,
                a_ext.nrows(),
                10,
                &scales
            ),
            Some(SolveStatus::Unbounded),
            "an identically zero constraint row leaves an exact zero residual against an \
             exactly zero local tolerance — equality with tolerance must not be a violation"
        );
        let ds = vec![0.0; a_ext.nrows()];
        assert!(
            verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "verify_unbounded_ray uses strict exceed comparison and must certify (0,1)"
        );
    }

    /// PR #66 round 4 regression sentinel: 空疎行マスクを「係数ゼロ・RHS ≥ 0」で
    /// 符号検査から外すと、Farkas **厳密性**は `b_i·dy_i` を依然加算するため、
    /// `0·x ≤ 5` (b>0) + `x₁ ≤ 0` の実行可能系に dy=[-1,0] が偽証書となる
    /// (符号: マスクで自由化、停留: ゼロ行は無寄与、厳密性: b·dy = -5 < -5e-8)。
    /// 符号自由化は厳密性寄与 `b_i·dy_i` が恒ゼロのとき (b_i = 0) のみに限る。
    /// Round 3 マスクへ revert すると本テストは FAIL する (HEAD 実測済み)。
    #[test]
    fn verify_farkas_rejects_sign_free_vacuous_row_with_positive_rhs() {
        let q = CscMatrix::new(1, 1);
        let a = CscMatrix::from_triplets(&[1], &[0], &[1.0], 2, 1).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0],
            a,
            vec![5.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![-1.0, 0.0];
        assert!(
            !verify_infeasible_farkas(&dy, &a_ext, &b_ext, &is_eq_ext, &scales),
            "dy = [-1, 0] on {{0·x ≤ 5, x₁ ≤ 0}} is a false certificate: the vacuous row's              strictness contribution b_i·dy_i = -5 is nonzero, so its multiplier sign must              not be freed by the row-vacuity mask"
        );
    }

    /// PR #66 round 4 regression sentinel: 空疎 **EQ** 行 `0·x = 5` (b ≠ 0) は
    /// 系自体を満たす点が存在せず、不等式のようなスラック修復論法 (s = b ≥ 0) が
    /// 存在しない。ray 検証の退行実行可能性から「係数ゼロ・RHS ≥ 0」でスキップ
    /// すると実行不能系に Unbounded を証明しうる。EQ 行は b == 0 のみ無害。
    /// Round 3 マスクへ revert すると本テストは FAIL する (HEAD 実測済み)。
    #[test]
    fn verify_ray_rejects_vacuous_eq_row_with_nonzero_rhs() {
        let q = CscMatrix::new(2, 2);
        let a = CscMatrix::from_triplets(&[1], &[0], &[1.0], 2, 2).unwrap();
        let problem = QpProblem::new_all_le(
            q,
            vec![0.0, -1.0],
            a.clone(),
            vec![0.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        // 拡張系を手作成: 行 0 = 空疎 EQ `0·x = 5`、行 1 = `x₁ ≤ 0` (実行可能性の装い)。
        let a_ext = a;
        let b_ext = vec![5.0, 0.0];
        let is_eq_ext = vec![true, false];
        let scales = DetectionScales::compute(&problem, &a_ext, &b_ext);
        let dx = vec![0.0, 1.0];
        let ds = vec![0.0; 2];
        assert!(
            !verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "an unsatisfiable vacuous EQ row (0·x = 5) must block any unboundedness              certificate over the same system"
        );
    }

    /// PR #66 Codex P1 反例: `min -x, 0·x ≤ 0, x ≤ 1` は有界 (x* = 1)。dx=1 は上限を
    /// 突き破るのに、空疎行の ds = 1e10 が ‖ds‖₁ 経由で符号 tol を 100 超へ吊り上げ
    /// 上限スラックの ds = -1 を免除していた。tol は検査対象行のみで計算する。
    #[test]
    fn verify_ray_rejects_slack_noise_on_vacuous_row_excusing_bound_exit() {
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.0],
            CscMatrix::new(1, 1),
            vec![0.0],
            vec![(f64::NEG_INFINITY, 1.0)],
        )
        .unwrap();
        let (a_ext, b_ext, mut is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![1.0];
        let dy = vec![0.0; a_ext.nrows()];
        assert_eq!(
            check_infeasible_or_unbounded(&dx, &dy, &problem, &a_ext, 1, 2, 10, &scales),
            Some(SolveStatus::Unbounded),
            "the detector ignores bound rows, so the verifier is the only gate here"
        );
        let ds = vec![1e10, -1.0];
        assert!(
            !verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "noise on the unchecked 0·x ≤ 0 row must not excuse leaving x ≤ 1"
        );
        is_eq_ext[0] = true;
        assert!(
            !verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "noise on the unchecked 0·x = 0 row must not excuse leaving x ≤ 1"
        );
    }

    /// 同じ系で符号でなく残差側の免除経路: ds = [1e10, 0] は上限行に残差 1 を残すが
    /// (`a·dx + ds = 1`)、空疎行の ds が残差 tol にも 100 を足すため通過していた。
    #[test]
    fn verify_ray_rejects_slack_noise_on_vacuous_row_excusing_residual() {
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.0],
            CscMatrix::new(1, 1),
            vec![0.0],
            vec![(f64::NEG_INFINITY, 1.0)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let ds = vec![1e10, 0.0];
        assert!(
            !verify_unbounded_ray(&[1.0], &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "row x ≤ 1 keeps residual 1 — noise on the vacuous row must not absorb it"
        );
    }

    /// 真 ray は空疎行のノイズがあっても証明され続ける (除外が検査へ波及しない)。
    #[test]
    fn verify_ray_accepts_true_ray_with_slack_noise_on_vacuous_row() {
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 3, 2).unwrap();
        let problem = QpProblem::new_all_le(
            CscMatrix::new(2, 2),
            vec![0.0, -1.0],
            a,
            vec![0.0, 0.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let ds = vec![0.0, 0.0, 1e10];
        assert!(verify_unbounded_ray(
            &[0.0, 1.0],
            &ds,
            &problem,
            &a_ext,
            &b_ext,
            &is_eq_ext,
            &scales
        ));
    }

    /// 実行可能系 {0·x ≤ 0, x ≤ -1, 1e6·x ≤ 0} (x = -1 が可行) への偽証書:
    /// y₃ = -1e-6 < 0 は `bᵀy = s₂y₂ + s₃y₃ = -1` を作る真の符号違反だが、空疎行の
    /// dy = 1e4 が符号 tol を 1e-4 へ吊り上げて免除していた。
    #[test]
    fn verify_farkas_rejects_multiplier_noise_on_vacuous_row_excusing_sign_violation() {
        let a = CscMatrix::from_triplets(&[1, 2], &[0, 0], &[1.0, 1e6], 3, 1).unwrap();
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![0.0],
            a,
            vec![0.0, -1.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![1e4, 1.0, -1e-6];
        assert!(
            !verify_infeasible_farkas(&dy, &a_ext, &b_ext, &is_eq_ext, &scales),
            "x = -1 is feasible — noise on the 0·x ≤ 0 row must not excuse y₃ < 0"
        );
    }

    /// 実行可能系 {0·x ≤ 0, -x ≤ -1, 1e6·x - z ≤ 0} ((x, z) = (1, 1e6) が可行) への
    /// 偽証書: 列 x の停留残差 (Aᵀy)ₓ = -1 が、空疎行の dy = 1e3 による列 tol 10 で
    /// 素通りしていた。厳密性 tol は ‖b‖₁ = 1 基準で 1e-5 に留まるので落ちない。
    #[test]
    fn verify_farkas_rejects_multiplier_noise_on_vacuous_row_excusing_stationarity() {
        let a = CscMatrix::from_triplets(&[1, 2, 2], &[0, 0, 1], &[-1.0, 1e6, -1.0], 3, 2).unwrap();
        let problem = QpProblem::new_all_le(
            CscMatrix::new(2, 2),
            vec![0.0, 0.0],
            a,
            vec![0.0, -1.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![1e3, 1.0, 0.0];
        assert!(
            !verify_infeasible_farkas(&dy, &a_ext, &b_ext, &is_eq_ext, &scales),
            "(Aᵀy)ₓ = -1 is a real residual — noise on the 0·x ≤ 0 row must not absorb it"
        );
    }

    /// 実行可能系 {0·x ≤ 0, x ≤ 1, -x ≤ 0} で、検査対象行の dy は 1e-9 のみ。空疎行の
    /// dy = 1e-3 が最小方向ノルム判定を通し、符号 tol の床 1e-8 が負の乗数を無検査に
    /// していた。tol だけ直して判定を全成分のまま残すとこの経路は開いたままになる。
    #[test]
    fn verify_farkas_rejects_direction_carried_only_by_vacuous_noise() {
        let a = CscMatrix::from_triplets(&[1, 2], &[0, 0], &[1.0, -1.0], 3, 1).unwrap();
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![0.0],
            a,
            vec![0.0, 1.0, 0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![1e-3, -1e-9, -1e-9];
        assert!(
            !verify_infeasible_farkas(&dy, &a_ext, &b_ext, &is_eq_ext, &scales),
            "x = 0 is feasible — vacuous noise must not satisfy the minimum-norm gate"
        );
    }

    /// liveness: 実行不能系 {0·x ≤ 0, x ≤ 0, -x ≤ -1} の真の証書 y = (·, 1, 1) が、
    /// 空疎行の dy = 1e12 で厳密性 tol 1e4 に埋もれて棄却されていた。
    #[test]
    fn verify_farkas_accepts_true_certificate_with_multiplier_noise_on_vacuous_row() {
        let a = CscMatrix::from_triplets(&[1, 2], &[0, 0], &[1.0, -1.0], 3, 1).unwrap();
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![0.0],
            a,
            vec![0.0, 0.0, -1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dy = vec![1e12, 1.0, 1.0];
        assert!(
            verify_infeasible_farkas(&dy, &a_ext, &b_ext, &is_eq_ext, &scales),
            "bᵀy = -1 with Aᵀy = 0 is a valid certificate whatever the vacuous row carries"
        );
    }

    /// #69: `0·x ≤ -1` のスラックは全実行可能点で s = b < 0 となり、系に実行可能点が
    /// 存在しない。dx=1, ds=[0, 1] は x ≥ 0 行を含む他の全条件を満たすため、行自体を
    /// 棄却する必要がある。
    #[test]
    fn verify_ray_rejects_zero_row_with_negative_rhs() {
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.0],
            CscMatrix::new(1, 1),
            vec![-1.0],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let ds = vec![0.0, 1.0];
        assert!(
            !verify_unbounded_ray(&[1.0], &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "0·x ≤ -1 has no feasible point, so no ray can prove unboundedness"
        );
    }

    /// 上と b の値だけが異なる `0·x ≤ 0` は実行可能で ray を阻まない。
    #[test]
    fn verify_ray_accepts_zero_row_with_zero_rhs_next_to_bound() {
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.0],
            CscMatrix::new(1, 1),
            vec![0.0],
            vec![(0.0, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let ds = vec![0.0, 1.0];
        assert!(verify_unbounded_ray(
            &[1.0],
            &ds,
            &problem,
            &a_ext,
            &b_ext,
            &is_eq_ext,
            &scales
        ));
    }

    /// 全行が恒ゼロの系は a_ext が 0 行に落ちる (#68) ため ds の長さと行数が一致しない。
    /// tol 用ノルムは検査ループと同じ行範囲で計算し、マスクを範囲外参照しない。
    #[test]
    fn verify_ray_scans_only_rows_present_in_extended_matrix() {
        let problem = QpProblem::new_all_le(
            CscMatrix::new(1, 1),
            vec![-1.0],
            CscMatrix::new(1, 1),
            vec![0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        assert!(verify_unbounded_ray(
            &[1.0],
            &[0.0],
            &problem,
            &a_ext,
            &b_ext,
            &is_eq_ext,
            &scales
        ));
    }

    /// P1 反例インスタンス (Codex PR #71 P1): Q = [[1,-1],[-1,1+1e-9]]、
    /// c = (-1e-7,-1e-7)、x1-x2 = 0 (Eq)、自由境界。手計算オラクル: 実行可能
    /// 直線 x=(s,s) 上で obj = 5e-10·s² - 2e-7·s、唯一の最小点 s*=200、
    /// obj* = -2e-5 → **有界**。方向 dx=(1,1) は Q·dx = (0, 1e-9) が平坦性
    /// tol 1e-8·1·2 = 2e-8 を通り、cᵀdx = -2e-7 < 0 も満たすため、曲率検査が
    /// 無い検証器は ray と誤受理した (台帳 /tmp/opencode/codex_p1_probe)。
    fn p1_instance(eps_diag: f64) -> QpProblem {
        use crate::problem::ConstraintType;
        let q = CscMatrix::from_triplets(
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, -1.0, -1.0, 1.0 + eps_diag],
            2,
            2,
        )
        .unwrap();
        QpProblem::new(
            q,
            vec![-1e-7, -1e-7],
            CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, -1.0], 1, 2).unwrap(),
            vec![0.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
            vec![ConstraintType::Eq],
        )
        .unwrap()
    }

    /// 条件 5 (非正曲率) の棄却側: dx=(1,1) の曲率は +1.000000082740371e-9 で
    /// 機械精度スラック 256·u·Σ ≈ 2.3e-13 の約 4400 倍。平坦性・降下・退行実行
    /// 可能性はすべて通すため、この検査のみが偽 ray を棄却する sentinel。
    /// 曲率検査の revert で FAIL。
    #[test]
    fn verify_ray_rejects_positive_curvature_on_flat_tolerated_pd_direction() {
        let problem = p1_instance(1e-9);
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![1.0, 1.0];
        let ds = vec![0.0; a_ext.nrows()];
        assert!(
            !verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "dx=(1,1) has curvature +1e-9 > 0 on a hand-proved bounded instance; \
             accepting it certifies Unbounded for a problem with optimum -2e-5"
        );
    }

    /// 条件 5 の受理側境界: 対角を 1e-9 でなくちょうど 1.0 にした同一形状
    /// (Q = [[1,-1],[-1,1]]、rank-1 PSD) では dx=(1,1) が Q の厳密 nullspace で、
    /// 曲率はビット単位ちょうど 0.0。obj = -2e-7·s は真に非有界なので検証器は
    /// 受理しなければならない (U1 と同型の正当 ray。機械精度スラックがあっても
    /// 正当 ray を棄却しないことの回帰防止)。
    #[test]
    fn verify_ray_accepts_exact_zero_curvature_nullspace_ray() {
        let problem = p1_instance(0.0);
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        let dx = vec![1.0, 1.0];
        let ds = vec![0.0; a_ext.nrows()];
        assert!(
            verify_unbounded_ray(&dx, &ds, &problem, &a_ext, &b_ext, &is_eq_ext, &scales),
            "exact nullspace direction of rank-1 PSD Q has curvature 0.0 bitwise; \
             the curvature condition must not reject true recession rays"
        );
    }

    /// U1 型 (min -x₂ s.t. x₁ = 1、自由境界) を手計算オラクルに使う:
    /// x=(1,t) が実行可能集合、x=(0,0) は等式行を 1.0 (= tol ~2e-8 の 5e7 倍)
    /// 違反する。
    fn u1_eq_problem() -> QpProblem {
        use crate::problem::ConstraintType;
        QpProblem::new(
            CscMatrix::new(2, 2),
            vec![0.0, -1.0],
            CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap(),
            vec![1.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
            vec![ConstraintType::Eq],
        )
        .unwrap()
    }

    /// 基点実行可能性検査の受理側: 等式上の点 (1,-5) と、不等式の深い内点
    /// (x₁ ≤ 10 に対する x=0、violation = -10 < 0) は通過する。後者は
    /// 「スラックが残せる」実行可能性の定義そのもの (violation 側のみ検査)。
    #[test]
    fn base_point_feasible_accepts_feasible_and_interior_points() {
        let problem = u1_eq_problem();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        assert!(base_point_primal_feasible(
            &[1.0, -5.0],
            &a_ext,
            &b_ext,
            &is_eq_ext,
            &scales
        ));
        let boxed = QpProblem::new_all_le(
            CscMatrix::new(2, 2),
            vec![0.0, -1.0],
            CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 2).unwrap(),
            vec![10.0],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&boxed);
        assert!(base_point_primal_feasible(
            &[0.0, 0.0],
            &a_ext,
            &b_ext,
            &is_eq_ext,
            &scales
        ));
    }

    /// 基点実行可能性検査の棄却側 (手計算オラクル): 等式 x₁ = 1 に対する
    /// x=(0,0) は違反 1.0 ≫ 後方誤差境界 tol ≤ 1e-8·(1·0+1)+… ~2e-8 で棄却。
    /// 上側境界 x₁ ≤ 2 に対する x=(3,0) も違反 1.0 で棄却 (境界行も拡張系の
    /// 行として一様に検査されることの確認)。revert (ゲート除去) では ray
    /// ペイロードがこれらの基点を「実行可能」として公開する (P1-A)。
    #[test]
    fn base_point_feasible_rejects_eq_and_bound_violations() {
        let problem = u1_eq_problem();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&problem);
        assert!(
            !base_point_primal_feasible(&[0.0, 0.0], &a_ext, &b_ext, &is_eq_ext, &scales),
            "x=(0,0) violates x1=1 by 1.0, far beyond the backward-error tol"
        );
        let bounded = QpProblem::new(
            CscMatrix::new(2, 2),
            vec![0.0, -1.0],
            CscMatrix::new(0, 2),
            vec![],
            vec![(f64::NEG_INFINITY, 2.0), (f64::NEG_INFINITY, f64::INFINITY)],
            vec![],
        )
        .unwrap();
        let (a_ext, b_ext, is_eq_ext, scales) = lp_like(&bounded);
        assert!(
            a_ext.nrows() >= 1,
            "upper bound must enter the extended rows"
        );
        assert!(
            !base_point_primal_feasible(&[3.0, 0.0], &a_ext, &b_ext, &is_eq_ext, &scales),
            "x1=3 exceeds the upper bound 2 by 1.0 — a base point outside the \
             bounds must not be published as a feasible ray base"
        );
    }
}
