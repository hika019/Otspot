//! α-BB lower bound (Maranas-Floudas 1995, Phase 4 非凸 QP 大域最適化)。
//!
//! `L(x; α, l, u) = f(x) + α Σ_i (x_i − l_i)(x_i − u_i)` は box 上で `L ≤ f`、
//! corner で `L = f`。`2α ≥ −λ_min(Q)` を満たせば `∇²L = Q + 2α·I` PSD で
//! convex underestimator となる。凸化 QP に既存 IpPMM をそのまま適用し、obj 値が
//! box 上 lb となる。
//!
//! α は raw Gershgorin (`α = δ/2`, `δ s.t. Q+δI` PSD) で計算。LDL^T 経路は不要 OH。
//! 半無限 box (l_i or u_i = ±∞) は underestimator が `-∞` まで落ち得るため `None`
//! を返し、caller は interval lb / `-∞` に fall back する。

use std::collections::BTreeMap;
use std::time::Instant;

use crate::options::SolverOptions;
use crate::problem::SolverResult;
use crate::qp::problem::QpProblem;
use otspot_num::sparse::CscMatrix;
use twofloat::TwoFloat;

use super::bound::{
    add_err_up, all_bounds_finite, certified_convex_qp_dual_lower_bound, dd_sum_err, dd_upper_f64,
    mul_err_up, safe_dd_mul, MIN_SUBNORMAL,
};

/// Outward ULP safety factor applied to diagonal addition rounding so
/// `fl(Q[j,j] + 2α) >= Σ_{k≠j} |Q[j,k]|` holds in exact arithmetic.
const GERSHGORIN_DIAG_ADD_ULPS: f64 = 4.0;

/// α-BB underestimator `Q + 2α·I` が PSD となる最小 α を double-double Gershgorin で取得。
///
/// 全行で厳密に `Q[j,j] >= R_j` を満たせば `0.0` を返す。1 行でも超過があれば
/// double-double で外向き上界を算出し、`fl(Q[j,j] + 2α)` の丸め落ち分も上乗せして
/// `Q_sym + 2α·I ⪰ 0` を厳密保証する。
pub(crate) fn gershgorin_alpha(q: &CscMatrix) -> f64 {
    let n = q.nrows();
    if n == 0 {
        return 0.0;
    }
    let mut diag = vec![0.0_f64; n];
    let mut canonical: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for col in 0..n {
        for k in q.col_ptr()[col]..q.col_ptr()[col + 1] {
            let row = q.row_ind()[k];
            let val = q.values()[k];
            if !val.is_finite() {
                return f64::INFINITY;
            }
            if row == col {
                diag[col] = val;
            } else {
                let key = if row < col { (row, col) } else { (col, row) };
                let abs_val = val.abs();
                let entry = canonical.entry(key).or_insert(0.0);
                if abs_val > *entry {
                    *entry = abs_val;
                }
            }
        }
    }
    let mut row_dd = vec![TwoFloat::from(0.0); n];
    let mut row_cnt = vec![0usize; n];
    for ((i, j), abs_val) in canonical {
        if abs_val == 0.0 {
            continue;
        }
        row_dd[i] += TwoFloat::from(abs_val);
        row_cnt[i] += 1;
        row_dd[j] += TwoFloat::from(abs_val);
        row_cnt[j] += 1;
        if !row_dd[i].is_valid() || !row_dd[j].is_valid() {
            return f64::INFINITY;
        }
    }
    let mut max_shift = 0.0_f64;
    for j in 0..n {
        let need_dd = if row_cnt[j] <= 1 {
            TwoFloat::new_sub(row_dd[j].hi(), diag[j])
        } else {
            row_dd[j] - TwoFloat::from(diag[j])
        };
        if !need_dd.is_valid() {
            return f64::INFINITY;
        }
        let err = if row_cnt[j] <= 1 {
            0.0
        } else {
            dd_sum_err(row_cnt[j] + 1, add_err_up(row_dd[j].hi(), diag[j].abs()))
        };
        let Some(upper) = dd_upper_f64(need_dd, err) else {
            return f64::INFINITY;
        };
        if upper > 0.0 {
            let diag_pad = mul_err_up(
                GERSHGORIN_DIAG_ADD_ULPS * f64::EPSILON,
                add_err_up(diag[j].abs(), upper),
            );
            let padded = add_err_up(upper, diag_pad);
            if !padded.is_finite() {
                return f64::INFINITY;
            }
            max_shift = max_shift.max(padded);
        }
    }
    if max_shift <= 0.0 {
        return 0.0;
    }
    let alpha = (0.5 * max_shift).next_up();
    if alpha.is_finite() && (2.0 * alpha).is_finite() {
        alpha
    } else {
        f64::INFINITY
    }
}

/// `Q` の対角に `value` を加えた新しい CSC を `DROP_TOL` フィルタなしで直接構築する。
///
/// 対角加算や既存成分が非有限になった場合は `None` を返す (panic しない)。
fn try_add_scalar_to_diagonal(q: &CscMatrix, value: f64) -> Option<CscMatrix> {
    if !value.is_finite() {
        return None;
    }
    let n = q.nrows();
    debug_assert_eq!(q.nrows(), q.ncols(), "Q must be square");
    let mut col_ptr = Vec::with_capacity(n + 1);
    let mut row_ind = Vec::with_capacity(q.values().len() + n);
    let mut values = Vec::with_capacity(q.values().len() + n);
    col_ptr.push(0);
    for col in 0..n {
        let mut diag_inserted = false;
        for k in q.col_ptr()[col]..q.col_ptr()[col + 1] {
            let row = q.row_ind()[k];
            let val = q.values()[k];
            if !val.is_finite() {
                return None;
            }
            if !diag_inserted && row > col {
                if value != 0.0 {
                    row_ind.push(col);
                    values.push(value);
                }
                diag_inserted = true;
            }
            if row == col {
                let sum = val + value;
                if !sum.is_finite() {
                    return None;
                }
                if sum != 0.0 {
                    row_ind.push(col);
                    values.push(sum);
                }
                diag_inserted = true;
            } else if val != 0.0 {
                row_ind.push(row);
                values.push(val);
            }
        }
        if !diag_inserted && value != 0.0 {
            row_ind.push(col);
            values.push(value);
        }
        col_ptr.push(row_ind.len());
    }
    Some(CscMatrix::from_raw_parts(n, n, col_ptr, row_ind, values))
}

#[cfg(test)]
fn add_scalar_to_diagonal(q: &CscMatrix, value: f64) -> CscMatrix {
    try_add_scalar_to_diagonal(q, value).expect("exact diag add")
}

/// 元の対角成分 `Q[j, j]` を取得 (格納なしなら 0.0)。
fn diag_entry(q: &CscMatrix, j: usize) -> f64 {
    for k in q.col_ptr()[j]..q.col_ptr()[j + 1] {
        if q.row_ind()[k] == j {
            return q.values()[k];
        }
    }
    0.0
}

/// α-BB underestimator 凸化問題を DD 精度で構築し、`(sub, residual_offset_dd, model_err)`
/// を返す。
///
/// `L(x) = 0.5 x'(Q + 2α·I)x + (c − α(l+u))' x + (obj_offset + α Σ l_i u_i)`。
/// 係数・対角・オフセットの `f64` 格納丸め誤差を box 全体の上界 `model_err` として
/// 上向き丸めで追跡し、非有限や検証失敗時は `None` を返す。
fn try_build_convex_relaxation(
    problem: &QpProblem,
    node_bounds: &[(f64, f64)],
    alpha: f64,
) -> Option<(QpProblem, TwoFloat, f64)> {
    let n = problem.num_vars;
    debug_assert_eq!(node_bounds.len(), n);
    let two_alpha = 2.0 * alpha;
    if !two_alpha.is_finite() || !problem.obj_offset.is_finite() {
        return None;
    }

    let q_sub = try_add_scalar_to_diagonal(&problem.q, two_alpha)?;
    let mut sub = problem.clone();
    sub.q = q_sub;
    let mut off_dd = TwoFloat::from(problem.obj_offset);
    let mut off_abs = problem.obj_offset.abs();
    let mut off_extra = 0.0_f64;
    let mut model_err = 0.0_f64;

    for i in 0..n {
        let (l, u) = node_bounds[i];
        if l > u {
            return None;
        }
        let x_max = l.abs().max(u.abs());

        // 対角格納丸め誤差: |fl(Q[i,i] + 2α) − (Q[i,i] + 2α)| * 0.5 * max(l², u²).
        let q_ii = diag_entry(&problem.q, i);
        let q_sum_dd = TwoFloat::new_add(q_ii, two_alpha);
        if !q_sum_dd.is_valid() {
            return None;
        }
        let diag_discrep = q_sum_dd.lo().abs();
        let x2_max = mul_err_up(x_max, x_max);
        if !x2_max.is_finite() {
            return None;
        }
        model_err = add_err_up(model_err, mul_err_up(0.5, mul_err_up(diag_discrep, x2_max)));

        // 線形項 c_sub[i] = c[i] − α·l − α·u を DD で評価し f64 格納誤差を追跡。
        let (al, e_al) = safe_dd_mul(alpha, l)?;
        let (au, e_au) = safe_dd_mul(alpha, u)?;
        let c_dd = TwoFloat::from(problem.c[i]) - al - au;
        if !c_dd.is_valid() {
            return None;
        }
        let c_f64 = f64::from(c_dd);
        if !c_f64.is_finite() {
            return None;
        }
        sub.c[i] = c_f64;
        let c_abs = add_err_up(add_err_up(problem.c[i].abs(), al.hi().abs()), au.hi().abs());
        let c_trunc = (c_dd - TwoFloat::from(c_f64)).hi().abs();
        let c_discrep = add_err_up(
            add_err_up(c_trunc, add_err_up(e_al, e_au)),
            dd_sum_err(3, c_abs),
        );
        model_err = add_err_up(model_err, mul_err_up(c_discrep, x_max));

        // 定数オフセット α·l·u を DD で累積。
        let (lu, e_lu) = safe_dd_mul(l, u)?;
        let alu = TwoFloat::from(alpha) * lu;
        if !alu.is_valid() {
            return None;
        }
        off_dd += alu;
        off_abs = add_err_up(off_abs, alu.hi().abs());
        let alu_dd_err = if alpha == 0.0 || lu == TwoFloat::from(0.0) {
            0.0
        } else {
            add_err_up(dd_sum_err(1, alu.hi().abs()), MIN_SUBNORMAL)
        };
        off_extra = add_err_up(
            off_extra,
            add_err_up(mul_err_up(alpha.abs(), e_lu), alu_dd_err),
        );
        if !off_dd.is_valid()
            || !off_abs.is_finite()
            || !off_extra.is_finite()
            || !model_err.is_finite()
        {
            return None;
        }
    }

    let off_f64 = f64::from(off_dd);
    if !off_f64.is_finite() {
        return None;
    }
    let residual_off_dd = off_dd - TwoFloat::from(off_f64);
    let total_model_err = add_err_up(add_err_up(model_err, off_extra), dd_sum_err(n + 1, off_abs));
    if !residual_off_dd.is_valid() || !total_model_err.is_finite() {
        return None;
    }

    sub.obj_offset = off_f64;
    sub.bounds = node_bounds.to_vec();
    if sub.validate().is_err() {
        return None;
    }
    Some((sub, residual_off_dd, total_model_err))
}

#[cfg(test)]
fn build_convex_relaxation(
    problem: &QpProblem,
    node_bounds: &[(f64, f64)],
    alpha: f64,
) -> QpProblem {
    try_build_convex_relaxation(problem, node_bounds, alpha)
        .expect("test convex relaxation must be finite and valid")
        .0
}

/// α-BB lower bound on the given box。
///
/// 戻り値 `Some((lb, warm))`: convex relaxation が `Optimal` かつ `Q_sub ⪰ 0` と
/// 双対下界が有限に認証できた場合、`lb` は元問題の certified lower bound。
/// 戻り値 `None`: semi-infinite box / QCQP / α=0 or 非有限 / `Q_sub` 非 PSD /
/// relaxation 構築失敗 / convex solve 非最適 / 双対認証不能の場合。
pub(crate) fn alpha_bb_lower_bound(
    problem: &QpProblem,
    node_bounds: &[(f64, f64)],
    alpha: f64,
    base_opts: &SolverOptions,
    deadline: Option<Instant>,
    warm_start: Option<crate::options::QpWarmStart>,
) -> Option<(f64, Option<crate::options::QpWarmStart>)> {
    if problem.has_qcqp_constraints() || !alpha.is_finite() || alpha <= 0.0 {
        return None;
    }
    if !all_bounds_finite(node_bounds) {
        return None;
    }
    let (sub, residual_off_dd, model_err) =
        try_build_convex_relaxation(problem, node_bounds, alpha)?;
    if gershgorin_alpha(&sub.q) > 0.0 {
        return None;
    }
    let mut opts = base_opts.clone();
    opts.multistart = None;
    opts.global_optimization = None;
    opts.warm_start = None;
    opts.warm_start_qp = warm_start.map(|mut ws| {
        for (xi, &(lb, ub)) in ws.x.iter_mut().zip(node_bounds.iter()) {
            *xi = xi.clamp(lb, ub);
        }
        ws
    });
    opts.warm_start_lp = None;
    opts.deadline = deadline;
    let res: SolverResult = crate::qp::solve_qp_with(&sub, &opts);
    let lb = certified_convex_qp_dual_lower_bound(&sub, &res, residual_off_dd, model_err)?;
    let warm_out = if res.solution.is_empty() {
        None
    } else {
        Some(crate::options::QpWarmStart {
            x: res.solution.clone(),
            y: res.dual_solution.clone(),
            mu: res
                .final_residuals
                .map(|(_, _, g)| g)
                .unwrap_or(1e-6)
                .max(1e-10),
        })
    };
    Some((lb, warm_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::SolverOptions;
    use crate::problem::ConstraintType;
    use otspot_num::sparse::CscMatrix;

    fn build_problem(diag: &[f64], c: &[f64], bounds: Vec<(f64, f64)>) -> QpProblem {
        let n = diag.len();
        let rows: Vec<usize> = (0..n).collect();
        let cols: Vec<usize> = (0..n).collect();
        let q = CscMatrix::from_triplets(&rows, &cols, diag, n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        QpProblem::new(q, c.to_vec(), a, vec![], bounds, vec![]).unwrap()
    }

    #[test]
    fn gershgorin_alpha_zero_on_psd() {
        // Q = diag(2, 2) → PSD → α = 0
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[2.0, 2.0], 2, 2).unwrap();
        assert_eq!(gershgorin_alpha(&q), 0.0);
    }

    #[test]
    fn gershgorin_alpha_positive_on_concave_diag() {
        // Q = diag(-2, -2) → λ_min = -2 → δ = 2 → α = 1
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[-2.0, -2.0], 2, 2).unwrap();
        assert!((gershgorin_alpha(&q) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn gershgorin_alpha_covers_off_diag_full_symmetric() {
        // bilinear Q full-symmetric: [[0,1],[1,0]] → Gershgorin row sum = 1 → δ ≥ 1 → α ≥ 0.5
        let q = CscMatrix::from_triplets(&[0, 1], &[1, 0], &[1.0, 1.0], 2, 2).unwrap();
        let a = gershgorin_alpha(&q);
        assert!(a >= 0.5 - 1e-12, "alpha must be at least 0.5, got {a}");
    }

    #[test]
    fn add_scalar_to_diagonal_inserts_missing_diag() {
        // Q with no diag entries → adding 3.0 yields pure diag matrix
        let q = CscMatrix::from_triplets(&[], &[], &[], 2, 2).unwrap();
        let r = add_scalar_to_diagonal(&q, 3.0);
        assert_eq!(r.nnz(), 2);
        for col in 0..2 {
            let (ri, vi) = r.get_column(col).unwrap();
            assert_eq!(ri, &[col]);
            assert!((vi[0] - 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn add_scalar_to_diagonal_sums_existing_diag() {
        // Q diag=[1.0, 2.0]; add 5.0 → diag=[6.0, 7.0]
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 2.0], 2, 2).unwrap();
        let r = add_scalar_to_diagonal(&q, 5.0);
        let (_r0, v0) = r.get_column(0).unwrap();
        let (_r1, v1) = r.get_column(1).unwrap();
        assert!((v0[0] - 6.0).abs() < 1e-12);
        assert!((v1[0] - 7.0).abs() < 1e-12);
    }

    /// Evaluate L(x) = 0.5 x'Qx + c'x + offset using mat_vec_mul (storage agnostic).
    fn eval_obj(p: &QpProblem, x: &[f64]) -> f64 {
        let qx = p.q.mat_vec_mul(x).expect("mat_vec_mul");
        let xtqx: f64 = x.iter().zip(qx.iter()).map(|(xi, qxi)| xi * qxi).sum();
        let ctx: f64 = x.iter().zip(p.c.iter()).map(|(xi, ci)| xi * ci).sum();
        0.5 * xtqx + ctx + p.obj_offset
    }

    #[test]
    fn relaxation_matches_original_at_corners() {
        // f(x) = -x², box [-2, 2], corner x=2: f(2)=-4. L(2)=-4 because (x-l)(x-u)=0 at x=2.
        let problem = build_problem(&[-2.0], &[0.0], vec![(-2.0, 2.0)]);
        let alpha = gershgorin_alpha(&problem.q);
        assert!(alpha > 0.0);
        let sub = build_convex_relaxation(&problem, &problem.bounds, alpha);
        let f_orig = eval_obj(&problem, &[2.0]);
        let l_relax = eval_obj(&sub, &[2.0]);
        assert!(
            (l_relax - f_orig).abs() < 1e-9,
            "L at corner should equal f: f={f_orig}, L={l_relax}"
        );
        // Same on lower corner
        let f_lo = eval_obj(&problem, &[-2.0]);
        let l_lo = eval_obj(&sub, &[-2.0]);
        assert!(
            (l_lo - f_lo).abs() < 1e-9,
            "L at lower corner: f={f_lo}, L={l_lo}"
        );
    }

    #[test]
    fn relaxation_underestimates_strictly_in_interior() {
        // -x² on [-2, 2]: f(0) = 0. L(0) should be strictly negative.
        let problem = build_problem(&[-2.0], &[0.0], vec![(-2.0, 2.0)]);
        let alpha = gershgorin_alpha(&problem.q);
        let sub = build_convex_relaxation(&problem, &problem.bounds, alpha);
        let f_mid = eval_obj(&problem, &[0.0]);
        let l_mid = eval_obj(&sub, &[0.0]);
        assert!(
            l_mid <= f_mid + 1e-12,
            "L({{0}})={l_mid} must underestimate f({{0}})={f_mid}"
        );
        // For this concave -x², L(0) - f(0) = α*l*u = 1.0 * (-2) * 2 = -4
        assert!(
            (l_mid - f_mid - (-4.0)).abs() < 1e-9,
            "L(0)-f(0) should be -4, got {}",
            l_mid - f_mid
        );
    }

    #[test]
    fn alpha_bb_returns_none_for_infinite_box() {
        let problem = build_problem(&[-2.0], &[0.0], vec![(f64::NEG_INFINITY, 1.0)]);
        let alpha = 1.0;
        let opts = SolverOptions::default();
        assert!(
            alpha_bb_lower_bound(&problem, &problem.bounds, alpha, &opts, None, None).is_none()
        );
    }

    #[test]
    fn alpha_bb_returns_none_for_zero_alpha() {
        let problem = build_problem(&[2.0], &[0.0], vec![(-1.0, 1.0)]);
        let opts = SolverOptions::default();
        assert!(alpha_bb_lower_bound(&problem, &problem.bounds, 0.0, &opts, None, None).is_none());
    }

    #[test]
    fn alpha_bb_yields_finite_lb_for_concave_box() {
        // f = -x², box [-2, 2], global min = -4. α-BB lb ≤ -4 (valid lb) but tighter than -∞.
        let problem = build_problem(&[-2.0], &[0.0], vec![(-2.0, 2.0)]);
        let alpha = gershgorin_alpha(&problem.q);
        let opts = SolverOptions::default();
        let (lb, _) = alpha_bb_lower_bound(&problem, &problem.bounds, alpha, &opts, None, None)
            .expect("convex relaxation must solve on bounded concave 1d");
        assert!(lb.is_finite(), "lb must be finite, got {lb}");
        assert!(lb <= -4.0 + 1e-6, "lb must be ≤ global -4, got {lb}");
    }

    #[test]
    fn alpha_bb_lb_tightens_as_box_shrinks() {
        // 同じ凸化、box 縮小で lb は上がる (枝刈効果の数学的根拠)。
        let problem_wide = build_problem(&[-2.0], &[0.0], vec![(-2.0, 2.0)]);
        let alpha = gershgorin_alpha(&problem_wide.q);
        let opts = SolverOptions::default();
        let (lb_wide, _) =
            alpha_bb_lower_bound(&problem_wide, &[(-2.0, 2.0)], alpha, &opts, None, None)
                .expect("wide");
        let (lb_narrow, _) =
            alpha_bb_lower_bound(&problem_wide, &[(0.0, 1.0)], alpha, &opts, None, None)
                .expect("narrow");
        assert!(
            lb_narrow >= lb_wide - 1e-9,
            "narrow lb ({lb_narrow}) should not be worse than wide ({lb_wide})"
        );
    }

    #[test]
    fn alpha_bb_with_linear_eq_constraint() {
        // x+y=1, min -x²-y² with x,y in [0,1]: global = -1 at corner (1,0) or (0,1).
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[-2.0, -2.0], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let p = QpProblem::new(
            q,
            vec![0.0, 0.0],
            a,
            vec![1.0],
            vec![(0.0, 1.0); 2],
            vec![ConstraintType::Eq],
        )
        .unwrap();
        let alpha = gershgorin_alpha(&p.q);
        let opts = SolverOptions::default();
        let (lb, _) = alpha_bb_lower_bound(&p, &p.bounds, alpha, &opts, None, None)
            .expect("constrained α-BB must solve");
        assert!(
            lb.is_finite() && lb <= -1.0 + 1e-6,
            "lb must be ≤ -1 (global) and finite, got {lb}"
        );
    }

    #[test]
    fn alpha_bb_returns_warm_start_with_x_clamped_to_bounds() {
        // f = -x², box [-2, 2]: convex relaxation is feasible so warm start must be Some.
        // warm start x must lie within node_bounds after clamping.
        let problem = build_problem(&[-2.0], &[0.0], vec![(-2.0, 2.0)]);
        let node_bounds = vec![(-2.0_f64, 2.0_f64)];
        let alpha = gershgorin_alpha(&problem.q);
        assert!(alpha > 0.0, "alpha must be positive for concave Q");
        let opts = SolverOptions::default();
        let (lb, warm) = alpha_bb_lower_bound(&problem, &node_bounds, alpha, &opts, None, None)
            .expect("convex relaxation must solve on bounded concave 1d");
        assert!(lb.is_finite(), "lb must be finite");
        let ws = warm.expect("warm start must be Some when relaxation yields a solution");
        assert_eq!(ws.x.len(), 1, "warm start x must have 1 component");
        assert!(
            ws.x[0] >= node_bounds[0].0 - 1e-12,
            "warm start x[0]={} must be >= lb={}",
            ws.x[0],
            node_bounds[0].0
        );
        assert!(
            ws.x[0] <= node_bounds[0].1 + 1e-12,
            "warm start x[0]={} must be <= ub={}",
            ws.x[0],
            node_bounds[0].1
        );
    }

    #[test]
    fn alpha_bb_certified_dual_lb_underestimates_under_coarse_tolerance_and_large_offset() {
        use crate::options::Tolerance;

        // f(x, y) = -x^2 - 0.5*y^2 + 0.2*x*y - 0.3*x + 0.4*y + 1e6 on [-1.5, 2.0] x [-1.0, 1.5].
        // Q = [[-2.0, 0.2], [0.2, -1.0]] is negative definite, so global min is attained at a corner.
        let q =
            CscMatrix::from_triplets(&[0, 1, 0, 1], &[0, 0, 1, 1], &[-2.0, 0.2, 0.2, -1.0], 2, 2)
                .unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap();
        let mut problem = QpProblem::new(
            q,
            vec![-0.3, 0.4],
            a,
            vec![],
            vec![(-1.5, 2.0), (-1.0, 1.5)],
            vec![],
        )
        .unwrap();
        problem.obj_offset = 1.0e6;

        let eval = |x: f64, y: f64| -x * x - 0.5 * y * y + 0.2 * x * y - 0.3 * x + 0.4 * y + 1.0e6;
        let true_min = [(-1.5, -1.0), (-1.5, 1.5), (2.0, -1.0), (2.0, 1.5)]
            .into_iter()
            .map(|(x, y)| eval(x, y))
            .fold(f64::INFINITY, f64::min);

        let alpha = gershgorin_alpha(&problem.q);
        let opts = SolverOptions {
            tolerance: Some(Tolerance::Custom(1e-2)),
            ..SolverOptions::default()
        };
        let (lb, _) = alpha_bb_lower_bound(&problem, &problem.bounds, alpha, &opts, None, None)
            .expect("coarse-tolerance convex relaxation must certify a dual lower bound");
        assert!(
            lb <= true_min,
            "certified alpha-BB lb {lb} must not exceed true global min {true_min}"
        );
    }

    #[test]
    fn alpha_bb_overflow_box_returns_none_without_panic() {
        let problem = build_problem(&[-2.0], &[0.0], vec![(-1e200, 1e200)]);
        let alpha = gershgorin_alpha(&problem.q);
        let opts = SolverOptions::default();
        assert!(
            alpha_bb_lower_bound(&problem, &problem.bounds, alpha, &opts, None, None).is_none()
        );
    }

    #[test]
    fn gershgorin_alpha_guarantees_exact_diagonal_dominance_under_cancellation() {
        let off = -(1.0e15_f64 + 1.0);
        let q = CscMatrix::from_triplets(
            &[0, 1, 0, 1],
            &[0, 0, 1, 1],
            &[1.0e15, off, off, 1.0e15],
            2,
            2,
        )
        .unwrap();
        let alpha = gershgorin_alpha(&q);
        assert!(alpha.is_finite() && alpha > 0.0, "alpha={alpha}");
        let q_sub = try_add_scalar_to_diagonal(&q, 2.0 * alpha).expect("finite Q_sub");
        for i in 0..2 {
            let d = diag_entry(&q_sub, i);
            assert!(
                d >= off.abs(),
                "shifted diagonal Q_sub[{i},{i}]={d} must dominate |off|={}",
                off.abs()
            );
        }
    }

    #[test]
    fn gershgorin_alpha_detects_f64_absorbed_indefiniteness() {
        // diag = 1e16, off-diagonals = 1e16 and 0.5 => f64 fl(1e16 + 0.5) == 1e16,
        // hiding λ_min ≈ -0.5 in plain f64 Gershgorin.
        let q = CscMatrix::from_triplets(
            &[0, 1, 2, 0, 1, 0, 2],
            &[0, 0, 0, 1, 1, 2, 2],
            &[1.0e16, 1.0e16, 0.5, 1.0e16, 1.0e16, 0.5, 1.0e16],
            3,
            3,
        )
        .unwrap();
        let alpha = gershgorin_alpha(&q);
        assert!(
            alpha.is_finite() && alpha >= 0.25,
            "DD gershgorin_alpha must detect 0.5 deficit on 1e16 diagonal, got {alpha}"
        );
    }

    #[test]
    fn alpha_bb_preserves_drop_tol_off_diagonal_entries() {
        // Q = [[-2.0, -1e-15], [-1e-15, 0.0]] constructed via from_raw_parts.
        // At fixed point (1.0, 1e18): 0.5*(-2*1 - 2e-15*1e18) = -1.0 - 1000.0 = -1001.0.
        let q = CscMatrix::from_raw_parts(
            2,
            2,
            vec![0, 2, 3],
            vec![0, 1, 0],
            vec![-2.0, -1.0e-15, -1.0e-15],
        );
        let a = CscMatrix::new(0, 2);
        let problem = QpProblem::new(
            q,
            vec![0.0, 0.0],
            a,
            vec![],
            vec![(1.0, 1.0), (1.0e18, 1.0e18)],
            vec![],
        )
        .unwrap();
        let alpha = gershgorin_alpha(&problem.q);
        if let Some((lb, _)) = alpha_bb_lower_bound(
            &problem,
            &problem.bounds,
            alpha,
            &SolverOptions::default(),
            None,
            None,
        ) {
            assert!(
                lb <= -1001.0,
                "alpha-BB lb {lb} must not exceed exact objective -1001.0 (DROP_TOL regression)"
            );
        }
    }

    #[test]
    fn alpha_bb_subnormal_underflow_never_overestimates() {
        // f(x) = -1e307 * x^2 on [-1e-162, 1e-162] => exact global min = -1e-17.
        let problem = build_problem(&[-2.0e307], &[0.0], vec![(-1.0e-162, 1.0e-162)]);
        let alpha = gershgorin_alpha(&problem.q);
        if let Some((lb, _)) = alpha_bb_lower_bound(
            &problem,
            &problem.bounds,
            alpha,
            &SolverOptions::default(),
            None,
            None,
        ) {
            assert!(
                lb <= -1.0e-17,
                "alpha-BB subnormal underflow lb {lb} must not exceed exact -1e-17"
            );
        }
    }

    #[test]
    fn alpha_bb_rejects_insufficient_non_psd_alpha() {
        let problem = build_problem(&[-2.0], &[0.0], vec![(-1.0, 1.0)]);
        assert!(
            alpha_bb_lower_bound(
                &problem,
                &problem.bounds,
                0.25,
                &SolverOptions::default(),
                None,
                None,
            )
            .is_none(),
            "alpha=0.25 leaves Q + 2*alpha*I = -1.5 non-PSD and must be rejected"
        );
    }
}
