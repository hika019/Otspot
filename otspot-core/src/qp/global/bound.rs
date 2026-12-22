//! 下界 / 上界 計算 (Phase 3 spatial B&B)。
//!
//! 下界は interval arithmetic (各次元の値域から f の各項を独立に上下限化して和)。
//! `Ax = b` を無視するため緩いが box pruning には十分。上界は IPM 非凸 inertia
//! 補正で local solve、warm start で parent 解継承。
//!
//! `QpProblem::q` は full symmetric storage (両半 entry)、`mat_vec_mul` で literal
//! 解釈される。bound 計算も全 entry 走査で `0.5·v_ij` を累積する。

use crate::options::{QpWarmStart, SolverOptions};
use crate::problem::{ConstraintType, SolveStatus, SolverResult};
use crate::qp::problem::QpProblem;
use twofloat::TwoFloat;

/// Squared IEEE 754 `f64::EPSILON` (`2^-104 ≈ 4.93e-32`), representing the
/// unit-roundoff scale of double-double (`TwoFloat`) arithmetic.
pub(super) const DD_EPS: f64 = f64::EPSILON * f64::EPSILON;

/// Higham gamma safety multiplier for double-double accumulations in certified
/// lower bounds.
pub(super) const DUAL_BOUND_DD_ULPS: f64 = 8.0;

/// Smallest positive subnormal `f64` (`2^-1074 ≈ 4.94e-324`), used as a strict
/// error floor whenever double-double or error-term products underflow.
pub(super) const MIN_SUBNORMAL: f64 = f64::from_bits(1);

/// Below `2^-969 ≈ 1.002e-292`, `TwoFloat::new_mul` can lose `lo` bits to
/// subnormal underflow while remaining `is_valid()`.
const DD_MUL_UNDERFLOW_THRESHOLD: f64 = f64::MIN_POSITIVE / f64::EPSILON;

/// Upper-rounded non-negative error addition (`>= a + b`).
#[inline]
pub(super) fn add_err_up(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        return b;
    }
    if b == 0.0 {
        return a;
    }
    let s = a + b;
    if s.is_finite() {
        s.next_up()
    } else {
        f64::INFINITY
    }
}

/// Upper-rounded non-negative error product (`>= a * b`), with subnormal floor
/// when both factors are nonzero.
#[inline]
pub(super) fn mul_err_up(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let p = a * b;
    if !p.is_finite() {
        return f64::INFINITY;
    }
    if p == 0.0 {
        MIN_SUBNORMAL
    } else {
        p.next_up()
    }
}

/// Upper-rounded DD accumulation error for `count` terms with magnitude sum
/// `abs_sum`, floored at `MIN_SUBNORMAL` when `abs_sum > 0`.
#[inline]
pub(super) fn dd_sum_err(count: usize, abs_sum: f64) -> f64 {
    if abs_sum == 0.0 {
        return 0.0;
    }
    mul_err_up(
        DUAL_BOUND_DD_ULPS * (count.max(1) as f64),
        mul_err_up(DD_EPS, abs_sum),
    )
}

/// Exact double-double product `a * b` with underflow and Dekker-split overflow
/// error bounds.
///
/// Returns `None` when `a * b` is non-finite. Returns a non-zero error bound
/// whenever subnormal underflow (`|a*b| < 2^-969`) or Dekker overflow occurs.
#[inline]
pub(super) fn safe_dd_mul(a: f64, b: f64) -> Option<(TwoFloat, f64)> {
    if a == 0.0 || b == 0.0 {
        return Some((TwoFloat::from(0.0), 0.0));
    }
    let prod = TwoFloat::new_mul(a, b);
    if prod.is_valid() {
        let err = if prod.hi().abs() < DD_MUL_UNDERFLOW_THRESHOLD {
            MIN_SUBNORMAL
        } else {
            0.0
        };
        return Some((prod, err));
    }
    let approx = a * b;
    if !approx.is_finite() {
        return None;
    }
    Some((
        TwoFloat::from(approx),
        mul_err_up(f64::EPSILON, approx.abs()),
    ))
}

/// Convert `val - err` to an `f64` guaranteed to be `<= val - err`.
#[inline]
pub(super) fn dd_lower_f64(val: TwoFloat, err: f64) -> Option<f64> {
    if !val.is_valid() || !err.is_finite() || err < 0.0 {
        return None;
    }
    let shifted = val - TwoFloat::from(err);
    if !shifted.is_valid() {
        return None;
    }
    let hi = shifted.hi();
    let out = if shifted.lo() < 0.0 || (shifted.lo() == 0.0 && err > 0.0) {
        hi.next_down()
    } else {
        hi
    };
    out.is_finite().then_some(out)
}

/// Convert `val + err` to an `f64` guaranteed to be `>= val + err`.
#[inline]
pub(super) fn dd_upper_f64(val: TwoFloat, err: f64) -> Option<f64> {
    if !val.is_valid() || !err.is_finite() || err < 0.0 {
        return None;
    }
    let shifted = val + TwoFloat::from(err);
    if !shifted.is_valid() {
        return None;
    }
    let hi = shifted.hi();
    let out = if shifted.lo() > 0.0 || (shifted.lo() == 0.0 && err > 0.0) {
        hi.next_up()
    } else {
        hi
    };
    out.is_finite().then_some(out)
}

/// Precomputed symmetric quadratic contribution `Q_sym * x` and `-0.5 x' Q_sym x`
/// where `Q_sym = 0.5 (Q + Q^T)`.
struct QuadDualTerms {
    qx_dd: Vec<TwoFloat>,
    qx_abs: Vec<f64>,
    qx_extra: Vec<f64>,
    qx_cnt: Vec<usize>,
    quad_dd: TwoFloat,
    quad_abs: f64,
    quad_err: f64,
}

fn compute_sym_quad_dual_terms(sub: &QpProblem, x: &[f64]) -> Option<QuadDualTerms> {
    let n = sub.num_vars;
    let has_q = sub.q.values().iter().any(|&v| v != 0.0);
    if !has_q {
        return Some(QuadDualTerms {
            qx_dd: vec![TwoFloat::from(0.0); n],
            qx_abs: vec![0.0; n],
            qx_extra: vec![0.0; n],
            qx_cnt: vec![0; n],
            quad_dd: TwoFloat::from(0.0),
            quad_abs: 0.0,
            quad_err: 0.0,
        });
    }
    if x.len() != n || !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut diag_dd = vec![TwoFloat::from(0.0); n];
    let mut diag_abs = vec![0.0_f64; n];
    let mut diag_extra = vec![0.0_f64; n];
    let mut diag_cnt = vec![0usize; n];
    let mut off_dd = vec![TwoFloat::from(0.0); n];
    let mut off_abs = vec![0.0_f64; n];
    let mut off_extra = vec![0.0_f64; n];
    let mut off_cnt = vec![0usize; n];

    for col in 0..n {
        let x_col = x[col];
        for k in sub.q.col_ptr()[col]..sub.q.col_ptr()[col + 1] {
            let row = sub.q.row_ind()[k];
            let v = sub.q.values()[k];
            if v == 0.0 {
                continue;
            }
            if row == col {
                let (prod, err) = safe_dd_mul(v, x_col)?;
                diag_dd[row] += prod;
                diag_abs[row] = add_err_up(diag_abs[row], prod.hi().abs());
                diag_extra[row] = add_err_up(diag_extra[row], err);
                diag_cnt[row] += 1;
                if !diag_dd[row].is_valid()
                    || !diag_abs[row].is_finite()
                    || !diag_extra[row].is_finite()
                {
                    return None;
                }
            } else {
                let (p_row, e_row) = safe_dd_mul(v, x_col)?;
                off_dd[row] += p_row;
                off_abs[row] = add_err_up(off_abs[row], p_row.hi().abs());
                off_extra[row] = add_err_up(off_extra[row], e_row);
                off_cnt[row] += 1;
                let (p_col, e_col) = safe_dd_mul(v, x[row])?;
                off_dd[col] += p_col;
                off_abs[col] = add_err_up(off_abs[col], p_col.hi().abs());
                off_extra[col] = add_err_up(off_extra[col], e_col);
                off_cnt[col] += 1;
                if !off_dd[row].is_valid()
                    || !off_dd[col].is_valid()
                    || !off_abs[row].is_finite()
                    || !off_abs[col].is_finite()
                    || !off_extra[row].is_finite()
                    || !off_extra[col].is_finite()
                {
                    return None;
                }
            }
        }
    }

    let mut qx_dd = vec![TwoFloat::from(0.0); n];
    let mut qx_abs = vec![0.0_f64; n];
    let mut qx_extra = vec![0.0_f64; n];
    let mut qx_cnt = vec![0usize; n];
    let mut xqx_dd = TwoFloat::from(0.0);
    let mut xqx_abs = 0.0_f64;
    let mut xqx_err = 0.0_f64;

    for j in 0..n {
        let half_off = TwoFloat::from(0.5) * off_dd[j];
        if !half_off.is_valid() {
            return None;
        }
        let half_off_err = add_err_up(
            mul_err_up(
                0.5,
                add_err_up(off_extra[j], dd_sum_err(off_cnt[j], off_abs[j])),
            ),
            if off_dd[j] == TwoFloat::from(0.0) {
                0.0
            } else {
                dd_sum_err(1, half_off.hi().abs())
            },
        );
        qx_dd[j] = diag_dd[j] + half_off;
        qx_abs[j] = add_err_up(diag_abs[j], half_off.hi().abs());
        qx_extra[j] = add_err_up(
            add_err_up(diag_extra[j], dd_sum_err(diag_cnt[j], diag_abs[j])),
            half_off_err,
        );
        qx_cnt[j] = diag_cnt[j] + off_cnt[j] + 1;
        if !qx_dd[j].is_valid() || !qx_abs[j].is_finite() || !qx_extra[j].is_finite() {
            return None;
        }
        let qx_err_j = add_err_up(qx_extra[j], dd_sum_err(qx_cnt[j], qx_abs[j]));
        let x_j = x[j];
        let term = TwoFloat::from(x_j) * qx_dd[j];
        if !term.is_valid() {
            return None;
        }
        let term_err = add_err_up(
            mul_err_up(x_j.abs(), qx_err_j),
            if x_j == 0.0 || qx_dd[j] == TwoFloat::from(0.0) {
                0.0
            } else {
                dd_sum_err(1, term.hi().abs())
            },
        );
        xqx_dd += term;
        xqx_abs = add_err_up(xqx_abs, term.hi().abs());
        xqx_err = add_err_up(xqx_err, term_err);
        if !xqx_dd.is_valid() || !xqx_abs.is_finite() || !xqx_err.is_finite() {
            return None;
        }
    }
    xqx_err = add_err_up(xqx_err, dd_sum_err(n, xqx_abs));
    let quad_dd = TwoFloat::from(-0.5) * xqx_dd;
    if !quad_dd.is_valid() {
        return None;
    }
    let quad_abs = quad_dd.hi().abs();
    let quad_err = add_err_up(
        mul_err_up(0.5, xqx_err),
        if xqx_dd == TwoFloat::from(0.0) {
            0.0
        } else {
            dd_sum_err(1, quad_abs)
        },
    );
    if !quad_err.is_finite() {
        return None;
    }
    Some(QuadDualTerms {
        qx_dd,
        qx_abs,
        qx_extra,
        qx_cnt,
        quad_dd,
        quad_abs,
        quad_err,
    })
}

/// Evaluate the certified dual lower bound for a fixed multiplier sign `y_sign`.
fn eval_dual_lb_with_sign(
    sub: &QpProblem,
    dual_solution: &[f64],
    quad: &QuadDualTerms,
    y_sign: f64,
    extra_offset_dd: TwoFloat,
    extra_err: f64,
) -> Option<f64> {
    let n = sub.num_vars;
    let m = sub.num_constraints;
    let mut y_clamped = Vec::with_capacity(m);
    for i in 0..m {
        let raw = dual_solution[i];
        if !raw.is_finite() {
            return None;
        }
        let y_norm = y_sign * raw;
        let clamped = match sub.constraint_types[i] {
            ConstraintType::Le => y_norm.max(0.0),
            ConstraintType::Ge => y_norm.min(0.0),
            ConstraintType::Eq => y_norm,
        };
        y_clamped.push(clamped);
    }

    let mut total_err = add_err_up(extra_err, quad.quad_err);
    let mut box_sum_dd = TwoFloat::from(0.0);
    let mut box_abs = 0.0_f64;
    for j in 0..n {
        let mut r_dd = quad.qx_dd[j] + TwoFloat::from(sub.c[j]);
        let mut r_abs = add_err_up(quad.qx_abs[j], sub.c[j].abs());
        let mut r_extra = quad.qx_extra[j];
        let mut r_cnt = quad.qx_cnt[j] + 1;
        for k in sub.a.col_ptr()[j]..sub.a.col_ptr()[j + 1] {
            let row = sub.a.row_ind()[k];
            let a_ij = sub.a.values()[k];
            if a_ij == 0.0 {
                continue;
            }
            let (prod, err) = safe_dd_mul(a_ij, y_clamped[row])?;
            r_dd += prod;
            r_abs = add_err_up(r_abs, prod.hi().abs());
            r_extra = add_err_up(r_extra, err);
            r_cnt += 1;
        }
        if !r_dd.is_valid() || !r_abs.is_finite() || !r_extra.is_finite() {
            return None;
        }
        let r_err_j = add_err_up(r_extra, dd_sum_err(r_cnt, r_abs));
        let (l_j, u_j) = sub.bounds[j];
        if l_j > u_j {
            return None;
        }
        let rl = r_dd * TwoFloat::from(l_j);
        let ru = r_dd * TwoFloat::from(u_j);
        if !rl.is_valid() || !ru.is_valid() {
            return None;
        }
        let term = if rl <= ru { rl } else { ru };
        let mul_err = if r_dd == TwoFloat::from(0.0) || (l_j == 0.0 && u_j == 0.0) {
            0.0
        } else {
            add_err_up(
                dd_sum_err(1, rl.hi().abs().max(ru.hi().abs())),
                MIN_SUBNORMAL,
            )
        };
        box_sum_dd += term;
        box_abs = add_err_up(box_abs, term.hi().abs());
        total_err = add_err_up(
            total_err,
            add_err_up(mul_err_up(r_err_j, l_j.abs().max(u_j.abs())), mul_err),
        );
        if !box_sum_dd.is_valid() || !box_abs.is_finite() || !total_err.is_finite() {
            return None;
        }
    }

    let mut by_dd = TwoFloat::from(0.0);
    let mut by_abs = 0.0_f64;
    let mut by_extra = 0.0_f64;
    for i in 0..m {
        if sub.b[i] == 0.0 || y_clamped[i] == 0.0 {
            continue;
        }
        let (prod, err) = safe_dd_mul(-sub.b[i], y_clamped[i])?;
        by_dd += prod;
        by_abs = add_err_up(by_abs, prod.hi().abs());
        by_extra = add_err_up(by_extra, err);
        if !by_dd.is_valid() || !by_abs.is_finite() || !by_extra.is_finite() {
            return None;
        }
    }
    total_err = add_err_up(total_err, add_err_up(by_extra, dd_sum_err(m, by_abs)));

    let total_dd =
        quad.quad_dd + by_dd + box_sum_dd + TwoFloat::from(sub.obj_offset) + extra_offset_dd;
    let total_abs = add_err_up(
        add_err_up(add_err_up(quad.quad_abs, by_abs), box_abs),
        add_err_up(sub.obj_offset.abs(), extra_offset_dd.hi().abs()),
    );
    total_err = add_err_up(total_err, dd_sum_err(n + m + 4, total_abs));
    dd_lower_f64(total_dd, total_err)
}

/// Compute a certified dual lower bound for a convex QP (`Q_sym ⪰ 0`, including
/// LP when `Q = 0`) over a finite box `l <= x <= u` and linear constraints
/// `A x {<=, =, >=} b`.
///
/// Separates lower-bound certification from primal objective / incumbent status:
/// - Requires `res.status == SolveStatus::Optimal` and rejects QCQPs.
/// - Evaluates weak duality using `Q_sym = 0.5 (Q + Q^T)` and clamps multipliers
///   strictly into the dual-feasible orthant (`Le: y >= 0, Ge: y <= 0, Eq: free`),
///   testing both sign conventions (`±1`) and taking the tighter valid bound.
/// - Rounds strictly downward in `TwoFloat` (106-bit DD) with upward-rounded
///   error bounds.
pub(super) fn certified_convex_qp_dual_lower_bound(
    sub: &QpProblem,
    res: &SolverResult,
    extra_offset_dd: TwoFloat,
    extra_err: f64,
) -> Option<f64> {
    if res.status != SolveStatus::Optimal || sub.has_qcqp_constraints() {
        return None;
    }
    let m = sub.num_constraints;
    if !all_bounds_finite(&sub.bounds)
        || !sub.obj_offset.is_finite()
        || !extra_offset_dd.is_valid()
        || !extra_err.is_finite()
        || extra_err < 0.0
        || res.dual_solution.len() != m
    {
        return None;
    }

    let quad = compute_sym_quad_dual_terms(sub, &res.solution)?;
    let primary_sign = if res.reduced_costs.is_empty() {
        1.0
    } else {
        -1.0
    };
    let primary = eval_dual_lb_with_sign(
        sub,
        &res.dual_solution,
        &quad,
        primary_sign,
        extra_offset_dd,
        extra_err,
    );
    if m == 0 {
        return primary;
    }
    let alt = eval_dual_lb_with_sign(
        sub,
        &res.dual_solution,
        &quad,
        -primary_sign,
        extra_offset_dd,
        extra_err,
    );
    match (primary, alt) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

/// box [a, b] における x² の値域。
/// box が 0 を跨ぐなら min=0、それ以外は端点 min。
#[cfg(test)]
fn square_interval(a: f64, b: f64) -> (f64, f64) {
    let aa = a * a;
    let bb = b * b;
    let min = if a <= 0.0 && b >= 0.0 {
        0.0
    } else {
        aa.min(bb)
    };
    let max = aa.max(bb);
    (min, max)
}

/// box ([a1,b1] × [a2,b2]) における x*y の値域 = 4 端点の min/max。
#[cfg(test)]
fn product_interval(a1: f64, b1: f64, a2: f64, b2: f64) -> (f64, f64) {
    let c = [a1 * a2, a1 * b2, b1 * a2, b1 * b2];
    let mut lo = c[0];
    let mut hi = c[0];
    for &v in c.iter().skip(1) {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (lo, hi)
}

/// Accumulate `term` into `acc`, preserving `exact` iff both operands and the
/// resulting `TwoFloat` represent an exact `f64` (`lo() == 0.0`).
#[inline]
fn accum_interval_dd(acc: &mut TwoFloat, exact: &mut bool, term: TwoFloat, term_exact: bool) {
    if *exact && term_exact {
        let sum = TwoFloat::new_add(acc.hi(), term.hi());
        *acc = sum;
        *exact = sum.is_valid() && sum.lo() == 0.0;
    } else {
        *acc += term;
        *exact = false;
    }
}

/// Multiply an exact `f64` scalar `coeff` by a DD value `(val, err, exact)`,
/// returning `(product, error_bound, is_exact_f64)`.
#[inline]
fn mul_interval_dd(
    coeff: f64,
    coeff_exact: bool,
    val: TwoFloat,
    val_err: f64,
    val_exact: bool,
) -> Option<(TwoFloat, f64, bool)> {
    if coeff_exact && val_exact {
        let (prod, e) = safe_dd_mul(coeff, val.hi())?;
        return Some((prod, e, e == 0.0 && prod.lo() == 0.0));
    }
    let prod = TwoFloat::from(coeff) * val;
    if !prod.is_valid() {
        return None;
    }
    let subnormal_err = if coeff_exact {
        0.0
    } else {
        mul_err_up(MIN_SUBNORMAL, add_err_up(val.hi().abs(), val_err))
    };
    let mul_dd_err = if coeff == 0.0 || val == TwoFloat::from(0.0) {
        0.0
    } else {
        add_err_up(dd_sum_err(1, prod.hi().abs()), MIN_SUBNORMAL)
    };
    let err = add_err_up(
        add_err_up(mul_err_up(coeff.abs(), val_err), subnormal_err),
        mul_dd_err,
    );
    err.is_finite().then_some((prod, err, false))
}

/// 区間演算で f(x) = obj_offset + c'x + 1/2 x'Q x の box 上下限を返す。
/// 戻り値 = (lower, upper) (外向き丸め、`TwoFloat` 積算、オーバーフロー時は `(-∞, +∞)`)。
/// 制約 Ax = b は無視するため "true" 下界より緩い。Phase 3 scaffolding 用。
pub(crate) fn interval_quadratic_bounds(problem: &QpProblem, bounds: &[(f64, f64)]) -> (f64, f64) {
    let n = problem.num_vars;
    debug_assert_eq!(bounds.len(), n, "bounds length mismatch");
    if !problem.obj_offset.is_finite() {
        return (f64::NEG_INFINITY, f64::INFINITY);
    }

    let mut lo_dd = TwoFloat::from(problem.obj_offset);
    let mut hi_dd = TwoFloat::from(problem.obj_offset);
    let mut lo_exact = true;
    let mut hi_exact = true;
    let mut lo_abs = problem.obj_offset.abs();
    let mut hi_abs = problem.obj_offset.abs();
    let mut lo_err = 0.0_f64;
    let mut hi_err = 0.0_f64;
    let mut term_count = 1usize;

    // 線形項 c' x: 各 c_i * x_i の min/max を端点から DD で積算
    for i in 0..n {
        let (a, b) = bounds[i];
        if !a.is_finite() || !b.is_finite() || a > b {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let Some((p, ep)) = safe_dd_mul(problem.c[i], a) else {
            return (f64::NEG_INFINITY, f64::INFINITY);
        };
        let Some((q, eq)) = safe_dd_mul(problem.c[i], b) else {
            return (f64::NEG_INFINITY, f64::INFINITY);
        };
        let e_both = ep.max(eq);
        let p_ex = e_both == 0.0 && p.lo() == 0.0;
        let q_ex = e_both == 0.0 && q.lo() == 0.0;
        let (mn, mn_ex, mx, mx_ex) = if p <= q {
            (p, p_ex, q, q_ex)
        } else {
            (q, q_ex, p, p_ex)
        };
        accum_interval_dd(&mut lo_dd, &mut lo_exact, mn, mn_ex);
        accum_interval_dd(&mut hi_dd, &mut hi_exact, mx, mx_ex);
        lo_abs = add_err_up(lo_abs, mn.hi().abs());
        hi_abs = add_err_up(hi_abs, mx.hi().abs());
        lo_err = add_err_up(lo_err, e_both);
        hi_err = add_err_up(hi_err, e_both);
        term_count += 1;
        if !lo_dd.is_valid() || !hi_dd.is_valid() {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
    }

    // 二次項 0.5 x' Q x。
    for col in 0..n {
        let (a_c, b_c) = bounds[col];
        for k in problem.q.col_ptr()[col]..problem.q.col_ptr()[col + 1] {
            let row = problem.q.row_ind()[k];
            let q_val = problem.q.values()[k];
            if q_val == 0.0 {
                continue;
            }
            let coeff = 0.5 * q_val;
            let coeff_exact = 2.0 * coeff == q_val;
            let (p_lo, e_lo, p_hi, e_hi) = if row == col {
                let Some((aa, eaa)) = safe_dd_mul(a_c, a_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let Some((bb, ebb)) = safe_dd_mul(b_c, b_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let e_max = eaa.max(ebb);
                let (mn, e_mn) = if a_c <= 0.0 && b_c >= 0.0 {
                    (TwoFloat::from(0.0), 0.0)
                } else if aa <= bb {
                    (aa, e_max)
                } else {
                    (bb, e_max)
                };
                let mx = if aa >= bb { aa } else { bb };
                (mn, e_mn, mx, e_max)
            } else {
                let (a_r, b_r) = bounds[row];
                let Some((c0, e0)) = safe_dd_mul(a_r, a_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let Some((c1, e1)) = safe_dd_mul(a_r, b_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let Some((c2, e2)) = safe_dd_mul(b_r, a_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let Some((c3, e3)) = safe_dd_mul(b_r, b_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let e_max = e0.max(e1).max(e2).max(e3);
                let mut mn = c0;
                let mut mx = c0;
                for v in [c1, c2, c3] {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                (mn, e_max, mx, e_max)
            };
            let p_lo_ex = e_lo == 0.0 && p_lo.lo() == 0.0;
            let p_hi_ex = e_hi == 0.0 && p_hi.lo() == 0.0;
            let Some((t1, e1, t1_ex)) = mul_interval_dd(coeff, coeff_exact, p_lo, e_lo, p_lo_ex)
            else {
                return (f64::NEG_INFINITY, f64::INFINITY);
            };
            let Some((t2, e2, t2_ex)) = mul_interval_dd(coeff, coeff_exact, p_hi, e_hi, p_hi_ex)
            else {
                return (f64::NEG_INFINITY, f64::INFINITY);
            };
            let e_both = e1.max(e2);
            let (mn, mn_ex, mx, mx_ex) = if t1 <= t2 {
                (t1, t1_ex && e_both == 0.0, t2, t2_ex && e_both == 0.0)
            } else {
                (t2, t2_ex && e_both == 0.0, t1, t1_ex && e_both == 0.0)
            };
            accum_interval_dd(&mut lo_dd, &mut lo_exact, mn, mn_ex);
            accum_interval_dd(&mut hi_dd, &mut hi_exact, mx, mx_ex);
            lo_abs = add_err_up(lo_abs, mn.hi().abs());
            hi_abs = add_err_up(hi_abs, mx.hi().abs());
            lo_err = add_err_up(lo_err, e_both);
            hi_err = add_err_up(hi_err, e_both);
            term_count += 1;
            if !lo_dd.is_valid() || !hi_dd.is_valid() {
                return (f64::NEG_INFINITY, f64::INFINITY);
            }
        }
    }

    let lo = if lo_exact {
        lo_dd.hi()
    } else {
        dd_lower_f64(lo_dd, add_err_up(lo_err, dd_sum_err(term_count, lo_abs)))
            .unwrap_or(f64::NEG_INFINITY)
    };
    let hi = if hi_exact {
        hi_dd.hi()
    } else {
        dd_upper_f64(hi_dd, add_err_up(hi_err, dd_sum_err(term_count, hi_abs)))
            .unwrap_or(f64::INFINITY)
    };
    (lo, hi)
}

/// warm.x が新 box の境界に張り付いていると判定する相対 margin。
/// IPM tolerance より大きい、box width に対する相対比。
const WARM_BOUNDARY_REL_MARGIN: f64 = 1e-3;

/// parent warm を新 box で活用可能か判定。
/// warm.x のいずれかが新 box 境界に張り付くと IPM が saddle / stalled KKT に固着する
/// (concave-symmetric QP の典型病理) ため、その場合は warm を捨てて cold restart に倒す。
fn warm_is_safe_for_box(warm: &QpWarmStart, bounds: &[(f64, f64)]) -> bool {
    if warm.x.len() != bounds.len() {
        return false;
    }
    for (xi, &(lb, ub)) in warm.x.iter().zip(bounds.iter()) {
        if !lb.is_finite() || !ub.is_finite() {
            continue;
        }
        let width = ub - lb;
        if width <= 0.0 {
            return false;
        }
        let margin = WARM_BOUNDARY_REL_MARGIN * width;
        if *xi < lb + margin || *xi > ub - margin {
            return false;
        }
    }
    true
}

/// IPM local solve on the box subproblem → upper bound (incumbent candidate)。
///
/// `parent_warm` が Some なら interior point warm start で起動。
/// `node_bounds` で problem.bounds を差し替えた clone を solve。
/// silent SKIP しない: solver の status をそのまま返す。
/// `multistart` / `global_optimization` は **強制 None** (= 再入防止 + 子 solve は単発 local)。
///
/// warm.x が新 box 境界に張り付くケースでは warm を **捨てて cold** で起動
/// (= concave-symmetric saddle に再固着するのを避ける、Phase 3 退化対応)。
pub(crate) fn solve_local_upper_bound(
    model: &crate::problem::node_model::NodeModel<'_, QpProblem>,
    node_bounds: &[(f64, f64)],
    base_opts: &SolverOptions,
    parent_warm: Option<&QpWarmStart>,
) -> SolverResult {
    let mut opts = base_opts.clone();
    opts.warm_start_qp = parent_warm.and_then(|w| {
        if warm_is_safe_for_box(w, node_bounds) {
            Some(w.clone())
        } else {
            None
        }
    });
    opts.multistart = None;
    opts.global_optimization = None;
    model.with_bounds(node_bounds, |sub| crate::qp::solve_qp_with(sub, &opts))
}

/// box bounds が全変数で有限かつ `l ≤ u` か。
/// α-BB / McCormick underestimator は有限 box が前提 (semi-infinite では `(x-l)(x-u)`
/// や `w_{ij}` bound が定義できない)。caller は false なら interval / `-∞` に fall back する。
pub(crate) fn all_bounds_finite(bounds: &[(f64, f64)]) -> bool {
    bounds
        .iter()
        .all(|&(l, u)| l.is_finite() && u.is_finite() && u >= l)
}

/// 解 status が incumbent 候補として採用可能か。
/// Optimal / LocallyOptimal は証明済み、SuboptimalSolution は eps 検証済みの
/// feasible point を持つ。MaxIterations / Stalled は未検証の診断 iterate しか
/// 持たないため候補外 (未検証 objective で木を prune させない)。未検証 iterate を
/// 上界 incumbent に使いたい場合は [`is_verified_feasible_point`] で点そのものを
/// 検証する。Infeasible / Unbounded / NumericalError / Timeout / NonConvex も候補外。
pub(crate) fn is_feasible_result(status: &SolveStatus) -> bool {
    matches!(
        status,
        SolveStatus::Optimal | SolveStatus::LocallyOptimal | SolveStatus::SuboptimalSolution
    )
}

/// status を信用せず、点 x そのものの実行可能性 (bounds + 線形制約) を検証する。
///
/// B&B の上界 incumbent は「feasible な点の目的値」でありさえすれば健全なので、
/// Stalled / MaxIterations の診断 iterate でもこの検証を通れば採用できる
/// (box-only 非凸 QP では IPM の bounds clip 済み iterate が常に通る)。
/// 下界側 (relaxation の目的値) には使わないこと — そちらは解の最適性が要る。
pub(crate) fn is_verified_feasible_point(problem: &QpProblem, x: &[f64], eps: f64) -> bool {
    use crate::qp::ipm_solver::kkt::{bound_violation, primal_residual_rel};
    use crate::qp::ipm_solver::outcome::ProblemView;
    if x.len() != problem.num_vars || x.iter().any(|v| !v.is_finite()) {
        return false;
    }
    if bound_violation(&problem.bounds, x) > eps {
        return false;
    }
    let view = ProblemView::from_problem(problem);
    primal_residual_rel(&view, x) <= eps
}

#[cfg(test)]
mod tests {
    use super::*;
    use otspot_num::sparse::CscMatrix;

    fn build_diag_qp(diag: &[f64], c: &[f64], bounds: Vec<(f64, f64)>) -> QpProblem {
        let n = diag.len();
        let rows: Vec<usize> = (0..n).collect();
        let cols: Vec<usize> = (0..n).collect();
        let q = CscMatrix::from_triplets(&rows, &cols, diag, n, n).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        QpProblem::new_all_le(q, c.to_vec(), a, vec![], bounds).unwrap()
    }

    #[test]
    fn square_interval_zero_crossing_yields_zero_min() {
        let (lo, hi) = square_interval(-2.0, 3.0);
        assert_eq!(lo, 0.0);
        assert_eq!(hi, 9.0);
    }

    #[test]
    fn square_interval_positive_box() {
        let (lo, hi) = square_interval(1.0, 4.0);
        assert_eq!(lo, 1.0);
        assert_eq!(hi, 16.0);
    }

    #[test]
    fn square_interval_negative_box() {
        let (lo, hi) = square_interval(-4.0, -1.0);
        assert_eq!(lo, 1.0);
        assert_eq!(hi, 16.0);
    }

    #[test]
    fn product_interval_general() {
        let (lo, hi) = product_interval(-2.0, 1.0, -3.0, 4.0);
        // candidates: (-2)*(-3)=6, (-2)*4=-8, 1*(-3)=-3, 1*4=4
        assert_eq!(lo, -8.0);
        assert_eq!(hi, 6.0);
    }

    #[test]
    fn convex_diag_qp_interval_matches_box_min() {
        // f = 0.5*2*x² + 0*x = x², on [-2, 3] → min=0 at x=0, max=9 at x=3
        let p = build_diag_qp(&[2.0], &[0.0], vec![(-2.0, 3.0)]);
        let (lo, hi) = interval_quadratic_bounds(&p, &p.bounds);
        assert!((lo - 0.0).abs() < 1e-12, "lo={lo}");
        assert!((hi - 9.0).abs() < 1e-12, "hi={hi}");
    }

    #[test]
    fn concave_diag_qp_interval_min_at_corner() {
        // f = -x², on [-2, 3] → 0.5*q*x² with q=-2: -x²
        // min over box = -9 at x=3 (or -4 at x=-2; corner with larger |x|)
        let p = build_diag_qp(&[-2.0], &[0.0], vec![(-2.0, 3.0)]);
        let (lo, hi) = interval_quadratic_bounds(&p, &p.bounds);
        // interval: square in [0, 9], coeff=-1, range=[-9, 0]
        assert!((lo - (-9.0)).abs() < 1e-12, "lo={lo}");
        assert!((hi - 0.0).abs() < 1e-12, "hi={hi}");
    }

    #[test]
    fn linear_objective_contributes() {
        // f = c'x with c=[2,-3], x in [-1,1]^2: lo = -2+(-3) = -5, hi = 2+3=5
        let p = build_diag_qp(&[0.0, 0.0], &[2.0, -3.0], vec![(-1.0, 1.0); 2]);
        let (lo, hi) = interval_quadratic_bounds(&p, &p.bounds);
        assert!((lo - (-5.0)).abs() < 1e-12);
        assert!((hi - 5.0).abs() < 1e-12);
    }

    #[test]
    fn bilinear_off_diagonal_handled() {
        // Q full-symmetric (両半 entry): Q = [[0,1],[1,0]] → 0.5 x'Qx = x*y
        // On [-1,1]^2 → range [-1, 1].
        let q = CscMatrix::from_triplets(&[0, 1], &[1, 0], &[1.0, 1.0], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, 2).unwrap();
        let p = QpProblem::new_all_le(q, vec![0.0, 0.0], a, vec![], vec![(-1.0, 1.0); 2]).unwrap();
        let (lo, hi) = interval_quadratic_bounds(&p, &p.bounds);
        assert!((lo - (-1.0)).abs() < 1e-12, "lo={lo}");
        assert!((hi - 1.0).abs() < 1e-12, "hi={hi}");
    }

    #[test]
    fn infinite_bound_returns_unbounded_interval() {
        let p = build_diag_qp(&[1.0], &[0.0], vec![(f64::NEG_INFINITY, 1.0)]);
        let (lo, hi) = interval_quadratic_bounds(&p, &p.bounds);
        assert!(lo.is_infinite() && lo < 0.0);
        assert!(hi.is_infinite() && hi > 0.0);
    }

    #[test]
    fn warm_safe_when_x_well_inside_box() {
        let warm = QpWarmStart {
            x: vec![0.5, -0.3],
            y: vec![],
            mu: 1e-6,
        };
        assert!(warm_is_safe_for_box(&warm, &[(0.0, 1.0), (-1.0, 1.0)]));
    }

    #[test]
    fn warm_unsafe_when_x_on_boundary() {
        // x[0] = 0.0001 is within 0.1% of lb=0.0 (width=1.0, margin=1e-3) → unsafe
        let warm = QpWarmStart {
            x: vec![0.0001, 0.0],
            y: vec![],
            mu: 1e-6,
        };
        assert!(!warm_is_safe_for_box(&warm, &[(0.0, 1.0), (-1.0, 1.0)]));
    }

    #[test]
    fn warm_unsafe_when_x_outside_box_post_branching() {
        // parent solved at (1.0, 0), child box now [-1, 0] for var 0 → x[0]=1.0 outside
        let warm = QpWarmStart {
            x: vec![1.0, 0.0],
            y: vec![],
            mu: 1e-6,
        };
        assert!(!warm_is_safe_for_box(&warm, &[(-1.0, 0.0), (-1.0, 1.0)]));
    }

    /// Sentinel: 未検証 iterate しか持たない status (MaxIterations / Stalled) を
    /// incumbent 候補に戻すとこのテストが FAIL する。
    #[test]
    fn feasibility_classifier_accepts_only_verified_statuses() {
        for s in [
            SolveStatus::Optimal,
            SolveStatus::LocallyOptimal,
            SolveStatus::SuboptimalSolution,
        ] {
            assert!(is_feasible_result(&s), "{s:?} should be feasible");
        }
        for s in [
            SolveStatus::MaxIterations,
            SolveStatus::Stalled,
            SolveStatus::Infeasible,
            SolveStatus::Unbounded,
            SolveStatus::NumericalError,
            SolveStatus::Timeout,
            SolveStatus::NonConvex("x".into()),
        ] {
            assert!(!is_feasible_result(&s), "{s:?} should NOT be feasible");
        }
    }

    fn dummy_result(
        status: SolveStatus,
        objective: f64,
        solution: Vec<f64>,
        dual_solution: Vec<f64>,
        reduced_costs: Vec<f64>,
    ) -> SolverResult {
        SolverResult {
            status,
            objective,
            solution,
            dual_solution,
            reduced_costs,
            iterations: 1,
            ..SolverResult::default()
        }
    }

    #[test]
    fn certified_dual_lb_rejects_non_optimal_statuses() {
        let p = build_diag_qp(&[2.0], &[-2.0], vec![(0.0, 1.0)]);
        for status in [
            SolveStatus::SuboptimalSolution,
            SolveStatus::LocallyOptimal,
            SolveStatus::MaxIterations,
            SolveStatus::Stalled,
            SolveStatus::Infeasible,
            SolveStatus::Unbounded,
            SolveStatus::NumericalError,
            SolveStatus::Timeout,
        ] {
            let res = dummy_result(status.clone(), -1.0, vec![1.0], vec![], vec![]);
            assert!(
                certified_convex_qp_dual_lower_bound(&p, &res, TwoFloat::from(0.0), 0.0).is_none(),
                "non-Optimal status {status:?} must not certify a lower bound"
            );
        }
    }

    #[test]
    fn certified_dual_lb_rejects_nonfinite_and_mismatched_duals() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[2.0], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let p = QpProblem::new(
            q,
            vec![-2.0],
            a,
            vec![0.5],
            vec![(-1.0, 1.0)],
            vec![ConstraintType::Le],
        )
        .unwrap();

        let bad_cases = [
            dummy_result(SolveStatus::Optimal, -0.75, vec![0.5], vec![], vec![]),
            dummy_result(
                SolveStatus::Optimal,
                -0.75,
                vec![0.5],
                vec![f64::NAN],
                vec![],
            ),
            dummy_result(
                SolveStatus::Optimal,
                -0.75,
                vec![0.5],
                vec![f64::INFINITY],
                vec![],
            ),
            dummy_result(
                SolveStatus::Optimal,
                -0.75,
                vec![f64::NAN],
                vec![1.0],
                vec![],
            ),
        ];
        for res in &bad_cases {
            assert!(
                certified_convex_qp_dual_lower_bound(&p, res, TwoFloat::from(0.0), 0.0).is_none()
            );
        }
        let valid = dummy_result(SolveStatus::Optimal, -0.75, vec![0.5], vec![1.0], vec![]);
        assert!(
            certified_convex_qp_dual_lower_bound(&p, &valid, TwoFloat::from(0.0), -1.0).is_none()
        );
    }

    #[test]
    fn certified_dual_lb_ignores_overstated_primal_objective_and_clamps_dual_sign() {
        // Convex QP: min x^2 - 2x s.t. x <= 0.5 (Le), x >= -0.5 (Ge), x in [-1, 1].
        // Exact optimum at x = 0.5: f(0.5) = 0.25 - 1.0 = -0.75, optimal IPM dual y = [1.0, 0.0].
        let q = CscMatrix::from_triplets(&[0], &[0], &[2.0], 1, 1).unwrap();
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, 1.0], 2, 1).unwrap();
        let qp = QpProblem::new(
            q,
            vec![-2.0],
            a,
            vec![0.5, -0.5],
            vec![(-1.0, 1.0)],
            vec![ConstraintType::Le, ConstraintType::Ge],
        )
        .unwrap();
        let true_qp_opt = -0.75_f64;

        // Artificially inflated objective (+100.0) and sign-violating multipliers:
        // Le multiplier < 0 and Ge multiplier > 0 must be clamped to 0.
        let bad_ipm = dummy_result(
            SolveStatus::Optimal,
            100.0,
            vec![0.5],
            vec![-5.0, 5.0],
            vec![],
        );
        let lb_ipm = certified_convex_qp_dual_lower_bound(&qp, &bad_ipm, TwoFloat::from(0.0), 0.0)
            .expect("clamped IPM dual must yield a valid lower bound");
        assert!(
            lb_ipm <= true_qp_opt,
            "clamped IPM dual lb {lb_ipm} must underestimate {true_qp_opt}"
        );

        // Exact optimal IPM dual with overstated objective recovers -0.75 (up to DD rounding).
        let opt_ipm = dummy_result(
            SolveStatus::Optimal,
            100.0,
            vec![0.5],
            vec![1.0, 0.0],
            vec![],
        );
        let lb_opt = certified_convex_qp_dual_lower_bound(&qp, &opt_ipm, TwoFloat::from(0.0), 0.0)
            .expect("optimal IPM dual must certify");
        assert!(lb_opt <= true_qp_opt);
        assert!((lb_opt - true_qp_opt).abs() < 1e-12, "lb_opt={lb_opt}");

        // Simplex dual sign convention (`!reduced_costs.is_empty()`):
        // LP: min -x s.t. x <= 0.5 on [-1, 1], true opt = -0.5, simplex dual y = -1.0.
        let q0 = CscMatrix::new(1, 1);
        let a1 = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let lp = QpProblem::new(
            q0,
            vec![-1.0],
            a1,
            vec![0.5],
            vec![(-1.0, 1.0)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let sim_opt = dummy_result(SolveStatus::Optimal, 99.0, vec![0.5], vec![-1.0], vec![0.0]);
        let lb_sim = certified_convex_qp_dual_lower_bound(&lp, &sim_opt, TwoFloat::from(0.0), 0.0)
            .expect("simplex dual must certify");
        assert!(lb_sim <= -0.5);
        assert!((lb_sim - (-0.5)).abs() < 1e-12, "lb_sim={lb_sim}");

        // Wrong-sign simplex dual (+5.0 for Le -> y_norm = -5.0 -> clamped to 0.0) yields box lb -1.0.
        let sim_bad = dummy_result(SolveStatus::Optimal, 99.0, vec![0.5], vec![5.0], vec![0.0]);
        let lb_sim_bad =
            certified_convex_qp_dual_lower_bound(&lp, &sim_bad, TwoFloat::from(0.0), 0.0)
                .expect("clamped simplex dual must certify");
        assert!(lb_sim_bad <= -0.5);
        assert!(
            (lb_sim_bad - (-1.0)).abs() < 1e-12,
            "lb_sim_bad={lb_sim_bad}"
        );
    }

    #[test]
    fn interval_quadratic_bounds_overflow_fails_open() {
        let p = build_diag_qp(&[2.0], &[0.0], vec![(-1e200, 1e200)]);
        let (lo, hi) = interval_quadratic_bounds(&p, &p.bounds);
        assert_eq!(lo, f64::NEG_INFINITY);
        assert_eq!(hi, f64::INFINITY);
    }

    #[test]
    fn certified_dual_lb_symmetrizes_asymmetric_q() {
        // Upper-triangular Q = [[2, 2], [0, 2]] => Q_sym = [[2, 1], [1, 2]] ≻ 0.
        // f(x, y) = x^2 + x*y + y^2 - 3*x on [0.5, 1.0] x [1.0, 1.0].
        // Exact min at (1.0, 1.0): 1 + 1 + 1 - 3 = 0.0.
        let q = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2.0, 2.0, 2.0], 2, 2).unwrap();
        let a = CscMatrix::new(0, 2);
        let p = QpProblem::new(
            q,
            vec![-3.0, 0.0],
            a,
            vec![],
            vec![(0.5, 1.0), (1.0, 1.0)],
            vec![],
        )
        .unwrap();
        let res = dummy_result(SolveStatus::Optimal, 0.0, vec![0.5, 1.0], vec![], vec![]);
        let lb = certified_convex_qp_dual_lower_bound(&p, &res, TwoFloat::from(0.0), 0.0)
            .expect("asymmetric Q with PSD Q_sym must certify");
        assert!(
            lb <= 0.0,
            "certified dual lb {lb} must not exceed true minimum 0.0"
        );
    }

    #[test]
    fn interval_quadratic_bounds_subnormal_underflow_never_overestimates() {
        // f(x) = +1e307 * x^2 at x = 2e-162 => exact value = 4.0e-17,
        // while f64 fl(x^2) rounds up to MIN_SUBNORMAL ≈ 4.94e-324.
        let p = build_diag_qp(&[2.0e307], &[0.0], vec![(2.0e-162, 2.0e-162)]);
        let (lo, hi) = interval_quadratic_bounds(&p, &p.bounds);
        let exact = 4.0e-17_f64;
        assert!(
            lo <= exact,
            "subnormal square interval lower bound {lo} must not exceed exact {exact}"
        );
        assert!(
            hi >= exact,
            "subnormal square interval upper bound {hi} must not fall below exact {exact}"
        );
    }
}
