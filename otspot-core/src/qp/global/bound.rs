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

/// Exact double-double product `a * b` with Dekker-split overflow fallback.
///
/// Returns `None` when `a * b` is non-finite. When `a * b` is finite but
/// `TwoFloat::new_mul` overflows its internal split (~1e300), falls back to
/// `TwoFloat::from(a * b)` with a 1-ulp error bound.
#[inline]
pub(super) fn safe_dd_mul(a: f64, b: f64) -> Option<(TwoFloat, f64)> {
    let prod = TwoFloat::new_mul(a, b);
    if prod.is_valid() {
        return Some((prod, 0.0));
    }
    let approx = a * b;
    if !approx.is_finite() {
        return None;
    }
    Some((TwoFloat::from(approx), f64::EPSILON * approx.abs()))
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

/// Compute a certified dual lower bound for a convex QP (`Q ⪰ 0`, including LP
/// when `Q = 0`) over a finite box `l <= x <= u` and linear constraints
/// `A x {<=, =, >=} b`.
///
/// Separates lower-bound certification from primal objective / incumbent status:
/// - Requires `res.status == SolveStatus::Optimal` (rejects `SuboptimalSolution`,
///   `LocallyOptimal`, and all non-optimal statuses).
/// - Normalizes `res.dual_solution` into IPM convention (`Le: y >= 0, Ge: y <= 0,
///   Eq: free`; negating simplex duals when `!res.reduced_costs.is_empty()`) and
///   clamps multipliers strictly into the dual-feasible orthant.
/// - Evaluates the exact convex-duality lower bound
///   `-0.5 x' Q x - b' y + obj_offset + extra_offset + sum_j min(r_j l_j, r_j u_j)`
///   with `r = Q x + c + A' y` in `TwoFloat` (106-bit DD) and rounds strictly
///   downward by `extra_err` plus the Higham DD accumulation error bound.
///
/// Returns `None` if status is not `Optimal`, dimensions mismatch, any value is
/// non-finite, or accumulation overflows — allowing callers to fall back safely.
pub(super) fn certified_convex_qp_dual_lower_bound(
    sub: &QpProblem,
    res: &SolverResult,
    extra_offset_dd: TwoFloat,
    extra_err: f64,
) -> Option<f64> {
    if res.status != SolveStatus::Optimal {
        return None;
    }
    let n = sub.num_vars;
    let m = sub.num_constraints;
    if !all_bounds_finite(&sub.bounds)
        || !sub.obj_offset.is_finite()
        || !extra_offset_dd.is_valid()
        || !extra_err.is_finite()
        || extra_err < 0.0
    {
        return None;
    }
    if res.dual_solution.len() != m {
        return None;
    }

    // Normalize dual sign convention (matching `prove_optimal_lp`):
    // IPM (`reduced_costs.is_empty()`) uses `Le: y >= 0, Ge: y <= 0`;
    // simplex (`!reduced_costs.is_empty()`) uses the opposite sign.
    let y_sign = if res.reduced_costs.is_empty() {
        1.0
    } else {
        -1.0
    };
    let mut y_clamped = Vec::with_capacity(m);
    for i in 0..m {
        let raw = res.dual_solution[i];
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

    let has_q = sub.q.values().iter().any(|&v| v != 0.0);
    let mut qx_dd = vec![TwoFloat::from(0.0); n];
    let mut qx_abs = vec![0.0_f64; n];
    let mut qx_extra = vec![0.0_f64; n];
    let mut qx_cnt = vec![0usize; n];
    let mut quad_dd = TwoFloat::from(0.0);
    let mut quad_abs = 0.0_f64;
    let mut total_err = extra_err;

    if has_q {
        if res.solution.len() != n || !res.solution.iter().all(|v| v.is_finite()) {
            return None;
        }
        for col in 0..n {
            let x_col = res.solution[col];
            for k in sub.q.col_ptr()[col]..sub.q.col_ptr()[col + 1] {
                let row = sub.q.row_ind()[k];
                let v = sub.q.values()[k];
                if v == 0.0 {
                    continue;
                }
                let (prod, err) = safe_dd_mul(v, x_col)?;
                qx_dd[row] += prod;
                qx_abs[row] += prod.hi().abs();
                qx_extra[row] += err;
                qx_cnt[row] += 1;
                if !qx_dd[row].is_valid() || !qx_abs[row].is_finite() || !qx_extra[row].is_finite()
                {
                    return None;
                }
            }
        }
        for j in 0..n {
            let x_j = res.solution[j];
            let qx_err_j =
                qx_extra[j] + DUAL_BOUND_DD_ULPS * (qx_cnt[j].max(1) as f64) * DD_EPS * qx_abs[j];
            let term = TwoFloat::from(-0.5 * x_j) * qx_dd[j];
            if !term.is_valid() {
                return None;
            }
            quad_dd += term;
            quad_abs += term.hi().abs();
            total_err += 0.5 * x_j.abs() * qx_err_j + DUAL_BOUND_DD_ULPS * DD_EPS * term.hi().abs();
            if !quad_dd.is_valid() || !quad_abs.is_finite() || !total_err.is_finite() {
                return None;
            }
        }
        total_err += DUAL_BOUND_DD_ULPS * (n.max(1) as f64) * DD_EPS * quad_abs;
    }

    let mut box_sum_dd = TwoFloat::from(0.0);
    let mut box_abs = 0.0_f64;
    for j in 0..n {
        let mut r_dd = qx_dd[j] + TwoFloat::from(sub.c[j]);
        let mut r_abs = qx_abs[j] + sub.c[j].abs();
        let mut r_extra = qx_extra[j];
        let mut r_cnt = qx_cnt[j] + 1;
        for k in sub.a.col_ptr()[j]..sub.a.col_ptr()[j + 1] {
            let row = sub.a.row_ind()[k];
            let a_ij = sub.a.values()[k];
            if a_ij == 0.0 {
                continue;
            }
            let (prod, err) = safe_dd_mul(a_ij, y_clamped[row])?;
            r_dd += prod;
            r_abs += prod.hi().abs();
            r_extra += err;
            r_cnt += 1;
        }
        if !r_dd.is_valid() || !r_abs.is_finite() || !r_extra.is_finite() {
            return None;
        }
        let r_err_j = r_extra + DUAL_BOUND_DD_ULPS * (r_cnt as f64) * DD_EPS * r_abs;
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
        box_sum_dd += term;
        box_abs += term.hi().abs();
        total_err +=
            r_err_j * l_j.abs().max(u_j.abs()) + DUAL_BOUND_DD_ULPS * DD_EPS * term.hi().abs();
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
        by_abs += prod.hi().abs();
        by_extra += err;
        if !by_dd.is_valid() || !by_abs.is_finite() || !by_extra.is_finite() {
            return None;
        }
    }
    total_err += by_extra + DUAL_BOUND_DD_ULPS * (m.max(1) as f64) * DD_EPS * by_abs;

    let total_dd = quad_dd + by_dd + box_sum_dd + TwoFloat::from(sub.obj_offset) + extra_offset_dd;
    let total_abs = quad_abs + by_abs + box_abs + sub.obj_offset.abs() + extra_offset_dd.hi().abs();
    total_err += DUAL_BOUND_DD_ULPS * ((n + m + 4) as f64) * DD_EPS * total_abs;
    dd_lower_f64(total_dd, total_err)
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
        f64::MIN_POSITIVE * val.hi().abs()
    };
    let err = coeff.abs() * val_err + subnormal_err + DUAL_BOUND_DD_ULPS * DD_EPS * prod.hi().abs();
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
        if !a.is_finite() || !b.is_finite() {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
        let Some((p, ep)) = safe_dd_mul(problem.c[i], a) else {
            return (f64::NEG_INFINITY, f64::INFINITY);
        };
        let Some((q, eq)) = safe_dd_mul(problem.c[i], b) else {
            return (f64::NEG_INFINITY, f64::INFINITY);
        };
        let p_ex = ep == 0.0 && p.lo() == 0.0;
        let q_ex = eq == 0.0 && q.lo() == 0.0;
        let (mn, e_mn, mn_ex, mx, e_mx, mx_ex) = if p <= q {
            (p, ep, p_ex, q, eq, q_ex)
        } else {
            (q, eq, q_ex, p, ep, p_ex)
        };
        accum_interval_dd(&mut lo_dd, &mut lo_exact, mn, mn_ex);
        accum_interval_dd(&mut hi_dd, &mut hi_exact, mx, mx_ex);
        lo_abs += mn.hi().abs();
        hi_abs += mx.hi().abs();
        lo_err += e_mn;
        hi_err += e_mx;
        term_count += 1;
        if !lo_dd.is_valid() || !hi_dd.is_valid() {
            return (f64::NEG_INFINITY, f64::INFINITY);
        }
    }

    // 二次項 0.5 x' Q x (full symmetric storage)。
    for col in 0..n {
        let (a_c, b_c) = bounds[col];
        for k in problem.q.col_ptr()[col]..problem.q.col_ptr()[col + 1] {
            let row = problem.q.row_ind()[k];
            let q_val = problem.q.values()[k];
            let coeff = 0.5 * q_val;
            if coeff == 0.0 {
                continue;
            }
            let coeff_exact = 2.0 * coeff == q_val;
            let (p_lo, e_lo, p_hi, e_hi) = if row == col {
                let Some((aa, eaa)) = safe_dd_mul(a_c, a_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let Some((bb, ebb)) = safe_dd_mul(b_c, b_c) else {
                    return (f64::NEG_INFINITY, f64::INFINITY);
                };
                let (mn, e_mn) = if a_c <= 0.0 && b_c >= 0.0 {
                    (TwoFloat::from(0.0), 0.0)
                } else if aa <= bb {
                    (aa, eaa)
                } else {
                    (bb, ebb)
                };
                let (mx, e_mx) = if aa >= bb { (aa, eaa) } else { (bb, ebb) };
                (mn, e_mn, mx, e_mx)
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
                let mut mn = c0;
                let mut e_mn = e0;
                let mut mx = c0;
                let mut e_mx = e0;
                for (v, e) in [(c1, e1), (c2, e2), (c3, e3)] {
                    if v < mn {
                        mn = v;
                        e_mn = e;
                    }
                    if v > mx {
                        mx = v;
                        e_mx = e;
                    }
                }
                (mn, e_mn, mx, e_mx)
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
            let (mn, e_mn, mn_ex, mx, e_mx, mx_ex) = if t1 <= t2 {
                (t1, e1, t1_ex, t2, e2, t2_ex)
            } else {
                (t2, e2, t2_ex, t1, e1, t1_ex)
            };
            accum_interval_dd(&mut lo_dd, &mut lo_exact, mn, mn_ex);
            accum_interval_dd(&mut hi_dd, &mut hi_exact, mx, mx_ex);
            lo_abs += mn.hi().abs();
            hi_abs += mx.hi().abs();
            lo_err += e_mn;
            hi_err += e_mx;
            term_count += 1;
            if !lo_dd.is_valid() || !hi_dd.is_valid() {
                return (f64::NEG_INFINITY, f64::INFINITY);
            }
        }
    }

    let sum_factor = DUAL_BOUND_DD_ULPS * (term_count as f64) * DD_EPS;
    let lo = if lo_exact {
        lo_dd.hi()
    } else {
        dd_lower_f64(lo_dd, lo_err + sum_factor * lo_abs).unwrap_or(f64::NEG_INFINITY)
    };
    let hi = if hi_exact {
        hi_dd.hi()
    } else {
        dd_upper_f64(hi_dd, hi_err + sum_factor * hi_abs).unwrap_or(f64::INFINITY)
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
    problem: &QpProblem,
    node_bounds: &[(f64, f64)],
    base_opts: &SolverOptions,
    parent_warm: Option<&QpWarmStart>,
) -> SolverResult {
    let mut sub = problem.clone();
    sub.bounds = node_bounds.to_vec();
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
    crate::qp::solve_qp_with(&sub, &opts)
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
}
