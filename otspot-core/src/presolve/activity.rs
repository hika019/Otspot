//! Row activity range and implied-bound propagation, shared by LP/QP/MIP presolve.

use crate::problem::ConstraintType;
use crate::tolerances::{INT_ROUND_TOL, ZERO_TOL};
use twofloat::TwoFloat;

/// Squared IEEE 754 `f64::EPSILON` (`2^-104 ≈ 4.93e-32`), representing the
/// unit-roundoff scale of double-double (`TwoFloat`) arithmetic.
const DD_EPS: f64 = f64::EPSILON * f64::EPSILON;

/// Higham gamma safety multiplier for double-double row activity sums.
///
/// A sum of `n` double-double terms incurs rounding error bounded by
/// `O(n · 2^-105) · Σ|term_i|`; a factor of 8 over `n · DD_EPS` dominates the
/// true DD accumulation error with margin while staying ~14 orders below `f64`
/// precision on well-conditioned rows.
const ACTIVITY_DD_SUM_ULPS: f64 = 8.0;

/// ULP safety margin applied when converting outward-rounded implied bounds to
/// `f64` and when comparing bounds against existing endpoints.
///
/// Mirrors `ROOT_PRESOLVE_ROUNDING_ULPS` (4 ulps covers division + conversion
/// rounding while staying negligible relative to `INT_ROUND_TOL` at normal
/// scales).
const ACTIVITY_RESULT_ULPS: f64 = 4.0;

/// ULP budget for scale-aware integer bound rounding.
///
/// At magnitudes `|x| >= 2^25 ≈ 3.36e7`, the absolute `INT_ROUND_TOL` (1e-9)
/// drops below 1 ulp of `x`, so even a 1-ulp error in `b` or `b / a` pushes an
/// exact integer below `k - INT_ROUND_TOL` and makes `floor` drop `k` to
/// `k - 1`. Adding `INT_ROUND_ULPS * f64::EPSILON * |x|` keeps rounding drift
/// absorbed consistently across scales.
const INT_ROUND_ULPS: f64 = 4.0;

/// Upper cap on the integer-rounding tolerance.
///
/// Once `INT_ROUND_TOL + INT_ROUND_ULPS * f64::EPSILON * |x| >= 0.5`
/// (`|x| >= 2^49`), `f64` spacing is too coarse to distinguish fractional
/// parts safely, so integer rounding fails open and returns `x` unchanged.
const INT_ROUND_MAX_TOL: f64 = 0.5;

/// Dominance threshold triggering direct `idx != k` rest-activity recomputation.
///
/// When a single entry contributes more than 25% of `Σ|term_i|`, subtracting it
/// from the row total risks cancellation; recomputing directly eliminates that
/// cancellation while firing for at most 3 entries per row (`O(nnz)` overall).
const RECOMPUTE_DOMINANCE_RATIO: f64 = 0.25;

/// Round down to the nearest integer, absorbing scale-aware float drift.
///
/// Fails open (returns `x` unchanged) if `x` is non-finite or its scale is so
/// large that the drift budget reaches [`INT_ROUND_MAX_TOL`].
#[inline]
fn integer_floor(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let tol = INT_ROUND_TOL + INT_ROUND_ULPS * f64::EPSILON * x.abs();
    if tol >= INT_ROUND_MAX_TOL {
        return x;
    }
    (x + tol).floor()
}

/// Round up to the nearest integer, absorbing scale-aware float drift.
///
/// Fails open (returns `x` unchanged) if `x` is non-finite or its scale is so
/// large that the drift budget reaches [`INT_ROUND_MAX_TOL`].
#[inline]
fn integer_ceil(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let tol = INT_ROUND_TOL + INT_ROUND_ULPS * f64::EPSILON * x.abs();
    if tol >= INT_ROUND_MAX_TOL {
        return x;
    }
    (x - tol).ceil()
}

/// Exact double-double product `a * b` with Dekker-split overflow fallback.
///
/// Returns `None` when `a * b` overflows `f64::MAX` (non-finite). When `a * b`
/// is finite but `TwoFloat::new_mul` overflows its internal Dekker split
/// (magnitudes near `1e300`), falls back to `TwoFloat::from(a * b)` and
/// reports a conservative 1-ulp error bound.
#[inline]
fn safe_dd_mul(a: f64, b: f64) -> Option<(TwoFloat, f64)> {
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
fn dd_lower_f64(val: TwoFloat, err: f64) -> Option<f64> {
    if !val.is_valid() || !err.is_finite() {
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
fn dd_upper_f64(val: TwoFloat, err: f64) -> Option<f64> {
    if !val.is_valid() || !err.is_finite() {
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

/// Scale-aware tolerance for comparing two variable bounds.
#[inline]
fn bound_cmp_tol(a: f64, b: f64) -> f64 {
    let scale =
        (if a.is_finite() { a.abs() } else { 0.0 }).max(if b.is_finite() { b.abs() } else { 0.0 });
    ZERO_TOL + ACTIVITY_RESULT_ULPS * f64::EPSILON * scale
}

/// Accumulator for one side (min or max) of a row's activity sum in DD.
#[derive(Clone, Copy)]
struct ActivitySideAcc {
    sum: TwoFloat,
    abs_sum: f64,
    extra_err: f64,
    count: usize,
    finite: bool,
}

impl ActivitySideAcc {
    #[inline]
    fn new() -> Self {
        Self {
            sum: TwoFloat::from(0.0),
            abs_sum: 0.0,
            extra_err: 0.0,
            count: 0,
            finite: true,
        }
    }

    #[inline]
    fn add_term(&mut self, a: f64, bound: f64) {
        if !self.finite {
            return;
        }
        if !bound.is_finite() {
            self.finite = false;
            return;
        }
        let Some((prod, err)) = safe_dd_mul(a, bound) else {
            self.finite = false;
            return;
        };
        let next = self.sum + prod;
        let next_abs = self.abs_sum + prod.hi().abs();
        let next_err = self.extra_err + err;
        if !next.is_valid() || !next_abs.is_finite() || !next_err.is_finite() {
            self.finite = false;
            return;
        }
        self.sum = next;
        self.abs_sum = next_abs;
        self.extra_err = next_err;
        self.count += 1;
    }

    #[inline]
    fn error_bound(&self) -> f64 {
        if self.count <= 1 {
            self.extra_err
        } else {
            self.extra_err + ACTIVITY_DD_SUM_ULPS * (self.count as f64) * DD_EPS * self.abs_sum
        }
    }
}

/// Compute outward-rounded `[row_lb, row_ub]` of `sum_j a_ij * x_j` over
/// `x_j ∈ bounds[j]` using double-double (`TwoFloat`) arithmetic.
///
/// `exclude_col = Some(k)` skips column `k`. The boolean flags indicate whether
/// each bound is finite (overflows in intermediate products or sums mark that
/// side non-finite so callers fail open).
pub(crate) fn activity_range(
    entries: &[(usize, f64)],
    bounds: &[(f64, f64)],
    exclude_col: Option<usize>,
) -> (f64, f64, bool, bool) {
    let mut lb_acc = ActivitySideAcc::new();
    let mut ub_acc = ActivitySideAcc::new();

    for &(j, a_ij) in entries {
        if Some(j) == exclude_col || a_ij == 0.0 {
            continue;
        }
        let (lb_j, ub_j) = bounds[j];
        if a_ij > 0.0 {
            lb_acc.add_term(a_ij, lb_j);
            ub_acc.add_term(a_ij, ub_j);
        } else {
            lb_acc.add_term(a_ij, ub_j);
            ub_acc.add_term(a_ij, lb_j);
        }
    }

    let (row_lb, lb_finite) = if lb_acc.finite {
        match dd_lower_f64(lb_acc.sum, lb_acc.error_bound()) {
            Some(v) => (v, true),
            None => (0.0, false),
        }
    } else {
        (0.0, false)
    };
    let (row_ub, ub_finite) = if ub_acc.finite {
        match dd_upper_f64(ub_acc.sum, ub_acc.error_bound()) {
            Some(v) => (v, true),
            None => (0.0, false),
        }
    } else {
        (0.0, false)
    };
    (row_lb, row_ub, lb_finite, ub_finite)
}

/// Precomputed per-entry term data for one activity side.
#[derive(Clone, Copy)]
struct RowTerm {
    val: TwoFloat,
    abs: f64,
    err: f64,
    inf: bool,
}

/// Per-side precomputed row terms for `O(nnz)` leave-one-out rest activity.
struct RowSideTerms {
    total: TwoFloat,
    abs_total: f64,
    extra_err_total: f64,
    nonzero_count: usize,
    inf_count: usize,
    overflowed: bool,
    terms: Vec<RowTerm>,
}

impl RowSideTerms {
    fn with_capacity(cap: usize) -> Self {
        Self {
            total: TwoFloat::from(0.0),
            abs_total: 0.0,
            extra_err_total: 0.0,
            nonzero_count: 0,
            inf_count: 0,
            overflowed: false,
            terms: Vec::with_capacity(cap),
        }
    }

    fn push_term(&mut self, a: f64, bound: f64) {
        if a == 0.0 {
            self.terms.push(RowTerm {
                val: TwoFloat::from(0.0),
                abs: 0.0,
                err: 0.0,
                inf: false,
            });
            return;
        }
        if !bound.is_finite() {
            self.inf_count += 1;
            self.terms.push(RowTerm {
                val: TwoFloat::from(0.0),
                abs: 0.0,
                err: 0.0,
                inf: true,
            });
            return;
        }
        let Some((prod, err)) = safe_dd_mul(a, bound) else {
            self.inf_count += 1;
            self.terms.push(RowTerm {
                val: TwoFloat::from(0.0),
                abs: 0.0,
                err: 0.0,
                inf: true,
            });
            return;
        };
        let p_abs = prod.hi().abs();
        self.terms.push(RowTerm {
            val: prod,
            abs: p_abs,
            err,
            inf: false,
        });
        if p_abs > 0.0 {
            self.nonzero_count += 1;
        }
        if !self.overflowed {
            let next = self.total + prod;
            let next_abs = self.abs_total + p_abs;
            let next_err = self.extra_err_total + err;
            if !next.is_valid() || !next_abs.is_finite() || !next_err.is_finite() {
                self.overflowed = true;
            } else {
                self.total = next;
                self.abs_total = next_abs;
                self.extra_err_total = next_err;
            }
        }
    }

    /// Return `(rest_dd, rest_abs, rest_extra_err, rest_exact)` for all entries
    /// except `k`, or `None` if any other entry is infinite or accumulation
    /// overflowed.
    fn rest_excluding(&self, k: usize) -> Option<(TwoFloat, f64, f64, bool)> {
        let term_k = self.terms[k];
        let rest_inf = if term_k.inf {
            self.inf_count - 1
        } else {
            self.inf_count
        };
        if rest_inf > 0 || self.overflowed {
            return None;
        }
        let rest_nz = if term_k.abs > 0.0 {
            self.nonzero_count - 1
        } else {
            self.nonzero_count
        };
        if rest_nz <= 1 || term_k.abs > RECOMPUTE_DOMINANCE_RATIO * self.abs_total {
            let mut sum = TwoFloat::from(0.0);
            let mut abs_sum = 0.0;
            let mut extra_err = 0.0;
            for (idx, t) in self.terms.iter().enumerate() {
                if idx == k {
                    continue;
                }
                sum += t.val;
                abs_sum += t.abs;
                extra_err += t.err;
                if !sum.is_valid() || !abs_sum.is_finite() || !extra_err.is_finite() {
                    return None;
                }
            }
            let rest_exact = rest_nz <= 1 && extra_err == 0.0;
            return Some((sum, abs_sum, extra_err, rest_exact));
        }
        let rest = self.total - term_k.val;
        if !rest.is_valid() {
            return None;
        }
        Some((rest, self.abs_total, self.extra_err_total, false))
    }
}

/// Compute an outward-rounded implied bound `(b - rest) / a_ij` in DD.
///
/// Returns `None` when any intermediate overflows or produces a non-finite
/// bound, allowing the caller to skip tightening safely (fail-open). When
/// `b - rest` is exact and `raw * a_ij == b - rest` in exact DD arithmetic,
/// returns `raw` without outward perturbation.
fn implied_bound_outward(
    b: f64,
    rest: (TwoFloat, f64, f64, bool),
    n_terms: usize,
    a_ij: f64,
    is_ub: bool,
) -> Option<f64> {
    let (rest_dd, rest_abs, rest_extra_err, rest_exact) = rest;
    let num_dd = TwoFloat::from(b) - rest_dd;
    if !num_dd.is_valid() {
        return None;
    }
    let quot_dd = num_dd / TwoFloat::from(a_ij);
    if !quot_dd.is_valid() {
        return None;
    }
    let raw = f64::from(quot_dd);
    if !raw.is_finite() {
        return None;
    }
    // Directly-computed 0- or 1-term rest with `lo == 0` makes `b - rest` an
    // exact TwoSum; if `raw * a_ij == num_dd` in exact DD, `raw` is
    // mathematically exact and needs no outward shift.
    let num_exact = rest_exact && rest_dd.lo() == 0.0;
    if num_exact {
        let check = TwoFloat::new_mul(raw, a_ij);
        if check.is_valid() && check == num_dd {
            return Some(raw);
        }
    }
    let num_err = if num_exact {
        0.0
    } else {
        rest_extra_err
            + ACTIVITY_DD_SUM_ULPS * (n_terms.max(1) as f64) * DD_EPS * (b.abs() + rest_abs)
    };
    let margin = num_err / a_ij.abs() + ACTIVITY_DD_SUM_ULPS * DD_EPS * raw.abs();
    if !margin.is_finite() {
        return None;
    }
    if is_ub {
        dd_upper_f64(quot_dd, margin)
    } else {
        dd_lower_f64(quot_dd, margin)
    }
}

/// Apply an implied upper bound to `(old_lb, new_ub)`; returns `false` on
/// proven infeasibility. Clamps `new_ub >= old_lb` so near-boundary hits never
/// emit inverted bounds.
#[inline]
fn apply_implied_ub(implied: Option<f64>, is_int: bool, old_lb: f64, new_ub: &mut f64) -> bool {
    let Some(mut ub) = implied else {
        return true;
    };
    if is_int {
        ub = integer_floor(ub);
    }
    if !ub.is_finite() {
        return true;
    }
    if ub < old_lb - bound_cmp_tol(ub, old_lb) {
        return false;
    }
    if ub < *new_ub - ZERO_TOL {
        *new_ub = ub.max(old_lb);
    }
    true
}

/// Apply an implied lower bound to `(new_lb, old_ub)`; returns `false` on
/// proven infeasibility. Clamps `new_lb <= old_ub` so near-boundary hits never
/// emit inverted bounds.
#[inline]
fn apply_implied_lb(implied: Option<f64>, is_int: bool, old_ub: f64, new_lb: &mut f64) -> bool {
    let Some(mut lb) = implied else {
        return true;
    };
    if is_int {
        lb = integer_ceil(lb);
    }
    if !lb.is_finite() {
        return true;
    }
    if lb > old_ub + bound_cmp_tol(lb, old_ub) {
        return false;
    }
    if lb > *new_lb + ZERO_TOL {
        *new_lb = lb.min(old_ub);
    }
    true
}

/// Zero-allocation plain-`f64` summary of one activity side for fast-path filtering.
#[derive(Clone, Copy)]
struct FastSideSummary {
    sum: f64,
    abs_sum: f64,
    inf_count: usize,
    overflowed: bool,
}

impl FastSideSummary {
    #[inline]
    fn new() -> Self {
        Self {
            sum: 0.0,
            abs_sum: 0.0,
            inf_count: 0,
            overflowed: false,
        }
    }

    #[inline]
    fn push(&mut self, a: f64, bound: f64) {
        if a == 0.0 {
            return;
        }
        if !bound.is_finite() {
            self.inf_count += 1;
            return;
        }
        let c = a * bound;
        if !c.is_finite() {
            self.inf_count += 1;
            return;
        }
        if !self.overflowed {
            self.sum += c;
            self.abs_sum += c.abs();
            if !self.sum.is_finite() || !self.abs_sum.is_finite() {
                self.overflowed = true;
            }
        }
    }

    /// Return `(rest_f64, abs_total)` excluding entry `(a, bound)`, or `None`
    /// if any other entry is infinite or the sum overflowed.
    #[inline]
    fn rest_excluding(&self, a: f64, bound: f64) -> Option<(f64, f64)> {
        let term_inf = a != 0.0 && (!bound.is_finite() || !(a * bound).is_finite());
        let rest_inf = if term_inf {
            self.inf_count - 1
        } else {
            self.inf_count
        };
        if rest_inf > 0 || self.overflowed {
            return None;
        }
        let c = if a == 0.0 || term_inf { 0.0 } else { a * bound };
        Some((self.sum - c, self.abs_sum))
    }
}

/// Build the full double-double [`RowSideTerms`] for one side lazily when the
/// `f64` fast path encounters cancellation, ambiguity, or continuous tightening.
fn build_dd_side(
    entries: &[(usize, f64)],
    bounds: &[(f64, f64)],
    is_lb_side: bool,
) -> RowSideTerms {
    let mut side = RowSideTerms::with_capacity(entries.len());
    for &(j, a_ij) in entries {
        let (lb, ub) = bounds[j];
        if a_ij > 0.0 {
            side.push_term(a_ij, if is_lb_side { lb } else { ub });
        } else if a_ij < 0.0 {
            side.push_term(a_ij, if is_lb_side { ub } else { lb });
        } else {
            side.push_term(0.0, 0.0);
        }
    }
    side
}

/// Fast-path outcome for one implied bound direction before falling back to DD.
enum FastImplied {
    /// Guaranteed no-op (cannot tighten and cannot prove infeasibility).
    NoOp,
    /// Exact integer implied bound proven invariant across the `f64` error interval.
    ExactInt(f64),
    /// Ambiguous, cancelling, non-finite, or continuous tightening: evaluate in DD.
    NeedDd,
}

/// Certify whether plain `f64` bounds on `(b - rest_f64) / a_ij` already prove
/// either a no-op or an unambiguous integer bound; otherwise request DD fallback.
#[inline]
fn classify_fast_implied(
    b: f64,
    rest_f64: f64,
    abs_total: f64,
    n_terms: usize,
    a_ij: f64,
    is_ub: bool,
    is_int: bool,
    old_lb: f64,
    old_ub: f64,
    new_lb: f64,
    new_ub: f64,
) -> FastImplied {
    let raw = (b - rest_f64) / a_ij;
    if !raw.is_finite() {
        return FastImplied::NeedDd;
    }
    let num_err =
        ACTIVITY_RESULT_ULPS * ((n_terms + 2) as f64) * f64::EPSILON * (b.abs() + abs_total);
    let fast_err = num_err / a_ij.abs() + ACTIVITY_RESULT_ULPS * f64::EPSILON * raw.abs();
    if !fast_err.is_finite() {
        return FastImplied::NeedDd;
    }
    let lo = raw - fast_err;
    let hi = raw + fast_err;
    if !lo.is_finite() || !hi.is_finite() {
        return FastImplied::NeedDd;
    }
    if is_ub {
        if lo >= new_ub - ZERO_TOL && lo >= old_lb - bound_cmp_tol(lo, old_lb) {
            return FastImplied::NoOp;
        }
        if is_int {
            let f_lo = integer_floor(lo);
            let f_hi = integer_floor(hi);
            if f_lo == f_hi {
                return FastImplied::ExactInt(f_lo);
            }
        }
    } else {
        if hi <= new_lb + ZERO_TOL && hi <= old_ub + bound_cmp_tol(hi, old_ub) {
            return FastImplied::NoOp;
        }
        if is_int {
            let c_lo = integer_ceil(lo);
            let c_hi = integer_ceil(hi);
            if c_lo == c_hi {
                return FastImplied::ExactInt(c_lo);
            }
        }
    }
    FastImplied::NeedDd
}

/// Propagate implied variable bounds for one constraint row.
///
/// Uses a zero-allocation `f64` fast path with rigorous interval error bounds
/// and falls back lazily to double-double (`TwoFloat`) outward-rounded
/// arithmetic whenever cancellation, near-integer ambiguity, or continuous
/// tightening occurs. When `int_mask[j]` is `true`, the implied bound is
/// rounded (`floor` for ub, `ceil` for lb) with scale-aware drift tolerance.
///
/// Returns `None` when infeasibility is detected. Returns tightened
/// `(j, new_lb, new_ub)` triples (guaranteed `new_lb <= new_ub`) for variables
/// whose bounds changed; unchanged variables are omitted.
pub(crate) fn propagate_row_bounds(
    entries: &[(usize, f64)],
    bounds: &[(f64, f64)],
    ct: ConstraintType,
    b: f64,
    int_mask: Option<&[bool]>,
) -> Option<Vec<(usize, f64, f64)>> {
    if entries.is_empty() || !b.is_finite() {
        return Some(vec![]);
    }

    let n_terms = entries.len();
    let do_le = matches!(ct, ConstraintType::Le | ConstraintType::Eq);
    let do_ge = matches!(ct, ConstraintType::Ge | ConstraintType::Eq);

    let mut lb_fast = FastSideSummary::new();
    let mut ub_fast = FastSideSummary::new();
    for &(j, a_ij) in entries {
        if a_ij == 0.0 {
            continue;
        }
        let (lb, ub) = bounds[j];
        if a_ij > 0.0 {
            if do_le {
                lb_fast.push(a_ij, lb);
            }
            if do_ge {
                ub_fast.push(a_ij, ub);
            }
        } else {
            if do_le {
                lb_fast.push(a_ij, ub);
            }
            if do_ge {
                ub_fast.push(a_ij, lb);
            }
        }
    }

    let mut lb_dd: Option<RowSideTerms> = None;
    let mut ub_dd: Option<RowSideTerms> = None;
    let mut updates = Vec::new();

    for (k, &(j, a_ij)) in entries.iter().enumerate() {
        if a_ij.abs() < ZERO_TOL {
            continue;
        }
        let (old_lb, old_ub) = bounds[j];
        let is_int = int_mask.is_some_and(|m| m[j]);
        let mut new_lb = old_lb;
        let mut new_ub = old_ub;

        if do_le {
            let bound_k = if a_ij > 0.0 { old_lb } else { old_ub };
            if let Some((rest_f64, abs_total)) = lb_fast.rest_excluding(a_ij, bound_k) {
                let is_ub = a_ij > 0.0;
                match classify_fast_implied(
                    b, rest_f64, abs_total, n_terms, a_ij, is_ub, is_int, old_lb, old_ub, new_lb,
                    new_ub,
                ) {
                    FastImplied::NoOp => {}
                    FastImplied::ExactInt(val) => {
                        let ok = if is_ub {
                            apply_implied_ub(Some(val), false, old_lb, &mut new_ub)
                        } else {
                            apply_implied_lb(Some(val), false, old_ub, &mut new_lb)
                        };
                        if !ok {
                            return None;
                        }
                    }
                    FastImplied::NeedDd => {
                        let side =
                            lb_dd.get_or_insert_with(|| build_dd_side(entries, bounds, true));
                        if let Some(rest) = side.rest_excluding(k) {
                            let imp = implied_bound_outward(b, rest, n_terms, a_ij, is_ub);
                            let ok = if is_ub {
                                apply_implied_ub(imp, is_int, old_lb, &mut new_ub)
                            } else {
                                apply_implied_lb(imp, is_int, old_ub, &mut new_lb)
                            };
                            if !ok {
                                return None;
                            }
                        }
                    }
                }
            }
        }

        if do_ge {
            let bound_k = if a_ij > 0.0 { old_ub } else { old_lb };
            if let Some((rest_f64, abs_total)) = ub_fast.rest_excluding(a_ij, bound_k) {
                let is_ub = a_ij < 0.0;
                match classify_fast_implied(
                    b, rest_f64, abs_total, n_terms, a_ij, is_ub, is_int, old_lb, old_ub, new_lb,
                    new_ub,
                ) {
                    FastImplied::NoOp => {}
                    FastImplied::ExactInt(val) => {
                        let ok = if is_ub {
                            apply_implied_ub(Some(val), false, old_lb, &mut new_ub)
                        } else {
                            apply_implied_lb(Some(val), false, old_ub, &mut new_lb)
                        };
                        if !ok {
                            return None;
                        }
                    }
                    FastImplied::NeedDd => {
                        let side =
                            ub_dd.get_or_insert_with(|| build_dd_side(entries, bounds, false));
                        if let Some(rest) = side.rest_excluding(k) {
                            let imp = implied_bound_outward(b, rest, n_terms, a_ij, is_ub);
                            let ok = if is_ub {
                                apply_implied_ub(imp, is_int, old_lb, &mut new_ub)
                            } else {
                                apply_implied_lb(imp, is_int, old_ub, &mut new_lb)
                            };
                            if !ok {
                                return None;
                            }
                        }
                    }
                }
            }
        }

        if new_lb > new_ub + bound_cmp_tol(new_lb, new_ub) {
            return None;
        }
        if new_lb > new_ub {
            if is_int {
                new_lb = old_lb;
                new_ub = old_ub;
            } else {
                let raw_mid = new_lb + 0.5 * (new_ub - new_lb);
                let mid = if old_lb <= old_ub {
                    raw_mid.clamp(old_lb, old_ub)
                } else {
                    raw_mid
                };
                new_lb = mid;
                new_ub = mid;
            }
        }

        let lb_changed = new_lb != old_lb && (new_lb - old_lb).abs() > ZERO_TOL;
        let ub_changed = new_ub != old_ub && (new_ub - old_ub).abs() > ZERO_TOL;
        if lb_changed || ub_changed {
            updates.push((j, new_lb, new_ub));
        }
    }

    Some(updates)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEG_INF: f64 = f64::NEG_INFINITY;
    const POS_INF: f64 = f64::INFINITY;

    #[test]
    fn finite_bounds_positive_and_negative_coeffs() {
        // row: 2 x0 - 3 x1, x0 ∈ [1, 4], x1 ∈ [-2, 5]
        // lb = 2*1 + (-3)*5 = -13, ub = 2*4 + (-3)*(-2) = 14
        let entries = vec![(0, 2.0), (1, -3.0)];
        let bounds = vec![(1.0, 4.0), (-2.0, 5.0)];
        let (lb, ub, lf, uf) = activity_range(&entries, &bounds, None);
        assert!(lf && uf);
        assert!((lb - (-13.0)).abs() < 1e-12);
        assert!((ub - 14.0).abs() < 1e-12);
    }

    #[test]
    fn infinite_lower_bound_marks_lb_infinite_for_positive_coeff() {
        let entries = vec![(0, 1.5)];
        let bounds = vec![(NEG_INF, 10.0)];
        let (_, ub, lf, uf) = activity_range(&entries, &bounds, None);
        assert!(!lf);
        assert!(uf);
        assert!((ub - 15.0).abs() < 1e-12);
    }

    #[test]
    fn infinite_upper_bound_with_negative_coeff_flips_lb_flag() {
        // a < 0 + ub = +inf -> lb_finite=false; lb_j finite -> ub finite
        let entries = vec![(0, -2.0)];
        let bounds = vec![(1.0, POS_INF)];
        let (_, ub, lf, uf) = activity_range(&entries, &bounds, None);
        assert!(!lf);
        assert!(uf);
        assert!((ub - (-2.0)).abs() < 1e-12);
    }

    #[test]
    fn zero_coefficient_is_skipped() {
        let entries = vec![(0, 0.0), (1, 1.0)];
        let bounds = vec![(NEG_INF, POS_INF), (2.0, 3.0)];
        let (lb, ub, lf, uf) = activity_range(&entries, &bounds, None);
        // x0 has infinite bounds but coeff=0, so flags remain true.
        assert!(lf && uf);
        assert!((lb - 2.0).abs() < 1e-12);
        assert!((ub - 3.0).abs() < 1e-12);
    }

    #[test]
    fn exclude_col_skips_target_entry() {
        // Same row as test 1 but excluding column 1; result must match a row
        // with only (0, 2.0) over x0 ∈ [1, 4].
        let entries = vec![(0, 2.0), (1, -3.0)];
        let bounds = vec![(1.0, 4.0), (-2.0, 5.0)];
        let (lb, ub, lf, uf) = activity_range(&entries, &bounds, Some(1));
        assert!(lf && uf);
        assert!((lb - 2.0).abs() < 1e-12);
        assert!((ub - 8.0).abs() < 1e-12);
    }

    #[test]
    fn empty_row_yields_zero_finite() {
        let (lb, ub, lf, uf) = activity_range(&[], &[(0.0, 1.0)], None);
        assert!(lf && uf);
        assert_eq!(lb, 0.0);
        assert_eq!(ub, 0.0);
    }

    #[test]
    fn both_directions_infinite() {
        // x0 free, coeff positive -> both flags should be false.
        let entries = vec![(0, 1.0)];
        let bounds = vec![(NEG_INF, POS_INF)];
        let (_, _, lf, uf) = activity_range(&entries, &bounds, None);
        assert!(!lf && !uf);
    }

    #[test]
    fn propagate_catastrophic_cancellation_preserves_integer_feasible_point() {
        // 1e16*y1 - 0.6*z - 1e16*y2 + x <= 0.5 with y1=y2=1, z in [0,1], x in [1,2] int.
        // Exact implied ub for x is 0.5 - (-0.6) = 1.1 -> floor = 1 (x = 1 feasible).
        let entries = vec![(0, 1e16), (1, -0.6), (2, -1e16), (3, 1.0)];
        let bounds = vec![(1.0, 1.0), (0.0, 1.0), (1.0, 1.0), (1.0, 2.0)];
        let mask = [false, false, false, true];
        let updates = propagate_row_bounds(&entries, &bounds, ConstraintType::Le, 0.5, Some(&mask))
            .expect("x=1, z=1 is feasible");
        let x_update = updates.iter().find(|&&(j, _, _)| j == 3);
        assert_eq!(x_update, Some(&(3, 1.0, 1.0)));
    }

    #[test]
    fn propagate_rest_subtraction_absorption_preserves_feasible_point() {
        // 1e16*y - 0.9*z + 0.5*x <= 1e16 with y=1, z=1, x in [1,2] int.
        // Exact implied ub for x is 0.9 / 0.5 = 1.8 -> floor = 1 (x = 1 feasible).
        let entries = vec![(0, 1e16), (1, -0.9), (2, 0.5)];
        let bounds = vec![(1.0, 1.0), (1.0, 1.0), (1.0, 2.0)];
        let mask = [false, false, true];
        let updates =
            propagate_row_bounds(&entries, &bounds, ConstraintType::Le, 1e16, Some(&mask))
                .expect("x=1 is feasible");
        let x_update = updates.iter().find(|&&(j, _, _)| j == 2);
        assert_eq!(x_update, Some(&(2, 1.0, 1.0)));
    }

    #[test]
    fn propagate_finite_sum_overflow_fails_open_not_infeasible() {
        // 1e308*y1 + 1e308*y2 - 1.5e308*y3 - 1e308*y4 + x <= 10: exact sum is -0.5e308 + x <= 10.
        let entries = vec![(0, 1e308), (1, 1e308), (2, -1.5e308), (3, -1e308), (4, 1.0)];
        let bounds = vec![(1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (1.0, 1.0), (0.0, 5.0)];
        let (_, _, lf, _) = activity_range(&entries, &bounds, None);
        assert!(!lf, "overflowing finite sum must fail open as non-finite");
        let updates = propagate_row_bounds(&entries, &bounds, ConstraintType::Le, 10.0, None);
        assert!(
            updates.is_some(),
            "overflow must never trigger false Infeasible"
        );
    }

    #[test]
    fn propagate_division_overflow_never_emits_degenerate_infinite_bounds() {
        // 1e-10 * x <= -1e308 -> (-1e308) / 1e-10 overflows to -inf.
        let entries_le = vec![(0, 1e-10)];
        let bounds_le = vec![(NEG_INF, 0.0)];
        let updates_le =
            propagate_row_bounds(&entries_le, &bounds_le, ConstraintType::Le, -1e308, None)
                .expect("must not declare infeasible on division overflow");
        for &(_, lb, ub) in &updates_le {
            assert!(
                lb.is_finite() || ub.is_finite(),
                "must not emit (-inf, -inf)"
            );
            assert!(lb <= ub);
        }

        // 1e-10 * x >= 1e308 -> (+1e308) / 1e-10 overflows to +inf.
        let bounds_ge = vec![(0.0, POS_INF)];
        let updates_ge =
            propagate_row_bounds(&entries_le, &bounds_ge, ConstraintType::Ge, 1e308, None)
                .expect("must not declare infeasible on division overflow");
        for &(_, lb, ub) in &updates_ge {
            assert!(
                lb.is_finite() || ub.is_finite(),
                "must not emit (+inf, +inf)"
            );
            assert!(lb <= ub);
        }
    }

    #[test]
    fn propagate_large_integer_scale_aware_rounding_preserves_exact_integer() {
        // 0.1 * x <= 0.1 * 100_000_001 with integer x in [100_000_001, 100_000_005].
        let k = 100_000_001.0_f64;
        let entries = vec![(0, 0.1)];
        let bounds = vec![(k, k + 4.0)];
        let mask = [true];
        let updates =
            propagate_row_bounds(&entries, &bounds, ConstraintType::Le, 0.1 * k, Some(&mask))
                .expect("x = 100_000_001 is feasible");
        assert_eq!(updates, vec![(0, k, k)]);

        // Symmetric Ge (ceil): 0.1 * x >= 0.1 * 100_000_001 with x in [k-4, k].
        let bounds_ge = vec![(k - 4.0, k)];
        let updates_ge = propagate_row_bounds(
            &entries,
            &bounds_ge,
            ConstraintType::Ge,
            0.1 * k,
            Some(&mask),
        )
        .expect("x = 100_000_001 is feasible for Ge");
        assert_eq!(updates_ge, vec![(0, k, k)]);
    }

    #[test]
    fn propagate_small_coeff_amplification_outward_rounding_preserves_integer() {
        // y1 + y2 + 1e-11*x <= 10000 with y1=10000, y2=-1e-11, x in [1, 10] int.
        // Exact implied ub is (10000 - (10000 - 1e-11)) / 1e-11 = 1.0.
        let entries = vec![(0, 1.0), (1, 1.0), (2, 1e-11)];
        let bounds = vec![(10000.0, 10000.0), (-1e-11, -1e-11), (1.0, 10.0)];
        let mask = [false, false, true];
        let updates =
            propagate_row_bounds(&entries, &bounds, ConstraintType::Le, 10000.0, Some(&mask))
                .expect("x = 1 is exact feasible integer");
        let x_update = updates.iter().find(|&&(j, _, _)| j == 2);
        assert_eq!(x_update, Some(&(2, 1.0, 1.0)));
    }

    #[test]
    fn propagate_near_boundary_never_emits_inverted_bounds() {
        // x <= 1.0 - 5e-13 when x in [1.0, 2.0]: within ZERO_TOL of old_lb -> must clamp lb <= ub.
        let entries = vec![(0, 1.0)];
        let bounds = vec![(1.0, 2.0)];
        let updates =
            propagate_row_bounds(&entries, &bounds, ConstraintType::Le, 1.0 - 5e-13, None)
                .expect("within ZERO_TOL of old_lb is not proven infeasible");
        for &(_, lb, ub) in &updates {
            assert!(
                lb <= ub,
                "must never emit inverted bounds: lb={lb}, ub={ub}"
            );
        }
    }

    #[test]
    fn propagate_sub_zero_tol_entry_contributes_to_activity_without_dividing() {
        // x + 1e-13*y <= 0 with x in [1,2], y in [-1e14, 0]: x=1, y=-1e14 is feasible (-9 <= 0).
        let entries = vec![(0, 1.0), (1, 1e-13)];
        let bounds = vec![(1.0, 2.0), (-1e14, 0.0)];
        let updates = propagate_row_bounds(&entries, &bounds, ConstraintType::Le, 0.0, None)
            .expect("x=1, y=-1e14 is feasible");
        assert!(
            updates.is_empty(),
            "sub-ZERO_TOL coeff must participate in x activity and not divide y: {updates:?}"
        );
    }

    #[test]
    fn public_api_tiny_coeff_preserves_feasibility_and_optimum_across_lp_qp_milp_miqp() {
        use crate::lp::solve_lp_with;
        use crate::mip::{solve_milp, solve_miqp, MilpProblem, MiqpProblem};
        use crate::options::{MipConfig, SolverOptions};
        use crate::problem::{LpProblem, SolveStatus};
        use crate::qp::{solve_qp_with, QpProblem};
        use otspot_num::sparse::CscMatrix;

        let opts = SolverOptions::default();
        let mip_cfg = MipConfig::default();

        // Case 1: x + 1e-13*y <= 0, x in [1,2], min x -> true opt obj = 1.0
        // Test fixed, bounded, and half-unbounded y.
        for &(y_lb, y_ub) in &[(-1e14, -1e14), (-1e14, 0.0), (NEG_INF, 0.0)] {
            let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1e-13], 1, 2).unwrap();
            let lp = LpProblem::new_general(
                vec![1.0, 0.0],
                a.clone(),
                vec![0.0],
                vec![ConstraintType::Le],
                vec![(1.0, 2.0), (y_lb, y_ub)],
                None,
            )
            .unwrap();
            let lp_res = solve_lp_with(&lp, &opts);
            assert_eq!(lp_res.status, SolveStatus::Optimal, "LP y=({y_lb},{y_ub})");
            assert!(
                (lp_res.objective - 1.0).abs() < 1e-5,
                "LP obj={}",
                lp_res.objective
            );

            let milp = MilpProblem::new(lp.clone(), vec![0]).unwrap();
            let milp_res = solve_milp(&milp, &opts, &mip_cfg);
            assert_eq!(
                milp_res.status,
                SolveStatus::Optimal,
                "MILP y=({y_lb},{y_ub})"
            );
            assert!(
                (milp_res.objective - 1.0).abs() < 1e-5,
                "MILP obj={}",
                milp_res.objective
            );

            // Strongly convex QP: min 0.5*x^2 + 0*y s.t. same row -> true opt at x=1, obj=0.5.
            let q = CscMatrix::from_triplets(&[0], &[0], &[1.0], 2, 2).unwrap();
            let qp = QpProblem::new(
                q,
                vec![0.0, 0.0],
                a,
                vec![0.0],
                vec![(1.0, 2.0), (y_lb, y_ub)],
                vec![ConstraintType::Le],
            )
            .unwrap();
            let qp_res = solve_qp_with(&qp, &opts);
            assert_eq!(qp_res.status, SolveStatus::Optimal, "QP y=({y_lb},{y_ub})");
            assert!(
                (qp_res.objective - 0.5).abs() < 1e-5,
                "QP obj={}",
                qp_res.objective
            );

            let miqp = MiqpProblem::new(qp, vec![0]).unwrap();
            let miqp_res = solve_miqp(&miqp, &opts, &mip_cfg);
            assert_eq!(
                miqp_res.status,
                SolveStatus::Optimal,
                "MIQP y=({y_lb},{y_ub})"
            );
            assert!(
                (miqp_res.objective - 0.5).abs() < 1e-5,
                "MIQP obj={}",
                miqp_res.objective
            );
        }

        // Case 2: min -x s.t. x + 1e-13*y <= 0, x in [0,1], y in [-1e14, 0] -> true opt x=1, obj=-1.0.
        let a2 = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1e-13], 1, 2).unwrap();
        let lp2 = LpProblem::new_general(
            vec![-1.0, 0.0],
            a2.clone(),
            vec![0.0],
            vec![ConstraintType::Le],
            vec![(0.0, 1.0), (-1e14, 0.0)],
            None,
        )
        .unwrap();
        let milp2 = MilpProblem::new(lp2, vec![0]).unwrap();
        let milp2_res = solve_milp(&milp2, &opts, &mip_cfg);
        assert_eq!(milp2_res.status, SolveStatus::Optimal);
        assert!(
            (milp2_res.objective - (-1.0)).abs() < 1e-5,
            "MILP must reach x=1 (obj=-1), got {}",
            milp2_res.objective
        );

        // MIQP: min 0.25*x^2 - x s.t. x + 1e-13*y <= 0, x in {0,1}, y in [-1e14,0] -> opt x=1, obj=-0.75.
        let q2 = CscMatrix::from_triplets(&[0], &[0], &[0.5], 2, 2).unwrap();
        let qp2 = QpProblem::new(
            q2,
            vec![-1.0, 0.0],
            a2,
            vec![0.0],
            vec![(0.0, 1.0), (-1e14, 0.0)],
            vec![ConstraintType::Le],
        )
        .unwrap();
        let miqp2 = MiqpProblem::new(qp2, vec![0]).unwrap();
        let miqp2_res = solve_miqp(&miqp2, &opts, &mip_cfg);
        assert_eq!(miqp2_res.status, SolveStatus::Optimal);
        assert!(
            (miqp2_res.objective - (-0.75)).abs() < 1e-5,
            "MIQP must reach x=1 (obj=-0.75), got {}",
            miqp2_res.objective
        );
    }

    #[test]
    fn public_api_milp_numerical_edge_cases_preserve_integer_optimum() {
        use crate::mip::{solve_milp, MilpProblem};
        use crate::options::{MipConfig, SolverOptions};
        use crate::problem::{LpProblem, SolveStatus};
        use otspot_num::sparse::CscMatrix;

        let opts = SolverOptions::default();
        let mip_cfg = MipConfig::default();

        // 1. Catastrophic cancellation: 1e16*y1 - 0.6*z - 1e16*y2 + x <= 0.5, x in [1,2] int.
        let a1 = CscMatrix::from_triplets(
            &[0, 0, 0, 0],
            &[0, 1, 2, 3],
            &[1e16, -0.6, -1e16, 1.0],
            1,
            4,
        )
        .unwrap();
        let lp1 = LpProblem::new_general(
            vec![0.0, 0.0, 0.0, 1.0],
            a1,
            vec![0.5],
            vec![ConstraintType::Le],
            vec![(1.0, 1.0), (0.0, 1.0), (1.0, 1.0), (1.0, 2.0)],
            None,
        )
        .unwrap();
        let res1 = solve_milp(&MilpProblem::new(lp1, vec![3]).unwrap(), &opts, &mip_cfg);
        assert_eq!(res1.status, SolveStatus::Optimal, "cancellation MILP");
        assert!((res1.objective - 1.0).abs() < 1e-5);

        // 2. Large integer scale: 0.1*x <= 0.1*100_000_001, x in [100_000_001, 100_000_005] int.
        let k = 100_000_001.0_f64;
        let a2 = CscMatrix::from_triplets(&[0], &[0], &[0.1], 1, 1).unwrap();
        let lp2 = LpProblem::new_general(
            vec![1.0],
            a2,
            vec![0.1 * k],
            vec![ConstraintType::Le],
            vec![(k, k + 4.0)],
            None,
        )
        .unwrap();
        let res2 = solve_milp(&MilpProblem::new(lp2, vec![0]).unwrap(), &opts, &mip_cfg);
        assert_eq!(res2.status, SolveStatus::Optimal, "large integer MILP");
        assert!((res2.objective - k).abs() < 1e-3);

        // 3. 1/|a| amplification: y1 + y2 + 1e-11*x <= 10000, y1=10000, y2=-1e-11, x in [1,10] int.
        let a3 =
            CscMatrix::from_triplets(&[0, 0, 0], &[0, 1, 2], &[1.0, 1.0, 1e-11], 1, 3).unwrap();
        let lp3 = LpProblem::new_general(
            vec![0.0, 0.0, 1.0],
            a3,
            vec![10000.0],
            vec![ConstraintType::Le],
            vec![(10000.0, 10000.0), (-1e-11, -1e-11), (1.0, 10.0)],
            None,
        )
        .unwrap();
        let res3 = solve_milp(&MilpProblem::new(lp3, vec![2]).unwrap(), &opts, &mip_cfg);
        assert_eq!(
            res3.status,
            SolveStatus::Optimal,
            "1/|a| amplification MILP"
        );
        assert!((res3.objective - 1.0).abs() < 1e-5);
    }

    #[test]
    fn public_api_tiny_coeff_sweep_constraint_types_and_permutations() {
        use crate::lp::solve_lp_with;
        use crate::options::SolverOptions;
        use crate::presolve::run_presolve;
        use crate::problem::{LpProblem, SolveStatus};
        use otspot_num::sparse::CscMatrix;

        let opts = SolverOptions::default();
        let opts_no_pre = SolverOptions {
            presolve: false,
            ..Default::default()
        };

        for &tiny in &[2e-15_f64, 1e-14, 1e-13, 5e-13] {
            let y_mag = 10.0 / tiny;
            for &ct in &[ConstraintType::Le, ConstraintType::Ge, ConstraintType::Eq] {
                for &swap_cols in &[false, true] {
                    // Constraint: x + tiny*y {ct} 0, x in [1, 2], y chosen so x=1 is feasible.
                    let (a_x, a_y, y_bounds) = match ct {
                        ConstraintType::Le => (1.0, tiny, (-y_mag, 0.0)),
                        ConstraintType::Ge => (-1.0, -tiny, (-y_mag, 0.0)),
                        ConstraintType::Eq => (1.0, tiny, (-y_mag, 0.0)),
                    };
                    let (c, cols, vals, bounds) = if swap_cols {
                        (
                            vec![0.0, 1.0],
                            [0, 1],
                            [a_y, a_x],
                            vec![y_bounds, (1.0, 2.0)],
                        )
                    } else {
                        (
                            vec![1.0, 0.0],
                            [0, 1],
                            [a_x, a_y],
                            vec![(1.0, 2.0), y_bounds],
                        )
                    };
                    let a = CscMatrix::from_triplets(&[0, 0], &cols, &vals, 1, 2).unwrap();
                    let lp =
                        LpProblem::new_general(c, a, vec![0.0], vec![ct], bounds, None).unwrap();

                    // Presolve must never declare this feasible LP infeasible.
                    let pre = run_presolve(&lp, None)
                        .expect("presolve must not declare feasible tiny-coeff LP infeasible");
                    if ct == ConstraintType::Eq {
                        assert_eq!(
                            pre.reduced_problem.a.nnz(),
                            2,
                            "presolve must keep tiny coeff in Eq row: tiny={tiny:e} swap={swap_cols}"
                        );
                    }

                    // Le/Ge and solvable Eq cases must solve to the exact optimum obj = 1.0.
                    let res_off = solve_lp_with(&lp, &opts_no_pre);
                    if ct != ConstraintType::Eq || res_off.status == SolveStatus::Optimal {
                        let res = solve_lp_with(&lp, &opts);
                        assert_eq!(
                            res.status,
                            SolveStatus::Optimal,
                            "tiny={tiny:e} ct={ct:?} swap={swap_cols}"
                        );
                        assert!(
                            (res.objective - 1.0).abs() < 1e-4,
                            "tiny={tiny:e} ct={ct:?} swap={swap_cols} obj={}",
                            res.objective
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn presolve_parallel_and_dual_fixing_respect_sub_zero_tol_coeffs() {
        use crate::lp::solve_lp_with;
        use crate::options::SolverOptions;
        use crate::problem::{LpProblem, SolveStatus};
        use otspot_num::sparse::CscMatrix;

        let opts = SolverOptions::default();

        // 1. Opposite-sign tiny coeff rows must NOT be merged as parallel:
        //    x + 1e-13*y <= 0 and x - 1e-13*y <= 0 with x in [1, 2], y in [-1e14, 1e14]
        //    Summing both rows gives 2*x <= 0, contradicting x >= 1 -> truly Infeasible.
        //    (If step9 falsely dropped one row, the remaining single row would be feasible!)
        let a_par = CscMatrix::from_triplets(
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1e-13, 1.0, -1e-13],
            2,
            2,
        )
        .unwrap();
        let lp_par = LpProblem::new_general(
            vec![1.0, 0.0],
            a_par,
            vec![0.0, 0.0],
            vec![ConstraintType::Le, ConstraintType::Le],
            vec![(1.0, 2.0), (-1e14, 1e14)],
            None,
        )
        .unwrap();
        let res_par = solve_lp_with(&lp_par, &opts);
        assert_eq!(
            res_par.status,
            SolveStatus::Infeasible,
            "opposite-sign sub-ZERO_TOL rows must not collapse into a single feasible row"
        );

        // 2. Dual fixing must respect tiny coeff sign:
        //    min -1e-6 * y s.t. 1e-13 * y <= -1, y in [-2e13, 0] -> feasible at y = -1e13,
        //    must NOT fix y = 0 (which violates 1e-13*0 <= -1 and yields false Infeasible).
        let a_df = CscMatrix::from_triplets(&[0], &[0], &[1e-13], 1, 1).unwrap();
        let lp_df = LpProblem::new_general(
            vec![-1e-6],
            a_df,
            vec![-1.0],
            vec![ConstraintType::Le],
            vec![(-2e13, 0.0)],
            None,
        )
        .unwrap();
        let res_df = solve_lp_with(&lp_df, &opts);
        assert_eq!(
            res_df.status,
            SolveStatus::Optimal,
            "dual fixing must respect sub-ZERO_TOL constraint pressure"
        );
        assert!((res_df.solution[0] - (-1e13)).abs() <= 1e7);
    }

    #[test]
    fn propagate_rest_excluding_preserves_nonzero_dd_low_part_without_false_exactness() {
        // Two nonzero terms where `term_1` has an exact nonzero DD low part (`lo < 0`)
        // that would be lost if `total - term_0` were treated as exact:
        // a_1 = -(2^50 + 2^-2), x_1 = 2^50 + 2^-2 -> exact product = -(2^100 + 2^49 + 2^-4),
        // so hi = -(2^100 + 2^49) and lo = -2^-4.
        // With b = hi, b - a_1*x_1 = +2^-4 > 0, so a_0*x_0 <= +2^-4 allows x_0 = 1000.0
        // for a_0 = 2^-30 (~9.3e-10 >= ZERO_TOL).
        let a_0 = 2.0_f64.powi(-30);
        let factor = 2.0_f64.powi(50) + 2.0_f64.powi(-2);
        let a_1 = -factor;
        let prod_1 = TwoFloat::new_mul(a_1, factor);
        assert!(
            prod_1.lo() < 0.0,
            "fixture requires negative exact DD low part"
        );
        let b = prod_1.hi();
        let entries = vec![(0, a_0), (1, a_1)];
        let bounds = vec![(1000.0, 2000.0), (factor, factor)];
        let updates = propagate_row_bounds(&entries, &bounds, ConstraintType::Le, b, None)
            .expect("x_0 = 1000.0 is strictly feasible because b - a_1*x_1 = +2^-4 >> a_0*1000");
        for &(_, lb, ub) in &updates {
            assert!(ub >= 2000.0 - 1e-6 && lb <= 1000.0 + 1e-6);
        }
    }

    #[test]
    fn qp_phase2_does_not_pair_same_sign_tiny_coeff_le_rows_as_equality() {
        use crate::options::SolverOptions;
        use crate::qp::{solve_qp_with, QpProblem};
        use otspot_num::sparse::CscMatrix;

        // x + 1e-13*y <= 0 AND -x + 1e-13*y <= 0 with x in [-1, 1], y in [-1e14, 0].
        // Feasible at x = 0.5, y = -1e14 (both LHS <= -9.5 <= 0)!
        // If qp_phase2 falsely paired the two rows as x + 1e-13*y = 0, x would be forced
        // to -1e-13*y instead of minimizing 0.5*(x-1)^2 + 0.5*1e-26*y^2 at x=1, y=-1e14.
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 1e-26], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1e-13, -1.0, 1e-13],
            2,
            2,
        )
        .unwrap();
        let qp = QpProblem::new(
            q,
            vec![-1.0, 0.0],
            a,
            vec![0.0, 0.0],
            vec![(-1.0, 1.0), (-1e14, 0.0)],
            vec![ConstraintType::Le, ConstraintType::Le],
        )
        .unwrap();
        let res = solve_qp_with(&qp, &SolverOptions::default());
        assert_eq!(res.status, crate::problem::SolveStatus::Optimal);
        assert!(
            (res.solution[0] - 1.0).abs() < 1e-3,
            "x must reach 1.0 (true optimum), got {:?}",
            res.solution
        );
    }

    #[test]
    fn qp_presolve_singleton_ineq_near_crossing_bounds_never_panics() {
        use crate::options::SolverOptions;
        use crate::qp::{solve_qp_with, QpProblem};
        use otspot_num::sparse::CscMatrix;

        // Singleton row -0.7101981681049911 * x0 <= 0.5 implies x0 >= -0.7040288506152317,
        // while box ub is 1 ulp below (-0.7040288506152318). step9 must not leave an
        // inverted (lb > ub) pair that panics step10's propagate_row_bounds clamp.
        let a_00 = -0.7101981681049911_f64;
        let ub_x0 = (0.5_f64 / a_00).next_down();
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1.0, 1.0], 2, 2).unwrap();
        let a = CscMatrix::from_triplets(
            &[0, 1, 1],
            &[0, 0, 1],
            &[a_00, 0.16929726382996918, 0.9093346814622358],
            2,
            2,
        )
        .unwrap();
        let qp = QpProblem::new(
            q,
            vec![0.5, 0.0],
            a,
            vec![0.5, 0.5],
            vec![
                (-1.6947923512776706, ub_x0),
                (-1.9803295910783885, 1.9803295910783885),
            ],
            vec![ConstraintType::Le, ConstraintType::Le],
        )
        .unwrap();
        let res = solve_qp_with(&qp, &SolverOptions::default());
        assert!(
            res.objective.is_finite() || res.status == crate::problem::SolveStatus::Infeasible,
            "unexpected result status={:?} obj={}",
            res.status,
            res.objective
        );
    }
}
