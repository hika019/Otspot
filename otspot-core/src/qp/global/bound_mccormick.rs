//! McCormick envelope lower bound (Phase 5 非凸 QP 大域最適化)。
//!
//! 各 bilinear 項 `x_i x_j` を新変数 `w_{ij}` に置換し、box 上の convex 包絡
//! (McCormick 1976) を 4 本の線形不等式で表現する。lifted 空間 `(x, w)` 上で
//! QP は線形になり、box + 元線形制約 + McCormick の LP 最小値が原問題 lb。
//!
//! α-BB は box 全体に保守的 α を取るため bilinear-rich で緩むが、McCormick は
//! 項ごとに凸包絡を張るため格段に tight。caller は両者の `max` で統合する。
//! 半無限 box (l_i / u_i = ±∞) では `None` を返し fall back する。

use std::collections::BTreeMap;
use std::time::Instant;

use crate::options::SolverOptions;
use crate::problem::{ConstraintType, SolverResult};
use crate::qp::problem::QpProblem;
use crate::tolerances::REDUCED_COST_ZERO_TOL;
use otspot_num::sparse::CscMatrix;
use twofloat::TwoFloat;

use super::bound::{
    add_err_up, all_bounds_finite, certified_convex_qp_dual_lower_bound, dd_lower_f64, dd_sum_err,
    dd_upper_f64, mul_err_up, safe_dd_mul, MIN_SUBNORMAL,
};

/// 1 つの off-diag bilinear 項に対する McCormick 不等式数 (LB×2 + UB×2)。
const MCCORMICK_INEQ_PER_OFF_DIAG: usize = 4;

/// 対角 (x²) 項に対する McCormick 不等式数 (端点接線 LB×2 + secant UB×1)。
const MCCORMICK_INEQ_PER_DIAG: usize = 3;

#[cfg(test)]
/// McCormick lower bound on the given box.
///
/// `Some(lb)`: lifted LP が `Optimal` かつ双対下界が有限に認証できた場合、`lb` は
/// 元問題の certified lower bound。
/// `None`: semi-infinite box / Q が実質ゼロ / LP 非最適 / 双対認証不能の場合。
/// caller は他の lb 経路に倒す。
pub(crate) fn mccormick_lower_bound(
    problem: &QpProblem,
    node_bounds: &[(f64, f64)],
    base_opts: &SolverOptions,
    deadline: Option<Instant>,
) -> Option<f64> {
    solve_lifted_lp(
        problem,
        node_bounds,
        base_opts,
        deadline,
        /* include_envelope = */ true,
    )
}

/// 共通 driver: lifted LP を構築 (`include_envelope=false` で McCormick 不等式を省略) し
/// `solve_qp_with` 経由で解いた双対解から独立に certified lower bound を算出する。
/// `false` 経路は in-source unit test の no-op teeth proof 専用。
#[cfg(test)]
fn solve_lifted_lp(
    problem: &QpProblem,
    node_bounds: &[(f64, f64)],
    base_opts: &SolverOptions,
    deadline: Option<Instant>,
    include_envelope: bool,
) -> Option<f64> {
    if problem.has_qcqp_constraints() || !all_bounds_finite(node_bounds) {
        return None;
    }
    let pairs = try_collect_bilinear_pairs(&problem.q)?;
    if pairs.is_empty() {
        return None;
    }
    let (mut lifted, model_err) =
        build_mccormick_lp(problem, node_bounds, &pairs, include_envelope)?;
    solve_prepared(&mut lifted, model_err, base_opts, deadline)
}

fn solve_prepared(
    lifted: &mut QpProblem,
    model_err: f64,
    base_opts: &SolverOptions,
    deadline: Option<Instant>,
) -> Option<f64> {
    let (extra_offset_dd, subpricing_err) = extract_subpricing_objective_terms_dd(lifted)?;
    let extra_err = add_err_up(model_err, subpricing_err);
    if !extra_err.is_finite() {
        return None;
    }
    let mut opts = base_opts.clone();
    opts.multistart = None;
    opts.global_optimization = None;
    // sub-solve hygiene: 元問題向け warm hint は lifted 空間で dim も active set も
    // 異なるため、3 種すべて消去する (warm_start_qp 単独消去では不十分)。
    opts.warm_start = None;
    opts.warm_start_qp = None;
    opts.warm_start_lp = None;
    opts.deadline = deadline;
    let res: SolverResult = crate::qp::solve_qp_with(lifted, &opts);
    certified_convex_qp_dual_lower_bound(lifted, &res, extra_offset_dd, extra_err)
}

/// Move terms invisible to simplex reduced-cost pricing into an independent
/// double-double box lower bound, returning `(offset_dd, error_bound)`.
fn extract_subpricing_objective_terms_dd(lifted: &mut QpProblem) -> Option<(TwoFloat, f64)> {
    if !lifted.obj_offset.is_finite() {
        return None;
    }
    let mut acc = TwoFloat::from(lifted.obj_offset);
    let mut abs_sum = lifted.obj_offset.abs();
    let mut extra_err = 0.0_f64;
    let mut count = 1usize;
    lifted.obj_offset = 0.0;
    for (coefficient, &(lower, upper)) in lifted.c.iter_mut().zip(&lifted.bounds) {
        if *coefficient != 0.0 && coefficient.abs() <= REDUCED_COST_ZERO_TOL {
            let (p_lo, e_lo) = safe_dd_mul(*coefficient, lower)?;
            let (p_hi, e_hi) = safe_dd_mul(*coefficient, upper)?;
            let mn = if p_lo <= p_hi { p_lo } else { p_hi };
            let e_mn = e_lo.max(e_hi);
            acc += mn;
            abs_sum = add_err_up(abs_sum, mn.hi().abs());
            extra_err = add_err_up(extra_err, e_mn);
            count += 1;
            if !acc.is_valid() || !abs_sum.is_finite() || !extra_err.is_finite() {
                return None;
            }
            *coefficient = 0.0;
        }
    }
    let err = add_err_up(extra_err, dd_sum_err(count, abs_sum));
    err.is_finite().then_some((acc, err))
}

/// Move terms invisible to simplex reduced-cost pricing into an independent
/// box lower bound. Relaxing their correlations can only lower the bound.
#[cfg(test)]
fn extract_subpricing_objective_terms(lifted: &mut QpProblem) -> f64 {
    let (acc, err) =
        extract_subpricing_objective_terms_dd(lifted).expect("finite subpricing extraction");
    dd_lower_f64(acc, err).expect("finite subpricing correction")
}

/// 1 unordered pair (i ≤ j) と objective 係数 `0.5 · (Q[i,j] + Q[j,i])` および
/// `f64` 格納丸め誤差の上界 `coef_err`。
#[derive(Clone, Copy)]
struct BilinearTerm {
    i: usize,
    j: usize,
    /// w_{ij} に乗じる係数。`0.5 x'Q x` を lifted 表現 `Σ coef · w` に書き直したときの値。
    coef: f64,
    /// `|coef - 0.5 · (Q[i,j] + Q[j,i])|` の厳密上界。
    coef_err: f64,
}

/// Q の nnz 全 entry を unordered (i, j) で DD 集約してから `0.5` を乗じる。
/// サブノーマル成分の消失を防ぎ、非対称 Q での丸め誤差も `coef_err` として保持する。
fn try_collect_bilinear_pairs(q: &CscMatrix) -> Option<Vec<BilinearTerm>> {
    let mut acc: BTreeMap<(usize, usize), (TwoFloat, f64, usize)> = BTreeMap::new();
    for col in 0..q.ncols() {
        for k in q.col_ptr()[col]..q.col_ptr()[col + 1] {
            let row = q.row_ind()[k];
            let v = q.values()[k];
            if !v.is_finite() {
                return None;
            }
            if v == 0.0 {
                continue;
            }
            let key = if row <= col { (row, col) } else { (col, row) };
            let entry = acc.entry(key).or_insert((TwoFloat::from(0.0), 0.0, 0));
            entry.0 += TwoFloat::from(v);
            entry.1 = add_err_up(entry.1, v.abs());
            entry.2 += 1;
            if !entry.0.is_valid() || !entry.1.is_finite() {
                return None;
            }
        }
    }
    let mut out = Vec::with_capacity(acc.len());
    for ((i, j), (sum_dd, abs_sum, cnt)) in acc {
        if sum_dd == TwoFloat::from(0.0) && cnt <= 2 {
            continue;
        }
        let coef_dd = TwoFloat::from(0.5) * sum_dd;
        if !coef_dd.is_valid() {
            return None;
        }
        let coef = coef_dd.hi();
        if !coef.is_finite() {
            return None;
        }
        let sum_err = if cnt <= 2 {
            0.0
        } else {
            dd_sum_err(cnt, abs_sum)
        };
        let half_subnormal_err = if TwoFloat::from(2.0) * coef_dd == sum_dd {
            0.0
        } else {
            MIN_SUBNORMAL
        };
        let coef_err = add_err_up(
            add_err_up(coef_dd.lo().abs(), mul_err_up(0.5, sum_err)),
            half_subnormal_err,
        );
        if !coef_err.is_finite() {
            return None;
        }
        if coef != 0.0 || coef_err > 0.0 {
            out.push(BilinearTerm {
                i,
                j,
                coef,
                coef_err,
            });
        }
    }
    Some(out)
}

#[cfg(test)]
fn collect_bilinear_pairs(q: &CscMatrix) -> Vec<BilinearTerm> {
    try_collect_bilinear_pairs(q).expect("finite Q entries")
}

/// box 上で w_{ij} = x_i · x_j が取りうる値域のテスト用 f64 helper。
#[cfg(test)]
fn w_interval(bounds: &[(f64, f64)], i: usize, j: usize) -> (f64, f64) {
    let (li, ui) = bounds[i];
    if i == j {
        let lo = if li <= 0.0 && ui >= 0.0 {
            0.0
        } else {
            (li * li).min(ui * ui)
        };
        let hi = (li * li).max(ui * ui);
        return (lo, hi);
    }
    let (lj, uj) = bounds[j];
    let candidates = [li * lj, li * uj, ui * lj, ui * uj];
    let mut lo = candidates[0];
    let mut hi = candidates[0];
    for &v in &candidates[1..] {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    (lo, hi)
}

/// Outward-rounded interval enclosing `x_i · x_j` on `bounds`, returning `None`
/// if any endpoint product overflows.
fn w_interval_outward(bounds: &[(f64, f64)], i: usize, j: usize) -> Option<(f64, f64)> {
    let (li, ui) = bounds[i];
    if i == j {
        let (l2, e_l2) = safe_dd_mul(li, li)?;
        let (u2, e_u2) = safe_dd_mul(ui, ui)?;
        let lo = if li <= 0.0 && ui >= 0.0 {
            0.0
        } else {
            dd_lower_f64(l2, e_l2)?
                .min(dd_lower_f64(u2, e_u2)?)
                .max(0.0)
        };
        let hi = dd_upper_f64(l2, e_l2)?.max(dd_upper_f64(u2, e_u2)?);
        return Some((lo, hi));
    }
    let (lj, uj) = bounds[j];
    let prods = [
        safe_dd_mul(li, lj)?,
        safe_dd_mul(li, uj)?,
        safe_dd_mul(ui, lj)?,
        safe_dd_mul(ui, uj)?,
    ];
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (p, e) in prods {
        lo = lo.min(dd_lower_f64(p, e)?);
        hi = hi.max(dd_upper_f64(p, e)?);
    }
    Some((lo, hi))
}

/// Emit x_i, x_j coefficients, outward-rounded RHS and sense in canonical order.
/// Diagonal terms use only the first coefficient. Every row has a unit w entry.
fn envelope(
    term: &BilinearTerm,
    node_bounds: &[(f64, f64)],
    mut emit: impl FnMut(f64, f64, f64, ConstraintType) -> Option<()>,
) -> Option<()> {
    let (li, ui) = node_bounds[term.i];
    let (lj, uj) = node_bounds[term.j];

    if term.i == term.j {
        let neg_2li = -2.0 * li;
        let neg_2ui = -2.0 * ui;
        if !neg_2li.is_finite() || !neg_2ui.is_finite() {
            return None;
        }
        let (l2, e_l2) = safe_dd_mul(li, li)?;
        let (u2, e_u2) = safe_dd_mul(ui, ui)?;
        let (lu, e_lu) = safe_dd_mul(li, ui)?;
        let sum_lu = TwoFloat::new_add(li, ui);
        if !sum_lu.is_valid() {
            return None;
        }
        let neg_sum = -sum_lu.hi();
        if !neg_sum.is_finite() {
            return None;
        }
        let x_max = li.abs().max(ui.abs());
        let secant_coeff_err = mul_err_up(sum_lu.lo().abs(), x_max);
        let secant_err = add_err_up(e_lu, secant_coeff_err);
        if !secant_err.is_finite() {
            return None;
        }

        emit(neg_2li, 0., dd_lower_f64(-l2, e_l2)?, ConstraintType::Ge)?;

        emit(neg_2ui, 0., dd_lower_f64(-u2, e_u2)?, ConstraintType::Ge)?;

        emit(
            neg_sum,
            0.,
            dd_upper_f64(-lu, secant_err)?,
            ConstraintType::Le,
        )?;
    } else {
        let (p_ll, e_ll) = safe_dd_mul(li, lj)?;
        let (p_uu, e_uu) = safe_dd_mul(ui, uj)?;
        let (p_lu, e_lu) = safe_dd_mul(li, uj)?;
        let (p_ul, e_ul) = safe_dd_mul(ui, lj)?;

        emit(-lj, -li, dd_lower_f64(-p_ll, e_ll)?, ConstraintType::Ge)?;

        emit(-uj, -ui, dd_lower_f64(-p_uu, e_uu)?, ConstraintType::Ge)?;

        emit(-uj, -li, dd_upper_f64(-p_lu, e_lu)?, ConstraintType::Le)?;

        emit(-lj, -ui, dd_upper_f64(-p_ul, e_ul)?, ConstraintType::Le)?;
    }
    Some(())
}

/// 列別 `(row, val)` リストを `DROP_TOL` フィルタなしで CSC 化する。
fn assemble_csc_exact(total_rows: usize, col_entries: Vec<Vec<(usize, f64)>>) -> Option<CscMatrix> {
    let total_vars = col_entries.len();
    let total_nnz: usize = col_entries.iter().map(Vec::len).sum();
    let mut col_ptr = Vec::with_capacity(total_vars + 1);
    let mut row_ind = Vec::with_capacity(total_nnz);
    let mut values = Vec::with_capacity(total_nnz);
    col_ptr.push(0);
    for col in col_entries {
        for (r, v) in col {
            if !v.is_finite() {
                return None;
            }
            row_ind.push(r);
            values.push(v);
        }
        col_ptr.push(row_ind.len());
    }
    Some(CscMatrix::from_raw_parts(
        total_rows, total_vars, col_ptr, row_ind, values,
    ))
}

fn model_error(pairs: &[BilinearTerm], products: &[(f64, f64)]) -> Option<f64> {
    let mut err = 0.;
    for (term, &(lo, hi)) in pairs.iter().zip(products) {
        if term.coef_err > 0. {
            err = add_err_up(err, mul_err_up(term.coef_err, lo.abs().max(hi.abs())));
            if !err.is_finite() {
                return None;
            }
        }
    }
    Some(err)
}

/// The immutable borrow fixes the source coefficients and row numbering
/// for one search. No basis or certificate is reused across boxes.
pub(super) struct McCormickSession<'a> {
    source: &'a QpProblem,
    pairs: Option<Vec<BilinearTerm>>,
    lifted: Option<QpProblem>,
}

impl<'a> McCormickSession<'a> {
    pub(super) fn new(source: &'a QpProblem) -> Self {
        Self {
            source,
            pairs: None,
            lifted: None,
        }
    }

    fn prepare(&mut self, bounds: &[(f64, f64)]) -> Option<(&mut QpProblem, f64)> {
        let source = self.source;
        if bounds.len() != source.num_vars
            || !all_bounds_finite(bounds)
            || source.has_qcqp_constraints()
        {
            return None;
        }
        if self.pairs.is_none() {
            self.pairs = Some(try_collect_bilinear_pairs(&source.q)?);
        }
        let pairs = self.pairs.as_deref()?;
        if pairs.is_empty() {
            return None;
        }
        // A change in stored zeros invalidates the update. Discard partial
        // writes before rebuilding, including when the new box overflows.
        let err = match self
            .lifted
            .as_mut()
            .and_then(|lp| refresh(lp, source, bounds, pairs))
        {
            Some(err) => err,
            None => {
                self.lifted = None;
                let (lp, err) = build_mccormick_lp(source, bounds, pairs, true)?;
                self.lifted = Some(lp);
                err
            }
        };
        Some((self.lifted.as_mut()?, err))
    }

    pub(super) fn lower_bound(
        &mut self,
        bounds: &[(f64, f64)],
        opts: &SolverOptions,
        deadline: Option<Instant>,
    ) -> Option<f64> {
        let (lp, err) = self.prepare(bounds)?;
        solve_prepared(lp, err, opts, deadline)
    }
}

fn refresh_entry(a: &mut CscMatrix, col: usize, row: usize, value: f64) -> Option<()> {
    let start = a.col_ptr()[col];
    let end = a.col_ptr()[col + 1];
    // Original rows precede the sorted envelope rows.
    let rows = &a.row_ind()[start..end];
    let slot = rows.partition_point(|&r| r < row);
    let present = rows.get(slot) == Some(&row);
    if present != (value != 0.) || !value.is_finite() {
        return None;
    }
    if present {
        a.values_mut()[start + slot] = value;
    }
    Some(())
}

fn refresh(
    lp: &mut QpProblem,
    source: &QpProblem,
    bounds: &[(f64, f64)],
    pairs: &[BilinearTerm],
) -> Option<f64> {
    let n = bounds.len();
    // Subpricing extracts both the offset and small coefficients in place.
    lp.c[..n].copy_from_slice(&source.c);
    lp.obj_offset = source.obj_offset;
    let mut row = source.num_constraints;
    let (previous, products) = lp.bounds.split_at_mut(n);
    let changed = |k: usize| {
        let (l, u) = bounds[k];
        let (old_l, old_u) = previous[k];
        l.to_bits() != old_l.to_bits() || u.to_bits() != old_u.to_bits()
    };
    for (k, term) in pairs.iter().enumerate() {
        lp.c[n + k] = term.coef;
        if !changed(term.i) && !changed(term.j) {
            row += if term.i == term.j {
                MCCORMICK_INEQ_PER_DIAG
            } else {
                MCCORMICK_INEQ_PER_OFF_DIAG
            };
            continue;
        }
        products[k] = w_interval_outward(bounds, term.i, term.j)?;
        envelope(term, bounds, |a_i, a_j, rhs, _| {
            refresh_entry(&mut lp.a, term.i, row, a_i)?;
            if term.i != term.j {
                refresh_entry(&mut lp.a, term.j, row, a_j)?;
            }
            lp.b[row] = rhs;
            row += 1;
            Some(())
        })?;
    }
    previous.copy_from_slice(bounds);
    model_error(pairs, products)
}

/// lifted LP 構築。変数順: `[x_0, …, x_{n-1}, w_0, …, w_{p-1}]`。
/// `CscMatrix::from_raw_parts` で直接構築し、`DROP_TOL` による微小係数ドロップを回避する。
/// 戻り値 `(lifted, model_err)` の `model_err` は `coef_err` 由来の上界誤差。
fn build_mccormick_lp(
    problem: &QpProblem,
    node_bounds: &[(f64, f64)],
    pairs: &[BilinearTerm],
    include_envelope: bool,
) -> Option<(QpProblem, f64)> {
    let n = problem.num_vars;
    let p = pairs.len();
    let total_vars = n + p;
    let q = CscMatrix::new(total_vars, total_vars);

    let mut c = vec![0.0_f64; total_vars];
    c[..n].copy_from_slice(&problem.c);
    for (k, term) in pairs.iter().enumerate() {
        c[n + k] = term.coef;
    }

    let mut bounds = Vec::with_capacity(total_vars);
    bounds.extend_from_slice(node_bounds);
    for term in pairs {
        bounds.push(w_interval_outward(node_bounds, term.i, term.j)?);
    }
    let model_err = model_error(pairs, &bounds[n..])?;

    let extra_rows: usize = if include_envelope {
        pairs
            .iter()
            .map(|t| {
                if t.i == t.j {
                    MCCORMICK_INEQ_PER_DIAG
                } else {
                    MCCORMICK_INEQ_PER_OFF_DIAG
                }
            })
            .sum()
    } else {
        0
    };
    let total_rows = problem.num_constraints + extra_rows;

    let mut col_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); total_vars];
    let mut b: Vec<f64> = Vec::with_capacity(total_rows);
    let mut types: Vec<ConstraintType> = Vec::with_capacity(total_rows);

    for col in 0..n {
        let start = problem.a.col_ptr()[col];
        let end = problem.a.col_ptr()[col + 1];
        col_entries[col].reserve(end - start);
        for k in start..end {
            let v = problem.a.values()[k];
            if v != 0.0 {
                col_entries[col].push((problem.a.row_ind()[k], v));
            }
        }
    }
    b.extend_from_slice(&problem.b);
    types.extend_from_slice(&problem.constraint_types);

    let mut row = problem.num_constraints;
    if !include_envelope {
        debug_assert_eq!(row, total_rows);
        let a = assemble_csc_exact(total_rows, col_entries)?;
        let mut lifted = QpProblem::new(q, c, a, b, bounds, types).ok()?;
        lifted.obj_offset = problem.obj_offset;
        return Some((lifted, model_err));
    }
    for (k, term) in pairs.iter().enumerate() {
        envelope(term, node_bounds, |a_i, a_j, rhs, sense| {
            if a_i != 0. {
                col_entries[term.i].push((row, a_i));
            }
            if a_j != 0. {
                col_entries[term.j].push((row, a_j));
            }
            col_entries[n + k].push((row, 1.));
            b.push(rhs);
            types.push(sense);
            row += 1;
            Some(())
        })?;
    }
    debug_assert_eq!(row, total_rows);

    let a = assemble_csc_exact(total_rows, col_entries)?;
    let mut lifted = QpProblem::new(q, c, a, b, bounds, types).ok()?;
    lifted.obj_offset = problem.obj_offset;
    Some((lifted, model_err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::SolverOptions;
    use crate::problem::ConstraintType;

    fn diag_q(diag: &[f64]) -> CscMatrix {
        let n = diag.len();
        let rows: Vec<usize> = (0..n).collect();
        let cols: Vec<usize> = (0..n).collect();
        CscMatrix::from_triplets(&rows, &cols, diag, n, n).unwrap()
    }

    fn build_problem(q: CscMatrix, c: Vec<f64>, bounds: Vec<(f64, f64)>) -> QpProblem {
        let n = c.len();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, n).unwrap();
        QpProblem::new(q, c, a, vec![], bounds, vec![]).unwrap()
    }

    #[test]
    fn collect_bilinear_pairs_full_symmetric_aggregates_off_diag() {
        // Q = [[2, 1], [1, 0]] full-symmetric storage の 3 entry → unordered pair
        // (0,0)=0.5·2=1.0, (0,1)=0.5·(1+1)=1.0, (1,1) は値ゼロで skip。
        let q = CscMatrix::from_triplets(&[0, 1, 0], &[0, 0, 1], &[2.0, 1.0, 1.0], 2, 2).unwrap();
        let pairs = collect_bilinear_pairs(&q);
        let mut got: Vec<(usize, usize, f64)> = pairs.iter().map(|t| (t.i, t.j, t.coef)).collect();
        got.sort_by_key(|(i, j, _)| (*i, *j));
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].0, 0);
        assert_eq!(got[0].1, 0);
        assert!((got[0].2 - 1.0).abs() < 1e-12);
        assert_eq!(got[1].0, 0);
        assert_eq!(got[1].1, 1);
        assert!((got[1].2 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn collect_bilinear_pairs_upper_only_storage() {
        // Q = [[0, 1], [0, 0]] (lower 半 entry なし) → (0,1) coef = 0.5 (= storage 規約に
        // 依存しない accumulation の挙動を確認、α-BB は full-sym 前提だが McCormick は
        // accumulate するだけなので "半 storage" でもクラッシュしない)
        let q = CscMatrix::from_triplets(&[0], &[1], &[1.0], 2, 2).unwrap();
        let pairs = collect_bilinear_pairs(&q);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].i, 0);
        assert_eq!(pairs[0].j, 1);
        assert!((pairs[0].coef - 0.5).abs() < 1e-12);
    }

    #[test]
    fn w_interval_diag_zero_crossing() {
        let (lo, hi) = w_interval(&[(-2.0, 3.0)], 0, 0);
        assert_eq!(lo, 0.0);
        assert_eq!(hi, 9.0);
    }

    #[test]
    fn w_interval_off_diag_sign_change() {
        let (lo, hi) = w_interval(&[(-1.0, 2.0), (-3.0, 1.0)], 0, 1);
        // candidates: -1*-3=3, -1*1=-1, 2*-3=-6, 2*1=2 → [-6, 3]
        assert_eq!(lo, -6.0);
        assert_eq!(hi, 3.0);
    }

    #[test]
    fn mccormick_lb_none_for_infinite_box() {
        let q = diag_q(&[-2.0]);
        let p = build_problem(q, vec![0.0], vec![(f64::NEG_INFINITY, 1.0)]);
        let opts = SolverOptions::default();
        assert!(mccormick_lower_bound(&p, &p.bounds, &opts, None).is_none());
    }

    #[test]
    fn mccormick_lb_none_for_zero_q() {
        // Q ≡ 0 → pairs is empty → McCormick adds nothing (caller should rely on interval/α-BB)
        let q = CscMatrix::from_triplets(&[], &[], &[], 2, 2).unwrap();
        let p = build_problem(q, vec![1.0, -1.0], vec![(-1.0, 1.0); 2]);
        let opts = SolverOptions::default();
        assert!(mccormick_lower_bound(&p, &p.bounds, &opts, None).is_none());
    }

    #[test]
    fn mccormick_lb_recovers_concave_1d_global() {
        // f = −x² on [−2, 2], global = −4. McCormick of x² on [−2,2] gives convex hull
        // [tangent at ±2, secant top] → min of −w = −max w = −4. lb = −4 (tight)。
        let q = diag_q(&[-2.0]);
        let p = build_problem(q, vec![0.0], vec![(-2.0, 2.0)]);
        let opts = SolverOptions::default();
        let lb = mccormick_lower_bound(&p, &p.bounds, &opts, None).expect("McCormick must solve");
        assert!(lb.is_finite());
        assert!(
            (lb - (-4.0)).abs() < 1e-4,
            "expected tight lb ≈ -4, got {lb}"
        );
    }

    #[test]
    fn mccormick_lb_tighter_than_alpha_bb_on_asymmetric_bilinear() {
        // f(x,y) = -xy on [-2,1] × [-1,2]。 global = -2 at (1,2) と (-2,-1).
        // 解析:
        //   α-BB: Gershgorin で α=0.5、L 凸化 → lb = −2.125 (緩い)
        //   McCormick: LP relaxation で max xy = 2 (corner で達成) → lb = −2 (tight)
        // 両者の差 0.125 が strict 比較で検出可能 (no-op で lb=-∞ なら両 assertion FAIL)。
        use crate::qp::global::bound_alpha_bb::{alpha_bb_lower_bound, gershgorin_alpha};
        let q = CscMatrix::from_triplets(&[0, 1], &[1, 0], &[-1.0, -1.0], 2, 2).unwrap();
        let p = build_problem(q, vec![0.0, 0.0], vec![(-2.0, 1.0), (-1.0, 2.0)]);
        let opts = SolverOptions::default();
        let alpha = gershgorin_alpha(&p.q);
        let (lb_alpha, _) =
            alpha_bb_lower_bound(&p, &p.bounds, alpha, &opts, None, None).expect("α-BB");
        let lb_mc = mccormick_lower_bound(&p, &p.bounds, &opts, None).expect("McCormick");
        // 両 lb とも valid (≤ −2)、ただし McCormick は厳密に tight、α-BB は緩い。
        assert!(
            lb_mc <= -2.0 + 1e-4,
            "McCormick lb {lb_mc} must underestimate global -2"
        );
        assert!(
            lb_alpha <= -2.0 + 1e-4,
            "α-BB lb {lb_alpha} must underestimate global -2"
        );
        // McCormick が strict に tight ( > α-BB lb )
        assert!(
            lb_mc > lb_alpha + 1e-3,
            "McCormick should beat α-BB on pure bilinear asym box: mc={lb_mc}, alpha={lb_alpha}"
        );
        // McCormick は -2 に近い (-2.0 ± 1e-4)、α-BB は明確に劣る
        assert!(
            lb_mc >= -2.0 - 1e-4,
            "McCormick should reach tight -2, got {lb_mc}"
        );
    }

    #[test]
    fn mccormick_lb_underestimates_objective_at_corners() {
        // f(x,y) = xy on [-1,1]^2 . 4 corner で f = ±1, McCormick lb ≤ −1.
        let q = CscMatrix::from_triplets(&[0, 1], &[1, 0], &[1.0, 1.0], 2, 2).unwrap();
        let p = build_problem(q, vec![0.0, 0.0], vec![(-1.0, 1.0); 2]);
        let opts = SolverOptions::default();
        let lb = mccormick_lower_bound(&p, &p.bounds, &opts, None).expect("McCormick");
        assert!(
            lb <= -1.0 + 1e-6,
            "lb {lb} must underestimate global min -1"
        );
    }

    #[test]
    fn mccormick_lb_with_linear_eq_constraint() {
        // x+y=1, min -x²-y² with x,y in [0,1]: global = -1 at corner.
        let q = diag_q(&[-2.0, -2.0]);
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
        let opts = SolverOptions::default();
        let lb = mccormick_lower_bound(&p, &p.bounds, &opts, None).expect("McCormick");
        assert!(
            lb.is_finite() && lb <= -1.0 + 1e-4,
            "lb {lb} should be ≤ -1"
        );
    }

    #[test]
    fn mccormick_lb_tightens_as_box_shrinks() {
        // 同じ問題で box 幅を縮めると lb は上がる (= 枝刈効果の数値根拠)。
        let q = diag_q(&[-2.0]);
        let p = build_problem(q, vec![0.0], vec![(-2.0, 2.0)]);
        let opts = SolverOptions::default();
        let lb_wide = mccormick_lower_bound(&p, &[(-2.0, 2.0)], &opts, None).expect("wide");
        let lb_narrow = mccormick_lower_bound(&p, &[(0.0, 1.0)], &opts, None).expect("narrow");
        assert!(
            lb_narrow >= lb_wide - 1e-6,
            "narrow lb {lb_narrow} should not be worse than wide {lb_wide}"
        );
    }

    /// no-op teeth: McCormick 不等式を機械的に剥がす (`include_envelope=false`) と lb は
    /// w 変数 box bound しか効かなくなり厳格に緩む。同 fixture で full vs no-op を比較し
    /// strict 差を観測することで、後段 BB driver sentinel
    /// (`mccormick_reduces_or_matches_bb_node_count_on_bilinear_rich_set`) の teeth を
    /// 数学的に裏付ける (= envelope を消すと当該 sentinel は確実に FAIL する)。
    #[test]
    fn mccormick_lb_strictly_better_than_envelope_removed() {
        // f(x) = -x² + x on [0,1]. global = 0 at x=0 or x=1 (両端で f=0)。
        // 解析:
        //   envelope OFF: w_box=[0,1], c_w=-1, c_x=1 → min -w+x = -1+0 = -1 (緩い)
        //   envelope ON : tangent + secant が xy=x² の hull を作り、w=0 を強制 → lb=0 (tight)
        // → 厳格な差 1.0 を観測 (envelope なしでは絶対に達成できない)
        let q = diag_q(&[-2.0]);
        let p = build_problem(q, vec![1.0], vec![(0.0, 1.0)]);
        let opts = SolverOptions::default();
        let lb_full = solve_lifted_lp(&p, &p.bounds, &opts, None, true).expect("full");
        let lb_noop = solve_lifted_lp(&p, &p.bounds, &opts, None, false).expect("noop");
        assert!(
            lb_noop.is_finite(),
            "noop must remain finite, got {lb_noop}"
        );
        assert!(
            lb_full > lb_noop + 0.5,
            "McCormick envelope must add real tightness: full={lb_full}, noop={lb_noop}"
        );
        // sanity: 両者とも global f*=0 を underestimate
        assert!(
            lb_full <= 0.0 + 1e-4,
            "full lb {lb_full} must underestimate 0"
        );
        assert!(
            lb_noop <= 0.0 + 1e-4,
            "noop lb {lb_noop} must underestimate 0"
        );
    }

    /// Ge constraint type: x+y ≥ 1, min -x²-y² on [0,1]². global = -1 at (1,0)/(0,1)/(1,1)。
    /// 既存 Eq テストでカバーされない Ge 経路の build_mccormick_lp 行 emit 整合性を確認。
    #[test]
    fn mccormick_lb_with_linear_ge_constraint() {
        let q = diag_q(&[-2.0, -2.0]);
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let p = QpProblem::new(
            q,
            vec![0.0, 0.0],
            a,
            vec![1.0],
            vec![(0.0, 1.0); 2],
            vec![ConstraintType::Ge],
        )
        .unwrap();
        let opts = SolverOptions::default();
        let lb = mccormick_lower_bound(&p, &p.bounds, &opts, None).expect("Ge McCormick");
        assert!(
            lb.is_finite() && lb <= -2.0 + 1e-4,
            "Ge lb {lb} must underestimate global ≥ -2"
        );
    }

    /// coef=0 path: box の片端が原点に張り付くと McCormick 行係数が 0 になる
    /// (例: li=0 のとき diag LB tangent at l は w − 2·0·x ≥ 0 = `w ≥ 0`、x 列係数なし)。
    /// push_row_3/4 の `coef_x != 0.0` skip が正しく分岐し triplet が壊れないこと、
    /// 結果 lb が一貫していることを確認する。
    #[test]
    fn mccormick_lb_with_zero_coef_box_edges() {
        // f = -x² on [0, 2]: global = -4 at x=2. li=0 で diag LB tangent at l は
        // x 列係数ゼロ (= entry skip)、x² の McCormick envelope は w≥0, w≥4x-4, w≤2x。
        let q = diag_q(&[-2.0]);
        let p = build_problem(q, vec![0.0], vec![(0.0, 2.0)]);
        let opts = SolverOptions::default();
        let lb = mccormick_lower_bound(&p, &p.bounds, &opts, None).expect("zero-coef path");
        // LP IPM tol ~1e-3 を加味、tight 上限 -4 + 1e-3
        assert!(
            lb.is_finite() && (lb - (-4.0)).abs() < 1e-3,
            "zero-coef edge lb {lb} must reach tight global -4 (±1e-3)"
        );
    }

    /// 小さい負の bilinear 項でも、対応する box が広ければ目的への寄与は O(1) になる。
    /// 旧 Q_ZERO_TOL 経路は cross term を落として lb=0 を返し、真値≈-1を上回る。
    #[test]
    fn tiny_negative_bilinear_term_is_required_for_a_valid_lower_bound() {
        const DIAG_OBJECTIVE: f64 = 1e-12;
        const CROSS_OBJECTIVE: f64 = -1e-15;
        const Y_MAX: f64 = 1e15;

        // 0.5*x'Qx = DIAG_OBJECTIVE*x^2 + CROSS_OBJECTIVE*x*y.
        // Construct stored Q directly because sparse triplet assembly has its
        // own DROP_TOL, separate from the McCormick collector under test.
        let q = CscMatrix::from_raw_parts(
            2,
            2,
            vec![0, 2, 3],
            vec![0, 1, 0],
            vec![2.0 * DIAG_OBJECTIVE, CROSS_OBJECTIVE, CROSS_OBJECTIVE],
        );
        let bounds = vec![(0.0, 1.0), (0.0, Y_MAX)];
        let problem = build_problem(q, vec![0.0, 0.0], bounds);

        // Independent box oracle: for each y endpoint, enumerate both x
        // endpoints and the clamped stationary point of the explicit scalar
        // polynomial. Since the objective is affine in y, this covers the box.
        let objective = |x: f64, y: f64| DIAG_OBJECTIVE * x * x + CROSS_OBJECTIVE * x * y;
        let mut true_min = f64::INFINITY;
        for y in [0.0, Y_MAX] {
            let stationary = (-CROSS_OBJECTIVE * y / (2.0 * DIAG_OBJECTIVE)).clamp(0.0, 1.0);
            for x in [0.0, 1.0, stationary] {
                true_min = true_min.min(objective(x, y));
            }
        }
        let expected = DIAG_OBJECTIVE + CROSS_OBJECTIVE * Y_MAX;
        assert!((true_min - expected).abs() < 1e-12);

        let lb = mccormick_lower_bound(&problem, &problem.bounds, &SolverOptions::default(), None)
            .expect("nonzero diagonal keeps the McCormick relaxation active");
        assert!(
            lb <= true_min + 1e-6,
            "McCormick lb {lb} must not exceed enumerated true minimum {true_min}"
        );
        assert!(
            (lb - expected).abs() < 1e-4,
            "tiny cross term must contribute its O(1) box effect: lb={lb}, expected={expected}"
        );
    }

    #[test]
    fn subpricing_objective_boundary_and_offset_are_accounted_once() {
        let below = REDUCED_COST_ZERO_TOL * 0.5;
        let at = REDUCED_COST_ZERO_TOL;
        let above = REDUCED_COST_ZERO_TOL * 1.01;
        let q = CscMatrix::new(3, 3);
        let mut problem = build_problem(
            q,
            vec![below, at, above],
            vec![(-2.0, 3.0), (-2.0, 3.0), (-2.0, 3.0)],
        );
        problem.obj_offset = 7.0;

        let correction = extract_subpricing_objective_terms(&mut problem);

        assert_eq!(problem.c, vec![0.0, 0.0, above]);
        assert_eq!(problem.obj_offset, 0.0);
        let expected = 7.0 - 2.0 * below - 2.0 * at;
        assert!((correction - expected).abs() < 1e-15);
    }

    /// 大規模 fixture (n=8): dense bilinear + box bound で BB 経路に乗らず純 lb 評価。
    /// 多数 pair (n=8 → 28 off-diag + 8 diag = 36 pairs × 3-4 ineq = 100+ 行) の
    /// 行構築・LP solve が壊れないこと、underestimator 性質を維持することを確認。
    #[test]
    fn mccormick_lb_holds_on_n8_dense_bilinear() {
        const N: usize = 8;
        // Q: full-symmetric, off-diag = 1, diag = -1 (light nonconvex)
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for c in 0..N {
            for r in 0..N {
                rows.push(r);
                cols.push(c);
                vals.push(if r == c { -1.0 } else { 1.0 });
            }
        }
        let q = CscMatrix::from_triplets(&rows, &cols, &vals, N, N).unwrap();
        let a = CscMatrix::from_triplets(&[], &[], &[], 0, N).unwrap();
        let p = QpProblem::new(q, vec![0.0; N], a, vec![], vec![(-1.0, 1.0); N], vec![]).unwrap();
        let opts = SolverOptions::default();
        let lb = mccormick_lower_bound(&p, &p.bounds, &opts, None)
            .expect("n=8 dense bilinear must solve");
        assert!(lb.is_finite(), "n=8 lb must be finite, got {lb}");
        // x=1 ベクトル等の corner 評価で valid underestimator を確認
        let qx = p.q.mat_vec_mul(&[1.0; N]).unwrap();
        let xqx: f64 = [1.0; N].iter().zip(qx.iter()).map(|(a, b)| a * b).sum();
        let f_corner = 0.5 * xqx;
        assert!(
            lb <= f_corner + 1e-5,
            "n=8 lb {lb} must underestimate corner f={f_corner}"
        );
    }

    #[test]
    fn mccormick_certified_dual_lb_catches_unpriced_reduced_cost_smoking_gun() {
        // min -0.01*x^2 - 0.05*x + 1.01e-8*x*y on [-0.9, 0.9] x [0, 2e7].
        // Hand oracle:
        //   y = 0   => min at x = +0.9: -0.01*0.81 - 0.05*0.9 = -0.0531 (local KKT min)
        //   y = 2e7 => f(x, 2e7) = -0.01*x^2 + 0.152*x, min at x = -0.9: -0.1449 (global min)
        let q = CscMatrix::from_triplets(&[0, 1, 0], &[0, 0, 1], &[-0.02, 1.01e-8, 1.01e-8], 2, 2)
            .unwrap();
        let problem = build_problem(q, vec![-0.05, 0.0], vec![(-0.9, 0.9), (0.0, 2.0e7)]);
        let true_global_min = -0.1449_f64;

        let lb = mccormick_lower_bound(&problem, &problem.bounds, &SolverOptions::default(), None)
            .expect("smoking-gun McCormick LP must certify a dual lower bound");
        assert!(
            lb <= true_global_min + 1e-15,
            "certified dual lb {lb} must not exceed true global min {true_global_min}"
        );
    }

    #[test]
    fn global_qp_smoking_gun_never_falsely_certifies_local_min() {
        use crate::options::GlobalOptimizationConfig;
        use crate::problem::SolveStatus;
        use crate::qp::global::solve_qp_global_with_stats;

        let q = CscMatrix::from_triplets(&[0, 1, 0], &[0, 0, 1], &[-0.02, 1.01e-8, 1.01e-8], 2, 2)
            .unwrap();
        let problem = build_problem(q, vec![-0.05, 0.0], vec![(-0.9, 0.9), (0.0, 2.0e7)]);
        let true_global_min = -0.1449_f64;
        let opts = SolverOptions::default();

        for use_alpha_bb in [false, true] {
            let cfg = GlobalOptimizationConfig {
                use_alpha_bb,
                use_mccormick: true,
                max_nodes: 200,
                ..GlobalOptimizationConfig::default()
            };
            let (res, stats) = solve_qp_global_with_stats(&problem, &opts, &cfg);
            assert!(
                res.objective.is_finite(),
                "use_alpha_bb={use_alpha_bb}: expected finite incumbent, got status={:?}",
                res.status
            );
            assert!(
                matches!(
                    res.status,
                    SolveStatus::NonconvexGlobal
                        | SolveStatus::NonconvexLocal
                        | SolveStatus::LocallyOptimal
                        | SolveStatus::Optimal
                ),
                "use_alpha_bb={use_alpha_bb}: unexpected status {:?}",
                res.status
            );
            if let Some(cert) = &res.bound_gap_cert {
                assert!(
                    cert.lower_bound() <= true_global_min + 1e-12,
                    "use_alpha_bb={use_alpha_bb}: certified lower_bound {} exceeded true global min {}",
                    cert.lower_bound(),
                    true_global_min
                );
            }
            if stats.remaining_lb.is_finite() {
                assert!(
                    stats.remaining_lb <= true_global_min + 1e-12,
                    "use_alpha_bb={use_alpha_bb}: remaining_lb {} exceeded true global min {}",
                    stats.remaining_lb,
                    true_global_min
                );
            }
            if res.status == SolveStatus::NonconvexGlobal {
                assert!(
                    res.objective <= true_global_min + 1e-4,
                    "use_alpha_bb={use_alpha_bb}: false NonconvexGlobal at {} (true min {})",
                    res.objective,
                    true_global_min
                );
            }
        }
    }

    #[test]
    fn mccormick_drop_tol_box_edge_never_drops_envelope_coefficient() {
        // min x_0 * x_1 on [-2e-16, -1e-16] x [0, 1e18].
        // Exact global min = -200.0 at (-2e-16, 1e18).
        // With from_triplets (DROP_TOL=1e-15), -l_0 = 2e-16 was dropped, turning w - l_0 x_1 >= 0 into w >= 0!
        let q = CscMatrix::from_triplets(&[1, 0], &[0, 1], &[1.0, 1.0], 2, 2).unwrap();
        let problem = build_problem(q, vec![0.0, 0.0], vec![(-2.0e-16, -1.0e-16), (0.0, 1.0e18)]);
        let true_min = -200.0_f64;
        if let Some(lb) =
            mccormick_lower_bound(&problem, &problem.bounds, &SolverOptions::default(), None)
        {
            assert!(
                lb <= true_min + 1e-9,
                "McCormick lb {lb} must not exceed true global min {true_min} (DROP_TOL regression)"
            );
        }
    }

    #[test]
    fn mccormick_subnormal_underflow_square_never_overestimates() {
        // f(x) = -1e307 * x^2 at x = 1e-162 => exact value = -1e-17.
        let p_neg = build_problem(diag_q(&[-2.0e307]), vec![0.0], vec![(1.0e-162, 1.0e-162)]);
        if let Some(lb) =
            mccormick_lower_bound(&p_neg, &p_neg.bounds, &SolverOptions::default(), None)
        {
            assert!(
                lb <= -1.0e-17,
                "negative subnormal square McCormick lb {lb} exceeded exact -1e-17"
            );
        }
        // f(x) = +1e307 * x^2 at x = 2e-162 => exact value = +4e-17.
        let p_pos = build_problem(diag_q(&[2.0e307]), vec![0.0], vec![(2.0e-162, 2.0e-162)]);
        if let Some(lb) =
            mccormick_lower_bound(&p_pos, &p_pos.bounds, &SolverOptions::default(), None)
        {
            assert!(
                lb <= 4.0e-17,
                "positive subnormal square McCormick lb {lb} exceeded exact 4e-17"
            );
        }
    }

    #[test]
    fn repeated_boxes_match_fresh_lift_and_certified_corner_bounds() {
        // -x² - y² + xy is concave. Its box minimum is attained at a corner.
        let q = CscMatrix::from_triplets(&[0, 1, 0, 1], &[0, 0, 1, 1], &[-2., 1., 1., -2.], 2, 2)
            .unwrap();
        let tiny = REDUCED_COST_ZERO_TOL / 2.;
        let root = [(-3., 2.), (-2., 4.)];
        let mut p = build_problem(q, vec![tiny, -1.], root.to_vec());
        p.obj_offset = 7.;
        let mut session = McCormickSession::new(&p);
        let options = SolverOptions::default();
        let mut first = None;
        for (i, bounds) in [
            root,
            [(-3., 1.), root[1]],
            [(-1., 1.), root[1]],
            [(0., 1.), (-1., 0.)],
            [(-2., -1.), (1., 3.)],
            root,
        ]
        .into_iter()
        .enumerate()
        {
            let pairs = collect_bilinear_pairs(&p.q);
            let (fresh, error) = build_mccormick_lp(&p, &bounds, &pairs, true).unwrap();
            let (cached, cached_error) = session.prepare(&bounds).unwrap();
            assert_eq!(error, cached_error);
            assert_eq!(cached.bounds, fresh.bounds);
            assert_eq!(cached.a.col_ptr(), fresh.a.col_ptr());
            assert_eq!(cached.a.row_ind(), fresh.a.row_ind());
            assert_eq!(cached.a.values(), fresh.a.values());
            assert_eq!(cached.b, fresh.b);
            assert_eq!(cached.constraint_types, fresh.constraint_types);
            assert_eq!(cached.obj_offset, 7.);
            assert_eq!(cached.c, fresh.c);
            let ptr = cached.a.values().as_ptr();
            if i == 0 {
                first = Some(ptr);
            } else if i == 1 {
                assert_eq!(first, Some(ptr));
            }
            let lb = session.lower_bound(&bounds, &options, None).unwrap();
            let single = mccormick_lower_bound(&p, &bounds, &options, None).unwrap();
            assert_eq!(lb, single);
            for x in [bounds[0].0, bounds[0].1] {
                for y in [bounds[1].0, bounds[1].1] {
                    let value = 7. - x * x - y * y + x * y + tiny * x - y;
                    assert!(lb <= value + 1e-12, "{lb} exceeds {value}");
                }
            }
        }
    }

    #[test]
    fn failed_box_update_never_leaves_a_partially_refreshed_lift() {
        let root = [(-3., 1.), (-1., 3.)];
        let p = build_problem(diag_q(&[-2., -4.]), vec![0.; 2], root.to_vec());
        let mut session = McCormickSession::new(&p);
        let options = SolverOptions::default();
        let expected = session.lower_bound(&root, &options, None).unwrap();
        for high in [f64::INFINITY, f64::NAN, f64::MAX] {
            let invalid = [(-2., 1.), (0., high)];
            assert!(session.lower_bound(&invalid, &options, None).is_none());
            assert_eq!(session.lower_bound(&root, &options, None), Some(expected));
        }
        assert!(expected <= -27. && expected > -27. - 1e-6);
    }
}
