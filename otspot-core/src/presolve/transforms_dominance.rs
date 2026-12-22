//! Duplicate-row / dominated-column / dual-fixing transforms (LP presolve Step 9-11)。
//!
//! `transforms.rs` の 8-step pipeline を HiGHS 流 pattern reduction で拡張する。
//! 各 transform は bound tightening (Step 1 が `FixedVariable` に昇格) または
//! `RedundantConstraint` 経由でのみ state を変えるため新 `PostsolveStep` は不要。
//!
//! - Step 9 Parallel row: 同 pattern + 同 type + α>0 で looser row を drop。
//!   Eq の RHS 不一致は Infeasible。
//! - Step 10 Duplicate/dominated column: 同 row pattern + α>0、cost per A-unit が
//!   大きい列を相手列が absorb 可能なら lb に固定。
//! - Step 11 Dual fixing: 列の係数が dual feasibility 方向と一致 + `c_j ≥ 0` で lb
//!   固定 (lb=−∞ かつ c_j>0 なら Unbounded)、ub も対称。

pub(super) mod proportional;

use super::transforms::{PostsolveStep, PresolveState, PresolveStatus};
use crate::problem::ConstraintType;
use crate::tolerances::ZERO_TOL;
use otspot_num::SolveControl;
use proportional::{products, row_choice, Index};

pub(super) fn step9_parallel_row(
    st: &mut PresolveState,
    control: SolveControl<'_>,
) -> Result<(), PresolveStatus> {
    let mut index = Index::default();
    let stop = || control.check().is_err();
    for i in 0..st.b.len() {
        if stop() {
            return Ok(());
        }
        // The rounded RHS alone cannot decide a compensated equality.
        if st.removed_rows[i] || st.substituted_rows[i] || st.b_dd[i].lo() != 0. {
            continue;
        }
        if !index.push(
            i,
            st.row_entries[i].iter().copied(),
            &st.removed_cols,
            Some(st.constraint_types[i]),
            stop,
        ) {
            return Ok(());
        }
    }
    index.visit(
        stop,
        || {},
        |i, k, a, b| {
            let Some(change) = row_choice(&st.constraint_types, &st.b, i, k, a, b)
                .map_err(|()| PresolveStatus::Infeasible)?
            else {
                return Ok(false);
            };
            let orig_row = if change { i } else { k };
            st.removed_rows[orig_row] = true;
            st.postsolve_stack
                .push(PostsolveStep::RedundantConstraint { orig_row });
            Ok(change)
        },
    )
}

pub(super) fn step10_dup_dom_col(
    st: &mut PresolveState,
    new_fixed: &mut usize,
    control: SolveControl<'_>,
) -> Result<(), PresolveStatus> {
    let mut index = Index::default();
    let stop = || control.check().is_err();
    // Visit unbounded absorbers first. A cheaper absorber can replace a
    // previous one because both exchanges preserve the same row activities.
    for absorber in [true, false] {
        for j in 0..st.bounds.len() {
            if stop() {
                return Ok(());
            }
            if st.removed_cols[j]
                || st.substituted_cols[j]
                || !st.c[j].is_finite()
                || (st.bounds[j].1 == f64::INFINITY) != absorber
            {
                continue;
            }
            if !index.push(
                j,
                st.col_entries[j].iter().copied(),
                &st.removed_rows,
                None,
                stop,
            ) {
                return Ok(());
            }
        }
    }
    index.visit(
        stop,
        || {},
        |j, k, a, b| {
            if st.bounds[j].1 != f64::INFINITY {
                return Ok(false);
            }
            let cost = products(st.c[j], b, st.c[k], a);
            let change = st.bounds[k].1 == f64::INFINITY
                && (cost.is_gt() || (cost.is_eq() && st.bounds[k].0 == f64::NEG_INFINITY));
            if (change || !cost.is_gt()) && fix_to_lb(st, if change { j } else { k })? {
                *new_fixed += 1;
            }
            Ok(change)
        },
    )
}

// ============================================================
// Step 11: Dual fixing (single column, sign-determined)
// ============================================================

pub(super) fn step11_dual_fixing(
    st: &mut PresolveState,
    new_fixed: &mut usize,
    deadline: Option<std::time::Instant>,
) -> Result<(), PresolveStatus> {
    let n = st.bounds.len();
    for j in 0..n {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Ok(());
        }
        if st.removed_cols[j] {
            continue;
        }
        let cj = st.c[j];
        let entries = st.active_col_entries(j);
        if entries.is_empty() {
            continue; // Step 3b handles empty columns
        }

        // "positive pressure": all constraints want x_j smaller ⇒ fixable to lb
        //   Le with a_ij ≥ 0, Ge with a_ij ≤ 0, no Eq with nonzero coef.
        // "negative pressure": symmetric ⇒ fixable to ub.
        let mut pos_pressure = true;
        let mut neg_pressure = true;
        for &(i, a) in &entries {
            match st.constraint_types[i] {
                ConstraintType::Le => {
                    if a > 0.0 {
                        neg_pressure = false;
                    } else if a < 0.0 {
                        pos_pressure = false;
                    }
                }
                ConstraintType::Ge => {
                    if a > 0.0 {
                        pos_pressure = false;
                    } else if a < 0.0 {
                        neg_pressure = false;
                    }
                }
                ConstraintType::Eq => {
                    if a != 0.0 {
                        pos_pressure = false;
                        neg_pressure = false;
                    }
                }
            }
            if !pos_pressure && !neg_pressure {
                break;
            }
        }

        let (lb, ub) = st.bounds[j];
        // Free variables (lb=-inf AND ub=+inf) cannot be determined unbounded by
        // cost sign alone; they must be handled by step7/step8. Do not declare
        // unbounded for free variables, even if pressure + cost suggest it.
        let is_free = lb == f64::NEG_INFINITY && ub == f64::INFINITY;
        if pos_pressure && cj >= -ZERO_TOL {
            if lb.is_finite() {
                if fix_to_lb(st, j)? {
                    *new_fixed += 1;
                }
            } else if cj > ZERO_TOL && !is_free {
                return Err(PresolveStatus::Unbounded);
            }
            // cj ≈ 0 and lb = -∞: degenerate, leave alone for later passes.
            // Free variables: skip unbounded declaration (step7 should have handled them).
        } else if neg_pressure && cj <= ZERO_TOL {
            if ub.is_finite() {
                if fix_to_ub(st, j)? {
                    *new_fixed += 1;
                }
            } else if cj < -ZERO_TOL && !is_free {
                return Err(PresolveStatus::Unbounded);
            }
        }
    }
    Ok(())
}

// ============================================================
// helpers
// ============================================================

/// Tighten col j to `(lb, lb)`; the next outer fixpoint iteration's Step 1
/// promotes it to a `FixedVariable` postsolve entry. Returns whether the
/// bounds actually changed.
fn fix_to_lb(st: &mut PresolveState, j: usize) -> Result<bool, PresolveStatus> {
    let (lb, ub) = st.bounds[j];
    if !lb.is_finite() {
        return Ok(false);
    }
    if (ub - lb).abs() < ZERO_TOL {
        return Ok(false); // already fixed
    }
    if lb > ub + ZERO_TOL {
        return Err(PresolveStatus::Infeasible);
    }
    st.postsolve_stack.push(PostsolveStep::BoundsTightened);
    st.bounds[j] = (lb, lb);
    Ok(true)
}

fn fix_to_ub(st: &mut PresolveState, j: usize) -> Result<bool, PresolveStatus> {
    let (lb, ub) = st.bounds[j];
    if !ub.is_finite() {
        return Ok(false);
    }
    if (ub - lb).abs() < ZERO_TOL {
        return Ok(false);
    }
    if lb > ub + ZERO_TOL {
        return Err(PresolveStatus::Infeasible);
    }
    st.postsolve_stack.push(PostsolveStep::BoundsTightened);
    st.bounds[j] = (ub, ub);
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::DEFAULT_PRESOLVE_MAX_PASS;
    use crate::presolve::transforms::{run_presolve_with_flags, PresolveFlags};
    use crate::problem::{ConstraintType, LpProblem};
    use otspot_num::sparse::CscMatrix;

    fn make_lp(
        c: Vec<f64>,
        rows: &[usize],
        cols: &[usize],
        vals: &[f64],
        nrows: usize,
        ncols: usize,
        b: Vec<f64>,
        cts: Vec<ConstraintType>,
        bounds: Vec<(f64, f64)>,
    ) -> LpProblem {
        let a = CscMatrix::from_triplets(rows, cols, vals, nrows, ncols).unwrap();
        LpProblem::new_general(c, a, b, cts, bounds, None).unwrap()
    }

    #[test]
    fn parallel_row_eq_consistent_drops_one() {
        // 2 Eq rows: x + y = 3 ; 2x + 2y = 6 (α=0.5). Drop one.
        let lp = make_lp(
            vec![1.0, 1.0],
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 2.0, 2.0],
            2,
            2,
            vec![3.0, 6.0],
            vec![ConstraintType::Eq, ConstraintType::Eq],
            vec![(0.0, 5.0), (0.0, 5.0)],
        );
        let with_flags = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .unwrap();
        let without = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags {
                enable_parallel_row: false,
                enable_dup_dom_col: false,
                enable_dual_fixing: false,
                enable_dependent_eq: false,
            },
        )
        .unwrap();
        // With Step 9 we must shave a row beyond what the baseline manages.
        assert!(
            with_flags.reduced_problem.num_constraints < without.reduced_problem.num_constraints
                || with_flags.reduced_problem.num_constraints == 0,
            "parallel_row should drop at least one row (with={}, without={})",
            with_flags.reduced_problem.num_constraints,
            without.reduced_problem.num_constraints
        );
    }

    #[test]
    fn parallel_row_eq_inconsistent_is_infeasible() {
        // x+y=3 ; 2x+2y=8 (would force 4 = α·6 = 3, contradiction).
        let lp = make_lp(
            vec![1.0, 1.0],
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 2.0, 2.0],
            2,
            2,
            vec![3.0, 8.0],
            vec![ConstraintType::Eq, ConstraintType::Eq],
            vec![(0.0, 5.0), (0.0, 5.0)],
        );
        assert!(matches!(
            run_presolve_with_flags(
                &lp,
                None,
                DEFAULT_PRESOLVE_MAX_PASS,
                None,
                PresolveFlags::default()
            ),
            Err(PresolveStatus::Infeasible)
        ));
    }

    #[test]
    fn parallel_row_le_keeps_tighter() {
        // x+y ≤ 5 ; 2x+2y ≤ 6 (per-x bound: 3). Tighter wins.
        let lp = make_lp(
            vec![1.0, 1.0],
            &[0, 0, 1, 1],
            &[0, 1, 0, 1],
            &[1.0, 1.0, 2.0, 2.0],
            2,
            2,
            vec![5.0, 6.0],
            vec![ConstraintType::Le, ConstraintType::Le],
            vec![(0.0, 10.0), (0.0, 10.0)],
        );
        let result = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .unwrap();
        // The looser of the two Le rows must be removed by Step 9.
        // (Step 4 with finite bounds may further compress, but at least one row goes.)
        assert!(
            result.reduced_problem.num_constraints <= 1,
            "parallel Le rows: expected ≤1 row after Step 9, got {}",
            result.reduced_problem.num_constraints
        );
    }

    #[test]
    fn dual_fixing_pos_cost_le_only() {
        // min x + y s.t. x + y ≤ 10, x ∈ [0, 5], y ∈ [0, 5].
        // c_j ≥ 0 and only Le with a ≥ 0 ⇒ both vars fixed to 0.
        let lp = make_lp(
            vec![1.0, 1.0],
            &[0, 0],
            &[0, 1],
            &[1.0, 1.0],
            1,
            2,
            vec![10.0],
            vec![ConstraintType::Le],
            vec![(0.0, 5.0), (0.0, 5.0)],
        );
        let result = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .unwrap();
        assert_eq!(result.reduced_problem.num_vars, 0);
        assert!((result.obj_offset).abs() < 1e-10);
    }

    #[test]
    fn dual_fixing_neg_cost_ge_only_fixes_to_ub() {
        // min -x s.t. x ≥ 1, x ∈ [0, 4]. c=-1 (neg), Ge with a>0 ⇒ pos pressure
        // disqualified, neg pressure ⇒ fix to ub=4. obj_offset = -4.
        let lp = make_lp(
            vec![-1.0],
            &[0],
            &[0],
            &[1.0],
            1,
            1,
            vec![1.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 4.0)],
        );
        let result = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .unwrap();
        assert_eq!(result.reduced_problem.num_vars, 0);
        assert!(
            (result.obj_offset + 4.0).abs() < 1e-10,
            "expected obj_offset ≈ -4, got {}",
            result.obj_offset
        );
    }

    #[test]
    fn dual_fixing_unbounded_when_lb_minus_infty() {
        // min x s.t. x ≤ 10, x ∈ (-∞, ∞). Le with a=1>0, c=1>0, pos pressure
        // but lb = -∞ ⇒ Unbounded.
        let lp = make_lp(
            vec![1.0],
            &[0],
            &[0],
            &[1.0],
            1,
            1,
            vec![10.0],
            vec![ConstraintType::Le],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
        );
        assert!(matches!(
            run_presolve_with_flags(
                &lp,
                None,
                DEFAULT_PRESOLVE_MAX_PASS,
                None,
                PresolveFlags::default()
            ),
            Err(PresolveStatus::Unbounded)
        ));
    }

    #[test]
    fn dual_fixing_eq_blocks() {
        // 3-var Eq so Step 2 (singleton-Eq) and Step 6 (doubleton-Eq) cannot
        // fire — x,y,z survive presolve correctly only via the Step 11
        // Eq-disqualifies-dual-fixing arm (transforms_dominance.rs:290-294).
        //   min x + y + z   s.t.  2x + 3y + 4z = 7 (Eq),  x,y,z ∈ [0,5]
        // c≥0 everywhere ⇒ if Eq were ignored, Step 11 sees no disqualifying
        // row and fixes each var to lb=0; the next Step 1 then produces
        // b_eq = 7 − 0 = 7 on an empty Eq row ⇒ Infeasible.
        // No-op proof (verified 2026-05-19): commenting out the body of the
        // `ConstraintType::Eq` arm in `step11_dual_fixing` flips this test from
        // PASS to FAIL (Err(Infeasible) at unwrap on line below).
        let lp = make_lp(
            vec![1.0, 1.0, 1.0],
            &[0, 0, 0],
            &[0, 1, 2],
            &[2.0, 3.0, 4.0],
            1,
            3,
            vec![7.0],
            vec![ConstraintType::Eq],
            vec![(0.0, 5.0); 3],
        );
        let result = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .unwrap();
        // All three vars must survive — Step 11 must not collapse them.
        assert_eq!(
            result.reduced_problem.num_vars, 3,
            "Step 11 Eq-block failed: vars wrongly fixed, num_vars={}",
            result.reduced_problem.num_vars
        );
        assert_eq!(
            result.reduced_problem.num_constraints, 1,
            "the Eq row must remain (no spurious empty-row elimination)"
        );
    }

    #[test]
    fn dup_col_dominated_with_unbounded_partner() {
        // A[:,0] = A[:,1], c[0]=1, c[1]=2 ⇒ x_1 dominated by x_0.
        // Need ub of partner (x_0) = +∞ for safe fixing.
        // min x_0 + 2 x_1 s.t. x_0 + x_1 ≤ 10, x_0 ∈ [0, ∞), x_1 ∈ [0, 5].
        let lp = make_lp(
            vec![1.0, 2.0],
            &[0, 0],
            &[0, 1],
            &[1.0, 1.0],
            1,
            2,
            vec![10.0],
            vec![ConstraintType::Le],
            vec![(0.0, f64::INFINITY), (0.0, 5.0)],
        );
        let with_flags = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .unwrap();
        // x_1 (col 1) must be eliminated by dominated-col + Step 1 fix.
        assert!(
            with_flags.col_map[1].is_none(),
            "x_1 (dominated) should be fixed and removed; col_map[1]={:?}",
            with_flags.col_map[1]
        );
    }

    #[test]
    fn noop_baseline_three_parallel_le_no_reduction() {
        // Patterns chosen so steps 1-8 cannot make progress: 2 parallel Le
        // rows over 3 vars with infinite upper bounds (Step 4 needs finite
        // ub; Step 6 is Eq-only). Without new flags the LP is invariant.
        let lp = make_lp(
            vec![1.0, 1.0, 1.0],
            &[0, 0, 0, 1, 1, 1],
            &[0, 1, 2, 0, 1, 2],
            &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            2,
            3,
            vec![10.0, 18.0],
            vec![ConstraintType::Le, ConstraintType::Le],
            vec![(0.0, f64::INFINITY); 3],
        );
        let off = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::all_off(),
        )
        .unwrap();
        assert_eq!(off.reduced_problem.num_constraints, 2);
        assert_eq!(off.reduced_problem.num_vars, 3);

        let on = run_presolve_with_flags(
            &lp,
            None,
            DEFAULT_PRESOLVE_MAX_PASS,
            None,
            PresolveFlags::default(),
        )
        .unwrap();
        // With Step 11 dual-fixing (c=1>0, all a≥0 in Le ⇒ pos pressure) all
        // vars collapse to lb=0; remaining rows then become empty redundancies.
        assert_eq!(on.reduced_problem.num_vars, 0);
    }
}

#[cfg(test)]
mod exact_tests;
