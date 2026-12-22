//! QP presolve steps 1-4: fix variables, singleton row/column, empty row/column.

use super::helpers::{
    apply_fixed_variable, can_shift_column, col_has_structural_q, exact_ratio, exact_rhs_shift,
    singleton, skip_step,
};
use super::state::{QpPostsolveStep, QpPresolveResult, Workspace};
use crate::qp::QpProblem;
use crate::tolerances::ZERO_TOL;

/// Step 1: fix variables with `lb == ub`.
pub(super) fn step1_fix_var(prob: &QpProblem, ws: &mut Workspace) -> Result<(), QpPresolveResult> {
    if skip_step(1) {
        return Ok(());
    }
    let n = prob.num_vars;
    for j in 0..n {
        if ws.removed_cols[j] {
            continue;
        }
        let (lb, ub) = ws.bounds[j];
        if lb > ub + ZERO_TOL {
            return Err(QpPresolveResult::infeasible(prob));
        }
        if lb == ub && lb.is_finite() {
            let val = lb;
            // Skip substitution that would blow up b — the IPM will handle the
            // tightly-bounded variable instead.
            const LARGE_B_THRESHOLD: f64 = 1e5;
            let max_b_change: f64 = {
                let col_start = prob.a.col_ptr()[j];
                let col_end = prob.a.col_ptr()[j + 1];
                (col_start..col_end)
                    .filter(|&k| !ws.removed_rows[prob.a.row_ind()[k]])
                    .map(|k| (prob.a.values()[k] * val).abs())
                    .fold(0.0f64, f64::max)
            };
            if max_b_change > LARGE_B_THRESHOLD || !can_shift_column(prob, ws, j, val) {
                continue;
            }
            apply_fixed_variable(j, val, prob, ws)?;
            ws.removed_cols[j] = true;
            ws.postsolve_stack
                .push(QpPostsolveStep::FixedVar { idx: j, val });
        }
    }
    Ok(())
}

/// Step 2 fixes singleton equalities. Step 9 handles inequalities.
pub(super) fn step2_singleton_row(
    prob: &QpProblem,
    ws: &mut Workspace,
) -> Result<(), QpPresolveResult> {
    if skip_step(2) {
        return Ok(());
    }
    // Even rejected substitutions may scan the entire column. Limit
    // validation to one matrix worth of entries per pass.
    let mut budget = prob.a.nnz();
    for i in 0..prob.num_constraints {
        if ws.removed_rows[i] || prob.constraint_types[i] != crate::problem::ConstraintType::Eq {
            continue;
        }
        let Some((j, a_ij)) = singleton(
            ws.row_entries[i]
                .iter()
                .copied()
                .filter(|&(j, v)| !ws.removed_cols[j] && v != 0.),
        ) else {
            continue;
        };
        let Some(val) = exact_ratio(ws.b[i], a_ij) else {
            continue;
        };
        let (lb, ub) = ws.bounds[j];
        let work = prob.a.column(j).0.len();
        if val < lb || val > ub || work > budget {
            continue;
        }
        budget -= work;
        if !can_shift_column(prob, ws, j, val) {
            continue;
        }
        apply_fixed_variable(j, val, prob, ws)?;
        ws.removed_cols[j] = true;
        ws.removed_rows[i] = true;
        ws.postsolve_stack.push(QpPostsolveStep::SingletonRow {
            row: i,
            col: j,
            val,
        });
    }
    Ok(())
}

/// Step 3 visits just the incident rows of each linear column.
pub(super) fn step3_singleton_col(
    prob: &QpProblem,
    ws: &mut Workspace,
    control: Option<otspot_num::SolveControl<'_>>,
) -> Result<(), QpPresolveResult> {
    if skip_step(3) {
        return Ok(());
    }
    let control = control.unwrap_or_default();
    for j in 0..prob.num_vars {
        if control.check().is_err() {
            return Err(QpPresolveResult::no_reduction(prob));
        }
        if ws.removed_cols[j] || col_has_structural_q(&prob.q, j) {
            continue;
        }
        let (rows, values) = prob.a.column(j);
        let Some((i, a_ij)) = singleton(
            rows.iter()
                .copied()
                .zip(values.iter().copied())
                .filter(|&(i, v)| !ws.removed_rows[i] && v != 0.),
        ) else {
            continue;
        };
        if prob.constraint_types[i] != crate::problem::ConstraintType::Le {
            continue;
        }
        // Moving to this endpoint must relax the row and not increase the cost.
        let (lb, ub) = ws.bounds[j];
        let val = if a_ij > ZERO_TOL && ws.c[j] >= 0. {
            lb
        } else if a_ij < -ZERO_TOL && ws.c[j] <= 0. {
            ub
        } else {
            continue;
        };
        if !val.is_finite() || ws.b_comp[i] != 0. || !exact_rhs_shift(ws.b[i], a_ij, val) {
            continue;
        }

        apply_fixed_variable(j, val, prob, ws)?;
        ws.removed_cols[j] = true;
        ws.postsolve_stack
            .push(QpPostsolveStep::FixedVar { idx: j, val });
    }
    Ok(())
}

/// Step 4: empty rows and empty columns. Returns Err for trivial infeasibility/unboundedness.
pub(super) fn step4_empty(prob: &QpProblem, ws: &mut Workspace) -> Result<(), QpPresolveResult> {
    if skip_step(4) {
        return Ok(());
    }
    let n = prob.num_vars;
    let m = prob.num_constraints;

    // Empty rows
    for i in 0..m {
        if ws.removed_rows[i] {
            continue;
        }
        let active_count = ws.row_entries[i]
            .iter()
            .filter(|&&(j, v)| !ws.removed_cols[j] && v != 0.0)
            .count();
        if active_count == 0 {
            let infeasible = match prob.constraint_types[i] {
                crate::problem::ConstraintType::Le => ws.b[i] < -ZERO_TOL,
                crate::problem::ConstraintType::Ge => ws.b[i] > ZERO_TOL,
                crate::problem::ConstraintType::Eq => ws.b[i].abs() > ZERO_TOL,
            };
            if infeasible {
                return Err(QpPresolveResult::infeasible(prob));
            }
            ws.removed_rows[i] = true;
        }
    }

    // Empty columns (only when A[*,j] and Q[*,j] are both empty)
    for j in 0..n {
        if ws.removed_cols[j] {
            continue;
        }
        let a_nnz = {
            let start = prob.a.col_ptr()[j];
            let end = prob.a.col_ptr()[j + 1];
            (start..end)
                .filter(|&k| {
                    let row = prob.a.row_ind()[k];
                    !ws.removed_rows[row] && prob.a.values()[k] != 0.0
                })
                .count()
        };
        if a_nnz > 0 {
            continue;
        }
        if col_has_structural_q(&prob.q, j) {
            continue;
        }

        // Pure LP variable: minimise `c_j · x_j` over [lb, ub].
        let (lb, ub) = ws.bounds[j];
        let cj = ws.c[j];
        if cj > ZERO_TOL && !lb.is_finite() {
            return Err(QpPresolveResult::unbounded(prob));
        }
        if cj < -ZERO_TOL && !ub.is_finite() {
            return Err(QpPresolveResult::unbounded(prob));
        }
        let val = if cj > 0. {
            lb
        } else if cj < 0. {
            ub
        } else if lb.is_finite() {
            lb
        } else if ub.is_finite() {
            ub
        } else {
            0.0
        };

        if !val.is_finite() || !(ws.obj_offset + cj * val).is_finite() {
            continue;
        }
        ws.obj_offset += cj * val;
        ws.removed_cols[j] = true;
        ws.postsolve_stack
            .push(QpPostsolveStep::EmptyCol { idx: j, val });
    }

    Ok(())
}
