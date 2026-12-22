//! QP presolve step 7: free-variable substitution via singleton Eq rows.

use super::helpers::{
    apply_fixed_variable, can_shift_column, col_has_structural_q, exact_ratio, singleton, skip_step,
};
use super::state::{QpPostsolveStep, QpPresolveResult, Workspace};
use crate::qp::QpProblem;
use crate::tolerances::ZERO_TOL;

/// Step 7: free-variable substitution via Eq rows (restricted to Q-zero columns so we
/// don't have to update Q with a rank-1 term).
pub(super) fn step7_free_var(
    prob: &QpProblem,
    ws: &mut Workspace,
    control: Option<otspot_num::SolveControl<'_>>,
) -> Result<(), QpPresolveResult> {
    if skip_step(7) {
        return Ok(());
    }
    let n = prob.num_vars;
    let control = control.unwrap_or_default();
    for j in 0..n {
        if control.check().is_err() {
            return Err(QpPresolveResult::no_reduction(prob));
        }
        if ws.removed_cols[j] {
            continue;
        }
        let (lb, ub) = ws.bounds[j];
        if lb != f64::NEG_INFINITY || ub != f64::INFINITY {
            continue;
        }

        if col_has_structural_q(&prob.q, j) {
            continue;
        }

        let (rows, values) = prob.a.column(j);
        for (&i, &a_ij) in rows.iter().zip(values) {
            if ws.removed_rows[i]
                || prob.constraint_types[i] != crate::problem::ConstraintType::Eq
                || a_ij.abs() < ZERO_TOL
            {
                continue;
            }
            // Rows are column-sorted. Only their last live column can be a
            // singleton. Trim permanently dead suffixes once, then scan each
            // eligible row at most once as j increases.
            let row = &mut ws.row_entries[i];
            while row
                .last()
                .is_some_and(|&(k, v)| ws.removed_cols[k] || v == 0.)
            {
                row.pop();
            }
            if row.last().map(|e| e.0) != Some(j) {
                continue;
            }
            if singleton(row.iter().filter(|&&(k, v)| !ws.removed_cols[k] && v != 0.)).is_none() {
                continue;
            }
            let Some(val) = exact_ratio(ws.b[i], a_ij) else {
                break;
            };
            if !can_shift_column(prob, ws, j, val) {
                break;
            }
            apply_fixed_variable(j, val, prob, ws)?;
            ws.removed_cols[j] = true;
            ws.removed_rows[i] = true;
            ws.postsolve_stack.push(QpPostsolveStep::SingletonRow {
                row: i,
                col: j,
                val,
            });
            break;
        }
    }
    Ok(())
}
