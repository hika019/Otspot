//! QP presolve steps 9–11: singleton-ineq→bound, implied-bound tightening, dual fixing.

use super::helpers::{col_has_structural_q, skip_step};
use super::state::{QpPostsolveStep, QpPresolveResult, Workspace};
use crate::presolve::activity::propagate_row_bounds;
use crate::problem::ConstraintType;
use crate::qp::QpProblem;
use crate::tolerances::ZERO_TOL;

/// Step 9: singleton Le/Ge rows with a single active variable are absorbed into
/// that variable's bounds, shrinking the constraint matrix by one row per match.
///
/// For `a·x ≤ b` (Le):
///   `a > 0` → tighten upper bound: `ub = min(ub, b/a)`
///   `a < 0` → tighten lower bound: `lb = max(lb, b/a)`
/// For `a·x ≥ b` (Ge): opposite directions.
///
/// Infeasibility is detected when the resulting `lb > ub + ZERO_TOL`.
/// The removed row is recorded in the postsolve stack for dual recovery.
pub(super) fn step9_singleton_ineq_to_bound(
    prob: &QpProblem,
    ws: &mut Workspace,
    deadline: Option<std::time::Instant>,
) -> Result<(), QpPresolveResult> {
    if skip_step(9) {
        return Ok(());
    }
    let m = prob.num_constraints;
    for i in 0..m {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Ok(());
        }
        if ws.removed_rows[i] {
            continue;
        }
        let ct = prob.constraint_types[i];
        if ct == ConstraintType::Eq {
            continue;
        }
        let active: Vec<(usize, f64)> = ws.row_entries[i]
            .iter()
            .filter(|&&(j, v)| !ws.removed_cols[j] && v != 0.0)
            .copied()
            .collect();
        if active.len() != 1 {
            continue;
        }
        let (j, a_ij) = active[0];
        if a_ij.abs() < ZERO_TOL {
            continue;
        }
        let rhs = ws.b[i] / a_ij;
        let (lb, ub) = ws.bounds[j];

        let (new_lb, new_ub) = match ct {
            ConstraintType::Le => {
                if a_ij > 0.0 {
                    (lb, ub.min(rhs))
                } else {
                    (lb.max(rhs), ub)
                }
            }
            ConstraintType::Ge => {
                if a_ij > 0.0 {
                    (lb.max(rhs), ub)
                } else {
                    (lb, ub.min(rhs))
                }
            }
            ConstraintType::Eq => unreachable!(),
        };

        if new_lb > new_ub + ZERO_TOL {
            return Err(QpPresolveResult::infeasible(prob));
        }
        let (final_lb, final_ub) = if new_lb > new_ub {
            let mid = new_lb + 0.5 * (new_ub - new_lb);
            let clamped = if lb <= ub { mid.clamp(lb, ub) } else { mid };
            (clamped, clamped)
        } else {
            (new_lb, new_ub)
        };
        ws.bounds[j] = (final_lb, final_ub);
        ws.removed_rows[i] = true;
        ws.postsolve_stack
            .push(QpPostsolveStep::SingletonIneqToBound { row: i, col: j, ct });
    }
    Ok(())
}

/// Step 10: detect infeasibility from implied bounds. Bounds themselves are not
/// mutated; dense rows and pathological implied magnitudes are skipped to avoid
/// KKT blowup.
pub(super) fn step10_implied_bounds(
    prob: &QpProblem,
    ws: &mut Workspace,
    deadline: Option<std::time::Instant>,
) -> Result<(), QpPresolveResult> {
    const DENSE_ROW_THRESHOLD: usize = 500;
    const IMPLIED_BOUND_SANITY: f64 = 1e8;
    let mut impl_bounds: Vec<(f64, f64)> = ws.bounds.clone();

    let m = prob.num_constraints;
    for i in 0..m {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Ok(());
        }
        if ws.removed_rows[i] {
            continue;
        }
        let entries: Vec<(usize, f64)> = ws.row_entries[i]
            .iter()
            .filter(|&&(j, v)| !ws.removed_cols[j] && v != 0.0)
            .copied()
            .collect();

        if entries.len() > DENSE_ROW_THRESHOLD {
            continue;
        }

        let ct = prob.constraint_types[i];
        let Some(updates) = propagate_row_bounds(&entries, &impl_bounds, ct, ws.b[i], None) else {
            return Err(QpPresolveResult::infeasible(prob));
        };
        for (j, new_lb, new_ub) in updates {
            let (old_lb, old_ub) = impl_bounds[j];
            let keep_lb = if new_lb != old_lb
                && (new_lb.abs() <= IMPLIED_BOUND_SANITY || !old_lb.is_infinite())
            {
                new_lb
            } else {
                old_lb
            };
            let keep_ub = if new_ub != old_ub
                && (new_ub.abs() <= IMPLIED_BOUND_SANITY || !old_ub.is_infinite())
            {
                new_ub
            } else {
                old_ub
            };
            if keep_lb > keep_ub + ZERO_TOL {
                return Err(QpPresolveResult::infeasible(prob));
            }
            impl_bounds[j] = if keep_lb > keep_ub {
                let mid = keep_lb + 0.5 * (keep_ub - keep_lb);
                let clamped = if old_lb <= old_ub {
                    mid.clamp(old_lb, old_ub)
                } else {
                    mid
                };
                (clamped, clamped)
            } else {
                (keep_lb, keep_ub)
            };
        }
    }
    Ok(())
}

/// Step 11: dual-bounds tightening for isolated LP-style columns (no Q, no A).
pub(super) fn step11_dual_fixing(
    prob: &QpProblem,
    ws: &mut Workspace,
) -> Result<(), QpPresolveResult> {
    if skip_step(11) {
        return Ok(());
    }
    let n = prob.num_vars;
    for j in 0..n {
        if ws.removed_cols[j] {
            continue;
        }
        if col_has_structural_q(&prob.q, j) {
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

        let (lb, ub) = ws.bounds[j];
        let val = if ws.c[j] > ZERO_TOL {
            if lb.is_finite() {
                lb
            } else {
                continue;
            }
        } else if ws.c[j] < -ZERO_TOL {
            if ub.is_finite() {
                ub
            } else {
                continue;
            }
        } else {
            continue;
        };

        ws.obj_offset += ws.c[j] * val;
        ws.bounds[j] = (val, val);
        ws.removed_cols[j] = true;
        ws.postsolve_stack
            .push(QpPostsolveStep::EmptyCol { idx: j, val });
    }
    Ok(())
}
