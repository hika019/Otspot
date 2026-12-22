//! Step 2: singleton row — a row with a single active variable.
//!
//! - Eq: `a*x = b` fixes `x = b/a`.
//! - Le: `a*x <= b` tightens an upper or lower bound on `x`.
//! - Ge: `a*x >= b` tightens a lower or upper bound on `x`.

use super::state::{PostsolveStep, PresolveState, PresolveStatus};
use crate::problem::ConstraintType;
use crate::tolerances::ZERO_TOL;

pub(super) fn step2_singleton_row(
    st: &mut PresolveState,
    deadline: Option<std::time::Instant>,
) -> Result<(), PresolveStatus> {
    let m = st.b.len();
    for i in 0..m {
        if deadline.is_some_and(|d| std::time::Instant::now() >= d) {
            return Ok(());
        }
        if st.removed_rows[i] {
            continue;
        }
        let (j, a_ij) = {
            let mut active = st.active_row_iter(i);
            let (Some(entry), None) = (active.next(), active.next()) else {
                continue;
            };
            entry
        };
        if a_ij.abs() < ZERO_TOL {
            continue;
        }
        match st.constraint_types[i] {
            ConstraintType::Eq => {
                singleton_eq(st, i, j, a_ij)?;
            }
            ConstraintType::Le | ConstraintType::Ge => {
                singleton_ineq(st, i, j, a_ij)?;
            }
        }
    }
    Ok(())
}

fn singleton_eq(
    st: &mut PresolveState,
    i: usize,
    j: usize,
    a_ij: f64,
) -> Result<(), PresolveStatus> {
    let value = st.b[i] / a_ij;
    let (lb, ub) = st.bounds[j];
    if value < lb - ZERO_TOL || value > ub + ZERO_TOL {
        return Err(PresolveStatus::Infeasible);
    }
    let value = value.clamp(lb, ub);

    // Snapshot dual-recovery data before substitution.
    let c_orig = st.c[j];
    let col_orig_entries: Vec<(usize, f64)> =
        st.active_col_iter(j).filter(|&(r, _)| r != i).collect();

    st.substitute_fixed_column(j, value, Some(i));
    st.removed_rows[i] = true;
    st.postsolve_stack.push(PostsolveStep::SingletonRow {
        orig_row: i,
        orig_col: j,
        value,
        coeff: a_ij,
        col_orig_entries,
        c_orig,
    });
    Ok(())
}

/// Singleton Le/Ge: `a*x {<=,>=} b` implies a one-sided bound on `x`.
///
/// - Le, a > 0: x <= b/a  (tighten ub)
/// - Le, a < 0: x >= b/a  (tighten lb)
/// - Ge, a > 0: x >= b/a  (tighten lb)
/// - Ge, a < 0: x <= b/a  (tighten ub)
fn singleton_ineq(
    st: &mut PresolveState,
    i: usize,
    j: usize,
    a_ij: f64,
) -> Result<(), PresolveStatus> {
    let implied = st.b[i] / a_ij;
    let (lb, ub) = st.bounds[j];
    let ct = st.constraint_types[i];

    let tightens_ub =
        (ct == ConstraintType::Le && a_ij > 0.0) || (ct == ConstraintType::Ge && a_ij < 0.0);

    if tightens_ub {
        if implied < lb - ZERO_TOL {
            return Err(PresolveStatus::Infeasible);
        }
        if implied < ub - ZERO_TOL {
            st.bounds[j].1 = implied.max(lb);
        }
    } else {
        if implied > ub + ZERO_TOL {
            return Err(PresolveStatus::Infeasible);
        }
        if implied > lb + ZERO_TOL {
            st.bounds[j].0 = implied.min(ub);
        }
    }

    // Snapshot dual-recovery data before removing the row.
    let c_orig = st.c[j];
    let col_orig_entries: Vec<(usize, f64)> =
        st.active_col_iter(j).filter(|&(r, _)| r != i).collect();

    st.removed_rows[i] = true;
    st.postsolve_stack
        .push(PostsolveStep::SingletonInequalityRow {
            orig_row: i,
            orig_col: j,
            coeff: a_ij,
            old_lb: lb,
            old_ub: ub,
            col_orig_entries,
            c_orig,
        });
    Ok(())
}
