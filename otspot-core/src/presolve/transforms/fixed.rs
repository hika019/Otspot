//! Step 1: fix variables whose lower and upper bounds coincide.

use super::state::{PostsolveStep, PresolveState, PresolveStatus};
use crate::tolerances::ZERO_TOL;

pub(super) fn step1_fixed_variable(
    st: &mut PresolveState,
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
        let (lb, ub) = st.bounds[j];
        if lb > ub + ZERO_TOL {
            return Err(PresolveStatus::Infeasible);
        }
        if (lb - ub).abs() < ZERO_TOL {
            let value = lb;
            st.substitute_fixed_column(j, value, None);
            st.postsolve_stack
                .push(PostsolveStep::FixedVariable { orig_col: j, value });
        }
    }
    Ok(())
}
