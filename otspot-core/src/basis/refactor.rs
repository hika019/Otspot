//! Refactor under the current LP budget. A rejected trial keeps the old basis live.

use super::lu::LuFactorization;
use otspot_num::sparse::CscMatrix;
use otspot_num::{MemoryLease, ScopeBudget, SolveContext, SolverError, StopReason};
use std::time::Instant;

pub(super) fn refactor_timed(
    a: &CscMatrix,
    basis: &[usize],
    deadline: Option<Instant>,
    parent: &SolveContext,
    flags: &[std::sync::Arc<std::sync::atomic::AtomicBool>],
) -> Result<(LuFactorization, MemoryLease), SolverError> {
    let ctx = parent.child_from_system_budget(
        ScopeBudget {
            deadline,
            ..Default::default()
        },
        flags.iter().cloned(),
    );
    let stopped = || {
        deadline.is_some_and(|d| Instant::now() >= d) || ctx.check_cancel_and_deadline().is_err()
    };
    if stopped() {
        return Err(SolverError::DeadlineExceeded);
    }
    let result = LuFactorization::build(a, basis, &ctx, &stopped);
    if result.is_err() && ctx.stop_reason() == Some(StopReason::MemoryBudgetExceeded) {
        parent.record_stop(StopReason::MemoryBudgetExceeded);
    }
    if stopped() {
        return Err(SolverError::DeadlineExceeded);
    }
    result
}
