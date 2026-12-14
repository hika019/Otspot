//! Shared fixpoint control for presolve drivers.
//!
//! LP and QP presolve each own their transform mathematics in `otspot-core`
//! (the domain crate); this module owns only the control semantics they
//! share: run passes until stable, interrupted, or the pass limit is hit.

use crate::context::SolveContext;
use crate::kkt::SolveControl;
use std::cell::RefCell;

thread_local! {
    static ADMITTED_PASS_NODES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

struct AdmittedPassGuard;

impl AdmittedPassGuard {
    fn enter(node_id: usize) -> Self {
        ADMITTED_PASS_NODES.with(|stack| stack.borrow_mut().push(node_id));
        Self
    }
}

impl Drop for AdmittedPassGuard {
    fn drop(&mut self) {
        ADMITTED_PASS_NODES.with(|stack| {
            stack.borrow_mut().pop();
        });
    }
}

fn is_in_admitted_pass(node_id: usize) -> bool {
    ADMITTED_PASS_NODES.with(|stack| stack.borrow().contains(&node_id))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineStop {
    Stable,
    PassLimit,
    Interrupted,
}

/// Run transform passes until stable, interrupted, or the pass limit is hit.
///
/// The callback returns `true` when the pass changed state. Errors remain
/// domain-specific and are propagated unchanged.
#[must_use = "the returned PipelineStop tells the caller why the fixpoint loop ended (e.g. Interrupted must discard partial work)"]
pub fn run_fixpoint<E>(
    max_passes: usize,
    control: SolveControl<'_>,
    mut pass: impl FnMut(usize) -> Result<bool, E>,
) -> Result<PipelineStop, E> {
    for index in 0..max_passes {
        if control.check().is_err() {
            return Ok(PipelineStop::Interrupted);
        }
        if !pass(index)? {
            return Ok(PipelineStop::Stable);
        }
    }
    Ok(PipelineStop::PassLimit)
}

/// Run transform passes under a hierarchical [`SolveContext`], checking
/// cancellation, deadline, and charging 1 work unit per pass.
///
/// When interrupted, the exact highest-priority [`crate::StopReason`] is
/// preserved on `ctx` (`ctx.stop_reason()`).
#[must_use = "the returned PipelineStop tells the caller why the fixpoint loop ended (e.g. Interrupted must discard partial work)"]
pub fn run_fixpoint_with_context<E>(
    max_passes: usize,
    ctx: &SolveContext,
    mut pass: impl FnMut(usize) -> Result<bool, E>,
) -> Result<PipelineStop, E> {
    for index in 0..max_passes {
        if ctx.check().is_err() {
            return Ok(PipelineStop::Interrupted);
        }
        if ctx.charge_work(1).is_err() {
            return Ok(PipelineStop::Interrupted);
        }
        let changed = {
            let _guard = AdmittedPassGuard::enter(ctx.node_id());
            pass(index)?
        };
        if !changed {
            return Ok(PipelineStop::Stable);
        }
    }
    Ok(PipelineStop::PassLimit)
}

/// Run a single sub-step of a multi-step pass, skipping it if `control`
/// already signals interruption.
///
/// `run_fixpoint` checks `control` once per pass. A pass built from several
/// independent sub-steps (e.g. presolve transforms run in sequence) may want
/// to stop before finishing all of them once the deadline/cancel token
/// fires, rather than waiting for the next pass boundary. `run_step` gives
/// each sub-step that finer-grained check without re-deriving the
/// deadline/cancel test at every call site.
///
/// Returns `Ok(true)` when `step` ran, `Ok(false)` when it was skipped
/// because `control` was already interrupted.
#[must_use = "Ok(false) means the step was skipped; ignoring it silently continues as if it ran"]
pub fn run_step<E>(
    control: SolveControl<'_>,
    step: impl FnOnce() -> Result<(), E>,
) -> Result<bool, E> {
    if control.check().is_err() {
        return Ok(false);
    }
    step()?;
    Ok(true)
}

/// Run a single sub-step under a hierarchical [`SolveContext`], skipping it if
/// `ctx` already signals interruption (cancel, deadline, resource, or work
/// exhaustion).
#[must_use = "Ok(false) means the step was skipped; ignoring it silently continues as if it ran"]
pub fn run_step_with_context<E>(
    ctx: &SolveContext,
    step: impl FnOnce() -> Result<(), E>,
) -> Result<bool, E> {
    let stop = if is_in_admitted_pass(ctx.node_id()) {
        ctx.check_cancel_and_deadline().is_err()
    } else {
        ctx.check().is_err()
    };
    if stop {
        return Ok(false);
    }
    step()?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{MockClock, ScopeBudget, StopReason};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn stops_at_fixpoint() {
        let mut calls = 0;
        let stop = run_fixpoint(10, SolveControl::default(), |_| {
            calls += 1;
            Ok::<_, ()>(calls < 3)
        })
        .unwrap();
        assert_eq!(stop, PipelineStop::Stable);
        assert_eq!(calls, 3);
    }

    #[test]
    fn honors_pass_limit() {
        let stop = run_fixpoint(2, SolveControl::default(), |_| Ok::<_, ()>(true)).unwrap();
        assert_eq!(stop, PipelineStop::PassLimit);
    }

    #[test]
    fn run_step_executes_when_not_interrupted() {
        let mut calls = 0;
        let ran = run_step(SolveControl::default(), || {
            calls += 1;
            Ok::<_, ()>(())
        })
        .unwrap();
        assert!(ran, "step must run when control is not interrupted");
        assert_eq!(calls, 1);
    }

    /// Sentinel: an already-cancelled control must skip the step entirely
    /// (the closure body must not execute), not merely report `false` after
    /// running it.
    #[test]
    fn run_step_skips_without_executing_when_interrupted() {
        let cancel = AtomicBool::new(true);
        let control = SolveControl {
            deadline: None,
            cancel: Some(&cancel),
        };
        let mut calls = 0;
        let ran = run_step(control, || {
            calls += 1;
            Ok::<_, ()>(())
        })
        .unwrap();
        assert!(!ran, "step must be skipped once control is interrupted");
        assert_eq!(calls, 0, "interrupted step must not execute its body");
    }

    #[test]
    fn run_step_propagates_step_error() {
        let result = run_step(SolveControl::default(), || Err::<(), _>("boom"));
        assert_eq!(result, Err("boom"));
    }

    #[test]
    fn fixpoint_with_context_stops_on_work_budget_and_records_reason() {
        let ctx = SolveContext::root(ScopeBudget::new().with_work_limit(2));
        let mut calls = 0;
        let stop = run_fixpoint_with_context(10, &ctx, |_| {
            calls += 1;
            Ok::<_, ()>(true)
        })
        .unwrap();
        assert_eq!(stop, PipelineStop::Interrupted);
        assert_eq!(calls, 2);
        assert_eq!(ctx.stop_reason(), Some(StopReason::WorkBudgetExceeded));
    }

    #[test]
    fn fixpoint_with_context_stops_on_mock_clock_deadline() {
        let clock = Arc::new(MockClock::new());
        let root = SolveContext::root_with_clock(
            ScopeBudget::new().with_timeout(Duration::from_secs(5)),
            clock.clone(),
            None,
        );
        let child = root.child(ScopeBudget::new());
        let mut calls = 0;
        let stop = run_fixpoint_with_context(10, &child, |_| {
            calls += 1;
            if calls == 2 {
                clock.advance(Duration::from_secs(5));
            }
            Ok::<_, ()>(true)
        })
        .unwrap();
        assert_eq!(stop, PipelineStop::Interrupted);
        assert_eq!(calls, 2);
        assert_eq!(child.stop_reason(), Some(StopReason::DeadlineExceeded));
    }

    #[test]
    fn run_step_with_context_skips_when_parent_cancelled() {
        let root = SolveContext::root(ScopeBudget::new());
        let child = root.child(ScopeBudget::new());
        root.cancel();
        let mut calls = 0;
        let ran = run_step_with_context(&child, || {
            calls += 1;
            Ok::<_, ()>(())
        })
        .unwrap();
        assert!(!ran);
        assert_eq!(calls, 0);
        assert_eq!(child.stop_reason(), Some(StopReason::Cancelled));
    }

    #[test]
    fn fixpoint_with_context_runs_final_admitted_pass_substeps() {
        let ctx = SolveContext::root(ScopeBudget::new().with_work_limit(1));
        let mut passes = 0;
        let mut substeps = 0;
        let stop = run_fixpoint_with_context(5, &ctx, |_| {
            passes += 1;
            for _ in 0..3 {
                assert!(run_step_with_context(&ctx, || {
                    substeps += 1;
                    Ok::<_, ()>(())
                })?);
            }
            Ok::<_, ()>(true)
        })
        .unwrap();
        assert_eq!(stop, PipelineStop::Interrupted);
        assert_eq!(passes, 1);
        assert_eq!(substeps, 3);
        assert_eq!(ctx.stop_reason(), Some(StopReason::WorkBudgetExceeded));
    }

    #[test]
    fn fixpoint_with_context_stops_mid_admitted_pass_on_cancel() {
        let ctx = SolveContext::root(ScopeBudget::new().with_work_limit(1));
        let mut substeps = 0;
        let stop = run_fixpoint_with_context(5, &ctx, |_| {
            assert!(run_step_with_context(&ctx, || {
                substeps += 1;
                ctx.cancel();
                Ok::<_, ()>(())
            })?);
            let second_ran = run_step_with_context(&ctx, || {
                substeps += 1;
                Ok::<_, ()>(())
            })?;
            assert!(!second_ran);
            Ok::<_, ()>(false)
        })
        .unwrap();
        assert_eq!(stop, PipelineStop::Stable);
        assert_eq!(substeps, 1);
        assert_eq!(ctx.stop_reason(), Some(StopReason::Cancelled));
    }
}
