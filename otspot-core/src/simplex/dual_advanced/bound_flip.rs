//! Bound-flip invocation counter for the bounded primal cores.
//!
//! The BFRT entering-selection primitive that used to live here
//! (`bfrt_select_entering`, Maros 2003 §3.7 / §7.6) was removed in issue
//! 149: the bounded *dual* priced loop that consumed it is structurally
//! unreachable under production routing (issue 139 structural proof +
//! 47-solve measurement — `lpw_pivot_commits = 0`,
//! `lpw_price_cols_scanned = 0` on netlib 9×2 methods, 7 generated LP
//! classes and MIP 5 problems). Bound flips still happen: the bounded
//! primal cores (`bounded_core/primal.rs`) flip the entering variable to
//! its opposite bound through the two-sided ratio test in
//! `bounded_core/leaving.rs` (`BoundedLeave::Flip`). This module keeps the
//! counter those flip sites bump, which the wiring sentinels read.

use std::cell::Cell;

// Bound-flip probe counter — sentinel tests verify wiring is live.
// `Cell` + `thread_local!`: no atomic on hot path, isolated per `#[test]` thread.
thread_local! {
    static BFRT_FLIP_INVOCATIONS: Cell<u64> = const { Cell::new(0) };
}

/// Reset the per-thread BFRT flip counter. Test-only helper.
pub fn reset_bfrt_flip_invocations() {
    BFRT_FLIP_INVOCATIONS.with(|c| c.set(0));
}

/// Read the per-thread BFRT flip counter.
pub fn bfrt_flip_invocations() -> u64 {
    BFRT_FLIP_INVOCATIONS.with(|c| c.get())
}

pub(super) fn bump_bfrt_flip_invocations() {
    BFRT_FLIP_INVOCATIONS.with(|c| c.set(c.get().saturating_add(1)));
}
