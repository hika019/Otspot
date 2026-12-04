//! Env-gated printing of the bounded-dual LP work counters (issue 118).
//!
//! The counters themselves live in `otspot_core` (always-on, cheap; see
//! `otspot_core::diag::lp_bounded_dual_work_snapshot`). This module only
//! centralizes the bench-binary hygiene: reset immediately before the
//! measured solve, print the snapshot last as `lpw_*` key lines, keyed for
//! grep/awk aggregation. Attribution is exact at `--threads 1`.

use otspot_core::diag::{
    lp_bounded_dual_work_snapshot, lp_bounded_dual_work_stats_enabled, lp_mint_work_snapshot,
    reset_lp_bounded_dual_work_counters, reset_lp_mint_work_counters,
};

/// Whether the `OTSPOT_LP_WORK_STATS` gate is active.
pub fn enabled() -> bool {
    lp_bounded_dual_work_stats_enabled()
}

/// Zero the counters (call right before the measured solve).
pub fn reset() {
    reset_lp_bounded_dual_work_counters();
    reset_lp_mint_work_counters();
}

/// Print the current snapshot as `lpw_*: <u64>` key lines.
pub fn print_snapshot() {
    let w = lp_bounded_dual_work_snapshot();
    println!("lpw_ftran_reverify_calls: {}", w.ftran_reverify_calls);
    println!("lpw_reverify_refactor_calls: {}", w.reverify_refactor_calls);
    let m = lp_mint_work_snapshot();
    println!(
        "lpw_dual_reverify_ftran_calls: {}",
        m.dual_reverify_ftran_calls
    );
    println!(
        "lpw_dual_reverify_refactor_calls: {}",
        m.dual_reverify_refactor_calls
    );
    println!(
        "lpw_primal_reverify_ftran_calls: {}",
        m.primal_reverify_ftran_calls
    );
    println!(
        "lpw_primal_reverify_refactor_calls: {}",
        m.primal_reverify_refactor_calls
    );
    println!("lpw_ubscan_deadline_checks: {}", w.ubscan_deadline_checks);
}

/// Reset for one measured solve and return the gate state (mirror of
/// `allocstats::init_from_env` usage in the bench binaries).
pub fn init_from_env() -> bool {
    let on = enabled();
    if on {
        reset();
    }
    on
}

/// Gate + print pair used at the tail of a bench binary.
pub fn print_if_enabled(on: bool) {
    if on {
        print_snapshot();
    }
}
