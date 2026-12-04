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
    println!("lpw_btran_calls: {}", w.btran_calls);
    println!("lpw_ftran_alpha_calls: {}", w.ftran_alpha_calls);
    println!("lpw_ftran_sigma_calls: {}", w.ftran_sigma_calls);
    println!("lpw_ftran_flip_calls: {}", w.ftran_flip_calls);
    println!("lpw_ftran_eta_calls: {}", w.ftran_eta_calls);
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
    println!("lpw_pivot_commits: {}", w.pivot_commits);
    println!("lpw_price_cols_scanned: {}", w.price_cols_scanned);
    println!("lpw_price_nnz_visited: {}", w.price_nnz_visited);
    println!("lpw_price_deadline_checks: {}", w.price_deadline_checks);
    println!("lpw_ubscan_deadline_checks: {}", w.ubscan_deadline_checks);
    println!("lpw_atupper_refresh_cols: {}", w.atupper_refresh_cols);
    println!("lpw_rc_cols_updated: {}", w.rc_cols_updated);
    println!("lpw_rho_iters: {}", w.rho_iters);
    println!("lpw_rho_nnz_sum: {}", w.rho_nnz_sum);
    println!("lpw_rho_nnz_max: {}", w.rho_nnz_max);
    println!("lpw_rho_hypersparse_iters: {}", w.rho_hypersparse_iters);
    println!("lpw_rho_mid_iters: {}", w.rho_mid_iters);
    println!("lpw_rho_dense_iters: {}", w.rho_dense_iters);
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
