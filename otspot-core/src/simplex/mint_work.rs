//! Work counters for the shared Optimal-verification mints (issue 140 m3).
//!
//! The bounded dispatch already reports its terminal-mint refactorizations
//! through `lp_bounded_dual_work_snapshot`; the two *shared* verification
//! guards (issue 140's duplicate-factorization skip) sat uninstrumented:
//! `dual_common::mint_optimal_after_fresh_reverify` (legacy + advanced dual
//! loops) and the pre-Optimal reverify branch in
//! `primal::core::revised_simplex_core`. Without them, an `lp_solve` diag
//! run on a non-bounded route could not see the refactor/reverify ratio the
//! bounded counters exposed on gen-ip016.
//!
//! Same design contract as the bounded counters (issues 118/130):
//! thread-local `Cell<u64>` incremented once per verification — minting is
//! once per solve, so the increment is off the pivot hot path and solve
//! results are bit-identical to the uninstrumented build. Reset, the
//! measured solve and the snapshot read must share one thread for exact
//! attribution. The counters are split per guard site (never one shared
//! bucket) so reverting one guard moves only its own pair of counters —
//! the sentinel tests in `simplex/tests.rs` rely on that independence.

thread_local! {
    /// Fresh-verification FTRAN inside `dual_common::mint_optimal_after_fresh_reverify`.
    static DUAL_REVERIFY_FTRAN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// LU refactorizations actually executed inside that dual mint (issue 140:
    /// zero exactly when the mint reused the caller's fresh factorization).
    static DUAL_REVERIFY_REFACTORS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Fresh-verification FTRAN inside `primal::core::revised_simplex_core`'s
    /// pre-Optimal reverify branch.
    static PRIMAL_REVERIFY_FTRAN: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// LU refactorizations actually executed inside that primal branch.
    static PRIMAL_REVERIFY_REFACTORS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Records one fresh-verification FTRAN in the shared dual mint (call site:
/// `dual_common::mint_optimal_after_fresh_reverify`).
pub(crate) fn note_dual_mint_ftran() {
    DUAL_REVERIFY_FTRAN.set(DUAL_REVERIFY_FTRAN.get() + 1);
}

/// Records one LU refactorization executed inside the shared dual mint.
pub(crate) fn note_dual_mint_refactor() {
    DUAL_REVERIFY_REFACTORS.set(DUAL_REVERIFY_REFACTORS.get() + 1);
}

/// Records one fresh-verification FTRAN in the primal pre-Optimal branch
/// (call site: `primal::core::revised_simplex_core`).
pub(crate) fn note_primal_verify_ftran() {
    PRIMAL_REVERIFY_FTRAN.set(PRIMAL_REVERIFY_FTRAN.get() + 1);
}

/// Records one LU refactorization executed inside the primal pre-Optimal
/// branch.
pub(crate) fn note_primal_verify_refactor() {
    PRIMAL_REVERIFY_REFACTORS.set(PRIMAL_REVERIFY_REFACTORS.get() + 1);
}

/// Snapshot of the shared-mint work counters for the calling thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LpMintWorkSnapshot {
    /// Dual-mint fresh-verification FTRAN invocations.
    pub dual_reverify_ftran_calls: u64,
    /// LU refactorizations executed inside the dual mint. Zero means every
    /// mint reused the factorization its caller already built (issue 140
    /// fresh-basis skip).
    pub dual_reverify_refactor_calls: u64,
    /// Primal pre-Optimal fresh-verification FTRAN invocations.
    pub primal_reverify_ftran_calls: u64,
    /// LU refactorizations executed inside the primal pre-Optimal branch.
    pub primal_reverify_refactor_calls: u64,
}

/// Reads the calling thread's shared-mint work counters. Reset, the measured
/// solve and this read must share one thread for exact attribution.
pub fn lp_mint_work_snapshot() -> LpMintWorkSnapshot {
    LpMintWorkSnapshot {
        dual_reverify_ftran_calls: DUAL_REVERIFY_FTRAN.get(),
        dual_reverify_refactor_calls: DUAL_REVERIFY_REFACTORS.get(),
        primal_reverify_ftran_calls: PRIMAL_REVERIFY_FTRAN.get(),
        primal_reverify_refactor_calls: PRIMAL_REVERIFY_REFACTORS.get(),
    }
}

/// Zeroes the calling thread's shared-mint work counters. Consumers reset
/// before the measured solve so the after-solve snapshot covers exactly one
/// verification.
pub fn reset_lp_mint_work_counters() {
    DUAL_REVERIFY_FTRAN.set(0);
    DUAL_REVERIFY_REFACTORS.set(0);
    PRIMAL_REVERIFY_FTRAN.set(0);
    PRIMAL_REVERIFY_REFACTORS.set(0);
}
