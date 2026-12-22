//! LP presolve: collects 13 reductions and the inverse metadata for postsolve.
//!
//! Fixpoint loop (shared `otspot_num::run_fixpoint`) over up to
//! `SolverOptions::presolve_max_pass` passes of:
//! 1. Fixed variable (lb == ub)
//! 2. Singleton row (Eq / Le / Ge) → variable value or bound tightening
//!    2b. Forcing row (activity-tight → fix all vars)
//!    3a/3b. Empty row / column
//! 4. Redundant row from activity
//! 5. Bounds tightening
//! 6. Doubleton Eq (R6)
//! 7. Free-variable substitution (R15)
//! 8. Free singleton column (R5)
//!    9–11 live in `transforms_dominance.rs` (parallel row / dup-dom col / dual fixing).
//! 12. Dependent Eq rows (`dependent_eq.rs`), run before Step 1 to preserve exact input.

mod bounds;
mod dependent_eq;
mod doubleton;
mod driver;
mod empty_redundant;
mod fixed;
mod forcing;
mod free;
mod singleton;
mod state;
mod substitution;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_per_step;

pub(crate) use driver::run_presolve_controlled;
pub use driver::{run_presolve, run_presolve_with_flags};
#[cfg(test)]
pub(crate) use state::count_rebuild_scratch_entry;
pub(crate) use state::{PostsolveStep, PresolveState};
pub use state::{PresolveFlags, PresolveResult, PresolveStatus};
