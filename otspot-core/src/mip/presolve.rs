//! MIP-specific presolve: integer bound tightening via coefficient propagation.
//!
//! LP bound tightening infers implied variable bounds from linear constraints.
//! For integer variables the implied bound is additionally rounded (floor/ceil),
//! which is strictly stronger: a real-valued implied ub of 3.7 gives only `x ≤ 3`
//! for an integer variable rather than `x ≤ 3.7`.

use crate::presolve::activity::propagate_row_bounds;
use crate::problem::ConstraintType;
#[cfg(test)]
use crate::problem::LpProblem;
use crate::tolerances::ZERO_TOL;
use otspot_num::sparse::CscMatrix;
use otspot_num::{run_fixpoint, PipelineStop, SolveControl};
#[cfg(test)]
use std::time::Instant;

/// Maximum number of bound-propagation rounds in the iterative tightening loop.
const MAX_PRESOLVE_ROUNDS: usize = 10;

/// Maximum number of binary variables probed per presolve invocation.
///
/// Probing runs one propagation pass for each fixing (0 and 1) of each candidate.
/// For large problems this can dominate wall time; capping at this limit keeps
/// presolve overhead bounded regardless of problem size.
const MAX_PROBE_CANDIDATES: usize = 40;

// Test-only observability, entirely `#[cfg(test)]` (definition and every call
// site), so production builds pay nothing. Mirrors the `PHASE2_*`/`QR_*`
// mechanisms in `crate::presolve::qp_phase2`. Hooks are thread-local: the
// work-count arms only fire on the arming thread, so sentinels must solve
// with `threads = 1` (parallel workers would silently no-op).
// * `ROW_LIST_BUILDS` counts `LinearRows::build` calls — the sentinel that
//   row-list construction is once per solve, not per node.
// * `NODE_TIGHTEN_CALLS` counts outer-round invocations inside
//   `tighten_bounds_at_node` — the inner-`Stable`-skips-rescan sentinel.
// * `NODE_ROWS_EXAMINED` + `CANCEL_AFTER_ROWS` + `CANCEL_SIGNAL` give a
//   deterministic (work-count, not wall-clock) stand-in for a cancel/deadline
//   race arriving mid-row-pass: at the target examined-row count the signal
//   flips the same `AtomicBool` the test passed as `SolveControl::cancel`, so
//   the production `control.check()` path — not a bypass — observes it.
#[cfg(test)]
thread_local! {
    static ROW_LIST_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NODE_TIGHTEN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static NODE_ROWS_EXAMINED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static CANCEL_AFTER_ROWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static CANCEL_SIGNAL: std::sync::Arc<std::sync::atomic::AtomicBool> =
        std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
}

#[cfg(test)]
fn test_record_row_list_build() {
    ROW_LIST_BUILDS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
fn test_record_node_tighten_call() {
    NODE_TIGHTEN_CALLS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
fn test_record_node_row_examined() {
    let examined = NODE_ROWS_EXAMINED.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if CANCEL_AFTER_ROWS.with(std::cell::Cell::get) == Some(examined) {
        CANCEL_SIGNAL.with(|flag| flag.store(true, std::sync::atomic::Ordering::Relaxed));
    }
}

/// Reset all node-propagation test counters (thread-local; the serial driver
/// and these accessors run on the same thread).
#[cfg(test)]
pub(crate) fn test_reset_node_prop_counters() {
    ROW_LIST_BUILDS.with(|c| c.set(0));
    NODE_TIGHTEN_CALLS.with(|c| c.set(0));
    NODE_ROWS_EXAMINED.with(|c| c.set(0));
    CANCEL_AFTER_ROWS.with(|c| c.set(None));
    CANCEL_SIGNAL.with(|f| f.store(false, std::sync::atomic::Ordering::Relaxed));
}

#[cfg(test)]
pub(crate) fn test_row_list_builds() -> usize {
    ROW_LIST_BUILDS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn test_node_tighten_calls() -> usize {
    NODE_TIGHTEN_CALLS.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn test_node_rows_examined() -> usize {
    NODE_ROWS_EXAMINED.with(std::cell::Cell::get)
}

/// Arm the deterministic mid-pass stop: flip the returned shared flag (hand
/// it to `SolveControl::cancel` / `SolverOptions::cancel_flag`) once exactly
/// `after_rows` rows of node propagation have been examined.
#[cfg(test)]
pub(crate) fn test_arm_cancel_after_rows(
    after_rows: usize,
) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    test_reset_node_prop_counters();
    CANCEL_AFTER_ROWS.with(|c| c.set(Some(after_rows)));
    CANCEL_SIGNAL.with(|f| {
        f.store(false, std::sync::atomic::Ordering::Relaxed);
        f.clone()
    })
}

/// Deadline variant: a deadline stamped at call time is already expired by
/// the time `control.check()` reads it (`SolveControl::check` fires on `>=`
/// against the monotonic clock, which never runs backwards), giving the
/// wall-clock-free counterpart of the armed cancel — no real-time assertion
/// or sleep anywhere in the test.
#[cfg(test)]
pub(crate) fn test_past_deadline() -> std::time::Instant {
    std::time::Instant::now()
}

/// Summary returned by [`probe_with_control`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct PresolveSummary {
    /// Number of bound-propagation rounds completed.
    pub rounds: usize,
    /// Variables whose bounds were tightened by propagation across all rounds.
    pub tightened_by_propagation: usize,
    /// Variables fixed or tightened by probing.
    pub tightened_by_probing: usize,
}

/// Build CSR row lists from a CSC matrix.
fn canonicalize_tightened_bounds(lb: f64, ub: f64, is_integer: bool) -> Option<(f64, f64)> {
    if lb <= ub {
        return Some((lb, ub));
    }
    if lb - ub > ZERO_TOL {
        return None;
    }
    if is_integer {
        let int_lb = lb.ceil();
        let int_ub = ub.floor();
        if int_lb <= int_ub {
            Some((int_lb, int_ub))
        } else if (lb - int_ub).abs() <= ZERO_TOL {
            Some((int_ub, int_ub))
        } else if (int_lb - ub).abs() <= ZERO_TOL {
            Some((int_lb, int_lb))
        } else {
            None
        }
    } else {
        Some((ub, ub))
    }
}

/// Process-global work counters for the `build_rows` pass (issue 121 MVP).
///
/// The row-building loop is the per-node CSC full scan in the MIP presolve
/// path (called up to 3 times per node), so "calls × visited nnz" is the
/// natural work proxy for it. The inner loop only bumps a local integer
/// (register-class cost, no atomic); the process-global atomics are touched
/// exactly twice per `build_rows` call, keeping the always-on instrumentation
/// at a few instructions per call with no env gate needed to be cheap.
/// Attribution is exact only for `threads = 1` (node boundaries cross
/// worker threads otherwise — same caveat as the simplex fallback counters).
static BUILD_ROWS_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BUILD_ROWS_SCANNED_NNZ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Snapshot of the `build_rows` work counters (see
/// `crate::diag::MipPresolveWorkSnapshot`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MipPresolveWorkSnapshot {
    /// `build_rows` invocations since the last reset.
    pub build_rows_calls: u64,
    /// Total CSC entries visited by those invocations.
    pub build_rows_scanned_nnz: u64,
    /// Node-propagation calls (`tighten_bounds_at_node`) since the last reset.
    pub node_prop_calls: u64,
    /// Node-propagation calls whose outer round budget ended while still
    /// tightening (see `NODE_PROP_OUTER_EXHAUSTED`).
    pub node_prop_outer_exhausted: u64,
    /// Inner tightening runs (`tighten_inner`) since the last reset.
    pub node_prop_inner_calls: u64,
    /// Inner runs that spent their round budget while still tightening.
    pub node_prop_inner_exhausted: u64,
    /// Rows examined by node propagation since the last reset.
    pub node_prop_rows_examined: u64,
    /// Stored row coefficients visited by node propagation since the last
    /// reset (see `NODE_PROP_NNZ` for the counting convention).
    pub node_prop_visited_nnz: u64,
    /// `ColRows` column-to-row incidence constructions (see
    /// `INCIDENCE_BUILDS` — one construction per search-input preparation on
    /// the B&B path, gated exactly like `build_rows_calls`).
    pub incidence_builds: u64,
}

/// Process-global work counters for the per-node propagation machinery
/// (issue 111 Phase A; same instrumentation contract as `BUILD_ROWS_*`: the
/// hot loops bump a register-class local and the atomics are touched once per
/// logical unit, so the always-on cost is a few instructions with no env
/// gate. Exact attribution only at `threads = 1`, as for build-row counts).
///
/// * `NODE_PROP_CALLS` — `tighten_bounds_at_node` invocations (node popped
///   with propagation data available; the driver's unit of propagation).
/// * `NODE_PROP_OUTER_EXHAUSTED` — calls whose outer fixpoint spent all
///   [`MAX_PROPAGATION_PASSES`] inner runs (`PipelineStop::PassLimit`).
/// * `NODE_PROP_INNER_CALLS` — `tighten_inner` runs (each up to
///   [`MAX_PRESOLVE_ROUNDS`] full row passes).
/// * `NODE_PROP_INNER_EXHAUSTED` — inner runs ending in round-budget
///   exhaustion while still tightening (`InnerTighten::Exhausted`).
/// * `NODE_PROP_ROWS` / `NODE_PROP_NNZ` — rows examined / stored row
///   coefficients visited by `node_propagation_pass` (an entry counts once
///   per row examination: the monotone "coefficients touched" proxy the
///   differential propagation is compared against, not a memory count).
/// * `INCIDENCE_BUILDS` — [`LinearRows::build`] sites that materialized the
///   [`ColRows`] sibling; the "row lists and incidence each built once"
///   contract with `BUILD_ROWS_CALLS`.
static NODE_PROP_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NODE_PROP_OUTER_EXHAUSTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static NODE_PROP_INNER_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NODE_PROP_INNER_EXHAUSTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static NODE_PROP_ROWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NODE_PROP_NNZ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static INCIDENCE_BUILDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Reads the `build_rows` work counters (relaxed loads).
pub fn mip_presolve_work_snapshot() -> MipPresolveWorkSnapshot {
    MipPresolveWorkSnapshot {
        build_rows_calls: BUILD_ROWS_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        build_rows_scanned_nnz: BUILD_ROWS_SCANNED_NNZ.load(std::sync::atomic::Ordering::Relaxed),
        node_prop_calls: NODE_PROP_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        node_prop_outer_exhausted: NODE_PROP_OUTER_EXHAUSTED
            .load(std::sync::atomic::Ordering::Relaxed),
        node_prop_inner_calls: NODE_PROP_INNER_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        node_prop_inner_exhausted: NODE_PROP_INNER_EXHAUSTED
            .load(std::sync::atomic::Ordering::Relaxed),
        node_prop_rows_examined: NODE_PROP_ROWS.load(std::sync::atomic::Ordering::Relaxed),
        node_prop_visited_nnz: NODE_PROP_NNZ.load(std::sync::atomic::Ordering::Relaxed),
        incidence_builds: INCIDENCE_BUILDS.load(std::sync::atomic::Ordering::Relaxed),
    }
}

/// Zeroes the `build_rows` work counters. Bench binaries reset before the
/// measured solve so the after-solve snapshot covers exactly one solve.
pub fn reset_mip_presolve_work_counters() {
    BUILD_ROWS_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
    BUILD_ROWS_SCANNED_NNZ.store(0, std::sync::atomic::Ordering::Relaxed);
    NODE_PROP_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
    NODE_PROP_OUTER_EXHAUSTED.store(0, std::sync::atomic::Ordering::Relaxed);
    NODE_PROP_INNER_CALLS.store(0, std::sync::atomic::Ordering::Relaxed);
    NODE_PROP_INNER_EXHAUSTED.store(0, std::sync::atomic::Ordering::Relaxed);
    NODE_PROP_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
    NODE_PROP_NNZ.store(0, std::sync::atomic::Ordering::Relaxed);
    INCIDENCE_BUILDS.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Env gate for *printing* the work counters (`1` or `true`). The counters
/// themselves are always-on (see the statics' docs for the cost argument).
pub fn mip_work_stats_enabled() -> bool {
    std::env::var("OTSPOT_MIP_WORK_STATS")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// The two transposed adjacency lists produced by [`build_rows_impl`]:
/// stored row entries (`(col, value)` per row) and, when requested, the
/// column→row incidence (row ids per column). Named to keep the signature
/// readable (clippy::type_complexity).
type BuiltRowStructures = (Vec<Vec<(usize, f64)>>, Vec<Vec<usize>>);

/// Scan the CSC once into row lists, optionally also filling the column-to-
/// row incidence (`want_cols`). Both directions see exactly the same stored
/// nonzero entries (`val != 0.0` filter applied once), so the col lists are
/// the exact transpose of the row lists by construction and sub-`ZERO_TOL`
/// entries remain visible to activity calculation. The counter pair is bumped
/// once per call regardless of direction.
fn build_rows_impl(
    n: usize,
    a: &CscMatrix,
    m: usize,
    want_cols: bool,
    row_mask: Option<&[bool]>,
) -> BuiltRowStructures {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    let mut cols: Vec<Vec<usize>> = if want_cols {
        vec![Vec::new(); n]
    } else {
        Vec::new()
    };
    // Non-atomic scan counter: the per-entry cost must stay at a plain add.
    let mut scanned: u64 = 0;
    for j in 0..n {
        for k in a.col_ptr()[j]..a.col_ptr()[j + 1] {
            let row = a.row_ind()[k];
            let val = a.values()[k];
            scanned += 1;
            if val != 0.0 && row_mask.is_none_or(|mask| mask[row]) {
                rows[row].push((j, val));
                if want_cols {
                    cols[j].push(row);
                }
            }
        }
    }
    BUILD_ROWS_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    BUILD_ROWS_SCANNED_NNZ.fetch_add(scanned, std::sync::atomic::Ordering::Relaxed);
    (rows, cols)
}

fn build_rows(n: usize, a: &CscMatrix, m: usize) -> Vec<Vec<(usize, f64)>> {
    build_rows_impl(n, a, m, false, None).0
}

/// Column-to-row incidence lists: the sibling of [`LinearRows`]' row lists,
/// produced by the same single CSC scan and owned by the same single-owner
/// struct (design decision 127-#1). `rows_of(j)` lists the rows keeping a
/// stored entry in column `j`. Node propagation's differential seeding reads
/// rows touched by a bound-change diff through this direction; the row
/// direction stays the driving side of the propagation itself.
pub(crate) struct ColRows {
    col_rows: Vec<Vec<usize>>,
}

impl ColRows {
    /// Rows containing column `j` (ascending row ids in CSC scan order).
    pub(crate) fn rows_of(&self, j: usize) -> &[usize] {
        &self.col_rows[j]
    }
}

/// Row incidence lists shared by every node propagation of one solve.
///
/// The B&B driver builds this exactly once per solve from the
/// [`Relaxation::propagation_data`] CSC matrix (see
/// [`super::prepare_search_inputs`]) and every node-level propagation then
/// borrows it through [`super::SearchCtx`]. This is sound because the
/// relaxation matrix `A` is immutable for the whole search: `root_presolve`
/// runs once before the tree exists and every node LP shares that single
/// reduced matrix (see the `skip_node_presolve` doc), and in-tree cuts are
/// node-local — cut rows live only in the separating node's local clone and
/// are never propagated to other nodes or children (see
/// [`Relaxation::separate_tree_cuts`]). Parallel workers share the same build
/// through the shared `&SearchCtx` borrow of `thread::scope`; no reference
/// counting is needed because the build's owner is the driver frame, which
/// outlives every worker.
///
/// [`Relaxation::propagation_data`]: super::Relaxation::propagation_data
/// [`Relaxation::separate_tree_cuts`]: super::Relaxation::separate_tree_cuts
pub(crate) struct LinearRows {
    rows: Vec<Vec<(usize, f64)>>,
    /// Column-to-row incidence built by the same scan (see [`ColRows`]).
    cols: ColRows,
}

impl LinearRows {
    /// Build the row lists and col incidence for one solve (the single
    /// counted construction site for BOTH directions: node propagation never
    /// rebuilds, it only borrows this result).
    pub(crate) fn build(n: usize, a: &CscMatrix, m: usize) -> Self {
        Self::build_filtered(n, a, m, None)
    }

    /// Build row lists and col incidence, skipping rows where `row_mask[k] == false`.
    ///
    /// Skipped rows remain empty `Vec::new()` so row indices stay aligned 1-to-1
    /// with `b` and `constraint_types`, while `propagate_row_bounds` treats empty
    /// rows as O(1) no-ops.
    pub(crate) fn build_filtered(
        n: usize,
        a: &CscMatrix,
        m: usize,
        row_mask: Option<&[bool]>,
    ) -> Self {
        #[cfg(test)]
        test_record_row_list_build();
        let (rows, col_rows) = build_rows_impl(n, a, m, true, row_mask);
        INCIDENCE_BUILDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            rows,
            cols: ColRows { col_rows },
        }
    }
}

/// Tighten bounds from one row and apply the implied updates. `None` means
/// the row's implied bounds contradict the current domain (infeasible).
/// Returns the number of variables tightened beyond [`ZERO_TOL`].
///
/// `changed_out` (worklist path) receives exactly those variables `j` whose
/// bounds moved beyond `ZERO_TOL` — the same predicate that drives the pass
/// "did this round tighten anything" continuation, so re-seeding rows through
/// the col incidence from this list is consistent with the round-continuation
/// rule. Bounds moved within `ZERO_TOL` are still applied (unchanged existing
/// behavior) but do not count as a change to propagate.
fn tighten_row(
    row: &[(usize, f64)],
    constraint_type: ConstraintType,
    rhs: f64,
    bounds: &mut [(f64, f64)],
    integer_mask: &[bool],
    mut changed_out: Option<&mut Vec<usize>>,
) -> Option<usize> {
    let updates = propagate_row_bounds(row, bounds, constraint_type, rhs, Some(integer_mask))?;
    let mut tightened = 0usize;
    for (j, new_lb, new_ub) in updates {
        if (new_lb - bounds[j].0).abs() > ZERO_TOL || (new_ub - bounds[j].1).abs() > ZERO_TOL {
            tightened += 1;
            if let Some(out) = changed_out.as_deref_mut() {
                out.push(j);
            }
        }
        bounds[j] = (new_lb, new_ub);
    }
    Some(tightened)
}

/// One pass of bound propagation over all rows.
///
/// Updates `bounds` in-place. Returns `None` on infeasibility,
/// `Some(count)` where count is the number of variables tightened.
///
/// `pub(super)`: also drives the fixpoint of [`super::root_presolve`]'s
/// reduction loop (same node semantics, applied on the mutable reduction
/// state instead of the original CSC).
pub(super) fn propagation_pass(
    rows: &[Vec<(usize, f64)>],
    constraint_types: &[ConstraintType],
    b: &[f64],
    bounds: &mut [(f64, f64)],
    integer_mask: &[bool],
) -> Option<usize> {
    let mut tightened = 0usize;
    for (i, row) in rows.iter().enumerate() {
        tightened += tighten_row(row, constraint_types[i], b[i], bounds, integer_mask, None)?;
    }
    Some(tightened)
}

/// Outcome of one row pass on the node-propagation path.
enum NodePass {
    /// Every row was visited; payload is the number of variables tightened.
    Tightened(usize),
    /// A row proved the node's bounds infeasible.
    Infeasible,
    /// `control` signaled a stop mid-pass. Nothing is proven: partial bounds
    /// must be discarded and the search stopped (an interrupted propagation
    /// is not an infeasible one).
    Interrupted,
}

/// One row pass over `rows`, polling `control` before each examined row.
///
/// The per-row check follows the stop-granularity policy established in #101
/// (`qp_phase2`'s per-item checks): the post-stop work leak is one row
/// (overshoot bounded by ~1ms) instead of one full O(nnz) pass. With a
/// default `SolveControl` both checks short-circuit on `None` fields — no
/// syscall, no behavior change.
fn node_propagation_pass(
    rows: &[Vec<(usize, f64)>],
    constraint_types: &[ConstraintType],
    b: &[f64],
    bounds: &mut [(f64, f64)],
    integer_mask: &[bool],
    control: SolveControl<'_>,
) -> NodePass {
    debug_assert_eq!(
        rows.len(),
        b.len(),
        "row lists, rhs and types must come from the same relaxation data"
    );
    debug_assert_eq!(
        rows.len(),
        constraint_types.len(),
        "row lists, rhs and types must come from the same relaxation data"
    );
    let mut tightened = 0usize;
    // Work accounting locals: one add per examined row, committed as a single
    // atomic pair on every return path (see the NODE_PROP_* statics doc).
    let mut visited_nnz = 0u64;
    let commit = |visited_nnz: u64, examined: u64| {
        NODE_PROP_ROWS.fetch_add(examined, std::sync::atomic::Ordering::Relaxed);
        NODE_PROP_NNZ.fetch_add(visited_nnz, std::sync::atomic::Ordering::Relaxed);
    };
    for (i, row) in rows.iter().enumerate() {
        visited_nnz += row.len() as u64;
        #[cfg(test)]
        test_record_node_row_examined();
        if control.check().is_err() {
            commit(visited_nnz, (i + 1) as u64);
            return NodePass::Interrupted;
        }
        match tighten_row(row, constraint_types[i], b[i], bounds, integer_mask, None) {
            Some(t) => tightened += t,
            None => {
                commit(visited_nnz, (i + 1) as u64);
                return NodePass::Infeasible;
            }
        }
    }
    commit(visited_nnz, rows.len() as u64);
    NodePass::Tightened(tightened)
}

/// Why a node-level propagation request stopped without returning tightened
/// bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodePropStop {
    /// Propagation proved the node's bounds infeasible (the caller prunes).
    Infeasible,
    /// The search's deadline/cancel fired mid-propagation; partial bounds
    /// are discarded and the caller must stop the search the same way a
    /// deadline expiry between nodes does.
    Interrupted,
}

/// Outcome of one inner (≤ [`MAX_PRESOLVE_ROUNDS`]-round) tightening run.
enum InnerTighten {
    /// A full row pass tightened nothing beyond `ZERO_TOL`: the bounds are a
    /// propagation fixed point.
    Converged(Vec<(f64, f64)>),
    /// The round budget ran out while the last round was still tightening —
    /// the fixed point may lie beyond, so continuation rounds are warranted.
    Exhausted(Vec<(f64, f64)>),
    /// Infeasible or interrupted; payload distinguishes, no bounds are
    /// trustworthy.
    Aborted(NodePropStop),
}

/// Inner fixpoint: propagate to convergence (or the round budget) on shared
/// row lists, honoring `control` at every round boundary and per row.
fn tighten_inner(
    rows: &LinearRows,
    b: &[f64],
    constraint_types: &[ConstraintType],
    bounds: &[(f64, f64)],
    integer_mask: &[bool],
    control: SolveControl<'_>,
) -> InnerTighten {
    NODE_PROP_INNER_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut new_bounds = bounds.to_vec();
    let stop = run_fixpoint(
        MAX_PRESOLVE_ROUNDS,
        control,
        |_| match node_propagation_pass(
            &rows.rows,
            constraint_types,
            b,
            &mut new_bounds,
            integer_mask,
            control,
        ) {
            NodePass::Tightened(t) => Ok::<_, NodePropStop>(t > 0),
            NodePass::Infeasible => Err(NodePropStop::Infeasible),
            NodePass::Interrupted => Err(NodePropStop::Interrupted),
        },
    );
    match stop {
        Ok(PipelineStop::Stable) => InnerTighten::Converged(new_bounds),
        Ok(PipelineStop::PassLimit) => {
            NODE_PROP_INNER_EXHAUSTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            InnerTighten::Exhausted(new_bounds)
        }
        Ok(PipelineStop::Interrupted) => InnerTighten::Aborted(NodePropStop::Interrupted),
        Err(s) => InnerTighten::Aborted(s),
    }
}

/// Root-level (single inner fixpoint) bound tightening on shared row lists,
/// used by MIQP presolve and the MILP unit tests.
///
pub(crate) fn tighten_bounds_linear(
    rows: &LinearRows,
    b: &[f64],
    constraint_types: &[ConstraintType],
    bounds: &[(f64, f64)],
    integer_mask: &[bool],
    control: SolveControl<'_>,
) -> Result<Vec<(f64, f64)>, NodePropStop> {
    match tighten_inner(rows, b, constraint_types, bounds, integer_mask, control) {
        InnerTighten::Converged(b) | InnerTighten::Exhausted(b) => Ok(b),
        InnerTighten::Aborted(reason) => Err(reason),
    }
}

/// Maximum propagation passes in [`tighten_bounds_at_node`].
pub(crate) const MAX_PROPAGATION_PASSES: usize = 3;

/// Multi-pass bound tightening at a B&B node.
///
/// Runs up to [`MAX_PROPAGATION_PASSES`] inner fixpoints ([`MAX_PRESOLVE_ROUNDS`]
/// rounds each) over the solve-shared `rows`, honoring `control` (deadline and
/// cancel) at round boundaries and per row.
///
/// An inner fixpoint that ended `Stable` already *is* the verification that
/// another row pass changes nothing beyond `ZERO_TOL` (propagation is applied
/// over the returned bounds and tightened nothing), so no redundant
/// confirmation round is run — the previous implementation re-invoked the
/// whole inner fixpoint from scratch just to re-observe `changed == false`.
/// An inner `PassLimit` means the last round was still tightening, so the
/// outer loop keeps its existing continuation semantics and runs the next
/// round.
///
/// Returns `Ok(tightened)` on completion, `Err(Infeasible)` on a proven
/// contradiction, `Err(Interrupted)` when the search's stop fired mid-flight
/// (partial bounds discarded — not a prune).
pub(crate) fn tighten_bounds_at_node(
    rows: &LinearRows,
    b: &[f64],
    constraint_types: &[ConstraintType],
    bounds: &[(f64, f64)],
    integer_mask: &[bool],
    control: SolveControl<'_>,
) -> Result<Vec<(f64, f64)>, NodePropStop> {
    let mut current = bounds.to_vec();
    NODE_PROP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stop = run_fixpoint(MAX_PROPAGATION_PASSES, control, |_| {
        #[cfg(test)]
        test_record_node_tighten_call();
        match tighten_inner(rows, b, constraint_types, &current, integer_mask, control) {
            InnerTighten::Converged(next) => {
                current = next;
                Ok::<_, NodePropStop>(false)
            }
            InnerTighten::Exhausted(next) => {
                current = next;
                Ok::<_, NodePropStop>(true)
            }
            InnerTighten::Aborted(s) => Err(s),
        }
    });
    match stop {
        Ok(PipelineStop::Interrupted) => Err(NodePropStop::Interrupted),
        Ok(PipelineStop::PassLimit) => {
            NODE_PROP_OUTER_EXHAUSTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(current)
        }
        Ok(_) => Ok(current),
        Err(s) => Err(s),
    }
}

/// Threshold to abandon the worklist for full row scans on one node (issue
/// 111 differential propagation): if the set of rows the worklist would
/// examine in a round exceeds this fraction of all rows, the bookkeeping
/// (queue, dedup sort) and the scattered memory access cost more than a
/// single sequential `node_propagation_pass` over every row, so the node
/// switches to the full-scan path for its remaining rounds.
///
/// Rationale (issue 111 Phase A/B): on the sparse branch-and-bound shapes
/// the seed frontier of a branch node is the branching column's rows plus a
/// short cascade — a small fraction of `m` — so legitimate worklist rounds
/// never approach this fraction; frontiers at 1/8 of all rows occur exactly
/// on the dense-row / dense-mix shapes (sentinel
/// `dense_seed_falls_back_to_full_scan_result`) where a full pass costs at
/// most 8x the frontier and reads sequentially. Kept as integer
/// numerator/denominator (no float compare on the hot path); 1/8 leaves the
/// measured sparse headroom above ×4 margin while bounding the
/// abandoned-worklist waste per node.
const WORKLIST_FULLSCAN_ROWS_NUM: u64 = 1;
const WORKLIST_FULLSCAN_ROWS_DEN: u64 = 8;

/// True when `queued` rows exceed the full-scan fraction of `m` total rows.
fn worklist_should_fullscan(queued: u64, m: u64) -> bool {
    queued * WORKLIST_FULLSCAN_ROWS_DEN > m * WORKLIST_FULLSCAN_ROWS_NUM
}

/// Cap on the raw (pre-dedup) pending frontier before it is sort/dedup
/// flushed mid-round (issue 111, review finding on #145).
///
/// A round re-queues every row sharing a tightened column; when many rows
/// tighten the same columns the raw buffer grows as (rows x fan-out) until
/// the round-end dedup — the reported shape (N=R=1000) reaches ~10^9
/// entries (8 GB) before the end-of-round dedup or the dense fallback can
/// run. Flushing every `CAP` raw appends (re-armed after each flush at
/// `len + CAP`, so the trigger measures the raw entry rate, not the buffer
/// size) bounds memory at `distinct + CAP` entries and makes the total sort
/// cost proportional to the raw entries; legitimate sparse frontiers never
/// reach it (they are bounded by the 1/8-of-rows dense gate, which on the
/// measured suites is << CAP rows). If a flush leaves DISTINCT pending
/// beyond that dense gate, the node switches to sticky full passes mid-round
/// instead of flushing further — repeated sorts of a buffer that can no
/// longer shrink are the failure mode the second review round flagged.
const WORKLIST_PENDING_DEDUP_CAP: usize = 32_768;

/// Sort/dedup a pending frontier buffer in place, keeping it ascending so
/// the round's examination order stays deterministic regardless of how many
/// flushes preceded the round end.
fn worklist_flush_dedup(buf: &mut Vec<usize>) {
    buf.sort_unstable();
    buf.dedup();
}

/// Counts mid-round enqueue flushes only (the round-end and seed dedups are
/// not counted): the issue-111 test `pending_frontier_flushes_mid_round_on_
/// fanout_shape` asserts the hand-computed flush count for a fan-out shape,
/// which pins the cap wiring rather than the always-present round-end dedup.
#[cfg(test)]
pub(crate) static WORKLIST_PENDING_FLUSHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
/// Counts distinct-pending mid-round switches to full mode (review P2-2 on
/// #145): `oversized_distinct_pending_switches_to_full_scan_mid_round`
/// asserts the hand-computed switch count for a duplicate-free fan-out
/// shape where repeated flushing cannot shrink the buffer below the cap.
#[cfg(test)]
pub(crate) static WORKLIST_MIDROUND_SWITCHES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Per-node worklist state threaded through the capped inner runs (the
/// seeded analogue of a fresh `bounds.to_vec()` restart per full inner run).
struct WorklistState {
    /// Rows to examine in the next round (deduplicated row ids, ascending).
    frontier: Vec<usize>,
    /// Scratch buffer for the next round's frontier: appended raw and
    /// sort/dedup flushed every [`WORKLIST_PENDING_DEDUP_CAP`] entries, so
    /// it is ascending with at most one duplicate run below the cap at any
    /// time (final dedup at the round end).
    next: Vec<usize>,
    /// Scratch buffer for `tighten_row` changed columns.
    changed: Vec<usize>,
    /// Raw entries at which `next` is next flushed; after a flush it is
    /// re-armed to `next.len() + CAP`, so flushes are proportional to the
    /// raw entry rate (not the buffer size) and an already-distinct buffer
    /// at or above the cap is not re-sorted on every enqueue.
    pending_watermark: usize,
    /// Sticky: the frontier crossed [`WORKLIST_FULLSCAN_ROWS_NUM`] over
    /// [`WORKLIST_FULLSCAN_ROWS_DEN`] and all remaining rounds are full
    /// `node_propagation_pass` runs on this node.
    full_mode: bool,
}

/// How one worklist inner run ended (payload-free analogue of the
/// [`InnerTighten`] variants: bounds are threaded in place through `current`).
enum InnerEnd {
    /// The frontier emptied: every row has seen the current bounds since its
    /// members last changed, i.e. the same fixed point a full-scan `Stable`
    /// pass proves.
    Converged,
    /// The round budget ran out while the frontier was still non-empty (or
    /// full-mode passes were still tightening) — continuation is warranted.
    Exhausted,
    /// Infeasible or interrupted; `current` is not trustworthy.
    Aborted(NodePropStop),
}

/// One inner run of the differential propagation: drain frontier rounds,
/// re-queueing through the column incidence, within the same
/// [`MAX_PRESOLVE_ROUNDS`] round budget as [`tighten_inner`].
///
/// Round semantics (the capped-semantics contract of
/// [`tighten_bounds_at_node_worklist`], restated here for the loop): round r
/// examines each frontier row once, in ascending order, against the
/// partially-updated bounds (Gauss-Seidel, exactly like a full pass); a row
/// enters round r+1's frontier iff one of its member columns tightened
/// beyond `ZERO_TOL` during round r. A row outside the frontier is tight:
/// its last examination saw the current bounds and no member column changed
/// since. An empty frontier is therefore "every row is locally tight", the
/// same predicate that ends a full-scan fixpoint at `Stable`; `Exhausted`
/// keeps its meaning of "budget spent while rows were still dirty".
#[allow(clippy::too_many_arguments)]
fn worklist_inner(
    rows: &LinearRows,
    b: &[f64],
    constraint_types: &[ConstraintType],
    current: &mut [(f64, f64)],
    state: &mut WorklistState,
    integer_mask: &[bool],
    control: SolveControl<'_>,
) -> InnerEnd {
    NODE_PROP_INNER_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // Work committed as one atomic pair per inner run (register-class locals
    // in the hot loop — same contract as node_propagation_pass).
    let mut rows_seen = 0u64;
    let mut nnz_seen = 0u64;
    let end = worklist_inner_core(
        rows,
        b,
        constraint_types,
        current,
        state,
        integer_mask,
        control,
        &mut rows_seen,
        &mut nnz_seen,
    );
    NODE_PROP_ROWS.fetch_add(rows_seen, std::sync::atomic::Ordering::Relaxed);
    NODE_PROP_NNZ.fetch_add(nnz_seen, std::sync::atomic::Ordering::Relaxed);
    if matches!(end, InnerEnd::Exhausted) {
        NODE_PROP_INNER_EXHAUSTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    end
}

#[allow(clippy::too_many_arguments)]
fn worklist_inner_core(
    rows: &LinearRows,
    b: &[f64],
    constraint_types: &[ConstraintType],
    current: &mut [(f64, f64)],
    state: &mut WorklistState,
    integer_mask: &[bool],
    control: SolveControl<'_>,
    rows_seen: &mut u64,
    nnz_seen: &mut u64,
) -> InnerEnd {
    let m = rows.rows.len() as u64;
    'round: for _round in 0..MAX_PRESOLVE_ROUNDS {
        if state.frontier.is_empty() {
            return InnerEnd::Converged;
        }
        if control.check().is_err() {
            return InnerEnd::Aborted(NodePropStop::Interrupted);
        }
        if state.full_mode {
            // Full pass over every row; its row/nnz work commits inside
            // node_propagation_pass itself, so the run counters stay exact
            // for both modes without double counting here.
            match node_propagation_pass(
                &rows.rows,
                constraint_types,
                b,
                current,
                integer_mask,
                control,
            ) {
                NodePass::Tightened(t) => {
                    if t == 0 {
                        return InnerEnd::Converged;
                    }
                }
                NodePass::Infeasible => return InnerEnd::Aborted(NodePropStop::Infeasible),
                NodePass::Interrupted => return InnerEnd::Aborted(NodePropStop::Interrupted),
            }
            continue;
        }
        state.next.clear();
        state.pending_watermark = WORKLIST_PENDING_DEDUP_CAP;
        for &i in &state.frontier {
            let row = &rows.rows[i];
            *rows_seen += 1;
            *nnz_seen += row.len() as u64;
            #[cfg(test)]
            test_record_node_row_examined();
            if control.check().is_err() {
                return InnerEnd::Aborted(NodePropStop::Interrupted);
            }
            state.changed.clear();
            match tighten_row(
                row,
                constraint_types[i],
                b[i],
                current,
                integer_mask,
                Some(&mut state.changed),
            ) {
                Some(t) if t > 0 => {
                    // Re-queue every row sharing a tightened column. Rows
                    // already pending this round are collapsed by the capped
                    // flush below, so a column touched by several tightened
                    // rows this round is still re-examined exactly once next
                    // round, and the raw buffer never grows as rows x fan-out.
                    for &j in &state.changed {
                        state.next.extend_from_slice(rows.cols.rows_of(j));
                        if state.next.len() >= state.pending_watermark {
                            worklist_flush_dedup(&mut state.next);
                            state.pending_watermark = state.next.len() + WORKLIST_PENDING_DEDUP_CAP;
                            #[cfg(test)]
                            WORKLIST_PENDING_FLUSHES
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if worklist_should_fullscan(state.next.len() as u64, m) {
                                // The distinct pending set alone crossed the
                                // dense gate: dedup can no longer shrink the
                                // buffer below the cap, so every further
                                // enqueue would re-sort the whole frontier.
                                // Switch now (sticky, same contract as the
                                // round-end gate): rows examined so far stand,
                                // the remaining frontier is covered by the
                                // full passes, and `next` is dead state.
                                state.full_mode = true;
                                state.next.clear();
                                state.frontier.clear();
                                state.frontier.push(usize::MAX);
                                #[cfg(test)]
                                WORKLIST_MIDROUND_SWITCHES
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                continue 'round;
                            }
                        }
                    }
                }
                Some(_) => {}
                None => return InnerEnd::Aborted(NodePropStop::Infeasible),
            }
        }
        worklist_flush_dedup(&mut state.next);
        if worklist_should_fullscan(state.next.len() as u64, m) {
            // Dense frontier: this node switches to sequential full passes for
            // its remaining rounds (sticky). The rows examined so far stand
            // (they are sound tightenings); a full pass from here re-checks
            // every row anyway, so no dirty-row information is lost. In full
            // mode the frontier degrades to a "work pending" marker (the ids
            // are never used) so the round-loop's emptiness test keeps the
            // Converged/Exhausted meaning identical across modes. usize::MAX
            // is a deliberate tripwire: indexing it panics if the guard
            // above it ever regresses. The gate reads the DEDUPLICATED
            // frontier because that set is exactly next round's row
            // examinations — the quantity the cost argument bounds.
            state.full_mode = true;
            state.frontier.clear();
            state.frontier.push(usize::MAX);
            continue;
        }
        std::mem::swap(&mut state.frontier, &mut state.next);
    }
    if state.frontier.is_empty() {
        InnerEnd::Converged
    } else {
        InnerEnd::Exhausted
    }
}

/// Multi-pass bound tightening at a B&B node, seeded differential variant
/// (issue 111): re-examines only rows that can still tighten.
///
/// # Seed and dirty-row contract
/// `seed_cols` are columns whose bounds differ between the parent's
/// *propagated* bounds and this node's (the driver diffs at child
/// creation). Children keep "var_bounds = parent propagation ∩ branch",
/// so rows outside the seed's incidence closure are tight at entry when
/// the parent ended Converged/Stable; after a budget-truncated parent
/// some may stay loose and the worklist merely omits their tightening
/// (sound side only — missing tightening never removes integer-feasible
/// points). Bound changes re-queue member rows within the inner run.
///
/// # Capped semantics
/// One round = one ascending pass over the frontier (a row re-enters iff
/// a member column tightened beyond `ZERO_TOL`). Caps are numerically the
/// same as [`tighten_bounds_at_node`]; end states keep meaning. Bit-level
/// agreement with the full scan is NOT promised (decision 127-#4:
/// rounding is order-dependent); the subset keeps per-inner work ≤ scan.
///
/// # Fallback and stop
/// A seed or frontier above [`WORKLIST_FULLSCAN_ROWS_NUM`] over
/// [`WORKLIST_FULLSCAN_ROWS_DEN`] of all rows switches the node to sticky
/// full passes; a stop (per-row/round `control.check()`) surfaces as
/// [`NodePropStop::Interrupted`], discarding partial bounds (not pruned).
pub(crate) fn tighten_bounds_at_node_worklist(
    rows: &LinearRows,
    b: &[f64],
    constraint_types: &[ConstraintType],
    bounds: &[(f64, f64)],
    seed_cols: &[usize],
    integer_mask: &[bool],
    control: SolveControl<'_>,
) -> Result<Vec<(f64, f64)>, NodePropStop> {
    let m = rows.rows.len() as u64;
    NODE_PROP_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut state = WorklistState {
        frontier: Vec::new(),
        next: Vec::new(),
        changed: Vec::new(),
        pending_watermark: WORKLIST_PENDING_DEDUP_CAP,
        full_mode: false,
    };
    // Seed frontier (deduplicated before the full-scan gate, mirroring the
    // round loop). Degenerate shapes (seed touching a large fraction of
    // all rows) go straight to full mode before doing any worklist work.
    let mut seed_watermark = WORKLIST_PENDING_DEDUP_CAP;
    for &j in seed_cols {
        state.frontier.extend_from_slice(rows.cols.rows_of(j));
        if state.frontier.len() >= seed_watermark {
            worklist_flush_dedup(&mut state.frontier);
            seed_watermark = state.frontier.len() + WORKLIST_PENDING_DEDUP_CAP;
            if worklist_should_fullscan(state.frontier.len() as u64, m) {
                break;
            }
        }
    }
    worklist_flush_dedup(&mut state.frontier);
    if worklist_should_fullscan(state.frontier.len() as u64, m) {
        state.full_mode = true;
        state.frontier.clear();
        state.frontier.push(usize::MAX);
    }
    let mut current = bounds.to_vec();
    let stop = run_fixpoint(MAX_PROPAGATION_PASSES, control, |_| {
        #[cfg(test)]
        test_record_node_tighten_call();
        match worklist_inner(
            rows,
            b,
            constraint_types,
            &mut current,
            &mut state,
            integer_mask,
            control,
        ) {
            InnerEnd::Converged => Ok::<_, NodePropStop>(false),
            InnerEnd::Exhausted => Ok::<_, NodePropStop>(true),
            InnerEnd::Aborted(s) => Err(s),
        }
    });
    match stop {
        Ok(PipelineStop::Interrupted) => Err(NodePropStop::Interrupted),
        Ok(PipelineStop::PassLimit) => {
            NODE_PROP_OUTER_EXHAUSTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(current)
        }
        Ok(_) => Ok(current),
        Err(s) => Err(s),
    }
}

/// Driver-facing node propagation entry: routes to the differential
/// (worklist) path when the child recorded a bound diff seed, and to the
/// untouched full-scan path when the seed is `None` (root node, MIQP-style
/// callers, future #131 wiring).
pub(crate) fn tighten_bounds_at_node_diff(
    rows: &LinearRows,
    b: &[f64],
    constraint_types: &[ConstraintType],
    bounds: &[(f64, f64)],
    seed_cols: Option<&[usize]>,
    integer_mask: &[bool],
    control: SolveControl<'_>,
) -> Result<Vec<(f64, f64)>, NodePropStop> {
    match seed_cols {
        Some(seed) => tighten_bounds_at_node_worklist(
            rows,
            b,
            constraint_types,
            bounds,
            seed,
            integer_mask,
            control,
        ),
        None => tighten_bounds_at_node(rows, b, constraint_types, bounds, integer_mask, control),
    }
}

/// Tighten variable bounds by iterative coefficient propagation (MILP entry).
///
/// Returns `None` when infeasibility is detected. Returns the tightened bounds
/// otherwise.
#[cfg(test)]
fn tighten_integer_bounds(lp: &LpProblem, integer_mask: &[bool]) -> Option<Vec<(f64, f64)>> {
    let rows = LinearRows::build(lp.num_vars, &lp.a, lp.b.len());
    tighten_bounds_linear(
        &rows,
        &lp.b,
        &lp.constraint_types,
        &lp.bounds,
        integer_mask,
        SolveControl::default(),
    )
    .ok()
}

/// First eligible binary variables in integer-column order.
fn binary_var_indices(integer_vars: &[usize], bounds: &[(f64, f64)]) -> Vec<usize> {
    integer_vars
        .iter()
        .copied()
        .filter(|&j| {
            j < bounds.len()
                && (bounds[j].0 - 0.0).abs() < ZERO_TOL
                && (bounds[j].1 - 1.0).abs() < ZERO_TOL
        })
        .take(MAX_PROBE_CANDIDATES)
        .collect()
}

/// A restricted box can create binary implications absent from the parent.
/// Probe only the binaries left after ordinary propagation, using the same rows.
pub(super) fn probe_neighborhood(
    rows: &LinearRows,
    b: &[f64],
    types: &[ConstraintType],
    mut bounds: Vec<(f64, f64)>,
    integer_vars: &[usize],
    mask: &[bool],
    control: SolveControl<'_>,
) -> Result<Vec<(f64, f64)>, NodePropStop> {
    let candidates = binary_var_indices(integer_vars, &bounds);
    if candidates.is_empty() {
        return Ok(bounds);
    }
    let changed =
        probing_pass(
            &mut bounds,
            mask,
            &candidates,
            control,
            |trial| match node_propagation_pass(&rows.rows, types, b, trial, mask, control) {
                NodePass::Tightened(_) => Ok(true),
                NodePass::Infeasible => Ok(false),
                NodePass::Interrupted => Err(NodePropStop::Interrupted),
            },
        )?;
    if changed.is_empty() {
        Ok(bounds)
    } else {
        tighten_bounds_at_node(rows, b, types, &bounds, mask, control)
    }
}

/// One probing pass over `candidates` (binary variable indices).
///
/// For each candidate `j`:
/// - Fix `x_j = 0`, run propagation, record implied bounds.
/// - Fix `x_j = 1`, run propagation, record implied bounds.
/// - Bounds tightened under **both** fixings are applied unconditionally.
/// - If one fixing is infeasible, `x_j` is fixed to the opposite value.
///
/// A failed trial excludes one binary value. A stop excludes neither.
fn probing_pass(
    bounds: &mut [(f64, f64)],
    integer_mask: &[bool],
    candidates: &[usize],
    control: SolveControl<'_>,
    propagate: impl Fn(&mut [(f64, f64)]) -> Result<bool, NodePropStop>,
) -> Result<Vec<usize>, NodePropStop> {
    let mut changed = Vec::new();

    for &j in candidates {
        if control.check().is_err() {
            return Err(NodePropStop::Interrupted);
        }
        let (orig_lb, orig_ub) = bounds[j];
        if (orig_ub - orig_lb).abs() < ZERO_TOL {
            continue; // already fixed
        }

        let bounds0: Option<Vec<(f64, f64)>> = {
            let mut b0 = bounds.to_vec();
            b0[j] = (0.0, 0.0);
            propagate(&mut b0)?.then_some(b0)
        };

        let bounds1: Option<Vec<(f64, f64)>> = {
            let mut b1 = bounds.to_vec();
            b1[j] = (1.0, 1.0);
            propagate(&mut b1)?.then_some(b1)
        };

        match (bounds0, bounds1) {
            (None, None) => return Err(NodePropStop::Infeasible),
            (None, Some(_)) => {
                // x_j = 0 infeasible → fix x_j = 1.
                if (bounds[j].0 - 1.0).abs() > ZERO_TOL || (bounds[j].1 - 1.0).abs() > ZERO_TOL {
                    bounds[j] = (1.0, 1.0);
                    changed.push(j);
                }
                if !propagate(bounds)? {
                    return Err(NodePropStop::Infeasible);
                }
            }
            (Some(_), None) => {
                // x_j = 1 infeasible → fix x_j = 0.
                if (bounds[j].0 - 0.0).abs() > ZERO_TOL || (bounds[j].1 - 0.0).abs() > ZERO_TOL {
                    bounds[j] = (0.0, 0.0);
                    changed.push(j);
                }
                if !propagate(bounds)? {
                    return Err(NodePropStop::Infeasible);
                }
            }
            (Some(b0), Some(b1)) => {
                // Global bound tightening from probing: in any feasible solution x_j is
                // binary, so either x_j=0 (giving b0 bounds) or x_j=1 (giving b1 bounds).
                // Valid global bounds are the envelope of both cases:
                //   new_lb = min(b0.lb, b1.lb)  — weakest implied lb covers both
                //   new_ub = max(b0.ub, b1.ub)  — weakest implied ub covers both
                // These can still tighten when BOTH implied bounds are tighter than current.
                // Skip variable j itself — its bounds in b0 and b1 are forced, not implied.
                let n = bounds.len();
                for k in 0..n {
                    if k == j {
                        continue;
                    }
                    let new_lb = b0[k].0.min(b1[k].0).max(bounds[k].0);
                    let new_ub = b0[k].1.max(b1[k].1).min(bounds[k].1);
                    let (new_lb, new_ub) =
                        canonicalize_tightened_bounds(new_lb, new_ub, integer_mask[k])
                            .ok_or(NodePropStop::Infeasible)?;
                    if (new_lb - bounds[k].0).abs() > ZERO_TOL
                        || (new_ub - bounds[k].1).abs() > ZERO_TOL
                    {
                        bounds[k] = (new_lb, new_ub);
                        changed.push(k);
                    }
                }
            }
        }
    }

    Ok(changed)
}

#[cfg(test)]
pub fn tighten_bounds_with_probing(
    a: &CscMatrix,
    b: &[f64],
    constraint_types: &[ConstraintType],
    bounds: &mut [(f64, f64)],
    integer_vars: &[usize],
    deadline: Option<Instant>,
) -> Option<PresolveSummary> {
    probe_with_control(
        a,
        b,
        constraint_types,
        bounds,
        integer_vars,
        SolveControl {
            deadline,
            cancel: None,
        },
    )
}

/// Tighten bounds via iterative propagation and probing of binary variables.
///
/// 1. Multi-pass propagation to convergence.
/// 2. Probing over binary variables; first round probes all, subsequent rounds
///    probe only variables that changed in the previous round.
/// 3. After each probing pass, re-run propagation to convergence.
/// 4. Terminate when probing produces no changes or [`MAX_PRESOLVE_ROUNDS`] exceeded.
///
/// Returns `None` on infeasibility; otherwise writes the tightened bounds into
/// `bounds` and returns a [`PresolveSummary`].
pub(super) fn probe_with_control(
    a: &CscMatrix,
    b: &[f64],
    constraint_types: &[ConstraintType],
    bounds: &mut [(f64, f64)],
    integer_vars: &[usize],
    control: SolveControl<'_>,
) -> Option<PresolveSummary> {
    let n = bounds.len();
    let m = b.len();
    let rows = build_rows(n, a, m);

    let mut integer_mask = vec![false; n];
    for &j in integer_vars {
        if j < n {
            integer_mask[j] = true;
        }
    }

    let mut summary = PresolveSummary::default();
    let mut bounds_vec = bounds.to_vec();

    // Initial propagation to convergence (only count rounds that tightened something).
    let stop = run_fixpoint(MAX_PRESOLVE_ROUNDS, control, |_| {
        let t = propagation_pass(&rows, constraint_types, b, &mut bounds_vec, &integer_mask)
            .ok_or(())?;
        if t > 0 {
            summary.tightened_by_propagation += t;
            summary.rounds += 1;
        }
        Ok::<_, ()>(t > 0)
    })
    .ok()?;
    if stop == PipelineStop::Interrupted {
        bounds.copy_from_slice(&bounds_vec);
        return Some(summary);
    }

    // Probing loop.
    let mut candidates = binary_var_indices(integer_vars, &bounds_vec);
    run_fixpoint(MAX_PRESOLVE_ROUNDS, control, |_| {
        if candidates.is_empty() {
            return Ok::<_, ()>(false);
        }
        let changed = match probing_pass(
            &mut bounds_vec,
            &integer_mask,
            &candidates,
            control,
            |trial| {
                Ok(propagation_pass(&rows, constraint_types, b, trial, &integer_mask).is_some())
            },
        ) {
            Ok(changed) => changed,
            Err(NodePropStop::Interrupted) => return Ok(false),
            Err(NodePropStop::Infeasible) => return Err(()),
        };
        summary.tightened_by_probing += changed.len();

        if changed.is_empty() {
            return Ok(false);
        }

        // Re-propagate after probing fixes.
        let reprop = run_fixpoint(MAX_PRESOLVE_ROUNDS, control, |_| {
            let t = propagation_pass(&rows, constraint_types, b, &mut bounds_vec, &integer_mask)
                .ok_or(())?;
            if t > 0 {
                summary.tightened_by_propagation += t;
                summary.rounds += 1;
            }
            Ok::<_, ()>(t > 0)
        })?;
        if reprop == PipelineStop::Interrupted {
            return Ok(false);
        }

        // Next round: only re-probe binary vars whose bounds were affected.
        candidates = changed
            .into_iter()
            .filter(|&k| {
                integer_mask[k]
                    && (bounds_vec[k].0 - 0.0).abs() < ZERO_TOL
                    && (bounds_vec[k].1 - 1.0).abs() < ZERO_TOL
            })
            .collect();
        Ok(true)
    })
    .ok()?;

    bounds.copy_from_slice(&bounds_vec);
    Some(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighborhood_probe_cancellation_stops_inside_trial_pass() {
        let flag = test_arm_cancel_after_rows(2);
        let a = CscMatrix::from_triplets(&[0, 1, 2], &[0, 0, 0], &[1.; 3], 3, 1).unwrap();
        let rows = LinearRows::build(1, &a, 3);
        let stopped = probe_neighborhood(
            &rows,
            &[1.; 3],
            &[ConstraintType::Le; 3],
            vec![(0., 1.)],
            &[0],
            &[true],
            SolveControl {
                deadline: None,
                cancel: Some(&flag),
            },
        );
        let examined = test_node_rows_examined();
        test_reset_node_prop_counters();
        assert_eq!(stopped, Err(NodePropStop::Interrupted));
        assert_eq!(examined, 2);
    }

    use crate::problem::{ConstraintType, LpProblem};
    use otspot_num::sparse::CscMatrix;

    fn single_var_lp(a_val: f64, b_val: f64, ct: ConstraintType, domain: (f64, f64)) -> LpProblem {
        let a = CscMatrix::from_triplets(&[0], &[0], &[a_val], 1, 1).unwrap();
        LpProblem::new_general(vec![1.0], a, vec![b_val], vec![ct], vec![domain], None).unwrap()
    }

    /// Floor-rounding fires for integer ub from Le constraint.
    ///
    /// Sentinel: removing `floor()` leaves ub = 3.7 instead of 3.0 → assertion fails.
    #[test]
    fn integer_ub_is_floored_from_le_constraint() {
        let lp = single_var_lp(1.0, 3.7, ConstraintType::Le, (0.0, 10.0));
        let bounds = tighten_integer_bounds(&lp, &[true]).expect("feasible");
        assert!(
            (bounds[0].1 - 3.0).abs() < 1e-9,
            "integer ub from x ≤ 3.7 must be floor(3.7)=3, got {}",
            bounds[0].1
        );
    }

    /// Ceil-rounding fires for integer lb from Ge constraint.
    ///
    /// Sentinel: removing `ceil()` leaves lb = 2.3 instead of 3.0 → assertion fails.
    #[test]
    fn integer_lb_is_ceiled_from_ge_constraint() {
        let lp = single_var_lp(1.0, 2.3, ConstraintType::Ge, (0.0, 10.0));
        let bounds = tighten_integer_bounds(&lp, &[true]).expect("feasible");
        assert!(
            (bounds[0].0 - 3.0).abs() < 1e-9,
            "integer lb from x ≥ 2.3 must be ceil(2.3)=3, got {}",
            bounds[0].0
        );
    }

    /// Infeasibility detected when integer rounding produces an empty domain.
    ///
    /// x ≤ 3.7 ∧ x ≥ 3.5 is LP-feasible but integer rounding makes lb > ub.
    #[test]
    fn infeasibility_detected_by_integer_rounding() {
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, 1.0], 2, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0],
            a,
            vec![3.7, 3.5],
            vec![ConstraintType::Le, ConstraintType::Ge],
            vec![(0.0, 10.0)],
            None,
        )
        .unwrap();
        let result = tighten_integer_bounds(&lp, &[true]);
        assert!(
            result.is_none(),
            "x ≤ 3.7 ∧ x ≥ 3.5 integer → empty domain → None"
        );
    }

    /// Continuous variables are not rounded.
    #[test]
    fn continuous_var_not_rounded() {
        let lp = single_var_lp(1.0, 3.7, ConstraintType::Le, (0.0, 10.0));
        let bounds = tighten_integer_bounds(&lp, &[false]).expect("feasible");
        assert!(
            (bounds[0].1 - 3.7).abs() < 1e-9,
            "continuous var ub must stay 3.7, got {}",
            bounds[0].1
        );
    }

    /// No constraints → bounds unchanged.
    #[test]
    fn no_constraints_unchanged() {
        let a = CscMatrix::new(0, 2);
        let lp =
            LpProblem::new_general(vec![1.0, 1.0], a, vec![], vec![], vec![(0.0, 5.0); 2], None)
                .unwrap();
        let bounds = tighten_integer_bounds(&lp, &[true, true]).expect("feasible");
        assert_eq!(bounds, vec![(0.0, 5.0), (0.0, 5.0)]);
    }

    /// Two-variable instance: coefficient propagation tightens both vars.
    #[test]
    fn two_var_le_tightens_both_ubs() {
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![5.0],
            vec![ConstraintType::Le],
            vec![(0.0, 10.0), (0.0, 10.0)],
            None,
        )
        .unwrap();
        let bounds = tighten_integer_bounds(&lp, &[true, true]).expect("feasible");
        assert!(
            (bounds[0].1 - 5.0).abs() < 1e-9,
            "x ub must be 5, got {}",
            bounds[0].1
        );
        assert!(
            (bounds[1].1 - 5.0).abs() < 1e-9,
            "y ub must be 5, got {}",
            bounds[1].1
        );
    }

    /// Eq constraint tightens both lb and ub.
    #[test]
    fn eq_constraint_fixes_integer_var() {
        let lp = single_var_lp(1.0, 4.0, ConstraintType::Eq, (0.0, 10.0));
        let bounds = tighten_integer_bounds(&lp, &[true]).expect("feasible");
        assert!((bounds[0].0 - 4.0).abs() < 1e-9, "lb={}", bounds[0].0);
        assert!((bounds[0].1 - 4.0).abs() < 1e-9, "ub={}", bounds[0].1);
    }

    /// Negative coefficient: x ≥ 2.3 expressed as -x ≤ -2.3. Integer lb → ceil(2.3)=3.
    #[test]
    fn negative_coeff_le_tightens_lb() {
        let lp = single_var_lp(-1.0, -2.3, ConstraintType::Le, (0.0, 10.0));
        let bounds = tighten_integer_bounds(&lp, &[true]).expect("feasible");
        assert!(
            (bounds[0].0 - 3.0).abs() < 1e-9,
            "integer lb from -x ≤ -2.3 must be ceil(2.3)=3, got {}",
            bounds[0].0
        );
    }

    /// Tolerance-aware rounding retains integer values within float-arithmetic drift.
    #[test]
    fn tolerance_aware_floor_retains_boundary_integer() {
        let lp = single_var_lp(0.1, 0.3, ConstraintType::Le, (0.0, 5.0));
        let bounds =
            tighten_integer_bounds(&lp, &[true]).expect("feasible: x=3 satisfies 0.1*3=0.3");
        assert!(
            (bounds[0].1 - 3.0).abs() < 1e-9,
            "integer ub from 0.1*x<=0.3 must be 3 (not 2 from raw floor), got {}",
            bounds[0].1
        );
    }

    /// Finite lower bound propagates implied ub even when one variable has an
    /// infinite upper bound.
    #[test]
    fn finite_lower_bound_propagates_with_infinite_upper_bound() {
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![5.0],
            vec![ConstraintType::Le],
            vec![(0.0, 10.0), (0.0, f64::INFINITY)],
            None,
        )
        .unwrap();
        let bounds = tighten_integer_bounds(&lp, &[true, false]).expect("feasible");
        assert!((bounds[0].1 - 5.0).abs() < 1e-9, "x ub: {}", bounds[0].1);
        assert!((bounds[1].1 - 5.0).abs() < 1e-9, "y ub: {}", bounds[1].1);
    }

    /// Eq row with non-integer rhs: lb and ub cross after rounding → infeasible.
    #[test]
    fn eq_non_integer_rhs_integer_var_crossed_bounds_is_infeasible() {
        let lp = single_var_lp(1.0, 3.5, ConstraintType::Eq, (0.0, 10.0));
        let result = tighten_integer_bounds(&lp, &[true]);
        assert!(
            result.is_none(),
            "x=3.5 integer → floor(3.5)=3 < ceil(3.5)=4 → infeasible"
        );
    }

    /// Infinite upper bound of a variable blocks Ge-direction propagation.
    #[test]
    fn infinite_upper_skips_ge_propagation() {
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![3.0],
            vec![ConstraintType::Ge],
            vec![(0.0, 10.0), (0.0, f64::INFINITY)],
            None,
        )
        .unwrap();
        let bounds = tighten_integer_bounds(&lp, &[true, false]).expect("feasible");
        assert_eq!(
            bounds[0].0, 0.0,
            "x lb must stay 0 (Ge propagation skipped, y_ub=∞)"
        );
    }

    // ── tighten_bounds_at_node tests ──────────────────────────────────────────

    /// Infeasibility at a B&B node returns Err(()).
    ///
    /// x+y<=2.9, x+y>=2.1 with node bounds x∈[1,1], y∈[1,2] integer.
    /// Pass 1, row 0 (Le): y_ub → floor(2.9-1)=1. row 1 (Ge): x_lb → ceil(2.1-1)=2 > x_ub=1.
    ///
    /// Sentinel: replacing `Err(())` return with Ok(current) silently accepts the
    /// contradiction and skips LP pruning → assertion fails.
    #[test]
    fn at_node_infeasible_returns_err() {
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], 2, 2)
            .unwrap();
        let b = vec![2.9, 2.1];
        let ct = vec![ConstraintType::Le, ConstraintType::Ge];
        let mask = vec![true, true];
        let result = tighten_bounds_at_node(
            &LinearRows::build(2, &a, 2),
            &b,
            &ct,
            &[(1.0, 1.0), (1.0, 2.0)],
            &mask,
            SolveControl::default(),
        );
        assert!(
            result.is_err(),
            "x∈[1,1], y∈[1,2]: row 0 tightens y_ub to 1, row 1 forces x_lb=2>ub=1 → Err"
        );
    }

    /// Feasible node: bounds tighten and Ok is returned.
    ///
    /// x+y≤3.5 with x∈[2,5], y∈[0,5] integer.
    /// Pass 1: x_ub→floor(3.5-0)=3, y_ub→floor(3.5-2)=1.
    ///
    /// Sentinel: no-op (return Ok(bounds.to_vec()) directly) gives y_ub=5 ≠ 1 → fails.
    #[test]
    fn at_node_feasible_tightens_bounds() {
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let b = vec![3.5];
        let ct = vec![ConstraintType::Le];
        let mask = vec![true, true];
        let bounds = tighten_bounds_at_node(
            &LinearRows::build(2, &a, 1),
            &b,
            &ct,
            &[(2.0, 5.0), (0.0, 5.0)],
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        assert!(
            (bounds[0].1 - 3.0).abs() < 1e-9,
            "x_ub must be 3 (floor(3.5-0)=3), got {}",
            bounds[0].1
        );
        assert!(
            (bounds[1].1 - 1.0).abs() < 1e-9,
            "y_ub must be 1 (floor(3.5-2)=1), got {}",
            bounds[1].1
        );
    }

    // -----------------------------------------------------------------------
    // Multi-pass tests
    // -----------------------------------------------------------------------

    /// Multi-pass tightens a var that depends on an update from a later row.
    ///
    /// x0, x1 ∈ {0,1} integer.
    /// Row 0 (processed first):  x0 - x1 ≤ 0.3
    /// Row 1 (processed second): x1       ≤ 0
    ///
    /// Pass 1: row0 uses x1_ub=1 → implied_ub(x0) = 0.3+1=1.3 → 1 (no change).
    ///         row1 tightens x1_ub → 0.
    /// Pass 2: row0 uses x1_ub=0 → implied_ub(x0) = 0.3+0=0.3 → floor(0.3)=0. Tightened.
    #[test]
    fn multi_pass_tightens_chain_that_single_pass_misses() {
        let a = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1.0, -1.0, 1.0], 2, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![0.3, 0.0],
            vec![ConstraintType::Le, ConstraintType::Le],
            vec![(0.0, 1.0), (0.0, 1.0)],
            None,
        )
        .unwrap();
        let bounds = tighten_integer_bounds(&lp, &[true, true]).expect("feasible");
        assert!(
            (bounds[0].1 - 0.0).abs() < 1e-9,
            "multi-pass must tighten x0 ub to 0, got {}",
            bounds[0].1
        );
        assert!(
            (bounds[1].1 - 0.0).abs() < 1e-9,
            "x1 ub must be 0, got {}",
            bounds[1].1
        );
    }

    /// No-change case: returns Ok with unchanged bounds and terminates early.
    ///
    /// x≤5 with x∈[0,3] integer — no propagation possible.
    ///
    /// Sentinel: infinite loop (no early termination) would time out.
    #[test]
    fn at_node_no_change_returns_same_bounds() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let b = vec![5.0];
        let ct = vec![ConstraintType::Le];
        let mask = vec![true];
        let bounds = tighten_bounds_at_node(
            &LinearRows::build(1, &a, 1),
            &b,
            &ct,
            &[(0.0, 3.0)],
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        assert_eq!(
            bounds,
            vec![(0.0, 3.0)],
            "no tightening possible → unchanged"
        );
    }

    /// Multi-pass: second pass tightens beyond what one pass achieves.
    ///
    /// Constraints: x+y≤3.5 (row 0), z+y≥2.5 (row 1); node x∈[2,5], y∈[0,5], z∈[0,5] integer.
    /// Pass 1, row 0: y_ub→floor(3.5-2)=1.
    /// Pass 1, row 1: y_ub=1 (updated), z_lb→ceil(2.5-1)=2.
    /// Pass 2: no further change → fixed-point.
    #[test]
    fn at_node_multi_pass_tightens_cascade() {
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 2, 1], &[1.0, 1.0, 1.0, 1.0], 2, 3)
            .unwrap();
        let b = vec![3.5, 2.5];
        let ct = vec![ConstraintType::Le, ConstraintType::Ge];
        let mask = vec![true, true, true];
        let start = vec![(2.0, 5.0), (0.0, 5.0), (0.0, 5.0)];
        let bounds = tighten_bounds_at_node(
            &LinearRows::build(3, &a, 2),
            &b,
            &ct,
            &start,
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        assert!(
            (bounds[1].1 - 1.0).abs() < 1e-9,
            "y_ub must be 1 (Le row tightens with x_lb=2), got {}",
            bounds[1].1
        );
        assert!(
            (bounds[2].0 - 2.0).abs() < 1e-9,
            "z_lb must be 2 (Ge row with updated y_ub=1), got {}",
            bounds[2].0
        );
    }

    /// Multi-pass terminates without hanging.
    #[test]
    fn multi_pass_terminates() {
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], 2, 2)
            .unwrap();
        let lp = LpProblem::new_general(
            vec![1.0, 1.0],
            a,
            vec![5.0, 0.0],
            vec![ConstraintType::Le, ConstraintType::Ge],
            vec![(0.0, 10.0), (0.0, 10.0)],
            None,
        )
        .unwrap();
        let bounds = tighten_integer_bounds(&lp, &[true, true]).expect("feasible");
        assert!(bounds[0].1 <= 5.0 + 1e-9);
        assert!(bounds[1].1 <= 5.0 + 1e-9);
    }

    // -----------------------------------------------------------------------
    // Probing tests
    // -----------------------------------------------------------------------

    /// Probing detects infeasibility when both fixings are infeasible.
    ///
    /// x0, x1 ∈ {0,1}. Constraint: x0 + x1 ≥ 2.5.
    /// Max sum = 2 < 2.5; both fixings lead to infeasible propagation.
    #[test]
    fn probing_detects_infeasibility_both_fixings() {
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let mut bounds = vec![(0.0_f64, 1.0_f64), (0.0, 1.0)];
        let result = tighten_bounds_with_probing(
            &a,
            &[2.5],
            &[ConstraintType::Ge],
            &mut bounds,
            &[0, 1],
            None,
        );
        assert!(result.is_none(), "both fixings infeasible → None");
    }

    /// Fixing one binary value is infeasible → the variable is fixed to the other.
    ///
    /// x0, x1 ∈ {0,1}. Constraint: x0 + x1 ≥ 1.5.
    /// For x0: fixing x0=0 requires x1 ≥ 1.5 → ceil=2 > x1_ub=1 → infeasible.
    /// Hence x0=1.
    #[test]
    fn probing_fixes_var_when_zero_fixing_is_infeasible() {
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let mut bounds = vec![(0.0_f64, 1.0_f64), (0.0, 1.0)];
        tighten_bounds_with_probing(
            &a,
            &[1.5],
            &[ConstraintType::Ge],
            &mut bounds,
            &[0, 1],
            None,
        )
        .expect("feasible");
        assert!(
            (bounds[0].0 - 1.0).abs() < 1e-9 && (bounds[0].1 - 1.0).abs() < 1e-9,
            "x0 must be fixed to 1, got [{},{}]",
            bounds[0].0,
            bounds[0].1
        );
    }

    /// x0 ∈ {0,1}. Constraint: x0 ≤ 0.5 → propagation forces x0=0.
    #[test]
    fn probing_fixes_var_when_one_fixing_is_infeasible() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let mut bounds = vec![(0.0_f64, 1.0_f64)];
        tighten_bounds_with_probing(&a, &[0.5], &[ConstraintType::Le], &mut bounds, &[0], None)
            .expect("feasible");
        assert!(
            (bounds[0].0 - 0.0).abs() < 1e-9 && (bounds[0].1 - 0.0).abs() < 1e-9,
            "x0 must be fixed to 0, got [{},{}]",
            bounds[0].0,
            bounds[0].1
        );
    }

    /// Probing tightens a second variable via the envelope of implied bounds.
    ///
    /// x0 ∈ {0,1}, x1 ∈ [0,10] integer.
    /// Constraint: x0 + x1 ≤ 2.5.
    /// x0=0 implies x1 ≤ 2.5 → floor(2.5)=2.
    /// x0=1 implies x1 ≤ 1.5 → floor(1.5)=1.
    /// Envelope: new_ub = max(2, 1) = 2.
    #[test]
    fn probing_tightens_integer_var_via_envelope() {
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let mut bounds = vec![(0.0_f64, 1.0_f64), (0.0, 10.0)];
        let summary = tighten_bounds_with_probing(
            &a,
            &[2.5],
            &[ConstraintType::Le],
            &mut bounds,
            &[0, 1],
            None,
        )
        .expect("feasible");
        assert!(
            bounds[1].1 <= 2.0 + 1e-9,
            "probing must tighten x1 ub to 2 via envelope, got {}",
            bounds[1].1
        );
        assert!(summary.tightened_by_probing > 0 || summary.tightened_by_propagation > 0);
    }

    /// Sentinel for the `run_fixpoint`-unified initial propagation loop
    /// (Loop C in the fixpoint-unification refactor): exact round count for a
    /// hand-derived 2-round convergence chain, with no integer vars so the
    /// probing loop (D/E) stays inert and cannot contribute extra rounds.
    ///
    /// Row 0: x0 - x1 ≤ 0.3 (visited first each round).
    /// Row 1: x1 ≤ 0 (visited second each round).
    /// Round 1: row 0 uses initial ub(x1)=1 → implied ub(x0)=1.3 (from 10).
    ///          row 1 tightens ub(x1) 1 → 0.  (2 vars tightened, round counted)
    /// Round 2: row 0 uses updated ub(x1)=0 → implied ub(x0)=0.3 (from 1.3).
    ///          row 1: no change.             (1 var tightened, round counted)
    /// Round 3: no change anywhere → stop without counting a 3rd round.
    ///
    /// Sentinel: `summary.rounds` is only incremented when a round actually
    /// tightened something (`if t > 0`). Removing that guard (incrementing
    /// unconditionally on every closure invocation) leaves the final bounds
    /// unchanged but inflates `summary.rounds` to 3 (the no-op Round 3 above
    /// gets counted too), failing this assertion — verified manually by
    /// removing the guard and observing the count change from 2 to 3.
    #[test]
    fn propagation_round_count_matches_hand_derivation() {
        let a = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1.0, -1.0, 1.0], 2, 2).unwrap();
        let mut bounds = vec![(0.0_f64, 10.0_f64), (0.0, 1.0)];
        let summary = tighten_bounds_with_probing(
            &a,
            &[0.3, 0.0],
            &[ConstraintType::Le, ConstraintType::Le],
            &mut bounds,
            &[],
            None,
        )
        .expect("feasible");
        assert_eq!(
            summary.rounds, 2,
            "hand-derivation requires exactly 2 propagation rounds, got {}",
            summary.rounds
        );
        assert!(
            (bounds[0].1 - 0.3).abs() < 1e-9,
            "x0 ub must converge to 0.3, got {}",
            bounds[0].1
        );
        assert!(
            (bounds[1].1 - 0.0).abs() < 1e-9,
            "x1 ub must converge to 0.0, got {}",
            bounds[1].1
        );
    }

    #[test]
    fn probing_near_empty_integer_bounds_snap_to_integer_point() {
        let snapped = canonicalize_tightened_bounds(29.0 + ZERO_TOL * 0.5, 29.0, true)
            .expect("near-empty integer interval should preserve the integer point");
        assert_eq!(snapped, (29.0, 29.0));
    }

    #[test]
    fn probing_near_empty_integer_bounds_without_integer_point_is_infeasible() {
        assert!(canonicalize_tightened_bounds(29.25, 29.25 - ZERO_TOL * 0.5, true).is_none());
    }

    /// PresolveSummary is returned on a trivial no-constraint instance.
    #[test]
    fn probing_returns_summary_on_trivial_instance() {
        let a = CscMatrix::new(0, 1);
        let mut bounds = vec![(0.0_f64, 1.0_f64)];
        let summary =
            tighten_bounds_with_probing(&a, &[], &[], &mut bounds, &[0], None).expect("feasible");
        assert_eq!(summary.rounds, 0, "no constraints → 0 rounds");
    }

    /// No integer variables: probing has no candidates; propagation still runs.
    #[test]
    fn probing_no_integer_vars_propagation_still_runs() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let mut bounds = vec![(0.0_f64, 5.0_f64)];
        tighten_bounds_with_probing(&a, &[3.0], &[ConstraintType::Le], &mut bounds, &[], None)
            .expect("feasible");
        assert!(
            (bounds[0].1 - 3.0).abs() < 1e-9,
            "propagation must tighten ub to 3.0 even with no integer vars, got {}",
            bounds[0].1
        );
    }

    /// Non-binary integer vars are not probed.
    #[test]
    fn probing_skips_non_binary_integer_vars() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[1.0], 1, 1).unwrap();
        let mut bounds = vec![(0.0_f64, 2.0_f64)];
        let summary =
            tighten_bounds_with_probing(&a, &[5.0], &[ConstraintType::Le], &mut bounds, &[0], None)
                .expect("feasible");
        assert_eq!(
            summary.tightened_by_probing, 0,
            "no probing for non-binary var (ub=2)"
        );
    }

    /// `build_rows` must visit every stored CSC entry exactly once and bucket
    /// it into its row (issue 121 work-counter anchor + behavior guard).
    ///
    /// Counter deltas are asserted as monotone lower bounds (calls ≥ 4,
    /// scanned ≥ 4·nnz), not exact equals: other test threads in this shared
    /// lib-test binary may also call `build_rows` concurrently, so exact
    /// attribution is only claimed on the single-process integration path
    /// (`otspot-core/tests/mip_work_counters.rs`). A zeroed scan counter or
    /// removed calls counter violates even the lower bounds → this fails.
    #[test]
    fn build_rows_visits_all_csc_entries_and_counts_them() {
        // 3x2 matrix, 6 stored entries (hand-computed oracle: nnz = 6).
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 0, 1, 0, 1],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            3,
            2,
        )
        .unwrap();
        assert_eq!(a.nnz(), 6);
        let before = mip_presolve_work_snapshot();
        let rows = build_rows(2, &a, 3);
        // Row contents must survive the counter instrumentation unchanged
        // (build_rows scans columns ascending → entries arrive per column).
        assert_eq!(rows[0], vec![(0, 1.0), (1, 2.0)]);
        assert_eq!(rows[1], vec![(0, 3.0), (1, 4.0)]);
        assert_eq!(rows[2], vec![(0, 5.0), (1, 6.0)]);
        for _ in 0..3 {
            build_rows(2, &a, 3);
        }
        let after = mip_presolve_work_snapshot();
        assert!(
            after.build_rows_calls - before.build_rows_calls >= 4,
            "4 build_rows calls must bump the calls counter"
        );
        assert!(
            after.build_rows_scanned_nnz - before.build_rows_scanned_nnz >= 4 * 6,
            "each call scans all 6 stored entries"
        );
    }

    // -----------------------------------------------------------------------
    // #130 sentinels: solve-shared row lists, Stable skip, stop control
    //
    // These drive `#[cfg(test)]` injection hooks defined above in this file,
    // so they carry no `/// sentinel:` marker (the markerless convention of
    // the `partial_worker_spawn_failure` precedent): CI's overlay-based
    // red/green check cannot compile a test file whose hooks live in the
    // production module. RED/GREEN was instead proven by surgical revert of
    // each production hunk in both directions; see the commit message.
    // -----------------------------------------------------------------------

    /// The row-list build site is the driver's per-solve setup, not the
    /// per-node propagation: five node propagations on one problem must
    /// reuse the single `LinearRows` build (work counter, not allocation
    /// guesses).
    ///
    /// Revert sentinel: with the pre-#130 shape (each `tighten_bounds_at_node`
    /// calling `build_rows` internally) the counter reaches 5 (1 explicit +
    /// 4 internal) and the assertion fails.
    #[test]
    fn row_lists_built_once_per_solve_not_per_node() {
        test_reset_node_prop_counters();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[1.0, 1.0], 1, 2).unwrap();
        let b = vec![3.5];
        let ct = vec![ConstraintType::Le];
        let mask = vec![true, true];
        let rows = LinearRows::build(2, &a, 1);
        assert_eq!(test_row_list_builds(), 1, "explicit solve-level build");
        for k in 0..4u32 {
            let x_lb = k as f64;
            let out = tighten_bounds_at_node(
                &rows,
                &b,
                &ct,
                &[(x_lb, 5.0), (0.0, 10.0)],
                &mask,
                SolveControl::default(),
            )
            .expect("feasible");
            // Node-specific input bounds must flow into the propagated result
            // (each call does real work on the shared rows): Le row with
            // lb(x)=x_lb implies y_ub = floor(3.5 - x_lb); x_ub = floor(3.5).
            assert!(
                (out[1].1 - (3.5 - x_lb).floor()).abs() < 1e-9,
                "y_ub from x_lb={x_lb}: got {}",
                out[1].1
            );
            assert!((out[0].1 - 3.0).abs() < 1e-9, "x_ub: got {}", out[0].1);
        }
        assert_eq!(
            test_row_list_builds(),
            1,
            "4 node propagations must reuse the single solve-level build"
        );
    }

    /// Hand-derived cascade (x+y≤3.5 Le, z+y≥2.5 Ge; node x∈[2,5], y∈[0,5],
    /// z∈[0,5] integer): inner round 1 tightens x_ub→3, y_ub→1, z_lb→2;
    /// inner round 2 confirms zero change → `Stable`. The inner Stable pass
    /// IS the changed=false verification, so the outer loop must stop after
    /// exactly one call touching exactly 2×2 rows — no confirmation rescan.
    ///
    /// Revert sentinel: the pre-#130 outer loop compared `updated != current`
    /// and re-invoked the whole inner fixpoint, giving 2 calls / 6 rows.
    #[test]
    fn at_node_inner_stable_skips_redundant_confirmation_round() {
        test_reset_node_prop_counters();
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 2, 1], &[1.0, 1.0, 1.0, 1.0], 2, 3)
            .unwrap();
        let b = vec![3.5, 2.5];
        let ct = vec![ConstraintType::Le, ConstraintType::Ge];
        let mask = vec![true, true, true];
        let rows = LinearRows::build(3, &a, 2);
        let out = tighten_bounds_at_node(
            &rows,
            &b,
            &ct,
            &[(2.0, 5.0), (0.0, 5.0), (0.0, 5.0)],
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        assert!((out[0].1 - 3.0).abs() < 1e-9 && (out[1].1 - 1.0).abs() < 1e-9);
        assert_eq!(
            test_node_tighten_calls(),
            1,
            "inner Stable must skip the outer confirmation round (pre-#130: 2)"
        );
        assert_eq!(
            test_node_rows_examined(),
            4,
            "2 rounds × 2 rows, no third round (pre-#130: 6)"
        );
    }

    /// PassLimit continuation semantics (must survive the Stable-skip
    /// change): 12-var reverse chain `x_i ≤ x_{i+1}` (i=0..10) plus `x_11 ≤ 0`,
    /// all x∈[0,100] integer, rows visited 0..11 each round — exactly one
    /// variable tightens per round, so full convergence needs 12 rounds:
    /// the inner budget (10) is exhausted mid-chain (PassLimit) and the outer
    /// loop must continue (rounds 11-13 land in the second inner run).
    /// Result must be the same fixed point as unbounded iteration.
    #[test]
    fn at_node_exhausted_round_budget_continues_outer_rounds() {
        test_reset_node_prop_counters();
        const N: usize = 12;
        let mut rows_i = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..N - 1 {
            rows_i.extend([i, i]);
            cols.extend([i, i + 1]);
            vals.extend([1.0, -1.0]);
        }
        rows_i.push(N - 1);
        cols.push(N - 1);
        vals.push(1.0);
        let a = CscMatrix::from_triplets(&rows_i, &cols, &vals, N, N).unwrap();
        let b = vec![0.0; N];
        let ct = vec![ConstraintType::Le; N];
        let mask = vec![true; N];
        let rows = LinearRows::build(N, &a, N);
        let out = tighten_bounds_at_node(
            &rows,
            &b,
            &ct,
            &[(0.0, 100.0); N],
            &mask,
            SolveControl::default(),
        )
        .expect("chain stays feasible (all-zero point)");
        assert!(
            out[0].1.abs() < 1e-9,
            "chain must converge to x0_ub=0 across the outer continuation \
             (inner budget alone stops at x2; a dropped continuation leaves x0_ub=100)"
        );
        assert_eq!(
            test_node_tighten_calls(),
            2,
            "inner #1 must hit the round budget, inner #2 converge (PassLimit semantics)"
        );
    }

    /// Deterministic mid-row-pass stop (work-count sentinel, no wall-clock
    /// assertion): with 3 armed, the flag flips on the production
    /// `control.check()` path while examining the 3rd row (round 2, row 1 of
    /// the cascade fixture — round 1 examined rows 1-2) and the pass must
    /// return `Interrupted` with exactly 3 rows examined: a one-row leak,
    /// never the full pass (#101 granularity) and never an infeasible/prune
    /// verdict.
    ///
    /// Revert sentinel: with the pre-#130 `SolveControl::default()` the flag
    /// is never observed: the call returns Ok and the search would keep
    /// grinding past an external stop request.
    #[test]
    fn at_node_cancel_mid_row_pass_interrupts_at_work_bound() {
        let flag = test_arm_cancel_after_rows(3);
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 2, 1], &[1.0, 1.0, 1.0, 1.0], 2, 3)
            .unwrap();
        let b = vec![3.5, 2.5];
        let ct = vec![ConstraintType::Le, ConstraintType::Ge];
        let mask = vec![true, true, true];
        let rows = LinearRows::build(3, &a, 2);
        let control = SolveControl {
            deadline: None,
            cancel: Some(&flag),
        };
        let result = tighten_bounds_at_node(
            &rows,
            &b,
            &ct,
            &[(2.0, 5.0), (0.0, 5.0), (0.0, 5.0)],
            &mask,
            control,
        );
        assert_eq!(
            result.err(),
            Some(NodePropStop::Interrupted),
            "an armed cancel must surface as Interrupted, not Ok and not Infeasible"
        );
        assert_eq!(
            test_node_rows_examined(),
            3,
            "post-stop leak must be one row, not the rest of the pass"
        );
    }

    /// A deadline stamped at call time (already expired when `check()` reads
    /// the monotonic clock) must stop propagation before any row work: the
    /// wiring exists even when the stop was set *before* the node was popped.
    ///
    /// Revert sentinel: pre-#130 `SolveControl::default()` ignores the
    /// deadline → Ok(bounds) with 4 rows examined → both assertions fail.
    #[test]
    fn at_node_expired_deadline_stops_before_any_row() {
        test_reset_node_prop_counters();
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 2, 1], &[1.0, 1.0, 1.0, 1.0], 2, 3)
            .unwrap();
        let b = vec![3.5, 2.5];
        let ct = vec![ConstraintType::Le, ConstraintType::Ge];
        let mask = vec![true, true, true];
        let rows = LinearRows::build(3, &a, 2);
        let control = SolveControl {
            deadline: Some(test_past_deadline()),
            cancel: None,
        };
        let result = tighten_bounds_at_node(
            &rows,
            &b,
            &ct,
            &[(2.0, 5.0), (0.0, 5.0), (0.0, 5.0)],
            &mask,
            control,
        );
        assert_eq!(
            result.err(),
            Some(NodePropStop::Interrupted),
            "a fired deadline must interrupt node propagation"
        );
        assert_eq!(
            test_node_rows_examined(),
            0,
            "the fixpoint round-boundary check runs before the first row"
        );
    }

    /// The two `Err` variants must not collapse: a proven contradiction
    /// (x∈[1,1], y∈[1,2], x+y≤2.9 ∧ x+y≥2.1) stays `Infeasible` even though
    /// `Interrupted` shares the same Result channel — mislabeling it would
    /// silently turn a prune into a search stop (or vice versa).
    #[test]
    fn at_node_infeasibility_is_not_reported_as_interrupted() {
        test_reset_node_prop_counters();
        let a = CscMatrix::from_triplets(&[0, 0, 1, 1], &[0, 1, 0, 1], &[1.0, 1.0, 1.0, 1.0], 2, 2)
            .unwrap();
        let b = vec![2.9, 2.1];
        let ct = vec![ConstraintType::Le, ConstraintType::Ge];
        let mask = vec![true, true];
        let rows = LinearRows::build(2, &a, 2);
        let result = tighten_bounds_at_node(
            &rows,
            &b,
            &ct,
            &[(1.0, 1.0), (1.0, 2.0)],
            &mask,
            SolveControl::default(),
        );
        assert_eq!(
            result.err(),
            Some(NodePropStop::Infeasible),
            "rounding contradiction must keep the prune-shaped verdict"
        );
    }

    // -----------------------------------------------------------------------
    // issue 111 sentinels: differential (worklist) node propagation
    // -----------------------------------------------------------------------

    /// Two-block fixture: block A (rows/cols 0..16) and block B (rows/cols
    /// 16..32) are disconnected; each block is `xa ≤ 0.6`, `xb − xa ≤ 0`,
    /// `xb + xc ≥ 1` over integer [0,1] boxes plus thirteen filler rows
    /// `x ≤ 5` on dedicated columns that no tightening can touch. The
    /// cascade inside a seeded block forces (0,0),(0,0),(1,1). 32 rows total
    /// keep every frontier (at most the 3 cascade rows, 3·8 = 24 ≤ 32) below
    /// the full-scan fallback gate so the worklist path is exercised.
    /// Hand-computed oracle: seeded block ends at (0,0)/(0,0)/(1,1)/rest (0,1).
    fn twin_blocks_rows() -> (LinearRows, Vec<f64>, Vec<ConstraintType>, Vec<bool>) {
        let mut r = Vec::new();
        let mut c = Vec::new();
        let mut v = Vec::new();
        for base in [0usize, 16usize] {
            // xa ≤ 0.6
            r.push(base);
            c.push(base);
            v.push(1.0);
            // xb − xa ≤ 0
            r.extend([base + 1, base + 1]);
            c.extend([base + 1, base]);
            v.extend([1.0, -1.0]);
            // xb + xc ≥ 1
            r.extend([base + 2, base + 2]);
            c.extend([base + 1, base + 2]);
            v.extend([1.0, 1.0]);
            // thirteen filler rows x_j ≤ 5 on dedicated columns (never
            // tighten within the [0,1] box, never share a column with A/B)
            for k in 3..16usize {
                r.push(base + k);
                c.push(base + k);
                v.push(1.0);
            }
        }
        let a = CscMatrix::from_triplets(&r, &c, &v, 32, 32).unwrap();
        let mut b = vec![5.0; 32];
        b[0] = 0.6;
        b[16] = 0.6;
        b[1] = 0.0;
        b[17] = 0.0;
        b[2] = 1.0;
        b[18] = 1.0;
        let mut ct = vec![ConstraintType::Le; 32];
        ct[2] = ConstraintType::Ge;
        ct[18] = ConstraintType::Ge;
        (LinearRows::build(32, &a, 32), b, ct, vec![true; 32])
    }

    /// Core issue-111 contract: a seed confined to block A makes the worklist
    /// examine ONLY block A's rows, while the untouched full-scan pass walks
    /// every row of both blocks — and the cascade inside A still reaches the
    /// hand-computed fixpoint (0,0),(0,0),(1,1).
    ///
    /// The seeded block B staying at its raw input bounds is correct, not a
    /// miss: on the search path a child's untouched rows are tight w.r.t. the
    /// parent's propagated box (the invariant `tighten_bounds_at_node_worklist`
    /// documents), and re-tightening them here would be the wasted work this
    /// issue removes.
    ///
    /// Sentinel (measured, see PR #111 notes): routing `Some(seed)` back to
    /// the full-scan `tighten_bounds_at_node` makes `wl_examined == full` and
    /// the block-B equality fail → this test fails on revert.
    #[test]
    fn worklist_examines_only_seed_reachable_rows() {
        let (rows, b, ct, mask) = twin_blocks_rows();
        let box_bounds = [(0.0, 1.0); 32];

        test_reset_node_prop_counters();
        let full =
            tighten_bounds_at_node(&rows, &b, &ct, &box_bounds, &mask, SolveControl::default())
                .expect("feasible");
        let full_examined = test_node_rows_examined();

        test_reset_node_prop_counters();
        let wl = tighten_bounds_at_node_diff(
            &rows,
            &b,
            &ct,
            &box_bounds,
            Some(&[0usize]),
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        let wl_examined = test_node_rows_examined();

        // Hand-computed work oracle: worklist rounds examine {r0,r1},
        // {r0,r1,r2}, {r2} = 6 rows; the full scan walks all 32 rows in two
        // passes = 64 examinations before Stable.
        assert_eq!(
            wl_examined, 6,
            "seeded cascade must examine exactly the hand-counted 6 rows"
        );
        assert_eq!(
            full_examined, 64,
            "full-scan closure must examine exactly the hand-counted 64 rows"
        );
        assert!(
            wl_examined < full_examined,
            "differential propagation on a 1-block seed ({wl_examined} rows) must \
             examine strictly fewer rows than a full-scan pass over both blocks \
             ({full_examined})"
        );
        // Block A: hand-computed cascade fixpoint.
        assert_eq!((&wl[0..3]), &[(0.0, 0.0), (0.0, 0.0), (1.0, 1.0)][..]);
        // Block A result matches the full-scan closure exactly.
        assert_eq!((&wl[0..3]), &full[0..3]);
        // Everything outside the seed's incidence closure (block B,
        // fillers): never examined, never touched.
        assert!(
            wl[3..32].iter().all(|&(l, u)| l == 0.0 && u == 1.0),
            "unseeded columns must keep their raw input bounds, got {:?}",
            &wl[3..32]
        );
    }

    /// Transitive cascade through re-queued rows: `x0 ≤ 0.6` plus a 20-link
    /// chain `x_i − x_{i-1} ≤ 0` over integer [0,1] boxes, seeded at `x0`
    /// alone. The hand-computed closure forces every ub to 0 (21 zeros); a
    /// missing re-queue strands the chain after its first link, and the
    /// per-inner round cap (`MAX_PRESOLVE_ROUNDS`) is smaller than the chain,
    /// so the state must also survive the Exhausted → next-inner handoff.
    /// The worklist still examines strictly fewer rows than two full passes.
    #[test]
    fn worklist_chain_cascade_matches_full_scan_closure() {
        // rows 0: x0 ≤ 0.6; rows 1..=20: x_i − x_{i-1} ≤ 0; rows 24..30:
        // six filler rows on columns 21..27 (dedicated, untightenable,
        // m inflation for the gate and to keep fillers off the cascade cols).
        let mut r = vec![0];
        let mut c = vec![0];
        let mut v = vec![1.0];
        for i in 1..=20usize {
            r.extend([i, i]);
            c.extend([i, i - 1]);
            v.extend([1.0, -1.0]);
        }
        for k in 0..6usize {
            r.push(24 + k);
            c.push(21 + k);
            v.push(1.0);
        }
        let a = CscMatrix::from_triplets(&r, &c, &v, 30, 27).unwrap();
        let mut b = vec![0.0; 30];
        b[0] = 0.6;
        b[24..].fill(5.0);
        let ct = vec![ConstraintType::Le; 30];
        let rows = LinearRows::build(27, &a, 30);
        // Chain columns are integer; filler columns continuous (their ≤ 5
        // rows can never cut the [0,1] box).
        let mut mask = vec![false; 27];
        mask[..21].fill(true);
        let box_bounds = [(0.0, 1.0); 27];

        let full =
            tighten_bounds_at_node(&rows, &b, &ct, &box_bounds, &mask, SolveControl::default())
                .expect("feasible");
        assert!(
            full[..21].iter().all(|&(_, u)| u == 0.0),
            "hand-computed closure forces every chain ub to 0"
        );

        test_reset_node_prop_counters();
        let wl = tighten_bounds_at_node_diff(
            &rows,
            &b,
            &ct,
            &box_bounds,
            Some(&[0usize]),
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        let wl_examined = test_node_rows_examined();
        assert_eq!(wl, full, "the cascade closure must equal the full scan");
        assert!(
            wl_examined < 2 * 30,
            "one-frontier cascade ({wl_examined}) must stay below two full \
             passes over 30 rows (60)"
        );
    }

    /// Mid-round pending flush (review finding on #145, compressed shape
    /// from the report): 4 driver rows `t + sum(x) <= 5` with `t` fixed to 1
    /// as the seed — the seed frontier is 4 of 364 rows, under the 1/8 dense
    /// gate, so the node is worked by the worklist — each driver tightens
    /// all 200 `x` columns to ub 4, and every `x` column is shared by all
    /// 364 rows (360 untightenable filler rows `sum(x) <= 1e6`). Round 1
    /// appends 200 x 364 = 72,800 raw pending entries before the end-of-round
    /// dedup; at the reported N=R=1000 scale that is ~10^9 entries (8 GB),
    /// exactly the growth the flush cap bounds at 32,768 entries per buffer.
    /// The distinct buffer at the first flush (364 rows) already crosses the
    /// 1/8 dense gate, so the hand-computed wiring fires 1 mid-round flush
    /// and 1 mid-round full-mode switch; removing the flush wiring drops both
    /// deltas to 0 (red side proven by partial revert, see commit message;
    /// no `/// sentinel:` marker because the test drives a cfg(test) counter
    /// in this production file).
    #[test]
    fn pending_frontier_flushes_mid_round_on_fanout_shape() {
        let mut r = Vec::new();
        let mut c = Vec::new();
        let mut v = Vec::new();
        for i in 0..4usize {
            r.push(i);
            c.push(0);
            v.push(1.0);
            for j in 0..200usize {
                r.push(i);
                c.push(1 + j);
                v.push(1.0);
            }
        }
        for k in 0..360usize {
            for j in 0..200usize {
                r.push(4 + k);
                c.push(1 + j);
                v.push(1.0);
            }
        }
        let a = CscMatrix::from_triplets(&r, &c, &v, 364, 201).unwrap();
        let mut b = vec![1e6; 364];
        b[..4].fill(5.0);
        let ct = vec![ConstraintType::Le; 364];
        let rows = LinearRows::build(201, &a, 364);
        let mask = vec![true; 201];
        let mut box_bounds = [(0.0, 10.0); 201];
        box_bounds[0] = (1.0, 1.0);

        let full =
            tighten_bounds_at_node(&rows, &b, &ct, &box_bounds, &mask, SolveControl::default())
                .expect("feasible");

        let before_flush = WORKLIST_PENDING_FLUSHES.load(std::sync::atomic::Ordering::Relaxed);
        let before_switch = WORKLIST_MIDROUND_SWITCHES.load(std::sync::atomic::Ordering::Relaxed);
        let wl = tighten_bounds_at_node_diff(
            &rows,
            &b,
            &ct,
            &box_bounds,
            Some(&[0usize]),
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        let flushes =
            WORKLIST_PENDING_FLUSHES.load(std::sync::atomic::Ordering::Relaxed) - before_flush;
        let switches =
            WORKLIST_MIDROUND_SWITCHES.load(std::sync::atomic::Ordering::Relaxed) - before_switch;
        assert!(
            flushes >= 1 && switches >= 1,
            "72,800 raw pending entries must fire the mid-round flush and the \
             distinct-pending full-mode switch (364 distinct > 364/8 gate); got \
             {flushes} flushes / {switches} switches — the buffer was only \
             deduplicated at the round end"
        );
        assert!(
            wl[1..].iter().all(|&(_, u)| u == 4.0),
            "driver rows must close at x ub = 4 (hand-computed)"
        );
        assert_eq!(
            wl, full,
            "flushed worklist must equal the full-scan closure"
        );
    }

    /// Distinct-pending mid-round switch (second review finding on #145):
    /// one driver row `t + sum(x) <= 1` over N binary x, plus N rows
    /// `x_j + y_j <= 1` so every x column has incidence degree 2 and no
    /// duplicates are enqueued at all. Branching `t = 1` seeds the driver
    /// alone; examining it tightens all N x columns and appends 2N distinct
    /// row ids. At N = 17,000 the raw buffer first crosses the 32,768 cap
    /// while its DISTINCT content (16,384 rows) is already 7.7x the 1/8
    /// dense gate (2,125 of 17,001 rows) — dedup cannot shrink it below the
    /// cap, so without the distinct-pending gate every later enqueue re-
    /// sorts the whole buffer (the reported 44.8 s enqueue loop at N=80,000
    /// on a linear-size matrix). Hand-computed: exactly 1 switch; after the
    /// switch the node runs full passes and must return the full-scan
    /// closure (x ub 0). No `/// sentinel:` marker: cfg(test) counter in a
    /// production file (see issue-111 flush test note).
    #[test]
    fn oversized_distinct_pending_switches_to_full_scan_mid_round() {
        const N: usize = 17_000;
        let mut r = Vec::with_capacity(3 * N);
        let mut c = Vec::with_capacity(3 * N);
        let mut v = Vec::with_capacity(3 * N);
        r.push(0);
        c.push(0);
        v.push(1.0);
        for j in 0..N {
            r.push(0);
            c.push(1 + j);
            v.push(1.0);
        }
        for j in 0..N {
            r.push(1 + j);
            c.push(1 + j);
            v.push(1.0);
            r.push(1 + j);
            c.push(1 + N + j);
            v.push(1.0);
        }
        let a = CscMatrix::from_triplets(&r, &c, &v, N + 1, 2 * N + 1).unwrap();
        let b = vec![1.0; N + 1];
        let ct = vec![ConstraintType::Le; N + 1];
        let rows = LinearRows::build(2 * N + 1, &a, N + 1);
        let mask = vec![true; 2 * N + 1];
        let mut box_bounds = [(0.0, 1.0); { 2 * N + 1 }];
        box_bounds[0] = (1.0, 1.0);

        let full =
            tighten_bounds_at_node(&rows, &b, &ct, &box_bounds, &mask, SolveControl::default())
                .expect("feasible");

        let before = WORKLIST_MIDROUND_SWITCHES.load(std::sync::atomic::Ordering::Relaxed);
        let wl = tighten_bounds_at_node_diff(
            &rows,
            &b,
            &ct,
            &box_bounds,
            Some(&[0usize]),
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        let delta = WORKLIST_MIDROUND_SWITCHES.load(std::sync::atomic::Ordering::Relaxed) - before;
        assert_eq!(
            delta, 1,
            "a duplicate-free 2N enqueue must switch to full mode exactly once \
             at the first flush whose distinct set crosses the dense gate; got {delta}"
        );
        assert_eq!(
            wl, full,
            "mid-round switch must return the full-scan closure"
        );
        assert!(
            wl[1..=N].iter().all(|&(l, u)| l == 0.0 && u == 0.0),
            "hand-computed closure forces every x to 0"
        );
    }

    /// Dense-seed fallback: a seed whose incidence degree crosses
    /// [`WORKLIST_FULLSCAN_ROWS_NUM`] / [`WORKLIST_FULLSCAN_ROWS_DEN`] of all
    /// rows switches the node to sticky full passes; the RESULT must stay the
    /// full-scan closure (only the bookkeeping is skipped), and the predicate
    /// boundary itself is asserted against its hand-computed values.
    #[test]
    fn dense_seed_falls_back_to_full_scan_result() {
        assert!(!worklist_should_fullscan(0, 8));
        assert!(
            !worklist_should_fullscan(1, 8),
            "exactly 1/8 of the rows is still the worklist side of the gate"
        );
        assert!(
            worklist_should_fullscan(2, 8),
            "beyond 1/8 switches to full"
        );
        assert!(
            !worklist_should_fullscan(0, 0),
            "an empty frontier is never full"
        );

        // col 0 stored in 4 of 16 rows: seed_degree 4 > 16/8 = 2 → full mode.
        let mut r = Vec::new();
        let mut c = Vec::new();
        let mut v = Vec::new();
        for i in 0..16usize {
            r.push(i);
            c.push(0);
            v.push(1.0);
            r.push(i);
            c.push(1 + i % 8);
            v.push(1.0);
        }
        let a = CscMatrix::from_triplets(&r, &c, &v, 16, 9).unwrap();
        let b = vec![0.6; 16];
        let ct = vec![ConstraintType::Le; 16];
        let mask = vec![true; 9];
        let rows = LinearRows::build(9, &a, 16);
        let box_bounds = [(0.0, 2.0); 9];
        let full =
            tighten_bounds_at_node(&rows, &b, &ct, &box_bounds, &mask, SolveControl::default())
                .expect("feasible");
        let wl = tighten_bounds_at_node_diff(
            &rows,
            &b,
            &ct,
            &box_bounds,
            Some(&[0usize]),
            &mask,
            SolveControl::default(),
        )
        .expect("feasible");
        assert_eq!(wl, full, "full-mode fallback must reproduce the full scan");
        assert_eq!(
            wl[0],
            (0.0, 0.0),
            "x0 + · ≤ 0.6 over integer [0,2] closes x0 to 0"
        );
    }

    /// Brute-force soundness (bounds oracle = full integer enumeration):
    /// every integer point feasible for the rows ∩ input box must remain
    /// inside the box returned by EITHER propagation path. The fixture mixes
    /// Le/Ge/Eq rows, negative coefficients, integer rounding, and ±∞ bound
    /// sides (x2 lb = −∞, x3 ub = +∞), and the instance is feasible — so an
    /// `Err(Infeasible)` from any path is itself the assertion failure.
    ///
    /// Sentinel: any unsound tightening (e.g. dropping the sign flip for
    /// negative coefficients, or rounding inward instead of outward) excludes
    /// at least one enumerated point → fails.
    #[test]
    fn worklist_and_full_scan_never_exclude_integer_feasible_points() {
        // rows: r0: 2x0 + x1 + 2x2 + 3x3 ≤ 2.5
        //       r1: x0 + x1 + x3 ≥ 1
        //       r2: x1 − x2 + x3 = 0
        let r = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2];
        let c = [0, 1, 2, 3, 0, 1, 3, 1, 2, 3];
        let v = [2.0, 1.0, 2.0, 3.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0];
        let a = CscMatrix::from_triplets(&r, &c, &v, 3, 4).unwrap();
        let b = vec![2.5, 1.0, 0.0];
        let ct = vec![ConstraintType::Le, ConstraintType::Ge, ConstraintType::Eq];
        let mask = vec![true; 4];
        let box_bounds = [
            (0.0, 2.0),
            (-1.0, 1.5),
            (f64::NEG_INFINITY, 4.0),
            (-2.0, f64::INFINITY),
        ];
        let rows = LinearRows::build(4, &a, 3);

        // Dense coefficient oracle written BY HAND from the row definitions
        // (independent of the CSC builder, so a triplet/row mix-up cannot
        // hide behind itself).
        #[rustfmt::skip]
        let d = [[2.0f64, 1.0, 2.0, 3.0], [1.0, 1.0, 0.0, 1.0], [0.0, 1.0, -1.0, 1.0]];
        let row_value =
            |i: usize, x: &[f64; 4]| -> f64 { d[i].iter().zip(x).map(|(a, xv)| a * xv).sum() };
        let mut checked = 0usize;
        for x0 in 0..=2 {
            for x1 in -1..=1 {
                for x2 in -20..=4 {
                    for x3 in -2..=20 {
                        let x = [x0 as f64, x1 as f64, x2 as f64, x3 as f64];
                        if x[0] < box_bounds[0].0
                            || x[1] < box_bounds[1].0
                            || x[1] > box_bounds[1].1
                        {
                            continue;
                        }
                        let ok = row_value(0, &x) <= 2.5 + 1e-9
                            && row_value(1, &x) >= 1.0 - 1e-9
                            && (row_value(2, &x) - 0.0).abs() <= 1e-9;
                        if !ok {
                            continue;
                        }
                        checked += 1;
                        for j in 0..4 {
                            assert!(
                                x[j] >= box_bounds[j].0 - 1e-9 && x[j] <= box_bounds[j].1 + 1e-9,
                                "enumerated point {x:?} outside its own box at {j}"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            checked > 0,
            "fixture must be feasible (enumeration found {checked} points)"
        );

        let full =
            tighten_bounds_at_node(&rows, &b, &ct, &box_bounds, &mask, SolveControl::default())
                .expect("a feasible box must never be proved infeasible");
        let wl = tighten_bounds_at_node_diff(
            &rows,
            &b,
            &ct,
            &box_bounds,
            Some(&[1usize]),
            &mask,
            SolveControl::default(),
        )
        .expect("a feasible box must never be proved infeasible");
        for (path, out) in [("full", &full), ("worklist", &wl)] {
            for x0 in 0..=2 {
                for x1 in -1..=1 {
                    for x2 in -20..=4 {
                        for x3 in -2..=20 {
                            let x = [x0 as f64, x1 as f64, x2 as f64, x3 as f64];
                            if x[0] < box_bounds[0].0
                                || x[1] < box_bounds[1].0
                                || x[1] > box_bounds[1].1
                            {
                                continue;
                            }
                            let ok = row_value(0, &x) <= 2.5 + 1e-9
                                && row_value(1, &x) >= 1.0 - 1e-9
                                && (row_value(2, &x) - 0.0).abs() <= 1e-9;
                            if !ok {
                                continue;
                            }
                            for j in 0..4 {
                                assert!(
                                    x[j] >= out[j].0 - 1e-9 && x[j] <= out[j].1 + 1e-9,
                                    "{path} propagation excluded feasible integer point \
                                     {x:?} at var {j}: out box {out:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// The col incidence is the EXACT transpose of the row lists, preserving
    /// sub-`ZERO_TOL` nonzero entries in BOTH directions so activity bounds
    /// never lose tiny coefficients.
    #[test]
    fn col_rows_is_exact_transpose_preserving_sub_zero_tol_entries() {
        // (row, col, val): col0 → rows {0,1,2}; col1 → rows {0,1,2} including
        // the 1e-13 (< ZERO_TOL, > DROP_TOL) entry at (2, 1).
        let a = CscMatrix::from_triplets(
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 0, 1, 0, 1],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 1e-13],
            3,
            2,
        )
        .unwrap();
        let rows = LinearRows::build(2, &a, 3);
        // Row direction: the tiny nonzero entry is preserved in row 2.
        assert_eq!(rows.rows[2], vec![(0, 5.0), (1, 1e-13)]);
        // Col direction must agree exactly (transpose invariant, hand-oracle):
        assert_eq!(rows.cols.col_rows[0], vec![0, 1, 2]);
        assert_eq!(rows.cols.col_rows[1], vec![0, 1, 2]);
        // Generic transpose cross-check against the row lists themselves.
        for (j, col) in rows.cols.col_rows.iter().enumerate() {
            let mut from_rows: Vec<usize> = (0..rows.rows.len())
                .filter(|&i| rows.rows[i].iter().any(|&(c, _)| c == j))
                .collect();
            from_rows.sort_unstable();
            assert_eq!(col, &from_rows, "col {j} must be the exact transpose");
        }

        // Asymmetric hand-computed layout.
        let a2 = CscMatrix::from_triplets(&[0, 1, 1], &[1, 0, 1], &[1.0, 2.0, 3.0], 2, 2).unwrap();
        let rows2 = LinearRows::build(2, &a2, 2);
        assert_eq!(rows2.cols.col_rows[0], vec![1]);
        assert_eq!(rows2.cols.col_rows[1], vec![0, 1]);
    }
}
