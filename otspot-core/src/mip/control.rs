//! A projected solve owns the worker lease. Descendant relaxations borrow it
//! and poll the same clock and work ledger; only the kernels spend iterations.
use super::{
    flush_loop_other, no_solution_result, MipConfig, MipNode, MipStats, SearchCtx, SearchState,
    SolveStatus, SolverOptions, SolverResult,
};
use std::time::{Duration, Instant};

pub(super) fn search_options(options: &SolverOptions) -> SolverOptions {
    let mut out = options.clone();
    out.threads = options.effective_threads();
    out.deadline = options.deadline.or_else(|| {
        options
            .timeout_secs
            .map(|s| Instant::now() + Duration::from_secs_f64(s))
    });
    out.timeout_secs = None;
    out
}

pub(super) fn limit(options: &SolverOptions, local: Option<u64>) -> Option<u64> {
    [options.max_iters, options.remaining_work(), local]
        .into_iter()
        .flatten()
        .min()
}

pub(super) fn stopped(options: &SolverOptions) -> Option<SolveStatus> {
    options.stop_status()
}

pub(super) fn solve_lp(lp: &crate::problem::LpProblem, opts: &SolverOptions) -> SolverResult {
    match stopped(opts) {
        Some(status) => no_solution_result(status),
        None => crate::lp::solve_lp_with(lp, opts),
    }
}

pub(super) enum StopReason {
    Work,
    Nodes,
    Time,
}

pub(super) fn stop_reason(
    shared: &SolverOptions,
    cfg: &MipConfig,
    nodes_done: usize,
    iters: u64,
) -> Option<StopReason> {
    if shared.external_stop_requested() {
        Some(StopReason::Time)
    } else if shared.remaining_work() == Some(0) {
        Some(StopReason::Work)
    } else if nodes_done >= cfg.max_nodes {
        Some(StopReason::Nodes)
    } else if cfg.max_lp_iters.is_some_and(|limit| iters >= limit) {
        Some(StopReason::Time)
    } else {
        None
    }
}

/// Node-loop stop conditions (deadline / `max_nodes` / deterministic
/// `max_lp_iters`), checked once per popped node before any other
/// processing. Returns `true` when the loop must stop; on stop, folds
/// `node`'s bound into the open region, sets the matching stop flag, ends
/// any active dive, and flushes `node_loop_other_us` for this iteration.
///
/// The `max_lp_iters` stop (Phase 1d, P1-B) is a fixed cap on this solve's
/// own node-relaxation simplex iterations, set on RINS/RENS/local-branching
/// sub-MIP configs (see `heuristics::SUB_MIP_MAX_LP_ITERS`) so their
/// termination point does not depend on wall-clock timing; it is treated
/// identically to deadline expiry.
/// `nodes_done` is the node count `cfg.max_nodes` is compared against: the
/// serial driver passes its own `stats.nodes_processed`; a parallel worker
/// passes the search-wide total, so the cap bounds the whole tree rather than
/// each worker's private share.
pub(super) fn check_stop_conditions(
    ctx: &SearchCtx<'_>,
    node: &MipNode,
    s: &mut SearchState,
    nodes_done: usize,
    iter_t0: Instant,
    iter_before: MipStats,
) -> bool {
    let reason = stop_reason(ctx.shared, ctx.cfg, nodes_done, s.stats.lp_iters_total);
    let Some(reason) = reason else {
        return false;
    };
    s.open_lb = s.open_lb.min(node.lower_bound);
    s.had_open = true;
    match reason {
        StopReason::Time => s.deadline_stop = true,
        StopReason::Nodes => s.maxnodes_stop = true,
        StopReason::Work => s.work_stop = true,
    }
    if s.q.is_diving() {
        s.q.end_dive();
    }
    flush_loop_other(&mut s.stats, iter_t0, iter_before);
    true
}
