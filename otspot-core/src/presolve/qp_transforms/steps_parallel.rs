//! QP presolve step 8: parallel rows (`A[i,*] = α · A[j,*]`).
//!
//! Verify same-sense rows against one representative per signature.

use super::helpers::skip_step;
use super::state::{QpPresolveResult, Workspace};
use crate::options::SolverOptions;
use crate::presolve::transforms_dominance::proportional::{row_choice, Index};
use crate::qp::QpProblem;
#[cfg(test)]
use std::sync::atomic::AtomicBool;

// Test-only observability for the mid-loop stop checks below: counts every
// row examination step8 makes (one per grouping-loop row, one per pair-test
// outer-loop row) and flips `STEP8_CANCEL_SIGNAL` once the configured target
// is reached. Entirely `#[cfg(test)]` (definition and every call site), so it
// has zero footprint in production builds -- mirrors `driver`'s
// `STEPS_EXECUTED_TOTAL`/`CANCEL_SIGNAL` mechanism, giving the sentinels a
// deterministic (work-count based, not wall-clock) stand-in for a real
// expiring deadline.
#[cfg(test)]
thread_local! {
    static STEP8_ROWS_EXAMINED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static STEP8_CANCEL_AFTER_ROWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static STEP8_CANCEL_SIGNAL: std::sync::Arc<AtomicBool> = std::sync::Arc::new(AtomicBool::new(false));
}

#[cfg(test)]
fn test_record_step8_row_examined() {
    let examined = STEP8_ROWS_EXAMINED.with(|c| {
        c.set(c.get() + 1);
        c.get()
    });
    if STEP8_CANCEL_AFTER_ROWS.with(std::cell::Cell::get) == Some(examined) {
        STEP8_CANCEL_SIGNAL.with(|flag| flag.store(true, std::sync::atomic::Ordering::Relaxed));
    }
}

pub(super) fn step8_parallel_row(
    prob: &QpProblem,
    ws: &mut Workspace,
    opts: &SolverOptions,
) -> Result<(), QpPresolveResult> {
    if skip_step(8) {
        return Ok(());
    }
    let stop = || opts.external_stop_requested();
    let mut index = Index::default();
    for i in 0..prob.num_constraints {
        #[cfg(test)]
        test_record_step8_row_examined();
        if stop() {
            return Ok(());
        }
        if ws.removed_rows[i] || ws.substituted_rows[i] || ws.b_comp[i] != 0. {
            continue;
        }
        if !index.push(
            i,
            ws.row_entries[i].iter().copied(),
            &ws.removed_cols,
            Some(prob.constraint_types[i]),
            stop,
        ) {
            return Ok(());
        }
    }
    index.visit(
        stop,
        || {
            #[cfg(test)]
            test_record_step8_row_examined();
        },
        |i, k, a, b| {
            let Some(change) = row_choice(&prob.constraint_types, &ws.b, i, k, a, b)
                .map_err(|()| QpPresolveResult::infeasible(prob))?
            else {
                return Ok(false);
            };
            ws.removed_rows[if change { i } else { k }] = true;
            Ok(change)
        },
    )
}

#[cfg(test)]
mod stop_sentinels;

#[cfg(test)]
mod exact_tests;
