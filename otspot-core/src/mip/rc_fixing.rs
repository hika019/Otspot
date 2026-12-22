//! Reduced-cost fixings shared by both children of a MIP node.
use crate::problem::frontier::Interval;
use crate::problem::SolverResult;
use std::collections::TryReserveError;

/// Maximum distance from a variable value to a bound for it to be considered "at" that bound.
///
/// Used in reduced-cost fixing to decide whether `x[j]` is at its lower or upper bound.
/// Matches typical LP primal feasibility tolerances.
const BOUND_AT_TOL: f64 = 1e-8;

/// Apply reduced-cost fixing to variable bounds in preparation for branching.
///
/// For each integer variable `j` where the LP value is at a bound and the
/// reduced cost exceeds the MIP gap, `x[j]` cannot improve on the incumbent
/// by moving away from that bound — so we fix it there:
///
/// - `x[j] ≈ lb[j]` and `rc[j] > gap`:  fix `x[j] = ceil(lb)`
/// - `x[j] ≈ ub[j]` and `-rc[j] > gap`: fix `x[j] = floor(ub)`
///
/// Bounds are rounded to the nearest feasible integer before fixing. If the
/// rounded bounds are inconsistent (`ceil(lb) > floor(ub)`), the fix is skipped.
///
/// `gap = incumbent_obj - lp_result.objective` (must be positive).
/// Return the exact sparse edits without cloning the parent box.
pub(super) fn plan(
    lp_result: &SolverResult,
    incumbent_obj: f64,
    node_bounds: &[Interval],
    integer_vars: &[usize],
) -> Result<Vec<(usize, Interval)>, TryReserveError> {
    if lp_result.reduced_costs.is_empty() || lp_result.solution.is_empty() {
        return Ok(Vec::new());
    }
    assert_eq!(
        lp_result.reduced_costs.len(),
        node_bounds.len(),
        "reduced-cost fixing requires one reduced cost per variable"
    );
    assert_eq!(
        lp_result.solution.len(),
        node_bounds.len(),
        "reduced-cost fixing requires one solution value per variable"
    );
    let gap = incumbent_obj - lp_result.objective;
    if gap <= 0.0 {
        return Ok(Vec::new());
    }
    let rc = &lp_result.reduced_costs;
    let x = &lp_result.solution;
    let mut edits = Vec::new();
    for &j in integer_vars {
        assert!(
            j < node_bounds.len(),
            "integer variable index {} out of range for {} variables",
            j,
            node_bounds.len()
        );
        let (lb, ub) = node_bounds[j];
        if (lb - ub).abs() < BOUND_AT_TOL {
            continue; // already fixed
        }
        let int_lb = lb.ceil();
        let int_ub = ub.floor();
        if int_lb > int_ub + BOUND_AT_TOL {
            continue; // empty integer range after rounding
        }
        let xj = x[j];
        let rcj = rc[j];
        if (xj - lb).abs() <= BOUND_AT_TOL && rcj > gap {
            edits.try_reserve(1)?;
            edits.push((j, (int_lb, int_lb)));
        } else if (xj - ub).abs() <= BOUND_AT_TOL && -rcj > gap {
            edits.try_reserve(1)?;
            edits.push((j, (int_ub, int_ub)));
        }
    }
    edits.sort_unstable_by_key(|e| e.0);
    edits.dedup_by_key(|e| e.0);
    Ok(edits)
}

#[cfg(test)]
pub(super) fn reduced_cost_fixing(
    lp_result: &SolverResult,
    incumbent_obj: f64,
    bounds: &mut [Interval],
    integer_vars: &[usize],
) -> usize {
    let edits = plan(lp_result, incumbent_obj, bounds, integer_vars).unwrap();
    for &(j, value) in &edits {
        bounds[j] = value;
    }
    edits.len()
}
