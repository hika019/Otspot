//! Reduced-cost fixing on node bound boxes (driver-adjacent, moved out of
//! the MIP driver module to keep `mod.rs` under the 2500-line size gate;
//! pure relocation, no behaviour change).

use crate::problem::SolverResult;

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
/// Returns the number of variables fixed.
pub(crate) fn reduced_cost_fixing(
    lp_result: &SolverResult,
    incumbent_obj: f64,
    node_bounds: &mut [(f64, f64)],
    integer_vars: &[usize],
) -> usize {
    if lp_result.reduced_costs.is_empty() || lp_result.solution.is_empty() {
        return 0;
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
        return 0;
    }
    let rc = &lp_result.reduced_costs;
    let x = &lp_result.solution;
    let mut count = 0usize;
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
            node_bounds[j] = (int_lb, int_lb);
            count += 1;
        } else if (xj - ub).abs() <= BOUND_AT_TOL && -rcj > gap {
            node_bounds[j] = (int_ub, int_ub);
            count += 1;
        }
    }
    count
}
