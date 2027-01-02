//! Feasibility pump heuristic for MILP (Fischetti, Glover & Lodi, 2005).
//!
//! Generates an initial integer-feasible incumbent before branch-and-bound.
//! Starting from the LP relaxation solution, the algorithm alternates between
//! rounding integer variables and solving an LP whose objective drives the
//! continuous solution toward the rounded target. Convergence (x_lp ≈ x_int)
//! yields a feasible integer point.

use crate::mip::branch::{fractionality, is_integer_feasible, top_fractional};
use crate::mip::control::solve_lp as solve_lp_with;
use crate::mip::SearchSeed;
use crate::options::SolverOptions;
use crate::problem::{ConstraintType, LpProblem, SolveStatus, SolverResult};
use crate::tolerances::PIVOT_TOL;
use otspot_num::sparse::CscMatrix;

/// Maximum number of FP projection iterations before giving up.
const MAX_FP_ITER: usize = 30;

/// Consecutive iterations with an unchanged rounded solution trigger perturbation.
const STALL_THRESHOLD: usize = 5;

/// Number of most-fractional integer variables to flip on perturbation.
const PERTURB_FLIP_COUNT: usize = 3;

/// Threshold for deciding which rounding direction a variable is closest to.
/// Values within this distance of their floor are considered "rounded down".
const HALF_INTEGER_THRESHOLD: f64 = 0.5;

/// Keep the certified relaxation separate from the integer incumbent.
pub(crate) fn run_feasibility_pump(
    lp: &LpProblem,
    integer_vars: &[usize],
    integer_feas_tol: f64,
    opts: &SolverOptions,
) -> SearchSeed {
    if integer_vars.is_empty() {
        return SearchSeed::default();
    }

    // Keep one column layout for the root, projections and B&B children.
    let mut options = SolverOptions {
        presolve: false,
        use_lp_crash_basis: false,
        recover_warm_start_basis: true,
        warm_start: None,
        warm_start_lp: None,
        ..opts.clone()
    };
    let root = solve_lp_with(lp, &options);
    if !matches!(root.status, SolveStatus::Optimal) || root.solution.len() != lp.num_vars {
        return SearchSeed::default();
    }

    let incumbent = project(lp, integer_vars, integer_feas_tol, &root, &mut options)
        .and_then(|x| repair_with_fixed_integers(lp, integer_vars, &x, opts));
    SearchSeed {
        incumbent,
        root: Some(root),
        ..Default::default()
    }
}

#[cfg(test)]
thread_local! {
    static PROJECTION_CALLS: std::cell::RefCell<Vec<(f64,bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn project(
    lp: &LpProblem,
    integer_vars: &[usize],
    tol: f64,
    root: &SolverResult,
    opts: &mut SolverOptions,
) -> Option<Vec<f64>> {
    let mut x_int = vec![0.; lp.num_vars];
    round_integer_vars(&mut x_int, &root.solution, integer_vars);
    if is_integer_feasible(&root.solution, integer_vars, tol) {
        return Some(x_int);
    }

    let mut fp_lp = lp.clone();
    fp_lp.c.fill(0.);
    opts.warm_start = root.warm_start_basis.clone();
    let mut projection: Option<Vec<f64>> = None;
    let mut previous = Vec::with_capacity(integer_vars.len());
    let mut stall_count = 0;
    for _ in 0..MAX_FP_ITER {
        if crate::mip::control::stopped(opts).is_some() {
            return None;
        }
        let x_lp: &[f64] = projection.as_deref().unwrap_or(&root.solution);
        let mut changed = projection.is_none();
        for &j in integer_vars {
            let diff = x_lp[j] - x_int[j];
            let cost = if diff > 0. {
                1.
            } else if diff < 0. {
                -1.
            } else {
                0.
            };
            changed |= fp_lp.c[j] != cost;
            fp_lp.c[j] = cost;
        }
        // Repeated objectives preserve the optimum. Still advance the stall counter.
        if changed {
            #[cfg(test)]
            PROJECTION_CALLS.with(|calls| {
                calls
                    .borrow_mut()
                    .push((fp_lp.c[integer_vars[0]], opts.warm_start.is_some()))
            });
            let fp_res = solve_lp_with(&fp_lp, opts);
            if fp_res.status != SolveStatus::Optimal || fp_res.solution.len() != lp.num_vars {
                return None;
            }
            opts.warm_start = fp_res.warm_start_basis;
            projection = Some(fp_res.solution);
        }
        let x_lp = projection.as_deref()?;
        round_integer_vars(&mut x_int, x_lp, integer_vars);
        if is_integer_feasible(x_lp, integer_vars, tol) {
            return Some(x_int);
        }
        let stalled = !previous.is_empty()
            && integer_vars
                .iter()
                .zip(&previous)
                .all(|(&j, &v)| x_int[j] == v);
        stall_count = if stalled { stall_count + 1 } else { 0 };
        previous.clear();
        previous.extend(integer_vars.iter().map(|&j| x_int[j]));
        if stall_count >= STALL_THRESHOLD {
            stall_count = 0;
            perturb(&mut x_int, x_lp, integer_vars, PERTURB_FLIP_COUNT);
        }
    }
    None
}

fn round_integer_vars(target: &mut [f64], source: &[f64], integer_vars: &[usize]) {
    for &j in integer_vars {
        target[j] = source[j].round();
    }
}

/// Optimize the continuous variables under the original objective after fixing
/// the FP integer assignment. The FP projection objective ignores continuous
/// variables, so accepting its raw LP point can preserve arbitrary values on
/// zero-cost continuous columns in the projection LP.
fn repair_with_fixed_integers(
    lp: &LpProblem,
    integer_vars: &[usize],
    x_int: &[f64],
    opts: &SolverOptions,
) -> Option<SolverResult> {
    if crate::mip::control::stopped(opts).is_some() {
        return None;
    }
    let x = if integer_vars.len() == lp.num_vars
        && integer_vars.iter().enumerate().all(|(j, &i)| i == j)
    {
        x_int.to_vec()
    } else {
        let mut repaired_lp = lp.clone();
        for &j in integer_vars {
            let xj = x_int[j];
            let (lb, ub) = lp.bounds[j];
            if !xj.is_finite() || xj < lb || xj > ub {
                return None;
            }
            repaired_lp.bounds[j] = (xj, xj);
        }
        // Fixing variables can change the basis layout.
        let repair_opts = SolverOptions {
            warm_start: None,
            warm_start_lp: None,
            recover_warm_start_basis: false,
            ..opts.clone()
        };
        let repaired = solve_lp_with(&repaired_lp, &repair_opts);
        if repaired.status != SolveStatus::Optimal || repaired.solution.len() != lp.num_vars {
            return None;
        }
        let mut x = repaired.solution;
        for &j in integer_vars {
            x[j] = x_int[j];
        }
        x
    };
    if validate_against_bounds(&x, &lp.bounds)
        && validate_against_constraints(&x, &lp.a, &lp.b, &lp.constraint_types)
    {
        let result = make_result(&lp.c, lp.obj_offset, x);
        result.objective.is_finite().then_some(result)
    } else {
        None
    }
}

/// Flip the rounding direction of the most fractional integer columns.
fn perturb(x_int: &mut [f64], x_lp: &[f64], integer_vars: &[usize], flip_count: usize) {
    let candidates = integer_vars.iter().map(|&j| (j, fractionality(x_lp[j])));
    for j in top_fractional::<PERTURB_FLIP_COUNT>(candidates).take(flip_count) {
        let floor = x_lp[j].floor();
        x_int[j] = if (x_int[j] - floor).abs() < HALF_INTEGER_THRESHOLD {
            x_lp[j].ceil()
        } else {
            floor
        };
    }
}

/// Returns `true` if every component of `x` satisfies its variable bound.
///
/// Checks `lb ≤ x_j ≤ ub` exactly. No tolerance is applied because `x` is a
/// rounded integer solution — a bound violation here reflects a genuine
/// infeasibility, not floating-point noise.
fn validate_against_bounds(x: &[f64], bounds: &[(f64, f64)]) -> bool {
    x.iter()
        .zip(bounds.iter())
        .all(|(&xi, &(lb, ub))| xi.is_finite() && lb <= xi && xi <= ub)
}

/// Returns `true` if `x` satisfies all linear constraints within [`PIVOT_TOL`].
///
/// Computes `A x` and checks each row against `b` per [`ConstraintType`].
/// Returns `false` on dimension mismatch.
fn validate_against_constraints(
    x: &[f64],
    a: &CscMatrix,
    b: &[f64],
    constraint_types: &[ConstraintType],
) -> bool {
    let ax = match a.mat_vec_mul(x) {
        Ok(v) => v,
        Err(_) => return false,
    };
    ax.iter()
        .zip(b.iter())
        .zip(constraint_types.iter())
        .all(|((&ax_i, &b_i), &ct)| {
            ax_i.is_finite()
                && match ct {
                    ConstraintType::Le => ax_i <= b_i + PIVOT_TOL,
                    ConstraintType::Ge => ax_i >= b_i - PIVOT_TOL,
                    ConstraintType::Eq => (ax_i - b_i).abs() <= PIVOT_TOL,
                }
        })
}

/// Build a `SolverResult` from a feasible integer solution, original cost vector, and constant offset.
fn make_result(c: &[f64], obj_offset: f64, x: Vec<f64>) -> SolverResult {
    let obj: f64 = c.iter().zip(x.iter()).map(|(ci, xi)| ci * xi).sum::<f64>() + obj_offset;
    SolverResult {
        status: SolveStatus::Optimal,
        objective: obj,
        solution: x,
        ..SolverResult::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pump_rejects_nonfinite_activity_even_on_one_sided_rows() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[-1e308], 1, 1).unwrap();
        assert!(!validate_against_constraints(
            &[2.],
            &a,
            &[0.],
            &[ConstraintType::Le]
        ));
    }

    use crate::options::SolverOptions;
    use crate::problem::{ConstraintType, LpProblem};
    use otspot_num::sparse::CscMatrix;

    fn pump_incumbent(
        lp: &LpProblem,
        vars: &[usize],
        tol: f64,
        options: &SolverOptions,
    ) -> Option<SolverResult> {
        run_feasibility_pump(lp, vars, tol, options).incumbent
    }

    fn opts() -> SolverOptions {
        SolverOptions {
            timeout_secs: Some(10.0),
            ..Default::default()
        }
    }

    fn single_constraint_lp(
        c: Vec<f64>,
        a_vals: &[f64],
        b: f64,
        bounds: Vec<(f64, f64)>,
    ) -> LpProblem {
        let n = c.len();
        let rows: Vec<usize> = vec![0; n];
        let cols: Vec<usize> = (0..n).collect();
        let a = CscMatrix::from_triplets(&rows, &cols, a_vals, 1, n).unwrap();
        LpProblem::new_general(c, a, vec![b], vec![ConstraintType::Le], bounds, None).unwrap()
    }

    /// FP on a pure-LP problem (no integer vars) returns None.
    ///
    /// Sentinel: removing `if integer_vars.is_empty() { return None; }` causes a
    /// vacuously integer-feasible LP root (empty mask ⇒ all vars pass the check)
    /// to be returned as `Some(_)` → FAILS.
    #[test]
    fn seeded_fp_skips_empty_integer_vars() {
        let lp = single_constraint_lp(vec![1.0, 1.0], &[1.0, 1.0], 5.0, vec![(0.0, 3.0); 2]);
        assert!(pump_incumbent(&lp, &[], 1e-6, &opts()).is_none());
    }

    /// FP returns the LP solution directly when it is already integer feasible.
    #[test]
    fn seeded_fp_returns_integral_lp_root_immediately() {
        // min x s.t. x <= 3, x in [0,5] integer. LP root: x=0 (integer).
        let lp = single_constraint_lp(vec![1.0], &[1.0], 3.0, vec![(0.0, 5.0)]);
        let r = pump_incumbent(&lp, &[0], 1e-6, &opts()).expect("integer root → Some");
        assert!((r.solution[0] - 0.0).abs() < 1e-6, "sol={}", r.solution[0]);
    }

    /// FP converges on a 4-variable binary knapsack within one iteration.
    ///
    /// Sentinel: removing the FP iteration loop causes `run_feasibility_pump` to
    /// return `None` → assertion fails.
    #[test]
    fn seeded_fp_converges_binary_knapsack_one_iter() {
        // min -(3x0+5x1+2x2+4x3) s.t. 3x0+5x1+2x2+4x3 <= 7, x in {0,1}^4
        let lp = single_constraint_lp(
            vec![-3.0, -5.0, -2.0, -4.0],
            &[3.0, 5.0, 2.0, 4.0],
            7.0,
            vec![(0.0, 1.0); 4],
        );
        let r = pump_incumbent(&lp, &[0, 1, 2, 3], 1e-6, &opts()).expect("FP must converge");
        let frac: f64 = r.solution.iter().map(|&v| (v - v.round()).abs()).sum();
        assert!(frac < 1e-6, "solution not integer: {:?}", r.solution);
        let obj_recheck: f64 = [-3.0f64, -5.0, -2.0, -4.0]
            .iter()
            .zip(r.solution.iter())
            .map(|(c, x)| c * x)
            .sum();
        assert!((r.objective - obj_recheck).abs() < 1e-6);
    }

    /// Perturbation path is reachable and doesn't panic (coverage guard).
    #[test]
    fn seeded_fp_stall_perturbation_does_not_panic() {
        // x in [0.4, 0.6] integer — LP always returns ~0.5, rounds but never converges.
        let a = CscMatrix::from_triplets(&[0, 1], &[0, 0], &[1.0, -1.0], 2, 1).unwrap();
        let lp = LpProblem::new_general(
            vec![1.0],
            a,
            vec![0.6, -0.4],
            vec![ConstraintType::Le, ConstraintType::Le],
            vec![(0.0, 1.0)],
            None,
        )
        .unwrap();
        let result = pump_incumbent(&lp, &[0], 1e-6, &opts());
        assert!(
            result.is_none(),
            "expected None for integer-infeasible problem, got Some"
        );
    }

    /// FP incumbent objective is computed on the rounded solution, not the raw LP point.
    ///
    /// Setup: bounds `[near_one, 1.5]` where `near_one = 1.0 - 1e-7`. The LP root
    /// sits at the lower bound `near_one` (fractionality 1e-7 ≤ 1e-6 tol), so
    /// `is_integer_feasible` fires immediately. Rounded value is 1.0, which is inside
    /// `[near_one, 1.5]`.
    ///
    /// Sentinel: removing `round_integer_vars` leaves solution = near_one ≈ 0.9999999
    /// and obj = 0.9999999 ≠ 1.0 → FAIL.
    #[test]
    fn seeded_fp_incumbent_uses_rounded_objective_valid_bounds() {
        let near_one = 1.0 - 1e-7;
        // min x s.t. x ≤ 1.5, x ∈ [near_one, 1.5] integer.
        // LP optimal: x = near_one (lb active). Rounded to 1.0, within bounds.
        let lp = single_constraint_lp(vec![1.0], &[1.0], 1.5, vec![(near_one, 1.5)]);
        let r = pump_incumbent(&lp, &[0], 1e-6, &opts())
            .expect("LP root integer-feasible within tol, rounded in bounds → Some");
        assert!(
            (r.solution[0] - 1.0).abs() < 1e-9,
            "solution should be rounded to 1.0, got {}",
            r.solution[0]
        );
        assert!(
            (r.objective - 1.0).abs() < 1e-9,
            "objective should use rounded value 1.0, got {}",
            r.objective
        );
    }

    /// FP rejects a rounded incumbent that violates the original variable bounds.
    ///
    /// Setup: `x ∈ [0, 0.9999999]` (near_ub < 1), objective `min -x` (LP pushes x to UB).
    /// LP root = near_ub ≈ 0.9999999, within `integer_feas_tol = 1e-6` of 1.
    /// Rounded x = 1.0 exceeds UB = 0.9999999 → bounds validation rejects it.
    ///
    /// Sentinel: removing `validate_against_bounds` lets rounded x = 1.0 become the
    /// incumbent, causing `run_feasibility_pump` to return `Some` with solution[0] = 1.0
    /// even though 1.0 violates the original bound → FAIL.
    #[test]
    fn seeded_fp_rejects_rounded_incumbent_violating_bounds() {
        let near_ub = 1.0 - 1e-7;
        // min -x  s.t. x ≤ near_ub,  x ∈ [0, near_ub]  (integer)
        // LP root: x = near_ub (maximises x within LP).
        // is_integer_feasible: |near_ub − 1| = 1e-7 ≤ 1e-6 → true.
        // round(near_ub) = 1.0,  but 1.0 > near_ub = UB → validation rejects.
        let lp = single_constraint_lp(vec![-1.0], &[1.0], near_ub, vec![(0.0, near_ub)]);
        let result = pump_incumbent(&lp, &[0], 1e-6, &opts());
        assert!(
            result.is_none(),
            "FP must reject rounded incumbent that violates UB={}; \
             no-op (remove validate_against_bounds) returns Some(solution[0]=1.0) → FAIL",
            near_ub
        );
    }

    /// FP repairs continuous variables under the original objective before adoption.
    ///
    /// The projected FP LP has zero cost on continuous variables. If its point is
    /// accepted directly, the continuous objective variable `y` below can remain at
    /// its large upper bound and produce a garbage incumbent. Fixing the integer
    /// assignment and re-solving the original LP must reduce `y` to the true lower
    /// feasible value.
    ///
    /// Sentinel: replacing `repair_with_fixed_integers` with `make_result` keeps
    /// `y = large_ub`, so the objective assertion fails.
    #[test]
    fn fp_repairs_continuous_objective_variable_before_adoption() {
        const LARGE_UB: f64 = 1.0e12;
        const REQUIRED_Y: f64 = 5.0;

        // Variables: x integer, y continuous.  min y, s.t. y >= REQUIRED_Y.
        let a = CscMatrix::from_triplets(&[0], &[1], &[1.0], 1, 2).unwrap();
        let lp = LpProblem::new_general(
            vec![0.0, 1.0],
            a,
            vec![REQUIRED_Y],
            vec![ConstraintType::Ge],
            vec![(0.0, 1.0), (0.0, LARGE_UB)],
            None,
        )
        .unwrap();
        let fp_candidate = vec![1.0, LARGE_UB];

        let r = repair_with_fixed_integers(&lp, &[0], &fp_candidate, &opts())
            .expect("fixed integer assignment is feasible");
        assert!(
            (r.solution[1] - REQUIRED_Y).abs() < 1e-6,
            "continuous y must be repaired to {REQUIRED_Y}, got {}",
            r.solution[1]
        );
        assert!(
            (r.objective - REQUIRED_Y).abs() < 1e-6,
            "objective must use repaired y={REQUIRED_Y}, got {}",
            r.objective
        );
    }

    /// FP incumbent objective includes `obj_offset`.
    ///
    /// LP root is already integer-feasible (x=0, minimum of `min x` on [0,5]).
    /// With `obj_offset = 7.0`, expected objective = c^T(0) + 7.0 = 7.0.
    ///
    /// Sentinel: removing `+ obj_offset` from `make_result` causes objective = 0.0 ≠ 7.0 → FAIL.
    #[test]
    fn seeded_test_milp_feasibility_pump_includes_obj_offset() {
        // min x  s.t. x <= 3,  x in [0, 5]  integer.  LP root: x=0 (already integer).
        let mut lp = single_constraint_lp(vec![1.0], &[1.0], 3.0, vec![(0.0, 5.0)]);
        lp.obj_offset = 7.0;
        let r = pump_incumbent(&lp, &[0], 1e-6, &opts())
            .expect("LP root is integer-feasible → FP must return Some");
        assert!(
            (r.objective - 7.0).abs() < 1e-9,
            "FP incumbent must include obj_offset 7.0; removing makes obj=0.0 → FAIL. Got {}",
            r.objective
        );
    }

    /// `perturb` flips the rounded value of the most-fractional variable.
    ///
    /// Sentinel: a no-op `perturb` (returning `x_int` unchanged) leaves the flipped
    /// variable at its original rounded value → assertion fails.
    #[test]
    fn indexed_perturb_flips_most_fractional_variable() {
        // x_int = [1, 0], x_lp = [0.4, 0.7]
        // fractionality: j=0 → 0.4; j=1 → 0.3  (j=0 most fractional)
        // j=0: result[0]=1, floor(0.4)=0; |1-0|=1 ≥ 0.5 → flip to floor → 0
        let x_int = vec![1.0, 0.0];
        let x_lp = vec![0.4, 0.7];
        let mut result = x_int;
        perturb(&mut result, &x_lp, &[0, 1], 1);
        assert!(
            (result[0] - 0.0).abs() < 1e-9,
            "most-fractional var should flip 1→0; got {}",
            result[0],
        );
        assert!(
            (result[1] - 0.0).abs() < 1e-9,
            "unflipped var should remain 0; got {}",
            result[1],
        );
    }

    #[test]
    fn fixed_integer_shortcut_rejects_invalid_or_cancelled_points() {
        let lp = single_constraint_lp(vec![1., 1.], &[1., 1.], 1., vec![(0., f64::INFINITY); 2]);
        let vars = [0, 1];
        for x in [[0., f64::NAN], [1., f64::INFINITY], [-1., 0.], [1., 1.]] {
            assert!(repair_with_fixed_integers(&lp, &vars, &x, &opts()).is_none());
        }
        let ok = [1., 0.];
        let feasible = repair_with_fixed_integers(&lp, &vars, &ok, &opts()).unwrap();
        assert_eq!(feasible.objective, 1.);
        let expired = SolverOptions {
            deadline: Some(std::time::Instant::now()),
            ..opts()
        };
        assert!(repair_with_fixed_integers(&lp, &vars, &ok, &expired).is_none());
    }

    #[test]
    fn unchanged_projections_reuse_the_optimum_until_perturbation() {
        let lp = LpProblem::new_general(
            vec![1.],
            CscMatrix::identity(1),
            vec![0.5],
            vec![ConstraintType::Eq],
            vec![(0., 1.)],
            None,
        )
        .unwrap();
        PROJECTION_CALLS.with(|calls| calls.borrow_mut().clear());
        let seed = run_feasibility_pump(&lp, &[0], 1e-6, &opts());
        assert!(seed.incumbent.is_none());
        assert_eq!(seed.root.unwrap().solution, [0.5]);
        // The unique relaxation rounds to 1. Five perturbations flip its target to 0.
        let calls = PROJECTION_CALLS.take();
        assert_eq!(
            calls.iter().map(|&(c, _)| c).collect::<Vec<_>>(),
            [-1., 1., -1., 1., -1., 1., -1., 1., -1., 1., -1.]
        );
        assert!(calls.iter().any(|&(_, warm)| warm));
    }
}
