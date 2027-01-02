//! Polish a mapped IPM point on its estimated active face.
//! Every step is tentative until the unregularized original QP passes all checks.

use super::{compute_duality_gap_rel, post_processing, ProblemView, QpProblem, SolverOptions};
use crate::problem::SolverResult;
use crate::qp::certificate::prove_optimal;
use crate::qp::ipm_core::kkt::{build_extended_constraints, collapse_extended_dual};
use crate::qp::kkt_resid::dd_impl;
use crate::qp::postsolve::refine::kkt_iterative::{FaceMode, FaceSystem};
use crate::tolerances::any_nonfinite;
use otspot_num::sparse::CscMatrix;
use twofloat::TwoFloat;

struct WorkingSet {
    a: CscMatrix,
    b: Vec<f64>,
    eq: Vec<bool>,
    active: Vec<bool>,
    x: Vec<f64>,
    y: Vec<f64>,
}

impl WorkingSet {
    fn new(p: &QpProblem, r: &SolverResult) -> Option<Self> {
        let (a, b, m, rows, _, eq) = build_extended_constraints(p);
        if r.solution.len() != p.num_vars
            || r.dual_solution.len() != rows
            || r.bound_duals.len() != m - rows
        {
            return None;
        }
        let x = r.solution.clone();
        // Flipping the Ge rows also converts original duals to the all-Le layout.
        let mut y = collapse_extended_dual(&r.dual_solution, rows, &p.constraint_types);
        y.extend_from_slice(&r.bound_duals);
        if any_nonfinite(&x) || any_nonfinite(&y) {
            return None;
        }
        let ax = dd_impl::ax(&a, &x);
        // The projection y = max(0, y + Ax - b) selects the active branch.
        let active = (0..m)
            .map(|i| eq[i] || y[i] > f64::from(TwoFloat::from(b[i]) - ax[i]))
            .collect();
        Some(Self {
            a,
            b,
            eq,
            active,
            x,
            y,
        })
    }

    fn system(&self, p: &QpProblem, mode: FaceMode, opts: &SolverOptions) -> FaceSystem {
        let mut count = 0;
        let mut idx = vec![None; self.b.len()];
        for (i, &on) in self.active.iter().enumerate() {
            if on {
                idx[i] = Some(count);
                count += 1;
            }
        }
        let mut rows = Vec::new();
        let mut vals = Vec::new();
        let mut ptr = vec![0];
        for j in 0..p.num_vars {
            let (ri, v) = self.a.column(j);
            for (&i, &a) in ri.iter().zip(v) {
                if let Some(r) = idx[i] {
                    rows.push(r);
                    vals.push(a);
                }
            }
            ptr.push(rows.len());
        }
        let a = CscMatrix::from_raw_parts(count, p.num_vars, ptr, rows, vals);
        FaceSystem::new(&p.q, &a, mode, opts)
    }

    fn advance(
        &mut self,
        p: &QpProblem,
        system: &mut FaceSystem,
        opts: &SolverOptions,
        eps: f64,
    ) -> Option<bool> {
        for (y, &on) in self.y.iter_mut().zip(&self.active) {
            if !on {
                *y = 0.;
            }
        }
        let n = p.num_vars;
        let qx = dd_impl::qx(&p.q, &self.x);
        let aty = dd_impl::aty(&self.a, &self.y, n);
        let ax = dd_impl::ax(&self.a, &self.x);
        let mut rhs: Vec<_> = (0..n)
            .map(|j| -f64::from(qx[j] + aty[j] + p.c[j]))
            .collect();
        for (i, &on) in self.active.iter().enumerate() {
            if on {
                rhs.push(f64::from(TwoFloat::from(self.b[i]) - ax[i]));
            }
        }
        if any_nonfinite(&rhs) || opts.external_stop_requested() {
            return None;
        }
        let step = system.solve(&rhs, opts)?;
        if any_nonfinite(&step) {
            return None;
        }

        // Move only as far as the first blocking inactive inequality.
        let ad = dd_impl::ax(&self.a, &step[..n]);
        let mut alpha = 1.;
        let mut blockers = Vec::new();
        for (i, &on) in self.active.iter().enumerate() {
            if on {
                continue;
            }
            let slack = f64::from(TwoFloat::from(self.b[i]) - ax[i]);
            let change = f64::from(ad[i]);
            if change > 0. && change - slack > eps * (1. + self.b[i].abs()) {
                let ratio = slack.max(0.) / change;
                if ratio < alpha {
                    alpha = ratio;
                    blockers.clear();
                }
                if ratio == alpha && alpha < 1. {
                    blockers.push(i);
                }
            }
        }
        for (v, &dv) in self.x.iter_mut().zip(&step) {
            *v += alpha * dv;
        }
        if !blockers.is_empty() {
            // A tie is one boundary event, including simultaneous zero steps.
            for i in blockers {
                self.active[i] = true;
            }
            return Some(true);
        }
        let mut k = n;
        for (i, &on) in self.active.iter().enumerate() {
            if on {
                self.y[i] += step[k];
                k += 1;
            }
        }
        Some(false)
    }

    fn candidate(&self, p: &QpProblem) -> SolverResult {
        let mut x = self.x.clone();
        for (v, &(lb, ub)) in x.iter_mut().zip(&p.bounds) {
            *v = v.clamp(lb, ub);
        }
        let mut y = self.y.clone();
        for (v, &eq) in y.iter_mut().zip(&self.eq) {
            if !eq {
                *v = v.max(0.);
            }
        }
        let z = y.split_off(p.num_constraints);
        SolverResult {
            solution: x,
            dual_solution: collapse_extended_dual(&y, p.num_constraints, &p.constraint_types),
            bound_duals: z,
            ..Default::default()
        }
    }

    fn release(&mut self) -> bool {
        let worst = (0..self.b.len())
            .filter(|&i| !self.eq[i] && self.y[i] < 0.)
            .min_by(|&i, &j| self.y[i].total_cmp(&self.y[j]));
        if let Some(i) = worst {
            self.active[i] = false;
            self.y[i] = 0.;
            return true;
        }
        false
    }
}

// A sub-ulp slack can still fail complementarity after multiplication by
// a large dual. Re-round dependent coordinates together, in row order.
fn reround(p: &QpProblem, r: &mut SolverResult, eps: f64, opts: &SolverOptions) -> bool {
    // Homogeneous rows can amplify a roundoff-size slack without
    // a corresponding b term in the componentwise denominator.
    let ax = dd_impl::ax(&p.a, &r.solution);
    if !ax
        .iter()
        .zip(&r.dual_solution)
        .zip(&p.b)
        .any(|((&a, &y), &b)| b == 0. && f64::from(a).abs() * y.abs() > eps)
    {
        return false;
    }
    let at = p.a.transpose();
    let mut locked = vec![false; p.num_vars];
    let mut changed = false;
    for (i, &dual) in r.dual_solution.iter().enumerate() {
        if opts.external_stop_requested() {
            return false;
        }
        if dual == 0. || p.b[i] != 0. {
            continue;
        }
        let (cols, values) = at.column(i);
        let Some((&j, &pivot)) = cols.last().zip(values.last()) else {
            continue;
        };
        if locked[j] || pivot == 0. {
            continue;
        }
        let mut sum = TwoFloat::from(0.);
        let mut norm = 0.;
        for (&col, &v) in cols.iter().zip(values) {
            let term = TwoFloat::new_mul(v, r.solution[col]);
            norm += f64::from(term).abs();
            if col != j {
                sum += term;
            }
        }
        // Continue down the same triangular chain even through small
        // multipliers, which otherwise inherit the previous row's shift.
        if dual.abs() * norm * f64::EPSILON <= eps && !cols.iter().any(|&col| locked[col]) {
            continue;
        }
        let value = f64::from(-sum / pivot);
        let (lo, hi) = p.bounds[j];
        if value.is_finite() && value >= lo && value <= hi {
            changed |= value != r.solution[j];
            r.solution[j] = value;
            for &col in cols {
                locked[col] = true;
            }
        }
    }
    changed
}

// A candidate must reproduce primal feasibility with the public f64
// matrix product too. Allow for rounding proportional to each activity.
fn reported_feasibility(p: &QpProblem, x: &[f64]) -> f64 {
    use crate::problem::ConstraintType;
    let Ok(ax) = p.a.mat_vec_mul(x) else {
        return f64::INFINITY;
    };
    let mut worst = 0.0_f64;
    for ((a, &b), &kind) in ax.into_iter().zip(&p.b).zip(&p.constraint_types) {
        if !a.is_finite() {
            return f64::INFINITY;
        }
        let violation = match kind {
            ConstraintType::Eq => (a - b).abs(),
            ConstraintType::Le => (a - b).max(0.),
            ConstraintType::Ge => (b - a).max(0.),
        };
        let error = (violation + a.abs() * f64::EPSILON) / (1. + a.abs() + b.abs());
        worst = worst.max(error);
    }
    worst
}

fn score(p: &QpProblem, r: &SolverResult, eps: f64) -> f64 {
    match prove_optimal(
        &ProblemView::from_problem(p),
        &r.solution,
        &r.dual_solution,
        &r.bound_duals,
        compute_duality_gap_rel(p, r),
        eps,
    ) {
        Ok(_) => {
            let native = reported_feasibility(p, &r.solution);
            if native <= eps {
                0.
            } else {
                native
            }
        }
        Err(f) => {
            let l2 = if f.failing_conditions.contains(&"primal_feasibility_l2") {
                crate::qp::ipm_solver::kkt::primal_residual_l2_rel(
                    &ProblemView::from_problem(p),
                    &r.solution,
                )
            } else {
                0.
            };
            f.stationarity_rel
                .max(l2)
                .max(f.primal_residual_rel)
                .max(f.bound_violation)
                .max(f.complementarity_rel)
                .max(f.dual_sign_violation)
                .max(f.duality_gap_rel)
                .max(eps)
        }
    }
}

fn correct(
    p: &QpProblem,
    r: &SolverResult,
    opts: &SolverOptions,
    eps: f64,
) -> Option<SolverResult> {
    let mut ws = WorkingSet::new(p, r)?;
    let mut previous = f64::INFINITY;
    let mut blocked_error = None;
    let mut system = ws.system(p, FaceMode::default(), opts);
    let mut checkpoint = ws.active.clone();
    let mut pivots = 0usize;
    for _ in 0..post_processing::KRYLOV_MAX_ITERS {
        if opts.external_stop_requested() {
            return None;
        }
        let blocked = ws.advance(p, &mut system, opts, eps)?;
        if opts.external_stop_requested() {
            return None;
        }
        let mut trial = ws.candidate(p);
        let error = score(p, &trial, eps);
        if error == 0. {
            return Some(trial);
        }
        if blocked {
            // Consecutive boundary pivots can leave the same KKT violation
            // untouched even though the active sets differ.
            if blocked_error == Some(error) {
                return None;
            }
            blocked_error = Some(error);
        } else {
            blocked_error = None;
            if reround(p, &mut trial, eps, opts) && score(p, &trial, eps) == 0. {
                return Some(trial);
            }
            if !ws.release() {
                if !error.is_finite()
                    || (previous.is_finite()
                        && post_processing::refit_progress_stalled(previous, error))
                {
                    return None;
                }
                previous = error;
                continue;
            }
        }
        // Brent's cycle detector for degenerate working-set pivots.
        pivots += 1;
        if ws.active == checkpoint {
            return None;
        }
        if pivots.is_power_of_two() {
            checkpoint.clone_from(&ws.active);
        }
        let mode = system.mode();
        drop(system);
        system = ws.system(p, mode, opts);
        previous = f64::INFINITY;
    }
    None
}

// A fixed equality face uses saddle refinement for nearly flat directions.
pub(super) fn variable_face(p: &QpProblem) -> bool {
    p.constraint_types
        .iter()
        .any(|ct| *ct != crate::problem::ConstraintType::Eq)
        || p.bounds
            .iter()
            .any(|&(lo, hi)| lo.is_finite() || hi.is_finite())
}

pub(super) fn certified(p: &QpProblem, r: &SolverResult, eps: f64) -> bool {
    score(p, r, eps) == 0.
}

pub(super) fn polish(p: &QpProblem, r: &mut SolverResult, opts: &SolverOptions, eps: f64) -> bool {
    if opts.external_stop_requested() {
        return false;
    }
    if certified(p, r, eps) {
        return true;
    }
    let Some(trial) = correct(p, r, opts, eps) else {
        return false;
    };
    if opts.external_stop_requested() {
        return false;
    }
    r.solution = trial.solution;
    r.dual_solution = trial.dual_solution;
    r.bound_duals = trial.bound_duals;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::ConstraintType;
    use otspot_num::sparse::CscMatrix;

    #[test]
    fn releases_lower_bound_then_stops_at_upper() {
        // f = (x - 3)^2 / 2 + const, 0 <= x <= 2. The initial z suggests
        // the wrong face. The unconstrained minimum lies beyond the box.
        let unit = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let p = QpProblem::new(
            unit.clone(),
            vec![-3.],
            unit,
            vec![-1.],
            vec![(0., 2.)],
            vec![ConstraintType::Ge],
        )
        .unwrap();
        let mut r = SolverResult {
            solution: vec![0.2],
            dual_solution: vec![0.],
            bound_duals: vec![0.3, 0.],
            ..Default::default()
        };
        assert!(polish(&p, &mut r, &crate::qp::test_options(), 1e-8));
        assert!((r.solution[0] - 2.).abs() < 1e-8);
        assert!((r.bound_duals[1] - 1.).abs() < 1e-8);
        assert_eq!(r.bound_duals[0], 0.);
    }

    #[test]
    fn original_ge_sign_and_transactional_failure() {
        // min x²/2, x >= 2 needs y = -2. Adding x <= 1 is infeasible.
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.], 1, 1).unwrap();
        let mut p = QpProblem::new(
            q.clone(),
            vec![0.],
            q,
            vec![2.],
            vec![(f64::NEG_INFINITY, f64::INFINITY)],
            vec![ConstraintType::Ge],
        )
        .unwrap();
        let mut r = SolverResult {
            solution: vec![2.1],
            dual_solution: vec![-2.1],
            ..Default::default()
        };
        assert!(polish(&p, &mut r, &crate::qp::test_options(), 1e-8));
        assert!((r.solution[0] - 2.).abs() < 1e-8);
        assert!((r.dual_solution[0] + 2.).abs() < 1e-8);
        p.bounds[0].1 = 1.;
        r.bound_duals = vec![0.];
        let before = r.clone();
        assert!(!polish(&p, &mut r, &crate::qp::test_options(), 1e-8));
        assert_eq!(r.solution, before.solution);
        assert_eq!(r.dual_solution, before.dual_solution);
        assert_eq!(r.bound_duals, before.bound_duals);
    }

    #[test]
    fn homogeneous_chain_rerounds_without_moving_earlier_pivots() {
        let q = CscMatrix::from_triplets(&[0], &[0], &[1.], 4, 4).unwrap();
        let a = CscMatrix::from_triplets(
            &[0, 0, 0, 1, 1, 1],
            &[0, 1, 2, 1, 2, 3],
            &[1., -2., 1., 1., -2., 1.],
            2,
            4,
        )
        .unwrap();
        let p = QpProblem::new_all_le(q, vec![0.; 4], a, vec![0.; 2], vec![(0., 5.); 4]).unwrap();
        let mut r = SolverResult {
            solution: vec![1., 2., 3_f64.next_up(), 4.],
            dual_solution: vec![1e11, 1.],
            ..Default::default()
        };
        assert!(reround(&p, &mut r, 1e-6, &crate::qp::test_options()));
        assert_eq!(r.solution, vec![1., 2., 3., 4.]);
    }

    #[test]
    fn tied_blockers_enter_together_at_zero_step() {
        // min (x² + y²)/2 - x - y at the corner x <= 0, y <= 0.
        let q = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1., 1.], 2, 2).unwrap();
        let p = QpProblem::new_all_le(
            q.clone(),
            vec![-1.; 2],
            q,
            vec![0.; 2],
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
        )
        .unwrap();
        let r = SolverResult {
            solution: vec![0.; 2],
            dual_solution: vec![0.; 2],
            ..Default::default()
        };
        let opts = crate::qp::test_options();
        let mut ws = WorkingSet::new(&p, &r).unwrap();
        let mut system = ws.system(&p, FaceMode::default(), &opts);
        assert_eq!(ws.advance(&p, &mut system, &opts, 1e-8), Some(true));
        assert_eq!(ws.active, vec![true, true]);
        assert_eq!(ws.x, vec![0.; 2]);
    }
}
