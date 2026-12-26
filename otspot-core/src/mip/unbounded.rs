//! A continuous ray and an integer-feasible point are independent obligations.
//! A rational direction can be scaled by a common denominator to make
//! every integer component integral. No scaled vector needs to be materialized.

use super::{
    branch_bounds, control, session::WorkerModel, ConstraintType, CscMatrix, MipNode, MipStats,
    NodeAction, Relaxation, SearchCtx, SolveStatus, SolverOptions, SolverResult,
};
use crate::problem::LpProblem;
use crate::qp::QpProblem;
use num_bigint::BigInt;
use num_integer::Integer;
use std::collections::BTreeMap;
use std::time::Instant;

pub(super) fn resolve<R: Relaxation>(
    source: &R,
    node: &MipNode,
    ctx: &SearchCtx<'_>,
    node_options: &SolverOptions,
    stats: &mut MipStats,
    res: &mut SolverResult,
) -> Option<NodeAction> {
    let start = Instant::now();
    let mut opts = ctx.shared.clone();
    opts.warm_start = None;
    opts.known_optimal_obj = None;
    opts.warm_start_lp = None;
    opts.warm_start_qp = None;
    opts.recover_warm_start_basis = false;
    let mut check = Check {
        opts,
        spent: 0,
        local: node_options
            .max_iters
            .map(|n| n.saturating_sub(res.iterations as u64)),
    };
    let decision = check.verify(source, node, ctx, res);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    stats.relaxation_time_total_ms += elapsed_ms;
    if node.depth == 0 {
        stats.relaxation_time_root_ms += elapsed_ms;
    } else {
        stats.relaxation_time_desc_ms += elapsed_ms;
    }
    stats.lp_iters_total = stats.lp_iters_total.saturating_add(check.spent);
    if ctx.shared.external_stop_requested() {
        res.status = SolveStatus::Timeout;
        return None;
    }
    if matches!(decision, Ok(Some(_)) | Err(SolveStatus::NumericalError))
        && (check.local.is_some_and(|n| check.spent >= n) || ctx.shared.remaining_work() == Some(0))
    {
        res.status = SolveStatus::MaxIterations;
        return None;
    }
    match decision {
        Ok(None) => None,
        Err(status) => {
            res.status = status;
            None
        }
        Ok(Some((j, value))) => {
            if node.depth >= ctx.cfg.max_depth {
                return Some(NodeAction::OpenLb {
                    node_lb: node.lower_bound,
                    uncertain: true,
                    end_dive: true,
                });
            }
            let (lo, hi) = branch_bounds(&node.var_bounds, j, value);
            Some(node.split(
                j,
                (lo[j], hi[j]),
                node.lower_bound,
                None,
                None,
                Vec::new(),
                true,
            ))
        }
    }
}

struct Check {
    opts: SolverOptions,
    spent: u64,
    local: Option<u64>,
}

impl Check {
    fn solve(
        &mut self,
        solve: impl FnOnce(&SolverOptions) -> SolverResult,
    ) -> Result<Vec<f64>, SolveStatus> {
        if let Some(status) = control::stopped(&self.opts) {
            return Err(status);
        }
        let local = self.local.map(|limit| limit.saturating_sub(self.spent));
        let mut opts = self.opts.clone();
        opts.max_iters = control::limit(&opts, local);
        if opts.max_iters == Some(0) {
            return Err(SolveStatus::MaxIterations);
        }
        let r = solve(&opts);
        self.spent = self.spent.saturating_add(r.iterations as u64);
        match r.status {
            SolveStatus::Optimal => Ok(r.solution),
            SolveStatus::Timeout
            | SolveStatus::ResourceExhausted
            | SolveStatus::MaxIterations
            | SolveStatus::Infeasible => Err(r.status),
            _ => Err(SolveStatus::NumericalError),
        }
    }

    // A fractional Phase I point supplies only a split, never an objective bound.
    fn verify<R: Relaxation>(
        &mut self,
        source: &R,
        node: &MipNode,
        ctx: &SearchCtx<'_>,
        res: &SolverResult,
    ) -> Result<Option<(usize, f64)>, SolveStatus> {
        if let Some(status) = control::stopped(&self.opts) {
            return Err(status);
        }
        let model = source.worker_model();
        let (mut lp, qp) = match &model {
            WorkerModel::Lp(p) => (p.root().clone(), None),
            WorkerModel::Qp(p) => {
                let q = p.root();
                let linear = LpProblem::new_general(
                    q.c.clone(),
                    q.a.clone(),
                    q.b.clone(),
                    q.constraint_types.clone(),
                    q.bounds.clone(),
                    None,
                )
                .map_err(|_| SolveStatus::NumericalError)?;
                (linear, Some(q))
            }
            WorkerModel::Custom => return Err(SolveStatus::NumericalError),
        };
        lp.bounds.copy_from_slice(&node.var_bounds);
        if self.impossible_equality(&lp, qp, ctx.mask) {
            return Err(SolveStatus::Infeasible);
        }
        let cost = std::mem::replace(&mut lp.c, vec![0.; lp.num_vars]);
        lp.obj_offset = 0.;
        let mut x =
            if let Some(q) = qp.filter(|q| q.quadratic_constraints.iter().any(|r| r.nnz() != 0)) {
                let mut phase = q.clone();
                phase.bounds.clone_from(&lp.bounds);
                phase.q = CscMatrix::new(q.num_vars, q.num_vars);
                phase.c.fill(0.);
                phase.obj_offset = 0.;
                self.solve(|o| crate::qp::solve_qp_with(&phase, o))?
            } else {
                self.solve(|o| control::solve_lp(&lp, o))?
            };
        if x.len() != lp.num_vars || x.iter().any(|v| !v.is_finite()) {
            return Err(SolveStatus::NumericalError);
        }
        let split = ctx
            .integer_vars
            .iter()
            .copied()
            .find(|&j| {
                let (l, u) = lp.bounds[j];
                x[j].fract() != 0. && x[j].floor() >= l && x[j].ceil() <= u
            })
            .map(|j| (j, x[j]));
        for &j in ctx.integer_vars {
            x[j] = x[j].round();
        }
        // If no split remains, leave this box unresolved.
        if !self.valid_point(&lp, qp, &x) {
            return split.map(Some).ok_or(SolveStatus::NumericalError);
        }
        lp.c = cost;

        if res
            .ray_certificate
            .as_ref()
            .is_some_and(|cert| self.valid_direction(&lp, qp, &cert.direction))
        {
            return Ok(None);
        }
        let ray = self.recession_model(&lp, qp)?;
        let d = self
            .solve(|o| control::solve_lp(&ray, o))
            .map_err(|s| match s {
                // The homogeneous system contains zero. It cannot certify infeasibility.
                SolveStatus::Infeasible => SolveStatus::NumericalError,
                _ => s,
            })?;
        self.valid_direction(&lp, qp, &d)
            .then_some(None)
            .ok_or(SolveStatus::NumericalError)
    }
}

// Every finite binary64 is an integer multiple of the smallest subnormal.
// Common units let us check signs and exact zeros even after cancellation.
const SCALE: usize = (f64::MANTISSA_DIGITS as i32 - f64::MIN_EXP) as usize;
fn units(x: f64) -> BigInt {
    debug_assert!(x.is_finite());
    let bits = x.abs().to_bits();
    let hidden = 1_u64 << (f64::MANTISSA_DIGITS - 1);
    let exp = bits / hidden;
    let mantissa = bits % hidden + if exp == 0 { 0 } else { hidden };
    let n = BigInt::from(mantissa) << exp.saturating_sub(1);
    if x.is_sign_negative() {
        -n
    } else {
        n
    }
}

// Bound propagation rounds outward to the adjacent float. Consider that
// neighbor as well as the observed phase point when proposing a convergent.
// Both integers must fit the significand, so the division has one rounding.
// This is candidate generation only; every original row is rechecked below.
fn fraction(x: f64) -> Option<(i64, u64)> {
    const EXACT_INTEGER: f64 = (1_u64 << f64::MANTISSA_DIGITS) as f64;
    if x.fract() == 0. {
        return None;
    }
    let mut v = x.abs();
    let (mut prev_p, mut p, mut prev_q, mut q) = (0., 1., 1., 0.);
    loop {
        let a = v.floor();
        (prev_p, p) = (p, a * p + prev_p);
        (prev_q, q) = (q, a * q + prev_q);
        if p > EXACT_INTEGER || q > EXACT_INTEGER {
            return None;
        }
        if (x.abs().next_down()..=x.abs().next_up()).contains(&(p / q)) {
            return (!(q as u64).is_power_of_two()).then_some((p.copysign(x) as i64, q as u64));
        }
        if v.fract() == 0. {
            return None;
        }
        v = v.fract().recip();
    }
}

impl Check {
    // Each value is stored as a numerator over factor * 2^SCALE. Try the
    // binary64 coordinates first. Keep any extra common denominator in one
    // word so unrelated fractions cannot inflate arithmetic without bound.
    fn certify(&self, x: &[f64], test: impl Fn(&[BigInt], u64) -> bool) -> bool {
        let mut values = Vec::with_capacity(x.len());
        for &v in x {
            if self.opts.external_stop_requested() || !v.is_finite() {
                return false;
            }
            values.push(units(v));
        }
        if test(&values, 1) {
            return true;
        }
        let mut factor = 1_u64;
        let mut corrections = Vec::new();
        for (j, &v) in x.iter().enumerate() {
            if self.opts.external_stop_requested() {
                return false;
            }
            if let Some((p, q)) = fraction(v) {
                let Some(next) = factor.checked_mul(q / factor.gcd(&q)) else {
                    return false;
                };
                factor = next;
                corrections.push((j, p, q));
            }
        }
        if corrections.is_empty() {
            return false;
        }
        for v in &mut values {
            if self.opts.external_stop_requested() {
                return false;
            }
            *v *= factor;
        }
        for (j, p, q) in corrections {
            if self.opts.external_stop_requested() {
                return false;
            }
            values[j] = (BigInt::from(p) * (factor / q)) << SCALE;
        }
        test(&values, factor)
    }

    fn valid_point(&self, lp: &LpProblem, qp: Option<&QpProblem>, x: &[f64]) -> bool {
        self.certify(x, |v, factor| self.valid_rows(lp, qp, v, factor, false))
    }

    // A split tree over free integers need not terminate. On a purely integer
    // linear equality the coefficient gcd must divide the right-hand side.
    fn impossible_equality(&self, lp: &LpProblem, qp: Option<&QpProblem>, mask: &[bool]) -> bool {
        let mut divisor = vec![Some(BigInt::ZERO); lp.num_constraints];
        if let Some(q) = qp {
            for (d, row) in divisor.iter_mut().zip(&q.quadratic_constraints) {
                if row.nnz() != 0 {
                    *d = None;
                }
            }
        }
        for (j, &integer) in mask.iter().enumerate() {
            if self.opts.external_stop_requested() {
                return false;
            }
            let (rows, values) = lp.a.column(j);
            for (&i, &a) in rows.iter().zip(values) {
                if a != 0. && lp.constraint_types[i] == ConstraintType::Eq {
                    divisor[i] = divisor[i]
                        .as_ref()
                        .and_then(|d| integer.then(|| d.gcd(&units(a))));
                }
            }
        }
        divisor
            .into_iter()
            .zip(&lp.b)
            .any(|(d, &b)| d.is_some_and(|d| d != BigInt::ZERO && !units(b).is_multiple_of(&d)))
    }

    fn valid_rows(
        &self,
        lp: &LpProblem,
        qp: Option<&QpProblem>,
        x: &[BigInt],
        factor: u64,
        direction: bool,
    ) -> bool {
        let mut lhs = vec![BigInt::ZERO; lp.num_constraints];
        for (j, v) in x.iter().enumerate() {
            if self.opts.external_stop_requested() {
                return false;
            }
            let (l, u) = lp.bounds[j];
            let outside = if direction {
                (l.is_finite() && *v < BigInt::ZERO) || (u.is_finite() && *v > BigInt::ZERO)
            } else {
                (l.is_finite() && *v < units(l) * factor)
                    || (u.is_finite() && *v > units(u) * factor)
            };
            if outside {
                return false;
            }
            if *v != BigInt::ZERO {
                let (rows, coefficients) = lp.a.column(j);
                for (&i, &a) in rows.iter().zip(coefficients) {
                    lhs[i] += units(a) * v;
                }
            }
        }
        lhs.into_iter().enumerate().all(|(i, mut residual)| {
            if self.opts.external_stop_requested() {
                return false;
            }
            if !direction {
                residual -= (units(lp.b[i]) * factor) << SCALE;
                if let Some(row) = qp.and_then(|q| q.quadratic_constraints.get(i)) {
                    residual *= factor;
                    residual <<= SCALE + 1;
                    for &(j, k, a) in &row.triplets {
                        residual += units(a) * &x[j] * &x[k];
                    }
                }
            }
            match lp.constraint_types[i] {
                ConstraintType::Le => residual <= BigInt::ZERO,
                ConstraintType::Ge => residual >= BigInt::ZERO,
                ConstraintType::Eq => residual == BigInt::ZERO,
            }
        })
    }
    // min c'd over the recession cone intersected with the unit box. Qd=0
    // eliminates both quadratic and cross terms for the objective and each row.
    fn recession_model(
        &self,
        lp: &LpProblem,
        qp: Option<&QpProblem>,
    ) -> Result<LpProblem, SolveStatus> {
        let mut ray = lp.clone();
        ray.b.fill(0.);
        for (lb, ub) in &mut ray.bounds {
            *lb = if lb.is_finite() { 0. } else { -1. };
            *ub = if ub.is_finite() { 0. } else { 1. };
        }
        let Some(qp) = qp else { return Ok(ray) };
        if qp.q.nnz() == 0 && qp.quadratic_constraints.iter().all(|q| q.nnz() == 0) {
            return Ok(ray);
        }
        let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for (offset, matrix) in [(0, &qp.a), (lp.num_constraints, &qp.q)] {
            for j in 0..lp.num_vars {
                if self.opts.external_stop_requested() {
                    return Err(SolveStatus::Timeout);
                }
                let (indices, coefficients) = matrix.column(j);
                for (&i, &v) in indices.iter().zip(coefficients) {
                    rows.push(i + offset);
                    cols.push(j);
                    values.push(v);
                }
            }
        }
        let mut m = lp.num_constraints + lp.num_vars;
        for qc in &qp.quadratic_constraints {
            if self.opts.external_stop_requested() {
                return Err(SolveStatus::Timeout);
            }
            let mut touched = BTreeMap::new();
            for &(i, j, v) in &qc.triplets {
                let next = m + touched.len();
                rows.push(*touched.entry(i).or_insert(next));
                cols.push(j);
                values.push(v);
            }
            m += touched.len();
        }
        ray.a = CscMatrix::from_triplets(&rows, &cols, &values, m, lp.num_vars)
            .map_err(|_| SolveStatus::NumericalError)?
            .into();
        ray.num_constraints = m;
        ray.b.resize(m, 0.);
        ray.constraint_types.resize(m, ConstraintType::Eq);
        Ok(ray)
    }

    fn valid_direction(&self, lp: &LpProblem, qp: Option<&QpProblem>, d: &[f64]) -> bool {
        d.len() == lp.num_vars
            && self.certify(d, |v, factor| {
                self.valid_rows(lp, qp, v, factor, true) && self.improves(lp, qp, v)
            })
    }

    fn improves(&self, lp: &LpProblem, qp: Option<&QpProblem>, d: &[BigInt]) -> bool {
        let mut slope = BigInt::ZERO;
        for (&c, v) in lp.c.iter().zip(d) {
            if self.opts.external_stop_requested() {
                return false;
            }
            if c != 0. && *v != BigInt::ZERO {
                slope += units(c) * v;
            }
        }
        if slope >= BigInt::ZERO {
            return false;
        }
        let Some(qp) = qp else { return true };
        // Recheck original entries; the auxiliary CSC can drop small coefficients.
        let mut product = vec![BigInt::ZERO; d.len()];
        for j in 0..d.len() {
            if self.opts.external_stop_requested() {
                return false;
            }
            let (rows, values) = qp.q.column(j);
            for (&i, &a) in rows.iter().zip(values) {
                product[i] += units(a) * &d[j];
                product[j] += units(a) * &d[i];
            }
        }
        product.iter().all(|v| *v == BigInt::ZERO)
            && qp.quadratic_constraints.iter().all(|qc| {
                if self.opts.external_stop_requested() {
                    return false;
                }
                let mut product = BTreeMap::<usize, BigInt>::new();
                for &(i, j, a) in &qc.triplets {
                    *product.entry(i).or_default() += units(a) * &d[j];
                    *product.entry(j).or_default() += units(a) * &d[i];
                }
                product.values().all(|v| *v == BigInt::ZERO)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qp::QcqpMatrix;

    fn check() -> Check {
        Check {
            opts: SolverOptions::default(),
            spent: 0,
            local: None,
        }
    }

    #[test]
    fn integer_ray_exact_signs_survive_cancellation() {
        let a = CscMatrix::from_triplets(&[0, 0, 0], &[0, 1, 2], &[1e16, 1., -1e16], 1, 4).unwrap();
        let mut lp = LpProblem::new(vec![-1.; 4], a, vec![0.]).unwrap();
        let v = [1.; 4];
        let proof = check();
        // The first left-hand side is 1 although a binary64 sum gives 0.
        assert!(!proof.valid_point(&lp, None, &v));
        assert!(!proof.valid_direction(&lp, None, &v));
        lp.constraint_types[0] = ConstraintType::Ge;
        assert!(proof.valid_direction(&lp, None, &v));
        // The slope is exactly zero although a binary64 sum gives -1.
        lp.c = vec![-1e16, 1., 1e16, -1.];
        assert!(!proof.valid_direction(&lp, None, &v));
    }

    #[test]
    fn integer_ray_quadratic_terms_matter() {
        let a = CscMatrix::from_triplets(&[0], &[0], &[2.], 1, 2).unwrap();
        let mut lp = LpProblem::new(vec![-1.; 2], a.clone(), vec![3.]).unwrap();
        lp.constraint_types[0] = ConstraintType::Eq;
        let q = CscMatrix::from_triplets(&[1], &[1], &[2.], 2, 2).unwrap();
        let mut qp = QpProblem::new(
            q,
            lp.c.clone(),
            a,
            lp.b.clone(),
            lp.bounds.clone(),
            lp.constraint_types.clone(),
        )
        .unwrap();
        let mut row = QcqpMatrix::new(2);
        row.triplets.push((0, 0, 2.));
        qp.quadratic_constraints.push(row);
        let proof = check();
        // x² + 2x = 3 admits x=1 despite 2x=3 failing divisibility.
        assert!(!proof.impossible_equality(&lp, Some(&qp), &[true, true]));
        assert!(proof.valid_point(&lp, Some(&qp), &[1., 0.]));
        assert!(!proof.valid_direction(&lp, Some(&qp), &[0., 1.]));
        qp.q = CscMatrix::new(2, 2);
        assert!(proof.valid_direction(&lp, Some(&qp), &[0., 1.]));
        // Positive curvature on y also obstructs escape in the constraint.
        qp.quadratic_constraints[0]
            .triplets
            .push((1, 1, f64::MIN_POSITIVE));
        assert!(!proof.valid_direction(&lp, Some(&qp), &[0., 1.]));
    }

    #[test]
    fn integer_ray_auxiliary_solves_share_budget_and_cancellation() {
        let mut proof = check();
        proof.local = Some(2);
        let step = |o: &SolverOptions| {
            assert_eq!(o.max_iters, Some(2));
            SolverResult {
                status: SolveStatus::Optimal,
                iterations: 2,
                ..Default::default()
            }
        };
        proof.solve(step).unwrap();
        assert_eq!(
            proof.solve(|_| panic!("spent cap")),
            Err(SolveStatus::MaxIterations)
        );
        proof.opts.cancel_flag = Some(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            true,
        )));
        assert_eq!(
            proof.solve(|_| panic!("cancelled")),
            Err(SolveStatus::Timeout)
        );
    }

    #[test]
    fn integer_ray_rational_candidate_rechecks_bounds_and_rows() {
        let proof = check();
        let a = CscMatrix::from_triplets(&[0, 0], &[0, 1], &[3., -1.], 1, 2).unwrap();
        let mut lp = LpProblem::new(vec![0., -1.], a, vec![0.]).unwrap();
        lp.constraint_types[0] = ConstraintType::Eq;
        let v = [1. / 3., 1.];
        assert!(proof.valid_direction(&lp, None, &v));
        assert!(proof.valid_point(&lp, None, &v));
        // The binary64 value rounds down. It satisfies this upper bound but
        // violates the equality. Its rational reconstruction violates the bound.
        lp.bounds[0].1 = v[0];
        assert!(!proof.valid_point(&lp, None, &v));
        assert!(!proof.valid_direction(&lp, None, &v));
        assert_eq!(fraction(-1. / 3.), Some((-1, 3)));
        assert_eq!(fraction((1.0_f64 / 3.).next_down()), Some((1, 3)));
    }
}
