//! Verify candidates before accepting them in the original conic coordinates.
//! scripts/conic_verify.py checks zero equality slack and cone membership of
//! both the reported slack and the slack reconstructed from the primal point.

use super::{cone::Blocks, ConicProblem};
use otspot_num::sparse::CscMatrix;
use twofloat::TwoFloat;

/// A floating-point expansion. TwoSum leaves each lost low word in the
/// expansion, even if later cancellation removes several leading words.
/// Keep the high word inline so exact sums need no allocation per row.
#[derive(Default)]
struct Sum {
    high: f64,
    low: Vec<f64>,
}

impl Sum {
    fn add(&mut self, mut value: f64) {
        if value == 0. {
            return;
        }
        let mut kept = 0;
        for i in 0..self.low.len() {
            let sum = TwoFloat::new_add(value, self.low[i]);
            value = sum.hi();
            if sum.lo() != 0. {
                self.low[kept] = sum.lo();
                kept += 1;
            }
        }
        self.low.truncate(kept);
        let sum = TwoFloat::new_add(value, self.high);
        if sum.lo() != 0. {
            self.low.push(sum.lo());
        }
        self.high = if sum.hi() == 0. {
            self.low.pop().unwrap_or(0.)
        } else {
            sum.hi()
        };
    }

    fn product(&mut self, x: f64, y: f64) {
        let p = TwoFloat::new_mul(x, y);
        self.add(p.lo());
        self.add(p.hi());
    }

    fn products(&mut self, a: &[f64], b: &[f64]) {
        for (&x, &y) in a.iter().zip(b) {
            self.product(x, y);
        }
    }

    fn value(&self) -> f64 {
        self.low.iter().sum::<f64>() + self.high
    }
}

pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = Sum::default();
    sum.products(a, b);
    sum.value()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() / a.abs().max(b.abs()).max(1.) <= tol
}

fn in_cone(blk: &Blocks, v: &[f64], tol: f64, dual: bool) -> bool {
    if !v.iter().all(|a| a.is_finite()) || v[..blk.l].iter().any(|&a| a < -tol) {
        return false;
    }
    blk.extra
        .iter()
        .all(|(r, k)| k.contains(&v[r.clone()], dual, tol))
        && blk.soc_offsets().iter().zip(&blk.soc).all(|(&off, &len)| {
            let tail = v[off + 1..off + len]
                .iter()
                .copied()
                .fold(0_f64, f64::hypot);
            tail <= v[off] || close(tail, v[off], tol)
        })
}

fn residual(matrix: &CscMatrix, rhs: &[f64], x: &[f64]) -> Vec<f64> {
    let mut rows: Vec<_> = rhs
        .iter()
        .map(|&high| Sum {
            high,
            low: Vec::new(),
        })
        .collect();
    for (j, &xj) in x.iter().enumerate() {
        let (indices, values) = matrix.column(j);
        for (&i, &a) in indices.iter().zip(values) {
            rows[i].product(-a, xj);
        }
    }
    rows.into_iter().map(|row| row.value()).collect()
}

pub(super) fn primal_feasible(
    problem: &ConicProblem,
    blk: &Blocks,
    x: &[f64],
    reported: Option<&[f64]>,
    tol: f64,
) -> bool {
    if !x.iter().all(|a| a.is_finite())
        || !residual(&problem.a, &problem.b, x)
            .iter()
            .all(|&r| close(r, 0., tol))
    {
        return false;
    }
    let slack = residual(&problem.g, &problem.h, x);
    in_cone(blk, &slack, tol, false)
        && reported.is_none_or(|s| {
            in_cone(blk, s, tol, false) && slack.iter().zip(s).all(|(&r, &si)| close(r, si, tol))
        })
}

pub(super) fn verified(
    problem: &ConicProblem,
    blk: &Blocks,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    s: &[f64],
    tol: f64,
) -> bool {
    if !primal_feasible(problem, blk, x, Some(s), tol)
        || !in_cone(blk, z, tol, true)
        || !y.iter().all(|a| a.is_finite())
    {
        return false;
    }
    let mut cost_norm = 0.0_f64;
    for (j, &c) in problem.c.iter().enumerate() {
        cost_norm = cost_norm.max(c.abs());
        let mut sum = Sum::default();
        for (matrix, dual) in [(&problem.a, y), (&problem.g, z)] {
            let (indices, values) = matrix.column(j);
            for (&i, &a) in indices.iter().zip(values) {
                sum.product(-a, dual[i]);
            }
        }
        if !close(c, sum.value(), tol) {
            return false;
        }
    }
    let primal = dot(&problem.c, x);
    let mut sum = Sum::default();
    sum.products(&problem.b, y);
    sum.products(&problem.h, z);
    let dual = -sum.value();
    // Require the gap and complementarity both in the supplied units and
    // after normalizing a nonzero cost to unit infinity norm. Taking the
    // smaller denominator avoids scaling tiny costs by their reciprocal.
    let floor = if cost_norm == 0. {
        1.
    } else {
        cost_norm.min(1.)
    };
    let scale = primal.abs().max(dual.abs()).max(floor);
    if !primal.is_finite() || !dual.is_finite() || (primal - dual).abs() / scale > tol {
        return false;
    }
    let mut comp = Sum::default();
    for i in 0..blk.l {
        comp.product(s[i].abs(), z[i].abs());
    }
    for (&off, &len) in blk.soc_offsets().iter().zip(&blk.soc) {
        comp.add(dot(&s[off..off + len], &z[off..off + len]).abs());
    }
    for (r, _) in &blk.extra {
        comp.add(dot(&s[r.clone()], &z[r.clone()]).abs());
    }
    comp.value() / scale <= tol
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conic::ConeSpec;

    #[test]
    fn cancellation_of_two_large_scales_leaves_a_unit_equality_violation() {
        let (a, b) = (2_f64.powi(120), 2_f64.powi(60));
        let mut problem = ConicProblem {
            c: vec![0.; 5],
            a: CscMatrix::from_raw_parts(
                1,
                5,
                (0..=5).collect(),
                vec![0; 5],
                vec![a, b, 1., -b, -a],
            ),
            b: vec![0.],
            g: CscMatrix::new(1, 5),
            h: vec![1.],
            cone: ConeSpec {
                l: 1,
                soc: vec![],
                extra: vec![],
            },
        };
        let blk = Blocks::new(&problem.cone);
        let check = |p: &ConicProblem| verified(p, &blk, &[1.; 5], &[0.], &[0.], &[1.], 1e-6);
        assert!(!check(&problem));
        problem.b[0] = 1.;
        assert!(check(&problem));
    }

    fn lower_bound(cost: f64, bound: f64) -> ConicProblem {
        ConicProblem {
            c: vec![cost],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::from_raw_parts(1, 1, vec![0, 1], vec![0], vec![-1.]),
            h: vec![-bound],
            cone: ConeSpec {
                l: 1,
                soc: vec![],
                extra: vec![],
            },
        }
    }

    #[test]
    fn scaled_cost_keeps_unit_objective_gap_and_complementarity_tests() {
        // min c*x, x >= 1. For z=c the gap in unit costs is x-1 and
        // complementarity in unit costs is s. The primal defect is |x-1-s|.
        let tol = 1e-6_f64;
        for cost in [1., 0.5, 1e-20] {
            let p = lower_bound(cost, 1.);
            let blk = Blocks::new(&p.cone);
            for (gap, slack, expected) in
                [(1.5, 0.75, false), (0.75, 1.5, false), (0.75, 0.75, true)]
            {
                let x = 1. + gap * tol;
                let s = slack * tol;
                assert!((x - 1. - s).abs() < tol);
                assert_eq!(
                    verified(&p, &blk, &[x], &[], &[cost], &[s], tol),
                    expected,
                    "c={cost}, gap={gap}, slack={slack}"
                );
            }
        }
    }

    #[test]
    fn normalizing_a_large_cost_cannot_relax_the_supplied_tolerance() {
        // min 2*x, x >= 0. The gap and complementarity are 2*x, not x.
        let p = lower_bound(2., 0.);
        let blk = Blocks::new(&p.cone);
        let accepts = |x| verified(&p, &blk, &[x], &[], &[2.], &[x], 1e-6);
        assert!(!accepts(0.75e-6));
        assert!(accepts(0.25e-6));
    }

    #[test]
    fn tiny_cost_and_zero_optimum_keep_a_finite_stopping_scale() {
        use crate::conic::{solve_socp, ConicOptions};
        use crate::problem::SolveStatus;
        let opts = ConicOptions {
            tol: 1e-6,
            ..Default::default()
        };
        for cost in [0., 1e-200, 1e-20, 0.5, 1.] {
            for bound in [0., 1e-12, 1.] {
                let res = solve_socp(&lower_bound(cost, bound), &opts);
                assert_eq!(
                    res.status,
                    SolveStatus::Optimal,
                    "c={cost}, bound={bound}, {res:?}"
                );
                assert!(res.x[0] >= bound - opts.tol);
                if cost == 0. {
                    assert_eq!(res.objective, 0.);
                } else {
                    // Undo the cost scale and check both certificates against min x.
                    let dual = res.z[0] / cost;
                    assert!((res.objective / cost - bound).abs() <= opts.tol);
                    assert!((res.x[0] - bound * dual).abs() <= opts.tol);
                    assert!((res.s[0] * dual).abs() <= opts.tol);
                }
            }
        }
    }
}
