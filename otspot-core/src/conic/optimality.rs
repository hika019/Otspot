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

fn in_cone(blk: &Blocks, v: &[f64], tol: f64) -> bool {
    if !v.iter().all(|a| a.is_finite()) || v[..blk.l].iter().any(|&a| a < -tol) {
        return false;
    }
    blk.soc_offsets().iter().zip(&blk.soc).all(|(&off, &len)| {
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
    in_cone(blk, &slack, tol)
        && reported.is_none_or(|s| {
            in_cone(blk, s, tol) && slack.iter().zip(s).all(|(&r, &si)| close(r, si, tol))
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
        || !in_cone(blk, z, tol)
        || !y.iter().all(|a| a.is_finite())
    {
        return false;
    }
    for (j, &c) in problem.c.iter().enumerate() {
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
    if !close(primal, dual, tol) {
        return false;
    }
    let mut comp = Sum::default();
    for i in 0..blk.l {
        comp.product(s[i].abs(), z[i].abs());
    }
    for (&off, &len) in blk.soc_offsets().iter().zip(&blk.soc) {
        comp.add(dot(&s[off..off + len], &z[off..off + len]).abs());
    }
    comp.value() / primal.abs().max(dual.abs()).max(1.) <= tol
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
            cone: ConeSpec { l: 1, soc: vec![] },
        };
        let blk = Blocks::new(&problem.cone);
        let check = |p: &ConicProblem| verified(p, &blk, &[1.; 5], &[0.], &[0.], &[1.], 1e-6);
        assert!(!check(&problem));
        problem.b[0] = 1.;
        assert!(check(&problem));
    }
}
