//! True residual checks in the original equation, independent of preconditioning.
use super::{CscMatrix, KktError};
use crate::linalg::minres::matvec_sym_upper;

#[derive(Clone, Copy)]
pub(crate) struct Norm {
    scale: f64,
    unit: f64,
}

impl Norm {
    pub(crate) fn of(v: &[f64]) -> Option<Self> {
        let mut scale = 0.0_f64;
        for &x in v {
            if !x.is_finite() {
                return None;
            }
            scale = scale.max(x.abs());
        }
        let unit = if scale == 0. {
            0.
        } else {
            v.iter().map(|x| (x / scale).powi(2)).sum::<f64>().sqrt()
        };
        Some(Self { scale, unit })
    }

    pub(crate) fn value(self) -> f64 {
        self.scale * self.unit
    }

    pub(crate) fn within(self, rhs: Self, tol: f64) -> bool {
        if !tol.is_finite() || tol < 0. {
            return false;
        }
        if self.scale == 0. {
            return true;
        }
        if rhs.scale == 0. || tol == 0. {
            return false;
        }
        let scale = self.scale.max(rhs.scale);
        (self.scale / scale) * self.unit <= tol * ((rhs.scale / scale) * rhs.unit)
    }
}

pub(crate) fn measure(
    mut matvec: impl FnMut(&[f64], &mut [f64]),
    rhs: &[f64],
    sol: &[f64],
    work: &mut [f64],
) -> Option<Norm> {
    if !sol.iter().all(|v| v.is_finite()) {
        return None;
    }
    matvec(sol, work);
    for (r, b) in work.iter_mut().zip(rhs) {
        *r = b - *r;
    }
    Norm::of(work)
}

/// Compute `rhs - K sol` into caller-owned scratch and check its 2-norm
/// against `tol * ||rhs||₂`. K uses symmetric upper CSC storage.
pub fn verify(
    k: &CscMatrix,
    rhs: &[f64],
    sol: &[f64],
    tol: f64,
    work: &mut [f64],
) -> Result<(), KktError> {
    let n = k.nrows();
    if k.ncols() != n || rhs.len() != n || sol.len() != n || work.len() != n {
        return Err(KktError::DidNotConverge);
    }
    let b = Norm::of(rhs).ok_or(KktError::DidNotConverge)?;
    let r = measure(|x, y| matvec_sym_upper(k, x, y), rhs, sol, work)
        .ok_or(KktError::DidNotConverge)?;
    if r.within(b, tol) {
        Ok(())
    } else {
        Err(KktError::DidNotConverge)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::kkt_solver::{KktSolver, PreconditionedMinres};

    #[test]
    fn original_equation_rejects_regularized_solution() {
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1., -1.], 2, 2).unwrap();
        let mut r = [0.; 2];
        assert!(matches!(
            verify(&k, &[1., 1.], &[0.5, -1.], 1e-6, &mut r),
            Err(KktError::DidNotConverge)
        ));
        assert_eq!(r, [0.5, 0.]);
        assert!(verify(&k, &[1., 1.], &[1., -1.], 0., &mut r).is_ok());
    }

    #[test]
    fn true_residual_resists_norm_underflow_overflow_and_nonfinite_inputs() {
        let k = CscMatrix::from_triplets(&[0, 1], &[0, 1], &[1., 1.], 2, 2).unwrap();
        for value in [f64::from_bits(1), f64::MAX] {
            let b = [value; 2];
            assert!(verify(&k, &b, &[0.; 2], 1e-6, &mut [0.; 2]).is_err());
            assert!(verify(&k, &b, &b, 1e-6, &mut [0.; 2]).is_ok());
        }
        assert!(verify(&k, &[0.; 2], &[0., f64::NAN], 1e-6, &mut [0.; 2]).is_err());
        assert!(verify(&k, &[0., f64::INFINITY], &[0.; 2], 1e-6, &mut [0.; 2]).is_err());
    }

    #[test]
    fn last_refinement_can_recover_from_iteration_limit() {
        // b = e0, K = [[1, 1/2], [1/2, 1]]. One step gives x=(.8,0),
        // r=(.2,-.4). A second one-step solve gives final r=(.2,0).
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[1., 0.5, 1.], 2, 2).unwrap();
        let mut solver = PreconditionedMinres::new_inexact(k, 0.25, 1);
        solver.max_iter = 1;
        let mut x = [0.; 2];
        solver.solve(&[1., 0.], &mut x, None).unwrap();
        assert!((1. - x[0] - 0.5 * x[1]).abs() <= 0.25);
        assert!((0.5 * x[0] + x[1]).abs() < 1e-14);
    }
}
