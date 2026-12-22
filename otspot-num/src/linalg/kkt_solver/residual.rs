//! Symmetric matrix products and true residuals in the original equation.
use super::{CscMatrix, KktError};

/// Sparse symmetric K (上三角 CSC で格納) と x の積 `y = K x`。
///
/// 上三角格納 (i ≤ j のみ非ゼロ) からフルの対称積を計算する。
pub fn matvec_sym_upper(k: &CscMatrix, x: &[f64], y: &mut [f64]) {
    let n = k.nrows;
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(y.len(), n);
    for yi in y.iter_mut() {
        *yi = 0.0;
    }
    for j in 0..n {
        let xj = x[j];
        for k_idx in k.col_ptr[j]..k.col_ptr[j + 1] {
            let i = k.row_ind[k_idx];
            let v = k.values[k_idx];
            if i == j {
                y[j] += v * xj;
            } else {
                // i < j (上三角): K[i, j] = K[j, i] = v なので両方寄与
                y[i] += v * xj;
                y[j] += v * x[i];
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Norm {
    scale: f64,
    unit: f64,
}

impl Norm {
    fn of(v: &[f64]) -> Option<Self> {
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

    fn within(self, rhs: Self, tol: f64) -> bool {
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
    if !sol.iter().all(|v| v.is_finite()) {
        return Err(KktError::DidNotConverge);
    }
    matvec_sym_upper(k, sol, work);
    for (r, b) in work.iter_mut().zip(rhs) {
        *r = b - *r;
    }
    let r = Norm::of(work).ok_or(KktError::DidNotConverge)?;
    if r.within(b, tol) {
        Ok(())
    } else {
        Err(KktError::DidNotConverge)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn symmetric_product_reflects_off_diagonal_entries_and_resets_output() {
        let k = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[2., 1., -1.], 2, 2).unwrap();
        let mut out = [99.; 2];
        matvec_sym_upper(&k, &[1., 2.], &mut out);
        assert_eq!(out, [4., -1.]);
    }
}
