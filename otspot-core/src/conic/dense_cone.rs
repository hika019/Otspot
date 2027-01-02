//! Dense scaling blocks of the product cone. Symmetric matrices use svec,
//! so Euclidean inner products equal matrix trace inner products.
use faer::{Mat, Side};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// A cone following the second-order blocks in a conic program.
pub enum ConeBlock {
    /// CBF order `(t, y, x)`, the closure of `t >= y exp(x/y), y > 0`.
    Exponential,
    /// PSD matrix of the given order. Pack the lower triangle row by row,
    /// multiplying off-diagonal entries by sqrt(2).
    Psd(usize),
}

impl ConeBlock {
    /// Number of rows, or `None` for an invalid order or overflow.
    pub fn dim(self) -> Option<usize> {
        match self {
            Self::Exponential => Some(3),
            Self::Psd(0) => None,
            Self::Psd(n) => Some(n.checked_mul(n.checked_add(1)?)? / 2),
        }
    }
    pub(super) fn degree(self) -> usize {
        match self {
            Self::Exponential => 3,
            Self::Psd(n) => n,
        }
    }
    pub(super) fn start(self, s: &mut [f64], z: &mut [f64]) {
        match self {
            Self::Exponential => {
                // z is interior to K*, s = -grad F*(z).
                z.copy_from_slice(&[1., 0., -1.]);
                s.copy_from_slice(&[2., 1., -1.]);
            }
            Self::Psd(n) => {
                for i in 0..n {
                    s[index(i, i)] = 1.;
                    z[index(i, i)] = 1.;
                }
            }
        }
    }
    pub(super) fn contains(self, v: &[f64], dual: bool, tol: f64) -> bool {
        if !v.iter().all(|a| a.is_finite()) {
            return false;
        }
        match self {
            Self::Exponential => {
                let (t, y, x) = if dual {
                    (v[0], -v[2], v[2] - v[1])
                } else {
                    (v[0], v[1], v[2])
                };
                if t < -tol || y < -tol {
                    return false;
                }
                if y <= 0. {
                    return x <= tol;
                }
                let upper = t + tol;
                upper > 0. && x <= y * (upper.ln() - y.ln()) + tol
            }
            Self::Psd(n) => {
                let a = unpack(v, n);
                if tol == 0. {
                    return a.llt(Side::Lower).is_ok();
                }
                a.self_adjoint_eigenvalues(Side::Lower)
                    .is_ok_and(|eig| eig.iter().all(|&l| l >= -tol))
            }
        }
    }
    pub(super) fn step(self, v: &[f64], dv: &[f64], dual: bool, cap: f64) -> f64 {
        let mut point = vec![0.; v.len()];
        let mut interior = |a: f64| {
            for ((p, x), dx) in point.iter_mut().zip(v).zip(dv) {
                *p = a.mul_add(*dx, *x);
            }
            match self {
                Self::Exponential => {
                    let (t, y, x) = if dual {
                        (point[0], -point[2], point[2] - point[1])
                    } else {
                        (point[0], point[1], point[2])
                    };
                    t > 0. && y > 0. && x < y * (t.ln() - y.ln())
                }
                Self::Psd(_) => self.contains(&point, dual, 0.),
            }
        };
        if interior(cap) {
            return cap;
        }
        let mut lo = 0.;
        let mut hi = cap;
        // Stop when the safe step is known to within roundoff of the damping.
        while hi - lo > f64::EPSILON.sqrt() * hi {
            let mid = f64::midpoint(hi, lo);
            if mid == lo || mid == hi {
                break;
            }
            if interior(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

fn index(i: usize, j: usize) -> usize {
    i.max(j) * (i.max(j) + 1) / 2 + i.min(j)
}
fn weight(i: usize, j: usize) -> f64 {
    if i == j {
        1.
    } else {
        std::f64::consts::SQRT_2
    }
}
fn unpack(v: &[f64], n: usize) -> Mat<f64> {
    Mat::from_fn(n, n, |i, j| v[index(i, j)] / weight(i, j))
}
fn pack(m: &Mat<f64>, out: &mut [f64]) {
    for i in 0..m.nrows() {
        for j in 0..=i {
            out[index(i, j)] = weight(i, j) * m[(i, j)].midpoint(m[(j, i)]);
        }
    }
}

pub(super) enum Scale {
    Exp {
        h: Mat<f64>,
        gradient: [f64; 3],
    },
    Psd {
        r: Mat<f64>,
        inv: Mat<f64>,
        lambda: Vec<f64>,
        w: Mat<f64>,
    },
}
impl Scale {
    pub(super) fn new(kind: ConeBlock, s: &[f64], z: &[f64]) -> Option<Self> {
        match kind {
            ConeBlock::Exponential => Self::exp(s, z),
            ConeBlock::Psd(n) => {
                let ls = unpack(s, n).llt(Side::Lower).ok()?;
                let lz = unpack(z, n).llt(Side::Lower).ok()?;
                // R^-1 S R^-T = R^T Z R = diag(lambda).
                let svd = (lz.L().transpose() * ls.L()).svd().ok()?;
                let lambda: Vec<_> = (0..n).map(|i| svd.S()[i]).collect();
                if lambda.iter().any(|v| !v.is_finite() || *v <= 0.) {
                    return None;
                }
                let mut r = ls.L() * svd.V();
                let mut inv = svd.U().transpose() * lz.L().transpose();
                for i in 0..n {
                    for j in 0..n {
                        r[(j, i)] /= lambda[i].sqrt();
                        inv[(i, j)] /= lambda[i].sqrt();
                    }
                }
                let w = &r * r.transpose();
                Some(Self::Psd { r, inv, lambda, w })
            }
        }
    }
    fn exp(s: &[f64], z: &[f64]) -> Option<Self> {
        // Dual logarithmically homogeneous barrier -ln(t a q),
        // q = b + a(1 + ln(t/a)), z=(t,b,-a).
        let (t, b, a) = (z[0], z[1], -z[2]);
        let log = t.ln() - a.ln();
        let q = b + a * (1. + log);
        if !(q > 0. && t > 0. && a > 0.) {
            return None;
        }
        let dq = [a / t, 1., -log];
        let gradient = [-1. / t - dq[0] / q, -1. / q, 1. / a - dq[2] / q];
        let d = [a.sqrt() / t, 0., 1. / a.sqrt()];
        let sz = super::optimality::dot(s, z);
        if sz <= 0. {
            return None;
        }
        // Two secants: H z = s and H z_shadow = -grad F*(z).
        // On their orthogonal complement retain the dual Hessian metric.
        let mu = sz / 3.;
        let shadow = dual_point(s)?.map(|v| mu * v);
        let delta: [f64; 3] = std::array::from_fn(|i| (-mu).mul_add(gradient[i], -s[i]));
        let den = super::optimality::dot(&delta, &shadow);
        // Project the Hessian using its Gram factors. Direct rank downdates
        // subtract terms of order 1/q² as the barrier slack q vanishes.
        let u = shadow[0] / t;
        let v = -shadow[2] / a;
        let w = super::optimality::dot(&shadow, &dq) / q;
        let norm =
            ((u - v).powi(2) + (u - w).powi(2) + (v - w).powi(2)) / 3. + (a / q) * (u - v).powi(2);
        let h = if den > mu * f64::EPSILON.sqrt() && norm > 0. {
            // det(F*'') = (1+2a/q)/(taq)^2. The projected metric has rank one.
            let normal: [f64; 3] = std::array::from_fn(|i| {
                let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                super::optimality::dot(&[z[j], -z[k]], &[shadow[k], shadow[j]]) / t / a / q
            });
            let coeff = mu * (1. + 2. * a / q) / (3. * norm);
            Mat::from_fn(3, 3, |i, j| {
                s[i] * s[j] / sz + delta[i] * delta[j] / den + coeff * normal[i] * normal[j]
            })
        } else {
            // At centrality the two secants are parallel.
            Mat::from_fn(3, 3, |i, j| {
                let diag = match (i, j) {
                    (0, 0) => 1. / (t * t),
                    (2, 2) => 1. / (a * a),
                    _ => 0.,
                };
                mu * (diag + dq[i] * dq[j] / (q * q) + d[i] * d[j] / q)
            })
        };
        Some(Self::Exp { h, gradient })
    }
    pub(super) fn emit(&self, emit: &mut impl FnMut(f64)) {
        match self {
            Self::Exp { h, .. } => {
                for j in 0..3 {
                    for i in 0..=j {
                        emit(-h[(i, j)]);
                    }
                }
            }
            Self::Psd { w, .. } => {
                // svec basis entries of D -> W D W.
                for i in 0..w.nrows() {
                    for j in 0..=i {
                        for k in 0..=i {
                            for l in 0..=if k == i { j } else { k } {
                                let a = w[(i, k)] * w[(j, l)] + w[(i, l)] * w[(j, k)];
                                emit(-0.5 * weight(i, j) * weight(k, l) * a);
                            }
                        }
                    }
                }
            }
        }
    }
    pub(super) fn correct(&self, s: &[f64], ds: &[f64], dz: &[f64], mu: f64, out: &mut [f64]) {
        match self {
            Self::Exp { gradient, .. } => {
                for i in 0..3 {
                    out[i] = -s[i] - mu * gradient[i];
                }
            }
            Self::Psd { r, inv, lambda, .. } => {
                let n = lambda.len();
                let a = inv * unpack(ds, n) * inv.transpose();
                let b = r.transpose() * unpack(dz, n) * r;
                let ab = &a * &b;
                let target = Mat::from_fn(n, n, |i, j| {
                    let center = if i == j { mu } else { 0. };
                    (2. * center - ab[(i, j)] - ab[(j, i)]) / (lambda[i] + lambda[j])
                });
                pack(&(r * target * r.transpose()), out);
                for (v, si) in out.iter_mut().zip(s) {
                    *v -= si;
                }
            }
        }
    }
}

// Invert -grad F* at a primal interior point. The scalar equation
// u + log(1+u) = log(t/y)-x/y has derivative between one and two.
fn dual_point(s: &[f64]) -> Option<[f64; 3]> {
    let (t, y, x) = (s[0], s[1], s[2]);
    let gap = t.ln() - y.ln() - x / y;
    if !(gap > 0. && y > 0. && t > 0.) {
        return None;
    }
    let mut u = gap / 2.;
    loop {
        let step = (u + u.ln_1p() - gap) / (1. + (1. + u).recip());
        if step >= 0. || u - step == u || !step.is_finite() {
            break;
        }
        u -= step;
    }
    let a = 1. / (y * u);
    let z = (1. + u.recip()) / t;
    Some([z, 1. / y - a * (1. + z.ln() - a.ln()), -a])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conic::{cone::Blocks, optimality::verified, ConeSpec, ConicProblem};
    use otspot_num::sparse::CscMatrix;

    #[test]
    fn exposed_exponential_face_and_dual_are_distinct() {
        let block = ConeBlock::Exponential;
        // Supporting normal to t=exp(x) at x=1.
        let e = std::f64::consts::E;
        let s = [e, 1., 1.];
        let z = [1., 0., -e];
        assert!(block.contains(&s, false, 1e-9));
        assert!(!block.contains(&s, true, 1e-9));
        assert!(block.contains(&z, true, 1e-9));
        assert!(!block.contains(&[1., 0., -3.], true, 1e-9));
        assert!(block.contains(&[0., 0., -1.], false, 1e-9));
        assert!(!block.contains(&[0., 0., 1.], false, 1e-9));
        assert!(block.contains(&[0., 1., 0.], true, 1e-9));
        assert!(!block.contains(&[0., -1., 0.], true, 1e-9));
    }

    #[test]
    fn original_certificate_checks_dual_membership_even_with_zero_gap() {
        let problem = ConicProblem {
            c: vec![0.],
            a: CscMatrix::new(0, 1),
            b: vec![],
            g: CscMatrix::new(6, 1),
            h: vec![0.; 6],
            cone: ConeSpec {
                extra: vec![ConeBlock::Exponential, ConeBlock::Psd(2)],
                ..Default::default()
            },
        };
        let check = |z: &[f64]| {
            verified(
                &problem,
                &Blocks::new(&problem.cone),
                &[0.],
                &[],
                z,
                &problem.h,
                1e-9,
            )
        };
        assert!(check(&[1., 0., -1., 1., std::f64::consts::SQRT_2, 1.]));
        assert!(!check(&[1., 0., -3., 1., 0., 1.]));
        assert!(!check(&[1., 0., -1., 1., 2., 1.]));
    }

    #[test]
    fn dense_scaling_maps_dual_to_primal() {
        let s = [2., 0.25, 0.4];
        let z = [1., 0.5, -0.75];
        for (kind, z) in [
            (ConeBlock::Exponential, z),
            (ConeBlock::Psd(2), [2., -0.5, 1.]),
        ] {
            let scale = Scale::new(kind, &s, &z).unwrap();
            let mut packed = vec![];
            scale.emit(&mut |v| packed.push(-v));
            for (i, &si) in s.iter().enumerate() {
                let lhs: f64 = (0..3).map(|j| packed[index(i, j)] * z[j]).sum();
                assert!((lhs - si).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn dense_triangle_respects_the_parent_memory_lease() {
        let block = Blocks::new(&ConeSpec {
            extra: vec![ConeBlock::Psd(5)],
            ..Default::default()
        });
        let short = otspot_num::SolveContext::root(
            otspot_num::ScopeBudget::new().with_memory_limit_bytes(1),
        );
        assert!(matches!(
            block.reserve_dense(&short),
            Err(crate::problem::SolveStatus::ResourceExhausted)
        ));
        assert_eq!(short.memory_used_bytes(), 0);
    }
}
