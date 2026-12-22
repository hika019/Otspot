//! A factor can outlive or be reused after its input CSC is updated.
use super::{
    kkt_solver::{residual::verify, KktError},
    ldl::check_ldl_stop,
};
use crate::{sparse::CscMatrix, MemoryLease, ScopeBudget, SolveContext, StopReason};
use std::{sync::Mutex, time::Instant};

/// Gross breakdown threshold used by the QP and conic health probes.
/// The IPM may refine a direction further before applying its own acceptance test.
pub const DIRECT_REL_TOL: f64 = 1e-3;

pub(super) fn check_dimensions(k: &CscMatrix, rhs: &[f64], sol: &[f64]) -> Result<(), KktError> {
    if k.nrows() != k.ncols() || k.nrows() != rhs.len() || rhs.len() != sol.len() {
        return Err(KktError::SingularOrIndefinite);
    }
    Ok(())
}

pub(super) fn check(deadline: Option<Instant>, ctx: Option<&SolveContext>) -> Result<(), KktError> {
    check_ldl_stop(deadline, ctx).map_err(|_| KktError::DeadlineExceeded)
}

pub(super) fn reserve(
    ctx: Option<&SolveContext>,
    bytes: usize,
) -> Result<Option<MemoryLease>, KktError> {
    ctx.map(|c| {
        c.child(ScopeBudget::new())
            .try_reserve_memory(bytes)
            .map_err(|reason| match reason {
                StopReason::MemoryBudgetExceeded => KktError::WouldExceedMemory,
                _ => KktError::DeadlineExceeded,
            })
    })
    .transpose()
}

/// Original operator and reusable residual vector for a transformed solve.
pub struct Verification {
    matrix: CscMatrix,
    work: Mutex<Vec<f64>>,
    concurrent_bytes: usize,
    pub(super) ctx: Option<SolveContext>,
    _lease: Option<MemoryLease>,
}

impl Verification {
    pub(super) fn unbudgeted(matrix: CscMatrix) -> Box<Self> {
        let n = matrix.nrows();
        Box::new(Self {
            matrix,
            work: Mutex::new(vec![0.; n]),
            concurrent_bytes: 0,
            ctx: None,
            _lease: None,
        })
    }

    /// Retain an unscaled operator for validating a scaled solve.
    pub fn original(k: &CscMatrix, ctx: &SolveContext) -> Result<Box<Self>, KktError> {
        Self::new(k, Some(ctx), 0)
    }
    pub(super) fn new(
        k: &CscMatrix,
        ctx: Option<&SolveContext>,
        extra_solve: usize,
    ) -> Result<Box<Self>, KktError> {
        let work = k
            .nrows()
            .checked_mul(size_of::<f64>())
            .ok_or(KktError::WouldExceedMemory)?;
        let concurrent_bytes = work
            .checked_add(extra_solve)
            .ok_or(KktError::WouldExceedMemory)?;
        let bytes = csc_bytes(k)
            .and_then(|v| v.checked_add(work))
            .ok_or(KktError::WouldExceedMemory)?;
        let lease = reserve(ctx, bytes)?;
        Ok(Box::new(Self {
            matrix: k.clone(),
            work: Mutex::new(vec![0.; k.nrows()]),
            concurrent_bytes,
            ctx: ctx.cloned(),
            _lease: lease,
        }))
    }

    /// Validate after solving and reversing any scaling.
    pub fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
        solve: impl FnOnce(&mut [f64]) -> Result<(), KktError>,
    ) -> Result<(), KktError> {
        self.solve_with_scratch(rhs, sol, deadline, |out, _| solve(out))
    }

    /// The verifier overwrites the scratch slice after the solver returns.
    /// Its initial contents are unspecified.
    pub fn solve_with_scratch(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
        solve: impl FnOnce(&mut [f64], &mut [f64]) -> Result<(), KktError>,
    ) -> Result<(), KktError> {
        let ctx = self.ctx.as_ref();
        check(deadline, ctx)?;
        check_dimensions(&self.matrix, rhs, sol)?;
        let run = |work: &mut [f64]| {
            solve(sol, work)?;
            check(deadline, ctx)?;
            let result = verify(&self.matrix, rhs, sol, DIRECT_REL_TOL, work);
            check(deadline, ctx)?;
            result
        };
        if let Ok(mut work) = self.work.try_lock() {
            run(&mut work)
        } else {
            let _lease = reserve(ctx, self.concurrent_bytes)?;
            run(&mut vec![0.; self.matrix.nrows()])
        }
    }
}

pub(super) fn csc_bytes(k: &CscMatrix) -> Option<usize> {
    size_of_val(k.col_ptr())
        .checked_add(size_of_val(k.row_ind()))?
        .checked_add(size_of_val(k.values()))
}

/// Reject directions with a large true residual or catastrophic amplification.
pub fn probe(
    f: &super::kkt_solver::KktFactor,
    k: &CscMatrix,
    rhs: &[f64],
    deadline: Option<Instant>,
) -> bool {
    use super::kkt_solver::KktFactor;
    // Each backend already recomputes the residual. Check that it used the
    // requested operator before trusting its result, without a second matvec.
    let matrix = match f {
        KktFactor::Direct(ldl) => ldl.verification.as_ref().map(|v| &v.matrix),
        KktFactor::DirectDd(ldl) => ldl.verification.as_ref().map(|v| &v.matrix),
    };
    let Some(input) = matrix else { return false };
    if input.nrows() != k.nrows()
        || input.col_ptr() != k.col_ptr()
        || input.row_ind() != k.row_ind()
        || input.values() != k.values()
    {
        return false;
    }
    let mut x = vec![0.; rhs.len()];
    if f.solve_with_deadline(rhs, &mut x, deadline).is_err() {
        return false;
    }
    let scale = rhs.iter().fold(0.0_f64, |v, x| v.max(x.abs()));
    if scale == 0. {
        return x.iter().all(|&v| v == 0.);
    }
    x.iter().all(|v| v.abs() / scale <= 1. / f64::EPSILON)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_scratch_is_charged_separately_and_overwritten_by_verification() {
        let k = CscMatrix::from_triplets(&[0], &[0], &[2.], 1, 1).unwrap();
        let held = size_of::<[usize; 3]>() + size_of::<[f64; 2]>();
        let limit = held + size_of::<f64>();
        let ctx = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(limit));
        let v = Verification::original(&k, &ctx).unwrap();
        let mut out = [0.];
        v.solve_with_scratch(&[6.], &mut out, None, |sol, work| {
            work[0] = 3.;
            let mut other = [0.];
            v.solve_with_scratch(&[8.], &mut other, None, |nested, scratch| {
                assert_eq!(ctx.memory_used_bytes(), limit);
                assert!(matches!(
                    v.solve(&[2.], &mut [0.], None, |_| unreachable!()),
                    Err(KktError::WouldExceedMemory)
                ));
                scratch[0] = f64::NAN;
                nested[0] = 4.;
                Ok(())
            })?;
            assert_eq!(ctx.memory_used_bytes(), held);
            sol[0] = work[0];
            work[0] = f64::NAN;
            Ok(())
        })
        .unwrap();
        assert_eq!(out, [3.]);
        drop(v);
        assert_eq!(ctx.memory_used_bytes(), 0);
        assert_eq!(ctx.stop_reason(), None);
    }
}
