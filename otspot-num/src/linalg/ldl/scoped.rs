//! Identity-order positive definite LDL with a shared memory budget.
use super::*;
use crate::MemoryLease;

/// One serial factor and prepaid solve scratch. Symbolic storage is excluded.
pub struct ScopedLdl {
    factor: LdlFactorization,
    _lease: MemoryLease,
    ctx: SolveContext,
    deadline: Option<Instant>,
}

impl ScopedLdl {
    /// Same regularization and ordering as [`factorize`]. Returns `Ok(None)` for
    /// a refused memory reservation, including the structural fill preflight.
    ///
    /// # Panics
    /// Panics if the matrix is not square.
    pub fn factorize(
        mat: &CscMatrix,
        max_l_nnz: usize,
        deadline: Option<Instant>,
        parent: &SolveContext,
    ) -> Result<Option<Self>, LdlError> {
        assert_eq!(mat.ncols, mat.nrows);
        let ctx = parent.child(ScopeBudget::new());
        if !fill::fits(mat, 0, Some(max_l_nnz), &ctx, deadline)? {
            return Ok(None);
        }
        check_ldl_stop(deadline, Some(&ctx))?;
        let upper = csc_upper_to_faer_upper(mat);
        let analysis = checked_symbolic(upper, Some(max_l_nnz), None);
        check_ldl_stop(deadline, Some(&ctx))?;
        let symbolic = analysis?;
        let par = DEFAULT_PAR;
        let scratch = match symbolic.raw() {
            SymbolicCholeskyRaw::Supernodal(_) => panels::scratch(mat.ncols),
            SymbolicCholeskyRaw::Simplicial(_) => {
                symbolic.factorize_numeric_ldlt_scratch::<f64>(par, Default::default())
            }
        };
        let solve = symbolic.solve_in_place_scratch::<f64>(1, par);
        let Some((peak, _)) = numeric_bytes(
            0,
            0,
            symbolic.len_val(),
            StackReq::any_of(&[scratch, solve]),
        ) else {
            return Ok(None);
        };
        let lease = match ctx.try_reserve_memory(peak) {
            Ok(lease) => lease,
            Err(StopReason::MemoryBudgetExceeded) => return Ok(None),
            Err(_) => return Err(LdlError::DeadlineExceeded),
        };
        let l_values = match symbolic.raw() {
            SymbolicCholeskyRaw::Supernodal(plan) => panels::factorize(
                plan,
                upper,
                LdltRegularization {
                    dynamic_regularization_signs: None,
                    dynamic_regularization_delta: LDLT_REG_DELTA,
                    dynamic_regularization_epsilon: LDLT_REG_EPSILON,
                },
                &|| check_ldl_stop(deadline, Some(&ctx)).is_err(),
            ),
            SymbolicCholeskyRaw::Simplicial(_) => factorize_numeric_with_deadline_check(
                &symbolic,
                upper,
                None,
                par,
                deadline,
                scratch,
                Some(&ctx),
            ),
        }?;
        let factor = LdlFactorization {
            symbolic,
            l_values,
            n: mat.nrows,
            par,
        };
        Ok(Some(Self {
            factor,
            _lease: lease,
            ctx,
            deadline,
        }))
    }

    /// Exclusive borrow prevents simultaneous reuse of the solve reservation.
    /// Discard the output if cancellation is observed during substitution.
    ///
    /// # Panics
    /// Panics if either vector length differs from the factor dimension.
    pub fn solve(&mut self, rhs: &[f64], sol: &mut [f64]) -> Result<(), LdlError> {
        assert_eq!(rhs.len(), self.factor.n);
        assert_eq!(sol.len(), self.factor.n);
        check_ldl_stop(self.deadline, Some(&self.ctx))?;
        self.factor.solve(rhs, sol);
        check_ldl_stop(self.deadline, Some(&self.ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scoped_identity_ldl_reserves_one_solve_and_releases_on_drop() {
        let mat = CscMatrix::from_triplets(&[0, 0, 1], &[0, 1, 1], &[4., 1., 3.], 2, 2).unwrap();
        let root = SolveContext::root(ScopeBudget::new());
        let mut f = ScopedLdl::factorize(&mat, 3, None, &root).unwrap().unwrap();
        let bytes = root.memory_used_bytes();
        assert!(bytes >= 3 * size_of::<f64>());
        let mut sol = [0.; 2];
        f.solve(&[6., 7.], &mut sol).unwrap();
        assert!((sol[0] - 1.).abs() <= f64::EPSILON && (sol[1] - 2.).abs() <= f64::EPSILON);
        assert_eq!(root.memory_peak_bytes(), bytes);
        root.cancel();
        assert!(matches!(
            f.solve(&[1., 0.], &mut sol),
            Err(LdlError::DeadlineExceeded)
        ));
        drop(f);
        assert_eq!(root.memory_used_bytes(), 0);
        let short = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(bytes - 1));
        assert!(ScopedLdl::factorize(&mat, 3, None, &short)
            .unwrap()
            .is_none());
        assert_eq!(short.memory_used_bytes(), 0);
    }
}
