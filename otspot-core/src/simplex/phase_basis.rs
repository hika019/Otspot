//! Phase transitions keep a single matrix and reuse only its fresh ordered basis.
use crate::basis::LuBasis;
use crate::SolverOptions;
use otspot_num::{sparse::CscMatrix, SolverError};

pub(crate) struct PhaseBasis<'a> {
    pub(super) matrix: &'a CscMatrix,
    pub(super) factor: Option<LuBasis>,
}

impl<'a> PhaseBasis<'a> {
    pub(super) fn new(matrix: &'a CscMatrix) -> Self {
        Self {
            matrix,
            factor: None,
        }
    }

    pub(super) fn fresh(
        &mut self,
        basis: &[usize],
        options: &SolverOptions,
    ) -> Result<&mut LuBasis, SolverError> {
        if self
            .factor
            .as_ref()
            .is_some_and(|lu| lu.reusable_for_phase(basis, options.deadline))
        {
            if options.external_stop_requested() {
                return Err(SolverError::DeadlineExceeded);
            }
        } else {
            // Release the old factor's workspace reservation before rebuilding.
            self.factor = None;
            self.factor = Some(LuBasis::new_with_options(self.matrix, basis, options)?);
        }
        Ok(self.factor.as_mut().expect("factor initialized above"))
    }
}

impl<'a> AsMut<PhaseBasis<'a>> for PhaseBasis<'a> {
    fn as_mut(&mut self) -> &mut Self {
        self
    }
}

/// A pipeline lends its phase state; isolated core tests start with just a matrix.
pub(crate) trait PhaseInput<'a> {
    fn phases(self) -> impl AsMut<PhaseBasis<'a>>;
}

impl<'a> PhaseInput<'a> for &mut PhaseBasis<'a> {
    fn phases(self) -> impl AsMut<PhaseBasis<'a>> {
        self
    }
}

#[cfg(test)]
impl<'a> PhaseInput<'a> for &'a CscMatrix {
    fn phases(self) -> impl AsMut<PhaseBasis<'a>> {
        PhaseBasis::new(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{BasisManager, INITIAL_FACTORS};
    use otspot_num::sparse::SparseVec;

    #[test]
    fn phase_reuse_requires_an_exact_fresh_ordered_basis() {
        let a = CscMatrix::from_triplets(&[0, 1, 0], &[0, 1, 2], &[1., 1., 1.], 2, 3).unwrap();
        let opts = SolverOptions::default();
        let mut phase = PhaseBasis::new(&a);
        INITIAL_FACTORS.set(0);
        phase.fresh(&[0, 1], &opts).unwrap();
        let lu = phase.fresh(&[0, 1], &opts).unwrap();
        assert_eq!(INITIAL_FACTORS.get(), 1);
        lu.update(2, 0, &SparseVec::from_dense(&[1., 0.])).unwrap();
        assert_eq!(phase.fresh(&[2, 1], &opts).unwrap().eta_count(), 0);
        assert_eq!(INITIAL_FACTORS.get(), 2);
        let mut rhs = [2., 3.];
        phase.fresh(&[1, 2], &opts).unwrap().ftran_dense(&mut rhs);
        assert_eq!(rhs, [3., 2.]);
        assert_eq!(INITIAL_FACTORS.get(), 3);
        let stopped = SolverOptions {
            deadline: Some(std::time::Instant::now()),
            ..opts
        };
        assert!(matches!(
            phase.fresh(&[1, 2], &stopped),
            Err(SolverError::DeadlineExceeded)
        ));
    }
}
