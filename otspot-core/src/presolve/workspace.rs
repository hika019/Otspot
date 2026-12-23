//! Initial presolve scratch. A rejected optional transform leaves the original
//! model available for solving. Its local stop must not poison sibling scopes.
use crate::{problem::ConstraintType, SolverOptions};
use otspot_num::{MemoryLease, ScopeBudget};

type Entries = Vec<(usize, f64)>;

pub(super) fn lease(options: &SolverOptions) -> Option<MemoryLease> {
    let parent = options.solve_context.as_ref();
    let ctx = match parent {
        Some(parent) => parent.child(ScopeBudget::new()),
        None => options.to_solve_context(),
    };
    ctx.try_reserve_memory(0).ok()
}

pub(super) enum Layout {
    Linear,
    Quadratic,
}

impl Layout {
    pub(super) fn reserve(
        &self,
        options: &SolverOptions,
        a: &otspot_num::sparse::CscMatrix,
    ) -> Option<MemoryLease> {
        if options.external_stop_requested() || options.remaining_work() == Some(0) {
            return None;
        }
        let mut reservation = lease(options)?;
        let (n, m) = (a.ncols(), a.nrows());
        // Row degrees, row adjacency and the corresponding flat payload.
        let mut bytes = m.checked_mul(size_of::<usize>() + size_of::<Entries>())?;
        let entries = a.nnz().checked_mul(size_of::<(usize, f64)>())?;
        bytes = bytes.checked_add(entries)?;
        let (per_col, per_row) = match self {
            Self::Linear => {
                bytes = bytes.checked_add(entries)?;
                (
                    size_of::<Entries>() + size_of::<[f64; 5]>() + size_of::<[bool; 2]>(),
                    size_of::<f64>()
                        + size_of::<twofloat::TwoFloat>()
                        + size_of::<ConstraintType>()
                        + size_of::<[bool; 2]>(),
                )
            }
            Self::Quadratic => (
                size_of::<[f64; 4]>() + size_of::<bool>(),
                size_of::<[f64; 2]>() + size_of::<[bool; 2]>(),
            ),
        };
        bytes = bytes
            .checked_add(n.checked_mul(per_col)?)?
            .checked_add(m.checked_mul(per_row)?)?;
        reservation.try_grow(bytes).ok()?;
        Some(reservation)
    }
}
