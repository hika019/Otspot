//! Reservations for faer's forced simplicial LU, including dynamically grown indices.

use faer::sparse::linalg::{colamd, lu::supernodal};
use otspot_num::{MemoryLease, SolveContext, SolverError, StopReason};
use std::mem::size_of;

pub(super) fn denied(ctx: &SolveContext) -> SolverError {
    ctx.record_stop(StopReason::MemoryBudgetExceeded);
    SolverError::DeadlineExceeded
}

pub(super) fn reserve(
    ctx: &SolveContext,
    bytes: Option<usize>,
) -> Result<MemoryLease, SolverError> {
    let bytes = bytes
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| denied(ctx))?;
    ctx.try_reserve_memory(bytes)
        .map_err(|_| SolverError::DeadlineExceeded)
}

pub(super) fn csc_bytes(n: usize, nnz: usize) -> Option<usize> {
    let ptr = n.checked_add(1)?.checked_mul(size_of::<usize>())?;
    ptr.checked_add(nnz.checked_mul(size_of::<(usize, f64)>())?)
}

// Same scratch maximum as faer::factorize_symbolic_lu. Column permutations are
// retained separately, min_row lives only for the ordering phase.
pub(super) fn symbolic_bytes(n: usize, nnz: usize) -> Option<usize> {
    let index = size_of::<usize>();
    let vector = n.checked_mul(index)?;
    let transposed = n.checked_add(1)?.checked_add(nnz)?.checked_mul(index)?;
    let scratch = supernodal::factorize_supernodal_symbolic_lu_scratch::<usize>(n, n)
        .size_bytes()
        .max(vector.checked_mul(6)?);
    let qr = vector
        .checked_mul(4)?
        .checked_add(transposed)?
        .checked_add(scratch)?;
    let ordering = colamd::order_scratch::<usize>(n, n, nnz).size_bytes();
    vector.checked_add(ordering.max(qr))
}

#[derive(Default, Clone)]
struct Component {
    parent: usize,
    size: usize,
    free: usize,
    future: usize,
}

fn root(rows: &mut [Component], mut i: usize) -> usize {
    while rows[i].parent != i {
        rows[i].parent = rows[rows[i].parent].parent;
        i = rows[i].parent;
    }
    i
}

// At column j, a pivot can only use an unpivoted row in the connected
// component of the prefix through j. Its U row can reach a later column
// only if that column touches this component in the original pattern.
pub(super) fn factor_bytes(
    ctx: &SolveContext,
    ptr: &[usize],
    ind: &[usize],
    order: &[usize],
) -> Result<usize, SolverError> {
    let n = order.len();
    let _workspace = reserve(ctx, n.checked_mul(size_of::<Component>()))?;
    let mut rows: Vec<_> = (0..n)
        .map(|i| Component {
            parent: i,
            size: 1,
            free: 1,
            future: 0,
        })
        .collect();
    for &i in ind {
        rows[i].future += 1;
    }
    let mut entries = 0usize;
    for (j, &col) in order.iter().enumerate() {
        ctx.check_cancel_and_deadline()
            .map_err(|_| SolverError::DeadlineExceeded)?;
        let column = &ind[ptr[col]..ptr[col + 1]];
        let Some(&first) = column.first() else {
            break;
        };
        let mut r = root(&mut rows, first);
        for &i in &column[1..] {
            let mut t = root(&mut rows, i);
            if r == t {
                continue;
            }
            if rows[r].size < rows[t].size {
                std::mem::swap(&mut r, &mut t);
            }
            rows[t].parent = r;
            rows[r].size += rows[t].size;
            rows[r].free += rows[t].free;
            rows[r].future += rows[t].future;
        }
        let c = &mut rows[r];
        c.future -= column.len();
        if c.free == 0 {
            break;
        }
        let u = 1 + c.future.min(n - j - 1);
        entries = entries
            .checked_add(c.free)
            .and_then(|e| e.checked_add(u))
            .ok_or_else(|| denied(ctx))?;
        c.free -= 1;
    }
    // faer requests room for the entire current reach (<= n+1) in BOTH
    // factors before choosing the pivot. Vec::try_reserve can double capacity.
    let slots = entries
        .checked_add(2 * (n + 1))
        .and_then(|e| e.checked_mul(2))
        .ok_or_else(|| denied(ctx))?;
    let pointers = (2 * (n + 1) + 2 * n) * size_of::<usize>(); // L/U pointers and row permutations
    slots
        .checked_mul(size_of::<(usize, f64)>())
        .and_then(|b| b.checked_add(pointers))
        .ok_or_else(|| denied(ctx))
}
