//! Account for owned CSC, inverse diagonal, six Lanczos vectors and optional
//! refinement vectors. Caller-owned input, output and preallocated workspaces
//! remain the caller's responsibility.
use super::*;
use crate::linalg::verification::{csc_bytes, reserve};
use crate::{MemoryLease, SolveContext};

pub(super) struct MinresLedger {
    context: SolveContext,
    storage: MemoryLease,
    matrix: Option<MemoryLease>,
    workspace_bytes: usize,
}

fn workspace_bytes(n: usize, ir: usize) -> Option<usize> {
    let vectors = if ir > 0 { 8 } else { 6 };
    n.checked_mul(size_of::<f64>())?.checked_mul(vectors)
}

fn total_bytes(k: &CscMatrix, workspace: usize) -> Result<usize, KktError> {
    csc_bytes(k)
        .and_then(|b| b.checked_add(k.nrows.checked_mul(size_of::<f64>())?))
        .and_then(|b| b.checked_add(workspace))
        .ok_or(KktError::WouldExceedMemory)
}

impl PreconditionedMinres {
    /// Construct MINRES with a shared byte budget and live stop signals.
    pub fn with_context(
        k: &CscMatrix,
        n_top: Option<usize>,
        eta: f64,
        ir: usize,
        deadline: Option<Instant>,
        ctx: &SolveContext,
    ) -> Result<Self, KktError> {
        check(deadline, Some(ctx))?;
        if k.nrows() != k.ncols() {
            return Err(KktError::SingularOrIndefinite);
        }
        let workspace_bytes = workspace_bytes(k.nrows, ir).ok_or(KktError::WouldExceedMemory)?;
        let storage = reserve(Some(ctx), total_bytes(k, workspace_bytes)?);
        check(deadline, Some(ctx))?;
        let storage = storage?.expect("context supplied");
        let mut solver = Self::from_owned(k.clone(), n_top, eta, ir);
        solver.ledger = Some(MinresLedger {
            context: ctx.clone(),
            storage,
            matrix: None,
            workspace_bytes,
        });
        check(deadline, Some(ctx))?;
        Ok(solver)
    }

    pub(super) fn stopped(&self, deadline: Option<Instant>) -> bool {
        check(deadline, self.ledger.as_ref().map(|l| &l.context)).is_err()
    }

    /// Use caller storage when sufficient. Context-backed solves never grow
    /// externally owned buffers outside their own reservation.
    pub fn solve_with_workspace(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
        ws: &mut PreconditionedMinresWorkspace,
    ) -> Result<(), KktError> {
        if self.ledger.is_some()
            && (ws.minres_capacity() < self.dim()
                || (self.ir_steps > 0 && ws.capacity() < self.dim()))
        {
            return self.solve(rhs, sol, deadline);
        }
        if self.stopped(deadline) {
            return Err(KktError::DeadlineExceeded);
        }
        self.solve_inner(rhs, sol, deadline, ws)
    }
}

impl KktSolver for PreconditionedMinres {
    fn solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        if self.stopped(deadline) {
            return Err(KktError::DeadlineExceeded);
        }
        if let Ok(mut ws) = self.workspace.try_lock() {
            self.solve_inner(rhs, sol, deadline, &mut ws)
        } else {
            let lease = self
                .ledger
                .as_ref()
                .map(|l| reserve(Some(&l.context), l.workspace_bytes))
                .transpose();
            if self.stopped(deadline) {
                return Err(KktError::DeadlineExceeded);
            }
            let _lease = lease?;
            let mut ws = Self::workspace(self.dim(), self.ir_steps);
            self.solve_inner(rhs, sol, deadline, &mut ws)
        }
    }

    fn refactor(&mut self, k: &CscMatrix, deadline: Option<Instant>) -> Result<(), KktError> {
        if self.stopped(deadline) {
            return Err(KktError::DeadlineExceeded);
        }
        if k.nrows != self.dim() || k.ncols != self.dim() {
            return Err(KktError::SingularOrIndefinite);
        }
        if let Some(ledger) = &mut self.ledger {
            // Build replacement storage before publishing either array. The
            // unchanged workspace remains covered during the whole transition.
            let replacement = reserve(Some(&ledger.context), total_bytes(k, 0)?);
            check(deadline, Some(&ledger.context))?;
            let replacement = replacement?;
            let matrix = k.clone();
            let diag = compute_inv_diag(&matrix, self.kind);
            check(deadline, Some(&ledger.context))?;
            self.k = matrix;
            self.m_inv_diag = diag;
            ledger.storage.shrink(ledger.workspace_bytes);
            ledger.matrix = replacement;
        } else {
            compute_inv_diag_into(k, self.kind, &mut self.m_inv_diag);
            self.k.col_ptr.clone_from(&k.col_ptr);
            self.k.row_ind.clone_from(&k.row_ind);
            self.k.values.clone_from(&k.values);
        }
        Ok(())
    }
    fn dim(&self) -> usize {
        self.k.nrows
    }
}
