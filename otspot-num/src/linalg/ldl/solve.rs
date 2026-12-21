//! One reservation covers at most one live RHS and faer solve buffer.
use super::{check_ldl_stop, LdlFactorizationAmd};
use crate::linalg::kkt_solver::KktError;
use crate::{MemoryLease, ScopeBudget, SolveContext, StopReason};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::reborrow::*;
use faer::sparse::linalg::cholesky::LdltRef;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub(super) struct Ledger {
    context: SolveContext,
    _factor: MemoryLease,
    reserved: Option<MemoryLease>,
    busy: AtomicBool,
}

enum Workspace<'a> {
    Reserved(&'a AtomicBool),
    Temporary { _lease: MemoryLease },
}
impl Drop for Workspace<'_> {
    fn drop(&mut self) {
        if let Self::Reserved(flag) = self {
            flag.store(false, Ordering::Release);
        }
    }
}

impl Ledger {
    pub(super) fn new(context: SolveContext, factor: MemoryLease) -> Self {
        Self {
            context,
            _factor: factor,
            reserved: None,
            busy: AtomicBool::new(false),
        }
    }

    fn reserve(&self, bytes: usize) -> Result<MemoryLease, KktError> {
        self.context
            .child(ScopeBudget::new())
            .try_reserve_memory(bytes)
            .map_err(|e| match e {
                StopReason::MemoryBudgetExceeded => KktError::WouldExceedMemory,
                _ => KktError::DeadlineExceeded,
            })
    }

    fn acquire(&self, bytes: usize) -> Result<Workspace<'_>, KktError> {
        if self.reserved.is_some() && !self.busy.swap(true, Ordering::Acquire) {
            Ok(Workspace::Reserved(&self.busy))
        } else {
            self.reserve(bytes)
                .map(|_lease| Workspace::Temporary { _lease })
        }
    }
}

fn solve_bytes(n: usize, scratch: StackReq) -> Result<usize, KktError> {
    let rhs = std::alloc::Layout::array::<f64>(n).map_err(|_| KktError::WouldExceedMemory)?;
    let buf = scratch.layout().map_err(|_| KktError::WouldExceedMemory)?;
    rhs.size()
        .checked_add(buf.size())
        .ok_or(KktError::WouldExceedMemory)
}

impl LdlFactorizationAmd {
    pub(in crate::linalg) fn reserve_solve_workspace(&mut self) -> Result<(), KktError> {
        if let Some(ledger) = &mut self.ledger {
            let check = || {
                check_ldl_stop(None, Some(&ledger.context)).map_err(|_| KktError::DeadlineExceeded)
            };
            check()?;
            if ledger.reserved.is_none() {
                let scratch = self.symbolic.solve_in_place_scratch::<f64>(1, self.par);
                let lease = ledger.reserve(solve_bytes(self.n, scratch)?);
                check()?;
                ledger.reserved = Some(lease?);
            }
        }
        Ok(())
    }

    /// Infallible compatibility entry point, without solve workspace accounting.
    /// Use [`crate::linalg::kkt_solver::KktFactor::solve`] to enforce a shared budget.
    pub fn solve(&self, rhs: &[f64], sol: &mut [f64]) {
        self.solve_inner(rhs, sol, None, None)
            .expect("LDL solve workspace allocation failed");
    }

    pub(in crate::linalg) fn attach_verification(
        &mut self,
        k: &crate::sparse::CscMatrix,
        ctx: Option<&SolveContext>,
    ) -> Result<(), KktError> {
        self.verification = Some(crate::linalg::verification::Verification::new(k, ctx, 0)?);
        Ok(())
    }

    pub(in crate::linalg) fn try_solve(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
    ) -> Result<(), KktError> {
        let solve = |out: &mut [f64]| self.solve_inner(rhs, out, deadline, self.ledger.as_ref());
        match &self.verification {
            Some(v) => v.solve(rhs, sol, deadline, solve),
            None => solve(sol),
        }
    }

    fn solve_inner(
        &self,
        rhs: &[f64],
        sol: &mut [f64],
        deadline: Option<Instant>,
        ledger: Option<&Ledger>,
    ) -> Result<(), KktError> {
        assert_eq!(sol.len(), self.n);
        assert_eq!(self.perm.len(), self.n);
        let scratch = self.symbolic.solve_in_place_scratch::<f64>(1, self.par);
        let check = || {
            check_ldl_stop(deadline, ledger.map(|l| &l.context))
                .map_err(|_| KktError::DeadlineExceeded)
        };
        let reservation = ledger
            .map(|l| l.acquire(solve_bytes(self.n, scratch)?))
            .transpose();
        check()?;
        let _workspace = reservation?;
        let mut x = Vec::new();
        x.try_reserve_exact(self.n)
            .map_err(|_| KktError::WouldExceedMemory)?;
        x.extend(self.perm.iter().map(|&i| rhs[i]));
        let mut mem = MemBuffer::try_new(scratch).map_err(|_| KktError::WouldExceedMemory)?;
        let stack = MemStack::new(&mut mem);
        let ldlt = LdltRef::<'_, usize, f64>::new(&self.symbolic, &self.l_values);
        let mut mat = faer::MatMut::from_column_major_slice_mut(&mut x, self.n, 1);
        ldlt.solve_in_place_with_conj(faer::Conj::No, mat.rb_mut(), self.par, stack);
        check()?;
        for (&i, &value) in self.perm.iter().zip(&x) {
            sol[i] = value;
        }
        Ok(())
    }
}
