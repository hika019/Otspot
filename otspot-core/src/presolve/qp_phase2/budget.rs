use super::{QpPostsolveStep, QpPresolveResult, SolverOptions};
use std::time::{Duration, Instant};

/// Bound optional preprocessing to 1/32 of the default 4 GiB solver workspace.
pub(super) const BYTE_LIMIT: usize = 128 << 20;
/// One unit per examined entry or row; at most eight passes over 2M entries.
const WORK_LIMIT: usize = 16 << 20;
/// LP elimination's 8x expansion allowance, cumulative across all pairs and witnesses.
const FILL_FACTOR: usize = 8;
/// Avoid spending more than one second of a solve on an optional rank proof.
const LOCAL_LIMIT: Duration = Duration::from_secs(1);

pub(super) struct Budget<'a> {
    opts: &'a SolverOptions,
    lease: Option<otspot_num::MemoryLease>,
    pub(super) deadline: Instant,
    pub(super) bytes: usize,
    pub(super) work: usize,
    pub(super) fill: usize,
}

impl<'a> Budget<'a> {
    pub(super) fn new(opts: &'a SolverOptions, nnz: usize) -> Self {
        let now = Instant::now();
        let mut deadline = now + LOCAL_LIMIT;
        if let Some(t) = opts.deadline {
            deadline = deadline.min(t)
        }
        if let Some(s) = opts.timeout_secs {
            if s < LOCAL_LIMIT.as_secs_f64() {
                deadline = deadline.min(now + Duration::from_secs_f64(s.max(0.)));
            }
        }
        Self {
            opts,
            lease: super::super::workspace::lease(opts),
            deadline,
            bytes: BYTE_LIMIT,
            work: WORK_LIMIT,
            fill: nnz.saturating_mul(FILL_FACTOR),
        }
    }

    #[inline]
    pub(super) fn tick(&mut self) -> Option<()> {
        self.work = self.work.checked_sub(1)?;
        (Instant::now() < self.deadline && !self.opts.external_stop_requested()).then_some(())
    }

    pub(super) fn account<T>(&mut self, count: usize) -> Option<()> {
        let extra = count.checked_mul(size_of::<T>())?;
        let remaining = self.bytes.checked_sub(extra)?;
        self.lease.as_mut()?.try_grow(extra).ok()?;
        self.bytes = remaining;
        Some(())
    }

    // Charge cumulative requested capacity, including both sides of every resize.
    pub(super) fn vector<T>(&mut self, n: usize) -> Option<Vec<T>> {
        self.account::<T>(n)?;
        let mut v = Vec::new();
        v.try_reserve_exact(n).ok()?;
        Some(v)
    }

    pub(super) fn filled<T: Clone>(&mut self, n: usize, x: T) -> Option<Vec<T>> {
        let mut v = self.vector(n)?;
        v.resize(n, x);
        Some(v)
    }

    pub(super) fn constraints(&mut self, n: usize, m: usize, nnz: usize) -> Option<()> {
        self.account::<usize>(n.checked_add(1)?)?;
        self.account::<(usize, f64)>(nnz)?;
        self.account::<f64>(m)
    }

    pub(super) fn tail(&mut self, result: &QpPresolveResult) -> Option<()> {
        let p = &result.reduced;
        let (n, m) = (p.num_vars, p.num_constraints);
        if let Some((a, b)) = &result.rank_source {
            self.constraints(a.ncols(), b.len(), a.nnz())?;
        }
        // Q and A payloads, b, c, bounds, max norms, scales, types, and row map.
        self.account::<(usize, f64)>(p.q.nnz().checked_add(p.a.nnz())?)?;
        self.account::<[usize; 2]>(n.checked_add(1)?)?;
        self.account::<[f64; 3]>(n)?;
        self.account::<[f64; 3]>(m)?;
        self.account::<crate::problem::ConstraintType>(m)?;
        self.account::<Option<usize>>(m)?;
        // One more step can force an allocation while the old stack is still live.
        let steps = &result.postsolve_stack.steps;
        self.account::<QpPostsolveStep>(steps.len().checked_add(1)?)?;
        self.tick()
    }
}
