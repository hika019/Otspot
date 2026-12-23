//! Hierarchical execution context for cooperative cancellation, deadlines,
//! memory leases, worker budgets, and deterministic work units.
//!
//! A root [`SolveContext`] resolves its wall-clock deadline once from a
//! [`Clock`] and owns the top-level resource budgets. Child scopes created via
//! [`SolveContext::child`] inherit every constraint from their parent and can
//! only narrow them monotonically:
//!
//! - **Deadline**: `min(parent_deadline, child_deadline)` (a child can never
//!   extend or reset its parent's deadline).
//! - **Cancellation**: cancelling a parent cancels all live descendants;
//!   cancelling a child leaves its parent unaffected. An external
//!   `Arc<AtomicBool>` attached at the root propagates to all descendants.
//! - **Memory budget**: RAII [`MemoryLease`] reserves bytes atomically across
//!   the scope and every ancestor, rolling back cleanly on failure and
//!   releasing on `Drop`.
//! - **Worker budget**: RAII [`WorkerLease`] reserves worker slots atomically
//!   across the scope and every ancestor, rolling back on failure and
//!   releasing on `Drop`.
//! - **Work budget**: deterministic work units are charged atomically up the
//!   ancestor chain and rejected (with rollback) once any scope's cap would be
//!   exceeded.
//! - **Stop reason priority**: when multiple stop conditions hold
//!   simultaneously, [`StopReason`] resolves deterministically in strict
//!   priority order (`Cancelled` > `DeadlineExceeded` > `MemoryBudgetExceeded`
//!   > `WorkerBudgetExceeded` > `WorkBudgetExceeded` > `NumericalError`).

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::error::NumericError;
use crate::kkt::SolveControl;

/// Monotonic clock abstraction enabling deterministic deadline tests without
/// wall-clock sleeps.
pub trait Clock: Send + Sync + fmt::Debug {
    /// Return the current monotonic instant.
    fn now(&self) -> Instant;

    /// Whether deadlines can be exchanged with the system clock unchanged.
    /// Other clocks transfer the remaining duration across clock origins.
    fn uses_system_timeline(&self) -> bool {
        false
    }
}

// A finite deadline outside the destination clock's range expires immediately.
fn projected_deadline(target: Instant, remaining: Duration) -> Instant {
    target.checked_add(remaining).unwrap_or(target)
}

/// Production clock backed by [`Instant::now`].
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }

    fn uses_system_timeline(&self) -> bool {
        true
    }
}

/// Deterministic mock clock for unit tests and fault-injection scenarios.
#[derive(Debug)]
pub struct MockClock {
    origin: Instant,
    elapsed_nanos: AtomicU64,
}

impl MockClock {
    /// Create a mock clock anchored at the current instant with zero elapsed time.
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
            elapsed_nanos: AtomicU64::new(0),
        }
    }

    /// Advance the mock clock by `delta` (saturating at `u64::MAX` nanoseconds).
    pub fn advance(&self, delta: Duration) {
        let nanos = u64::try_from(delta.as_nanos()).unwrap_or(u64::MAX);
        #[allow(deprecated)]
        let _ = self
            .elapsed_nanos
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_add(nanos))
            });
    }

    /// Return total elapsed duration since this mock clock was created.
    pub fn elapsed(&self) -> Duration {
        Duration::from_nanos(self.elapsed_nanos.load(Ordering::Acquire))
    }
}

impl Default for MockClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MockClock {
    fn now(&self) -> Instant {
        self.origin + self.elapsed()
    }

    fn uses_system_timeline(&self) -> bool {
        // Preserve deadlines anchored at construction until the first advance.
        self.elapsed().is_zero()
    }
}

/// Typed stop reason with a strict deterministic priority ordering.
///
/// Priority order (highest to lowest):
/// 1. [`StopReason::Cancelled`]
/// 2. [`StopReason::DeadlineExceeded`]
/// 3. [`StopReason::MemoryBudgetExceeded`]
/// 4. [`StopReason::WorkerBudgetExceeded`]
/// 5. [`StopReason::WorkBudgetExceeded`]
/// 6. [`StopReason::NumericalError`]
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Cooperative cancellation requested by caller or ancestor scope.
    Cancelled,
    /// Wall-clock deadline reached or exceeded.
    DeadlineExceeded,
    /// Memory budget exhausted (ledger reservation denied).
    MemoryBudgetExceeded,
    /// Worker/thread budget exhausted or OS worker spawn failed.
    WorkerBudgetExceeded,
    /// Deterministic work/iteration budget exhausted.
    WorkBudgetExceeded,
    /// Numerical failure (e.g. singular factorization or non-finite iterate).
    NumericalError,
}

impl StopReason {
    /// Numeric priority rank (lower value = higher precedence).
    pub const fn priority(self) -> u8 {
        match self {
            Self::Cancelled => 1,
            Self::DeadlineExceeded => 2,
            Self::MemoryBudgetExceeded => 3,
            Self::WorkerBudgetExceeded => 4,
            Self::WorkBudgetExceeded => 5,
            Self::NumericalError => 6,
        }
    }

    const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Cancelled),
            2 => Some(Self::DeadlineExceeded),
            3 => Some(Self::MemoryBudgetExceeded),
            4 => Some(Self::WorkerBudgetExceeded),
            5 => Some(Self::WorkBudgetExceeded),
            6 => Some(Self::NumericalError),
            _ => None,
        }
    }

    /// Return the higher-priority reason between `self` and `other`.
    pub const fn more_severe(self, other: Self) -> Self {
        if self.priority() <= other.priority() {
            self
        } else {
            other
        }
    }

    /// Whether this reason represents an external stop (cancel or deadline).
    pub const fn is_external_stop(self) -> bool {
        matches!(self, Self::Cancelled | Self::DeadlineExceeded)
    }

    /// Whether this reason represents resource exhaustion (memory or workers).
    pub const fn is_resource_exhausted(self) -> bool {
        matches!(
            self,
            Self::MemoryBudgetExceeded | Self::WorkerBudgetExceeded
        )
    }

    /// Convert to the closest [`NumericError`] variant for kernel boundaries.
    pub const fn to_numeric_error(self) -> NumericError {
        match self {
            Self::Cancelled => NumericError::Cancelled,
            Self::DeadlineExceeded => NumericError::DeadlineExceeded,
            Self::MemoryBudgetExceeded | Self::WorkerBudgetExceeded | Self::WorkBudgetExceeded => {
                NumericError::Cancelled
            }
            Self::NumericalError => NumericError::Singular { step: 0 },
        }
    }
}

impl fmt::Display for StopReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => write!(f, "cancelled"),
            Self::DeadlineExceeded => write!(f, "deadline exceeded"),
            Self::MemoryBudgetExceeded => write!(f, "memory budget exceeded"),
            Self::WorkerBudgetExceeded => write!(f, "worker budget exceeded"),
            Self::WorkBudgetExceeded => write!(f, "work budget exceeded"),
            Self::NumericalError => write!(f, "numerical error"),
        }
    }
}

/// Budget specification for a root or child [`SolveContext`].
///
/// Any `None` field inherits from the parent (or leaves the dimension
/// unbounded at the root, except `worker_limit` which defaults to `1` at the
/// root). When creating a child scope, every specified bound is strictly
/// clamped so a child can never exceed its parent's budget.
#[derive(Debug, Clone, Default)]
pub struct ScopeBudget {
    /// Relative timeout resolved once against the context clock at creation.
    pub timeout: Option<Duration>,
    /// Explicit absolute deadline. If both `timeout` and `deadline` are set,
    /// the earlier instant wins.
    pub deadline: Option<Instant>,
    /// Maximum live memory bytes allowed in this scope.
    pub memory_limit_bytes: Option<usize>,
    /// Maximum concurrent workers allowed in this scope (`None` inherits parent;
    /// root defaults to `1`).
    pub worker_limit: Option<usize>,
    /// Maximum deterministic work units allowed in this scope.
    pub work_limit: Option<u64>,
}

impl ScopeBudget {
    /// Create an empty budget (inherits everything from parent; unbounded at root
    /// with 1 worker).
    pub fn new() -> Self {
        Self::default()
    }

    /// Translate a system-clock absolute deadline into the destination clock.
    /// Sampling the destination first avoids extending the remaining duration.
    pub fn project_system_deadline(mut self, clock: &dyn Clock) -> Self {
        if let Some(deadline) = self.deadline {
            if !clock.uses_system_timeline() {
                let target = clock.now();
                self.deadline = Some(projected_deadline(
                    target,
                    deadline.saturating_duration_since(Instant::now()),
                ));
            }
        }
        self
    }

    /// Set a relative timeout resolved against the context clock at scope creation.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Set an explicit absolute deadline.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Set a memory budget cap in bytes.
    pub fn with_memory_limit_bytes(mut self, bytes: usize) -> Self {
        self.memory_limit_bytes = Some(bytes);
        self
    }

    /// Set a concurrent worker budget cap.
    pub fn with_worker_limit(mut self, workers: usize) -> Self {
        self.worker_limit = Some(workers);
        self
    }

    /// Set a deterministic work-unit budget cap.
    pub fn with_work_limit(mut self, units: u64) -> Self {
        self.work_limit = Some(units);
        self
    }
}

/// Point-in-time diagnostic snapshot of a [`SolveContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextSnapshot {
    pub memory_used_bytes: usize,
    pub memory_peak_bytes: usize,
    pub memory_limit_bytes: Option<usize>,
    pub active_workers: usize,
    pub peak_workers: usize,
    pub worker_limit: usize,
    pub work_used: u64,
    pub work_limit: Option<u64>,
    pub cancelled: bool,
    pub stop_reason: Option<StopReason>,
}

struct ContextNode {
    parent: Option<Arc<ContextNode>>,
    clock: Arc<dyn Clock>,
    external_cancel: Option<Arc<AtomicBool>>,
    extra_cancel_flags: Vec<Arc<AtomicBool>>,
    local_cancel: Arc<AtomicBool>,
    children: Mutex<Vec<Weak<ContextNode>>>,
    deadline: Option<Instant>,
    memory_limit_bytes: Option<usize>,
    memory_used_bytes: AtomicUsize,
    memory_peak_bytes: AtomicUsize,
    worker_limit: usize,
    active_workers: AtomicUsize,
    peak_workers: AtomicUsize,
    work_limit: Option<u64>,
    work_used: AtomicU64,
    recorded_stop: AtomicU8,
}

impl fmt::Debug for ContextNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextNode")
            .field("deadline", &self.deadline)
            .field("memory_limit_bytes", &self.memory_limit_bytes)
            .field(
                "memory_used_bytes",
                &self.memory_used_bytes.load(Ordering::Relaxed),
            )
            .field("worker_limit", &self.worker_limit)
            .field(
                "active_workers",
                &self.active_workers.load(Ordering::Relaxed),
            )
            .field("work_limit", &self.work_limit)
            .field("work_used", &self.work_used.load(Ordering::Relaxed))
            .field("local_cancel", &self.local_cancel.load(Ordering::Relaxed))
            .field(
                "recorded_stop",
                &StopReason::from_code(self.recorded_stop.load(Ordering::Relaxed)),
            )
            .finish()
    }
}

impl ContextNode {
    fn is_cancelled(&self) -> bool {
        self.local_cancel.load(Ordering::Acquire)
            || self
                .external_cancel
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::Acquire))
            || self
                .extra_cancel_flags
                .iter()
                .any(|flag| flag.load(Ordering::Acquire))
    }

    fn record_stop(&self, reason: StopReason) {
        let code = reason.priority();
        #[allow(deprecated)]
        let _ = self
            .recorded_stop
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                if cur == 0 || code < cur {
                    Some(code)
                } else {
                    None
                }
            });
    }

    fn cancel_subtree(&self) {
        self.local_cancel.store(true, Ordering::Release);
        self.record_stop(StopReason::Cancelled);
        let live_children: Vec<Arc<ContextNode>> = {
            let mut guard = self.children.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|w| w.strong_count() > 0);
            guard.iter().filter_map(Weak::upgrade).collect()
        };
        for child in live_children {
            child.cancel_subtree();
        }
    }

    fn remaining_work_local(&self) -> Option<u64> {
        self.work_limit
            .map(|cap| cap.saturating_sub(self.work_used.load(Ordering::Acquire)))
    }

    fn remaining_memory_local(&self) -> Option<usize> {
        self.memory_limit_bytes
            .map(|cap| cap.saturating_sub(self.memory_used_bytes.load(Ordering::Acquire)))
    }

    fn remaining_workers_local(&self) -> usize {
        self.worker_limit
            .saturating_sub(self.active_workers.load(Ordering::Acquire))
    }
}

/// Hierarchical execution context governing deadline, cooperative cancellation,
/// memory leases, worker leases, and deterministic work units.
///
/// Cloning a `SolveContext` shares the same scope node (cheap `Arc` clone).
/// To create a narrower sub-scope (e.g. for a subsolve, heuristic, fallback,
/// or worker), call [`SolveContext::child`].
#[derive(Debug, Clone)]
pub struct SolveContext {
    node: Arc<ContextNode>,
}

impl Default for SolveContext {
    fn default() -> Self {
        Self::root(ScopeBudget::default())
    }
}

impl crate::kkt::Cancellation for SolveContext {
    fn is_cancelled(&self) -> bool {
        SolveContext::is_cancelled(self)
    }
}

impl SolveContext {
    /// Create a root `SolveContext` using [`SystemClock`].
    pub fn root(budget: ScopeBudget) -> Self {
        Self::root_with_clock(budget, Arc::new(SystemClock), None)
    }

    /// Create a root `SolveContext` using [`SystemClock`] and an optional
    /// external cooperative-cancellation flag.
    pub fn root_with_cancel(budget: ScopeBudget, external_cancel: Option<Arc<AtomicBool>>) -> Self {
        Self::root_with_clock(budget, Arc::new(SystemClock), external_cancel)
    }

    /// Create a root `SolveContext` with an explicit [`Clock`] (e.g.
    /// [`MockClock`] for deterministic tests) and optional external cancel flag.
    pub fn root_with_clock(
        budget: ScopeBudget,
        clock: Arc<dyn Clock>,
        external_cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        Self::root_with_cancel_flags(budget, clock, external_cancel, &[])
    }

    /// Create a root retaining every independent cancellation source.
    pub fn root_with_cancel_flags(
        budget: ScopeBudget,
        clock: Arc<dyn Clock>,
        external_cancel: Option<Arc<AtomicBool>>,
        extra_cancel_flags: &[Arc<AtomicBool>],
    ) -> Self {
        let now = clock.now();
        let deadline = resolve_deadline(now, budget.timeout, budget.deadline);
        let initial_cancel = external_cancel
            .iter()
            .chain(extra_cancel_flags)
            .any(|flag| flag.load(Ordering::Acquire));
        let node = Arc::new(ContextNode {
            parent: None,
            clock,
            external_cancel,
            extra_cancel_flags: extra_cancel_flags.to_vec(),
            local_cancel: Arc::new(AtomicBool::new(initial_cancel)),
            children: Mutex::new(Vec::new()),
            deadline,
            memory_limit_bytes: budget.memory_limit_bytes,
            memory_used_bytes: AtomicUsize::new(0),
            memory_peak_bytes: AtomicUsize::new(0),
            worker_limit: budget.worker_limit.unwrap_or(1),
            active_workers: AtomicUsize::new(0),
            peak_workers: AtomicUsize::new(0),
            work_limit: budget.work_limit,
            work_used: AtomicU64::new(0),
            recorded_stop: AtomicU8::new(if initial_cancel {
                StopReason::Cancelled.priority()
            } else {
                0
            }),
        });
        Self { node }
    }

    /// Create a child scope whose budgets are strictly bounded by `self`.
    ///
    /// A child can never extend its parent's deadline, increase its parent's
    /// memory/worker/work limits, or escape its parent's cancellation.
    pub fn child(&self, budget: ScopeBudget) -> Self {
        self.child_with_cancel(budget, None)
    }

    /// Create a child scope bounded by `self` with an additional optional
    /// external cancel flag that is observed live alongside parent cancellation.
    pub fn child_with_cancel(
        &self,
        budget: ScopeBudget,
        extra_cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        self.child_with_cancel_flags(budget, extra_cancel)
    }

    /// Derive a child from solver options whose absolute deadline uses system time.
    pub fn child_from_system_budget(
        &self,
        budget: ScopeBudget,
        flags: impl IntoIterator<Item = Arc<AtomicBool>>,
    ) -> Self {
        self.child_with_cancel_flags(
            budget.project_system_deadline(self.node.clock.as_ref()),
            flags,
        )
    }

    /// Extend a child scope with live cancellation sources from projected options.
    pub fn child_with_cancel_flags(
        &self,
        budget: ScopeBudget,
        flags: impl IntoIterator<Item = Arc<AtomicBool>>,
    ) -> Self {
        let now = self.node.clock.now();
        let requested_deadline = resolve_deadline(now, budget.timeout, budget.deadline);
        let effective_deadline = min_opt(self.node.deadline, requested_deadline);
        let effective_memory = min_opt(self.node.memory_limit_bytes, budget.memory_limit_bytes);
        let effective_workers = match budget.worker_limit {
            Some(req) => self.node.worker_limit.min(req),
            None => self.node.worker_limit,
        };
        // Work is monotonic (never released), so clamp the child's work limit
        // to the minimum remaining work across the ancestor chain as well.
        let parent_remaining_work = self.remaining_work();
        let effective_work = min_opt(parent_remaining_work, budget.work_limit);

        let mut extra_flags = self.node.extra_cancel_flags.clone();
        for flag in flags {
            let dup_ext = self
                .node
                .external_cancel
                .as_ref()
                .is_some_and(|e| Arc::ptr_eq(e, &flag));
            let dup_extra = extra_flags.iter().any(|e| Arc::ptr_eq(e, &flag));
            if !dup_ext && !dup_extra {
                extra_flags.push(flag);
            }
        }

        let initial_cancel =
            self.node.is_cancelled() || extra_flags.iter().any(|f| f.load(Ordering::Acquire));
        let child_node = Arc::new(ContextNode {
            parent: Some(Arc::clone(&self.node)),
            clock: Arc::clone(&self.node.clock),
            external_cancel: self.node.external_cancel.clone(),
            extra_cancel_flags: extra_flags,
            local_cancel: Arc::new(AtomicBool::new(initial_cancel)),
            children: Mutex::new(Vec::new()),
            deadline: effective_deadline,
            memory_limit_bytes: effective_memory,
            memory_used_bytes: AtomicUsize::new(0),
            memory_peak_bytes: AtomicUsize::new(0),
            worker_limit: effective_workers,
            active_workers: AtomicUsize::new(0),
            peak_workers: AtomicUsize::new(0),
            work_limit: effective_work,
            work_used: AtomicU64::new(0),
            recorded_stop: AtomicU8::new(if initial_cancel {
                StopReason::Cancelled.priority()
            } else {
                0
            }),
        });

        {
            let mut guard = self.node.children.lock().unwrap_or_else(|e| e.into_inner());
            guard.retain(|w| w.strong_count() > 0);
            guard.push(Arc::downgrade(&child_node));
        }

        // Close the TOCTOU window if `parent.cancel()` ran concurrently with
        // child registration above.
        if self.node.is_cancelled() {
            child_node.local_cancel.store(true, Ordering::Release);
            child_node.record_stop(StopReason::Cancelled);
        }

        Self { node: child_node }
    }

    /// Cooperatively cancel this scope and all of its live descendants.
    ///
    /// Cancelling a child does not cancel its parent or siblings.
    pub fn cancel(&self) {
        self.node.cancel_subtree();
    }

    /// Whether cancellation has been requested for this scope, any ancestor,
    /// or the attached external cancel flag.
    pub fn is_cancelled(&self) -> bool {
        self.node.is_cancelled()
    }

    /// Effective absolute deadline for this scope (never later than parent's).
    pub fn deadline(&self) -> Option<Instant> {
        self.node.deadline
    }

    /// Effective deadline for legacy kernels polling [`Instant::now`].
    pub fn system_deadline(&self) -> Option<Instant> {
        let deadline = self.deadline()?;
        if self.node.clock.uses_system_timeline() {
            return Some(deadline);
        }
        let target = Instant::now();
        Some(projected_deadline(
            target,
            deadline.saturating_duration_since(self.node.clock.now()),
        ))
    }

    /// Remaining wall-clock duration until deadline (`None` if no deadline is
    /// set; `Some(Duration::ZERO)` if already expired).
    pub fn remaining_time(&self) -> Option<Duration> {
        let now = self.node.clock.now();
        self.node.deadline.map(|d| d.saturating_duration_since(now))
    }

    /// Effective memory limit for this scope in bytes.
    pub fn memory_limit_bytes(&self) -> Option<usize> {
        self.node.memory_limit_bytes
    }

    /// Currently reserved memory bytes in this scope (including its descendants).
    pub fn memory_used_bytes(&self) -> usize {
        self.node.memory_used_bytes.load(Ordering::Acquire)
    }

    /// Peak reserved memory bytes observed in this scope.
    pub fn memory_peak_bytes(&self) -> usize {
        self.node.memory_peak_bytes.load(Ordering::Acquire)
    }

    /// Effective remaining memory bytes available to this scope, bounded by
    /// both this scope and every ancestor.
    pub fn remaining_memory_bytes(&self) -> Option<usize> {
        let mut min_rem: Option<usize> = None;
        let mut cursor = Some(&self.node);
        while let Some(node) = cursor {
            min_rem = min_opt(min_rem, node.remaining_memory_local());
            cursor = node.parent.as_ref();
        }
        min_rem
    }

    /// Effective concurrent worker limit for this scope.
    pub fn worker_limit(&self) -> usize {
        self.node.worker_limit
    }

    /// Currently active workers leased in this scope (including its descendants).
    pub fn active_workers(&self) -> usize {
        self.node.active_workers.load(Ordering::Acquire)
    }

    /// Remaining worker slots available to this scope, bounded by every ancestor.
    pub fn remaining_workers(&self) -> usize {
        let mut min_rem = usize::MAX;
        let mut cursor = Some(&self.node);
        while let Some(node) = cursor {
            min_rem = min_rem.min(node.remaining_workers_local());
            cursor = node.parent.as_ref();
        }
        min_rem
    }

    /// Effective deterministic work limit for this scope.
    pub fn work_limit(&self) -> Option<u64> {
        self.node.work_limit
    }

    /// Total work units charged to this scope (including its descendants).
    pub fn work_used(&self) -> u64 {
        self.node.work_used.load(Ordering::Acquire)
    }

    /// Effective remaining work units available to this scope, bounded by
    /// every ancestor.
    pub fn remaining_work(&self) -> Option<u64> {
        let mut min_rem: Option<u64> = None;
        let mut cursor = Some(&self.node);
        while let Some(node) = cursor {
            min_rem = min_opt(min_rem, node.remaining_work_local());
            cursor = node.parent.as_ref();
        }
        min_rem
    }

    /// Record a stop reason on this scope, preserving the highest-priority
    /// reason if multiple stop conditions occur.
    pub fn record_stop(&self, reason: StopReason) {
        self.node.record_stop(reason);
    }

    /// Record an OS worker spawn failure on this scope and return the canonical
    /// [`StopReason::WorkerBudgetExceeded`].
    pub fn record_worker_spawn_failure(&self) -> StopReason {
        self.record_stop(StopReason::WorkerBudgetExceeded);
        StopReason::WorkerBudgetExceeded
    }

    /// Return the highest-priority stop reason currently active or recorded on
    /// this scope (evaluating live cancel/deadline/work state alongside any
    /// previously recorded resource/numerical stop).
    pub fn stop_reason(&self) -> Option<StopReason> {
        let mut best = StopReason::from_code(self.node.recorded_stop.load(Ordering::Acquire));

        if self.node.is_cancelled() {
            best = pick_more_severe(best, StopReason::Cancelled);
            self.node.record_stop(StopReason::Cancelled);
        }

        if let Some(deadline) = self.node.deadline {
            if self.node.clock.now() >= deadline {
                best = pick_more_severe(best, StopReason::DeadlineExceeded);
                self.node.record_stop(StopReason::DeadlineExceeded);
            }
        }

        if self.is_work_exhausted() {
            best = pick_more_severe(best, StopReason::WorkBudgetExceeded);
            self.node.record_stop(StopReason::WorkBudgetExceeded);
        }

        best
    }

    /// Check whether execution should stop, returning the highest-priority
    /// [`StopReason`] if any stop condition is active.
    pub fn check(&self) -> Result<(), StopReason> {
        match self.stop_reason() {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    /// Check cancellation, deadline, and non-work recorded stop reasons
    /// without rejecting a scope solely because its work budget reached 0
    /// after completing its final unit of work.
    pub fn check_cancel_and_deadline(&self) -> Result<(), StopReason> {
        let recorded = StopReason::from_code(self.node.recorded_stop.load(Ordering::Acquire));
        let mut best = match recorded {
            Some(StopReason::WorkBudgetExceeded) | None => None,
            Some(other) => Some(other),
        };
        if self.node.is_cancelled() {
            best = pick_more_severe(best, StopReason::Cancelled);
            self.node.record_stop(StopReason::Cancelled);
        }
        if let Some(deadline) = self.node.deadline {
            if self.node.clock.now() >= deadline {
                best = pick_more_severe(best, StopReason::DeadlineExceeded);
                self.node.record_stop(StopReason::DeadlineExceeded);
            }
        }
        match best {
            Some(reason) => Err(reason),
            None => Ok(()),
        }
    }

    /// Check whether execution should stop (boolean shorthand for hot loops).
    pub fn should_stop(&self) -> bool {
        self.check().is_err()
    }

    /// Project this context onto a lightweight [`SolveControl`] for numerical
    /// kernels that only accept `SolveControl`.
    ///
    /// All cancellation sources remain live. Use [`SolveContext::check`]
    /// directly for mock clocks and resource budgets.
    pub fn as_solve_control(&self) -> SolveControl<'_> {
        SolveControl {
            deadline: self.node.deadline,
            cancel: Some(self),
        }
    }

    /// Return the external cancel flag attached to this context, if any.
    pub fn external_cancel_flag(&self) -> Option<Arc<AtomicBool>> {
        self.node.external_cancel.clone()
    }

    /// Return the live local cancellation flag for this scope (also toggled
    /// when any ancestor calls [`SolveContext::cancel`]).
    pub(crate) fn node_id(&self) -> usize {
        Arc::as_ptr(&self.node) as usize
    }

    pub fn local_cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.node.local_cancel)
    }

    /// Return all live cancellation flags observed by this scope (local +
    /// inherited external flags), deduplicated by pointer identity.
    pub fn all_cancel_flags(&self) -> Vec<Arc<AtomicBool>> {
        let mut out = vec![Arc::clone(&self.node.local_cancel)];
        if let Some(ext) = &self.node.external_cancel {
            if !out.iter().any(|f| Arc::ptr_eq(f, ext)) {
                out.push(Arc::clone(ext));
            }
        }
        for flag in &self.node.extra_cancel_flags {
            if !out.iter().any(|f| Arc::ptr_eq(f, flag)) {
                out.push(Arc::clone(flag));
            }
        }
        out
    }

    /// Atomically reserve `bytes` of memory across this scope and every
    /// ancestor.
    ///
    /// Returns an RAII [`MemoryLease`] that automatically releases `bytes` on
    /// `Drop`. If any ancestor's limit would be exceeded, all partial
    /// reservations are rolled back before returning
    /// `Err(StopReason::MemoryBudgetExceeded)`.
    pub fn try_reserve_memory(&self, bytes: usize) -> Result<MemoryLease, StopReason> {
        if let Some(ext_stop) = self.external_stop_reason() {
            return Err(ext_stop);
        }
        if bytes == 0 {
            return Ok(MemoryLease {
                node: Arc::clone(&self.node),
                bytes: 0,
            });
        }

        for (acquired, node) in self.ancestor_chain().enumerate() {
            if !try_add_bounded_usize(
                &node.memory_used_bytes,
                &node.memory_peak_bytes,
                node.memory_limit_bytes,
                bytes,
            ) {
                for rollback in self.ancestor_chain().take(acquired) {
                    rollback
                        .memory_used_bytes
                        .fetch_sub(bytes, Ordering::AcqRel);
                }
                self.node.record_stop(StopReason::MemoryBudgetExceeded);
                return Err(StopReason::MemoryBudgetExceeded);
            }
        }

        Ok(MemoryLease {
            node: Arc::clone(&self.node),
            bytes,
        })
    }

    /// Atomically acquire `count` concurrent worker slots across this scope
    /// and every ancestor.
    ///
    /// Returns an RAII [`WorkerLease`] that releases the slots on `Drop`. If
    /// any ancestor's worker limit would be exceeded, partial acquisitions are
    /// rolled back and `Err(StopReason::WorkerBudgetExceeded)` is returned.
    pub fn try_acquire_workers(&self, count: usize) -> Result<WorkerLease, StopReason> {
        if let Some(ext_stop) = self.external_stop_reason() {
            return Err(ext_stop);
        }
        if count == 0 {
            return Ok(WorkerLease {
                node: Arc::clone(&self.node),
                count: 0,
            });
        }

        for (acquired, node) in self.ancestor_chain().enumerate() {
            if !try_add_bounded_usize(
                &node.active_workers,
                &node.peak_workers,
                Some(node.worker_limit),
                count,
            ) {
                for rollback in self.ancestor_chain().take(acquired) {
                    rollback.active_workers.fetch_sub(count, Ordering::AcqRel);
                }
                self.node.record_stop(StopReason::WorkerBudgetExceeded);
                return Err(StopReason::WorkerBudgetExceeded);
            }
        }

        Ok(WorkerLease {
            node: Arc::clone(&self.node),
            count,
        })
    }

    /// Charge `units` of deterministic work across this scope and every
    /// ancestor.
    ///
    /// Returns the updated `work_used` on this scope. If an external stop is
    /// already active, returns that higher-priority [`StopReason`] without
    /// charging. If charging would exceed `work_limit` on this scope or any
    /// ancestor, rolls back partial charges, records
    /// [`StopReason::WorkBudgetExceeded`], and returns `Err`.
    pub fn charge_work(&self, units: u64) -> Result<u64, StopReason> {
        if let Some(ext_stop) = self.external_stop_reason() {
            return Err(ext_stop);
        }
        if units == 0 {
            if self.is_work_exhausted() {
                self.node.record_stop(StopReason::WorkBudgetExceeded);
                return Err(StopReason::WorkBudgetExceeded);
            }
            return Ok(self.node.work_used.load(Ordering::Acquire));
        }

        let mut self_after = 0u64;
        for (idx, node) in self.ancestor_chain().enumerate() {
            match try_add_bounded_u64(&node.work_used, node.work_limit, units) {
                Some(next) => {
                    if idx == 0 {
                        self_after = next;
                    }
                }
                None => {
                    for rollback in self.ancestor_chain().take(idx) {
                        rollback.work_used.fetch_sub(units, Ordering::AcqRel);
                    }
                    self.node.record_stop(StopReason::WorkBudgetExceeded);
                    return Err(StopReason::WorkBudgetExceeded);
                }
            }
        }

        Ok(self_after)
    }

    /// Capture a diagnostic snapshot of this scope's current state.
    pub fn snapshot(&self) -> ContextSnapshot {
        ContextSnapshot {
            memory_used_bytes: self.memory_used_bytes(),
            memory_peak_bytes: self.memory_peak_bytes(),
            memory_limit_bytes: self.memory_limit_bytes(),
            active_workers: self.active_workers(),
            peak_workers: self.node.peak_workers.load(Ordering::Acquire),
            worker_limit: self.worker_limit(),
            work_used: self.work_used(),
            work_limit: self.work_limit(),
            cancelled: self.is_cancelled(),
            stop_reason: self.stop_reason(),
        }
    }

    fn external_stop_reason(&self) -> Option<StopReason> {
        if self.node.is_cancelled() {
            self.node.record_stop(StopReason::Cancelled);
            return Some(StopReason::Cancelled);
        }
        if let Some(deadline) = self.node.deadline {
            if self.node.clock.now() >= deadline {
                self.node.record_stop(StopReason::DeadlineExceeded);
                return Some(StopReason::DeadlineExceeded);
            }
        }
        None
    }

    fn is_work_exhausted(&self) -> bool {
        let mut cursor = Some(&self.node);
        while let Some(node) = cursor {
            if let Some(limit) = node.work_limit {
                if node.work_used.load(Ordering::Acquire) >= limit {
                    return true;
                }
            }
            cursor = node.parent.as_ref();
        }
        false
    }

    fn ancestor_chain(&self) -> impl Iterator<Item = &ContextNode> {
        std::iter::successors(Some(self.node.as_ref()), |node| node.parent.as_deref())
    }
}

/// RAII memory reservation lease tied to a [`SolveContext`] and its ancestors.
///
/// Dropping the lease releases all reserved bytes atomically across the entire
/// ancestor chain (panic-safe, zero leak).
#[derive(Debug)]
pub struct MemoryLease {
    node: Arc<ContextNode>,
    bytes: usize,
}

impl MemoryLease {
    /// Number of bytes currently held by this lease.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Reserve additional bytes under the same ancestors. Failure leaves
    /// the existing reservation intact, including on arithmetic overflow.
    pub fn try_grow(&mut self, additional: usize) -> Result<(), StopReason> {
        let ctx = SolveContext {
            node: Arc::clone(&self.node),
        };
        let mut extra = ctx.try_reserve_memory(additional)?;
        // The checked atomic sum already includes the previous reservation.
        self.bytes += extra.bytes;
        extra.bytes = 0;
        Ok(())
    }

    /// Shrink this lease to `new_bytes` (no-op if `new_bytes >= self.bytes`),
    /// immediately returning the difference to the context ledger.
    pub fn shrink(&mut self, new_bytes: usize) {
        if new_bytes < self.bytes {
            let delta = self.bytes - new_bytes;
            release_memory_chain(&self.node, delta);
            self.bytes = new_bytes;
        }
    }

    /// Explicitly release all reserved bytes before drop.
    pub fn release(mut self) {
        if self.bytes > 0 {
            release_memory_chain(&self.node, self.bytes);
            self.bytes = 0;
        }
    }
}

impl Drop for MemoryLease {
    fn drop(&mut self) {
        if self.bytes > 0 {
            release_memory_chain(&self.node, self.bytes);
            self.bytes = 0;
        }
    }
}

/// RAII worker-slot lease tied to a [`SolveContext`] and its ancestors.
///
/// Dropping the lease releases all held worker slots atomically across the
/// entire ancestor chain.
#[derive(Debug)]
pub struct WorkerLease {
    node: Arc<ContextNode>,
    count: usize,
}

impl WorkerLease {
    /// Derive a scope under the reserving context without exposing the parent
    /// or acquiring additional worker slots.
    pub fn child_context_with_cancel_flags(
        &self,
        budget: ScopeBudget,
        flags: impl IntoIterator<Item = Arc<AtomicBool>>,
    ) -> SolveContext {
        self.context().child_with_cancel_flags(budget, flags)
    }

    /// Check external stops using the reserving scope's clock.
    pub fn external_stop_requested(&self) -> bool {
        matches!(
            self.context().check_cancel_and_deadline(),
            Err(StopReason::Cancelled | StopReason::DeadlineExceeded)
        )
    }

    fn context(&self) -> SolveContext {
        SolveContext {
            node: Arc::clone(&self.node),
        }
    }

    /// Number of worker slots currently held by this lease.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Explicitly release all held worker slots before drop.
    pub fn release(mut self) {
        if self.count > 0 {
            release_workers_chain(&self.node, self.count);
            self.count = 0;
        }
    }
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        if self.count > 0 {
            release_workers_chain(&self.node, self.count);
            self.count = 0;
        }
    }
}

fn release_memory_chain(start: &Arc<ContextNode>, bytes: usize) {
    let mut cursor = Some(start);
    while let Some(node) = cursor {
        node.memory_used_bytes.fetch_sub(bytes, Ordering::AcqRel);
        cursor = node.parent.as_ref();
    }
}

fn release_workers_chain(start: &Arc<ContextNode>, count: usize) {
    let mut cursor = Some(start);
    while let Some(node) = cursor {
        node.active_workers.fetch_sub(count, Ordering::AcqRel);
        cursor = node.parent.as_ref();
    }
}

fn resolve_deadline(
    now: Instant,
    timeout: Option<Duration>,
    deadline: Option<Instant>,
) -> Option<Instant> {
    let from_timeout = timeout.map(|d| projected_deadline(now, d));
    min_opt(deadline, from_timeout)
}

fn min_opt<T: Ord>(a: Option<T>, b: Option<T>) -> Option<T> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn pick_more_severe(current: Option<StopReason>, candidate: StopReason) -> Option<StopReason> {
    match current {
        Some(existing) => Some(existing.more_severe(candidate)),
        None => Some(candidate),
    }
}

fn try_add_bounded_usize(
    used: &AtomicUsize,
    peak: &AtomicUsize,
    limit: Option<usize>,
    delta: usize,
) -> bool {
    let mut cur = used.load(Ordering::Acquire);
    loop {
        let Some(next) = cur.checked_add(delta) else {
            return false;
        };
        if let Some(cap) = limit {
            if next > cap {
                return false;
            }
        }
        match used.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                peak.fetch_max(next, Ordering::AcqRel);
                return true;
            }
            Err(actual) => cur = actual,
        }
    }
}

fn try_add_bounded_u64(used: &AtomicU64, limit: Option<u64>, delta: u64) -> Option<u64> {
    let mut cur = used.load(Ordering::Acquire);
    loop {
        let next = cur.checked_add(delta)?;
        if let Some(cap) = limit {
            if next > cap {
                return None;
            }
        }
        match used.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(next),
            Err(actual) => cur = actual,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn projected_control_polls_each_live_cancel_source() {
        for trigger in 0..3 {
            let external = Arc::new(AtomicBool::new(false));
            let added = Arc::new(AtomicBool::new(false));
            let root = SolveContext::root_with_cancel(ScopeBudget::new(), Some(external.clone()));
            let child = root.child_with_cancel(ScopeBudget::new(), Some(added.clone()));
            let control = child.as_solve_control();
            assert!(control.check().is_ok());
            match trigger {
                0 => root.cancel(),
                1 => external.store(true, Ordering::Release),
                _ => added.store(true, Ordering::Release),
            }
            assert!(matches!(
                control.check(),
                Err(crate::NumericError::Cancelled)
            ));
        }
    }

    #[test]
    fn child_deadline_never_exceeds_parent_with_mock_clock() {
        let clock = Arc::new(MockClock::new());
        let root = SolveContext::root_with_clock(
            ScopeBudget::new().with_timeout(Duration::from_secs(10)),
            clock.clone(),
            None,
        );
        let root_dl = root.deadline().unwrap();

        // Child asks for a longer timeout (60s) -> strictly clamped to parent (10s).
        let child_longer = root.child(ScopeBudget::new().with_timeout(Duration::from_secs(60)));
        assert_eq!(child_longer.deadline(), Some(root_dl));

        // Child asks for no timeout -> inherits parent deadline.
        let child_inherit = root.child(ScopeBudget::new());
        assert_eq!(child_inherit.deadline(), Some(root_dl));

        // Child asks for a shorter timeout (3s) -> narrowed to 3s.
        let child_shorter = root.child(ScopeBudget::new().with_timeout(Duration::from_secs(3)));
        assert_eq!(
            child_shorter.deadline(),
            Some(clock.now() + Duration::from_secs(3))
        );

        // Advance mock clock to 4s: shorter child expires, root & longer child stay alive.
        clock.advance(Duration::from_secs(4));
        assert_eq!(child_shorter.check(), Err(StopReason::DeadlineExceeded));
        assert_eq!(root.check(), Ok(()));
        assert_eq!(child_longer.check(), Ok(()));

        // Advance mock clock past 10s: root and all descendants expire.
        clock.advance(Duration::from_secs(6));
        assert_eq!(root.check(), Err(StopReason::DeadlineExceeded));
        assert_eq!(child_longer.check(), Err(StopReason::DeadlineExceeded));
        assert_eq!(child_inherit.check(), Err(StopReason::DeadlineExceeded));
    }

    #[test]
    fn cooperative_cancellation_propagates_downward_only() {
        let root = SolveContext::root(ScopeBudget::new());
        let child_a = root.child(ScopeBudget::new());
        let grandchild_a = child_a.child(ScopeBudget::new());
        let child_b = root.child(ScopeBudget::new());

        // Cancelling child_a cancels grandchild_a, but not root or child_b.
        child_a.cancel();
        assert_eq!(child_a.check(), Err(StopReason::Cancelled));
        assert_eq!(grandchild_a.check(), Err(StopReason::Cancelled));
        assert_eq!(root.check(), Ok(()));
        assert_eq!(child_b.check(), Ok(()));

        // Cancelling root cancels child_b and any newly created child.
        root.cancel();
        assert_eq!(root.check(), Err(StopReason::Cancelled));
        assert_eq!(child_b.check(), Err(StopReason::Cancelled));
        let late_child = root.child(ScopeBudget::new());
        assert_eq!(late_child.check(), Err(StopReason::Cancelled));
    }

    #[test]
    fn external_cancel_flag_propagates_to_entire_tree() {
        let flag = Arc::new(AtomicBool::new(false));
        let root = SolveContext::root_with_cancel(ScopeBudget::new(), Some(flag.clone()));
        let child = root.child(ScopeBudget::new());
        let grandchild = child.child(ScopeBudget::new());

        assert_eq!(grandchild.check(), Ok(()));
        flag.store(true, Ordering::Release);
        assert_eq!(root.check(), Err(StopReason::Cancelled));
        assert_eq!(child.check(), Err(StopReason::Cancelled));
        assert_eq!(grandchild.check(), Err(StopReason::Cancelled));
    }

    #[test]
    fn unrepresentable_duration_expires_both_root_and_child() {
        let budget = ScopeBudget::new().with_timeout(Duration::MAX);
        let root = SolveContext::default();
        for scope in [root.child(budget.clone()), SolveContext::root(budget)] {
            assert_eq!(scope.check(), Err(StopReason::DeadlineExceeded));
        }
        assert_eq!(root.check(), Ok(()));
    }

    #[test]
    fn growing_lease_rolls_back_without_losing_existing_capacity() {
        let root = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(12));
        let child = root.child(ScopeBudget::new());
        let sibling = root.try_reserve_memory(4).unwrap();
        let mut lease = child.try_reserve_memory(5).unwrap();
        lease.try_grow(3).unwrap();
        for delta in [1, usize::MAX] {
            assert_eq!(lease.try_grow(delta), Err(StopReason::MemoryBudgetExceeded));
            assert_eq!(lease.bytes(), 8);
            assert_eq!(child.memory_used_bytes(), 8);
            assert_eq!(root.memory_used_bytes(), 12);
        }
        drop(sibling);
        root.cancel();
        assert_eq!(lease.try_grow(1), Err(StopReason::Cancelled));
        drop(lease);
        assert_eq!(root.memory_used_bytes(), 0);
    }

    #[test]
    fn memory_lease_hierarchy_strict_narrowing_and_rollback() {
        let root = SolveContext::root(ScopeBudget::new().with_memory_limit_bytes(1000));
        // Child requests 2000 -> clamped to parent's 1000.
        let child_a = root.child(ScopeBudget::new().with_memory_limit_bytes(2000));
        assert_eq!(child_a.memory_limit_bytes(), Some(1000));

        // Sibling requests 600 -> narrowed to 600.
        let child_b = root.child(ScopeBudget::new().with_memory_limit_bytes(600));
        assert_eq!(child_b.memory_limit_bytes(), Some(600));

        let mut lease_a = child_a.try_reserve_memory(700).expect("700 <= 1000");
        assert_eq!(root.memory_used_bytes(), 700);
        assert_eq!(child_b.remaining_memory_bytes(), Some(300));

        // Sibling tries to reserve 400 (within child_b's 600, but exceeds root's 300 remaining).
        // Must fail AND roll back child_b's local reservation to 0 (no lease leak).
        assert_eq!(
            child_b.try_reserve_memory(400).unwrap_err(),
            StopReason::MemoryBudgetExceeded
        );
        assert_eq!(child_b.memory_used_bytes(), 0);
        assert_eq!(root.memory_used_bytes(), 700);
        // Parent itself is not poisoned by child_b's denied reservation.
        assert_eq!(root.check(), Ok(()));

        // Shrinking lease_a releases bytes immediately across the ancestor chain.
        lease_a.shrink(500);
        assert_eq!(lease_a.bytes(), 500);
        assert_eq!(root.memory_used_bytes(), 500);
        assert_eq!(root.memory_peak_bytes(), 700);

        // Now child_b can reserve 400 (500 + 400 <= 1000).
        let lease_b = child_b.try_reserve_memory(400).expect("500 + 400 <= 1000");
        assert_eq!(root.memory_used_bytes(), 900);
        assert_eq!(root.memory_peak_bytes(), 900);

        drop(lease_a);
        drop(lease_b);
        assert_eq!(root.memory_used_bytes(), 0);
        assert_eq!(child_a.memory_used_bytes(), 0);
        assert_eq!(child_b.memory_used_bytes(), 0);
    }

    #[test]
    fn worker_lease_hierarchy_and_spawn_failure_rollback() {
        let root = SolveContext::root(ScopeBudget::new().with_worker_limit(4));
        // Child requests 16 workers -> clamped to parent's 4.
        let child = root.child(ScopeBudget::new().with_worker_limit(16));
        assert_eq!(child.worker_limit(), 4);

        let lease1 = child.try_acquire_workers(3).expect("3 <= 4");
        assert_eq!(root.active_workers(), 3);
        assert_eq!(child.remaining_workers(), 1);

        // Requesting 2 more fails and rolls back cleanly.
        assert_eq!(
            child.try_acquire_workers(2).unwrap_err(),
            StopReason::WorkerBudgetExceeded
        );
        assert_eq!(child.active_workers(), 3);
        assert_eq!(root.active_workers(), 3);

        // Fault injection: simulate OS thread spawn failure after acquiring 1 slot.
        {
            let lease_for_spawn = child.try_acquire_workers(1).expect("3 + 1 <= 4");
            assert_eq!(root.active_workers(), 4);
            let spawn_result: Result<(), &str> = Err("EAGAIN");
            if spawn_result.is_err() {
                drop(lease_for_spawn);
                assert_eq!(
                    child.record_worker_spawn_failure(),
                    StopReason::WorkerBudgetExceeded
                );
            }
        }
        // Lease rolled back even though spawn failed.
        assert_eq!(root.active_workers(), 3);
        assert_eq!(child.stop_reason(), Some(StopReason::WorkerBudgetExceeded));

        lease1.release();
        assert_eq!(root.active_workers(), 0);
    }

    #[test]
    fn work_budget_hierarchy_no_reset_and_rollback() {
        let root = SolveContext::root(ScopeBudget::new().with_work_limit(100));
        assert_eq!(root.charge_work(40), Ok(40));

        // Child asks for 90 -> clamped to parent's remaining 60 (never resets to 100).
        let child = root.child(ScopeBudget::new().with_work_limit(90));
        assert_eq!(child.work_limit(), Some(60));
        assert_eq!(child.charge_work(50), Ok(50));
        assert_eq!(root.work_used(), 90);

        // Charging 20 more exceeds both child (50+20>60) and root (90+20>100); rolled back.
        assert_eq!(child.charge_work(20), Err(StopReason::WorkBudgetExceeded));
        assert_eq!(child.work_used(), 50);
        assert_eq!(root.work_used(), 90);

        // Charging the exact remaining 10 succeeds, then work is exhausted.
        assert_eq!(child.charge_work(10), Ok(60));
        assert_eq!(root.work_used(), 100);
        assert_eq!(root.check(), Err(StopReason::WorkBudgetExceeded));
        assert_eq!(child.check(), Err(StopReason::WorkBudgetExceeded));
    }

    #[test]
    fn stop_reason_priority_under_multi_resource_contention() {
        let clock = Arc::new(MockClock::new());
        let ctx = SolveContext::root_with_clock(
            ScopeBudget::new()
                .with_timeout(Duration::from_secs(5))
                .with_memory_limit_bytes(100)
                .with_worker_limit(1)
                .with_work_limit(10),
            clock.clone(),
            None,
        );

        // 1. NumericalError (lowest priority)
        ctx.record_stop(StopReason::NumericalError);
        assert_eq!(ctx.stop_reason(), Some(StopReason::NumericalError));

        // 2. WorkBudgetExceeded overrides NumericalError
        assert_eq!(ctx.charge_work(20), Err(StopReason::WorkBudgetExceeded));
        assert_eq!(ctx.stop_reason(), Some(StopReason::WorkBudgetExceeded));

        // 3. WorkerBudgetExceeded overrides WorkBudgetExceeded
        assert_eq!(
            ctx.try_acquire_workers(2).unwrap_err(),
            StopReason::WorkerBudgetExceeded
        );
        assert_eq!(ctx.stop_reason(), Some(StopReason::WorkerBudgetExceeded));

        // 4. MemoryBudgetExceeded overrides WorkerBudgetExceeded
        assert_eq!(
            ctx.try_reserve_memory(200).unwrap_err(),
            StopReason::MemoryBudgetExceeded
        );
        assert_eq!(ctx.stop_reason(), Some(StopReason::MemoryBudgetExceeded));

        // 5. DeadlineExceeded overrides MemoryBudgetExceeded
        clock.advance(Duration::from_secs(5));
        assert_eq!(ctx.stop_reason(), Some(StopReason::DeadlineExceeded));

        // 6. Cancelled overrides DeadlineExceeded (highest priority)
        ctx.cancel();
        assert_eq!(ctx.stop_reason(), Some(StopReason::Cancelled));

        // Recording a lower-priority reason afterward never downgrades Cancelled.
        ctx.record_stop(StopReason::NumericalError);
        assert_eq!(ctx.stop_reason(), Some(StopReason::Cancelled));
    }

    #[test]
    fn concurrent_memory_and_worker_leases_never_overshoot_or_leak() {
        let root = SolveContext::root(
            ScopeBudget::new()
                .with_memory_limit_bytes(500)
                .with_worker_limit(2),
        );

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let child = root.child(
                    ScopeBudget::new()
                        .with_memory_limit_bytes(400)
                        .with_worker_limit(2),
                );
                thread::spawn(move || {
                    for _ in 0..50 {
                        if let Ok(w) = child.try_acquire_workers(1) {
                            if let Ok(m) = child.try_reserve_memory(200) {
                                assert!(child.memory_used_bytes() <= 400);
                                assert!(child.active_workers() <= 2);
                                drop(m);
                            }
                            drop(w);
                        }
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().expect("worker thread must not panic");
        }

        let snap = root.snapshot();
        assert_eq!(snap.memory_used_bytes, 0, "no memory lease leak");
        assert!(
            snap.memory_peak_bytes <= 500,
            "memory peak stayed within cap"
        );
        assert_eq!(snap.active_workers, 0, "no worker lease leak");
        assert!(snap.peak_workers <= 2, "worker peak stayed within cap");
    }
}
