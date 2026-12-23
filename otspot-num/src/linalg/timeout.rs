//! タイムアウト + キャンセル管理
//!
//! `TimeoutCtx` は全ソルバーで共通のタイムアウト管理ヘルパー。

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

/// タイムアウト + キャンセルを一元管理するヘルパー
pub struct TimeoutCtx {
    pub deadline: Option<Instant>,
    pub cancel: Arc<AtomicBool>,
    pub extra_cancel_flags: Vec<Arc<AtomicBool>>,
}

impl TimeoutCtx {
    /// Construct from solver-independent primitives.
    pub fn new(
        deadline: Option<Instant>,
        timeout_secs: Option<f64>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Self {
        let deadline = deadline.or_else(|| {
            timeout_secs.map(|seconds| {
                let now = Instant::now();
                Duration::try_from_secs_f64(seconds)
                    .ok()
                    .and_then(|d| now.checked_add(d))
                    .unwrap_or(now)
            })
        });
        let cancel = cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        Self {
            deadline,
            cancel,
            extra_cancel_flags: Vec::new(),
        }
    }

    /// Attach additional live cancellation flags to poll alongside `cancel`.
    pub fn with_extra_cancel_flags(mut self, extra_cancel_flags: Vec<Arc<AtomicBool>>) -> Self {
        self.extra_cancel_flags = extra_cancel_flags;
        self
    }

    #[inline]
    pub fn should_stop(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
            || self
                .extra_cancel_flags
                .iter()
                .any(|f| f.load(Ordering::Relaxed))
            || self.deadline.is_some_and(|d| Instant::now() >= d)
    }
}

/// Returns `true` if `deadline` is set and the current time has passed it.
#[inline]
pub fn deadline_reached(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}
