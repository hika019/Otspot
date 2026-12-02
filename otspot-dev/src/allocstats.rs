//! Env-gated allocation accounting for the dev bench binaries (issue 121).
//!
//! `CountedMiMalloc` wraps `mimalloc::MiMalloc` and adds cumulative
//! allocation byte / call counters. The gate is a single `AtomicBool` read
//! (`Ordering::Relaxed`, a hot cache line): with the gate off — the default
//! for every existing bench path — each allocation costs one load plus one
//! untaken branch and the counters are never touched. The gate is frozen at
//! process start from `OTSPOT_ALLOC_STATS=1|true` via [`init_from_env`], so
//! it cannot flip while other threads are mid-allocation.
//!
//! Deliberate accounting limits (MVP scope, stated so downstream JSONL
//! readers never read these numbers as an allocator-true census):
//! - `realloc` is recorded as one free of the old size plus one alloc of the
//!   new size, regardless of whether mimalloc grew the block in place.
//!   Call counts therefore double-count in-place growth.
//! - counters are cumulative bytes *requested* (layout size), not usable
//!   bytes, and exclude allocator metadata.
//!
//! Output is the bench binary's responsibility (key:value / `ALLOC_STATS:`
//! lines only when [`enabled`] is true) so production crates — which never
//! install this allocator — are unaffected.

use std::alloc::{GlobalAlloc, Layout};
use std::env;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use mimalloc::MiMalloc;

/// Gate frozen at startup. `false` keeps every record path out of the hot
/// loop (one relaxed load + branch per allocator call).
static GATE_ON: AtomicBool = AtomicBool::new(false);

/// Cumulative bytes requested across `alloc` / `alloc_zeroed` / `realloc`
/// growth legs (see module docs for the realloc convention).
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
/// Number of recorded allocation legs.
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
/// Cumulative bytes released across `dealloc` / `realloc` shrink legs.
static FREE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Number of recorded deallocation legs.
static FREE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Environment variable enabling the counters (`1` or `true`, case
/// insensitive). Same convention as the other `OTSPOT_*` diag switches.
const ENABLE_ENV: &str = "OTSPOT_ALLOC_STATS";

/// Cumulative snapshot of the allocation counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocStats {
    /// Bytes requested by recorded allocation legs.
    pub alloc_bytes: u64,
    /// Recorded allocation legs.
    pub alloc_count: u64,
    /// Bytes released by recorded deallocation legs.
    pub free_bytes: u64,
    /// Recorded deallocation legs.
    pub free_count: u64,
}

/// True when the env gate was enabled at [`init_from_env`] time.
pub fn enabled() -> bool {
    GATE_ON.load(Ordering::Relaxed)
}

/// Reads the `ENABLE_ENV` gate flag and freezes it. Call once at process start,
/// before any threaded work, so the gate value is stable for the run.
pub fn init_from_env() {
    let on = env::var(ENABLE_ENV)
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    GATE_ON.store(on, Ordering::Relaxed);
}

/// Zeroes all counters. Bench binaries call this before the measured region
/// so a snapshot after the region reports only that region's traffic.
pub fn reset() {
    ALLOC_BYTES.store(0, Ordering::Relaxed);
    ALLOC_COUNT.store(0, Ordering::Relaxed);
    FREE_BYTES.store(0, Ordering::Relaxed);
    FREE_COUNT.store(0, Ordering::Relaxed);
}

/// Reads the four counters (relaxed; no ordering against the measured work,
/// only against other threads' eventual visibility).
pub fn snapshot() -> AllocStats {
    AllocStats {
        alloc_bytes: ALLOC_BYTES.load(Ordering::Relaxed),
        alloc_count: ALLOC_COUNT.load(Ordering::Relaxed),
        free_bytes: FREE_BYTES.load(Ordering::Relaxed),
        free_count: FREE_COUNT.load(Ordering::Relaxed),
    }
}

/// MiMalloc with cumulative counters; gate semantics in the module docs.
pub struct CountedMiMalloc;

impl CountedMiMalloc {
    fn record_alloc(size: usize) {
        ALLOC_BYTES.fetch_add(size as u64, Ordering::Relaxed);
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    fn record_free(size: usize) {
        FREE_BYTES.fetch_add(size as u64, Ordering::Relaxed);
        FREE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountedMiMalloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if enabled() {
            Self::record_alloc(layout.size());
        }
        unsafe { MiMalloc.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if enabled() {
            Self::record_alloc(layout.size());
        }
        unsafe { MiMalloc.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if enabled() {
            Self::record_free(layout.size());
        }
        unsafe { MiMalloc.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if enabled() {
            // Module doc: one free leg (old size) + one alloc leg (new size).
            Self::record_free(layout.size());
            Self::record_alloc(new_size);
        }
        unsafe { MiMalloc.realloc(ptr, layout, new_size) }
    }
}
