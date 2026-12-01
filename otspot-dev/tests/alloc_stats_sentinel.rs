//! Sentinel for the env-gated allocation counters (`otspot_dev::allocstats`,
//! Issue #121).
//!
//! The allocator under test is exercised through the `GlobalAlloc` trait
//! methods directly (the integration-test binary keeps the system global
//! allocator; only the bench binaries install `CountedMiMalloc` globally).
//! Counting is asserted on exact layout sizes because the counters record
//! requested bytes, not allocator usable bytes.
//!
//! Red on base: the module does not exist there, so the overlay fails to
//! compile (the CI sentinel gate counts build errors as red).

use std::alloc::{GlobalAlloc, Layout};

use otspot_dev::allocstats::{self, CountedMiMalloc};

/// Layout helpers: exact sizes, align 8, no padding math involved.
fn small_layout() -> Layout {
    Layout::from_size_align(4096, 8).unwrap()
}
fn large_layout() -> Layout {
    Layout::from_size_align(8192, 8).unwrap()
}
fn grow_from_layout() -> Layout {
    Layout::from_size_align(2048, 8).unwrap()
}
const GROW_TO: usize = 4096;

/// sentinel: allocstats の record leg 帳簿 (alloc/free の fetch_add) か
/// ゲート既定値を revert すると下記の exact snapshot assert のいずれかが
/// fail する。base overlay にはモジュール自体が無くビルド不可。
#[test]
fn alloc_stats_gate_and_leg_bookkeeping() {
    let counted = CountedMiMalloc;

    // Phase 1 — default (no env, init not called): gate off, counters frozen
    // at zero even while real allocation happens through the wrapper.
    allocstats::reset();
    assert!(!allocstats::enabled(), "default gate must be off");
    unsafe {
        let p = counted.alloc(small_layout());
        assert!(!p.is_null());
        counted.dealloc(p, small_layout());
    }
    let s = allocstats::snapshot();
    assert_eq!(
        (s.alloc_bytes, s.alloc_count, s.free_bytes, s.free_count),
        (0, 0, 0, 0),
        "gate-off runs must never touch the counters"
    );

    // Phase 2 — gate on: exact per-leg totals for alloc / alloc_zeroed /
    // dealloc / realloc (realloc = free(old) + alloc(new), see module docs).
    std::env::set_var("OTSPOT_ALLOC_STATS", "1");
    allocstats::init_from_env();
    assert!(allocstats::enabled());
    allocstats::reset();
    unsafe {
        let p = counted.alloc(small_layout());
        let z = counted.alloc_zeroed(large_layout());
        counted.dealloc(p, small_layout());
        counted.dealloc(z, large_layout());
        let r = counted.alloc(grow_from_layout());
        let r2 = counted.realloc(r, grow_from_layout(), GROW_TO);
        counted.dealloc(r2, Layout::from_size_align(GROW_TO, 8).unwrap());
    }
    let s = allocstats::snapshot();
    assert_eq!(s.alloc_count, 4, "alloc + zeroed + grow-alloc legs");
    assert_eq!(s.alloc_bytes, 4096 + 8192 + 2048 + GROW_TO as u64);
    assert_eq!(s.free_count, 4, "dealloc x3 + realloc-shrink leg");
    assert_eq!(s.free_bytes, 4096 + 8192 + 2048 + GROW_TO as u64);

    // Phase 3 — gate back off: counters stay frozen at the reset point.
    std::env::set_var("OTSPOT_ALLOC_STATS", "0");
    allocstats::init_from_env();
    assert!(!allocstats::enabled());
    allocstats::reset();
    unsafe {
        let p = counted.alloc(large_layout());
        counted.dealloc(p, large_layout());
    }
    let s = allocstats::snapshot();
    assert_eq!(
        (s.alloc_bytes, s.alloc_count, s.free_bytes, s.free_count),
        (0, 0, 0, 0),
        "turning the gate back off must stop counting again"
    );
}
