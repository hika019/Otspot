//! Dev/test utilities for the otspot solver workspace.
//!
//! This crate is `publish = false`.  It contains helpers used only by
//! integration tests, benchmarks, and development binaries — never by
//! production crates.

pub mod allocstats;
pub mod audit;
pub mod bench_utils;
pub mod lpworkstats;
pub mod screening;
