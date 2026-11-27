//! Shared helpers for the jouleon-core integration and property tests.
#![allow(dead_code)]

/// Asserts `|got − want| ≤ max(abs, rel · |want|)` and prints both values on failure.
#[track_caller]
pub fn assert_close(got: f64, want: f64, rel: f64, abs: f64) {
    let tol = abs.max(rel * want.abs());
    assert!(
        (got - want).abs() <= tol,
        "got {got:e}, want {want:e} (|diff| = {:e}, tol = {tol:e}, rel = {rel:e}, abs = {abs:e})",
        (got - want).abs()
    );
}

/// Number of cases per property. Modest so that the whole `cargo test` stays fast in debug.
pub const CASES: u32 = 64;
