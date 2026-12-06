//! Test-only panic probe, compiled only with the `panic-probe` feature.
//!
//! A fit whose first input value is [`AT_ENTRY`] panics when its data is
//! read; one whose first value is [`AT_CHECKPOINT`] panics at its first
//! progress checkpoint, after the JavaScript callback has run. Both are real
//! Rust panics, which trap on wasm32 (`panic = "abort"`), so the package
//! tests can check that a panic poisons the module. The default build, and
//! so the published package, contains none of this: the tarball test checks
//! that the packed wasm lacks [`panic_probe`]'s export.

use std::sync::atomic::{AtomicBool, Ordering};
use wasm_bindgen::prelude::*;

/// First input value that panics on entry.
const AT_ENTRY: f64 = 7.125_376_049_018_3;
/// First input value that panics at the first progress checkpoint.
const AT_CHECKPOINT: f64 = 7.250_918_337_604_1;

static ARMED: AtomicBool = AtomicBool::new(false);

/// The probe's sentinels, exported so tests (and the tarball check) can see
/// whether a build has the probe: `[atEntry, atCheckpoint]`.
#[wasm_bindgen]
pub fn panic_probe() -> Vec<f64> {
    vec![AT_ENTRY, AT_CHECKPOINT]
}

pub(crate) fn on_input(data: &[f64]) {
    match data.first() {
        Some(&v) if v == AT_ENTRY => panic!("raso panic probe: at entry"),
        Some(&v) if v == AT_CHECKPOINT => ARMED.store(true, Ordering::Relaxed),
        _ => {}
    }
}

pub(crate) fn at_checkpoint() {
    if ARMED.swap(false, Ordering::Relaxed) {
        panic!("raso panic probe: at a checkpoint");
    }
}
