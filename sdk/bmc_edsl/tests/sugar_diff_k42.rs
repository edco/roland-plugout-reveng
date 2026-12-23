//! Sugar-port differential for k42 (DSP5 `stock:42`): the stereo/layout-table
//! builders must be bit-exact against the hand-unrolled baselines under the
//! IR interpreter (see `common::assert_bit_exact`). Ports land per kernel;
//! each section gets a test here as it is ported.

#![allow(dead_code)]

mod common;

mod k42_dsp5_example {
    include!("../../../../mc-1r1/dsp/k42_dsp5.rs");
}
use k42_dsp5_example::*;

#[test]
fn k42_band_bank_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_band_bank(),
        &build_k42_band_bank_baseline(),
        32,
    );
}

#[test]
fn k42_band_bank2_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_band_bank2(),
        &build_k42_band_bank2_baseline(),
        32,
    );
}

#[test]
fn k42_resonator_bank_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_resonator_bank(),
        &build_k42_resonator_bank_baseline(),
        32,
    );
}

#[test]
fn k42_resonator_bank_ext_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_resonator_bank_ext(),
        &build_k42_resonator_bank_ext_baseline(),
        32,
    );
}
