//! Sugar-port differential for k42 (DSP5 `stock:42`): the stereo/layout-table
//! builders must be bit-exact against the hand-unrolled baselines under the
//! IR interpreter (see `common::assert_bit_exact`). Ports land per kernel;
//! each section gets a test here as it is ported.

#![allow(dead_code)]

mod common;

mod k42_dsp5_example {
    include!("../../../../mc-1r1/dsp/k42_dsp5.rs");
}
#[allow(dead_code)]
mod k42_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k42_dsp5_baselines.rs");
}
use k42_baselines::*;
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

// Resonator banks: bit-exact vs the double-rounded baseline (the `fuse3`
// single-round fusion to stock's 1-unit 3-term MACs was silicon-vetoed
// 2026-12-23: the y-family product requires IMMEDIATE Y, and register Y
// (our RAM coefficients) executes a product-less adder — full-program
// cert diverged at the fused cells; see `isa_bridge.toml` law notes).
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

#[test]
fn k42_stage1_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_stage1(),
        &build_k42_stage1_baseline(),
        32,
    );
}

#[test]
fn k42_stage1_tail_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_stage1_tail(),
        &build_k42_stage1_tail_baseline(),
        32,
    );
}

#[test]
fn k42_resonator_gain_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_resonator_gain(),
        &build_k42_resonator_gain_baseline(),
        32,
    );
}

#[test]
fn k42_resonator_gain_ext_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_resonator_gain_ext(),
        &build_k42_resonator_gain_ext_baseline(),
        32,
    );
}

#[test]
fn k42_synth_bank_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_synth_bank(),
        &build_k42_synth_bank_baseline(),
        32,
    );
}

#[test]
fn k42_synth_bank_ext_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_synth_bank_ext(),
        &build_k42_synth_bank_ext_baseline(),
        32,
    );
}

#[test]
fn k42_output_sum_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_output_sum(),
        &build_k42_output_sum_baseline(),
        32,
    );
}

#[test]
fn k42_output_tail_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_output_tail(),
        &build_k42_output_tail_baseline(),
        32,
    );
}

#[test]
fn k42_final_mix_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_final_mix(),
        &build_k42_final_mix_baseline(),
        32,
    );
}

#[test]
fn k42_wet_dry_mix_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_wet_dry_mix(),
        &build_k42_wet_dry_mix_baseline(),
        32,
    );
}

#[test]
fn k42_mix_loop_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_mix_loop(),
        &build_k42_mix_loop_baseline(),
        32,
    );
}

#[test]
fn k42_tap_filters_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_tap_filters(),
        &build_k42_tap_filters_baseline(),
        32,
    );
}

#[test]
fn k42_tap_envelopes_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k42_tap_envelopes(),
        &build_k42_tap_envelopes_baseline(),
        32,
    );
}
