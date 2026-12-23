//! Sugar-port differential for k1 (DSP0 `stock:1`): the stereo/layout-table
//! builders must be bit-exact against the hand-unrolled baselines under the
//! IR interpreter (see `common::assert_bit_exact`).

#![allow(dead_code)]

mod common;

mod k1_dsp0_example {
    include!("../../../../mc-1r1/dsp/k1_dsp0.rs");
}
#[allow(dead_code)]
mod k1_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k1_dsp0_baselines.rs");
}
use k1_dsp0_example::*;
use k1_baselines::{build_k1_dsp0_baseline, build_k1_exp_curve_baseline, build_k1_mix_tail_baseline};

#[test]
fn k1_mix_tail_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k1_mix_tail(),
        &build_k1_mix_tail_baseline(),
        32,
    );
}

#[test]
fn k1_exp_curve_sugar_is_bit_exact() {
    common::assert_bit_exact(
        &build_k1_exp_curve(),
        &build_k1_exp_curve_baseline(),
        32,
    );
}

#[test]
fn k1_dsp0_sugar_is_bit_exact() {
    common::assert_bit_exact(&build_k1_dsp0(), &build_k1_dsp0_baseline(), 16);
}
