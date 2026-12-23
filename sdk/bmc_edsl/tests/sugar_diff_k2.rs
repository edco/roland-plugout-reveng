//! Sugar-port differential for k2 (DSP2 `stock:2`): stereo/layout builders
//! vs hand-unrolled baselines, bit-exact under the IR interpreter.

#![allow(dead_code)]

mod common;

mod k2_example {
    include!("../../../../mc-1r1/dsp/k2_dsp2.rs");
}
#[allow(dead_code)]
mod k2_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k2_dsp2_baselines.rs");
}
use k2_baselines::*;
use k2_example::*;

#[test]
fn k2_mix_tail_sugar_is_bit_exact() {
    common::assert_bit_exact(&build_k2_mix_tail(), &build_k2_mix_tail_baseline(), 32);
}

#[test]
fn k2_dsp2_sugar_is_bit_exact() {
    common::assert_bit_exact(&build_k2_dsp2(), &build_k2_dsp2_baseline(), 16);
}

#[test]
fn k2_voice_strip_sugar_is_bit_exact() {
    common::assert_bit_exact(&build_k2_voice_strip(), &build_k2_voice_strip_baseline(), 16);
}
