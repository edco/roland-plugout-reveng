//! Sugar-port differential for k1458 (DSP5 `seg1458`): the stereo/layout
//! builders must be bit-exact against the hand-unrolled baseline under the
//! IR interpreter (see `common::assert_bit_exact`).

#![allow(dead_code)]

mod common;

mod k1458_example {
    include!("../../../../mc-1r1/dsp/k1458_fx.rs");
}
#[allow(dead_code)]
mod k1458_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k1458_fx_baselines.rs");
}
use k1458_baselines::seg1458_baseline;
use k1458_example::*;

#[test]
fn k1458_sugar_is_bit_exact() {
    common::assert_bit_exact(&seg1458(), &seg1458_baseline(), 16);
}
