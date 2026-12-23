//! Sugar-port differential for k1458 (DSP5 `seg1458`): the stereo/layout
//! builders must be bit-exact against the hand-unrolled baseline under the
//! IR interpreter (see `common::assert_bit_exact`).

#![allow(dead_code)]

mod common;

mod k1458_example {
    include!("../examples/k1458_fx.rs");
}
use k1458_example::*;

#[test]
fn k1458_sugar_is_bit_exact() {
    common::assert_bit_exact(&seg1458(), &seg1458_baseline(), 16);
}
