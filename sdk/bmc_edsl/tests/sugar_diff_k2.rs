//! Sugar-port differential & full `Program` interpreter verification for k2
//! (DSP2 `stock:2`): stereo/layout builders vs hand-unrolled baselines, plus
//! multi-block `Program` branch/subroutine/mailbox/reset coverage.

#![allow(dead_code)]

mod common;

use bmc_edsl::interp::{FlagLatch, HardwareHooks, Interpreter, MachineState};
use bmc_edsl::ir::{BitOp, CondCode, MemAddr, MemBank, TapWidth};
use bmc_edsl::numfmt::DspWord;

mod k2_example {
    include!("../../../../mc-1r1/dsp/k2_dsp2.rs");
}
#[allow(dead_code)]
mod k2_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k2_dsp2_baselines.rs");
}
use k2_baselines::*;
use k2_example::*;

/// Silicon-faithful hooks for DSP2 `k2_dsp2` `Program` interpreter tests:
/// - Live-verified condition truth table (`0=!Z, 1=!N, 2=!V, 3=N|Z`).
/// - `f5 rD, -r1` (`Y=9`) returns `h5_slot` (slot index in `0x0004_0000` units).
struct K2Hooks {
    h5_slot: DspWord,
}

impl HardwareHooks for K2Hooks {
    fn eval_cond(&self, cc: CondCode, flags: &[FlagLatch; 5]) -> bool {
        let g = (cc.0 / 4) as usize;
        if g == 0 || g > 5 {
            return false;
        }
        let f = &flags[g - 1];
        match cc.0 % 4 {
            0 => !f.is_zero,
            1 => !f.is_neg,
            2 => true,
            _ => f.is_neg || f.is_zero,
        }
    }
    fn eval_bitwise(&self, _op: BitOp, _x: DspWord, _y: DspWord) -> DspWord {
        DspWord::ZERO
    }
    fn eval_bic(&self, _x: DspWord, y: DspWord) -> DspWord {
        y
    }
    fn eval_newton1(&self, _d: DspWord, _d1: DspWord, _y: DspWord) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_divseed(&self, _num: DspWord, _den: DspWord) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_recipseed(&self, _y: DspWord) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_sqrtsplit(&self, _y: DspWord) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_expsplit(&self, _y: DspWord) -> [DspWord; 2] {
        [DspWord::ZERO; 2]
    }
    fn eval_log2split(&self, _y: DspWord) -> [DspWord; 2] {
        [DspWord::ZERO; 2]
    }
    fn eval_atanhsplit(&self, _y: DspWord) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_f5(&self, _y: u8, _ring_pos: u32) -> DspWord {
        self.h5_slot
    }
    fn eval_tap(
        &self,
        _addr: DspWord,
        _width: TapWidth,
        _aux: u8,
        _delay_ram: &[DspWord],
        _ring_pos: u32,
    ) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_opaque(
        &self,
        _tag: &str,
        _raw_words: &[u16],
        _inputs: &[DspWord],
        num_outputs: usize,
    ) -> Vec<DspWord> {
        vec![DspWord::ZERO; num_outputs]
    }
}

fn q14_idx(n: u32) -> DspWord {
    DspWord::from_raw(n << 18)
}

fn assert_all_banks_equal(a: &MachineState, b: &MachineState, label: &str) {
    let all_banks = [
        MemBank::Bank0,
        MemBank::Bank1,
        MemBank::Bank2,
        MemBank::Bank3,
        MemBank::Bank4,
        MemBank::Bank5,
        MemBank::Bank6,
        MemBank::Bank7,
    ];
    for bank in all_banks {
        for off in 0..0x0800u16 {
            let addr = MemAddr { bank, offset: off };
            assert_eq!(
                a.read_mem(addr),
                b.read_mem(addr),
                "{label}: cell {bank:?}+{off:#05x} diverged"
            );
        }
    }
}

/// Build a realistically populated DSP2 `MachineState` with valid in-bounds
/// pointers across Bank 4/5/6 so every biquad, send bus, shuttle, and epilogue
/// path exercises non-zero arithmetic.
fn make_k2_state(h5_slot: u32, h6_base: u32, h7_base: u32) -> MachineState {
    let mut st = MachineState::new(0x0800, 0);
    st.hregs[1] = q14_idx(h5_slot); // h5
    st.hregs[2] = q14_idx(h6_base); // h6
    st.hregs[3] = q14_idx(h7_base); // h7

    // Voice input & bypass source buffer.
    st.write_mem(MemAddr::from_flat(0x2030), DspWord::from_f64_nearest(0.35));
    st.write_mem(MemAddr::from_flat(0x2031), DspWord::from_f64_nearest(-0.25));

    // Bank 5 pointers & biquad/gain coefficients.
    // B5[h5 + 14] -> Bank 4 slot buffer base (0x0040).
    st.write_mem(
        MemAddr { bank: MemBank::Bank5, offset: (h5_slot + 14) as u16 },
        q14_idx(0x0040),
    );
    st.write_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0040 }, DspWord::from_f64_nearest(0.20));
    st.write_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0041 }, DspWord::from_f64_nearest(-0.15));

    // Feedback writeback base `C_FB_PTR` (0xa44e) -> Bank 4 offset 0x0060.
    st.write_mem(MemAddr::from_flat(C_FB_PTR), q14_idx(0x0060));
    st.write_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0060 }, DspWord::from_f64_nearest(0.10));
    st.write_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0061 }, DspWord::from_f64_nearest(0.05));

    // Biquad / smoother coefficients.
    st.write_mem(MemAddr::from_flat(C_GAIN_RATE), DspWord::from_f64_nearest(0.25));
    st.write_mem(MemAddr::from_flat(C2_A0), DspWord::from_f64_nearest(0.5));
    st.write_mem(MemAddr::from_flat(C2_A1), DspWord::from_f64_nearest(0.25));
    st.write_mem(MemAddr::from_flat(C2_A2), DspWord::from_f64_nearest(0.125));
    st.write_mem(MemAddr::from_flat(C2_B1), DspWord::from_f64_nearest(0.3));
    st.write_mem(MemAddr::from_flat(C2_B2), DspWord::from_f64_nearest(0.4));
    st.write_mem(MemAddr::from_flat(C2_G), DspWord::from_f64_nearest(0.2));
    st.write_mem(MemAddr::from_flat(C1_A1), DspWord::from_f64_nearest(0.45));
    st.write_mem(MemAddr::from_flat(C1_B1), DspWord::from_f64_nearest(0.35));
    st.write_mem(MemAddr::from_flat(C1_B2), DspWord::from_f64_nearest(0.15));
    st.write_mem(MemAddr::from_flat(C3_MID), DspWord::from_f64_nearest(0.6));
    st.write_mem(MemAddr::from_flat(C3_ROT), q14_idx(0x0020)); // h7_base = h7 + 0x20

    // Bank 6 voice strip parameters at both `h7_base` (Strip 0) and `0x0040` (next h7 after Strip 0).
    for base in [h7_base as u16, 0x0040u16] {
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 0 }, DspWord::from_f64_nearest(0.5)); // active / fade
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 2 }, DspWord::from_f64_nearest(0.4)); // send_a
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 3 }, DspWord::from_f64_nearest(0.3)); // send_b
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 4 }, DspWord::from_f64_nearest(0.25)); // fb_l
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 5 }, DspWord::from_f64_nearest(0.75)); // s_l
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 6 }, DspWord::from_f64_nearest(0.15)); // fb_r
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 7 }, DspWord::from_f64_nearest(0.65)); // s_r
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 8 }, DspWord::from_f64_nearest(0.8)); // g_tgt
        // Pan gain at `base + 0x20 + 9` and indirect Bank-4 send bus pointer at `base + 0x20 + 10`.
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 0x20 + 9 }, DspWord::from_f64_nearest(0.7));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: base + 0x20 + 10 }, q14_idx(0x0080));
    }

    // Mix-tail bus & shuttle inputs (`180..189`).
    st.write_mem(MemAddr::from_flat(0x81fe), DspWord::from_f64_nearest(0.25));
    st.write_mem(MemAddr::from_flat(0x81ff), DspWord::from_f64_nearest(-0.125));
    st.write_mem(MemAddr::from_flat(0x85fe), DspWord::from_f64_nearest(0.125));
    st.write_mem(MemAddr::from_flat(0x85ff), DspWord::from_f64_nearest(0.375));
    st.write_mem(MemAddr::from_flat(0x81fc), DspWord::from_f64_nearest(0.5));
    st.write_mem(MemAddr::from_flat(0xa404), q14_idx(0x0100));
    st.write_mem(MemAddr::from_flat(0xa405), q14_idx(0x0101));
    st.write_mem(MemAddr::from_flat(0xa406), q14_idx(0x0102));
    st.write_mem(MemAddr::from_flat(0xa407), q14_idx(0x0103));
    st.write_mem(MemAddr { bank: MemBank::Bank0, offset: 0x0100 }, DspWord::from_f64_nearest(0.11));
    st.write_mem(MemAddr { bank: MemBank::Bank0, offset: 0x0101 }, DspWord::from_f64_nearest(0.22));
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0102 }, DspWord::from_f64_nearest(0.33));
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0103 }, DspWord::from_f64_nearest(0.44));

    // Heartbeat & reset-clear sources (`[e000]`, `[e043]`).
    st.write_mem(MemAddr::from_flat(RESET_CLEAR_SRC), DspWord::ZERO);
    st.write_mem(MemAddr::from_flat(HEARTBEAT_SRC), DspWord::from_f64_nearest(0.625));

    st
}

// =============================================================================
// Existing kernel sugar-vs-baseline differential tests
// =============================================================================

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

// =============================================================================
// Full `Program`-level interpreter tests (0 diffs vs `build_k2_dsp2()`)
// =============================================================================

#[test]
fn k2_program_active_strips_mix_tail_and_heartbeat() {
    let prog = build_k2_program();
    prog.validate().expect("k2_dsp2 Program validates");
    let kern = build_k2_dsp2();
    kern.validate().expect("k2_dsp2 Kernel validates");

    let mut st_prog = make_k2_state(1, 12, 0x0020);
    // Mark voice active: `B1[h6 + 0] = 0x0004_0000`.
    st_prog.write_mem(MemAddr { bank: MemBank::Bank1, offset: 12 }, q14_idx(1));
    let mut st_kern = st_prog.clone();

    let interp = Interpreter::new(K2Hooks { h5_slot: q14_idx(1) });
    interp.step_program(&prog, &mut st_prog).expect("step_program active");
    interp.step(&kern, &mut st_kern).expect("step kernel active");

    assert_all_banks_equal(&st_prog, &st_kern, "active_strips");

    // Verify bypass + active strips + send matrix + send bus + mix_tail + shuttle + heartbeat.
    assert_ne!(st_prog.read_mem(MemAddr::from_flat(0x8480)), DspWord::ZERO, "send matrix L0 non-zero");
    assert_ne!(st_prog.read_mem(MemAddr::from_flat(0x8481)), DspWord::ZERO, "send matrix R0 non-zero");
    assert_ne!(st_prog.read_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0080 }), DspWord::ZERO, "send bus L non-zero");
    assert_ne!(st_prog.read_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0081 }), DspWord::ZERO, "send bus R non-zero");
    assert_ne!(st_prog.read_mem(MemAddr::from_flat(STAGE_BUS.base)), DspWord::ZERO, "fade stage bus L non-zero");
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0x85fe)), DspWord::from_f64_nearest(0.375));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0x85ff)), DspWord::from_f64_nearest(0.25));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0x85fc)), DspWord::from_f64_nearest(0.5));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0x85fd)), DspWord::from_f64_nearest(0.5));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0xa400)), DspWord::from_f64_nearest(0.11));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0xa401)), DspWord::from_f64_nearest(0.22));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0xa402)), DspWord::from_f64_nearest(0.33));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(0xa403)), DspWord::from_f64_nearest(0.44));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(MAILBOX_HEARTBEAT)), DspWord::from_f64_nearest(0.625));
}

#[test]
fn k2_program_muted_fade_notify_mailbox_free_and_busy() {
    let prog = build_k2_program();
    let kern = build_k2_dsp2();
    let interp = Interpreter::new(K2Hooks { h5_slot: q14_idx(3) });

    // Case 1: Muted (`B1[h6+0]=0`), not notified (`B1[h6+1]=0`), mailbox free (`[a00a]=0`).
    let mut st_prog = make_k2_state(3, 36, 0x0020);
    st_prog.write_mem(MemAddr { bank: MemBank::Bank1, offset: 36 }, DspWord::ZERO);
    st_prog.write_mem(MemAddr { bank: MemBank::Bank1, offset: 37 }, DspWord::ZERO);
    st_prog.write_mem(MemAddr::from_flat(MAILBOX_MUTE_FLAG), DspWord::ZERO);
    // Pre-populate send bus with non-zero values to verify Block 1/2 clears them.
    st_prog.write_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0080 }, DspWord::from_f64_nearest(0.9));
    st_prog.write_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0081 }, DspWord::from_f64_nearest(-0.9));
    let mut st_kern = st_prog.clone();

    interp.step_program(&prog, &mut st_prog).expect("step_program muted free");
    interp.step(&kern, &mut st_kern).expect("step kernel muted free");
    assert_all_banks_equal(&st_prog, &st_kern, "muted_mailbox_free");

    assert_eq!(st_prog.read_mem(MemAddr::from_flat(MAILBOX_MUTE_SLOT)), q14_idx(3));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(MAILBOX_MUTE_FLAG)), DspWord::from_raw(0x0004_0000));
    assert_eq!(st_prog.read_mem(MemAddr { bank: MemBank::Bank1, offset: 37 }), DspWord::from_raw(0x0008_0000));
    assert_eq!(st_prog.read_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0080 }), DspWord::ZERO);
    assert_eq!(st_prog.read_mem(MemAddr { bank: MemBank::Bank4, offset: 0x0081 }), DspWord::ZERO);
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(STAGE_BUS.base)), DspWord::ZERO);
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(STAGE_BUS.base + 1)), DspWord::ZERO);

    // Case 2: Muted, not notified (`B1[h6+1]=0`), mailbox BUSY (`[a00a]=0x00040000`).
    let mut st_busy = make_k2_state(3, 36, 0x0020);
    st_busy.write_mem(MemAddr { bank: MemBank::Bank1, offset: 36 }, DspWord::ZERO);
    st_busy.write_mem(MemAddr { bank: MemBank::Bank1, offset: 37 }, DspWord::ZERO);
    st_busy.write_mem(MemAddr::from_flat(MAILBOX_MUTE_SLOT), q14_idx(7));
    st_busy.write_mem(MemAddr::from_flat(MAILBOX_MUTE_FLAG), DspWord::from_raw(0x0004_0000));
    let mut st_busy_kern = st_busy.clone();

    interp.step_program(&prog, &mut st_busy).expect("step_program muted busy");
    interp.step(&kern, &mut st_busy_kern).expect("step kernel muted busy");
    assert_all_banks_equal(&st_busy, &st_busy_kern, "muted_mailbox_busy");

    // Mailbox slot must remain untouched and `B1[h6+1]` stays 0 so it retries next frame.
    assert_eq!(st_busy.read_mem(MemAddr::from_flat(MAILBOX_MUTE_SLOT)), q14_idx(7));
    assert_eq!(st_busy.read_mem(MemAddr { bank: MemBank::Bank1, offset: 37 }), DspWord::ZERO);
}

#[test]
fn k2_program_guarded_zero_clear_skip_vs_reset() {
    let prog = build_k2_program();
    let kern = build_k2_dsp2();
    let reset_slot = 2u32;
    let h6 = (reset_slot * 12) as u16; // 24
    let interp = Interpreter::new(K2Hooks { h5_slot: q14_idx(reset_slot) });

    // Case 1: `[a00c] == 0` -> skip `zero_clear`; sentinel state in B0/B1 remains intact.
    let mut st_skip = make_k2_state(reset_slot, h6 as u32, 0x0020);
    st_skip.write_mem(MemAddr { bank: MemBank::Bank1, offset: h6 }, DspWord::ZERO); // muted
    st_skip.write_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + 1 }, DspWord::from_raw(0x0008_0000)); // already notified
    st_skip.write_mem(MemAddr::from_flat(MAILBOX_RESET_REQ), DspWord::ZERO);
    let sentinel = DspWord::from_f64_nearest(0.75);
    for i in 0u16..6 {
        st_skip.write_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + i }, sentinel);
    }
    for i in 2u16..9 {
        st_skip.write_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + i }, sentinel);
    }
    let mut st_skip_kern = st_skip.clone();

    interp.step_program(&prog, &mut st_skip).expect("step_program skip reset");
    interp.step(&kern, &mut st_skip_kern).expect("step kernel skip reset");
    assert_all_banks_equal(&st_skip, &st_skip_kern, "zero_clear_skip");
    for i in 0u16..6 {
        assert_eq!(st_skip.read_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + i }), sentinel);
    }
    for i in 2u16..9 {
        assert_eq!(st_skip.read_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + i }), sentinel);
    }

    // Case 2: `[a00c] != 0` -> `h5 = [a00b]`, `call zero_clear`, `[a00c] = [e000]`.
    let mut st_rst = st_skip.clone();
    st_rst.write_mem(MemAddr::from_flat(MAILBOX_RESET_SLOT), q14_idx(reset_slot));
    st_rst.write_mem(MemAddr::from_flat(MAILBOX_RESET_REQ), DspWord::ONE);
    let mut st_rst_kern = st_rst.clone();

    interp.step_program(&prog, &mut st_rst).expect("step_program trigger reset");
    interp.step(&kern, &mut st_rst_kern).expect("step kernel trigger reset");
    assert_all_banks_equal(&st_rst, &st_rst_kern, "zero_clear_reset");

    // Verify `zero_clear` semantics: `B0[h6+0..5] = 0`, `B1[h6+0] = 0x00040000`, `B1[h6+1..8] = 0`.
    for i in 0u16..6 {
        assert_eq!(
            st_rst.read_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + i }),
            DspWord::ZERO,
            "B0[h6+{i}] cleared"
        );
    }
    assert_eq!(
        st_rst.read_mem(MemAddr { bank: MemBank::Bank1, offset: h6 }),
        DspWord::from_raw(0x0004_0000),
        "B1[h6+0] must be set to active flag 0x00040000 (NOT 0!)"
    );
    for i in 1u16..9 {
        assert_eq!(
            st_rst.read_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + i }),
            DspWord::ZERO,
            "B1[h6+{i}] cleared"
        );
    }
    assert_eq!(st_rst.read_mem(MemAddr::from_flat(MAILBOX_RESET_REQ)), DspWord::ZERO);
    assert_eq!(st_rst.read_mem(MemAddr::from_flat(MAILBOX_HEARTBEAT)), DspWord::from_f64_nearest(0.625));
}

#[test]
fn k2_program_mute_gate_clears_active_flag_and_mutes_downstream() {
    let prog = build_k2_program();
    let kern = build_k2_dsp2();
    let interp = Interpreter::new(K2Hooks { h5_slot: q14_idx(1) });

    let mut st_prog = make_k2_state(1, 12, 0x0020);
    // Start active (`B1[h6+0] = 0x00040000`), but Strip 0 envelope hit zero (`B6[h7+0] = 0`).
    st_prog.write_mem(MemAddr { bank: MemBank::Bank1, offset: 12 }, q14_idx(1));
    st_prog.write_mem(MemAddr { bank: MemBank::Bank6, offset: 0x0020 }, DspWord::ZERO);
    let mut st_kern = st_prog.clone();

    interp.step_program(&prog, &mut st_prog).expect("step_program mute gate");
    interp.step(&kern, &mut st_kern).expect("step kernel mute gate");
    assert_all_banks_equal(&st_prog, &st_kern, "mute_gate");

    // Strip 0 mute gate cleared `B1[h6+0] = 0`, so Strip 1 & 2 took their muted blocks
    // and notified the mailbox.
    assert_eq!(st_prog.read_mem(MemAddr { bank: MemBank::Bank1, offset: 12 }), DspWord::ZERO);
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(MAILBOX_MUTE_SLOT)), q14_idx(1));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(MAILBOX_MUTE_FLAG)), DspWord::from_raw(0x0004_0000));
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(STAGE_BUS.base)), DspWord::ZERO);
    assert_eq!(st_prog.read_mem(MemAddr::from_flat(STAGE_BUS.base + 1)), DspWord::ZERO);
}
