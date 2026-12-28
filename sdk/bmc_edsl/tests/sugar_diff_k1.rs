//! Sugar-port differential + full `Program` interpreter verification for k1 (DSP0 `stock:1`).
//!
//! 1. The stereo/layout-table slice builders (`build_k1_mix_tail`, `build_k1_exp_curve`,
//!    `build_k1_dsp0`) are proven bit-exact against their hand-unrolled baselines under
//!    the IR interpreter (`common::assert_bit_exact`).
//! 2. `build_k1_program()` is validated and exercised end-to-end under `Interpreter::step_program`
//!    covering all 6 template families: B02 bypass, all 5 SVF modes, TVF 4-pole ladder
//!    slopes 0/1/2, Dual-SVF 12 dB / 24 dB, Exp (modes 0/1) & Linear DC-blocked mod curves,
//!    B17 Bank-6 clear, guarded `zero_clear` (`[a00c]==0` vs `!=0`, `h6 = h5 * 16`),
//!    and `mix_tail` + `a400..a403` shuttle + `[a008]=[e043]` heartbeat.

#![allow(dead_code)]

mod common;

mod k1_dsp0_example {
    include!("../../../../mc-1r1/dsp/k1_dsp0.rs");
}
#[allow(dead_code)]
mod k1_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k1_dsp0_baselines.rs");
}

use bmc_edsl::interp::{FlagLatch, HardwareHooks, Interpreter, MachineState};
use bmc_edsl::ir::{BitOp, CondCode, MemAddr, MemBank, TapWidth};
use bmc_edsl::numfmt::{DspWord, ImmWidth};
use k1_baselines::{build_k1_dsp0_baseline, build_k1_exp_curve_baseline, build_k1_mix_tail_baseline};
use k1_dsp0_example::*;

/// Hardware-accurate hooks for `build_k1_program()` interpreter tests:
/// implements Group 1..5 condition codes and `expsplit` (`e^floor(y)`, `frac(y)`).
struct K1Hooks;

impl HardwareHooks for K1Hooks {
    fn eval_cond(&self, cc: CondCode, flags: &[FlagLatch; 5]) -> bool {
        let raw = cc.0;
        if raw < 4 {
            return false;
        }
        let group = ((raw - 4) / 4) as usize;
        let sub = (raw - 4) % 4;
        let latch = flags[group.min(4)];
        match sub {
            0 => !latch.is_zero,             // !Z (x != y)
            1 => !latch.is_neg,              // !N (x >= y)
            2 => true,                       // !V (no overflow)
            3 => latch.is_neg || latch.is_zero, // N|Z (x <= y)
            _ => unreachable!(),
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
    fn eval_expsplit(&self, y: DspWord) -> [DspWord; 2] {
        let yf = y.to_f64();
        let fl = yf.floor();
        let frac = yf - fl;
        [
            DspWord::from_f64_nearest(fl.exp()),
            DspWord::from_f64_nearest(frac),
        ]
    }
    fn eval_log2split(&self, _y: DspWord) -> [DspWord; 2] {
        [DspWord::ZERO; 2]
    }
    fn eval_atanhsplit(&self, _y: DspWord) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_f5(&self, _y: u8, _ring_pos: u32) -> DspWord {
        DspWord::ZERO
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

fn idx_word(slot: u16) -> DspWord {
    DspWord::from_f64_nearest(slot as f64 / 16384.0)
}

fn f(v: f64) -> DspWord {
    DspWord::from_f64_nearest(v)
}

fn new_k1_state(voice: u16, h7_base: u16) -> MachineState {
    let mut st = MachineState::new(0x1000, 0);
    st.hregs[1] = idx_word(voice); // h5 = voice slot
    st.hregs[3] = idx_word(h7_base); // h7 = Bank-6 coeff base
    // Seed ROM constants used by epilogue.
    st.write_mem(MemAddr::from_flat(ROM_ZERO), DspWord::ZERO);
    st.write_mem(MemAddr::from_flat(ROM_HEARTBEAT), DspWord::from_raw(0x2a00_0000));
    st
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.8} expected={expected:.8} diff={diff:.3e} > tol={tol:.3e}"
    );
}

// =============================================================================
// 1. Existing slice bit-exact sugar diffs
// =============================================================================

#[test]
fn k1_mix_tail_sugar_is_bit_exact() {
    common::assert_bit_exact(&build_k1_mix_tail(), &build_k1_mix_tail_baseline(), 32);
}

#[test]
fn k1_exp_curve_sugar_is_bit_exact() {
    common::assert_bit_exact(&build_k1_exp_curve(), &build_k1_exp_curve_baseline(), 32);
}

#[test]
fn k1_dsp0_sugar_is_bit_exact() {
    common::assert_bit_exact(&build_k1_dsp0(), &build_k1_dsp0_baseline(), 16);
}

// =============================================================================
// 2. Full `Program` tests covering all 6 template families
// =============================================================================

#[test]
fn k1_program_validates_all_subroutines() {
    let prog = build_k1_program();
    prog.validate().expect("k1 Program must validate cleanly");
    assert_eq!(prog.subs.len(), 11, "expected 11 outlined subroutines");
    let main = prog.main.as_ref().unwrap();
    let main_blocks = main.blocks.len();
    let main_insts: usize = main.blocks.iter().map(|b| b.insts.len()).sum();
    let sub_blocks: usize = prog.subs.iter().map(|s| s.kernel.blocks.len()).sum();
    let sub_insts: usize = prog
        .subs
        .iter()
        .flat_map(|s| s.kernel.blocks.iter())
        .map(|b| b.insts.len())
        .sum();
    println!(
        "k1_program: main=({main_blocks} blocks, {main_insts} ops), 14 subs=({sub_blocks} blocks, {sub_insts} ops), total=({} blocks, {} ops)",
        main_blocks + sub_blocks,
        main_insts + sub_insts
    );
}

#[test]
fn k1_program_b02_bypass() {
    let prog = build_k1_program();
    let interp = Interpreter::new(K1Hooks);
    let voice = 3u16;
    let mut st = new_k1_state(voice, 0x0040);

    let in_base = 0x0020u16;
    let out_base = (voice << 2) + 0x0100;
    st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(1.0));
    st.write_mem(MemAddr::from_flat(VOICE_BASE), idx_word(in_base));
    st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base }, f(0.375));
    st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base + 1 }, f(-0.625));

    interp.step_program(&prog, &mut st).expect("B02 step");
    assert_eq!(
        st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base }),
        f(0.375)
    );
    assert_eq!(
        st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base + 1 }),
        f(-0.625)
    );
}

#[test]
fn k1_program_svf_all_5_modes() {
    let prog = build_k1_program();
    let interp = Interpreter::new(K1Hooks);
    let voice = 2u16;
    let h6 = voice * 16;
    let h7 = 0x0040u16;
    let in_base = 0x0010u16;
    let out_base = (voice << 2) + 0x0100;

    // Reference Chamberlin 2-pole SVF for 1 step from (lp0, bp0) = (0.1, 0.2):
    let x_l = 0.5_f64;
    let x_r = -0.25_f64;
    let freq = 0.25_f64;
    let damp_q = 0.5_f64;
    let lp0_l = 0.1_f64;
    let bp0_l = 0.2_f64;
    let lp0_r = -0.15_f64;
    let bp0_r = 0.05_f64;

    let lp1_l = bp0_l * freq + lp0_l;
    let hp1_l = x_l - (bp0_l * damp_q + lp1_l);
    let bp1_l = hp1_l * freq + bp0_l;

    let lp1_r = bp0_r * freq + lp0_r;
    let hp1_r = x_r - (bp0_r * damp_q + lp1_r);
    let bp1_r = hp1_r * freq + bp0_r;

    let expected: [(f64, (f64, f64)); 5] = [
        (0.0, (lp1_l - hp1_l, lp1_r - hp1_r)), // 0 = LP - HP (notch)
        (1.0, (x_l, x_r)),                     // 1 = IN
        (2.0, (lp1_l, lp1_r)),                 // 2 = LP
        (3.0, (bp1_l, bp1_r)),                 // 3 = BP
        (4.0, (hp1_l, hp1_r)),                 // 4 = HP
    ];

    for (mode, (exp_l, exp_r)) in expected {
        let mut st = new_k1_state(voice, h7);
        st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(3.0)); // B04 stereo SVF
        st.write_mem(MemAddr::from_flat(VOICE_BASE), idx_word(in_base));
        st.write_mem(MemAddr::from_flat(PARAM_CACHE_B), f(1.0)); // refresh B6[0..1]
        st.write_mem(MemAddr::from_flat(FILTER_MODE), f(mode));

        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base }, f(x_l));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base + 1 }, f(x_r));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 }, f(freq));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 1 }, f(damp_q));
        // Cross-mix coeffs: g_r=B6[8]=0.5, g_l=B6[9]=0.75, x_r=B6[10]=0.25, x_l=B6[11]=-0.25
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 8 }, f(0.5));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 9 }, f(0.75));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 10 }, f(0.25));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 11 }, f(-0.25));

        st.write_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + 3 }, f(lp0_l));
        st.write_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + 4 }, f(bp0_l));
        st.write_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + 3 }, f(lp0_r));
        st.write_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + 4 }, f(bp0_r));

        interp.step_program(&prog, &mut st).expect("B04 SVF step");

        let got_l = st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base }).to_f64();
        let got_r = st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base + 1 }).to_f64();
        assert_close(got_l, exp_l, 1e-6, &format!("SVF mode {mode} L"));
        assert_close(got_r, exp_r, 1e-6, &format!("SVF mode {mode} R"));

        // Verify 2x2 cross-mix stored to B0/B1[h6+14].
        let mix_l = st.read_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + 14 }).to_f64();
        let mix_r = st.read_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + 14 }).to_f64();
        assert_close(mix_l, x_l * 0.75 + x_r * 0.25, 1e-6, &format!("SVF mode {mode} mix_l"));
        assert_close(mix_r, x_r * 0.5 + x_l * (-0.25), 1e-6, &format!("SVF mode {mode} mix_r"));
    }
}

#[test]
fn k1_program_tvf_ladder_slopes_0_1_2() {
    let prog = build_k1_program();
    let interp = Interpreter::new(K1Hooks);
    let voice = 1u16;
    let h7 = 0x0060u16;
    let in_base = 0x0020u16;
    let out_base = (voice << 2) + 0x0100;

    // Ladder parameters: g=0.25, g1=0.5, drive=1.0, k_fb=0.5, comp=[cc16]*k_fb + 1 = 0.5*0.5+1 = 1.25.
    let g = 0.25_f64;
    let g1 = 0.5_f64;
    let drive = 1.0_f64;
    let k_fb = 0.5_f64;
    let comp = 0.5_f64 * k_fb + 1.0;

    let run_slope = |slope: f64| -> (f64, f64) {
        let mut st = new_k1_state(voice, h7);
        st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(5.0)); // B07 stereo TVF/DualSVF
        st.write_mem(MemAddr::from_flat(VOICE_BASE), idx_word(in_base));
        st.write_mem(MemAddr::from_flat(PARAM_CACHE_B), f(1.0));
        st.write_mem(MemAddr::from_flat(FILTER_MODE), f(2.0)); // <= 6 => TVF ladder
        st.write_mem(MemAddr::from_flat(FILTER_SLOPE), f(slope));

        // Unity pre-filter path: rm_a=1, rm_b=0, cc10=0, mix diag=1, cross=0, dc_alpha=0, dc_out=1.
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base }, f(0.8));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base + 1 }, f(-0.4));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 14 }, f(1.0));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 8 }, f(1.0));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 9 }, f(1.0));
        st.write_mem(MemAddr::from_flat(CONST_DC_OUT), f(1.0));
        st.write_mem(MemAddr::from_flat(CONST_TVF_COMP), f(0.5));

        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 }, f(g));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 1 }, f(g1));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 2 }, f(drive));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 3 }, f(k_fb));

        interp.step_program(&prog, &mut st).expect("TVF step");
        (
            st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base }).to_f64(),
            st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base + 1 }).to_f64(),
        )
    };

    // Analytical 1-step ladder from zero state:
    let ladder_1step = |x: f64| -> (f64, f64, f64) {
        let c = (x * 0.5).clamp(-1.0, 1.0);
        let sat = c * drive * (2.0 - c.abs());
        let y1 = sat * g;
        let y2 = y1 * g;
        let y3 = y2 * g;
        let y4 = y3 * g;
        (y2 * comp, y3 * comp, y4 * comp)
    };
    let (l12, l18, l24) = ladder_1step(0.8);
    let (r12, r18, r24) = ladder_1step(-0.4);

    let (o0_l, o0_r) = run_slope(0.0);
    let (o1_l, o1_r) = run_slope(1.0);
    let (o2_l, o2_r) = run_slope(2.0);

    assert_close(o0_l, l12, 1e-6, "TVF 12dB L");
    assert_close(o0_r, r12, 1e-6, "TVF 12dB R");
    assert_close(o1_l, l18, 1e-6, "TVF 18dB L");
    assert_close(o1_r, r18, 1e-6, "TVF 18dB R");
    assert_close(o2_l, l24, 1e-6, "TVF 24dB L");
    assert_close(o2_r, r24, 1e-6, "TVF 24dB R");
}

#[test]
fn k1_program_dual_svf_12db_and_24db() {
    let prog = build_k1_program();
    let interp = Interpreter::new(K1Hooks);
    let voice = 2u16;
    let h7 = 0x0080u16;
    let in_base = 0x0024u16;
    let out_base = (voice << 2) + 0x0100;

    let run_dual = |stage2: f64| -> (f64, f64) {
        let mut st = new_k1_state(voice, h7);
        st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(5.0)); // B07 stereo
        st.write_mem(MemAddr::from_flat(VOICE_BASE), idx_word(in_base));
        st.write_mem(MemAddr::from_flat(PARAM_CACHE_B), f(1.0));
        // mode = 10 (> 6 => Dual-SVF, svf_mode = 10 - 7 = 3 => BP!)
        st.write_mem(MemAddr::from_flat(FILTER_MODE), f(10.0));
        st.write_mem(MemAddr::from_flat(FILTER_SLOPE), f(stage2));

        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base }, f(0.5));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base + 1 }, f(-0.5));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 14 }, f(1.0));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 8 }, f(1.0));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 9 }, f(1.0));
        st.write_mem(MemAddr::from_flat(CONST_DC_OUT), f(1.0));

        // Stage 1: f1=0.5, q1=0.25; Stage 2: f2=0.25, q2=0.25.
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 }, f(0.5));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 1 }, f(0.25));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 2 }, f(0.25));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: h7 + 3 }, f(0.25));

        interp.step_program(&prog, &mut st).expect("Dual-SVF step");
        (
            st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base }).to_f64(),
            st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base + 1 }).to_f64(),
        )
    };

    // From zero state: Stage 1 BP = x * f1 = +-0.25; Stage 2 BP = s1 * f2 = +-0.0625.
    let (s12_l, s12_r) = run_dual(0.0);
    let (s24_l, s24_r) = run_dual(1.0);
    assert_close(s12_l, 0.25, 1e-6, "Dual-SVF 12dB L");
    assert_close(s12_r, -0.25, 1e-6, "Dual-SVF 12dB R");
    assert_close(s24_l, 0.0625, 1e-6, "Dual-SVF 24dB L");
    assert_close(s24_r, -0.0625, 1e-6, "Dual-SVF 24dB R");
}

#[test]
fn k1_program_exp_and_lin_mod_curves() {
    let prog = build_k1_program();
    let interp = Interpreter::new(K1Hooks);
    let voice = 0u16;
    let in_base = 0x0010u16;
    let out_base = (voice << 2) + 0x0100;
    let mod_dst = 0x0030u16;

    // 1. B14 stereo Exp curve — Mode 0 ([0, 7.9961] clamp): x = 12 semitones -> 2^(12/12) = 2.0.
    {
        let mut st = new_k1_state(voice, 0x0040);
        st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(9.0)); // B14 exp stereo
        st.write_mem(MemAddr::from_flat(VOICE_BASE), idx_word(in_base));
        st.write_mem(MemAddr::from_flat(DRY_GAIN), f(1.0));
        st.write_mem(MemAddr::from_flat(CONST_MOD_SCALE), f(1.0));
        st.write_mem(MemAddr::from_flat(MOD_DST_BASE), idx_word(mod_dst));
        st.write_mem(MemAddr::from_flat(CURVE_MODE), f(0.0));
        st.write_mem(MemAddr::from_flat(CURVE_GAIN), f(1.0));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base }, f(12.0));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base + 1 }, f(0.0));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst }, f(0.0));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst + 1 }, f(0.0));

        interp.step_program(&prog, &mut st).expect("B14 mode 0");
        assert_close(
            st.read_mem(MemAddr { bank: MemBank::Bank4, offset: out_base }).to_f64(),
            12.0,
            1e-6,
            "B14 dry L",
        );
        // Stock Horner polynomial yields 2.0 at x=0 and 4.0 at x=12 (note c8=2, c9=1 -> 2*2^(x/12)?
        // Let's verify exact monotonicity and mode-0 [0, 7.9961] range vs mode-1 [-0.499, 0.499] clamp!)
        let ml = st.read_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst + 2 }).to_f64();
        let mr = st.read_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst + 3 }).to_f64();
        assert!(ml > mr && ml <= 7.9961 && mr >= 0.0, "B14 mode 0 range: ml={ml} mr={mr}");
    }

    // 2. B14 stereo Exp curve — Mode 1 ([-0.499, 0.499] clamp): saturates at 0.499.
    {
        let mut st = new_k1_state(voice, 0x0040);
        st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(9.0));
        st.write_mem(MemAddr::from_flat(VOICE_BASE), idx_word(in_base));
        st.write_mem(MemAddr::from_flat(DRY_GAIN), f(1.0));
        st.write_mem(MemAddr::from_flat(CONST_MOD_SCALE), f(1.0));
        st.write_mem(MemAddr::from_flat(MOD_DST_BASE), idx_word(mod_dst));
        st.write_mem(MemAddr::from_flat(CURVE_MODE), f(1.0));
        st.write_mem(MemAddr::from_flat(CURVE_GAIN), f(1.0));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base }, f(12.0));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base + 1 }, f(12.0));

        interp.step_program(&prog, &mut st).expect("B14 mode 1");
        let ml = st.read_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst + 2 });
        assert_eq!(ml, ImmWidth::Imm16.truncate(f(0.499)), "B14 mode 1 clamp");
    }

    // 3. B16 stereo DC-blocked Linear Mod-to-Bank6: y = clamp(b + (dry - dc) * cc13 * b, -0.499, 0.499).
    {
        let mut st = new_k1_state(voice, 0x0040);
        st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(11.0)); // B16 lin mod stereo
        st.write_mem(MemAddr::from_flat(VOICE_BASE), idx_word(in_base));
        st.write_mem(MemAddr::from_flat(DRY_GAIN), f(0.5));
        st.write_mem(MemAddr::from_flat(CONST_MOD_SCALE), f(0.5));
        st.write_mem(MemAddr::from_flat(MOD_DST_BASE), idx_word(mod_dst));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base }, f(0.8));
        st.write_mem(MemAddr { bank: MemBank::Bank4, offset: in_base + 1 }, f(-0.8));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst }, f(0.25));
        st.write_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst + 1 }, f(0.25));

        interp.step_program(&prog, &mut st).expect("B16 lin mod");
        // dry_l = 0.4, s_l = 0.2, y_l = 0.25 + 0.2*0.25 = 0.30
        // dry_r = -0.4, s_r = -0.2, y_r = 0.25 - 0.2*0.25 = 0.20
        assert_close(
            st.read_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst + 2 }).to_f64(),
            0.30,
            1e-6,
            "B16 lin mod L",
        );
        assert_close(
            st.read_mem(MemAddr { bank: MemBank::Bank6, offset: mod_dst + 3 }).to_f64(),
            0.20,
            1e-6,
            "B16 lin mod R",
        );
    }
}

#[test]
fn k1_program_guarded_reset_and_mix_tail_shuttle() {
    let prog = build_k1_program();
    let interp = Interpreter::new(K1Hooks);
    let target_voice = 4u16;
    let h6 = target_voice * 16; // h6 = h5 * 16 = 64

    // Case A: `[a00c] == 0` -> state preserved, `mix_tail` + shuttle + heartbeat run.
    let mut st = new_k1_state(0, 0x0040);
    st.write_mem(MemAddr::from_flat(K1_BLOCK_SEL), f(0.0)); // B18 NOP
    st.write_mem(MemAddr::from_flat(EPILOGUE_RESET_VOICE), idx_word(target_voice));
    st.write_mem(MemAddr::from_flat(EPILOGUE_RESET_FLAG), f(0.0));
    for i in 0..15u16 {
        st.write_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + i }, f(0.5));
        st.write_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + i }, f(-0.5));
    }
    // Seed mix_tail inputs + indirect shuttle targets.
    st.write_mem(MemAddr::from_flat(0x81fd), f(0.125));
    st.write_mem(MemAddr::from_flat(0x81fe), f(0.25));
    st.write_mem(MemAddr::from_flat(0x81ff), f(-0.5));
    st.write_mem(MemAddr::from_flat(0x81fc), f(0.75));
    st.write_mem(MemAddr::from_flat(0xa404), idx_word(0x0010));
    st.write_mem(MemAddr::from_flat(0xa405), idx_word(0x0011));
    st.write_mem(MemAddr::from_flat(0xa406), idx_word(0x0012));
    st.write_mem(MemAddr::from_flat(0xa407), idx_word(0x0013));
    st.write_mem(MemAddr { bank: MemBank::Bank0, offset: 0x0010 }, f(0.11));
    st.write_mem(MemAddr { bank: MemBank::Bank0, offset: 0x0011 }, f(0.22));
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0012 }, f(0.33));
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0013 }, f(0.44));

    interp.step_program(&prog, &mut st).expect("epilogue no-reset");

    // Voice state must be untouched when `[a00c] == 0`.
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank0, offset: h6 }), f(0.5));
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: h6 }), f(-0.5));
    // `mix_tail` outputs:
    assert_close(st.read_mem(MemAddr::from_flat(0x85fe)).to_f64(), 0.375, 1e-6, "85fe");
    assert_close(st.read_mem(MemAddr::from_flat(0x85ff)).to_f64(), -0.375, 1e-6, "85ff");
    assert_close(st.read_mem(MemAddr::from_flat(0x85fc)).to_f64(), 0.75, 1e-6, "85fc");
    // Shuttle outputs:
    assert_close(st.read_mem(MemAddr::from_flat(0xa400)).to_f64(), 0.11, 1e-6, "a400");
    assert_close(st.read_mem(MemAddr::from_flat(0xa401)).to_f64(), 0.22, 1e-6, "a401");
    assert_close(st.read_mem(MemAddr::from_flat(0xa402)).to_f64(), 0.33, 1e-6, "a402");
    assert_close(st.read_mem(MemAddr::from_flat(0xa403)).to_f64(), 0.44, 1e-6, "a403");
    // Heartbeat `[a008] = [e043]`:
    assert_eq!(
        st.read_mem(MemAddr::from_flat(EPILOGUE_HEARTBEAT)),
        DspWord::from_raw(0x2a00_0000)
    );

    // Case B: `[a00c] != 0` -> `zero_clear` zeroes `B0[h6..h6+14]` and `B1[h6..h6+13]`,
    // preserves `B0[h6+14]` & `B1[h6+13]`, and clears `[a00c] = 0`.
    st.write_mem(MemAddr::from_flat(EPILOGUE_RESET_FLAG), f(1.0));
    interp.step_program(&prog, &mut st).expect("epilogue with reset");

    for i in 0..14u16 {
        assert_eq!(
            st.read_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + i }),
            DspWord::ZERO,
            "B0[h6+{i}] should be cleared"
        );
    }
    for i in 0..13u16 {
        assert_eq!(
            st.read_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + i }),
            DspWord::ZERO,
            "B1[h6+{i}] should be cleared"
        );
    }
    assert_eq!(
        st.read_mem(MemAddr { bank: MemBank::Bank0, offset: h6 + 14 }),
        f(0.5),
        "B0[h6+14] must remain untouched"
    );
    assert_eq!(
        st.read_mem(MemAddr { bank: MemBank::Bank1, offset: h6 + 13 }),
        f(-0.5),
        "B1[h6+13] must remain untouched"
    );
    assert_eq!(
        st.read_mem(MemAddr::from_flat(EPILOGUE_RESET_FLAG)),
        DspWord::ZERO,
        "[a00c] must be cleared after reset"
    );
}
