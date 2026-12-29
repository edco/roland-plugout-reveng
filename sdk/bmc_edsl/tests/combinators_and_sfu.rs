//! Unit tests for:
//! 1. All SFU wrappers in `edsl.rs` (`recip`, `sqrt`, `rsqrt`, `exp`, `exp2`,
//!    `log2`, `ln`, `tanh`, `atanh_split`): interpreter numerical accuracy and
//!    clean `export_kernel_bundle` lowering.
//! 2. `IndexedView`, `StereoIndexedView` (4-bit `< 16` compact and 10-bit
//!    `>= 16 && < 1024` `ldf`/`stf` paths), `clear_run`, and `define_reg_sub_stereo`.
//! 3. Standalone reusable DSP combinators in `src/combinators.rs` (`dot2`,
//!    `dot2_stereo`, `sum`, `sum_stereo`, `one_pole`/`OnePole`/`StereoOnePole`,
//!    `schroeder_allpass`/`Allpass`/`StereoAllpass`, `DelayLine`/`StereoDelayLine`/
//!    `IndexedDelayLine`/`StereoIndexedDelayLine`, `StereoBiquad` DF1 & DF2T):
//!    bit-exact interpreter equivalence AND zero extra exported instructions vs
//!    hand-written `bmc_edsl` expressions.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use bmc_edsl::bridge::BridgeSpec;
use bmc_edsl::bridge_validate::{IsaDoc, ValidatedIsa, validate_bridge};
use bmc_edsl::combinators::{
    Allpass, DelayLine, IndexedDelayLine, OnePole, StereoAllpass, StereoBiquad, StereoBiquadCoeffs,
    StereoDelayLine, StereoIndexedDelayLine, StereoOnePole, dot2, dot2_stereo, one_pole,
    one_pole_stereo, schroeder_allpass, schroeder_allpass_stereo, sum, sum_stereo,
};
use bmc_edsl::interp::{FlagLatch, HardwareHooks, Interpreter, MachineState};
use bmc_edsl::ir::{BitOp, CondCode, Kernel, MemAddr, MemBank, TapWidth};
use bmc_edsl::numfmt::DspWord;
use bmc_edsl::prelude::*;
use bmc_edsl::sched_export::{ExportConfig, ExportedKernel, export_kernel_bundle};
use bmc_edsl::stereo::{IndexedView, StereoCells, StereoIndexedView};

fn w(x: f64) -> DspWord {
    DspWord::from_f64_nearest(x)
}

fn load_isa_and_bridge() -> (IsaDoc, BridgeSpec, ValidatedIsa) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let isa: IsaDoc =
        serde_json::from_str(&std::fs::read_to_string(root.join("../../asm/isa.json")).unwrap())
            .unwrap();
    let bridge: BridgeSpec =
        toml::from_str(&std::fs::read_to_string(root.join("isa_bridge.toml")).unwrap()).unwrap();
    let validated = validate_bridge(&isa, &bridge).expect("isa_bridge.toml must validate");
    (isa, bridge, validated)
}

fn export(k: &Kernel) -> ExportedKernel {
    let (isa, bridge, validated) = load_isa_and_bridge();
    export_kernel_bundle(k, &isa, &bridge, &validated, &ExportConfig::default(), &BTreeMap::new())
        .unwrap_or_else(|e| panic!("export_kernel_bundle failed for {}: {e:?}", k.name))
}

fn exported_mnemonics(exp: &ExportedKernel) -> Vec<String> {
    exp.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .flat_map(|i| i.candidates.iter().map(|c| c.mnemonic.clone()))
        .collect()
}

/// Hardware-accurate SFU & condition hooks for testing `edsl.rs` SFU wrappers.
struct SfuHooks;

/// Quantize a positive seed approximation to 8 fractional bits (matches ROM seed accuracy).
fn quant8(v: f64) -> DspWord {
    DspWord::from_f64_nearest((v * 256.0).round() / 256.0)
}

impl HardwareHooks for SfuHooks {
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

    fn eval_divseed(&self, num: DspWord, den: DspWord) -> [DspWord; 3] {
        let dv = den.to_f64();
        if dv == 0.0 {
            return [DspWord::ZERO; 3];
        }
        let sign = dv.signum();
        let ad = dv.abs();
        let e = ad.log2().floor() as i32;
        let m = ad * 2.0f64.powi(-e); // [1.0, 2.0)
        let d = num.to_f64() * sign * 2.0f64.powi(-e);
        [w(d), quant8(1.0 / m), w(m)]
    }

    fn eval_recipseed(&self, y: DspWord) -> [DspWord; 3] {
        let yv = y.to_f64();
        if yv == 0.0 {
            return [DspWord::ZERO; 3];
        }
        let sign = yv.signum();
        let ay = yv.abs();
        let e = ay.log2().floor() as i32;
        if -e >= 9 {
            return [DspWord::ZERO; 3];
        }
        let m = ay * 2.0f64.powi(-e); // [1.0, 2.0)
        [w(sign * 2.0f64.powi(-e)), quant8(1.0 / m), w(m)]
    }

    fn eval_sqrtsplit(&self, y: DspWord) -> [DspWord; 3] {
        let yv = y.to_f64();
        if yv <= 0.0 {
            return [DspWord::ZERO; 3];
        }
        // Choose integer k so m = y / 2^(2k) is in [1.0, 4.0), t = 2^k.
        let k = (yv.log2() / 2.0).floor() as i32;
        let t = 2.0f64.powi(k);
        let m = yv / (t * t);
        [w(m), quant8(1.0 / m.sqrt()), w(t)]
    }

    fn eval_expsplit(&self, y: DspWord) -> [DspWord; 2] {
        let yv = y.to_f64();
        let fl = yv.floor();
        let frac = yv - fl;
        [w(fl.exp()), w(frac)]
    }

    fn eval_log2split(&self, y: DspWord) -> [DspWord; 2] {
        let yv = y.to_f64();
        if yv <= 0.0 {
            return [DspWord::ZERO; 2];
        }
        let mut e = yv.log2().floor() as i32;
        let mut m = yv * 2.0f64.powi(-e);
        if m >= 1.5 {
            m *= 0.5;
            e += 1;
        }
        [w(e as f64), w(m)]
    }

    fn eval_atanhsplit(&self, y: DspWord) -> [DspWord; 3] {
        let x = y.to_f64();
        let xp1 = x + 1.0;
        let xm1 = x - 1.0;
        if xp1 <= 0.0 {
            return [DspWord::ZERO; 3];
        }
        let k = xp1.log2().floor() as i32;
        let scale = 2.0f64.powi(-k);
        let d = xm1 * scale;
        let m = xp1 * scale; // [1.0, 2.0)
        [w(d), w(m), quant8(1.0 / m)]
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

fn run_sfu_unary(k: &Kernel, x: f64) -> f64 {
    let interp = Interpreter::new(SfuHooks);
    let mut st = MachineState::new(0x0800, 0);
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0300 }, w(x));
    interp.step(k, &mut st).expect("sfu kernel runs");
    st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0010 }).to_f64()
}

// =============================================================================
// 1. SFU Wrappers: Interpreter Accuracy + `export_kernel_bundle` Lowering
// =============================================================================

#[test]
fn sfu_recip_interp_and_export() {
    let k = build_kernel("sfu_recip", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.recip());
    });
    for &x in &[0.125, 0.5, 1.0, 2.5, -4.0, 16.0] {
        let got = run_sfu_unary(&k, x);
        let exp = 1.0 / x;
        assert!(
            (got - exp).abs() < 1e-6,
            "recip({x}): got {got}, expected {exp}"
        );
    }
    let mn = exported_mnemonics(&export(&k));
    assert!(mn.iter().any(|m| m == "recipseed"), "missing recipseed: {mn:?}");
    assert!(mn.iter().any(|m| m == "newton"), "missing newton: {mn:?}");
}

#[test]
fn sfu_sqrt_and_rsqrt_interp_and_export() {
    let k_sqrt = build_kernel("sfu_sqrt", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.sqrt());
    });
    let k_rsqrt = build_kernel("sfu_rsqrt", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.rsqrt());
    });
    for &x in &[0.0625, 0.25, 1.0, 2.0, 4.0, 9.0] {
        let got_s = run_sfu_unary(&k_sqrt, x);
        let exp_s = x.sqrt();
        assert!(
            (got_s - exp_s).abs() < 2e-6,
            "sqrt({x}): got {got_s}, expected {exp_s}"
        );

        let got_r = run_sfu_unary(&k_rsqrt, x);
        let exp_r = 1.0 / x.sqrt();
        assert!(
            (got_r - exp_r).abs() < 2e-6,
            "rsqrt({x}): got {got_r}, expected {exp_r}"
        );
    }
    let mn_s = exported_mnemonics(&export(&k_sqrt));
    assert!(mn_s.iter().any(|m| m == "sqrtsplit"), "sqrt missing sqrtsplit: {mn_s:?}");
    let mn_r = exported_mnemonics(&export(&k_rsqrt));
    assert!(mn_r.iter().any(|m| m == "sqrtsplit"), "rsqrt missing sqrtsplit: {mn_r:?}");
    assert!(mn_r.iter().any(|m| m == "recipseed"), "rsqrt missing recipseed: {mn_r:?}");
}

#[test]
fn sfu_exp_and_exp2_interp_and_export() {
    let k_exp = build_kernel("sfu_exp", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.exp());
    });
    let k_exp2 = build_kernel("sfu_exp2", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.exp2());
    });
    for &x in &[-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0] {
        let got = run_sfu_unary(&k_exp, x);
        let exp = x.exp();
        let rel = (got - exp).abs() / exp.max(1e-6);
        assert!(rel < 2e-5, "exp({x}): got {got}, expected {exp} (rel={rel})");
    }
    for &x in &[-3.0, -1.0, 0.0, 0.5, 1.0, 2.5, 4.0] {
        let got = run_sfu_unary(&k_exp2, x);
        let exp = 2.0f64.powf(x);
        let rel = (got - exp).abs() / exp.max(1e-6);
        assert!(rel < 2e-5, "exp2({x}): got {got}, expected {exp} (rel={rel})");
    }
    assert!(exported_mnemonics(&export(&k_exp)).iter().any(|m| m == "expsplit"));
    assert!(exported_mnemonics(&export(&k_exp2)).iter().any(|m| m == "expsplit"));
}

#[test]
fn sfu_log2_and_ln_interp_and_export() {
    let k_log2 = build_kernel("sfu_log2", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.log2());
    });
    let k_ln = build_kernel("sfu_ln", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.ln());
    });
    for &x in &[0.125, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0, 8.0] {
        let got_l2 = run_sfu_unary(&k_log2, x);
        let exp_l2 = x.log2();
        assert!(
            (got_l2 - exp_l2).abs() < 2e-5,
            "log2({x}): got {got_l2}, expected {exp_l2}"
        );

        let got_ln = run_sfu_unary(&k_ln, x);
        let exp_ln = x.ln();
        assert!(
            (got_ln - exp_ln).abs() < 2e-5,
            "ln({x}): got {got_ln}, expected {exp_ln}"
        );
    }
    assert!(exported_mnemonics(&export(&k_log2)).iter().any(|m| m == "log2split"));
    assert!(exported_mnemonics(&export(&k_ln)).iter().any(|m| m == "log2split"));
}

#[test]
fn sfu_tanh_interp_and_export() {
    let k = build_kernel("sfu_tanh", |kb| {
        let x = kb.slot(0x2300).get();
        kb.slot(0x2010).set(x.tanh());
    });
    for &x in &[-4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0] {
        let got = run_sfu_unary(&k, x);
        let exp = x.clamp(-3.0, 3.0).tanh();
        assert!(
            (got - exp).abs() < 2e-5,
            "tanh({x}): got {got}, expected {exp}"
        );
    }
    let mn = exported_mnemonics(&export(&k));
    assert!(mn.iter().any(|m| m == "expsplit"), "tanh missing expsplit: {mn:?}");
    assert!(mn.iter().any(|m| m == "divseed" || m == "divseedr"), "tanh missing divseed: {mn:?}");
    assert!(mn.iter().any(|m| m == "newton"), "tanh missing newton: {mn:?}");
}

#[test]
fn sfu_atanh_split_interp_and_export() {
    let k = build_kernel("sfu_atanh_split", |kb| {
        let x = kb.slot(0x2300).get();
        let (d, y, d1) = x.atanh_split();
        kb.slot(0x2010).set(d);
        kb.slot(0x2011).set(y);
        kb.slot(0x2012).set(d1);
    });
    let interp = Interpreter::new(SfuHooks);
    for &x in &[0.5, 1.5, 2.0, 3.0] {
        let mut st = MachineState::new(0x0800, 0);
        st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0300 }, w(x));
        interp.step(&k, &mut st).expect("atanh_split runs");
        let d = st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0010 }).to_f64();
        let y = st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0011 }).to_f64();
        let d1 = st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0012 }).to_f64();
        assert!((d / y - (x - 1.0) / (x + 1.0)).abs() < 1e-6, "atanh_split ratio mismatch for x={x}");
        assert!((d1 - 1.0 / y).abs() < 0.01, "atanh_split seed mismatch for x={x}");
    }
    let mn = exported_mnemonics(&export(&k));
    assert!(mn.iter().any(|m| m == "atanhsplit"), "missing atanhsplit candidate: {mn:?}");
}

// =============================================================================
// 2. `IndexedView`, `StereoIndexedView`, `clear_run`, `define_reg_sub_stereo`
// =============================================================================

#[test]
fn indexed_view_compact_and_10bit_paths() {
    let k = build_kernel("indexed_view_both", |kb| {
        kb.set_hreg(HReg::H5, DspWord::ZERO.add_index_16384(4));
        // Compact 4-bit path (< 16): offsets 1, 2
        let v_lo = IndexedView::new(MemBank::Bank1, HReg::H5, 0);
        let a = v_lo.get(kb, 1);
        v_lo.set(kb, 2, a * 2.0);

        // 10-bit ldf/stf path (>= 16 && < 1024): base 0x40, offsets 0x40 and 0x120
        let v_hi = IndexedView::new(MemBank::Bank5, HReg::H5, 0x040);
        let b = v_hi.get(kb, 0);
        v_hi.set(kb, 0x0e0, b + a);
    });

    // Interpreter semantics
    let interp = Interpreter::new(SfuHooks);
    let mut st = MachineState::new(0x0800, 0);
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 4 + 1 }, w(0.25));
    st.write_mem(MemAddr { bank: MemBank::Bank5, offset: 4 + 0x040 }, w(0.75));
    interp.step(&k, &mut st).expect("indexed_view kernel runs");
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 4 + 2 }), w(0.5));
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank5, offset: 4 + 0x120 }), w(1.0));

    // Export lowering: `< 16` uses compact ops; `>= 16` uses `ldf`/`stf` with exact ref_addr.
    let exp = export(&k);
    let mut saw_ldf_a440 = false;
    let mut saw_stf_a520 = false;
    for blk in &exp.blocks {
        for inst in &blk.insts {
            let mns: Vec<&str> = inst.candidates.iter().map(|c| c.mnemonic.as_str()).collect();
            let meta = exp.inst_meta.get(&inst.inst_id).expect("meta");
            if mns.contains(&"ldf") && meta.ref_addr == Some((5 << 13) | (1 << 10) | 0x040) {
                saw_ldf_a440 = true;
            }
            if mns.contains(&"stf") && meta.ref_addr == Some((5 << 13) | (1 << 10) | 0x120) {
                saw_stf_a520 = true;
            }
        }
    }
    assert!(saw_ldf_a440, "expected 10-bit ldf at Bank5 + H5 + 0x040");
    assert!(saw_stf_a520, "expected 10-bit stf at Bank5 + H5 + 0x120");
}

#[test]
fn stereo_indexed_view_compact_and_10bit_paths() {
    let k = build_kernel("stereo_indexed_view_both", |kb| {
        kb.set_hreg(HReg::H6, DspWord::ZERO.add_index_16384(8));
        let lo = StereoIndexedView::new(MemBank::Bank0, MemBank::Bank1, HReg::H6, 0, 2);
        let hi = StereoIndexedView::new(MemBank::Bank0, MemBank::Bank1, HReg::H6, 0x020, 0x060);
        let s_lo = lo.get(kb, 1);
        let s_hi = hi.get(kb, 4);
        lo.set(kb, 3, s_lo + s_hi);
        hi.set(kb, 5, s_lo - s_hi);
    });

    let interp = Interpreter::new(SfuHooks);
    let mut st = MachineState::new(0x0800, 0);
    st.write_mem(MemAddr { bank: MemBank::Bank0, offset: 8 + 1 }, w(1.0));
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 8 + 3 }, w(0.5));
    st.write_mem(MemAddr { bank: MemBank::Bank0, offset: 8 + 0x24 }, w(0.25));
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 8 + 0x64 }, w(-0.25));
    interp.step(&k, &mut st).expect("stereo_indexed_view runs");

    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank0, offset: 8 + 3 }), w(1.25));
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 8 + 5 }), w(0.25));
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank0, offset: 8 + 0x25 }), w(0.75));
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 8 + 0x65 }), w(0.75));

    let mn = exported_mnemonics(&export(&k));
    assert!(mn.iter().any(|m| m == "ldf"), "stereo indexed >= 16 must emit ldf: {mn:?}");
    assert!(mn.iter().any(|m| m == "stf"), "stereo indexed >= 16 must emit stf: {mn:?}");
}

#[test]
fn clear_run_spans_compact_and_10bit() {
    let k = build_kernel("clear_run_20", |kb| {
        kb.set_hreg(HReg::H4, DspWord::ZERO.add_index_16384(10));
        kb.clear_run(MemBank::Bank1, HReg::H4, 20, 0.0);
    });

    let interp = Interpreter::new(SfuHooks);
    let mut st = MachineState::new(0x0800, 0);
    for off in 0..40u16 {
        st.write_mem(MemAddr { bank: MemBank::Bank1, offset: off }, w(0.5));
    }
    interp.step(&k, &mut st).expect("clear_run runs");

    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 9 }), w(0.5));
    for off in 10..30u16 {
        assert_eq!(
            st.read_mem(MemAddr { bank: MemBank::Bank1, offset: off }),
            DspWord::ZERO,
            "cell {off} should have been cleared"
        );
    }
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 30 }), w(0.5));

    let exp = export(&k);
    let mn = exported_mnemonics(&exp);
    assert!(mn.iter().any(|m| m == "stb1idx_h4"), "offsets 0..16 should offer compact non-post-inc store: {mn:?}");
    assert!(mn.iter().any(|m| m == "stf"), "offsets 16..20 should offer 10-bit stf: {mn:?}");
}

#[test]
fn define_reg_sub_stereo_interp_and_export() {
    let mut prog = Program::new("stereo_reg_sub_test");
    let mix = prog.define_reg_sub_stereo("stereo_rot", |_k, x| x.rot2x2(0.75, 0.25));
    prog.set_main(|kb| {
        let inp = kb.view_stereo(StereoCells::pair(0x2300)).get(0);
        let outs = kb.call_reg(&mix, &[inp.l(), inp.r()]);
        kb.view_stereo(StereoCells::pair(0x2010))
            .set(0, StereoSig::new(outs[0], outs[1]));
    });
    prog.validate().expect("stereo program validates");

    // Interpreter verification
    let interp = Interpreter::new(SfuHooks);
    let mut st = MachineState::new(0x0800, 0);
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0300 }, w(1.0));
    st.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0301 }, w(-0.5));
    interp.step_program(&prog, &mut st).expect("step_program runs");
    // L = 1.0*0.75 + (-0.5)*0.25 = 0.625
    // R = (-0.5)*0.75 + 1.0*0.25 = -0.125
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0010 }), w(0.625));
    assert_eq!(st.read_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0011 }), w(-0.125));

    // Export verification: RegAbi is r0,r1 -> r0,r1 and lowers cleanly.
    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export_bundles succeeds");
    assert_eq!(exported.subs.len(), 1);
    let abi = exported.subs[0].reg_abi.as_ref().expect("stereo sub has reg_abi");
    assert_eq!(abi.inputs, vec![0, 1]);
    assert_eq!(abi.outputs, vec![0, 1]);
}

// =============================================================================
// 3. Combinators: Bit-Exact Equivalence + Zero Extra Exported Instructions
// =============================================================================

fn assert_zero_overhead_equiv(comb: &Kernel, hand: &Kernel, samples: u32) {
    common::assert_bit_exact(comb, hand, samples);
    let e_comb = export(comb);
    let e_hand = export(hand);
    let n_comb: usize = e_comb.blocks.iter().map(|b| b.insts.len()).sum();
    let n_hand: usize = e_hand.blocks.iter().map(|b| b.insts.len()).sum();
    assert_eq!(
        n_comb, n_hand,
        "combinator {} emitted {n_comb} ops vs hand-written {} ({n_hand} ops)",
        comb.name, hand.name
    );
}

#[test]
fn combinator_dot2_and_dot2_stereo_exact() {
    let k_comb = build_kernel("comb_dot2", |kb| {
        let a0 = kb.slot(0x2008).get();
        let b0 = kb.slot(0x2009).get();
        let a1 = kb.slot(0x2030).get();
        let b1 = kb.slot(0x2031).get();
        kb.slot(0x2100).set(dot2(a0, b0, a1, b1));

        let s0 = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let s1 = kb.view_stereo(StereoCells::pair(0x2030)).get(0);
        kb.view_stereo(StereoCells::pair(0x2102)).set(0, dot2_stereo(s0, 0.5, s1, -0.25));
    });
    let k_hand = build_kernel("hand_dot2", |kb| {
        let a0 = kb.slot(0x2008).get();
        let b0 = kb.slot(0x2009).get();
        let a1 = kb.slot(0x2030).get();
        let b1 = kb.slot(0x2031).get();
        kb.slot(0x2100).set(a0 * b0 + a1 * b1);

        let s0 = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let s1 = kb.view_stereo(StereoCells::pair(0x2030)).get(0);
        kb.view_stereo(StereoCells::pair(0x2102)).set(0, s0 * 0.5 + s1 * -0.25);
    });
    assert_zero_overhead_equiv(&k_comb, &k_hand, 16);
}

#[test]
fn combinator_sum_all_arities_exact() {
    let k_comb = build_kernel("comb_sum", |kb| {
        let v: Vec<Sig> = (0..8u16).map(|i| kb.slot(0x2200 + i).get()).collect();
        kb.slot(0x2100).set(sum(&[]));
        kb.slot(0x2101).set(sum(&v[..1]));
        kb.slot(0x2102).set(sum(&v[..2]));
        kb.slot(0x2103).set(sum(&v[..3]));
        kb.slot(0x2104).set(sum(&v[..5]));
        kb.slot(0x2105).set(sum(&v[..8]));

        let sv: Vec<StereoSig> = (0..3u16)
            .map(|i| kb.view_stereo(StereoCells::at(0x2220, 3)).get(i))
            .collect();
        kb.view_stereo(StereoCells::pair(0x2110)).set(0, sum_stereo(&sv));
    });
    let k_hand = build_kernel("hand_sum", |kb| {
        let v: Vec<Sig> = (0..8u16).map(|i| kb.slot(0x2200 + i).get()).collect();
        kb.slot(0x2100).set(Sig::ZERO);
        kb.slot(0x2101).set(v[0]);
        kb.slot(0x2102).set(v[0] + v[1]);
        kb.slot(0x2103).set(v[0] + v[1] + v[2]);
        kb.slot(0x2104).set(v[0] + v[1] + v[2] + v[3] + v[4]);
        kb.slot(0x2105).set(v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7]);

        let sv: Vec<StereoSig> = (0..3u16)
            .map(|i| kb.view_stereo(StereoCells::at(0x2220, 3)).get(i))
            .collect();
        kb.view_stereo(StereoCells::pair(0x2110)).set(0, sv[0] + sv[1] + sv[2]);
    });
    assert_zero_overhead_equiv(&k_comb, &k_hand, 16);
    // Verify 3+ sums lower through `sum8`/`add3` candidates.
    let mn = exported_mnemonics(&export(&k_comb));
    assert!(mn.iter().any(|m| m == "sum8"), "sum of 3+ should offer sum8: {mn:?}");
}

#[test]
fn combinator_one_pole_mono_and_stereo_exact() {
    let k_comb = build_kernel("comb_one_pole", |kb| {
        let x = kb.slot(0x2008).get();
        let coeff = kb.slot(0x2200).get();
        let lp = OnePole::at(kb, 0x2100);
        let y = lp.step(x, coeff);
        kb.slot(0x2101).set(one_pole(x, y, 0.25));

        let xs = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let slp = StereoOnePole::pair_at(kb, 0x2110);
        let ys = slp.step(xs, coeff);
        kb.view_stereo(StereoCells::pair(0x2112))
            .set(0, one_pole_stereo(xs, ys, 0.25));
    });
    let k_hand = build_kernel("hand_one_pole", |kb| {
        let x = kb.slot(0x2008).get();
        let coeff = kb.slot(0x2200).get();
        let st = kb.slot(0x2100);
        let prev = st.get();
        let y = prev + (x - prev) * coeff;
        st.set(y);
        kb.slot(0x2101).set(y + (x - y) * 0.25);

        let xs = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let sv = kb.view_stereo(StereoCells::pair(0x2110));
        let prevs = sv.get(0);
        let ys = prevs + (xs - prevs) * coeff;
        sv.set(0, ys);
        kb.view_stereo(StereoCells::pair(0x2112))
            .set(0, ys + (xs - ys) * 0.25);
    });
    assert_zero_overhead_equiv(&k_comb, &k_hand, 32);
}

#[test]
fn combinator_schroeder_allpass_and_delay_lines_exact() {
    let k_comb = build_kernel("comb_allpass", |kb| {
        let x = kb.slot(0x2008).get();
        let g = kb.slot(0x2200).get();
        let ap = Allpass::new(DelayLine::at(kb, 0x2120, 4));
        let y = ap.step(x, 3, 0, g);
        kb.slot(0x2100).set(y);

        // Standalone stateless schroeder_allpass + IndexedDelayLine
        kb.set_hreg(HReg::H5, DspWord::ZERO.add_index_16384(4));
        let idl = IndexedDelayLine::new(IndexedView::new(MemBank::Bank0, HReg::H5, 0));
        let tap = idl.read(kb, 2);
        let (out2, wr2) = schroeder_allpass(y, tap, 0.5);
        idl.write(kb, 1, wr2);
        kb.slot(0x2101).set(out2);

        // Stereo allpass + StereoDelayLine + StereoIndexedDelayLine
        let xs = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let sap = StereoAllpass::new(StereoDelayLine::at(kb, 0x2140, 4));
        let ys = sap.step(xs, 3, 0, g);
        kb.view_stereo(StereoCells::pair(0x2102)).set(0, ys);

        let sidl = StereoIndexedDelayLine::new(StereoIndexedView::new(
            MemBank::Bank0,
            MemBank::Bank1,
            HReg::H5,
            0x20,
            0x30,
        ));
        let stap = sidl.read(kb, 1);
        let (sout2, swr2) = schroeder_allpass_stereo(ys, stap, 0.5);
        sidl.write(kb, 2, swr2);
        kb.view_stereo(StereoCells::pair(0x2104)).set(0, sout2);
    });

    let k_hand = build_kernel("hand_allpass", |kb| {
        let x = kb.slot(0x2008).get();
        let g = kb.slot(0x2200).get();
        let dl = kb.cells(4, 0x2120);
        let tap = dl.get(3);
        let wr = x + tap * g;
        let y = tap - wr * g;
        dl.set(0, wr);
        kb.slot(0x2100).set(y);

        kb.set_hreg(HReg::H5, DspWord::ZERO.add_index_16384(4));
        let tap2 = kb.load_indexed(MemBank::Bank0, HReg::H5, 2);
        let wr2 = y + tap2 * 0.5;
        let out2 = tap2 - wr2 * 0.5;
        kb.store_indexed(MemBank::Bank0, HReg::H5, 1, wr2);
        kb.slot(0x2101).set(out2);

        let xs = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let sdl = kb.stereo(4, 0x2140);
        let stap0 = sdl.get(3);
        let swr0 = xs + stap0 * g;
        let ys = stap0 - swr0 * g;
        sdl.set(0, swr0);
        kb.view_stereo(StereoCells::pair(0x2102)).set(0, ys);

        let st_l = kb.load_indexed10(MemBank::Bank0, HReg::H5, 0x21);
        let st_r = kb.load_indexed10(MemBank::Bank1, HReg::H5, 0x31);
        let stap = StereoSig::new(st_l, st_r);
        let swr2 = ys + stap * 0.5;
        let sout2 = stap - swr2 * 0.5;
        kb.store_indexed10(MemBank::Bank0, HReg::H5, 0x22, swr2.l());
        kb.store_indexed10(MemBank::Bank1, HReg::H5, 0x32, swr2.r());
        kb.view_stereo(StereoCells::pair(0x2104)).set(0, sout2);
    });

    assert_zero_overhead_equiv(&k_comb, &k_hand, 32);
}

#[test]
fn combinator_stereo_biquad_df1_and_df2t_exact() {
    let k_comb = build_kernel("comb_stereo_biquad", |kb| {
        let x = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let p = kb.params(5, 0x2300);
        let c = StereoBiquadCoeffs::new([p[0], p[1], p[2]], [p[3], p[4]]);

        let bq1 = StereoBiquad::new(kb.stereo(4, 0x2120));
        let y1 = bq1.step_df1(x, &c);
        kb.view_stereo(StereoCells::pair(0x2100)).set(0, y1);

        let bq2 = StereoBiquad::new(kb.stereo(2, 0x2140));
        let y2 = bq2.step_df2t(y1, &c);
        kb.view_stereo(StereoCells::pair(0x2102)).set(0, y2);
    });

    let k_hand = build_kernel("hand_stereo_biquad", |kb| {
        let x = kb.view_stereo(StereoCells::pair(0x2008)).get(0);
        let p = kb.params(5, 0x2300);

        let st1 = kb.stereo(4, 0x2120);
        let x1 = st1.get(0);
        let x2 = st1.get(1);
        let y1p = st1.get(2);
        let y2p = st1.get(3);
        let y1 = x * p[0] + x1 * p[1] + x2 * p[2] + y1p * p[3] + y2p * p[4];
        st1.set(1, x1);
        st1.set(0, x);
        st1.set(3, y1p);
        st1.set(2, y1);
        kb.view_stereo(StereoCells::pair(0x2100)).set(0, y1);

        let st2 = kb.stereo(2, 0x2140);
        let s1 = st2.get(0);
        let s2 = st2.get(1);
        let y2 = y1 * p[0] + s1;
        let next_s1 = y1 * p[1] + y2 * p[3] + s2;
        let next_s2 = y1 * p[2] + y2 * p[4];
        st2.set(0, next_s1);
        st2.set(1, next_s2);
        kb.view_stereo(StereoCells::pair(0x2102)).set(0, y2);
    });

    assert_zero_overhead_equiv(&k_comb, &k_hand, 32);
}

#[test]
fn reloc_views_and_non_static_branch() {
    use bmc_edsl::ir::{MemAddr, MemRef};
    use bmc_edsl::stereo::{RelocCellsView, RelocParamsView, RelocStereoView};

    // Non-'static local slice borrowed directly inside `branch` and `branch_val` closures.
    let local_gains = vec![0.5f64, -0.25f64];
    let gains_slice: &[f64] = &local_gains;

    let k_reloc = build_kernel("reloc_and_branch", |kb| {
        let in_v = RelocCellsView::new(MemRef::Fixed(MemAddr::from_flat(0x2008)), 2);
        let out_v = RelocCellsView::new(MemRef::Fixed(MemAddr::from_flat(0x2100)), 2);
        let st_in = RelocStereoView::new(
            MemRef::Fixed(MemAddr::from_flat(0x2008)),
            MemRef::Fixed(MemAddr::from_flat(0x2009)),
            1,
        );
        let st_out = RelocStereoView::new(
            MemRef::Fixed(MemAddr::from_flat(0x2102)),
            MemRef::Fixed(MemAddr::from_flat(0x2103)),
            1,
        );
        let params = RelocParamsView::new(MemRef::Fixed(MemAddr::from_flat(0x2200)), 2);

        let x = in_v.get(0);
        let cond = x.gt(0.0);
        let y = kb.branch_val(cond, |_kb| x * gains_slice[0], |_kb| x * gains_slice[1]);
        out_v.set(0, y);

        let s = st_in.get(0);
        kb.branch(
            cond,
            |_kb| st_out.set(0, s * params[0]),
            |_kb| st_out.set(0, s * params[1]),
        );
    });

    let k_fixed = build_kernel("fixed_and_branch", |kb| {
        let in_v = kb.cells(2, 0x2008);
        let out_v = kb.cells(2, 0x2100);
        let st_in = kb.view_stereo(StereoCells::pair(0x2008));
        let st_out = kb.view_stereo(StereoCells::pair(0x2102));
        let params = kb.view_params(ParamsCells::at(0x2200, 2));

        let x = in_v.get(0);
        let cond = x.gt(0.0);
        let g0 = gains_slice[0];
        let g1 = gains_slice[1];
        let y = kb.branch_val(cond, move |_kb| x * g0, move |_kb| x * g1);
        out_v.set(0, y);

        let s = st_in.get(0);
        let p0 = params[0];
        let p1 = params[1];
        kb.branch(
            cond,
            move |_kb| st_out.set(0, s * p0),
            move |_kb| st_out.set(0, s * p1),
        );
    });

    assert_zero_overhead_equiv(&k_reloc, &k_fixed, 16);
}
