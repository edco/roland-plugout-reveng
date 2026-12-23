//! Differential test: the stereo-pair + layout-table sugar port of seg0845
//! (`seg0845`) must be BIT-EXACT against the original hand-unrolled `_l`/`_r`
//! body (`seg0845_baseline`) under the bit-exact IR interpreter, across a
//! deterministic input sweep. This is the semantic gate for the sugar layer
//! (`bmc_edsl::stereo`): same poked defaults, same inputs, every cell of
//! every touched bank equal after every sample.

use bmc_edsl::interp::{FlagLatch, HardwareHooks, Interpreter, MachineState};
use bmc_edsl::ir::{BitOp, CondCode, MemAddr, MemBank, TapWidth};
use bmc_edsl::numfmt::DspWord;

#[allow(dead_code)]
mod k845_example {
    include!("../../../../mc-1r1/dsp/k845_comp.rs");
}
#[allow(dead_code)]
mod k845_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k845_comp_baselines.rs");
}
use k845_example::{seg0845, ENV_PARAMS, ENV_STATE, SMOOTH_STATE};
use k845_baselines::seg0845_baseline;
use bmc_edsl::mc101_layout::{VOICE_IN, VOICE_OUT};

struct NullHooks;

impl HardwareHooks for NullHooks {
    fn eval_cond(&self, _cc: CondCode, _flags: &[FlagLatch; 5]) -> bool {
        false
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

/// Banks seg0845 touches: Bank0 state cells, Bank1 I/O cells, Bank6 param page.
const BANKS: [MemBank; 3] = [MemBank::Bank0, MemBank::Bank1, MemBank::Bank6];

fn snapshot(state: &MachineState) -> Vec<(u8, u16, DspWord)> {
    let mut v = Vec::new();
    for (bi, bank) in BANKS.iter().enumerate() {
        for off in 0..0x0800u16 {
            v.push((bi as u8, off, state.read_mem(MemAddr { bank: *bank, offset: off })));
        }
    }
    v
}

fn lcg_word(seed: &mut u64) -> DspWord {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let unit = ((*seed) >> 40) as f64 / (1u64 << 24) as f64; // [0,1)
    DspWord::from_f64_nearest(unit * 1.6 - 0.8)
}

#[test]
fn seg0845_stereo_sugar_is_bit_exact_vs_baseline() {
    let sugar = seg0845();
    let base = seg0845_baseline();
    sugar.validate().expect("sugar kernel validate");
    base.validate().expect("baseline kernel validate");

    let interp = Interpreter::new(NullHooks);
    let mut s_sugar = MachineState::new(0x0800, 0);
    let mut s_base = MachineState::new(0x0800, 0);
    s_sugar.load_poked_defaults(&sugar);
    s_base.load_poked_defaults(&base);

    // Host-side env/mod parameters (bank-6 SLOTS the kernel reads; the
    // stock boot defaults leave the output at exactly 0, so give real values
    // to both machines identically).
    for (addr, val) in [
        (0xc1f4u16, 0.5),   // pre_gain
        (0xc1f5, 0.1),      // env_bias
        (0xc1f6, 0.3),      // env_drive
        (0xc1f7, 0.8),      // env_scale
        (0xc1f8, 0.4),      // mod_depth_a
        (0xc1f9, 0.4),      // mod_depth_b
        (0xc1fa, 0.5),      // out_gain
    ] {
        let w = DspWord::from_f64_nearest(val);
        s_sugar.write_mem(MemAddr::from_flat(addr), w);
        s_base.write_mem(MemAddr::from_flat(addr), w);
    }

    let mut seed = 0x5EED1234u64;
    for sample in 0..64u32 {
        // Drive the shared VOICE_IN pair identically for both machines.
        let l = lcg_word(&mut seed);
        let r = lcg_word(&mut seed);
        for st in [&mut s_sugar, &mut s_base] {
            st.write_mem(MemAddr::from_flat(VOICE_IN.base), l);
            st.write_mem(MemAddr::from_flat(VOICE_IN.base + VOICE_IN.stride), r);
        }
        interp.step(&sugar, &mut s_sugar).expect("sugar sample runs");
        interp.step(&base, &mut s_base).expect("baseline sample runs");

        let a = snapshot(&s_sugar);
        let b = snapshot(&s_base);
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(
                x.2, y.2,
                "sample {sample}: cell bank{}+{:#06x} diverged: sugar {:?} vs baseline {:?}",
                x.0, x.1, x.2, y.2
            );
        }
    }

    // The port must actually exercise the stereo path: outputs non-zero.
    let out_l = s_sugar.read_mem(MemAddr::from_flat(VOICE_OUT.base));
    assert_ne!(out_l, DspWord::ZERO, "sugar output cell untouched?");
    // Layout descriptors must cover exactly the cells used.
    assert!(ENV_PARAMS.contains(0xc1f4) && ENV_PARAMS.contains(0xc1fa));
    assert!(ENV_STATE.contains(0x0080) && ENV_STATE.contains(0x0085));
    assert!(SMOOTH_STATE.contains(0x0086) && SMOOTH_STATE.contains(0x0088));
}

// `FoldCells`: the modulo-fold addressing lives on the descriptor; the
// address math is `base + i % len` (the seg42 `c1b5 + i % 8` idiom).
#[test]
fn fold_cells_descriptor_math() {
    use bmc_edsl::stereo::FoldCells;
    let t = FoldCells::at(0xc1b5, 8);
    assert_eq!(t.addr(0), 0xc1b5);
    assert_eq!(t.addr(7), 0xc1bc);
    assert_eq!(t.addr(8), 0xc1b5);
    assert_eq!(t.addr(15), 0xc1bc);
    assert_eq!(t.addr(23), 0xc1bc);
}
