//! Shared differential harness for sugar ports: runs two kernels (sugar
//! port + hand-written baseline) on identically seeded machines under the
//! bit-exact IR interpreter and compares EVERY cell of banks 0..=6 after
//! every sample.
//!
//! Memory is seeded with a deterministic LCG over the full address space
//! (the poke page, state cells, program-word cells: everything), the
//! standard voice/delay input cells are refreshed each sample, and both
//! machines get identical seeds. If the interpreter cannot run the kernel
//! (e.g. unsupported op for this kernel class), the harness falls back to
//! demanding structurally IDENTICAL IR streams, which is the stronger
//! claim (identical lowering => identical everything).

#![allow(dead_code)]

use bmc_edsl::interp::{FlagLatch, HardwareHooks, Interpreter, MachineState};
use bmc_edsl::ir::{BitOp, CondCode, Kernel, MemAddr, MemBank, TapWidth};
use bmc_edsl::numfmt::DspWord;

pub struct NullHooks;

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

/// Banks the ports touch (Bank7 = DSPM only, not exercised here).
pub const BANKS: [MemBank; 7] = [
    MemBank::Bank0,
    MemBank::Bank1,
    MemBank::Bank2,
    MemBank::Bank3,
    MemBank::Bank4,
    MemBank::Bank5,
    MemBank::Bank6,
];

/// Input cells refreshed each sample (voice bus + seg1458 in pair).
pub const INPUT_CELLS: [u16; 4] = [0x2008, 0x2009, 0x2030, 0x2031];

pub struct Lcg(pub u64);
impl Lcg {
    pub fn next_word(&mut self) -> DspWord {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = (self.0 >> 40) as f64 / (1u64 << 24) as f64; // [0,1)
        DspWord::from_f64_nearest(unit * 1.6 - 0.8)
    }
}

fn snapshot(state: &MachineState) -> Vec<DspWord> {
    let mut v = Vec::with_capacity(BANKS.len() * 0x800);
    for bank in BANKS {
        for off in 0..0x0800u16 {
            v.push(state.read_mem(MemAddr { bank, offset: off }));
        }
    }
    v
}

fn seeded_state(kernel: &Kernel, rng: &mut Lcg) -> MachineState {
    let mut st = MachineState::new(0x0800, 0);
    st.load_poked_defaults(kernel);
    for bank in BANKS {
        for off in 0..0x0800u16 {
            let w = rng.next_word();
            st.write_mem(MemAddr { bank, offset: off }, w);
        }
    }
    st
}

/// Run `a` and `b` on identically seeded machines for `samples` samples,
/// comparing every cell of banks 0..=6 after every sample, allowing each
/// cell to differ by at most `max_ulp` mantissa LSBs at identical
/// sign/exponent. For kernels lowered with the fused single-rounded 3-term
/// Mac (`fuse3`, stock's own `mac_p1p2c0y` arithmetic law): the fused form
/// is 1-LSB (truncation-domain) from the double-rounded `.round()`-chain
/// model, and the SILICON cert is the authority on their equivalence
/// (stock runs the fused law; the 2-round baseline measured 0/115).
pub fn assert_bit_exact_ulp(a: &Kernel, b: &Kernel, samples: u32, max_ulp: u32) {
    a.validate().expect("kernel A validates");
    b.validate().expect("kernel B validates");

    let interp = Interpreter::new(NullHooks);
    let mut rng = Lcg(0xC0FFEE20261223);
    let mut sa = seeded_state(a, &mut rng);
    let mut rb = Lcg(0xC0FFEE20261223);
    let mut sb = seeded_state(b, &mut rb);

    let mut inputs = Lcg(0x5EED1234);
    for sample in 0..samples {
        let drive: Vec<DspWord> = (0..INPUT_CELLS.len()).map(|_| inputs.next_word()).collect();
        for (cell, w) in INPUT_CELLS.iter().zip(&drive) {
            sa.write_mem(MemAddr::from_flat(*cell), *w);
            sb.write_mem(MemAddr::from_flat(*cell), *w);
        }

        match (interp.step(a, &mut sa), interp.step(b, &mut sb)) {
            (Ok(_), Ok(_)) => {}
            (ra, rb) => {
                let fa = format!("{:?}", a.blocks);
                let fb = format!("{:?}", b.blocks);
                if fa != fb {
                    panic!(
                        "interp cannot run kernel ({ra:?} / {rb:?}) AND IR streams differ; \
                         differential not established for sample {sample}"
                    );
                }
                return;
            }
        }

        let va = snapshot(&sa);
        let vb = snapshot(&sb);
        for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
            if x == y {
                continue;
            }
            let ulp_ok = x.sign() == y.sign()
                && x.exp() == y.exp()
                && x.mantissa().abs_diff(y.mantissa()) <= max_ulp;
            assert!(
                ulp_ok,
                "sample {sample}: cell bank{}+{:#05x} exceeds {max_ulp}-ulp bound: A {x:?} vs B {y:?}",
                i / 0x800,
                i % 0x800
            );
        }
    }
}

/// Run `a` and `b` on identically seeded machines for `samples` samples,
/// comparing every cell of banks 0..=6 after every sample.
pub fn assert_bit_exact(a: &Kernel, b: &Kernel, samples: u32) {
    a.validate().expect("kernel A validates");
    b.validate().expect("kernel B validates");

    let interp = Interpreter::new(NullHooks);
    // Independent identical seeds: same LCG stream drives both machines.
    let mut rng = Lcg(0xC0FFEE20261223);
    let mut sa = seeded_state(a, &mut rng);
    let mut rb = Lcg(0xC0FFEE20261223);
    let mut sb = seeded_state(b, &mut rb);

    let mut inputs = Lcg(0x5EED1234);
    for sample in 0..samples {
        let drive: Vec<DspWord> = (0..INPUT_CELLS.len()).map(|_| inputs.next_word()).collect();
        for (cell, w) in INPUT_CELLS.iter().zip(&drive) {
            sa.write_mem(MemAddr::from_flat(*cell), *w);
            sb.write_mem(MemAddr::from_flat(*cell), *w);
        }

        match (interp.step(a, &mut sa), interp.step(b, &mut sb)) {
            (Ok(_), Ok(_)) => {}
            (ra, rb) => {
                // Interpreter cannot run this kernel class: demand
                // structurally identical IR streams (strictly stronger).
                let fa = format!("{:?}", a.blocks);
                let fb = format!("{:?}", b.blocks);
                if fa != fb {
                    panic!(
                        "interp cannot run kernel ({ra:?} / {rb:?}) AND IR streams differ; \
                         differential not established for sample {sample}"
                    );
                }
                return;
            }
        }

        let va = snapshot(&sa);
        let vb = snapshot(&sb);
        for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
            assert_eq!(
                x, y,
                "sample {sample}: cell bank{}+{:#05x} diverged: A {x:?} vs B {y:?}",
                i / 0x800,
                i % 0x800
            );
        }
    }
}
