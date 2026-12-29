use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::numfmt::{DspWord, ImmWidth};

// =============================================================================
// Core Typed Identifiers
// =============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ValueId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct BlockId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct PokedId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct InstId(pub u32);

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum CoreKind {
    /// Any of DSP 0..6.
    #[default]
    Standard,
    /// Requires DSP 6 / DSPM hardware (`Op::Dsp6EnvWrite`, Bank 7 state).
    Dspm,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SymSlotId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum SlotRole {
    /// Persistent sample-to-sample state in Bank 0 (contiguous if `count > 1`).
    State,
    /// Host-written parameter in Bank 6.
    Param,
    /// Local scratch or I/O buffer in Bank 1.
    Scratch,
    /// Coefficient / lookup table in Bank 5.
    Table,
    /// Inter-core audio bus input (bound to Bank 3 / IOMD or fixed slot at link time).
    BusIn,
    /// Inter-core audio bus output (bound to Bank 3 / IOMD or DAC at link time).
    BusOut,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymSlotDecl {
    pub id: SymSlotId,
    pub name: String,
    pub role: SlotRole,
    /// Number of contiguous words (1 for scalar, 4 for biquad state, N for Bank-0 ring).
    pub count: u16,
    /// If true (and `role == SlotRole::State`), the linker emits a `RingShift` over the slice.
    pub ring_shift: bool,
    /// Optional bank override for bank-port-aware placement (e.g. `Some(MemBank::Bank1)`
    /// for the right lane of a split stereo state pair, unlocking 4R/4W per cycle).
    pub preferred_bank: Option<MemBank>,
}

// =============================================================================
// Architectural Types (Banks, Hidden Regs, Flags, Conditions)
// =============================================================================

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum MemBank {
    Bank0 = 0, // Local delay / state RAM (ring-shifted per sample)
    Bank1 = 1, // External I/O / scratch / parameters (e.g. [2030..2033])
    Bank2 = 2, // Async delay-tap landing buffer (e.g. [4000+h..+2])
    Bank3 = 3,
    Bank4 = 4,
    Bank5 = 5, // Coefficient / lookup tables
    Bank6 = 6, // Parameter RAM (e.g. [c1f4..c1fa])
    Bank7 = 7, // DSP6 / DSPM internal state (e.g. [e060..e06f])
}

impl MemBank {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Bank0),
            1 => Some(Self::Bank1),
            2 => Some(Self::Bank2),
            3 => Some(Self::Bank3),
            4 => Some(Self::Bank4),
            5 => Some(Self::Bank5),
            6 => Some(Self::Bank6),
            7 => Some(Self::Bank7),
            _ => None,
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Direct memory reference split into bank (top 3 bits of 16-bit ref) + offset.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct MemAddr {
    pub bank: MemBank,
    pub offset: u16, // 0..0x2000 (13-bit bank offset)
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MemRef {
    Fixed(MemAddr),
    Sym { id: SymSlotId, elem: u16 },
}

impl MemAddr {
    #[inline]
    pub const fn from_flat(raw: u16) -> Self {
        let bank_idx = (raw >> 13) as u8;
        let bank = match MemBank::from_u8(bank_idx) {
            Some(b) => b,
            None => MemBank::Bank0,
        };
        Self {
            bank,
            offset: raw & 0x1FFF,
        }
    }

    #[inline]
    pub const fn to_flat(self) -> u16 {
        ((self.bank as u16) << 13) | (self.offset & 0x1FFF)
    }
}

/// Hidden index / base registers h4..h7.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum HReg {
    H4 = 4,
    H5 = 5,
    H6 = 6,
    H7 = 7,
}

impl HReg {
    #[inline]
    pub const fn index(self) -> usize {
        (self as usize) - 4
    }
}

/// Hardware condition groups 1..5 written by `setflags` (X = 9..0xD).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum FlagGroup {
    G1 = 1,
    G2 = 2,
    G3 = 3,
    G4 = 4,
    G5 = 5,
}

impl FlagGroup {
    #[inline]
    pub const fn index(self) -> usize {
        (self as usize) - 1
    }
}

/// 5-bit hardware condition code (0..31) evaluated by `cond`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct CondCode(pub u8);

/// Target of an absolute `call` (`0x00aY`) or `jmp_abs` (`0x008Y`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum CallTarget {
    /// Symbolic subroutine name resolved by the multi-section linker / packer.
    Sym(String),
    /// Fixed 16-bit 0-based PRG halfword address (e.g. resident/stock `0x5800`, `0x6000`).
    Abs(u16),
}

/// Register calling convention for a hardware-register-passed subroutine (Pattern 1,
/// matching stock `seg 3` subroutines where inputs/outputs live directly in `r0..r7`
/// and untouched registers remain live across calls with zero memory spills).
#[derive(Clone, Debug, Eq, PartialEq, Hash, serde::Serialize)]
pub struct RegAbi {
    /// Hardware register indices (`0..=7`) holding entry arguments in order.
    pub inputs: Vec<u8>,
    /// Hardware register indices (`0..=7`) holding return values at `ret` in order.
    pub outputs: Vec<u8>,
    /// Optional registers (`0..=7`) the callee is forbidden to overwrite (stock-matching opt-in).
    pub preserve: Vec<u8>,
}

impl RegAbi {
    /// Default compiler-chosen ABI for original segments: inputs in `r0..r(n_in-1)`,
    /// outputs in `r0..r(n_out-1)`, no forced preserve constraints (exact clobber mask is
    /// computed automatically after scheduling the callee and propagated to all callers).
    pub fn auto(n_in: usize, n_out: usize) -> Self {
        assert!(n_in <= 8 && n_out <= 8, "RegAbi supports at most 8 registers");
        Self {
            inputs: (0..n_in as u8).collect(),
            outputs: (0..n_out as u8).collect(),
            preserve: Vec::new(),
        }
    }

    /// Explicit stock-matching ABI pinning exact input, output, and preserved registers.
    pub fn custom(inputs: &[u8], outputs: &[u8], preserve: &[u8]) -> Self {
        for &r in inputs.iter().chain(outputs.iter()).chain(preserve.iter()) {
            assert!(r < 8, "register index r{r} out of range (0..7)");
        }
        Self {
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            preserve: preserve.to_vec(),
        }
    }
}

/// Predication guard derived from a `cond` unit word.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct CondPred {
    pub cc: CondCode,
    pub negate: bool,
}

// =============================================================================
// Operands & Effects
// =============================================================================

/// Input operand to an IR operation.
/// Separating `NegVal` mirrors the ISA's free register-negation bit on Y/W/Z.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Operand {
    Val(ValueId),
    NegVal(ValueId),
    Imm(DspWord, ImmWidth),
    /// Runtime-patched immediate in PRG RAM; never constant-folded.
    Poked(PokedId),
}

impl Operand {
    #[inline]
    pub const fn value_id(self) -> Option<ValueId> {
        match self {
            Self::Val(v) | Self::NegVal(v) => Some(v),
            Self::Imm(_, _) | Self::Poked(_) => None,
        }
    }

    #[inline]
    pub const fn poked_id(self) -> Option<PokedId> {
        match self {
            Self::Poked(p) => Some(p),
            _ => None,
        }
    }
}

/// A single term in the 3-term MAC (`±P1 + W + P2`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum MacTerm {
    /// Unmultiplied term (e.g. `mac_p1p2c0`: `rX + W + Z`).
    Single(Operand),
    /// 29x29 product quantized to 44 fractional bits.
    Product(Operand, Operand),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum BitOp {
    And,  // x & y
    AndN, // ~x & y
    Or,   // x | y
    OrN,  // ~x | y
    Xor,  // x ^ y
    Xnor, // ~(x ^ y)
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum TapWidth {
    /// `tapreq1_h*`: writes 1 word `[s0]` to Bank 2 at `[h]`.
    OneWord,
    /// `tapreq_h*`: writes 3 words `[s0, s1, frac]` to Bank 2 at `[h..h+2]`.
    ThreeWord,
}

/// Architectural state read or written by an instruction.
/// Used by dependency analysis, optimization passes, and the CP-SAT scheduler.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Effect {
    Mem(MemBank),
    HReg(HReg),
    Flags(FlagGroup),
    /// Implicit unit-result flags within a bundle (produced by `Cmp` or any op
    /// whose flags are latched by `SetFlags`).
    UnitFlags,
    /// Delay-line tap unit (reads external/delay ring, writes Bank 2).
    DelayTap,
    /// DSP6 / DSPM write-only hardware envelope/ramp registers (`st_dspm9c`).
    Dsp6Hw,
    /// Conservative barrier for uncertified `Opaque` encodings.
    All,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EffectSet {
    pub reads: Vec<Effect>,
    pub writes: Vec<Effect>,
}

// =============================================================================
// Canonical BMC-IR Operations (~38 ops covering 100% of certified isa.json)
// =============================================================================

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Op {
    // --- Unit A arithmetic ---
    /// `mov`, `f4`, `pow2`, `pow2_lo`: `d <- src`
    Mov(Operand),
    /// `addxy`, `add`, `sub`: `d <- a + b` (use `Operand::NegVal` for subtraction)
    Add(Operand, Operand),
    /// `subxy`: `d <- y - x`
    Sub(Operand, Operand),
    /// `add3`, `add3r`, `sum8`: `d <- a + b + c`
    Add3(Operand, Operand, Operand),
    /// `addh4`, `addh5`: `d <- a + b + hreg`
    AddH { a: Operand, b: Operand, hreg: HReg },
    /// `mul`: `d <- x * y`
    Mul(Operand, Operand),
    /// `mad` (`addend + a*b`), `ymsubd` (`addend - a*b`); see `Ymacd` for `ymacd`
    Mad {
        mul_a: Operand,
        mul_b: Operand,
        addend: Operand,
        sub_prod: bool,
    },
    /// `ymacd rD, rX, rY`: single-destination MAC (corrected law 14,
    /// live-verified 3/3 on DSP5): `rD <- rY + rD * rX`; `rX` and `rY` are
    /// untouched.
    Ymacd {
        x: Operand,
        y: Operand,
        d: Operand,
    },
    /// `newton`: `(rD, r(D+1), rY) <- (d*d1, 2 - d1*y, d1*y)` (3 results)
    Newton { d: ValueId, d1: ValueId, y: ValueId },
    /// `newton1`: mode=1 register-only Newton variant (3 results; see HardwareHooks)
    Newton1 { d: ValueId, d1: ValueId, y: ValueId },

    // --- MAC unit (unifies all ~50 certified mac_* variants) ---
    /// `d <- ((±p1) + w + p2) * (if half { 0.5 } else { 1.0 })`
    /// `w_mul_c` (law 17, probe P6): for rules whose hardware computes
    /// `rD <- rX*Y + W*C + Z` (the `mac_p1p2` W field is a FACTOR of the P2
    /// C-term, not an addend). The scheduler binds `(W, C, Z) = (Ct, Zt, Wt)`
    /// so the hardware result equals the tree above; `lift` sets the flag so
    /// the interpreter evaluates lifted words as `p1 + w*C + Z`.
    Mac {
        p1: Option<MacTerm>,
        neg_p1: bool,
        w: Option<Operand>,
        p2: Option<MacTerm>,
        half: bool,
        w_mul_c: bool,
    },

    // --- Unit B min/max/abs/shifts/bitwise ---
    /// `min`, `minn`: `d <- min(x, y)`
    Min(Operand, Operand),
    /// `max`, `maxn`: `d <- max(x, y)`
    Max(Operand, Operand),
    /// `absx`, `absy`: `d <- |x|`
    Abs(Operand),
    /// `absyi`: `d <- max(|x|, y)`
    MaxAbs(ValueId, Operand),
    /// `absadd`: `d <- |x| + y`
    AbsAdd(ValueId, Operand),
    /// `subabs`: `d <- y - |x|`
    SubAbs { x: ValueId, y: Operand },
    /// `shl`, `shr`, `shrn` (+ `1` twins): `d <- x * 2^shift` (`shift in -31..=15`)
    ScalePow2 { x: ValueId, shift: i8 },
    /// `frexp`: `(mantissa in [0.5, 1), exponent)` (2 results)
    Frexp(ValueId),
    /// `frexp1`: `d <- x * 2^trunc(exp)`
    Ldexp { x: ValueId, exp: ValueId },
    /// `and`, `andn`, `or`, `orn`, `xor`, `xnor` (+ `1`/`i` twins)
    Bitwise { op: BitOp, x: ValueId, y: Operand },
    /// `bic`: sign-copy op (delegated to HardwareHooks): `rD <- +-rY`, `rX` is a
    /// don't-care shadow, single destination (isa.json `alu_b` `b11_8=14`, probes P2/P5).
    Bic { x: ValueId, y: Operand },

    // --- Unit B phase shaping (`e_family = 3`) ---
    PhAdd(ValueId, ValueId),
    PhSub(ValueId, ValueId),
    PhAbs(ValueId),
    PhClamp(ValueId),
    PhWrap(ValueId),
    /// `f4 rD, rY` (`Y < 8`): `rY - floor(rY)` in `[0, 1)`.
    Frac(ValueId),
    /// `f4 rD, -rY` (`Y >= 8`): `floor(rY * 16384) / 16384` (Q14 index floor).
    FloorQ14(ValueId),
    PhTri(ValueId),
    PhMod2(ValueId),
    PhNeg(ValueId),

    // --- Unit B SFU (`f_family = 0`) & F-words (`f_family = 1`) ---
    /// `divseed`, `divseedr`: `(num*sign(den)*2^-e, R[m], m)` (3 results)
    DivSeed { num: ValueId, den: ValueId },
    /// `recipseed`: `(sign*2^-e, R[m], m)` (3 results)
    RecipSeed(ValueId),
    /// `sqrtsplit`: `(m in [1,4), ~1/sqrt(m), sign*2^-k)` (3 results)
    SqrtSplit(ValueId),
    /// `expsplit`: `(e^floor(x), frac(x))` (2 results)
    ExpSplit(ValueId),
    /// `log2split`: `(exponent, mantissa in [0.75, 1.5))` (2 results)
    Log2Split(ValueId),
    /// `atanhsplit`: `((x-1)/2^k, (x+1)/2^k, ~1/m)` (3 results)
    AtanhSplit(ValueId),
    /// `sign`: `d <- ±1`
    Sign(ValueId),
    /// `floor`: `d <- floor(x)`
    Floor(ValueId),
    /// `ceil`: `d <- ceil(x)`
    Ceil(ValueId),
    /// `f5`: read delay-ring position / f5 special (`Y` selector)
    ReadF5 { y: u8 },
    /// `f6`: `d <- (d + hreg) mod 512`
    AddHMod512 { d: ValueId, hreg: HReg },
    /// `f6 rD, r0` PUSH: push pre-bundle `r[d]` onto `r[d]`'s per-register
    /// LIFO stack; `r[d]` unchanged. Result is a token (identity copy of `v`)
    /// ordering later `ShadowPop`/`ShadowPeek`. `base` is vestigial (law 30
    /// 2026-12-25: the f6 stack has NO base register — P1a/P1h invariance to
    /// r7 and h4..h7); producers pass `None`.
    ShadowSave { v: ValueId, base: Option<ValueId> },
    /// `f6 rD, r1` POP: pop top of `r[d]`'s stack into `r[d]` (0-gap visible
    /// to stores/ALU in the next bundle). Result = saved value.
    ShadowPop { tok: ValueId, base: Option<ValueId> },
    /// `f6 rD, r2` SWAP/XCHG (measured 2026-12-25, PK legs): exchange `r[d]`
    /// with the top of `r[d]`'s stack; NOT a non-destructive PEEK.
    ShadowPeek { tok: ValueId },
    /// `f6 rD, rY` Y=3..7: inert on `rD` and `rD`'s stack under probe
    /// (vol2 §6; corpus pairs `3/4` and `6/7` 1:1). 1 B-unit word. NOT
    /// "complete NOPs" (side effects outside rD/stack untested): do not
    /// emit, preserve verbatim when lifting. Result is an unused
    /// placeholder so the D field has an allocation target.
    ShadowNoop { y: u8 },
    /// `f7 rD, rY` measured no-op marker (corpus x2,261/1,132 segs; stock
    /// co-bundles with `cond`). 1 B-unit word, no effect; result is an
    /// unused placeholder for the D field.
    MarkerNoop { y: u8 },

    // --- Memory, Hidden Regs, Delay Taps, DSP6 HW ---
    /// `ld`, `ldb5d`: direct bank[offset] load
    LoadDirect(MemRef),
    /// `st`, `ldb5ds`, `stb7_60`: direct store
    StoreDirect { addr: MemRef, val: Operand },
    /// `ldf`, `ldidx*`, `ldb1idx*`, `ldb2_8a`, `ldb4idx*`, `ldb5*`, `ldb6idx*`:
    /// `bank[floor(h*16384)+off]`; if `post_inc`, `h += 1` (word slot) afterwards.
    /// Compact forms support `offset < 16`; `ldf` (mode `0xff`) supports 10-bit `offset < 1024`.
    LoadIndexed {
        bank: MemBank,
        hreg: HReg,
        offset: u16,
        post_inc: bool,
    },
    /// `stf`, `stidx*`, `stb1idx*`, `stb2_8a`, `stb2_8c`, `stb4idx*`, `stb5*`, `stb6idx*`:
    /// `bank[floor(h*16384)+off]`; if `post_inc`, `h += 1` (word slot) afterwards.
    /// Compact forms support `offset < 16`; `stf` (mode `0xff`) supports 10-bit `offset < 1024`.
    StoreIndexed {
        bank: MemBank,
        hreg: HReg,
        offset: u16,
        val: Operand,
        post_inc: bool,
    },
    /// `ldreg_b0/1/4/5/6`: `bank[floor(rY*16384)]` (1-cycle silicon latency)
    LoadRegIndirect { bank: MemBank, addr: ValueId },
    /// `streg_b0/1/4/5/6`
    StoreRegIndirect {
        bank: MemBank,
        addr: ValueId,
        val: Operand,
    },
    /// `hset h4..h7, val`
    SetHReg { hreg: HReg, val: Operand },
    /// `tapreq*` / `tapreq1*`: async delay-tap read into Bank 2 `[hreg..]`
    TapRequest {
        addr: ValueId,
        dest_hreg: HReg,
        width: TapWidth,
        aux: u8,
    },
    /// `st_dspm9c`: DSP6 4-ch x 4-reg envelope/ramp write (inert on DSP4)
    Dsp6EnvWrite {
        channel: u8,
        reg: u8,
        val: Operand,
    },

    // --- Flags & SSA Predication ---
    /// `cmp`: compute flags of `a + b`, no register write
    Cmp(ValueId, Operand),
    /// `setflags`: latch condition group 1..5 from a value's post-wrap flags
    /// (or from the preceding `Cmp` when `src` is `None`).
    SetFlags {
        group: FlagGroup,
        src: Option<ValueId>,
    },
    /// Lowered from `cond` unit-skip masks on register-writing ops:
    /// if `cond` holds, yields `on_true`, else `on_false`.
    Select {
        cond: CondPred,
        on_true: Operand,
        on_false: Operand,
    },
    /// Bundle-level `cond` unit word (slot-skip mask): `cond <cc>, <skip_true>, <skip_false>`
    /// with 1-based in-bundle unit indices. Tier 2b-B (DSP5 2026-12-22): stock `sec1`
    /// clears the delay window 2 words/bundle with the CCTT class-0x3b0 bundle
    /// `cond 8,3,0 | cond 7,2,1 | stb2_8c r7,0 | stb2_8c r7,0` (`7605 1030 0e21 f8c0 f8c0`);
    /// bare dual-store bundles ALIAS to ONE word (AUDIO_AND_DSP.md §6), so the pair
    /// conds co-schedule with the store pair. Flag groups 7/8 are never written
    /// (gate-audited), so the stores always execute.
    Cond {
        cond: CondPred,
        skip_true: u8,
        skip_false: u8,
    },

    // --- Subroutines & Absolute Control Flow ---
    /// Subroutine call (`0x00aY <target>`), optionally predicated by `Inst::pred`.
    /// When `args`/`ret_regs` are non-empty, passes/receives values directly in `r0..r7`
    /// (`arg_regs[k]`, `ret_regs[k]`) and uses callee clobber tracking (`clobbers`) to keep
    /// caller values live in untouched registers with zero memory spills.
    Call {
        target: CallTarget,
        args: Vec<ValueId>,
        arg_regs: Vec<u8>,
        ret_regs: Vec<u8>,
        /// Optional explicit clobber set (used for extern register-passed subs; for defined
        /// subs, `link_program.py` computes the exact clobber mask after scheduling the callee).
        clobbers: Option<Vec<u8>>,
    },
    /// Fused single-bundle two-way call (`3b06 00a0 00a2 <cond> <on_false> <on_true>`).
    /// When `cond` is true, calls `on_true`; when false, calls `on_false`.
    CallIfElse {
        cond: CondPred,
        on_true: CallTarget,
        on_false: CallTarget,
        args: Vec<ValueId>,
        arg_regs: Vec<u8>,
        ret_regs: Vec<u8>,
        clobbers: Option<Vec<u8>>,
    },
    /// Tail call / absolute jump without link (`0x008Y <target>`), optionally predicated.
    TailCall {
        target: CallTarget,
    },
    /// Subroutine return (`0x00f8`), optionally predicated (`return_if(cond)`).
    /// When `values` is non-empty, pins each return value to `ret_regs[k]` before returning.
    Ret {
        values: Vec<ValueId>,
        ret_regs: Vec<u8>,
    },

    // --- Structural / Uncertified ---
    /// `f7` section marker / `noop`
    Nop,
    /// Preserves any `inferred`, `quarantine`, or `raw` encoding verbatim
    /// with explicit dataflow and conservative effect edges.
    Opaque {
        tag: String,
        raw_words: Vec<u16>,
        inputs: Vec<Operand>,
        num_outputs: u8,
    },
}

impl Op {
    /// Exact number of SSA `ValueId` results produced by this op.
    pub fn num_results(&self) -> usize {
        match self {
            Self::StoreDirect { .. }
            | Self::StoreIndexed { .. }
            | Self::StoreRegIndirect { .. }
            | Self::SetHReg { .. }
            | Self::TapRequest { .. }
            | Self::Dsp6EnvWrite { .. }
            | Self::Cmp(_, _)
            | Self::SetFlags { .. }
            | Self::Cond { .. }
            | Self::TailCall { .. }
            | Self::Ret { .. }
            | Self::Nop => 0,

            Self::Call { ret_regs, .. } | Self::CallIfElse { ret_regs, .. } => ret_regs.len(),

            Self::Frexp(_) | Self::ExpSplit(_) | Self::Log2Split(_) => 2,

            Self::Newton { .. }
            | Self::Newton1 { .. }
            | Self::DivSeed { .. }
            | Self::RecipSeed(_)
            | Self::SqrtSplit(_)
            | Self::AtanhSplit(_) => 3,

            Self::Opaque { num_outputs, .. } => *num_outputs as usize,

            _ => 1,
        }
    }

    /// Iterate over every `Operand` / `ValueId` read by this op.
    pub fn visit_inputs(&self, mut f: impl FnMut(Operand)) {
        let mut val = |v: ValueId| f(Operand::Val(v));
        match self {
            Self::Mov(a) | Self::Abs(a) => f(*a),
            Self::Add(a, b) | Self::Sub(a, b) | Self::Mul(a, b) | Self::Min(a, b) | Self::Max(a, b) => {
                f(*a);
                f(*b);
            }
            Self::Add3(a, b, c) => {
                f(*a);
                f(*b);
                f(*c);
            }
            Self::AddH { a, b, .. } => {
                f(*a);
                f(*b);
            }
            Self::Mad { mul_a, mul_b, addend, .. } => {
                f(*mul_a);
                f(*mul_b);
                f(*addend);
            }
            Self::Ymacd { x, y, d } => {
                f(*x);
                f(*y);
                f(*d);
            }
            Self::Newton { d, d1, y } | Self::Newton1 { d, d1, y } => {
                val(*d);
                val(*d1);
                val(*y);
            }
            Self::Mac { p1, w, p2, .. } => {
                if let Some(t) = p1 {
                    match t {
                        MacTerm::Single(a) => f(*a),
                        MacTerm::Product(a, b) => {
                            f(*a);
                            f(*b);
                        }
                    }
                }
                if let Some(w) = w {
                    f(*w);
                }
                if let Some(t) = p2 {
                    match t {
                        MacTerm::Single(a) => f(*a),
                        MacTerm::Product(a, b) => {
                            f(*a);
                            f(*b);
                        }
                    }
                }
            }
            Self::MaxAbs(x, y)
            | Self::AbsAdd(x, y)
            | Self::SubAbs { x, y }
            | Self::Bitwise { x, y, .. }
            | Self::Bic { x, y }
            | Self::Cmp(x, y) => {
                val(*x);
                f(*y);
            }
            Self::ScalePow2 { x, .. }
            | Self::Frexp(x)
            | Self::PhAbs(x)
            | Self::PhClamp(x)
            | Self::PhWrap(x)
            | Self::Frac(x)
            | Self::FloorQ14(x)
            | Self::PhTri(x)
            | Self::PhMod2(x)
            | Self::PhNeg(x)
            | Self::RecipSeed(x)
            | Self::SqrtSplit(x)
            | Self::ExpSplit(x)
            | Self::Log2Split(x)
            | Self::AtanhSplit(x)
            | Self::Sign(x)
            | Self::Floor(x)
            | Self::Ceil(x)
            | Self::AddHMod512 { d: x, .. }
            | Self::ShadowPeek { tok: x, .. }
            | Self::LoadRegIndirect { addr: x, .. }
            | Self::TapRequest { addr: x, .. } => val(*x),
            Self::ShadowSave { v: x, base } | Self::ShadowPop { tok: x, base } => {
                val(*x);
                // Law 30: the pinned r7 base value is a read of the pair window.
                if let Some(b) = base {
                    val(*b);
                }
            }
            Self::Ldexp { x, exp } => {
                val(*x);
                val(*exp);
            }
            Self::PhAdd(a, b) | Self::PhSub(a, b) => {
                val(*a);
                val(*b);
            }
            Self::DivSeed { num, den } => {
                val(*num);
                val(*den);
            }
            Self::StoreDirect { val: v, .. }
            | Self::StoreIndexed { val: v, .. }
            | Self::SetHReg { val: v, .. }
            | Self::Dsp6EnvWrite { val: v, .. } => f(*v),
            Self::StoreRegIndirect { addr, val: v, .. } => {
                val(*addr);
                f(*v);
            }
            Self::SetFlags { src: Some(v), .. } => val(*v),
            Self::Select { on_true, on_false, .. } => {
                f(*on_true);
                f(*on_false);
            }
            Self::Opaque { inputs, .. } => {
                for op in inputs {
                    f(*op);
                }
            }
            Self::Call { args, .. } | Self::CallIfElse { args, .. } => {
                for &a in args {
                    val(a);
                }
            }
            Self::Ret { values, .. } => {
                for &v in values {
                    val(v);
                }
            }
            Self::ReadF5 { .. }
            | Self::ShadowNoop { .. }
            | Self::MarkerNoop { .. }
            | Self::LoadDirect(_)
            | Self::LoadIndexed { .. }
            | Self::SetFlags { src: None, .. }
            | Self::Cond { .. }
            | Self::TailCall { .. }
            | Self::Nop => {}
        }
    }

    /// Architectural state dependencies for scheduling and aliasing analysis.
    pub fn effects(&self) -> EffectSet {
        let mut set = EffectSet::default();
        match self {
            Self::AddH { hreg, .. } | Self::AddHMod512 { hreg, .. } => {
                set.reads.push(Effect::HReg(*hreg));
            }
            Self::LoadDirect(MemRef::Fixed(addr)) => set.reads.push(Effect::Mem(addr.bank)),
            Self::LoadDirect(MemRef::Sym { .. }) => set.reads.push(Effect::Mem(MemBank::Bank0)),
            Self::StoreDirect { addr: MemRef::Fixed(addr), .. } => set.writes.push(Effect::Mem(addr.bank)),
            Self::StoreDirect { addr: MemRef::Sym { .. }, .. } => set.writes.push(Effect::Mem(MemBank::Bank0)),
            Self::LoadIndexed { bank, hreg, post_inc, .. } => {
                set.reads.push(Effect::HReg(*hreg));
                if *post_inc {
                    set.writes.push(Effect::HReg(*hreg));
                }
                set.reads.push(Effect::Mem(*bank));
            }
            Self::StoreIndexed { bank, hreg, post_inc, .. } => {
                set.reads.push(Effect::HReg(*hreg));
                if *post_inc {
                    set.writes.push(Effect::HReg(*hreg));
                }
                set.writes.push(Effect::Mem(*bank));
            }
            Self::LoadRegIndirect { bank, .. } => set.reads.push(Effect::Mem(*bank)),
            Self::StoreRegIndirect { bank, .. } => set.writes.push(Effect::Mem(*bank)),
            Self::SetHReg { hreg, .. } => set.writes.push(Effect::HReg(*hreg)),
            Self::TapRequest { dest_hreg, .. } => {
                set.reads.push(Effect::HReg(*dest_hreg));
                set.reads.push(Effect::DelayTap);
                set.writes.push(Effect::Mem(MemBank::Bank2));
            }
            Self::Dsp6EnvWrite { .. } => set.writes.push(Effect::Dsp6Hw),
            Self::Cmp(_, _) => set.writes.push(Effect::UnitFlags),
            Self::SetFlags { group, src } => {
                if src.is_none() {
                    set.reads.push(Effect::UnitFlags);
                }
                set.writes.push(Effect::Flags(*group));
            }
            Self::Select { .. } | Self::Cond { .. } => {
                // Condition codes index into the 5 hardware flag groups.
                for g in [FlagGroup::G1, FlagGroup::G2, FlagGroup::G3, FlagGroup::G4, FlagGroup::G5] {
                    set.reads.push(Effect::Flags(g));
                }
            }
            Self::ReadF5 { .. } => set.reads.push(Effect::DelayTap),
            Self::Call { .. } | Self::CallIfElse { .. } | Self::TailCall { .. } | Self::Ret { .. }
            | Self::Opaque { .. } => {
                set.reads.push(Effect::All);
                set.writes.push(Effect::All);
            }
            _ => {}
        }
        set
    }
}

// =============================================================================
// Instructions, Basic Blocks, and Kernel Container
// =============================================================================

/// Optional link back to the original stock binary for CP-SAT warm-starting
/// and differential diagnostics.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SourceOrigin {
    pub bundle_index: u32,
    pub word_offset: u32,
    pub unit_slot: u8,
}

/// `SourceOrigin::unit_slot` sentinel marking a stereo-pair co-locate link:
/// `bundle_index` = pair id, `word_offset` = channel (0 = L, 1 = R). The
/// eDSL lowering tags the two insts implementing one `StereoSig` op (or one
/// stereo view load/store); `sched_export` turns each tagged pair into a
/// hard `exact_delta == 0` edge (same bundle) subject to its co-issue class
/// gate. Kernels built from stock reconstructions carry real bundle
/// origins; the sentinel slot keeps the two uses disjoint.
pub const STEREO_COLOCATE_TAG: u8 = 0x5C;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Inst {
    pub id: InstId,
    pub results: Vec<ValueId>,
    /// Optional predication guard (used for conditional effectful ops).
    pub pred: Option<CondPred>,
    pub op: Op,
    pub origin: Option<SourceOrigin>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JumpTarget {
    pub block: BlockId,
    pub args: Vec<ValueId>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Terminator {
    Jump(JumpTarget),
    Branch {
        cond: CondPred,
        if_true: JumpTarget,
        if_false: JumpTarget,
    },
    Return,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Block {
    pub id: BlockId,
    /// SSA block parameters (replaces phi nodes).
    pub params: Vec<ValueId>,
    pub insts: Vec<Inst>,
    pub term: Terminator,
}

/// Declaration of a runtime-patched immediate in PRG RAM.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PokedDecl {
    pub id: PokedId,
    pub name: String,
    pub width: ImmWidth,
    pub default: DspWord,
    /// Original PRG RAM word offset in stock ROM (for diffing / relocation).
    pub stock_word_offset: Option<u32>,
}

/// Sample-clock Bank-0 ring shift: at the end of each sample tick,
/// `mem[addrs[k]] <- mem[addrs[k - 1]]` from tail to head.
/// Example from seg0845: `[0086, 0087, 0088]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RingShift {
    pub bank: MemBank,
    pub addrs: Vec<u16>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub entry: BlockId,
    pub required_core: CoreKind,
    pub sym_slots: Vec<SymSlotDecl>,
    pub blocks: Vec<Block>,
    pub poked_imms: Vec<PokedDecl>,
    pub ring_shifts: Vec<RingShift>,
    pub num_values: u32,
    /// Optional register calling convention for register-passed subroutines.
    pub reg_abi: Option<RegAbi>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VerifyError {
    MissingEntry(BlockId),
    BlockIdMismatch { index: usize, id: BlockId },
    DuplicateValueDef(ValueId),
    ValueOutOfRange(ValueId),
    UndefinedValueUse { block: BlockId, inst: Option<InstId>, val: ValueId },
    ResultArityMismatch { inst: InstId, expected: usize, got: usize },
    InvalidPokedId { inst: InstId, poked: PokedId },
    InvalidBranchTarget { from: BlockId, to: BlockId },
    BlockArgArityMismatch { from: BlockId, to: BlockId, expected: usize, got: usize },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl Kernel {
    /// Validate SSA invariants, arities, poked IDs, and CFG targets.
    pub fn validate(&self) -> Result<(), VerifyError> {
        let entry_idx = self.entry.0 as usize;
        if entry_idx >= self.blocks.len() {
            return Err(VerifyError::MissingEntry(self.entry));
        }

        let mut defined = alloc::vec![false; self.num_values as usize];
        let mut mark_def = |v: ValueId| -> Result<(), VerifyError> {
            let idx = v.0 as usize;
            if idx >= defined.len() {
                return Err(VerifyError::ValueOutOfRange(v));
            }
            if defined[idx] {
                return Err(VerifyError::DuplicateValueDef(v));
            }
            defined[idx] = true;
            Ok(())
        };

        // Pass 1: verify block IDs, result arities, poked IDs, and unique defs.
        for (i, blk) in self.blocks.iter().enumerate() {
            if blk.id.0 as usize != i {
                return Err(VerifyError::BlockIdMismatch { index: i, id: blk.id });
            }
            for &p in &blk.params {
                mark_def(p)?;
            }
            for inst in &blk.insts {
                let expected = inst.op.num_results();
                if inst.results.len() != expected {
                    return Err(VerifyError::ResultArityMismatch {
                        inst: inst.id,
                        expected,
                        got: inst.results.len(),
                    });
                }
                let mut bad_poke = None;
                inst.op.visit_inputs(|op| {
                    if let Some(pid) = op.poked_id() {
                        if (pid.0 as usize) >= self.poked_imms.len() {
                            bad_poke = Some(pid);
                        }
                    }
                });
                if let Some(poked) = bad_poke {
                    return Err(VerifyError::InvalidPokedId { inst: inst.id, poked });
                }
                for &r in &inst.results {
                    mark_def(r)?;
                }
            }
        }

        // Pass 2: verify every value used is defined and every jump target matches arity.
        for blk in &self.blocks {
            for inst in &blk.insts {
                let mut bad_val = None;
                inst.op.visit_inputs(|op| {
                    if let Some(v) = op.value_id() {
                        let idx = v.0 as usize;
                        if idx >= defined.len() || !defined[idx] {
                            bad_val = Some(v);
                        }
                    }
                });
                if let Some(val) = bad_val {
                    return Err(VerifyError::UndefinedValueUse {
                        block: blk.id,
                        inst: Some(inst.id),
                        val,
                    });
                }
            }

            let check_target = |t: &JumpTarget| -> Result<(), VerifyError> {
                let tidx = t.block.0 as usize;
                let Some(target) = self.blocks.get(tidx) else {
                    return Err(VerifyError::InvalidBranchTarget {
                        from: blk.id,
                        to: t.block,
                    });
                };
                if t.args.len() != target.params.len() {
                    return Err(VerifyError::BlockArgArityMismatch {
                        from: blk.id,
                        to: t.block,
                        expected: target.params.len(),
                        got: t.args.len(),
                    });
                }
                for &v in &t.args {
                    let idx = v.0 as usize;
                    if idx >= defined.len() || !defined[idx] {
                        return Err(VerifyError::UndefinedValueUse {
                            block: blk.id,
                            inst: None,
                            val: v,
                        });
                    }
                }
                Ok(())
            };

            match &blk.term {
                Terminator::Jump(t) => check_target(t)?,
                Terminator::Branch { if_true, if_false, .. } => {
                    check_target(if_true)?;
                    check_target(if_false)?;
                }
                Terminator::Return => {}
            }
        }

        Ok(())
    }
}