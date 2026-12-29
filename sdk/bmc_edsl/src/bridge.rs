use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use serde::Deserialize;

use crate::ir::{BitOp, FlagGroup, HReg, MemBank, TapWidth};
use crate::numfmt::ImmWidth;

/// Top-level `isa_bridge.toml` (or `.json`) document.
#[derive(Clone, Debug, Deserialize)]
pub struct BridgeSpec {
    pub schema_version: u32,
    /// Optional explicit allowlist of canonical `OpKind`s that are lift-only
    /// (not required to have a `Both` lowering rule for the backend).
    #[serde(default)]
    pub lift_only_ops: Vec<OpKind>,
    pub rules: Vec<VariantRule>,
}

/// Maps one (or a disambiguated subset of) `isa.json` variant(s) to BMC-IR.
#[derive(Clone, Debug, Deserialize)]
pub struct VariantRule {
    /// Family name in `isa.json` (`alu_a`, `alu_b`, `sfu`, `f_words`, `mac`,
    /// `transfer`, `cond`, `hreg`, `jmp`, `empty`, `raw`).
    pub family: String,
    /// Exact mnemonic in `isa.json`.
    pub mnemonic: String,
    /// Optional disambiguator when `(family, mnemonic)` appears more than once
    /// in `isa.json` (e.g. `ldb5` load vs store, `hset` h4..h7).
    #[serde(default)]
    pub selector: VariantSelector,
    /// Controls whether the rule is legal for lifting, backend emission, or both.
    #[serde(default)]
    pub policy: LoweringPolicy,
    /// If true, permits `LiftOnly` on an `inferred`/quarantined variant
    /// (still strictly forbidden for backend emission).
    #[serde(default)]
    pub allow_uncertified_lift: bool,
    /// Candidate-only mnemonic: the encoding stays in the scheduler's
    /// candidate set (load-bearing for class packing), but CP-SAT must never
    /// pick it (silicon semantics diverge from the eDSL model); `emit_asm.py`
    /// enforces the same law at link time as a backstop.
    #[serde(default)]
    pub emit_forbidden: bool,
    pub action: BridgeAction,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
pub struct VariantSelector {
    /// Matches an exact integer literal in the variant's `when` map (e.g. `mode = 218`, `T = 0`).
    #[serde(default)]
    pub when_eq: BTreeMap<String, i64>,
    /// Matches a `when` comparison bound: `"lt8"` or `"ge8"` (e.g. `R = "lt8"` vs `"ge8"`).
    #[serde(default)]
    pub when_cmp: BTreeMap<String, CmpBound>,
    /// Matches `hidden_reg = 4..7` on `hreg` variants.
    #[serde(default)]
    pub hidden_reg: Option<u8>,
    /// Matches a list of integer literals in the variant's `when` map (e.g. `mode in [218, 219]`).
    #[serde(default)]
    pub when_in: BTreeMap<String, Vec<i64>>,
}

#[derive(Copy, Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CmpBound {
    Lt8,
    Ge8,
}

#[derive(Copy, Clone, Debug, Default, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum LoweringPolicy {
    /// Legal for both mechanical lifting and backend code generation.
    #[default]
    Both,
    /// Legal for lifting stock binaries; scheduler/assembler must not emit.
    LiftOnly,
    /// Lifted strictly as `Op::Opaque`; never emitted.
    OpaqueOnly,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BridgeAction {
    Map(OpMapping),
    Nop,
    /// Bundle-level control (`cond`, `jmp`) lowered to `Select`/predicates or CFG terminators.
    BundleControl {
        role: ControlRole,
    },
    Opaque {
        reason: String,
    },
}

#[derive(Copy, Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ControlRole {
    Condition,
    Jump,
    JumpAbs,
    Call,
    Return,
}

#[derive(Clone, Debug, Deserialize)]
pub struct OpMapping {
    pub op: OpKind,
    #[serde(default)]
    pub inputs: Vec<InputBind>,
    #[serde(default)]
    pub outputs: Vec<OutputBind>,
    #[serde(default)]
    pub attrs: OpAttrs,
    /// Locked immediate width when the variant carries an immediate operand or coefficient.
    #[serde(default)]
    pub imm_width: Option<ImmWidth>,
    /// Execution latency in cycles (default 0 = usable next cycle; `ldreg_b*` = 1).
    #[serde(default)]
    pub latency_cycles: u8,
}

/// How an IR input slot is sourced from an ISA variant's fields or implicit state.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "from", rename_all = "snake_case")]
pub enum InputBind {
    /// Register or immediate operand field (`X`, `Y`, `Z`, `C`, `W`, `R`, `value`).
    Field { name: String },
    /// Field read with forced sign negation (e.g. `minn`, `maxn` read `-rX`).
    NegField { name: String },
    /// Field offset (e.g. `D+1` for `divseed`/`newton`, `D+3` for `sqrtsplit`).
    FieldOffset { name: String, offset: u8 },
    /// Read-modify-write read of the destination register `D` (e.g. `add3`, `mad`, `add`, `f6`).
    DestRead { field: String },
    /// Implicit fixed register (reserved for ops with a fixed hardware source register).
    ImplicitReg { reg: u8 },
    /// Direct memory reference `[ref]` from transfer slot.
    RefSlot,
    /// `2^(field + bias)` constant synthesized by transfer unit (`pow2_lo`: -17, `pow2`: -1).
    Pow2Const { field: String, bias: i8 },
    /// Fixed constant integer / float tag.
    UnitFlags,
}

/// How an IR result slot writes back to ISA registers.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(tag = "to", rename_all = "snake_case")]
pub enum OutputBind {
    /// Destination register field (`D` or `R`).
    Field { name: String },
    /// Adjacent register `r(D + offset)` (e.g. `D+1` for `divseed`/`newton`, `D+3` for `sqrtsplit`).
    FieldOffset { name: String, offset: u8 },
    /// Clobbered source register written back (e.g. `rY` in `frexp`, `newton`, `divseed`, `sfu`).
    OperandWrite { name: String },
}

/// Static op attributes attached to a canonical `OpKind`.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq)]
pub struct OpAttrs {
    #[serde(default)]
    pub sub_prod: bool,
    #[serde(default)]
    pub neg_p1: bool,
    #[serde(default)]
    pub half: bool,
    #[serde(default)]
    pub p1_shape: Option<TermShape>,
    #[serde(default)]
    pub has_w: bool,
    #[serde(default)]
    pub w_shape: Option<TermShape>,
    #[serde(default)]
    pub p2_shape: Option<TermShape>,
    /// Law 17 (probe P6, `mc-1r1/tools/probe_l17_latency.py`, DSP5): the MAC
    /// unit computes `rD <- rX*Y + W*C + Z` — the W field is a FACTOR of the
    /// C field, and Z is the plain addend (the ISA string "rX*Y + W + rC*Z"
    /// is refuted: P6 `mac_p1p2 r7, r0, r1, -r2, r1, r2` with .5/.25/.5 gave
    /// +0.5 = 0.125 + (-0.5*0.25) + 0.5, not -0.25; and the stock allpass line
    /// `mac_p1p2 r0, r0, r3, -r1, r3, r1` becomes `(r0-r1)*r3 + r1`).
    /// `w_shape` declares the W-slot term shape per rule: `product` (W*C, the
    /// `mac_p1p2` family, with `p2_shape = "single"`), `single` (the W-as-
    /// addend families: `mac_p1w*`/`mac_p1wc3`, whose emitted words are
    /// cert-validated on outlets 0x2008/0x200A/0x200B).
    #[serde(default)]
    pub w_mul_c: bool,
    #[serde(default)]
    pub bit_op: Option<BitOpDef>,
    #[serde(default)]
    pub bank: Option<u8>,
    #[serde(default)]
    pub hreg: Option<u8>,
    #[serde(default)]
    pub tap_width: Option<TapWidthDef>,
    #[serde(default)]
    pub shift_sign: Option<i8>,   // +1 for shl, -1 for shr/shrn
    #[serde(default)]
    pub shift_bias: Option<i8>,   // 0 for shl/shr, -16 for shrn
    #[serde(default)]
    pub table_stride: Option<u8>, // 16 for ldb5d/ldb5ds
    #[serde(default)]
    pub bank_base: Option<u16>,   // 0x0060 for stb7_60
    #[serde(default)]
    pub post_inc: bool,           // Bank-2 modes 0x8c..0x8f: hN += 1 after transfer
}

#[derive(Copy, Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TermShape {
    None,
    Single,
    Product,
}

#[derive(Copy, Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum BitOpDef {
    And,
    AndN,
    Or,
    OrN,
    Xor,
    Xnor,
}

impl From<BitOpDef> for BitOp {
    fn from(v: BitOpDef) -> Self {
        match v {
            BitOpDef::And => BitOp::And,
            BitOpDef::AndN => BitOp::AndN,
            BitOpDef::Or => BitOp::Or,
            BitOpDef::OrN => BitOp::OrN,
            BitOpDef::Xor => BitOp::Xor,
            BitOpDef::Xnor => BitOp::Xnor,
        }
    }
}

#[derive(Copy, Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum TapWidthDef {
    OneWord,
    ThreeWord,
}

impl From<TapWidthDef> for TapWidth {
    fn from(v: TapWidthDef) -> Self {
        match v {
            TapWidthDef::OneWord => TapWidth::OneWord,
            TapWidthDef::ThreeWord => TapWidth::ThreeWord,
        }
    }
}

/// Discriminant mirror of `ir::Op` (all canonical non-structural IR ops).
#[derive(Copy, Clone, Debug, Deserialize, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[serde(rename_all = "snake_case")]
pub enum OpKind {
    Mov,
    Add,
    Sub,
    Add3,
    AddH,
    Mul,
    Mad,
    Ymacd,
    Newton,
    Newton1,
    Mac,
    Min,
    Max,
    Abs,
    MaxAbs,
    AbsAdd,
    SubAbs,
    ScalePow2,
    Frexp,
    Ldexp,
    Bitwise,
    Bic,
    PhAdd,
    PhSub,
    PhAbs,
    PhClamp,
    PhWrap,
    Frac,
    FloorQ14,
    PhTri,
    PhMod2,
    PhNeg,
    DivSeed,
    RecipSeed,
    SqrtSplit,
    ExpSplit,
    Log2Split,
    AtanhSplit,
    Sign,
    Floor,
    Ceil,
    ReadF5,
    AddHMod512,
    /// `f6 rD, r0`: shadow-bank SAVE (pre-bundle snapshot of register D).
    ShadowSave,
    /// `f6 rD, r1`: shadow-bank POP (restore register D from shadow, clear).
    ShadowPop,
    /// `f6 rD, r2`: shadow-bank PEEK (restore register D from shadow, keep).
    ShadowPeek,
    /// `f6 rD, rY` Y=3..7: measured NO-OP marker form (vol2 §6, corpus: 24..251
    /// words per selector across 47+ segments). 1 B-unit word, no architectural
    /// effect; the result is an unused placeholder so D has an allocation target.
    ShadowNoop,
    /// `f7 rD, rY` (nibble-F marker, corpus x2,261/1,132 segs): measured no-op
    /// section/cond marker (stock co-bundles `f7 r7,r5 | f7 r6,r5 | cond ...`).
    /// 1 B-unit word, no effect, no register traffic.
    MarkerNoop,
    LoadDirect,
    StoreDirect,
    LoadIndexed,
    StoreIndexed,
    LoadRegIndirect,
    StoreRegIndirect,
    SetHReg,
    TapRequest,
    Dsp6EnvWrite,
    Cmp,
    SetFlags,
}

#[derive(Copy, Clone, Debug)]
pub struct OpSig {
    /// Expected number of `InputBind` entries (`None` = computed from `OpAttrs`, e.g. `Mac`).
    pub inputs: Option<usize>,
    pub outputs: usize,
    /// True if the canonical op permits immediate/poked operands (so `mode_is_selector`
    /// on an immediate-bearing variant must be checked).
    pub takes_ref_slot: Option<bool>,
}

impl OpKind {
    pub const ALL: &'static [OpKind] = &[
        Self::Mov, Self::Add, Self::Sub, Self::Add3, Self::AddH, Self::Mul, Self::Mad, Self::Ymacd,
        Self::Newton, Self::Newton1, Self::Mac, Self::Min, Self::Max, Self::Abs,
        Self::MaxAbs, Self::AbsAdd, Self::SubAbs, Self::ScalePow2, Self::Frexp,
        Self::Ldexp, Self::Bitwise, Self::Bic, Self::PhAdd, Self::PhSub, Self::PhAbs,
        Self::PhClamp, Self::PhWrap, Self::Frac, Self::FloorQ14, Self::PhTri, Self::PhMod2, Self::PhNeg,
        Self::DivSeed, Self::RecipSeed, Self::SqrtSplit, Self::ExpSplit, Self::Log2Split,
        Self::AtanhSplit, Self::Sign, Self::Floor, Self::Ceil, Self::ReadF5,
        Self::AddHMod512, Self::ShadowSave, Self::ShadowPop, Self::ShadowPeek, Self::ShadowNoop,
        Self::MarkerNoop,
        Self::LoadDirect, Self::StoreDirect, Self::LoadIndexed,
        Self::StoreIndexed, Self::LoadRegIndirect, Self::StoreRegIndirect, Self::SetHReg,
        Self::TapRequest, Self::Dsp6EnvWrite, Self::Cmp, Self::SetFlags,
    ];

    pub const fn sig(self) -> OpSig {
        match self {
            Self::Mov | Self::Abs | Self::PhAbs | Self::PhClamp | Self::PhWrap
            | Self::Frac | Self::FloorQ14
            | Self::PhTri | Self::PhMod2 | Self::PhNeg | Self::Sign | Self::Floor
            | Self::Ceil | Self::AddHMod512 | Self::LoadRegIndirect | Self::ScalePow2 => {
                OpSig { inputs: Some(1), outputs: 1, takes_ref_slot: None }
            }
            Self::Add | Self::Sub | Self::AddH | Self::Mul | Self::Min | Self::Max
            | Self::MaxAbs | Self::AbsAdd | Self::SubAbs | Self::Ldexp | Self::Bitwise
            | Self::Bic | Self::PhAdd | Self::PhSub => {
                OpSig { inputs: Some(2), outputs: 1, takes_ref_slot: None }
            }
            Self::Add3 | Self::Mad | Self::Ymacd => {
                OpSig { inputs: Some(3), outputs: 1, takes_ref_slot: None }
            }
            Self::Newton | Self::Newton1 => {
                OpSig { inputs: Some(3), outputs: 3, takes_ref_slot: None }
            }
            Self::Mac => OpSig { inputs: None, outputs: 1, takes_ref_slot: None },
            Self::Frexp | Self::ExpSplit | Self::Log2Split => {
                OpSig { inputs: Some(1), outputs: 2, takes_ref_slot: None }
            }
            Self::DivSeed => OpSig { inputs: Some(2), outputs: 3, takes_ref_slot: None },
            Self::RecipSeed | Self::SqrtSplit | Self::AtanhSplit => {
                OpSig { inputs: Some(1), outputs: 3, takes_ref_slot: None }
            }
            Self::ReadF5 => OpSig { inputs: Some(0), outputs: 1, takes_ref_slot: None },
            Self::ShadowSave => OpSig { inputs: Some(1), outputs: 1, takes_ref_slot: None },
            // POP/PEEK take the SAVE token as a `dest_read(D)` operand: the
            // rmw pair pins the restored value to the SAME physical register
            // the SAVE snapshotted (the shadow slot is indexed by that register).
            Self::ShadowPop | Self::ShadowPeek => OpSig { inputs: Some(1), outputs: 1, takes_ref_slot: None },
            Self::ShadowNoop => OpSig { inputs: Some(0), outputs: 1, takes_ref_slot: None },
            Self::MarkerNoop => OpSig { inputs: Some(0), outputs: 1, takes_ref_slot: None },
            Self::LoadDirect => OpSig { inputs: None, outputs: 1, takes_ref_slot: None },
            Self::StoreDirect => OpSig { inputs: None, outputs: 0, takes_ref_slot: None },
            Self::LoadIndexed => OpSig { inputs: None, outputs: 1, takes_ref_slot: None },
            Self::StoreIndexed => OpSig { inputs: None, outputs: 0, takes_ref_slot: None },
            Self::StoreRegIndirect => OpSig { inputs: Some(2), outputs: 0, takes_ref_slot: Some(false) },
            Self::SetHReg | Self::TapRequest | Self::Dsp6EnvWrite => {
                OpSig { inputs: Some(1), outputs: 0, takes_ref_slot: Some(false) }
            }
            Self::Cmp => OpSig { inputs: Some(2), outputs: 0, takes_ref_slot: None },
            Self::SetFlags => OpSig { inputs: Some(1), outputs: 0, takes_ref_slot: Some(false) },
        }
    }

    /// Compute exact expected input count for variable-arity ops (`Mac`, `LoadDirect`, `StoreDirect`).
    pub fn expected_inputs(self, attrs: &OpAttrs, uses_slot: bool) -> usize {
        if let Some(n) = self.sig().inputs {
            return n;
        }
        match self {
            Self::Mac => {
                let term_n = |t: Option<TermShape>| match t {
                    Some(TermShape::Single) => 1,
                    Some(TermShape::Product) => 2,
                    Some(TermShape::None) | None => 0,
                };
                term_n(attrs.p1_shape) + usize::from(attrs.has_w) + term_n(attrs.p2_shape)
            }
            Self::LoadDirect | Self::LoadIndexed => usize::from(uses_slot), // 1 (`RefSlot`) if uses_slot, else 0 (bank+Y/N)
            Self::StoreDirect | Self::StoreIndexed => 1 + usize::from(uses_slot), // val (+ `RefSlot` if uses_slot)
            _ => unreachable!(),
        }
    }
}

/// Helper to convert bridge `u8` bank/hreg attributes cleanly.
pub fn parse_bank(b: u8) -> Option<MemBank> {
    MemBank::from_u8(b)
}

pub fn parse_hreg(h: u8) -> Option<HReg> {
    match h {
        4 => Some(HReg::H4),
        5 => Some(HReg::H5),
        6 => Some(HReg::H6),
        7 => Some(HReg::H7),
        _ => None,
    }
}

pub fn parse_flag_group(g: u8) -> Option<FlagGroup> {
    match g {
        1 => Some(FlagGroup::G1),
        2 => Some(FlagGroup::G2),
        3 => Some(FlagGroup::G3),
        4 => Some(FlagGroup::G4),
        5 => Some(FlagGroup::G5),
        _ => None,
    }
}