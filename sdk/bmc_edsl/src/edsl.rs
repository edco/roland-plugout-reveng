use std::cell::RefCell;
use std::ops::{Add, Mul, Neg, Sub};

use crate::ir::{
    BitOp, Block, BlockId, CallTarget, CondCode, CondPred, CoreKind, FlagGroup, HReg, Inst,
    InstId, JumpTarget, Kernel, MacTerm, MemAddr, MemBank, MemRef, Op, Operand, PokedDecl,
    PokedId, RegAbi, RingShift, SlotRole, SymSlotDecl, SymSlotId, TapWidth, Terminator, ValueId,
};
use crate::numfmt::{DspWord, ImmWidth};

// Silicon-verified Group 1 hardware condition codes (`4*g + k`, g = 1 -> cc 4..7;
// live-verified on DSP5 2026-12-21 with `setflags 1, 1`):
//   cc 4 = !Z (x != y),  !cc 4 = Z      (x == y)
//   cc 5 = !N (x >= y),  !cc 5 = N      (x <  y)
//   cc 6 = !V (no ovf),  !cc 6 = V      (overflow)
//   cc 7 = N|Z (x <= y), !cc 7 = !(N|Z) (x >  y)
pub const CC_G1_NE: CondCode = CondCode(4);
pub const CC_G1_GE: CondCode = CondCode(5);
pub const CC_G1_NV: CondCode = CondCode(6);
pub const CC_G1_LE: CondCode = CondCode(7);
// Legacy aliases kept for source compatibility with callers naming the condition code directly.
pub const CC_G1_EQ: CondCode = CC_G1_NE;
pub const CC_G1_LT: CondCode = CC_G1_GE;
pub const CC_G1_GT: CondCode = CC_G1_LE;

thread_local! {
    static CTX: RefCell<Option<BuilderState>> = const { RefCell::new(None) };
}

pub(crate) fn with_ctx<R>(f: impl FnOnce(&mut BuilderState) -> R) -> R {
    CTX.with(|cell| {
        let mut guard = cell.borrow_mut();
        f(guard.as_mut().expect("bmc_edsl ops must run inside `build_kernel`"))
    })
}

struct CtxGuard;
impl Drop for CtxGuard {
    fn drop(&mut self) {
        CTX.with(|cell| *cell.borrow_mut() = None);
    }
}

/// Build, canonically lower, and validate a BMC-IR `Kernel`.
pub fn build_kernel(name: &str, f: impl FnOnce(&mut KernelBuilder)) -> Kernel {
    let state = BuilderState::new(name);
    CTX.with(|cell| {
        assert!(cell.borrow().is_none(), "nested `build_kernel` calls are not supported");
        *cell.borrow_mut() = Some(state);
    });
    let _guard = CtxGuard;
    let mut kb = KernelBuilder;
    f(&mut kb);
    let state = CTX.with(|cell| cell.borrow_mut().take().unwrap());
    Lowerer::new(state).lower()
}

/// Build a register-passed subroutine `Kernel` whose entry block parameters are bound to `abi.inputs`.
pub fn build_reg_sub_kernel(
    name: &str,
    abi: RegAbi,
    f: impl FnOnce(&mut KernelBuilder, &[Sig]),
) -> Kernel {
    let mut state = BuilderState::new(name);
    let mut param_sigs = Vec::with_capacity(abi.inputs.len());
    for _ in &abi.inputs {
        param_sigs.push(state.add_block_param(BlockId(0)));
    }
    state.reg_abi = Some(abi);
    CTX.with(|cell| {
        assert!(cell.borrow().is_none(), "nested `build_kernel` calls are not supported");
        *cell.borrow_mut() = Some(state);
    });
    let _guard = CtxGuard;
    let mut kb = KernelBuilder;
    f(&mut kb, &param_sigs);
    let state = CTX.with(|cell| cell.borrow_mut().take().unwrap());
    Lowerer::new(state).lower()
}

// =============================================================================
// Standard DSP Combinators (Plain Rust Functions Over `Sig` / `Slot` / `Poked`)
// =============================================================================

/// Runtime-poked Direct-Form-I biquad coefficients (`b0, b1, b2`, `a1, a2`).
#[derive(Copy, Clone, Debug)]
pub struct BiquadCoeffs {
    pub b: [Poked; 3],
    pub a: [Poked; 2],
}

/// Direct-Form-I biquad state (`[x1, x2, y1, y2]`) stored in 4 slots.
#[derive(Copy, Clone, Debug)]
pub struct BiquadState {
    pub x1: Slot,
    pub x2: Slot,
    pub y1: Slot,
    pub y2: Slot,
}

impl BiquadState {
    /// Bind a biquad state to 4 fixed flat addresses `[x1, x2, y1, y2]`.
    pub fn at(k: &mut KernelBuilder, addrs: [u16; 4]) -> Self {
        Self {
            x1: k.slot(addrs[0]),
            x2: k.slot(addrs[1]),
            y1: k.slot(addrs[2]),
            y2: k.slot(addrs[3]),
        }
    }

    /// Allocate 4 symbolic Bank-0 state slots for a clean-slate biquad.
    pub fn alloc(k: &mut KernelBuilder, prefix: &str) -> Self {
        let s = k.state_array::<4>(prefix);
        Self { x1: s[0], x2: s[1], y1: s[2], y2: s[3] }
    }

    /// Direct-Form-I step: `y = b0*x + b1*x1 + b2*x2 + a1*y1 + a2*y2`.
    pub fn step_df1(&self, x: Sig, c: &BiquadCoeffs) -> Sig {
        let x1 = self.x1.get();
        let x2 = self.x2.get();
        let y1 = self.y1.get();
        let y2 = self.y2.get();
        let y = x * c.b[0] + x1 * c.b[1] + x2 * c.b[2] + y1 * c.a[0] + y2 * c.a[1];
        self.x2.set(x1);
        self.x1.set(x);
        self.y2.set(y1);
        self.y1.set(y);
        y
    }
}

pub mod prelude {
    pub use super::{
        BiquadCoeffs, BiquadState, Cond, IntoSig, KernelBuilder, MacArg, Poked, RegSub, RegSub1,
        RegSub2, Ring, Sig, Slot, Sub1, Sub2, SubRef, build_kernel, imm16, imm24, imm32, mac,
        mac_half, select, word,
    };
    pub use crate::ir::{CallTarget, CondCode, FlagGroup, HReg, Kernel, MemBank, RegAbi};
    pub use crate::numfmt::{DspWord, ImmWidth};
    pub use crate::program::{Program, SubPlacement};
    pub use crate::stereo::{
        Cells, CellsView, FoldCells, IndexedView, ParamsCells, ParamsView, RelocCellsView,
        RelocParamsView, RelocStereoView, StereoCells, StereoIndexedView, StereoSig, StereoView,
    };
}

// =============================================================================
// Public Handle Types & Helpers
// =============================================================================

/// Symbolic DSP signal handle. Intentionally does NOT implement `PartialEq`/`Eq`
/// so `a == b` fails at compile time instead of comparing arena IDs at host time.
#[must_use = "DSP signal expression is unused; wire it to a store, output, or downstream op"]
#[derive(Copy, Clone, Debug)]
pub struct Sig(u32);

impl Sig {
    /// Pre-seeded node 0 (`0.0`) and node 1 (`1.0`) in every `BuilderState`.
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    /// Expression-arena node id (stereo pair bookkeeping).
    pub(crate) fn node(self) -> u32 {
        self.0
    }
}

#[must_use = "runtime-poked immediate handle is unused"]
#[derive(Copy, Clone, Debug)]
pub struct Poked(PokedId);

#[must_use = "memory slot handle is unused"]
#[derive(Copy, Clone, Debug)]
pub struct Slot(MemRef);

#[must_use = "Bank-0 ring buffer handle is unused"]
#[derive(Copy, Clone, Debug)]
pub struct Ring<const N: usize> {
    refs: [MemRef; N],
}

/// Hardware condition predicate. Intentionally does NOT implement `PartialEq`/`Eq`.
#[must_use = "condition predicate is unused; pass to `select`, `set_if`, or `branch`"]
#[derive(Copy, Clone, Debug)]
pub struct Cond(CondPred);

impl Cond {
    /// Reference a raw 5-bit hardware condition flag (e.g. `CondCode(4)` for G1 bit 0).
    pub fn from_cc(cc: CondCode) -> Self {
        Self(CondPred { cc, negate: false })
    }

    pub fn not(self) -> Self {
        Self(CondPred { cc: self.0.cc, negate: !self.0.negate })
    }
}

/// Handle to a void subroutine (either defined in a `Program` or external fixed PRG address).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct SubRef(pub(crate) CallTarget);

impl SubRef {
    /// Reference a symbolic subroutine defined in the same `Program`.
    pub fn sym(name: &str) -> Self {
        Self(CallTarget::Sym(name.into()))
    }

    /// Reference a fixed 16-bit absolute PRG halfword address (stock-matching / resident hook).
    pub fn extern_at(prg_hw: u16) -> Self {
        Self(CallTarget::Abs(prg_hw))
    }

    pub fn target(&self) -> &CallTarget {
        &self.0
    }
}

/// Handle to a 1-argument -> 1-return subroutine with compiler-allocated transfer slots.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Sub1 {
    target: CallTarget,
    arg0: MemRef,
    ret0: MemRef,
}

impl Sub1 {
    pub(crate) fn new(target: CallTarget, arg0: MemRef, ret0: MemRef) -> Self {
        Self { target, arg0, ret0 }
    }
}

/// Handle to a 2-argument -> 1-return subroutine with compiler-allocated transfer slots.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Sub2 {
    target: CallTarget,
    arg0: MemRef,
    arg1: MemRef,
    ret0: MemRef,
}

impl Sub2 {
    pub(crate) fn new(target: CallTarget, arg0: MemRef, arg1: MemRef, ret0: MemRef) -> Self {
        Self { target, arg0, arg1, ret0 }
    }
}

/// Handle to a register-passed subroutine (`r0..r7` inputs/outputs + exact callee clobber tracking).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct RegSub {
    pub(crate) target: CallTarget,
    pub(crate) abi: RegAbi,
    pub(crate) clobbers: Option<Vec<u8>>,
}

impl RegSub {
    pub(crate) fn new(target: CallTarget, abi: RegAbi, clobbers: Option<Vec<u8>>) -> Self {
        Self { target, abi, clobbers }
    }

    pub fn abi(&self) -> &RegAbi {
        &self.abi
    }
}

/// Handle to a 1-arg -> 1-ret register-passed subroutine (default `r0 -> r0`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct RegSub1(RegSub);

impl RegSub1 {
    pub(crate) fn from_reg_sub(s: RegSub) -> Self { Self(s) }
    pub fn as_reg_sub(&self) -> &RegSub { &self.0 }
}

/// Handle to a 2-arg -> 1-ret register-passed subroutine (default `r0, r1 -> r0`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct RegSub2(RegSub);

impl RegSub2 {
    pub(crate) fn from_reg_sub(s: RegSub) -> Self { Self(s) }
    pub fn as_reg_sub(&self) -> &RegSub { &self.0 }
}

/// Term argument for explicit `mac` / `mac_half` escape hatches.
#[derive(Copy, Clone, Debug)]
pub enum MacArg {
    None,
    Single(Sig),
    Prod(Sig, Sig),
}

pub trait IntoSig {
    fn into_sig(self) -> Sig;
}

impl IntoSig for Sig {
    fn into_sig(self) -> Sig { self }
}
impl IntoSig for f64 {
    fn into_sig(self) -> Sig { imm32(self) }
}
impl IntoSig for DspWord {
    fn into_sig(self) -> Sig { with_ctx(|c| c.expr(Expr::Imm(self, ImmWidth::Imm32))) }
}
impl IntoSig for Poked {
    fn into_sig(self) -> Sig { with_ctx(|c| c.expr(Expr::Poked(self.0))) }
}

pub fn imm16(v: f64) -> Sig {
    with_ctx(|c| c.expr(Expr::Imm(DspWord::from_f64_nearest(v), ImmWidth::Imm16)))
}
pub fn imm24(v: f64) -> Sig {
    with_ctx(|c| c.expr(Expr::Imm(DspWord::from_f64_nearest(v), ImmWidth::Imm24)))
}
pub fn imm32(v: f64) -> Sig {
    with_ctx(|c| c.expr(Expr::Imm(DspWord::from_f64_nearest(v), ImmWidth::Imm32)))
}
/// Exact 32-bit raw ROM word literal (preserves non-canonical encodings).
pub fn word(raw: u32) -> Sig {
    with_ctx(|c| c.expr(Expr::Imm(DspWord::from_raw(raw), ImmWidth::Imm32)))
}

pub fn select(cond: Cond, on_true: impl IntoSig, on_false: impl IntoSig) -> Sig {
    let (t, f) = (on_true.into_sig(), on_false.into_sig());
    with_ctx(|c| c.expr(Expr::Select(cond.0, t, f)))
}

/// Explicit MAC escape hatch (`(±p1 + w + p2)`).
pub fn mac(p1: MacArg, neg_p1: bool, w: Option<Sig>, p2: MacArg) -> Sig {
    with_ctx(|c| c.expr(Expr::Mac { p1, neg_p1, w, p2, half: false }))
}

/// Explicit halved MAC escape hatch (`D >= 8` `/2` product bus).
pub fn mac_half(p1: MacArg, neg_p1: bool, w: Option<Sig>, p2: MacArg) -> Sig {
    with_ctx(|c| c.expr(Expr::Mac { p1, neg_p1, w, p2, half: true }))
}

impl Slot {
    pub(crate) fn from_ref(r: MemRef) -> Self {
        Self(r)
    }

    pub fn mem_ref(self) -> MemRef { self.0 }

    pub fn get(self) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::LoadDirect(self.0)))
    }

    pub fn set(self, v: impl IntoSig) {
        let s = v.into_sig();
        with_ctx(|c| {
            c.note_store_target(self.0);
            c.stmt_void(None, StmtOp::StoreDirect(self.0, s));
        });
    }

    /// Hardware-predicated store (lowers to `cond` unit-skip mask).
    pub fn set_if(self, cond: Cond, v: impl IntoSig) {
        let s = v.into_sig();
        with_ctx(|c| {
            c.note_store_target(self.0);
            c.stmt_void(Some(cond.0), StmtOp::StoreDirect(self.0, s));
        });
    }
}

impl<const N: usize> Ring<N> {
    pub fn tap(self, idx: usize) -> Sig {
        let target = self.refs[idx];
        with_ctx(|c| c.stmt_val(StmtOp::LoadDirect(target)))
    }

    pub fn push(self, v: impl IntoSig) {
        let target = self.refs[0];
        let s = v.into_sig();
        with_ctx(|c| c.stmt_void(None, StmtOp::StoreDirect(target, s)));
    }

    /// Hardware-predicated write to the ring head.
    pub fn push_if(self, cond: Cond, v: impl IntoSig) {
        let target = self.refs[0];
        let s = v.into_sig();
        with_ctx(|c| c.stmt_void(Some(cond.0), StmtOp::StoreDirect(target, s)));
    }
}

// =============================================================================
// `Sig` Methods & Operator Overloads
// =============================================================================

impl Sig {
    /// Fusion barrier: forces writeback rounding before downstream ops.
    pub fn round(self) -> Sig { with_ctx(|c| c.expr(Expr::Barrier(self))) }

    pub fn abs(self) -> Sig { with_ctx(|c| c.expr(Expr::Abs(self))) }
    pub fn min(self, y: impl IntoSig) -> Sig { let y = y.into_sig(); with_ctx(|c| c.expr(Expr::Min(self, y))) }
    pub fn max(self, y: impl IntoSig) -> Sig { let y = y.into_sig(); with_ctx(|c| c.expr(Expr::Max(self, y))) }
    pub fn clamp(self, lo: impl IntoSig, hi: impl IntoSig) -> Sig { self.max(lo).min(hi) }
    pub fn shl(self, n: i8) -> Sig { with_ctx(|c| c.expr(Expr::ScalePow2(self, n))) }
    pub fn shr(self, n: i8) -> Sig { with_ctx(|c| c.expr(Expr::ScalePow2(self, -n))) }
    pub fn ldexp(self, exp: Sig) -> Sig { with_ctx(|c| c.expr(Expr::Ldexp(self, exp))) }

    pub fn bit_and(self, y: impl IntoSig) -> Sig { self.bitwise(BitOp::And, y) }
    pub fn bit_andn(self, y: impl IntoSig) -> Sig { self.bitwise(BitOp::AndN, y) }
    pub fn bit_or(self, y: impl IntoSig) -> Sig { self.bitwise(BitOp::Or, y) }
    pub fn bit_orn(self, y: impl IntoSig) -> Sig { self.bitwise(BitOp::OrN, y) }
    pub fn bit_xor(self, y: impl IntoSig) -> Sig { self.bitwise(BitOp::Xor, y) }
    pub fn bit_xnor(self, y: impl IntoSig) -> Sig { self.bitwise(BitOp::Xnor, y) }
    pub fn bic(self, y: impl IntoSig) -> Sig { let y = y.into_sig(); with_ctx(|c| c.expr(Expr::Bic(self, y))) }
    fn bitwise(self, op: BitOp, y: impl IntoSig) -> Sig {
        let y = y.into_sig();
        with_ctx(|c| c.expr(Expr::Bitwise(op, self, y)))
    }

    pub fn clamp_unit(self) -> Sig { with_ctx(|c| c.expr(Expr::PhClamp(self))) }
    pub fn wrap(self) -> Sig { with_ctx(|c| c.expr(Expr::PhWrap(self))) }
    /// `f4 rD, rY` (`Y < 8`): fractional part `x - floor(x)` in `[0, 1)`.
    pub fn frac(self) -> Sig { with_ctx(|c| c.expr(Expr::Frac(self))) }
    /// `f4 rD, -rY` (`Y >= 8`): Q14 index floor `floor(x * 16384) / 16384`.
    pub fn floor_q14(self) -> Sig { with_ctx(|c| c.expr(Expr::FloorQ14(self))) }
    pub fn tri(self) -> Sig { with_ctx(|c| c.expr(Expr::PhTri(self))) }
    pub fn mod2(self) -> Sig { with_ctx(|c| c.expr(Expr::PhMod2(self))) }

    pub fn floor(self) -> Sig { with_ctx(|c| c.expr(Expr::Floor(self))) }
    pub fn ceil(self) -> Sig { with_ctx(|c| c.expr(Expr::Ceil(self))) }
    pub fn sign(self) -> Sig { with_ctx(|c| c.expr(Expr::Sign(self))) }

    pub fn frexp(self) -> (Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::Frexp(self), 2));
        (o[0], o[1])
    }
    pub fn div_seed(self, den: Sig) -> (Sig, Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::DivSeed(self, den), 3));
        (o[0], o[1], o[2])
    }
    pub fn newton(d: Sig, d1: Sig, y: Sig) -> (Sig, Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::Newton(d, d1, y), 3));
        (o[0], o[1], o[2])
    }
    /// Hardware 4-op division (`divseed` + 3x `newton`).
    pub fn div(self, den: Sig) -> Sig {
        let (mut d, mut d1, mut y) = self.div_seed(den);
        for _ in 0..3 {
            (d, d1, y) = Sig::newton(d, d1, y);
        }
        d
    }
    pub fn recip_seed(self) -> (Sig, Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::RecipSeed(self), 3));
        (o[0], o[1], o[2])
    }
    /// Hardware 4-op reciprocal (`recipseed` + 3x `newton`, ~1e-8 error).
    /// Domain: `|x| >= 2^-9` (`recipseed` outputs 0 when `2^-e >= 512`).
    pub fn recip(self) -> Sig {
        let (mut d, mut d1, mut y) = self.recip_seed();
        for _ in 0..3 {
            (d, d1, y) = Sig::newton(d, d1, y);
        }
        d
    }
    pub fn sqrt_split(self) -> (Sig, Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::SqrtSplit(self), 3));
        (o[0], o[1], o[2])
    }
    /// Hardware square root (`sqrtsplit` + 2 Newton steps, ~2e-7 error, `x > 0`).
    pub fn sqrt(self) -> Sig {
        let (m, mut q, t) = self.sqrt_split();
        for _ in 0..2 {
            let w = (m * q * q).round();
            q = (q * 1.5 - 0.5 * w * q).round();
        }
        m * q * t
    }
    /// Hardware reciprocal square root (`sqrtsplit` + 2 Newton steps, ~2e-7 error, `x > 0`).
    pub fn rsqrt(self) -> Sig {
        let (m, mut q, t) = self.sqrt_split();
        for _ in 0..2 {
            let w = (m * q * q).round();
            q = (q * 1.5 - 0.5 * w * q).round();
        }
        q * t.recip()
    }
    pub fn exp_split(self) -> (Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::ExpSplit(self), 2));
        (o[0], o[1])
    }
    /// Hardware exponential `e^x` (`expsplit` + degree-6 Horner in `frac(x)`,
    /// `floor(x) in [-19, 6]`, ~6e-8 relative error near 0).
    pub fn exp(self) -> Sig {
        const EXP_POLY: [f64; 7] = [
            1.000_000_056_59,
            0.999_996_450_303,
            0.500_051_973_938,
            0.166_360_755_989,
            0.042_538_763_698_7,
            0.007_065_733_560_93,
            0.002_267_939_998_27,
        ];
        let (e_int, frac) = self.exp_split();
        let mut p = imm24(EXP_POLY[6]);
        for &c in EXP_POLY[..6].iter().rev() {
            p = p * frac + c;
        }
        p * e_int
    }
    /// Hardware base-2 exponential `2^x = e^(x * ln 2)`.
    pub fn exp2(self) -> Sig {
        (self * core::f64::consts::LN_2).exp()
    }
    pub fn log2_split(self) -> (Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::Log2Split(self), 2));
        (o[0], o[1])
    }
    /// Hardware base-2 logarithm `log2(x)` (`log2split` + degree-6 Horner in `m - 1`,
    /// ~5e-6 octaves, `x > 0`).
    pub fn log2(self) -> Sig {
        const LOG2_POLY: [f64; 7] = [
            -8.931_374_607e-7,
            1.442_674_845,
            -0.721_116_160_4,
            0.481_979_363_3,
            -0.370_486_320_2,
            0.287_649_965_7,
            -0.139_501_986_4,
        ];
        let (e, m) = self.log2_split();
        let u = m - 1.0;
        let mut p = imm24(LOG2_POLY[6]);
        for &c in LOG2_POLY[..6].iter().rev() {
            p = p * u + c;
        }
        p + e
    }
    /// Hardware natural logarithm `ln(x) = log2(x) * ln 2` (`x > 0`).
    pub fn ln(self) -> Sig {
        self.log2() * core::f64::consts::LN_2
    }
    /// Hardware `atanhsplit`: returns `((x-1)/2^k, (x+1)/2^k, ~1/m)` (used for `ln(x) = 2*atanh((x-1)/(x+1))`).
    pub fn atanh_split(self) -> (Sig, Sig, Sig) {
        let o = with_ctx(|c| c.stmt_multi(StmtOp::AtanhSplit(self), 3));
        (o[0], o[1], o[2])
    }
    /// Hardware hyperbolic tangent via `(e^(2x) - 1) / (e^(2x) + 1)`, clamped to
    /// `[-3.0, 3.0]` so `2x in [-6, 6]` stays inside `expsplit`'s ROM range.
    pub fn tanh(self) -> Sig {
        let e2x = (self.clamp(-3.0, 3.0) * 2.0).exp();
        (e2x - 1.0).div(e2x + 1.0)
    }

    pub fn cmp_in(self, y: impl IntoSig, group: FlagGroup, cc: CondCode) -> Cond {
        let neg_y = -y.into_sig();
        with_ctx(|c| {
            c.reserved_flag_groups |= 1u8 << group.index();
            c.stmt_void(None, StmtOp::Cmp(self, neg_y));
            c.stmt_void(None, StmtOp::SetFlags(group));
        });
        Cond(CondPred { cc, negate: false })
    }
    fn cmp_auto(self, y: impl IntoSig, cc_off: u8) -> Cond {
        let neg_y = -y.into_sig();
        let cc = with_ctx(|c| {
            let group = c.alloc_flag_group();
            c.stmt_void(None, StmtOp::Cmp(self, neg_y));
            c.stmt_void(None, StmtOp::SetFlags(group));
            CondCode(4 * (group.index() as u8 + 1) + cc_off)
        });
        Cond(CondPred { cc, negate: false })
    }
    pub fn gt(self, y: impl IntoSig) -> Cond { self.cmp_auto(y, 3).not() }
    pub fn ge(self, y: impl IntoSig) -> Cond { self.cmp_auto(y, 1) }
    pub fn lt(self, y: impl IntoSig) -> Cond { self.cmp_auto(y, 1).not() }
    pub fn le(self, y: impl IntoSig) -> Cond { self.cmp_auto(y, 3) }
    pub fn eq(self, y: impl IntoSig) -> Cond { self.cmp_auto(y, 0).not() }
    pub fn ne(self, y: impl IntoSig) -> Cond { self.cmp_auto(y, 0) }
}

impl<R: IntoSig> Add<R> for Sig {
    type Output = Sig;
    fn add(self, rhs: R) -> Sig { let r = rhs.into_sig(); with_ctx(|c| c.expr(Expr::Add(self, r))) }
}
impl<R: IntoSig> Sub<R> for Sig {
    type Output = Sig;
    fn sub(self, rhs: R) -> Sig { let r = rhs.into_sig(); with_ctx(|c| c.expr(Expr::Sub(self, r))) }
}
impl<R: IntoSig> Mul<R> for Sig {
    type Output = Sig;
    fn mul(self, rhs: R) -> Sig { let r = rhs.into_sig(); with_ctx(|c| c.expr(Expr::Mul(self, r))) }
}
impl Neg for Sig {
    type Output = Sig;
    fn neg(self) -> Sig { with_ctx(|c| c.expr(Expr::Neg(self))) }
}
impl Neg for Poked {
    type Output = Sig;
    fn neg(self) -> Sig { -self.into_sig() }
}

macro_rules! impl_lhs_ops {
    ($($t:ty),*) => {$(
        impl Add<Sig> for $t { type Output = Sig; fn add(self, r: Sig) -> Sig { self.into_sig() + r } }
        impl Sub<Sig> for $t { type Output = Sig; fn sub(self, r: Sig) -> Sig { self.into_sig() - r } }
        impl Mul<Sig> for $t { type Output = Sig; fn mul(self, r: Sig) -> Sig { self.into_sig() * r } }
    )*};
}
impl_lhs_ops!(f64, DspWord, Poked);

// =============================================================================
// KernelBuilder (Fixed & Symbolic Storage, Hardware Peripherals, CFG Branches)
// =============================================================================

pub struct KernelBuilder;

impl KernelBuilder {
    /// Eagerly materialize `v` at the current statement position in the IR.
    ///
    /// `Sig` expressions are lowered lazily at the point of their first sink
    /// (`Slot::set`, `store_*`, `branch`, etc.). Inside register-accumulating
    /// loops (e.g. `for i in 0..16 { o.set(i, v); acc = (acc + v * c).round(); }`),
    /// calling `acc = k.eval((acc + v * c).round())` emits each accumulation
    /// immediately while `v` is live instead of deferring the entire chain to
    /// the post-loop store (which would otherwise hold all loop intermediates
    /// live and trigger Belady spills). Emits zero extra IR instructions.
    pub fn eval(&mut self, v: impl IntoSig) -> Sig {
        let s = v.into_sig();
        with_ctx(|c| c.stmt_val(StmtOp::Eval(s)))
    }

    /// Eagerly materialize both lanes of a [`crate::stereo::StereoSig`] at the
    /// current statement position (see [`Self::eval`]).
    pub fn eval_stereo(&mut self, s: crate::stereo::StereoSig) -> crate::stereo::StereoSig {
        crate::stereo::StereoSig::new(self.eval(s.l()), self.eval(s.r()))
    }

    // --- Fixed addresses (for lifted stock segments & fixed hardware endpoints) ---

    pub fn slot(&mut self, flat_addr: u16) -> Slot {
        Slot(MemRef::Fixed(MemAddr::from_flat(flat_addr)))
    }

    /// Slot of folded element `i` of a [`crate::stereo::FoldCells`] table
    /// (`base + i % len`): the fold lives on the layout descriptor, the load
    /// stays at the call site (placement-neutral).
    pub fn slot_folded(&mut self, table: crate::stereo::FoldCells, i: u16) -> Slot {
        self.slot(table.addr(i))
    }

    // --- Stereo / slot-array views (`stereo` module; pure sugar) ---

    /// Mono cell run: `v[i]` loads, `v.set(i, s)` stores.
    pub fn cells(&mut self, len: u16, base: u16) -> crate::stereo::CellsView {
        crate::stereo::CellsView { desc: crate::stereo::Cells::at(base, len) }
    }
    /// Stereo cell pair run, stock `stride = len` convention (R = L + len).
    pub fn stereo(&mut self, len: u16, base: u16) -> crate::stereo::StereoView {
        crate::stereo::StereoView { desc: crate::stereo::StereoCells::at(base, len) }
    }
    /// Stereo cell pair run with explicit inter-channel stride.
    pub fn stereo_s(&mut self, len: u16, base: u16, stride: u16) -> crate::stereo::StereoView {
        crate::stereo::StereoView {
            desc: crate::stereo::StereoCells::with_stride(base, len, stride),
        }
    }
    /// Coefficient-table view: `v[i]` == `slot(base + i % len)`. All `len`
    /// loads are pre-emitted at construction (legal because params are
    /// write-never, enforced by `check_params_write_never`), which is what
    /// lets `Index` hand out `&Sig` references.
    pub fn params(&mut self, len: u16, base: u16) -> crate::stereo::ParamsView {
        self.view_params(crate::stereo::ParamsCells::at(base, len))
    }
    /// Emitter view for a layout-table [`Cells`](crate::stereo::Cells) descriptor.
    pub fn view(&mut self, desc: crate::stereo::Cells) -> crate::stereo::CellsView {
        crate::stereo::CellsView { desc }
    }
    pub fn view_stereo(&mut self, desc: crate::stereo::StereoCells) -> crate::stereo::StereoView {
        crate::stereo::StereoView { desc }
    }
    pub fn view_params(&mut self, desc: crate::stereo::ParamsCells) -> crate::stereo::ParamsView {
        with_ctx(|c| c.params_tables.push((desc.base, desc.len)));
        let loads = (0..desc.len)
            .map(|i| self.slot(desc.base + i).get())
            .collect();
        crate::stereo::ParamsView { desc, loads }
    }

    pub fn bank0_ring<const N: usize>(&mut self, addrs: [u16; N]) -> Ring<N> {
        with_ctx(|c| {
            c.ring_shifts.push(RingShift { bank: MemBank::Bank0, addrs: addrs.to_vec() });
        });
        Ring { refs: addrs.map(|off| MemRef::Fixed(MemAddr { bank: MemBank::Bank0, offset: off })) }
    }

    // --- Relocatable symbolic declarations (resolved by `DspSystem::link`) ---

    pub fn state(&mut self, name: &str) -> Slot {
        self.sym_slice::<1>(name, SlotRole::State, false, None)[0]
    }

    pub fn state_array<const N: usize>(&mut self, name: &str) -> [Slot; N] {
        self.sym_slice(name, SlotRole::State, false, None)
    }

    /// Declare a persistent stereo state pair split across Bank 0 (L) and Bank 1 (R),
    /// giving 4R/4W per cycle instead of saturating Bank 0's 2R/2W port cap.
    pub fn state_stereo_split(&mut self, name: &str) -> [Slot; 2] {
        let l = self.sym_slice::<1>(&format!("{name}_l"), SlotRole::State, false, Some(MemBank::Bank0))[0];
        let r = self.sym_slice::<1>(&format!("{name}_r"), SlotRole::State, false, Some(MemBank::Bank1))[0];
        [l, r]
    }

    /// Declare `N` contiguous persistent state slots placed in Bank 1 (e.g. right lane
    /// of a split stereo state array).
    pub fn state_array_bank1<const N: usize>(&mut self, name: &str) -> [Slot; N] {
        self.sym_slice(name, SlotRole::State, false, Some(MemBank::Bank1))
    }

    pub fn state_ring<const N: usize>(&mut self, name: &str) -> Ring<N> {
        let slots = self.sym_slice::<N>(name, SlotRole::State, true, None);
        Ring { refs: slots.map(Slot::mem_ref) }
    }

    pub fn param(&mut self, name: &str) -> Slot {
        self.sym_slice::<1>(name, SlotRole::Param, false, None)[0]
    }

    pub fn scratch(&mut self, name: &str) -> Slot {
        self.sym_slice::<1>(name, SlotRole::Scratch, false, None)[0]
    }

    pub fn table<const N: usize>(&mut self, name: &str) -> [Slot; N] {
        self.sym_slice(name, SlotRole::Table, false, None)
    }

    pub fn bus_in<const N: usize>(&mut self, name: &str) -> [Slot; N] {
        self.sym_slice(name, SlotRole::BusIn, false, None)
    }

    pub fn bus_out<const N: usize>(&mut self, name: &str) -> [Slot; N] {
        self.sym_slice(name, SlotRole::BusOut, false, None)
    }

    /// Shorthand for a single-channel `BusIn` slot (`k.bus_in::<1>(name)[0]`).
    pub fn io_in(&mut self, name: &str) -> Slot {
        self.bus_in::<1>(name)[0]
    }

    /// Shorthand for a single-channel `BusOut` slot write (`k.bus_out::<1>(name)[0].set(val)`).
    pub fn io_out(&mut self, name: &str, val: impl IntoSig) {
        let slot = self.bus_out::<1>(name)[0];
        slot.set(val);
    }

    fn sym_slice<const N: usize>(
        &mut self,
        name: &str,
        role: SlotRole,
        ring_shift: bool,
        preferred_bank: Option<MemBank>,
    ) -> [Slot; N] {
        assert!(N > 0 && N <= u16::MAX as usize);
        let id = with_ctx(|c| {
            let id = SymSlotId(c.sym_slots.len() as u32);
            c.sym_slots.push(SymSlotDecl {
                id,
                name: name.into(),
                role,
                count: N as u16,
                ring_shift,
                preferred_bank,
            });
            id
        });
        core::array::from_fn(|i| Slot(MemRef::Sym { id, elem: i as u16 }))
    }

    // --- Runtime-poked immediates ---

    pub fn poked16(&mut self, name: &str, default: f64) -> Poked { self.poked(name, ImmWidth::Imm16, default, None) }
    pub fn poked24(&mut self, name: &str, default: f64) -> Poked { self.poked(name, ImmWidth::Imm24, default, None) }
    pub fn poked32(&mut self, name: &str, default: f64) -> Poked { self.poked(name, ImmWidth::Imm32, default, None) }
    pub fn poked(&mut self, name: &str, width: ImmWidth, default: f64, stock_word_offset: Option<u32>) -> Poked {
        with_ctx(|c| {
            let id = PokedId(c.poked_imms.len() as u32);
            c.poked_imms.push(PokedDecl {
                id,
                name: name.into(),
                width,
                default: width.truncate(DspWord::from_f64_nearest(default)),
                stock_word_offset,
            });
            Poked(id)
        })
    }

    // --- Hardware peripherals & escape hatches ---

    pub fn set_hreg(&mut self, hreg: HReg, val: impl IntoSig) {        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(None, StmtOp::SetHReg(hreg, s)));
    }

    pub fn load_indexed(&mut self, bank: MemBank, hreg: HReg, offset: u8) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::LoadIndexed(bank, hreg, offset as u16, false)))
    }

    pub fn load_indexed_post_inc(&mut self, bank: MemBank, hreg: HReg, offset: u8) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::LoadIndexed(bank, hreg, offset as u16, true)))
    }

    /// 10-bit offset (`0..1024`) h4..h7-indexed load (`ldf`, mode `0xff`, Law 27).
    pub fn load_indexed10(&mut self, bank: MemBank, hreg: HReg, offset: u16) -> Sig {
        debug_assert!(offset < 1024, "10-bit indexed offset out of range: {offset}");
        with_ctx(|c| c.stmt_val(StmtOp::LoadIndexed(bank, hreg, offset, false)))
    }

    /// 10-bit offset (`0..1024`) h4..h7-indexed load with post-increment (`ldf`, bit 12).
    pub fn load_indexed_post_inc10(&mut self, bank: MemBank, hreg: HReg, offset: u16) -> Sig {
        debug_assert!(offset < 1024, "10-bit indexed offset out of range: {offset}");
        with_ctx(|c| c.stmt_val(StmtOp::LoadIndexed(bank, hreg, offset, true)))
    }

    pub fn store_indexed(&mut self, bank: MemBank, hreg: HReg, offset: u8, val: impl IntoSig) {
        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(None, StmtOp::StoreIndexed(bank, hreg, offset as u16, s, false)));
    }

    pub fn store_indexed_post_inc(&mut self, bank: MemBank, hreg: HReg, offset: u8, val: impl IntoSig) {
        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(None, StmtOp::StoreIndexed(bank, hreg, offset as u16, s, true)));
    }

    /// 10-bit offset (`0..1024`) h4..h7-indexed store (`stf`, mode `0xff`, Law 27).
    pub fn store_indexed10(&mut self, bank: MemBank, hreg: HReg, offset: u16, val: impl IntoSig) {
        debug_assert!(offset < 1024, "10-bit indexed offset out of range: {offset}");
        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(None, StmtOp::StoreIndexed(bank, hreg, offset, s, false)));
    }

    /// 10-bit offset (`0..1024`) h4..h7-indexed store with post-increment (`stf`, bit 12).
    pub fn store_indexed_post_inc10(&mut self, bank: MemBank, hreg: HReg, offset: u16, val: impl IntoSig) {
        debug_assert!(offset < 1024, "10-bit indexed offset out of range: {offset}");
        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(None, StmtOp::StoreIndexed(bank, hreg, offset, s, true)));
    }

    pub fn store_indexed_if(&mut self, cond: Cond, bank: MemBank, hreg: HReg, offset: u8, val: impl IntoSig) {
        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(Some(cond.0), StmtOp::StoreIndexed(bank, hreg, offset as u16, s, false)));
    }

    pub fn store_indexed_post_inc_if(&mut self, cond: Cond, bank: MemBank, hreg: HReg, offset: u8, val: impl IntoSig) {
        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(Some(cond.0), StmtOp::StoreIndexed(bank, hreg, offset as u16, s, true)));
    }

    /// 2-words-per-bundle indexed store pair (Tier 2b-B, DSP5 2026-12-22): two post-inc
    /// stores + the stock `sec1` CCTT pair conds (`cond 8,3,0 | cond 7,2,1`, class 0x3b0,
    /// silicon-proven `7605 1030 0e21 f8c0 f8c0` writes 2 consecutive words, h4 net += 2;
    /// bare dual stores ALIAS to one word — `AUDIO_AND_DSP.md` §6). The pair conds gate
    /// flag groups 7/8, which kernels never write (gate audit), so both stores execute.
    /// The scheduler pins all four unit words into one bundle (exact-delta-0 edges).
    pub fn store_indexed_pair(&mut self, bank: MemBank, hreg: HReg, offset: u8, val: impl IntoSig) {
        let s = val.into_sig();
        with_ctx(|c| {
            c.stmt_void(None, StmtOp::StoreIndexed(bank, hreg, offset as u16, s, true));
            c.stmt_void(None, StmtOp::StoreIndexed(bank, hreg, offset as u16, s, true));
            let p8 = CondPred { cc: CondCode(8), negate: false };
            let p7 = CondPred { cc: CondCode(7), negate: false };
            c.stmt_void(Some(p8), StmtOp::Cond(p8, 3, 0));
            c.stmt_void(Some(p7), StmtOp::Cond(p7, 2, 1));
        });
    }

    /// Clear `count` consecutive indexed cells at `bank[hreg + 0..count]` using
    /// compact 4-bit stores (`< 16`) or 10-bit `stf` (`< 1024`).
    pub fn clear_run(&mut self, bank: MemBank, hreg: HReg, count: u16, val: impl IntoSig) {
        let v = val.into_sig();
        for i in 0..count {
            if i < 16 {
                self.store_indexed(bank, hreg, i as u8, v);
            } else {
                self.store_indexed10(bank, hreg, i, v);
            }
        }
    }

    pub fn load_reg_indirect(&mut self, bank: MemBank, addr: Sig) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::LoadRegIndirect(bank, addr)))
    }

    pub fn store_reg_indirect(&mut self, bank: MemBank, addr: Sig, val: impl IntoSig) {
        let s = val.into_sig();
        with_ctx(|c| c.stmt_void(None, StmtOp::StoreRegIndirect(bank, addr, s)));
    }

    /// Hardware `f5` read (live-verified DSP2: `f5 rD, -r1` returns `h5`).
    pub fn read_f5(&mut self, y: u8) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::ReadF5(y)))
    }

    /// Hardware `f6` add-hidden-reg (live-verified DSP2: `f6 rD, -r7` computes `rD + h7`).
    pub fn add_h_mod512(&mut self, val: Sig, hreg: HReg) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::AddHMod512(val, hreg)))
    }

    /// `f6 rD, r0` shadow-bank SAVE: hardware stores the PRE-BUNDLE value of the
    /// register carrying `val` into that register's shadow slot; `r[d]` is left
    /// unchanged (the co-bundled arithmetic on the same register sees the pre-op
    /// value). Measured 2026-12-21 (live DSP5, vol2 §6); program-level live
    /// 2026-12-24 (k42_cert A/B, ISA-PROMOTION-TICKETS T2).
    /// Returns a token Sig that MUST be passed to `shadow_pop`/`shadow_peek`
    /// (it carries the SSA dependency that orders the hardware POP after the
    /// hardware SAVE; its value is the identity of `val`).
    pub fn shadow_save(&mut self, val: Sig) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::ShadowSave(val)))
    }

    /// `f6 rD, r1` shadow-bank POP: restores the shadow slot of the register
    /// carrying `saved` (the `shadow_save` handle value) and CLEARS the slot.
    /// 1 word, unit B — hardware register save/restore at add cost.
    pub fn shadow_pop(&mut self, saved: Sig) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::ShadowPop(saved)))
    }

    /// `f6 rD, r2` shadow-bank SWAP/XCHG: exchanges `rD` with the top of `rD`'s
    /// depth-3 LIFO stack (destructive SWAP, NOT non-destructive peek; Law 25/30).
    pub fn shadow_peek(&mut self, saved: Sig) -> Sig {
        with_ctx(|c| c.stmt_val(StmtOp::ShadowPeek(saved)))
    }

    /// `f6 rD, rY` (Y=3..7) shadow-bank NO-OP marker: measured no architectural
    /// effect (vol2 §6), 1 B-unit word. Stock uses these forms (corpus census:
    /// Y=4 ×82/42 segs, Y=5 ×251/21 segs, Y=6 ×74/41 segs, Y=7 ×93/41 segs);
    /// emission parity requires a producer, so this builder exposes them.
    /// The result is an unused placeholder value (identity of 0).
    pub fn shadow_noop(&mut self, y: u8) -> Sig {
        assert!((3..=7).contains(&y), "shadow_noop Y must be 3..7");
        with_ctx(|c| c.stmt_val(StmtOp::ShadowNoop(y)))
    }

    /// `f7 rD, rY` no-op section marker (measured no effect; corpus x2,261
    /// words across 1,132 segments, stock co-bundles `f7 r7,r5 | f7 r6,r5 |
    /// cond ...`). 1 B-unit word. The result is an unused placeholder.
    pub fn f7_marker(&mut self, y: u8) -> Sig {
        assert!(y < 8, "f7 marker Y field is 0..7 (displayed r0..r7)");
        with_ctx(|c| c.stmt_val(StmtOp::MarkerNoop(y)))
    }

    pub fn delay_tap1(&mut self, hreg: HReg, addr: Sig) -> Sig {
        with_ctx(|c| {
            c.stmt_void(None, StmtOp::SetHReg(hreg, Sig::ZERO));
            c.stmt_void(None, StmtOp::TapRequest(addr, hreg, TapWidth::OneWord));
            c.stmt_val(StmtOp::LoadDirect(MemRef::Fixed(MemAddr { bank: MemBank::Bank2, offset: 0 })))
        })
    }

    pub fn delay_tap3(&mut self, hreg: HReg, addr: Sig) -> (Sig, Sig, Sig) {
        with_ctx(|c| {
            c.stmt_void(None, StmtOp::SetHReg(hreg, Sig::ZERO));
            c.stmt_void(None, StmtOp::TapRequest(addr, hreg, TapWidth::ThreeWord));
            let s0 = c.stmt_val(StmtOp::LoadDirect(MemRef::Fixed(MemAddr { bank: MemBank::Bank2, offset: 0 })));
            let s1 = c.stmt_val(StmtOp::LoadDirect(MemRef::Fixed(MemAddr { bank: MemBank::Bank2, offset: 1 })));
            let frac = c.stmt_val(StmtOp::LoadDirect(MemRef::Fixed(MemAddr { bank: MemBank::Bank2, offset: 2 })));
            (s0, s1, frac)
        })
    }

    pub fn dsp6_env_write(&mut self, ch: u8, reg: u8, v: impl IntoSig) {
        let s = v.into_sig();
        with_ctx(|c| {
            c.required_core = CoreKind::Dspm;
            c.stmt_void(None, StmtOp::Dsp6EnvWrite(ch, reg, s));
        });
    }

    pub fn dsp6_env_write_if(&mut self, cond: Cond, ch: u8, reg: u8, v: impl IntoSig) {
        let s = v.into_sig();
        with_ctx(|c| {
            c.required_core = CoreKind::Dspm;
            c.stmt_void(Some(cond.0), StmtOp::Dsp6EnvWrite(ch, reg, s));
        });
    }

    pub fn opaque(&mut self, tag: &str, raw_words: &[u16], inputs: &[Sig], n_out: u8) -> Vec<Sig> {
        with_ctx(|c| c.stmt_multi(StmtOp::Opaque(tag.into(), raw_words.to_vec(), inputs.to_vec()), n_out))
    }

    /// Predicated void opaque op (forbids `n_out > 0` so no SSA `ValueId` can stay uninitialized).
    pub fn opaque_void_if(&mut self, cond: Cond, tag: &str, raw_words: &[u16], inputs: &[Sig]) {
        with_ctx(|c| {
            c.stmt_void(Some(cond.0), StmtOp::Opaque(tag.into(), raw_words.to_vec(), inputs.to_vec()));
        });
    }

    // --- Subroutines, Early Returns & Structured Multi-Way Dispatch ---

    /// Call a void subroutine (`call 0xNNNN`, 1-bundle delay slot inserted automatically).
    pub fn call(&mut self, sub: &SubRef) {
        with_ctx(|c| c.stmt_void(None, StmtOp::Call(sub.0.clone(), Vec::new(), Vec::new(), Vec::new(), None)));
    }

    /// Predicated call to a void subroutine (`call 0xNNNN | cond ...`).
    pub fn call_if(&mut self, cond: Cond, sub: &SubRef) {
        with_ctx(|c| c.stmt_void(Some(cond.0), StmtOp::Call(sub.0.clone(), Vec::new(), Vec::new(), Vec::new(), None)));
    }

    /// Fused single-bundle two-way call (`3b06 00a0 00a2 <cond> <on_false> <on_true>`).
    /// When `cond` is true, calls `on_true`; when false, calls `on_false`.
    pub fn call_if_else(&mut self, cond: Cond, on_true: &SubRef, on_false: &SubRef) {
        with_ctx(|c| {
            c.stmt_void(
                None,
                StmtOp::CallIfElse(
                    cond.0,
                    on_true.0.clone(),
                    on_false.0.clone(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
            );
        });
    }

    /// Call a 1-arg -> 1-ret subroutine (compiler-managed Bank-1 call-frame transfer).
    pub fn call1(&mut self, sub: &Sub1, arg0: impl IntoSig) -> Sig {
        let a0 = arg0.into_sig();
        with_ctx(|c| {
            c.stmt_void(None, StmtOp::StoreDirect(sub.arg0, a0));
            c.stmt_void(None, StmtOp::Call(sub.target.clone(), Vec::new(), Vec::new(), Vec::new(), None));
            c.stmt_multi(StmtOp::LoadDirect(sub.ret0), 1)[0]
        })
    }

    /// Call a 2-arg -> 1-ret subroutine (compiler-managed Bank-1 call-frame transfer).
    pub fn call2(&mut self, sub: &Sub2, arg0: impl IntoSig, arg1: impl IntoSig) -> Sig {
        let a0 = arg0.into_sig();
        let a1 = arg1.into_sig();
        with_ctx(|c| {
            c.stmt_void(None, StmtOp::StoreDirect(sub.arg0, a0));
            c.stmt_void(None, StmtOp::StoreDirect(sub.arg1, a1));
            c.stmt_void(None, StmtOp::Call(sub.target.clone(), Vec::new(), Vec::new(), Vec::new(), None));
            c.stmt_multi(StmtOp::LoadDirect(sub.ret0), 1)[0]
        })
    }

    /// Call a 1-arg -> 1-ret register-passed subroutine directly in `r0 -> r0` (zero Bank-1 spills).
    pub fn call_reg1(&mut self, sub: &RegSub1, arg0: impl IntoSig) -> Sig {
        let a0 = arg0.into_sig();
        self.call_reg(&sub.0, &[a0])[0]
    }

    /// Call a 2-arg -> 1-ret register-passed subroutine directly in `r0, r1 -> r0` (zero Bank-1 spills).
    pub fn call_reg2(&mut self, sub: &RegSub2, arg0: impl IntoSig, arg1: impl IntoSig) -> Sig {
        let a0 = arg0.into_sig();
        let a1 = arg1.into_sig();
        self.call_reg(&sub.0, &[a0, a1])[0]
    }

    /// Call a general register-passed subroutine directly via its `RegAbi`.
    pub fn call_reg(&mut self, sub: &RegSub, args: &[Sig]) -> Vec<Sig> {
        assert_eq!(
            args.len(),
            sub.abi.inputs.len(),
            "call_reg expected {} arg(s), got {}",
            sub.abi.inputs.len(),
            args.len()
        );
        let n_out = sub.abi.outputs.len() as u8;
        with_ctx(|c| {
            c.stmt_multi(
                StmtOp::Call(
                    sub.target.clone(),
                    args.to_vec(),
                    sub.abi.inputs.clone(),
                    sub.abi.outputs.clone(),
                    sub.clobbers.clone(),
                ),
                n_out,
            )
        })
    }

    /// Fused single-bundle two-way call (`3b06`) between two register-passed subroutines
    /// sharing the same input/output register ABI (matches stock `seg 3 @1093`).
    pub fn call_reg_if_else(
        &mut self,
        cond: Cond,
        on_true: &RegSub,
        on_false: &RegSub,
        args: &[Sig],
    ) -> Vec<Sig> {
        assert_eq!(
            on_true.abi.inputs, on_false.abi.inputs,
            "call_reg_if_else requires both targets to share identical input registers"
        );
        assert_eq!(
            on_true.abi.outputs, on_false.abi.outputs,
            "call_reg_if_else requires both targets to share identical output registers"
        );
        assert_eq!(args.len(), on_true.abi.inputs.len());
        let combined_clobbers = match (&on_true.clobbers, &on_false.clobbers) {
            (Some(a), Some(b)) => {
                let mut v = a.clone();
                for &r in b {
                    if !v.contains(&r) { v.push(r); }
                }
                v.sort();
                Some(v)
            }
            _ => None,
        };
        let n_out = on_true.abi.outputs.len() as u8;
        with_ctx(|c| {
            c.stmt_multi(
                StmtOp::CallIfElse(
                    cond.0,
                    on_true.target.clone(),
                    on_false.target.clone(),
                    args.to_vec(),
                    on_true.abi.inputs.clone(),
                    on_true.abi.outputs.clone(),
                    combined_clobbers,
                ),
                n_out,
            )
        })
    }

    /// Tail call / absolute jump without return link (`jmp_abs 0xNNNN`).
    pub fn tail_call(&mut self, sub: &SubRef) {
        with_ctx(|c| c.stmt_void(None, StmtOp::TailCall(sub.0.clone())));
    }

    /// Predicated tail call / absolute jump (`jmp_abs 0xNNNN | cond ...`).
    pub fn tail_call_if(&mut self, cond: Cond, sub: &SubRef) {
        with_ctx(|c| c.stmt_void(Some(cond.0), StmtOp::TailCall(sub.0.clone())));
    }

    /// Unconditional return from void subroutine (`ret`, `0x00f8`).
    pub fn ret(&mut self) {
        with_ctx(|c| c.stmt_void(None, StmtOp::Ret(Vec::new(), Vec::new())));
    }

    /// Predicated early return from void subroutine (`ret | cond ...`).
    pub fn return_if(&mut self, cond: Cond) {
        with_ctx(|c| c.stmt_void(Some(cond.0), StmtOp::Ret(Vec::new(), Vec::new())));
    }

    /// Return register-passed values pinned to `ret_regs`.
    pub fn ret_vals(&mut self, values: &[Sig], ret_regs: &[u8]) {
        assert_eq!(values.len(), ret_regs.len());
        with_ctx(|c| c.stmt_void(None, StmtOp::Ret(values.to_vec(), ret_regs.to_vec())));
    }

    /// Predicated early return of register-passed values pinned to `ret_regs`.
    pub fn return_vals_if(&mut self, cond: Cond, values: &[Sig], ret_regs: &[u8]) {
        assert_eq!(values.len(), ret_regs.len());
        with_ctx(|c| c.stmt_void(Some(cond.0), StmtOp::Ret(values.to_vec(), ret_regs.to_vec())));
    }

    /// Structured multi-way dispatch over `selector == case_val` calling the matching subroutine.
    pub fn switch_call(
        &mut self,
        selector: Sig,
        cases: &[(f64, &SubRef)],
        default: Option<&SubRef>,
    ) {
        fn emit_chain(
            k: &mut KernelBuilder,
            selector: Sig,
            cases: &[(f64, SubRef)],
            default: Option<SubRef>,
        ) {
            if let Some(((val, sub), rest)) = cases.split_first() {
                let cond = selector.eq(*val);
                let sub = sub.clone();
                let rest_vec: Vec<(f64, SubRef)> = rest.to_vec();
                k.branch(
                    cond,
                    move |k| k.call(&sub),
                    move |k| emit_chain(k, selector, &rest_vec, default),
                );
            } else if let Some(def) = default {
                k.call(&def);
            }
        }
        let owned: Vec<(f64, SubRef)> = cases.iter().map(|(v, s)| (*v, (*s).clone())).collect();
        emit_chain(self, selector, &owned, default.cloned());
    }

    // --- Real multi-block CFG branches (`&mut self` borrow prevents capturing outer `&mut`) ---

    /// Emit a void multi-block CFG branch (`Terminator::Branch` + merge block).
    pub fn branch(
        &mut self,
        cond: Cond,
        on_true: impl FnOnce(&mut KernelBuilder),
        on_false: impl FnOnce(&mut KernelBuilder),
    ) {
        // Allocate blocks in topological fall-through order:
        //   cur -> tb (= cur + 1) ... end_t -> eb (= end_t + 1) ... end_f -> mb (= end_f + 1)
        // so arbitrarily nested branches always have `if_true == cur + 1` and `mb == end_f + 1`.
        let (cur, tb) = with_ctx(|c| {
            let cur = c.cur_block;
            let tb = c.new_block();
            c.cur_block = tb;
            (cur, tb)
        });
        on_true(self);
        let end_t = with_ctx(|c| {
            let end_t = c.cur_block;
            let eb = c.new_block();
            c.blocks[cur.0 as usize].term = EdslTerm::Branch(cond.0, tb, eb);
            c.cur_block = eb;
            end_t
        });
        on_false(self);
        with_ctx(|c| {
            let end_f = c.cur_block;
            let mb = c.new_block();
            c.blocks[end_t.0 as usize].term = EdslTerm::Jump(mb, Vec::new());
            c.blocks[end_f.0 as usize].term = EdslTerm::Jump(mb, Vec::new());
            c.cur_block = mb;
        });
    }

    /// Emit a value-returning multi-block CFG branch merged via an SSA block parameter.
    /// Prefer `select(cond, a, b)` for branchless pure values; use `branch_val` when arms have effects.
    pub fn branch_val<T: IntoSig, F: IntoSig>(
        &mut self,
        cond: Cond,
        on_true: impl FnOnce(&mut KernelBuilder) -> T,
        on_false: impl FnOnce(&mut KernelBuilder) -> F,
    ) -> Sig {
        let (cur, tb) = with_ctx(|c| {
            let cur = c.cur_block;
            let tb = c.new_block();
            c.cur_block = tb;
            (cur, tb)
        });
        let t_val = on_true(self).into_sig();
        let end_t = with_ctx(|c| {
            let end_t = c.cur_block;
            let eb = c.new_block();
            c.blocks[cur.0 as usize].term = EdslTerm::Branch(cond.0, tb, eb);
            c.cur_block = eb;
            end_t
        });
        let f_val = on_false(self).into_sig();
        with_ctx(|c| {
            let end_f = c.cur_block;
            let mb = c.new_block();
            let merged_sig = c.add_block_param(mb);
            c.blocks[end_t.0 as usize].term = EdslTerm::Jump(mb, vec![t_val]);
            c.blocks[end_f.0 as usize].term = EdslTerm::Jump(mb, vec![f_val]);
            c.cur_block = mb;
            merged_sig
        })
    }
}

// =============================================================================
// Internal Expression Graph & Ordered Statements
// =============================================================================

struct ExprNode {
    home: BlockId,
    kind: Expr,
}

enum Expr {
    Imm(DspWord, ImmWidth),
    Poked(PokedId),
    #[allow(dead_code)]
    BlockParam(BlockId, u16),
    #[allow(dead_code)]
    StmtOut(usize, usize, u8),
    Barrier(Sig),
    Neg(Sig),
    Add(Sig, Sig),
    Sub(Sig, Sig),
    Mul(Sig, Sig),
    Mac { p1: MacArg, neg_p1: bool, w: Option<Sig>, p2: MacArg, half: bool },
    Min(Sig, Sig),
    Max(Sig, Sig),
    Abs(Sig),
    ScalePow2(Sig, i8),
    Ldexp(Sig, Sig),
    Bitwise(BitOp, Sig, Sig),
    Bic(Sig, Sig),
    PhClamp(Sig),
    PhWrap(Sig),
    Frac(Sig),
    FloorQ14(Sig),
    PhTri(Sig),
    PhMod2(Sig),
    Floor(Sig),
    Ceil(Sig),
    Sign(Sig),
    Select(CondPred, Sig, Sig),
}

enum StmtOp {
    /// Eagerly materialize a `Sig` at this statement position (emits zero extra ops).
    Eval(Sig),
    LoadDirect(MemRef),
    StoreDirect(MemRef, Sig),
    LoadIndexed(MemBank, HReg, u16, bool),
    StoreIndexed(MemBank, HReg, u16, Sig, bool),
    LoadRegIndirect(MemBank, Sig),
    StoreRegIndirect(MemBank, Sig, Sig),
    ReadF5(u8),
    AddHMod512(Sig, HReg),
    /// `f6 rD, r0` shadow SAVE (result = ordering token, identity of input).
    ShadowSave(Sig),
    /// `f6 rD, r1` shadow POP (input = `shadow_save` token).
    ShadowPop(Sig),
    /// `f6 rD, r2` shadow PEEK (input = `shadow_save` token).
    ShadowPeek(Sig),
    /// `f6 rD, rY` Y=3..7 shadow no-op marker (result = unused placeholder).
    ShadowNoop(u8),
    /// `f7 rD, rY` no-op section marker (result = unused placeholder).
    MarkerNoop(u8),
    SetHReg(HReg, Sig),
    TapRequest(Sig, HReg, TapWidth),
    Dsp6EnvWrite(u8, u8, Sig),
    Cmp(Sig, Sig),
    SetFlags(FlagGroup),
    Cond(CondPred, u8, u8),
    Frexp(Sig),
    DivSeed(Sig, Sig),
    Newton(Sig, Sig, Sig),
    RecipSeed(Sig),
    SqrtSplit(Sig),
    ExpSplit(Sig),
    AtanhSplit(Sig),
    Log2Split(Sig),
    Call(CallTarget, Vec<Sig>, Vec<u8>, Vec<u8>, Option<Vec<u8>>),
    CallIfElse(CondPred, CallTarget, CallTarget, Vec<Sig>, Vec<u8>, Vec<u8>, Option<Vec<u8>>),
    TailCall(CallTarget),
    Ret(Vec<Sig>, Vec<u8>),
    Opaque(String, Vec<u16>, Vec<Sig>),
}

struct Stmt {
    pred: Option<CondPred>,
    results: Vec<Sig>,
    op: StmtOp,
}

enum EdslTerm {
    Return,
    Jump(BlockId, Vec<Sig>),
    Branch(CondPred, BlockId, BlockId),
}

struct EdslBlock {
    params: Vec<Sig>,
    created: Vec<Sig>,
    stmts: Vec<Stmt>,
    term: EdslTerm,
}

pub(crate) struct BuilderState {
    name: String,
    required_core: CoreKind,
    exprs: Vec<ExprNode>,
    blocks: Vec<EdslBlock>,
    cur_block: BlockId,
    sym_slots: Vec<SymSlotDecl>,
    poked_imms: Vec<PokedDecl>,
    ring_shifts: Vec<RingShift>,
    reg_abi: Option<RegAbi>,
    /// Flat addresses of every `Slot::set`-style store target (audit).
    fixed_store_targets: Vec<u16>,
    /// Registered `params` tables `(base, len)`: write-never by contract.
    params_tables: Vec<(u16, u16)>,
    /// Stereo pair links declared by `stereo` views/ops (see `StereoPairDecl`).
    stereo_pairs: Vec<StereoPairDecl>,
    /// Bitmask of `FlagGroup`s (`0..5`) explicitly reserved via `cmp_in`.
    reserved_flag_groups: u8,
    /// Round-robin cursor (`0..5`) for automatic `FlagGroup` allocation.
    next_flag_group: u8,
}

/// A stereo-pair link recorded at emit time, resolved to inst ids by the
/// lowerer and exported as `STEREO_COLOCATE_TAG` origins for the scheduler.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StereoPairDecl {
    /// Two statements in the same block (view `get`/`set`: L stmt, R stmt).
    Stmt { block: u32, l: u32, r: u32 },
    /// Two expression nodes (`StereoSig` per-channel op: L tree root, R tree root).
    Expr { l: u32, r: u32 },
}

impl BuilderState {
    fn new(name: &str) -> Self {
        let mut s = Self {
            name: name.into(),
            required_core: CoreKind::Standard,
            exprs: Vec::new(),
            blocks: vec![EdslBlock {
                params: Vec::new(),
                created: Vec::new(),
                stmts: Vec::new(),
                term: EdslTerm::Return,
            }],
            cur_block: BlockId(0),
            sym_slots: Vec::new(),
            poked_imms: Vec::new(),
            ring_shifts: Vec::new(),
            reg_abi: None,
            fixed_store_targets: Vec::new(),
            params_tables: Vec::new(),
            stereo_pairs: Vec::new(),
            reserved_flag_groups: 0,
            next_flag_group: 0,
        };
        let z = s.expr(Expr::Imm(DspWord::ZERO, ImmWidth::Imm16));
        let o = s.expr(Expr::Imm(DspWord::ONE, ImmWidth::Imm16));
        debug_assert_eq!((z.0, o.0), (Sig::ZERO.0, Sig::ONE.0));
        s
    }

    fn alloc_flag_group(&mut self) -> FlagGroup {
        const GROUPS: [FlagGroup; 5] = [
            FlagGroup::G1, FlagGroup::G2, FlagGroup::G3, FlagGroup::G4, FlagGroup::G5,
        ];
        for step in 0..5u8 {
            let idx = (self.next_flag_group + step) % 5;
            if (self.reserved_flag_groups & (1u8 << idx)) == 0 {
                self.next_flag_group = (idx + 1) % 5;
                return GROUPS[idx as usize];
            }
        }
        FlagGroup::G1
    }

    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(EdslBlock {
            params: Vec::new(),
            created: Vec::new(),
            stmts: Vec::new(),
            term: EdslTerm::Return,
        });
        id
    }

    fn add_block_param(&mut self, block: BlockId) -> Sig {
        let b = block.0 as usize;
        let idx = self.blocks[b].params.len() as u16;
        let sig = Sig(self.exprs.len() as u32);
        self.exprs.push(ExprNode { home: block, kind: Expr::BlockParam(block, idx) });
        self.blocks[b].params.push(sig);
        sig
    }

    /// Current emission watermark: `(block, statement count)`. Stereo views
    /// read this around their two `Slot` emits to record `(l_idx, r_idx)`.
    pub(crate) fn stereo_watermark(&mut self) -> (u32, u32) {
        let b = self.cur_block.0 as usize;
        (self.cur_block.0, self.blocks[b].stmts.len() as u32)
    }
    pub(crate) fn note_stereo_stmt_pair(&mut self, block: u32, l: u32, r: u32) {
        self.stereo_pairs.push(StereoPairDecl::Stmt { block, l, r });
    }
    pub(crate) fn note_stereo_expr_pair(&mut self, l: u32, r: u32) {
        self.stereo_pairs.push(StereoPairDecl::Expr { l, r });
    }

    fn note_store_target(&mut self, target: MemRef) {        if let MemRef::Fixed(addr) = target {
            self.fixed_store_targets.push(addr.to_flat());
            if addr.bank == MemBank::Bank7 {
                self.required_core = CoreKind::Dspm;
            }
        }
    }

    /// Params tables model the host poke page: the kernel READS it and never
    /// writes it, which is what licenses `ParamsView` pre-emitting all table
    /// loads at view-construction time (eager read = value-identical only if
    /// no store can interleave). Enforced here so the view's Index semantics
    /// can never be silently violated by a later kernel edit.
    fn check_params_write_never(&self) {
        for &(base, len) in &self.params_tables {
            for &t in &self.fixed_store_targets {
                if base <= t && t - base < len {
                    panic!(
                        "params table {base:#06x}..{:#06x} is write-never,                          but cell {t:#06x} is a store target",
                        base + len
                    );
                }
            }
        }
    }

    fn expr(&mut self, kind: Expr) -> Sig {
        let sig = Sig(self.exprs.len() as u32);
        let home = self.cur_block;
        self.exprs.push(ExprNode { home, kind });
        self.blocks[home.0 as usize].created.push(sig);
        sig
    }

    fn stmt_void(&mut self, pred: Option<CondPred>, op: StmtOp) {
        let b = self.cur_block.0 as usize;
        self.blocks[b].stmts.push(Stmt { pred, results: Vec::new(), op });
    }

    fn stmt_val(&mut self, op: StmtOp) -> Sig {
        self.stmt_multi(op, 1)[0]
    }

    fn stmt_multi(&mut self, op: StmtOp, n: u8) -> Vec<Sig> {
        let b = self.cur_block.0 as usize;
        let stmt_idx = self.blocks[b].stmts.len();
        let results: Vec<Sig> = (0..n).map(|k| self.expr(Expr::StmtOut(b, stmt_idx, k))).collect();
        self.blocks[b].stmts.push(Stmt { pred: None, results: results.clone(), op });
        results
    }
}

// =============================================================================
// Deterministic Canonical Lowering (`ExprGraph` -> validated `ir::Kernel`)
// =============================================================================

struct Lowerer {
    st: BuilderState,
    uses: Vec<u32>,
    cross_block: Vec<bool>,
    cache: Vec<Option<ValueId>>,
    out_blocks: Vec<Block>,
    cur_blk: usize,
    next_val: u32,
    next_inst: u32,
    /// Inst that produced each SSA value (`u32::MAX` for pre-allocated params).
    inst_of_val: Vec<u32>,
    /// Last inst id emitted (statement-level provenance).
    last_inst: u32,
    /// `(block, stmt_idx) -> inst id` for statement-shaped stereo pairs.
    stmt_insts: Vec<(u32, u32, u32)>,
}

impl Lowerer {
    fn new(st: BuilderState) -> Self {
        st.check_params_write_never();
        let n = st.exprs.len();
        let out_blocks = (0..st.blocks.len())
            .map(|i| Block { id: BlockId(i as u32), params: Vec::new(), insts: Vec::new(), term: Terminator::Return })
            .collect();
        Self {
            st,
            uses: vec![0; n],
            cross_block: vec![false; n],
            cache: vec![None; n],
            out_blocks,
            cur_blk: 0,
            next_val: 0,
            next_inst: 0,
            inst_of_val: Vec::new(),
            last_inst: u32::MAX,
            stmt_insts: Vec::new(),
        }
    }

    fn lower(mut self) -> Kernel {
        // Pre-allocate SSA ValueIds for all block parameters so every block sees them.
        for b in 0..self.st.blocks.len() {
            let param_sigs = self.st.blocks[b].params.clone();
            for sig in param_sigs {
                let vid = ValueId(self.next_val);
                self.next_val += 1;
                self.out_blocks[b].params.push(vid);
                self.inst_of_val.resize(self.next_val as usize, u32::MAX);
                self.cache[sig.0 as usize] = Some(vid);
            }
        }

        self.analyze_uses();

        for b in 0..self.st.blocks.len() {
            self.cur_blk = b;
            for si in 0..self.st.blocks[b].stmts.len() {
                self.lower_stmt(b, si);
                self.stmt_insts.push((b as u32, si as u32, self.last_inst));
            }
            // Pin any expression created in this block that is consumed by a child block.
            for ci in 0..self.st.blocks[b].created.len() {
                let sig = self.st.blocks[b].created[ci];
                if self.cross_block[sig.0 as usize]
                    && !matches!(
                        self.st.exprs[sig.0 as usize].kind,
                        Expr::Imm(..) | Expr::Poked(..) | Expr::BlockParam(..)
                    )
                {
                    self.lower_val(sig);
                }
            }
            let term = match &self.st.blocks[b].term {
                EdslTerm::Return => Terminator::Return,
                EdslTerm::Jump(t, arg_sigs) => {
                    let target = *t;
                    let sigs = arg_sigs.clone();
                    let args = sigs.into_iter().map(|s| self.lower_val(s)).collect();
                    Terminator::Jump(JumpTarget { block: target, args })
                }
                EdslTerm::Branch(cond, t, f) => Terminator::Branch {
                    cond: *cond,
                    if_true: JumpTarget { block: *t, args: Vec::new() },
                    if_false: JumpTarget { block: *f, args: Vec::new() },
                },
            };
            self.out_blocks[b].term = term;
        }

        // Resolve stereo-pair links to inst provenance: tag both member insts
        // with `STEREO_COLOCATE_TAG` origins (pair id + channel) so
        // `sched_export` can request same-bundle co-scheduling. Statement
        // pairs map `(block, stmt) -> inst`; expression pairs map the channel
        // tree root through the lowering cache to the inst that produced its
        // value (`round()` is an identity `Barrier`, so it resolves to the
        // fused producer, e.g. the mac). Unresolved (folded-away) members skip.
        let mut pos_of_inst: Vec<(usize, usize)> = vec![(usize::MAX, usize::MAX); self.next_inst as usize];
        for (bi, blk) in self.out_blocks.iter().enumerate() {
            for (pi, inst) in blk.insts.iter().enumerate() {
                pos_of_inst[inst.id.0 as usize] = (bi, pi);
            }
        }
        for (pid, decl) in self.st.stereo_pairs.clone().into_iter().enumerate() {
            let pair = match decl {
                StereoPairDecl::Stmt { block, l, r } => {
                    let g = |si: u32| {
                        self.stmt_insts
                            .iter()
                            .find(|(b, s, _)| *b == block && *s == si)
                            .map(|x| x.2)
                    };
                    match (g(l), g(r)) {
                        (Some(x), Some(y)) if x != u32::MAX && y != u32::MAX => Some((x, y)),
                        _ => None,
                    }
                }
                StereoPairDecl::Expr { l, r } => {
                    let g = |n: u32| {
                        self.cache[n as usize]
                            .map(|v| self.inst_of_val.get(v.0 as usize).copied().unwrap_or(u32::MAX))
                    };
                    match (g(l), g(r)) {
                        (Some(x), Some(y)) if x != u32::MAX && y != u32::MAX => Some((x, y)),
                        _ => None,
                    }
                }
            };
            if let Some((x, y)) = pair.filter(|(x, y)| x != y) {
                for (id, ch) in [(x, 0u32), (y, 1)] {
                    let (bi, pi) = pos_of_inst[id as usize];
                    let inst = &mut self.out_blocks[bi].insts[pi];
                    if inst.origin.is_none() {
                        inst.origin = Some(crate::ir::SourceOrigin {
                            bundle_index: pid as u32,
                            word_offset: ch,
                            unit_slot: crate::ir::STEREO_COLOCATE_TAG,
                        });
                    }
                }
            }
        }

        let kernel = Kernel {
            name: self.st.name,
            required_core: self.st.required_core,
            entry: BlockId(0),
            blocks: self.out_blocks,
            sym_slots: self.st.sym_slots,
            poked_imms: self.st.poked_imms,
            ring_shifts: self.st.ring_shifts,
            num_values: self.next_val,
            reg_abi: self.st.reg_abi,
        };
        kernel.validate().expect("eDSL lowering produced invalid BMC-IR");
        kernel
    }

    fn analyze_uses(&mut self) {
        let mut mark = |use_blk: BlockId, s: Sig| {
            self.uses[s.0 as usize] += 1;
            if self.st.exprs[s.0 as usize].home != use_blk {
                self.cross_block[s.0 as usize] = true;
            }
        };
        for node in &self.st.exprs {
            let b = node.home;
            match &node.kind {
                Expr::Barrier(x) | Expr::Neg(x) | Expr::Abs(x) | Expr::ScalePow2(x, _)
                | Expr::PhClamp(x) | Expr::PhWrap(x) | Expr::Frac(x) | Expr::FloorQ14(x) | Expr::PhTri(x) | Expr::PhMod2(x)
                | Expr::Floor(x) | Expr::Ceil(x) | Expr::Sign(x) => mark(b, *x),
                Expr::Add(x, y) | Expr::Sub(x, y) | Expr::Mul(x, y) | Expr::Min(x, y)
                | Expr::Max(x, y) | Expr::Ldexp(x, y) | Expr::Bitwise(_, x, y) | Expr::Bic(x, y)
                | Expr::Select(_, x, y) => { mark(b, *x); mark(b, *y); }
                Expr::Mac { p1, w, p2, .. } => {
                    for t in [p1, p2] {
                        match *t {
                            MacArg::Single(x) => mark(b, x),
                            MacArg::Prod(x, y) => { mark(b, x); mark(b, y); }
                            MacArg::None => {}
                        }
                    }
                    if let Some(w) = *w { mark(b, w); }
                }
                Expr::Imm(..) | Expr::Poked(..) | Expr::BlockParam(..) | Expr::StmtOut(..) => {}
            }
        }
        for (bi, blk) in self.st.blocks.iter().enumerate() {
            let b = BlockId(bi as u32);
            for st in &blk.stmts {
                match &st.op {
                    StmtOp::Eval(x) | StmtOp::StoreDirect(_, x) | StmtOp::StoreIndexed(_, _, _, x, _)
                    | StmtOp::LoadRegIndirect(_, x) | StmtOp::AddHMod512(x, _)
                    | StmtOp::ShadowSave(x) | StmtOp::ShadowPop(x) | StmtOp::ShadowPeek(x)
                    | StmtOp::SetHReg(_, x) | StmtOp::TapRequest(x, _, _)
                    | StmtOp::Dsp6EnvWrite(_, _, x) | StmtOp::Frexp(x) | StmtOp::RecipSeed(x)
                    | StmtOp::SqrtSplit(x) | StmtOp::ExpSplit(x) | StmtOp::Log2Split(x) | StmtOp::AtanhSplit(x) => mark(b, *x),
                    StmtOp::StoreRegIndirect(_, a, x) => { mark(b, *a); mark(b, *x); }
                    StmtOp::Cmp(x, y) | StmtOp::DivSeed(x, y) => { mark(b, *x); mark(b, *y); }
                    StmtOp::Newton(d, d1, y) => { mark(b, *d); mark(b, *d1); mark(b, *y); }
                    StmtOp::Opaque(_, _, xs) => for &x in xs { mark(b, x); },
                    StmtOp::Call(_, xs, ..)
                    | StmtOp::CallIfElse(_, _, _, xs, ..)
                    | StmtOp::Ret(xs, _) => for &x in xs { mark(b, x); },
                    StmtOp::LoadDirect(_)
                    | StmtOp::LoadIndexed(..)
                    | StmtOp::ReadF5(_)
                    | StmtOp::ShadowNoop(_)
                    | StmtOp::MarkerNoop(_)
                    | StmtOp::SetFlags(_)
                    | StmtOp::Cond(..)
                    | StmtOp::TailCall(_) => {}
                }
            }
            if let EdslTerm::Jump(_, args) = &blk.term {
                for &x in args {
                    mark(b, x);
                }
            }
        }
    }

    fn emit(&mut self, pred: Option<CondPred>, op: Op) -> Vec<ValueId> {
        let n = op.num_results();
        let results: Vec<ValueId> = (0..n).map(|_| { let v = ValueId(self.next_val); self.next_val += 1; v }).collect();
        let id = InstId(self.next_inst);
        self.next_inst += 1;
        self.last_inst = id.0;
        self.inst_of_val.resize(self.next_val as usize, id.0);
        self.out_blocks[self.cur_blk].insts.push(Inst { id, results: results.clone(), pred, op, origin: None });
        results
    }

    fn lower_stmt(&mut self, b: usize, si: usize) {
        if let StmtOp::Eval(x) = self.st.blocks[b].stmts[si].op {
            let vid = self.lower_val(x);
            for sig in self.st.blocks[b].stmts[si].results.clone() {
                self.cache[sig.0 as usize] = Some(vid);
            }
            return;
        }
        let pred = self.st.blocks[b].stmts[si].pred;
        let op = match &self.st.blocks[b].stmts[si].op {
            StmtOp::Eval(_) => unreachable!(),
            StmtOp::LoadDirect(r) => Op::LoadDirect(*r),
            StmtOp::StoreDirect(r, v) => { let (r, v) = (*r, *v); Op::StoreDirect { addr: r, val: Operand::Val(self.lower_val(v)) } }
            StmtOp::LoadIndexed(bk, h, o, pi) => Op::LoadIndexed { bank: *bk, hreg: *h, offset: *o, post_inc: *pi },
            StmtOp::StoreIndexed(bk, h, o, v, pi) => { let (bk, h, o, v, pi) = (*bk, *h, *o, *v, *pi); Op::StoreIndexed { bank: bk, hreg: h, offset: o, val: Operand::Val(self.lower_val(v)), post_inc: pi } }
            StmtOp::LoadRegIndirect(bk, a) => { let (bk, a) = (*bk, *a); Op::LoadRegIndirect { bank: bk, addr: self.lower_val(a) } }
            StmtOp::StoreRegIndirect(bk, a, v) => { let (bk, a, v) = (*bk, *a, *v); Op::StoreRegIndirect { bank: bk, addr: self.lower_val(a), val: Operand::Val(self.lower_val(v)) } }
            StmtOp::ReadF5(y) => Op::ReadF5 { y: *y },
            StmtOp::AddHMod512(x, h) => { let (x, h) = (*x, *h); Op::AddHMod512 { d: self.lower_val(x), hreg: h } }
            StmtOp::ShadowSave(x) => { let x = *x; Op::ShadowSave { v: self.lower_val(x), base: None } }
            StmtOp::ShadowPop(x) => { let x = *x; Op::ShadowPop { tok: self.lower_val(x), base: None } }
            StmtOp::ShadowPeek(x) => { let x = *x; Op::ShadowPeek { tok: self.lower_val(x) } }
            StmtOp::ShadowNoop(y) => Op::ShadowNoop { y: *y },
            StmtOp::MarkerNoop(y) => Op::MarkerNoop { y: *y },
            StmtOp::SetHReg(h, v) => { let (h, v) = (*h, *v); Op::SetHReg { hreg: h, val: self.lower_operand(v) } }
            StmtOp::TapRequest(a, h, w) => { let (a, h, w) = (*a, *h, *w); Op::TapRequest { addr: self.lower_val(a), dest_hreg: h, width: w, aux: 0 } }
            StmtOp::Dsp6EnvWrite(ch, r, v) => { let (ch, r, v) = (*ch, *r, *v); Op::Dsp6EnvWrite { channel: ch, reg: r, val: self.lower_operand(v) } }
            StmtOp::Cmp(a, b) => { let (a, b) = (*a, *b); Op::Cmp(self.lower_val(a), self.lower_operand(b)) }
            StmtOp::SetFlags(g) => Op::SetFlags { group: *g, src: None },
            StmtOp::Cond(c, st, sf) => Op::Cond { cond: *c, skip_true: *st, skip_false: *sf },
            StmtOp::Frexp(x) => { let x = *x; Op::Frexp(self.lower_val(x)) }
            StmtOp::DivSeed(n, d) => { let (n, d) = (*n, *d); Op::DivSeed { num: self.lower_val(n), den: self.lower_val(d) } }
            StmtOp::Newton(d, d1, y) => { let (d, d1, y) = (*d, *d1, *y); Op::Newton { d: self.lower_val(d), d1: self.lower_val(d1), y: self.lower_val(y) } }
            StmtOp::RecipSeed(x) => { let x = *x; Op::RecipSeed(self.lower_val(x)) }
            StmtOp::SqrtSplit(x) => { let x = *x; Op::SqrtSplit(self.lower_val(x)) }
            StmtOp::ExpSplit(x) => { let x = *x; Op::ExpSplit(self.lower_val(x)) }
            StmtOp::Log2Split(x) => { let x = *x; Op::Log2Split(self.lower_val(x)) }
            StmtOp::AtanhSplit(x) => { let x = *x; Op::AtanhSplit(self.lower_val(x)) }
            StmtOp::Call(t, arg_sigs, arg_regs, ret_regs, clobbers) => {
                let (t, arg_sigs, arg_regs, ret_regs, clobbers) = (
                    t.clone(), arg_sigs.clone(), arg_regs.clone(), ret_regs.clone(), clobbers.clone()
                );
                let args = arg_sigs.into_iter().map(|s| self.lower_val(s)).collect();
                Op::Call { target: t, args, arg_regs, ret_regs, clobbers }
            }
            StmtOp::CallIfElse(cond, t, f, arg_sigs, arg_regs, ret_regs, clobbers) => {
                let (cond, t, f, arg_sigs, arg_regs, ret_regs, clobbers) = (
                    *cond, t.clone(), f.clone(), arg_sigs.clone(), arg_regs.clone(), ret_regs.clone(), clobbers.clone()
                );
                let args = arg_sigs.into_iter().map(|s| self.lower_val(s)).collect();
                Op::CallIfElse { cond, on_true: t, on_false: f, args, arg_regs, ret_regs, clobbers }
            }
            StmtOp::TailCall(t) => Op::TailCall { target: t.clone() },
            StmtOp::Ret(val_sigs, ret_regs) => {
                let (val_sigs, ret_regs) = (val_sigs.clone(), ret_regs.clone());
                let values = val_sigs.into_iter().map(|s| self.lower_val(s)).collect();
                Op::Ret { values, ret_regs }
            }
            StmtOp::Opaque(tag, words, ins) => {
                let (tag, words, ins) = (tag.clone(), words.clone(), ins.clone());
                let n = self.st.blocks[b].stmts[si].results.len() as u8;
                let inputs = ins.into_iter().map(|s| self.lower_operand(s)).collect();
                Op::Opaque { tag, raw_words: words, inputs, num_outputs: n }
            }
        };
        let outs = self.emit(pred, op);
        for (sig, vid) in self.st.blocks[b].stmts[si].results.clone().into_iter().zip(outs) {
            self.cache[sig.0 as usize] = Some(vid);
        }
    }

    fn is_fusible(&self, s: Sig) -> bool {
        self.uses[s.0 as usize] <= 1 && !self.cross_block[s.0 as usize] && self.cache[s.0 as usize].is_none()
    }

    fn neg_operand(&mut self, op: Operand) -> Operand {
        match op {
            Operand::Val(v) => Operand::NegVal(v),
            Operand::NegVal(v) => Operand::Val(v),
            Operand::Imm(w, width) => Operand::Imm(w.negate(), width),
            Operand::Poked(p) => Operand::NegVal(self.emit(None, Op::Mov(Operand::Poked(p)))[0]),
        }
    }

    fn lower_operand(&mut self, sig: Sig) -> Operand {
        if let Some(v) = self.cache[sig.0 as usize] {
            return Operand::Val(v);
        }
        match self.st.exprs[sig.0 as usize].kind {
            Expr::Imm(w, width) => Operand::Imm(w, width),
            Expr::Poked(p) => Operand::Poked(p),
            Expr::Neg(x) if self.is_fusible(sig) => {
                let inner = self.lower_operand(x);
                self.neg_operand(inner)
            }
            _ => Operand::Val(self.lower_val(sig)),
        }
    }

    fn lower_val(&mut self, sig: Sig) -> ValueId {
        if let Some(v) = self.cache[sig.0 as usize] {
            return v;
        }
        // Never cache `Imm` / `Poked` in `self.cache`: materializing in `cur_blk`
        // keeps dominance valid when `Sig::ZERO`/`Sig::ONE` are passed in sibling branches.
        match self.st.exprs[sig.0 as usize].kind {
            Expr::Imm(w, width) => return self.emit(None, Op::Mov(Operand::Imm(w, width)))[0],
            Expr::Poked(p) => return self.emit(None, Op::Mov(Operand::Poked(p)))[0],
            _ => {}
        }

        let v = match self.st.exprs[sig.0 as usize].kind {
            Expr::Imm(..) | Expr::Poked(..) => unreachable!(),
            Expr::BlockParam(..) => unreachable!("block parameters are pre-cached before lowering"),
            Expr::StmtOut(..) => unreachable!("ordered statement must be lowered before use"),
            Expr::Barrier(x) => self.lower_val(x),
            Expr::Neg(x) => {
                let op = self.lower_operand(x);
                let neg = self.neg_operand(op);
                self.emit(None, Op::Mov(neg))[0]
            }
            Expr::Add(..) | Expr::Sub(..) => self.lower_sum_tree(sig),
            Expr::Mul(x, y) => {
                let (a, b) = (self.lower_operand(x), self.lower_operand(y));
                self.emit(None, Op::Mul(a, b))[0]
            }
            Expr::Mac { p1, neg_p1, w, p2, half } => {
                let p1 = self.lower_mac_arg(p1);
                let w = w.map(|s| self.lower_operand(s));
                let p2 = self.lower_mac_arg(p2);
                self.emit(None, Op::Mac { p1, neg_p1, w, p2, half, w_mul_c: false })[0]
            }
            Expr::Min(x, y) => {
                let (a, b) = (self.lower_operand(x), self.lower_operand(y));
                self.emit(None, Op::Min(a, b))[0]
            }
            Expr::Max(x, y) => {
                if let Expr::Abs(inner) = self.st.exprs[x.0 as usize].kind {
                    if self.is_fusible(x) {
                        let (a, b) = (self.lower_val(inner), self.lower_operand(y));
                        let v = self.emit(None, Op::MaxAbs(a, b))[0];
                        self.cache[sig.0 as usize] = Some(v);
                        return v;
                    }
                }
                let (a, b) = (self.lower_operand(x), self.lower_operand(y));
                self.emit(None, Op::Max(a, b))[0]
            }
            Expr::Abs(x) => { let a = self.lower_val(x); self.emit(None, Op::PhAbs(a))[0] }
            Expr::ScalePow2(x, sh) => { let a = self.lower_val(x); self.emit(None, Op::ScalePow2 { x: a, shift: sh })[0] }
            Expr::Ldexp(x, e) => { let (a, b) = (self.lower_val(x), self.lower_val(e)); self.emit(None, Op::Ldexp { x: a, exp: b })[0] }
            Expr::Bitwise(op, x, y) => { let (a, b) = (self.lower_val(x), self.lower_operand(y)); self.emit(None, Op::Bitwise { op, x: a, y: b })[0] }
            Expr::Bic(x, y) => { let (a, b) = (self.lower_val(x), self.lower_operand(y)); self.emit(None, Op::Bic { x: a, y: b })[0] }
            Expr::PhClamp(x) => {
                // Hardware `ph_clamp rD, r3, -rY` (Y >= 8) computes `clamp(+rY, -1, 1)`;
                // bit 3 (`-rY` in asm syntax) is the opcode selector vs `ph_abs`, not negation.
                let a = self.lower_val(x);
                self.emit(None, Op::PhClamp(a))[0]
            }
            Expr::PhWrap(x) => { let a = self.lower_val(x); self.emit(None, Op::PhWrap(a))[0] }
            Expr::Frac(x) => { let a = self.lower_val(x); self.emit(None, Op::Frac(a))[0] }
            Expr::FloorQ14(x) => { let a = self.lower_val(x); self.emit(None, Op::FloorQ14(a))[0] }
            Expr::PhTri(x) => { let a = self.lower_val(x); self.emit(None, Op::PhTri(a))[0] }
            Expr::PhMod2(x) => { let a = self.lower_val(x); self.emit(None, Op::PhMod2(a))[0] }
            Expr::Floor(x) => { let a = self.lower_val(x); self.emit(None, Op::Floor(a))[0] }
            Expr::Ceil(x) => { let a = self.lower_val(x); self.emit(None, Op::Ceil(a))[0] }
            Expr::Sign(x) => { let a = self.lower_val(x); self.emit(None, Op::Sign(a))[0] }
            Expr::Select(cond, t, f) => {
                let (a, b) = (self.lower_operand(t), self.lower_operand(f));
                self.emit(None, Op::Select { cond, on_true: a, on_false: b })[0]
            }
        };
        self.cache[sig.0 as usize] = Some(v);
        v
    }

    fn lower_mac_arg(&mut self, arg: MacArg) -> Option<MacTerm> {
        match arg {
            MacArg::None => None,
            MacArg::Single(s) => Some(MacTerm::Single(self.lower_operand(s))),
            MacArg::Prod(a, b) => Some(MacTerm::Product(self.lower_operand(a), self.lower_operand(b))),
        }
    }

    /// Flatten a single-use `Add`/`Sub` tree (stopping at `.round()` barriers) and
    /// greedily lower into dual-product `Mac`, `Mad`, `Add3`, `AbsAdd`/`SubAbs`, or `Add`.
    fn lower_sum_tree(&mut self, root: Sig) -> ValueId {
        let mut prods: Vec<(bool, Sig, Sig)> = Vec::new();
        let mut scalars: Vec<(bool, Sig)> = Vec::new();
        self.collect_terms(root, false, true, &mut prods, &mut scalars);

        let mut acc: Option<Operand> = None;
        let mut p_idx = 0;
        let mut s_idx = 0;

        while prods.len() - p_idx >= 2 {
            let (neg1, a1, b1) = prods[p_idx];
            let (neg2, a2, b2) = prods[p_idx + 1];
            p_idx += 2;

            let p1 = MacTerm::Product(self.lower_operand(a1), self.lower_operand(b1));
            let op_a2 = self.lower_operand(a2);
            let op_b2 = self.lower_operand(b2);
            let p2 = MacTerm::Product(if neg2 { self.neg_operand(op_a2) } else { op_a2 }, op_b2);

            let w = acc.take().or_else(|| {
                if s_idx < scalars.len() {
                    let (ns, s) = scalars[s_idx];
                    s_idx += 1;
                    let op = self.lower_operand(s);
                    Some(if ns { self.neg_operand(op) } else { op })
                } else {
                    None
                }
            });
            acc = Some(Operand::Val(
                self.emit(None, Op::Mac { p1: Some(p1), neg_p1: neg1, w, p2: Some(p2), half: false, w_mul_c: false })[0],
            ));
        }

        if p_idx < prods.len() {
            let (neg, a, b) = prods[p_idx];
            let (oa, ob) = (self.lower_operand(a), self.lower_operand(b));

            // Stock fused 3-term shape: ONE product + TWO scalars lowers to
            // the dual-field Mac `rD <- ±rX*Y + W + Z`. TRIED 2026-12-23 and
            // CERT-FAILED: the y-family words assembled with a REGISTER Y
            // carry modeY = 0 and Y nibble bit 3 CLEAR, and silicon executes
            // the product-LESS adder there (`mac_p1p2c0`/`wp2c0`, digest
            // 3a0a1697...). VETO LIFTED 2026-12-27: the Y[3] probe (live
            // DSP5 chan 4, /tmp/opencode/mac_y_probe/probe_y3.py) shows bit
            // 3 GATES the register-Y PRODUCT (0x7c42 -> 26.0 vs 0x7c4a ->
            // 32.0; C inert; 0x478 pair co-issue clean) and stock's 196
            // sites all encode Y = 8 + reg. The scheduler binds this tree
            // op to `mac_p1p2c0r`/`mac_p1p2wp2c0r` (isa.json Y >= 8,
            // Y nibble written 8 + reg via the field's `add: 8`). Default ON.
            let mut fused3 = false;
            if acc.is_none() && scalars.len() - s_idx >= 2 {
                let (n0, s0) = scalars[s_idx];
                let (n1, s1) = scalars[s_idx + 1];
                s_idx += 2;
                let wv = self.lower_operand(s0);
                let wv = if n0 { self.neg_operand(wv) } else { wv };
                let z = self.lower_operand(s1);
                let z = if n1 { self.neg_operand(z) } else { z };
                acc = Some(Operand::Val(
                    self.emit(None, Op::Mac {
                        p1: Some(MacTerm::Product(oa, ob)),
                        neg_p1: neg,
                        w: Some(wv),
                        p2: Some(MacTerm::Single(z)),
                        half: false,
                        w_mul_c: false,
                    })[0],
                ));
                fused3 = true;
            }

            // NOTE: a `mac_p1w` Law 17 (`w_mul_c`) fusion of
            // `a*b + Barrier(a2 + b2)` -- the stock class-0x478 fused shape,
            // with the unit-factor C register -- was tried for the k42
            // damping tails and REJECTED: 418/506 sites fell to
            // legalization splits, the +/-1.0 registers pinned live ranges
            // (peak 10 -> 13, 90 spill events), and sec0 regressed
            // 1,643 -> 1,847. Stock's fused 0x478 sites are
            // accumulator-register dataflow (ldf/stf domain), which the
            // RAM-cell port cannot mirror.
            if !fused3 {
                let addend = acc.take().or_else(|| {
                    if s_idx < scalars.len() {
                        let (ns, s) = scalars[s_idx];
                        s_idx += 1;
                        let op = self.lower_operand(s);
                        Some(if ns { self.neg_operand(op) } else { op })
                    } else {
                        None
                    }
                });
                if let Some(c) = addend {
                    acc = Some(Operand::Val(
                        self.emit(None, Op::Mad { mul_a: oa, mul_b: ob, addend: c, sub_prod: neg })[0],
                    ));
                } else {
                    let oa_eff = if neg { self.neg_operand(oa) } else { oa };
                    acc = Some(Operand::Val(self.emit(None, Op::Mul(oa_eff, ob))[0]));
                }
            }
        }

        if acc.is_none() && scalars.len() - s_idx == 2 {
            let ((n0, s0), (n1, s1)) = (scalars[s_idx], scalars[s_idx + 1]);
            if let Some(v) = self.try_abs_add_sub(n0, s0, n1, s1) {
                return v;
            }
        }

        let mut rem: Vec<Operand> = acc.into_iter().collect();
        for &(ns, s) in &scalars[s_idx..] {
            let op = self.lower_operand(s);
            rem.push(if ns { self.neg_operand(op) } else { op });
        }
        while rem.len() >= 3 {
            let (a, b, c) = (rem.remove(0), rem.remove(0), rem.remove(0));
            rem.insert(0, Operand::Val(self.emit(None, Op::Add3(a, b, c))[0]));
        }
        match rem.as_slice() {
            [Operand::Val(v)] => *v,
            [a] => self.emit(None, Op::Mov(*a))[0],
            // NOTE: a mac-ONE form (`mac_p1w2 rD, rX, r1.0, rW`, stock
            // class-0x478 shape) was tried for this 2-sum and REJECTED:
            // k42's sums are fresh lane values, not accumulator registers,
            // so the unit-factor literal's live range + RMW pinning blew
            // register pressure (peak 7 -> 11, 70 spills, sec0 +25).
            [a, b] => self.emit(None, Op::Add(*a, *b))[0],
            _ => unreachable!(),
        }
    }

    fn try_abs_add_sub(&mut self, n0: bool, s0: Sig, n1: bool, s1: Sig) -> Option<ValueId> {
        let check = |neg_abs: bool, abs_s: Sig, neg_y: bool, y_s: Sig, this: &mut Self| -> Option<ValueId> {
            let Expr::Abs(inner) = this.st.exprs[abs_s.0 as usize].kind else { return None };
            if !this.is_fusible(abs_s) { return None; }
            let x = this.lower_val(inner);
            let y = this.lower_operand(y_s);
            let y = if neg_y { this.neg_operand(y) } else { y };
            Some(if neg_abs {
                this.emit(None, Op::SubAbs { x, y })[0]
            } else {
                this.emit(None, Op::AbsAdd(x, y))[0]
            })
        };
        check(n0, s0, n1, s1, self).or_else(|| check(n1, s1, n0, s0, self))
    }

    fn collect_terms(
        &self,
        sig: Sig,
        neg: bool,
        is_root: bool,
        prods: &mut Vec<(bool, Sig, Sig)>,
        scalars: &mut Vec<(bool, Sig)>,
    ) {
        if !is_root && !self.is_fusible(sig) {
            scalars.push((neg, sig));
            return;
        }
        match self.st.exprs[sig.0 as usize].kind {
            Expr::Add(l, r) => {
                self.collect_terms(l, neg, false, prods, scalars);
                self.collect_terms(r, neg, false, prods, scalars);
            }
            Expr::Sub(l, r) => {
                self.collect_terms(l, neg, false, prods, scalars);
                self.collect_terms(r, !neg, false, prods, scalars);
            }
            Expr::Neg(x) => self.collect_terms(x, !neg, false, prods, scalars),
            Expr::Mul(a, b) if !is_root => prods.push((neg, a, b)),
            _ => scalars.push((neg, sig)),
        }
    }
}