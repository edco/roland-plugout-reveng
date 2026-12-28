//! Stereo pairs, slot-array views, and layout cell descriptors.
//!
//! Motivation (k42 raw-bundle program, 2026-12-23): the stock bundle stream
//! is stereo ALL THE WAY through — 129/129 `0x8f0b` bundles are the same mac
//! shape instantiated on the L/R channel pair, `f6` ring phases are stereo
//! pointer pairs, and stock's per-bundle density (4.99 units vs our port's
//! 4.03) comes from co-scheduling exactly those pairs. The kernel source
//! should express the pairing ONCE (`s = tree(a[i], b[i])` yields both
//! channels) so lowering/candidate generation can see the pair structure,
//! instead of the `_l`/`_r` duality duplicating every expression tree.
//!
//! This module is pure sugar over the existing IR statement stream:
//! every `StereoSig` op emits the two scalar Ops in L-then-R order, and the
//! views emit exactly the `LoadDirect`/`StoreDirect` statements the
//! hand-written port emitted, at the same addresses. No new IR ops, no
//! scheduler requirements; mono code is unaffected.
//!
//! Pair linkage (co-locate edges into the scheduler) is a follow-up step;
//! the types here carry the structure that step will consume.

use crate::edsl::{Cond, IntoSig, KernelBuilder, Poked, Sig, Slot, with_ctx};
use crate::ir::{HReg, MemAddr, MemBank, MemRef};

// =============================================================================
// Stereo signal pairs
// =============================================================================

/// A pair of `Sig` values, L then R. Arithmetic on `StereoSig` applies the
/// same op per channel (a `T: IntoSig` right-hand side is broadcast), i.e.
/// the scalar expression tree is written once and instantiated twice.
#[must_use = "stereo DSP signal pair is unused; wire it to a store, output, or downstream op"]
#[derive(Copy, Clone, Debug)]
pub struct StereoSig(pub [Sig; 2]);

impl StereoSig {
    pub fn new(l: Sig, r: Sig) -> Self {
        Self([l, r])
    }
    pub fn l(self) -> Sig {
        self.0[0]
    }
    pub fn r(self) -> Sig {
        self.0[1]
    }
    /// Broadcast a mono signal to both channels.
    pub fn splat(v: impl IntoSig) -> Self {
        let s = v.into_sig();
        Self([s, s])
    }
    pub fn round(self) -> Self {
        self.map(|s| s.round())
    }
    pub fn abs(self) -> Self {
        self.map(|s| s.abs())
    }
    pub fn clamp_unit(self) -> Self {
        self.map(|s| s.clamp_unit())
    }
    pub fn clamp(self, lo: impl IntoSig, hi: impl IntoSig) -> Self {
        let (lo, hi) = (lo.into_sig(), hi.into_sig());
        self.map(|s| s.clamp(lo, hi))
    }
    pub fn min(self, other: StereoSig) -> Self {
        zip(self, other, |a, b| a.min(b))
    }
    pub fn max(self, other: StereoSig) -> Self {
        zip(self, other, |a, b| a.max(b))
    }
    pub fn shl(self, n: i8) -> Self {
        self.map(|s| s.shl(n))
    }
    pub fn shr(self, n: i8) -> Self {
        self.map(|s| s.shr(n))
    }
    pub fn wrap(self) -> Self {
        self.map(|s| s.wrap())
    }
    pub fn tri(self) -> Self {
        self.map(|s| s.tri())
    }
    pub fn mod2(self) -> Self {
        self.map(|s| s.mod2())
    }
    pub fn floor(self) -> Self {
        self.map(|s| s.floor())
    }
    pub fn ceil(self) -> Self {
        self.map(|s| s.ceil())
    }
    pub fn sign(self) -> Self {
        self.map(|s| s.sign())
    }
    pub fn div(self, den: StereoSig) -> Self {
        zip(self, den, |a, b| a.div(b))
    }
    /// Stereo linear crossfade `a + t * (b - a)`.
    pub fn lerp(self, b: StereoSig, t: impl IntoSig) -> Self {
        let t = t.into_sig();
        self + (b - self) * t
    }
    /// 2x2 stereo cross-mix/rotation: `(l*diag + r*cross, r*diag + l*cross)`.
    pub fn rot2x2(self, diag: impl IntoSig, cross: impl IntoSig) -> Self {
        self * diag.into_sig() + self.swap() * cross.into_sig()
    }
    /// Per-channel conditional select (`cond ? self : on_false`).
    pub fn select(self, cond: Cond, on_false: StereoSig) -> Self {
        zip(self, on_false, |t, f| crate::edsl::select(cond, t, f))
    }
    /// Per-channel unary op: emit both, record the pair link.
    pub fn map(self, f: impl Fn(Sig) -> Sig) -> Self {
        let l = f(self.0[0]);
        let r = f(self.0[1]);
        with_ctx(|c| c.note_stereo_expr_pair(l.node(), r.node()));
        Self([l, r])
    }
    /// Exchange channels (`pre * g + pre.swap() * x` cross-mix idiom).
    /// Pure handle move: emits nothing, records nothing.
    pub fn swap(self) -> Self {
        Self([self.0[1], self.0[0]])
    }
}

/// Per-channel binary op helper: emits L then R and records the pair link
/// (the two tree roots) for the scheduler's co-locate pass.
fn zip(x: StereoSig, y: StereoSig, f: impl Fn(Sig, Sig) -> Sig) -> StereoSig {
    let l = f(x.0[0], y.0[0]);
    let r = f(x.0[1], y.0[1]);
    with_ctx(|c| c.note_stereo_expr_pair(l.node(), r.node()));
    StereoSig([l, r])
}

impl core::ops::Neg for StereoSig {
    type Output = StereoSig;
    fn neg(self) -> StereoSig {
        self.map(|s| -s)
    }
}

impl core::ops::Add<StereoSig> for StereoSig {
    type Output = StereoSig;
    fn add(self, r: StereoSig) -> StereoSig {
        zip(self, r, |a, b| a + b)
    }
}
impl core::ops::Sub<StereoSig> for StereoSig {
    type Output = StereoSig;
    fn sub(self, r: StereoSig) -> StereoSig {
        zip(self, r, |a, b| a - b)
    }
}
impl core::ops::Mul<StereoSig> for StereoSig {
    type Output = StereoSig;
    fn mul(self, r: StereoSig) -> StereoSig {
        zip(self, r, |a, b| a * b)
    }
}

macro_rules! stereo_scalar_op {
    ($t:ty) => {
        impl core::ops::Add<$t> for StereoSig {
            type Output = StereoSig;
            fn add(self, r: $t) -> StereoSig {
                let r = r.into_sig();
                let l = self.0[0] + r;
                let rr = self.0[1] + r;
                with_ctx(|c| c.note_stereo_expr_pair(l.node(), rr.node()));
                StereoSig([l, rr])
            }
        }
        impl core::ops::Sub<$t> for StereoSig {
            type Output = StereoSig;
            fn sub(self, r: $t) -> StereoSig {
                let r = r.into_sig();
                let l = self.0[0] - r;
                let rr = self.0[1] - r;
                with_ctx(|c| c.note_stereo_expr_pair(l.node(), rr.node()));
                StereoSig([l, rr])
            }
        }
        impl core::ops::Mul<$t> for StereoSig {
            type Output = StereoSig;
            fn mul(self, r: $t) -> StereoSig {
                let r = r.into_sig();
                let l = self.0[0] * r;
                let rr = self.0[1] * r;
                with_ctx(|c| c.note_stereo_expr_pair(l.node(), rr.node()));
                StereoSig([l, rr])
            }
        }
        impl core::ops::Add<StereoSig> for $t {
            type Output = StereoSig;
            fn add(self, r: StereoSig) -> StereoSig {
                let s = self.into_sig();
                let l = s + r.0[0];
                let rr = s + r.0[1];
                with_ctx(|c| c.note_stereo_expr_pair(l.node(), rr.node()));
                StereoSig([l, rr])
            }
        }
        impl core::ops::Sub<StereoSig> for $t {
            type Output = StereoSig;
            fn sub(self, r: StereoSig) -> StereoSig {
                let s = self.into_sig();
                let l = s - r.0[0];
                let rr = s - r.0[1];
                with_ctx(|c| c.note_stereo_expr_pair(l.node(), rr.node()));
                StereoSig([l, rr])
            }
        }
        impl core::ops::Mul<StereoSig> for $t {
            type Output = StereoSig;
            fn mul(self, r: StereoSig) -> StereoSig {
                let s = self.into_sig();
                let l = s * r.0[0];
                let rr = s * r.0[1];
                with_ctx(|c| c.note_stereo_expr_pair(l.node(), rr.node()));
                StereoSig([l, rr])
            }
        }
    };
}
stereo_scalar_op!(Sig);
stereo_scalar_op!(Poked);
stereo_scalar_op!(f64);

// =============================================================================
// Layout cell descriptors (const-constructible: segment/global layout tables)
// =============================================================================

/// A mono run of `len` fixed cells starting at flat address `base`.
#[derive(Copy, Clone, Debug)]
pub struct Cells {
    pub base: u16,
    pub len: u16,
}
impl Cells {
    pub const fn at(base: u16, len: u16) -> Self {
        Self { base, len }
    }
}

/// A stereo cell pair run: element `i` lives at L = `base + elem_stride*i`
/// and R = `base + elem_stride*i + stride`, `len` elements per channel.
/// The stock MC-101 convention `stride = len, elem_stride = 1` (block form:
/// L run then R run, e.g. the 16-channel bus at `0x2520`/`0x2530`, the
/// biquad state at `0x0089..0x008c` / `0x008d..0x0090`) is the `at`
/// constructor; coefficient tables interleave wider (e.g. `0xc127`/`0xc147`,
/// stride 32) and must use `with_stride` so the layout table stays truthful.
/// Fully interleaved pair runs (L,R,L,R... = the seg1458 tap/delay idiom,
/// e.g. taps `0x03ac..0x03b7`, tank delay `0x402a + 0x0a*b`) use
/// `interleaved` (`elem_stride = 2, stride = 1`).
#[derive(Copy, Clone, Debug)]
pub struct StereoCells {
    pub base: u16,
    pub len: u16,
    pub stride: u16,
    /// Distance between consecutive element pairs (L-side run pitch).
    pub elem_stride: u16,
    /// R-side run pitch; equals `elem_stride` in every classic form, and
    /// only `split` runs (separate L/R bases, e.g. the seg42 resonator
    /// state in `Bank0[b0 + 10i]` / `Bank1[b1 + 12i]`) diverge.
    pub r_stride: u16,
}
impl StereoCells {
    pub const fn at(base: u16, len: u16) -> Self {
        Self { base, len, stride: len, elem_stride: 1, r_stride: 1 }
    }
    pub const fn with_stride(base: u16, len: u16, stride: u16) -> Self {
        Self { base, len, stride, elem_stride: 1, r_stride: 1 }
    }
    /// Interleaved run of `len` L/R pairs: L at `base + 2i`, R at `base + 2i + 1`.
    pub const fn interleaved(base: u16, len: u16) -> Self {
        Self { base, len, stride: 1, elem_stride: 2, r_stride: 2 }
    }
    /// Stereo cell pairs with no per-channel run (single L/R cell pair).
    pub const fn pair(base: u16) -> Self {
        Self { base, len: 1, stride: 1, elem_stride: 1, r_stride: 1 }
    }
    /// Split-bank pair run: L at `l_base + l_stride*i`, R at
    /// `r_base + r_stride*i` (the seg42 resonator idiom: state runs live
    /// in different banks with different pitches).
    pub const fn split(
        l_base: u16,
        r_base: u16,
        len: u16,
        l_stride: u16,
        r_stride: u16,
    ) -> Self {
        Self { base: l_base, len, stride: r_base - l_base, elem_stride: l_stride, r_stride }
    }
}

/// A parameter table: `len` cells at `base`, indexed with the stock modulo
/// fold `base + i % len` (the `c1b5 + i % 8` coefficient-table idiom).
#[derive(Copy, Clone, Debug)]
pub struct ParamsCells {
    pub base: u16,
    pub len: u16,
}
impl ParamsCells {
    pub const fn at(base: u16, len: u16) -> Self {
        Self { base, len }
    }
}

/// A modulo-folded parameter table in PLACEMENT-NEUTRAL form: the fold
/// `base + i % len` lives on the descriptor (not at the call site), and the
/// slot load is emitted at the call site — unlike `ParamsView`, which
/// pre-emits all loads at construction. For kernels whose coefficient-load
/// placement is scheduler-tuned (seg42), this is the fold idiom to name.
#[derive(Copy, Clone, Debug)]
pub struct FoldCells {
    pub base: u16,
    pub len: u16,
}
impl FoldCells {
    pub const fn at(base: u16, len: u16) -> Self {
        Self { base, len }
    }
    /// Flat address of folded element `i`.
    pub const fn addr(self, i: u16) -> u16 {
        self.base + i % self.len
    }
}

// =============================================================================
// Emitter views (construct via `KernelBuilder` methods / `k.view*`)
// =============================================================================

fn slot_at(flat: u16) -> Slot {
    Slot::from_ref(MemRef::Fixed(MemAddr::from_flat(flat)))
}

/// Emitter view of a [`Cells`] run: `v[i]` loads, `v.set(i, s)` stores.
#[derive(Copy, Clone, Debug)]
pub struct CellsView {
    pub desc: Cells,
}

/// Emitter view of a [`StereoCells`] pair: `v[i]` emits the L load then the
/// R load (matching the hand-written `_l`/`_r` statement order), `v.set`
/// stores L then R.
#[derive(Copy, Clone, Debug)]
pub struct StereoView {
    pub desc: StereoCells,
}

/// Emitter view of a [`ParamsCells`] table: `v[i]` == `slot(base + i % len)`.
/// All table loads are PRE-EMITTED at view construction (sound because the
/// poke page is write-never; `BuilderState::check_params_write_never`
/// enforces that contract at build time), which is what lets `Index` hand
/// out `&Sig` references into owned storage.
#[derive(Clone, Debug)]
pub struct ParamsView {
    pub desc: ParamsCells,
    pub(crate) loads: Vec<Sig>,
}

impl CellsView {
    fn slot(self, i: u16) -> Slot {
        assert!(i < self.desc.len, "CellsView index {i} out of bounds {}", self.desc.len);
        slot_at(self.desc.base + i)
    }
    pub fn get(self, i: u16) -> Sig {
        self.slot(i).get()
    }
    pub fn set(self, i: u16, v: impl IntoSig) {
        self.slot(i).set(v)
    }
    pub fn set_if(self, cond: Cond, i: u16, v: impl IntoSig) {
        self.slot(i).set_if(cond, v)
    }
}

impl StereoView {
    fn slot_ch(self, ch: usize, i: u16) -> Slot {
        assert!(i < self.desc.len, "StereoView index {i} out of bounds {}", self.desc.len);
        let off = if ch == 0 {
            self.desc.elem_stride * i
        } else {
            self.desc.stride + self.desc.r_stride * i
        };
        slot_at(self.desc.base + off)
    }
    pub fn get(self, i: u16) -> StereoSig {
        // The two `Slot::get` calls emit exactly two statements at the
        // watermark and `a + 1`; record the pair for co-locate scheduling.
        let (blk, a) = with_ctx(|c| c.stereo_watermark());
        let l = self.slot_ch(0, i).get();
        let r = self.slot_ch(1, i).get();
        with_ctx(|c| c.note_stereo_stmt_pair(blk, a, a + 1));
        StereoSig([l, r])
    }
    pub fn set(self, i: u16, v: StereoSig) {
        let (blk, a) = with_ctx(|c| c.stereo_watermark());
        self.slot_ch(0, i).set(v.l());
        self.slot_ch(1, i).set(v.r());
        with_ctx(|c| c.note_stereo_stmt_pair(blk, a, a + 1));
    }
    pub fn set_if(self, cond: Cond, i: u16, v: StereoSig) {
        let (blk, a) = with_ctx(|c| c.stereo_watermark());
        self.slot_ch(0, i).set_if(cond, v.l());
        self.slot_ch(1, i).set_if(cond, v.r());
        with_ctx(|c| c.note_stereo_stmt_pair(blk, a, a + 1));
    }
    pub fn set_l(self, i: u16, v: impl IntoSig) {
        self.slot_ch(0, i).set(v)
    }
    pub fn set_r(self, i: u16, v: impl IntoSig) {
        self.slot_ch(1, i).set(v)
    }
}

impl ParamsView {
    pub fn get(&self, i: u16) -> Sig {
        self.loads[(i % self.desc.len) as usize]
    }
}

impl core::ops::Index<u16> for ParamsView {
    type Output = Sig;
    fn index(&self, i: u16) -> &Sig {
        &self.loads[(i % self.desc.len) as usize]
    }
}

// NOTE: `IndexMut` is deliberately NOT implemented for emitting views (the
// assignment place must pre-exist; a view produces ephemeral Sigs, and the
// store must be emitted AT the statement point -> `.set(i, v)`). `Index` IS
// implemented for `ParamsView` (pre-emitted, write-never-enforced) because
// it can return `&Sig` into owned storage; emitting views (Cells/Stereo)
// keep `.get(i)` so the load stays at its program point.

// =============================================================================
// Non-emitting address set helpers (layout audit / overlap checks / census)
// =============================================================================

impl Cells {
    pub fn contains(self, flat: u16) -> bool {
        self.base <= flat && flat - self.base < self.len
    }
}
impl StereoCells {
    pub fn contains(self, flat: u16) -> bool {
        self.contains_l(flat) || self.contains_r(flat)
    }
    pub fn l_at(self, i: u16) -> u16 {
        self.base + self.elem_stride * i
    }
    pub fn r_at(self, i: u16) -> u16 {
        self.base + self.stride + self.r_stride * i
    }
    pub fn contains_l(self, flat: u16) -> bool {
        self.len > 0 && flat >= self.base && {
            let d = flat - self.base;
            d % self.elem_stride == 0 && d / self.elem_stride < self.len
        }
    }
    pub fn contains_r(self, flat: u16) -> bool {
        let rb = self.base + self.stride;
        self.len > 0 && flat >= rb && {
            let d = flat - rb;
            d % self.r_stride == 0 && d / self.r_stride < self.len
        }
    }
}
impl ParamsCells {
    pub fn contains(self, flat: u16) -> bool {
        self.base <= flat && flat - self.base < self.len
    }
}

// =============================================================================
// Indexed buffer views (auto-select 4-bit compact vs 10-bit ldf/stf)
// =============================================================================

/// Mono view over `bank[hreg + offset]`, auto-selecting compact 4-bit indexed
/// ops (`offset < 16`) vs 10-bit `ldf`/`stf` (`offset < 1024`, Law 27).
#[derive(Copy, Clone, Debug)]
pub struct IndexedView {
    pub bank: MemBank,
    pub hreg: HReg,
    pub base_offset: u16,
}

impl IndexedView {
    pub const fn new(bank: MemBank, hreg: HReg, base_offset: u16) -> Self {
        Self { bank, hreg, base_offset }
    }
    pub fn get(self, k: &mut KernelBuilder, i: u16) -> Sig {
        let off = self.base_offset + i;
        if off < 16 {
            k.load_indexed(self.bank, self.hreg, off as u8)
        } else {
            k.load_indexed10(self.bank, self.hreg, off)
        }
    }
    pub fn set(self, k: &mut KernelBuilder, i: u16, v: impl IntoSig) {
        let off = self.base_offset + i;
        if off < 16 {
            k.store_indexed(self.bank, self.hreg, off as u8, v)
        } else {
            k.store_indexed10(self.bank, self.hreg, off, v)
        }
    }
}

/// Stereo pair view over two indexed banks (e.g. `Bank0[h6 + i]` L and
/// `Bank1[h6 + i + r_offset]` R), auto-selecting 4-bit vs 10-bit indexed ops.
#[derive(Copy, Clone, Debug)]
pub struct StereoIndexedView {
    pub l: IndexedView,
    pub r: IndexedView,
}

impl StereoIndexedView {
    pub const fn new(
        l_bank: MemBank,
        r_bank: MemBank,
        hreg: HReg,
        l_offset: u16,
        r_offset: u16,
    ) -> Self {
        Self {
            l: IndexedView::new(l_bank, hreg, l_offset),
            r: IndexedView::new(r_bank, hreg, r_offset),
        }
    }
    pub fn get(self, k: &mut KernelBuilder, i: u16) -> StereoSig {
        let l = self.l.get(k, i);
        let r = self.r.get(k, i);
        StereoSig::new(l, r)
    }
    pub fn set(self, k: &mut KernelBuilder, i: u16, v: StereoSig) {
        self.l.set(k, i, v.l());
        self.r.set(k, i, v.r());
    }
}

// =============================================================================
// MemRef-parameterized relocatable views (Fixed or Sym)
// =============================================================================

fn offset_mem_ref(base: MemRef, delta: u16) -> MemRef {
    match base {
        MemRef::Fixed(a) => MemRef::Fixed(MemAddr {
            bank: a.bank,
            offset: a.offset + delta,
        }),
        MemRef::Sym { id, elem } => MemRef::Sym {
            id,
            elem: elem + delta,
        },
    }
}

/// Relocatable mono view backed by a [`MemRef`] (`Fixed` or `Sym`).
#[derive(Copy, Clone, Debug)]
pub struct RelocCellsView {
    pub base: MemRef,
    pub len: u16,
}

impl RelocCellsView {
    pub const fn new(base: MemRef, len: u16) -> Self {
        Self { base, len }
    }
    fn slot(self, i: u16) -> Slot {
        assert!(i < self.len, "RelocCellsView index {i} out of bounds {}", self.len);
        Slot::from_ref(offset_mem_ref(self.base, i))
    }
    pub fn get(self, i: u16) -> Sig {
        self.slot(i).get()
    }
    pub fn set(self, i: u16, v: impl IntoSig) {
        self.slot(i).set(v)
    }
    pub fn set_if(self, cond: Cond, i: u16, v: impl IntoSig) {
        self.slot(i).set_if(cond, v)
    }
}

/// Relocatable stereo view backed by L/R [`MemRef`] bases (`Fixed` or `Sym`),
/// preserving `STEREO_COLOCATE_TAG` pair annotations.
#[derive(Copy, Clone, Debug)]
pub struct RelocStereoView {
    pub base_l: MemRef,
    pub base_r: MemRef,
    pub len: u16,
    pub l_stride: u16,
    pub r_stride: u16,
}

impl RelocStereoView {
    pub const fn new(base_l: MemRef, base_r: MemRef, len: u16) -> Self {
        Self { base_l, base_r, len, l_stride: 1, r_stride: 1 }
    }
    pub const fn with_strides(
        base_l: MemRef,
        base_r: MemRef,
        len: u16,
        l_stride: u16,
        r_stride: u16,
    ) -> Self {
        Self { base_l, base_r, len, l_stride, r_stride }
    }
    fn slot_ch(self, ch: usize, i: u16) -> Slot {
        assert!(i < self.len, "RelocStereoView index {i} out of bounds {}", self.len);
        let r = if ch == 0 {
            offset_mem_ref(self.base_l, self.l_stride * i)
        } else {
            offset_mem_ref(self.base_r, self.r_stride * i)
        };
        Slot::from_ref(r)
    }
    pub fn get(self, i: u16) -> StereoSig {
        let (blk, a) = with_ctx(|c| c.stereo_watermark());
        let l = self.slot_ch(0, i).get();
        let r = self.slot_ch(1, i).get();
        with_ctx(|c| c.note_stereo_stmt_pair(blk, a, a + 1));
        StereoSig([l, r])
    }
    pub fn set(self, i: u16, v: StereoSig) {
        let (blk, a) = with_ctx(|c| c.stereo_watermark());
        self.slot_ch(0, i).set(v.l());
        self.slot_ch(1, i).set(v.r());
        with_ctx(|c| c.note_stereo_stmt_pair(blk, a, a + 1));
    }
    pub fn set_if(self, cond: Cond, i: u16, v: StereoSig) {
        let (blk, a) = with_ctx(|c| c.stereo_watermark());
        self.slot_ch(0, i).set_if(cond, v.l());
        self.slot_ch(1, i).set_if(cond, v.r());
        with_ctx(|c| c.note_stereo_stmt_pair(blk, a, a + 1));
    }
    pub fn set_l(self, i: u16, v: impl IntoSig) {
        self.slot_ch(0, i).set(v)
    }
    pub fn set_r(self, i: u16, v: impl IntoSig) {
        self.slot_ch(1, i).set(v)
    }
}

/// Relocatable write-never parameter table backed by a [`MemRef`] (`Fixed` or `Sym`).
#[derive(Clone, Debug)]
pub struct RelocParamsView {
    pub base: MemRef,
    pub len: u16,
    loads: Vec<Sig>,
}

impl RelocParamsView {
    pub fn new(base: MemRef, len: u16) -> Self {
        let loads = (0..len)
            .map(|i| Slot::from_ref(offset_mem_ref(base, i)).get())
            .collect();
        Self { base, len, loads }
    }
    pub fn get(&self, i: u16) -> Sig {
        self.loads[(i % self.len) as usize]
    }
}

impl core::ops::Index<u16> for RelocParamsView {
    type Output = Sig;
    fn index(&self, i: u16) -> &Sig {
        &self.loads[(i % self.len) as usize]
    }
}
