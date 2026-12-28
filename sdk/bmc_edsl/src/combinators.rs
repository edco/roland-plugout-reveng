//! Standalone, zero-overhead reusable DSP combinators over `bmc_edsl` types.
//!
//! Every combinator in this module is pure sugar over [`Sig`], [`StereoSig`],
//! [`Slot`], [`CellsView`], [`StereoView`], [`IndexedView`], and
//! [`StereoIndexedView`], lowering to the exact same BMC-IR instruction stream
//! as the equivalent hand-written `bmc_edsl` expressions.

use crate::edsl::{BiquadCoeffs, Cond, IntoSig, KernelBuilder, Sig, Slot};
use crate::stereo::{
    Cells, CellsView, IndexedView, StereoCells, StereoIndexedView, StereoSig, StereoView,
};

// =============================================================================
// Arithmetic Combinators (`dot2`, `sum`, `sum_stereo`)
// =============================================================================

/// 2-term dot product `a0 * b0 + a1 * b1`.
///
/// Lowers directly to a single dual-product `Op::Mac` with zero overhead.
#[inline]
pub fn dot2(
    a0: impl IntoSig,
    b0: impl IntoSig,
    a1: impl IntoSig,
    b1: impl IntoSig,
) -> Sig {
    a0.into_sig() * b0.into_sig() + a1.into_sig() * b1.into_sig()
}

/// Stereo 2-term dot product `a0 * b0 + a1 * b1` (per-channel).
#[inline]
pub fn dot2_stereo(
    a0: StereoSig,
    b0: impl IntoSig,
    a1: StereoSig,
    b1: impl IntoSig,
) -> StereoSig {
    a0 * b0.into_sig() + a1 * b1.into_sig()
}

/// Sum a slice of signals (`[] -> 0`, `[a] -> a`, `[a, b] -> a + b`, ...).
///
/// Leaves all additions in a single unfused expression chain so the eDSL
/// lowerer flattens every 3-term group into `Op::Add3` (`sum8`/`add3`/`add3r`).
#[inline]
pub fn sum(vals: &[Sig]) -> Sig {
    match vals {
        [] => Sig::ZERO,
        [only] => *only,
        [first, rest @ ..] => rest.iter().copied().fold(*first, |acc, x| acc + x),
    }
}

/// Sum a slice of stereo signals (`[] -> (0, 0)`, `[a] -> a`, ...).
#[inline]
pub fn sum_stereo(vals: &[StereoSig]) -> StereoSig {
    match vals {
        [] => StereoSig::splat(Sig::ZERO),
        [only] => *only,
        [first, rest @ ..] => rest.iter().copied().fold(*first, |acc, x| acc + x),
    }
}

// =============================================================================
// One-Pole Lowpass / Smoother (Mono & Stereo)
// =============================================================================

/// Stateless mono one-pole step: `prev + (x - prev) * coeff`.
#[inline]
pub fn one_pole(x: impl IntoSig, prev: impl IntoSig, coeff: impl IntoSig) -> Sig {
    let prev = prev.into_sig();
    prev + (x.into_sig() - prev) * coeff.into_sig()
}

/// Stateless stereo one-pole step: `prev + (x - prev) * coeff`.
#[inline]
pub fn one_pole_stereo(x: StereoSig, prev: StereoSig, coeff: impl IntoSig) -> StereoSig {
    prev + (x - prev) * coeff.into_sig()
}

/// Stateful mono one-pole smoother backed by a single [`Slot`].
#[derive(Copy, Clone, Debug)]
pub struct OnePole {
    pub state: Slot,
}

impl OnePole {
    pub const fn new(state: Slot) -> Self {
        Self { state }
    }

    pub fn at(k: &mut KernelBuilder, flat_addr: u16) -> Self {
        Self { state: k.slot(flat_addr) }
    }

    pub fn alloc(k: &mut KernelBuilder, name: &str) -> Self {
        Self { state: k.state(name) }
    }

    #[inline]
    pub fn step(&self, x: impl IntoSig, coeff: impl IntoSig) -> Sig {
        let y = one_pole(x, self.state.get(), coeff);
        self.state.set(y);
        y
    }
}

/// Stateful stereo one-pole smoother backed by element `index` of a [`StereoView`].
#[derive(Copy, Clone, Debug)]
pub struct StereoOnePole {
    pub view: StereoView,
    pub index: u16,
}

impl StereoOnePole {
    pub const fn new(view: StereoView, index: u16) -> Self {
        Self { view, index }
    }

    pub fn pair_at(k: &mut KernelBuilder, base: u16) -> Self {
        Self {
            view: k.view_stereo(StereoCells::pair(base)),
            index: 0,
        }
    }

    #[inline]
    pub fn step(&self, x: StereoSig, coeff: impl IntoSig) -> StereoSig {
        let y = one_pole_stereo(x, self.view.get(self.index), coeff);
        self.view.set(self.index, y);
        y
    }
}

// =============================================================================
// Delay Lines (Direct & Indexed, Mono & Stereo)
// =============================================================================

/// Lightweight mono delay-line handle over a fixed [`CellsView`].
#[derive(Copy, Clone, Debug)]
pub struct DelayLine {
    pub view: CellsView,
}

impl DelayLine {
    pub const fn new(view: CellsView) -> Self {
        Self { view }
    }

    pub fn at(k: &mut KernelBuilder, base: u16, len: u16) -> Self {
        Self { view: k.view(Cells::at(base, len)) }
    }

    #[inline]
    pub fn len(self) -> u16 {
        self.view.desc.len
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.view.desc.len == 0
    }

    #[inline]
    pub fn read(self, tap: u16) -> Sig {
        self.view.get(tap)
    }

    #[inline]
    pub fn write(self, tap: u16, val: impl IntoSig) {
        self.view.set(tap, val);
    }

    #[inline]
    pub fn write_if(self, cond: Cond, tap: u16, val: impl IntoSig) {
        self.view.set_if(cond, tap, val);
    }
}

/// Lightweight stereo delay-line handle over a fixed [`StereoView`].
#[derive(Copy, Clone, Debug)]
pub struct StereoDelayLine {
    pub view: StereoView,
}

impl StereoDelayLine {
    pub const fn new(view: StereoView) -> Self {
        Self { view }
    }

    pub fn at(k: &mut KernelBuilder, base: u16, len: u16) -> Self {
        Self { view: k.view_stereo(StereoCells::at(base, len)) }
    }

    pub fn interleaved(k: &mut KernelBuilder, base: u16, len: u16) -> Self {
        Self { view: k.view_stereo(StereoCells::interleaved(base, len)) }
    }

    #[inline]
    pub fn len(self) -> u16 {
        self.view.desc.len
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.view.desc.len == 0
    }

    #[inline]
    pub fn read(self, tap: u16) -> StereoSig {
        self.view.get(tap)
    }

    #[inline]
    pub fn write(self, tap: u16, val: StereoSig) {
        self.view.set(tap, val);
    }

    #[inline]
    pub fn write_if(self, cond: Cond, tap: u16, val: StereoSig) {
        self.view.set_if(cond, tap, val);
    }
}

/// Lightweight mono delay-line handle over an `h4..h7`-indexed [`IndexedView`].
#[derive(Copy, Clone, Debug)]
pub struct IndexedDelayLine {
    pub view: IndexedView,
}

impl IndexedDelayLine {
    pub const fn new(view: IndexedView) -> Self {
        Self { view }
    }

    #[inline]
    pub fn read(self, k: &mut KernelBuilder, tap: u16) -> Sig {
        self.view.get(k, tap)
    }

    #[inline]
    pub fn write(self, k: &mut KernelBuilder, tap: u16, val: impl IntoSig) {
        self.view.set(k, tap, val);
    }
}

/// Lightweight stereo delay-line handle over an `h4..h7`-indexed [`StereoIndexedView`].
#[derive(Copy, Clone, Debug)]
pub struct StereoIndexedDelayLine {
    pub view: StereoIndexedView,
}

impl StereoIndexedDelayLine {
    pub const fn new(view: StereoIndexedView) -> Self {
        Self { view }
    }

    #[inline]
    pub fn read(self, k: &mut KernelBuilder, tap: u16) -> StereoSig {
        self.view.get(k, tap)
    }

    #[inline]
    pub fn write(self, k: &mut KernelBuilder, tap: u16, val: StereoSig) {
        self.view.set(k, tap, val);
    }
}

// =============================================================================
// Schroeder Allpass (Mono & Stereo)
// =============================================================================

/// Stateless mono Schroeder allpass section:
///
/// - `write = x + tap * gain` (value to write into the delay line)
/// - `out   = tap - write * gain` (allpass output)
///
/// Returns `(out, write)`.
#[inline]
pub fn schroeder_allpass(
    x: impl IntoSig,
    tap: impl IntoSig,
    gain: impl IntoSig,
) -> (Sig, Sig) {
    let tap = tap.into_sig();
    let g = gain.into_sig();
    let write = x.into_sig() + tap * g;
    let out = tap - write * g;
    (out, write)
}

/// Stateless stereo Schroeder allpass section:
///
/// - `write = x + tap * gain`
/// - `out   = tap - write * gain`
///
/// Returns `(out, write)`.
#[inline]
pub fn schroeder_allpass_stereo(
    x: StereoSig,
    tap: StereoSig,
    gain: impl IntoSig,
) -> (StereoSig, StereoSig) {
    let g = gain.into_sig();
    let write = x + tap * g;
    let out = tap - write * g;
    (out, write)
}

/// Stateful mono Schroeder allpass over a [`DelayLine`].
#[derive(Copy, Clone, Debug)]
pub struct Allpass {
    pub delay: DelayLine,
}

impl Allpass {
    pub const fn new(delay: DelayLine) -> Self {
        Self { delay }
    }

    /// Read `tap_idx`, compute the Schroeder allpass with `gain`, write back to
    /// `write_idx`, and return the allpass output.
    #[inline]
    pub fn step(
        &self,
        x: impl IntoSig,
        tap_idx: u16,
        write_idx: u16,
        gain: impl IntoSig,
    ) -> Sig {
        let tap = self.delay.read(tap_idx);
        let (out, write) = schroeder_allpass(x, tap, gain);
        self.delay.write(write_idx, write);
        out
    }
}

/// Stateful stereo Schroeder allpass over a [`StereoDelayLine`].
#[derive(Copy, Clone, Debug)]
pub struct StereoAllpass {
    pub delay: StereoDelayLine,
}

impl StereoAllpass {
    pub const fn new(delay: StereoDelayLine) -> Self {
        Self { delay }
    }

    /// Read `tap_idx`, compute the stereo Schroeder allpass with `gain`, write
    /// back to `write_idx`, and return the stereo allpass output.
    #[inline]
    pub fn step(
        &self,
        x: StereoSig,
        tap_idx: u16,
        write_idx: u16,
        gain: impl IntoSig,
    ) -> StereoSig {
        let tap = self.delay.read(tap_idx);
        let (out, write) = schroeder_allpass_stereo(x, tap, gain);
        self.delay.write(write_idx, write);
        out
    }
}

// =============================================================================
// Stereo Biquad (Direct-Form I & Transposed Direct-Form II)
// =============================================================================

/// Shared mono biquad coefficients (`b0, b1, b2`, `a1, a2`) for [`StereoBiquad`].
///
/// Accepts any signal source (`ParamsView`, `Poked`, immediates, or computed `Sig`s).
#[derive(Copy, Clone, Debug)]
pub struct StereoBiquadCoeffs {
    pub b: [Sig; 3],
    pub a: [Sig; 2],
}

impl StereoBiquadCoeffs {
    pub fn new(b: [impl IntoSig; 3], a: [impl IntoSig; 2]) -> Self {
        let [b0, b1, b2] = b;
        let [a1, a2] = a;
        Self {
            b: [b0.into_sig(), b1.into_sig(), b2.into_sig()],
            a: [a1.into_sig(), a2.into_sig()],
        }
    }

    pub fn from_poked(c: &BiquadCoeffs) -> Self {
        Self {
            b: [c.b[0].into_sig(), c.b[1].into_sig(), c.b[2].into_sig()],
            a: [c.a[0].into_sig(), c.a[1].into_sig()],
        }
    }
}

/// Stereo biquad filter state backed by a [`StereoView`] starting at `base_idx`.
///
/// - [`step_df1`](Self::step_df1) uses 4 stereo state pairs: `[x1, x2, y1, y2]`.
/// - [`step_df2t`](Self::step_df2t) uses 2 stereo state pairs: `[s1, s2]`.
#[derive(Copy, Clone, Debug)]
pub struct StereoBiquad {
    pub state: StereoView,
    pub base_idx: u16,
}

impl StereoBiquad {
    pub const fn new(state: StereoView) -> Self {
        Self { state, base_idx: 0 }
    }

    pub const fn at_offset(state: StereoView, base_idx: u16) -> Self {
        Self { state, base_idx }
    }

    /// Direct-Form I stereo biquad step:
    /// `y = b0*x + b1*x1 + b2*x2 + a1*y1 + a2*y2`.
    #[inline]
    pub fn step_df1(&self, x: StereoSig, c: &StereoBiquadCoeffs) -> StereoSig {
        let i = self.base_idx;
        let x1 = self.state.get(i);
        let x2 = self.state.get(i + 1);
        let y1 = self.state.get(i + 2);
        let y2 = self.state.get(i + 3);
        let y = x * c.b[0] + x1 * c.b[1] + x2 * c.b[2] + y1 * c.a[0] + y2 * c.a[1];
        self.state.set(i + 1, x1);
        self.state.set(i, x);
        self.state.set(i + 3, y1);
        self.state.set(i + 2, y);
        y
    }

    /// Transposed Direct-Form II stereo biquad step:
    ///
    /// - `y  = b0*x + s1`
    /// - `s1 = b1*x + a1*y + s2`
    /// - `s2 = b2*x + a2*y`
    #[inline]
    pub fn step_df2t(&self, x: StereoSig, c: &StereoBiquadCoeffs) -> StereoSig {
        let i = self.base_idx;
        let s1 = self.state.get(i);
        let s2 = self.state.get(i + 1);
        let y = x * c.b[0] + s1;
        let next_s1 = x * c.b[1] + y * c.a[0] + s2;
        let next_s2 = x * c.b[2] + y * c.a[1];
        self.state.set(i, next_s1);
        self.state.set(i + 1, next_s2);
        y
    }
}
