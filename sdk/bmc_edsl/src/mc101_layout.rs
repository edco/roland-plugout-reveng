//! MC-101 GLOBAL cell layout: cells whose semantics are shared across DSP
//! segment programs, plus the hardware-contract regions (documentation +
//! census anchors). Segment-private state belongs in each segment's layout
//! table (see `mc-1r1/dsp/k845_comp.rs`); this module is the ONLY place a
//! cross-program cell may be named.
//!
//! Grounded 2026-12-23 by census over all `mc-1r1/dsp` kernels: the only
//! genuinely shared RAM cells are the voice bus pair (read as `in_l/in_r`
//! and written as `yl/yr` by k1, k2, k845). The coefficient page (`0xc0xx`)
//! is a shared *convention* (the poke page), not shared addresses: every
//! segment owns its own offsets inside it. Program words (`0x8xxx`, shared
//! library call targets at `0xa4xx/0xa5xx`) are code layout, not RAM, and
//! are excluded so segment cell-range overlap checks mean RAM state.

use crate::stereo::StereoCells;

/// Inter-segment voice bus: L/R input pair (each segment's signal source).
pub const VOICE_IN: StereoCells = StereoCells::pair(0x2030);
/// Inter-segment voice bus: L/R output pair.
pub const VOICE_OUT: StereoCells = StereoCells::pair(0x2032);

/// Host parameter poke page (bank 6): each segment names its own tables
/// inside this range; `contains` marks the page for layout audits.
pub const POKE_PAGE: (u16, u16) = (0xc000, 0xc200);

/// Channel DMA window base (tap request traffic; per channel).
pub const CHAN_WINDOW_BASE: u16 = 0x4000;

/// DT readback mirror base (probe tooling convention, `probe_stb2_8a.py`).
pub const DT_MIRROR_BASE: u16 = 0x2700;

/// b2 tail signature cell (cert signature `0x2a000000`).
pub const B2_TAIL_CELL: u16 = 0x2a00;
