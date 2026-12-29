//! MC-101 GLOBAL cell layout: cells whose semantics are shared across DSP
//! segment programs, plus the hardware-contract regions (documentation +
//! census anchors). Segment-private state belongs in each segment's layout
//! table (see `mc-1r1/dsp/k845_comp.rs`); this module is the ONLY place a
//! cross-program cell may be named.
//!
//! Grounded 2026-12-23 by census over all `mc-1r1/dsp` kernels: the only
//! genuinely shared RAM cells are the voice bus pair (read as `in_l/in_r`
//! and written as `yl/yr` by k1, k2, k845), the inter-core `IOMD` windows,
//! the `MXM` bus slots, the `DPC` shuttle/DMA pages, and the Bank-2 channel
//! window. The coefficient page (`0xc0xx`) is a shared *convention* (the poke
//! page), not shared addresses: every segment owns its own offsets inside it.

use crate::ir::MemBank;
use crate::stereo::{Cells, StereoCells};
use crate::system::CoreId;

// =============================================================================
// Inter-Segment & Hardware-Contract Cell Ranges
// =============================================================================

/// Inter-segment voice bus: L/R input pair (each segment's signal source).
pub const VOICE_IN: StereoCells = StereoCells::pair(0x2030);
/// Inter-segment voice bus: L/R output pair.
pub const VOICE_OUT: StereoCells = StereoCells::pair(0x2032);

/// Inter-core IOMD windows (Bank 3, flat addresses).
pub const IOMD0_RANGE: (u16, u16) = (0x6000, 0x60bf); // Stage 2 (DSP 4-5) + DSPM
pub const IOMD1_RANGE: (u16, u16) = (0x60c0, 0x60df); // Stage 1 (DSP 2-3)
pub const IOMD2_RANGE: (u16, u16) = (0x60e0, 0x60ff); // Stage 0 (DSP 0-1)

/// Fixed DAC stereo output slots in IOMD0 (Bank 3).
pub const DAC_OUT_L: u16 = 0x6020;
pub const DAC_OUT_R: u16 = 0x6021;
pub const DAC_OUT: StereoCells = StereoCells::pair(DAC_OUT_L);

/// Inter-stage MXM (Bank 4) audio bus slots shared by DSP0/DSP2 base programs.
pub const MXM_BUS_PASS_IN: u16 = 0x81fc;
pub const MXM_BUS_AUX: u16 = 0x81fd;
pub const MXM_BUS_IN: StereoCells = StereoCells::pair(0x81fe);
pub const MXM_BUS_PASS_OUT: StereoCells = StereoCells::pair(0x85fc);
pub const MXM_BUS_OUT: StereoCells = StereoCells::pair(0x85fe);

/// Bank-5 (`DPC`) compact 2-word `ldb5d`/`ldb5ds` window (`[0xa000 + 16*N + Y]`).
pub const DPC_COMPACT_RANGE: (u16, u16) = (0xa000, 0xa07f);
/// Bank-5 (`DPC`) inter-core shuttle slots used by DSP0/DSP2 base programs.
pub const DPC_SHUTTLE_DST: Cells = Cells::at(0xa400, 4);
pub const DPC_SHUTTLE_SRC: Cells = Cells::at(0xa404, 4);
/// Bank-5 (`DPC`) double-buffered parameter DMA page offsets (relative to Bank 5).
pub const DPC_DMA_PAGE_LOW: u16 = 0x0400;
pub const DPC_DMA_PAGE_HIGH: u16 = 0x0464;
pub const DPC_DMA_PAGE_LEN: u16 = 100;

/// Bank-0 / Bank-1 2-word page-relative direct transfer offset windows.
pub const DT0_PAGE_REL_RANGE: (u16, u16) = (0x0000, 0x01ff);
pub const DT1_PAGE_REL_RANGE: (u16, u16) = (0x0000, 0x01ff);

/// Host parameter poke page (bank 6): each segment names its own tables
/// inside this range; `contains` marks the page for layout audits.
pub const POKE_PAGE: (u16, u16) = (0xc000, 0xc200);

/// Channel DMA window base (tap request traffic; per channel).
pub const CHAN_WINDOW_BASE: u16 = 0x4000;

/// DT readback mirror base (probe tooling convention, `probe_stb2_8a.py`).
pub const DT_MIRROR_BASE: u16 = 0x2700;

/// b2 tail signature cell (cert signature `0x2a000000`).
pub const B2_TAIL_CELL: u16 = 0x2a00;

/// Flat `(start, count)` ranges reserved across MC-101 cores so symbolic
/// allocators in `DspSystem::for_mc101()` never collide with platform/bus slots.
pub const RESERVED_RANGES: &[(u16, u16)] = &[
    (VOICE_IN.base, 2),                         // 0x2030..=0x2031
    (VOICE_OUT.base, 2),                        // 0x2032..=0x2033
    (MXM_BUS_PASS_IN, 4),                       // 0x81fc..=0x81ff
    (MXM_BUS_PASS_OUT.base, 4),                 // 0x85fc..=0x85ff
    (DPC_SHUTTLE_DST.base, 8),                  // 0xa400..=0xa407
];

/// Allocatable bank offset range `(min_off, max_off)` for a given core and bank.
/// Returns `None` if that bank is unmapped or not general-purpose allocatable on `core`.
pub const fn core_bank_alloc_bounds(core: CoreId, bank: MemBank) -> Option<(u16, u16)> {
    match bank {
        // Bank 0 (DT0) & Bank 1 (DT1): 8,192 words per core (0x0000..=0x1fff).
        MemBank::Bank0 | MemBank::Bank1 => Some((0x0000, 0x1fff)),
        // Bank 2 (async delay-tap buffer) & Bank 3 (IOMD bus): never auto-allocated here.
        MemBank::Bank2 | MemBank::Bank3 => None,
        // Bank 4 (MXM): DSP0..3 full 13-bit aperture; DSP4..5 bits 12..11 alias to
        // 0x0000..=0x03ff (offset & 0x0400 is unmapped); DSP6 is open-bus.
        MemBank::Bank4 => match core {
            CoreId::Dsp0 | CoreId::Dsp1 | CoreId::Dsp2 | CoreId::Dsp3 => Some((0x0000, 0x1fff)),
            CoreId::Dsp4 | CoreId::Dsp5 => Some((0x0000, 0x03ff)),
            CoreId::Dsp6 => None,
        },
        // Bank 5 (DPC) & Bank 6 (ENV): 8,192 words per core.
        MemBank::Bank5 | MemBank::Bank6 => Some((0x0000, 0x1fff)),
        // Bank 7 (DSPM internal state): DSP6 only.
        MemBank::Bank7 => match core {
            CoreId::Dsp6 => Some((0x0000, 0x1fff)),
            _ => None,
        },
    }
}
