use std::collections::{BTreeMap, BTreeSet};
use serde::Serialize;

use crate::bridge::{
    BridgeAction, BridgeSpec, InputBind, LoweringPolicy, OpAttrs, OpKind, OpMapping, OutputBind,
    TermShape, VariantRule,
};
use crate::bridge_validate::{IsaDoc, IsaFamily, IsaVariant, ValidatedIsa};
use crate::ir::{
    Block, BlockId, CallTarget, CondCode, CondPred, FlagGroup, Inst, InstId, JumpTarget, Kernel,
    MacTerm, MemAddr, MemBank, MemRef, Op, Operand, PokedDecl, Terminator, ValueId,
};
use crate::numfmt::{DspWord, ImmWidth};

// =============================================================================
// 1. JSON Schema Matching `sched/cpsat_sched.py`
// =============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct BlockProblemJson {
    pub name: String,
    pub num_values: u32,
    pub insts: Vec<InstNodeJson>,
    pub deps: Vec<DepEdgeJson>,
    pub live_in: Vec<u32>,
    pub live_out: Vec<u32>,
    pub pinned_regs: BTreeMap<u32, u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forbidden_regs: Vec<u8>,
    pub stock_cycles: Option<u32>,
    /// True when the block's IR schedules real ops in the bundle IMMEDIATELY
    /// after a `jmp_abs`/`ret` control bundle (delay-slot fill, hardware law:
    /// the bundle after a taken jump/ret executes before the transfer).
    /// `emit_asm` then suppresses the synthesized delay-slot NOP for such
    /// blocks; only kernels that place ops after a control op opt in.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fill_delay_slots: bool,
    /// Cross-block SSA block-parameter bindings `(arg_val_id, target_param_val_id)`
    /// materialized as tail `Op::Mov` copies so `schedule_kernel_blocks` keeps
    /// every incoming arm of a merge block (e.g. `branch_val`) in one register.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub param_binds: Vec<(u32, u32)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct InstNodeJson {
    pub inst_id: u32,
    pub inputs: Vec<u32>,
    pub outputs: Vec<u32>,
    pub candidates: Vec<CandidateJson>,
    pub cond_cc: Option<u8>,
    pub cond_negate: bool,
    pub mem_bank: Option<u8>,
    pub mem_is_write: bool,
    pub mul_units: u8,
    pub origin_bundle: Option<u32>,
    pub origin_regs: BTreeMap<u32, u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub clobber_regs: Vec<u8>,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CallTargetJson {
    Sym { name: String },
    Abs { addr: u16 },
}

impl From<&CallTarget> for CallTargetJson {
    fn from(t: &CallTarget) -> Self {
        match t {
            CallTarget::Sym(name) => Self::Sym { name: name.clone() },
            CallTarget::Abs(addr) => Self::Abs { addr: *addr },
        }
    }
}

/// Per-instruction operand payload consumed by `sched/emit_asm.py`.
#[derive(Clone, Debug, Serialize)]
pub struct InstMetaJson {
    pub family: String,
    pub in_neg: Vec<bool>,
    pub ref_addr: Option<u16>,
    pub imms: Vec<ImmMetaJson>,
    pub numbers: BTreeMap<String, i32>,
    pub hreg: Option<u8>,
    pub cond_negate: bool,
    pub jump_target_block: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_target: Option<CallTargetJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_false_target: Option<CallTargetJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_cond_cc: Option<u8>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ImmMetaJson {
    pub field: String,
    pub raw: u32,
    pub bits: u8,
    pub poked_id: Option<u32>,
    pub poked_name: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub enum SpillKind {
    Rematerialized,
    Spilled { scratch_flat_addr: u16 },
    ShadowSpilled,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpillEvent {
    pub value_id: u32,
    pub at_inst_id: u32,
    pub peak_live_before: usize,
    pub live_set: Vec<u32>,
    pub kind: SpillKind,
}

#[derive(Clone, Debug, Serialize)]
pub struct SpillReport {
    pub block: u32,
    pub initial_peak_live: usize,
    pub final_peak_live: usize,
    pub events: Vec<SpillEvent>,
}

/// Complete scheduler + emitter bundle produced for one linked `ir::Kernel`.
#[derive(Clone, Debug, Serialize)]
pub struct ExportedKernel {
    pub name: String,
    pub blocks: Vec<BlockProblemJson>,
    pub inst_meta: BTreeMap<u32, InstMetaJson>,
    pub spill_reports: Vec<SpillReport>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CandidateJson {
    pub mnemonic: String,
    pub unit: String,
    pub uses_ref: bool,
    pub imm_byte_sizes: Vec<u8>,
    pub latency: u8,
    pub rmw_pairs: Vec<(u32, u32)>,
    pub fixed_regs: Vec<(u32, Vec<u8>)>,
    pub adj_regs: Vec<(u32, u32, u8)>,
    /// Bridge `emit_forbidden` law: keep as packing option, scheduler must
    /// never select it (see `emit_asm.py` link-time guard).
    #[serde(default)]
    pub forbidden: bool,
    /// Field names receiving each bound immediate, in binding traversal order
    /// (rule input order). The emitter must render imms at THESE fields for the
    /// selected candidate: the scheduler's term permutations (e.g. the law-17
    /// `(W,C,Z)` swap) move an immediate between fields (Y/W on register-form
    /// `mac_p1p2`), while `inst_meta.imms` keeps the IR op's field naming —
    /// rendering meta names produced C-field imms on variants where silicon
    /// has none (0 C-position imms on non-`c1/c2/c3` macs, 1,567-seg census).
    #[serde(default)]
    pub imm_fields: Vec<String>,
    /// Identity of each bound immediate (`poked<pid>` / `imm<word hex>`),
    /// matching the `poked_id` / `raw` of the `inst_meta.imms` entries.
    #[serde(default)]
    pub imm_idents: Vec<String>,
    /// `f6` shadow-bank Y selector: 0=PUSH, 1=POP, 2=SWAP, 3..f non-stack /
    /// opaque (law 25: Y=b writes 0.0 [unexplained]; Y=c..f is
    /// `(rD + h(Y-8)) mod 512`; only Y=3,4,6,7 are proven inert on rD and
    /// the stack). Populated only on `f6` candidates (bridge `Shadow*` IR
    /// ops), so every other candidate - and the shadow-OFF k42_dsp5
    /// program, which contains no `f6` - serializes byte-identically.
    /// The scheduler pairs PUSH/POP windows from THIS field (strict rule);
    /// the `inst_meta.numbers` Y literal (same source, `shadow_f6_y`) keeps
    /// driving the asm rendering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f6_y: Option<u8>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DepEdgeJson {
    pub src_inst: u32,
    pub dst_inst: u32,
    pub min_delta: u32,
    pub exact_delta: Option<i32>,
    /// Preference, not a constraint: the scheduler may pay cycles to break
    /// it (stereo co-locate pins; legality is pre-gated at export).
    #[serde(default)]
    pub soft: bool,
}

// =============================================================================
// 2. Configuration & Errors
// =============================================================================

/// Live-verified DSP5 `CondCode -> FlagGroup` mapping (`G1=4..7`, `G2=8..11`,
/// `G3=12..15`, `G4=16..19`, `G5=20..23`, `4*g + {0:!Z, 1:!N, 2:!V, 3:N|Z}`).
pub fn default_cc_to_group(cc: CondCode) -> Option<FlagGroup> {
    match cc.0 / 4 {
        1 => Some(FlagGroup::G1),
        2 => Some(FlagGroup::G2),
        3 => Some(FlagGroup::G3),
        4 => Some(FlagGroup::G4),
        5 => Some(FlagGroup::G5),
        _ => None,
    }
}

#[derive(Clone, Debug)]
pub struct ExportConfig {
    /// Optional mapping from 5-bit `CondCode` to its hardware `FlagGroup`.
    /// Defaults to `Some(default_cc_to_group)` (`4..=23 -> G1..G5`); when
    /// `None`, predicated ops conservatively depend on all 5 flag groups.
    pub cc_to_group: Option<fn(CondCode) -> Option<FlagGroup>>,
    /// Minimum cycles between `TapRequest` and a subsequent Bank-2 load.
    pub tap_latency: u32,
    /// Allow `Op::Mad` (`c ± a*b`) to also emit non-RMW `mac_p1`/`mac_p1w2` candidates.
    pub allow_mad_on_mac: bool,
    /// Keep explicit `Operand::Imm` widths instead of narrowing lossless literals.
    pub preserve_imm_widths: bool,
    /// Enable pre-scheduling register-pressure reduction (Stage A remat + Stage B spill).
    /// Set `false` for `--no-spill` strict mode.
    pub allow_spill: bool,
    /// Phase-4 density lever (2026-12-24, ISA-PROMOTION-TICKETS item 6): fuse
    /// `Mul(D,X)` -> `Add(t,Y)` (single-use product) into ONE `ymacd` word
    /// (`rD <- Y + D*X`, law 14). Stock spells the resonator self-multiply-
    /// accumulate as `ymacd` x324 (1 A-unit word); our IR spells it mul+add
    /// (2 words, A+B units).
    /// MEASURED 2026-12-24 (guard seed 101, same knobs): fusion ON fuses 138
    /// k42 sites and removes 138 body words, but the stream regrows +99 hw
    /// words (sec0 1,719 vs certified 1,694, est 1,745 vs 1,720): at
    /// accumulator-recurrence sites the removed product `t` was the
    /// Co-liveness/pressure-gated `Mul(D,X) + Add(t,Y) -> ymacd` fusion.
    /// Default ON (post-spill headroom cap `live_at[k] <= max_live_regs - 3`).
    pub fuse_ymacd: bool,
    /// T2 producer (2026-12-24, ISA-PROMOTION-TICKETS): Stage-B spills take
    /// the hardware f6 stack (PUSH+POP, 1+1 B-unit words, register free
    /// in the window, no scratch slot, no T-unit transfer words) instead of
    /// RAM spill (st+ld, 2 T-unit words + scratch slot). Measured law
    /// (2026-12-25 `probe_f6_arch22..28`, law 25/30): `f6 rD,r0` PUSHes
    /// pre-bundle rD onto rD's own per-register LIFO stack; `f6 rD,r1` POPs
    /// top back into rD, 0-gap visible; NO base register (stack identity is
    /// invariant to r7 and h4..h7). Legality gate: pair windows DISJOINT
    /// (overlapping windows may share a physical register at save time =
    /// clobber), no call inside a window (callee clobbers the physical
    /// register mid-window), and stacks persist across samples so PUSH/POP
    /// must stay balanced. Default ON.
    pub shadow_spill: bool,
    /// Phase-4 lever (2026-12-24): cap on fixed-cell load dedup. When > 0, the
    /// builder reuses ONE load result of the top-`cap` most-reloaded fixed
    /// addresses per block (threshold >= 6 sites) via `mov` copies where no
    /// aliasing store intervenes (same legality law as `sink_readonly_loads`).
    /// 0 = disabled.
    pub fixed_load_dedup_cap: usize,
    /// Physical register budget (default 8 for `r0..r7`).
    pub max_live_regs: usize,
    /// Optional pre-allocated free scratch addresses (Bank 1 or non-ring Bank 0).
    /// When empty, unused Bank 1 offsets starting at `0x0100` are allocated automatically.
    pub scratch_pool: Vec<MemAddr>,
    /// Automatically split unmatched fused `Op::Mac { w, -p1, +p2 }` nodes into legal
    /// two-step sequences (`w - p1`, then `+ p2`) so natural math compiles out of the box.
    /// Set `false` for strict 1:1 stock matching (fails with `NoLegalCandidates` if no
    /// single hardware instruction matches, forcing explicit `.round()` boundaries).
    pub legalize_unmatched_mac: bool,
    /// Co-schedule consecutive same-bank/hreg post-inc indexed stores (`exact_delta == 0`).
    /// DEFAULT OFF: silicon probe 2026-12-22 (`probe_dual_stb2.py`) shows bare dual-store
    /// bundles (classes 0x0f0/0x1e0 forms) ALIAS both stores onto `[h4+Y]` and net h4 += 1
    /// (dropped-word corruption). Stock's 2-words/bundle clear loop uses the CCTT class
    /// 0x3b0 bundle `cond 8,3,0 | cond 7,2,1 | stb2_8c r7,0 | stb2_8c r7,0` (slot-skip
    /// conds); pairing is only safe with those conds emitted in the same bundle.
    pub pair_indexed_stores: bool,
    /// Co-schedule stereo-pair member insts in the same bundle (`exact_delta == 0`).
    /// Reads the `STEREO_COLOCATE_TAG` origins emitted by `stereo` views/ops.
    /// DEFAULT ON: legal per the stock corpus, which co-issues the same unit
    /// class on the L/R channel pair thousands of times (seg42: `ld` x2642,
    /// `st` x1350, `mac_p1` x568, `ymacd` x260, `f6` x134 same-bundle
    /// co-occurrences) -- this is the source of stock's 4.99 units/bundle.
    /// Pairs whose members are not the same co-issue class (Ld/St/T), or that
    /// already have a dependency edge between them, are skipped (soft by
    /// construction: only safe pairs get the hard pin). Store pairs on the
    /// 1-write banks (4/5) are skipped (2W port cap, `operation_uses.md`).
    pub stereo_colocate: bool,
    /// Lane-split Bank-2 dependency tracking: indexed (`stb2_8c`/`ldb2`) accesses
    /// address the 4,096-word IDM window (raw `0..4095`, hreg mod 4,096 — probe
    /// `tools/probe_clear_piggyback.py`, 2026-12-22), which is DISJOINT from the
    /// Bank-2 direct address space (raw `0x2000..0x27FF`). Without the split,
    /// every direct Bank-2 `ld/st` serializes against every indexed store,
    /// preventing the scheduler from packing inline delay-clear stores into
    /// free T slots. Register-indirect accesses keep full cross-lane edges
    /// (they can address RAM and the IDM window).
    pub idm_lane_split: bool,
    /// With `idm_lane_split`: `Call`/`Opaque` barriers skip the IDM lane
    /// (no edges from/into `idm_write`/`idm_reads`). Safety: callees are
    /// program-RAM code and cannot address the hardware IDM window; only
    /// indexed `stb2`/`ldb2` ops touch it, so inline delay-clear stores may
    /// float across call sites into free T slots anywhere in the sample
    /// frame. The hardware tap port (`TapRequest`) keeps its IDM edges.
    pub idm_cross_barrier: bool,
}

impl Default for ExportConfig {
    fn default() -> Self {
        Self {
            cc_to_group: Some(default_cc_to_group),
            tap_latency: 1,
            allow_mad_on_mac: true,
            preserve_imm_widths: false,
            allow_spill: true,
            fuse_ymacd: true,
            shadow_spill: true,
            fixed_load_dedup_cap: 0,
            max_live_regs: 8,
            scratch_pool: Vec::new(),
            legalize_unmatched_mac: true,
            pair_indexed_stores: false,
            stereo_colocate: true,
            idm_lane_split: false,
            idm_cross_barrier: false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ExportError {
    UnresolvedSymSlot { block: BlockId, inst: InstId },
    NoLegalCandidates { block: BlockId, inst: InstId, op_debug: String },
    MissingSetFlagsProducer { block: BlockId, inst: InstId },
    RegisterPressureExceeded { block: BlockId, peak_live: usize, live_set: Vec<u32> },
    OutOfScratchSlots { block: BlockId, value_id: u32 },
}

// =============================================================================
// 3. Public Entry Points
// =============================================================================

/// Export every basic block of a linked `ir::Kernel` into `BlockProblemJson`
/// payloads consumable directly by `sched/cpsat_sched.py`.
pub fn export_kernel_blocks(
    kernel: &Kernel,
    isa: &IsaDoc,
    bridge: &BridgeSpec,
    validated: &ValidatedIsa,
    cfg: &ExportConfig,
    pinned_by_block: &BTreeMap<BlockId, BTreeMap<u32, u8>>,
) -> Result<Vec<BlockProblemJson>, ExportError> {
    Ok(export_kernel_bundle(kernel, isa, bridge, validated, cfg, pinned_by_block)?.blocks)
}

/// Export `BlockProblemJson`s, `inst_meta` sidecars (for `emit_asm.py`), and
/// register-pressure / spill diagnostics for a linked `ir::Kernel`.
pub fn export_kernel_bundle(
    kernel: &Kernel,
    isa: &IsaDoc,
    bridge: &BridgeSpec,
    validated: &ValidatedIsa,
    cfg: &ExportConfig,
    pinned_by_block: &BTreeMap<BlockId, BTreeMap<u32, u8>>,
) -> Result<ExportedKernel, ExportError> {
    let mut work = kernel.clone();
    let reserved_addrs = collect_fixed_addrs(&work);

    let rules = EmittableRules::build(isa, bridge, validated);
    let mut blocks = Vec::with_capacity(work.blocks.len());
    let mut inst_meta: BTreeMap<u32, InstMetaJson> = BTreeMap::new();
    let mut spill_reports = Vec::with_capacity(work.blocks.len());

    let mut next_val = work.num_values;
    let mut next_inst = max_inst_id(&work) + 1;
    let mut scratch_alloc = ScratchAllocator::new(&cfg.scratch_pool, &reserved_addrs);

    // 0. Caller-save spill any SSA value live across a subroutine call BEFORE liveness
    //    propagation so downstream blocks seamlessly reference the reloaded `ValueId`.
    let mut pins_all = pinned_by_block.clone();
    if cfg.allow_spill {
        let spill_pins = spill_live_across_calls_kernel(
            &mut work,
            &mut scratch_alloc,
            &mut next_val,
            &mut next_inst,
        )?;
        for (bid, m) in spill_pins {
            pins_all.entry(bid).or_default().extend(m);
        }
        work.num_values = next_val;
    }

    // 0b. Materialize cross-block SSA block-parameter copies (`branch_val` /
    //     `JumpTarget::args`) so every incoming arm writes the merge block's
    //     parameter register consistently across `schedule_kernel_blocks`.
    let param_binds_by_block =
        materialize_block_param_copies(&mut work, &mut next_val, &mut next_inst);
    work.num_values = next_val;

    let (live_in_map, mut live_out_map) = compute_block_liveness(&work);
    for (bid, binds) in &param_binds_by_block {
        let entry = live_out_map.entry(*bid).or_default();
        for &(copy_v, _) in binds {
            entry.insert(copy_v);
        }
    }
    let forbidden_regs: Vec<u8> = work
        .reg_abi
        .as_ref()
        .map(|a| a.preserve.clone())
        .unwrap_or_default();

    for bi in 0..work.blocks.len() {
        let bid = work.blocks[bi].id;
        let mut live_in = live_in_map.get(&bid).cloned().unwrap_or_default();
        let live_out = live_out_map.get(&bid).cloned().unwrap_or_default();
        let mut pinned = pins_all.get(&bid).cloned().unwrap_or_default();

        // Register-ABI subroutine entry: seed entry block `params` as `live_in` pinned to `abi.inputs`.
        if bid == work.entry {
            if let Some(abi) = &work.reg_abi {
                for (&param, &reg) in work.blocks[bi].params.iter().zip(&abi.inputs) {
                    live_in.insert(param.0);
                    pinned.insert(param.0, reg);
                }
            }
        }

        // 1a. Legalize unmatched fused `Op::Mac { w, -p1, +p2 }` nodes into two legal ops
        //     when `cfg.legalize_unmatched_mac` is enabled (default for natural math).
        //     Strict stock-matching mode sets it to `false` to preserve explicit `.round()`.
        if cfg.legalize_unmatched_mac {
            legalize_unmatched_macs(
                &mut work.blocks[bi],
                &work.poked_imms,
                &rules,
                cfg,
                &mut next_val,
                &mut next_inst,
            );
        }

        // 1. Legalize mandatory-RMW / Select live-input collisions.
        legalize_block(
            &mut work.blocks[bi],
            &live_out,
            cfg.allow_mad_on_mac,
            &mut next_val,
            &mut next_inst,
        );

        // 1a'. Legalize register-ABI call/ret fixed-register collisions (duplicated args,
        //      args live past the call, or args already pinned to a different register).
        legalize_reg_calls(
            &mut work.blocks[bi],
            &live_out,
            &pinned,
            &mut next_val,
            &mut next_inst,
        );

        // 1a''. Phase-4 lever: capped fixed-cell load dedup (k42 census: top
        // cells re-loaded 17-34x per unrolled program; cap bounds the added
        // register pressure). No-op when cap = 0 (default).
        dedup_fixed_cell_loads(&mut work.blocks[bi], cfg.fixed_load_dedup_cap, 6);

        // 1b. Sink unmodified LoadDirects right before their first consumer to cut register pressure.
        sink_readonly_loads(&mut work.blocks[bi], &live_out);

        // 1c. Stock literal law: ONE register per literal per consumer cluster
        // (stock:42 carries 41 literal movs; k42's IR re-spells each literal
        // at every use site -> 180 `mov` A-slot loads).
        dedup_literal_movs(&mut work.blocks[bi], &mut next_val, &mut next_inst);

        // 1d. Fuse single-use literal `Op::Mov(Imm | Poked)` producers into a
        // consumer operand slot (immediates occupy bundle body words, not an
        // A slot; only consumers with ISA `immediate: true` slots fuse).
        inline_single_use_imms(&mut work.blocks[bi], &work.poked_imms, &rules, cfg);

        // 1d''. RMW-input legality (2026-12-24, cert v2 Test B root cause):
        // the DestRead binding writes the RMW result BACK into the D input
        // register, destroying the input value. A value feeding the D input of
        // TWO ops (stereo L/R lattice pairs sharing one coefficient-page load:
        // k42 bb0 value 5730/5745, the mix coefficient `c1e7/8`) makes the
        // first RMW destroy the second's input and its write clobber the first
        // lane's result (measured on silicon: 0x212d == 0x212e lane collapse).
        // Where a consumer has a non-RMW spelling (`mac_p1w2`) the scheduler's
        // mutual-exclusion constraint repairs the pair; register x register
        // products are A-family `ymacd`-only, so the producer must be cloned
        // per consumer (stock law: each lane owns its coefficient register,
        // seg42.s:2684/2686). Clone legality = the `sink_readonly_loads` law:
        // pure fixed-cell load / literal mov with no aliasing store between
        // the def and the clone point.
        split_shared_rmw_inputs(
            &mut work.blocks[bi],
            &work.poked_imms,
            &rules,
            cfg,
            &mut next_val,
            &mut next_inst,
        );

        // 2. Pre-scheduling register-pressure pass (Stage A remat + Stage B Belady spill).
        let report = reduce_register_pressure(
            &mut work.blocks[bi],
            &live_in,
            &live_out,
            cfg,
            &mut scratch_alloc,
            &mut pinned,
            &mut next_val,
            &mut next_inst,
        )?;
        prune_dead_pure_insts(&mut work.blocks[bi], &live_out);
        // 2b. Pressure-gated `Mul(D,X) + Add(t,Y) -> ymacd` fusion: runs AFTER
        // load sinking and register-pressure reduction so `live_at[i]` reflects
        // true post-spill live pressure. Require >= 3 free registers headroom
        // (`live_at[i] <= max_live_regs - 3`, i.e. <= 5 on 8-reg hardware) so
        // 3-input RMW `ymacd` ops don't choke CP-SAT packing or stereo pairs.
        if cfg.fuse_ymacd {
            fuse_ymacd(
                &mut work.blocks[bi],
                &live_out,
                cfg.max_live_regs.saturating_sub(3),
            );
        }
        spill_reports.push(report);

        let param_binds = param_binds_by_block
            .get(&bid)
            .cloned()
            .unwrap_or_default();
        let prob = export_single_block(
            &work.name,
            &work.blocks[bi],
            &work.poked_imms,
            next_val,
            &live_in,
            &live_out,
            &pinned,
            &forbidden_regs,
            &rules,
            cfg,
            &mut next_inst,
            &mut inst_meta,
            param_binds,
        )?;
        blocks.push(prob);
    }

    Ok(ExportedKernel {
        name: work.name,
        blocks,
        inst_meta,
        spill_reports,
    })
}

// =============================================================================
// 4. Pre-Export Legalization (RMW & `Op::Select` Copy Insertion)
// =============================================================================

fn max_inst_id(kernel: &Kernel) -> u32 {
    kernel
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .map(|i| i.id.0)
        .max()
        .unwrap_or(0)
}

/// Merge duplicate literal loads per consumer cluster (stock: the tap-ring
/// clear sites consume ONE shared zero register for every `stb2_8c`; k42's
/// IR re-spells the literal at each use site -> 180 `mov` A-slot loads vs
/// stock's 41). Per literal (`Imm` word+width, `Poked` id): each producer
/// serves the consumers up to the next producer, and a run of producers
/// whose consumers chain collapses to ONE producer register for the run
/// (dropping the rest). Consumers before the first producer get a fresh
/// re-materialization at the cluster head, so live ranges stay
/// cluster-local (global sharing blows the 8-register budget). The
/// single-use producers left per cluster then fuse into immediate slots
/// via `inline_single_use_imms`.
fn dedup_literal_movs(blk: &mut Block, next_val: &mut u32, next_inst: &mut u32) {
    let literal_producer = |inst: &Inst| -> Option<(u8, u32, u8)> {
        match &inst.op {
            Op::Mov(Operand::Imm(word, width))
                if inst.results.len() == 1 && inst.pred.is_none() =>
            {
                Some((0, word.0, width.bits() as u8))
            }
            Op::Mov(Operand::Poked(pid)) if inst.results.len() == 1 && inst.pred.is_none() => {
                Some((1, pid.0, 0))
            }
            _ => None,
        }
    };

    let mut prods: BTreeMap<(u8, u32, u8), Vec<usize>> = BTreeMap::new();
    let mut val_key: BTreeMap<ValueId, (u8, u32, u8)> = BTreeMap::new();
    for (i, inst) in blk.insts.iter().enumerate() {
        if let Some(k) = literal_producer(inst) {
            prods.entry(k).or_default().push(i);
            val_key.insert(inst.results[0], k);
        }
    }
    let mut cons: BTreeMap<(u8, u32, u8), Vec<usize>> = BTreeMap::new();
    for (i, inst) in blk.insts.iter().enumerate() {
        inst.op.visit_inputs(|o| {
            if let Some(v) = o.value_id() {
                if let Some(&k) = val_key.get(&v) {
                    cons.entry(k).or_default().push(i);
                }
            }
        });
    }

    let mut drop: BTreeSet<usize> = BTreeSet::new();
    let mut inserts: Vec<(usize, Inst)> = Vec::new();
    let mut reroute: Vec<(usize, ValueId, ValueId)> = Vec::new();

    for (key, plist) in prods {
        let clist = cons.get(&key).cloned().unwrap_or_default();
        if clist.is_empty() {
            for &p in plist.iter().skip(1) {
                drop.insert(p);
            }
            continue;
        }
        let mut ci = 0usize;
        // Head cluster: consumers before the first producer (SSA: they read
        // the first producer's value) -> re-materialize at the cluster head.
        let mut head: Vec<usize> = Vec::new();
        while ci < clist.len() && clist[ci] < plist[0] {
            head.push(clist[ci]);
            ci += 1;
        }
        if !head.is_empty() {
            let fresh_v = ValueId(*next_val);
            let fresh_i = InstId(*next_inst);
            *next_val += 1;
            *next_inst += 1;
            inserts.push((
                head[0],
                Inst {
                    id: fresh_i,
                    results: vec![fresh_v],
                    pred: None,
                    op: blk.insts[plist[0]].op.clone(),
                    origin: blk.insts[head[0]].origin,
                },
            ));
            let keeper = blk.insts[plist[0]].results[0];
            for &c in &head {
                reroute.push((c, keeper, fresh_v));
            }
        }
        // One group per producer: the consumers in its span.
        let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
        for (pi, &p) in plist.iter().enumerate() {
            let bound = plist.get(pi + 1).copied().unwrap_or(usize::MAX);
            let mut cluster: Vec<usize> = Vec::new();
            while ci < clist.len() && clist[ci] < bound {
                cluster.push(clist[ci]);
                ci += 1;
            }
            if !cluster.is_empty() {
                groups.push((p, cluster));
            } else if plist.len() > 1 {
                drop.insert(p);
            }
        }
        // Chain adjacent groups with a SPAN BOUND: a producer serves the
        // following groups' consumers only while the consumer gap stays
        // within `CHAIN_MAX_SPAN` instruction slots; a wider gap starts a
        // new cluster (a fresh literal mov) so the literal register's live
        // range never spans distant code (unbounded sharing inflated peak
        // pressure and made the k1458 window packer INFEASIBLE).
        // TOTAL-SPAN + BARRIER bound (2026-12-23 k42): a gap-only bound let
        // the clear-batch zero chain walk 69 BUNDLES (small instruction gaps,
        // unbounded total span), pinning one of 8 registers across the site
        // region (measured live avg 4.91 vs stock 4.02). A chain may extend
        // only while its TOTAL def->use span from the keeper's def stays
        // within `CHAIN_MAX_SPAN` AND the gap crosses no call barrier.
        const CHAIN_MAX_SPAN: usize = 96;
        let is_barrier = |i: usize| {
            matches!(
                blk.insts[i].op,
                Op::Call { .. } | Op::CallIfElse { .. } | Op::TailCall { .. } | Op::Ret { .. }
            )
        };
        let mut head = 0usize; // index of the current chain's keeper group
        for gi in 1..groups.len() {
            let prev_last = groups[gi - 1].1.iter().copied().max().unwrap();
            let this_first = groups[gi].1.iter().copied().min().unwrap();
            let keeper_def = groups[head].0;
            let total_span_ok = this_first <= keeper_def + CHAIN_MAX_SPAN;
            let crosses_barrier =
                (prev_last + 1..this_first.min(blk.insts.len())).any(is_barrier);
            if this_first <= prev_last + CHAIN_MAX_SPAN && total_span_ok && !crosses_barrier {
                let keeper = blk.insts[groups[head].0].results[0];
                let dup = blk.insts[groups[gi].0].results[0];
                for c in groups[gi].1.clone() {
                    reroute.push((c, dup, keeper));
                }
                drop.insert(groups[gi].0);
            } else {
                head = gi;
            }
        }
    }

    if drop.is_empty() && inserts.is_empty() && reroute.is_empty() {
        return;
    }
    for (c, from, to) in &reroute {
        rewrite_inst_val(&mut blk.insts[*c], from.0, to.0);
    }
    let mut all: Vec<Inst> = std::mem::take(&mut blk.insts);
    for i in drop.iter().rev() {
        if *i < all.len() {
            all.remove(*i);
        }
    }
    for (pos, inst) in inserts.iter().rev() {
        all.insert((*pos).min(all.len()), inst.clone());
    }
    blk.insts = all;
}

/// Ops whose operand slots have ISA `immediate: true` fields (the per-slot
/// candidate probe in `inline_single_use_imms` is the hard gate). Stores are
/// register-only on silicon (`st`/`stf`/`stb2_8c` write `mem <- rR`).
fn imm_fusable_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Mul(..)
            | Op::Mad { .. }
            | Op::Mac { .. }
            | Op::Add(..)
            | Op::Sub(..)
            | Op::Min(..)
            | Op::Max(..)
            | Op::Abs(..)
            | Op::AbsAdd(..)
            | Op::MaxAbs(..)
            | Op::SubAbs { .. }
            | Op::Cmp(..)
    )
}

/// Replace the `k`-th operand slot that reads `target` with the literal
/// `src` (commutative ops: the register keeps the reg-only slot, so callers
/// probe every slot). `NegVal` slots are left alone (no negated immediates).
fn fuse_operand_slot(op: &mut Op, target: ValueId, src: Operand, k: usize) -> bool {
    let mut seen = 0usize;
    let mut hit = |o: &mut Operand| -> bool {
        if o.value_id() == Some(target) && !matches!(o, Operand::NegVal(_)) {
            if seen == k {
                *o = src;
                return true;
            }
            seen += 1;
        }
        false
    };
    match op {
        Op::Mul(a, b) | Op::Add(a, b) | Op::Sub(a, b) | Op::Min(a, b) | Op::Max(a, b) => {
            if hit(a) {
                return true;
            }
            hit(b)
        }
        Op::Abs(a) => hit(a),
        Op::AbsAdd(_a, b) | Op::MaxAbs(_a, b) => hit(b),
        Op::SubAbs { y, .. } => hit(y),
        Op::Cmp(_x, y) => hit(y),
        Op::Mad { mul_a, mul_b, addend, .. } => {
            if hit(mul_a) {
                return true;
            }
            if hit(mul_b) {
                return true;
            }
            hit(addend)
        }
        Op::Mac { p1, w, p2, .. } => {
            if let Some(t) = p1 {
                match t {
                    MacTerm::Single(a) => {
                        if hit(a) {
                            return true;
                        }
                    }
                    MacTerm::Product(a, b) => {
                        if hit(a) {
                            return true;
                        }
                        if hit(b) {
                            return true;
                        }
                    }
                }
            }
            if let Some(wv) = w {
                if hit(wv) {
                    return true;
                }
            }
            if let Some(t) = p2 {
                match t {
                    MacTerm::Single(a) => {
                        if hit(a) {
                            return true;
                        }
                    }
                    MacTerm::Product(a, b) => {
                        if hit(a) {
                            return true;
                        }
                        if hit(b) {
                            return true;
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Fuse a literal producer `Op::Mov(Imm | Poked)` whose result is consumed
/// exactly once in the block into that consumer's operand slot: the literal
/// occupies bundle body words, not an A slot, and the mov disappears. Each
/// fusion is accepted only when the mutated consumer still enumerates at
/// least one ISA candidate, so consumers without immediate slots keep the
/// explicit `mov`.
fn inline_single_use_imms(
    blk: &mut Block,
    poked_imms: &[PokedDecl],
    rules: &EmittableRules<'_>,
    cfg: &ExportConfig,
) {
    let mut uses: BTreeMap<ValueId, usize> = BTreeMap::new();
    for inst in &blk.insts {
        inst.op.visit_inputs(|o| {
            if let Some(v) = o.value_id() {
                *uses.entry(v).or_insert(0) += 1;
            }
        });
    }

    let mut out: Vec<Inst> = Vec::with_capacity(blk.insts.len());
    for idx in 0..blk.insts.len() {
        let src = match &blk.insts[idx].op {
            Op::Mov(op0)
                if matches!(op0, Operand::Imm(..) | Operand::Poked(..))
                    && blk.insts[idx].results.len() == 1 =>
            {
                Some(*op0)
            }
            _ => None,
        };
        let Some(src) = src else {
            out.push(blk.insts[idx].clone());
            continue;
        };
        let res = blk.insts[idx].results[0];
        if uses.get(&res).copied().unwrap_or(0) != 1 {
            out.push(blk.insts[idx].clone());
            continue;
        }
        // The consumer must come after the producer (value ordering).
        let mut fused_ok = false;
        for j in (idx + 1)..blk.insts.len() {
            if !imm_fusable_op(&blk.insts[j].op) {
                continue;
            }
            let mut ok = false;
            for k in 0.. {
                let mut consumer = blk.insts[j].clone();
                if !fuse_operand_slot(&mut consumer.op, res, src, k) {
                    break;
                }
                if enumerate_candidates(blk.id, &consumer, poked_imms, rules, cfg)
                    .map(|c| !c.is_empty())
                    .unwrap_or(false)
                {
                    blk.insts[j] = consumer;
                    ok = true;
                    break;
                }
            }
            if !ok {
                continue;
            }
            *uses.get_mut(&res).unwrap() -= 1;
            fused_ok = true;
            break;
        }
        if !fused_ok {
            out.push(blk.insts[idx].clone());
        }
    }
    blk.insts = out;
}

fn legalize_unmatched_macs(
    blk: &mut Block,
    poked_imms: &[PokedDecl],
    rules: &EmittableRules<'_>,
    cfg: &ExportConfig,
    next_val: &mut u32,
    next_inst: &mut u32,
) {
    let mut out = Vec::with_capacity(blk.insts.len());
    for inst in blk.insts.drain(..) {
        if let Op::Mac {
            p1: Some(p1),
            neg_p1,
            w,
            p2: Some(p2),
            half: false,
            w_mul_c: false,
        } = inst.op.clone()
        {
            let has_cands = enumerate_candidates(blk.id, &inst, poked_imms, rules, cfg)
                .map(|c| !c.is_empty())
                .unwrap_or(false);
            if !has_cands && inst.results.len() == 1 {
                let tmp = ValueId(*next_val);
                *next_val += 1;
                let step1 = Inst {
                    id: InstId(*next_inst),
                    op: Op::Mac {
                        p1: Some(p1),
                        neg_p1,
                        w,
                        p2: None,
                        half: false,
                        w_mul_c: false,
                    },
                    results: vec![tmp],
                    pred: inst.pred,
                    origin: inst.origin,
                };
                *next_inst += 1;
                let step2_op = match p2 {
                    MacTerm::Single(s) => Op::Add(Operand::Val(tmp), s),
                    p2_prod => Op::Mac {
                        p1: Some(p2_prod),
                        neg_p1: false,
                        w: Some(Operand::Val(tmp)),
                        p2: None,
                        half: false,
                        w_mul_c: false,
                    },
                };
                let step2 = Inst {
                    id: inst.id,
                    op: step2_op,
                    results: inst.results,
                    pred: inst.pred,
                    origin: inst.origin,
                };
                out.push(step1);
                out.push(step2);
                continue;
            }
        }
        out.push(inst);
    }
    blk.insts = out;
}

fn legalize_block(
    blk: &mut Block,
    live_out: &BTreeSet<u32>,
    allow_mad_on_mac: bool,
    next_val: &mut u32,
    next_inst: &mut u32,
) {
    let mut uses: BTreeMap<u32, usize> = BTreeMap::new();
    for &v in live_out {
        *uses.entry(v).or_insert(0) += 1;
    }
    for inst in &blk.insts {
        // `SetFlags.src` is a same-cycle unit-flag tap, not a register read.
        if matches!(inst.op, Op::SetFlags { .. }) {
            continue;
        }
        inst.op.visit_inputs(|op| {
            if let Some(v) = op.value_id() {
                *uses.entry(v.0).or_insert(0) += 1;
            }
        });
    }

    let mut fresh_val = || {
        let v = ValueId(*next_val);
        *next_val += 1;
        v
    };
    let mut fresh_inst = || {
        let id = InstId(*next_inst);
        *next_inst += 1;
        id
    };

    let mut new_insts = Vec::with_capacity(blk.insts.len());

    for mut inst in blk.insts.drain(..) {
        // 1. Legalize `Op::Select` so `on_false` is always a single-use `Operand::Val`.
        if let Op::Select { cond, on_true, on_false } = inst.op {
            let false_dead = matches!(on_false, Operand::Val(v) if uses.get(&v.0).copied().unwrap_or(0) <= 1);
            let true_dead = matches!(on_true, Operand::Val(v) if uses.get(&v.0).copied().unwrap_or(0) <= 1);

            if !false_dead && true_dead {
                // Flip polarity so the dead `on_true` becomes the RMW base register.
                inst.op = Op::Select {
                    cond: CondPred { cc: cond.cc, negate: !cond.negate },
                    on_true: on_false,
                    on_false: on_true,
                };
            } else if !false_dead {
                // Copy `on_false` into a fresh single-use value so predicated `mov` won't clobber live state.
                let tmp = fresh_val();
                new_insts.push(Inst {
                    id: fresh_inst(),
                    results: vec![tmp],
                    pred: None,
                    op: Op::Mov(on_false),
                    origin: inst.origin,
                });
                if let Some(old_v) = on_false.value_id() {
                    if let Some(c) = uses.get_mut(&old_v.0) {
                        *c = c.saturating_sub(1);
                    }
                }
                uses.insert(tmp.0, 1);
                inst.op = Op::Select { cond, on_true, on_false: Operand::Val(tmp) };
            }
            new_insts.push(inst);
            continue;
        }

        // 2. Copy any clobbered input on mandatory-RMW ops if it has other uses.
        let mut copy_if_shared = |val: &mut ValueId, out_list: &mut Vec<Inst>| {
            if uses.get(&val.0).copied().unwrap_or(0) > 1 {
                let old = *val;
                let tmp = fresh_val();
                out_list.push(Inst {
                    id: fresh_inst(),
                    results: vec![tmp],
                    pred: None,
                    op: Op::Mov(Operand::Val(old)),
                    origin: inst.origin,
                });
                *uses.get_mut(&old.0).unwrap() -= 1;
                uses.insert(tmp.0, 1);
                *val = tmp;
            }
        };

        match &mut inst.op {
            Op::AddH { a: Operand::Val(v), .. } => copy_if_shared(v, &mut new_insts),
            Op::AddHMod512 { d, .. } => copy_if_shared(d, &mut new_insts),
            Op::PhAdd(d, _) | Op::PhSub(d, _) => copy_if_shared(d, &mut new_insts),
            Op::Frexp(x) => {
                // `frexp` writes rD <- mant, rY <- exp (Y is clobbered, not X; X is safe).
                let _ = x;
            }
            Op::Newton { d, d1, y } | Op::Newton1 { d, d1, y } => {
                copy_if_shared(d, &mut new_insts);
                copy_if_shared(d1, &mut new_insts);
                copy_if_shared(y, &mut new_insts);
            }
            Op::DivSeed { den, .. } => copy_if_shared(den, &mut new_insts),
            Op::RecipSeed(y)
            | Op::SqrtSplit(y)
            | Op::ExpSplit(y)
            | Op::Log2Split(y)
            | Op::AtanhSplit(y) => copy_if_shared(y, &mut new_insts),
            Op::Mad { mul_b: Operand::Val(v), .. } if !allow_mad_on_mac => {
                copy_if_shared(v, &mut new_insts);
            }
            Op::Ymacd { d: Operand::Val(dv), .. } => {
                // Law 14 (corrected 2026-12-21, DSP5): single-dest `rD <- rY + rD * rX`;
                // only `rD` is RMW-written (`rX` and `rY` are untouched).
                copy_if_shared(dv, &mut new_insts);
            }
            _ => {}
        }

        new_insts.push(inst);
    }

    blk.insts = new_insts;
}

// =============================================================================
// 5. Certified Emittable Rule Index
// =============================================================================

#[allow(dead_code)]
struct EmittableRule<'a> {
    fam: &'a IsaFamily,
    var: &'a IsaVariant,
    rule: &'a VariantRule,
    mapping: &'a OpMapping,
    unit: &'static str,
}

struct EmittableRules<'a> {
    by_op: BTreeMap<OpKind, Vec<EmittableRule<'a>>>,
}

impl<'a> EmittableRules<'a> {
    fn build(isa: &'a IsaDoc, bridge: &'a BridgeSpec, validated: &'a ValidatedIsa) -> Self {
        let mut by_op: BTreeMap<OpKind, Vec<EmittableRule<'a>>> = BTreeMap::new();
        for (&(f_idx, v_idx), &r_idx) in &validated.variant_to_rule {
            let rule = &bridge.rules[r_idx];
            if rule.policy != LoweringPolicy::Both {
                continue;
            }
            let BridgeAction::Map(ref mapping) = rule.action else { continue };
            let fam = &isa.instructions[f_idx];
            let var = &fam.variants[v_idx];
            let unit = family_unit(&fam.name);
            by_op.entry(mapping.op).or_default().push(EmittableRule {
                fam,
                var,
                rule,
                mapping,
                unit,
            });
        }
        Self { by_op }
    }
}

fn family_unit(family: &str) -> &'static str {
    match family {
        "alu_a" => "A",
        "alu_b" | "sfu" | "f_words" => "B",
        "mac" => "M",
        "transfer" => "T",
        "cond" | "hreg" | "jmp" => "C",
        _ => "NONE",
    }
}

// =============================================================================
// 6. Single-Block Export: Candidates + `DepEdge` Construction
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn export_single_block(
    kernel_name: &str,
    blk: &Block,
    poked_imms: &[PokedDecl],
    num_values: u32,
    live_in: &BTreeSet<u32>,
    live_out: &BTreeSet<u32>,
    pinned_regs: &BTreeMap<u32, u8>,
    forbidden_regs: &[u8],
    rules: &EmittableRules<'_>,
    cfg: &ExportConfig,
    next_inst: &mut u32,
    inst_meta: &mut BTreeMap<u32, InstMetaJson>,
    param_binds: Vec<(u32, u32)>,
) -> Result<BlockProblemJson, ExportError> {
    // Rebase stock `origin_bundle` to 0-based within this block for CP-SAT hints.
    let min_origin = blk
        .insts
        .iter()
        .filter_map(|i| i.origin.map(|o| o.bundle_index))
        .min();
    let max_origin = blk
        .insts
        .iter()
        .filter_map(|i| i.origin.map(|o| o.bundle_index))
        .max();
    let stock_cycles = match (min_origin, max_origin) {
        (Some(lo), Some(hi)) => Some(hi - lo + 1),
        _ => None,
    };

    let mut inst_nodes = Vec::with_capacity(blk.insts.len() + 1);
    let mut def_inst_of_val: BTreeMap<u32, u32> = BTreeMap::new();
    let mut last_cmp_inst: Option<u32> = None;

    for inst in &blk.insts {
        for &r in &inst.results {
            def_inst_of_val.insert(r.0, inst.id.0);
        }
        if matches!(inst.op, Op::Cmp(..)) {
            last_cmp_inst = Some(inst.id.0);
        }

        let candidates = enumerate_candidates(blk.id, inst, poked_imms, rules, cfg)?;
        if candidates.is_empty() {
            return Err(ExportError::NoLegalCandidates {
                block: blk.id,
                inst: inst.id,
                op_debug: format!("{:?}", inst.op),
            });
        }

        // Collect positional register inputs (preserving duplicates like `x * x` so
        // `emit_asm.py`'s `in_regs` cursor matches operand arity; excluding `SetFlags.src`).
        let mut inputs = Vec::new();
        let mut in_neg = Vec::new();
        if !matches!(inst.op, Op::SetFlags { .. }) {
            inst.op.visit_inputs(|op| match op {
                Operand::Val(v) => {
                    inputs.push(v.0);
                    in_neg.push(false);
                }
                Operand::NegVal(v) => {
                    inputs.push(v.0);
                    in_neg.push(true);
                }
                Operand::Imm(..) | Operand::Poked(..) => {}
            });
            // `f4 rD, -rY` (`Op::FloorQ14`, `Y >= 8`) uses bit 3 of `Y` as its mode
            // selector (Q14 floor vs `[0, 1)` frac), written `-rY` in assembly syntax.
            if matches!(inst.op, Op::FloorQ14(_)) && !in_neg.is_empty() {
                in_neg[0] = true;
            }
        }
        let outputs: Vec<u32> = inst.results.iter().map(|v| v.0).collect();

        let (cond_cc, cond_negate) = match (&inst.op, inst.pred) {
            (Op::Select { cond, .. }, _) => (Some(cond.cc.0), cond.negate),
            // The pair `cond` op IS the cond unit word: its `pred` only drives flag-read
            // edges; emitting `cond_cc` would synthesize a SECOND cond word for it.
            (Op::Cond { .. }, _) => (None, false),
            (_, Some(p)) => (Some(p.cc.0), p.negate),
            _ => (None, false),
        };

        let origin_bundle = match (inst.origin, min_origin) {
            (Some(o), Some(lo)) => Some(o.bundle_index - lo),
            _ => None,
        };

        let meta = build_inst_meta(inst, &candidates, poked_imms, in_neg, cond_negate, cfg);
        let (mem_bank, mem_is_write) = match &inst.op {
            Op::LoadDirect { .. } => {
                (meta.ref_addr.map(|a| (a >> 13) as u8), false)
            }
            Op::StoreDirect { .. } => {
                (meta.ref_addr.map(|a| (a >> 13) as u8), true)
            }
            Op::LoadIndexed { bank, .. } | Op::LoadRegIndirect { bank, .. } => {
                (Some(*bank as u8), false)
            }
            Op::StoreIndexed { bank, .. } | Op::StoreRegIndirect { bank, .. } => {
                (Some(*bank as u8), true)
            }
            _ => (None, false),
        };
        // Multiplier-unit cost = number of PRODUCTS (probe P6: the 2
        // multiplier units are a shared per-bundle budget). A fused `Mac`
        // node computes `p1 (+ w) (+ p2)` on ONE multiplier: a
        // `MacTerm::Single` is the accumulate ADD, `Product` is the
        // multiply. Stock evidence: 161 measured class-0x478
        // (`MMTTTNNRR`) bundles ship PAIRS of `mac_p1p2c0r`/`mac_p1`
        // (1 product each: the c0-family product is gated by Y[3], and
        // stock sets Y = 8 + reg in 196/196 words, measured 2026-12-27)
        // + 3 transfers, i.e. sum(products)=2, legal under the same P6
        // budget; a pair of Y[3]=1 `c0r`/`wp2c0r` ops co-issued clean on
        // silicon the same day.
        let term_products = |t: &Option<MacTerm>| -> u8 {
            matches!(t, Some(MacTerm::Product(..))) as u8
        };
        let mul_units = match &inst.op {
            Op::Mac { p1, w, p2, w_mul_c, .. } => {
                term_products(p1)
                    + (w.is_some() && *w_mul_c) as u8
                    + term_products(p2)
            }
            Op::Mul(..) | Op::Mad { .. } | Op::Ymacd { .. } => 1,
            Op::Newton { .. } | Op::Newton1 { .. } => 2,
            _ => 0,
        };
        inst_meta.insert(inst.id.0, meta);

        let clobber_regs = match &inst.op {
            Op::Call { clobbers: Some(c), .. } | Op::CallIfElse { clobbers: Some(c), .. } => {
                c.clone()
            }
            _ => Vec::new(),
        };

        inst_nodes.push(InstNodeJson {
            inst_id: inst.id.0,
            inputs,
            outputs,
            candidates,
            cond_cc,
            cond_negate,
            mem_bank,
            mem_is_write,
            mul_units,
            origin_bundle,
            origin_regs: BTreeMap::new(),
            clobber_regs,
        });
    }

    // Build all non-SSA ordering dependencies.
    let mut deps = build_dep_edges(blk, &def_inst_of_val, cfg)?;

    // Emit a synthetic `jmp` node for non-return terminators (co-issuable on final cycle).
    // Blocks are emitted linearly in `BlockId` order, so when `if_true` is the immediately
    // following fall-through block (`blk.id + 1`), branch to `if_false` when `!cond`!
    let term_info = match &blk.term {
        Terminator::Return => None,
        Terminator::Jump(t) if t.block.0 == blk.id.0 + 1 => None, // pure fall-through!
        Terminator::Jump(t) => Some((None, t.block.0)),
        Terminator::Branch { cond, if_true, if_false } => {
            if if_true.block.0 == blk.id.0 + 1 {
                Some((
                    Some(CondPred { cc: cond.cc, negate: !cond.negate }),
                    if_false.block.0,
                ))
            } else {
                Some((Some(*cond), if_true.block.0))
            }
        }
    };
    if let Some((maybe_cond, target_blk)) = term_info {
        let jmp_id = *next_inst;
        *next_inst += 1;
        inst_meta.insert(
            jmp_id,
            InstMetaJson {
                family: "jmp".into(),
                in_neg: Vec::new(),
                ref_addr: None,
                imms: Vec::new(),
                numbers: BTreeMap::new(),
                hreg: None,
                cond_negate: maybe_cond.map(|c| c.negate).unwrap_or(false),
                jump_target_block: Some(target_blk),
                call_target: None,
                call_false_target: None,
                call_cond_cc: None,
            },
        );
        inst_nodes.push(InstNodeJson {
            inst_id: jmp_id,
            inputs: Vec::new(),
            outputs: Vec::new(),
            candidates: vec![CandidateJson {
                mnemonic: "jmp".into(),
                unit: "C".into(),
                uses_ref: false,
                imm_byte_sizes: vec![2], // signed 16-bit word offset in slot array
                latency: 0,
                rmw_pairs: Vec::new(),
                fixed_regs: Vec::new(),
                adj_regs: Vec::new(),
                forbidden: false,
                imm_fields: Vec::new(),
                imm_idents: Vec::new(),
                f6_y: None,
            }],
            cond_cc: maybe_cond.map(|c| c.cc.0),
            cond_negate: maybe_cond.map(|c| c.negate).unwrap_or(false),
            mem_bank: None,
            mem_is_write: false,
            mul_units: 0,
            origin_bundle: stock_cycles.map(|c| c.saturating_sub(1)),
            origin_regs: BTreeMap::new(),
            clobber_regs: Vec::new(),
        });

        // `jmp` executes no earlier than any instruction in the block (and >= +2 after SetFlags;
        // >= +1 after solo control ops `Call`/`CallIfElse`/`TailCall`/`Ret`).
        for inst in &blk.insts {
            let needs_prior_flags = maybe_cond.is_some()
                && matches!(inst.op, Op::SetFlags { .. } | Op::Opaque { .. });
            let is_ctrl = matches!(
                inst.op,
                Op::Call { .. } | Op::CallIfElse { .. } | Op::TailCall { .. } | Op::Ret { .. }
            );
            deps.push(DepEdgeJson {
                src_inst: inst.id.0,
                dst_inst: jmp_id,
                min_delta: if needs_prior_flags { 2 } else if is_ctrl { 1 } else { 0 },
                exact_delta: None,
                soft: false,
            });
        }
    }

    let _ = last_cmp_inst;
    // Delay-slot fill intent: the kernel schedules ops AFTER an unconditional
    // `jmp_abs` (TailCall) in program order. Those ops are the hardware delay
    // slot of the taken jump (executed once per jump). Mark the block so
    // `emit_asm` keeps the real bundle in the slot instead of a NOP.
    let fill_delay_slots = blk
        .insts
        .iter()
        .position(|i| i.pred.is_none() && matches!(i.op, Op::TailCall { .. }))
        .map(|p| p + 1 < blk.insts.len())
        .unwrap_or(false);
    Ok(BlockProblemJson {
        name: format!("{}_bb{}", kernel_name, blk.id.0),
        num_values,
        insts: inst_nodes,
        deps,
        live_in: live_in.iter().copied().collect(),
        live_out: live_out.iter().copied().collect(),
        pinned_regs: pinned_regs.clone(),
        forbidden_regs: forbidden_regs.to_vec(),
        stock_cycles,
        fill_delay_slots,
        param_binds,
    })
}

// =============================================================================
// 7. Candidate Enumeration per `ir::Inst`
// =============================================================================

fn enumerate_candidates(
    block: BlockId,
    inst: &Inst,
    poked_imms: &[PokedDecl],
    rules: &EmittableRules<'_>,
    cfg: &ExportConfig,
) -> Result<Vec<CandidateJson>, ExportError> {
    match &inst.op {
        Op::Nop => Ok(vec![CandidateJson {
            mnemonic: "noop".into(),
            unit: "NONE".into(),
            uses_ref: false,
            imm_byte_sizes: Vec::new(),
            latency: 0,
            rmw_pairs: Vec::new(),
            fixed_regs: Vec::new(),
            adj_regs: Vec::new(),
            forbidden: false,
            imm_fields: Vec::new(),
            imm_idents: Vec::new(),
            f6_y: None,
        }]),

        // Bundle-level slot-skip `cond` unit word (Tier 2b-B pair conds): a C-unit word
        // with literal `cc, skip_true, skip_false` fields carried in `inst_meta.numbers`
        // (the bridge `cond` rule is import-side `bundle_control`, so no ISA variant map).
        Op::Cond { .. } => Ok(vec![CandidateJson {
            mnemonic: "cond".into(),
            unit: "C".into(),
            uses_ref: false,
            imm_byte_sizes: Vec::new(),
            latency: 0,
            rmw_pairs: Vec::new(),
            fixed_regs: Vec::new(),
            adj_regs: Vec::new(),
            forbidden: false,
            imm_fields: Vec::new(),
            imm_idents: Vec::new(),
            f6_y: None,
        }]),

        Op::Call { args, arg_regs, ret_regs, .. } => {
            let mut fixed_regs = Vec::with_capacity(args.len() + inst.results.len());
            for (v, &r) in args.iter().zip(arg_regs) {
                fixed_regs.push((v.0, vec![r]));
            }
            for (v, &r) in inst.results.iter().zip(ret_regs) {
                fixed_regs.push((v.0, vec![r]));
            }
            Ok(vec![CandidateJson {
                mnemonic: "call".into(),
                unit: "C".into(),
                uses_ref: false,
                imm_byte_sizes: Vec::new(),
                latency: 0,
                rmw_pairs: Vec::new(),
                fixed_regs,
                adj_regs: Vec::new(),
                forbidden: false,
                imm_fields: Vec::new(),
                imm_idents: Vec::new(),
                f6_y: None,
            }])
        }

        Op::CallIfElse { args, arg_regs, ret_regs, .. } => {
            let mut fixed_regs = Vec::with_capacity(args.len() + inst.results.len());
            for (v, &r) in args.iter().zip(arg_regs) {
                fixed_regs.push((v.0, vec![r]));
            }
            for (v, &r) in inst.results.iter().zip(ret_regs) {
                fixed_regs.push((v.0, vec![r]));
            }
            Ok(vec![CandidateJson {
                mnemonic: "call_if_else".into(),
                unit: "C".into(),
                uses_ref: false,
                imm_byte_sizes: Vec::new(),
                latency: 0,
                rmw_pairs: Vec::new(),
                fixed_regs,
                adj_regs: Vec::new(),
                forbidden: false,
                imm_fields: Vec::new(),
                imm_idents: Vec::new(),
                f6_y: None,
            }])
        }

        Op::TailCall { .. } => Ok(vec![CandidateJson {
            mnemonic: "jmp_abs".into(),
            unit: "C".into(),
            uses_ref: false,
            imm_byte_sizes: Vec::new(),
            latency: 0,
            rmw_pairs: Vec::new(),
            fixed_regs: Vec::new(),
            adj_regs: Vec::new(),
            forbidden: false,
            imm_fields: Vec::new(),
            imm_idents: Vec::new(),
            f6_y: None,
        }]),

        Op::Ret { values, ret_regs } => {
            let fixed_regs: Vec<(u32, Vec<u8>)> = values
                .iter()
                .zip(ret_regs)
                .map(|(v, &r)| (v.0, vec![r]))
                .collect();
            Ok(vec![CandidateJson {
                mnemonic: "ret".into(),
                unit: "C".into(),
                uses_ref: false,
                imm_byte_sizes: Vec::new(),
                latency: 0,
                rmw_pairs: Vec::new(),
                fixed_regs,
                adj_regs: Vec::new(),
                forbidden: false,
                imm_fields: Vec::new(),
                imm_idents: Vec::new(),
                f6_y: None,
            }])
        }

        Op::Opaque { tag, .. } => Ok(vec![CandidateJson {
            mnemonic: format!("opaque:{tag}"),
            unit: "A".into(), // conservative 1-unit reservation; replace if raw class known
            uses_ref: false,
            imm_byte_sizes: Vec::new(),
            latency: 0,
            rmw_pairs: Vec::new(),
            fixed_regs: Vec::new(),
            adj_regs: Vec::new(),
            forbidden: false,
            imm_fields: Vec::new(),
            imm_idents: Vec::new(),
            f6_y: None,
        }]),

        // `Select`: predicated `mov` / `f4` / `pow2` overwriting `on_false` in place.
        Op::Select { on_true, on_false, .. } => {
            let Operand::Val(base_v) = *on_false else {
                return Err(ExportError::NoLegalCandidates {
                    block,
                    inst: inst.id,
                    op_debug: "Select on_false must be legalized to Val".into(),
                });
            };
            let dst_v = inst.results[0];
            let mut mov_cands = match_op_rules(
                block,
                inst,
                OpKind::Mov,
                &[(*on_true)],
                &[dst_v],
                poked_imms,
                rules,
                cfg,
                false,
            )?;
            for c in &mut mov_cands {
                c.rmw_pairs.push((base_v.0, dst_v.0));
            }
            Ok(mov_cands)
        }

        Op::Mov(src) => match_op_rules(block, inst, OpKind::Mov, &[*src], &inst.results, poked_imms, rules, cfg, false),
        Op::Add(a, b) => {
            let mut cands = Vec::new();
            for (x, y) in [(*a, *b), (*b, *a)] {
                cands.extend(match_op_rules(block, inst, OpKind::Add, &[x, y], &inst.results, poked_imms, rules, cfg, false)?);
                // `subxy rD, rX, Y` computes `Y - rX` (silicon-verified for reg, `-rY`, and `#imm`).
                // Offer it for `imm - rX` and `-rX - rY` (forms `addxy` cannot encode in 1 op).
                if let Operand::NegVal(neg_v) = x {
                    if matches!(y, Operand::Imm { .. } | Operand::NegVal(_)) {
                        cands.extend(match_op_rules(
                            block,
                            inst,
                            OpKind::Sub,
                            &[Operand::Val(neg_v), y],
                            &inst.results,
                            poked_imms,
                            rules,
                            cfg,
                            false,
                        )?);
                    }
                }
            }
            dedup_candidates(&mut cands);
            Ok(cands)
        }
        Op::Sub(x, y) => match_op_rules(block, inst, OpKind::Sub, &[*x, *y], &inst.results, poked_imms, rules, cfg, false),
        Op::Add3(a, b, c) => {
            let mut cands = Vec::new();
            for perm in [
                [*a, *b, *c], [*a, *c, *b], [*b, *a, *c],
                [*b, *c, *a], [*c, *a, *b], [*c, *b, *a],
            ] {
                cands.extend(match_op_rules(block, inst, OpKind::Add3, &perm, &inst.results, poked_imms, rules, cfg, false)?);
            }
            dedup_candidates(&mut cands);
            Ok(cands)
        }
        Op::AddH { a, b, .. } => {
            let mut cands = Vec::new();
            for (x, y) in [(*a, *b), (*b, *a)] {
                cands.extend(match_op_rules(block, inst, OpKind::AddH, &[x, y], &inst.results, poked_imms, rules, cfg, false)?);
            }
            dedup_candidates(&mut cands);
            Ok(cands)
        }
        Op::Mul(a, b) => {
            let mut cands = Vec::new();
            for (x, y) in [(*a, *b), (*b, *a)] {
                cands.extend(match_op_rules(block, inst, OpKind::Mul, &[x, y], &inst.results, poked_imms, rules, cfg, false)?);
            }
            dedup_candidates(&mut cands);
            Ok(cands)
        }
        Op::Mad { mul_a, mul_b, addend, sub_prod } => {
            let mut cands = Vec::new();
            for (a, b) in [(*mul_a, *mul_b), (*mul_b, *mul_a)] {
                cands.extend(match_op_rules(
                    block, inst, OpKind::Mad, &[a, b, *addend], &inst.results, poked_imms, rules, cfg, false
                )?);
            }
            // Optional non-RMW MAC fallback (`mac_p1` / `mac_p1w2`) on MC-101 silicon.
            if cfg.allow_mad_on_mac {
                let synth_mac = Inst {
                    op: Op::Mac {
                        p1: Some(MacTerm::Product(*mul_a, *mul_b)),
                        neg_p1: *sub_prod,
                        w: Some(*addend),
                        p2: None,
                        half: false,
                        w_mul_c: false,
                    },
                    ..inst.clone()
                };
                cands.extend(enumerate_mac_candidates(block, &synth_mac, poked_imms, rules, cfg)?);
            }
            dedup_candidates(&mut cands);
            Ok(cands)
        }
        // Law 14 (`ymacd`, probe P4): operands bind in rule order
        // [X, dest_read(D), Y]; results [rD = X*Y, rY = rY + X*rD_pre].
        Op::Ymacd { x, y, d } => match_op_rules(
            block, inst, OpKind::Ymacd, &[*x, *d, *y], &inst.results, poked_imms, rules, cfg, false
        ),
        // f6 shadow bank (measured 2026-12-21 + program-level A/B 2026-12-24):
        // SAVE binds the pre-bundle register via dest_read(D) (1 word, unit B);
        // POP/PEEK have no encoded inputs — the SSA `tok` edge is the scheduler
        // ordering, not an encoding field.
        Op::ShadowSave { v, .. } => match_op_rules(
            block, inst, OpKind::ShadowSave, &[Operand::Val(*v)], &inst.results, poked_imms, rules, cfg, false
        ),
        Op::ShadowPop { tok, .. } => match_op_rules(
            block, inst, OpKind::ShadowPop, &[Operand::Val(*tok)], &inst.results, poked_imms, rules, cfg, false
        ),
        Op::ShadowPeek { tok } => match_op_rules(
            block, inst, OpKind::ShadowPeek, &[Operand::Val(*tok)], &inst.results, poked_imms, rules, cfg, false
        ),
        Op::ShadowNoop { .. } => match_op_rules(
            block, inst, OpKind::ShadowNoop, &[], &inst.results, poked_imms, rules, cfg, false
        ),
        Op::MarkerNoop { .. } => match_op_rules(
            block, inst, OpKind::MarkerNoop, &[], &inst.results, poked_imms, rules, cfg, false
        ),
        Op::Mac { .. } => enumerate_mac_candidates(block, inst, poked_imms, rules, cfg),
        Op::Newton { d, d1, y } => match_op_rules(
            block, inst, OpKind::Newton, &[Operand::Val(*d), Operand::Val(*d1), Operand::Val(*y)],
            &inst.results, poked_imms, rules, cfg, false
        ),
        Op::Newton1 { d, d1, y } => match_op_rules(
            block, inst, OpKind::Newton1, &[Operand::Val(*d), Operand::Val(*d1), Operand::Val(*y)],
            &inst.results, poked_imms, rules, cfg, false
        ),
        Op::Min(a, b) => {
            let mut cands = Vec::new();
            for (x, y) in [(*a, *b), (*b, *a)] {
                cands.extend(match_op_rules(block, inst, OpKind::Min, &[x, y], &inst.results, poked_imms, rules, cfg, false)?);
            }
            dedup_candidates(&mut cands);
            Ok(cands)
        }
        Op::Max(a, b) => {
            let mut cands = Vec::new();
            for (x, y) in [(*a, *b), (*b, *a)] {
                cands.extend(match_op_rules(block, inst, OpKind::Max, &[x, y], &inst.results, poked_imms, rules, cfg, false)?);
            }
            dedup_candidates(&mut cands);
            Ok(cands)
        }
        Op::Abs(a) => match_op_rules(block, inst, OpKind::Abs, &[*a], &inst.results, poked_imms, rules, cfg, false),
        Op::MaxAbs(x, y) => match_op_rules(block, inst, OpKind::MaxAbs, &[Operand::Val(*x), *y], &inst.results, poked_imms, rules, cfg, false),
        Op::AbsAdd(x, y) => match_op_rules(block, inst, OpKind::AbsAdd, &[Operand::Val(*x), *y], &inst.results, poked_imms, rules, cfg, false),
        Op::SubAbs { x, y } => match_op_rules(block, inst, OpKind::SubAbs, &[Operand::Val(*x), *y], &inst.results, poked_imms, rules, cfg, false),
        Op::ScalePow2 { x, .. } => match_op_rules(block, inst, OpKind::ScalePow2, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::Frexp(x) => match_op_rules(block, inst, OpKind::Frexp, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::Ldexp { x, exp } => match_op_rules(block, inst, OpKind::Ldexp, &[Operand::Val(*x), Operand::Val(*exp)], &inst.results, poked_imms, rules, cfg, false),
        Op::Bitwise { x, y, .. } => match_op_rules(block, inst, OpKind::Bitwise, &[Operand::Val(*x), *y], &inst.results, poked_imms, rules, cfg, false),
        Op::Bic { x, y } => match_op_rules(block, inst, OpKind::Bic, &[Operand::Val(*x), *y], &inst.results, poked_imms, rules, cfg, false),
        Op::PhAdd(a, b) => match_op_rules(block, inst, OpKind::PhAdd, &[Operand::Val(*a), Operand::Val(*b)], &inst.results, poked_imms, rules, cfg, false),
        Op::PhSub(a, b) => match_op_rules(block, inst, OpKind::PhSub, &[Operand::Val(*a), Operand::Val(*b)], &inst.results, poked_imms, rules, cfg, false),
        Op::PhAbs(x) => match_op_rules(block, inst, OpKind::PhAbs, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::PhClamp(x) => match_op_rules(block, inst, OpKind::PhClamp, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::PhWrap(x) => match_op_rules(block, inst, OpKind::PhWrap, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::Frac(x) => match_op_rules(block, inst, OpKind::Frac, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::FloorQ14(x) => match_op_rules(block, inst, OpKind::FloorQ14, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::PhTri(x) => match_op_rules(block, inst, OpKind::PhTri, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::PhMod2(x) => match_op_rules(block, inst, OpKind::PhMod2, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::PhNeg(x) => match_op_rules(block, inst, OpKind::PhNeg, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::DivSeed { num, den } => match_op_rules(block, inst, OpKind::DivSeed, &[Operand::Val(*num), Operand::Val(*den)], &inst.results, poked_imms, rules, cfg, false),
        Op::RecipSeed(x) => match_op_rules(block, inst, OpKind::RecipSeed, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::SqrtSplit(x) => match_op_rules(block, inst, OpKind::SqrtSplit, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::ExpSplit(x) => match_op_rules(block, inst, OpKind::ExpSplit, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::Log2Split(x) => match_op_rules(block, inst, OpKind::Log2Split, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::AtanhSplit(x) => match_op_rules(block, inst, OpKind::AtanhSplit, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::Sign(x) => match_op_rules(block, inst, OpKind::Sign, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::Floor(x) => match_op_rules(block, inst, OpKind::Floor, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::Ceil(x) => match_op_rules(block, inst, OpKind::Ceil, &[Operand::Val(*x)], &inst.results, poked_imms, rules, cfg, false),
        Op::ReadF5 { .. } => match_op_rules(block, inst, OpKind::ReadF5, &[], &inst.results, poked_imms, rules, cfg, false),
        Op::AddHMod512 { d, .. } => match_op_rules(block, inst, OpKind::AddHMod512, &[Operand::Val(*d)], &inst.results, poked_imms, rules, cfg, false),
        Op::LoadDirect(r) => {
            ensure_fixed_memref(block, inst.id, *r)?;
            let mut cands =
                match_op_rules(block, inst, OpKind::LoadDirect, &[], &inst.results, poked_imms, rules, cfg, false)?;
            prune_slot_form_when_fixed(&mut cands);
            Ok(cands)
        }
        Op::StoreDirect { addr, val } => {
            ensure_fixed_memref(block, inst.id, *addr)?;
            let mut cands =
                match_op_rules(block, inst, OpKind::StoreDirect, &[*val], &[], poked_imms, rules, cfg, false)?;
            prune_slot_form_when_fixed(&mut cands);
            Ok(cands)
        }
        Op::LoadIndexed { .. } => {
            let mut cands = match_op_rules(block, inst, OpKind::LoadIndexed, &[], &inst.results, poked_imms, rules, cfg, false)?;
            prune_slot_form_when_fixed(&mut cands);
            Ok(cands)
        }
        Op::StoreIndexed { val, .. } => {
            let mut cands = match_op_rules(block, inst, OpKind::StoreIndexed, &[*val], &[], poked_imms, rules, cfg, false)?;
            prune_slot_form_when_fixed(&mut cands);
            Ok(cands)
        }
        Op::LoadRegIndirect { addr, .. } => match_op_rules(block, inst, OpKind::LoadRegIndirect, &[Operand::Val(*addr)], &inst.results, poked_imms, rules, cfg, false),
        Op::StoreRegIndirect { addr, val, .. } => match_op_rules(block, inst, OpKind::StoreRegIndirect, &[Operand::Val(*addr), *val], &[], poked_imms, rules, cfg, false),
        Op::SetHReg { val, .. } => match_op_rules(block, inst, OpKind::SetHReg, &[*val], &[], poked_imms, rules, cfg, false),
        Op::TapRequest { addr, .. } => match_op_rules(block, inst, OpKind::TapRequest, &[Operand::Val(*addr)], &[], poked_imms, rules, cfg, false),
        Op::Dsp6EnvWrite { val, .. } => match_op_rules(block, inst, OpKind::Dsp6EnvWrite, &[*val], &[], poked_imms, rules, cfg, false),
        Op::Cmp(a, b) => match_op_rules(block, inst, OpKind::Cmp, &[Operand::Val(*a), *b], &[], poked_imms, rules, cfg, false),
        Op::SetFlags { .. } => match_op_rules(block, inst, OpKind::SetFlags, &[], &[], poked_imms, rules, cfg, false),
    }
}

fn enumerate_mac_candidates(
    block: BlockId,
    inst: &Inst,
    poked_imms: &[PokedDecl],
    rules: &EmittableRules<'_>,
    cfg: &ExportConfig,
) -> Result<Vec<CandidateJson>, ExportError> {
    let Op::Mac { p1, neg_p1, w, p2, half, .. } = &inst.op else { unreachable!() };
    let p1_perms = mac_term_perms(*p1);
    let p2_perms = mac_term_perms(*p2);

    let mut cands = Vec::new();
    let try_order = |t1: &Option<MacTerm>, t2: &Option<MacTerm>| -> Result<Vec<CandidateJson>, ExportError> {
        let mut flat = Vec::new();
        push_term_ops(*t1, &mut flat);
        if let Some(wv) = *w {
            flat.push(wv);
        }
        push_term_ops(*t2, &mut flat);
        match_op_rules(block, inst, OpKind::Mac, &flat, &inst.results, poked_imms, rules, cfg, false)
    };

    // Law 17 (probe P6): hardware `mac_p1p2` computes `rX*Y + W*C + Z` (the W
    // field FACTORS the P2 C-term). To emit a tree op `p1 + Wt + Ct*Zt` on it,
    // bind (W, C, Z) = (Zt, Ct, Wt): hardware evaluates p1 + Zt*Ct + Wt. This
    // keeps the C-factor in the C field (where NegVal/negation is legal) and
    // swaps the two plain addends between the W and Z fields.
    let try_order_wmul = |t1: &Option<MacTerm>, t2: &Option<MacTerm>| -> Result<Vec<CandidateJson>, ExportError> {
        if let (Some(wv), Some(MacTerm::Product(c, z))) = (*w, *t2) {
            let mut flat = Vec::new();
            push_term_ops(*t1, &mut flat);
            flat.push(z);
            flat.push(c);
            flat.push(wv);
            return match_op_rules(block, inst, OpKind::Mac, &flat, &inst.results, poked_imms, rules, cfg, true);
        }
        Ok(Vec::new())
    };

    for t1 in &p1_perms {
        for t2 in &p2_perms {
            cands.extend(try_order(t1, t2)?);
            cands.extend(try_order_wmul(t1, t2)?);
            // If `!neg_p1`, P1 and P2 are interchangeable (lets an imm coefficient land on P2).
            if !*neg_p1 && t1.is_some() && t2.is_some() {
                cands.extend(try_order(t2, t1)?);
                cands.extend(try_order_wmul(t2, t1)?);
            }
        }
    }
    let _ = half;
    dedup_candidates(&mut cands);
    Ok(cands)
}

fn mac_term_perms(term: Option<MacTerm>) -> Vec<Option<MacTerm>> {
    match term {
        None => vec![None],
        Some(MacTerm::Single(a)) => vec![Some(MacTerm::Single(a))],
        Some(MacTerm::Product(a, b)) => {
            vec![Some(MacTerm::Product(a, b)), Some(MacTerm::Product(b, a))]
        }
    }
}

fn push_term_ops(term: Option<MacTerm>, out: &mut Vec<Operand>) {
    match term {
        None => {}
        Some(MacTerm::Single(a)) => out.push(a),
        Some(MacTerm::Product(a, b)) => {
            out.push(a);
            out.push(b);
        }
    }
}

fn match_op_rules(
    _block: BlockId,
    inst: &Inst,
    kind: OpKind,
    operands: &[Operand],
    results: &[ValueId],
    poked_imms: &[PokedDecl],
    rules: &EmittableRules<'_>,
    cfg: &ExportConfig,
    wswap: bool,
) -> Result<Vec<CandidateJson>, ExportError> {
    let Some(list) = rules.by_op.get(&kind) else { return Ok(Vec::new()) };
    let mut out = Vec::new();

    for er in list {
        if !attrs_compatible(&inst.op, er) {
            continue;
        }
        // Law 17 (`w_mul_c` rules, e.g. `mac_p1p2`): bind ONLY the swapped
        // flat (W, C, Z) = (Ct, Zt, Wt) built by `enumerate_mac_candidates`;
        // plain flats are for `w_mul_c == false` rules only.
        if er.mapping.attrs.w_mul_c != wswap {
            continue;
        }

        if let Some(cand) = try_bind_rule(er, &inst.op, operands, results, poked_imms, cfg) {
            out.push(cand);
        }
    }
    Ok(out)
}

fn attrs_compatible(op: &Op, er: &EmittableRule<'_>) -> bool {
    let a: &OpAttrs = &er.mapping.attrs;
    match op {
        Op::AddH { hreg, .. } | Op::SetHReg { hreg, .. } => a.hreg == Some(*hreg as u8),
        Op::Mad { sub_prod, .. } => a.sub_prod == *sub_prod,
        Op::Mac { p1, neg_p1, w, p2, half, .. } => {
            // The rule's `w_mul_c` flag is gated by the `wswap` parameter in
            // `match_op_rules` (plain flats bind `w_mul_c = false` rules,
            // swapped flats bind `w_mul_c = true` rules), so it is not checked
            // here; the structural fields are formula-independent.
            a.neg_p1 == *neg_p1
                && a.has_w == w.is_some()
                && a.half == *half
                && term_shape(*p1) == a.p1_shape.unwrap_or(TermShape::None)
                && term_shape(*p2) == a.p2_shape.unwrap_or(TermShape::None)
        }
        Op::ScalePow2 { shift, .. } => {
            let sign = a.shift_sign.unwrap_or(1);
            let bias = a.shift_bias.unwrap_or(0);
            let raw = (*shift - bias) * sign;
            (0..=15).contains(&raw)
        }
        Op::Bitwise { op: bop, .. } => a.bit_op.map(Into::into) == Some(*bop),
        Op::LoadDirect(MemRef::Fixed(addr)) | Op::StoreDirect { addr: MemRef::Fixed(addr), .. } => {
            if er.var.uses_slot.unwrap_or(false) {
                true // `ld`/`st` with 16-bit `[ref]` covers any bank/offset
            } else if let Some(b) = a.bank {
                if addr.bank as u8 != b {
                    return false;
                }
                if let Some(stride) = a.table_stride {
                    addr.offset < (stride as u16) * 8 // `ldb5d`/`ldb5ds`: N in 0..7, Y in 0..15
                } else {
                    let base = a.bank_base.unwrap_or(0);
                    addr.offset >= base && addr.offset < base + 16
                }
            } else {
                false
            }
        }
        Op::LoadIndexed { bank, hreg, offset, post_inc } | Op::StoreIndexed { bank, hreg, offset, post_inc, .. } => {
            if er.var.uses_slot.unwrap_or(false) {
                // `ldf`/`stf` (mode 0xff, Law 27): 16-bit ref word encodes
                // `(bank << 13) | (post_inc << 12) | ((hreg - 4) << 10) | offset10`.
                matches!(*hreg as u8, 4..=7) && *offset < 1024
            } else {
                a.bank == Some(*bank as u8)
                    && a.hreg == Some(*hreg as u8)
                    && a.post_inc == *post_inc
                    && *offset < 16
            }
        }
        Op::LoadRegIndirect { bank, .. } | Op::StoreRegIndirect { bank, .. } => {
            a.bank == Some(*bank as u8)
        }
        Op::TapRequest { dest_hreg, width, .. } => {
            a.hreg == Some(*dest_hreg as u8)
                && a.tap_width.map(Into::into) == Some(*width)
        }
        Op::DivSeed { num, den } => {
            if er.var.mnemonic == "divseedr" {
                num == den
            } else {
                true
            }
        }
        _ => true,
    }
}

fn term_shape(t: Option<MacTerm>) -> TermShape {
    match t {
        None => TermShape::None,
        Some(MacTerm::Single(_)) => TermShape::Single,
        Some(MacTerm::Product(_, _)) => TermShape::Product,
    }
}

fn try_bind_rule(
    er: &EmittableRule<'_>,
    op: &Op,
    operands: &[Operand],
    results: &[ValueId],
    poked_imms: &[PokedDecl],
    cfg: &ExportConfig,
) -> Option<CandidateJson> {
    let mut imm_byte_sizes = Vec::new();
    let mut imm_fields: Vec<String> = Vec::new();
    let mut imm_idents: Vec<String> = Vec::new();
    let mut rmw_pairs = Vec::new();
    let mut fixed_regs: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut adj_regs = Vec::new();
    let mut field_to_in_val: BTreeMap<&str, ValueId> = BTreeMap::new();
    let mut field_to_out_val: BTreeMap<&str, ValueId> = BTreeMap::new();

    // Pre-record primary output fields so RMW / FieldOffset bindings can link to them.
    for (ob, &rv) in er.mapping.outputs.iter().zip(results.iter()) {
        if let OutputBind::Field { name } = ob {
            field_to_out_val.insert(name.as_str(), rv);
        }
    }

    let mut op_idx = 0usize;
    for bind in &er.mapping.inputs {
        match bind {
            InputBind::RefSlot | InputBind::UnitFlags => continue,

            InputBind::Pow2Const { bias, .. } => {
                // Transfer unit `pow2` / `pow2_lo`: matches only exact power-of-two Imms!
                let Operand::Imm(word, _) = operands.get(op_idx).copied()? else { return None };
                op_idx += 1;
                let matched = (0i8..=15).any(|y| {
                    let exp = y + *bias;
                    exp <= 8 && DspWord::pow2(exp) == word
                });
                if !matched {
                    return None;
                }
            }

            InputBind::ImplicitReg { reg } => {
                let Operand::Val(v) = operands.get(op_idx).copied()? else { return None };
                op_idx += 1;
                fixed_regs.push((v.0, vec![*reg]));
            }

            InputBind::DestRead { field } => {
                let Operand::Val(v) = operands.get(op_idx).copied()? else { return None };
                op_idx += 1;
                field_to_in_val.insert(field.as_str(), v);
                if let Some(&out_v) = field_to_out_val.get(field.as_str()) {
                    rmw_pairs.push((v.0, out_v.0));
                }
            }

            InputBind::FieldOffset { name, offset } => {
                let Operand::Val(v) = operands.get(op_idx).copied()? else { return None };
                op_idx += 1;
                if let Some(&base_v) = field_to_in_val
                    .get(name.as_str())
                    .or_else(|| field_to_out_val.get(name.as_str()))
                {
                    adj_regs.push((base_v.0, v.0, *offset));
                }
            }

            InputBind::NegField { name } => {
                // `minn` / `maxn` negate `rX` in hardware -> require `Operand::NegVal`.
                let Operand::NegVal(v) = operands.get(op_idx).copied()? else { return None };
                op_idx += 1;
                field_to_in_val.insert(name.as_str(), v);
                apply_isa_reg_restrictions(er, name, v, &mut fixed_regs);
            }

            InputBind::Field { name } => {
                let operand = operands.get(op_idx).copied()?;
                op_idx += 1;
                let is_coef_imm = er.fam.name == "mac" && name == "C" && er.var.coef_bits.is_some();
                // Measured law (2026-12-24, 1,567-seg imm-position histogram): mac `C`
                // carries an immediate ONLY on the `c1/c2/c3` forms with declared
                // `coef_bits` (widths 16/24/32, corpus-confirmed); on every other
                // mac variant `C` is REGISTER-ONLY (0 C-position imms corpus-wide).
                // Without this gate the law-17 (W,C,Z) swap bound poked imms to the
                // C field of plain `mac_p1p2`, emitting words stock never emits and
                // corrupting the full-program cert (edsl writes at stock-zero cells).
                if er.fam.name == "mac" && name == "C" && er.var.coef_bits.is_none() {
                    match operand {
                        Operand::Imm(..) | Operand::Poked(..) => return None,
                        _ => {}
                    }
                }
                let mode_is_sel = er.var.mode_is_selector.unwrap_or(er.fam.mode_is_selector);
                let field_allows_imm = is_coef_imm
                    || (!mode_is_sel
                        && er.fam.operands.iter().any(|o| o.name == *name && o.immediate)
                        && !when_forces_reg_mode(er.var, name));

                match operand {
                    Operand::Val(v) => {
                        if is_coef_imm {
                            return None; // immediate-coefficient MAC variant cannot take reg C
                        }
                        if (er.var.when.get("mode").and_then(|m| m.get("ge")).is_some()
                            || er.var.when.get("modeY").and_then(|m| m.get("ge")).is_some())
                            && name == "Y"
                        {
                            // immediate-only variant (`absyi`, `and1i`, ...) and the
                            // law-24 veto (narrowed 2026-12-27 by the Y[3] probe): it
                            // fires ONLY on `modeY >= 1` y-family macs
                            // (`mac_p1p2c0y`/`wp2c0y`), whose encoding is
                            // immediate-Y-by-construction (modeY 0 words decode to
                            // the register-form family). The register-Y PRODUCT
                            // variants `mac_p1p2c0r`/`mac_p1p2wp2c0r` (modeY = 0,
                            // Y nibble = 8 + reg, product gate = Y[3], measured
                            // 2026-12-27 DSP5 chan 4) carry NO `modeY.ge` selector
                            // and bind register Y here, as intended.
                            return None;
                        }
                        field_to_in_val.insert(name.as_str(), v);
                        apply_isa_reg_restrictions(er, name, v, &mut fixed_regs);
                    }
                    Operand::NegVal(v) => {
                        if is_coef_imm {
                            return None; // immediate-coefficient MAC variant cannot take negated reg C
                        }
                        if (er.var.when.get("mode").and_then(|m| m.get("ge")).is_some()
                            || er.var.when.get("modeY").and_then(|m| m.get("ge")).is_some())
                            && name == "Y"
                        {
                            return None; // immediate-only variant / law-24 y-form veto
                        }
                        if !field_supports_negation(er, name) {
                            return None;
                        }
                        field_to_in_val.insert(name.as_str(), v);
                        apply_isa_reg_restrictions(er, name, v, &mut fixed_regs);
                    }
                    Operand::Imm(word, width) => {
                        if !field_allows_imm {
                            return None;
                        }
                        let bytes = if let Some(cbits) = er.var.coef_bits.filter(|_| is_coef_imm) {
                            let cw = width_from_bits(cbits)?;
                            if cw.truncate(word) != word {
                                return None; // would lose precision
                            }
                            cbits / 8
                        } else if cfg.preserve_imm_widths {
                            width.bits() / 8
                        } else {
                            narrowest_imm_bytes(word)
                        };
                        imm_byte_sizes.push(bytes);
                        imm_fields.push(name.to_string());
                        imm_idents.push(format!("imm{:08x}", word.to_raw()));
                    }
                    Operand::Poked(pid) => {
                        if !field_allows_imm {
                            return None;
                        }
                        let decl = &poked_imms[pid.0 as usize];
                        if let Some(cbits) = er.var.coef_bits.filter(|_| is_coef_imm) {
                            if decl.width.bits() != cbits {
                                return None; // poked width must match locked MAC coef width
                            }
                        }
                        imm_byte_sizes.push(decl.width.bits() / 8);
                        imm_fields.push(name.to_string());
                        imm_idents.push(format!("poked{}", pid.0));
                    }
                }
            }
        }
    }

    if op_idx != operands.len() {
        return None;
    }

    // Bind secondary output constraints (`FieldOffset`, `OperandWrite`).
    for (ob, &rv) in er.mapping.outputs.iter().zip(results.iter()) {
        match ob {
            OutputBind::Field { .. } => {}
            OutputBind::FieldOffset { name, offset } => {
                if let Some(&base_v) = field_to_out_val.get(name.as_str()) {
                    adj_regs.push((base_v.0, rv.0, *offset));
                }
            }
            OutputBind::OperandWrite { name } => {
                if let Some(&in_v) = field_to_in_val.get(name.as_str()) {
                    rmw_pairs.push((in_v.0, rv.0));
                }
            }
        }
    }

    // `divseed` requires `X` to be even (`r0, r2, r4, r6`).
    if er.var.mnemonic == "divseed" {
        if let Some(&xv) = field_to_in_val.get("X") {
            fixed_regs.push((xv.0, vec![0, 2, 4, 6]));
        }
    }

    // `absyi` has `when.mode >= 1` (immediate Y only) — already enforced above.
    let f6_y = shadow_f6_y(op);
    // A `f6` candidate WITHOUT a Y selector would silently downgrade the
    // scheduler to the legacy shape-heuristic pairing (cpsat_sched). The
    // bridge maps every `f6` mnemonic from an IR Shadow*/AddHMod512 op, so
    // a new Op variant feeding `f6` must extend `shadow_f6_y` - fail
    // loudly, in release builds too.
    assert!(
        er.var.mnemonic != "f6" || f6_y.is_some(),
        "f6 candidate built from a non-Shadow IR op: no Y selector (extend shadow_f6_y)"
    );
    Some(CandidateJson {
        mnemonic: er.var.mnemonic.clone(),
        unit: er.unit.into(),
        uses_ref: er.var.uses_slot.unwrap_or(false),
        imm_byte_sizes,
        latency: er.mapping.latency_cycles,
        rmw_pairs,
        fixed_regs,
        adj_regs,
        forbidden: er.rule.emit_forbidden,
        imm_fields,
        imm_idents,
        f6_y,
    })
}

fn when_forces_reg_mode(var: &IsaVariant, field: &str) -> bool {
    let key = match field {
        "Y" => if var.when.contains_key("modeY") { "modeY" } else { "mode" },
        "W" => "modeW",
        _ => return false,
    };
    var.when.get(key).and_then(|v| v.as_i64()) == Some(0)
}

fn field_supports_negation(er: &EmittableRule<'_>, field: &str) -> bool {
    let mode_is_sel = er.var.mode_is_selector.unwrap_or(er.fam.mode_is_selector);
    match er.fam.name.as_str() {
        "alu_a" => field == "Y" && !mode_is_sel,
        "alu_b" => field == "Y" && !mode_is_sel && er.var.mnemonic != "divseed" && er.var.mnemonic != "divseedr",
        "mac" => field == "W" || field == "Z", // Y bit 3 is NOT negation (DISCREPANCIES D3)
        _ => false,
    }
}

/// Extract `r0..r3` vs `r4..r7` constraints on `alu_b` variants whose `when.b11_8` pins `X[2]`.
fn apply_isa_reg_restrictions(
    er: &EmittableRule<'_>,
    field: &str,
    val: ValueId,
    fixed_regs: &mut Vec<(u32, Vec<u8>)>,
) {
    if er.fam.name != "alu_b" || field != "X" {
        return;
    }
    if let Some(nib) = er.var.when.get("b11_8").and_then(|v| v.as_i64()) {
        // Nibble bit 0 carries X[2]: even -> r0..r3, odd -> r4..r7 (unless e_family/divseed).
        if nib <= 13 {
            let regs = if (nib & 1) == 0 { vec![0, 1, 2, 3] } else { vec![4, 5, 6, 7] };
            fixed_regs.push((val.0, regs));
        }
    }
}

fn narrowest_imm_bytes(w: DspWord) -> u8 {
    if (w.0 & 0x0000_FFFF) == 0 {
        2
    } else if (w.0 & 0x0000_00FF) == 0 {
        3
    } else {
        4
    }
}

fn width_from_bits(bits: u8) -> Option<ImmWidth> {
    match bits {
        16 => Some(ImmWidth::Imm16),
        24 => Some(ImmWidth::Imm24),
        32 => Some(ImmWidth::Imm32),
        _ => None,
    }
}

/// Slot-form direct transfers (`ld`/`st`/`ldf`/`stf` with a 16-bit `[ref]`
/// slot word) cost the SAME T unit as a compact fixed-address encoding
/// (`ldb5d`/`stb5d`…) PLUS one slot word and one ref slot
/// (`slot_words = n_mac + n_jmp + n_ref`, cpsat_sched.py), so whenever a
/// fixed-address encoding exists for the access, every slot-form candidate
/// is strictly dominated. Offering both lets cpsat pick the slot form on
/// ties and evict the compact encoding (e2e_dpc_ldb5d regression 2026-12-24
/// when `ldf`/`stf` were promoted to `both`). Prune the dominated ones.
fn prune_slot_form_when_fixed(cands: &mut Vec<CandidateJson>) {
    if cands.iter().any(|c| !c.uses_ref) {
        cands.retain(|c| !c.uses_ref);
    }
}

fn dedup_candidates(cands: &mut Vec<CandidateJson>) {
    let mut seen = BTreeSet::new();
    cands.retain(|c| {
        let key = (
            c.mnemonic.clone(),
            c.unit.clone(),
            c.uses_ref,
            c.imm_byte_sizes.clone(),
            c.rmw_pairs.clone(),
            c.fixed_regs.clone(),
            c.adj_regs.clone(),
        );
        seen.insert(key)
    });
}

fn ensure_fixed_memref(block: BlockId, inst: InstId, r: MemRef) -> Result<MemAddr, ExportError> {
    match r {
        MemRef::Fixed(a) => Ok(a),
        MemRef::Sym { .. } => Err(ExportError::UnresolvedSymSlot { block, inst }),
    }
}

// =============================================================================
// 8. Non-SSA `DepEdge` Builder (Address-Disambiguated Memory, HRegs, Flags)
// =============================================================================

#[derive(Default)]
struct BankTracker {
    /// Last writer / readers since last writer per known direct offset.
    direct_write: BTreeMap<u16, (u32, u32)>, // offset -> (inst_id, latency)
    direct_reads: BTreeMap<u16, Vec<u32>>,
    /// Unknown-offset accesses (indexed, reg-indirect, tapreq on Bank 2).
    wild_write: Option<(u32, u32)>,
    wild_reads: Vec<u32>,
    /// IDM lane (`ExportConfig::idm_lane_split`, Bank 2 only): indexed/tapreq
    /// accesses into the 4,096-word IDM window, disjoint from direct addresses.
    idm_write: Option<(u32, u32)>,
    idm_reads: Vec<u32>,
    /// Statically addressed `stb2_8a` stores (`SetHReg` imm base + `Y`):
    /// (IDM cell, inst). Same-cell writes order; DISJOINT cells are
    /// independent (probe_stb2_8a 2026-12-23: exact one word at [h6+Y],
    /// pairs write both words). Indexed reads and wild writes serialize
    /// after all static writes.
    idm_static_cells: Vec<(i64, u32)>,
    idm_static_writes: Vec<u32>,
}

fn build_dep_edges(
    blk: &Block,
    def_inst_of_val: &BTreeMap<u32, u32>,
    cfg: &ExportConfig,
) -> Result<Vec<DepEdgeJson>, ExportError> {
    let mut edges: Vec<DepEdgeJson> = Vec::new();
    let mut add_edge = |src: u32, dst: u32, min_delta: u32, exact: Option<i32>| {
        if src != dst {
            edges.push(DepEdgeJson { src_inst: src, dst_inst: dst, min_delta, exact_delta: exact, soft: false });
        }
    };

    let mut banks: [BankTracker; 8] = core::array::from_fn(|_| BankTracker::default());
    let mut hreg_write: [Option<u32>; 4] = [None; 4];
    // Static IDM base per h-register: `SetHReg` from an exact immediate whose
    // value*16384 is a whole word index (e.g. `imm24(0.25)` -> word 4096),
    // enabling address-precise `stb2_8a` deps (base + Y).
    let mut hreg_static_base: [Option<i64>; 4] = [None; 4];
    let mut hreg_reads: [Vec<u32>; 4] = core::array::from_fn(|_| Vec::new());
    let mut flag_write: [Option<u32>; 5] = [None; 5];
    let mut flag_reads: [Vec<u32>; 5] = core::array::from_fn(|_| Vec::new());
    let mut last_dsp6: Option<u32> = None;
    let mut last_cmp: Option<u32> = None;
    let mut last_barrier: Option<u32> = None;
    // Tier 2b-B: consecutive post-inc indexed stores to the same bank/hreg co-schedule
    // in one bundle (stock:42 `sec1` runs `stb2_8c | stb2_8c` bundles every sample on
    // DSP5; the hardware unit-increment sequences addresses inside the bundle, net +2).
    // Tracked as (inst_id, bank_ix, hreg_ix) of the previous pairable store.
    let mut pair_pending: Option<(u32, usize, usize)> = None;
    // The (store1, store2) pair group stays open for the two pair `cond` unit words
    // (`store_indexed_pair` emits them right after the stores); any other op closes it.
    let mut pair_group: Option<(u32, u32)> = None;

    for inst in &blk.insts {
        let id = inst.id.0;

        // Pairable = unconditional post-inc indexed store on a bank with a 2-write/cycle
        // port cap (Banks 0/1/2/3/6; Banks 4/5 drop both stores at 2W, `operation_uses.md`).
        // Pairable = unconditional post-inc indexed store on a bank with a 2-write/cycle
        // port cap (Banks 0/1/2/3/6; Banks 4/5 drop both stores at 2W, `operation_uses.md`).
        // Gated by `cfg.pair_indexed_stores` (default OFF, see field doc: bare dual-store
        // bundles alias on DSP5; only stock's conds-gated CCTT form writes 2 words).
        let store_key = match &inst.op {
            Op::StoreIndexed { bank, hreg, post_inc: true, .. }
                if cfg.pair_indexed_stores
                    && inst.pred.is_none()
                    && !matches!(bank.index(), 4 | 5) =>
            {
                Some((bank.index(), hreg.index()))
            }
            _ => None,
        };
        let pair_prev = match (store_key, pair_pending) {
            (Some((b, h)), Some((pid, pb, ph))) if pb == b && ph == h => Some(pid),
            _ => None,
        };

        // Every effectful/non-pure op respects prior `Opaque` barriers.
        let eff = inst.op.effects();
        if let Some(bar) = last_barrier {
            if !eff.reads.is_empty() || !eff.writes.is_empty() || inst.pred.is_some() {
                add_edge(bar, id, 1, None);
            }
        }

        // 1. Flag reads from `inst.pred`, `Op::Select`, or `Op::CallIfElse`.
        let pred_cc = match (&inst.op, inst.pred) {
            (Op::Select { cond, .. }, _) | (Op::CallIfElse { cond, .. }, _) => Some(cond.cc),
            (_, Some(p)) => Some(p.cc),
            _ => None,
        };
        if let Some(cc) = pred_cc {
            let groups: Vec<FlagGroup> = match cfg.cc_to_group.and_then(|f| f(cc)) {
                Some(g) => vec![g],
                None => vec![FlagGroup::G1, FlagGroup::G2, FlagGroup::G3, FlagGroup::G4, FlagGroup::G5],
            };
            for g in groups {
                if let Some(w) = flag_write[g.index()] {
                    // Hardware flag law (`test_resched.py`): `setflags -> cond` requires distance 2.
                    add_edge(w, id, 2, None);
                }
                flag_reads[g.index()].push(id);
            }
        }

        // 2. Op-specific resource dependencies.
        match &inst.op {
            Op::LoadDirect(MemRef::Fixed(addr)) => {
                let bt = &mut banks[addr.bank.index()];
                if let Some((w, lat)) = bt.direct_write.get(&addr.offset).copied() {
                    add_edge(w, id, lat, None);
                }
                if let Some((w, lat)) = bt.wild_write {
                    add_edge(w, id, lat, None);
                }
                bt.direct_reads.entry(addr.offset).or_default().push(id);
            }
            Op::StoreDirect { addr: MemRef::Fixed(addr), .. } => {
                let bt = &mut banks[addr.bank.index()];
                if let Some((w, lat)) = bt.direct_write.get(&addr.offset).copied() {
                    add_edge(w, id, lat, None);
                }
                if let Some((w, lat)) = bt.wild_write {
                    add_edge(w, id, lat, None);
                }
                if let Some(rs) = bt.direct_reads.remove(&addr.offset) {
                    for r in rs { add_edge(r, id, 1, None); }
                }
                for &r in &bt.wild_reads {
                    add_edge(r, id, 1, None);
                }
                bt.direct_write.insert(addr.offset, (id, 1));
            }
            Op::LoadIndexed { bank, hreg, post_inc, .. } => {
                if let Some(w) = hreg_write[hreg.index()] { add_edge(w, id, 1, None); }
                if *post_inc {
                    for &r in &hreg_reads[hreg.index()] { add_edge(r, id, 1, None); }
                    hreg_reads[hreg.index()].clear();
                    hreg_write[hreg.index()] = Some(id);
                } else {
                    hreg_reads[hreg.index()].push(id);
                }
                let bt = &mut banks[bank.index()];
                if cfg.idm_lane_split && bank.index() == 2 {
                    // IDM lane: indexed reads alias prior indexed/tapreq/indirect
                    // writes, not direct-address RAM stores.
                    if let Some((w, lat)) = bt.idm_write { add_edge(w, id, lat, None); }
                    if let Some((w, lat)) = bt.wild_write { add_edge(w, id, lat, None); }
                    for &w in &bt.idm_static_writes { add_edge(w, id, 1, None); }
                    bt.idm_reads.push(id);
                } else {
                    for &(w, lat) in bt.direct_write.values() { add_edge(w, id, lat, None); }
                    if let Some((w, lat)) = bt.wild_write { add_edge(w, id, lat, None); }
                    bt.wild_reads.push(id);
                }
            }
            Op::StoreIndexed { bank, hreg, offset, post_inc, .. } => {
                // In a pair, the partner is the immediate predecessor and its hreg/bank
                // chain edges are replaced by the exact-delta-0 same-bundle edge
                // (hardware unit-increment gives consecutive addresses in-bundle).
                let pid = pair_prev.unwrap_or(u32::MAX);
                if let Some(w) = hreg_write[hreg.index()] {
                    if w != pid {
                        add_edge(w, id, 1, None);
                    }
                }
                if *post_inc {
                    for &r in &hreg_reads[hreg.index()] { add_edge(r, id, 1, None); }
                    hreg_reads[hreg.index()].clear();
                    hreg_write[hreg.index()] = Some(id);
                } else {
                    hreg_reads[hreg.index()].push(id);
                }
                let bt = &mut banks[bank.index()];
                if cfg.idm_lane_split && bank.index() == 2 {
                    // Address-precise lane for statically addressed `stb2_8a`
                    // stores (non-chained, base from a `SetHReg` imm, Y < 16):
                    // each writes EXACTLY ONE word at base+Y (probe_stb2_8a),
                    // so stores to disjoint cells are INDEPENDENT (the win:
                    // cpsat absorbs them into slack T slots); only same-cell
                    // writes serialize. Dynamic accesses keep the full chain.
                    let static_cell = if !post_inc && *offset < 16 {
                        hreg_static_base[hreg.index()].map(|b| b + i64::from(*offset))
                    } else {
                        None
                    };
                    if let Some(cell) = static_cell {
                        for &(c, w) in &bt.idm_static_cells {
                            if c == cell {
                                add_edge(w, id, 1, None);
                            }
                        }
                        if let Some((w, lat)) = bt.idm_write {
                            if w != pid {
                                add_edge(w, id, lat, None);
                            }
                        }
                        if let Some((w, lat)) = bt.wild_write {
                            if w != pid {
                                add_edge(w, id, lat, None);
                            }
                        }
                        for &r in &bt.wild_reads { add_edge(r, id, 1, None); }
                        for r in bt.idm_reads.drain(..) { add_edge(r, id, 1, None); }
                        bt.idm_static_cells.push((cell, id));
                        bt.idm_static_writes.push(id);
                        if pair_prev.is_some() {
                            add_edge(pid, id, 0, Some(0));
                        }
                        // Loop-tail pair bookkeeping for a non-pairable store.
                        pair_pending = None;
                        pair_group = None;
                        continue;
                    }
                    // IDM lane: serialize against prior indexed/tapreq/indirect
                    // writes and pending indirect reads only; direct RAM traffic
                    // (raw >= 0x2000) cannot alias the IDM window (raw 0..4095).
                    for &w in &bt.idm_static_writes { add_edge(w, id, 1, None); }
                    if let Some((w, lat)) = bt.idm_write {
                        if w != pid {
                            add_edge(w, id, lat, None);
                        }
                    }
                    if let Some((w, lat)) = bt.wild_write {
                        if w != pid {
                            add_edge(w, id, lat, None);
                        }
                    }
                    for &r in &bt.wild_reads { add_edge(r, id, 1, None); }
                    for r in bt.idm_reads.drain(..) { add_edge(r, id, 1, None); }
                    bt.idm_write = Some((id, 1));
                } else {
                    for &(w, lat) in bt.direct_write.values() { add_edge(w, id, lat, None); }
                    if let Some((w, lat)) = bt.wild_write {
                        if w != pid {
                            add_edge(w, id, lat, None);
                        }
                    }
                    for rs in bt.direct_reads.values() { for &r in rs { add_edge(r, id, 1, None); } }
                    for &r in &bt.wild_reads { add_edge(r, id, 1, None); }
                    bt.direct_write.clear();
                    bt.direct_reads.clear();
                    bt.wild_reads.clear();
                    bt.wild_write = Some((id, 1));
                }
                if pair_prev.is_some() {
                    add_edge(pid, id, 0, Some(0));
                }
            }
            Op::LoadRegIndirect { bank, .. } => {
                let bt = &mut banks[bank.index()];
                for &(w, lat) in bt.direct_write.values() { add_edge(w, id, lat, None); }
                if let Some((w, lat)) = bt.idm_write { add_edge(w, id, lat, None); }
                if let Some((w, lat)) = bt.wild_write { add_edge(w, id, lat, None); }
                bt.wild_reads.push(id);
            }
            Op::StoreRegIndirect { bank, .. } => {
                let bt = &mut banks[bank.index()];
                for &w in &bt.idm_static_writes { add_edge(w, id, 1, None); }
                for &(w, lat) in bt.direct_write.values() { add_edge(w, id, lat, None); }
                if let Some((w, lat)) = bt.idm_write { add_edge(w, id, lat, None); }
                if let Some((w, lat)) = bt.wild_write { add_edge(w, id, lat, None); }
                for rs in bt.direct_reads.values() { for &r in rs { add_edge(r, id, 1, None); } }
                for &r in &bt.wild_reads { add_edge(r, id, 1, None); }
                bt.direct_write.clear();
                bt.direct_reads.clear();
                bt.wild_reads.clear();
                // An indirect write can land in the IDM window: cross-lane.
                bt.idm_write = Some((id, 1));
                bt.wild_write = Some((id, 1));
            }
            Op::AddH { hreg, .. } | Op::AddHMod512 { hreg, .. } => {
                if let Some(w) = hreg_write[hreg.index()] { add_edge(w, id, 1, None); }
                hreg_reads[hreg.index()].push(id);
            }
            Op::SetHReg { hreg, val } => {
                let hi = hreg.index();
                if let Some(w) = hreg_write[hi] { add_edge(w, id, 1, None); }
                for r in hreg_reads[hi].drain(..) { add_edge(r, id, 1, None); }
                hreg_write[hi] = Some(id);
                hreg_static_base[hi] = match val {
                    Operand::Imm(w, _) => {
                        let cells = w.to_f64() * 16384.0;
                        if cells.fract() == 0.0 && cells >= 0.0 { Some(cells as i64) } else { None }
                    }
                    _ => None,
                };
            }
            Op::TapRequest { dest_hreg, .. } => {
                let hi = dest_hreg.index();
                if let Some(w) = hreg_write[hi] { add_edge(w, id, 1, None); }
                hreg_reads[hi].push(id);
                let bt = &mut banks[MemBank::Bank2.index()];
                for &w in &bt.idm_static_writes { add_edge(w, id, 1, None); }
                for &(w, lat) in bt.direct_write.values() { add_edge(w, id, lat, None); }
                if let Some((w, lat)) = bt.idm_write { add_edge(w, id, lat, None); }
                if let Some((w, lat)) = bt.wild_write { add_edge(w, id, lat, None); }
                for rs in bt.direct_reads.values() { for &r in rs { add_edge(r, id, 1, None); } }
                for &r in &bt.wild_reads { add_edge(r, id, 1, None); }
                for r in bt.idm_reads.drain(..) { add_edge(r, id, 1, None); }
                bt.direct_write.clear();
                bt.direct_reads.clear();
                bt.wild_reads.clear();
                // The tap port reads/writes the IDM window (lane) + conservatively RAM.
                bt.idm_write = Some((id, cfg.tap_latency.max(1)));
                bt.wild_write = Some((id, cfg.tap_latency.max(1)));
            }
            Op::Dsp6EnvWrite { .. } => {
                if let Some(prev) = last_dsp6 { add_edge(prev, id, 1, None); }
                last_dsp6 = Some(id);
            }
            Op::Cmp(..) => {
                if let Some(prev) = last_cmp { add_edge(prev, id, 1, None); }
                last_cmp = Some(id);
            }
            Op::Cond { .. } => {
                // Tier 2b-B pair cond: pin this cond unit word into the (store1, store2)
                // pair bundle (exact delta 0; stock CCTT class-0x3b0 pair form).
                if let Some((s1, s2)) = pair_group {
                    add_edge(s1, id, 0, Some(0));
                    add_edge(s2, id, 0, Some(0));
                }
            }
            Op::SetFlags { group, src } => {
                // Same-cycle link to the unit whose flags are being latched!
                let producer = match src {
                    Some(v) => def_inst_of_val.get(&v.0).copied(),
                    None => last_cmp,
                };
                let Some(prod_id) = producer else {
                    return Err(ExportError::MissingSetFlagsProducer { block: blk.id, inst: inst.id });
                };
                add_edge(prod_id, id, 0, Some(0));

                let gi = group.index();
                if let Some(w) = flag_write[gi] { add_edge(w, id, 1, None); }
                for r in flag_reads[gi].drain(..) { add_edge(r, id, 1, None); }
                flag_write[gi] = Some(id);
            }
            Op::Call { .. } | Op::CallIfElse { .. } | Op::TailCall { .. } | Op::Ret { .. }
            | Op::Opaque { .. } => {
                // Full barrier against all prior tracked state.
                for bt in &mut banks {
                    let idm_pass = cfg.idm_lane_split && cfg.idm_cross_barrier;
                    for &(w, lat) in bt.direct_write.values() { add_edge(w, id, lat, None); }
                    if !idm_pass {
                        if let Some((w, lat)) = bt.idm_write { add_edge(w, id, lat, None); }
                    }
                    if let Some((w, lat)) = bt.wild_write { add_edge(w, id, lat, None); }
                    for rs in bt.direct_reads.values() { for &r in rs { add_edge(r, id, 1, None); } }
                    for &r in &bt.wild_reads { add_edge(r, id, 1, None); }
                    if !idm_pass {
                        for r in bt.idm_reads.drain(..) { add_edge(r, id, 1, None); }
                    }
                    bt.direct_write.clear();
                    bt.direct_reads.clear();
                    bt.wild_reads.clear();
                    if !idm_pass {
                        bt.idm_write = Some((id, 1));
                    }
                    bt.wild_write = Some((id, 1));
                }
                for hi in 0..4 {
                    if let Some(w) = hreg_write[hi] { add_edge(w, id, 1, None); }
                    for r in hreg_reads[hi].drain(..) { add_edge(r, id, 1, None); }
                    hreg_write[hi] = Some(id);
                }
                for gi in 0..5 {
                    if let Some(w) = flag_write[gi] { add_edge(w, id, 1, None); }
                    for r in flag_reads[gi].drain(..) { add_edge(r, id, 1, None); }
                    flag_write[gi] = Some(id);
                }
                if let Some(prev) = last_dsp6 { add_edge(prev, id, 1, None); }
                last_dsp6 = Some(id);
                last_barrier = Some(id);
            }
            _ => {}
        }

        // Alternate: the second member of a pair does not seed the next pair, so exact
        // edges form disjoint 2-store groups (4+ stores in one bundle = 4W = dropped).
        pair_pending = if store_key.is_some() && pair_prev.is_none() {
            store_key.map(|(b, h)| (id, b, h))
        } else {
            None
        };
        // Keep the completed pair group open across consecutive pair `cond` ops; any
        // other op (or new store) closes it.
        pair_group = if let Some(pid) = pair_prev {
            Some((pid, id))
        } else if matches!(inst.op, Op::Cond { .. }) {
            pair_group
        } else {
            None
        };
    }
    // Release the `edges` borrow held by the edge emitter so the post-loop
    // passes can inspect and extend `edges` directly.
    drop(add_edge);

    // Stereo-pair co-locate: pair members tagged by the `stereo` sugar (see
    // `STEREO_COLOCATE_TAG`) get a hard same-bundle pin, the mechanism that
    // buys stock's stereo density (`ld` x2642, `st` x1350, `mac_p1` x568,
    // `ymacd` x260, `f6` x134 same-bundle co-occurrences in seg42). Soft by
    // construction: only pairs that pass the co-issue legality gate receive
    // the pin; everything else is left to the free schedule.
    if cfg.stereo_colocate {
        let mut stereo_pairs: Vec<[Option<u32>; 2]> = Vec::new();
        for inst in &blk.insts {
            if let Some(o) = &inst.origin {
                if o.unit_slot == crate::ir::STEREO_COLOCATE_TAG && o.word_offset < 2 {
                    let pid = o.bundle_index as usize;
                    if stereo_pairs.len() <= pid {
                        stereo_pairs.resize(pid + 1, [None, None]);
                    }
                    stereo_pairs[pid][o.word_offset as usize] = Some(inst.id.0);
                }
            }
        }
        // Co-issue class: same class L/R pairs have stock bundle precedent.
        // 0 = not co-schedulable as a pair, 1 = direct load, 2 = direct
        // store, 3 = pure T-unit math.
        let class_of = |id: u32| -> u8 {
            let inst = match blk.insts.iter().find(|i| i.id.0 == id) {
                Some(i) => i,
                None => return 0,
            };
            match &inst.op {
                Op::LoadDirect(MemRef::Fixed(addr)) => {
                    // Banks 4/5 have a 1-read/cycle port (1R+1W, live-verified
                    // DSP2; `cpsat_sched.py` bank port caps): a same-bundle
                    // L/R load PAIR is infeasible there.
                    if matches!(addr.bank.index(), 4 | 5) { 0 } else { 1 }
                }
                Op::StoreDirect { addr: MemRef::Fixed(addr), .. } => {
                    // Banks 4/5 have a 1-write/cycle port (2W drops, `operation_uses.md`).
                    if matches!(addr.bank.index(), 4 | 5) { 0 } else { 2 }
                }
                Op::StoreDirect { .. } => 0,
                Op::Mov(_)
                | Op::Mul(..)
                | Op::Mac { .. }
                | Op::Min(..)
                | Op::Max(..)
                | Op::MaxAbs(..)
                | Op::ScalePow2 { .. }
                | Op::Ldexp { .. }
                | Op::PhAbs(_)
                | Op::PhClamp(_)
                | Op::PhWrap(_)
                | Op::Frac(_)
                | Op::FloorQ14(_)
                | Op::PhTri(_)
                | Op::PhMod2(_)
                | Op::Floor(_)
                | Op::Ceil(_)
                | Op::Sign(_) => 3,
                _ => 0,
            }
        };
        // Silicon-verified 2-multiplier budget (cpsat `mul_units` cap):
        // 2-product packs (`mac_p1w*`/`mac_p1p2*`, 2 units) cannot co-issue
        // with anything product-bearing, so L/R trees that both pack into a
        // 2-product MAC get NO pin (stock keeps such lanes in separate bundles).
        let term_products = |t: &Option<crate::ir::MacTerm>| -> u8 {
            matches!(t, Some(crate::ir::MacTerm::Product(..))) as u8
        };
        let mul_units_of = |id: u32| -> u8 {
            let inst = match blk.insts.iter().find(|i| i.id.0 == id) {
                Some(i) => i,
                None => return 9,
            };
            match &inst.op {
                Op::Mac { p1, w, p2, w_mul_c, .. } => {
                    term_products(p1) + (w.is_some() && *w_mul_c) as u8 + term_products(p2)
                }
                Op::Mul(..) | Op::Mad { .. } | Op::Ymacd { .. } => 1,
                Op::Newton { .. } | Op::Newton1 { .. } => 2,
                _ => 0,
            }
        };
        // Reachability snapshot over the current dep edges: a pin between
        // two members connected by any path (direct edge included) is a cycle.
        let mut succ: std::collections::BTreeMap<u32, Vec<u32>> = Default::default();
        for e in &edges {
            succ.entry(e.src_inst).or_default().push(e.dst_inst);
        }
        let reaches = |from: u32, to: u32| -> bool {
            let mut seen = std::collections::HashSet::from([from]);
            let mut queue = std::collections::VecDeque::from([from]);
            while let Some(u) = queue.pop_front() {
                for &v in succ.get(&u).map(Vec::as_slice).unwrap_or(&[]) {
                    if v == to {
                        return true;
                    }
                    if seen.insert(v) {
                        queue.push_back(v);
                    }
                }
            }
            false
        };
        for [a, b] in stereo_pairs {
            let (Some(x), Some(y)) = (a, b) else { continue };
            if x == y {
                continue;
            }
            let (cx, cy) = (class_of(x), class_of(y));
            if cx == 0 || cx != cy {
                continue;
            }
            if mul_units_of(x) + mul_units_of(y) > 2 {
                continue;
            }
            // A transitive dep path between the members (e.g. a layout
            // overlap making L/R alias) makes a delta-0 pin a cycle: skip.
            if reaches(x, y) || reaches(y, x) {
                continue;
            }
            edges.push(DepEdgeJson {
                src_inst: x,
                dst_inst: y,
                min_delta: 0,
                exact_delta: Some(0),
                soft: true,
            });
        }
    }

    Ok(edges)
}

// =============================================================================
// 9. Cross-Block Liveness (`live_in` / `live_out` per Basic Block)
// =============================================================================

/// Materialize an `Op::Mov(arg) -> copy_v` copy at the end of any block that
/// passes `args` to a successor block's SSA `params` (e.g. `branch_val`),
/// returning `(copy_v, target_param_v)` bindings per source block. Each copy
/// gets a fresh `ValueId` so its cross-block pin never conflicts with `arg`'s
/// own uses/pins in the source block.
fn materialize_block_param_copies(
    kernel: &mut Kernel,
    next_val: &mut u32,
    next_inst: &mut u32,
) -> BTreeMap<BlockId, Vec<(u32, u32)>> {
    let params_by_block: BTreeMap<BlockId, Vec<ValueId>> = kernel
        .blocks
        .iter()
        .map(|b| (b.id, b.params.clone()))
        .collect();
    let mut binds_by_block: BTreeMap<BlockId, Vec<(u32, u32)>> = BTreeMap::new();
    for blk in &mut kernel.blocks {
        let mut copies: Vec<Inst> = Vec::new();
        let mut binds: Vec<(u32, u32)> = Vec::new();
        let mut rewrite_target = |t: &mut JumpTarget| {
            if t.args.is_empty() {
                return;
            }
            let target_params = match params_by_block.get(&t.block) {
                Some(ps) => ps,
                None => return,
            };
            for (arg, &param) in t.args.iter_mut().zip(target_params.iter()) {
                let copy_v = ValueId(*next_val);
                *next_val += 1;
                let iid = InstId(*next_inst);
                *next_inst += 1;
                copies.push(Inst {
                    id: iid,
                    op: Op::Mov(Operand::Val(*arg)),
                    results: vec![copy_v],
                    pred: None,
                    origin: None,
                });
                binds.push((copy_v.0, param.0));
                *arg = copy_v;
            }
        };
        match &mut blk.term {
            Terminator::Jump(t) => rewrite_target(t),
            Terminator::Branch { if_true, if_false, .. } => {
                rewrite_target(if_true);
                rewrite_target(if_false);
            }
            Terminator::Return => {}
        }
        if !copies.is_empty() {
            blk.insts.extend(copies);
            binds_by_block.insert(blk.id, binds);
        }
    }
    binds_by_block
}

fn compute_block_liveness(
    kernel: &Kernel,
) -> (BTreeMap<BlockId, BTreeSet<u32>>, BTreeMap<BlockId, BTreeSet<u32>>) {
    let mut def_block: BTreeMap<u32, BlockId> = BTreeMap::new();
    let mut use_blocks: BTreeMap<u32, BTreeSet<BlockId>> = BTreeMap::new();
    let mut succs: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();

    for blk in &kernel.blocks {
        for &p in &blk.params {
            def_block.insert(p.0, blk.id);
        }
        for inst in &blk.insts {
            for &r in &inst.results {
                def_block.insert(r.0, blk.id);
            }
            if !matches!(inst.op, Op::SetFlags { .. }) {
                inst.op.visit_inputs(|op| {
                    if let Some(v) = op.value_id() {
                        use_blocks.entry(v.0).or_default().insert(blk.id);
                    }
                });
            }
        }
        let mut add_target = |t: &JumpTarget| {
            succs.entry(blk.id).or_default().push(t.block);
            for &arg in &t.args {
                use_blocks.entry(arg.0).or_default().insert(blk.id);
            }
        };
        match &blk.term {
            Terminator::Jump(t) => add_target(t),
            Terminator::Branch { if_true, if_false, .. } => {
                add_target(if_true);
                add_target(if_false);
            }
            Terminator::Return => {}
        }
    }

    // Standard backward dataflow fixpoint over SSA values.
    let mut live_in: BTreeMap<BlockId, BTreeSet<u32>> = BTreeMap::new();
    let mut live_out: BTreeMap<BlockId, BTreeSet<u32>> = BTreeMap::new();
    for blk in &kernel.blocks {
        let mut lin = BTreeSet::new();
        for &p in &blk.params {
            lin.insert(p.0);
        }
        for (&v, ubs) in &use_blocks {
            if ubs.contains(&blk.id) && def_block.get(&v) != Some(&blk.id) {
                lin.insert(v);
            }
        }
        live_in.insert(blk.id, lin);
        live_out.insert(blk.id, BTreeSet::new());
    }

    let mut changed = true;
    while changed {
        changed = false;
        for blk in &kernel.blocks {
            let mut new_out = BTreeSet::new();
            if let Some(ss) = succs.get(&blk.id) {
                for s in ss {
                    let s_params: BTreeSet<u32> =
                        kernel.blocks[s.0 as usize].params.iter().map(|v| v.0).collect();
                    for &v in &live_in[s] {
                        if !s_params.contains(&v) {
                            new_out.insert(v);
                        }
                    }
                }
            }
            let out_entry = live_out.get_mut(&blk.id).unwrap();
            for v in new_out {
                if out_entry.insert(v) {
                    changed = true;
                    if def_block.get(&v) != Some(&blk.id) {
                        live_in.get_mut(&blk.id).unwrap().insert(v);
                    }
                }
            }
        }
    }

    (live_in, live_out)
}

// =============================================================================
// 10. Per-Instruction Emitter Metadata (`inst_meta` for `sched/emit_asm.py`)
// =============================================================================

fn operand_imm_meta(
    field: &str,
    op: Operand,
    poked_imms: &[PokedDecl],
    cfg: &ExportConfig,
) -> Option<ImmMetaJson> {
    match op {
        Operand::Imm(w, width) => {
            let bits = if cfg.preserve_imm_widths {
                width.bits()
            } else {
                min_lossless_bits(w, width)
            };
            Some(ImmMetaJson {
                field: field.into(),
                raw: w.to_raw(),
                bits,
                poked_id: None,
                poked_name: None,
            })
        }
        Operand::Poked(pid) => {
            let decl = &poked_imms[pid.0 as usize];
            Some(ImmMetaJson {
                field: field.into(),
                raw: decl.default.to_raw(),
                bits: decl.width.bits(),
                poked_id: Some(pid.0),
                poked_name: Some(decl.name.clone()),
            })
        }
        Operand::Val(_) | Operand::NegVal(_) => None,
    }
}

fn min_lossless_bits(w: DspWord, declared: ImmWidth) -> u8 {
    let raw = w.to_raw();
    let min_b = if (raw & 0xFFFF) == 0 {
        16
    } else if (raw & 0xFF) == 0 {
        24
    } else {
        32
    };
    min_b.min(declared.bits())
}

fn op_family_hint(op: &Op, candidates: &[CandidateJson]) -> String {
    match op {
        Op::LoadDirect(_)
        | Op::StoreDirect { .. }
        | Op::LoadIndexed { .. }
        | Op::StoreIndexed { .. }
        | Op::LoadRegIndirect { .. }
        | Op::StoreRegIndirect { .. }
        | Op::TapRequest { .. }
        | Op::Dsp6EnvWrite { .. } => "transfer".into(),
        Op::SetHReg { .. } => "hreg".into(),
        Op::SetFlags { .. } => "cond".into(),
        Op::Call { .. } | Op::CallIfElse { .. } | Op::TailCall { .. } | Op::Ret { .. } => "jmp".into(),
        Op::Mac { .. } => "mac".into(),
        Op::DivSeed { .. }
        | Op::RecipSeed(_)
        | Op::SqrtSplit(_)
        | Op::ExpSplit(_)
        | Op::Log2Split(_)
        | Op::AtanhSplit(_) => "sfu".into(),
        Op::ReadF5 { .. } => "f_words".into(),
        _ => match candidates.first().map(|c| c.unit.as_str()) {
            Some("A") => "alu_a".into(),
            Some("B") => "alu_b".into(),
            Some("M") => "mac".into(),
            Some("T") => "transfer".into(),
            Some("C") => "cond".into(),
            _ => "alu_a".into(),
        },
    }
}

/// Single source of truth for the `f6` shadow-bank Y selector (law 25) of
/// the IR ops the bridge maps to the `f6` mnemonic: 0=PUSH (ShadowSave),
/// 1=POP (ShadowPop), 2=SWAP (ShadowPeek spelling; mutates BOTH rD and
/// top-of-stack), 3..b non-stack markers (ShadowNoop spelling), c..f =
/// `(rD + h(Y-8)) mod 512` (AddHMod512: Y = 8 + hreg number, h4..h7 ->
/// 12..15). `None` = not an f6 op. Shared by the candidate builder
/// (`CandidateJson.f6_y`) and `build_inst_meta` (`numbers["Y"]`) so the
/// two Y mappings cannot drift.
fn shadow_f6_y(op: &Op) -> Option<u8> {
    match op {
        Op::ShadowSave { .. } => Some(0),
        Op::ShadowPop { .. } => Some(1),
        Op::ShadowPeek { .. } => Some(2),
        Op::ShadowNoop { y } => Some(*y),
        Op::AddHMod512 { hreg, .. } => Some(8 + *hreg as u8),
        _ => None,
    }
}

fn build_inst_meta(
    inst: &Inst,
    candidates: &[CandidateJson],
    poked_imms: &[PokedDecl],
    in_neg: Vec<bool>,
    cond_negate: bool,
    cfg: &ExportConfig,
) -> InstMetaJson {
    let family = op_family_hint(&inst.op, candidates);
    let mut ref_addr = None;
    let mut imms = Vec::new();
    let mut numbers = BTreeMap::new();
    let mut hreg = None;

    match &inst.op {
        Op::Mov(src) | Op::Abs(src) => {
            if let Some(m) = operand_imm_meta("Y", *src, poked_imms, cfg) {
                imms.push(m);
            }
        }
        Op::Select { on_true, .. } => {
            if let Some(m) = operand_imm_meta("Y", *on_true, poked_imms, cfg) {
                imms.push(m);
            }
        }
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Min(a, b) | Op::Max(a, b) => {
            if let Some(m) = operand_imm_meta("Y", *b, poked_imms, cfg) {
                imms.push(m);
            } else if let Some(m) = operand_imm_meta("Y", *a, poked_imms, cfg) {
                imms.push(m);
            }
        }
        Op::Cmp(_, y)
        | Op::MaxAbs(_, y)
        | Op::AbsAdd(_, y)
        | Op::SubAbs { y, .. }
        | Op::Bitwise { y, .. }
        | Op::Bic { y, .. } => {
            if let Some(m) = operand_imm_meta("Y", *y, poked_imms, cfg) {
                imms.push(m);
            }
        }
        Op::Add3(a, b, c) => {
            for op in [*c, *b, *a] {
                if let Some(m) = operand_imm_meta("Y", op, poked_imms, cfg) {
                    imms.push(m);
                    break;
                }
            }
        }
        Op::Mad { mul_a, mul_b, addend, .. } => {
            if let Some(m) = operand_imm_meta("Y", *mul_b, poked_imms, cfg)
                .or_else(|| operand_imm_meta("Y", *mul_a, poked_imms, cfg))
            {
                imms.push(m);
            }
            if let Some(m) = operand_imm_meta("W", *addend, poked_imms, cfg) {
                imms.push(m);
            }
        }
        Op::ShadowSave { .. } | Op::ShadowPop { .. } | Op::ShadowPeek { .. }
        | Op::ShadowNoop { .. } | Op::AddHMod512 { .. } => {
            // Literal Y selector fields for the f6 shadow bank and h-reg add
            // (`AddHMod512`: Y = 8 + hreg number, h4..h7 -> 12..15, rendered
            // as `-r4..-r7` in emit_asm.py). One source with CandidateJson.f6_y.
            numbers.insert("Y".into(), i32::from(shadow_f6_y(&inst.op).unwrap()));
        }
        Op::MarkerNoop { y } => { numbers.insert("Y".into(), i32::from(*y)); }
        Op::Cond { cond, skip_true, skip_false } => {
            // Literal `cond <cc>, <skip_true>, <skip_false>` unit-word fields for `emit_asm.py`.
            numbers.insert("cc".into(), cond.cc.0 as i32);
            numbers.insert("skip_true".into(), *skip_true as i32);
            numbers.insert("skip_false".into(), *skip_false as i32);
        }
        Op::Mac { p1, w, p2, .. } => {
            if let Some(t) = p1 {
                match *t {
                    MacTerm::Single(op) => {
                        if let Some(m) = operand_imm_meta("Y", op, poked_imms, cfg) {
                            imms.push(m);
                        }
                    }
                    MacTerm::Product(a, b) => {
                        if let Some(m) = operand_imm_meta("Y", b, poked_imms, cfg)
                            .or_else(|| operand_imm_meta("Y", a, poked_imms, cfg))
                        {
                            imms.push(m);
                        }
                    }
                }
            }
            if let Some(wop) = *w {
                if let Some(m) = operand_imm_meta("W", wop, poked_imms, cfg) {
                    imms.push(m);
                }
            }
            if let Some(t) = p2 {
                match *t {
                    MacTerm::Single(op) => {
                        if let Some(m) = operand_imm_meta("C", op, poked_imms, cfg) {
                            imms.push(m);
                        }
                    }
                    MacTerm::Product(a, b) => {
                        if let Some(m) = operand_imm_meta("C", b, poked_imms, cfg)
                            .or_else(|| operand_imm_meta("C", a, poked_imms, cfg))
                        {
                            imms.push(m);
                        }
                    }
                }
            }
        }
        Op::ScalePow2 { shift, .. } => {
            numbers.insert("Y".into(), i32::from(shift.unsigned_abs()));
        }
        Op::LoadDirect(MemRef::Fixed(addr)) | Op::StoreDirect { addr: MemRef::Fixed(addr), .. } => {
            ref_addr = Some(addr.to_flat());
        }
        Op::LoadIndexed { bank, hreg, offset, post_inc }
        | Op::StoreIndexed { bank, hreg, offset, post_inc, .. } => {
            numbers.insert("Y".into(), i32::from(*offset));
            let h_sel = ((*hreg as u16).saturating_sub(4)) & 3;
            let raw = ((*bank as u16) << 13)
                | (if *post_inc { 1 << 12 } else { 0 })
                | (h_sel << 10)
                | (*offset & 0x3FF);
            ref_addr = Some(raw);
        }
        Op::SetHReg { hreg: hr, val } => {
            hreg = Some(4 + hr.index() as u8);
            if let Some(m) = operand_imm_meta("value", *val, poked_imms, cfg) {
                imms.push(m);
            }
        }
        Op::SetFlags { group, .. } => {
            numbers.insert("R".into(), (group.index() + 1) as i32);
        }
        Op::ReadF5 { y } => {
            numbers.insert("Y".into(), i32::from(*y));
        }
        Op::TapRequest { aux, .. } => {
            numbers.insert("Y".into(), i32::from(*aux));
        }
        Op::Dsp6EnvWrite { channel, reg, .. } => {
            numbers.insert("Y".into(), i32::from(*channel * 4 + *reg));
        }
        _ => {}
    }

    let (call_target, call_false_target, call_cond_cc, final_cond_negate) = match &inst.op {
        Op::Call { target, .. } | Op::TailCall { target } => {
            (Some(CallTargetJson::from(target)), None, None, cond_negate)
        }
        Op::CallIfElse { cond, on_true, on_false, .. } => (
            Some(CallTargetJson::from(on_true)),
            Some(CallTargetJson::from(on_false)),
            Some(cond.cc.0),
            cond.negate,
        ),
        _ => (None, None, None, cond_negate),
    };

    InstMetaJson {
        family,
        in_neg,
        ref_addr,
        imms,
        numbers,
        hreg,
        cond_negate: final_cond_negate,
        jump_target_block: None,
        call_target,
        call_false_target,
        call_cond_cc,
    }
}

// =============================================================================
// 11. Pre-Scheduling Register-Pressure Pass (Stage A Remat + Stage B Spill)
// =============================================================================

fn collect_fixed_addrs(kernel: &Kernel) -> BTreeSet<MemAddr> {
    let mut used = BTreeSet::new();
    for ring in &kernel.ring_shifts {
        for &off in &ring.addrs {
            used.insert(MemAddr { bank: ring.bank, offset: off });
        }
    }
    for blk in &kernel.blocks {
        for inst in &blk.insts {
            if let Op::LoadDirect(MemRef::Fixed(a)) | Op::StoreDirect { addr: MemRef::Fixed(a), .. } =
                &inst.op
            {
                used.insert(*a);
            }
        }
    }
    used
}

struct ScratchAllocator {
    pool: Vec<MemAddr>,
    used: BTreeSet<MemAddr>,
    fallback_cursor: u16,
}

impl ScratchAllocator {
    fn new(pool: &[MemAddr], reserved: &BTreeSet<MemAddr>) -> Self {
        Self {
            pool: pool.iter().copied().filter(|a| !reserved.contains(a)).collect(),
            used: reserved.clone(),
            fallback_cursor: 0x0100,
        }
    }

    fn alloc(&mut self) -> Option<MemAddr> {
        while let Some(a) = self.pool.pop() {
            if self.used.insert(a) {
                return Some(a);
            }
        }
        // Fallback: free Bank 1 (non-ring) scratch offsets 0x0100..0x07FF.
        while self.fallback_cursor < 0x0800 {
            let cand = MemAddr { bank: MemBank::Bank1, offset: self.fallback_cursor };
            self.fallback_cursor += 1;
            if self.used.insert(cand) {
                return Some(cand);
            }
        }
        None
    }
}

fn inst_reads(inst: &Inst) -> Vec<u32> {
    let mut r = Vec::new();
    if matches!(inst.op, Op::SetFlags { .. }) {
        return r;
    }
    inst.op.visit_inputs(|op| {
        if let Some(v) = op.value_id() {
            if !r.contains(&v.0) {
                r.push(v.0);
            }
        }
    });
    r
}

fn rewrite_inst_val(inst: &mut Inst, from: u32, to: u32) -> bool {
    let f = ValueId(from);
    let t = ValueId(to);
    fn rw_op(op: &mut Operand, f: ValueId, t: ValueId) -> bool {
        match op {
            Operand::Val(v) if *v == f => { *v = t; true }
            Operand::NegVal(v) if *v == f => { *v = t; true }
            _ => false,
        }
    }
    fn rw_val(v: &mut ValueId, f: ValueId, t: ValueId) -> bool {
        if *v == f { *v = t; true } else { false }
    }
    fn rw_term(term: &mut Option<MacTerm>, f: ValueId, t: ValueId) -> bool {
        if let Some(mt) = term {
            match mt {
                MacTerm::Single(op) => rw_op(op, f, t),
                MacTerm::Product(a, b) => rw_op(a, f, t) | rw_op(b, f, t),
            }
        } else {
            false
        }
    }
    match &mut inst.op {
        Op::Mov(a) | Op::Abs(a) => rw_op(a, f, t),
        Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) | Op::Min(a, b) | Op::Max(a, b) => {
            rw_op(a, f, t) | rw_op(b, f, t)
        }
        Op::Cmp(x, y) | Op::MaxAbs(x, y) | Op::AbsAdd(x, y)
        | Op::SubAbs { x, y } | Op::Bitwise { x, y, .. } | Op::Bic { x, y } => {
            rw_val(x, f, t) | rw_op(y, f, t)
        }
        Op::Add3(a, b, c) => rw_op(a, f, t) | rw_op(b, f, t) | rw_op(c, f, t),
        Op::AddH { a, .. } => rw_op(a, f, t),
        Op::Mad { mul_a, mul_b, addend, .. } => {
            rw_op(mul_a, f, t) | rw_op(mul_b, f, t) | rw_op(addend, f, t)
        }
        Op::Ymacd { x, y, d } => rw_op(x, f, t) | rw_op(y, f, t) | rw_op(d, f, t),
        Op::Mac { p1, w, p2, .. } => {
            let mut c = rw_term(p1, f, t);
            if let Some(wo) = w { c |= rw_op(wo, f, t); }
            c | rw_term(p2, f, t)
        }
        Op::ScalePow2 { x, .. } | Op::PhClamp(x) | Op::PhWrap(x) | Op::Frac(x) | Op::FloorQ14(x) | Op::PhTri(x) | Op::PhMod2(x)
        | Op::PhAbs(x) | Op::PhNeg(x)
        | Op::Sign(x) | Op::Frexp(x) | Op::RecipSeed(x) | Op::SqrtSplit(x) | Op::ExpSplit(x)
        | Op::Log2Split(x) | Op::AtanhSplit(x) | Op::Floor(x) | Op::Ceil(x) => rw_val(x, f, t),
        Op::Ldexp { x, exp } => rw_val(x, f, t) | rw_val(exp, f, t),
        Op::PhAdd(d, y) | Op::PhSub(d, y) => rw_val(d, f, t) | rw_val(y, f, t),
        Op::Newton { d, d1, y } | Op::Newton1 { d, d1, y } => {
            rw_val(d, f, t) | rw_val(d1, f, t) | rw_val(y, f, t)
        }
        Op::DivSeed { num, den } => rw_val(num, f, t) | rw_val(den, f, t),
        Op::AddHMod512 { d, .. } => rw_val(d, f, t),
        Op::StoreDirect { val, .. } | Op::StoreIndexed { val, .. }
        | Op::SetHReg { val, .. } | Op::Dsp6EnvWrite { val, .. } => rw_op(val, f, t),
        Op::LoadRegIndirect { addr, .. } | Op::TapRequest { addr, .. } => rw_val(addr, f, t),
        Op::StoreRegIndirect { addr, val, .. } => rw_val(addr, f, t) | rw_op(val, f, t),
        Op::Select { on_true, on_false, .. } => rw_op(on_true, f, t) | rw_op(on_false, f, t),
        Op::Opaque { inputs, .. } => {
            let mut c = false;
            for op in inputs { c |= rw_op(op, f, t); }
            c
        }
        Op::Call { args, .. } | Op::CallIfElse { args, .. } => {
            let mut c = false;
            for v in args { c |= rw_val(v, f, t); }
            c
        }
        Op::Ret { values, .. } => {
            let mut c = false;
            for v in values { c |= rw_val(v, f, t); }
            c
        }
        Op::LoadDirect(_)
        | Op::LoadIndexed { .. }
        | Op::SetFlags { .. }
        | Op::Cond { .. }
        | Op::ReadF5 { .. }
        | Op::ShadowNoop { .. }
        | Op::MarkerNoop { .. }
        | Op::TailCall { .. }
        | Op::Nop => false,
        Op::ShadowSave { v, base } | Op::ShadowPop { tok: v, base } => {
            let mut hit = rw_val(v, f, t);
            if let Some(b) = base {
                hit |= rw_val(b, f, t);
            }
            hit
        }
        Op::ShadowPeek { tok: v } => rw_val(v, f, t),
    }
}

/// Analyze live set at every instruction index in `blk.insts` (returning `(peak_live, peak_pos, live_at_peak)`).
fn measure_block_pressure(
    blk: &Block,
    live_in: &BTreeSet<u32>,
    live_out: &BTreeSet<u32>,
) -> (usize, usize, BTreeSet<u32>) {
    let n = blk.insts.len();
    if n == 0 {
        return (live_in.len().max(live_out.len()), 0, live_in.clone());
    }
    // f6 shadow tokens are STACK-resident, not r0..r7 residents: the PUSH
    // writes the value into the shadow slot addressed by the register
    // NUMBER (law 25, no base register law 30 P1a/P1h), the POP restores
    // into a real register. Counting a live token in `peak_live` charges
    // the 8-register budget twice (victim in RAM + token on the stack) and
    // makes the pressure loop diverge once overlapping windows are allowed
    // (2026-12-26 DSP_SHADOW_SPILL_MAX sweep: peak = 3 + K, K >= 6 panicked
    // RegisterPressureExceeded). Exclude ShadowSave results from the count
    // (same set the victim selector immunizes); a shadow spill then strictly
    // lowers counted pressure by 1 at the peak.
    let mut shadow_tokens: BTreeSet<u32> = BTreeSet::new();
    for it in &blk.insts {
        if matches!(it.op, Op::ShadowSave { .. }) {
            if let Some(r) = it.results.first() {
                shadow_tokens.insert(r.0);
            }
        }
    }
    // Backward liveness pass over `blk.insts`.
    let mut live = live_out.clone();
    for t in &shadow_tokens {
        live.remove(t);
    }
    let mut peak = live.len();
    let mut peak_pos = n - 1;
    let mut peak_set = live.clone();

    for i in (0..n).rev() {
        let inst = &blk.insts[i];
        // Peak across output writeback (multi-result SFU/Newton ops occupy all outputs simultaneously).
        let mut at_out = live.clone();
        for &r in &inst.results {
            if !shadow_tokens.contains(&r.0) {
                at_out.insert(r.0);
            }
        }
        if at_out.len() > peak {
            peak = at_out.len();
            peak_pos = i;
            peak_set = at_out;
        }
        for &r in &inst.results {
            live.remove(&r.0);
        }
        for v in inst_reads(inst) {
            if !shadow_tokens.contains(&v) {
                live.insert(v);
            }
        }
        if live.len() > peak {
            peak = live.len();
            peak_pos = i;
            peak_set = live.clone();
        }
    }
    (peak, peak_pos, peak_set)
}

fn is_rematerializable_op(op: &Op, modified_banks: &BTreeSet<(MemBank, u16)>) -> bool {
    match op {
        Op::Mov(Operand::Imm(..)) | Op::Mov(Operand::Poked(..)) => true,
        Op::LoadDirect(MemRef::Fixed(addr))
            if matches!(addr.bank, MemBank::Bank5 | MemBank::Bank6)
                && !modified_banks.contains(&(addr.bank, addr.offset)) =>
        {
            true
        }
        _ => false,
    }
}

/// T2 spill legality gate (per-register f6 stack law measured 2026-12-25,
/// probe_f6_arch22..28, law 25/30):
///  (1) the new PUSH..POP window must be DISJOINT from every existing
///      shadow window: overlapping windows can be assigned the SAME
///      physical register at save time -> the POP restores the wrong
///      value into the shared register (stack identity = the register
///      number; there is no base register);
///  (2) no call inside the window: callees clobber the physical register
///      mid-window, and stacks persist across calls, so an open window
///      straddling a call is unbalanced;
///  (3) non-degenerate window: at least one instruction between PUSH and
///      POP (that instruction is the register-reuse the producer buys).
fn shadow_window_legal(
    blk: &Block,
    windows: &[(u32, u32)],
    def_idx: usize,
    use_idx: usize,
) -> bool {
    // Hardware exact depth = 3 saturating shift register (Law 25/30).
    // Allow strictly nested (laminar) windows up to depth 3 while forbidding
    // crossing intervals, coincident endpoints, and intervening calls.
    const MAX_F6_NEST_DEPTH: usize = 3;
    let (s_new, p_new) = (def_idx + 1, use_idx);
    if p_new <= s_new + 1 {
        return false;
    }
    for it in &blk.insts[s_new..=p_new] {
        if matches!(it.op, Op::Call { .. } | Op::CallIfElse { .. }) {
            return false;
        }
    }
    let pos = |id: u32| blk.insts.iter().position(|x| x.id.0 == id);
    let mut resolved = Vec::with_capacity(windows.len());
    for &(s_id, p_id) in windows {
        let (Some(s), Some(p)) = (pos(s_id), pos(p_id)) else {
            return false;
        };
        // Reject coincident endpoints or crossing intervals.
        if s == s_new || p == p_new || s == p_new || p == s_new {
            return false;
        }
        let crosses = (s < s_new && s_new < p && p < p_new)
            || (s_new < s && s < p_new && p_new < p);
        if crosses {
            return false;
        }
        resolved.push((s, p));
    }
    // Enforce exact depth <= MAX_F6_NEST_DEPTH for the new window and any
    // existing window it encloses.
    let enclosing_new = resolved.iter().filter(|&&(s, p)| s < s_new && p_new < p).count();
    if enclosing_new >= MAX_F6_NEST_DEPTH {
        return false;
    }
    for &(si, pi) in &resolved {
        if s_new < si && pi < p_new {
            let depth = 1 + resolved.iter().filter(|&&(sj, pj)| sj < si && pi < pj).count();
            if depth >= MAX_F6_NEST_DEPTH {
                return false;
            }
        }
    }
    true
}

fn reduce_register_pressure(
    blk: &mut Block,
    live_in: &BTreeSet<u32>,
    live_out: &BTreeSet<u32>,
    cfg: &ExportConfig,
    scratch: &mut ScratchAllocator,
    _pins: &mut BTreeMap<u32, u8>,
    next_val: &mut u32,
    next_inst: &mut u32,
) -> Result<SpillReport, ExportError> {
    let (initial_peak, _, initial_set) = measure_block_pressure(blk, live_in, live_out);
    if initial_peak <= cfg.max_live_regs {
        return Ok(SpillReport {
            block: blk.id.0,
            initial_peak_live: initial_peak,
            final_peak_live: initial_peak,
            events: Vec::new(),
        });
    }
    if !cfg.allow_spill {
        return Err(ExportError::RegisterPressureExceeded {
            block: blk.id,
            peak_live: initial_peak,
            live_set: initial_set.into_iter().collect(),
        });
    }

    let mut events = Vec::new();
    let mut spilled_slot: BTreeMap<u32, MemAddr> = BTreeMap::new();
    let mut shadow_windows: Vec<(u32, u32)> = Vec::new();
    let max_iters = blk.insts.len().max(1) * 4;

    for _ in 0..max_iters {
        let (peak, peak_pos, peak_set) = measure_block_pressure(blk, live_in, live_out);
        if peak <= cfg.max_live_regs {
            return Ok(SpillReport {
                block: blk.id.0,
                initial_peak_live: initial_peak,
                final_peak_live: peak,
                events,
            });
        }

        // Collect modified (bank, offset) pairs to guard Stage A parameter rematerialization.
        let mut modified_banks = BTreeSet::new();
        for inst in &blk.insts {
            if let Op::StoreDirect { addr: MemRef::Fixed(a), .. } = &inst.op {
                modified_banks.insert((a.bank, a.offset));
            }
        }

        // Map each value to its defining index and its first use index strictly after `peak_pos`.
        let mut def_pos: BTreeMap<u32, usize> = BTreeMap::new();
        let mut next_use_after: BTreeMap<u32, usize> = BTreeMap::new();
        for (idx, inst) in blk.insts.iter().enumerate() {
            for &r in &inst.results {
                def_pos.insert(r.0, idx);
            }
            if idx > peak_pos {
                for v in inst_reads(inst) {
                    next_use_after.entry(v).or_insert(idx);
                }
            }
        }

        // Candidate victims: values in `peak_set` defined at or before `peak_pos` with a use strictly after `peak_pos`.
        let mut stage_a_cand: Option<(usize, u32, usize)> = None; // (next_use, val, def_idx)
        let mut stage_b_cand: Option<(usize, u32, usize)> = None; // (next_use, val, def_idx)

        for &v in &peak_set {
            let Some(&d_idx) = def_pos.get(&v) else { continue };
            let Some(&u_idx) = next_use_after.get(&v) else { continue };
            if d_idx >= peak_pos || u_idx <= peak_pos {
                continue;
            }
            let def_inst = &blk.insts[d_idx];
            // Shadow-token immunity: the token of a SAVE..POP pair identifies
            // the pair, and with the per-register stack (law 25) POP reads
            // the stack of ITS register. A RAM spill of the token reloads it
            // into a FREE register, so POP's register no longer equals
            // SAVE's register (measured emission bug: SAVE r4 / POP r1 =
            // POP of a foreign stack). Never spill a token.
            if matches!(def_inst.op, Op::ShadowSave { .. }) {
                continue;
            }
            if def_inst.pred.is_some() || def_inst.results.len() != 1 {
                continue;
            }
            if is_rematerializable_op(&def_inst.op, &modified_banks) {
                if stage_a_cand.map_or(true, |(best_u, _, _)| u_idx > best_u) {
                    stage_a_cand = Some((u_idx, v, d_idx));
                }
            } else if stage_b_cand.map_or(true, |(best_u, _, _)| u_idx > best_u) {
                stage_b_cand = Some((u_idx, v, d_idx));
            }
        }

        let at_inst_id = blk.insts[peak_pos].id.0;
        let live_vec: Vec<u32> = peak_set.iter().copied().collect();

        if let Some((u_idx, victim, d_idx)) = stage_a_cand {
            // Stage A: duplicate pure rematerializable op immediately before its distant use.
            let fresh_v = ValueId(*next_val);
            *next_val += 1;
            let fresh_i = InstId(*next_inst);
            *next_inst += 1;
            let remat_op = blk.insts[d_idx].op.clone();
            let origin = blk.insts[u_idx].origin;
            for inst in &mut blk.insts[u_idx..] {
                rewrite_inst_val(inst, victim, fresh_v.0);
            }
            blk.insts.insert(
                u_idx,
                Inst {
                    id: fresh_i,
                    results: vec![fresh_v],
                    pred: None,
                    op: remat_op,
                    origin,
                },
            );
            events.push(SpillEvent {
                value_id: victim,
                at_inst_id,
                peak_live_before: peak,
                live_set: live_vec,
                kind: SpillKind::Rematerialized,
            });
        } else if let Some((mut u_idx, victim, d_idx)) = stage_b_cand {
            // T2 shadow producer (2026-12-24): prefer the hardware f6 stack
            // over RAM spill when the window law gates hold (no base
            // register: P1a/P1h, law 30).
            if cfg.shadow_spill && shadow_window_legal(blk, &shadow_windows, d_idx, u_idx) {
                let save_val = ValueId(*next_val);
                *next_val += 1;
                let save_id = InstId(*next_inst);
                *next_inst += 1;
                let def_origin = blk.insts[d_idx].origin;
                blk.insts.insert(
                    d_idx + 1,
                    Inst {
                        id: save_id,
                        results: vec![save_val],
                        pred: None,
                        op: Op::ShadowSave { v: ValueId(victim), base: None },
                        origin: def_origin,
                    },
                );
                u_idx += 1;
                let fresh_v = ValueId(*next_val);
                *next_val += 1;
                let pop_id = InstId(*next_inst);
                *next_inst += 1;
                let use_origin = blk.insts[u_idx].origin;
                for inst in &mut blk.insts[u_idx..] {
                    rewrite_inst_val(inst, victim, fresh_v.0);
                }
                blk.insts.insert(
                    u_idx,
                    Inst {
                        id: pop_id,
                        results: vec![fresh_v],
                        pred: None,
                        op: Op::ShadowPop { tok: save_val, base: None },
                        origin: use_origin,
                    },
                );
                shadow_windows.push((save_id.0, pop_id.0));
                events.push(SpillEvent {
                    value_id: victim,
                    at_inst_id,
                    peak_live_before: peak,
                    live_set: live_vec,
                    kind: SpillKind::ShadowSpilled,
                });
                continue;
            }
            // Stage B: Belady spill to a free scratch slot (insert store once after def, reload before distant use).
            let slot = match spilled_slot.get(&victim).copied() {
                Some(s) => s,
                None => {
                    let s = scratch.alloc().ok_or(ExportError::OutOfScratchSlots {
                        block: blk.id,
                        value_id: victim,
                    })?;
                    spilled_slot.insert(victim, s);
                    let store_i = InstId(*next_inst);
                    *next_inst += 1;
                    let origin = blk.insts[d_idx].origin;
                    blk.insts.insert(
                        d_idx + 1,
                        Inst {
                            id: store_i,
                            results: Vec::new(),
                            pred: None,
                            op: Op::StoreDirect {
                                addr: MemRef::Fixed(s),
                                val: Operand::Val(ValueId(victim)),
                            },
                            origin,
                        },
                    );
                    u_idx += 1;
                    s
                }
            };
            let fresh_v = ValueId(*next_val);
            *next_val += 1;
            let load_i = InstId(*next_inst);
            *next_inst += 1;
            let origin = blk.insts[u_idx].origin;
            for inst in &mut blk.insts[u_idx..] {
                rewrite_inst_val(inst, victim, fresh_v.0);
            }
            blk.insts.insert(
                u_idx,
                Inst {
                    id: load_i,
                    results: vec![fresh_v],
                    pred: None,
                    op: Op::LoadDirect(MemRef::Fixed(slot)),
                    origin,
                },
            );
            events.push(SpillEvent {
                value_id: victim,
                at_inst_id,
                peak_live_before: peak,
                live_set: live_vec,
                kind: SpillKind::Spilled { scratch_flat_addr: slot.to_flat() },
            });
        } else {
            return Err(ExportError::RegisterPressureExceeded {
                block: blk.id,
                peak_live: peak,
                live_set: live_vec,
            });
        }
    }

    let (final_peak, _, final_set) = measure_block_pressure(blk, live_in, live_out);
    if final_peak > cfg.max_live_regs {
        return Err(ExportError::RegisterPressureExceeded {
            block: blk.id,
            peak_live: final_peak,
            live_set: final_set.into_iter().collect(),
        });
    }
    Ok(SpillReport {
        block: blk.id.0,
        initial_peak_live: initial_peak,
        final_peak_live: final_peak,
        events,
    })
}

/// Split RMW input values that feed the DestRead (register-destroying) input
/// of two or more ops when any consumer is RMW-ONLY (every candidate carries
/// the RMW binding, so the scheduler's mutual-exclusion constraint cannot be
/// satisfied): clone the pure producer once per consumer so each RMW chain
/// owns its D register. Legality mirrors `sink_readonly_loads` (no aliasing
/// store between def and clone point). Returns clones inserted (for tests).
fn split_shared_rmw_inputs(
    blk: &mut Block,
    poked_imms: &[PokedDecl],
    rules: &EmittableRules<'_>,
    cfg: &ExportConfig,
    next_val: &mut u32,
    next_inst: &mut u32,
) -> usize {
    let mut rmw_any: Vec<BTreeSet<u32>> = Vec::with_capacity(blk.insts.len());
    let mut rmw_all: Vec<BTreeSet<u32>> = Vec::with_capacity(blk.insts.len());
    for inst in &blk.insts {
        let cands = enumerate_candidates(blk.id, inst, poked_imms, rules, cfg).unwrap_or_default();
        if cands.is_empty() {
            rmw_any.push(BTreeSet::new());
            rmw_all.push(BTreeSet::new());
            continue;
        }
        let mut any = BTreeSet::new();
        for c in &cands {
            any.extend(c.rmw_pairs.iter().map(|(inv, _)| *inv));
        }
        // Values that are RMW inputs in EVERY candidate of this inst.
        let mut all = any.clone();
        for c in &cands {
            let cset: BTreeSet<u32> = c.rmw_pairs.iter().map(|(inv, _)| *inv).collect();
            all.retain(|v| cset.contains(v));
        }
        rmw_any.push(any);
        rmw_all.push(all);
    }

    let mut users: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (j, set) in rmw_any.iter().enumerate() {
        for v in set {
            users.entry(*v).or_default().push(j);
        }
    }
    let def_pos: BTreeMap<u32, usize> = blk
        .insts
        .iter()
        .enumerate()
        .filter(|(_, it)| it.results.len() == 1 && it.pred.is_none())
        .map(|(j, it)| (it.results[0].0, j))
        .collect();

    // Sink law: a fixed-cell load may be re-issued at `pos` iff no aliasing
    // store intervenes between its def and `pos`.
    let load_cloneable = |addr: &MemRef, def: usize, pos: usize, blk: &Block| -> bool {
        let MemRef::Fixed(a) = addr else { return false };
        ((def + 1)..=pos).all(|j| match &blk.insts[j].op {
            Op::StoreDirect { addr: sa, .. } => match sa {
                MemRef::Fixed(s) => *s != *a,
                _ => false,
            },
            Op::StoreIndexed { bank, .. } | Op::StoreRegIndirect { bank, .. } => *bank != a.bank,
            Op::TapRequest { .. } => a.bank != MemBank::Bank2,
            Op::Call { .. } | Op::CallIfElse { .. } | Op::TailCall { .. } | Op::Ret { .. }
            | Op::Opaque { .. } => false,
            _ => true,
        })
    };

    let mut clones = 0usize;
    for (&v, ul) in &users {
        if ul.len() < 2 {
            continue;
        }
        if !ul.iter().any(|j| rmw_all[*j].contains(&v)) {
            // Every consumer has a non-RMW spelling: the scheduler's
            // mutual-exclusion law repairs the pair; no clone needed.
            continue;
        }
        let Some(&d) = def_pos.get(&v) else { continue };
        let clone_op: Op = match &blk.insts[d].op {
            Op::LoadDirect(MemRef::Fixed(_)) => blk.insts[d].op.clone(),
            Op::Mov(Operand::Imm(..)) | Op::Mov(Operand::Poked(..)) => blk.insts[d].op.clone(),
            _ => continue,
        };
        // Consumer 0 keeps the original value; give consumers 1.. their own
        // clone. Insert in DESCENDING position order so indices stay valid.
        for &c in ul[1..].iter().rev() {
            let op = match &clone_op {
                Op::LoadDirect(addr) if !load_cloneable(addr, d, c, blk) => continue,
                _ => clone_op.clone(),
            };
            let fresh_v = ValueId(*next_val);
            *next_val += 1;
            let fresh_i = InstId(*next_inst);
            *next_inst += 1;
            let origin = blk.insts[c].origin;
            let mut consumer = blk.insts[c].clone();
            if !rewrite_inst_val(&mut consumer, v, fresh_v.0) {
                continue;
            }
            blk.insts[c] = consumer;
            blk.insts.insert(
                c,
                Inst {
                    id: fresh_i,
                    results: vec![fresh_v],
                    pred: None,
                    op,
                    origin,
                },
            );
            clones += 1;
        }
    }
    clones
}

/// Sink pure `LoadDirect` instructions immediately before their first consumer whenever
/// no aliasing store intervenes. Single backward pass (O(N), guaranteed to terminate with
/// no ping-pong when two loads feed the same consumer).
/// Phase-4 density lever (2026-12-24): fold `t = Mul(D, X)` consumed ONLY by
/// `rN = Add(t, Y)` into ONE `ymacd` op (`rD <- Y + D*X`, corrected law 14,
/// live-verified 3/3, bridge policy `both`). Semantics are EXACT: the ymacd
/// reads the same SSA values D, X, Y and writes `rN`. Legality is SSA
/// purity - single-use product `t`, ungated pair, one result each. Saves one
/// issued word (A-unit mul) and one B-unit add per site; stock spells the
/// resonator self-multiply-accumulate this way (`ymacd` x324 in seg42 sec0).
fn fuse_ymacd(blk: &mut Block, live_out: &BTreeSet<u32>, max_live_at_site: usize) {
    // Exact post-spill live count at each instruction (backward liveness).
    let n_insts = blk.insts.len();
    let mut live_at = vec![0usize; n_insts];
    let mut cur_live: BTreeSet<u32> = live_out.clone();
    for j in (0..n_insts).rev() {
        for &r in &blk.insts[j].results {
            cur_live.remove(&r.0);
        }
        for v in inst_reads(&blk.insts[j]) {
            cur_live.insert(v);
        }
        live_at[j] = cur_live.len();
    }

    // value -> producing instruction index
    let mut producer: BTreeMap<u32, usize> = BTreeMap::new();
    for (j, inst) in blk.insts.iter().enumerate() {
        if inst.results.len() == 1 {
            producer.insert(inst.results[0].0, j);
        }
    }
    // SSA use counts (block-local).
    let mut uses: BTreeMap<u32, usize> = BTreeMap::new();
    for inst in &blk.insts {
        for v in inst_reads(inst) {
            let _ = uses.entry(v).and_modify(|c| *c += 1).or_insert(1);
        }
    }

    // Round-4 gate (2026-12-24): co-liveness. MEASURED mechanism of the
    // fusion regression (+18/25 on fresh relink): the fused op demands D, X,
    // Y live at ONE issue point, while the spelled mul->add lets the product
    // `t` and the early operands dissipate - Stage-A remat + spill growth
    // (+237 words) swamped the word win. The round-2 SSA "chain" classifier
    // was measured INERT (all 138 sites structurally non-chained), so it is
    // replaced by the criterion that tracks the measured mechanism: fuse
    // ONLY where the mul operands are ALREADY live at the add's issue point
    // (each has a consumer at instruction index >= the add), i.e. fusion
    // EXTENDS NO LIVE RANGE. Immediates bind at issue (no register liveness)
    // and pass.
    let mut consumers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (j, inst) in blk.insts.iter().enumerate() {
        for v in inst_reads(inst) {
            consumers.entry(v).or_default().push(j);
        }
    }

    let mut drop: Vec<usize> = Vec::new();
    let dbg = std::env::var("FUSE_YMACD_DEBUG").is_ok();
    let mut n_add = 0usize;
    let mut n_t_val = 0usize;
    let mut n_prod_found = 0usize;
    let mut n_mul_ok = 0usize;
    let mut n_colive = 0usize;
    for i in 0..blk.insts.len() {
        let (l, r) = match &blk.insts[i].op {
            Op::Add(l, r) if blk.insts[i].pred.is_none() && blk.insts[i].results.len() == 1 => {
                (*l, *r)
            }
            // k42's adds are the alu_b form `AddH` (emits `addxy`). Fuse only
            // the pure register form (both operands `Val`): the `hreg` field
            // is the 32-bit-operand carrier and must not be in play.
            Op::AddH { a: Operand::Val(_), b: Operand::Val(_), .. }
                if blk.insts[i].pred.is_none() && blk.insts[i].results.len() == 1 =>
            {
                match &blk.insts[i].op {
                    Op::AddH { a, b, .. } => (*a, *b),
                    _ => continue,
                }
            }
            _ => continue,
        };
        n_add += 1;
        for (t_op, y_op) in [(l, r), (r, l)] {
            let Operand::Val(tv) = t_op else { continue };
            // Y must be a register operand (ymacd Y is a field read; imm
            // binding stays with the existing lowering paths).
            if !matches!(y_op, Operand::Val(_)) {
                continue;
            }
            n_t_val += 1;
            // The product must be single-use, unconditionally produced.
            if uses.get(&tv.0).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(&m) = producer.get(&tv.0) else { continue };
            n_prod_found += 1;
            if m >= i {
                continue;
            }
            let (x_op, d_op) = match &blk.insts[m].op {
                Op::Mul(x, d)
                    if blk.insts[m].pred.is_none() && blk.insts[m].results.len() == 1 =>
                {
                    n_mul_ok += 1;
                    (*x, *d)
                }
                _ => continue,
            };
            // `ymacd rD, X, Y = Y + D*X`: the accumulator is the MULTIPLIED
            // operand D, so exactly one mul operand must be a register read
            // we designate D; the other is X.
            for (x_f, d_f) in [(x_op, d_op), (d_op, x_op)] {
                let Operand::Val(dv) = d_f else { continue };
                // D_pre must be a pre-existing value (not the product).
                if dv == tv {
                    continue;
                }
                // Mandatory RMW legality: `ymacd rD, X, Y` overwrites `rD`, so
                // `dv` MUST be dead after instruction `i` (no consumer at j > i
                // and not live out of the block).
                let d_live_after = live_out.contains(&dv.0)
                    || consumers
                        .get(&dv.0)
                        .map(|js| js.iter().any(|&j| j > i))
                        .unwrap_or(false);
                if d_live_after {
                    continue;
                }
                // Local register-pressure headroom gate: require every
                // instruction across `[m..=i]` to have >= 3 free registers
                // headroom (`<= max_live_at_site`, i.e. <= 5 on 8-reg HW).
                // This allows `sink_readonly_loads` to sink `ld y` between
                // `m` and `i` while ensuring 3-input RMW `ymacd` never
                // crowds the 8-register budget or chokes stereo pairing.
                if (m..=i).any(|k| live_at[k] > max_live_at_site) {
                    continue;
                }
                n_colive += 1;
                let _ = dv;
                blk.insts[i].op = Op::Ymacd { x: x_f, y: y_op, d: d_f };
                drop.push(m);
                break;
            }
            if drop.last().is_some_and(|&j| j == m) {
                break;
            }
        }
    }
    if dbg {
        eprintln!(
            "fuse_ymacd blk {}: adds={} t_is_val={} prod_found={} mul_ok={} colive={} fused={}",
            blk.id.0, n_add, n_t_val, n_prod_found, n_mul_ok, n_colive, drop.len()
        );
    }
    if drop.is_empty() {
        return;
    }
    drop.sort_unstable();
    drop.dedup();
    // Safety: every dropped producer's single use was rewritten above.
    blk.insts = std::mem::take(&mut blk.insts)
        .into_iter()
        .enumerate()
        .filter(|(j, _)| !drop.contains(j))
        .map(|(_, inst)| inst)
        .collect();
}

/// Phase-4 lever (2026-12-24): reuse ONE load of the top-`cap` most-reloaded
/// fixed addresses per block. Each later load of that address becomes
/// `mov rD, master` - M-port traffic drops, register pressure rises by ONE
/// carried value per deduped address (the cap bounds it). Legality: the
/// master may serve a consumer only if no store to that address, no store to
/// the address's bank, and no call/opaque barrier intervenes (the store-alias
/// law `sink_readonly_loads` already enforces). Runs BEFORE
/// `sink_readonly_loads`, which sinks the master to the first remaining load.
fn dedup_fixed_cell_loads(blk: &mut Block, cap: usize, threshold: u32) {
    if cap == 0 {
        return;
    }
    let mut counts: BTreeMap<(MemBank, u16), u32> = BTreeMap::new();
    for inst in &blk.insts {
        if let Op::LoadDirect(MemRef::Fixed(a)) = &inst.op {
            let _ = counts.entry((a.bank, a.offset)).and_modify(|c| *c += 1).or_insert(1);
        }
    }
    let mut hot: Vec<((MemBank, u16), u32)> = counts
        .into_iter()
        .filter(|(_, c)| *c >= threshold)
        .collect();
    hot.sort_by_key(|((bank, off), c)| (std::cmp::Reverse(*c), *bank as u8, *off));
    if std::env::var("DSP_LD_DEDUP_DEBUG").is_ok() {
        eprintln!("dedup: block {} hot cells (>= {}): {:?}", blk.id.0, threshold, hot);
    }
    let hot: Vec<(MemBank, u16)> = hot.into_iter().take(cap).map(|((b, o), _)| (b, o)).collect();

    for (bank, addr_id) in &hot {
        let mut master: Option<u32> = None; // result value of the live master load
        for j in 0..blk.insts.len() {
            let op = &blk.insts[j].op;
            // Barrier check first: any store/opaque op may invalidate the cell.
            if !matches!(op, Op::LoadDirect(MemRef::Fixed(a))
                         if a.bank == *bank && a.offset == *addr_id) {
                let barrier = match op {
                    Op::StoreDirect { addr: sa, .. } => match sa {
                        MemRef::Fixed(x) => x.bank == *bank && x.offset == *addr_id,
                        MemRef::Sym { .. } => true,
                    },
                    Op::StoreIndexed { bank: sb, .. } | Op::StoreRegIndirect { bank: sb, .. } => {
                        sb == bank
                    }
                    Op::TapRequest { .. } => *bank == MemBank::Bank2,
                    Op::Call { .. } | Op::CallIfElse { .. } | Op::TailCall { .. }
                    | Op::Ret { .. } | Op::Opaque { .. } => true,
                    _ => false,
                };
                if barrier {
                    master = None;
                }
                continue;
            }
            let eligible = blk.insts[j].pred.is_none() && blk.insts[j].results.len() == 1;
            if !eligible {
                // A predicated/multi-result load of the SAME cell is a READ,
                // not a write: it never invalidates the master; it is simply
                // not rewritable, so leave the chain intact and skip it.
                continue;
            }
            match master {
                Some(v) => {
                    let res = blk.insts[j].results[0];
                    blk.insts[j].op = Op::Mov(Operand::Val(ValueId(v)));
                    blk.insts[j].results = vec![res];
                }
                None => {
                    master = Some(blk.insts[j].results[0].0);
                }
            }
        }
    }
}

/// Sink unmodified `LoadDirect`s on fixed read-only cells right before their
/// first consumer (register-pressure cut; store-alias law enforced).
fn sink_readonly_loads(blk: &mut Block, live_out: &BTreeSet<u32>) {
    let n = blk.insts.len();
    for i in (0..n).rev() {
        let Some(addr) = (match &blk.insts[i].op {
            Op::LoadDirect(MemRef::Fixed(a))
                if blk.insts[i].pred.is_none() && blk.insts[i].results.len() == 1 =>
            {
                Some(*a)
            }
            _ => None,
        }) else {
            continue;
        };
        let v = blk.insts[i].results[0].0;
        if live_out.contains(&v) {
            continue;
        }
        let Some(first_use) = ((i + 1)..n).find(|&j| inst_reads(&blk.insts[j]).contains(&v)) else {
            continue;
        };
        if first_use == i + 1 {
            continue;
        }
        let blocked = ((i + 1)..first_use).any(|j| match &blk.insts[j].op {
            Op::StoreDirect { addr: MemRef::Fixed(sa), .. } => *sa == addr,
            Op::StoreDirect { addr: MemRef::Sym { .. }, .. } => true,
            Op::StoreIndexed { bank, .. } | Op::StoreRegIndirect { bank, .. } => *bank == addr.bank,
            Op::TapRequest { .. } => addr.bank == MemBank::Bank2,
            Op::Call { .. } | Op::CallIfElse { .. } | Op::TailCall { .. } | Op::Ret { .. }
            | Op::Opaque { .. } => true,
            _ => false,
        });
        if !blocked {
            let ld = blk.insts.remove(i);
            blk.insts.insert(first_use - 1, ld);
        }
    }
}

/// Caller-save spill any SSA value live across a subroutine call (`Op::Call` / `Op::CallIfElse`)
/// across all blocks of a kernel, updating downstream blocks whenever a cross-block value is reloaded.
fn spill_live_across_calls_kernel(
    kernel: &mut Kernel,
    scratch_alloc: &mut ScratchAllocator,
    next_val: &mut u32,
    next_inst: &mut u32,
) -> Result<BTreeMap<BlockId, BTreeMap<u32, u8>>, ExportError> {
    let mut pins_by_block: BTreeMap<BlockId, BTreeMap<u32, u8>> = BTreeMap::new();
    for bi in 0..kernel.blocks.len() {
        let (_li, lo_map) = compute_block_liveness(kernel);
        let bid = kernel.blocks[bi].id;
        let live_out = lo_map.get(&bid).cloned().unwrap_or_default();
        let mut pins = BTreeMap::new();
        let rewrites = spill_live_across_calls(
            &mut kernel.blocks[bi],
            &live_out,
            scratch_alloc,
            next_val,
            next_inst,
            &mut pins,
        )?;
        if !pins.is_empty() {
            pins_by_block.insert(bid, pins);
        }
        if !rewrites.is_empty() {
            for bj in (bi + 1)..kernel.blocks.len() {
                for &(old_v, new_v) in &rewrites {
                    for inst in &mut kernel.blocks[bj].insts {
                        rewrite_inst_val(inst, old_v, new_v);
                    }
                    match &mut kernel.blocks[bj].term {
                        Terminator::Jump(t) => {
                            for a in &mut t.args {
                                if a.0 == old_v { *a = ValueId(new_v); }
                            }
                        }
                        Terminator::Branch { if_true, if_false, .. } => {
                            for t in [if_true, if_false] {
                                for a in &mut t.args {
                                    if a.0 == old_v { *a = ValueId(new_v); }
                                }
                            }
                        }
                        Terminator::Return => {}
                    }
                }
            }
        }
    }
    Ok(pins_by_block)
}

/// Caller-save spill any SSA value live across a subroutine call (`Op::Call` / `Op::CallIfElse`).
/// BMC DSP subroutines share `r0..r7` with no hardware data stack; spilling live values into
/// Bank-1 scratch before the call and reloading after makes calling subroutines completely safe.
fn spill_live_across_calls(
    blk: &mut Block,
    live_out: &BTreeSet<u32>,
    scratch_alloc: &mut ScratchAllocator,
    next_val: &mut u32,
    next_inst: &mut u32,
    _pins: &mut BTreeMap<u32, u8>,
) -> Result<Vec<(u32, u32)>, ExportError> {
    let mut all_rewrites: Vec<(u32, u32)> = Vec::new();
    let mut i = 0usize;
    while i < blk.insts.len() {
        // Only eagerly spill live values across non-register-ABI calls (void / Bank-1 frame).
        // Register-ABI calls (`args` / `ret_regs` / `clobbers`) use exact callee clobber intervals
        // in `cpsat_sched.py` so untouched registers remain live across calls with zero spills!
        let needs_eager_spill = match &blk.insts[i].op {
            Op::Call { args, ret_regs, clobbers, .. }
            | Op::CallIfElse { args, ret_regs, clobbers, .. } => {
                args.is_empty() && ret_regs.is_empty() && clobbers.is_none()
            }
            _ => false,
        };
        if !needs_eager_spill {
            i += 1;
            continue;
        }

        // Values defined strictly before `i` (or block params).
        let mut defined_before: BTreeSet<u32> = blk.params.iter().map(|v| v.0).collect();
        for inst in &blk.insts[..i] {
            for &r in &inst.results {
                defined_before.insert(r.0);
            }
        }

        // Values used strictly after `i` (or in `live_out`).
        let mut used_after: BTreeSet<u32> = live_out.clone();
        for inst in &blk.insts[(i + 1)..] {
            for v in inst_reads(inst) {
                used_after.insert(v);
            }
        }

        let to_spill: Vec<u32> = defined_before.intersection(&used_after).copied().collect();
        if to_spill.is_empty() {
            i += 1;
            continue;
        }

        // Insert stores right before call `i`, reloads right after call `i`, and rewrite later uses.
        let mut pre_stores = Vec::with_capacity(to_spill.len());
        let mut post_loads = Vec::with_capacity(to_spill.len());
        let mut rewrites: Vec<(u32, u32)> = Vec::with_capacity(to_spill.len());

        // T2 producer (per-register f6 stack spill) legality per law 25/30
        // (2026-12-25): no base register. Legal iff
        //  (a) the callee is an EXT body (`CallTarget::Abs`: resident stock
        //      exts, bypass-gated, NOT executed on the k42 program -> the
        //      physical register in the window survives the call), and
        //  (b) all pair values are SIMULTANEOUSLY live across the call
        //      (that is what `to_spill` means), so distinct pair members
        //      occupy distinct physical registers -> distinct stacks.
        // Callee bodies that clobber the window register are the excluded
        // case (a).
        let use_shadow_spill = true;
        let shadow_ok = use_shadow_spill
            && matches!(
                &blk.insts[i].op,
                Op::Call { target: CallTarget::Abs(_), .. }
                    | Op::CallIfElse { on_true: CallTarget::Abs(_), on_false: CallTarget::Abs(_), .. }
            );
        // No r7 base pin: the f6 stack has no base register (P1a/P1h,
        // law 30). SAVE/POP carry base = None.
        let shadow_base: Option<ValueId> = None;

        for v in to_spill {
            // NOTE (T2, 2026-12-24): the hardware f6-stack spill (PUSH+POP,
            // 1+1 B-unit words, no memory-slot words) ships ON (cert-PASS
            // base v5 digest 38324a3e, ISA-PROMOTION-TICKETS); legality is
            // the `shadow_ok` gate above (ext-only call targets).
            if shadow_ok {
                let base = shadow_base;
                let save_val = ValueId(*next_val);
                *next_val += 1;
                let save_id = InstId(*next_inst);
                *next_inst += 1;
                pre_stores.push(Inst {
                    id: save_id,
                    results: vec![save_val],
                    pred: None,
                    op: Op::ShadowSave { v: ValueId(v), base },
                    origin: None,
                });

                let reload_val = ValueId(*next_val);
                *next_val += 1;
                let ld_id = InstId(*next_inst);
                *next_inst += 1;
                post_loads.push(Inst {
                    id: ld_id,
                    results: vec![reload_val],
                    pred: None,
                    op: Op::ShadowPop { tok: save_val, base },
                    origin: None,
                });
                rewrites.push((v, reload_val.0));
                continue;
            }
            let slot = scratch_alloc.alloc().ok_or(ExportError::OutOfScratchSlots {
                block: blk.id,
                value_id: v,
            })?;
            let st_id = InstId(*next_inst);
            *next_inst += 1;
            pre_stores.push(Inst {
                id: st_id,
                results: Vec::new(),
                pred: None,
                op: Op::StoreDirect {
                    addr: MemRef::Fixed(slot),
                    val: Operand::Val(ValueId(v)),
                },
                origin: None,
            });

            let reload_val = ValueId(*next_val);
            *next_val += 1;
            let ld_id = InstId(*next_inst);
            *next_inst += 1;
            post_loads.push(Inst {
                id: ld_id,
                results: vec![reload_val],
                pred: None,
                op: Op::LoadDirect(MemRef::Fixed(slot)),
                origin: None,
            });
            rewrites.push((v, reload_val.0));
        }

        let n_pre = pre_stores.len();
        let n_post = post_loads.len();

        // Splice stores before `i`, then reloads after `i + n_pre`.
        let tail = blk.insts.split_off(i);
        blk.insts.extend(pre_stores);
        let mut tail_iter = tail.into_iter();
        let call_inst = tail_iter.next().unwrap();
        blk.insts.push(call_inst);
        blk.insts.extend(post_loads);
        let after_start = blk.insts.len();
        blk.insts.extend(tail_iter);

        for inst in &mut blk.insts[after_start..] {
            for &(old_v, new_v) in &rewrites {
                rewrite_inst_val(inst, old_v, new_v);
            }
        }
        // Also rewrite terminator args if any spilled value flows to a block param.
        match &mut blk.term {
            Terminator::Jump(t) => {
                for a in &mut t.args {
                    if let Some(&(_, nv)) = rewrites.iter().find(|&&(ov, _)| ov == a.0) {
                        *a = ValueId(nv);
                    }
                }
            }
            Terminator::Branch { if_true, if_false, .. } => {
                for t in [if_true, if_false] {
                    for a in &mut t.args {
                        if let Some(&(_, nv)) = rewrites.iter().find(|&&(ov, _)| ov == a.0) {
                            *a = ValueId(nv);
                        }
                    }
                }
            }
            Terminator::Return => {}
        }

        all_rewrites.extend(rewrites);
        i += n_pre + 1 + n_post;
    }
    Ok(all_rewrites)
}

/// Insert `Op::Mov` copies for register-ABI call arguments or return values that would
/// otherwise conflict on `fixed_regs` (duplicated SSA arg, arg live past the call, or arg
/// already pinned to a different register).
fn legalize_reg_calls(
    blk: &mut Block,
    live_out: &BTreeSet<u32>,
    pinned: &BTreeMap<u32, u8>,
    next_val: &mut u32,
    next_inst: &mut u32,
) {
    let mut i = 0usize;
    while i < blk.insts.len() {
        let mut copies: Vec<(usize, ValueId)> = Vec::new();
        match &blk.insts[i].op {
            Op::Call { args, arg_regs, .. } | Op::CallIfElse { args, arg_regs, .. }
                if !args.is_empty() =>
            {
                let mut used_after: BTreeSet<u32> = live_out.clone();
                for inst in &blk.insts[(i + 1)..] {
                    for v in inst_reads(inst) {
                        used_after.insert(v);
                    }
                }
                let mut seen: BTreeSet<u32> = BTreeSet::new();
                for (k, (&arg, &reg)) in args.iter().zip(arg_regs).enumerate() {
                    let dup = !seen.insert(arg.0);
                    let live_past = used_after.contains(&arg.0);
                    let pin_conflict = pinned.get(&arg.0).map_or(false, |&pr| pr != reg);
                    if dup || live_past || pin_conflict {
                        copies.push((k, arg));
                    }
                }
            }
            Op::Ret { values, ret_regs } if !values.is_empty() => {
                let mut seen: BTreeSet<u32> = BTreeSet::new();
                for (k, (&val, &reg)) in values.iter().zip(ret_regs).enumerate() {
                    let dup = !seen.insert(val.0);
                    let pin_conflict = pinned.get(&val.0).map_or(false, |&pr| pr != reg);
                    if dup || pin_conflict {
                        copies.push((k, val));
                    }
                }
            }
            _ => {}
        }
        if copies.is_empty() {
            i += 1;
            continue;
        }
        let mut movs = Vec::with_capacity(copies.len());
        let mut repls = Vec::with_capacity(copies.len());
        for (idx, orig) in copies {
            let fresh = ValueId(*next_val);
            *next_val += 1;
            let mov_id = InstId(*next_inst);
            *next_inst += 1;
            movs.push(Inst {
                id: mov_id,
                results: vec![fresh],
                pred: None,
                op: Op::Mov(Operand::Val(orig)),
                origin: None,
            });
            repls.push((idx, fresh));
        }
        let n_mov = movs.len();
        match &mut blk.insts[i].op {
            Op::Call { args, .. } | Op::CallIfElse { args, .. } => {
                for (idx, fresh) in repls {
                    args[idx] = fresh;
                }
            }
            Op::Ret { values, .. } => {
                for (idx, fresh) in repls {
                    values[idx] = fresh;
                }
            }
            _ => {}
        }
        let tail = blk.insts.split_off(i);
        blk.insts.extend(movs);
        blk.insts.extend(tail);
        i += n_mov + 1;
    }

    // Output-side legalization: if a register-ABI call's result `res` is still used after a
    // LATER call in the same block (or in `live_out`), copy `res` immediately after the call
    // via `Op::Mov` so `res` occupies its fixed `ret_reg` for 1 cycle and the copy can live
    // safely in any callee-preserved register across later calls.
    let mut i = 0usize;
    while i < blk.insts.len() {
        let is_reg_call_with_res = matches!(
            &blk.insts[i].op,
            Op::Call { ret_regs, .. } | Op::CallIfElse { ret_regs, .. } if !ret_regs.is_empty()
        );
        if !is_reg_call_with_res {
            i += 1;
            continue;
        }
        let next_call = ((i + 1)..blk.insts.len()).find(|&j| {
            matches!(blk.insts[j].op, Op::Call { .. } | Op::CallIfElse { .. })
        });
        let Some(nc) = next_call else {
            i += 1;
            continue;
        };
        let mut used_past_next_call: BTreeSet<u32> = live_out.clone();
        for inst in &blk.insts[nc..] {
            for v in inst_reads(inst) {
                used_past_next_call.insert(v);
            }
        }
        let mut out_movs = Vec::new();
        let mut rewrites = Vec::new();
        for &res in &blk.insts[i].results {
            if used_past_next_call.contains(&res.0) {
                let fresh = ValueId(*next_val);
                *next_val += 1;
                let mov_id = InstId(*next_inst);
                *next_inst += 1;
                out_movs.push(Inst {
                    id: mov_id,
                    results: vec![fresh],
                    pred: None,
                    op: Op::Mov(Operand::Val(res)),
                    origin: None,
                });
                rewrites.push((res.0, fresh.0));
            }
        }
        if out_movs.is_empty() {
            i += 1;
            continue;
        }
        let n_out = out_movs.len();
        let tail = blk.insts.split_off(i + 1);
        blk.insts.extend(out_movs);
        let after_start = blk.insts.len();
        blk.insts.extend(tail);
        for inst in &mut blk.insts[after_start..] {
            for &(old_v, new_v) in &rewrites {
                rewrite_inst_val(inst, old_v, new_v);
            }
        }
        match &mut blk.term {
            Terminator::Jump(t) => {
                for a in &mut t.args {
                    if let Some(&(_, nv)) = rewrites.iter().find(|&&(ov, _)| ov == a.0) {
                        *a = ValueId(nv);
                    }
                }
            }
            Terminator::Branch { if_true, if_false, .. } => {
                for t in [if_true, if_false] {
                    for a in &mut t.args {
                        if let Some(&(_, nv)) = rewrites.iter().find(|&&(ov, _)| ov == a.0) {
                            *a = ValueId(nv);
                        }
                    }
                }
            }
            Terminator::Return => {}
        }
        i += 1 + n_out;
    }
}

/// Remove dead pure `LoadDirect` / `Mov` instructions left behind after Stage A rematerialization.
fn prune_dead_pure_insts(blk: &mut Block, live_out: &BTreeSet<u32>) {
    let mut changed = true;
    while changed {
        changed = false;
        let mut used: BTreeSet<u32> = live_out.clone();
        for inst in &blk.insts {
            for v in inst_reads(inst) {
                used.insert(v);
            }
        }
        let before = blk.insts.len();
        blk.insts.retain(|inst| {
            if inst.pred.is_none() && inst.results.len() == 1 && !used.contains(&inst.results[0].0) {
                !matches!(inst.op, Op::LoadDirect(_) | Op::Mov(_))
            } else {
                true
            }
        });
        if blk.insts.len() < before {
            changed = true;
        }
    }
}
