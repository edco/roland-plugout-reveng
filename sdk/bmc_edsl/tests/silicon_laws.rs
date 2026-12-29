//! Sim-model tests for the three Rung-3 silicon laws pinned by the seg-1458
//! output-gain micro-probes (`mc-1r1/tools/probe_r3_outgain.py`, DSP5):
//!
//! * Law 14 / probe **P4** (`AUDIO_AND_DSP.md`): `ymacd rD, rX, rY` is a
//!   2-destination op: `rD <- X*Y` (the D accumulator is *discarded*, unlike
//!   `mad`), and side-writes `rY <- rY + X*rD_pre` (`rD_pre` = D's pre-instruction
//!   value). Measured 2/2 frames: `(r0,r1,r2) = (0.25,0.5,0.75)` ->
//!   `r0 = 0.375`, `r2 = 0.875`, `r1` untouched.
//! * Law 15 (RETRACTED + REVERSED, seg-1458 cert evidence DSP5): intra-bundle
//!   registers read PRE-BUNDLE state, so a RAW `mul|mul` pair must NEVER pack
//!   into one bundle. The original probe P3 reading ("forward") is retracted:
//!   hex `1503 1402 0442` re-reads as a PARALLEL pair (`r1<-r4*r2 | r0<-r4*r2`),
//!   and the packed RAW chain on silicon computed the consumer from the STALE
//!   pre-bundle register (`0x200A = 0.25 = old_r3 * [c2cf]`).
//! * Law 17 / probe **P6** (`probe_l17_latency.py`): `mac_p1p2` W field is a
//!   FACTOR of the P2 C-term: `rD <- rX*Y + W*C + Z` (measured `+0.5`, the
//!   addend reading `X*Y + W + C*Z = -0.25` is refuted). P6 also shows the
//!   result consumable ONE cycle after issue (latency-2 claim retracted);
//!   P7b shows bank-2 window loads consumable at distance 1.
//! * Law 16 / probes **P2 + P5**: `bic rD, rX, #imm` writes `rD <- imm` (the
//!   `alu_b` `b11_8=14` variant, `result: "rD <- +-rY"`): `rX` is a don't-care
//!   shadow (P2: `[0010]` is the constant `-0.1176147459` = word `9E1BFFFF`
//!   across the whole `rX` sweep), and the Y-dest register is left untouched
//!   (P5: `bic r4,r3,#0.5` -> `r4 = 0.5`, `r3` unchanged).
//!
//! These tests are the sim-model contract for the `k1458_fx` output-gain fix;
//! they must run FAIL before the toolchain models the laws and PASS after.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use bmc_edsl::bridge::{BridgeAction, BridgeSpec, LoweringPolicy, OpKind, TermShape};
use bmc_edsl::bridge_validate::{IsaDoc, ValidatedIsa, validate_bridge};
use bmc_edsl::interp::{FlagLatch, HardwareHooks, Interpreter, MachineState};
use bmc_edsl::ir::{
    Block, BlockId, CoreKind, Inst, InstId, Kernel, MacTerm, MemAddr, MemBank, MemRef, Op,
    Operand, Terminator, ValueId,
};
use bmc_edsl::numfmt::{DspWord, ImmWidth};
use bmc_edsl::prelude::*;
use bmc_edsl::sched_export::{ExportConfig, export_kernel_bundle};

fn w(x: f64) -> DspWord {
    DspWord::from_f64_nearest(x)
}

// ---------------------------------------------------------------------------
// Minimal Mc101 hardware hooks for the probes exercised here.
// ---------------------------------------------------------------------------

struct McHooks;

impl HardwareHooks for McHooks {
    fn eval_cond(&self, _cc: bmc_edsl::ir::CondCode, _flags: &[FlagLatch; 5]) -> bool {
        false
    }

    fn eval_bitwise(&self, _op: bmc_edsl::ir::BitOp, _x: DspWord, _y: DspWord) -> DspWord {
        DspWord::ZERO
    }

    /// Law 16 (probes P2 + P5): `bic rD, rX, Y` -> `rD <- rY` (the `alu_b`
    /// `b11_8 = 14` variant, isa.json `result: "rD <- +-rY"`, DspProbe
    /// law/B5_bic 12/12 seeds). P2: `rD` is the constant imm `9E1BFFFF` over
    /// the whole `rX` sweep (X don't-care shadow); P5: sign of the imm is
    /// kept (`+0.5 -> +0.5`) and the `rY` register is untouched.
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
        _width: bmc_edsl::ir::TapWidth,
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

// ---------------------------------------------------------------------------
// Hand-built Kernel helper (probe-shaped, no eDSL sugar).
// ---------------------------------------------------------------------------

struct ProbeKernel {
    k: Kernel,
    next_val: u32,
    next_inst: u32,
}

impl ProbeKernel {
    fn new(name: &str) -> Self {
        Self {
            k: Kernel {
                name: name.into(),
                entry: BlockId(0),
                required_core: CoreKind::Standard,
                sym_slots: Vec::new(),
                blocks: vec![Block {
                    id: BlockId(0),
                    params: Vec::new(),
                    insts: Vec::new(),
                    term: Terminator::Return,
                }],
                poked_imms: Vec::new(),
                ring_shifts: Vec::new(),
                num_values: 0,
                reg_abi: None,
            },
            next_val: 0,
            next_inst: 0,
        }
    }

    fn push(&mut self, op: Op) -> Vec<ValueId> {
        let n = op.num_results();
        let results: Vec<ValueId> = (0..n)
            .map(|_| {
                let v = ValueId(self.next_val);
                self.next_val += 1;
                v
            })
            .collect();
        self.k.blocks[0].insts.push(Inst {
            id: InstId(self.next_inst),
            results: results.clone(),
            pred: None,
            op,
            origin: None,
        });
        self.next_inst += 1;
        results
    }

    fn ld(&mut self, offset: u16) -> ValueId {
        self.push(Op::LoadDirect(MemRef::Fixed(MemAddr {
            bank: MemBank::Bank1,
            offset,
        })))[0]
    }

    fn st(&mut self, offset: u16, v: ValueId) {
        self.push(Op::StoreDirect {
            addr: MemRef::Fixed(MemAddr {
                bank: MemBank::Bank1,
                offset,
            }),
            val: Operand::Val(v),
        });
    }

    fn finish(mut self) -> Kernel {
        self.k.num_values = self.next_val;
        self.k.validate().expect("probe kernel must validate");
        self.k
    }
}

fn bank1(mem: &MachineState, offset: u16) -> DspWord {
    mem.read_mem(MemAddr {
        bank: MemBank::Bank1,
        offset,
    })
}

// ---------------------------------------------------------------------------
// Law 14 (corrected 2026-12-21, live-verified 3/3 on DSP5): `ymacd rD, rX, rY`
// is a single-destination op computing `rD <- rY + rD * rX`; `rX` and `rY` are
// untouched.
// ---------------------------------------------------------------------------

#[test]
fn law14_ymacd_single_destination_semantics() {
    // Live-verified DSP5: (D=0.125, X=0.5, Y=0.375) -> D=+0.4375, X=+0.5, Y=+0.375.
    let mut pk = ProbeKernel::new("law14_ymacd");
    let d_old = pk.ld(0x0300); // rD = 0.125
    let x = pk.ld(0x0301); // rX = 0.5
    let y = pk.ld(0x0302); // rY = 0.375
    let res = pk.push(Op::Ymacd {
        x: Operand::Val(x),
        y: Operand::Val(y),
        d: Operand::Val(d_old),
    });
    assert_eq!(res.len(), 1, "ymacd has 1 output (rD)");
    let d_new = res[0];
    pk.st(0x0010, d_new); // st rD, [0010]
    pk.st(0x0020, x); // st rX, [0020]  (X untouched)
    pk.st(0x0030, y); // st rY, [0030]  (Y untouched)
    let k = pk.finish();

    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    state.write_mem(
        MemAddr { bank: MemBank::Bank1, offset: 0x0300 },
        w(0.125),
    );
    state.write_mem(
        MemAddr { bank: MemBank::Bank1, offset: 0x0301 },
        w(0.5),
    );
    state.write_mem(
        MemAddr { bank: MemBank::Bank1, offset: 0x0302 },
        w(0.375),
    );
    interp.step(&k, &mut state).expect("ymacd kernel must run");

    assert_eq!(
        bank1(&state, 0x0010),
        w(0.4375),
        "law 14: ymacd writes rD = Y + D*X = 0.375 + 0.125*0.5 = 0.4375"
    );
    assert_eq!(
        bank1(&state, 0x0020),
        w(0.5),
        "law 14: rX must be untouched"
    );
    assert_eq!(
        bank1(&state, 0x0030),
        w(0.375),
        "law 14: rY must be untouched"
    );

    // Emission path: the bridge rule must emit the real `ymacd rD, rX, rY`
    // mnemonic (not a `mad`/`mac` stand-in).
    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export ymacd kernel");
    let emitted = run_py_pipeline("law14_ymacd", &exported, &isa_path, "auto");
    let asm_src = emitted["asm"].as_str().unwrap();
    let ymacd_line = asm_src
        .lines()
        .find(|l| l.contains("ymacd "))
        .expect("emitted asm must contain the ymacd mnemonic:\n{asm_src}");
    println!("law14 ymacd line: {ymacd_line}");
}

// ---------------------------------------------------------------------------
// Law 25: `f6 rD, r0/r1/r2` = per-register SHADOW BANK.
// Measured 2026-12-21 (live DSP5, vol2 §6, verified across r0/r1/r4/r5):
//   Y=0 SAVE `shadow[d] <- pre-bundle r[d]` (r[d] unchanged, co-bundled
//       arithmetic sees the pre-op value);
//   Y=1 POP  `r[d] <- shadow[d]; shadow[d] <- 0`;
//   Y=2 PEEK `r[d] <- shadow[d]` (shadow kept); Y=3..7 no-op.
// PROGRAM-LEVEL LIVE 2026-12-24: stock:42 with all 200 f6 words (all
// Y=0/1 sites) patched to the f7 no-op diverges at the ring position/state
// checkpoints (k42_cert.py A/B, 8 cells); identical-words control 0/115.
// Stock seg42 uses these as 1-word register save/restore (unit B) around
// the mac/mul pairs on the 2143/2144/2149/214a/212a/212b/21c0../21f0..
// position/state registers.
// ---------------------------------------------------------------------------

#[test]
fn law25_f6_shadow_bank_save_pop_peek() {
    let mut pk = ProbeKernel::new("law25_f6_shadow");
    let a = pk.ld(0x0300); // 0.5
    let tok = pk.push(Op::ShadowSave { v: a, base: None })[0]; // SAVE (token = identity)
    let pop = pk.push(Op::ShadowPop { tok, base: None })[0];
    let peek = pk.push(Op::ShadowPeek { tok })[0];
    pk.st(0x0010, tok); // token passes the value through unchanged
    pk.st(0x0020, pop); // POP delivers the saved word
    pk.st(0x0030, peek); // PEEK delivers it again (shadow kept)
    let k = pk.finish();

    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    state.write_mem(
        MemAddr { bank: MemBank::Bank1, offset: 0x0300 },
        w(0.5),
    );
    interp.step(&k, &mut state).expect("shadow bank kernel must run");
    for off in [0x0010u16, 0x0020, 0x0030] {
        assert_eq!(
            bank1(&state, off),
            w(0.5),
            "shadow bank: token/POP/PEEK all deliver the exact saved word (0.5), cell {off:#06x}"
        );
    }

    // Emission path: the scheduler must emit the real f6 words (Y=0/1/2),
    // not mov/add stand-ins.
    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export shadow bank kernel");
    let emitted = run_py_pipeline("law25_f6_shadow", &exported, &isa_path, "auto");
    let asm_src = emitted["asm"].as_str().unwrap();
    // The scheduler's strict PUSH/POP pairing reads CandidateJson.f6_y:
    // the export must carry it on every f6 candidate (0=PUSH, 1=POP, 2=SWAP).
    let f6_ys: Vec<Option<u8>> = exported.blocks.iter()
        .flat_map(|b| b.insts.iter())
        .flat_map(|i| i.candidates.iter())
        .filter(|c| c.mnemonic == "f6")
        .map(|c| c.f6_y)
        .collect();
    assert_eq!(
        f6_ys, vec![Some(0), Some(1), Some(2)],
        "exported f6 candidates must carry f6_y PUSH/POP/SWAP"
    );
    assert!(
        asm_src.contains("f6 r") && asm_src.contains(", r0")
            && asm_src.contains(", r1") && asm_src.contains(", r2"),
        "emitted asm must contain f6 SAVE(r0)/POP(r1)/PEEK(r2) words:\n{asm_src}"
    );
    // Word-level: f6 words = (8+d)<<12 | f6 nibble (0x0f60) | Y.
    let words: Vec<u32> = serde_json::from_value(emitted["words"].clone())
        .expect("emitted words array");
    let f6s: Vec<u32> = words
        .into_iter()
        .filter(|wd| (wd & 0x0ff0) == 0x0f60)
        .collect();
    let ys: Vec<u32> = f6s.iter().map(|wd| wd & 0xf).collect();
    assert_eq!(ys.len(), 3, "three f6 words (SAVE+POP+PEEK) must be emitted");
    assert_eq!(ys, vec![0, 1, 2], "f6 Y selectors = SAVE(0), POP(1), PEEK(2)");
}

// ---------------------------------------------------------------------------
// RMW-input legality (k42 Test B root cause, 2026-12-24): a bridge
// `dest_read` binding (ymacd/ymsubd: `rD <- Y + D*X`) writes the result BACK
// into the D input register, destroying it. Two stereo-lane ops taking RMW
// encodings on a SHARED input merge onto one register (the regalloc
// union-find coalesces each RMW in/out pair), and the second lane's write
// clobbers the first -> stereo lane collapse (silicon: 0x212d == 0x212e from
// sample 1, cert v2 Test B 21-cell FAIL). Each lane must own its D register
// (stock law: per-lane coefficient registers, seg42.s:2684/2686).
// ---------------------------------------------------------------------------
#[test]
fn law_rmw_shared_input_stereo_lanes() {
    let mut pk = ProbeKernel::new("law_rmw_shared");
    let c = pk.ld(0x0300); // ONE coefficient load shared by the L/R lanes
    let xl = pk.ld(0x0310);
    let xr = pk.ld(0x0311);
    let yl = pk.ld(0x0320);
    let yr = pk.ld(0x0321);
    let l = pk.push(Op::Mac {
        p1: Some(MacTerm::Product(Operand::Val(xl), Operand::Val(c))),
        neg_p1: false,
        w: Some(Operand::Val(yl)),
        p2: None,
        half: false,
        w_mul_c: false,
    })[0];
    let r = pk.push(Op::Mac {
        p1: Some(MacTerm::Product(Operand::Val(xr), Operand::Val(c))),
        neg_p1: false,
        w: Some(Operand::Val(yr)),
        p2: None,
        half: false,
        w_mul_c: false,
    })[0];
    pk.st(0x0010, l);
    pk.st(0x0020, r);
    let k = pk.finish();

    // IR semantics: both lanes compute independently from the shared c.
    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    for (off, val) in [
        (0x0300, 0.5f64),
        (0x0310, 0.25),
        (0x0311, -0.75),
        (0x0320, 1.0),
        (0x0321, 2.0),
    ] {
        state.write_mem(MemAddr { bank: MemBank::Bank1, offset: off }, w(val));
    }
    interp.step(&k, &mut state).expect("shared-RMW kernel runs");
    assert_eq!(bank1(&state, 0x0010), w(1.125), "L lane = xl*c + yl");
    assert_eq!(bank1(&state, 0x0020), w(1.625), "R lane = xr*c + yr");

    // Emission: the scheduler must keep the lane D registers distinct.
    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export shared-RMW kernel");

    // Exported-bundle audit (clone pass, pre-scheduler): no value may feed
    // the RMW input of 2+ ops when any consumer is RMW-ONLY (every candidate
    // carries the binding) - the scheduler's mutual-exclusion law alone is
    // INFEASIBLE there, so the producer must have been cloned per lane.
    {
        use std::collections::{HashMap, HashSet};
        for blk in &exported.blocks {
            let raw = serde_json::to_value(blk).unwrap();
            let mut users: HashMap<u32, Vec<usize>> = HashMap::new();
            let mut rmw_only: Vec<HashSet<u32>> = Vec::new();
            for (j, it) in raw["insts"].as_array().unwrap().iter().enumerate() {
                let cands = it["candidates"].as_array().unwrap();
                let mut any: HashSet<u32> = HashSet::new();
                for c in cands {
                    for p in c["rmw_pairs"].as_array().unwrap() {
                        any.insert(p[0].as_u64().unwrap() as u32);
                    }
                }
                let mut all = any.clone();
                for c in cands {
                    let cs: HashSet<u32> = c["rmw_pairs"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| p[0].as_u64().unwrap() as u32)
                        .collect();
                    all.retain(|v| cs.contains(v));
                }
                rmw_only.push(all);
                for v in &any {
                    users.entry(*v).or_default().push(j);
                }
            }
            for (v, ul) in &users {
                if ul.len() >= 2 && ul.iter().any(|j| rmw_only[*j].contains(v)) {
                    panic!(
                        "exported bundle: value {v} feeds the destroying RMW input of {} ops \
                         with an RMW-only consumer and was not cloned: {ul:?}",
                        ul.len()
                    );
                }
            }
        }
    }

    // Scheduler law (emitted asm): no bundle may contain two arithmetic RMW
    // ops writing the SAME destination register (the collapse signature).
    let emitted = run_py_pipeline("law_rmw_shared", &exported, &isa_path, "auto");
    let asm_src = emitted["asm"].as_str().unwrap();
    for (li, line) in asm_src.lines().enumerate() {
        let mut dests: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for tok in line.split(" | ") {
            let t = tok.trim();
            for m in ["ymacd ", "ymsubd ", "mad "] {
                if let Some(rest) = t.strip_prefix(m) {
                    *dests
                        .entry(rest.split(',').next().unwrap().trim().to_string())
                        .or_insert(0) += 1;
                }
            }
        }
        for (d, n) in dests {
            assert!(
                n < 2,
                "bundle {li}: {n} RMW ops write {d} (lane collapse):\n{asm_src}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Law 25b: `f6 rD, rY` Y=3..7 is a measured NO-OP marker form (vol2 §6),
// stock-used across the corpus (Y=4 ×82, Y=5 ×251, Y=6 ×74, Y=7 ×93 words).
// Emission-parity pin (Hard Rule 9): the builder offers it, and the scheduler
// emits the exact words with the literal Y selector.
// ---------------------------------------------------------------------------

#[test]
fn law25b_f6_shadow_noop_marker_y3_y7() {
    let mut pk = ProbeKernel::new("law25b_f6_noop");
    let a = pk.ld(0x0300); // 0.5
    let n4 = pk.push(Op::ShadowNoop { y: 4 })[0];
    let n7 = pk.push(Op::ShadowNoop { y: 7 })[0];
    pk.st(0x0010, a);   // value untouched by the markers
    pk.st(0x0020, n4);  // marker results are placeholders (0)
    pk.st(0x0030, n7);
    let k = pk.finish();

    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    state.write_mem(
        MemAddr { bank: MemBank::Bank1, offset: 0x0300 },
        w(0.5),
    );
    interp.step(&k, &mut state).expect("noop-marker kernel must run");
    assert_eq!(bank1(&state, 0x0010), w(0.5), "Y=3..7 markers must not disturb live values");

    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export noop-marker kernel");
    let emitted = run_py_pipeline("law25b_f6_noop", &exported, &isa_path, "auto");
    let words: Vec<u32> = serde_json::from_value(emitted["words"].clone())
        .expect("emitted words array");
    let ys: Vec<u32> = words
        .into_iter()
        .filter(|wd| (wd & 0x0ff0) == 0x0f60)
        .map(|wd| wd & 0xf)
        .collect();
    assert_eq!(ys, vec![4, 7], "f6 marker words with literal Y=4 and Y=7 selectors");
}

// ---------------------------------------------------------------------------
// Law 26: `f7 rD, rY` is a measured NO-OP marker (corpus x2,261 words,
// 1,132 segments; stock co-bundles `f7 r7,r5 | f7 r6,r5 | cond 0,13,7`).
// Emission-parity pin (T4): builder offers it, scheduler emits the words,
// live values untouched.
// ---------------------------------------------------------------------------

#[test]
fn law26_f7_marker_noop_emission() {
    let mut pk = ProbeKernel::new("law26_f7_marker");
    let a = pk.ld(0x0300); // 0.5
    let m5 = pk.push(Op::MarkerNoop { y: 5 })[0];
    let m6 = pk.push(Op::MarkerNoop { y: 6 })[0];
    pk.st(0x0010, a);
    pk.st(0x0020, m5);
    pk.st(0x0030, m6);
    let k = pk.finish();

    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    state.write_mem(
        MemAddr { bank: MemBank::Bank1, offset: 0x0300 },
        w(0.5),
    );
    interp.step(&k, &mut state).expect("f7-marker kernel must run");
    assert_eq!(bank1(&state, 0x0010), w(0.5), "f7 markers must not disturb live values");

    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export f7-marker kernel");
    let emitted = run_py_pipeline("law26_f7_marker", &exported, &isa_path, "auto");
    let asm_src = emitted["asm"].as_str().unwrap();
    assert!(asm_src.contains("f7 r"), "emitted asm must contain f7 marker words:\n{asm_src}");
    let words: Vec<u32> = serde_json::from_value(emitted["words"].clone())
        .expect("emitted words array");
    // f7 word shape: (8+d)<<12 | 0x0f70 | Y.
    let f7s: Vec<u32> = words
        .into_iter()
        .filter(|wd| (wd & 0x0ff0) == 0x0f70)
        .collect();
    let ys: Vec<u32> = f7s.iter().map(|wd| wd & 0xf).collect();
    assert_eq!(ys, vec![5, 6], "f7 marker words with literal Y=5 and Y=6 selectors");
}

// ---------------------------------------------------------------------------
// Law 16 / P2 + P5: `bic rD, rX, #imm` -> `rD <- imm`, rX shadow, Y untouched.
// ---------------------------------------------------------------------------

#[test]
fn law16_bic_imm_operand_semantics_p2_p5() {
    let mut pk = ProbeKernel::new("law16_bic_p2_p5");
    let r3 = pk.ld(0x0302); // r3 seed (probe P5 sweeps rX here)
    let pos = pk.push(Op::Bic {
        x: r3,
        y: Operand::Imm(w(0.5), ImmWidth::Imm32),
    })[0]; // bic r4, r3, #0.5      (P5)
    let neg = pk.push(Op::Bic {
        x: r3,
        y: Operand::Imm(w(-0.117_614_745_9), ImmWidth::Imm32),
    })[0]; // bic r2, r0, #-0.1176147459 (P2)
    pk.st(0x0010, neg);
    pk.st(0x0020, pos);
    pk.st(0x0030, r3);
    let k = pk.finish();

    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    // P2 sweep input: rX = 1*0.5 = 0.5 (nonzero, nonzero, nonzero — andn(x,y)
    // would produce a value-dependent result; silicon gives the constant imm).
    state.write_mem(
        MemAddr { bank: MemBank::Bank1, offset: 0x0302 },
        w(0.5),
    );
    interp.step(&k, &mut state).expect("P2/P5 kernel must run");

    // P2: rD = imm word 9E1BFFFF, constant over the rX sweep.
    assert_eq!(
        bank1(&state, 0x0010).to_raw(),
        0x9E1B_FFFF,
        "P2: bic rD, rX, #-0.1176147459 -> rD = imm (word 9E1BFFFF), rX-shadow"
    );
    // P5: bic r4, r3, #0.5 -> r4 = +0.5 (sign of the imm kept).
    assert_eq!(
        bank1(&state, 0x0020),
        w(0.5),
        "P5: bic r4, r3, #0.5 -> r4 = +0.5"
    );
    assert_eq!(
        bank1(&state, 0x0030),
        w(0.5),
        "P5: the rX/Y-adjacent register r3 must be untouched (single-dest law)"
    );
}

#[test]
fn law16_bic_imm_rule_is_emittable() {
    // The bridge must let the backend EMIT `bic rD, rX, #imm` (policy "both"):
    // the port's sign-select idiom depends on it. Today the rule is a plain
    // map rule whose lowering semantics are not the measured P2/P5 law.
    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let k = build_kernel("law16_bic_export", |k| {
        let inp = k.slot(0x0300);
        let out = k.slot(0x0010);
        let v = inp.get();
        out.set(v.bic(imm32(-0.117_614_745_9)));
    });
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("bic #imm must be emittable (policy both) after law-16 promotion");
    let emitted = run_py_pipeline("law16_bic_export", &exported, &isa_path, "auto");
    let asm_src = emitted["asm"].as_str().unwrap();
    assert!(
        asm_src.lines().any(|l| l.contains("bic ")),
        "exported asm must contain the bic mnemonic:\n{asm_src}"
    );
}

// ---------------------------------------------------------------------------
// Law 15 / P3: a forward `mul|mul` chain may pack into ONE bundle (producer
// word first; the consumer reads the value the producer wrote in the same
// bundle). The reverse shape (consumer first, producer's src clobbered) is
// the probe-7 forbidden form and must never be emitted.
// ---------------------------------------------------------------------------

// Law 15 (revised): `mul|mul` words in ONE bundle read PRE-BUNDLE register
// values — the hardware is fully parallel inside a bundle. Evidence: seg 1458
// cert on DSP5, where a packed forward chain `mul r3, r5, r4 | mul r0, r3, r2`
// (r3 = [03bd] = 0, r4 = [c2d0], r2 = [c2cf] = 0.5, r5 = 0.5 pre-chain) made
// 0x200A read `old_r3 * r2` = 0.25 on silicon, NOT the chain value 0. Probe
// P3 hex `1503 1402 0442` re-read: producer `r1 <- r4*r2`, consumer
// `r0 <- r4*r2` — a PARALLEL pair sharing pre-bundle r4/r2, not a RAW chain.
// The scheduler must therefore keep a `mul` RAW consumer in a LATER bundle.
#[test]
fn law15_mulmul_raw_never_packed_in_one_bundle() {
    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    // Producer/consumer mul chain sharing one register (the packed shape that
    // mis-evaluated on silicon).
    let k = build_kernel("law15_mulmul", |k| {
        let in1 = k.slot(0x0021);
        let in2 = k.slot(0x0022);
        let o1 = k.slot(0x0010);
        let o2 = k.slot(0x0020);
        let x = in1.get();
        let z = in2.get();
        let a = x * z; // producer mul
        let b = a * z; // consumer mul, RAW on `a`
        o1.set(b);
        o2.set(a);
    });
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export law15 kernel");
    run_py_pipeline("law15_mulmul", &exported, &isa_path, "auto");

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sched: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("target/e2e/law15_mulmul.sched.json")).unwrap(),
    )
    .unwrap();

    // Silicon law: no bundle may contain two `mul` ops where one reads a
    // register the other writes (parallel pre-bundle reads would consume the
    // STALE value — the 0x200A = 0.25 cert failure).
    for bundle in sched["blocks"][0]["bundles"].as_array().unwrap() {
        let ops = bundle["ops"].as_array().unwrap();
        let muls: Vec<&serde_json::Value> = ops
            .iter()
            .filter(|o| o["mnemonic"].as_str() == Some("mul"))
            .collect();
        for (pi, p) in muls.iter().enumerate() {
            let p_out = p["out_regs"].as_array().unwrap()[0].as_u64().unwrap();
            for (ci, c) in muls.iter().enumerate() {
                if pi == ci {
                    continue; // self-reference (rD = rD * rY) is one word, legal
                }
                let c_in = c["in_regs"].as_array().unwrap();
                assert!(
                    !c_in.iter().any(|r| r.as_u64() == Some(p_out)),
                    "law 15 (parallel pre-bundle reads): mul RAW chain packed in one bundle: {p:?} -> {c:?}, bundle ops: {ops:?}"
                );
            }
        }
    }

    // The sim keeps the chain value exact (separate bundles): [0020] = x*z*z.
    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    // `k.slot(0x0021)` addresses Bank0 (slot high nibble = bank).
    state.write_mem(MemAddr { bank: MemBank::Bank0, offset: 0x0021 }, w(0.5));
    state.write_mem(MemAddr { bank: MemBank::Bank0, offset: 0x0022 }, w(0.25));
    interp.step(&k, &mut state).expect("law15 kernel must run");
    let rd = |off: u16| state.read_mem(MemAddr { bank: MemBank::Bank0, offset: off });
    assert_eq!(rd(0x0010), w(0.03125));
    assert_eq!(rd(0x0020), w(0.125));
}

// ---------------------------------------------------------------------------
// shared pipeline helpers (mirror `tests/end_to_end.rs`)
// ---------------------------------------------------------------------------

fn load_isa_and_bridge() -> (PathBuf, IsaDoc, BridgeSpec, ValidatedIsa) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let isa_path = root.join("../../asm/isa.json");
    let bridge_path = root.join("isa_bridge.toml");
    let isa: IsaDoc =
        serde_json::from_str(&std::fs::read_to_string(&isa_path).unwrap()).unwrap();
    let bridge: BridgeSpec =
        toml::from_str(&std::fs::read_to_string(&bridge_path).unwrap()).unwrap();
    let validated = validate_bridge(&isa, &bridge).expect("bridge must validate");
    (isa_path, isa, bridge, validated)
}

fn run_py_pipeline(
    name: &str,
    exported: &bmc_edsl::sched_export::ExportedKernel,
    isa_path: &Path,
    sched_mode: &str,
) -> serde_json::Value {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out_dir = root.join("target/e2e");
    std::fs::create_dir_all(&out_dir).unwrap();

    let bundle_path = out_dir.join(format!("{name}.bundle.json"));
    let sched_path = out_dir.join(format!("{name}.sched.json"));
    let asm_path = out_dir.join(format!("{name}.asm.json"));

    std::fs::write(&bundle_path, serde_json::to_string_pretty(exported).unwrap()).unwrap();

    let venv_py = root.join(".venv/bin/python");
    let py = if let Ok(env_py) = std::env::var("BMC_EDSL_PYTHON") {
        PathBuf::from(env_py)
    } else if venv_py.exists() {
        venv_py
    } else {
        PathBuf::from("python3")
    };

    let sched_out = Command::new(&py)
        .arg(root.join("sched/cpsat_sched.py"))
        .arg("--isa")
        .arg(isa_path)
        .arg("--block")
        .arg(&bundle_path)
        .arg("--mode")
        .arg(sched_mode)
        .arg("--time-limit")
        .arg("10")
        .arg("--out")
        .arg(&sched_path)
        .output()
        .expect("run cpsat_sched.py");
    assert!(
        sched_out.status.success(),
        "cpsat_sched.py failed for {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&sched_out.stdout),
        String::from_utf8_lossy(&sched_out.stderr)
    );

    let emit_out = Command::new(&py)
        .arg(root.join("sched/emit_asm.py"))
        .arg("--schedule")
        .arg(&sched_path)
        .arg("--bundle")
        .arg(&bundle_path)
        .arg("--out")
        .arg(&asm_path)
        .output()
        .expect("run emit_asm.py");
    assert!(
        emit_out.status.success(),
        "emit_asm.py failed for {name}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&emit_out.stdout),
        String::from_utf8_lossy(&emit_out.stderr)
    );

    serde_json::from_str(&std::fs::read_to_string(&asm_path).unwrap()).unwrap()
}

// ---------------------------------------------------------------------------
// Law 17 / probe P6: `mac_p1p2` formula `rD <- rX*Y + W*C + Z`.
// ---------------------------------------------------------------------------

#[test]
fn law17_mac_p1p2_w_multiplies_c_p6() {
    // P6 (mc-1r1/tools/probe_l17_latency.py, DSP5): `mac_p1p2 r7, r0, r1,
    // -r2, r1, r2` with r0=0.5, r1=0.25, r2=0.5 -> [0010] = +0.5 =
    // X*Y + W*C + Z (0.125 + (-0.5*0.25) + 0.5). The addend reading
    // (X*Y + W + C*Z = -0.25) is refuted by silicon. At the IR level we pin
    // the w_mul_c evaluation with positive operands: X=0.5, Y=0.25, W=1.0,
    // C=0.5, Z=0.125 -> 0.125 + 0.5 + 0.125 = 0.75; the addend reading
    // (0.125 + 1.0 + 0.0625 = 1.1875) must NOT appear.
    let mut pk = ProbeKernel::new("law17_mac_p1p2_p6");
    let x = pk.ld(0x0300); // 0.5
    let y = pk.ld(0x0301); // 0.25
    let wv = pk.ld(0x0302); // 1.0
    let cv = pk.ld(0x0303); // 0.5
    let zv = pk.ld(0x0304); // 0.125
    let res = pk.push(Op::Mac {
        p1: Some(MacTerm::Product(Operand::Val(x), Operand::Val(y))),
        neg_p1: false,
        w: Some(Operand::Val(wv)),
        p2: Some(MacTerm::Product(Operand::Val(cv), Operand::Val(zv))),
        half: false,
        w_mul_c: true,
    });
    pk.st(0x0010, res[0]);
    let k = pk.finish();

    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    for (off, v) in [(0x0300, 0.5), (0x0301, 0.25), (0x0302, 1.0), (0x0303, 0.5), (0x0304, 0.125)] {
        state.write_mem(MemAddr { bank: MemBank::Bank1, offset: off }, w(v));
    }
    interp.step(&k, &mut state).expect("P6 kernel must run");

    assert_eq!(
        bank1(&state, 0x0010),
        w(0.75),
        "P6 law: rD = X*Y + W*C + Z; the addend reading (1.1875) is refuted"
    );

    // Bridge wiring: exactly the two register-coefficient `mac_p1p2*` rules
    // carry `w_mul_c = true` in `isa_bridge.toml`, deserialized into
    // `OpAttrs::w_mul_c` (the field driving the `lift.rs` flag and the
    // swapped-flat `(W,C,Z) = (Ct,Zt,Wt)` binding in `sched_export.rs`);
    // the imm-span cN/wcN variants keep their cert-validated addend
    // semantics (`Wimm = 0` coincidence, Manager audit 2026-12-16).
    let (_, _, bridge, _) = load_isa_and_bridge();
    let mut wmul_true: Vec<&str> = Vec::new();
    for r in &bridge.rules {
        if let BridgeAction::Map(m) = &r.action {
            if m.attrs.w_mul_c {
                wmul_true.push(r.mnemonic.as_str());
            }
        }
    }
    assert_eq!(
        wmul_true,
        ["mac_p1p2", "mac_p1p2wp2"],
        "only the register-coefficient mac_p1p2* rules are w_mul_c = true"
    );
}

#[test]
fn bank2_indexed_post_inc_matches_dsp5_silicon() {
    // DSP5-B2IDX 2026-12-21:
    //   stb2_8a (0x8a): B2[h6 + Y] <- r, no post-inc
    //   stb2_8c (0x8c): B2[h4 + Y] <- r; h4 += 1 (word slot)
    let k = build_kernel("b2idx_postinc", |kb| {
        kb.set_hreg(HReg::H6, DspWord::ZERO.add_index_16384(1));
        kb.store_indexed(MemBank::Bank2, HReg::H6, 0, w(1.5));
        kb.store_indexed(MemBank::Bank2, HReg::H6, 0, w(2.5));

        kb.set_hreg(HReg::H4, DspWord::ZERO.add_index_16384(1));
        kb.store_indexed_post_inc(MemBank::Bank2, HReg::H4, 0, w(1.5));
        kb.store_indexed_post_inc(MemBank::Bank2, HReg::H4, 0, w(2.5));
    });

    let mut state = MachineState::new(0x0800, 0x0010);
    Interpreter::new(McHooks).step(&k, &mut state).expect("b2idx kernel must run");

    assert_eq!(
        state.read_mem(MemAddr { bank: MemBank::Bank2, offset: 1 }),
        w(1.5),
        "first stb2_8c writes B2[1] = 1.5 before h4 += 1"
    );
    assert_eq!(
        state.read_mem(MemAddr { bank: MemBank::Bank2, offset: 2 }),
        w(2.5),
        "second stb2_8c writes B2[2] = 2.5 after h4 += 1"
    );
    assert_eq!(state.hregs[HReg::H6.index()].to_index_16384(), 1, "stb2_8a must not post-inc h6");
    assert_eq!(state.hregs[HReg::H4.index()].to_index_16384(), 3, "two stb2_8c must advance h4 from 1 to 3");

    let (_, _, bridge, _) = load_isa_and_bridge();
    let check = |mn: &str, hreg: u8, post_inc: bool| {
        let r = bridge.rules.iter().find(|r| r.mnemonic == mn).expect(mn);
        assert_eq!(r.policy, bmc_edsl::bridge::LoweringPolicy::Both, "{mn} must be promoted to both");
        let BridgeAction::Map(m) = &r.action else { panic!("{mn} must be map") };
        assert_eq!(m.attrs.bank, Some(2));
        assert_eq!(m.attrs.hreg, Some(hreg));
        assert_eq!(m.attrs.post_inc, post_inc);
    };
    check("ldb2_8a", 6, false);
    check("stb2_8a", 6, false);
    check("stb2_8c", 4, true);
}

#[test]
fn tier2b_bank2_post_inc_store_pairs_get_exact_delta_zero() {
    // Tier 2b-B: consecutive unconditional post-inc indexed stores on a 2W bank
    // (the `sec1` delay-clear pattern; stock:42 runs `stb2_8c | stb2_8c` bundles
    // every sample on DSP5, hardware unit-increment sequences addresses in-bundle)
    // must co-schedule: pairs (0,1) and (2,3) get an exact_delta == 0 edge, and the
    // intra-pair hreg/bank serial chain edges are suppressed.
    let kernel = build_kernel("b2_pair_deps", |k| {
        k.set_hreg(HReg::H4, DspWord::ZERO.add_index_16384(1));
        let v = k.slot(0x2119).get();
        for _ in 0..4 {
            k.store_indexed_post_inc(MemBank::Bank2, HReg::H4, 0, v);
        }
        k.slot(0x211a).set(v);
    });

    let (_, isa, bridge, validated) = load_isa_and_bridge();
    // Default OFF: bare dual-store bundles alias on DSP5 (`probe_dual_stb2.py` 2026-12-22),
    // so the shipping export must contain NO pair edges...
    let exported_off = bmc_edsl::sched_export::export_kernel_bundle(
        &kernel, &isa, &bridge, &validated,
        &bmc_edsl::sched_export::ExportConfig::default(), &BTreeMap::new(),
    )
    .expect("b2 pair kernel must export (default cfg)");
    assert!(
        !exported_off.blocks[0].deps.iter().any(|d| d.exact_delta == Some(0)
            && d.src_inst != d.dst_inst
            && exported_off.blocks[0].insts.iter().any(|i| i.inst_id == d.src_inst && i.mem_bank == Some(2) && i.mem_is_write)),
        "default config must not emit indexed-store pair edges (aliasing law)"
    );

    // ...pairing is exercised only with the opt-in flag (Tier 2b-B CCTT-conds path).
    let cfg = bmc_edsl::sched_export::ExportConfig {
        pair_indexed_stores: true,
        ..bmc_edsl::sched_export::ExportConfig::default()
    };
    let exported = bmc_edsl::sched_export::export_kernel_bundle(
        &kernel, &isa, &bridge, &validated, &cfg, &BTreeMap::new(),
    )
    .expect("b2 pair kernel must export (pairing cfg)");
    let blk = &exported.blocks[0];

    let stores: Vec<u32> = blk
        .insts
        .iter()
        .filter(|i| i.mem_bank == Some(2) && i.mem_is_write)
        .map(|i| i.inst_id)
        .collect();
    assert_eq!(stores.len(), 4, "four Bank-2 stores expected");

    let exact: Vec<(u32, u32)> = blk
        .deps
        .iter()
        .filter(|d| d.exact_delta == Some(0))
        .map(|d| (d.src_inst, d.dst_inst))
        .collect();
    assert_eq!(
        exact,
        vec![(stores[0], stores[1]), (stores[2], stores[3])],
        "store pairs must get exact_delta == 0 co-scheduling edges"
    );

    // The serial hreg/bank chain edges between pair members must be gone (only
    // the exact edge connects the pair members).
    for (a, b) in [(stores[0], stores[1]), (stores[2], stores[3])] {
        assert!(
            !blk.deps.iter().any(|d| d.src_inst == a && d.dst_inst == b && d.exact_delta.is_none()),
            "pair members ({a} -> {b}) must not carry a serial chain edge"
        );
    }
    // The pair TAILS (stores[1], stores[3]) still chain forward to the next store.
    assert!(
        blk.deps
            .iter()
            .any(|d| d.src_inst == stores[1] && d.dst_inst == stores[2] && d.exact_delta.is_none()),
        "pair tail must keep the serial chain edge to the next pair"
    );
}

#[test]
fn mac_legalize_natural_vs_strict_mode() {
    use bmc_edsl::edsl::{build_kernel, KernelBuilder};
    use bmc_edsl::sched_export::{export_kernel_bundle, ExportConfig, ExportError};
    use std::collections::BTreeMap;

    // Natural math `(a - a * c + b * c).round()` fuses into `Op::Mac { w, -p1, +p2 }`,
    // which has no single hardware MAC encoding.
    let kernel = build_kernel("mac_legalize_test", |k: &mut KernelBuilder| {
        let a = k.slot(0x2149).get();
        let b = k.slot(0x214b).get();
        let c = k.slot(0xc186).get();
        let y = (a - a * c + b * c).round();
        k.slot(0x2139).set(y);
    });

    let (_, isa, bridge, validated) = load_isa_and_bridge();

    // Default (`legalize_unmatched_mac = true`): auto-splits into two legal ops.
    let cfg_nat = ExportConfig::default();
    assert!(cfg_nat.legalize_unmatched_mac);
    let exported = export_kernel_bundle(&kernel, &isa, &bridge, &validated, &cfg_nat, &BTreeMap::new())
        .expect("natural math should legalize cleanly");
    assert_eq!(exported.blocks.len(), 1);
    assert!(exported.blocks[0].insts.len() >= 5);

    // Strict stock-matching mode (`legalize_unmatched_mac = false`): fails with NoLegalCandidates.
    let cfg_strict = ExportConfig {
        legalize_unmatched_mac: false,
        ..ExportConfig::default()
    };
    let err = export_kernel_bundle(&kernel, &isa, &bridge, &validated, &cfg_strict, &BTreeMap::new())
        .expect_err("strict mode must reject unmatched fused Mac");
    assert!(matches!(err, ExportError::NoLegalCandidates { .. }), "got {err:?}");
}

#[test]
fn idm_lane_split_decouples_direct_bank2_from_indexed_stores() {
    // Phase 1 (inline delay clear): the IDM window (indexed `[h4]`, raw 0..4095,
    // probe `tools/probe_clear_piggyback.py`) is disjoint from Bank-2 DIRECT RAM
    // (raw 0x2000..0x27FF), so with `idm_lane_split` the direct<->indexed dep
    // edges must vanish while the indexed serial chain (1 word/bundle law) stays.
    let kernel = build_kernel("idm_lane", |k| {
        // Bank-2 DIRECT flat addresses (`raw >> 13 == 2`): disjoint from the
        // indexed IDM window (raw 0..4095), same bank tracker.
        let v = k.slot(0x4119).get(); // direct Bank-2 read BEFORE the stores
        k.slot(0x411a).set(v); // direct Bank-2 write BEFORE the stores
        k.set_hreg(HReg::H4, DspWord::ZERO.add_index_16384(1));
        k.store_indexed_post_inc(MemBank::Bank2, HReg::H4, 0, v);
        k.store_indexed_post_inc(MemBank::Bank2, HReg::H4, 0, v);
        let w = k.slot(0x411b).get(); // direct Bank-2 read AFTER the stores
        k.slot(0x411c).set(w + v); // direct Bank-2 write AFTER the stores
    });
    let (_, isa, bridge, validated) = load_isa_and_bridge();

    let export = |split: bool| {
        let cfg = bmc_edsl::sched_export::ExportConfig {
            idm_lane_split: split,
            ..bmc_edsl::sched_export::ExportConfig::default()
        };
        bmc_edsl::sched_export::export_kernel_bundle(
            &kernel, &isa, &bridge, &validated, &cfg, &BTreeMap::new(),
        )
        .expect("idm lane kernel must export")
    };

    let exported = export(true);
    let blk = &exported.blocks[0];
    let b2idx: Vec<u32> = blk
        .insts
        .iter()
        .filter(|i| {
            i.mem_bank == Some(2)
                && i.mem_is_write
                && i.candidates.iter().any(|c| c.mnemonic == "stb2_8c")
        })
        .map(|i| i.inst_id)
        .collect();
    assert_eq!(b2idx.len(), 2, "two indexed Bank-2 stores expected");
    let (idx1, idx2) = (b2idx[0], b2idx[1]);
    // Direct Bank-2 ld/st lower to slot-form `ld`/`st` only (`ldf`/`stf` are
    // 10-bit h4..h7-indexed transfers, Law 27, not direct aliases).
    let direct: Vec<u32> = blk
        .insts
        .iter()
        .filter(|i| {
            i.mem_bank == Some(2)
                && !i.candidates.is_empty()
                && i.candidates
                    .iter()
                    .all(|c| matches!(c.mnemonic.as_str(), "ld" | "st"))
        })
        .map(|i| i.inst_id)
        .collect();
    assert_eq!(direct.len(), 4, "4 direct Bank-2 ld/st ops expected");

    let cross: Vec<(u32, u32)> = blk
        .deps
        .iter()
        .filter(|d| {
            (d.src_inst == idx1 || d.src_inst == idx2 || d.dst_inst == idx1 || d.dst_inst == idx2)
                && (direct.contains(&d.src_inst) || direct.contains(&d.dst_inst))
        })
        .map(|d| (d.src_inst, d.dst_inst))
        .collect();
    assert!(cross.is_empty(), "idm_lane_split must drop direct<->indexed edges, got {cross:?}");

    assert!(
        blk.deps.iter().any(|d| d.src_inst == idx1 && d.dst_inst == idx2 && d.min_delta >= 1),
        "indexed store serial chain (1 write/bundle) must survive the split"
    );

    // Control: with the split OFF the conservative cross-lane edges exist.
    let off = export(false);
    let blk_off = &off.blocks[0];
    assert!(
        blk_off.deps.iter().any(|d| (d.src_inst == idx1 || d.src_inst == idx2)
            && direct.contains(&d.dst_inst)),
        "default config must keep indexed-store -> later direct-access edges"
    );
    assert!(
        blk_off.deps.iter().any(|d| direct.contains(&d.src_inst)
            && (d.dst_inst == idx1 || d.dst_inst == idx2)),
        "default config must keep earlier direct-access -> indexed-store edges"
    );
}

// ---------------------------------------------------------------------------
// Law 24 (DSP5 `tools/probe_mac_y_law.py` 2026-12-23, CORRECTED by the Y[3]
// probe 2026-12-27, live DSP5 chan 4): the register-form dual-field Macs gate
// the PRODUCT on Y-nibble bit 3. `mac_p1p2c0`/`mac_p1p2wp2c0` (selector
// Y < 8; the free Y nibble is written 0) are the product-LESS 3-term adders
// `rD <- X + W + Z` / `-X + W + Z` — sentinels X=2, W=8, Z=16: 0x7c42 -> 26.0,
// 0x7e42 -> 22.0. The 2026-12-23 probe's "REGISTER Y" words (0x7c42/0x7e42,
// assembled from `mac_p1p2c0y rD, rX, rY, ...` with a register: the codec
// writes modeY = 0 and the raw Y nibble) carried bit 3 CLEAR, so that
// observation measured THIS law, not a register-Y y-family law.
// `mac_p1p2c0r`/`mac_p1p2wp2c0r` (selector Y >= 8, nibble = 8 + reg) compute
// `rD <- rX*r(Y&7) + W + Z` / `-rX*r(Y&7) + W + Z`: 0x7c4a -> 32.0,
// 0x7e4a -> 16.0; the C field is INERT in both modes (C=r0=1.0 == C=r0=3.0),
// and two Y[3]=1 ops co-issue cleanly in the stock 0x478 MMTTTNNRR shape
// (r7=32.0, r6=16.0, no bundle kill; sum(mul_units)=2 = P6 cap).
// Stock's 196 seg-42 sites are ALL Y = 8 + reg (196/196, nibbles {9, 11, 15}):
// stock's damping/dry-blend folds are 1-unit WITH-product Macs, the encoding
// the `fuse3` producer needs. The immediate-Y variants (`mac_p1p2c0y`/
// `mac_p1p2wp2c0y`, modeY >= 1) compute the product with an immediate Y
// (25 / 23) and stay immediate-bound at the binding level (ticket T3).
// ---------------------------------------------------------------------------

#[test]
fn law24_mac_p1p2c0_family_y3_product_gate() {
    // Sim-level: the ops the bridge maps the register-form words to are the
    // 3-term adders; with the probe sentinels the products (X*Y = 8) must
    // never appear.
    let mut pk = ProbeKernel::new("law24_mac_p1p2c0_adders");
    let x = pk.ld(0x0300); // 2.0
    let wv = pk.ld(0x0301); // 8.0
    let zv = pk.ld(0x0302); // 16.0
    let c0 = pk.push(Op::Mac {
        p1: Some(MacTerm::Single(Operand::Val(x))),
        neg_p1: false,
        w: Some(Operand::Val(wv)),
        p2: Some(MacTerm::Single(Operand::Val(zv))),
        half: false,
        w_mul_c: false,
    });
    let wp2 = pk.push(Op::Mac {
        p1: Some(MacTerm::Single(Operand::Val(x))),
        neg_p1: true,
        w: Some(Operand::Val(wv)),
        p2: Some(MacTerm::Single(Operand::Val(zv))),
        half: false,
        w_mul_c: false,
    });
    let add3 = pk.push(Op::Add3(Operand::Val(x), Operand::Val(wv), Operand::Val(zv)));
    pk.st(0x0010, c0[0]);
    pk.st(0x0011, wp2[0]);
    pk.st(0x0012, add3[0]);
    let k = pk.finish();

    let interp = Interpreter::new(McHooks);
    let mut state = MachineState::new(0x0800, 0);
    for (off, v) in [(0x0300, 2.0), (0x0301, 8.0), (0x0302, 16.0)] {
        state.write_mem(
            MemAddr {
                bank: MemBank::Bank1,
                offset: off,
            },
            w(v),
        );
    }
    interp.step(&k, &mut state).expect("law-24 adder kernel must run");

    assert_eq!(
        bank1(&state, 0x0010),
        w(26.0),
        "mac_p1p2c0 register form: rD = X + W + Z = 26 (probe law)"
    );
    assert_eq!(
        bank1(&state, 0x0011),
        w(22.0),
        "mac_p1p2wp2c0 register form: rD = -X + W + Z = 22 (probe law)"
    );
    assert_eq!(
        bank1(&state, 0x0012),
        w(26.0),
        "the add3 op the mac_p1p2c0 rule maps to is the plain 3-term sum"
    );

    // Bridge wiring: the register-form rules carry NO Y input (Y[3] CLEAR,
    // product gate closed, single p1 shape); the imm-Y rules bind the product
    // and stay immediate-bound (law-24 interlock, ticket T3).
    let (_, isa, bridge, _) = load_isa_and_bridge();
    let rule = |m: &str| {
        bridge
            .rules
            .iter()
            .find(|r| r.mnemonic == m)
            .unwrap_or_else(|| panic!("bridge rule {m} missing"))
    };
    let inputs = |m: &str| -> Vec<String> {
        let BridgeAction::Map(m2) = &rule(m).action else {
            panic!("{m} must be a map rule");
        };
        m2.inputs
            .iter()
            .map(|i| match i {
                bmc_edsl::bridge::InputBind::Field { name } => name.clone(),
                other => format!("{other:?}"),
            })
            .collect()
    };
    let c0 = rule("mac_p1p2c0");
    assert_eq!(c0.policy, LoweringPolicy::Both);
    let BridgeAction::Map(c0m) = &c0.action else {
        panic!("mac_p1p2c0 must be a map rule");
    };
    assert_eq!(c0m.op, OpKind::Add3, "register form maps to the adder op");
    assert!(!inputs("mac_p1p2c0").contains(&"Y".into()));
    let wp2 = rule("mac_p1p2wp2c0");
    assert_eq!(wp2.policy, LoweringPolicy::Both);
    let BridgeAction::Map(wp2m) = &wp2.action else {
        panic!("mac_p1p2wp2c0 must be a map rule");
    };
    assert_eq!(wp2m.attrs.p1_shape, Some(TermShape::Single));
    assert!(wp2m.attrs.neg_p1);
    assert!(!inputs("mac_p1p2wp2c0").contains(&"Y".into()));
    for m in ["mac_p1p2c0y", "mac_p1p2wp2c0y"] {
        let r = rule(m);
        assert_eq!(
            r.policy,
            LoweringPolicy::Both,
            "{m}: imm-Y product form PROMOTED under ticket T3 (2026-12-24)"
        );
        let BridgeAction::Map(mm) = &r.action else {
            panic!("{m} must be a map rule");
        };
        assert_eq!(mm.attrs.p1_shape, Some(TermShape::Product));
        assert!(inputs(m).contains(&"Y".into()));
        // The fuse3 veto stands at the BINDING level: the scheduler refuses
        // register operands on immediate-Y selector variants
        // (`er.var.when.mode.ge` guard in sched_export), so the product form
        // can only ever be emitted with a real immediate Y, the measured law.
    }
    // Y[3] PRODUCT variants (measured 2026-12-27, live DSP5 chan 4): the
    // register-Y product rules are registered, policy Both, and bind the Y
    // factor. Their isa.json selector is modeY = 0 (NOT modeY >= 1), so the
    // binding-level veto above does not fire: register Y binds, and the
    // assembler writes the Y nibble = 8 + reg via the field's `add: 8`
    // (stock's 196/196 convention; round-trip-pinned in asm/tests/test_asm.py).
    for (m, neg) in [("mac_p1p2c0r", false), ("mac_p1p2wp2c0r", true)] {
        let r = rule(m);
        assert_eq!(
            r.policy,
            LoweringPolicy::Both,
            "{m}: Y[3]=1 register-product form PROMOTED on the 2026-12-27 silicon probe"
        );
        let BridgeAction::Map(mm) = &r.action else {
            panic!("{m} must be a map rule");
        };
        assert_eq!(mm.op, OpKind::Mac);
        assert_eq!(mm.attrs.p1_shape, Some(TermShape::Product));
        assert_eq!(mm.attrs.neg_p1, neg);
        assert!(mm.attrs.has_w);
        assert_eq!(mm.attrs.p2_shape, Some(TermShape::Single));
        assert!(inputs(m).contains(&"Y".into()), "{m} binds the register Y factor");
    }
    let mac_fam = isa
        .instructions
        .iter()
        .find(|f| f.name == "mac")
        .expect("isa.json has a mac family");
    let vwhen = |m: &str| {
        mac_fam
            .variants
            .iter()
            .find(|v| v.mnemonic == m)
            .unwrap_or_else(|| panic!("isa.json variant {m} missing"))
            .when
            .clone()
    };
    for m in ["mac_p1p2c0", "mac_p1p2wp2c0"] {
        assert_eq!(
            vwhen(m).get("Y"),
            Some(&serde_json::json!({"lt": 8})),
            "{m}: product-less adder selector restricted to Y[3] CLEAR"
        );
    }
    for m in ["mac_p1p2c0r", "mac_p1p2wp2c0r"] {
        let w = vwhen(m);
        assert_eq!(
            w.get("modeY"),
            Some(&serde_json::json!(0)),
            "{m}: register-form modeY (the product gate is Y[3], not the immediate mode)"
        );
        assert_eq!(
            w.get("Y"),
            Some(&serde_json::json!({"ge": 8})),
            "{m}: Y nibble = 8 + reg (bit 3 SET) selector"
        );
    }
    // T3 partial-block pin: the `c1` coefficient law-shape was REFUTED on
    // silicon (ISA-GAPS 2026-12-13 G-FIT: `mac_p1p2c1` 0/48 law candidate);
    // the rare `mac_p1p2c1r` sibling (corpus x1) stays lift_only BLOCKED on
    // new law evidence, per the emission-parity scope it is NOT closed.
    let c1r = rule("mac_p1p2c1r");
    assert_eq!(
        c1r.policy,
        LoweringPolicy::LiftOnly,
        "mac_p1p2c1r stays interlocked: law-shape refuted, probe owed"
    );
}

// ---------------------------------------------------------------------------
// Law 27 (T1 site-domain, 2026-12-24): stock's field-form transfers
// (`ldf`/`stf`, mode 0xff) exist ONLY in the field-cell address domain
// (address high bytes {0x20, 0x28..0x2a, 0x30, 0xa4..0xaa, 0xac, 0xcc};
// 600-seg corpus scan); the data ranges (0x21..0x27, ...) are slot-form
// `ld/st @n` in every stock segment. Silicon probes T1b/T1c prove the
// alias VALUE-identical at data cells (slots 0..2), so this is stock's
// usage partition; k42 cert proves data-site field-form packing breaks
// stock's gate/timing shape (edsl writes land in stock-gated cells).
// Law 27 (DSP4 silicon-verified 2026-12-28): `ldf`/`stf` (mode 0xff) are
// 10-bit `h4..h7`-indexed transfers with optional bit-12 post-increment:
//   ref_addr = (bank << 13) | (post_inc << 12) | ((hreg - 4) << 10) | offset10
// Direct `LoadDirect`/`StoreDirect` MUST NEVER offer `ldf`/`stf`; indexed ops
// outside compact 4-bit encodings offer `ldf`/`stf` with exact `ref_addr`.
// ---------------------------------------------------------------------------

#[test]
fn law27_field_form_site_domain() {
    let mut pk = ProbeKernel::new("law27_indexed_mode_ff");
    let a = pk.ld(0x0300); // bank1 direct load
    // Direct store to 0x2066 must NOT offer stf (it is direct, not h4-indexed).
    pk.push(Op::StoreDirect {
        addr: MemRef::Fixed(MemAddr { bank: MemBank::Bank1, offset: 0x066 }),
        val: Operand::Val(a),
    });
    // Indexed Bank1 + H4 + 0x066 (no post_inc) -> stf [2066]
    pk.push(Op::StoreIndexed {
        bank: MemBank::Bank1,
        hreg: HReg::H4,
        offset: 0x066,
        val: Operand::Val(a),
        post_inc: false,
    });
    // Indexed Bank1 + H4 + 0x076 (post_inc) -> stf [3076]
    pk.push(Op::StoreIndexed {
        bank: MemBank::Bank1,
        hreg: HReg::H4,
        offset: 0x076,
        val: Operand::Val(a),
        post_inc: true,
    });
    // Indexed Bank5 + H7 + 0x010 (no post_inc) -> ldf [ac10]
    let v_ac10 = pk.push(Op::LoadIndexed {
        bank: MemBank::Bank5,
        hreg: HReg::H7,
        offset: 0x010,
        post_inc: false,
    })[0];
    // Indexed Bank5 + H5 + 0x18e (10-bit offset > 255) -> ldf [a58e]
    let v_a58e = pk.push(Op::LoadIndexed {
        bank: MemBank::Bank5,
        hreg: HReg::H5,
        offset: 0x18e,
        post_inc: false,
    })[0];
    // Indexed Bank5 + H7 + 0x001 (offset < 16) -> compact ldb5_h7 prunes ldf
    let v_compact = pk.push(Op::LoadIndexed {
        bank: MemBank::Bank5,
        hreg: HReg::H7,
        offset: 0x001,
        post_inc: false,
    })[0];
    let sum = pk.push(Op::Add3(Operand::Val(v_ac10), Operand::Val(v_a58e), Operand::Val(v_compact)))[0];
    pk.push(Op::StoreDirect {
        addr: MemRef::Fixed(MemAddr { bank: MemBank::Bank1, offset: 0x163 }),
        val: Operand::Val(sum),
    });
    let k = pk.finish();

    let (_isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export law27 kernel");

    let mut saw_direct_2066 = false;
    let mut saw_stf_2066 = false;
    let mut saw_stf_3076 = false;
    let mut saw_ldf_ac10 = false;
    let mut saw_ldf_a58e = false;
    let mut saw_compact_b5h7 = false;
    for blk in &exported.blocks {
        for inst in &blk.insts {
            let mn: Vec<&str> = inst.candidates.iter().map(|c| c.mnemonic.as_str()).collect();
            let meta = exported.inst_meta.get(&inst.inst_id).expect("inst meta");
            if mn.contains(&"st") && meta.ref_addr == Some(0x2066) {
                saw_direct_2066 = true;
                assert!(!mn.contains(&"stf"), "StoreDirect 0x2066 must NOT offer stf: {mn:?}");
            }
            if mn.contains(&"stf") {
                assert!(!mn.contains(&"st"), "StoreIndexed must NOT offer direct st: {mn:?}");
                match meta.ref_addr {
                    Some(0x2066) => saw_stf_2066 = true,
                    Some(0x3076) => saw_stf_3076 = true,
                    other => panic!("unexpected stf ref_addr: {other:?}"),
                }
            }
            if mn.contains(&"ldf") {
                assert!(!mn.contains(&"ld"), "LoadIndexed must NOT offer direct ld: {mn:?}");
                match meta.ref_addr {
                    Some(0xac10) => saw_ldf_ac10 = true,
                    Some(0xa58e) => saw_ldf_a58e = true,
                    other => panic!("unexpected ldf ref_addr: {other:?}"),
                }
            }
            if mn.iter().any(|m| m.starts_with("ldb5") && *m != "ldb5d") && meta.numbers.get("Y") == Some(&1) {
                saw_compact_b5h7 = true;
                assert!(!mn.contains(&"ldf"), "compact ldb5_h7 must prune dominated ldf: {mn:?}");
            }
        }
    }
    assert!(
        saw_direct_2066 && saw_stf_2066 && saw_stf_3076 && saw_ldf_ac10 && saw_ldf_a58e && saw_compact_b5h7,
        "missing expected sites: direct={saw_direct_2066} stf2066={saw_stf_2066} stf3076={saw_stf_3076} ldf_ac10={saw_ldf_ac10} ldf_a58e={saw_ldf_a58e} compact={saw_compact_b5h7}"
    );

    // Both `ldf` and `stf` stay promoted (`policy = "both"`).
    for mn in ["ldf", "stf"] {
        let r = bridge.rules.iter().find(|r| r.mnemonic == mn).expect(mn);
        assert_eq!(
            r.policy,
            bmc_edsl::bridge::LoweringPolicy::Both,
            "{mn} must stay promoted (emission parity, T1)"
        );
    }
}


// Law 24 binding-level pin (2026-12-24): the y-family product forms
// (`mac_p1p2c0y`/`mac_p1p2wp2c0y`, `modeY >= 1`) must NEVER receive a
// register Y: register Y executes the product-less 3-term adder (DSP5
// probe). The scheduler export must offer these candidates only when the
// product's Y operand is a real immediate.

#[test]
fn law24_yform_refuses_register_y_at_binding_level() {
    // Product with REGISTER Y.
    let mut pk = ProbeKernel::new("law24_regY");
    let a = pk.ld(0x0300);
    let b = pk.ld(0x0310);
    // `X*Y + W` shape so the product form `mac_p1` (register Y) is legal.
    let c = pk.ld(0x0320);
    pk.push(Op::Mac {
        p1: Some(MacTerm::Product(Operand::Val(a), Operand::Val(b))),
        neg_p1: false,
        w: Some(Operand::Val(c)),
        p2: None,
        half: false,
        w_mul_c: false,
    });
    let k = pk.finish();
    let (_isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k, &isa, &bridge, &validated, &ExportConfig::default(), &BTreeMap::new(),
    )
    .expect("export reg-Y mac kernel");
    for blk in &exported.blocks {
        for inst in &blk.insts {
            let mn: Vec<&str> = inst.candidates.iter().map(|c| c.mnemonic.as_str()).collect();
            for m in mn.iter() {
                assert!(
                    !m.ends_with("c0y"),
                    "y-family imm-Y form {m} offered with REGISTER Y (law 24 product-absence trap)"
                );
            }
        }
    }

    // Product with IMMEDIATE Y: the imm-Y form must be offered.
    let mut pk = ProbeKernel::new("law24_immY");
    let a = pk.ld(0x0300);
    // `X*Yimm + W + Z` shape for the `mac_p1p2c0y` rule (inputs
    // [X, Y, W, Z], p2 single, `w_mul_c = false`).
    let c = pk.ld(0x0320);
    pk.push(Op::Mac {
        p1: Some(MacTerm::Product(Operand::Val(a), Operand::Imm(w(0.5), ImmWidth::Imm16))),
        neg_p1: false,
        w: Some(Operand::Val(c)),
        p2: Some(MacTerm::Single(Operand::Val(c))),
        half: false,
        w_mul_c: false,
    });
    let k = pk.finish();
    let exported = export_kernel_bundle(
        &k, &isa, &bridge, &validated, &ExportConfig::default(), &BTreeMap::new(),
    )
    .expect("export imm-Y mac kernel");
    let offered: Vec<&str> = exported.blocks.iter()
        .flat_map(|b| b.insts.iter())
        .flat_map(|i| i.candidates.iter().map(|c| c.mnemonic.as_str()))
        .collect();
    assert!(
        offered.iter().any(|m| m.ends_with("c0y")),
        "imm-Y product form must be offered for immediate Y: {offered:?}"
    );
}

// ---------------------------------------------------------------------------
// Law 30 (T4, 2026-12-24): `stb1_70` = bank1[h4 + Y] <- r(R-8), mode 0x70
// (isa.json P8-S2 2026-12-15 silicon-measured: st->B1[2]=3.625 with h4=0).
// Stock corpus x12/4 segs (seg24/27: `stidx_h4 r1, 0 | stb1_70 r1, 0`).
// Promotion pins: sim executes the indexed-store law, export offers the
// candidate at legal sites, bridge policy stays `both`.
// ---------------------------------------------------------------------------

#[test]
fn law30_stb1_70_bank1_h4_emission() {
    // Semantic law (P8-S2 + Law 38 DSP5 2026-12-29): mode 0x70 is Bank-1 h4-indexed
    // WITH post-increment (`h4 += 1`): h4 = 0, Y = 2 -> B1[2] <- 3.625, h4 <- 1.
    let k = build_kernel("law30_stb1_70", |kb| {
        kb.set_hreg(HReg::H4, DspWord::ZERO.add_index_16384(0));
        kb.store_indexed_post_inc(MemBank::Bank1, HReg::H4, 2, w(3.625));
    });
    let mut state = MachineState::new(0x0800, 0x0010);
    Interpreter::new(McHooks).step(&k, &mut state).expect("law30 kernel must run");
    assert_eq!(
        state.read_mem(MemAddr { bank: MemBank::Bank1, offset: 2 }),
        w(3.625),
        "stb1_70 law: bank1[h4 + Y] <- r (P8-S2: h4=0, Y=2 -> B1[2])"
    );
    assert_eq!(
        state.hregs[HReg::H4.index()].to_index_16384(),
        1,
        "stb1_70 law (Law 38): mode 0x70 post-increments h4 += 1"
    );

    // Bridge policy + export offer.
    let (_isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let r = bridge.rules.iter().find(|r| r.mnemonic == "stb1_70").expect("stb1_70 rule");
    assert_eq!(r.policy, bmc_edsl::bridge::LoweringPolicy::Both, "stb1_70 must stay promoted (T4)");

    let exported = export_kernel_bundle(
        &k, &isa, &bridge, &validated, &ExportConfig::default(), &BTreeMap::new(),
    )
    .expect("export law30 kernel");
    let offered: Vec<&str> = exported.blocks.iter()
        .flat_map(|b| b.insts.iter())
        .flat_map(|i| i.candidates.iter().map(|c| c.mnemonic.as_str()))
        .collect();
    assert!(
        offered.contains(&"stb1_70"),
        "bank1[h4 + Y<16] post-inc store must offer the stb1_70 form: {offered:?}"
    );
}

// ---------------------------------------------------------------------------
// Law 30 producer pin (T2, 2026-12-24; UPDATED 2026-12-25): the f6 stack
// has NO base register (P1a/P1h invariance to r7 and h4..h7), so the
// shadow-bank spill producer may only fire at EXT-call spill sites
// (CallTarget::Abs: bypass-gated, the window register survives) and must
// NOT pin a `mov r7, #16` base to r7. Sim executes SAVE/POP as identity;
// the producer must emit the f6 pair forms (not the slot-form st/ld) at
// legal sites.
// ---------------------------------------------------------------------------

#[test]
fn law30_shadow_spill_producer_gate() {
    let ext = SubRef::extern_at(0x5800);
    let k = build_kernel("law30_shadow_producer", |kb| {
        kb.set_hreg(HReg::H4, DspWord::ZERO.add_index_16384(0));
        let a = kb.load_indexed(MemBank::Bank1, HReg::H4, 1); // register value
        kb.call(&ext);
        kb.store_indexed(MemBank::Bank1, HReg::H4, 0, a);
    });

    // Export shape: f6 SAVE/POP pair offered + r7 base pin present.
    // (Sim semantics of SAVE/POP pairs are pinned by `law25*`/`law15*` tests
    // and the e2e spill suite; an EXT call target is not executable in sim.)
    let (_isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k, &isa, &bridge, &validated, &ExportConfig::default(), &BTreeMap::new(),
    )
    .expect("export law30 producer kernel");

    let mut f6_offers = 0;
    let mut base_pin: Option<u32> = None;
    for blk in &exported.blocks {
        for (v, r) in &blk.pinned_regs {
            if *r == 7 {
                base_pin = Some(*v);
            }
        }
        for inst in &blk.insts {
            for cand in &inst.candidates {
                if cand.mnemonic == "f6" {
                    f6_offers += 1;
                }
            }
        }
    }
    assert!(
        f6_offers >= 2,
        "ext-call spill site must offer the shadow f6 SAVE+POP pair: {f6_offers} offers"
    );
    assert!(
        base_pin.is_none(),
        "producer must NOT pin a `mov r7, #16` base to r7: the f6 stack has \
         no base register (P1a/P1h, law 30); SAVE/POP carry base = None"
    );
}

// ---------------------------------------------------------------------------
// Phase-4 density lever pin (2026-12-24): the builder folds `Mul(D,X)` +
// single-use `Add(t,Y)` into ONE `ymacd` word (corrected law 14:
// rD <- Y + D*X, live-verified 3/3, bridge `both`). Stock spells the
// resonator self-multiply-accumulate as `ymacd` (x324 seg42 sec0); our
// spelled-out mul+add shape is the measured +410 B-unit / +89 bundle
// deficit. The producer MUST offer ymacd at such sites.
// ---------------------------------------------------------------------------

#[test]
fn fuse_ymacd_producer_offers_ymacd() {
    // Statement form (not the edsl expression layer, which already fuses
    // into `mad`): the builder pass must fold adjacent Mul + single-use Add
    // into `ymacd` when the RMW operand `d` is dead after the add.
    let mut pk = ProbeKernel::new("fuse_ymacd_pin");
    let d = pk.ld(0x0300); // accumulator (dead after ymacd)
    let x = pk.ld(0x0301); // coefficient
    let y = pk.ld(0x0302); // addend
    let t = pk.push(Op::Mul(Operand::Val(d), Operand::Val(x)))[0];
    let n = pk.push(Op::Add(Operand::Val(t), Operand::Val(y)))[0];
    pk.st(0x0010, n);
    pk.st(0x0012, x); // x may remain live after ymacd; d must be dead
    let k = pk.finish();

    let (_isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let cfg = ExportConfig::default();
    let exported = export_kernel_bundle(
        &k, &isa, &bridge, &validated, &cfg, &BTreeMap::new(),
    )
    .expect("export fuse_ymacd kernel");

    let mut ymacd_offers = 0;
    let mut mul_offers = 0;
    for blk in &exported.blocks {
        for inst in &blk.insts {
            for cand in &inst.candidates {
                if cand.mnemonic == "ymacd" {
                    ymacd_offers += 1;
                }
                if cand.mnemonic == "mul" {
                    mul_offers += 1;
                }
            }
        }
    }
    assert_eq!(
        ymacd_offers, 1,
        "Mul(D,X) + single-use Add(t,Y) with dead D must fuse to ONE ymacd offer"
    );
    assert_eq!(mul_offers, 0, "the standalone mul must be consumed by the fusion");
}

#[test]
fn fuse_ymacd_gate_requires_colive() {
    // RMW legality pin: if BOTH mul operands remain live after the add,
    // `ymacd` cannot overwrite either register without clobbering a live value,
    // so the gate MUST refuse fusion (0 ymacd offers).
    let mut pk = ProbeKernel::new("fuse_ymacd_gate");
    let d = pk.ld(0x0300);
    let x = pk.ld(0x0301);
    let y = pk.ld(0x0302);
    let t = pk.push(Op::Mul(Operand::Val(d), Operand::Val(x)))[0];
    let n = pk.push(Op::Add(Operand::Val(t), Operand::Val(y)))[0];
    pk.st(0x0010, n);
    pk.st(0x0011, d);
    pk.st(0x0012, x);
    let k = pk.finish();

    let (_isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let cfg = ExportConfig::default();
    let exported = export_kernel_bundle(
        &k, &isa, &bridge, &validated, &cfg, &BTreeMap::new(),
    )
    .expect("export fuse_ymacd gate kernel");

    let mut ymacd_offers = 0;
    for blk in &exported.blocks {
        for inst in &blk.insts {
            for cand in &inst.candidates {
                if cand.mnemonic == "ymacd" {
                    ymacd_offers += 1;
                }
            }
        }
    }
    assert_eq!(
        ymacd_offers, 0,
        "mul whose operands are both live after the add must NOT fuse to RMW ymacd"
    );
}

// ---------------------------------------------------------------------------
// Shadow-spill producer law (T2, 2026-12-24; header UPDATED 2026-12-25): a
// Stage-B spill on register pressure must be spelled as an f6 PUSH+POP pair
// (B-unit words, register free in the window, no scratch slot) when the
// window law gates hold: per-register LIFO stack, NO base register
// (P1a/P1h); POP (Y=1) after PUSH and stack-balanced per register.
// The producer's gate pair-disjoins windows at export; this pin checks the
// emitted asm honors the per-register SAVE-before-POP ordering law.
// ---------------------------------------------------------------------------
#[test]
fn law31_shadow_spill_producer() {
    // 10 products (mul is neither sinkable nor rematerializable) live
    // simultaneously -> peak 10 > max_live_regs (8): Stage B spills. All
    // windows are disjoint by construction (def..final-use), so the
    // producer must take the shadow path, not RAM spill.
    let mut pk = ProbeKernel::new("law31_shadow_spill");
    let vs: Vec<ValueId> = (0..10)
        .map(|i| {
            let x = pk.ld(0x0300 + 2 * i);
            let y = pk.ld(0x0300 + 2 * i + 1);
            pk.push(Op::Mul(Operand::Val(x), Operand::Val(y)))[0]
        })
        .collect();
    for (i, v) in vs.iter().enumerate() {
        pk.st(0x0400 + i as u16, *v);
    }
    let k = pk.finish();

    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let cfg = ExportConfig {
        shadow_spill: true,
        ..ExportConfig::default()
    };
    let exported =
        export_kernel_bundle(&k, &isa, &bridge, &validated, &cfg, &BTreeMap::new())
            .expect("export pressure kernel");

    // The spill report must record shadow events (not RAM scratch spills).
    let shadow_ev = exported
        .spill_reports
        .iter()
        .flat_map(|r| r.events.iter())
        .filter(|e| matches!(e.kind, bmc_edsl::sched_export::SpillKind::ShadowSpilled))
        .count();
    assert!(shadow_ev >= 1, "pressure spill must take the shadow path");

    let emitted = run_py_pipeline("law31_shadow_spill", &exported, &isa_path, "auto");
    let asm_src = emitted["asm"].as_str().unwrap();

    // Emitted asm law: per register, every POP (f6 rX, r1) must be preceded
    // by an outstanding SAVE (f6 rX, r0) (per-register LIFO stack, no base
    // register; POP of an exhausted stack writes nothing = value lost).
    let mut pending: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut saves = 0usize;
    let mut pops = 0usize;
    for (li, line) in asm_src.lines().enumerate() {
        for tok in line.split(" | ") {
            let t = tok.trim();
            if let Some(rest) = t.strip_prefix("f6 ") {
                let mut regs = rest.split(',').map(|s| s.trim().to_string());
                let d = regs.next().unwrap();
                let y = regs.next().unwrap();
                match y.as_str() {
                    "r0" => {
                        *pending.entry(d).or_insert(0) += 1;
                        saves += 1;
                    }
                    "r1" => {
                        pops += 1;
                        let p = pending.entry(d.clone()).or_insert(0);
                        assert!(
                            *p > 0,
                            "bundle {li}: POP of {d} with no outstanding SAVE (empty slot):\n{asm_src}"
                        );
                        *p -= 1;
                    }
                    other => {
                        panic!("producer must never emit f6 Y selector {other} (window law): \n{asm_src}");
                    }
                }
            }
        }
    }
    assert!(saves >= 1 && pops == saves, "balanced SAVE/POP pair: saves={saves} pops={pops}\n{asm_src}");
    for (d, n) in pending {
        assert_eq!(n, 0, "SAVE of {d} never POPped (register-slot leak):\n{asm_src}");
    }
}

// ---------------------------------------------------------------------------
// Parallel `select` / multi-`FlagGroup` (`G1..G5`) allocation & scheduling law:
// - `Sig::gt`/`lt`/`ge`/`le`/`eq`/`ne` allocate `FlagGroup`s round-robin across
//   `G1..G5` while respecting any groups reserved via `cmp_in`.
// - Multiple comparisons live simultaneously never clobber each other's flag
//   group, so parallel `select`s evaluate independently in the interpreter.
// - The scheduler enforces `n_setflags <= 1` per bundle across all 5 groups.
// ---------------------------------------------------------------------------
#[test]
fn law_parallel_select_multi_flag_group_round_robin() {
    struct FlagHooks;
    impl HardwareHooks for FlagHooks {
        fn eval_cond(&self, cc: bmc_edsl::ir::CondCode, flags: &[FlagLatch; 5]) -> bool {
            let g = (cc.0 / 4) as usize;
            if g == 0 || g > 5 {
                return false;
            }
            let f = &flags[g - 1];
            match cc.0 % 4 {
                0 => !f.is_zero,
                1 => !f.is_neg,
                2 => true,
                _ => f.is_neg || f.is_zero,
            }
        }
        fn eval_bitwise(&self, _: bmc_edsl::ir::BitOp, _: DspWord, _: DspWord) -> DspWord { DspWord::ZERO }
        fn eval_bic(&self, _: DspWord, y: DspWord) -> DspWord { y }
        fn eval_newton1(&self, _: DspWord, _: DspWord, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
        fn eval_divseed(&self, _: DspWord, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
        fn eval_recipseed(&self, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
        fn eval_sqrtsplit(&self, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
        fn eval_expsplit(&self, _: DspWord) -> [DspWord; 2] { [DspWord::ZERO; 2] }
        fn eval_log2split(&self, _: DspWord) -> [DspWord; 2] { [DspWord::ZERO; 2] }
        fn eval_atanhsplit(&self, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
        fn eval_f5(&self, _: u8, _: u32) -> DspWord { DspWord::ZERO }
        fn eval_tap(&self, _: DspWord, _: bmc_edsl::ir::TapWidth, _: u8, _: &[DspWord], _: u32) -> [DspWord; 3] {
            [DspWord::ZERO; 3]
        }
        fn eval_opaque(&self, _: &str, _: &[u16], _: &[DspWord], n: usize) -> Vec<DspWord> {
            vec![DspWord::ZERO; n]
        }
    }

    // Reserve G2 via `cmp_in`, then emit 4 auto-allocated comparisons before
    // any `select` consumes them so all 5 flag groups are live simultaneously.
    let k = build_kernel("law_parallel_select_g1_g5", |kb| {
        let a = kb.slot(0x2300).get();
        let b = kb.slot(0x2301).get();
        let c = kb.slot(0x2302).get();
        let d = kb.slot(0x2303).get();
        let e = kb.slot(0x2304).get();

        // Explicit reservation of FlagGroup::G2: cc = 4*2 + 1 = 9 (`!N`, a >= b).
        let c_g2 = a.cmp_in(b, FlagGroup::G2, CondCode(9));
        // Auto-allocated round-robin must skip reserved G2 -> G1, G3, G4, G5.
        let c_gt = b.gt(c);
        let c_lt = c.lt(d);
        let c_ge = d.ge(e);
        let c_le = e.le(a);

        // Consume all 5 conditions AFTER all 5 comparisons have latched.
        kb.slot(0x2010).set(select(c_g2, 1.0, -1.0));
        kb.slot(0x2011).set(select(c_gt, 2.0, -2.0));
        kb.slot(0x2012).set(select(c_lt, 3.0, -3.0));
        kb.slot(0x2013).set(select(c_ge, 4.0, -4.0));
        kb.slot(0x2014).set(select(c_le, 5.0, -5.0));
    });

    // 1. IR audit: `SetFlags` must allocate G2 (explicit), then G1, G3, G4, G5.
    let groups: Vec<FlagGroup> = k.blocks[0]
        .insts
        .iter()
        .filter_map(|inst| match inst.op {
            Op::SetFlags { group, .. } => Some(group),
            _ => None,
        })
        .collect();
    assert_eq!(
        groups,
        vec![FlagGroup::G2, FlagGroup::G1, FlagGroup::G3, FlagGroup::G4, FlagGroup::G5],
        "round-robin flag allocation must respect `cmp_in` reservation of G2 and use G1,G3,G4,G5"
    );

    // 2. Interpreter semantics across multiple truth-table vectors: no clobbering.
    let interp = Interpreter::new(FlagHooks);
    let cases: [([f64; 5], [f64; 5]); 3] = [
        // a=0.5, b=0.25, c=0.1, d=0.75, e=0.75
        // a>=b (T), b>c (T), c<d (T), d>=e (T), e<=a (F)
        ([0.5, 0.25, 0.1, 0.75, 0.75], [1.0, 2.0, 3.0, 4.0, -5.0]),
        // a=-0.5, b=0.5, c=0.5, d=0.25, e=0.5
        // a>=b (F), b>c (F), c<d (F), d>=e (F), e<=a (F)
        ([-0.5, 0.5, 0.5, 0.25, 0.5], [-1.0, -2.0, -3.0, -4.0, -5.0]),
        // a=0.25, b=0.25, c=-0.5, d=-0.25, e=-0.5
        // a>=b (T), b>c (T), c<d (T), d>=e (T), e<=a (T)
        ([0.25, 0.25, -0.5, -0.25, -0.5], [1.0, 2.0, 3.0, 4.0, 5.0]),
    ];
    for (ci, (ins, expected)) in cases.iter().enumerate() {
        let mut state = MachineState::new(0x0800, 0);
        for (i, &v) in ins.iter().enumerate() {
            state.write_mem(MemAddr { bank: MemBank::Bank1, offset: 0x0300 + i as u16 }, w(v));
        }
        interp.step(&k, &mut state).expect("parallel select kernel runs");
        for (i, &exp) in expected.iter().enumerate() {
            assert_eq!(
                bank1(&state, 0x0010 + i as u16),
                w(exp),
                "case {ci} output {i} mismatch (flag group clobbered?)"
            );
        }
    }

    // 3. Scheduler + emission: schedules cleanly with `n_setflags <= 1` per bundle.
    let (isa_path, isa, bridge, validated) = load_isa_and_bridge();
    let exported = export_kernel_bundle(
        &k, &isa, &bridge, &validated, &ExportConfig::default(), &BTreeMap::new(),
    )
    .expect("export parallel select kernel");
    let emitted = run_py_pipeline("law_parallel_select_g1_g5", &exported, &isa_path, "auto");
    let asm_src = emitted["asm"].as_str().unwrap();

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sched: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("target/e2e/law_parallel_select_g1_g5.sched.json")).unwrap(),
    )
    .unwrap();
    let mut total_setflags = 0usize;
    for (bi, bundle) in sched["blocks"][0]["bundles"].as_array().unwrap().iter().enumerate() {
        let n_setflags = bundle["ops"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|o| o["mnemonic"].as_str() == Some("setflags"))
            .count();
        assert!(
            n_setflags <= 1,
            "bundle {bi} has {n_setflags} setflags ops (hardware law: n_setflags <= 1):\n{asm_src}"
        );
        total_setflags += n_setflags;
    }
    assert_eq!(total_setflags, 5, "all 5 setflags ops must be scheduled:\n{asm_src}");
}
