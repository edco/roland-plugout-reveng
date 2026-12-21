//! Multi-section DSP `Program` builder with outlined subroutines (`call` / `ret` / `jmp_abs`).
//!
//! Default behavior (original DSP segments):
//! - Subroutines are defined with plain builder closures (`define_sub`, `define_sub1`, `define_sub2`),
//!   automatically emit `ret` (`0x00f8`) + 1-bundle delay slot, and are placed & relocated
//!   automatically by the multi-section linker.
//! - Typed subroutines (`define_sub1`, `define_sub2`) automatically allocate non-overlapping
//!   Bank-1 call-frame slots so callers pass/receive `Sig` values with zero manual address math.
//!
//! Explicit opt-in (strict stock-matching / resident hooks):
//! - `declare_extern_sub(name, 0x5800)` binds a fixed 16-bit absolute `PRG` halfword address.
//! - `define_sub_at(name, SubPlacement::Section(1), ...)` or `SubPlacement::AtHw(0x3d33)` pins
//!   section or exact halfword placement for bit-exact stock layout matching.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::Serialize;

use crate::bridge::BridgeSpec;
use crate::bridge_validate::{IsaDoc, ValidatedIsa};
use crate::edsl::{KernelBuilder, Sig, Sub1, Sub2, SubRef, build_kernel};
use crate::ir::{CallTarget, Kernel, MemAddr, MemRef, Op, VerifyError};
use crate::sched_export::{ExportConfig, ExportError, ExportedKernel, export_kernel_bundle};

/// Default Bank-1 flat base address for compiler-allocated subroutine argument/return frames
/// (`0x2700` = Bank 1 offset `0x0700`, safely above standard scratch/spill range `0x2100..0x26FF`).
pub const DEFAULT_CALL_FRAME_BASE: u16 = 0x2700;

/// Placement policy for a defined subroutine inside the linked PRG RAM image.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SubPlacement {
    /// Compiler/linker packs the subroutine tightly in the shared subroutine section
    /// (after the `0x001F, 0x0001` barrier) and resolves all symbolic `call`/`jmp_abs` relocations.
    Auto,
    /// Explicit `0x001F, 0x0001`-delimited section index (`0` = main section, `1` = sec1, ...).
    Section { index: usize },
    /// Explicit 0-based PRG halfword address (stock-matching opt-in; linker verifies/pads).
    AtHw { prg_hw: u16 },
}

#[derive(Clone, Debug)]
pub struct SubDef {
    pub name: String,
    pub placement: SubPlacement,
    pub kernel: Kernel,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ExternSubDef {
    pub name: String,
    pub prg_hw: u16,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ProgramError {
    MissingMain,
    DuplicateSubName(String),
    UnresolvedCallTarget { caller: String, target: String },
    InvalidKernel { kernel: String, error: VerifyError },
}

impl fmt::Display for ProgramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

/// Multi-section DSP program consisting of one main entry kernel, zero or more outlined
/// subroutines, and optional external/resident absolute entry points.
#[derive(Clone, Debug)]
pub struct Program {
    pub name: String,
    pub main: Option<Kernel>,
    pub subs: Vec<SubDef>,
    pub extern_subs: Vec<ExternSubDef>,
    next_call_frame_addr: u16,
    call_frame_addrs: Vec<MemAddr>,
}

impl Program {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            main: None,
            subs: Vec::new(),
            extern_subs: Vec::new(),
            next_call_frame_addr: DEFAULT_CALL_FRAME_BASE,
            call_frame_addrs: Vec::new(),
        }
    }

    /// Override the Bank-1 flat base address used for compiler-allocated subroutine arg/ret slots.
    pub fn set_call_frame_base(&mut self, flat_addr: u16) -> &mut Self {
        self.next_call_frame_addr = flat_addr;
        self
    }

    fn alloc_frame_ref(&mut self) -> MemRef {
        let flat = self.next_call_frame_addr;
        self.next_call_frame_addr = self.next_call_frame_addr.checked_add(1)
            .expect("call-frame scratch address overflow");
        let addr = MemAddr::from_flat(flat);
        self.call_frame_addrs.push(addr);
        MemRef::Fixed(addr)
    }

    /// Define a void subroutine placed automatically by the linker (`SubPlacement::Auto`).
    /// Appends an automatic `ret` (`0x00f8`) unless the body already ends with an unconditional
    /// `ret` or `tail_call`.
    pub fn define_sub(
        &mut self,
        name: &str,
        body: impl FnOnce(&mut KernelBuilder),
    ) -> SubRef {
        self.define_sub_at(name, SubPlacement::Auto, body)
    }

    /// Define a void subroutine with explicit placement (`Auto`, `Section`, or `AtHw`).
    pub fn define_sub_at(
        &mut self,
        name: &str,
        placement: SubPlacement,
        body: impl FnOnce(&mut KernelBuilder),
    ) -> SubRef {
        let mut kernel = build_kernel(name, |k| {
            body(k);
        });
        ensure_sub_returns(&mut kernel);
        self.subs.push(SubDef {
            name: name.into(),
            placement,
            kernel,
        });
        SubRef::sym(name)
    }

    /// Define a 1-argument -> 1-return subroutine with compiler-allocated Bank-1 call-frame slots.
    pub fn define_sub1(
        &mut self,
        name: &str,
        body: impl FnOnce(&mut KernelBuilder, Sig) -> Sig,
    ) -> Sub1 {
        self.define_sub1_at(name, SubPlacement::Auto, body)
    }

    /// Define a 1-argument -> 1-return subroutine with explicit placement.
    pub fn define_sub1_at(
        &mut self,
        name: &str,
        placement: SubPlacement,
        body: impl FnOnce(&mut KernelBuilder, Sig) -> Sig,
    ) -> Sub1 {
        let arg0 = self.alloc_frame_ref();
        let ret0 = self.alloc_frame_ref();
        let arg0_flat = match arg0 { MemRef::Fixed(a) => a.to_flat(), _ => unreachable!() };
        let ret0_flat = match ret0 { MemRef::Fixed(a) => a.to_flat(), _ => unreachable!() };
        let mut kernel = build_kernel(name, |k| {
            let x = k.slot(arg0_flat).get();
            let res = body(k, x);
            k.slot(ret0_flat).set(res);
        });
        ensure_sub_returns(&mut kernel);
        self.subs.push(SubDef {
            name: name.into(),
            placement,
            kernel,
        });
        Sub1::new(CallTarget::Sym(name.into()), arg0, ret0)
    }

    /// Define a 2-argument -> 1-return subroutine with compiler-allocated Bank-1 call-frame slots.
    pub fn define_sub2(
        &mut self,
        name: &str,
        body: impl FnOnce(&mut KernelBuilder, Sig, Sig) -> Sig,
    ) -> Sub2 {
        self.define_sub2_at(name, SubPlacement::Auto, body)
    }

    /// Define a 2-argument -> 1-return subroutine with explicit placement.
    pub fn define_sub2_at(
        &mut self,
        name: &str,
        placement: SubPlacement,
        body: impl FnOnce(&mut KernelBuilder, Sig, Sig) -> Sig,
    ) -> Sub2 {
        let arg0 = self.alloc_frame_ref();
        let arg1 = self.alloc_frame_ref();
        let ret0 = self.alloc_frame_ref();
        let arg0_flat = match arg0 { MemRef::Fixed(a) => a.to_flat(), _ => unreachable!() };
        let arg1_flat = match arg1 { MemRef::Fixed(a) => a.to_flat(), _ => unreachable!() };
        let ret0_flat = match ret0 { MemRef::Fixed(a) => a.to_flat(), _ => unreachable!() };
        let mut kernel = build_kernel(name, |k| {
            let a = k.slot(arg0_flat).get();
            let b = k.slot(arg1_flat).get();
            let res = body(k, a, b);
            k.slot(ret0_flat).set(res);
        });
        ensure_sub_returns(&mut kernel);
        self.subs.push(SubDef {
            name: name.into(),
            placement,
            kernel,
        });
        Sub2::new(CallTarget::Sym(name.into()), arg0, arg1, ret0)
    }

    /// Declare an external/resident subroutine at a fixed 16-bit PRG halfword address
    /// (opt-in stock-matching / resident hook, e.g. `0x5800`, `0x6000`).
    pub fn declare_extern_sub(&mut self, name: &str, prg_hw: u16) -> SubRef {
        self.extern_subs.push(ExternSubDef {
            name: name.into(),
            prg_hw,
        });
        SubRef::extern_at(prg_hw)
    }

    /// Build and attach the main entry kernel of the program.
    pub fn set_main(&mut self, body: impl FnOnce(&mut KernelBuilder)) {
        self.main = Some(build_kernel(&self.name, body));
    }

    /// Attach a pre-built main `Kernel`.
    pub fn set_main_kernel(&mut self, kernel: Kernel) {
        self.main = Some(kernel);
    }

    /// Validate main + every subroutine kernel and verify that all symbolic call targets exist.
    pub fn validate(&self) -> Result<(), ProgramError> {
        let Some(main) = &self.main else {
            return Err(ProgramError::MissingMain);
        };
        let mut defined = BTreeSet::new();
        for sub in &self.subs {
            if !defined.insert(sub.name.as_str()) {
                return Err(ProgramError::DuplicateSubName(sub.name.clone()));
            }
        }
        let check_kernel = |k: &Kernel| -> Result<(), ProgramError> {
            k.validate().map_err(|error| ProgramError::InvalidKernel {
                kernel: k.name.clone(),
                error,
            })?;
            for blk in &k.blocks {
                for inst in &blk.insts {
                    let check_target = |t: &CallTarget| -> Result<(), ProgramError> {
                        if let CallTarget::Sym(sym) = t {
                            if !defined.contains(sym.as_str()) {
                                return Err(ProgramError::UnresolvedCallTarget {
                                    caller: k.name.clone(),
                                    target: sym.clone(),
                                });
                            }
                        }
                        Ok(())
                    };
                    match &inst.op {
                        Op::Call { target } | Op::TailCall { target } => check_target(target)?,
                        Op::CallIfElse { on_true, on_false, .. } => {
                            check_target(on_true)?;
                            check_target(on_false)?;
                        }
                        _ => {}
                    }
                }
            }
            Ok(())
        };

        check_kernel(main)?;
        for sub in &self.subs {
            check_kernel(&sub.kernel)?;
        }
        Ok(())
    }

    /// Export `main` and every defined subroutine into scheduler-ready bundles so the
    /// scheduler + emitter + linker can compile and link the full multi-section program.
    pub fn export_bundles(
        &self,
        isa: &IsaDoc,
        bridge: &BridgeSpec,
        validated: &ValidatedIsa,
        cfg: &ExportConfig,
    ) -> Result<ExportedProgram, ExportError> {
        let main_k = self.main.as_ref().expect("Program::export_bundles requires set_main");
        // Ensure spill scratch allocation never collides with any call-frame slot.
        let mut main_cfg = cfg.clone();
        if !self.call_frame_addrs.is_empty() {
            let reserved: BTreeSet<MemAddr> = self.call_frame_addrs.iter().copied().collect();
            main_cfg.scratch_pool.retain(|a| !reserved.contains(a));
            if main_cfg.scratch_pool.is_empty() {
                // Keep spills in 0x2100..0x26FF away from call frames at 0x2700+.
                main_cfg.scratch_pool = (0x0100u16..0x06FFu16)
                    .map(|off| MemAddr { bank: crate::ir::MemBank::Bank1, offset: off })
                    .filter(|a| !reserved.contains(a))
                    .collect();
            }
        }

        let main = export_kernel_bundle(main_k, isa, bridge, validated, &main_cfg, &BTreeMap::new())?;
        let mut subs = Vec::with_capacity(self.subs.len());
        for sub in &self.subs {
            let exported =
                export_kernel_bundle(&sub.kernel, isa, bridge, validated, &main_cfg, &BTreeMap::new())?;
            subs.push(ExportedSub {
                name: sub.name.clone(),
                placement: sub.placement,
                bundle: exported,
            });
        }
        Ok(ExportedProgram {
            schema: "bmc-edsl-program/v1".into(),
            name: self.name.clone(),
            main,
            subs,
            extern_subs: self.extern_subs.clone(),
        })
    }
}

/// Serializable multi-section program bundle consumed by `cpsat_sched.py` + `emit_asm.py` + linker.
#[derive(Clone, Debug, Serialize)]
pub struct ExportedProgram {
    pub schema: String,
    pub name: String,
    pub main: ExportedKernel,
    pub subs: Vec<ExportedSub>,
    pub extern_subs: Vec<ExternSubDef>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExportedSub {
    pub name: String,
    pub placement: SubPlacement,
    pub bundle: ExportedKernel,
}

/// Ensure every `Terminator::Return` block in a subroutine ends with an unconditional `Op::Ret`
/// (unless it already ends with an unconditional `Op::Ret` or `Op::TailCall`).
fn ensure_sub_returns(kernel: &mut Kernel) {
    let mut next_inst = kernel
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().map(|i| i.id.0))
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    for blk in &mut kernel.blocks {
        if !matches!(blk.term, crate::ir::Terminator::Return) {
            continue;
        }
        let already_exits = blk.insts.last().map_or(false, |inst| {
            inst.pred.is_none() && matches!(inst.op, Op::Ret | Op::TailCall { .. })
        });
        if !already_exits {
            blk.insts.push(crate::ir::Inst {
                id: crate::ir::InstId(next_inst),
                results: Vec::new(),
                pred: None,
                op: Op::Ret,
                origin: None,
            });
            next_inst += 1;
        }
    }
}
