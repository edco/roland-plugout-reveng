//! End-to-end tests for multi-section `Program`, outlined subroutines (`define_sub`,
//! `define_sub1`, `define_sub2`, `declare_extern_sub`), `call`, `call_if`, fused
//! single-bundle `call_if_else` (`3b06`), `return_if`, `tail_call` (`jmp_abs`),
//! `switch_call`, caller-save spilling across calls, interpreter execution, and
//! `sched/link_program.py` relocation & disassembly round-trip.

use std::path::PathBuf;
use std::process::Command;

use bmc_edsl::bridge::BridgeSpec;
use bmc_edsl::bridge_validate::{IsaDoc, validate_bridge};
use bmc_edsl::edsl::prelude::*;
use bmc_edsl::interp::{FlagLatch, HardwareHooks, Interpreter, MachineState};
use bmc_edsl::ir::{BitOp, CondCode, MemAddr, TapWidth};
use bmc_edsl::sched_export::ExportConfig;

struct TestHooks;

impl HardwareHooks for TestHooks {
    fn eval_cond(&self, cc: CondCode, flags: &[FlagLatch; 5]) -> bool {
        let g = (cc.0 / 4) as usize;
        if g == 0 || g > 5 {
            return false;
        }
        let f = &flags[g - 1];
        // Live-verified DSP5 truth table: 0=!Z, 1=!N, 2=!V, 3=N|Z
        match cc.0 % 4 {
            0 => !f.is_zero,
            1 => !f.is_neg,
            2 => true,
            _ => f.is_neg || f.is_zero,
        }
    }
    fn eval_bitwise(&self, _: BitOp, _: DspWord, _: DspWord) -> DspWord { DspWord::ZERO }
    fn eval_bic(&self, _: DspWord, y: DspWord) -> DspWord { y }
    fn eval_newton1(&self, _: DspWord, _: DspWord, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
    fn eval_divseed(&self, _: DspWord, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
    fn eval_recipseed(&self, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
    fn eval_sqrtsplit(&self, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
    fn eval_expsplit(&self, _: DspWord) -> [DspWord; 2] { [DspWord::ZERO; 2] }
    fn eval_log2split(&self, _: DspWord) -> [DspWord; 2] { [DspWord::ZERO; 2] }
    fn eval_atanhsplit(&self, _: DspWord) -> [DspWord; 3] { [DspWord::ZERO; 3] }
    fn eval_f5(&self, _: u8, _: u32) -> DspWord { DspWord::ZERO }
    fn eval_tap(&self, _: DspWord, _: TapWidth, _: u8, _: &[DspWord], _: u32) -> [DspWord; 3] {
        [DspWord::ZERO; 3]
    }
    fn eval_opaque(&self, _: &str, _: &[u16], _: &[DspWord], n: usize) -> Vec<DspWord> {
        vec![DspWord::ZERO; n]
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn load_isa_and_bridge() -> (IsaDoc, BridgeSpec, bmc_edsl::bridge_validate::ValidatedIsa) {
    let manifest_dir = repo_root();
    let isa_path = manifest_dir.join("../../asm/isa.json");
    let bridge_path = manifest_dir.join("isa_bridge.toml");
    let isa: IsaDoc = serde_json::from_str(&std::fs::read_to_string(&isa_path).unwrap()).unwrap();
    let bridge: BridgeSpec = toml::from_str(&std::fs::read_to_string(&bridge_path).unwrap()).unwrap();
    let validated = validate_bridge(&isa, &bridge).expect("isa_bridge.toml must validate");
    (isa, bridge, validated)
}

fn link_via_python(exported_json: &str, name: &str, prg_base: u16) -> serde_json::Value {
    let manifest_dir = repo_root();
    let tmp_dir = manifest_dir.join("target/test_program_link");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let in_path = tmp_dir.join(format!("{name}.prog.json"));
    let out_path = tmp_dir.join(format!("{name}.linked.json"));
    std::fs::write(&in_path, exported_json).unwrap();

    let venv_py = manifest_dir.join(".venv/bin/python3");
    let py = if venv_py.exists() {
        venv_py
    } else {
        PathBuf::from("python3")
    };
    let out = Command::new(&py)
        .arg(manifest_dir.join("sched/link_program.py"))
        .arg("--program")
        .arg(&in_path)
        .arg("--prg-base")
        .arg(prg_base.to_string())
        .arg("--out")
        .arg(&out_path)
        .output()
        .expect("spawn link_program.py");
    assert!(
        out.status.success(),
        "link_program.py failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap()
}

#[test]
fn typed_subroutines_spill_across_call_interp_and_link() {
    let mut prog = Program::new("typed_sub_demo");

    // Compiler-managed 1-arg -> 1-ret subroutine: f(x) = clamp(x * 0.5, -0.5, 0.5)
    let half_clamp = prog.define_sub1("half_clamp", |_k, x| (x * 0.5).clamp(-0.5, 0.5));

    // Compiler-managed 2-arg -> 1-ret subroutine: mix(a, b) = a * 0.75 + b * 0.25
    let mix2 = prog.define_sub2("mix2", |_k, a, b| a * 0.75 + b * 0.25);

    prog.set_main(|k| {
        let in0 = k.slot(0x2010).get();
        let in1 = k.slot(0x2011).get();
        // `live_across` is defined BEFORE two subroutine calls and used AFTER both!
        // The compiler must automatically caller-save spill it across the calls.
        let live_across = in0 + in1;
        let a = k.call1(&half_clamp, in0);
        let b = k.call1(&half_clamp, in1);
        let m = k.call2(&mix2, a, b);
        k.slot(0x2000).set(a);
        k.slot(0x2001).set(b);
        k.slot(0x2002).set(m);
        k.slot(0x2003).set(live_across);
    });

    prog.validate().expect("program must validate");

    // 1. Verify bit-exact execution in the Rust reference interpreter.
    let mut state = MachineState::new(0x2000, 64);
    state.write_mem(MemAddr::from_flat(0x2010), DspWord::from_f64_nearest(0.8));
    state.write_mem(MemAddr::from_flat(0x2011), DspWord::from_f64_nearest(-0.4));
    let interp = Interpreter::new(TestHooks);
    interp.step_program(&prog, &mut state).expect("step_program");

    let got_a = state.read_mem(MemAddr::from_flat(0x2000)).to_f64();
    let got_b = state.read_mem(MemAddr::from_flat(0x2001)).to_f64();
    let got_m = state.read_mem(MemAddr::from_flat(0x2002)).to_f64();
    let got_live = state.read_mem(MemAddr::from_flat(0x2003)).to_f64();
    assert!((got_a - 0.4).abs() < 1e-6, "got_a={got_a}");
    assert!((got_b - (-0.2)).abs() < 1e-6, "got_b={got_b}");
    assert!((got_m - (0.4 * 0.75 + (-0.2) * 0.25)).abs() < 1e-6, "got_m={got_m}");
    assert!((got_live - 0.4).abs() < 1e-6, "got_live={got_live}");

    // 2. Schedule, emit, link, and verify resolved relocations & disassembly round-trip.
    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export_bundles");
    let linked = link_via_python(&serde_json::to_string(&exported).unwrap(), "typed_sub_demo", 0);

    let disasm = linked["disasm"].as_str().unwrap();
    assert!(disasm.contains(".words 001f"), "expected 0x001F barrier in disasm:\n{disasm}");
    assert!(disasm.contains("call 0x"), "expected call in disasm:\n{disasm}");
    assert!(disasm.contains("ret"), "expected ret in disasm:\n{disasm}");
    let relocs = linked["call_relocations"].as_array().unwrap();
    assert_eq!(relocs.len(), 3, "expected 3 call relocations (2x half_clamp + 1x mix2)");
    for r in relocs {
        assert!(r["resolved_prg_hw"].as_u64().unwrap() > 0);
    }
}

#[test]
fn dual_call_if_else_extern_sub_and_pinned_hw_matches_stock_3b06() {
    let mut prog = Program::new("dual_call_3b06");

    // Stock-matching opt-in: resident external handler at 0x5800 + pinned sec1 helper at 0x0040.
    let res_5800 = prog.declare_extern_sub("res_5800", 0x5800);
    let sec1_ring = prog.define_sub_at(
        "sec1_ring",
        SubPlacement::AtHw { prg_hw: 0x0040 },
        |k| {
            let v = k.slot(0x2010).get();
            k.slot(0x2002).set(v);
        },
    );

    prog.set_main(|k| {
        let cc4 = Cond::from_cc(CondCode(4));
        // Matches `seg42` `3b06 00a0 00a2 0812 0040 5800`!
        k.call_if_else(cc4, &res_5800, &sec1_ring);
        // Matches `seg42` `call 0x6006@0 | cond !4, 1, 0`!
        let res_6006 = SubRef::extern_at(0x6006);
        k.call_if(cc4.not(), &res_6006);
    });

    prog.validate().expect("program must validate");
    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export_bundles");
    let linked = link_via_python(&serde_json::to_string(&exported).unwrap(), "dual_call_3b06", 0);

    let disasm = linked["disasm"].as_str().unwrap();
    assert!(
        disasm.contains("call 0x0040@0 | call 0x5800@1 | cond 4, 1, 2"),
        "expected exact 3b06 dual-call in disasm:\n{disasm}"
    );
    assert!(
        disasm.contains("call 0x6006@0 | cond 4, 1, 0"),
        "expected predicated extern call in disasm:\n{disasm}"
    );

    // Verify `sec1_ring` landed at exact pinned halfword 0x0040.
    let entries = linked["entries"].as_array().unwrap();
    let sec1 = entries.iter().find(|e| e["name"] == "sec1_ring").unwrap();
    assert_eq!(sec1["prg_hw"].as_u64().unwrap(), 0x0040);
}

#[test]
fn return_if_tail_call_and_switch_call_link_cleanly() {
    let mut prog = Program::new("ctrl_structures");

    let tail_target = prog.define_sub("tail_target", |k| {
        k.slot(0x2005).set(0.75);
    });

    let guarded_sub = prog.define_sub("guarded_sub", |k| {
        let x = k.slot(0x2010).get();
        let is_neg = x.lt(0.0);
        k.return_if(is_neg);
        k.slot(0x2000).set(x);
        k.tail_call(&tail_target);
    });

    let case0 = prog.define_sub("case0", |k| {
        k.slot(0x2001).set(0.25);
    });
    let case1 = prog.define_sub("case1", |k| {
        k.slot(0x2001).set(0.5);
    });

    prog.set_main(|k| {
        let sel = k.slot(0x2011).get();
        k.call(&guarded_sub);
        k.switch_call(sel, &[(0.0, &case0), (0.25, &case1)], Some(&case0));
    });

    prog.validate().expect("program must validate");
    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export_bundles");
    let linked = link_via_python(&serde_json::to_string(&exported).unwrap(), "ctrl_structures", 0);

    let disasm = linked["disasm"].as_str().unwrap();
    assert!(disasm.contains("ret | cond"), "expected conditional ret in disasm:\n{disasm}");
    assert!(disasm.contains("jmp_abs 0x"), "expected tail_call jmp_abs in disasm:\n{disasm}");
    assert!(disasm.contains("call 0x"), "expected call in disasm:\n{disasm}");
}

#[test]
fn fused_call_if_else_local_subs_interp_and_link() {
    let mut prog = Program::new("fused_call_if_else");

    let sub_pos = prog.define_sub("sub_pos", |k| {
        k.slot(0x2000).set(0.75);
    });
    let sub_neg = prog.define_sub("sub_neg", |k| {
        k.slot(0x2000).set(-0.25);
    });

    prog.set_main(|k| {
        let x = k.slot(0x2010).get();
        let is_pos = x.gt(0.0);
        k.call_if_else(is_pos, &sub_pos, &sub_neg);
    });

    prog.validate().expect("program must validate");

    // Verify both arms in the Rust interpreter.
    let interp = Interpreter::new(TestHooks);
    for (x, exp) in [(0.5, 0.75), (-0.5, -0.25), (0.0, -0.25)] {
        let mut st = MachineState::new(0x2000, 16);
        st.write_mem(MemAddr::from_flat(0x2010), DspWord::from_f64_nearest(x));
        interp.step_program(&prog, &mut st).expect("step_program");
        let got = st.read_mem(MemAddr::from_flat(0x2000)).to_f64();
        assert!((got - exp).abs() < 1e-6, "x={x}: got {got}, expected {exp}");
    }

    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export_bundles");
    let linked = link_via_python(&serde_json::to_string(&exported).unwrap(), "fused_call_if_else", 0);
    let disasm = linked["disasm"].as_str().unwrap();
    assert!(
        disasm.contains("call 0x") && disasm.contains("| call 0x") && disasm.contains("| cond 7, 2, 1"),
        "expected fused 3b06 dual-call on !cc7 in disasm:\n{disasm}"
    );
}

#[test]
fn register_passed_subroutines_zero_spills_and_exact_clobbers() {
    let mut prog = Program::new("reg_sub_demo");

    // Pattern 1: direct register-passed subroutines (default ABI: r0 -> r0 and r0,r1 -> r0).
    let half_clamp = prog.define_reg_sub1("half_clamp", |_k, x| (x * 0.5).clamp(-0.5, 0.5));
    let mix2 = prog.define_reg_sub2("mix2", |_k, a, b| a * 0.75 + b * 0.25);

    prog.set_main(|k| {
        let in0 = k.slot(0x2010).get();
        let in1 = k.slot(0x2011).get();
        // `live_across` AND `a` AND `in1` remain live across subroutine calls purely in
        // untouched hardware registers (ZERO Bank-1 call-frame or spill memory traffic!).
        let live_across = in0 + in1;
        let a = k.call_reg1(&half_clamp, in0);
        let b = k.call_reg1(&half_clamp, in1);
        let m = k.call_reg2(&mix2, a, b);
        k.slot(0x2000).set(a);
        k.slot(0x2001).set(b);
        k.slot(0x2002).set(m);
        k.slot(0x2003).set(live_across);
    });

    prog.validate().expect("program must validate");

    // 1. Verify exact math in Rust reference interpreter.
    let mut state = MachineState::new(0x2000, 64);
    state.write_mem(MemAddr::from_flat(0x2010), DspWord::from_f64_nearest(0.8));
    state.write_mem(MemAddr::from_flat(0x2011), DspWord::from_f64_nearest(-0.4));
    let interp = Interpreter::new(TestHooks);
    interp.step_program(&prog, &mut state).expect("step_program");
    assert!((state.read_mem(MemAddr::from_flat(0x2000)).to_f64() - 0.4).abs() < 1e-6);
    assert!((state.read_mem(MemAddr::from_flat(0x2001)).to_f64() - (-0.2)).abs() < 1e-6);
    assert!((state.read_mem(MemAddr::from_flat(0x2002)).to_f64() - 0.25).abs() < 1e-6);
    assert!((state.read_mem(MemAddr::from_flat(0x2003)).to_f64() - 0.4).abs() < 1e-6);

    // 2. Schedule, emit, link, and assert ZERO spill / call-frame memory slots!
    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export_bundles");
    let linked = link_via_python(&serde_json::to_string(&exported).unwrap(), "reg_sub_demo", 0);

    let disasm = linked["disasm"].as_str().unwrap();
    assert!(!disasm.contains("[270"), "unexpected call-frame slot in reg_sub_demo:\n{disasm}");
    assert!(!disasm.contains("[26f"), "unexpected spill slot in reg_sub_demo:\n{disasm}");
    assert!(!disasm.contains("[210"), "unexpected spill slot in reg_sub_demo:\n{disasm}");

    let entries = linked["entries"].as_array().unwrap();
    let hc_entry = entries.iter().find(|e| e["name"] == "half_clamp").unwrap();
    let hc_clob = hc_entry["clobbered_regs"].as_array().unwrap();
    assert!(!hc_clob.is_empty() && hc_clob.len() < 8, "expected tight clobber set: {hc_clob:?}");
}

#[test]
fn custom_reg_abi_preserve_and_fused_call_reg_if_else() {
    let mut prog = Program::new("reg_dual_call");

    // Stock `seg 3`-style custom ABI: r3 in -> r0 out, preserving r4!
    let abi = RegAbi::custom(&[3], &[0], &[4]);
    let poly_pos = prog.define_reg_sub_with_abi("poly_pos", abi.clone(), SubPlacement::Auto, |_k, a| {
        let x = a[0];
        // x * 0.5 + 0.25
        vec![x * 0.5 + 0.25]
    });
    let poly_neg = prog.define_reg_sub_with_abi("poly_neg", abi, SubPlacement::Auto, |_k, a| {
        let x = a[0];
        // x * 0.25 - 0.125
        vec![x * 0.25 - 0.125]
    });

    prog.set_main(|k| {
        let x = k.slot(0x2010).get();
        let keep = k.slot(0x2011).get();
        let is_pos = x.gt(0.0);
        let y = k.call_reg_if_else(is_pos, &poly_pos, &poly_neg, &[x])[0];
        k.slot(0x2000).set(y);
        k.slot(0x2001).set(y + keep);
    });

    prog.validate().expect("program must validate");

    // Verify both arms in Rust interpreter.
    let interp = Interpreter::new(TestHooks);
    for (x, keep, exp_y) in [(0.5, 0.2, 0.5), (-0.5, 0.2, -0.25)] {
        let mut st = MachineState::new(0x2000, 16);
        st.write_mem(MemAddr::from_flat(0x2010), DspWord::from_f64_nearest(x));
        st.write_mem(MemAddr::from_flat(0x2011), DspWord::from_f64_nearest(keep));
        interp.step_program(&prog, &mut st).expect("step_program");
        let gy = st.read_mem(MemAddr::from_flat(0x2000)).to_f64();
        let gs = st.read_mem(MemAddr::from_flat(0x2001)).to_f64();
        assert!((gy - exp_y).abs() < 1e-6, "x={x}: gy={gy} != {exp_y}");
        assert!((gs - (exp_y + keep)).abs() < 1e-6, "x={x}: gs={gs}");
    }

    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export_bundles");
    let linked = link_via_python(&serde_json::to_string(&exported).unwrap(), "reg_dual_call", 0);

    let disasm = linked["disasm"].as_str().unwrap();
    assert!(
        disasm.contains("call 0x") && disasm.contains("| call 0x") && disasm.contains("| cond 7, 2, 1"),
        "expected fused 3b06 dual-call:\n{disasm}"
    );
    assert!(!disasm.contains("[210"), "expected zero spills:\n{disasm}");

    // Verify `preserve: [4]` was strictly honored in both callees!
    let entries = linked["entries"].as_array().unwrap();
    for sub_name in ["poly_pos", "poly_neg"] {
        let ent = entries.iter().find(|e| e["name"] == sub_name).unwrap();
        let clobs: Vec<u64> = ent["clobbered_regs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert!(!clobs.contains(&4), "{sub_name} clobbered preserved r4: {clobs:?}");
    }
}

#[test]
fn branch_val_param_binds_and_add_h_mod512_selectors() {
    use bmc_edsl::ir::HReg;

    // 1. `branch_val` returning two differently-loaded values through an SSA block param.
    let mut prog = Program::new("bv_and_f6h");
    prog.set_main(|k| {
        let sel = k.slot(0x2010).get();
        let a = k.slot(0x2011).get();
        let b = k.slot(0x2012).get();
        let merged = k.branch_val(
            sel.gt(0.0),
            move |_k| (a * 2.0).round(),
            move |_k| (b * -0.5).round(),
        );
        k.slot(0x2000).set(merged);

        // 2. `AddHMod512` for all 4 h-regs must emit `-r4`, `-r5`, `-r6`, `-r7` (not hardcoded `-r7`).
        let v = k.slot(0x2013).get();
        k.slot(0x2001).set(k.add_h_mod512(v, HReg::H4));
        k.slot(0x2002).set(k.add_h_mod512(v, HReg::H5));
        k.slot(0x2003).set(k.add_h_mod512(v, HReg::H6));
        k.slot(0x2004).set(k.add_h_mod512(v, HReg::H7));
    });

    let (isa, bridge, validated) = load_isa_and_bridge();
    let exported = prog
        .export_bundles(&isa, &bridge, &validated, &ExportConfig::default())
        .expect("export bv_and_f6h");

    // Verify `param_binds` were emitted on both branch arms of `branch_val`.
    let total_binds: usize = exported.main.blocks.iter().map(|b| b.param_binds.len()).sum();
    assert_eq!(total_binds, 2, "expected 2 param_binds (one per branch_val arm), got {total_binds}");

    // Link via Python (`cpsat_sched.py` + `emit_asm.py`) and verify exact `-r4..-r7` emission.
    let linked = link_via_python(&serde_json::to_string(&exported).unwrap(), "bv_and_f6h", 0);
    let disasm = linked["disasm"].as_str().unwrap();
    for reg in ["-r4", "-r5", "-r6", "-r7"] {
        assert!(
            disasm.contains(&format!(", {reg}")),
            "expected f6 {reg} in linked disasm:\n{disasm}"
        );
    }
}


