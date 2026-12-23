//! Shape + opcode census: sugar ports vs hand-unrolled baselines through the
//! real export + cpsat + emit_asm pipeline. Reports bundle count, units/bundle,
//! emitted words, stereo pins, and the emitted mnemonic mix (the stock shape
//! parity metric). Informational; run with `--nocapture`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use bmc_edsl::bridge::BridgeSpec;
use bmc_edsl::bridge_validate::{IsaDoc, validate_bridge};
use bmc_edsl::ir::Kernel;
use bmc_edsl::sched_export::{ExportConfig, export_kernel_bundle};
use bmc_edsl::system::{CoreId, DspSystem};

#[allow(dead_code)]
mod k1458_example {
    include!("../../../../mc-1r1/dsp/k1458_fx.rs");
}
#[allow(dead_code)]
mod k1458_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k1458_fx_baselines.rs");
}
#[allow(dead_code)]
mod k2_example {
    include!("../../../../mc-1r1/dsp/k2_dsp2.rs");
}
#[allow(dead_code)]
mod k2_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k2_dsp2_baselines.rs");
}
#[allow(dead_code)]
mod k1_example {
    include!("../../../../mc-1r1/dsp/k1_dsp0.rs");
}
#[allow(dead_code)]
mod k1_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k1_dsp0_baselines.rs");
}

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn isa_and_bridge() -> (PathBuf, IsaDoc, BridgeSpec, bmc_edsl::bridge_validate::ValidatedIsa) {
    let isa_path = root().join("../../asm/isa.json");
    let isa: IsaDoc =
        serde_json::from_str(&std::fs::read_to_string(&isa_path).unwrap()).unwrap();
    let bridge: BridgeSpec =
        toml::from_str(&std::fs::read_to_string(root().join("isa_bridge.toml")).unwrap()).unwrap();
    let validated = validate_bridge(&isa, &bridge).expect("validate bridge");
    (isa_path, isa, bridge, validated)
}

fn measure(label: &str, core: CoreId, kernel: Kernel, _mark: ()) {
    let (isa_path, isa, bridge, validated) = isa_and_bridge();

    let mut sys = DspSystem::new();
    sys.add_stock_segment(core, kernel);
    let build = sys.link().expect("link");
    let linked = &build.cores[core.index()].segments[0].kernel;

    let exported = export_kernel_bundle(
        linked,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export");
    let pins = exported.blocks.iter().map(|b| b.deps.iter().filter(|d| d.exact_delta == Some(0)).count()).sum::<usize>();

    let out_dir = root().join("target/e2e");
    std::fs::create_dir_all(&out_dir).unwrap();
    let bundle_path = out_dir.join(format!("{label}.bundle.json"));
    let sched_path = out_dir.join(format!("{label}.sched.json"));
    let asm_path = out_dir.join(format!("{label}.asm.json"));
    std::fs::write(&bundle_path, serde_json::to_string_pretty(&exported).unwrap()).unwrap();

    let venv_py = root().join(".venv/bin/python");
    let py = if venv_py.exists() { venv_py } else { PathBuf::from("python3") };
    let s = Command::new(&py)
        .arg(root().join("sched/cpsat_sched.py"))
        .arg("--isa").arg(&isa_path)
        .arg("--block").arg(&bundle_path)
        .arg("--mode").arg("auto")
        .arg("--time-limit").arg("15")
        .arg("--out").arg(&sched_path)
        .output()
        .expect("cpsat run");
    assert!(s.status.success(), "cpsat: {}", String::from_utf8_lossy(&s.stderr));
    let e = Command::new(&py)
        .arg(root().join("sched/emit_asm.py"))
        .arg("--schedule").arg(&sched_path)
        .arg("--bundle").arg(&bundle_path)
        .arg("--out").arg(&asm_path)
        .output()
        .expect("emit_asm run");
    assert!(e.status.success(), "emit: {}", String::from_utf8_lossy(&e.stderr));

    let emitted: serde_json::Value =
        std::fs::read_to_string(&asm_path).unwrap().parse().unwrap();
    let words = emitted["words"].as_array().map(|w| w.len()).unwrap_or(0);
    let asm = emitted["asm"].as_str().unwrap();

    let mut mnemonics: BTreeMap<String, usize> = BTreeMap::new();
    let mut bundles = 0usize;
    let mut units = 0usize;
    for line in asm.lines() {
        if line.starts_with('.') || !line.contains(' ') {
            continue;
        }
        if line.contains(" | ") {
            bundles += 1;
        }
        for part in line.split(" | ") {
            let part = part.trim();
            if part.is_empty() || part.starts_with('.') {
                continue;
            }
            let mn = part.split([' ', '(']).next().unwrap().to_string();
            if mn.starts_with(|c: char| c.is_ascii_alphabetic()) {
                *mnemonics.entry(mn).or_default() += 1;
                units += 1;
            }
        }
    }
    // Stereo-relevant mix (the seg42 stock co-occurrence census classes).
    let stereo_ops: BTreeSet<&str> =
        ["ld", "st", "mul", "mac_p1", "mac_p1w", "mac_p1p2", "ymacd", "ymsubd", "addxy", "f6", "mad"]
            .into_iter()
            .collect();
    let mix = mnemonics
        .iter()
        .filter(|(m, _)| {
            let base: String = m.chars().take_while(|c| !c.is_ascii_digit()).collect();
            stereo_ops.contains(base.as_str()) || m.starts_with("mac_p1")
        })
        .map(|(m, c)| format!("{m}x{c}"))
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "{label}: bundles={bundles} words={words} units={units} avg_units/bundle={:.2} pins={pins}\n    mix: {mix}",
        units as f64 / bundles.max(1) as f64
    );
}

#[test]
fn stereo_shape_census() {
    measure("c_k1458_sugar", CoreId::Dsp5, k1458_example::seg1458(), ());
    measure("c_k1458_base", CoreId::Dsp5, k1458_baselines::seg1458_baseline(), ());
    measure("c_k2_sugar", CoreId::Dsp2, k2_example::build_k2_dsp2(), ());
    measure("c_k2_base", CoreId::Dsp2, k2_baselines::build_k2_dsp2_baseline(), ());
    measure("c_k2strip_sugar", CoreId::Dsp2, k2_example::build_k2_voice_strip(), ());
    measure("c_k2strip_base", CoreId::Dsp2, k2_baselines::build_k2_voice_strip_baseline(), ());
    measure("c_k1_sugar", CoreId::Dsp0, k1_example::build_k1_dsp0(), ());
    measure("c_k1_base", CoreId::Dsp0, k1_baselines::build_k1_dsp0_baseline(), ());
}
