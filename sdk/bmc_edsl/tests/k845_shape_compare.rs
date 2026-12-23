//! Shape comparison: sugar `seg0845` vs baseline `seg0845_baseline` through
//! the real export + cpsat + emit_asm pipeline. Prints inst counts, emitted
//! word counts, and bundle counts for both. Informational (no asserts);
//! run with `--nocapture`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use bmc_edsl::bridge::BridgeSpec;
use bmc_edsl::bridge_validate::{IsaDoc, validate_bridge};
use bmc_edsl::sched_export::{ExportConfig, export_kernel_bundle};
use bmc_edsl::system::{CoreId, DspSystem};

#[allow(dead_code)]
mod k845_example {
    include!("../../../../mc-1r1/dsp/k845_comp.rs");
}
#[allow(dead_code)]
mod k845_baselines {
    include!("../../../../mc-1r1/dsp/baselines/k845_comp_baselines.rs");
}
use k845_example::seg0845;
use k845_baselines::seg0845_baseline;

fn run_py_pipeline(
    name: &str,
    exported: &bmc_edsl::sched_export::ExportedKernel,
    isa_path: &Path,
) -> serde_json::Value {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out_dir = root.join("target/e2e");
    std::fs::create_dir_all(&out_dir).unwrap();
    let bundle_path = out_dir.join(format!("{name}.bundle.json"));
    let sched_path = out_dir.join(format!("{name}.sched.json"));
    let asm_path = out_dir.join(format!("{name}.asm.json"));
    std::fs::write(&bundle_path, serde_json::to_string_pretty(exported).unwrap()).unwrap();

    let venv_py = root.join(".venv/bin/python");
    let py = if venv_py.exists() { venv_py } else { PathBuf::from("python3") };

    let sched_out = Command::new(&py)
        .arg(root.join("sched/cpsat_sched.py"))
        .arg("--isa").arg(isa_path)
        .arg("--block").arg(&bundle_path)
        .arg("--mode").arg("auto")
        .arg("--time-limit").arg("15")
        .arg("--out").arg(&sched_path)
        .output()
        .expect("cpsat run");
    assert!(sched_out.status.success(), "cpsat: {}", String::from_utf8_lossy(&sched_out.stderr));

    let asm_out = Command::new(&py)
        .arg(root.join("sched/emit_asm.py"))
        .arg("--schedule").arg(&sched_path)
        .arg("--bundle").arg(&bundle_path)
        .arg("--out").arg(&asm_path)
        .output()
        .expect("emit_asm run");
    assert!(asm_out.status.success(), "emit: {}", String::from_utf8_lossy(&asm_out.stderr));

    std::fs::read_to_string(&asm_path).unwrap().parse::<serde_json::Value>().unwrap()
}

fn measure(name: &str, kernel: bmc_edsl::ir::Kernel) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let isa_path = root.join("../../asm/isa.json");
    let isa: IsaDoc =
        serde_json::from_str(&std::fs::read_to_string(&isa_path).unwrap()).unwrap();
    let bridge: BridgeSpec =
        toml::from_str(&std::fs::read_to_string(root.join("isa_bridge.toml")).unwrap()).unwrap();
    let validated = validate_bridge(&isa, &bridge).expect("validate bridge");

    let mut sys = DspSystem::new();
    sys.add_stock_segment(CoreId::Dsp4, kernel);
    let build = sys.link().expect("link");
    let linked = &build.cores[CoreId::Dsp4.index()].segments[0].kernel;

    let exported = export_kernel_bundle(
        linked,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export");

    let emitted = run_py_pipeline(name, &exported, &isa_path);
    let words = emitted["words"].as_array().map(|w| w.len()).unwrap_or(0);
    let asm = emitted["asm"].as_str().unwrap();
    let bundles = asm
        .lines()
        .filter(|l| l.contains(" | ") && !l.starts_with('.'))
        .count();
    println!(
        "{name}: ir_insts={} exported_insts={} emitted_words={words:?} bundles={bundles} avg_units={:.2}",
        linked.blocks[0].insts.len(),
        exported.blocks[0].insts.len(),
        asm.lines()
            .filter(|l| l.contains(" | ") && !l.starts_with('.'))
            .map(|l| l.split(" | ").count())
            .sum::<usize>() as f64
            / bundles as f64
    );
}

#[test]
fn k845_shape_compare() {
    measure("k845_sugar", seg0845());
    measure("k845_baseline", seg0845_baseline());
}
