//! Gate for the bridge `emit_forbidden` law (DSP5 `add3`): the candidate-only
//! encoding must ride the export with `forbidden: true` so `cpsat_sched.py`
//! can detect-and-repair, and no other mnemonic may carry the flag.

use std::collections::BTreeMap;

use bmc_edsl::bridge::BridgeSpec;
use bmc_edsl::bridge_validate::{IsaDoc, validate_bridge};
use bmc_edsl::sched_export::{ExportConfig, export_kernel_bundle};
use bmc_edsl::system::{CoreId, DspSystem};

#[allow(dead_code)]
mod k1458_example {
    include!("../../../../mc-1r1/dsp/k1458_fx.rs");
}

fn export() -> serde_json::Value {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let isa_path = root.join("../../asm/isa.json");
    let isa: IsaDoc =
        serde_json::from_str(&std::fs::read_to_string(&isa_path).unwrap()).unwrap();
    let bridge: BridgeSpec = toml::from_str(
        &std::fs::read_to_string(root.join("isa_bridge.toml")).unwrap(),
    )
    .unwrap();
    let validated = validate_bridge(&isa, &bridge).expect("validate bridge");

    let mut sys = DspSystem::new();
    sys.add_stock_segment(CoreId::Dsp5, k1458_example::seg1458());
    let build = sys.link().expect("link");
    let linked = &build.cores[CoreId::Dsp5.index()].segments[0].kernel;
    let exported = export_kernel_bundle(
        linked,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export");
    serde_json::to_value(&exported).unwrap()
}

#[test]
fn add3_candidates_are_flagged_forbidden() {
    let doc = export();
    let (mut flagged, mut add3_unflagged, mut other_flagged) = (0, 0, 0);
    for blk in doc["blocks"].as_array().unwrap() {
        for inst in blk["insts"].as_array().unwrap() {
            for cand in inst["candidates"].as_array().unwrap() {
                let is_add3 = cand["mnemonic"].as_str() == Some("add3");
                let forbidden = cand["forbidden"].as_bool().unwrap_or(false);
                match (is_add3, forbidden) {
                    (true, true) => flagged += 1,
                    (true, false) => add3_unflagged += 1,
                    (false, true) => other_flagged += 1,
                    (false, false) => {}
                }
            }
        }
    }
    // seg1458 has 4 single-round 3-input nodes (observed 12 add3 encodings).
    assert_eq!(add3_unflagged, 0, "add3 candidates must carry the flag");
    assert!(flagged > 0, "fixture must offer add3 candidates");
    assert_eq!(other_flagged, 0, "only emit_forbidden rules may flag");
}
