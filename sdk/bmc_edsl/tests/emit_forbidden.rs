//! Gate for `emit_forbidden` propagation and silicon-verified `add3`/`subxy` emission.
//!
//! Live DSP2/DSP0 silicon probing (2026-12-29) confirmed both `add3` (`rD <- rD + rX + Y`,
//! bit-identical to single-round `sum8` including `1 + 2^-30 - 1 = 0x00000004`, `-rY`, `#imm`)
//! and `subxy` (`rD <- Y - rX`, reg / `-rY` / `#imm`) are exact; neither is `emit_forbidden`
//! in `isa_bridge.toml`. This test keeps the `emit_forbidden` machinery covered via an
//! in-memory bridge override and verifies `add3` + `subxy` emit cleanly.

use std::collections::BTreeMap;

use bmc_edsl::bridge::BridgeSpec;
use bmc_edsl::bridge_validate::{IsaDoc, validate_bridge};
use bmc_edsl::edsl::{build_kernel, imm16};
use bmc_edsl::sched_export::{ExportConfig, export_kernel_bundle};
use bmc_edsl::system::{CoreId, DspSystem};

#[allow(dead_code)]
mod k1458_example {
    include!("../../../../mc-1r1/dsp/k1458_fx.rs");
}

fn load_isa_and_bridge() -> (IsaDoc, BridgeSpec) {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let isa_path = root.join("../../asm/isa.json");
    let isa: IsaDoc =
        serde_json::from_str(&std::fs::read_to_string(&isa_path).unwrap()).unwrap();
    let bridge: BridgeSpec = toml::from_str(
        &std::fs::read_to_string(root.join("isa_bridge.toml")).unwrap(),
    )
    .unwrap();
    (isa, bridge)
}

fn export_seg1458(isa: &IsaDoc, bridge: &BridgeSpec) -> serde_json::Value {
    let validated = validate_bridge(isa, bridge).expect("validate bridge");
    let mut sys = DspSystem::new();
    sys.add_stock_segment(CoreId::Dsp5, k1458_example::seg1458());
    let build = sys.link().expect("link");
    let linked = &build.cores[CoreId::Dsp5.index()].segments[0].kernel;
    let exported = export_kernel_bundle(
        linked,
        isa,
        bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export");
    serde_json::to_value(&exported).unwrap()
}

#[test]
fn add3_and_subxy_are_unflagged_and_emit_forbidden_propagates() {
    let (isa, mut bridge) = load_isa_and_bridge();

    // 1. Default bridge: no rules are emit_forbidden; add3 candidates are offered unflagged.
    let doc = export_seg1458(&isa, &bridge);
    let (mut add3_unflagged, mut any_flagged) = (0, 0);
    for blk in doc["blocks"].as_array().unwrap() {
        for inst in blk["insts"].as_array().unwrap() {
            for cand in inst["candidates"].as_array().unwrap() {
                if cand["forbidden"].as_bool().unwrap_or(false) {
                    any_flagged += 1;
                } else if cand["mnemonic"].as_str() == Some("add3") {
                    add3_unflagged += 1;
                }
            }
        }
    }
    assert!(add3_unflagged > 0, "fixture must offer unflagged add3 candidates");
    assert_eq!(any_flagged, 0, "no default bridge rule should be emit_forbidden");

    // 2. Synthetic emit_forbidden on add3 propagates `forbidden: true` only to add3.
    let rule = bridge
        .rules
        .iter_mut()
        .find(|r| r.mnemonic == "add3")
        .expect("add3 rule");
    rule.emit_forbidden = true;
    let doc_f = export_seg1458(&isa, &bridge);
    let (mut flagged, mut add3_unflagged2, mut other_flagged) = (0, 0, 0);
    for blk in doc_f["blocks"].as_array().unwrap() {
        for inst in blk["insts"].as_array().unwrap() {
            for cand in inst["candidates"].as_array().unwrap() {
                let is_add3 = cand["mnemonic"].as_str() == Some("add3");
                let forbidden = cand["forbidden"].as_bool().unwrap_or(false);
                match (is_add3, forbidden) {
                    (true, true) => flagged += 1,
                    (true, false) => add3_unflagged2 += 1,
                    (false, true) => other_flagged += 1,
                    (false, false) => {}
                }
            }
        }
    }
    assert_eq!(add3_unflagged2, 0, "add3 candidates must carry the flag");
    assert!(flagged > 0, "fixture must offer add3 candidates");
    assert_eq!(other_flagged, 0, "only emit_forbidden rules may flag");
}

#[test]
fn subxy_offered_for_imm_minus_reg_and_neg_minus_reg() {
    let (isa, bridge) = load_isa_and_bridge();
    let validated = validate_bridge(&isa, &bridge).expect("validate bridge");
    let kernel = build_kernel("subxy_forms", |k| {
        let x = k.slot(0x2100).get();
        let y = k.slot(0x2101).get();
        let a = (imm16(1.0) - x).round(); // 1.0 - x -> subxy rD, rX, #1
        let b = (-x - y).round();         // -x - y -> subxy rD, rX, -rY
        k.slot(0x2102).set(a);
        k.slot(0x2103).set(b);
    });
    let exported = export_kernel_bundle(
        &kernel,
        &isa,
        &bridge,
        &validated,
        &ExportConfig::default(),
        &BTreeMap::new(),
    )
    .expect("export subxy_forms");
    let doc = serde_json::to_value(&exported).unwrap();
    let mut subxy_sites = 0;
    for blk in doc["blocks"].as_array().unwrap() {
        for inst in blk["insts"].as_array().unwrap() {
            let has_subxy = inst["candidates"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["mnemonic"].as_str() == Some("subxy") && !c["forbidden"].as_bool().unwrap_or(false));
            if has_subxy {
                subxy_sites += 1;
            }
        }
    }
    assert_eq!(subxy_sites, 2, "both `1.0 - x` and `-x - y` must offer unflagged subxy");
}
