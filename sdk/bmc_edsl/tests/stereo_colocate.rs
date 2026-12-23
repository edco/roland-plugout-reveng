//! Pair-linkage gate: stereo-pair members must arrive in the exported
//! bundle graph as hard `exact_delta == 0` co-locate edges (same bundle),
//! subject to the co-issue class gate. This is the mechanism that buys
//! stock's stereo density (`ld` x2642, `st` x1350, `mac_p1` x568, `ymacd`
//! x260, `f6` x134 same-bundle co-occurrences in the seg42 corpus).

use std::collections::BTreeMap;

use bmc_edsl::bridge::BridgeSpec;
use bmc_edsl::bridge_validate::{IsaDoc, validate_bridge};
use bmc_edsl::prelude::*;
use bmc_edsl::sched_export::{ExportConfig, export_kernel_bundle};

fn export(k: &Kernel, cfg: &ExportConfig) -> bmc_edsl::sched_export::ExportedKernel {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let isa: IsaDoc = serde_json::from_str(
        &std::fs::read_to_string(root.join("../../asm/isa.json")).unwrap(),
    )
    .unwrap();
    let bridge: BridgeSpec =
        toml::from_str(&std::fs::read_to_string(root.join("isa_bridge.toml")).unwrap()).unwrap();
    let validated = validate_bridge(&isa, &bridge).unwrap();
    export_kernel_bundle(k, &isa, &bridge, &validated, cfg, &BTreeMap::new()).expect("export")
}

fn exact0(deps: &[bmc_edsl::sched_export::DepEdgeJson]) -> usize {
    deps.iter().filter(|d| d.exact_delta == Some(0)).count()
}

#[test]
fn sugar_pairs_export_as_exact0_edges_and_gate_off_clean() {
    #[allow(dead_code)]
    mod k845 {
        include!("../../../../mc-1r1/dsp/k845_comp.rs");
    }
    #[allow(dead_code)]
    mod k845_base {
        include!("../../../../mc-1r1/dsp/baselines/k845_comp_baselines.rs");
    }
    let sugar = k845::seg0845();
    let on = export(&sugar, &ExportConfig::default());
    let off = export(&sugar, &ExportConfig { stereo_colocate: false, ..ExportConfig::default() });
    let base = k845_base::seg0845_baseline();
    let base = export(&base, &ExportConfig::default());

    let on_n = exact0(&on.blocks[0].deps);
    let off_n = exact0(&off.blocks[0].deps);
    let base_n = exact0(&base.blocks[0].deps);
    // The sugar kernel's stereo views/ops must pin a substantial set of
    // L/R pairs, and turning the pass off must remove ALL of them.
    assert!(on_n >= 10, "stereo pins present: {on_n}");
    assert_eq!(off_n, base_n, "stereo_colocate=false == baseline ({off_n} vs {base_n})");
    assert_eq!(base_n, 0, "baseline has no stereo pins");
    // Structural deps otherwise identical between sugar-on-flags-off and sugar-on.
    assert_eq!(on.blocks[0].deps.len() - off.blocks[0].deps.len(), on_n);
}

#[test]
fn store_pairs_on_single_write_banks_are_not_pinned() {
    // Bank 4/5 = 1-write/cycle port: a stereo StoreDirect pair there must
    // NOT get the delta-0 pin (2W drops, `operation_uses.md`).
    let k = build_kernel("st_pair_bank4", |k| {
        let v = k.stereo(1, 0x8000); // flat 0x8000 = 4<<13 = Bank 4
        let one = k.poked32("one", 1.0);
        v.set(0, StereoSig::splat(one));
    });
    k.validate().expect("valid");
    let e = export(&k, &ExportConfig::default());
    assert_eq!(exact0(&e.blocks[0].deps), 0, "bank-4 store pair must not pin");
}

#[test]
fn load_pairs_respect_single_read_ports() {
    // Banks 4/5 = 1-READ/cycle port (1R+1W, live-verified DSP2; the same
    // caps `cpsat_sched.py` enforces per bundle): a stereo LOAD pair there
    // must NOT pin (the pin makes the model INFEASIBLE), while the same
    // pair on bank 0 (2 reads/cycle) must pin.
    let k4 = build_kernel("ld_pair_bank4", |k| {
        let v = k.stereo(1, 0x8000); // flat 0x8000 = 4<<13 = Bank 4
        let out = k.slot(0x0010);
        let s = v.get(0);
        out.set((s.l() + s.r()).round());
    });
    k4.validate().expect("valid");
    let e4 = export(&k4, &ExportConfig::default());
    assert_eq!(exact0(&e4.blocks[0].deps), 0, "bank-4 load pair must not pin");

    let k0 = build_kernel("ld_pair_bank0", |k| {
        let v = k.stereo(1, 0x0100); // Bank 0: 2 reads/cycle are legal
        let out = k.slot(0x0010);
        let s = v.get(0);
        out.set((s.l() + s.r()).round());
    });
    k0.validate().expect("valid");
    let e0 = export(&k0, &ExportConfig::default());
    assert_eq!(exact0(&e0.blocks[0].deps), 1, "bank-0 load pair pins");
}
