use std::collections::BTreeMap;

use bmc_edsl::ir::MemBank;
use bmc_edsl::mc101_layout::{
    core_bank_alloc_bounds, DPC_COMPACT_RANGE, DPC_SHUTTLE_DST, DT0_PAGE_REL_RANGE,
    MXM_BUS_IN, MXM_BUS_OUT, VOICE_IN, VOICE_OUT,
};
use bmc_edsl::prelude::*;
use bmc_edsl::program::Program;
use bmc_edsl::system::{CoreId, DspSystem, IomdWindow};

#[test]
fn for_mc101_reserves_shared_ranges_and_sets_core_bounds() {
    let mut sys = DspSystem::for_mc101();
    let in_bus = sys.alloc_bus(IomdWindow::Iomd0, 2).expect("iomd0 bus");
    let out_bus = sys.dac_stereo_bus();

    let k = build_kernel("fx_split", |k| {
        let inp = k.bus_in::<2>("in");
        let out = k.bus_out::<2>("out");
        let [st_l, st_r] = k.state_stereo_split("st");
        let tbl = k.table::<4>("lut");
        let gain = k.poked32("gain", 0.5);

        let xl = (inp[0].get() + st_l.get() * tbl[0].get() * gain).round();
        let xr = (inp[1].get() + st_r.get() * tbl[1].get() * gain).round();
        st_l.set(xl);
        st_r.set(xr);
        out[0].set(xl);
        out[1].set(xr);
    });

    let mut binds = BTreeMap::new();
    binds.insert("in".into(), in_bus);
    binds.insert("out".into(), out_bus);
    sys.add_instance(CoreId::Dsp5, "fx0", k, binds);

    let build = sys.link().expect("link ok");
    let st_l = build.data_manifest.iter().find(|d| d.name == "st_l").unwrap();
    let st_r = build.data_manifest.iter().find(|d| d.name == "st_r").unwrap();
    let lut = build.data_manifest.iter().find(|d| d.name == "lut").unwrap();

    // Bank-port-aware stereo split: L -> Bank 0, R -> Bank 1 (4R/4W per cycle).
    assert_eq!(st_l.addr.bank, MemBank::Bank0);
    assert_eq!(st_r.addr.bank, MemBank::Bank1);
    // Page-relative Bank-0 window preference.
    assert!(st_l.addr.offset >= DT0_PAGE_REL_RANGE.0 && st_l.addr.offset <= DT0_PAGE_REL_RANGE.1);
    // Compact 2-word `ldb5d` Bank-5 window (`0xa000..=0xa07f`).
    assert_eq!(lut.addr.bank, MemBank::Bank5);
    assert!(lut.flat_addr >= DPC_COMPACT_RANGE.0 && lut.flat_addr + 3 <= DPC_COMPACT_RANGE.1);

    // Reserved platform ranges must never be handed out.
    for d in &build.data_manifest {
        let f = d.flat_addr;
        assert!(!(VOICE_IN.base..=VOICE_OUT.base + 1).contains(&f));
        assert!(!(MXM_BUS_IN.base..=MXM_BUS_IN.base + 1).contains(&f));
        assert!(!(MXM_BUS_OUT.base..=MXM_BUS_OUT.base + 1).contains(&f));
        assert!(!(DPC_SHUTTLE_DST.base..DPC_SHUTTLE_DST.base + 8).contains(&f));
    }

    // Core bank bounds reflect DSP4/5 Bank-4 aperture and DSP6 open-bus.
    assert_eq!(core_bank_alloc_bounds(CoreId::Dsp5, MemBank::Bank4), Some((0x0000, 0x03ff)));
    assert_eq!(core_bank_alloc_bounds(CoreId::Dsp6, MemBank::Bank4), None);
    assert_eq!(core_bank_alloc_bounds(CoreId::Dsp5, MemBank::Bank7), None);
    assert_eq!(core_bank_alloc_bounds(CoreId::Dsp6, MemBank::Bank7), Some((0x0000, 0x1fff)));

    // ARM host Rust binding codegen.
    let rs = build.emit_rust_bindings("Generated test bindings");
    assert!(rs.contains("pub const DSP5_FX0_ST_L_FLAT: u16 ="));
    assert!(rs.contains("pub const DSP5_FX0_ST_R_BANK: u8 = 1;"));
    assert!(rs.contains("pub mod pokes {"));
    assert!(rs.contains("pub const DSP5_FX0_GAIN_WIDTH_BITS: u8 = 32;"));
}

#[test]
fn dsp_system_links_multi_section_program_with_sym_slots() {
    let mut sys = DspSystem::for_mc101();
    let in_bus = sys.alloc_bus(IomdWindow::Iomd0, 1).expect("iomd0 in");
    let out_bus = sys.alloc_bus(IomdWindow::Iomd0, 1).expect("iomd0 out");

    // Stock segment reserves Bank-0 offset 0x0000..0x0002.
    let stock = build_kernel("stock_reserver", |k| {
        let a = k.slot(0x0000);
        let b = k.slot(0x0001);
        b.set(a.get());
    });
    sys.add_stock_segment(CoreId::Dsp5, stock);

    let mut prog = Program::new("sym_prog");
    let helper = prog.define_reg_sub1("double", |_k, x| (x + x).round());
    prog.set_main(|k| {
        let inp = k.io_in("in");
        let st = k.state("acc");
        let y = k.call_reg1(&helper, (inp.get() + st.get()).round());
        st.set(y);
        k.io_out("out", y);
    });

    let mut binds = BTreeMap::new();
    binds.insert("in".into(), in_bus);
    binds.insert("out".into(), out_bus);
    sys.add_program(CoreId::Dsp5, "p0", prog, binds);

    let build = sys.link().expect("program link ok");
    assert_eq!(build.cores[CoreId::Dsp5.index()].programs.len(), 1);
    let acc = build.data_manifest.iter().find(|d| d.name == "acc").unwrap();
    assert_eq!(acc.addr.bank, MemBank::Bank0);
    // Must skip 0x0000 and 0x0001 reserved by `stock_reserver`.
    assert!(acc.addr.offset >= 2, "acc collided with stock reservation: {:?}", acc.addr);
}
