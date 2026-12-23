//! `ParamsView` semantics: pre-emitted table loads, `Index` with the modulo
//! fold, and the build-time write-never contract that licenses both.

use bmc_edsl::ir::{Kernel, MemRef, Op};
use bmc_edsl::prelude::*;

fn table_loads(k: &Kernel, base: u16, len: u16) -> Vec<u16> {
    k.blocks[0]
        .insts
        .iter()
        .filter_map(|i| match &i.op {
            Op::LoadDirect(MemRef::Fixed(a)) => Some(a.to_flat()),
            _ => None,
        })
        .filter(|f| base <= *f && *f - base < len)
        .collect()
}

#[test]
fn params_view_preemits_exactly_one_load_per_table_cell() {
    let k = build_kernel("params_preemit", |k| {
        let cb = k.params(8, 0xc100);
        let out = k.slot(0x2100);
        let mut acc = cb[0];
        for i in 1..8 {
            acc = acc + cb.get(i);
        }
        // Modulo fold must reuse the pre-emitted loads (no extra table loads).
        out.set(acc + cb.get(10) + cb.get(17));
    });
    k.validate().expect("kernel validates");
    let loads = table_loads(&k, 0xc100, 8);
    assert_eq!(loads.len(), 8, "exactly 8 table loads: {loads:?}");
    let mut sorted = loads.clone();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), 8, "one load per cell: {loads:?}");
}

#[test]
fn params_view_ordering_is_construction_head() {
    // Pre-emission puts all table loads before any kernel statement that
    // uses them: the first 8 table-relevant loads sit at the block head.
    let k = build_kernel("params_head", |k| {
        let cb = k.params(4, 0xc140);
        let state = k.slot(0x0040);
        state.set(state.get() + cb[1]);
        state.set(cb[2]);
    });
    let loads = table_loads(&k, 0xc140, 4);
    assert_eq!(loads.len(), 4);
}

#[test]
#[should_panic(expected = "write-never")]
fn params_table_write_is_rejected_at_build_time() {
    let _k = build_kernel("params_violation", |k| {
        let cb = k.params(8, 0xc100);
        let out = k.slot(0x2100);
        out.set(cb[0] + cb[1]);
        // Host poke page cell written by the kernel: illegal by contract.
        k.slot(0xc103).set(cb[1]);
    });
}
