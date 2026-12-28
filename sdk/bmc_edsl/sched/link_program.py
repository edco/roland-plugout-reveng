#!/usr/bin/env python3
"""Compile, schedule, assemble, and link a multi-section `bmc_edsl::Program`.

Consumes an `ExportedProgram` JSON (emitted by `Program::export_bundles`) containing:
  - `main`: ExportedKernel (placed at section 0, starting at `prg_base`)
  - `subs`: list of `{name, placement, bundle}` subroutines
      - `{"kind": "auto"}`       -> packed tightly in section 1 (after `[0x001F, 0x0001]`)
      - `{"kind": "section", "index": N}` -> placed in section N
      - `{"kind": "at_hw", "prg_hw": H}`  -> padded with `0x0001` NOPs to land at exact `prg_hw`

For every section/subroutine, schedules each block via `cpsat_sched.py`, emits words and
relocations via `emit_asm.py`, inserts `[0x001F, 0x0001]` barriers between sections, and
patches every symbolic `call` / `jmp_abs` relocation slot word to the exact 0-based `PRG`
halfword address (`prg_base + off_hw`) of its target subroutine.

Usage:
    python3 sched/link_program.py --program prog.json --out prog.asm.json [--prg-base 0]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RPR_ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(RPR_ROOT / "asm"))
sys.path.insert(0, str(HERE))

import cpsat_sched  # noqa: E402
import disasm as dsp_disasm  # noqa: E402
import emit_asm  # noqa: E402
import isa as dsp_isa  # noqa: E402

BARRIER = [0x001F, 0x0001]
SECTION_HALT = [0x0A02, 0xFF70]  # `f7 r7, r0` — silicon-required halt before `0x001F` barrier


def _inject_clobbers(bundle: dict[str, Any], sub_clobbers: dict[str, set[int]]) -> dict[str, Any]:
    """Return a shallow-copied bundle with exact callee clobber sets injected onto Call/CallIfElse nodes."""
    inst_meta = {int(k): v for k, v in bundle["inst_meta"].items()}
    new_blocks = []
    for raw_blk in bundle["blocks"]:
        new_insts = []
        for item in raw_blk["insts"]:
            iid = int(item["inst_id"])
            meta = inst_meta.get(iid, {})
            ct = meta.get("call_target")
            cft = meta.get("call_false_target")
            if ct is None and cft is None:
                new_insts.append(item)
                continue
            # Tail jumps (`jmp` / `jmp_abs`: `tail_call`, `tail_call_if`, back-edges) never
            # return, so no caller value survives them; injecting callee clobbers there
            # over-constrains the caller's register allocation (e.g. the `sec1_clear_word*`
            # loops writing all of r0..r7 make their callers INFEASIBLE). Note that
            # `call` and `call_if_else` also have `meta["family"] == "jmp"`, so we must
            # distinguish calls from tail jumps by candidate mnemonic.
            cands = {c.get("mnemonic") for c in item.get("candidates", ())}
            if not (cands & {"call", "call_if_else"}):
                new_insts.append(item)
                continue
            clob: set[int] = set(int(r) for r in item.get("clobber_regs", ()))
            for t in (ct, cft):
                if t and t.get("kind") == "sym" and t["name"] in sub_clobbers:
                    clob |= sub_clobbers[t["name"]]
            if clob:
                updated = dict(item)
                updated["clobber_regs"] = sorted(clob)
                new_insts.append(updated)
            else:
                new_insts.append(item)
        nb = dict(raw_blk)
        nb["insts"] = new_insts
        new_blocks.append(nb)
    nbundle = dict(bundle)
    nbundle["blocks"] = new_blocks
    return nbundle


def _compute_written_regs(
    sched_blocks: list[dict[str, Any]],
    inst_meta: dict[int, dict[str, Any]],
    sub_clobbers: dict[str, set[int]],
) -> set[int]:
    """Compute the exact set of hardware registers `r0..r7` clobbered by a scheduled subroutine."""
    written: set[int] = set()
    for blk in sched_blocks:
        for b in blk.get("bundles", ()):
            for op in b.get("ops", ()):
                for r in op.get("out_regs", ()):
                    written.add(int(r))
                meta = inst_meta.get(int(op["inst_id"]), {})
                for key in ("call_target", "call_false_target"):
                    t = meta.get(key)
                    if t and t.get("kind") == "sym" and t["name"] in sub_clobbers:
                        written |= sub_clobbers[t["name"]]
    return written


def _topo_order_subs(subs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order subroutines leaves-first so every callee's clobber set is known before its callers."""
    by_name = {s["name"]: s for s in subs}
    deps: dict[str, set[str]] = {s["name"]: set() for s in subs}
    for s in subs:
        for meta in s["bundle"].get("inst_meta", {}).values():
            for key in ("call_target", "call_false_target"):
                t = meta.get(key)
                if t and t.get("kind") == "sym" and t["name"] in by_name and t["name"] != s["name"]:
                    deps[s["name"]].add(t["name"])
    order: list[str] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def _visit(name: str) -> None:
        if name in visited or name in visiting:
            return
        visiting.add(name)
        for dep in sorted(deps[name]):
            _visit(dep)
        visiting.discard(name)
        visited.add(name)
        order.append(name)

    for s in subs:
        _visit(s["name"])
    return [by_name[n] for n in order]


def _compile_kernel_bundle(
    bundle: dict[str, Any],
    classes: list[Any],
    sub_clobbers: dict[str, set[int]],
    time_limit_s: float = 5.0,
    mode: str = "auto",
    window_time_s: float | None = None,
    random_seed: int | None = 101,
    cpsat_small_blocks: bool = False,
    window_cycles: int = 36,
    overlap_cycles: int = 18,
    max_window_ops: int = 55,
    max_passes: int = 1,
) -> tuple[dict[str, Any], set[int]]:
    patched = _inject_clobbers(bundle, sub_clobbers)
    sched_blocks = cpsat_sched.schedule_kernel_blocks(
        patched["blocks"],
        classes,
        mode=mode,
        time_limit_s=time_limit_s,
        window_time_s=window_time_s,
        random_seed=random_seed,
        cpsat_small_blocks=cpsat_small_blocks,
        window_cycles=window_cycles,
        overlap_cycles=overlap_cycles,
        max_window_ops=max_window_ops,
        max_passes=max_passes,
    )
    for raw_blk, sb in zip(patched["blocks"], sched_blocks):
        if raw_blk.get("insts") and sb.get("status") == "INFEASIBLE":
            diag = {k: v for k, v in sb.items()
                    if k not in ("status", "name", "bundles", "cycles")}
            raise RuntimeError(
                f"scheduler returned INFEASIBLE for block {raw_blk['name']!r}"
                + (f": {diag}" if diag else "")
            )
    inst_meta = {int(k): v for k, v in patched["inst_meta"].items()}
    flag_src_by_dst = {
        int(d["dst_inst"]): int(d["src_inst"])
        for blk in patched.get("blocks", ())
        for d in blk.get("deps", ())
        if d.get("exact_delta") == 0
    }
    emitted = emit_asm.emit_kernel(
        sched_blocks,
        inst_meta,
        prg_base_word=0,
        flag_src_by_dst=flag_src_by_dst,
        sub_clobbers=sub_clobbers,
    )
    written = _compute_written_regs(sched_blocks, inst_meta, sub_clobbers)
    return emitted, written


def link_program(
    prog: dict[str, Any],
    prg_base_word: int = 0,
    time_limit_s: float = 5.0,
    verify_disasm: bool = True,
    mode: str = "auto",
    window_time_s: float | None = None,
    random_seed: int | None = 101,
    cpsat_small_blocks: bool = False,
    window_cycles: int = 36,
    overlap_cycles: int = 18,
    max_window_ops: int = 55,
    max_passes: int = 1,
) -> dict[str, Any]:
    """Schedule, emit, place, and relocate a full multi-section `ExportedProgram`."""
    isa_path = RPR_ROOT / "asm" / "isa.json"
    classes = cpsat_sched.load_certified_classes(isa_path)

    # 1. Compile subroutines leaves-first so exact callee clobber masks propagate to callers,
    #    then compile `main` last with all callee clobber sets known!
    sub_clobbers: dict[str, set[int]] = {}
    sub_emitted: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for sub in _topo_order_subs(prog.get("subs", [])):
        em, clob = _compile_kernel_bundle(
            sub["bundle"], classes, sub_clobbers, time_limit_s=time_limit_s,
            mode=mode, window_time_s=window_time_s, random_seed=random_seed,
            cpsat_small_blocks=cpsat_small_blocks,
            window_cycles=window_cycles, overlap_cycles=overlap_cycles,
            max_window_ops=max_window_ops,
            max_passes=max_passes,
        )
        sub_emitted[sub["name"]] = (sub["placement"], em)
        sub_clobbers[sub["name"]] = clob

    main_emitted, _ = _compile_kernel_bundle(
        prog["main"], classes, sub_clobbers, time_limit_s=time_limit_s,
        mode=mode, window_time_s=window_time_s, random_seed=random_seed,
        cpsat_small_blocks=cpsat_small_blocks,
        window_cycles=window_cycles, overlap_cycles=overlap_cycles,
        max_window_ops=max_window_ops,
        max_passes=max_passes,
    )

    # 2. Group units into ordered sections + explicit `at_hw` items.
    sections: dict[int, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    sections[0].append((prog["name"], main_emitted))
    pinned_hw: list[tuple[int, str, dict[str, Any]]] = []

    for sub in prog.get("subs", []):
        name = sub["name"]
        placement, em = sub_emitted[name]
        kind = placement["kind"]
        if kind == "auto":
            sections[1].append((name, em))
        elif kind == "section":
            sections[int(placement["index"])].append((name, em))
        elif kind == "at_hw":
            pinned_hw.append((int(placement["prg_hw"]), name, em))
        else:
            raise ValueError(f"unknown SubPlacement kind {kind!r} for {name!r}")

    # 3. Lay out sections in order (with `[0x001F, 0x0001]` between sections), then pinned `at_hw`.
    words: list[int] = []
    entries: dict[str, dict[str, Any]] = {}
    pending_calls: list[dict[str, Any]] = []
    poked_relocs: list[dict[str, Any]] = []
    asm_parts: list[str] = []

    def _place(name: str, em: dict[str, Any], section_idx: int | None) -> None:
        off_hw = len(words)
        prg_hw = prg_base_word + off_hw
        words.extend(em["words"])
        entry = {
            "name": name,
            "section": section_idx,
            "offset_hw": off_hw,
            "prg_hw": prg_hw,
            "prg_byte": prg_hw * 2,
            "word_count": len(em["words"]),
        }
        if name in sub_clobbers:
            entry["clobbered_regs"] = sorted(sub_clobbers[name])
        entries[name] = entry
        asm_parts.append(f"; === {name} @ prg_hw=0x{prg_hw:04x} ({len(em['words'])} hw) ===\n{em['asm']}")
        for cr in em.get("call_relocations", []):
            pending_calls.append({
                "caller": name,
                "target": cr["target"],
                "kind": cr["kind"],
                "word_index": off_hw + int(cr["prg_word_offset"]),
                "prg_word_offset": prg_hw + int(cr["prg_word_offset"]),
            })
        for pr in em.get("poked_relocations", []):
            poked_relocs.append({
                **pr,
                "owner": name,
                "prg_word_offset": prg_hw + int(pr["prg_word_offset"]),
            })

    sorted_sec_ids = sorted(sections.keys())
    has_trailing_sections = len(sorted_sec_ids) > 1 or bool(pinned_hw)
    for idx_i, sec_id in enumerate(sorted_sec_ids):
        if idx_i > 0:
            words.extend(BARRIER)
            asm_parts.append("; === 0x001F, 0x0001 section barrier ===\n.words 001f\nnoop\n")
        for name, em in sections[sec_id]:
            _place(name, em, sec_id)
        if sec_id == 0 and has_trailing_sections and words[-2:] != SECTION_HALT:
            # Emit `f7 r7, r0` before `0x001F` so section 0 halts cleanly on silicon
            # (matching stock seg1/seg2/seg4/seg42; falling directly into `0x001F` aborts).
            words.extend(SECTION_HALT)
            asm_parts.append("; === section-0 halt before 0x001F (f7 r7, r0) ===\nf7 r7, r0\n")

    # Place any `AtHw` subroutines in ascending address order (inserting a barrier if none yet).
    if pinned_hw:
        pinned_hw.sort(key=lambda x: x[0])
        if len(sorted_sec_ids) <= 1:
            words.extend(BARRIER)
            asm_parts.append("; === 0x001F, 0x0001 section barrier ===\n.words 001f\nnoop\n")
        for target_hw, name, em in pinned_hw:
            cur_hw = prg_base_word + len(words)
            if cur_hw > target_hw:
                raise RuntimeError(
                    f"subroutine {name!r} pinned at 0x{target_hw:04x}, but stream is already at 0x{cur_hw:04x}"
                )
            pad = target_hw - cur_hw
            if pad:
                words.extend([0x0001] * pad)
                asm_parts.append(f"; === pad {pad} NOPs to 0x{target_hw:04x} ===\n")
            _place(name, em, None)

    # 4. Resolve and patch every symbolic `call` / `jmp_abs` relocation.
    resolved_calls: list[dict[str, Any]] = []
    for cr in pending_calls:
        tgt = cr["target"]
        if tgt not in entries:
            raise RuntimeError(f"unresolved call target {tgt!r} from {cr['caller']!r}")
        tgt_hw = entries[tgt]["prg_hw"] & 0xFFFF
        words[cr["word_index"]] = tgt_hw
        resolved_calls.append({
            "caller": cr["caller"],
            "target": tgt,
            "kind": cr["kind"],
            "prg_word_offset": cr["prg_word_offset"],
            "resolved_prg_hw": tgt_hw,
        })

    # 5. Round-trip verification via `disasm.program`.
    disasm_text = ""
    if verify_disasm:
        table = dsp_isa.Table.load(quarantine="off")
        disasm_text, report = dsp_disasm.program(words, table, prog["name"], synthesize=True)
        if report.get("reassembly", 0) > 0:
            raise RuntimeError(f"linked program failed disasm round-trip: {report}")

    return {
        "schema": "bmc-edsl-linked/v1",
        "name": prog["name"],
        "prg_base": prg_base_word,
        "words": words,
        "word_count": len(words),
        "entries": list(entries.values()),
        "extern_subs": prog.get("extern_subs", []),
        "call_relocations": resolved_calls,
        "poked_relocations": poked_relocs,
        "asm": "\n".join(asm_parts),
        "disasm": disasm_text,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile and link a multi-section bmc_edsl::Program")
    ap.add_argument("--program", type=Path, required=True, help="ExportedProgram JSON")
    ap.add_argument("--prg-base", type=int, default=0, help="0-based PRG halfword base offset")
    ap.add_argument("--time-limit", type=float, default=5.0, help="Per-block CP-SAT time limit (s)")
    ap.add_argument("--mode", choices=("auto", "rolling", "list", "cpsat"), default="auto", help="Scheduler mode")
    ap.add_argument("--window-time", type=float, default=None, help="Per-window time limit for rolling mode (s)")
    ap.add_argument("--seed", type=int, default=101, help="CP-SAT random_seed for rolling/cpsat scheduling (default: 101)")
    ap.add_argument("--cpsat-small-blocks", action="store_true", help="In rolling mode, schedule blocks that fit one window with full CP-SAT (INFEASIBLE falls back to rolling)")
    ap.add_argument("--window-cycles", type=int, default=36, help="Rolling window size (bundles) for the main blocks")
    ap.add_argument("--overlap-cycles", type=int, default=18, help="Rolling window overlap (bundles)")
    ap.add_argument("--max-window-ops", type=int, default=55, help="Rolling window op cap")
    ap.add_argument("--passes", type=int, default=1, help="Max rolling passes (Tier 3)")
    ap.add_argument("--out", type=Path, help="Output linked .asm.json path")
    args = ap.parse_args()

    prog = json.loads(args.program.read_text(encoding="utf-8"))
    linked = link_program(
        prog,
        prg_base_word=args.prg_base,
        time_limit_s=args.time_limit,
        mode=args.mode,
        window_time_s=args.window_time,
        random_seed=args.seed,
        cpsat_small_blocks=args.cpsat_small_blocks,
        window_cycles=args.window_cycles,
        overlap_cycles=args.overlap_cycles,
        max_window_ops=args.max_window_ops,
        max_passes=args.passes,
    )
    payload = json.dumps(linked, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
        print(
            f"linked {linked['name']}: {linked['word_count']} hw, "
            f"{len(linked['entries'])} entries, {len(linked['call_relocations'])} relocs -> {args.out}"
        )
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
