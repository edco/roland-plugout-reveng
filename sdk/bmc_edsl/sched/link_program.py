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


def _compile_kernel_bundle(
    bundle: dict[str, Any],
    classes: list[Any],
    time_limit_s: float = 5.0,
) -> dict[str, Any]:
    sched_blocks = cpsat_sched.schedule_kernel_blocks(
        bundle["blocks"], classes, time_limit_s=time_limit_s
    )
    inst_meta = {int(k): v for k, v in bundle["inst_meta"].items()}
    return emit_asm.emit_kernel(sched_blocks, inst_meta, prg_base_word=0)


def link_program(
    prog: dict[str, Any],
    prg_base_word: int = 0,
    time_limit_s: float = 5.0,
    verify_disasm: bool = True,
) -> dict[str, Any]:
    """Schedule, emit, place, and relocate a full multi-section `ExportedProgram`."""
    isa_path = RPR_ROOT / "asm" / "isa.json"
    classes = cpsat_sched.load_certified_classes(isa_path)

    # 1. Compile main and every subroutine independently (offsets relative to 0).
    main_emitted = _compile_kernel_bundle(prog["main"], classes, time_limit_s=time_limit_s)
    sub_emitted: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for sub in prog.get("subs", []):
        em = _compile_kernel_bundle(sub["bundle"], classes, time_limit_s=time_limit_s)
        sub_emitted[sub["name"]] = (sub["placement"], em)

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
        entries[name] = {
            "name": name,
            "section": section_idx,
            "offset_hw": off_hw,
            "prg_hw": prg_hw,
            "prg_byte": prg_hw * 2,
            "word_count": len(em["words"]),
        }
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
    ap.add_argument("--out", type=Path, help="Output linked .asm.json path")
    args = ap.parse_args()

    prog = json.loads(args.program.read_text(encoding="utf-8"))
    linked = link_program(prog, prg_base_word=args.prg_base, time_limit_s=args.time_limit)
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
