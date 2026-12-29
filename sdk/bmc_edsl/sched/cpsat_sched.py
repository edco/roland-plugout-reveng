#!/usr/bin/env python3
"""
Joint VLIW Class Scheduler + Register Allocator for the Roland BMC DSP.

Three-tier scheduling pipeline:
  Tier 1 (always on inside CP-SAT): ASAP/ALAP window pruning (`es[i]..ls[i]`)
    cutting boolean variables by 5-20x with zero loss of optimality.
  Tier 2 (< 10 ms): Fast critical-path list-scheduler + linear-scan register
    allocator (fallback for huge blocks & initial warm-start for eDSL blocks).
  Tier 3 (blocks > 100 ops): Rolling-Window CP-SAT (Large Neighborhood Search)
    with 50% overlapping ~50-op windows and pinned boundary registers.

Hardware / ISA invariants enforced:
  - Loads certified non-quarantined VLIW classes (`quarantine="off"`) from `isa.json`
  - Parallel read-before-write on r0..r7 via half-open NoOverlap intervals
  - RMW, fixed-reg (`divseed` even-X / register-ABI calls), adjacent-reg (`newton`/SFU)
  - Same-cycle `SetFlags` co-scheduling (`exact_delta == 0`)
  - Exact `cond` `C`-unit count: `max(#true_ops, #false_ops)` per `cc` per cycle
  - Exact slot-array byte reachability including `2 * (n_mac + n_jmp + n_ref)`
    and the byte-7 cap for non-`...r` MAC `C` coefficients
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from ortools.sat.python import cp_model
    HAS_ORTOOLS = True
except ImportError:
    cp_model = None
    HAS_ORTOOLS = False

UNITS = ("A", "B", "M", "T", "C")
# Solo control ops (`jmp_abs`, `ret`) never co-schedule with other instructions.
# `call` and `call_if_else` co-bundle cleanly (DSP5 chan-4 silicon probe 2026-12-27:
# T-unit stores inside `call|cond|st` and `call|call|cond|st` execute unconditionally
# on both cond=F and cond=T; `call_if_else` is restricted to co-bundle with T-unit ops
# only so `call 0xF@0` / `call 0xT@1` stay at 1-based positions 1 and 2).
SOLO_CTRL_MNEMS = frozenset(("jmp_abs", "ret"))

# Formerly penalized 10 mnemonics (`ldf`, `stf`, `f7`, `c2r`/`c3r`, `c0y`/`wp2c0y`)
# off the schedule via blanket disable. Completely cleared 2026-12-28:
# `ldf`/`stf` (mode 0xff) are now modeled with their true hardware semantics
# (10-bit h4..h7-indexed transfers with bit-12 post-increment, Law 27), and all
# other mnemonics are cost-driven by the scheduler with zero blanket disables.
LAYOUT_STABILITY_MNEMONICS: frozenset[str] = frozenset()

# Unit-B sub-pipe collision laws (DSP4 silicon-verified 2026-12-28):
# - Shifter sub-pipe (`b11_8 in {12, 13}`): dual-issue `shl1|shl1` or `shl1|shr1`
#   drops both ops -> at most 1 shifter op per cycle.
# - `bic` sub-pipe (`b11_8 == 14, e_family == 1`): dual-issue `bic|bic` corrupts
#   outputs -> at most 1 `bic` per cycle.
# - `min`/`max`/`abs*` sub-pipe (DSP0/DSP5 2026-12-21): at most 1 per cycle.
# Cross-sub-pipe combinations (`bic|shl1`, `min|shl1`, `f6|shl1`, `f6|min`, `f6|bic`,
# `3x f6`) all PASS on silicon, including inside 3-B (`BBB*`) bundles.
# Live-verified DSP4/DSP0 silicon law (2026-12-28..29, Law 32):
# Unit-B shifters, `cmp`, and `f5` share the same Unit-B sub-pipe: co-issuing
# `cmp | f5` (`0x1B8`, `0x6C8`) or `cmp | shl` (`0x6C8`) silently drops the
# second B-slot op on DSP0 silicon. Cap total <= 1 per cycle.
SHIFTER_MNEMS: frozenset[str] = frozenset(
    ("shl", "shr", "shrn", "frexp", "shl1", "shr1", "shrn1", "frexp1", "cmp", "f5")
)
MINMAX_MNEMS: frozenset[str] = frozenset(
    ("min", "max", "minn", "maxn", "absy", "absx", "absxy", "absxf", "absyf", "absxi", "absxif", "absyi", "absyif", "cmp")
)
# Bump whenever class table / per-cycle hardware constraints change so stage
# cache entries from older scheduler models are never reused.
SCHED_MODEL_VERSION = 10
SFU_MNEMS: frozenset[str] = frozenset(
    ("expsplit", "recipseed", "sqrtsplit", "log2split", "atanhsplit")
)
NUM_REGS = 8


def _ctrl_c_weight(mnemonic: str) -> int:
    # `call_if_else` expands to 3 C-unit words (`00a0`, `00a2`, `cond`) in class 0x1D8 (`CCC`).
    return 3 if mnemonic == "call_if_else" else 1


def _jmp_slot_weight(mnemonic: str) -> int:
    if mnemonic == "call_if_else":
        return 2
    if mnemonic in ("jmp", "call", "jmp_abs"):
        return 1
    return 0
MAX_BODY_WORDS = 31
MAX_REF_SLOTS = 8
MAX_IMM_START_BYTE = 15


# =============================================================================
# 1. ISA Class Loader (Reads `isa.json` Directly, quarantine="off")
# =============================================================================

@dataclass(frozen=True)
class CertifiedClass:
    class_id: int
    class_hex: str
    layout: str
    caps: tuple[int, int, int, int, int]  # (A, B, M, T, C)
    unit_words: int
    allowed_body_lengths: tuple[int, ...]


def load_certified_classes(isa_path: Path) -> list[CertifiedClass]:
    doc = json.loads(isa_path.read_text(encoding="utf-8"))
    classes_raw: dict[str, Any] = doc["classes"]
    out: list[CertifiedClass] = []

    for key, entry in classes_raw.items():
        if key.startswith("$") or not isinstance(entry, dict):
            continue
        if entry.get("quarantine"):
            continue
        layout = entry.get("layout", "")
        status = entry.get("status", "unknown")
        by_len: dict[str, str] = entry.get("status_by_length", {})

        # Only the prefix before the slot array (`N`/`R`/`I`) holds unit slots.
        # Trailing `C` letters inside the slot array (e.g. `0x1E8`: `CTTRRC`) are
        # constant/padding slots, NOT condition/hset/jmp unit slots.
        prefix_end = len(layout)
        for idx, ch in enumerate(layout):
            if ch in ("N", "R", "I"):
                prefix_end = idx
                break
        prefix = layout[:prefix_end]
        a_cnt = prefix.count("A")
        b_cnt = prefix.count("B")
        m_cnt = prefix.count("M")
        n_cnt = layout.count("N")
        t_cnt = prefix.count("T")
        c_cnt = prefix.count("C")
        if m_cnt != n_cnt:
            continue
        # Silicon trap (`core_architecture.md` §4.4, live-confirmed on DSP5):
        # BMC DSP has only 2 A/M pipes; classes with 3+ A/M slots (`AAA*`,
        # `MAA*`, `MMA*`, `MMM*`, e.g. `0x56c` `AAACCTT`, `0x240` `AAAC`,
        # `0x2C8` `MAAC`) corrupt/drop compute ops on silicon.
        # Classes with `a_cnt + m_cnt <= 2` and up to 3 B slots (`BBB`, `AABBBTTT`,
        # `MMBBBTTT`) or `2A/2M + B + C` (`AABC`, `AABBC`, `AABCTR`, `AABCTTT`,
        # `AABCTTTT`, `MMBCTTT`, including `hset` in C) all PASS on DSP4 silicon
        # (2026-12-28) once Unit-B sub-pipe caps (<=1 shifter, <=1 bic, <=1 minmax)
        # are enforced.
        if a_cnt + m_cnt >= 3:
            continue
        # Live-verified DSP0 silicon trap (2026-12-29): `0x6C8` (`BBTTTRR`, legacy
        # 2026-10-20 entry) silently drops Unit-B slot 2 (`f5` and `shl` in `b04_svf_stereo`).
        if int(key, 16) == 0x6C8:
            continue

        unit_words = a_cnt + b_cnt + 2 * m_cnt + t_cnt + c_cnt
        has_cert = status in ("exact", "measured") or any(
            st in ("exact", "measured") for st in by_len.values()
        )
        if not has_cert:
            continue
        # Silicon-verified class-ROM law (168/168, `isa.synthesize_class`): the 5-bit length
        # nibble is orthogonal to the class ID, so any certified class supports `unit_words..31`.
        lens = [0] if layout == "" else list(range(unit_words, MAX_BODY_WORDS + 1))

        out.append(
            CertifiedClass(
                class_id=int(key, 16),
                class_hex=key,
                layout=layout,
                caps=(a_cnt, b_cnt, m_cnt, t_cnt, c_cnt),
                unit_words=unit_words,
                allowed_body_lengths=tuple(lens),
            )
        )

    out.sort(key=lambda c: (c.unit_words, c.class_id))
    return out


# =============================================================================
# 2. Scheduler Input Schema (Exported per Basic Block from Rust `sched_export.rs`)
# =============================================================================

@dataclass(frozen=True)
class Candidate:
    """One certified ISA encoding choice for an IR instruction."""
    mnemonic: str
    unit: str  # "A", "B", "M", "T", "C", or "NONE" (for Nop)
    uses_ref: bool = False
    imm_byte_sizes: tuple[int, ...] = ()
    latency: int = 0
    rmw_pairs: tuple[tuple[int, int], ...] = ()
    fixed_regs: tuple[tuple[int, tuple[int, ...]], ...] = ()
    adj_regs: tuple[tuple[int, int, int], ...] = ()
    # Bridge `emit_forbidden` law (e.g. DSP5 `add3`): legal packing option,
    # never a legal pick. See `_forbidden_mnemonics` repair in the block loop.
    forbidden: bool = False
    # `f6` shadow-bank Y selector (law 25): 0=PUSH, 1=POP, 2=SWAP,
    # 3..f non-stack / opaque. `None` = not an `f6` candidate, OR an `f6`
    # from a legacy prog.json exported before the field existed - the
    # latter makes `match_shadow_pairs` fall back to the pre-2026-12-26
    # shape heuristic (with a one-time stderr warning per block).
    f6_y: int | None = None


@dataclass(frozen=True)
class InstNode:
    inst_id: int
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    candidates: tuple[Candidate, ...]
    cond_cc: int | None = None
    cond_negate: bool = False
    mem_bank: int | None = None
    mem_is_write: bool = False
    mul_units: int = 0
    origin_bundle: int | None = None
    origin_regs: dict[int, int] = field(default_factory=dict)
    clobber_regs: tuple[int, ...] = ()


@dataclass(frozen=True)
class DepEdge:
    src_inst: int
    dst_inst: int
    min_delta: int = 1
    exact_delta: int | None = None
    # Stereo co-locate pins: preference (objective reward), not a constraint.
    soft: bool = False


@dataclass
class BlockProblem:
    name: str
    num_values: int
    insts: list[InstNode]
    deps: list[DepEdge] = field(default_factory=list)
    live_in: list[int] = field(default_factory=list)
    live_out: list[int] = field(default_factory=list)
    pinned_regs: dict[int, int] = field(default_factory=dict)
    forbidden_regs: list[int] = field(default_factory=list)
    stock_cycles: int | None = None
    # Real ops fill the bundle after a control op's delay slot (see
    # `BlockProblemJson.fill_delay_slots`); passed through to the schedule so
    # `emit_asm` suppresses the synthesized delay-slot NOP.
    fill_delay_slots: bool = False
    # Callee-clobbered registers from a `call`/`call_if_else` in the bundle
    # immediately preceding cycle 0 of this stage/window (Law 31: cycle 0 is
    # PC+1, so any write to these registers at cycle 0 is overwritten by the
    # callee).
    entry_clobbers: tuple[int, ...] = ()
    # Cross-block SSA block-parameter bindings `(arg_val_id, target_param_val_id)`.
    param_binds: tuple[tuple[int, int], ...] = ()
    # Rolling-window cross-boundary min-cycle / tail-margin constraints:
    # `min_start[inst_id]`: earliest legal local cycle (for incoming `min_delta >= 2` / latency > 0).
    # `tail_margin[inst_id]`: required gap before `makespan` (for outgoing `min_delta >= 2` / latency > 0).
    min_start: dict[int, int] = field(default_factory=dict)
    tail_margin: dict[int, int] = field(default_factory=dict)


def parse_block_problem(raw: dict[str, Any]) -> BlockProblem:
    insts = []
    for item in raw["insts"]:
        cands = tuple(
            Candidate(
                mnemonic=c["mnemonic"],
                unit=c["unit"],
                uses_ref=bool(c.get("uses_ref", False)),
                imm_byte_sizes=tuple(c.get("imm_byte_sizes", ())),
                latency=int(c.get("latency", 0)),
                rmw_pairs=tuple((p[0], p[1]) for p in c.get("rmw_pairs", ())),
                fixed_regs=tuple((f[0], tuple(f[1])) for f in c.get("fixed_regs", ())),
                adj_regs=tuple((a[0], a[1], a[2]) for a in c.get("adj_regs", ())),
                forbidden=bool(c.get("forbidden", False)),
                f6_y=(int(c["f6_y"]) if c.get("f6_y") is not None else None),
            )
            for c in item["candidates"]
        )
        insts.append(
            InstNode(
                inst_id=int(item["inst_id"]),
                inputs=tuple(item.get("inputs", ())),
                outputs=tuple(item.get("outputs", ())),
                candidates=cands,
                cond_cc=item.get("cond_cc"),
                cond_negate=bool(item.get("cond_negate", False)),
                mem_bank=item.get("mem_bank"),
                mem_is_write=bool(item.get("mem_is_write", False)),
                mul_units=int(item.get("mul_units", 0)),
                origin_bundle=item.get("origin_bundle"),
                origin_regs={int(k): int(v) for k, v in item.get("origin_regs", {}).items()},
                clobber_regs=tuple(int(r) for r in item.get("clobber_regs", ())),
            )
        )
    deps = [
        DepEdge(
            src_inst=int(d["src_inst"]),
            dst_inst=int(d["dst_inst"]),
            min_delta=int(d.get("min_delta", 1)),
            exact_delta=d.get("exact_delta"),
            soft=bool(d.get("soft", False)),
        )
        for d in raw.get("deps", ())
    ]
    prob = BlockProblem(
        name=raw["name"],
        num_values=int(raw["num_values"]),
        insts=insts,
        deps=deps,
        live_in=[int(v) for v in raw.get("live_in", ())],
        live_out=[int(v) for v in raw.get("live_out", ())],
        pinned_regs={int(k): int(v) for k, v in raw.get("pinned_regs", {}).items()},
        forbidden_regs=[int(r) for r in raw.get("forbidden_regs", ())],
        stock_cycles=raw.get("stock_cycles"),
        fill_delay_slots=bool(raw.get("fill_delay_slots", False)),
        param_binds=tuple((int(p[0]), int(p[1])) for p in raw.get("param_binds", ())),
    )
    # Fail fast on broken f6 shadow windows (self-consuming op, predicated
    # window node): see `match_shadow_pairs`.
    match_shadow_pairs(prob)
    return prob


# =============================================================================
# 2b. f6 Hardware Shadow Stack: Per-Register LIFO Law (law 25, probes v25-v28)
# =============================================================================

# [measured 2026-12-28, DSP4 silicon across r0/r1/r3/r7] Exact hardware depth is 3:
# each register has a 3-entry saturating shift-register LIFO `[S0, S1, S2]`
# (PUSH drops oldest S2 on overflow; POP clamps/repeats S2 on underflow).
MAX_F6_DEPTH = 3


class ShadowPairingError(ValueError):
    """Producer bug: an `f6` PUSH/POP does not form a strict 1:1 shadow-token pair."""


@dataclass(frozen=True)
class ShadowPair:
    """One SAVE..POP hardware window: PUSH node, POP node, and token value."""
    push_idx: int
    pop_idx: int
    token: int


# One legacy-f6 warning per block: match_shadow_pairs runs several times per
# problem (parse, CP-SAT constraints, post-check); the block identity key is
# (name, inst ids), stable across those calls.
_LEGACY_F6_WARNED: set[tuple] = set()


def match_shadow_pairs(
    prob: BlockProblem,
    allow_boundary_splits: bool = False,
) -> list[ShadowPair]:
    """
    Pair this block's `f6` nodes into per-register LIFO stack windows using
    the candidate's explicit `f6_y` selector (law 25): a window is a token
    value PRODUCED by one PUSH (`f6_y == 0`) node and CONSUMED by exactly one
    POP (`f6_y == 1`) node. Rules (relink-1 lesson: a broken window is a
    producer bug, never something the scheduler papers over):
      * Y=0 (PUSH): its token must have EXACTLY ONE Y=1 consumer in the
        block. Zero Y=1 consumers - even when the token feeds ordinary ops -
        or >= 2 raise ShadowPairingError (unpaired PUSH drains the hardware
        stack; the corpus h-advance/WS-A census class pairs 1:1 at lift time,
        lift.rs bundle-scope shadow model, seg42 intra-sample pairs).
      * Y=1 (POP): its input token must be produced in-block by exactly one
        Y=0 f6 node. A non-f6 producer (e.g. `mov`) or a missing producer
        (cross-block live_in token) raises ShadowPairingError.
      * `allow_boundary_splits` (rolling-window carves ONLY, 2026-12-26 K-sweep
        regression: shadow windows span >90 IR insts, rolling windows slice
        ~11, so a carve legitimately holds one endpoint of a pair): a PUSH
        with 0 Y=1 consumers passes through iff its token is in
        `prob.live_out` (the POP lives in a later window), and a POP with no
        in-slice producer passes through iff its token is in
        `prob.live_in` (the PUSH lived in an earlier window). Any other
        mismatch - 0-consumer PUSH token NOT in live_out, >= 2 POP consumers,
        POP fed by an in-slice non-f6 def - still raises. Full-block parses
        keep the strict default (unpaired PUSH/POP = producer bug).
      * Y=2 (SWAP): EXCLUDED from the Y=1 consumer counts, so the law25
        SAVE+POP+SWAP shape (one Y=0, one Y=1, one Y=2 on one token) forms a
        valid window. SWAP mutates BOTH rD and top-of-stack (not a pure
        consumer), and its ordering relative to the (p_i, q_i) window is NOT
        yet constrained - Y=2 LIFO ordering is open law work, out of scope.
      * Y=3..f: pass-through (non-stack / opaque spellings: Y=b writes 0.0
        [unexplained]; Y=c..f is (rD + h(Y-8)) mod 512; only Y=3,4,6,7 are
        proven inert on rD and the stack). Neither producer nor window
        consumer; no error.
      * f6_y is None on an `f6` candidate (legacy prog.json exported before
        the field): warn once per block on stderr and fall back to the
        pre-2026-12-26 SHAPE heuristic below (multi-reader slots pass
        through unconstrained) so byte-stable relinks of old exports hold.
    Structural rejections on every Y=0/Y=1 node (any position in
    `candidates`), legacy path: window endpoints only:
      * a node consuming its own token (self-consuming f6 op = producer bug);
      * predicated (`cond`) nodes: cpsat_sched has no measured law, and an
        asymmetric PUSH-skipped/POP-executed window drains the stack out of
        order;
      * multi-candidate instructions (f6 must be one fixed B-unit encoding).
    The register tie `reg(p_i) == reg(q_i)` is structural, not scheduled: the
    f6 candidates' `rmw_pairs` chain `reg(v@PUSH) == reg(token) == reg(dst@POP)`
    via the rmw binding `model.Add(reg_var[out_v] == reg_var[in_v])` (section D
    below) and the `_linear_scan_regalloc` rmw union-find, so both endpoints of
    a window share ONE register variable = the physical stack slot (law 25:
    slot = register number, no base register, law 30 P1a/P1h).
    """
    f6_idx = [i for i, inst in enumerate(prob.insts)
              if any(c.mnemonic == "f6" for c in inst.candidates)]
    if not f6_idx:
        return []
    producers: dict[int, int] = {}
    for i in f6_idx:
        for v in prob.insts[i].outputs:
            producers[v] = i
    consumers: dict[int, list[int]] = defaultdict(list)
    for i in f6_idx:
        for v in prob.insts[i].inputs:
            if v in producers:
                consumers[v].append(i)

    def ys(i: int) -> set[int]:
        return {c.f6_y for c in prob.insts[i].candidates
                if c.mnemonic == "f6" and c.f6_y is not None}

    def role_name(i: int) -> str:
        return "PUSH" if 0 in ys(i) and 1 not in ys(i) else (
            "POP" if 1 in ys(i) and 0 not in ys(i) else "PUSH/POP")

    def check_node(idx: int) -> None:
        inst = prob.insts[idx]
        if inst.cond_cc is not None:
            raise ShadowPairingError(
                f"block {prob.name}: predicated f6 {role_name(idx)} inst_id={inst.inst_id} "
                f"(cond_cc={inst.cond_cc}): asymmetric predication drains/refills "
                f"the per-register hardware stack out of order; no measured law"
            )
        if len(inst.candidates) != 1:
            raise ShadowPairingError(
                f"block {prob.name}: f6 {role_name(idx)} inst_id={inst.inst_id} has "
                f"{len(inst.candidates)} candidates; f6 must be one fixed B-unit encoding"
            )

    def is_role(i: int, y: int) -> bool:
        # Any-position check: a Y=0/1 f6 candidate among MANY candidates is
        # still a stack op (the len(candidates)==1 law below rejects it).
        return any(c.mnemonic == "f6" and c.f6_y == y for c in prob.insts[i].candidates)

    pairs: list[ShadowPair] = []

    if any(not ys(i) for i in f6_idx):
        # Legacy prog.json: an f6 candidate carries no f6_y. Warn once per
        # block, fall back to the shape heuristic.
        key = (prob.name, tuple(inst.inst_id for inst in prob.insts))
        if key not in _LEGACY_F6_WARNED:
            _LEGACY_F6_WARNED.add(key)
            print(f"cpsat_sched: block {prob.name}: f6 candidates carry no "
                  f"f6_y (legacy prog.json): pairing falls back to the "
                  f"pre-2026-12-26 shape heuristic; re-export to enforce "
                  f"strict PUSH/POP pairing", file=sys.stderr)
        for tok in sorted(producers):
            f6_cons = sorted(set(consumers.get(tok, ())))
            if not f6_cons:
                # Plain (non-window) f6 op: output feeds ordinary ops - the
                # stock corpus encoding family; not a shadow window.
                continue
            push_i = producers[tok]
            if len(f6_cons) > 1:
                # Shape-only: cannot tell POP (Y=1) from SWAP (Y=2) readers;
                # pass through unconstrained (law25 save+pop+peek pin).
                continue
            pop_i = f6_cons[0]
            if pop_i == push_i:
                raise ShadowPairingError(
                    f"block {prob.name}: f6 inst {prob.insts[push_i].inst_id} "
                    f"consumes its own token {tok}"
                )
            pairs.append(ShadowPair(push_idx=push_i, pop_idx=pop_i, token=tok))
        for p in pairs:
            for idx in (p.push_idx, p.pop_idx):
                check_node(idx)
        pairs.sort(key=lambda p: p.push_idx)
        return pairs

    # Y-aware (strict): structural checks on EVERY Y=0/1 node first, so a
    # multi-candidate or predicated stack op is rejected even when unpaired.
    for i in f6_idx:
        if is_role(i, 0) or is_role(i, 1):
            check_node(i)
    # POP side: every Y=1 node's input token needs an in-block Y=0 producer.
    def_map = {v: idx for idx, inst in enumerate(prob.insts) for v in inst.outputs}
    for i in f6_idx:
        if not is_role(i, 1):
            continue
        for tok in prob.insts[i].inputs:
            src = producers.get(tok)
            if src is None:
                owner = def_map.get(tok)
                if (allow_boundary_splits and owner is None
                        and tok in prob.live_in):
                    # Boundary split: the PUSH lives in an earlier rolling
                    # window; the token arrives as live_in. Pass through.
                    continue
                detail = (f"produced by non-f6 inst_id={prob.insts[owner].inst_id}"
                          if owner is not None else "no in-block producer (live_in?)")
                raise ShadowPairingError(
                    f"block {prob.name}: f6 POP inst_id={prob.insts[i].inst_id} "
                    f"consumes token {tok} {detail}: a POP without a PUSH producer "
                    f"reads an unpaired shadow slot"
                )
            if not is_role(src, 0):
                raise ShadowPairingError(
                    f"block {prob.name}: f6 POP inst_id={prob.insts[i].inst_id} "
                    f"consumes token {tok} produced by f6 inst_id="
                    f"{prob.insts[src].inst_id} with Y={sorted(ys(src))}, not Y=0 PUSH"
                )
    # PUSH side: every Y=0 node's output token needs EXACTLY ONE Y=1 consumer
    # (Y=2 SWAP readers are excluded from the count: law25 shape stays legal).
    for i in f6_idx:
        if not is_role(i, 0):
            continue
        for tok in prob.insts[i].outputs:
            pops = sorted({j for j in consumers.get(tok, ()) if is_role(j, 1)})
            if not pops:
                if allow_boundary_splits and tok in prob.live_out:
                    # Boundary split: the POP lives in a later rolling window;
                    # the token leaves the slice as live_out. Pass through.
                    continue
                raise ShadowPairingError(
                    f"block {prob.name}: f6 PUSH inst_id={prob.insts[i].inst_id} "
                    f"token {tok} has NO Y=1 POP consumer: an unpaired PUSH drains "
                    f"the per-register stack across loads (stacks persist)"
                )
            if len(pops) > 1:
                raise ShadowPairingError(
                    f"block {prob.name}: f6 PUSH inst_id={prob.insts[i].inst_id} "
                    f"token {tok} has {len(pops)} Y=1 POP consumers "
                    f"{[prob.insts[j].inst_id for j in pops]}: one PUSH, one POP"
                )
            pop_i = pops[0]
            if pop_i == i:
                raise ShadowPairingError(
                    f"block {prob.name}: f6 inst {prob.insts[i].inst_id} "
                    f"consumes its own token {tok}"
                )
            pairs.append(ShadowPair(push_idx=i, pop_idx=pop_i, token=tok))
    pairs.sort(key=lambda p: p.push_idx)
    return pairs


def _f6_window_law_ok(windows: list[tuple[int, int, int]]) -> str | None:
    """
    Per-register f6 LIFO law over shadow windows (push_cycle, pop_cycle, token)
    on ONE physical register: windows pairwise laminar (no ABAB crossing, no
    shared endpoint cycle - all comparisons strict) and each window enclosed
    by at most MAX_F6_DEPTH - 1 others. The single predicate shared by
    `_shadow_schedule_violation` (built-schedule post-check) and
    `_linear_scan_regalloc` (Tier-2 greedy register assignment); the CP-SAT
    model enforces the same law natively (`_add_shadow_lifo_constraints`).
    Returns a violation message, or None when the windows honour the law.
    """
    for a in range(len(windows)):
        for b in range(a + 1, len(windows)):
            (pa, qa, ta), (pb, qb, tb) = windows[a], windows[b]
            laminar = qa < pb or qb < pa or (pa < pb and qb < qa) or (pb < pa and qa < qb)
            if not laminar:
                return (
                    f"windows {ta}/[{pa},{qa}] and {tb}/[{pb},{qb}] "
                    f"cross or share an endpoint cycle"
                )
    for pa, qa, ta in windows:
        depth = sum(1 for pb, qb, _tb in windows if pb < pa and qa < qb)
        if depth > MAX_F6_DEPTH - 1:
            return f"window {ta} nested {depth} deep > MAX_F6_DEPTH-1 = {MAX_F6_DEPTH - 1}"
    return None


def _shadow_schedule_violation(
    prob: BlockProblem,
    bundles_out: list[dict[str, Any]],
    solved_regs: dict[int, int],
    allow_boundary_splits: bool = False,
) -> str | None:
    """
    Check a BUILT schedule against the per-register f6 LIFO law (the CP-SAT
    model constrains it natively; this post-check covers every non-CP-SAT
    producer: Tier-2 list schedule, in-order fallback, and the `mode=list`
    path, so no fallback can emit a schedule that drops the law).
    Returns a violation message, or None when the schedule honours the law.
    """
    pairs = match_shadow_pairs(prob, allow_boundary_splits)
    if len(pairs) <= 1:
        return None
    cyc: dict[int, int] = {}
    for b in bundles_out:
        for o in b["ops"]:
            cyc[o["inst_id"]] = b["cycle"]
    by_reg: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for p in pairs:
        tp = cyc.get(prob.insts[p.push_idx].inst_id)
        tq = cyc.get(prob.insts[p.pop_idx].inst_id)
        if tp is None or tq is None:
            return f"f6 pair token {p.token}: PUSH or POP not scheduled"
        if tq < tp:
            return f"f6 pair token {p.token}: POP at cycle {tq} before PUSH at {tp}"
        by_reg[solved_regs[p.token]].append((tp, tq, p.token))
    for reg, ivals in sorted(by_reg.items()):
        msg = _f6_window_law_ok(ivals)
        if msg:
            return f"f6 LIFO law: register {reg} {msg}"
    return None


def _add_shadow_lifo_constraints(
    model: cp_model.CpModel,
    prob: BlockProblem,
    cycle: list[cp_model.IntVar],
    reg_var: dict[int, cp_model.IntVar],
    allow_boundary_splits: bool = False,
) -> None:
    """
    Per-register f6 shadow-stack law in the CP-SAT model (zero overhead for
    <= 1 window): for every pair of windows i, j, with t[] bundle cycles and
    r[] = reg(token) (the physical slot, tied to both endpoints via rmw),
    EXACTLY ONE legal LIFO arrangement holds iff r[i] == r[j]:
      i_before_j: t[q_i] + 1 <= t[p_j]                (strict serial)
      j_before_i: t[q_j] + 1 <= t[p_i]
      j_in_i:     t[p_i] + 1 <= t[p_j] and t[q_j] + 1 <= t[q_i]   (nesting)
      i_in_j:     t[p_j] + 1 <= t[p_i] and t[q_i] + 1 <= t[q_j]
    The strict `+ 1` forbids coincident endpoints on one register (same-cycle
    PUSH/PUSH, POP/POP, POP/PUSH: an in-bundle POP of a slot PUSHed in the
    same bundle is the measured empty-slot no-write; same-cycle stack ops on
    one slot have no measured ordering law). The mode-sum EQUALS the
    same-register reification, so all four modes are forced to 0 whenever
    r[i] != r[j]: distinct registers are independent stacks (free). Crossing
    intervals (p_i < p_j < q_i < q_j) satisfy no mode -> infeasible.
    Depth cap: each window is enclosed by at most MAX_F6_DEPTH - 1 others
    (nesting modes are 0 across registers, so summing them is register-safe).
    """
    pairs = match_shadow_pairs(prob, allow_boundary_splits)
    n = len(pairs)
    if n <= 1:
        return

    def reify_le(name: str, lhs, rhs) -> cp_model.IntVar:
        lit = model.NewBoolVar(name)
        model.Add(lhs <= rhs).OnlyEnforceIf(lit)
        model.Add(lhs > rhs).OnlyEnforceIf(lit.Not())
        return lit

    enclose: list[list[cp_model.IntVar]] = [[] for _ in range(n)]
    for a in range(n):
        pa, qa, ta = pairs[a].push_idx, pairs[a].pop_idx, pairs[a].token
        for b in range(a + 1, n):
            pb, qb, tb = pairs[b].push_idx, pairs[b].pop_idx, pairs[b].token
            same = model.NewBoolVar(f"f6same_{a}_{b}")
            model.Add(reg_var[ta] == reg_var[tb]).OnlyEnforceIf(same)
            model.Add(reg_var[ta] != reg_var[tb]).OnlyEnforceIf(same.Not())
            a_before_b = reify_le(f"f6_ab_{a}_{b}", cycle[qa] + 1, cycle[pb])
            b_before_a = reify_le(f"f6_ba_{a}_{b}", cycle[qb] + 1, cycle[pa])
            c1 = reify_le(f"f6_bina1_{a}_{b}", cycle[pa] + 1, cycle[pb])
            c2 = reify_le(f"f6_bina2_{a}_{b}", cycle[qb] + 1, cycle[qa])
            b_in_a = model.NewBoolVar(f"f6_bina_{a}_{b}")
            model.AddBoolAnd([c1, c2]).OnlyEnforceIf(b_in_a)
            model.AddBoolOr([c1.Not(), c2.Not()]).OnlyEnforceIf(b_in_a.Not())
            d1 = reify_le(f"f6_ainb1_{a}_{b}", cycle[pb] + 1, cycle[pa])
            d2 = reify_le(f"f6_ainb2_{a}_{b}", cycle[qa] + 1, cycle[qb])
            a_in_b = model.NewBoolVar(f"f6_ainb_{a}_{b}")
            model.AddBoolAnd([d1, d2]).OnlyEnforceIf(a_in_b)
            model.AddBoolOr([d1.Not(), d2.Not()]).OnlyEnforceIf(a_in_b.Not())
            model.Add(a_before_b + b_before_a + b_in_a + a_in_b == same)
            enclose[a].append(a_in_b)
            enclose[b].append(b_in_a)
    for i in range(n):
        if enclose[i]:
            model.Add(sum(enclose[i]) <= MAX_F6_DEPTH - 1)


def _cand_is_non_r_mac_c(cand: Candidate) -> bool:
    """True if this MAC candidate carries an immediate C coefficient that must start at byte <= 7."""
    return (
        cand.unit == "M"
        and not cand.mnemonic.endswith("r")
        and "c" in cand.mnemonic
        and bool(cand.imm_byte_sizes)
    )


# =============================================================================
# 3. ASAP / ALAP Bounds (Tier 1 Window Pruning)
# =============================================================================

def compute_asap_alap(
    prob: BlockProblem,
    horizon: int,
) -> tuple[list[int], list[int]]:
    """
    Compute exact earliest (`es[i]`) and latest (`ls[i]`) cycle bounds for every
    instruction `i` via Bellman-Ford / fixed-point propagation over SSA RAW edges
    and `prob.deps` (including `exact_delta == 0` co-scheduling edges).
    """
    n = len(prob.insts)
    id_to_idx = {inst.inst_id: idx for idx, inst in enumerate(prob.insts)}
    val_def: dict[int, int] = {}
    for i, inst in enumerate(prob.insts):
        for v in inst.outputs:
            val_def[v] = i

    # Directed constraints: cycle[dst] >= cycle[src] + delta
    edges: list[tuple[int, int, int]] = []
    for i, inst in enumerate(prob.insts):
        min_lat = min(c.latency for c in inst.candidates)
        for v in inst.inputs:
            if v in val_def:
                d = val_def[v]
                d_min_lat = min(c.latency for c in prob.insts[d].candidates)
                # Law 15 REVISION (seg 1458 cert, DSP5): mul|mul bundles read
                # PRE-BUNDLE registers (packed chain produced 0x200A=0.25 =
                # old-input product on silicon); full separation everywhere.
                edges.append((d, i, 1 + d_min_lat))
    for dep in prob.deps:
        s = id_to_idx[dep.src_inst]
        d = id_to_idx[dep.dst_inst]
        if dep.exact_delta is not None and not dep.soft:
            edges.append((s, d, dep.exact_delta))
            edges.append((d, s, -dep.exact_delta))
        elif not dep.soft:
            edges.append((s, d, dep.min_delta))

    es = [0] * n
    ls = [horizon - 1] * n
    for _ in range(n + 2):
        changed = False
        for s, d, w in edges:
            if es[d] < es[s] + w:
                es[d] = es[s] + w
                changed = True
            if ls[s] > ls[d] - w:
                ls[s] = ls[d] - w
                changed = True
        if not changed:
            break

    # Clamp defensively in case horizon is tight; CP-SAT will report INFEASIBLE if es > ls.
    es = [max(0, e) for e in es]
    ls = [min(horizon - 1, l) for l in ls]
    return es, ls


# =============================================================================
# 4. Tier 2: Fast Heuristic List-Scheduler + Linear-Scan Register Allocator
# =============================================================================

def _find_class_for_bundle(
    classes: list[CertifiedClass],
    unit_counts: list[int],
    n_mac: int,
    n_jmp: int,
    n_ref: int,
    imm_bytes: int,
    max_imm: int,
    n_non_r_mac_c: int,
) -> tuple[CertifiedClass, int] | None:
    slot_words = n_mac + n_jmp + n_ref
    if imm_bytes > 0 and (2 * slot_words + imm_bytes - max_imm > MAX_IMM_START_BYTE):
        return None
    if n_non_r_mac_c > 1 or (n_non_r_mac_c == 1 and 2 * slot_words > 7):
        return None
    imm_words = (imm_bytes + 1) // 2
    for cls in classes:
        if all(unit_counts[u] == cls.caps[u] for u in range(5)):
            blen = cls.unit_words + n_ref + n_jmp + imm_words
            if blen in cls.allowed_body_lengths:
                return cls, blen
    return None


def _bank_port_cap(bank: int, is_write: bool) -> int:
    """Silicon-verified per-cycle port cap per bank/direction.
    - Bank 4 (MXM, 8000..9FFF): <= 1 read and <= 1 write/cycle (live-verified DSP2; 1R+1W allowed)
    - Bank 5 (DPC, A000..BFFF): <= 1 read and <= 1 write/cycle (2+ stores drop both; operation_uses.md)
    - Other banks (0/1/2/3/6): <= 2 reads and <= 2 writes/cycle
    """
    if bank in (4, 5):
        return 1
    return 2


def list_schedule_block(
    prob: BlockProblem,
    classes: list[CertifiedClass],
    _list_mode_override: str | None = None,
) -> dict[str, Any]:
    """
    Fast (< 10 ms) critical-path list scheduler + furthest-next-use register
    allocator. Produces a valid schedule JSON usable standalone (`--mode list`)
    or as the warm-start / initial solution for Tier 3 rolling-window CP-SAT.
    """
    if _list_mode_override is None and _env_str("CPSAT_LIST_MODE", "stereo") == "auto":
        r_st = list_schedule_block(prob, classes, _list_mode_override="stereo")
        r_og = list_schedule_block(prob, classes, _list_mode_override="orig")
        def _rank(r: dict[str, Any]) -> tuple[int, int, int]:
            ok = 0 if r.get("status") in ("OPTIMAL", "FEASIBLE") else 1
            return (ok, r.get("cycles") if r.get("cycles") is not None else 10**9, r.get("total_words", 10**9))
        return r_og if _rank(r_og) < _rank(r_st) else r_st
    n = len(prob.insts)
    if n == 0:
        return {"name": prob.name, "status": "FEASIBLE", "cycles": 0, "total_words": 0, "bundles": [], "value_regs": {}}

    id_to_idx = {inst.inst_id: idx for idx, inst in enumerate(prob.insts)}
    val_def: dict[int, int] = {}
    val_uses: dict[int, list[int]] = defaultdict(list)
    for i, inst in enumerate(prob.insts):
        for v in inst.outputs:
            val_def[v] = i
        for v in inst.inputs:
            val_uses[v].append(i)

    # Pick default candidate preferring non-RMW (avoids unnecessary linear-scan RMW clashes),
    # then lowest latency and smallest immediate footprint.
    chosen_cand = [
        min(
            range(len(inst.candidates)),
            key=lambda k: (
                len(inst.candidates[k].rmw_pairs),
                inst.candidates[k].latency,
                sum(inst.candidates[k].imm_byte_sizes),
            ),
        )
        for inst in prob.insts
    ]

    # Build dependency graph (grouping exact_delta==0 co-scheduled ops, e.g. Cmp + SetFlags).
    preds: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    succs: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    same_cycle_group: dict[int, list[int]] = defaultdict(list)
    same_cycle_rep: dict[int, int] = {}

    # Law 15 REVISION (seg 1458 cert, DSP5): mul|mul bundles read PRE-BUNDLE
    # registers (packed chain gave 0x200A = 0.25 = old-input product on silicon;
    # probe P3 `1503 1402 0442` is a parallel pair, not a RAW chain), so RAW
    # keeps full +1+lat separation.
    for i, inst in enumerate(prob.insts):
        for v in inst.inputs:
            if v in val_def:
                d = val_def[v]
                lat = 1 + prob.insts[d].candidates[chosen_cand[d]].latency
                preds[i].append((d, lat))
                succs[d].append((i, lat))

    # Collect soft exact_delta==0 StereoSig co-location hints (2,218 edges on k42).
    stereo_partners: dict[int, list[int]] = defaultdict(list)
    for dep in prob.deps:
        s = id_to_idx[dep.src_inst]
        d = id_to_idx[dep.dst_inst]
        if dep.exact_delta == 0 and not dep.soft:
            same_cycle_group[s].append(d)
            same_cycle_rep[d] = s
        elif dep.soft:
            if dep.exact_delta == 0:
                stereo_partners[s].append(d)
                stereo_partners[d].append(s)
            continue
        else:
            delta = dep.exact_delta if dep.exact_delta is not None else dep.min_delta
            preds[d].append((s, delta))
            succs[s].append((d, delta))

    # Critical-path backward height for priority ordering.
    height = [0] * n
    for _ in range(n):
        changed = False
        for u in range(n):
            for v, w in succs[u]:
                if height[u] < height[v] + w:
                    height[u] = height[v] + w
                    changed = True
        if not changed:
            break

    # Register-pressure-aware greedy cycle-by-cycle packing.
    # Track remaining unscheduled uses per value so we never blow past `NUM_REGS` live regs.
    rem_uses: dict[int, int] = defaultdict(int)
    for v in prob.live_out:
        rem_uses[v] += 1
    for i, inst in enumerate(prob.insts):
        for v in set(inst.inputs):
            rem_uses[v] += 1
    live_vals: set[int] = set(prob.live_in)

    def _delta_live(group_members: list[int], cur_live: set[int], cur_rem: dict[int, int]) -> tuple[int, int]:
        """Return (peak_live_after_outputs, net_delta) if `group_members` issue this cycle."""
        freed = 0
        seen_in: set[int] = set()
        for m in group_members:
            for v in set(prob.insts[m].inputs):
                if v in cur_live and v not in seen_in and cur_rem[v] <= 1:
                    freed += 1
                    seen_in.add(v)
        added = sum(len(prob.insts[m].outputs) for m in group_members)
        # Read-before-write: outputs can reuse registers freed by last-use inputs in the same cycle!
        after = len(cur_live) - freed + added
        return after, added - freed

    sched_cycle: list[int] = [-1] * n
    unscheduled = {i for i in range(n) if i not in same_cycle_rep}
    t = 0
    bundles_ops: list[tuple[CertifiedClass, int, list[int]]] = []

    while unscheduled:
        ready = []
        for i in unscheduled:
            group_members = [i] + same_cycle_group.get(i, [])
            ok = True
            for m in group_members:
                for p, w in preds[m]:
                    if p in group_members:
                        continue
                    if sched_cycle[p] < 0 or sched_cycle[p] + w > t:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                ready.append(i)

        # When register pressure is high, prioritize ops that free registers; otherwise critical path.
        # Speedup #4 (CPSAT_LIST_MODE=pair / stereo): group symmetric L/R twin ops
        # so Tier 2 packs stereo pairs on cycle 0. `stereo` additionally uses exact
        # IR-level `StereoSig` soft edges (`exact_delta==0, soft=True`).
        list_mode = _list_mode_override if _list_mode_override is not None else _env_str("CPSAT_LIST_MODE", "stereo")
        if list_mode in ("pair", "stereo"):
            ready_set = set(ready)
            def _pair_key(i: int) -> tuple[Any, ...]:
                c = prob.insts[i].candidates[chosen_cand[i]]
                is_am = 0 if c.unit in ("A", "M") else 1
                if list_mode == "stereo":
                    rp = [p for p in stereo_partners.get(i, ()) if p in ready_set]
                    st_grp = (0, min(i, min(rp))) if rp else (1, i)
                    return (
                        is_am,
                        st_grp[0],
                        c.mnemonic,
                        st_grp[1],
                    )
                return (
                    is_am,
                    c.mnemonic,
                    prob.insts[i].mem_bank if prob.insts[i].mem_bank is not None else -1,
                    1 if prob.insts[i].mem_is_write else 0,
                )
            if len(live_vals) >= NUM_REGS - 2:
                ready.sort(key=lambda i: (
                    _delta_live([i] + same_cycle_group.get(i, []), live_vals, rem_uses)[1],
                    -height[i],
                    _pair_key(i),
                    i,
                ))
            else:
                ready.sort(key=lambda i: (-height[i], _pair_key(i), i))
        elif len(live_vals) >= NUM_REGS - 2:
            ready.sort(key=lambda i: (_delta_live([i] + same_cycle_group.get(i, []), live_vals, rem_uses)[1], -height[i], i))
        else:
            ready.sort(key=lambda i: (-height[i], i))

        cur_ops: list[int] = []
        cur_cls: CertifiedClass | None = None
        cur_blen = 0
        sim_live = set(live_vals)
        sim_rem = dict(rem_uses)

        def _try_pack(group_members: list[int]) -> bool:
            """Bundle capacity/liveness attempt; commits `group_members` into `cur_ops` on success."""
            nonlocal cur_ops, cur_cls, cur_blen, sim_live, sim_rem
            after_live, net = _delta_live(group_members, sim_live, sim_rem)
            if after_live > NUM_REGS and cur_ops:
                return False
            if after_live > NUM_REGS and net > 0:
                return False

            trial_ops = cur_ops + group_members
            if len(trial_ops) > 1 and any(
                prob.insts[m].candidates[chosen_cand[m]].mnemonic in SOLO_CTRL_MNEMS
                for m in trial_ops
            ):
                return False
            if any(
                prob.insts[m].candidates[chosen_cand[m]].mnemonic in ("call", "call_if_else")
                for m in trial_ops
            ) and any(
                prob.insts[m].candidates[chosen_cand[m]].mnemonic not in ("call", "call_if_else")
                and prob.insts[m].candidates[chosen_cand[m]].unit != "T"
                for m in trial_ops
            ):
                return False
            # CCTT pair lock: pair `cond` bundles stay at the certified 4-unit shape.
            if len(trial_ops) > 4 and any(
                prob.insts[m].candidates[chosen_cand[m]].mnemonic == "cond"
                for m in trial_ops
            ):
                return False
            unit_counts = [0, 0, 0, 0, 0]
            n_mac = n_jmp = n_ref = imm_bytes = max_imm = n_expsplit = n_minmax = n_shifter = n_bic = n_non_f6_b = n_hset = n_f6_h = n_setflags = n_ff = 0
            n_non_r_mac_c = 0
            n_stb2_8a = n_stb2_8c = 0
            cc_true: dict[int, int] = defaultdict(int)
            cc_false: dict[int, int] = defaultdict(int)
            bank_ports: dict[tuple[int, bool], int] = defaultdict(int)

            for m in trial_ops:
                cand = prob.insts[m].candidates[chosen_cand[m]]
                if cand.mnemonic in SFU_MNEMS:
                    n_expsplit += 1
                if cand.mnemonic in MINMAX_MNEMS:
                    n_minmax += 1
                if cand.mnemonic in SHIFTER_MNEMS:
                    n_shifter += 1
                if cand.mnemonic == "bic":
                    n_bic += 1
                if cand.unit == "B" and cand.mnemonic != "f6":
                    n_non_f6_b += 1
                if cand.mnemonic == "hset":
                    n_hset += 1
                if cand.mnemonic == "f5" or (cand.mnemonic == "f6" and (cand.f6_y is None or cand.f6_y >= 8)):
                    n_f6_h += 1
                if cand.mnemonic == "setflags":
                    n_setflags += 1
                # Indexed-store mix law (probe_stb2_8a 2026-12-23): an
                # `stb2_8a | stb2_8c` pair in one bundle DROPS the 8a.
                if cand.mnemonic == "stb2_8a":
                    n_stb2_8a += 1
                if cand.mnemonic == "stb2_8c":
                    n_stb2_8c += 1
                # mode-ff stream law (probe_t1d 2026-12-24): the second ff
                # transfer in a bundle lands at addr|1 (shifted write).
                if cand.mnemonic in ("ldf", "stf"):
                    n_ff += 1
                if cand.unit in UNITS:
                    unit_counts[UNITS.index(cand.unit)] += (
                        _ctrl_c_weight(cand.mnemonic) if cand.unit == "C" else 1
                    )
                if cand.unit == "M":
                    n_mac += 1
                n_jmp += _jmp_slot_weight(cand.mnemonic)
                if cand.uses_ref:
                    n_ref += 1
                if cand.imm_byte_sizes:
                    imm_bytes += sum(cand.imm_byte_sizes)
                    max_imm = max(max_imm, max(cand.imm_byte_sizes))
                if _cand_is_non_r_mac_c(cand):
                    n_non_r_mac_c += 1
                if prob.insts[m].mem_bank is not None:
                    bank_ports[(prob.insts[m].mem_bank, prob.insts[m].mem_is_write)] += 1
                cc = prob.insts[m].cond_cc
                if cc is not None:
                    if prob.insts[m].cond_negate:
                        cc_true[cc] += 1
                    else:
                        cc_false[cc] += 1

            for cc in set(cc_true) | set(cc_false):
                unit_counts[4] += max(cc_true[cc], cc_false[cc])

            total_mul = sum(prob.insts[m].mul_units for m in trial_ops)
            port_ok = all(
                cnt <= _bank_port_cap(bank, is_wr)
                for (bank, is_wr), cnt in bank_ports.items()
            )
            if total_mul > 2 or n_expsplit > 1 or n_minmax > 1 or n_shifter > 1 or n_bic > 1 or n_non_f6_b > 2 or n_hset > 1 or n_setflags > 1 or n_ff > 1 or (n_hset > 0 and n_setflags > 0) or (n_hset > 0 and n_f6_h > 0) or (n_stb2_8a > 0 and n_stb2_8c > 0) or not port_ok:
                fit = None
            else:
                fit = _find_class_for_bundle(
                    classes, unit_counts, n_mac, n_jmp, n_ref, imm_bytes, max_imm, n_non_r_mac_c
                )
            if fit is None:
                return False
            cur_ops = trial_ops
            cur_cls, cur_blen = fit
            for m in group_members:
                for v in set(prob.insts[m].inputs):
                    sim_rem[v] = sim_rem.get(v, 0) - 1
                    if sim_rem[v] <= 0:
                        sim_live.discard(v)
                for v in prob.insts[m].outputs:
                    if sim_rem.get(v, 0) > 0:
                        sim_live.add(v)
            return True

        if list_mode == "stereo":
            packed_now: set[int] = set()
            rset = set(ready)
            for i in ready:
                if i in packed_now:
                    continue
                if _try_pack([i] + same_cycle_group.get(i, [])):
                    packed_now.add(i)
                    for partner in stereo_partners.get(i, ()):
                        if partner in rset and partner not in packed_now:
                            if _try_pack([partner] + same_cycle_group.get(partner, [])):
                                packed_now.add(partner)
        else:
            for i in ready:
                _try_pack([i] + same_cycle_group.get(i, []))

        # Law 15 REVISION (seg 1458 cert, DSP5): no forward mul-chain pack —
        # mul|mul bundles read PRE-BUNDLE registers on silicon (packed chain
        # produced 0x200A = 0.25 = old-input product). Full RAW separation.

        if not cur_ops:
            if ready:
                # Greedy pressure gating deadlocked; fall back immediately to guaranteed-feasible in-order schedule.
                return _inorder_schedule_block(prob, classes, chosen_cand, preds, same_cycle_group, same_cycle_rep, _list_mode_override)
            noop_cls = next((c for c in classes if c.unit_words == 0 and 0 in c.allowed_body_lengths), classes[0])
            bundles_ops.append((noop_cls, noop_cls.allowed_body_lengths[0], []))
        else:
            live_vals = sim_live
            rem_uses = sim_rem
            for m in cur_ops:
                sched_cycle[m] = t
                unscheduled.discard(m)
            assert cur_cls is not None
            bundles_ops.append((cur_cls, cur_blen, cur_ops))
        t += 1
        if t > n * 4 + 32:
            return _inorder_schedule_block(prob, classes, chosen_cand, preds, same_cycle_group, same_cycle_rep, _list_mode_override)

    # Linear-scan register allocation with read-before-write & RMW/fixed/adj affinity.
    solved_regs = _linear_scan_regalloc(prob, chosen_cand, sched_cycle, len(bundles_ops))
    if solved_regs is not None:
        return _build_schedule_output(prob, bundles_ops, chosen_cand, solved_regs, "FEASIBLE")

    # Guaranteed-feasible fallback: in-order sequential packing (preserves `sched_export.rs`'s
    # verified `peak_live <= 8` IR order so `_linear_scan_regalloc` always succeeds; Tier 3
    # Rolling-Window CP-SAT then compacts it).
    return _inorder_schedule_block(prob, classes, chosen_cand, preds, same_cycle_group, same_cycle_rep, _list_mode_override)


def _inorder_schedule_block(
    prob: BlockProblem,
    classes: list[CertifiedClass],
    chosen_cand: list[int],
    preds: list[list[tuple[int, int]]],
    same_cycle_group: dict[int, list[int]],
    same_cycle_rep: dict[int, int],
    _list_mode_override: str | None = None,
) -> dict[str, Any]:
    """
    In-order greedy VLIW packer: packs consecutive independent IR ops into the same
    bundle whenever dependencies and exact certified classes allow, without reordering
    ops across each other (so `sched_export.rs`'s `peak_live <= 8` guarantee holds).
    """
    n = len(prob.insts)

    # Ladder-failure tally for the INFEASIBLE `reason` below.
    pack_fail = {"law": 0, "regalloc": 0}

    # Precompute exact IR-level StereoSig soft co-location hints (`exact_delta==0, soft=True`).
    id_to_idx_io = {inst.inst_id: i for i, inst in enumerate(prob.insts)}
    stereo_partners: dict[int, list[int]] = defaultdict(list)
    for dep in prob.deps:
        if dep.soft and dep.exact_delta == 0:
            s = id_to_idx_io[dep.src_inst]
            d = id_to_idx_io[dep.dst_inst]
            stereo_partners[s].append(d)
            stereo_partners[d].append(s)

    def _pack_pass(max_bundle_ops: int, lookahead: int, reg_budget: int = 8) -> dict[str, Any] | None:
        sched_cycle: list[int] = [-1] * n
        bundles_ops: list[tuple[CertifiedClass, int, list[int]]] = []
        unscheduled = [i for i in range(n) if i not in same_cycle_rep]
        unsched_set = set(unscheduled)

        # Law 15 REVISION (seg 1458 cert, DSP5): mul-chain packing removed —
        # silicon reads PRE-BUNDLE registers in mul|mul bundles.

        # Track live values so greedy packing never exceeds `reg_budget` and causes
        # `_linear_scan_regalloc` to reject the whole schedule.
        rem_uses: dict[int, int] = defaultdict(int)
        for inst in prob.insts:
            for v in set(inst.inputs):
                rem_uses[v] += 1
        for v in prob.live_out:
            rem_uses[v] += 1
        live_vals: set[int] = {v for v in prob.live_in if rem_uses.get(v, 0) > 0}

        t = 0
        while unscheduled:
            # Anchor at the earliest unscheduled op in IR order to keep live ranges tight,
            # then scan up to `lookahead` unscheduled ops ahead to pair independent lanes (A/B).
            window = unscheduled[:lookahead]

            ready_in_win: list[int] = []
            for cand_i in window:
                grp = [cand_i] + same_cycle_group.get(cand_i, [])
                ok = True
                for m in grp:
                    for p, w in preds[m]:
                        if p in grp:
                            continue
                        if sched_cycle[p] < 0 or sched_cycle[p] + w > t:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    ready_in_win.append(cand_i)

            if not ready_in_win:
                noop_cls = next((c for c in classes if c.unit_words == 0 and 0 in c.allowed_body_lengths), classes[0])
                bundles_ops.append((noop_cls, noop_cls.allowed_body_lengths[0], []))
                t += 1
                if t > n * 4 + 32:
                    return None
                continue

            # Prefer ops that reduce/preserve live-register count before ops that increase it,
            # while keeping earlier IR ops first on ties.
            def _net_delta(ci: int) -> int:
                grp = [ci] + same_cycle_group.get(ci, [])
                freed = sum(
                    1
                    for m in grp
                    for v in set(prob.insts[m].inputs)
                    if rem_uses.get(v, 0) == 1
                )
                added = sum(
                    1
                    for m in grp
                    for v in prob.insts[m].outputs
                    if rem_uses.get(v, 0) > 0
                )
                return added - freed

            if len(ready_in_win) > 1:
                _lm = _list_mode_override if _list_mode_override is not None else _env_str("CPSAT_LIST_MODE", "stereo")
                if _lm == "stereo":
                    rset_w = set(ready_in_win)
                    def _sk(ci: int) -> tuple[Any, ...]:
                        c = prob.insts[ci].candidates[chosen_cand[ci]]
                        is_am = 0 if c.unit in ("A", "M") else 1
                        rp = [p for p in stereo_partners.get(ci, ()) if p in rset_w]
                        has_pair = 0 if rp else 1
                        pair_id = min(ci, min(rp)) if rp else ci
                        return (
                            0 if _net_delta(ci) <= 0 else 1,
                            has_pair,
                            is_am,
                            pair_id,
                            ci,
                        )
                    ready_in_win.sort(key=_sk)
                elif _lm == "pair":
                    def _pk(ci: int) -> tuple[Any, ...]:
                        c = prob.insts[ci].candidates[chosen_cand[ci]]
                        is_am = 0 if c.unit in ("A", "M") else 1
                        return (
                            0 if _net_delta(ci) <= 0 else 1,
                            is_am,
                            c.mnemonic,
                            prob.insts[ci].mem_bank if prob.insts[ci].mem_bank is not None else -1,
                            ci,
                        )
                    ready_in_win.sort(key=_pk)
                elif _lm == "am_first":
                    ready_in_win.sort(key=lambda ci: (
                        0 if prob.insts[ci].candidates[chosen_cand[ci]].unit in ("A", "M") else 1,
                        0 if _net_delta(ci) <= 0 else 1,
                        prob.insts[ci].candidates[chosen_cand[ci]].mnemonic,
                        ci,
                    ))
                elif _lm == "cp_pair":
                    ready_in_win.sort(key=lambda ci: (
                        0 if _net_delta(ci) <= 0 else 1,
                        0 if prob.insts[ci].candidates[chosen_cand[ci]].unit in ("A", "M") else 1,
                        prob.insts[ci].candidates[chosen_cand[ci]].mnemonic,
                        ci,
                    ))
                else:
                    ready_in_win.sort(key=lambda ci: (0 if _net_delta(ci) <= 0 else 1, ci))

            cur_ops: list[int] = []
            cur_cls: CertifiedClass | None = None
            cur_blen = 0
            picked: list[int] = []
            sim_live = set(live_vals)
            sim_rem = dict(rem_uses)

            for cand_i in ready_in_win:
                if len(cur_ops) >= max_bundle_ops:
                    break
                grp = [cand_i] + same_cycle_group.get(cand_i, [])
                cand_live = set(sim_live)
                cand_rem = dict(sim_rem)
                for m in grp:
                    for v in set(prob.insts[m].inputs):
                        cand_rem[v] = cand_rem.get(v, 0) - 1
                        if cand_rem[v] <= 0:
                            cand_live.discard(v)
                    for v in prob.insts[m].outputs:
                        if cand_rem.get(v, 0) > 0:
                            cand_live.add(v)
                if cur_ops and len(cand_live) > reg_budget:
                    continue

                trial_ops = cur_ops + grp
                if len(trial_ops) > 1 and any(
                    prob.insts[m].candidates[chosen_cand[m]].mnemonic in SOLO_CTRL_MNEMS
                    for m in trial_ops
                ):
                    continue
                if any(
                    prob.insts[m].candidates[chosen_cand[m]].mnemonic in ("call", "call_if_else")
                    for m in trial_ops
                ) and any(
                    prob.insts[m].candidates[chosen_cand[m]].mnemonic not in ("call", "call_if_else")
                    and prob.insts[m].candidates[chosen_cand[m]].unit != "T"
                    for m in trial_ops
                ):
                    continue
                # CCTT pair lock: pair `cond` bundles stay at the certified 4-unit shape.
                if len(trial_ops) > 4 and any(
                    prob.insts[m].candidates[chosen_cand[m]].mnemonic == "cond"
                    for m in trial_ops
                ):
                    continue
                unit_counts = [0, 0, 0, 0, 0]
                n_mac = n_jmp = n_ref = imm_bytes = max_imm = n_non_r_mac_c = n_expsplit = n_minmax = n_shifter = n_bic = n_non_f6_b = n_hset = n_f6_h = n_setflags = n_ff = 0
                n_stb2_8a = n_stb2_8c = 0
                cc_true: dict[int, int] = defaultdict(int)
                cc_false: dict[int, int] = defaultdict(int)
                bank_ports: dict[tuple[int, bool], int] = defaultdict(int)
                for m in trial_ops:
                    cand = prob.insts[m].candidates[chosen_cand[m]]
                    if cand.mnemonic in SFU_MNEMS:
                        n_expsplit += 1
                    if cand.mnemonic in MINMAX_MNEMS:
                        n_minmax += 1
                    if cand.mnemonic in SHIFTER_MNEMS:
                        n_shifter += 1
                    if cand.mnemonic == "bic":
                        n_bic += 1
                    if cand.unit == "B" and cand.mnemonic != "f6":
                        n_non_f6_b += 1
                    if cand.mnemonic == "hset":
                        n_hset += 1
                    if cand.mnemonic == "f5" or (cand.mnemonic == "f6" and (cand.f6_y is None or cand.f6_y >= 8)):
                        n_f6_h += 1
                    if cand.mnemonic == "setflags":
                        n_setflags += 1
                    # Indexed-store mix law (probe_stb2_8a 2026-12-23).
                    if cand.mnemonic == "stb2_8a":
                        n_stb2_8a += 1
                    if cand.mnemonic == "stb2_8c":
                        n_stb2_8c += 1
                    # mode-ff stream law (probe_t1d 2026-12-24).
                    if cand.mnemonic in ("ldf", "stf"):
                        n_ff += 1
                    if cand.unit in UNITS:
                        unit_counts[UNITS.index(cand.unit)] += (
                            _ctrl_c_weight(cand.mnemonic) if cand.unit == "C" else 1
                        )
                    if cand.unit == "M":
                        n_mac += 1
                    n_jmp += _jmp_slot_weight(cand.mnemonic)
                    if cand.uses_ref:
                        n_ref += 1
                    if cand.imm_byte_sizes:
                        imm_bytes += sum(cand.imm_byte_sizes)
                        max_imm = max(max_imm, max(cand.imm_byte_sizes))
                    if _cand_is_non_r_mac_c(cand):
                        n_non_r_mac_c += 1
                    if prob.insts[m].mem_bank is not None:
                        bank_ports[(prob.insts[m].mem_bank, prob.insts[m].mem_is_write)] += 1
                    cc = prob.insts[m].cond_cc
                    if cc is not None:
                        if prob.insts[m].cond_negate:
                            cc_true[cc] += 1
                        else:
                            cc_false[cc] += 1
                for cc in set(cc_true) | set(cc_false):
                    unit_counts[4] += max(cc_true[cc], cc_false[cc])

                total_mul = sum(prob.insts[m].mul_units for m in trial_ops)
                port_ok = all(
                    cnt <= _bank_port_cap(bank, is_wr)
                    for (bank, is_wr), cnt in bank_ports.items()
                )
                if total_mul > 2 or n_expsplit > 1 or n_minmax > 1 or n_shifter > 1 or n_bic > 1 or n_non_f6_b > 2 or n_hset > 1 or n_setflags > 1 or n_ff > 1 or (n_hset > 0 and n_setflags > 0) or (n_hset > 0 and n_f6_h > 0) or (n_stb2_8a > 0 and n_stb2_8c > 0) or not port_ok:
                    fit = None
                else:
                    fit = _find_class_for_bundle(
                        classes, unit_counts, n_mac, n_jmp, n_ref, imm_bytes, max_imm, n_non_r_mac_c
                    )
                if fit is not None:
                    cur_ops = trial_ops
                    cur_cls, cur_blen = fit
                    picked.append(cand_i)
                    sim_live = cand_live
                    sim_rem = cand_rem

            # Law 15 REVISION (seg 1458 cert, DSP5): no forward mul-chain pack
            # (silicon reads PRE-BUNDLE registers; see compute_asap_alap note).

            if cur_cls is None:
                pack_fail["law"] += 1
                return None
            live_vals = sim_live
            rem_uses = sim_rem
            for m in cur_ops:
                sched_cycle[m] = t
            for p_i in picked:
                unsched_set.discard(p_i)
            unscheduled = [i for i in unscheduled if i in unsched_set]
            bundles_ops.append((cur_cls, cur_blen, cur_ops))
            t += 1

        solved_regs = _linear_scan_regalloc(prob, chosen_cand, sched_cycle, len(bundles_ops))
        if solved_regs is None:
            pack_fail["regalloc"] += 1
            return None
        return _build_schedule_output(prob, bundles_ops, chosen_cand, solved_regs, "FEASIBLE")

    # Try bounded-lookahead VLIW packing (pairs stereo A/B lanes) before falling back to tighter bounds.
    for cap, la, bud in (
        (8, 24, 8),
        (8, 32, 8),
        (8, 24, 8),
        (8, 16, 8),
        (8, 8, 8),
        (8, 16, 7),
        (8, 24, 6),
        (8, 16, 6),
        (8, 24, 5),
        (6, 12, 8),
        (6, 12, 6),
        (4, 8, 8),
        (4, 8, 6),
        (4, 1, 8),
        (2, 1, 8),
        (1, 1, 8),
    ):
        res = _pack_pass(cap, la, bud)
        if res is not None:
            return res
    return {
        "name": prob.name,
        "status": "INFEASIBLE",
        "cycles": None,
        "bundles": [],
        "reason": (
            "in-order packing ladder exhausted: "
            f"{pack_fail['regalloc']} register-allocation failures, "
            f"{pack_fail['law']} bundle-class/law non-fits"
        ),
    }


def _linear_scan_regalloc(
    prob: BlockProblem,
    chosen_cand: list[int],
    sched_cycle: list[int],
    total_cycles: int,
) -> dict[int, int] | None:
    """Assign r0..r7 respecting half-open [def, last_use) intervals, pins, RMW, fixed, and adj constraints."""
    live_in_set = set(prob.live_in)
    live_out_set = set(prob.live_out)
    val_def: dict[int, int] = {}
    val_last_use: dict[int, int] = {}
    for i, inst in enumerate(prob.insts):
        c = sched_cycle[i]
        for v in inst.outputs:
            val_def[v] = c
            val_last_use.setdefault(v, c + 1 + inst.candidates[chosen_cand[i]].latency)
        for v in inst.inputs:
            val_last_use[v] = max(val_last_use.get(v, 0), c)

    active_vals = sorted(live_in_set | live_out_set | set(val_def.keys()) | set(val_last_use.keys()))
    intervals: dict[int, tuple[int, int]] = {}
    for v in active_vals:
        s = -1 if v in live_in_set else val_def[v]
        e = total_cycles if v in live_out_set else max(s + 1, val_last_use.get(v, s + 1))
        intervals[v] = (s, e)

    # Collect RMW & fixed-reg hints.
    rmw_from: dict[int, int] = {}
    rmw_in_users: dict[int, list[int]] = defaultdict(list)
    fixed_allowed: dict[int, set[int]] = {}
    for i, inst in enumerate(prob.insts):
        cand = inst.candidates[chosen_cand[i]]
        seen_in: set[int] = set()
        for in_v, out_v in cand.rmw_pairs:
            rmw_from[out_v] = in_v
            if in_v not in seen_in:
                seen_in.add(in_v)
                rmw_in_users[in_v].append(i)
        for v, allowed in cand.fixed_regs:
            fixed_allowed[v] = fixed_allowed.get(v, set(range(NUM_REGS))) & set(allowed)

    # RMW-input legality (see Tier-1 model): an RMW writes its result back into
    # the input register, so a value RMW-consumed by two ops is destroyed by the
    # first (silicon-observed stereo lane collapse). Exemptions: complementary
    # pair-conds (hardware gates <= 1 write) and `f6` shadow-token chains
    # (register NUMBER = shadow slot, law 25). The union-find below merges each
    # RMW in/out pair into ONE register group and cannot express "two distinct
    # registers", so reject the schedule (fallback tiers re-solve).
    for in_v, users in rmw_in_users.items():
        if len(users) < 2:
            continue
        bad = False
        for a in range(len(users)):
            for b in range(a + 1, len(users)):
                i, j = users[a], users[b]
                ai, aj = prob.insts[i], prob.insts[j]
                if (ai.cond_cc is not None and aj.cond_cc is not None
                        and ai.cond_cc == aj.cond_cc
                        and ai.cond_negate != aj.cond_negate):
                    continue
                if (ai.candidates[chosen_cand[i]].mnemonic == "f6"
                        and aj.candidates[chosen_cand[j]].mnemonic == "f6"):
                    continue
                bad = True
                break
            if bad:
                break
        if bad:
            return None

    # Coalesce RMW-tied values via union-find so an unrelated interval can never
    # steal a register needed by a later member of the same RMW chain.
    parent: dict[int, int] = {v: v for v in active_vals}

    def _find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for out_v, in_v in rmw_from.items():
        if out_v in parent and in_v in parent:
            ra, rb = _find(out_v), _find(in_v)
            if ra != rb:
                parent[ra] = rb

    groups: dict[int, list[int]] = defaultdict(list)
    for v in active_vals:
        groups[_find(v)].append(v)

    # f6 shadow-window live-range holes (mirrors the CP-SAT model, which
    # exempts `shadow_tokens` from register occupancy): a matched Y=0/1 pair
    # binds src, token and dst to ONE register rD (union-find above, law 25),
    # but the hardware slot frees rD strictly inside the window - silicon
    # reads PRE-bundle registers, so an unrelated value may borrow rD from
    # bundle t(PUSH) (src's interval ends half-open at t(PUSH)) until t(POP)
    # (POP writes rD in bundle t(POP), visible at t(POP)+1, so dst's interval
    # occupies [t(POP), ...)). Occupancy for such a group is the set of
    # merged disjoint segments of its member intervals OMITTING the exempt
    # token interval; a token that is live_in/live_out across the slice keeps
    # full occupancy (same `- live_in_set - live_out_set` as CP-SAT).
    pairs = match_shadow_pairs(prob)
    exempt_tokens = {p.token for p in pairs} - live_in_set - live_out_set
    tok_window = {
        p.token: (sched_cycle[p.push_idx], sched_cycle[p.pop_idx], p.token)
        for p in pairs
    }

    group_span: dict[int, tuple[int, int]] = {}
    group_segments: dict[int, list[tuple[int, int]]] = {}
    group_windows: dict[int, list[tuple[int, int, int]]] = {}
    group_allowed: dict[int, set[int]] = {}
    group_pin: dict[int, int] = {}
    forbidden_set = set(prob.forbidden_regs)
    for root, members in groups.items():
        s = min(intervals[v][0] for v in members)
        e = max(intervals[v][1] for v in members)
        group_span[root] = (s, e)
        segs: list[tuple[int, int]] = []
        for s_v, e_v in sorted(intervals[v] for v in members if v not in exempt_tokens):
            if segs and s_v <= segs[-1][1]:
                segs[-1] = (segs[-1][0], max(segs[-1][1], e_v))
            else:
                segs.append((s_v, e_v))
        group_segments[root] = segs
        group_windows[root] = [tok_window[v] for v in members if v in tok_window]
        allowed_set = set(range(NUM_REGS))
        if forbidden_set and any(v not in live_in_set for v in members):
            allowed_set -= forbidden_set
        pin: int | None = None
        for v in members:
            if v in fixed_allowed:
                allowed_set &= fixed_allowed[v]
            if v in prob.pinned_regs:
                pv = prob.pinned_regs[v]
                if pin is not None and pin != pv:
                    return None
                pin = pv
        group_allowed[root] = allowed_set
        if pin is not None:
            if pin not in allowed_set:
                return None
            group_pin[root] = pin

    # Assign pinned and single-register-constrained (`fixed_regs`) groups first, then chronological.
    order = sorted(
        groups.keys(),
        key=lambda g: (
            0 if g in group_pin else (1 if len(group_allowed[g]) == 1 else 2),
            group_span[g][0],
            g,
        ),
    )

    def _run_greedy(clobber_span: int, include_entry: bool) -> dict[int, int] | None:
        reg_of: dict[int, int] = {}
        reg_intervals: list[list[tuple[int, int]]] = [[] for _ in range(NUM_REGS)]
        reg_windows: list[list[tuple[int, int, int]]] = [[] for _ in range(NUM_REGS)]

        if include_entry:
            for r in prob.entry_clobbers:
                if 0 <= r < NUM_REGS:
                    reg_intervals[r].append((0, 1))

        # Seed callee clobber intervals `[c, c + clobber_span)` on clobbered registers not written as call outputs.
        # `clobber_span == 2` also covers Law 31 PC+1 delay-slot writes `[c + 1, c + 2)`.
        for i, inst in enumerate(prob.insts):
            if not inst.clobber_regs:
                continue
            c = sched_cycle[i]
            cand = inst.candidates[chosen_cand[i]]
            out_set = set(inst.outputs)
            out_fixed = {
                allowed[0]
                for v, allowed in cand.fixed_regs
                if v in out_set and len(allowed) == 1
            }
            for r in inst.clobber_regs:
                if 0 <= r < NUM_REGS and r not in out_fixed:
                    reg_intervals[r].append((c, c + clobber_span))

        def seg_conflict(r: int, segs: list[tuple[int, int]]) -> bool:
            # Half-open overlap between ANY candidate segment and ANY interval
            # already on r (no single-span `end <= start` expiry: a shadow group's
            # occupancy is disjoint segments and the borrower lives in its hole).
            return any(
                not (e <= os_ or oe <= s)
                for s, e in segs
                for os_, oe in reg_intervals[r]
            )

        for g in order:
            segs = group_segments[g]
            wins = group_windows[g]
            if g in group_pin:
                r = group_pin[g]
                if seg_conflict(r, segs) or _f6_window_law_ok(reg_windows[r] + wins):
                    return None
                chosen = r
            else:
                allowed = sorted(group_allowed[g])
                chosen = next(
                    (r for r in allowed
                     if not seg_conflict(r, segs)
                     and _f6_window_law_ok(reg_windows[r] + wins) is None),
                    None,
                )
                if chosen is None:
                    return None
            for v in groups[g]:
                reg_of[v] = chosen
            reg_intervals[chosen].extend(segs)
            reg_windows[chosen].extend(wins)
        return reg_of

    res = _run_greedy(clobber_span=2, include_entry=True)
    if res is None and (prob.entry_clobbers or any(inst.clobber_regs for inst in prob.insts)):
        res = _run_greedy(clobber_span=1, include_entry=False)
    return res


# =============================================================================
# 5. Tier 1 CP-SAT Joint Scheduler + Register Allocator (with ASAP/ALAP Pruning)
# =============================================================================

_DEFAULT_DET_SCHEDULE = "2.5,1.5,1.0,0.8"


def _env_flag(name: str, default: bool) -> bool:
    """Read a boolean CPSAT_* env flag with an explicit default."""
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val == "1"


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    try:
        return int(val)
    except ValueError:
        return default


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name)
    if val is None:
        return default
    return val


def _default_par_windows() -> int:
    return min(12, max(1, (os.cpu_count() or 4) - 2))


def _default_num_workers() -> int | None:
    """Default to 1 worker per solve (required for deterministic load-independent
    schedules without OR-Tools interleave crashes). Explicit `CPSAT_WIN_WORKERS`
    overrides this value.
    """
    env_w = os.environ.get("CPSAT_WIN_WORKERS")
    if env_w is not None and env_w != "":
        try:
            w = int(env_w)
            if w > 0:
                return w
        except ValueError:
            pass
    return 1


def _prune_problem_candidates(prob: BlockProblem) -> BlockProblem:
    """Deduplicate identical candidates and drop `emit_forbidden` candidates
    when legal alternatives exist (cuts exec_cand booleans without disabling
    any legal encoding).
    """
    new_insts: list[InstNode] = []
    changed = False
    for inst in prob.insts:
        seen_keys: set[tuple[Any, ...]] = set()
        deduped: list[Candidate] = []
        for c in inst.candidates:
            key = (
                c.mnemonic, c.unit, c.uses_ref, c.imm_byte_sizes,
                c.latency, c.rmw_pairs, c.fixed_regs, c.adj_regs, c.forbidden, c.f6_y,
            )
            if key in seen_keys:
                changed = True
                continue
            seen_keys.add(key)
            deduped.append(c)
        non_stab = [c for c in deduped if c.mnemonic not in LAYOUT_STABILITY_MNEMONICS]
        if non_stab and len(non_stab) < len(deduped):
            deduped = non_stab
            changed = True
        non_fb = [c for c in deduped if not c.forbidden]
        if non_fb and len(non_fb) < len(deduped):
            deduped = non_fb
            changed = True
        if len(deduped) != len(inst.candidates):
            new_insts.append(InstNode(
                inst_id=inst.inst_id,
                inputs=inst.inputs,
                outputs=inst.outputs,
                candidates=deduped,
                cond_cc=inst.cond_cc,
                cond_negate=inst.cond_negate,
                mem_bank=inst.mem_bank,
                mem_is_write=inst.mem_is_write,
                mul_units=inst.mul_units,
                origin_bundle=inst.origin_bundle,
                origin_regs=inst.origin_regs,
                clobber_regs=inst.clobber_regs,
            ))
        else:
            new_insts.append(inst)
    if not changed:
        return prob
    return BlockProblem(
        name=prob.name,
        num_values=prob.num_values,
        insts=new_insts,
        deps=prob.deps,
        live_in=prob.live_in,
        live_out=prob.live_out,
        pinned_regs=prob.pinned_regs,
        forbidden_regs=prob.forbidden_regs,
        stock_cycles=prob.stock_cycles,
        fill_delay_slots=prob.fill_delay_slots,
        entry_clobbers=prob.entry_clobbers,
    )


def _filter_classes_for_problem(
    prob: BlockProblem,
    classes: list[CertifiedClass],
) -> list[CertifiedClass]:
    """Keep only ISA classes whose caps are non-zero solely on units that can
    actually execute in `prob` (shrinks AddAllowedAssignments up to 5x on A/M/T windows).
    """
    max_u = [0, 0, 0, 0, 0]  # A, B, M, T, C
    has_cond = False
    for inst in prob.insts:
        if inst.cond_cc is not None:
            has_cond = True
        present = {c.unit for c in inst.candidates}
        for u_idx, u in enumerate(UNITS):
            if u in present:
                if u == "C":
                    w = max(_ctrl_c_weight(c.mnemonic) for c in inst.candidates if c.unit == "C")
                    max_u[u_idx] += w
                else:
                    max_u[u_idx] += 1
    if has_cond:
        # Each predicated op can require at most 1 cond word in C.
        max_u[4] += sum(1 for inst in prob.insts if inst.cond_cc is not None)
    filtered = [
        cls for cls in classes
        if all(cls.caps[j] <= max_u[j] for j in range(5))
    ]
    return filtered if filtered else classes


def _window_lower_bound(win_insts: list[InstNode], win_deps: list[DepEdge]) -> int:
    """Compute a sound cycle lower bound for a rolling window:
    max(ceil(mul_units/2), ceil(A+M_forced/2), ceil(max_bank_rw/2), crit_path_len).
    """
    import math
    if not win_insts:
        return 0
    mul_sum = sum(inst.mul_units for inst in win_insts)
    am_forced = sum(
        1 for inst in win_insts
        if all(c.unit in ("A", "M") for c in inst.candidates)
    )
    bank_rw: dict[tuple[int, bool], int] = defaultdict(int)
    for inst in win_insts:
        if inst.mem_bank is not None:
            bank_rw[(inst.mem_bank, inst.mem_is_write)] += 1
    bank_lb = max(
        (math.ceil(cnt / _bank_port_cap(b, wr)) for (b, wr), cnt in bank_rw.items()),
        default=1,
    )
    # Longest dependency chain (unit-lower-bound DAG DP).
    id_to_i = {inst.inst_id: i for i, inst in enumerate(win_insts)}
    succs: list[list[tuple[int, int]]] = [[] for _ in range(len(win_insts))]
    val_def: dict[int, int] = {}
    for i, inst in enumerate(win_insts):
        for v in inst.outputs:
            val_def[v] = i
    for i, inst in enumerate(win_insts):
        min_lat = 1 + min(c.latency for c in inst.candidates)
        for v in inst.inputs:
            if v in val_def:
                d = val_def[v]
                d_lat = 1 + min(c.latency for c in win_insts[d].candidates)
                succs[d].append((i, d_lat))
    for dep in win_deps:
        if dep.soft:
            continue
        s = id_to_i.get(dep.src_inst)
        d = id_to_i.get(dep.dst_inst)
        if s is None or d is None:
            continue
        w = dep.exact_delta if dep.exact_delta is not None else dep.min_delta
        if w > 0:
            succs[s].append((d, w))
    height = [1] * len(win_insts)
    for _ in range(len(win_insts)):
        changed = False
        for u in range(len(win_insts)):
            for v, w in succs[u]:
                if height[u] < height[v] + w:
                    height[u] = height[v] + w
                    changed = True
        if not changed:
            break
    crit_lb = max(height, default=1)
    return max(1, math.ceil(mul_sum / 2), math.ceil(am_forced / 2), bank_lb, crit_lb)


def _forbidden_mnemonics(prob: BlockProblem) -> set[str]:
    """Mnemonics the bridge marks `emit_forbidden` (candidate-only encodings)."""
    return {c.mnemonic for inst in prob.insts for c in inst.candidates if c.forbidden}


def _forbidden_picks(prob: BlockProblem, bundles: list[dict[str, Any]]) -> int:
    """Count schedule ops that picked a forbidden-mnemonic candidate."""
    fb = _forbidden_mnemonics(prob)
    if not fb:
        return 0
    return sum(1 for b in bundles for o in b["ops"] if o["mnemonic"] in fb)


def _pin_sat_counts(prob: BlockProblem, bundles: list[dict[str, Any]]) -> tuple[int, int]:
    """Count stereo pins satisfied (both members in one bundle) out of the total."""
    soft_edges = [d for d in prob.deps if d.exact_delta == 0 and d.soft]
    if not soft_edges:
        return 0, 0
    cyc: dict[int, int] = {}
    for b in bundles:
        for o in b["ops"]:
            cyc[o["inst_id"]] = b["cycle"]
    sat = sum(
        1 for d in soft_edges
        if d.src_inst in cyc and cyc.get(d.dst_inst) == cyc[d.src_inst]
    )
    return sat, len(soft_edges)


def schedule_block_cpsat(
    prob: BlockProblem,
    classes: list[CertifiedClass],
    time_limit_s: float = 10.0,
    num_workers: int | None = None,
    random_seed: int | None = 101,
    max_cycles: int | None = None,
    strict_no_regression: bool = True,
    warm_start: tuple[dict[int, int], dict[int, int]] | None = None,
    allowed_regs: dict[int, list[int]] | None = None,
    pin_weight: int = 32,
    forbid_mnemonics: frozenset[str] = frozenset(),
    allow_boundary_splits: bool = False,
) -> dict[str, Any]:
    if not HAS_ORTOOLS:
        raise RuntimeError("ortools is not installed; run with --mode list or install ortools")

    # Speedup #5 (on by default; override with CPSAT_PRUNE=0)
    if _env_flag("CPSAT_PRUNE", True) or os.environ.get("CPSAT_PRUNE_CANDS") == "1":
        prob = _prune_problem_candidates(prob)
    if _env_flag("CPSAT_PRUNE", True) or os.environ.get("CPSAT_PRUNE_CLASSES") == "1":
        classes = _filter_classes_for_problem(prob, classes)

    n_insts = len(prob.insts)
    if n_insts == 0:
        return {"name": prob.name, "status": "OPTIMAL", "cycles": 0, "total_words": 0, "bundles": [], "value_regs": {}}

    id_to_idx = {inst.inst_id: idx for idx, inst in enumerate(prob.insts)}

    # Horizon: cap at stock_cycles or warm_start cycles when available, else Tier 2 list-schedule bound.
    ls_fallback: dict[str, Any] | None = None
    if max_cycles is not None:
        horizon = max_cycles
    elif strict_no_regression and prob.stock_cycles is not None:
        horizon = prob.stock_cycles
    elif warm_start is not None:
        horizon = max(warm_start[0].values(), default=0) + 1
    else:
        ls_res = list_schedule_block(prob, classes)
        if ls_res["status"] in ("OPTIMAL", "FEASIBLE") and ls_res["cycles"]:
            ls_fallback = ls_res
            horizon = ls_res["cycles"]
            ws_cycles = {}
            for b in ls_res["bundles"]:
                for o in b["ops"]:
                    ws_cycles[o["inst_id"]] = b["cycle"]
            warm_start = (ws_cycles, ls_res["value_regs"])
        else:
            horizon = sum(1 + max(c.latency for c in inst.candidates) for inst in prob.insts)

    # Tier 1: ASAP/ALAP window pruning.
    # Horizon headroom (2026-12-26 K-sweep hardening): the Tier-2 bound
    # (list-schedule makespan) and the warm-start bound (`makespan + 1`) can
    # come out BELOW the RAW critical path (shadow PUSH/POP pairs lengthen
    # it), where ALAP collapses under ASAP (`es[i] > ls[i]`) and
    # NewIntVar(es, ls) would raise an uncaught Invalid-model exception.
    # Raise search-bound caps to the critical path; `max_cycles` (the rolling
    # window's slot budget) and `stock_cycles` (strict_no_regression) are
    # acceptance contracts and stay hard - a window whose critical path
    # exceeds its budget is genuinely infeasible, and the es > ls check
    # below must return the graceful INFEASIBLE contract, never raise.
    serial_bound = sum(1 + max(c.latency for c in inst.candidates)
                       for inst in prob.insts)
    headroom = max_cycles is None and not (
        strict_no_regression and prob.stock_cycles is not None)
    if headroom:
        es_big, _ = compute_asap_alap(prob, max(serial_bound, horizon))
        # +2: max(es) is the LAST ISSUE cycle; a live-out value written by
        # that op occupies a register through cycle es+1, and intervals are
        # half-open [def, horizon) -> horizon must clear es + 2.
        crit_path = (max(es_big) + 2) if es_big else 1
        if horizon < crit_path:
            horizon = crit_path
    es, ls = compute_asap_alap(prob, horizon)
    if any(es[i] > ls[i] for i in range(n_insts)):
        return {"name": prob.name, "status": "INFEASIBLE", "cycles": None, "bundles": []}

    model = cp_model.CpModel()

    # --- A. Pruned Instruction Cycle & Candidate Selection Variables ---
    cycle = [model.NewIntVar(es[i], ls[i], f"c_{i}") for i in range(n_insts)]
    exec_at: list[dict[int, cp_model.IntVar]] = []
    for i in range(n_insts):
        row = {t: model.NewBoolVar(f"at_{i}_{t}") for t in range(es[i], ls[i] + 1)}
        model.AddExactlyOne(list(row.values()))
        model.Add(cycle[i] == sum(t * var for t, var in row.items()))
        exec_at.append(row)

    active_cand: list[list[cp_model.IntVar]] = []
    exec_cand: list[list[dict[int, cp_model.IntVar]]] = []
    inst_latency: list[cp_model.IntVar] = []

    for i, inst in enumerate(prob.insts):
        k_cnt = len(inst.candidates)
        if k_cnt == 1:
            one = model.NewConstant(1)
            active_cand.append([one])
            exec_cand.append([exec_at[i]])
            inst_latency.append(model.NewConstant(inst.candidates[0].latency))
        else:
            ac = [model.NewBoolVar(f"cand_{i}_{k}") for k in range(k_cnt)]
            model.AddExactlyOne(ac)
            active_cand.append(ac)
            ec = [
                {t: model.NewBoolVar(f"ec_{i}_{k}_{t}") for t in range(es[i], ls[i] + 1)}
                for k in range(k_cnt)
            ]
            for t in range(es[i], ls[i] + 1):
                model.Add(sum(ec[k][t] for k in range(k_cnt)) == exec_at[i][t])
            for k in range(k_cnt):
                model.Add(sum(ec[k][t] for t in range(es[i], ls[i] + 1)) == ac[k])
            exec_cand.append(ec)

            max_lat = max(c.latency for c in inst.candidates)
            if max_lat == 0:
                inst_latency.append(model.NewConstant(0))
            else:
                lat = model.NewIntVar(0, max_lat, f"lat_{i}")
                model.Add(lat == sum(c.latency * ac[k] for k, c in enumerate(inst.candidates)))
                inst_latency.append(lat)

    makespan = model.NewIntVar(1, horizon, "makespan")
    for i in range(n_insts):
        model.Add(makespan >= cycle[i] + 1)
    for iid, ms in prob.min_start.items():
        if iid in id_to_idx and ms > 0:
            model.Add(cycle[id_to_idx[iid]] >= ms)
    for iid, tm in prob.tail_margin.items():
        if iid in id_to_idx and tm > 0:
            model.Add(makespan >= cycle[id_to_idx[iid]] + 1 + tm)

    # --- B. SSA RAW & Effect/Memory Dependencies ---
    val_def_inst: dict[int, int] = {}
    val_uses: dict[int, list[int]] = defaultdict(list)
    for i, inst in enumerate(prob.insts):
        for v in inst.outputs:
            val_def_inst[v] = i
        for v in inst.inputs:
            val_uses[v].append(i)

    for v, uses in val_uses.items():
        if v in val_def_inst:
            d = val_def_inst[v]
            for u in uses:
                # Law 15 REVISION (seg 1458 cert, DSP5): silicon shows mul|mul
                # bundles read PRE-BUNDLE register values — the port's packed
                # chain `mul r3, r5, r4 | mul r0, r3, r2` yielded r0 = old_r3 *
                # r2 = [c2cf]*[c2d0] = 0.25 on 0x200A, not the chain value 0.
                # Probe P3 `1503 1402 0442` is a parallel pair (consumer reads
                # r4/r2, not the producer's r1), never a register RAW chain.
                # Keep full +1+lat separation.
                model.Add(cycle[u] >= cycle[d] + 1 + inst_latency[d])

    # Bridge `emit_forbidden` laws (repair mode): hard-exclude candidate-only
    # encodings (e.g. DSP5 `add3`). Off by default: normal solves keep the
    # packing freedom the law comments call load-bearing for sec0.
    if forbid_mnemonics:
        for i, inst in enumerate(prob.insts):
            for k, cand in enumerate(inst.candidates):
                if cand.mnemonic in forbid_mnemonics:
                    model.Add(active_cand[i][k] == 0)

    pin_sat_lits: list = []
    for edge in prob.deps:
        s = id_to_idx[edge.src_inst]
        d = id_to_idx[edge.dst_inst]
        if edge.exact_delta is not None and edge.soft:
            # Stereo pin: rewarded preference, breakable when the schedule
            # pays off (objective: pin_weight per satisfied pair).
            sat = model.NewBoolVar(f"pinsat_{s}_{d}")
            model.Add(cycle[d] == cycle[s]).OnlyEnforceIf(sat)
            model.Add(cycle[d] != cycle[s]).OnlyEnforceIf(sat.Not())
            pin_sat_lits.append(sat)
        elif edge.exact_delta is not None:
            model.Add(cycle[d] == cycle[s] + edge.exact_delta)
        else:
            model.Add(cycle[d] >= cycle[s] + edge.min_delta)

    # --- C. Register Allocation via Half-Open NoOverlap Intervals ---
    live_in_set = set(prob.live_in)
    live_out_set = set(prob.live_out)
    active_vals = sorted(live_in_set | live_out_set | set(val_def_inst.keys()) | set(val_uses.keys()))

    reg_var: dict[int, cp_model.IntVar] = {}
    is_reg: dict[int, list[cp_model.IntVar]] = {}
    intervals_by_reg: list[list[cp_model.IntervalVar]] = [[] for _ in range(NUM_REGS)]
    forbidden_set = set(prob.forbidden_regs)

    # f6 shadow-token window law (measured 2026-12-24, probe_f6_shadow_window):
    # a SAVE..POP token is NOT a value in the register file - it IS the slot
    # number (int(r7) + register D, law 25). Silicon: SAVE r1 frees r1 for
    # reuse, other ops clobber it mid-window, POP r1 restores the saved word.
    # So the token's interval must NOT occupy a register (that reservation
    # was making the shadow spill strictly costlier than RAM spill at real
    # pressure points, for reasons the silicon disproves). The slot-identity
    # binding stays: rmw_pairs give reg(token) == reg(v@SAVE) == reg(POP dest).
    # STRICTLY scoped to MATCHED Y=0/1 window tokens: a Y=2 (SWAP) or Y=3..f
    # op's in/out values keep full register occupancy (no measured law frees
    # them; SWAP mutates rD, the corpus spellings write rD).
    # Boundary-split pass-throughs cost NO occupancy exemption: a split PUSH
    # token leaves the slice as live_out and a split POP token arrives as
    # live_in, and both `- live_in_set - live_out_set` subtractions below
    # already reserve those values (they keep their pinned/allocated register
    # across the window boundary; only the fully-contained window tokens,
    # which share one register via rmw, are exempted).
    shadow_tokens = {p.token for p in match_shadow_pairs(prob, allow_boundary_splits)} \
        - live_in_set - live_out_set

    for v in active_vals:
        rv = model.NewIntVar(0, NUM_REGS - 1, f"r_{v}")
        ir = [model.NewBoolVar(f"ir_{v}_{r}") for r in range(NUM_REGS)]
        model.AddExactlyOne(ir)
        model.Add(rv == sum(r * ir[r] for r in range(NUM_REGS)))
        reg_var[v] = rv
        is_reg[v] = ir

        if v in prob.pinned_regs:
            model.Add(rv == prob.pinned_regs[v])
        else:
            if forbidden_set and v not in live_in_set:
                for r in forbidden_set:
                    if 0 <= r < NUM_REGS:
                        model.Add(ir[r] == 0)
            if allowed_regs and v in allowed_regs:
                allow_set = set(allowed_regs[v])
                for r in range(NUM_REGS):
                    if r not in allow_set:
                        model.Add(ir[r] == 0)

        if v in shadow_tokens:
            # Window law: no register occupancy (slot identity kept via rmw
            # equality above); the physical register is free mid-window.
            continue

        if v in live_in_set:
            start_v = model.NewConstant(-1)
        else:
            d = val_def_inst[v]
            start_v = cycle[d]

        if v in live_out_set:
            end_v = makespan
        else:
            end_v = model.NewIntVar(0, horizon, f"end_{v}")
            if v in live_in_set:
                model.Add(end_v >= 0)
            else:
                d = val_def_inst[v]
                model.Add(end_v >= cycle[d] + 1 + inst_latency[d])
            for u in val_uses.get(v, ()):
                model.Add(end_v >= cycle[u])

        size_v = model.NewIntVar(1, horizon + 1, f"sz_{v}")
        model.Add(start_v + size_v == end_v)

        for r in range(NUM_REGS):
            iv = model.NewOptionalIntervalVar(start_v, size_v, end_v, ir[r], f"iv_{v}_{r}")
            intervals_by_reg[r].append(iv)

    # Callee clobber intervals: block values live across a register-ABI call AND
    # values written in the PC+1 delay slot (Law 31: PC+1 executes before the
    # callee completes, so any write to a callee-clobbered register at PC+1 is
    # overwritten). Half-open `[cycle[i], cycle[i] + 2)` allows inputs consumed
    # at `cycle[i]`, blocks values live across `cycle[i]` or defined at
    # `cycle[i]` / `cycle[i]+1`, and frees the register again at `cycle[i] + 2`.
    for r in prob.entry_clobbers:
        if 0 <= r < NUM_REGS:
            iv = model.NewFixedSizeIntervalVar(0, 1, f"entry_clob_{r}")
            intervals_by_reg[r].append(iv)
    for i, inst in enumerate(prob.insts):
        if not inst.clobber_regs:
            continue
        out_set = set(inst.outputs)
        out_fixed = {
            allowed[0]
            for v, allowed in inst.candidates[0].fixed_regs
            if v in out_set and len(allowed) == 1
        }
        for r in inst.clobber_regs:
            if 0 <= r < NUM_REGS and r not in out_fixed:
                iv = model.NewFixedSizeIntervalVar(cycle[i], 2, f"clob_{i}_{r}")
                intervals_by_reg[r].append(iv)

    for r in range(NUM_REGS):
        if intervals_by_reg[r]:
            model.AddNoOverlap(intervals_by_reg[r])

    # --- RMW-input legality (2026-12-24): a DestRead binding reads register D and
    # writes the RMW result BACK into D, destroying the input value. If TWO
    # instructions pick an RMW encoding on the SAME input value (observed on
    # silicon: k42 stereo L/R chains sharing one coefficient/accumulator load,
    # e.g. two `ymacd` writing the same register -> lane collapse 0x212d==0x212e,
    # cert v2 Test B 21-cell FAIL), the first RMW destroys the second's input.
    # Stock keeps one input register per lane (seg42.s:2684/2686). Forbid two
    # distinct ops picking RMW encodings on a shared input; non-RMW fallbacks
    # (`mac_p1`/`mac_p1w2`) keep the lane registers distinct at equal word count.
    # EXEMPT (measured-law sharing, by design):
    #  - `f6` shadow-bank token chains: the register NUMBER is the shadow slot
    #    index (law 25, silicon probe; SAVE/POP/PEEK on one token is the design).
    #  - complementary pair-conds: `cond cc,0,x | mov D,a` / `cond cc,1,x`
    #    predicated selects share the base register; hardware gates <= 1
    #    write per (cc, polarity) word, so at most one RMW executes.
    def _rmw_pair_exempt(i: int, j: int) -> bool:
        ai, aj = prob.insts[i], prob.insts[j]
        return (
            ai.cond_cc is not None
            and aj.cond_cc is not None
            and ai.cond_cc == aj.cond_cc
            and ai.cond_negate != aj.cond_negate
        )

    rmw_users: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, inst in enumerate(prob.insts):
        for k, cand in enumerate(inst.candidates):
            for in_v, _out_v in cand.rmw_pairs:
                rmw_users[in_v].append((i, k))
    for _in_v, users in rmw_users.items():
        if len(users) < 2:
            continue
        for a in range(len(users)):
            for b in range(a + 1, len(users)):
                i, k = users[a]
                j, l = users[b]
                if i == j:
                    continue
                if _rmw_pair_exempt(i, j):
                    continue
                mi = prob.insts[i].candidates[k].mnemonic
                mj = prob.insts[j].candidates[l].mnemonic
                if mi == "f6" and mj == "f6":
                    continue
                model.Add(active_cand[i][k] + active_cand[j][l] <= 1)

    for i, inst in enumerate(prob.insts):
        multi = len(inst.candidates) > 1
        for k, cand in enumerate(inst.candidates):
            gate = [active_cand[i][k]] if multi else []
            for in_v, out_v in cand.rmw_pairs:
                c = model.Add(reg_var[out_v] == reg_var[in_v])
                if gate:
                    c.OnlyEnforceIf(gate)
            for v, allowed in cand.fixed_regs:
                if len(allowed) == 1:
                    c = model.Add(reg_var[v] == allowed[0])
                    if gate:
                        c.OnlyEnforceIf(gate)
                else:
                    c = model.Add(sum(is_reg[v][r] for r in allowed) == 1)
                    if gate:
                        c.OnlyEnforceIf(gate)
            for base_v, other_v, offset in cand.adj_regs:
                wrap = model.NewBoolVar(f"wrap_{i}_{k}_{base_v}_{other_v}")
                c = model.Add(reg_var[other_v] - reg_var[base_v] + NUM_REGS * wrap == offset)
                if gate:
                    c.OnlyEnforceIf(gate)

    # --- C2. Per-register f6 shadow-stack LIFO law (law 25 / probes v25-v28):
    #     pairwise laminar windows + MAX_F6_DEPTH nesting cap, register-tied
    #     through reg(token) (rmw chain ties PUSH and POP to the same slot).
    _add_shadow_lifo_constraints(model, prob, cycle, reg_var, allow_boundary_splits)

    # --- D. Per-Cycle VLIW Class Selection, Exact `cond` C-Units & Slot Packing ---
    num_classes = len(classes)
    class_cap_table: list[tuple[int, int, int, int, int, int, int]] = [(0, 0, 0, 0, 0, 0, 0)]
    class_len_table: list[tuple[int, int]] = [(0, 0)]
    for idx, cls in enumerate(classes, start=1):
        class_cap_table.append((idx, *cls.caps, cls.unit_words))
        for blen in cls.allowed_body_lengths:
            class_len_table.append((idx, blen))

    # Group predicated ops by (cc, polarity) so each `cond` word gates <= 1 true + <= 1 false op.
    insts_by_cc_true: dict[int, list[int]] = defaultdict(list)
    insts_by_cc_false: dict[int, list[int]] = defaultdict(list)
    for i, inst in enumerate(prob.insts):
        if inst.cond_cc is not None:
            if inst.cond_negate:
                insts_by_cc_true[inst.cond_cc].append(i)
            else:
                insts_by_cc_false[inst.cond_cc].append(i)
    all_ccs = sorted(set(insts_by_cc_true) | set(insts_by_cc_false))

    # Hardware per-bank transfer port law:
    # Bank 4 (MXM) <= 1R and <= 1W/cycle (DSP2-verified); Bank 5 (DPC) <= 1R/cycle; others <= 2.
    insts_by_bank_rw: dict[tuple[int, bool], list[int]] = defaultdict(list)
    for i, inst in enumerate(prob.insts):
        if inst.mem_bank is not None:
            insts_by_bank_rw[(inst.mem_bank, inst.mem_is_write)].append(i)
    active_bank_rws = [
        (key, _bank_port_cap(key[0], key[1]), idxs)
        for key, idxs in insts_by_bank_rw.items()
        if len(idxs) > _bank_port_cap(key[0], key[1])
    ]

    # Silicon-verified 2-multiplier hardware budget: 2-product MACs (`mac_p1w*`/`mac_p1p2*`,
    # `mul_units = 2`) consume both multipliers and cannot co-issue with `mul`/`mad`/`ymacd`/`mac_p1`
    # (`mul_units = 1`). Total `sum(mul_units) <= 2` per cycle.
    mul_insts: list[tuple[int, int]] = [
        (i, inst.mul_units) for i, inst in enumerate(prob.insts) if inst.mul_units > 0
    ]

    # Slot-skip `cond` law: `cond cc, skip_true, skip_false` unit words skip SLOT
    # INDICES, which shift when extra ops co-issue (0x708 pair+hset mis-skips
    # `hset`; k42 cert 2026-12-22: packing `stb2_8c` into a 7-unit stock cond
    # bundle made the cond skip the STORE -> 6 of 130 delay-clear words never
    # written). Every stock cond bundle has exactly <= 4 executing units, so any
    # bundle containing a `cond` candidate locks to at most 4 executing ops.
    cond_pair_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic == "cond"
    ]

    # Silicon law (DSP0 2026-12-21): at most 1 SFU op per cycle.
    expsplit_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic in SFU_MNEMS
    ]
    # Silicon law (DSP0 2026-12-21, DSP5 2026-12-22): dual-issue `min|min`/`max|max`
    # and `absy|absy` corrupt/zero outputs on silicon, so allow at most 1 per cycle.
    minmax_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic in MINMAX_MNEMS
    ]
    # Silicon law (DSP4 2026-12-28): Unit-B shifter sub-pipe (`shl`/`shr`/`shl1`/
    # `shr1`/...) and `bic` sub-pipe each support at most 1 op per cycle.
    shifter_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic in SHIFTER_MNEMS
    ]
    bic_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic == "bic"
    ]
    # Silicon law (DSP4 2026-12-30, Law 40): Unit B has 2 general execution pipes
    # plus `f6` shadow-bank slots (`BBB*` executes all 3 slots iff non-`f6` B ops <= 2).
    non_f6_b_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.unit == "B" and cand.mnemonic != "f6"
    ]
    # Silicon law (DSP5 2026-12-24, probe_t1d): mode-0xff transfers STREAM inside
    # a bundle — every ff transfer after the first lands at `addr | 1` (a write
    # encoded at 2164 lands at 2165). Stock's 89 2-ff bundles are ONLY field-pair
    # stream shapes that intend the shift (`ldf [acXX]@0 | stf [3076]@1`);
    # arbitrary co-bundling shifts writes into neighbour cells (the k42 cert
    # FAIL signature). Allow at most 1 ff transfer per cycle.
    ff_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic in ("ldf", "stf")
    ]
    # Corpus & class-table law (0/1567 stock segments dual-issue `hset`; no `CCTT` class):
    # allow at most 1 `hset` per cycle.
    hset_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic == "hset"
    ]
    # Live-verified DSP0/DSP2 silicon law (2026-12-29): `f5` (reads `h5`) and
    # `f6 rD, -r4..-r7` (Y >= 8, `add_h_mod512`) share the H-reg pipe with `hset`:
    # `f6(Y>=8) | hset` silently drops `f6` (DSP2), and `f5 | hset` silently drops
    # BOTH `f5` and `hset` (DSP0 `b14_exp_stereo` L577). `f6(Y<8)` SAVE/POP is safe.
    f6_h_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic == "f5" or (cand.mnemonic == "f6" and (cand.f6_y is None or cand.f6_y >= 8))
    ]
    setflags_cands: list[tuple[int, int]] = [
        (i, k)
        for i, inst in enumerate(prob.insts)
        for k, cand in enumerate(inst.candidates)
        if cand.mnemonic == "setflags"
    ]

    ref_cands: list[tuple[int, int]] = []
    jmp_cands: list[tuple[int, int, int]] = []
    solo_ctrl_cands: list[tuple[int, int]] = []
    call_if_else_cands: list[tuple[int, int]] = []
    non_r_mac_c_cands: list[tuple[int, int]] = []
    imm_cands: list[tuple[int, int, int, int]] = []
    unit_cands: dict[str, list[tuple[int, int]]] = {u: [] for u in UNITS}

    for i, inst in enumerate(prob.insts):
        for k, cand in enumerate(inst.candidates):
            if cand.unit in unit_cands:
                unit_cands[cand.unit].append((i, k))
            if cand.uses_ref:
                ref_cands.append((i, k))
            jw = _jmp_slot_weight(cand.mnemonic)
            if jw > 0:
                jmp_cands.append((i, k, jw))
            if cand.mnemonic in SOLO_CTRL_MNEMS:
                solo_ctrl_cands.append((i, k))
            if cand.mnemonic in ("call", "call_if_else"):
                call_if_else_cands.append((i, k))
            if _cand_is_non_r_mac_c(cand):
                non_r_mac_c_cands.append((i, k))
            if cand.imm_byte_sizes:
                imm_cands.append((i, k, sum(cand.imm_byte_sizes), max(cand.imm_byte_sizes)))

    class_var: list[cp_model.IntVar] = []
    body_len_var: list[cp_model.IntVar] = []
    total_words_terms: list[cp_model.LinearExpr] = []

    for t in range(horizon):
        active_t = model.NewBoolVar(f"act_{t}")
        model.Add(t < makespan).OnlyEnforceIf(active_t)
        model.Add(t >= makespan).OnlyEnforceIf(active_t.Not())

        cls_t = model.NewIntVar(0, num_classes, f"cls_{t}")
        model.Add(cls_t >= 1).OnlyEnforceIf(active_t)
        model.Add(cls_t == 0).OnlyEnforceIf(active_t.Not())
        class_var.append(cls_t)

        caps_t = [model.NewIntVar(0, 6, f"cap_{u}_{t}") for u in UNITS]
        uwords_t = model.NewIntVar(0, MAX_BODY_WORDS, f"uw_{t}")
        blen_t = model.NewIntVar(0, MAX_BODY_WORDS, f"bl_{t}")
        body_len_var.append(blen_t)

        model.AddAllowedAssignments([cls_t, *caps_t, uwords_t], class_cap_table)
        model.AddAllowedAssignments([cls_t, blen_t], class_len_table)

        for u_idx, u in enumerate(("A", "B", "M", "T")):
            terms = [exec_cand[i][k][t] for i, k in unit_cands[u] if t in exec_cand[i][k]]
            model.Add((sum(terms) if terms else 0) == caps_t[u_idx])

        # Unit C capacity: explicit C ops + exact `cond` count = max(#true, #false) per cc.
        c_terms: list[cp_model.LinearExpr] = [
            _ctrl_c_weight(prob.insts[i].candidates[k].mnemonic) * exec_cand[i][k][t]
            for i, k in unit_cands["C"]
            if t in exec_cand[i][k]
        ]
        for cc in all_ccs:
            t_terms = [exec_at[i][t] for i in insts_by_cc_true.get(cc, ()) if t in exec_at[i]]
            f_terms = [exec_at[i][t] for i in insts_by_cc_false.get(cc, ()) if t in exec_at[i]]
            if t_terms or f_terms:
                hi = max(len(t_terms), len(f_terms))
                need_cc = model.NewIntVar(0, hi, f"cc_{cc}_{t}")
                t_sum = model.NewIntVar(0, len(t_terms), f"cct_{cc}_{t}")
                f_sum = model.NewIntVar(0, len(f_terms), f"ccf_{cc}_{t}")
                model.Add(t_sum == (sum(t_terms) if t_terms else 0))
                model.Add(f_sum == (sum(f_terms) if f_terms else 0))
                model.AddMaxEquality(need_cc, [t_sum, f_sum])
                c_terms.append(need_cc)
        model.Add((sum(c_terms) if c_terms else 0) == caps_t[4])

        # Solo control ops (`call`, `call_if_else`, `jmp_abs`, `ret`) never co-schedule with
        # other instructions so delay-slot NOPs and `cond` skip indices remain unambiguous.
        solo_terms = [exec_cand[i][k][t] for i, k in solo_ctrl_cands if t in exec_cand[i][k]]
        all_ops_t = [exec_at[i][t] for i in range(n_insts) if t in exec_at[i]]
        # CCTT pair bundle lock (see `cond_pair_cands` above).
        cp_terms = [exec_cand[i][k][t] for i, k in cond_pair_cands if t in exec_cand[i][k]]
        if cp_terms:
            has_cp = model.NewBoolVar(f"cpair_{t}")
            model.Add(sum(cp_terms) >= 1).OnlyEnforceIf(has_cp)
            model.Add(sum(cp_terms) == 0).OnlyEnforceIf(has_cp.Not())
            model.Add(sum(all_ops_t) <= 4).OnlyEnforceIf(has_cp)
        if solo_terms:
            has_solo = model.NewBoolVar(f"solo_{t}")
            model.Add(sum(solo_terms) == 1).OnlyEnforceIf(has_solo)
            model.Add(sum(solo_terms) == 0).OnlyEnforceIf(has_solo.Not())
            model.Add(sum(all_ops_t) == 1).OnlyEnforceIf(has_solo)
        # `call` and `call_if_else` co-bundle ONLY with T-unit ops (keeps call
        # slots at unit 1 & 2 so `cond 4, 0, 1` / `cond 4, 1, 2` never shift).
        cie_terms = [exec_cand[i][k][t] for i, k in call_if_else_cands if t in exec_cand[i][k]]
        if cie_terms:
            has_cie = model.NewBoolVar(f"cie_{t}")
            model.Add(sum(cie_terms) == 1).OnlyEnforceIf(has_cie)
            model.Add(sum(cie_terms) == 0).OnlyEnforceIf(has_cie.Not())
            non_t_ops_t = [
                exec_cand[i][k][t]
                for u in ("A", "B", "M", "C")
                for i, k in unit_cands[u]
                if t in exec_cand[i][k]
            ]
            # The `call_if_else` op itself is the sole non-T op in the bundle.
            model.Add(sum(non_t_ops_t) == 1).OnlyEnforceIf(has_cie)

        # Per-bank transfer port cap: <= 2 reads / <= 2 writes per bank (Bank 5 DPC <= 1 read).
        for _, cap, idxs in active_bank_rws:
            terms = [exec_at[i][t] for i in idxs if t in exec_at[i]]
            if len(terms) > cap:
                model.Add(sum(terms) <= cap)

        # Shared 2-multiplier budget across M and A units: sum(mul_units) <= 2 per cycle.
        mul_terms = [w * exec_at[i][t] for i, w in mul_insts if t in exec_at[i]]
        if mul_terms:
            model.Add(sum(mul_terms) <= 2)

        # Silicon law (DSP0 2026-12-21): at most 1 `expsplit` per cycle.
        exp_terms = [exec_cand[i][k][t] for i, k in expsplit_cands if t in exec_cand[i][k]]
        if len(exp_terms) > 1:
            model.Add(sum(exp_terms) <= 1)

        # Silicon law (DSP0 2026-12-21): at most 1 `min`/`max`/`abs*` per cycle.
        mm_terms = [exec_cand[i][k][t] for i, k in minmax_cands if t in exec_cand[i][k]]
        if len(mm_terms) > 1:
            model.Add(sum(mm_terms) <= 1)

        # Silicon law (DSP4 2026-12-28): at most 1 Unit-B shifter and 1 `bic` per cycle.
        sh_terms = [exec_cand[i][k][t] for i, k in shifter_cands if t in exec_cand[i][k]]
        if len(sh_terms) > 1:
            model.Add(sum(sh_terms) <= 1)
        bic_terms = [exec_cand[i][k][t] for i, k in bic_cands if t in exec_cand[i][k]]
        if len(bic_terms) > 1:
            model.Add(sum(bic_terms) <= 1)
        non_f6_b_terms = [exec_cand[i][k][t] for i, k in non_f6_b_cands if t in exec_cand[i][k]]
        if len(non_f6_b_terms) > 2:
            model.Add(sum(non_f6_b_terms) <= 2)

        # Silicon law (probe_t1d 2026-12-24): mode-ff stream landings — at most
        # 1 `ldf`/`stf` per cycle (second ff in a bundle lands at addr|1).
        ff_terms = [exec_cand[i][k][t] for i, k in ff_cands if t in exec_cand[i][k]]
        if len(ff_terms) > 1:
            model.Add(sum(ff_terms) <= 1)

        # Corpus & class-table law: at most 1 `hset` per cycle, and never co-scheduled
        # with `setflags` (live-confirmed on DSP5: `b3ce` and `a50c` drop `hset` when
        # packed with `cmp` + `setflags`).
        hset_terms = [exec_cand[i][k][t] for i, k in hset_cands if t in exec_cand[i][k]]
        sf_terms = [exec_cand[i][k][t] for i, k in setflags_cands if t in exec_cand[i][k]]
        if len(hset_terms) > 1:
            model.Add(sum(hset_terms) <= 1)
        if len(sf_terms) > 1:
            model.Add(sum(sf_terms) <= 1)
        if hset_terms and sf_terms:
            model.Add(sum(hset_terms) + sum(sf_terms) <= 1)
        f6_h_terms = [exec_cand[i][k][t] for i, k in f6_h_cands if t in exec_cand[i][k]]
        if hset_terms and f6_h_terms:
            model.Add(sum(hset_terms) + sum(f6_h_terms) <= 1)

        # Slot-array prefix words: MAC `N` words + ref words + jmp words.
        mac_terms = [exec_cand[i][k][t] for i, k in unit_cands["M"] if t in exec_cand[i][k]]
        n_mac_t = model.NewIntVar(0, 4, f"nmac_{t}")
        model.Add(n_mac_t == (sum(mac_terms) if mac_terms else 0))

        jmp_terms = [jw * exec_cand[i][k][t] for i, k, jw in jmp_cands if t in exec_cand[i][k]]
        n_jmp_t = model.NewIntVar(0, 2, f"njmp_{t}")
        model.Add(n_jmp_t == (sum(jmp_terms) if jmp_terms else 0))

        ref_terms = [exec_cand[i][k][t] for i, k in ref_cands if t in exec_cand[i][k]]
        ref_t = model.NewIntVar(0, MAX_REF_SLOTS, f"ref_{t}")
        model.Add(ref_t == (sum(ref_terms) if ref_terms else 0))

        imm_terms = [tot_b * exec_cand[i][k][t] for i, k, tot_b, _ in imm_cands if t in exec_cand[i][k]]
        imm_bytes_t = model.NewIntVar(0, 2 * MAX_BODY_WORDS, f"ib_{t}")
        model.Add(imm_bytes_t == (sum(imm_terms) if imm_terms else 0))

        max_imm_t = model.NewIntVar(0, 4, f"mimm_{t}")
        has_sz: dict[int, cp_model.IntVar] = {}
        for sz in (2, 3, 4):
            matching = [exec_cand[i][k][t] for i, k, _, m_sz in imm_cands if m_sz == sz and t in exec_cand[i][k]]
            b = model.NewBoolVar(f"himm{sz}_{t}")
            if matching:
                model.AddBoolOr(matching).OnlyEnforceIf(b)
                for m in matching:
                    model.Add(m == 0).OnlyEnforceIf(b.Not())
            else:
                model.Add(b == 0)
            has_sz[sz] = b
        model.Add(max_imm_t == 4).OnlyEnforceIf(has_sz[4])
        model.Add(max_imm_t == 3).OnlyEnforceIf([has_sz[4].Not(), has_sz[3]])
        model.Add(max_imm_t == 2).OnlyEnforceIf([has_sz[4].Not(), has_sz[3].Not(), has_sz[2]])
        model.Add(max_imm_t == 0).OnlyEnforceIf([has_sz[4].Not(), has_sz[3].Not(), has_sz[2].Not()])

        has_any_imm = model.NewBoolVar(f"anyimm_{t}")
        model.AddBoolOr([has_sz[2], has_sz[3], has_sz[4]]).OnlyEnforceIf(has_any_imm)
        model.Add(imm_bytes_t == 0).OnlyEnforceIf(has_any_imm.Not())

        # Exact byte-start bound including MAC N words, jmp words, and ref words.
        slot_prefix_bytes = 2 * (n_mac_t + n_jmp_t + ref_t)
        model.Add(slot_prefix_bytes + imm_bytes_t - max_imm_t <= MAX_IMM_START_BYTE).OnlyEnforceIf(has_any_imm)

        # Non-`...r` MAC C coefficients must start at byte <= 7 (and at most 1 per bundle so
        # a second 24-bit/poked-aligned C cannot spill past byte 7).
        nr_terms = [exec_cand[i][k][t] for i, k in non_r_mac_c_cands if t in exec_cand[i][k]]
        if nr_terms:
            model.Add(sum(nr_terms) <= 1)
            has_nr = model.NewBoolVar(f"nrmacc_{t}")
            model.AddBoolOr(nr_terms).OnlyEnforceIf(has_nr)
            for m in nr_terms:
                model.Add(m == 0).OnlyEnforceIf(has_nr.Not())
            model.Add(slot_prefix_bytes <= 7).OnlyEnforceIf(has_nr)

        # body_len = unit_words + ref_words + jmp_words + ceil(imm_bytes / 2).
        imm_words_t = model.NewIntVar(0, MAX_BODY_WORDS, f"iw_{t}")
        model.Add(2 * imm_words_t >= imm_bytes_t)
        model.Add(2 * imm_words_t <= imm_bytes_t + 1)
        model.Add(blen_t == uwords_t + ref_t + n_jmp_t + imm_words_t)

        total_words_terms.append(active_t + blen_t)

    # --- E. Warm-Start Hints ---
    for i, inst in enumerate(prob.insts):
        hint_c = None
        if warm_start is not None and inst.inst_id in warm_start[0]:
            hint_c = warm_start[0][inst.inst_id]
        elif inst.origin_bundle is not None:
            hint_c = inst.origin_bundle
        if hint_c is not None and es[i] <= hint_c <= ls[i]:
            model.AddHint(cycle[i], hint_c)
        for v, phys_r in inst.origin_regs.items():
            if v in reg_var and 0 <= phys_r < NUM_REGS:
                model.AddHint(reg_var[v], phys_r)
    if warm_start is not None:
        for v, phys_r in warm_start[1].items():
            if v in reg_var and 0 <= phys_r < NUM_REGS:
                model.AddHint(reg_var[v], phys_r)

    # --- F. Objective ---
    total_words = model.NewIntVar(0, horizon * (MAX_BODY_WORDS + 1), "total_words")
    model.Add(total_words == sum(total_words_terms))
    stab = 0
    if pin_sat_lits and pin_weight > 0:
        pin_term = -pin_weight * sum(pin_sat_lits)
    else:
        pin_term = 0
    # Phase-4 packing lever (2026-12-24): WORDS-FIRST objective mode. The
    # k42 sec0 census metric is EMITTED WORDS (total_words); the ship budget
    # is cycles (2,048 with margin). Default mode (makespan*4096 + words)
    # minimizes span first and pays up to 4,096 emitted words per saved
    # cycle - it over-packs time and under-packs bundles. With
    # CPSAT_WORDS_FIRST=1, span stays bounded by the model horizon (the
    # ship budget is enforced by the link-time cycle probe) and EMITTED
    # WORDS are minimized: the scheduler spends cycles (free within
    # budget) to buy denser multi-word packing.
    words_first = os.environ.get("CPSAT_WORDS_FIRST") == "1"
    if words_first:
        # Span is already bounded by the model horizon (stock/warm-start
        # cap); the ship budget is enforced by the link-time cycle probe.
        model.Minimize(total_words + stab + pin_term)
    elif pin_sat_lits and pin_weight > 0:
        model.Minimize(makespan * 4096 + total_words + pin_term + stab)
    else:
        model.Minimize(makespan * 4096 + total_words + stab)

    solver = cp_model.CpSolver()
    det_time_env = os.environ.get("CPSAT_DET_TIME")
    det_time: float | None = None
    if det_time_env:
        try:
            v = float(det_time_env)
            if v > 0:
                det_time = v
        except ValueError:
            pass
    effective_workers = num_workers if num_workers is not None else _default_num_workers()
    if effective_workers is not None:
        solver.parameters.num_search_workers = effective_workers
    if det_time is not None:
        # Deterministic mode: bound by OR-Tools internal work ticks, NOT wall clock,
        # so CPU load / machine speed cannot change the resulting schedule.
        solver.parameters.max_deterministic_time = det_time
        if effective_workers is not None and effective_workers > 1:
            solver.parameters.interleave_search = True
    else:
        solver.parameters.max_time_in_seconds = time_limit_s
        if os.environ.get("CPSAT_INTERLEAVE") == "1" and effective_workers is not None and effective_workers > 1:
            solver.parameters.interleave_search = True
    ll_env = _env_str("CPSAT_LIN_LEVEL", "0")
    if ll_env != "":
        solver.parameters.linearization_level = int(ll_env)
    pl_env = _env_str("CPSAT_PROBING_LEVEL", "0")
    if pl_env != "":
        solver.parameters.cp_model_probing_level = int(pl_env)
    if random_seed is not None:
        solver.parameters.random_seed = random_seed

    try:
        status = solver.Solve(model)
    except IndexError:
        # Work around OR-Tools 9.15 CP-SAT presolve `absl::btree_map::at` bug
        # on mixed fixed/optional intervals in `AddNoOverlap`.
        solver.parameters.cp_model_presolve = False
        status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        if ls_fallback is not None:
            return ls_fallback
        return {"name": prob.name, "status": status_name, "cycles": None, "bundles": []}

    solved_cycles = int(solver.Value(makespan))
    solved_regs = {v: int(solver.Value(rv)) for v, rv in reg_var.items()}
    chosen_cand = [
        next(k for k in range(len(inst.candidates)) if int(solver.Value(active_cand[i][k])) == 1)
        for i, inst in enumerate(prob.insts)
    ]
    bundles_ops = []
    for t in range(solved_cycles):
        cls = classes[int(solver.Value(class_var[t])) - 1]
        blen = int(solver.Value(body_len_var[t]))
        ops_t = [i for i in range(n_insts) if int(solver.Value(cycle[i])) == t]
        bundles_ops.append((cls, blen, ops_t))

    out = _build_schedule_output(prob, bundles_ops, chosen_cand, solved_regs,
                                 status_name, allow_boundary_splits)
    sat, total = _pin_sat_counts(prob, out["bundles"])
    if total:
        out["pin_sat"] = f"{sat}/{total}"
    return out


# =============================================================================
# 6. Tier 3: Rolling-Window CP-SAT (Large Neighborhood Search for > 100 Ops)
# =============================================================================

def _apply_boundary_renames(
    bundles: list[dict[str, Any]],
    cur_regs: dict[int, int],
    win_start: int,
    win_end: int,
    new_regs: dict[int, int],
    prob: BlockProblem,
    val_def_id: dict[int, int],
    val_use_ids: dict[int, set[int]],
) -> tuple[list[dict[str, Any]], dict[int, int]] | None:
    """
    If any non-spanning boundary value moved register inside `[win_start, win_end)`,
    verify its new register is free across its outside live range (before `win_start`
    or after `win_end`) and rewrite matching `in_regs`/`out_regs` in those outside
    bundles. Returns `None` if any move conflicts outside.
    """
    moved = {
        v: new_r
        for v, new_r in new_regs.items()
        if v in cur_regs and cur_regs[v] != new_r
    }
    if not moved:
        return bundles, {**cur_regs, **new_regs}

    # Build quick lookup: inst_id -> cycle in the full (pre-edit) bundle list.
    inst_cyc: dict[int, int] = {}
    for c, b in enumerate(bundles):
        for o in b["ops"]:
            inst_cyc[o["inst_id"]] = c

    # Build per-value live intervals [def_c, last_use_c] on the current schedule.
    live_span: dict[int, tuple[int, int]] = {}
    for inst in prob.insts:
        for v in inst.outputs:
            dc = 0 if v in prob.live_in else inst_cyc.get(inst.inst_id, 0)
            uses = [inst_cyc[u] for u in val_use_ids.get(v, ()) if u in inst_cyc]
            if v in prob.live_out:
                uses.append(len(bundles) - 1)
            uc = max(uses) if uses else dc
            live_span[v] = (dc, uc)
    for v in prob.live_in:
        if v not in live_span:
            uses = [inst_cyc[u] for u in val_use_ids.get(v, ()) if u in inst_cyc]
            if v in prob.live_out:
                uses.append(len(bundles) - 1)
            live_span[v] = (0, max(uses) if uses else 0)

    # Proposed global register map (only values outside the window or moved boundary values).
    eff_reg = dict(cur_regs)
    eff_reg.update(moved)

    # Verify every moved value's outside cycles don't collide with any other value holding `new_r`.
    for v, new_r in moved.items():
        if v in prob.pinned_regs and prob.pinned_regs[v] != new_r:
            return None
        if v not in live_span:
            continue
        dc, uc = live_span[v]
        # Check only the portions strictly outside `[win_start, win_end)`.
        for other_v, (odc, ouc) in live_span.items():
            if other_v == v or eff_reg.get(other_v) != new_r:
                continue
            # Does `other_v` overlap `v` in `[0, win_start)`?
            if max(dc, odc) < min(uc + 1, ouc + 1, win_start):
                return None
            # Does `other_v` overlap `v` in `[win_end, len(bundles))`?
            if max(dc, odc, win_end) < min(uc + 1, ouc + 1):
                return None

    # Conflict-free interval check passed; verify outside instructions keep RMW ties
    # and fixed-reg constraints intact after renaming moved boundary values.
    id_to_inst = {inst.inst_id: inst for inst in prob.insts}
    for c in list(range(0, win_start)) + list(range(win_end, len(bundles))):
        for o in bundles[c]["ops"]:
            inst = id_to_inst.get(o["inst_id"])
            if inst is None:
                continue
            if not any(v in moved for v in inst.inputs) and not any(v in moved for v in inst.outputs):
                continue
            mn = o["mnemonic"]
            matching = [cand for cand in inst.candidates if cand.mnemonic == mn]
            if not matching:
                continue
            def _cand_ok(cand: Candidate) -> bool:
                for iv, ov in cand.rmw_pairs:
                    ri = eff_reg.get(iv)
                    ro = eff_reg.get(ov)
                    if ri is not None and ro is not None and ri != ro:
                        return False
                for fv, allowed in cand.fixed_regs:
                    rf = eff_reg.get(fv)
                    if rf is not None and allowed and rf not in allowed:
                        return False
                return True
            if not any(_cand_ok(cand) for cand in matching):
                return None

    # Conflict-free: rewrite `in_regs`/`out_regs` in outside bundles for moved values.
    out_bundles = list(bundles)
    for c in list(range(0, win_start)) + list(range(win_end, len(bundles))):
        b = bundles[c]
        new_ops = None
        for oi, o in enumerate(b["ops"]):
            inst = id_to_inst.get(o["inst_id"])
            if inst is None:
                continue
            op_copy = None
            if any(v in moved for v in inst.inputs):
                op_copy = dict(o)
                op_copy["in_regs"] = [
                    moved[v] if v in moved else r
                    for v, r in zip(inst.inputs, o["in_regs"])
                ]
            if any(v in moved for v in inst.outputs):
                if op_copy is None:
                    op_copy = dict(o)
                op_copy["out_regs"] = [
                    moved[v] if v in moved else r
                    for v, r in zip(inst.outputs, o["out_regs"])
                ]
            if op_copy is not None:
                if new_ops is None:
                    new_ops = list(b["ops"])
                new_ops[oi] = op_copy
        if new_ops is not None:
            b_copy = dict(b)
            b_copy["ops"] = new_ops
            out_bundles[c] = b_copy

    return out_bundles, eff_reg


_PAR_WIN_CLASSES: list[CertifiedClass] = []


def _init_par_pool(classes: list[CertifiedClass]) -> None:
    global _PAR_WIN_CLASSES
    _PAR_WIN_CLASSES = classes


def _run_par_window_worker(task: tuple[Any, ...]) -> tuple[int, int, dict[str, Any] | None]:
    (
        ws, we, sub_prob, win_orig_cycle, win_allowed, old_len,
        window_time_s, w_workers, random_seed, pin_weight, forbid_mnemonics,
        win_regs, pass_det_time,
    ) = task
    old_dt = os.environ.get("CPSAT_DET_TIME")
    if pass_det_time is not None:
        os.environ["CPSAT_DET_TIME"] = str(pass_det_time)
    try:
        sub_res = schedule_block_cpsat(
            sub_prob,
            _PAR_WIN_CLASSES,
            time_limit_s=window_time_s,
            num_workers=w_workers,
            random_seed=random_seed,
            max_cycles=old_len,
            strict_no_regression=True,
            warm_start=(win_orig_cycle, win_regs),
            allowed_regs=win_allowed,
            pin_weight=pin_weight,
            forbid_mnemonics=forbid_mnemonics,
            allow_boundary_splits=True,
        )
    finally:
        if pass_det_time is not None:
            if old_dt is None:
                os.environ.pop("CPSAT_DET_TIME", None)
            else:
                os.environ["CPSAT_DET_TIME"] = old_dt
    return ws, we, sub_res


_STAGE_SPLIT_CTX: dict[str, Any] = {}


def _normalize_stage_problem(
    sub_prob: BlockProblem,
) -> tuple[BlockProblem, dict[int, int], dict[int, int]]:
    """Remap stage-local inst_ids and SSA value IDs to 0..N-1 so edits in
    earlier stages that shift global IDs do not bust downstream stage caches.
    Returns `(norm_prob, rev_iid_map, rev_vid_map)`.
    """
    iid_map: dict[int, int] = {}
    rev_iid: dict[int, int] = {}
    for k, inst in enumerate(sub_prob.insts):
        iid_map[inst.inst_id] = k
        rev_iid[k] = inst.inst_id

    vid_map: dict[int, int] = {}
    rev_vid: dict[int, int] = {}

    def _mv(v: int) -> int:
        nv = vid_map.get(v)
        if nv is None:
            nv = len(vid_map)
            vid_map[v] = nv
            rev_vid[nv] = v
        return nv

    for v in sub_prob.live_in:
        _mv(v)
    norm_insts: list[InstNode] = []
    for inst in sub_prob.insts:
        n_in = [_mv(v) for v in inst.inputs]
        n_out = [_mv(v) for v in inst.outputs]
        norm_cands = [
            Candidate(
                mnemonic=c.mnemonic,
                unit=c.unit,
                uses_ref=c.uses_ref,
                imm_byte_sizes=c.imm_byte_sizes,
                latency=c.latency,
                rmw_pairs=tuple((_mv(iv), _mv(ov)) for iv, ov in c.rmw_pairs),
                fixed_regs=tuple((_mv(fv), regs) for fv, regs in c.fixed_regs),
                adj_regs=tuple((_mv(a[0]), _mv(a[1]), a[2]) for a in c.adj_regs),
                forbidden=c.forbidden,
                f6_y=c.f6_y,
            )
            for c in inst.candidates
        ]
        norm_insts.append(InstNode(
            inst_id=iid_map[inst.inst_id],
            inputs=n_in,
            outputs=n_out,
            candidates=norm_cands,
            cond_cc=inst.cond_cc,
            cond_negate=inst.cond_negate,
            mem_bank=inst.mem_bank,
            mem_is_write=inst.mem_is_write,
            mul_units=inst.mul_units,
            origin_bundle=inst.origin_bundle,
            origin_regs={_mv(v): r for v, r in inst.origin_regs.items()} if inst.origin_regs else {},
            clobber_regs=inst.clobber_regs,
        ))
    norm_deps = [
        DepEdge(
            src_inst=iid_map[d.src_inst],
            dst_inst=iid_map[d.dst_inst],
            min_delta=d.min_delta,
            exact_delta=d.exact_delta,
            soft=d.soft,
        )
        for d in sub_prob.deps
        if d.src_inst in iid_map and d.dst_inst in iid_map
    ]
    norm_prob = BlockProblem(
        name="stage_norm",
        num_values=len(vid_map),
        insts=norm_insts,
        deps=norm_deps,
        live_in=[_mv(v) for v in sub_prob.live_in],
        live_out=[_mv(v) for v in sub_prob.live_out],
        pinned_regs={_mv(v): r for v, r in sub_prob.pinned_regs.items() if v in vid_map},
        forbidden_regs=sub_prob.forbidden_regs,
        stock_cycles=sub_prob.stock_cycles,
        fill_delay_slots=sub_prob.fill_delay_slots,
        entry_clobbers=sub_prob.entry_clobbers,
    )
    return norm_prob, rev_iid, rev_vid


def _denormalize_stage_result(
    res: dict[str, Any],
    rev_iid: dict[int, int],
    rev_vid: dict[int, int],
) -> dict[str, Any]:
    out = dict(res)
    new_bundles = []
    for b in res.get("bundles", ()):
        nb = dict(b)
        nb["ops"] = [
            {**o, "inst_id": rev_iid[o["inst_id"]]}
            for o in b["ops"]
        ]
        new_bundles.append(nb)
    out["bundles"] = new_bundles
    raw_regs = res.get("value_regs", {})
    out["value_regs"] = {rev_vid[int(k)]: v for k, v in raw_regs.items() if int(k) in rev_vid}
    return out


def _stage_cache_key(norm_prob: BlockProblem, cfg: dict[str, Any]) -> str:
    import hashlib
    h = hashlib.sha256()
    payload = {
        "sched_model_version": SCHED_MODEL_VERSION,
        "insts": [
            (
                i.inst_id, i.inputs, i.outputs,
                [(c.mnemonic, c.unit, c.uses_ref, c.imm_byte_sizes, c.latency, c.forbidden) for c in i.candidates],
                i.cond_cc, i.cond_negate, i.mem_bank, i.mem_is_write, i.mul_units,
            )
            for i in norm_prob.insts
        ],
        "deps": [(d.src_inst, d.dst_inst, d.min_delta, d.exact_delta, d.soft) for d in norm_prob.deps],
        "live_in": norm_prob.live_in,
        "live_out": norm_prob.live_out,
        "pinned": sorted(norm_prob.pinned_regs.items()),
        "cfg": cfg,
    }
    clobs = [(i.inst_id, list(i.clobber_regs)) for i in norm_prob.insts if i.clobber_regs]
    if clobs:
        payload["clobber_regs"] = clobs
    if norm_prob.entry_clobbers:
        payload["entry_clobbers"] = list(norm_prob.entry_clobbers)
    h.update(json.dumps(payload, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:16]


def _run_stage_worker(
    item: tuple[int, BlockProblem, dict[str, Any], dict[int, int], dict[int, int], str | None]
) -> tuple[int, dict[str, Any]]:
    idx, norm_prob, norm_init, rev_iid, rev_vid, cache_path = item
    if cache_path and Path(cache_path).exists():
        try:
            cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            return idx, _denormalize_stage_result(cached, rev_iid, rev_vid)
        except Exception:
            pass
    ctx = _STAGE_SPLIT_CTX
    res = schedule_block_rolling(
        norm_prob,
        ctx["classes"],
        window_cycles=ctx["window_cycles"],
        overlap_cycles=ctx["overlap_cycles"],
        max_window_ops=ctx["max_window_ops"],
        window_time_s=ctx["window_time_s"],
        num_workers=ctx["stage_workers"],
        random_seed=ctx["random_seed"],
        max_passes=ctx["max_passes"],
        sweep=ctx["sweep"],
        relax_boundary=ctx["relax_boundary"],
        pin_weight=ctx["pin_weight"],
        forbid_mnemonics=ctx["forbid_mnemonics"],
        _allow_stage_split=False,
        _init_override=norm_init,
    )
    if cache_path and res.get("status") in ("OPTIMAL", "FEASIBLE"):
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(cache_path + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(res), encoding="utf-8")
        tmp.replace(Path(cache_path))
    return idx, _denormalize_stage_result(res, rev_iid, rev_vid)


class _ProgressBar:
    """Progressive flushed stderr bar: `pass 1/4: 00......10......20...100`."""

    def __init__(self, label: str, total: int, enabled: bool | None = None) -> None:
        self.label = label
        self.total = total
        self.done = 0
        self._ticks = 0  # 0..60 (6 dots per 10%)
        self._started = False
        if enabled is None:
            enabled = _env_flag("CPSAT_PROGRESS", True)
        self.enabled = bool(enabled and total >= 2)

    def _emit_to(self, target_ticks: int) -> None:
        if not self.enabled:
            return
        if not self._started:
            sys.stderr.write(f"{self.label}: 00")
            sys.stderr.flush()
            self._started = True
        target_ticks = min(60, target_ticks)
        while self._ticks < target_ticks:
            self._ticks += 1
            if self._ticks % 6 == 0:
                pct = (self._ticks // 6) * 10
                sys.stderr.write(f"{pct:02d}")
            else:
                sys.stderr.write(".")
            sys.stderr.flush()

    def advance(self, n: int = 1) -> None:
        if not self.enabled or n <= 0:
            return
        self.done = min(self.total, self.done + n)
        self._emit_to((self.done * 60) // self.total)

    def finish(self) -> None:
        if not self.enabled:
            return
        self._emit_to(60)
        sys.stderr.write("\n")
        sys.stderr.flush()


def _run_par_window_worker_tagged(
    args: tuple[Any, ...],
) -> tuple[int, int, int, dict[str, Any] | None]:
    stage_idx, inner = args
    ws, we, sub_res = _run_par_window_worker(inner)
    return stage_idx, ws, we, sub_res


def _run_stages_batched_par(
    tasks: list[tuple[int, BlockProblem, dict[str, Any], dict[int, int], dict[int, int], str | None]],
    *,
    classes: list[CertifiedClass],
    par_windows: int,
    window_cycles: int,
    overlap_cycles: int,
    max_window_ops: int,
    window_time_s: float,
    stage_workers: int,
    random_seed: int | None,
    max_passes: int,
    sweep: str,
    relax_boundary: bool,
    pin_weight: int,
    forbid_mnemonics: frozenset[str],
) -> list[tuple[int, dict[str, Any]]]:
    """Solve all uncached stages using ONE shared ProcessPoolExecutor, pooling
    same-round disjoint windows across active stages so small stages do not
    leave worker processes idle and the pool is spawned only once.
    """
    results: dict[int, dict[str, Any]] = {}
    uncached: list[dict[str, Any]] = []
    use_fast_index = (_env_flag("CPSAT_PRUNE", True) or os.environ.get("CPSAT_FAST_INDEX") == "1")
    use_dirty_skip = _env_flag("CPSAT_DIRTY_SKIP", True)
    use_lb_skip = _env_flag("CPSAT_LB_SKIP", True)
    step = max(1, window_cycles - overlap_cycles)

    for s_idx, norm_prob, norm_init, rev_iid, rev_vid, cache_path in tasks:
        if cache_path and Path(cache_path).exists():
            try:
                cached = json.loads(Path(cache_path).read_text(encoding="utf-8"))
                results[s_idx] = _denormalize_stage_result(cached, rev_iid, rev_vid)
                continue
            except Exception:
                pass
        prob_s = _prune_problem_candidates(norm_prob) if use_fast_index else norm_prob
        id_to_idx = {inst.inst_id: i for i, inst in enumerate(prob_s.insts)}
        val_def_id: dict[int, int] = {}
        val_use_ids: dict[int, set[int]] = defaultdict(set)
        for inst in prob_s.insts:
            for v in inst.outputs:
                val_def_id[v] = inst.inst_id
            for v in inst.inputs:
                val_use_ids[v].add(inst.inst_id)
        deps_by_src: dict[int, list[DepEdge]] = defaultdict(list)
        for d in prob_s.deps:
            deps_by_src[d.src_inst].append(d)
        cur_bundles = list(norm_init["bundles"])
        uncached.append({
            "s_idx": s_idx,
            "prob": prob_s,
            "id_to_idx": id_to_idx,
            "val_def_id": val_def_id,
            "val_use_ids": val_use_ids,
            "deps_by_src": deps_by_src,
            "cur_bundles": cur_bundles,
            "cur_regs": dict(norm_init["value_regs"]),
            "dirty": [True] * len(cur_bundles),
            "span_valid": False,
            "live_span": {},
            "rev_iid": rev_iid,
            "rev_vid": rev_vid,
            "cache_path": cache_path,
            "active": True,
        })

    if not uncached:
        return [(s_idx, results[s_idx]) for s_idx, *_ in tasks]

    def _plan_wins(st: dict[str, Any], direction: str, start_off: int) -> list[tuple[int, int]]:
        cur_b = st["cur_bundles"]
        n_b = len(cur_b)
        wins: list[tuple[int, int]] = []
        if direction == "fwd":
            ws = start_off
            while ws < n_b:
                we = ws
                n_ops = 0
                while we < n_b and (we - ws) < window_cycles:
                    nb = len(cur_b[we]["ops"])
                    if n_ops and n_ops + nb > max_window_ops:
                        break
                    n_ops += nb
                    we += 1
                wins.append((ws, we))
                if we >= n_b:
                    break
                ws += min(step, max(1, (we - ws) // 2))
        else:
            we = n_b
            while we > 0:
                ws = we
                n_ops = 0
                while ws > 0 and (we - ws) < window_cycles:
                    nb = len(cur_b[ws - 1]["ops"])
                    if n_ops and n_ops + nb > max_window_ops:
                        break
                    n_ops += nb
                    ws -= 1
                wins.append((ws, we))
                if ws == 0:
                    break
                we = max(0, ws + max(1, (we - ws) // 2))
        return wins

    def _get_live_span(st: dict[str, Any]) -> dict[int, tuple[int, int]]:
        if st["span_valid"]:
            return st["live_span"]
        cur_b = st["cur_bundles"]
        inst_cyc: dict[int, int] = {}
        for c_i, b_i in enumerate(cur_b):
            for o_i in b_i["ops"]:
                inst_cyc[o_i["inst_id"]] = c_i
        n_b = len(cur_b)
        live_span: dict[int, tuple[int, int]] = {}
        prob_s = st["prob"]
        val_def_id = st["val_def_id"]
        val_use_ids = st["val_use_ids"]
        for v in st["cur_regs"]:
            d_id = val_def_id.get(v)
            dc = inst_cyc[d_id] if (d_id is not None and d_id in inst_cyc) else (-1 if v in prob_s.live_in else n_b)
            uc = n_b if v in prob_s.live_out else max((inst_cyc[u] for u in val_use_ids.get(v, ()) if u in inst_cyc), default=dc)
            live_span[v] = (dc, uc)
        st["live_span"] = live_span
        st["span_valid"] = True
        return live_span

    def _build_win(st: dict[str, Any], ws: int, we: int):
        cur_b = st["cur_bundles"]
        cur_r = st["cur_regs"]
        prob_s = st["prob"]
        id_to_idx = st["id_to_idx"]
        val_def_id = st["val_def_id"]
        val_use_ids = st["val_use_ids"]
        deps_by_src = st["deps_by_src"]
        win_inst_ids: list[int] = []
        win_orig_cycle: dict[int, int] = {}
        for c in range(ws, we):
            for op in cur_b[c]["ops"]:
                iid = op["inst_id"]
                win_inst_ids.append(iid)
                win_orig_cycle[iid] = c - ws
        if len(win_inst_ids) < 2:
            return None
        win_set = set(win_inst_ids)
        win_insts = [prob_s.insts[id_to_idx[iid]] for iid in win_inst_ids]
        if use_fast_index:
            win_deps = [d for iid in win_inst_ids for d in deps_by_src.get(iid, ()) if d.dst_inst in win_set]
        else:
            win_deps = [d for d in prob_s.deps if d.src_inst in win_set and d.dst_inst in win_set]
        old_len = we - ws
        if use_lb_skip and old_len <= _window_lower_bound(win_insts, win_deps):
            return None
        win_live_in: set[int] = set()
        win_live_out: set[int] = set()
        for inst in win_insts:
            for v in inst.inputs:
                if v not in val_def_id or val_def_id[v] not in win_set:
                    win_live_in.add(v)
            for v in inst.outputs:
                if v in prob_s.live_out or any(u not in win_set for u in val_use_ids[v]):
                    win_live_out.add(v)
        spanning: set[int] = set()
        if use_fast_index:
            live_span = _get_live_span(st)
            for v, (dc, uc) in live_span.items():
                if v in cur_r and dc < ws and uc >= we:
                    win_live_in.add(v)
                    win_live_out.add(v)
                    spanning.add(v)
        else:
            before_ids = {o["inst_id"] for b in cur_b[:ws] for o in b["ops"]}
            after_ids = {o["inst_id"] for b in cur_b[we:] for o in b["ops"]}
            for v in cur_r:
                d_id = val_def_id.get(v)
                def_before = (v in prob_s.live_in) or (d_id is not None and d_id not in win_set and d_id in before_ids)
                use_after = (v in prob_s.live_out) or any(u not in win_set and u in after_ids for u in val_use_ids.get(v, ()))
                if def_before and use_after:
                    win_live_in.add(v)
                    win_live_out.add(v)
                    spanning.add(v)
        pin_set = spanning if relax_boundary else (win_live_in | win_live_out)
        pinned = {v: cur_r[v] for v in pin_set if v in cur_r}
        for v, r in prob_s.pinned_regs.items():
            if v in win_live_in or v in win_live_out or any(v in inst.outputs or v in inst.inputs for inst in win_insts):
                pinned[v] = r
        win_allowed: dict[int, list[int]] | None = None
        if relax_boundary:
            unpinned_b = (win_live_in | win_live_out) - set(pinned)
            if unpinned_b:
                live_span = _get_live_span(st)
                win_allowed = {}
                if use_fast_index:
                    min_dc = min((live_span[v][0] for v in unpinned_b if v in live_span), default=ws)
                    max_uc = max((live_span[v][1] for v in unpinned_b if v in live_span), default=we)
                    nearby = [
                        (ov, odc, ouc, cur_r[ov])
                        for ov, (odc, ouc) in live_span.items()
                        if ov in cur_r and ouc >= min_dc and odc <= max_uc
                    ]
                    for vv in unpinned_b:
                        if vv not in cur_r or vv not in live_span:
                            continue
                        dc, uc = live_span[vv]
                        blocked = {
                            oreg for ov, odc, ouc, oreg in nearby
                            if ov != vv and (max(dc, odc) < min(uc + 1, ouc + 1, ws) or max(dc, odc, we) < min(uc + 1, ouc + 1))
                        }
                        free = [r for r in range(NUM_REGS) if r not in blocked]
                        if cur_r[vv] not in free:
                            free.append(cur_r[vv])
                        if len(free) <= 1:
                            pinned[vv] = cur_r[vv]
                        else:
                            win_allowed[vv] = sorted(free)
                else:
                    for vv in unpinned_b:
                        if vv not in cur_r or vv not in live_span:
                            continue
                        dc, uc = live_span[vv]
                        blocked = {
                            cur_r[ov] for ov, (odc, ouc) in live_span.items()
                            if ov != vv and ov in cur_r and (max(dc, odc) < min(uc + 1, ouc + 1, ws) or max(dc, odc, we) < min(uc + 1, ouc + 1))
                        }
                        free = [r for r in range(NUM_REGS) if r not in blocked]
                        if cur_r[vv] not in free:
                            free.append(cur_r[vv])
                        if len(free) <= 1:
                            pinned[vv] = cur_r[vv]
                        else:
                            win_allowed[vv] = sorted(free)
        if ws == 0:
            win_ec = set(prob_s.entry_clobbers)
        else:
            win_ec = set()
            for o in cur_b[ws - 1]["ops"]:
                pinst = prob_s.insts[id_to_idx[o["inst_id"]]]
                if not pinst.clobber_regs:
                    continue
                out_set = set(pinst.outputs)
                out_fixed = {
                    allowed[0]
                    for v, allowed in pinst.candidates[0].fixed_regs
                    if v in out_set and len(allowed) == 1
                }
                for r in pinst.clobber_regs:
                    if 0 <= r < NUM_REGS and r not in out_fixed:
                        win_ec.add(r)
        pinned_in_regs = {pinned[v] for v in win_live_in if v in pinned}
        win_entry_clob = tuple(sorted(win_ec - pinned_in_regs))
        sub_prob = BlockProblem(
            name=f"{prob_s.name}_w{ws}_{we}",
            num_values=prob_s.num_values,
            insts=win_insts,
            deps=win_deps,
            live_in=sorted(win_live_in),
            live_out=sorted(win_live_out),
            pinned_regs=pinned,
            stock_cycles=old_len,
            entry_clobbers=win_entry_clob,
        )
        return sub_prob, win_orig_cycle, win_allowed, old_len

    det_sched: list[float] | None = None
    _ds_env = _env_str("CPSAT_DET_SCHEDULE", _DEFAULT_DET_SCHEDULE)
    if _ds_env:
        try:
            det_sched = [float(x.strip()) for x in _ds_env.split(",") if x.strip()]
        except ValueError:
            det_sched = None

    is_det = bool(os.environ.get("CPSAT_DET_TIME") or det_sched)
    default_ctx = "spawn" if (is_det and stage_workers > 1) else "fork"
    mp_ctx_name = os.environ.get("CPSAT_MP_CTX", default_ctx)

    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    pool_size = max(1, par_windows)
    with ProcessPoolExecutor(
        max_workers=pool_size,
        mp_context=mp.get_context(mp_ctx_name),
        initializer=_init_par_pool,
        initargs=(classes,),
    ) as par_pool:
        for p in range(max(1, max_passes)):
            pass_det_time = det_sched[min(p, len(det_sched) - 1)] if det_sched else None
            if sweep == "rev":
                direction, start_off = "rev", 0
            elif sweep == "alt":
                direction, start_off = ("fwd" if p % 2 == 0 else "rev"), 0
            elif sweep == "fwd_shift":
                direction, start_off = "fwd", (0 if p % 2 == 0 else max(1, step // 2))
            else:
                direction, start_off = "fwd", 0

            before_stats: dict[int, tuple[int, int]] = {}
            stage_rounds: dict[int, list[list[tuple[int, int]]]] = {}
            max_rounds = 0
            for st in uncached:
                if not st["active"]:
                    continue
                si = st["s_idx"]
                cur_b = st["cur_bundles"]
                before_stats[si] = (len(cur_b), sum(b["word_len"] for b in cur_b))
                all_wins = [
                    w for w in _plan_wins(st, direction, start_off)
                    if (not use_dirty_skip or any(st["dirty"][w[0]:w[1]]))
                ]
                if use_dirty_skip:
                    st["dirty"] = [False] * len(cur_b)
                rounds: list[list[tuple[int, int]]] = []
                remaining = all_wins
                while remaining:
                    rnd: list[tuple[int, int]] = []
                    next_rem: list[tuple[int, int]] = []
                    for ws, we in remaining:
                        if all(we <= rw_s or ws >= rw_e for rw_s, rw_e in rnd):
                            rnd.append((ws, we))
                        else:
                            next_rem.append((ws, we))
                    rounds.append(rnd)
                    remaining = next_rem
                stage_rounds[si] = rounds
                if len(rounds) > max_rounds:
                    max_rounds = len(rounds)

            st_by_idx = {st["s_idx"]: st for st in uncached}
            total_pass_wins = sum(len(rnd) for rounds in stage_rounds.values() for rnd in rounds)
            bar = _ProgressBar(f"pass {p + 1}/{max(1, max_passes)}", total_pass_wins)
            for r_idx in range(max_rounds):
                batch_tasks = []
                skipped_wins = 0
                for si, rounds in stage_rounds.items():
                    if r_idx >= len(rounds):
                        continue
                    st = st_by_idx[si]
                    cur_b = st["cur_bundles"]
                    cur_r = st["cur_regs"]
                    for ws, we in rounds[r_idx]:
                        if we > len(cur_b) or ws >= we:
                            skipped_wins += 1
                            continue
                        built = _build_win(st, ws, we)
                        if built is None:
                            skipped_wins += 1
                            continue
                        sub_prob, win_orig_cycle, win_allowed, old_len = built
                        win_vals = set(sub_prob.live_in) | set(sub_prob.live_out)
                        for _inst in sub_prob.insts:
                            win_vals.update(_inst.inputs)
                            win_vals.update(_inst.outputs)
                        win_regs = {v: cur_r[v] for v in win_vals if v in cur_r}
                        inner = (
                            ws, we, sub_prob, win_orig_cycle, win_allowed, old_len,
                            window_time_s, stage_workers, random_seed, pin_weight,
                            forbid_mnemonics, win_regs, pass_det_time,
                        )
                        batch_tasks.append((si, inner))
                bar.advance(skipped_wins)
                if not batch_tasks:
                    continue
                by_stage: dict[int, list[tuple[int, int, dict[str, Any] | None]]] = defaultdict(list)
                for si, ws, we, sub_res in par_pool.map(_run_par_window_worker_tagged, batch_tasks):
                    by_stage[si].append((ws, we, sub_res))
                    bar.advance(1)
                for si, res_list in by_stage.items():
                    st = st_by_idx[si]
                    res_list.sort(key=lambda r: -r[0])
                    for ws, we, sub_res in res_list:
                        if sub_res is None:
                            continue
                        old_len = we - ws
                        cur_b = st["cur_bundles"]
                        if sub_res["status"] in ("OPTIMAL", "FEASIBLE") and sub_res["cycles"] <= old_len:
                            old_words = sum(b["word_len"] for b in cur_b[ws:we])
                            new_words = sum(b["word_len"] for b in sub_res["bundles"])
                            if sub_res["cycles"] < old_len or new_words < old_words:
                                if relax_boundary:
                                    checked = _apply_boundary_renames(
                                        cur_b, st["cur_regs"], ws, we,
                                        sub_res["value_regs"], st["prob"],
                                        st["val_def_id"], st["val_use_ids"],
                                    )
                                    if checked is None:
                                        continue
                                    ub, ur = checked
                                    st["cur_bundles"] = ub[:ws] + sub_res["bundles"] + ub[we:]
                                    st["cur_regs"] = ur
                                else:
                                    st["cur_bundles"] = cur_b[:ws] + sub_res["bundles"] + cur_b[we:]
                                    st["cur_regs"].update(sub_res["value_regs"])
                                st["span_valid"] = False
                                if use_dirty_skip:
                                    d = st["dirty"]
                                    new_len = sub_res["cycles"]
                                    d = d[:ws] + [True] * new_len + d[we:]
                                    lo = max(0, ws - overlap_cycles)
                                    hi = min(len(d), ws + new_len + overlap_cycles)
                                    for k in range(lo, hi):
                                        d[k] = True
                                    st["dirty"] = d

            bar.finish()
            for st in uncached:
                if not st["active"]:
                    continue
                si = st["s_idx"]
                b_cyc, b_w = before_stats[si]
                cur_b = st["cur_bundles"]
                a_cyc = len(cur_b)
                a_w = sum(b["word_len"] for b in cur_b)
                if a_cyc >= b_cyc and a_w >= b_w:
                    st["active"] = False

    for st in uncached:
        cur_b = st["cur_bundles"]
        cur_r = st["cur_regs"]
        prob_s = st["prob"]
        for idx, b in enumerate(cur_b):
            b["cycle"] = idx
        viol = _shadow_schedule_violation(prob_s, cur_b, cur_r)
        if viol:
            res: dict[str, Any] = {
                "name": prob_s.name,
                "status": "INFEASIBLE",
                "cycles": None,
                "bundles": [],
                "f6_lifo_violation": viol,
            }
        else:
            res = {
                "name": prob_s.name,
                "status": "FEASIBLE",
                "cycles": len(cur_b),
                "stock_cycles": prob_s.stock_cycles,
                "fill_delay_slots": prob_s.fill_delay_slots,
                "total_words": sum(b["word_len"] for b in cur_b),
                "value_regs": cur_r,
                "bundles": cur_b,
            }
            sat, total = _pin_sat_counts(prob_s, cur_b)
            if total:
                res["pin_sat"] = f"{sat}/{total}"
            cp = st["cache_path"]
            if cp:
                Path(cp).parent.mkdir(parents=True, exist_ok=True)
                tmp = Path(cp + f".tmp.{os.getpid()}")
                tmp.write_text(json.dumps(res), encoding="utf-8")
                tmp.replace(Path(cp))
        results[st["s_idx"]] = _denormalize_stage_result(res, st["rev_iid"], st["rev_vid"])

    return [(s_idx, results[s_idx]) for s_idx, *_ in tasks]


def _schedule_block_stage_split(
    prob: BlockProblem,
    classes: list[CertifiedClass],
    window_cycles: int,
    overlap_cycles: int,
    max_window_ops: int,
    window_time_s: float,
    num_workers: int | None,
    random_seed: int | None,
    max_passes: int,
    sweep: str,
    relax_boundary: bool,
    pin_weight: int,
    forbid_mnemonics: frozenset[str],
) -> dict[str, Any] | None:
    """Split a large block at zero-live-value boundaries (from Tier 2 list schedule),
    optionally cache each stage on disk (`CPSAT_STAGE_CACHE`), and solve uncached
    stages in parallel (`CPSAT_STAGE_JOBS`). Returns None if no useful split exists.
    """
    init = list_schedule_block(prob, classes)
    if init["status"] not in ("OPTIMAL", "FEASIBLE") or not init["bundles"]:
        return None
    id_to_inst = {inst.inst_id: inst for inst in prob.insts}
    val_def: dict[int, int] = {}
    val_last: dict[int, int] = {}
    for c, b in enumerate(init["bundles"]):
        for o in b["ops"]:
            inst = id_to_inst[o["inst_id"]]
            for v in inst.outputs:
                val_def[v] = c
            for v in inst.inputs:
                val_last[v] = max(val_last.get(v, -1), c)
    cy = init["cycles"]
    live_at = [0] * (cy + 1)
    for v, d in val_def.items():
        u = val_last.get(v, d)
        for c in range(d + 1, min(u + 1, cy + 1)):
            live_at[c] += 1
    # Collect zero-live boundaries spaced >= 20 cycles apart (keeps stages substantial).
    cuts = [0]
    for c in range(1, cy):
        if live_at[c] == 0 and c - cuts[-1] >= 20:
            cuts.append(c)
    if cy - cuts[-1] < 5 and len(cuts) > 1:
        cuts.pop()
    cuts.append(cy)
    if len(cuts) <= 2:
        return None

    # Build stage BlockProblems + exact normalized Tier-2 initial slices.
    stage_probs: list[tuple[BlockProblem, int, int]] = []
    deps_by_src: dict[int, list[DepEdge]] = defaultdict(list)
    for d in prob.deps:
        deps_by_src[d.src_inst].append(d)
    for s_idx in range(len(cuts) - 1):
        c0, c1 = cuts[s_idx], cuts[s_idx + 1]
        iids = [o["inst_id"] for b in init["bundles"][c0:c1] for o in b["ops"]]
        iset = set(iids)
        s_insts = [id_to_inst[iid] for iid in iids]
        s_deps = [d for iid in iids for d in deps_by_src.get(iid, ()) if d.dst_inst in iset]
        s_def = {v for inst in s_insts for v in inst.outputs}
        s_in = sorted({v for inst in s_insts for v in inst.inputs if v not in s_def})
        s_out = sorted({v for v in s_def if v in prob.live_out})
        if s_idx == 0:
            s_entry_clob = prob.entry_clobbers
        else:
            ec: set[int] = set()
            for o in init["bundles"][c0 - 1]["ops"]:
                pinst = id_to_inst[o["inst_id"]]
                if not pinst.clobber_regs:
                    continue
                out_set = set(pinst.outputs)
                out_fixed = {
                    allowed[0]
                    for v, allowed in pinst.candidates[0].fixed_regs
                    if v in out_set and len(allowed) == 1
                }
                for r in pinst.clobber_regs:
                    if 0 <= r < NUM_REGS and r not in out_fixed:
                        ec.add(r)
            s_entry_clob = tuple(sorted(ec))
        stage_probs.append((BlockProblem(
            name=f"{prob.name}_stg{s_idx}",
            num_values=prob.num_values,
            insts=s_insts,
            deps=s_deps,
            live_in=s_in,
            live_out=s_out,
            pinned_regs={v: r for v, r in prob.pinned_regs.items() if v in s_in or v in s_out or v in s_def},
            stock_cycles=c1 - c0,
            entry_clobbers=s_entry_clob,
        ), c0, c1))

    cache_dir = os.environ.get("CPSAT_STAGE_CACHE")
    par_win_env = _env_int("CPSAT_PAR_WINDOWS", _default_par_windows())
    stage_jobs = _env_int("CPSAT_STAGE_JOBS", 0)
    # Avoid nested ProcessPoolExecutor (daemonic children cannot spawn pools):
    # when inner parallel windows are active, batch windows across all uncached
    # stages on one shared pool instead of spawning per-stage pools.
    if par_win_env > 1:
        stage_jobs = 1
    elif stage_jobs <= 0:
        stage_jobs = min(len(stage_probs), max(1, (os.cpu_count() or 4) // 2))

    # Honor explicit CPSAT_WIN_WORKERS (default 1 for deterministic builds).
    stage_workers = _default_num_workers() or 1

    cfg_key = {
        "wc": window_cycles,
        "ov": overlap_cycles,
        "mwo": max_window_ops,
        "wt": window_time_s,
        "seed": random_seed,
        "passes": max_passes,
        "sweep": sweep,
        "dirty": _env_flag("CPSAT_DIRTY_SKIP", True),
        "lb": _env_flag("CPSAT_LB_SKIP", True),
        "prune": _env_flag("CPSAT_PRUNE", True),
        "list_mode": _env_str("CPSAT_LIST_MODE", "stereo"),
        "det_time": _env_str("CPSAT_DET_TIME", ""),
        "det_sched": _env_str("CPSAT_DET_SCHEDULE", _DEFAULT_DET_SCHEDULE),
        "lin_level": _env_str("CPSAT_LIN_LEVEL", "0"),
        "probing_level": _env_str("CPSAT_PROBING_LEVEL", "0"),
        "win_workers": stage_workers,
        "par_windows": par_win_env,
    }
    tasks = []
    init_regs = init.get("value_regs", {})
    for s_idx, (sp, c0, c1) in enumerate(stage_probs):
        norm_sp, rev_iid, rev_vid = _normalize_stage_problem(sp)
        fwd_iid = {old: new for new, old in rev_iid.items()}
        fwd_vid = {old: new for new, old in rev_vid.items()}
        norm_bundles = []
        for cy_off, b in enumerate(init["bundles"][c0:c1]):
            nb = dict(b)
            nb["cycle"] = cy_off
            nb["ops"] = [{**o, "inst_id": fwd_iid[o["inst_id"]]} for o in b["ops"]]
            norm_bundles.append(nb)
        norm_regs = {fwd_vid[v]: r for v, r in init_regs.items() if v in fwd_vid}
        norm_init = {
            "name": norm_sp.name,
            "status": "FEASIBLE",
            "cycles": len(norm_bundles),
            "total_words": sum(b["word_len"] for b in norm_bundles),
            "value_regs": norm_regs,
            "bundles": norm_bundles,
        }
        cp = str(Path(cache_dir) / f"{_stage_cache_key(norm_sp, cfg_key)}.json") if cache_dir else None
        tasks.append((s_idx, norm_sp, norm_init, rev_iid, rev_vid, cp))

    global _STAGE_SPLIT_CTX
    _STAGE_SPLIT_CTX = {
        "classes": classes,
        "window_cycles": window_cycles,
        "overlap_cycles": overlap_cycles,
        "max_window_ops": max_window_ops,
        "window_time_s": window_time_s,
        "stage_workers": stage_workers,
        "random_seed": random_seed,
        "max_passes": max_passes,
        "sweep": sweep,
        "relax_boundary": relax_boundary,
        "pin_weight": pin_weight,
        "forbid_mnemonics": forbid_mnemonics,
    }
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    if par_win_env > 1 and len(tasks) > 1:
        results = _run_stages_batched_par(
            tasks,
            classes=classes,
            par_windows=par_win_env,
            window_cycles=window_cycles,
            overlap_cycles=overlap_cycles,
            max_window_ops=max_window_ops,
            window_time_s=window_time_s,
            stage_workers=stage_workers,
            random_seed=random_seed,
            max_passes=max_passes,
            sweep=sweep,
            relax_boundary=relax_boundary,
            pin_weight=pin_weight,
            forbid_mnemonics=forbid_mnemonics,
        )
    elif stage_jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=min(stage_jobs, len(tasks)),
            mp_context=mp.get_context("fork"),
        ) as ex:
            results = sorted(ex.map(_run_stage_worker, tasks), key=lambda x: x[0])
    else:
        results = [_run_stage_worker(t) for t in tasks]

    stitched_bundles: list[dict[str, Any]] = []
    stitched_regs: dict[int, int] = {}
    for _, r in results:
        if r.get("status") not in ("OPTIMAL", "FEASIBLE"):
            return None
        for b in r["bundles"]:
            nb = dict(b)
            nb["cycle"] = len(stitched_bundles)
            stitched_bundles.append(nb)
        stitched_regs.update(r.get("value_regs", {}))

    viol = _shadow_schedule_violation(prob, stitched_bundles, stitched_regs)
    if viol:
        return None
    out = {
        "name": prob.name,
        "status": "FEASIBLE",
        "cycles": len(stitched_bundles),
        "stock_cycles": prob.stock_cycles,
        "fill_delay_slots": prob.fill_delay_slots,
        "total_words": sum(b["word_len"] for b in stitched_bundles),
        "value_regs": stitched_regs,
        "bundles": stitched_bundles,
    }
    sat, total = _pin_sat_counts(prob, stitched_bundles)
    if total:
        out["pin_sat"] = f"{sat}/{total}"
    return out


def schedule_block_rolling(
    prob: BlockProblem,
    classes: list[CertifiedClass],
    window_cycles: int = 36,
    overlap_cycles: int = 18,
    max_window_ops: int = 55,
    window_time_s: float = 3.0,
    num_workers: int | None = None,
    random_seed: int | None = 101,
    max_passes: int = 1,
    sweep: str = "fwd",
    relax_boundary: bool = True,
    on_pass: Any | None = None,
    pin_weight: int = 32,
    forbid_mnemonics: frozenset[str] = frozenset(),
    _allow_stage_split: bool = True,
    _init_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Rolling-Window CP-SAT (LNS) over a global initial schedule from Tier 2
    list scheduling. Steps in overlapping windows capped at ~55 ops
    (per NEW_BUILD_TOOLS.md), pinning boundary `live_in`/`live_out` registers
    and monotonically improving makespan + words.

    Supports multiple passes (`max_passes`, stopping early when a pass yields
    no cycle or word improvement) and sweep orders:
      - `fwd`: forward sweeps from cycle 0
      - `rev`: reverse sweeps from the tail backward
      - `alt`: alternating forward / reverse sweeps
      - `fwd_shift`: forward from 0, then forward offset by `step // 2`
    """
    if _allow_stage_split and _env_flag("CPSAT_STAGE_SPLIT", True) and HAS_ORTOOLS:
        res = _schedule_block_stage_split(
            prob, classes, window_cycles, overlap_cycles, max_window_ops,
            window_time_s, num_workers, random_seed, max_passes, sweep,
            relax_boundary, pin_weight, forbid_mnemonics,
        )
        if res is not None:
            return res

    if _init_override is not None:
        init = _init_override
    elif _allow_stage_split and len(prob.insts) <= 1500 and "CPSAT_LIST_MODE" not in os.environ:
        r_st = list_schedule_block(prob, classes, _list_mode_override="stereo")
        r_og = list_schedule_block(prob, classes, _list_mode_override="orig")
        def _rank(r: dict[str, Any]) -> tuple[int, int, int]:
            ok = 0 if r.get("status") in ("OPTIMAL", "FEASIBLE") else 1
            return (ok, r.get("cycles") if r.get("cycles") is not None else 10**9, r.get("total_words", 10**9))
        init = r_og if _rank(r_og) < _rank(r_st) else r_st
    else:
        init = list_schedule_block(prob, classes)
    if init["status"] not in ("OPTIMAL", "FEASIBLE") or not HAS_ORTOOLS:
        return init

    def _expand_empty_cycles(bundles: list[dict[str, Any]], total_cycles: int) -> list[dict[str, Any]]:
        """Pad missing cycle indices with empty NOP placeholders so `cur_bundles[c]`
        stays 1-to-1 with cycle `c` and `min_delta >= 2` gaps (e.g. `setflags -> cond`)
        are never compacted out during rolling window splices."""
        by_c = {int(b["cycle"]): b for b in bundles}
        n_c = max(total_cycles, (max(by_c) + 1) if by_c else 0)
        return [
            by_c[c] if c in by_c else {"cycle": c, "class_hex": "0x0000", "layout": "", "word_len": 1, "ops": []}
            for c in range(n_c)
        ]

    id_to_idx = {inst.inst_id: idx for idx, inst in enumerate(prob.insts)}
    cur_bundles = _expand_empty_cycles(init["bundles"], int(init["cycles"]))
    cur_regs: dict[int, int] = dict(init["value_regs"])

    # Speedup flags (on by default; override with CPSAT_*=0).
    use_fast_index = (_env_flag("CPSAT_PRUNE", True) or os.environ.get("CPSAT_FAST_INDEX") == "1")
    use_dirty_skip = _env_flag("CPSAT_DIRTY_SKIP", True)
    use_lb_skip = _env_flag("CPSAT_LB_SKIP", True)
    par_windows = _env_int("CPSAT_PAR_WINDOWS", _default_par_windows())
    if use_fast_index:
        prob = _prune_problem_candidates(prob)
        id_to_idx = {inst.inst_id: idx for idx, inst in enumerate(prob.insts)}

    # Precompute SSA producer/consumer maps for boundary liveness.
    val_def_id: dict[int, int] = {}
    val_use_ids: dict[int, set[int]] = defaultdict(set)
    for inst in prob.insts:
        for v in inst.outputs:
            val_def_id[v] = inst.inst_id
        for v in inst.inputs:
            val_use_ids[v].add(inst.inst_id)

    # Pre-index deps by src_inst (avoids scanning all 18,374 deps on every window).
    deps_by_src: dict[int, list[DepEdge]] = defaultdict(list)
    for d in prob.deps:
        deps_by_src[d.src_inst].append(d)

    # Cached global live spans (invalidated only when cur_bundles changes).
    _cached_spans: dict[str, Any] = {"valid": False, "inst_cyc": {}, "live_span": {}}

    def _ensure_spans() -> tuple[dict[int, int], dict[int, tuple[int, int]]]:
        if _cached_spans["valid"]:
            return _cached_spans["inst_cyc"], _cached_spans["live_span"]
        inst_cyc: dict[int, int] = {}
        for c_i, b_i in enumerate(cur_bundles):
            for o_i in b_i["ops"]:
                inst_cyc[o_i["inst_id"]] = c_i
        n_b = len(cur_bundles)
        live_span: dict[int, tuple[int, int]] = {}
        for inst_i in prob.insts:
            for vv in inst_i.outputs:
                dc = -1 if vv in prob.live_in else inst_cyc.get(inst_i.inst_id, 0)
                uses = [inst_cyc[u] for u in val_use_ids.get(vv, ()) if u in inst_cyc]
                if vv in prob.live_out:
                    uses.append(n_b)
                live_span[vv] = (dc, max(uses) if uses else dc)
        for vv in prob.live_in:
            if vv not in live_span:
                uses = [inst_cyc[u] for u in val_use_ids.get(vv, ()) if u in inst_cyc]
                if vv in prob.live_out:
                    uses.append(n_b)
                live_span[vv] = (-1, max(uses) if uses else -1)
        _cached_spans["inst_cyc"] = inst_cyc
        _cached_spans["live_span"] = live_span
        _cached_spans["valid"] = True
        return inst_cyc, live_span

    step = max(1, window_cycles - overlap_cycles)

    def _build_window_problem(win_start: int, win_end: int) -> tuple[BlockProblem, dict[int, int], dict[int, list[int]] | None, int] | None:
        win_inst_ids: list[int] = []
        win_orig_cycle: dict[int, int] = {}
        for c in range(win_start, win_end):
            for op in cur_bundles[c]["ops"]:
                iid = op["inst_id"]
                win_inst_ids.append(iid)
                win_orig_cycle[iid] = c - win_start
        if len(win_inst_ids) < 2:
            return None

        win_set = set(win_inst_ids)
        win_insts = [prob.insts[id_to_idx[iid]] for iid in win_inst_ids]
        if use_fast_index:
            win_deps = [
                d for iid in win_inst_ids for d in deps_by_src.get(iid, ())
                if d.dst_inst in win_set
            ]
        else:
            win_deps = [d for d in prob.deps if d.src_inst in win_set and d.dst_inst in win_set]

        old_len = win_end - win_start
        if use_lb_skip:
            lb = _window_lower_bound(win_insts, win_deps)
            if old_len <= lb:
                return None

        # Values defined outside (or live_in) and used inside -> window live_in.
        win_live_in: set[int] = set()
        win_live_out: set[int] = set()
        for inst in win_insts:
            for v in inst.inputs:
                if v not in val_def_id or val_def_id[v] not in win_set:
                    win_live_in.add(v)
            for v in inst.outputs:
                if v in prob.live_out or any(u not in win_set for u in val_use_ids[v]):
                    win_live_out.add(v)

        spanning: set[int] = set()
        if use_fast_index:
            inst_cyc, live_span = _ensure_spans()
            for v, (dc, uc) in live_span.items():
                if v in cur_regs and dc < win_start and uc >= win_end:
                    win_live_in.add(v)
                    win_live_out.add(v)
                    spanning.add(v)
        else:
            before_ids = {o["inst_id"] for b in cur_bundles[:win_start] for o in b["ops"]}
            after_ids = {o["inst_id"] for b in cur_bundles[win_end:] for o in b["ops"]}
            for v in cur_regs:
                d_id = val_def_id.get(v)
                def_before = (v in prob.live_in) or (d_id is not None and d_id not in win_set and d_id in before_ids)
                use_after = (v in prob.live_out) or any(
                    u not in win_set and u in after_ids for u in val_use_ids.get(v, ())
                )
                if def_before and use_after:
                    win_live_in.add(v)
                    win_live_out.add(v)
                    spanning.add(v)

        pin_set = spanning if relax_boundary else (win_live_in | win_live_out)
        pinned = {v: cur_regs[v] for v in pin_set if v in cur_regs}
        for v, r in prob.pinned_regs.items():
            if v in win_live_in or v in win_live_out or any(v in inst.outputs or v in inst.inputs for inst in win_insts):
                pinned[v] = r

        win_allowed: dict[int, list[int]] | None = None
        if relax_boundary:
            unpinned_b = (win_live_in | win_live_out) - set(pinned)
            if unpinned_b:
                inst_cyc, live_span = _ensure_spans()
                win_allowed = {}
                if use_fast_index:
                    # Only inspect values whose span touches [win_start, win_end) or overlaps any unpinned boundary value.
                    min_dc = min((live_span[v][0] for v in unpinned_b if v in live_span), default=win_start)
                    max_uc = max((live_span[v][1] for v in unpinned_b if v in live_span), default=win_end)
                    nearby = [
                        (ov, odc, ouc, cur_regs[ov])
                        for ov, (odc, ouc) in live_span.items()
                        if ov in cur_regs and ouc >= min_dc and odc <= max_uc
                    ]
                    for vv in unpinned_b:
                        if vv not in cur_regs or vv not in live_span:
                            continue
                        dc, uc = live_span[vv]
                        blocked: set[int] = set()
                        for ov, odc, ouc, oreg in nearby:
                            if ov == vv:
                                continue
                            if max(dc, odc) < min(uc + 1, ouc + 1, win_start) or max(dc, odc, win_end) < min(uc + 1, ouc + 1):
                                blocked.add(oreg)
                        free = [r for r in range(NUM_REGS) if r not in blocked]
                        if cur_regs[vv] not in free:
                            free.append(cur_regs[vv])
                        if len(free) <= 1:
                            pinned[vv] = cur_regs[vv]
                        else:
                            win_allowed[vv] = sorted(free)
                else:
                    for vv in unpinned_b:
                        if vv not in cur_regs or vv not in live_span:
                            continue
                        dc, uc = live_span[vv]
                        blocked = set()
                        for ov, (odc, ouc) in live_span.items():
                            if ov == vv or ov not in cur_regs:
                                continue
                            if max(dc, odc) < min(uc + 1, ouc + 1, win_start) or max(dc, odc, win_end) < min(uc + 1, ouc + 1):
                                blocked.add(cur_regs[ov])
                        free = [r for r in range(NUM_REGS) if r not in blocked]
                        if cur_regs[vv] not in free:
                            free.append(cur_regs[vv])
                        if len(free) <= 1:
                            pinned[vv] = cur_regs[vv]
                        else:
                            win_allowed[vv] = sorted(free)

        if win_start == 0:
            win_ec = set(prob.entry_clobbers)
        else:
            win_ec = set()
            for o in cur_bundles[win_start - 1]["ops"]:
                pinst = prob.insts[id_to_idx[o["inst_id"]]]
                if not pinst.clobber_regs:
                    continue
                out_set = set(pinst.outputs)
                out_fixed = {
                    allowed[0]
                    for v, allowed in pinst.candidates[0].fixed_regs
                    if v in out_set and len(allowed) == 1
                }
                for r in pinst.clobber_regs:
                    if 0 <= r < NUM_REGS and r not in out_fixed:
                        win_ec.add(r)
        pinned_in_regs = {pinned[v] for v in win_live_in if v in pinned}
        win_entry_clob = tuple(sorted(win_ec - pinned_in_regs))

        # Cross-boundary latency / min_delta >= 2 preservation:
        # if an instruction before `win_start` feeds an instruction in `win_set` with
        # `min_delta >= 2` (e.g. `setflags -> jmp|cond`, `ldreg_b* -> use`), constrain
        # the consumer's earliest local cycle so rolling windows never compact the gap away.
        win_min_start: dict[int, int] = {}
        win_tail_margin: dict[int, int] = {}
        inst_cyc_all, _ = _ensure_spans()
        for d in prob.deps:
            if d.soft or d.min_delta <= 1:
                continue
            s_in = d.src_inst in win_set
            d_in = d.dst_inst in win_set
            if not s_in and d_in:
                cs = inst_cyc_all.get(d.src_inst)
                if cs is not None and cs < win_start:
                    req = cs + d.min_delta - win_start
                    if req > 0:
                        win_min_start[d.dst_inst] = max(win_min_start.get(d.dst_inst, 0), req)
            elif s_in and not d_in:
                cd = inst_cyc_all.get(d.dst_inst)
                if cd is not None and cd >= win_end:
                    margin = (d.min_delta - 1) - (cd - win_end)
                    if margin > 0:
                        win_tail_margin[d.src_inst] = max(win_tail_margin.get(d.src_inst, 0), margin)
        # Also preserve latency > 0 SSA RAW edges (e.g. `ldreg_b*` latency=1 -> gap 2).
        for inst in win_insts:
            for v in inst.inputs:
                src_id = val_def_id.get(v)
                if src_id is not None and src_id not in win_set:
                    cs = inst_cyc_all.get(src_id)
                    if cs is not None and cs < win_start:
                        src_lat = max((c.latency for c in prob.insts[id_to_idx[src_id]].candidates), default=0)
                        req = cs + 1 + src_lat - win_start
                        if req > 0:
                            win_min_start[inst.inst_id] = max(win_min_start.get(inst.inst_id, 0), req)
            src_lat = max((c.latency for c in inst.candidates), default=0)
            if src_lat > 0:
                for v in inst.outputs:
                    for u_id in val_use_ids.get(v, ()):
                        if u_id not in win_set:
                            cd = inst_cyc_all.get(u_id)
                            if cd is not None and cd >= win_end:
                                margin = src_lat - (cd - win_end)
                                if margin > 0:
                                    win_tail_margin[inst.inst_id] = max(win_tail_margin.get(inst.inst_id, 0), margin)

        sub_prob = BlockProblem(
            name=f"{prob.name}_w{win_start}_{win_end}",
            num_values=prob.num_values,
            insts=win_insts,
            deps=win_deps,
            live_in=sorted(win_live_in),
            live_out=sorted(win_live_out),
            pinned_regs=pinned,
            stock_cycles=old_len,
            entry_clobbers=win_entry_clob,
            min_start=win_min_start,
            tail_margin=win_tail_margin,
        )
        return sub_prob, win_orig_cycle, win_allowed, old_len

    def _optimize_window(win_start: int, win_end: int) -> tuple[bool, int]:
        nonlocal cur_bundles, cur_regs
        built = _build_window_problem(win_start, win_end)
        if built is None:
            return False, win_end - win_start
        sub_prob, win_orig_cycle, win_allowed, old_len = built
        sub_res = schedule_block_cpsat(
            sub_prob,
            classes,
            time_limit_s=window_time_s,
            num_workers=num_workers,
            random_seed=random_seed,
            max_cycles=old_len,
            strict_no_regression=True,
            warm_start=(win_orig_cycle, cur_regs),
            allowed_regs=win_allowed,
            pin_weight=pin_weight,
            forbid_mnemonics=forbid_mnemonics,
            allow_boundary_splits=True,
        )
        if sub_res["status"] in ("OPTIMAL", "FEASIBLE") and sub_res["cycles"] <= old_len:
            old_words = sum(b["word_len"] for b in cur_bundles[win_start:win_end])
            exp_sub = _expand_empty_cycles(sub_res["bundles"], int(sub_res["cycles"]))
            new_words = sum(b["word_len"] for b in exp_sub)
            if sub_res["cycles"] < old_len or new_words < old_words:
                if relax_boundary:
                    checked = _apply_boundary_renames(
                        cur_bundles, cur_regs, win_start, win_end,
                        sub_res["value_regs"], prob, val_def_id, val_use_ids,
                    )
                    if checked is None:
                        return False, old_len
                    updated_bundles, updated_regs = checked
                    cur_bundles = updated_bundles[:win_start] + exp_sub + updated_bundles[win_end:]
                    cur_regs = updated_regs
                else:
                    cur_bundles = cur_bundles[:win_start] + exp_sub + cur_bundles[win_end:]
                    cur_regs.update(sub_res["value_regs"])
                _cached_spans["valid"] = False
                return True, len(exp_sub)
        return False, old_len

    # Dirty-window tracking (Speedup #1a, CPSAT_DIRTY_SKIP=1).
    dirty = [True] * len(cur_bundles)

    def _is_dirty(ws: int, we: int) -> bool:
        if not use_dirty_skip:
            return True
        return any(dirty[ws:we])

    def _mark_dirty_after(ws: int, we: int, new_len: int) -> None:
        nonlocal dirty
        if not use_dirty_skip:
            return
        # Splice dirty slice to match the new bundle length, then mark neighborhood dirty.
        dirty = dirty[:ws] + [True] * new_len + dirty[we:]
        lo = max(0, ws - overlap_cycles)
        hi = min(len(dirty), ws + new_len + overlap_cycles)
        for k in range(lo, hi):
            dirty[k] = True

    def _plan_windows(direction: str, start_off: int) -> list[tuple[int, int]]:
        wins: list[tuple[int, int]] = []
        n_b = len(cur_bundles)
        if direction == "fwd":
            ws = start_off
            while ws < n_b:
                we = ws
                n_ops = 0
                while we < n_b and (we - ws) < window_cycles:
                    nb = len(cur_bundles[we]["ops"])
                    if n_ops and n_ops + nb > max_window_ops:
                        break
                    n_ops += nb
                    we += 1
                wins.append((ws, we))
                if we >= n_b:
                    break
                ws += min(step, max(1, (we - ws) // 2))
        else:
            we = n_b
            while we > 0:
                ws = we
                n_ops = 0
                while ws > 0 and (we - ws) < window_cycles:
                    nb = len(cur_bundles[ws - 1]["ops"])
                    if n_ops and n_ops + nb > max_window_ops:
                        break
                    n_ops += nb
                    ws -= 1
                wins.append((ws, we))
                if ws == 0:
                    break
                we = max(0, ws + max(1, (we - ws) // 2))
        return wins

    # Optional per-pass deterministic time schedule (default 2.5,1.5,1.0,0.8; set "" for wall-clock).
    # For standalone non-stage-split blocks (<= 1500 insts, e.g. k1458_fx), give
    # pass 0/1 a deeper deterministic budget (adds ~1-2s total) without touching
    # multi-stage k42 build times.
    det_sched: list[float] | None = None
    _default_ds = (
        "10.0,6.0,3.0,1.5"
        if (_allow_stage_split and len(prob.insts) <= 1500)
        else _DEFAULT_DET_SCHEDULE
    )
    _ds_env = _env_str("CPSAT_DET_SCHEDULE", _default_ds)
    if _ds_env:
        try:
            det_sched = [float(x.strip()) for x in _ds_env.split(",") if x.strip()]
        except ValueError:
            det_sched = None

    # Create ONE persistent worker pool across all passes/rounds when par_windows > 1
    # and there are at least 2 windows to parallelize (avoids spawning for tiny blocks).
    par_pool = None
    par_w_workers = 1
    if par_windows > 1 and len(_plan_windows("fwd", 0)) >= 2:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        par_w_workers = num_workers if num_workers is not None else _default_num_workers()
        if par_w_workers is None or par_w_workers > 2:
            cores = os.cpu_count() or 4
            par_w_workers = max(1, (cores - 2) // par_windows)
        is_det = bool(os.environ.get("CPSAT_DET_TIME") or det_sched)
        default_ctx = "spawn" if (is_det and par_w_workers > 1) else "fork"
        mp_ctx_name = os.environ.get("CPSAT_MP_CTX", default_ctx)
        par_pool = ProcessPoolExecutor(
            max_workers=par_windows,
            mp_context=mp.get_context(mp_ctx_name),
            initializer=_init_par_pool,
            initargs=(classes,),
        )

    # Disjoint parallel windows leave boundary seams after a single pass; ensure
    # at least 2 passes (with shifted pass 1) when par_pool is active so every
    # seam is repacked.
    eff_passes = max(2, max_passes) if (par_pool is not None and max_passes < 2) else max(1, max_passes)
    eff_sweep = "fwd_shift" if (par_pool is not None and max_passes < 2 and sweep == "fwd") else sweep

    try:
      for p in range(eff_passes):
        before_cycles = len(cur_bundles)
        before_words = sum(b["word_len"] for b in cur_bundles)
        pass_det_time = det_sched[min(p, len(det_sched) - 1)] if det_sched else None

        if eff_sweep == "rev":
            direction = "rev"
            start_off = 0
        elif eff_sweep == "alt":
            direction = "fwd" if p % 2 == 0 else "rev"
            start_off = 0
        elif eff_sweep == "fwd_shift":
            direction = "fwd"
            start_off = 0 if p % 2 == 0 else max(1, step // 2)
        else:
            direction = "fwd"
            start_off = 0

        if par_windows > 1 and par_pool is not None:
            # Speedup #2a: Red-Black (checkerboard) parallel windows on persistent pool.
            all_wins = [w for w in _plan_windows(direction, start_off) if _is_dirty(w[0], w[1])]
            if use_dirty_skip:
                dirty = [False] * len(cur_bundles)
            rounds: list[list[tuple[int, int]]] = []
            remaining = list(all_wins)
            while remaining:
                rnd: list[tuple[int, int]] = []
                next_rem: list[tuple[int, int]] = []
                for ws, we in remaining:
                    if all(we <= rw_s or ws >= rw_e for rw_s, rw_e in rnd):
                        rnd.append((ws, we))
                    else:
                        next_rem.append((ws, we))
                rounds.append(rnd)
                remaining = next_rem

            total_pass_wins = sum(len(rnd) for rnd in rounds)
            bar = _ProgressBar(f"pass {p + 1}/{max(1, max_passes)}", total_pass_wins)
            for rnd in rounds:
                tasks = []
                skipped_wins = 0
                for ws, we in rnd:
                    if we > len(cur_bundles) or ws >= we:
                        skipped_wins += 1
                        continue
                    built = _build_window_problem(ws, we)
                    if built is None:
                        skipped_wins += 1
                        continue
                    sub_prob, win_orig_cycle, win_allowed, old_len = built
                    win_vals = set(sub_prob.live_in) | set(sub_prob.live_out)
                    for _inst in sub_prob.insts:
                        win_vals.update(_inst.inputs)
                        win_vals.update(_inst.outputs)
                    win_regs = {v: cur_regs[v] for v in win_vals if v in cur_regs}
                    tasks.append((
                        ws, we, sub_prob, win_orig_cycle, win_allowed, old_len,
                        window_time_s, par_w_workers, random_seed, pin_weight,
                        forbid_mnemonics, win_regs, pass_det_time,
                    ))
                bar.advance(skipped_wins)
                if not tasks:
                    continue
                results = []
                for item in par_pool.map(_run_par_window_worker, tasks):
                    results.append(item)
                    bar.advance(1)
                results.sort(key=lambda r: -r[0])
                for ws, we, sub_res in results:
                    if sub_res is None:
                        continue
                    old_len = we - ws
                    if sub_res["status"] in ("OPTIMAL", "FEASIBLE") and sub_res["cycles"] <= old_len:
                        old_words = sum(b["word_len"] for b in cur_bundles[ws:we])
                        exp_sub = _expand_empty_cycles(sub_res["bundles"], int(sub_res["cycles"]))
                        new_words = sum(b["word_len"] for b in exp_sub)
                        if sub_res["cycles"] < old_len or new_words < old_words:
                            if relax_boundary:
                                checked = _apply_boundary_renames(
                                    cur_bundles, cur_regs, ws, we,
                                    sub_res["value_regs"], prob, val_def_id, val_use_ids,
                                )
                                if checked is None:
                                    continue
                                updated_bundles, updated_regs = checked
                                cur_bundles = updated_bundles[:ws] + exp_sub + updated_bundles[we:]
                                cur_regs = updated_regs
                            else:
                                cur_bundles = cur_bundles[:ws] + exp_sub + cur_bundles[we:]
                                cur_regs.update(sub_res["value_regs"])
                            _cached_spans["valid"] = False
                            _mark_dirty_after(ws, we, len(exp_sub))
            bar.finish()
        elif direction == "fwd":
            # Track which windows are dirty before clearing for this pass.
            prev_dirty = list(dirty)
            if use_dirty_skip:
                dirty = [False] * len(cur_bundles)
            win_start = start_off
            while win_start < len(cur_bundles):
                win_end = win_start
                n_ops = 0
                while win_end < len(cur_bundles) and (win_end - win_start) < window_cycles:
                    nb = len(cur_bundles[win_end]["ops"])
                    if n_ops and n_ops + nb > max_window_ops:
                        break
                    n_ops += nb
                    win_end += 1
                if use_dirty_skip and not any(prev_dirty[win_start:win_end]):
                    if win_end >= len(cur_bundles):
                        break
                    win_start += min(step, max(1, (win_end - win_start) // 2))
                    continue
                improved, new_len = _optimize_window(win_start, win_end)
                if improved:
                    _mark_dirty_after(win_start, win_end, new_len)
                    # Keep prev_dirty length aligned with cur_bundles.
                    if use_dirty_skip:
                        prev_dirty = prev_dirty[:win_start] + [True] * new_len + prev_dirty[win_end:]
                    if win_start + new_len >= len(cur_bundles):
                        break
                    win_start += max(1, new_len // 2)
                    continue
                if win_end >= len(cur_bundles):
                    break
                win_start += min(step, max(1, (win_end - win_start) // 2))
        else:
            prev_dirty = list(dirty)
            if use_dirty_skip:
                dirty = [False] * len(cur_bundles)
            win_end = len(cur_bundles)
            while win_end > 0:
                win_start = win_end
                n_ops = 0
                while win_start > 0 and (win_end - win_start) < window_cycles:
                    nb = len(cur_bundles[win_start - 1]["ops"])
                    if n_ops and n_ops + nb > max_window_ops:
                        break
                    n_ops += nb
                    win_start -= 1
                if use_dirty_skip and not any(prev_dirty[win_start:win_end]):
                    if win_start == 0:
                        break
                    win_end = max(0, win_start + max(1, (win_end - win_start) // 2))
                    continue
                improved, new_len = _optimize_window(win_start, win_end)
                if improved:
                    _mark_dirty_after(win_start, win_end, new_len)
                    if use_dirty_skip:
                        prev_dirty = prev_dirty[:win_start] + [True] * new_len + prev_dirty[win_end:]
                if win_start == 0:
                    break
                span = new_len if improved else (win_end - win_start)
                win_end = max(0, win_start + max(1, span // 2))

        after_cycles = len(cur_bundles)
        after_words = sum(b["word_len"] for b in cur_bundles)
        if on_pass is not None:
            on_pass(p, direction, start_off, before_cycles, before_words, after_cycles, after_words)
        if after_cycles >= before_cycles and after_words >= before_words:
            break
    finally:
        if par_pool is not None:
            par_pool.shutdown(wait=True)

    # Renumber cycle indices cleanly (keeping empty-cycle `ops: []` stall NOP
    # bundles intact so `emit_asm.py` emits `0x0001` for `min_delta >= 2` gaps).
    total_cycles = len(cur_bundles)
    for idx, b in enumerate(cur_bundles):
        b["cycle"] = idx
    viol = _shadow_schedule_violation(prob, cur_bundles, cur_regs)
    if viol:
        return {
            "name": prob.name,
            "status": "INFEASIBLE",
            "cycles": None,
            "bundles": [],
            "f6_lifo_violation": viol,
        }
    out = {
        "name": prob.name,
        "status": "FEASIBLE",
        "cycles": total_cycles,
        "stock_cycles": prob.stock_cycles,
        "fill_delay_slots": prob.fill_delay_slots,
        "total_words": sum(b["word_len"] for b in cur_bundles),
        "value_regs": cur_regs,
        "bundles": cur_bundles,
    }
    sat, total = _pin_sat_counts(prob, cur_bundles)
    if total:
        out["pin_sat"] = f"{sat}/{total}"
    return out


def _build_schedule_output(
    prob: BlockProblem,
    bundles_ops: list[tuple[CertifiedClass, int, list[int]]],
    chosen_cand: list[int],
    solved_regs: dict[int, int],
    status_name: str,
    allow_boundary_splits: bool = False,
) -> dict[str, Any]:
    bundles_out = []
    total_words = 0
    for t, (cls, body_len, ops_t) in enumerate(bundles_ops):
        scheduled_ops = []
        ref_ops = []
        imm_entries: list[tuple[int, int, int]] = []
        n_mac = n_jmp = 0

        for i in ops_t:
            inst = prob.insts[i]
            cand = inst.candidates[chosen_cand[i]]
            if cand.unit == "M":
                n_mac += 1
            n_jmp += _jmp_slot_weight(cand.mnemonic)
            if cand.uses_ref:
                ref_ops.append(inst.inst_id)
            for idx_b, bsz in enumerate(cand.imm_byte_sizes):
                imm_entries.append((bsz, inst.inst_id, idx_b))
            scheduled_ops.append(
                {
                    "inst_id": inst.inst_id,
                    "unit": cand.unit,
                    "mnemonic": cand.mnemonic,
                    "in_regs": [solved_regs[v] for v in inst.inputs],
                    "out_regs": [solved_regs[v] for v in inst.outputs],
                    "cond_cc": inst.cond_cc,
                    "cond_negate": inst.cond_negate,
                }
            )

        ref_offsets = {inst_id: 2 * (n_mac + idx) for idx, inst_id in enumerate(ref_ops)}
        cursor = 2 * (n_mac + len(ref_ops) + n_jmp)
        imm_offsets: dict[str, int] = {}
        for bsz, inst_id, imm_idx in sorted(imm_entries, key=lambda x: (x[0], x[1], x[2])):
            imm_offsets[f"{inst_id}:{imm_idx}"] = cursor
            cursor += bsz

        word_len = 1 + body_len
        total_words += word_len
        bundles_out.append(
            {
                "cycle": t,
                "class_hex": cls.class_hex,
                "layout": cls.layout,
                "body_len": body_len,
                "word_len": word_len,
                "ops": scheduled_ops,
                "ref_byte_offsets": ref_offsets,
                "imm_byte_offsets": imm_offsets,
            }
        )

    viol = _shadow_schedule_violation(prob, bundles_out, solved_regs,
                                      allow_boundary_splits)
    if viol:
        # Never emit a schedule that breaks the per-register f6 LIFO law:
        # fail the solve (all fallbacks route through this builder, so no
        # list / in-order / rolling fallback can silently drop the law).
        return {
            "name": prob.name,
            "status": "INFEASIBLE",
            "cycles": None,
            "bundles": [],
            "f6_lifo_violation": viol,
        }
    return {
        "name": prob.name,
        "status": status_name,
        "cycles": len(bundles_out),
        "stock_cycles": prob.stock_cycles,
        "fill_delay_slots": prob.fill_delay_slots,
        "total_words": total_words,
        "value_regs": solved_regs,
        "bundles": bundles_out,
    }


def schedule_block(
    prob: BlockProblem,
    classes: list[CertifiedClass],
    mode: str = "auto",
    time_limit_s: float = 10.0,
    num_workers: int | None = None,
    random_seed: int | None = 101,
    max_cycles: int | None = None,
    strict_no_regression: bool = True,
    window_threshold: int = 100,
    window_time_s: float | None = None,
    max_passes: int = 1,
    sweep: str = "fwd",
    relax_boundary: bool = True,
    cpsat_small_blocks: bool = False,
    window_cycles: int = 36,
    overlap_cycles: int = 18,
    max_window_ops: int = 55,
    pin_weight: int = 32,
    forbid_mnemonics: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    if mode == "list" or not HAS_ORTOOLS:
        return list_schedule_block(prob, classes)
    if mode in ("rolling", "auto") and (
        len(prob.insts) > window_threshold or not cpsat_small_blocks
    ):
        wt = window_time_s if window_time_s is not None else min(3.0, time_limit_s)
        return schedule_block_rolling(
            prob,
            classes,
            window_time_s=wt,
            num_workers=num_workers,
            random_seed=random_seed,
            max_passes=max_passes,
            sweep=sweep,
            relax_boundary=relax_boundary,
            window_cycles=window_cycles,
            overlap_cycles=overlap_cycles,
            max_window_ops=max_window_ops,
            pin_weight=pin_weight,
            forbid_mnemonics=forbid_mnemonics,
        )
    # Small block under `rolling` with `cpsat_small_blocks`: full CP-SAT; fall back
    # to a rolling window if a tight model (clobber-injected loops) says INFEASIBLE.
    if mode == "rolling":
        res = schedule_block_cpsat(
            prob,
            classes,
            time_limit_s=time_limit_s,
            num_workers=num_workers,
            random_seed=random_seed,
            max_cycles=max_cycles,
            strict_no_regression=strict_no_regression,
            pin_weight=pin_weight,
            forbid_mnemonics=forbid_mnemonics,
        )
        if res.get("status") == "INFEASIBLE":
            return schedule_block_rolling(
                prob,
                classes,
                window_time_s=window_time_s if window_time_s is not None else min(3.0, time_limit_s),
                num_workers=num_workers,
                random_seed=random_seed,
                max_passes=max_passes,
                sweep=sweep,
                relax_boundary=relax_boundary,
                window_cycles=window_cycles,
                overlap_cycles=overlap_cycles,
                max_window_ops=max_window_ops,
            )
        return res
    return schedule_block_cpsat(
        prob,
        classes,
        time_limit_s=time_limit_s,
        num_workers=num_workers,
        random_seed=random_seed,
        max_cycles=max_cycles,
        strict_no_regression=strict_no_regression,
        pin_weight=pin_weight,
        forbid_mnemonics=forbid_mnemonics,
    )


def schedule_kernel_blocks(
    raw_blocks: list[dict[str, Any]],
    classes: list[CertifiedClass],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Schedule all basic blocks of a kernel, propagating cross-block live value register pins."""
    global_regs: dict[int, int] = {}
    results: list[dict[str, Any]] = []

    def _apply_pins(prob: BlockProblem) -> None:
        for v in set(prob.live_in) | set(prob.live_out):
            if v in global_regs and v not in prob.pinned_regs:
                prob.pinned_regs[v] = global_regs[v]
        # Bind materialized block-parameter copies (`branch_val` / `JumpTarget::args`)
        # to the merge block's parameter register when already chosen by an earlier arm.
        for arg_v, param_v in prob.param_binds:
            if param_v in global_regs and arg_v not in prob.pinned_regs:
                prob.pinned_regs[arg_v] = global_regs[param_v]

    for raw_b in raw_blocks:
        prob = parse_block_problem(raw_b)
        _apply_pins(prob)
        sched = schedule_block(prob, classes, **kwargs)
        if sched.get("status") == "INFEASIBLE" and any(
            d.get("exact_delta") == 0 and d.get("soft") for d in raw_b.get("deps", [])
        ):
            # Stereo-pair co-locate pins are preferences (objective reward);
            # if the model is still INFEASIBLE (e.g. regalloc pressure), drop
            # ONLY the soft pins - hardware-mandated exact edges (cmp ->
            # `setflags` co-scheduling) must survive - and re-solve.
            stripped = dict(raw_b)
            stripped["deps"] = [
                d
                for d in raw_b.get("deps", [])
                if not (d.get("exact_delta") == 0 and d.get("soft"))
            ]
            prob = parse_block_problem(stripped)
            _apply_pins(prob)
            sched = schedule_block(prob, classes, **kwargs)
            sched["pins_stripped"] = True
        if (
            sched.get("status") == "INFEASIBLE"
            and HAS_ORTOOLS
            and len(prob.insts) <= 64
        ):
            # Small successor blocks with inherited cross-block `pinned_regs`
            # can exhaust the greedy in-order packing ladder even when a valid
            # coloring exists; fall back to exact CP-SAT (Item 2.2).
            exact_kw = dict(kwargs)
            exact_kw["mode"] = "cpsat"
            exact_kw["strict_no_regression"] = False
            sched_exact = schedule_block(prob, classes, **exact_kw)
            if sched_exact.get("status") in ("OPTIMAL", "FEASIBLE"):
                sched = sched_exact
                sched["exact_pin_fallback"] = True
        fb = _forbidden_mnemonics(prob)
        if (
            fb
            and sched.get("status") in ("OPTIMAL", "FEASIBLE")
            and _forbidden_picks(prob, sched.get("bundles", ()))
        ):
            # A time-limit/rolling solution picked an `emit_forbidden`
            # candidate-only encoding (e.g. DSP5 `add3`), which `emit_asm.py`
            # rejects at link time. Re-solve the block with those encodings
            # hard-excluded: legal alternatives (`sum8`, `mac_p1p2c0`) exist,
            # so the link guard no longer flakes. Normal solves (never any
            # pick, e.g. all certified k42 runs) pay nothing.
            sched = schedule_block(
                prob, classes, forbid_mnemonics=frozenset(fb), **kwargs
            )
            sched["forbidden_repair"] = True
        vr = sched.get("value_regs", {})
        for v_k, reg in vr.items():
            global_regs[int(v_k)] = int(reg)
        # First incoming arm to a merge block fixes the target block param's register.
        for arg_v, param_v in prob.param_binds:
            if param_v not in global_regs and arg_v in vr:
                global_regs[param_v] = int(vr[arg_v])
        results.append(sched)
    return results


# =============================================================================
# 7. CLI Entry Point
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="3-tier CP-SAT VLIW scheduler + regalloc for BMC DSP")
    ap.add_argument("--isa", type=Path, required=True, help="Path to isa.json")
    ap.add_argument("--block", type=Path, required=True, help="Path to BlockProblem or ExportedKernel JSON")
    ap.add_argument("--out", type=Path, help="Output schedule JSON (default: stdout)")
    ap.add_argument("--mode", choices=("auto", "cpsat", "rolling", "list"), default="auto")
    ap.add_argument("--time-limit", type=float, default=10.0, help="CP-SAT timeout in seconds")
    ap.add_argument("--window-time", type=float, default=None, help="Per-window timeout in seconds for Tier 3 rolling CP-SAT (default: min(3.0, --time-limit))")
    ap.add_argument("--passes", type=int, default=1, help="Max rolling passes for Tier 3 (stops early if no improvement)")
    ap.add_argument("--window-cycles", type=int, default=36, help="Rolling window size in bundles/cycles (Tier 3)")
    ap.add_argument("--overlap-cycles", type=int, default=18, help="Rolling window overlap in bundles/cycles (Tier 3)")
    ap.add_argument("--max-window-ops", type=int, default=55, help="Rolling window op cap (Tier 3)")
    ap.add_argument("--sweep", choices=("fwd", "rev", "alt", "fwd_shift"), default="fwd", help="Sweep direction pattern for Tier 3 rolling passes")
    ap.add_argument("--no-relax-boundary", action="store_true", help="Hard-pin all window live_in/live_out registers instead of relaxing non-spanning boundaries")
    ap.add_argument("--workers", type=int, default=None, help="CP-SAT parallel search workers (default: cpu_count - 2 if >= 4, else OR-Tools default)")
    ap.add_argument("--seed", type=int, default=101, help="CP-SAT solver random_seed for reproducible schedules (default: 101)")
    ap.add_argument("--max-cycles", type=int, default=None, help="Explicit cycle horizon override")
    ap.add_argument("--pin-weight", type=int, default=32, help="Objective reward per satisfied stereo pin (in word units; 0 disables). Pins are breakable preferences (default 32)")
    ap.add_argument("--allow-regression", action="store_true", help="Do not cap at stock_cycles")
    args = ap.parse_args()

    classes = load_certified_classes(args.isa)
    raw = json.loads(args.block.read_text(encoding="utf-8"))

    # Accept either a single BlockProblem or an ExportedKernel (`{"blocks": [...]}`).
    if "blocks" in raw:
        results = schedule_kernel_blocks(
            raw["blocks"],
            classes,
            mode=args.mode,
            time_limit_s=args.time_limit,
            num_workers=args.workers,
            random_seed=args.seed,
            max_cycles=args.max_cycles,
            strict_no_regression=not args.allow_regression,
            window_time_s=args.window_time,
            max_passes=args.passes,
            sweep=args.sweep,
            relax_boundary=not args.no_relax_boundary,
            window_cycles=args.window_cycles,
            overlap_cycles=args.overlap_cycles,
            max_window_ops=args.max_window_ops,
            pin_weight=args.pin_weight,
        )
        ok = all(r["status"] in ("OPTIMAL", "FEASIBLE") for r in results)
        payload = json.dumps({"name": raw.get("name", ""), "blocks": results}, indent=2)
    else:
        prob = parse_block_problem(raw)
        result = schedule_block(
            prob,
            classes,
            mode=args.mode,
            time_limit_s=args.time_limit,
            num_workers=args.workers,
            random_seed=args.seed,
            max_cycles=args.max_cycles,
            strict_no_regression=not args.allow_regression,
            window_time_s=args.window_time,
            max_passes=args.passes,
            sweep=args.sweep,
            relax_boundary=not args.no_relax_boundary,
            window_cycles=args.window_cycles,
            overlap_cycles=args.overlap_cycles,
            max_window_ops=args.max_window_ops,
            pin_weight=args.pin_weight,
        )
        fb = _forbidden_mnemonics(prob)
        if (
            fb
            and result["status"] in ("OPTIMAL", "FEASIBLE")
            and _forbidden_picks(prob, result.get("bundles", ()))
        ):
            # Same `emit_forbidden` repair as `schedule_kernel_blocks`.
            result = schedule_block(
                prob,
                classes,
                mode=args.mode,
                time_limit_s=args.time_limit,
                num_workers=args.workers,
                random_seed=args.seed,
                max_cycles=args.max_cycles,
                strict_no_regression=not args.allow_regression,
                window_time_s=args.window_time,
                max_passes=args.passes,
                sweep=args.sweep,
                relax_boundary=not args.no_relax_boundary,
                window_cycles=args.window_cycles,
                overlap_cycles=args.overlap_cycles,
                max_window_ops=args.max_window_ops,
                pin_weight=args.pin_weight,
                forbid_mnemonics=frozenset(fb),
            )
            result["forbidden_repair"] = True
        ok = result["status"] in ("OPTIMAL", "FEASIBLE")
        payload = json.dumps(result, indent=2)

    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
