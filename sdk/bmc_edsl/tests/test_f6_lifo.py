"""Per-register f6 shadow-stack LIFO law in the CP-SAT scheduler (law 25, probes v25-v28).

Offline proofs (no device, no cargo):

* crossing windows (p0 < p1 < q0 < q1) pinned to one register are INFEASIBLE;
* depth-3 nesting on one register is feasible, depth-4 is INFEASIBLE (MAX_F6_DEPTH = 3);
* coincident endpoints (same-cycle PUSH/PUSH, POP/PUSH, POP/POP) on one register
  are INFEASIBLE (strict +1 separations);
* the same shapes are FEASIBLE across registers (independent hardware stacks)
  and the solver is forced to split registers (crossing) / cap depth per
  register (depth-4);
* structural pairing is STRICT on the explicit candidate `f6_y` selector
  (2026-12-26): Y=0 PUSH needs exactly one Y=1 POP consumer, Y=1 POP needs
  exactly one Y=0 in-block producer, self-consuming / predicated /
  multi-candidate stack ops raise ShadowPairingError; Y=2 (SWAP - mutates
  rD AND top-of-stack, ordering vs the window not yet constrained) is
  excluded from the POP count (the law25 save+pop+swap shape forms one
  window), Y=3..f spellings pass through, and a LEGACY prog.json whose f6
  candidates carry no f6_y warns once per block and keeps the old shape
  heuristic (byte-stable relinks of pre-2026-12-26 exports).
* the Tier-2 list-schedule fallback cannot drop the law: an ABAB block scheduled
  with mode="list" is rejected by the post-schedule law check;
* CARVED rolling windows (allow_boundary_splits=True) tolerate a shadow window
  wider than the slice: a PUSH whose token is live_out and a POP whose token
  is live_in pass through; every other mismatch and every full-block solve
  (default False) keeps the strict rules (2026-12-26 K-sweep regression);
* a horizon below the RAW critical path returns the graceful INFEASIBLE
  contract (hard cap) or is raised to the critical path (carved/search-bound
  caps), never an uncaught Invalid-model exception from NewIntVar(es, ls).

    python3 -m unittest discover -s sdk/bmc_edsl/tests -p "test_*.py"
"""

import contextlib
import io
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
BMC = os.path.dirname(HERE)                      # sdk/bmc_edsl/
RPR = os.path.dirname(os.path.dirname(BMC))      # repo root
sys.path.insert(0, os.path.join(BMC, "sched"))

import cpsat_sched as cs  # noqa: E402

from pathlib import Path

ISA_JSON = Path(RPR) / "asm" / "isa.json"


def _classes():
    return cs.load_certified_classes(ISA_JSON)


def _push(iid, src, tok, y=0):
    return cs.InstNode(
        inst_id=iid, inputs=(src,), outputs=(tok,),
        candidates=(cs.Candidate("f6", "B", rmw_pairs=((src, tok),), f6_y=y),),
    )


def _pop(iid, tok, dst, y=1):
    return cs.InstNode(
        inst_id=iid, inputs=(tok,), outputs=(dst,),
        candidates=(cs.Candidate("f6", "B", rmw_pairs=((tok, dst),), f6_y=y),),
    )


def _def(iid, v):
    return cs.InstNode(
        inst_id=iid, inputs=(), outputs=(v,),
        candidates=(cs.Candidate("mov", "B"),),
    )


def _block(insts, deps, pinned=None, name="f6_blk", live_in=(), live_out=()):
    return cs.BlockProblem(
        name=name,
        num_values=1000,
        insts=insts,
        deps=deps,
        live_in=list(live_in),
        live_out=list(live_out),
        pinned_regs=dict(pinned or {}),
    )


def _pair_insts(k):
    """Instruction ids per pair k: def=100+k, PUSH=200+k, POP=300+k; values: src=10k, tok=10k+1, dst=10k+2."""
    return (
        _def(100 + k, 10 * k),
        _push(200 + k, 10 * k, 10 * k + 1),
        _pop(300 + k, 10 * k + 1, 10 * k + 2),
    )


def _dep(a, b, delta=1):
    return cs.DepEdge(src_inst=a, dst_inst=b, min_delta=delta)


def _nested_block(n, pinned, extra_serial=True):
    """n windows forced into the nesting order p0 < p1 < ... < pn-1 < qn-1 < ... < q0."""
    insts, deps = [], []
    for k in range(n):
        insts.extend(_pair_insts(k))
        if k > 0:
            deps.append(_dep(200 + k - 1, 200 + k))       # p(k-1) < p(k)
    for k in range(n - 1):
        deps.append(_dep(300 + n - 1 - k, 300 + n - 2 - k))  # q(n-1-k) < q(n-2-k)
    return _block(insts, deps, pinned)


def _crossing_block(pinned):
    """Forces p0 < p1 < q0 < q1: crossing on one register, legal across registers."""
    insts = list(_pair_insts(0)) + list(_pair_insts(1))
    deps = [
        _dep(200, 201),   # p0 < p1
        _dep(201, 300),   # p1 < q0  (crosses with RAW 200 -> 300: p0 < q0, and RAW 201 -> 301)
        _dep(300, 301),   # q0 < q1
    ]
    return _block(insts, deps, pinned)


class F6LifoModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classes = _classes()

    def solve(self, prob, seed=101):
        return cs.schedule_block(
            prob, self.classes, mode="auto", cpsat_small_blocks=True,
            time_limit_s=8.0, num_workers=1, random_seed=seed,
        )

    def test_abab_crossing_same_register_infeasible(self):
        res = self.solve(_crossing_block({1: 3, 11: 3}))
        self.assertEqual(res["status"], "INFEASIBLE")

    def test_depth3_same_register_feasible(self):
        res = self.solve(_nested_block(3, {1: 3, 11: 3, 21: 3}))
        self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))
        self.assertIsNone(
            cs._shadow_schedule_violation(
                _nested_block(3, {1: 3, 11: 3, 21: 3}), res["bundles"], res["value_regs"]
            )
        )

    def test_depth4_same_register_infeasible(self):
        res = self.solve(_nested_block(4, {1: 3, 11: 3, 21: 3, 31: 3}))
        self.assertEqual(res["status"], "INFEASIBLE")

    def test_same_cycle_same_register_collision_infeasible(self):
        insts = list(_pair_insts(0)) + list(_pair_insts(1))
        deps = [cs.DepEdge(src_inst=200, dst_inst=201, min_delta=1, exact_delta=0)]
        res = self.solve(_block(insts, deps, {1: 3, 11: 3}))
        self.assertEqual(res["status"], "INFEASIBLE")

    def test_crossing_cross_register_feasible(self):
        res = self.solve(_crossing_block({1: 3, 11: 4}))
        self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))
        regs = res["value_regs"]
        self.assertNotEqual(regs[1], regs[11])

    def test_depth4_unpinned_feasible_with_split_registers(self):
        res = self.solve(_nested_block(4, {}))
        self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))
        regs = res["value_regs"]
        tok_regs = [regs[10 * k + 1] for k in range(4)]
        self.assertGreater(len(set(tok_regs)), 1)
        # No register may carry a depth-4 nest: the deepest token is enclosed
        # by at most MAX_F6_DEPTH - 1 same-register windows.
        cyc = {
            o["inst_id"]: b["cycle"]
            for b in res["bundles"] for o in b["ops"]
        }
        for k in range(4):
            r = tok_regs[k]
            enc = sum(
                1 for j in range(4)
                if j != k and tok_regs[j] == r
                and cyc[200 + j] < cyc[200 + k] and cyc[300 + k] < cyc[300 + j]
            )
            self.assertLessEqual(enc, cs.MAX_F6_DEPTH - 1)

    def test_single_pair_zero_overhead(self):
        insts = list(_pair_insts(0))
        self.assertEqual(cs.MAX_F6_DEPTH, 3)
        res = self.solve(_block(insts, [], {1: 3}))
        self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))


class F6PairingInvariantTests(unittest.TestCase):
    """Explicit-f6_y strict pairing (2026-12-26): Y=0 PUSH / Y=1 POP form
    1:1 windows ONLY; unpaired PUSH (0 or >=2 POP consumers), POP without a
    PUSH producer, multi-candidate / predicated stack ops all raise.
    Y=2 (SWAP, mutates rD + top-of-stack, ordering not yet constrained) is
    excluded from the POP-consumer count; Y=3..f spellings pass through."""

    def test_inert_f6_spellings_pass_through(self):
        # Y=3..7 + Y=0xb/0xc: non-stack / opaque spellings (Y=c..f is
        # (rD + h(Y-8)) mod 512): no window, no consumer requirement.
        for y in (3, 4, 6, 7, 0xb, 0xc):
            insts = [_def(100, 0), _push(200, 0, 1, y=y), _def(101, 5)]
            prob = _block(insts, [])
            self.assertEqual(cs.match_shadow_pairs(prob), [], f"Y={y:#x}")

    def test_push_without_pop_rejected(self):
        # Strict Y rule replaces the legacy "feeds only ordinary ops =
        # plain op" pass-through: an unpaired PUSH drains the stack (stacks
        # persist across loads).
        insts = [_def(100, 0), _push(200, 0, 1), _def(101, 5)]
        prob = _block(insts, [])
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_push_with_two_pops_rejected(self):
        insts = [_def(100, 0), _push(200, 0, 1), _pop(300, 1, 2), _pop(301, 1, 3)]
        prob = _block(insts, [])
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_law25_shape_push_pop_swap_window_forms(self):
        # law25 pin shape: one Y=0, one Y=1, one Y=2 (SWAP) on one token:
        # Y=2 is excluded from the POP count -> exactly one window (push,pop);
        # the SWAP passes through (its LIFO ordering is open law work).
        swap = cs.InstNode(
            inst_id=301, inputs=(1,), outputs=(3,),
            candidates=(cs.Candidate("f6", "B", rmw_pairs=((1, 3),), f6_y=2),),
        )
        insts = [_def(100, 0), _push(200, 0, 1), _pop(300, 1, 2), swap]
        prob = _block(insts, [])
        pairs = cs.match_shadow_pairs(prob)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0].push_idx, pairs[0].pop_idx, pairs[0].token), (1, 2, 1))

    def test_pop_from_plain_mov_rejected(self):
        insts = [_def(100, 0), _pop(300, 0, 2)]  # POP fed by a mov-defined value
        prob = _block(insts, [])
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_pop_from_live_in_rejected_cleanly(self):
        # Token with NO in-block producer (cross-block live_in): a clean
        # ShadowPairingError, never a KeyError.
        prob = _block([_pop(300, 5, 2)], [], live_in=(5,))
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_multi_candidate_f6_role_rejected(self):
        # A Y=0/1 f6 candidate at a NON-FIRST position is still a stack op:
        # the single-candidate law rejects it.
        multi = cs.InstNode(
            inst_id=200, inputs=(0,), outputs=(1,),
            candidates=(
                cs.Candidate("mov", "B"),
                cs.Candidate("f6", "B", rmw_pairs=((0, 1),), f6_y=0),
            ),
        )
        prob = _block([_def(100, 0), multi, _pop(300, 1, 2)], [])
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_self_consuming_f6_rejected(self):
        self_loop = cs.InstNode(
            inst_id=200, inputs=(1,), outputs=(1,),
            candidates=(cs.Candidate("f6", "B", rmw_pairs=((1, 1),), f6_y=0),),
        )
        prob = _block([self_loop], [])
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_parse_block_problem_rejects_self_consuming(self):
        raw = {
            "name": "bad",
            "num_values": 10,
            "insts": [
                {"inst_id": 200, "inputs": [1], "outputs": [1],
                 "candidates": [{"mnemonic": "f6", "unit": "B",
                                 "rmw_pairs": [[1, 1]], "f6_y": 0}]},
            ],
        }
        with self.assertRaises(cs.ShadowPairingError):
            cs.parse_block_problem(raw)

    def test_predicated_f6_rejected(self):
        p = _push(200, 0, 1)
        pred_push = cs.InstNode(
            inst_id=200, inputs=(0,), outputs=(1,),
            candidates=(cs.Candidate("f6", "B", rmw_pairs=((0, 1),), f6_y=0),),
            cond_cc=2,
        )
        prob = _block([_def(100, 0), pred_push, _pop(300, 1, 2)], [])
        self.assertIsNone(p.cond_cc)
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_balanced_pair_accepted(self):
        prob = _block([_def(100, 0), _push(200, 0, 1), _pop(300, 1, 2)], [])
        pairs = cs.match_shadow_pairs(prob)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0].push_idx, pairs[0].pop_idx, pairs[0].token), (1, 2, 1))

    def test_legacy_missing_f6_y_warns_once_and_keeps_shape_rules(self):
        # f6 candidates with f6_y=None (legacy prog.json): ONE stderr warning
        # per block, and the pre-2026-12-26 shape heuristic is preserved
        # (balanced pair found; 2-reader slot passes through unconstrained).
        legacy_push = cs.InstNode(
            inst_id=200, inputs=(0,), outputs=(1,),
            candidates=(cs.Candidate("f6", "B", rmw_pairs=((0, 1),)),),
        )
        prob = _block([_def(100, 0), legacy_push, _pop(300, 1, 2, y=None)],
                      [], name="legacy_warn_once")
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            pairs = cs.match_shadow_pairs(prob)
            pairs2 = cs.match_shadow_pairs(prob)  # 2nd call: no re-warn
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs, pairs2)
        self.assertEqual(buf.getvalue().count("legacy prog.json"), 1)
        # Legacy multi-reader slot (POP + POP) still passes through (no error).
        legacy2 = _block(
            [_def(100, 0),
             cs.InstNode(inst_id=200, inputs=(0,), outputs=(1,),
                         candidates=(cs.Candidate("f6", "B", rmw_pairs=((0, 1),)),)),
             _pop(300, 1, 2, y=None), _pop(301, 1, 3, y=None)],
            [], name="legacy_multi_reader")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cs.match_shadow_pairs(legacy2), [])
        # And the legacy self-consuming shape still raises.
        self_loop = cs.InstNode(
            inst_id=200, inputs=(1,), outputs=(1,),
            candidates=(cs.Candidate("f6", "B", rmw_pairs=((1, 1),)),),
        )
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(cs.ShadowPairingError):
                cs.match_shadow_pairs(_block([self_loop], [], name="legacy_self"))


class ShadowBoundarySplitTests(unittest.TestCase):
    """Carved rolling-window slices (2026-12-26 K-sweep regression): a shadow
    window wider than a rolling window leaves one endpoint OUTSIDE the slice.
    With allow_boundary_splits=True the split endpoint passes through iff the
    token is live_out (PUSH side) / live_in (POP side); every other mismatch
    (PUSH token not live_out, POP fed by an in-slice non-f6 def, >= 2 POPs)
    still raises, and the full-block default (False) stays strict."""

    def test_carved_push_with_live_out_token_passes(self):
        insts = [_def(100, 0), _push(200, 0, 7)]
        prob = _block(insts, [], name="carve_push", live_out=(7,))
        self.assertEqual(
            cs.match_shadow_pairs(prob, allow_boundary_splits=True), [])

    def test_carved_pop_with_live_in_token_passes(self):
        insts = [_pop(300, 7, 2), _def(101, 5)]
        prob = _block(insts, [], name="carve_pop", live_in=(7,))
        self.assertEqual(
            cs.match_shadow_pairs(prob, allow_boundary_splits=True), [])

    def test_carved_push_without_live_out_raises(self):
        # Token 7 dies inside the slice (no POP, not live_out): producer bug.
        insts = [_def(100, 0), _push(200, 0, 7), _def(101, 5)]
        prob = _block(insts, [], name="carve_push_dead")
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob, allow_boundary_splits=True)

    def test_carved_pop_from_inslice_mov_raises(self):
        # Token 7 has an IN-SLICE non-f6 def: not a boundary split (the
        # live_in fallback needs NO in-slice owner at all).
        insts = [_def(100, 7), _pop(300, 7, 2)]
        prob = _block(insts, [], name="carve_pop_mov", live_in=(7,))
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob, allow_boundary_splits=True)

    def test_full_block_live_out_push_still_raises(self):
        insts = [_def(100, 0), _push(200, 0, 7)]
        prob = _block(insts, [], name="full_push", live_out=(7,))
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)

    def test_full_block_live_in_pop_still_raises(self):
        insts = [_pop(300, 7, 2)]
        prob = _block(insts, [], name="full_pop", live_in=(7,))
        with self.assertRaises(cs.ShadowPairingError):
            cs.match_shadow_pairs(prob)


class HorizonGuardTests(unittest.TestCase):
    """es > ls from a horizon below the RAW critical path (sweep s101 shape)
    must return schedule_block_cpsat's graceful INFEASIBLE contract, never an
    uncaught OR-Tools Invalid-model exception from NewIntVar(es, ls)."""

    @classmethod
    def setUpClass(cls):
        cls.classes = _classes()

    def _chain(self, name):
        # mov -> PUSH -> POP -> add -> add: critical path > 1 cycle.
        return _block(
        [
                _def(100, 0),
                _push(200, 0, 7),
                _pop(300, 7, 8),
                cs.InstNode(inst_id=400, inputs=(8,), outputs=(9,),
                            candidates=(cs.Candidate("add", "B"),)),
            ],
            [],
            name=name,
            live_out=(9,),
        )

    def test_tight_horizon_returns_graceful_infeasible(self):
        # Hard cap (max_cycles = the rolling slot budget, an acceptance
        # contract): horizon stays below the critical path -> the graceful
        # INFEASIBLE dict, never an uncaught Invalid-model exception.
        res = cs.schedule_block_cpsat(
            self._chain("horizon_tight"), self.classes,
            time_limit_s=1.0, max_cycles=1)
        self.assertEqual(res["status"], "INFEASIBLE")
        self.assertEqual(res["bundles"], [])

    def test_warmstart_below_crit_path_gets_headroom_and_solves(self):
        # Search-bound cap (compressed warm start, horizon = makespan + 1)
        # below the RAW critical path: raised to the critical path and
        # solved cleanly - no exception, no spurious INFEASIBLE.
        prob = self._chain("horizon_ws")
        ws = {i.inst_id: 0 for i in prob.insts}
        res = cs.schedule_block_cpsat(
            prob, self.classes, time_limit_s=2.0, warm_start=(ws, {}))
        self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))
        self.assertGreaterEqual(res["cycles"], 4)


class F6FallbackLawTests(unittest.TestCase):
    """The Tier-2 list / in-order fallback paths must not drop the LIFO law."""

    @classmethod
    def setUpClass(cls):
        cls.classes = _classes()

    def test_list_mode_rejects_crossing_same_register(self):
        res = cs.list_schedule_block(_crossing_block({1: 3, 11: 3}), self.classes)
        self.assertEqual(res["status"], "INFEASIBLE")

    def test_list_mode_accepts_cross_register(self):
        res = cs.list_schedule_block(_crossing_block({1: 3, 11: 4}), self.classes)
        self.assertIn(res["status"], ("OPTIMAL", "FEASIBLE"))


if __name__ == "__main__":
    unittest.main()
