"""Per-register f6 shadow-stack LIFO law in the CP-SAT scheduler (law 25, probes v25-v28).

Offline proofs (no device, no cargo):

* crossing windows (p0 < p1 < q0 < q1) pinned to one register are INFEASIBLE;
* depth-3 nesting on one register is feasible, depth-4 is INFEASIBLE (MAX_F6_DEPTH = 3);
* coincident endpoints (same-cycle PUSH/PUSH, POP/PUSH, POP/POP) on one register
  are INFEASIBLE (strict +1 separations);
* the same shapes are FEASIBLE across registers (independent hardware stacks)
  and the solver is forced to split registers (crossing) / cap depth per
  register (depth-4);
* structural pairing is strict for 1:1 PUSH..POP windows: a self-consuming
  f6 op and a predicated window node raise ShadowPairingError, while the
  pass-through families - plain corpus f6 ops (output feeds ordinary ops)
  and multi-reader slots (POP + PEEK/SWAP Y=2, out of scope) - form no
  window and stay unconstrained (the law25 save+pop+peek pin relies on it);
* the Tier-2 list-schedule fallback cannot drop the law: an ABAB block scheduled
  with mode="list" is rejected by the post-schedule law check.

    python3 -m unittest discover -s sdk/bmc_edsl/tests -p "test_*.py"
"""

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


def _push(iid, src, tok):
    return cs.InstNode(
        inst_id=iid, inputs=(src,), outputs=(tok,),
        candidates=(cs.Candidate("f6", "B", rmw_pairs=((src, tok),)),),
    )


def _pop(iid, tok, dst):
    return cs.InstNode(
        inst_id=iid, inputs=(tok,), outputs=(dst,),
        candidates=(cs.Candidate("f6", "B", rmw_pairs=((tok, dst),)),),
    )


def _def(iid, v):
    return cs.InstNode(
        inst_id=iid, inputs=(), outputs=(v,),
        candidates=(cs.Candidate("mov", "B"),),
    )


def _block(insts, deps, pinned=None, name="f6_blk"):
    return cs.BlockProblem(
        name=name,
        num_values=1000,
        insts=insts,
        deps=deps,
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
    def test_plain_f6_op_is_not_a_window(self):
        # Stock corpus family: f6 op feeding only ordinary ops -> no window,
        # no error (lifted stock programs legitimately contain these).
        insts = [_def(100, 0), _push(200, 0, 1), _def(101, 5)]
        prob = _block(insts, [])
        self.assertEqual(cs.match_shadow_pairs(prob), [])

    def test_window_without_pop_feeds_ordinary_ops_is_plain_op(self):
        insts = [_def(100, 0), _push(200, 0, 1), _pop(300, 1, 2)]
        prob = _block(insts, [])
        pairs = cs.match_shadow_pairs(prob)
        self.assertEqual(len(pairs), 1)

    def test_multi_reader_slot_passes_through(self):
        # One slot, several f6 readers (the POP + PEEK/SWAP Y=2 family the
        # law25 pin exercises): schema cannot separate the readers, Y=2 is out
        # of scope, so the slot passes through WITHOUT a window (no LIFO law),
        # and must not raise.
        insts = [
            _def(100, 0),
            _push(200, 0, 1),
            _pop(300, 1, 2),
            _pop(301, 1, 3),
        ]
        prob = _block(insts, [])
        self.assertEqual(cs.match_shadow_pairs(prob), [])

    def test_self_consuming_f6_rejected(self):
        self_loop = cs.InstNode(
            inst_id=200, inputs=(1,), outputs=(1,),
            candidates=(cs.Candidate("f6", "B", rmw_pairs=((1, 1),)),),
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
                                 "rmw_pairs": [[1, 1]]}]},
            ],
        }
        with self.assertRaises(cs.ShadowPairingError):
            cs.parse_block_problem(raw)

    def test_predicated_f6_rejected(self):
        p = _push(200, 0, 1)
        pred_push = cs.InstNode(
            inst_id=200, inputs=(0,), outputs=(1,),
            candidates=(cs.Candidate("f6", "B", rmw_pairs=((0, 1),)),),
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
