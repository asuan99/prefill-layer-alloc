#!/usr/bin/env python3
"""Unit tests of the label functions of relabel_single_rule.py (rule RELABEL_RULE_single_interval_2026-12-18.html + amendments 1-6).  CPU only, no simulation.

  python3 -m unittest test_relabel_single_rule -v     (from this directory)
"""
import random
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import relabel_single_rule as RL  # noqa: E402

P, F, U = RL.PASS, RL.FAIL, RL.UNRES


class Tri(unittest.TestCase):
    def test_ge_boundary(self):
        self.assertEqual(RL.tri((3.0, 5.0), 3.0, ">="), P)          # lower bound equal to c: >= holds
        self.assertEqual(RL.tri((2.999, 5.0), 3.0, ">="), U)        # straddles
        self.assertEqual(RL.tri((1.0, 2.999), 3.0, ">="), F)        # entirely below
        self.assertEqual(RL.tri((1.0, 3.0), 3.0, ">="), U)          # upper bound equal to c: c is on the condition side -> not entirely below

    def test_gt_boundary(self):
        self.assertEqual(RL.tri((0.0, 1.0), 0.0, ">"), U)           # lower bound = 0 does not satisfy > 0
        self.assertEqual(RL.tri((-1.0, 0.0), 0.0, ">"), F)          # upper bound = 0: entirely <= 0
        self.assertEqual(RL.tri((1e-12, 1.0), 0.0, ">"), P)

    def test_le_lt(self):
        self.assertEqual(RL.tri((1.0, 1.25), 1.25, "<="), P)
        self.assertEqual(RL.tri((1.018, 1.459), 1.25, "<="), U)     # the FN p99 forecast shape
        self.assertEqual(RL.tri((1.26, 1.5), 1.25, "<="), F)
        self.assertEqual(RL.tri((-29.0, -16.0), 0.0, "<"), P)
        self.assertEqual(RL.tri((0.0, 2.0), 0.0, "<"), F)           # lo = 0 is not < 0, so entirely on the other side
        self.assertEqual(RL.tri((-1.0, 0.0), 0.0, "<"), U)

    def test_missing_interval(self):
        self.assertEqual(RL.tri((None, 1.0), 0.0, ">"), U)

    def test_bad_op(self):
        with self.assertRaises(ValueError):
            RL.tri((0, 1), 0, "==")


class Cell(unittest.TestCase):
    def test_registered_point_vs_interval(self):
        c = RL.cell("x", 3.5, (2.0, 5.0), 3.0, ">=", "NO_GAIN")          # point passes, interval straddles
        self.assertEqual(c["registered_cell_label"], P)
        self.assertEqual(c["label"], U)
        self.assertTrue(c["changed"])
        c = RL.cell("lo", 1.0, (0.5, 2.0), 0.0, ">", reg="lo")
        self.assertEqual((c["registered_cell_label"], c["label"], c["changed"]), (P, P, False))
        c = RL.cell("hi", 1.0, (0.5, 2.9), 3.0, "<", reg="hi")
        self.assertEqual((c["registered_cell_label"], c["label"]), (P, P))


class Combine(unittest.TestCase):
    def mk(self, lab, fl):
        return {"label": lab, "fail_label": fl}

    def test_first_fail_wins(self):
        cs = [self.mk(U, "A"), self.mk(F, "B"), self.mk(F, "C")]
        self.assertEqual(RL.combine(cs, "PASSLAB"), "B")

    def test_fail_beats_unresolved(self):
        self.assertEqual(RL.combine([self.mk(U, "A"), self.mk(F, "B")], "ok"), "B")

    def test_unresolved_when_no_fail(self):
        self.assertEqual(RL.combine([self.mk(P, "A"), self.mk(U, "B")], "ok"), U)

    def test_all_pass(self):
        self.assertEqual(RL.combine([self.mk(P, "A"), self.mk(P, "B")], "ok"), "ok")


class Gain(unittest.TestCase):
    def test_decomposition_keeps_three_cells(self):
        cs = RL.gain_cells(2.7, (2.2, 3.2), -0.5, (-1.0, 0.0))
        self.assertEqual(len(cs), 3)
        self.assertEqual([c["label"] for c in cs], [U, P, P])
        self.assertEqual(RL.combine(cs, "GAIN"), U)                 # DRIFT fast 0.75 forecast shape: UNRESOLVED, not GAIN ('lower > 0 only' reading forbidden)

    def test_no_gain(self):
        cs = RL.gain_cells(1.1, (0.8, 1.4), -0.7, (-1.0, -0.3))
        self.assertEqual(RL.combine(cs, "GAIN"), "NO_GAIN")

    def test_decode_loss(self):
        cs = RL.gain_cells(5.0, (4.0, 6.0), -5.0, (-6.0, -4.0))
        self.assertEqual(RL.combine(cs, "GAIN"), "GAIN_BUT_DECODE_LOSS")

    def test_gain_fail_before_decode_fail(self):
        cs = RL.gain_cells(1.0, (0.5, 1.5), -5.0, (-6.0, -4.0))
        self.assertEqual(RL.combine(cs, "GAIN"), "NO_GAIN")

    def test_gain(self):
        self.assertEqual(RL.combine(RL.gain_cells(5.0, (4.0, 6.0), -1.0, (-2.0, 0.0)), "GAIN"), "GAIN")

    def test_no_room_never_a_label(self):
        cs = RL.gain_cells(1.1, (0.8, 1.4), 0.0, (-0.5, 0.5))
        self.assertNotEqual(RL.combine(cs, "GAIN"), "NO_ROOM")


class Seats(unittest.TestCase):
    def test_shortage_label(self):
        mk = lambda iv: [RL.cell("d", None, iv, 3.0, ">="), RL.cell("lo", None, iv, 0.0, ">", reg="lo")]  # noqa: E731
        self.assertEqual(RL.shortage_label(mk((5.0, 20.9))), "부족")
        self.assertEqual(RL.shortage_label(mk((0.0, 3.05))), U)
        self.assertEqual(RL.shortage_label(mk((-1.0, 1.0))), "부족 없음")

    def test_stage(self):
        self.assertEqual(RL.seats_stage(["부족 없음", U, "부족"]), "2단계 진행")
        self.assertEqual(RL.seats_stage(["부족 없음", "부족 없음"]), "접기")
        self.assertEqual(RL.seats_stage(["부족 없음", U]), U)


class Display(unittest.TestCase):
    def test_unresolved_acts_like_on(self):
        cs = [{"label": P}, {"label": U}]
        self.assertEqual(RL.display_state(cs), {"state": U, "action": "사용자에게 먼저 보임"})

    def test_on(self):
        self.assertEqual(RL.display_state([{"label": F}, {"label": U}])["state"], "켜짐")

    def test_off(self):
        self.assertEqual(RL.display_state([{"label": P}, {"label": P}]), {"state": "꺼짐", "action": "없음"})


class Ladder(unittest.TestCase):
    def test_kleene(self):
        self.assertEqual(RL.kleene_and([P, U]), U)
        self.assertEqual(RL.kleene_and([P, F, U]), F)
        self.assertEqual(RL.kleene_or([F, U]), U)
        self.assertEqual(RL.kleene_or([F, P]), P)

    def test_first_holding_rung(self):
        self.assertEqual(RL.ladder([("a", F), ("b", P)], "z"), "b")
        self.assertEqual(RL.ladder([("a", U), ("b", P)], "z"), U)
        self.assertEqual(RL.ladder([("a", F), ("b", F)], "z"), "z")


class Intervals(unittest.TestCase):
    def test_boot_stat_matches_ps_gate_boot_ci(self):
        import ps_gate as G
        rng = random.Random(3)
        wins = list(range(8))
        a = {w: {"n": 100, "ok_ttft": rng.randint(50, 90)} for w in wins}
        b = {w: {"n": 100, "ok_ttft": rng.randint(50, 90)} for w in wins}
        st = lambda s: (sum(a[w]["ok_ttft"] for w in s) - sum(b[w]["ok_ttft"] for w in s)) / sum(a[w]["n"] for w in s)  # noqa: E731
        # same RNG sequence and percentile as ps_gate.boot_ci at the registered size (10,000, seed 20261214)
        self.assertEqual((RL.NB, RL.SEED), (G.N_BOOT, G.BOOT_SEED))
        self.assertEqual(RL.boot_stat(st, wins), G.boot_ci(a, b, "ok_ttft", wins))

    def test_t_interval(self):
        t = RL.t_interval([6.4516, 6.3492, -0.3378, 6.6421])
        self.assertAlmostEqual(t["mean"], 4.776275, places=4)
        self.assertEqual(t["df"], 3)
        self.assertTrue(t["lo"] < 0 < 3 < t["hi"])
        self.assertIsNone(RL.t_interval([1.0]))

    def test_t_note_is_not_a_label(self):
        n = RL.t_note(RL.t_interval([1, 2, 3, 4, 5, 6]), 3.0, ">=")
        self.assertIn("would_read", n)
        self.assertNotIn("label", n)


class ReproCheck(unittest.TestCase):
    def test_mismatch_flags_fail(self):
        r = RL.Repro()
        r.eq("a", [1, 2], [1, 2])
        r.eq("b", {"x": 0.1}, {"x": 0.1 + 1e-12})
        self.assertTrue(r.ok())
        r.eq("c", 5, 6)
        self.assertFalse(r.ok())
        self.assertEqual(r.report()["status"], "REPRO_FAIL")

    def test_cmp_repro_per_unit(self):
        """Run-1 defect (2026-12-18): the per-window check summed over all units -> KeyError.  Must reproduce twogpu_sim.cmp on synthetic data."""
        import twogpu_sim as T
        import ps_gate as G
        rng = random.Random(5)
        u = [0, 2, 4, 6]
        a = {w: {"n": 50, "ok_ttft": rng.randint(20, 45), "ok_dec": rng.randint(10, 30), "ok_goodput": 1, "class_n": {}, "class_ok_ttft": {}, "ttft_vals": [1.0]} for w in u}
        b = {w: {"n": 50, "ok_ttft": rng.randint(20, 45), "ok_dec": rng.randint(10, 30), "ok_goodput": 1, "class_n": {}, "class_ok_ttft": {}, "ttft_vals": [1.0]} for w in u}
        reg = {"d_ttft": T.att(a) - T.att(b), "ci_ttft": G.boot_ci(a, b, "ok_ttft", u), "d_dec": T.att(a, "ok_dec") - T.att(b, "ok_dec"),
               "per_window": [T.att({w: a[w]}) - T.att({w: b[w]}) for w in u]}
        r = RL.Repro()
        RL._cmp_repro(r, "t", a, b, u, reg)
        self.assertTrue(r.ok(), r.bad)
        reg["per_window"][1] += 0.01
        r = RL.Repro()
        RL._cmp_repro(r, "t", a, b, u, reg)
        self.assertFalse(r.ok())

    def test_gain_block_runs_and_t_is_descriptive(self):
        rng = random.Random(7)
        u = list(range(8))
        a = {w: {"n": 100, "ok_ttft": rng.randint(85, 95), "ok_dec": rng.randint(40, 50)} for w in u}
        b = {w: {"n": 100, "ok_ttft": rng.randint(80, 90), "ok_dec": rng.randint(40, 50)} for w in u}
        cells, lab, desc = RL._gain_block(a, b, u, 0.96)
        self.assertEqual(len(cells), 3)
        self.assertIn(lab, ("GAIN", "NO_GAIN", "GAIN_BUT_DECODE_LOSS", RL.UNRES))
        self.assertTrue(desc["no_room_point_qualifier (라벨 아님)"]["base_ge_95"])
        self.assertIn("t_df7 (기술값)", desc)

    def test_close_types(self):
        self.assertFalse(RL.close({"a": 1}, {"b": 1}))
        self.assertFalse(RL.close([1, 2], [1]))
        self.assertTrue(RL.close("x", "x"))
        self.assertFalse(RL.close(True, 1.0 + 1e-3))


if __name__ == "__main__":
    unittest.main()
