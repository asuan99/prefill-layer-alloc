#!/usr/bin/env python3
"""Mutation checks of the label function and the eval guard of cost_rule_sim.py (audit r1 m7).  CPU only, no simulation.
   python3 -m unittest test_cost_rule -v   (from this directory)"""
import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_rule_sim as C


def arm(joint, ttft=70.0, p99=200.0, cls=None):
    cj = cls or {"S": 40.0, "M": 60.0, "L": 80.0, "XL": 70.0}
    return {"joint": joint, "ttft": ttft, "ttft_p99": p99, "class_joint": cj, "class_n": {"S": 1400, "M": 1800, "L": 650, "XL": 300}}


def diffs(d0, ci0, d1, ci1, q2lo=5.0):
    D = {"FP1-FN": {"d_pp": d0, "ci_pp": ci0}, "FP1 j3n0.05-FN j3n0.05": {"d_pp": d1, "ci_pp": ci1}}
    for k in (f"FP1 j3n0.05-{C.PICK['P']} j3n0.05", f"FN j3n0.05-{C.PICK['N']} j3n0.05"): D[k] = {"d_pp": 10.0, "ci_pp": [q2lo, 15.0]}
    return D


S0 = {"FP1": arm(66.0), "FN": arm(58.0), "N3": arm(38.0, ttft=78.0, p99=95.0, cls={"S": 48.0, "M": 42.0, "L": 20.0, "XL": 9.0})}


class Labels(unittest.TestCase):
    def test_gain_needs_both_conditions(self):
        self.assertEqual(C.labels(S0, diffs(8, [6, 10], 7, [5, 9]))["Q1_preempt"], "GAIN")
        self.assertEqual(C.labels(S0, diffs(8, [6, 10], 2, [-1, 5]))["Q1_preempt"], "UNRESOLVED")

    def test_swapped_arms_is_no_gain(self):                  # FP1 and FN exchanged -> the difference turns negative
        self.assertEqual(C.labels(S0, diffs(-8, [-10, -6], -7, [-9, -5]))["Q1_preempt"], "NO_GAIN")

    def test_small_gain_unresolved(self):
        self.assertEqual(C.labels(S0, diffs(2.5, [0.5, 4.5], 2.5, [0.5, 4.5]))["Q1_preempt"], "UNRESOLVED")

    def test_flags_vs_n3(self):
        f = C.labels(S0, diffs(8, [6, 10], 7, [5, 9]))["Q1_flags_vs_N3"]
        self.assertTrue(any(x.startswith("class S") for x in f) and any("p99" in x for x in f) and any("TTFT attainment" in x for x in f))

    def test_q2_worse(self):
        self.assertTrue(all(v == "WORSE_OR_UNRESOLVED" for v in C.labels(S0, diffs(8, [6, 10], 7, [5, 9], q2lo=-4))["Q2_formula_vs_tuned"].values()))


class Guard(unittest.TestCase):
    def test_wrong_rate(self):
        self.assertIn("registered rate", C.eval_guard(0.5, Path(tempfile.mkdtemp()) / "x.json"))

    def test_existing_result(self):
        p = Path(tempfile.mkdtemp()) / "x.json"; p.write_text("{}")
        old = C.RULES.read_text
        try:
            C.RULES = type("R", (), {"read_text": staticmethod(lambda: "sealed")})()
            orig = C.DEPS; C.DEPS = []
            self.assertIn("result exists", C.eval_guard(C.EVAL_RATE, p))
        finally:
            C.DEPS = orig; C.RULES = Path(C.H / "COST_RULE_RULES_2026-12-17.html")

    def test_draft(self):                                   # independent of the real rules file, so it still holds after sealing (audit r2 #1)
        try:
            C.RULES = type("R", (), {"read_text": staticmethod(lambda: "초안 rev3")})()
            orig = C.DEPS; C.DEPS = []
            self.assertIn("draft", C.eval_guard(C.EVAL_RATE, Path(tempfile.mkdtemp()) / "x.json"))
        finally:
            C.DEPS = orig; C.RULES = Path(C.H / "COST_RULE_RULES_2026-12-17.html")


if __name__ == "__main__": unittest.main()
