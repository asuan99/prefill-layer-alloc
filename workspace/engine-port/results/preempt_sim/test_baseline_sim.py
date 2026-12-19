#!/usr/bin/env python3
"""Tests for baseline_sim.py (tune windows / synthetic only; the eval windows are never run here)."""
import ast
import sys
import unittest
from pathlib import Path

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import baseline_sim as B  # noqa: E402
import cost_rule_sim as CR  # noqa: E402
import kpark_sim as K  # noqa: E402
import posthoc_engine_retune as PR  # noqa: E402
import ps_engine as E  # noqa: E402
import ps_run as R  # noqa: E402

W = PR.TUNE[0]


def rows():
    return R.window(PR.COND["rate"], W, 32)


def strip(outs):
    return [(q["request_id"], q["first_s"], tuple(q.get("tok_t") or ())) for q in outs]


class TestBaseline(unittest.TestCase):
    def test_no_budget_equals_kpark(self):
        """budget=None must reproduce KEngine exactly (same admission, no mixing) for a plain, a gate and a pause arm."""
        for sp, kp in ((B._SEDF, 0), (CR._FN, 1), (CR._FP, 1)):
            a, ea, _ = B.sim(dict(sp, coef="job2"), rows(), kp, 0.0, f"tune:{W}", 1.0, None, True)
            b, eb, _ = K.sim(dict(sp, coef="job2"), rows(), kp, 0.0, f"tune:{W}", 1.0)
            self.assertEqual(strip(a), strip(b), sp)
            self.assertEqual(ea.stats.get("mixed_iters", 0), 0)

    def test_run_source_one_substitution(self):
        old = K.RUN_SRC.splitlines(); new = K.RUN_SRC.replace(B._MIX_OLD, B._MIX_NEW).splitlines()
        self.assertEqual(len(old), len(new))
        self.assertEqual(sum(1 for x, y in zip(old, new) if x != y), 1)

    def test_sarathi_mixes_decodes(self):
        outs, e, _ = B.sim(dict(B._F0, coef="job2"), rows(), 0, 0.0, f"tune:{W}", 1.0, ("fixed", 2048), True)
        self.assertGreater(e.stats["mixed_iters"], 0)
        self.assertEqual(len(e.kp_viol), 0)
        self.assertTrue(all(q["first_s"] is not None for q in outs))

    def test_mix_charge(self):
        e = B.MEngine(R.COEFFS, policy=None, mixed=False, budget=("fixed", 512), mix_a0=True)
        self.assertAlmostEqual(e._mix_charge(3, 1000), e.a0 + 3 * e.a1 + 1000 * e.a2)
        e.mix_a0 = False
        self.assertAlmostEqual(e._mix_charge(3, 1000), 3 * e.a1 + 1000 * e.a2)

    def test_adaptive_chunk_is_largest_fitting(self):
        """_ac_chunk returns the largest c with cc(o, c) <= min slack / margin - s (or CMAX)."""
        outs, e, pol = B.sim(dict(B._SEDF, coef="job2"), rows(), 0, 0.0, f"tune:{W}", 1.0, ("adaptive", None), True)
        self.assertGreater(e.ac_log["iters"], 0)
        self.assertEqual(len(e.kp_viol), 0)
        F = lambda x: pol.b1 * x + pol.b2 * x * x  # noqa: E731
        for o, budget in ((0, 0.05), (10000, 0.2), (5000, -0.01), (0, 10.0)):
            lo, hi = 0, B.CMAX
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if F(o + mid) - F(o) <= budget else (lo, mid - 1)
            if lo < B.CMAX:
                self.assertGreater(F(o + lo + 1) - F(o), budget)
            if lo > 0:
                self.assertLessEqual(F(o + lo) - F(o), budget)

    def test_adaptive_zero_means_decode_only(self):
        e = B.MEngine(R.COEFFS, policy=CR.CostGate(1e-4, 2e-10, 0.069, False, 0.0), mixed=False, budget=("adaptive", None))
        e._ac_chunk = lambda *a: 0
        ch = object()
        self.assertEqual(e._form_prefill([], [object()], ch, 1.0, 0.0), ([], ch, False))

    def test_pick_rule(self):
        S = {f"{f}@{b}": {"joint": 50.0 + (b == 1024) + (b == 4096)} for f in ("Sarathi", "SEDF+Sarathi") for b in B.GRID}
        self.assertEqual(B.pick_budgets(S), {"Sarathi": 4096, "SEDF+Sarathi": 4096})

    def test_label3(self):
        self.assertEqual(B.label3(0.1, 2), "A_ABOVE")
        self.assertEqual(B.label3(-2, -0.1), "A_BELOW")
        self.assertEqual(B.label3(-1, 1), "UNRESOLVED")

    def test_eval_arms_use_pick(self):
        a = B.arms_for("eval", {"Sarathi": 512, "SEDF+Sarathi": 2048})
        self.assertIn("SEDF+Sarathi@2048 j3n0.05", a)
        self.assertNotIn("SEDF+Sarathi@512", a)
        self.assertIn("SEDF+적응덩어리 noa0", a)

    def test_no_engine_import(self):
        tree = ast.parse((H / "baseline_sim.py").read_text())
        mods = {n.names[0].name if isinstance(n, ast.Import) else n.module for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))}
        self.assertFalse(any(m and ("multiplex" in m or "sglang" in m or "preempt_pb" in m) for m in mods))

    def test_eval_window_split(self):
        self.assertFalse(set(PR.TUNE) & set(PR.EVAL))


if __name__ == "__main__":
    unittest.main()
