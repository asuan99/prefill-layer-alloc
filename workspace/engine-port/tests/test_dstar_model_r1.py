"""dstar_model_r1: structure checks (no measured-data assertions; r1 outputs are retrodictions until a hold-out Job)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "costmodel"))
import dstar_model as r0  # noqa: E402
import dstar_model_r1 as r1  # noqa: E402

SLO = {"ttft_ms": 3000.0, "itl_ms": 60.0}


def _wl(Ls, Rs):
    return r1.workload({}, "X", slo=dict(SLO), Ls=Ls, Rs=Rs)


class TestR1(unittest.TestCase):
    def test_span_count(self):
        self.assertEqual(r1.N_LAYERS, 56)
        self.assertEqual(r1.n_spans(100), 1)            # whole model in one span
        self.assertEqual(r1.n_spans(8192), 7)           # 8 layers per span
        self.assertEqual(r1.n_spans(65536), 56)         # one layer per span
        self.assertEqual(r1.n_spans(100000), 56)

    def test_attain_falls_with_rate(self):
        wl = _wl([200] * 50, [300] * 50)
        pp = r1.prep(wl, 16)
        a = [r1.attain(lam, 16, wl, 1.16, pp)["A"] for lam in (0.5, 2.0, 3.0, 5.0)]
        self.assertTrue(all(x >= y - 1e-9 for x, y in zip(a, a[1:])), a)
        self.assertGreater(a[0], 0.99)
        self.assertLess(a[-1], 0.5)

    def test_lockstep_interval_is_max(self):
        # a long single-span prompt on few prefill SMs makes the co-located interval the span time, not the decode step
        wl = _wl([1000] * 10, [300] * 10)
        pp = r1.prep(wl, 64)
        st = r1.step_state(1.0, 64, wl, 1.16, pp, 4)
        self.assertGreater(pp["tspan"][0], st["co"])
        self.assertGreater(st["q"], 0)                   # span time > 60 ms -> every arrival yields a slow step
        short = _wl([20] * 10, [300] * 10)
        self.assertEqual(r1.step_state(1.0, 64, short, 1.16, r1.prep(short, 64), 4)["q"], 0)

    def test_long_prompt_ttft_wall(self):
        wl = _wl([16000] * 20, [500] * 20)
        self.assertEqual(r1.lam_cap(64, wl, 1.16, r1.prep(wl, 64))["lam_cap"], 0.0)
        self.assertGreater(r1.lam_cap(16, wl, 1.16, r1.prep(wl, 16))["lam_cap"], 0.0)

    def test_r0_untouched(self):
        self.assertEqual(r0.VERSION, "dstar-model proposal r0 (2026-10-30)")


if __name__ == "__main__":
    unittest.main()
