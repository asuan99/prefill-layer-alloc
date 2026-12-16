"""Two-GPU simulator: reduces to the existing simulator for one GPU and for a static split; requests conserved; state never moves for free; bandwidth anchored at the measured point."""
import os, sys, unittest
from pathlib import Path
ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ENG / "results" / "preempt_sim"))
try:
    import posthoc_engine_retune as PR
    import twogpu_sim as T
    ROWS = T.R.window(0.8788, 1, 16)
except (OSError, FileNotFoundError) as e:
    raise unittest.SkipTest(f"needs Job 3 raw data / trace: {e}")
P = {"arm": "Pd", "tau": 0.0, "theta_p": 4.0, "theta_g": 0.1, "mixed": False}
N = {"arm": "N6", "tau": 0.0, "theta_g": 0.1, "mixed": False}


class TestTwoGpu(unittest.TestCase):
    def test_one_gpu_is_the_existing_simulator(self):
        for s in (P, N, {"arm": "F0"}):
            a, b = PR.sim(s, 3), T.simulate(s, "LW", "none", None, T.R.window(0.4394, 3, 32), n_gpu=1)
            self.assertEqual((a["ttft_vals"], a["ok_dec"]), (b["ttft_vals"], b["ok_dec"]))

    def test_static_split_is_two_independent_gpus(self):
        a = T.simulate(P, "S16384", "none", None, ROWS)
        g = [T.simulate(P, "LW", "none", None, [q for q in ROWS if (q[2] >= 16384) == x], n_gpu=1) for x in (True, False)]
        self.assertEqual(a["ok_ttft"], g[0]["ok_ttft"] + g[1]["ok_ttft"])

    def test_steal_and_move(self):
        a = T.simulate(P, "RR", "steal", None, ROWS)
        b = T.simulate(P, "RR", "move", "nvlink", ROWS)
        self.assertEqual((a["n"], b["n"], a["move"]), (len(ROWS), len(ROWS), 0))
        self.assertGreater(a["steal"], 0)
        self.assertGreaterEqual(b["move_s"], b["move"] * T.STATE_B / 1e11)
        r = T.E.Req("x", 0.0, 99999, 1, 1, prefilled=32768)
        self.assertAlmostEqual(T.move_cost(r, "nvlink"), 0.0076)


if __name__ == "__main__":
    unittest.main()
