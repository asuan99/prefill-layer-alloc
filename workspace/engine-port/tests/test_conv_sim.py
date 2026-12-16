"""Reuse simulator: reproduces "no deep reuse" of the time-stretched replay; saved-state bookkeeping; a follow-up waits for the previous answer."""
import os, sys, unittest
from pathlib import Path
ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ENG / "results" / "preempt_sim"))
try:
    import conv_sim as S
    S.trace()
except (OSError, FileNotFoundError) as e:
    raise unittest.SkipTest(f"needs Job 3 raw data / trace: {e}")
N = {"arm": "N6", "tau": 0.0, "theta_g": 0.1, "mixed": False}


class TestStore(unittest.TestCase):
    def test_kv_is_kept_while_a_deeper_state_needs_it(self):
        s = S.Store()
        a, b, c = ("h1", 100), ("h2", 250), ("h3", 400)
        s.save(a, None); s.save(b, a); s.save(c, b)
        self.assertEqual(s.kv, 400)
        s.drop(b)
        self.assertEqual((s.kv, s.pts[c][1]), (400, a))
        s.fit(1, 10 ** 9)
        self.assertEqual((list(s.pts), s.kv), ([c], 400))
        s.fit(1, 399)
        self.assertEqual((len(s.pts), s.kv), (0, 0))


class TestConv(unittest.TestCase):
    def test_stretched_replay_has_no_deep_reuse(self):
        for k in (0, 16):
            r = S.simulate({"arm": "F0"}, "LW", False, None, None, "all", S.window_rows(k, 0.4394), n_gpu=1, warm=0)
            self.assertEqual(r["deep_hits"], 0)                      # Job 3 measured 0
            self.assertAlmostEqual(r["ok_ttft"] / r["n"], 0.733, delta=0.02)

    def test_followup_reuses_and_copy_needs_both_gpus(self):
        h = [1, 2, 3, 4, 5, 6, 7, 8]
        rows = [(0, 0.0, 2048, 10, h[:4], None), (1, 0.01, 4096, 10, h, 0)]
        r = S.simulate(N, "LW", False, None, None, "end", rows, n_gpu=1, warm=0)
        self.assertEqual(r["reused"], 2058)                          # prompt + answer, although it "arrived" before the answer existed
        off = S.simulate(N, "S4096", False, None, None, "end", rows, warm=0)
        on = S.simulate(N, "S4096", False, None, "nvlink", "end", rows, warm=0)
        self.assertEqual((off["reused"], on["reused"], on["copy"]), (0, 2058, 1))


if __name__ == "__main__":
    unittest.main()
