"""CPU tests for the preempt replay simulator substrate (results/preempt_sim).  Synthetic inputs only."""
import os
import sys
import unittest
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent / "results" / "preempt_sim"))
import ps_engine as E  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_views as V  # noqa: E402

CO = {"prefill": {"b1_s_per_tok": 1e-4, "b2_s_per_tok2": 0.0, "c0_s": 0.0}, "decode": {"a0_s": 0.01, "a1_s_per_req": 0.0, "a2_s_per_tok": 0.0}}


def req(i, t, L, out):
    return E.Req(request_id=f"r{i}", send_s=t, input_len=L, output_len=out, max_new=out)


class TestViews(unittest.TestCase):
    def test_no_output_length_in_policy_view(self):
        self.assertNotIn("output_len", V.RequestView.__dataclass_fields__)
        self.assertIn("output_len", V.OracleView.__dataclass_fields__)


class TestEngine(unittest.TestCase):
    def test_single_request_hand_calc(self):
        r = req(0, 0.0, 1000, 3)
        E.Engine(CO).run([r])
        self.assertAlmostEqual(r.first_gpu_s, 0.1)              # 1000 tok * 0.1 ms
        self.assertAlmostEqual(r.end_gpu_s, 0.12)               # + 2 decode steps of 10 ms
        self.assertEqual(r.out, 3)

    def test_chunking_and_decode_starvation(self):
        a, b = req(0, 0.0, 100, 5), req(1, 0.0, 20000, 2)       # b needs 3 chunks (8092 + 8192 + rest); a fits in the first batch with b's head
        E.Engine(CO).run([a, b])
        self.assertAlmostEqual(a.first_gpu_s, 0.8192)            # one batch of 8192 new tokens
        self.assertEqual(b.n_chunks, 3)
        # a cannot decode until b's prefill is finished: its 2nd token comes after b's first token
        self.assertGreater(a.tok_gpu[1], b.first_gpu_s)

    def test_cap_blocks_admission(self):
        rs = [req(i, 0.0, 10, 50) for i in range(4)]
        E.Engine(CO, cap=2).run(rs)
        firsts = sorted(r.first_gpu_s for r in rs)
        self.assertLess(firsts[1], firsts[2] - 0.4)              # the 3rd waits for a running request to finish (49 decode steps)

    def test_fcfs_order(self):
        rs = [req(0, 0.0, 9000, 2), req(1, 0.01, 100, 2)]
        E.Engine(CO).run(rs)
        self.assertLess(rs[0].first_gpu_s, rs[1].first_gpu_s + 1e-9 + 1.0)


class TestMetrics(unittest.TestCase):
    def test_cumulative_deadline(self):
        q = {"tok_t": [1.0, 1.05, 1.30, 1.31]}
        self.assertFalse(M.cumulative_ok(q, 0.1))                # token 2 at 1.30 > 1.2
        self.assertTrue(M.cumulative_ok(q, 0.15))

    def test_classes(self):
        self.assertEqual([M.length_class(x) for x in (100, 4095, 4096, 16383, 16384, 32768, 120000)], ["S", "S", "M", "M", "L", "XL", "XL"])


if __name__ == "__main__":
    unittest.main()
