"""CPU tests of pf_trace.py: sha / row checks, spread, rate scale, window selection, context exclusion, block-id prefix sharing, determinism.
The real Mooncake trace is used only when PDMUX_PREEMPT_TRACE_FILE points at it (never in the repository)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "tests"))
import preempt_synth as SY  # noqa: E402
import pf_spec as S  # noqa: E402
import pf_trace as T  # noqa: E402


class LoadTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.path = Path(self.d.name) / "t.jsonl"
        self.sha, self.rows = SY.make_trace(self.path)

    def tearDown(self):
        self.d.cleanup()

    def test_load_ok(self):
        rows = T.load_trace(self.path, self.sha, len(self.rows))
        self.assertEqual(len(rows), len(self.rows))
        self.assertTrue(all(a["timestamp"] <= b["timestamp"] for a, b in zip(rows, rows[1:])))

    def test_sha_mismatch_refused(self):
        with self.assertRaises(T.TraceError):
            T.load_trace(self.path, "0" * 64, len(self.rows))

    def test_default_sha_is_the_registered_one(self):
        with self.assertRaises(T.TraceError) as cm:
            T.load_trace(self.path)
        self.assertIn(S.TRACE_SHA256, str(cm.exception))

    def test_row_count_checked(self):
        with self.assertRaises(T.TraceError):
            T.load_trace(self.path, self.sha, 12031)

    def test_hash_id_count_checked(self):
        rows = [dict(r) for r in self.rows]
        rows[0]["hash_ids"] = rows[0]["hash_ids"] + [999999]
        p = Path(self.d.name) / "bad.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        with self.assertRaises(T.TraceError):
            T.load_trace(p, T.file_sha256(p), len(rows))


class SpreadScaleWindowTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        path = Path(self.d.name) / "t.jsonl"
        sha, _ = SY.make_trace(path)
        self.rows = T.load_trace(path, sha, 1200)
        self.sp = T.spread(self.rows)
        self.st = T.trace_stats(self.sp)

    def tearDown(self):
        self.d.cleanup()

    def test_spread_keeps_group_inside_its_gap_and_even(self):
        by = {}
        for r in self.sp:
            by.setdefault(r["timestamp"], []).append(r["t_ms"])
        ts = sorted(by)
        for a, b in zip(ts, ts[1:]):
            v = sorted(by[a])
            self.assertTrue(all(a <= x < b for x in v))
            if len(v) > 1:
                gaps = [y - x for x, y in zip(v, v[1:])]
                self.assertLess(max(gaps) - min(gaps), 1e-6)
        self.assertEqual(len(self.sp), len(self.rows))

    def test_spread_keeps_file_order_in_a_group(self):
        g = [r for r in self.sp if r["timestamp"] == 0]
        self.assertEqual([r["row"] for r in g], sorted(r["row"] for r in g))

    def test_scale_and_window_rate(self):
        rate = 5.0
        w = T.select_window(self.sp, 1, rate, self.st, cell_s=10.0)
        self.assertAlmostEqual(w["scale"], rate / self.st["mean_rate"])
        self.assertTrue(all(0 <= q["arrival_s"] < 10.0 for q in w["requests"]))
        self.assertAlmostEqual(w["realized_rate"], rate, delta=rate * 0.5)
        self.assertEqual(w["excluded"]["n"], 0)

    def test_window_start_differs_by_seed(self):
        a = T.select_window(self.sp, 1, 5.0, self.st, 10.0)
        b = T.select_window(self.sp, 2, 5.0, self.st, 10.0)
        self.assertNotEqual(a["trace_hash"], b["trace_hash"])
        self.assertLess(a["window_start_ms"], b["window_start_ms"])

    def test_hash_is_deterministic_and_rate_sensitive(self):
        a = T.select_window(self.sp, 1, 5.0, self.st, 10.0)
        self.assertEqual(a["trace_hash"], T.select_window(self.sp, 1, 5.0, self.st, 10.0)["trace_hash"])
        self.assertNotEqual(a["trace_hash"], T.select_window(self.sp, 1, 6.0, self.st, 10.0)["trace_hash"])

    def test_window_past_the_end_is_refused(self):
        self.assertFalse(T.window_fits(2, 400.0, self.st, 600.0))
        with self.assertRaises(T.TraceError):
            T.select_window(self.sp, 2, 400.0, self.st, 600.0)

    def test_context_exclusion_is_counted(self):
        w = T.select_window(self.sp, 1, 5.0, self.st, 10.0, context_len=1500)
        self.assertGreater(w["excluded"]["n"], 0)
        self.assertAlmostEqual(w["excluded"]["share"], w["excluded"]["n"] / (w["excluded"]["n"] + len(w["requests"])))
        self.assertTrue(all(q["input_len"] + q["output_len"] <= 1500 for q in w["requests"]))
        w0 = T.select_window(self.sp, 1, 5.0, self.st, 10.0)
        self.assertEqual(w["excluded"]["n"] + len(w["requests"]), len(w0["requests"]))

    def test_exclusion_boundary_inclusive(self):
        w0 = T.select_window(self.sp, 1, 5.0, self.st, 10.0)
        q = w0["requests"][0]
        w = T.select_window(self.sp, 1, 5.0, self.st, 10.0, context_len=q["input_len"] + q["output_len"])
        self.assertIn(q["request_id"], [x["request_id"] for x in w["requests"]])
        w = T.select_window(self.sp, 1, 5.0, self.st, 10.0, context_len=q["input_len"] + q["output_len"] - 1)
        self.assertNotIn(q["request_id"], [x["request_id"] for x in w["requests"]])

    def test_output_length_is_the_trace_value_and_ignore_eos(self):
        w = T.select_window(self.sp, 1, 5.0, self.st, 10.0)
        reqs = T.build_requests(w, T.BlockStore(T.token_seed_for(1)))
        by_row = {r["row"]: r for r in self.sp}
        for q, wq in zip(reqs, w["requests"]):
            self.assertEqual(q["sampling_params"], {"temperature": 0, "max_new_tokens": by_row[wq["row"]]["output_length"], "ignore_eos": True})
            self.assertEqual(len(q["input_ids"]), by_row[wq["row"]]["input_length"])


class BlockTest(unittest.TestCase):
    def test_shared_hash_ids_share_token_prefix(self):
        st = T.BlockStore(7)
        a = st.tokens([0, 5, 6], 1400)
        b = st.tokens([0, 5, 9], 1500)
        self.assertEqual(a[:1024], b[:1024])
        self.assertNotEqual(a[1024:1400], b[1024:1400])

    def test_blocks_are_deterministic_per_seed(self):
        self.assertEqual(T.BlockStore(7).block(3), T.BlockStore(7).block(3))
        self.assertNotEqual(T.BlockStore(7).block(3), T.BlockStore(8).block(3))
        self.assertNotEqual(T.BlockStore(7).block(3), T.BlockStore(7).block(4))
        self.assertEqual(len(T.BlockStore(7).block(3)), 512)

    def test_last_block_is_cut(self):
        self.assertEqual(len(T.BlockStore(1).tokens([0, 1], 700)), 700)
        self.assertEqual(T.BlockStore(1).tokens([0, 1], 700), (T.BlockStore(1).block(0) + T.BlockStore(1).block(1))[:700])

    def test_token_range(self):
        b = T.BlockStore(2).block(1)
        self.assertTrue(all(S.TOKEN_LO <= x < S.TOKEN_HI for x in b))

    def test_token_seed_per_cell_seed_and_not_per_config(self):
        self.assertNotEqual(T.token_seed_for(1), T.token_seed_for(2))
        self.assertEqual(T.token_seed_for(1), T.token_seed_for(1))

    def test_rt_prompt_exact_length_and_bundle_reuse(self):
        p = T.rt_prompt(1024, 3)
        self.assertEqual(len(p), 1024)
        self.assertEqual(p, T.rt_prompt(1024, 3))
        self.assertNotEqual(p, T.rt_prompt(1024, 4))
        self.assertNotEqual(T.rt_prompt(1024, 3), T.rt_prompt(1024, 3, "idle"))


@unittest.skipUnless(os.environ.get("PDMUX_PREEMPT_TRACE_FILE"), "real Mooncake trace not provided")
class RealTraceTest(unittest.TestCase):
    def test_real_trace_properties(self):
        rows = T.load_trace(os.environ["PDMUX_PREEMPT_TRACE_FILE"])
        self.assertEqual(len(rows), 12031)
        sp = T.spread(rows)
        st = T.trace_stats(sp)
        self.assertAlmostEqual(st["mean_rate"], 12031 / 3537.0, delta=0.01)
        self.assertEqual(sum(1 for r in rows if r["input_length"] + r["output_length"] > S.CONTEXT_LEN), 0)
        w = T.select_window(sp, 1, 1.0, st, 600.0)
        self.assertGreater(len(w["requests"]), 300)
        store = T.BlockStore(T.token_seed_for(1))
        reqs = T.build_requests({"requests": w["requests"][:20]}, store)
        self.assertTrue(all(len(r["input_ids"]) == r["input_len"] for r in reqs))
        self.assertTrue(T.window_fits(2, 2.0, st, 600.0))


if __name__ == "__main__":
    unittest.main()
