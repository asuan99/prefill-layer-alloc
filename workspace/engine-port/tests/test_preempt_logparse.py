"""CPU tests of pf_logparse.py on line shapes taken from earlier logs of this project (stats lines, Req Time Stats) and the registered retraction strings."""
import os
import sys
import unittest

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "tests"))
import preempt_synth  # noqa: F401,E402
import pf_logparse as LP  # noqa: E402

LOG = """[2026-12-02 08:00:39.100] Prefill batch, #new-seq: 2, #new-token: 8192, #cached-token: 512, full token usage: 0.01, mamba usage: 0.02, #running-req: 3, #queue-req: 7, cuda graph: False, input throughput (token/s): 100.00
[2026-12-02 08:00:40.250] Decode batch, #running-req: 5, #full token: 90000, full token usage: 0.35, mamba num: 5, mamba usage: 0.04, cuda graph: True, gen throughput (token/s): 812.5, #queue-req: 4,
[2026-12-02 08:00:41.000] Testing retraction
[2026-12-02 08:00:41.001] KV cache pool is full. Retract requests. #retracted_reqs: 1, #aborted_retracted_reqs: 0, #new_token_ratio: 0.1000 -> 0.2000
[2026-12-02 08:00:42.500] KV cache pool is full. Retract requests. #retracted_reqs: 2, #new_token_ratio: 0.1 -> 0.3
[2026-12-02 08:00:43.000] retract_decode: aborted last request rid=abc
[2026-12-02 08:00:44.000] Testing retraction
[2026-12-02 08:00:44.001] #retracted_reqs: 0, #new_token_ratio: 0.1 -> 0.1
[2026-12-02 08:00:45.000] Req Time Stats(rid=job.cell.s1r5, input len=1200, output len=20, type=unified): queue_duration=250.5ms, forward_duration=1500.0ms, start_time=1764662400.000000
Prefill batch, #new-seq: 1, #new-token: 7, #cached-token: 0, full token usage: 0.00, mamba usage: 0.02, #running-req: 0, #queue-req: 0, cuda graph: False
server_args=ServerArgs(model_path='m', disable_radix_cache=True, chunked_prefill_size=8192)
"""


class StatsTest(unittest.TestCase):
    def test_prefill_and_decode_rows(self):
        r = LP.parse_stats(LOG)
        self.assertEqual(len(r["rows"]), 2)                               # the unstamped line is not a row
        p, d = r["rows"]
        self.assertEqual((p["kind"], p["new_seq"], p["new_token"], p["cached_token"], p["running"], p["queue"]), ("prefill", 2, 8192, 512, 3, 7))
        self.assertEqual((p["token_usage"], p["mamba_usage"]), (0.01, 0.02))
        self.assertEqual((d["kind"], d["running"], d["queue"], d["token_usage"], d["mamba_usage"], d["gen_tput"]), ("decode", 5, 4, 0.35, 0.04, 812.5))
        self.assertTrue(r["ms_resolution"])
        self.assertAlmostEqual(d["t"] - p["t"], 1.15, places=3)

    def test_seconds_resolution_flagged(self):
        r = LP.parse_stats("[2026-12-02 08:00:39] Decode batch, #running-req: 1, #queue-req: 0,")
        self.assertFalse(r["ms_resolution"])

    def test_utc_conversion(self):
        self.assertEqual(LP.utc_sec("1970-01-02 00:00:00"), 86400.0)


class RetractTest(unittest.TestCase):
    def test_counts_of_the_four_strings(self):
        r = LP.parse_retract_log(LOG)
        self.assertEqual(r["counts"][LP.STR_POOL_FULL], 2)
        self.assertEqual(r["counts"][LP.STR_RETRACTED], 3)
        self.assertEqual(r["counts"][LP.STR_TESTING], 2)
        self.assertEqual(r["counts"][LP.STR_ABORT_LAST], 1)

    def test_events_with_real_retractions_are_the_candidates(self):
        r = LP.parse_retract_log(LOG)
        self.assertEqual(r["event_source"], "retracted_reqs")
        self.assertEqual(len(r["event_times"]), 2)                         # the "#retracted_reqs: 0" line is not an event
        self.assertEqual(r["n_retracted_from_log"], 3)
        self.assertTrue(r["events"][1]["pool_full"])

    def test_bare_testing_lines_are_not_events(self):
        # audit r1 m2: the "Testing retraction"-only substitute for event times is gone; an event needs `#retracted_reqs: N`, N >= 1
        txt = "[2026-12-02 08:00:41.000] Testing retraction\n[2026-12-02 08:00:42.000] Testing retraction\n"
        r = LP.parse_retract_log(txt)
        self.assertEqual(r["event_source"], "retracted_reqs")
        self.assertEqual(r["event_times"], [])
        self.assertEqual(r["counts"][LP.STR_TESTING], 2)
        self.assertEqual(r["n_retracted_from_log"], 0)

    def test_real_forced_line_is_an_event_and_zero_count_is_not(self):
        # scheduler.py:2620-2626: "Testing retraction. #retracted_reqs: N, #new_tokens_gained: X" (no "KV cache pool is full")
        txt = ("[2026-12-02 08:00:41.000] Testing retraction. #retracted_reqs: 1, #new_tokens_gained: 120\n"
               "[2026-12-02 08:00:42.000] Testing retraction. #retracted_reqs: 0, #new_tokens_gained: 0\n")
        r = LP.parse_retract_log(txt)
        self.assertEqual(len(r["event_times"]), 1)
        self.assertEqual(r["n_retracted_from_log"], 1)
        self.assertTrue(r["events"][0]["testing"] and not r["events"][0]["pool_full"])
        self.assertEqual(LP.retract_lines_in(r["events"], LP.utc_sec("2026-12-02 08:00:40"), LP.utc_sec("2026-12-02 08:00:50")), {"lines": 1, "n": 1})
        self.assertEqual(LP.retract_lines_in(r["events"], LP.utc_sec("2026-12-02 08:00:42"), LP.utc_sec("2026-12-02 08:00:50")), {"lines": 0, "n": 0})

    def test_empty_log(self):
        r = LP.parse_retract_log("nothing here\n")
        self.assertEqual(r["event_times"], [])
        self.assertEqual(sum(r["counts"].values()), 0)


class MetricsTest(unittest.TestCase):
    LIVE = 'sglang:num_running_reqs{model_name="m"} 3.0\nsglang:prompt_tokens_total{model_name="m"} 100.0\n'

    def test_lazy_counters_absent_means_zero_when_the_scrape_is_live(self):
        m0, m1 = LP.parse_metrics("# HELP x\n" + self.LIVE), LP.parse_metrics("# HELP x\n" + self.LIVE)
        self.assertTrue(LP.scrape_ok(m0) and LP.scrape_ok(m1))
        self.assertNotIn(LP.METRIC_RETRACTED_REQS, m1)
        d = LP.retract_delta(m0, m1)
        self.assertEqual((d[LP.METRIC_RETRACTED_REQS], d[LP.METRIC_RETRACTED_IN], d[LP.METRIC_RETRACTED_OUT]), (0.0, 0.0, 0.0))

    def test_counter_born_between_the_scrapes(self):
        m0 = LP.parse_metrics(self.LIVE)
        m1 = LP.parse_metrics(self.LIVE + 'sglang:num_retracted_requests_total{model_name="m"} 3.0\nsglang:num_retracted_input_tokens_total{model_name="m"} 3000.0\n'
                              'sglang:num_retracted_output_tokens_total{model_name="m"} 90.0\n')
        self.assertEqual(LP.retract_delta(m0, m1)[LP.METRIC_RETRACTED_REQS], 3.0)

    def test_empty_or_foreign_body_is_not_a_scrape(self):
        self.assertFalse(LP.scrape_ok(LP.parse_metrics("")))
        self.assertFalse(LP.scrape_ok(LP.parse_metrics("# HELP x\nfoo_total 1\n")))


class ReqStatsTest(unittest.TestCase):
    def test_negative_queue_duration_is_read_and_marked_retracted(self):
        # a retraction re-stamps wait_queue_entry_time after forward_entry_time (req_time_stats.py:590-610): queue_duration < 0 (audit r1 M5)
        line = "[2026-12-02 08:00:45.000] Req Time Stats(rid=a, input len=10, output len=5, type=unified): queue_duration=-1234.50ms, forward_duration=1.00ms, start_time=5.0\n"
        q = LP.parse_req_time_stats(line)["a"]
        self.assertAlmostEqual(q["queue_s"], -1.2345)
        self.assertTrue(q["retracted"])
        self.assertFalse(LP.parse_req_time_stats(LOG)["job.cell.s1r5"]["retracted"])

    def test_queue_duration_and_entry(self):
        r = LP.parse_req_time_stats(LOG)
        q = r["job.cell.s1r5"]
        self.assertAlmostEqual(q["queue_s"], 0.2505)
        self.assertAlmostEqual(q["entry_s"], 1764662400.0 + 0.2505)
        self.assertEqual((q["input_len"], q["output_len"]), (1200, 20))


class ServerArgsTest(unittest.TestCase):
    def test_flag_lookup(self):
        line = LP.server_args_line(LOG)
        self.assertEqual(LP.server_args_flag(line, "disable_radix_cache"), "True")
        self.assertEqual(LP.server_args_flag(line, "chunked_prefill_size"), "8192")
        self.assertIsNone(LP.server_args_flag(line, "nope"))
        self.assertIsNone(LP.server_args_line("no dump"))


class MetricsTest(unittest.TestCase):
    TEXT = ('# HELP sglang:num_retracted_requests_total x\n# TYPE sglang:num_retracted_requests_total counter\n'
            'sglang:num_retracted_requests_total{model_name="m",tp_rank="0"} 3.0\nsglang:num_retracted_requests_total{model_name="m",tp_rank="1"} 2.0\n'
            'sglang:num_retracted_requests_created{model_name="m"} 1.7e9\n'
            'sglang:num_retracted_input_tokens_total{model_name="m"} 1000.0\nsglang:num_retracted_output_tokens_total{model_name="m"} 250.0\n'
            'sglang:prompt_tokens_total{model_name="m"} 90000.0\nsglang:other_total 5\n')

    def test_sums_over_labels_and_ignores_created(self):
        m = LP.parse_metrics(self.TEXT)
        self.assertEqual(m[LP.METRIC_RETRACTED_REQS], 5.0)
        self.assertEqual(m[LP.METRIC_RETRACTED_IN], 1000.0)
        self.assertEqual(m[LP.METRIC_RETRACTED_OUT], 250.0)
        self.assertEqual(m[LP.METRIC_PROMPT_TOKENS], 90000.0)
        self.assertNotIn("sglang:other_total", m)

    def test_absent_counter_is_absent_not_zero(self):
        m = LP.parse_metrics("# nothing\n")
        self.assertEqual(m, {})

    def test_delta(self):
        d = LP.metrics_delta({LP.METRIC_RETRACTED_REQS: 2.0}, {LP.METRIC_RETRACTED_REQS: 5.0, LP.METRIC_RETRACTED_IN: 7.0})
        self.assertEqual(d, {LP.METRIC_RETRACTED_REQS: 3.0, LP.METRIC_RETRACTED_IN: 7.0})


if __name__ == "__main__":
    unittest.main()
