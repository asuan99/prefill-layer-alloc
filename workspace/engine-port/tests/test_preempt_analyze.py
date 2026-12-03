"""CPU tests of pf_analyze.py on hand-built records: retraction gap matching, side-effect windows, extend tokens, pooling into the sec 5 label (end to end from cell
summaries), validity rules, forced-vs-control id comparison, transfer ratio table with TCP extrapolation, throttle flags."""
import os
import sys
import unittest

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "tests"))
import preempt_synth  # noqa: F401,E402
import pf_analyze as PA  # noqa: E402
import pf_logparse as LP  # noqa: E402
import pf_rules as R  # noqa: E402
import pf_spec as S  # noqa: E402

WR = {"perf_ns": 10_000_000_000, "wall_s": 1_000_000.0}


def rec(rid, t_send_s, tokens, retr=0, input_len=1000, out=None, send_ns_base=WR["perf_ns"]):
    """tokens = [(t_s relative to the send, n)]"""
    t0 = send_ns_base + int(t_send_s * 1e9)
    return {"request_id": rid, "rid": rid, "input_len": input_len, "output_len": out or len(tokens), "t_send_ns": t0, "t_first_ns": t0 + int(tokens[0][0] * 1e9),
            "t_end_ns": t0 + int(tokens[-1][0] * 1e9), "n_tokens": tokens[-1][1], "total_retractions": retr, "finish": "length", "error": None,
            "chunks_ms": [[t * 1000.0, n] for t, n in tokens]}


def steady(n, dt=0.02, start=0.1):
    return [(start + i * dt, i + 1) for i in range(n)]


def with_pause(n, at, pause, dt=0.02, start=0.1):
    out, t = [], start
    for i in range(n):
        if i == at:
            t += pause
        out.append((t, i + 1))
        t += dt
    return out


class GapMatchTest(unittest.TestCase):
    def test_gap_containing_the_event_is_the_recompute_window(self):
        r = rec("a", 0.0, with_pause(100, 40, 1.5), retr=1)
        ev_wall = WR["wall_s"] + 0.1 + 40 * 0.02 + 0.2                 # inside the pause
        w = PA.match_retraction_gaps([r], [ev_wall], WR)
        self.assertEqual(len(w), 1)
        self.assertAlmostEqual(w[0]["gap_s"], 1.52, places=2)
        self.assertEqual(w[0]["request_id"], "a")

    def test_k_retractions_take_k_gaps_that_contain_events(self):
        toks, t = [], 0.1
        for i in range(120):
            if i in (30, 80):
                t += 1.0
            toks.append((t, i + 1))
            t += 0.02
        r = rec("a", 0.0, toks, retr=2)
        evs = [WR["wall_s"] + toks[29][0] + 0.3, WR["wall_s"] + toks[79][0] + 0.3]
        self.assertEqual(len(PA.match_retraction_gaps([r], evs, WR)), 2)
        self.assertEqual(len(PA.match_retraction_gaps([r], evs[:1], WR)), 1)                      # one event -> only the gap that contains it

    def test_unretracted_requests_and_long_gaps_without_events_are_ignored(self):
        r1 = rec("a", 0.0, with_pause(100, 40, 2.0), retr=0)
        r2 = rec("b", 0.0, with_pause(300, 150, 3.0), retr=1)                                     # big gap, but no log event inside it (r1's gap holds the event)
        w = PA.match_retraction_gaps([r1, r2], [WR["wall_s"] + 0.1 + 40 * 0.02 + 0.5], WR)
        self.assertEqual(w, [])

    def test_ordinary_gaps_near_an_event_are_not_windows(self):
        r = rec("a", 0.0, steady(100), retr=1)                                                    # retracted per the counter, but no stall: nothing to match
        self.assertEqual(PA.match_retraction_gaps([r], [WR["wall_s"] + 0.5], WR), [])

    def test_event_stamp_slightly_before_the_last_token_is_tolerated(self):
        r = rec("a", 0.0, with_pause(100, 40, 1.0), retr=1)
        t_last = 0.1 + 39 * 0.02
        self.assertEqual(len(PA.match_retraction_gaps([r], [WR["wall_s"] + t_last - 0.5], WR)), 1)
        self.assertEqual(len(PA.match_retraction_gaps([r], [WR["wall_s"] + t_last - 1.5], WR)), 0)


class SideEffectTest(unittest.TestCase):
    def test_other_requests_slow_down_inside_the_window_only(self):
        ret = rec("r", 0.0, with_pause(200, 50, 2.0), retr=1)
        # other request: 20 ms steps, but 100 ms steps while the retracted request re-computes (t in 1.1..3.1 s)
        toks, t = [], 0.1
        for i in range(400):
            toks.append((t, i + 1))
            t += 0.1 if 1.1 <= t <= 3.1 else 0.02
        oth = rec("o", 0.0, toks)
        ev = WR["wall_s"] + 0.1 + 50 * 0.02 + 0.1
        w = PA.match_retraction_gaps([ret, oth], [ev], WR)
        span = (WR["perf_ns"], WR["perf_ns"] + int(12e9))
        se = PA.side_effect(w, [ret, oth], [ev], WR, span)
        self.assertEqual(se["n_windows"], 1)
        self.assertGreater(se["window"]["p50"], 0.09)
        self.assertGreater(se["n_null_windows"], 0)
        self.assertLess(se["null"]["p50"], 0.03)
        self.assertGreater(se["diff_p50_s"], 0.05)

    def test_no_effect_gives_zero_difference(self):
        ret = rec("r", 0.0, with_pause(200, 50, 2.0), retr=1)
        oth = rec("o", 0.0, steady(400))
        ev = WR["wall_s"] + 0.1 + 50 * 0.02 + 0.1
        w = PA.match_retraction_gaps([ret, oth], [ev], WR)
        se = PA.side_effect(w, [ret, oth], [ev], WR, (WR["perf_ns"], WR["perf_ns"] + int(7.5e9)))
        self.assertAlmostEqual(se["diff_p50_s"], 0.0, places=6)

    def test_retracted_request_is_excluded_from_the_other_requests(self):
        ret = rec("r", 0.0, with_pause(200, 50, 2.0), retr=1)
        vals = PA.other_itl_in([ret], {"r"}, 0, 10**12)
        self.assertEqual(vals, [])


class ExtendTokensTest(unittest.TestCase):
    def test_prefill_lines_inside_the_window(self):
        rows = [{"t": WR["wall_s"] + 1.0, "kind": "prefill", "new_token": 8192, "cached_token": 0}, {"t": WR["wall_s"] + 1.5, "kind": "prefill", "new_token": 4000, "cached_token": 100},
                {"t": WR["wall_s"] + 1.5, "kind": "decode", "new_token": None, "cached_token": None}, {"t": WR["wall_s"] + 9.0, "kind": "prefill", "new_token": 7, "cached_token": 0}]
        e = PA.prefill_extend_tokens(rows, WR, WR["perf_ns"] + int(0.5e9), WR["perf_ns"] + int(2e9))
        self.assertEqual((e["n_batches"], e["new_tokens"], e["cached_tokens"]), (2, 12192, 100))


class SeriesTest(unittest.TestCase):
    def test_itl_spreads_multi_token_chunks(self):
        r = rec("a", 0.0, [(0.1, 1), (0.2, 2), (0.4, 4), (0.5, 5)])
        v = PA.itl_values(r)
        self.assertEqual(len(v), 4)
        self.assertEqual([round(x, 3) for x in v], [0.1, 0.1, 0.1, 0.1])

    def test_chunk_without_count_advances_by_one(self):
        r = {"chunks_ms": [[100.0, -1], [200.0, -1], [300.0, -1]]}
        self.assertEqual(len(PA.itl_values(r)), 2)

    def test_ttft(self):
        self.assertAlmostEqual(PA.ttft_s(rec("a", 0.0, steady(3, start=0.5))), 0.5)
        self.assertIsNone(PA.ttft_s({"t_first_ns": None, "t_send_ns": 1}))


def ramp_queue(seed=1, slope=0.05, n=300):
    import random
    rng = random.Random(seed)
    return [[i * 2.0, 3.0 + slope * i * 2.0 + rng.gauss(0, 1.0)] for i in range(n)]


def summary(config="n_on", frac=0.6, seed=1, boot="b0", retracted=0, sent=1000, rec_tok=0, in_tok=100000, metrics=True, done=1000, p95=0.5, rate=1.0, retracted_hi=None, flush_ok=True,
            mismatch=False, queue=None, log_p95=None):
    return {"config": config, "frac": frac, "seed": seed, "boot_id": boot, "cell_id": f"f{frac}_s{seed}", "retracted_reqs": retracted, "n_sent": sent, "n_requests": sent,
            "retracted_reqs_hi": retracted if retracted_hi is None else retracted_hi, "flush_ok": flush_ok, "retract_log_crosscheck": {"mismatch": mismatch},
            "recomputed_tokens": rec_tok if metrics else None, "input_tokens": in_tok, "metrics_available": metrics, "n_done": done, "rate": rate,
            "admission_wait_s": {"p95": log_p95}, "client_wait_s": {"p95": p95}, "trace_hash": f"h{frac}{seed}", "queue_series": queue, "cell_s": 600.0}


def four_runs(config="n_on", frac=0.6, **kw):
    return [summary(config, frac, s, b, **kw) for b in ("b0", "b1") for s in (1, 2)]


def sat_cell(saturated=True):
    """four runs of the 1.2 lambda_sat cell: ramping (saturated) or flat waiting-count series"""
    return [summary("n_on", 1.2, s, b, queue=ramp_queue(i + 1, 0.05 if saturated else 0.0)) for i, (b, s) in enumerate((b, s) for b in ("b0", "b1") for s in (1, 2))]


class PoolAndLabelTest(unittest.TestCase):
    def label(self, c06, c09, sat=True):
        pooled = PA.pool(c06 + c09 + (sat_cell(True) if sat is True else sat_cell(False) if sat is False else []))
        return PA.judged_label(pooled)

    def test_fold_end_to_end(self):
        r = self.label(four_runs(frac=0.6, retracted=2, rec_tok=100), four_runs(frac=0.9, retracted=5, rec_tok=500))
        self.assertEqual(r["label"], "접음")
        self.assertEqual(r["cells"]["0.6"]["requests"], 4000)
        self.assertEqual(r["cells"]["0.6"]["retracted"], 8)
        self.assertNotIn("caution", r)

    def test_pooling_not_averaging_of_boots_and_seeds(self):
        # two runs 0 %, two runs 2 % -> pooled 1 % -> not fold, hold
        runs = [summary(seed=1, boot="b0", retracted=0), summary(seed=2, boot="b0", retracted=0), summary(seed=1, boot="b1", retracted=20), summary(seed=2, boot="b1", retracted=20)]
        r = self.label(runs, four_runs(frac=0.9))
        self.assertEqual(r["label"], "보류")

    def test_keep_by_one_cell(self):
        r = self.label(four_runs(frac=0.6), four_runs(frac=0.9, retracted=60))
        self.assertEqual(r["label"], "유지")

    def test_invalid_runs_do_not_count_and_withhold(self):
        runs = four_runs(frac=0.6)
        runs[0]["metrics_available"] = False
        runs[0]["recomputed_tokens"] = None
        pooled = PA.pool(runs + four_runs(frac=0.9) + sat_cell())
        self.assertEqual(pooled[("n_on", 0.6)]["n_runs"], 3)
        self.assertEqual(pooled[("n_on", 0.6)]["n_invalid"], 1)
        self.assertEqual(PA.judged_label(pooled)["label"], "판정 불가")

    def test_caution_when_wait_surges_before_1_2(self):
        r = self.label(four_runs(frac=0.6, p95=1.0), four_runs(frac=0.9, p95=8.0))
        self.assertEqual(r["label"], "접음")
        self.assertEqual(r["caution"], R.CAUTION_SENTENCE)
        self.assertTrue(r["surge"]["surge"])

    def test_other_configs_are_descriptive_and_never_labelled(self):
        s = four_runs(frac=0.6) + four_runs(frac=0.9) + sat_cell() + four_runs("n_off", 0.6, retracted=900) + four_runs("a31_on", 0.9, retracted=900)
        r = PA.judged_label(PA.pool(s))
        self.assertEqual(r["label"], "접음")
        self.assertIn("unlabeled", r["scope"])

    # ---- audit r1 M3: the pooled 1.2 lambda_sat cell must be saturated by the registered rule ----
    def test_unsaturated_or_absent_1_2_cell_withholds_the_label(self):
        for sat in (False, None):
            r = self.label(four_runs(frac=0.6), four_runs(frac=0.9), sat=sat)
            self.assertEqual(r["label"], R.UNLOCATED)
            self.assertEqual(r["label_if_located"], "접음")
        self.assertEqual(self.label(four_runs(frac=0.6), four_runs(frac=0.9), sat=False)["sat12"]["status"], "OK")
        self.assertEqual(self.label(four_runs(frac=0.6), four_runs(frac=0.9), sat=None)["sat12"]["status"], "ABSENT")

    def test_sat12_needs_min_runs(self):
        # audit r2 MINOR: fewer than MIN_RUNS valid runs of the 1.2 cell -> no saturation verdict
        r = PA.sat12_of(PA.pool(sat_cell(True)[:3]))
        self.assertEqual((r["status"], r["saturated"], r["n_runs"]), ("TOO_FEW_RUNS", False, 3))

    def test_saturated_1_2_cell_in_one_run_only_is_judged_on_the_pool(self):
        runs = sat_cell(False)
        runs[0]["queue_series"] = ramp_queue(7, 0.5)                       # one steeply ramping run among flat ones
        r = PA.judged_label(PA.pool(four_runs(frac=0.6) + four_runs(frac=0.9) + runs))
        self.assertEqual(r["sat12"], PA.sat12_of(PA.pool(runs)))                   # ONE verdict for the cell, from the pooled valid runs
        self.assertEqual(r["sat12"]["n_runs"], 4)

    def test_invalid_1_2_runs_do_not_feed_the_pooled_series(self):
        runs = sat_cell(True)
        for r in runs:
            r["flush_ok"] = False
        self.assertEqual(PA.judged_label(PA.pool(four_runs(frac=0.6) + four_runs(frac=0.9) + runs))["label"], R.UNLOCATED)

    def test_valid_run_rules(self):
        self.assertTrue(PA.valid_run(summary())[0])
        self.assertFalse(PA.valid_run(summary(done=0))[0])
        c = summary()
        c["n_sent"] = 10
        self.assertFalse(PA.valid_run(c)[0])

    # ---- audit r1 B1 / M4: validity conditions that the label depends on ----
    def test_failed_flush_makes_the_run_invalid(self):
        ok, why = PA.valid_run(summary(flush_ok=False))
        self.assertFalse(ok)
        self.assertTrue(any("flush" in w for w in why))
        runs = four_runs(frac=0.6)
        runs[0]["flush_ok"] = False
        self.assertEqual(PA.pool(runs)[("n_on", 0.6)]["n_runs"], 3)

    def test_counter_log_disagreement_makes_the_run_invalid(self):
        ok, why = PA.valid_run(summary(mismatch=True))
        self.assertFalse(ok)
        self.assertTrue(any("disagree" in w for w in why))

    def test_trace_hash_consistency_across_configs(self):
        a = [summary("n_on", 0.6, 1), summary("n_off", 0.6, 1)]
        self.assertTrue(PA.consistency(a)["trace_hash_equal_across_configs"])
        a[1]["trace_hash"] = "other"
        self.assertFalse(PA.consistency(a)["trace_hash_equal_across_configs"])


class TransferTableTest(unittest.TestCase):
    def test_extrapolation_marked_and_nvlink_blank(self):
        import xt_spec as XS
        b = XS.bytes_model("nano")
        tcp = {L: (5.0 + (b["s"] + b["k"] * L) / 1.3e9 * 1000.0) for L in (1024, 4096, 16384, 32768, 65536)}
        rows = PA.ratio_table({("off", 126976): 14.0, ("off", 4096): 0.5}, {"tcp": tcp, "nvlink": {4096: 8.0}})
        by = {r["L"]: r for r in rows}
        self.assertFalse(by[4096]["tcp"]["extrapolated"])
        self.assertAlmostEqual(by[4096]["tcp"]["ratio"], tcp[4096] / 1000.0 / 0.5)
        self.assertTrue(by[126976]["tcp"]["extrapolated"])
        want = 5.0 + (b["s"] + b["k"] * 126976) / 1.3e9 * 1000.0
        self.assertAlmostEqual(by[126976]["tcp"]["transfer_ms"], want, delta=want * 1e-6)
        self.assertIsNone(by[126976]["nvlink"]["transfer_ms"])                                   # NVLink is not extrapolated
        self.assertAlmostEqual(by[4096]["nvlink"]["ratio"], 8.0 / 1000.0 / 0.5)

    def test_load_transfer_reads_nano_cells(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "a.json")
            json.dump({"cells": {"nano|tcp|1024": {"rep_ms": 130.9}, "a31|tcp|1024": {"rep_ms": 1.0}, "nano|nvlink|1024": {"rep_ms": 8.0}}}, open(p, "w"))
            self.assertEqual(PA.load_transfer(p), {"tcp": {1024: 130.9}, "nvlink": {1024: 8.0}})


class ThrottleTest(unittest.TestCase):
    row = "0, GPU-abc, NVIDIA A100, 580.1, 1410 MHz, 1410 MHz, 200 W, 400 W, 400 W, 40, {mask}"

    def snap(self, mask):
        return {"rows": [self.row.format(mask=mask)]}

    def test_idle_and_none_are_not_flags(self):
        self.assertFalse(PA.throttle_flags(self.snap("0x0000000000000000"), self.snap("0x0000000000000001"))["flagged"])

    def test_power_cap_is_flagged(self):
        f = PA.throttle_flags(self.snap("0x0000000000000004"))
        self.assertTrue(f["flagged"])
        self.assertEqual(f["throttle_masks"], ["0x0000000000000004"])


class CellSummaryTest(unittest.TestCase):
    def meta(self, **kw):
        m = {"cell_id": "c", "boot_id": "b", "config": "n_on", "seed": 1, "frac": 0.6, "rate": 1.0, "cell_s": 10.0, "drain_s": 5.0, "trace_hash": "h", "n_requests": 3,
             "excluded": {"n": 0, "of": 3, "share": 0.0}, "realized_rate": 0.3, "aborted_at_drain": 0, "t_load_start_wall": WR["wall_s"], "wall_ref": WR,
             "metrics0": {"metrics": {LP.METRIC_RUNNING: 0.0, LP.METRIC_RETRACTED_REQS: 1.0, LP.METRIC_RETRACTED_IN: 100.0, LP.METRIC_RETRACTED_OUT: 50.0}, "wall_s": WR["wall_s"] - 1.0},
             "metrics1": {"metrics": {LP.METRIC_RUNNING: 0.0, LP.METRIC_RETRACTED_REQS: 3.0, LP.METRIC_RETRACTED_IN: 1100.0, LP.METRIC_RETRACTED_OUT: 350.0}, "wall_s": WR["wall_s"] + 14.0},
             "flush": {"ok": True, "status": 200, "tries": 1}, "smi0": {}, "smi1": {}}
        m.update(kw)
        return m

    def test_counts_and_fractions(self):
        recs = [rec("a", 0.0, steady(10), retr=2, input_len=500), rec("b", 0.1, steady(10), retr=0, input_len=700), rec("c", 0.2, steady(10), retr=1, input_len=300)]
        for r in recs:
            r["rid"] = "b.c." + r["request_id"]
        log = (f"[{SY_stamp(WR['wall_s'] + 1)}] Decode batch, #running-req: 3, #queue-req: 2, full token usage: 0.5, mamba usage: 0.1,\n"
               f"[{SY_stamp(WR['wall_s'] + 2)}] KV cache pool is full. Retract requests. #retracted_reqs: 1, #new_token_ratio: 0.1 -> 0.2\n"
               f"[{SY_stamp(WR['wall_s'] + 99)}] KV cache pool is full. Retract requests. #retracted_reqs: 1, #new_token_ratio: 0.1 -> 0.2\n"
               f"[{SY_stamp(WR['wall_s'] + 3)}] Req Time Stats(rid=b.c.a, input len=500, output len=10, type=unified): queue_duration=2000.0ms, forward_duration=1.0ms, start_time=1.0\n")
        s = PA.cell_summary(self.meta(), recs, log)
        self.assertEqual((s["retracted_reqs"], s["retractions_total"], s["n_sent"], s["input_tokens"]), (2, 3, 3, 1500))
        self.assertEqual(s["recomputed_tokens"], 1000 + 300)
        self.assertEqual(s["client_vs_metric_retractions"], {"client": 3, "metric": 2.0})
        self.assertEqual(s["log_counts_in_window"][LP.STR_POOL_FULL], 1)                                # the line 99 s later is outside the window
        self.assertEqual(s["queue"]["max"], 2)
        self.assertEqual(s["admission_wait_s"]["p50"], 2.0)
        self.assertEqual(s["admission_wait_s"]["n_matched"], 1)
        self.assertEqual(s["admission_wait_s"]["n_unlogged"], 2)                                         # M5: requests without a "Req Time Stats" line are disclosed
        self.assertEqual((s["retracted_reqs_hi"], s["flush_ok"]), (2, True))

    def test_aborted_requests_are_not_done_but_counted_in_the_denominator(self):
        recs = [rec("a", 0.0, steady(10)), rec("b", 0.1, steady(5))]
        recs[1]["aborted_at_drain"] = True
        recs[1]["finish"] = "abort"
        s = PA.cell_summary(self.meta(n_requests=2, aborted_at_drain=1), recs, "")
        self.assertEqual((s["n_sent"], s["n_done"], s["n_aborted_at_drain"]), (2, 1, 1))


LIVE = {LP.METRIC_RUNNING: 0.0, LP.METRIC_PROMPT_TOKENS: 0.0}


def lazy_meta(base, delta_req=0, flush_ok=True, **kw):
    """meta of a cell whose retraction counters are born between the two scrapes (delta_req > 0) or never exist (0)."""
    m1 = dict(LIVE)
    if delta_req:
        m1.update({LP.METRIC_RETRACTED_REQS: float(delta_req), LP.METRIC_RETRACTED_IN: 100.0 * delta_req, LP.METRIC_RETRACTED_OUT: 10.0 * delta_req})
    base.update({"metrics0": {"metrics": dict(LIVE), "wall_s": WR["wall_s"] - 1.0}, "metrics1": {"metrics": m1, "wall_s": WR["wall_s"] + 14.0},
                 "flush": {"ok": flush_ok, "status": 200 if flush_ok else 400, "tries": 1}})
    base.update(kw)
    return base


class LazyCounterTest(unittest.TestCase):
    """Audit r1 B1 / M1 / M4 / M5 through cell_summary + valid_run + pool + judged_label."""
    mk = CellSummaryTest.meta

    def cs(self, delta_req=0, log_n=0, frac=0.6, seed=1, boot="b0", n=50, flush_ok=True, recs=None):
        meta = lazy_meta(self.mk(cell_id=f"f{frac}_s{seed}", boot_id=boot, frac=frac, seed=seed, n_requests=n), delta_req, flush_ok)
        recs = recs or [rec(f"r{i}", 0.01 * i, steady(5)) for i in range(n)]
        for r in recs:
            r["rid"] = f"{boot}.c." + r["request_id"]
        log = "".join(f"[{SY_stamp(WR['wall_s'] + 2 + k)}] KV cache pool is full. Retract requests. #retracted_reqs: 1, #new_token_ratio: 0.1 -> 0.2\n" for k in range(log_n))
        return PA.cell_summary(meta, recs, log)

    def test_counters_absent_everywhere_is_zero_retractions_and_a_valid_run(self):
        c = self.cs(0, 0)
        self.assertTrue(c["metrics_available"])
        self.assertFalse(c["retract_counter_present"])
        self.assertEqual((c["retracted_reqs"], c["retracted_reqs_hi"], c["recomputed_tokens"]), (0, 0, 0.0))
        self.assertEqual(PA.valid_run(c), (True, []))

    def test_counter_absent_but_log_has_retraction_lines_is_invalid(self):
        c = self.cs(0, 2)
        self.assertTrue(c["retract_log_crosscheck"]["mismatch"])
        ok, why = PA.valid_run(c)
        self.assertFalse(ok)
        self.assertTrue(any("disagree" in w for w in why))

    def test_counter_nonzero_but_no_log_line_is_invalid_and_both_nonzero_is_valid(self):
        self.assertFalse(PA.valid_run(self.cs(3, 0))[0])
        self.assertTrue(PA.valid_run(self.cs(3, 1))[0])

    def test_dead_scrape_is_invalid(self):
        meta = lazy_meta(self.mk(n_requests=3), 0)
        meta["metrics1"] = {"metrics": {}, "error": "URLError", "wall_s": WR["wall_s"] + 14.0}
        recs = [rec(f"r{i}", 0.1 * i, steady(5)) for i in range(3)]
        for r in recs:
            r["rid"] = "b.c." + r["request_id"]
        c = PA.cell_summary(meta, recs, "")
        self.assertFalse(c["metrics_available"])
        self.assertFalse(PA.valid_run(c)[0])

    def test_failed_flush_is_invalid(self):
        c = self.cs(0, 0, flush_ok=False)
        self.assertFalse(c["flush_ok"])
        self.assertFalse(PA.valid_run(c)[0])

    # ---- M1: a request retracted and then aborted before re-admission carries no total_retractions ----
    def test_unseen_retraction_events_raise_the_upper_bound_only(self):
        recs = [rec(f"r{i}", 0.01 * i, steady(5)) for i in range(50)]
        recs[3]["total_retractions"] = None                                    # the abort-path final chunk has no counter
        recs[3]["finish"] = "abort"
        c = self.cs(3, 1, recs=recs)
        # audit r2 MINOR: 3 metric events but only 1 request did not complete -> the upper bound is 1, not 3
        self.assertEqual((c["retracted_reqs"], c["retractions_total"], c["retracted_reqs_hi"]), (0, 0, 1))
        self.assertEqual(c["n_unobserved_retr"], 1)

    def test_bounds_that_straddle_a_boundary_withhold_the_label_end_to_end(self):
        def recs(unseen):
            rs = [rec(f"r{i}", 0.01 * i, steady(5)) for i in range(50)]
            for r in rs[:unseen]:                                           # the unseen retracted requests never completed (abort path, no counter)
                r["total_retractions"], r["finish"] = None, "abort"
            return rs

        def runs(frac, unseen):
            return [self.cs(unseen, 1 if unseen else 0, frac, s, b, recs=recs(unseen)) for b in ("b0", "b1") for s in (1, 2)]
        pooled = PA.pool(runs(0.6, 3) + runs(0.9, 0) + sat_cell(True))
        e = pooled[("n_on", 0.6)]
        self.assertEqual((e["retracted"], e["retracted_hi"], e["requests"]), (0, 12, 200))
        lab = PA.judged_label(pooled)
        self.assertEqual(lab["label"], R.UNOBSERVED)
        self.assertEqual((lab["label_lower"], lab["label_upper"]), ("접음", "유지"))
        # without the unseen events the same cells fold
        self.assertEqual(PA.judged_label(PA.pool(runs(0.6, 0) + runs(0.9, 0) + sat_cell(True)))["label"], "접음")

    def test_denominator_is_requests_sent_including_aborted_ones(self):
        recs = [rec(f"r{i}", 0.01 * i, steady(5)) for i in range(50)]
        for r in recs[:5]:
            r["aborted_at_drain"] = True
            r["finish"] = "abort"
        c = self.cs(0, 0, recs=recs)
        self.assertEqual((c["n_sent"], c["n_done"]), (50, 45))
        self.assertEqual(PA.pool([c] * 1)[("n_on", 0.6)]["requests"], 50)

    # ---- M5 ----
    def test_negative_queue_duration_is_marked_not_dropped_and_unlogged_is_disclosed(self):
        meta = lazy_meta(self.mk(n_requests=3), 0)
        recs = [rec(f"r{i}", 0.1 * i, steady(5)) for i in range(3)]
        for r in recs:
            r["rid"] = "b.c." + r["request_id"]
        log = (f"[{SY_stamp(WR['wall_s'] + 1)}] Req Time Stats(rid=b.c.r0, input len=1, output len=5, type=unified): queue_duration=3000.00ms, forward_duration=1.0ms, start_time=1.0\n"
               f"[{SY_stamp(WR['wall_s'] + 1)}] Req Time Stats(rid=b.c.r1, input len=1, output len=5, type=unified): queue_duration=-800.00ms, forward_duration=1.0ms, start_time=1.0\n")
        c = PA.cell_summary(meta, recs, log)
        w = c["admission_wait_s"]
        self.assertEqual((w["n_matched"], w["n_retracted_marked"], w["n_unlogged"]), (1, 1, 1))
        self.assertEqual(w["p50"], 3.0)

    def test_client_wait_keeps_requests_without_a_first_token(self):
        meta = lazy_meta(self.mk(n_requests=3), 0)
        recs = [rec(f"r{i}", 0.1 * i, steady(5)) for i in range(3)]
        recs[2].update(t_first_ns=None, chunks_ms=[], n_tokens=0, aborted_at_drain=True, t_end_ns=recs[2]["t_send_ns"] + int(20e9))
        for r in recs:
            r["rid"] = "b.c." + r["request_id"]
        c = PA.cell_summary(meta, recs, "")
        cw = c["client_wait_s"]
        self.assertEqual((cw["n"], cw["n_censored"]), (3, 1))
        self.assertGreater(cw["p95"], 15.0)                                          # the 20 s censored request dominates p95: nothing missing
        self.assertEqual(c["ttft_s"]["n"], 2)                                        # the TTFT percentiles alone would have dropped it


class IdleGapTest(unittest.TestCase):
    def test_gap_ratio_between_the_two_jobs(self):
        g = PA.idle_ttft_gap({"provenance": {"idle_ttft_s": {"1024": 0.10, "4096": 0.40}}}, [{1024: 0.12, 4096: 0.44}, {1024: 0.14}])
        self.assertAlmostEqual(g["1024"]["ratio_job3_over_job2"], 0.13 / 0.10)
        self.assertAlmostEqual(g["4096"]["ratio_job3_over_job2"], 1.1)
        self.assertEqual(g["1024"]["n_job3_boots"], 2)


def SY_stamp(t):
    return preempt_synth.utc_stamp(t)


if __name__ == "__main__":
    unittest.main()
