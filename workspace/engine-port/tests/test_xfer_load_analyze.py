"""CPU tests of the xfer-load analyzer (results/xfer_load/xl_analyze.py): log-line parsing, token-curve windows, sham windows, labels, and an
end-to-end synthetic raw directory including the phase-separation mutations (warm-up / shape-warm records must not change a label input)."""
import gzip
import json
import os
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_load"))
import xl_analyze as A  # noqa: E402
import xl_spec as L  # noqa: E402


def stats_line(room, start, bq_ms, q_ms, f_ms, speed, mb, inp=4096, breakdown=True):
    """Same text as req_time_stats.convert_to_duration (prefill branch) wrapped by schedule_batch.log_time_stats."""
    br = f"= bootstrap({bq_ms - 1:.2f}ms) + alloc_wait(1.00ms); " if breakdown else ""
    return (f"[2026-11-22 10:00:00] Req Time Stats(rid=r{room}, bootstrap_room={room}, input len={inp}, output len=1, type=prefill): "
            f"bootstrap_queue_duration({bq_ms:.2f}ms) {br}queue_duration={q_ms:.2f}ms, forward_duration={f_ms:.2f}ms, start={start:.3f}, "
            f"transfer_speed={speed:.2f}GB/s, transfer_total={mb:.2f}MB, #retries=0")


def dec_line(room, start, prealloc_ms, transfer_ms, inp=4096, breakdown=True):
    """Same text as req_time_stats.convert_to_duration (decode branch)."""
    br = f"= bootstrap({prealloc_ms - 1:.2f}ms) + alloc_wait(1.00ms); " if breakdown else ""
    return (f"[2026-11-22 10:00:00] Req Time Stats(rid=d{room}, bootstrap_room={room}, input len={inp}, output len=16, type=decode): "
            f"prealloc_queue_duration({prealloc_ms:.2f}ms) {br}transfer_duration={transfer_ms:.2f}ms; queue_duration=0.10ms, forward_duration=150.00ms, start={start:.3f}")


class LogParseTest(unittest.TestCase):
    def test_parse_both_variants_and_derived_times(self):
        txt = stats_line(11, 1000.000, 12.0, 0.5, 600.0, 10.0, 1024.0) + "\n" + stats_line(12, 1001.0, 2.0, 0.5, 90.0, 2.0, 512.0, breakdown=False) + "\nnoise\n"
        d = A.parse_req_time_stats(txt)
        self.assertEqual(sorted(d), [11, 12])
        a = d[11]
        self.assertAlmostEqual(a["latency_s"], 0.1, places=6)                   # 1024 MB / 1024 / 10 GB/s
        self.assertAlmostEqual(a["completion_s"], 1000.0 + 0.012 + 0.0005 + 0.6, places=6)
        self.assertAlmostEqual(a["queue_entry_s"], a["completion_s"] - 0.1, places=6)
        self.assertAlmostEqual(a["prefill_s"], 0.5, places=6)                   # forward - latency
        self.assertAlmostEqual(d[12]["latency_s"], 0.25, places=6)

    def test_zero_speed_gives_no_latency(self):
        d = A.parse_req_time_stats(stats_line(5, 1.0, 1.0, 1.0, 1.0, 0.0, 10.0))
        self.assertIsNone(d[5]["latency_s"])


class CurveTest(unittest.TestCase):
    def chunks(self, step=0.010, n=1000, t0=100.0, stall=None):
        out, t = [], t0
        for i in range(1, n + 1):
            t += step + (stall[1] if stall and abs(t - stall[0]) < step / 2 else 0)
            out.append((int(t * 1e9), i))
        return out

    def test_interpolation_and_window_step(self):
        cv = A.curve(self.chunks())
        self.assertAlmostEqual(A.window_step([cv], 101.0, 102.0), 0.010, places=6)
        self.assertIsNone(A.window_step([cv], 50.0, 51.0))                       # not covered
        self.assertIsNone(A.n_at(cv, 99.0))

    def test_stall_is_visible_even_when_no_chunk_arrives_in_it(self):
        ch = [(int(t * 1e9), n) for t, n in [(100.0, 0), (100.01, 1), (100.02, 2), (100.09, 3), (100.10, 4), (100.11, 5)]]
        cv = A.curve(ch)
        base = 0.010
        s = A.window_step([cv], 100.03, 100.08)                                  # no chunk inside; the bracket carries the stall
        self.assertGreater(s / base - 1, 1.0)

    def test_pooled_over_streams(self):
        a, b = A.curve(self.chunks(0.010)), A.curve(self.chunks(0.020))
        self.assertAlmostEqual(A.window_step([a, b], 101, 102), 1.0 / ((100 + 50) / 2), places=6)

    def test_sham_windows_fit_and_do_not_overlap(self):
        w = A.sham_windows(10.0, 13.0, 0.5, 3)
        self.assertEqual(len(w), 3)
        self.assertTrue(all(w[i][1] <= w[i + 1][0] + 1e-12 for i in range(2)))
        self.assertTrue(all(10.0 <= a and b <= 13.0 for a, b in w))
        self.assertEqual(len(A.sham_windows(10.0, 13.0, 1.4, 3)), 2)
        self.assertEqual(A.sham_windows(10.0, 13.0, 3.2, 3), [])                  # a window longer than the quiet interval has no placebo

    def test_pad_window(self):
        lo, hi = A.pad_window(10.0, 10.005, 0.010)
        self.assertAlmostEqual(hi - lo, L.MIN_WINDOW_STEPS * 0.010)
        self.assertAlmostEqual((lo + hi) / 2, 10.0025)
        self.assertEqual(A.pad_window(10.0, 11.0, 0.010), (10.0, 11.0))

    def test_mde_and_ci(self):
        self.assertIsNone(A.mde(None, 10))
        self.assertAlmostEqual(A.mde(0.04, 16), 1.753 * 0.04 / 4, places=6)
        c = A.boot_ci([[0.0, 0.0, 0.0], [0.0, 0.0]])
        self.assertEqual((c["point"], c["lo"], c["hi"], c["n_events"]), (0.0, 0.0, 0.0, 5))
        c = A.boot_ci([[0.1, 0.3], [0.2]])
        self.assertTrue(c["lo"] <= c["point"] <= c["hi"])


class LabelTest(unittest.TestCase):
    def test_s_label_is_descriptive_only_in_every_zone_and_boundary(self):
        """rev1 v8: the zones of rev1 v7 (fold / keep / intermediate / missing cell) no longer produce a label."""
        for r in ({"nano": 0.19, "a31": 0.19}, {"nano": 0.1, "a31": 0.5}, {"nano": 0.1, "a31": 0.3}, {"nano": 0.2, "a31": 0.9}, {"nano": 0.1}):
            self.assertEqual(A.s_label(r), "DESCRIPTIVE_ONLY")

    @staticmethod
    def cell(pt, lo, hi, mde):
        """rev1: the R label reads the lost-fraction interval (transfer_loss_fraction) and its sham-based MDE (mde_loss_fraction)."""
        return {"transfer_loss_fraction": {"point": pt, "lo": lo, "hi": hi, "n_events": 10}, "mde_loss_fraction": mde,
                "transfer_window_rel_increase": {"point": 0.5, "lo": 0.4, "hi": 0.6, "n_events": 10}, "mde_transfer": 0.5}   # window-increase fields are poisoned: must not matter

    def test_r_label_rev1_loss_fraction(self):
        f = LabelTest.cell
        # both models' upper bound below 0.20 -> FOLD (point of a31 0.12 is fine, the UPPER bound is what is tested)
        self.assertEqual(A.r_label({"nano": f(0.05, 0.0, 0.11, 0.04), "a31": f(0.12, 0.05, 0.19, 0.04)}), "FOLD")
        # a31 upper bound 0.20 is not below 0.20
        self.assertTrue(A.r_label({"nano": f(0.05, 0.0, 0.11, 0.04), "a31": f(0.12, 0.05, 0.20, 0.04)}).startswith("INTERMEDIATE"))
        # a31 lower bound >= 0.50 and Nano upper bound < 0.20 -> KEEP; a31 lower bound 0.49 -> not
        self.assertEqual(A.r_label({"nano": f(0.05, 0.0, 0.11, 0.04), "a31": f(0.7, 0.5, 0.9, 0.04)}), "KEEP")
        self.assertTrue(A.r_label({"nano": f(0.05, 0.0, 0.11, 0.04), "a31": f(0.7, 0.49, 0.9, 0.04)}).startswith("INTERMEDIATE"))
        # Nano upper bound not below 0.20 -> no KEEP even with a31 at 0.9
        self.assertTrue(A.r_label({"nano": f(0.15, 0.1, 0.22, 0.04), "a31": f(0.9, 0.8, 1.0, 0.04)}).startswith("INTERMEDIATE"))
        # MDE above half the fold line (0.10) or no placebo -> UNRESOLVED, never a fold
        self.assertTrue(A.r_label({"nano": f(0.0, -0.1, 0.05, 0.04), "a31": f(0.0, -0.1, 0.05, 0.11)}).startswith("UNRESOLVED"))
        self.assertTrue(A.r_label({"nano": f(0.0, -0.1, 0.05, None), "a31": f(0.0, -0.1, 0.05, 0.04)}).startswith("UNRESOLVED"))
        self.assertTrue(A.r_label({"nano": f(0.0, -0.1, 0.05, 0.04)}).startswith("NOT_ADJUDICATED"))
        # no difference rule any more: 0.0 vs 0.19 (both upper bounds < 0.20) folds
        self.assertEqual(A.r_label({"nano": f(0.0, -0.05, 0.02, 0.04), "a31": f(0.15, 0.1, 0.19, 0.04)}), "FOLD")

    def test_r_label_ignores_window_increase(self):
        f = LabelTest.cell
        c = f(0.05, 0.0, 0.11, 0.04)
        c["transfer_window_rel_increase"] = {"point": 9.0, "lo": 8.0, "hi": 10.0, "n_events": 10}
        c["mde_transfer"] = None
        self.assertEqual(A.r_label({"nano": c, "a31": dict(c)}), "FOLD")

    def test_r_label_detail_carries_the_descriptive_values(self):
        d = A.r_label_detail({"nano": {"transfer_loss_fraction": {"point": 0.05}, "transfer_loss_ms": {"point": 0.3}, "transfer_window_rel_increase": {"point": 0.01}}})
        self.assertEqual(d["nano"]["loss_ms"]["point"], 0.3)
        self.assertEqual(d["nano"]["window_rel_increase"]["point"], 0.01)


def mk_req(i, lat, pf, p, x_lo=None, x_hi=None):
    """A joined request by its derived values: engine latency lat, forward-minus-latency pf, confirmation delay p (X = lat - p)."""
    x = lat - p
    return {"i": i, "room": i, "rt": {"latency_s": lat, "prefill_s": pf, "forward_s": pf + lat, "forward_entry_s": 100.0 + i * 1e-4},
            "cf": {"x_point_s": x, "x_lo_s": x if x_lo is None else x_lo, "x_hi_s": x if x_hi is None else x_hi, "p_s": p, "lat_s": lat, "seen_s": 0.0, "entry_s": 0.0},
            "client_pf_s": None}


class SCellSummaryTest(unittest.TestCase):
    @staticmethod
    def rep(lat, pf, p, n=4, agg=None, count=None):
        return {"rep": 0, "n": n, "agg_mean_ms": agg, "log_mean_ms": None, "agg_count": count, "reqs": [mk_req(i, lat, pf, p) for i in range(n)]}

    def test_label_input_is_mean_x_over_solo_prefill_and_engine_metric_is_next_to_it(self):
        per_boot = {"b0": [self.rep(0.4, 1.8, 0.3), self.rep(0.2, 1.0, 0.1)], "b1": [self.rep(0.6, 2.0, 0.2)]}
        s = A.s_cell_summary(per_boot, {"b0": 0.16, "b1": 0.16}, {"b0": 0.45, "b1": 0.45})
        # X: b0 reps 0.1 and 0.1 -> 0.1 ; b1 0.4.  ratio = mean_X / P1
        self.assertAlmostEqual(s["boots"]["b0"]["ratio"], 0.1 / 0.45)
        self.assertAlmostEqual(s["boots"]["b1"]["ratio"], 0.4 / 0.45)
        self.assertAlmostEqual(s["ratio_mean_over_boots"], (0.1 / 0.45 + 0.4 / 0.45) / 2)
        # engine metric as it stands (old definition): mean latency / mean per-request prefill, NOT a label input
        self.assertAlmostEqual(s["boots"]["b0"]["engine_metric_as_is"]["ratio_mean"], 0.3 / 1.4)
        self.assertAlmostEqual(s["engine_metric_as_is_ratio_mean_over_boots"], (0.3 / 1.4 + 0.3) / 2)
        self.assertAlmostEqual(s["engine_metric_over_p1_mean_over_boots"], (0.3 / 0.45 + 0.6 / 0.45) / 2)
        self.assertEqual(s["rep_ratio_ci"]["n_events"], 3)
        self.assertEqual(s["boots"]["b0"]["n_requests"], 8)
        self.assertEqual(s["boots"]["b0"]["n_joined"], 8)

    def test_confirmation_delay_is_reported_and_batches_are_listed(self):
        s = A.s_cell_summary({"b0": [self.rep(0.4, 1.8, 0.3)]}, {}, {"b0": 0.45})
        b = s["boots"]["b0"]
        self.assertAlmostEqual(b["confirm_delay_s"]["median"], 0.3)
        self.assertEqual(b["confirm_delay_negative"], 0)
        self.assertEqual(len(b["batch_sizes_by_rep"]), 1)

    def test_missing_p1_or_decode_gives_no_label_input(self):
        s = A.s_cell_summary({"b0": [self.rep(0.4, 1.8, 0.3)]}, {})                  # no P1
        self.assertIsNone(s["ratio_mean_over_boots"])
        self.assertIsNotNone(s["engine_metric_as_is_ratio_mean_over_boots"])
        rep = self.rep(0.4, 1.8, 0.3)
        for q in rep["reqs"]:
            q["cf"] = None                                                           # decode lines missing
        s2 = A.s_cell_summary({"b0": [rep]}, {}, {"b0": 0.45})
        self.assertIsNone(s2["ratio_mean_over_boots"])
        self.assertEqual(A.s_label({"nano": s2["ratio_mean_over_boots"], "a31": 1.0}), "DESCRIPTIVE_ONLY")

    def test_metric_sum_source_is_exact_and_log_rounded_carries_the_interval(self):
        rep = self.rep(0.4, 1.8, 0.3, n=4, agg=395.0, count=4)                       # metric mean 395 ms differs from the printed-speed latency 400 ms (rounding)
        x = A.rep_x(rep)
        self.assertEqual(x["source"], "metric_sum")
        self.assertAlmostEqual(x["x_mean_s"], 0.395 - 0.3)                            # metric mean - mean P, no speed rounding
        self.assertEqual(x["x_lo_s"], x["x_hi_s"])
        rep2 = self.rep(0.4, 1.8, 0.3, n=4, agg=395.0, count=3)                      # metric counted 3 of 4 -> falls back to the log
        x2 = A.rep_x(rep2)
        self.assertEqual(x2["source"], "log_rounded")
        self.assertAlmostEqual(x2["x_mean_s"], 0.1)
        rep3 = {"rep": 0, "n": 2, "agg_mean_ms": None, "agg_count": None, "log_mean_ms": None,
                "reqs": [mk_req(0, 0.4, 1.0, 0.3, x_lo=0.08, x_hi=0.12), mk_req(1, 0.4, 1.0, 0.3, x_lo=0.06, x_hi=0.14)]}
        x3 = A.rep_x(rep3)
        self.assertAlmostEqual(x3["x_lo_s"], 0.07)
        self.assertAlmostEqual(x3["x_hi_s"], 0.13)

    def test_label_mutation_engine_metric_poison_does_not_move_the_label(self):
        """Mutation: a label that read the engine metric (old definition) would see 0.9 here; X / P1 is 0.05."""
        rep = self.rep(0.9, 1.0, 0.85, n=4)                                           # engine latency 0.9 s, but decode saw Success 0.05 s after the queue entry
        s = A.s_cell_summary({"b0": [rep]}, {}, {"b0": 1.0})
        self.assertAlmostEqual(s["ratio_mean_over_boots"], 0.05, places=9)
        self.assertGreater(s["engine_metric_over_p1_mean_over_boots"], 0.85)
        self.assertEqual(A.s_label({"nano": s["ratio_mean_over_boots"], "a31": 0.05}), "DESCRIPTIVE_ONLY")


class RoundingIntervalTest(unittest.TestCase):
    def test_crosses_line(self):
        self.assertFalse(A.crosses_line(0.05, 0.05, 0.05))             # exact source
        self.assertFalse(A.crosses_line(0.05, 0.01, 0.15))
        self.assertTrue(A.crosses_line(0.15, 0.10, 0.25))              # covers the 0.2 fold line
        self.assertTrue(A.crosses_line(0.4, 0.3, 0.6))                 # covers the 0.5 keep line
        self.assertTrue(A.crosses_line(0.4, None, None))               # no bound available
        self.assertIsNone(A.crosses_line(None, None, None))

    def test_nano_burst_without_the_metric_sum_has_a_useless_interval(self):
        """Probe nv1 4k x 16: with the printed-speed restoration the X mean is -55 ms with an interval of tens of ms, so the exact metric-sum source is what the judging cell needs."""
        d = Path(ENG) / "tests" / "fixtures" / "xfer_load_probe" / "nv1"
        lb = A.load_boot(d, {"model": "nano", "path": "nvlink", "boot_id": "nv1"})
        rep = A.s_section({"nv1": lb})[("nano", "nvlink", 4096, 16)]["nv1"][0]
        rep["agg_count"] = None
        r = A.rep_x(rep)
        self.assertGreater(r["x_hi_s"] - r["x_lo_s"], 0.015)


class RoundingBlocksLabelTest(unittest.TestCase):
    """v4 (user decision 2026-11-22): a log_rounded numerator whose rounding interval covers 0.2 / 0.5 gives UNRESOLVED, not a point label."""
    P1 = 1.0

    @staticmethod
    def lr_rep(x_pt, x_lo, x_hi, n=4):
        return {"rep": 0, "n": n, "agg_mean_ms": None, "log_mean_ms": None, "agg_count": None,
                "reqs": [mk_req(i, x_pt + 0.1, 1.0, 0.1, x_lo=x_lo, x_hi=x_hi) for i in range(n)]}

    def summ(self, x_pt, x_lo, x_hi):
        return A.s_cell_summary({"b0": [self.lr_rep(x_pt, x_lo, x_hi)]}, {}, {"b0": self.P1})

    def test_crossing_interval_flag_is_descriptive_and_never_makes_a_label(self):
        cross = self.summ(0.05, 0.0, 0.25)                    # point 0.05 (FOLD) but interval covers 0.2
        self.assertTrue(cross["any_log_rounded_rep"])
        self.assertTrue(cross["rounding_blocks_label"])
        ok = self.summ(0.05, 0.03, 0.08)                      # interval inside the fold zone
        self.assertFalse(ok["rounding_blocks_label"])
        r = lambda c: c["ratio_mean_over_boots"]  # noqa: E731
        blk = lambda c: ["nano"] if c["rounding_blocks_label"] else []  # noqa: E731
        for c in (cross, ok):                                   # v8: neither the flag nor its absence yields a label
            self.assertEqual(A.s_label({"nano": r(c), "a31": 0.05}, blk(c)), "DESCRIPTIVE_ONLY")
        keep_line = self.summ(0.45, 0.4, 0.6)                 # covers the 0.5 keep line
        self.assertTrue(keep_line["rounding_blocks_label"])

    def test_missing_bound_blocks_and_exact_source_never_blocks(self):
        rep = {"rep": 0, "n": 2, "agg_mean_ms": 150.0, "log_mean_ms": None, "agg_count": 2,
               "reqs": [mk_req(i, 0.2, 1.0, 0.1, x_lo=-5, x_hi=5) for i in range(2)]}           # metric_sum source: interval irrelevant
        ex = A.s_cell_summary({"b0": [rep]}, {}, {"b0": 1.0})
        self.assertFalse(ex["any_log_rounded_rep"])
        self.assertFalse(ex["rounding_blocks_label"])
        un = {"rep": 0, "n": 2, "agg_mean_ms": None, "log_mean_ms": None, "agg_count": None,
              "reqs": [dict(mk_req(i, 0.2, 1.0, 0.1), cf=dict(mk_req(i, 0.2, 1.0, 0.1)["cf"], x_lo_s=None, x_hi_s=None)) for i in range(2)]}
        self.assertTrue(A.s_cell_summary({"b0": [un]}, {}, {"b0": 1.0})["rounding_blocks_label"])   # no printed-speed bound -> cannot exclude the line

    def test_missing_cell_and_blocked_model_give_no_label(self):
        self.assertEqual(A.s_label({"nano": 0.1}, ["nano"]), "DESCRIPTIVE_ONLY")

    def test_analyze_gives_the_fixed_S_label_whatever_the_rounding_flag(self):
        base = {"ratio_mean_over_boots": 0.05, "ratio_lo_mean_over_boots": 0.05, "ratio_hi_mean_over_boots": 0.05, "x_mean_over_boots_s": 0.01,
                "rounding_blocks_label": False, "any_log_rounded_rep": False}
        for blocked_model, expect in (("nano", "DESCRIPTIVE_ONLY"), (None, "DESCRIPTIVE_ONLY")):
            S = {}
            for pth in L.PATHS:
                for m in L.MODELS:
                    S[f"{m}|{pth}|L{L.S_CRIT_CELL[0]}|n{L.S_CRIT_CELL[1]}"] = dict(base, rounding_blocks_label=(m == blocked_model))
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / "plan.json").write_text(json.dumps({"plan": {"boots": []}}))
                with mock.patch.object(A, "s_summaries", return_value=S):
                    res = A.analyze(Path(td))
            for pth in L.PATHS:
                self.assertEqual(res["labels"][f"S|{pth}"], expect)
                self.assertIs(res["S_descriptive"][pth]["nano"]["rounding_interval_crosses_line"], False)


class ReadTogetherTest(unittest.TestCase):
    def test_companion_values_are_reported_without_a_sending_side_label(self):
        cells = {"nano": {"ratio_mean_over_boots": 0.89, "x_mean_over_boots_s": 0.40}, "a31": {"ratio_mean_over_boots": 9.4, "x_mean_over_boots_s": 2.9}}
        rt = A.s_read_together(cells)
        self.assertAlmostEqual(rt["ratio_a31_over_nano"], 9.4 / 0.89)
        self.assertAlmostEqual(rt["x_mean_ms"]["nano"], 400.0)
        self.assertAlmostEqual(rt["x_mean_ms"]["a31"], 2900.0)
        self.assertIsNone(A.s_read_together({"a31": cells["a31"]})["ratio_a31_over_nano"])
        self.assertEqual(A.s_label({"nano": 0.89, "a31": 9.4}), "DESCRIPTIVE_ONLY")

    def test_summary_carries_the_absolute_numerator(self):
        rep = SCellSummaryTest.rep(0.4, 1.8, 0.3)
        s = A.s_cell_summary({"b0": [rep]}, {}, {"b0": 0.5})
        self.assertAlmostEqual(s["x_mean_over_boots_s"], 0.1)


class ConfirmDefinitionTest(unittest.TestCase):
    def test_decode_line_seen_time(self):
        d = A.parse_decode_stats(dec_line(5, 2000.000, 8.5, 190.25) + "\n" + dec_line(6, 2001.0, 2.0, -0.5, breakdown=False) + "\nnoise\n")
        self.assertEqual(sorted(d), [5, 6])
        self.assertAlmostEqual(d[5]["seen_s"], 2000.0 + 0.0085 + 0.19025, places=6)       # start + prealloc + transfer (decode.py:1030)
        self.assertAlmostEqual(d[6]["transfer_s"], -0.0005, places=6)

    def test_confirm_row_identity_and_interval(self):
        rt = A.parse_req_time_stats(stats_line(7, 1000.0, 2.0, 1.0, 3000.0, 0.03, 64.0))[7]       # 64 MB at a printed 0.03 GB/s -> restored latency 2.0833 s
        # printed speed 0.03 (true latency L_true in [64/1024/0.035, 64/1024/0.025] = [1.786, 2.5])
        dt = A.parse_decode_stats(dec_line(7, 1000.001, 2.0, 999.0))[7]
        c = A.confirm_row(rt, dt)
        self.assertAlmostEqual(c["x_point_s"], c["lat_s"] - c["p_s"], places=9)               # X = engine latency - P
        self.assertAlmostEqual(c["p_s"], rt["poll_s"] - dt["seen_s"], places=9)
        self.assertAlmostEqual(c["entry_s"], rt["poll_s"] - rt["latency_s"], places=9)
        self.assertLessEqual(c["x_lo_s"], c["x_point_s"])
        self.assertGreaterEqual(c["x_hi_s"], c["x_point_s"])
        self.assertLessEqual(c["x_hi_s"], dt["seen_s"] - rt["forward_entry_s"] + 1e-9)       # entry cannot precede the forward entry
        self.assertIsNone(A.confirm_row(rt, None))
        self.assertIsNone(A.confirm_row(A.parse_req_time_stats(stats_line(8, 1.0, 1.0, 1.0, 1.0, 0.0, 10.0))[8], dt))

    def test_rounding_interval_contains_the_true_value(self):
        for true_lat in (0.3, 0.9, 1.7, 2.2):                                                   # build the line from a true latency, print the speed with 2 decimals
            mb = 64.0
            speed = round(mb / 1024.0 / true_lat, 2)
            if speed <= A.SPEED_HALF_ULP:
                continue
            rt = A.parse_req_time_stats(stats_line(9, 1000.0, 2.0, 1.0, 3000.0, speed, mb))[9]
            self.assertLessEqual(rt["lat_lo_s"], true_lat + 1e-9)
            self.assertGreaterEqual(rt["lat_hi_s"], true_lat - 1e-9)

    def test_batch_sizes_group_by_forward_entry(self):
        def r(t):
            return {"forward_entry_s": t}
        rts = [r(10.0), r(10.5), r(10.5), r(10.5), r(10.5), r(11.0), r(11.0)]
        self.assertEqual(A.batch_sizes(rts), [1, 4, 2])
        self.assertEqual(A.batch_sizes([]), [])

    def test_boot_log_facts(self):
        f = A.boot_log_facts("x max_prefill_tokens=16384, max_running_requests=136\n[t] Prefill batch, #new-seq: 4, #new-token: 16384, #cached-token: 0\n"
                             "[t] Prefill batch, #new-seq: 4, #new-token: 16384, #cached-token: 0\n")
        self.assertEqual(f["max_prefill_tokens"], 16384)
        self.assertEqual(f["prefill_batch_lines"], {"seq4_tok16384": 2})


class ProbeFixtureTest(unittest.TestCase):
    """The new analysis reads REAL log lines: excerpts of the 2026-11-22 probe (tests/fixtures/xfer_load_probe, reference data): the 4k x 16 burst and the 4k n=1 reps."""

    def summaries(self, name, model, path):
        d = Path(ENG) / "tests" / "fixtures" / "xfer_load_probe" / name
        lb = A.load_boot(d, {"model": model, "path": path, "boot_id": name})
        return lb, A.s_summaries({name: lb})

    def test_nano_nvlink_burst(self):
        lb, s = self.summaries("nv1", "nano", "nvlink")
        self.assertEqual(lb["facts"]["max_prefill_tokens"], 16384)
        c = s["nano|nvlink|L4096|n16"]["boots"]["nv1"]
        self.assertEqual(c["n_joined"], 16)
        self.assertEqual(c["batch_sizes_by_rep"], [[1, 1, 4, 4, 4, 2]])
        self.assertEqual(c["x_rep_sources"], {"metric_sum": 1})
        self.assertAlmostEqual(c["x_boot_mean_s"], 0.0073, delta=0.0006)                    # decode saw Success ~7 ms after the queue entry (mean over 16)
        self.assertAlmostEqual(c["p1_s"], 0.449, delta=0.01)
        self.assertLess(c["ratio"], 0.03)
        e = c["engine_metric_as_is"]
        self.assertGreater(e["latency_s"]["median"], 0.2)                                    # the engine metric says 0.2 s (poll lateness), X says ~7 ms
        self.assertGreater(c["confirm_delay_s"]["max"], 1.0)
        # independent check of the two sources: the exact burst mean (metric sum) lies inside the rounding interval of the per-request log restoration
        ev = [json.loads(x) for x in (Path(ENG) / "tests" / "fixtures" / "xfer_load_probe" / "nv1" / "events.jsonl").read_text().splitlines()]
        rep = A.s_section({"nv1": {"meta": {"model": "nano", "path": "nvlink"}, "events": ev, "rts": lb["rts"], "dts": lb["dts"]}})[("nano", "nvlink", 4096, 16)]["nv1"][0]
        exact = A.rep_x(rep)
        self.assertEqual(exact["source"], "metric_sum")
        rep["agg_count"] = None                                                              # force the log fallback
        rough = A.rep_x(rep)
        self.assertEqual(rough["source"], "log_rounded")
        self.assertLessEqual(rough["x_lo_s"] - 1e-6, exact["x_mean_s"])
        self.assertGreaterEqual(rough["x_hi_s"] + 1e-6, exact["x_mean_s"])

    def test_a31_tcp_burst(self):
        lb, s = self.summaries("a31tcp_rev1", "a31", "tcp")
        c = s["a31|tcp|L4096|n16"]["boots"]["a31tcp_rev1"]
        self.assertEqual(c["n_joined"], 16)
        self.assertEqual(c["x_rep_sources"], {"metric_sum": 1})
        self.assertAlmostEqual(c["ratio"], 11.1, delta=0.3)
        self.assertEqual(c["batch_sizes_by_rep"], [[1, 4, 4, 4, 3]])
        self.assertEqual(c["confirm_delay_negative"], 0)

    def test_a31_nvlink_burst_probe2(self):
        """Probe 2 (a31 dummy, NVLink; reference data): the 4k x 16 burst has a metric_sum source, X-bar ~16 ms, ratio ~0.07 (one decode step of bias cannot lift it to 0.2); the engine
        metric as it stands reads 0.34 (poll lateness).  n=1: X-bar ~ transfer (~9 ms), confirmation delay ~0."""
        lb, s = self.summaries("a31nv1", "a31", "nvlink")
        c = s["a31|nvlink|L4096|n16"]["boots"]["a31nv1"]
        self.assertEqual(c["n_joined"], 16)
        self.assertEqual(c["x_rep_sources"], {"metric_sum": 1})
        self.assertEqual(c["batch_sizes_by_rep"], [[1, 4, 4, 4, 3]])
        self.assertAlmostEqual(c["ratio"], 0.075, delta=0.01)
        self.assertAlmostEqual(c["x_boot_mean_s"], 0.0166, delta=0.002)
        self.assertGreater(c["engine_metric_as_is"]["ratio_mean"], 0.3)
        self.assertFalse(s["a31|nvlink|L4096|n16"]["rounding_blocks_label"])
        one = s["a31|nvlink|L4096|n1"]["boots"]["a31nv1"]
        self.assertEqual(one["x_rep_sources"], {"metric_sum": 3})
        self.assertLess(abs(one["confirm_delay_s"]["median"]), 0.002)
        bias_band = 0.0115 / one["p1_s"]                                                     # one decode step (11.5 ms at 16) over P1
        self.assertLess(c["ratio"], L.S_FOLD_BELOW - bias_band)                              # the label side does not depend on the step bias

    def test_values_from_the_fixture_boots_carry_no_label(self):
        _, sn = self.summaries("nv1", "nano", "nvlink")
        _, sa = self.summaries("a31tcp_rev1", "a31", "tcp")
        self.assertLess(sn["nano|nvlink|L4096|n16"]["ratio_mean_over_boots"], 0.2)
        self.assertGreater(sa["a31|tcp|L4096|n16"]["ratio_mean_over_boots"], 0.5)
        self.assertEqual(A.s_label({"nano": sn["nano|nvlink|L4096|n16"]["ratio_mean_over_boots"], "a31": sa["a31|tcp|L4096|n16"]["ratio_mean_over_boots"]}), "DESCRIPTIVE_ONLY")


def r_rec(loss_ms, transfer_ms, plc, join=None, join_ms=None):
    return {"transfer": 0.0, "join": join, "join_extra_ms": join_ms, "transfer_loss_ms": loss_ms, "transfer_ms_window": transfer_ms, "placebo_loss_ms": list(plc),
            "placebo_transfer": [0.0] * len(plc), "placebo_join": [], "xfer_ms": transfer_ms, "window_source": "server_log", "arrival_token_loss_ms": None, "arrival_max_gap_ms": None}


class UnresolvedRuleTest(unittest.TestCase):
    """rev1 draft v3 sec 'unconfirmed cells': a31 NVLink and a31 b=16 were not probed.  Whatever the cell turns out to be, too few sham windows or a sham-based minimum
    detectable fraction above R_RESOLVE_MAX_FRAC makes the label UNRESOLVED, never a fold; and a missing cell is NOT_ADJUDICATED."""

    @staticmethod
    def a31_cell(n_plc_per_event, plc_scale, k=10, transfer_ms=42.0):
        recs = [r_rec(0.3, transfer_ms, [plc_scale * (-1) ** j * (1 + 0.1 * j) for j in range(n_plc_per_event)]) for _ in range(k)]
        return A.r_cell_summary({"b0": recs}, {})

    def test_sham_count_below_five_is_unresolved(self):
        nano = self.a31_cell(2, 0.05)                              # 20 sham windows: resolved
        few = self.a31_cell(1, 0.05, k=4)                          # 4 sham windows in total: no sd -> no MDE
        self.assertIsNone(few["placebo_loss_ms_sd"])
        self.assertTrue(A.r_label({"nano": nano, "a31": few}).startswith("UNRESOLVED"))
        enough = self.a31_cell(1, 0.05, k=5)                       # exactly 5: sd exists
        self.assertIsNotNone(enough["placebo_loss_ms_sd"])
        self.assertEqual(A.r_label({"nano": nano, "a31": enough}), "FOLD")

    def test_sham_sd_too_large_for_the_transfer_length_is_unresolved(self):
        # a31 NVLink: 42 ms transfer; a sham sd of about 5 ms gives MDE(n=10) = t95 * sd / sqrt(10) = 3 ms = 7% (resolved); about 14 ms gives 19% -> unresolved
        ok = self.a31_cell(2, 5.0)
        bad = self.a31_cell(2, 14.0)
        nano = self.a31_cell(2, 0.05)
        self.assertLessEqual(ok["mde_loss_fraction"], L.R_RESOLVE_MAX_FRAC)
        self.assertGreater(bad["mde_loss_fraction"], L.R_RESOLVE_MAX_FRAC)
        self.assertTrue(A.r_label({"nano": nano, "a31": bad}).startswith("UNRESOLVED"))
        self.assertNotEqual(A.r_label({"nano": nano, "a31": ok}), "UNRESOLVED")

    def test_missing_a31_cell_in_the_analysis_is_not_adjudicated(self):
        with tempfile.TemporaryDirectory() as t:
            make_raw(Path(t))                                      # synthetic raw directory holds only the Nano NVLink boot
            r = A.analyze(Path(t))
            self.assertEqual(r["labels"]["R|nvlink"], "NOT_ADJUDICATED_missing_cell")
            self.assertEqual(r["labels"]["S|nvlink"], "DESCRIPTIVE_ONLY")                # v8: a missing S cell shows as null values, not a label


class JoinCheckTest(unittest.TestCase):
    def recs(self, extra_ms, rel, k=6, boots=("b0",)):
        return {b: [r_rec(0.0, 10.0, [], join=rel + 0.001 * i, join_ms=extra_ms + 0.01 * i) for i in range(k)] for b in boots}

    def test_prediction_matches_the_registered_numbers(self):
        self.assertAlmostEqual(L.join_extra_ms_pred("nano", 32768), 0.404, places=3)
        self.assertAlmostEqual(L.join_extra_ms_pred("a31", 32768), 2.041, places=3)
        self.assertAlmostEqual(L.join_extra_ms_pred("nano", 32768) - L.join_extra_ms_pred("nano", 4096), 16384 * 28672 / L.HBM_BYTES_PER_S * 1e3, places=9)   # 2s cancels

    def test_difference_residual_and_pairing(self):
        d = A.join_diff_check("nano", 8, self.recs(1.0, 0.06), self.recs(0.7, 0.04))
        self.assertAlmostEqual(d["measured_diff_ms"]["point"], 0.3, places=6)
        self.assertAlmostEqual(d["measured_diff_rel"]["point"], 0.02, places=6)
        self.assertAlmostEqual(d["predicted"]["diff_ms"], 0.2304, places=3)
        self.assertAlmostEqual(d["residual_ms"], 0.3 - d["predicted"]["diff_ms"], places=9)
        # a boot with only the 32k arm does not enter the difference (same boot, same b)
        big = self.recs(1.0, 0.06, boots=("b0", "b1"))
        d2 = A.join_diff_check("nano", 8, big, self.recs(0.7, 0.04))
        self.assertEqual(d2["measured_diff_ms"]["n_boots"], 1)

    def test_analyze_emits_join_check_only_with_both_lengths(self):
        with tempfile.TemporaryDirectory() as t:
            make_raw(Path(t))                                      # only 32k events at b=8
            self.assertEqual(A.analyze(Path(t))["JOIN_CHECK"], {})


# ------------------------------------------------------------------ synthetic raw directory ----------------------------------------------
T0 = 1000.0


def bg_chunks(stalls, step=0.010, n=4000, drift=0.0, level=0.0, level_period=2.5):
    """Cumulative-token chunks; every stall (t_start, extra_s) shifts all later tokens by extra_s (the stall is inside the window).
    drift: relative step growth per 1000 tokens (the decode step grows with the context; probe 2026-11-22)."""
    out = []
    base_t = T0
    for i in range(1, n + 1):
        lv = level * (1 if int((base_t - T0) // level_period) % 2 else -1)            # alternating step level (not a linear drift: the fit a + c*N cannot absorb it)
        base_t += step * (1.0 + drift * i / 1000.0) * (1.0 + lv)
        t = base_t
        for (s0, e0) in sorted(stalls):                                               # stall times are on the shifted (real) timeline: earlier stalls have already moved the tokens
            if t >= s0:
                t += e0
        out.append([int(t * 1e9), i])
    return out


def tok_fields(ids, default_ids, legacy_sha):
    """Record fields of one long request: legacy (only `out_sha`) when a sha is forced, else the new runner's out_ids / out_sha16 / out_sha."""
    if legacy_sha is not None:
        return {"out_sha": legacy_sha}
    ids = list(default_ids if ids is None else ids)
    return {"out_ids": ids, "out_sha16": L.XS.ids_sha(ids[:L.PREFIX_N]), "out_sha": L.XS.ids_sha(ids)}


def make_raw(root: Path, stall_s=0.03, add_warm=False, add_shape_warm=False, arrival_s=0.0, drift=0.0, path="nvlink", block=0, sha_s="s_ok", sha_r="r_ok",
             sha_r_by_k=None, sha_s_by_rep=None, bad_idx=None, bad_stall=0.0, bad_kind="error", level=0.0, n_events=6, level_period=2.5,
             xfer_s=0.1, stall_offset=0.0, ids_r_by_k=None, ids_s_by_rep=None, legacy=False):
    """ids_*_by_* : {k|rep: id list} overrides of the recorded output ids (new runner format: out_ids + out_sha16 + out_sha); sha_* (legacy format: out_sha only) are used when given.
    bad_idx: event index that is an error / background-death event (bad_kind "error" | "bgdead" | "bgdead_before") carrying `bad_stall` extra seconds inside its window; an
    errored event has no decode end stamp (a failed stream)."""
    plan = L.make_plan()
    (root).mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps({"plan_sha": L.sha(plan), "plan": plan}))
    b = next(x for x in plan["boots"] if x["model"] == "nano" and x["path"] == path and x["block"] == block)
    bd = root / "boots" / f"{b['boot_id']}.attempt0"
    (bd / "bg").mkdir(parents=True)
    (bd / "result.json").write_text(json.dumps({"status": "OK"}))
    events, log = [], []
    # one epoch of b=8, six events spaced 5 s apart; window of each = 0.1 s starting 1.0 s after the send; 0.03 s extra delay inside it
    t_sends = [T0 + 3.0 + 5.0 * i for i in range(n_events)]
    stalls = [(ts + 1.0 + stall_offset + 0.0005, (bad_stall if i == bad_idx else stall_s)) for i, ts in enumerate(t_sends)] + ([(ts + 0.02, arrival_s) for ts in t_sends] if arrival_s else [])
    events.append({"kind": "BG_EPOCH_START", "b": 8, "epoch": 1, "settled": True, "t_ns": int((T0 + 0.5) * 1e9), "t_ramp_start_ns": int(T0 * 1e9)})
    for i, ts in enumerate(t_sends):
        room = 9000 + i
        t_q, t_c = ts + 1.0, ts + 1.0 + xfer_s
        lat = xfer_s
        start = ts + 0.001
        f_ms = (t_c - start - 0.003) * 1e3
        log.append(stats_line(room, start, 2.0, 1.0, f_ms, 10.0, 1024.0 * xfer_s / 0.1))
        events.append({"kind": "R_event", "b": 8, "L": 32768, "k": i, "seq": 10 + i, "room": room, "epoch": 1, "kv_xfer_ms": lat * 1e3, "kv_xfer_count": 1.0,
                       "t_send_ns": int(ts * 1e9), "t_pf_resp_ns": int(t_c * 1e9), "t_dec_first_ns": int((t_c + 0.05) * 1e9), "t_dec_end_ns": int((t_c + 1.0) * 1e9),
                       "error": None, "bg_alive_before": True, "bg_alive_after": True, **tok_fields((ids_r_by_k or {}).get(i), list(range(128)), (sha_r_by_k or {}).get(i, sha_r) if (legacy or sha_r_by_k or sha_r != "r_ok") else None)})
        if i == bad_idx:
            e = events[-1]
            if bad_kind == "error":
                e["error"] = "boom"
                e["t_dec_end_ns"] = None
            elif bad_kind == "bgdead":
                e["bg_alive_after"] = False
            elif bad_kind == "bgdead_before":
                e["bg_alive_before"] = False
    if add_warm:
        events.append({"kind": "WARM", "phase": "len_warm", "L": 32768, "error": None, "kv_xfer_ms": 5000.0, "kv_xfer_count": 1.0})
    if add_shape_warm:
        events.append({"kind": "S_rep", "phase": "shape_warm", "L": 4096, "n": 4, "rep": 0, "kv_xfer_ms": 99999.0, "kv_xfer_count": 4.0, "requests": [], "xfer_buckets": {}})
    dlog = []
    for i in range(2):                                                      # S: n=1 L=4096, two reps, engine latency 0.1 s, prefill (entry - forward entry) 0.4 s;
        room = 7000 + i                                                     # decode saw Success 0.02 s after the queue entry -> X = 0.02 s, confirmation delay P = 0.08 s
        log.append(stats_line(room, T0 + 100 + i, 2.0, 1.0, 500.0, 10.0, 1024.0))
        entry = T0 + 100 + i + 0.003 + 0.5 - 0.1
        dstart = T0 + 100 + i + 0.001
        dlog.append(dec_line(room, dstart, 2.0, ((entry + 0.02) - dstart - 0.002) * 1e3))
        events.append({"kind": "S_rep", "phase": "meas", "L": 4096, "n": 1, "rep": i, "kv_xfer_ms": 100.0, "kv_xfer_count": 1.0, "xfer_buckets": {},
                       "requests": [{"i": 0, "room": room, "prefill_resp_s": 0.5, **tok_fields((ids_s_by_rep or {}).get(i), list(range(16)), (sha_s_by_rep or {}).get(i, sha_s) if (legacy or sha_s_by_rep or sha_s != "s_ok") else None)}]})
    (bd / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (bd / "prefill.log").write_text("\n".join(log) + "\n")
    (bd / "decode.log").write_text("\n".join(dlog) + "\n")
    with gzip.open(bd / "bg" / "bg_b8_e1.jsonl.gz", "wt") as fh:
        for i in range(8):
            fh.write(json.dumps({"i": i, "epoch": 1, "room": i, "rec": {}, "chunks": bg_chunks(stalls, drift=drift, level=level, level_period=level_period)}) + "\n")
    return b["boot_id"]


class EndToEndTest(unittest.TestCase):
    def run_an(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            bid = make_raw(Path(t), **kw)
            return bid, A.analyze(Path(t))

    def test_stall_inside_the_window_is_detected_and_placebo_is_quiet(self):
        bid, r = self.run_an()
        c = r["R"]["nano|nvlink|b8|L32768"]
        tr = c["transfer_window_rel_increase"]
        self.assertGreater(tr["point"], 0.15)                                     # 0.1 s window holding a 0.03 s extra delay (interpolated token curve)
        self.assertEqual(tr["n_events"], 6)
        self.assertEqual(c["window_sources"], ["server_log"])
        self.assertGreater(c["placebo_n"], 5)
        self.assertLess(c["placebo_sd"], 0.05)
        self.assertLess(abs(c["join_window_rel_increase"]["point"]), 0.05)
        self.assertLess(c["mde_transfer"], 0.05)

    def test_no_stall_gives_zero(self):
        _, r = self.run_an(stall_s=0.0)
        self.assertLess(abs(r["R"]["nano|nvlink|b8|L32768"]["transfer_window_rel_increase"]["point"]), 0.02)

    def test_arrival_delay_is_reported_but_does_not_enter_the_transfer_value(self):
        """rev1: the decode-side arrival stall of a long request (probe: 32k ~ 50-77 ms at t_send) is a separate descriptive number; the transfer window is later."""
        _, r0 = self.run_an(stall_s=0.0)
        _, r1 = self.run_an(stall_s=0.0, arrival_s=0.06)
        c0, c1 = r0["R"]["nano|nvlink|b8|L32768"], r1["R"]["nano|nvlink|b8|L32768"]
        self.assertLess(abs(c0["arrival_token_loss_ms_median"]), 3.0)
        self.assertAlmostEqual(c1["arrival_token_loss_ms_median"], 60.0, delta=4.0)
        self.assertAlmostEqual(c1["arrival_max_gap_ms_median"], 70.0, delta=6.0)          # 10 ms step + the 60 ms shift
        self.assertLess(c0["arrival_max_gap_ms_median"], 15.0)
        self.assertEqual(c1["arrival_n"], 6)
        self.assertAlmostEqual(c1["transfer_window_rel_increase"]["point"], c0["transfer_window_rel_increase"]["point"], delta=0.02)
        self.assertAlmostEqual(c1["join_window_rel_increase"]["point"], c0["join_window_rel_increase"]["point"], delta=0.02)

    def test_drift_corrected_baseline_removes_the_step_growth_with_context(self):
        """rev1 (D2): a31 steps grew 7% per 12 s in the probe.  With a constant epoch baseline, late events read as a positive 'effect'; the fit step = a + c*N removes it."""
        _, r0 = self.run_an(stall_s=0.0, drift=0.08)               # 8% step growth per 1000 tokens, no stall anywhere
        c = r0["R"]["nano|nvlink|b8|L32768"]
        self.assertLess(abs(c["transfer_window_rel_increase"]["point"]), 0.01)
        self.assertLess(abs(c["join_window_rel_increase"]["point"]), 0.01)
        self.assertLess(c["placebo_sd"], 0.01)
        with mock.patch.object(A, "quiet_fit", lambda curves, quiet, **kw: A.epoch_quiet_base(curves, quiet)):     # mutation: constant baseline
            _, r1 = self.run_an(stall_s=0.0, drift=0.08)
        c1 = r1["R"]["nano|nvlink|b8|L32768"]
        self.assertGreater(max(abs(c1["transfer_window_rel_increase"]["point"]), c1["placebo_sd"]), 0.03)       # the old estimator is biased / noisy by drift

    def test_loss_in_ms_and_as_fraction_of_the_transfer(self):
        """rev1: the 0.1 s window holds a 0.03 s extra delay -> 10-30 ms lost of a 100 ms transfer, placebo loss ~0; no stall -> ~0."""
        _, r = self.run_an()
        c = r["R"]["nano|nvlink|b8|L32768"]
        self.assertGreater(c["transfer_loss_ms"]["point"], 10.0)                     # <= 30 ms: the interpolated token curve spreads the first part of the stall over the ramp before the window
        self.assertLess(c["transfer_loss_ms"]["point"], 31.0)
        self.assertAlmostEqual(c["transfer_loss_fraction"]["point"], c["transfer_loss_ms"]["point"] / 100.0, delta=0.01)
        self.assertLess(c["placebo_loss_ms_sd"], 1.0)
        self.assertLess(c["mde_loss_fraction"], 0.05)
        _, r0 = self.run_an(stall_s=0.0)
        self.assertLess(abs(r0["R"]["nano|nvlink|b8|L32768"]["transfer_loss_ms"]["point"]), 1.0)

    def test_s_cell_ratio_from_log(self):
        _, r = self.run_an()
        s = r["S"]["nano|nvlink|L4096|n1"]
        b = next(iter(s["boots"].values()))
        e = b["engine_metric_as_is"]
        self.assertAlmostEqual(e["latency_s"]["median"], 0.1, places=6)
        self.assertAlmostEqual(e["prefill_s"]["median"], 0.4, places=6)
        self.assertAlmostEqual(e["ratio_mean"], 0.25, places=6)                 # engine metric as it stands
        self.assertIsNotNone(e["log_vs_metric_max_rel_diff"])
        self.assertLess(e["log_vs_metric_max_rel_diff"], 1e-6)
        self.assertAlmostEqual(b["x_boot_mean_s"], 0.02, places=6)              # decode saw Success 20 ms after the queue entry
        self.assertAlmostEqual(b["p1_s"], 0.4, places=6)
        self.assertAlmostEqual(b["ratio"], 0.05, places=6)
        self.assertAlmostEqual(b["confirm_delay_s"]["median"], 0.08, places=6)
        self.assertEqual(r["decode_log_lines"][next(iter(r["decode_log_lines"]))], 2)
        self.assertEqual(r["max_prefill_tokens_mismatch"], [next(iter(r["decode_log_lines"]))])   # synthetic log has no max_prefill_tokens line: flagged, not silent

    def test_mutation_warmup_and_shape_warm_records_do_not_enter(self):
        _, base = self.run_an()
        _, mut = self.run_an(add_warm=True, add_shape_warm=True)
        self.assertEqual(json.dumps(base["R"], sort_keys=True), json.dumps(mut["R"], sort_keys=True))
        self.assertEqual(json.dumps(base["S"], sort_keys=True), json.dumps(mut["S"], sort_keys=True))

    def test_invalid_gate_path_skips_nano_boot(self):
        with tempfile.TemporaryDirectory() as t:
            make_raw(Path(t))
            (Path(t) / "gate.json").write_text(json.dumps({"invalid_paths": ["nvlink"]}))
            r = A.analyze(Path(t))
            self.assertEqual(r["R"], {})
            self.assertTrue(any("gate INVALID" in s["reason"] for s in r["skipped_boots"]))
            self.assertEqual(r["labels"]["S|nvlink"], "INVALID_gate")

    def test_server_clock_mismatch_falls_back_to_client_stamps(self):
        with tempfile.TemporaryDirectory() as t:
            bid = make_raw(Path(t))
            p = Path(t) / "boots" / f"{bid}.attempt0" / "prefill.log"
            p.write_text(p.read_text().replace("start=10", "start=90"))         # server clock 80+ s away from the client's
            r = A.analyze(Path(t))
            self.assertIn("client_fallback", r["R"]["nano|nvlink|b8|L32768"]["window_sources"])


def two_boots(root: Path, **kw_by_path):
    """Nano boots of both paths (block 0) in one raw directory; kw_by_path = {"nvlink": {...}, "tcp": {...}} passed to make_raw."""
    ids = {}
    for path in ("nvlink", "tcp"):
        ids[path] = make_raw(root, path=path, **kw_by_path.get(path, {}))
    return ids


def first16_bad():
    """128 ids that differ from the default (0..127) at token 7 (inside the first 16)."""
    ids = list(range(128))
    ids[7] = 999
    return ids


def late_only_bad(at=40):
    """128 ids identical to the default over the first 16 tokens and different from token `at` on."""
    ids = list(range(128))
    ids[at] = 999
    return ids


class TokenCrossCheckTest(unittest.TestCase):
    """audit B1: Nano output hashes of the same prompt must agree across the Nano boots; a disagreeing request leaves the analysis input and a judging-cell mismatch makes the
    label UNRESOLVED.  S = all 16 tokens; R = the whole 128-token output (the runner records no first-16 hash); background requests are not compared."""

    def run_two(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            ids = two_boots(Path(t), **kw)
            return ids, A.analyze(Path(t))

    def test_agreeing_hashes_exclude_nothing(self):
        _, r = self.run_two()
        tk = r["token_check"]
        self.assertEqual(tk["mismatch_groups"], [])
        self.assertEqual(tk["n_excluded_requests"], 0)
        self.assertEqual(tk["checked_groups"], {"S": 2, "R": 6})
        self.assertEqual(r["R"]["nano|nvlink|b8|L32768"]["token_mismatch_events"], 0)
        self.assertIn("first-16", tk["hash_scope"]["R"])
        self.assertEqual(tk["legacy_records_without_ids"], 0)

    def test_S_mismatch_is_counted_per_path_and_the_request_stays_in_the_input(self):
        ids, r = self.run_two(tcp={"ids_s_by_rep": {1: [0, 1, 2, 99] + list(range(4, 16))}})
        tk = r["token_check"]
        self.assertEqual(len(tk["mismatch_groups"]), 1)
        self.assertEqual(tk["mismatch_groups"][0]["key"], [4096, 1, 1, 0])
        self.assertEqual(tk["S_by_path_L_n"], {"nvlink|L4096|n1": 1, "tcp|L4096|n1": 1})
        for path in ("nvlink", "tcp"):
            b = r["S"][f"nano|{path}|L4096|n1"]["boots"][ids[path]]
            self.assertEqual(b["n_joined"], 2)                                    # v8: the mismatching rep is NOT removed (S is descriptive; both reps stay)

    def test_R_mismatch_marks_the_event_and_removes_its_contrast(self):
        _, r = self.run_two(nvlink={"ids_r_by_k": {2: first16_bad()}})
        for path in ("nvlink", "tcp"):
            c = r["R"][f"nano|{path}|b8|L32768"]
            self.assertEqual(c["token_mismatch_events"], 1)
            self.assertEqual(c["transfer_window_rel_increase"]["n_events"], 5)
        self.assertEqual(r["token_check"]["R_by_path_b_L"], {"nvlink|b8|L32768": 1, "tcp|b8|L32768": 1})

    def test_R_late_only_difference_is_not_excluded_and_reports_the_first_differing_index(self):
        """rev1 v7 rule: agreement over the first 16 tokens + a difference at token 40 -> the event stays in the input; the pair report shows the count and the index."""
        ids, r = self.run_two(nvlink={"ids_r_by_k": {2: late_only_bad(40), 4: late_only_bad(100)}})
        tk = r["token_check"]
        self.assertEqual(tk["mismatch_groups"], [])
        self.assertEqual(tk["n_excluded_requests"], 0)
        for path in ("nvlink", "tcp"):
            self.assertEqual(r["R"][f"nano|{path}|b8|L32768"]["token_mismatch_events"], 0)
            self.assertEqual(r["R"][f"nano|{path}|b8|L32768"]["transfer_window_rel_increase"]["n_events"], 6)
        pair = tk["full_output_by_boot_pair_and_cell"][f"{min(ids.values())}|{max(ids.values())}"]["R|b8|L32768"]
        self.assertEqual((pair["compared"], pair["prefix16_mismatch"], pair["late_only_mismatch"]), (6, 0, 2))
        self.assertEqual(pair["first_diff_index"], [40, 100])
        self.assertEqual(tk["late_only_mismatch_pairs_by_cell"]["R|b8|L32768"], 2)
        self.assertEqual(r["labels"]["R|nvlink"].startswith("UNRESOLVED_token_mismatch"), False)

    def test_R_first16_difference_is_excluded_and_reports_its_index(self):
        ids, r = self.run_two(nvlink={"ids_r_by_k": {2: first16_bad()}})
        tk = r["token_check"]
        self.assertEqual(len(tk["mismatch_groups"]), 1)
        self.assertEqual(list(tk["mismatch_groups"][0]["first_diff_index"].values()), [7])
        pair = next(iter(tk["full_output_by_boot_pair_and_cell"].values()))["R|b8|L32768"]
        self.assertEqual((pair["prefix16_mismatch"], pair["late_only_mismatch"], pair["first_diff_index"]), (1, 0, [7]))

    def test_first_diff_index(self):
        self.assertEqual(A.first_diff_index([1, 2, 3], [1, 2, 3]), None)
        self.assertEqual(A.first_diff_index([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(A.first_diff_index([5, 2], [1, 2]), 0)
        self.assertEqual(A.first_diff_index([1, 2], [1, 2, 3]), 2)

    def test_token_15_vs_16_boundary(self):
        """token index 15 is the last blocking one; index 16 is descriptive only."""
        a = list(range(128))
        b15, b16 = list(a), list(a)
        b15[15], b16[16] = 999, 999
        self.assertNotEqual(A.tok_view({"out_ids": a})["p16"], A.tok_view({"out_ids": b15})["p16"])
        self.assertEqual(A.tok_view({"out_ids": a})["p16"], A.tok_view({"out_ids": b16})["p16"])
        self.assertNotEqual(A.tok_view({"out_ids": a})["full"], A.tok_view({"out_ids": b16})["full"])

    def test_legacy_records_use_the_whole_hash_and_are_counted(self):
        _, r = self.run_two(nvlink={"sha_r_by_k": {2: "r_other"}}, tcp={"legacy": True})                # no out_ids: out_sha is the strict (whole-output) comparison, flagged
        self.assertEqual(r["token_check"]["R_by_path_b_L"], {"nvlink|b8|L32768": 1, "tcp|b8|L32768": 1})
        self.assertGreater(r["token_check"]["legacy_records_without_ids"], 0)

    def test_mutation_a_whole_hash_rule_would_exclude_the_late_only_event(self):
        """Reverted rule (p16 := whole-output hash) must fail the late-only test above: with that mutation the late-only event IS excluded."""
        real = A.tok_view

        def whole(rec):
            v = real(rec)
            return dict(v, p16=v["full"]) if v else v
        with mock.patch.object(A, "tok_view", whole):
            _, r = self.run_two(nvlink={"ids_r_by_k": {2: late_only_bad(40)}})
        self.assertEqual(len(r["token_check"]["mismatch_groups"]), 1)             # excluded under the reverted rule, not under the registered one

    def test_mutation_a_prefix_rule_that_ignores_first16_would_not_flag_it(self):
        """Reverted rule (p16 := a constant, i.e. nothing blocks) must fail the first-16 test: the early divergence would go undetected."""
        real = A.tok_view
        with mock.patch.object(A, "tok_view", lambda rec: dict(real(rec), p16="x")):
            _, r = self.run_two(nvlink={"ids_r_by_k": {2: first16_bad()}})
        self.assertEqual(r["token_check"]["mismatch_groups"], [])

    def test_judging_cell_R_label_input_counts_first16_differences_only(self):
        """The judging cell's token_mismatch input (analyze -> r_label) is 1 for a first-16 difference and 0 for a late-only one; the registered cell is moved to the fixture's b=8."""
        def run(ids_by_k):
            got = []
            real = A.r_label

            def spy(cell, tokmm=0):
                got.append(tokmm)
                return real(cell, tokmm)
            with tempfile.TemporaryDirectory() as t:
                two_boots(Path(t), nvlink={"ids_r_by_k": ids_by_k})
                with mock.patch.object(L, "B_LIST", (8,)), mock.patch.object(L, "MODELS", ("nano",)), mock.patch.object(A, "r_label", spy), mock.patch.object(A, "r_label_detail", lambda c: {}), \
                        mock.patch.object(A, "r_cell_summary", lambda *a, **k: {"transfer_loss_fraction": {"point": 0.05, "lo": 0.04, "hi": 0.06}, "mde_loss_fraction": 0.01}):
                    r = A.analyze(Path(t))
            return got, r["labels"]
        got, lab = run({2: first16_bad()})
        self.assertEqual(got, [1, 1])
        self.assertTrue(lab["R|nvlink"].startswith("UNRESOLVED_token_mismatch"), lab)
        got, lab = run({2: late_only_bad()})
        self.assertEqual(got, [0, 0])
        self.assertFalse(lab["R|nvlink"].startswith("UNRESOLVED_token_mismatch"), lab)

    def test_errored_requests_are_not_compared(self):
        with tempfile.TemporaryDirectory() as t:
            ids = two_boots(Path(t))
            p = Path(t) / "boots" / f"{ids['tcp']}.attempt0" / "events.jsonl"
            ev = [json.loads(x) for x in p.read_text().splitlines()]
            for e in ev:
                if e.get("kind") == "R_event" and e["k"] == 0:
                    e["error"] = "x"
                    e["out_sha"] = "r_other"
            p.write_text("\n".join(json.dumps(e) for e in ev) + "\n")
            self.assertEqual(A.analyze(Path(t))["token_check"]["mismatch_groups"], [])

    def test_single_boot_keys_are_reported_as_unchecked(self):
        with tempfile.TemporaryDirectory() as t:
            make_raw(Path(t))
            self.assertEqual(A.analyze(Path(t))["token_check"]["single_boot_keys_unchecked"], {"S": 2, "R": 6})

    def test_R_label_becomes_unresolved_on_a_judging_cell_mismatch_and_S_gives_no_label(self):
        for args in (({"nano": 0.01, "a31": 0.02},), ({"nano": 0.01, "a31": 0.02}, (), ["nano"]), ({"nano": None, "a31": 0.02}, (), ["nano"])):
            self.assertEqual(A.s_label(*args), "DESCRIPTIVE_ONLY")                          # v8: S mismatches never change an S label (there is none)
        cell = {m: {"transfer_loss_fraction": {"point": 0.05, "lo": 0.04, "hi": 0.06}, "mde_loss_fraction": 0.01} for m in L.MODELS}
        self.assertEqual(A.r_label(cell), "FOLD")
        self.assertTrue(A.r_label(cell, 1).startswith("UNRESOLVED_token_mismatch"))

    def test_analyze_S_judging_cell_mismatch_is_reported_and_moves_no_label(self):
        """S judging cell (4096, 16) of a path: one disagreeing Nano request -> counted and reported (S_token_descriptive); the S label stays DESCRIPTIVE_ONLY with or without it."""
        real = A.s_summaries

        def fake(boots, excluded=frozenset()):
            out = real(boots, excluded)
            for pth in L.PATHS:
                for m, v in (("nano", 0.01), ("a31", 0.02)):
                    out[f"{m}|{pth}|L4096|n16"] = {"ratio_mean_over_boots": v, "ratio_lo_mean_over_boots": v, "ratio_hi_mean_over_boots": v, "rounding_blocks_label": False,
                                                    "boots": {}}
            return out
        with tempfile.TemporaryDirectory() as t:
            ids = two_boots(Path(t))
            for path in ("nvlink", "tcp"):                                    # one S_rep of 16 requests in the judging cell, a disagreement on request 5 of the tcp boot
                p = Path(t) / "boots" / f"{ids[path]}.attempt0" / "events.jsonl"
                with p.open("a") as fh:
                    fh.write(json.dumps({"kind": "S_rep", "phase": "meas", "L": 4096, "n": 16, "rep": 0, "kv_xfer_ms": 0.0, "kv_xfer_count": 0.0, "xfer_buckets": {},
                                         "requests": [{"i": i, "room": 5000 + i, **tok_fields(([0, 1, 2, 99] + list(range(4, 16))) if (path == "tcp" and i == 5) else None, list(range(16)), None)} for i in range(16)]}) + "\n")
            with mock.patch.object(A, "s_summaries", fake):
                r = A.analyze(Path(t))
                self.assertEqual(r["labels"]["S|tcp"], "DESCRIPTIVE_ONLY")
                self.assertEqual(r["labels"]["S|nvlink"], "DESCRIPTIVE_ONLY")
                self.assertEqual(r["S_descriptive"]["tcp"]["token_mismatch_requests_judging_cell"], {"nano": 1})
                self.assertEqual(r["token_check"]["S_by_path_L_n"]["tcp|L4096|n16"], 1)
                self.assertEqual(r["token_check"]["n_excluded_requests"], 0)          # S requests are not excluded any more
                d = r["S_token_descriptive"]["nano"]
                g = [x for x in d["groups"] if x["key"] == [4096, 16, 0, 5]]
                self.assertEqual(len(g), 1)
                self.assertEqual(sorted(g[0]["first_diff_index"].values()), [3])
                self.assertIn([3, 99], list(g[0]["first_diff_tokens"].values()) + [v[::-1] for v in g[0]["first_diff_tokens"].values()])
                self.assertEqual(d["mismatch_groups_by_path_L_n"], {"nvlink|L4096|n16": 1, "tcp|L4096|n16": 1})


def add_s_burst(root, ids, bad_by_path=None, L_=4096, n=16, rep=0):
    """Append one measured S burst (n requests, 16 output tokens each) to every boot of `ids`; bad_by_path = {path: {request i: id list}} are the disagreeing outputs."""
    for path, bid in ids.items():
        p = Path(root) / "boots" / f"{bid}.attempt0" / "events.jsonl"
        with p.open("a") as fh:
            fh.write(json.dumps({"kind": "S_rep", "phase": "meas", "L": L_, "n": n, "rep": rep, "kv_xfer_ms": 0.0, "kv_xfer_count": 0.0, "xfer_buckets": {},
                                 "requests": [{"i": i, "room": 5000 + i, **tok_fields(((bad_by_path or {}).get(path) or {}).get(i), list(range(16)), None)} for i in range(n)]}) + "\n")


class SendingSideDescriptiveOnlyTest(unittest.TestCase):
    """rev1 v8 (user decision U8): the sending side (S) reports values and first-16-token differences, never a fold / keep / hold label; the receiving side is untouched."""
    BAD = {"tcp": {5: [0, 1, 2, 99] + list(range(4, 16)), 9: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 77, 15]}}
    WORDS = ("FOLD", "KEEP", "HOLD", "INTERMEDIATE", "UNRESOLVED", "NOT_ADJUDICATED")

    def run_an(self, bad):
        with tempfile.TemporaryDirectory() as t:
            ids = two_boots(Path(t))
            add_s_burst(t, ids, bad)
            return A.analyze(Path(t))

    def test_S_mismatch_leaves_the_R_labels_and_R_detail_unchanged(self):
        base, mism = self.run_an(None), self.run_an(self.BAD)
        self.assertEqual(base["token_check"]["S_by_path_L_n"], {})
        self.assertGreater(len(mism["token_check"]["S_by_path_L_n"]), 0)
        for pth in L.PATHS:
            self.assertEqual(base["labels"][f"R|{pth}"], mism["labels"][f"R|{pth}"])
        self.assertEqual(json.dumps(base["R"], sort_keys=True, default=str), json.dumps(mism["R"], sort_keys=True, default=str))
        self.assertEqual(json.dumps(base["JOIN_CHECK"], sort_keys=True, default=str), json.dumps(mism["JOIN_CHECK"], sort_keys=True, default=str))
        self.assertEqual({k: v for k, v in base.get("label_detail", {}).items()}, {k: v for k, v in mism.get("label_detail", {}).items()})

    def test_S_judging_cell_mismatch_does_not_reach_the_R_label_input(self):
        """Audit MINOR-1: a first-16 difference in the S judging cell must not enter the R label's token_mismatch input (spy sees [0, 0])."""
        got = []
        real = A.r_label

        def spy(cell, tokmm=0):
            got.append(tokmm)
            return real(cell, tokmm)
        with tempfile.TemporaryDirectory() as t:
            ids = two_boots(Path(t))
            add_s_burst(t, ids, self.BAD)
            with mock.patch.object(L, "B_LIST", (8,)), mock.patch.object(L, "MODELS", ("nano",)), mock.patch.object(A, "r_label", spy), mock.patch.object(A, "r_label_detail", lambda c: {}), \
                    mock.patch.object(A, "r_cell_summary", lambda *a, **k: {"transfer_loss_fraction": {"point": 0.05, "lo": 0.04, "hi": 0.06}, "mde_loss_fraction": 0.01}):
                r = A.analyze(Path(t))
        self.assertGreater(len(r["token_check"]["S_by_path_L_n"]), 0)
        self.assertEqual(got, [0, 0])
        for pth in L.PATHS:
            self.assertFalse(r["labels"][f"R|{pth}"].startswith("UNRESOLVED_token_mismatch"), r["labels"])

    def test_S_mismatch_counts_and_first_diff_are_in_the_output(self):
        r = self.run_an(self.BAD)
        d = r["S_token_descriptive"]["nano"]
        self.assertEqual(d["mismatch_groups_by_path_L_n"], {"nvlink|L4096|n16": 2, "tcp|L4096|n16": 2})
        self.assertEqual(sorted(g["key"] for g in d["groups"]), [[4096, 16, 0, 5], [4096, 16, 0, 9]])
        firsts = sorted(v for g in d["groups"] for v in g["first_diff_index"].values())
        self.assertEqual(firsts, [3, 14])
        toks = sorted(tuple(sorted(v)) for g in d["groups"] for v in g["first_diff_tokens"].values())
        self.assertEqual(toks, [(3, 99), (14, 77)])
        (pair, cells), = [(k, v) for k, v in d["pairs"].items()]
        self.assertEqual(cells["S|L4096|n16"]["compared"], 16)
        self.assertEqual(cells["S|L4096|n16"]["prefix16_mismatch"], 2)
        self.assertEqual(sorted(cells["S|L4096|n16"]["first_diff_index"]), [3, 14])
        self.assertEqual(sorted(m["path"] for m in d["boot_meta"].values()), ["nvlink", "tcp"])
        self.assertIn("a31", r["S_token_descriptive"])                     # both models are reported (empty where the model has no boot)

    def test_no_input_gives_a_fold_keep_or_hold_string_for_S(self):
        """Scan: ratios in every zone, rounding flag on/off, with and without first-16 mismatches, a missing cell."""
        base = {"x_mean_over_boots_s": 0.01, "rounding_blocks_label": False, "any_log_rounded_rep": False, "boots": {}}
        real = A.s_summaries
        for rn, ra in ((0.01, 0.02), (0.01, 0.9), (0.3, 0.3), (0.9, 9.4), (None, 0.02)):
            for blocked in (False, True):
                for bad in (None, self.BAD):
                    def fake(boots, excluded=frozenset(), rn=rn, ra=ra, blocked=blocked):
                        out = real(boots, excluded)
                        for pth in L.PATHS:
                            for cell in [L.S_CRIT_CELL] + list(L.S_REF_CELLS):
                                for m, v in (("nano", rn), ("a31", ra)):
                                    out[f"{m}|{pth}|L{cell[0]}|n{cell[1]}"] = dict(base, ratio_mean_over_boots=v, ratio_lo_mean_over_boots=v, ratio_hi_mean_over_boots=v,
                                                                                    rounding_blocks_label=blocked)
                        return out
                    with tempfile.TemporaryDirectory() as t:
                        ids = two_boots(Path(t))
                        add_s_burst(t, ids, bad)
                        with mock.patch.object(A, "s_summaries", fake):
                            res = A.analyze(Path(t))
                    s_labels = {k: v for k, v in res["labels"].items() if k.startswith("S")}
                    self.assertTrue(s_labels)
                    for k, v in s_labels.items():
                        self.assertEqual(v, "DESCRIPTIVE_ONLY", (k, rn, ra, blocked))

    def test_mutation_restoring_the_old_S_rule_is_caught_by_the_scan(self):
        """Mutation: put the rev1 v7 rule back; the string check of the scan must see it (otherwise the scan above would pass vacuously)."""
        def old(ratio_by_model, blocked=(), token_mismatch=()):
            n, a = ratio_by_model.get("nano"), ratio_by_model.get("a31")
            if n is None or a is None:
                return "NOT_ADJUDICATED_missing_cell"
            if token_mismatch:
                return "UNRESOLVED_token_mismatch"
            if n < L.S_FOLD_BELOW and a < L.S_FOLD_BELOW:
                return "FOLD"
            return "KEEP" if a >= L.S_KEEP_FROM and n < L.S_FOLD_BELOW else "INTERMEDIATE_neither_rule"
        with mock.patch.object(A, "s_label", old):
            outs = [A.s_label({"nano": 0.01, "a31": 0.02}), A.s_label({"nano": 0.01, "a31": 0.9}), A.s_label({"nano": 0.9, "a31": 9.4}), A.s_label({"nano": None, "a31": 1.0})]
        self.assertTrue(all(any(w in o for w in self.WORDS) for o in outs))
        self.assertEqual(A.s_label({"nano": 0.01, "a31": 0.02}), "DESCRIPTIVE_ONLY")           # the shipped function

    def test_S_label_source_has_no_verdict_word_branch(self):
        import inspect
        src = inspect.getsource(A.s_label)
        body = src.split('"""')[2]
        self.assertEqual(body.strip(), "return S_LABEL")


class StructuralHoldTest(unittest.TestCase):
    """audit M2: the TCP sending-side label is a structural hold; the label rule is unchanged."""

    def cells(self, one, jud):
        return {"nano|tcp|L4096|n1": {"ratio_mean_over_boots": one}, "nano|tcp|L4096|n16": {"ratio_mean_over_boots": jud}}

    def test_structural_hold_when_the_single_request_floor_is_above_the_fold_line(self):
        h = A.s_structural_hold(self.cells(0.36, 0.89), "tcp", "INTERMEDIATE_neither_rule")
        self.assertTrue(h["structural_hold"])
        self.assertFalse(h["measurement_anomaly"])
        self.assertAlmostEqual(h["nano_n1_ratio_floor"], 0.36)

    def test_nano_below_the_fold_line_on_a_structural_path_reads_as_a_measurement_fault(self):
        h = A.s_structural_hold(self.cells(0.36, 0.15), "tcp", "FOLD")
        self.assertTrue(h["structural_hold"] and h["measurement_anomaly"])

    def test_nvlink_like_floor_is_not_structural(self):
        h = A.s_structural_hold({"nano|nvlink|L4096|n1": {"ratio_mean_over_boots": 0.009}, "nano|nvlink|L4096|n16": {"ratio_mean_over_boots": 0.02}}, "nvlink", "FOLD")
        self.assertFalse(h["structural_hold"] or h["measurement_anomaly"])

    def test_the_label_does_not_read_the_marker(self):
        self.assertEqual(A.s_label({"nano": 0.89, "a31": 9.4}), "DESCRIPTIVE_ONLY")


class EndAtTcVariantTest(unittest.TestCase):
    """audit M1: the padded window is centred on a short transfer and runs past the delivery completion t_c; the variant [t_c - w, t_c] is reported next to it and is not a label input."""

    def run_an(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            make_raw(Path(t), **kw)
            return A.analyze(Path(t))["R"]["nano|nvlink|b8|L32768"]

    def test_stall_after_t_c_counts_in_the_padded_window_not_in_the_pinned_one(self):
        # transfer 10 ms (< 3 steps of 10 ms): padded window 30 ms centred on it = [t_q - 10, t_c + 10]; a 200 ms stall starting 12 ms after t_q lies in the padding only
        c = self.run_an(xfer_s=0.01, stall_s=0.2, stall_offset=0.012)
        self.assertAlmostEqual(c["window_past_tc_ms_median"], 10.0, delta=1.5)
        self.assertGreater(c["transfer_loss_ms"]["point"], 1.0)                         # the label's own statistic sees it ...
        self.assertLess(abs(c["transfer_loss_ms_end_at_tc"]["point"]), 1.0)              # ... the variant ending at t_c does not
        self.assertGreater(c["transfer_loss_fraction"]["point"], c["transfer_loss_fraction_end_at_tc"]["point"] + 0.1)
        self.assertEqual(c["transfer_loss_fraction_end_at_tc"]["n_events"], 6)

    def test_long_transfer_window_is_not_padded_and_the_two_agree(self):
        c = self.run_an()                                                              # 100 ms transfer (> 3 steps): nothing to pin
        self.assertAlmostEqual(c["window_past_tc_ms_median"], 0.0, delta=0.5)
        self.assertAlmostEqual(c["transfer_loss_ms"]["point"], c["transfer_loss_ms_end_at_tc"]["point"], delta=0.5)

    def test_r_label_ignores_the_variant_and_the_per_boot_values(self):
        cell = {m: {"transfer_loss_fraction": {"point": 0.05, "lo": 0.04, "hi": 0.06}, "mde_loss_fraction": 0.01,
                    "transfer_loss_fraction_end_at_tc": {"point": 9.0, "lo": 9.0, "hi": 9.0}, "loss_fraction_by_boot": {"b": {"loss_fraction_mean": 9.0}}} for m in L.MODELS}
        self.assertEqual(A.r_label(cell), "FOLD")
        d = A.r_label_detail(cell)
        self.assertEqual(d["a31"]["loss_fraction_end_at_tc"]["point"], 9.0)
        self.assertIn("loss_fraction_by_boot", d["nano"])

    def test_per_boot_values_are_reported(self):
        c = self.run_an()
        self.assertEqual(len(c["loss_fraction_by_boot"]), 1)
        self.assertEqual(next(iter(c["loss_fraction_by_boot"].values()))["n"], 6)


class FailedEventAndLeaveOneOutTest(unittest.TestCase):
    """audit M5: (i) an errored or background-death event with a huge stall must not move any label input (the filter in r_boot, and the quiet interval that follows a failed
    event is not used); (ii) the leave-one-quiet-out baseline keeps the sham spread honest: switching it off makes the sham sd smaller on a stepped (non-linear) baseline."""

    def R(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            make_raw(Path(t), **kw)
            return A.analyze(Path(t))["R"]["nano|nvlink|b8|L32768"]

    def test_failed_events_with_a_big_stall_do_not_change_the_cell_summary(self):
        for kind in ("error", "bgdead", "bgdead_before"):
            quiet = self.R(bad_idx=3, bad_stall=0.0, bad_kind=kind)
            loud = self.R(bad_idx=3, bad_stall=0.6, bad_kind=kind)
            self.assertEqual(json.dumps(quiet, sort_keys=True), json.dumps(loud, sort_keys=True), kind)
            self.assertLessEqual(loud["transfer_window_rel_increase"]["n_events"], 5)

    def test_the_failed_event_itself_has_no_contrast(self):
        c = self.R(bad_idx=3, bad_stall=0.6, bad_kind="bgdead")
        self.assertEqual(c["transfer_window_rel_increase"]["n_events"], 4)                  # 6 events - the failed one - the one right after it (no clean quiet interval)

    def test_leave_one_quiet_out_is_what_keeps_the_sham_spread(self):
        kw = dict(stall_s=0.0, level=0.02, level_period=12.5, n_events=6)
        real = self.R(**kw)["placebo_sd"]
        with mock.patch.object(A, "event_baseline", lambda curves, quiet, own, base_all: base_all):          # mutation: no leave-out, the all-epoch fit for every event
            off = self.R(**kw)["placebo_sd"]
        self.assertGreater(real, 0.015)
        self.assertGreater(real, 1.3 * off)


if __name__ == "__main__":
    unittest.main()
