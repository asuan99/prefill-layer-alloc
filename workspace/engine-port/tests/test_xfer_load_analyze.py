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
    def test_s_label_three_zones_and_boundaries(self):
        self.assertEqual(A.s_label({"nano": 0.19, "a31": 0.19}), "FOLD")
        self.assertEqual(A.s_label({"nano": 0.1, "a31": 0.5}), "KEEP")
        self.assertTrue(A.s_label({"nano": 0.1, "a31": 0.3}).startswith("INTERMEDIATE"))
        self.assertTrue(A.s_label({"nano": 0.2, "a31": 0.9}).startswith("INTERMEDIATE"))   # nano at the fold line is not < 0.2
        self.assertTrue(A.s_label({"nano": 0.1}).startswith("NOT_ADJUDICATED"))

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


class SCellSummaryTest(unittest.TestCase):
    @staticmethod
    def rep(lat, pf, n=4):
        return {"rep": 0, "n": n, "agg_mean_ms": None, "log_mean_ms": None,
                "reqs": [{"i": i, "room": i, "rt": {"latency_s": lat, "prefill_s": pf}, "client_pf_s": None} for i in range(n)]}

    def test_ratio_is_mean_latency_over_mean_prefill_and_solo_ratio_is_descriptive(self):
        per_boot = {"b0": [self.rep(0.4, 1.8), self.rep(0.2, 1.0)], "b1": [self.rep(0.6, 2.0)]}
        s = A.s_cell_summary(per_boot, {"b0": 0.16, "b1": 0.16}, {"b0": 0.45, "b1": 0.45})
        self.assertAlmostEqual(s["boots"]["b0"]["ratio_mean"], 0.3 / 1.4)                    # ratio of means over all requests of the boot
        self.assertAlmostEqual(s["boots"]["b1"]["ratio_mean"], 0.3)
        self.assertAlmostEqual(s["ratio_mean_over_boots"], (0.3 / 1.4 + 0.3) / 2)
        self.assertAlmostEqual(s["ratio_solo_prefill_mean_over_boots"], (0.3 / 0.45 + 0.6 / 0.45) / 2)
        self.assertEqual(len(s["boots"]["b0"]["rep_ratios"]), 2)
        self.assertEqual(s["rep_ratio_ci"]["n_events"], 3)
        self.assertEqual(s["boots"]["b0"]["n_requests"], 8)

    def test_old_two_argument_call_still_works(self):
        s = A.s_cell_summary({"b0": [self.rep(0.4, 1.8)]}, {})
        self.assertIsNone(s["ratio_solo_prefill_mean_over_boots"])


# ------------------------------------------------------------------ synthetic raw directory ----------------------------------------------
T0 = 1000.0


def bg_chunks(stalls, step=0.010, n=4000, drift=0.0):
    """Cumulative-token chunks; every stall (t_start, extra_s) shifts all later tokens by extra_s (the stall is inside the window).
    drift: relative step growth per 1000 tokens (the decode step grows with the context; probe 2026-11-22)."""
    out = []
    base_t = T0
    for i in range(1, n + 1):
        base_t += step * (1.0 + drift * i / 1000.0)
        t = base_t
        t += sum(e for (s, e) in stalls if t >= s)
        out.append([int(t * 1e9), i])
    return out


def make_raw(root: Path, stall_s=0.03, add_warm=False, add_shape_warm=False, arrival_s=0.0, drift=0.0):
    plan = L.make_plan()
    (root).mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps({"plan_sha": L.sha(plan), "plan": plan}))
    b = next(x for x in plan["boots"] if x["model"] == "nano" and x["path"] == "nvlink" and x["block"] == 0)
    bd = root / "boots" / f"{b['boot_id']}.attempt0"
    (bd / "bg").mkdir(parents=True)
    (bd / "result.json").write_text(json.dumps({"status": "OK"}))
    events, log = [], []
    # one epoch of b=8, six events spaced 5 s apart; window of each = 0.1 s starting 1.0 s after the send; 0.03 s extra delay inside it
    t_sends = [T0 + 3.0 + 5.0 * i for i in range(6)]
    stalls = [(ts + 1.0, stall_s) for ts in t_sends] + ([(ts + 0.02, arrival_s) for ts in t_sends] if arrival_s else [])
    events.append({"kind": "BG_EPOCH_START", "b": 8, "epoch": 1, "settled": True, "t_ns": int((T0 + 0.5) * 1e9), "t_ramp_start_ns": int(T0 * 1e9)})
    for i, ts in enumerate(t_sends):
        room = 9000 + i
        t_q, t_c = ts + 1.0, ts + 1.1
        lat = 0.1
        start = ts + 0.001
        f_ms = (t_c - start - 0.003) * 1e3
        log.append(stats_line(room, start, 2.0, 1.0, f_ms, 10.0, 1024.0))
        events.append({"kind": "R_event", "b": 8, "L": 32768, "k": i, "seq": 10 + i, "room": room, "epoch": 1, "kv_xfer_ms": lat * 1e3, "kv_xfer_count": 1.0,
                       "t_send_ns": int(ts * 1e9), "t_pf_resp_ns": int(t_c * 1e9), "t_dec_first_ns": int((t_c + 0.05) * 1e9), "t_dec_end_ns": int((t_c + 1.0) * 1e9),
                       "error": None, "bg_alive_before": True, "bg_alive_after": True})
    if add_warm:
        events.append({"kind": "WARM", "phase": "len_warm", "L": 32768, "error": None, "kv_xfer_ms": 5000.0, "kv_xfer_count": 1.0})
    if add_shape_warm:
        events.append({"kind": "S_rep", "phase": "shape_warm", "L": 4096, "n": 4, "rep": 0, "kv_xfer_ms": 99999.0, "kv_xfer_count": 4.0, "requests": [], "xfer_buckets": {}})
    for i in range(2):                                                      # S: n=1 L=4096, two reps, latency 0.1 s, prefill 0.4 s
        room = 7000 + i
        log.append(stats_line(room, T0 + 100 + i, 2.0, 1.0, 500.0, 10.0, 1024.0))
        events.append({"kind": "S_rep", "phase": "meas", "L": 4096, "n": 1, "rep": i, "kv_xfer_ms": 100.0, "kv_xfer_count": 1.0, "xfer_buckets": {},
                       "requests": [{"i": 0, "room": room, "prefill_resp_s": 0.5}]})
    (bd / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (bd / "prefill.log").write_text("\n".join(log) + "\n")
    with gzip.open(bd / "bg" / "bg_b8_e1.jsonl.gz", "wt") as fh:
        for i in range(8):
            fh.write(json.dumps({"i": i, "epoch": 1, "room": i, "rec": {}, "chunks": bg_chunks(stalls, drift=drift)}) + "\n")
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
        self.assertAlmostEqual(b["latency_s"]["median"], 0.1, places=6)
        self.assertAlmostEqual(b["prefill_s"]["median"], 0.4, places=6)
        self.assertAlmostEqual(b["ratio_mean"], 0.25, places=6)
        self.assertIsNotNone(b["log_vs_metric_max_rel_diff"])
        self.assertLess(b["log_vs_metric_max_rel_diff"], 1e-6)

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


if __name__ == "__main__":
    unittest.main()
