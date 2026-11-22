"""CPU tests of the xfer-load plan and constants (results/xfer_load/xl_spec.py)."""
import os
import re
import sys
import unittest

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_load"))
import xl_spec as L  # noqa: E402
import xt_spec as XS  # noqa: E402


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.plan = L.make_plan()

    def test_plan_is_clean_and_deterministic(self):
        self.assertEqual(L.plan_problems(self.plan), [])
        self.assertEqual(L.sha(self.plan), L.sha(L.make_plan()))

    def test_boots_blocks_and_section_order(self):
        self.assertEqual(len(self.plan["boots"]), 8)
        self.assertEqual(len(self.plan["gate"]), 3)
        for blk in (0, 1):
            self.assertEqual(sorted((b["model"], b["path"]) for b in self.plan["boots"] if b["block"] == blk),
                             sorted((m, p) for m in L.MODELS for p in L.PATHS))
        order0 = [(b["model"], b["path"]) for b in self.plan["boots"] if b["block"] == 0]
        order1 = [(b["model"], b["path"]) for b in self.plan["boots"] if b["block"] == 1]
        self.assertEqual(order1, list(reversed(order0)))
        self.assertEqual({b["section_first"] for b in self.plan["boots"] if b["block"] == 0}, {"S"})
        self.assertEqual({b["section_first"] for b in self.plan["boots"] if b["block"] == 1}, {"R"})

    def test_program_section_order_matches_flag(self):
        for b in self.plan["boots"]:
            kinds = [s["kind"] for s in b["program"] if s["kind"] in ("S_cell", "R_phase")]
            first = kinds[0][0]
            self.assertEqual(first, b["section_first"])
            self.assertEqual(kinds, sorted(kinds, key=lambda k: k[0] != first))        # sections are contiguous

    def test_cells_and_requests(self):
        for b in self.plan["boots"]:
            rs = [s for s in b["program"] if s["kind"] == "R_phase"]
            ss = [s for s in b["program"] if s["kind"] == "S_cell"]
            self.assertEqual(sorted(s["b"] for s in rs), [0, 8, 16])
            self.assertTrue(all(blk["K"] == L.K_EVENTS for s in rs for blk in s["blocks"]))
            n_s = sum(s["reps"] * s["n"] for s in ss)
            self.assertEqual(n_s, 162 if b["model"] == "nano" else 130)   # rev1 v2: the judging cell 4k x 16 has 5 reps (80 requests), Nano adds 32k x 16 x 2
            self.assertEqual(sum(blk["K"] for s in rs for blk in s["blocks"]), 3 * 2 * L.K_EVENTS)
            self.assertEqual(len(ss), 7 if b["model"] == "nano" else 6)

    def test_extra_cell_only_for_nano(self):
        self.assertIn((32768, 16), L.s_cells("nano"))
        self.assertNotIn((32768, 16), L.s_cells("a31"))

    def test_memory_arithmetic(self):
        self.assertTrue(L.s_memory("a31", 32768, 8)["fits"])
        self.assertFalse(L.s_memory("a31", 32768, 16)["fits"])
        self.assertFalse(L.s_memory("a31", 32768, 11)["fits"])
        self.assertTrue(L.s_memory("nano", 32768, 16)["fits"])
        self.assertTrue(L.s_memory("a31", 4096, 16)["fits"])
        kv = L.s_memory("a31", 32768, 16)["kv_gb"]
        self.assertAlmostEqual(kv, 16 * 32768 * 126976 / 1e9, places=3)                # analytic_terms: 126,976 B/token
        for m in L.MODELS:
            self.assertTrue(L.r_len_ok(m))

    def test_plan_problem_detection(self):
        bad = L.make_plan()
        bad["boots"][0]["program"] = [s for s in bad["boots"][0]["program"] if s["kind"] != "shape_warm"]
        self.assertTrue(any("shape warm" in p for p in L.plan_problems(bad)))
        bad = L.make_plan()
        for s in bad["boots"][0]["program"]:
            if s["kind"] == "S_cell":
                s["reps"] += 1
        self.assertTrue(L.plan_problems(bad))
        bad = L.make_plan()
        a31 = next(b for b in bad["boots"] if b["model"] == "a31")
        a31["program"].append({"kind": "S_cell", "L": 32768, "n": 16, "reps": 2})
        self.assertTrue(L.plan_problems(bad))

    def test_rev1_judging_cells_and_reps(self):
        """User decision 2026-11-22: the sending-side judging cell is 4k x 16 (rev0: 32k x 8); 32k x 8 and Nano 32k x 16 are reference cells; the judging cell gets 5 reps."""
        self.assertEqual(L.S_CRIT_CELL, (4096, 16))
        self.assertEqual(L.S_REF_CELLS, ((32768, 8), (32768, 16)))
        self.assertIn(L.S_CRIT_CELL, L.S_CELLS)
        for c in L.S_REF_CELLS:
            self.assertIn(c, L.s_cells("nano"))
        self.assertEqual(L.s_reps(4096, 16), 5)
        self.assertEqual(L.s_reps(32768, 16), 2)                                   # same n, other length: the table value
        self.assertEqual(L.s_reps(32768, 8), 2)
        plan = L.make_plan()
        for b in plan["boots"]:
            self.assertEqual(next(s["reps"] for s in b["program"] if s["kind"] == "S_cell" and (s["L"], s["n"]) == (4096, 16)), 5)
        bad = L.make_plan()
        for s in bad["boots"][0]["program"]:
            if s["kind"] == "S_cell" and (s["L"], s["n"]) == (4096, 16):
                s["reps"] = 2                                                      # the old value is now a plan problem
        self.assertTrue(L.plan_problems(bad))

    def test_receiving_side_fold_lines_are_loss_fractions(self):
        self.assertEqual((L.R_FOLD_BELOW_FRAC, L.R_KEEP_FROM_FRAC, L.R_RESOLVE_MAX_FRAC), (0.20, 0.50, 0.10))
        self.assertEqual((L.S_FOLD_BELOW, L.S_KEEP_FROM), (0.2, 0.5))

    def test_prompts_are_distinct_across_roles(self):
        ids = {tuple(XS.make_prompt(128, f"bg{e}", i)[:20]) for e in (1, 2) for i in range(16)}
        self.assertEqual(len(ids), 32)
        self.assertNotEqual(XS.make_prompt(4096, "r0", 0), XS.make_prompt(4096, "r8", 0))


class CommandTest(unittest.TestCase):
    def test_server_args_equal_xfer_time_plus_logging_flag(self):
        for role in ("prefill", "decode", "unified"):
            for m in L.MODELS:
                a, b = L.server_argv(role, m, "/v/a31"), XS.server_argv(role, m, "/v/a31")
                self.assertEqual(a[:len(b)], b)
                self.assertEqual(a[len(b):], ["--enable-request-time-stats-logging"])

    def test_decode_keeps_max_running_requests(self):
        a = L.server_argv("decode", "nano")
        self.assertEqual(a[a.index("--max-running-requests") + 1], "64")
        self.assertIn("--disable-radix-cache", a)

    def test_no_secret_or_pdmux_env_in_server_env(self):
        e = L.server_env({"HF_TOKEN": "x", "PDMUX_FOO": "1", "VESSLCTL_ACCESS_TOKEN": "y", "PATH": "/bin"}, "nvlink", "/c")
        self.assertNotIn("HF_TOKEN", e)
        self.assertNotIn("PDMUX_FOO", e)
        self.assertNotIn("VESSLCTL_ACCESS_TOKEN", e)
        self.assertEqual(e["MC_INTRANODE_NVLINK"], "1")
        self.assertNotIn("MC_FORCE_TCP", e)


class TimeModelTest(unittest.TestCase):
    def test_job_script_cap_equals_spec(self):
        txt = open(os.path.join(ENG, "results", "xfer_load", "xl_job.sh")).read()
        cap = int(re.search(r"^cap_min=(\d+)", txt, re.M).group(1))
        self.assertEqual(cap, L.HARD_CAP_MIN)

    def test_budget(self):
        t = L.time_model()
        self.assertLessEqual(t["gpu_hours_expected_2gpu"], 4.0)
        self.assertGreater(t["runner_total_min"], 60)
        self.assertEqual(t["hard_cap_min"], L.hard_cap_min(t["runner_total_min"]))

    def test_reduced_variant_is_cheaper(self):
        base = L.time_model()["runner_total_min"]
        old = L.K_EVENTS, L.S_EXTRA_NANO
        try:
            L.K_EVENTS, L.S_EXTRA_NANO = 4, ()
            self.assertLess(L.time_model()["runner_total_min"], base - 10)
        finally:
            L.K_EVENTS, L.S_EXTRA_NANO = old


class QuietIntervalTest(unittest.TestCase):
    """D1 (rev1): the quiet interval holds SHAM_PER_EVENT sham windows of the longest registered window for every (model, path, L, b)."""

    def test_quiet_holds_the_sham_windows_everywhere(self):
        for m in L.MODELS:
            for pth in L.PATHS:
                for L_ in L.R_LENGTHS:
                    for b in L.B_LIST:
                        if b == 0:
                            self.assertEqual(L.quiet_s(m, pth, L_, 0), L.QUIET_B0_S)
                            continue
                        span = L.quiet_s(m, pth, L_, b) - L.QUIET_LEAD_S - L.QUIET_TAIL_S                  # the analyzer's sham span
                        self.assertGreaterEqual(span, L.SHAM_PER_EVENT * L.XFER_MARGIN * XS.xfer_s(m, pth, L_), (m, pth, L_, b))
                        self.assertGreaterEqual(span, L.SHAM_PER_EVENT * L.join_window_s(m, b, L_), (m, pth, L_, b))
                        self.assertGreaterEqual(span, L.SHAM_PER_EVENT * L.MIN_WINDOW_STEPS * L.step_s(m, b), (m, pth, L_, b))

    def test_the_registered_failure_case_a31_tcp_32k_fits(self):
        """rev0: quiet 3.5 s (about 2.9 s of span) < 3.2 s transfer -> no sham window.  rev1: the span holds two transfer-length windows."""
        w = XS.xfer_s("a31", "tcp", 32768)
        self.assertGreater(w, 3.0)
        self.assertGreaterEqual(L.quiet_s("a31", "tcp", 32768, 16) - L.QUIET_LEAD_S - L.QUIET_TAIL_S, 2 * w)

    def test_the_join_window_also_fits_twice_for_every_cell(self):
        """probe 2026-11-22: with rev0 spacing only 4 of 6 events had a 32k join sham (< 5 values -> no sd)."""
        for m in L.MODELS:
            for b in (8, 16):
                self.assertGreaterEqual(L.quiet_s(m, "nvlink", 32768, b) - L.QUIET_LEAD_S - L.QUIET_TAIL_S, 2 * L.join_window_s(m, b, 32768))

    def test_step_model_reproduces_the_probe_decode_log_medians(self):
        """Reference values (probe 2026-11-22, decode-log medians, not a measurement of the Job): b=8 14.19 ms, 9 -> graph 12 15.08, 16 16.29, 17 -> graph 24 17.73."""
        for b, ms in ((8, 14.19), (9, 15.08), (16, 16.29), (17, 17.73)):
            self.assertAlmostEqual(L.step_s("nano", b) * 1e3, ms, delta=0.7)
        self.assertEqual([L.graph_size(b) for b in (1, 8, 9, 16, 17)], [1, 8, 12, 16, 24])

    def test_v5_a31_step_model_reproduces_probe2_decode_log_medians(self):
        """Reference values (probe 2, a31 / NVLink boot, decode-log medians; not a measurement of the Job): b=8 9.91 ms, 9 -> graph 12 11.20, 16 11.30, 17 -> graph 24 13.15.
        The v4 line (5.7 + 0.518 g) gave 14.0 ms at b = 16 (an extrapolation, 24% above the observation)."""
        for b, ms in ((8, 9.91), (9, 11.20), (16, 11.30), (17, 13.15)):
            self.assertAlmostEqual(L.step_s("a31", b) * 1e3, ms, delta=0.5)

    def test_v5_join_window_holds_the_probe2_observed_windows_twice(self):
        """Probe 2 observed join windows [first token, last token] of the 128-token long request (s): b=8 4k 1.27-1.40, 32k 1.57-1.73; b=16 4k 1.47-1.68, 32k 2.06-2.25.
        With v4 (no context term, no margin) b = 8 / 32k modelled 1.53 s and 2 of 24 events had only one join sham window."""
        for (b, Ln), top in (((8, 4096), 1.40), ((8, 32768), 1.73), ((16, 4096), 1.68), ((16, 32768), 2.25)):
            self.assertGreaterEqual(L.join_window_s("a31", b, Ln), top)
            self.assertGreaterEqual(L.quiet_s("a31", "nvlink", Ln, b) - L.QUIET_LEAD_S - L.QUIET_TAIL_S, 2 * top)
        self.assertLess(L.join_window_nominal_s("a31", 8, None), L.join_window_nominal_s("a31", 8, 32768))

    def test_v5_boot_time_is_the_measured_one(self):
        self.assertEqual(L.BOOT_S, {"nano": 111.0, "a31": 105.0})

    def test_rev1_budget_is_below_rev0(self):
        self.assertLess(L.time_model()["runner_total_min"], 111.9)           # rev0 runner estimate (PREREG rev0 sec 13)
        self.assertEqual(L.K_EVENTS, 5)

    def test_v3_expected_ratio_with_x_over_solo_prefill(self):
        """Model (not a measurement) of the draft-v3 ratio: X = model transfer incl. FIFO wait, P1 = solo prefill, plus the decode-side confirmation lateness (0..1 step)."""
        e = L.s_expect_x("nano", "tcp", 4096, 16)
        self.assertAlmostEqual(e["ratio"], 0.405 / 0.454, delta=0.01)
        self.assertAlmostEqual(e["p1_s"], L.XS.prefill_s("nano", 4096))
        self.assertGreater(e["ratio_plus_one_step"], e["ratio_plus_half_step"])
        self.assertGreater(e["ratio_plus_half_step"], e["ratio"])
        self.assertAlmostEqual(e["p_max_s"], 4 * e["p1_s"])                        # one batch forward = 4 x 4k
        old = L.s_expect("nano", "tcp", 4096, 16)
        self.assertLess(old["ratio"], e["ratio"])                                  # the old denominator (k x solo) is 4x larger
        # NVLink: the transfer itself is far below the fold line; the detection limit (one decode step) moves a31 NVLink toward it
        self.assertLess(L.s_expect_x("nano", "nvlink", 4096, 16)["ratio_plus_one_step"], L.S_FOLD_BELOW)
        self.assertGreater(L.s_expect_x("a31", "nvlink", 4096, 16)["ratio_plus_one_step"], 0.15)
        self.assertGreater(L.s_expect_x("a31", "tcp", 4096, 16)["ratio"], L.S_KEEP_FROM)

    def test_v3_join_prediction_uses_the_fixed_formula_set(self):
        for m, v32, v4 in (("nano", 0.404, 0.174), ("a31", 2.041, 0.255)):
            self.assertAlmostEqual(L.join_extra_ms_pred(m, 32768), v32, places=3)
            self.assertAlmostEqual(L.join_extra_ms_pred(m, 4096), v4, places=3)
        self.assertEqual(L.HBM_BYTES_PER_S, 2.039e12)                               # ANALYTIC_COST_FORMULAS.md BW

    def test_v5_time_budget(self):
        """v3/v4 (new definition reads logs the Job already writes) 102.4 min / cap 134.  v5: measured boot times (+5.4 min) and the join-window margin (+2.5 min) -> 110.3 / 144."""
        self.assertEqual(L.time_model()["runner_total_min"], 110.3)
        self.assertEqual(L.HARD_CAP_MIN, 144)


if __name__ == "__main__":
    unittest.main()
