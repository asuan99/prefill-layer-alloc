"""CPU tests of pf_spec.py: plan, plan_problems (with mutations), selection, command builders, concurrency fit, time model."""
import copy
import json
import os
import subprocess
import sys
import unittest

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "tests"))
import preempt_synth  # noqa: F401,E402  (puts results/preempt and results/xfer_time on sys.path)
import pf_spec as S  # noqa: E402


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.plan = S.make_plan()

    def test_plan_is_clean_and_deterministic(self):
        self.assertEqual(S.plan_problems(self.plan), [])
        self.assertEqual(S.sha(S.make_plan()), S.sha(self.plan))
        self.assertEqual(len(self.plan["boots"]), 17)

    def test_rev1_part_unchanged(self):
        """PREREG_PREEMPT_CAPSEP rev0 appends its boots: the rev1 part (boots + registered constants) still hashes to the sealed rev1 plan sha."""
        import copy
        q = copy.deepcopy(self.plan)
        q["boots"] = [b for b in q["boots"] if b["stage"] != "capsep"]
        del q["registered"]["CAPSEP"]
        self.assertEqual(S.sha(q), "4631199d4fb3366b25fb63b4c8af0a305c1a34cd3e0e672166047bb489f38a56")

    def test_counts_per_stage(self):
        b = self.plan["boots"]
        self.assertEqual(sum(1 for x in b if x["stage"] == "ladder"), 1)
        self.assertEqual(sum(1 for x in b if x["stage"] == "freq"), 6)
        self.assertEqual(sum(1 for x in b if x["stage"] == "retract"), 6)
        for c in S.CONFIGS:
            self.assertEqual(sum(1 for x in b if x["stage"] == "freq" and x["config"] == c), 2)

    def test_stage_order_is_retract_ladder_freq(self):
        order = [b["stage"] for b in self.plan["boots"]]
        self.assertEqual(order, sorted(order, key=S.STAGES.index))

    def test_freq_boot_has_all_six_cells_warm_and_idle_first(self):
        for b in self.plan["boots"]:
            if b["stage"] != "freq":
                continue
            self.assertEqual([s["kind"] for s in b["program"][:2]], ["warm", "idle"])
            cells = sorted((s["frac"], s["seed"]) for s in b["program"] if s["kind"] == "cell")
            self.assertEqual(cells, sorted((f, s) for f in S.FRACS for s in S.SEEDS))

    def test_a31_only_in_freq_and_nano_judged(self):
        self.assertTrue(all(b["stage"] == "freq" for b in self.plan["boots"] if b["model"] == "a31"))
        self.assertEqual(S.CONFIGS["n_on"]["role"], "judge")

    def test_cells_are_symbolic_so_plan_sha_does_not_depend_on_lambda_sat(self):
        self.assertTrue(all("rate" not in s for b in self.plan["boots"] for s in b["program"]))


class MutationTest(unittest.TestCase):
    def mutate(self, fn):
        p = copy.deepcopy(S.make_plan())
        fn(p)
        return S.plan_problems(p)

    def test_forced_switch_on_a_freq_boot_is_a_problem(self):
        def f(p):
            next(b for b in p["boots"] if b["stage"] == "freq")["retract_interval"] = 64
        self.assertTrue(any("forced-retraction" in x for x in self.mutate(f)))

    def test_radix_flag_must_follow_config(self):
        def f(p):
            next(b for b in p["boots"] if b["config"] == "n_off" and b["stage"] == "freq")["radix"] = True
        self.assertTrue(any("radix" in x for x in self.mutate(f)))

    def test_missing_cell_is_a_problem(self):
        def f(p):
            b = next(b for b in p["boots"] if b["stage"] == "freq")
            b["program"] = [s for s in b["program"] if not (s["kind"] == "cell" and s["seed"] == 2 and s["frac"] == 1.2)]
        self.assertTrue(any("FRACS x SEEDS" in x for x in self.mutate(f)))

    def test_missing_control_boot_is_a_problem(self):
        def f(p):
            p["boots"] = [b for b in p["boots"] if b["boot_id"] != "PF_rt_on_control0"]
            for i, b in enumerate(p["boots"]):
                b["pos"] = i
        self.assertTrue(any("forced/control" in x for x in self.mutate(f)))

    def test_forced_boot_at_interval_128_in_base_plan_is_a_problem(self):
        def f(p):
            next(b for b in p["boots"] if b["stage"] == "retract" and b["retract_interval"])["retract_interval"] = 128
        self.assertTrue(any("INTERVAL 64" in x or "follow retract_interval" in x for x in self.mutate(f)))

    def test_a31_retract_boot_is_a_problem(self):
        def f(p):
            b = next(b for b in p["boots"] if b["stage"] == "retract")
            b["model"], b["config"] = "a31", "a31_on"
        self.assertTrue(self.mutate(f))

    def test_duplicate_id(self):
        def f(p):
            p["boots"][1]["boot_id"] = p["boots"][0]["boot_id"]
        self.assertTrue(any("duplicate" in x for x in self.mutate(f)))


class CommandsTest(unittest.TestCase):
    def test_metrics_on_defaults_untouched(self):
        a = S.server_argv("nano", True)
        self.assertIn("--enable-metrics", a)
        self.assertIn("--enable-request-time-stats-logging", a)
        self.assertNotIn("--disable-radix-cache", a)
        for f in ("--mem-fraction-static", "--max-running-requests", "--chunked-prefill-size", "--disable-cuda-graph", "--context-length"):
            self.assertNotIn(f, a)
        self.assertIn("--disable-piecewise-cuda-graph", a)

    def test_radix_off_flag(self):
        self.assertIn("--disable-radix-cache", S.server_argv("nano", False))

    def test_a31_is_dummy_weights(self):
        a = S.server_argv("a31", True, "/v")
        self.assertIn("--load-format", a)
        self.assertIn("dummy", a)

    def test_env_strips_inherited_switch_for_freq_boots(self):
        base = {"SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "3", "PATH": "/bin", "HF_TOKEN": "x", "PDMUX_FOO": "1"}
        env = S.server_env(base, "/c", None)
        self.assertNotIn("SGLANG_TEST_RETRACT", env)
        self.assertNotIn("SGLANG_TEST_RETRACT_INTERVAL", env)
        self.assertNotIn("HF_TOKEN", env)
        self.assertNotIn("PDMUX_FOO", env)
        self.assertEqual(env["TZ"], "UTC")
        self.assertEqual(env["SGLANG_LOG_MS"], "1")

    def test_env_sets_switch_for_forced_boot_only(self):
        env = S.server_env({}, "/c", 64)
        self.assertEqual((env["SGLANG_TEST_RETRACT"], env["SGLANG_TEST_RETRACT_INTERVAL"]), ("1", "64"))
        self.assertEqual(S.server_env({}, "/c", 128)["SGLANG_TEST_RETRACT_INTERVAL"], "128")

    def test_cache_dirs_are_per_boot(self):
        env = S.server_env({}, "/c/boot1", None)
        self.assertTrue(all(v.startswith("/c/boot1") for k, v in env.items() if k in ("TRITON_CACHE_DIR", "XDG_CACHE_HOME", "FLASHINFER_WORKSPACE_BASE", "HF_MODULES_CACHE")))


class RulesOfSpecTest(unittest.TestCase):
    def test_ladder_grid(self):
        r = S.ladder_rates()
        self.assertEqual(len(r), S.LADDER_N)
        self.assertEqual(r[0], 0.3)
        self.assertEqual(r, sorted(r))
        self.assertAlmostEqual(r[1] / r[0], S.LADDER_FACTOR, places=3)

    def test_freq_rates_are_absolute_and_shared(self):
        fr = S.freq_rates(1.0)
        self.assertEqual(fr, {0.6: 0.6, 0.9: 0.9, 1.2: 1.2})

    def test_concurrency_fit(self):
        self.assertEqual(S.concurrency_for(126976, 4_000_000), 8)
        self.assertEqual(S.concurrency_for(126976, 1_000_000), 4)          # 8 x 127.5k = 1.02M > 0.85 x 1M, 4 x 127.5k = 0.51M fits
        self.assertEqual(S.concurrency_for(126976, 400_000), 0)
        self.assertEqual(S.concurrency_for(1024, 100_000), 8)

    def test_registered_constants(self):
        self.assertEqual((S.CELL_S, S.SEEDS, S.N_BOOTS_FREQ, S.FRACS), (600.0, (1, 2), 2, (0.6, 0.9, 1.2)))
        self.assertEqual(S.RT_LENGTHS, (1024, 4096, 16384, 32768, 65536, 126976))
        self.assertEqual((S.RT_CONC, S.RT_OUT, S.RT_INTERVALS), (8, 512, (64, 128)))
        self.assertEqual(S.TRACE_SHA256, "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df")


class SelectionTest(unittest.TestCase):
    def test_select_filters_in_plan_order(self):
        sel = S.select(S.make_plan(), ["freq"], ["n_on"])
        self.assertEqual([b["boot_id"] for b in sel["boots"]], sorted([b["boot_id"] for b in sel["boots"]], key=lambda i: next(x["pos"] for x in sel["boots"] if x["boot_id"] == i)))
        self.assertEqual(len(sel["boots"]), 2)

    def test_problems(self):
        self.assertEqual(S.selection_problems(["retract", "freq"], ["n_on", "n_off"]), [])
        self.assertTrue(S.selection_problems(["nope"], ["n_on"]))
        self.assertTrue(S.selection_problems(["retract"], ["a31_on"]))          # empty selection
        self.assertTrue(S.selection_problems(["ladder"], ["n_off"]))            # ladder needs n_on

    def test_time_model_by_selection(self):
        full = S.time_model()
        self.assertFalse(full["within_360_min_principle"])
        one = S.time_model(None, ["freq"], ["n_on"])
        self.assertLess(one["hard_cap_min"], full["hard_cap_min"])
        self.assertEqual(one["n_boots"], 2)
        rt = S.time_model(None, ["retract"], ["n_on", "n_off"])
        self.assertTrue(rt["within_360_min_principle"])
        self.assertEqual(rt["n_boots"], 6)

    # ---- audit r1 M6 / m1: caps count the worst case ----
    def test_retract_cap_counts_the_interval_128_followups_of_the_two_long_lengths(self):
        import math
        t = S.time_model(None, ["retract"], ["n_on", "n_off"])
        self.assertTrue(t["within_360_min_principle"])
        self.assertGreater(t["followup_worst_min"], 60.0)                                       # 2 radix settings x 2 boots x (64k, 126,976)
        base = math.ceil(1.3 * t["expected_min"])
        self.assertGreater(t["hard_cap_min"], base)                                             # the follow-up term moved the cap up (218 -> ~319 min)
        self.assertGreaterEqual(t["hard_cap_min"] / 1.3, t["expected_min"] + t["followup_worst_min"] - 1.0)
        one = S.time_model(None, ["retract"], ["n_on"])
        self.assertLess(one["followup_worst_min"], t["followup_worst_min"])                      # only the selected radix settings
        self.assertEqual(S.time_model(None, ["freq"], ["n_on"])["followup_worst_min"], 0.0)
        self.assertEqual(S.FOLLOWUP_LENGTHS, (65536, 126976))

    def test_followup_worst_is_four_boots_of_two_lengths(self):
        boots = S.select(S.make_plan(), ["retract"], ["n_on", "n_off"])["boots"]
        want = sum(S.RT_BOOTS_PER_RADIX * S.rt_boot_s(r, True, S.FOLLOWUP_LENGTHS, S.RT_INTERVALS[1]) for r in (True, False))
        self.assertAlmostEqual(S.followup_worst_s(boots), want)
        self.assertLess(S.rt_boot_s(True, True, S.FOLLOWUP_LENGTHS, 128), S.rt_boot_s(True, True))   # two lengths, fewer recomputes

    def test_freq_cap_counts_every_cell_draining_to_the_end(self):
        t = S.time_model(None, ["freq"], ["n_on"])
        self.assertGreater(t["worst_case_min"], t["expected_min"] + 30.0)                       # 12 cells x (DRAIN 300 s + overhead) beyond the expected mean drain
        self.assertGreaterEqual(t["hard_cap_min"], t["worst_case_min"] * 1.3 - 1.0)
        b = [x for x in S.make_plan()["boots"] if x["boot_id"] == "PF_n_on_b0"][0]
        self.assertGreaterEqual(S.boot_worst_s(b), 6 * (S.CELL_S + S.DRAIN_S))

    def test_lambda_in_grid(self):
        self.assertTrue(all(S.lambda_in_grid(x) for x in S.ladder_rates()))
        self.assertFalse(any(S.lambda_in_grid(x) for x in (0.8, 0.31, 3.0, None, "x", 0.0)))

    def test_cap_cli_matches_function(self):
        out = subprocess.run([sys.executable, os.path.join(ENG, "results", "preempt", "pf_spec.py"), "cap", "retract", "n_on,n_off"], capture_output=True, text=True)
        self.assertEqual(int(out.stdout), S.cap_for(["retract"], ["n_on", "n_off"]))
        bad = subprocess.run([sys.executable, os.path.join(ENG, "results", "preempt", "pf_spec.py"), "cap", "ladder", "n_off"], capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()


class CapsepSpecTest(unittest.TestCase):
    """PREREG_PREEMPT_CAPSEP rev0: radix OFF, Mamba slots pinned 174, cap 174 (auto) vs 58 (explicit); two parts, each one boot of both arms."""
    def setUp(self):
        self.plan = S.make_plan()
        self.cfgs = sorted(S.CAPSEP_CONFIGS)

    def test_parts_hold_both_arms_counterbalanced(self):
        for part, order in S.CAPSEP_PARTS.items():
            sel = S.select(self.plan, ["capsep"], self.cfgs, [part])["boots"]
            self.assertEqual([b["config"] for b in sel], list(order))
            self.assertTrue(all(b["part"] == part and not b["radix"] and b["retract_interval"] is None for b in sel))
        self.assertEqual(list(S.CAPSEP_PARTS["A"]), list(reversed(S.CAPSEP_PARTS["B"])))

    def test_argv(self):
        a174 = S.server_argv("nano", False, "/v", S.extra_server_args("n_off_c174"))
        a58 = S.server_argv("nano", False, "/v", S.extra_server_args("n_off_c58"))
        self.assertEqual(a174[a174.index("--max-mamba-cache-size") + 1], "174")
        self.assertNotIn("--max-running-requests", a174)
        self.assertEqual(a58[a58.index("--max-running-requests") + 1], "58")
        self.assertEqual([x for x in a58 if x not in ("--max-running-requests", "58")], a174)       # the arms differ only in the cap
        for c in S.CONFIGS:
            self.assertEqual(S.extra_server_args(c), [])                                                 # rev1 argv unchanged

    def test_selection_rules(self):
        self.assertEqual(S.selection_problems(["capsep"], self.cfgs, ["A"]), [])
        self.assertTrue(S.selection_problems(["capsep"], self.cfgs, None))                   # no part
        self.assertTrue(S.selection_problems(["capsep"], self.cfgs, ["A", "B"]))             # both parts in one Job
        self.assertTrue(S.selection_problems(["capsep"], ["n_off_c174"], ["A"]))             # one arm only
        self.assertTrue(S.selection_problems(["capsep", "freq"], self.cfgs + ["n_on"], ["A"]))
        self.assertTrue(S.selection_problems(["freq"], ["n_off_c58"], None))
        self.assertTrue(S.selection_problems(["freq"], ["n_on"], ["A"]))
        self.assertTrue(S.selection_problems(["capsep"], self.cfgs, ["C"]))

    def test_cap_within_principle(self):
        for part in S.CAPSEP_PARTS:
            tm = S.time_model(self.plan, ["capsep"], self.cfgs, [part])
            self.assertEqual(tm["n_boots"], 2)
            self.assertLessEqual(tm["hard_cap_min"], S.HARD_CAP_PRINCIPLE_MIN)

    def test_plan_problems_catch_a_wrong_cap_argument(self):
        import copy
        q = copy.deepcopy(self.plan)
        for b in q["boots"]:
            if b["stage"] == "capsep" and b["part"] == "A":
                b["part"] = "B"
                break
        self.assertTrue(S.plan_problems(q))
