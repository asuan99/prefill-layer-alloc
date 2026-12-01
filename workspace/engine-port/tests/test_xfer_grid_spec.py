"""CPU tests of the xfer-grid plan, constants, command builders and time model (results/xfer_grid/xg_spec.py).  Includes mutation tests: a deliberately broken plan or
constant must be reported by plan_problems / groups_ok."""
import copy
import inspect
import os
import sys
import unittest
from unittest import mock

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_grid"))
import xg_spec as G  # noqa: E402
import xl_runner as XLR  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_spec as XS  # noqa: E402


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.plan = G.make_plan()

    def test_plan_is_clean_and_deterministic(self):
        self.assertEqual(G.plan_problems(self.plan), [])
        self.assertEqual(G.sha(self.plan), G.sha(G.make_plan()))
        self.assertEqual(len(self.plan["boots"]), 8)
        self.assertEqual([g["mode"] for g in self.plan["gate"]].count("unified"), 1)
        self.assertEqual(len(self.plan["gate"]), 2)

    def test_boot_counts_and_modes(self):
        k = [b["kind"] for b in self.plan["boots"]]
        self.assertEqual((k.count("U"), k.count("D"), k.count("G")), (3, 3, 2))
        for b in self.plan["boots"]:
            self.assertEqual(b["mode"], "unified" if b["kind"] == "U" else "disagg")
            self.assertEqual(b["model"], "a31" if b["kind"] == "G" else "nano")

    def test_u_and_d_alternate_in_time(self):
        ud = [b["kind"] for b in self.plan["boots"] if b["kind"] in "UD"]
        self.assertTrue(all(a != b for a, b in zip(ud, ud[1:])))

    def test_alternation_is_checked(self):
        bad = copy.deepcopy(self.plan)
        u = [b for b in bad["boots"] if b["kind"] == "U"]
        d = [b for b in bad["boots"] if b["kind"] == "D"]
        # swap positions so that two U boots are adjacent in the U/D subsequence
        order = sorted(bad["boots"], key=lambda b: b["pos"])
        ud = [b for b in order if b["kind"] in "UD"]
        ud[1]["pos"], ud[2]["pos"] = ud[2]["pos"], ud[1]["pos"]
        bad["boots"] = sorted(bad["boots"], key=lambda b: b["pos"])
        self.assertTrue(any("alternate" in p for p in G.plan_problems(bad)))

    def test_grid_blocks(self):
        for blk in (0, 1):
            in_blk = [b for b in self.plan["boots"] if b["block"] == blk]
            self.assertEqual(sorted((b["model"], b["kind"]) for b in in_blk), [("a31", "G"), ("nano", "D")])
        o0 = next(b["b_order"] for b in self.plan["boots"] if b["block"] == 0)
        o1 = next(b["b_order"] for b in self.plan["boots"] if b["block"] == 1)
        self.assertNotEqual(o0, o1)
        self.assertEqual(o0, list(reversed(o1)))
        self.assertEqual(sorted(o0), sorted(G.B_GRID))

    def test_d_grid_boots_are_first_and_last_d_and_mm_comes_first(self):
        ds = [b for b in sorted(self.plan["boots"], key=lambda b: b["pos"]) if b["kind"] == "D"]
        self.assertEqual([b["block"] for b in ds], [0, None, 1])
        for b in ds:
            kinds = [s["kind"] for s in b["program"]]
            if b["block"] is not None:
                self.assertLess(max(i for i, k in enumerate(kinds) if k == "MM_serial"), min(i for i, k in enumerate(kinds) if k == "R_phase"))

    def test_mm_program(self):
        for b in self.plan["boots"]:
            if b["kind"] in ("U", "D"):
                reps = [s for s in b["program"] if s["kind"] == "MM_rep"]
                self.assertEqual([(s["rep"], s["lp"]) for s in reps], [(1, False), (2, False), (3, True)])
                self.assertEqual(b["program"][-1 if b["block"] is None else [s["kind"] for s in b["program"]].index("MM_serial")]["kind"], "MM_serial")
            else:
                self.assertFalse([s for s in b["program"] if s["kind"].startswith("MM")])

    def test_epochs_of_two_events_with_the_order_flipping_every_epoch_A(self):
        first = {}
        for b in self.plan["boots"]:
            rs = [s for s in b["program"] if s["kind"] == "R_phase"]
            if b["block"] is None:
                self.assertEqual(rs, [])
                continue
            self.assertEqual([s["b"] for s in rs], b["b_order"])
            for s in rs:
                seq = [x["L"] for x in s["blocks"]]
                self.assertEqual(len(seq), 2 * G.K_EVENTS)
                self.assertTrue(all(x["K"] == 1 for x in s["blocks"]))
                epochs = [seq[2 * e:2 * e + 2] for e in range(G.K_EVENTS)]
                self.assertTrue(all(sorted(e) == [4096, 32768] for e in epochs))              # one 4k and one 32k per epoch
                self.assertTrue(all(epochs[e] == epochs[e - 2] and epochs[e] != epochs[e - 1] for e in range(2, G.K_EVENTS)))   # the order flips every epoch
                for ln in (4096, 32768):                                                       # (i) each length at epoch position 0 exactly 5 : 5 times in EVERY (boot, b)
                    self.assertEqual(sum(1 for e in epochs if e[0] == ln), G.K_EVENTS // 2)
                    self.assertEqual(sum(1 for e in epochs if e[1] == ln), G.K_EVENTS // 2)
                first[(s["b"], b["block"])] = seq[0]
        for bb in G.B_GRID:
            self.assertNotEqual(first[(bb, 0)], first[(bb, 1)])                          # the opening length flips between the two blocks, for every b
        self.assertEqual(sum(1 for bb in G.B_GRID if first[(bb, 0)] == 4096), 3)

    def test_odd_event_counts_and_the_old_layouts_are_rejected(self):
        self.assertTrue(any("must be even" in p or "flipping" in p for p in G.plan_problems(G.make_plan(2, 5))))
        bad = copy.deepcopy(self.plan)
        for b in bad["boots"]:                                                          # the rev0 layout: 10 x 4k then 10 x 32k
            for s in b["program"]:
                if s["kind"] == "R_phase":
                    s["blocks"] = [{"L": 4096, "K": 10}, {"L": 32768, "K": 10}]
        self.assertTrue(any("flipping" in p for p in G.plan_problems(bad)))
        bad1 = copy.deepcopy(self.plan)                                                  # r1 layout: strict alternation 4k,32k,4k,32k ... -> the first length is ALWAYS at position 0
        for b in bad1["boots"]:
            for s in b["program"]:
                if s["kind"] == "R_phase":
                    s["blocks"] = [{"L": (4096 if i % 2 == 0 else 32768), "K": 1} for i in range(2 * G.K_EVENTS)]
        probs = G.plan_problems(bad1)
        self.assertTrue(any("epoch position 0" in p or "flipping" in p for p in probs))

    def test_first_length_flip_between_blocks_is_checked(self):
        bad2 = copy.deepcopy(self.plan)                                                  # b = 8 opens with the same length in both blocks
        ref = next(t for bb in bad2["boots"] if bb["block"] == 0 and bb["kind"] == "G" for t in bb["program"] if t["kind"] == "R_phase" and t["b"] == 8)["blocks"]
        for b in bad2["boots"]:
            if b["block"] == 1:
                for s_ in b["program"]:
                    if s_["kind"] == "R_phase" and s_["b"] == 8:
                        s_["blocks"] = copy.deepcopy(ref)
        self.assertTrue(any("balanced" in p or "disagree" in p for p in G.plan_problems(bad2)))

    def test_plan_size_knob_and_candidates(self):
        for args in ((2, 10), (4, 10), (2, 6), (3, 10)):
            p = G.make_plan(*args)
            self.assertEqual(G.plan_problems(p), [], args)
            self.assertEqual(sum(1 for b in p["boots"] if b["kind"] == "G"), args[0])
            self.assertEqual(p["params"], {"n_blocks": args[0], "k_events": args[1]})
        self.assertEqual((G.GRID_BLOCKS, G.K_EVENTS), (2, 10))                               # user decision 2026-12-01
        self.assertEqual(G.sha(G.make_plan()), G.sha(G.make_plan(2, 10)))
        t = {a: G.time_model(G.make_plan(*a)) for a in ((2, 6), (2, 10), (4, 10))}
        self.assertLess(t[(2, 6)]["runner_total_min"], t[(2, 10)]["runner_total_min"])
        self.assertLess(t[(2, 10)]["runner_total_min"], t[(4, 10)]["runner_total_min"])
        four = G.make_plan(4, 10)
        bad = copy.deepcopy(four)
        for b in bad["boots"]:
            if b["block"] == 3:
                b["block"] = 1
        self.assertTrue(G.plan_problems(bad))

    def test_epoch_background_covers_its_two_events_with_margin_A(self):
        for model in ("a31", "nano"):
            for bb in G.B_GRID:
                self.assertTrue(G.epoch_cover_ok(model, bb), (model, bb))
                self.assertGreater(G.N_BG * L.step_s(model, bb), G.EPOCH_COVER_MARGIN * G.epoch_life_s(model, bb, 4096))
        with mock.patch.object(G, "N_BG", 1500):                                          # a background that is too short is a plan problem
            self.assertTrue(any("does not cover" in p for p in G.plan_problems(G.make_plan())))
        m = G.r_memory_grid("a31", 32768, 23)
        self.assertTrue(m["fits"])
        with mock.patch.object(G, "N_BG", 60000):
            self.assertTrue(any("do not fit" in p for p in G.plan_problems(G.make_plan())))

    def test_graph_list_must_be_exactly_12_16_24_between_9_and_24(self):
        self.assertTrue(G.graph_list_ok([1, 2, 4, 8, 12, 16, 24, 32, 64]))
        self.assertFalse(G.graph_list_ok([1, 2, 4, 8, 12, 16, 20, 24, 32]))              # an extra size inside the window
        self.assertFalse(G.graph_list_ok([1, 2, 4, 8, 12, 24, 32]))
        self.assertFalse(G.graph_list_ok(None))

    def test_broken_plans_are_reported(self):
        for mut, needle in (
            (lambda p: p["boots"][0].update(kind="G"), "boots"),
            (lambda p: [s.update(b=8) for b in p["boots"] if b["block"] == 0 for s in b["program"] if s["kind"] == "R_phase"], "R phases"),
            (lambda p: [b.update(b_order=list(p["boots"][0]["b_order"] or G.B_GRID)) for b in p["boots"] if b["block"] == 1], "b order"),
        ):
            bad = copy.deepcopy(self.plan)
            mut(bad)
            self.assertTrue(G.plan_problems(bad), needle)

    def test_mm_before_grid_is_checked(self):
        bad = copy.deepcopy(self.plan)
        d = next(b for b in bad["boots"] if b["kind"] == "D" and b["block"] is not None)
        mm = [s for s in d["program"] if s["kind"].startswith("MM") or s["kind"] == "shape_warm"]
        rest = [s for s in d["program"] if s not in mm]
        d["program"] = rest + mm
        self.assertTrue(any("must come before" in p for p in G.plan_problems(bad)))


class PromptsAndConstantsTest(unittest.TestCase):
    def test_prompts_are_the_earlier_cell_s_4k_x_16(self):
        for rep in range(G.MM_BUNDLES):
            for i in range(G.MM_N):
                self.assertEqual(G.mm_prompt(rep, i), XS.make_prompt(4096, f"s16r{rep}", i))
        self.assertIn('f"s{n}r{rep}"', inspect.getsource(XLR.run_burst))          # the earlier Job's generation rule is still this one
        self.assertEqual(len(G.mm_keys()), 80)
        self.assertEqual(len({tuple(G.mm_prompt(j, i)[:40]) for j, i in G.mm_keys()}), 80)
        self.assertEqual(len(G.mm_prompt(0, 0)), 4096)

    def test_graph_groups_follow_the_captured_list(self):
        self.assertTrue(G.groups_ok())
        self.assertEqual([G.graph_size(b + 1) for b in G.B_GRID], [12, 12, 16, 16, 24, 24])
        with mock.patch.object(G, "WITHIN_GRAPH", ((8, 11), (12, 16), (15, 23))):
            self.assertFalse(G.groups_ok())
        with mock.patch.object(G, "BOUNDARY", ((11, 12), (12, 15))):
            self.assertFalse(G.groups_ok())

    def test_a31_memory_with_32k_and_23_background_streams(self):
        m = L.r_memory("a31", 32768, 23)
        self.assertTrue(m["fits"])
        self.assertLess(m["frac"], 0.85)

    def test_memory_check_is_in_plan_problems(self):
        small = {"nano": {"prefill": 1333344, "decode": 1964172}, "a31": {"prefill": 150000, "decode": 150000}}
        with mock.patch.object(L, "POOL_TOKENS_OBSERVED", small):
            self.assertTrue(any("do not fit" in p for p in G.plan_problems(G.make_plan())))

    def test_formula_expectation_comes_from_the_cost_formulas(self):
        self.assertAlmostEqual(G.pred_diff_ms("a31"), 1.79, delta=0.01)
        self.assertAlmostEqual(G.pred_diff_ms("nano"), 0.23, delta=0.01)


class CommandTest(unittest.TestCase):
    def test_unified_is_on_gpu_1_with_step_log(self):
        a = G.server_argv("unified", "nano")
        self.assertEqual(a[a.index("--base-gpu-id") + 1], "1")
        self.assertEqual(a[a.index("--decode-log-interval") + 1], "1")
        self.assertIn("--enable-request-time-stats-logging", a)
        self.assertNotIn("--disaggregation-mode", a)

    def test_decode_has_step_log_and_prefill_does_not(self):
        d, p = G.server_argv("decode", "nano"), G.server_argv("prefill", "nano")
        self.assertEqual(d[d.index("--decode-log-interval") + 1], "1")
        self.assertNotIn("--decode-log-interval", p)
        self.assertEqual(d[d.index("--base-gpu-id") + 1], "1")
        self.assertEqual(p[p.index("--base-gpu-id") + 1], "0")
        for x in (d, p):
            self.assertIn("--enable-request-time-stats-logging", x)
            self.assertIn("--disable-piecewise-cuda-graph", x)

    def test_env_has_log_flags_no_secrets_no_pdmux(self):
        base = {"PATH": "/bin", "HF_TOKEN": "x", "VESSLCTL_ACCESS_TOKEN": "y", "PDMUX_FOO": "1", "MC_FORCE_TCP": "1"}
        e = G.server_env(base, "nvlink", "/c")
        self.assertEqual(e["TZ"], "UTC")
        self.assertEqual(e["SGLANG_LOG_MS"], "1")
        self.assertEqual(e["SGLANG_LOG_FORWARD_ITERS"], "1")
        self.assertEqual(e["MC_INTRANODE_NVLINK"], "1")
        self.assertNotIn("MC_FORCE_TCP", e)
        self.assertFalse([k for k in e if "TOKEN" in k or k.startswith("PDMUX_")])
        self.assertNotIn("MC_INTRANODE_NVLINK", G.server_env(base, None, "/c"))


class TimeModelTest(unittest.TestCase):
    def test_time_model(self):
        t = G.time_model()
        self.assertEqual(t["hard_cap_min"], G.HARD_CAP_MIN)
        self.assertEqual(G.hard_cap_min(100.0), 130)
        self.assertTrue(t["within_360_min_principle"])
        self.assertTrue(0.5 < t["both_gpu_time_frac"] < 1.0)
        self.assertGreater(t["runner_total_min"], 60)
        self.assertAlmostEqual(t["gpu_hours_expected_2gpu"], 2 * t["runner_total_min"] / 60, places=1)
        self.assertGreater(t["minutes_by_kind"]["D"], t["minutes_by_kind"]["U"])

    def test_cap_grows_with_the_runner_estimate(self):
        self.assertGreater(G.hard_cap_min(200), G.hard_cap_min(100))


if __name__ == "__main__":
    unittest.main()
