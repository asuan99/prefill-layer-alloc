"""CPU tests of the KV 전달 시간 harness: grid, order generation, prompts, commands, byte model, time model (xfer_time/xt_spec.py)."""
import copy
import os
import re
import sys
import unittest

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XT = os.path.join(ENG, "results", "xfer_time")
sys.path.insert(0, XT)
import xt_spec as S  # noqa: E402


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.plan = S.make_plan()

    def test_grid_is_two_blocks_of_the_four_pairs(self):
        self.assertEqual(S.plan_problems(self.plan), [])
        self.assertEqual(len(self.plan["boots"]), 8)
        for blk in (0, 1):
            pairs = sorted((b["model"], b["path"]) for b in self.plan["boots"] if b["block"] == blk)
            self.assertEqual(pairs, [("a31", "nvlink"), ("a31", "tcp"), ("nano", "nvlink"), ("nano", "tcp")])
        # blocks are consecutive in the boot order (a time confound would show up as a block effect)
        self.assertEqual([b["block"] for b in self.plan["boots"]], [0, 0, 0, 0, 1, 1, 1, 1])
        # audit M1: block 2 runs the four pairs in the reverse order of block 1
        o = [(b["model"], b["path"]) for b in self.plan["boots"]]
        self.assertEqual(o[4:], list(reversed(o[:4])))

    def test_plan_is_deterministic_and_seeded(self):
        self.assertEqual(S.sha(S.make_plan()), S.sha(self.plan))
        old = S.SEED
        try:
            S.SEED = old + 1
            self.assertNotEqual(S.sha(S.make_plan()), S.sha(self.plan))
        finally:
            S.SEED = old

    def test_length_orders_are_shuffled_permutations(self):
        orders = [tuple(b["lengths"]) for b in self.plan["boots"]]
        for o in orders:
            self.assertEqual(sorted(o), sorted(S.LENGTHS))
        self.assertGreater(len(set(orders)), 1)

    def test_request_list_shape(self):
        b = self.plan["boots"][0]
        r = b["requests"]
        self.assertEqual([x["phase"] for x in r[:3]], ["conn_warm"] * 3)
        self.assertTrue(all(x["L"] == 1024 for x in r[:3]))
        for L in S.LENGTHS:
            self.assertEqual(sum(1 for x in r if x["phase"] == "meas" and x["L"] == L), 20)
            self.assertEqual(sum(1 for x in r if x["phase"] == "len_warm" and x["L"] == L), 1)
        # length groups are contiguous in the boot's order, warm request first
        seen = [x["L"] for x in r if x["phase"] == "len_warm"]
        self.assertEqual(seen, b["lengths"])
        self.assertTrue(all(x["out_tokens"] == 16 for x in r))
        self.assertEqual(len(r), 3 + 7 * 21)

    def test_gate_boots(self):
        g = {b["boot_id"]: b for b in self.plan["gate"]}
        self.assertEqual(sorted(g), ["XFER_gate_nvlink", "XFER_gate_tcp", "XFER_gate_unified"])
        for b in g.values():
            gate = [x for x in b["requests"] if x["phase"] == "gate"]
            self.assertEqual(len(gate), 10)                                   # 3 lengths x 3 prompts + one 64k prompt (audit M3)
            self.assertEqual(sorted({x["L"] for x in gate}), [1024, 8192, 32768, 65536])
            self.assertEqual(sum(1 for x in gate if x["L"] == 65536), 1)
            self.assertTrue(all(x["out_tokens"] == 64 for x in gate))
        self.assertEqual(g["XFER_gate_unified"]["mode"], "unified")

    def test_plan_problems_catch_defects(self):
        p = copy.deepcopy(self.plan)
        p["boots"][0]["requests"] = [r for r in p["boots"][0]["requests"] if not (r["phase"] == "meas" and r["L"] == 4096 and r["k"] == 3)]
        self.assertTrue(any("measured" in x for x in S.plan_problems(p)))
        p = copy.deepcopy(self.plan)
        p["boots"][1]["model"], p["boots"][1]["path"] = p["boots"][0]["model"], p["boots"][0]["path"]
        self.assertTrue(S.plan_problems(p))
        p = copy.deepcopy(self.plan)
        p["boots"][0]["lengths"] = p["boots"][0]["lengths"][:-1]
        self.assertTrue(S.plan_problems(p))
        old = S.CTX
        try:
            S.CTX = 65536
            self.assertTrue(any("context-length" in x for x in S.plan_problems(self.plan)))
        finally:
            S.CTX = old


class ConstantsTest(unittest.TestCase):
    def test_audit_constants(self):
        self.assertEqual(S.MIN_DECODE_MAMBA, 64)
        self.assertEqual(S.EARLY_ABORT_BOOTS, 2)
        self.assertEqual(S.NVLINK_SPEC_GBPS, 300.0)
        self.assertEqual(len(S.gate_keys()), 10)


class PromptAndBytesTest(unittest.TestCase):
    def test_prompts(self):
        a = S.make_prompt(1024, "m", 3)
        self.assertEqual(len(a), 1024)
        self.assertEqual(a[0], 1)
        self.assertEqual(a, S.make_prompt(1024, "m", 3))
        self.assertNotEqual(a, S.make_prompt(1024, "m", 4))
        self.assertNotEqual(a[:100], S.make_prompt(2048, "m", 3)[:100])
        self.assertTrue(all(1000 <= t < 30000 for t in a[1:]))
        self.assertEqual(len(S.make_prompt(65536, "m", 0)), 65536)

    def test_byte_model_is_the_analytic_term(self):
        self.assertEqual(S.bytes_model("nano"), {"s": 143_548_416, "k": 16_384})
        self.assertEqual(S.bytes_model("a31"), {"s": 0, "k": 126_976})
        self.assertEqual(S.SLOPE_RATIO_EXPECTED, 7.75)
        # expected transfer volume at 32k (PREREG sec 4): 0.68 GB (Nano), 4.16 GB (a31)
        n, a = S.bytes_model("nano"), S.bytes_model("a31")
        self.assertAlmostEqual((n["s"] + n["k"] * 32768) / 1e9, 0.680, places=2)
        self.assertAlmostEqual((a["s"] + a["k"] * 32768) / 1e9, 4.161, places=2)


class CommandTest(unittest.TestCase):
    def test_prefill_and_decode_flags(self):
        for model in S.MODELS:
            pf, dc = S.server_argv("prefill", model, "/v/a31"), S.server_argv("decode", model, "/v/a31")
            for argv in (pf, dc):
                for flag in ("--disable-radix-cache", "--disable-piecewise-cuda-graph", "--trust-remote-code"):
                    self.assertIn(flag, argv)
                self.assertEqual(argv[argv.index("--mem-fraction-static") + 1], "0.7")
                self.assertEqual(argv[argv.index("--context-length") + 1], "66560")
                self.assertEqual(argv[argv.index("--attention-backend") + 1], "flashinfer")
                self.assertEqual(argv[argv.index("--disaggregation-transfer-backend") + 1], "mooncake")
                self.assertFalse([x for x in argv if "pdmux" in x.lower()])
                self.assertNotIn("--sleep-on-idle", argv)
            self.assertEqual(pf[pf.index("--chunked-prefill-size") + 1], "-1")
            self.assertEqual(pf[pf.index("--base-gpu-id") + 1], "0")
            self.assertEqual(dc[dc.index("--base-gpu-id") + 1], "1")
            self.assertEqual(dc[dc.index("--max-running-requests") + 1], "64")
            self.assertIn("--enable-metrics", pf)
        self.assertIn("--revision", S.server_argv("prefill", "nano"))
        a31 = S.server_argv("decode", "a31", "/v/a31")
        self.assertEqual(a31[a31.index("--load-format") + 1], "dummy")
        self.assertEqual(a31[a31.index("--max-mamba-cache-size") + 1], "64")
        self.assertEqual(a31[a31.index("--model-path") + 1], "/v/a31")

    def test_unified_reference_has_no_disaggregation(self):
        u = S.server_argv("unified", "nano")
        self.assertFalse([x for x in u if "disaggregation" in x])
        self.assertEqual(u[u.index("--chunked-prefill-size") + 1], "-1")
        self.assertEqual(u[u.index("--base-gpu-id") + 1], "0")
        self.assertEqual(u[u.index("--max-running-requests") + 1], "64")

    def test_env_paths_secrets_and_scrub(self):
        base = {"PATH": "/x", "VESSLCTL_ACCESS_TOKEN": "t", "HF_TOKEN": "h", "PDMUX_COMMIT": "c", "PDMUX_R2_POLICY": "fixed",
                "MC_FORCE_TCP": "1", "MC_INTRANODE_NVLINK": "1", "MY_API_KEY": "k", "HOME": "/root"}
        tcp = S.server_env(base, "tcp", "/c/p")
        self.assertEqual(tcp["MC_FORCE_TCP"], "1")
        self.assertNotIn("MC_INTRANODE_NVLINK", tcp)
        self.assertNotIn("SGLANG_MOONCAKE_CUSTOM_MEM_POOL", tcp)
        nv = S.server_env(base, "nvlink", "/c/p")
        self.assertEqual((nv["MC_INTRANODE_NVLINK"], nv["SGLANG_MOONCAKE_CUSTOM_MEM_POOL"]), ("1", "INTRA_NODE_NVLINK"))
        self.assertNotIn("MC_FORCE_TCP", nv)
        for env in (tcp, nv):
            for k in ("VESSLCTL_ACCESS_TOKEN", "HF_TOKEN", "PDMUX_COMMIT", "PDMUX_R2_POLICY", "MY_API_KEY"):
                self.assertNotIn(k, env)
            self.assertEqual(env["HOME"], "/root")
            self.assertEqual(env["TRITON_CACHE_DIR"], "/c/p/triton")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertFalse([k for k in S.server_env(base, None, "/c") if k in S.PATH_ENV_NAMES])


class TimeModelTest(unittest.TestCase):
    def test_cap_and_model(self):
        tm = S.time_model()
        self.assertEqual(S.HARD_CAP_MIN, tm["hard_cap_min"])
        self.assertAlmostEqual(S.HARD_CAP_MIN, tm["runner_total_min"] * 1.5, delta=1.0)
        self.assertEqual(tm["n_requests"], 8 * 7 * 21 + 8 * 3)
        self.assertGreater(tm["prefill_gpu_busy_frac"], tm["decode_gpu_busy_frac"])
        with open(os.path.join(XT, "xt_job.sh")) as fh:
            src = fh.read()
        self.assertEqual(int(re.search(r"^cap_min=(\d+)", src, re.M).group(1)), S.HARD_CAP_MIN)

    def test_bringup_anchors(self):
        # Nano 8k prefill = 9 ms + 0.111 ms/token (the anchor the model is calibrated to)
        self.assertAlmostEqual(S.prefill_s("nano", 8192), 0.009 + 0.111e-3 * 8192, places=6)
        self.assertAlmostEqual(S.prefill_s("a31", 8192), 0.49, places=6)
        self.assertAlmostEqual(S.xfer_s("nano", "tcp", 8192), (143548416 + 16384 * 8192) / 1.3e9, places=6)


if __name__ == "__main__":
    unittest.main()
