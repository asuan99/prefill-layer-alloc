"""CPU tests of the registered analysis (xfer_time/xt_analyze.py) on synthetic raw directories: linear fit, BOOT_DISAGREE, the three
접는 기준 intervals, gate invalidation, invalid-request exclusion, final-attempt choice, derived values."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_time"))
import xt_analyze as A  # noqa: E402
import xt_spec as S  # noqa: E402

RATE = {"tcp": 1.3e9, "nvlink": 40e9}            # synthetic bytes/s


def xfer_ms(model, path, L, scale=1.0):
    b = S.bytes_model(model)
    return (b["s"] + b["k"] * L) / RATE[path] * 1e3 * scale


def rec(boot_id, attempt, seq, L, k, x_ms, pf_ms=100.0, **over):
    r = {"boot_id": boot_id, "attempt": attempt, "seq": seq, "phase": "meas", "L": L, "k": k, "tag": "m", "error": None,
         "alive_prefill": True, "alive_decode": True, "kv_xfer_ms": x_ms, "kv_xfer_count": 1.0, "stages": {S.PREFILL_STAGE: [pf_ms / 1e3, 1.0]},
         "decode_e2e_s": (pf_ms + x_ms) / 1e3 + 0.2, "prefill_resp_s": (pf_ms + x_ms) / 1e3, "decode_ttft_s": 0.1, "out_tokens": 16,
         "out_sha": f"sha{L}-{k}"}
    r.update(over)
    return r


def write_raw(tmp, plan=None, scale=None, pf=None, gate_invalid=(), jitter=0.0):
    """scale[(boot_id, L)] multiplies one boot's transfer time; pf[(model, path, L)] = prefill ms."""
    plan = plan or S.make_plan()
    scale, pf = scale or {}, pf or {}
    raw = Path(tmp)
    (raw / "boots").mkdir(parents=True)
    (raw / "plan.json").write_text(json.dumps({"plan_sha": S.sha(plan), "plan": plan}))
    (raw / "gate.json").write_text(json.dumps({"paths": {}, "invalid_paths": list(gate_invalid)}))
    for b in plan["boots"]:
        d = raw / "boots" / f"{b['boot_id']}.attempt0"
        d.mkdir()
        rows, seq = [], 0
        for L in b["lengths"]:
            for k in range(S.N_MEASURE):
                x = xfer_ms(b["model"], b["path"], L, scale.get((b["boot_id"], L), 1.0)) * (1 + jitter * ((k % 5) - 2))
                rows.append(rec(b["boot_id"], 0, seq, L, k, x, pf.get((b["boot_id"], L), pf.get((b["model"], b["path"], L), 100.0))))
                seq += 1
        (d / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "result.json").write_text(json.dumps({"status": "OK"}))
    return plan, raw


class StatsTest(unittest.TestCase):
    def test_median_and_ols(self):
        self.assertEqual(A.median([3, 1, 2]), 2)
        self.assertEqual(A.median([4, 1, 2, 3]), 2.5)
        self.assertIsNone(A.median([]))
        b, a, r2 = A.ols([1, 2, 3, 4], [3, 5, 7, 9])
        self.assertAlmostEqual((b, a, r2), (2.0, 1.0, 1.0))
        self.assertIsNone(A.ols([1, 1], [2, 3]))


class AnalyzeTest(unittest.TestCase):
    def run_case(self, **kw):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        plan, raw = write_raw(t.name, **kw)
        return plan, raw, A.analyze(raw)

    def test_clean_linear_world(self):
        _, _, a = self.run_case(jitter=0.01)
        self.assertTrue(all(c["status"] == "OK" for c in a["cells"].values()))
        f = a["fits"]["nano|tcp"]
        b = S.bytes_model("nano")
        self.assertAlmostEqual(f["slope_ms_per_token"], b["k"] / RATE["tcp"] * 1e3, delta=1e-4 * f["slope_ms_per_token"])
        self.assertAlmostEqual(f["intercept_ms"], b["s"] / RATE["tcp"] * 1e3, delta=0.2)
        self.assertAlmostEqual(f["effective_rate_GBps"], 1.3, places=2)
        self.assertAlmostEqual(f["intercept_over_state_time"], 1.0, places=2)
        self.assertGreater(f["r2"], 0.999999)
        self.assertEqual(len(f["per_boot"]), 2)
        self.assertNotIn("intercept_over_state_time", a["fits"]["a31|tcp"])
        a31 = a["fits"]["a31|tcp"]
        self.assertAlmostEqual(a31["intercept_ms"], 0.0, delta=0.5)
        r = a["slope_ratio_a31_over_nano"]["tcp"]
        self.assertAlmostEqual(r["ratio"], 7.75, places=2)
        self.assertEqual(r["expected"], 7.75)
        self.assertAlmostEqual(r["rel_dev"], 0.0, places=2)

    def test_boot_disagree_is_not_a_representative_value(self):
        plan, _, _ = self.run_case()
        bid = [b["boot_id"] for b in plan["boots"] if b["model"] == "nano" and b["path"] == "tcp"][0]
        _, _, a = self.run_case(scale={(bid, 8192): 1.25})
        c = a["cells"]["nano|tcp|8192"]
        self.assertEqual(c["status"], "BOOT_DISAGREE")
        self.assertNotIn("rep_ms", c)
        self.assertAlmostEqual(c["boot_gap_frac"], 0.25, places=6)
        self.assertEqual(a["fits"]["nano|tcp"]["n_cells"], 6)                    # the fit uses the other six cells
        self.assertEqual(a["cells"]["nano|tcp|4096"]["status"], "OK")
        _, _, a = self.run_case(scale={(bid, 8192): 1.09})                       # 9 % gap < 10 %: agree, pooled median of 40
        self.assertEqual(a["cells"]["nano|tcp|8192"]["status"], "OK")
        _, _, a = self.run_case(scale={(bid, 8192): 1.11})
        self.assertEqual(a["cells"]["nano|tcp|8192"]["status"], "BOOT_DISAGREE")

    def test_fold_rule_three_intervals_and_boundaries(self):
        def decision(ratio):
            x = xfer_ms("a31", "tcp", S.FOLD_LEN)
            _, _, a = self.run_case(pf={("a31", "tcp", S.FOLD_LEN): x / ratio})
            return a["fold_rule"]["tcp"]
        self.assertEqual(decision(0.10)["decision"], "FOLD")
        self.assertEqual(decision(0.199)["decision"], "FOLD")
        self.assertEqual(decision(0.30)["decision"], "HOLD")
        self.assertEqual(decision(0.2000001)["decision"], "HOLD")                 # exactly 0.2 is not below 0.2
        self.assertEqual(decision(0.5)["decision"], "KEEP")
        self.assertEqual(decision(0.9)["decision"], "KEEP")

    def test_fold_rule_is_per_path(self):
        tx = xfer_ms("a31", "tcp", S.FOLD_LEN)
        nx = xfer_ms("a31", "nvlink", S.FOLD_LEN)
        _, _, a = self.run_case(pf={("a31", "tcp", S.FOLD_LEN): tx / 0.8, ("a31", "nvlink", S.FOLD_LEN): nx / 0.05})
        self.assertEqual((a["fold_rule"]["tcp"]["decision"], a["fold_rule"]["nvlink"]["decision"]), ("KEEP", "FOLD"))

    def _a31_tcp_boots(self, plan):
        return [b["boot_id"] for b in plan["boots"] if b["model"] == "a31" and b["path"] == "tcp"]

    def test_fold_rule_is_decided_per_boot_not_by_the_10pct_gate(self):             # audit B1
        plan, _, _ = self.run_case()
        b0, b1 = self._a31_tcp_boots(plan)
        x = xfer_ms("a31", "tcp", S.FOLD_LEN)
        # median gap 15 %, both boots far below 0.2 -> the cell is BOOT_DISAGREE (descriptive) but the rule says FOLD
        _, _, a = self.run_case(scale={(b0, S.FOLD_LEN): 1.15}, pf={("a31", "tcp", S.FOLD_LEN): x / 0.1})
        self.assertEqual(a["cells"]["a31|tcp|32768"]["status"], "BOOT_DISAGREE")
        self.assertEqual(a["fold_rule"]["tcp"]["decision"], "FOLD")
        self.assertEqual(a["fold_rule"]["tcp"]["boot_intervals"], ["FOLD", "FOLD"])
        # one boot FOLD (0.1), the other HOLD (0.3) -> HOLD
        _, _, a = self.run_case(pf={(b0, S.FOLD_LEN): x / 0.1, (b1, S.FOLD_LEN): x / 0.3})
        self.assertEqual(a["fold_rule"]["tcp"]["decision"], "HOLD")
        self.assertEqual(sorted(a["fold_rule"]["tcp"]["boot_intervals"]), ["FOLD", "HOLD"])
        # one boot KEEP, the other HOLD -> HOLD ; both KEEP with a 50 % gap -> KEEP
        _, _, a = self.run_case(pf={(b0, S.FOLD_LEN): x / 0.6, (b1, S.FOLD_LEN): x / 0.3})
        self.assertEqual(a["fold_rule"]["tcp"]["decision"], "HOLD")
        _, _, a = self.run_case(scale={(b0, S.FOLD_LEN): 1.5}, pf={("a31", "tcp", S.FOLD_LEN): x / 0.9})
        self.assertEqual(a["fold_rule"]["tcp"]["decision"], "KEEP")

    def test_undecided_when_a_boot_of_the_32k_cell_is_missing(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        plan, raw = write_raw(t.name)
        b = self._a31_tcp_boots(plan)[0]
        p = raw / "boots" / f"{b}.attempt0" / "requests.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines() if json.loads(x)["L"] != S.FOLD_LEN]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        a = A.analyze(raw)
        self.assertEqual(a["fold_rule"]["tcp"], {"decision": "UNDECIDED", "reason": "NEED_TWO_BOOTS"})

    def test_nvlink_rate_above_the_vendor_figure_is_flagged(self):                  # audit B2
        _, _, a = self.run_case()
        self.assertFalse(any(c.get("exceeds_nvlink_spec") for c in a["cells"].values()))
        self.assertFalse(a["fits"]["a31|nvlink"].get("exceeds_nvlink_spec"))
        with mock.patch.dict(RATE, {"nvlink": 400e9}):
            _, _, a = self.run_case()
        self.assertTrue(a["cells"]["a31|nvlink|32768"]["exceeds_nvlink_spec"])
        self.assertTrue(a["fits"]["a31|nvlink"]["exceeds_nvlink_spec"])
        self.assertFalse(a["cells"]["a31|tcp|32768"].get("exceeds_nvlink_spec"))

    def test_gate_failure_invalidates_the_whole_path(self):
        _, _, a = self.run_case(gate_invalid=["nvlink"])
        self.assertTrue(all(c["status"] == "INVALID_GATE" for k, c in a["cells"].items() if "|nvlink|" in k))
        self.assertTrue(all(c["status"] == "OK" for k, c in a["cells"].items() if "|tcp|" in k))
        self.assertEqual(a["fold_rule"]["nvlink"], {"decision": "INVALID", "reason": "gate"})
        self.assertEqual(a["fits"]["a31|nvlink"]["status"], "NO_FIT")

    def test_missing_gate_file_invalidates_everything(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        _, raw = write_raw(t.name)
        (raw / "gate.json").unlink()
        a = A.analyze(raw)
        self.assertTrue(all(c["status"] == "INVALID_GATE" for c in a["cells"].values()))

    def test_invalid_requests_are_excluded_not_repaired(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        plan, raw = write_raw(t.name)
        b = [b for b in plan["boots"] if b["model"] == "nano" and b["path"] == "tcp"][0]
        p = raw / "boots" / f"{b['boot_id']}.attempt0" / "requests.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        hit = [r for r in rows if r["L"] == 2048][0]
        hit["kv_xfer_count"] = 2.0                                                 # metric moved twice: not a clean single request
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        a = A.analyze(raw)
        self.assertEqual(a["cells"]["nano|tcp|2048"]["status"], "NEED_TWO_BOOTS")
        self.assertEqual(a["invalid_request_counts"][b["boot_id"]]["n_invalid"], 1)
        for bad in ({"error": "x"}, {"alive_decode": False}, {"stages": {}}, {"out_tokens": 15}):
            self.assertFalse(A.is_valid(rec("b", 0, 0, 1024, 0, 1.0, **bad)))
        self.assertFalse(A.is_valid(rec("b", 0, 0, 1024, 0, 1.0, phase="len_warm")))
        self.assertTrue(A.is_valid(rec("b", 0, 0, 1024, 0, 1.0)))

    def test_final_attempt_is_the_last_ok_one(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        plan, raw = write_raw(t.name)
        b = [b for b in plan["boots"] if b["model"] == "a31" and b["path"] == "nvlink"][0]
        d0 = raw / "boots" / f"{b['boot_id']}.attempt0"
        d1 = raw / "boots" / f"{b['boot_id']}.attempt1"
        d0.rename(d1)                                                              # attempt1 is the good one ...
        d0.mkdir()
        (d0 / "requests.jsonl").write_text(json.dumps(rec(b["boot_id"], 0, 0, 1024, 0, 9999.0)) + "\n")   # ... attempt0 died after one request
        (d0 / "result.json").write_text(json.dumps({"status": "DEAD"}))
        a = A.analyze(raw)
        self.assertEqual(a["boots"][b["boot_id"]], {"model": "a31", "path": "nvlink", "block": b["block"], "status": "OK", "partial": False, "n_attempts": 2})
        self.assertTrue(all(c["status"] == "OK" for k, c in a["cells"].items() if k.startswith("a31|nvlink|")))

    def test_incomplete_boot_is_partial_and_cells_need_two_boots(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        plan, raw = write_raw(t.name)
        b = [b for b in plan["boots"] if b["model"] == "nano" and b["path"] == "nvlink"][-1]
        d = raw / "boots" / f"{b['boot_id']}.attempt0"
        (d / "result.json").write_text(json.dumps({"status": "DEAD"}))
        rows = [json.loads(x) for x in (d / "requests.jsonl").read_text().splitlines()]
        keep = [r for r in rows if r["L"] in b["lengths"][:3]]                     # the boot died after three length groups
        (d / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep))
        a = A.analyze(raw)
        self.assertTrue(a["boots"][b["boot_id"]]["partial"])
        ok = [L for L in S.LENGTHS if a["cells"][f"nano|nvlink|{L}"]["status"] == "OK"]
        self.assertEqual(sorted(ok), sorted(b["lengths"][:3]))
        self.assertTrue(all(a["cells"][f"nano|nvlink|{L}"]["partial_boot"] for L in S.LENGTHS))

    def test_no_fit_with_fewer_than_three_cells_and_crosscheck(self):
        _, _, a = self.run_case(gate_invalid=["tcp"])
        self.assertEqual(a["fits"]["nano|tcp"]["status"], "NO_FIT")
        _, _, a = self.run_case()
        x = a["crosscheck_metric_vs_e2e"]["a31|32768"]
        self.assertAlmostEqual(x["metric_diff_ms"], x["decode_e2e_diff_ms"], places=6)      # synthetic: e2e = prefill + transfer + 0.2 s
        self.assertEqual(len(a["crosscheck_metric_vs_e2e"]), 14)

    def test_cross_path_token_mismatch_is_reported(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        plan, raw = write_raw(t.name)
        b = [b for b in plan["boots"] if b["model"] == "nano" and b["path"] == "nvlink"][0]
        p = raw / "boots" / f"{b['boot_id']}.attempt0" / "requests.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        r = [r for r in rows if r["L"] == 4096 and r["k"] == 7][0]
        r["out_sha"] = "different"
        p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        a = A.analyze(raw)
        self.assertEqual(a["xpath_token_mismatch"], ["nano|4096|7"])
        # audit B3: both Nano paths lose the 4096 cell; the fits and derived values use the other six; a31 is untouched
        for pth in S.PATHS:
            self.assertEqual(a["cells"][f"nano|{pth}|4096"]["status"], "TOKEN_MISMATCH")
            self.assertEqual(a["fits"][f"nano|{pth}"]["n_cells"], 6)
        self.assertEqual(a["cells"]["a31|tcp|4096"]["status"], "OK")
        self.assertEqual(a["fits"]["a31|tcp"]["n_cells"], 7)
        self.assertAlmostEqual(a["slope_ratio_a31_over_nano"]["tcp"]["ratio"], 7.75, places=2)

    def test_render_text_runs_on_a_partial_world(self):
        _, _, a = self.run_case(gate_invalid=["tcp"])
        self.assertIn("접는 기준", A.render_text(a))


if __name__ == "__main__":
    unittest.main()
