"""CPU tests of pf_runner.py against a fake SGLang engine (tests/preempt_synth.py): client stream / retraction counter, replay + drain abort, boot facts and checks,
boot retry rules, freq / ladder / forced-retraction boots end to end (files, env switches, argv), job-level refusals.  No GPU, no SGLang."""
import copy
import gzip
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "tests"))
import preempt_synth as SY  # noqa: E402
import pf_analyze as PA  # noqa: E402
import pf_runner as R  # noqa: E402
import pf_spec as S  # noqa: E402
import pf_trace as T  # noqa: E402


def fast_sleep(s):
    time.sleep(min(s, 0.01))


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.port0 = S.PORT
        sha, _ = SY.make_trace(self.root / "t.jsonl")
        rows = T.load_trace(self.root / "t.jsonl", sha, 1200)
        sp = T.spread(rows)
        self.trace = (sp, T.trace_stats(sp))
        self.created = []
        self.patches = [mock.patch.object(S, "CELL_S", 2.0), mock.patch.object(S, "DRAIN_S", 2.0), mock.patch.object(S, "LADDER_CELL_S", 2.0),
                        mock.patch.object(S, "SAT_BIN_S", 0.25), mock.patch.object(S, "SAT_MIN_BINS", 3), mock.patch.object(S, "IDLE_LENGTHS", (1024, 4096)),
                        mock.patch.object(S, "IDLE_REPS", {1024: 2, 4096: 1}), mock.patch.object(S, "RT_OUT", 200)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        S.PORT = self.port0
        self.tmp.cleanup()

    def ctx(self, **spawn_kw):
        base_env = {"PATH": "/bin", "SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "3", "HF_TOKEN": "secret", "PDMUX_X": "1"}
        return R.PFCtx("python", "/variant", str(self.root / "cache"), base_env=base_env, spawn=SY.make_spawn(self.created, **spawn_kw), run_cmd=SY.fake_run_cmd,
                       sleep=fast_sleep, engine_tree=False)

    def boot(self, boot_id, **kw):
        b = copy.deepcopy(next(b for b in S.make_plan()["boots"] if b["boot_id"] == boot_id))
        b.update(kw)
        return b

    def job(self, rates=None):
        return {"trace": self.trace, "out": self.root / "raw", "rates": rates or {0.6: 4.0, 0.9: 6.0, 1.2: 8.0}, "reboots": 0}


class ClientTest(Base):
    def test_stream_chunks_and_retraction_counter(self):
        eng = SY.FakeEngine(self.root / "e.log", force_interval=4, pause_s=0.05)
        eng.start()
        try:
            c = R.PFClient()
            body = {"input_ids": [1, 2, 3], "sampling_params": {"temperature": 0, "max_new_tokens": 12, "ignore_eos": True}, "rid": "b.L5.meas0.7"}
            d = c.stream_ts(eng.port, body, keep_ids=True)
            self.assertIsNone(d["error"])
            self.assertEqual(len(d["chunks"]), 12)
            self.assertEqual([n for _, n in d["chunks"]], list(range(1, 13)))
            self.assertEqual(d["retr"], 2)                                        # tokens 4 and 8 (12 is the last, not retracted)
            self.assertEqual(d["finish"], "length")
            self.assertEqual(len(d["out_ids"]), 12)
            self.assertTrue(eng.bodies[0]["stream"])
            self.assertEqual(eng.bodies[0]["rid"], "b.L5.meas0.7")
            rec = R.request_record({"request_id": "x", "input_len": 3, "output_len": 12, "arrival_s": 0.0}, "b.L5.meas0.7", d)
            self.assertEqual(rec["total_retractions"], 2)
            self.assertEqual(rec["n_tokens"], 12)
            gaps = sorted((b[0] - a[0]) for a, b in zip(rec["chunks_ms"], rec["chunks_ms"][1:]))
            self.assertGreater(gaps[-1], 45.0)                                     # the 50 ms pause is visible in the stamps
        finally:
            eng.stop()

    def test_error_is_recorded_not_raised(self):
        d = R.PFClient().stream_ts(1, {"input_ids": [1], "sampling_params": {}}, timeout=1)
        self.assertIsNotNone(d["error"])


class ReplayTest(Base):
    def reqs(self, n, out=6, gap=0.05):
        return [{"request_id": f"q{i}", "arrival_s": i * gap, "input_len": 5, "output_len": out, "input_ids": [1, 2, 3, 4, 5],
                 "sampling_params": {"temperature": 0, "max_new_tokens": out, "ignore_eos": True}} for i in range(n)]

    def test_replay_sends_on_schedule_and_records_everything(self):
        eng = SY.FakeEngine(self.root / "e.log")
        eng.start()
        try:
            S.PORT = eng.port
            ctx = R.PFCtx("python", "/v", "/c", sleep=fast_sleep, engine_tree=False)
            rp = R.replay(ctx, self.reqs(10), "tag", 1.0, 2.0)
            self.assertEqual(len(rp["records"]), 10)
            self.assertEqual(rp["aborted"], 0)
            for i, r in enumerate(rp["records"]):
                self.assertIsNone(r["error"])
                self.assertEqual(r["n_tokens"], 6)
                self.assertGreaterEqual(r["t_send_ns"], rp["t_start_ns"] + int(i * 0.05 * 1e9) - 1_000_000)
                self.assertEqual(r["rid"], f"tag.q{i}")
        finally:
            eng.stop()

    def test_outstanding_requests_are_aborted_and_counted_at_drain(self):
        eng = SY.FakeEngine(self.root / "e.log", cap=1, tok_s=0.05)
        eng.start()
        try:
            S.PORT = eng.port
            ctx = R.PFCtx("python", "/v", "/c", sleep=fast_sleep, engine_tree=False)
            rp = R.replay(ctx, self.reqs(6, out=20, gap=0.0), "tag", 0.3, 0.5)
            self.assertGreater(rp["aborted"], 0)
            self.assertEqual(sum(1 for r in rp["records"] if r.get("aborted_at_drain")), rp["aborted"])
            self.assertEqual(rp["unjoined"], 0)
            self.assertTrue(all(r["t_send_ns"] is not None for r in rp["records"]))
        finally:
            eng.stop()


class FactsTest(unittest.TestCase):
    def facts(self, **kw):
        t = SY.BOOT_LOG.format(dr="False", pool=1_000_000, ctx=131072)
        for a, b in kw.items():
            t = t.replace(a, b)
        return R.boot_facts(t)

    def boot(self, radix=True):
        return {"radix": radix}

    def test_good_boot(self):
        f = self.facts()
        self.assertEqual((f["max_total_num_tokens"], f["context_len"], f["chunked_prefill_size"], f["max_running_requests"]), (1_000_000, 131072, 8192, 45))
        self.assertTrue(f["cuda_graph_captured"])
        self.assertEqual(f["disable_radix_cache"], "False")
        self.assertEqual(R.check_facts(self.boot(True), f), [])

    def test_context_mismatch(self):
        f = R.boot_facts(SY.BOOT_LOG.format(dr="False", pool=1_000_000, ctx=65536))
        self.assertTrue(any("context_len" in x for x in R.check_facts(self.boot(), f)))

    def test_no_cuda_graph(self):
        f = self.facts(**{"Capture cuda graph end. Time elapsed: 5.0 s\n": ""})
        self.assertTrue(any("cuda graph" in x for x in R.check_facts(self.boot(), f)))

    def test_radix_contradiction(self):
        self.assertTrue(any("disable_radix_cache" in x for x in R.check_facts(self.boot(False), self.facts())))
        self.assertTrue(any("disable_radix_cache" in x for x in R.check_facts(self.boot(True), R.boot_facts(SY.BOOT_LOG.format(dr="True", pool=1, ctx=131072)))))

    def test_missing_pool_and_ready(self):
        f = R.boot_facts("nothing\n")
        bad = R.check_facts(self.boot(), f)
        self.assertTrue(any("ready" in x for x in bad) and any("max_total_num_tokens" in x for x in bad))

    def test_clock_offset(self):
        line = f"[{SY.utc_stamp(1_000_000.0)}] Decode batch, #running-req: 1, #queue-req: 0,\n"
        self.assertAlmostEqual(R.log_clock_offset(line, 1_000_005.0), 5.0, places=2)
        self.assertIsNone(R.log_clock_offset("none\n", 1.0))

    def test_fingerprint_from_stamp(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "sglang/srt/managers"
            p.mkdir(parents=True)
            (p / "scheduler.py").write_text("x")
            fp = R.fingerprint_from_stamp({"engine_tree": "pristine", "engine_tree_root": t, "engine_tree_manifest_sha256": "abc"})
            self.assertEqual(fp["manifest_sha256"], "abc")
            self.assertEqual(len(fp["key_files"]["sglang/srt/managers/scheduler.py"]), 64)
            self.assertIsNone(fp["key_files"]["sglang/srt/mem_cache/memory_pool.py"])


class FreqBootTest(Base):
    def test_freq_boot_end_to_end(self):
        b = self.boot("PF_n_on_b0")
        b["program"] = [{"kind": "warm"}, {"kind": "idle"}, {"kind": "cell", "frac": 0.6, "seed": 1}, {"kind": "cell", "frac": 1.2, "seed": 2}]
        ctx = self.ctx()
        res = R.run_boot(ctx, b, self.root / "raw", self.job())
        self.assertEqual(res["status"], "done", res)
        bd = self.root / "raw" / "boots" / "PF_n_on_b0.attempt0"
        for f in ("boot.json", "warm.json", "idle.json", "result.json", "server.log", "clk_snapshots.json"):
            self.assertTrue((bd / f).exists(), f)
        boot = json.loads((bd / "boot.json").read_text())
        self.assertIn("--enable-metrics", boot["argv"])
        self.assertEqual(boot["env_forced"], {})                                    # base env carried the switches; the frequency boot dropped them
        self.assertEqual(boot["facts"]["max_total_num_tokens"], 4_000_000)
        # the spawned server env: switches absent, secrets absent, log stamps UTC
        env = self.created[0][2]
        for k in ("SGLANG_TEST_RETRACT", "SGLANG_TEST_RETRACT_INTERVAL", "HF_TOKEN", "PDMUX_X"):
            self.assertNotIn(k, env)
        self.assertEqual(env["TZ"], "UTC")
        for cid, rate, seed in (("f0.6_s1", 4.0, 1), ("f1.2_s2", 8.0, 2)):
            meta = json.loads((bd / "cells" / cid / "cell.json").read_text())
            self.assertEqual((meta["rate"], meta["seed"], meta["config"]), (rate, seed, "n_on"))
            self.assertGreater(meta["n_requests"], 3)
            self.assertIn("sglang:num_retracted_requests_total", meta["metrics1"]["metrics"])
            recs = PA.read_jsonl_gz(bd / "cells" / cid / "requests.jsonl.gz")
            self.assertEqual(len(recs), meta["n_requests"])
            self.assertTrue(all(r["error"] is None and r["n_tokens"] == r["output_len"] for r in recs))
            self.assertTrue(all(r["rid"].startswith(f"PF_n_on_b0.{cid}.") for r in recs))
        self.assertTrue(json.loads((bd / "cells" / "f0.6_s1" / "cell.json").read_text())["flush"]["ok"])
        # the same (frac, seed) cell replays the same trace in another config: hash equality is by construction of (seed, rate)
        m1 = json.loads((bd / "cells" / "f0.6_s1" / "cell.json").read_text())
        win = T.select_window(self.trace[0], 1, 4.0, self.trace[1], 2.0)
        self.assertEqual(m1["trace_hash"], win["trace_hash"])

    def test_analysis_of_a_freq_boot(self):
        b = self.boot("PF_n_on_b0")
        b["program"] = [{"kind": "warm"}, {"kind": "idle"}, {"kind": "cell", "frac": 0.6, "seed": 1}, {"kind": "cell", "frac": 0.9, "seed": 2}]
        R.run_boot(self.ctx(), b, self.root / "raw", self.job())
        a = PA.analyze(self.root / "raw")
        cells = a["freq"]["cells"]
        self.assertEqual(len(cells), 2)
        for c in cells:
            self.assertEqual(c["n_sent"], c["n_requests"])
            self.assertEqual(c["n_done"], c["n_sent"])
            self.assertEqual((c["retracted_reqs"], c["retractions_total"], c["n_error"], c["n_aborted_at_drain"]), (0, 0, 0, 0))
            self.assertTrue(c["metrics_available"])
            self.assertEqual(c["recomputed_tokens"], 0)
            self.assertEqual(c["admission_wait_s"]["n_matched"], c["n_sent"])
            self.assertAlmostEqual(c["admission_wait_s"]["p50"], 0.0125)
            self.assertEqual(c["input_tokens"], sum(r["input_len"] for r in PA.read_jsonl_gz(self.root / "raw" / "boots" / "PF_n_on_b0.attempt0" / "cells" / f"f{c['frac']}_s{c['seed']}" / "requests.jsonl.gz")))
            self.assertIsNotNone(c["ttft_s"]["p50"])
            self.assertIsNotNone(c["itl_s"]["p95"])
            self.assertIsNotNone(c["aux_slo"])
            self.assertGreater(c["queue"]["n_lines"], 5)
            self.assertEqual(c["mamba_usage"]["max"], 0.05)
            self.assertEqual(c["token_usage"]["max"], 0.1)
        self.assertEqual(a["freq"]["label"]["label"], "판정 불가")             # 1 valid run per cell < 4
        self.assertFalse(a["flags"])

    def test_missing_metrics_makes_the_run_invalid_not_zero(self):
        b = self.boot("PF_n_on_b0")
        b["program"] = [{"kind": "warm"}, {"kind": "cell", "frac": 0.6, "seed": 1}]
        R.run_boot(self.ctx(with_metrics=False), b, self.root / "raw", self.job())
        c = PA.analyze(self.root / "raw")["freq"]["cells"][0]
        self.assertFalse(c["metrics_available"])
        self.assertIsNone(c["recomputed_tokens"])
        self.assertFalse(PA.valid_run(c)[0])

    def test_radix_off_boot_gets_the_flag(self):
        b = self.boot("PF_n_off_b0")
        b["program"] = [{"kind": "warm"}]
        R.run_boot(self.ctx(), b, self.root / "raw", self.job())
        self.assertIn("--disable-radix-cache", self.created[0][1])

    def test_a31_boot_uses_dummy_weights_arguments(self):
        b = self.boot("PF_a31_on_b0")
        b["program"] = [{"kind": "warm"}]
        R.run_boot(self.ctx(), b, self.root / "raw", self.job())
        self.assertIn("dummy", self.created[0][1])
        self.assertIn("/variant", self.created[0][1])


class RetryRulesTest(Base):
    def b(self):
        b = self.boot("PF_n_on_b0")
        b["program"] = [{"kind": "warm"}, {"kind": "cell", "frac": 0.6, "seed": 1}, {"kind": "cell", "frac": 0.9, "seed": 1}]
        return b

    def test_failed_boot_is_redone_once_on_a_fresh_server(self):
        job = self.job()
        res = R.run_boot(self.ctx(fail_boots=1), self.b(), self.root / "raw", job)
        self.assertEqual(res["status"], "done")
        self.assertEqual([a["status"] for a in res["attempts"]], ["BOOT_FAIL", "OK"])
        self.assertEqual(job["reboots"], 1)
        self.assertTrue((self.root / "raw" / "boots" / "PF_n_on_b0.attempt0").exists() and (self.root / "raw" / "boots" / "PF_n_on_b0.attempt1").exists())

    def test_two_failures_end_the_boot(self):
        res = R.run_boot(self.ctx(fail_boots=2), self.b(), self.root / "raw", self.job())
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(len(res["attempts"]), S.MAX_ATTEMPTS)

    def test_job_wide_reboot_budget(self):
        job = self.job()
        job["reboots"] = S.MAX_REBOOTS_TOTAL
        res = R.run_boot(self.ctx(fail_boots=1), self.b(), self.root / "raw", job)
        self.assertEqual(res["status"], "FAILED")
        self.assertEqual(len(res["attempts"]), 1)

    def test_invalid_boot_is_never_retried(self):
        res = R.run_boot(self.ctx(ctx_len=65536), self.b(), self.root / "raw", self.job())
        self.assertEqual((res["status"], len(res["attempts"])), ("FAILED", 1))
        self.assertEqual(res["attempts"][0]["status"], "BOOT_INVALID")
        self.assertIn("context_len", res["attempts"][0]["reason"])
        res = R.run_boot(self.ctx(no_graph=True), self.b(), self.root / "raw2", self.job())
        self.assertEqual(res["attempts"][0]["status"], "BOOT_INVALID")

    def test_death_after_measured_cells_keeps_them_and_does_not_retry(self):
        procs = []
        real_spawn = SY.make_spawn(self.created)

        def spawn(*a):
            p = real_spawn(*a)
            procs.append(p)
            return p
        ctx = self.ctx()
        ctx.spawn = spawn
        orig = R.run_cell

        def run_cell_then_die(*a, **k):
            m = orig(*a, **k)
            procs[-1].kill()
            return m
        with mock.patch.object(R, "run_cell", run_cell_then_die):
            res = R.run_boot(ctx, self.b(), self.root / "raw", self.job())
        self.assertEqual(res["status"], "INCOMPLETE")
        self.assertEqual(len(res["attempts"]), 1)
        self.assertEqual(res["attempts"][0]["status"], "DEAD")
        self.assertEqual(res["attempts"][0]["n_measured"], 1)
        self.assertEqual([c for c in (self.root / "raw" / "boots" / "PF_n_on_b0.attempt0" / "cells").iterdir()].__len__(), 1)

    def test_clock_mismatch_is_invalid(self):
        ctx = self.ctx()
        ctx.wall = lambda: time.time() + 3600
        res = R.run_boot(ctx, self.b(), self.root / "raw", self.job())
        self.assertEqual(res["attempts"][0]["status"], "BOOT_INVALID")
        self.assertIn("CLOCK_MISMATCH", res["attempts"][0]["reason"])


class LadderTest(Base):
    def run_ladder(self, cap, rates):
        with mock.patch.object(S, "LADDER_BASE", rates[0]), mock.patch.object(S, "LADDER_FACTOR", rates[1] / rates[0]), mock.patch.object(S, "LADDER_N", len(rates)):
            b = self.boot("PF_ladder")
            b["program"] = [{"kind": "warm"}, {"kind": "idle"}, {"kind": "ladder"}]
            job = self.job()
            res = R.run_boot(self.ctx(cap=cap, tok_s=0.005), b, self.root / "raw", job)
        return res, json.loads((self.root / "raw" / "LADDER_RESULT.json").read_text())

    def test_saturating_rung_is_found_and_ladder_stops(self):
        res, lr = self.run_ladder(1, [2.0, 16.0, 128.0, 1024.0][:3])
        self.assertEqual(res["status"], "done")
        self.assertEqual(lr["status"], "OK")
        self.assertIn(lr["lambda_sat"], (16.0, 128.0))
        self.assertFalse(lr["rungs"][0]["saturation"]["saturated"])
        self.assertTrue(lr["rungs"][-1]["saturation"]["saturated"])
        self.assertEqual(lr["lambda_sat"], lr["rungs"][-1]["rate"])                 # stopped at the first saturated rung
        self.assertTrue(all(not r["saturation"]["saturated"] for r in lr["rungs"][:-1]))

    def test_no_saturation_when_the_server_never_queues(self):
        res, lr = self.run_ladder(1000, [2.0, 4.0, 8.0])
        self.assertEqual(lr["status"], "NO_SATURATION")
        self.assertIsNone(lr["lambda_sat"])
        self.assertEqual(len(lr["rungs"]), 3)


class RetractBootTest(Base):
    def rt_boot(self, boot_id, lengths):
        b = self.boot(boot_id)
        b["program"] = [{"kind": "warm"}] + [{"kind": "rt_len", "L": L, "interval": b["retract_interval"]} for L in lengths]
        return b

    def test_forced_boot_sets_switch_and_records_retractions(self):
        b = self.rt_boot("PF_rt_on_forced0", (1024, 4096))
        res = R.run_boot(self.ctx(pause_s=0.3), b, self.root / "raw", self.job())
        self.assertEqual(res["status"], "done", res)
        env = self.created[0][2]
        self.assertEqual((env["SGLANG_TEST_RETRACT"], env["SGLANG_TEST_RETRACT_INTERVAL"]), ("1", "64"))
        bd = self.root / "raw" / "boots" / "PF_rt_on_forced0.attempt0"
        self.assertEqual(json.loads((bd / "boot.json").read_text())["env_forced"], {"SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "64"})
        a = PA.rt_boot_analysis(bd)
        for L in (1024, 4096):
            v = a["lengths"][L]
            self.assertEqual(v["conc"], 8)
            self.assertEqual([p["kind"] for p in v["passes"]], ["warm", "meas", "meas"])
            for p in v["passes"]:
                self.assertEqual(p["n_req"], 8)
                self.assertEqual(p["retracted_reqs"], 1)
                self.assertEqual(p["retractions_total"], 3)                         # tokens 64, 128, 192 of 200
                self.assertEqual(p["metrics_delta"]["sglang:num_retracted_requests_total"], 3.0)
                self.assertEqual(p["n_windows"], 3)
                self.assertTrue(all(0.3 <= g < 0.6 for g in p["recompute_gap_s"]), p["recompute_gap_s"])
                self.assertEqual(p["overlap_frac"], 0.0)
                self.assertEqual(p["event_source"], "retracted_reqs")
            self.assertEqual(v["n_gaps"], 6)
            self.assertAlmostEqual(v["recompute_gap_median_s"], 0.31, delta=0.1)
            self.assertEqual(v["overlap_frac"], 0.0)
            self.assertEqual(len(v["passes"][1]["out_ids_first"]["rt%d_7" % L]), 128)
        # rev1 decision 2: every pass (warm + 2 meas) of every length starts from a flushed cache
        raw = json.loads((bd / "rt" / "L1024.json").read_text())
        self.assertEqual([p["flush"]["ok"] for p in raw["passes"]], [True, True, True])

    def test_control_boot_has_no_switch_and_zero_retractions_and_ids_match(self):
        bf = self.rt_boot("PF_rt_on_forced0", (1024,))
        bc = self.rt_boot("PF_rt_on_control0", (1024,))
        self.assertIsNone(bc["retract_interval"])
        R.run_boot(self.ctx(pause_s=0.05), bf, self.root / "raw", self.job())
        R.run_boot(self.ctx(), bc, self.root / "raw", self.job())
        self.assertNotIn("SGLANG_TEST_RETRACT", self.created[1][2])
        af = PA.rt_boot_analysis(self.root / "raw" / "boots" / "PF_rt_on_forced0.attempt0")
        ac = PA.rt_boot_analysis(self.root / "raw" / "boots" / "PF_rt_on_control0.attempt0")
        self.assertTrue(all(p["retractions_total"] == 0 and p["n_windows"] == 0 for p in ac["lengths"][1024]["passes"]))
        cmp_ = PA.rt_id_compare(af, ac)[1024]
        self.assertEqual(cmp_["retracted"], {"differ": 0, "of": 2})                   # 2 measured passes x the one retracted request
        self.assertEqual(cmp_["not_retracted"], {"differ": 0, "of": 14})
        self.assertEqual(cmp_["control_pass_to_pass"], {"differ": 0, "of": 8})

    def test_job_level_analysis_of_retraction_boots(self):
        R.run_boot(self.ctx(pause_s=0.3), self.rt_boot("PF_rt_on_forced0", (1024,)), self.root / "raw", self.job())
        R.run_boot(self.ctx(), self.rt_boot("PF_rt_on_control0", (1024,)), self.root / "raw", self.job())
        xfer = self.root / "xfer.json"
        xfer.write_text(json.dumps({"cells": {"nano|tcp|1024": {"rep_ms": 130.0}, "nano|nvlink|1024": {"rep_ms": 8.0}}}))
        a = PA.analyze(self.root / "raw", str(xfer))
        v = a["retract"]["on|interval=64"]["lengths"]["1024"]
        self.assertEqual((v["n_boots"], v["n_gaps"], v["retractions_client"], v["retractions_metric"]), (1, 6, 6, 6))
        self.assertAlmostEqual(v["median_s"], 0.31, delta=0.1)
        self.assertEqual(v["conc"], 8)
        self.assertEqual(a["retract"]["on|interval=None"]["lengths"]["1024"]["n_gaps"], 0)
        self.assertEqual(a["retract"]["on|ids_forced_vs_control"][1024]["retracted"], {"differ": 0, "of": 2})
        row = a["transfer_ratio"][0]
        self.assertEqual((row["radix"], row["L"]), ("on", 1024))
        self.assertAlmostEqual(row["tcp"]["ratio"], 0.130 / v["median_s"])
        self.assertFalse(row["tcp"]["extrapolated"])

    def test_followup_boots_follow_the_overlap_rule(self):
        plan = S.make_plan()["boots"]
        results = {b["boot_id"]: {"status": "done", "attempts": [{"attempt": 0}]} for b in plan if b["stage"] == "retract"}
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: [16384, 4096]):
            extra = R.followup_boots(plan, results, self.root)
        self.assertEqual(len(extra), 2 * S.RT_BOOTS_PER_RADIX)
        self.assertTrue(all(b["retract_interval"] == 128 and b["lengths"] == [4096, 16384] for b in extra))
        self.assertEqual({b["config"] for b in extra}, {"n_on", "n_off"})
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: []):
            self.assertEqual(R.followup_boots(plan, results, self.root), [])
        results["PF_rt_on_forced0"]["status"] = "FAILED"
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: [4096]):
            self.assertEqual({b["config"] for b in R.followup_boots(plan, results, self.root)}, {"n_off"})

    def test_followup_boot_runs_only_its_lengths(self):
        b = self.rt_boot("PF_rt_on_forced0", (1024, 4096))
        b["lengths"] = [4096]
        b["retract_interval"] = 128
        R.run_boot(self.ctx(), b, self.root / "raw", self.job())
        files = sorted(p.name for p in (self.root / "raw" / "boots" / "PF_rt_on_forced0.attempt0" / "rt").glob("L*.json"))
        self.assertEqual(files, ["L4096.json"])
        self.assertEqual(self.created[0][2]["SGLANG_TEST_RETRACT_INTERVAL"], "128")

    def test_concurrency_fallback_and_does_not_fit(self):
        b = self.rt_boot("PF_rt_on_forced0", (126976,))
        R.run_boot(self.ctx(pool=1_000_000), b, self.root / "raw", self.job())
        d = json.loads((self.root / "raw" / "boots" / "PF_rt_on_forced0.attempt0" / "rt" / "L126976.json").read_text())
        self.assertEqual((d["conc"], d["conc_fallback"]), (4, True))
        self.assertEqual(len(PA.read_jsonl_gz(self.root / "raw" / "boots" / "PF_rt_on_forced0.attempt0" / "rt" / "L126976_meas0.jsonl.gz")), 4)
        R.run_boot(self.ctx(pool=300_000), b, self.root / "raw2", self.job())
        d = json.loads((self.root / "raw2" / "boots" / "PF_rt_on_forced0.attempt0" / "rt" / "L126976.json").read_text())
        self.assertEqual(d["skipped"], "DOES_NOT_FIT")


class JobLevelTest(Base):
    def test_bad_plan_aborts(self):
        plan = S.make_plan()
        plan["boots"][0]["boot_id"] = plan["boots"][1]["boot_id"]
        with self.assertRaises(R.JobAbort) as cm:
            R.run_job(self.ctx(), plan, self.root / "raw", self.trace)
        self.assertEqual(cm.exception.status, "ABORT_PLAN")

    def test_bad_selection_aborts(self):
        with self.assertRaises(R.JobAbort) as cm:
            R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, stages=["retract"], configs=["a31_on"])
        self.assertEqual(cm.exception.status, "ABORT_SELECTION")

    def test_non_empty_raw_is_refused(self):
        (self.root / "raw" / "boots" / "x").mkdir(parents=True)
        with self.assertRaises(R.JobAbort) as cm:
            R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, stages=["ladder"], configs=["n_on"])
        self.assertEqual(cm.exception.status, "ABORT_RAW_NOT_EMPTY")

    def test_freq_without_lambda_is_not_run(self):
        res = R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, stages=["freq"], configs=["n_on"])
        self.assertTrue(all(r["status"] == "NOT_RUN" for r in res))
        self.assertEqual(self.created, [])
        self.assertEqual(R.exit_code(res), R.EXIT_BOOT_FAIL)

    def test_window_past_the_trace_aborts_before_any_boot(self):
        with self.assertRaises(R.JobAbort) as cm:
            R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, lambda_sat=1e4, stages=["freq"], configs=["n_on"])
        self.assertEqual(cm.exception.status, "ABORT_WINDOW")
        self.assertEqual(self.created, [])

    def test_ladder_job_writes_result_and_run_done(self):
        with mock.patch.object(S, "LADDER_BASE", 2.0), mock.patch.object(S, "LADDER_FACTOR", 8.0), mock.patch.object(S, "LADDER_N", 3):
            res = R.run_job(self.ctx(cap=1, tok_s=0.005), S.make_plan(), self.root / "raw", self.trace, stages=["ladder"], configs=["n_on"])
        self.assertEqual([r["status"] for r in res], ["done"])
        out = self.root / "raw"
        self.assertTrue((out / "LADDER_RESULT.json").exists() and (out / "RUN_DONE.json").exists() and (out / "env.json").exists() and (out / "nvidia_smi_q.txt").exists())
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual(done["selection"], {"stages": ["ladder"], "configs": ["n_on"]})
        env = json.loads((out / "env.json").read_text())
        self.assertIn("hostname", env)
        self.assertNotIn("HF_TOKEN", json.dumps(env))
        a = PA.analyze(out)                                                          # ladder rungs never enter the frequency cells / label (stage filter of the analysis)
        self.assertEqual(a["freq"]["cells"], [])
        self.assertIsNone(a["freq"]["label"])
        self.assertEqual(a["ladder"]["status"], "OK")
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(PA.main([str(out), "--out", str(self.root / "an.json")]), 0)
        self.assertTrue((self.root / "an.json").exists())

    def test_exit_codes(self):
        self.assertEqual(R.exit_code([{"status": "done"}]), 0)
        self.assertEqual(R.exit_code([{"status": "done"}, {"status": "INCOMPLETE"}]), R.EXIT_BOOT_FAIL)


class MainTest(Base):
    def test_trace_sha_mismatch_aborts(self):
        rc = R.main(["run", "--out", str(self.root / "o"), "--py", "python", "--cache-root", str(self.root / "c"), "--trace", str(self.root / "t.jsonl"), "--stages", "ladder",
                     "--configs", "n_on"])
        self.assertEqual(rc, R.EXIT_ABORT)

    def test_freq_without_ladder_needs_lambda(self):
        rc = R.main(["run", "--out", str(self.root / "o"), "--py", "python", "--cache-root", str(self.root / "c"), "--trace", str(self.root / "t.jsonl"), "--stages", "freq",
                     "--configs", "n_on"])
        self.assertEqual(rc, R.EXIT_SETUP)

    def test_plan_command_prints_selection(self):
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = R.main(["plan", "--stages", "retract", "--configs", "n_on"])
        d = json.loads(buf.getvalue())
        self.assertEqual((rc, d["problems"], d["boots"]), (0, [], 3))


if __name__ == "__main__":
    unittest.main()
