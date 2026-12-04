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
            self.assertIn("sglang:num_running_reqs", meta["metrics1"]["metrics"])
            self.assertNotIn("sglang:num_retracted_requests_total", meta["metrics1"]["metrics"])      # lazy Counter child: no retraction yet -> no value line (audit r1 B1)
            recs = PA.read_jsonl_gz(bd / "cells" / cid / "requests.jsonl.gz")
            self.assertEqual(len(recs), meta["n_requests"])
            self.assertTrue(all(r["error"] is None and r["n_tokens"] == r["output_len"] for r in recs))
            self.assertTrue(all(r["rid"].startswith(f"PF_n_on_b0.{cid}.") for r in recs))
        self.assertTrue(json.loads((bd / "cells" / "f0.6_s1" / "cell.json").read_text())["flush"]["ok"])
        eng = self.created[0][3]                                                    # audit r1 m7: the SERVER saw one flush per cell, each before that cell's first request
        self.assertEqual(eng.flushes, 2)
        import re
        kinds = ["flush" if e[0] == "flush" else re.search(r"\.(f[\d.]+_s\d)\.", e[1]).group(1) for e in eng.events if e[0] == "flush" or re.search(r"\.f[\d.]+_s\d\.", e[1])]
        self.assertEqual(kinds[0], "flush")
        self.assertEqual(kinds[kinds.index("flush", 1) + 1], "f1.2_s2")                 # the second flush directly precedes the second cell's first request
        self.assertNotIn("f1.2_s2", kinds[:kinds.index("flush", 1)])
        self.assertEqual(kinds.count("flush"), 2)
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


class FlushTest(Base):
    """Audit r1 M4: /flush_cache is retried and a failure makes the cell invalid (a 400 means requests were pending)."""

    def eng_ctx(self, **kw):
        eng = SY.FakeEngine(self.root / "e.log", **kw)
        eng.start()
        S.PORT = eng.port
        return eng, R.PFCtx("python", "/v", "/c", sleep=fast_sleep, engine_tree=False)

    def test_flush_is_retried_until_it_answers_200(self):
        eng, ctx = self.eng_ctx(flush_fail_n=2)
        try:
            r = R.flush_cache(ctx)
            self.assertEqual((r["ok"], r["status"], r["tries"]), (True, 200, 3))
            self.assertEqual(sum(1 for e in eng.events if e[0] == "flush"), 3)
        finally:
            eng.stop()

    def test_flush_that_never_succeeds_is_reported_not_ok(self):
        eng, ctx = self.eng_ctx(flush_fail_n=99)
        try:
            r = R.flush_cache(ctx)
            self.assertEqual((r["ok"], r["status"], r["tries"]), (False, 400, S.FLUSH_TRIES))
        finally:
            eng.stop()

    def test_unreachable_server_is_not_ok(self):
        ctx = R.PFCtx("python", "/v", "/c", sleep=fast_sleep, engine_tree=False)
        S.PORT = 1
        r = R.flush_cache(ctx)
        self.assertFalse(r["ok"])
        self.assertIn("error", r)

    def test_a_cell_whose_flush_failed_is_invalid_in_the_analysis(self):
        b = self.boot("PF_n_on_b0")
        b["program"] = [{"kind": "warm"}, {"kind": "cell", "frac": 0.6, "seed": 1}]
        R.run_boot(self.ctx(flush_fail_n=99), b, self.root / "raw", self.job())
        c = PA.analyze(self.root / "raw")["freq"]["cells"][0]
        self.assertFalse(c["flush_ok"])
        ok, why = PA.valid_run(c)
        self.assertFalse(ok)
        self.assertTrue(any("flush" in w for w in why))


class BootFactsContextTest(Base):
    def test_context_len_absent_from_the_boot_log_is_boot_invalid(self):
        """Audit r1 m6: no context_len line -> the 131,072 / zero-exclusion claim is unverified -> BOOT_INVALID (never retried)."""
        b = self.boot("PF_n_on_b0")
        b["program"] = [{"kind": "warm"}]
        res = R.run_boot(self.ctx(no_ctx_line=True), b, self.root / "raw", self.job())
        self.assertEqual((res["status"], len(res["attempts"])), ("FAILED", 1))
        self.assertEqual(res["attempts"][0]["status"], "BOOT_INVALID")
        self.assertIn("context_len", res["attempts"][0]["reason"])

    def test_check_facts_unit(self):
        f = R.boot_facts(SY.BOOT_LOG.format(dr="False", pool=1_000_000, ctx=131072).replace(", context_len=131072", ""))
        self.assertIsNone(f.get("context_len"))
        self.assertTrue(any("context_len" in x for x in R.check_facts({"radix": True}, f)))


class ZeroRetractionEndToEndTest(Base):
    """Audit r1 B1: a world with ZERO retractions (lazy counters never appear) must end in the label 접음, not in 판정 불가."""

    def run_freq(self, **spawn_kw):
        cells = [{"kind": "cell", "frac": f, "seed": s} for f in (0.6, 0.9, 1.2) for s in (1, 2)]
        for i in range(2):
            b = self.boot("PF_n_on_b0")
            b["boot_id"] = f"PF_n_on_b{i}"
            b["program"] = [{"kind": "warm"}] + cells
            R.run_boot(self.ctx(**spawn_kw), b, self.root / "raw", self.job())
        return PA.analyze(self.root / "raw")

    def test_zero_retraction_world_folds(self):
        fake_sat = {"status": "OK", "saturated": True, "n_runs": 4}            # M3 has its own tests; here the 1.2 cell is taken as located
        with mock.patch.object(PA, "sat12_of", lambda pooled: fake_sat):
            a = self.run_freq()
        lab = a["freq"]["label"]
        self.assertEqual(lab["label"], "접음", lab)
        for f in ("0.6", "0.9"):
            c = lab["cells"][f]
            self.assertEqual((c["n_runs"], c["retracted"], c["retracted_hi"], c["recomputed_tokens"], c["n_invalid"]), (4, 0, 0, 0, 0))
            self.assertGreater(c["requests"], 20)
        for c in a["freq"]["cells"]:
            self.assertFalse(c["retract_counter_present"])
            self.assertTrue(c["metrics_available"] and c["flush_ok"])

    def test_the_old_eager_counter_fake_gives_the_same_label(self):
        """the old fake exposed the counters at 0 from the first scrape; both worlds must agree on the label"""
        with mock.patch.object(PA, "sat12_of", lambda pooled: {"status": "OK", "saturated": True, "n_runs": 4}):
            a = self.run_freq(eager_counters=True)
        self.assertEqual(a["freq"]["label"]["label"], "접음")
        self.assertTrue(all(c["retract_counter_present"] for c in a["freq"]["cells"]))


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

    def test_flush_precedes_every_pass_and_is_received_by_the_server(self):
        """Audit r1 m7: the recorded flush.ok alone proves nothing (a run that skips the call and writes ok=True passes it).  The FAKE ENGINE counts the calls and the order:
        every pass (warm + 2 meas) of every length starts with exactly one flush, before any of its requests."""
        b = self.rt_boot("PF_rt_on_forced0", (1024, 4096))
        R.run_boot(self.ctx(pause_s=0.05), b, self.root / "raw", self.job())
        ev = self.created[0][3].events
        segs, cur = [], None
        for kind, v in ev:
            if kind == "flush":
                cur = []
                segs.append(cur)
            elif cur is not None and ".L" in v:
                cur.append(v)
        self.assertEqual(len(segs), 2 * 3)                                          # 2 lengths x (1 warm + 2 meas)
        for seg in segs:
            self.assertEqual(len(seg), 8)                                           # the 8 requests of ONE pass
            self.assertEqual(len({r.rsplit(".", 1)[0] for r in seg}), 1)            # all of one (length, pass) tag
        self.assertEqual(len({seg[0].rsplit(".", 1)[0] for seg in segs}), 6)        # six different passes
        self.assertTrue(all(e[0] == "flush" or e[0] == "req" for e in ev))
        self.assertEqual(self.created[0][3].flushes, 6)

    def test_forced_pass_without_any_log_event_is_invalid(self):
        """Audit r1 m2: the switch ran but the log shows no `#retracted_reqs: N>=1` line -> pass invalid, no substitute event definition."""
        b = self.rt_boot("PF_rt_on_forced0", (1024,))
        R.run_boot(self.ctx(pause_s=0.1, silent_force=True), b, self.root / "raw", self.job())
        a = PA.rt_boot_analysis(self.root / "raw" / "boots" / "PF_rt_on_forced0.attempt0")
        v = a["lengths"][1024]
        self.assertTrue(all(not p["valid"] and "zero log retraction events" in " ".join(p["invalid_why"]) for p in v["passes"]))
        self.assertEqual((v["n_gaps"], v["n_invalid_passes"]), (0, 3))
        self.assertTrue(all(p["retractions_total"] == 3 for p in v["passes"]))    # the client counter saw them: the log is what is missing
        full = PA.analyze(self.root / "raw")
        self.assertEqual(full["retract"]["on|interval=64"]["lengths"]["1024"]["n_gaps"], 0)
        self.assertEqual(full["retract"]["on|interval=64"]["lengths"]["1024"]["n_invalid_passes"], 3)

    def test_control_pass_with_zero_events_is_valid(self):
        b = self.rt_boot("PF_rt_on_control0", (1024,))
        R.run_boot(self.ctx(), b, self.root / "raw", self.job())
        a = PA.rt_boot_analysis(self.root / "raw" / "boots" / "PF_rt_on_control0.attempt0")
        self.assertTrue(all(p["valid"] for p in a["lengths"][1024]["passes"]))

    def test_forced_pass_with_a_failed_flush_is_invalid(self):
        b = self.rt_boot("PF_rt_on_forced0", (1024,))
        R.run_boot(self.ctx(pause_s=0.05, flush_fail_n=99), b, self.root / "raw", self.job())
        a = PA.rt_boot_analysis(self.root / "raw" / "boots" / "PF_rt_on_forced0.attempt0")
        self.assertTrue(all((not p["valid"]) and any("flush" in w for w in p["invalid_why"]) for p in a["lengths"][1024]["passes"]))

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
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: [65536, 126976]):
            extra = R.followup_boots(plan, results, self.root)
        self.assertEqual(len(extra), 2 * S.RT_BOOTS_PER_RADIX)
        self.assertTrue(all(b["retract_interval"] == 128 and b["lengths"] == [65536, 126976] for b in extra))
        self.assertEqual({b["config"] for b in extra}, {"n_on", "n_off"})
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: []):
            self.assertEqual(R.followup_boots(plan, results, self.root), [])
        results["PF_rt_on_forced0"]["status"] = "FAILED"
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: [65536]):
            self.assertEqual({b["config"] for b in R.followup_boots(plan, results, self.root)}, {"n_off"})

    def test_followup_outside_the_two_long_lengths_is_recorded_not_run(self):
        """Audit r1 M6: the Job 1 cap counts INTERVAL-128 boots for 64k / 126,976 only; any other tripped length is a 'follow-up needed' record."""
        plan = S.make_plan()["boots"]
        results = {b["boot_id"]: {"status": "done", "attempts": [{"attempt": 0}]} for b in plan if b["stage"] == "retract"}
        deferred = {}
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: [16384, 4096, 65536]):
            extra = R.followup_boots(plan, results, self.root, deferred)
        self.assertTrue(all(b["lengths"] == [65536] for b in extra))
        self.assertEqual(deferred, {"on": [4096, 16384], "off": [4096, 16384]})
        deferred = {}
        with mock.patch.object(PA, "rt_followup_lengths", lambda dirs: [1024, 32768]):
            self.assertEqual(R.followup_boots(plan, results, self.root, deferred), [])                 # nothing runs, both are recorded
        self.assertEqual(deferred, {"on": [1024, 32768], "off": [1024, 32768]})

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

    PROV = {"status": "OK", "sha256": "ab" * 32, "job_name": "pdmux-preempt-ladder-x", "lambda_sat": 1e4}

    def test_window_past_the_trace_aborts_before_any_boot(self):
        with mock.patch.object(S, "LADDER_BASE", 1e4), mock.patch.object(S, "LADDER_N", 2):
            with self.assertRaises(R.JobAbort) as cm:
                R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, lambda_sat=1e4, lambda_source="job2:x", stages=["freq"], configs=["n_on"],
                          lambda_provenance=self.PROV)
        self.assertEqual(cm.exception.status, "ABORT_WINDOW")
        self.assertEqual(self.created, [])

    # ---- audit r1 M2: lambda_sat only as a ladder element with a Job 2 provenance ----
    def test_lambda_outside_the_grid_or_without_provenance_is_refused(self):
        prov = dict(self.PROV, lambda_sat=0.8)
        for kw in (dict(lambda_sat=0.8, lambda_provenance=prov),                                        # 0.8 is not a rung
                   dict(lambda_sat=S.ladder_rates()[3], lambda_provenance=None),                         # no provenance
                   dict(lambda_sat=S.ladder_rates()[3], lambda_provenance=dict(self.PROV, lambda_sat=S.ladder_rates()[4])),   # provenance says another rung
                   dict(lambda_sat=S.ladder_rates()[3], lambda_provenance=dict(self.PROV, lambda_sat=S.ladder_rates()[3], status="NO_SATURATION")),
                   dict(lambda_sat=S.ladder_rates()[3], lambda_provenance=dict(self.PROV, lambda_sat=S.ladder_rates()[3], sha256=""))):
            with self.assertRaises(R.JobAbort) as cm:
                R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, stages=["freq"], configs=["n_on"], **kw)
            self.assertEqual(cm.exception.status, "ABORT_LAMBDA", kw)
        self.assertEqual(self.created, [])

    def test_given_lambda_with_a_ladder_stage_in_the_same_job_is_refused(self):
        lam = S.ladder_rates()[3]
        with self.assertRaises(R.JobAbort) as cm:
            R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, lambda_sat=lam, stages=["ladder", "freq"], configs=["n_on"],
                      lambda_provenance=dict(self.PROV, lambda_sat=lam))
        self.assertEqual(cm.exception.status, "ABORT_LAMBDA")

    def test_provenance_is_recorded_next_to_the_rates(self):
        lam = S.ladder_rates()[0]
        prov = dict(self.PROV, lambda_sat=lam)
        with mock.patch.object(R, "SEEDS_OF", lambda b: []), mock.patch.object(R, "run_boot", lambda *a, **k: {"boot_id": a[1]["boot_id"], "status": "done", "attempts": []}):
            R.run_job(self.ctx(), S.make_plan(), self.root / "raw", self.trace, lambda_sat=lam, lambda_source="job2:x", stages=["freq"], configs=["n_on"], lambda_provenance=prov)
        g = json.loads((self.root / "raw" / "LAMBDA_SAT_GIVEN.json").read_text())
        self.assertEqual((g["lambda_sat"], g["source"], g["provenance"]["job_name"], g["provenance"]["sha256"]), (lam, "job2:x", "pdmux-preempt-ladder-x", "ab" * 32))
        self.assertEqual(g["rates"]["0.6"], round(0.6 * lam, 4))
        done = json.loads((self.root / "raw" / "RUN_DONE.json").read_text())
        self.assertEqual(done["lambda_sat"]["value"], lam)

    def test_main_refuses_a_lambda_without_provenance_file(self):
        with mock.patch.object(R, "load_trace_arg", lambda path: self.trace):
            rc = R.main(["run", "--out", str(self.root / "o"), "--py", "python", "--cache-root", str(self.root / "c"), "--trace", str(self.root / "t.jsonl"), "--stages", "freq",
                         "--configs", "n_on", "--lambda-sat", str(S.ladder_rates()[3])])
        self.assertEqual(rc, R.EXIT_ABORT)
        self.assertEqual(json.loads((self.root / "o" / "JOB_ABORTED.json").read_text())["status"], "ABORT_LAMBDA")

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


class CapsepBootTest(Base):
    """PREREG_PREEMPT_CAPSEP rev0: both arms boot radix OFF with the pinned Mamba slots; the cap-58 arm alone carries --max-running-requests; realized cap / slots are checked."""

    def test_arms_argv_and_facts(self):
        for bid, cap in (("PF_n_off_c174_A", 174), ("PF_n_off_c58_A", 58)):
            b = self.boot(bid)
            b["program"] = [{"kind": "warm"}]
            self.created.clear()
            res = R.run_boot(self.ctx(), b, self.root / "raw", self.job())
            self.assertEqual(res["status"], "done", res)
            argv = self.created[0][1]
            self.assertIn("--disable-radix-cache", argv)
            self.assertEqual(argv[argv.index("--max-mamba-cache-size") + 1], "174")
            self.assertEqual("--max-running-requests" in argv, cap == 58)
            facts = json.loads((self.root / "raw" / "boots" / f"{bid}.attempt0" / "boot.json").read_text())["facts"]
            self.assertEqual((facts["max_running_requests"], facts["max_mamba_cache_size"]), (cap, 174))

    def test_wrong_realized_cap_is_boot_invalid(self):
        f = R.boot_facts(SY.BOOT_LOG.format(dr="True", pool=1_000_000, ctx=131072).replace("max_mamba_cache_size: 136", "max_mamba_cache_size: 174"))
        bad = R.check_facts(self.boot("PF_n_off_c58_A"), f)                 # log says 45, the arm needs 58
        self.assertTrue(any("max_running_requests" in x for x in bad))
        f2 = R.boot_facts(SY.BOOT_LOG.format(dr="True", pool=1_000_000, ctx=131072).replace("max_running_requests=45", "max_running_requests=58"))
        self.assertTrue(any("max_mamba_cache_size" in x for x in R.check_facts(self.boot("PF_n_off_c58_A"), f2)))   # slots 136 != pinned 174
        f3 = R.boot_facts(SY.BOOT_LOG.format(dr="True", pool=1_000_000, ctx=131072).replace("max_running_requests=45", "max_running_requests=58")
                          .replace("max_mamba_cache_size: 136", "max_mamba_cache_size: 174"))
        self.assertEqual(R.check_facts(self.boot("PF_n_off_c58_A"), f3), [])

    def test_two_parts_end_to_end_analysis(self):
        raws = []
        for part in ("A", "B"):
            raw = self.root / f"raw_{part}"
            for b in [b for b in S.make_plan()["boots"] if b["stage"] == "capsep" and b["part"] == part]:
                b = copy.deepcopy(b)
                b["program"] = [{"kind": "warm"}, {"kind": "idle"}, {"kind": "cell", "frac": 0.9, "seed": 1}]
                res = R.run_boot(self.ctx(), b, raw, {**self.job(), "out": raw})
                self.assertEqual(res["status"], "done", res)
            raws.append(raw)
        one = PA.analyze(raws[0])
        self.assertTrue(one["capsep"]["pool_check"]["ok"], one["capsep"]["pool_check"])
        self.assertEqual(one["capsep"]["pool_check"]["caps"], {"PF_n_off_c174_A.attempt0": 174, "PF_n_off_c58_A.attempt0": 58})
        self.assertIsNone(one["freq"]["label"])                                    # no n_on cells: the rev1 label is not computed
        d = PA.analyze_capsep(raws)
        self.assertEqual(d["parts"], ["A", "B"])
        self.assertEqual(d["label"]["label"], "판정 불가")                          # 2 valid runs per (arm, 0.9) and the other fracs absent
        self.assertEqual(len(d["runs"]), 4)
        self.assertTrue(all(v["valid"] for v in d["runs"].values()))
        self.assertEqual(PA.analyze_capsep(raws[:1])["label"]["label"], "판정 불가")  # one part alone never labels


class CapsepAuditR1Test(Base):
    """capsep harness audit r1: B1 (stats window ends at the post-cell scrape), M3 (exactly two Jobs, distinct parts, both arms, cap-174 death label), MINOR 7 (default stages)."""

    def two_parts(self, program=None):
        raws = []
        for part in ("A", "B"):
            raw = self.root / f"raw_{part}"
            for b in [b for b in S.make_plan()["boots"] if b["stage"] == "capsep" and b["part"] == part]:
                b = copy.deepcopy(b)
                b["program"] = program or [{"kind": "warm"}, {"kind": "cell", "frac": 0.9, "seed": 1}]
                R.run_boot(self.ctx(), b, raw, {**self.job(), "out": raw})
            raws.append(raw)
        return raws

    def test_next_cell_load_does_not_enter_the_cell_window(self):
        raw = self.two_parts()[0]
        bd = raw / "boots" / "PF_n_off_c174_A.attempt0"
        meta = json.loads((bd / "cells" / "f0.9_s1" / "cell.json").read_text())
        w1 = meta["metrics1"]["wall_s"]
        self.assertLess(w1 + 1.0, meta["t_load_start_wall"] + meta["cell_s"] + meta["drain_s"] + 5.0)     # the injected line lies inside the old fixed window
        with open(bd / "server.log", "a") as f:                                                       # the "next cell" starts after the scrape with 100 running
            f.write(f"[{SY.utc_stamp(w1 + 1.0)}] Decode batch, #running-req: 100, #full token: 0, full token usage: 0.90, mamba num: 100, mamba usage: 0.5, "
                    "cuda graph: True, gen throughput (token/s): 100.0, #queue-req: 77, \n")
        c = [c for c in PA.analyze(raw)["freq"]["cells"] if c["config"] == "n_off_c174"][0]
        self.assertEqual(c["running"]["n_gt_low_cap"], 0)
        self.assertNotEqual(c["queue"]["max"], 77)
        self.assertLess(c["token_usage"]["max"], 0.9)

    def test_only_exactly_two_distinct_parts_label(self):
        a, b = self.two_parts()
        self.assertEqual(PA.analyze_capsep([a, a])["label"]["label"], "판정 불가")             # part repeated
        self.assertEqual(PA.analyze_capsep([a, b, b])["label"]["label"], "판정 불가")          # third Job
        d = PA.analyze_capsep([a, b])
        self.assertEqual(d["label"]["label"], "판정 불가")                                    # n < 4 (one frac, one seed)
        self.assertNotIn("parts", d["label"]["reason"])

    def test_cap174_death_is_its_own_label(self):
        a, b = self.two_parts()
        rd = json.loads((a / "RUN_DONE.json").read_text()) if (a / "RUN_DONE.json").exists() else None
        if rd is None:                                                                            # run_boot alone writes no RUN_DONE: write the Job status the runner would
            rd = {"boots": [{"boot_id": "PF_n_off_c174_A", "status": "INCOMPLETE", "attempts": [{"attempt": 0}]},
                            {"boot_id": "PF_n_off_c58_A", "status": "done", "attempts": [{"attempt": 0}]}]}
        (a / "RUN_DONE.json").write_text(json.dumps(rd))
        self.assertEqual(PA.analyze_capsep([a, b])["label"]["label"], PA.R.CS_DIED)

    def test_pool_check_sees_boots_that_left_cells(self):
        a, _ = self.two_parts()
        bj = a / "boots" / "PF_n_off_c58_A.attempt0" / "result.json"
        r = json.loads(bj.read_text())
        r["status"] = "DEAD"
        bj.write_text(json.dumps(r))
        pc = PA.analyze(a)["capsep"]["pool_check"]
        self.assertIn("PF_n_off_c58_A.attempt0", pc["max_total_num_tokens"])                  # a dead boot with cells still enters the check

    def test_pool_check_ignores_a_failed_attempt_without_cells(self):
        """capsep audit r2 new-1: a BOOT_FAIL attempt0 (no cells, no pool fact) beside the measured attempt1 must not fail the pool check."""
        a, _ = self.two_parts()
        src = a / "boots" / "PF_n_off_c58_A.attempt0"
        dst = a / "boots" / "PF_n_off_c58_A.attempt1"
        src.rename(dst)
        src.mkdir()
        b = json.loads((dst / "boot.json").read_text())
        b["facts"] = {"ready": False}
        (src / "boot.json").write_text(json.dumps(b))
        (src / "result.json").write_text(json.dumps({"status": "BOOT_FAIL"}))
        pc = PA.analyze(a)["capsep"]["pool_check"]
        self.assertTrue(pc["ok"], pc)
        self.assertNotIn("PF_n_off_c58_A.attempt0", pc["max_total_num_tokens"])

    def test_boot_invalid_cap174_is_not_the_death_label(self):
        a, b = self.two_parts()
        (a / "RUN_DONE.json").write_text(json.dumps({"boots": [
            {"boot_id": "PF_n_off_c174_A", "status": "FAILED", "attempts": [{"attempt": 0, "status": "BOOT_INVALID", "reason": "capsep: max_running_requests 45 != 174"}]},
            {"boot_id": "PF_n_off_c58_A", "status": "done", "attempts": [{"attempt": 0, "status": "OK"}]}]}))
        lab = PA.analyze_capsep([a, b])["label"]
        self.assertEqual(lab["label"], "판정 불가")
        self.assertIn("BOOT_INVALID", lab["reason"])

    def test_default_stages_exclude_capsep(self):
        self.assertEqual(S.selection_problems(list(S.DEFAULT_STAGES), list(S.CONFIGS)), [])
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(R.main(["plan"]), 0)
        self.assertEqual(json.loads(out.getvalue())["problems"], [])
