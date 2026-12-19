"""CPU tests of the cost-gate collection harness (results/preempt_engine/cg_spec.py, cg_runner.py, cg_job.sh).  PREREG_COSTGATE_GATE rev1.1.  No GPU, no SGLang server: a loopback fake server
speaks the three endpoints the runner uses (SSE /generate, /flush_cache, /abort_request, /metrics) and a fake process object writes the server log and the controller's event file the way the
real engine does (the boot event comes from the REAL preempt_pb.PreemptConfig.from_env(...).echo(), so an env the engine would reject is rejected here too).

  plan      : box counts (23 boots, 46 cells, 4320 M1 probes), seeds reproducible, order, A/B pairing, env per boot accepted by PreemptConfig.from_env, echo == expected_echo
  windows   : odd-window seed convention (100 + k) reproduces sv_spec's registered hashes for k = 8 / 24 (needs the staged trace, skipped without it)
  runner    : a mini plan through every cell type -> layout, per-chunk token times, events (iter_sync / iter_comp only with ITER_SYNC), DONE + sums, ranges, env scrubbing, mixed-chunk flag only in M1
  resume    : done cells are skipped, a tampered cell is quarantined and redone alone, a dead server leaves FAILED (no DONE) and a rerun redoes only that cell, --resume-from carries cells over
  job script: gating, TEST_MODE return-code handling, sealed refusal without CG_HARNESS_SHA256, open placeholders refuse a sealed run
Harness audit r1 (2026-12-19) additions: engine validate() for every boot kind (B-1), registered-value pins (MAJOR 4), re-runs never erase a FAIL and resume checks the origin (MAJOR 1 / 2),
PROBES_SHORT is DONE with a shortfall (MAJOR 3), the minors (byte ranges, metrics, c1a order seed, mixed-flag boot fact, M probe logprob, cell_is_done range check, sidecar, summary in the raw sums, seal list).
Run with PYTHONDONTWRITEBYTECODE=1 (a stale __pycache__ pollutes mutation runs).
"""
import gzip
import http.server
import importlib.util
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PE = ENG / "results" / "preempt_engine"
sys.path.insert(0, str(PE))
import cg_spec as S  # noqa: E402
import cg_runner as R  # noqa: E402
import sv_spec as V  # noqa: E402
import pf_runner as PFR  # noqa: E402
import xt_runner as XR  # noqa: E402

TRACE = Path(os.environ.get("PDMUX_CG_TEST_TRACE", str(ENG.parents[1].parent / "data_staging" / "mooncake" / "conversation_trace.jsonl")))
HAVE_TRACE = TRACE.exists() and V.PT.file_sha256(TRACE) == S.TRACE_SHA256


def load_pp():
    spec = importlib.util.spec_from_file_location("preempt_pb_cg_test", ENG / "src" / "multiplex" / "preempt_pb.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["preempt_pb_cg_test"] = m
    spec.loader.exec_module(m)
    return m


pp = load_pp()


def env_for(kind, events="/tmp/x.jsonl"):
    e = dict(S.BOOT_ENV[kind])
    e["PDMUX_PREEMPT_CONFIG"] = str(S.CONFIG_JSON)
    e["PDMUX_PREEMPT_LOG"] = events
    return e


# ------------------------------------------------------------------------------------------------------------------------ plan
class TestPlan(unittest.TestCase):
    def test_counts_and_order(self):
        p = S.make_plan()
        c = S.plan_counts(p)
        self.assertEqual(c["boots"], 23)
        self.assertEqual(c["cells"], 46)
        self.assertEqual(c["boots_by_kind"], {"AB_OFF": 2, "C1": 1, "C2": 1, "C3": 1, "C4": 1, "L": 1, "M0": 1, "M1": 1, "R": 14})
        self.assertEqual(c["m1_groups"], 16)                  # 5 nr x 3 ctx + nr = 0
        self.assertEqual(c["m1_probes"], 16 * 9 * 30)         # 4320 = 4050 + the nr = 0 group's 270
        self.assertEqual(c["l_trials"], 36)
        ids = [b["id"] for b in p["boots"]]
        self.assertEqual(ids[:7], ["C1", "C2", "C3", "C4", "M1", "M0", "L"])
        self.assertEqual(S.R_WINDOWS, (31, 13, 17, 5, 3, 7, 11, 15, 21, 29, 23, 9, 19, 27))
        self.assertEqual(S.window_order(), S.R_WINDOW_ORDER_REGISTERED)       # the PREREG's printed list == random.Random(20261218).shuffle(...)
        rs = [i for i in ids if i.startswith("R_w")]
        self.assertEqual(rs, [f"R_w{k}" for k in S.R_WINDOWS])
        for k in S.AB_WINDOWS:                                # the A/B 'off' boot sits next to the 'on' boot of the SAME window, in the order of random.Random(20261218 + k)
            i_on, i_off = ids.index(f"R_w{k}"), ids.index(f"ABOFF_w{k}")
            self.assertEqual(abs(i_on - i_off), 1)
            self.assertEqual(i_on < i_off, S.ab_order(k) == "on_first")
        self.assertEqual(sorted(p["ab_order"]), ["13", "31"])

    def test_seeds_reproduce_and_differ(self):
        a, b = S.m1_groups(), S.m1_groups()
        self.assertEqual(a, b)
        self.assertNotEqual([g["probes"] for g in a], [g["probes"] for g in S.m1_groups(seed=S.SEED_PROBE + 1)])
        for g in a:
            self.assertEqual(sorted(g["probes"]), sorted(c for c in S.M_PROBE_C for _ in range(30)))
        self.assertEqual(S.l_trials(), S.l_trials())
        self.assertEqual(len({(t["L"], t["i"]) for t in S.l_trials()}), 36)
        self.assertEqual(S.plan_sha(S.make_plan()), S.plan_sha(S.make_plan()))
        self.assertEqual(S.prompt_ids("a", 50), S.prompt_ids("a", 50))
        self.assertNotEqual(S.prompt_ids("a", 50), S.prompt_ids("b", 50))
        self.assertEqual(len(S.q12_prompts()), 46)

    def test_env_accepted_by_engine_and_echo_matches(self):
        """Every boot kind's env goes through the REAL PreemptConfig.from_env; its echo equals what the harness expects the server to report (an independent derivation: the harness does not call the engine)."""
        for kind in S.BOOT_ENV:
            cfg = pp.PreemptConfig.from_env(env_for(kind))
            self.assertIsNotNone(cfg, kind)
            echo = json.loads(json.dumps(cfg.echo()))
            exp = S.expected_echo(kind)
            for k, v in exp.items():
                got = echo.get(k)
                if k == "cost":
                    got = {kk: got.get(kk) for kk in v}
                self.assertEqual(got, v, f"{kind}.{k}")
            self.assertEqual("cost" in echo, "cost" in exp, kind)
            self.assertEqual(bool(echo.get("iter_sync")), "iter_sync" in exp, kind)

    def test_harness_would_notice_a_rejected_env(self):
        e = env_for("R")
        e["PDMUX_PREEMPT_THETA_G"] = "0.1"                     # COST + explicit theta: the engine refuses
        with self.assertRaises(ValueError):
            pp.PreemptConfig.from_env(e)
        e = env_for("L")
        del e["PDMUX_PREEMPT_PB"]
        with self.assertRaises(ValueError):                    # ITER_SYNC without PB / GATE
            pp.PreemptConfig.from_env(e)

    def test_verify_mode_catches_wrong_boot(self):
        d = Path(tempfile.mkdtemp())
        cfg = pp.PreemptConfig.from_env(env_for("C3"))
        ev = d / "e.jsonl"
        ev.write_text(json.dumps({"ev": "boot", "config": json.loads(json.dumps(cfg.echo()))}) + "\n")
        self.assertTrue(S.verify_mode("C3", ev)["ok"])
        for wrong in ("C4", "C1", "R", "M1"):
            self.assertFalse(S.verify_mode(wrong, ev)["ok"], wrong)
        ev.write_text("")
        self.assertFalse(S.verify_mode("C3", ev)["ok"])        # no boot event
        ev.write_text((json.dumps({"ev": "boot", "config": json.loads(json.dumps(cfg.echo()))}) + "\n") * 2)
        self.assertFalse(S.verify_mode("C3", ev)["ok"])        # two boot events

    def test_verify_mode_rejects_iter_sync_where_the_kind_has_none(self):
        """m9: a boot that reports ITER_SYNC although its kind has none (C4 + ITER_SYNC=1) is not the registered mode."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        e = env_for("C4")
        e["PDMUX_PREEMPT_ITER_SYNC"] = "1"
        cfg = pp.PreemptConfig.from_env(e)
        ev = d / "e.jsonl"
        ev.write_text(json.dumps({"ev": "boot", "config": json.loads(json.dumps(cfg.echo()))}) + "\n")
        v = S.verify_mode("C4", ev)
        self.assertFalse(v["ok"])
        self.assertIn("iter_sync", v["why"])

    def test_argv_mixed_only_in_m1_decode_log_only_closed(self):
        p = S.make_plan()
        for b in p["boots"]:
            a = p["server_argv"][b["id"]]
            self.assertEqual("--enable-mixed-chunk" in a, b["kind"] == "M1", b["id"])
            self.assertEqual("--decode-log-interval" in a, b["kind"] in ("C1", "C2", "C3", "C4"), b["id"])
            self.assertIn("--disable-overlap-schedule", a)
            self.assertNotIn("--disable-cuda-graph", a)                            # operating point: decode cuda graph ON
            self.assertNotIn("--enable-piecewise-cuda-graph", a)

    def test_placeholders_listed(self):
        self.assertEqual(S.seal_problems(), [])          # sealed 2026-12-19: every placeholder filled
        with mock.patch.object(S, "CONFIG_SHA256", None), mock.patch.dict(S.WINDOW_HASH, {31: None}):
            pr = S.seal_problems()                       # an emptied value is listed again
        self.assertTrue(any("CONFIG_SHA256" in x for x in pr))
        self.assertTrue(any("WINDOW_HASH[31]" in x for x in pr))
        self.assertFalse(any("J-3" in x for x in pr))   # J-3 registered as variants (user decision 2026-12-19 (다))
        self.assertFalse(any("EXPECT_PB_SHA256" in x for x in pr))

    def test_time_estimate_in_the_prereg_ballpark(self):
        t = S.estimate_minutes(S.make_plan())
        self.assertTrue(250 < t["total_with_setup"] < 450, t)


@unittest.skipUnless(HAVE_TRACE, "staged Mooncake trace not found (PDMUX_CG_TEST_TRACE)")
class TestWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = V.PT.spread(V.PT.load_trace(TRACE))
        cls.stats = V.PT.trace_stats(cls.rows)

    def test_seed_convention_reproduces_registered_hashes(self):
        """sv_spec registers k = 8 / 24 as trace seeds 108 / 124 (= 100 + k, the simulator's window seeds); cg_spec.window(k) must give those registered hashes."""
        for k in (8, 24):
            w = S.window(self.rows, self.stats, k)
            self.assertEqual(w["trace_hash"], V.WINDOW_HASH[k], k)
            self.assertEqual(len(w["requests"]), V.WINDOW_N[k])
        self.assertEqual(S.window_seed(31), 131)

    def test_odd_windows_deterministic_distinct_and_fit(self):
        hs = {}
        for k in S.R_WINDOWS:
            w1, w2 = S.window(self.rows, self.stats, k), S.window(self.rows, self.stats, k)
            self.assertEqual(w1["trace_hash"], w2["trace_hash"])
            self.assertGreater(len(w1["requests"]), 100)
            hs[k] = w1["trace_hash"]
        self.assertEqual(len(set(hs.values())), 14)

    def test_preflight_prints_registry(self):
        pf = R.preflight(TRACE)
        self.assertEqual(pf["problems"], [])                  # placeholders are not problems (they are listed): no registered value to contradict
        self.assertEqual(len(pf["windows"]), 14)
        self.assertIn("WINDOW_HASH", R.registry_lines(pf))
        with mock.patch.dict(S.WINDOW_HASH, {31: "0" * 64}):
            self.assertTrue(R.preflight(TRACE)["problems"])    # a wrong registered hash IS a problem
        self.assertEqual(R.preflight(TRACE)["placeholders"], [])     # sealed 2026-12-19
        with mock.patch.dict(S.WINDOW_HASH, {31: None}):
            pf2 = R.preflight(TRACE)
        self.assertTrue(pf2["placeholders"])


# ------------------------------------------------------------------------------------------------------------------------ fake server
class FakeEngine:
    """Loopback fake of the SGLang endpoints the runner uses.  tok_s = delay per streamed token."""

    def __init__(self, tok_s=0.0004):
        self.tok_s, self.lock = tok_s, threading.Lock()
        self.active, self.abort_gen, self.log_path, self.events_path, self.env, self.argv = 0, 0, None, None, {}, []
        self.iter, self.boot_written, self.cfg, self.proc = 0, False, None, None
        self.requests, self.kill_on = [], None
        eng = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self):
                n = int(self.headers.get("Content-Length", 0))
                return json.loads(self.rfile.read(n) or b"{}")

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"sglang:num_running_reqs 0\nsglang:scrape_ok 1\n")

            def do_POST(self):
                body = self._json()
                if self.path == "/flush_cache":
                    st = 200 if eng.active == 0 else 400
                    self.send_response(st)
                    self.end_headers()
                    self.wfile.write(b"ok")
                elif self.path == "/abort_request":
                    eng.abort_gen += 1
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                elif self.path == "/generate":
                    eng.generate(self, body)
                else:
                    self.send_response(404)
                    self.end_headers()

        class Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            request_queue_size = 256
        self.httpd = Srv(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    # -- what the real scheduler would write
    def append_log(self, text):
        with open(self.log_path, "a") as fh:
            fh.write(text)

    def event(self, rec):
        if self.events_path:
            with open(self.events_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")

    def generate(self, h, body):
        ids, sp, rid = body["input_ids"], body["sampling_params"], body.get("rid", "")
        n_out = int(sp["max_new_tokens"])
        if self.kill_on and self.kill_on in rid and self.proc is not None:
            self.proc.kill()
            h.send_response(500)
            h.end_headers()
            return
        with self.lock:
            self.active += 1
            gen0 = self.abort_gen
            self.iter += 1
            it = self.iter
            self.requests.append({"rid": rid, "n": len(ids), "out": n_out, "logprob": bool(body.get("return_logprob"))})
            if self.cfg is not None:
                if not self.boot_written:
                    self.event({"ev": "boot", "t": 1.0, "wall": time.time(), "iter": it, "mode": self.cfg.mode, "c": {}, "config": json.loads(json.dumps(self.cfg.echo()))})
                    self.boot_written = True
                if self.cfg.iter_sync:
                    self.event({"ev": "iter_sync", "t": float(it), "iter": it, "mode": self.cfg.mode, "t_sync": float(it), "forward_ct": it, "n_running": self.active - 1, "n_waiting": 0})
                    self.event({"ev": "iter_comp", "t": float(it), "iter": it, "mode": self.cfg.mode, "forward_ct": it, "comp": [[rid, len(ids), 0]], "n_running": self.active - 1,
                                "mixed_chunk": "--enable-mixed-chunk" in self.argv})
            self.append_log(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}.{int(time.time() * 1000) % 1000:03d}] Prefill batch [{it}], #new-seq: 1, #new-token: {min(len(ids), 8192)}, #running-req: {self.active - 1}, \n")
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.end_headers()
        seed = sum(ids[:16]) % 1000
        try:
            out_ids, lps = [], []
            for i in range(1, n_out + 1):
                if self.abort_gen != gen0:
                    fin = {"type": "abort"}
                    chunk = {"text": "", "output_ids": out_ids, "meta_info": {"completion_tokens": i - 1, "prompt_tokens": len(ids), "finish_reason": fin}}
                    h.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    break
                tid = (seed * 31 + i * 7919) % 100000
                out_ids.append(tid)
                lps.append([-0.01 * (i % 7 + 1), tid, None])
                time.sleep(self.tok_s)
                fin = {"type": "length"} if i == n_out else None
                mi = {"completion_tokens": i, "prompt_tokens": len(ids), "finish_reason": fin, "cached_tokens": 0}
                if body.get("return_logprob"):
                    mi["output_token_logprobs"] = list(lps)
                chunk = {"text": "", "output_ids": out_ids, "meta_info": mi}
                h.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                h.wfile.flush()
            h.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with self.lock:
                self.active -= 1


class FakeProc:
    def __init__(self, engine, log_path, env, argv):
        self.name, self.log_path, self._alive = "server", Path(log_path), True
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        args = " ".join(a for a in argv if a.startswith("--"))
        mixed = "True" if "--enable-mixed-chunk" in argv else "False"
        self.log_path.write_text("max_total_num_tokens=1702371\ncontext_len=131072\nchunked_prefill_size=8192\nmax_prefill_tokens=16384\npage_size=1\nCapture cuda graph end. Time elapsed: 5 s\n"
                                 f"server_args=ServerArgs(disable_overlap_schedule=True, disable_radix_cache=False, enable_mixed_chunk={mixed})\n" + PFR.S.READY_MARK + "\n")
        engine.log_path, engine.events_path, engine.env, engine.argv = str(self.log_path), env.get("PDMUX_PREEMPT_LOG"), env, argv
        engine.cfg = pp.PreemptConfig.from_env(env)            # the REAL engine config parser: an env the engine rejects raises here
        engine.boot_written, engine.proc = False, self
        if engine.events_path:
            Path(engine.events_path).unlink(missing_ok=True)

    def alive(self):
        return self._alive

    def returncode(self):
        return None if self._alive else 1

    def stop(self, *a):
        self._alive = False

    def kill(self):
        self._alive = False

    def log_tail(self, n=25):
        return []


class RunnerBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = FakeEngine()
        self.addCleanup(self.engine.close)
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.spawned = []                                        # (boot dir name, env, argv)
        pat = [mock.patch.object(PFR.S, "PORT", self.engine.port), mock.patch.object(S.PS, "PORT", self.engine.port),
               mock.patch.object(S, "M_DEC_OUT", 600), mock.patch.object(S, "M_READY_TIMEOUT_S", 30.0), mock.patch.object(S, "Q12_REF_REPS", 1),
               mock.patch.dict(S.WINDOW_HASH, {k: None for k in S.WINDOW_HASH}),   # CELL_S 6 s below builds other windows than the sealed 600 s registry (seal 2026-12-19)
               mock.patch.object(S, "CELL_S", 6.0), mock.patch.object(S, "DRAIN_S", 8.0), mock.patch.object(S.PS, "CELL_S", 6.0), mock.patch.object(S.PS, "DRAIN_S", 8.0),
               mock.patch.object(PFR, "smi_snapshot", lambda ctx: {"rows": ["fake"]}), mock.patch.object(XR, "wait_ready", lambda ctx, ss, timeout=0: ""),
               mock.patch.object(R.SVR, "dmesg_xids", lambda ctx: {"rc": 1, "xid": []})]
        for p in pat:
            p.start()
            self.addCleanup(p.stop)

    def make_ctx(self):
        def spawn(name, argv, env, log_path, stamp_path):
            self.spawned.append((Path(log_path).parent.name, env, argv))
            return FakeProc(self.engine, log_path, env, argv)

        def run_cmd(argv, timeout=60, env=None):
            return 0, "/opt/pdmux/sglang_engine_dev/python/sglang/__init__.py"
        ctx = R.make_ctx("py", str(self.tmp / "cache"), base_env={"HF_TOKEN": "secret", "PDMUX_X": "1", "PATH": "/bin", "VESSL_FOO": "x"}, spawn=spawn, run_cmd=run_cmd,
                         sleep=lambda s: time.sleep(min(s, 0.01)))
        ctx.events_dir = str(self.tmp / "events")
        ctx.client.host = "127.0.0.1"
        return ctx

    def mini_plan(self, with_windows=False):
        groups = S.m1_groups(nr_list=(0, 2), ctx_list=(64,), c_list=(8, 16), per_c=3, seed=5)
        lspec = S.l_trials(lens=(1000, 2000), per_len=2)
        return S.make_plan(m_groups=groups, r_windows=(31,) if with_windows else (), ab_windows=(31,) if with_windows else (), l_spec=lspec)

    def state(self):
        return {"rows": [], "stats": {}, "stores": {}}


class TestRunnerFlow(RunnerBase):
    def run_job(self, boots, plan=None, out=None, state=None, **kw):
        out = out or (self.tmp / "raw")
        ctx = self.make_ctx()
        rc = R.run_job(ctx, out, "trace-not-needed", boots=set(boots) if boots else None, plan=plan or self.mini_plan(), state=state or self.state(), **kw)
        return rc, out

    def test_closed_and_m_and_l_cells_layout_and_content(self):
        rc, out = self.run_job({"C1", "C2", "M1", "M0", "L"})
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual(rc, R.EXIT_OK, json.dumps(done)[:1500])
        self.assertEqual(done["status"], "DONE")
        for r in done["boots"]:
            self.assertEqual(r["status"], "OK", r)
            self.assertTrue(r["mode_ok"])
            bd = out / "boots" / f"{r['id']}.r1"
            for f in ("server.log", "preempt_events.jsonl", "boot.json", "mode_check.json", "clk_snapshots.json", "result.json", R.BOOT_SUMS):
                self.assertTrue((bd / f).exists(), (r["id"], f))
            self.assertEqual(R.verify_sums(bd, R.BOOT_SUMS), [])
        # every cell: DONE + verified sums
        for p in sorted((out / "cells").glob("*/*")):
            self.assertTrue((p / "DONE").exists(), p)
            self.assertEqual(R.verify_sums(p, R.CELL_SUMS), [], p)
            self.assertFalse((p / "FAILED").exists())
        # closed cells: C1 = c1a, c1b, c1c; C2 = c2a; logprob requests keep ids + logprobs
        self.assertEqual(sorted(x.name for x in (out / "cells" / "C1").iterdir()), ["c1a", "c1b", "c1c"])
        self.assertEqual(sorted(x.name for x in (out / "cells" / "C2").iterdir()), ["c2a"])
        recs = self.read_recs(out / "cells" / "C1" / "c1a")
        lp = [r for r in recs if r["name"] == "L"]
        self.assertEqual(len(lp), S.C1A_REF_REPS + len(S.C1A_S2_VARIANTS) * S.C1A_TEST_TRIES)
        for r in lp:
            self.assertEqual(len(r["out_ids"]), S.L_OUT)
            self.assertEqual(len(r["lp"]), S.L_OUT)
        s1 = [r for r in recs if r["name"] == "S1"]
        self.assertEqual(len(s1), len(S.C1A_S2_VARIANTS) * S.C1A_TEST_TRIES)
        self.assertTrue(all("out_ids" not in r for r in s1))
        self.assertTrue(all(r["slo"] is not None for r in s1))
        trials = json.loads((out / "cells" / "C1" / "c1a" / "trials.json").read_text())
        self.assertEqual(len(trials), S.C1A_REF_REPS * 2 + len(S.C1A_S2_VARIANTS) * S.C1A_TEST_TRIES)
        self.assertEqual(len(self.read_recs(out / "cells" / "C1" / "c1b")), 3 * S.K1_REPS * len(S.C1B_S2_VARIANTS))
        self.check_s2_variant_wiring(recs, self.read_recs(out / "cells" / "C1" / "c1b"))      # harness audit r2 N-1
        c1c = self.read_recs(out / "cells" / "C1" / "c1c")
        self.assertEqual(len(c1c), S.FLOOD_REPS * (S.FLOOD_DEC_N + S.FLOOD_N))
        # analyzer audit r1 M-4: c1b (L, S1, S2) and c1c flood requests keep their output ids (for C3 vs C4 (i)) without asking for logprobs
        for r in self.read_recs(out / "cells" / "C1" / "c1b") + [x for x in c1c if x["kind"] != "decoder"]:
            self.assertTrue(r.get("out_ids"), r["rid"])
            self.assertIsNone(r.get("lp"), r["rid"])
        asked = {x["rid"]: x["logprob"] for x in self.engine.requests}
        self.assertTrue(any(".c1b-" in rid for rid in asked) and any(".c1c-" in rid for rid in asked))
        for rid, lp in asked.items():
            if ".c1b-" in rid or ".c1c-" in rid:
                self.assertFalse(lp, rid)
        for r in self.read_recs(out / "cells" / "C2" / "c2a"):
            self.assertNotIn("out_ids", r)
        dec = [r for r in c1c if r["kind"] == "decoder"]
        for r in dec:                                            # per-chunk client receive times + cumulative token counts, decoders included
            ns = [c[1] for c in r["chunks_ms"]]
            self.assertEqual(ns[-1] if ns else 0, r["n_tokens"])
            self.assertEqual(ns, sorted(ns))                                          # cumulative count never decreases (an aborted decoder's last chunk repeats the count)
            if r["finish"] == "length":
                self.assertEqual(ns, list(range(1, r["n_tokens"] + 1)))               # one chunk per token
            self.assertEqual(sorted(c[0] for c in r["chunks_ms"]), [c[0] for c in r["chunks_ms"]])
        # C2: no ITER_SYNC records.  C1: ITER_SYNC on (user decision 2026-12-19, J-3 signature needs iter_comp)
        evs = self.read_events(out / "boots" / "C2.r1" / "preempt_events.jsonl")
        self.assertEqual({e["ev"] for e in evs}, {"boot"})
        evs = self.read_events(out / "boots" / "C1.r1" / "preempt_events.jsonl")
        self.assertTrue({"iter_sync", "iter_comp"} <= {e["ev"] for e in evs})
        # M1: groups (nr 0 and nr 2), probes in the registered order, one round at least, mixed realized flag in the events
        m1 = json.loads((out / "boots" / "M1.r1" / "boot.json").read_text())
        self.assertIn("--enable-mixed-chunk", m1["argv"])
        self.assertEqual(sorted(x.name for x in (out / "cells" / "M1").iterdir()), sorted([g["id"] for g in self.mini_plan()["boots"][4]["cells"]]))
        for g in self.mini_plan()["boots"][4]["cells"]:
            if g["type"] != "m_group":
                continue
            cell = json.loads((out / "cells" / "M1" / g["id"] / "cell.json").read_text())
            recs = self.read_recs(out / "cells" / "M1" / g["id"])
            probes = sorted((r for r in recs if r["kind"] == "probe"), key=lambda r: r["meta"]["seq"])
            self.assertEqual(cell["status"], "OK", cell["extra"])
            self.assertEqual([r["meta"]["c"] for r in probes], g["probes"])                  # the registered shuffled order, each once
            self.assertTrue(all(r["n_tokens"] == 1 and r["max_new"] == 1 for r in probes))
            self.assertFalse(any(self.engine_logprob(r) for r in probes))
            self.assertEqual(cell["extra"]["probes_sent"], len(g["probes"]))
            if g["nr"]:
                self.assertEqual(len([r for r in recs if r["kind"] == "decoder"]), g["nr"] * len(cell["extra"]["rounds"]))
        evs = self.read_events(out / "boots" / "M1.r1" / "preempt_events.jsonl")
        self.assertIn("iter_sync", {e["ev"] for e in evs})
        self.assertTrue(any(e.get("mixed_chunk") for e in evs if e["ev"] == "iter_comp"))
        # Q12 scene in M1 and M0 on the SAME prompts; REF_solo 46 prompts x reps with ids
        q1 = self.read_recs(out / "cells" / "M1" / "q12")
        q0 = self.read_recs(out / "cells" / "M0" / "q12")
        self.assertEqual(len(q1), 46)
        self.assertEqual(len(q0), 46)
        self.assertEqual(sorted(r["tag"] for r in q1), sorted(r["tag"] for r in q0))
        self.assertTrue(all(r["out_ids"] and len(r["out_ids"]) == r["n_tokens"] for r in q1 + q0))
        ref = self.read_recs(out / "cells" / "M0" / "ref_solo")
        self.assertEqual(len(ref), 46 * S.Q12_REF_REPS)
        # M0 has no mixed flag; its events have iter_comp with mixed_chunk False
        m0 = json.loads((out / "boots" / "M0.r1" / "boot.json").read_text())
        self.assertNotIn("--enable-mixed-chunk", m0["argv"])
        evs0 = self.read_events(out / "boots" / "M0.r1" / "preempt_events.jsonl")
        self.assertFalse(any(e.get("mixed_chunk") for e in evs0 if e["ev"] == "iter_comp"))
        # L: 4 trials, one at a time, unique prompts
        lrecs = self.read_recs(out / "cells" / "L" / "L_all")
        self.assertEqual(len(lrecs), 4)
        self.assertEqual(len({r["tag"] for r in lrecs}), 4)
        # env scrubbing and engine env per boot
        for name, env, argv in self.spawned:
            self.assertNotIn("HF_TOKEN", env)
            self.assertNotIn("PDMUX_X", env)
            self.assertNotIn("VESSL_FOO", env)
            self.assertEqual({k for k in env if k.startswith("PDMUX_")}, {k for k in env if k.startswith("PDMUX_PREEMPT_")})
            self.assertEqual(env["PDMUX_PREEMPT_CONFIG"], str(S.CONFIG_JSON))
        # DONE records the byte-range hashes, and they verify against the boot files
        for p in sorted((out / "cells").glob("*/*")):
            meta = json.loads((p / "cell.json").read_text())
            bd = out / meta["boot_dir"]
            a, b = meta["server_log_bytes"]
            self.assertEqual(R.range_sha(bd / "server.log", a, b), meta["server_log_range_sha256"])
            a, b = meta["events_bytes"]
            self.assertEqual(R.range_sha(bd / "preempt_events.jsonl", a, b), meta["events_range_sha256"])
            self.assertEqual(json.loads((p / "DONE").read_text())["events_range_sha256"], meta["events_range_sha256"])

    def engine_logprob(self, rec):
        return rec.get("lp") is not None

    def check_s2_variant_wiring(self, c1a, c1b):
        """r2 N-1: every TEST / K1 trial carries its registered S2 variant -- phase label, S2 length, deadline override s_slo(n, margin), send delay."""
        cfg = S.load_config()
        def by_trial(recs):
            g = {}
            for r in recs:
                g.setdefault(r["meta"]["trial"], {})[r["name"]] = r
            return g
        seen = set()
        for tid, g in by_trial(c1a).items():
            ph = next(iter(g.values()))["meta"]["phase"]
            if not ph.startswith("test_v"):
                continue
            v = int(ph[len("test_v"):])
            d, m = S.C1A_S2_VARIANTS[v]
            self.assertTrue(tid.startswith(f"c1a-test-v{v}-"), tid)
            s2 = g["S2"]
            self.assertEqual(s2["input_len"], S.S2_LEN)
            self.assertAlmostEqual(s2["slo"], S.s_slo(cfg, S.S2_LEN, m), places=9)
            self.assertEqual(s2["meta"]["delay_s"], d)                         # the send delay the runner scheduled (the test clock caps sleeps)
            seen.add(("a", v))
        for tid, g in by_trial(c1b).items():
            ph = g["S2"]["meta"]["phase"]
            v = int(ph[len("k1_v"):])
            n2, d, m = S.C1B_S2_VARIANTS[v]
            self.assertTrue(tid.startswith(f"c1b-v{v}-"), tid)
            self.assertEqual(g["S2"]["input_len"], n2)
            self.assertAlmostEqual(g["S2"]["slo"], S.s_slo(cfg, n2, m), places=9)
            self.assertEqual(g["S2"]["meta"]["delay_s"], d)
            seen.add(("b", v))
        self.assertEqual(seen, {("a", v) for v in range(len(S.C1A_S2_VARIANTS))} | {("b", v) for v in range(len(S.C1B_S2_VARIANTS))})

    def read_recs(self, cdir):
        with gzip.open(cdir / "requests.jsonl.gz", "rt") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    def read_events(self, p):
        return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]

    @unittest.skipUnless(HAVE_TRACE, "staged Mooncake trace not found")
    def test_window_cells_r_and_ab(self):
        rows = V.PT.spread(V.PT.load_trace(TRACE))
        st = {"rows": rows, "stats": V.PT.trace_stats(rows), "stores": {}}
        rc, out = self.run_job({"R_w31", "ABOFF_w31"}, plan=self.mini_plan(with_windows=True), state=st)
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual(rc, R.EXIT_OK, json.dumps(done)[:1500])
        on = json.loads((out / "cells" / "R_w31" / "w31" / "cell.json").read_text())
        off = json.loads((out / "cells" / "ABOFF_w31" / "w31" / "cell.json").read_text())
        self.assertEqual(on["extra"]["trace_hash"], off["extra"]["trace_hash"])             # same window, same hash
        self.assertEqual((on["extra"]["sync"], off["extra"]["sync"]), ("on", "off"))
        self.assertGreater(on["n_requests"], 0)
        self.assertEqual(on["n_requests"], on["extra"]["n_requests"])
        self.assertIn("t_load_start_wall", on["extra"])
        self.assertEqual(on["extra"]["t_load_end_wall"] - on["extra"]["t_load_start_wall"], S.CELL_S)
        ev_on = self.read_events(out / "boots" / "R_w31.r1" / "preempt_events.jsonl")
        ev_off = self.read_events(out / "boots" / "ABOFF_w31.r1" / "preempt_events.jsonl")
        self.assertIn("iter_sync", {e["ev"] for e in ev_on})
        self.assertIn("iter_comp", {e["ev"] for e in ev_on})
        self.assertEqual({e["ev"] for e in ev_off}, {"boot"})
        envs = {n: e for n, e, a in self.spawned}
        self.assertEqual(envs["R_w31.r1"]["PDMUX_PREEMPT_ITER_SYNC"], "1")
        self.assertEqual(envs["ABOFF_w31.r1"]["PDMUX_PREEMPT_ITER_SYNC"], "0")
        recs = self.read_recs(out / "cells" / "R_w31" / "w31")
        for r in recs:
            if r["n_tokens"]:
                self.assertEqual(len(r["chunks_ms"]), r["n_tokens"])

    def test_wrong_registered_window_hash_stops_the_cell_not_the_server(self):
        if not HAVE_TRACE:
            self.skipTest("trace")
        rows = V.PT.spread(V.PT.load_trace(TRACE))
        st = {"rows": rows, "stats": V.PT.trace_stats(rows), "stores": {}}
        plan = self.mini_plan(with_windows=True)
        for b in plan["boots"]:
            for c in b["cells"]:
                if c["type"] == "window":
                    c["expect_hash"] = "0" * 64
        rc, out = self.run_job({"R_w31"}, plan=plan, state=st)
        self.assertNotEqual(rc, R.EXIT_OK)
        self.assertTrue((out / "cells" / "R_w31" / "w31" / "FAILED").exists())
        self.assertFalse((out / "cells" / "R_w31" / "w31" / "DONE").exists())

    def test_mode_mismatch_runs_no_cell(self):
        plan = self.mini_plan()
        for b in plan["boots"]:
            if b["id"] == "C4":                                   # claims PB+GATE but the env says COST_LOG: the server's own echo shows a cost block the kind does not expect
                b["env"] = dict(S.BOOT_ENV["C3"])
        rc, out = self.run_job({"C4"}, plan=plan)
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual(done["boots"][0]["status"], "MODE_MISMATCH")
        self.assertEqual(rc, R.EXIT_BOOT)
        self.assertFalse((out / "cells" / "C4").exists())

    def test_rounds_when_decoders_end_early(self):
        """Decoders (max_new 40) finish while 6 probes of the nr = 2 group are still to be sent -> a new round re-starts the decoders (no flush); probes are never replaced silently."""
        groups = S.m1_groups(nr_list=(2,), ctx_list=(64,), c_list=(8,), per_c=30, seed=1)
        with mock.patch.object(S, "M_DEC_OUT", 12), mock.patch.object(S, "M_MAX_ROUNDS", 2):
            plan = S.make_plan(m_groups=groups, r_windows=(), ab_windows=())
            rc, out = self.run_job({"M1"}, plan=plan)
        cell = json.loads((out / "cells" / "M1" / groups[0]["gid"] / "cell.json").read_text())
        rounds = cell["extra"]["rounds"]
        self.assertGreaterEqual(len(rounds), 2)
        self.assertEqual(rounds[0]["ended_by"], "DECODERS_NEAR_END")
        self.assertEqual(cell["extra"]["probes_sent"] + (30 - cell["extra"]["probes_sent"]), 30)
        self.assertIn(cell["status"], ("OK", "PROBES_SHORT"))
        recs = self.read_recs(out / "cells" / "M1" / groups[0]["gid"])
        self.assertEqual(len([r for r in recs if r["kind"] == "probe"]), cell["extra"]["probes_sent"])

    def test_resume_skips_done_and_redoes_only_a_tampered_cell(self):
        rc, out = self.run_job({"C2", "L"})
        self.assertEqual(rc, R.EXIT_OK)
        n0 = len(self.spawned)
        rc2, out = self.run_job({"C2", "L"}, out=out)
        self.assertEqual(rc2, R.EXIT_OK)
        self.assertEqual(len(self.spawned), n0)                                     # nothing started: every cell has a verified DONE
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual({r["status"] for r in done["boots"]}, {"SKIPPED_DONE"})
        # tamper with one cell file: the sums no longer verify -> that cell alone is redone on a new boot run
        cdir = out / "cells" / "L" / "L_all"
        with gzip.open(cdir / "requests.jsonl.gz", "wt") as fh:
            fh.write("{}\n")
        self.assertFalse(R.cell_is_done(out, "L", "L_all"))
        rc3, out = self.run_job({"C2", "L"}, out=out)
        self.assertEqual(rc3, R.EXIT_OK)
        self.assertEqual(len(self.spawned), n0 + 1)
        self.assertEqual(self.spawned[-1][0], "L.r2")
        self.assertTrue(list((out / "cells" / "L").glob("L_all.unverified1")))
        self.assertTrue(R.cell_is_done(out, "L", "L_all"))
        self.assertTrue((out / "boots" / "L.r1").exists())                          # first run's boot directory kept

    def test_dead_server_leaves_failed_no_done_and_rerun_redoes_only_it(self):
        self.engine.kill_on = "L1000"
        rc, out = self.run_job({"C2", "L"})
        self.assertNotEqual(rc, R.EXIT_OK)
        self.assertTrue((out / "cells" / "L" / "L_all" / "FAILED").exists())
        self.assertFalse((out / "cells" / "L" / "L_all" / "DONE").exists())
        self.assertTrue((out / "cells" / "C2" / "c2a" / "DONE").exists())
        self.engine.kill_on = None
        n0 = len(self.spawned)
        rc2, out = self.run_job({"C2", "L"}, out=out)
        self.assertEqual(rc2, R.EXIT_OK)
        self.assertEqual(len(self.spawned) - n0, 1)                                 # only the L boot is started again
        self.assertTrue((out / "cells" / "L" / "L_all" / "DONE").exists())
        self.assertTrue(list((out / "cells" / "L").glob("L_all.failed1")))

    def test_resume_from_carries_verified_cells_into_a_new_dir(self):
        rc, out1 = self.run_job({"C2", "L"})
        self.assertEqual(rc, R.EXIT_OK)
        shutil.rmtree(out1 / "cells" / "L")                                         # pretend the L cell was lost
        n0 = len(self.spawned)
        rc2, out2 = self.run_job({"C2", "L"}, out=self.tmp / "raw2", resume_from=out1)
        self.assertEqual(rc2, R.EXIT_OK)
        self.assertEqual(len(self.spawned) - n0, 1)                                 # only L runs
        done = json.loads((out2 / "RUN_DONE.json").read_text())
        self.assertEqual([c["cell"] for c in done["carried"]], ["c2a"])
        self.assertTrue(R.cell_is_done(out2, "C2", "c2a"))
        self.assertTrue((out2 / "boots" / "C2.r1" / "server.log").exists())          # the carried cell's boot directory came along
        self.assertTrue(R.cell_is_done(out2, "L", "L_all"))

    def test_plan_change_refused_on_resume(self):
        rc, out = self.run_job({"C2"})
        self.assertEqual(rc, R.EXIT_OK)
        p2 = self.mini_plan()
        p2["rate"] = 0.5
        rc2, _ = self.run_job({"C2"}, plan=p2, out=out)
        self.assertEqual(rc2, R.EXIT_PREFLIGHT)

    def test_boot_fail_continues_with_the_next_boot_no_retry(self):
        orig = XR.wait_ready
        calls = []

        def wr(ctx, ss, timeout=0):
            calls.append(1)
            return "TIMEOUT" if len(calls) == 1 else ""
        with mock.patch.object(XR, "wait_ready", wr):
            rc, out = self.run_job({"C2", "L"})
        done = json.loads((out / "RUN_DONE.json").read_text())
        self.assertEqual([r["status"] for r in done["boots"]], ["BOOT_FAIL", "OK"])
        self.assertEqual(rc, R.EXIT_BOOT)
        self.assertEqual(len(self.spawned), 2)                                      # no automatic retry of the failed boot


class TestFileRanges(unittest.TestCase):
    def test_complete_size_and_range_sha(self):
        d = Path(tempfile.mkdtemp())
        p = d / "e.jsonl"
        self.assertEqual(R.complete_size(p), 0)
        p.write_text('{"a":1}\n{"b":2}\n{"c"')                  # last line still being written
        self.assertEqual(R.complete_size(p), len('{"a":1}\n{"b":2}\n'))
        self.assertEqual(R.range_sha(p, 0, 3), __import__("hashlib").sha256(b'{"a').hexdigest())
        shutil.rmtree(d)


# ------------------------------------------------------------------------------------------------------------------------ job script
class TestJobScript(unittest.TestCase):
    base = {"PATH": os.environ.get("PATH", ""), "PDMUX_JOB_NAME": "t"}

    def run_sh(self, script, extra, d):
        env = dict(self.base, PDMUX_CG_SUMMARY=d + "/s", PDMUX_DATA=d + "/d", **extra)
        return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=120)

    def test_gating(self):
        d = tempfile.mkdtemp()
        r = self.run_sh(PE / "cg_job.sh", {}, d)
        self.assertEqual(r.returncode, 16)
        self.assertIn("ABORT_UNSEALED", r.stderr)
        r = self.run_sh(PE / "cg_job.sh", {"PDMUX_CG_SEALED": "1", "PDMUX_CG_TEST_MODE": "1"}, d)
        self.assertEqual(r.returncode, 16)
        self.assertIn("exclusive", r.stderr)
        r = self.run_sh(PE / "cg_job.sh", {"PDMUX_CG_TEST_MODE": "1", "PDMUX_CG_TEST_SKIP_RUN": "1"}, d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((Path(d) / "s" / "raw" / "SHA256SUMS").exists())
        shutil.rmtree(d)

    def test_sealed_refuses_without_harness_digest_file(self):
        """Sealed 2026-12-19: the repository tree now holds CG_HARNESS_SHA256, so the refusal is checked on a COPY of cg_job.sh without it, and on a copy whose list names a byte-different file."""
        d = tempfile.mkdtemp()
        cp = Path(d) / "t" / "workspace" / "engine-port" / "results" / "preempt_engine"
        cp.mkdir(parents=True)
        shutil.copy(PE / "cg_job.sh", cp)
        r = self.run_sh(cp / "cg_job.sh", {"PDMUX_CG_SEALED": "1"}, d)             # no digest file
        self.assertEqual(r.returncode, 13, r.stderr)
        self.assertIn("ABORT_HARNESS_DIGEST", r.stderr)
        (cp / "CG_HARNESS_SHA256").write_text("0" * 64 + "  results/preempt_engine/cg_job.sh\n")   # listed bytes differ
        r = self.run_sh(cp / "cg_job.sh", {"PDMUX_CG_SEALED": "1"}, d + "/b")
        self.assertEqual(r.returncode, 13, r.stderr)
        self.assertIn("ABORT_HARNESS_DIGEST", r.stderr)
        r = subprocess.run(["sha256sum", "--quiet", "-c", "results/preempt_engine/CG_HARNESS_SHA256"], cwd=ENG, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)                     # the repository seal itself verifies
        shutil.rmtree(d)

    def test_sealed_refuses_open_placeholders(self):
        """A copy of the harness tree with a (self-consistent) CG_HARNESS_SHA256: the digest passes, `cg_runner.py seal-check` lists the open placeholders -> rc 16."""
        d = Path(tempfile.mkdtemp())
        root = d / "workspace" / "engine-port"
        (root / "results").mkdir(parents=True)
        (root / "scripts").mkdir()
        ign = shutil.ignore_patterns("__pycache__", "*_runs", "vessl", "*.html", "*.md", "*.txt", "*.json", "vessl_jobs.tsv")
        shutil.copytree(PE, root / "results" / "preempt_engine", ignore=ign)
        for sib in ("preempt", "xfer_time"):
            shutil.copytree(ENG / "results" / sib, root / "results" / sib, ignore=shutil.ignore_patterns("__pycache__", "*.html", "*.md", "*.txt", "*.json", "figures", "probe_*", "engine_fix*", "*.tsv"))
        shutil.copytree(ENG / "scripts" / "costmodel", root / "scripts" / "costmodel", ignore=shutil.ignore_patterns("__pycache__"))
        cp = root / "results" / "preempt_engine"
        shutil.copy(PE / "preempt_config_nano_costgate_2026-12-18.json", cp)
        sp = cp / "cg_spec.py"                          # sealed 2026-12-19: re-open one placeholder in the COPY so the refusal path is still exercised
        txt = sp.read_text()
        self.assertEqual(txt.count('CONFIG_SHA256 = "'), 1)
        sp.write_text(re.sub(r'CONFIG_SHA256 = "[0-9a-f]{64}"', "CONFIG_SHA256 = None", txt))
        (cp / "CG_HARNESS_SHA256").write_text(f"{__import__('hashlib').sha256((cp / 'cg_job.sh').read_bytes()).hexdigest()}  results/preempt_engine/cg_job.sh\n")
        r = subprocess.run(["bash", str(cp / "cg_job.sh")], env=dict(self.base, PDMUX_CG_SEALED="1", PDMUX_CG_SUMMARY=str(d / "s"), PDMUX_DATA=str(d / "d")), capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 16, r.stderr)
        self.assertIn("ABORT_PLACEHOLDERS", r.stderr)
        self.assertIn("CONFIG_SHA256", (d / "s" / "seal_check.json").read_text())
        shutil.rmtree(d)

    def test_test_mode_return_code_handling(self):
        d = Path(tempfile.mkdtemp())
        cp = d / "workspace" / "engine-port" / "results" / "preempt_engine"
        cp.mkdir(parents=True)
        shutil.copy(PE / "cg_job.sh", cp)
        stub = d / "stubbin"
        stub.mkdir()
        (stub / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")                                  # no GPU visible (this machine may have one: TEST_RUN refuses then)
        (stub / "nvidia-smi").chmod(0o755)
        base = dict(self.base, PATH=f"{stub}:{self.base['PATH']}")
        for rc in (0, 19, 17):
            (d / f"s{rc}").mkdir()
            (d / f"s{rc}" / "harness_check.txt").write_text("")                                      # a Job summary file: must end up in raw/summary/ and in SHA256SUMS
            (cp / "cg_runner.py").write_text(f"import sys, pathlib\nprint('stub runner', sys.argv[1:])\npathlib.Path(sys.argv[sys.argv.index('--out') + 1], 'f with space.txt').write_text('x')\nsys.exit({rc})\n")
            r = subprocess.run(["bash", str(cp / "cg_job.sh")], env=dict(base, PDMUX_CG_TEST_MODE="1", PDMUX_CG_TEST_RUN="1", PDMUX_CG_SUMMARY=str(d / f"s{rc}"), PDMUX_DATA=str(d / "d"),
                                                                        PDMUX_CG_BOOTS="C2", PDMUX_CG_RESUME_FROM="/x/y"), capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, rc, r.stderr)
            self.assertTrue((d / f"s{rc}" / "raw" / "SHA256SUMS").exists())
            self.assertIn(f"rc={rc}", r.stdout)
            self.assertIn("'--resume-from', '/x/y'", r.stdout)
            self.assertIn("'--boots', 'C2'", r.stdout)
            self.assertTrue((d / f"s{rc}" / "raw" / "summary" / "harness_check.txt").exists())
            self.assertIn("./summary/harness_check.txt", (d / f"s{rc}" / "raw" / "SHA256SUMS").read_text())
        # TEST_MODE + TEST_RUN with a GPU visible: refused (rc 16), the runner is not called
        (stub / "nvidia-smi").write_text("#!/bin/bash\necho 'GPU 0: fake (UUID: GPU-x)'\n")
        r = subprocess.run(["bash", str(cp / "cg_job.sh")], env=dict(base, PDMUX_CG_TEST_MODE="1", PDMUX_CG_TEST_RUN="1", PDMUX_CG_SUMMARY=str(d / "sg"), PDMUX_DATA=str(d / "d")), capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 16, r.stderr)
        self.assertIn("ABORT_TEST_GPU", r.stderr)
        self.assertNotIn("stub runner", r.stdout)
        shutil.rmtree(d)

    def test_pb_sha_has_one_source(self):
        """cg_job.sh carries no literal sha of preempt_pb.py: it reads cg_spec.EXPECT_PB_SHA256 through `cg_runner.py pb-sha` and checks the install sidecar through `check-sidecar`."""
        txt = (PE / "cg_job.sh").read_text()
        self.assertIsNone(re.search(r"EXPECT_PB_SHA256=\"[0-9a-f]{8,}", txt))
        self.assertIn('cg_runner.py" pb-sha', txt)
        self.assertIn('cg_runner.py" check-sidecar', txt)
        self.assertIn("harness_seal_sha256.txt", txt)


# ------------------------------------------------------------------------------------------------------------------------ harness audit r1 (2026-12-19)
def sched_for(kind, mixed=None, mrr=58):
    """A fake scheduler as validate() sees it for this boot kind's argv: overlap off, chunked prefill 8192, is_mixed_chunk from --enable-mixed-chunk (SGLang: chunked_prefill_size and enable_mixed_chunk)."""
    from types import SimpleNamespace as NS
    argv = S.server_argv(kind)
    return NS(server_args=NS(enable_pdmux=False, schedule_policy="fcfs", mamba_scheduler_strategy="no_buffer"), tp_size=1, dp_size=1, pp_size=1,
              enable_overlap="--disable-overlap-schedule" not in argv, is_mixed_chunk=("--enable-mixed-chunk" in argv) if mixed is None else mixed, enable_dynamic_chunking=False,
              spec_algorithm=None, enable_hierarchical_cache=False, enable_lora=False, enable_priority_scheduling=False, enable_priority_preemption=False, dllm_config=None,
              enable_hisparse=False, disaggregation_mode=None, chunked_prefill_size=S.EXPECT_BOOT["chunked_prefill_size"], _pdmux_test_retract=False, max_running_requests=mrr,
              max_total_num_tokens=1702371)


def ctl_for(kind):
    cfg = pp.PreemptConfig.from_env(env_for(kind))
    c = pp.PreemptController(cfg, clock=lambda: 0.0, sink=None)
    c.sync = lambda: 0.0
    return c


class TestEngineValidate(unittest.TestCase):
    """B-1: the engine's validate() runs on every boot kind with exactly the env + argv this harness gives it (M1 with is_mixed_chunk = True).  Without this the M1 boot dies in validate()."""

    def test_every_boot_kind_passes_validate_with_its_own_env_and_argv(self):
        for kind in S.BOOT_ENV:
            c = ctl_for(kind)
            c.validate(sched_for(kind))
            self.assertTrue(c._validated, kind)
        self.assertTrue(sched_for("M1").is_mixed_chunk)                          # the M1 argv really carries the flag ...
        self.assertFalse(any(sched_for(k).is_mixed_chunk for k in S.BOOT_ENV if k != "M1"))   # ... and no other kind does

    def test_mixed_chunk_on_a_gated_or_priced_kind_is_refused(self):
        for kind in ("C1", "C2", "C3", "C4", "R", "AB_OFF"):
            with self.assertRaises(RuntimeError, msg=kind):
                ctl_for(kind).validate(sched_for(kind, mixed=True))
        # M0 and L run in the engine's order-only mode where mixed chunk is ALLOWED: the harness's own boot-fact check (BOOT_MIXED_EXPECT) is what keeps it out of them
        for kind in ("M0", "L"):
            ctl_for(kind).validate(sched_for(kind, mixed=True))
            self.assertEqual(S.BOOT_MIXED_EXPECT.get(kind), "False", kind)
        self.assertEqual(S.BOOT_MIXED_EXPECT.get("M1"), "True")
        ctl_for("M1").validate(sched_for("M1", mixed=False))                    # (the engine itself does not demand the flag in M1: BOOT_MIXED_EXPECT does)


class TestRegisteredValues(unittest.TestCase):
    """MAJOR 4: the 2026-12-19 user decisions are pinned (a reverted value must fail a test).  J-3 S2 values are registered as ordered variants (user decision 2026-12-19 (다)): pinned."""

    def test_decisions_of_2026_12_19(self):
        self.assertEqual(S.M_DEC_OUT, 8192)
        self.assertEqual(S.Q12_DEC_OUT, 1024)
        self.assertEqual(S.BOOT_ENV["C1"]["PDMUX_PREEMPT_ITER_SYNC"], "1")
        self.assertTrue(S.BOOT_EXPECT["C1"]["iter_sync"])
        for k in ("C2", "C3", "C4"):
            self.assertEqual(S.BOOT_ENV[k].get("PDMUX_PREEMPT_ITER_SYNC", "0"), "0", k)
            self.assertFalse(S.BOOT_EXPECT[k]["iter_sync"], k)
        self.assertEqual(S.C_ITER_SYNC, "0")
        # the M1 KV need stays inside the engine's capacity at the registered decoder length
        self.assertLess(max(S.M_NR) * (max(S.M_CTX) + S.M_DEC_OUT), 1702371)

    def test_j3_s2_variants_registered(self):
        self.assertEqual(S.C1A_S2_VARIANTS, ((1.2, 3.0), (1.2, 4.0), (1.2, 2.0)))
        self.assertEqual(S.C1B_S2_VARIANTS, ((2048, 2.3, 1.0), (2048, 2.3, 0.8), (2048, 2.3, 1.3), (8192, 1.5, 2.0)))
        self.assertFalse(S.S2_DEADLINE_PLACEHOLDER)
        self.assertFalse(any("J-3" in x for x in S.seal_problems()))

    def test_engine_module_sha_is_the_registered_one(self):
        self.assertEqual(S.file_sha256(ENG / "src" / "multiplex" / "preempt_pb.py"), S.EXPECT_PB_SHA256)

    def test_prereg_carries_the_two_audit_sentences(self):
        files = sorted(PE.glob("PREREG_COSTGATE_GATE_rev1_*.html"))
        self.assertEqual(len(files), 1)
        txt = files[0].read_text()
        self.assertIn("하네스 감사 r1 등록 문장", txt)
        self.assertIn("Q9·Q12 FAIL은 모든 Job의 모든 boot run(격리된 칸 포함)에서 센다. 재실행은 FAIL을 지우지 않는다.", txt)
        self.assertIn("층별 탐침 수와 결손을 표로 내고, 결손 층은 재실행하지 않는다(또는 재실행 시 노드를 공변량으로 공시).", txt)
        self.assertLess(txt.index("하네스 작성 뒤 사용자 결정"), txt.index("하네스 감사 r1 등록 문장"))
        self.assertLess(txt.index("하네스 감사 r1 등록 문장"), txt.index("<h2>0. 결정 근거와 상태</h2>"))

    def test_seal_candidates(self):
        """CG_SEAL_FILES holds every module a fresh interpreter loads from the repo for cg_runner (results/ and scripts/), plus the PREREG glob matches one file; SEAL_NOTES lists the open wording."""
        code = ("import sys, json; sys.path.insert(0, %r); import cg_runner; print(json.dumps([m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None)]))" % str(PE))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        rel = set()
        for f in json.loads(r.stdout.strip().splitlines()[-1]):
            try:
                x = Path(f).resolve().relative_to(ENG.resolve())
            except ValueError:
                continue
            if x.parts[0] in ("results", "scripts"):
                rel.add(str(x))
        self.assertTrue(rel)
        self.assertEqual(sorted(rel - set(S.CG_SEAL_FILES)), [])
        for f in S.CG_SEAL_FILES:
            self.assertTrue((ENG / f).is_file(), f)
        self.assertIn("scripts/costmodel/analytic_terms.py", S.CG_SEAL_FILES)
        self.assertEqual(len(list(ENG.glob(S.CG_SEAL_PREREG_GLOB))), 1)
        self.assertTrue(all(isinstance(x, str) for x in S.SEAL_NOTES))
        joined = "\n".join(S.SEAL_NOTES)
        for needle in ("PDMUX_CG_BOOTS", "M1 group order", "boot id is NOT in the seed", "Q9 / Q12 FAIL"):
            self.assertIn(needle, joined)


class TestAnalyzerAuditR1(unittest.TestCase):
    """Analyzer audit r1 (2026-12-19): B-1 seal list covers the analyzer and the Q10 replay; M-4 the runner keeps c1b / c1c ids without changing the request body."""

    def test_b1_seal_list_covers_analyzer_and_replay_closure(self):
        for f in ("results/preempt_engine/cg_analyze.py", "results/preempt_sim/cg_q10_replay.py", "tests/test_cg_analyze.py"):
            self.assertIn(f, S.CG_SEAL_FILES)
        for d, mod in ((PE, "cg_analyze"), (ENG / "results" / "preempt_sim", "cg_q10_replay")):
            code = ("import sys, json; sys.path.insert(0, %r); import %s; print(json.dumps([m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None)]))" % (str(d), mod))
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(r.returncode, 0, r.stderr)
            rel = set()
            for f in json.loads(r.stdout.strip().splitlines()[-1]):
                try:
                    x = Path(f).resolve().relative_to(ENG.resolve())
                except ValueError:
                    continue
                if x.parts[0] in ("results", "scripts"):
                    rel.add(str(x))
            self.assertIn(f"results/{'preempt_engine' if mod == 'cg_analyze' else 'preempt_sim'}/{mod}.py", rel)
            self.assertEqual(sorted(rel - set(S.CG_SEAL_FILES)), [], mod)
        for f in S.CG_SEAL_FILES:
            self.assertTrue((ENG / f).is_file(), f)

    @staticmethod
    def repo_rel(files, top=None):
        rel = set()
        for f in files:
            try:
                x = Path(f).resolve().relative_to(ENG.resolve())
            except ValueError:
                continue
            if top is None or x.parts[0] in top:
                rel.add(str(x))
        return rel

    def test_r2_n1_seal_list_covers_modules_loaded_by_one_analyze_and_one_run_arm(self):
        """Analyzer audit r2 N-1: modules imported late (inside a function: ps_run.window() -> ps_windows) are seen only after the code ran.  The repo modules in sys.modules
        AFTER one analyze (synthetic raw dir) and AFTER one run_arm of each replay arm must all be in CG_SEAL_FILES."""
        code_a = r"""
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, %r); sys.path.insert(0, %r)
import test_cg_analyze as T
d = Path(tempfile.mkdtemp())
w = T.build_r(d / "a", T.rs_reqs(3)); T.build_c1a(w, T.std_c1a()); T.build_l(w)
T.A.analyze(w.finish(), d / "o", B=20)
print(json.dumps([m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)]))
""" % (str(PE), str(ENG / "tests"))
        code_q = r"""
import sys, json
sys.path.insert(0, %r)
import cg_q10_replay as Q
Q.run_arm("K1", Q.WINDOWS[0], lambda: 1.0); Q.run_arm("FN kpark", Q.WINDOWS[0])
print(json.dumps([m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)]))
""" % str(ENG / "results" / "preempt_sim")
        seen = {}
        for name, code in (("analyze", code_a), ("run_arm", code_q)):
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            seen[name] = self.repo_rel(json.loads(r.stdout.strip().splitlines()[-1]), top=("results", "scripts"))
            self.assertEqual(sorted(seen[name] - set(S.CG_SEAL_FILES)), [], name)
        self.assertIn("results/preempt_sim/ps_windows.py", seen["run_arm"])          # the late import really happened in the run
        self.assertIn("results/preempt_engine/cg_analyze.py", seen["analyze"])
        self.assertIn("results/preempt_sim/ps_windows.py", S.CG_SEAL_FILES)

    def test_b1_seal_list_covers_files_one_replay_opens(self):
        code = r"""
import sys, json, builtins, pathlib
seen = set()
_o = builtins.open
def o(f, *a, **k):
    seen.add(str(f)); return _o(f, *a, **k)
builtins.open = o
_rt, _rb = pathlib.Path.read_text, pathlib.Path.read_bytes
pathlib.Path.read_text = lambda s, *a, **k: (seen.add(str(s)), _rt(s, *a, **k))[1]
pathlib.Path.read_bytes = lambda s, *a, **k: (seen.add(str(s)), _rb(s, *a, **k))[1]
sys.path.insert(0, %r)
import cg_q10_replay as Q
Q.run_arm("K1", Q.WINDOWS[0], lambda: 1.0); Q.run_arm("FN kpark", Q.WINDOWS[0])
print(json.dumps(sorted(seen)))
""" % str(ENG / "results" / "preempt_sim")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(r.returncode, 0, r.stderr)
        rel = set()
        for f in json.loads(r.stdout.strip().splitlines()[-1]):
            try:
                x = Path(f).resolve().relative_to(ENG.resolve())
            except ValueError:
                continue
            rel.add(str(x))
        self.assertTrue(rel)
        self.assertEqual(sorted(rel - set(S.CG_SEAL_FILES)), [])

    def test_prereg_carries_the_decisions_u1_u6(self):
        txt = sorted(PE.glob("PREREG_COSTGATE_GATE_rev1_*.html"))[0].read_text()
        i = txt.index("<b>분석기 감사 r1 뒤 사용자 결정 (2026-12-19)</b>")
        self.assertLess(txt.index("하네스 감사 r2(마지막) 등록 문장"), i)
        self.assertLess(i, txt.index("<h2>0. 결정 근거와 상태</h2>"))
        for u in ("<b>U1</b>", "<b>U2</b>", "<b>U3</b>", "<b>U4</b>", "<b>U5</b>", "<b>U6</b>", "<b>기계적 수리</b>"):
            self.assertIn(u, txt[i:txt.index("<h2>0. 결정 근거와 상태</h2>")])
        self.assertIn("C3 대 C4 PASS는 서명이 같은 짝의 출력과 정지 reason이 같다는 뜻이다. COST_LOG가 정지·재개 궤적을 바꾸지 않았다는 뜻이 아니다.", txt)
        self.assertIn("\"Q7-C1b: 정지 ≥ 2 · 동시 정지 위반(U1) · 전 요청 미완료는 어느 변형에서든 FAIL. 정지 0회 trial은 미실현으로 센다(FAIL 아님). refuse 실현 판정만 첫 변형.\"", txt)
        self.assertIn("<td>PASS / FAIL / INCONCLUSIVE</td><td>R 칸 <span", txt)
        self.assertNotIn("<td>R 칸 · 닫힌 칸</td>", txt)

    def test_r2_prereg_sentences(self):
        """Analyzer audit r2: N-6 sentence verbatim in the U1 item; the B-1 seal sentence corrected (N-1, ps_windows); the r2 repair paragraph before sec 0 (N-1..N-5, optional seal check)."""
        txt = sorted(PE.glob("PREREG_COSTGATE_GATE_rev1_*.html"))[0].read_text()
        i = txt.index("<b>분석기 감사 r1 뒤 사용자 결정 (2026-12-19)</b>")
        u1 = txt[txt.index("<b>U1</b>", i):txt.index("<b>U2</b>", i)]
        self.assertIn("K=1 코드는 정지 자리 하나를 구조적으로 강제하므로(can_park, _resumed), 동시 정지 PASS는 이벤트 열이 그 구조와 모순되지 않았다는 확인이며 K>1 안전의 증거가 아니다.", u1)
        mech = txt[txt.index("<b>기계적 수리</b>", i):txt.index("</p>", txt.index("<b>기계적 수리</b>", i))]
        self.assertIn("ps_windows", mech)
        self.assertIn("분석기 감사 r2 N-1 정정", mech)
        j = txt.index("<b>분석기 감사 r2(마지막) 수리 (2026-12-19)</b>")
        self.assertLess(i, j)
        self.assertLess(j, txt.index("<h2>0. 결정 근거와 상태</h2>"))
        r2 = txt[j:txt.index("<h2>0. 결정 근거와 상태</h2>")]
        for needle in ("<b>N-1</b>", "<b>N-2</b>", "<b>N-3</b>", "<b>N-4</b>", "<b>N-5</b>", "<b>N-6</b>", "HARNESS_DIGEST_PREEMPT_SIM.txt", "(a) ⊆ (b)", "extend &gt; 0", "UNSEALED"):
            self.assertIn(needle, r2)

    def test_m4_keep_ids_does_not_change_the_body(self):
        spec = {"rid": "C1.c1b-v0-0.S2", "tag": "S-2048", "n": 2048, "max_new": 1, "slo": 1.5}
        self.assertEqual(R.request_body(dict(spec, keep_ids=True)), R.request_body(spec))
        self.assertNotIn("return_logprob", R.request_body(dict(spec, keep_ids=True)))


class TestAuditRepairs(RunnerBase):
    def run_job(self, boots, plan=None, out=None, state=None, **kw):
        out = out or (self.tmp / "raw")
        ctx = self.make_ctx()
        rc = R.run_job(ctx, out, "trace-not-needed", boots=set(boots) if boots else None, plan=plan or self.mini_plan(), state=state or self.state(), **kw)
        return rc, out

    def read_recs(self, cdir):
        with gzip.open(cdir / "requests.jsonl.gz", "rt") as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    def cj(self, out, b, c):
        return json.loads((out / "cells" / b / c / "cell.json").read_text())

    def done_json(self, out):
        return json.loads((out / "RUN_DONE.json").read_text())

    def m_only_plan(self, groups):
        plan = S.make_plan(m_groups=groups, r_windows=(), ab_windows=())
        for b in plan["boots"]:
            if b["id"] == "M1":
                b["cells"] = [c for c in b["cells"] if c["type"] == "m_group"]
        return plan

    # -- minors: byte ranges, c1a order seed, metrics
    def test_closed_cell_ranges_start_at_the_cell_c1a_order_metrics_everywhere(self):
        rc, out = self.run_job({"C1", "C3", "C4"})
        self.assertEqual(rc, R.EXIT_OK, json.dumps(self.done_json(out))[:800])
        for b in ("C1", "C3", "C4"):
            prev = None
            for c in ("c1a", "c1b", "c1c"):
                m = self.cj(out, b, c)
                a, bb = m["server_log_bytes"]
                self.assertGreater(a, 0, (b, c))                                  # not [0, b]: the cell's own start
                if prev is not None:
                    self.assertGreaterEqual(a, prev[0], (b, c))                   # starts at (or after) the end of the cell before
                    self.assertGreaterEqual(m["events_bytes"][0], prev[1], (b, c))
                prev = (bb, m["events_bytes"][1])
                for k in ("metrics_before", "metrics_after"):                     # /metrics before and after every cell of every boot
                    self.assertIn("metrics", m[k], (b, c, k))
                    self.assertNotIn("error", m[k], (b, c, k))
        o = {b: self.cj(out, b, "c1a")["extra"]["order"] for b in ("C1", "C3", "C4")}
        self.assertEqual(o["C1"], o["C3"])                                        # the boot id is not in the order seed
        self.assertEqual(o["C3"], o["C4"])
        self.assertEqual(len(o["C1"]), 2 * S.C1A_REF_REPS + len(S.C1A_S2_VARIANTS) * S.C1A_TEST_TRIES)

    def test_m_probes_never_ask_for_logprob(self):
        rc, out = self.run_job({"M1"})
        self.assertEqual(rc, R.EXIT_OK)
        probes = [r for r in self.engine.requests if re.match(r"^M1\.g_[^.]+\.p\d+$", r["rid"])]
        self.assertGreater(len(probes), 10)
        self.assertFalse(any(r["logprob"] for r in probes))                       # SGLang does not mix a batch that holds a logprob request

    def test_mixed_flag_is_a_boot_fact_for_m1_m0_and_l(self):
        orig = S.server_argv
        for kind, mutate in (("M1", lambda a: [x for x in a if x != S.MIXED_ARG]), ("M0", lambda a: a + [S.MIXED_ARG]), ("L", lambda a: a + [S.MIXED_ARG])):
            n0 = len(self.spawned)
            with mock.patch.object(S, "server_argv", lambda k, kind=kind, mutate=mutate: mutate(orig(k)) if k == kind else orig(k)):
                rc, out = self.run_job({kind}, out=self.tmp / f"raw_{kind}")
            r = self.done_json(out)["boots"][0]
            self.assertEqual(r["status"], "BOOT_INVALID", kind)
            self.assertIn("enable_mixed_chunk", r["reason"], kind)
            self.assertEqual(rc, R.EXIT_BOOT)
            self.assertFalse((out / "cells" / kind).exists(), kind)               # no cell ran on a boot with the wrong flag
            self.assertEqual(len(self.spawned) - n0, 1)

    # -- minors: cell_is_done checks the ranges and the sums hash
    def test_cell_is_done_checks_ranges_and_sums_hash(self):
        rc, out = self.run_job({"L"})
        self.assertEqual(rc, R.EXIT_OK)
        self.assertTrue(R.cell_is_done(out, "L", "L_all"))
        m = self.cj(out, "L", "L_all")
        bd = out / m["boot_dir"]
        for fname, key in (("server.log", "server_log_bytes"), ("preempt_events.jsonl", "events_bytes")):
            f = bd / fname
            a, b = m[key]
            self.assertGreater(b, a, fname)
            raw = bytearray(f.read_bytes())
            raw[a] ^= 0x01
            f.write_bytes(bytes(raw))
            self.assertFalse(R.cell_is_done(out, "L", "L_all"), fname)             # the stored range no longer hashes to the recorded value
            raw[a] ^= 0x01
            f.write_bytes(bytes(raw))
            self.assertTrue(R.cell_is_done(out, "L", "L_all"), fname)
        dn = out / "cells" / "L" / "L_all" / "DONE"
        good = dn.read_text()
        d = json.loads(good)
        d["sums_sha256"] = "0" * 64
        dn.write_text(json.dumps(d))
        self.assertFalse(R.cell_is_done(out, "L", "L_all"))
        d = json.loads(good)
        d["events_range_sha256"] = "0" * 64
        dn.write_text(json.dumps(d))
        self.assertFalse(R.cell_is_done(out, "L", "L_all"))
        dn.write_text(good)
        self.assertTrue(R.cell_is_done(out, "L", "L_all"))

    def test_carry_over_refuses_a_cell_whose_sums_do_not_verify(self):
        rc, out1 = self.run_job({"C2", "L"})
        self.assertEqual(rc, R.EXIT_OK)
        cdir = out1 / "cells" / "L" / "L_all"
        with gzip.open(cdir / "requests.jsonl.gz", "wt") as fh:
            fh.write("{}\n")                                                       # the origin's L cell no longer verifies
        rc2, out2 = self.run_job({"C2", "L"}, out=self.tmp / "raw2", resume_from=out1)
        self.assertEqual(rc2, R.EXIT_OK)
        done = self.done_json(out2)
        self.assertEqual([c["cell"] for c in done["carried"]], ["c2a"])           # not carried: L ran again
        self.assertTrue((out2 / "cells" / "L" / "L_all.origin_1").exists())      # ... and the tampered origin cell is kept as evidence
        self.assertTrue(R.cell_is_done(out2, "L", "L_all"))

    # -- MAJOR 1: a re-run never erases a failure
    def test_rerun_keeps_failures_in_the_same_raw_dir(self):
        self.engine.kill_on = "L1000"
        rc, out = self.run_job({"C2", "L"})
        self.assertNotEqual(rc, R.EXIT_OK)
        self.engine.kill_on = None
        rc2, out = self.run_job({"C2", "L"}, out=out)
        self.assertEqual(rc2, R.EXIT_OK)
        prev = json.loads((out / "RUN_DONE.prev1.json").read_text())             # the first run's RUN_DONE is still there
        self.assertNotEqual(prev["status"], "DONE")
        self.assertIn("INCOMPLETE", [b["status"] for b in prev["boots"]])
        fin = self.done_json(out)
        self.assertEqual(fin["status"], "DONE")
        st = {r["dir"]: r["status"] for r in fin["boot_runs_all"]}
        self.assertEqual(st["L.r2"], "OK")
        self.assertNotEqual(st["L.r1"], "OK")                                      # the failed boot run is part of the population Q9 / Q12 are counted over

    def test_resume_from_carries_every_boot_failed_cells_run_done_and_substrate(self):
        self.engine.kill_on = "L1000"
        rc, out1 = self.run_job({"C2", "L"})
        self.assertNotEqual(rc, R.EXIT_OK)
        (out1 / "substrate_gpu.csv").write_text("uuid,GPU-x\n")
        (out1 / "summary").mkdir()
        (out1 / "summary" / "harness_check.txt").write_text("")
        self.engine.kill_on = None
        rc2, out2 = self.run_job({"C2", "L"}, out=self.tmp / "raw2", resume_from=out1)
        self.assertEqual(rc2, R.EXIT_OK)
        self.assertTrue((out2 / "boots" / "L.r1" / "result.json").exists())       # the origin's failed boot run came along ...
        self.assertTrue((out2 / "boots" / "L.r2" / "result.json").exists())       # ... and the new one did not overwrite it
        self.assertTrue(list((out2 / "cells" / "L").glob("L_all.origin_*/FAILED")))
        oj = list((out2 / "origin_jobs").glob("*"))
        self.assertEqual(len(oj), 1)
        self.assertEqual(json.loads((oj[0] / "RUN_DONE.json").read_text())["status"], "INCOMPLETE")
        self.assertTrue((oj[0] / "substrate_gpu.csv").exists())
        self.assertTrue((oj[0] / "summary" / "harness_check.txt").exists())
        st = {r["dir"]: r["status"] for r in self.done_json(out2)["boot_runs_all"]}
        self.assertEqual(sorted(st), ["C2.r1", "L.r1", "L.r2"])
        self.assertNotEqual(st["L.r1"], "OK")

    # -- MAJOR 2: resume checks the origin
    def test_resume_refuses_a_different_plan_pb_sha_or_harness_seal(self):
        rc, out1 = self.run_job({"C2"})
        self.assertEqual(rc, R.EXIT_OK)
        p2 = self.mini_plan()
        p2["rate"] = 0.5
        rc2, out2 = self.run_job({"C2"}, plan=p2, out=self.tmp / "raw_a", resume_from=out1)
        self.assertEqual(rc2, R.EXIT_PREFLIGHT)
        d = self.done_json(out2)
        self.assertEqual(d["status"], "RESUME_MISMATCH")
        self.assertTrue(any("plan_sha" in x for x in d["problems"]))
        self.assertFalse((out2 / "cells").exists())                                 # nothing was carried
        for name in ("preempt_pb_sha256.txt", "harness_seal_sha256.txt"):
            (out1 / name).write_text("a" * 64 + "  x\n")
            o = self.tmp / f"raw_{name}"
            o.mkdir()
            (o / name).write_text("b" * 64 + "  x\n")
            rc3, o = self.run_job({"C2"}, out=o, resume_from=out1)
            self.assertEqual(rc3, R.EXIT_PREFLIGHT, name)
            self.assertTrue(any(name in x for x in self.done_json(o)["problems"]), name)
            (o / name).write_text("a" * 64 + "  other-path\n")                        # same sha (first field) -> accepted
            rc4, o = self.run_job({"C2"}, out=o, resume_from=out1)
            self.assertEqual(rc4, R.EXIT_OK, name)
            (out1 / name).unlink()

    # -- MAJOR 3: a short layer is DONE with its shortfall, a failed one is not
    def test_probes_short_is_done_with_shortfall_and_is_not_rerun(self):
        groups = S.m1_groups(nr_list=(2,), ctx_list=(64,), c_list=(8,), per_c=300, seed=1)
        self.engine.tok_s = 0.02
        with mock.patch.object(S, "M_DEC_OUT", 60), mock.patch.object(S, "M_MAX_ROUNDS", 1):
            rc, out = self.run_job({"M1"}, plan=self.m_only_plan(groups))
        gid = groups[0]["gid"]
        self.assertEqual(rc, R.EXIT_OK, json.dumps(self.done_json(out))[:1200])
        m = self.cj(out, "M1", gid)
        self.assertEqual(m["status"], "PROBES_SHORT")
        self.assertTrue((out / "cells" / "M1" / gid / "DONE").exists())
        self.assertFalse((out / "cells" / "M1" / gid / "FAILED").exists())
        sent = m["extra"]["probes_sent"]
        self.assertTrue(0 < sent < 300, sent)
        dn = json.loads((out / "cells" / "M1" / gid / "DONE").read_text())
        self.assertEqual((dn["status"], dn["shortfall"]), ("PROBES_SHORT", {"planned": 300, "sent": sent}))
        self.assertTrue(R.cell_is_done(out, "M1", gid))
        row = [r for r in self.done_json(out)["probe_table"] if r["cell"] == gid][0]
        self.assertEqual((row["planned"], row["sent"], row["shortfall"], row["done"]), (300, sent, 300 - sent, True))
        n0 = len(self.spawned)
        with mock.patch.object(S, "M_DEC_OUT", 60), mock.patch.object(S, "M_MAX_ROUNDS", 1):
            rc2, out = self.run_job({"M1"}, plan=self.m_only_plan(groups), out=out)
        self.assertEqual((rc2, len(self.spawned)), (R.EXIT_OK, n0))                  # the short layer is not re-run

    def test_a_probe_failure_is_not_a_short_layer(self):
        groups = S.m1_groups(nr_list=(2,), ctx_list=(64,), c_list=(8,), per_c=5, seed=1)
        gid = groups[0]["gid"]
        with mock.patch.object(R.CellCtx, "wait_progress", lambda self, *a, **k: False):        # decoders never confirmed running
            rc, out = self.run_job({"M1"}, plan=self.m_only_plan(groups))
        self.assertNotEqual(rc, R.EXIT_OK)
        self.assertTrue((out / "cells" / "M1" / gid / "FAILED").exists())
        self.assertFalse((out / "cells" / "M1" / gid / "DONE").exists())
        self.assertEqual(self.cj(out, "M1", gid)["status"], "PROBES_FAILED")
        self.engine.kill_on = f"{gid}.p1"
        rc, out = self.run_job({"M1"}, plan=self.m_only_plan(groups), out=self.tmp / "raw_dead")
        self.assertNotEqual(rc, R.EXIT_OK)
        self.assertFalse((out / "cells" / "M1" / gid / "DONE").exists())

    # -- minors: CLI guards, sidecar
    def test_boots_is_refused_on_a_first_run(self):
        out = self.tmp / "first"
        rc = R.main(["run", "--out", str(out), "--py", "py", "--cache-root", str(self.tmp / "c"), "--trace", "t", "--boots", "C2"])
        self.assertEqual(rc, R.EXIT_SETUP)
        self.assertFalse((out / "RUN_DONE.json").exists())

    def test_pb_sha_and_sidecar(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(R.main(["pb-sha"]), R.EXIT_OK)
        self.assertEqual(buf.getvalue().strip(), S.EXPECT_PB_SHA256)
        sc = self.tmp / "sidecar"
        sc.write_text(f"preempt_engine=1\npatch_sha256={'1' * 64}\npreempt_pb_sha256={S.EXPECT_PB_SHA256}\n")
        self.assertEqual(R.sidecar_problem(sc), "")
        self.assertEqual(R.main(["check-sidecar", str(sc)]), R.EXIT_OK)
        sc.write_text(f"preempt_engine=1\npreempt_pb_sha256={'0' * 64}\n")
        self.assertIn("!=", R.sidecar_problem(sc))
        self.assertEqual(R.main(["check-sidecar", str(sc)]), R.EXIT_SETUP)
        sc.write_text("preempt_engine=1\n")
        self.assertNotEqual(R.sidecar_problem(sc), "")
        self.assertNotEqual(R.sidecar_problem(self.tmp / "none"), "")


if __name__ == "__main__":
    unittest.main()
