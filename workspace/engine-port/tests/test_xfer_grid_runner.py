"""CPU tests of the xfer-grid runner (results/xfer_grid/xg_runner.py) against local fake prefill / decode / unified HTTP servers: request bodies (the disaggregated logprob
bodies differ in exactly one value), MM bursts for both modes, logprob payload, session-death detection (log patterns on the real excerpts, prefill HTTP probe),
reboot rules, graph-list check, event records with the clock pair, GPU snapshot marks.  No GPU, no SGLang."""
import gzip
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_grid"))
import xg_runner as R  # noqa: E402
import xg_spec as G  # noqa: E402
import xl_runner as XLR  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_runner as XR  # noqa: E402
import xt_spec as XS  # noqa: E402

FIX = Path(ENG) / "tests" / "fixtures" / "xfer_grid"


def handler_stream(fake, kind):
    class D(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            ln = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(ln))
            if self.path == "/abort_request":
                fake.aborts += 1
                fake.abort.set()
                self.send_response(200)
                self.end_headers()
                return
            fake.bodies[kind].append(body)
            n = body["sampling_params"]["max_new_tokens"]
            if n > 1000 and fake.abort.is_set() and not fake.live_bg:       # a new epoch's background streams start after the previous abort: re-arm the fake
                fake.abort.clear()
            if n > 1000:
                fake.live_bg += 1
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(0.005)
            ids, lp_tok, lp_top = [], [], []
            for i in range(1, n + 1):
                if fake.abort.is_set() and n > 1000:
                    break
                tok = 100 + (len(body["input_ids"]) + i) % 11
                ids.append(tok)
                meta = {"completion_tokens": i, "finish_reason": {"type": "length", "length": n} if i == n else None}
                if body.get("return_logprob"):
                    lp_tok.append([-0.1 * i, tok, None])
                    k = body.get("top_logprobs_num", 0)
                    lp_top.append([[0.0, 0, None]] * k if (i == 1 and fake.dummy_first) else [[-0.1 * i, tok, None], [-0.2 * i - 1, tok + 1, None]][:k])
                    meta.update({"output_token_logprobs": list(lp_tok), "output_top_logprobs": list(lp_top)})
                obj = {"text": "x" * i, "output_ids": list(ids), "meta_info": meta}
                try:
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(0.001)
            if n > 1000:
                fake.live_bg -= 1
            self.wfile.write(b"data: [DONE]\n\n")
    return D


class Fake:
    """prefill (non-stream POST, /metrics), decode and unified servers.  `bodies` records every POST body per server."""

    def __init__(self, dummy_first=True):
        self.abort = threading.Event()
        self.aborts = 0
        self.n_prefill = 0
        self.bodies = {"prefill": [], "decode": [], "unified": []}
        self.dummy_first = dummy_first
        self.metrics_ok = True
        self.live_bg = 0
        fake = self

        class P(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if not fake.metrics_ok:
                    self.send_response(503)
                    self.end_headers()
                    return
                txt = (f'sglang:kv_transfer_latency_ms_bucket{{le="10.0",m="x"}} {fake.n_prefill}.0\n'
                       f'sglang:kv_transfer_latency_ms_bucket{{le="+Inf",m="x"}} {fake.n_prefill}.0\n'
                       f'sglang:kv_transfer_latency_ms_sum{{m="x"}} {5.0 * fake.n_prefill}\nsglang:kv_transfer_latency_ms_count{{m="x"}} {fake.n_prefill}.0\n')
                self.send_response(200)
                self.end_headers()
                self.wfile.write(txt.encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.bodies["prefill"].append(body)
                time.sleep(0.005)
                fake.n_prefill += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"text": "", "output_ids": [1], "meta_info": {}}).encode())
        self.sp, self.sd, self.su = (ThreadingHTTPServer(("127.0.0.1", 0), P), ThreadingHTTPServer(("127.0.0.1", 0), handler_stream(self, "decode")),
                                     ThreadingHTTPServer(("127.0.0.1", 0), handler_stream(self, "unified")))
        self.pp, self.dp, self.up = self.sp.server_address[1], self.sd.server_address[1], self.su.server_address[1]
        for s in (self.sp, self.sd, self.su):
            threading.Thread(target=s.serve_forever, daemon=True).start()

    def close(self):
        for s in (self.sp, self.sd, self.su):
            s.shutdown()
            s.server_close()


GRAPH_LINE = "[2026-11-23 07:11:56.440] Capture cuda graph bs [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64]\n"


class FakeServer:
    """Process stand-in.  Writes the boot log, appends `late` text to its log when alive() has been called `late_after` times (a session-death line appearing mid-run),
    and reports death after `die_after` alive() calls."""

    def __init__(self, name, log_path, graph=True, late=None, late_after=None, die_after=None, graph_line=None, extra_log=""):
        self.name, self.log_path, self._calls = name, Path(log_path), 0
        self.late, self.late_after, self.die_after = late, late_after, die_after
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if name != "prefill" and not extra_log:                                    # a decode / unified server logs a 'Decode batch' line per step: the first-warm-up clock check reads it
            extra_log = time.strftime("[%Y-%m-%d %H:%M:%S", time.gmtime()) + ".100] Decode batch [3], #running-req: 1, #full token: 7, cuda graph: True, gen throughput (token/s): 1.0\n"
        self.log_path.write_text("max_total_num_tokens=1964172, chunked_prefill_size=-1, max_running_requests=64, context_len=66560, available_gpu_mem=22.7 GB\n"
                                 "Mamba Cache is allocated. max_mamba_cache_size: 64, conv_state size: 0.1GB\n" + (((graph_line or GRAPH_LINE)) if graph and name != "prefill" else "") + extra_log + XS.READY_MARK + "\n")

    def alive(self):
        self._calls += 1
        if self.late and self.late_after is not None and self._calls == self.late_after:
            with open(self.log_path, "a") as fh:
                fh.write(self.late)
        return self.die_after is None or self._calls <= self.die_after

    def returncode(self):
        return None if self.alive() else -9

    def stop(self, grace=0):
        pass

    def log_tail(self, n=25):
        return ["tail"]


class Base(unittest.TestCase):
    def setUp(self):
        self.fake = Fake()
        self.addCleanup(self.fake.close)
        for p in (mock.patch.object(XS, "PREFILL_PORT", self.fake.pp), mock.patch.object(XS, "DECODE_PORT", self.fake.dp), mock.patch.object(XS, "UNIFIED_PORT", self.fake.up),
                  mock.patch.object(L, "N_BG", 60), mock.patch.object(L, "NEED_TOK", 15), mock.patch.object(L, "RAMP_STAGGER_S", 0.0), mock.patch.object(L, "SETTLE_S", 0.0),
                  mock.patch.object(L, "quiet_s", lambda *a, **k: 0.0), mock.patch.object(L, "OUT_LONG", 6), mock.patch.object(G, "MM_N", 4), mock.patch.object(G, "MM_BUNDLES", 2),
                  mock.patch.object(G, "MM_OUT", 5), mock.patch.object(G, "MM_GAP_S", 0.0), mock.patch.object(G, "MM_L", 64)):
            p.start()
            self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ctx = R.make_ctx("py", "/v", self.tmp.name, engine_tree=False, sleep=lambda s: time.sleep(min(s, 0.002)))
        self.disagg = {"boot_id": "T_d0", "kind": "D", "model": "nano", "path": "nvlink", "mode": "disagg"}
        self.unified = {"boot_id": "T_u0", "kind": "U", "model": "nano", "path": None, "mode": "unified"}


class BodyTest(unittest.TestCase):
    def test_disaggregated_logprob_bodies_differ_in_exactly_one_value(self):
        dec, pf = R.mm_bodies({"mode": "disagg"}, [1, 2, 3], 16, 77, "rid", True)
        self.assertEqual(pf["top_logprobs_num"], 0)
        self.assertEqual(dec["top_logprobs_num"], 2)
        self.assertTrue(pf["return_logprob"] and dec["return_logprob"])
        a, b = dict(pf), dict(dec)
        a.pop("top_logprobs_num")
        b.pop("top_logprobs_num")
        self.assertEqual(a, b)
        self.assertEqual(dec["bootstrap_room"], 77)
        self.assertNotIn("rid", dec)

    def test_plain_bodies_have_no_logprob_keys_and_are_identical(self):
        dec, pf = R.mm_bodies({"mode": "disagg"}, [1, 2, 3], 16, 77, "rid", False)
        self.assertEqual(dec, pf)
        self.assertNotIn("return_logprob", dec)

    def test_unified_logprob_body_has_top2_and_a_rid(self):
        b, pf = R.mm_bodies({"mode": "unified"}, [1, 2, 3], 16, 77, "r-1", True)
        self.assertIsNone(pf)
        self.assertEqual((b["top_logprobs_num"], b["rid"]), (2, "r-1"))
        self.assertNotIn("bootstrap_room", b)
        self.assertEqual(R.mm_bodies({"mode": "unified"}, [1], 16, 77, "r", False)[0].keys(), {"input_ids", "sampling_params", "rid"})

    def test_mutation_prefill_top2_would_be_the_crashing_body(self):
        with mock.patch.object(G, "LP_TOP_PREFILL", 2):
            dec, pf = R.mm_bodies({"mode": "disagg"}, [1], 16, 1, "r", True)
            self.assertEqual(pf["top_logprobs_num"], 2)        # the registered value is 0 (probe: 2 kills the prefill tokenizer manager)
        self.assertEqual(R.mm_bodies({"mode": "disagg"}, [1], 16, 1, "r", True)[1]["top_logprobs_num"], 0)


class MMTest(Base):
    def test_disaggregated_burst_records_outputs_and_logprobs(self):
        seq = XLR.Seq("T_d0", 0)
        rec = R.mm_burst(self.ctx, self.disagg, 0, seq, 3, 1, True)
        self.assertIsNone(rec["error"])
        self.assertEqual(len(rec["requests"]), 4)
        self.assertEqual(sorted(r["i"] for r in rec["requests"]), [0, 1, 2, 3])
        self.assertEqual(len({r["room"] for r in rec["requests"]}), 4)
        for r in rec["requests"]:
            self.assertEqual(len(r["out_ids"]), 5)
            self.assertEqual(len(r["lp_tok"]), 5)
            self.assertEqual(len(r["lp_top"]), 5)
            self.assertEqual(r["lp_top"][0], [[0.0, 0], [0.0, 0]])      # the dummy first-token top-2 is kept RAW (the analysis filters it)
            self.assertEqual(len(r["lp_top"][1]), 2)
            self.assertNotIn(None, [x for e in r["lp_top"][1] for x in e[:2]])
        self.assertEqual({b["top_logprobs_num"] for b in self.fake.bodies["decode"]}, {2})
        self.assertEqual({b["top_logprobs_num"] for b in self.fake.bodies["prefill"]}, {0})
        self.assertEqual(len(self.fake.bodies["prefill"]), 4)
        self.assertEqual(rec["rep"], 3)
        self.assertIn("wall_ref", rec)

    def test_prompt_of_bundle_and_member_is_the_registered_one(self):
        rec = R.mm_burst(self.ctx, self.disagg, 0, XLR.Seq("T_d0", 0), 1, 1, False)
        sent = sorted(len(b["input_ids"]) for b in self.fake.bodies["decode"])
        self.assertEqual(sent, [64] * 4)
        self.assertEqual({tuple(b["input_ids"]) for b in self.fake.bodies["decode"]}, {tuple(G.mm_prompt(1, i)) for i in range(4)})

    def test_unified_burst_uses_the_unified_port_only(self):
        rec = R.mm_burst(self.ctx, self.unified, 0, XLR.Seq("T_u0", 0), 1, 0, True)
        self.assertIsNone(rec["error"])
        self.assertEqual(len(self.fake.bodies["unified"]), 4)
        self.assertEqual((self.fake.bodies["prefill"], self.fake.bodies["decode"]), ([], []))
        self.assertTrue(all(r["rid"].startswith("T_u0.a0.") for r in rec["requests"]))
        self.assertEqual({b["top_logprobs_num"] for b in self.fake.bodies["unified"]}, {2})
        self.assertTrue(all("room" not in r for r in rec["requests"]))

    def test_serial_bundle_is_one_at_a_time(self):
        rec = R.mm_serial_bundle(self.ctx, self.disagg, 0, XLR.Seq("T_d0", 0), 0)
        self.assertTrue(rec["serial"])
        t = [(r["t_send_ns"], r["t_end_ns"]) for r in rec["requests"]]
        self.assertTrue(all(t[i][1] <= t[i + 1][0] for i in range(len(t) - 1)))        # no overlap
        self.assertEqual(len(t), 4)

    def test_error_request_is_reported_and_stops_the_serial_bundle(self):
        with mock.patch.object(G, "MM_OUT", 5), mock.patch.object(R, "mm_request", lambda *a, **k: {"error": "boom", "seq": 1}):
            rec = R.mm_serial_bundle(self.ctx, self.disagg, 0, XLR.Seq("T_d0", 0), 0)
        self.assertEqual(rec["error"], "boom")
        self.assertEqual(len(rec["requests"]), 1)

    def test_prefill_post_failure_is_a_request_error(self):
        self.fake.sp.shutdown()
        self.fake.sp.server_close()
        rec = R.mm_request(self.ctx, self.disagg, 0, XLR.Seq("T_d0", 0), [1] * 64, False)
        self.assertIsNotNone(rec["pf_error"])
        self.assertIsNotNone(rec["error"])


class SessionDeathTest(Base):
    def test_log_patterns_hit_on_the_real_death_lines_and_not_on_healthy_logs(self):
        d = Path(self.tmp.name)
        (d / "dead.log").write_text((FIX / "session_death_lines.txt").read_text())
        (d / "ok.log").write_text((FIX / "decode_step_join_excerpt.txt").read_text() + (FIX / "prefill_req_time_stats.txt").read_text() +
                                  (FIX / "decode_req_time_stats.txt").read_text() + (FIX / "unified_req_time_stats.txt").read_text())
        w_dead, w_ok = R.LogWatch(d / "dead.log"), R.LogWatch(d / "ok.log")
        self.assertGreaterEqual(len(w_dead.poll()), 4)
        self.assertEqual(w_ok.poll(), [])
        self.assertEqual(w_dead.poll(), [])                                              # incremental: nothing new, nothing counted twice
        self.assertEqual({h["pattern"] for h in w_dead.hits} >= {"Losing connection with prefill instance", "TokenizerManager hit an exception"}, True)

    def test_the_captured_graph_list_is_read_from_the_real_boot_line(self):
        self.assertEqual(R.parse_graph_bs((FIX / "boot_graph_line.txt").read_text()), [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64])
        self.assertIsNone(R.parse_graph_bs("no such line"))

    def test_incremental_read_waits_for_a_whole_line(self):
        p = Path(self.tmp.name) / "x.log"
        p.write_text("ok line\nLosing connection with")
        w = R.LogWatch(p)
        self.assertEqual(w.poll(), [])
        with open(p, "a") as fh:
            fh.write(" prefill instance (bootstrap_addr: x), 1 requests affected\n")
        self.assertEqual(len(w.poll()), 1)

    def test_prefill_http_probe(self):
        servers = [FakeServer("prefill", Path(self.tmp.name) / "p.log"), FakeServer("decode", Path(self.tmp.name) / "d.log")]
        h = R.health(self.ctx, self.disagg, servers, [])
        self.assertTrue(h["prefill_http_ok"])
        self.assertFalse(R.health_bad(h))
        self.fake.metrics_ok = False
        h = R.health(self.ctx, self.disagg, servers, [])
        self.assertFalse(h["prefill_http_ok"])
        self.assertTrue(R.health_bad(h))
        self.assertTrue(R.health(self.ctx, self.unified, servers, [])["prefill_http_ok"])     # no probe for the unified server

    def program(self):
        return [{"kind": "conn_warm", "k": 0}, {"kind": "MM_rep", "rep": 1, "lp": False}, {"kind": "MM_rep", "rep": 3, "lp": True}, {"kind": "MM_serial"}]

    def spawn_factory(self, **kw):
        made = []

        def spawn(name, argv, env, log_path, stamp_path):
            s = FakeServer(name, log_path, **(kw.get(name) or {}))
            made.append(s)
            return s
        spawn.made = made
        return spawn

    def test_a_clean_boot_is_ok(self):
        self.ctx.spawn = self.spawn_factory()
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "0, 1410 MHz, 1215 MHz, 250 W, 40, 0x0000000000000000\n")
        with mock.patch.object(XS, "CONN_WARM_LEN", 64):
            boot = dict(self.disagg, program=self.program())
            r = R.run_boot_attempt(self.ctx, boot, Path(self.tmp.name) / "b", 0)
        self.assertEqual(r["status"], "OK", r)
        ev = [json.loads(x) for x in (Path(self.tmp.name) / "b" / "events.jsonl").read_text().splitlines()]
        self.assertEqual(sum(1 for e in ev if e["kind"] == "MM_BURST"), 2 * 2 + 2)           # rep 1, rep 3 (2 bundles each) + serial 2 bundles
        self.assertEqual(sum(1 for e in ev if e["kind"] == "HEALTH"), 4)                     # after rep 1, rep 3, the serial section, and at the end of the boot
        import xg_analyze as A                                                                # the runner's records are what the analyzer reads
        reqs = A.mm_requests(ev)
        self.assertEqual(len(reqs), 3 * 2 * 4)                                                # rep 1, rep 3 and serial x 2 bundles x 4 members
        self.assertEqual({k[0] for k in reqs}, {1, 3, "serial"})
        self.assertTrue(all(len(r["out_ids"]) == 5 for r in reqs.values()))
        self.assertTrue(all(r.get("lp_top") for k, r in reqs.items() if k[0] == 3))
        self.assertEqual(len(A.rep_outputs(reqs, 3)), 2 * 4)
        bj = json.loads((Path(self.tmp.name) / "b" / "boot.json").read_text())
        self.assertEqual(bj["captured_cuda_graph_bs"][:7], [1, 2, 4, 8, 12, 16, 24])
        self.assertIn("SGLANG_LOG_MS", bj["env_names"])

    def test_session_death_line_makes_the_attempt_not_ok(self):
        late = "[2026-11-23 07:10:20.322] Losing connection with prefill instance (bootstrap_addr: 127.0.0.1:8998), 1 requests affected\n"
        self.ctx.spawn = self.spawn_factory(decode={"late": late, "late_after": 12})
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        with mock.patch.object(XS, "CONN_WARM_LEN", 64):
            r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=self.program()), Path(self.tmp.name) / "b", 0)
        self.assertEqual(r["status"], "SESSION_DEAD", r)
        self.assertIn("Losing connection", r["reason"])
        self.assertEqual(json.loads((Path(self.tmp.name) / "b" / "result.json").read_text())["status"], "SESSION_DEAD")

    def test_prefill_http_death_makes_the_attempt_not_ok_even_if_requests_succeeded(self):
        self.ctx.spawn = self.spawn_factory()
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        orig = R.health

        def dying(ctx, boot, servers, watches):
            self.fake.metrics_ok = False
            return orig(ctx, boot, servers, watches)
        with mock.patch.object(XS, "CONN_WARM_LEN", 64), mock.patch.object(R, "health", dying):
            r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=self.program()), Path(self.tmp.name) / "b", 0)
        self.assertEqual(r["status"], "SESSION_DEAD")
        self.assertIn("http probe", r["reason"])

    def test_process_death_is_dead(self):
        self.ctx.spawn = self.spawn_factory(decode={"die_after": 15})
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        with mock.patch.object(XS, "CONN_WARM_LEN", 64):
            r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=self.program()), Path(self.tmp.name) / "b", 0)
        self.assertEqual(r["status"], "DEAD")

    def test_a_missing_graph_list_invalidates_the_boot(self):
        self.ctx.spawn = self.spawn_factory(decode={"graph": False})
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=self.program()), Path(self.tmp.name) / "b", 0)
        self.assertEqual(r["status"], "BOOT_INVALID")
        self.assertIn("12/16/24", r["reason"])

    def test_an_extra_graph_size_in_the_window_invalidates_the_boot(self):
        line = "[2026-11-23 07:11:56.440] Capture cuda graph bs [1, 2, 4, 8, 12, 16, 20, 24, 32, 64]\n"
        self.ctx.spawn = self.spawn_factory(decode={"graph_line": line})
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=self.program()), Path(self.tmp.name) / "b", 0)
        self.assertEqual(r["status"], "BOOT_INVALID")

    def decode_line(self, t):
        return time.strftime("[%Y-%m-%d %H:%M:%S", time.gmtime(t)) + ".123] Decode batch [5], #running-req: 1, #full token: 7, cuda graph: True, gen throughput (token/s): 1.0\n"

    def test_the_clock_pair_is_checked_at_the_first_warm_up(self):
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        prog = [{"kind": "conn_warm", "k": 0}, {"kind": "conn_warm", "k": 1}]
        with mock.patch.object(XS, "CONN_WARM_LEN", 64):
            self.ctx.spawn = self.spawn_factory(decode={"extra_log": self.decode_line(time.time())})
            ok = R.run_boot_attempt(self.ctx, dict(self.disagg, program=prog), Path(self.tmp.name) / "c1", 0)
            self.assertEqual(ok["status"], "OK", ok)
            ev = [json.loads(x) for x in (Path(self.tmp.name) / "c1" / "events.jsonl").read_text().splitlines()]
            self.assertLess(abs([e for e in ev if e["kind"] == "CLOCK_CHECK"][0]["offset_s"]), 20)
            self.ctx.spawn = self.spawn_factory(decode={"extra_log": self.decode_line(time.time() + 9 * 3600)})       # a server stamping local time (KST) is 9 h off
            bad = R.run_boot_attempt(self.ctx, dict(self.disagg, program=prog), Path(self.tmp.name) / "c2", 0)
        self.assertEqual(bad["status"], "BOOT_INVALID")
        self.assertIn("UTC", bad["reason"])
        self.assertIsNone(R.clock_pair_offset(Path(self.tmp.name) / "none.log", time.time()))

    def test_no_decode_line_after_the_first_warm_up_invalidates_the_boot_E(self):
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        self.ctx.spawn = self.spawn_factory(decode={"extra_log": "no decode lines here\n"})
        with mock.patch.object(XS, "CONN_WARM_LEN", 64):
            r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=[{"kind": "conn_warm", "k": 0}]), Path(self.tmp.name) / "e", 0)
        self.assertEqual(r["status"], "BOOT_INVALID")
        self.assertIn("cannot be checked", r["reason"])

    def test_mm_request_error_is_an_attempt_failure(self):
        self.ctx.spawn = self.spawn_factory()
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        self.fake.sd.shutdown()
        self.fake.sd.server_close()
        with mock.patch.object(XS, "CONN_WARM_LEN", 64):
            r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=[{"kind": "MM_rep", "rep": 1, "lp": False}]), Path(self.tmp.name) / "b", 0)
        self.assertEqual(r["status"], "MM_ERROR")

    def test_reboot_after_session_death_and_the_attempt_cap(self):
        late = "KVTransferError(bootstrap_room=1): Losing connection\n"
        calls = {"n": 0}

        def spawn(name, argv, env, log_path, stamp_path):
            attempt1 = ".attempt1" in str(log_path)
            kw = {} if (attempt1 or name != "decode") else {"late": late, "late_after": 12}
            calls["n"] += 1
            return FakeServer(name, log_path, **kw)
        self.ctx.spawn = spawn
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        boot = dict(self.disagg, program=self.program())
        with mock.patch.object(XS, "CONN_WARM_LEN", 64):
            state = {"reboots": 0}
            r = R.run_boot(self.ctx, boot, Path(self.tmp.name) / "o", state)
        self.assertEqual(r["status"], "done")
        self.assertEqual([a["status"] for a in r["attempts"]], ["SESSION_DEAD", "OK"])
        self.assertEqual(state["reboots"], 1)
        # the Job-wide cap: with no reboots left the dead boot stays INCOMPLETE and the second attempt is never started
        with mock.patch.object(XS, "CONN_WARM_LEN", 64), mock.patch.object(G, "MAX_REBOOTS_TOTAL", 0):
            r2 = R.run_boot(self.ctx, dict(boot, boot_id="T_d1"), Path(self.tmp.name) / "o2", {"reboots": 0})
        self.assertEqual(r2["status"], "INCOMPLETE")
        self.assertEqual([a["status"] for a in r2["attempts"]], ["SESSION_DEAD", "NOT_RETRIED_REBOOT_CAP"])
        # the per-boot attempt limit
        with mock.patch.object(XS, "CONN_WARM_LEN", 64), mock.patch.object(G, "MAX_ATTEMPTS", 1):
            r3 = R.run_boot(self.ctx, dict(boot, boot_id="T_d2"), Path(self.tmp.name) / "o3", {"reboots": 0})
        self.assertEqual(r3["status"], "INCOMPLETE")
        self.assertEqual(len(r3["attempts"]), 1)


class RPhaseTest(Base):
    def run_phase(self, out_long=6, sleep_scale=1.0, lens=(64, 128, 128, 64), name="r"):
        self.ctx.spawn = lambda name_, argv, env, log_path, stamp_path: FakeServer(name_, log_path)
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "0, 1410 MHz, 1215 MHz, 250 W, 40, 0x0\n1, 1395 MHz, 1215 MHz, 300 W, 55, 0x80\n")
        self.ctx.sleep = lambda s_: time.sleep(min(s_, 0.002) * sleep_scale)
        prog = [{"kind": "R_phase", "b": 2, "blocks": [{"L": x, "K": 1} for x in lens]}]
        with mock.patch.object(G, "N_BG", 5000), mock.patch.object(L, "OUT_LONG", out_long):
            r = R.run_boot_attempt(self.ctx, dict(self.disagg, program=prog), Path(self.tmp.name) / name, 0)
        self.assertEqual(r["status"], "OK", r)
        return [json.loads(x) for x in (Path(self.tmp.name) / name / "events.jsonl").read_text().splitlines()]

    def test_events_carry_the_clock_pair_and_phases_the_gpu_snapshot(self):
        ev = self.run_phase()
        evs = [e for e in ev if e["kind"] == "R_event"]
        self.assertEqual(len(evs), 4)
        for e in evs:
            self.assertLessEqual(abs(e["wall_ref"]["wall_s"] - time.time()), 30)
            self.assertLessEqual(e["wall_ref"]["perf_ns"], e["t_send_ns"])
        marks = {e["name"]: e for e in ev if e["kind"] == "MARK" and e["name"].startswith("R_phase")}
        self.assertEqual(set(marks), {"R_phase_start", "R_phase_end"})
        self.assertEqual(len(marks["R_phase_start"]["smi"]["rows"]), 2)
        self.assertEqual(sum(1 for e in ev if e["kind"] == "HEALTH"), 4 + 1)                 # after every event + boot end
        self.assertTrue([e for e in ev if e["kind"] == "BG_EPOCH_START"][0]["wall_ref"])

    def test_the_background_is_renewed_after_every_two_events_whatever_they_take_A(self):
        shapes = {}
        for out_long, scale in ((3, 0.7), (4, 0.8), (5, 0.9), (6, 1.0), (14, 1.2)):                # event time scales ~0.5x .. 2.3x (OUT_LONG steps) and the sleeps scaled
            ev = self.run_phase(out_long=out_long, sleep_scale=scale, name=f"r{out_long}")
            shapes[(out_long, scale)] = ([(e["epoch"], e["epoch_pos"], e["L"]) for e in ev if e["kind"] == "R_event"],
                                         [e["epoch"] for e in ev if e["kind"] == "BG_EPOCH_START"])
        want = ([(1, 0, 64), (1, 1, 128), (2, 0, 128), (2, 1, 64)], [1, 2])
        self.assertTrue(all(v == want for v in shapes.values()), shapes)
        self.assertTrue(all(e["epoch_pos"] == e["k"] % 2 for e in self.run_phase(name="rk") if e["kind"] == "R_event"))

    def test_a_background_that_died_is_not_replaced_inside_an_epoch(self):
        with mock.patch.object(XLR.Bg, "live", lambda self: False):
            ev = self.run_phase(name="rd")
        self.assertEqual([e["epoch"] for e in ev if e["kind"] == "BG_EPOCH_START"], [1, 2])     # still two epochs of two events, no mid-epoch renewal
        self.assertEqual([e["epoch"] for e in ev if e["kind"] == "R_event"], [1, 1, 2, 2])

    def test_the_epoch_uses_the_grid_background_length_not_the_earlier_jobs(self):
        with mock.patch.object(L, "N_BG", 7):                                                      # xl_spec.N_BG must not leak in
            ev = self.run_phase(name="rn")
        n = [json.loads(x) for x in gzip.open(Path(self.tmp.name) / "rn" / "bg" / "bg_b2_e1.jsonl.gz", "rt")]
        self.assertGreater(max(c[1] for r in n for c in r["chunks"]), 7)


class JobTest(Base):
    def test_a_plan_with_problems_aborts(self):
        plan = G.make_plan()
        plan["boots"][0]["kind"] = "G"
        with self.assertRaises(RuntimeError) as c:
            R.run_job(self.ctx, plan, Path(self.tmp.name) / "o")
        self.assertIn("ABORT_PLAN", str(c.exception))

    def test_nonempty_raw_aborts(self):
        o = Path(self.tmp.name) / "o"
        (o / "boots" / "x").mkdir(parents=True)
        with self.assertRaises(RuntimeError) as c:
            R.run_job(self.ctx, G.make_plan(), o)
        self.assertIn("ABORT_RAW_NOT_EMPTY", str(c.exception))

    def test_job_runs_gate_and_boots_in_plan_order(self):
        plan = G.make_plan()
        plan["boots"] = plan["boots"][:1]
        for b in plan["boots"]:
            b["program"] = [{"kind": "conn_warm", "k": 0}]
        order = []

        def spawn(name, argv, env, log_path, stamp_path):
            order.append(Path(log_path).parent.name)
            return FakeServer(name, log_path)
        self.ctx.spawn = spawn
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        self.ctx.base_env = {"PATH": "/bin"}
        gate_reqs = [{"phase": "gate", "L": 64, "tag": "gate", "k": 0, "out_tokens": 4}]
        for g in plan["gate"]:
            g["requests"] = gate_reqs
        plan_ok = dict(plan)
        with mock.patch.object(G, "plan_problems", lambda p: []), mock.patch.object(XS, "gate_keys", lambda: ["64:0"]), \
                mock.patch.object(XR, "collect_env", lambda ctx: {}), mock.patch.object(XS, "CONN_WARM_LEN", 64):
            res = R.run_job(self.ctx, plan_ok, Path(self.tmp.name) / "o")
        self.assertEqual([r["status"] for r in res], ["done"])
        rd = json.loads((Path(self.tmp.name) / "o" / "RUN_DONE.json").read_text())
        self.assertEqual(rd["reboots_used"], 0)
        gate = json.loads((Path(self.tmp.name) / "o" / "gate.json").read_text())
        self.assertIn("nvlink", gate["paths"])
        self.assertTrue(order[0].startswith("XGRID_gate_"))                                  # the gate boots come first


if __name__ == "__main__":
    unittest.main()
