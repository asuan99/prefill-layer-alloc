"""CPU tests of the xfer-load runner (results/xfer_load/xl_runner.py) against local fake prefill/decode HTTP servers: chunk stamping, dual send,
bursts, background epochs with abort, events, a whole boot attempt (files, marks, void steps, process death).  No GPU, no SGLang."""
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
sys.path.insert(0, os.path.join(ENG, "results", "xfer_load"))
import xl_runner as R  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_runner as XR  # noqa: E402
import xt_spec as XS  # noqa: E402


class Fake:
    """prefill + decode fake.  Decode streams max_new_tokens tokens (2 ms apart) with cumulative output_ids, ends early on /abort_request."""

    def __init__(self, fail_len=None):
        self.abort = threading.Event()
        self.n_prefill = 0
        self.sum_ms = 0.0
        self.aborts = 0
        self.fail_len = fail_len
        fake = self

        class P(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                txt = (f'sglang:kv_transfer_latency_ms_bucket{{le="10.0",m="x"}} {fake.n_prefill}.0\n'
                       f'sglang:kv_transfer_latency_ms_bucket{{le="+Inf",m="x"}} {fake.n_prefill}.0\n'
                       f'sglang:kv_transfer_latency_ms_sum{{m="x"}} {fake.sum_ms}\nsglang:kv_transfer_latency_ms_count{{m="x"}} {fake.n_prefill}.0\n')
                self.send_response(200)
                self.end_headers()
                self.wfile.write(txt.encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                time.sleep(0.01)
                fake.n_prefill += 1
                fake.sum_ms += 5.0
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"text": "", "output_ids": [1], "meta_info": {}}).encode())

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
                if fake.fail_len and len(body["input_ids"]) == fake.fail_len:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b"boom")
                    return
                n = body["sampling_params"]["max_new_tokens"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                time.sleep(0.01)
                ids = []
                for i in range(1, n + 1):
                    if fake.abort.is_set() and n > 1000:
                        break
                    ids.append(100 + i % 7)
                    fin = {"type": "length", "length": n} if i == n else None
                    obj = {"text": "x" * i, "output_ids": list(ids), "meta_info": {"completion_tokens": i, "finish_reason": fin, "e2e_latency": 0.1}}
                    try:
                        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                        self.wfile.flush()
                    except OSError:
                        return
                    time.sleep(0.002)
                    if fake.abort.is_set() and n > 1000:
                        break
                if fake.abort.is_set() and n > 1000:
                    obj = {"text": "", "output_ids": ids, "meta_info": {"completion_tokens": len(ids), "finish_reason": {"type": "abort"}}}
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.sp, self.sd = ThreadingHTTPServer(("127.0.0.1", 0), P), ThreadingHTTPServer(("127.0.0.1", 0), D)
        self.pp, self.dp = self.sp.server_address[1], self.sd.server_address[1]
        for s in (self.sp, self.sd):
            threading.Thread(target=s.serve_forever, daemon=True).start()

    def close(self):
        for s in (self.sp, self.sd):
            s.shutdown()
            s.server_close()


class FakeServer:
    def __init__(self, name, log_path, alive_calls=None):
        self.name, self.log_path, self._calls, self._lim = name, Path(log_path), 0, alive_calls
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("max_total_num_tokens=1964172, chunked_prefill_size=-1, max_running_requests=64, context_len=66560, available_gpu_mem=22.7 GB\n"
                                 "Mamba Cache is allocated. max_mamba_cache_size: 64, conv_state size: 0.1GB\n" + XS.READY_MARK + "\n")

    def alive(self):
        self._calls += 1
        return self._lim is None or self._calls <= self._lim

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
        for p in (mock.patch.object(XS, "PREFILL_PORT", self.fake.pp), mock.patch.object(XS, "DECODE_PORT", self.fake.dp),
                  mock.patch.object(L, "N_BG", 60), mock.patch.object(L, "NEED_TOK", 15), mock.patch.object(L, "RAMP_STAGGER_S", 0.0),
                  mock.patch.object(L, "SETTLE_S", 0.0), mock.patch.object(L, "quiet_s", lambda *a, **k: 0.0), mock.patch.object(L, "S_GAP_S", 0.0),
                  mock.patch.object(L, "OUT_LONG", 6), mock.patch.object(L, "OUT_S", 4)):
            p.start()
            self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ctx = R.make_ctx("py", "/v", self.tmp.name, engine_tree=False, sleep=lambda s: time.sleep(min(s, 0.002)))
        self.boot = {"boot_id": "T_b0", "model": "nano", "path": "tcp", "mode": "disagg"}


class ClientTest(Base):
    def test_stream_ts_stamps_every_chunk_and_reads_token_counts(self):
        body = R.body_for([1, 2, 3], 7, 5)
        d = self.ctx.client.stream_ts(self.fake.dp, body)
        self.assertIsNone(d["error"])
        self.assertEqual([n for _, n in d["chunks"]], list(range(1, 8)))
        ts = [t for t, _ in d["chunks"]]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(d["finish"], "length")
        self.assertEqual(len(d["last"]["output_ids"]), 7)
        self.assertGreaterEqual(d["first_ns"], d["t0_ns"])

    def test_stream_ts_error_is_recorded_not_raised(self):
        f2 = Fake(fail_len=3)
        self.addCleanup(f2.close)
        d = self.ctx.client.stream_ts(f2.dp, R.body_for([1, 2, 3], 5, 1))
        self.assertIn("500", d["error"])

    def test_dual_send(self):
        r = R.dual_send(self.ctx, [1] * 10, 5, 11)
        self.assertIsNone(r["pf_error"])
        self.assertIsNone(r["dec_error"])
        self.assertEqual(r["out_tokens"], 5)
        self.assertLessEqual(r["t_send_ns"], r["t_pf_resp_ns"])
        self.assertLess(r["t_dec_first_ns"], r["t_dec_end_ns"])

    def test_dual_send_records_the_ids_and_the_first_16_hash(self):
        r = R.dual_send(self.ctx, [1] * 10, 20, 13)
        self.assertEqual(r["out_tokens"], 20)
        self.assertEqual(len(r["out_ids"]), 20)
        self.assertEqual(r["out_sha"], XS.ids_sha(r["out_ids"]))
        self.assertEqual(r["out_sha16"], XS.ids_sha(r["out_ids"][:16]))
        r2 = R.dual_send(self.ctx, [1] * 10, 12, 14)                          # shorter than 16: the prefix hash is the whole output
        self.assertEqual(r2["out_sha16"], r2["out_sha"])
        r3 = R.dual_send(self.ctx, [1] * 10, 5, 15, keep_last=False)          # background streams keep nothing
        self.assertNotIn("out_ids", r3)

    def test_the_final_chunk_is_parsed_once_and_after_the_stream_ended(self):
        """Arrival stamps are taken in the read loop before any parsing; the only JSON parse of a stream payload happens once, after end_ns is stamped (so adding out_ids to the
        record cannot move any chunk stamp: it is a list reference + one 16-token hash after the stream)."""
        calls = []
        real = json.loads

        def spy(x, *a, **k):
            if isinstance(x, (bytes, bytearray)) and b"output_ids" in x:
                calls.append(time.perf_counter_ns())
            return real(x, *a, **k)
        with mock.patch.object(R.json, "loads", spy):
            d = self.ctx.client.stream_ts(self.fake.dp, R.body_for([1, 2, 3], 9, 21))
        self.assertEqual(len(calls), 1)                                        # 9 chunks, one parse
        self.assertGreaterEqual(calls[0], d["end_ns"])
        self.assertGreaterEqual(calls[0], d["chunks"][-1][0])
        self.assertEqual(len(d["last"]["output_ids"]), 9)

    def test_hist_buckets_and_delta(self):
        m0 = R.scrape(self.ctx)
        R.dual_send(self.ctx, [1] * 10, 2, 12)
        m1 = R.scrape(self.ctx)
        d = R.delta(m0, m1)
        self.assertEqual(d["xfer"], [5.0, 1.0])
        self.assertEqual(d["buckets"].get("10.0"), 1.0)
        self.assertLess(m0["t_ns"], m1["t_ns"])


class BurstEventTest(Base):
    def test_burst(self):
        seq = R.Seq("T", 0)
        rec = R.run_burst(self.ctx, self.boot, 0, seq, 64, 3, 0, "meas")
        self.assertIsNone(rec["error"])
        self.assertEqual(rec["kv_xfer_count"], 3.0)
        self.assertEqual(len(rec["requests"]), 3)
        self.assertEqual(len({r["room"] for r in rec["requests"]}), 3)
        self.assertTrue(all(r["out_tokens"] == 4 for r in rec["requests"]))

    def test_burst_error_is_reported(self):
        f2 = Fake(fail_len=64)
        self.addCleanup(f2.close)
        with mock.patch.object(XS, "DECODE_PORT", f2.dp), mock.patch.object(XS, "PREFILL_PORT", f2.pp):
            rec = R.run_burst(self.ctx, self.boot, 0, R.Seq("T", 0), 64, 2, 0, "meas")
        self.assertIsNotNone(rec["error"])

    def test_bg_epoch_ramp_count_abort_dump(self):
        seq = R.Seq("T", 0)
        with mock.patch.object(L, "N_BG", 5000):
            bg = R.Bg(self.ctx, self.boot, 0, seq, 3, 1, Path(self.tmp.name) / "bg")
            self.assertTrue(bg.wait_settled(timeout=10))
            self.assertTrue(bg.live())
            self.assertTrue(all(n > 0 for n in bg.counts()))
            info = bg.stop()
            self.assertTrue(info["abort_sent"])
            self.assertFalse(info["drained_naturally"])
            self.assertFalse(bg.live())
            d = bg.dump()
        self.assertEqual(d["n_streams"], 3)
        rows = [json.loads(x) for x in gzip.open(Path(self.tmp.name) / "bg" / d["file"], "rt")]
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["rec"]["finish"] == "abort" for r in rows))
        self.assertEqual(len({r["room"] for r in rows}), 3)

    def test_event_with_background(self):
        seq = R.Seq("T", 0)
        with mock.patch.object(L, "N_BG", 5000):
            bg = R.Bg(self.ctx, self.boot, 0, seq, 2, 1, Path(self.tmp.name) / "bg")
            self.assertTrue(bg.wait_settled(timeout=10))
            ev = R.run_event(self.ctx, self.boot, 0, seq, 64, 2, 0, bg)
            bg.stop()
        self.assertIsNone(ev["error"])
        self.assertEqual(ev["kv_xfer_count"], 1.0)
        self.assertTrue(ev["bg_alive_before"] and ev["bg_alive_after"])
        self.assertTrue(all(a <= b for a, b in zip(ev["bg_n_before"], ev["bg_n_after"])))
        self.assertEqual(len(ev["chunks"]), 6)
        self.assertLessEqual(ev["t_send_ns"], ev["t_pf_resp_ns"])

    def test_bg_alive_before_is_read_before_the_long_request_is_sent(self):
        """audit m2: `bg_alive_before` used to be read after the long request had finished.  A stub background records the prefill-server request count at every live() call."""
        fake = self.fake

        class Stub:
            b = 2

            def __init__(self):
                self.calls = []

            def counts(self):
                return [0, 0]

            def live(self):
                self.calls.append(fake.n_prefill)
                return True
        stub = Stub()
        n0 = fake.n_prefill
        ev = R.run_event(self.ctx, self.boot, 0, R.Seq("T", 0), 64, 2, 0, stub)
        self.assertEqual(stub.calls, [n0, n0 + 1])                 # first call before the long request reached the prefill server, second after it
        self.assertTrue(ev["bg_alive_before"] and ev["bg_alive_after"])


class BootAttemptTest(Base):
    def program(self):
        return [{"kind": "conn_warm", "k": 0}, {"kind": "bg_warm"}, {"kind": "len_warm", "L": 64}, {"kind": "shape_warm", "L": 64, "n": 2},
                {"kind": "S_cell", "L": 64, "n": 2, "reps": 2}, {"kind": "S_cell", "L": 64, "n": 1, "reps": 1},
                {"kind": "R_phase", "b": 2, "blocks": [{"L": 64, "K": 3}, {"L": 96, "K": 2}]}, {"kind": "R_phase", "b": 0, "blocks": [{"L": 64, "K": 2}]}]

    def run_attempt(self, spawn=None, program=None):
        self.ctx.spawn = spawn or (lambda name, argv, env, log, stamp: FakeServer(name, log))
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        b = dict(self.boot, program=program or self.program())
        bdir = Path(self.tmp.name) / "raw" / "boots" / "T_b0.attempt0"
        r = R.run_boot_attempt(self.ctx, b, bdir, 0)
        evs = [json.loads(x) for x in (bdir / "events.jsonl").read_text().splitlines()] if (bdir / "events.jsonl").exists() else []
        return r, bdir, evs

    def test_whole_attempt_files_and_counts(self):
        with mock.patch.object(L, "N_BG", 5000):
            r, bdir, evs = self.run_attempt()
        self.assertEqual(r["status"], "OK", r)
        kinds = [e["kind"] for e in evs]
        self.assertEqual(kinds.count("R_event"), 7)
        self.assertEqual(kinds.count("S_rep"), 1 + 2 + 1)                          # shape warm + 2 reps + 1 rep
        self.assertEqual(kinds.count("WARM"), 3)
        self.assertGreaterEqual(kinds.count("BG_EPOCH_START"), 1)
        self.assertEqual(kinds.count("BG_EPOCH_START"), kinds.count("BG_EPOCH_END"))
        self.assertTrue(any(f.name.startswith("bg_b2_e") for f in (bdir / "bg").iterdir()))
        self.assertFalse(any(f.name.startswith("bg_b0") for f in (bdir / "bg").iterdir()))     # b=0 has no background
        self.assertTrue(all(e["alive_prefill"] for e in evs))
        boot = json.loads((bdir / "boot.json").read_text())
        self.assertIn("threads_per_queue", boot["transfer_threads"])
        self.assertEqual(boot["extra_server_flags"], ["--enable-request-time-stats-logging"])
        marks = [e["name"] for e in evs if e["kind"] == "MARK"]
        self.assertEqual(marks.count("R_phase_start"), 2)
        self.assertIn("cgroup", next(e for e in evs if e["kind"] == "MARK"))
        meas = [e for e in evs if e["kind"] == "S_rep" and e["phase"] == "meas"]
        self.assertEqual([(e["n"], e["rep"]) for e in meas], [(2, 0), (2, 1), (1, 0)])
        self.assertEqual(sum(1 for e in evs if e["kind"] == "R_event" and e["b"] == 0), 2)
        self.assertTrue(all(e["epoch"] >= 1 for e in evs if e["kind"] == "R_event" and e["b"] == 2))

    def test_epoch_is_renewed_when_the_leading_stream_runs_low(self):
        with mock.patch.object(L, "N_BG", 40), mock.patch.object(L, "NEED_TOK", 25), mock.patch.object(L, "OUT_LONG", 6):
            r, bdir, evs = self.run_attempt(program=[{"kind": "R_phase", "b": 2, "blocks": [{"L": 64, "K": 8}]}])
        self.assertEqual(r["status"], "OK", r)
        self.assertGreaterEqual(sum(1 for e in evs if e["kind"] == "BG_EPOCH_START"), 2)
        self.assertEqual(sum(1 for e in evs if e["kind"] == "R_event"), 8)
        # every event ran while all background streams were alive on both sides
        self.assertTrue(all(e["bg_alive_before"] and e["bg_alive_after"] for e in evs if e["kind"] == "R_event" and not e["error"]))

    def test_quiet_interval_is_sized_for_the_next_event_and_the_epoch_start_gets_one(self):
        """D1 (rev1): the idle time after an event is quiet_s(next event's length); the first event of an epoch also waits quiet_s (its sham windows need room)."""
        calls, slept = [], []
        orig_sleep = self.ctx.sleep

        def q(model, path, L_, b):
            calls.append((model, path, L_, b))
            return 7.5 if L_ == 96 else 5.5
        self.ctx.sleep = lambda s: (slept.append(s), orig_sleep(s))[1]
        with mock.patch.object(L, "N_BG", 5000), mock.patch.object(L, "quiet_s", q):
            r, bdir, evs = self.run_attempt(program=[{"kind": "R_phase", "b": 2, "blocks": [{"L": 64, "K": 2}, {"L": 96, "K": 2}]}])
        self.assertEqual(r["status"], "OK", r)
        self.assertEqual([c[2] for c in calls], [64, 64, 96, 96, 96])           # epoch start (event 0), then after events 0..3 for events 1, 2, 3, 3(last)
        self.assertTrue(all(c[3] == 2 and c[0] == "nano" and c[1] == "tcp" for c in calls))
        self.assertEqual([s for s in slept if s in (5.5, 7.5)], [5.5, 5.5, 7.5, 7.5, 7.5])

    def test_error_in_one_step_is_void_not_fatal(self):
        f2 = Fake(fail_len=96)
        self.addCleanup(f2.close)
        with mock.patch.object(XS, "DECODE_PORT", f2.dp), mock.patch.object(XS, "PREFILL_PORT", f2.pp), mock.patch.object(L, "N_BG", 5000):
            r, bdir, evs = self.run_attempt(program=[{"kind": "S_cell", "L": 96, "n": 2, "reps": 2}, {"kind": "S_cell", "L": 64, "n": 1, "reps": 1}])
        self.assertEqual(r["status"], "OK")
        self.assertEqual(len(r["void_steps"]), 1)
        self.assertEqual(sum(1 for e in evs if e["kind"] == "S_rep" and e["phase"] == "meas" and not e["error"]), 1)

    def test_memory_skip_is_recorded(self):
        pool_log = lambda name, argv, env, log, stamp: FakeServer(name, log)  # noqa: E731
        with mock.patch.object(L, "MEM_USE_LIMIT", 1e-9):
            r, bdir, evs = self.run_attempt(spawn=pool_log, program=[{"kind": "S_cell", "L": 64, "n": 2, "reps": 2}])
        self.assertEqual(len(r["void_steps"]), 1)
        self.assertIn("SKIPPED_MEM", r["void_steps"][0]["reason"])
        self.assertEqual(sum(1 for e in evs if e["kind"] == "S_rep"), 0)

    def test_process_death_ends_the_attempt_as_dead(self):
        spawn = lambda name, argv, env, log, stamp: FakeServer(name, log, alive_calls=(12 if name == "decode" else None))  # noqa: E731
        r, bdir, evs = self.run_attempt(spawn=spawn, program=[{"kind": "len_warm", "L": 64}] * 12)
        self.assertEqual(r["status"], "DEAD")
        self.assertIn("decode", r["reason"])

    def test_death_retry_then_incomplete(self):
        self.ctx.spawn = lambda name, argv, env, log, stamp: FakeServer(name, log, alive_calls=(3 if name == "decode" else None))
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        out = Path(self.tmp.name) / "raw"
        b = dict(self.boot, program=[{"kind": "len_warm", "L": 64}] * 6)
        res = R.run_boot(self.ctx, b, out)
        self.assertEqual(res["status"], "INCOMPLETE")
        self.assertEqual([a["status"] for a in res["attempts"]], ["DEAD", "DEAD"])
        self.assertTrue(XR.decode_death(res))

    def test_boot_with_too_small_decode_mamba_pool_is_invalid(self):
        def spawn(name, argv, env, log, stamp):
            s = FakeServer(name, log)
            s.log_path.write_text(s.log_path.read_text().replace("max_mamba_cache_size: 64", "max_mamba_cache_size: 4"))
            return s
        r, bdir, evs = self.run_attempt(spawn=spawn)
        self.assertEqual(r["status"], "BOOT_INVALID")
        self.assertEqual(evs, [])

    def test_gate_style_boot_records_token_ids(self):
        self.ctx.spawn = lambda name, argv, env, log, stamp: FakeServer(name, log)
        self.ctx.run_cmd = lambda argv, timeout=60: (0, "")
        b = {"boot_id": "T_gate", "model": "nano", "path": "tcp", "mode": "disagg",
             "requests": [{"phase": "gate", "L": 64, "tag": "gate", "k": 0, "out_tokens": 5}]}
        bdir = Path(self.tmp.name) / "g"
        r = R.run_boot_attempt(self.ctx, b, bdir, 0)
        self.assertEqual(r["status"], "OK")
        rec = json.loads((bdir / "events.jsonl").read_text().splitlines()[0])
        self.assertEqual(len(rec["out_ids"]), 5)

    def test_server_command_has_the_logging_flag_and_no_secret(self):
        seen = {}

        def spawn(name, argv, env, log, stamp):
            seen[name] = (argv, env)
            return FakeServer(name, log)
        self.ctx.base_env["HF_TOKEN"] = "secret"
        self.run_attempt(spawn=spawn, program=[{"kind": "conn_warm", "k": 0}])
        for role in ("prefill", "decode"):
            self.assertIn("--enable-request-time-stats-logging", seen[role][0])
            self.assertNotIn("HF_TOKEN", seen[role][1])


class CpuArithmeticTest(unittest.TestCase):
    def test_default_pool_arithmetic(self):
        with mock.patch("os.cpu_count", return_value=96), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_DISAGGREGATION_THREAD_POOL_SIZE", None)
            os.environ.pop("SGLANG_DISAGGREGATION_QUEUE_SIZE", None)
            a = R.transfer_thread_arithmetic()
        self.assertEqual((a["pool_size"], a["queues"], a["threads_per_queue"]), (6, 4, 1))     # min(max(4, 48//8), 12) = 6 ; 6 // 4 = 1
        with mock.patch("os.cpu_count", return_value=128):
            os.environ.pop("SGLANG_DISAGGREGATION_THREAD_POOL_SIZE", None)
            self.assertEqual(R.transfer_thread_arithmetic()["threads_per_queue"], 2)


if __name__ == "__main__":
    unittest.main()
