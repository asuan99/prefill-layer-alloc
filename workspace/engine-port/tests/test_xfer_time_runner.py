"""CPU tests of the KV 전달 시간 runner (xfer_time/xt_runner.py): metrics parsing, request loop, process death -> INVALID + one retry,
gate, raw layout, HTTP client against a local fake server.  No GPU, no SGLang."""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ENG, "results", "xfer_time"))
import xt_runner as R  # noqa: E402
import xt_spec as S  # noqa: E402

PROM = """# HELP sglang:kv_transfer_latency_ms x
# TYPE sglang:kv_transfer_latency_ms histogram
sglang:kv_transfer_latency_ms_bucket{le="1.0",model_name="m"} 0.0
sglang:kv_transfer_latency_ms_bucket{le="+Inf",model_name="m"} 3.0
sglang:kv_transfer_latency_ms_sum{model_name="m"} 30.5
sglang:kv_transfer_latency_ms_count{model_name="m"} 3.0
sglang:per_stage_req_latency_seconds_sum{model_name="m",stage="prefill_forward"} 1.5
sglang:per_stage_req_latency_seconds_count{model_name="m",stage="prefill_forward"} 3.0
sglang:per_stage_req_latency_seconds_sum{model_name="m",stage="prefill_bootstrap"} 0.25
sglang:per_stage_req_latency_seconds_count{model_name="m",stage="prefill_bootstrap"} 3.0
sglang:per_stage_req_latency_seconds_sum{model_name="m",tp_rank="1",stage="prefill_forward"} 0.5
sglang:per_stage_req_latency_seconds_count{model_name="m",tp_rank="1",stage="prefill_forward"} 1.0
sglang:num_running_reqs{model_name="m"} 0.0
garbage line
"""


class FakeServer:
    def __init__(self, name, log_path, ready=True, die=False):
        self.name, self.log_path, self._alive, self.stopped = name, Path(log_path), True, False
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["boot", "max_total_num_tokens=1964172, chunked_prefill_size=-1, max_running_requests=64, context_len=66560, available_gpu_mem=22.73 GB",
                 "Mamba Cache is allocated. max_mamba_cache_size: 64, conv_state size: 0.12GB"]
        if ready:
            lines.append(S.READY_MARK)
        self.log_path.write_text("\n".join(lines) + "\n")
        if die:
            self._alive = False

    def alive(self):
        return self._alive

    def returncode(self):
        return None if self._alive else -9

    def stop(self, grace=0):
        self.stopped = True
        self._alive = False

    def log_tail(self, n=25):
        return self.log_path.read_text().splitlines()[-n:]


class FakeClient:
    """Counts requests; metrics grow by one transfer + one prefill_forward per disagg request.  `kill(n, server)` marks a server dead
    after the n-th disagg/unified request of this client (counted across boots)."""

    def __init__(self, xfer_ms=10.0, kill_at=None, error_at=None, wrong_len_at=None, out_fn=None):
        self.n, self.sum_ms, self.cnt, self.xfer_ms = 0, 0.0, 0.0, xfer_ms
        self.kill_at, self.error_at, self.wrong_len_at, self.servers = kill_at, error_at, wrong_len_at, []
        self.out_fn = out_fn or (lambda ids, n, port: [(sum(ids) + i) % 997 for i in range(n)])

    def get(self, port, path, timeout=0):
        return (f'sglang:kv_transfer_latency_ms_sum{{a="b"}} {self.sum_ms}\nsglang:kv_transfer_latency_ms_count{{a="b"}} {self.cnt}\n'
                f'sglang:per_stage_req_latency_seconds_sum{{stage="prefill_forward"}} {self.cnt * 0.5}\n'
                f'sglang:per_stage_req_latency_seconds_count{{stage="prefill_forward"}} {self.cnt}\n')

    def post(self, port, body, timeout=0):
        return 0.25, {"output_ids": []}

    def stream(self, port, body, timeout=0):
        self.n += 1
        if self.error_at == self.n:
            raise TimeoutError("decode hung")
        if self.kill_at == self.n:
            for s in self.servers:
                if s.name in ("decode", "unified"):
                    s._alive = False
        n = body["sampling_params"]["max_new_tokens"]
        if "bootstrap_room" in body:
            self.sum_ms += self.xfer_ms
            self.cnt += 1
        out = self.out_fn(body["input_ids"], n, port)
        if self.wrong_len_at == self.n:
            out = out[:-1]
        return 0.1, 0.4, {"output_ids": out}


def make_ctx(tmp, client, ready=True, die_boots=()):
    spawned = []

    def spawn(name, argv, env, log_path, stamp_path):
        idx = len(spawned)
        s = FakeServer(name, log_path, ready=ready)
        client.servers.append(s)
        spawned.append({"name": name, "argv": argv, "env": env, "log": str(log_path)})
        return s

    ctx = R.Ctx("/py", "/variant", str(tmp / "cache"), base_env={"PATH": "/x", "HF_TOKEN": "secret", "VESSLCTL_ACCESS_TOKEN": "t", "PDMUX_COMMIT": "c"},
                client=client, spawn=spawn, run_cmd=lambda argv, timeout=60: (0, "0, 1410 MHz\n1, 1410 MHz\n"),
                sleep=lambda s: None, engine_tree=False)
    ctx.spawned = spawned
    return ctx


def tiny_boot(path="tcp", mode="disagg", n=5, L=16, bid="XFER_t"):
    reqs = [{"phase": "conn_warm", "L": L, "tag": "conn", "k": 0, "out_tokens": 16}]
    reqs += [{"phase": "meas", "L": L, "tag": "m", "k": i, "out_tokens": 16} for i in range(n)]
    return {"boot_id": bid, "model": "nano", "path": path, "mode": mode, "requests": reqs, "block": 0, "lengths": [L]}


class PromTest(unittest.TestCase):
    def test_parse_and_totals(self):
        s = R.parse_prom(PROM)
        self.assertTrue(any(n == "sglang:kv_transfer_latency_ms_sum" and v == 30.5 for n, _, v in s))
        snap = R.snapshot_from_text(PROM)
        self.assertEqual(snap["xfer"], [30.5, 3.0])
        self.assertEqual(snap["stages"]["prefill_forward"], [2.0, 4.0])      # two label series summed
        self.assertEqual(snap["stages"]["prefill_bootstrap"], [0.25, 3.0])

    def test_delta(self):
        a = R.snapshot_from_text(PROM)
        b = {"xfer": [41.0, 4.0], "stages": {"prefill_forward": [2.6, 5.0], "prefill_bootstrap": [0.25, 3.0], "new_stage": [0.1, 1.0]}}
        d = R.snapshot_delta(a, b)
        self.assertEqual(d["xfer"], [10.5, 1.0])
        self.assertAlmostEqual(d["stages"]["prefill_forward"][0], 0.6)
        self.assertEqual(d["stages"]["prefill_forward"][1], 1.0)
        self.assertNotIn("prefill_bootstrap", d["stages"])                   # unchanged stages are dropped
        self.assertEqual(d["stages"]["new_stage"], [0.1, 1.0])

    def test_boot_log_facts(self):
        f = R.parse_boot_log(FakeServer("p", Path(tempfile.mkdtemp()) / "l.log").log_path.read_text())
        self.assertEqual((f["max_total_num_tokens"], f["max_mamba_cache_size"], f["max_running_requests"]), (1964172, 64, 64))
        self.assertTrue(f["ready"])
        self.assertEqual(f["available_gpu_mem_gb"], 22.73)


class RequestLoopTest(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)

    def tearDown(self):
        self._t.cleanup()

    def test_good_boot(self):
        c = FakeClient(xfer_ms=12.5)
        ctx = make_ctx(self.tmp, c)
        r = R.run_boot_attempt(ctx, tiny_boot(), self.tmp / "b", 0)
        self.assertEqual((r["status"], r["n_done"], r["n_total"]), ("OK", 6, 6))
        recs = [json.loads(x) for x in (self.tmp / "b" / "requests.jsonl").read_text().splitlines()]
        self.assertEqual(len(recs), 6)
        m = recs[1]
        self.assertEqual(m["phase"], "meas")
        self.assertAlmostEqual(m["kv_xfer_ms"], 12.5)
        self.assertEqual(m["kv_xfer_count"], 1.0)
        self.assertEqual(m["stages"]["prefill_forward"][1], 1.0)
        self.assertTrue(m["alive_prefill"] and m["alive_decode"])
        self.assertEqual((m["in_tokens"], m["out_tokens"]), (16, 16))
        self.assertTrue(all(s.stopped for s in c.servers))
        self.assertTrue((self.tmp / "b" / "boot.json").exists() and (self.tmp / "b" / "clk_snapshots.json").exists())
        self.assertEqual(json.loads((self.tmp / "b" / "boot.json").read_text())["env_path_names"], {"MC_FORCE_TCP": "1"})

    def test_server_processes_get_no_secret_and_split_caches(self):
        c = FakeClient()
        ctx = make_ctx(self.tmp, c)
        R.run_boot_attempt(ctx, tiny_boot(path="nvlink"), self.tmp / "b", 0)
        self.assertEqual([x["name"] for x in ctx.spawned], ["prefill", "decode"])
        for x in ctx.spawned:
            self.assertNotIn("HF_TOKEN", x["env"])
            self.assertNotIn("VESSLCTL_ACCESS_TOKEN", x["env"])
            self.assertNotIn("PDMUX_COMMIT", x["env"])
            self.assertEqual(x["env"]["MC_INTRANODE_NVLINK"], "1")
        self.assertNotEqual(ctx.spawned[0]["env"]["TRITON_CACHE_DIR"], ctx.spawned[1]["env"]["TRITON_CACHE_DIR"])

    def test_process_death_is_invalid_and_retried_once(self):
        c = FakeClient(kill_at=3)                         # decode dies on the 3rd request of the first attempt
        ctx = make_ctx(self.tmp, c)
        res = R.run_boot(ctx, tiny_boot(), self.tmp)
        self.assertEqual(res["status"], "done")
        self.assertEqual([a["status"] for a in res["attempts"]], ["DEAD", "OK"])
        a0 = json.loads((self.tmp / "boots" / "XFER_t.attempt0" / "result.json").read_text())
        self.assertEqual((a0["status"], a0["at_seq"]), ("DEAD", 2))
        self.assertIn("decode", a0["reason"])
        recs0 = [json.loads(x) for x in (self.tmp / "boots" / "XFER_t.attempt0" / "requests.jsonl").read_text().splitlines()]
        self.assertFalse(recs0[-1]["alive_decode"])       # the dying request is recorded as such
        self.assertTrue((self.tmp / "boots" / "XFER_t.attempt1" / "requests.jsonl").exists())
        self.assertEqual(len(ctx.spawned), 4)             # two servers per attempt

    def test_two_dead_attempts_leave_the_boot_incomplete(self):
        class Always(FakeClient):
            def stream(self, port, body, timeout=0):
                for s in self.servers:
                    if s.name == "decode":
                        s._alive = False
                return super().stream(port, body, timeout)
        c = Always()
        res = R.run_boot(make_ctx(self.tmp, c), tiny_boot(), self.tmp)
        self.assertEqual(res["status"], "INCOMPLETE")
        self.assertEqual(len(res["attempts"]), 2)
        self.assertEqual(R.exit_code([res]), 17)
        self.assertEqual(R.exit_code([{"status": "done"}]), 0)

    def test_error_in_warmup_ends_the_attempt_but_a_measured_length_only_voids_itself(self):
        r = R.run_boot_attempt(make_ctx(self.tmp, FakeClient(error_at=1)), tiny_boot(), self.tmp / "e", 0)       # conn_warm request fails
        self.assertEqual(r["status"], "ERROR")
        self.assertIn("TimeoutError", r["reason"])
        two = tiny_boot()
        two["requests"] += [{"phase": "meas", "L": 32, "tag": "m", "k": i, "out_tokens": 16} for i in range(3)]
        r = R.run_boot_attempt(make_ctx(self.tmp, FakeClient(error_at=2)), two, self.tmp / "m", 0)               # first measured request fails
        self.assertEqual(r["status"], "OK")                                                                      # servers alive: the boot goes on
        self.assertEqual([x["L"] for x in r["invalid_lengths"]], [16])
        recs = [json.loads(x) for x in (self.tmp / "m" / "requests.jsonl").read_text().splitlines()]
        self.assertEqual([x["L"] for x in recs if x["phase"] == "meas" and not x["error"]], [32, 32, 32])      # L=16 was skipped after the error
        r = R.run_boot_attempt(make_ctx(self.tmp, FakeClient(wrong_len_at=2)), tiny_boot(), self.tmp / "w", 0)
        self.assertEqual(r["status"], "OK")
        self.assertIn("OUT_TOKENS", r["invalid_lengths"][0]["reason"])

    def test_gate_error_still_ends_the_attempt(self):
        b = tiny_boot()
        b["requests"] = [{"phase": "gate", "L": 16, "tag": "gate", "k": 0, "out_tokens": 8}]
        r = R.run_boot_attempt(make_ctx(self.tmp, FakeClient(error_at=1)), b, self.tmp / "g", 0)
        self.assertEqual(r["status"], "ERROR")

    def test_decode_pool_without_64_mamba_slots_invalidates_the_boot_before_any_request(self):
        c = FakeClient()
        ctx = make_ctx(self.tmp, c)
        real = ctx.spawn

        def spawn(name, argv, env, log_path, stamp):
            s = real(name, argv, env, log_path, stamp)
            if name == "decode":
                s.log_path.write_text(s.log_path.read_text().replace("max_mamba_cache_size: 64", "max_mamba_cache_size: 32"))
            return s
        ctx.spawn = spawn
        r = R.run_boot_attempt(ctx, tiny_boot(), self.tmp / "b", 0)
        self.assertEqual(r["status"], "BOOT_INVALID")
        self.assertEqual(c.n, 0)
        self.assertFalse((self.tmp / "b" / "requests.jsonl").exists())

    def test_boot_that_never_gets_ready_is_retried(self):
        ctx = make_ctx(self.tmp, FakeClient(), ready=False)
        ticks = iter(range(0, 10000, 400))
        ctx.now = lambda: next(ticks)
        res = R.run_boot(ctx, tiny_boot(), self.tmp)
        self.assertEqual([a["status"] for a in res["attempts"]], ["BOOT_FAIL", "BOOT_FAIL"])
        self.assertIn("TIMEOUT", res["attempts"][0]["reason"])


class GateTest(unittest.TestCase):
    def test_compare(self):
        keys = ["1:0", "1:1"]
        ok = {"1:0": [1, 2], "1:1": [3]}
        self.assertEqual(R.compare_gate(ok, dict(ok), keys)["status"], "PASS")
        bad = R.compare_gate(ok, {"1:0": [1, 9], "1:1": [3]}, keys)
        self.assertEqual((bad["status"], bad["mismatch"]), ("FAIL", ["1:0"]))
        self.assertEqual(R.compare_gate(ok, {"1:0": [1, 2]}, keys)["status"], "ERROR")

    def _plan(self):
        p = S.make_plan()
        gate_reqs = [{"phase": "gate", "L": 16, "tag": "gate", "k": i, "out_tokens": 8} for i in range(2)]
        for b in p["gate"]:
            b["requests"] = gate_reqs if b["mode"] == "unified" else p["gate"][1]["requests"][:3] + gate_reqs
        return p

    def test_gate_pass_and_one_path_fails(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(S, "GATE_LENGTHS", (16,)), mock.patch.object(S, "GATE_PROMPTS", 2), mock.patch.object(S, "GATE_LONG_LENGTHS", ()):
            tmp = Path(t)

            def out_fn(ids, n, port):                       # the NVLink path (decode on GPU 1 via 'nvlink' boots) corrupts one token
                base = [(sum(ids) + i) % 997 for i in range(n)]
                if self.corrupt and port == S.DECODE_PORT:
                    base[-1] += 1
                return base
            self.corrupt = False
            c = FakeClient(out_fn=out_fn)
            ctx = make_ctx(tmp, c)
            real_spawn = ctx.spawn

            def spawn(name, argv, env, log_path, stamp):   # corrupt only boots whose env selects nvlink
                self.corrupt = "MC_INTRANODE_NVLINK" in env
                return real_spawn(name, argv, env, log_path, stamp)
            ctx.spawn = spawn
            g = R.run_gate(ctx, self._plan(), tmp)
            self.assertEqual(g["paths"]["tcp"]["status"], "PASS")
            self.assertEqual(g["paths"]["nvlink"]["status"], "FAIL")
            self.assertEqual(g["invalid_paths"], ["nvlink"])
            self.assertEqual(json.loads((tmp / "gate.json").read_text())["invalid_paths"], ["nvlink"])

    def test_gate_without_reference_marks_every_path_invalid(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(S, "GATE_LENGTHS", (16,)), mock.patch.object(S, "GATE_PROMPTS", 2), mock.patch.object(S, "GATE_LONG_LENGTHS", ()):
            tmp = Path(t)
            ctx = make_ctx(tmp, FakeClient(), ready=False)
            ticks = iter(range(0, 100000, 400))
            ctx.now = lambda: next(ticks)
            g = R.run_gate(ctx, self._plan(), tmp)
            self.assertEqual(g["invalid_paths"], ["nvlink", "tcp"])


class EarlyAbortTest(unittest.TestCase):
    def test_two_decode_deaths_stop_the_job(self):
        class Dying(FakeClient):
            def stream(self, port, body, timeout=0):
                for sv in self.servers:
                    if sv.name == "decode":
                        sv._alive = False
                return super().stream(port, body, timeout)
        with tempfile.TemporaryDirectory() as t, mock.patch.object(S, "plan_problems", lambda p: []):
            tmp = Path(t)
            plan = S.make_plan()
            plan["gate"] = []
            for b in plan["boots"]:
                b["requests"] = tiny_boot()["requests"][:3]
            # no gate boots in this plan: the reference is missing, which only marks paths invalid
            res = R.run_job(make_ctx(tmp, Dying()), plan, tmp / "raw", with_gate=False)
            self.assertEqual([b["status"] for b in res], ["INCOMPLETE", "INCOMPLETE"] + ["NOT_RUN"] * 6)
            done = json.loads((tmp / "raw" / "RUN_DONE.json").read_text())
            self.assertEqual(done["aborted"], "EARLY_ABORT_DECODE_DEATH")
            self.assertEqual(R.exit_code(res), 17)

    def test_one_death_does_not_stop_the_job(self):
        self.assertFalse(R.decode_death({"status": "done", "attempts": []}))
        self.assertTrue(R.decode_death({"status": "INCOMPLETE", "attempts": [{"status": "DEAD", "reason": "process dead: ['decode']"}]}))
        self.assertFalse(R.decode_death({"status": "INCOMPLETE", "attempts": [{"status": "ERROR", "reason": "x"}]}))


class JobTest(unittest.TestCase):
    def test_run_job_layout_and_no_resume(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(S, "GATE_LENGTHS", (16,)), mock.patch.object(S, "GATE_PROMPTS", 2), mock.patch.object(S, "GATE_LONG_LENGTHS", ()), \
                mock.patch.object(S, "plan_problems", lambda p: []):
            tmp = Path(t)
            plan = S.make_plan()
            gate_reqs = [{"phase": "gate", "L": 16, "tag": "gate", "k": i, "out_tokens": 8} for i in range(2)]
            for b in plan["gate"]:
                b["requests"] = gate_reqs
            for b in plan["boots"]:
                b["requests"] = tiny_boot()["requests"][:3]
            ctx = make_ctx(tmp, FakeClient())
            res = R.run_job(ctx, plan, tmp / "raw")
            self.assertEqual([b["status"] for b in res], ["done"] * 8)
            raw = tmp / "raw"
            for f in ("plan.json", "env.json", "gate.json", "RUN_DONE.json"):
                self.assertTrue((raw / f).exists(), f)
            self.assertEqual(len(list((raw / "boots").glob("*.attempt0"))), 11)       # 3 gate + 8 measurement boots
            done = json.loads((raw / "RUN_DONE.json").read_text())
            self.assertEqual(done["gate_invalid_paths"], [])
            with self.assertRaises(RuntimeError):                                       # a Job never resumes or pools
                R.run_job(make_ctx(tmp, FakeClient()), plan, raw)

    def test_unregistered_plan_is_refused(self):
        p = S.make_plan()
        p["boots"] = p["boots"][:-1]
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(RuntimeError):
                R.run_job(make_ctx(Path(t), FakeClient()), p, Path(t) / "raw")


class SpawnTest(unittest.TestCase):
    def test_engine_tree_wrapper_command(self):
        captured = {}

        class P:
            def __init__(self, name, cmd, env, log_path):
                captured.update(cmd=cmd, env=env)
        ctx = R.Ctx("/opt/sg312-venv/bin/python", "/v", "/c", base_env={"PATH": "/x"})
        with mock.patch.object(R, "ProcessServer", P):
            ctx._spawn("prefill", ["-m", "sglang.launch_server", "--port", "1"], {"PATH": "/x"}, "/l", "/stamp.json")
        cmd = captured["cmd"]
        self.assertEqual(cmd[:3], ["python3", "-I", "-S"])
        self.assertTrue(cmd[3].endswith("scripts/vessl/engine_tree.py"))
        self.assertEqual(cmd[4:7], ["boot", "--stamp", "/stamp.json"])
        self.assertEqual(cmd[7], "--")
        self.assertEqual(cmd[8], "/opt/sg312-venv/bin/python")
        self.assertEqual(captured["env"]["PDMUX_ENGINE_TREE"], "pristine")

    def test_process_server_stop(self):
        with tempfile.TemporaryDirectory() as t:
            code = f"import time;print({S.READY_MARK!r},flush=True);time.sleep(60)"
            srv = R.ProcessServer("x", [sys.executable, "-c", code], dict(os.environ), Path(t) / "x.log")
            try:
                for _ in range(100):
                    if S.READY_MARK in srv.log_path.read_text():
                        break
                    import time
                    time.sleep(0.1)
                self.assertTrue(srv.alive())
                self.assertIn(S.READY_MARK, "\n".join(srv.log_tail()))
            finally:
                srv.stop(grace=5)
            self.assertFalse(srv.alive())


class _H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = PROM.encode()
        self.send_response(200 if self.path == "/metrics" else 404)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(n))
        self.send_response(200)
        if req.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ids in ([5], [5, 6], [5, 6, 7]):             # cumulative output_ids, like SGLang's default streaming
                self.wfile.write(b"data: " + json.dumps({"output_ids": ids, "meta_info": {}}).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.end_headers()
            self.wfile.write(json.dumps({"output_ids": [1, 2]}).encode())


class HttpTest(unittest.TestCase):
    def test_client_against_local_server(self):
        srv = HTTPServer(("127.0.0.1", 0), _H)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            c = R.HttpClient()
            port = srv.server_address[1]
            self.assertEqual(R.snapshot_from_text(c.get(port, "/metrics"))["xfer"], [30.5, 3.0])
            with self.assertRaises(RuntimeError):
                c.get(port, "/nope")
            t, js = c.post(port, {"input_ids": [1]})
            self.assertEqual(js["output_ids"], [1, 2])
            ttft, e2e, last = c.stream(port, {"input_ids": [1]})
            self.assertEqual(last["output_ids"], [5, 6, 7])
            self.assertTrue(0 <= ttft <= e2e)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
