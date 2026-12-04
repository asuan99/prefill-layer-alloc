"""Synthetic pieces for the preempt harness tests: a trace file, a fake SGLang HTTP engine (stream /generate with meta_info.total_retractions, /metrics, /flush_cache,
/abort_request, wall-clock log lines) and a fake process handle.  No GPU, no SGLang."""
import hashlib
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PF = ENG / "results" / "preempt"
for p in (str(PF), str(ENG / "results" / "xfer_time")):
    if p not in sys.path:
        sys.path.insert(0, p)


def make_trace(path, n=1200, dur_s=60, seed=3, group=10):
    """Mooncake-like trace: timestamps quantized to 1 s groups of ~`group` requests, 512-token hash blocks, block 0 shared by all, ~30 % of requests continue the previous request's blocks."""
    rng = random.Random(seed)
    rows, nxt, prev = [], 1, [0]
    for i in range(n):
        ts = (i * dur_s // n) * 1000
        L = rng.choice([200, 600, 1100, 1700, 2600])
        nb = -(-L // 512)
        if rng.random() < 0.3 and len(prev) >= 2:
            ids = prev[:min(len(prev), nb)] + []
            while len(ids) < nb:
                ids.append(nxt)
                nxt += 1
        else:
            ids = [0]
            while len(ids) < nb:
                ids.append(nxt)
                nxt += 1
        prev = ids
        rows.append({"timestamp": ts, "input_length": L, "output_length": rng.choice([8, 12, 16, 20]), "hash_ids": ids})
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest(), rows


def utc_stamp(t=None):
    t = time.time() if t is None else t
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1000):03d}"


class FakeEngine:
    """cap = concurrent decoders (the rest wait = queue); per-token sleep `tok_s`; retraction injection for the request with index == conc-1 (rid suffix) when `force_interval`."""

    def __init__(self, logpath, cap=1000, tok_s=0.001, force_interval=None, pause_s=0.3, radix=True, with_metrics=True, flush_fail_n=0, eager_counters=False, silent_force=False):
        self.logpath, self.cap, self.tok_s, self.force_interval, self.pause_s = Path(logpath), cap, tok_s, force_interval, pause_s
        self.radix, self.with_metrics = radix, with_metrics
        self.flush_fail_n = flush_fail_n                    # /flush_cache answers 400 this many times first (SGLang: not idle / pending requests)
        self.eager_counters = eager_counters                # True = the old (wrong) fake: retraction counters exposed at 0 from the first scrape
        self.silent_force = silent_force                    # forced retraction happens (counters, stall) but the log line is not written
        self.counters_live = False                          # SGLang creates the retraction Counter children lazily: no value line before the first retraction (audit r1 B1)
        self.flushes = 0
        self.events = []                                    # ("flush", t) / ("req", rid) in arrival order
        self.sem = threading.Semaphore(cap)
        self.lock = threading.Lock()
        self.inflight = self.waiting = 0
        self.m = {"req": 0.0, "in": 0.0, "out": 0.0, "prompt": 0.0}
        self.abort = threading.Event()
        self.log_lock = threading.Lock()
        self.bodies = []
        self.stop_flag = threading.Event()
        self.httpd = None

    def log(self, msg, t=None):
        with self.log_lock, open(self.logpath, "a") as fh:
            fh.write(f"[{utc_stamp(t)}] {msg}\n")

    def start(self):
        eng = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/metrics":
                    body = "# HELP x\n"
                    if eng.with_metrics:
                        body += f'sglang:num_running_reqs{{model_name="m"}} {float(eng.inflight)}\nsglang:prompt_tokens_total{{model_name="m"}} {eng.m["prompt"]}\n'
                        if eng.counters_live or eng.eager_counters:
                            body += (f'sglang:num_retracted_requests_total{{model_name="m"}} {eng.m["req"]}\nsglang:num_retracted_input_tokens_total{{model_name="m"}} {eng.m["in"]}\n'
                                     f'sglang:num_retracted_output_tokens_total{{model_name="m"}} {eng.m["out"]}\n')
                    self._send(200, body.encode())
                else:
                    self._send(200, b"ok")

            def _send(self, code, b):
                self.send_response(code)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                ln = int(self.headers["Content-Length"])
                raw = self.rfile.read(ln)
                if self.path == "/flush_cache":
                    with eng.lock:
                        eng.events.append(("flush", time.time()))
                        if eng.flush_fail_n > 0:
                            eng.flush_fail_n -= 1
                            return self._send(400, b"Cache not flushed because there are pending requests")
                        eng.flushes += 1
                    return self._send(200, b"flushed")
                if self.path == "/abort_request":
                    eng.abort.set()
                    threading.Timer(0.5, eng.abort.clear).start()
                    return self._send(200, b"ok")
                body = json.loads(raw)
                eng.bodies.append({k: v for k, v in body.items() if k != "input_ids"} | {"n_in": len(body["input_ids"])})
                with eng.lock:
                    eng.events.append(("req", body.get("rid", "")))
                n = body["sampling_params"]["max_new_tokens"]
                rid = body.get("rid", "")
                idx = int(rid.rsplit(".", 1)[-1]) if rid.rsplit(".", 1)[-1].isdigit() else -1
                forced = eng.force_interval is not None and ".L" in rid and idx == 7
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                with eng.lock:
                    eng.waiting += 1
                eng.sem.acquire()
                with eng.lock:
                    eng.waiting -= 1
                    eng.inflight += 1
                    eng.m["prompt"] += len(body["input_ids"])
                eng.log(f"Req Time Stats(rid={rid}, input len={len(body['input_ids'])}, output len={n}, type=unified): queue_duration=12.5ms, forward_duration=3.0ms, start_time={time.time():.6f}")
                retr, ids = 0, []
                try:
                    for i in range(1, n + 1):
                        if eng.abort.is_set() and not forced:
                            fin = {"type": "abort"}
                            obj = {"text": "", "output_ids": ids, "meta_info": {"completion_tokens": i - 1, "total_retractions": retr, "finish_reason": fin}}
                            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                            break
                        if forced and i % eng.force_interval == 0 and i < n:
                            if not eng.silent_force:                      # scheduler.py:2620-2626: one line "Testing retraction. #retracted_reqs: N, #new_tokens_gained: X"
                                eng.log("Testing retraction. #retracted_reqs: 1, #new_tokens_gained: 100")
                            retr += 1
                            eng.counters_live = True
                            eng.m["req"] += 1
                            eng.m["in"] += len(body["input_ids"])
                            eng.m["out"] += i
                            time.sleep(eng.pause_s)
                        time.sleep(eng.tok_s)
                        ids.append(100 + (len(body["input_ids"]) + i) % 11)
                        meta = {"completion_tokens": i, "total_retractions": retr, "finish_reason": {"type": "length", "length": n} if i == n else None}
                        obj = {"text": "x", "output_ids": list(ids), "meta_info": meta}
                        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass
                finally:
                    with eng.lock:
                        eng.inflight -= 1
                    eng.sem.release()

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        threading.Thread(target=self._stats_loop, daemon=True).start()

    def _stats_loop(self):
        while not self.stop_flag.is_set():
            with self.lock:
                q, r = self.waiting, self.inflight
            self.log(f"Decode batch, #running-req: {r}, #full token: 0, full token usage: 0.10, mamba num: {r}, mamba usage: 0.05, cuda graph: True, "
                     f"gen throughput (token/s): 100.0, #queue-req: {q}, ")
            time.sleep(0.05)

    def stop(self):
        self.stop_flag.set()
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


class FakeProc:
    """ProcessServer stand-in: `alive`, `stop`, `log_path`, `log_tail`, `returncode`, `name`."""

    def __init__(self, name, engine, log_path):
        self.name, self.engine, self.log_path = name, engine, Path(log_path)
        self._alive = True

    def alive(self):
        return self._alive

    def returncode(self):
        return None if self._alive else 1

    def stop(self, grace=0):
        self._alive = False
        self.engine.stop()

    def kill(self):
        self._alive = False

    def log_tail(self, n=25):
        return self.log_path.read_text(errors="replace").splitlines()[-n:]


BOOT_LOG = ("server_args=ServerArgs(model_path='m', disable_radix_cache={dr}, chunked_prefill_size=8192, max_running_requests=45)\n"
            "max_total_num_tokens={pool}, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=45, context_len={ctx}\n"
            "max_mamba_cache_size: 136\nCapture cuda graph end. Time elapsed: 5.0 s\nThe server is fired up and ready to roll!\n")


def make_spawn(created, pool=4_000_000, ctx_len=131072, cap=1000, tok_s=0.001, pause_s=0.3, fail_boots=0, no_graph=False, with_metrics=True, no_ctx_line=False, **eng_kw):
    """ctx.spawn replacement.  `created` collects (name, argv, env, engine).  The first `fail_boots` spawns die before ready (BOOT_FAIL path)."""
    state = {"n": 0}

    def spawn(name, argv, env, log_path, stamp_path):
        state["n"] += 1
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        forced = env.get("SGLANG_TEST_RETRACT") == "1"
        interval = int(env["SGLANG_TEST_RETRACT_INTERVAL"]) if forced else None
        radix = "--disable-radix-cache" not in argv
        eng = FakeEngine(log_path, cap=cap, tok_s=tok_s, force_interval=interval, pause_s=pause_s, radix=radix, with_metrics=with_metrics, **eng_kw)
        created.append((name, list(argv), dict(env), eng))
        if state["n"] <= fail_boots:
            Path(log_path).write_text("starting\nTraceback: boom\n")
            p = FakeProc(name, eng, log_path)
            p._alive = False
            return p
        text = BOOT_LOG.format(dr=str(not radix), pool=pool, ctx=ctx_len)
        if "--max-mamba-cache-size" in argv:          # capsep arms (PREREG_PREEMPT_CAPSEP rev0): realized slots / cap follow the engine rule for radix OFF + explicit slots
            slots = int(argv[argv.index("--max-mamba-cache-size") + 1])
            cap_ = int(argv[argv.index("--max-running-requests") + 1]) if "--max-running-requests" in argv else 10 ** 9
            cap_ = min(cap_, slots // (1 if not radix else 3))
            text = text.replace("max_mamba_cache_size: 136", f"max_mamba_cache_size: {slots}").replace("max_running_requests=45", f"max_running_requests={cap_}")
        if no_ctx_line:
            text = text.replace(", context_len=" + str(ctx_len), "")
        if no_graph:
            text = text.replace("Capture cuda graph end. Time elapsed: 5.0 s\n", "")
        Path(log_path).write_text(text)
        Path(stamp_path).write_text(json.dumps({"engine_tree": "pristine", "engine_tree_root": None, "engine_tree_manifest_sha256": "abc"}))
        eng.start()
        import pf_spec
        pf_spec.PORT = eng.port                      # the harness reads S.PORT at call time
        return FakeProc(name, eng, log_path)
    return spawn


def fake_run_cmd(argv, timeout=60):
    if argv and argv[0] == "nvidia-smi":
        if any(a.startswith("--query-gpu") for a in argv):
            return 0, "0, GPU-abc, NVIDIA A100-SXM4-80GB, 580.178.04, 1410 MHz, 1410 MHz, 200 W, 400 W, 400 W, 40, 0x0000000000000000\n"
        return 0, "GPU 0: A100\n"
    return 0, json.dumps({"python": "3.12", "packages": {"sglang": "0.5.10"}}) + "\n"
