"""CPU tests of the layerchunk correctness gate collection harness (results/layerchunk_gate/lcg_spec.py, lcg_runner.py, lcg_job.sh, lcg_mkseal.sh).  PREREG_LCGATE rev1.1.
No GPU, no SGLang: a loopback fake server (HTTP: /generate SSE + batch, /abort_request, /flush_cache, /pause_generation, /update_weights_from_disk, /get_load, /health, /server_info) drives a fake
single-thread scheduler that writes the engine's JSONL records (boot / cell / chunk_end / abort_inflight / reject_request / refuse_* / summary, fields as layerchunk.py writes them) and server.log lines.
The fake's env handling goes through the REAL layerchunk.LayerChunkConfig.from_env, so an env the engine would reject (preempt flags, a knob without PDMUX_LAYERCHUNK=1, a mutation without its gate)
makes the fake boot die here too.

  spec     : 20 boots in order, trees, plans, FORCE strings (2+k / 10:14:64 / 3:14:<D> / 4:14:16), every l an interior cut of its plan (layerchunk's own validation), laddered candidates, env
             (health generation 0, ms log, no PDMUX_PREEMPT_*, mutation names from the engine constants), registered values pinned to the PREREG text, seal-check fails on open placeholders
  runner   : realization bookkeeping on synthetic records, validity (sec 2), env scrub, JSONL follower
  fake job : every scene end to end (G6, S, M, REF, I with warmup -> A -> B and JSONL-following abort timing, R, G9, mutation boots), candidate retries, death evidence, resume, rc codes
  job sh   : gating, exclusivity, sealed refusals, test-mode return-code handling, a GPU visible refuses a test-mode run
Run with PYTHONDONTWRITEBYTECODE=1.
"""
import hashlib
import http.server
import json
import os
import queue
import re
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ENG = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LG = ENG / "results" / "layerchunk_gate"
sys.path.insert(0, str(LG))
import lcg_spec as S  # noqa: E402
import lcg_runner as R  # noqa: E402

LC = S.LC
PREREG = next(LG.glob("PREREG_LCGATE_rev1.1_*.html"))
PREREG_TEXT = PREREG.read_text()


# ====================================================================================================================== fake engine + server
class Req:
    def __init__(self, rid, ids, max_new, body):
        self.rid, self.ids, self.max_new, self.body = rid, ids, max_new, body
        self.n = len(ids)
        self.sha = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
        self.tokens, self.lps, self.done, self.finish, self.cached, self.done_tokens = [], [], False, None, 0, 0
        self.to_finish, self.cond, self.error = False, threading.Condition(), None

    def tok(self, j):
        x = int(hashlib.sha256(f"{self.sha}:{j}".encode()).hexdigest()[:8], 16)
        return 1000 + x % 100000, -((x % 997) + 1) / 1000.0

    def add_token(self):
        t, lp = self.tok(len(self.tokens))
        with self.cond:
            self.tokens.append(t)
            self.lps.append(lp)
            self.cond.notify_all()

    def finish_with(self, kind, error=None):
        with self.cond:
            self.finish, self.error, self.done = {"type": kind}, error, True
            self.cond.notify_all()


class FakeEngine:
    N_LAYERS, CHUNK, CELL_S = 56, 8192, 0.002

    def __init__(self, cfg, log_path, jsonl_path, opts):
        self.cfg, self.opts, self.log_path = cfg, opts, log_path
        self.q, self.waiting, self.running, self.active = queue.Queue(), [], [], None
        self.ordinal, self.paused, self.dead, self.stop_flag, self.cache, self.hits, self.summary_dirty = 0, False, False, False, {}, [], False
        self.c = {k: 0 for k in ("chunks", "cells", "interleaves", "interleave_skipped_empty", "stops", "reinits", "aborted_inflight", "mut_stash", "mut_reinit_skipped",
                                 "rejected_requests", "stock_fallback", "refused_inflight", "refused_flush", "pause_downgraded")}
        self.cells = LC.LayerPlan.parse(cfg.plan.spec).cells(self.N_LAYERS) if cfg else None
        self.sink = open(jsonl_path, "a", buffering=1) if (cfg and cfg.log_path) else None
        self.thread = threading.Thread(target=self.loop, daemon=True)
        # decode step: slow where a registered window depends on A (or a decoder) still running when B's stop comes, fast elsewhere (test run time)
        self.DEC_S = opts.get("dec_s", 0.003 if (cfg and cfg.force) else 0.0003)

    # -- records
    def emit(self, ev, **kw):
        if self.sink:
            self.sink.write(json.dumps({"ev": ev, "t": time.perf_counter(), "wall": time.time(), **kw}, sort_keys=True) + "\n")

    def log(self, text):
        with open(self.log_path, "a") as fh:
            fh.write(text + "\n")

    def start(self):
        if self.cfg:
            self.emit("boot", plan=self.cfg.plan.spec, config=self.cfg.echo(), n_layers=self.N_LAYERS, cells=[list(c) for c in self.cells])
            self.log(f"[2026-12-21 00:00:00 TP0] PDMUX layerchunk ON plan={self.cfg.plan.spec} cells={list(self.cells)} config={{}}")
        self.thread.start()
        w = Req("warmup", [10, 11, 12], 8, {})
        self.q.put(("gen", w))
        w.cond.acquire()
        w.cond.wait_for(lambda: w.done, 30)
        w.cond.release()

    # -- messages (engine thread)
    def drain(self):
        while True:
            try:
                m = self.q.get_nowait()
            except queue.Empty:
                return
            kind = m[0]
            if kind == "gen":
                self.on_gen(m[1])
            elif kind == "abort":
                self.on_abort(m[1])
            elif kind == "flush":
                m[1].put(self.on_flush())
            elif kind == "update":
                m[1].put(self.on_update())
            elif kind == "pause":
                self.paused = True
            elif kind == "continue":
                self.paused = False

    def refusal(self, req):
        b, sp = req.body, req.body.get("sampling_params") or {}
        bad = []
        if b.get("return_logprob") and 0 <= int(b.get("logprob_start_len", -1)) < req.n:
            bad.append("input-token logprobs")
        if sp.get("max_new_tokens") == 0:
            bad.append("prefill-only request (max_new_tokens=0)")
        if sp.get("regex") is not None:
            bad.append("grammar")
        return bad

    def on_gen(self, req):
        if self.cfg:
            bad = self.refusal(req)
            if bad:
                self.c["rejected_requests"] += 1
                self.emit("reject_request", rid=req.rid, why=bad)
                if self.opts.get("stock_fallback_on_reject") and req.max_new == 0:
                    self.c["stock_fallback"] += 1
                    self.emit("stock_fallback", why=["prefill-only request"], rids=[req.rid])
                req.finish_with("abort", error="PDMUX layerchunk: request unsupported")
                return
        self.waiting.append(req)

    def on_abort(self, rid):
        for r in list(self.waiting):
            if r.rid.startswith(rid):
                self.waiting.remove(r)
                r.finish_with("abort")
        a = self.active
        if a and a["req"].rid.startswith(rid) and not a["req"].to_finish:
            a["req"].to_finish = True
            if self.cfg:
                self.c["aborted_inflight"] += 1
                self.emit("abort_inflight", rid=a["req"].rid, ord=a["ord"], next_cell=a["idx"])
        for r in list(self.running):
            if r.rid.startswith(rid):
                self.running.remove(r)
                r.finish_with("abort")

    def on_flush(self):
        if self.active and self.cfg:
            self.c["refused_flush"] += 1
            self.emit("refuse_flush", ord=self.active["ord"])
            return False
        return True

    def on_update(self):
        if self.active and self.cfg:
            self.c["refused_inflight"] += 1
            self.emit("refuse_inflight", req="UpdateWeightFromDiskReqInput", ord=self.active["ord"], next_cell=self.active["idx"])
            return False
        return True

    # -- scheduler
    def loop(self):
        while not self.stop_flag:
            self.drain()
            if self.dead:
                return
            if self.paused:
                time.sleep(0.001)
            elif self.active:
                self.step_cell()
            elif self.waiting:
                self.form()
            elif self.running:
                self.decode_iter()
                time.sleep(self.DEC_S)
            else:
                if self.cfg and self.summary_dirty:
                    self.summary_dirty = False
                    self.emit("summary", why="idle", c=dict(self.c))
                time.sleep(0.001)

    def form(self):
        req = self.waiting.pop(0)
        if req.done_tokens == 0:
            req.cached = min(self.cache.get(req.sha, 0), ((req.n - 1) // self.CHUNK) * self.CHUNK)
            req.done_tokens = req.cached
        length = min(self.CHUNK, req.n - req.done_tokens)
        final = req.done_tokens + length == req.n
        if not self.cfg:
            time.sleep(self.CELL_S)
            self.finish_chunk(req, length, final)
            return
        ordinal = self.ordinal
        self.ordinal += 1
        f = self.cfg.force
        stop = f.layer if (f is not None and f.selects(ordinal, None)) else None
        self.c["chunks"] += 1
        self.summary_dirty = True
        self.active = {"req": req, "ord": ordinal, "idx": 0, "pending": 0, "dirty": False, "since": 0, "interleaved": 0, "reinits": 0, "stop": stop, "len": length, "final": final, "t_formed": time.perf_counter()}

    def decode_iter(self):
        for r in list(self.running):
            if r.to_finish:
                self.running.remove(r)
                r.finish_with("abort")
                continue
            r.add_token()
            if len(r.tokens) >= r.max_new:
                self.running.remove(r)
                r.finish_with("length")

    def step_cell(self):
        a = self.active
        n_cells = len(self.cells)
        if a["idx"] > 0:
            if self.cfg.mut_no_stash_skip and not a["final"]:
                self.c["mut_stash"] += 1
            if a["pending"] > 0:
                if self.running:
                    self.decode_iter()
                    a["pending"] -= 1
                    a["dirty"] = True
                    a["since"] += 1
                    a["interleaved"] += 1
                    self.c["interleaves"] += 1
                    if self.opts.get("retract_in_window") and not a.get("retract_logged"):
                        a["retract_logged"] = True
                        time.sleep(0.005)                                   # keep > 1 ms away from the stop record's wall (the log stamp is truncated to ms)
                        t = time.time()
                        self.log("[%s.%03d TP0] KV cache pool is full. Retract requests. #retracted_reqs: 1, #new_tokens_gained: 3" % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t)), int((t % 1) * 1000)))
                    time.sleep(self.DEC_S)
                    return
                a["pending"] = 0
                self.c["interleave_skipped_empty"] += 1
        lo, hi = self.cells[a["idx"]]
        reinit = a["dirty"] and not self.cfg.mut_no_reinit
        if a["dirty"] and self.cfg.mut_no_reinit:
            self.c["mut_reinit_skipped"] += 1
            if self.opts.get("die_on_mut"):
                self.dead = True
                self.log("RuntimeError: mamba split size mismatch (fake death on the mutated resume)")
                return
        time.sleep(self.CELL_S)
        final = hi == self.N_LAYERS
        if reinit:
            a["reinits"] += 1
            self.c["reinits"] += 1
        rec = {"ord": a["ord"], "a": lo, "b": hi, "i": a["idx"], "n_cells": n_cells, "final": final, "reinit": reinit, "interleaved_before": a["since"]}
        a["dirty"], a["since"] = False, 0
        self.c["cells"] += 1
        a["idx"] += 1
        if not final and a["stop"] is not None and hi == a["stop"]:
            a["pending"] = self.cfg.force.n_decode
            self.c["stops"] += 1
            rec["stop"] = a["pending"]
        self.emit("cell", c=dict(self.c), **rec)
        if final:
            req = a["req"]
            self.emit("chunk_end", ord=a["ord"], n_cells=n_cells, interleaved=a["interleaved"], reinits=a["reinits"], t_formed=a["t_formed"], rids=[req.rid], c=dict(self.c))
            self.active = None
            self.finish_chunk(req, a["len"], a["final"])

    def finish_chunk(self, req, length, final):
        req.done_tokens += length
        self.cache[req.sha] = max(self.cache.get(req.sha, 0), min(req.done_tokens, ((req.n - 1) // self.CHUNK) * self.CHUNK))
        if req.to_finish:
            req.finish_with("abort")
            return
        if not final:
            self.waiting.insert(0, req)
            return
        if req.max_new == 0:
            req.finish_with("length")
            return
        req.add_token()
        if len(req.tokens) >= req.max_new:
            req.finish_with("length")
        else:
            self.running.append(req)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, status, obj):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
        self.server.engine.hits.append((self.path, status))

    def do_GET(self):
        e = self.server.engine
        if self.path == "/health":
            if self.server.env.get("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "1") != "0":     # stock default: /health generates 1 token and eats a split-batch ordinal
                h = Req("HEALTH", [0], 1, {})
                e.q.put(("gen", h))
                with h.cond:
                    h.cond.wait_for(lambda: h.done, 30)
            return self._json(200, {})
        if self.path == "/get_load":
            n = len(e.running) + len(e.waiting) + (1 if e.active else 0)
            return self._json(200, [{"dp_rank": 0, "num_reqs": n, "num_waiting_reqs": len(e.waiting), "num_tokens": 0}])
        if self.path == "/server_info":
            info = dict(self.server.info)
            return self._json(200, info)
        self._json(404, {})

    def do_POST(self):
        e = self.server.engine
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/generate":
            return self.generate(e, body)
        if self.path == "/abort_request":
            e.q.put(("abort", body["rid"]))
            return self._json(200, {})
        if self.path in ("/flush_cache", "/update_weights_from_disk"):
            out = queue.Queue()
            e.q.put(("flush" if self.path == "/flush_cache" else "update", out))
            ok = out.get(timeout=30)
            return self._json(200 if ok else 400, {"success": ok})
        if self.path == "/pause_generation":
            e.q.put(("pause",))
            return self._json(200, {"status": "ok"})
        if self.path == "/continue_generation":
            e.q.put(("continue",))
            return self._json(200, {"status": "ok"})
        self._json(404, {})

    def payload(self, r):
        return {"text": "", "output_ids": list(r.tokens), "meta_info": {"id": r.rid, "cached_tokens": r.cached, "prompt_tokens": r.n, "completion_tokens": len(r.tokens),
                "finish_reason": r.finish, "output_token_logprobs": [[lp, t, None] for lp, t in zip(r.lps, r.tokens)]}}

    def generate(self, e, body):
        if body.get("input_embeds") is not None or body.get("return_hidden_states"):       # tokenizer_manager refuses before the scheduler
            return self._json(400, {"error": "tokenizer refused"})
        multi = isinstance(body.get("input_ids"), list) and body["input_ids"] and isinstance(body["input_ids"][0], list)
        sp = body.get("sampling_params") or {}
        reqs = []
        ids_list = body["input_ids"] if multi else [body["input_ids"]]
        rids = body["rid"] if multi else [body["rid"]]
        for ids, rid in zip(ids_list, rids):
            r = Req(rid, ids, sp.get("max_new_tokens", 16), {**body, "input_ids": ids, "rid": rid})
            reqs.append(r)
            e.q.put(("gen", r))
        if multi or not body.get("stream"):
            for r in reqs:
                with r.cond:
                    r.cond.wait_for(lambda: r.done, 600)
            if any(r.error for r in reqs):
                return self._json(400, {"error": reqs[0].error})
            return self._json(200, [self.payload(r) for r in reqs] if multi else self.payload(reqs[0]))
        r = reqs[0]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        e.hits.append((self.path, 200))
        last = -1
        try:
            while True:
                with r.cond:
                    r.cond.wait_for(lambda: len(r.tokens) != last or r.done, 2)
                    n, done = len(r.tokens), r.done
                if r.error:
                    self.wfile.write(b'data: {"error": "' + r.error.encode() + b'"}\n\n')
                    break
                if n != last or done:
                    self.wfile.write(b"data: " + json.dumps(self.payload(r)).encode() + b"\n\n")
                    self.wfile.flush()
                    last = n
                if done:
                    break
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


class FakeProc:
    def __init__(self, name, argv, env, log_path, port, opts):
        self.name, self.argv, self.log_path, self._alive, self.rc, self.pid = name, argv, Path(log_path), True, None, None
        self.env = dict(env)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.write_text("")
        try:
            cfg = LC.LayerChunkConfig.from_env(self.env)
        except ValueError as e:
            self.log_path.write_text(f"ValueError: {e}\n")
            self._alive, self.rc = False, 1
            return
        self.engine = FakeEngine(cfg, self.log_path, cfg.log_path if cfg else None, opts)
        mtt = int(argv[argv.index("--max-total-tokens") + 1]) if "--max-total-tokens" in argv else None
        self.engine.opts = dict(opts, mtt=mtt)
        if opts.get("retract_min_mtt") is not None:
            self.engine.opts["retract_in_window"] = bool(mtt and mtt >= opts["retract_min_mtt"])
        info = {"attention_backend": "flashinfer", "prefill_attention_backend": None, "decode_attention_backend": None, "disable_piecewise_cuda_graph": True, "chunked_prefill_size": 8192,
                "disable_overlap_schedule": True, "enable_mixed_chunk": False, "page_size": 1, "random_seed": 1, "disable_cuda_graph": False, "disable_radix_cache": False,
                "max_total_tokens": mtt, "mamba_scheduler_strategy": "no_buffer", "model_path": S.MODEL_ID, "max_total_num_tokens": 100000}
        info.update(opts.get("info_override", {}))
        if opts.get("info_override_fn"):
            info.update(opts["info_override_fn"](self))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.httpd.daemon_threads = True
        self.httpd.engine, self.httpd.env, self.httpd.info = self.engine, self.env, info
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.engine.start()
        with open(self.log_path, "a") as fh:
            fh.write(S.READY_MARK + "\n")

    def alive(self):
        return self._alive and not (hasattr(self, "engine") and self.engine.dead)

    def returncode(self):
        return self.rc if self.rc is not None else (1 if not self.alive() else None)

    def stop(self, grace=0):
        if hasattr(self, "engine"):
            self.engine.stop_flag = True
            self.httpd.shutdown()
            self.httpd.server_close()
            if self.engine.sink:
                self.engine.sink.close()
        self._alive = False


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class FakeWorld:
    """spawn + run_cmd for one test; records every spawned boot (argv, env as the harness passed it, the engine)."""

    def __init__(self, opts=None, boot_opts=None, tree_root="/fake/trees"):
        self.port, self.opts, self.boot_opts, self.spawned, self.tree_root = free_port(), opts or {}, boot_opts or {}, [], tree_root

    def spawn(self, name, argv, env, log_path):
        bid = Path(log_path).parent.name.split(".r")[0]
        opts = dict(self.opts, **self.boot_opts.get(bid, {}))
        env2 = dict(env)
        if opts.get("mutate_env"):
            opts["mutate_env"](bid, env2)
        p = FakeProc(name, argv, env2, log_path, self.port, opts)
        self.spawned.append({"id": bid, "argv": list(argv), "env": dict(env), "proc": p, "opts": opts})
        return p

    def run_cmd(self, argv, timeout=60, env=None):
        if argv and argv[0] == "nvidia-smi":
            return 0, "GPU-fake, 535.0, 1410, 1215, 300.0, 40, 0x0\n"
        if argv and argv[0] == "hostname":
            return 0, "fakehost\n"
        if len(argv) > 2 and argv[1] == "-c" and "import sglang" in argv[2]:
            root = (env or {}).get("PYTHONPATH", "").split(os.pathsep)[0]
            return 0, f"{root}/sglang/__init__.py\n"
        return 127, "unknown"

    def ctx(self, tmp, **kw):
        trees = {"U": "/fake/trees/U/python", "A": "/fake/trees/A/python"}
        c = R.Ctx("python", str(Path(tmp) / "cache"), trees, str(Path(tmp) / "snap"), base_env=kw.pop("base_env", {"PATH": "/usr/bin", "HF_TOKEN": "SECRET-DO-NOT-LEAK",
                  "PDMUX_PREEMPT_PB": "1", "PDMUX_LAYERCHUNK_ENGINE": "1", "PDMUX_COMMIT": "abc", "SGLANG_TEST_RETRACT": "1", "PYTHONPATH": "/fake/trees/A/python:/opt/other"}),
                  spawn=self.spawn, run_cmd=self.run_cmd, port=self.port, idle_settle=0.01, poll_s=0.002, ready_poll=0.02, idle_poll=0.01, boot_timeout=60, request_timeout=60, **kw)
        return c


def small_plan(*ids):
    full = S.make_plan()
    return {**full, "boots": [b for b in full["boots"] if b["id"] in ids]}


def boot_of(bid):
    return next(b for b in S.make_plan()["boots"] if b["id"] == bid)


# ====================================================================================================================== spec
class TestSpec(unittest.TestCase):
    def test_plan_shape_and_order(self):
        p = S.make_plan()
        ids = [b["id"] for b in p["boots"]]
        self.assertEqual(len(ids), 20)
        self.assertEqual(ids, ["U1", "A0", "A56", "A3", "A1", "IA1_k0_l13", "IA1_k2_l14", "IA1_k3_l15", "IA1_k0_l15", "IA1_k2_l13", "IA1_k3_l14",
                               "IA3_k0_l14", "IA3_k3_l42", "IA3_k2_l42", "IA3_k3_l14", "IAB", "U2", "AR", "VR", "VS"])
        self.assertEqual([b["row"] for b in p["boots"]], list(range(1, 21)))
        trees = {b["id"]: b["tree"] for b in p["boots"]}
        self.assertEqual({k for k, v in trees.items() if v == "U"}, {"U1", "U2"})
        rt = {b["id"]: b["runtime"] for b in p["boots"]}
        self.assertEqual((rt["U1"], rt["A0"], rt["A56"], rt["A3"], rt["A1"]), (None, None, "56", "14,28,42", "every:1"))
        self.assertTrue(all(rt[i] == "every:1" for i in ids[5:11]) and all(rt[i] == "14,28,42" for i in ids[11:15]) and rt["IAB"] == "every:1")
        self.assertEqual((rt["AR"], rt["VR"], rt["VS"]), ("14,28,42",) * 3)
        sc = {b["id"]: b["scenes"] for b in p["boots"]}
        self.assertEqual(sc["U1"], ["G6", "S", "M", "REF"])
        self.assertEqual(sc["U2"], sc["U1"])                                           # G0: the same scenes
        self.assertEqual(sc["A3"], ["G6", "S", "M", "G9"])
        self.assertEqual(sc["A1"], ["G6", "S", "M", "ABORT_A"])
        self.assertEqual(sc["VS"], ["G6"])
        self.assertEqual(sc["IAB"], ["ABORT_B"])

    def test_force_strings(self):
        f = {b["id"]: b["force"] for b in S.make_plan()["boots"]}
        for k, l in S.I_A1_CELLS:
            self.assertEqual(f[f"IA1_k{k}_l{l}"], f"{2 + k}:{l}:16")
        for k, l in S.I_A3_CELLS:
            self.assertEqual(f[f"IA3_k{k}_l{l}"], f"{2 + k}:{l}:16")
        self.assertEqual(f["IAB"], "4:14:16")
        self.assertEqual(f["AR"], "10:14:64")
        self.assertEqual(f["VR"], "3:14:16")
        for bid in ("U1", "U2", "A0", "A56", "A3", "A1", "VS"):
            self.assertIsNone(f[bid])                                                   # S / M / G6 / abort(a) / G9 boots carry no FORCE (sec 3-7 row 5)
        self.assertEqual(S.I_A1_CELLS, ((0, 13), (2, 14), (3, 15), (0, 15), (2, 13), (3, 14)))
        self.assertEqual(S.I_A3_CELLS, ((0, 14), (3, 42), (2, 42), (3, 14)))

    def test_every_force_layer_is_interior_cut_by_layerchunk_validation(self):
        for cand in range(3):
            for b in S.make_plan()["boots"]:
                if b["ladder"] and b["id"] != "AR":
                    b = S.i_candidate(b, cand)
                if not b["force"]:
                    continue
                cfg = LC.LayerChunkConfig(plan=LC.LayerPlan.parse(b["runtime"]), force=LC.ForceSpec.parse(b["force"]))
                LC.LayerChunkController(cfg, S.NUM_LAYERS)                               # raises ValueError for a non-interior cut
        with self.assertRaises(ValueError):
            LC.LayerChunkController(LC.LayerChunkConfig(plan=LC.LayerPlan.parse("14,28,42"), force=LC.ForceSpec.parse("3:13:16")), 56)     # the validation does bite
        self.assertEqual(S.seal_problems().count("x"), 0)
        self.assertFalse([p for p in S.seal_problems() if "interior cut" in p])

    def test_layer_kinds_cover_the_registered_statement(self):
        P = S.HYBRID_PATTERN
        self.assertEqual((P[13], P[14], P[15], P[28], P[42]), ("M", "*", "-", "-", "-"))
        self.assertEqual([i for i, c in enumerate(P) if c == "*"], [14, 21, 30, 39])
        resumes = lambda ls: {l: P[l] for l in ls}
        self.assertIn("M", resumes([l for _, l in S.I_A1_CELLS]).values())              # resume first layer Mamba (l = 13: layer 13 = M)
        self.assertIn("*", resumes([l for _, l in S.I_A1_CELLS]).values())              # resume first layer attention (l = 14)
        self.assertIn(15, [l for _, l in S.I_A1_CELLS])                                 # cut right after an attention layer
        self.assertIn(42, [l for _, l in S.I_A3_CELLS])                                 # [42, 56) holds no attention layer
        self.assertFalse([i for i in range(42, 56) if P[i] == "*"])
        self.assertIn(3, [k for k, _ in S.I_A1_CELLS + S.I_A3_CELLS])                   # last chunk covered

    def test_ladders(self):
        self.assertEqual(S.I_LADDER, ((8, 16), (24, 32), (48, 64)))
        self.assertTrue(all(nA <= D for nA, D in S.I_LADDER))
        self.assertEqual(S.R_M_LADDER, (1024, 4096, 16384))
        ar = [S.r_candidate(boot_of("AR"), i) for i in range(3)]
        self.assertEqual([b["id"] for b in ar], ["AR", "AR_c1", "AR_c2"])
        self.assertEqual([b["max_total_tokens"] for b in ar], [32768 + 8 * 4096 + m for m in (1024, 4096, 16384)])
        vr = [S.i_candidate(boot_of("VR"), i) for i in range(3)]
        self.assertEqual([b["force"] for b in vr], ["3:14:16", "3:14:32", "3:14:64"])
        self.assertEqual([b["id"] for b in vr], ["VR", "VR_c1", "VR_c2"])
        self.assertEqual([b["params"]["nA"] for b in vr], [8, 24, 48])

    def test_env(self):
        for b in S.make_plan()["boots"]:
            e = S.boot_server_env(b, "/x/log.jsonl")
            self.assertEqual(e["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"], "0")
            self.assertEqual(e["SGLANG_LOG_MS"], "1")
            self.assertFalse([k for k in e if k.startswith("PDMUX_PREEMPT")])
            if b["runtime"] is None:
                self.assertFalse([k for k in e if k.startswith("PDMUX_LAYERCHUNK")])      # U and A0: no layerchunk variable at all
            else:
                self.assertEqual(e[S.ENV_ON], "1")
                self.assertEqual(e[S.ENV_PLAN], b["runtime"])
                self.assertEqual(e[S.ENV_LOG], "/x/log.jsonl")
                self.assertIsNotNone(LC.LayerChunkConfig.from_env({**e}))                 # the engine accepts it
                self.assertNotIn(S.ENV_BUILD, e)
        self.assertEqual(S.ENV_ON, "PDMUX_LAYERCHUNK")
        self.assertEqual({S.ENV_MUT_NO_REINIT, S.ENV_MUT_NO_STASH_SKIP, S.ENV_MUT_GATE} - set(S.RUNTIME_ENVS), set())
        vr, vs = (S.boot_server_env(boot_of(i), "/l") for i in ("VR", "VS"))
        self.assertEqual((vr[S.ENV_MUT_NO_REINIT], vr[S.ENV_MUT_GATE], S.ENV_MUT_NO_STASH_SKIP in vr), ("1", "1", False))
        self.assertEqual((vs[S.ENV_MUT_NO_STASH_SKIP], vs[S.ENV_MUT_GATE], S.ENV_MUT_NO_REINIT in vs), ("1", "1", False))
        self.assertEqual(vr[S.ENV_FORCE], "3:14:16")
        self.assertNotIn(S.ENV_FORCE, vs)

    def test_server_argv(self):
        a = S.server_argv(boot_of("U1"))
        for flag in ("--attention-backend", "flashinfer", "--disable-piecewise-cuda-graph", "--disable-overlap-schedule", "--chunked-prefill-size", "8192", "--random-seed", "1",
                     "--trust-remote-code", "--dtype", "bfloat16"):
            self.assertIn(flag, a)
        self.assertEqual(a[a.index("--chunked-prefill-size") + 1], "8192")
        for no in ("--enable-mixed-chunk", "--disable-radix-cache", "--disable-cuda-graph", "--enable-pdmux", "--max-total-tokens"):
            self.assertNotIn(no, a)
        self.assertEqual(S.server_argv(S.r_candidate(boot_of("AR"), 1))[-2:], ["--max-total-tokens", str(65536 + 4096)])

    def test_registered_values_match_prereg_text(self):
        for needle in (S.DIGEST_U, S.DIGEST_A, "10:14:64", "3:14:&lt;D", "4:14:16", "20261220", "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0", "SGLANG_LOG_MS=1", "--chunked-prefill-size 8192",
                       "(8,16) → (24,32) → (48,64)", "1024 → 4096 → 16384", "PDMUX_LAYERCHUNK_MUTATION_GATE=1"):
            self.assertIn(needle, PREREG_TEXT, needle)
        self.assertEqual(S.PROMPT_SEED, 20261220)
        for k, l in S.I_A1_CELLS:
            self.assertIn(f"({k},{l})", PREREG_TEXT)
        for k, l in S.I_A3_CELLS:
            self.assertIn(f"({k},{l})", PREREG_TEXT)
        self.assertIn("길이 20480", PREREG_TEXT)
        self.assertIn("8193", PREREG_TEXT)
        self.assertIn("12345", PREREG_TEXT)

    def test_pins_against_other_sources(self):
        import importlib.util
        p = ENG / "results" / "xfer_time" / "xt_spec.py"
        if p.exists():
            sys.path.insert(0, str(ENG / "results" / "xfer_time"))
            sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
            try:
                import xt_spec as XS
                self.assertEqual((S.MODEL_ID, S.MODEL_REV, S.READY_MARK), (XS.NANO_ID, XS.NANO_REV, XS.READY_MARK))
            except ImportError:
                self.skipTest("xt_spec not importable")
        for rel, want in S.ENGINE_FILES_SHA256.items():
            self.assertEqual(hashlib.sha256((ENG / rel).read_bytes()).hexdigest(), want, rel)
        self.assertEqual(S.SIDECAR_A["layerchunk_sha256"], S.ENGINE_FILES_SHA256["src/multiplex/layerchunk.py"])
        self.assertEqual(S.ENGINE_COMMIT, "4f94a494")

    def test_prompts(self):
        for tag in ("G6P", "S512_0", "S65536_2", "S8193", "S12345", "M0_L", "IB", "RD7", "G9S_regex"):
            ids = S.ids_for(tag)
            self.assertEqual(len(ids), S.prompt_len(tag))
            self.assertTrue(min(ids) >= 1000 and max(ids) < 131072)
            self.assertEqual(ids, S.ids_for(tag))
        self.assertEqual(S.prompt_len("S8193"), 8193)
        self.assertEqual(S.prompt_len("S12345"), 12345)
        self.assertNotEqual(S.ids_for("S512_0"), S.ids_for("S512_1"))
        self.assertNotEqual(S.ids_for("S512_0")[:50], S.ids_for("S8192_0")[:50])         # no shared prefix between prompts
        self.assertEqual(S.prompt_ids("x", 5), S.prompt_ids("x", 5))
        self.assertEqual(sorted(set(S.PROMPTS.values())), [512, 4096, 8192, 8193, 12345, 20480, 32768, 65536])
        # every REF request has a prompt in the registry and every I / R / abort / G9 consumer finds its tag
        for _, tag, _ in S.u_reference_requests():
            self.assertIn(tag, S.PROMPTS)

    def test_seal_check_fails_on_open_placeholders(self):
        pr = S.seal_problems()
        self.assertTrue(any("G8_KV_SQUEEZE_DECISION" in x for x in pr))
        self.assertTrue(any("DRAFT" in x for x in pr))
        r = subprocess.run([sys.executable, str(LG / "lcg_runner.py"), "seal-check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, R.EXIT_CONFIG)
        self.assertIn("G8_KV_SQUEEZE_DECISION", r.stdout)
        # closing both placeholders in a patched module state makes the check pass (and nothing else is open)
        old = S.G8_KV_SQUEEZE_DECISION, S.LCG_SEAL_PREREG_GLOB
        d = Path(tempfile.mkdtemp())
        (d / "PREREG_LCGATE_rev1.1_FINAL.html").write_text("x")
        try:
            S.G8_KV_SQUEEZE_DECISION, S.LCG_SEAL_PREREG_GLOB = "KEEP_REGISTERED_CANDIDATES", str(d / "PREREG_LCGATE_rev1.1_*.html")
            self.assertEqual(S.seal_problems(), [])
        finally:
            S.G8_KV_SQUEEZE_DECISION, S.LCG_SEAL_PREREG_GLOB = old
            shutil.rmtree(d)

    def test_mkseal_refuses_while_open(self):
        r = subprocess.run(["bash", str(LG / "lcg_mkseal.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("open placeholders", r.stderr)
        self.assertFalse((LG / "LCG_HARNESS_SHA256").exists())

    def test_seal_list_files_exist(self):
        for rel in S.LCG_SEAL_FILES:
            self.assertTrue((ENG / rel).is_file(), rel)


# ====================================================================================================================== runner units
def ce(ord_, rids, n_cells=4, **kw):
    return {"ev": "chunk_end", "ord": ord_, "rids": rids, "n_cells": n_cells, **kw}


def cell(ord_, i, wall, stop=None, c=None, **kw):
    r = {"ev": "cell", "ord": ord_, "i": i, "wall": wall, "c": c or {}, "reinit": False, "interleaved_before": 0, **kw}
    if stop is not None:
        r["stop"] = stop
    return r


class TestRunnerUnits(unittest.TestCase):
    def test_retract_times(self):
        t = "[2026-12-21 00:00:01.250 TP0] KV cache pool is full. Retract requests. #retracted_reqs: 1\n[2026-12-21 00:00:02] other\n[2026-12-21 00:00:03.001] KV cache pool is full. Retract requests."
        v = R.retract_times(t)
        self.assertEqual(len(v), 2)
        self.assertAlmostEqual(v[0], 1797811201.25, places=2)
        self.assertAlmostEqual(v[1] - v[0], 1.751, places=3)
        self.assertEqual(R.retract_times("[2026-12-21 00:00:01 TP0] KV cache pool is full. Retract requests."), [])      # second resolution = no ms stamp: not parsed

    def synth_i(self, pre=2, bn=4, k=1, reinit=True, interleaved=2, skipped=True, ordb=3):
        recs = [ce(i, [f"w{i}"]) for i in range(pre)]
        recs += [ce(ordb + j, ["B"]) for j in range(bn)]
        # stop cell of ord ordb + k and the following cell
        recs.insert(pre, cell(ordb + k, 0, 10.0, stop=16, c={"interleave_skipped_empty": 0}))
        recs.insert(pre + 1, cell(ordb + k, 1, 10.5, c={"interleave_skipped_empty": 1 if skipped else 0}, reinit=reinit, interleaved_before=interleaved))
        return recs

    def test_real_i(self):
        ok = R.real_i(self.synth_i(), 4, 1, "B")
        self.assertTrue(ok["realized"], ok)
        for kw, frag in (({"pre": 3}, "chunk_end records before B"), ({"bn": 3}, "need 4"), ({"reinit": False}, "reinit false"), ({"interleaved": 0}, "interleaved_before"),
                         ({"skipped": False}, "interleave_skipped_empty"), ({"ordb": 5}, "no cell record with stop")):
            r = R.real_i(self.synth_i(**kw), 4, 1, "B")
            self.assertFalse(r["realized"], kw)
            self.assertTrue(any(frag in w for w in r["why"]), (kw, r["why"]))
        # ord of B's k-th chunk must equal the force ordinal
        r = R.real_i(self.synth_i(), 4, 2, "B")
        self.assertFalse(r["realized"])
        # mutated boot: the reinit flag is False by construction; the counter stands for it
        recs = self.synth_i(reinit=False)
        recs[3]["c"]["mut_reinit_skipped"] = 1
        self.assertTrue(R.real_i(recs, 4, 1, "B", mutated=True)["realized"])
        recs[3]["c"]["mut_reinit_skipped"] = 0
        self.assertFalse(R.real_i(recs, 4, 1, "B", mutated=True)["realized"])

    def test_real_ar_retract_window(self):
        recs = [ce(i, [f"d{i}"]) for i in range(9)] + [ce(9 + j, ["B"]) for j in range(4)]
        recs.insert(9, cell(10, 0, 100.0, stop=64))
        recs.insert(10, cell(10, 1, 100.5))
        lines = lambda t: "[%s.%03d TP0] KV cache pool is full. Retract requests." % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(t)), int((t % 1) * 1000))
        base = 1797811200.0
        recs[9]["wall"], recs[10]["wall"] = base, base + 0.5
        self.assertTrue(R.real_ar(recs, lines(base + 0.25), "B")["realized"])
        for off in (-0.2, 0.7, 0.0005, 0.4995):                                           # outside, outside, within 1 ms of a boundary (counts as outside) x2
            self.assertFalse(R.real_ar(recs, lines(base + off), "B")["realized"], off)
        self.assertFalse(R.real_ar(recs, "", "B")["realized"])
        bad = [r for r in recs if not (r["ev"] == "chunk_end" and r["ord"] == 0)]         # 8 chunk_end before B: R1 count
        self.assertFalse(R.real_ar(bad, lines(base + 0.25), "B")["realized"])

    def test_real_abort(self):
        ab = {"ev": "abort_inflight", "rid": "r", "ord": 5, "next_cell": 3}
        self.assertTrue(R.real_abort_a([ab], 5, "r", 56)["realized"])
        self.assertFalse(R.real_abort_a([dict(ab, ord=6)], 5, "r", 56)["realized"])
        self.assertFalse(R.real_abort_a([dict(ab, next_cell=0)], 5, "r", 56)["realized"])
        self.assertFalse(R.real_abort_a([dict(ab, next_cell=56)], 5, "r", 56)["realized"])
        self.assertFalse(R.real_abort_a([], 5, "r", 56)["realized"])
        pre = [ce(0, ["w"]), ce(1, ["A"])]
        recs = pre + [cell(4, 14, 1.0, stop=16), dict(ab, ord=4), cell(4, 15, 2.0), ce(2, ["r"]), ce(3, ["r"]), ce(4, ["r"])]
        self.assertTrue(R.real_abort_b(recs, 4, "r")["realized"], R.real_abort_b(recs, 4, "r"))
        self.assertFalse(R.real_abort_b(pre + [recs[2], recs[4], recs[3]] + recs[5:], 4, "r")["realized"])      # abort after the next cell
        self.assertFalse(R.real_abort_b(pre + [recs[3], recs[2], recs[4]] + recs[5:], 4, "r")["realized"])      # before the stop
        self.assertFalse(R.real_abort_b([ce(0, ["w"])] + recs[2:], 4, "r")["realized"])                         # R1: one chunk_end before B, not two

    def test_validity(self):
        b = boot_of("A3")
        text = "x PDMUX layerchunk ON plan=14,28,42 cells=[(0, 14)] config={}\n"
        recs = [{"ev": "boot", "plan": "14,28,42"}, ce(0, ["w"], c={"cells": 4}), cell(0, 0, 1.0), cell(0, 1, 1.0), cell(0, 2, 1.0), cell(0, 3, 1.0, c={"cells": 4})]
        recs[1]["c"] = {"cells": 4}
        v = R.boot_validity(b, text, recs, "/t/A/python/sglang/__init__.py", "/t/A/python", False, True)
        self.assertTrue(v["valid"], v)
        self.assertFalse(R.boot_validity(b, "", recs, "/t/A/python/sglang/__init__.py", "/t/A/python", False, True)["valid"])               # no ON line
        self.assertFalse(R.boot_validity(b, text + text, recs, "/t/A/python/sglang/__init__.py", "/t/A/python", False, True)["valid"])       # two ON lines
        self.assertFalse(R.boot_validity(b, text.replace("14,28,42", "56"), recs, "/t/A/python/sglang/__init__.py", "/t/A/python", False, True)["valid"])
        self.assertFalse(R.boot_validity(b, text, recs, "/t/U/python/sglang/__init__.py", "/t/A/python", False, True)["valid"])               # sglang from the other tree
        sf = recs + [{"ev": "stock_fallback", "rids": ["x"]}]
        self.assertFalse(R.boot_validity(b, text, sf, "/t/A/python/sglang/__init__.py", "/t/A/python", False, True)["valid"])
        ok = recs + [{"ev": "reject_request", "rid": "x"}, {"ev": "stock_fallback", "rids": ["x"]}]                                           # R5: exempt
        self.assertTrue(R.boot_validity(b, text, ok, "/t/A/python/sglang/__init__.py", "/t/A/python", False, True)["valid"])
        self.assertFalse(R.boot_validity(b, text, recs[:-1], "/t/A/python/sglang/__init__.py", "/t/A/python", False, True)["valid"])         # cells != sum
        u = boot_of("U1")
        self.assertTrue(R.boot_validity(u, "", [], "/t/U/python/sglang/__init__.py", "/t/U/python", False, False)["valid"])
        self.assertFalse(R.boot_validity(u, text, [], "/t/U/python/sglang/__init__.py", "/t/U/python", False, False)["valid"])              # U / A0 must have no ON line
        self.assertFalse(R.boot_validity(u, "", [{"ev": "boot"}], "/t/U/python/sglang/__init__.py", "/t/U/python", False, True)["valid"])

    def test_server_env_scrub(self):
        w = FakeWorld()
        c = w.ctx(tempfile.mkdtemp(), base_env={"PATH": "/p", "HF_TOKEN": "s", "VESSLCTL_ACCESS_TOKEN": "t", "PDMUX_PREEMPT_PB": "1", "PDMUX_LAYERCHUNK_ENGINE": "1", "PDMUX_LAYERCHUNK": "1",
                                                "SGLANG_TEST_RETRACT": "1", "SGLANG_LOG_MS": "0", "TZ": "Asia/Seoul", "PYTHONPATH": "/fake/trees/U/python:/opt/x"})
        e = R.server_env(c, boot_of("A3"), "/cache/x", "/l.jsonl")
        self.assertNotIn("HF_TOKEN", e)
        self.assertNotIn("VESSLCTL_ACCESS_TOKEN", e)
        self.assertFalse([k for k in e if k.startswith("PDMUX_PREEMPT")])
        self.assertNotIn(S.ENV_BUILD, e)
        self.assertNotIn("SGLANG_TEST_RETRACT", e)
        self.assertEqual((e["SGLANG_LOG_MS"], e["TZ"], e["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"]), ("1", "UTC", "0"))
        self.assertEqual(e["PYTHONPATH"].split(os.pathsep), ["/fake/trees/A/python", "/opt/x"])      # the other tree is dropped
        u = R.server_env(c, boot_of("U1"), "/cache/x", None)
        self.assertEqual(u["PYTHONPATH"].split(os.pathsep)[0], "/fake/trees/U/python")
        self.assertFalse([k for k in u if k.startswith("PDMUX_")])
        rec = R.env_record(e)
        self.assertNotIn("PATH", rec)
        self.assertEqual(rec["PDMUX_LAYERCHUNK_PLAN"], "14,28,42")

    def test_follower_partial_lines_and_wait(self):
        d = Path(tempfile.mkdtemp())
        p = d / "j.jsonl"
        c = FakeWorld().ctx(d)
        f = R.Follower(p, c)
        self.assertEqual(f.poll(), 0)
        p.write_text('{"ev":"a"}\n{"ev":"b"')
        self.assertEqual(f.poll(), 1)
        with open(p, "a") as fh:
            fh.write('}\n')
        self.assertEqual(f.poll(), 1)
        self.assertEqual([r["ev"] for r in f.recs], ["a", "b"])
        self.assertIsNone(f.wait(lambda r: r["ev"] == "z", 0.05))
        self.assertEqual(f.wait(lambda r: r["ev"] == "b", 0.05)[0], 1)
        self.assertIsNone(f.wait(lambda r: r["ev"] == "a", 0.05, start=1))
        shutil.rmtree(d)

    def test_pin_args(self):
        info = {"attention_backend": "flashinfer", "max_total_tokens": 5, "mamba_scheduler_strategy": "no_buffer", "max_mamba_cache_size": 3, "x": 1}
        self.assertIn("max_total_tokens", R.pin_args(info, {"max_total_tokens": None}))
        a, b = R.pin_args(info, {}), R.pin_args(dict(info, max_total_tokens=70000), {})
        self.assertEqual(R.pins_differ(a, b, {"max_total_tokens": None}), ["max_total_tokens"])
        self.assertEqual(R.pins_differ(a, b, {"max_total_tokens": 70000}), [])           # AR: excluded
        self.assertEqual(R.pins_differ(a, dict(b, page_size=64), {"max_total_tokens": 70000}), ["page_size"])
        self.assertEqual(R.pin_args(info, {})["max_mamba_cache_size"], 3)
        self.assertEqual(R.server_args_problems({**S.EXPECT_SERVER_ARGS}), [])
        self.assertTrue(R.server_args_problems({**S.EXPECT_SERVER_ARGS, "chunked_prefill_size": 16384}))

    def test_candidate_selection(self):
        b = S.i_candidate(boot_of("IA1_k0_l13"), 0)
        self.assertEqual(R.next_candidate(b, {"status": "OK", "realization": {"realized": False}})["id"], "IA1_k0_l13_c1")
        self.assertIsNone(R.next_candidate(b, {"status": "OK", "realization": {"realized": True}}))
        self.assertIsNone(R.next_candidate(b, {"status": "DEAD", "realization": {"realized": False}}))             # a dead boot is never retried
        self.assertIsNone(R.next_candidate(S.i_candidate(boot_of("IA1_k0_l13"), 2), {"status": "OK", "realization": {"realized": False}}))
        self.assertIsNone(R.next_candidate(boot_of("IAB"), {"status": "OK", "realization": {"realized": False}}))   # abort (b): first candidate only
        self.assertEqual(R.next_candidate(S.r_candidate(boot_of("AR"), 0), {"status": "OK", "realization": {"realized": False}})["max_total_tokens"], 65536 + 4096)

    def test_g9_bodies(self):
        b = R.g9_unsupported_body("logprob", "r")
        self.assertEqual((b["return_logprob"], b["logprob_start_len"]), (True, 0))
        self.assertEqual(R.g9_unsupported_body("max_new_tokens0", "r")["sampling_params"]["max_new_tokens"], 0)
        self.assertIn("regex", R.g9_unsupported_body("regex", "r")["sampling_params"])
        self.assertTrue(R.g9_unsupported_body("return_hidden_states", "r")["return_hidden_states"])
        self.assertIn("input_embeds", R.g9_unsupported_body("input_embeds", "r"))
        # the engine's own refusal list agrees with the kinds registered as engine kinds
        class Q:
            def __init__(self, b):
                sp = b.get("sampling_params") or {}
                self.return_logprob, self.logprob_start_len = b.get("return_logprob", False), b.get("logprob_start_len", -1)
                self.origin_input_ids = b.get("input_ids") or []
                self.is_prefill_only = sp.get("max_new_tokens") == 0
                self.sampling_params = type("SP", (), {"json_schema": None, "regex": sp.get("regex"), "ebnf": None, "structural_tag": None})()
                self.return_hidden_states, self.input_embeds, self.multimodal_inputs = b.get("return_hidden_states", False), b.get("input_embeds"), None
        for kd in S.G9_KINDS:
            self.assertTrue(LC.LayerChunkController.request_refusal(Q(R.g9_unsupported_body(kd, "r"))), kd)
        ok = R.SceneCtx.body(type("X", (), {})(), "S512_0", 64, "r")                                                # the supported-request body is NOT refused by the engine
        self.assertFalse(LC.LayerChunkController.request_refusal(Q(ok)))
        self.assertEqual((ok["return_logprob"], ok["logprob_start_len"], ok["top_logprobs_num"]), (True, -1, 0))


# ====================================================================================================================== fake-server end to end
def read_recs(bdir, name="layerchunk.jsonl"):
    p = Path(bdir) / name
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


class FakeJobBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_plan(self, ids, world=None, **kw):
        world = world or FakeWorld()
        ctx = world.ctx(self.tmp)
        out = self.tmp / "raw"
        rc = R.run_job(ctx, out, plan=small_plan(*ids), **kw)
        self.world, self.out = world, out
        return rc, json.loads((out / "RUN_DONE.json").read_text())

    def boot_dir(self, bid, run=1):
        return self.out / "boots" / f"{bid}.r{run}"

    def reqs(self, bid, run=1):
        return [json.loads(x) for x in (self.boot_dir(bid, run) / "requests.jsonl").read_text().splitlines()]

    def spawned(self, bid):
        return [s for s in self.world.spawned if s["id"] == bid]


class TestFakeBoots(FakeJobBase):
    def test_u1_scenes_and_requests(self):
        rc, done = self.run_plan(["U1"])
        self.assertEqual(rc, 0, done)
        r = done["boots"][0]
        self.assertEqual((r["status"], r["tree"]), ("OK", "U"))
        self.assertTrue(r["validity"]["valid"], r["validity"])
        reqs = self.reqs("U1")
        keys = [q["key"] for q in reqs]
        self.assertEqual(keys[:2], ["G6:cold", "G6:second"])                       # G6 pair first (right after the server warm-up)
        self.assertEqual(sum(1 for k in keys if k.startswith("S:")), 14)           # 12 + 8193 + 12345
        self.assertEqual(sum(1 for k in keys if k.startswith("M:")), 12)           # 3 reps x (3 x 512 + 20480)
        self.assertEqual(sum(1 for k in keys if k.startswith("REF:")), len(S.u_reference_requests()))
        self.assertEqual(len(keys), 2 + 14 + 12 + len(S.u_reference_requests()))
        self.assertTrue(keys.index("S:512:0") > keys.index("G6:second") and keys.index("M:0:0") > keys.index("S:12345:0") and keys.index("REF:IA8") > keys.index("M:2:3"))
        for q in reqs:
            self.assertEqual(q["http_status"], 200, q)
            self.assertEqual(len(q["out_ids"]), q["max_new"])
            self.assertEqual(len(q["lp"]), q["max_new"])
            self.assertEqual(q["prompt_len"], S.prompt_len(q["tag"]))
        g6 = {q["key"]: q for q in reqs}
        self.assertEqual((g6["G6:cold"]["cached_tokens"], g6["G6:second"]["cached_tokens"]), (0, 16384))
        self.assertEqual(g6["S:512:0"]["cached_tokens"], 0)
        self.assertEqual(g6["G6:cold"]["out_ids"], g6["G6:second"]["out_ids"])
        # no layerchunk file, no ON line on the unpatched tree
        self.assertFalse((self.boot_dir("U1") / "layerchunk.jsonl").exists())
        env = self.spawned("U1")[0]["env"]
        self.assertFalse([k for k in env if k.startswith("PDMUX_")])
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], "/fake/trees/U/python")

    def test_raw_layout_and_sums(self):
        rc, done = self.run_plan(["A56"])
        self.assertEqual(rc, 0, done)
        bd = self.boot_dir("A56")
        for f in ("server.log", "layerchunk.jsonl", "requests.jsonl", "server_info.json", "server_args_pinned.json", "env_registered.json", "scene_events.json", "substrate_boot.json", "result.json",
                  "BOOT_SHA256SUMS", "DONE"):
            self.assertTrue((bd / f).exists(), f)
        self.assertEqual(R.verify_sums(bd, R.BOOT_SUMS), [])
        er = json.loads((bd / "env_registered.json").read_text())
        self.assertEqual((er["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"], er["SGLANG_LOG_MS"], er["PDMUX_LAYERCHUNK_PLAN"]), ("0", "1", "56"))
        self.assertNotIn("HF_TOKEN", json.dumps(er))
        (bd / "requests.jsonl").write_text("tampered\n")
        self.assertTrue(R.verify_sums(bd, R.BOOT_SUMS))
        self.assertTrue(json.loads((self.out / "PLAN.json").read_text())["plan_sha"])

    def test_a_boots_validity_and_cells(self):
        rc, done = self.run_plan(["A0", "A56", "A3"])
        self.assertEqual(rc, 0, done)
        for r in done["boots"]:
            self.assertTrue(r["validity"]["valid"], (r["id"], r["validity"]))
        self.assertFalse((self.boot_dir("A0") / "layerchunk.jsonl").exists())
        self.assertEqual(self.spawned("A0")[0]["env"]["PYTHONPATH"].split(os.pathsep)[0], "/fake/trees/A/python")
        self.assertFalse([k for k in self.spawned("A0")[0]["env"] if k.startswith("PDMUX_LAYERCHUNK")])
        recs = read_recs(self.boot_dir("A3"))
        ces = [r for r in recs if r["ev"] == "chunk_end"]
        self.assertTrue(all(r["n_cells"] == 4 for r in ces))
        self.assertEqual(sum(r["n_cells"] for r in ces), sum(1 for r in recs if r["ev"] == "cell"))
        self.assertEqual(recs[0]["ev"], "boot")

    def test_m_batch_rids_and_signature_fields(self):
        rc, done = self.run_plan(["A56"])
        ms = [q for q in self.reqs("A56") if q["scene"] == "M"]
        self.assertEqual(len(ms), 12)
        self.assertEqual([q["batch_pos"] for q in ms[:4]], [0, 1, 2, 3])
        self.assertEqual([q["prompt_len"] for q in ms[:4]], [512, 512, 512, 20480])
        self.assertEqual(len({q["prompt_sha"] for q in ms}), 12)                      # new prompts every repetition
        self.assertTrue(all(q["batch_http_status"] == 200 and len(q["out_ids"]) == 64 for q in ms))

    def test_i_scene_order_and_realization_first_candidate(self):
        rc, done = self.run_plan(["IA1_k2_l14"])
        self.assertEqual(rc, 0, done)
        self.assertEqual([r["id"] for r in done["boots"]], ["IA1_k2_l14"])             # realized at candidate 0: no retry boot
        r = done["boots"][0]
        self.assertTrue(r["realization"]["realized"], r["realization"])
        recs = read_recs(self.boot_dir("IA1_k2_l14"))
        ces = [x for x in recs if x["ev"] == "chunk_end"]
        self.assertEqual(ces[0]["rids"], ["warmup"])
        self.assertEqual(ces[0]["ord"], 0)
        self.assertEqual(ces[1]["rids"], ["lcg.IA1_k2_l14.I:A.end"])
        bs = [x for x in ces if x["rids"] == ["lcg.IA1_k2_l14.I:B.end"]]
        self.assertEqual([x["ord"] for x in bs], [2, 3, 4, 5])
        stop = [x for x in recs if x["ev"] == "cell" and "stop" in x]
        self.assertEqual([(x["ord"], x["b"], x["stop"]) for x in stop], [(4, 14, 16)])    # FORCE 4:14:16 = B's chunk k=2
        self.assertEqual(self.spawned("IA1_k2_l14")[0]["env"][S.ENV_FORCE], "4:14:16")
        a_req = next(q for q in self.reqs("IA1_k2_l14") if q["key"] == "I:A")
        self.assertEqual((a_req["tag"], len(a_req["out_ids"])), ("IA8", 8))
        b_req = next(q for q in self.reqs("IA1_k2_l14") if q["key"] == "I:B")
        self.assertGreater(b_req["t_send_wall"], a_req["t_first_wall"] - 1e-9)             # B is sent after A's first token

    def test_health_generation_env_matters(self):
        """Negative control: without SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 the fake's /health eats a split-batch ordinal and no candidate is realized (R1); with the registered env it is."""
        w = FakeWorld(boot_opts={"IA1_k2_l14": {"mutate_env": lambda bid, env: env.pop("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", None)}})
        rc, done = self.run_plan(["IA1_k2_l14"], world=w)
        self.assertIn("IA1_k2_l14", [r["id"] for r in done["boots"]])
        r0 = done["boots"][0]
        self.assertFalse(r0["realization"]["realized"])
        self.assertTrue(any("chunk_end records before B" in x or "no cell record with stop" in x for x in r0["realization"]["parts"]["I"]["why"]), r0["realization"])

    def test_candidate_retry_ladder(self):
        # candidate 0 of this boot loses its FORCE (a stand-in for "stop did not land on B"); candidate 1 (24, 32) keeps it -> realized, no candidate 2
        def drop(bid, env):
            if bid == "IA3_k0_l14":
                env.pop(S.ENV_FORCE, None)
        w = FakeWorld(boot_opts={"IA3_k0_l14": {"mutate_env": drop}})
        rc, done = self.run_plan(["IA3_k0_l14"], world=w)
        ids = [r["id"] for r in done["boots"]]
        self.assertEqual(ids, ["IA3_k0_l14", "IA3_k0_l14_c1"], done)
        self.assertEqual(done["boots"][0]["cand"], 0)
        self.assertEqual(done["boots"][1]["cand"], 1)
        self.assertTrue(done["boots"][1]["realization"]["realized"])
        self.assertEqual([s["env"].get(S.ENV_FORCE) for s in self.world.spawned], ["2:14:16", "2:14:32"])
        self.assertIn("IA3_k0_l14_c1.r1", [p.name for p in (self.out / "boots").iterdir()])
        self.assertEqual(done["not_realized"], ["IA3_k0_l14"])

    def test_candidate_ladder_exhausts_at_three(self):
        w = FakeWorld(opts={"mutate_env": lambda bid, env: env.pop(S.ENV_FORCE, None) if bid.startswith("IA1_k3_l14") else None})
        rc, done = self.run_plan(["IA1_k3_l14"], world=w)
        self.assertEqual([r["id"] for r in done["boots"]], ["IA1_k3_l14", "IA1_k3_l14_c1", "IA1_k3_l14_c2"])
        self.assertEqual(rc, 0)                                                         # not realized is not a run failure: the analysis labels it

    def test_ar_ladder_and_retract_clock(self):
        w = FakeWorld(opts={"retract_min_mtt": 65536 + 4096, "dec_s": 0.0004})
        rc, done = self.run_plan(["AR"], world=w)
        self.assertEqual([r["id"] for r in done["boots"]], ["AR", "AR_c1"], done)
        self.assertFalse(done["boots"][0]["realization"]["realized"])
        self.assertTrue(done["boots"][1]["realization"]["realized"], done["boots"][1]["realization"])
        self.assertEqual([s["argv"][s["argv"].index("--max-total-tokens") + 1] for s in self.world.spawned], ["66560", "69632"])
        for s in self.world.spawned:
            self.assertEqual(s["env"][S.ENV_FORCE], "10:14:64")
        # decoders: one at a time, each after the previous one's first token; B only after the eighth
        rq = {q["key"]: q for q in self.reqs("AR_c1")}
        for j in range(1, 8):
            self.assertGreaterEqual(rq[f"R:D{j}"]["t_send_wall"], rq[f"R:D{j - 1}"]["t_first_wall"] - 1e-9)
        self.assertGreaterEqual(rq["R:B"]["t_send_wall"], rq["R:D7"]["t_first_wall"] - 1e-9)
        recs = read_recs(self.boot_dir("AR_c1"))
        ces = [x for x in recs if x["ev"] == "chunk_end"]
        self.assertEqual(len(ces), 1 + 8 + 4)
        self.assertEqual([x["ord"] for x in ces[9:]], [9, 10, 11, 12])
        self.assertEqual([x for x in recs if x["ev"] == "cell" and "stop" in x][0]["ord"], 10)

    def test_ar_all_candidates_unrealized_is_not_a_run_failure(self):
        rc, done = self.run_plan(["AR"], world=FakeWorld(opts={"dec_s": 0.0004}))
        self.assertEqual([r["id"] for r in done["boots"]], ["AR", "AR_c1", "AR_c2"])
        self.assertEqual(rc, 0)
        self.assertEqual(done["not_realized"], ["AR", "AR_c1", "AR_c2"])

    def test_abort_a_timing_from_jsonl(self):
        rc, done = self.run_plan(["A1"])
        self.assertEqual(rc, 0, done)
        r = done["boots"][0]
        part = r["realization"]["parts"]["ABORT_A"]
        self.assertTrue(part["realized"], part)
        sc = r["scene_results"]["ABORT_A"]
        self.assertTrue(sc["abort_sent"])
        ab = part["abort_inflight"][0]
        self.assertEqual(ab["ord"], sc["target_ord"])
        self.assertTrue(0 < ab["next_cell"] < 56)
        recs = read_recs(self.boot_dir("A1"))
        first_cell = next(x for x in recs if x["ev"] == "cell" and x["ord"] == sc["target_ord"] and x["i"] == 0)
        self.assertGreaterEqual(sc["abort_sent_wall"], first_cell["wall"])                  # sent AFTER the registered cell record was seen
        keys = [q["key"] for q in self.reqs("A1")]
        self.assertEqual(keys[-3:], ["ABA:abort", "ABA:resend", "PA:after"])
        self.assertIn("ABA:resend", keys)
        self.assertIn("PA:after", keys)
        ab_req = next(q for q in self.reqs("A1") if q["key"] == "ABA:abort")
        self.assertEqual(ab_req["finish"], "abort")
        resend = next(q for q in self.reqs("A1") if q["key"] == "ABA:resend")
        self.assertGreater(resend["cached_tokens"], 0)                                      # recorded, not judged
        self.assertEqual(resend["finish"], "length")

    def test_abort_b_between_stop_and_next_cell(self):
        rc, done = self.run_plan(["IAB"])
        self.assertEqual(rc, 0, done)
        r = done["boots"][0]
        part = r["realization"]["parts"]["ABORT_B"]
        self.assertTrue(part["realized"], part)
        self.assertEqual(self.spawned("IAB")[0]["env"][S.ENV_FORCE], "4:14:16")
        self.assertEqual([x["id"] for x in done["boots"]], ["IAB"])                         # no retry boot for abort (b)
        recs = read_recs(self.boot_dir("IAB"))
        self.assertLess(part["stop_index"], part["abort_index"])
        reqs = {q["key"]: q for q in self.reqs("IAB")}
        self.assertEqual(reqs["I:B"]["finish"], "abort")
        self.assertEqual(len(reqs["I:A"]["out_ids"]), 8)                                    # A's full output is stored for the comparison
        self.assertIn("PB:after", reqs)

    def test_g9_scene(self):
        rc, done = self.run_plan(["A3"])
        self.assertEqual(rc, 0, done)
        r = done["boots"][0]
        self.assertTrue(r["validity"]["valid"], r["validity"])
        g9 = r["realization"]["parts"]["G9"]
        for kd in S.G9_ENGINE_KINDS:
            self.assertTrue(g9["kinds"][kd]["reject_record"], kd)
        for kd in ("return_hidden_states", "input_embeds"):
            self.assertFalse(g9["kinds"][kd]["reject_record"], kd)                          # tokenizer refuses first: no engine record
        self.assertTrue(all(v["sent_after_first_cell"] for v in g9["kinds"].values()))
        self.assertTrue(g9["flush_refused_record"] and g9["update_refused_record"] and g9["flush_update_between_cells"])
        reqs = {q["key"]: q for q in self.reqs("A3")}
        for kd in S.G9_KINDS:
            self.assertEqual(reqs[f"G9:U:{kd}"]["http_status"], 400, kd)
            self.assertEqual(len(reqs[f"G9:S:{kd}"]["out_ids"]), 64)
        hits = self.spawned("A3")[0]["proc"].engine.hits
        paths = [p for p, _ in hits]
        i_flush, i_pause, i_upd, i_cont = (paths.index(x) for x in ("/flush_cache", "/pause_generation", "/update_weights_from_disk", "/continue_generation"))
        self.assertTrue(i_flush < i_pause < i_upd < i_cont)                                 # flush first; the update inside the pause bracket
        st = {p: s for p, s in hits if p in ("/flush_cache", "/update_weights_from_disk")}
        self.assertEqual(st, {"/flush_cache": 400, "/update_weights_from_disk": 400})
        # the supported request still ran to its full output after the refusals
        self.assertEqual(reqs["G9:F"]["finish"], "length")

    def test_g9_stock_fallback_exemption(self):
        w = FakeWorld(opts={"stock_fallback_on_reject": True})
        rc, done = self.run_plan(["A3"], world=w)
        r = done["boots"][0]
        self.assertEqual(r["status"], "OK", r)
        self.assertTrue(r["validity"]["valid"], r["validity"])

    def test_mutation_boots(self):
        rc, done = self.run_plan(["VR", "VS"])
        by = {r["id"]: r for r in done["boots"]}
        self.assertIn("VR", by)
        self.assertEqual(by["VR"]["status"], "OK", by["VR"])
        self.assertGreaterEqual(by["VR"]["realization"]["final_counters"]["mut_reinit_skipped"], 1)
        self.assertTrue(by["VR"]["realization"]["realized"], by["VR"]["realization"])
        self.assertGreaterEqual(by["VS"]["realization"]["final_counters"]["mut_stash"], 1)
        self.assertEqual([q["key"] for q in self.reqs("VS")], ["G6:cold", "G6:second"])
        env = self.spawned("VR")[0]["env"]
        self.assertEqual((env[S.ENV_MUT_NO_REINIT], env[S.ENV_MUT_GATE], env[S.ENV_FORCE]), ("1", "1", "3:14:16"))

    def test_mutation_server_death_is_evidence_not_retried(self):
        w = FakeWorld(opts={"die_on_mut": True})
        rc, done = self.run_plan(["VR"], world=w)
        self.assertEqual([r["id"] for r in done["boots"]], ["VR"])                         # a dead boot is not retried
        self.assertEqual(done["boots"][0]["status"], "DEAD")
        self.assertEqual(rc, 0)                                                              # death of a death_is_evidence boot is not a Job failure
        self.assertTrue((self.boot_dir("VR") / "DONE").exists())
        # the same death on an ordinary boot is a failure (rc 17)
        self.tearDown(); self.setUp()
        rc, done = self.run_plan(["IA1_k0_l13"], world=FakeWorld(opts={"die_on_mut": True}, boot_opts={"IA1_k0_l13": {"mutate_env": lambda b, e: e.update({S.ENV_MUT_NO_REINIT: "1", S.ENV_MUT_GATE: "1"})}}))
        self.assertEqual(done["boots"][0]["status"], "DEAD")
        self.assertEqual(rc, R.EXIT_BOOT)

    def test_server_rejects_bad_env_like_the_engine(self):
        w = FakeWorld(boot_opts={"A56": {"mutate_env": lambda b, e: e.update({"PDMUX_PREEMPT_PB": "1"})}})
        rc, done = self.run_plan(["A56"], world=w)
        self.assertEqual(done["boots"][0]["status"], "BOOT_FAIL")
        self.assertEqual(rc, R.EXIT_BOOT)

    def test_cross_boot_server_args_mismatch_stops_the_job(self):
        w = FakeWorld(boot_opts={"A56": {"info_override": {"chunked_prefill_size": 8192, "page_size": 64}}})
        rc, done = self.run_plan(["A0", "A56", "A3"], world=w)
        self.assertEqual(rc, R.EXIT_CONFIG)
        self.assertEqual(done["status"], "CONFIG_ABORT")
        self.assertEqual([r["id"] for r in done["boots"]], ["A0", "A56"])                  # the Job stopped at the mismatching boot
        self.assertIn("differ from the first boot", done["config_abort"])

    def test_registered_value_violation_is_rc16(self):
        w = FakeWorld(opts={"info_override": {"enable_mixed_chunk": True}})
        rc, done = self.run_plan(["A0"], world=w)
        self.assertEqual(rc, R.EXIT_CONFIG)

    def test_ar_excludes_max_total_tokens_from_the_cross_boot_pin(self):
        w = FakeWorld(opts={"dec_s": 0.0004})
        rc, done = self.run_plan(["A0", "AR"], world=w)
        self.assertNotEqual(rc, R.EXIT_CONFIG, done)

    def test_resume_skips_done_boots_and_carries_over(self):
        rc, done = self.run_plan(["A0", "A56"])
        self.assertEqual(rc, 0)
        n = len(self.world.spawned)
        ctx = self.world.ctx(self.tmp)
        rc = R.run_job(ctx, self.out, plan=small_plan("A0", "A56"))
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.world.spawned), n)                                       # nothing re-run
        d2 = json.loads((self.out / "RUN_DONE.json").read_text())
        self.assertTrue(all(r.get("skipped_done") for r in d2["boots"]))
        self.assertTrue((self.out / "RUN_DONE.prev1.json").exists())                       # the earlier RUN_DONE is kept
        # a tampered boot is re-run as r2 and r1 stays (a re-run never erases evidence)
        (self.boot_dir("A56") / "requests.jsonl").write_text("x\n")
        R.run_job(ctx, self.out, plan=small_plan("A0", "A56"))
        self.assertTrue(self.boot_dir("A56", 2).exists() and self.boot_dir("A56", 1).exists())
        self.assertEqual(len(self.world.spawned), n + 1)
        # --resume-from: carried boot dirs, plan / seal checked
        out2 = self.tmp / "raw2"
        (self.out / "harness_seal_sha256.txt").write_text("abc\n")
        out2.mkdir()
        (out2 / "harness_seal_sha256.txt").write_text("abc\n")
        rc = R.run_job(ctx, out2, plan=small_plan("A0", "A56"), resume_from=self.out)
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.world.spawned), n + 1)
        self.assertTrue((out2 / "origin_jobs" / "raw" / "boots").is_dir())
        (out2 / "harness_seal_sha256.txt").write_text("different\n")
        out3 = self.tmp / "raw3"
        out3.mkdir()
        (out3 / "harness_seal_sha256.txt").write_text("other\n")
        self.assertEqual(R.run_job(ctx, out3, plan=small_plan("A0", "A56"), resume_from=self.out), R.EXIT_PREFLIGHT)
        self.assertEqual(json.loads((out3 / "RUN_DONE.json").read_text())["status"], "RESUME_MISMATCH")

    def test_boots_filter(self):
        rc, done = self.run_plan(["A0", "A56"], boots={"A56"})
        self.assertEqual([r["id"] for r in done["boots"]], ["A56"])

    def test_secrets_never_reach_the_server_or_the_raw_tree(self):
        rc, done = self.run_plan(["A56"])
        for s in self.world.spawned:
            self.assertNotIn("HF_TOKEN", s["env"])
            self.assertFalse([k for k in s["env"] if k.startswith("PDMUX_PREEMPT")])
        blob = b"".join(p.read_bytes() for p in self.out.rglob("*") if p.is_file())
        self.assertNotIn(b"SECRET-DO-NOT-LEAK", blob)


# ====================================================================================================================== job script
class TestJobScript(unittest.TestCase):
    base = {"PATH": os.environ.get("PATH", ""), "PDMUX_JOB_NAME": "t"}

    def run_sh(self, script, extra, d, base=None):
        env = dict(base or self.base, PDMUX_LCG_SUMMARY=d + "/s", PDMUX_DATA=d + "/d", **extra)
        return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True, timeout=120)

    def test_gating(self):
        d = tempfile.mkdtemp()
        r = self.run_sh(LG / "lcg_job.sh", {}, d)
        self.assertEqual(r.returncode, 16)
        self.assertIn("ABORT_UNSEALED", r.stderr)
        r = self.run_sh(LG / "lcg_job.sh", {"PDMUX_LCG_SEALED": "1", "PDMUX_LCG_TEST_MODE": "1"}, d)
        self.assertEqual(r.returncode, 16)
        self.assertIn("exclusive", r.stderr)
        r = self.run_sh(LG / "lcg_job.sh", {"PDMUX_LCG_TEST_MODE": "1", "PDMUX_LCG_TEST_SKIP_RUN": "1"}, d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((Path(d) / "s" / "raw" / "SHA256SUMS").exists())
        shutil.rmtree(d)

    def test_sealed_refuses_without_harness_digest_file(self):
        d = tempfile.mkdtemp()
        cp = Path(d) / "t" / "workspace" / "engine-port" / "results" / "layerchunk_gate"
        cp.mkdir(parents=True)
        shutil.copy(LG / "lcg_job.sh", cp)
        r = self.run_sh(cp / "lcg_job.sh", {"PDMUX_LCG_SEALED": "1"}, d)
        self.assertEqual(r.returncode, 13, r.stderr)
        self.assertIn("ABORT_HARNESS_DIGEST", r.stderr)
        (cp / "LCG_HARNESS_SHA256").write_text("0" * 64 + "  results/layerchunk_gate/lcg_job.sh\n")
        r = self.run_sh(cp / "lcg_job.sh", {"PDMUX_LCG_SEALED": "1"}, d + "/b")
        self.assertEqual(r.returncode, 13, r.stderr)
        shutil.rmtree(d)

    def test_sealed_refuses_open_placeholders(self):
        """A self-consistent copy (digest file passes) of the real harness: the runner's seal-check lists the open placeholders -> rc 16."""
        d = Path(tempfile.mkdtemp())
        root = d / "workspace" / "engine-port"
        cp = root / "results" / "layerchunk_gate"
        cp.mkdir(parents=True)
        for n in ("lcg_spec.py", "lcg_runner.py", "lcg_job.sh"):
            shutil.copy(LG / n, cp)
        for rel in ("src/multiplex/layerchunk.py", "src/patches/layerchunk_scheduler.patch", "src/patches/layerchunk_tp_worker.patch"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ENG / rel, root / rel)
        shutil.copy(PREREG, cp)
        (cp / "LCG_HARNESS_SHA256").write_text(f"{hashlib.sha256((cp / 'lcg_job.sh').read_bytes()).hexdigest()}  results/layerchunk_gate/lcg_job.sh\n")
        r = subprocess.run(["bash", str(cp / "lcg_job.sh")], env=dict(self.base, PDMUX_LCG_SEALED="1", PDMUX_LCG_SUMMARY=str(d / "s"), PDMUX_DATA=str(d / "d")), capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 16, r.stderr)
        self.assertIn("ABORT_PLACEHOLDERS", r.stderr)
        self.assertIn("G8_KV_SQUEEZE_DECISION", (d / "s" / "seal_check.json").read_text())
        shutil.rmtree(d)

    def test_test_mode_return_code_handling_and_gpu_refusal(self):
        d = Path(tempfile.mkdtemp())
        cp = d / "workspace" / "engine-port" / "results" / "layerchunk_gate"
        cp.mkdir(parents=True)
        shutil.copy(LG / "lcg_job.sh", cp)
        stub = d / "stubbin"
        stub.mkdir()
        (stub / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")
        (stub / "nvidia-smi").chmod(0o755)
        base = dict(self.base, PATH=f"{stub}:{self.base['PATH']}")
        for rc in (0, 19, 17):
            (d / f"s{rc}").mkdir()
            (d / f"s{rc}" / "harness_check.txt").write_text("")
            (cp / "lcg_runner.py").write_text(f"import sys, pathlib\nprint('stub runner', sys.argv[1:])\nif sys.argv[1] == 'run': pathlib.Path(sys.argv[sys.argv.index('--out') + 1], 'f with space.txt').write_text('x')\nsys.exit({rc} if sys.argv[1] == 'run' else 0)\n")
            r = subprocess.run(["bash", str(cp / "lcg_job.sh")], env=dict(base, PDMUX_LCG_TEST_MODE="1", PDMUX_LCG_TEST_RUN="1", PDMUX_LCG_SUMMARY=str(d / f"s{rc}"), PDMUX_DATA=str(d / "d"),
                                                                           PDMUX_LCG_RESUME_FROM="/origin"), capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, rc, r.stdout + r.stderr)
            self.assertIn("rc=%d" % rc, r.stdout)
            raw = d / f"s{rc}" / "raw"
            self.assertTrue((raw / "f with space.txt").exists())
            self.assertTrue((raw / "summary" / "harness_check.txt").exists())
            self.assertEqual(subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=raw).returncode, 0)
        # a GPU visible refuses TEST_MODE + TEST_RUN
        (stub / "nvidia-smi").write_text("#!/bin/bash\necho 'GPU 0: NVIDIA A100 (UUID: GPU-x)'\n")
        r = subprocess.run(["bash", str(cp / "lcg_job.sh")], env=dict(base, PDMUX_LCG_TEST_MODE="1", PDMUX_LCG_TEST_RUN="1", PDMUX_LCG_SUMMARY=str(d / "sg"), PDMUX_DATA=str(d / "d")),
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 16)
        self.assertIn("ABORT_TEST_GPU", r.stderr)
        shutil.rmtree(d)

    def test_script_reads_values_from_spec_not_literals(self):
        text = (LG / "lcg_job.sh").read_text()
        self.assertNotIn(S.DIGEST_U, text)
        self.assertNotIn(S.DIGEST_A, text)
        self.assertIn("get digest_u", text)
        self.assertIn("PDMUX_LAYERCHUNK_ENGINE=1", text)
        self.assertIn("env -u PDMUX_PREEMPT_ENGINE", text)                                   # tree A: no preempt build
        r = subprocess.run([sys.executable, str(LG / "lcg_runner.py"), "get", "digest_a"], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), S.DIGEST_A)
        r = subprocess.run([sys.executable, str(LG / "lcg_runner.py"), "get", "snapshot", "--hf-home", "/h"], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), f"/h/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots/{S.MODEL_REV}")

    def test_sidecar_and_preflight_checks(self):
        d = Path(tempfile.mkdtemp())
        good = d / "sc"
        good.write_text("".join(f"{k}={v}\n" for k, v in S.SIDECAR_A.items()))
        self.assertEqual(R.sidecar_problem("A", good), "")
        bad = d / "sc2"
        bad.write_text(good.read_text().replace("layerchunk_sha256=a8", "layerchunk_sha256=b8"))
        self.assertIn("layerchunk_sha256", R.sidecar_problem("A", bad))
        self.assertTrue(R.sidecar_problem("A", d / "none"))
        self.assertEqual(R.sidecar_problem("U", d / "none"), "")
        self.assertTrue(R.sidecar_problem("U", good))
        snap = Path.home() / ".cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-Nano-9B-v2-Base/snapshots" / S.MODEL_REV
        if snap.is_dir():
            self.assertEqual(R.preflight(str(snap))["problems"], [])                      # the registered pattern / vocab / special ids hold for the real snapshot
        bad_dir = d / "snap"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(json.dumps({"hybrid_override_pattern": "M" * 56, "num_hidden_layers": 56, "vocab_size": 131072}))
        (bad_dir / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 5000, "special": True}]}))
        pr = R.preflight(str(bad_dir))["problems"]
        self.assertTrue(any("pattern" in x for x in pr) and any("special id" in x for x in pr))
        shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
