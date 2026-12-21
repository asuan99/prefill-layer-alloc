"""CPU tests of the layerchunk correctness gate collection harness (results/layerchunk_gate/lcg_spec.py, lcg_runner.py, lcg_job.sh, lcg_mkseal.sh).  PREREG_LCGATE rev1.2 (G8 / AR boot dropped, user decision 2026-12-21).
No GPU, no SGLang: a loopback fake server (HTTP: /generate SSE + batch, /abort_request, /flush_cache, /pause_generation, /update_weights_from_disk, /get_load, /health, /server_info) drives a fake
single-thread scheduler that writes the engine's JSONL records (boot / cell / chunk_end / abort_inflight / reject_request / refuse_* / summary, fields as layerchunk.py writes them) and server.log lines.
The fake's env handling goes through the REAL layerchunk.LayerChunkConfig.from_env, so an env the engine would reject (preempt flags, a knob without PDMUX_LAYERCHUNK=1, a mutation without its gate)
makes the fake boot die here too.

  spec     : 19 boots in order (no AR), trees, plans, FORCE strings (2+k / 3:14:<D> / 4:14:16), every l an interior cut of its plan (layerchunk's own validation), laddered candidates, env
             (health generation 0, ms log, no PDMUX_PREEMPT_*, mutation names from the engine constants), registered values pinned to the PREREG text, seal-check fails on open placeholders, a reintroduced AR boot is caught
  runner   : realization bookkeeping on synthetic records, validity (sec 2), env scrub, JSONL follower
  fake job : every scene end to end (G6, S, M, REF, I with warmup -> A -> B and JSONL-following abort timing, G9, mutation boots), candidate retries, death evidence, resume, rc codes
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
PREREG = next(LG.glob("PREREG_LCGATE_rev1.3_*.html"))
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
        self.assertEqual(len(ids), 19)
        self.assertEqual(tuple(ids), S.EXPECTED_BOOT_IDS)
        self.assertEqual(ids, ["U1", "A0", "A56", "A3", "A1", "IA1_k0_l13", "IA1_k2_l14", "IA1_k3_l15", "IA1_k0_l15", "IA1_k2_l13", "IA1_k3_l14",
                               "IA3_k0_l14", "IA3_k3_l42", "IA3_k2_l42", "IA3_k3_l14", "IAB", "U2", "VR", "VS"])
        self.assertEqual([b["row"] for b in p["boots"]], list(range(1, 20)))
        self.assertFalse([i for i in ids if i.startswith("AR")])
        trees = {b["id"]: b["tree"] for b in p["boots"]}
        self.assertEqual({k for k, v in trees.items() if v == "U"}, {"U1", "U2"})
        rt = {b["id"]: b["runtime"] for b in p["boots"]}
        self.assertEqual((rt["U1"], rt["A0"], rt["A56"], rt["A3"], rt["A1"]), (None, None, "56", "14,28,42", "every:1"))
        self.assertTrue(all(rt[i] == "every:1" for i in ids[5:11]) and all(rt[i] == "14,28,42" for i in ids[11:15]) and rt["IAB"] == "every:1")
        self.assertEqual((rt["VR"], rt["VS"]), ("14,28,42",) * 2)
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
        self.assertEqual(f["VR"], "3:14:16")
        for bid in ("U1", "U2", "A0", "A56", "A3", "A1", "VS"):
            self.assertIsNone(f[bid])                                                   # S / M / G6 / abort(a) / G9 boots carry no FORCE (sec 3-7 row 5)
        self.assertEqual(S.I_A1_CELLS, ((0, 13), (2, 14), (3, 15), (0, 15), (2, 13), (3, 14)))
        self.assertEqual(S.I_A3_CELLS, ((0, 14), (3, 42), (2, 42), (3, 14)))

    def test_every_force_layer_is_interior_cut_by_layerchunk_validation(self):
        for cand in range(3):
            for b in S.make_plan()["boots"]:
                if b["ladder"]:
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
        self.assertFalse(hasattr(S, "R_M_LADDER") or hasattr(S, "r_candidate"))           # G8 dropped (rev1.2)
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
        for b in S.make_plan()["boots"]:
            self.assertNotIn("--max-total-tokens", S.server_argv(b))

    def test_registered_values_match_prereg_text(self):
        for needle in (S.DIGEST_U, S.DIGEST_A, "3:14:&lt;D", "4:14:16", "20261220", "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0", "SGLANG_LOG_MS=1", "--chunked-prefill-size 8192",
                       "(8,16) → (24,32) → (48,64)", "PDMUX_LAYERCHUNK_MUTATION_GATE=1"):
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
        for tag in ("G6P", "S512_0", "S65536_2", "S8193", "S12345", "M0_L", "IB", "G9S_regex"):
            ids = S.ids_for(tag)
            self.assertEqual(len(ids), S.prompt_len(tag))
            self.assertTrue(min(ids) >= 1000 and max(ids) < 131072)
            self.assertEqual(ids, S.ids_for(tag))
        self.assertEqual(S.prompt_len("S8193"), 8193)
        self.assertEqual(S.prompt_len("S12345"), 12345)
        self.assertNotEqual(S.ids_for("S512_0"), S.ids_for("S512_1"))
        self.assertNotEqual(S.ids_for("S512_0")[:50], S.ids_for("S8192_0")[:50])         # no shared prefix between prompts
        self.assertEqual(S.prompt_ids("x", 5), S.prompt_ids("x", 5))
        self.assertEqual(sorted(set(S.PROMPTS.values())), [512, 8192, 8193, 12345, 20480, 32768, 65536])
        # every REF request has a prompt in the registry and every I / R / abort / G9 consumer finds its tag
        for _, tag, _ in S.u_reference_requests():
            self.assertIn(tag, S.PROMPTS)

    def test_g8_is_absent_from_the_harness(self):
        for name in ("G8_KV_SQUEEZE_DECISION", "R_M_LADDER", "R_FORCE", "R_DEC_N", "RETRACT_RX", "RETRACT_BOUNDARY_S", "r_candidate"):
            self.assertFalse(hasattr(S, name), name)
        for name in ("scene_r", "real_ar", "retract_times"):
            self.assertFalse(hasattr(R, name), name)
        self.assertNotIn("R", R.SCENES)
        self.assertFalse([t for t in S.PROMPTS if t.startswith("R")])
        self.assertFalse([k for k, _, _ in S.u_reference_requests() if k.startswith("R")])
        self.assertIn("G8", PREREG_TEXT)                                               # the registration states the removal ...
        self.assertIn("판정에서 뺐", PREREG_TEXT)

    def test_seal_problems_empty_with_rev12_prereg(self):
        self.assertEqual(S.seal_problems(), [])
        self.assertNotIn("DRAFT", PREREG.name)
        self.assertEqual(len(list(LG.glob("PREREG_LCGATE_rev1.3_*.html"))), 1)
        r = subprocess.run([sys.executable, str(LG / "lcg_runner.py"), "seal-check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_rev13_registration_text(self):
        """R-1 rule verbatim, the F8 line, disclosures #18-#21, rev1.2 superseded, the five sentences and the audit/r2 text untouched (audit C2)."""
        for frag in ("V1 사망 경로 증거(rev1.3, 실행 전 등록): VR boot에서 서버가 죽고 mut_reinit_skipped ≥ 1 기록이 없을 때, 다음 넷이 모두 서면 mut_reinit_skipped ≥ 1로 센다",
                     "(1) B 첫 chunk_end 앞 chunk_end 2개(R1)와 rids = {B}인 ord 2 chunk_end, (2) ord 3·b = 14·stop = D인 cell 기록, (3) A 요청의 누적 출력 token 수가 ord 2 chunk_end wall 이전 마지막 스트림 사건보다 stop cell 기록 wall 이후 스트림 사건에서 더 크다(끼움 decode가 돌아 dirty = true, layerchunk.py:577·:601-603 [유도]), (4) 그 뒤 ord 3 cell 기록 0. 하나라도 빠지면 등록 규칙 그대로(mut_reinit_skipped = 0 → UNRESOLVED).",
                     "<tr><td>사망 + (1)–(4) 모두</td><td>DETECTED(서버 오류)</td></tr>", "<tr><td>사망 + 하나라도 빠짐</td><td>UNRESOLVED</td></tr>", "<tr><td>생존</td><td>등록 규칙 그대로</td></tr>",
                     "G9(ii) 갱신 성공이라도 refuse_inflight 기록이 없고 pause 시점에 진행 중 chunk가 없었으면(update_wall이 어느 chunk의 첫 cell 기록과 chunk_end wall 사이에도 없음) NOT_REALIZED.",
                     "#18 resume/boots 재실행: 이 게이트 라벨은 한 Job 안의 boot로만 내고, 넘겨받은 boot와의 비교는 기술값이다. #19 sglang.__file__은 같은 env의 별도 인터프리터로 확인. "
                     "#20 G9 비지원 요청 본문(max_new_tokens 8, regex [a-z]+, input_embeds 8차원 1개, 첫 cell 기록 미관측이면 플래그 달고 송신). #21 out_ids = output_token_logprobs의 token id."):
            self.assertIn(frag, PREREG_TEXT)
        old = next(LG.glob("PREREG_LCGATE_rev1.2_*.html")).read_text()
        self.assertIn("SUPERSEDED", old)
        self.assertNotIn("SUPERSEDED", PREREG_TEXT)

        def sec11(t):
            return t[t.index("<h2>11. 결과 문서에 그대로 넣을 문장</h2>"):t.index("<h2>12.")]
        self.assertEqual(sec11(PREREG_TEXT), sec11(old))                                    # five sentences, byte-identical
        self.assertEqual(sec11(PREREG_TEXT).count("<li>"), 5)
        self.assertEqual(old[old.index("<h2>0-rev1.2."):old.index("<h2>0-r2.")], PREREG_TEXT[PREREG_TEXT.index("<h2>0-rev1.2."):PREREG_TEXT.index("<h2>0-r2.")])
        self.assertEqual(S.make_plan()["prereg"], "rev1.3")

    def test_a_draft_prereg_name_still_blocks_sealing(self):
        old = S.LCG_SEAL_PREREG_GLOB
        d = Path(tempfile.mkdtemp())
        (d / "PREREG_LCGATE_rev1.3_DRAFT.html").write_text("x")
        try:
            S.LCG_SEAL_PREREG_GLOB = str(d / "PREREG_LCGATE_rev1.3_*.html")
            self.assertTrue(any("DRAFT" in x for x in S.seal_problems()))
        finally:
            S.LCG_SEAL_PREREG_GLOB = old
            shutil.rmtree(d)

    def test_mutant_reintroduced_ar_boot_is_caught(self):
        orig = S.make_plan

        def with_ar():
            p = orig()
            b = json.loads(json.dumps(p["boots"][-1]))
            b.update(id="AR", row=20, scenes=["R"], runtime="14,28,42", force="10:14:64", max_total_tokens=65536 + 1024)
            p["boots"].append(b)
            return p
        S.make_plan = with_ar
        try:
            pr = S.seal_problems()
        finally:
            S.make_plan = orig
        self.assertTrue(any("AR" in x or "retract" in x for x in pr), pr)
        self.assertEqual(S.seal_problems(), [])
        # the same for a lever slipped into an existing boot
        def with_lever():
            p = orig()
            p["boots"][1]["max_total_tokens"] = 70000
            return p
        S.make_plan = with_lever
        try:
            self.assertTrue(any("max_total_tokens" in x for x in S.seal_problems()))
        finally:
            S.make_plan = orig

    def test_mkseal_refuses_while_open(self):
        # rev1.2: nothing is open, so the script would WRITE the seal; this test must not seal -> run it only against a refusing state (drifted engine bytes in a scratch copy)
        d = Path(tempfile.mkdtemp())
        root = d / "workspace" / "engine-port"
        cp = root / "results" / "layerchunk_gate"
        cp.mkdir(parents=True)
        for n in ("lcg_spec.py", "lcg_runner.py", "lcg_job.sh", "lcg_mkseal.sh"):
            shutil.copy(LG / n, cp)
        for rel in ("src/multiplex/layerchunk.py", "src/patches/layerchunk_scheduler.patch", "src/patches/layerchunk_tp_worker.patch"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ENG / rel, root / rel)
        shutil.copy(PREREG, cp)
        with open(root / "src/patches/layerchunk_scheduler.patch", "ab") as f:
            f.write(b"\n")
        r = subprocess.run(["bash", str(cp / "lcg_mkseal.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("open placeholders", r.stderr)
        self.assertFalse((cp / "LCG_HARNESS_SHA256").exists())
        shutil.rmtree(d)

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

    def test_server_env_scrubs_idle_strict_mem_check(self):
        """rev1.3 R-3 (audit F5): the Job env must not be able to turn the idle leak check off (stock default True applies)."""
        c = FakeWorld().ctx(tempfile.mkdtemp(), base_env={"PATH": "/p", "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "0", "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY": "0"})
        for bid in ("U1", "A3"):
            e = R.server_env(c, boot_of(bid), "/cache/x", None if bid == "U1" else "/l.jsonl")
            self.assertNotIn("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE", e)
            self.assertNotIn("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY", e)
        self.assertIn("SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE", S.ENV_SCRUB_NAMES)

    def test_realization_of_survives_scenes_that_left_no_result(self):
        """rev1.3 R-2 (audit F2): a scene that ended in ServerDead has no scene_res entry; no KeyError, parts exist, the rid names are the fixed ones."""
        for bid, scenes in (("VR", ["I"]), ("IAB", ["ABORT_B"]), ("A3", ["ABORT_A", "G9"])):
            b = dict(boot_of(bid), scenes=scenes)
            sc = type("SC", (), {"rid": lambda self, key: f"lcg.{bid}.{key}.end"})()
            out = R.realization_of(b, sc, {}, [], [], "")
            self.assertNotIn("error", out)
            self.assertEqual(sorted(out["parts"]), sorted(scenes))
            self.assertIn("final_counters", out)
        part = R.realization_of(dict(boot_of("A3"), scenes=["ABORT_A"]), sc, {}, [], [], "")["parts"]["ABORT_A"]
        self.assertFalse(part["realized"])
        self.assertTrue(any("target_ord" in w for w in part["why"]), part)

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
        self.assertEqual(R.pins_differ(a, dict(b, page_size=64), {}), ["max_total_tokens", "page_size"])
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


def v1_death_path_evidence(recs, reqs, bid, force_ord, d):
    """Test-side reading of the rev1.3 V1 death-path rule (PREREG sec 0-rev1.3 (a)); the real reader is lcg_analyze.py (after the seal).  Shows the harness files suffice."""
    b_rid, a_rid = f"lcg.{bid}.I:B.end", f"lcg.{bid}.I:A.end"
    ces = [r for r in recs if r.get("ev") == "chunk_end"]
    pre = next((i for i, r in enumerate(ces) if set(r.get("rids") or []) == {b_rid}), len(ces))
    ce2 = next((r for r in ces if r.get("ord") == force_ord - 1 and set(r.get("rids") or []) == {b_rid}), None)
    c1 = pre == 2 and ce2 is not None
    stop = next((r for r in recs if r.get("ev") == "cell" and r.get("ord") == force_ord and r.get("stop") == d and r.get("b") == boot_of(bid)["params"]["l"]), None)
    c2 = stop is not None
    a_ev = next((q.get("stream_events") for q in reqs if q["rid"] == a_rid), None) or []
    c3 = False
    if c1 and c2 and a_ev:
        before = [n for w, n in a_ev if w <= ce2["wall"]]
        after = [n for w, n in a_ev if w >= stop["wall"]]
        c3 = bool(before) and bool(after) and max(after) > before[-1]
    c4 = c2 and not [r for r in recs if r.get("ev") == "cell" and r.get("ord") == force_ord and r["wall"] > stop["wall"]]
    return {"c1": c1, "c2": c2, "c3": c3, "c4": bool(c4)}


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

    def test_stream_events_are_recorded_per_request(self):
        """rev1.3 R-1: every streamed request record carries (wall, cumulative completion_tokens) per stream event."""
        rc, done = self.run_plan(["U1"])
        for q in self.reqs("U1"):
            ev = q["stream_events"]
            if q["key"].startswith("M:"):                                                   # M is one non-streamed batch call (disclosure #5): no stream events
                self.assertEqual(ev, [])
                continue
            self.assertTrue(ev and all(len(e) == 2 for e in ev), q["key"])
            self.assertEqual([e[1] for e in ev], sorted(e[1] for e in ev))          # cumulative, non-decreasing
            self.assertEqual(ev[-1][1], q["max_new"])
            self.assertTrue(q["t_send_wall"] <= ev[0][0] <= q["t_end_wall"])

    def test_vr_death_keeps_the_ledger_and_the_v1_death_path_evidence(self):
        """rev1.3 R-1 + R-2: VR dies mid-scene (fake: on the mutated resume).  The realization ledger survives (no KeyError) and the files carry what the registered
        four-condition rule needs; mut_reinit_skipped in the JSONL stays 0 (the audit's F1 reproduction)."""
        rc, done = self.run_plan(["VR"], world=FakeWorld(opts={"die_on_mut": True}))
        r = done["boots"][0]
        self.assertEqual(r["status"], "DEAD")
        real = r["realization"]
        self.assertNotIn("error", real)
        self.assertIsNotNone(real["parts"]["I"]["stop_index"], real)                  # R-2
        recs = [json.loads(x) for x in (self.boot_dir("VR") / "layerchunk.jsonl").read_text().splitlines()]
        self.assertEqual(max((x.get("c") or {}).get("mut_reinit_skipped", 0) for x in recs), 0)      # F1: the counter never reached a record
        ev = v1_death_path_evidence(recs, self.reqs("VR"), "VR", S.FORCE_ORD0 + boot_of("VR")["params"]["k"], boot_of("VR")["params"]["D"])
        self.assertEqual(ev, {"c1": True, "c2": True, "c3": True, "c4": True}, ev)
        # each condition is falsifiable on the same files: no stream events -> (3) fails; a cell record after the stop -> (4) fails
        no_ev = [dict(q, stream_events=None) for q in self.reqs("VR")]
        self.assertFalse(v1_death_path_evidence(recs, no_ev, "VR", 3, boot_of("VR")["params"]["D"])["c3"])
        extra = recs + [{"ev": "cell", "ord": 3, "i": 99, "wall": time.time(), "b": 28}]
        self.assertFalse(v1_death_path_evidence(extra, self.reqs("VR"), "VR", 3, boot_of("VR")["params"]["D"])["c4"])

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

    def test_max_total_tokens_is_compared_across_boots(self):
        """rev1.2: no boot carries a KV lever, so a differing max_total_tokens is a pin violation like any other."""
        info = {"attention_backend": "flashinfer", "max_total_tokens": 5, "mamba_scheduler_strategy": "no_buffer", "max_mamba_cache_size": 3}
        self.assertEqual(R.pins_differ(R.pin_args(info, {}), R.pin_args(dict(info, max_total_tokens=70000), {}), {}), ["max_total_tokens"])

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

    def test_sealed_refuses_resume_and_boot_subset(self):
        """rev1.3 R-4 (disclosure #18): a sealed Job takes neither PDMUX_LCG_RESUME_FROM nor PDMUX_LCG_BOOTS; TEST_MODE still does."""
        for var in ("PDMUX_LCG_RESUME_FROM", "PDMUX_LCG_BOOTS"):
            d = tempfile.mkdtemp()
            r = self.run_sh(LG / "lcg_job.sh", {"PDMUX_LCG_SEALED": "1", var: "x"}, d)
            self.assertEqual(r.returncode, 16, r.stderr)
            self.assertIn("ABORT_CONFIG", r.stderr)
            self.assertIn(var, r.stderr)
            self.assertFalse((Path(d) / "s" / "raw").exists())                            # refused before anything was created
            shutil.rmtree(d)
        d = tempfile.mkdtemp()
        r = self.run_sh(LG / "lcg_job.sh", {"PDMUX_LCG_TEST_MODE": "1", "PDMUX_LCG_TEST_SKIP_RUN": "1", "PDMUX_LCG_RESUME_FROM": "x", "PDMUX_LCG_BOOTS": "U1"}, d)
        self.assertEqual(r.returncode, 0, r.stderr)
        shutil.rmtree(d)

    def test_plan_variant_env_is_validated_and_sealed_refusals_stay(self):
        """G7a addendum: PDMUX_LCG_PLAN is empty or g7a; anything else is refused (rc 16) before anything is created; a sealed g7a Job still takes no RESUME_FROM / BOOTS."""
        for extra in ({"PDMUX_LCG_SEALED": "1", "PDMUX_LCG_PLAN": "g7b"}, {"PDMUX_LCG_TEST_MODE": "1", "PDMUX_LCG_PLAN": "G7A"}):
            d = tempfile.mkdtemp()
            r = self.run_sh(LG / "lcg_job.sh", extra, d)
            self.assertEqual(r.returncode, 16, r.stderr)
            self.assertIn("not a registered plan variant", r.stderr)
            self.assertFalse((Path(d) / "s" / "raw").exists())
            shutil.rmtree(d)
        for var in ("PDMUX_LCG_RESUME_FROM", "PDMUX_LCG_BOOTS"):
            d = tempfile.mkdtemp()
            r = self.run_sh(LG / "lcg_job.sh", {"PDMUX_LCG_SEALED": "1", "PDMUX_LCG_PLAN": "g7a", var: "x"}, d)
            self.assertEqual(r.returncode, 16, r.stderr)
            self.assertIn("ABORT_CONFIG", r.stderr)
            shutil.rmtree(d)

    def test_plan_variant_is_passed_to_the_runner(self):
        d = Path(tempfile.mkdtemp())
        cp = d / "workspace" / "engine-port" / "results" / "layerchunk_gate"
        cp.mkdir(parents=True)
        shutil.copy(LG / "lcg_job.sh", cp)
        stub = d / "stubbin"
        stub.mkdir()
        (stub / "nvidia-smi").write_text("#!/bin/bash\nexit 0\n")
        (stub / "nvidia-smi").chmod(0o755)
        (cp / "lcg_runner.py").write_text("import sys\nprint('ARGS', sys.argv[1:])\nsys.exit(0)\n")
        base = dict(self.base, PATH=f"{stub}:{self.base['PATH']}")
        for variant, want in (("g7a", "'--plan-variant', 'g7a'"), ("", "'--plan-variant', ''")):
            sd = d / ("s_" + (variant or "default"))
            sd.mkdir()
            (sd / "harness_check.txt").write_text("")
            extra = {"PDMUX_LCG_PLAN": variant} if variant else {}
            r = subprocess.run(["bash", str(cp / "lcg_job.sh")], env=dict(base, PDMUX_LCG_TEST_MODE="1", PDMUX_LCG_TEST_RUN="1", PDMUX_LCG_SUMMARY=str(sd), PDMUX_DATA=str(d / "d"), **extra),
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            run_line = next(x for x in r.stdout.splitlines() if x.startswith("ARGS ['run'"))
            self.assertIn(want, run_line)
        text = (LG / "lcg_job.sh").read_text()
        for tail in ('seal-check --plan-variant "${plan_variant}"', 'preflight --snapshot "${snap}" --plan-variant "${plan_variant}"'):
            self.assertIn(tail, text)                                                              # the sealed-only calls cannot be run here: pin the text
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
        with open(root / "src/patches/layerchunk_scheduler.patch", "ab") as f:        # drifted engine bytes = the open problem (rev1.2 has no other placeholder)
            f.write(b"\n")
        (cp / "LCG_HARNESS_SHA256").write_text(f"{hashlib.sha256((cp / 'lcg_job.sh').read_bytes()).hexdigest()}  results/layerchunk_gate/lcg_job.sh\n")
        r = subprocess.run(["bash", str(cp / "lcg_job.sh")], env=dict(self.base, PDMUX_LCG_SEALED="1", PDMUX_LCG_SUMMARY=str(d / "s"), PDMUX_DATA=str(d / "d")), capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 16, r.stderr)
        self.assertIn("ABORT_PLACEHOLDERS", r.stderr)
        self.assertIn("layerchunk_scheduler.patch", (d / "s" / "seal_check.json").read_text())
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


class TestSymlinkedResults(unittest.TestCase):
    """Job 2026-12-20 (pdmux-layerchunk-gate-a806f36-20261220183420) died rc 16: job_entry.sh:127-130 makes results/ a symlink to the
    run volume, and lcg_spec.py took ENG from Path(__file__).resolve(), i.e. the volume, where src/ does not exist.  Rebuild that
    layout and run seal-check through the symlink; a resolve() mutant must fail."""

    def _layout(self, d, spec_text=None):
        proj = Path(d) / "proj" / "workspace" / "engine-port"
        for sub in ("src", "scripts", "env"):
            shutil.copytree(ENG / sub, proj / sub, ignore=shutil.ignore_patterns("__pycache__"))
        vol = Path(d) / "run" / "results"
        (vol / "layerchunk_gate").mkdir(parents=True)
        for f in LG.iterdir():
            if f.is_file():
                shutil.copy(f, vol / "layerchunk_gate" / f.name)
        if spec_text is not None:
            (vol / "layerchunk_gate" / "lcg_spec.py").write_text(spec_text)
        os.symlink(vol, proj / "results")
        return proj

    def _seal_check(self, proj):
        return subprocess.run([sys.executable, str(proj / "results" / "layerchunk_gate" / "lcg_runner.py"), "seal-check"],
                              capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))

    def test_seal_check_through_symlinked_results(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._seal_check(self._layout(d))
            self.assertEqual(r.returncode, 0, r.stderr[-600:])
            self.assertEqual(json.loads(r.stdout.strip().splitlines()[-1]), {"problems": []})

    def test_g7a_seal_check_through_symlinked_results(self):
        with tempfile.TemporaryDirectory() as d:
            proj = self._layout(d)
            for v in ("g7a", ""):
                r = subprocess.run([sys.executable, str(proj / "results" / "layerchunk_gate" / "lcg_runner.py"), "seal-check", "--plan-variant", v], capture_output=True, text=True, timeout=120,
                                   env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
                self.assertEqual(r.returncode, 0, r.stderr[-600:])
                self.assertEqual(json.loads(r.stdout.strip().splitlines()[-1]), {"problems": []})

    def test_sealed_job_script_in_symlinked_layout_passes_seal_for_both_variants(self):
        """lcg_job.sh sealed (as the Job runs it: results/ is a symlink to the volume) with PDMUX_LCG_PLAN absent / g7a: the harness digest check and the runner's seal-check (with the variant) pass, the
        script then stops at the image preflight (rc 13: no /opt/sg312-venv here) or, without a GPU, at the substrate check (rc 16)."""
        with tempfile.TemporaryDirectory() as d:
            proj = self._layout(d)
            (proj / "tests").mkdir()
            shutil.copy(ENG / "tests" / "test_lcg_harness.py", proj / "tests")
            for v in ("", "g7a"):
                sd = Path(d) / ("s_" + (v or "default"))
                env = dict(os.environ, PDMUX_LCG_SEALED="1", PDMUX_JOB_NAME="t", PDMUX_LCG_SUMMARY=str(sd), PDMUX_DATA=str(Path(d) / "data"), PDMUX_LCG_PY="/nonexistent/python", PYTHONDONTWRITEBYTECODE="1")
                for k in ("PDMUX_LCG_TEST_MODE", "PDMUX_LCG_PLAN", "PDMUX_LCG_RESUME_FROM", "PDMUX_LCG_BOOTS"):
                    env.pop(k, None)
                if v:
                    env["PDMUX_LCG_PLAN"] = v
                r = subprocess.run(["bash", str(proj / "results" / "layerchunk_gate" / "lcg_job.sh")], env=env, capture_output=True, text=True, timeout=120)
                self.assertIn(r.returncode, (13, 16), r.stdout + r.stderr)
                self.assertNotIn("ABORT_HARNESS_DIGEST", r.stderr)
                self.assertNotIn("ABORT_PLACEHOLDERS", r.stderr)
                self.assertEqual((sd / "harness_check.txt").read_text(), "")
                self.assertEqual(json.loads((sd / "seal_check.json").read_text()), {"problems": []})
                self.assertTrue(any(s in r.stderr for s in ("ABORT_IMAGE", "ABORT_SUBSTRATE")), r.stderr)

    def test_resolve_mutant_fails_through_symlinked_results(self):
        text = (LG / "lcg_spec.py").read_text()
        mut = re.sub(r"HERE = Path\(os\.path\.abspath\(__file__\)\)\.parent", "HERE = Path(__file__).resolve().parent", text, count=1)
        self.assertNotEqual(mut, text)
        with tempfile.TemporaryDirectory() as d:
            r = self._seal_check(self._layout(d, mut))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("FileNotFoundError", r.stderr + r.stdout)


# ====================================================================================================================== G7a addendum (PREREG_LCGATE_G7a_addendum_rev1_2026-12-21)
G7A_JOB3 = LG / "lcg_runs" / "pdmux-layerchunk-gate-0a0800c-20261220190243" / "raw" / "boots" / "A1.r1"
RID_A = "lcg.A1.ABA:abort.end"


def ok_req(**kw):
    r = {"key": "ABA:abort", "rid": RID_A, "finish": "abort", "completion_tokens": 1,
         "meta": {"finish_reason": {"type": "abort", "message": "Aborted", "err_type": None, "status_code": None}}}
    r.update(kw)
    return r


def v2_chunks(T=4, n=None, n_cells=56, skip=()):
    """chunk_end records of the request: ords T-1 .. T+6 (ceil(ABORT_A_LEN / CHUNK) = 8 chunks), T = the 2nd chunk; the ord-T chunk ends at wall 11.0."""
    T = 4 if T is None else T
    n = n if n is not None else -(-S.ABORT_A_LEN // S.CHUNK)
    return [ce(T - 1 + k, [RID_A], n_cells=n_cells, wall=(11.0 + (k - 1) if k != 1 else 11.0)) for k in range(n) if k not in skip]


def v2_args(recs=None, reqs=None, T=4, S_wall=10.5, status=200, ab=()):
    """Synthetic G7a fixture: T=4, abort sent at S inside the ord-T chunk [10.0, 11.0], 8 chunks ords 3..10 (the last at T+6), request aborted with 1 completion token (plain client abort)."""
    recs = recs if recs is not None else [cell(4, 0, 10.0), cell(4, 1, 10.5)] + v2_chunks(T) + list(ab)
    reqs = reqs if reqs is not None else [ok_req()]
    return dict(recs=recs, reqs=reqs, target_ord=T, rid=RID_A, n_cells=56, abort_sent_wall=S_wall, abort_post_status=status)


class TestG7aPlanAndSeal(unittest.TestCase):
    def test_default_plan_bytes_unchanged(self):
        self.assertTrue(S.plan_sha(S.make_plan()).startswith("b44d6ec4"))                    # registered plan_sha of the 19-boot plan (PREREG rev1.3)
        self.assertEqual(S.plan_sha(S.make_plan()), S.PLAN_SHA_REGISTERED)
        self.assertEqual(S.plan_for(""), S.make_plan())
        self.assertEqual(json.dumps(S.plan_for(""), sort_keys=True), json.dumps(S.make_plan(), sort_keys=True))
        self.assertNotIn("plan_variant", S.make_plan())

    def test_g7a_plan_is_exactly_the_u1_and_a1_entries(self):
        base = {b["id"]: b for b in S.make_plan()["boots"]}
        g = S.make_plan_g7a()
        self.assertEqual([b["id"] for b in g["boots"]], ["U1", "A1"])
        for b in g["boots"]:
            self.assertEqual(json.dumps(b, sort_keys=True), json.dumps(base[b["id"]], sort_keys=True))
        self.assertEqual(g["plan_variant"], "g7a")
        self.assertNotEqual(S.plan_sha(g), S.plan_sha(S.make_plan()))
        self.assertEqual(S.plan_for("g7a"), g)
        with self.assertRaises(ValueError):
            S.plan_for("g7b")

    def test_seal_problems_both_variants(self):
        self.assertEqual(S.seal_problems(), [])
        self.assertEqual(S.seal_problems(""), [])
        self.assertEqual(S.seal_problems("g7a"), [])
        self.assertTrue(any("not registered" in x for x in S.seal_problems("g7b")))
        for v in ("", "g7a"):
            r = subprocess.run([sys.executable, str(LG / "lcg_runner.py"), "seal-check", "--plan-variant", v], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(json.loads(r.stdout), {"problems": []})
        r = subprocess.run([sys.executable, str(LG / "lcg_runner.py"), "seal-check", "--plan-variant", "zzz"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)

    def test_default_variant_keeps_the_19_id_check_and_g7a_checks_ids_and_entries(self):
        orig = S.make_plan_g7a
        try:
            S.make_plan_g7a = lambda: {**orig(), "boots": orig()["boots"][:1]}                  # only U1
            self.assertTrue(any("g7a plan boots" in x for x in S.seal_problems("g7a")))
            self.assertEqual(S.seal_problems(""), [])                                              # the default plan does not look at it
            def drift():
                g = orig()
                g["boots"][1]["runtime"] = "every:2"
                return g
            S.make_plan_g7a = drift
            self.assertTrue(any("differs from make_plan()" in x for x in S.seal_problems("g7a")))
        finally:
            S.make_plan_g7a = orig
        orig_ids = S.EXPECTED_BOOT_IDS
        try:
            S.EXPECTED_BOOT_IDS = orig_ids[:-1]
            self.assertTrue(any("19 registered" in x for x in S.seal_problems("")))
            self.assertTrue(any("19 registered" in x for x in S.seal_problems("g7a")))        # the base-plan check stays in both
        finally:
            S.EXPECTED_BOOT_IDS = orig_ids

    def test_plan_sha_is_pinned_in_seal_problems(self):
        orig = S.make_plan

        def mutated():
            p = orig()
            p["boots"][4]["runtime"] = "every:2"                                                   # a plan drift that keeps the 19 ids
            return p
        S.make_plan = mutated
        try:
            for v in ("", "g7a"):
                self.assertTrue(any("plan_sha" in x and "registered" in x for x in S.seal_problems(v)), v)
        finally:
            S.make_plan = orig
        self.assertEqual(S.seal_problems(), [])

    def test_addendum_prereg_needs_exactly_one_non_draft_match(self):
        old = S.LCG_SEAL_PREREG_GLOB_G7A
        d = Path(tempfile.mkdtemp())
        try:
            S.LCG_SEAL_PREREG_GLOB_G7A = str(d / "PREREG_LCGATE_G7a_addendum_rev1.1_*.html")
            for v in ("", "g7a"):
                self.assertTrue(any("0 PREREG files match" in x for x in S.seal_problems(v)))
            (d / "PREREG_LCGATE_G7a_addendum_rev1.1_DRAFT.html").write_text("x")
            self.assertTrue(any("DRAFT" in x for x in S.seal_problems("g7a")))
            (d / "PREREG_LCGATE_G7a_addendum_rev1.1_b.html").write_text("x")
            self.assertTrue(any("2 PREREG files match" in x for x in S.seal_problems("")))
        finally:
            S.LCG_SEAL_PREREG_GLOB_G7A = old
            shutil.rmtree(d)
        self.assertEqual(len(list(LG.glob("PREREG_LCGATE_G7a_addendum_rev1.1_*.html"))), 1)
        old = next(LG.glob("PREREG_LCGATE_G7a_addendum_rev1_*.html"))                              # rev1 stays as history with a SUPERSEDED banner and is not matched by the seal glob
        self.assertIn("SUPERSEDED", old.read_text())
        self.assertFalse(list(LG.glob(Path(S.LCG_SEAL_PREREG_GLOB_G7A).name))[0].samefile(old))

    def test_seal_file_covers_changed_harness_and_both_prereg(self):
        lines = (LG / "LCG_HARNESS_SHA256").read_text().splitlines()
        names = [ln.split("  ", 1)[1] for ln in lines]
        for rel in S.LCG_SEAL_FILES:
            self.assertIn(rel, names)
        self.assertEqual(sum(1 for n in names if "PREREG_LCGATE_rev1.3_" in n), 1)
        self.assertEqual(sum(1 for n in names if "PREREG_LCGATE_G7a_addendum_rev1.1_" in n), 1)
        self.assertEqual(sum(1 for n in names if "PREREG_LCGATE_G7a_addendum_rev1_" in n), 0)
        self.assertNotIn("results/layerchunk_gate/lcg_analyze_g7a.py", names)                  # frozen separately, like lcg_analyze.py
        self.assertNotIn("results/layerchunk_gate/lcg_analyze.py", names)
        r = subprocess.run(["sha256sum", "--quiet", "-c", "results/layerchunk_gate/LCG_HARNESS_SHA256"], cwd=ENG, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestG7aRealization(unittest.TestCase):
    def test_corrected_branch_on_the_synthetic_fixture(self):
        r = R.real_abort_a_v2(**v2_args())
        self.assertTrue(r["realized"], r)
        self.assertEqual((r["branch"], r["why"]), ("corrected", []))

    def test_existing_branch_when_abort_inflight_present_and_ok(self):
        ab = {"ev": S.ABORT_EV, "rid": RID_A, "ord": 4, "next_cell": 3}
        r = R.real_abort_a_v2(**v2_args(ab=[ab]))
        self.assertEqual((r["realized"], r["branch"]), (True, "existing"))
        r = R.real_abort_a_v2(**v2_args(ab=[ab], reqs=[{"key": "ABA:abort", "finish": "length", "completion_tokens": 64}], S_wall=99.0))   # [기존] needs none of (1)-(4)
        self.assertEqual((r["realized"], r["branch"]), (True, "existing"))
        self.assertEqual(R.real_abort_a([ab], 4, RID_A, 56)["realized"], True)               # real_abort_a keeps its sealed behaviour

    def test_condition_5_abort_inflight_present_but_wrong_means_not_realized(self):
        """(5): with an abort_inflight record only [기존] applies; a wrong ord does not fall back to [정정]."""
        r = R.real_abort_a_v2(**v2_args(ab=[{"ev": S.ABORT_EV, "rid": RID_A, "ord": 5, "next_cell": 3}]))
        self.assertFalse(r["realized"])
        self.assertTrue(any(x.startswith("[정정] (5)") for x in r["why"]) and any(x.startswith("[기존]") for x in r["why"]))

    def test_mutants_each_break_one_condition(self):
        base = [cell(4, 0, 10.0)]
        cases = {
            "(1) not sent": dict(S_wall=None),
            "(1) status 500": dict(status=500),
            "(1) status missing": dict(status=None),
            "(2) S before the chunk": dict(S_wall=9.9),
            "(2) S after the chunk": dict(S_wall=11.1),
            "(2) chunk_end of T not the request alone": dict(recs=base + [ce(3, [RID_A], n_cells=56, wall=9.0), ce(4, [RID_A, "other"], n_cells=56, wall=11.0)] + v2_chunks()[2:]),
            "(2) no first cell record": dict(recs=[cell(4, 1, 10.5)] + v2_chunks()),
            "(2) no chunk_end of T": dict(recs=base + v2_chunks(skip=(1,))),
            "(3) 7 chunks (the last one missing)": dict(recs=base + v2_chunks(n=7)),
            "(3) 9 chunks": dict(recs=base + v2_chunks(n=9)),
            "(3) first chunk missing": dict(recs=base + v2_chunks(skip=(0,))),
            "(3) a middle chunk missing": dict(recs=base + v2_chunks(skip=(4,))),
            "(3) last ord not T+6": dict(recs=base + v2_chunks(skip=(7,)) + [ce(12, [RID_A], n_cells=56, wall=20.0)]),
            "(3) a chunk shared with another request": dict(recs=base + v2_chunks(skip=(5,)) + [ce(8, [RID_A, "other"], n_cells=56, wall=15.0)]),
            "(3) n_cells differs": dict(recs=base + v2_chunks()[:5] + [ce(8, [RID_A], n_cells=55, wall=15.0)] + v2_chunks()[6:]),
            "(4) finish length": dict(reqs=[ok_req(finish="length")]),
            "(4) completion 2": dict(reqs=[ok_req(completion_tokens=2)]),
            "(4) completion 0": dict(reqs=[ok_req(completion_tokens=0)]),
            "(4) record missing": dict(reqs=[]),
            "(4) other rid only (no key fallback)": dict(reqs=[ok_req(rid="lcg.A1.other.end")]),
            "(4) internal-error abort: message": dict(reqs=[ok_req(meta={"finish_reason": {"type": "abort", "message": "Internal error", "err_type": None, "status_code": None}})]),
            "(4) internal-error abort: err_type": dict(reqs=[ok_req(meta={"finish_reason": {"type": "abort", "message": "Aborted", "err_type": "RuntimeError", "status_code": None}})]),
            "(4) internal-error abort: status_code": dict(reqs=[ok_req(meta={"finish_reason": {"type": "abort", "message": "Aborted", "err_type": None, "status_code": 500}})]),
            "(4) no finish_reason in meta": dict(reqs=[ok_req(meta={})]),
            "(0) no target": dict(T=None),
        }
        for name, kw in cases.items():
            r = R.real_abort_a_v2(**v2_args(**kw))
            self.assertFalse(r["realized"], name)
            self.assertIsNone(r["branch"], name)
            self.assertTrue(any(x.startswith("[정정] (" + name[1]) for x in r["why"]), (name, r["why"]))     # the broken condition is the one named

    def test_chunk_count_is_derived_not_typed(self):
        self.assertEqual(-(-S.ABORT_A_LEN // S.CHUNK), 8)
        orig = S.CHUNK
        try:
            S.CHUNK = 4096                                                                          # a different registered chunk size changes the expected count to 16
            self.assertFalse(R.real_abort_a_v2(**v2_args(recs=[cell(4, 0, 10.0)] + v2_chunks(n=8)))["realized"])
            self.assertTrue(R.real_abort_a_v2(**v2_args(recs=[cell(4, 0, 10.0)] + v2_chunks(n=16)))["realized"])
        finally:
            S.CHUNK = orig

    def test_boundaries_are_inclusive(self):
        self.assertTrue(R.real_abort_a_v2(**v2_args(S_wall=10.0))["realized"])
        self.assertTrue(R.real_abort_a_v2(**v2_args(S_wall=11.0))["realized"])

    @unittest.skipUnless((G7A_JOB3 / "layerchunk.jsonl").exists(), "Job 3 raw data not present")
    def test_real_job3_a1_records_are_realized_by_the_corrected_branch(self):
        recs = [json.loads(x) for x in (G7A_JOB3 / "layerchunk.jsonl").read_text().splitlines() if x.strip()]
        reqs = [json.loads(x) for x in (G7A_JOB3 / "requests.jsonl").read_text().splitlines() if x.strip()]
        res = json.loads((G7A_JOB3 / "result.json").read_text())
        sr = res["scene_results"]["ABORT_A"]
        self.assertEqual((sr["target_ord"], round(sr["abort_sent_wall"], 3)), (64, 1797794571.565))
        ev = json.loads((G7A_JOB3 / "scene_events.json").read_text())
        status = next(e["status"] for e in ev if e.get("post") == "/abort_request")
        kw = dict(recs=recs, reqs=reqs, target_ord=64, rid=RID_A, n_cells=56, abort_sent_wall=sr["abort_sent_wall"], abort_post_status=status)
        r = R.real_abort_a_v2(**kw)
        self.assertEqual((r["realized"], r["branch"], r["why"]), (True, "corrected", []))
        self.assertFalse(R.real_abort_a(recs, 64, RID_A, 56)["realized"])                  # the sealed rule did not realize it (the Job 3 NOT_REALIZED)
        later = sorted(x["ord"] for x in recs if x.get("ev") == "chunk_end" and x["ord"] > 64 and x["rids"] == [RID_A])
        self.assertEqual(later, [65, 66, 67, 68, 69, 70])
        rq = next(q for q in reqs if q["key"] == "ABA:abort")
        self.assertEqual((rq["finish"], rq["completion_tokens"]), ("abort", 1))
        for name, bad in {"status": dict(abort_post_status=0), "S early": dict(abort_sent_wall=1797794571.5),
                          "internal abort": dict(reqs=[dict(q, meta={**q["meta"], "finish_reason": {**q["meta"]["finish_reason"], "message": "boom"}}) if q["key"] == "ABA:abort" else q for q in reqs])}.items():
            self.assertFalse(R.real_abort_a_v2(**{**kw, **bad})["realized"], name)
        self.assertFalse(R.real_abort_a_v2(**{**kw, "recs": [x for x in recs if not (x.get("ev") == "chunk_end" and x["ord"] > 69)]})["realized"])      # the last chunk missing
        self.assertEqual([x["ord"] for x in recs if x.get("ev") == "chunk_end" and x["rids"] == [RID_A]], list(range(63, 71)))     # T-1 .. T+6


class TestG7aFakeJob(FakeJobBase):
    """The sealed runner end to end on the fake server: plan variant recorded, v2 ledger only in g7a, [기존] path of the fake hook, [정정] path when the stock path swallows the abort."""

    def run_variant(self, variant, world=None):
        world = world or FakeWorld()
        out = self.tmp / "raw"
        rc = R.run_job(world.ctx(self.tmp), out, plan=S.plan_for(variant), plan_variant=variant)
        self.world, self.out = world, out
        return rc, json.loads((out / "RUN_DONE.json").read_text())

    def test_g7a_plan_runs_two_boots_and_records_the_variant(self):
        rc, done = self.run_variant("g7a")
        self.assertEqual(rc, 0, done)
        self.assertEqual([b["id"] for b in done["boots"]], ["U1", "A1"])
        self.assertEqual(done["plan_variant"], "g7a")
        plan = json.loads((self.out / "PLAN.json").read_text())
        self.assertEqual((plan["plan_variant"], plan["plan_sha"]), ("g7a", S.plan_sha(S.make_plan_g7a())))
        self.assertEqual(json.loads((self.out / "seal_problems_at_start.json").read_text()), {"problems": []})
        part = done["boots"][1]["realization"]["parts"]["ABORT_A"]
        self.assertEqual((part["realized"], part["branch"]), (True, "existing"))               # the fake's hook records abort_inflight
        self.assertIn("abort_post_status", done["boots"][1]["scene_results"]["ABORT_A"])
        self.assertEqual(done["boots"][1]["scene_results"]["ABORT_A"]["abort_post_status"], 200)

    def test_default_plan_ledger_keeps_the_old_rule_and_is_marked_default(self):
        rc, done = self.run_plan(["A1"])
        self.assertEqual(done["plan_variant"], "default")
        self.assertEqual(json.loads((self.out / "PLAN.json").read_text())["plan_variant"], "default")
        part = done["boots"][0]["realization"]["parts"]["ABORT_A"]
        self.assertNotIn("branch", part)                                                            # real_abort_a's own dict

    def test_stock_path_swallowing_the_abort_without_later_chunks_is_not_realized(self):
        """The fake's request ends at the chunk edge when to_finish is set (the real stock path keeps running chunks: see the real Job 3 records test).  So with the hook record gone, [정정] (3) and (4)
        fail and the boot is NOT realized in g7a: the corrected condition is not trivially satisfied."""
        orig = FakeEngine.on_abort

        def stock_first(self, rid):                                                                 # stock Scheduler.abort_request sets to_finish through cur_batch.reqs first: no hook record
            a = self.active
            if a and a["req"].rid.startswith(rid):
                a["req"].to_finish = True
            return orig(self, rid)
        FakeEngine.on_abort = stock_first
        try:
            rc, done = self.run_variant("g7a")
        finally:
            FakeEngine.on_abort = orig
        part = done["boots"][1]["realization"]["parts"]["ABORT_A"]
        self.assertEqual((part["abort_inflight"], part["realized"], part["branch"]), ([], False, None))
        self.assertTrue(any(x.startswith("[정정] (3)") for x in part["why"]), part)
        self.assertFalse(done["boots"][1]["realization"]["realized"])
        self.assertEqual(done["not_realized"], ["A1"])

    def test_g7a_scene_results_are_json_and_legacy_fields_kept(self):
        rc, done = self.run_variant("g7a")
        sr = done["boots"][1]["scene_results"]["ABORT_A"]
        for k in ("target_ord", "base", "abort_sent_wall", "abort_sent", "rid"):
            self.assertIn(k, sr)


if __name__ == "__main__":
    unittest.main()
