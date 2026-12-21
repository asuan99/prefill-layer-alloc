#!/usr/bin/env python3
"""Runner (collection side) of the layerchunk correctness GPU gate Job, PREREG_LCGATE rev1.2.  lcg_job.sh gates it.  CPU-testable: every I/O object is injectable (tests use a loopback fake server).

  lcg_runner.py plan [--json]
  lcg_runner.py seal-check                          rc 0 only when lcg_spec.seal_problems() is empty
  lcg_runner.py preflight --snapshot DIR            model config (pattern, layers, vocab) / tokenizer special ids / prompt registry        (rc 13 on problems)
  lcg_runner.py check-sidecar {A|U} FILE            tree A: the install sidecar equals lcg_spec.SIDECAR_A; tree U: FILE must not exist   (rc 2 on problems)
  lcg_runner.py tree-check --py PY --tree-u DIR --tree-a DIR     `import sglang` resolves under each tree dir; layerchunk.py installed (A, == the commit's) / absent (U)  (rc 20)
  lcg_runner.py run --out RAW --py PY --cache-root DIR --tree-u DIR --tree-a DIR --snapshot DIR [--resume-from RAW] [--boots ID,..]

One Job = the 19 boots of lcg_spec.make_plan (sec 3-7; rev1.2: no AR boot) + boot-level candidate retries (sec 3-2 laddered (n_A, D); R7 for VR), each boot a FRESH server of its tree.
Per boot: spawn -> ready (`fired up` line + /health 200; SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0 so /health is no generation) -> server_args dump / pinned-args check -> scenes -> idle -> stop.
No client warm-up request: the server's own warm-up is ordinal 0 (R1).  Registered scenes only; every output (token ids + output-token logprobs) of every request is stored in requests.jsonl.
This file does REALIZATION BOOKKEEPING (is the registered window / ordinal / abort point reached?  needed to choose the next candidate) and NOTHING else: no output comparison, no verdict (lcg_analyze.py, after the seal).
rc: 0 ok, 2 setup, 13 preflight, 16 config / registered-value / cross-boot mismatch (Job stops), 17 a boot failed / invalid / died, 18 raw verification (lcg_job.sh), 19 runner abort (scene error without a dead server),
    20 engine digest / tree, 143 terminated from outside.  A boot with death_is_evidence (VR, VS: V1 / V2 may be DETECTED by a server error) that dies does not make the Job rc 17.
Nothing here prints the environment (the env dump keeps only registered name prefixes).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import lcg_spec as S  # noqa: E402

EXIT_OK, EXIT_SETUP, EXIT_PREFLIGHT, EXIT_CONFIG, EXIT_BOOT, EXIT_ABORT, EXIT_ENGINE, EXIT_TERMINATED = 0, 2, 13, 16, 17, 19, 20, 143
BOOT_SUMS = "BOOT_SHA256SUMS"
_ON_RX = re.compile(S.ON_LINE_RX)
_SECRET = re.compile(S.SECRET_RX, re.I)


class Terminated(BaseException):
    """SIGTERM from outside: not an Exception, so no `except Exception` swallows it; run_boot's `finally` stops the server and copies what exists."""


class ConfigAbort(Exception):
    """A registered value / cross-boot invariant is violated: the Job stops (rc 16)."""


class ServerDead(Exception):
    pass


def install_term_handler():
    def _h(signum, frame):
        raise Terminated(f"signal {signum}")
    signal.signal(signal.SIGTERM, _h)


def dump(obj, path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(p)


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sums(d: Path, name: str, exclude=("DONE",)) -> str:
    rows = [f"{sha_file(p)}  {p.relative_to(d)}" for p in sorted(d.rglob("*")) if p.is_file() and p.name != name and p.name not in exclude and not p.name.startswith(".")]
    tmp = d / f".{name}.tmp"
    tmp.write_text("\n".join(rows) + ("\n" if rows else ""))
    tmp.replace(d / name)
    return sha_file(d / name)


def verify_sums(d: Path, name: str) -> list:
    p = d / name
    if not p.exists():
        return [f"{name} missing"]
    bad, listed = [], set()
    for ln in p.read_text().splitlines():
        if not ln.strip():
            continue
        h, _, rel = ln.partition("  ")
        listed.add(rel)
        f = d / rel
        if not f.is_file():
            bad.append(f"{rel} missing")
        elif sha_file(f) != h:
            bad.append(f"{rel} sha mismatch")
    for q in d.rglob("*"):
        if q.is_file() and q.name not in (name, "DONE") and str(q.relative_to(d)) not in listed and not q.name.startswith("."):
            bad.append(f"{q.relative_to(d)} not listed")
    return bad


# ------------------------------------------------------------------ process + http (injectable) ------------------------------------------------------
class ProcessServer:
    def __init__(self, name, cmd, env, log_path):
        self.name, self.cmd, self.log_path = name, list(cmd), Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(self.cmd, env=env, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        self.pid = self.proc.pid

    def alive(self) -> bool:
        return self.proc.poll() is None

    def returncode(self):
        return self.proc.poll()

    def stop(self, grace=S.STOP_GRACE_S):
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=grace)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                    self.proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
        self._log.close()


class HttpClient:
    def __init__(self, host=S.HOST):
        self.host = host

    def get_json(self, port, path, timeout=60.0):
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("GET", path)
            r = c.getresponse()
            raw = r.read()
            try:
                return r.status, json.loads(raw)
            except ValueError:
                return r.status, raw.decode("utf-8", "replace")[:500]
        except Exception as e:  # noqa: BLE001
            return None, f"{type(e).__name__}: {str(e)[:200]}"
        finally:
            c.close()

    def post_json(self, port, path, body, timeout=60.0):
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read().decode("utf-8", "replace")[:1000]
        except Exception as e:  # noqa: BLE001
            return None, f"{type(e).__name__}: {str(e)[:200]}"
        finally:
            c.close()

    def generate(self, port, body, timeout, on_first=None, wall=time.time) -> dict:
        """POST /generate.  stream=true: SSE, the LAST data event carries the cumulative result; stream=false: one JSON.  Returns a raw dict (no interpretation)."""
        out = {"http_status": None, "error": None, "t_send": wall(), "t_first": None, "t_end": None, "n_events": 0, "last": None, "text": None, "stream_events": []}
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("POST", "/generate", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            out["http_status"] = r.status
            if r.status != 200:
                out["text"] = r.read().decode("utf-8", "replace")[:1000]
                out["error"] = f"HTTP {r.status}"
            elif body.get("stream"):
                last = None
                for line in r:
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        break
                    out["n_events"] += 1
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    last = obj
                    out["stream_events"].append([wall(), _n_out(obj)])           # rev1.3 R-1: (wall, cumulative completion_tokens) per stream event = V1 death-path evidence (3)
                    if "error" in obj and out["error"] is None:
                        out["error"] = f"stream error: {str(obj['error'])[:200]}"
                    if out["t_first"] is None and _n_out(obj) >= 1:
                        out["t_first"] = wall()
                        if on_first is not None:
                            on_first()
                out["last"] = last
                if last is None:
                    out["error"] = out["error"] or "empty stream"
            else:
                raw = r.read()
                try:
                    out["last"] = json.loads(raw)
                except ValueError:
                    out["error"] = "non-JSON body"
                    out["text"] = raw.decode("utf-8", "replace")[:1000]
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        finally:
            c.close()
            out["t_end"] = wall()
        return out


def _n_out(obj) -> int:
    mi = obj.get("meta_info") or {}
    n = mi.get("completion_tokens")
    if isinstance(n, int):
        return n
    ids = obj.get("output_ids")
    return len(ids) if isinstance(ids, list) else 0


class Ctx:
    """Everything the runner touches outside itself; tests replace members."""

    def __init__(self, py, cache_root, trees, snapshot, base_env=None, client=None, spawn=None, run_cmd=None, sleep=time.sleep, now=time.monotonic, wall=time.time,
                 port=S.PORT, idle_settle=S.IDLE_SETTLE_S, boot_timeout=S.BOOT_TIMEOUT_S, request_timeout=S.REQUEST_TIMEOUT_S, poll_s=S.POLL_S, ready_poll=2.0, idle_poll=0.2):
        self.py, self.cache_root, self.trees, self.snapshot = py, cache_root, dict(trees), snapshot
        self.base_env = dict(os.environ if base_env is None else base_env)
        self.client = client or HttpClient()
        self.spawn = spawn or (lambda name, argv, env, log_path: ProcessServer(name, [py] + argv, env, log_path))
        self.run_cmd = run_cmd or self._run_cmd
        self.sleep, self.now, self.wall, self.port = sleep, now, wall, port
        self.idle_settle, self.boot_timeout, self.request_timeout, self.poll_s, self.ready_poll, self.idle_poll = idle_settle, boot_timeout, request_timeout, poll_s, ready_poll, idle_poll

    @staticmethod
    def _run_cmd(argv, timeout=60, env=None):
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
            return r.returncode, r.stdout
        except Exception as e:  # noqa: BLE001
            return 127, repr(e)


# ------------------------------------------------------------------ server env / argv ---------------------------------------------------------------
def server_env(ctx, boot: dict, cache: str, log_path) -> dict:
    """Job env minus secrets, minus EVERY PDMUX_* (so no PDMUX_PREEMPT_*, no PDMUX_LAYERCHUNK_*, no build flag), minus the names the engine refuses; per-boot caches; the registered server env;
    the boot's own PDMUX_LAYERCHUNK_* (lcg_spec.boot_server_env); PYTHONPATH = this boot's tree first (the OTHER tree's dir is dropped)."""
    base = ctx.base_env
    env = {k: v for k, v in base.items() if not _SECRET.search(k) and not k.startswith(S.ENV_SCRUB_PREFIX) and k not in S.ENV_SCRUB_NAMES and k != "PYTHONPATH"}
    env.update({"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "LANG": "C.UTF-8",
                "TRITON_CACHE_DIR": f"{cache}/triton", "XDG_CACHE_HOME": f"{cache}/xdg", "FLASHINFER_WORKSPACE_BASE": f"{cache}/fi", "HF_MODULES_CACHE": f"{cache}/hfm"})
    env.update(S.boot_server_env(boot, log_path))
    mine = ctx.trees[boot["tree"]]
    others = {os.path.realpath(v) for v in ctx.trees.values()}
    rest = [p for p in base.get("PYTHONPATH", "").split(os.pathsep) if p and os.path.realpath(p) not in others]
    env["PYTHONPATH"] = os.pathsep.join([str(mine)] + rest)
    return env


def env_record(env: dict, pid=None) -> dict:
    """Registered-prefix subset only (never the whole env).  With a pid the SERVER PROCESS's own /proc/<pid>/environ is read (what it really got); else the dict we passed."""
    src, how = env, "passed"
    if pid:
        try:
            raw = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            src = dict(x.decode("utf-8", "replace").split("=", 1) for x in raw if b"=" in x)
            how = "proc_environ"
        except OSError:
            pass
    rec = {k: v for k, v in src.items() if k.startswith(S.ENV_RECORD_PREFIXES) and not _SECRET.search(k)}
    rec["__source"] = how
    return rec


# ------------------------------------------------------------------ JSONL follower -------------------------------------------------------------------
class Follower:
    """Tails the engine's JSONL (appended by another process).  `recs` = every parsed record in file order; complete lines only."""

    def __init__(self, path, ctx):
        self.path, self.ctx, self.off, self.recs, self.partial = Path(path), ctx, 0, [], b""

    def poll(self) -> int:
        n0 = len(self.recs)
        try:
            with open(self.path, "rb") as fh:
                fh.seek(self.off)
                data = fh.read()
        except OSError:
            return 0
        self.off += len(data)
        data = self.partial + data
        *lines, self.partial = data.split(b"\n")
        for ln in lines:
            ln = ln.strip()
            if ln:
                try:
                    self.recs.append(json.loads(ln))
                except ValueError:
                    self.recs.append({"ev": "__unparsed__", "raw": ln[:200].decode("utf-8", "replace")})
        return len(self.recs) - n0

    def mark(self) -> int:
        self.poll()
        return len(self.recs)

    def wait(self, pred, timeout, start=0, stop_if=None):
        """(index, rec) of the first record at index >= start with pred(rec); None on timeout or when stop_if() turns true (checked after a final poll)."""
        t0 = self.ctx.now()
        i = start
        while True:
            self.poll()
            while i < len(self.recs):
                if pred(self.recs[i]):
                    return i, self.recs[i]
                i += 1
            if stop_if is not None and stop_if():
                self.poll()
                while i < len(self.recs):
                    if pred(self.recs[i]):
                        return i, self.recs[i]
                    i += 1
                return None
            if self.ctx.now() - t0 > timeout:
                return None
            self.ctx.sleep(self.ctx.poll_s)

    def count(self, ev) -> int:
        self.poll()
        return sum(1 for r in self.recs if r.get("ev") == ev)


# ------------------------------------------------------------------ per-boot scene context ----------------------------------------------------------
class Job:
    def __init__(self):
        self.thread, self.rec, self.first = None, None, threading.Event()

    def join(self, timeout=None):
        self.thread.join(timeout)
        return not self.thread.is_alive()


class SceneCtx:
    def __init__(self, ctx, boot: dict, bdir: Path, srv, follower, info: dict):
        self.ctx, self.boot, self.bdir, self.srv, self.fol, self.info = ctx, boot, bdir, srv, follower, info
        self.port = ctx.port
        self._lock = threading.Lock()
        self.req_path = bdir / "requests.jsonl"
        self.idle_timeouts = 0
        self.events = []                                   # scene-level notes (posts, timings), part of scenes.json

    def alive(self):
        if not self.srv.alive():
            raise ServerDead(f"server process is gone (rc={self.srv.returncode()})")

    def rid(self, key: str) -> str:
        return f"lcg.{self.boot['id']}.{key}.end"

    def note(self, **kw):
        kw["wall"] = self.ctx.wall()
        with self._lock:
            self.events.append(kw)

    def body(self, tag, max_new, rid, extra=None, stream=True):
        ids = S.ids_for(tag)
        b = {"input_ids": ids, "rid": rid, "stream": stream, "return_logprob": True, "logprob_start_len": -1, "top_logprobs_num": 0,
             "sampling_params": {"temperature": 0, "max_new_tokens": max_new, "ignore_eos": True}}
        if extra:
            b.update(extra)
        return b

    def _record(self, key, tag, scene, max_new, rid, raw, ids_len=None, ids_sha=None, extra=None) -> dict:
        last = raw["last"] if isinstance(raw["last"], dict) else {}
        mi = last.get("meta_info") or {}
        olp = mi.get("output_token_logprobs")
        out_ids = [x[1] for x in olp] if isinstance(olp, list) else (list(last["output_ids"]) if isinstance(last.get("output_ids"), list) else None)
        lp = [x[0] for x in olp] if isinstance(olp, list) else None
        fr = mi.get("finish_reason")
        rec = {"boot": self.boot["id"], "scene": scene, "key": key, "tag": tag, "rid": rid, "prompt_len": ids_len, "prompt_sha": ids_sha, "max_new": max_new,
               "http_status": raw["http_status"], "error": raw["error"], "text": raw["text"], "finish": (fr or {}).get("type") if isinstance(fr, dict) else fr,
               "cached_tokens": mi.get("cached_tokens"), "prompt_tokens": mi.get("prompt_tokens"), "completion_tokens": mi.get("completion_tokens"),
               "out_ids": out_ids, "lp": lp, "n_events": raw["n_events"], "stream_events": raw.get("stream_events"), "t_send_wall": raw["t_send"], "t_first_wall": raw["t_first"], "t_end_wall": raw["t_end"],
               "meta": {k: v for k, v in mi.items() if k not in ("output_token_logprobs", "input_token_logprobs", "output_top_logprobs", "input_top_logprobs")}}
        if extra:
            rec.update(extra)
        with self._lock:
            with open(self.req_path, "a") as fh:
                fh.write(json.dumps(rec, sort_keys=True, default=str) + "\n")
        return rec

    def send(self, key, tag, max_new, scene, on_first=None, extra_body=None, stream=True, record_extra=None) -> dict:
        rid = self.rid(key)
        b = self.body(tag, max_new, rid, extra_body, stream)
        raw = self.ctx.client.generate(self.port, b, self.ctx.request_timeout, on_first=on_first, wall=self.ctx.wall)
        return self._record(key, tag, scene, max_new, rid, raw, len(b["input_ids"]), S.prompt_sha(b["input_ids"]), record_extra)

    def go(self, key, tag, max_new, scene, record_extra=None) -> Job:
        j = Job()

        def run():
            j.rec = self.send(key, tag, max_new, scene, on_first=j.first.set, record_extra=record_extra)
            j.first.set()                                  # a request that failed before its first token must not hang the scene
        j.thread = threading.Thread(target=run, daemon=True)
        j.thread.start()
        return j

    def post(self, path, body, timeout=120.0):
        st, text = self.ctx.client.post_json(self.port, path, body, timeout)
        self.note(post=path, status=st, text=str(text)[:300])
        return st, text

    def idle(self) -> bool:
        t0 = self.ctx.now()
        while True:
            self.alive()
            st, obj = self.ctx.client.get_json(self.port, "/get_load")
            if st == 200 and isinstance(obj, list) and sum(int(x.get("num_reqs", 0)) + int(x.get("num_waiting_reqs", 0)) for x in obj) == 0:
                self.ctx.sleep(self.ctx.idle_settle)
                st2, obj2 = self.ctx.client.get_json(self.port, "/get_load")
                if st2 == 200 and isinstance(obj2, list) and sum(int(x.get("num_reqs", 0)) + int(x.get("num_waiting_reqs", 0)) for x in obj2) == 0:
                    return True
            if self.ctx.now() - t0 > S.IDLE_TIMEOUT_S:
                self.idle_timeouts += 1
                self.note(idle_timeout=True)
                return False
            self.ctx.sleep(self.ctx.idle_poll)

    def n_chunk_end(self) -> int:
        return self.fol.count("chunk_end") if self.boot["runtime"] is not None else 0

    def first_cell_after(self, mark, timeout, stop_if=None):
        return self.fol.wait(lambda r: r.get("ev") == "cell", timeout, start=mark, stop_if=stop_if)


# ------------------------------------------------------------------ scenes --------------------------------------------------------------------------
def scene_g6(sc: SceneCtx) -> dict:
    sc.send("G6:cold", "G6P", S.I_B_OUT, "G6")
    sc.idle()
    sc.send("G6:second", "G6P", S.I_B_OUT, "G6")
    sc.idle()
    return {}


def scene_s(sc: SceneCtx) -> dict:
    for L in S.S_LENGTHS:
        for j in range(S.S_REPS):
            sc.send(f"S:{L}:{j}", f"S{L}_{j}", S.I_B_OUT, "S")
            sc.idle()
    for L in S.S_EXTRA:
        sc.send(f"S:{L}:0", f"S{L}", S.I_B_OUT, "S")
        sc.idle()
    return {}


def scene_m(sc: SceneCtx) -> dict:
    """3 repetitions, new prompts each time; ONE HTTP /generate batch (input_ids list-of-lists, rids given) of 3 x 512 + 1 x 20480, non-stream (a streamed batch interleaves its members' events)."""
    out = []
    for rep in range(S.M_REPS):
        tags = [f"M{rep}_{i}" for i in range(S.M_SHORT_N)] + [f"M{rep}_L"]
        rids = [sc.rid(f"M:{rep}:{i}") for i in range(len(tags))]
        ids = [S.ids_for(t) for t in tags]
        body = {"input_ids": ids, "rid": rids, "stream": False, "return_logprob": True, "logprob_start_len": -1, "top_logprobs_num": 0,
                "sampling_params": {"temperature": 0, "max_new_tokens": S.I_B_OUT, "ignore_eos": True}}
        raw = sc.ctx.client.generate(sc.port, body, sc.ctx.request_timeout, wall=sc.ctx.wall)
        results = raw["last"] if isinstance(raw["last"], list) else []
        by_rid = {}
        for pos, r in enumerate(results):
            mi = (r.get("meta_info") or {}) if isinstance(r, dict) else {}
            by_rid[mi.get("id") or (rids[pos] if pos < len(rids) else None)] = r
        for i, (tag, rid) in enumerate(zip(tags, rids)):
            r = by_rid.get(rid)
            one = dict(raw)
            one["last"] = r if isinstance(r, dict) else None
            if r is None and raw["error"] is None:
                one["error"] = "no result for rid in batch response"
            rec = sc._record(f"M:{rep}:{i}", tag, "M", S.I_B_OUT, rid, one, len(ids[i]), S.prompt_sha(ids[i]), {"batch_rep": rep, "batch_pos": i, "batch_http_status": raw["http_status"]})
            out.append(rec["rid"])
        sc.idle()
    return {"rids": out}


def scene_ref(sc: SceneCtx) -> dict:
    for key, tag, mx in S.u_reference_requests():
        sc.send(f"REF:{key}", tag, mx, "REF")
        sc.idle()
    return {}


def scene_i(sc: SceneCtx) -> dict:
    """warmup (server) -> A (512 tokens, n_A out) -> on A's FIRST token B (32768, 64 out).  Nothing else is sent to the server (R1: every split batch is counted)."""
    p = sc.boot["params"]
    sc.idle()
    ja = sc.go("I:A", f"IA{p['nA']}", p["nA"], "I", {"nA": p["nA"]})
    ja.first.wait(sc.ctx.request_timeout)
    jb = sc.go("I:B", "IB", S.I_B_OUT, "I")
    jb.join(sc.ctx.request_timeout)
    ja.join(sc.ctx.request_timeout)
    sc.idle()
    return {"A_rid": sc.rid("I:A"), "B_rid": sc.rid("I:B")}


def scene_abort_a(sc: SceneCtx) -> dict:
    """65536-token request; right after the FIRST cell record of its second chunk POST /abort_request.  Then idle, the same prompt again (cached_tokens recorded), idle, one 8192 request."""
    sc.idle()
    base = sc.n_chunk_end()                                # idle: all earlier chunks ended -> this request's chunk c has ordinal base + c
    target = base + 1
    mark = sc.fol.mark()
    j = sc.go("ABA:abort", "ABA", S.I_B_OUT, "ABORT_A")
    hit = sc.fol.wait(lambda r: r.get("ev") == "cell" and r.get("ord") == target and r.get("i") == S.ABORT_A_CELL_AT, sc.ctx.request_timeout, start=mark, stop_if=lambda: not j.thread.is_alive())
    sent, post_status = None, None
    if hit is not None:
        sent = sc.ctx.wall()
        post_status, text = sc.post("/abort_request", {"rid": sc.rid("ABA:abort")})
    j.join(sc.ctx.request_timeout)
    sc.idle()
    sc.send("ABA:resend", "ABA", S.I_B_OUT, "ABORT_A")
    sc.idle()
    sc.send("PA:after", "PA", S.I_B_OUT, "ABORT_A")
    sc.idle()
    return {"target_ord": target, "base": base, "abort_sent_wall": sent, "abort_sent": hit is not None, "abort_post_status": post_status, "rid": sc.rid("ABA:abort")}


def scene_abort_b(sc: SceneCtx) -> dict:
    """Same request order as scene I; after the record of B's stop cell (the cell that carries `stop`) POST /abort_request for B.  Then idle and one 8192 request."""
    p = sc.boot["params"]
    force_ord = S.FORCE_ORD0 + p["k"]
    sc.idle()
    mark = sc.fol.mark()
    ja = sc.go("I:A", f"IA{p['nA']}", p["nA"], "ABORT_B", {"nA": p["nA"]})
    ja.first.wait(sc.ctx.request_timeout)
    jb = sc.go("I:B", "IB", S.I_B_OUT, "ABORT_B")
    hit = sc.fol.wait(lambda r: r.get("ev") == "cell" and r.get("ord") == force_ord and "stop" in r, sc.ctx.request_timeout, start=mark, stop_if=lambda: not jb.thread.is_alive())
    sent = None
    if hit is not None:
        sent = sc.ctx.wall()
        sc.post("/abort_request", {"rid": sc.rid("I:B")})
    jb.join(sc.ctx.request_timeout)
    ja.join(sc.ctx.request_timeout)
    sc.idle()
    sc.send("PB:after", "PB", S.I_B_OUT, "ABORT_B")
    sc.idle()
    return {"force_ord": force_ord, "abort_sent_wall": sent, "abort_sent": hit is not None, "B_rid": sc.rid("I:B"), "A_rid": sc.rid("I:A")}


def g9_unsupported_body(kind: str, rid: str) -> dict:
    sp = {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}
    if kind == "input_embeds":
        return {"input_embeds": [[0.0] * 8], "rid": rid, "sampling_params": sp, "stream": False}
    b = {"input_ids": S.ids_for(f"G9U_{kind}"), "rid": rid, "sampling_params": sp, "stream": False}
    if kind == "logprob":
        b.update({"return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": 0})
    elif kind == "max_new_tokens0":
        b["sampling_params"] = {"temperature": 0, "max_new_tokens": 0}
    elif kind == "regex":
        b["sampling_params"] = dict(sp, regex="[a-z]+")
    elif kind == "return_hidden_states":
        b["return_hidden_states"] = True
    else:
        raise ValueError(kind)
    return b


def scene_g9(sc: SceneCtx) -> dict:
    """(i) each refusal kind sent right after the FIRST cell record of a concurrent 32768 supported request; (ii) /flush_cache and the weight update between cells of one more supported request."""
    res = {"kinds": {}}
    for kd in S.G9_KINDS:
        sc.idle()
        mark = sc.fol.mark()
        js = sc.go(f"G9:S:{kd}", f"G9S_{kd}", S.I_B_OUT, "G9")
        hit = sc.first_cell_after(mark, sc.ctx.request_timeout, stop_if=lambda: not js.thread.is_alive())
        rid = sc.rid(f"G9:U:{kd}")
        t_sent = sc.ctx.wall()
        body = g9_unsupported_body(kd, rid)
        raw = sc.ctx.client.generate(sc.port, body, 300.0, wall=sc.ctx.wall)
        ids = body.get("input_ids") or []
        sc._record(f"G9:U:{kd}", f"G9U_{kd}", "G9", body["sampling_params"]["max_new_tokens"], rid, raw, len(ids), S.prompt_sha(ids) if ids else None, {"g9_kind": kd, "sent_after_first_cell": hit is not None})
        js.join(sc.ctx.request_timeout)
        res["kinds"][kd] = {"unsupported_rid": rid, "supported_rid": sc.rid(f"G9:S:{kd}"), "sent_wall": t_sent, "after_first_cell": hit is not None}
    sc.idle()
    mark = sc.fol.mark()
    jf = sc.go("G9:F", "G9F", S.I_B_OUT, "G9")
    hit = sc.first_cell_after(mark, sc.ctx.request_timeout, stop_if=lambda: not jf.thread.is_alive())
    ii = {"supported_rid": sc.rid("G9:F"), "between_cells": hit is not None, "flush_wall": None, "update_wall": None}
    if hit is not None:
        ii["flush_wall"] = sc.ctx.wall()
        ii["flush_status"] = sc.post("/flush_cache", {})[0]
        paused = False
        try:
            if S.G9_WEIGHT_UPDATE_PAUSE_BRACKET:
                paused = sc.post("/pause_generation", S.G9_PAUSE_BODY)[0] == 200
            ii["update_wall"] = sc.ctx.wall()
            ii["update_status"] = sc.post("/update_weights_from_disk", {"model_path": sc.info.get("model_path") or S.MODEL_ID})[0]
        finally:
            if paused:
                sc.post("/continue_generation", {})
    jf.join(sc.ctx.request_timeout)
    sc.idle()
    res["flush_update"] = ii
    return res


SCENES = {"G6": scene_g6, "S": scene_s, "M": scene_m, "REF": scene_ref, "G9": scene_g9, "ABORT_A": scene_abort_a, "I": scene_i, "ABORT_B": scene_abort_b}


# ------------------------------------------------------------------ log parsing / realization bookkeeping ---------------------------------------------
def _chunk_ends(recs):
    return [r for r in recs if r.get("ev") == "chunk_end"]


def _b_chunk_ends(recs, b_rid):
    return [r for r in _chunk_ends(recs) if set(r.get("rids") or []) == {b_rid}]


def _pre_b_count(recs, b_rid) -> int:
    n = 0
    for r in _chunk_ends(recs):
        if set(r.get("rids") or []) == {b_rid}:
            return n
        n += 1
    return n


def real_i(recs, force_ord: int, k: int, b_rid: str, mutated: bool = False, expect_pre: int = 2, interleave_checks: bool = True) -> dict:
    """Sec 3-2 realization of a forced interleave (R1 count, R8 four chunk_ends, stop on B's k-th chunk, the cell after it carries interleaved_before >= 1 and reinit, interleave_skipped_empty rose).
    For a MUT_NO_REINIT boot the resumed cell cannot carry reinit = true by construction: the counter mut_reinit_skipped rising stands for it [CPU, see NOTE]."""
    why = []
    pre = _pre_b_count(recs, b_rid)
    if pre != expect_pre:
        why.append(f"{pre} chunk_end records before B's first (need {expect_pre})")
    bce = _b_chunk_ends(recs, b_rid)
    if len(bce) != S.B_CHUNKS:
        why.append(f"{len(bce)} chunk_end records with rids == {{B}} (need {S.B_CHUNKS})")
    stop_i = next((i for i, r in enumerate(recs) if r.get("ev") == "cell" and r.get("ord") == force_ord and "stop" in r), None)
    if stop_i is None:
        why.append(f"no cell record with stop at ord {force_ord}")
    if len(bce) > k and bce[k].get("ord") != force_ord:
        why.append(f"B's chunk {k} has ord {bce[k].get('ord')} != {force_ord}")
    if len(bce) <= k:
        why.append("B has fewer chunk_end records than k + 1")
    nxt = None
    if stop_i is not None:
        nxt = next((r for r in recs[stop_i + 1:] if r.get("ev") == "cell" and r.get("ord") == force_ord), None)
        if nxt is None:
            why.append("no cell record after the stop cell")
        elif interleave_checks:
            s0, s1 = (recs[stop_i].get("c") or {}), (nxt.get("c") or {})
            if int(nxt.get("interleaved_before", 0)) < 1:
                why.append("interleaved_before < 1 on the cell after the stop")
            if mutated:
                if int(s1.get("mut_reinit_skipped", 0)) <= int(s0.get("mut_reinit_skipped", 0)):
                    why.append("mut_reinit_skipped did not rise")
            elif not nxt.get("reinit"):
                why.append("reinit false on the cell after the stop")
            if int(s1.get("interleave_skipped_empty", 0)) <= int(s0.get("interleave_skipped_empty", 0)):
                why.append("interleave_skipped_empty did not rise (A did not end inside the window)")
    return {"realized": not why, "why": why, "pre_b_chunk_ends": pre, "b_chunk_ends": len(bce),
            "stop_index": stop_i, "interleaved_before": (nxt or {}).get("interleaved_before"), "reinit_next": (nxt or {}).get("reinit")}


def real_abort_a(recs, target_ord: int, rid: str, n_cells: int) -> dict:
    return _abort_a_existing(recs, target_ord, rid, n_cells)


def _abort_a_existing(recs, target_ord: int, rid: str, n_cells: int) -> dict:
    ab = [r for r in recs if r.get("ev") == S.ABORT_EV and r.get("rid") == rid]
    why = []
    if target_ord is None:
        why.append("scene left no target_ord (scene did not finish; rev1.3 R-2)")
    if not ab:
        why.append("no abort_inflight record for the request")
    else:
        a = ab[0]
        if a.get("ord") != target_ord:
            why.append(f"abort_inflight ord {a.get('ord')} != {target_ord}")
        if not (0 < int(a.get("next_cell", 0)) < n_cells):
            why.append(f"next_cell {a.get('next_cell')} not in (0, {n_cells})")
    return {"realized": not why, "why": why, "abort_inflight": ab[:1]}


def real_abort_a_v2(recs, reqs, target_ord, rid: str, n_cells: int, abort_sent_wall, abort_post_status) -> dict:
    """G7a addendum sec 2: (a) is realized by [기존] (= real_abort_a: abort_inflight record of the request, ord = T, 0 < next_cell < n) OR by [정정] (stock path), all of
    (1) abort sent (abort_sent_wall S recorded) and /abort_request answered 200;
    (2) S lies in the ord = T chunk: wall(first cell record i = 0 of ord T) <= S <= wall(chunk_end of ord T), and that chunk_end has rids == {rid};
    (3) exactly ceil(ABORT_A_LEN / chunk) = 8 chunk_end records with rids == {rid}, ords T-1 .. T+6 consecutive, each n_cells == n (the prefill ran to its end; G7a audit r1 #2);
    (4) the request's own record (found by rid) has finish abort, completion_tokens == 1 and meta.finish_reason = {type abort, message 'Aborted', err_type None, status_code None};
    (5) no abort_inflight record for the request (when there is one, only [기존] applies).
    `reqs` = the boot's requests.jsonl records.  Returns {realized, branch ('existing' | 'corrected' | None), why, why_existing, why_corrected, abort_inflight}.  real_abort_a stays the sealed rule of the 19-boot plan."""
    old = _abort_a_existing(recs, target_ord, rid, n_cells)     # not through real_abort_a: lcg_analyze_g7a swaps that name for the duration of a call
    ab = old["abort_inflight"]
    wc = []
    if target_ord is None:
        wc.append("(0) scene left no target_ord")
    if abort_sent_wall is None:
        wc.append("(1) abort was not sent (no abort_sent_wall)")
    if abort_post_status != 200:
        wc.append(f"(1) /abort_request status {abort_post_status!r} != 200")
    cell0 = next((r for r in recs if r.get("ev") == "cell" and r.get("ord") == target_ord and r.get("i") == 0), None)
    ce_t = next((r for r in _chunk_ends(recs) if r.get("ord") == target_ord), None)
    if cell0 is None or ce_t is None:
        wc.append(f"(2) no first cell record (i = 0) / no chunk_end of ord {target_ord}")
    elif abort_sent_wall is not None:
        if not (float(cell0.get("wall") or 0) <= float(abort_sent_wall) <= float(ce_t.get("wall") or 0)):
            wc.append(f"(2) S {abort_sent_wall} outside [{cell0.get('wall')}, {ce_t.get('wall')}] of ord {target_ord}")
    if ce_t is not None and set(ce_t.get("rids") or []) != {rid}:
        wc.append(f"(2) chunk_end of ord {target_ord} has rids {ce_t.get('rids')} != {{request}}")
    n_chunks = -(-S.ABORT_A_LEN // S.CHUNK)                     # ceil(ABORT_A_LEN / chunked_prefill_size) = 8, derived from the registered values (audit r1 #2)
    mine = [r for r in _chunk_ends(recs) if set(r.get("rids") or []) == {rid}]
    if target_ord is not None:
        want = list(range(target_ord - 1, target_ord - 1 + n_chunks))        # first chunk = T - 1 (T is the 2nd chunk), last = T + n_chunks - 2 (= T + 6)
        got = sorted(r.get("ord") for r in mine if isinstance(r.get("ord"), int))
        if got != want:
            wc.append(f"(3) chunk_end records with rids == {{request}} have ords {got}, need exactly {want} ({n_chunks} chunks, last at T+{n_chunks - 2})")
        if any(r.get("n_cells") != n_cells for r in mine):
            wc.append(f"(3) a chunk_end of the request has n_cells != {n_cells}")
    rec = next((r for r in (reqs or []) if r.get("rid") == rid), None)       # rid only (no key fallback)
    if rec is None:
        wc.append("(4) request record missing")
    else:
        fr = (rec.get("meta") or {}).get("finish_reason")
        if rec.get("finish") != "abort":
            wc.append(f"(4) finish {rec.get('finish')!r} != 'abort'")
        if rec.get("completion_tokens") != 1:
            wc.append(f"(4) completion_tokens {rec.get('completion_tokens')!r} != 1")
        if not (isinstance(fr, dict) and fr.get("type") == "abort" and fr.get("message") == "Aborted" and fr.get("err_type") is None and fr.get("status_code") is None):
            wc.append(f"(4) meta.finish_reason {fr!r} is not a plain client abort (type abort, message 'Aborted', err_type None, status_code None)")
    if ab:
        wc.append("(5) abort_inflight record present (only the [기존] condition applies)")
    if old["realized"]:
        branch, why = "existing", []
    elif not wc:
        branch, why = "corrected", []
    else:
        branch = None
        why = [f"[기존] {x}" for x in old["why"]] + [f"[정정] {x}" for x in wc]
    return {"realized": branch is not None, "branch": branch, "why": why, "why_existing": old["why"], "why_corrected": wc, "abort_inflight": ab}


def real_abort_b(recs, force_ord: int, rid: str) -> dict:
    """Sec 3-4 (b) realization = abort_inflight between the stop cell record and the next cell record.  R1 also applies (I-AB is an I-series boot): 2 chunk_end records before B's first, and the
    stop's ord is a chunk_end of B only (B aborted at chunk k: its chunk_end count is k + 1, not 4)."""
    why = []
    pre = _pre_b_count(recs, rid)
    if pre != 2:
        why.append(f"{pre} chunk_end records before B's first (need 2)")
    stop_i = next((i for i, r in enumerate(recs) if r.get("ev") == "cell" and r.get("ord") == force_ord and "stop" in r), None)
    ab_i = next((i for i, r in enumerate(recs) if r.get("ev") == S.ABORT_EV and r.get("rid") == rid), None)
    if stop_i is None:
        why.append("no stop cell record")
    if ab_i is None:
        why.append("no abort_inflight record")
    if stop_i is not None and ab_i is not None:
        nxt = next((i for i in range(stop_i + 1, len(recs)) if recs[i].get("ev") == "cell" and recs[i].get("ord") == force_ord), None)
        if not (ab_i > stop_i and (nxt is None or ab_i < nxt)):
            why.append("abort_inflight is not between the stop cell record and the next cell record")
    ce_ord = [r for r in _chunk_ends(recs) if r.get("ord") == force_ord]
    if not ce_ord or set(ce_ord[0].get("rids") or []) != {rid}:
        why.append(f"the chunk_end of ord {force_ord} is not B's")
    return {"realized": not why, "why": why, "stop_index": stop_i, "abort_index": ab_i, "pre_b_chunk_ends": pre}


def real_g9(recs, scene: dict) -> dict:
    out = {"kinds": {}}
    rejects = {r.get("rid") for r in recs if r.get("ev") == S.REJECT_EV}
    for kd, d in scene.get("kinds", {}).items():
        out["kinds"][kd] = {"engine_kind": kd in S.G9_ENGINE_KINDS, "reject_record": d["unsupported_rid"] in rejects, "sent_after_first_cell": d["after_first_cell"]}
    fu = scene.get("flush_update") or {}
    out["flush_refused_record"] = any(r.get("ev") == S.REFUSE_FLUSH_EV for r in recs)
    out["update_refused_record"] = any(r.get("ev") == S.REFUSE_INFLIGHT_EV for r in recs)
    out["flush_update_between_cells"] = bool(fu.get("between_cells"))
    return out


def real_g6(reqs) -> dict:
    cold = next((r for r in reqs if r["key"] == "G6:cold"), None)
    sec = next((r for r in reqs if r["key"] == "G6:second"), None)
    return {"cold_cached_tokens": (cold or {}).get("cached_tokens"), "second_cached_tokens": (sec or {}).get("cached_tokens")}


# ------------------------------------------------------------------ boot validity (sec 2) --------------------------------------------------------------
def boot_validity(boot: dict, log_text: str, recs: list, probe_file: str, tree_root: str, dead: bool, jsonl_exists: bool) -> dict:
    prob = []
    on = _ON_RX.findall(log_text)
    rt = boot["runtime"]
    if rt is None:
        if on:
            prob.append(f"{len(on)} 'PDMUX layerchunk ON' line(s) on a boot without runtime")
        if jsonl_exists and recs:
            prob.append("JSONL records on a boot without runtime")
    else:
        if len(on) != 1:
            prob.append(f"{len(on)} 'PDMUX layerchunk ON' lines (need 1)")
        elif on[0] != rt:
            prob.append(f"ON plan {on[0]} != registered {rt}")
        boots = [r for r in recs if r.get("ev") == "boot"]
        if len(boots) != 1 or (boots and boots[0].get("plan") != rt):
            prob.append(f"JSONL boot records {len(boots)} / plan {[b.get('plan') for b in boots]} (need exactly one with plan {rt})")
        ces = _chunk_ends(recs)
        nc = S.n_cells(rt)
        cells_by_ce = sum(int(r.get("n_cells", 0)) for r in ces)
        ncell_recs = sum(1 for r in recs if r.get("ev") == "cell")
        last_c = next((r["c"] for r in reversed(recs) if isinstance(r.get("c"), dict)), {})
        if not dead:
            if any(int(r.get("n_cells", -1)) != nc for r in ces):
                prob.append(f"a chunk_end n_cells != {nc}")
            if cells_by_ce != ncell_recs or cells_by_ce != int(last_c.get("cells", -1)):
                prob.append(f"cells: chunk_end sum {cells_by_ce}, cell records {ncell_recs}, counter {last_c.get('cells')}")
        reject_rids = {r.get("rid") for r in recs if r.get("ev") == S.REJECT_EV}
        sf = [r for r in recs if r.get("ev") == "stock_fallback"]
        bad_sf = [r for r in sf if not (r.get("rids") and set(r["rids"]) <= reject_rids)]
        if bad_sf:
            prob.append(f"{len(bad_sf)} stock_fallback record(s) not exempt (rids not all reject_request rids)")
    try:
        under = Path(os.path.realpath(probe_file)).is_relative_to(os.path.realpath(tree_root)) if probe_file else False
    except (ValueError, OSError):
        under = False
    if not under:
        prob.append(f"server sglang.__file__ {probe_file!r} not under tree dir {tree_root}")
    return {"problems": prob, "on_lines": len(on), "valid": not prob}


def pin_args(info: dict, boot: dict) -> dict:
    """Registered cross-boot equality set (sec 2).  max_total_tokens is the ServerArgs field (None: no boot passes --max-total-tokens since rev1.2) and is compared like the others."""
    pins = {k: info.get(k) for k in S.PIN_KEYS}
    pins.update({k: v for k, v in info.items() if "mamba" in k})
    return pins


def pins_differ(first: dict, pins: dict, boot: dict) -> list:
    """Keys that differ between the first boot's pins and this boot's (every pinned key, max_total_tokens included: rev1.2 has no boot with a KV lever)."""
    return sorted(k for k in (set(first) | set(pins)) if first.get(k) != pins.get(k))


def covariates(info: dict) -> dict:
    """Recorded, NOT compared (rc 16 would be a false stop): the KV capacity the server actually derived from its free memory at boot."""
    return {k: info.get(k) for k in ("max_total_num_tokens", "max_running_requests", "context_len", "model_path")}


def server_args_problems(info: dict) -> list:
    return [f"server_args {k}={info.get(k)!r} != registered {v!r}" for k, v in S.EXPECT_SERVER_ARGS.items() if info.get(k) != v]


# ------------------------------------------------------------------ one boot ---------------------------------------------------------------------------
def next_boot_run(out: Path, boot_id: str) -> int:
    n = 1
    while (Path(out) / "boots" / f"{boot_id}.r{n}").exists():
        n += 1
    return n


def wait_ready(ctx, srv, log_path) -> str:
    t0 = ctx.now()
    while True:
        try:
            txt = Path(log_path).read_text(errors="replace")
        except OSError:
            txt = ""
        if S.READY_MARK in txt:
            st, _ = ctx.client.get_json(ctx.port, "/health")
            if st == 200:
                return ""
        if not srv.alive():
            return f"DIED:{srv.returncode()}"
        if ctx.now() - t0 > ctx.boot_timeout:
            return "TIMEOUT"
        ctx.sleep(ctx.ready_poll)


def smi(ctx) -> dict:
    rc, out = ctx.run_cmd(["nvidia-smi", "--query-gpu=uuid,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active", "--format=csv,noheader"])
    host = ctx.run_cmd(["hostname"])[1].strip() if rc is not None else ""
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rc": rc, "rows": str(out).strip().splitlines()[:4], "host": host}


def realization_of(boot: dict, sc: SceneCtx, scene_res: dict, recs: list, reqs: list, log_text: str, plan_variant: str = "") -> dict:
    """Bookkeeping per scene kind; choose-next-candidate input.  NO verdict, NO output comparison."""
    out = {"realized": True, "parts": {}}
    p = boot["params"]
    for s in boot["scenes"]:
        sr = scene_res.get(s) or {}                      # rev1.3 R-2: a scene that ended in ServerDead has no result; the ledger must survive it (fixed rid names, no KeyError)
        if s == "I":
            part = real_i(recs, S.FORCE_ORD0 + p["k"], p["k"], sr.get("B_rid") or sc.rid("I:B"), mutated=boot["mut"] == "no_reinit")
        elif s == "ABORT_A":
            if plan_variant == "g7a":                    # G7a addendum: [기존] OR [정정]; the 19-boot plan keeps the sealed [기존]-only rule
                part = real_abort_a_v2(recs, reqs, sr.get("target_ord"), sr.get("rid") or sc.rid("ABA:abort"), S.n_cells(boot["runtime"]), sr.get("abort_sent_wall"), sr.get("abort_post_status"))
            else:
                part = real_abort_a(recs, sr.get("target_ord"), sr.get("rid") or sc.rid("ABA:abort"), S.n_cells(boot["runtime"]))
        elif s == "ABORT_B":
            part = real_abort_b(recs, sr.get("force_ord", S.FORCE_ORD0 + p["k"]), sr.get("B_rid") or sc.rid("I:B"))
            part["abort_sent"] = sr.get("abort_sent")
        elif s == "G9":
            part = real_g9(recs, sr)
        elif s == "G6":
            part = real_g6(reqs)
        else:
            continue
        out["parts"][s] = part
        if "realized" in part and not part["realized"] and s in ("I", "ABORT_A", "ABORT_B"):
            out["realized"] = False
    last_c = next((r["c"] for r in reversed(recs) if isinstance(r.get("c"), dict)), {})
    out["final_counters"] = last_c
    return out


def run_boot(ctx, out: Path, boot: dict, state: dict) -> dict:
    out = Path(out)
    res = {"id": boot["id"], "row": boot["row"], "cand": boot["cand"], "status": "OK", "reason": "", "tree": boot["tree"], "death_is_evidence": boot["death_is_evidence"]}
    run = next_boot_run(out, boot["id"])
    res["run"] = run
    bdir = out / "boots" / f"{boot['id']}.r{run}"
    bdir.mkdir(parents=True, exist_ok=True)
    log_path = bdir / "server.log"
    jsonl = bdir / "layerchunk.jsonl"
    tree_root = str(ctx.trees[boot["tree"]])
    srv, sc, fol = None, None, None
    scene_res, smi_rows = {}, []
    dead = False
    t_start = ctx.wall()
    try:
        env = server_env(ctx, boot, f"{ctx.cache_root}/{boot['id']}.r{run}", jsonl if boot["runtime"] is not None else None)
        argv = S.server_argv(boot)
        srv = ctx.spawn("server", argv, env, log_path)
        smi_rows.append({"at": "boot_start", **smi(ctx)})
        why = wait_ready(ctx, srv, log_path)
        if why:
            res.update(status="BOOT_FAIL", reason=why)
            return res
        smi_rows.append({"at": "ready", **smi(ctx)})
        st, info = ctx.client.get_json(ctx.port, "/server_info", 120)
        info = info if isinstance(info, dict) else {}
        dump(info, bdir / "server_info.json")
        pins = pin_args(info, boot)
        dump({"pins": pins, "registered": S.EXPECT_SERVER_ARGS, "covariates": covariates(info)}, bdir / "server_args_pinned.json")
        rc, imp = ctx.run_cmd([ctx.py, "-c", "import sglang,sys;print(sglang.__file__)"], 120, env)
        probe = imp.strip().splitlines()[-1] if (rc == 0 and imp.strip()) else ""
        dump(env_record(env, getattr(srv, "pid", None)), bdir / "env_registered.json")
        # Job-level invariants: stop the Job (rc 16), keep what exists
        bad = server_args_problems(info)
        if bad:
            raise ConfigAbort("; ".join(bad))
        first = state.setdefault("pins", pins)
        diff = pins_differ(first, pins, boot)
        if diff:
            raise ConfigAbort(f"server_args differ from the first boot: {diff}")
        envrec = env_record(env, getattr(srv, "pid", None))
        for k, v in S.SERVER_ENV_REGISTERED.items():
            if envrec.get(k) != v:
                raise ConfigAbort(f"server env {k}={envrec.get(k)!r} != registered {v!r}")
        fenv = state.setdefault("env_pins", {k: envrec.get(k) for k in S.SERVER_ENV_REGISTERED})
        if fenv != {k: envrec.get(k) for k in S.SERVER_ENV_REGISTERED}:
            raise ConfigAbort("registered server env differs across boots")
        fol = Follower(jsonl, ctx)
        sc = SceneCtx(ctx, boot, bdir, srv, fol, {"model_path": info.get("model_path")})
        for name in boot["scenes"]:
            if not srv.alive():
                dead = True
                res.update(status="DEAD", reason=f"server died before scene {name}")
                break
            try:
                scene_res[name] = SCENES[name](sc)
            except ServerDead as e:
                dead = True
                res.update(status="DEAD", reason=f"{e} in scene {name}")
                break
            except (ConfigAbort, Terminated):
                raise
            except Exception as e:  # noqa: BLE001
                scene_res[name] = {"scene_error": f"{type(e).__name__}: {str(e)[:300]}"}
                res["status"] = "INCOMPLETE"
                res["reason"] = f"scene {name}: {type(e).__name__}: {str(e)[:200]}"
                if not srv.alive():
                    dead = True
                    res.update(status="DEAD")
                    break
        if srv.alive() and res["status"] in ("OK", "INCOMPLETE"):
            try:
                sc.idle()
                if boot["runtime"] is not None:
                    fol.poll()
                    last = max((i for i, r in enumerate(fol.recs) if r.get("ev") not in ("summary", "boot")), default=-1)
                    fol.wait(lambda r: r.get("ev") == "summary", 4.0, start=last + 1)     # the idle summary record after the last event (engine: once per idle, >= 1 s apart)
            except ServerDead:
                dead = True
                res.update(status="DEAD", reason="server died while going idle")
        if not srv.alive():
            dead = True
            if res["status"] != "DEAD":
                res.update(status="DEAD", reason="server died after the scenes")
        smi_rows.append({"at": "end", **smi(ctx)})
        res["_probe"] = probe
        return res
    except ConfigAbort as e:
        res.update(status="CONFIG_ABORT", reason=str(e))
        state["config_abort"] = str(e)
        return res
    except Terminated:
        res.update(status="TERMINATED", reason="SIGTERM from outside the Job while this boot was running")
        raise
    except Exception as e:  # noqa: BLE001
        res.update(status="ERROR", reason=f"{type(e).__name__}: {str(e)[:300]}")
        return res
    finally:
        if srv is not None:
            res["alive_at_end"] = srv.alive()
            srv.stop()
        try:
            text = log_path.read_text(errors="replace") if log_path.exists() else ""
        except OSError:
            text = ""
        recs, reqs = [], []
        if fol is not None:
            fol.poll()
            recs = fol.recs
        elif jsonl.exists():
            f2 = Follower(jsonl, ctx)
            f2.poll()
            recs = f2.recs
        if sc is not None and sc.req_path.exists():
            reqs = [json.loads(x) for x in sc.req_path.read_text().splitlines() if x.strip()]
        if res["status"] not in ("BOOT_FAIL", "CONFIG_ABORT", "ERROR", "TERMINATED") or recs:
            probe = res.pop("_probe", "")
            res["validity"] = boot_validity(boot, text, recs, probe, tree_root, dead, jsonl.exists())
            if not res["validity"]["valid"] and res["status"] == "OK":
                res["status"] = "BOOT_INVALID"
                res["reason"] = "; ".join(res["validity"]["problems"])[:600]
            if res["status"] in ("OK", "BOOT_INVALID", "DEAD", "INCOMPLETE") and sc is not None:
                try:
                    res["realization"] = realization_of(boot, sc, scene_res, recs, reqs, text, state.get("plan_variant", ""))
                except Exception as e:  # noqa: BLE001
                    res["realization"] = {"realized": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        res.pop("_probe", None)
        res["scene_results"] = scene_res
        res["window_wall"] = [t_start, ctx.wall()]
        res["leak_hits"] = len(re.findall(r"(?i)memory leak|token_to_kv_pool_allocator memory leak|mamba .*leak", text))
        if sc is not None:
            dump(sc.events, bdir / "scene_events.json")
        dump(smi_rows, bdir / "substrate_boot.json")
        dump(res, bdir / "result.json")
        if res["status"] != "TERMINATED":
            write_sums(bdir, BOOT_SUMS)
            (bdir / "DONE").write_text(json.dumps({"status": res["status"]}) + "\n")


# ------------------------------------------------------------------ job ----------------------------------------------------------------------------------
def next_candidate(boot: dict, res: dict):
    """Boot-level retry (sec 3-2 / 3-5 / R7): only when the boot ran to the end (status OK) and its window was not realized; never after a death."""
    lad = boot.get("ladder")
    if not lad or res.get("status") != "OK" or (res.get("realization") or {}).get("realized", True):
        return None
    i = boot["cand"] + 1
    if i >= len(lad):
        return None
    return S.i_candidate(boot, i)


def done_result(out: Path, carried: Path, boot_id: str):
    """result.json of a verified-DONE earlier run of this boot (this raw dir or carried-over origin), else None."""
    for root in (Path(out) / "boots", Path(carried) / "boots"):
        if not root.is_dir():
            continue
        for d in sorted(root.glob(f"{boot_id}.r*")):
            if (d / "DONE").exists() and not verify_sums(d, BOOT_SUMS) and (d / "result.json").exists():
                r = json.loads((d / "result.json").read_text())
                if r.get("status") != "TERMINATED":
                    return r
    return None


def resume_problems(resume_from: Path, out: Path, psha: str) -> list:
    p = []
    try:
        if json.loads((resume_from / "PLAN.json").read_text()).get("plan_sha") != psha:
            p.append("plan_sha differs")
    except (OSError, ValueError):
        p.append("origin PLAN.json missing")
    a, b = resume_from / "harness_seal_sha256.txt", out / "harness_seal_sha256.txt"
    if not a.exists() or not b.exists() or a.read_text().strip() != b.read_text().strip():
        p.append("harness seal digest differs or is missing")
    for nm in ("tree_digests.json",):
        a, b = resume_from / nm, out / nm
        if a.exists() and b.exists() and a.read_text() != b.read_text():
            p.append(f"{nm} differs")
    return p


def carry_over(resume_from: Path, out: Path) -> list:
    import shutil
    carried = []
    dst = out / "origin_jobs" / resume_from.name / "boots"
    for d in sorted((resume_from / "boots").glob("*.r*")):
        tgt = dst / d.name
        if not tgt.exists():
            shutil.copytree(d, tgt)
        carried.append(d.name)
    return carried


def run_job(ctx, out: Path, boots=None, resume_from=None, plan=None, plan_variant: str = "") -> int:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rd = out / "RUN_DONE.json"
    if rd.exists():
        k = 1
        while (out / f"RUN_DONE.prev{k}.json").exists():
            k += 1
        rd.rename(out / f"RUN_DONE.prev{k}.json")
    plan = plan or S.plan_for(plan_variant)
    psha = S.plan_sha(plan)
    old = out / "PLAN.json"
    if old.exists() and json.loads(old.read_text()).get("plan_sha") not in (None, psha):
        dump({"job": S.JOB, "status": "PLAN_CHANGED"}, rd)
        return EXIT_PREFLIGHT
    dump({"plan_sha": psha, "plan_variant": plan_variant or "default", **plan}, old)
    carried_names, carried_dir = [], out / "origin_jobs" / "_none_"
    if resume_from:
        resume_from = Path(resume_from)
        rp = resume_problems(resume_from, out, psha)
        if rp:
            dump({"job": S.JOB, "status": "RESUME_MISMATCH", "problems": rp}, rd)
            return EXIT_PREFLIGHT
        carried_names = carry_over(resume_from, out)
        carried_dir = out / "origin_jobs" / resume_from.name
    state = {"plan_variant": plan_variant}
    dump({"problems": S.seal_problems(plan_variant)}, out / "seal_problems_at_start.json")
    dump({"hostname": ctx.run_cmd(["hostname"])[1].strip(), "smi": smi(ctx), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, out / "substrate_runner.json")
    t0 = time.time()
    results = []
    queue = deque(plan["boots"])

    def write(status):
        dump({"job": S.JOB, "status": status, "plan_sha": psha, "plan_variant": plan_variant or "default", "boots": results, "carried": carried_names, "boots_filter": sorted(boots) if boots else None,
              "elapsed_min": (time.time() - t0) / 60.0, "config_abort": state.get("config_abort"),
              "not_realized": [r["id"] for r in results if (r.get("realization") or {}).get("realized") is False]}, out / ("RUN_DONE.json" if status != "RUNNING" else "PROGRESS.json"))
    rc_cfg = False
    try:
        while queue:
            b = queue.popleft()
            if boots and b["id"] not in boots:
                continue
            prev = done_result(out, carried_dir, b["id"])
            if prev is not None:
                r = dict(prev)
                r["skipped_done"] = True
            else:
                r = run_boot(ctx, out, b, state)
            results.append(r)
            write("RUNNING")
            if r["status"] == "CONFIG_ABORT":
                rc_cfg = True
                break
            nxt = next_candidate(b, r)
            if nxt is not None:
                queue.appendleft(nxt)
    except Terminated:
        results.append({"id": "(interrupted)", "status": "TERMINATED"})
        write("TERMINATED")
        return EXIT_TERMINATED
    if rc_cfg:
        write("CONFIG_ABORT")
        return EXIT_CONFIG
    st = [(r["status"], r.get("death_is_evidence")) for r in results]
    bad_boot = any(s in ("BOOT_FAIL", "BOOT_INVALID") or (s == "DEAD" and not ev) for s, ev in st)
    bad_run = any(s in ("ERROR", "INCOMPLETE") for s, _ in st)
    write("DONE" if not (bad_boot or bad_run) else "INCOMPLETE")
    return EXIT_BOOT if bad_boot else (EXIT_ABORT if bad_run else EXIT_OK)


# ------------------------------------------------------------------ preflight / checks ----------------------------------------------------------------------
def preflight(snapshot: str, plan_variant: str = "") -> dict:
    prob = []
    d = Path(snapshot)
    try:
        c = json.loads((d / "config.json").read_text())
        if c.get("hybrid_override_pattern") != S.HYBRID_PATTERN:
            prob.append("hybrid_override_pattern differs from the registered one (layer kinds of the registered cuts)")
        if c.get("num_hidden_layers") != S.NUM_LAYERS:
            prob.append(f"num_hidden_layers {c.get('num_hidden_layers')} != {S.NUM_LAYERS}")
        if c.get("vocab_size") != S.VOCAB_SIZE:
            prob.append(f"vocab_size {c.get('vocab_size')} != {S.VOCAB_SIZE}")
    except (OSError, ValueError) as e:
        prob.append(f"config.json: {e}")
    try:
        t = json.loads((d / "tokenizer.json").read_text())
        special = [a["id"] for a in t.get("added_tokens", []) if a.get("special")]
        if special and max(special) >= S.ID_LO:
            prob.append(f"tokenizer has a special id {max(special)} >= ID_LO {S.ID_LO}")
        high = [a["id"] for a in t.get("added_tokens", []) if a["id"] >= S.ID_LO]
        if high:
            prob.append(f"{len(high)} added tokens with id >= ID_LO")
    except (OSError, ValueError) as e:
        prob.append(f"tokenizer.json: {e}")
    for tag in ("G6P", "S12345"):
        ids = S.ids_for(tag)
        if len(ids) != S.prompt_len(tag) or min(ids) < S.ID_LO or max(ids) >= S.ID_HI:
            prob.append(f"prompt {tag} out of range")
    return {"problems": prob, "seal_problems": S.seal_problems(plan_variant)}


def sidecar_problem(kind: str, path) -> str:
    p = Path(path)
    if kind == "U":
        return f"tree U must carry no layerchunk sidecar but {p} exists" if p.exists() else ""
    if not p.is_file():
        return f"sidecar {p} missing"
    got = dict(ln.split("=", 1) for ln in p.read_text().splitlines() if "=" in ln)
    bad = [k for k, v in S.SIDECAR_A.items() if got.get(k) != v]
    extra = sorted(set(got) - set(S.SIDECAR_A))
    return (f"sidecar differs from lcg_spec.SIDECAR_A in {bad}" if bad else "") or (f"sidecar has unregistered keys {extra}" if extra else "")


def tree_check(py: str, tree_u: str, tree_a: str) -> list:
    prob = []
    for name, root in (("U", tree_u), ("A", tree_a)):
        env = dict(os.environ, PYTHONPATH=root)
        for k in [k for k in env if k.startswith("PDMUX_")]:
            env.pop(k)
        rc, out = Ctx._run_cmd([py, "-c", "import sglang;print(sglang.__file__)"], 120, env)
        f = out.strip().splitlines()[-1] if (rc == 0 and out.strip()) else ""
        if not f or not Path(os.path.realpath(f)).is_relative_to(os.path.realpath(root)):
            prob.append(f"tree {name}: import sglang -> {f!r} not under {root}")
        lc = Path(root) / "sglang" / "srt" / "multiplex" / "layerchunk.py"
        if name == "A":
            if not lc.is_file() or sha_file(lc) != S.SIDECAR_A["layerchunk_sha256"]:
                prob.append("tree A: layerchunk.py missing or differs from the commit's")
        elif lc.exists():
            prob.append("tree U carries layerchunk.py")
    return prob


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--json", action="store_true")
    p.add_argument("--plan-variant", default="", choices=S.PLAN_VARIANTS)
    sc0 = sub.add_parser("seal-check")
    sc0.add_argument("--plan-variant", default="", choices=S.PLAN_VARIANTS)
    q = sub.add_parser("preflight")
    q.add_argument("--snapshot", required=True)
    q.add_argument("--plan-variant", default="", choices=S.PLAN_VARIANTS)
    sc_ = sub.add_parser("check-sidecar")
    sc_.add_argument("kind", choices=("A", "U"))
    sc_.add_argument("file")
    t = sub.add_parser("tree-check")
    t.add_argument("--py", required=True)
    t.add_argument("--tree-u", required=True)
    t.add_argument("--tree-a", required=True)
    g = sub.add_parser("get", help="print one registered value (lcg_job.sh reads values from lcg_spec through this, never retypes them)")
    g.add_argument("name", choices=("digest_u", "digest_a", "snapshot"))
    g.add_argument("--hf-home", default="")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--py", required=True)
    r.add_argument("--cache-root", required=True)
    r.add_argument("--tree-u", required=True)
    r.add_argument("--tree-a", required=True)
    r.add_argument("--snapshot", required=True)
    r.add_argument("--plan-variant", default="", choices=S.PLAN_VARIANTS, help="G7a addendum: '' = the original 19-boot plan, 'g7a' = U1 + A1 only")
    r.add_argument("--resume-from", default="")
    r.add_argument("--boots", default="", help="RE-RUN ONLY: refused unless the raw dir already has a PLAN.json or --resume-from is given")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        pl = S.plan_for(a.plan_variant)
        print(json.dumps(pl if a.json else {"boots": [b["id"] for b in pl["boots"]], "plan_sha": S.plan_sha(pl), "plan_variant": a.plan_variant or "default", "placeholders": S.seal_problems(a.plan_variant)}, indent=1, default=str))
        return EXIT_OK
    if a.cmd == "get":
        print({"digest_u": S.DIGEST_U, "digest_a": S.DIGEST_A,
               "snapshot": f"{a.hf_home}/hub/models--{S.MODEL_ID.replace('/', '--')}/snapshots/{S.MODEL_REV}"}[a.name])
        return EXIT_OK
    if a.cmd == "seal-check":
        pr = S.seal_problems(a.plan_variant)
        print(json.dumps({"problems": pr}))
        return EXIT_OK if not pr else EXIT_CONFIG
    if a.cmd == "preflight":
        res = preflight(a.snapshot, a.plan_variant)
        print(json.dumps(res, indent=1))
        return EXIT_OK if not res["problems"] else EXIT_PREFLIGHT
    if a.cmd == "check-sidecar":
        pr = sidecar_problem(a.kind, a.file)
        if pr:
            print(pr, file=sys.stderr)
        return EXIT_OK if not pr else EXIT_SETUP
    if a.cmd == "tree-check":
        pr = tree_check(a.py, a.tree_u, a.tree_a)
        print(json.dumps({"problems": pr}))
        return EXIT_OK if not pr else EXIT_ENGINE
    if a.boots and not (a.resume_from or (Path(a.out) / "PLAN.json").exists()):
        print("ABORT_BOOTS: --boots is for a re-run only (no PLAN.json in the raw dir and no --resume-from)", file=sys.stderr)
        return EXIT_SETUP
    install_term_handler()
    ctx = Ctx(a.py, a.cache_root, {"U": a.tree_u, "A": a.tree_a}, a.snapshot)
    return run_job(ctx, Path(a.out), boots=set(x for x in a.boots.split(",") if x) or None, resume_from=a.resume_from or None, plan_variant=a.plan_variant)


if __name__ == "__main__":
    sys.exit(main())
