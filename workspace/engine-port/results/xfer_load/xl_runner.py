#!/usr/bin/env python3
"""Runner of the KV 전달 시간 (부하) Job (PREREG_XFER_LOAD rev0, NOT SEALED; xl_job.sh gates it).

  xl_runner.py plan
  xl_runner.py run --out RAW_DIR --py PYTHON --variant-dir DIR --cache-root DIR

Reuses xfer_time/xt_runner.py (process control, boot facts, metrics parsing, single-request client, gate comparison).
Per boot: start prefill (GPU 0) + decode (GPU 1) -> ready -> facts (+ cpu count, effective transfer-thread arithmetic) -> the boot's program:
  warm-ups, R phases (b background streams; one long request at a time), S cells (n long requests at once).
All clocks are time.perf_counter_ns (CLOCK_MONOTONIC, shared with the servers' perf_counter stamps in their log lines).
A dead process ends the attempt as DEAD (boot restarts once); an error inside one step voids that step only and is recorded.
Nothing here prints the environment.  All I/O objects are injectable (tests/test_xfer_load_runner.py).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import http.client
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import xl_spec as L  # noqa: E402  (also puts xfer_time/ on sys.path)
import xt_runner as XR  # noqa: E402
import xt_spec as XS  # noqa: E402

_TOK = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')
_FIN = re.compile(rb'"finish_reason"\s*:\s*(null|\{[^}]*\})')


# ------------------------------------------------------------------ client ----------------------------------------------------------
class XLClient(XR.HttpClient):
    """xt HttpClient plus (a) generic POST to a path, (b) a stream reader that stamps every chunk line on arrival and parses only the
    token count (regex on the line tail) -- SGLang chunks carry cumulative text and output_ids, so a full parse per chunk would
    cost more than the quantity measured."""

    def post_path(self, port, path, body: dict, timeout=30.0):
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            raw = r.read()
            return r.status, raw[:200]
        finally:
            c.close()

    def stream_ts(self, port, body: dict, timeout=XS.REQUEST_TIMEOUT_S, keep_last=True, sink=None) -> dict:
        b = dict(body)
        b["stream"] = True
        t0 = time.perf_counter_ns()
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        out = {"t0_ns": t0, "chunks": sink if sink is not None else [], "first_ns": None, "end_ns": None, "last": None, "finish": None, "error": None}
        try:
            c.request("POST", "/generate", json.dumps(b), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"POST /generate(stream) -> {r.status}: {r.read()[:200]!r}")
            last_line = None
            for line in r:
                t = time.perf_counter_ns()
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                i = payload.rfind(b'"completion_tokens"')
                m = _TOK.match(payload, i) if i >= 0 else None
                n = int(m.group(1)) if m else -1
                if out["first_ns"] is None:
                    out["first_ns"] = t
                out["chunks"].append((t, n))
                last_line = payload
            out["end_ns"] = time.perf_counter_ns()
            if last_line is None:
                raise RuntimeError("empty stream")
            obj = json.loads(last_line)
            if "error" in obj:
                out["error"] = f"stream error: {str(obj['error'])[:200]}"
            fr = (obj.get("meta_info") or {}).get("finish_reason")
            out["finish"] = (fr or {}).get("type") if isinstance(fr, dict) else fr
            if keep_last:
                out["last"] = obj
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            out["end_ns"] = time.perf_counter_ns()
        finally:
            c.close()
        return out


def hist_buckets(text: str, base: str) -> dict:
    """{le: cumulative count} of histogram `base`, summed over the other labels."""
    d = {}
    for name, lab, v in XR.parse_prom(text):
        if name == base + "_bucket":
            d[lab.get("le", "")] = d.get(lab.get("le", ""), 0.0) + v
    return d


def bucket_delta(a: dict, b: dict) -> dict:
    return {k: b[k] - a.get(k, 0.0) for k in b if b[k] - a.get(k, 0.0) != 0}


def scrape(ctx) -> dict:
    t = ctx.client.get(XS.PREFILL_PORT, "/metrics")
    s = XR.snapshot_from_text(t)
    s["buckets"] = hist_buckets(t, XS.XFER_METRIC)
    s["t_ns"] = ctx.now_ns()
    return s


def delta(m0: dict, m1: dict) -> dict:
    d = XR.snapshot_delta(m0, m1)
    d["buckets"] = bucket_delta(m0["buckets"], m1["buckets"])
    return d


# ------------------------------------------------------------------ bodies ----------------------------------------------------------
def body_for(ids, out_tokens, room) -> dict:
    return {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": out_tokens, "ignore_eos": True},
            "bootstrap_host": XS.HOST, "bootstrap_port": XS.BOOTSTRAP_PORT, "bootstrap_room": room}


class Seq:
    """Unique request counter of a boot attempt (bootstrap room = hash(boot, attempt, seq))."""

    def __init__(self, boot_id, attempt, start=0):
        self.boot_id, self.attempt, self.n, self._lock = boot_id, attempt, start, threading.Lock()

    def next(self) -> tuple:
        with self._lock:
            s = self.n
            self.n += 1
        return s, XR.room_of(self.boot_id, self.attempt, s)


def dual_send(ctx, ids, out_tokens, room, keep_last=True, sink=None) -> dict:
    """Prefill POST (non-stream) and decode stream with one room, both started now.  Returns ns stamps and the decode chunk list."""
    body = body_for(ids, out_tokens, room)
    res = {"t_send_ns": ctx.now_ns()}
    box = {}

    def pf():
        try:
            tp, _ = ctx.client.post(XS.PREFILL_PORT, body)
            box["pf"] = (ctx.now_ns(), tp, None)
        except Exception as e:  # noqa: BLE001
            box["pf"] = (ctx.now_ns(), None, f"{type(e).__name__}: {str(e)[:200]}")

    th = threading.Thread(target=pf, daemon=True)
    th.start()
    d = ctx.client.stream_ts(XS.DECODE_PORT, body, keep_last=keep_last, sink=sink)
    th.join(timeout=XS.REQUEST_TIMEOUT_S)
    t_pf, tp, perr = box.get("pf", (None, None, "prefill POST did not return"))
    res.update({"t_pf_resp_ns": t_pf, "prefill_resp_s": tp, "pf_error": perr, "t_dec_first_ns": d["first_ns"], "t_dec_end_ns": d["end_ns"],
                "chunks": d["chunks"], "dec_error": d["error"], "finish": d["finish"]})
    last = d["last"]
    if last is not None:
        ids_out = last.get("output_ids", [])
        # rev1 v7: the ids of the long requests are kept (S 16, R 128; `last` is the stream's final chunk, parsed once AFTER the stream ended -- stream_ts), plus the
        # hash of the first PREFIX_N tokens (the label-blocking comparison, xl_analyze.token_cross_check); `out_sha` (whole output) stays.  Background streams (keep_last False) keep none.
        res.update({"out_tokens": len(ids_out), "out_sha": XS.ids_sha(ids_out), "out_sha16": XS.ids_sha(ids_out[:L.PREFIX_N]), "out_ids": list(ids_out)})
    return res


# ------------------------------------------------------------------ background streams -----------------------------------------------
class Bg:
    """b background decode streams (short input, long output).  Each is a dual-send; every one needs the prefill server once at launch
    (its own transfer is small and happens before any measured event: the epoch is only used after SETTLE_S)."""

    def __init__(self, ctx, boot, attempt, seq: Seq, b: int, epoch: int, outdir: Path):
        self.ctx, self.b, self.epoch, self.outdir, self.seq = ctx, b, epoch, Path(outdir), seq
        self.boot_id = boot["boot_id"]
        self.recs = [dict(i=i, epoch=epoch, chunks=[], done=False, rec=None) for i in range(b)]
        self.threads = []
        self.aborted = False
        self.t_ramp_start_ns = ctx.now_ns()
        for i in range(b):
            s, room = seq.next()
            ids = XS.make_prompt(L.BG_LEN, f"bg{epoch}", i)
            self.recs[i]["room"], self.recs[i]["seq"] = room, s
            th = threading.Thread(target=self._run, args=(i, ids, room), daemon=True)
            th.start()
            self.threads.append(th)
            ctx.sleep(L.RAMP_STAGGER_S)

    def _run(self, i, ids, room):
        r = dual_send(self.ctx, ids, L.N_BG, room, keep_last=False, sink=self.recs[i]["chunks"])
        self.recs[i]["rec"] = {k: v for k, v in r.items() if k != "chunks"}
        self.recs[i]["done"] = True

    def counts(self) -> list:
        return [(r["chunks"][-1][1] if r["chunks"] else 0) for r in self.recs]

    def live(self) -> bool:
        return self.b == 0 or all(not r["done"] for r in self.recs)

    def wait_settled(self, timeout=120.0) -> bool:
        """True once every stream has its first chunk (so its prefill and transfer are over) and SETTLE_S has passed; False if a stream
        ended first or the timeout ran out."""
        t0 = self.ctx.now()
        while self.ctx.now() - t0 < timeout:
            if any(r["done"] for r in self.recs):
                return False
            if all(r["chunks"] for r in self.recs):
                self.ctx.sleep(L.SETTLE_S)
                return not any(r["done"] for r in self.recs)
            self.ctx.sleep(0.2)
        return False

    def stop(self, abort=True) -> dict:
        """Abort every background stream on the decode server (POST /abort_request abort_all) and wait for the threads; if the abort does not
        end them within ABORT_TIMEOUT_S, drain naturally.  Returns what happened (recorded)."""
        info = {"abort_sent": False, "abort_status": None, "ended_s": None, "drained_naturally": False}
        t0 = self.ctx.now()
        if abort and self.b and not all(r["done"] for r in self.recs):
            try:
                st, _ = self.ctx.client.post_path(XS.DECODE_PORT, "/abort_request", {"abort_all": True})
                info.update(abort_sent=True, abort_status=st)
                self.aborted = True
            except Exception as e:  # noqa: BLE001
                info["abort_status"] = f"{type(e).__name__}: {str(e)[:100]}"
        for th in self.threads:
            th.join(timeout=max(0.1, L.ABORT_TIMEOUT_S - (self.ctx.now() - t0)))
        if any(th.is_alive() for th in self.threads):
            info["drained_naturally"] = True
            for th in self.threads:
                th.join(timeout=XS.REQUEST_TIMEOUT_S)
        info["ended_s"] = self.ctx.now() - t0
        return info

    def dump(self) -> dict:
        self.outdir.mkdir(parents=True, exist_ok=True)
        p = self.outdir / f"bg_b{self.b}_e{self.epoch}.jsonl.gz"
        with gzip.open(p, "wt") as fh:
            for r in self.recs:
                fh.write(json.dumps({"i": r["i"], "epoch": r["epoch"], "room": r.get("room"), "rec": r["rec"],
                                     "chunks": r["chunks"]}, separators=(",", ":")) + "\n")
        return {"file": p.name, "n_streams": len(self.recs), "n_chunks": sum(len(r["chunks"]) for r in self.recs)}


# ------------------------------------------------------------------ steps ------------------------------------------------------------
def cgroup_cpu(ctx) -> dict:
    out = {}
    for p in ("/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/cpu/cpu.stat"):
        try:
            for ln in Path(p).read_text().splitlines():
                k, _, v = ln.partition(" ")
                if k in ("nr_periods", "nr_throttled", "throttled_usec", "throttled_time", "usage_usec"):
                    out[k] = int(v)
            break
        except OSError:
            continue
    out["t_ns"] = ctx.now_ns()
    return out


def transfer_thread_arithmetic() -> dict:
    """conn.py:209-225 default arithmetic evaluated here (same container as the servers): pool = min(max(4, int(0.5*cpu)//8), 12),
    queues = SGLANG_DISAGGREGATION_QUEUE_SIZE (4 unless the Job env sets it), threads per queue executor = pool // queues."""
    cpu = os.cpu_count() or 0
    pool = min(max(4, int(0.5 * cpu) // 8), 12)
    q = int(os.environ.get("SGLANG_DISAGGREGATION_QUEUE_SIZE", "4"))
    pool = int(os.environ.get("SGLANG_DISAGGREGATION_THREAD_POOL_SIZE", pool))
    return {"os_cpu_count": cpu, "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "pool_size": pool, "queues": q, "threads_per_queue": pool // q,
            "source": "mooncake/conn.py:209-225 default arithmetic; not read from the server process"}


def step_warm(ctx, boot, attempt, seq: Seq, kind, L_, k, out_tokens) -> dict:
    s, _ = seq.next()
    req = {"phase": kind, "L": L_, "tag": "w" + kind, "k": k, "out_tokens": out_tokens}
    return XR.do_request(ctx, boot, attempt, s, req)


def run_event(ctx, boot, attempt, seq: Seq, L_: int, b: int, k: int, bg) -> dict:
    s, room = seq.next()
    ids = XS.make_prompt(L_, f"r{b}", k)
    m0 = scrape(ctx)
    bg_n0 = bg.counts() if bg else []
    alive_before = bool(bg.live()) if bg else True                     # audit m2: read BEFORE the long request is sent (it was read after the send)
    r = dual_send(ctx, ids, L.OUT_LONG, room, keep_last=True)
    m1 = scrape(ctx)
    d = delta(m0, m1)
    bg_n1 = bg.counts() if bg else []
    rec = {"kind": "R_event", "boot_id": boot["boot_id"], "attempt": attempt, "seq": s, "room": room, "b": b, "L": L_, "k": k,
           "in_tokens": len(ids), "out_requested": L.OUT_LONG, "t_m0_ns": m0["t_ns"], "t_m1_ns": m1["t_ns"],
           "kv_xfer_ms": d["xfer"][0], "kv_xfer_count": d["xfer"][1], "xfer_buckets": d["buckets"], "stages": d["stages"],
           "bg_alive_before": alive_before, "bg_alive_after": bool(bg.live()) if bg else True, "bg_n_before": bg_n0, "bg_n_after": bg_n1}
    rec.update(r)
    rec["error"] = r["pf_error"] or r["dec_error"] or (None if r.get("out_tokens") == L.OUT_LONG else f"OUT_TOKENS {r.get('out_tokens')} != {L.OUT_LONG}")
    return rec


def run_burst(ctx, boot, attempt, seq: Seq, L_: int, n: int, rep: int, phase: str) -> dict:
    """n long requests sent at once (each a dual-send); metrics scraped before and after the whole burst."""
    reqs = []
    for i in range(n):
        s, room = seq.next()
        reqs.append({"i": i, "seq": s, "room": room, "ids": XS.make_prompt(L_, f"s{n}r{rep}", i)})
    m0 = scrape(ctx)
    barrier = threading.Barrier(n)
    outs = [None] * n

    def go(j):
        try:
            barrier.wait(timeout=30)
        except threading.BrokenBarrierError:
            pass
        outs[j] = dual_send(ctx, reqs[j]["ids"], L.OUT_S, reqs[j]["room"], keep_last=True)

    ths = [threading.Thread(target=go, args=(j,), daemon=True) for j in range(n)]
    t_start = ctx.now_ns()
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=XS.REQUEST_TIMEOUT_S * 2)
    m1 = scrape(ctx)
    d = delta(m0, m1)
    per = []
    for j, o in enumerate(outs):
        if o is None:
            per.append({"i": j, "room": reqs[j]["room"], "seq": reqs[j]["seq"], "error": "no result"})
            continue
        o = dict(o)
        o["chunks"] = o["chunks"][:3] + o["chunks"][-1:] if o["chunks"] else []
        o.update({"i": j, "room": reqs[j]["room"], "seq": reqs[j]["seq"],
                  "error": o["pf_error"] or o["dec_error"] or (None if o.get("out_tokens") == L.OUT_S else f"OUT_TOKENS {o.get('out_tokens')} != {L.OUT_S}")})
        per.append(o)
    rec = {"kind": "S_rep", "phase": phase, "boot_id": boot["boot_id"], "attempt": attempt, "L": L_, "n": n, "rep": rep, "t_start_ns": t_start,
           "t_m0_ns": m0["t_ns"], "t_m1_ns": m1["t_ns"], "kv_xfer_ms": d["xfer"][0], "kv_xfer_count": d["xfer"][1], "xfer_buckets": d["buckets"],
           "stages": d["stages"], "requests": per, "error": next((p["error"] for p in per if p.get("error")), None)}
    return rec


# ------------------------------------------------------------------ one boot attempt -----------------------------------------------
class StepVoid(Exception):
    pass


def alive_report(servers, boot) -> dict:
    dead = [s.name for s in servers if not s.alive()]
    return {"dead": dead}


def run_boot_attempt(ctx, boot, bdir: Path, attempt: int) -> dict:
    bdir = Path(bdir)
    bdir.mkdir(parents=True, exist_ok=True)
    roles = ["unified"] if boot["mode"] == "unified" else ["prefill", "decode"]
    env_base = L.server_env(ctx.base_env, boot["path"], "")
    servers, clk = [], []
    result = {"boot_id": boot["boot_id"], "attempt": attempt, "status": "OK", "reason": "", "n_done": 0, "void_steps": []}
    seq = Seq(boot["boot_id"], attempt)
    try:
        for r in roles:
            root = f"{ctx.cache_root}/{boot['boot_id']}.a{attempt}/{r}"
            env = L.server_env(ctx.base_env, boot["path"], root)
            servers.append(ctx.spawn(r, L.server_argv(r, boot["model"], ctx.variant_dir), env, bdir / f"{r}.log", bdir / f"engine_tree_{r}.json"))
            if r == "prefill":
                ctx.sleep(3.0)
        clk.append({"at": "boot_start", **XR.smi_snapshot(ctx)})
        why = XR.wait_ready(ctx, servers)
        facts = {r: XR.parse_boot_log((bdir / f"{r}.log").read_text(errors="replace")) for r in roles}
        (bdir / "boot.json").write_text(json.dumps({
            "boot_id": boot["boot_id"], "attempt": attempt, "model": boot["model"], "path": boot["path"], "mode": boot["mode"], "facts": facts,
            "env_path_names": {k: env_base.get(k) for k in XS.PATH_ENV_NAMES if k in env_base}, "ready_reason": why or "READY",
            "transfer_threads": transfer_thread_arithmetic(), "extra_server_flags": L.EXTRA_SERVER_FLAGS}, indent=1, sort_keys=True) + "\n")
        if why:
            result.update(status="BOOT_FAIL", reason=why)
            return result
        if boot["mode"] == "disagg":
            mm = facts["decode"].get("max_mamba_cache_size")
            if mm is None or mm < XS.MIN_DECODE_MAMBA:
                result.update(status="BOOT_INVALID", reason=f"decode max_mamba_cache_size={mm} < {XS.MIN_DECODE_MAMBA}")
                return result
        clk.append({"at": "ready", **XR.smi_snapshot(ctx)})
        pool = min(f.get("max_total_num_tokens", 0) for f in facts.values()) if facts else 0
        with open(bdir / "events.jsonl", "w") as ev:
            def emit(rec):
                rec["alive_prefill"] = all(s.alive() for s in servers if s.name in ("prefill", "unified"))
                rec["alive_decode"] = all(s.alive() for s in servers if s.name == "decode") if boot["mode"] == "disagg" else None
                ev.write(json.dumps(rec, sort_keys=True, separators=(",", ":"), default=str) + "\n")
                ev.flush()
                dead = [s.name for s in servers if not s.alive()]
                if dead:
                    raise _Dead(dead)

            def void(step, why_):
                result["void_steps"].append({"step": step, "reason": str(why_)[:300]})
                emit({"kind": "VOID", "step": step, "reason": str(why_)[:300], "t_ns": ctx.now_ns()})

            def mark(name, **kw):
                emit({"kind": "MARK", "name": name, "t_ns": ctx.now_ns(), "cgroup": cgroup_cpu(ctx), **kw})

            try:
                if "program" not in boot:                                   # gate boots: plain request list (xt format)
                    for i, req in enumerate(boot["requests"]):
                        s, _ = seq.next()
                        try:
                            rec = XR.do_request(ctx, boot, attempt, s, req)
                            rec["error"] = None
                        except Exception as e:  # noqa: BLE001
                            rec = {"boot_id": boot["boot_id"], "attempt": attempt, "seq": s, "phase": req["phase"], "L": req["L"], "k": req["k"],
                                   "tag": req["tag"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
                        rec["kind"] = "REQ"
                        emit(rec)
                        if rec["error"]:
                            result.update(status="ERROR", reason=rec["error"], at_seq=s)
                            return result
                        result["n_done"] = i + 1
                else:
                    for st in boot["program"]:
                        _run_step(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool, result)
            except _Dead as d:
                result.update(status="DEAD", reason=f"process dead: {d.args[0]}", log_tail={s.name: s.log_tail() for s in servers})
                return result
        clk.append({"at": "end", **XR.smi_snapshot(ctx)})
        return result
    finally:
        for s in servers:
            s.stop()
        (bdir / "clk_snapshots.json").write_text(json.dumps(clk, indent=1) + "\n")
        (bdir / "result.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str) + "\n")


class _Dead(Exception):
    pass


def _run_step(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool, result):
    kind = st["kind"]
    try:
        if kind == "conn_warm":
            rec = step_warm(ctx, boot, attempt, seq, "conn_warm", XS.CONN_WARM_LEN, st["k"], XS.OUT_TOKENS)
            rec["kind"] = "WARM"
            emit(rec)
        elif kind == "bg_warm":
            rec = step_warm(ctx, boot, attempt, seq, "bg_warm", L.BG_WARM_LEN, 0, XS.OUT_TOKENS)
            rec["kind"] = "WARM"
            emit(rec)
        elif kind == "len_warm":
            rec = step_warm(ctx, boot, attempt, seq, "len_warm", st["L"], 0, XS.OUT_TOKENS)
            rec["kind"] = "WARM"
            emit(rec)
        elif kind == "shape_warm":
            rec = run_burst(ctx, boot, attempt, seq, st["L"], st["n"], 0, "shape_warm")
            emit(rec)
            ctx.sleep(L.S_GAP_S)
        elif kind == "S_cell":
            mem = _S_fits(boot["model"], st["L"], st["n"], pool)
            mark("S_cell_start", L=st["L"], n=st["n"])
            if not mem["fits"]:
                void(f"S L={st['L']} n={st['n']}", f"SKIPPED_MEM need {mem['tokens_needed']} > {L.MEM_USE_LIMIT} x pool {pool}")
                return
            for rep in range(st["reps"]):
                rec = run_burst(ctx, boot, attempt, seq, st["L"], st["n"], rep, "meas")
                emit(rec)
                if rec["error"]:
                    void(f"S L={st['L']} n={st['n']}", f"rep {rep}: {rec['error']}")
                    return
                ctx.sleep(L.S_GAP_S)
            mark("S_cell_end", L=st["L"], n=st["n"])
        elif kind == "R_phase":
            _run_R_phase(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool)
        else:
            raise ValueError(kind)
        result["n_done"] = result.get("n_done", 0) + 1
    except _Dead:
        raise
    except Exception as e:  # noqa: BLE001
        void(f"{kind} {st.get('L', '')} {st.get('n', st.get('b', ''))}", f"{type(e).__name__}: {str(e)[:250]}")


def _S_fits(model, L_, n, pool):
    need = n * (L_ + L.DECODE_RESERVED_TOKENS)
    return {"tokens_needed": need, "fits": need <= L.MEM_USE_LIMIT * pool if pool else False}


def _run_R_phase(ctx, boot, attempt, seq, st, bdir, emit, void, mark, pool):
    b = st["b"]
    bg, epoch, n_ev = None, 0, 0
    mark("R_phase_start", b=b)

    def renew(L_next):
        nonlocal bg, epoch
        if bg is not None:
            info = bg.stop()
            d = bg.dump()
            emit({"kind": "BG_EPOCH_END", "b": b, "epoch": bg.epoch, "stop": info, "dump": d, "t_ns": ctx.now_ns()})
            ctx.sleep(1.0)
            bg = None
        if b == 0:
            return
        epoch += 1
        bg = Bg(ctx, boot, attempt, seq, b, epoch, bdir / "bg")
        ok = bg.wait_settled()
        emit({"kind": "BG_EPOCH_START", "b": b, "epoch": epoch, "settled": ok, "tokens_parsed": all(x["chunks"] and x["chunks"][0][1] >= 0 for x in bg.recs), "t_ns": ctx.now_ns(), "t_ramp_start_ns": bg.t_ramp_start_ns})
        if not ok:
            raise StepVoid("background streams did not settle")
        ctx.sleep(L.quiet_s(boot["model"], boot["path"], L_next, b))   # D1: the epoch's first event also gets a quiet interval that holds its sham windows

    seq_L = [blk["L"] for blk in st["blocks"] for _ in range(blk["K"])]      # event lengths in order: the quiet interval after event i is sized for event i+1
    try:
        if b:
            renew(seq_L[0])
        for blk in st["blocks"]:
            for k in range(blk["K"]):
                if b and (not bg.live() or max(bg.counts(), default=0) > L.N_BG - L.NEED_TOK):
                    renew(blk["L"])
                rec = run_event(ctx, boot, attempt, seq, blk["L"], b, k, bg)
                rec["epoch"] = bg.epoch if bg else 0
                emit(rec)
                if rec["error"]:
                    void(f"R b={b} L={blk['L']} k={k}", rec["error"])
                n_ev += 1
                ctx.sleep(L.quiet_s(boot["model"], boot["path"], seq_L[min(n_ev, len(seq_L) - 1)], b))
    except StepVoid as e:
        void(f"R b={b}", str(e))
    finally:
        if bg is not None:
            info = bg.stop()
            d = bg.dump()
            emit({"kind": "BG_EPOCH_END", "b": b, "epoch": bg.epoch, "stop": info, "dump": d, "t_ns": ctx.now_ns()})
            ctx.sleep(1.0)
    mark("R_phase_end", b=b, n_events=n_ev)


# ------------------------------------------------------------------ boots, gate, job ------------------------------------------------
def run_boot(ctx, boot, out: Path, attempts=L.BOOT_ATTEMPTS) -> dict:
    log = []
    for k in range(attempts):
        r = run_boot_attempt(ctx, boot, Path(out) / "boots" / f"{boot['boot_id']}.attempt{k}", k)
        log.append({"attempt": k, "status": r["status"], "reason": r["reason"], "n_done": r["n_done"], "void_steps": r.get("void_steps", [])})
        if r["status"] == "OK":
            return {"boot_id": boot["boot_id"], "status": "done", "attempts": log}
    return {"boot_id": boot["boot_id"], "status": "INCOMPLETE", "attempts": log}


def run_gate(ctx, plan, out: Path) -> dict:
    want = XS.gate_keys()
    done = {b["boot_id"]: run_boot(ctx, b, out) for b in plan["gate"]}
    ok_att = lambda bid: next((a["attempt"] for a in reversed(done[bid]["attempts"]) if a["status"] == "OK"), None)  # noqa: E731

    def gate_out(bid, att):
        d = {}
        p = Path(out) / "boots" / f"{bid}.attempt{att}" / "events.jsonl"
        if p.exists():
            for ln in p.read_text().splitlines():
                r = json.loads(ln)
                if r.get("phase") == "gate" and not r.get("error"):
                    d[f"{r['L']}:{r['k']}"] = r.get("out_ids")
        return d

    uni = f"{L.JOB}_gate_unified"
    a = ok_att(uni)
    ref = gate_out(uni, a) if a is not None else None
    res = {}
    for p in XS.PATHS:
        bid = f"{L.JOB}_gate_{p}"
        a = ok_att(bid)
        if ref is None:
            res[p] = {"status": "ERROR", "reason": "unified reference boot did not complete", "n": len(want)}
        elif a is None:
            res[p] = {"status": "ERROR", "reason": "disaggregated gate boot did not complete", "attempts": done[bid]["attempts"], "n": len(want)}
        else:
            res[p] = XR.compare_gate(ref, gate_out(bid, a), want)
    g = {"reference_boot": uni, "unified_attempts": done[uni]["attempts"], "paths": res,
         "invalid_paths": sorted(p for p, v in res.items() if v["status"] != "PASS")}
    (Path(out) / "gate.json").write_text(json.dumps(g, indent=1, sort_keys=True) + "\n")
    return g


def make_ctx(py, variant_dir, cache_root, engine_tree=True, client=None, now_ns=None, **kw) -> "XR.Ctx":
    ctx = XR.Ctx(py, variant_dir, cache_root, engine_tree=engine_tree, client=client or XLClient(), **kw)
    ctx.now_ns = now_ns or time.perf_counter_ns
    return ctx


def run_job(ctx, plan, out, with_gate=True) -> list:
    problems = L.plan_problems(plan)
    if problems:
        raise RuntimeError(f"ABORT_PLAN: {problems}")
    out = Path(out)
    if (out / "boots").exists() and any((out / "boots").iterdir()):
        raise RuntimeError("ABORT_RAW_NOT_EMPTY: raw directory already has boots (a Job never resumes or pools)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps({"plan_sha": L.sha(plan), "plan": plan}, sort_keys=True) + "\n")
    env = XR.collect_env(ctx)
    env["transfer_threads"] = transfer_thread_arithmetic()
    env["cgroup_cpu_at_start"] = cgroup_cpu(ctx)
    (out / "env.json").write_text(json.dumps(env, indent=1, sort_keys=True) + "\n")
    gate = run_gate(ctx, plan, out) if with_gate else {"skipped": True, "invalid_paths": []}
    res, aborted = [], ""
    for i, b in enumerate(plan["boots"]):
        if aborted:
            res.append({"boot_id": b["boot_id"], "status": "NOT_RUN", "attempts": []})
            continue
        res.append(run_boot(ctx, b, out))
        if i + 1 == XS.EARLY_ABORT_BOOTS and all(XR.decode_death(r) for r in res):
            aborted = "EARLY_ABORT_DECODE_DEATH"
    (out / "RUN_DONE.json").write_text(json.dumps({"job": plan["job"], "plan_sha": L.sha(plan), "gate_invalid_paths": gate.get("invalid_paths"),
                                                   "aborted": aborted, "boots": res}, indent=1, sort_keys=True) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--py", default="/opt/sg312-venv/bin/python")
    r.add_argument("--variant-dir", required=True)
    r.add_argument("--cache-root", required=True)
    r.add_argument("--no-engine-tree", action="store_true")
    a = ap.parse_args(argv)
    plan = L.make_plan()
    if a.cmd == "plan":
        print(json.dumps({"plan_sha": L.sha(plan), "problems": L.plan_problems(plan), "boots": len(plan["boots"]),
                          "gate_boots": len(plan["gate"]), "time_model": L.time_model()}))
        return 0
    ctx = make_ctx(a.py, a.variant_dir, a.cache_root, engine_tree=not a.no_engine_tree)
    res = run_job(ctx, plan, a.out)
    rc = XR.exit_code(res)
    if rc:
        print("BOOT_FAILURES: " + ",".join(f"{b['boot_id']}={[x['status'] for x in b['attempts']]}" for b in res if b["status"] != "done"), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
