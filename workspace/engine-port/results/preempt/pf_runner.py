#!/usr/bin/env python3
"""Runner of the preemption-frequency + retraction-cost Job (PREREG_PREEMPT_FREQ rev1, audits r1+r2 applied, SEALED 2026-12-03; pf_job.sh gates it).

  pf_runner.py plan   [--stages S,..] [--configs C,..]
  pf_runner.py run    --out RAW --py PYTHON --variant-dir DIR --cache-root DIR --trace FILE [--stages ..] [--configs ..] [--lambda-sat X] [--no-engine-tree]

One SGLang unified server per boot (pf_spec.server_argv): chunked prefill, memory fraction and running-request cap at SGLang defaults, --enable-metrics.
Per boot: spawn through engine_tree.py (pristine tree) -> ready -> boot facts + checks -> warm-up (discarded) -> program steps:
  idle   no-load calibration of the auxiliary SLO (distinct random prompts, one request at a time)
  ladder arrival-rate rungs ascending until the second-half waiting-request trend is positive (pf_rules.saturation) -> LADDER_RESULT.json
  cell   one trace window (pf_trace) replayed at an absolute arrival rate for CELL_S, drained for at most DRAIN_S, then outstanding requests are aborted and counted
  rt_len forced-retraction passes of one input length (PREREG sec 7), switch SGLANG_TEST_RETRACT=1 set per boot
The client records every token chunk time (perf_counter_ns) and the cumulative meta_info.total_retractions; /metrics counters are scraped before and after each
cell / pass; the server log is kept whole and parsed at analysis time (pf_logparse).  Nothing here prints the environment.  All I/O objects are injectable.

Boot retry rule (PREREG sec 6 "실패 부팅 재시도 규칙", this harness's proposal): a boot attempt that ends BOOT_FAIL or DEAD before any measured cell / pass completed is redone
once on a fresh server (MAX_ATTEMPTS, MAX_REBOOTS_TOTAL Job-wide); an attempt that died after measured units keeps them and the boot is INCOMPLETE (no silent re-run:
the missing cells are listed); BOOT_INVALID (context / cuda graph / radix / clock check) is deterministic and never retried.
"""
from __future__ import annotations

import argparse
import gzip
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import pf_spec as S  # noqa: E402  (also puts xfer_time/ and scripts/costmodel on sys.path)
import pf_trace as T  # noqa: E402
import pf_rules as R  # noqa: E402
import pf_logparse as LP  # noqa: E402
import pf_analyze as PA  # noqa: E402
import xt_runner as XR  # noqa: E402
import xt_spec as XS  # noqa: E402

ENG = S.ENG
EXIT_OK, EXIT_SETUP, EXIT_BOOT_FAIL, EXIT_ABORT = 0, 2, 17, 19
_TOK = re.compile(rb'"completion_tokens"\s*:\s*(\d+)')
_RETR = re.compile(rb'"total_retractions"\s*:\s*(\d+)')
KEY_FILES = ("sglang/srt/managers/scheduler.py", "sglang/srt/managers/schedule_batch.py", "sglang/srt/managers/schedule_policy.py",
             "sglang/srt/mem_cache/memory_pool.py", "sglang/srt/mem_cache/mamba_radix_cache.py", "sglang/srt/mem_cache/radix_cache.py")
CLOCK_TOL_S = 20.0
META_KEEP = ("prompt_tokens", "completion_tokens", "cached_tokens", "e2e_latency", "total_retractions", "finish_reason", "queue_time")


class JobAbort(RuntimeError):
    def __init__(self, status, reason):
        super().__init__(f"{status}: {reason}")
        self.status, self.reason = status, reason


def dump(obj, path, indent=1):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=indent, sort_keys=True, default=str) + "\n")


def dump_gz_jsonl(rows, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, "wt") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, separators=(",", ":"), default=str) + "\n")


# ------------------------------------------------------------------ client ----------------------------------------------------------
def _tail_int(rx, payload: bytes):
    i = payload.rfind(b'"meta_info"')
    m = rx.search(payload, i) if i >= 0 else None
    return int(m.group(1)) if m else None


class PFClient(XR.HttpClient):
    """xt HttpClient + (a) POST/GET to any path, (b) a stream reader stamping every chunk on arrival; per chunk only two regexes on the meta_info tail (SGLang chunks
    carry cumulative text and output_ids, a full parse per chunk would cost more than the quantity measured); the final chunk is parsed once."""

    def post_path(self, port, path, body: dict, timeout=60.0):
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, r.read()[:300]
        finally:
            c.close()

    def stream_ts(self, port, body: dict, timeout=S.REQUEST_TIMEOUT_S, keep_ids=False) -> dict:
        b = dict(body)
        b["stream"] = True
        t0 = time.perf_counter_ns()
        out = {"t0_ns": t0, "chunks": [], "first_ns": None, "end_ns": None, "retr": None, "meta": None, "out_ids": None, "finish": None, "error": None}
        c = http.client.HTTPConnection(self.host, port, timeout=timeout)
        try:
            c.request("POST", "/generate", json.dumps(b), {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise RuntimeError(f"POST /generate(stream) -> {r.status}: {r.read()[:200]!r}")
            last = None
            for line in r:
                t = time.perf_counter_ns()
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                n = _tail_int(_TOK, payload)
                rt = _tail_int(_RETR, payload)
                if rt is not None:
                    out["retr"] = rt
                if out["first_ns"] is None:
                    out["first_ns"] = t
                out["chunks"].append((t, -1 if n is None else n))
                last = payload
            out["end_ns"] = time.perf_counter_ns()
            if last is None:
                raise RuntimeError("empty stream")
            obj = json.loads(last)
            if "error" in obj:
                out["error"] = f"stream error: {str(obj['error'])[:200]}"
            mi = obj.get("meta_info") or {}
            out["meta"] = {k: mi.get(k) for k in META_KEEP if k in mi}
            if mi.get("total_retractions") is not None:
                out["retr"] = int(mi["total_retractions"])
            fr = mi.get("finish_reason")
            out["finish"] = (fr or {}).get("type") if isinstance(fr, dict) else fr
            if keep_ids:
                out["out_ids"] = list(obj.get("output_ids") or [])
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            out["end_ns"] = time.perf_counter_ns()
        finally:
            c.close()
        return out


class PFCtx(XR.Ctx):
    """xt Ctx with a client that stamps chunks, a PF-specific engine-tree switch, perf/wall clocks."""

    def __init__(self, *a, now_ns=time.perf_counter_ns, wall=time.time, **kw):
        kw.setdefault("client", PFClient())
        super().__init__(*a, **kw)
        self.now_ns, self.wall = now_ns, wall

    def _spawn(self, name, argv, env, log_path, stamp_path):
        cmd = [self.py] + argv
        if self.engine_tree:
            env = dict(env)
            env.update({"PDMUX_ENGINE_TREE": self.base_env.get("PDMUX_PREEMPT_ENGINE_TREE", "pristine"), "PDMUX_PROJECT_ROOT": self.project_root,
                        "PDMUX_ROOT": self.base_env.get("PDMUX_OPT", "/opt/pdmux")})
            cmd = ["python3", "-I", "-S", str(ENG / "scripts" / "vessl" / "engine_tree.py"), "boot", "--stamp", str(stamp_path), "--"] + cmd
        return XR.ProcessServer(name, cmd, env, log_path)


def wall_ref(ctx) -> dict:
    return {"perf_ns": ctx.now_ns(), "wall_s": ctx.wall()}


# ------------------------------------------------------------------ substrate -------------------------------------------------------
SMI_Q = "index,uuid,name,driver_version,clocks.sm,clocks.max.sm,power.draw,power.limit,power.max_limit,temperature.gpu,clocks_throttle_reasons.active"


def smi_snapshot(ctx) -> dict:
    rc, out = ctx.run_cmd(["nvidia-smi", f"--query-gpu={SMI_Q}", "--format=csv,noheader"])
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rc": rc, "rows": out.strip().splitlines()}


def collect_substrate(ctx, out: Path) -> dict:
    """Engine package versions, GPU identity / driver, clock and power limits (VESSL cannot lock clocks: recorded, never set), host."""
    env = XR.collect_env(ctx)
    rc, q = ctx.run_cmd(["nvidia-smi", "-q", "-d", "POWER,CLOCK,PERFORMANCE"], timeout=60)
    (Path(out) / "nvidia_smi_q.txt").write_text(q if isinstance(q, str) else str(q))
    env.update({"hostname": socket.gethostname(), "smi": smi_snapshot(ctx), "smi_q_rc": rc})
    return env


def fingerprint_from_stamp(stamp: dict) -> dict:
    """Engine fingerprint: the engine_tree stamp (manifest sha) + sha256 of the key files read from the stamped root (absent files -> None)."""
    import hashlib
    root = stamp.get("engine_tree_root")
    keys = {}
    for rel in KEY_FILES:
        p = Path(root) / rel if root else None
        keys[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p is not None and p.is_file() else None
    return {"engine_tree": stamp.get("engine_tree"), "manifest_sha256": stamp.get("engine_tree_manifest_sha256"), "root": root, "key_files": keys}


# ------------------------------------------------------------------ server ----------------------------------------------------------
_FACTS_EXTRA = {"chunked_prefill_size": re.compile(r"chunked_prefill_size=(-?\d+)"), "page_size": re.compile(r"page_size=(\d+)"),
                "max_prefill_tokens": re.compile(r"max_prefill_tokens=(\d+)")}


def boot_facts(text: str) -> dict:
    f = XR.parse_boot_log(text)
    for k, rx in _FACTS_EXTRA.items():
        m = rx.findall(text)
        if m:
            f[k] = int(m[-1])
    f["server_args"] = LP.server_args_line(text)
    f["cuda_graph_captured"] = "Capture cuda graph end" in text
    f["disable_radix_cache"] = LP.server_args_flag(f["server_args"], "disable_radix_cache")
    return f


def check_facts(boot: dict, f: dict) -> list:
    """Boot validity (deterministic problems -> BOOT_INVALID).  A fact the log does not show is recorded as unknown and does not fail the boot, except the ones that
    the registered conditions need (ready, pool size, context_len, decode cuda graph; radix flag when the dump shows it)."""
    bad = []
    if not f.get("ready"):
        bad.append("ready line missing")
    if f.get("max_total_num_tokens") is None:
        bad.append("max_total_num_tokens not in the boot log (pool size unknown)")
    if f.get("context_len") is None:
        bad.append("context_len not in the boot log (audit r1 m6: the registered 131,072 / zero-exclusion claim is unverified)")
    elif f["context_len"] != S.CONTEXT_LEN:
        bad.append(f"context_len {f['context_len']} != registered {S.CONTEXT_LEN} (the exclusion share would be wrong)")
    if not f.get("cuda_graph_captured"):
        bad.append("decode cuda graph was not captured (operating point is cudagraph ON)")
    dr = f.get("disable_radix_cache")
    if dr is not None and (dr == "True") == bool(boot["radix"]):
        bad.append(f"server_args disable_radix_cache={dr} contradicts radix={boot['radix']}")
    c = S.CAPSEP_CONFIGS.get(boot.get("config"))
    if c is not None:                                   # PREREG_PREEMPT_CAPSEP rev0: the treatment (cap) and the pinned Mamba pool must be realized, else the boot is not that arm
        if dr != "True":
            bad.append(f"capsep: server_args disable_radix_cache={dr} (radix OFF required, the dump must show it)")
        if f.get("max_mamba_cache_size") != S.CAPSEP_SLOTS:
            bad.append(f"capsep: max_mamba_cache_size {f.get('max_mamba_cache_size')} != pinned {S.CAPSEP_SLOTS}")
        if f.get("max_running_requests") != c["expect_cap"]:
            bad.append(f"capsep: max_running_requests {f.get('max_running_requests')} != {c['expect_cap']} of arm {boot['config']}")
    return bad


def log_clock_offset(log_text: str, wall_now: float):
    """wall_now - (stamp of the last stats line read as UTC); None when no stamped line."""
    st = LP.parse_stats(log_text)["rows"]
    return None if not st else wall_now - st[-1]["t"]


def scrape(ctx) -> dict:
    try:
        text = ctx.client.get(S.PORT, "/metrics")
        return {"t_ns": ctx.now_ns(), "wall_s": ctx.wall(), "metrics": LP.parse_metrics(text), "error": None}
    except Exception as e:  # noqa: BLE001
        return {"t_ns": ctx.now_ns(), "wall_s": ctx.wall(), "metrics": {}, "error": f"{type(e).__name__}: {str(e)[:160]}"}


def flush_cache(ctx) -> dict:
    """POST /flush_cache, retried: SGLang answers 400 while any request is pending or the scheduler is not idle (http_server.py:720-733, scheduler.py:3089), e.g. right after
    a drain abort.  Up to S.FLUSH_TRIES calls, S.FLUSH_WAIT_S apart, each with an S.FLUSH_TIMEOUT_S HTTP timeout; `ok` = the last call answered 200 (audit r1 M4: a failed flush
    makes the cell / pass INVALID in the analysis, never silently valid)."""
    res = {"status": None, "ok": False, "tries": 0}
    for k in range(S.FLUSH_TRIES):
        res["tries"] = k + 1
        try:
            st, _ = ctx.client.post_path(S.PORT, "/flush_cache", {}, timeout=S.FLUSH_TIMEOUT_S)
            res.update(status=st, ok=(st == 200))
            res.pop("error", None)
        except Exception as e:  # noqa: BLE001
            res.update(status=None, ok=False, error=f"{type(e).__name__}: {str(e)[:160]}")
        if res["ok"]:
            break
        if k + 1 < S.FLUSH_TRIES:
            ctx.sleep(S.FLUSH_WAIT_S)
    return res


# ------------------------------------------------------------------ requests --------------------------------------------------------
def request_record(req: dict, rid: str, d: dict, t_sched_ns=None) -> dict:
    t0 = d["t0_ns"]
    ch = d["chunks"]
    n_last = max([n for _, n in ch], default=0)
    rec = {"request_id": req["request_id"], "rid": rid, "input_len": req["input_len"], "output_len": req["output_len"], "arrival_s": req.get("arrival_s"),
           "t_send_ns": t0, "t_sched_ns": t_sched_ns, "t_first_ns": d["first_ns"], "t_end_ns": d["end_ns"], "n_tokens": n_last,
           "total_retractions": d["retr"], "finish": d["finish"], "error": d["error"], "meta": d["meta"],
           "chunks_ms": [[round((t - t0) / 1e6, 3), n] for t, n in ch]}
    if d.get("out_ids") is not None:
        rec["out_ids"] = d["out_ids"]
    return rec


def stream_request(ctx, req: dict, rid: str, keep_ids=False, t_sched_ns=None) -> dict:
    body = {"input_ids": req["input_ids"], "sampling_params": req["sampling_params"], "rid": rid}
    d = ctx.client.stream_ts(S.PORT, body, keep_ids=keep_ids)
    return request_record(req, rid, d, t_sched_ns)


def replay(ctx, reqs: list, tag: str, cell_s: float, drain_s: float) -> dict:
    """Send `reqs` at their arrival_s (one thread each), wait until cell_s + drain_s, abort what is still outstanding.  -> {"records", "aborted", "t_start_ns", "wall_ref"}"""
    wr = wall_ref(ctx)
    t0 = wr["perf_ns"]
    recs, threads = [None] * len(reqs), []

    def go(i, q, t_sched):
        recs[i] = stream_request(ctx, q, f"{tag}.{q['request_id']}", False, t_sched)
    for i, q in enumerate(reqs):
        due = t0 + int(q["arrival_s"] * 1e9)
        while True:
            left = due - ctx.now_ns()
            if left <= 0:
                break
            ctx.sleep(min(0.05, left / 1e9))
        th = threading.Thread(target=go, args=(i, q, due), daemon=True)
        th.start()
        threads.append(th)
    deadline = t0 + int((cell_s + drain_s) * 1e9)
    for th in threads:
        left = (deadline - ctx.now_ns()) / 1e9
        th.join(timeout=max(0.0, left))
    outstanding = [i for i, th in enumerate(threads) if th.is_alive()]
    if outstanding:
        try:
            ctx.client.post_path(S.PORT, "/abort_request", {"rid": "", "abort_all": True})
        except Exception:  # noqa: BLE001
            pass
        for i in outstanding:
            threads[i].join(timeout=60.0)
    still = [i for i in outstanding if threads[i].is_alive()]
    records = []
    for i, q in enumerate(reqs):
        r = recs[i]
        if r is None:
            r = {"request_id": q["request_id"], "rid": f"{tag}.{q['request_id']}", "input_len": q["input_len"], "output_len": q["output_len"], "arrival_s": q["arrival_s"],
                 "t_send_ns": None, "t_first_ns": None, "t_end_ns": None, "n_tokens": 0, "total_retractions": None, "finish": None,
                 "error": "NO_RESULT (thread still alive after abort)", "meta": None, "chunks_ms": []}
        if i in outstanding:
            r["aborted_at_drain"] = True
        records.append(r)
    return {"records": records, "aborted": len(outstanding), "unjoined": len(still), "t_start_ns": t0, "wall_ref": wr}


# ------------------------------------------------------------------ boot steps -------------------------------------------------------
def warm_step(ctx, boot, bdir: Path) -> dict:
    """Discarded warm-up: 3 x 1k, 1 x 16k, output 32 tokens, one request at a time (cuda graph / kernel compile); then the clock pair check."""
    recs = []
    for k, L in enumerate((1024, 1024, 1024, 16384)):
        q = {"request_id": f"warm{k}", "input_len": L, "output_len": 32, "input_ids": T.rt_prompt(L, k, "warm"),
             "sampling_params": {"temperature": 0, "max_new_tokens": 32, "ignore_eos": True}}
        recs.append(stream_request(ctx, q, f"{boot['boot_id']}.warm{k}"))
    bad = [r["request_id"] for r in recs if r["error"] or r["n_tokens"] != 32]
    off = log_clock_offset(Path(bdir / "server.log").read_text(errors="replace"), ctx.wall()) if (bdir / "server.log").exists() else None
    res = {"n": len(recs), "bad": bad, "clock_offset_s": off}
    if bad:
        res["status"] = "WARM_FAIL"
    elif off is not None and abs(off) > CLOCK_TOL_S:
        res["status"] = "CLOCK_MISMATCH"
    else:
        res["status"] = "OK"
    dump(res, bdir / "warm.json")
    return res


def idle_step(ctx, boot, bdir: Path) -> dict:
    """No-load calibration of the auxiliary SLO: per length IDLE_REPS requests with distinct random prompts (no cache hit), one at a time, 64 output tokens."""
    out = {}
    for L in S.IDLE_LENGTHS:
        ttft, steps, errs = [], [], 0
        for k in range(S.IDLE_REPS[L]):
            q = {"request_id": f"idle{L}_{k}", "input_len": L, "output_len": S.IDLE_OUT, "input_ids": T.rt_prompt(L, k, f"idle{boot['boot_id']}"),
                 "sampling_params": {"temperature": 0, "max_new_tokens": S.IDLE_OUT, "ignore_eos": True}}
            r = stream_request(ctx, q, f"{boot['boot_id']}.{q['request_id']}")
            if r["error"] or r["t_first_ns"] is None or r["n_tokens"] != S.IDLE_OUT:
                errs += 1
                continue
            ttft.append((r["t_first_ns"] - r["t_send_ns"]) / 1e9)
            steps.extend(PA.itl_values(r))
        out[str(L)] = {"ttft_s": ttft, "step_s": steps, "n_err": errs}
    dump(out, bdir / "idle.json")
    return out


def _cell_dir(bdir: Path, cell_id: str) -> Path:
    return bdir / "cells" / cell_id


def run_cell(ctx, boot, bdir: Path, cell_id: str, seed: int, rate: float, frac, trace, store_cache: dict, cell_s=None, drain_s=None) -> dict:
    """One trace window at an absolute arrival rate.  Writes cells/<cell_id>/{cell.json, requests.jsonl.gz}; the server log is parsed at analysis time."""
    cell_s = S.CELL_S if cell_s is None else cell_s
    drain_s = S.DRAIN_S if drain_s is None else drain_s
    rows, stats = trace
    win = T.select_window(rows, seed, rate, stats, cell_s)
    store = store_cache.setdefault(seed, T.BlockStore(T.token_seed_for(seed)))
    reqs = T.build_requests(win, store)
    fl = flush_cache(ctx)
    ctx.sleep(2.0)
    logp = bdir / "server.log"
    log0 = logp.stat().st_size if logp.exists() else 0
    s0, smi0 = scrape(ctx), smi_snapshot(ctx)
    rp = replay(ctx, reqs, f"{boot['boot_id']}.{cell_id}", cell_s, drain_s)
    ctx.sleep(1.0)
    s1, smi1 = scrape(ctx), smi_snapshot(ctx)
    log1 = logp.stat().st_size if logp.exists() else 0
    cd = _cell_dir(bdir, cell_id)
    dump_gz_jsonl(rp["records"], cd / "requests.jsonl.gz")
    meta = {"cell_id": cell_id, "boot_id": boot["boot_id"], "config": boot["config"], "stage": boot["stage"], "seed": seed, "frac": frac, "rate": rate, "cell_s": cell_s,
            "drain_s": drain_s, "trace_hash": win["trace_hash"], "n_requests": len(reqs), "excluded": win["excluded"], "realized_rate": win["realized_rate"],
            "scale": win["scale"], "window_start_ms": win["window_start_ms"], "window_end_ms": win["window_end_ms"], "wall_ref": rp["wall_ref"],
            "t_load_start_wall": rp["wall_ref"]["wall_s"], "aborted_at_drain": rp["aborted"], "unjoined": rp["unjoined"], "flush": fl,
            "metrics0": s0, "metrics1": s1, "smi0": smi0, "smi1": smi1, "log_bytes": [log0, log1], "server_alive": None}
    dump(meta, cd / "cell.json")
    return meta


def ladder_step(ctx, boot, bdir: Path, trace, store_cache, servers, out: Path, cell_s=None, drain_s=None) -> dict:
    """Ascending rungs; the saturation rule is evaluated after each rung from the cell's server-log stats lines; stops at the first saturated rung."""
    cell_s = S.LADDER_CELL_S if cell_s is None else cell_s
    rungs = []
    for k, rate in enumerate(S.ladder_rates()):
        cell_id = f"ladder_r{k:02d}"
        meta = run_cell(ctx, boot, bdir, cell_id, S.LADDER_SEED, rate, None, trace, store_cache, cell_s, drain_s)
        text = (bdir / "server.log").read_text(errors="replace")
        st = LP.parse_stats(text)["rows"]
        t0 = meta["t_load_start_wall"]
        pts = [(r["t"] - t0, r["queue"]) for r in st if r["queue"] is not None and 0 <= r["t"] - t0 < cell_s]
        sat = R.saturation([p[0] for p in pts], [p[1] for p in pts], cell_s)
        rungs.append({"rate": rate, "cell_id": cell_id, "n_stat_lines": len(pts), "saturation": sat, "realized_rate": meta["realized_rate"]})
        alive = all(s.alive() for s in servers)
        if not alive or sat["saturated"] or sat["status"] == "NO_DATA":
            break
    res = {**R.first_saturated(rungs), "job_name": ctx.base_env.get("PDMUX_JOB_NAME"), "boot_id": boot["boot_id"], "rungs": rungs, "grid": S.ladder_rates(), "rule": "second-half waiting-count slope, moving-block bootstrap 95 % lower bound > 0"}
    dump(res, out / "LADDER_RESULT.json")
    dump(res, bdir / "ladder.json")
    return res


def rt_step(ctx, boot, bdir: Path, L: int, interval, pool_tokens: int, passes=None) -> dict:
    """Forced-retraction (or control) passes of one length: conc concurrent requests, output 512, same prompt bundle in every pass (warm pass discarded in analysis)."""
    conc = S.concurrency_for(L, pool_tokens)
    if conc == 0:
        res = {"L": L, "skipped": "DOES_NOT_FIT", "pool_tokens": pool_tokens}
        dump(res, bdir / "rt" / f"L{L}.json")
        return res
    plan = passes or [("warm", i) for i in range(S.RT_PASSES["warm"])] + [("meas", i) for i in range(S.RT_PASSES["meas"])]
    out = {"L": L, "conc": conc, "conc_fallback": conc != S.RT_CONC, "interval": interval, "pool_tokens": pool_tokens, "passes": []}
    for kind, k in plan:
        # rev1 decision 2 (2026-12-03): flush before EVERY pass so radix ON passes start cold (same prompt bundle per pass)
        fl = flush_cache(ctx)
        ctx.sleep(2.0)
        s0 = scrape(ctx)
        wr = wall_ref(ctx)
        bar = threading.Barrier(conc)
        recs = [None] * conc

        def go(i):
            q = {"request_id": f"rt{L}_{i}", "input_len": L, "output_len": S.RT_OUT, "input_ids": T.rt_prompt(L, i),
                 "sampling_params": {"temperature": 0, "max_new_tokens": S.RT_OUT, "ignore_eos": True}}
            try:
                bar.wait(timeout=30)
            except threading.BrokenBarrierError:
                pass
            recs[i] = stream_request(ctx, q, f"{boot['boot_id']}.L{L}.{kind}{k}.{i}", keep_ids=True)
        ths = [threading.Thread(target=go, args=(i,), daemon=True) for i in range(conc)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(timeout=S.REQUEST_TIMEOUT_S * 2)
        s1 = scrape(ctx)
        recs = [r or {"request_id": f"rt{L}_{i}", "error": "NO_RESULT", "chunks_ms": [], "n_tokens": 0, "total_retractions": None} for i, r in enumerate(recs)]
        out["passes"].append({"kind": kind, "k": k, "flush": fl, "wall_ref": wr, "metrics0": s0, "metrics1": s1, "n_err": sum(1 for r in recs if r.get("error")),
                              "bad": all(r.get("error") for r in recs)})
        dump_gz_jsonl(recs, bdir / "rt" / f"L{L}_{kind}{k}.jsonl.gz")
        if all(r.get("error") for r in recs):
            break
    dump(out, bdir / "rt" / f"L{L}.json")
    return out


# ------------------------------------------------------------------ boot --------------------------------------------------------------
def run_boot_attempt(ctx, boot, out: Path, attempt: int, job: dict) -> dict:
    bdir = Path(out) / "boots" / f"{boot['boot_id']}.attempt{attempt}"
    bdir.mkdir(parents=True, exist_ok=True)
    result = {"boot_id": boot["boot_id"], "attempt": attempt, "status": "OK", "reason": "", "units": [], "n_measured": 0}
    srv = None
    clk = []
    try:
        root = f"{ctx.cache_root}/{boot['boot_id']}.a{attempt}"
        env = S.server_env(ctx.base_env, root, boot["retract_interval"])
        argv = S.server_argv(boot["model"], boot["radix"], ctx.variant_dir, S.extra_server_args(boot["config"]))
        srv = ctx.spawn("server", argv, env, bdir / "server.log", bdir / "engine_tree_server.json")
        clk.append({"at": "boot_start", **smi_snapshot(ctx)})
        why = XR.wait_ready(ctx, [srv])
        text = (bdir / "server.log").read_text(errors="replace")
        facts = boot_facts(text)
        stamp = json.loads((bdir / "engine_tree_server.json").read_text()) if (bdir / "engine_tree_server.json").exists() else {}
        dump({"boot_id": boot["boot_id"], "attempt": attempt, "config": boot["config"], "stage": boot["stage"], "part": boot.get("part"), "model": boot["model"], "radix": boot["radix"],
              "retract_interval": boot["retract_interval"], "argv": argv, "env_forced": {k: env.get(k) for k in S.FORCE_ENV_NAMES if k in env},
              "env_log": {k: env.get(k) for k in S.LOG_ENV}, "facts": facts, "fingerprint": fingerprint_from_stamp(stamp), "ready_reason": why or "READY"},
             bdir / "boot.json")
        if why:
            result.update(status="BOOT_FAIL", reason=why, log_tail=srv.log_tail())
            return result
        bad = check_facts(boot, facts)
        if bad:
            result.update(status="BOOT_INVALID", reason="; ".join(bad))
            return result
        clk.append({"at": "ready", **smi_snapshot(ctx)})
        w = warm_step(ctx, boot, bdir)
        if w["status"] != "OK":
            result.update(status="BOOT_INVALID" if w["status"] == "CLOCK_MISMATCH" else "BOOT_FAIL", reason=w["status"], log_tail=srv.log_tail())
            return result
        store_cache = {}
        for step in boot["program"]:
            k = step["kind"]
            if not srv.alive():
                result.update(status="DEAD", reason=f"server dead before step {step}", log_tail=srv.log_tail())
                return result
            if k == "warm":
                continue
            if k == "idle":
                idle_step(ctx, boot, bdir)
            elif k == "ladder":
                lr = ladder_step(ctx, boot, bdir, job["trace"], store_cache, [srv], job["out"])
                result["units"].append({"unit": "ladder", "status": lr["status"], "lambda_sat": lr.get("lambda_sat")})
                result["n_measured"] += len(lr["rungs"])
            elif k == "cell":
                rate = job["rates"][step["frac"]]
                cid = f"f{step['frac']}_s{step['seed']}"
                meta = run_cell(ctx, boot, bdir, cid, step["seed"], rate, step["frac"], job["trace"], store_cache)
                result["units"].append({"unit": cid, "rate": rate, "n_requests": meta["n_requests"], "aborted_at_drain": meta["aborted_at_drain"]})
                result["n_measured"] += 1
            elif k == "rt_len":
                if boot.get("lengths") and step["L"] not in boot["lengths"]:
                    continue
                rr = rt_step(ctx, boot, bdir, step["L"], boot["retract_interval"], facts["max_total_num_tokens"])
                result["units"].append({"unit": f"L{step['L']}", "skipped": rr.get("skipped"), "conc": rr.get("conc")})
                result["n_measured"] += 0 if rr.get("skipped") else 1
            if not srv.alive():
                result.update(status="DEAD", reason=f"server died during {k}", log_tail=srv.log_tail())
                return result
        clk.append({"at": "end", **smi_snapshot(ctx)})
        return result
    except JobAbort:
        raise
    except Exception as e:  # noqa: BLE001
        result.update(status="ERROR", reason=f"{type(e).__name__}: {str(e)[:300]}")
        return result
    finally:
        if srv is not None:
            srv.stop()
        dump(clk, bdir / "clk_snapshots.json")
        dump(result, bdir / "result.json")


def run_boot(ctx, boot, out: Path, job: dict) -> dict:
    log = []
    for k in range(S.MAX_ATTEMPTS):
        r = run_boot_attempt(ctx, boot, out, k, job)
        log.append({"attempt": k, "status": r["status"], "reason": r["reason"], "n_measured": r["n_measured"], "units": r["units"]})
        if r["status"] == "OK":
            return {"boot_id": boot["boot_id"], "status": "done", "attempts": log}
        retry = r["status"] in ("BOOT_FAIL", "DEAD") and r["n_measured"] == 0 and job["reboots"] < S.MAX_REBOOTS_TOTAL
        if not retry:
            break
        job["reboots"] += 1
    kept = any(a["n_measured"] for a in log)
    return {"boot_id": boot["boot_id"], "status": "INCOMPLETE" if kept else "FAILED", "attempts": log}


# ------------------------------------------------------------------ job ---------------------------------------------------------------
def followup_boots(plan_boots, results: dict, out: Path, deferred: dict | None = None) -> list:
    """INTERVAL 128 boots for (radix, length) pairs whose INTERVAL-64 forced boots had overlapping re-admission windows (PREREG sec 7, 'if short -> 128').
    Audit r1 M6 (main-session decision 2026-12-03): only the lengths S.FOLLOWUP_LENGTHS run inside the Job (the Job 1 cap counts exactly those); a tripped length outside them
    is NOT run and is recorded in `deferred` {radix: [L, ..]} ("follow-up needed", separate-Job candidate)."""
    extra = []
    for cfg, radix in (("n_on", "on"), ("n_off", "off")):
        forced = [b for b in plan_boots if b["stage"] == "retract" and b["config"] == cfg and b["retract_interval"] == S.RT_INTERVALS[0]]
        if not forced or any(results.get(b["boot_id"], {}).get("status") != "done" for b in forced):
            continue
        dirs = [Path(out) / "boots" / f"{b['boot_id']}.attempt{results[b['boot_id']]['attempts'][-1]['attempt']}" for b in forced]
        lens = PA.rt_followup_lengths(dirs)
        if not lens:
            continue
        run_l = [L for L in lens if L in S.FOLLOWUP_LENGTHS]
        if deferred is not None and [L for L in lens if L not in S.FOLLOWUP_LENGTHS]:
            deferred[radix] = sorted(L for L in lens if L not in S.FOLLOWUP_LENGTHS)
        if not run_l:
            continue
        for i in range(S.RT_BOOTS_PER_RADIX):
            extra.append({"boot_id": f"PF_rt_{radix}_i{S.RT_INTERVALS[1]}_{i}", "stage": "retract", "config": cfg, "idx": 10 + i, "pos": -1, "model": "nano",
                          "radix": radix == "on", "retract_interval": S.RT_INTERVALS[1], "role": "followup", "lengths": sorted(run_l),
                          "program": [{"kind": "warm"}] + [{"kind": "rt_len", "L": L, "interval": S.RT_INTERVALS[1]} for L in sorted(run_l)]})
    return extra


def run_job(ctx, plan, out, trace, lambda_sat=None, lambda_source=None, stages=None, configs=None, lambda_provenance=None, parts=None) -> list:
    """`plan` = the FULL plan (pf_spec.make_plan); stages / configs select the boots that run in this Job.
    Audit r1 M2: a lambda_sat handed in from outside is accepted only when (a) it is an element of the registered ladder (S.ladder_rates()), (b) `lambda_provenance`
    (pf_lambda.py: Job 2 LADDER_RESULT.json status OK, its sha256, the Job name) is given, and (c) no ladder stage runs in this same Job."""
    problems = S.plan_problems(plan)
    if problems:
        raise JobAbort("ABORT_PLAN", str(problems))
    bad = S.selection_problems(stages or list(S.DEFAULT_STAGES), configs or list(S.CONFIGS), parts)
    if bad:
        raise JobAbort("ABORT_SELECTION", str(bad))
    out = Path(out)
    if (out / "boots").exists() and any((out / "boots").iterdir()):
        raise JobAbort("ABORT_RAW_NOT_EMPTY", "raw directory already has boots (a Job never resumes or pools)")
    sel = S.select(plan, stages, configs, parts)
    boots = list(sel["boots"])
    if lambda_sat is not None:
        if not S.lambda_in_grid(lambda_sat):
            raise JobAbort("ABORT_LAMBDA", f"lambda_sat {lambda_sat} is not an element of the registered ladder {S.ladder_rates()}")
        pv = lambda_provenance or {}
        if pv.get("status") != "OK" or not pv.get("sha256") or not pv.get("job_name") or not S.lambda_in_grid(pv.get("lambda_sat")) or abs(float(pv["lambda_sat"]) - float(lambda_sat)) > 1e-9:
            raise JobAbort("ABORT_LAMBDA", "lambda_sat without a matching Job 2 LADDER_RESULT provenance (status OK, sha256, job name, same value)")
        if any(b["stage"] == "ladder" for b in boots):
            raise JobAbort("ABORT_LAMBDA", "a given lambda_sat and a ladder stage in the same Job")
    out.mkdir(parents=True, exist_ok=True)
    dump({"plan_sha": S.sha(plan), "selection": sel["selection"], "boots": [b["boot_id"] for b in boots]}, out / "plan.json")
    dump(collect_substrate(ctx, out), out / "env.json")
    job = {"trace": trace, "out": out, "rates": {}, "reboots": 0}
    if lambda_sat is not None:
        job["rates"] = S.freq_rates(lambda_sat)
        dump({"lambda_sat": lambda_sat, "source": lambda_source or "env", "provenance": lambda_provenance, "rates": {str(k): v for k, v in job["rates"].items()}}, out / "LAMBDA_SAT_GIVEN.json")
    res, results, followups_done, deferred = [], {}, False, {}
    queue = list(boots)
    while queue:
        b = queue.pop(0)
        if b["stage"] in ("freq", "capsep") and not job["rates"]:
            res.append({"boot_id": b["boot_id"], "status": "NOT_RUN", "attempts": [], "reason": "no lambda_sat (ladder not OK and none given)"})
            continue
        if b["stage"] in ("freq", "capsep"):
            for s_ in SEEDS_OF(b):
                for f in S.FRACS:
                    if not T.window_fits(s_, job["rates"][f], trace[1]):
                        raise JobAbort("ABORT_WINDOW", f"{b['boot_id']}: window of seed {s_} at {job['rates'][f]} req/s runs past the trace")
        r = run_boot(ctx, b, out, job)
        res.append(r)
        results[b["boot_id"]] = r
        if b["stage"] == "ladder":
            lr = json.loads((out / "LADDER_RESULT.json").read_text()) if (out / "LADDER_RESULT.json").exists() else {"status": "NO_RESULT"}
            if lr.get("status") == "OK" and lambda_sat is None:
                job["rates"] = S.freq_rates(lr["lambda_sat"])
        if b["stage"] == "retract" and not followups_done and not any(x["stage"] == "retract" for x in queue):
            followups_done = True
            queue = followup_boots(boots, results, out, deferred) + queue
    dump({"job": plan["job"], "plan_sha": S.sha(plan), "selection": sel["selection"], "boots": res, "reboots": job["reboots"], "followup_needed_not_run": deferred,
          "lambda_sat": ({"source": lambda_source or "env", "value": lambda_sat} if lambda_sat is not None else None)}, out / "RUN_DONE.json")
    return res


def SEEDS_OF(b):
    return sorted({s["seed"] for s in b["program"] if s["kind"] == "cell"})


def exit_code(res) -> int:
    return EXIT_BOOT_FAIL if any(r["status"] != "done" for r in res) else 0


def _split(v):
    return [x for x in (v or "").split(",") if x] or None


def load_trace_arg(path):
    rows = T.load_trace(path)
    sp = T.spread(rows)
    return sp, T.trace_stats(sp)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("plan", "run"):
        p = sub.add_parser(n)
        p.add_argument("--stages")
        p.add_argument("--configs")
        p.add_argument("--parts", help="capsep part (A or B; PREREG_PREEMPT_CAPSEP rev0)")
    p = sub.choices["run"]
    p.add_argument("--out", required=True)
    p.add_argument("--py", required=True)
    p.add_argument("--variant-dir", default="/nonexistent")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--lambda-sat", type=float)
    p.add_argument("--lambda-provenance", help="JSON written by pf_lambda.py resolve (Job 2 LADDER_RESULT.json status/sha256/job name); required with --lambda-sat")
    p.add_argument("--no-engine-tree", action="store_true")
    a = ap.parse_args(argv)
    plan = S.make_plan()
    stages, configs, parts = _split(a.stages), _split(a.configs), _split(a.parts)
    if a.cmd == "plan":
        bad = S.selection_problems(stages or list(S.DEFAULT_STAGES), configs or list(S.CONFIGS), parts)
        print(json.dumps({"plan_sha": S.sha(plan), "problems": S.plan_problems(plan) + bad, "boots": len(S.select(plan, stages, configs, parts)["boots"]),
                          "time_model": S.time_model(plan, stages, configs, parts)}))
        return 0
    bad = S.selection_problems(stages or list(S.DEFAULT_STAGES), configs or list(S.CONFIGS), parts)
    if bad:
        print(f"ABORT_SELECTION: {bad}", file=sys.stderr)
        return EXIT_SETUP
    st_eff = stages or list(S.DEFAULT_STAGES)
    if ("freq" in st_eff or "capsep" in st_eff) and "ladder" not in st_eff and a.lambda_sat is None:
        print("ABORT_SELECTION: stage freq without ladder needs --lambda-sat (absolute rates from the ladder Job)", file=sys.stderr)
        return EXIT_SETUP
    try:
        trace = load_trace_arg(a.trace)
    except (T.TraceError, OSError) as e:
        print(f"ABORT_TRACE: {e}", file=sys.stderr)
        return EXIT_ABORT
    prov = None
    if a.lambda_sat is not None:
        try:
            prov = json.loads(Path(a.lambda_provenance).read_text()) if a.lambda_provenance else None
        except (OSError, ValueError):
            prov = None
    ctx = PFCtx(a.py, a.variant_dir, a.cache_root, engine_tree=not a.no_engine_tree)
    try:
        res = run_job(ctx, plan, a.out, trace, a.lambda_sat, f"job2:{(prov or {}).get('job_name')}" if prov else "arg", stages, configs, lambda_provenance=prov, parts=parts)
    except JobAbort as e:
        print(f"{e.status}: {e.reason}", file=sys.stderr)
        dump({"status": e.status, "reason": e.reason}, Path(a.out) / "JOB_ABORTED.json")
        return EXIT_ABORT
    return exit_code(res)


if __name__ == "__main__":
    sys.exit(main())
