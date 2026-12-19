#!/usr/bin/env python3
"""Runner (collection side) of the cost-formula-protection GPU gate Job, PREREG_COSTGATE_GATE rev1.1 (sealed 2026-12-19, CG_HARNESS_SHA256); cg_job.sh gates it.

  cg_runner.py plan      [--json]
  cg_runner.py preflight --trace FILE [--print-registry]
  cg_runner.py seal-check
  cg_runner.py pb-sha                      (prints cg_spec.EXPECT_PB_SHA256: the single source cg_job.sh reads)
  cg_runner.py check-sidecar FILE          (rc 0 when the install sidecar's preempt_pb_sha256= equals cg_spec.EXPECT_PB_SHA256)
  cg_runner.py run --out RAW --py PYTHON --cache-root DIR --trace FILE [--resume-from DIR] [--boots ID,ID,..]

One Job = 23 boots in the order of cg_spec.make_plan (closed cells C1-C4, M1, M0, L, then the R windows with the A/B 'off' boot next to its 'on' window).  Every boot is a FRESH server (env only differs).
Per boot: spawn (patched tree installed in place; PDMUX_* of the Job env stripped, only the boot's own PDMUX_PREEMPT_* + config + log path) -> ready -> boot facts / validity -> warm-up (pf_runner.warm_step, discarded)
-> mode check from the SERVER's own boot event (not from the env we set) -> the boot's cells -> stop.
A CELL is the unit of completion: its directory cells/<boot>/<cell>/ holds requests.jsonl.gz (EVERY request: per-chunk client receive time + cumulative token count, decoders included), cell.json, SHA256SUMS and,
last, DONE.  A cell that did not finish gets FAILED instead and is redone on the next run; a cell with a verified DONE is never redone (a rerun in the same raw dir, or --resume-from an earlier Job's raw dir:
verified cells are carried over together with EVERY boot directory of the origin, every failed / unverified cell directory and the origin's RUN_DONE / PLAN / substrate files, after the origin's plan_sha, harness
seal digest and engine module sha were compared: a re-run never erases a failure; Q9 / Q12 FAIL are counted over all boot runs).  A cell whose probes all finished but fewer than planned were sent (M group,
decoder rounds ran out) is DONE with a recorded shortfall (PROBES_SHORT) and is not re-run.  There is NO automatic retry inside a Job (operating model): a failed boot / cell is recorded and the Job goes on.
Not here: any analysis, any verdict.  Nothing here prints the environment.  Every I/O object is injectable (the tests use a loopback fake server and a fake process).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import cg_spec as S  # noqa: E402
import sv_runner as SVR  # noqa: E402  (make_ctx, sv_replay, probe_metrics, dmesg_xids -- imported, not copied)
import pf_runner as PFR  # noqa: E402
import xt_runner as XR  # noqa: E402

PS, PT = S.PS, S.PT
EXIT_OK, EXIT_SETUP, EXIT_PREFLIGHT, EXIT_BOOT, EXIT_ABORT, EXIT_TERMINATED = 0, 2, 13, 17, 19, 143
_LEAK = re.compile(S.LEAK_RX)
BOOT_SUMS = "BOOT_SHA256SUMS"
CELL_SUMS = "CELL_SHA256SUMS"


class Terminated(BaseException):
    """SIGTERM from outside (platform / user): not an Exception, so no cell's `except Exception` swallows it; the boot's `finally` stops the server and copies what exists."""


def install_term_handler():
    def _h(signum, frame):
        raise Terminated(f"signal {signum}")
    signal.signal(signal.SIGTERM, _h)


dump = PFR.dump
dump_gz_jsonl = PFR.dump_gz_jsonl


def sha_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def range_sha(path, a: int, b: int) -> str:
    """sha256 of bytes [a, b) of a file ('' when the file does not exist)."""
    p = Path(path)
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        fh.seek(a)
        left = max(0, b - a)
        while left > 0:
            blk = fh.read(min(1 << 20, left))
            if not blk:
                break
            h.update(blk)
            left -= len(blk)
    return h.hexdigest()


def complete_size(path) -> int:
    """Size of the file up to and including its last newline (an event line being written when we look is not part of the range)."""
    p = Path(path)
    if not p.exists():
        return 0
    size = p.stat().st_size
    if size == 0:
        return 0
    with open(p, "rb") as fh:
        pos, step = size, 1 << 16
        while pos > 0:
            lo = max(0, pos - step)
            fh.seek(lo)
            blk = fh.read(pos - lo)
            i = blk.rfind(b"\n")
            if i >= 0:
                return lo + i + 1
            pos = lo
    return 0


def write_sums(d: Path, name: str, exclude=()) -> str:
    """`sha256sum`-format file `name` inside d over every file below d except itself and `exclude`; returns the sha256 of that file."""
    rows = [f"{sha_file(p)}  {p.relative_to(d)}" for p in sorted(d.rglob("*")) if p.is_file() and p.name != name and p.name not in exclude]
    tmp = d / f".{name}.tmp"
    tmp.write_text("\n".join(rows) + ("\n" if rows else ""))
    tmp.replace(d / name)
    return sha_file(d / name)


def verify_sums(d: Path, name: str) -> list:
    """Problems of a sums file (missing file, mismatch, file not listed); [] = verified."""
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


# ------------------------------------------------------------------ client: every chunk stamped ---------------------------------------------
class CGClient(PFR.PFClient):
    """PFClient + `stream_full`: the pf stream reader plus (a) cumulative output ids and output-token logprobs of the final chunk when asked, (b) a live `progress` dict (cumulative token count, done flag)
    so that a scenario can see whether its decoders are running without waiting for them to finish."""

    def stream_full(self, port, body: dict, timeout=PS.REQUEST_TIMEOUT_S, progress=None, want_ids=False) -> dict:
        b = dict(body)
        b["stream"] = True
        t0 = time.perf_counter_ns()
        out = {"t0_ns": t0, "chunks": [], "first_ns": None, "end_ns": None, "retr": None, "meta": None, "out_ids": None, "lp": None, "finish": None, "error": None}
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
                n = PFR._tail_int(PFR._TOK, payload)
                rt = PFR._tail_int(PFR._RETR, payload)
                if rt is not None:
                    out["retr"] = rt
                if out["first_ns"] is None:
                    out["first_ns"] = t
                out["chunks"].append((t, -1 if n is None else n))
                if progress is not None and n is not None:
                    progress["n"] = n
                last = payload
            out["end_ns"] = time.perf_counter_ns()
            if last is None:
                raise RuntimeError("empty stream")
            obj = json.loads(last)
            if "error" in obj:
                out["error"] = f"stream error: {str(obj['error'])[:200]}"
            mi = obj.get("meta_info") or {}
            out["meta"] = {k: mi.get(k) for k in PFR.META_KEEP if k in mi}
            if mi.get("total_retractions") is not None:
                out["retr"] = int(mi["total_retractions"])
            fr = mi.get("finish_reason")
            out["finish"] = (fr or {}).get("type") if isinstance(fr, dict) else fr
            if want_ids:
                olp = mi.get("output_token_logprobs")
                if olp is not None:
                    out["lp"] = [x[0] for x in olp]
                    out["out_ids"] = [x[1] for x in olp]
                elif obj.get("output_ids") is not None:
                    out["out_ids"] = list(obj["output_ids"])
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {str(e)[:200]}"
            out["end_ns"] = time.perf_counter_ns()
        finally:
            c.close()
            if progress is not None:
                progress["done"] = True
        return out


def make_ctx(py, cache_root, base_env=None, **kw):
    """sv_runner.make_ctx with the CGClient (same PFCtx otherwise)."""
    kw.setdefault("client", CGClient())
    return SVR.make_ctx(py, cache_root, base_env=base_env, **kw)


# ------------------------------------------------------------------ requests --------------------------------------------------------------------
def request_body(spec: dict) -> dict:
    """spec: {rid, ids | (tag, n), max_new, slo?, logprob?}.  Greedy, ignore_eos; a logprob request only where the cell asks for it (M cells never do: SGLang does not mix a batch holding one)."""
    ids = spec.get("ids") or S.prompt_ids(spec["tag"], spec["n"])
    sp = {"temperature": 0, "max_new_tokens": spec["max_new"], "ignore_eos": True}
    if spec.get("slo") is not None:
        sp["custom_params"] = {"pdmux_ttft_slo_s": float(spec["slo"])}
    b = {"input_ids": ids, "sampling_params": sp, "rid": spec["rid"]}
    if spec.get("logprob"):
        b["return_logprob"] = True
    return b


def make_record(spec: dict, d: dict, n_in: int) -> dict:
    """One stored request: send / first / end perf-counter ns, cumulative token count and receive time (ms after send) of EVERY chunk, finish, error, usage; ids / logprobs when the cell kept them."""
    t0 = d["t0_ns"]
    ch = d["chunks"]
    rec = {"rid": spec["rid"], "name": spec.get("name"), "kind": spec.get("kind"), "meta": spec.get("meta"), "tag": spec.get("tag"), "input_len": n_in, "max_new": spec["max_new"],
           "slo": spec.get("slo"), "t_send_ns": t0, "t_first_ns": d["first_ns"], "t_end_ns": d["end_ns"], "n_tokens": max([n for _, n in ch], default=0), "finish": d["finish"],
           "error": d["error"], "total_retractions": d["retr"], "usage": d["meta"], "chunks_ms": [[round((t - t0) / 1e6, 3), n] for t, n in ch]}
    if spec.get("keep_ids"):
        rec["out_ids"] = d["out_ids"]
        rec["lp"] = d["lp"]
    return rec


class CellCtx:
    """What a cell function gets: the runner ctx, the boot, the server, its directory, request helpers that collect records."""

    def __init__(self, ctx, boot: dict, cell: dict, cdir: Path, bdir: Path, srv, events_path: str, state: dict):
        self.ctx, self.boot, self.cell, self.cdir, self.bdir, self.srv, self.events_path, self.state = ctx, boot, cell, cdir, bdir, srv, events_path, state
        self.records, self.trials, self.problems, self.extra = [], [], [], {}
        self._lock = threading.Lock()

    @property
    def port(self):
        return PS.PORT

    def stream(self, spec: dict, progress=None) -> dict:
        body = request_body(spec)
        d = self.ctx.client.stream_full(self.port, body, progress=progress, want_ids=bool(spec.get("keep_ids")))
        rec = make_record(spec, d, len(body["input_ids"]))
        with self._lock:
            self.records.append(rec)
        return rec

    def go_thread(self, spec: dict, delay_wall=None, progress=None):
        """Start a request in a thread (optionally at wall time `delay_wall`); returns (thread, holder)."""
        holder = {}

        def go():
            try:
                if delay_wall is not None:
                    self.ctx.sleep(max(0.0, delay_wall - self.ctx.wall()))
                holder["rec"] = self.stream(spec, progress)
            except Exception as e:  # noqa: BLE001
                holder["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                if progress is not None:
                    progress["done"] = True
        th = threading.Thread(target=go, daemon=True)
        th.start()
        return th, holder

    def post(self, path, body, timeout=60.0):
        return self.ctx.client.post_path(self.port, path, body, timeout=timeout)

    def abort_all(self):
        try:
            self.post("/abort_request", {"rid": "", "abort_all": True}, timeout=30.0)
        except Exception:  # noqa: BLE001
            pass

    def settle(self, timeout=120.0) -> dict:
        """Idle = /flush_cache answers 200 (SGLang answers 400 while any request is pending).  abort_all once after a third of the timeout."""
        t0 = self.ctx.wall()
        tries, aborted = 0, False
        while self.ctx.wall() - t0 < timeout:
            tries += 1
            try:
                st, _ = self.post("/flush_cache", {}, timeout=60.0)
                if st == 200:
                    return {"ok": True, "tries": tries, "aborted_all": aborted}
            except Exception:  # noqa: BLE001
                pass
            if self.ctx.wall() - t0 > timeout / 3 and not aborted:
                self.abort_all()
                aborted = True
            self.ctx.sleep(0.5)
        return {"ok": False, "tries": tries, "aborted_all": aborted}

    def wait_progress(self, progs: list, min_n: int, timeout: float) -> bool:
        t0 = self.ctx.wall()
        while self.ctx.wall() - t0 < timeout:
            if all(p["n"] >= min_n for p in progs):
                return True
            if any(p.get("done") and p["n"] < min_n for p in progs):
                return False
            if self.srv is not None and not self.srv.alive():
                return False
            self.ctx.sleep(0.05)
        return False

    def join(self, threads, timeout: float):
        stop = self.ctx.wall() + timeout
        for th in threads:
            th.join(timeout=max(0.0, stop - self.ctx.wall()))


# ------------------------------------------------------------------ closed cells C (one trial = flush -> decoders -> requests -> settle) -------------------------
def run_trial(cc: CellCtx, tid: str, phase: str, reqs: list, decoders: dict = None) -> dict:
    """reqs: [{name, tag, n, out, delay, slo?, logprob?}] (every request is streamed, ids + logprobs kept when logprob is asked); decoders: {n, prompt, out}.  The trial record carries wall times, the byte ranges
    of the server log and of the event file it spans, /metrics before and after, the settle result."""
    ctx = cc.ctx
    tr = {"tid": tid, "phase": phase, "decoders_n": (decoders or {}).get("n", 0), "problems": [], "req_names": [r["name"] for r in reqs]}
    if cc.srv is not None and not cc.srv.alive():
        tr["problems"].append("server not alive before the trial")
        cc.trials.append(tr)
        return tr
    fl = PFR.flush_cache(ctx)
    tr["flush"] = fl
    if not fl.get("ok"):
        tr["problems"].append("flush_cache failed")
    progs, dthreads = [], []
    if decoders and decoders["n"] > 0:
        for i in range(decoders["n"]):
            pg = {"n": 0, "done": False}
            progs.append(pg)
            spec = {"rid": f"{cc.boot['id']}.{tid}.D{i}", "name": f"D{i}", "kind": "decoder", "meta": {"trial": tid}, "tag": f"dec-{decoders['prompt']}-{i}", "n": decoders["prompt"], "max_new": decoders["out"]}
            dthreads.append(cc.go_thread(spec, progress=pg)[0])
        if not cc.wait_progress(progs, 2, 120.0):
            tr["problems"].append("decoders not confirmed running")
        ctx.sleep(0.3)
    tr["log_bytes0"] = log_size(cc.bdir)
    tr["events_bytes0"] = complete_size(cc.events_path)
    tr["metrics_before"] = metrics_snapshot(ctx)
    t0 = ctx.wall()
    threads, holders = [], {}
    for r in reqs:
        spec = {"rid": f"{cc.boot['id']}.{tid}.{r['name']}", "name": r["name"], "kind": r.get("kind", "closed"), "meta": {"trial": tid, "phase": phase, "delay_s": float(r.get("delay", 0) or 0)}, "tag": r["tag"], "n": r["n"], "max_new": r["out"],
                "slo": r.get("slo"), "logprob": r.get("logprob", False), "keep_ids": r.get("logprob", False) or r.get("keep_ids", False)}
        th, h = cc.go_thread(spec, delay_wall=(t0 + r["delay"]) if r.get("delay", 0) > 0 else None)
        threads.append(th)
        holders[r["name"]] = h
    cc.join(threads, 900.0)
    t_reqs_done = ctx.wall()
    if decoders and decoders["n"] > 0:
        cc.abort_all()
        cc.join(dthreads, 60.0)
    tr["settle"] = cc.settle()
    tr["metrics_after"] = metrics_snapshot(ctx)
    ctx.sleep(0.3)
    tr["t0"], tr["t_reqs_done"], tr["t1"] = t0, t_reqs_done, ctx.wall()
    tr["log_bytes1"] = log_size(cc.bdir)
    tr["events_bytes1"] = complete_size(cc.events_path)
    for name, h in holders.items():
        if "rec" not in h:
            tr["problems"].append(f"request {name}: {h.get('error', 'no record')}")
        elif h["rec"]["error"]:
            tr["problems"].append(f"request {name}: {h['rec']['error']}")
    tr["alive_after"] = cc.srv.alive() if cc.srv is not None else True
    if not tr["alive_after"]:
        tr["problems"].append("server died during the trial")
    cc.trials.append(tr)
    return tr


def log_size(bdir: Path) -> int:
    try:
        return (bdir / "server.log").stat().st_size
    except OSError:
        return 0


def metrics_snapshot(ctx) -> dict:
    try:
        text = ctx.client.get(PS.PORT, "/metrics")
        return {"wall": ctx.wall(), "metrics": PFR.LP.parse_metrics(text)}
    except Exception as e:  # noqa: BLE001
        return {"wall": ctx.wall(), "error": f"{type(e).__name__}: {str(e)[:120]}"}


def cell_closed(cc: CellCtx) -> str:
    cfg = S.load_config()
    prog = cc.cell["program"]
    rng = random.Random(f"{S.SEED_ORDER}:{prog}")                       # NOT the boot id: C1 / C3 / C4 run the same c1a trial order (a pair differing only by the arm)
    L = {"name": "L", "tag": f"L-{S.L_LEN}", "n": S.L_LEN, "out": S.L_OUT, "delay": 0.0}
    if prog == "c1a":
        s1 = {"name": "S1", "tag": f"S-{S.S1_LEN}", "n": S.S1_LEN, "out": S.S1_OUT, "delay": S.S1_DELAY_S, "slo": S.s_slo(cfg, S.S1_LEN)}
        s2 = {"name": "S2", "tag": f"S2-{S.S2_LEN}", "n": S.S2_LEN, "out": S.S2_OUT}
        items = [("refL", None, i) for i in range(S.C1A_REF_REPS)] + [("refS2", None, i) for i in range(S.C1A_REF_REPS)] + \
            [("test", v, i) for v in range(len(S.C1A_S2_VARIANTS)) for i in range(S.C1A_TEST_TRIES)]
        rng.shuffle(items)
        cc.extra["order"] = [f"{k}{'' if v is None else f'-v{v}'}-{i}" for k, v, i in items]
        cc.extra["s2_variants"] = [list(x) for x in S.C1A_S2_VARIANTS]
        for kind, v, i in items:
            if kind == "refL":
                reqs, label = [dict(L, logprob=True)], f"c1a-refL{i}"
            elif kind == "refS2":
                reqs, label = [dict(s2, delay=0.0, slo=None, logprob=True)], f"c1a-refS2{i}"
            else:
                d, m = S.C1A_S2_VARIANTS[v]
                reqs, label = [dict(L, logprob=True), s1, dict(s2, delay=d, slo=S.s_slo(cfg, S.S2_LEN, m), logprob=True)], f"c1a-test-v{v}-{i}"
            run_trial(cc, label, kind if v is None else f"test_v{v}", reqs)
    elif prog == "c1b":
        s1 = {"name": "S1", "tag": f"S-{S.K1_S1_LEN}", "n": S.K1_S1_LEN, "out": 1, "delay": S.K1_S1_DELAY_S, "slo": S.s_slo(cfg, S.K1_S1_LEN)}
        cc.extra["s2_variants"] = [list(x) for x in S.C1B_S2_VARIANTS]
        for v, (n2, d, m) in enumerate(S.C1B_S2_VARIANTS):
            s2 = {"name": "S2", "tag": f"S-{n2}", "n": n2, "out": 1, "delay": d, "slo": S.s_slo(cfg, n2, m)}
            for i in range(S.K1_REPS):
                run_trial(cc, f"c1b-v{v}-{i}", f"k1_v{v}", [dict(L, delay=0.0, keep_ids=True), dict(s1, keep_ids=True), dict(s2, keep_ids=True)])   # analyzer audit r1 M-4: ids kept for C3 vs C4 (i); body unchanged
    elif prog in ("c1c", "c2a"):
        dec = {"n": S.FLOOD_DEC_N, "prompt": S.FLOOD_DEC_PROMPT, "out": S.FLOOD_DEC_OUT}
        for i in range(S.FLOOD_REPS):
            flood = [{"name": f"F{j}", "tag": f"flood-{j}", "n": S.FLOOD_LEN, "out": 1, "delay": S.FLOOD_DELAY_S, "keep_ids": prog == "c1c"} for j in range(S.FLOOD_N)]   # M-4 (c1c only)
            run_trial(cc, f"{prog}-{i}", "flood", flood, decoders=dec)
    else:
        raise ValueError(f"unknown closed program {prog}")
    bad = [t for t in cc.trials if t["problems"]]
    cc.extra["n_trials"], cc.extra["n_trials_with_problems"] = len(cc.trials), len(bad)
    return "OK" if cc.srv is None or cc.srv.alive() else "SERVER_DEAD"


# ------------------------------------------------------------------ M cells (mixed iterations) ------------------------------------------------------------
def cell_m_group(cc: CellCtx) -> str:
    """One (nr x decoder-context) group: nr long decoders (max_new S.M_DEC_OUT), then the probe sequence one probe at a time, each a fresh unique prompt of chunk length c, max_new 1, no logprob.
    A round ends when a decoder finished or is within M_DEC_MARGIN_TOK of its max_new (later probes would see fewer than nr decoders); the next round restarts the same decoder prompts after settle()
    (which flushes the radix cache: the decoders are re-prefilled) -- at most M_MAX_ROUNDS rounds.  Probes not sent are counted, never replaced silently: a group that sent probes without any error but ran out
    of rounds returns PROBES_SHORT (DONE + shortfall, harness audit r1 MAJOR 3); an error / not-ready round / dead server is a failure.  Which probe iterations are valid is the analyzer's decision."""
    ctx, g = cc.ctx, cc.cell
    nr, cx, seq = g["nr"], g["ctx"], list(g["probes"])
    fl = PFR.flush_cache(ctx)
    cc.extra["flush"] = fl
    if not fl.get("ok"):
        cc.problems.append("flush_cache failed before the group")
        return "FLUSH_FAIL"
    sent, rounds, ended = 0, [], []
    cc.extra.update({"nr": nr, "ctx": cx, "probes_planned": len(seq)})
    cc.extra["log_bytes0"], cc.extra["events_bytes0"] = log_size(cc.bdir), complete_size(cc.events_path)
    while sent < len(seq) and len(rounds) < S.M_MAX_ROUNDS:
        rno = len(rounds)
        progs, dthreads = [], []
        for i in range(nr):
            pg = {"n": 0, "done": False}
            progs.append(pg)
            spec = {"rid": f"{cc.boot['id']}.{g['id']}.r{rno}.D{i}", "name": f"D{i}", "kind": "decoder", "meta": {"group": g["id"], "round": rno, "nr": nr, "ctx": cx},
                    "tag": f"mdec-{cx}-{i}", "n": cx, "max_new": S.M_DEC_OUT}
            dthreads.append(cc.go_thread(spec, progress=pg)[0])
        t_start = ctx.wall()
        ok = cc.wait_progress(progs, 2, S.M_READY_TIMEOUT_S) if nr else True
        rinfo = {"round": rno, "t_start_wall": t_start, "ready": ok, "ready_s": ctx.wall() - t_start, "probes_before": sent}
        if not ok:
            rinfo["ended_by"] = "DECODERS_NOT_READY"
            cc.problems.append(f"round {rno}: decoders not running after {S.M_READY_TIMEOUT_S:.0f} s")
            rounds.append(rinfo)
            cc.abort_all()
            cc.join(dthreads, 60.0)
            cc.settle()
            break
        ctx.sleep(S.M_SETTLE_S)
        rinfo["t_probe_start_wall"] = ctx.wall()
        why = ""
        while sent < len(seq):
            if nr and (not all((not p["done"]) and p["n"] < S.M_DEC_OUT - S.M_DEC_MARGIN_TOK for p in progs)):
                why = "DECODERS_NEAR_END"
                break
            if cc.srv is not None and not cc.srv.alive():
                why = "SERVER_DEAD"
                break
            c = seq[sent]
            spec = {"rid": f"{cc.boot['id']}.{g['id']}.p{sent}", "name": f"p{sent}", "kind": "probe", "meta": {"group": g["id"], "round": rno, "nr": nr, "ctx": cx, "c": c, "seq": sent},
                    "tag": f"mprobe-{g['id']}-{sent}-{c}", "n": c, "max_new": 1, "keep_ids": False}
            rec = cc.stream(spec)
            sent += 1
            if rec["error"]:
                cc.problems.append(f"probe {sent - 1}: {rec['error']}")
                why = "PROBE_ERROR"
                break
        rinfo.update({"ended_by": why or "ALL_PROBES_SENT", "probes_after": sent, "t_end_wall": ctx.wall()})
        rounds.append(rinfo)
        if nr:
            cc.abort_all()
            cc.join(dthreads, 120.0)
        cc.settle()
        ended.append(why)
        if why in ("SERVER_DEAD", "PROBE_ERROR"):
            break
    cc.extra.update({"probes_sent": sent, "shortfall_probes": len(seq) - sent, "rounds": rounds, "log_bytes1": log_size(cc.bdir), "events_bytes1": complete_size(cc.events_path)})
    if cc.srv is not None and not cc.srv.alive():
        return "SERVER_DEAD"
    if sent == len(seq):
        return "OK"
    clean = (not cc.problems) and all(r.get("ended_by") in ("DECODERS_NEAR_END", "ALL_PROBES_SENT") for r in rounds)
    return "PROBES_SHORT" if clean else "PROBES_FAILED"


def q12_requests(rid_prefix: str) -> list:
    return [dict(q, rid=f"{rid_prefix}.{q['name']}") for q in S.q12_prompts()]


def cell_q12_scene(cc: CellCtx) -> str:
    """Q12 scene: 16 decoders (2k, max_new S.Q12_DEC_OUT) started together, 30 probes (256-2048, max_new 32) every 0.5 s from the moment all decoders produced tokens.  Every request keeps its output ids."""
    ctx = cc.ctx
    fl = PFR.flush_cache(ctx)
    cc.extra["flush"] = fl
    if not fl.get("ok"):
        return "FLUSH_FAIL"
    qs = S.q12_prompts()
    dec = [q for q in qs if q["kind"] == "decoder"]
    prb = [q for q in qs if q["kind"] == "probe"]
    cc.extra["log_bytes0"], cc.extra["events_bytes0"] = log_size(cc.bdir), complete_size(cc.events_path)
    progs, threads = [], []
    for q in dec:
        pg = {"n": 0, "done": False}
        progs.append(pg)
        spec = {"rid": f"{cc.boot['id']}.q12.{q['name']}", "name": q["name"], "kind": "decoder", "meta": {"scene": "q12"}, "tag": q["tag"], "n": q["n"], "max_new": q["out"], "keep_ids": True}
        threads.append(cc.go_thread(spec, progress=pg)[0])
    ready = cc.wait_progress(progs, 1, 300.0)
    cc.extra["decoders_ready"] = ready
    t0 = ctx.wall()
    cc.extra["t_probe0_wall"] = t0
    for j, q in enumerate(prb):
        spec = {"rid": f"{cc.boot['id']}.q12.{q['name']}", "name": q["name"], "kind": "probe", "meta": {"scene": "q12", "j": j}, "tag": q["tag"], "n": q["n"], "max_new": q["out"], "keep_ids": True}
        threads.append(cc.go_thread(spec, delay_wall=t0 + j * S.Q12_INTERVAL_S)[0])
    cc.join(threads, 900.0)
    cc.extra["settle"] = cc.settle()
    cc.extra.update({"log_bytes1": log_size(cc.bdir), "events_bytes1": complete_size(cc.events_path)})
    errs = [r["rid"] for r in cc.records if r["error"]]
    if errs:
        cc.problems.append(f"{len(errs)} request errors")
    return "OK" if not (cc.srv is not None and not cc.srv.alive()) else "SERVER_DEAD"


def cell_ref_solo(cc: CellCtx) -> str:
    """REF_solo: every one of the 46 scene prompts alone (after /flush_cache), `reps` passes in a seed-20261218 order per pass; output ids kept."""
    ctx = cc.ctx
    qs = S.q12_prompts()
    cc.extra["log_bytes0"], cc.extra["events_bytes0"] = log_size(cc.bdir), complete_size(cc.events_path)
    for p in range(cc.cell["reps"]):
        order = list(qs)
        random.Random(f"{S.SEED_ORDER}:ref:{p}").shuffle(order)
        for q in order:
            if cc.srv is not None and not cc.srv.alive():
                cc.problems.append("server died")
                return "SERVER_DEAD"
            fl = PFR.flush_cache(ctx)
            if not fl.get("ok"):
                cc.problems.append(f"flush failed before {q['name']} pass {p}")
                continue
            cc.stream({"rid": f"{cc.boot['id']}.ref{p}.{q['name']}", "name": q["name"], "kind": "ref_solo", "meta": {"pass": p}, "tag": q["tag"], "n": q["n"], "max_new": q["out"], "keep_ids": True})
    cc.extra.update({"log_bytes1": log_size(cc.bdir), "events_bytes1": complete_size(cc.events_path)})
    errs = [r["rid"] for r in cc.records if r["error"]]
    if errs:
        cc.problems.append(f"{len(errs)} request errors")
    return "OK"


def cell_long(cc: CellCtx) -> str:
    """L: the 36 (length x prompt) requests, one at a time after /flush_cache, in the registered random order; every prompt unique (no prefix sharing); max_new 64."""
    ctx = cc.ctx
    cc.extra["log_bytes0"], cc.extra["events_bytes0"] = log_size(cc.bdir), complete_size(cc.events_path)
    flushes = []
    for it in cc.cell["trials"]:
        if cc.srv is not None and not cc.srv.alive():
            cc.problems.append("server died")
            return "SERVER_DEAD"
        fl = cc.settle()
        flushes.append(fl["ok"])
        if not fl["ok"]:
            cc.problems.append(f"settle failed before trial {it['trial']}")
        rec = cc.stream({"rid": f"{cc.boot['id']}.L{it['L']}.i{it['i']}", "name": f"L{it['L']}i{it['i']}", "kind": "long", "meta": {"L": it["L"], "i": it["i"], "trial": it["trial"], "settle_ok": fl["ok"]},
                         "tag": it["tag"], "n": it["L"], "max_new": S.L_OUT_TOK})
        if rec["error"]:
            cc.problems.append(f"trial {it['trial']}: {rec['error']}")
    cc.extra.update({"settle_ok": flushes, "log_bytes1": log_size(cc.bdir), "events_bytes1": complete_size(cc.events_path)})
    return "OK"


def cell_window(cc: CellCtx) -> str:
    """R / A-B cell: one registered window replayed exactly like the serving Jobs (sv_runner.sv_replay: arrivals at trace times, CELL_S + <= DRAIN_S, abort_all, shared abort deadline)."""
    ctx, k = cc.ctx, cc.cell["k"]
    st = cc.state
    w = S.window(st["rows"], st["stats"], k)
    exp = cc.cell.get("expect_hash")
    cc.extra.update({"k": k, "seed": cc.cell["seed"], "sync": cc.cell["sync"], "trace_hash": w["trace_hash"], "expect_hash": exp, "n_requests": len(w["requests"]), "excluded": w["excluded"],
                     "realized_rate": w["realized_rate"], "scale": w["scale"], "window_start_ms": w["window_start_ms"], "window_end_ms": w["window_end_ms"]})
    if exp is not None and w["trace_hash"] != exp:
        cc.problems.append(f"window hash {w['trace_hash'][:12]} != registered {exp[:12]}")
        return "TRACE_MISMATCH"
    store = st["stores"].setdefault(cc.cell["seed"], PT.BlockStore(PT.token_seed_for(cc.cell["seed"])))
    reqs = PT.build_requests(w, store)
    fl = PFR.flush_cache(ctx)
    cc.extra["flush"] = fl
    if not fl.get("ok"):
        cc.problems.append("flush_cache did not answer 200 before the window")
        return "FLUSH_FAIL"
    ctx.sleep(2.0)
    cc.extra["log_bytes0"], cc.extra["events_bytes0"] = log_size(cc.bdir), complete_size(cc.events_path)
    s0, smi0 = PFR.scrape(ctx), PFR.smi_snapshot(ctx)
    dm0 = SVR.dmesg_xids(ctx)
    rc_p, pci = ctx.run_cmd(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], 30)
    rp = SVR.sv_replay(ctx, reqs, f"{cc.boot['id']}.w{k}", S.CELL_S, S.DRAIN_S)
    ctx.sleep(1.0)
    s1, smi1 = SVR.probe_metrics(ctx), PFR.smi_snapshot(ctx)
    dm1 = SVR.dmesg_xids(ctx)
    cc.records.extend(rp["records"])
    wr = rp["wall_ref"]
    cc.extra.update({"wall_ref_replay": wr, "t_load_start_wall": wr["wall_s"], "t_load_end_wall": wr["wall_s"] + S.CELL_S, "cell_s": S.CELL_S, "drain_s": S.DRAIN_S, "aborted_at_drain": rp["aborted"],
                     "unjoined": rp["unjoined"], "metrics0": s0, "metrics1": s1, "smi0": smi0, "smi1": smi1, "dmesg0": dm0, "dmesg1": dm1, "gpu_pci": pci.strip() if rc_p == 0 else None,
                     "log_bytes1": log_size(cc.bdir), "events_bytes1": complete_size(cc.events_path)})
    if rp["unjoined"]:
        cc.problems.append(f"{rp['unjoined']} request threads still alive after the abort deadline")
    if cc.srv is not None and not cc.srv.alive():
        return "SERVER_DEAD"
    return "OK"


CELL_FUNCS = {"closed": cell_closed, "m_group": cell_m_group, "q12_scene": cell_q12_scene, "ref_solo": cell_ref_solo, "long": cell_long, "window": cell_window}


# ------------------------------------------------------------------ cell lifecycle ---------------------------------------------------------------------------
def cell_dir(out: Path, boot_id: str, cell_id: str) -> Path:
    return Path(out) / "cells" / boot_id / cell_id


def cell_is_done(out: Path, boot_id: str, cell_id: str) -> bool:
    """A cell is done only if: DONE exists, every file of the cell verifies against CELL_SHA256SUMS, DONE's sums_sha256 is the sha of that sums file, DONE's byte-range hashes equal cell.json's, and those ranges
    hash to the same value in the boot directory's server.log / preempt_events.jsonl (harness audit r1 minor: a cell whose boot files were altered afterwards is not done)."""
    d = cell_dir(out, boot_id, cell_id)
    out = Path(out)
    if not (d / "DONE").exists() or verify_sums(d, CELL_SUMS):
        return False
    try:
        done = json.loads((d / "DONE").read_text())
        meta = json.loads((d / "cell.json").read_text())
        if done.get("status") not in S.CELL_DONE_STATUSES or done.get("sums_sha256") != sha_file(d / CELL_SUMS):
            return False
        for k in ("server_log_range_sha256", "events_range_sha256"):
            if done.get(k) != meta.get(k):
                return False
        bd = out / meta["boot_dir"]
        a, b = meta["server_log_bytes"]
        if range_sha(bd / "server.log", a, b) != meta["server_log_range_sha256"]:
            return False
        a, b = meta["events_bytes"]
        return range_sha(bd / "preempt_events.jsonl", a, b) == meta["events_range_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        return False


def quarantine(d: Path, why: str) -> None:
    """A directory of an unfinished / unverifiable cell is renamed aside (kept, never deleted) so that the rerun writes a clean one."""
    if not d.exists():
        return
    n = 1
    while (d.parent / f"{d.name}.{why}{n}").exists():
        n += 1
    d.rename(d.parent / f"{d.name}.{why}{n}")


def run_cell(ctx, out: Path, boot: dict, boot_run: int, bdir: Path, cell: dict, srv, events_path: str, state: dict) -> dict:
    cdir = cell_dir(out, boot["id"], cell["id"])
    quarantine(cdir, "failed" if (cdir / "FAILED").exists() else "unverified")
    cdir.mkdir(parents=True, exist_ok=True)
    cc = CellCtx(ctx, boot, cell, cdir, bdir, srv, events_path, state)
    cc.extra["log_bytes0"], cc.extra["events_bytes0"] = log_size(bdir), complete_size(events_path)   # the cell's own start (a cell function may move it later; a closed cell keeps it, its trials carry their own ranges)
    wr = {"perf_ns": ctx.now_ns(), "wall_s": ctx.wall()}
    smi0 = PFR.smi_snapshot(ctx)
    metrics_before = metrics_snapshot(ctx)
    status = "ERROR"
    try:
        status = CELL_FUNCS[cell["type"]](cc)
    except Terminated:
        status = "TERMINATED"
        raise
    except Exception as e:  # noqa: BLE001
        cc.problems.append(f"{type(e).__name__}: {str(e)[:300]}")
        status = "ERROR"
    finally:
        wall_end = ctx.wall()
        metrics_after = metrics_snapshot(ctx)
        ctx.sleep(1.0)                                                       # the scheduler may still be writing the last iteration records of this cell
        a, ea = cc.extra.get("log_bytes0", 0), cc.extra.get("events_bytes0", 0)
        b, eb = log_size(bdir), complete_size(events_path)                   # the cell's ranges end here; the next cell starts at (or after) these offsets
        snap_events(events_path, bdir)
        meta = {"cell_id": cell["id"], "boot_id": boot["id"], "boot_run": boot_run, "boot_dir": str(bdir.relative_to(out)), "type": cell["type"], "status": status, "problems": cc.problems,
                "wall_ref": wr, "t_start_wall": wr["wall_s"], "t_end_wall": wall_end, "n_requests": len(cc.records), "server_log_bytes": [a, b], "events_bytes": [ea, eb],
                "server_log_range_sha256": range_sha(bdir / "server.log", a, b), "events_range_sha256": range_sha(bdir / "preempt_events.jsonl", ea, eb), "smi0": smi0, "smi1": PFR.smi_snapshot(ctx),
                "metrics_before": metrics_before, "metrics_after": metrics_after, "params": {k: v for k, v in cell.items() if k not in ("probes", "trials")}, "extra": cc.extra}
        dump_gz_jsonl(cc.records, cdir / "requests.jsonl.gz")
        if cc.trials:
            dump(cc.trials, cdir / "trials.json", indent=None)
        dump(meta, cdir / "cell.json")
        if status in S.CELL_DONE_STATUSES:
            sums_sha = write_sums(cdir, CELL_SUMS, exclude=("DONE", "FAILED"))
            shortfall = {"planned": cc.extra.get("probes_planned"), "sent": cc.extra.get("probes_sent")} if status == "PROBES_SHORT" else None
            dump({"cell_id": cell["id"], "boot_id": boot["id"], "boot_run": boot_run, "status": status, "shortfall": shortfall, "n_requests": len(cc.records), "sums_sha256": sums_sha, "t_end_wall": wall_end,
                  "server_log_range_sha256": meta["server_log_range_sha256"], "events_range_sha256": meta["events_range_sha256"]}, cdir / "DONE")
        else:
            dump({"cell_id": cell["id"], "status": status, "problems": cc.problems}, cdir / "FAILED")
    return {"cell": cell["id"], "status": status, "n_requests": len(cc.records), "shortfall": cc.extra.get("shortfall_probes") if status == "PROBES_SHORT" else None}


def snap_events(events_path: str, bdir: Path) -> None:
    if events_path and Path(events_path).exists():
        shutil.copyfile(events_path, bdir / "preempt_events.jsonl")


# ------------------------------------------------------------------ boot ---------------------------------------------------------------------------------------
def boot_env(ctx, boot: dict, events_path: str, cache: str) -> dict:
    env = PS.server_env(ctx.base_env, cache, None)       # Job env minus secrets and every PDMUX_*, log stamps, per-boot caches
    env.update(boot["env"])
    env["PDMUX_PREEMPT_CONFIG"] = str(S.CONFIG_JSON)
    env["PDMUX_PREEMPT_LOG"] = events_path
    return env


def next_boot_run(out: Path, boot_id: str) -> int:
    bd = Path(out) / "boots"
    n = 1
    while (bd / f"{boot_id}.r{n}").exists():
        n += 1
    return n


def run_boot(ctx, out: Path, boot: dict, state: dict) -> dict:
    """One boot; returns {id, status, run, cells: [{cell, status}]}.  Cells with a verified DONE are skipped; a boot whose cells are all done is not started at all."""
    out = Path(out)
    res = {"id": boot["id"], "kind": boot["kind"], "status": "OK", "reason": "", "cells": []}
    todo = []
    for c in boot["cells"]:
        if cell_is_done(out, boot["id"], c["id"]):
            res["cells"].append({"cell": c["id"], "status": "SKIPPED_DONE"})
        else:
            todo.append(c)
    if not todo:
        res["status"] = "SKIPPED_DONE"
        return res
    run = next_boot_run(out, boot["id"])
    res["run"] = run
    bdir = out / "boots" / f"{boot['id']}.r{run}"
    bdir.mkdir(parents=True, exist_ok=True)
    bk = {"boot_id": boot["id"], "radix": True, "config": "n_on", "stage": "gate"}
    srv, clk = None, []
    ev_dir = Path(getattr(ctx, "events_dir", S.LOCAL_EVENTS_DIR)) / f"{os.getpid()}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    events_path = str(ev_dir / f"{boot['id']}.r{run}.jsonl")
    Path(events_path).unlink(missing_ok=True)
    try:
        env = boot_env(ctx, boot, events_path, f"{ctx.cache_root}/{boot['id']}.r{run}")
        argv = S.server_argv(boot["kind"])
        srv = ctx.spawn("server", argv, env, bdir / "server.log", bdir / "engine_tree_server.json")
        clk.append({"at": "boot_start", **PFR.smi_snapshot(ctx)})
        why = XR.wait_ready(ctx, [srv])
        text = (bdir / "server.log").read_text(errors="replace") if (bdir / "server.log").exists() else ""
        facts = PFR.boot_facts(text)
        rc, imp = ctx.run_cmd([ctx.py, "-c", "import sglang;print(sglang.__file__)"], 120)
        dump({"boot_id": boot["id"], "run": run, "kind": boot["kind"], "argv": argv, "env_request": boot["env"], "env_log": {k: env.get(k) for k in PS.LOG_ENV}, "facts": facts,
              "sglang_file": imp.strip().splitlines()[-1] if imp.strip() else "", "ready_reason": why or "READY"}, bdir / "boot.json")
        if why:
            res.update(status="BOOT_FAIL", reason=why)
            return res
        bad = PFR.check_facts(bk, facts)
        for k, v in S.EXPECT_BOOT.items():
            if facts.get(k) != v:
                bad.append(f"boot fact {k}={facts.get(k)} != registered {v}")
        want_mixed = boot.get("mixed_expect")
        if want_mixed is not None:
            got = PFR.LP.server_args_flag(facts.get("server_args"), "enable_mixed_chunk")
            if got != want_mixed:
                bad.append(f"ServerArgs enable_mixed_chunk={got} != {want_mixed} required by this boot")
        if bad:
            res.update(status="BOOT_INVALID", reason="; ".join(bad))
            return res
        clk.append({"at": "ready", **PFR.smi_snapshot(ctx)})
        w0 = PFR.warm_step(ctx, bk, bdir)
        if w0["status"] != "OK":
            res.update(status="BOOT_INVALID" if w0["status"] == "CLOCK_MISMATCH" else "BOOT_FAIL", reason=w0["status"])
            return res
        mode = S.verify_mode(boot["kind"], events_path)               # the warm-up prefills created the controller
        dump(mode, bdir / "mode_check.json")
        res["mode_ok"] = mode["ok"]
        if not mode["ok"]:
            res.update(status="MODE_MISMATCH", reason=mode["why"])
            return res                                                # no cell runs on a boot that is not what it claims
        if not srv.alive():
            res.update(status="DEAD", reason="server died during warm-up")
            return res
        for c in todo:
            if not srv.alive():
                res["cells"].append({"cell": c["id"], "status": "NOT_RUN_SERVER_DEAD"})
                res["status"] = "INCOMPLETE"
                continue
            r = run_cell(ctx, out, boot, run, bdir, c, srv, events_path, state)
            res["cells"].append(r)
            clk.append({"at": f"cell_end:{c['id']}", **PFR.smi_snapshot(ctx)})
            if r["status"] not in S.CELL_DONE_STATUSES:
                res["status"] = "INCOMPLETE"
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
        snap_events(events_path, bdir)
        try:
            rc_g, out_g = ctx.run_cmd(["nvidia-smi", "-L"], 30)
            res["gpu_probe"] = {"rc": rc_g, "out": str(out_g)[:300]}
        except Exception as e:  # noqa: BLE001
            res["gpu_probe"] = {"rc": 127, "out": f"probe failed: {type(e).__name__}"}
        try:
            res["leak_hits"] = len(_LEAK.findall((bdir / "server.log").read_text(errors="replace")))
        except OSError:
            res["leak_hits"] = None
        dump(clk, bdir / "clk_snapshots.json")
        dump(res, bdir / "result.json")
        if res["status"] != "TERMINATED":
            write_sums(bdir, BOOT_SUMS)


# ------------------------------------------------------------------ preflight / resume / job ---------------------------------------------------------------------
def preflight(trace_path) -> dict:
    res = {"job": S.JOB, "problems": [], "placeholders": S.seal_problems()}
    res["config_sha256"] = S.file_sha256(S.CONFIG_JSON)
    if S.CONFIG_SHA256 is not None and res["config_sha256"] != S.CONFIG_SHA256:
        res["problems"].append(f"config sha256 {res['config_sha256'][:12]} != registered {S.CONFIG_SHA256[:12]}")
    try:
        res["trace_sha256"] = PT.file_sha256(trace_path)
        if res["trace_sha256"] != S.TRACE_SHA256:
            res["problems"].append(f"trace sha256 {res['trace_sha256'][:12]} != registered {S.TRACE_SHA256[:12]}")
        rows = PT.spread(PT.load_trace(trace_path))
        stats = PT.trace_stats(rows)
    except Exception as e:  # noqa: BLE001
        res["problems"].append(f"trace: {type(e).__name__}: {str(e)[:200]}")
        return res
    res["windows"] = {}
    for k in S.R_WINDOWS:
        w = S.window(rows, stats, k)
        res["windows"][str(k)] = {"seed": S.window_seed(k), "trace_hash": w["trace_hash"], "n_requests": len(w["requests"]), "excluded": w["excluded"]["n"]}
        if S.WINDOW_HASH.get(k) is not None and w["trace_hash"] != S.WINDOW_HASH[k]:
            res["problems"].append(f"window k={k}: trace hash {w['trace_hash'][:12]} != registered {S.WINDOW_HASH[k][:12]}")
        if S.WINDOW_N.get(k) is not None and len(w["requests"]) != S.WINDOW_N[k]:
            res["problems"].append(f"window k={k}: {len(w['requests'])} requests != registered {S.WINDOW_N[k]}")
    return res


def registry_lines(pf: dict) -> str:
    """Python literal lines to paste into cg_spec.py at the seal (WINDOW_HASH / WINDOW_N)."""
    ks = sorted(int(k) for k in pf.get("windows", {}))
    h = ",\n    ".join(f"{k}: {pf['windows'][str(k)]['trace_hash']!r}" for k in ks)
    n = ", ".join(f"{k}: {pf['windows'][str(k)]['n_requests']}" for k in ks)
    return f"WINDOW_HASH = {{\n    {h}}}\nWINDOW_N = {{{n}}}\n"


def first_token(path) -> str:
    """First whitespace-separated token of a one-line file (sha256sum format or a bare sha), None when the file is absent / empty."""
    p = Path(path)
    if not p.is_file():
        return None
    t = p.read_text().split()
    return t[0] if t else None


def resume_problems(resume_from: Path, out: Path, psha: str) -> list:
    """Cross-checks before anything is copied from an origin raw dir (harness audit r1 MAJOR 2): the origin's plan_sha, the sha of the sealed harness list it ran under (harness_seal_sha256.txt, written by
    cg_job.sh after `sha256sum -c CG_HARNESS_SHA256` passed) and the engine module sha it ran (preempt_pb_sha256.txt) must equal this Job's.  A missing file equals a missing file only (CPU tests)."""
    rf, out = Path(resume_from), Path(out)
    prob = []
    pj = rf / "PLAN.json"
    if not pj.is_file():
        prob.append("origin PLAN.json missing")
    else:
        try:
            o = json.loads(pj.read_text()).get("plan_sha")
        except ValueError:
            o = None
        if o != psha:
            prob.append(f"origin plan_sha {str(o)[:12]} != this plan {psha[:12]}")
    for name in ("harness_seal_sha256.txt", "preempt_pb_sha256.txt"):
        a, b = first_token(rf / name), first_token(out / name)
        if a != b:
            prob.append(f"{name}: origin {str(a)[:12]} != this Job {str(b)[:12]}")
    return prob


def _copy_new(src: Path, dst: Path) -> bool:
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    return True


def carry_over(resume_from: Path, out: Path, plan: dict) -> list:
    """Bring an earlier Job's raw dir into this one WITHOUT erasing anything that failed (harness audit r1 MAJOR 1 / 2):
      * cells with a verified DONE (cell_is_done in the origin) are copied to their place (carried list);
      * EVERY boot directory boots/* of the origin (failed and isolated boot runs included: Q9 / Q12 FAIL are counted over all boot runs), existing names are kept;
      * every other cell directory (FAILED, unverified, quarantined *.failedN / *.unverifiedN) as <name>.origin_<n> / under its own name;
      * origin_jobs/<job>/: the origin's top-level files (RUN_DONE, PROGRESS, PLAN, substrate_*, clk.csv, preempt_pb_sha256.txt, harness_seal_sha256.txt ...) and its summary/ directory, plus its own origin_jobs/.
    Returns the carried cell list."""
    carried = []
    rf, out = Path(resume_from), Path(out)
    plan_ids = {(b["id"], c["id"]) for b in plan["boots"] for c in b["cells"]}
    for b in plan["boots"]:
        for c in b["cells"]:
            if cell_is_done(rf, b["id"], c["id"]):
                src, dst = cell_dir(rf, b["id"], c["id"]), cell_dir(out, b["id"], c["id"])
                if dst.exists():
                    continue
                meta = json.loads((src / "cell.json").read_text())
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dst)
                carried.append({"boot": b["id"], "cell": c["id"], "from": str(rf), "boot_dir": meta["boot_dir"]})
    for bd in sorted((rf / "boots").glob("*")) if (rf / "boots").is_dir() else []:
        if bd.is_dir():
            _copy_new(bd, out / "boots" / bd.name)
    for bdir in sorted((rf / "cells").glob("*")) if (rf / "cells").is_dir() else []:
        for cd in sorted(bdir.glob("*")):
            if not cd.is_dir() or ((bdir.name, cd.name) in plan_ids and cell_is_done(rf, bdir.name, cd.name)):
                continue
            name = cd.name
            if (bdir.name, name) in plan_ids:                                # an in-place FAILED / unverified / unfinished cell of the origin
                k = 1
                while (out / "cells" / bdir.name / f"{name}.origin_{k}").exists():
                    k += 1
                name = f"{name}.origin_{k}"
            _copy_new(cd, out / "cells" / bdir.name / name)
    tag = rf.parent.name if rf.name == "raw" else rf.name
    dst, k = out / "origin_jobs" / tag, 1
    while dst.exists():
        k += 1
        dst = out / "origin_jobs" / f"{tag}.{k}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(rf.iterdir()):
        if f.is_file() and f.name != "SHA256SUMS":
            shutil.copy2(f, dst / f.name)
    if (rf / "summary").is_dir():
        shutil.copytree(rf / "summary", dst / "summary")
    if (rf / "origin_jobs").is_dir():
        shutil.copytree(rf / "origin_jobs", out / "origin_jobs", dirs_exist_ok=True)
    return carried


def probe_table(out: Path, plan: dict) -> list:
    """Per M-group layer: planned / sent probes and the shortfall (harness audit r1 MAJOR 3: the table the analysis side must report; short layers are not re-run)."""
    rows = []
    for b in plan["boots"]:
        for c in b["cells"]:
            if c["type"] != "m_group":
                continue
            row = {"boot": b["id"], "cell": c["id"], "nr": c["nr"], "ctx": c["ctx"], "planned": len(c["probes"]), "sent": None, "shortfall": None, "status": None, "done": False}
            cj = cell_dir(out, b["id"], c["id"]) / "cell.json"
            if cj.exists():
                m = json.loads(cj.read_text())
                row.update(sent=m["extra"].get("probes_sent"), status=m["status"], done=cell_is_done(out, b["id"], c["id"]))
                row["shortfall"] = None if row["sent"] is None else row["planned"] - row["sent"]
            rows.append(row)
    return rows


def boot_runs_all(out: Path) -> list:
    """Every boot run directory of this raw dir (carried ones included) with its result: the population Q9 / Q12 FAIL are counted over."""
    rows = []
    for bd in sorted((Path(out) / "boots").glob("*")):
        rj = bd / "result.json"
        if rj.exists():
            r = json.loads(rj.read_text())
            rows.append({"dir": bd.name, "id": r.get("id"), "status": r.get("status"), "reason": r.get("reason"), "cells": r.get("cells")})
        else:
            rows.append({"dir": bd.name, "id": None, "status": "NO_RESULT_JSON", "reason": "", "cells": None})
    return rows


def sidecar_problem(path) -> str:
    """'' when the install sidecar (runtime_source_manifest.sha256.preempt_engine) records preempt_pb_sha256 == cg_spec.EXPECT_PB_SHA256."""
    p = Path(path)
    if not p.is_file():
        return f"sidecar {p} missing"
    got = [ln.split("=", 1)[1].strip() for ln in p.read_text().splitlines() if ln.startswith("preempt_pb_sha256=")]
    if len(got) != 1:
        return f"sidecar {p.name}: {len(got)} preempt_pb_sha256 lines"
    if S.EXPECT_PB_SHA256 is None or got[0] != S.EXPECT_PB_SHA256:
        return f"sidecar preempt_pb_sha256 {got[0][:12]} != registered {str(S.EXPECT_PB_SHA256)[:12]}"
    return ""


def run_job(ctx, out: Path, trace_path, boots=None, resume_from=None, plan=None, state=None) -> int:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rd = out / "RUN_DONE.json"
    if rd.exists():                                                       # an earlier run's RUN_DONE is evidence (failed boots / cells), never overwritten
        k = 1
        while (out / f"RUN_DONE.prev{k}.json").exists():
            k += 1
        rd.rename(out / f"RUN_DONE.prev{k}.json")
    plan = plan or S.make_plan()
    psha = S.plan_sha(plan)
    old = out / "PLAN.json"
    if old.exists() and json.loads(old.read_text()).get("plan_sha") not in (None, psha):
        dump({"job": S.JOB, "status": "PLAN_CHANGED"}, out / "RUN_DONE.json")
        return EXIT_PREFLIGHT
    dump({"plan_sha": psha, **plan}, old)
    if resume_from:
        rp = resume_problems(resume_from, out, psha)
        if rp:
            dump({"job": S.JOB, "status": "RESUME_MISMATCH", "problems": rp, "resume_from": str(resume_from)}, out / "RUN_DONE.json")
            return EXIT_PREFLIGHT
    if state is None:
        pf = preflight(trace_path)
        dump(pf, out / "preflight.json")
        if pf["problems"]:
            dump({"job": S.JOB, "status": "PREFLIGHT_FAIL", "problems": pf["problems"]}, out / "RUN_DONE.json")
            return EXIT_PREFLIGHT
        rows = PT.spread(PT.load_trace(trace_path))
        state = {"rows": rows, "stats": PT.trace_stats(rows), "stores": {}}
    state.setdefault("stores", {})
    dump({"hostname": __import__("socket").gethostname(), "smi": PFR.smi_snapshot(ctx), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, out / "substrate_runner.json")
    carried = carry_over(resume_from, out, plan) if resume_from else []
    t0 = time.time()
    results = []

    def write(status):
        d = {"job": S.JOB, "status": status, "plan_sha": psha, "boots": results, "carried": carried, "resume_from": str(resume_from) if resume_from else None,
             "boots_filter": sorted(boots) if boots else None, "elapsed_min": (time.time() - t0) / 60.0}
        if status != "RUNNING":
            d["probe_table"] = probe_table(out, plan)
            d["boot_runs_all"] = boot_runs_all(out)
        dump(d, out / ("RUN_DONE.json" if status != "RUNNING" else "PROGRESS.json"))
    try:
        for b in plan["boots"]:
            if boots and b["id"] not in boots:
                continue
            results.append(run_boot(ctx, out, b, state))
            write("RUNNING")
    except Terminated:
        results.append({"id": "(interrupted)", "status": "TERMINATED"})
        write("TERMINATED")
        return EXIT_TERMINATED
    done_all = all(r["status"] in ("OK", "SKIPPED_DONE") for r in results)
    write("DONE" if done_all else "INCOMPLETE")
    if done_all:
        return EXIT_OK
    return EXIT_BOOT if any(r["status"] in ("BOOT_FAIL", "BOOT_INVALID", "MODE_MISMATCH", "DEAD") for r in results) else EXIT_ABORT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--json", action="store_true")
    q = sub.add_parser("preflight")
    q.add_argument("--trace", required=True)
    q.add_argument("--print-registry", action="store_true")
    sub.add_parser("seal-check")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--py", required=True)
    r.add_argument("--cache-root", required=True)
    r.add_argument("--trace", required=True)
    r.add_argument("--resume-from", default="")
    r.add_argument("--boots", default="", help="RE-RUN ONLY: refused unless the raw dir already has a PLAN.json or --resume-from is given (a partial first run could leave a boot out of the Job)")
    sub.add_parser("pb-sha")
    sc = sub.add_parser("check-sidecar")
    sc.add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        pl = S.make_plan()
        info = {"counts": S.plan_counts(pl), "estimate_min": S.estimate_minutes(pl), "boots": [b["id"] for b in pl["boots"]], "plan_sha": S.plan_sha(pl), "placeholders": S.seal_problems()}
        print(json.dumps(pl if a.json else info, indent=1, default=str))
        return EXIT_OK
    if a.cmd == "pb-sha":
        print(S.EXPECT_PB_SHA256 or "")
        return EXIT_OK
    if a.cmd == "check-sidecar":
        pr = sidecar_problem(a.file)
        if pr:
            print(pr, file=sys.stderr)
        return EXIT_OK if not pr else EXIT_SETUP
    if a.cmd == "seal-check":
        pr = S.seal_problems()
        print(json.dumps({"problems": pr}))
        return EXIT_OK if not pr else EXIT_SETUP
    if a.cmd == "preflight":
        res = preflight(a.trace)
        print(json.dumps(res, indent=1))
        if a.print_registry:
            print(registry_lines(res))
        return EXIT_OK if not res["problems"] else EXIT_PREFLIGHT
    if a.boots and not (a.resume_from or (Path(a.out) / "PLAN.json").exists()):
        print("ABORT_BOOTS: --boots / PDMUX_CG_BOOTS is for a re-run only (no PLAN.json in the raw dir and no --resume-from)", file=sys.stderr)
        return EXIT_SETUP
    install_term_handler()
    ctx = make_ctx(a.py, a.cache_root)
    return run_job(ctx, Path(a.out), a.trace, boots=set(x for x in a.boots.split(",") if x) or None, resume_from=a.resume_from or None)


if __name__ == "__main__":
    sys.exit(main())
