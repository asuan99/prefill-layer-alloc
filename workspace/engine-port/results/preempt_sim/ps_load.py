#!/usr/bin/env python3
"""Raw-data loader for the preemption replay simulator (CPU only).  CPU 재분석·미감사·인용 불가.

Sources (all [측정], read-only):
  * preempt Job 3  pdmux-preempt-e23051b-20261203084911  (Nano, Mooncake conversation, radix ON, boots PF_n_on_b{0,1}, cells f{0.6,0.9,1.2}_s{1,2})
  * preempt Job 2  pdmux-preempt-7c22f77-20261203052452  (lambda ladder, boot PF_ladder, cells ladder_r00..r04, seed-0 window)
The raw trees are git-ignored and live in the main checkout (default) -- override with PS_RAW_ROOT.

Per request we keep what was measured (arrival, send, first token, end, per-token chunk times, lengths, cached tokens) and join
  * hash_ids from the Mooncake trace (pf_trace.select_window, same seed / rate) -- checked against cell.json trace_hash
  * the admission instant (entry_s = start + queue_duration) from the server log Req Time Stats line of the same rid
All client instants are converted to seconds relative to the cell's wall_ref.perf_ns (cell clock).
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
PF = HERE.parent / "preempt"
sys.path.insert(0, str(PF))
import pf_logparse as LP  # noqa: E402
import pf_spec as PS  # noqa: E402
import pf_trace as PT  # noqa: E402

MAIN_RESULTS = Path.home() / "Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results"
RAW_ROOT = Path(os.environ.get("PS_RAW_ROOT", str(MAIN_RESULTS / "preempt_runs")))
TRACE_PATH = Path(os.environ.get("PS_TRACE", str(Path.home() / "Experiments/KISTI/data_staging/mooncake/conversation_trace.jsonl")))

JOB3 = "pdmux-preempt-e23051b-20261203084911"
JOB2 = "pdmux-preempt-7c22f77-20261203052452"
JOB3_BOOTS = ("PF_n_on_b0", "PF_n_on_b1")
JOB3_CELLS = ("f0.6_s1", "f0.6_s2", "f0.9_s1", "f0.9_s2", "f1.2_s1", "f1.2_s2")
JOB2_BOOT = "PF_ladder"


class LoadError(RuntimeError):
    pass


def boot_dir(job: str, boot: str) -> Path:
    return RAW_ROOT / job / "raw" / "boots" / f"{boot}.attempt0"


def read_requests(cell_dir: Path) -> list:
    with gzip.open(cell_dir / "requests.jsonl.gz", "rt") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


_TRACE_CACHE = {}


def trace_rows():
    if "rows" not in _TRACE_CACHE:
        rows = PT.spread(PT.load_trace(TRACE_PATH))
        _TRACE_CACHE["rows"] = rows
        _TRACE_CACHE["stats"] = PT.trace_stats(rows)
    return _TRACE_CACHE["rows"], _TRACE_CACHE["stats"]


def rebuild_window(seed: int, rate: float) -> dict:
    rows, stats = trace_rows()
    return PT.select_window(rows, seed, rate, stats)


def load_cell(job: str, boot: str, cell: str, with_trace: bool = True, with_log: bool = True, log_text: str | None = None) -> dict:
    bd = boot_dir(job, boot)
    cd = bd / "cells" / cell
    meta = json.loads((cd / "cell.json").read_text())
    raw = read_requests(cd)
    ref = meta["wall_ref"]["perf_ns"]
    reqs = []
    for r in raw:
        chunks = r.get("chunks_ms") or []
        tok_t = [(r["t_send_ns"] - ref) / 1e9 + c[0] / 1e3 for c in chunks]          # cell-clock time of each streamed token (stream_interval 1)
        reqs.append({
            "request_id": r["request_id"], "rid": r["rid"], "row": int(r["request_id"].split("r", 1)[1]),
            "arrival_s": r["arrival_s"], "send_s": (r["t_send_ns"] - ref) / 1e9,
            "first_s": None if r.get("t_first_ns") is None else (r["t_first_ns"] - ref) / 1e9,
            "end_s": None if r.get("t_end_ns") is None else (r["t_end_ns"] - ref) / 1e9,
            "input_len": r["input_len"], "output_len": r["output_len"], "n_tokens": r.get("n_tokens"),
            "cached_tokens": (r.get("meta") or {}).get("cached_tokens"), "finish": r.get("finish"),
            "aborted_at_drain": bool(r.get("aborted_at_drain")), "total_retractions": r.get("total_retractions"),
            "tok_t": tok_t, "tok_n": [c[1] for c in chunks],
        })
    reqs.sort(key=lambda q: (q["arrival_s"], q["row"]))
    out = {"job": job, "boot": boot, "cell": cell, "meta": meta, "requests": reqs, "checks": {}}
    ck = out["checks"]
    ck["n_requests_match"] = (len(reqs) == meta["n_requests"])
    if with_trace:
        win = rebuild_window(meta["seed"], meta["rate"])
        ck["trace_hash_match"] = (win["trace_hash"] == meta["trace_hash"])
        ck["window_n"] = len(win["requests"])
        by_id = {q["request_id"]: q for q in win["requests"]}
        miss = 0
        for q in reqs:
            w = by_id.get(q["request_id"])
            if w is None or w["input_len"] != q["input_len"] or w["output_len"] != q["output_len"] or abs(w["arrival_s"] - q["arrival_s"]) > 1e-6:
                miss += 1
                q["hash_ids"] = None
            else:
                q["hash_ids"] = w["hash_ids"]
        ck["trace_join_miss"] = miss
    if with_log:
        if log_text is None:
            log_text = (bd / "server.log").read_text(errors="replace")
        rts = LP.parse_req_time_stats(log_text)
        miss, offs = 0, []
        for q in reqs:
            s = rts.get(q["rid"])
            if s is None:
                miss += 1
                q["entry_s"] = None
                continue
            q["entry_s"] = s["entry_s"] - ref / 1e9          # log start_time is on the client monotonic clock (perf_counter) -- checked below
            q["log_start_s"] = s["start_s"] - ref / 1e9
            q["log_queue_s"] = s["queue_s"]
            q["log_forward_s"] = s["forward_s"]
            q["log_retracted"] = s["retracted"]
            offs.append(q["log_start_s"] - q["send_s"])
        ck["log_join_miss"] = miss
        offs.sort()
        ck["log_start_minus_send_s"] = {"min": offs[0], "median": offs[len(offs) // 2], "max": offs[-1]} if offs else None
        # stats rows of this cell: wall clock window [metrics0.wall_s, metrics1.wall_s] (capsep audit B1 clip at metrics1)
        st = LP.parse_stats(log_text)["rows"]
        w0, w1 = meta["metrics0"]["wall_s"], meta["metrics1"]["wall_s"]
        wall0 = meta["wall_ref"]["wall_s"]
        out["stats"] = [dict(r, t_cell=r["t"] - wall0) for r in st if w0 <= r["t"] <= w1]
    return out


def load_job3(with_trace=True, with_log=True) -> dict:
    out = {}
    for b in JOB3_BOOTS:
        txt = (boot_dir(JOB3, b) / "server.log").read_text(errors="replace") if with_log else None
        for c in JOB3_CELLS:
            out[(b, c)] = load_cell(JOB3, b, c, with_trace, with_log, txt)
    return out


def job2_cells() -> list:
    return sorted(p.name for p in (boot_dir(JOB2, JOB2_BOOT) / "cells").iterdir() if p.is_dir())


def load_job2(with_trace=True, with_log=True) -> dict:
    txt = (boot_dir(JOB2, JOB2_BOOT) / "server.log").read_text(errors="replace") if with_log else None
    return {c: load_cell(JOB2, JOB2_BOOT, c, with_trace, with_log, txt) for c in job2_cells()}


def boot_facts(job: str, boot: str) -> dict:
    return json.loads((boot_dir(job, boot) / "boot.json").read_text())


def idle(job: str, boot: str) -> dict:
    return json.loads((boot_dir(job, boot) / "idle.json").read_text())


if __name__ == "__main__":
    j3 = load_job3()
    bad = 0
    for k, c in j3.items():
        ck = c["checks"]
        ok = ck["n_requests_match"] and ck.get("trace_hash_match") and ck["trace_join_miss"] == 0 and ck["log_join_miss"] == 0
        bad += not ok
        print(k, "OK" if ok else "FAIL", json.dumps(ck), "stats rows", len(c["stats"]))
    j2 = load_job2()
    for k, c in j2.items():
        ck = c["checks"]
        ok = ck["n_requests_match"] and ck.get("trace_hash_match") and ck["trace_join_miss"] == 0 and ck["log_join_miss"] == 0
        bad += not ok
        print("job2", k, c["meta"]["rate"], len(c["requests"]), "OK" if ok else "FAIL", json.dumps(ck))
    sys.exit(1 if bad else 0)
