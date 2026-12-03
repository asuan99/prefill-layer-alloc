#!/usr/bin/env python3
"""Server-log and /metrics parsers of the preemption Job (PREREG rev1 sec 4).  CPU only, no I/O.

Log stamps are read as UTC (the Job sets TZ=UTC and SGLANG_LOG_MS=1); a log without millisecond stamps is flagged `ms_resolution` False.
Strings counted (sec 4): "KV cache pool is full. Retract requests.", "#retracted_reqs", "Testing retraction", "retract_decode: aborted last request".
Audit r1 (2026-12-03): a forced-retraction line is "Testing retraction. #retracted_reqs: N, ..." (scheduler.py:2620-2626), so it always carries the count; the former
"Testing retraction"-only substitute for event times is gone (m2) -- an event is a line with `#retracted_reqs: N` and N >= 1, nothing else.
"""
from __future__ import annotations

import calendar
import os
import re
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))

STR_POOL_FULL = "KV cache pool is full. Retract requests."
STR_RETRACTED = "#retracted_reqs"
STR_TESTING = "Testing retraction"
STR_ABORT_LAST = "retract_decode: aborted last request"

_TS = r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?\]"
_STATS = re.compile(_TS + r" (Prefill|Decode) batch")
_TS_ANY = re.compile(_TS)
_RETR = re.compile(r"#retracted_reqs: (\d+)")
_ABORTED_RETR = re.compile(r"#aborted_retracted_reqs: (\d+)")
_UNI = re.compile(r"Req Time Stats\(rid=(?P<rid>[^,]+), input len=(?P<inp>\d+), output len=(?P<out>\d+), type=unified\): "
                  r"queue_duration=(?P<q>-?[\d.]+)ms, forward_duration=(?P<f>[\d.]+)ms, start_time=(?P<start>[\d.]+)")
_SEC = {}


def utc_sec(s: str) -> float:
    v = _SEC.get(s)
    if v is None:
        v = float(calendar.timegm((int(s[0:4]), int(s[5:7]), int(s[8:10]), int(s[11:13]), int(s[14:16]), int(s[17:19]), 0, 0, 0)))
        _SEC[s] = v
    return v


def line_time(ln: str):
    m = _TS_ANY.search(ln)
    if not m:
        return None, True
    return utc_sec(m.group(1)) + (float(m.group(2)) if m.group(2) else 0.0), m.group(2) is not None


def _num(rx, ln, cast=float):
    m = rx.search(ln)
    return cast(m.group(1)) if m else None


_F = {"running": (re.compile(r"#running-req: (\d+)"), int), "queue": (re.compile(r"#queue-req: (\d+)"), int),
      "new_seq": (re.compile(r"#new-seq: (\d+)"), int), "new_token": (re.compile(r"#new-token: (\d+)"), int),
      "cached_token": (re.compile(r"#cached-token: (\d+)"), int), "token_usage": (re.compile(r"(?:full )?token usage: ([\d.]+)"), float),
      "mamba_usage": (re.compile(r"mamba usage: ([\d.]+)"), float), "retracted_in_line": (re.compile(r"#retracted-req: (\d+)"), int),
      "gen_tput": (re.compile(r"gen throughput \(token/s\): ([\d.]+)"), float)}


def parse_stats(text: str) -> dict:
    """Periodic scheduler stats lines ("Prefill batch ..." / "Decode batch ...") -> rows sorted as written:
    {t, kind, running, queue, new_seq, new_token, cached_token, token_usage, mamba_usage}.  A field the line lacks is None."""
    rows, ms = [], True
    for ln in text.splitlines():
        m = _STATS.search(ln)
        if not m:
            continue
        if m.group(2) is None:
            ms = False
        r = {"t": utc_sec(m.group(1)) + (float(m.group(2)) if m.group(2) else 0.0), "kind": m.group(3).lower()}
        for k, (rx, cast) in _F.items():
            r[k] = _num(rx, ln, cast)
        rows.append(r)
    return {"rows": rows, "ms_resolution": ms and bool(rows)}


def parse_retract_log(text: str) -> dict:
    """Retraction strings of a server log.
    events: one per line with "#retracted_reqs: N" (the engine's retraction message) {t, n, pool_full, aborted}, plus one per bare "Testing retraction" line {t, n None, testing}.
    counts: the four registered strings.  `event_times` = times of the lines with `#retracted_reqs: N`, N >= 1 -- the only event definition (audit r1 m2)."""
    ev, counts = [], {STR_POOL_FULL: 0, STR_RETRACTED: 0, STR_TESTING: 0, STR_ABORT_LAST: 0}
    for ln in text.splitlines():
        hit_pool, hit_ret, hit_test, hit_abort = STR_POOL_FULL in ln, STR_RETRACTED in ln, STR_TESTING in ln, STR_ABORT_LAST in ln
        if not (hit_pool or hit_ret or hit_test or hit_abort):
            continue
        counts[STR_POOL_FULL] += hit_pool
        counts[STR_RETRACTED] += hit_ret
        counts[STR_TESTING] += hit_test
        counts[STR_ABORT_LAST] += hit_abort
        t, _ = line_time(ln)
        if hit_ret:
            ev.append({"t": t, "n": _num(_RETR, ln, int), "n_aborted": _num(_ABORTED_RETR, ln, int), "pool_full": hit_pool, "testing": hit_test, "kind": "retract"})
        elif hit_test:
            ev.append({"t": t, "n": None, "n_aborted": None, "pool_full": False, "testing": True, "kind": "testing"})
        elif hit_abort:
            ev.append({"t": t, "n": None, "n_aborted": None, "pool_full": False, "testing": False, "kind": "aborted_last"})
    real = [e for e in ev if e["kind"] == "retract" and (e["n"] or 0) >= 1]
    return {"events": ev, "counts": counts, "event_times": [e["t"] for e in real if e["t"] is not None], "event_source": "retracted_reqs",
            "n_retracted_from_log": sum((e["n"] or 0) for e in real)}


def parse_req_time_stats(text: str) -> dict:
    """{rid: {queue_s, retracted, forward_s, start_s, entry_s, input_len, output_len}}; entry_s = start + queue = first forward entry (the admission instant).
    queue_duration is forward_entry_time - wait_queue_entry_time and a retraction re-stamps the latter (req_time_stats.py:590-610), so it can be NEGATIVE: such a request
    is marked `retracted` True and its queue_s is not an admission wait (audit r1 M5)."""
    out = {}
    for m in _UNI.finditer(text):
        g = m.groupdict()
        out[g["rid"]] = {"queue_s": float(g["q"]) / 1e3, "retracted": float(g["q"]) < 0, "forward_s": float(g["f"]) / 1e3, "start_s": float(g["start"]),
                         "entry_s": float(g["start"]) + float(g["q"]) / 1e3, "input_len": int(g["inp"]), "output_len": int(g["out"])}
    return out


def server_args_line(text: str):
    """The ServerArgs dump line ("server_args=..."), verbatim, or None."""
    for ln in text.splitlines():
        if "server_args=" in ln:
            return ln[ln.index("server_args="):]
    return None


def server_args_flag(line, name: str):
    """Value of `name=` inside the ServerArgs dump (e.g. disable_radix_cache -> 'True'), None when absent."""
    if not line:
        return None
    m = re.search(r"(?:^|[ ,(])" + re.escape(name) + r"=([^,)]+)", line)
    return m.group(1).strip() if m else None


def slice_rows(rows: list, t0: float, t1: float) -> list:
    return [r for r in rows if t0 <= r["t"] < t1]


# ---------------------------------------------------------------- /metrics ------------------------------------------------------------
METRIC_RETRACTED_REQS = "sglang:num_retracted_requests_total"
METRIC_RETRACTED_IN = "sglang:num_retracted_input_tokens_total"
METRIC_RETRACTED_OUT = "sglang:num_retracted_output_tokens_total"
METRIC_PROMPT_TOKENS = "sglang:prompt_tokens_total"                  # server-side count of prompt tokens (secondary denominator; absent -> None)
METRIC_RUNNING = "sglang:num_running_reqs"                           # always-on gauge: proof that the scrape saw a live SGLang /metrics body
RETRACT_COUNTERS = (METRIC_RETRACTED_REQS, METRIC_RETRACTED_IN, METRIC_RETRACTED_OUT)
ALWAYS_ON = (METRIC_RUNNING, METRIC_PROMPT_TOKENS)                   # present once the server has logged stats / completed a request -- i.e. after the warm-up that precedes every cell (audit r2); a Counter .labels() child exists only after its first inc()
METRICS = (METRIC_RETRACTED_REQS, METRIC_RETRACTED_IN, METRIC_RETRACTED_OUT, METRIC_PROMPT_TOKENS, METRIC_RUNNING)
_LAB = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_metrics(text: str) -> dict:
    """Sum over label sets of every registered metric present in a Prometheus text body: {name: float}.  A name that never appears is absent here.  The retraction
    counters are lazily created by SGLang (the first `.labels()` call is the first retraction, metrics_collector.py:885-890, scheduler.py:2599), so ABSENT counter + a
    present always-on metric (`scrape_ok`) means 0 retractions (audit r1 B1); with NO always-on metric the scrape is not a SGLang /metrics body at all."""
    out = {}
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        head, _, val = ln.rpartition(" ")
        name = head.partition("{")[0]
        if name in METRICS:
            try:
                out[name] = out.get(name, 0.0) + float(val)
            except ValueError:
                pass
        elif name.endswith("_created"):
            continue
    return out


def metrics_delta(m0: dict, m1: dict) -> dict:
    return {k: (m1[k] - m0.get(k, 0.0)) for k in m1}


def scrape_ok(m: dict) -> bool:
    """A scrape counts only when an always-on metric is present (the body is a live SGLang /metrics, not an empty or foreign body)."""
    return any(k in m for k in ALWAYS_ON)


def retract_delta(m0: dict, m1: dict) -> dict:
    """The three retraction counters' delta with absent = 0 (lazy counters), plus the registered always-on / request deltas when present."""
    out = {k: m1.get(k, 0.0) - m0.get(k, 0.0) for k in RETRACT_COUNTERS}
    for k in (METRIC_PROMPT_TOKENS,):
        if k in m1:
            out[k] = m1[k] - m0.get(k, 0.0)
    return out


def retract_lines_in(events: list, t0: float, t1: float) -> dict:
    """Log lines "#retracted_reqs: N" with N >= 1 stamped in [t0, t1]: {lines, n} (cross-check of the /metrics counters, audit r1 B1)."""
    ev = [e for e in events if e["kind"] == "retract" and (e["n"] or 0) >= 1 and e["t"] is not None and t0 <= e["t"] <= t1]
    return {"lines": len(ev), "n": sum(e["n"] for e in ev)}
