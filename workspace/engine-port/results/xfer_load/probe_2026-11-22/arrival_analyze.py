#!/usr/bin/env python3
"""Arrival-stall analysis (REFERENCE ONLY): around the send time of a long request (decode server only, separate process) or of a harness R event,
the longest gap between consecutive chunks of any bg stream, and the pooled step in [t_send, t_send+0.3 s] relative to the local baseline."""
import gzip, json, os, sys, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(os.path.abspath(__file__)).parent.parent))
import xl_analyze as A
raw = Path(sys.argv[1]); out = []
ev = A.read_events(raw)
def load(f):
    with gzip.open(f, "rt") as fh: return [json.loads(x) for x in fh]
def stats(recs, ts, tag, L, extra=None):
    cv = [A.curve(r["chunks"]) for r in recs]; cv = [c for c in cv if c[0]]
    base = A.window_step(cv, ts - 2.5, ts - 0.3)
    gaps = []
    for r in recs:
        c = [t / 1e9 for t, n in r["chunks"] if ts - 0.05 <= t / 1e9 <= ts + 0.6]
        g = max([y - x for x, y in zip(c, c[1:])] or [0])
        gaps.append(g * 1e3)
    base_gaps = []
    for r in recs:
        c = [t / 1e9 for t, n in r["chunks"] if ts - 2.5 <= t / 1e9 <= ts - 0.3]
        base_gaps.append(max([y - x for x, y in zip(c, c[1:])] or [0]) * 1e3)
    s03 = A.window_step(cv, ts, ts + 0.3)
    row = {"kind": tag, "L": L, "base_step_ms": base * 1e3 if base else None, "max_gap_ms_median_over_streams": st.median(gaps), "max_gap_ms_max": max(gaps),
           "baseline_max_gap_ms_median": st.median(base_gaps), "rel_step_t_send_to_+0.3s": (s03 / base - 1) if (s03 and base) else None}
    if extra: row.update(extra)
    out.append(row)
if (raw / "bg_arrival").exists():
    files = {int(f.name.split("_e")[1].split(".")[0]): load(f) for f in (raw / "bg_arrival").glob("bg_b8_e*.jsonl.gz")}
    for e in ev:
        if e.get("kind") == "ARR_EVENT" and e["epoch"] in files:
            stats(files[e["epoch"]], e["t_send_ns"] / 1e9, "ARRIVAL_decode_only_sep_process", e["L"], {"i": e["i"], "abort": e["abort_status"]})
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
for r in out: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
