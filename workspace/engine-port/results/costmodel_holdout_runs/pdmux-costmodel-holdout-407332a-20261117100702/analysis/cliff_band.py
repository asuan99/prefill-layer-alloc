#!/usr/bin/env python3
"""Descriptive only (metric cliff, gate 6): attainment of the boundary rungs if the TTFT threshold were 0.95x / 1.05x the
registered 3000 ms, and seed-level mean/SD of attainment.  Not a rescoring: the registered verdict uses 3000 ms only."""
import json, math, os, statistics, sys
from pathlib import Path
HERE = Path(os.path.abspath(__file__)).parent
RAW = HERE.parent / "raw"
def pct(xs, q):
    v = sorted(xs); pos = (len(v) - 1) * q; lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] if lo == hi else v[lo] + (v[hi] - v[lo]) * (pos - lo)
def good(r, last, ttft):
    if r.get("error") or r.get("ttft_ms") is None: return False
    if r.get("completion_s") is not None and r["completion_s"] > last + 120: return False
    if r["ttft_ms"] > ttft: return False
    x = r.get("token_itl_ms") or []
    return (not x) or pct(x, .95) <= 60
out = {}
for D, rates in ((16, ("2.07", "2.3805")), (24, ("3.1482", "3.6204")), (34, ("4.1635", "4.788", "5.5062")),
                 (44, ("4.788", "5.5062")), (64, ("4.788", "5.5062"))):
    for rt in rates:
        row = {}
        per = []
        for f in (0.95, 1.0, 1.05):
            n = g = 0
            for s in (301, 302, 303, 304):
                p = RAW / "runs" / f"HOLDW1_D{D}_r{rt}_s{s}.json"
                reqs = [r for sg in json.loads(p.read_text())["segments"] for r in sg["requests"]]
                last = max(r["scheduled_arrival_s"] for r in reqs)
                gs = sum(good(r, last, 3000 * f) for r in reqs)
                n += len(reqs); g += gs
                if f == 1.0: per.append(gs / len(reqs))
            row[f"ttft_x{f}"] = g / n
        row["seed_mean"] = statistics.fmean(per); row["seed_sd"] = statistics.stdev(per)
        out[f"D{D}@{rt}"] = row
        print(D, rt, {k: round(v, 4) for k, v in row.items()})
(HERE / "cliff_band.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
