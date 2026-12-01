#!/usr/bin/env python3
"""Event-to-event and boot-to-boot sd of the client-chunk join_extra_ms of the earlier Job (xfer_load, NVLink), read-only.  Source: raw/boots/XLOAD_b*_<model>_nvlink.attempt0/
events.jsonl (R_event records) + bg/*.jsonl.gz, through the sealed xl_analyze.r_boot (field join_extra_ms of its per-event records).  Usage: measure_sd.py RAW_DIR"""
import json, os, sys, statistics as st
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import xg_spec as G  # noqa
import xl_analyze as XA  # noqa
raw = sys.argv[1]
plan = json.load(open(f"{raw}/plan.json"))["plan"]
rec = {}
for b in plan["boots"]:
    if b["path"] != "nvlink":
        continue
    p = XA.last_ok_attempt(__import__("pathlib").Path(raw) / "boots", b["boot_id"])
    if p is None:
        continue
    ev = XA.read_events(p)
    ptxt = (p / "prefill.log").read_text(errors="replace") if (p / "prefill.log").exists() else ""
    rts = XA.parse_req_time_stats(ptxt)
    for r in XA.r_boot(ev, XA.read_bg(p), rts, frozenset(), b["boot_id"]):
        if r.get("join_extra_ms") is not None and r["b"] > 0:
            rec.setdefault((b["model"], b["boot_id"], r["b"], r["L"]), []).append(r["join_extra_ms"])
out = {}
for model in ("a31", "nano"):
    within, n = [], 0
    for (m, bid, b, L), v in rec.items():
        if m == model and len(v) >= 2:
            within.append((st.variance(v), len(v) - 1)); n += len(v)
    pooled = (sum(a * d for a, d in within) / sum(d for _, d in within)) ** 0.5
    # boot-to-boot: per (b, L) the two boot means; sd of their difference / sqrt2
    diffs = {}
    for (m, bid, b, L), v in rec.items():
        if m == model:
            diffs.setdefault((b, L), []).append(sum(v) / len(v))
    bsd = [abs(x[0] - x[1]) / 2 ** 0.5 for x in diffs.values() if len(x) == 2]
    # difference 32k-4k per boot and b
    dd = {}
    for (m, bid, b, L), v in rec.items():
        if m == model:
            dd.setdefault((bid, b), {})[L] = sum(v) / len(v)
    d32 = {k: x[32768] - x[4096] for k, x in dd.items() if 4096 in x and 32768 in x}
    out[model] = {"event_sd_within_cell_pooled_ms": pooled, "n_events": n, "n_cells": len(within),
                  "event_sd_by_L": {L: (sum(st.variance(v) * (len(v) - 1) for (m, bid, b, LL), v in rec.items() if m == model and LL == L and len(v) > 1) /
                                        sum(len(v) - 1 for (m, bid, b, LL), v in rec.items() if m == model and LL == L and len(v) > 1)) ** 0.5 for L in (4096, 32768)},
                  "boot_to_boot_sd_of_cell_mean_ms_rms": (sum(x * x for x in bsd) / len(bsd)) ** 0.5 if bsd else None, "n_boot_pairs": len(bsd),
                  "diff32_4k_by_boot_b": {f"{k[0]}|b{k[1]}": round(v, 3) for k, v in sorted(d32.items())}}
print(json.dumps(out, indent=1, default=str))
