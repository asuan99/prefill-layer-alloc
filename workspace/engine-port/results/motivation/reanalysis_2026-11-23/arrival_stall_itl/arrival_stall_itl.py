#!/usr/bin/env python3
"""Arrival-time delivery stall vs per-request ITL p95 / goodput -- CPU re-analysis of archived client records (2026-11-23).

CPU only, archived raw only, uncited / unaudited.  Usage:
    python3 arrival_stall_itl.py            # writes values.json + figures/ next to this file

Reading rule (fixed before computing, from the task statement):
  every inspected cell: ITL-pass flips < 1 % of requests AND |goodput change| < 3 % (relative) AND no arm-order change
  -> "no effect (inspected range)"; anything over -> "effect" list; signature not visible -> "cannot confirm".

Definitions (all on the client chunk clock that the registered ITL uses):
  * token times T of a request = sent_s + ttft_ms/1000 + cumsum(token_itl_ms)/1000 (same perf_counter clock inside one replay).
  * arrival a: another request's sent_s (t_a) with input length L_a.  Window = intervals ENDING in (t_a, t_a + 0.30 s]
    (probe window [t_a - 0.05, t_a + 0.30]; intervals ending before t_a cannot carry an arrival effect).
  * baseline step b of stream j at arrival a = median of j's intervals ending in [t_a - 1.0, t_a - 0.05] (>= 5 needed),
    jitter d = max(2 ms, 3 * 1.4826 * MAD).
  * scanning j's window intervals in order, the FIRST interval with gap > b + d is the candidate k.
      STALL_BURST  : the interval right after k is < b - d (catch-up; delivery delayed then released, no token lost).
                     stall_end_ms = T_{k+1} - t_a (delivery time of the held token, comparable to the probe's
                     "handler entry - send"), excess_ms = gap_k - b, bundle = k .. last consecutive interval < b - d.
      GPU_SLOW     : k and the next 2 intervals all > b + d, no catch-up (decode step itself longer).
      PRE_EXISTING : the candidate interval began more than b + d before t_a (cannot be caused by this arrival).
      OTHER        : a candidate that is neither.   NONE: no candidate.
  * placebo windows: t_p = t_a - 0.6 s for every arrival with no arrival in [t_p - 0.4, t_p + 0.4]; same classifier.
  * counterfactual (long arrivals L >= 8192 only; sensitivity with L >= 4096):
      (i)  RESPREAD: every STALL_BURST bundle -> equal intervals with the same total time.
      (ii) DROP: every interval of j that overlaps [t_a - 0.05, t_a + 0.30] is removed.
    ITL p95 is recomputed with analyze.percentile; the campaign's own pass rule is applied (TTFT unchanged).
"""
from __future__ import annotations

import bisect
import collections
import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENG = HERE.parents[3]                       # .../workspace/engine-port
RES = ENG / "results"
sys.path.insert(0, str(ENG / "benchmarks"))
sys.path.insert(0, str(RES / "cap_char" / "policy_harness"))
from pdmux_eval.analyze import percentile  # noqa: E402  canonical percentile (linear, same as ph_verdict)
import ph_spec as P      # noqa: E402
import ph_verdict as V   # noqa: E402
import ph_analyze as A   # noqa: E402

WIN_PRE, WIN_POST = 0.05, 0.30
BASE_LO = 1.0
LONG = 8192
LONG_SENS = 4096
CAP2 = RES / "cap_char/policy_runs/pdmux-policy-cap2-e90e233-20261029023336/raw"
SQ = RES / "stock_quick/runs/pdmux-stock-quick-6dfe05d-20261102071129/raw"
M3_GLOB = str(RES / "multigpu/manual_retrieval/*/results/multigpu/m3_*/cells/*/requests.jsonl")
EXTRA = {
    "cap1_switch_control": sorted(glob.glob(str(RES / "cap_char/policy_runs/pdmux-policy-cap1-1217d68-20261028075615/switch_control/seg/*HI.jsonl"))),
    "gate_smoke_conc": sorted(glob.glob(str(RES / "engine_gate/pdmux-policy-gate-smoke-71f5006-20261028064810/*/conc_requests.jsonl"))),
}
PROBE_BG = RES / "xfer_load/probe_2026-11-22/raw/stall_disagg_d1"


# ------------------------------------------------------------------------------------------------ helpers
def token_times(r):
    if r.get("ttft_ms") is None or r.get("sent_s") is None:
        return []
    t = float(r["sent_s"]) + float(r["ttft_ms"]) / 1000.0
    out = [t]
    for g in r.get("token_itl_ms") or []:
        t += float(g) / 1000.0
        out.append(t)
    return out


def mad_jitter(vals):
    m = statistics.median(vals)
    mad = statistics.median([abs(v - m) for v in vals])
    return m, max(2.0, 3.0 * 1.4826 * mad)


def classify(T, t0, gaps_ms=None):
    """Classify stream token times T around reference time t0.  Returns dict or None (stream not usable)."""
    if len(T) < 8 or T[0] > t0 - BASE_LO or T[-1] < t0 + WIN_POST:
        return None
    if gaps_ms is None:
        gaps_ms = [(T[i + 1] - T[i]) * 1000.0 for i in range(len(T) - 1)]
    # interval i ends at T[i+1]
    lo = bisect.bisect_left(T, t0 - BASE_LO) - 1
    hi = bisect.bisect_right(T, t0 - WIN_PRE) - 1
    base = [gaps_ms[i] for i in range(max(lo, 0), hi) if T[i + 1] >= t0 - BASE_LO and T[i + 1] <= t0 - WIN_PRE]
    if len(base) < 5:
        return None
    b, d = mad_jitter(base)
    i0 = bisect.bisect_right(T, t0) - 1          # interval i0 ends at T[i0+1] > t0
    i1 = bisect.bisect_right(T, t0 + WIN_POST) - 1  # last interval ending <= t0 + WIN_POST is i1-1
    res = {"b": b, "d": d, "kind": "NONE", "first_idx": i0, "end_idx": i1}
    for k in range(max(i0, 0), min(i1, len(gaps_ms))):
        if gaps_ms[k] > b + d:
            if T[k] < t0 - (b + d) / 1000.0:
                # the long interval began before the arrival could act (a held token was last delivered >= one step
                # before t0 would be impossible) -> not attributable to this arrival
                res.update(kind="PRE_EXISTING", k=k, excess_ms=gaps_ms[k] - b, gap_ms=gaps_ms[k])
                break
            nxt = gaps_ms[k + 1] if k + 1 < len(gaps_ms) else None
            if nxt is not None and nxt < b - d:
                m = k + 1
                while m + 1 < len(gaps_ms) and gaps_ms[m + 1] < b - d:
                    m += 1
                res.update(kind="STALL_BURST", k=k, bundle=(k, m), excess_ms=gaps_ms[k] - b,
                           stall_end_ms=(T[k + 1] - t0) * 1000.0, n_catch=m - k, gap_ms=gaps_ms[k])
            elif k + 2 < len(gaps_ms) and all(g > b + d for g in gaps_ms[k:k + 3]):
                res.update(kind="GPU_SLOW", k=k, excess_ms=gaps_ms[k] - b, gap_ms=gaps_ms[k])
            else:
                res.update(kind="OTHER", k=k, excess_ms=gaps_ms[k] - b, gap_ms=gaps_ms[k])
            break
    return res


def fit(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    icpt = my - slope * mx
    ss_res = sum((y - (icpt + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"slope_ms_per_1k": slope * 1000.0, "intercept_ms": icpt, "r2": r2, "n": n}


def theil_sen(xs, ys, max_pts=800):
    import random
    pts = list(zip(xs, ys))
    if len(pts) < 3:
        return None
    rnd = random.Random(1)
    if len(pts) > max_pts:
        pts = rnd.sample(pts, max_pts)
    sl = [(y2 - y1) / (x2 - x1) for i, (x1, y1) in enumerate(pts) for (x2, y2) in pts[i + 1:] if x2 != x1]
    m = statistics.median(sl)
    b = statistics.median(y - m * x for x, y in pts)
    return {"slope_ms_per_1k": m * 1000.0, "intercept_ms": b, "n": len(pts)}


def p95(v):
    return percentile(v, 0.95) if v else math.nan


# ------------------------------------------------------------------------------------------------ per-run analysis
def analyze_run(reqs, itl_slo, pass_fn):
    """reqs: list of request dicts (trace_loadgen records).  Returns events, placebo events, counterfactual lists."""
    for r in reqs:
        r["_T"] = token_times(r)
        r["_G"] = [(r["_T"][i + 1] - r["_T"][i]) * 1000.0 for i in range(len(r["_T"]) - 1)]
    arrivals = sorted(((float(r["sent_s"]), int(r["input_tokens"]), r["request_id"]) for r in reqs if r.get("sent_s") is not None))
    times = [a[0] for a in arrivals]
    events, placebo = [], []
    resp = {}          # request_id -> list of (bundle start, bundle end) for RESPREAD (L >= LONG)
    resp_sens = {}
    drop = collections.defaultdict(set)
    drop_sens = collections.defaultdict(set)
    act = sorted((r for r in reqs if len(r["_T"]) >= 8), key=lambda r: r["_T"][0])
    starts = [r["_T"][0] for r in act]

    def active(t0):
        # streams with first token <= t0 - BASE_LO and last token >= t0 + WIN_POST (classify re-checks)
        k = bisect.bisect_right(starts, t0 - BASE_LO)
        return [r for r in act[:k] if r["_T"][-1] >= t0 + WIN_POST]

    for (ta, L, rid) in arrivals:
        per = []
        for j in active(ta):
            if j["request_id"] == rid:
                continue
            c = classify(j["_T"], ta, j["_G"])
            if c is None:
                continue
            c["stream"] = j["request_id"]
            per.append(c)
            T = j["_T"]
            if L >= LONG_SENS:
                if c["kind"] == "STALL_BURST":
                    resp_sens.setdefault(j["request_id"], set()).add(c["bundle"])
                    if L >= LONG:
                        resp.setdefault(j["request_id"], set()).add(c["bundle"])
                # intervals overlapping [ta - pre, ta + post]
                a_ = bisect.bisect_left(T, ta - WIN_PRE)          # first token time >= ta - pre
                z_ = bisect.bisect_right(T, ta + WIN_POST)
                for i in range(max(a_ - 1, 0), min(z_, len(T) - 1)):
                    if T[i + 1] > ta - WIN_PRE and T[i] < ta + WIN_POST:
                        drop_sens[j["request_id"]].add(i)
                        if L >= LONG:
                            drop[j["request_id"]].add(i)
        k0 = bisect.bisect_left(times, ta - 0.5)
        k1 = bisect.bisect_right(times, ta + 0.5)
        events.append({"t_a": ta, "L": L, "rid": rid, "streams": per, "isolated": (k1 - k0) == 1})
        tp = ta - 0.6
        k = bisect.bisect_left(times, tp - 0.4)
        if tp > 0 and not (k < len(times) and times[k] <= tp + 0.4):
            pp = [c for c in (classify(j["_T"], tp, j["_G"]) for j in active(tp) if j["request_id"] != rid) if c is not None]
            placebo.append({"t_p": tp, "L_next": L, "streams": pp})
    return events, placebo, resp, resp_sens, drop, drop_sens


def respread(itl, bundles):
    v = list(itl)
    for (s, e) in sorted(bundles):
        seg = v[s:e + 1]
        m = sum(seg) / len(seg)
        v[s:e + 1] = [m] * len(seg)
    return v


def counterfactual(reqs, resp, drop):
    out = {}
    for r in reqs:
        itl = list(r.get("token_itl_ms") or [])
        rid = r["request_id"]
        out[rid] = {
            "orig": itl,
            "respread": respread(itl, resp.get(rid, ())) if rid in resp else itl,
            "drop": [g for i, g in enumerate(itl) if i not in drop.get(rid, ())] if rid in drop else itl,
        }
    return out


def nbin(n):
    return "<20" if n < 20 else "20-63" if n < 64 else "64-255" if n < 256 else ">=256"


# ------------------------------------------------------------------------------------------------ campaigns
def load_jsonl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def campaign_cap2():
    runs = A.load_runs(CAP2)
    floor = json.load(open(CAP2 / "floor.json"))["floor_ms"]
    ttft = P.W3_TTFT_K * floor
    seg = {}
    for p in glob.glob(str(CAP2 / "segments/*/*.jsonl")):
        for r in load_jsonl(p):
            seg[r["request_id"]] = r
    cells = []
    for r in runs:
        reqs = []
        for s in r["segments"]:
            for q in s["requests"]:
                x = dict(seg[q["request_id"]])
                assert x["token_itl_ms"] == q["token_itl_ms"]
                reqs.append(x)
        cells.append({"run": r, "reqs": reqs, "arm": f"D{r['arm']['D']}", "rate": r["spec"]["rate"], "seed": r["seed"],
                      "duration_s": sum(s["duration_s"] for s in r["segments"]), "group": (r["spec"]["rate"], r["seed"])})
    return {"name": "cap2_W3", "job": "pdmux-policy-cap2-e90e233-20261029023336", "itl_slo": P.ITL_MS, "ttft_slo": ttft,
            "pass": lambda q, itl: V.req_good(dict(q, token_itl_ms=itl), ttft, P.ITL_MS), "cells": cells, "runs": runs}


def campaign_sq():
    floor_cap2 = json.load(open(CAP2 / "floor.json"))["floor_ms"]
    ttft = P.W3_TTFT_K * floor_cap2               # RESULT_stock_quick: scored with the CAP2 SLO 2814.84 ms
    cells = []
    for p in sorted(glob.glob(str(SQ / "runs/*W3*.json"))):
        r = json.load(open(p))
        seg = {}
        for s in r["segments"]:
            for x in load_jsonl(SQ / "segments" / s["segment_id"] / f"{s['segment_id']}.jsonl"):
                seg[x["request_id"]] = x
        reqs = [seg[q["request_id"]] for s in r["segments"] for q in s["requests"]]
        cells.append({"run": r, "reqs": reqs, "arm": r["arm"] if isinstance(r["arm"], str) else str(r["arm"]),
                      "rate": r["spec"]["rate"], "seed": r["seed"], "duration_s": sum(s["duration_s"] for s in r["segments"]),
                      "group": (r["spec"]["rate"], r["seed"])})
    return {"name": "stock_quick_W3", "job": "pdmux-stock-quick-6dfe05d-20261102071129", "itl_slo": P.ITL_MS, "ttft_slo": ttft,
            "pass": lambda q, itl: V.req_good(dict(q, token_itl_ms=itl), ttft, P.ITL_MS), "cells": cells}


def campaign_m3():
    cells = []
    for p in sorted(glob.glob(M3_GLOB)):
        cd = Path(p).parent
        cj = json.load(open(cd / "cell.json"))
        sm = json.load(open(cd / "summary.json"))
        job = p.split("/manual_retrieval/")[1].split("/")[0]
        reqs = load_jsonl(p)
        cells.append({"reqs": reqs, "arm": cj["arm"], "rate": cj.get("offered"), "seed": cj["seed"], "duration_s": sm["duration_s"],
                      "group": (job, cj["config"], cj["shape"], cj["rung"], cj["seed"], cj.get("ext", 0), cj.get("round")),
                      "job": job, "cell_id": cj["cell_id"]})
    # registered M3 judgment is lambda*_thr (no ITL); ITL predicate p95 <= 50 ms is used only in the failure decomposition.
    # TTFT term is left out on purpose (PREREG rev12: the loadgen's TTFT-3s goodput must not be cited) -> ITL predicate only.
    def itl_pass(q, itl):
        if q.get("error") or q.get("ttft_ms") is None:
            return False
        return (not itl) or percentile(itl, 0.95) <= 50.0
    return {"name": "m3_multigpu", "job": "4 Jobs (2106f42/213df1b/3167f74/e559c64)", "itl_slo": 50.0, "ttft_slo": None,
            "pass": itl_pass, "cells": cells}


def campaign_extra(name, files):
    cells = []
    for p in files:
        reqs = load_jsonl(p)
        dur = max(r["completion_s"] for r in reqs) - min(r["sent_s"] for r in reqs)
        cells.append({"reqs": reqs, "arm": Path(p).parent.name if name == "gate_smoke_conc" else Path(p).stem, "rate": None,
                      "seed": None, "duration_s": dur, "group": ("one",)})

    def itl_pass(q, itl):
        if q.get("error") or q.get("ttft_ms") is None:
            return False
        return (not itl) or percentile(itl, 0.95) <= P.ITL_MS
    return {"name": name, "job": Path(files[0]).parts[-4] if files else "", "itl_slo": P.ITL_MS, "ttft_slo": None,
            "pass": itl_pass, "cells": cells, "descriptive_only": True}


# ------------------------------------------------------------------------------------------------ probe positive control
def probe_positive_control():
    """Probe background streams (chunk-level ns stamps, 8 streams/epoch, arrival log not in the local archive):
    co-stall events = instants where >= 6 of 8 streams have a gap > b + d whose next interval < b - d, within 5 ms."""
    import gzip
    out = {"epochs": 0, "events": [], "note": "arrival log (arrivals.jsonl) is not in the local archive; detector validity only"}
    for sub in ("bg_len", "bg_text"):
        for f in sorted(glob.glob(str(PROBE_BG / sub / "bg_b8_e*.jsonl.gz"))):
            streams = [json.loads(x) for x in gzip.open(f, "rt")]
            out["epochs"] += 1
            marks = []
            for s in streams:
                T, last = [], 0
                for t_ns, n in s["chunks"]:
                    T.extend([t_ns / 1e9] * (n - last))
                    last = n
                g = [(T[i + 1] - T[i]) * 1000 for i in range(len(T) - 1)]
                if len(g) < 50:
                    continue
                b, d = mad_jitter(g)
                for i in range(len(g) - 1):
                    if g[i] > b + d and g[i + 1] < b - d:
                        marks.append((T[i + 1], g[i] - b, s.get("i")))
            marks.sort()
            i = 0
            while i < len(marks):
                j = i
                while j + 1 < len(marks) and marks[j + 1][0] - marks[i][0] < 0.005:
                    j += 1
                grp = marks[i:j + 1]
                if len({m[2] for m in grp}) >= 6:
                    out["events"].append({"set": sub, "file": Path(f).name, "t": grp[0][0],
                                          "excess_ms_median": statistics.median(m[1] for m in grp), "n_streams": len({m[2] for m in grp})})
                i = j + 1
    ex = [e["excess_ms_median"] for e in out["events"]]
    out["n_events"] = len(ex)
    out["excess_ms_quantiles"] = {q: percentile(ex, q) for q in (0.05, 0.5, 0.95)} if ex else None
    return out


# ------------------------------------------------------------------------------------------------ main
def summarize_campaign(C):
    itl_slo = C["itl_slo"]
    rows = []
    sig = collections.Counter()
    sig_by_bin = collections.defaultdict(collections.Counter)
    plc = collections.Counter()
    arr_pts = []         # (L, median stall_end_ms over streams with STALL_BURST, fraction of streams w/ STALL_BURST, n_streams)
    exc_pts = []
    flips_by_bin = collections.defaultdict(lambda: collections.Counter())
    skipped = 0
    for cell in C["cells"]:
        reqs = cell["reqs"]
        if not any(int(q["input_tokens"]) >= LONG_SENS for q in reqs):
            skipped += 1                  # no arrival >= 4k: counterfactual is the identity
            continue
        ev, pl, resp, resp_s, drop, drop_s = analyze_run(reqs, itl_slo, C["pass"])
        for e in ev:
            ks = [s["kind"] for s in e["streams"]]
            if not ks:
                continue
            lb = "<4k" if e["L"] < 4096 else "4k-8k" if e["L"] < 8192 else "8k-12k" if e["L"] < 12288 else ">=12k"
            for k in ks:
                sig[(lb, k)] += 1
                sig_by_bin[lb][k] += 1
            sb = [s for s in e["streams"] if s["kind"] == "STALL_BURST"]
            if sb:
                arr_pts.append({"L": e["L"], "isolated": e["isolated"], "stall_end_ms": statistics.median(s["stall_end_ms"] for s in sb),
                                "excess_ms": statistics.median(s["excess_ms"] for s in sb),
                                "frac_streams": len(sb) / len(ks), "n_streams": len(ks)})
            else:
                arr_pts.append({"L": e["L"], "isolated": e["isolated"], "stall_end_ms": None, "excess_ms": None, "frac_streams": 0.0, "n_streams": len(ks)})
        for p_ in pl:
            for s in p_["streams"]:
                plc[s["kind"]] += 1
        cf = counterfactual(reqs, resp, drop)
        cf_s = counterfactual(reqs, resp_s, drop_s)
        n = len(reqs)
        good = {"orig": 0, "respread": 0, "drop": 0, "respread_4k": 0, "drop_4k": 0}
        itl_flip = {"respread": [0, 0], "drop": [0, 0], "respread_4k": [0, 0], "drop_4k": [0, 0]}   # [fail->pass, pass->fail]
        p95_shift = []
        cover = []
        flipped_p95 = {"respread": [], "drop": []}
        for q in reqs:
            rid = q["request_id"]
            o = cf[rid]["orig"]
            po = C["pass"](q, o)
            good["orig"] += po
            nb = nbin(len(o))
            flips_by_bin[nb]["n"] += 1
            for key, src, var in (("respread", cf, "respread"), ("drop", cf, "drop"), ("respread_4k", cf_s, "respread"), ("drop_4k", cf_s, "drop")):
                v = src[rid][var]
                pv = C["pass"](q, v)
                good[key] += pv
                itl_o = (not o) or p95(o) <= itl_slo
                itl_v = (not v) or p95(v) <= itl_slo
                if itl_o != itl_v:
                    itl_flip[key][0 if itl_v else 1] += 1
                    flips_by_bin[nb][key] += 1
                    if key in flipped_p95:
                        flipped_p95[key].append([len(o), p95(o) if o else None, p95(v) if v else None])
            if o:
                cover.append(1.0 - len(cf[rid]["drop"]) / len(o))
            if o and cf[rid]["respread"] is not o:
                p95_shift.append(p95(cf[rid]["respread"]) - p95(o))
        rows.append({"arm": cell["arm"], "rate": cell["rate"], "seed": cell["seed"], "group": list(map(str, cell["group"])),
                     "cell_id": cell.get("cell_id"), "n": n, "duration_s": cell["duration_s"], "good": good, "itl_flip": itl_flip,
                     "n_long_arrivals": sum(1 for q in reqs if q["input_tokens"] >= LONG),
                     "drop_coverage": {"median": statistics.median(cover) if cover else None,
                                       "p90": percentile(cover, 0.9) if cover else None},
                     "flipped_p95": flipped_p95,
                     "ttft_le_3s_frac_gate_only": (sum(1 for q in reqs if q.get("ttft_ms") is not None and q["ttft_ms"] <= 3000.0) / n),
                     "ttft_pass_frac": (sum(1 for q in reqs if q.get("ttft_ms") is not None and C["ttft_slo"] is not None
                                            and q["ttft_ms"] <= C["ttft_slo"]) / n) if C["ttft_slo"] else None,
                     "p95_shift_respread_ms": {"n": len(p95_shift), "max": max(p95_shift) if p95_shift else 0.0,
                                               "min": min(p95_shift) if p95_shift else 0.0}})
        for q in reqs:
            q.pop("_T", None)
            q.pop("_G", None)
        cell["_cf"] = (cf, cf_s)
    # slope fits on arrivals with signature
    pts = [p for p in arr_pts if p["stall_end_ms"] is not None]
    f_end = fit([p["L"] for p in pts], [p["stall_end_ms"] for p in pts])
    f_exc = fit([p["L"] for p in pts], [p["excess_ms"] for p in pts])
    iso = [p for p in pts if p["isolated"]]
    f_iso = fit([p["L"] for p in iso], [p["stall_end_ms"] for p in iso])
    ts_iso = theil_sen([p["L"] for p in iso], [p["stall_end_ms"] for p in iso])
    binmed = []
    for lo in range(0, 18000, 2000):
        q = [p["stall_end_ms"] for p in iso if lo <= p["L"] < lo + 2000]
        allq = [p for p in arr_pts if p["isolated"] and lo <= p["L"] < lo + 2000]
        if allq:
            binmed.append({"L_lo": lo, "L_hi": lo + 2000, "n_isolated_arrivals": len(allq), "n_with_signature": len(q),
                           "stall_end_median_ms": statistics.median(q) if q else None,
                           "stall_end_q25_ms": percentile(q, 0.25) if q else None, "stall_end_q75_ms": percentile(q, 0.75) if q else None,
                           "mean_frac_streams": statistics.fmean(p["frac_streams"] for p in allq)})
    f_bin = fit([(b["L_lo"] + b["L_hi"]) / 2 for b in binmed if b["n_with_signature"] >= 5],
                [b["stall_end_median_ms"] for b in binmed if b["n_with_signature"] >= 5])
    det = {}
    for lb in ("<4k", "4k-8k", "8k-12k", ">=12k"):
        c = sig_by_bin.get(lb, collections.Counter())
        tot = sum(c.values())
        det[lb] = {"n_stream_windows": tot, **{k: c[k] for k in ("STALL_BURST", "GPU_SLOW", "OTHER", "PRE_EXISTING", "NONE")},
                   "stall_burst_frac": (c["STALL_BURST"] / tot) if tot else None,
                   "gpu_slow_frac": (c["GPU_SLOW"] / tot) if tot else None}
    ptot = sum(plc.values())
    det["placebo"] = {"n_stream_windows": ptot, **{k: plc[k] for k in ("STALL_BURST", "GPU_SLOW", "OTHER", "PRE_EXISTING", "NONE")},
                      "stall_burst_frac": (plc["STALL_BURST"] / ptot) if ptot else None,
                      "gpu_slow_frac": (plc["GPU_SLOW"] / ptot) if ptot else None}
    det["skipped_cells_no_arrival_ge_4k"] = skipped
    return rows, det, {"stall_end_vs_L": f_end, "excess_vs_L": f_exc, "isolated_ols": f_iso, "isolated_theil_sen": ts_iso,
                       "isolated_bin_median_fit": f_bin, "isolated_bins": binmed, "n_isolated_with_signature": len(iso), "n_arrivals_total": len(arr_pts),
                       "n_arrivals_with_signature": len(pts)}, arr_pts, {k: dict(v) for k, v in flips_by_bin.items()}


def reading_rule(C, rows):
    out = {"cells_over": [], "max_flip_frac": 0.0, "max_goodput_rel": 0.0,
           "per_cf": {k: {"n_cells_over": 0, "max_flip_frac": 0.0, "max_goodput_rel": 0.0} for k in ("respread", "drop")}}
    for r in rows:
        for key in ("respread", "drop"):
            f = sum(r["itl_flip"][key]) / r["n"] if r["n"] else 0.0
            g0 = r["good"]["orig"]
            rel = (r["good"][key] - g0) / g0 if g0 else (math.inf if r["good"][key] else 0.0)
            out["max_flip_frac"] = max(out["max_flip_frac"], f)
            out["max_goodput_rel"] = max(out["max_goodput_rel"], abs(rel))
            pc = out["per_cf"][key]
            pc["max_flip_frac"] = max(pc["max_flip_frac"], f)
            pc["max_goodput_rel"] = max(pc["max_goodput_rel"], abs(rel))
            if f >= 0.01 or abs(rel) >= 0.03:
                pc["n_cells_over"] += 1
                out["cells_over"].append({"arm": r["arm"], "rate": r["rate"], "seed": r["seed"], "cf": key, "flip_frac": f,
                                          "good_orig": g0, "good_cf": r["good"][key], "goodput_rel": rel, "n": r["n"],
                                          "cell_id": r.get("cell_id"), "group": r["group"]})
    return out


def arm_order(rows, key):
    """Within each group (same trace: rate, seed [+job/config/shape/rung]) rank arms by good count; report changes."""
    grp = collections.defaultdict(list)
    for r in rows:
        grp[tuple(r["group"])].append(r)
    changes = []
    for g, rs in grp.items():
        if len({r["arm"] for r in rs}) < 2:
            continue
        o = sorted(rs, key=lambda r: (-r["good"]["orig"], r["arm"]))
        c = sorted(rs, key=lambda r: (-r["good"][key], r["arm"]))
        # compare strict order relations only (ties in either are not counted as a change unless the strict order inverts)
        inv = []
        for i in range(len(rs)):
            for j in range(len(rs)):
                a, b = rs[i], rs[j]
                if a["good"]["orig"] > b["good"]["orig"] and a["good"][key] < b["good"][key]:
                    inv.append((a["arm"], b["arm"]))
        if inv:
            changes.append({"group": list(g), "inversions": inv,
                            "orig": {r["arm"]: r["good"]["orig"] for r in rs}, "cf": {r["arm"]: r["good"][key] for r in rs}})
    return {"n_groups": sum(1 for g, rs in grp.items() if len({r['arm'] for r in rs}) >= 2), "changes": changes}


def cap2_capacity(C):
    """Re-run the sealed harness capacity routine (ph_analyze.cap_addendum) on counterfactual ITL lists."""
    out = {}
    floor = json.load(open(CAP2 / "floor.json"))["floor_ms"]
    base = A.cap_addendum(C["runs"], "W3", floor_ms=floor)
    out["orig"] = {"lambda_star": base["lambda_star"], "best_D": base["best_D"], "status": base["status"],
                   "per_D": {str(D): {"capacity": v["capacity"], "first_fail": v["first_fail"],
                                      "attainment": {str(k): a for k, a in v["attainment"].items()}} for D, v in base["per_D"].items()}}
    cfmap = {}
    for cell in C["cells"]:
        if "_cf" not in cell:
            continue
        cf, cf_s = cell["_cf"]
        for rid, d in cf.items():
            cfmap[rid] = (d, cf_s[rid])
    for key, idx, var in (("respread", 0, "respread"), ("drop", 0, "drop"), ("respread_4k", 1, "respread"), ("drop_4k", 1, "drop")):
        runs2 = json.loads(json.dumps(C["runs"]))
        for r in runs2:
            for s in r["segments"]:
                for q in s["requests"]:
                    if q["request_id"] in cfmap:
                        q["token_itl_ms"] = cfmap[q["request_id"]][idx][var]
        a = A.cap_addendum(runs2, "W3", floor_ms=floor)
        out[key] = {"lambda_star": a["lambda_star"], "best_D": a["best_D"], "status": a["status"],
                    "per_D": {str(D): {"capacity": v["capacity"], "first_fail": v["first_fail"],
                                       "attainment": {str(k): x for k, x in v["attainment"].items()}} for D, v in a["per_D"].items()}}
    return out


def figures(allpts, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        return {"error": repr(e)}
    outdir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = {"cap2_W3": "tab:blue", "stock_quick_W3": "tab:orange", "m3_multigpu": "tab:green",
              "cap1_switch_control": "tab:purple", "gate_smoke_conc": "tab:red"}
    for name, pts in allpts.items():
        p = [x for x in pts if x["stall_end_ms"] is not None and x.get("isolated")]
        if p:
            ax[0].scatter([x["L"] / 1000 for x in p], [x["stall_end_ms"] for x in p], s=5, alpha=0.3, label=f"{name} (n={len(p)})",
                          color=colors.get(name))
    xs = [i for i in range(0, 17)]
    ax[0].plot(xs, [14.1 + 1.25 * x for x in xs], "k--", lw=1, label="probe stall fit (1.25 ms/1k + 14.1, Workspace, ref only)")
    ax[0].plot(xs, [5.6 + 1.27 * x for x in xs], "k:", lw=1, label="probe handler-entry fit (1.27 ms/1k + 5.6)")
    ax[0].set_ylim(0, 80)
    ax[0].set_xlabel("arriving request input length (k tokens)")
    ax[0].set_ylabel("held-token delivery time after arrival (ms)\n(median over streams with stall+catch-up)")
    ax[0].set_title("Isolated arrivals (no other arrival within 0.5 s)\nwith stall+catch-up signature")
    ax[0].legend(fontsize=7)
    # detection fraction by length bin
    bins = [(0, 4096), (4096, 8192), (8192, 12288), (12288, 10**9)]
    labels = ["<4k", "4k-8k", "8k-12k", ">=12k"]
    w = 0.8 / max(1, len(allpts))
    for i, (name, pts) in enumerate(allpts.items()):
        fr = []
        for lo, hi in bins:
            q = [x["frac_streams"] for x in pts if lo <= x["L"] < hi]
            fr.append(statistics.fmean(q) if q else float("nan"))
        ax[1].bar([k + i * w for k in range(4)], fr, width=w, label=name, color=colors.get(name))
    ax[1].set_xticks([k + 0.4 - w / 2 for k in range(4)])
    ax[1].set_xticklabels(labels)
    ax[1].set_ylabel("mean fraction of decoding streams\nwith stall+catch-up in the window")
    ax[1].set_title("Signature frequency by arriving input length")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    p = outdir / "arrival_stall_vs_length.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return {"figure": str(p)}


def main():
    camps = [campaign_cap2(), campaign_sq(), campaign_m3()] + [campaign_extra(k, v) for k, v in EXTRA.items() if v]
    out = {"meta": {"date": "2026-11-23", "status": "CPU re-analysis, unaudited, not citable",
                    "window_s": [-WIN_PRE, WIN_POST], "baseline_s": [-BASE_LO, -WIN_PRE], "long_threshold": LONG,
                    "sens_threshold": LONG_SENS}, "campaigns": {}}
    allpts = {}
    for C in camps:
        rows, det, fits, pts, fb = summarize_campaign(C)
        rr = reading_rule(C, rows)
        ao = {k: arm_order(rows, k) for k in ("respread", "drop")}
        tot_n = sum(r["n"] for r in rows)
        agg = {}
        for key in ("respread", "drop", "respread_4k", "drop_4k"):
            agg[key] = {"itl_fail_to_pass": sum(r["itl_flip"][key][0] for r in rows),
                        "itl_pass_to_fail": sum(r["itl_flip"][key][1] for r in rows),
                        "good_orig": sum(r["good"]["orig"] for r in rows), "good_cf": sum(r["good"][key] for r in rows)}
        entry = {"job": C["job"], "itl_slo_ms": C["itl_slo"], "ttft_slo_ms": C["ttft_slo"], "n_cells": len(rows), "n_requests": tot_n,
                 "detection": det, "fits": fits, "aggregate": agg, "reading_rule": rr, "arm_order": ao,
                 "flips_by_output_bin": fb, "cells": rows, "descriptive_only": C.get("descriptive_only", False)}
        if C["name"] == "cap2_W3":
            entry["capacity_recompute"] = cap2_capacity(C)
        out["campaigns"][C["name"]] = entry
        allpts[C["name"]] = pts
        print(C["name"], "cells", len(rows), "req", tot_n, "sig_frac>=8k",
              {k: (det[k]["stall_burst_frac"], det[k]["gpu_slow_frac"]) for k in det if isinstance(det[k], dict)}, "fit_iso_TS", fits["isolated_theil_sen"], "fit_bin", fits["isolated_bin_median_fit"],
              "max_flip", rr["max_flip_frac"], "max_rel", rr["max_goodput_rel"], "over", len(rr["cells_over"]),
              "order_changes", {k: len(v["changes"]) for k, v in ao.items()}, flush=True)
    out["probe_positive_control"] = probe_positive_control()
    print("probe", out["probe_positive_control"]["n_events"], out["probe_positive_control"]["excess_ms_quantiles"])
    out["figures"] = figures(allpts, HERE / "figures")
    # only isolated arrivals are kept in the file (all-arrival counts are in each campaign's "fits"/"detection")
    out["arrival_points_isolated"] = {k: [p for p in v if p.get("isolated")] for k, v in allpts.items()}
    with open(HERE / "values.json", "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
