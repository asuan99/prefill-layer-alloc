#!/usr/bin/env python3
"""Post-hoc descriptive analysis of the D* r1 hold-out Job (result-analyst, 2026-11-18).  CPU only.

NOT the sealed analyzer.  The registered HIT/MISS values are those of `ch_analyze.py` (holdout_result.json).  This
script (1) recomputes every rung from the raw SEGMENT files (`raw/segments/<cell>/*.jsonl`, independent of the run
records and of the sealed code path; own percentile, same linear-interpolation definition), (2) adds clk columns parsed
as UTC (the sealed analyzer parses the nvidia-smi timestamps in the local time zone, so on a KST machine every cell
window gets 0 samples and the rung rows carry no `clk` block), (3) describes seed 303, (4) leave-one-seed-out
sensitivity of brackets and H-items, using the sealed scoring functions with the seed list replaced in memory only.

  python3 extra_analysis.py   (paths are fixed relative to this file)
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import statistics
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
JOB = HERE.parent
RAW = JOB / "raw"
REPO = HERE.parents[5]
HOLD = REPO / "workspace/engine-port/results/costmodel_holdout"
META = HOLD / "vessl" / JOB.name / "meta"
PRED = REPO / "reports/cost_model/dstar/r1/holdout_w1_predictions.json"

TTFT_MS, ITL_MS, DRAIN_S, ATTAIN, CLIFF = 3000.0, 60.0, 120.0, 0.90, 0.05
RUNGS = tuple(round(1.8 * 1.15 ** k, 4) for k in range(10))
SEEDS = (301, 302, 303, 304)
D_GRID = (16, 24, 34, 44, 64)


def pct(xs, q):
    v = sorted(float(x) for x in xs)
    if not v:
        return None
    pos = (len(v) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] if lo == hi else v[lo] + (v[hi] - v[lo]) * (pos - lo)


def p3(xs):
    return {"p50": pct(xs, .5), "p95": pct(xs, .95), "p99": pct(xs, .99)}


# ------------------------------------------------------------------------------------------------ raw segments
def load_cells():
    cells = {}
    for p in sorted((RAW / "runs").glob("*.json")):
        run = json.loads(p.read_text())
        rid = run["run_id"]
        segs = [s for s in sorted((RAW / "segments" / rid).glob("*.jsonl")) if ".poisoned" not in s.name]
        reqs = [json.loads(l) for s in segs for l in s.read_text().splitlines() if l.strip()]
        cells[rid] = {"D": run["arm"]["D"], "rate": run["spec"]["rate"], "seed": run["seed"], "run": run, "seg": reqs,
                      "t0": run["segments"][0]["wall_start_epoch"], "t1": run["segments"][-1]["wall_end_epoch"],
                      "dur": sum(s["duration_s"] for s in run["segments"]), "boot": run["boot_id"],
                      "switch_count": run.get("switch_count"), "trace_hash": run.get("trace_hash"),
                      "n_poisoned": sum(1 for s in (RAW / "segments" / rid).glob("*.poisoned*"))}
    return cells


def classify(r, last):
    """(good, reason) with the PREREG section 5 rule; reason order = sealed ch_analyze.fail_reason (ERROR, DRAIN, TTFT*, ITL)."""
    if r.get("error"):
        return False, "ERROR"
    late = r.get("completion_s") is not None and r["completion_s"] > last + DRAIN_S
    itl = r.get("token_itl_ms") or []
    itl_bad = bool(itl) and pct(itl, .95) > ITL_MS
    if late:
        return False, "DRAIN"
    if r.get("ttft_ms") is None or r["ttft_ms"] > TTFT_MS:
        return False, ("TTFT_ITL" if itl_bad else "TTFT")
    if itl_bad:
        return False, "ITL"
    return True, None


def cell_stats(c):
    reqs = c["seg"]
    last = max(r["scheduled_arrival_s"] for r in reqs)
    good, reasons, ttft, itl, over, steps, life, delay = 0, {}, [], [], 0, 0, 0.0, []
    for r in reqs:
        g, why = classify(r, last)
        good += g
        if why:
            reasons[why] = reasons.get(why, 0) + 1
        if not r.get("error"):
            ttft.append(r["ttft_ms"])
            xs = r.get("token_itl_ms") or []
            itl += xs
            steps += len(xs)
            over += sum(1 for x in xs if x > ITL_MS)
            if r.get("completion_s") is not None:
                life += r["completion_s"] - r["scheduled_arrival_s"]
        if r.get("sent_s") is not None:
            delay.append((r["sent_s"] - r["scheduled_arrival_s"]) * 1e3)
    return {"n": len(reqs), "good": good, "reasons": reasons, "ttft": ttft, "itl": itl, "over": over, "steps": steps,
            "in_system": life / c["dur"], "delay": delay, "last_arrival_s": last,
            "realized_rate": (len(reqs) - 1) / last if last > 0 else None}


# ------------------------------------------------------------------------------------------------ clk (UTC)
BITS = {0x2: "app_clocks", 0x4: "sw_power_cap", 0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal",
        0x80: "hw_power_brake"}


def load_clk():
    rows = []
    for ln in (META / "clk.csv").read_text().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 5 or not p[0].startswith("20"):
            continue
        try:
            t = dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
            rows.append((t, float(p[1].split()[0]), float(p[2].split()[0]), int(p[4], 16)))
        except (ValueError, IndexError):
            pass
    return rows


def clk_window(rows, t0, t1):
    sel = [r for r in rows if t0 <= r[0] < t1]
    if not sel:
        return {"n_samples": 0}
    n = len(sel)
    return {"n_samples": n, "throttle_frac": sum(1 for r in sel if r[3] & ~0x1) / n,
            "sw_power_cap_frac": sum(1 for r in sel if r[3] & 0x4) / n,
            "sm_mhz_median": statistics.median(r[1] for r in sel), "sm_mhz_p05": pct([r[1] for r in sel], .05),
            "power_w_median": statistics.median(r[2] for r in sel), "power_w_p95": pct([r[2] for r in sel], .95)}


# ------------------------------------------------------------------------------------------------ rung rows
def rung_row(cs, st, clk_rows):
    n = sum(st[c]["n"] for c in cs)
    good = sum(st[c]["good"] for c in cs)
    reasons = {}
    for c in cs:
        for k, v in st[c]["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    ttft = [x for c in cs for x in st[c]["ttft"]]
    itl = [x for c in cs for x in st[c]["itl"]]
    delay = [x for c in cs for x in st[c]["delay"]]
    cw = [clk_window(clk_rows, CELLS[c]["t0"], CELLS[c]["t1"]) for c in cs]
    cw = [w for w in cw if w["n_samples"]]
    return {"n": n, "good": good, "attainment": good / n, "fail_reasons": reasons,
            "fail_share": {k: v / n for k, v in reasons.items()},
            "attainment_per_seed": {str(CELLS[c]["seed"]): st[c]["good"] / st[c]["n"] for c in sorted(cs, key=lambda c: CELLS[c]["seed"])},
            "realized_rate_per_seed": {str(CELLS[c]["seed"]): st[c]["realized_rate"] for c in cs},
            "ttft_ms": p3(ttft), "itl_ms": p3(itl),
            "itl_over_slo_step_share": sum(st[c]["over"] for c in cs) / sum(st[c]["steps"] for c in cs),
            "in_system_mean": statistics.fmean(st[c]["in_system"] for c in cs),
            "ttft_cliff_share": sum(1 for x in ttft if abs(x - TTFT_MS) <= CLIFF * TTFT_MS) / n,
            "ttft_le_slo_share": sum(1 for x in ttft if x <= TTFT_MS) / n,
            "send_delay_ms": p3(delay) | {"max": max(delay), "n": len(delay)},
            "clk": {"throttle_frac_mean": statistics.fmean(w["throttle_frac"] for w in cw),
                    "sw_power_cap_frac_mean": statistics.fmean(w["sw_power_cap_frac"] for w in cw),
                    "sm_mhz_median": statistics.median(w["sm_mhz_median"] for w in cw),
                    "power_w_median": statistics.median(w["power_w_median"] for w in cw),
                    "n_cells_with_samples": len(cw)} if cw else None,
            "switch_count": sorted({CELLS[c]["switch_count"] for c in cs}),
            "poisoned_segments": sum(CELLS[c]["n_poisoned"] for c in cs)}


def bracket(att, ladder):
    last = ff = None
    for r in ladder:
        if att[r] >= ATTAIN and ff is None:
            last = r
        elif att[r] < ATTAIN and ff is None:
            ff = r
    nonmono = ff is not None and any(att[r] >= ATTAIN for r in ladder if r > ff)
    return last, ff, nonmono


CELLS = {}


def main():
    global CELLS
    CELLS = load_cells()
    st = {k: cell_stats(c) for k, c in CELLS.items()}
    clk_rows = load_clk()
    sealed = json.loads((HERE / "holdout_result.json").read_text())

    # ---------------------------------------------------------- 1. recompute + compare
    out_rows, diffs = {}, []
    for D in D_GRID:
        out_rows[str(D)] = {}
        for r in RUNGS:
            cs = [k for k, c in CELLS.items() if c["D"] == D and abs(c["rate"] - r) < 1e-9]
            if not cs:
                continue
            row = rung_row(cs, st, clk_rows)
            out_rows[str(D)][str(r)] = row
            s = sealed["per_D"][str(D)]["rungs"][str(r)]
            d = {"D": D, "rate": r,
                 "n": row["n"] - s["n"], "good": row["good"] - s["good"],
                 "reasons_equal": row["fail_reasons"] == s["fail_reasons"],
                 "per_seed_maxabs": max(abs(row["attainment_per_seed"][k] - s["attainment_per_seed"][k]) for k in s["attainment_per_seed"]),
                 "ttft_p95": row["ttft_ms"]["p95"] - s["ttft_ms"]["p95"], "itl_p95": row["itl_ms"]["p95"] - s["itl_ms"]["p95"],
                 "itl_p99": row["itl_ms"]["p99"] - s["itl_ms"]["p99"],
                 "in_system": row["in_system_mean"] - s["in_system_mean"],
                 "cliff": row["ttft_cliff_share"] - s["ttft_cliff_share"],
                 "over": row["itl_over_slo_step_share"] - s["itl_over_slo_step_share"],
                 "delay_p95": row["send_delay_ms"]["p95"] - s["send_delay_ms"]["p95"],
                 "sealed_has_clk": "clk" in s}
            diffs.append(d)
    brackets = {}
    for D in D_GRID:
        ladder = [r for r in RUNGS if str(r) in out_rows[str(D)]]
        att = {r: out_rows[str(D)][str(r)]["attainment"] for r in ladder}
        lo, ff, nm = bracket(att, ladder)
        brackets[str(D)] = {"bracket": [lo, ff], "nonmonotone": nm,
                            "sealed": sealed["per_D"][str(D)]["bracket"],
                            "equal": [lo, ff] == sealed["per_D"][str(D)]["bracket"]}
    # run-record vs segment-file consistency (same requests)
    rec_mismatch = 0
    for k, c in CELLS.items():
        a = [r for s in c["run"]["segments"] for r in s["requests"]]
        b = c["seg"]
        if len(a) != len(b) or any(x["request_id"] != y["request_id"] or x.get("ttft_ms") != y.get("ttft_ms")
                                   or (x.get("token_itl_ms") or []) != (y.get("token_itl_ms") or [])
                                   or x.get("completion_s") != y.get("completion_s") for x, y in zip(a, b)):
            rec_mismatch += 1
    # same arrival sequence across splits for one (rate, seed)
    trace_same = True
    for r in RUNGS:
        for s in SEEDS:
            cs = [c for c in CELLS.values() if abs(c["rate"] - r) < 1e-9 and c["seed"] == s]
            sig = {(c["trace_hash"], tuple((q["scheduled_arrival_s"], q["input_tokens"], q["requested_output_tokens"]) for q in c["seg"])) for c in cs}
            trace_same &= len(sig) <= 1
    errors = {k: st[k]["reasons"].get("ERROR", 0) for k in st if st[k]["reasons"].get("ERROR")}
    err_detail = [{"cell": k, "error_kind": q.get("error_kind"), "error": (q.get("error") or "")[:120]}
                  for k in errors for q in CELLS[k]["seg"] if q.get("error")]

    recompute = {"n_cells": len(CELLS), "n_requests": sum(s["n"] for s in st.values()),
                 "run_record_vs_segment_mismatch_cells": rec_mismatch, "arrival_sequence_identical_across_splits": trace_same,
                 "max_abs": {k: max(abs(d[k]) for d in diffs) for k in ("n", "good", "per_seed_maxabs", "ttft_p95", "itl_p95",
                                                                        "itl_p99", "in_system", "cliff", "over", "delay_p95")},
                 "reasons_all_equal": all(d["reasons_equal"] for d in diffs),
                 "brackets": brackets,
                 "sealed_rows_with_clk": sum(d["sealed_has_clk"] for d in diffs), "rows": len(diffs),
                 "switch_count_values": sorted({c["switch_count"] for c in CELLS.values()}),
                 "poisoned_segment_files": sum(c["n_poisoned"] for c in CELLS.values()),
                 "error_requests": errors, "error_detail": err_detail}

    # ---------------------------------------------------------- 2. clk whole job
    allbits = {name: sum(1 for r in clk_rows if r[3] & b) for b, name in BITS.items()}
    serving = [r for r in clk_rows if any(c["t0"] <= r[0] < c["t1"] for c in CELLS.values())]
    clk_job = {"samples": len(clk_rows), "non_idle_reason_samples": sum(1 for r in clk_rows if r[3] & ~0x1),
               "bits": allbits, "samples_in_cell_windows": len(serving),
               "in_cells_throttle_frac": sum(1 for r in serving if r[3] & ~0x1) / len(serving),
               "in_cells_sw_power_cap_frac": sum(1 for r in serving if r[3] & 0x4) / len(serving),
               "power_limit_w": 400.0}
    cg = (META / "cgroup_cpu.txt").read_text()

    # ---------------------------------------------------------- 3. seed 303 description
    def window_counts(c, w=10.0):
        arr = [q["scheduled_arrival_s"] for q in c["seg"]]
        nb = int(max(arr) // w) + 1
        cnt = [0] * nb
        tok = [0] * nb
        for q in c["seg"]:
            i = int(q["scheduled_arrival_s"] // w)
            cnt[i] += 1
            tok[i] += q["input_tokens"]
        return cnt, tok

    def max_window(c, w):
        arr = sorted(q["scheduled_arrival_s"] for q in c["seg"])
        j, best = 0, 0
        for i in range(len(arr)):
            while arr[i] - arr[j] > w:
                j += 1
            best = max(best, i - j + 1)
        return best

    s303 = {"realized_rate": {}, "cells": {}}
    for r in RUNGS:
        for s in SEEDS:
            cs = [c for c in CELLS.values() if abs(c["rate"] - r) < 1e-9 and c["seed"] == s]
            if cs:
                k = next(kk for kk, c in CELLS.items() if c is cs[0])
                s303["realized_rate"].setdefault(str(r), {})[str(s)] = st[k]["realized_rate"]
    for D in (24, 34, 44, 64):
        for s in SEEDS:
            k = f"HOLDW1_D{D}_r4.788_s{s}"
            c = CELLS[k]
            reqs = c["seg"]
            cnt, tok = window_counts(c)
            fails = [q for q in reqs if not classify(q, st[k]["last_arrival_s"])[0]]
            fa = sorted(q["scheduled_arrival_s"] for q in fails)
            w = clk_window(clk_rows, c["t0"], c["t1"])
            # per 10 s windows: median TTFT of arrivals in the window
            ttft_w = []
            for i in range(len(cnt)):
                xs = [q["ttft_ms"] for q in reqs if not q.get("error") and i * 10 <= q["scheduled_arrival_s"] < (i + 1) * 10]
                ttft_w.append(pct(xs, .5) if xs else None)
            s303["cells"][k] = {
                "D": D, "seed": s, "boot": c["boot"], "start_utc": dt.datetime.fromtimestamp(c["t0"], dt.timezone.utc).strftime("%H:%M:%S"),
                "attainment": st[k]["good"] / st[k]["n"], "n": st[k]["n"], "last_arrival_s": st[k]["last_arrival_s"],
                "realized_rate": st[k]["realized_rate"], "input_tokens_sum": sum(q["input_tokens"] for q in reqs),
                "input_tokens_mean": statistics.fmean(q["input_tokens"] for q in reqs),
                "input_tokens_p99": pct([q["input_tokens"] for q in reqs], .99),
                "n_input_ge_2000": sum(1 for q in reqs if q["input_tokens"] >= 2000),
                "output_tokens_sum": sum(q["requested_output_tokens"] for q in reqs),
                "max_arrivals_10s": max(cnt), "max_arrivals_30s": max_window(c, 30.0), "max_arrivals_60s": max_window(c, 60.0),
                "max_input_tokens_10s": max(tok),
                "arrivals_10s": cnt, "ttft_median_10s": ttft_w,
                "fail_arrival_first_s": fa[0] if fa else None, "fail_arrival_last_s": fa[-1] if fa else None,
                "n_fail": len(fails), "reasons": st[k]["reasons"],
                "ttft_p50": pct(st[k]["ttft"], .5), "ttft_p95": pct(st[k]["ttft"], .95), "ttft_max": max(st[k]["ttft"]),
                "itl_p95": pct(st[k]["itl"], .95), "in_system": st[k]["in_system"],
                "send_delay_p99_ms": pct(st[k]["delay"], .99), "send_delay_max_ms": max(st[k]["delay"]),
                "clk": w}

    # ---------------------------------------------------------- 4. leave-one-seed-out sensitivity (sealed scoring in memory)
    sys.path.insert(0, str(HOLD))
    import ch_analyze as A  # noqa: E402  sealed, not modified
    import ch_spec as C  # noqa: E402
    runs = [c["run"] for c in CELLS.values()]
    pred = json.loads(PRED.read_text())
    sens = {}
    for drop in (None,) + SEEDS:
        keep = tuple(s for s in SEEDS if s != drop)
        C.SEEDS = keep
        per_D = {D: A.split_capacity([r for r in runs if r["arm"]["D"] == D and r["seed"] in keep], D) for D in C.D_GRID}
        sc = A.score(per_D, pred)
        sens["all" if drop is None else f"drop_{drop}"] = {
            "brackets": {str(D): per_D[D]["bracket"] for D in C.D_GRID},
            "labels": {str(D): per_D[D]["label"] for D in C.D_GRID},
            "att_4788": {str(D): per_D[D]["rungs"].get("4.788", {}).get("attainment") for D in C.D_GRID},
            "first_fail_main": {str(D): (per_D[D]["first_fail_reason"] or {}).get("main") for D in C.D_GRID},
            "H-1 r1": sc["H-1"]["r1"]["per_D"], "H-1 r0": sc["H-1"]["r0"]["per_D"],
            "H-2 r1": sc["H-2"]["r1 (D64 strictly below D34)"], "H-3 r1": sc["H-3"]["r1"]["per_D"],
            "H-3 r0": sc["H-3"]["r0"]["per_D"], "H-4": sc["H-4"], "H-5": sc["H-5"]}
    C.SEEDS = SEEDS
    sealed_score_equal = sens["all"]["H-5"] == sealed["score"]["H-5"] and sens["all"]["H-4"] == sealed["score"]["H-4"]

    res = {"note": "post-hoc descriptive, not the sealed analyzer; registered verdicts = holdout_result.json",
           "recompute": recompute, "rows": out_rows, "clk_job": clk_job, "cgroup_cpu": cg, "seed303": s303,
           "sensitivity_leave_one_seed_out": sens, "sensitivity_all_reproduces_sealed": sealed_score_equal}
    (HERE / "extra_analysis.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(recompute, indent=1, default=str)[:3000])
    print(json.dumps(clk_job, indent=1))
    for k, v in sens.items():
        print(k, v["brackets"], v["att_4788"], "H-1r1", v["H-1 r1"], "H-2", v["H-2 r1"], "H-4", v["H-4"], "H-5", v["H-5"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
