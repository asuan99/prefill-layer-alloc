#!/usr/bin/env python3
"""Analysis of the D* r1 hold-out Job: per-split capacity bracket on the registered ladder, item-by-item scoring against
the committed prediction file (r1 and r0), descriptive columns.  CPU only.  No overall verdict is produced.

  ch_analyze.py --raw RAW_DIR --predictions <repo>/reports/cost_model/dstar/r1/holdout_w1_predictions.json
                [--clk CLK.csv] --out ANALYSIS.json

Registered rules (PREREG_DSTAR_R1_HOLDOUT rev1 section 5)
  good request   : no error, TTFT <= 3000 ms, request-internal token ITL p95 <= 60 ms (sealed ph_verdict.req_good),
                   AND completed no later than the cell's last scheduled arrival + 120 s (drain rule)
  attainment     : sum(good) / sum(requests) over the 4 seeds of a (split, rung); pass = >= 0.90
  bracket        : [highest passing rung below the first failing rung, first failing rung)  (sealed capacity_per_D)
  labels         : BRACKETED | NO_FAIL (every rung passes) | NO_PASS (lowest rung fails) | NONMONOTONE (a pass above the
                   first fail; the bracket is still the first-fail one) | INCOMPLETE (a registered cell is missing)
  capacity index : index of the bracket's lower rung in the global ladder; NO_FAIL / NO_PASS give a one-sided bound
                   (NO_PASS is open DOWNWARD: "anywhere below the lowest rung", audit B1) and an item that the bound
                   cannot decide is UNDECIDED_OPEN (never HIT).
  invalid cell   : a cell whose errored share (CELL_WALL_TIMEOUT excluded: that is a registered failure) is >= 0.5 is
                   not a measurement (server death, audit B3) -> the split is INCOMPLETE.
  INCOMPLETE     : no item is scored on that split, H-3 included (audit B2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ch_spec as C  # noqa: E402
import ph_verdict as V  # noqa: E402  (sealed)
import ph_covariates as COV  # noqa: E402  (sealed; clk parser, descriptive only)

IDX_MAX = 10 ** 6                                  # open upper bound of a NO_FAIL split (no rung failed)


def load_runs(raw):
    return [json.loads(p.read_text()) for p in sorted((Path(raw) / "runs").glob("*.json"))]


def cell_requests(run):
    """Requests of one cell with the drain rule applied (a late completion is turned into a failure, reason DRAIN)."""
    out = []
    for seg in run["segments"]:
        reqs = seg["requests"]
        last = max((r.get("scheduled_arrival_s", 0.0) for r in reqs), default=0.0)
        for r in reqs:
            late = r.get("completion_s") is not None and r["completion_s"] > last + C.DRAIN_RULE_S
            out.append((r, late))
    return out


def fail_reason(r, late):
    if r.get("error"):
        return "ERROR"
    if late:
        return "DRAIN"
    if r.get("ttft_ms") is None or r["ttft_ms"] > C.TTFT_MS:
        return "TTFT_ITL" if _itl_bad(r) else "TTFT"
    return "ITL" if _itl_bad(r) else None


def _itl_bad(r):
    itl = r.get("token_itl_ms") or []
    return bool(itl) and V.percentile(itl, 0.95) > C.ITL_MS


def is_good(r, late):
    return (not late) and V.req_good(r, C.TTFT_MS, C.ITL_MS)


def _pcts(xs):
    xs = [x for x in xs if x is not None]
    return {q: (V.percentile(xs, p) if xs else None) for q, p in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99))}


def cell_invalid(run):
    """True when the cell is not a measurement: >= ERROR_INVALID_SHARE of its requests errored for a reason other than
    the registered wall-clock cut (a dead server answers every request with a connection error; audit B3)."""
    reqs = [r for s in run["segments"] for r in s["requests"]]
    bad = sum(1 for r in reqs if r.get("error") and r.get("error_kind") != "CELL_WALL_TIMEOUT")
    return bool(reqs) and bad / len(reqs) >= C.ERROR_INVALID_SHARE


def send_delay_ms(raw, run_id):
    """Client send delay (sent - scheduled arrival) of one cell from its raw segment file; the run record drops `sent_s`."""
    out = []
    for p in sorted((Path(raw) / "segments" / run_id).glob("*.jsonl")) if raw else []:
        if ".poisoned" in p.name:
            continue
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("sent_s") is not None and r.get("scheduled_arrival_s") is not None:
                    out.append((r["sent_s"] - r["scheduled_arrival_s"]) * 1e3)
    return out


def rung_row(runs, clk_rows=None, raw=None):
    """Pooled row of one (split, rung): attainment over its seeds + descriptive columns."""
    n = good = 0
    reasons = {}
    ttft, itl, over, steps, conc, thr, seeds = [], [], 0, 0, [], [], []
    per_seed, delay = {}, []
    for run in runs:
        seeds.append(run["seed"])
        dur = sum(s["duration_s"] for s in run["segments"])
        life = 0.0
        delay += send_delay_ms(raw, run.get("run_id", ""))
        ps = per_seed.setdefault(str(run["seed"]), [0, 0])
        for r, late in cell_requests(run):
            n += 1
            g = is_good(r, late)
            good += g
            ps[0] += g
            ps[1] += 1
            if not g:
                k = fail_reason(r, late) or "OTHER"
                reasons[k] = reasons.get(k, 0) + 1
            if not r.get("error"):
                ttft.append(r.get("ttft_ms"))
                xs = r.get("token_itl_ms") or []
                itl += xs
                steps += len(xs)
                over += sum(1 for x in xs if x > C.ITL_MS)
                if r.get("completion_s") is not None:
                    life += r["completion_s"] - r.get("scheduled_arrival_s", 0.0)
        if dur > 0:
            conc.append(life / dur)
        if clk_rows:
            for s in run["segments"]:
                w = COV.window_stats(clk_rows, s["wall_start_epoch"], s["wall_end_epoch"])
                if w.get("n_samples"):
                    thr.append(w)
    row = {"n": n, "good": good, "attainment": (good / n) if n else None, "seeds": sorted(seeds), "fail_reasons": reasons,
           "fail_share": {k: v / n for k, v in reasons.items()} if n else {},
           "ttft_ms": _pcts(ttft), "itl_ms": _pcts(itl), "itl_over_slo_step_share": (over / steps) if steps else None,
           "in_system_mean": statistics.fmean(conc) if conc else None,          # arrival -> completion, queue included
           "n_errors": sum(v for k, v in reasons.items() if k == "ERROR"),
           # descriptive only (audit M9): stability of the rung verdict, metric cliff (gate 6), client lag (confound 7)
           "attainment_per_seed": {s: (g / m if m else None) for s, (g, m) in sorted(per_seed.items())},
           "ttft_cliff_share": (sum(1 for x in ttft if x is not None and abs(x - C.TTFT_MS) <= C.TTFT_CLIFF_BAND * C.TTFT_MS)
                                / n) if n else None,
           "send_delay_ms": _pcts(delay) | {"max": max(delay) if delay else None, "n": len(delay)},
           "invalid_cells": sorted(run.get("run_id", "?") for run in runs if cell_invalid(run))}
    if thr:
        row["clk"] = {"throttle_frac_mean": statistics.fmean(w["throttle_frac"] for w in thr),
                      "sm_mhz_median": statistics.median(w["sm_mhz_median"] for w in thr),
                      "power_w_median": statistics.median(w["power_w_median"] for w in thr)}
    return row


def split_capacity(runs_D, D, clk_rows=None, raw=None):
    ladder = C.rungs_of(D)
    rows, cells, missing, invalid = {}, [], [], []
    for r in ladder:
        rs = [x for x in runs_D if abs(x["spec"]["rate"] - r) < 1e-9]
        if sorted(x["seed"] for x in rs) != sorted(C.SEEDS):
            missing.append(r)
        if any(cell_invalid(x) for x in rs):
            invalid.append(r)
        if rs:
            rows[r] = rung_row(rs, clk_rows, raw)
            cells.append({"rate": r, "n": rows[r]["n"], "good": rows[r]["good"]})
    cap = V.capacity_per_D(cells, ladder)
    first_idx = C.RUNGS.index(ladder[0])
    if missing or invalid:
        label, lo, hi = "INCOMPLETE", None, None
    elif cap["first_fail"] is None:
        label, lo, hi = "NO_FAIL", C.RUNGS.index(ladder[-1]), IDX_MAX          # capacity index >= top rung
    elif cap["capacity"] is None:
        label, lo, hi = "NO_PASS", -IDX_MAX, first_idx - 1                     # capacity index < lowest rung, open downward
    else:
        i = C.RUNGS.index(cap["capacity"])
        label, lo, hi = ("NONMONOTONE" if cap["nonmonotone"] else "BRACKETED"), i, i
    ff = cap["first_fail"]
    main = None
    if label != "INCOMPLETE" and ff is not None and ff in rows:           # an incomplete split scores nothing (audit B2)
        sh = rows[ff]["fail_share"]
        itl_s = sh.get("ITL", 0.0) + sh.get("TTFT_ITL", 0.0)
        ttft_s = sh.get("TTFT", 0.0) + sh.get("TTFT_ITL", 0.0) + sh.get("DRAIN", 0.0)
        main = {"ITL_share": itl_s, "TTFT_share": ttft_s,
                "main": "ITL" if itl_s > ttft_s else ("TTFT" if ttft_s > itl_s else "TIE")}
    return {"D": D, "label": label, "bracket": [cap["capacity"], ff], "idx_lo": lo, "idx_hi": hi, "missing_rungs": missing,
            "invalid_rungs": invalid,
            "first_fail_reason": main, "rungs": {str(r): rows[r] for r in rows}}


# ------------------------------------------------------------------------------------------------ scoring
def _pred_idx(br):
    """Index of a predicted bracket's lower rung in the global ladder (None lower bound = below the ladder)."""
    return -1 if br[0] is None else min(range(len(C.RUNGS)), key=lambda i: abs(C.RUNGS[i] - br[0]))


def _within_one(lo, hi, p):
    if lo is None:
        return "NOT_SCORED"
    if lo == hi:
        return "HIT" if abs(lo - p) <= 1 else "MISS"
    if p < lo - 1 or p > hi + 1:
        return "MISS"
    return "UNDECIDED_OPEN"


def _less(a, b):
    """a < b for two capacity-index intervals: HIT / MISS / UNDECIDED_OPEN / NOT_SCORED."""
    if a["idx_lo"] is None or b["idx_lo"] is None:
        return "NOT_SCORED"
    if a["idx_hi"] < b["idx_lo"]:
        return "HIT"
    if a["idx_lo"] >= b["idx_hi"]:
        return "MISS"
    return "UNDECIDED_OPEN"


def _all(xs):
    xs = list(xs)
    if any(x == "MISS" for x in xs):
        return "MISS"
    if any(x == "NOT_SCORED" for x in xs):
        return "NOT_SCORED"
    if any(x == "UNDECIDED_OPEN" for x in xs):
        return "UNDECIDED_OPEN"
    return "HIT"


def score(per_D, pred):
    P_ = pred["per_D"]
    h1 = {m: {str(D): _within_one(per_D[D]["idx_lo"], per_D[D]["idx_hi"], _pred_idx(P_[str(D)][f"{m}_bracket"]))
              for D in C.D_GRID} for m in ("r1", "r0")}
    h2_r1 = _less(per_D[64], per_D[34])
    h2_r0 = {"HIT": "MISS", "MISS": "HIT"}.get(h2_r1, h2_r1)                # r0 statement: D64 >= D34
    r0_reason = {16: "ITL", 24: "ITL", 34: "TTFT", 44: "TTFT", 64: "TTFT"}  # r0 SLOT binding shows up as queue growth -> TTFT
    h3 = {m: {} for m in ("r1", "r0")}
    for D in C.D_GRID:
        got = (per_D[D]["first_fail_reason"] or {}).get("main")
        for m, want in (("r1", "ITL"), ("r0", r0_reason[D])):
            h3[m][str(D)] = "NOT_SCORED" if got is None else ("HIT" if got == want else "MISS")
    h4 = _all([_less(per_D[16], per_D[24]), _less(per_D[24], per_D[34])])
    # H-5: the split r1 picks (D34) is within one rung of the measured best split
    los = [per_D[D]["idx_lo"] for D in C.D_GRID]
    if any(x is None for x in los):
        h5 = "NOT_SCORED"
    else:
        best_lo = max(per_D[D]["idx_lo"] for D in C.D_GRID if D != 34)      # best of the OTHER splits (audit M1)
        best_hi = max(per_D[D]["idx_hi"] for D in C.D_GRID if D != 34)
        a = per_D[34]
        h5 = "HIT" if a["idx_lo"] >= best_hi - 1 else ("MISS" if a["idx_hi"] < best_lo - 1 else "UNDECIDED_OPEN")
    return {"H-1": {m: {"per_D": h1[m], "all": _all(h1[m].values())} for m in h1},
            "H-2": {"r1 (D64 strictly below D34)": h2_r1, "r0 (D64 >= D34)": h2_r0},
            "H-3": {m: {"per_D": h3[m], "all": _all(h3[m].values())} for m in h3},
            "H-4": h4, "H-5": h5,
            "note": "item-by-item HIT/MISS only; no overall verdict (PREREG section 6)"}


def analyze(raw, pred_path, clk_path=None):
    pred = json.loads(Path(pred_path).read_text())
    psha = hashlib.sha256(Path(pred_path).read_bytes()).hexdigest()
    if psha != C.PREDICTIONS_SHA256:
        raise SystemExit(f"ABORT_PREDICTIONS: sha256 {psha[:16]} != registered {C.PREDICTIONS_SHA256[:16]}")
    runs = load_runs(raw)
    clk_rows = COV.parse_clk(Path(clk_path).read_text()) if clk_path and Path(clk_path).exists() else None
    per_D = {D: split_capacity([r for r in runs if r["arm"]["D"] == D], D, clk_rows, raw) for D in C.D_GRID}
    return {"n_runs": len(runs), "predictions_sha256": psha, "clk": bool(clk_rows),
            "per_D": {str(D): per_D[D] for D in C.D_GRID}, "score": score(per_D, pred),
            "predicted": {str(D): {"r1": pred["per_D"][str(D)]["r1_bracket"], "r0": pred["per_D"][str(D)]["r0_bracket"]}
                          for D in C.D_GRID}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--clk")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = analyze(a.raw, a.predictions, a.clk)
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    for D in C.D_GRID:
        d = res["per_D"][str(D)]
        print(f"D{D:<3} {d['label']:<12} bracket={d['bracket']}  r1={res['predicted'][str(D)]['r1']}  "
              f"r0={res['predicted'][str(D)]['r0']}  first-fail={d['first_fail_reason']}")
    print(json.dumps(res["score"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
