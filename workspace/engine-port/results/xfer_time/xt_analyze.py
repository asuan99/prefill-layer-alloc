#!/usr/bin/env python3
"""Registered analysis of the KV 전달 시간 Job (PREREG_XFER_TIME rev0, NOT SEALED).  Stdlib only; pure functions over the raw directory.

  xt_analyze.py RAW_DIR [--out ANALYSIS.json]

Rules (all constants live in xt_spec):
  boot      final attempt = the last attempt with result.json status OK, else the last attempt (boot INCOMPLETE, flagged PARTIAL).
  request   measured request is VALID iff phase == meas, no error, both processes alive after it, kv_transfer_latency count delta == 1,
            prefill_forward stage count delta == 1 and the output has OUT_TOKENS tokens.  Invalid ones are counted, never repaired.
  (boot, L) complete iff N_MEASURE valid requests.  Boot median = median of its 20 values.
  cell      (model, path, L).  Needs two complete boots; |m1 - m2| / min(m1, m2) > BOOT_DISAGREE_FRAC -> BOOT_DISAGREE (no representative
            value).  Representative value = median of the pooled 2 x 20 values.  A path whose gate did not PASS -> every cell INVALID_GATE.
  fit       per (model, path): OLS of the representative 전달 시간 on L over the OK cells (>= MIN_FIT_CELLS); also per boot.
  derived   effective rate = k / slope; intercept / (s / effective rate) (Nano); slope ratio a31 / Nano (expected k_a31 / k_nano);
            전달 시간 / prefill time per length (prefill time = stage prefill_forward, same requests).
  접는 기준  per path, cell (a31, path, FOLD_LEN), decided PER BOOT (audit B1): ratio of the boot = its transfer median / its prefill median;
            < 0.2 FOLD, >= 0.5 KEEP, between HOLD; both boots in the same interval -> that interval, else HOLD; a boot missing -> UNDECIDED.
            The 10 % BOOT_DISAGREE gate belongs to the descriptive representative value only.
  TOKEN_MISMATCH (audit B3)  Nano cells whose output hashes for the same (length, prompt) differ across boots/paths are excluded from fits and
            Nano derived values.  NVLink speed above the vendor NVLink figure is flagged (EXCEEDS_NVLINK_SPEC; audit B2).
No performance verdict beyond the registered 접는 기준; everything else is descriptive.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import xt_spec as S  # noqa: E402


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def ols(xs, ys):
    """(slope, intercept, r2) or None."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    return b, a, (1 - ss_res / ss_tot) if ss_tot > 0 else 1.0


def is_valid(r) -> bool:
    if r.get("phase") != "meas" or r.get("error"):
        return False
    if not (r.get("alive_prefill") and r.get("alive_decode")):
        return False
    if r.get("kv_xfer_count") != 1.0 and r.get("kv_xfer_count") != 1:
        return False
    st = r.get("stages", {}).get(S.PREFILL_STAGE)
    if not st or st[1] != 1:
        return False
    return r.get("out_tokens") == S.OUT_TOKENS


def fold_interval(r: float) -> str:
    return "FOLD" if r < S.FOLD_BELOW else ("KEEP" if r >= S.KEEP_FROM else "HOLD")


def final_attempt(raw: Path, boot_id: str):
    """(records, result dict, partial flag) of the boot's final attempt, or (None, None, True) if no attempt directory exists."""
    best = None
    for d in sorted((raw / "boots").glob(f"{boot_id}.attempt*")):
        rp = d / "result.json"
        res = json.loads(rp.read_text()) if rp.exists() else {"status": "NO_RESULT"}
        recs = [json.loads(x) for x in (d / "requests.jsonl").read_text().splitlines() if x.strip()] if (d / "requests.jsonl").exists() else []
        cand = (d, recs, res)
        if res.get("status") == "OK":
            best = cand
        elif best is None or best[2].get("status") != "OK":
            best = cand
    if best is None:
        return None, None, True
    return best[1], best[2], best[2].get("status") != "OK"


def boot_cells(recs):
    """{L: {"vals": [...], "pf": [...], "e2e": [...], "pr": [...], "n_valid", "n_all"}} from one boot's records."""
    out = {}
    for r in recs:
        if r.get("phase") != "meas":
            continue
        c = out.setdefault(r["L"], {"x": [], "pf": [], "e2e": [], "pr": [], "n_all": 0})
        c["n_all"] += 1
        if is_valid(r):
            c["x"].append(r["kv_xfer_ms"])
            c["pf"].append(r["stages"][S.PREFILL_STAGE][0] * 1000.0)
            c["e2e"].append(r["decode_e2e_s"] * 1000.0)
            c["pr"].append(r["prefill_resp_s"] * 1000.0)
    return out


def analyze(raw) -> dict:
    raw = Path(raw)
    plan = json.loads((raw / "plan.json").read_text())["plan"]
    gate = json.loads((raw / "gate.json").read_text()) if (raw / "gate.json").exists() else {"paths": {}, "invalid_paths": list(S.PATHS), "missing": True}
    bad_paths = set(gate.get("invalid_paths", []))
    boots, per_boot = {}, {}
    for b in plan["boots"]:
        recs, res, partial = final_attempt(raw, b["boot_id"])
        boots[b["boot_id"]] = {"model": b["model"], "path": b["path"], "block": b["block"], "status": (res or {}).get("status", "MISSING"),
                               "partial": partial, "n_attempts": len(list((raw / "boots").glob(b["boot_id"] + ".attempt*")))}
        per_boot[b["boot_id"]] = boot_cells(recs or [])
    cells = {}
    token_groups = {}
    for m in S.MODELS:
        for p in S.PATHS:
            for L in S.LENGTHS:
                key = f"{m}|{p}|{L}"
                parts = []
                for b in plan["boots"]:
                    if b["model"] == m and b["path"] == p:
                        c = per_boot[b["boot_id"]].get(L)
                        if c and len(c["x"]) == S.N_MEASURE:
                            parts.append((b["boot_id"], c))
                cell = {"model": m, "path": p, "L": L, "boots": {bid: {"n_valid": len(c["x"]), "median_ms": median(c["x"]), "min_ms": min(c["x"]), "max_ms": max(c["x"]),
                                                                     "prefill_median_ms": median(c["pf"]),
                                                                     "ratio": median(c["x"]) / median(c["pf"]) if median(c["pf"]) else None}
                                                                    for bid, c in parts},
                        "partial_boot": any(boots[bid]["partial"] for bid in (b["boot_id"] for b in plan["boots"] if b["model"] == m and b["path"] == p))}
                if p in bad_paths:
                    cell["status"] = "INVALID_GATE"
                elif len(parts) < 2:
                    cell["status"] = "NEED_TWO_BOOTS"
                    cell["single_boot_median_ms"] = median(parts[0][1]["x"]) if parts else None
                else:
                    m1, m2 = (median(c["x"]) for _, c in parts[:2])
                    lo = min(m1, m2)
                    cell["boot_gap_frac"] = (max(m1, m2) - lo) / lo if lo > 0 else None
                    if lo <= 0 or cell["boot_gap_frac"] > S.BOOT_DISAGREE_FRAC:
                        cell["status"] = "BOOT_DISAGREE"
                    else:
                        cell["status"] = "OK"
                        pool = [v for _, c in parts[:2] for v in c["x"]]
                        pf = [v for _, c in parts[:2] for v in c["pf"]]
                        cell["rep_ms"] = median(pool)
                        cell["prefill_ms"] = median(pf)
                        cell["ratio_xfer_over_prefill"] = cell["rep_ms"] / cell["prefill_ms"] if cell["prefill_ms"] else None
                        bm = S.bytes_model(m)
                        cell["rate_GBps"] = (bm["s"] + bm["k"] * L) / (cell["rep_ms"] * 1e-3) / 1e9 if cell["rep_ms"] > 0 else None
                        if p == "nvlink" and cell["rate_GBps"] and cell["rate_GBps"] > S.NVLINK_SPEC_GBPS:
                            cell["exceeds_nvlink_spec"] = True
                        cell["e2e_ms"] = median([v for _, c in parts[:2] for v in c["e2e"]])
                        cell["prefill_resp_ms"] = median([v for _, c in parts[:2] for v in c["pr"]])
                cells[key] = cell
    for b in plan["boots"]:                                   # token cross-check over every boot's final attempt (descriptive)
        recs, _, _ = final_attempt(raw, b["boot_id"])
        for r in recs or []:
            if r.get("phase") == "meas" and not r.get("error") and r.get("out_sha"):
                token_groups.setdefault(f"{b['model']}|{r['L']}|{r['k']}", set()).add(r["out_sha"])
    bad_tok_L = sorted({int(k.split("|")[1]) for k, v in token_groups.items() if len(v) > 1 and k.startswith("nano|")})
    for L in bad_tok_L:                                       # audit B3: Nano outputs must agree across boots and paths (greedy, same weights)
        for p in S.PATHS:
            c = cells[f"nano|{p}|{L}"]
            if c["status"] == "OK":
                c["status_before_token_check"] = "OK"
                c["status"] = "TOKEN_MISMATCH"
                for k in ("rep_ms", "prefill_ms", "ratio_xfer_over_prefill", "e2e_ms", "prefill_resp_ms", "rate_GBps"):
                    c.pop(k, None)
    fits = {}
    for m in S.MODELS:
        for p in S.PATHS:
            ok = [(c["L"], c["rep_ms"]) for c in cells.values() if c["model"] == m and c["path"] == p and c["status"] == "OK"]
            key = f"{m}|{p}"
            if len(ok) < S.MIN_FIT_CELLS:
                fits[key] = {"status": "NO_FIT", "n_cells": len(ok)}
                continue
            f = ols([x for x, _ in ok], [y for _, y in ok])
            slope, icpt, r2 = f
            bm = S.bytes_model(m)
            rate = bm["k"] / (slope * 1e-3) if slope > 0 else None
            fit = {"status": "OK", "n_cells": len(ok), "slope_ms_per_token": slope, "intercept_ms": icpt, "r2": r2,
                   "effective_rate_GBps": rate / 1e9 if rate else None, "k_bytes_per_token": bm["k"], "s_bytes": bm["s"]}
            if p == "nvlink" and rate and rate / 1e9 > S.NVLINK_SPEC_GBPS:
                fit["exceeds_nvlink_spec"] = True
            if m == "nano" and rate and slope > 0:
                pred_icpt_ms = bm["s"] / rate * 1e3
                fit["intercept_over_state_time"] = icpt / pred_icpt_ms
            per = {}
            for b in plan["boots"]:
                if b["model"] == m and b["path"] == p:
                    pts = [(L, median(c["x"])) for L, c in per_boot[b["boot_id"]].items() if len(c["x"]) == S.N_MEASURE]
                    if len(pts) >= S.MIN_FIT_CELLS:
                        s2, i2, r22 = ols([x for x, _ in pts], [y for _, y in pts])
                        per[b["boot_id"]] = {"slope_ms_per_token": s2, "intercept_ms": i2, "r2": r22, "n": len(pts)}
            fit["per_boot"] = per
            fits[key] = fit
    slope_ratio = {}
    for p in S.PATHS:
        a, n = fits.get(f"a31|{p}", {}), fits.get(f"nano|{p}", {})
        if a.get("status") == "OK" and n.get("status") == "OK" and n["slope_ms_per_token"] > 0:
            r = a["slope_ms_per_token"] / n["slope_ms_per_token"]
            slope_ratio[p] = {"ratio": r, "expected": S.SLOPE_RATIO_EXPECTED, "rel_dev": r / S.SLOPE_RATIO_EXPECTED - 1}
        else:
            slope_ratio[p] = {"ratio": None, "expected": S.SLOPE_RATIO_EXPECTED}
    fold = {}
    for p in S.PATHS:
        c = cells[f"a31|{p}|{S.FOLD_LEN}"]
        rs = [v["ratio"] for v in c["boots"].values()]
        if p in bad_paths:
            fold[p] = {"decision": "INVALID", "reason": "gate"}
        elif len(rs) < 2 or any(r is None for r in rs):
            fold[p] = {"decision": "UNDECIDED", "reason": "NEED_TWO_BOOTS"}
        else:
            iv = [fold_interval(r) for r in rs]
            fold[p] = {"decision": iv[0] if iv[0] == iv[1] else "HOLD", "boot_ratios": rs, "boot_intervals": iv,
                       "cell_status": c["status"]}
        xcheck = {}
    for m in S.MODELS:
        for L in S.LENGTHS:
            t, n = cells[f"{m}|tcp|{L}"], cells[f"{m}|nvlink|{L}"]
            if t["status"] == "OK" and n["status"] == "OK":
                xcheck[f"{m}|{L}"] = {"metric_diff_ms": t["rep_ms"] - n["rep_ms"], "decode_e2e_diff_ms": t["e2e_ms"] - n["e2e_ms"],
                                      "prefill_resp_diff_ms": t["prefill_resp_ms"] - n["prefill_resp_ms"]}
    excl = {}
    for b in plan["boots"]:
        recs, _, _ = final_attempt(raw, b["boot_id"])
        meas = [r for r in recs or [] if r.get("phase") == "meas"]
        excl[b["boot_id"]] = {"n_meas_records": len(meas), "n_invalid": sum(1 for r in meas if not is_valid(r))}
    return {"plan_sha": json.loads((raw / "plan.json").read_text())["plan_sha"], "gate": gate, "boots": boots, "cells": cells, "fits": fits,
            "slope_ratio_a31_over_nano": slope_ratio, "fold_rule": fold, "crosscheck_metric_vs_e2e": xcheck,
            "xpath_token_mismatch": sorted(k for k, v in token_groups.items() if len(v) > 1), "invalid_request_counts": excl}


def render_text(a: dict) -> str:
    out = [f"plan {a['plan_sha'][:12]}  gate invalid paths: {a['gate'].get('invalid_paths')}"]
    for k, v in a["boots"].items():
        out.append(f"  boot {k}: {v['status']} attempts={v['n_attempts']}{' PARTIAL' if v['partial'] else ''}")
    out.append("cell (model|path|L)  status  rep_ms  prefill_ms  ratio")
    for k, c in a["cells"].items():
        out.append(f"  {k:22s} {c['status']:15s} {c.get('rep_ms', float('nan')):10.2f} {c.get('prefill_ms', float('nan')):10.1f} "
                   f"{c.get('ratio_xfer_over_prefill', float('nan')):7.3f}")
    for k, f in a["fits"].items():
        out.append(f"  fit {k}: {f}")
    out.append(f"  slope ratio a31/nano: {a['slope_ratio_a31_over_nano']}")
    out.append(f"  접는 기준: {a['fold_rule']}")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--out")
    ns = ap.parse_args()
    res = analyze(ns.raw)
    if ns.out:
        Path(ns.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(render_text(res))
