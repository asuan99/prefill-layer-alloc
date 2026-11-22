#!/usr/bin/env python3
"""Local re-check of Job pdmux-xfer-time-11abc86-20261122082705 (2026-11-22, result-analyst).

  python3 xt_recheck.py            -> RECHECK.json, RECHECK.txt, figures/*.png in this directory

1. raw SHA256SUMS, registered analyzer (xt_analyze.analyze) re-run, equality with the Job's ANALYSIS_PRELIM.json.
2. Descriptive extras on the same raw (no new decision rule; the only verdict is the registered 접는 기준 from xt_analyze):
   per-boot cell values, per-request distributions of the two BOOT_DISAGREE cells, NVLink increments / per-boot fits,
   GPU clock (clk.csv) joined to boots and requests, prefill slope vs the CM-2 floor, TCP intercept vs s / rate.
Byte counts come only from xt_spec.bytes_model (-> scripts/costmodel/analytic_terms.py).
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
XT = HERE.parent
ENG = XT.parents[1]
sys.path.insert(0, str(XT))
import xt_spec as S  # noqa: E402
import xt_analyze as A  # noqa: E402

JOB = "pdmux-xfer-time-11abc86-20261122082705"
RUN = ENG / "results" / "xfer_time_runs" / JOB
RAW = RUN / "raw"
META = XT / "vessl" / JOB / "meta"
FIG = HERE / "figures"


def sha_check(raw: Path) -> dict:
    bad, n = [], 0
    for line in (raw / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        n += 1
        if hashlib.sha256((raw / name).read_bytes()).hexdigest() != h:
            bad.append(name)
    return {"n_files": n, "mismatch": bad, "ok": not bad}


def records(boot_id: str):
    d = RAW / "boots" / f"{boot_id}.attempt0"
    return [json.loads(x) for x in (d / "requests.jsonl").read_text().splitlines() if x.strip()]


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mwu_p(a, b):
    """Two-sided Mann-Whitney U, normal approximation with tie correction (descriptive only)."""
    import math
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks = [0.0] * len(allv)
    i = 0
    ties = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = r
        t = j - i + 1
        ties += t ** 3 - t
        i = j + 1
    n1, n2 = len(a), len(b)
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0)
    u = r1 - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    n = n1 + n2
    sd = math.sqrt(n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1))))
    z = (u - mu) / sd if sd > 0 else 0.0
    return {"U": u, "z": z, "p_two_sided": math.erfc(abs(z) / math.sqrt(2))}


def load_clk():
    rows = list(csv.reader((META / "clk.csv").open()))[1:]
    out = {"0": [], "1": []}
    for r in rows:
        if len(r) < 6:
            continue
        t = dt.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
        out[r[5].strip()].append((t, int(r[1].split()[0]), float(r[2].split()[0]), int(r[4].strip(), 16)))
    for v in out.values():
        v.sort()
    return out


def window(samples, t0, t1):
    import bisect
    ts = [s[0] for s in samples]
    i, j = bisect.bisect_left(ts, t0), bisect.bisect_right(ts, t1)
    return samples[i:j]


def clk_stats(ws):
    busy = [w for w in ws if not (w[3] & 0x1)]                    # exclude GpuIdle samples
    if not ws:
        return {"n": 0}
    return {"n": len(ws), "n_busy": len(busy), "frac_swpowercap": sum(1 for w in ws if w[3] & 0x4) / len(ws),
            "frac_swpowercap_of_busy": (sum(1 for w in busy if w[3] & 0x4) / len(busy)) if busy else None,
            "sm_mhz_mean_busy": (sum(w[1] for w in busy) / len(busy)) if busy else None,
            "sm_mhz_min_busy": min((w[1] for w in busy), default=None),
            "power_w_mean_busy": (sum(w[2] for w in busy) / len(busy)) if busy else None,
            "other_bits": sorted({hex(w[3] & ~0x5) for w in ws if w[3] & ~0x5})}


def main():
    res = {"job": JOB}
    res["sha256"] = sha_check(RAW)
    reg = A.analyze(RAW)
    prelim = json.loads((RUN / "ANALYSIS_PRELIM.json").read_text())
    res["registered_equals_prelim"] = json.loads(json.dumps(reg, sort_keys=True)) == prelim
    (HERE / "ANALYSIS_REGISTERED_LOCAL.json").write_text(json.dumps(reg, indent=1, sort_keys=True) + "\n")
    plan = json.loads((RAW / "plan.json").read_text())["plan"]
    bm = {m: S.bytes_model(m) for m in S.MODELS}
    res["bytes_model"] = bm
    res["bytes_per_cell_GB"] = {f"{m}|{L}": (bm[m]["s"] + bm[m]["k"] * L) / 1e9 for m in S.MODELS for L in S.LENGTHS}

    # ---- per boot / per (boot, L) values -------------------------------------------------------------------------
    clk = load_clk()
    boots = {}
    for b in plan["boots"] + plan["gate"]:
        recs = records(b["boot_id"])
        t0 = min(r["t_send_utc"] for r in recs)
        t1 = max(r["t_send_utc"] + (r.get("decode_e2e_s") or 0) for r in recs)
        ent = {"model": b["model"], "path": b["path"], "block": b.get("block"), "t0_utc": dt.datetime.fromtimestamp(t0, dt.timezone.utc).isoformat(),
               "t1_utc": dt.datetime.fromtimestamp(t1, dt.timezone.utc).isoformat(), "dur_s": t1 - t0,
               "gpu0": clk_stats(window(clk["0"], t0, t1)), "gpu1": clk_stats(window(clk["1"], t0, t1)), "per_L": {}}
        if b["boot_id"].startswith("XFER_b"):
            ent["length_order"] = b["lengths"]
            for L in S.LENGTHS:
                rs = [r for r in recs if r["phase"] == "meas" and r["L"] == L and A.is_valid(r)]
                for r in rs:                                     # GPU 0 clock during this request's prefill response
                    w = window(clk["0"], r["t_send_utc"], r["t_send_utc"] + r["prefill_resp_s"])
                    st = clk_stats(w)
                    r["_gpu0_mhz"] = st.get("sm_mhz_mean_busy")
                    r["_gpu0_cap"] = st.get("frac_swpowercap")
                lt0 = min(r["t_send_utc"] for r in rs)
                lt1 = max(r["t_send_utc"] + r["decode_e2e_s"] for r in rs)
                x = [r["kv_xfer_ms"] for r in rs]
                pf = [r["stages"][S.PREFILL_STAGE][0] * 1e3 for r in rs]
                stg = [r["stages"][S.XFER_STAGE][0] * 1e3 for r in rs]
                ent["per_L"][L] = {
                    "position_in_boot": b["lengths"].index(L), "n": len(rs),
                    "xfer_median_ms": A.median(x), "xfer_q25": q(x, .25), "xfer_q75": q(x, .75), "xfer_min": min(x), "xfer_max": max(x),
                    "prefill_median_ms": A.median(pf), "prefill_min": min(pf), "prefill_max": max(pf),
                    "ratio": A.median(x) / A.median(pf),
                    "stage_xfer_minus_metric_median_ms": A.median([s - v for s, v in zip(stg, x)]),
                    "gpu0_window": clk_stats(window(clk["0"], lt0, lt1)),
                    "req_gpu0_mhz": [r["_gpu0_mhz"] for r in rs], "xfer_seq": x, "prefill_seq": pf,
                    "seq": [r["seq"] for r in rs]}
        boots[b["boot_id"]] = ent
    res["boots"] = boots
    res["job_clk_summary"] = json.loads((META / "clk_summary.json").read_text())
    # where the SW power cap samples are: inside measurement boots, inside gate, or outside any boot
    allw = []
    for bid, e in boots.items():
        t0 = dt.datetime.fromisoformat(e["t0_utc"]).timestamp()
        t1 = dt.datetime.fromisoformat(e["t1_utc"]).timestamp()
        allw.append((t0, t1, bid))
    cap_by = {}
    for t, mhz, w, m in clk["0"]:
        if m & 0x4:
            k = next((bid for t0, t1, bid in allw if t0 <= t <= t1), "outside_request_windows")
            cap_by[k] = cap_by.get(k, 0) + 1
    res["gpu0_swpowercap_samples_by_boot"] = cap_by

    # ---- (c) throttle vs prefill --------------------------------------------------------------------------------
    pairs = []                                                   # (model, L, rel prefill vs cell pooled median, rel clock)
    for m in S.MODELS:
        for L in S.LENGTHS:
            cell = [(r_pf, mhz) for bid, e in boots.items() if bid.startswith("XFER_b") and e["model"] == m
                    for r_pf, mhz in zip(e["per_L"][L]["prefill_seq"], e["per_L"][L]["req_gpu0_mhz"]) if mhz]
            if len(cell) < 10:
                continue
            med = A.median([p for p, _ in cell])
            mmed = A.median([c for _, c in cell])
            pairs += [(m, L, p / med - 1, c / mmed - 1) for p, c in cell]
    import math
    def pearson(xs, ys):
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        sxx = sum((a - mx) ** 2 for a in xs)
        syy = sum((b - my) ** 2 for b in ys)
        return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None
    big = [p for p in pairs if p[1] >= 8192]
    res["prefill_vs_clock_within_cell"] = {
        "n_req_L_ge_8192": len(big), "pearson_relprefill_relclock_L_ge_8192": pearson([p[2] for p in big], [p[3] for p in big]),
        "slope_relprefill_per_relclock_L_ge_8192": (A.ols([p[3] for p in big], [p[2] for p in big]) or [None])[0]}
    # prefill boot-to-boot agreement (per cell)
    pf_gap = {}
    for m in S.MODELS:
        for p in S.PATHS:
            for L in S.LENGTHS:
                v = [e["per_L"][L]["prefill_median_ms"] for bid, e in boots.items() if bid.startswith("XFER_b") and e["model"] == m and e["path"] == p]
                pf_gap[f"{m}|{p}|{L}"] = max(v) / min(v) - 1
    res["prefill_boot_gap_frac"] = pf_gap
    res["prefill_boot_gap_frac_max"] = max(pf_gap.values())
    # same model, all 4 boots (both paths): prefill is on GPU 0 in every boot, path should not matter
    pf4 = {}
    for m in S.MODELS:
        for L in S.LENGTHS:
            v = [e["per_L"][L]["prefill_median_ms"] for bid, e in boots.items() if bid.startswith("XFER_b") and e["model"] == m]
            pf4[f"{m}|{L}"] = {"min": min(v), "max": max(v), "gap_frac": max(v) / min(v) - 1}
    res["prefill_4boot_gap"] = pf4
    # counterfactual bound: prefill scaled by (cell mean busy clock / 1410), i.e. as if no SW power cap and compute ∝ clock
    cf = {}
    for p in S.PATHS:
        out = []
        for bid, e in boots.items():
            if bid.startswith("XFER_b") and e["model"] == "a31" and e["path"] == p:
                c = e["per_L"][S.FOLD_LEN]
                mhz = c["gpu0_window"]["sm_mhz_mean_busy"]
                scale = mhz / 1410.0
                out.append({"boot": bid, "ratio": c["ratio"], "gpu0_mhz_mean_busy": mhz, "frac_cap": c["gpu0_window"]["frac_swpowercap"],
                            "ratio_if_1410": c["xfer_median_ms"] / (c["prefill_median_ms"] * scale),
                            "interval": A.fold_interval(c["ratio"]), "interval_if_1410": A.fold_interval(c["xfer_median_ms"] / (c["prefill_median_ms"] * scale)),
                            "prefill_factor_needed_to_reach_boundary": (c["ratio"] / S.KEEP_FROM) if p == "tcp" else (c["ratio"] / S.FOLD_BELOW)})
        cf[p] = out
    res["fold_counterfactual_no_powercap"] = cf
    # Nano prefill slope vs CM-2 floor (9 ms + 0.111 ms/token, TTFT, L 1k-16k)
    npf = {}
    for rng_name, Ls in (("1k_16k", [L for L in S.LENGTHS if L <= 16384]), ("1k_64k", list(S.LENGTHS))):
        xs, ys = [], []
        for bid, e in boots.items():
            if bid.startswith("XFER_b") and e["model"] == "nano":
                for L in Ls:
                    xs.append(L)
                    ys.append(e["per_L"][L]["prefill_median_ms"])
        sl, ic, r2 = A.ols(xs, ys)
        npf[rng_name] = {"slope_ms_per_token": sl, "intercept_ms": ic, "r2": r2, "n_points": len(xs)}
    npf["cm2_floor"] = {"slope_ms_per_token": 0.111, "intercept_ms": 9.0, "what": "TTFT floor, unified mode, L 1k-16k (COSTMODEL.md:43)"}
    npf["ttft_disagg_vs_floor"] = {}
    for L in (1024, 4096, 16384):
        tt = [r["decode_ttft_s"] * 1e3 for bid, e in boots.items() if bid.startswith("XFER_b") and e["model"] == "nano" and e["path"] == "nvlink"
              for r in records(bid) if r["phase"] == "meas" and r["L"] == L]
        npf["ttft_disagg_vs_floor"][L] = {"nvlink_decode_ttft_median_ms": A.median(tt), "floor_ms": 9.0 + 0.111 * L}
    res["nano_prefill_slope"] = npf

    # ---- (a) BOOT_DISAGREE cells ---------------------------------------------------------------------------------
    bd = {}
    for key in [k for k, c in reg["cells"].items() if c["status"] == "BOOT_DISAGREE"]:
        m, p, L = key.split("|")
        L = int(L)
        per = {}
        vals = []
        for bid, e in boots.items():
            if bid.startswith("XFER_b") and e["model"] == m and e["path"] == p:
                c = e["per_L"][L]
                x = c["xfer_seq"]
                vals.append(x)
                per[bid] = {"median": c["xfer_median_ms"], "q25": c["xfer_q25"], "q75": c["xfer_q75"], "min": c["xfer_min"], "max": c["xfer_max"],
                            "first10_median": A.median(x[:10]), "last10_median": A.median(x[10:]), "values_in_order": x,
                            "position_in_boot": c["position_in_boot"], "gpu0_window": c["gpu0_window"],
                            "prefill_median_ms": c["prefill_median_ms"], "stage_minus_metric_ms": c["stage_xfer_minus_metric_median_ms"]}
        bd[key] = {"boot_gap_frac": reg["cells"][key]["boot_gap_frac"], "boots": per, "mwu": mwu_p(vals[0], vals[1]),
                   "pooled_median": A.median(vals[0] + vals[1]),
                   "linear_fit_prediction_ms": None}
        f = reg["fits"][f"{m}|{p}"]
        bd[key]["linear_fit_prediction_ms"] = f["intercept_ms"] + f["slope_ms_per_token"] * L
    res["boot_disagree"] = bd
    gaps = {k: c.get("boot_gap_frac") for k, c in reg["cells"].items()}
    res["boot_gap_frac_all"] = gaps

    # ---- (b) NVLink slope ratio ------------------------------------------------------------------------------------
    nv = {}
    for m in S.MODELS:
        for p in S.PATHS:
            pb = {}
            for bid, e in boots.items():
                if bid.startswith("XFER_b") and e["model"] == m and e["path"] == p:
                    Ls = list(S.LENGTHS)
                    ys = [e["per_L"][L]["xfer_median_ms"] for L in Ls]
                    inc = {f"{Ls[i]}->{Ls[i+1]}": (ys[i + 1] - ys[i]) / (Ls[i + 1] - Ls[i]) for i in range(len(Ls) - 1)}
                    long = A.ols([L for L in Ls if L >= 8192], [y for L, y in zip(Ls, ys) if L >= 8192])
                    pb[bid] = {"incremental_ms_per_token": inc, "fit_L_ge_8192": {"slope": long[0], "intercept": long[1], "r2": long[2]},
                               "fit_all7": dict(zip(("slope", "intercept", "r2"), A.ols(Ls, ys)))}
            nv[f"{m}|{p}"] = pb
    ratios = {}
    for p in S.PATHS:
        ratios[p] = {}
        for blk in (0, 1):
            a = nv[f"a31|{p}"][f"XFER_b{blk}_a31_{p}"]
            n = nv[f"nano|{p}"][f"XFER_b{blk}_nano_{p}"]
            ratios[p][f"block{blk}"] = {
                "all7": a["fit_all7"]["slope"] / n["fit_all7"]["slope"],
                "L_ge_8192": a["fit_L_ge_8192"]["slope"] / n["fit_L_ge_8192"]["slope"],
                "inc_16k_32k": a["incremental_ms_per_token"]["16384->32768"] / n["incremental_ms_per_token"]["16384->32768"],
                "inc_32k_64k": a["incremental_ms_per_token"]["32768->65536"] / n["incremental_ms_per_token"]["32768->65536"]}
    res["slope_or_increment"] = nv
    res["slope_ratio_variants_a31_over_nano"] = ratios
    # marginal bytes/s implied by increments (k per token / ms per token)
    marg = {}
    for key, pb in nv.items():
        m = key.split("|")[0]
        marg[key] = {bid: {seg: (bm[m]["k"] / (v * 1e-3) / 1e9 if v > 0 else None) for seg, v in d["incremental_ms_per_token"].items()} for bid, d in pb.items()}
    res["marginal_rate_GBps_from_increments"] = marg
    res["fit_residuals_registered"] = {}
    for key, f in reg["fits"].items():
        m, p = key.split("|")
        res["fit_residuals_registered"][key] = {L: reg["cells"][f"{m}|{p}|{L}"]["rep_ms"] - (f["intercept_ms"] + f["slope_ms_per_token"] * L)
                                                 for L in S.LENGTHS if reg["cells"][f"{m}|{p}|{L}"]["status"] == "OK"}
    # code facts for NVLink path (mooncake conn.py, byte-identical to the Job's pristine tree; see report)
    res["per_layer_transfer_items"] = {m: 2 * S.arch(m).n_A for m in S.MODELS}
    res["per_item_bytes_per_token"] = {m: bm[m]["k"] / (2 * S.arch(m).n_A) for m in S.MODELS}

    # ---- (d) TCP intercept vs state time ---------------------------------------------------------------------------
    ft, fa = reg["fits"]["nano|tcp"], reg["fits"]["a31|tcp"]
    s = bm["nano"]["s"]
    res["tcp_intercept"] = {
        "nano_intercept_ms": ft["intercept_ms"], "nano_rate_GBps": ft["effective_rate_GBps"], "a31_rate_GBps": fa["effective_rate_GBps"],
        "state_time_at_nano_rate_ms": s / (ft["effective_rate_GBps"] * 1e9) * 1e3,
        "state_time_at_a31_rate_ms": s / (fa["effective_rate_GBps"] * 1e9) * 1e3,
        "state_time_at_1p25_GBps_ms": s / 1.25e9 * 1e3,
        "a31_intercept_ms": fa["intercept_ms"], "a31_intercept_per_boot": {k: v["intercept_ms"] for k, v in fa["per_boot"].items()},
        "nano_intercept_per_boot": {k: v["intercept_ms"] for k, v in ft["per_boot"].items()},
        "nano_intercept_minus_state_time_at_nano_rate_ms": ft["intercept_ms"] - s / (ft["effective_rate_GBps"] * 1e9) * 1e3}
    # analytic s + k L at one common TCP rate vs measured (per cell)
    pred = {}
    for m in S.MODELS:
        for p in S.PATHS:
            for L in S.LENGTHS:
                c = reg["cells"][f"{m}|{p}|{L}"]
                if c["status"] == "OK":
                    pred[f"{m}|{p}|{L}"] = {"bytes": bm[m]["s"] + bm[m]["k"] * L, "rep_ms": c["rep_ms"], "rate_GBps": c["rate_GBps"]}
    res["cell_rates"] = pred
    # one common rate per path from all 14 (13/12) cells: time = c0 + bytes / R
    for p in S.PATHS:
        xs = [v["bytes"] for k, v in pred.items() if k.split("|")[1] == p]
        ys = [v["rep_ms"] for k, v in pred.items() if k.split("|")[1] == p]
        sl, ic, r2 = A.ols(xs, ys)
        res[f"common_bytes_fit_{p}"] = {"ms_per_byte": sl, "rate_GBps": 1 / (sl * 1e-3) / 1e9, "intercept_ms": ic, "r2": r2, "n": len(xs),
                                         "residual_frac": {k: (v["rep_ms"] - (ic + sl * v["bytes"])) / v["rep_ms"] for k, v in pred.items() if k.split("|")[1] == p}}

    figures(reg, boots)
    for e in res["boots"].values():                              # per-request lists stay in memory only (derivable from raw)
        for c in e["per_L"].values():
            for k in ("req_gpu0_mhz", "xfer_seq", "prefill_seq", "seq"):
                c.pop(k, None)
    (HERE / "RECHECK.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")
    print(text(res, reg))


def figures(reg, boots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    colors = {"nano|tcp": "tab:blue", "nano|nvlink": "tab:cyan", "a31|tcp": "tab:red", "a31|nvlink": "tab:orange"}
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, col in colors.items():
        m, p = key.split("|")
        for bid, e in boots.items():
            if bid.startswith("XFER_b") and e["model"] == m and e["path"] == p:
                mk = "o" if e["block"] == 0 else "s"
                Ls = list(S.LENGTHS)
                ax.plot(Ls, [e["per_L"][L]["xfer_median_ms"] for L in Ls], mk + "-", color=col, ms=4, lw=1, alpha=0.85,
                        label=f"{m} {p} (block {e['block']})")
                ax.vlines(Ls, [e["per_L"][L]["xfer_min"] for L in Ls], [e["per_L"][L]["xfer_max"] for L in Ls], color=col, lw=0.6, alpha=0.5)
        f = reg["fits"][key]
        xs = [1024, 65536]
        ax.plot(xs, [f["intercept_ms"] + f["slope_ms_per_token"] * x for x in xs], ":", color=col, lw=1)
    for key in [k for k, c in reg["cells"].items() if c["status"] == "BOOT_DISAGREE"]:
        m, p, L = key.split("|")
        ax.annotate("BOOT_DISAGREE", (int(L), reg["cells"][key]["boots"][f"XFER_b0_{m}_{p}"]["median_ms"]), fontsize=7, xytext=(5, 8), textcoords="offset points")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("input length (tokens)")
    ax.set_ylabel("KV transfer time, kv_transfer_latency_ms (ms)")
    ax.set_title("Transfer time vs length (boot medians; bars = min-max of 20; dotted = registered fit)", fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "xfer_time_vs_length.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for key, col in colors.items():
        m, p = key.split("|")
        for bid, e in boots.items():
            if bid.startswith("XFER_b") and e["model"] == m and e["path"] == p:
                mk = "o" if e["block"] == 0 else "s"
                Ls = list(S.LENGTHS)
                ax.plot(Ls, [e["per_L"][L]["ratio"] for L in Ls], mk + "-", color=col, ms=4, lw=1, label=f"{m} {p} (block {e['block']})")
    ax.axhspan(S.FOLD_BELOW, S.KEEP_FROM, color="grey", alpha=0.15, label="HOLD interval [0.2, 0.5)")
    ax.axhline(S.FOLD_BELOW, color="k", lw=0.6, ls="--")
    ax.axhline(S.KEEP_FROM, color="k", lw=0.6, ls="--")
    ax.axvline(S.FOLD_LEN, color="purple", lw=0.8, ls=":", label="decision length 32,768 (a31 only)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("input length (tokens)")
    ax.set_ylabel("transfer time / prefill_forward time (boot medians)")
    ax.set_title("Transfer / prefill ratio per boot", fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "ratio_vs_length.png", dpi=150)
    plt.close(fig)

    # clock timeline with boot windows
    clk = load_clk()
    fig, ax = plt.subplots(figsize=(10, 4))
    t00 = clk["0"][0][0]
    for g, col in (("0", "tab:red"), ("1", "tab:blue")):
        ax.plot([(s[0] - t00) / 60 for s in clk[g]], [s[1] for s in clk[g]], lw=0.3, color=col, label=f"GPU {g} SM MHz")
    cap = [(s[0] - t00) / 60 for s in clk["0"] if s[3] & 0x4]
    ax.plot(cap, [1450] * len(cap), "|", color="k", ms=4, alpha=0.3, label="GPU 0 SwPowerCap sample")
    for bid, e in boots.items():
        t0 = (dt.datetime.fromisoformat(e["t0_utc"]).timestamp() - t00) / 60
        t1 = (dt.datetime.fromisoformat(e["t1_utc"]).timestamp() - t00) / 60
        ax.axvspan(t0, t1, color="green" if "a31" in bid else "yellow", alpha=0.15)
        ax.text((t0 + t1) / 2, 150, bid.replace("XFER_", ""), rotation=90, fontsize=6, ha="center", va="bottom")
    ax.set_ylim(0, 1500)
    ax.set_xlabel("minutes since first clk sample (08:28:00 UTC)")
    ax.set_ylabel("SM clock (MHz)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "gpu_clock_timeline.png", dpi=150)
    plt.close(fig)


def text(res, reg):
    o = [f"sha256 {res['sha256']}", f"registered analyzer re-run == ANALYSIS_PRELIM.json: {res['registered_equals_prelim']}"]
    o.append("per boot GPU0 SwPowerCap fraction (all samples in request window) / mean busy MHz / GPU1 frac")
    for bid, e in res["boots"].items():
        g0, g1 = e["gpu0"], e["gpu1"]
        o.append(f"  {bid:22s} {e['t0_utc'][11:19]}-{e['t1_utc'][11:19]} cap0={g0.get('frac_swpowercap', 0):.2f} "
                 f"mhz0={g0.get('sm_mhz_mean_busy') or 0:.0f} W0={g0.get('power_w_mean_busy') or 0:.0f} cap1={g1.get('frac_swpowercap', 0):.2f}")
    o.append(f"GPU0 SwPowerCap samples by window: {res['gpu0_swpowercap_samples_by_boot']}")
    o.append(f"prefill boot gap max (same model+path) {res['prefill_boot_gap_frac_max']:.4f}")
    o.append(f"prefill vs clock within cell: {res['prefill_vs_clock_within_cell']}")
    o.append(f"fold counterfactual: {json.dumps(res['fold_counterfactual_no_powercap'], indent=0, default=str)}")
    o.append(f"nano prefill slope: {res['nano_prefill_slope']}")
    for k, v in res["boot_disagree"].items():
        o.append(f"BOOT_DISAGREE {k}: gap {v['boot_gap_frac']:.3f} mwu {v['mwu']} pooled {v['pooled_median']:.2f} fit {v['linear_fit_prediction_ms']:.2f}")
        for bid, d in v["boots"].items():
            o.append(f"   {bid} pos={d['position_in_boot']} med={d['median']:.2f} IQR=[{d['q25']:.2f},{d['q75']:.2f}] min={d['min']:.2f} max={d['max']:.2f} "
                     f"first10={d['first10_median']:.2f} last10={d['last10_median']:.2f} cap0={d['gpu0_window'].get('frac_swpowercap')}")
            o.append("      " + " ".join(f"{x:.2f}" for x in d["values_in_order"]))
    o.append(f"slope ratio variants: {json.dumps(res['slope_ratio_variants_a31_over_nano'], indent=0)}")
    o.append(f"marginal GB/s: {json.dumps(res['marginal_rate_GBps_from_increments'], indent=0)}")
    o.append(f"residuals registered fits: {json.dumps(res['fit_residuals_registered'], indent=0)}")
    o.append(f"tcp intercept: {res['tcp_intercept']}")
    for p in S.PATHS:
        o.append(f"common bytes fit {p}: {res[f'common_bytes_fit_{p}']}")
    return "\n".join(o)


if __name__ == "__main__":
    main()
