#!/usr/bin/env python3
"""Composition batch-slope table from existing raw summaries (CPU only, no new measurement).

Reads
  * J-H1  cap_char/costterms_runs/pdmux-costterms-jh1-6180cfd-20261026121507/analysis.json
          (sealed harness output; per-window engine step S_eng_ms, 4 windows per cell, one boot per composition,
           108v vanilla path, cap 128 fixed, context 73,728, mem 0.6)
  * J-A1 / J-A2 (Nano real weights, 108v and 108u, cap 128 fixed, context 131,072; one window per cell)
  * fixed-batch rounds 1/2 (this directory's report_data.json; cap = batch, original SGLang tree, mem 0.82)
Analytic coefficients come only from scripts/costmodel/analytic_terms.py (decode_coefficients, HBM from report_data.json).

Writes compo_slope_data.json and figures/fig6_compo_step_vs_batch.png, figures/fig7_compo_slope_vs_mamba.png.
Then calls compo_slope_html.py to build RESULT_composition_batch_slope_2026-11-18.html.

Bootstrap convention: seed 1, 10,000 resamples (analyze.py convention); resampling unit = window within a cell
(only within-boot window spread; boot-to-boot spread is reported separately from the repeated a4 / Nano boots).
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1]                                   # workspace/engine-port/results
ENG = RES.parent                                        # workspace/engine-port
sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
import analytic_terms as AT                             # noqa: E402  (the only source of analytic numbers)
sys.path.insert(0, str(RES / "cap_char" / "costterms_harness"))
import ct_fit as CTF                                    # noqa: E402  (sealed J-H1 fit code; read-only import)

RUNS = RES / "cap_char" / "costterms_runs"
JH1 = RUNS / "pdmux-costterms-jh1-6180cfd-20261026121507" / "analysis.json"
JA = {"J-A1": RUNS / "pdmux-costterms-ja1-af28dfe-20261026083233" / "analysis.json",
      "J-A2": RUNS / "pdmux-costterms-ja2-7d4b142-20261026121455" / "analysis.json"}
CAPFB = HERE / "report_data.json"

COMPOS = [(4, 27), (13, 18), (22, 9), (31, 0)]           # (n_attn, n_mamba)
JH1_CELLS = {(8, 2048), (8, 8192), (8, 32768), (32, 2048), (32, 8192)}   # J-H1 common cells (bs, ctx)
C_LO, C_HI = 2048, 8192                                  # the two contexts where J-H1 has both bs 8 and bs 32
B_LO, B_HI = 8, 32
NBOOT, SEED = 10000, 1

# Estimators of the per-request batch slope.  "raw" = two-point slope at a fixed context (contains the KV term);
# the others try to take out the context-dependent part.  Chosen after seeing the cell grid (not pre-registered).
METHODS = [
    ("M1", "raw", f"배치 {B_LO}→{B_HI} 두 점 기울기, 문맥 {C_LO}"),
    ("M2", "raw", f"배치 {B_LO}→{B_HI} 두 점 기울기, 문맥 {C_HI}"),
    ("M3", "ctxfree", f"두 문맥의 기울기를 문맥에 대해 직선으로 이어 문맥 0으로 연장(β = s({C_LO}) − {C_LO}·γ, 측정 γ)"),
    ("M4", "ctxfree", "3항 동시 적합 a + b·배치 + c·배치·문맥 의 b, 보통 최소제곱(공통 5셀)"),
    ("M4r", "ctxfree", "같은 3항 식, 상대오차 가중 최소제곱(봉인 하네스 ct_fit.rel_lstsq = J-H1 F1 방식)"),
    ("M5a", "ctxfree", f"문맥 {C_LO} 기울기에서 해석식 KV 항 c₀·{C_LO} 차감"),
    ("M5b", "ctxfree", f"문맥 {C_HI} 기울기에서 해석식 KV 항 c₀·{C_HI} 차감"),
]


def coeffs(nA, nM, hbm):
    d = AT.decode_coefficients(AT.nano9b_v2(nA, nM), hbm)
    return {"a0_ms": d["a0_s"] * 1e3, "b0_ms_per_req": d["b0_s_per_req"] * 1e3, "c0_ms_per_req_tok": d["c0_s_per_req_token"] * 1e3}


# ------------------------------------------------------------------------------------------------ estimators
def ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def solve3(rows, ys):
    """Least squares for y = a + b*x1 + c*x2 (normal equations, 3x3)."""
    X = [[1.0, r[0], r[1]] for r in rows]
    A = [[sum(X[k][i] * X[k][j] for k in range(len(X))) for j in range(3)] for i in range(3)]
    v = [sum(X[k][i] * ys[k] for k in range(len(X))) for i in range(3)]
    # gaussian elimination
    M = [A[i][:] + [v[i]] for i in range(3)]
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        for r in range(3):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [M[r][k] - f * M[i][k] for k in range(4)]
    return [M[i][3] / M[i][i] for i in range(3)]


def estimators(T, cf):
    """T: {(bs, c): step_ms}.  Returns {method: value} (None when a needed cell is absent)."""
    out = {}
    s_lo = (T[(B_HI, C_LO)] - T[(B_LO, C_LO)]) / (B_HI - B_LO) if (B_HI, C_LO) in T and (B_LO, C_LO) in T else None
    s_hi = (T[(B_HI, C_HI)] - T[(B_LO, C_HI)]) / (B_HI - B_LO) if (B_HI, C_HI) in T and (B_LO, C_HI) in T else None
    out["M1"], out["M2"] = s_lo, s_hi
    if s_lo is not None and s_hi is not None:
        g = (s_hi - s_lo) / (C_HI - C_LO)
        out["M3"] = s_lo - C_LO * g
        out["gamma_M3"] = g
    else:
        out["M3"] = out["gamma_M3"] = None
    keys = sorted(T)
    if len(keys) >= 4:
        a, b, c = solve3([(k[0], k[0] * k[1]) for k in keys], [T[k] for k in keys])
        out["M4"], out["M4_a"], out["M4_c"] = b, a, c
        co = CTF.rel_lstsq([[1.0, k[0], k[0] * k[1]] for k in keys], [T[k] for k in keys])
        out["M4r"], out["M4r_a"], out["M4r_c"] = co[1], co[0], co[2]
    else:
        out["M4"] = out["M4_a"] = out["M4_c"] = out["M4r"] = out["M4r_a"] = out["M4r_c"] = None
    out["M5a"] = None if s_lo is None else s_lo - cf["c0_ms_per_req_tok"] * C_LO
    out["M5b"] = None if s_hi is None else s_hi - cf["c0_ms_per_req_tok"] * C_HI
    return out


def analytic_slope(cf, c):
    return cf["b0_ms_per_req"] + cf["c0_ms_per_req_tok"] * c


# ------------------------------------------------------------------------------------------------ loaders
def jh1_boots():
    d = json.load(open(JH1))
    out = {}
    for name, v in d["boots"].items():
        if not v["t1_windows"] or v["identity"]["model"] != "nano":
            continue
        key = "S_eng_ms" if v["kind"] != "OFF" else "client_gap_ms"
        win = {}
        for w in v["t1_windows"]:
            if w["status"] != "VALID":
                continue
            win.setdefault((w["bs"], w["c"]), []).append(w[key])
        t0 = min(w["t_range"][0] for w in v["t1_windows"] if "t_range" in w) if any("t_range" in w for w in v["t1_windows"]) else None
        cg = {}
        for w in v["t1_windows"]:
            cg.setdefault((w["bs"], w["c"]), []).append(w["client_gap_ms"])
        out[name] = {"n_attn": v["identity"]["n_attn"], "load_format": v["identity"]["load_format"], "kind": v["kind"],
                     "stat": key, "windows": win, "client_windows": cg, "t_start_mono": t0,
                     "harness_F1": d["fits"]["t1"].get(f"J-H1|r1|{v['identity']['tag']}|108v|cap128") if v["kind"] != "OFF" else None}
    return out


def ja_boots():
    out = {}
    for job, p in JA.items():
        d = json.load(open(p))
        for name, v in d["boots"].items():
            if v["identity"].get("mode") not in ("108v", "108u") or v["kind"] != "T1T2" or not v["t1_windows"]:
                continue
            T = {}
            for w in v["t1_windows"]:
                if w["status"] == "VALID":
                    T[(w["bs"], w["c"])] = w["S_eng_ms"]
            out[f"{job} {v['identity']['mode']}"] = {"job": job, "mode": v["identity"]["mode"], "T": T}
    return out


def capfb_tables():
    d = json.load(open(CAPFB))
    out = {}
    for x in d["cells"]:
        if x["label"] != "AGREE":
            continue
        for r in (1, 2):
            out.setdefault((x["model"], r), {})[(x["bs"], x["c"])] = x[f"r{r}"]["step_ms"]
    return d, out


def med_table(windows):
    return {k: statistics.median(v) for k, v in windows.items()}


def boot_estimators(windows, cf, rng):
    keys = sorted(windows)
    samples = {m: [] for m, _, _ in METHODS}
    for _ in range(NBOOT):
        T = {k: statistics.median(rng.choices(windows[k], k=len(windows[k]))) for k in keys}
        e = estimators(T, cf)
        for m, _, _ in METHODS:
            samples[m].append(e[m])
    return samples


def q(xs, p):
    xs = sorted(xs)
    i = (len(xs) - 1) * p
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


# ------------------------------------------------------------------------------------------------ main
def main():
    capd, capT = capfb_tables()
    hbm = capd["hbm_bytes_per_s"]
    CF = {nA: coeffs(nA, nM, hbm) for nA, nM in COMPOS}
    # consistency with the fixed-batch report (same analytic call)
    assert abs(CF[4]["b0_ms_per_req"] - capd["coeffs"]["nano"]["b0_ms_per_req"]) < 1e-12
    assert abs(CF[31]["c0_ms_per_req_tok"] - capd["coeffs"]["a31"]["c0_ms_per_req_tok"]) < 1e-15
    per_layer_b0 = CF[4]["b0_ms_per_req"] / 27
    for nA, nM in COMPOS:                                   # b0 is exactly proportional to n_M in the formula
        assert abs(CF[nA]["b0_ms_per_req"] - per_layer_b0 * nM) < 1e-12

    rng = random.Random(SEED)
    jb = jh1_boots()
    data = {"version": AT.VERSION, "hbm_bytes_per_s": hbm, "analytic": {f"a{k}": v for k, v in CF.items()},
            "per_layer_b0_ms": per_layer_b0, "methods": [{"id": m, "kind": k, "desc": t} for m, k, t in METHODS],
            "nboot": NBOOT, "seed": SEED, "sources": {"JH1": str(JH1.relative_to(RES)), "JA": {k: str(v.relative_to(RES)) for k, v in JA.items()},
                                                       "capfb": CAPFB.name}}

    # --- J-H1 per boot
    rows = []
    for name in sorted(jb, key=lambda n: (jb[n]["n_attn"], jb[n]["kind"], jb[n]["load_format"])):
        b = jb[name]
        cf = CF[b["n_attn"]]
        T = med_table(b["windows"])
        Tc = med_table(b["client_windows"])
        est = estimators(T, cf)
        est_client = estimators(Tc, cf)
        smp = boot_estimators(b["windows"], cf, rng)
        ci = {m: {"sd": statistics.pstdev([x for x in smp[m] if x is not None]),
                  "lo": q([x for x in smp[m] if x is not None], 0.025), "hi": q([x for x in smp[m] if x is not None], 0.975)}
              for m, _, _ in METHODS if est[m] is not None}
        win_spread = {f"{k[0]},{k[1]}": {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v),
                                         "rel_range": (max(v) - min(v)) / statistics.median(v)} for k, v in sorted(b["windows"].items())}
        hf = b["harness_F1"]
        rows.append({"boot": name, "n_attn": b["n_attn"], "n_mamba": 31 - b["n_attn"], "load_format": b["load_format"],
                     "kind": b["kind"], "stat": b["stat"], "t_start_mono": b["t_start_mono"],
                     "cells": {f"{k[0]},{k[1]}": v for k, v in sorted(T.items())}, "window_spread": win_spread,
                     "est": est, "est_client": est_client, "boot_ci": ci,
                     "analytic_slope": {str(c): analytic_slope(cf, c) for c in (C_LO, C_HI)},
                     "ratio_raw_over_analytic": {"M1": est["M1"] / analytic_slope(cf, C_LO), "M2": est["M2"] / analytic_slope(cf, C_HI)},
                     "harness_F1": None if hf is None else {"coef": hf["F1"]["coef"], "accepted": hf["F1"]["accepted"],
                                                            "label": hf["label"], "loo_median": hf["F1"]["loo_median"]}})
    data["jh1_boots"] = rows

    # --- primary composition series: one boot per composition, engine step, dummy weights, telemetry ON
    prim = {r["n_attn"]: r for r in rows if r["kind"] == "T1T2" and r["load_format"] == "dummy"}
    data["primary_boots"] = {f"a{k}": v["boot"] for k, v in prim.items()}

    # per-layer increment: OLS of estimator on n_M (4 points) and end points (a4 - a31)/27, with window bootstrap
    rng2 = random.Random(SEED)
    smp_all = {nA: boot_estimators(jb[prim[nA]["boot"]]["windows"], CF[nA], rng2) for nA, _ in COMPOS}
    comp = {}
    for m, kind, _ in METHODS:
        xs = [nM for _, nM in COMPOS]
        ys = [prim[nA]["est"][m] for nA, _ in COMPOS]
        icpt, slope = ols(xs, ys)
        diffs = [ys[i] - ys[i + 1] for i in range(3)]       # a4-a13, a13-a22, a22-a31 (more Mamba minus fewer)
        mono = all(d_ > 0 for d_ in diffs)
        end = (ys[0] - ys[3]) / 27
        bs_slope, bs_end, bs_mono = [], [], 0
        for i in range(NBOOT):
            yb = [smp_all[nA][m][i] for nA, _ in COMPOS]
            bs_slope.append(ols(xs, yb)[1])
            bs_end.append((yb[0] - yb[3]) / 27)
            bs_mono += all(yb[j] - yb[j + 1] > 0 for j in range(3))
        resid = [y - (icpt + slope * x) for x, y in zip(xs, ys)]
        comp[m] = {"kind": kind, "values": {f"a{nA}": prim[nA]["est"][m] for nA, _ in COMPOS},
                   "analytic": ({f"a{nA}": CF[nA]["b0_ms_per_req"] for nA, _ in COMPOS} if kind == "ctxfree" else
                                {f"a{nA}": analytic_slope(CF[nA], C_LO if m == "M1" else C_HI) for nA, _ in COMPOS}),
                   "adjacent_diffs": diffs, "adjacent_diffs_rel": [d_ / ys[i] for i, d_ in enumerate(diffs)],
                   "monotone_more_mamba_higher": mono, "boot_frac_monotone": bs_mono / NBOOT,
                   "ols_per_layer": slope, "ols_intercept_nM0": icpt, "ols_max_abs_resid": max(abs(r) for r in resid),
                   "ols_per_layer_ci": [q(bs_slope, 0.025), q(bs_slope, 0.975)],
                   "end_per_layer": end, "end_per_layer_ci": [q(bs_end, 0.025), q(bs_end, 0.975)],
                   "per_layer_over_b0": slope / per_layer_b0, "end_over_b0": end / per_layer_b0,
                   "per_layer_over_b0_ci": [q(bs_slope, 0.025) / per_layer_b0, q(bs_slope, 0.975) / per_layer_b0],
                   "a4_over_b0": (prim[4]["est"][m] / CF[4]["b0_ms_per_req"]) if kind == "ctxfree" else None,
                   "a4_minus_b0": (prim[4]["est"][m] - CF[4]["b0_ms_per_req"]) if kind == "ctxfree" else None}
    data["composition"] = comp

    # --- boot-to-boot spread for a4 inside J-H1 (real / dummy / dummy telemetry-off)
    a4rows = [r for r in rows if r["n_attn"] == 4]
    data["a4_boot_spread_jh1"] = {m: {"values": {r["boot"]: r["est"][m] for r in a4rows},
                                      "range": max(r["est"][m] for r in a4rows) - min(r["est"][m] for r in a4rows),
                                      "values_client": {r["boot"]: r["est_client"][m] for r in a4rows},
                                      "range_client": max(r["est_client"][m] for r in a4rows) - min(r["est_client"][m] for r in a4rows)}
                                  for m, _, _ in METHODS}

    # --- J-A Nano real (cap 128 fixed): same estimators + batch-range sensitivity at context 2048
    ja = ja_boots()
    jarows = []
    for name, b in sorted(ja.items()):
        T = b["T"]
        est = estimators(T, CF[4])
        segs = {}
        for b1, b2 in ((1, 8), (8, 32), (32, 48), (48, 96), (32, 96)):
            if (b1, C_LO) in T and (b2, C_LO) in T:
                segs[f"{b1}-{b2}"] = (T[(b2, C_LO)] - T[(b1, C_LO)]) / (b2 - b1)
        bss = sorted(bb for bb, cc in T if cc == C_LO)
        segs["OLS " + ",".join(map(str, bss))] = ols(bss, [T[(bb, C_LO)] for bb in bss])[1]
        jarows.append({"boot": name, "job": b["job"], "mode": b["mode"], "est": est, "segments_c2048": segs,
                       "cells_c2048": {str(bb): T[(bb, C_LO)] for bb in bss}})
    data["ja_nano"] = jarows
    data["ja_spread"] = {m: {"min": min(r["est"][m] for r in jarows), "max": max(r["est"][m] for r in jarows),
                             "range": max(r["est"][m] for r in jarows) - min(r["est"][m] for r in jarows)} for m, _, _ in METHODS}

    # --- fixed-batch rounds (cap = batch): same estimators on Nano and a31 + same batch segments
    cap = []
    for (model, r), T in sorted(capT.items()):
        nA = 4 if model == "nano" else 31
        est = estimators({k: v for k, v in T.items() if k in JH1_CELLS}, CF[nA])     # the same 5 cells as J-H1
        segs = {}
        for c in (128, C_LO):
            for b1, b2 in ((1, 8), (8, 32), (32, 64), (32, 128)):
                if (b1, c) in T and (b2, c) in T:
                    segs[f"c{c} {b1}-{b2}"] = (T[(b2, c)] - T[(b1, c)]) / (b2 - b1)
        cap.append({"model": model, "n_attn": nA, "round": r, "est": est, "segments": segs,
                    "cells": {f"{k[0]},{k[1]}": T[k] for k in sorted(T) if k[1] in (128, C_LO, C_HI) and k[0] <= 128}})
    data["capfb"] = cap
    capm = {}
    for m, kind, _ in METHODS:
        capm[m] = {}
        for r in (1, 2):
            n = next(x for x in cap if x["model"] == "nano" and x["round"] == r)["est"][m]
            a = next(x for x in cap if x["model"] == "a31" and x["round"] == r)["est"][m]
            capm[m][str(r)] = {"nano": n, "a31": a, "end_per_layer": None if (n is None or a is None) else (n - a) / 27,
                               "end_over_b0": None if (n is None or a is None) else (n - a) / 27 / per_layer_b0}
    # capfb-only short-context check (context 128: analytic KV term c0*128 is <= 0.008 ms/req for both models)
    for seg in ("c128 1-8", "c128 8-32"):
        capm["C128 " + seg.split()[1]] = {}
        for r in (1, 2):
            n = next(x for x in cap if x["model"] == "nano" and x["round"] == r)["segments"][seg]
            a = next(x for x in cap if x["model"] == "a31" and x["round"] == r)["segments"][seg]
            capm["C128 " + seg.split()[1]][str(r)] = {"nano": n, "a31": a, "end_per_layer": (n - a) / 27,
                                                      "end_over_b0": (n - a) / 27 / per_layer_b0}
    data["capfb_composition"] = capm

    # --- side-by-side on the same estimator: J-H1 a4 (dummy / real) vs J-A Nano vs capfb Nano; J-H1 a31 vs capfb a31
    sbs = []
    for m, _, _ in METHODS:
        sbs.append({"method": m,
                    "jh1_a4_dummy": prim[4]["est"][m], "jh1_a4_real": next(r for r in rows if r["n_attn"] == 4 and r["load_format"] == "auto")["est"][m],
                    "ja_nano_min": data["ja_spread"][m]["min"], "ja_nano_max": data["ja_spread"][m]["max"],
                    "capfb_nano": [capm[m]["1"]["nano"], capm[m]["2"]["nano"]],
                    "jh1_a31": prim[31]["est"][m], "capfb_a31": [capm[m]["1"]["a31"], capm[m]["2"]["a31"]]})
    data["side_by_side"] = sbs

    out = HERE / "compo_slope_data.json"
    json.dump(data, open(out, "w"), indent=1, ensure_ascii=False, default=str)
    figures(data, prim, jb, capT, CF, HERE / "figures")
    print("wrote", out)
    return data


# ------------------------------------------------------------------------------------------------ figures
def figures(data, prim, jb, capT, CF, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    out.mkdir(exist_ok=True)
    cols = {4: "#1f77b4", 13: "#2ca02c", 22: "#ff7f0e", 31: "#d62728"}

    # Fig 6: J-H1 step vs batch per composition (contexts 2048 / 8192), window min-max bars; capfb Nano / a31 overlaid
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
    for ax, c in zip(axes, (C_LO, C_HI)):
        for nA, nM in COMPOS:
            w = jb[prim[nA]["boot"]]["windows"]
            bs = [b for b in (B_LO, B_HI) if (b, c) in w]
            med = [statistics.median(w[(b, c)]) for b in bs]
            lo = [med[i] - min(w[(b, c)]) for i, b in enumerate(bs)]
            hi = [max(w[(b, c)]) - med[i] for i, b in enumerate(bs)]
            ax.errorbar(bs, med, yerr=[lo, hi], marker="o", color=cols[nA], lw=1.6, capsize=3,
                        label=f"J-H1 a{nA} (Mamba {nM}층)")
            cf = CF[nA]
            ax.plot(bs, [cf["a0_ms"] + (cf["b0_ms_per_req"] + cf["c0_ms_per_req_tok"] * c) * b for b in bs], ls=":", color=cols[nA], lw=1)
        for model, nA, mk in (("nano", 4, "s"), ("a31", 31, "^")):
            for r, ls in ((1, "--"), (2, "-.")):
                T = capT[(model, r)]
                bs = [b for b in (1, 2, 4, 8, 16, 32, 64, 128) if (b, c) in T]
                ax.plot(bs, [T[(b, c)] for b in bs], marker=mk, ls=ls, color=cols[nA], alpha=0.45, ms=4, lw=1,
                        label=f"고정 배치 {r}회차 {'Nano' if model == 'nano' else 'a31'} (cap = 배치)")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("배치 b")
        ax.set_ylabel("decode step 시간 (ms)")
        ax.set_title(f"문맥 {c}: J-H1 조성별(실선, 막대 = 창 4개 최소–최대) / 고정 배치 측정(옅은 선) / 해석식 하한(점선)")
        ax.title.set_fontsize(9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "fig6_compo_step_vs_batch.png", dpi=130)
    plt.close(fig)

    # Fig 7: context-free estimators vs Mamba layer count, analytic b0 line, capfb points
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    xs = [nM for _, nM in COMPOS]
    mk = {"M3": "o", "M4": "s", "M4r": "P", "M5a": "D", "M5b": "v"}
    for m in ("M3", "M4", "M4r", "M5a", "M5b"):
        ys = [data["composition"][m]["values"][f"a{nA}"] for nA, _ in COMPOS]
        ax.plot(xs, ys, marker=mk[m], lw=1.4, label=f"J-H1 {m}")
        cm = data["capfb_composition"][m]
        for r, fc in (("1", "none"), ("2", None)):
            if cm[r]["nano"] is not None:
                ax.scatter([27, 0], [cm[r]["nano"], cm[r]["a31"]], marker=mk[m], facecolors=fc if fc else "gray",
                           edgecolors="gray", s=36, zorder=3)
    ax.plot([0, 27], [0, data["analytic"]["a4"]["b0_ms_per_req"]], color="k", lw=2, ls="--", label="해석식 b0 = n_M × (state 읽기·쓰기 바이트 / HBM)")
    ax.scatter([], [], marker="o", facecolors="none", edgecolors="gray", label="고정 배치 측정 Nano(27)·a31(0), 같은 방법 (속 빈 = 1회차, 회색 = 2회차)")
    ax.set_xlabel("Mamba 층 수 n_M (a31 = 0, a22 = 9, a13 = 18, a4 = 27)")
    ax.set_ylabel("배치 기울기의 문맥 무관 부분 (ms/요청)")
    ax.set_title("조성별 배치 기울기(문맥 무관 부분 추정 4가지) 대 Mamba 층 수 — 기울기 = 층당 증분, 절편 = 공통 부분")
    ax.title.set_fontsize(9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "fig7_compo_slope_vs_mamba.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
    if "--no-html" not in sys.argv:
        import compo_slope_html
        compo_slope_html.main()
