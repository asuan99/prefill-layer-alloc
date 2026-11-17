#!/usr/bin/env python3
"""고정 배치 측정(사전등록 PREREG_CAP_FIXED_BATCH_rev1_2026-11-15) 두 회차의 보고용 집계·그림.  CPU 전용.

정본 계산은 봉인 하네스 `results/motivation/mo_cap_analyze.py`(analyze_fixed·round_agreement·ttft_floor)가 한다.  이 스크립트는
  (1) 그 함수를 두 회차 raw + clk.csv에 다시 돌려 저장된 analysis.json·round_agreement.json과 값이 같은지 확인하고,
  (2) 사전등록 R-1…R-10 항목별 표에 필요한 값을 모으고,
  (3) 해석식 값은 `scripts/costmodel/analytic_terms.py`(mo_cap_spec.AT)로만 계산하고,
  (4) 사전등록에 없는 기술값([사후·미등록] 창 평균 step, [사후 적합] 배치 기울기)을 따로 표시해 내고,
  (5) report_data.json, figures/*.png 를 쓴다.  HTML은 capfb_html.py가 report_data.json에서 만든다.
두 회차를 합친 대표값은 만들지 않는다(R-2·R-5).  봉인 파일(mo_*.py)은 import만 하고 고치지 않는다.

  python3 capfb_report.py            # report_data.json + figures/
"""
from __future__ import annotations

import json
import math
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1]                                   # workspace/engine-port/results
sys.path.insert(0, str(RES / "motivation"))

import mo_cap_analyze as MCA                            # noqa: E402  (sealed; import only)
import mo_cap_spec as CS                                # noqa: E402
import mo_clock as MK                                   # noqa: E402

AT = CS.AT                                              # analytic_terms (the only source of analytic numbers)
HBM = CS.CT.HBM_BYTES_PER_S                             # 2.039e12, ANALYTIC_COST_FORMULAS.md §6
JOBS = {1: "pdmux-motivation-cap-aadd472-20261117103444", 2: "pdmux-motivation-cap-de09fbe-20261117103455"}
BOUND = CS.P("fb_anchor_drift_ln")
JH1 = RES / "cap_char/costterms_runs/pdmux-costterms-jh1-6180cfd-20261026121507/analysis.json"


def raw_dir(r):
    return RES / "motivation_cap_runs" / JOBS[r] / "raw"


def meta_dir(r):
    return RES / "motivation_cap" / "vessl" / JOBS[r] / "meta"


# ------------------------------------------------------------------------------------------------ 1. canonical analysis, reproduced
def canonical():
    res = {r: MCA.analyze_fixed(raw_dir(r), meta_dir(r) / "clk.csv") for r in JOBS}
    for r in JOBS:
        st = json.loads((RES / "motivation_cap_runs" / JOBS[r] / "analysis/analysis.json").read_text())
        a = {(x["model"], x["bs"], x["c"]): x["step_ms"] for x in res[r]["verdict_rows"]}
        s = {(x["model"], x["bs"], x["c"]): x["step_ms"] for x in st["verdict_rows"]}
        assert a.keys() == s.keys() and all(a[k] == s[k] for k in a), f"round {r}: re-run differs from stored analysis.json"
    ra = MCA.round_agreement(res[1], res[2])
    st = json.loads((HERE / "round_agreement.json").read_text())
    assert ra["n"] == st["n"], "round agreement counts differ from stored round_agreement.json"
    return res, ra


# ------------------------------------------------------------------------------------------------ 2. substrate (R-9)
def cgroup(p):
    txt = p.read_text()
    out = {"cpu_max": re.search(r"cpu.max=(.*)", txt).group(1).strip()}
    for tag, key in (("start", "at start"), ("end", "at end")):
        blk = txt.split(f"# {key}")[1].split("# at")[0]
        for k in ("nr_periods", "nr_throttled", "throttled_usec"):
            out[f"{k}_{tag}"] = int(re.search(rf"{k} (\d+)", blk).group(1))
    out["throttled_period_frac"] = ((out["nr_throttled_end"] - out["nr_throttled_start"])
                                    / max(1, out["nr_periods_end"] - out["nr_periods_start"]))
    out["throttled_s"] = (out["throttled_usec_end"] - out["throttled_usec_start"]) / 1e6
    return out


def substrate(r):
    sub = json.loads((meta_dir(r) / "substrate.json").read_text())
    cs = json.loads((meta_dir(r) / "clk_summary.json").read_text())
    samples, bad = MK.read_clk(meta_dir(r) / "clk.csv")
    busy = [s for s in samples if not (s["reasons"] & 0x1)]
    warn = any("SUBSTRATE_WARNING" in p.read_text(errors="replace") for p in meta_dir(r).glob("*.txt"))
    return {"job": JOBS[r], "gpu_uuid": sub["gpu"]["uuid"], "gpu_name": sub["gpu"]["name"], "driver": sub["gpu"]["driver_version"],
            "power_limit": sub["gpu"]["power_limit"], "hostname": sub["hostname"], "commit": sub["commit"][:7],
            "image_digest": sub["image"].split("@")[-1][:19], "clk_samples": len(samples), "clk_bad_rows": bad,
            "clk_summary_throttle_active": cs["throttle_active_samples"], "clk_summary_flag": cs["throttle_flag"],
            "busy_samples": len(busy),
            "busy_power_cap_frac": sum(1 for s in busy if s["reasons"] & 0x4) / len(busy),
            "busy_sm_mhz_p50": statistics.median(s["sm_mhz"] for s in busy),
            "busy_power_w_p50": statistics.median(s["power_w"] for s in busy),
            "reasons_seen": sorted({MK.REASON_BITS[b] for s in samples for b in MK.REASON_BITS if s["reasons"] & b}),
            "substrate_warning": warn, "cgroup": cgroup(meta_dir(r) / "cgroup_cpu.txt")}


# ------------------------------------------------------------------------------------------------ 3. per-cell extras ([사후·미등록])
LOG_RE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] Decode batch, #running-req: (\d+),.*?cuda graph: (\w+), "
                    r"gen throughput \(token/s\): ([0-9.]+)")


def server_log_lines(boot_dir):
    out = []
    for ln in (boot_dir / "server.log").read_text(errors="replace").splitlines():
        m = LOG_RE.match(ln)
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            out.append((t, int(m.group(2)), m.group(3) == "True", float(m.group(4))))
    return out


def cell_extras(r):
    """Per cell of the measurement boots: window mean step of the last-joined request (window length / window tokens), the gap
    quantiles already in the canonical row, the cell position inside its boot, and the server-log gen throughput lines with
    #running-req == b inside [first send, end] (wall clock through the cell's clock pair; log stamps are whole seconds)."""
    job = MCA.load_fixed(raw_dir(r))
    out = {}
    for b in job["boots"]:
        if b["boot"].get("role") != "meas":
            continue
        logs = server_log_lines(raw_dir(r) / "boots" / b["boot"]["boot_id"])
        for pos, c in enumerate(b["cells"]):
            last = max(c["requests"], key=lambda q: q["chunks"][0][0])
            t_lo = MCA._tok_time(last["chunks"], 1 + c["trim_iters"])
            t_hi = MCA._tok_time(last["chunks"], 1 + c["trim_iters"] + c["window_iters"])
            wall, mono = c["clock_pair"]
            w0, w1 = wall + c["t_first_send"] - mono, wall + c["t_end"] - mono
            # a gen-throughput line averages the interval since the previous decode log line; keep a line only when that previous
            # line is also inside the cell and also at #running-req == b (otherwise the interval includes this cell's prefill)
            sel = [x for i, x in enumerate(logs) if i > 0 and math.floor(w0) <= logs[i - 1][0] and x[0] <= math.ceil(w1)
                   and x[1] == c["bs"] and logs[i - 1][1] == c["bs"]]
            gt = [x[3] for x in sel]
            ts = [t for t, _ in last["chunks"] if t_lo and t_hi and t_lo <= t <= t_hi]
            gmax = max((y - x for x, y in zip(ts, ts[1:])), default=None)
            out[(c["model"], c["bs"], c["c"])] = {
                "window_mean_step_ms": (t_hi - t_lo) / c["window_iters"] * 1000.0 if t_lo and t_hi else None,
                "pos_in_boot": pos, "n_cells_in_boot": len(b["cells"]),
                "window_max_gap_ms": gmax * 1000.0 if gmax else None,
                "window_mean_excl_max_gap_ms": ((t_hi - t_lo - gmax) / (c["window_iters"] - 1) * 1000.0) if gmax else None,
                "server_gen_tps_p50": statistics.median(gt) if gt else None, "server_log_lines": len(gt),
                "server_cuda_graph": sorted({x[2] for x in sel})}
    return out


# ------------------------------------------------------------------------------------------------ 4. analytic values
def analytic(model, bs, c):
    d = AT.decode_step(CS.arch(model), bs, int(c))
    return d


def coeffs(model):
    d = AT.decode_coefficients(CS.arch(model), HBM)
    return {"a0_ms": d["a0_s"] * 1e3, "b0_ms_per_req": d["b0_s_per_req"] * 1e3, "c0_ms_per_req_tok": d["c0_s_per_req_token"] * 1e3}


# ------------------------------------------------------------------------------------------------ 5. [사후 적합] batch slope
def ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - s * mx, s


def lstsq3(rows):
    """T = a + beta*b + gamma*b*ctx by normal equations (3x3), no numpy dependency in the math."""
    X = [(1.0, b, b * x) for b, x, _ in rows]
    y = [t for _, _, t in rows]
    A = [[sum(X[k][i] * X[k][j] for k in range(len(X))) for j in range(3)] for i in range(3)]
    v = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(3)]
    # Gauss-Jordan
    M = [A[i] + [v[i]] for i in range(3)]
    for i in range(3):
        p = max(range(i, 3), key=lambda k: abs(M[k][i]))
        M[i], M[p] = M[p], M[i]
        for k in range(3):
            if k != i:
                f = M[k][i] / M[i][i]
                M[k] = [M[k][j] - f * M[i][j] for j in range(4)]
    return [M[i][3] / M[i][i] for i in range(3)]


def slope_fits(res, labels):
    """Per round, model, context: OLS step = A + S*b over the batches whose cell is AGREE (both rounds), >= 3 points.
    Then per round and model: S(c) = beta + gamma*ctx over the contexts, and the joint 3-term fit over every AGREE cell.
    Each round is fitted on its own values -- nothing is merged."""
    out = {"per_context": [], "slope_vs_ctx": [], "joint": []}
    for r in JOBS:
        rows = {(x["model"], x["bs"], x["c"]): x for x in res[r]["verdict_rows"] if x.get("step_ms") is not None}
        for m in CS.MODELS:
            cf = coeffs(m)
            pts_all = []
            for c in sorted({k[2] for k in rows if k[0] == m}):
                pts = sorted((k[1], rows[k]["step_ms"], rows[k]["ctx_mean"]) for k in rows
                             if k[0] == m and k[2] == c and labels.get(k) == "AGREE")
                pts_all += [(b, x, t) for b, t, x in pts]
                if len(pts) < 3:
                    continue
                A, S = ols([p[0] for p in pts], [p[1] for p in pts])
                ctx = sum(p[2] for p in pts) / len(pts)
                res_max = max(abs((A + S * b) / t - 1) for b, t, _ in pts)
                out["per_context"].append({"round": r, "model": m, "c": c, "n": len(pts), "bs": [p[0] for p in pts],
                                           "intercept_ms": A, "slope_ms_per_req": S, "max_rel_resid": res_max, "ctx_mean": ctx,
                                           "pred_intercept_ms": cf["a0_ms"],
                                           "pred_slope_ms_per_req": cf["b0_ms_per_req"] + cf["c0_ms_per_req_tok"] * ctx})
            pc = [p for p in out["per_context"] if p["round"] == r and p["model"] == m]
            g0, g1 = ols([p["ctx_mean"] for p in pc], [p["slope_ms_per_req"] for p in pc])
            out["slope_vs_ctx"].append({"round": r, "model": m, "n_contexts": len(pc), "beta_ms_per_req": g0,
                                        "gamma_ms_per_req_tok": g1, "pred_b0_ms_per_req": cf["b0_ms_per_req"],
                                        "pred_c0_ms_per_req_tok": cf["c0_ms_per_req_tok"]})
            a, be, ga = lstsq3(pts_all)
            rel = [abs((a + be * b + ga * b * x) / t - 1) for b, x, t in pts_all]
            out["joint"].append({"round": r, "model": m, "n": len(pts_all), "a_ms": a, "beta_ms_per_req": be, "gamma_ms_per_req_tok": ga,
                                 "rel_resid_median": statistics.median(rel), "rel_resid_max": max(rel),
                                 "pred": cf})
    return out


# ------------------------------------------------------------------------------------------------ 6. J-H1 overlap (side by side only)
def jh1_overlap(res):
    d = json.loads(JH1.read_text())
    t1, cl = d["tables"]["t1"], d["tables"]["t1_client_secondary"]
    out = []
    for tag, m in (("real_a4", "nano"), ("dummy_a31", "a31")):
        key = f"J-H1|r1|{tag}|108v|cap128"
        for cell, eng in sorted(t1[key]["cells"].items(), key=lambda kv: tuple(map(int, kv[0].split("x")))):
            b, c = map(int, cell.split("x"))
            ours = {r: next((x["step_ms"] for x in res[r]["verdict_rows"] if (x["model"], x["bs"], x["c"]) == (m, b, c)), None) for r in JOBS}
            out.append({"jh1_variant": tag, "model": m, "bs": b, "c": c, "jh1_engine_ms": eng,
                        "jh1_client_ms": cl.get(f"{key}|{b}|{c}", {}).get("client_gap_ms"), "ours_ms": ours})
    return out


# ------------------------------------------------------------------------------------------------ 7. audit additions (2026-11-17, one audit)
def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sx, sy = math.sqrt(sum((x - mx) ** 2 for x in xs)), math.sqrt(sum((y - my) ** 2 for y in ys))
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy) if sx and sy else None


def audit_block(res, lab, cells, ratio):
    """[사후 적합] numbers the audit asked for: how the Nano batch slope against b0 moves with the fit choice (B1), the
    per-segment slopes (M7), the signed residual against the byte ratio (M3), step difference against the power-cap share
    difference (M6), and the J-H1 slope by composition (other GPU / engine tree; direction only)."""
    b0 = coeffs("nano")["b0_ms_per_req"]
    out = {"b0_nano_ms_per_req": b0, "fit_choices": {}, "matched_b1_16": {}, "segments": {}}
    for r in JOBS:
        rows = {(x["model"], x["bs"], x["c"]): x for x in res[r]["verdict_rows"] if x.get("step_ms") is not None}

        def pts(m, c, bmax):
            return sorted((k[1], rows[k]["step_ms"], rows[k]["ctx_mean"]) for k in rows
                          if k[0] == m and k[2] == c and k[1] <= bmax and lab.get(k) == "AGREE")

        def slope(m, c, bmax):
            q = pts(m, c, bmax)
            return ols([x[0] for x in q], [x[1] for x in q])[1], [x[0] for x in q], sum(x[2] for x in q) / len(q)

        n256, bs256, _ = slope("nano", 128, 256)
        n128, bs128, _ = slope("nano", 128, 128)
        a128, bsa, _ = slope("a31", 128, 128)
        beta = {}
        for m in CS.MODELS:
            pc = []
            for c in sorted({k[2] for k in rows if k[0] == m}):
                s, bs, ctx = slope(m, c, 16)
                if bs == [1, 2, 4, 8, 16]:
                    pc.append((ctx, s))
            g0, g1 = ols([x[0] for x in pc], [x[1] for x in pc])
            beta[m] = {"beta_ms_per_req": g0, "gamma_ms_per_req_tok": g1, "n_contexts": len(pc)}
        out["matched_b1_16"][r] = beta
        d = beta["nano"]["beta_ms_per_req"] - beta["a31"]["beta_ms_per_req"]
        out["fit_choices"][r] = [
            {"method": "nano_b1_256_c128", "bs": bs256, "value": n256, "over_b0": n256 / b0},
            {"method": "nano_b1_128_c128", "bs": bs128, "value": n128, "over_b0": n128 / b0},
            {"method": "nano_minus_a31_b1_128_c128", "bs": bsa, "value": n128 - a128, "a31": a128, "over_b0": (n128 - a128) / b0},
            {"method": "beta_nano_minus_beta_a31_b1_16", "value": d, "over_b0": d / b0}]
        seg = {}
        for m in CS.MODELS:
            q = pts(m, 128, 256)
            seg[m] = [{"b_lo": x[0], "b_hi": y[0], "slope_ms_per_req": (y[1] - x[1]) / (y[0] - x[0])} for x, y in zip(q, q[1:])]
        out["segments"][r] = seg
    res_b = {}
    for r in ("1", "2"):
        lb = [(x["bs"], x["c"], math.log(x["a31_over_nano"][r] / x["bytes_ratio"]), math.log(x["a31_over_nano"][r] / x["flops_ratio"])) for x in ratio]
        long_big = [v[2] for v in lb if v[2] <= -0.10]                    # cells where the byte ratio over-predicts by >= 10%
        bc_min = min(v[0] * v[1] for v in lb if v[2] <= -0.10)

        def med(sel, i):
            return statistics.median(abs(v[i]) for v in lb if sel(v))
        res_b[r] = {"n": len(lb), "n_c_le_2048": sum(1 for v in lb if v[1] <= 2048),
                    "long_big_n": len(long_big), "long_big_ln_min": min(long_big), "long_big_ln_max": max(long_big),
                    "long_big_ln_median": statistics.median(long_big), "long_big_min_b_times_c": bc_min,
                    "n_b_times_c_ge_that": sum(1 for v in lb if v[0] * v[1] >= bc_min),
                    "n_positive": sum(1 for v in lb if v[2] > 0),
                    "c_ge_8192": {"bytes": med(lambda v: v[1] >= 8192, 2), "flops": med(lambda v: v[1] >= 8192, 3)},
                    "b_le_4": {"bytes": med(lambda v: v[0] <= 4, 2), "flops": med(lambda v: v[0] <= 4, 3)}}
    out["bytes_ratio_residual"] = res_b
    ag = [x for x in cells if x["label"] == "AGREE"]
    dx = [x["r2"]["clk_limited_frac"] - x["r1"]["clk_limited_frac"] for x in ag]
    dy = [math.log(x["r2"]["step_ms"] / x["r1"]["step_ms"]) for x in ag]
    out["step_vs_power_cap"] = {"n": len(ag), "slope_ln_per_unit_frac": ols(dx, dy)[1], "pearson_r": pearson(dx, dy),
                                "max_abs_ln_step": max(abs(y) for y in dy), "max_abs_dfrac": max(abs(x) for x in dx)}
    d = json.loads(JH1.read_text())["tables"]["t1"]
    comp = []
    for tag, n_m in (("dummy_a4", 27), ("dummy_a13", 18), ("dummy_a22", 9), ("dummy_a31", 0)):
        c = d[f"J-H1|r1|{tag}|108v|cap128"]["cells"]
        comp.append({"variant": tag, "n_mamba": n_m, "b8_ms": c["8x2048"], "b32_ms": c["32x2048"], "slope_ms_per_req": (c["32x2048"] - c["8x2048"]) / 24})
    out["jh1_composition"] = comp
    return out


# ------------------------------------------------------------------------------------------------ main assembly
def build():
    res, ra = canonical()
    lab = {(x["model"], x["bs"], x["c"]): x["label"] for x in ra["rows"]}
    ext = {r: cell_extras(r) for r in JOBS}
    cells = []
    for x in ra["rows"]:
        k = (x["model"], x["bs"], x["c"])
        row = {"model": k[0], "bs": k[1], "c": k[2], "label": x["label"], "abs_ln_ratio": x.get("abs_ln_ratio")}
        for r in JOBS:
            v = next(y for y in res[r]["verdict_rows"] if (y["model"], y["bs"], y["c"]) == k)
            cr = next(y for y in res[r]["cell_rows"] if (y["model"], y["bs"], y["c"]) == k)
            row[f"r{r}"] = {"status": cr["status"], "step_ms": v.get("step_ms"), "p10_ms": v.get("step_p10_ms"), "p90_ms": v.get("step_p90_ms"),
                            "tokens_per_s": v.get("tokens_per_s"), "bytes_per_step": v.get("bytes_per_step"), "bytes_per_s": v.get("bytes_per_s"),
                            "largest_term": v.get("largest_term"), "roofline_ms": v.get("roofline_ms"),
                            "step_over_roofline": v.get("step_over_roofline"), "ctx_mean": v.get("ctx_mean"), "c_in": v.get("c_in"),
                            "labels": v.get("labels"), "ttft_s": cr.get("ttft_s"), "kv_tokens": cr.get("kv_tokens"),
                            "clk_limited_frac": cr.get("clk_limited_frac"), "clk_sm_mhz_p50": cr.get("clk_sm_mhz_p50"),
                            "clk_power_w_p50": cr.get("clk_power_w_p50"), **ext[r].get(k, {})}
        an = analytic(k[0], k[1], k[2])
        row["analytic_nominal_c"] = {"flops": an["flops"], "bytes_total": an["bytes_total"]}
        cells.append(row)

    # doubling gain per round (canonical function, per Job) + the label of both cells
    dg = []
    for r in JOBS:
        for g in res[r]["doubling_gain"]:
            dg.append(dict(g, round=r, labels=[lab.get((g["model"], g["bs"], g["c"])), lab.get((g["model"], g["bs"] // 2, g["c"]))]))

    # a31 / Nano (R-5) with analytic ratios at nominal c
    ratio = []
    for x in ra["model_ratio"]:
        fn, fa = analytic("nano", x["bs"], x["c"]), analytic("a31", x["bs"], x["c"])
        ratio.append(dict(x, flops_ratio=fa["flops"] / fn["flops"], bytes_ratio=fa["bytes_total"] / fn["bytes_total"]))

    # R-10: max tokens/s cell per model and round, client vs server log
    r10 = []
    for r in JOBS:
        for m in CS.MODELS:
            v = max((y for y in res[r]["verdict_rows"] if y["model"] == m and y.get("tokens_per_s")), key=lambda y: y["tokens_per_s"])
            e = ext[r][(m, v["bs"], v["c"])]
            r10.append({"round": r, "model": m, "bs": v["bs"], "c": v["c"], "client_tokens_per_s": v["tokens_per_s"],
                        "server_gen_tps_p50": e["server_gen_tps_p50"], "server_log_lines": e["server_log_lines"],
                        "window_mean_tokens_per_s": v["bs"] * 1000.0 / e["window_mean_step_ms"], "label": lab[(m, v["bs"], v["c"])]})

    # per-round / per-model clock column summary (R-9, descriptive)
    clk = []
    for r in JOBS:
        for m in CS.MODELS:
            cr = [y for y in res[r]["cell_rows"] if y["model"] == m and y.get("clk_limited_frac") is not None]
            clk.append({"round": r, "model": m, "n_cells": len(cr),
                        "limited_frac_median": statistics.median(y["clk_limited_frac"] for y in cr),
                        "limited_frac_max": max(y["clk_limited_frac"] for y in cr),
                        "sm_mhz_p50_min": min(y["clk_sm_mhz_p50"] for y in cr), "sm_mhz_p50_median": statistics.median(y["clk_sm_mhz_p50"] for y in cr),
                        "power_w_p50_median": statistics.median(y["clk_power_w_p50"] for y in cr),
                        "power_w_p50_max": max(y["clk_power_w_p50"] for y in cr),
                        "reasons": sorted({z for y in cr for z in y.get("clk_reasons", [])})})

    # bimodal-gap screen ([사후·미등록]): cells whose gap p10 < 0.5 x median in either round, and window-mean vs median
    screen = []
    for row in cells:
        for r in JOBS:
            v = row[f"r{r}"]
            if v.get("step_ms") and (v["p10_ms"] < 0.5 * v["step_ms"] or abs(math.log(v["window_mean_step_ms"] / v["step_ms"])) > BOUND):
                screen.append({"model": row["model"], "bs": row["bs"], "c": row["c"], "round": r, "label": row["label"], "step_ms": v["step_ms"],
                               "p10_ms": v["p10_ms"], "p90_ms": v["p90_ms"], "window_mean_step_ms": v["window_mean_step_ms"]})
    wm_disagree = []
    for row in cells:
        if row["label"] == "ROUND_DISAGREE":
            a, b = row["r1"]["window_mean_step_ms"], row["r2"]["window_mean_step_ms"]
            wm_disagree.append({"bs": row["bs"], "c": row["c"], "model": row["model"], "wm_r1": a, "wm_r2": b, "wm_abs_ln": abs(math.log(b / a))})
    wm_all = [abs(math.log(row["r2"]["window_mean_step_ms"] / row["r1"]["window_mean_step_ms"])) for row in cells]

    data = {"jobs": JOBS, "bound_ln": BOUND, "analytic_version": AT.VERSION, "hbm_bytes_per_s": HBM,
            "counts": {r: res[r]["counts"] for r in JOBS}, "flags": {r: res[r]["flags"] for r in JOBS},
            "failed_attempts": {r: res[r]["failed_attempts"] for r in JOBS}, "anchor": {r: res[r]["anchor"] for r in JOBS},
            "round_n": ra["n"], "substrate": {r: substrate(r) for r in JOBS}, "clk_cells": clk, "cells": cells,
            "doubling_gain": dg, "model_ratio": ratio, "ttft_floor": ra["ttft_floor"],
            "coeffs": {m: coeffs(m) for m in CS.MODELS}, "fits": slope_fits(res, lab), "r10": r10,
            "gap_screen": screen, "window_mean_disagree": wm_disagree,
            "window_mean_abs_ln_all": {"n": len(wm_all), "max": max(wm_all), "n_over_bound": sum(1 for x in wm_all if x > BOUND)},
            "jh1_overlap": jh1_overlap(res)}

    # descriptive summaries used by the report text (every number in the HTML comes from this file)
    summ = {"ratio_vs_analytic": {}, "ranges": {}, "ttft_local": []}
    for r in ("1", "2"):
        lf = [abs(math.log(x["a31_over_nano"][r] / x["flops_ratio"])) for x in ratio]
        lb = [abs(math.log(x["a31_over_nano"][r] / x["bytes_ratio"])) for x in ratio]
        summ["ratio_vs_analytic"][r] = {"n": len(lf), "median_abs_ln_vs_flops": statistics.median(lf),
                                        "median_abs_ln_vs_bytes": statistics.median(lb), "n_closer_to_bytes": sum(1 for a, b in zip(lf, lb) if b < a)}
        for m in CS.MODELS:
            v = [row[f"r{r}"] for row in cells if row["model"] == m and row[f"r{r}"].get("step_ms") and row["label"] == "AGREE"]
            summ["ranges"][f"{r}|{m}"] = {"bytes_per_s_min": min(x["bytes_per_s"] for x in v), "bytes_per_s_max": max(x["bytes_per_s"] for x in v),
                                          "step_over_roofline_min": min(x["step_over_roofline"] for x in v),
                                          "step_over_roofline_max": max(x["step_over_roofline"] for x in v), "n": len(v)}
    pts = ra["ttft_floor"]["points"]
    for a, b in zip(pts, pts[1:]):
        summ["ttft_local"].append({"c_in_lo": a["c_in"], "c_in_hi": b["c_in"],
                                   "loglog_slope": math.log(b["floor_s"] / a["floor_s"]) / math.log(b["c_in"] / a["c_in"]),
                                   "ms_per_token": (b["floor_s"] - a["floor_s"]) / (b["c_in"] - a["c_in"]) * 1e3})
    data["summary"] = summ
    data["audit"] = audit_block(res, lab, cells, ratio)
    data["grid"] = {m: {"predicted": [list(x) for x in CS.predicted_cells(m)]} for m in CS.MODELS}
    return data


# ------------------------------------------------------------------------------------------------ figures
def figures(data, out):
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
    cells = data["cells"]
    cmap = plt.get_cmap("viridis")

    # Fig 1: step vs batch, per context, two models, two rounds
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, m, title in zip(axes, ("nano", "a31"), ("Nano-9B-v2 (실가중치)", "a31 (같은 골격·전부 attention, dummy 가중치)")):
        cs = sorted({x["c"] for x in cells if x["model"] == m})
        for i, c in enumerate(cs):
            col = cmap(i / max(1, len(cs) - 1))
            pts = sorted((x["bs"], x) for x in cells if x["model"] == m and x["c"] == c)
            for r, mk, ls in ((1, "o", "-"), (2, "x", "--")):
                ax.plot([b for b, _ in pts], [x[f"r{r}"]["step_ms"] for _, x in pts], marker=mk, ls=ls, color=col, ms=4, lw=1,
                        label=f"c={c}" if r == 1 else None)
            for b, x in pts:
                if x["label"] == "ROUND_DISAGREE":
                    ax.plot([b, b], [x["r1"]["step_ms"], x["r2"]["step_ms"]], color="red", lw=2.5, alpha=.6)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("배치 b (동시 decode 요청 수)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3, which="both")
    axes[0].set_ylabel("decode step 시간 중앙값 (ms)")
    axes[1].legend(fontsize=7, ncol=2, title="문맥 (o─ 1회차, x-- 2회차)", title_fontsize=7)
    fig.suptitle("문맥별 decode step 시간 대 배치 [측정 1·2회차]; 빨간 세로선 = 회차 불일치(ROUND_DISAGREE) 셀의 두 값", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig1_step_vs_batch.png", dpi=130)
    plt.close(fig)

    # Fig 2: a31/Nano ratio vs context, per batch, two rounds + analytic ratios
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bss = sorted({x["bs"] for x in data["model_ratio"]})
    for i, b in enumerate(bss):
        col = plt.get_cmap("plasma")(i / max(1, len(bss) - 1) * .9)
        pts = sorted((x["c"], x) for x in data["model_ratio"] if x["bs"] == b)
        ax.plot([c for c, _ in pts], [x["a31_over_nano"]["1"] for _, x in pts], "o-", color=col, ms=4, lw=1, label=f"b={b}")
        ax.plot([c for c, _ in pts], [x["a31_over_nano"]["2"] for _, x in pts], "x--", color=col, ms=5, lw=.8)
    cs = sorted({x["c"] for x in data["model_ratio"]})
    fr = {c: next(x["flops_ratio"] for x in data["model_ratio"] if x["c"] == c) for c in cs}
    ax.plot(cs, [fr[c] for c in cs], "k:", lw=2, label="해석식 FLOPs 비(b 무관)")
    for b, sty in ((1, (0, (5, 2))), (64, (0, (1, 1)))):
        pts = sorted((x["c"], x["bytes_ratio"]) for x in data["model_ratio"] if x["bs"] == b)
        if pts:
            ax.plot([c for c, _ in pts], [y for _, y in pts], color="gray", ls=sty, lw=1.5, label=f"해석식 바이트 비 b={b}")
    ax.axhline(1, color="k", lw=.6)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("명목 문맥 c (토큰)")
    ax.set_ylabel("step 시간 비 a31 / Nano")
    ax.set_title("a31/Nano step 시간 비 [측정, o─ 1회차 · x-- 2회차, 두 모델 모두 AGREE 셀] 대 해석식 비", fontsize=10)
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig2_ratio_a31_over_nano.png", dpi=130)
    plt.close(fig)

    # Fig 3: unloaded first-token time vs c_in
    fig, ax = plt.subplots(figsize=(8, 5))
    pts = data["ttft_floor"]["points"]
    for r, mk in (("1", "o"), ("2", "x")):
        ax.plot([p["c_in"] for p in pts], [p["ttft_s"][r] * 1e3 for p in pts], mk, ms=7, label=f"{r}회차")
    ax.plot([p["c_in"] for p in pts], [p["floor_s"] * 1e3 for p in pts], "-", color="k", lw=1, label="기준값 = 두 회차 중 큰 값 (log-log 보간)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("실제 입력 토큰 수 c_in")
    ax.set_ylabel("무부하 첫 토큰 시간 (ms)")
    ax.set_title("Nano 배치 1 무부하 첫 토큰 시간 [측정 1·2회차] — 79–367 토큰은 평탄, 857부터 거의 비례", fontsize=10)
    ax.grid(alpha=.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_ttft_floor.png", dpi=130)
    plt.close(fig)

    # Fig 4: batch slope vs context, measured per round vs formula b0 + c0*c
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, m, title in zip(axes, ("nano", "a31"), ("Nano", "a31")):
        pc = [p for p in data["fits"]["per_context"] if p["model"] == m]
        for r, mk in ((1, "o"), (2, "x")):
            q = sorted((p["ctx_mean"], p["slope_ms_per_req"]) for p in pc if p["round"] == r)
            ax.plot([x for x, _ in q], [y for _, y in q], mk, ms=6, label=f"[사후 적합] 기울기 {r}회차")
        q = sorted((p["ctx_mean"], p["pred_slope_ms_per_req"]) for p in pc if p["round"] == 1)
        ax.plot([x for x, _ in q], [y for _, y in q], "k-", lw=1.2, label="해석식 b0 + c0·c")
        cf = data["coeffs"][m]
        if cf["b0_ms_per_req"] > 0:
            ax.axhline(cf["b0_ms_per_req"], color="gray", ls=":", label=f"해석식 b0 = {cf['b0_ms_per_req']:.3f} ms/요청")
        else:
            ax.plot([], [], " ", label="해석식 b0 = 0 (state 없음)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("창 안 평균 문맥 (토큰)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("고정 문맥에서 step 시간의 배치 기울기 (ms/요청)")
    fig.suptitle("배치 기울기 대 문맥: 짧은 문맥 쪽 바닥값이 배치 비례·문맥 무관 항에 해당 [사후 적합, AGREE 셀만]", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig4_batch_slope_vs_ctx.png", dpi=130)
    plt.close(fig)

    # Fig 5: doubling gain
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, m in zip(axes, ("nano", "a31")):
        g = [x for x in data["doubling_gain"] if x["model"] == m]
        cs = sorted({x["c"] for x in g})
        for i, c in enumerate(cs):
            col = cmap(i / max(1, len(cs) - 1))
            for r, mk, ls in ((1, "o", "-"), (2, "x", "--")):
                q = sorted((x["bs"], x["gain"]) for x in g if x["c"] == c and x["round"] == r)
                ax.plot([b for b, _ in q], [y for _, y in q], marker=mk, ls=ls, color=col, ms=4, lw=1, label=f"c={c}" if r == 1 else None)
        ax.axhline(2, color="k", lw=.6)
        ax.axhline(1, color="k", lw=.6)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("배치 b (b/2 → b)")
        ax.set_title(m, fontsize=10)
        ax.grid(alpha=.3)
    axes[0].set_ylabel("초당 토큰(b) / 초당 토큰(b/2)")
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("배치 2배 이득 [측정 1·2회차] — a31 b=256 점은 회차 불일치 셀이 끼어 있음", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig5_doubling_gain.png", dpi=130)
    plt.close(fig)


def main():
    data = build()
    (HERE / "report_data.json").write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")
    figures(data, HERE / "figures")
    import capfb_html
    capfb_html.write(json.loads((HERE / "report_data.json").read_text()), HERE / "RESULT_cap_fixed_batch_2026-11-17.html")
    print(json.dumps({"round_n": data["round_n"], "screen": len(data["gap_screen"]), "wm_all": data["window_mean_abs_ln_all"]}))


if __name__ == "__main__":
    main()
