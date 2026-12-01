#!/usr/bin/env python3
"""Post-analysis tables of the xfer_grid Job pdmux-xfer-grid-e6ccbb4-20261201104622 (CPU only, read-only on the sealed harness and on the raw directory).
Input: ANALYSIS_LOCAL.json (the sealed xg_analyze.py run on the fetched raw) + raw/boots/* + vessl/.../meta/clk.csv.  Output: REPORT_DATA.json.
REGISTERED values come from the sealed analyzer unchanged; everything under key 'posthoc' is exploration after seeing the data (not a registered rule)."""
import collections
import glob
import json
import math
import os
import random
import statistics as st
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
XG = os.path.dirname(HERE)
sys.path.insert(0, XG)
import xg_analyze as A  # noqa: E402
import xg_spec as G  # noqa: E402

RUN = "pdmux-xfer-grid-e6ccbb4-20261201104622"
RAW = os.path.join(XG, "..", "xfer_grid_runs", RUN, "raw")
META = os.path.join(XG, "vessl", RUN, "meta")
an = json.load(open(os.path.join(HERE, "ANALYSIS_LOCAL.json")))
plan = json.load(open(os.path.join(RAW, "plan.json")))["plan"]
out = {"run": RUN}


def events_of(bid):
    return [json.loads(x) for x in open(os.path.join(RAW, "boots", f"{bid}.attempt0", "events.jsonl"))]


# ---------------------------------------------------------------- A. completeness --------------------------------------------------------------------
comp = {}
for b in plan["boots"] + plan["gate"]:
    bid = b["boot_id"]
    d = os.path.join(RAW, "boots", f"{bid}.attempt0")
    r = json.load(open(d + "/result.json"))
    bj = json.load(open(d + "/boot.json"))
    ev = events_of(bid)
    clk = json.load(open(d + "/clk_snapshots.json"))
    kinds = collections.Counter(e["kind"] for e in ev)
    mm = [q for e in ev if e["kind"] == "MM_BURST" for q in e["requests"]]
    hl = r.get("health_log", [])
    comp[bid] = {"status": r["status"], "attempt": 0, "void_steps": len(r["void_steps"]), "kinds": dict(kinds), "n_health": len(hl),
                 "n_health_bad": sum(1 for h in hl if h.get("n_session_hits") or not h.get("prefill_http_ok", True) or h.get("dead_procs")),
                 "prefill_http_ok_all": all(h.get("prefill_http_ok", True) for h in hl), "mm_requests": len(mm), "mm_errors": sum(1 for q in mm if q.get("error")),
                 "mm_pf_errors": sum(1 for q in mm if q.get("pf_error")), "r_events": kinds.get("R_event", 0), "r_errors": sum(1 for e in ev if e["kind"] == "R_event" and e.get("error")),
                 "clock_offset_s": [e["offset_s"] for e in ev if e["kind"] == "CLOCK_CHECK"], "graph_list": bj["captured_cuda_graph_bs"], "graph_ok": G.graph_list_ok(bj["captured_cuda_graph_bs"]),
                 "ready": bj["ready_reason"], "kind": b.get("kind", "gate"), "model": b["model"], "mode": b["mode"],
                 "utc_start": clk[0]["utc"], "utc_end": clk[-1]["utc"], "dead_procs_ever": sorted({p for h in hl for p in h.get("dead_procs", [])})}
    s0 = pd.Timestamp(clk[0]["utc"]); s1 = pd.Timestamp(clk[-1]["utc"])
    comp[bid]["minutes"] = (s1 - s0).total_seconds() / 60
out["completeness"] = comp
rd = json.load(open(os.path.join(RAW, "RUN_DONE.json")))
out["run_done"] = {"reboots_used": rd["reboots_used"], "aborted": rd["aborted"], "gate_invalid_paths": rd["gate_invalid_paths"], "order": [b["boot_id"] for b in rd["boots"]],
                   "attempts": {b["boot_id"]: [a["status"] for a in b["attempts"]] for b in rd["boots"]}}
out["gate"] = json.load(open(os.path.join(RAW, "gate.json")))["paths"]
tm = G.time_model(G.make_plan())
out["time_model"] = {"runner_total_min": tm["runner_total_min"], "hard_cap_min": tm["hard_cap_min"], "per_boot_min": {k: v["total_s"] for k, v in tm["per_boot_min"].items()}, "gate_min": tm["gate_min"]}
tt = {}
for ln in open(os.path.join(META, "timing.txt")):
    if "=" in ln:
        k, v = ln.strip().split("=", 1)
        tt[k] = v
out["timing"] = tt

# ---------------------------------------------------------------- B. grid values -----------------------------------------------------------------------------------
gr = an["GRID"]
out["grid"] = {}
for m, v in gr["models"].items():
    o = {"pred_diff_ms": v["pred_diff_ms"], "boots": v["boots"], "primary_label": v["primary_label"]}
    for src in ("server", "client"):
        gi = v[src]["intervals"]
        o[src] = {"label": v[src]["label"], "mult_by_boot": gi["mult_by_boot"], "mult_point": gi["mult_point"], "inc": gi["inc"], "share": {k: x for k, x in gi["share"].items() if k != "draws"},
                  "share_draws": gi["share"]["draws"], "position_range": gi["position_range"], "position_by_boot": gi["position_by_boot"], "n_boots": gi["n_boots"]}
    out["grid"][m] = o
out["grid_cells"] = gr["exclusion_by_cell"]
out["grid_exclusion_counts"] = gr["exclusion_counts"]
out["grid_stalls"] = gr["stalls"]

# ---------------------------------------------------------------- C. event values (server) for sd / position / step levels ------------------------------------------------
rows = []
for bid, rs in gr["events"].items():
    mod = next(b["model"] for b in plan["boots"] if b["boot_id"] == bid)
    for r in rs:
        r = dict(r)
        r.update(boot=bid, model=mod)
        rows.append(r)
ev_df = pd.DataFrame(rows)
out["posthoc"] = {}
ph = out["posthoc"]
valid = ev_df[ev_df.reason.isna()]
sd = {}
for mod in ("a31", "nano"):
    for L_ in (4096, 32768):
        sub = valid[(valid.model == mod) & (valid.L == L_)]
        g = sub.groupby(["boot", "b"]).extra_ms
        var = (g.var(ddof=1) * (g.count() - 1)).sum() / (g.count() - 1).sum()
        cell_means = sub.groupby(["boot", "b"]).extra_ms.mean().unstack(0)
        bsd = ((cell_means.iloc[:, 0] - cell_means.iloc[:, 1]).abs() / math.sqrt(2))
        sd[f"{mod}|L{L_}"] = {"event_sd_within_cell_ms": math.sqrt(var), "n_cells": int(g.ngroups), "boot_to_boot_sd_rms_ms": math.sqrt((bsd ** 2).mean()),
                              "boot_to_boot_sd_by_b": {int(k): float(x) for k, x in bsd.items()}}
ph["sd"] = sd
pos = {}
for mod in ("a31", "nano"):
    for L_ in (4096, 32768):
        sub = valid[(valid.model == mod) & (valid.L == L_)]
        mp = sub.groupby(["boot", "b", "epoch_pos"]).extra_ms.mean().unstack()
        diff = (mp[1] - mp[0])
        pos[f"{mod}|L{L_}"] = {"mean_pos1_minus_pos0_ms": float(diff.mean()), "sd_of_cell_diffs_ms": float(diff.std(ddof=1)), "n_cells": int(len(diff)),
                               "se_ms": float(diff.std(ddof=1) / math.sqrt(len(diff))), "by_b": {int(b): float(diff.xs(b, level="b").mean()) for b in G.B_GRID}}
ph["epoch_position_effect"] = pos
# step levels (descriptive, not citable as absolute level)
lv = valid.groupby(["model", "boot", "b", "L"]).agg(extra=("extra_ms", "mean"), base=("base_ms", "mean"), join=("join_ms", "mean")).reset_index()
ph["step_levels"] = lv.to_dict("records")

# ---------------------------------------------------------------- D. mismatch extras ------------------------------------------------------------------------------------
mm = an["MM"]
out["mm"] = {"pair_sums": mm["pair_sums"], "ratio_diff_ci": mm["ratio_diff_ci"], "labels": mm["labels"], "modes": {}}
for mode, o in mm["modes"].items():
    pairs = o["boot_pairs_rep1"]
    cc = o["close_call"]
    pcts = [r["pct"] for r in cc["rows"] if "pct" in r]
    out["mm"]["modes"][mode] = {"boots": o["boots"], "pairs_rep1": [(p["pair"], p["n_diff"], p["n"]) for p in pairs], "pairs_rep2": [(p["pair"], p["n_diff"], p["n"]) for p in o["boot_pairs_rep2_descriptive"]],
                                "within_rep1_rep2": {k: (v["n_diff"], v["n"]) for k, v in o["within_boot_rep1_vs_rep2"].items()},
                                "concurrent_vs_serial": {k: (v["n_diff"], v["n"]) for k, v in o["concurrent_vs_serial"].items()},
                                "lp_vs_plain": {k: (v["n_diff"], v["n"]) for k, v in o["logprob_rep3_vs_rep1_same_boot_descriptive"].items()},
                                "first_diff_positions": sorted(o["first_diff_positions_rep1"]), "token_pairs": o["first_diff_token_pairs_rep1"], "pos0": o["position0_mismatches_rep1"],
                                "close_call": {k: v for k, v in cc.items() if k != "rows"}, "dummy_dropped": o["dummy_values_dropped_rep3"],
                                "batch_sizes_rep1": o["prefill_batch_sizes_rep1"], "batch_log_hist": o["prefill_batch_log_lines_descriptive"],
                                "pct_rows": [(r["pair"], r["key"], r["pos"], r.get("gap"), r.get("pct"), r["class"]) for r in cc["rows"]],
                                "pct_summary": {"n": len(pcts), "median": float(np.median(pcts)) if pcts else None, "min": min(pcts) if pcts else None, "max": max(pcts) if pcts else None,
                                                "le_5": sum(1 for x in pcts if x <= 0.05), "le_50": sum(1 for x in pcts if x <= 0.5), "gt_50": sum(1 for x in pcts if x > 0.5)}}
# post-hoc: batch composition vs mismatch; serial runs across boots
reqs = {}
for b in plan["boots"]:
    if b["kind"] in ("U", "D"):
        reqs[b["boot_id"]] = (b, A.mm_requests(events_of(b["boot_id"])))
bm = {}
for bid, (b, rq) in reqs.items():
    bm[bid] = A.batch_membership(rq, __import__("pathlib").Path(RAW) / "boots" / f"{bid}.attempt0", b["mode"])
comp_tab = {}
serial_pairs = {}
for kind in ("U", "D"):
    ids = sorted(k for k, (b, _) in reqs.items() if b["kind"] == kind)
    t = collections.Counter()
    sp = []
    for x, y in A.pair_set(ids):
        for rep in (1, 2):
            ox, oy = A.rep_outputs(reqs[x][1], rep), A.rep_outputs(reqs[y][1], rep)
            for k in sorted(set(ox) & set(oy)):
                same_comp = bm[x].get((rep,) + k) == bm[y].get((rep,) + k)
                diff = A.first_diff(ox[k]["out_ids"], oy[k]["out_ids"]) is not None
                t[(rep, same_comp, diff)] += 1
        cmp_ = A.compare_outputs(A.rep_outputs(reqs[x][1], "serial"), A.rep_outputs(reqs[y][1], "serial"))
        sp.append((x, y, cmp_["n_diff"], cmp_["n"]))
    comp_tab[kind] = {f"rep{r}|same_composition={s}|mismatch={d}": n for (r, s, d), n in sorted(t.items())}
    serial_pairs[kind] = sp
ph["mismatch_vs_batch_composition"] = comp_tab
ph["serial_across_boots"] = serial_pairs
# serial-vs-concurrent within boot where prefill batch size of that request was 1
# ---------------------------------------------------------------- E. substrate -------------------------------------------------------------------------------------------
clk = pd.read_csv(os.path.join(META, "clk.csv"), skipinitialspace=True)
clk.columns = ["ts", "sm", "pw", "temp", "mask", "idx"]
clk["t"] = (pd.to_datetime(clk.ts, format="%Y/%m/%d %H:%M:%S.%f", utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
clk["sm"] = clk.sm.str.replace(" MHz", "").astype(float)
clk["pw"] = clk.pw.str.replace(" W", "").astype(float)
clk["m"] = clk["mask"].apply(lambda x: int(x, 16))
clk["cap"] = (clk.m & 4) > 0
clk["other"] = (clk.m & ~np.int64(5)) > 0
T = clk.t.values
BITS = {1: "GpuIdle", 4: "SwPowerCap", 8: "HwSlowdown", 32: "SwThermalSlowdown", 64: "HwThermalSlowdown", 128: "HwPowerBrake"}
out["substrate"] = {"whole_job": {int(i): {"n": int(len(g)), "cap_frac": float(g.cap.mean()), "idle_frac": float(((g.m & 1) > 0).mean()), "other_bits_frac": float(g.other.mean()),
                                             "sm_mean": float(g.sm.mean()), "sm_min": float(g.sm.min()), "temp_max": float(g.temp.max()), "power_mean": float(g.pw.mean()), "mask_values": {hex(k): int(v) for k, v in g.m.value_counts().items()}}
                                      for i, g in clk.groupby("idx")}}
phase_rows = []
event_rows = []
for b in plan["boots"]:
    if b["block"] is None:
        continue
    ev = events_of(b["boot_id"])
    marks = {}
    for e in ev:
        if e["kind"] == "MARK" and e["name"].startswith("R_phase"):
            marks[(e["b"], e["name"])] = e["wall_ref"]["wall_s"]
    for bb in G.B_GRID:
        t0, t1 = marks[(bb, "R_phase_start")], marks[(bb, "R_phase_end")]
        for gi_ in (0, 1):
            g = clk[(clk.idx == gi_) & (clk.t >= t0) & (clk.t <= t1)]
            phase_rows.append({"boot": b["boot_id"], "model": b["model"], "b": bb, "gpu": gi_, "n": int(len(g)), "cap_frac": float(g.cap.mean()), "other_frac": float(g.other.mean()),
                               "sm_mean": float(g.sm.mean()), "sm_p05": float(g.sm.quantile(0.05)), "temp_mean": float(g.temp.mean()), "temp_max": float(g.temp.max()), "power_mean": float(g.pw.mean()),
                               "window_s": t1 - t0})
    for e in ev:
        if e["kind"] != "R_event":
            continue
        off = e["wall_ref"]["wall_s"] - e["wall_ref"]["perf_ns"] / 1e9
        t0, t1 = e["t_send_ns"] / 1e9 + off - 2.0, e["t_dec_end_ns"] / 1e9 + off + 1.9          # the registered baseline-before .. baseline-after span of the event
        tj0, tj1 = e["t_dec_first_ns"] / 1e9 + off, e["t_dec_end_ns"] / 1e9 + off
        row = {"boot": b["boot_id"], "model": b["model"], "b": e["b"], "L": e["L"], "k": e["k"], "epoch_pos": e["epoch_pos"]}
        for gi_ in (0, 1):
            g = clk[(clk.idx == gi_) & (clk.t >= t0) & (clk.t <= t1)]
            gj = clk[(clk.idx == gi_) & (clk.t >= tj0) & (clk.t <= tj1)]
            row.update({f"cap{gi_}": float(g.cap.mean()) if len(g) else float("nan"), f"sm{gi_}": float(g.sm.mean()) if len(g) else float("nan"), f"capj{gi_}": float(gj.cap.mean()) if len(gj) else float("nan"),
                        f"smj{gi_}": float(gj.sm.mean()) if len(gj) else float("nan")})
        event_rows.append(row)
pdf = pd.DataFrame(phase_rows)
edf = pd.DataFrame(event_rows)
out["substrate"]["phases"] = phase_rows
out["substrate"]["by_b"] = {}
for mod in ("a31", "nano"):
    for gi_ in (0, 1):
        g = pdf[(pdf.model == mod) & (pdf.gpu == gi_)].groupby("b").agg(cap=("cap_frac", "mean"), sm=("sm_mean", "mean"), temp=("temp_mean", "mean"), power=("power_mean", "mean"))
        out["substrate"]["by_b"][f"{mod}|gpu{gi_}"] = {int(k): {kk: float(vv) for kk, vv in row.items()} for k, row in g.iterrows()}
bl = edf.groupby(["model", "b", "L"]).agg(cap1=("capj1", "mean"), sm1=("smj1", "mean"), cap0=("capj0", "mean")).reset_index()
out["substrate"]["by_b_length_join_window"] = bl.to_dict("records")
# post-hoc sensitivity: drop events whose join window had any SwPowerCap sample on the decode GPU (GPU 1)
sens = {}
for mod in ("a31", "nano"):
    for src in ("server",):
        cells = {}
        keep = edf[(edf.model == mod)]
        keep = keep.assign(capped=keep.capj1 > 0)
        rowsx = ev_df[(ev_df.model == mod) & ev_df.reason.isna()].merge(keep[["boot", "b", "L", "k", "capped", "capj1"]], on=["boot", "b", "L", "k"])
        frac = rowsx.groupby(["b", "L"]).capped.mean().unstack()
        sens[f"{mod}|capped_event_fraction"] = {int(b): {int(L_): float(frac.loc[b, L_]) for L_ in frac.columns} for b in frac.index}
        pred = G.pred_diff_ms(mod)
        for tag, sel in (("all", rowsx), ("uncapped_only", rowsx[~rowsx.capped])):
            cb = {}
            for bid, g in sel.groupby("boot"):
                cb[bid] = {(int(b), int(L_)): list(v.extra_ms) for (b, L_), v in g.groupby(["b", "L"])}
            try:
                gi = A.grid_intervals(cb, pred, B=1000)
                lab = A.grid_label(gi)
                sens[f"{mod}|{tag}"] = {"n_boots": gi["n_boots"], "label": lab["label"], "reason": lab["reason"], "share": gi["share"]["point"] if gi["n_boots"] else None,
                                        "share_lo_hi": [gi["share"]["lo"], gi["share"]["hi"]] if gi["n_boots"] else None, "total": gi["inc"]["total"]["point"] if gi["n_boots"] else None,
                                        "n_events": int(len(sel)), "incomplete_boots": gi.get("incomplete_boots")}
            except Exception as ex:  # noqa: BLE001
                sens[f"{mod}|{tag}"] = {"error": repr(ex)}
ph["throttle_sensitivity"] = sens
# does the decode-step baseline move with the decode GPU clock? (per b, boots pooled)
ph["clock_vs_baseline"] = []
for mod in ("a31", "nano"):
    sub = lv[(lv.model == mod)].groupby("b").base.mean()
    sm = pdf[(pdf.model == mod) & (pdf.gpu == 1)].groupby("b").sm_mean.mean()
    ph["clock_vs_baseline"].append({"model": mod, "base_ms_by_b": {int(k): float(v) for k, v in sub.items()}, "gpu1_sm_by_b": {int(k): float(v) for k, v in sm.items()}})
# decode-GPU clock at the 32k vs 4k join windows
# prefill GPU (0) during the transfer / prefill part of each long request, by length; MM section and whole boot by GPU
pre_rows = []
for b in plan["boots"]:
    if b["block"] is None:
        continue
    for e in events_of(b["boot_id"]):
        if e["kind"] != "R_event":
            continue
        off = e["wall_ref"]["wall_s"] - e["wall_ref"]["perf_ns"] / 1e9
        t0, t1 = e["t_send_ns"] / 1e9 + off, e["t_dec_first_ns"] / 1e9 + off
        g = clk[(clk.idx == 0) & (clk.t >= t0) & (clk.t <= t1)]
        pre_rows.append({"model": b["model"], "boot": b["boot_id"], "b": e["b"], "L": e["L"], "cap0_prefill": float(g.cap.mean()) if len(g) else float("nan"), "sm0_prefill": float(g.sm.mean()) if len(g) else float("nan")})
pdf2 = pd.DataFrame(pre_rows).groupby(["model", "b", "L"]).agg(cap0=("cap0_prefill", "mean"), sm0=("sm0_prefill", "mean")).reset_index()
out["substrate"]["prefill_gpu_by_b_length"] = pdf2.to_dict("records")
mmrows, bootrows = [], []
for b in plan["boots"]:
    ev = events_of(b["boot_id"])
    mk = {e["name"]: e["wall_ref"]["wall_s"] for e in ev if e["kind"] == "MARK" and e["name"] in ("MM_rep_start", "MM_serial_end")}
    cl = json.load(open(os.path.join(RAW, "boots", f"{b['boot_id']}.attempt0", "clk_snapshots.json")))
    w0, w1 = pd.Timestamp(cl[0]["utc"]).timestamp(), pd.Timestamp(cl[-1]["utc"]).timestamp()
    for gi_ in (0, 1):
        g = clk[(clk.idx == gi_) & (clk.t >= w0) & (clk.t <= w1)]
        bootrows.append({"boot": b["boot_id"], "kind": b["kind"], "gpu": gi_, "cap": float(g.cap.mean()), "sm_mean": float(g.sm.mean()), "temp_max": float(g.temp.max())})
        if b["kind"] in ("U", "D"):
            # MM_rep_start is emitted once per rep: take the earliest as the section start
            starts = [e["wall_ref"]["wall_s"] for e in ev if e["kind"] == "MARK" and e["name"] == "MM_rep_start"]
            gm = clk[(clk.idx == gi_) & (clk.t >= min(starts)) & (clk.t <= mk["MM_serial_end"])]
            mmrows.append({"boot": b["boot_id"], "kind": b["kind"], "gpu": gi_, "cap": float(gm.cap.mean()), "sm_mean": float(gm.sm.mean()), "n": int(len(gm))})
out["substrate"]["by_boot"] = bootrows
out["substrate"]["mm_section"] = mmrows
json.dump(out, open(os.path.join(HERE, "REPORT_DATA.json"), "w"), indent=1, default=str)
print("ok", len(json.dumps(out, default=str)))
