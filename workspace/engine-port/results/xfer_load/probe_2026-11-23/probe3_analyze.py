#!/usr/bin/env python3
"""Probe 3 analysis (Nano, 2026-11-23; adapted from probe2_analyze.py: P3 section dropped)  -- original header: Probe 2 analysis (REFERENCE ONLY, NOT A MEASUREMENT).  usage: probe2_analyze.py OUT.json RAWBOOTDIR [model path]
Four registered-scope items of the 2026-11-22 probe 2 (a31 / NVLink), all through xl_analyze (the harness analyzer):
 1  P3 steady background: relative sd of window means (3 steps / join-window length), time drift, residual after a linear drift fit (step = a + c N), and the
    detection condition (mde_loss_fraction <= 0.10 at n = 10 events) from the harness placebo spread.
 2  decode-log step time by running batch; sham windows per event (transfer, join) against the registered 2 each.
 3  transfer time, decode time lost (ms) and as a fraction of the transfer, per (b, L) (xl_analyze.r_boot / r_cell_summary).
 4  sending side 4k x 16 / 32k x 8: X-bar / P1, source, batch composition, confirmation delay P distribution (missed same-pass polls), distance to the lines."""
import gzip, json, math, os, re, statistics as st, sys
from pathlib import Path
HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent / "xfer_time"))
import xl_analyze as A   # noqa: E402
import xl_spec as L      # noqa: E402

out_json, raw = sys.argv[1], Path(sys.argv[2])
model, path = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("nano", "nvlink")
res = {"raw": raw.name, "model": model, "path": path}
ev = A.read_events(raw)
ptxt = (raw / "prefill.log").read_text(errors="replace"); dtxt = (raw / "decode.log").read_text(errors="replace")
rts = A.parse_req_time_stats(ptxt); bg = A.read_bg(raw)
rd = lambda x, n=4: None if x is None else round(x, n)   # noqa: E731

# ---- decode-log step time by batch (decode log "Decode batch" lines: step = running / gen throughput)
steps = {}
for m in re.finditer(r"Decode batch, #running-req: (\d+),.*?gen throughput \(token/s\): ([\d.]+)", dtxt):
    n, thr = int(m.group(1)), float(m.group(2))
    if n > 0 and thr > 0:
        steps.setdefault(n, []).append(n / thr * 1e3)
res["decode_step_ms_by_running_req"] = {n: {"n": len(v), "median": rd(st.median(v), 2), "p10": rd(sorted(v)[len(v) // 10], 2), "p90": rd(sorted(v)[(9 * len(v)) // 10], 2)} for n, v in sorted(steps.items()) if len(v) >= 20}

# ---- 2/3: R events through r_boot
rb = A.r_boot(ev, bg, rts)
cells = {}
for r in rb:
    cells.setdefault((r["b"], r["L"]), []).append(r)
R = {}
for (b, Ln), recs in sorted(cells.items()):
    s = A.r_cell_summary({raw.name: recs}, {})
    tms = [r["transfer_ms_window"] for r in recs if r.get("transfer_ms_window")]
    plc = [x for r in recs for x in r.get("placebo_loss_ms", [])]
    sd = st.pstdev(plc) if len(plc) >= 5 else None
    n10 = A.mde(sd, 10) if sd is not None else None
    R[f"b{b}|L{Ln}"] = {
        "n_events": len(recs), "transfer_ms": [rd(x, 2) for x in tms], "transfer_ms_median": rd(st.median(tms), 2) if tms else None,
        "loss_ms": s["transfer_loss_ms"], "loss_fraction": s["transfer_loss_fraction"], "placebo_loss_ms_sd": rd(s["placebo_loss_ms_sd"]), "mde_loss_fraction_this_n": rd(s["mde_loss_fraction"]),
        "mde_loss_fraction_at_n10": rd(n10 / st.median(tms)) if (n10 is not None and tms) else None,
        "sham_transfer_per_event": [len(r.get("placebo_transfer", [])) for r in recs], "sham_join_per_event": [len(r.get("placebo_join", [])) for r in recs],
        "w_join_s": [rd(r.get("w_join"), 2) for r in recs], "join_extra_ms": [rd(r.get("join_extra_ms"), 2) for r in recs],
        "base_step_ms": [rd(r.get("base_step_ms"), 2) for r in recs], "base_drift_pct_per_1000_tokens": [rd(r.get("base_drift_pct_per_1000_tokens"), 2) for r in recs],
        "arrival_max_gap_ms": [rd(r.get("arrival_max_gap_ms"), 0) for r in recs], "window_sources": s["window_sources"]}
res["R_cells"] = R

# ---- 4: S cells
boots = {raw.name: A.load_boot(raw, {"model": model, "path": path, "boot_id": raw.name})}
S = A.s_summaries(boots)
cells_s = A.s_section(boots)
Sout = {}
for k, v in S.items():
    b = v["boots"][raw.name]
    key = tuple(k.split("|")[2:])
    mm_ = re.search(r"\|L(\d+)\|n(\d+)$", k); L_, n_ = int(mm_.group(1)), int(mm_.group(2))
    reps = cells_s[(model, path, L_, n_)][raw.name]
    P = [q["cf"]["p_s"] for r in reps for q in r["reqs"] if q.get("cf")]
    # per-request forward duration of its batch: a poll is "missed in its own pass" when it is confirmed later than 20 ms after decode saw Success
    miss = sum(1 for p in P if p > 0.020)
    bs_ = b["batch_sizes_by_rep"]
    Sout[k] = {"ratio": rd(v["ratio_mean_over_boots"]), "ratio_lo_hi": [rd(v["ratio_lo_mean_over_boots"]), rd(v["ratio_hi_mean_over_boots"])], "x_bar_ms": rd(v["x_mean_over_boots_s"] * 1e3, 2) if v["x_mean_over_boots_s"] is not None else None,
               "p1_ms": rd(b["p1_s"] * 1e3, 1) if b["p1_s"] else None, "sources": b["x_rep_sources"], "n_requests": b["n_requests"], "n_joined": b["n_joined"], "rep_ratio_ci": v["rep_ratio_ci"],
               "confirm_delay_P_s": {k2: rd(b["confirm_delay_s"][k2]) for k2 in ("min", "median", "mean", "p90", "max")} if b["confirm_delay_s"] else None,
               "n_P": len(P), "P_missed_same_pass_(>20ms)": miss, "P_missed_frac": rd(miss / len(P)) if P else None, "P_negative_beyond_tol": b["confirm_delay_negative"],
               "batch_sizes_by_rep": bs_, "engine_metric_as_is_ratio": rd(v["engine_metric_as_is_ratio_mean_over_boots"]), "engine_metric_over_p1": rd(v["engine_metric_over_p1_mean_over_boots"]),
               "rounding_blocks_label": v["rounding_blocks_label"]}
    xs = [x for x in (A.rep_x(r) for r in reps) if x]
    Sout[k]["x_bar_ms_by_rep"] = [rd(x["x_mean_s"] * 1e3, 2) for x in xs]
    if b["p1_s"]:
        Sout[k]["ratio_by_rep"] = [rd(x["x_mean_s"] / b["p1_s"]) for x in xs]
res["S"] = Sout
Path(out_json).write_text(json.dumps(res, indent=1, default=str))
print("ok")
