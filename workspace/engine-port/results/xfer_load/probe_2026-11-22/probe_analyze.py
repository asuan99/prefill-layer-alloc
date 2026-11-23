#!/usr/bin/env python3
"""Analysis of the 2026-11-22 probe raw data (REFERENCE ONLY, NOT A MEASUREMENT).  usage: probe_analyze.py RAWBOOTDIR OUT.json
Uses xl_analyze (the harness analyzer) for log parsing / windows / r_boot, plus noise statistics of the steady background (P3)."""
import gzip, json, math, os, re, statistics as st, sys
from pathlib import Path
HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "xfer_time"))
import xl_analyze as A   # noqa: E402
import xl_spec as L      # noqa: E402

raw = Path(sys.argv[1])
res = {}
ev = A.read_events(raw)
ptxt = (raw / "prefill.log").read_text(errors="replace")
dtxt = (raw / "decode.log").read_text(errors="replace")
rts = A.parse_req_time_stats(ptxt)
n_lines = len(re.findall(r"Req Time Stats\(", ptxt))
res["P1"] = {"prefill_lines": n_lines, "parsed_by_harness_regex": len(rts), "decode_lines": len(re.findall(r"Req Time Stats\(", dtxt))}

# ---- clock agreement: start - t_send for every request with a client t_send and a log line
skews, rows = [], []
def add(room, t_send_ns, what):
    r = rts.get(room)
    if r is not None and t_send_ns:
        sk = r["start_s"] - t_send_ns / 1e9
        skews.append(sk); rows.append((what, sk))
for e in ev:
    if e.get("kind") == "R_event":
        add(e["room"], e["t_send_ns"], "R")
    elif e.get("kind") == "S_rep":
        for q in e["requests"]:
            if q.get("t_send_ns"): add(q["room"], q["t_send_ns"], "S")
    elif e.get("kind") == "WARM":
        pass
res["P1"]["skew_n"] = len(skews)
if skews:
    res["P1"]["skew_s"] = {"min": min(skews), "median": st.median(skews), "max": max(skews), "in_0_0.5": sum(1 for s in skews if 0 <= s <= 0.5)}
# metric vs log reconstruction
mm = []
for e in ev:
    if e.get("kind") == "R_event" and e.get("kv_xfer_count") == 1 and e["room"] in rts and rts[e["room"]]["latency_s"]:
        mm.append((e["L"], e["kv_xfer_ms"], rts[e["room"]]["latency_s"] * 1e3))
res["P1"]["metric_vs_log_ms"] = mm
# a few example lines
ex = [l for l in ptxt.splitlines() if "Req Time Stats" in l]
res["P1"]["example_prefill_lines"] = [ex[i] for i in (len(ex) // 3, len(ex) // 2, len(ex) - 2) if i < len(ex)]
exd = [l for l in dtxt.splitlines() if "Req Time Stats" in l]
res["P1"]["example_decode_line"] = exd[len(exd) // 2] if exd else None

# ---- P3 noise
def load_bg(f):
    with gzip.open(f, "rt") as fh:
        return [json.loads(x) for x in fh]
settled = {e["b"]: e for e in ev if e.get("kind") == "P3_SETTLED"}
endw = {e["b"]: e for e in ev if e.get("kind") == "P3_END_WAIT"}
p3 = {}
for b in sorted(settled):
    f = next((raw / "bg_p3").glob(f"bg_b{b}_e*.jsonl.gz"), None)
    if f is None: continue
    recs = load_bg(f)
    t0, t1 = settled[b]["t_ns"] / 1e9, endw[b]["t_ns"] / 1e9
    # only the steady period [t0, t1]
    cvs = []
    for r in recs:
        c = [(t, n) for t, n in r["chunks"] if t0 * 1e9 <= t <= t1 * 1e9]
        cvs.append(A.curve(c))
    cvs = [c for c in cvs if len(c[0]) > 10]
    t0 = max(c[0][0] for c in cvs); t1 = min(c[0][-1] for c in cvs)   # common coverage
    out = {"b": b, "n_streams": len(cvs), "period_s": t1 - t0}
    # chunk-level stats
    dts_all, coal, nchunks, ntok_total, dur_total = [], 0, 0, 0, 0.0
    per_stream_step, per_stream_chunk_med = [], []
    for r in recs:
        c = [(t / 1e9, n) for t, n in r["chunks"] if t0 * 1e9 <= t <= t1 * 1e9]
        d1 = []
        for (ta, na), (tb, nb) in zip(c, c[1:]):
            nchunks += 1
            if nb - na > 1: coal += 1
            if nb - na == 1: d1.append(tb - ta)
            dts_all.append((tb - ta) / max(1, nb - na))
        if len(c) > 10:
            per_stream_step.append((c[-1][0] - c[0][0]) / (c[-1][1] - c[0][1]))
        if d1: per_stream_chunk_med.append(st.median(d1))
    dts_all.sort()
    q = lambda p: dts_all[min(len(dts_all) - 1, int(p * len(dts_all)))] * 1e3
    out.update({"chunks": nchunks, "coalesced_frac(dn>1)": coal / nchunks if nchunks else None,
                "per_token_spacing_ms": {"p1": q(0.01), "p10": q(0.1), "median": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": dts_all[-1] * 1e3},
                "stream_mean_step_ms": {"min": min(per_stream_step) * 1e3, "max": max(per_stream_step) * 1e3, "mean": st.mean(per_stream_step) * 1e3,
                                         "sd_across_streams_rel": st.pstdev(per_stream_step) / st.mean(per_stream_step)}})
    base = A.epoch_quiet_base(cvs, [(t0, t1)])
    out["pooled_step_ms"] = base * 1e3
    # time drift: pooled step in successive 5 s blocks
    blocks = []
    tt = t0
    while tt + 5 <= t1:
        blocks.append(A.window_step(cvs, tt, tt + 5) * 1e3); tt += 5
    out["step_ms_by_5s_block"] = [round(x, 3) for x in blocks]
    # window sd: relative deviation of pooled window mean vs the period base, windows of several lengths (non-overlapping, tiled)
    wins = {}
    for wname, w in (("1step", 1 * base), ("3step", 3 * base), ("10step", 10 * base), ("0.25s", 0.25), ("0.5s", 0.5), ("1s", 1.0), ("2s", 2.0), ("3s", 3.0)):
        vals = []
        tt = t0
        while tt + w <= t1:
            s = A.window_step(cvs, tt, tt + w)
            if s: vals.append(s / base - 1)
            tt += w
        if len(vals) >= 5:
            sd = st.pstdev(vals)
            n16, n12 = 16, 12
            wins[wname] = {"w_ms": w * 1e3, "n_windows": len(vals), "sd_rel": sd, "p5": sorted(vals)[int(0.05 * len(vals))], "p95": sorted(vals)[int(0.95 * len(vals))],
                           "max": max(vals), "mde_n16": A.t95(15) * sd / math.sqrt(16), "mde_n12": A.t95(11) * sd / math.sqrt(12)}
    out["windows"] = wins
    # single-stream windows (what one stream sees) for comparison: per-stream 3 step sd
    ss = []
    for c in cvs[:4]:
        vals, tt = [], t0
        w = 3 * base
        while tt + w <= t1:
            s = A.window_step([c], tt, tt + w)
            if s: vals.append(s / base - 1)
            tt += w
        ss.append(st.pstdev(vals))
    out["single_stream_3step_sd_rel"] = ss
    p3[b] = out
res["P3"] = p3

# ---- P4: harness r_boot on the real events
bg = A.read_bg(raw)
rb = A.r_boot(ev, bg, rts)
res["P4_events"] = rb
# contrasts: prefill phase window [t_send, t_q] and join, all relative to epoch base, per event
detail = []
starts = {(e["b"], e["epoch"]): e for e in ev if e.get("kind") == "BG_EPOCH_START"}
by_ep = {}
for e in ev:
    if e.get("kind") == "R_event": by_ep.setdefault((e["b"], e.get("epoch", 0)), []).append(e)
for (b, ep), evs in sorted(by_ep.items()):
    recs = bg.get((b, ep), [])
    curves = [A.curve(r["chunks"]) for r in recs]; curves = [c for c in curves if c[0]]
    for e in sorted(evs, key=lambda x: x["seq"]):
        w = A.r_event_windows(e, rts.get(e["room"]))
        row = {"b": b, "L": e["L"], "k": e["k"], "epoch": ep, "src": w["source"], "error": e.get("error"), "xfer_ms_metric": e["kv_xfer_ms"] if e.get("kv_xfer_count") == 1 else None}
        if w["t_q"] is not None and curves:
            row["t_q_minus_send_s"] = w["t_q"] - w["t_send"]; row["t_c_minus_send_s"] = w["t_c"] - w["t_send"]
            row["xfer_window_ms"] = (w["t_c"] - w["t_q"]) * 1e3
            row["dec_first_minus_send_s"] = (w["t_dec_first"] - w["t_send"]) if w["t_dec_first"] else None
            ts = w["t_send"]
            # baseline: 2.5..0.3 s before send of this event
            bstep = A.window_step(curves, ts - 2.5, ts - 0.3)
            row["base_step_ms_local"] = bstep * 1e3 if bstep else None
            def rel(a, b_):
                if b_ <= a: return None
                s = A.window_step(curves, a, b_)
                return (s / bstep - 1) if (s and bstep) else None
            row["rel_prefill_phase"] = rel(ts, w["t_q"])
            row["rel_transfer_win_raw"] = rel(w["t_q"], w["t_c"])
            lo, hi = A.pad_window(w["t_q"], w["t_c"], bstep) if bstep else (None, None)
            row["rel_transfer_win_padded3"] = rel(lo, hi) if lo else None
            row["rel_transfer_pm0.25s"] = rel(w["t_q"] - 0.25, w["t_c"] + 0.25)
            row["rel_after_transfer_to_first_tok"] = rel(w["t_c"], w["t_dec_first"]) if w["t_dec_first"] else None
            row["rel_join_window"] = rel(w["t_dec_first"], w["t_dec_end"]) if w["t_dec_first"] and w["t_dec_end"] else None
            row["rel_after_join_0.5s"] = rel(w["t_dec_end"] + 0.05, w["t_dec_end"] + 0.55) if w["t_dec_end"] else None
            # longest gap between consecutive chunks of any bg stream, within [t_q-0.05, t_c+0.05]; and the typical max gap in baseline window of same length
            def maxgap(a, b_):
                g = 0.0
                for r in recs:
                    c = [t / 1e9 for t, n in r["chunks"] if a <= t / 1e9 <= b_]
                    for x, y in zip(c, c[1:]): g = max(g, y - x)
                return g * 1e3
            row["max_chunk_gap_ms_in_xfer"] = maxgap(w["t_q"] - 0.05, w["t_c"] + 0.05)
            row["max_chunk_gap_ms_in_baseline"] = maxgap(ts - 2.5, ts - 0.3)
            row["max_chunk_gap_ms_in_prefill_phase"] = maxgap(ts, w["t_q"])
            row["max_chunk_gap_ms_in_join"] = maxgap(w["t_dec_first"], w["t_dec_end"]) if w["t_dec_first"] and w["t_dec_end"] else None
        detail.append(row)
res["P4_detail"] = detail

# ---- decode step time from the decode log (Decode batch lines)
steps = {}
for m in re.finditer(r"Decode batch, #running-req: (\d+),.*?gen throughput \(token/s\): ([\d.]+)", dtxt):
    n, thr = int(m.group(1)), float(m.group(2))
    if n > 0 and thr > 0:
        steps.setdefault(n, []).append(n / thr * 1e3)
res["P5_decode_step_ms_from_log"] = {n: {"n": len(v), "median": st.median(v), "min": min(v), "max": max(v)} for n, v in sorted(steps.items()) if len(v) >= 3}

# ---- misc
marks = [json.loads(x) for x in (raw / "probe_marks.jsonl").read_text().splitlines()]
res["marks"] = [{k: v for k, v in m.items() if k != "t_ns"} for m in marks]
res["p2_events"] = [e for e in ev if e.get("kind") in ("P3_ABORT", "P2_ABORT_INFLIGHT", "BG_EPOCH_END", "VOID")]
Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=str))
print("ok", len(rb), "events analyzed")
