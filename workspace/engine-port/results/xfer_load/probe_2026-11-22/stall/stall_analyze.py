#!/usr/bin/env python3
"""Arrival-stall analysis (REFERENCE ONLY).  usage: stall_analyze.py RUNDIR [ROLE(decode|unified)] -> RUNDIR/analysis.json + printed table.
Per arrival: (client) longest gap between consecutive chunks of any background stream in [t-0.05, t+0.6] (median and max over the 8 streams), the number of
chunks that arrive <5 ms after the previous one right after that gap (catch-up burst), token loss over [t-0.5, t+1.5] against the pre-arrival rate;
(server wrapper) delay t_enter - t_send, longest event-loop lag, wrapped-function durations inside [t, t+0.3 s]; (health poller) longest GET /health latency."""
import gzip, json, statistics as st, sys
from pathlib import Path
run = Path(sys.argv[1]); role = sys.argv[2] if len(sys.argv) > 2 else "decode"
arr = [json.loads(x) for x in open(run / "arrivals.jsonl")]
instr = [json.loads(x) for x in open(run / f"instr_{role}.jsonl")] if (run / f"instr_{role}.jsonl").exists() else []
S = 1e9


def load_bg(phase):
    d = run / f"bg_{phase}"
    res = {}
    if d.exists():
        for f in d.glob("bg_b8_e*.jsonl.gz"):
            ep = int(f.name.split("_e")[1].split(".")[0])
            res[ep] = [json.loads(x) for x in gzip.open(f, "rt")]
    return res


bgs = {}
health = {}
for p in run.glob("health_*.jsonl"):
    health[p.stem[7:]] = [json.loads(x) for x in open(p) if x.strip()]
rows = []
for r in arr:
    ph = r["phase"]
    ts = r["t_send_ns"] / S
    row = {k: r[k] for k in ("phase", "i", "L", "kind", "mode") if k in r}
    row["bytes"] = r["bytes"]
    if ph not in bgs:
        bgs[ph] = load_bg(ph if not ph.startswith("prof_") else "prof_" + ph[5:])
    recs = bgs[ph].get(r.get("epoch")) if "epoch" in r else None
    if recs is None and ph.startswith("prof_"):
        for ep, rr in bgs[ph].items():
            if rr and rr[0]["chunks"] and rr[0]["chunks"][0][0] / S < ts < rr[0]["chunks"][-1][0] / S:
                recs = rr
    if recs:
        mg, base_steps, base_max, bursts, losses, tokpre = [], [], [], [], [], []
        for s in recs:
            c = [(t / S, n) for t, n in s["chunks"]]
            pre = [x for x in c if ts - 2.5 <= x[0] <= ts - 0.3]
            if len(pre) < 20:
                continue
            gaps_pre = [y[0] - x[0] for x, y in zip(pre, pre[1:])]
            step = st.median(gaps_pre); base_steps.append(step); base_max.append(max(gaps_pre))
            rate = (pre[-1][1] - pre[0][1]) / (pre[-1][0] - pre[0][0])
            w = [x for x in c if ts - 0.05 <= x[0] <= ts + 0.6]
            gs = [(y[0] - x[0], i) for i, (x, y) in enumerate(zip(w, w[1:]))]
            if not gs:
                continue
            g, gi = max(gs)
            mg.append(g * 1e3)
            nb = 0
            for j in range(gi + 1, len(w) - 1):
                if w[j + 1][0] - w[j][0] < 0.005: nb += 1
                else: break
            bursts.append(nb)
            wl = [x for x in c if ts - 0.5 <= x[0] <= ts + 1.5]
            if len(wl) > 2:
                exp = rate * (wl[-1][0] - wl[0][0]); got = wl[-1][1] - wl[0][1]
                losses.append((exp - got) * step * 1e3)       # lost tokens x step = ms of decode time
        if mg:
            row.update(n_stalled_streams=sum(1 for g in mg if g > 30.0), stall_ms_median=st.median(mg), stall_ms_max=max(mg), base_step_ms=st.median(base_steps) * 1e3,
                       base_maxgap_ms=st.median(base_max) * 1e3, burst_chunks_median=st.median(bursts),
                       loss_ms_median=st.median(losses) if losses else None, n_streams=len(mg))
    # server wrapper
    ent = [e for e in instr if e["ev"] == "enter" and e.get("rid") == str(r["rid"])[:24]]
    if ent:
        row["enter_delay_ms"] = (ent[0]["t"] / S - ts) * 1e3
        lags = [e["lag_ms"] for e in instr if e["ev"] == "lag" and ts - 0.01 <= e["t"] / S <= ts + 0.3]
        row["loop_lag_max_ms"] = max(lags) if lags else 0.0
        row["loop_lag_sum_ms"] = sum(lags)
        fn = {}
        for e in instr:
            if e["ev"] == "fn" and ts <= e["t"] / S <= ts + 0.3 and "_handle_batch_output" not in e["fn"]:
                fn[e["fn"]] = max(fn.get(e["fn"], 0), e["ms"])
        row["fn_ms"] = {k: round(v, 2) for k, v in sorted(fn.items(), key=lambda kv: -kv[1])[:6]}
    # health poller
    for nm, hp in health.items():
        if nm in ph or ph in nm or (nm == "len" and ph == "len") or (nm == "prefill" and ph == "health_prefill"):
            w = [(b - a_) / 1e6 for a_, b, _ in hp if ts - 0.05 <= a_ / S <= ts + 0.3]
            allv = [(b - a_) / 1e6 for a_, b, _ in hp]
            if w:
                row["health_max_ms"] = max(w); row["health_base_p99_ms"] = sorted(allv)[int(0.99 * len(allv))]
    rows.append(row)


def agg(key, field, kinds):
    out = {}
    for r in rows:
        if r.get("kind") in kinds and field in r and r[field] is not None:
            out.setdefault((r["kind"], r["L"]), []).append(r[field])
    return out


def fit(xs, ys):
    n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0: return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a0 = my - b * mx
    ss = sum((y - my) ** 2 for y in ys)
    r2 = 1 - sum((y - a0 - b * x) ** 2 for x, y in zip(xs, ys)) / ss if ss else None
    return {"slope_ms_per_1k": b * 1e3, "intercept_ms": a0, "r2": r2, "n": n}


summ = {}
for field in ("stall_ms_median", "stall_ms_max", "enter_delay_ms", "loop_lag_max_ms", "health_max_ms", "loss_ms_median", "burst_chunks_median", "base_step_ms", "n_stalled_streams"):
    ag = agg("kind", field, ("accepted", "rejected_overlen", "accepted_text"))
    summ[field] = {f"{k[0]}|{k[1]}": {"n": len(v), "median": round(st.median(v), 2), "min": round(min(v), 2), "max": round(max(v), 2)} for k, v in sorted(ag.items())}
fits = {}
for kinds, nm in ((("accepted",), "accepted_ids"), (("accepted", "rejected_overlen"), "accepted+rejected_ids")):
    for field in ("stall_ms_median", "enter_delay_ms", "loop_lag_max_ms", "health_max_ms"):
        pts = [(r["L"], r[field]) for r in rows if r.get("kind") in kinds and field in r and r.get("phase") == "len"]
        if len(pts) > 3:
            fits[f"{nm}:{field}"] = fit([p[0] for p in pts], [p[1] for p in pts])
json.dump({"rows": rows, "summary": summ, "fits": fits}, open(run / "analysis.json", "w"), indent=1)
for f, d in summ.items():
    print(f)
    for k, v in d.items(): print("  ", k, v)
print(json.dumps(fits, indent=1))
