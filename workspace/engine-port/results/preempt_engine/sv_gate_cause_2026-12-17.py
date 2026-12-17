"""Post-hoc, descriptive, unaudited: why goodput is lower with the decode gate (N6 vs N3).  Changes no registered label.  Reads sv_runs raw only."""
import bisect, collections, json, math, re, statistics as st, sys
from datetime import datetime, timezone
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import sv_analyze as A
M = A.M
JOBS = {"A": "pdmux-preempt-serve-ee88f67-20261216000711", "B": "pdmux-preempt-serve-7b62f98-20261216061536"}
sp = A.slo_params(); TP = sp["tpot"]; TH = 0.1
key = lambda i: i.split(".", 1)[-1]
nr = lambda v, p: sorted(v)[max(0, math.ceil(p / 100 * len(v)) - 1)] if v else None
pct = lambda v: {"n": len(v), "p10": nr(v, 10), "p50": nr(v, 50), "p90": nr(v, 90), "mean": round(st.mean(v), 4)} if v else None
RX = re.compile(r"^\[(\S+ \S+)\] Prefill batch \[(\d+)\], #new-seq: (\d+), #new-token: (\d+).*#running-req: (\d+), #queue-req: (\d+)")
gaps = lambda q: M.itl_gaps(q)
def merged(q, kmax):
    """Join stalls (> TPOT) separated by <= kmax short intervals into one; the short intervals stay as they are."""
    out, i, g = [], 0, gaps(q); last = None; short = 0
    for x in g:
        if x > TP:
            if last is not None and short <= kmax: out[last] += x
            else: out.append(x); last = len(out) - 1
            short = 0
        else: out.append(x); short += 1
    return out
def p95ok(v, n=None): return not v or M.percentile(v, 95) <= TP
out = {"label": "post-hoc, descriptive, unaudited", "arms": {}, "gate": {}}
R, raw = [], []
for p, j in JOBS.items():
    J = A.load_job(H / "sv_runs" / j / "raw", p)
    for rd in A.V.plan(p)["rounds"]:
        arms, _ = A.load_round(J, rd); raw.append((rd, arms))
print("req keys", sorted(raw[0][1]["N6"]["reqs"][0].keys()))
q0 = raw[0][1]["N6"]["reqs"][0]; print({k: q0[k] for k in q0 if k not in ("tok_t", "chunks_ms", "meta")}, q0["tok_t"][:3])
for a in ("F0", "N3", "N6", "P"):
    runs, busy = [], []; npre = 0; tokp = 0; dur = []
    for rd, arms in raw:
        c = arms[a]["cell"]; w0, w1 = c["metrics0"]["wall_s"], c["metrics1"]["wall_s"]; L = []
        for ln in arms[a]["log_text"].splitlines():
            m = RX.match(ln)
            if m:
                t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
                if w0 <= t <= w1: L.append((t, int(m[2]), int(m[4]), int(m[5]), int(m[6])))
        npre += len(L); tokp += sum(x[2] for x in L)
        for x, y in zip(L, L[1:]): runs.append(y[1] - x[1] - 1)
    rq = [(rd["round"], q) for rd, arms in raw for q in arms[a]["reqs"]]
    F = [A.request_flags(q, sp) for _, q in rq]
    e = {"prefill_batches": npre, "prefill_tokens": tokp, "decode_steps_between_prefills": {"0": sum(r == 0 for r in runs), "1": sum(r == 1 for r in runs), "2": sum(r == 2 for r in runs), "3-5": sum(3 <= r <= 5 for r in runs), "6-20": sum(6 <= r <= 20 for r in runs), ">20": sum(r > 20 for r in runs)},
         "goodput_pct": round(100 * sum(f["goodput"] for f in F) / len(F), 2), "itl_ok_only_pct": round(100 * sum(p95ok(gaps(q)) for _, q in rq) / len(rq), 2),
         "short_gap_ms": pct([g * 1000 for _, q in rq for g in gaps(q) if g <= TP]), "stalls_per_req_mean": round(st.mean(sum(g > TP for g in gaps(q)) for _, q in rq), 2)}
    for k in (1, 2, 3, 5):
        e[f"goodput_if_stalls_joined_k{k}"] = round(100 * sum(f["ttft"] and p95ok(merged(q, k)) for f, (_, q) in zip(F, rq)) / len(F), 2)
    out["arms"][a] = e
# paired N3 pass -> N6 fail
pair = collections.Counter(); d = []
for rd, arms in raw:
    q3 = {key(q["request_id"]): q for q in arms["N3"]["reqs"]}
    for q in arms["N6"]["reqs"]:
        o = q3[key(q["request_id"])]; f, g = A.request_flags(q, sp), A.request_flags(o, sp)
        pair[(g["goodput"], f["goodput"])] += 1
        if g["goodput"] and not f["goodput"]:
            s6, s3 = [x for x in gaps(q) if x > TP], [x for x in gaps(o) if x > TP]
            d.append({"out": q["output_len"], "allow": math.floor(.05 * (q["output_len"] - 1)), "n3": len(s3), "n6": len(s6), "sum3": sum(s3), "sum6": sum(s6), "max3": max(s3 or [0]), "max6": max(s6 or [0]), "ttft_ok": f["ttft"], "joined_ok": p95ok(merged(q, 2))})
out["pair_N3_N6_goodput"] = {f"N3={a},N6={b}": v for (a, b), v in pair.items()}
out["lost_by_N6"] = {"n": len(d), "ttft_still_ok": sum(x["ttft_ok"] for x in d), "out_p50": nr([x["out"] for x in d], 50), "stalls_N3_mean": round(st.mean(x["n3"] for x in d), 2), "stalls_N6_mean": round(st.mean(x["n6"] for x in d), 2), "allowed_mean": round(st.mean(x["allow"] for x in d), 2), "sum_stall_N3_s": round(sum(x["sum3"] for x in d)), "sum_stall_N6_s": round(sum(x["sum6"] for x in d)), "max_stall_p50_N3": nr([x["max3"] for x in d], 50), "max_stall_p50_N6": nr([x["max6"] for x in d], 50), "n6_stall_total_not_longer": sum(x["sum6"] <= x["sum3"] for x in d), "recovered_if_joined_k2": sum(x["joined_ok"] for x in d)}
# gate episodes in the measurement window
ep = []
for rd, arms in raw:
    B = arms["N6"]; c = B["cell"]; w0, w1 = c["metrics0"]["t_ns"] / 1e9, c["metrics1"]["t_ns"] / 1e9
    import gzip
    r0 = json.loads(gzip.open(Path(B["dir"]) / "cells" / f"w{rd['k']}" / "requests.jsonl.gz", "rt").readline())
    qq = next(q for q in B["reqs"] if q["request_id"] == r0["request_id"]); s0 = r0["t_first_ns"] / 1e9 - qq["first_s"]   # cell clock -> server monotonic clock
    rq = [[s0 + t for t in q["tok_t"]] for q in B["reqs"]]
    on = None
    for e in B["events"]:
        if e.get("ev") != "gate" or not w0 <= e["t"] <= w1: continue
        if e["on"]: on = e; continue
        if on is None: continue
        t = on["t"]; cul = []; lost = live = 0
        for T in rq:
            g = bisect.bisect_right(T, t + .002)
            if 0 < g < len(T):
                s = T[0] + g * TP - t
                ever = any(T[0] + i * TP < T[i] for i in range(1, g)) or s < 0
                lost += ever; live += not ever
                if not ever and s < TH + .005: cul.append(g)
        t2 = e["t"]; dead = surv = 0; nxt = []
        for T in rq:
            g = bisect.bisect_right(T, t2 + .002)
            if 0 < g < len(T) and not any(T[0] + i * TP < T[i] for i in range(1, g)) and T[0] + g * TP >= t2:
                nxt.append(T[g] - t2)
                if T[g] > T[0] + g * TP: dead += 1
                else: surv += 1
        ep.append({"dur": t2 - t, "it": e["iter"] - on["iter"], "g": min(cul) if cul else None, "lost": lost, "live": live, "dead": dead, "surv": surv, "nxt": max(nxt) if nxt else None, "nrun": on["n_running"]})
        on = None
G = out["gate"]
G["episodes"] = len(ep); G["dur_s"] = pct([x["dur"] for x in ep]); G["total_s"] = round(sum(x["dur"] for x in ep), 1); G["loop_iters"] = pct([x["it"] for x in ep])
G["trigger_tokens_out"] = {str(k): v for k, v in sorted(collections.Counter("none" if x["g"] is None else ("1-2" if x["g"] <= 2 else "3-10" if x["g"] <= 10 else ">10") for x in ep).items())}
G["running_at_on"] = {"already_late": sum(x["lost"] for x in ep), "not_late": sum(x["live"] for x in ep)}
G["next_interval_after_off"] = {"episodes_where_a_not_late_request_turns_late_at_once": sum(x["dead"] > 0 for x in ep), "req_turn_late": sum(x["dead"] for x in ep), "req_stay": sum(x["surv"] for x in ep), "longest_next_gap_s": pct([x["nxt"] for x in ep if x["nxt"] is not None])}
# cumulative deadline and time of first lateness
for a in ("N3", "N6"):
    rq = [q for rd, arms in raw for q in arms[a]["reqs"]]; n = 0; late = []
    for q in rq:
        T = q["tok_t"]; i = next((i for i in range(1, len(T)) if T[i] > T[0] + i * TP), None)
        if i is None: n += 1
        else: late.append(i)
    out["arms"][a]["cumulative_ok_pct"] = round(100 * n / len(rq), 2); out["arms"][a]["first_late_token_index"] = pct(late); out["arms"][a]["late_within_first_3_intervals"] = sum(i <= 3 for i in late)
out["lost_by_N6"]["ttft_ok_and_recovered_if_joined_k2"] = sum(x["joined_ok"] and x["ttft_ok"] for x in d)
out["lost_by_N6"]["over_allowance"] = {"N3": sum(x["n3"] > x["allow"] for x in d), "N6": sum(x["n6"] > x["allow"] for x in d)}
(H / "SV_GATE_CAUSE_2026-12-17.json").write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(out, indent=1, default=str))
