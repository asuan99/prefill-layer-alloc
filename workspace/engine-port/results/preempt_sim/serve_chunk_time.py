#!/usr/bin/env python3
"""How long a prefill really takes under serving load, against the fitted formula F (existing raw data of the 1-GPU serving Jobs A and B).
CPU 재분석 · 인용 불가 · rules fixed in this docstring and committed BEFORE the first run (2026-12-17).  Input to decision (3) of
RESULT_COST_RULE_2026-12-17.html (the ~12 % systematic-error threshold, C4).  Read-only on the fetched raw data.

Why not the server log alone: a chunk that produces no token does not synchronise with the GPU, so log line times are not GPU times.
Method: a running request receives one token per decode step; tokens are sent after a GPU synchronisation.  When prefill work is scheduled
between two of its tokens, the gap = (that prefill work) + one decode step (+ host time).  Client token times (cell clock, perf_ns) are put on
the server-log clock (UTC wall) with the cell's metrics0 (t_ns, wall_s) pair.

Unit = one "clean prefill group" G in the server log:
  (a) single: one Prefill line with #new-seq 1, #cached-token 0, #new-token < 8192, whose previous log line is not a Prefill line of counter-1
      (so no chunked request is in progress) -> one whole request of L = #new-token;
  (b) chain (arms F0 and N3 only, where a chunked request continues every iteration): consecutive Prefill lines (counters n..n+k), the first
      as in (a) but #new-token 8192, every line #new-seq 1 / #cached-token 0, all but the last 8192, the last < 8192 -> one request, offset 0.
  A gap is used when it contains the log lines of G and no other Prefill line falls inside it.
  [rev1, after the first run, disclosed: rev0 required the gap to start at most 0.25 s before the first line of G and kept only 3 groups with
   L >= 2048 -- the log line is evidently written after that prefill ran, so a long prefill's gap starts long before its line.  rev1 matches on
   containment only and adds the minimum count below; the label rule is otherwise unchanged.]  For one G the value is the
  median over the running requests that have such a gap (>= 1 request).
  predicted = F(L) + s,  s = a0 + a1 b + a2 ctx from the nearest Decode log line (fitted Job 2 coefficients, out_2026-12-14/coeffs_job2.json)
  r = (gap - s) / F(L)   (> 1: slower than the formula = the policy would under-estimate)

Registered reading (before the run):
  bias      = median r over groups with L >= 2048 (shorter prompts: client and host time dominate, reported only)
  jitter    = robust spread of log r for L >= 2048: 1.4826 x MAD
  drift     = lag-1 correlation of r between successive groups of one cell (time order) and median r per cell
  label  INSUFFICIENT if fewer than 30 groups with L >= 2048 (rev1)
         OK_FOR_MARGIN   if bias <= 1.05 and the 95th percentile of r <= 1.10
         MARGIN_TOO_SMALL if 1.05 < bias < 1.12 or the 95th percentile of r > 1.10 (bias < 1.12)
         FIXED_COEFF_FAILS if bias >= 1.12
  also reported: n groups by arm / Job / length class, bias by class, bias per Job (different A100s), r against the clock snapshot of the cell.
  [rev2, after result audit r1 (AUDIT_serve_chunk_time_r1_2026-12-17.md), second post-hoc change, disclosed: (i) rule (a) "no chunked request
   in progress" was not enforced in N6/P (a decode step between chunks hides the previous chunk line; continuation chunks are logged with
   #cached-token 0) -> a group is kept only if L equals the input length of a request of that cell; rows that failed only this test are
   reported separately; (ii) the policy's estimate includes the per-request constant c0, so r_c0 = (gap - s - c0 x chunks) / F(L) is the
   labelled quantity, r (registered, without c0) is reported beside it; (iii) s from the Decode lines bracketing the gap (mean of the last before
   and the first after); (iv) p95 and median with a bootstrap over distinct L (the same requests repeat across arms), 2,000 draws, seed 20261217;
   the label is UNRESOLVED when the p95 interval contains 1.10 or the median interval contains 1.05 / 1.12.]
Output: out_2026-12-17/SERVE_CHUNK_TIME.json
"""
import bisect, gzip, json, math, random, re, statistics as st, sys
from datetime import datetime, timezone
from pathlib import Path
H = Path(__file__).resolve().parent
RUNS = H.parent / "preempt_engine" / "sv_runs"
CO = json.loads((H / "out_2026-12-14" / "coeffs_job2.json").read_text())
P_, D_ = CO["prefill"], CO["decode"]
F = lambda x: P_["b1_s_per_tok"] * x + P_["b2_s_per_tok2"] * x * x  # noqa: E731
RX = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\] (Prefill|Decode) batch \[(\d+)\], (.*)")
G = lambda rx, s: (int(m.group(1)) if (m := re.search(rx, s)) else None)  # noqa: E731


def log_lines(p):
    out = []
    for ln in p.read_text(errors="replace").splitlines():
        m = RX.search(ln)
        if not m: continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp(); rest = m.group(4)
        out.append({"t": t, "kind": m.group(2), "ct": int(m.group(3)), "ns": G(r"#new-seq: (\d+)", rest), "nt": G(r"#new-token: (\d+)", rest),
                    "ca": G(r"#cached-token: (\d+)", rest), "b": G(r"#running-req: (\d+)", rest), "ctx": G(r"#full token: (\d+)", rest)})
    return out


def groups(L, chains):
    res, i = [], 0
    while i < len(L):
        x = L[i]; prev = L[i - 1] if i else None
        fresh = x["kind"] == "Prefill" and x["ns"] == 1 and x["ca"] == 0 and not (prev and prev["kind"] == "Prefill" and prev["ct"] == x["ct"] - 1)
        if fresh and x["nt"] < 8192:
            res.append({"t0": x["t"], "L": x["nt"], "lines": [i], "kind": "single"}); i += 1; continue
        if fresh and x["nt"] == 8192 and chains:
            j = i
            while j + 1 < len(L) and L[j + 1]["kind"] == "Prefill" and L[j + 1]["ct"] == L[j]["ct"] + 1 and L[j + 1]["ns"] == 1 and L[j + 1]["ca"] == 0 and L[j]["nt"] == 8192: j += 1
            if j > i and L[j]["nt"] < 8192: res.append({"t0": x["t"], "L": 8192 * (j - i) + L[j]["nt"], "lines": list(range(i, j + 1)), "kind": "chain"})
            i = j + 1; continue
        i += 1
    return res


def main():
    rows = []
    for log in sorted(RUNS.glob("*/raw/boots/*/server.log")):
        bd = log.parent; arm = bd.name.split("_", 1)[1]; job = bd.parents[2].name; L = log_lines(log)
        pre_t = [x["t"] for x in L if x["kind"] == "Prefill"]; dec = [x for x in L if x["kind"] == "Decode" and x["b"] is not None]; dec_t = [x["t"] for x in dec]
        G_ = groups(L, arm in ("F0", "N3"))
        for cell in sorted((bd / "cells").iterdir()):
            meta = json.loads((cell / "cell.json").read_text()); m0 = meta["metrics0"]; off = m0["wall_s"] - m0["t_ns"] / 1e9
            toks = []
            for q in (json.loads(l) for l in gzip.open(cell / "requests.jsonl.gz", "rt")):
                ts = [(q["t_send_ns"] / 1e9 + c[0] / 1e3) + off for c in (q.get("chunks_ms") or [])]
                toks.append(ts)
            starts = sorted((a, b) for ts in toks for a, b in zip(ts, ts[1:]))
            lens = {json.loads(l)["input_len"] for l in gzip.open(cell / "requests.jsonl.gz", "rt")}
            st_t = [a for a, _ in starts]
            for g in G_:
                k = bisect.bisect_left(st_t, g["t0"] - 30.0); vals = []
                while k < len(starts) and starts[k][0] <= g["t0"]:
                    a, b = starts[k]; k += 1
                    if b <= L[g["lines"][-1]]["t"]: continue
                    lo = bisect.bisect_right(pre_t, a); hi = bisect.bisect_left(pre_t, b)
                    if hi - lo != len(g["lines"]): continue                       # exactly the lines of G inside the gap
                    j = bisect.bisect_left(dec_t, g["t0"])
                    br = [dec[x] for x in (j - 1, j) if 0 <= x < len(dec)]
                    if not br: continue
                    s = st.mean(D_["a0_s"] + D_["a1_s_per_req"] * d["b"] + D_["a2_s_per_tok"] * d["ctx"] for d in br)
                    vals.append((b - a - s, s))
                if vals:
                    gap_s = st.median(v for v, _ in vals); nch = len(g["lines"])
                    rows.append({"job": job[-21:], "arm": arm, "cell": f"{bd.name}/{cell.name}", "t0": g["t0"], "L": g["L"], "kind": g["kind"], "n_req": len(vals),
                                 "r": gap_s / F(g["L"]), "r_c0": (gap_s - P_["c0_s"] * nch) / F(g["L"]), "fresh_len": g["L"] in lens})
    rows.sort(key=lambda x: (x["cell"], x["t0"]))
    cont = [x for x in rows if not x["fresh_len"] and x["L"] >= 2048]
    rows = [x for x in rows if x["fresh_len"]]
    for x in rows: x["r_reg"], x["r"] = x["r"], x["r_c0"]              # labelled quantity = r_c0 (rev2)
    big = [x for x in rows if x["L"] >= 2048]
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p / 100 * len(v)))]  # noqa: E731
    def summ(v):
        r = [x["r"] for x in v]
        if not r: return {"n": 0}
        lr = [math.log(x) for x in r if x > 0]; md = st.median(lr)
        return {"n": len(r), "median": st.median(r), "p05": q(r, 5), "p95": q(r, 95), "p99": q(r, 99), "robust_sd_log": 1.4826 * st.median([abs(x - md) for x in lr])}
    lag = []
    for c in sorted({x["cell"] for x in big}):
        v = [x["r"] for x in big if x["cell"] == c]
        lag += list(zip(v, v[1:]))
    def corr(p):
        if len(p) < 3: return None
        a, b = zip(*p); ma, mb = st.mean(a), st.mean(b); sa, sb = st.pstdev(a), st.pstdev(b)
        return sum((x - ma) * (y - mb) for x, y in p) / len(p) / (sa * sb) if sa and sb else None
    S = summ(big)
    byL = {}
    for x in big: byL.setdefault(x["L"], []).append(x["r"])
    keys = sorted(byL); rng = random.Random(20261217); med, p95 = [], []
    for _ in range(2000):
        v = [r for k in (rng.choice(keys) for _ in keys) for r in byL[k]]
        med.append(st.median(v)); p95.append(q(v, 95))
    ci = {"median": [q(med, 2.5), q(med, 97.5)], "p95": [q(p95, 2.5), q(p95, 97.5)], "distinct_L": len(keys)}
    lab = None
    if S["n"]:
        lab = "INSUFFICIENT" if S["n"] < 30 else "FIXED_COEFF_FAILS" if S["median"] >= 1.12 else ("MARGIN_TOO_SMALL" if S["median"] > 1.05 or S["p95"] > 1.10 else "OK_FOR_MARGIN")
        if ci["p95"][0] <= 1.10 <= ci["p95"][1] or any(ci["median"][0] <= t <= ci["median"][1] for t in (1.05, 1.12)): lab = "UNRESOLVED"
    cls = lambda L: "<2k" if L < 2048 else ("2k-8k" if L < 8192 else ("8k-32k" if L < 32768 else ">=32k"))  # noqa: E731
    reg = [x["r_reg"] for x in big]
    out = {"label": "CPU 재분석·인용 불가", "rev": 2, "verdict": lab, "labelled_quantity": "r_c0", "L>=2048": S, "ci_cluster_by_L": ci,
           "r_without_c0": {"median": st.median(reg), "p95": q(reg, 95)} if reg else None,
           "continuation_rows_excluded": {"n": len(cont), "by_arm": {a: sum(x["arm"] == a for x in cont) for a in sorted({x["arm"] for x in cont})},
                                          "median_r_c0": st.median([x["r_c0"] for x in cont]) if cont else None, "p95_r_c0": q([x["r_c0"] for x in cont], 95) if cont else None},
           "lag1_corr": corr(lag),
           "by_class": {c: summ([x for x in rows if cls(x["L"]) == c]) for c in ("<2k", "2k-8k", "8k-32k", ">=32k")},
           "by_job": {j: summ([x for x in big if x["job"] == j]) for j in sorted({x["job"] for x in big})},
           "by_arm": {a: summ([x for x in big if x["arm"] == a]) for a in sorted({x["arm"] for x in big})},
           "by_kind": {k: summ([x for x in big if x["kind"] == k]) for k in ("single", "chain")},
           "cell_median": {c: st.median([x["r"] for x in big if x["cell"] == c]) for c in sorted({x["cell"] for x in big})}, "rows": rows}
    (H / "out_2026-12-17" / "SERVE_CHUNK_TIME.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("verdict", lab, json.dumps({k: out[k] for k in ("L>=2048", "ci_cluster_by_L", "r_without_c0", "continuation_rows_excluded", "lag1_corr", "by_class", "by_job", "by_arm", "by_kind")}, indent=1))
    cm = list(out["cell_median"].values()); print("cell medians: n", len(cm), "min %.3f max %.3f" % (min(cm), max(cm)) if cm else "")


if __name__ == "__main__": main()
