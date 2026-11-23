import json, re, sys, datetime, statistics as st, collections
D = "/home/wonho/Experiments/KISTI/prefill-layer-alloc/workspace/engine-port/results/xfer_grid/probe_2026-11-23/raw/"
ev = json.load(open(D + "check2_events_a31.json"))
pat = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})\] Decode batch \[(\d+)\], #running-req: (\d+),.*?cuda graph: (\w+), gen throughput \(token/s\): ([\d.]+)")
rows = []
for l in open(D + "logs/disagg_a31_decode_full.log"):
    m = pat.match(l)
    if m:
        t = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()
        rows.append((t, int(m.group(2)), int(m.group(3)), m.group(4)))
print("decode-batch lines", len(rows), "first/last", rows[0][0], rows[-1][0], " events t_start", ev["t_start"])
# gaps between consecutive forward counters
out = []
for b in ev["BS"]:
    es = [e for e in ev["events"] if e["b"] == b]
    t_first_send = min(e["t_send"] for e in es)
    # pre window: 4 s before first event send (after settle); join window: from t_first (decode first chunk) of each event to t_end
    def seg(t0, t1):
        r = [x for x in rows if t0 <= x[0] <= t1]
        gaps = collections.defaultdict(list); gr = collections.Counter(); sizes = collections.Counter()
        for p, q in zip(r, r[1:]):
            if q[1] == p[1] + 1:  # consecutive forward iterations only
                gaps[q[2]].append((q[0] - p[0]) * 1000)
        for x in r: sizes[x[2]] += 1; gr[x[3]] += 1
        return gaps, sizes, gr
    pre = seg(t_first_send - 4.5, t_first_send - 0.5)
    joins = []
    for e in es:
        joins.append(seg(e["t_first"] + 0.05, e["t_end"] - 0.05))
    def fmt(g):
        return {k: (len(v), round(st.median(v), 2)) for k, v in sorted(g[0].items())}, dict(g[1]), dict(g[2])
    print("\nb =", b); print(" pre-event (bg only) {bs:(n_gaps,median_ms)}, #lines per bs, cuda-graph flag:", fmt(pre))
    for i, j in enumerate(joins): print(" during event", i, fmt(j))

print("\n=== per running-batch size over the whole ladder (consecutive forward counters only; ms; log stamps have 1 ms resolution) ===")
g = collections.defaultdict(list)
for p, q in zip(rows, rows[1:]):
    if q[1] == p[1] + 1 and q[2] == p[2] and q[2] >= 11:
        g[q[2]].append((q[0] - p[0]) * 1000)
import numpy as np
for k in sorted(g):
    v = np.array(g[k]); print(f"bs {k:2d} n={len(v):4d} mean {v.mean():5.2f} median {np.median(v):5.1f} p25 {np.percentile(v,25):5.1f} p75 {np.percentile(v,75):5.1f} p95 {np.percentile(v,95):5.1f}")
print("\nbatch-size transitions seen (running-req changes) and graph flag:", collections.Counter(r[3] for r in rows))
print("distinct #running-req in log:", sorted(set(r[2] for r in rows)))
