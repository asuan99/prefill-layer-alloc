import sys, json, pickle, gzip, statistics as st
sys.path.insert(0, "/tmp/claude-1000/s/950727573325/scratchpad/metrics")
import lib as Lb
D = Lb.load(); SV = pickle.load(gzip.open("/tmp/claude-1000/s/950727573325/scratchpad/metrics/runs/sv.pkl.gz"))
F = {k: {w: [Lb.req_feats(q) for q in pw[w]] for w in pw} for k, pw in D.items() if k[0] == "C" and k[1] in ("N3", "FN", "FP1", "FP4", "CN@4.0", "CP@4.0")}
step = Lb.R.idle_step(); out = {"tpot_curve": {}}
mults = [3, 3.5, 4, 4.25, 4.5, 4.75, 4.9, 5, 5.1, 5.25, 5.5, 6, 7, 8, 10]
for a, pw in F.items():
    rs = [r for w in sorted(pw) for r in pw[w]]
    out["tpot_curve"][a[1]] = [100 * sum(Lb.ttft_ok(r) and Lb.cum_ok(r, m * step) for r in rs) / len(rs) for m in mults]
    out.setdefault("cum_curve", {})[a[1]] = [100 * sum(Lb.cum_ok(r, m * step) for r in rs) / len(rs) for m in mults]
out["mults"] = mults
# per-window sim - serving gap (4 windows)
FS = {a: {w: [dict(Lb.req_feats(q[:6]), complete=q[6]) for q in pw[w]] for w in pw} for a, pw in SV.items()}
FP = {a: {w: [Lb.req_feats(q) for q in D[("P", a)][w]] for w in (0, 8, 16, 24)} for a in ("F0", "N3", "N6", "P")}
gap = {}
for a in FP:
    for key, fn in (("joint", lambda r: Lb.ttft_ok(r) and Lb.cum_ok(r) and r.get("complete", True)), ("cum", lambda r: Lb.cum_ok(r) and r.get("complete", True)), ("ttft", Lb.ttft_ok), ("goodput", Lb.goodput_ok)):
        d = [100 * (sum(map(fn, FP[a][w])) / len(FP[a][w]) - sum(map(fn, FS[a][w])) / len(FS[a][w])) for w in (0, 8, 16, 24)]
        gap[f"{a} {key}"] = {"per_window": [round(x, 2) for x in d], "mean": st.mean(d), "sd": st.stdev(d)}
out["sim_minus_sv_per_window"] = gap
for k, v in gap.items(): print(k, v)
for a, v in out["tpot_curve"].items(): print(a, [round(x, 1) for x in v])
json.dump(out, open("/tmp/claude-1000/s/950727573325/scratchpad/metrics/EXTRA.json", "w"), indent=1)
