import sys, json
sys.path.insert(0, "/tmp/claude-1000/s/950727573325/scratchpad/metrics")
import lib as Lb
import pickle, gzip
D = Lb.load(); SV = pickle.load(gzip.open("/tmp/claude-1000/s/950727573325/scratchpad/metrics/runs/sv.pkl.gz"))
TP = Lb.TPOT; out = {}
def stats(qs):
    n = len(qs); m = []; tok1 = 0; fails = 0; firstlate = []; lateness = []
    for q in qs:
        tok = q[4]
        if len(tok) < 2: continue
        f = tok[0]; mg = min(f + i * TP - t for i, t in enumerate(tok) if i >= 1); m.append(mg)
        if mg < -1e-9:
            fails += 1; fi = next(i for i, t in enumerate(tok) if i >= 1 and t > f + i * TP + 1e-9); firstlate.append(fi); tok1 += fi == 1; lateness.append(-mg)
    ok = [x for x in m if x >= -1e-9]
    return {"n": n, "cum_fail": fails, "fail_at_token1_pct_of_fails": 100 * tok1 / max(1, fails),
            "fail_first_late_le5_pct": 100 * sum(x <= 5 for x in firstlate) / max(1, fails),
            "maxlateness_of_fails_p50_s": Lb.pct(lateness, 50), "maxlateness_of_fails_p90_s": Lb.pct(lateness, 90),
            "fails_late_le_0.5s_pct_of_n": 100 * sum(x <= 0.5 for x in lateness) / n,
            "ok_margin_lt_14ms_pct_of_n": 100 * sum(x < 0.0138 for x in ok) / n, "ok_margin_lt_69ms_pct_of_n": 100 * sum(x < TP for x in ok) / n,
            "ok_margin_lt_0.5s_pct_of_n": 100 * sum(x < 0.5 for x in ok) / n, "ok_margin_p10_s": Lb.pct(ok, 10), "ok_margin_p50_s": Lb.pct(ok, 50)}
for key in [("S", "N*"), ("S", "P*"), ("C", "N3"), ("C", "FN"), ("C", "FP1"), ("C", "FP4"), ("C", "CN@4.0"), ("C", "CP@4.0"), ("P", "N6"), ("P", "P")]:
    out[str(key)] = stats([q for w in sorted(D[key]) for q in D[key][w]])
for a in ("N3", "N6", "P"):
    out[f"SV {a}"] = stats([q for w in sorted(SV[a]) for q in SV[a][w]])
for k, v in out.items(): print(f"{k:16s}", {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})
json.dump(out, open("/tmp/claude-1000/s/950727573325/scratchpad/metrics/MARGIN.json", "w"), indent=1)
