import json, sys
sys.path.insert(0, "/tmp/claude-1000/s/950727573325/scratchpad/metrics")
import lib as Lb
D = Lb.load()
ev = json.load(open(Lb.SIM + "/out_2026-12-17/COST_RULE_eval_0.4394.json"))["arms"]
mn = json.load(open(Lb.SIM + "/out_2026-12-14/EVAL_main.json"))
ret = json.load(open(Lb.SIM + "/out_2026-12-15/RETUNE_engine_main.json"))
F = {}
for key, pw in D.items():
    rs = [Lb.req_feats(q) for w in sorted(pw) for q in pw[w]]
    F[key] = rs
    n = len(rs); t = sum(Lb.ttft_ok(r) for r in rs); d = sum(Lb.cum_ok(r) for r in rs); j = sum(Lb.ttft_ok(r) and Lb.cum_ok(r) for r in rs); g = sum(Lb.goodput_ok(r) for r in rs)
    s = f"{str(key):32s} n={n} joint={100*j/n:.2f} ttft={100*t/n:.2f} dec={100*d/n:.2f} gp={100*g/n:.2f}"
    fam, a = key
    if fam == "C" and a in ev:
        e = ev[a]; s += f" | stored joint={e['joint']:.2f} ttft={e['ttft']:.2f} dec={e['dec']:.2f} gp={e['goodput']:.2f}"
    if fam == "S":
        e = mn["summary"][a]; s += f" | stored joint={100*e['joint']['attain']:.2f} ttft={100*e['ttft']['attain']:.2f} dec={100*e['dec']['attain']:.2f}"
    print(s)
print(json.dumps({k: v for k, v in ret.items() if k not in ("per_window",)}, default=str)[:1500])
