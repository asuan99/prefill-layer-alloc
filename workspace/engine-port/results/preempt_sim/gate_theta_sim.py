#!/usr/bin/env python3
"""Wider thresholds for the decode gate (rules: GATE_THETA_RULES_2026-12-17.html, committed before the run).  CPU 재분석·미감사·인용 불가·[유도]."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import posthoc_engine_retune as PR, ps_engine as E, ps_gate as G, ps_metrics as M, ps_run as R
TH = (0.1, 0.2, 0.5, 1.0, 2.0)
SP = {"N3": {"arm": "N3", "tau": 0.0}}
SP.update({f"N6@{g}": {"arm": "N6", "tau": 0.0, "theta_g": g, "mixed": False} for g in TH})
SP.update({f"P@{g}": {"arm": "Pd", "tau": 0.0, "theta_p": 4.0, "theta_g": g, "mixed": False} for g in TH})

def job(a):
    lab, k = a; cap = []; orig = E.Engine.outcomes
    def hook(self, reqs, *x, **kw):
        o = orig(self, reqs, *x, **kw); cap.append(o); return o
    E.Engine.outcomes = hook
    try: r = PR.sim(SP[lab], k)
    finally: E.Engine.outcomes = orig
    outs = cap[-1]; tpot = PR.COND["tpot_mult"] * R.idle_step()
    g = M.attainment(outs, PR.COND["k"], R.floor_fn(), R.CFG["slo"]["t_min_s"], tpot, "itl")
    r["ok_goodput"] = round(g["all"] * len(outs)); r["unfinished"] = sum(q.get("first_s") is None for q in outs)
    r["maxgap"] = [max(M.itl_gaps(q) or [0]) for q in outs]; r["n_stall"] = sum(sum(x > tpot for x in M.itl_gaps(q)) for q in outs)
    return lab, k, r

def summ(pw):
    s = PR.pooled(pw); n = s["n"]; mg = [x for r in pw.values() for x in r["maxgap"]]
    return {**{k: s[k] for k in ("n", "ttft_attain", "dec_attain", "joint_attain", "ttft_class", "dec_class", "class_n", "ttft_p50", "ttft_p95", "ttft_p99", "pause_p")},
            "goodput": sum(r["ok_goodput"] for r in pw.values()) / n, "max_stall_p50": M.percentile(mg, 50), "max_stall_p95": M.percentile(mg, 95), "n_stall_gt_10s": sum(x > 10 for x in mg),
            "stalls_per_req": sum(r["n_stall"] for r in pw.values()) / n, "unfinished": sum(r["unfinished"] for r in pw.values())}

def main():
    res = {}
    with Pool(16) as p:
        for lab, k, r in p.imap_unordered(job, [(l, k) for l in SP for k in PR.TUNE + PR.EVAL], chunksize=1): res.setdefault(lab, {})[k] = r
    part = lambda l, W: {k: res[l][k] for k in W}
    T = {l: summ(part(l, PR.TUNE)) for l in SP}; V = {l: summ(part(l, PR.EVAL)) for l in SP}
    for l, a, b in (("N3", .8291, .4613), ("N6@0.1", .8360, .4603)):
        assert abs(V[l]["ttft_attain"] - a) < 1e-4 and abs(V[l]["dec_attain"] - b) < 1e-4, (l, V[l]["ttft_attain"], V[l]["dec_attain"])
    ok = [g for g in TH if T[f"N6@{g}"]["ttft_attain"] >= T["N3"]["ttft_attain"] - .03 and T[f"N6@{g}"]["max_stall_p95"] <= T["N3"]["max_stall_p95"]]
    pick = min(ok, key=lambda g: (-T[f"N6@{g}"]["dec_attain"], g)) if ok else None
    D = {}
    for l in SP:
        if l == "N3": continue
        D[l] = {m: {"d_pp": 100 * (V[l][f] - V["N3"][f]), "ci_pp": [100 * x for x in G.boot_ci(part(l, PR.EVAL), part("N3", PR.EVAL), o, PR.EVAL)[:2]]}
                for m, f, o in (("ttft", "ttft_attain", "ok_ttft"), ("dec", "dec_attain", "ok_dec"), ("joint", "joint_attain", "ok"), ("goodput", "goodput", "ok_goodput"))}
    gain = lambda g: D[f"N6@{g}"]["dec"]["d_pp"] >= 3 and D[f"N6@{g}"]["dec"]["ci_pp"][0] > 0
    if pick in (1.0, 2.0) and gain(pick) and D[f"N6@{pick}"]["ttft"]["ci_pp"][0] > -3 and V[f"N6@{pick}"]["max_stall_p95"] < V["N3"]["max_stall_p95"]: lab = "기준값 문제"
    elif any(gain(g) and D[f"N6@{g}"]["ttft"]["d_pp"] <= -3 for g in (1.0, 2.0)): lab = "맞바꿈"
    elif all(D[f"N6@{g}"]["dec"]["ci_pp"][1] < 3 for g in (1.0, 2.0)): lab = "방식의 한계"
    else: lab = "미결"
    out = {"label": "CPU 재분석·미감사·인용 불가·[유도]", "picked_on_tune": pick, "eligible": ok, "verdict": lab, "tune": T, "eval": V, "eval_minus_N3": D}
    (H / "out_2026-12-17" / "GATE_THETA.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("pick", pick, "eligible", ok, "verdict", lab)
    for nm, S in (("tune", T), ("eval", V)):
        for l, s in S.items(): print(nm, f"{l:7s}", " ".join(f"{k}={s[k]:.4g}" for k in ("ttft_attain", "dec_attain", "joint_attain", "goodput", "max_stall_p50", "max_stall_p95", "n_stall_gt_10s", "stalls_per_req", "ttft_p50", "ttft_p95", "ttft_p99", "pause_p", "unfinished")))
    for l, d in D.items(): print(l, {m: [round(x["d_pp"], 2)] + [round(y, 2) for y in x["ci_pp"]] for m, x in d.items()})
if __name__ == "__main__": main()
