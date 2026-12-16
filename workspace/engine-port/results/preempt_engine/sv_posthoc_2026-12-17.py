"""Post-hoc, descriptive only (written after the registered verdict UNRESOLVED was seen; changes no label).  Round-wise flips, margin to the deadline, P vs N3, TTFT percentiles, power-cap share per arm window."""
import json, sys, statistics as st
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import sv_analyze as A, sv_spec as V
M = A.M
JOBS = {"A": "pdmux-preempt-serve-ee88f67-20261216000711", "B": "pdmux-preempt-serve-7b62f98-20261216061536"}
sp = A.slo_params()
rounds = [r for p, j in JOBS.items() for r in A.build_rounds(A.load_job(H / "sv_runs" / j / "raw", p), sp)]
dl = lambda q: M.ttft_deadline(q["input_len"], sp["k"], sp["floor"], sp["t_min"])
out = {"label": "post-hoc, descriptive, unaudited", "rounds": [], "pairs": {}}
for R in rounds:
    q = {a: {x["request_id"]: x for x in R["reqs"][a]} for a in V.ARMS}
    ids = [i for i in q["P"] if i in q["N6"]]
    if len(ids) != len(q["P"]): # ids may carry the arm name
        key = lambda i: i.split(".", 1)[-1]
        q = {a: {key(i): x for i, x in q[a].items()} for a in V.ARMS}; ids = list(q["P"])
    ok = {a: {i: (M.ttft(q[a][i]) is not None and M.ttft(q[a][i]) <= dl(q[a][i])) for i in ids} for a in V.ARMS}
    e = {"round": R["round"], "k": R["k"], "n": len(ids)}
    for x, y in (("P", "N6"), ("P", "N3"), ("N6", "N3"), ("N6", "F0")):
        gain = [i for i in ids if ok[x][i] and not ok[y][i]]; loss = [i for i in ids if ok[y][i] and not ok[x][i]]
        e[f"{x}-{y}"] = {"gain": len(gain), "loss": len(loss), "net_pp": round(100 * (len(gain) - len(loss)) / len(ids), 2)}
    loss = [i for i in ids if ok["N6"][i] and not ok["P"][i]]; gain = [i for i in ids if ok["P"][i] and not ok["N6"][i]]
    e["P_loss_vs_N6_detail"] = [{"in": q["P"][i]["input_len"], "arr": round(q["P"][i].get("arrival_s") or -1, 1), "dl": round(dl(q["P"][i]), 2), "P": round(M.ttft(q["P"][i]), 2), "N6": round(M.ttft(q["N6"][i]), 2)} for i in loss]
    e["within_10pct_of_deadline"] = {a: sum(1 for i in ids if abs(M.ttft(q[a][i]) / dl(q[a][i]) - 1) <= .1) for a in V.ARMS}
    e["ttft_s"] = {a: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R["met"][a]["ttft"].items()} for a in V.ARMS}
    f = {a: [A.request_flags(q[a][i], sp) for i in ids] for a in V.ARMS}
    e["goodput"] = {a: round(100 * sum(1 for z in f[a] if z["goodput"]) / len(ids), 1) for a in V.ARMS}
    out["rounds"].append(e)
for m in ("ttft", "joint_strict", "goodput"):
    for x, y in (("P", "N3"), ("N6", "N3"), ("P", "N6"), ("P", "F0")):
        d = [100 * (R["met"][x]["ok_" + m] - R["met"][y]["ok_" + m]) / R["met"][x]["n"] for R in rounds]
        n = sum(R["met"][x]["n"] for R in rounds)
        out["pairs"][f"{m} {x}-{y}"] = {"per_round": [round(v, 2) for v in d], "mean": round(st.mean(d), 2), "pooled": round(100 * sum(R["met"][x]["ok_" + m] - R["met"][y]["ok_" + m] for R in rounds) / n, 2), "t_ci": {k: v for k, v in A.t_interval_df3(d).items()}}
(H / "SV_POSTHOC_2026-12-17.json").write_text(json.dumps(out, indent=1, default=str))
for e in out["rounds"]:
    d = e.pop("P_loss_vs_N6_detail"); print(json.dumps(e)); print("  losses", [tuple(x.values()) for x in d])
for k, v in out["pairs"].items(): print(k, json.dumps(v))
