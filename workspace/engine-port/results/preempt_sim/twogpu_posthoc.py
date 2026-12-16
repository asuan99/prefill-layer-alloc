"""Post-hoc, not in TWOGPU_RULES: same gate setting for N6 and P under the length split; and state move with everything else equal (PW routing).  [유도], 인용 불가."""
import json
import twogpu_sim as T
out = {}
for load in ("0.60", "0.75"):
    rate, n = T.LOADS[load]
    ev = [w for w in range(n) if w % 2 == 0]
    K = lambda s, r, m, l=None: json.dumps([s, r, m, l])
    N = lambda g: {"arm": "N6", "tau": 0.0, "theta_g": g, "mixed": False}
    P = lambda g: {"arm": "Pd", "tau": 0.0, "theta_p": 4.0, "theta_g": g, "mixed": False}
    ks = {f"N6 gate {g}": K(N(g), "S16384", "none") for g in (0.05, 0.1)} | {f"P gate {g}": K(P(g), "S16384", "none") for g in (0.05, 0.1)}
    ks |= {"P PW steal": K(P(0.05), "PW", "steal"), "P PW steal+move": K(P(0.05), "PW", "move", "nvlink")}
    r = T.run(list(ks.values()), ev, rate, n)
    out[load] = {"arms": {k: {x: T.summ(r[v])[x] for x in ("ttft", "dec", "goodput")} for k, v in ks.items()},
                 "P-N6 same gate": {str(g): {x: y for x, y in T.cmp(r[ks[f"P gate {g}"]], r[ks[f"N6 gate {g}"]], ev).items() if x != "per_window"} for g in (0.05, 0.1)},
                 "move-steal": {x: y for x, y in T.cmp(r[ks["P PW steal+move"]], r[ks["P PW steal"]], ev).items() if x != "per_window"}}
(T.PR.HERE / "out_2026-12-16" / "TWOGPU_POSTHOC.json").write_text(json.dumps(out, indent=1))
for l, o in out.items():
    print(l, {k: {x: round(100 * y, 1) for x, y in v.items()} for k, v in o["arms"].items()})
    for k in ("P-N6 same gate",):
        for g, c in o[k].items(): print(" same gate", g, round(100*c["d_ttft"], 2), [round(100*x, 1) for x in c["ci_ttft"]], "dec", round(100*c["d_dec"], 2), "good", round(100*c["d_goodput"], 2))
    c = o["move-steal"]; print(" move", round(100*c["d_ttft"], 2), [round(100*x, 1) for x in c["ci_ttft"]], "dec", round(100*c["d_dec"], 2), "good", round(100*c["d_goodput"], 2))
