#!/usr/bin/env python3
"""Does a shortage of request seats (or KV) remain when the seat limit is raised?  One GPU, N6.  CPU 재분석·미감사·인용 불가 · [유도] · 동시 58건 초과와 긴 응답은 보정 범위 밖.
Rules: SEAT_RULES_2026-12-16.html (committed before the run).  Requests: lengths drawn from the Mooncake conversation trace, Poisson arrivals, no prefix reuse."""
import json
import random
import sys
from multiprocessing import Pool

import posthoc_engine_retune as PR
import reuse_count as C
import twogpu_sim as T
from posthoc_engine_retune import E, G, M, R, V

CAPS = {"58": (58, 1_702_371), "116": (116, 1_702_371), "174": (174, 1_702_371), "none": (10 ** 6, 10 ** 12)}
RHO, OUTS, LONG, SEEDS = (0.60, 0.75, 0.90), (1, 3, 12), (None, 0.30, 0.50), list(range(6))
HORIZON, WARM = 3600.0, 1200.0
SPEC = {"arm": "N6", "tau": 0.0, "theta_g": 0.1, "mixed": False}


def service(L, O):
    p, d = R.COEFFS["prefill"], R.COEFFS["decode"]
    return p["b1_s_per_tok"] * L + p["b2_s_per_tok2"] * L * L + O * (d["a1_s_per_req"] + d["a2_s_per_tok"] * (L + O / 2))


def workload(out_mult, long_share, rho, seed):
    """Arrival rate = rho / mean GPU seconds per request (prefill + its own share of decode steps; the fixed part of a step is left out)."""
    pool = [(L, max(1, min(O * out_mult, C.CTX - L))) for L, O, _ in C.rows()]
    lo, hi = [x for x in pool if x[0] < 32768], [x for x in pool if x[0] >= 32768]
    share = len(hi) / len(pool) if long_share is None else long_share
    mean = (1 - share) * sum(service(*x) for x in lo) / len(lo) + share * sum(service(*x) for x in hi) / len(hi)
    lam, rng, t, out = rho / mean, random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(lam)
        if t >= HORIZON:
            return lam, out
        out.append((t, *rng.choice(hi if rng.random() < share else lo)))


def simulate(cap, out_mult, long_share, rho, seed):
    lam, rows = workload(out_mult, long_share, rho, seed)
    tpot, fl, tmin = 5 * R.idle_step(), R.floor_fn(), R.CFG["slo"]["t_min_s"]
    reqs = [E.Req(request_id=str(i), send_s=a, input_len=L, output_len=O, max_new=O) for i, (a, L, O) in enumerate(rows)]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, 5, fl, tmin)
    ref, (c, kv) = [None], CAPS[cap]
    e = PR.EngEngine(R.COEFFS, cap=c, kv_total=kv, policy=PR.EngPolicy(R.make_policy(SPEC, tpot), ref, 1), mixed=False, recompute_mode="on",
                     view_fn=V.make_view_factory(R.CFG["policy_view"]["max_tokens_const"], R.COEFFS["prefill"]["c0_s"]))
    ref[0] = e
    e.run(reqs)
    sc = [r for r in reqs if r.send_s >= WARM]
    outs = e.outcomes(sc)
    ev = sorted([(r.entry_s, 1) for r in reqs] + [(r.end_gpu_s, -1) for r in reqs])
    n = area = full = peak = 0
    p = WARM
    for t, d in ev:
        if t > WARM and p < HORIZON:
            dt = min(t, HORIZON) - p
            area += n * dt
            full += dt if n >= c else 0
            p = min(t, HORIZON)
        n += d
        peak = max(peak, n)
    tt = M.attainment(outs, 5, fl, tmin)
    cn = tt["class_n"]
    dec = [M.cumulative_ok(q, tpot) for q in outs]
    return {"n": len(outs), "ok_ttft": round(tt["all"] * len(outs)), "class_n": cn, "class_ok_ttft": {k: round((tt["class"][k] or 0) * cn[k]) for k in cn}, "ok_dec": sum(dec),
            "ok_goodput": round(M.attainment(outs, 5, fl, tmin, tpot, "itl")["all"] * len(outs)), "ttft_vals": [M.ttft(q) for q in outs], "rate": lam,
            "seats_mean": area / (HORIZON - WARM), "seats_peak": peak, "full_share": full / (HORIZON - WARM), "kv_blocks": e.stats["no_token_blocks"]}


def _job(a):
    return a, simulate(*a)


def main():
    cells = [(o, l, r) for o in OUTS for l in LONG for r in RHO]
    jobs = [(c, *x, s) for x in cells for c in CAPS for s in SEEDS]
    R.idle_step(), R.floor_fn()
    jobs.sort(key=lambda j: -j[1] * j[3])
    with Pool(26) as p:
        res = dict(p.imap_unordered(_job, jobs, chunksize=1))
    out = []
    for o, l, r in cells:
        pw = {c: {s: res[(c, o, l, r, s)] for s in SEEDS} for c in CAPS}
        m = lambda c, k: sum(x[k] for x in pw[c].values()) / len(SEEDS)  # noqa: E731
        row = {"out_mult": o, "long_share": l, "rho": r, "rate": m("58", "rate"), "arms": {c: {"n": sum(x["n"] for x in pw[c].values()), "ttft": T.att(pw[c]), "dec": T.att(pw[c], "ok_dec"), "goodput": T.att(pw[c], "ok_goodput"),
               "seats_mean": m(c, "seats_mean"), "seats_peak": max(x["seats_peak"] for x in pw[c].values()), "full_share": m(c, "full_share"), "kv_blocks": m(c, "kv_blocks")} for c in CAPS}}
        for c in ("58", "116", "174"):
            d = T.att(pw["none"]) - T.att(pw[c])
            ci = G.boot_ci(pw["none"], pw[c], "ok_ttft", SEEDS)
            row["arms"][c]["none_minus"] = {"d": d, "ci": ci, "shortage": d >= G.THRESH and ci[0] > 0, "d_dec": row["arms"]["none"]["dec"] - row["arms"][c]["dec"]}
        out.append(row)
    f = PR.HERE / "out_2026-12-16" / "SEATS.json"
    f.write_text(json.dumps({"label": T.LABEL.replace("2대", "58건 초과·긴 응답"), "cells": out}, indent=1, ensure_ascii=False))
    for x in out:
        print(x["out_mult"], x["long_share"], x["rho"], {c: (round(100 * a["ttft"], 1), round(100 * a["dec"], 1), round(a["seats_mean"]), round(100 * a["full_share"])) for c, a in x["arms"].items()},
              "shortage", [c for c in ("58", "116", "174") if x["arms"][c]["none_minus"]["shortage"]])


if __name__ == "__main__":
    sys.exit(main())
