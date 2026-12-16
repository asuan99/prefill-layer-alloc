#!/usr/bin/env python3
"""Two GPUs, request mix changing over time: does preemption still help next to a length split that keeps adapting?  CPU 재분석·미감사·인용 불가 · [유도] · 2대 실측 보정 없음.
Rules: DRIFT_RULES_2026-12-16.html (committed before the run).  Independent requests (no prefix reuse), lengths drawn from the Mooncake conversation trace, Poisson arrivals.
A<w>: every request goes by a length edge that splits the prefill work of the last w seconds of arrivals in half (arrived lengths only)."""
import json
import random
import sys
from multiprocessing import Pool

import reuse_count as C
import seat_sim as S
import twogpu_sim as T
from twogpu_sim import G, PR, R

LONG = 16384
SCEN = {"steady": (None, (None,)), "slow": (900.0, (0.10, 0.40)), "fast": (180.0, (0.10, 0.40))}     # phase length (s), share of requests with input >= 16k (None = trace, about 23 %)
RHO, HORIZON, WARM = (0.60, 0.75), 3600.0, 600.0
STATIC, ADAPT, OTHER = ["S8192", "S16384", "S32768"], ["A120", "A300", "A900"], ["LW", "PW", "RR"]
ROUTERS = STATIC + ADAPT + OTHER
TUNE, EVAL = list(range(100, 104)), list(range(8))
N6S = [{"arm": "N6", "tau": 0.0, "theta_g": g, "mixed": False} for g in (0.05, 0.1)]
PS = [{"arm": "Pd", "tau": 0.0, "theta_p": p, "theta_g": g, "mixed": False} for p in (2.0, 4.0) for g in (0.05, 0.1)]
_route = T.route


def edge(hist, now, w, F):
    xs = sorted(L for t, L in hist if t >= now - w)
    if len(xs) < 10:
        return LONG
    tot, acc = sum(map(F, xs)), 0.0
    for L in xs:
        acc += F(L)
        if acc >= tot / 2:
            return L
    return xs[-1]


def route(router, engs, r, now, spec):
    if router[0] != "A":
        return _route(router, engs, r, now, spec)
    h = engs[0].__dict__.setdefault("hist", [])
    g = 0 if r.input_len >= edge(h, now, float(router[1:]), engs[0].F) else 1
    h.append((now, r.input_len))
    return g


T.route = route


def workload(scen, rho, seed):
    """GPU work per second is the same in every phase (rate = 2 rho / mean service time of the phase's mix), so only the mix moves."""
    pool = [(L, O) for L, O, _ in C.rows()]
    lo, hi = [x for x in pool if x[0] < LONG], [x for x in pool if x[0] >= LONG]
    ml, mh = (sum(S.service(*x) for x in g) / len(g) for g in (lo, hi))
    plen, shares = SCEN[scen]
    rng, t, out = random.Random(seed), 0.0, []
    while t < HORIZON:
        i = 0 if plen is None else int(t // plen)
        s = shares[(i + seed) % len(shares)]
        s = len(hi) / len(pool) if s is None else s
        end = HORIZON if plen is None else (i + 1) * plen
        dt = rng.expovariate(2 * rho / ((1 - s) * ml + s * mh))
        if t + dt >= end:                                   # memoryless: restart in the next phase
            t = end
            continue
        t += dt
        L, O = rng.choice(hi if rng.random() < s else lo)
        out.append((f"r{len(out)}", t, L, O))
    return out


def _job(a):
    k, scen, rho, seed = a
    spec, router, mode = json.loads(k)
    rows = workload(scen, rho, seed)
    return a, _score(spec, router, mode, rows)


def _score(spec, router, mode, rows):
    M, E = T.M, T.E
    keep, real = {}, E.Engine.outcomes
    E.Engine.outcomes = lambda self, reqs, censor_at=None: real(self, [r for r in reqs if r.send_s >= WARM], censor_at)
    try:
        return T.simulate(spec, router, mode, None, rows)
    finally:
        E.Engine.outcomes = real


def main():
    R.idle_step(), R.floor_fn(), C.rows()
    K = lambda s, r, m: json.dumps([s, r, m])  # noqa: E731
    cells = [(s, r) for s in SCEN for r in RHO]
    keys = {"N6": [K(s, r, m) for r in ROUTERS for m in ("none", "steal") for s in N6S], "P": [K(s, r, m) for r in ROUTERS for m in ("none", "steal") for s in PS]}
    out = []
    with Pool(26) as p:
        tr = dict(p.imap_unordered(_job, [(k, *c, s) for c in cells for s in TUNE for g in keys.values() for k in g], chunksize=4))
        picks = {}
        for c in cells:
            tab = {k: {s: tr[(k, *c, s)] for s in TUNE} for g in keys.values() for k in g}
            n = max(keys["N6"], key=lambda k: T.att(tab[k]))
            fl = T.att(tab[n], "ok_dec") - G.THRESH

            def best(g, routers, floor):
                ks = [k for k in keys[g] if json.loads(k)[1] in routers]
                ok = [k for k in ks if floor is None or T.att(tab[k], "ok_dec") >= floor] or ks
                return max(ok, key=lambda k: T.att(tab[k]))
            picks[c] = {"N6": n, "P": best("P", ROUTERS, fl)} | {f"{g}|{r}": best(g, [r], None) for g in keys for r in ROUTERS} \
                | {f"{g}|static": best(g, STATIC, None) for g in keys} | {f"{g}|adapt": best(g, ADAPT, None) for g in keys}
        er = dict(p.imap_unordered(_job, sorted({(k, *c, s) for c in cells for k in picks[c].values() for s in EVAL}), chunksize=2))
    for c in cells:
        pw = {g: {s: er[(k, *c, s)] for s in EVAL} for g, k in picks[c].items()}
        q = {"Q1 P - N6, each with its best routing": T.cmp(pw["P"], pw["N6"], EVAL), "Q2 P with a fixed split - N6 with an adapting split": T.cmp(pw["P|static"], pw["N6|adapt"], EVAL),
             "P - N6, fixed 16k split": T.cmp(pw["P|S16384"], pw["N6|S16384"], EVAL), "P - N6, adapting split": T.cmp(pw["P|adapt"], pw["N6|adapt"], EVAL), "adapting - fixed split, N6": T.cmp(pw["N6|adapt"], pw["N6|static"], EVAL)}
        arms = {g: {k: v for k, v in T.summ(x).items() if k != "move_s"} for g, x in pw.items()}
        lab = T.label(arms["N6"]["ttft"], q["Q1 P - N6, each with its best routing"])
        out.append({"scenario": c[0], "rho": c[1], "picks": picks[c], "arms": arms, "cmp": q, "label": lab})
        print("==", c, lab, "N6", round(100 * arms["N6"]["ttft"], 1), json.loads(picks[c]["N6"])[1:], "P", round(100 * arms["P"]["ttft"], 1), json.loads(picks[c]["P"])[1:], flush=True)
        for n_, v in q.items():
            print(f"   {n_:52s} {100*v['d_ttft']:+.1f} [{100*v['ci_ttft'][0]:+.1f},{100*v['ci_ttft'][1]:+.1f}] dec {100*v['d_dec']:+.1f} good {100*v['d_goodput']:+.1f}")
        print("   by routing N6/P", {r: (round(100 * arms[f"N6|{r}"]["ttft"], 1), round(100 * arms[f"P|{r}"]["ttft"], 1)) for r in ROUTERS})
    (PR.HERE / "out_2026-12-16" / "DRIFT.json").write_text(json.dumps({"label": T.LABEL, "cells": out}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
