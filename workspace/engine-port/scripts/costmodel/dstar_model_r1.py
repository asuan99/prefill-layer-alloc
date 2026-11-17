#!/usr/bin/env python3
"""D* model r1 (2026-11-17): static-split capacity at a constant arrival rate, lockstep interval, soft constraints.

Status: proposal revision (user decision 2026-11-16: the cost model picks the best STATIC split per model; its output
is the per-split capacity at a constant arrival rate).  r0 (`dstar_model.py`, sealed by commit 113de504) is not
modified; the cost-term coefficients T1 / T2 / T2' / rho and S_pre are imported from it unchanged.

Contamination: r1 was written AFTER the r0 scoring (R Job) and after reading that Job's per-request token intervals.
Every comparison of r1 with CAP1 / CAP1-R / CAP2 / R data is a retrodiction.  Only a cell nobody has measured counts
as a prediction.

Changes against r0
  1. LOCKSTEP interval.  The public loop issues one decode step per prefill span (ANALYTIC_COST_FORMULAS.md section 8:
     iteration = max(T_dec * rho, T_span)).  A prefill of L tokens runs in n_sp(L) spans (layers per span =
     floor(budget / L), budget 65536, 56 layers), each T_span = S_pre(L; P) / n_sp(L).  During co-location the decode
     interval is
         I_co(B, L) = max(rho * T_dec(D, B, c), T_span(L; P))
     r0 used rho * T_dec only, and counted co-located TIME as lam * E[S_pre].
     Co-located time per arrival  tau(B) = E_L[n_sp * I_co],   f = min(1, lam * tau)
     Mean step  T_eff(B) = 1 / (lam * E[n_sp] + (1 - f) / T_solo(B))     (r0 used the time-weighted arithmetic mean)
     Decode occupancy  b = lam * E[R] * T_eff(b)   (fixed point, capped at cap)
  2. ITL as a pass share (r0 A6 was a hard rule on one batch value).  B ~ Poisson(b) truncated at cap, frozen over a
     request's life.  Share of a request's steps that exceed S_ITL:
         q(B) = 1                                        if T_solo(B) > S_ITL
              = lam * E_L[n_sp * 1{I_co(B, L) > S_ITL}] * T_eff(B)   otherwise
     A request passes iff at most 5% of its R steps exceed:  g(B) = E_R P(Poisson(q R) <= 0.05 R).
     A_ITL = E_B g(B).
  3. TTFT as a pass share (r0 A7 was q90 service + MEAN wait).  M/G/1 wait with the exponential tail approximation
     P(W > t) = u exp(-t u / W_mean), u = lam E[S_pre]:   A_TTFT = E_L[1 - P(W > S_TTFT - S_pre(L))].
  4. Capacity.  lam_cap(D) = largest lam with A_ITL * A_TTFT >= 0.90 (CAP_ATTAIN, ph_spec.py) and
     lam * (E[R] T_eff + E[S_pre] + W_mean) <= cap, found by bisection (feasibility assumed monotone in lam).
     D* = argmax_D lam_cap(D).
  Dropped: the alternating LO/HI trace prediction (r0 `eval_prediction`) -- it belonged to the dynamic-policy cell.

Still open (not changed): A4 no batch amortisation of prefill; A8 rho is a D- and b-independent band; ITL and TTFT
events independent; one extra slow step per arrival seen in the R Job (1.4 at D16 against 1.0 here) is not modelled.

Usage: python3 dstar_model_r1.py --summary <workload_summary.json> --out <result.json>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analytic_terms as at  # noqa: E402
import dstar_model as r0  # noqa: E402

VERSION = "dstar-model proposal r1 (2026-11-17)"
ATTAIN = 0.90
ITL_SHARE = 0.05
BUDGET = 65536
_ARCH = at.nano9b_v2()
N_LAYERS = _ARCH.n_A + _ARCH.n_M + _ARCH.n_F
L_SUB_N = 120
R_SUB_N = 120


def n_spans(L):
    per = max(1, min(N_LAYERS, BUDGET // max(1, L)))
    return math.ceil(N_LAYERS / per)


def _sub(xs, n):
    xs = sorted(xs)
    if len(xs) <= n:
        return xs
    step = len(xs) / n
    return [xs[int((i + 0.5) * step)] for i in range(n)]


def _pois_pmf_trunc(mu, cap):
    if mu <= 0:
        return [1.0] + [0.0] * cap
    p = [math.exp(-mu + k * math.log(mu) - math.lgamma(k + 1)) for k in range(cap + 1)]
    p[cap] += max(0.0, 1.0 - sum(p))
    return p


def prep(wl, D, slo=None):
    """Per-(workload, D) tables: span count and span time of each sampled prompt length, S_pre moments."""
    Ls = wl["Ls_sub"]
    spre = [r0.s_pre(L, D) for L in Ls]                         # ms
    nsp = [n_spans(L) for L in Ls]
    return {"spre": spre, "nsp": nsp, "tspan": [s / n for s, n in zip(spre, nsp)],
            "E_nsp": statistics.fmean(nsp), "mom": r0.moments(wl["Ls"], D)}


def step_state(lam, D, wl, rho, pp, B):
    c = wl["ctx_decode"]
    solo = r0.t_dec("108u", B, c)
    co = rho * r0.t_dec(D, B, c)
    s_itl = wl["slo"]["itl_ms"]
    tau = bad = 0.0
    for n, ts in zip(pp["nsp"], pp["tspan"]):
        i_co = co if co > ts else ts
        tau += n * i_co
        if i_co > s_itl:
            bad += n
    k = len(pp["nsp"])
    tau, bad = tau / k / 1e3, bad / k                             # s per arrival, bad intervals per arrival
    f = min(1.0, lam * tau)
    if f < 1.0:
        t_eff = 1e3 / (lam * pp["E_nsp"] + (1 - f) * 1e3 / solo)
        q = 1.0 if solo > s_itl else min(1.0, lam * bad * t_eff / 1e3)
    else:
        t_eff = tau * 1e3 / pp["E_nsp"]
        q = 1.0 if solo > s_itl else bad / pp["E_nsp"]
    return {"solo": solo, "co": co, "f": f, "T_eff_ms": t_eff, "q": q}


def attain(lam, D, wl, rho, pp):
    b = 0.0
    t_eff = r0.t_dec("108u", 1, wl["ctx_decode"])
    for _ in range(80):
        b = min(float(r0.CAP), 0.5 * b + 0.5 * lam * wl["ER"] * t_eff / 1e3)
        t_eff = step_state(lam, D, wl, rho, pp, max(b, 1.0))["T_eff_ms"]
    a_itl = 0.0
    for B, pB in enumerate(_pois_pmf_trunc(b, r0.CAP)):
        if pB < 1e-7:
            continue
        q = step_state(lam, D, wl, rho, pp, max(B, 1))["q"]
        if q <= 0:
            g = 1.0
        elif q >= 1:
            g = 0.0
        else:
            g = statistics.fmean(r0._poisson_cdf(math.floor(ITL_SHARE * R), q * R) for R in wl["Rs_sub"])
        a_itl += pB * g
    mom = pp["mom"]
    util = lam * mom["ES"]
    if util >= 1:
        a_ttft, w_mean, slots = 0.0, math.inf, math.inf
    else:
        w_mean = lam * mom["ES2"] / (2 * (1 - util))
        acc = 0.0
        for s in pp["spre"]:
            slack = (wl["slo"]["ttft_ms"] - s) / 1e3
            if slack > 0:
                acc += 1.0 - (util * math.exp(-slack * util / w_mean) if w_mean > 0 else 0.0)
        a_ttft = acc / len(pp["spre"])
        slots = lam * (wl["ER"] * t_eff / 1e3 + mom["ES"] + w_mean)
    mid = step_state(lam, D, wl, rho, pp, max(b, 1.0))
    return {"lam": lam, "b": b, "f": mid["f"], "T_eff_ms": t_eff, "co_ms": mid["co"], "solo_ms": mid["solo"],
            "q_at_b": mid["q"], "A_ITL": a_itl, "A_TTFT": a_ttft, "A": a_itl * a_ttft, "slots": slots,
            "ok": a_itl * a_ttft >= ATTAIN and slots <= r0.CAP}


def lam_cap(D, wl, rho, pp, lam_max=20.0, tol=0.002):
    lo, hi = 0.0, lam_max
    if attain(lam_max, D, wl, rho, pp)["ok"]:
        return {"lam_cap": lam_max, "binding": ["none<=lam_max"], "at_cap": None, "first_fail": None}
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if attain(mid, D, wl, rho, pp)["ok"]:
            lo = mid
        else:
            hi = mid
    fail = attain(hi, D, wl, rho, pp)
    bind = []
    if fail["slots"] > r0.CAP:
        bind.append("SLOT")
    if fail["A"] < ATTAIN:
        bind.append("ITL" if fail["A_ITL"] < fail["A_TTFT"] else "TTFT")
    return {"lam_cap": lo, "binding": bind, "at_cap": attain(lo, D, wl, rho, pp) if lo > 0 else None, "first_fail": fail}


def workload(summary, name, slo=None, Ls=None, Rs=None):
    wl = r0.workload(summary, name) if name in summary else {}
    if slo:
        wl["slo"] = slo
    if Ls is not None:
        wl["Ls"] = list(Ls)
    if Rs is None:
        Rs = summary[name].get("out_sample") or [round(summary[name]["out_mean"])]
    else:
        wl["ER"] = statistics.fmean(Rs)
        wl["ctx_decode"] = statistics.fmean(wl["Ls"]) + wl["ER"] / 2
    wl["Ls_sub"] = _sub(wl["Ls"], L_SUB_N)
    wl["Rs_sub"] = _sub(Rs, R_SUB_N)
    return wl


def run_workload(wl):
    per = {}
    for D in r0.D_GRID:
        pp = prep(wl, D)
        per[D] = {str(rho): lam_cap(D, wl, rho, pp) for rho in r0.RHO}
    caps = {D: per[D][str(r0.RHO[1])]["lam_cap"] for D in r0.D_GRID}
    best = max(caps.values())
    return {"ER": wl["ER"], "ctx_decode": wl["ctx_decode"], "slo": wl["slo"], "per_D": per, "lam_cap_rho_mid": caps,
            "D_star_rho_mid": max(r0.D_GRID, key=lambda d: (caps[d], -d)),
            "within_3pct_of_best": [D for D in r0.D_GRID if best > 0 and caps[D] >= 0.97 * best]}


def run(summary, names=("W1", "W3")):
    return {"version": VERSION, "r0": r0.VERSION, "attain": ATTAIN, "rho": r0.RHO, "cap": r0.CAP, "budget": BUDGET,
            "n_layers": N_LAYERS, "workloads": {n: run_workload(workload(summary, n)) for n in names}}


def show(res):
    print(res["version"])
    for name, w in res["workloads"].items():
        print(f"{name}: E[R]={w['ER']:.0f} ctx={w['ctx_decode']:.0f} D*={w['D_star_rho_mid']} "
              f"within 3% of best={w['within_3pct_of_best']}")
        for D in r0.D_GRID:
            pr = w["per_D"][D]
            caps = " / ".join(f"{pr[str(rh)]['lam_cap']:.3f}" for rh in r0.RHO)
            print(f"  D{D:<3} lam_cap(rho {'/'.join(str(x) for x in r0.RHO)}) = {caps}  "
                  f"binding={pr[str(r0.RHO[1])]['binding']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(json.load(open(a.summary)))
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    show(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
