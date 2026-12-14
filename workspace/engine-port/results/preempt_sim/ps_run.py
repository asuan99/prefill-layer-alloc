#!/usr/bin/env python3
"""Policy-comparison runner (PREREG sec 3, 6, 7).  CPU 재분석·미감사·인용 불가.

spec = {"arm": "F0|N1|N2|N3|N4|N5|Pb|Pc|O", "mixed": bool, "tau": s, "theta_p": s, "theta_d": s, "disp": "pause|evict"}
cond = {"rate": req/s, "k": TTFT multiple, "tpot_mult": 3|5, "recompute": "on|mid|off", "n_win": 32}
"""
from __future__ import annotations

import json
import math
import os
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_engine as E  # noqa: E402
import ps_load as LD  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_policy as P  # noqa: E402
import ps_views as V  # noqa: E402

DATE = "2026-12-14"
CFG = json.loads((HERE / "ps_config.json").read_text())
COEFFS = json.loads((HERE / f"out_{DATE}" / "coeffs_job2.json").read_text())


@lru_cache(maxsize=None)
def floor_fn():
    return M.floor_from_idle([LD.idle(LD.JOB3, b) for b in LD.JOB3_BOOTS])


@lru_cache(maxsize=None)
def idle_step():
    return M.percentile([s for b in LD.JOB3_BOOTS for v in LD.idle(LD.JOB3, b).values() for s in v["step_s"]], 50)


@lru_cache(maxsize=None)
def window(rate: float, k: int, n_win: int):
    os.environ["PS_N_WIN"] = str(n_win)
    import ps_windows as W
    W.N_WIN = n_win
    w = W.window(k, rate)
    return tuple((q["request_id"], q["arrival_s"], q["input_len"], q["output_len"]) for q in w["requests"])


def split_of(k: int) -> str:
    return "eval" if k % 2 == 0 else "tune"


def make_policy(spec: dict, tpot: float):
    pol = _make_policy(spec, tpot)
    pol.c0 = COEFFS["prefill"]["c0_s"]                 # audit r1 MINOR 2
    pol.qkey = spec.get("order", "sjf" if spec["arm"] == "N1t" else "slack")
    return pol


def _make_policy(spec: dict, tpot: float):
    p = COEFFS["prefill"]
    arm = spec["arm"]
    mixed = spec.get("mixed", P.MIXED_DEFAULT.get(arm, False))
    if arm in ("F0", "N4"):
        return P.FCFS(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed)
    if arm == "N1":
        return P.SJF(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed)
    if arm == "N2":
        return P.EDF(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed)
    if arm in ("N3", "N5", "N1t"):
        return P.SlackSort(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed, spec.get("tau", math.inf))
    if arm == "Pb":
        return P.PausePrefill(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed, spec.get("tau", math.inf), spec["theta_p"])
    if arm == "Pc":
        return P.DecodeSacrifice(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed, spec.get("tau", math.inf), spec["theta_p"], spec["theta_d"], spec["disp"])
    if arm == "N6":
        return P.DecodeGate(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed, spec.get("tau", math.inf), spec["theta_g"])
    if arm == "Pd":
        return P.DecodePreempt(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed, spec.get("tau", math.inf), spec.get("theta_p", -math.inf), spec["theta_g"])
    if arm == "O":
        return P.Oracle(p["b1_s_per_tok"], p["b2_s_per_tok2"], tpot, mixed, idle_step())
    raise ValueError(arm)


def simulate(spec: dict, cond: dict, win: int, instances: int = 1, router_edge: int = 16384) -> dict:
    """One window, one arm.  Returns per-window summary (primary metric overall + class, TTFT-only, disposition stats)."""
    rate, k, tm = cond["rate"], cond["k"], cond["tpot_mult"]
    tpot = tm * idle_step()
    fl = floor_fn()
    tmin = CFG["slo"]["t_min_s"]
    rows = window(rate * instances, win, cond.get("n_win", 32))
    reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in rows]
    for r in reqs:
        r.deadline_s = r.send_s + M.ttft_deadline(r.input_len, k, fl, tmin)
    groups = [reqs] if instances == 1 else [[r for r in reqs if r.input_len >= router_edge], [r for r in reqs if r.input_len < router_edge]]
    outs, stats = [], []
    for g in groups:
        if not g:
            continue
        pol = None if spec["arm"] == "F0" and not spec.get("mixed") else make_policy(spec, tpot)
        vf = V.make_view_factory(CFG["policy_view"]["max_tokens_const"], COEFFS["prefill"]["c0_s"], oracle=(spec["arm"] == "O"))
        eng = E.Engine(COEFFS, policy=pol, mixed=(pol.mixed if pol else False), recompute_mode=cond.get("recompute", "on"), view_fn=vf)
        eng.run(g)
        outs.extend(eng.outcomes(g))
        st = dict(eng.stats)
        st.pop("timeline", None)
        stats.append(st)
    prim = M.attainment(outs, k, fl, tmin, tpot, "cum")
    cn = prim["class_n"]
    tt = M.attainment(outs, k, fl, tmin)
    dec_ok = [M.cumulative_ok(q, tpot) for q in outs]
    res = {"win": win, "n": len(outs), "ok": round(prim["all"] * len(outs)), "class_ok": {c: round((prim["class"][c] or 0) * cn[c]) for c in M.CLASS_NAMES},
           "ok_ttft": round(tt["all"] * len(outs)), "class_ok_ttft": {c: round((tt["class"][c] or 0) * cn[c]) for c in M.CLASS_NAMES},
           "ok_dec": sum(dec_ok), "class_ok_dec": {c: sum(o for o, q in zip(dec_ok, outs) if M.length_class(q["input_len"]) == c) for c in M.CLASS_NAMES},
           "class_n": cn, "attain": prim["all"], "attain_ttft": tt["all"],
           "attain_itl": M.attainment(outs, k, fl, tmin, tpot, "itl")["all"], "ttft": M.pctl([M.ttft(q) for q in outs]),
           "disp": {key: sum(s.get(key, 0) for s in stats) for key in ("pause_p", "pause_p_for_decode", "pause_yield", "pause_parked", "pause_trivial", "pause_d", "evict",
                                                         "forced_resume", "recompute_iter_s", "stalled_by_recompute_s", "mixed_iters", "gated_iters")},
           "paused_s": sum(q["paused_s"] for q in outs), "recompute_s": sum(q["recompute_s"] for q in outs),
           "pause_dwell": M.pctl([q["paused_s"] for q in outs if q["n_pause_p"] or q["n_pause_d"]])}
    return res


def _job(a):
    spec, cond, win, inst = a
    return (json.dumps(spec, sort_keys=True), win, simulate(spec, cond, win, inst))


def run_many(specs: list, cond: dict, wins: list, instances: int = 1, procs: int = 8) -> dict:
    jobs = [(s, cond, w, instances) for s in specs for w in wins]
    out = {}
    with Pool(procs) as pool:
        for key, w, r in pool.imap_unordered(_job, jobs, chunksize=1):
            out.setdefault(key, {})[w] = r
    return out


def pooled(per_win: dict, which: str = "ok") -> dict:
    """which: 'ok' (TTFT ∧ cumulative), 'ok_ttft' (TTFT only), 'ok_dec' (decode-side cumulative only)."""
    cw = {"ok": "class_ok", "ok_ttft": "class_ok_ttft", "ok_dec": "class_ok_dec"}[which]
    n = sum(r["n"] for r in per_win.values())
    ok = sum(r[which] for r in per_win.values())
    cls = {c: (sum(r[cw][c] for r in per_win.values()), sum(r["class_n"][c] for r in per_win.values())) for c in M.CLASS_NAMES}
    return {"attain": ok / n if n else None, "n": n, "class": {c: (o / m if m else None) for c, (o, m) in cls.items()}, "class_n": {c: m for c, (o, m) in cls.items()}}
