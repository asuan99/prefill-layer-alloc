#!/usr/bin/env python3
"""FCFS replay vs measured, and the calibration gate.  CPU 재분석·미감사·인용 불가.

  python3 ps_calib.py job2 <date>   -> fit-set check (Job 2 ladder, descriptive; the substrate may be revised on this set)
  python3 ps_calib.py job3 <date>   -> THE GATE (Job 3, run once after CALIB_RULE is committed; rules in CALIB_RULE_2026-12-14.txt)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_engine as E  # noqa: E402
import ps_load as LD  # noqa: E402
import ps_metrics as M  # noqa: E402

CFG = json.loads((HERE / "ps_config.json").read_text())


class _Ctr:
    pass


def simulate(cell: dict, coeffs: dict, cap_track=True) -> tuple:
    reqs = E.from_measured(cell["requests"])
    eng = E.Engine(coeffs)
    # cap-occupancy tracking: wrap decode cost to count iterations at the cap
    at_cap = [0, 0]
    orig = eng.decode_cost

    def dc(b, ctx):
        at_cap[0] += (b >= eng.cap)
        at_cap[1] += 1
        return orig(b, ctx)
    eng.decode_cost = dc
    eng.run(reqs)
    m = cell["meta"]
    out = eng.outcomes(reqs, censor_at=m["cell_s"] + m["drain_s"])
    st = dict(eng.stats)
    st["decode_at_cap_frac"] = at_cap[0] / at_cap[1] if at_cap[1] else 0.0
    return out, st


def measured_cap_frac(cell: dict) -> float:
    d = [r for r in cell.get("stats", []) if r["kind"] == "decode"]
    return sum(1 for r in d if r["running"] >= 58) / len(d) if d else 0.0


def obs_mean(cells: list) -> list:
    """Per-request measured outcome averaged over boots of the same arrivals (first_s mean; tok_t from the first boot, used only for degeneracy columns)."""
    if len(cells) == 1:
        return cells[0]["requests"]
    by = [{q["request_id"]: q for q in c["requests"]} for c in cells]
    out = []
    for q in cells[0]["requests"]:
        qs = [b[q["request_id"]] for b in by]
        if any(x.get("first_s") is None for x in qs):
            out.append(dict(q, first_s=None))
            continue
        out.append(dict(q, first_s=sum(x["first_s"] for x in qs) / len(qs), send_s=sum(x["send_s"] for x in qs) / len(qs)))
    return out


def compare(sim: list, obs: list, censor_at: float) -> dict:
    p = M.paired(sim, obs, censor_at, censor_at)
    p["completed_sim"] = sum(1 for q in sim if q["first_s"] is not None)
    p["completed_obs"] = sum(1 for q in obs if q.get("first_s") is not None)
    return p


def degeneracy(reqs: list, floor, step_med: float) -> dict:
    sl = CFG["slo"]
    out = {}
    for m in sl["tpot_mult"]:
        tp = m * step_med
        out[f"decode_only_cum_{m}x"] = sum(M.cumulative_ok(q, tp) for q in reqs) / len(reqs)
        out[f"decode_only_itl_{m}x"] = sum((M.itl_p95(q) or 0) <= tp for q in reqs) / len(reqs)
        for k in sl["k"]:
            out[f"k{k}_cum_{m}x"] = M.attainment(reqs, k, floor, sl["t_min_s"], tp, "cum")["all"]
            out[f"k{k}_itl_{m}x"] = M.attainment(reqs, k, floor, sl["t_min_s"], tp, "itl")["all"]
    for k in sl["k"]:
        out[f"k{k}_ttft"] = M.attainment(reqs, k, floor, sl["t_min_s"])["all"]
    return out


def run(which: str, date: str) -> dict:
    coeffs = json.loads((HERE / f"out_{date}" / "coeffs_job2.json").read_text())
    floor = M.floor_from_idle([LD.idle(LD.JOB3, b) for b in LD.JOB3_BOOTS])
    step = [s for b in LD.JOB3_BOOTS for v in LD.idle(LD.JOB3, b).values() for s in v["step_s"]]
    step_med = M.percentile(step, 50)
    res = {"label": "CPU 재분석·미감사·인용 불가", "set": which, "coeffs_from": "job2 (ps_fit.py)", "cells": {}}
    if which == "job2":
        groups = {c: [v] for c, v in LD.load_job2(with_trace=False).items()}
    else:
        j3 = LD.load_job3(with_trace=False)
        groups = {c: [j3[(b, c)] for b in LD.JOB3_BOOTS] for c in LD.JOB3_CELLS}
    for name, cells in groups.items():
        m = cells[0]["meta"]
        cen = m["cell_s"] + m["drain_s"]
        sim, st = simulate(cells[0], coeffs)
        obs = obs_mean(cells)
        cmp_ = compare(sim, obs, cen)
        st.pop("timeline", None)
        res["cells"][name] = {"rate": m["rate"], "n": len(obs), "cmp": cmp_, "engine_stats": st,
                              "cap_frac_obs": sum(measured_cap_frac(c) for c in cells) / len(cells), "cap_frac_sim": st["decode_at_cap_frac"],
                              "degeneracy_sim": degeneracy(sim, floor, step_med), "degeneracy_obs": degeneracy(cells[0]["requests"], floor, step_med)}
    out = HERE / f"out_{date}" / f"calib_{which}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def show(res):
    for name, c in res["cells"].items():
        p = c["cmp"]
        print(f"{name:12s} rate {c['rate']:.4f} n {c['n']:3d} | p95 sim {p['p95_a']:7.2f} obs {p['p95_b']:7.2f} ratio {p['p95_ratio']:.3f} | p50 {p['p50_a']:6.2f}/{p['p50_b']:6.2f}"
              f" | req |d| med {p['abs_diff_median_s']:.3f}s rel {p['rel_diff_median']:.3f} rho {p['spearman']:.3f} | cap sim {c['cap_frac_sim']:.2f} obs {c['cap_frac_obs']:.2f}"
              f" | done {p['completed_sim']}/{p['completed_obs']} | NOTOK {c['engine_stats']['no_token_blocks']} retr {c['engine_stats']['retractions']}")
        print("             class p95 ratio", {k: (v["n"], round(v["p95_ratio"], 3)) for k, v in p["class"].items()})


if __name__ == "__main__":
    which = sys.argv[1]
    date = sys.argv[2] if len(sys.argv) > 2 else "2026-12-14"
    if which == "job3" and not (HERE / "CALIB_RULE_2026-12-14.txt").exists():
        sys.exit("refuse: the gate rule file is not written yet")
    show(run(which, date))
