#!/usr/bin/env python3
"""Sensitivity tables requested by the claims audit of the D* r1 hold-out Job (2026-11-18).  CPU only, post hoc.

NOT the sealed analyzer; the registered HIT/MISS values stay those of `holdout_result.json`.  Recomputed from the raw
segment files: (1) ITL threshold 55 / 57 / 60 / 63 ms -> brackets and first-fail reason, (2) first / second half of
each cell's arrivals, (3) per-seed paired sign between splits (same arrival sequence), (4) 4-seed t interval (df 3) of
the attainment at the boundary rungs, (5) per-request ITL p95 at saturation.

  python3 audit_sensitivity.py   -> audit_sensitivity.json
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import extra_analysis as ea

HERE = Path(__file__).resolve().parent
T975_DF3 = 3.182446
LADDER = {16: ea.RUNGS[0:6], 24: ea.RUNGS[3:9]}
for _d in (34, 44, 64):
    LADDER[_d] = ea.RUNGS[3:10]


def judge(r, last, itl_ms=60.0, drain=ea.DRAIN_S):
    """(good, reason): same rule and reason order as extra_analysis.classify, ITL threshold variable."""
    if r.get("error"):
        return False, "ERROR"
    if r.get("completion_s") is not None and r["completion_s"] > last + drain:
        return False, "DRAIN"
    itl = r.get("token_itl_ms") or []
    bad = bool(itl) and ea.pct(itl, .95) > itl_ms
    if r.get("ttft_ms") is None or r["ttft_ms"] > ea.TTFT_MS:
        return False, ("TTFT_ITL" if bad else "TTFT")
    if bad:
        return False, "ITL"
    return True, None


def variant(cells, itl_ms=60.0, half=None, seeds=ea.SEEDS):
    out = {}
    for D, ladder in LADDER.items():
        att, why, per_seed = {}, {}, {}
        for rate in ladder:
            g = n = 0
            cnt = {}
            ps = {}
            for c in cells.values():
                if c["D"] != D or abs(c["rate"] - rate) > 1e-6 or c["seed"] not in seeds:
                    continue
                last = max(q["scheduled_arrival_s"] for q in c["seg"])
                sg = sn = 0
                for q in c["seg"]:
                    if half == "first" and q["scheduled_arrival_s"] > last / 2:
                        continue
                    if half == "second" and q["scheduled_arrival_s"] <= last / 2:
                        continue
                    ok, reason = judge(q, last, itl_ms)
                    sn += 1
                    sg += ok
                    if not ok:
                        cnt[reason] = cnt.get(reason, 0) + 1
                ps[c["seed"]] = sg / sn
                g += sg
                n += sn
            att[rate], why[rate], per_seed[rate] = g / n, cnt, ps
        lo = None
        fail = None
        for rate in ladder:
            if att[rate] < ea.ATTAIN:
                fail = rate
                break
            lo = rate
        ff = why.get(fail, {})
        itl_n = ff.get("ITL", 0)
        ttft_n = ff.get("TTFT", 0) + ff.get("TTFT_ITL", 0) + ff.get("DRAIN", 0)
        out[D] = {"k_lo": ea.RUNGS.index(lo) if lo is not None else None, "bracket": [lo, fail],
                  "first_fail_counts": {"ITL": itl_n, "TTFT_or_DRAIN": ttft_n},
                  "first_fail_main": "ITL" if itl_n > ttft_n else "TTFT" if ttft_n > itl_n else "TIE",
                  "attainment": {str(k): v for k, v in att.items()},
                  "attainment_per_seed": {str(k): v for k, v in per_seed.items()}}
    k = {D: out[D]["k_lo"] for D in out}
    best_other = max(k[d] for d in (16, 24, 44, 64))
    out["H-2 r1 (D64 strictly below D34)"] = "HIT" if k[64] < k[34] else "MISS"
    out["H-4"] = "HIT" if k[16] < k[24] < k[34] else "MISS"
    out["H-5"] = "HIT" if k[34] >= best_other - 1 else "MISS"
    out["H-5 gap (best other - D34, rungs)"] = best_other - k[34]
    return out


def main():
    cells = ea.load_cells()
    res = {"note": "post hoc sensitivity; registered values are holdout_result.json", "variants": {}}
    res["variants"]["registered (ITL 60 ms, whole cell)"] = variant(cells)
    res["variants"]["first half of arrivals"] = variant(cells, half="first")
    res["variants"]["second half of arrivals"] = variant(cells, half="second")
    for ms in (63.0, 57.0, 55.0):
        res["variants"][f"ITL threshold {ms:.0f} ms"] = variant(cells, itl_ms=ms)

    base = res["variants"]["registered (ITL 60 ms, whole cell)"]
    # paired sign per seed (same arrival sequence in every split)
    pairs = {}
    for a, b in ((64, 34), (44, 34), (64, 44), (34, 24)):
        for rate in sorted(set(LADDER[a]) & set(LADDER[b])):
            pa, pb = base[a]["attainment_per_seed"][str(rate)], base[b]["attainment_per_seed"][str(rate)]
            d = {s: pa[s] - pb[s] for s in ea.SEEDS}
            pairs[f"D{a} - D{b} @ {rate}"] = {"gt": sum(v > 0 for v in d.values()), "eq": sum(v == 0 for v in d.values()),
                                              "lt": sum(v < 0 for v in d.values()), "diff_per_seed": d}
    res["paired_sign_per_seed"] = pairs

    # t interval over the 4 seed attainments at the two rungs around each bracket
    ci = {}
    for D in LADDER:
        for rate in base[D]["bracket"]:
            v = list(base[D]["attainment_per_seed"][str(rate)].values())
            m, sd = statistics.fmean(v), statistics.stdev(v)
            hw = T975_DF3 * sd / len(v) ** 0.5
            ci[f"D{D} @ {rate}"] = {"pooled": base[D]["attainment"][str(rate)], "seed_mean": m, "seed_sd": sd,
                                    "t95_halfwidth": hw, "includes_0.90": m - hw <= ea.ATTAIN <= m + hw}
    res["seed_t_interval_boundary_rungs"] = ci

    # per-request ITL p95 at saturation
    sat = {}
    for D in (34, 44, 64):
        for rate in (4.788, 6.3322):
            v = [ea.pct(q["token_itl_ms"], .95) for c in cells.values()
                 if c["D"] == D and abs(c["rate"] - rate) < 1e-6 for q in c["seg"] if q.get("token_itl_ms")]
            sat[f"D{D} @ {rate}"] = {"n": len(v), "median_ms": statistics.median(v),
                                     "n_over_60": sum(x > 60 for x in v), "n_over_57": sum(x > 57 for x in v),
                                     "n_over_55": sum(x > 55 for x in v)}
    res["per_request_itl_p95"] = sat
    (HERE / "audit_sensitivity.json").write_text(json.dumps(res, indent=1))
    for name, v in res["variants"].items():
        print(name, {D: (v[D]["k_lo"], v[D]["first_fail_main"], v[D]["first_fail_counts"]) for D in LADDER},
              v["H-2 r1 (D64 strictly below D34)"], v["H-5"], v["H-5 gap (best other - D34, rungs)"])
    for k, v in pairs.items():
        print(k, v["gt"], v["eq"], v["lt"])
    for k, v in ci.items():
        print(k, round(v["pooled"], 3), round(v["seed_mean"], 3), "+-", round(v["t95_halfwidth"], 3), v["includes_0.90"])
    for k, v in sat.items():
        print(k, v)


if __name__ == "__main__":
    main()
