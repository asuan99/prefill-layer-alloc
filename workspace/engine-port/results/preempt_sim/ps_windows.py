#!/usr/bin/env python3
"""Evaluation windows for the policy comparison + FCFS baseline spread across windows (gate 3: baseline variance first).  CPU 재분석·미감사·인용 불가.

Windows: N_WIN (default 32) trace trace windows, start fraction k/N_WIN of the spread Mooncake trace, CELL_S 600 s at the target rate (pf_trace conventions:
same spread, same scale rule, same context exclusion).  k = 0 and k = N_WIN/2 are exactly the Job 3 seed-1 / seed-2 windows (start fractions 0.0 / 0.5; checked by trace hash).
Proposed split: tuning = odd k, evaluation = even k (includes the two calibrated windows).
Arrivals: trace arrival_s used as the send instant (no client lag).  Output: out_<date>/windows_fcfs_<rate>.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_engine as E  # noqa: E402
import ps_load as LD  # noqa: E402
import ps_metrics as M  # noqa: E402

LD.PT.S.WINDOW_START_FRAC  # noqa: B018  (exists)
N_WIN = int(os.environ.get("PS_N_WIN", "32"))
CFG = json.loads((HERE / "ps_config.json").read_text())


def window(k: int, rate: float) -> dict:
    rows, stats = LD.trace_rows()
    S = LD.PT.S
    old = dict(S.WINDOW_START_FRAC)
    try:
        S.WINDOW_START_FRAC[100 + k] = k / N_WIN
        w = LD.PT.select_window(rows, 100 + k, rate, stats)
    finally:
        S.WINDOW_START_FRAC.clear()
        S.WINDOW_START_FRAC.update(old)
    for q in w["requests"]:
        q["request_id"] = f"w{k}r{q['row']}"
    return w


def engine_reqs(w: dict) -> list:
    return [E.Req(request_id=q["request_id"], send_s=q["arrival_s"], input_len=q["input_len"], output_len=q["output_len"], max_new=q["output_len"]) for q in w["requests"]]


def main(rate: float, date: str) -> dict:
    coeffs = json.loads((HERE / f"out_{date}" / "coeffs_job2.json").read_text())
    floor = M.floor_from_idle([LD.idle(LD.JOB3, b) for b in LD.JOB3_BOOTS])
    step = M.percentile([s for b in LD.JOB3_BOOTS for v in LD.idle(LD.JOB3, b).values() for s in v["step_s"]], 50)
    sl = CFG["slo"]
    res = {"label": "CPU 재분석·미감사·인용 불가", "rate": rate, "n_win": N_WIN, "windows": {}}
    sig = lambda w: tuple((q["row"], q["arrival_s"], q["input_len"], q["output_len"]) for q in w["requests"])  # noqa: E731
    j3 = {s: sig(LD.rebuild_window(s, rate)) for s in (1, 2)}
    for k in range(N_WIN):
        w = window(k, rate)
        rq = engine_reqs(w)
        eng = E.Engine(coeffs)
        eng.run(rq)
        out = eng.outcomes(rq)
        row = {"n": len(out), "excluded": w["excluded"]["n"], "realized_rate": w["realized_rate"], "split": "eval" if k % 2 == 0 else "tune",
               "class_n": {c: sum(1 for q in out if M.length_class(q["input_len"]) == c) for c in M.CLASS_NAMES},
               "same_as_job3": "s1" if sig(w) == j3[1] else ("s2" if sig(w) == j3[2] else None)}
        for k_ in sl["k"]:
            for m in sl["tpot_mult"]:
                a = M.attainment(out, k_, floor, sl["t_min_s"], m * step, "cum")
                row[f"k{k_}_cum{m}x"] = a["all"]
                row[f"k{k_}_cum{m}x_class"] = a["class"]
            row[f"k{k_}_ttft"] = M.attainment(out, k_, floor, sl["t_min_s"])["all"]
        row["ttft_p95"] = M.pctl([M.ttft(q) for q in out])["p95"]
        res["windows"][k] = row
    (HERE / f"out_{date}" / f"windows_fcfs_{rate}_n{N_WIN}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def sd(v):
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


if __name__ == "__main__":
    rate = float(sys.argv[1]) if len(sys.argv) > 1 else 0.4394
    r = main(rate, sys.argv[2] if len(sys.argv) > 2 else "2026-12-14")
    W = r["windows"]
    for k, w in W.items():
        print(k, w["split"], w["same_as_job3"], "n", w["n"], "rate %.3f" % w["realized_rate"], w["class_n"], "k5cum5 %.3f k5ttft %.3f p95 %.1f" % (w["k5_cum5x"], w["k5_ttft"], w["ttft_p95"]))
    for sp in ("eval", "tune"):
        v = [w["k5_cum5x"] for w in W.values() if w["split"] == sp]
        cn = {c: sum(w["class_n"][c] for w in W.values() if w["split"] == sp) for c in M.CLASS_NAMES}
        print(sp, "k5 cum5x mean %.3f sd %.3f min %.3f max %.3f" % (sum(v) / len(v), sd(v), min(v), max(v)), "pooled class n", cn)
