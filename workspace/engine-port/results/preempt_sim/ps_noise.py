#!/usr/bin/env python3
"""Step A-2 pre-gate: boot-to-boot per-request noise of the measured data (same arrivals, b0 vs b1) + measured SLO-column degeneracy check.
CPU 재분석·미감사·인용 불가.  Output: out_<date>/noise_b0_b1.json.  This is NOT the gate target; it sets the noise level the tolerances are based on."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_load as LD  # noqa: E402
import ps_metrics as M  # noqa: E402

CFG = json.loads((HERE / "ps_config.json").read_text())


def censor(c):
    m = c["meta"]
    return m["cell_s"] + m["drain_s"]


def main(out_dir: Path):
    j3 = LD.load_job3(with_trace=False, with_log=False)
    j2 = LD.load_job2(with_trace=False, with_log=False)
    floor = M.floor_from_idle([LD.idle(LD.JOB3, b) for b in LD.JOB3_BOOTS])
    step = [s for b in LD.JOB3_BOOTS for v in LD.idle(LD.JOB3, b).values() for s in v["step_s"]]
    step_med = M.percentile(step, 50)
    res = {"label": "CPU 재분석·미감사·인용 불가", "floor_points_s": dict(zip(floor.L, floor.T)), "idle_step_median_s": step_med, "noise": {}, "measured_attain": {}}
    for c in LD.JOB3_CELLS:
        a, b = j3[("PF_n_on_b0", c)], j3[("PF_n_on_b1", c)]
        res["noise"][c] = M.paired(a["requests"], b["requests"], censor(a), censor(b))
    sl = CFG["slo"]
    tpots = {f"{m}x": m * step_med for m in sl["tpot_mult"]}
    cells = {f"job3/{b}/{c}": j3[(b, c)] for b in LD.JOB3_BOOTS for c in LD.JOB3_CELLS}
    cells.update({f"job2/{c}": v for c, v in j2.items()})
    for name, cell in cells.items():
        r = cell["requests"]
        row = {"rate": cell["meta"]["rate"], "n": len(r), "ttft": M.pctl([M.ttft(q, censor(cell)) for q in r])}
        for k in sl["k"]:
            row[f"k{k}_ttft"] = M.attainment(r, k, floor, sl["t_min_s"], censor_at=censor(cell))
            for tn, tp in tpots.items():
                row[f"k{k}_cum_{tn}"] = M.attainment(r, k, floor, sl["t_min_s"], tp, "cum", censor(cell))["all"]
                row[f"k{k}_itl_{tn}"] = M.attainment(r, k, floor, sl["t_min_s"], tp, "itl", censor(cell))["all"]
        for tn, tp in tpots.items():                                   # decode columns alone (TTFT ignored): how degenerate is the decode side
            row[f"decode_only_cum_{tn}"] = sum(M.cumulative_ok(q, tp) for q in r) / len(r)
            row[f"decode_only_itl_{tn}"] = sum((M.itl_p95(q) or 0) <= tp for q in r) / len(r)
            row[f"cum_late_frac_median_{tn}"] = M.percentile([M.cumulative_late_frac(q, tp) for q in r], 50)
        row["itl_p95_req_median_s"] = M.percentile([M.itl_p95(q) for q in r if M.itl_p95(q) is not None], 50)
        res["measured_attain"][name] = row
    res["tpot_s"] = tpots
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "noise_b0_b1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    r = main(HERE / ("out_" + (sys.argv[1] if len(sys.argv) > 1 else "2026-12-14")))
    print("floor", {k: round(v, 3) for k, v in r["floor_points_s"].items()}, "step", round(r["idle_step_median_s"], 5), "tpot", r["tpot_s"])
    for c, n in r["noise"].items():
        print(c, "n", n["n"], "absdiff med %.3f p90 %.3f relmed %.3f rho %.4f p95 %.2f/%.2f ratio %.3f" % (n["abs_diff_median_s"], n["abs_diff_p90_s"], n["rel_diff_median"], n["spearman"], n["p95_a"], n["p95_b"], n["p95_ratio"]),
              {k: (v["n"], round(v["p95_ratio"], 3)) for k, v in n["class"].items()})
    for name, row in r["measured_attain"].items():
        print(name, row["rate"], "ttft p50 %.2f p95 %.2f" % (row["ttft"]["p50"], row["ttft"]["p95"]),
              {k: round(row[f"k{k}_ttft"]["all"], 3) for k in (3, 5, 10)},
              "cum5", {k: round(row[f"k{k}_cum_3x"], 3) for k in (3, 5, 10)}, {k: round(row[f"k{k}_cum_5x"], 3) for k in (3, 5, 10)},
              "dec-only cum3x %.3f cum5x %.3f itl3x %.3f itl5x %.3f" % (row["decode_only_cum_3x"], row["decode_only_cum_5x"], row["decode_only_itl_3x"], row["decode_only_itl_5x"]),
              "itlp95 med %.4f" % row["itl_p95_req_median_s"])
