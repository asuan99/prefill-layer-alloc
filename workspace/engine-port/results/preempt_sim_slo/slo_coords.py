#!/usr/bin/env python3
"""S3: TTFT threshold coordinates in seconds (reading aid only).  CPU 재분석·미감사·인용 불가.

Reads the sealed modules and outputs of ../preempt_sim without changing them.  No tuning and no new policy: the only replay is F0 (the calibrated FCFS path)
on the 16 evaluation windows, repeated because the sealed EVAL file has no per-class TTFT quantiles; every count is checked against EVAL_main.json.
Output: out_2026-12-16/S3_coords.json
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
SIM = HERE.parent / "preempt_sim"
sys.path.insert(0, str(SIM))
import ps_engine as E  # noqa: E402
import ps_load as LD  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_run as R  # noqa: E402

RATE, N_WIN, KS = 0.4394, 32, (3, 5, 10)
WINS = list(range(0, 32, 2))
TMIN = R.CFG["slo"]["t_min_s"]
OUT = HERE / "out_2026-12-16"


def replay_f0():
    ref = json.loads((SIM / "out_2026-12-14" / "EVAL_main.json").read_text())
    fl, outs = R.floor_fn(), []
    for w in WINS:
        reqs = [E.Req(request_id=i, send_s=a, input_len=L, output_len=o, max_new=o) for i, a, L, o in R.window(RATE, w, N_WIN)]
        eng = E.Engine(R.COEFFS)
        eng.run(reqs)
        o = eng.outcomes(reqs)
        pw = ref["per_window"]["F0"][str(w)]
        a = M.attainment(o, 5, fl, TMIN)
        p = M.pctl([M.ttft(q) for q in o])
        assert (len(o), round(a["all"] * len(o))) == (pw["n"], pw["ok_ttft"]), w
        assert all(abs(p[x] - pw["ttft"][x]) < 1e-9 for x in ("p50", "p95", "p99", "mean")), w
        outs += o
    a = M.attainment(outs, 5, fl, TMIN)
    s = ref["summary"]["F0"]["ttft"]
    assert a["class_n"] == s["class_n"] and all(abs(a["class"][c] - s["class"][c]) < 1e-9 for c in M.CLASS_NAMES)
    return outs


def main():
    fl = R.floor_fn()
    outs = replay_f0()
    lens = [q["input_len"] for q in outs]
    p50 = statistics.median(lens)
    s_k = {k: (k - 1) * fl(p50) for k in KS}
    cls = {c: M.pctl([M.ttft(q) for q in outs if M.length_class(q["input_len"]) == c]) for c in M.CLASS_NAMES}
    med = {c: statistics.median([x for x in lens if M.length_class(x) == c]) for c in M.CLASS_NAMES}
    rows = [(f"{c} 중앙값", med[c]) for c in M.CLASS_NAMES] + [(f"{n}k", n * 1024) for n in (4, 8, 16, 32, 64, 124)]
    table = []
    for name, L in rows:
        c = M.length_class(L)
        table.append({"row": name, "L": L, "class": c, "measured": L in fl.L, "floor_s": fl(L),
                      "mult_s": {k: M.ttft_deadline(L, k, fl, TMIN) for k in KS}, "mult_tmin_binds": {k: k * fl(L) < TMIN for k in KS},
                      "add_s": {k: max(TMIN, fl(L) + s_k[k]) for k in KS},
                      "mlperf405b_p99_s": 6.0, "bullet_arxiv_s": 0.0015 * L, "dynamollm_s": 2.0 if L <= 8192 else None, "mooncake_s": 30.0,
                      "fcfs_class_p50_s": cls[c]["p50"], "fcfs_class_p95_s": cls[c]["p95"]})
    res = {"label": "CPU 재분석·미감사·인용 불가", "rate": RATE, "windows": WINS, "n": len(outs), "L_p50": p50, "floor_L_p50_s": fl(p50), "s_k_s": s_k,
           "floor_points": dict(zip(fl.L, fl.T)), "class_n": {c: cls[c]["n"] for c in cls}, "f0_check": "16 windows equal to sealed EVAL_main.json F0", "table": table}
    OUT.mkdir(exist_ok=True)
    (OUT / "S3_coords.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    r = main()
    print(r["L_p50"], r["floor_L_p50_s"], r["s_k_s"], r["class_n"])
    for t in r["table"]:
        print(t["row"], t["L"], t["class"], "M" if t["measured"] else "i", "%.3f" % t["floor_s"], *["%.2f" % t["mult_s"][k] for k in KS], "|", *["%.2f" % t["add_s"][k] for k in KS],
              "| %.1f" % t["bullet_arxiv_s"], t["dynamollm_s"], "| %.2f %.2f" % (t["fcfs_class_p50_s"], t["fcfs_class_p95_s"]), t["mult_tmin_binds"])
