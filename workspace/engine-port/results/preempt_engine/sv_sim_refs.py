#!/usr/bin/env python3
"""Matched simulator references for the four registered serving windows (k = 0, 8, 16, 24), all four arms, per window and pooled, plus the simulator P - N6 delta.
CPU 재분석 · 미감사 · [유도] · 서빙 이득이 아니며 인용 불가.  DESCRIPTIVE reference for PREREG_SERVE section 8; it never enters a label.

Imports the re-tune code (results/preempt_sim/posthoc_engine_retune.py: sim / pooled) and the arm specs the re-tune selected (out_2026-12-15/RETUNE_engine_main.json "stars"); edits no ps_* file.
Needs the Job 3 raw tree (PS_RAW_ROOT, default main checkout preempt_runs) and the trace (PS_TRACE) like every ps_* script.
  sv_sim_refs.py [--out SV_SIM_REFS_2026-12-15.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
SIM = HERE.parent / "preempt_sim"
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(HERE))
import posthoc_engine_retune as PR  # noqa: E402
import ps_engine as E  # noqa: E402
import ps_metrics as M  # noqa: E402
import ps_run as PSR  # noqa: E402
import sv_spec as V  # noqa: E402

RETUNE = SIM / "out_2026-12-15" / "RETUNE_engine_main.json"
ARM_OF_STAR = {"F0": "F0", "N3": "N3", "N6": "N6", "P": "P*"}


def sim_with_outcomes(spec: dict, k: int):
    """PR.sim(spec, k) plus the simulated request outcomes (captured by wrapping Engine.outcomes for the call only; no ps_* / re-tune file is edited): goodput = TTFT ok AND per-request ITL p95 <= TPOT."""
    cap = []
    orig = E.Engine.outcomes

    def hook(self, reqs, *a, **kw):
        out = orig(self, reqs, *a, **kw)
        cap.append(out)
        return out
    E.Engine.outcomes = hook
    try:
        r = PR.sim(spec, k)
    finally:
        E.Engine.outcomes = orig
    outs = cap[-1]
    tpot = PR.COND["tpot_mult"] * PSR.idle_step()
    fl, tmin, kk = PSR.floor_fn(), PSR.CFG["slo"]["t_min_s"], PR.COND["k"]
    good = M.attainment(outs, kk, fl, tmin, tpot, "itl")
    r["ok_goodput"] = round(good["all"] * len(outs))
    r["class_ok_goodput"] = {c: round((good["class"][c] or 0) * good["class_n"][c]) for c in M.CLASS_NAMES}
    return r


def build() -> dict:
    ret = json.loads(RETUNE.read_text())
    specs = {arm: json.loads(ret["stars"][ARM_OF_STAR[arm]]) for arm in V.ARMS}
    out = {"label": "CPU 재분석·미감사·[유도]·서빙 이득 아님·인용 불가 (descriptive reference, never a label input)", "retune_json": str(RETUNE.relative_to(HERE.parents[1])),
           "retune_sha256": hashlib.sha256(RETUNE.read_bytes()).hexdigest(), "specs": specs, "windows": list(V.WINDOWS), "rate": V.RATE, "per_window": {}, "pooled": {}}
    pw = {arm: {} for arm in V.ARMS}
    for k in V.WINDOWS:
        row = {}
        for arm in V.ARMS:
            r = sim_with_outcomes(specs[arm], k)
            pw[arm][k] = r
            row[arm] = {"n": r["n"], "ok_ttft": r["ok_ttft"], "ttft_attain": r["ok_ttft"] / r["n"], "ok_dec": r["ok_dec"], "dec_attain": r["ok_dec"] / r["n"], "ok_joint": r["ok"], "ok_goodput": r["ok_goodput"], "goodput_attain": r["ok_goodput"] / r["n"],
                        "class_n": r["class_n"], "class_ok_ttft": r["class_ok_ttft"], "class_ok_dec": r["class_ok_dec"], "class_ok_joint": r["class_ok"], "class_ok_goodput": r["class_ok_goodput"]}
        row["delta_P_minus_N6_ttft_pp"] = 100 * (row["P"]["ttft_attain"] - row["N6"]["ttft_attain"])
        row["delta_P_minus_N6_dec_pp"] = 100 * (row["P"]["dec_attain"] - row["N6"]["dec_attain"])
        out["per_window"][str(k)] = row
    for arm in V.ARMS:
        n = sum(pw[arm][k]["n"] for k in V.WINDOWS)
        out["pooled"][arm] = {"n": n, "ttft_attain": sum(pw[arm][k]["ok_ttft"] for k in V.WINDOWS) / n, "dec_attain": sum(pw[arm][k]["ok_dec"] for k in V.WINDOWS) / n,
                              "joint_attain": sum(pw[arm][k]["ok"] for k in V.WINDOWS) / n, "goodput_attain": sum(pw[arm][k]["ok_goodput"] for k in V.WINDOWS) / n}
    out["pooled"]["delta_P_minus_N6_ttft_pp"] = 100 * (out["pooled"]["P"]["ttft_attain"] - out["pooled"]["N6"]["ttft_attain"])
    out["pooled"]["delta_P_minus_N6_dec_pp"] = 100 * (out["pooled"]["P"]["dec_attain"] - out["pooled"]["N6"]["dec_attain"])
    out["pooled"]["delta_P_minus_N6_joint_pp"] = 100 * (out["pooled"]["P"]["joint_attain"] - out["pooled"]["N6"]["joint_attain"])
    out["pooled"]["delta_P_minus_N6_goodput_pp"] = 100 * (out["pooled"]["P"]["goodput_attain"] - out["pooled"]["N6"]["goodput_attain"])
    out["pooled"]["mean_window_delta_ttft_pp"] = sum(out["per_window"][str(k)]["delta_P_minus_N6_ttft_pp"] for k in V.WINDOWS) / len(V.WINDOWS)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "SV_SIM_REFS_2026-12-15.json"))
    a = ap.parse_args(argv)
    res = build()
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"pooled": res["pooled"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
