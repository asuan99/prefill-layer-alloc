#!/usr/bin/env python3
"""Registered constants and the plan of the D* r1 hold-out Job (PREREG_DSTAR_R1_HOLDOUT rev1, NOT SEALED).

One Job: W1 (ShareGPT lengths, fixed output), 5 static non-sticky splits, a constant Poisson arrival rate per cell, a
per-split ladder 1.8 x 1.15^k, 4 seeds.  The boot / load generator / cell execution are the sealed policy harness
(`../cap_char/policy_harness`, imported, never modified); this file only builds a plan that `ph_runner.run_boot` accepts.

Path rule: job_entry.sh swaps workspace/engine-port/results for a volume symlink, so paths use os.path.abspath, never
Path.resolve(), and callers import through the path AS INVOKED (no `cd` before `python -c`; rc 16 incident 2026-11-16).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
PH_DIR = HERE.parent / "cap_char" / "policy_harness"
if str(PH_DIR) not in sys.path:
    sys.path.insert(0, str(PH_DIR))
import ph_spec as P  # noqa: E402  (sealed: D_GRID, static_arm, _boot, _rng, SLO constants, sha)

JOB = "HOLDW1"
KIND = "HOLD"
WORKLOAD = "W1"
D_GRID = P.D_GRID                                 # (16, 24, 34, 44, 64)
TTFT_MS = P.W1_TTFT_MS                            # 3000
ITL_MS = P.ITL_MS                                 # 60
ATTAIN = P.CAP_ATTAIN                             # 0.90

# ---- ladder (must equal reports/cost_model/dstar/r1/holdout_w1_predictions.json `ladder`; tested) ------------------
RMIN, FACTOR, N_RUNGS = 1.8, 1.15, 10
RUNGS = tuple(round(RMIN * FACTOR ** k, 4) for k in range(N_RUNGS))
RUNG_SLICE = {16: (0, 6), 24: (3, 9), 34: (3, 10), 44: (3, 10), 64: (3, 10)}     # [first, last) index into RUNGS
PREDICTIONS_SHA256 = "a9c3fa28d30a98200b47cec3f0825351e29124ae1275ebd204f29c2f9fe7b02b"   # commit 92c35729
PREDICTIONS_REL = "reports/cost_model/dstar/r1/holdout_w1_predictions.json"                # repo-relative

# ---- cells -------------------------------------------------------------------------------------------------------
SEEDS = (301, 302, 303, 304)                      # disjoint from EVAL 1-8, TUNE 101-102, CAP 201-202 (tested)
CELL_ARRIVAL_S = 150.0                            # n_requests = round(rate x 150)
DRAIN_RULE_S = 120.0                              # analysis rule: completion later than last arrival + 120 s = failed
CELL_WALL_EXTRA_S = 600.0                         # runner safety: a replay still open at last arrival + 600 s is cut
BOOT_ATTEMPTS = 2                                 # one retry per boot (transient fault / cut cell)
ERROR_INVALID_SHARE = 0.5                         # a cell with this share of errored requests is not a measurement (audit B3):
                                                  # runner: no record is kept and the boot restarts; analysis: cell INVALID
TTFT_CLIFF_BAND = 0.05                            # descriptive: share of requests with TTFT within +-5 % of the SLO (gate 6)
W1_LENGTHS_SHA256 = "f3bd82bc87826c9aa06d525c6296a7a3b0a503d14d18f86184d30c8100b92255"     # CAP1-R / CAP2 pool (r1 input)

# ---- time model (minutes; [derived], inputs are the r0/r1 capacities of the prediction file, not measurements) -----
BOOT_MIN = 8.0                                    # server start + 60 s warm-up + stop [proposal]
CELL_OVERHEAD_S = 10.0
TAIL_S = 30.0                                     # last admitted request's own life
MODEL_CAP_MIN = {16: 1.92, 24: 3.575, 34: 4.291, 44: 4.114, 64: 3.364}   # min(r0, r1) per split: longest drain
HARD_CAP_MIN = 660                                # time_model total (about 533 min) x 1.24


def rungs_of(D: int):
    a, b = RUNG_SLICE[D]
    return list(RUNGS[a:b])


def n_requests(rate: float) -> int:
    return int(round(rate * CELL_ARRIVAL_S))


def make_plan():
    """5 boots (one per split, order shuffled by the Job seed), each boot = its rungs x 4 seeds in shuffled order."""
    rng = P._rng(JOB)
    ds = list(D_GRID)
    rng.shuffle(ds)
    boots = []
    for i, D in enumerate(ds):
        cells = [{"run_id": f"{JOB}_D{D}_r{r}_s{s}", "kind": "cap", "workload": WORKLOAD, "rate": r, "seed": s,
                  "n_requests": n_requests(r)} for r in rungs_of(D) for s in SEEDS]
        rng.shuffle(cells)
        boots.append(P._boot(JOB, boots, P.static_arm(D), cells, i))
    return {"job": JOB, "kind": KIND, "workload": WORKLOAD, "rungs": list(RUNGS),
            "rungs_per_D": {str(D): rungs_of(D) for D in D_GRID}, "seeds": list(SEEDS),
            "cell_arrival_s": CELL_ARRIVAL_S, "boots": boots}


def plan_problems(plan: dict):
    out = list(P.plan_problems(plan))             # sealed generic checks (unique run ids, non-sticky static arms)
    if set(SEEDS) & (set(P.EVAL_SEEDS) | set(P.TUNE_SEEDS) | set(P.CAP_SEEDS)):
        out.append("hold-out seeds overlap an earlier campaign's seeds")
    if sorted(b["arm"]["D"] for b in plan["boots"]) != sorted(D_GRID):
        out.append("arm set != D grid (one boot per split)")
    for b in plan["boots"]:
        D = b["arm"]["D"]
        want = {(r, s) for r in rungs_of(D) for s in SEEDS}
        got = {(c["rate"], c["seed"]) for c in b["runs"]}
        if got != want or len(b["runs"]) != len(want):
            out.append(f"D{D}: cells != registered rungs x seeds")
        if any(c["kind"] != "cap" or c["workload"] != WORKLOAD or c["n_requests"] != n_requests(c["rate"]) for c in b["runs"]):
            out.append(f"D{D}: cell kind/workload/n_requests")
    if any(abs(r / RUNGS[0] - FACTOR ** k) > 1e-3 for k, r in enumerate(RUNGS)):
        out.append("ladder is not rmin x 1.15^k")
    return out


def time_model():
    """Wall-clock estimate per boot and for the Job.  Drain of an overloaded cell = backlog / modelled capacity."""
    per = {}
    for D in D_GRID:
        c = MODEL_CAP_MIN[D]
        cells = 0.0
        for r in rungs_of(D):
            drain = TAIL_S + max(0.0, r - c) * CELL_ARRIVAL_S / c
            cells += len(SEEDS) * (CELL_ARRIVAL_S + drain + CELL_OVERHEAD_S)
        per[D] = {"cells": len(rungs_of(D)) * len(SEEDS), "cells_min": cells / 60.0, "boot_min": BOOT_MIN}
    total = sum(v["cells_min"] + v["boot_min"] for v in per.values())
    return {"per_D": per, "n_cells": sum(v["cells"] for v in per.values()), "total_min": total,
            "hard_cap_min": HARD_CAP_MIN, "margin": HARD_CAP_MIN / total,
            "gpu_busy_frac": sum(v["cells_min"] for v in per.values()) / total}


if __name__ == "__main__":
    import json
    plan = make_plan()
    print(json.dumps({"plan_sha": P.sha(plan), "problems": plan_problems(plan), "boots": len(plan["boots"]),
                      "cells": sum(len(b["runs"]) for b in plan["boots"]),
                      "requests": sum(c["n_requests"] for b in plan["boots"] for c in b["runs"]),
                      "time_model": time_model()}, indent=1))
