#!/usr/bin/env python3
"""Per-window replay reference for the G6 replay-transfer check (harness audit r1 #5), CPU only, [유도] — not a serving gain, no new modelling.

Runs the SEALED baseline replay (preempt_sim/baseline_sim.py: arms_for("eval") specs, _job per window, kpark_sim.pooled) for the four G6 arms on the eight G6 windows
k = 0, 4, ..., 28 (all inside the replay's 16 even evaluation windows), no-error condition, the same per-window seed string "eval:<k>" as the registered evaluation run.
Check: the same code pooled over the 16 even windows must reproduce out_2026-12-19/BASELINE_eval_0.4394.json (joint / ttft) exactly, else the script refuses.
Output: analysis_g6_replay_ref.json (pooled 8-window "both" (= replay joint) and first-token %, per-window values, n per window).
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
SIM = HERE.parent / "preempt_sim"
sys.path.insert(0, str(SIM))
import baseline_sim as B  # noqa: E402
import kpark_sim as K  # noqa: E402
import posthoc_engine_retune as PR  # noqa: E402

ARM_NAME = {"F0": "FCFS", "N3": "SEDF", "FN": "SEDF+기한문", "FP1": "SEDF+기한문+경계정지1"}
G6_WINDOWS = (0, 4, 8, 12, 16, 20, 24, 28)
RATE = 0.4394
OUT = HERE / "analysis_g6_replay_ref.json"


def main():
    pick = json.loads(B.PICK_FILE.read_text())["pick"]
    specs = B.arms_for("eval", pick)
    wins = sorted(PR.EVAL)
    assert set(G6_WINDOWS) <= set(wins), (G6_WINDOWS, wins)
    jobs = [("eval", ARM_NAME[a], specs[ARM_NAME[a]], w, RATE) for a in ARM_NAME for w in wins]
    res = {}
    with Pool(min(20, os.cpu_count() or 1)) as p:
        for name, w, r in p.imap_unordered(B._job, jobs):
            if "crash" in r:
                sys.exit(f"replay crashed: {name} w{w}: {r['crash']}")
            res.setdefault(name, {})[w] = r
    ref = json.loads((SIM / "out_2026-12-19" / "BASELINE_eval_0.4394.json").read_text())["arms"]
    check = {}
    for a, nm in ARM_NAME.items():
        p16 = K.pooled(res[nm])
        check[a] = {"joint16": p16["joint"], "ttft16": p16["ttft"], "registered": [ref[nm]["joint"], ref[nm]["ttft"]]}
        if abs(p16["joint"] - ref[nm]["joint"]) > 1e-9 or abs(p16["ttft"] - ref[nm]["ttft"]) > 1e-9:
            sys.exit(f"refused: 16-window pooled {a} does not reproduce the registered evaluation ({check[a]})")
    out = {"label": "CPU [유도] replay reference, sealed baseline_sim code, no-error condition; descriptive only (G6 replay-transfer check), not a serving gain",
           "windows": list(G6_WINDOWS), "rate": RATE, "reproduces_16_window_eval": check, "arms": {}}
    for a, nm in ARM_NAME.items():
        sub = {w: res[nm][w] for w in G6_WINDOWS}
        p8 = K.pooled(sub)
        out["arms"][a] = {"replay_arm": nm, "both_pct": p8["joint"], "ttft_pct": p8["ttft"], "n": p8["n"],
                          "per_window": {str(w): {"n": sub[w]["n"], "both_pct": 100 * sub[w]["ok"] / sub[w]["n"], "ttft_pct": 100 * sub[w]["ok_ttft"] / sub[w]["n"]} for w in G6_WINDOWS}}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({a: (round(v["both_pct"], 2), round(v["ttft_pct"], 2), v["n"]) for a, v in out["arms"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
