#!/usr/bin/env python3
"""Q7 redesign (C1c FP1 / C2a FN) forecast -- CPU, [유도], DRAFT.  Not a result; the GPU decides realization.

Why: G5 (pdmux-preempt-engine-180cd92-20261219160505) Q7 = INCONCLUSIVE(NOT_ENGAGED): in the flood cells (4 decoders + 12 x 1024 at +0.3 s) the
deadline gate never turned on inside a trial (min_slack 1.49-2.68 s > theta_g 0.14-1.01 s; VERDICT_costgate_result_r1_2026-12-20.md item 2).
Redesign candidate: replace the 12 short floods by ONE long request FL (several 8192 chunks) + short requests FS that arrive while FL is being
prefilled.  The gate formula is the engine's (src/multiplex/preempt_pb.py cost_block / cost_theta_g / cost_step), copied here as pure functions.

Inputs: config preempt_config_nano_costgate_2026-12-18.json (sealed); decoder slack when the long request arrives S0 = measured in G5 c1c / c2a
(first cost record of each trial: 2.44-2.67 s; c1c 2.56 / 2.67 / 2.44-ish, c2a 2.61 / 2.62) -- read from the raw events by --raw if given.
Scheduling assumption (engine fact to be checked on the GPU, both printed): (A) a chunked request runs one chunk per iteration and the decoders get
no token in between (stock SGLang without mixed chunk: a new prefill batch is preferred); (B) one decode iteration between two chunks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parent
CFG = json.loads((H / "preempt_config_nano_costgate_2026-12-18.json").read_text())
SM, DM = CFG["service_model"], CFG["decode_model"]
M = CFG["cost_margin"]
TPOT = CFG["slo"]["tpot_s"]
CHUNK = 8192
DEC_N, DEC_PROMPT = 4, 512


def F(n):
    return SM["b1_s_per_tok"] * n + SM["b2_s_per_tok2"] * n * n


def step(g):
    return DM["a0_s"] + DM["a1_s_per_req"] * DEC_N + DM["a2_s_per_tok"] * DEC_N * (DEC_PROMPT + g)


def block(o, L, can_pause, fs_waiting):
    """cost_block for [FL in progress at offset o] + FS waiting (each 1024)."""
    room, tot = CHUNK, 0.0
    seq = [(L, o)] + [(1024, 0)] * fs_waiting
    joins = 0
    for Lr, oo in seq:
        left = Lr - oo
        if left > room:
            return tot + ((F(oo + room) - F(oo)) if can_pause else (F(oo + left) - F(oo))), joins
        tot += F(oo + left) - F(oo)
        room -= left
        joins += 1
        if room <= 0:
            break
    return tot, joins


def run(L, S0, can_pause, sched, fs_after_chunks=1, fs_n=4, max_iter=400):
    """Iteration walk from FL's arrival.  FL waiting: gate on -> no new prefill (decode-only iteration, one token); gate off -> FL admitted.
    FL in progress: FN continues the chunk alone when the gate is on (FS blocked); FP1 parks it (seat free) and the walk stops there.
    Returns the per-iteration rows; gate-on rows with FL in progress are the registered engagement."""
    o, slack, g, out, it, started, chunks = 0, S0, 30, [], 0, False, 0
    while o < L and it < max_iter:
        fs = fs_n if it >= fs_after_chunks else 0          # FS arrive one iteration after FL (registered as a send delay)
        s = step(g)
        B, joins = block(o, L, can_pause, fs)
        th = M * (B + s + DM["a1_s_per_req"] * joins)
        on = 0 <= slack < th
        row = {"iter": it, "fl_in_progress": started, "offset": o, "slack": round(slack, 3), "theta_g": round(th, 3), "gate": on,
               "fs_waiting": fs, "spare_budget": CHUNK - min(CHUNK, L - o)}
        out.append(row)
        if not started and on:
            slack += TPOT - s                          # decode-only iteration: one token, time s
            g += 1
            it += 1
            continue
        if started and on and can_pause:
            row["action"] = "park (seat free)"
            break
        started = True
        c = min(CHUNK, L - o)
        slack -= F(o + c) - F(o)                       # prefill iteration: no token for the decoders
        if sched == "B":
            slack += TPOT - s
            g += 1
        o += c
        chunks += 1
        it += 1
        if slack < 0:
            out.append({"iter": it, "note": "decoders late (slack < 0): seen as lost, no further gate from them"})
            break
    return out


def measured_s0(raw: Path):
    sys.path.insert(0, str(H))
    import cg_analyze as A                             # noqa: E402  (read-only use of the sealed analyzer's raw reader)
    r = A.Raw(raw)
    s0 = {}
    for b, p in (("C1", "c1c"), ("C2", "c2a")):
        vals = []
        for t in A.closed_trials(r, b, p):
            cs = [e for e in t["events"] if e.get("ev") == "cost" and e.get("min_slack") is not None]
            if cs:
                vals.append(round(cs[0]["min_slack"], 3))
        s0[p] = vals
    return s0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    s0m = measured_s0(Path(a.raw)) if a.raw else None
    s0s = sorted({v for vs in (s0m or {}).values() for v in vs}) or [2.44, 2.6, 2.7]
    S0_GRID = sorted(set([min(s0s), max(s0s), 2.0, 3.5]))
    variants = {"V0_FL28672": 28672, "V1_FL45056": 45056, "V2_FL61440": 61440}
    res = {"label": "CPU · [유도] · 예보, 결과 아님", "S0_measured_G5": s0m, "S0_grid": S0_GRID, "tpot": TPOT, "margin": M, "rows": []}
    for vn, L in variants.items():
        for arm, cp in (("FP1", True), ("FN", False)):
            for sched in ("A", "B"):
                for S0 in S0_GRID:
                    tr = run(L, S0, cp, sched)
                    on = [x for x in tr if x.get("gate") and x.get("fl_in_progress")]
                    fn_strong = [x for x in on if x["fs_waiting"] and x["spare_budget"] > 0]
                    on_wait = [x for x in tr if x.get("gate") and x.get("fl_in_progress") is False]
                    res["rows"].append({"variant": vn, "L": L, "arm": arm, "sched": sched, "S0": S0, "gate_on_iters": len(on),
                                        "first_on": (on[0]["iter"] if on else None),
                                        "fn_spare_budget_on": len(fn_strong) if arm == "FN" else None, "gate_on_fl_waiting": len(on_wait), "trace": tr})
    for r in res["rows"]:
        print(f'{r["variant"]:11} {r["arm"]:3} sched {r["sched"]} S0 {r["S0"]:.2f}: gate-on iters {r["gate_on_iters"]}, first {r["first_on"]}'
              + f', gate-on with FL waiting {r["gate_on_fl_waiting"]}' + ("" if r["arm"] == "FP1" else f', on in progress with FS waiting + spare budget {r["fn_spare_budget_on"]}'))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
