#!/usr/bin/env python3
"""Analyzer of the unforced-resume cell (rules: PG_RULES_unforced_2026-12-15.txt).  PASS / FAIL / INCONCLUSIVE only; resume cost is descriptive.

  pgu_analyze.py RAW [--out ANALYSIS_UNFORCED.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pg_analyze as A  # noqa: E402
import pg_spec as S  # noqa: E402

MIN_VALID_TEST = 3
PAT_REF = [(1, S.CHUNK)] * 4
PAT_TEST = [(1, S.CHUNK)] * 6          # L1, S, L2, L3, L4, R


def dec_ok(t, running):
    dec = A.decode_after_prefill(t["rows"])[:60]
    return len(dec) >= 60 and all(r["running"] == running for r in dec)


def classify(trials):
    out = {"ref": {}, "test": {}, "sref": [], "rref": [], "discarded": []}
    for t in trials:
        if t["cell"].get("phase") != "u":
            continue
        k, D = t["cell"]["kind"], t["cell"]["D"]
        run = 1 + D
        ok = A.run_ok(t)
        if k == "ref":
            good = ok and A.pattern(t["rows"]) == PAT_REF and dec_ok(t, run)
            (out["ref"].setdefault(D, []) if good else out["discarded"]).append(t if good else t["tid"])
        elif k == "test":
            pk, rs = A.evs(t, "park"), A.evs(t, "resume")
            unforced = [e for e in rs if e.get("kind") == "parked" and not e.get("forced")]
            good = (ok and A.pattern(t["rows"]) == PAT_TEST and dec_ok(t, run) and len(pk) == 1 and pk[0].get("reason") == "urgent" and len(unforced) >= 1)
            (out["test"].setdefault(D, []) if good else out["discarded"]).append(t if good else t["tid"])
        elif k in ("sref", "rref"):
            good = ok and A.pattern(t["rows"]) == [(1, S.CHUNK)]
            (out[k] if good else out["discarded"]).append(t if good else t["tid"])
    return out


def analyze(raw: Path) -> dict:
    boots = A.load_raw(raw)
    trials = boots.get("U1_pb", {}).get("trials", [])
    c = classify(trials)
    res = {"conditions": {}, "discarded": c["discarded"], "boot_log_leak_hits": boots.get("U1_pb", {}).get("log_leak_hits")}
    s0 = A.req(c["sref"][0], "S") if c["sref"] else None
    r0 = A.req(c["rref"][0], "R") if c["rref"] else None
    parts = []
    s_ok = all(A.bit_equal(s0, A.req(t, "S")) for t in c["sref"][1:]) if s0 else None
    r_ok = all(A.bit_equal(r0, A.req(t, "R")) for t in c["rref"][1:]) if r0 else None
    for D in (0, 4):
        refs, tests = c["ref"].get(D, []), c["test"].get(D, [])
        row = {"refs_valid": len(refs), "tests_valid": len(tests)}
        if len(refs) < 2 or not s0 or not r0 or s_ok is not True or r_ok is not True:
            row["label"] = "INCONCLUSIVE(BASELINE: < 2 valid L refs or solo S/R refs missing / unstable)"
        elif not all(A.bit_equal(A.req(refs[0], "L"), A.req(t, "L")) for t in refs[1:]):
            row["label"] = "INCONCLUSIVE(BASELINE_UNSTABLE: L reference not bit-equal across repeats)"
        elif len(tests) < MIN_VALID_TEST:
            row["label"] = f"INCONCLUSIVE(NOT_REALIZED: {len(tests)} valid trials with >= 1 unforced resume, need {MIN_VALID_TEST})"
        else:
            L0 = A.req(refs[0], "L")
            row["L_equal"] = [A.bit_equal(L0, A.req(t, "L")) for t in tests]
            row["S_equal"] = [A.bit_equal(s0, A.req(t, "S")) for t in tests]
            row["R_equal"] = [A.bit_equal(r0, A.req(t, "R")) for t in tests]
            row["leak_hits"] = sum(t.get("leak_hits", 0) for t in refs + tests)
            ok = all(row["L_equal"]) and all(row["S_equal"]) and all(row["R_equal"]) and row["leak_hits"] == 0
            row["label"] = "PASS" if ok else "FAIL"
        # descriptive cost: resume iteration (line index 2) vs control chunk 2 (line index 1 of the L-alone refs), same boot, same D
        it_ref = [A.iter_durations(t["rows"]) for t in refs]
        c2 = [x[1]["d"] for x in it_ref if len(x) > 3 and x[1]["d"] is not None]
        c3 = [x[2]["d"] for x in it_ref if len(x) > 3 and x[2]["d"] is not None]
        cost, dwell = [], []
        for t in tests:
            it = A.iter_durations(t["rows"])
            rs = [e for e in A.evs(t, "resume") if e.get("kind") == "parked" and not e.get("forced")]
            aligned = len(it) > 3 and it[1]["t"] - A.EVENT_TOL_S <= rs[0]["wall"] <= it[2]["t"] + A.EVENT_TOL_S
            if not aligned or it[2]["d"] is None or not c2:
                continue
            cost.append({"tid": t["tid"], "resume_s": it[2]["d"] - statistics.median(c2), "next_chunk_s": (it[3]["d"] - statistics.median(c3)) if (it[3]["d"] is not None and c3) else None,
                         "dwell_s": rs[0].get("dwell_s"), "position": rs[0].get("position"), "forced": rs[0].get("forced")})
        row["resume_cost"] = {"n": len(cost), "per_trial_s": cost, "summary": A.summ([x["resume_s"] for x in cost]), "ctrl_chunk2_median_s": statistics.median(c2) if c2 else None,
                              "next_chunk_delta": A.summ([x["next_chunk_s"] for x in cost])}
        res["conditions"][f"D{D}"] = row
        parts.append(row["label"])
    res["label"] = A.label(parts)
    res["solo_refs"] = {"S_solo_stable": s_ok, "R_solo_stable": r_ok, "S_n": len(c["sref"]), "R_n": len(c["rref"])}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = analyze(Path(a.raw))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({"label": res["label"], **{k: v["label"] for k, v in res["conditions"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
