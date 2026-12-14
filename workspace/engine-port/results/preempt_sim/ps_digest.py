#!/usr/bin/env python3
"""Seal digest of the preemption replay simulator (PREREG rev1 sec 10).  CPU 재분석·미감사·인용 불가.
`make` runs once at the seal; ps_gate.py eval main refuses without SEAL_NOTE; `check` before every gated run must return 0.
Covered: ps_*.py and ps_config.json of this directory, the frozen inputs (coeffs_job2.json, calib_job3.json, CALIB_RULE, GATE_RESULT), the imported preempt harness
modules (pf_trace.py, pf_spec.py, pf_logparse.py, pf_rules.py), analytic_terms.py, the plan sha (grids + conditions + thresholds of ps_gate), and the trace sha256."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
ENG = HERE.parents[1]
FROZEN = ["out_2026-12-14/coeffs_job2.json", "out_2026-12-14/calib_job3.json", "CALIB_RULE_2026-12-14.txt", "GATE_RESULT_2026-12-14.txt"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def covered():
    pf = HERE.parent / "preempt"
    return (sorted(p for p in HERE.glob("ps_*.py") if p.name not in ("ps_digest.py", "ps_pilot_tune_probe.py")) + [HERE / "ps_digest.py", HERE / "ps_config.json"] +
            [HERE / f for f in FROZEN] + [pf / f for f in ("pf_trace.py", "pf_spec.py", "pf_logparse.py", "pf_rules.py")] +
            [ENG / "scripts" / "costmodel" / "analytic_terms.py"])


def plan():
    import ps_gate as G
    return {"conds": G.CONDS, "taus": [str(x) for x in G.TAUS], "theta_p": G.THETA_P, "theta_g": G.THETA_G, "theta_d": G.THETA_D, "disp": G.DISP, "mixed": G.MIXED,
            "thresh": G.THRESH, "min_class_n": G.MIN_CLASS_N, "n_boot": G.N_BOOT, "boot_seed": G.BOOT_SEED, "degen": G.DEGEN,
            "arm_rank": G.ARM_RANK, "nonpre": [json.dumps(x, sort_keys=True, default=str) for x in G.nonpre_specs()],
            "pre": [json.dumps(x, sort_keys=True, default=str) for x in G.pre_specs_stage1()]}


def raw_inputs():
    """git-ignored raw files that set results: Job 3 idle.json of both boots (SLO floor, TPOT) -- audit r1 M6."""
    import ps_load as LD
    return {f"{LD.JOB3}/{b}/idle.json": LD.boot_dir(LD.JOB3, b) / "idle.json" for b in LD.JOB3_BOOTS}


def make():
    import ps_load as LD
    d = {"files": {str(p.relative_to(ENG)): sha(p) for p in covered()}, "raw": {k: sha(v) for k, v in raw_inputs().items()},
         "plan_sha": hashlib.sha256(json.dumps(plan(), sort_keys=True).encode()).hexdigest(), "trace_sha256": sha(LD.TRACE_PATH)}
    d["digest"] = hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()
    return d


def check(path):
    p = Path(path)
    if not p.exists():
        print("ABSENT digest file", file=sys.stderr)
        return 13
    want, got = json.loads(p.read_text()), make()
    bad = [k for k in sorted(set(want["files"]) | set(got["files"])) if want["files"].get(k) != got["files"].get(k)]
    bad += [k for k in ("plan_sha", "trace_sha256", "raw") if want.get(k) != got[k]]
    for b in bad:
        print(f"DIFF {b}", file=sys.stderr)
    return 13 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "check"])
    ap.add_argument("--out")
    ap.add_argument("--file", default=str(HERE / "HARNESS_DIGEST_PREEMPT_SIM.txt"))
    a = ap.parse_args()
    if a.cmd == "make":
        d = make()
        (Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n") if a.out else print(json.dumps(d, indent=1)))
    else:
        sys.exit(check(a.file))
