#!/usr/bin/env python3
"""Runner of the 'unforced resume' follow-up cell (rules: PG_RULES_unforced_2026-12-15.txt; pgu_job.sh gates it).  One Pb boot, patched tree, reuses pg_runner (Boot, Ctx, warm-up, trial executor).

Scenario (decoders D in {0, 4}): L = 32768 / 64 out (deadline override 600 s) starts at t0; R = 8192 tokens / 1 out (override 1000 s, less urgent than L) arrives at +0.2 s;
S = 8192 tokens / 1 out (urgent override, as G2) arrives at +0.4 s.  Boundary after L chunk 1: S urgent -> L parked, S takes the whole chunk budget (8192), L and R wait.  Next iteration:
the waiting queue holds R (not empty) so there is no forced resume; the admission loop orders [L, R] (L more urgent than R), admits the parked L with the full 8192 budget (unforced, kind=parked,
L alone in its batch), and R stays behind it.  R is prefilled after L's last chunk.  Expected prefill lines: L1, S, L2, L3, L4, R (all 1 seq x 8192).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pg_runner as R  # noqa: E402
import pg_spec as S  # noqa: E402

U_REPS_TEST = 5
U_REPS_REF = 5
U_REPS_SOLO = 3
U_DEC = (0, 4)
R_DELAY_S, R_SLO_S, R_LEN = 0.2, 1000.0, 8192
HARDCAP_MIN = 40


def r_spec(delay=R_DELAY_S):
    return {"name": "R", "tag": f"R-{R_LEN}", "n": R_LEN, "out": 1, "delay": delay, "slo": R_SLO_S, "logprob": True}


def run_u(b, cfg, rng):
    items = []
    for D in U_DEC:
        items += [("ref", D, i) for i in range(U_REPS_REF)] + [("test", D, i) for i in range(U_REPS_TEST)]
    items += [("sref", 0, i) for i in range(U_REPS_SOLO)] + [("rref", 0, i) for i in range(U_REPS_SOLO)]
    rng.shuffle(items)
    for kind, D, i in items:
        if b.dead:
            return
        dec = {"n": D, "out": S.D_OUT_G3} if D else None
        L = R.L_spec(S.L_LEN_G, logprob=True, slo=S.L_SLO_S)
        cell = {"phase": "u", "kind": kind, "D": D}
        tid = f"u-{kind}-D{D}-{i}"
        if kind == "ref":
            b.run_trial(tid, cell, [L], decoders=dec)
        elif kind == "test":
            b.run_trial(tid, cell, [L, r_spec(), R.S_spec(cfg, S.S_PARK_LEN, logprob=True)], decoders=dec)
        elif kind == "sref":
            b.run_trial(tid, cell, [R.S_spec(cfg, S.S_PARK_LEN, delay=0.0, logprob=True)])
        else:
            b.run_trial(tid, cell, [r_spec(delay=0.0)])


def run_job(ctx, out: Path) -> int:
    cfg = S.load_config()
    spec = {"id": "U1_pb", "tree": "patched", "env": "pb", "extra": [], "program": ["warm", "u"]}
    rng = random.Random(f"{S.SEED}:unforced")
    t_job = ctx.wall()
    res = {"id": spec["id"], "status": "OK", "notes": []}
    b = R.Boot(ctx, spec, out)
    for attempt in (1, 2):
        f = b.start()
        if f["ready"]:
            break
        res["notes"].append(f"boot attempt {attempt}: {f['ready_reason']}")
        b.stop()
        b = R.Boot(ctx, spec, out)
    else:
        res["status"] = "BOOT_FAIL"
        R.dump({"boots": [res]}, out / "RUN_DONE.json")
        return R.EXIT_BOOT
    try:
        R.run_warm(b, cfg, park=True)
        run_u(b, cfg, rng)
        if b.dead:
            res["status"] = "INCOMPLETE"
    finally:
        ctx.sleep(3.0)
        b.stop()
    res["n_trials"] = len(b.trials)
    R.dump({"boots": [res], "elapsed_min": (ctx.wall() - t_job) / 60.0}, out / "RUN_DONE.json")
    return R.EXIT_OK if res["status"] == "OK" else R.EXIT_ABORT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--py", required=True)
    ap.add_argument("--cache-root", required=True)
    a = ap.parse_args(argv)
    ctx = R.Ctx(a.py, "", a.cache_root)
    ctx.strict_tree = True
    return run_job(ctx, Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
