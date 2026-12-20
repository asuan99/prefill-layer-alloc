#!/usr/bin/env python3
"""Runner (collection side) of the Q7 redesign Job, PREREG_Q7_REDESIGN (DRAFT rev0.3 until sealed as rev1; harness unsealed).  q7r_job.sh gates it.

  q7r_runner.py plan [--json]
  q7r_runner.py seal-check
  q7r_runner.py pb-sha
  q7r_runner.py check-sidecar FILE
  q7r_runner.py run --out RAW --py PYTHON --cache-root DIR

One Job = 2 boots (C1 -> program c1c_fl, C2 -> program c2a_fl), each a FRESH server with G5's env.  Everything below the plan is cg_runner's, imported, not copied: run_boot (spawn, boot facts,
warm-up, mode check from the server's own boot event, cells, stop), run_cell (cell directory, DONE / FAILED, sums, byte ranges), run_trial (flush -> decoders confirmed -> requests at their delays ->
abort decoders -> settle), CellCtx, make_ctx, sidecar_problem, boot_runs_all, dump helpers.  New here: the cell type "closed_fl" (registered into cg_runner.CELL_FUNCS of this process only) and run_job
without trace / windows / resume (a re-run is a new Job; no automatic retry inside a Job).  Not here: any analysis, any verdict.  Nothing here prints the environment.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import q7r_spec as Q  # noqa: E402
import cg_runner as R  # noqa: E402
import pf_runner as PFR  # noqa: E402

S = Q.S
EXIT_OK, EXIT_SETUP, EXIT_PREFLIGHT, EXIT_BOOT, EXIT_ABORT, EXIT_TERMINATED = R.EXIT_OK, R.EXIT_SETUP, R.EXIT_PREFLIGHT, R.EXIT_BOOT, R.EXIT_ABORT, R.EXIT_TERMINATED


def cell_closed_fl(cc) -> str:
    prog = cc.cell["program"]
    if prog not in Q.ARM:
        raise ValueError(f"unknown closed_fl program {prog}")
    cc.extra["fl_variants"] = [list(x) for x in Q.FL_VARIANTS]
    cc.extra["trial_order"] = []
    for t in Q.trials_of(prog):
        cc.extra["trial_order"].append(t["tid"])
        R.run_trial(cc, t["tid"], f"fl_v{t['variant']}", Q.trial_requests(t["variant"]), decoders=Q.decoders())
    bad = [t for t in cc.trials if t["problems"]]
    cc.extra["n_trials"], cc.extra["n_trials_with_problems"] = len(cc.trials), len(bad)
    return "OK" if cc.srv is None or cc.srv.alive() else "SERVER_DEAD"


R.CELL_FUNCS["closed_fl"] = cell_closed_fl          # this process only; cg_runner.py's bytes are not changed


def preflight() -> dict:
    res = {"job": Q.JOB, "problems": [], "placeholders": Q.seal_problems()}
    res["config_sha256"] = S.file_sha256(S.CONFIG_JSON)
    if res["config_sha256"] != S.CONFIG_SHA256:
        res["problems"].append(f"config sha256 {res['config_sha256'][:12]} != registered {str(S.CONFIG_SHA256)[:12]}")
    return res


def run_job(ctx, out: Path, plan=None, state=None) -> int:
    out = Path(out)
    if (out / "cells").exists() or (out / "boots").exists():             # harness audit r1 #5: no resume -- cg_runner.run_boot would skip DONE cells of an earlier run
        out.mkdir(parents=True, exist_ok=True)
        R.dump({"job": Q.JOB, "status": "REFUSED_OUT_NOT_EMPTY", "why": "out/cells or out/boots exists; a re-run is a new Job in a new out directory"}, out / "REFUSED_RESUME.json")
        return EXIT_PREFLIGHT
    out.mkdir(parents=True, exist_ok=True)
    rd = out / "RUN_DONE.json"
    if rd.exists():                                                       # an earlier run's RUN_DONE is evidence, never overwritten
        k = 1
        while (out / f"RUN_DONE.prev{k}.json").exists():
            k += 1
        rd.rename(out / f"RUN_DONE.prev{k}.json")
    plan = plan or Q.make_plan()
    psha = Q.plan_sha(plan)
    old = out / "PLAN.json"
    if old.exists() and json.loads(old.read_text()).get("plan_sha") not in (None, psha):
        R.dump({"job": Q.JOB, "status": "PLAN_CHANGED"}, rd)
        return EXIT_PREFLIGHT
    R.dump({"plan_sha": psha, **plan}, old)
    pf = preflight()
    R.dump(pf, out / "preflight.json")
    if pf["problems"]:
        R.dump({"job": Q.JOB, "status": "PREFLIGHT_FAIL", "problems": pf["problems"]}, rd)
        return EXIT_PREFLIGHT
    state = {"stores": {}} if state is None else state
    R.dump({"hostname": socket.gethostname(), "smi": PFR.smi_snapshot(ctx), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, out / "substrate_runner.json")
    t0 = time.time()
    results = []

    def write(status):
        d = {"job": Q.JOB, "status": status, "plan_sha": psha, "boots": results, "elapsed_min": (time.time() - t0) / 60.0}
        if status != "RUNNING":
            d["boot_runs_all"] = R.boot_runs_all(out)
        R.dump(d, out / ("RUN_DONE.json" if status != "RUNNING" else "PROGRESS.json"))
    try:
        for b in plan["boots"]:
            results.append(R.run_boot(ctx, out, b, state))
            write("RUNNING")
    except R.Terminated:
        results.append({"id": "(interrupted)", "status": "TERMINATED"})
        write("TERMINATED")
        return EXIT_TERMINATED
    done_all = all(r["status"] in ("OK", "SKIPPED_DONE") for r in results)
    write("DONE" if done_all else "INCOMPLETE")
    if done_all:
        return EXIT_OK
    return EXIT_BOOT if any(r["status"] in ("BOOT_FAIL", "BOOT_INVALID", "MODE_MISMATCH", "DEAD") for r in results) else EXIT_ABORT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--json", action="store_true")
    sub.add_parser("seal-check")
    sub.add_parser("pb-sha")
    sc = sub.add_parser("check-sidecar")
    sc.add_argument("file")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--py", required=True)
    r.add_argument("--cache-root", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        pl = Q.make_plan()
        info = {"boots": [b["id"] for b in pl["boots"]], "trials": sum(len(c["trials"]) for b in pl["boots"] for c in b["cells"]), "estimate_min": Q.estimate_minutes(),
                "plan_sha": Q.plan_sha(pl), "placeholders": Q.seal_problems()}
        print(json.dumps(pl if a.json else info, indent=1, default=str, ensure_ascii=False))
        return EXIT_OK
    if a.cmd == "pb-sha":
        print(S.EXPECT_PB_SHA256 or "")
        return EXIT_OK
    if a.cmd == "check-sidecar":
        pr = R.sidecar_problem(a.file)
        if pr:
            print(pr, file=sys.stderr)
        return EXIT_OK if not pr else EXIT_SETUP
    if a.cmd == "seal-check":
        pr = Q.seal_problems()
        print(json.dumps({"problems": pr}))
        return EXIT_OK if not pr else EXIT_SETUP
    R.install_term_handler()
    ctx = R.make_ctx(a.py, a.cache_root)
    return run_job(ctx, Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
