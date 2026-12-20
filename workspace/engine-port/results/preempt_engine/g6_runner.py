#!/usr/bin/env python3
"""Runner (collection side) of the G6 serving comparison, PREREG_G6_SERVE (DRAFT rev1.1 until sealed as rev1; harness unsealed).  g6_job.sh gates it.

  g6_runner.py plan --job J [--json]
  g6_runner.py preflight --job J --trace FILE [--print-registry]
  g6_runner.py seal-check
  g6_runner.py pb-sha
  g6_runner.py check-sidecar FILE
  g6_runner.py run --job J --out RAW --py PYTHON --cache-root DIR --trace FILE

One Job (J = 1..8) = one round = window g6_spec.job_window(J) x the four arms in the registered order g6_spec.JOB_ORDER[J], each arm on a FRESH server.  Everything below the plan is cg_runner's,
imported, not copied: run_boot (spawn, boot facts, warm-up, mode check from the server's own boot event, cells, stop, BOOT sums), run_cell (cell directory, DONE / FAILED, sums, byte ranges), make_ctx,
sidecar_problem, boot_runs_all, dump helpers; the replay is sv_runner.sv_replay (arrivals at trace times, CELL_S + <= DRAIN_S, abort_all, shared abort deadline).
New here, in THIS process only (no sealed byte changes): the cell type "g6_window" (cg_runner.cell_window with the G6 window builder: seeds of the earlier serving Jobs for k = 0 / 8 / 16 / 24, and the GPU
UUID recorded per cell) and cg_spec.verify_mode routed through g6_spec.dispatch_verify_mode (F0 = no controller; G6 kinds checked against g6_spec.ARM_EXPECT).  No resume: a re-run is a new
Job in a new out directory (PREREG sec 7-1 re-run rule: infrastructure loss only -- a human decision, never automatic).  Not here: any analysis, any verdict.  Nothing here prints the environment.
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
import g6_spec as G  # noqa: E402
import cg_runner as R  # noqa: E402
import sv_runner as SVR  # noqa: E402
import pf_runner as PFR  # noqa: E402

S, PT = G.S, G.PT
EXIT_OK, EXIT_SETUP, EXIT_PREFLIGHT, EXIT_BOOT, EXIT_ABORT, EXIT_TERMINATED = R.EXIT_OK, R.EXIT_SETUP, R.EXIT_PREFLIGHT, R.EXIT_BOOT, R.EXIT_ABORT, R.EXIT_TERMINATED


def gpu_uuid(ctx) -> str:
    rc, out = ctx.run_cmd(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], 30)
    return str(out).strip() if rc == 0 else None


def cell_g6_window(cc) -> str:
    """cg_runner.cell_window with g6_spec.window (same steps, same record layout; a test compares the two on a window whose seed both builders share)."""
    ctx, k = cc.ctx, cc.cell["k"]
    st = cc.state
    w = G.window(st["rows"], st["stats"], k)
    exp = cc.cell.get("expect_hash")
    cc.extra.update({"k": k, "seed": cc.cell["seed"], "sync": "off", "arm": G.ARM_OF_KIND.get(cc.boot["kind"]), "trace_hash": w["trace_hash"], "expect_hash": exp, "n_requests": len(w["requests"]),
                     "excluded": w["excluded"], "realized_rate": w["realized_rate"], "scale": w["scale"], "window_start_ms": w["window_start_ms"], "window_end_ms": w["window_end_ms"],
                     "rate": G.RATE, "gpu_uuid": gpu_uuid(ctx)})
    if exp is None or w["trace_hash"] != exp:
        cc.problems.append(f"window hash {w['trace_hash'][:12]} != registered {str(exp)[:12]}")
        return "TRACE_MISMATCH"
    store = st["stores"].setdefault(cc.cell["seed"], PT.BlockStore(PT.token_seed_for(cc.cell["seed"])))
    reqs = PT.build_requests(w, store)
    fl = PFR.flush_cache(ctx)
    cc.extra["flush"] = fl
    if not fl.get("ok"):
        cc.problems.append("flush_cache did not answer 200 before the window")
        return "FLUSH_FAIL"
    ctx.sleep(2.0)
    cc.extra["log_bytes0"], cc.extra["events_bytes0"] = R.log_size(cc.bdir), R.complete_size(cc.events_path)
    s0, smi0 = PFR.scrape(ctx), PFR.smi_snapshot(ctx)
    dm0 = SVR.dmesg_xids(ctx)
    rc_p, pci = ctx.run_cmd(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], 30)
    cc.extra.update({"replay_entered": True, "n_sent_planned": len(reqs)})   # harness audit r1 #4: set BEFORE the replay, so an exception inside it is a window finding, not a boot finding
    rp = SVR.sv_replay(ctx, reqs, f"{cc.boot['id']}.w{k}", G.CELL_S, G.DRAIN_S)
    wr = rp["wall_ref"]
    cc.records.extend(rp["records"])
    cc.extra.update({"wall_ref_replay": wr, "t_load_start_wall": wr["wall_s"], "t_load_end_wall": wr["wall_s"] + G.CELL_S, "cell_s": G.CELL_S, "drain_s": G.DRAIN_S,
                     "aborted_at_drain": rp["aborted"], "unjoined": rp["unjoined"]})       # recorded right after the replay returns
    ctx.sleep(1.0)
    s1, smi1 = SVR.probe_metrics(ctx), PFR.smi_snapshot(ctx)
    dm1 = SVR.dmesg_xids(ctx)
    cc.extra.update({"metrics0": s0, "metrics1": s1, "smi0": smi0, "smi1": smi1, "dmesg0": dm0, "dmesg1": dm1,
                     "gpu_pci": pci.strip() if rc_p == 0 else None, "log_bytes1": R.log_size(cc.bdir), "events_bytes1": R.complete_size(cc.events_path)})
    if rp["unjoined"]:
        cc.problems.append(f"{rp['unjoined']} request threads still alive after the abort deadline")
    if cc.srv is not None and not cc.srv.alive():
        return "SERVER_DEAD"
    return "OK"


def install() -> None:
    """In-process registration (idempotent): the cell type and the mode-check dispatch (G6 kinds -> g6_spec.verify_mode, every other kind -> the sealed function).  cg_runner.py / cg_spec.py
    bytes are not changed and cg_spec's BOOT_ENV / BOOT_EXPECT tables get no G6 entry (the plan carries the env; verify_mode adds its expectation for the duration of one call only)."""
    R.CELL_FUNCS["g6_window"] = cell_g6_window
    if S.verify_mode is not G.dispatch_verify_mode:
        S.verify_mode = G.dispatch_verify_mode


install()


def preflight(trace_path, j: int) -> dict:
    res = {"job": G.JOB, "job_index": j, "problems": [], "placeholders": G.seal_problems()}
    if j not in G.JOB_ORDER:
        res["problems"].append(f"job index {j!r} not in 1..8")
        return res
    res["config_sha256"] = G.file_sha256(G.CONFIG_JSON)
    if res["config_sha256"] != S.CONFIG_SHA256:
        res["problems"].append(f"config sha256 {res['config_sha256'][:12]} != registered {str(S.CONFIG_SHA256)[:12]}")
    try:
        res["trace_sha256"] = PT.file_sha256(trace_path)
        if res["trace_sha256"] != G.TRACE_SHA256:
            res["problems"].append(f"trace sha256 {res['trace_sha256'][:12]} != registered {G.TRACE_SHA256[:12]}")
        rows = PT.spread(PT.load_trace(trace_path))
        stats = PT.trace_stats(rows)
    except Exception as e:  # noqa: BLE001
        res["problems"].append(f"trace: {type(e).__name__}: {str(e)[:200]}")
        return res
    res["windows"] = {}
    for k in G.WINDOWS:
        w = G.window(rows, stats, k)
        res["windows"][str(k)] = {"seed": G.window_seed(k), "trace_hash": w["trace_hash"], "n_requests": len(w["requests"]), "excluded": w["excluded"]["n"]}
        if w["trace_hash"] != G.WINDOW_HASH.get(k):
            res["problems"].append(f"window k={k}: trace hash {w['trace_hash'][:12]} != registered {str(G.WINDOW_HASH.get(k))[:12]}")
        if len(w["requests"]) != G.WINDOW_N.get(k):
            res["problems"].append(f"window k={k}: {len(w['requests'])} requests != registered {G.WINDOW_N.get(k)}")
    res["_rows_stats"] = (rows, stats)
    return res


def run_job(ctx, out: Path, j: int, trace_path, plan=None, state=None) -> int:
    out = Path(out)
    if (out / "cells").exists() or (out / "boots").exists():             # no resume: cg_runner.run_boot would skip DONE cells of an earlier run
        out.mkdir(parents=True, exist_ok=True)
        R.dump({"job": G.JOB, "status": "REFUSED_OUT_NOT_EMPTY", "why": "out/cells or out/boots exists; a re-run is a new Job in a new out directory"}, out / "REFUSED_RESUME.json")
        return EXIT_PREFLIGHT
    out.mkdir(parents=True, exist_ok=True)
    rd = out / "RUN_DONE.json"
    plan = plan or G.make_plan(j)
    psha = G.plan_sha(plan)
    R.dump({"plan_sha": psha, **plan}, out / "PLAN.json")
    if state is None:
        pf = preflight(trace_path, j)
        rows_stats = pf.pop("_rows_stats", None)
        R.dump(pf, out / "preflight.json")
        if pf["problems"]:
            R.dump({"job": G.JOB, "job_index": j, "status": "PREFLIGHT_FAIL", "problems": pf["problems"]}, rd)
            return EXIT_PREFLIGHT
        state = {"rows": rows_stats[0], "stats": rows_stats[1], "stores": {}}
    R.dump({"hostname": socket.gethostname(), "gpu_uuid": gpu_uuid(ctx), "smi": PFR.smi_snapshot(ctx), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, out / "substrate_runner.json")
    t0 = time.time()
    results = []

    def write(status):
        d = {"job": G.JOB, "job_index": j, "status": status, "plan_sha": psha, "boots": results, "elapsed_min": (time.time() - t0) / 60.0}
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
    done_all = all(r["status"] == "OK" for r in results)
    write("DONE" if done_all else "INCOMPLETE")
    if done_all:
        return EXIT_OK
    return EXIT_BOOT if any(r["status"] in ("BOOT_FAIL", "BOOT_INVALID", "MODE_MISMATCH", "DEAD") for r in results) else EXIT_ABORT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--job", type=int, required=True)
    p.add_argument("--json", action="store_true")
    f = sub.add_parser("preflight")
    f.add_argument("--job", type=int, required=True)
    f.add_argument("--trace", required=True)
    f.add_argument("--print-registry", action="store_true")
    sub.add_parser("seal-check")
    sub.add_parser("pb-sha")
    sc = sub.add_parser("check-sidecar")
    sc.add_argument("file")
    r = sub.add_parser("run")
    r.add_argument("--job", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--py", required=True)
    r.add_argument("--cache-root", required=True)
    r.add_argument("--trace", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        if a.job not in G.JOB_ORDER:
            print(f"job index {a.job} not in 1..8", file=sys.stderr)
            return EXIT_SETUP
        pl = G.make_plan(a.job)
        info = {"job_index": a.job, "k": pl["k"], "order": pl["order"], "boots": [b["id"] for b in pl["boots"]], "estimate_min": G.estimate_minutes(), "plan_sha": G.plan_sha(pl),
                "placeholders": G.seal_problems()}
        print(json.dumps(pl if a.json else info, indent=1, default=str, ensure_ascii=False))
        return EXIT_OK
    if a.cmd == "preflight":
        res = preflight(a.trace, a.job)
        res.pop("_rows_stats", None)
        if a.print_registry:
            ks = sorted(int(k) for k in res.get("windows", {}))
            print("WINDOW_HASH = {" + ", ".join(f"{k}: {res['windows'][str(k)]['trace_hash']!r}" for k in ks) + "}")
            print("WINDOW_N = {" + ", ".join(f"{k}: {res['windows'][str(k)]['n_requests']}" for k in ks) + "}")
        else:
            print(json.dumps(res, indent=1))
        return EXIT_OK if not res["problems"] else EXIT_PREFLIGHT
    if a.cmd == "pb-sha":
        print(S.EXPECT_PB_SHA256 or "")
        return EXIT_OK
    if a.cmd == "check-sidecar":
        pr = R.sidecar_problem(a.file)
        if pr:
            print(pr, file=sys.stderr)
        return EXIT_OK if not pr else EXIT_SETUP
    if a.cmd == "seal-check":
        pr = G.seal_problems()
        print(json.dumps({"problems": pr}))
        return EXIT_OK if not pr else EXIT_SETUP
    if a.job not in G.JOB_ORDER:
        print(f"job index {a.job} not in 1..8", file=sys.stderr)
        return EXIT_SETUP
    R.install_term_handler()
    ctx = R.make_ctx(a.py, a.cache_root)
    return run_job(ctx, Path(a.out), a.job, a.trace)


if __name__ == "__main__":
    sys.exit(main())
