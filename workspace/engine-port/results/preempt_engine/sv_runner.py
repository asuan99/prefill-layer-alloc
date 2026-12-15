#!/usr/bin/env python3
"""Runner of the serving comparison P vs N6 (+ F0, N3), PREREG_SERVE_pb_vs_n6 rev0.1 DRAFT.  UNSEALED harness; sv_job.sh gates it.

  sv_runner.py preflight --trace FILE --job A|B
  sv_runner.py run --out RAW --job A|B --py PYTHON --cache-root DIR --trace FILE

One Job = two rounds (windows).  A round runs the four arms in the Latin order of sv_spec.plan, EACH ON A FRESH SERVER BOOT:
  boot (patched tree, Job 3 argv + --disable-overlap-schedule, arm env) -> ready -> boot facts -> arm mode verified from the SERVER's own boot event (not from the env we set)
  -> warm_step + idle_step (Job 3 procedure, discarded) -> flush -> the window replayed exactly like pf_runner.run_cell (arrivals at trace times, 600 s + <= 300 s drain, abort what is left)
  -> server stop.
Client, replay, flush, scrape, warm-up and idle calibration are the pf_runner functions (imported, not copied).  Nothing here prints the environment.
Failure handling: a boot that fails before the window is retried once on a fresh boot (recorded); a server that dies during the window is recorded (alive_after = false), never re-run here;
a re-run of a round is a user decision.  The analyzer decides validity.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import sv_spec as V  # noqa: E402
import pf_runner as PFR  # noqa: E402
import pf_spec as PS  # noqa: E402
import pf_trace as PT  # noqa: E402
import xt_runner as XR  # noqa: E402

EXIT_OK, EXIT_SETUP, EXIT_PREFLIGHT, EXIT_BOOT, EXIT_ABORT = 0, 2, 13, 17, 19
_LEAK = re.compile(V.LEAK_RX)
EXIT_TERMINATED = 143
_ACTIVE = {}                                    # the arm in progress (for the SIGTERM path)


class Terminated(BaseException):
    """Raised by the SIGTERM handler (the Job was stopped from outside: platform or user; the harness itself sets no time limit): not an Exception, so the arm's `except Exception` does not swallow it; run_arm's `finally` stops the server."""


def install_term_handler():
    def _h(signum, frame):
        raise Terminated(f"signal {signum}")
    signal.signal(signal.SIGTERM, _h)



# ------------------------------------------------------------------ preflight -----------------------------------------------------
def preflight(trace_path, job: str, config_path=V.CONFIG_JSON) -> dict:
    """Facts that must hold before any boot: config sha, trace sha, per-window trace hash / request count (the registered values)."""
    res = {"job": job, "problems": []}
    res["config_sha256"] = V.file_sha256(config_path)
    if res["config_sha256"] != V.CONFIG_SHA256:
        res["problems"].append(f"config sha256 {res['config_sha256'][:12]} != registered {V.CONFIG_SHA256[:12]}")
    try:
        res["trace_sha256"] = PT.file_sha256(trace_path)
        if res["trace_sha256"] != V.TRACE_SHA256:
            res["problems"].append(f"trace sha256 {res['trace_sha256'][:12]} != registered {V.TRACE_SHA256[:12]}")
        rows = PT.spread(PT.load_trace(trace_path))
        stats = PT.trace_stats(rows)
    except Exception as e:  # noqa: BLE001
        res["problems"].append(f"trace: {type(e).__name__}: {str(e)[:200]}")
        return res
    res["windows"] = {}
    for rd in V.plan(job)["rounds"]:
        w = V.window(rows, stats, rd["k"])
        res["windows"][str(rd["k"])] = {"trace_hash": w["trace_hash"], "n_requests": len(w["requests"]), "excluded": w["excluded"]["n"]}
        if w["trace_hash"] != rd["expect_hash"]:
            res["problems"].append(f"window k={rd['k']}: trace hash {w['trace_hash'][:12]} != registered {rd['expect_hash'][:12]}")
        if len(w["requests"]) != rd["expect_n"]:
            res["problems"].append(f"window k={rd['k']}: {len(w['requests'])} requests != registered {rd['expect_n']}")
    return res


# ------------------------------------------------------------------ mode verification ---------------------------------------------
verify_mode = V.verify_mode          # the check lives in sv_spec so that the analyzer re-runs it on the raw event file (it never trusts mode_check.json)
read_events = V.read_events


# ------------------------------------------------------------------ one arm ---------------------------------------------------------
def make_ctx(py, cache_root, base_env=None, **kw):
    spawn = kw.pop("spawn", None) or (lambda name, argv, env, log_path, stamp_path: XR.ProcessServer(name, [py] + argv, env, log_path))
    ctx = PFR.PFCtx(py, "", cache_root, base_env=base_env, spawn=spawn, engine_tree=False, **kw)
    return ctx


def arm_env(ctx, arm: str, events_path: str, cache: str) -> dict:
    env = PS.server_env(ctx.base_env, cache, None)       # Job env minus secrets and every PDMUX_*, log stamps, per-boot caches
    env.update(V.ARM_ENV[arm])
    env["PDMUX_PREEMPT_CONFIG"] = str(V.CONFIG_JSON)
    env["PDMUX_PREEMPT_LOG"] = events_path
    return env


def sv_replay(ctx, reqs: list, tag: str, cell_s: float, drain_s: float) -> dict:
    """pf_runner.replay with ONE change: after abort_all the outstanding requests share a single V.ABORT_WAIT_S deadline (pf_runner joins each of them for 60 s in turn: 150 stuck requests
    would wait 150 min before the P hang is recorded).  Everything else -- arrival pacing, thread per request, the drain deadline, the record layout, `aborted_at_drain`,
    `NO_RESULT` records -- is the same code as PFR.replay (a test compares the two on a healthy replay)."""
    wr = PFR.wall_ref(ctx)
    t0 = wr["perf_ns"]
    recs, threads = [None] * len(reqs), []

    def go(i, q, t_sched):
        recs[i] = PFR.stream_request(ctx, q, f"{tag}.{q['request_id']}", False, t_sched)
    for i, q in enumerate(reqs):
        due = t0 + int(q["arrival_s"] * 1e9)
        while True:
            left = due - ctx.now_ns()
            if left <= 0:
                break
            ctx.sleep(min(0.05, left / 1e9))
        th = threading.Thread(target=go, args=(i, q, due), daemon=True)
        th.start()
        threads.append(th)
    deadline = t0 + int((cell_s + drain_s) * 1e9)
    for th in threads:
        left = (deadline - ctx.now_ns()) / 1e9
        th.join(timeout=max(0.0, left))
    outstanding = [i for i, th in enumerate(threads) if th.is_alive()]
    if outstanding:
        try:
            ctx.client.post_path(PS.PORT, "/abort_request", {"rid": "", "abort_all": True})
        except Exception:  # noqa: BLE001
            pass
        stop = time.monotonic() + V.ABORT_WAIT_S                       # the shared deadline
        for i in outstanding:
            threads[i].join(timeout=max(0.0, stop - time.monotonic()))
    still = [i for i in outstanding if threads[i].is_alive()]
    records = []
    for i, q in enumerate(reqs):
        r = recs[i]
        if r is None:
            r = {"request_id": q["request_id"], "rid": f"{tag}.{q['request_id']}", "input_len": q["input_len"], "output_len": q["output_len"], "arrival_s": q["arrival_s"],
                 "t_send_ns": None, "t_first_ns": None, "t_end_ns": None, "n_tokens": 0, "total_retractions": None, "finish": None,
                 "error": "NO_RESULT (thread still alive after abort)", "meta": None, "chunks_ms": []}
        if i in outstanding:
            r["aborted_at_drain"] = True
        records.append(r)
    return {"records": records, "aborted": len(outstanding), "unjoined": len(still), "t_start_ns": t0, "wall_ref": wr}


def probe_metrics(ctx, tries: int = None, wait: float = None) -> dict:
    """End-of-window /metrics probe: up to V.PROBE_TRIES tries V.PROBE_WAIT_S apart; the first success is returned (no error key); `error` is set only when every try failed.  One slow or failed HTTP read
    is not a hang."""
    tries, wait = tries or V.PROBE_TRIES, V.PROBE_WAIT_S if wait is None else wait
    errs = []
    for k in range(tries):
        s = PFR.scrape(ctx)
        if not s.get("error"):
            s["probe_tries"] = k + 1
            return s
        errs.append(s["error"])
        if k + 1 < tries:
            ctx.sleep(wait)
    s["probe_tries"], s["probe_errors"] = tries, errs
    return s


def dmesg_xids(ctx) -> dict:
    """Every Xid line of the kernel log now (uncapped: the analyzer takes window end minus window start).  rc != 0 = not readable in this container = no evidence."""
    rc, out = ctx.run_cmd(["dmesg"], 30)
    return {"rc": rc, "xid": [ln for ln in str(out).splitlines() if "xid" in ln.lower()] if rc == 0 else []}


def write_arm_sums(bdir: Path):
    """Checksums of one finished arm, written by the runner itself: if the Job is cut from outside, this arm's record can still be verified (user decision 2026-12-16)."""
    rows = [f"{V.file_sha256(p)}  {p.relative_to(bdir)}" for p in sorted(bdir.rglob("*")) if p.is_file() and p.name != V.ARM_SUMS]
    tmp = bdir.parent / f".{bdir.name}.sums.tmp"
    tmp.write_text("\n".join(rows) + "\n")
    tmp.replace(bdir / V.ARM_SUMS)


def run_window(ctx, boot: dict, bdir: Path, rd: dict, w: dict, store) -> dict:
    """Same steps as pf_runner.run_cell, on a window built by sv_spec.window."""
    reqs = PT.build_requests(w, store)
    fl = PFR.flush_cache(ctx)
    if not fl.get("ok"):                                        # a window on a cache that could not be flushed is not comparable (Job 3's analyzer rejected such cells): do not spend 15 min on it
        PFR.dump({"cell_id": f"w{rd['k']}", "boot_id": boot["boot_id"], "arm": boot["arm"], "flush": fl, "skipped": "FLUSH_FAIL"}, bdir / "cells" / f"w{rd['k']}" / "cell.json")
        return {"n_requests": 0, "aborted_at_drain": 0, "flush_fail": True}
    ctx.sleep(2.0)
    logp = bdir / "server.log"
    log0 = logp.stat().st_size if logp.exists() else 0
    s0, smi0 = PFR.scrape(ctx), PFR.smi_snapshot(ctx)
    rc_p, pci = ctx.run_cmd(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], 30)
    dm0 = dmesg_xids(ctx)
    cid = f"w{rd['k']}"
    cell_s, drain_s = V.CELL_S, V.DRAIN_S
    rp = sv_replay(ctx, reqs, f"{boot['boot_id']}.{cid}", cell_s, drain_s)
    ctx.sleep(1.0)
    s1, smi1 = probe_metrics(ctx), PFR.smi_snapshot(ctx)
    dm1 = dmesg_xids(ctx)
    log1 = logp.stat().st_size if logp.exists() else 0
    cd = bdir / "cells" / cid
    PFR.dump_gz_jsonl(rp["records"], cd / "requests.jsonl.gz")
    meta = {"cell_id": cid, "boot_id": boot["boot_id"], "arm": boot["arm"], "round": rd["round"], "k": rd["k"], "seed": rd["seed"], "rate": V.RATE, "cell_s": cell_s, "drain_s": drain_s, "n_sent_planned": len(reqs),
            "trace_hash": w["trace_hash"], "n_requests": len(reqs), "excluded": w["excluded"], "realized_rate": w["realized_rate"], "scale": w["scale"],
            "window_start_ms": w["window_start_ms"], "window_end_ms": w["window_end_ms"], "wall_ref": rp["wall_ref"], "t_load_start_wall": rp["wall_ref"]["wall_s"],
            "aborted_at_drain": rp["aborted"], "unjoined": rp["unjoined"], "flush": fl, "metrics0": s0, "metrics1": s1, "smi0": smi0, "smi1": smi1, "log_bytes": [log0, log1],
            "dmesg0": dm0, "dmesg1": dm1, "gpu_pci": pci.strip() if rc_p == 0 else None}
    PFR.dump(meta, cd / "cell.json")
    return meta


def run_arm(ctx, out: Path, rd: dict, arm: str, pos: int, rows, stats, store_cache: dict, attempt: int = 0) -> dict:
    bid = f"R{rd['round']}_{arm}"
    bdir = Path(out) / "boots" / (bid if attempt == 0 else f"{bid}.attempt{attempt}")
    bdir.mkdir(parents=True, exist_ok=True)
    boot = {"boot_id": bid, "arm": arm, "config": "n_on", "radix": True, "stage": "serve"}
    res = {"boot_id": bid, "arm": arm, "round": rd["round"], "pos_in_round": pos, "attempt": attempt, "status": "OK", "reason": ""}
    srv = None
    clk = []
    ev_dir = Path(getattr(ctx, "events_dir", V.LOCAL_EVENTS_DIR)) / f"{os.getpid()}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    events_path = str(ev_dir / f"{bid}.a{attempt}.jsonl")           # container-local disk: the scheduler writes here, the file is copied into the raw tree when the server stops
    final_events = bdir / "preempt_events.jsonl"
    Path(events_path).unlink(missing_ok=True)
    try:
        env = arm_env(ctx, arm, events_path, f"{ctx.cache_root}/{bid}.a{attempt}")
        argv = V.server_argv()
        srv = ctx.spawn("server", argv, env, bdir / "server.log", bdir / "engine_tree_server.json")
        clk.append({"at": "boot_start", **PFR.smi_snapshot(ctx)})
        why = XR.wait_ready(ctx, [srv])
        text = (bdir / "server.log").read_text(errors="replace")
        facts = PFR.boot_facts(text)
        rc, imp = ctx.run_cmd([ctx.py, "-c", "import sglang;print(sglang.__file__)"], 120)
        PFR.dump({"boot_id": bid, "arm": arm, "attempt": attempt, "argv": argv, "arm_env": V.ARM_ENV[arm], "env_log": {k: env.get(k) for k in PS.LOG_ENV}, "facts": facts,
                  "sglang_file": imp.strip().splitlines()[-1] if imp.strip() else "", "ready_reason": why or "READY"}, bdir / "boot.json")
        if why:
            res.update(status="BOOT_FAIL", reason=why)
            return res
        bad = PFR.check_facts(boot, facts)
        for k, v in V.EXPECT_BOOT.items():
            if facts.get(k) != v:
                bad.append(f"boot fact {k}={facts.get(k)} != registered {v}")
        if bad:
            res.update(status="BOOT_INVALID", reason="; ".join(bad))
            return res
        clk.append({"at": "ready", **PFR.smi_snapshot(ctx)})
        w0 = PFR.warm_step(ctx, boot, bdir)
        if w0["status"] != "OK":
            res.update(status="BOOT_INVALID" if w0["status"] == "CLOCK_MISMATCH" else "BOOT_FAIL", reason=w0["status"])
            return res
        PFR.idle_step(ctx, boot, bdir)
        mode = verify_mode(arm, events_path)                       # the warm-up and idle prefills have created the controller (if any)
        PFR.dump(mode, bdir / "mode_check.json")
        res["mode_ok"] = mode["ok"]
        if not mode["ok"]:
            res.update(status="MODE_MISMATCH", reason=mode["why"])
            return res                                             # no window is run on an arm that is not what it claims
        if not srv.alive():
            res.update(status="DEAD", reason="server died during warm-up / idle")
            return res
        w = V.window(rows, stats, rd["k"])
        if w["trace_hash"] != rd["expect_hash"]:
            res.update(status="TRACE_MISMATCH", reason=f"window hash {w['trace_hash'][:12]} != registered {rd['expect_hash'][:12]}")
            return res
        store = store_cache.setdefault(rd["seed"], PT.BlockStore(PT.token_seed_for(rd["seed"])))
        meta = run_window(ctx, boot, bdir, rd, w, store)
        if meta.get("flush_fail"):
            res.update(status="FLUSH_FAIL", reason="/flush_cache did not answer 200 before the window", alive_after=srv.alive())
            return res
        res.update(n_requests=meta["n_requests"], aborted_at_drain=meta["aborted_at_drain"], alive_after=srv.alive())
        clk.append({"at": "end", **PFR.smi_snapshot(ctx)})
        return res
    except Terminated:
        res.update(status="TERMINATED", reason="SIGTERM from outside the Job while this arm was running")
        raise
    except Exception as e:  # noqa: BLE001
        res.update(status="ERROR", reason=f"{type(e).__name__}: {str(e)[:300]}")
        return res
    finally:
        if srv is not None:
            res["alive_at_end"] = srv.alive()
            srv.stop()
        if Path(events_path).exists():
            shutil.copyfile(events_path, final_events)
        try:                                                  # GPU visibility after the arm: descriptive only (the evidence that can excuse P is dmesg0 / dmesg1 in cell.json)
            rc_g, out_g = ctx.run_cmd(["nvidia-smi", "-L"], 30)
            res["gpu_probe"] = {"rc": rc_g, "out": str(out_g)[:300]}
        except Exception as e:  # noqa: BLE001
            res["gpu_probe"] = {"rc": 127, "out": f"probe failed: {type(e).__name__}"}
        try:
            res["leak_hits"] = len(_LEAK.findall((bdir / "server.log").read_text(errors="replace")))
        except OSError:
            res["leak_hits"] = None
        PFR.dump(clk, bdir / "clk_snapshots.json")
        PFR.dump(res, bdir / "result.json")
        if res["status"] != "TERMINATED":
            write_arm_sums(bdir)


def run_job(ctx, out: Path, job: str, trace_path) -> int:
    out = Path(out)
    pl = V.plan(job)
    pf = preflight(trace_path, job)
    PFR.dump(pf, out / "preflight.json")
    PFR.dump(pl, out / "PLAN.json")
    if pf["problems"]:
        PFR.dump({"job": job, "status": "PREFLIGHT_FAIL", "problems": pf["problems"]}, out / "RUN_DONE.json")
        return EXIT_PREFLIGHT
    rows = PT.spread(PT.load_trace(trace_path))
    stats = PT.trace_stats(rows)
    store_cache = {}
    t0 = time.time()
    results = []
    plan_sha = V.sha({k: v for k, v in pl.items()})

    def write(status):
        PFR.dump({"job": JOB_ID(job), "part": job, "status": status, "plan_sha": plan_sha, "boots": results, "elapsed_min": (time.time() - t0) / 60.0}, out / ("RUN_DONE.json" if status != "RUNNING" else "PROGRESS.json"))
    try:
        for rd in pl["rounds"]:
            for pos, arm in enumerate(rd["order"]):
                r = run_arm(ctx, out, rd, arm, pos, rows, stats, store_cache)
                if r["status"] in ("BOOT_FAIL", "DEAD") and r.get("n_requests") is None:
                    r["retried"] = True
                    results.append(r)
                    write("RUNNING")
                    r = run_arm(ctx, out, rd, arm, pos, rows, stats, store_cache, attempt=1)       # one retry on a fresh boot, only before the window ran
                results.append(r)
                write("RUNNING")                                                                    # progress after every arm
    except Terminated:
        results.append({"boot_id": "(interrupted)", "status": "TERMINATED", "reason": "SIGTERM before the Job finished"})
        write("TERMINATED")
        return EXIT_TERMINATED
    ok = all(r["status"] == "OK" for r in results if not r.get("retried"))
    write("DONE" if ok else "INCOMPLETE")
    return EXIT_OK if ok else EXIT_ABORT


def JOB_ID(job):
    return f"{V.JOB}-{job}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--trace", required=True)
    p.add_argument("--job", required=True, choices=("A", "B"))
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--job", required=True, choices=("A", "B"))
    r.add_argument("--py", required=True)
    r.add_argument("--cache-root", required=True)
    r.add_argument("--trace", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "preflight":
        res = preflight(a.trace, a.job)
        print(json.dumps(res, indent=1))
        return EXIT_OK if not res["problems"] else EXIT_PREFLIGHT
    install_term_handler()
    ctx = make_ctx(a.py, a.cache_root)
    return run_job(ctx, Path(a.out), a.job, a.trace)


if __name__ == "__main__":
    sys.exit(main())
