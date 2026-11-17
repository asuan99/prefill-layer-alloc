#!/usr/bin/env python3
"""Runner of the D* r1 hold-out Job.  NOT SEALED (ch_job.sh gates it).

  ch_runner.py plan                                      # plan sha + problems + time model, no server
  ch_runner.py run --out RAW_DIR --w1-lengths L.json [--resume]

Every boot is executed by the sealed `ph_runner.run_boot` (server start, 60 s warm-up, correctness check, one replay per
cell, run record, server stop; instrumentation OFF by its env allowlist).  This file adds only
  (1) the plan (ch_spec.make_plan),
  (2) a replay function with a wall-clock safety: a replay still open CELL_WALL_EXTRA_S after its last scheduled arrival
      is cut, every request of that cell is recorded as failed (`CELL_WALL_TIMEOUT`), and the boot is restarted before
      the next cell (the server still holds the cut streams' work),
  (3) one retry per boot (BOOT_ATTEMPTS); finished cells are kept (run_boot skips a cell whose record exists),
  (4) a dead-server guard (audit B3): a cell in which >= ERROR_INVALID_SHARE of the requests came back with a
      client-side error (connection refused / reset: the server process is gone) leaves NO run record and restarts the
      boot, so the cell is run again; its segment file is kept as `<segment>.poisoned<k>.jsonl`,
  (5) the first attempt's boot directory (server.log, boot.json, correctness.json) is kept as `boots/<id>.attempt<k>`
      before a retry (audit M2).
The 120 s drain rule is an ANALYSIS rule (ch_analyze): the replay itself waits for every stream, so the next cell
starts on an empty server.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ch_spec as C  # noqa: E402
P = C.P
import ph_runner as RU  # noqa: E402  (sealed)
import ct_runner as R  # noqa: E402  (ProcessServer)


class BootPoisoned(RuntimeError):
    pass


class Replay:
    """Callable (endpoint, requests, out_path) -> (duration_s, records) with the wall-clock safety.  `inner` is the
    coroutine factory (default: the sealed loadgen); tests inject a fake."""

    def __init__(self, inner=None, extra_s=C.CELL_WALL_EXTRA_S):
        self.inner, self.extra_s, self.poisoned, self.cut, self.dead = inner, extra_s, False, [], []

    def new_boot(self):
        self.poisoned = False

    def _timeout(self, last_arrival_s):
        return last_arrival_s + self.extra_s

    async def _sealed(self, endpoint, requests, out_path):
        import ph_loadgen as PL
        return await PL.replay_natural(endpoint, requests, Path(out_path), 1e12, 1e12, connector_limit=0, abs_mono=False)

    def __call__(self, endpoint, requests, out_path):
        if self.poisoned:
            raise BootPoisoned("a cell of this boot was cut by the wall-clock safety; the boot restarts")
        out_path = Path(out_path)
        first = min(float(r["arrival_s"]) for r in requests)
        last = max(float(r["arrival_s"]) for r in requests) - first
        t0 = time.perf_counter()
        try:
            summ = asyncio.run(asyncio.wait_for((self.inner or self._sealed)(endpoint, requests, out_path),
                                                timeout=self._timeout(last)))
        except asyncio.TimeoutError:
            self.poisoned = True
            dur = time.perf_counter() - t0
            recs = [{"request_id": str(r["request_id"]), "phase": str(r["phase"]), "input_tokens": int(r["input_tokens"]),
                     "requested_output_tokens": int(r["output_tokens"]), "observed_output_tokens": 0,
                     "scheduled_arrival_s": float(r["arrival_s"]) - first, "completion_s": dur, "ttft_ms": None,
                     "token_itl_ms": [], "error": "CELL_WALL_TIMEOUT", "error_kind": "CELL_WALL_TIMEOUT"} for r in requests]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text("".join(json.dumps(x, separators=(",", ":"), sort_keys=True) + "\n" for x in recs))
            self.cut.append(out_path.stem)
            return dur, recs
        recs = [json.loads(x) for x in out_path.read_text().splitlines() if x.strip()]
        n_client = sum(1 for x in recs if x.get("error") and x.get("error_side") == "client")
        if recs and n_client / len(recs) >= C.ERROR_INVALID_SHARE:
            self.poisoned = True
            keep = out_path.with_name(f"{out_path.stem}.poisoned{len(self.dead)}.jsonl")
            os.replace(out_path, keep)
            self.dead.append({"segment": f"{out_path.parent.name}/{out_path.stem}", "n": len(recs), "n_client_error": n_client})
            raise BootPoisoned(f"{n_client}/{len(recs)} client-side errors in {out_path.parent.name}: server gone; no record kept")
        return summ["duration_s"], recs


def run_job(plan, out, make_server, replay, w1_pool, resume=False, run_id="local", attempts=C.BOOT_ATTEMPTS):
    problems = C.plan_problems(plan)
    if problems:
        raise RuntimeError(f"ABORT_PLAN: {problems}")
    out = Path(out)
    if out.exists() and any((out / "runs").glob("*.json")) and not resume:
        raise RuntimeError("ABORT_RAW_NOT_EMPTY: raw directory has runs; set --resume")
    RU.dump(plan, out / "plan.json")
    res = []
    for boot in plan["boots"]:
        want = [c["run_id"] for c in boot["runs"]]
        log = []
        for k in range(attempts):
            replay.new_boot()
            bdir = out / "boots" / boot["boot_id"]
            if k and bdir.exists():                                   # keep the failed attempt's server.log / boot.json
                os.replace(bdir, out / "boots" / f"{boot['boot_id']}.attempt{k - 1}")
            try:
                r = RU.run_boot(boot, out, make_server, replay, w1_pool, [], None, run_id)
                st = r["status"]
            except BootPoisoned as e:
                st = "SERVER_GONE_RESTART" if "server gone" in str(e) else "CELL_CUT_RESTART"
            log.append(st)
            missing = [x for x in want if not (out / "runs" / f"{x}.json").exists()]
            if not missing:
                break
        res.append({"boot_id": boot["boot_id"], "status": "done" if not missing else "INCOMPLETE",
                    "attempts": log, "missing": missing})
    RU.dump({"job": plan["job"], "plan_sha": P.sha(plan), "boots": res, "resumed": bool(resume),
             "cells_cut": list(replay.cut), "cells_server_gone": list(getattr(replay, "dead", []))}, out / "RUN_DONE.json")
    return res


def exit_code(res):
    return 17 if any(b["status"] != "done" for b in res) else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--w1-lengths", required=True)
    r.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    plan = C.make_plan()
    if a.cmd == "plan":
        print(json.dumps({"plan_sha": P.sha(plan), "problems": C.plan_problems(plan), "boots": len(plan["boots"]),
                          "cells": sum(len(b["runs"]) for b in plan["boots"]), "time_model": C.time_model()}))
        return 0
    got = RU.sha256_file(a.w1_lengths)
    if got != C.W1_LENGTHS_SHA256 and os.environ.get("PDMUX_HOLDOUT_TEST_MODE") != "1":
        print(f"ABORT_DATASET: w1_lengths sha256 {got[:16]} != registered {C.W1_LENGTHS_SHA256[:16]} "
              "(the pool the r1 prediction was computed from)", file=sys.stderr)
        return 13
    w1 = json.load(open(a.w1_lengths))
    res = run_job(plan, a.out, lambda bdir, argv_, env: R.ProcessServer(bdir, argv_, env), Replay(), w1, a.resume,
                  run_id=os.environ.get("PDMUX_JOB_NAME", "local"))
    rc = exit_code(res)
    if rc:
        print("BOOT_FAILURES: " + ",".join(f"{b['boot_id']}={b['attempts']}" for b in res if b["status"] != "done"), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
