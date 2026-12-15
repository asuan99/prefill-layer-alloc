#!/usr/bin/env python3
"""Registered constants, plan and window builder of the serving comparison P vs N6 (+ F0, N3).  DRAFT harness for PREREG_SERVE_pb_vs_n6 rev0.1 (2026-12-15).
UNSEALED: nothing here is sealed or submitted; the seal script (sv_mkseal.sh) is run only after the user approves rev1 and the harness audit.  CPU only, stdlib only.

Reuses the preempt Job 3 modules (results/preempt: pf_spec, pf_trace) by import; edits none of them.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
ENG = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "preempt"))
sys.path.insert(0, str(HERE))
import pf_spec as PS  # noqa: E402
import pf_trace as PT  # noqa: E402

JOB = "pdmux-serve-pb-n6"
SEED_BOOT = 20261215                         # PREREG sec 7 (b): request-level stratified bootstrap seed
CONFIG_JSON = HERE / "preempt_config_nano_main_2026-12-14.json"
CONFIG_SHA256 = "3358f614754bbc88b70a22223418d8d362107b57eb628346600d70e371ff4245"
ENGINE_DIGEST_PREEMPT = "8a1443fc0fd70f5f201fc9f92f5d1175b7582b5ca70918fc956fdb0c11993e06"
TRACE_SHA256 = PS.TRACE_SHA256               # b8cbb061...

# ---- load / windows (PREREG sec 4) ------------------------------------------------------------------------------------------
RATE = 0.4394                                # = 0.6 lambda_sat; the Job 3 cell rate (cell.json "rate")
CELL_S, DRAIN_S = PS.CELL_S, PS.DRAIN_S      # 600 s / 300 s, Job 3 values
N_WIN = 32
WINDOWS = (0, 8, 16, 24)                     # k / 32 of the spread trace; k = 0 / 16 are the Job 3 seed-1 / seed-2 windows
SEED_OF_K = {0: 1, 16: 2, 8: 108, 24: 124}   # pf_trace window seed: 1 / 2 reproduce Job 3 (hash AND token ids); 108 / 124 = simulator window seeds 100 + k
WINDOW_HASH = {0: "e41360b20ee4d3b5f06a3ba9189fbfdd99c09d5edbff6236dd9eb3c973dc8d7d",     # = Job 3 f0.6_s1 cell.json trace_hash
               8: "7312b5f92d932cc373dd6662edd71aca1c8481936e046bbaa81475c6789ddb5c",
               16: "e09d0e47d3b557e5606e43e2a0b4aa8b5b772b4253b2d36603da188988c1f251",   # = Job 3 f0.6_s2
               24: "a6561132f800e9e1b9ca5120293503d97862247f92127bfbcefc45681ec13e2c"}
WINDOW_N = {0: 217, 8: 252, 16: 296, 24: 271}
JOB_ROUNDS = {"A": (0, 1), "B": (2, 3)}     # round index -> window k = WINDOWS[index]

# ---- arms (PREREG sec 3): same engine bytes, env only ------------------------------------------------------------------------
ARMS = ("F0", "N3", "N6", "P")
ARM_ENV = {"F0": {},
           "N3": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_MAX_PARKED": "0", "PDMUX_PREEMPT_TAU": "0"},
           "N6": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_THETA_G": "0.1", "PDMUX_PREEMPT_TAU": "0"},
           "P": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_THETA_P": "4.0", "PDMUX_PREEMPT_THETA_G": "0.1", "PDMUX_PREEMPT_TAU": "0",
                 "PDMUX_PREEMPT_MAX_PARKED": "1"}}
# What the SERVER must report in its own boot event (preempt_pb PreemptConfig.echo) -- the env above is only the request.  F0: no controller => no boot event, no event file.
ARM_EXPECT = {"F0": None,
              "N3": {"mode": "Pb", "pb": True, "gate": False, "max_parked": 0, "tau": 0.0, "theta_p": 4.0},
              "N6": {"mode": "N6", "pb": False, "gate": True, "max_parked": 1, "tau": 0.0, "theta_g": 0.1},
              "P": {"mode": "Pd", "pb": True, "gate": True, "max_parked": 1, "tau": 0.0, "theta_p": 4.0, "theta_g": 0.1}}
ARM_ECHO_CONFIG_BASENAME = CONFIG_JSON.name
# Williams (carry-over balanced) 4x4 Latin square over (F0, N3, N6, P) = (0, 1, 2, 3): every arm once per round and once per position, every ordered neighbour pair exactly once.
LATIN_ROWS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))

# ---- Job 3 server recipe (pf_spec.server_argv) + the one patched-tree addition -------------------------------------------------
EXTRA_ARGS = ("--disable-overlap-schedule",)   # required by the Pb engine; Job 3's log shows overlap disabled too (mamba no_buffer), so the effective setting is unchanged
EXPECT_BOOT = {"chunked_prefill_size": 8192, "max_prefill_tokens": 16384, "context_len": PS.CONTEXT_LEN, "page_size": 1}

# ---- validity thresholds (PREREG sec 7) --------------------------------------------------------------------------------------
MISSING_MAX = 0.01                           # completion missing > 1 % voids the round
DEGENERATE_LO, DEGENERATE_HI = 0.10, 0.95    # F0 pooled attainment outside -> no verdict
PASS_DELTA_PP, CLASS_LOSS_PP, GUARD_LOSS_PP = 3.0, 3.0, 3.0
CLASS_MIN_N = 100
T975_DF3 = 3.182446305284263                 # t(0.975, df = 3)
BOOT_REPS = 10000
SIM_REF = {"F0": 0.768, "N6": 0.836}         # PREREG sec 8 simulator transfer check (descriptive)
SIM_TOL = 0.05
LEAK_RX = r"memory leak|Traceback|Scheduler hit an exception|out of memory|NotImplementedError|AssertionError"   # retractions are NOT a fault here (counted, section 6)
SEND_LATE_MAX_S = 1.0                        # client send lateness (|send - arrival|) above this voids the arm (Job 3 maximum: 1.7 ms)
LOCAL_EVENTS_DIR = "/tmp/sv_events"          # event log written on the container disk, copied into the raw tree when the server stops
HW_XIDS = (48, 63, 64, 74, 79, 94, 95, 119)  # the ONLY Xids that excuse a P window fault (user decision 2026-12-16): NVIDIA's catalog lists no user-application cause for them
XID_RX = r"Xid\s*\(PCI:([0-9A-Fa-f:.]+)[^)]*\):\s*(\d+)"
JOB3_F0_ATTAIN = {0: (0.733, 0.737), 16: (0.726, 0.726)}   # Job 3 measured F0 TTFT attainment at the same windows (two boots each), rev0.2 sec 8 substrate check
ABORT_WAIT_S = 60.0                          # ONE shared deadline for all outstanding requests after abort_all (pf_runner.replay waits 60 s per request: 150 stuck requests = 150 min)
PROBE_TRIES, PROBE_WAIT_S = 3, 10.0          # the end-of-window /metrics probe: a hang only when all tries fail
ARM_SUMS = "ARM_SHA256SUMS"                  # per-arm checksums written by the runner when an arm finished
EXPECTED_JOB_MIN = (120, 144)                # prediction only (PREREG sec 10), never enforced: the Job has no time limit
PORT = PS.PORT


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def file_sha256(path) -> str:
    return PT.file_sha256(path)


def window(rows: list, stats: dict, k: int) -> dict:
    """Window k of 32 at the registered rate through pf_trace.select_window (the window seed is registered in SEED_OF_K; the start fraction k / 32 is set for the call only)."""
    seed = SEED_OF_K[k]
    old = PS.WINDOW_START_FRAC.get(seed)
    PS.WINDOW_START_FRAC[seed] = k / N_WIN
    try:
        w = PT.select_window(rows, seed, RATE, stats, CELL_S)
    finally:
        if old is None:
            PS.WINDOW_START_FRAC.pop(seed, None)
        else:
            PS.WINDOW_START_FRAC[seed] = old
    return w


def plan(job: str) -> dict:
    """Rounds of one Job: [{round, k, seed, order: [arm...]}]; the Latin row of round i is LATIN_ROWS[i] (rounds 0-1 = Job A, 2-3 = Job B)."""
    rounds = []
    for i in JOB_ROUNDS[job]:
        k = WINDOWS[i]
        rounds.append({"round": i + 1, "k": k, "seed": SEED_OF_K[k], "order": [ARMS[j] for j in LATIN_ROWS[i]], "expect_hash": WINDOW_HASH[k], "expect_n": WINDOW_N[k]})
    return {"job": JOB, "part": job, "rounds": rounds, "rate": RATE, "cell_s": CELL_S, "drain_s": DRAIN_S, "arms": list(ARMS),
            "server_argv": PS.server_argv("nano", True, "", list(EXTRA_ARGS)), "arm_env": ARM_ENV}


def server_argv() -> list:
    return PS.server_argv("nano", True, "", list(EXTRA_ARGS))


def read_events_counted(path):
    """(events, n_bad_lines): a line that is not valid JSON (the scheduler was killed while writing) is skipped and counted, never raised."""
    out, bad = [], 0
    try:
        for ln in Path(path).read_text(errors="replace").splitlines():
            if not ln.strip():
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                bad += 1
    except OSError:
        pass
    return out, bad


def read_events(path) -> list:
    return read_events_counted(path)[0]


def expected_echo(arm: str):
    """The FULL parsed-config echo the server must report for an arm (every field of PreemptConfig.echo except the config path): the registered config file's values with the arm's env
    overrides applied exactly as preempt_pb.PreemptConfig.from_env does.  None for F0 (no controller)."""
    if ARM_EXPECT[arm] is None:
        return None
    js = json.loads(CONFIG_JSON.read_text())
    sm, slo = js["service_model"], js["slo"]
    env = ARM_ENV[arm]
    pb, gate = env.get("PDMUX_PREEMPT_PB") == "1", env.get("PDMUX_PREEMPT_GATE") == "1"
    e = {"mode": {(True, False): "Pb", (False, True): "N6", (True, True): "Pd"}[(pb, gate)], "pb": pb, "gate": gate,
         "theta_p": float(env.get("PDMUX_PREEMPT_THETA_P", js.get("theta_p_s", 4.0))), "tau": float(env.get("PDMUX_PREEMPT_TAU", js.get("tau_s", 0.0))),
         "max_parked": int(env.get("PDMUX_PREEMPT_MAX_PARKED", 1)), "theta_g": float(env.get("PDMUX_PREEMPT_THETA_G", js.get("theta_g_s", 0.1))),
         "b1": float(sm["b1_s_per_tok"]), "b2": float(sm["b2_s_per_tok2"]), "c0": float(sm["c0_s"]), "tpot": float(slo["tpot_s"]), "slo_k": float(slo["k"]),
         "slo_t_min": float(slo["t_min_s"]), "floor_points": [[float(a), float(b)] for a, b in sorted((float(a), float(b)) for a, b in slo["floor_points"])]}
    return e


def verify_mode(arm: str, events_path) -> dict:
    """The arm's mode as the SERVER reports it: the controller writes a `boot` event with its parsed config at the first prefill formation.  F0 (no PB / GATE) must have created no
    controller: no boot event and no event file.  Any other arm must report exactly ARM_EXPECT (and the registered config file)."""
    exp = expected_echo(arm)
    p = Path(events_path)
    ev = read_events(p) if p.exists() else []
    boots = [e for e in ev if e.get("ev") == "boot"]
    out = {"arm": arm, "expected": exp, "n_boot_events": len(boots), "ok": False, "why": ""}
    if exp is None:
        out["ok"] = (not p.exists()) and not boots
        out["why"] = "" if out["ok"] else "F0 created a preempt controller / event file"
        return out
    if len(boots) != 1:
        out["why"] = f"{len(boots)} boot events (expected exactly 1 after the warm-up prefill)"
        return out
    cfg = boots[0].get("config") or {}
    out["echo"] = {k: cfg.get(k) for k in list(exp) + ["config_path"]}
    bad = [f"{k}: server {cfg.get(k)!r} != expected {v!r}" for k, v in exp.items() if (cfg.get(k) != v if k != "floor_points" else [[float(x), float(y)] for x, y in (cfg.get(k) or [])] != v)]
    if os.path.basename(str(cfg.get("config_path", ""))) != ARM_ECHO_CONFIG_BASENAME:
        bad.append(f"config_path {cfg.get('config_path')!r} is not {ARM_ECHO_CONFIG_BASENAME}")
    out["ok"], out["why"] = (not bad), "; ".join(bad)
    return out
