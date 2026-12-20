#!/usr/bin/env python3
"""Registered constants and plan of the G6 serving comparison (FN vs FP1, F0 / N3 descriptive), PREREG_G6_SERVE (DRAFT rev1.1 until sealed as PREREG_G6_SERVE_rev1_*.html; 2026-12-20,
design audits r1 NO-GO -> r2 GO-with-repairs, user decision U1).  DRAFT harness, UNSEALED (G6_HARNESS_SHA256 is written by g6_mkseal.sh after the PREREG is sealed).  CPU only, stdlib only.

New files only: the sealed G5 files (cg_spec, cg_runner, cg_analyze, their tests, CG_HARNESS_SHA256), the sealed serving harness (sv_spec, sv_runner, sv_analyze, SV_HARNESS_SHA256) and the Q7R files are
imported, never edited.  Engine bytes / config / argv = G5's serving cells (cg_spec.CONFIG_JSON, EXPECT_PB_SHA256, server_argv without BOOT_EXTRA).  FN = G5 kind C2 env, FP1 = G5 kind AB_OFF env (FP1 without
the sync): both ITER_SYNC 0 (PREREG sec 3).  One Job = one round = one window = four arms, each on a fresh server (PREREG sec 6); the Job index (1-8) picks the window and the registered order.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
ENG = HERE.parents[1]
sys.path.insert(0, str(HERE))
import cg_spec as S  # noqa: E402  (-> sv_spec -> pf_spec / pf_trace)

V, PS, PT = S.V, S.PS, S.PT
_CG_VERIFY_MODE = S.verify_mode            # the sealed function, kept before g6_runner routes cg_spec.verify_mode through dispatch_verify_mode (this process only)

JOB = "pdmux-g6"
SEED_BOOT = 20261220                          # PREREG sec 7: request-level stratified bootstrap seed (descriptive)
BOOT_REPS = 10000
CONFIG_JSON = S.CONFIG_JSON                   # preempt_config_nano_costgate_2026-12-18.json (G5's), sha in cg_spec.CONFIG_SHA256
TRACE_SHA256 = S.TRACE_SHA256
RATE = S.RATE                                 # 0.4394 req/s = 0.6 lambda_sat
CELL_S, DRAIN_S = S.CELL_S, S.DRAIN_S
N_WIN = S.N_WIN                               # 32

# ---- arms (PREREG sec 3): same engine bytes and config, env only ----------------------------------------------------------------------
ARMS = ("F0", "N3", "FN", "FP1")
JUDGED = ("FN", "FP1")                        # pair A = FP1 - FN
KIND = {a: f"G6_{a}" for a in ARMS}           # boot kinds registered into cg_spec.BOOT_ENV / BOOT_EXPECT of THIS process only (g6_runner); cg_spec.py's bytes are not changed
ARM_OF_KIND = {v: k for k, v in KIND.items()}
ARM_ENV = {
    "F0": {},                                                                                                   # no PB / GATE -> no controller (from_env returns None)
    "N3": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_MAX_PARKED": "0", "PDMUX_PREEMPT_ITER_SYNC": "0"},
    "FN": dict(S.BOOT_ENV["C2"]),                                                                               # GATE 1, COST 1, ITER_SYNC 0
    "FP1": dict(S.BOOT_ENV["AB_OFF"]),                                                                          # PB 1, GATE 1, COST 1, MAX_PARKED 1, ITER_SYNC 0
}
ARM_EXPECT = {
    "F0": None,                                                                                                 # no boot event, no event file
    "N3": {"mode": "Pb", "pb": True, "gate": False, "max_parked": 0, "cost_use": None, "iter_sync": False},
    "FN": dict(S.BOOT_EXPECT["C2"]),
    "FP1": dict(S.BOOT_EXPECT["AB_OFF"]),
}
EXPECT_BOOT = dict(S.EXPECT_BOOT)

# ---- windows (PREREG sec 4 / 6) -------------------------------------------------------------------------------------------------------
WINDOWS = (0, 4, 8, 12, 16, 20, 24, 28)       # even k / 32; Job r (1-8) runs WINDOWS[r - 1]


def window_seed(k: int) -> int:
    """sv_spec's seeds where the earlier serving Jobs ran the window (k = 0 / 16 -> 1 / 2 = Job 3's windows; 8 / 24 -> 108 / 124), else the 100 + k convention of cg_spec / ps_windows."""
    return V.SEED_OF_K.get(k, S.window_seed(k))


WINDOW_HASH = {
    0: V.WINDOW_HASH[0], 8: V.WINDOW_HASH[8], 16: V.WINDOW_HASH[16], 24: V.WINDOW_HASH[24],
    4: "afda9761d232bb60c6caa79805cae744235521bb3d2a4292ae40498bf9826cbc",
    12: "ddf887d2cc861463956483616647fc61f7b92c0d8169fc3480823dd2cb8e87c2",
    20: "c0064e9b8d534129310631b95c4f2017925cc8dfd8e36e4974ea9ebe866c8e31",
    28: "c31a29bd5eda7fc8af873ce2207af71a724dfc78bb182d3cb833ad3dc4598f01",
}   # 4 / 12 / 20 / 28: computed 2026-12-20 from the local trace copy (sha b8cbb061...) with window() below; a test recomputes them when the trace is present
WINDOW_N = {0: V.WINDOW_N[0], 8: V.WINDOW_N[8], 16: V.WINDOW_N[16], 24: V.WINDOW_N[24], 4: 227, 12: 284, 20: 250, 28: 300}


def window(rows: list, stats: dict, k: int) -> dict:
    """Window k of 32 at the registered rate (start fraction k / 32 set for the call only; same mechanism as sv_spec.window / cg_spec.window)."""
    seed = window_seed(k)
    old = PS.WINDOW_START_FRAC.get(seed)
    PS.WINDOW_START_FRAC[seed] = k / N_WIN
    try:
        w = PT.select_window(rows, seed, RATE, stats, PS.CELL_S)
    finally:
        if old is None:
            PS.WINDOW_START_FRAC.pop(seed, None)
        else:
            PS.WINDOW_START_FRAC[seed] = old
    return w


# ---- arm order (PREREG sec 6 table: two 4 x 4 Williams squares, the second with FN <-> FP1) ----------------------------------------------
JOB_ORDER = {
    1: ("FN", "FP1", "F0", "N3"),
    2: ("FP1", "N3", "FN", "F0"),
    3: ("N3", "F0", "FP1", "FN"),
    4: ("F0", "FN", "N3", "FP1"),
    5: ("FP1", "FN", "F0", "N3"),
    6: ("FN", "N3", "FP1", "F0"),
    7: ("N3", "F0", "FN", "FP1"),
    8: ("F0", "FP1", "N3", "FN"),
}
JOBS = tuple(sorted(JOB_ORDER))


def job_window(j: int) -> int:
    return WINDOWS[j - 1]


# ---- judgment constants (PREREG sec 6 / 7) --------------------------------------------------------------------------------------------
TPOT_S = S.TPOT_S                             # scoring TPOT 69.03 ms (config slo.tpot_s), fixed
TIGHTEN = (0.98, 0.95)                        # descriptive re-scoring (sec 5 (i))
N_ROUNDS = 8
MIN_VALID_ROUNDS = 6                          # < 6 (= 3/4 of 8) -> NO_COMPARISON
RERUN_BUDGET = 1                              # re-runs per infrastructure-lost job index (PREREG sec 7-1, user decision 2026-12-20, harness audit r2 R1); --final only after it is spent
T_JUDGE = {5: 3.163381449748624, 6: 2.9686866841534654, 7: 2.8412442485882106}    # t(0.9875, df): the ONLY judged interval level (97.5 % two-sided)
T_95 = {5: 2.570581835636314, 6: 2.4469118511449692, 7: 2.3646242515927844}       # t(0.975, df): first-token label / overall guardrail (separate family)
HEADLINE_PP = 3.0
GUARD_LOSS_PP = 3.0
CLASS_MIN_N = 100
GUARD_CLASSES = ("ALL", "S", "XL")
DEGENERATE_LO, DEGENERATE_HI = 0.10, 0.95
MISSING_MAX = 0.01
SEND_LATE_MAX_S = V.SEND_LATE_MAX_S
HW_XIDS = V.HW_XIDS
REPLAY_REF = {"F0": (42.49, 76.35), "N3": (42.39, 84.45), "FN": (69.10, 73.20), "FP1": (74.68, 75.82)}   # replay "both" / first-token % on the SAME 8 windows (k = 0, 4, ..., 28) pooled, no error [유도]
# (harness audit r1 #5: g6_replay_ref.py -> analysis_g6_replay_ref.json, the sealed baseline_sim code per window; its 16-window pooling reproduces BASELINE_eval_0.4394.json exactly)
REPLAY_REF_16 = {"F0": (43.3, 76.9), "N3": (43.1, 84.7), "FN": (67.8, 72.0), "FP1": (72.9, 74.4)}   # PREREG sec 3 table (16 even windows pooled), kept for reference only
REPLAY_TOL_PP = 5.0
JOB3_F0_ATTAIN = V.JOB3_F0_ATTAIN             # k = 0 / 16
PW_CAP_BIT = 0x4                              # SW power cap in clocks_throttle_reasons.active

CAVEATS = (
    "A-1 \"동기화 없는 재개 꼬리는 재지 않았다(미측정 위험). FP1 − FN 결과는 재개 꼬리 ≲1.1×일 때만 Q10 예보와 뜻이 맞는다(Q10 FP1_ABOVE는 PLAUSIBLE, G5 결과 감사 r1).\"",
    "A-2 \"FP1 − FN은 정지 가능·θ_g의 B 분기·θ_p 식 셋을 함께 바꾼다(설계 감사 C5). 차이를 정지 하나의 효과로 쓰지 않는다.\"",
    "A-3 기판: \"단일 VESSL 노드들(GPU UUID로 센 노드 수를 적는다), 클럭 고정 불가, SW power cap 0x4가 측정 창의 상당 부분.\"",
    "A-4 \"고정 창 8개·한 부하·한 trace의 값이다. 게이트 2의 변화 trace 요구를 선행 서빙 PREREG 선례(고정 창, 창 안 짝)로 대체했다 — 부하 변화에 대한 주장 없음.\"",
    "A-5 \"FN·FP1의 '둘 다'는 채점 TPOT에서만 정의되며, 5 % 조임 재채점에서 FP1−FN 부호가 뒤집힌다[유도].\"",
)
RESULT_FIRST_LINES = (
    "Q10 FP1_ABOVE는 PLAUSIBLE(조건부). 예보 불일치: 측정 분포에 꼬리가 없었다(1.2 이상 1/585).",
    "\"둘 다\"는 한 번 주 지표에서 내렸다가 식 arm이 움직이는 것을 본 뒤 다시 주 지표로 올린 이력이 있다(RESULT_COST_RULE_2026-12-17.html).",
)
RESUME_TAIL = "동기화 없는(ITER_SYNC 0) 서빙의 재개 덩어리 시간 꼬리는 재지 않았다(미측정 위험, 라벨 없음)."

# ---- seal ----------------------------------------------------------------------------------------------------------------------------
PREREG_DRAFT = "results/preempt_engine/PREREG_G6_SERVE_DRAFT_2026-12-20.html"
G6_SEAL_PREREG_GLOB = "results/preempt_engine/PREREG_G6_SERVE_rev1_*.html"
G6_NEW_FILES = (
    "results/preempt_engine/g6_spec.py", "results/preempt_engine/g6_runner.py", "results/preempt_engine/g6_job.sh", "results/preempt_engine/g6_analyze.py",
    "tests/test_g6_harness.py", "tests/test_g6_analyze.py",
    "results/preempt_engine/g6_replay_ref.py", "results/preempt_engine/analysis_g6_replay_ref.json",
)
ENGINE_DIGEST = "scripts/bootstrap/engine_digest.py"
EXTRA_SEAL = ("results/preempt_engine/sv_analyze.py", "results/preempt_engine/pg_analyze.py", "results/preempt_engine/pg_spec.py", ENGINE_DIGEST)   # imported by g6_analyze (sv_analyze -> pg_analyze -> pg_spec); the digest script runs in g6_job.sh
G6_SEAL_FILES = G6_NEW_FILES + tuple(S.CG_SEAL_FILES) + tuple(f for f in EXTRA_SEAL if f not in S.CG_SEAL_FILES)


def prereg_path() -> str:
    pre = sorted(glob.glob(str(ENG / G6_SEAL_PREREG_GLOB)))
    return str(Path(pre[0]).relative_to(ENG)) if len(pre) == 1 else PREREG_DRAFT


def seal_problems() -> list:
    p = list(S.seal_problems())
    for k in WINDOWS:
        if WINDOW_HASH.get(k) is None or WINDOW_N.get(k) is None:
            p.append(f"WINDOW_HASH / WINDOW_N [{k}] not set")
    pre = sorted(glob.glob(str(ENG / G6_SEAL_PREREG_GLOB)))
    if len(pre) != 1:
        p.append(f"{len(pre)} files match {G6_SEAL_PREREG_GLOB} (the sealed PREREG; need exactly one)")
    return p


# ---- plan -----------------------------------------------------------------------------------------------------------------------------
def server_argv() -> list:
    return S.server_argv(KIND["FN"])          # no BOOT_EXTRA for G6 kinds = the serving argv (Job 3 recipe + --disable-overlap-schedule), as G5's R / AB_OFF boots


def boot_id(j: int, arm: str) -> str:
    return f"J{j}_{arm}"


def make_plan(j: int) -> dict:
    if j not in JOB_ORDER:
        raise ValueError(f"job index {j!r} not in 1..8")
    k = job_window(j)
    cell = {"id": f"w{k}", "type": "g6_window", "k": k, "seed": window_seed(k), "expect_hash": WINDOW_HASH.get(k), "expect_n": WINDOW_N.get(k)}
    boots = [{"id": boot_id(j, a), "kind": KIND[a], "arm": a, "pos": i, "env": dict(ARM_ENV[a]), "extra": [], "expect": ARM_EXPECT[a], "mixed_expect": None, "cells": [dict(cell)]}
             for i, a in enumerate(JOB_ORDER[j])]
    return {"job": JOB, "job_index": j, "k": k, "order": list(JOB_ORDER[j]), "prereg": prereg_path(), "rate": RATE, "cell_s": CELL_S, "drain_s": DRAIN_S, "boots": boots,
            "server_argv": server_argv(), "config": CONFIG_JSON.name}


def plan_sha(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode()).hexdigest()


def estimate_minutes() -> float:
    """Prediction only (PREREG sec 11): 4 cells x (boot 2.5 + warm-up 0.5 + flush 0.1 + window 10 + drain <= 5 (typical 0.3) + stop 0.3) + setup 8."""
    return round(4 * (2.5 + 0.5 + 0.1 + CELL_S / 60.0 + 0.3 + 0.3) + 8.0, 1)


# ---- mode check -------------------------------------------------------------------------------------------------------------------------
def verify_mode(kind: str, events_path) -> dict:
    """The arm as the SERVER reports it.  F0: no controller -> no event file and no boot event.  Other arms: cg_spec.verify_mode against ARM_EXPECT (every echoed field, cost block, iter_sync, config name)."""
    arm = ARM_OF_KIND.get(kind, kind)
    if ARM_EXPECT.get(arm) is None:
        p = Path(events_path)
        ev = V.read_events(p) if p.exists() else []
        boots = [e for e in ev if e.get("ev") == "boot"]
        ok = (not p.exists()) and not boots
        return {"kind": kind, "arm": arm, "expected": None, "n_boot_events": len(boots), "ok": ok, "why": "" if ok else "F0 created a preempt controller / event file"}
    kd = KIND[arm]
    if kd in S.BOOT_EXPECT:
        raise RuntimeError(f"cg_spec.BOOT_EXPECT already has {kd}")
    S.BOOT_EXPECT[kd] = dict(ARM_EXPECT[arm])            # visible only for this call (cg_spec.expected_echo reads BOOT_EXPECT[kind]); removed again so G5 code iterating the table never sees a G6 kind
    try:
        out = _CG_VERIFY_MODE(kd, events_path)
    finally:
        S.BOOT_EXPECT.pop(kd, None)
    out["arm"] = arm
    return out


def dispatch_verify_mode(kind: str, events_path) -> dict:
    """What g6_runner installs as cg_spec.verify_mode in its own process: G6 kinds -> verify_mode above, every other kind -> the sealed cg_spec function unchanged."""
    return verify_mode(kind, events_path) if kind in ARM_OF_KIND else _CG_VERIFY_MODE(kind, events_path)


def file_sha256(path) -> str:
    return PT.file_sha256(path)
