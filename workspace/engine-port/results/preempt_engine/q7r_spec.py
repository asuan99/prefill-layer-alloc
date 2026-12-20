#!/usr/bin/env python3
"""Registered constants and plan of the Q7 redesign Job (closed programs c1c_fl / c2a_fl), PREREG_Q7_REDESIGN (DRAFT rev0.3 until sealed as rev1; 2026-12-20, design audits r1 / r2 GO-with-repairs, harness audit r1 repairs).
DRAFT harness, UNSEALED (Q7R_HARNESS_SHA256 is written by q7r_mkseal.sh after the PREREG is sealed as PREREG_Q7_REDESIGN_rev1_*.html).  CPU only, stdlib only.

New files only (PREREG sec 2 / design audit r1 MAJOR-6, applied more strictly): the sealed G5 files (cg_spec, cg_runner, cg_job.sh, cg_analyze, their tests, CG_HARNESS_SHA256) are imported,
never edited, so the G5 seal keeps verifying and G5 stays reproducible.  Boot env, argv, config, engine bytes = G5's C1 / C2 (cg_spec.BOOT_ENV / BOOT_EXTRA / CONFIG_JSON / EXPECT_PB_SHA256).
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
import cg_spec as S  # noqa: E402

JOB = "pdmux-q7r"
PROGRAM = {"C1": "c1c_fl", "C2": "c2a_fl"}               # FP1 = PB+GATE+COST+MAX_PARKED 1+ITER_SYNC 1 (C1), FN = GATE+COST+ITER_SYNC 0 (C2): G5's env, unchanged
ARM = {"c1c_fl": "FP1", "c2a_fl": "FN"}
BOOT_ORDER = ("C1", "C2")

# ---- PREREG sec 3 ------------------------------------------------------------------------------------------------------------------
DEC_N, DEC_PROMPT, DEC_OUT = S.FLOOD_DEC_N, S.FLOOD_DEC_PROMPT, S.FLOOD_DEC_OUT      # 4 x 512, out 300 (same as the old flood cells)
FL_VARIANTS = (("V0", 28672), ("V1", 45056), ("V2", 61440))                          # registered order; each = 8192 k + 4096
FL_OUT = 1
FL_DELAY_S = S.FLOOD_DELAY_S                                                          # +0.3 s after run_trial's t0 (the old flood reference)
FS_N, FS_LEN, FS_OUT = 4, 1024, 1
FS_AFTER_FL_S = 0.5
FS_DELAY_S = FL_DELAY_S + FS_AFTER_FL_S                                               # 0.8 s after t0
FS_SLO_S = 30.0                                                                       # deadline override (pdmux_ttft_slo_s through the spec "slo" field): closes the urgent-park path
TRIALS_PER_VARIANT = 3
REALIZED_TRIALS_MIN = 2                                                               # PASS needs >= 2 of 3 realized trials (R2)
FN_B_FRACTION = 0.9                                                                   # FN identity: B >= 0.9 F(L_FL)
FORECAST_TRIAL_MAX_S = 11.7                                                           # forecast v2: longest trial (V2)
RUN_TRIAL_WAIT_S = 900.0                                                              # cg_runner.run_trial joins the trial's requests for this long (a test reads the literal in cg_runner)

CAVEATS = (
    "C1. \"Q7-C2a_fl PASS는 FN 기한문이 기다리는 요청의 입장을 막는 분기만 확인한다. 진행 중 덩어리를 혼자 계속시키는 분기(hold_new)의 일치는 이 구도에서 드물게만 실현된다(실현 횟수는 기술값).\"",
    "C2. \"Q7-C1c_fl PASS는 '자리 빔 → 경계 정지' 분기만 확인한다. '자리 없음 → decode_park_refused' 분기는 이 구도에서 실현되지 않는다(FS 4×1024는 한 배치로 끝나 FL 정지 중에 다른 진행 중 덩어리가 생기지 않는다).\"",
    "C3. \"닫힌 배치·한 노드·decoder 4개·FL 하나의 구도다. 기한문이 서빙 부하에서 맞게 켜진다는 근거가 아니다.\"",
    "C4. \"Q7-C1c_fl PASS는 FS 기한을 30 s로 덮어써 urgent 정지 경로를 닫은 조건에서의 gate 정지 일치다. urgent 정지와 gate 정지가 경쟁하는 구도의 일치는 아니다.\"",
)

PREREG_DRAFT = "results/preempt_engine/PREREG_Q7_REDESIGN_DRAFT_2026-12-20.html"
Q7R_SEAL_PREREG_GLOB = "results/preempt_engine/PREREG_Q7_REDESIGN_rev1_*.html"     # the sealed rules: exactly one file must match at the seal
G5_RESULT = "results/preempt_engine/cg_runs/pdmux-preempt-engine-180cd92-20261219160505/analysis/CG_RESULT.json"   # R4 input (G5 C1b / C3 vs C4 / R labels)
Q7R_NEW_FILES = (
    "results/preempt_engine/q7r_spec.py", "results/preempt_engine/q7r_runner.py", "results/preempt_engine/q7r_job.sh", "results/preempt_engine/q7r_analyze.py",
    "tests/test_q7r_harness.py", "tests/test_q7r_analyze.py",
)
ENGINE_DIGEST = "scripts/bootstrap/engine_digest.py"                                 # q7r_job.sh computes the patched-tree digest with it (harness audit r1 #11; G5 left it out)
# Seal list: the new files + everything the G5 harness / analyzer sealed (the modules the new files import are a subset; a test checks a fresh interpreter's module set) + the R4 input
# + the engine digest script.
Q7R_SEAL_FILES = Q7R_NEW_FILES + tuple(S.CG_SEAL_FILES) + (G5_RESULT,) + ((ENGINE_DIGEST,) if ENGINE_DIGEST not in S.CG_SEAL_FILES else ())


def prereg_path() -> str:
    """The PREREG the plan and the analyzer cite (harness audit r1 #4): the one sealed rev1 file if exactly one matches, else the DRAFT (unsealed state only; seal_problems is then non-empty)."""
    pre = sorted(glob.glob(str(ENG / Q7R_SEAL_PREREG_GLOB)))
    return str(Path(pre[0]).relative_to(ENG)) if len(pre) == 1 else PREREG_DRAFT


def trial_id(program: str, v: int, i: int) -> str:
    return f"{program}-v{v}-{i}"


def trial_requests(v: int) -> list:
    """The trial's requests (decoders come from run_trial's decoders argument)."""
    name, L = FL_VARIANTS[v]
    reqs = [{"name": "FL", "tag": f"q7r-fl-{L}", "n": L, "out": FL_OUT, "delay": FL_DELAY_S}]
    reqs += [{"name": f"FS{j}", "tag": f"q7r-fs-{j}", "n": FS_LEN, "out": FS_OUT, "delay": FS_DELAY_S, "slo": FS_SLO_S} for j in range(FS_N)]
    return reqs


def decoders() -> dict:
    return {"n": DEC_N, "prompt": DEC_PROMPT, "out": DEC_OUT}


def trials_of(program: str) -> list:
    """Registered order: V0 x 3, V1 x 3, V2 x 3 (no shuffle; PREREG sec 3)."""
    return [{"tid": trial_id(program, v, i), "variant": v, "variant_name": FL_VARIANTS[v][0], "L_FL": FL_VARIANTS[v][1], "rep": i}
            for v in range(len(FL_VARIANTS)) for i in range(TRIALS_PER_VARIANT)]


def make_plan() -> dict:
    boots = []
    for kind in BOOT_ORDER:
        prog = PROGRAM[kind]
        boots.append({"id": kind, "kind": kind, "env": dict(S.BOOT_ENV[kind]), "extra": list(S.BOOT_EXTRA.get(kind, ())), "expect": dict(S.BOOT_EXPECT[kind]),
                      "mixed_expect": S.BOOT_MIXED_EXPECT.get(kind), "cells": [{"id": prog, "type": "closed_fl", "program": prog, "trials": trials_of(prog)}]})
    return {"job": JOB, "prereg": prereg_path(), "fl_variants": [list(x) for x in FL_VARIANTS], "fs": {"n": FS_N, "len": FS_LEN, "delay_s": FS_DELAY_S, "slo_s": FS_SLO_S},
            "fl_delay_s": FL_DELAY_S, "decoders": decoders(), "boots": boots, "server_argv": {b["id"]: S.server_argv(b["kind"]) for b in boots}}


def plan_sha(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode()).hexdigest()


def estimate_minutes(cfg: dict = None) -> float:
    """Prediction only: 2 boots x (boot 3.3 min) + 18 trials x (decoder start + forecast trial length + flush / settle 3 s)."""
    cfg = cfg or S.load_config()
    t = 2 * (2.5 + 0.5 + 0.3) * 60.0
    for _, L in FL_VARIANTS:
        t += 2 * TRIALS_PER_VARIANT * (DEC_N * S.F(cfg, DEC_PROMPT) + 0.3 + S.F(cfg, L) + FS_N * S.F(cfg, FS_LEN) + 3.0 + 3.0)
    return round(t / 60.0, 1)


def seal_problems() -> list:
    p = list(S.seal_problems())
    pre = sorted(glob.glob(str(ENG / Q7R_SEAL_PREREG_GLOB)))
    if len(pre) != 1:
        p.append(f"{len(pre)} files match {Q7R_SEAL_PREREG_GLOB} (the sealed PREREG; need exactly one)")
    if not (ENG / G5_RESULT).is_file():
        p.append(f"G5 result {G5_RESULT} missing (R4 input)")
    return p
