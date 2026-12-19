#!/usr/bin/env python3
"""Registered constants and plan of the cost-formula-protection GPU gate Job (collection side): PREREG_COSTGATE_GATE rev1.1 (2026-12-19), re-audit r2 applied.
Sealed 2026-12-19 (CG_HARNESS_SHA256); not submitted.  CPU only, stdlib only.  Collection only -- there is no analyzer in this file set (cg_analyze comes after the PREREG is sealed).

Reuses by import (edits none of them): sv_spec (-> pf_spec / pf_trace: Mooncake window builder, trace sha, server argv), pg_spec is NOT imported (its seeds / config are PG's own).

Every value that the PREREG leaves open is a PLACEHOLDER and is listed by seal_problems(); a sealed Job (cg_job.sh, PDMUX_CG_SEALED=1) refuses to run while the list is non-empty:
  WINDOW_HASH (odd windows), CONFIG_SHA256.  (J-3 S2 values: registered as variants C1A_S2_VARIANTS / C1B_S2_VARIANTS, user decision 2026-12-19 (다).)
EXPECT_PB_SHA256 is fixed (engine module after the B-1 repair, commit 5db7dc1d); it is the ONLY source of that value: cg_job.sh reads it through `cg_runner.py pb-sha`.
SEAL_NOTES / CG_SEAL_FILES at the end of the constants are the seal note lines and the CG_HARNESS_SHA256 list (sealed 2026-12-19 by cg_mkseal.sh).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
ENG = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sv_spec as V  # noqa: E402  (puts results/preempt on sys.path: pf_spec, pf_trace)

PS, PT = V.PS, V.PT

JOB = "pdmux-costgate"
SEED_ORDER = 20261218                         # PREREG sec 3-1 / 3-2 / 3-3: window order, L trial order, A/B on-off order (+ window number)
SEED_PROBE = 20261219                         # PREREG sec 3-5: probe c order (and, here, the order of the M1 groups)
SEED_PROMPT = 20261218                        # deterministic prompt token ids (tag -> ids), same in every boot
SEED_BOOT = 20261218                          # Q10 / Q1 bootstrap seed (analysis side; recorded for completeness)

CONFIG_JSON = HERE / "preempt_config_nano_costgate_2026-12-18.json"
CONFIG_SHA256 = "6e54097e0ff34afac1832dd3625ed0427d184615e67b6d4b275284886b30d52e"   # sealed 2026-12-19 (sha256 of CONFIG_JSON; the file is also in the seal list)
ENGINE_DIGEST_PREEMPT = V.ENGINE_DIGEST_PREEMPT   # 8a1443fc... (patched tree; PREREG sec 2: scheduler patch sha f963279e unchanged)
EXPECT_PB_SHA256 = "90d06dadc503dd35c92c7369d1b1019858c331b2063a27974e79fbc4777793ac"   # sha256 of src/multiplex/preempt_pb.py after the B-1 repair (5db7dc1d); a test compares it to the file; the single source (cg_job.sh reads it via `cg_runner.py pb-sha`)
TRACE_SHA256 = PS.TRACE_SHA256                # b8cbb061...
PORT = PS.PORT                                # (the runner always reads PS.PORT at call time so that tests can move it)

# ---- load (PREREG sec 3-1) -------------------------------------------------------------------------------------------------
RATE = V.RATE                                 # 0.4394 req/s = 0.6 lambda_sat
CELL_S, DRAIN_S = PS.CELL_S, PS.DRAIN_S       # 600 s window, <= 300 s drain, then abort_all
N_WIN = V.N_WIN                               # 32: window k starts at trace fraction k / 32
ALL_ODD_K = tuple(range(1, 32, 2))


def window_order() -> tuple:
    """random.Random(20261218).shuffle([1, 3, ..., 31]) -- PREREG sec 3-1 gives [31, 13, 17, 5, 3, 7, 11, 15, 21, 29, 23, 9, 19, 27, 1, 25]; the first 14 are used."""
    ks = list(ALL_ODD_K)
    random.Random(SEED_ORDER).shuffle(ks)
    return tuple(ks)


R_WINDOW_ORDER_REGISTERED = (31, 13, 17, 5, 3, 7, 11, 15, 21, 29, 23, 9, 19, 27, 1, 25)   # the PREREG's own printed list (checked against window_order() by a test)
R_N = 14
R_WINDOWS = R_WINDOW_ORDER_REGISTERED[:R_N]
AB_WINDOWS = R_WINDOWS[:2]                    # (31, 13): the A/B 'on' cell is the R cell of the same window, the 'off' cell is a second boot of the same window
TPOT_S = 0.06902750000000152                  # scoring constant (config slo.tpot_s)
K_SLO = 5

# Odd-window trace seed convention (checked 2026-12-19): ps_windows.window(k, rate) builds window k with trace seed 100 + k and start fraction k / N_WIN; sv_spec.SEED_OF_K uses the
# same 100 + k for k = 8, 24 (108, 124) and a test reproduces sv's registered hashes for k = 8 and 24 through THIS function (so the odd windows share the registered convention).
# The request ids are `s{seed}r{row}` (pf_trace.select_window), part of the trace hash.
def window_seed(k: int) -> int:
    return 100 + k


WINDOW_HASH = {
    3: "ec3d49975deb21781ea0c9943dc59de50215c5bf5fad156518f536319229a6c9",
    5: "92a7bd725cbcfbaf1ceb186ecd1f0f8120c11005e29df9d3f69a7d80c9eda2e0",
    7: "978badb852e841a6be91a5335f60e878241030589bedece97d0d041e864f8951",
    9: "1a543b66e05d057abbe8c3d8607dcdcc686b41bb2ebeb7e176d1a3f73292a834",
    11: "851877e75f2bff2e25070524a6476c6d491ea588b1307fd2d00ee3696dfeb83f",
    13: "a33ecaad5d863b3ff6b26bb985ebfd60b881e50798f7b800082324fe4e2aead0",
    15: "c69c6d1e5850d4aec2b0d177bc619e22dde270589afec4f9e02a9a136953c4ed",
    17: "b5dc44f0f97b12698c253f594ec7d59b889004ce92477020ad77a8a31320b959",
    19: "4429f04fd9d05f7e8957585b662b9c2f45fc57a4734af2675d7c3bd6d6d3dd48",
    21: "8c137206af32230a3eb7c5c92fe2a9060f418e2e70caee232f596d1a902c5d4b",
    23: "c389141072e3fc2bee1c4944dd42581f01145537f5cf0ed78d712d74dda74ae1",
    27: "93ebce4fea5c86ac8188adf7b87c6e2e8c77ba8448cee6442e1017fd36cd5962",
    29: "0821ddf1f81c381639ee611fcfb5a0a50f696a4cf97372ee64d57f0d9e3f2f1b",
    31: "221132b01349570e2e12413582d008cb9876fff597de7f78cdd1e0f4dade7b78",
}   # sealed 2026-12-19: `cg_runner.py preflight --trace <trace b8cbb061...> --print-registry` (odd windows, seed 100 + k)
WINDOW_N = {3: 192, 5: 248, 7: 241, 9: 213, 11: 276, 13: 238, 15: 266, 17: 237, 19: 273, 21: 298, 23: 246, 27: 287, 29: 261, 31: 286}   # sealed 2026-12-19: request counts of the same windows


def window(rows: list, stats: dict, k: int) -> dict:
    """Window k of 32 at the registered rate through pf_trace.select_window (window seed 100 + k, start fraction k / 32 set for the call only; same mechanism as sv_spec.window)."""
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


def ab_order(k: int) -> str:
    """Order inside an A/B window: 'on_first' or 'off_first', random.Random(20261218 + k)."""
    return "on_first" if random.Random(SEED_ORDER + k).random() < 0.5 else "off_first"


# ---- server (PREREG sec 2) ---------------------------------------------------------------------------------------------------
EXTRA_ARGS = V.EXTRA_ARGS                     # --disable-overlap-schedule (required by the Pb engine; as the serving Jobs)
MIXED_ARG = "--enable-mixed-chunk"            # SGLang v0.5.10 server_args.py:5444 (store_true), used only by boot M1; scheduler.py:906-909 sets is_mixed_chunk = chunked_prefill_size and enable_mixed_chunk
DECODE_LOG_ARGS = ("--decode-log-interval", "1")   # closed boots only (PG G-cells read '#running-req' of every decode iteration); R / M / L boots keep the serving-Job argv
EXPECT_BOOT = dict(V.EXPECT_BOOT)             # chunked_prefill_size 8192, max_prefill_tokens 16384, context_len 131072, page_size 1
LOCAL_EVENTS_DIR = "/tmp/cg_events"           # container-local disk; copied into the raw tree at every cell end and at the server stop
LEAK_RX = V.LEAK_RX
ABORT_WAIT_S = V.ABORT_WAIT_S

# ---- boot kinds: env only differs (PREREG sec 3) -----------------------------------------------------------------------------
# ITER_SYNC per closed boot (user decision 2026-12-19, PREREG "하네스 작성 뒤 사용자 결정" (1)): C1 = "1" (the J-3 signature is read from iter_comp, which exists only with ITER_SYNC=1); C2-C4 = "0"
# (C3/C4 are a pair: same setting).  A test pins both values; flipping either is a registration change.
C_ITER_SYNC = "0"                             # C2-C4
BOOT_ENV = {
    "C1": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_MAX_PARKED": "1", "PDMUX_PREEMPT_ITER_SYNC": "1"},
    "C2": {"PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_ITER_SYNC": C_ITER_SYNC},
    "C3": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST_LOG": "1", "PDMUX_PREEMPT_MAX_PARKED": "1"},
    "C4": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_MAX_PARKED": "1"},
    "M1": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_MAX_PARKED": "0", "PDMUX_PREEMPT_ITER_SYNC": "1"},
    "M0": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_MAX_PARKED": "0", "PDMUX_PREEMPT_ITER_SYNC": "1"},
    "L": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_MAX_PARKED": "0", "PDMUX_PREEMPT_ITER_SYNC": "1"},
    "R": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_MAX_PARKED": "1", "PDMUX_PREEMPT_ITER_SYNC": "1"},   # FP1
    "AB_OFF": {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_GATE": "1", "PDMUX_PREEMPT_COST": "1", "PDMUX_PREEMPT_MAX_PARKED": "1", "PDMUX_PREEMPT_ITER_SYNC": "0"},  # FP1 without the sync
}
BOOT_EXTRA = {"C1": DECODE_LOG_ARGS, "C2": DECODE_LOG_ARGS, "C3": DECODE_LOG_ARGS, "C4": DECODE_LOG_ARGS, "M1": (MIXED_ARG,)}
# What the SERVER's own boot event must show (PreemptConfig.echo): mode / pb / gate / max_parked, cost.use (cost | log), iter_sync.
BOOT_EXPECT = {
    "C1": {"mode": "Pd", "pb": True, "gate": True, "max_parked": 1, "cost_use": "cost", "iter_sync": True},
    "C2": {"mode": "N6", "pb": False, "gate": True, "max_parked": 1, "cost_use": "cost", "iter_sync": False},
    "C3": {"mode": "Pd", "pb": True, "gate": True, "max_parked": 1, "cost_use": "log", "iter_sync": False},
    "C4": {"mode": "Pd", "pb": True, "gate": True, "max_parked": 1, "cost_use": None, "iter_sync": False},
    "M1": {"mode": "Pb", "pb": True, "gate": False, "max_parked": 0, "cost_use": None, "iter_sync": True},
    "M0": {"mode": "Pb", "pb": True, "gate": False, "max_parked": 0, "cost_use": None, "iter_sync": True},
    "L": {"mode": "Pb", "pb": True, "gate": False, "max_parked": 0, "cost_use": None, "iter_sync": True},
    "R": {"mode": "Pd", "pb": True, "gate": True, "max_parked": 1, "cost_use": "cost", "iter_sync": True},
    "AB_OFF": {"mode": "Pd", "pb": True, "gate": True, "max_parked": 1, "cost_use": "cost", "iter_sync": False},
}
BOOT_MIXED_EXPECT = {"M1": "True", "M0": "False", "L": "False"}   # ServerArgs dump enable_mixed_chunk.  M0 and L run in the engine's order-only mode, where validate() ALLOWS mixed chunk (B-1 repair): only this
                                                                  # check keeps the flag out of them.  The other kinds are rejected by validate() itself (a test pins that); SGLang default is False

# ---- closed cells C (PREREG sec 3-4; PG constants where the PREREG says "PG's definition") -----------------------------------
L_LEN, L_OUT = 32768, 64
S1_LEN, S1_OUT = 8192, 1                      # one chunk: parks L for exactly one iteration
S2_LEN, S2_OUT = 2048, 16                     # joins L in the resume iteration (S2 + L's 6144 remainder, J-3)
S1_DELAY_S = 0.4                              # PG S_DELAY_S
S_SLACK_MARGIN_S = 2.0                        # PG: S1 deadline override = P_hat(S1) + c0 + margin
# J-3 / B-2 (user decision 2026-12-19 (다)): S2 variants run on the GPU in this registered order; the analyzer judges Q8 on the FIRST variant
# whose valid-TEST signature (iter_comp: S2 2048 + L 6144 in one resume iteration, kind parked) is realized in >= 3 trials -- selection by
# realization only, never by the output comparison.  (send delay s, deadline override margin s; deadline = P_hat(S2) + c0 + margin)
C1A_S2_VARIANTS = ((1.2, 3.0), (1.2, 4.0), (1.2, 2.0))
# C1b (K=1 refuse): S2 (len, send delay s, margin s).  The first three use a short S2 so that should_park's s_i(S1) > P_hat(S2) can hold under the
# cost theta_p (audit r1 B-2: with S2 8192, P_hat 0.917 > s_i 0.499); the last is the PG K1 value.  Judged on the first variant with >= 2 of 3
# trials showing refuse(why=max_parked) (the registered C1b criterion), by realization only.
C1B_S2_VARIANTS = ((2048, 2.3, 1.0), (2048, 2.3, 0.8), (2048, 2.3, 1.3), (8192, 1.5, 2.0))
S2_DEADLINE_PLACEHOLDER = False
C1A_REF_REPS, C1A_TEST_TRIES = 3, 5           # REF_solo x 3 each for L and S2; TEST tries (valid TEST >= 3 needed, the analyzer decides validity)
K1_REPS = 3                                   # C1b: L + S1(32768, +0.4) + S2(variant), 3 trials per variant
K1_S1_LEN, K1_S1_DELAY_S = 32768, 0.4                        # S2 of C1b: C1B_S2_VARIANTS
FLOOD_DEC_N, FLOOD_DEC_PROMPT, FLOOD_DEC_OUT = 4, 512, 300     # PG G6 / G3 shape
FLOOD_N, FLOOD_LEN, FLOOD_DELAY_S, FLOOD_REPS = 12, 1024, 0.3, 3
CELL_DONE_STATUSES = ("OK", "PROBES_SHORT")   # a cell with one of these statuses gets DONE; PROBES_SHORT = every probe sent finished, fewer than planned were sent (decoder rounds ran out): shortfall recorded, never re-run silently
CLOSED_PROGRAM = {"C1": ("c1a", "c1b", "c1c"), "C2": ("c2a",), "C3": ("c1a", "c1b", "c1c"), "C4": ("c1a", "c1b", "c1c")}

# ---- mixed-iteration cells M (PREREG sec 3-5) ---------------------------------------------------------------------------------
M_NR = (0, 1, 8, 16, 32, 56)                  # nr = 0: prefill-only iterations, one group (no decoder context)
M_CTX = (2048, 8192, 16384)
M_PROBE_C = (128, 256, 320, 384, 448, 512, 1024, 2048, 8192)
M_PROBES_PER_C = 30
M_DEC_OUT = 8192                              # user decision 2026-12-19 (was 4096: decoders ended mid-probe at nr 56 x 16k); KV 56 x (16k + 8k) ~ 1.34M < 1,702,371
M_DEC_MARGIN_TOK = 8                          # a round ends when a decoder is within this many tokens of its max_new (or finished): later probes would see n_running < nr
M_MAX_ROUNDS = 3                              # decoder rounds per group.  Between rounds cc.settle() runs (/flush_cache answers 200 only when idle -> the radix cache IS flushed), so a new round re-prefills its decoders
M_READY_TIMEOUT_S = 900.0
M_SETTLE_S = 1.0                              # after all decoders produced >= 2 tokens (and before the first probe)
Q12_DEC_N, Q12_DEC_CTX, Q12_DEC_OUT = 16, 2048, 1024   # user decision 2026-12-19 (was 256: decoders ended before the 15 s probe train)
Q12_PROBE_N, Q12_PROBE_LO, Q12_PROBE_HI, Q12_PROBE_STEP, Q12_PROBE_OUT = 30, 256, 2048, 64, 32
Q12_INTERVAL_S = 0.5
Q12_REF_REPS = 3
L_LENS = (32768, 49152, 65536)
L_PER_LEN, L_OUT_TOK = 12, 64


# ---- prompts ---------------------------------------------------------------------------------------------------------------------
# ---- seal list and seal notes (harness audit r1, 2026-12-19; sealed 2026-12-19 by cg_mkseal.sh) ------------------------------------------------------------------
# Files whose bytes decide what this Job measures: everything cg_spec / cg_runner import (a test lists the modules a fresh interpreter loads and requires each to be in this list) + the config + the PREREG +
# the harness tests.  Paths relative to workspace/engine-port (the `sha256sum -c` working directory of cg_job.sh).  CG_HARNESS_SHA256 is written from this list at the seal (after the tree is final).
CG_SEAL_FILES = (
    "results/preempt_engine/cg_spec.py", "results/preempt_engine/cg_runner.py", "results/preempt_engine/cg_job.sh", "tests/test_cg_harness.py",
    "results/preempt_engine/sv_spec.py", "results/preempt_engine/sv_runner.py",
    "results/preempt/pf_spec.py", "results/preempt/pf_runner.py", "results/preempt/pf_trace.py", "results/preempt/pf_logparse.py", "results/preempt/pf_rules.py", "results/preempt/pf_analyze.py",
    "results/xfer_time/xt_runner.py", "results/xfer_time/xt_spec.py", "scripts/costmodel/analytic_terms.py",
    "results/preempt_engine/preempt_config_nano_costgate_2026-12-18.json",
    # analyzer audit r1 B-1 (2026-12-19): the analyzer, the Q10 replay, their tests, every repo module a fresh interpreter loads for them (a test lists them) and the tracked inputs
    # the replay reads (a test lists the files one replay opens).  The git-ignored Job 3 idle.json files are recorded by sha256 in the Q10 output (raw_inputs_sha256).
    "results/preempt_engine/cg_analyze.py", "tests/test_cg_analyze.py",
    "results/preempt_sim/cg_q10_replay.py", "results/preempt_sim/kpark_sim.py", "results/preempt_sim/cost_rule_sim.py", "results/preempt_sim/posthoc_engine_retune.py",
    "results/preempt_sim/ps_engine.py", "results/preempt_sim/ps_run.py", "results/preempt_sim/ps_gate.py", "results/preempt_sim/ps_load.py", "results/preempt_sim/ps_metrics.py",
    "results/preempt_sim/ps_policy.py", "results/preempt_sim/ps_views.py",
    "results/preempt_sim/ps_windows.py",   # analyzer audit r2 N-1: ps_run.window() imports it inside the function (late); the seal test collects sys.modules AFTER one run_arm / one analyze
    "results/preempt_sim/ps_config.json", "results/preempt_sim/out_2026-12-14/coeffs_job2.json", "results/preempt_sim/out_2026-12-17/coeffs_job3_policy.json",
)
CG_SEAL_PREREG_GLOB = "results/preempt_engine/PREREG_COSTGATE_GATE_rev1_*.html"   # the sealed rules: exactly one file must match at the seal

# Candidate lines for the seal note (the user decides what goes into the sealed note; none of this is a registered rule yet).
SEAL_NOTES = [
    "PDMUX_CG_BOOTS (--boots) is for a re-run only: cg_runner.py refuses it unless the raw dir already has a PLAN.json or --resume-from is given.  A partial run is never a way to leave a boot out of the first Job.",
    "Q9 / Q12 FAIL are counted over every boot run of every Job (isolated, FAILED and re-run boots included); a re-run never erases a FAIL: --resume-from carries the whole boots/ directory, every failed or unverified "
    "cell directory and the origin RUN_DONE / PROGRESS / PLAN / substrate files (origin_jobs/<job>/).",
    "M1 group order: ONE rng (seed 20261219) first shuffles the 16 groups, then each group's 270-probe sequence in that shuffled order (m1_groups); the order is part of PLAN.json.  The groups are not blocked by nr.",
    "C1 / C3 / C4 closed cell c1a: the trial order (refL / refS2 / test) is seeded by (20261218, program) only -- the boot id is NOT in the seed, so the three boots run the SAME order.",
    "M cell shortfall: a group that sent every probe it started without error but ran out of decoder rounds (PROBES_SHORT) is DONE with shortfall = {planned, sent}; the per-layer table is in RUN_DONE.json probe_table; "
    "a short layer is not re-run (or, when re-run, the node is a covariate).",
    "Radix cache between M rounds is flushed by settle(); the decoder prompts are re-prefilled in every round.",
    "TEST_MODE + TEST_RUN refuses when a GPU is visible (ABORT_TEST_GPU, rc 16).",
    "EXPECT_PB_SHA256 has one source (cg_spec.py); the installed module and the install sidecar runtime_source_manifest.sha256.preempt_engine (preempt_pb_sha256=) must both equal it (rc 20 otherwise).",
    "Summary files of the Job (harness_check.txt, seal_check.json, preflight*.txt/json, nvidia_smi_q.txt, image_preflight.txt) are copied into raw/summary/ before SHA256SUMS; /metrics is stored before and after every cell.",
]


def prompt_ids(tag: str, n: int) -> list:
    """Deterministic pseudo-random token ids (range 1000..99999) of length n for a tag; same tag -> same prompt in every boot of every Job (no prefix sharing between different tags)."""
    rng = random.Random(f"{SEED_PROMPT}:{tag}")
    return rng.choices(range(1000, 100000), k=n)


def load_config() -> dict:
    return json.loads(CONFIG_JSON.read_text())


def F(cfg: dict, n: float) -> float:
    sm = cfg["service_model"]
    return sm["b1_s_per_tok"] * n + sm["b2_s_per_tok2"] * n * n


def s_slo(cfg: dict, n: int, margin: float = S_SLACK_MARGIN_S) -> float:
    return F(cfg, n) + cfg["service_model"]["c0_s"] + margin


# ---- M1 groups / probe schedule ---------------------------------------------------------------------------------------------------
def m1_groups(nr_list=M_NR, ctx_list=M_CTX, c_list=M_PROBE_C, per_c=M_PROBES_PER_C, seed=SEED_PROBE) -> list:
    """Groups in execution order: [{gid, nr, ctx, probes: [c, ...]}].  One rng (seed 20261219): the group ORDER is shuffled first (a drift would otherwise be confounded with nr), then each group's
    probe sequence (per_c copies of every c) is shuffled in that order.  nr = 0 is a single group (ctx None)."""
    groups = []
    for nr in nr_list:
        if nr == 0:
            groups.append({"gid": "g_nr0", "nr": 0, "ctx": None})
        else:
            groups += [{"gid": f"g_nr{nr}_ctx{cx}", "nr": nr, "ctx": cx} for cx in ctx_list]
    rng = random.Random(seed)
    rng.shuffle(groups)
    for g in groups:
        seq = [c for c in c_list for _ in range(per_c)]
        rng.shuffle(seq)
        g["probes"] = seq
    return groups


def q12_probe_lengths(n=Q12_PROBE_N) -> list:
    rng = random.Random(f"{SEED_PROBE}:q12")
    choices = list(range(Q12_PROBE_LO, Q12_PROBE_HI + 1, Q12_PROBE_STEP))
    return [rng.choice(choices) for _ in range(n)]


def q12_prompts(dec_n=Q12_DEC_N, probe_n=Q12_PROBE_N) -> list:
    """The 46 scene requests [{name, kind, tag, n, out}] (names are boot-independent so M1 / M0 / REF_solo use the same prompts)."""
    out = [{"name": f"D{i}", "kind": "decoder", "tag": f"q12-dec-{i}", "n": Q12_DEC_CTX, "out": Q12_DEC_OUT} for i in range(dec_n)]
    out += [{"name": f"P{j}", "kind": "probe", "tag": f"q12-probe-{j}", "n": n, "out": Q12_PROBE_OUT} for j, n in enumerate(q12_probe_lengths(probe_n))]
    return out


def l_trials(lens=L_LENS, per_len=L_PER_LEN, seed=SEED_ORDER) -> list:
    """36 (length x prompt) trials in a seed-20261218 random order."""
    items = [{"L": L, "i": i, "tag": f"L-{L}-{i}"} for L in lens for i in range(per_len)]
    random.Random(seed).shuffle(items)
    for k, it in enumerate(items):
        it["trial"] = k
    return items


# ---- plan ----------------------------------------------------------------------------------------------------------------------------
def server_argv(kind: str) -> list:
    extra = list(EXTRA_ARGS) + list(BOOT_EXTRA.get(kind, ()))
    return PS.server_argv("nano", True, "", extra)


def _cell(cid: str, typ: str, **kw) -> dict:
    d = {"id": cid, "type": typ}
    d.update(kw)
    return d


def make_plan(m_groups=None, r_windows=None, ab_windows=None, l_spec=None, q12=None, c_reps=None) -> dict:
    """The whole Job in execution order.  The keyword overrides exist for the CPU tests (small shapes); the registered plan is make_plan() without arguments.
    boot = {id, kind, env, extra (argv), expect, cells: [{id, type, ...}]}"""
    r_windows = tuple(R_WINDOWS if r_windows is None else r_windows)
    ab_windows = tuple(AB_WINDOWS if ab_windows is None else ab_windows)
    groups = m1_groups() if m_groups is None else m_groups
    boots = []

    def add(bid, kind, cells):
        boots.append({"id": bid, "kind": kind, "env": dict(BOOT_ENV[kind]), "extra": list(BOOT_EXTRA.get(kind, ())), "expect": dict(BOOT_EXPECT[kind]),
                      "mixed_expect": BOOT_MIXED_EXPECT.get(kind), "cells": cells})
    for kind in ("C1", "C2", "C3", "C4"):
        add(kind, kind, [_cell(c, "closed", program=c) for c in CLOSED_PROGRAM[kind]])
    add("M1", "M1", [_cell(g["gid"], "m_group", **g) for g in groups] + [_cell("q12", "q12_scene")])
    add("M0", "M0", [_cell("q12", "q12_scene"), _cell("ref_solo", "ref_solo", reps=Q12_REF_REPS)])
    add("L", "L", [_cell("L_all", "long", trials=l_trials() if l_spec is None else l_spec)])
    for k in r_windows:
        win = {"k": k, "seed": window_seed(k), "expect_hash": WINDOW_HASH.get(k), "expect_n": WINDOW_N.get(k)}
        on = ("R_w%d" % k, "R", [_cell("w%d" % k, "window", sync="on", **win)])
        pair = [on]
        if k in ab_windows:
            off = ("ABOFF_w%d" % k, "AB_OFF", [_cell("w%d" % k, "window", sync="off", **win)])
            pair = [on, off] if ab_order(k) == "on_first" else [off, on]
        for bid, kind, cells in pair:
            add(bid, kind, cells)
    plan = {"job": JOB, "seed_order": SEED_ORDER, "seed_probe": SEED_PROBE, "rate": RATE, "cell_s": CELL_S, "drain_s": DRAIN_S, "tpot_s": TPOT_S,
            "r_windows": list(r_windows), "ab_windows": list(ab_windows), "ab_order": {str(k): ab_order(k) for k in ab_windows}, "boots": boots,
            "server_argv": {b["id"]: server_argv(b["kind"]) for b in boots}}
    return plan


def plan_sha(plan: dict) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True, default=str).encode()).hexdigest()


def plan_counts(plan: dict) -> dict:
    boots = plan["boots"]
    cells = [(b["id"], c) for b in boots for c in b["cells"]]
    n_probe = sum(len(c["probes"]) for _, c in cells if c["type"] == "m_group")
    n_probe_le_1024 = sum(sum(1 for x in c["probes"] if x <= 1024) for _, c in cells if c["type"] == "m_group")
    return {"boots": len(boots), "cells": len(cells), "boots_by_kind": {k: sum(1 for b in boots if b["kind"] == k) for k in sorted({b["kind"] for b in boots})},
            "m1_groups": sum(1 for _, c in cells if c["type"] == "m_group"), "m1_probes": n_probe, "m1_probes_c_le_1024": n_probe_le_1024,
            "q12_probes_per_boot": Q12_PROBE_N, "windows": [c["k"] for _, c in cells if c["type"] == "window"],
            "l_trials": sum(len(c["trials"]) for _, c in cells if c["type"] == "long")}


# ---- placeholders ---------------------------------------------------------------------------------------------------------------------
def seal_problems() -> list:
    """Values that must be fixed before a sealed run.  Empty list = nothing open."""
    p = []
    if CONFIG_SHA256 is None:
        p.append("CONFIG_SHA256 not set")
    if EXPECT_PB_SHA256 is None:
        p.append("EXPECT_PB_SHA256 (module sha after the B-1 commit) not set")
    for k in R_WINDOWS:
        if WINDOW_HASH.get(k) is None:
            p.append(f"WINDOW_HASH[{k}] not set")
        if WINDOW_N.get(k) is None:
            p.append(f"WINDOW_N[{k}] not set")
    if S2_DEADLINE_PLACEHOLDER:
        p.append("J-3 S2 variants not registered")
    return p


# ---- boot echo ------------------------------------------------------------------------------------------------------------------------
def expected_echo(kind: str) -> dict:
    """The parsed-config echo the server must report (from the registered config file + the boot's env, as preempt_pb.PreemptConfig.from_env resolves it)."""
    js = load_config()
    sm, slo, dm = js["service_model"], js["slo"], js["decode_model"]
    ex = BOOT_EXPECT[kind]
    e = {"mode": ex["mode"], "pb": ex["pb"], "gate": ex["gate"], "theta_p": float(js.get("theta_p_s", 4.0)), "tau": float(js.get("tau_s", 0.0)),
         "max_parked": ex["max_parked"], "theta_g": float(js.get("theta_g_s", 0.1)), "b1": float(sm["b1_s_per_tok"]), "b2": float(sm["b2_s_per_tok2"]), "c0": float(sm["c0_s"]),
         "tpot": float(slo["tpot_s"]), "slo_k": float(slo["k"]), "slo_t_min": float(slo["t_min_s"]),
         "floor_points": [[float(a), float(b)] for a, b in sorted((float(a), float(b)) for a, b in slo["floor_points"])]}
    if ex["cost_use"] is not None:
        e["cost"] = {"use": ex["cost_use"], "margin": float(js["cost_margin"]), "a0": float(dm["a0_s"]), "a1": float(dm["a1_s_per_req"]), "a2": float(dm["a2_s_per_tok"])}
    if ex["iter_sync"]:
        e["iter_sync"] = True
    return e


def read_events_counted(path):
    return V.read_events_counted(path)


def verify_mode(kind: str, events_path) -> dict:
    """The boot's mode as the SERVER reports it (exactly one `boot` event after the warm-up prefills): every field of expected_echo, the cost block (use / margin / a0-a2), iter_sync (absent == False),
    the config file name.  No boot event or more than one -> not ok."""
    exp = expected_echo(kind)
    p = Path(events_path)
    ev = V.read_events(p) if p.exists() else []
    boots = [e for e in ev if e.get("ev") == "boot"]
    out = {"kind": kind, "expected": exp, "n_boot_events": len(boots), "ok": False, "why": ""}
    if len(boots) != 1:
        out["why"] = f"{len(boots)} boot events (expected exactly 1 after the warm-up prefill)"
        return out
    cfg = boots[0].get("config") or {}
    out["echo"] = {k: cfg.get(k) for k in list(exp) + ["config_path"]}
    bad = []
    for k, v in exp.items():
        got = cfg.get(k)
        if k == "floor_points":
            got = [[float(x), float(y)] for x, y in (got or [])]
        elif k == "cost":
            got = {kk: (got or {}).get(kk) for kk in v}
        if got != v:
            bad.append(f"{k}: server {got!r} != expected {v!r}")
    if "cost" not in exp and cfg.get("cost"):
        bad.append(f"cost block present ({cfg.get('cost')!r}) but the boot kind has no COST / COST_LOG")
    if "iter_sync" not in exp and cfg.get("iter_sync"):
        bad.append("iter_sync reported but the boot kind has no ITER_SYNC")
    if os.path.basename(str(cfg.get("config_path", ""))) != CONFIG_JSON.name:
        bad.append(f"config_path {cfg.get('config_path')!r} is not {CONFIG_JSON.name}")
    out["ok"], out["why"] = (not bad), "; ".join(bad)
    return out


# ---- time model (prediction only, never enforced) ------------------------------------------------------------------------------------
def estimate_minutes(plan: dict, cfg: dict = None) -> dict:
    """Minutes by boot kind from the registered service / decode model + fixed overheads (boot 2.5 min + warm-up 0.5 + stop 0.3; 3 s flush / settle per closed trial; 0.25 s client + scheduler overhead
    per probe).  A prediction for the report, not a rule; the PREREG's own table is 350-370 min."""
    cfg = cfg or load_config()
    dm = cfg["decode_model"]
    step = lambda b, ctx: dm["a0_s"] + dm["a1_s_per_req"] * b + dm["a2_s_per_tok"] * ctx   # noqa: E731
    boot_min = 2.5 + 0.5 + 0.3
    out = {}

    def add(kind, minutes):
        out[kind] = out.get(kind, 0.0) + minutes
    for b in plan["boots"]:
        t = boot_min
        for c in b["cells"]:
            if c["type"] == "closed":
                p = c["program"]
                if p == "c1a":
                    t += (C1A_REF_REPS * (F(cfg, L_LEN) + L_OUT * step(1, L_LEN) + 3) + C1A_REF_REPS * (F(cfg, S2_LEN) + 3)
                          + len(C1A_S2_VARIANTS) * C1A_TEST_TRIES * (F(cfg, L_LEN) + F(cfg, S1_LEN) + F(cfg, S2_LEN) + L_OUT * step(3, L_LEN) + 3)) / 60.0
                elif p == "c1b":
                    t += len(C1B_S2_VARIANTS) * K1_REPS * (F(cfg, L_LEN) + F(cfg, K1_S1_LEN) + F(cfg, 8192) + L_OUT * step(3, L_LEN) + 3) / 60.0
                else:
                    t += FLOOD_REPS * (FLOOD_DEC_N * F(cfg, FLOOD_DEC_PROMPT) + FLOOD_DEC_OUT * step(FLOOD_DEC_N, 600) + 3) / 60.0
            elif c["type"] == "m_group":
                nr, cx = c["nr"], c["ctx"] or 0
                prep = nr * F(cfg, cx) + 5.0
                probes = sum(F(cfg, x) + 0.25 + step(nr, nr * cx) for x in c["probes"])
                t += (prep + probes + 15.0) / 60.0
            elif c["type"] == "q12_scene":
                t += (Q12_DEC_N * F(cfg, Q12_DEC_CTX) + Q12_DEC_OUT * step(Q12_DEC_N, 40000) + 5.0) / 60.0
                t += (Q12_PROBE_N * Q12_INTERVAL_S + 10.0) / 60.0
            elif c["type"] == "ref_solo":
                per_pass = Q12_DEC_N * (F(cfg, Q12_DEC_CTX) + Q12_DEC_OUT * step(1, Q12_DEC_CTX) + 3) + Q12_PROBE_N * (0.4 + Q12_PROBE_OUT * step(1, 1500) + 3)
                t += c["reps"] * per_pass / 60.0
            elif c["type"] == "long":
                t += sum(F(cfg, x["L"]) + L_OUT_TOK * step(1, x["L"]) + 3 for x in c["trials"]) / 60.0
            elif c["type"] == "window":
                t += (CELL_S + 90.0) / 60.0
        add(b["kind"], t)
    out["total"] = sum(v for k, v in out.items())
    out["setup_preflight"] = 9.0
    out["total_with_setup"] = out["total"] + out["setup_preflight"]
    return {k: round(v, 1) for k, v in out.items()}


def file_sha256(path) -> str:
    return PT.file_sha256(path)
