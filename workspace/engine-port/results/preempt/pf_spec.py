#!/usr/bin/env python3
"""Registered constants, plan, command builders and time model of the preemption-frequency + retraction-cost Job
(PREREG_PREEMPT_FREQ rev1, audits r1+r2 applied, SEALED 2026-12-03).  CPU only; starts nothing.

Three stages, one single-GPU SGLang unified server per boot (SGLang defaults: chunked prefill, memory fraction and running-request cap automatic):
  ladder  prior ladder (Nano, radix ON): arrival rate up the grid until the waiting-request count of the second half of a cell trends upward -> lambda_sat.
  freq    cells of PREREG sec 3: {Nano radix ON, Nano radix OFF, a31 radix ON} x {0.6, 0.9, 1.2} lambda_sat x seeds {1, 2}, 2 boots per config.
  retract forced retraction (PREREG sec 7): Nano, radix ON / OFF, SGLANG_TEST_RETRACT=1 INTERVAL 64 (128 when the retraction windows overlap), lengths 1k..126,976.
Every value marked PROPOSED is NOT fixed by the draft: it is this harness's proposal and has to be confirmed (or replaced) at the seal.
Paths are lexical (os.path.abspath), never Path.resolve(): in the Job results/ is a symlink to the volume.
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
XT_DIR = HERE.parent / "xfer_time"                     # lexical sibling (results/xfer_time): copied into the volume with the rest of results/
sys.path.insert(0, str(XT_DIR))
sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
import xt_spec as XS  # noqa: E402
import analytic_terms as AT  # noqa: E402

JOB = "PREEMPT"
SEED = 20261203
SEALED_ENV = "PDMUX_PREEMPT_SEALED"
TEST_ENV = "PDMUX_PREEMPT_TEST_MODE"
STAGES = ("retract", "ladder", "freq", "capsep")        # execution order inside one Job (PREREG sec 7: the forced-retraction part runs before the frequency part);
                                                       # capsep = PREREG_PREEMPT_CAPSEP rev0 (2026-12-04): running-request cap separation, radix OFF, cap 174 vs 58
DEFAULT_STAGES = ("retract", "ladder", "freq")         # capsep audit r1 MINOR 7: an empty stage selection means the rev1 stages (capsep is only ever named explicitly)

# ---- workload (PREREG sec 2) --------------------------------------------------------------------------------------------
TRACE_SHA256 = "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df"
TRACE_ROWS = 12031
TRACE_SOURCE = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl"
TRACE_DEFAULT_REL = "raw/mooncake/conversation_trace.jsonl"      # PROPOSED: under ${HF_HOME:-/data/hf}; the file is staged by hand (never in the repository); PDMUX_PREEMPT_TRACE overrides
BLOCK_TOKENS = 512                                     # Mooncake hash_ids block size
TOKEN_LO, TOKEN_HI = 1000, 30000                       # random token id range (as xt_spec.make_prompt)
SPREAD_LAST_GAP_MS = 3000                              # the last timestamp group is spread over this gap (as blocking_sim.py)
CONTEXT_LEN = 131072                                   # PROPOSED: Nano max context (config); boot log context_len must equal it (boot check) -- requests with input + output > this are excluded and counted
CELL_S = 600.0                                         # PREREG sec 3 "셀 600초"
DRAIN_S = 300.0                                        # PROPOSED: after the last arrival the cell waits this long for outstanding requests, then aborts them (counted, never dropped silently)
SEEDS = (1, 2)                                         # PREREG sec 3 "seed 2"
LADDER_SEED = 0                                        # the ladder uses its own window / token seed (independent of the judged cells)
WINDOW_START_FRAC = {0: 0.25, 1: 0.0, 2: 0.5}          # PROPOSED: seed -> start of the replayed trace window as a fraction of the trace duration (window = CELL_S x rate scale trace-seconds)

# ---- configs / cells (PREREG sec 3) --------------------------------------------------------------------------------------
CONFIGS = {"n_on": {"model": "nano", "radix": True, "role": "judge"},
           "n_off": {"model": "nano", "radix": False, "role": "descriptive-control"},
           "a31_on": {"model": "a31", "radix": True, "role": "descriptive"}}
# ---- cap separation (PREREG_PREEMPT_CAPSEP rev0, 2026-12-04) ------------------------------------------------------------------
# Both arms: Nano, radix OFF, Mamba slots pinned to 174 (= the automatic value of every Job 1 boot on this image: mamba_full_memory_ratio 0.9, mem_fraction 0.836) so the
# KV pool is the same in both arms; the only difference is the running-request cap.  With radix OFF and an explicit --max-mamba-cache-size the engine keeps the slot count
# (model_runner_kv_cache_mixin.py:217-221, the explicit branch comes before the "max_running_requests sizes the Mamba pool" branch :222-229) and caps
# max_running_requests at min(user value, estimate, slots // 1) (:857-875).
CAPSEP_SLOTS = 174
CAPSEP_CONFIGS = {"n_off_c174": {"model": "nano", "radix": False, "role": "capsep", "max_running": None, "expect_cap": 174},
                  "n_off_c58": {"model": "nano", "radix": False, "role": "capsep", "max_running": 58, "expect_cap": 58}}
CAPSEP_LOW_CAP = 58                                    # = Job 3 (n_on) automatic cap 174 // 3
CAPSEP_PARTS = {"A": ("n_off_c174", "n_off_c58"), "B": ("n_off_c58", "n_off_c174")}   # two Jobs, each holds one boot of BOTH arms (counterbalanced order)
CAPSEP_POOL_TOL = 0.0                                  # capsep audit r1 MINOR 3: the KV pool is sized before the running-request cap (mixin :406 after :857-875), so both arms must report
                                                       # the SAME max_total_num_tokens inside a Job; any difference withholds the comparison (and is reported)
ALL_CONFIGS = {**CONFIGS, **CAPSEP_CONFIGS}


def config_of(name: str) -> dict:
    return ALL_CONFIGS[name]


def extra_server_args(config: str) -> list:
    """Server arguments beyond the registered common set: only the capsep configs carry any (rev1 configs: none, so their argv is byte-identical to the sealed rev1)."""
    c = CAPSEP_CONFIGS.get(config)
    if not c:
        return []
    a = ["--max-mamba-cache-size", str(CAPSEP_SLOTS)]
    if c["max_running"] is not None:
        a += ["--max-running-requests", str(c["max_running"])]
    return a


FRACS = (0.6, 0.9, 1.2)                                # of lambda_sat
JUDGED_FRACS = (0.6, 0.9)                              # PREREG sec 5: target cells of the label
N_BOOTS_FREQ = 2                                       # PREREG sec 3 "부팅 2"
MIN_RUNS = 4                                           # gate 3 (n >= 4): a judged cell needs this many valid (boot, seed) runs, else the label is withheld (ADDED, not in the draft)

# ---- prior ladder (PREREG sec 3: rule fixed by the draft, grid / length / interval method are PROPOSED) -----------------------
LADDER_BASE = 0.30                                     # PROPOSED: req/s of the first ladder rung
LADDER_FACTOR = 1.25                                   # PROPOSED: geometric rung spacing (resolution of lambda_sat = one rung)
LADDER_N = 11                                          # PROPOSED: rungs 0.30 .. 2.79 req/s
LADDER_CELL_S = CELL_S                                 # PROPOSED: same length as a judged cell (second half = 300 s)
SAT_BIN_S = 10.0                                       # PROPOSED: waiting-count samples are averaged into bins of this length before the slope fit
SAT_BLOCK = 3                                          # PROPOSED: moving-block bootstrap, block of 3 consecutive bins (autocorrelated queue series)
SAT_BOOT = 2000
SAT_ALPHA = 0.05                                       # 95 % interval: lower bound > 0 saturates (the draft rule)
SAT_MIN_BINS = 15                                      # PROPOSED: fewer bins in the second half -> NO_DATA (never "saturated" by default)
SAT_SEED = 20261203

# ---- verdict (PREREG sec 5) ----------------------------------------------------------------------------------------------
FOLD_PCT = 1                                           # "접음": both fractions < 1 % in both target cells
KEEP_PCT = 5                                           # "유지": either fraction >= 5 % in either target cell
SURGE_FACTOR = 3.0                                     # PROPOSED: "입장 대기 급증" = p95 admission wait at 0.9 lambda_sat >= this x that at 0.6 ...
SURGE_MIN_S = 5.0                                      # PROPOSED: ... and >= this many seconds
SHORT_MAX, LONG_MIN = 2048, 32768                      # PREREG sec 5: short (< 2k) request arriving while a long (> 32k) request is in prefill: TTFT as a descriptive value
AUX_TTFT_MULT, AUX_ITL_MULT = 3.0, 2.0                 # auxiliary SLO (PREREG sec 4): TTFT <= 3 x idle TTFT of the same length, request ITL p95 <= 2 x idle decode step
IDLE_LENGTHS = (1024, 4096, 16384, 32768, 65536, 126976)   # PROPOSED: idle (no-load) calibration lengths, interpolated for the other lengths
IDLE_REPS = {1024: 3, 4096: 3, 16384: 3, 32768: 2, 65536: 2, 126976: 1}   # PROPOSED
IDLE_OUT = 64

# ---- forced retraction (PREREG sec 7) ------------------------------------------------------------------------------------
RT_LENGTHS = (1024, 4096, 16384, 32768, 65536, 126976)
RT_CONC = 8
RT_CONC_FALLBACK = 4                                   # PREREG: when 8 do not fit in the token pool -> 4, disclosed
RT_OUT = 512
RT_INTERVALS = (64, 128)
RT_PASSES = {"warm": 1, "meas": 2}
RT_BOOTS_PER_RADIX = 2                                 # forced boots per radix setting
RT_CONTROL_BOOTS_PER_RADIX = 1                         # same arguments, switch off
RT_IDS_COMPARED = 128                                  # first output tokens compared forced vs control
RT_OVERLAP_MAX = 0.10                                  # PROPOSED: share of re-admission windows overlapping another window above which INTERVAL 128 is run for that (radix, length)
RT_RADIX = ("on", "off")
FOLLOWUP_LENGTHS = (65536, 126976)                     # audit r1 M6 (main-session decision 2026-12-03): INTERVAL 128 follow-up boots run Job-internally only for these two lengths
                                                       # (2 boots per radix setting, worst case counted in the Job 1 cap); any other length that trips the overlap rule is recorded
                                                       # as "follow-up needed" in RUN_DONE.json (separate-Job candidate), never run inside Job 1
MEM_USE_LIMIT = 0.85                                   # PROPOSED: concurrency fits when n x (L + out) <= this x pool tokens (as xl_spec.MEM_USE_LIMIT)

# ---- failure handling ----------------------------------------------------------------------------------------------------
MAX_ATTEMPTS = 2                                       # boot attempts per boot, only while no measured cell / pass of the boot has completed
MAX_REBOOTS_TOTAL = 3                                  # Job-wide
READY_MARK = XS.READY_MARK
BOOT_TIMEOUT_S = 900.0
FLUSH_TRIES = 4                                        # audit r1 M4: /flush_cache answers 400 while any request is pending (http_server.py:720-733); retried this many times, FLUSH_WAIT_S apart
FLUSH_WAIT_S = 2.0
FLUSH_TIMEOUT_S = 30.0                                 # HTTP timeout of one flush call
REQUEST_TIMEOUT_S = 1800.0                             # a retracted 126,976-token request at overload can wait a long time; the drain rule ends cells first
HOST, PORT = XS.HOST, XS.UNIFIED_PORT
LOG_ENV = {"SGLANG_LOG_MS": "1", "SGLANG_LOG_FORWARD_ITERS": "1", "TZ": "UTC"}     # ms stamps; the analysis reads log stamps as UTC (as xg_spec)
FORCE_ENV_NAMES = ("SGLANG_TEST_RETRACT", "SGLANG_TEST_RETRACT_INTERVAL")
CAP_FACTOR = 1.3
HARD_CAP_PRINCIPLE_MIN = 360                           # operating principle: one Job <= 360 min; a longer selection is refused unless PDMUX_PREEMPT_ALLOW_LONG=1


# ---- helpers -------------------------------------------------------------------------------------------------------------
def sha(obj) -> str:
    return XS.sha(obj)


def ladder_rates() -> list:
    return [round(LADDER_BASE * LADDER_FACTOR ** k, 4) for k in range(LADDER_N)]


def lambda_in_grid(x) -> bool:
    """Audit r1 M2: a lambda_sat handed in from outside must be an element of the registered ladder (its value is a rung rate, never a free number)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return any(abs(v - r) <= 1e-9 for r in ladder_rates())


def freq_rates(lambda_sat: float) -> dict:
    """{fraction: absolute req/s}; the same absolute rates are used for every config (PREREG sec 3)."""
    return {f: round(f * lambda_sat, 4) for f in FRACS}


# ---- commands ------------------------------------------------------------------------------------------------------------
def server_argv(model: str, radix: bool, variant_dir: str = "", extra=()) -> list:
    """`python -m sglang.launch_server ...` arguments (without the interpreter).  SGLang defaults for chunked prefill, memory fraction and running-request cap;
    the pins are the ones every earlier Job on this image used (flashinfer, bf16, piecewise cuda graph off = decode cuda graph stays ON, seed 1)."""
    a = ["-m", "sglang.launch_server"] + XS.model_args(model, variant_dir) + [
        "--trust-remote-code", "--dtype", "bfloat16", "--attention-backend", "flashinfer", "--random-seed", str(XS.SEED_SERVER),
        "--disable-piecewise-cuda-graph", "--host", HOST, "--port", str(PORT), "--enable-metrics", "--enable-request-time-stats-logging"]
    if not radix:
        a.append("--disable-radix-cache")
    return a + list(extra)


def server_env(base: dict, cache_root: str, retract_interval=None) -> dict:
    """Job env minus secrets and PDMUX_* knobs (xt_spec.server_env), log-stamp env, per-boot caches.  The forced-retraction switches are removed first and set
    only for a forced boot, so a frequency boot can never inherit them from the Job environment."""
    env = XS.server_env({k: v for k, v in base.items() if k not in FORCE_ENV_NAMES}, None, cache_root)
    env.update(LOG_ENV)
    if retract_interval is not None:
        env["SGLANG_TEST_RETRACT"] = "1"
        env["SGLANG_TEST_RETRACT_INTERVAL"] = str(int(retract_interval))
    return env


# ---- plan ----------------------------------------------------------------------------------------------------------------
def _boot(boot_id, stage, config, idx, pos, program, retract_interval=None, radix_label=None, role=None):
    c = ALL_CONFIGS[config]
    return {"boot_id": boot_id, "stage": stage, "config": config, "idx": idx, "pos": pos, "model": c["model"], "radix": c["radix"],
            "retract_interval": retract_interval, "role": role, "program": program}


def make_plan() -> dict:
    """The FULL plan (all stages, all configs); `select` filters it.  Cells carry the symbolic fraction of lambda_sat, so the plan sha does not depend on the ladder."""
    rng = random.Random(f"{JOB}:{SEED}")
    boots = []
    pos = 0
    # -- retract: per radix setting 2 forced boots + 1 control, boot order shuffled; length order shuffled per boot
    items = [(r, kind, i) for r in RT_RADIX for kind, n in (("forced", RT_BOOTS_PER_RADIX), ("control", RT_CONTROL_BOOTS_PER_RADIX)) for i in range(n)]
    for r, kind, i in rng.sample(items, len(items)):
        lens = rng.sample(list(RT_LENGTHS), len(RT_LENGTHS))
        prog = [{"kind": "warm"}] + [{"kind": "rt_len", "L": L, "interval": RT_INTERVALS[0] if kind == "forced" else None} for L in lens]
        cfg = "n_on" if r == "on" else "n_off"
        boots.append(_boot(f"PF_rt_{r}_{kind}{i}", "retract", cfg, i, pos, prog, RT_INTERVALS[0] if kind == "forced" else None, role=kind))
        pos += 1
    # -- ladder
    boots.append(_boot("PF_ladder", "ladder", "n_on", 0, pos, [{"kind": "warm"}, {"kind": "idle"}, {"kind": "ladder"}]))
    pos += 1
    # -- freq: 3 configs x 2 boots in seeded random order; the 6 (fraction, seed) cells of a boot in seeded random order
    items = [(c, i) for c in CONFIGS for i in range(N_BOOTS_FREQ)]
    for c, i in rng.sample(items, len(items)):
        cells = [(f, s) for f in FRACS for s in SEEDS]
        rng.shuffle(cells)
        prog = [{"kind": "warm"}, {"kind": "idle"}] + [{"kind": "cell", "frac": f, "seed": s} for f, s in cells]
        boots.append(_boot(f"PF_{c}_b{i}", "freq", c, i, pos, prog))
        pos += 1
    # -- capsep (PREREG_PREEMPT_CAPSEP rev0): its own rng stream, appended after the rev1 boots, so the rev1 part of the plan is unchanged
    rc = random.Random(f"{JOB}:{SEED}:capsep")
    for part, order in CAPSEP_PARTS.items():
        for c in order:
            cells = [(f, s) for f in FRACS for s in SEEDS]
            rc.shuffle(cells)
            prog = [{"kind": "warm"}, {"kind": "idle"}] + [{"kind": "cell", "frac": f, "seed": s} for f, s in cells]
            b = _boot(f"PF_{c}_{part}", "capsep", c, 0 if part == "A" else 1, pos, prog)
            b["part"] = part
            boots.append(b)
            pos += 1
    return {"job": JOB, "seed": SEED, "boots": boots,
            "registered": {"CELL_S": CELL_S, "DRAIN_S": DRAIN_S, "SEEDS": list(SEEDS), "FRACS": list(FRACS), "CONFIGS": {k: dict(v) for k, v in CONFIGS.items()},
                           "N_BOOTS_FREQ": N_BOOTS_FREQ, "LADDER": {"rates": ladder_rates(), "cell_s": LADDER_CELL_S, "bin_s": SAT_BIN_S, "block": SAT_BLOCK,
                                                                      "boot": SAT_BOOT, "alpha": SAT_ALPHA},
                           "RT": {"lengths": list(RT_LENGTHS), "conc": RT_CONC, "out": RT_OUT, "intervals": list(RT_INTERVALS), "passes": RT_PASSES,
                                  "overlap_max": RT_OVERLAP_MAX},
                           "VERDICT": {"fold_pct": FOLD_PCT, "keep_pct": KEEP_PCT, "judged_fracs": list(JUDGED_FRACS), "min_runs": MIN_RUNS,
                                       "surge_factor": SURGE_FACTOR, "surge_min_s": SURGE_MIN_S},
                           "TRACE": {"sha256": TRACE_SHA256, "rows": TRACE_ROWS, "context_len": CONTEXT_LEN, "window_start_frac": {str(k): v for k, v in WINDOW_START_FRAC.items()}},
                           "CAPSEP": {"slots": CAPSEP_SLOTS, "configs": {k: dict(v) for k, v in CAPSEP_CONFIGS.items()}, "parts": {k: list(v) for k, v in CAPSEP_PARTS.items()},
                                      "pool_tol": CAPSEP_POOL_TOL, "low_cap": CAPSEP_LOW_CAP}}}


def select(plan: dict, stages=None, configs=None, parts=None) -> dict:
    """The sub-plan of the chosen stages / configs, boots in their plan order.  A forced-retraction selection by config picks the radix side (n_on -> on, n_off -> off).
    a31_on has no retract boots (PREREG sec 7 is Nano only), so selecting it alone for stage retract is empty and refused."""
    stages = list(stages or DEFAULT_STAGES)
    configs = list(configs or CONFIGS)
    out = [b for b in plan["boots"] if b["stage"] in stages and b["config"] in configs and (b["stage"] != "capsep" or not parts or b.get("part") in parts)]
    sel = {"stages": stages, "configs": configs}
    if parts:
        sel["parts"] = list(parts)
    return {**plan, "boots": out, "selection": sel}


def selection_problems(stages, configs, parts=None) -> list:
    out = []
    for s in stages:
        if s not in STAGES:
            out.append(f"unknown stage {s}")
    for c in configs:
        if c not in ALL_CONFIGS:
            out.append(f"unknown config {c}")
    for p in parts or []:
        if p not in CAPSEP_PARTS:
            out.append(f"unknown capsep part {p}")
    if not out and "ladder" in stages and "n_on" not in configs:
        out.append("stage ladder needs config n_on")
    if not out and "capsep" in stages:
        # PREREG_PREEMPT_CAPSEP rev0: a capsep Job runs exactly one part with BOTH arms and nothing else (the comparison closes inside the Job)
        if list(stages) != ["capsep"]:
            out.append("stage capsep runs alone in its Job")
        if sorted(configs) != sorted(CAPSEP_CONFIGS):
            out.append(f"stage capsep needs exactly the configs {sorted(CAPSEP_CONFIGS)}")
        if not parts or len(parts) != 1:
            out.append("stage capsep needs exactly one part (A or B)")
    if not out and any(c in CAPSEP_CONFIGS for c in configs) and "capsep" not in stages:
        out.append("capsep configs run only in stage capsep")
    if not out and parts and "capsep" not in stages:
        out.append("a capsep part without stage capsep")
    if not out and not select(make_plan(), stages, configs, parts)["boots"]:
        out.append("selection is empty")
    return out


def plan_problems(plan: dict) -> list:
    out = []
    boots = plan["boots"]
    ids = [b["boot_id"] for b in boots]
    if len(set(ids)) != len(ids):
        out.append("duplicate boot ids")
    if sorted(b["pos"] for b in boots) != list(range(len(boots))):
        out.append("boot positions are not 0..n-1")
    if len(SEEDS) != len(set(SEEDS)) or LADDER_SEED in SEEDS:
        out.append("ladder seed must differ from the judged seeds")
    for s in (LADDER_SEED,) + tuple(SEEDS):
        if s not in WINDOW_START_FRAC:
            out.append(f"seed {s} has no window start")
    if len({WINDOW_START_FRAC[s] for s in (LADDER_SEED,) + tuple(SEEDS)}) != 1 + len(SEEDS):
        out.append("seeds must have distinct window starts")
    lad = [b for b in boots if b["stage"] == "ladder"]
    if len(lad) != 1 or lad[0]["config"] != "n_on" or not lad[0]["radix"]:
        out.append("exactly one ladder boot, Nano radix ON")
    for c in CONFIGS:
        fb = [b for b in boots if b["stage"] == "freq" and b["config"] == c]
        if len(fb) != N_BOOTS_FREQ:
            out.append(f"{c}: {len(fb)} freq boots != {N_BOOTS_FREQ}")
        for b in fb:
            cells = sorted((s_["frac"], s_["seed"]) for s_ in b["program"] if s_["kind"] == "cell")
            if cells != sorted((f, s) for f in FRACS for s in SEEDS):
                out.append(f"{b['boot_id']}: cells != FRACS x SEEDS")
            if b["retract_interval"] is not None:
                out.append(f"{b['boot_id']}: a frequency boot must not carry the forced-retraction switch")
            if [s_["kind"] for s_ in b["program"][:2]] != ["warm", "idle"]:
                out.append(f"{b['boot_id']}: warm-up and idle calibration must precede the cells")
    for r in RT_RADIX:
        cfg = "n_on" if r == "on" else "n_off"
        rb = [b for b in boots if b["stage"] == "retract" and b["config"] == cfg]
        nf = sum(1 for b in rb if b["retract_interval"] is not None)
        nc = sum(1 for b in rb if b["retract_interval"] is None)
        if (nf, nc) != (RT_BOOTS_PER_RADIX, RT_CONTROL_BOOTS_PER_RADIX):
            out.append(f"retract radix {r}: forced/control boots {nf}/{nc} != {RT_BOOTS_PER_RADIX}/{RT_CONTROL_BOOTS_PER_RADIX}")
        for b in rb:
            if sorted(s_["L"] for s_ in b["program"] if s_["kind"] == "rt_len") != sorted(RT_LENGTHS):
                out.append(f"{b['boot_id']}: lengths != RT_LENGTHS")
            if b["retract_interval"] not in (None, RT_INTERVALS[0]):
                out.append(f"{b['boot_id']}: base forced boots use INTERVAL {RT_INTERVALS[0]}")
    for b in boots:
        if b["model"] == "a31" and b["stage"] != "freq":
            out.append(f"{b['boot_id']}: a31 only in the frequency stage")
        env = server_env({"SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "3"}, "/x", b["retract_interval"])
        if (b["retract_interval"] is None) == ("SGLANG_TEST_RETRACT" in env):
            out.append(f"{b['boot_id']}: forced-retraction env does not follow retract_interval")
        argv = server_argv(b["model"], b["radix"], "/v", extra_server_args(b["config"]))
        if b["radix"] != ALL_CONFIGS[b["config"]]["radix"] or b["model"] != ALL_CONFIGS[b["config"]]["model"]:
            out.append(f"{b['boot_id']}: radix / model do not follow the config {b['config']}")
        if b["radix"] == ("--disable-radix-cache" in argv):
            out.append(f"{b['boot_id']}: radix flag does not follow the boot's radix field")
        for must in ("--enable-metrics",):
            if must not in argv:
                out.append(f"{b['boot_id']}: {must} missing")
        allowed = set(extra_server_args(b["config"])[0::2])          # capsep: --max-mamba-cache-size (both arms), --max-running-requests (cap-58 arm only)
        for forbidden in ("--mem-fraction-static", "--max-running-requests", "--chunked-prefill-size", "--disable-cuda-graph"):
            if forbidden in argv and forbidden not in allowed:
                out.append(f"{b['boot_id']}: {forbidden} must stay at the SGLang default")
    cs = [b for b in boots if b["stage"] == "capsep"]
    if cs:
        for part, order in CAPSEP_PARTS.items():
            pb = sorted((b for b in cs if b.get("part") == part), key=lambda b: b["pos"])
            if [b["config"] for b in pb] != list(order):
                out.append(f"capsep part {part}: boot order {[b['config'] for b in pb]} != {list(order)}")
        for b in cs:
            c = CAPSEP_CONFIGS.get(b["config"])
            if c is None or b["radix"] or b["model"] != "nano":
                out.append(f"{b['boot_id']}: capsep boots are Nano radix OFF of a capsep config")
                continue
            cells = sorted((s_["frac"], s_["seed"]) for s_ in b["program"] if s_["kind"] == "cell")
            if cells != sorted((f, s) for f in FRACS for s in SEEDS):
                out.append(f"{b['boot_id']}: cells != FRACS x SEEDS")
            if b["retract_interval"] is not None:
                out.append(f"{b['boot_id']}: a capsep boot must not carry the forced-retraction switch")
            if [s_["kind"] for s_ in b["program"][:2]] != ["warm", "idle"]:
                out.append(f"{b['boot_id']}: warm-up and idle calibration must precede the cells")
            ex = extra_server_args(b["config"])
            want = ["--max-mamba-cache-size", str(CAPSEP_SLOTS)] + (["--max-running-requests", str(c["max_running"])] if c["max_running"] is not None else [])
            if ex != want or "--disable-radix-cache" not in server_argv("nano", False, "/v", ex):
                out.append(f"{b['boot_id']}: capsep server arguments {ex} != {want}")
    if max(RT_LENGTHS) + RT_OUT > CONTEXT_LEN:
        out.append("retraction length + output exceeds CONTEXT_LEN")
    if ladder_rates() != sorted(ladder_rates()):
        out.append("ladder rates not ascending")
    return out


# ---- memory fit of the forced-retraction concurrency ---------------------------------------------------------------------
def concurrency_for(L: int, pool_tokens: int) -> int:
    """PREREG sec 7: 8 concurrent requests when they fit in the token pool, else 4; 0 = does not fit at all (the length is skipped and disclosed)."""
    for n in (RT_CONC, RT_CONC_FALLBACK):
        if n * (L + RT_OUT) <= MEM_USE_LIMIT * pool_tokens:
            return n
    return 0


# ---- time model (minutes; first-principles, NOT measurements) -------------------------------------------------------------
BOOT_S = {"nano": 111.0, "a31": 105.0}                 # xl_spec v5 probe boots (fresh caches); radix-ON boots add a mamba radix pool, same order
STOP_S = 10.0
WARM_S = 60.0
CELL_OVERHEAD_S = 120.0                                # PROPOSED: mean drain beyond the 600 s + flush + scrapes
CELL_WORST_OVERHEAD_S = 70.0                           # audit r1 m1: worst cell = CELL_S + DRAIN_S (every cell drains to the end, then abort) + this (flush retries, scrapes, abort join)
DECODE_MEAS_FACTOR = 1.6                               # measured / lower-bound decode step (2026-11-17 fixed-batch audit range 1.26-1.95, mid)
HBM_BPS = 2.039e12


def _prefill_s(L: int, model="nano") -> float:
    return XS.prefill_s(model, L)


def _decode_step_s(b: int, ctx: int) -> float:
    c = AT.decode_coefficients(AT.nano9b_v2(), HBM_BPS)
    return DECODE_MEAS_FACTOR * (c["a0_s"] + c["b0_s_per_req"] * b + c["c0_s_per_req_token"] * b * ctx)


def idle_s(model="nano") -> float:
    return sum(IDLE_REPS[L] * (_prefill_s(L, model) + IDLE_OUT * _decode_step_s(1, L) + 0.1) for L in IDLE_LENGTHS)


def rt_boot_s(radix_on: bool, forced: bool, lengths=RT_LENGTHS, interval: int = RT_INTERVALS[0]) -> float:
    """One retraction boot: per length 3 passes (1 warm + 2 measured).  A pass = 8 initial prefills + 512 decode steps (+ 8 recomputes when forced; radix ON
    recomputes only the part the cache lost: modelled at 25 % of a full prefill, PROPOSED).  `lengths` / `interval` = a follow-up boot (INTERVAL 128, two lengths)."""
    tot = 0.0
    for L in lengths:
        init = RT_CONC * _prefill_s(L)                      # conservative: radix ON passes 2-3 would hit the prompt cache
        dec = RT_OUT * _decode_step_s(RT_CONC, L + RT_OUT // 2)
        rec = (RT_OUT // interval) * _prefill_s(L + RT_OUT // 2) * (0.25 if radix_on else 1.0) if forced else 0.0
        tot += (sum(RT_PASSES.values())) * (init + dec + rec + 10.0)       # + flush / client slack
    return BOOT_S["nano"] + STOP_S + WARM_S + tot


def boot_time_s(b: dict) -> float:
    m = b["model"]
    base = BOOT_S[m] + STOP_S + WARM_S
    if b["stage"] == "retract":
        return rt_boot_s(b["radix"], b["retract_interval"] is not None)
    if b["stage"] == "ladder":
        return base + idle_s(m) + LADDER_N * (LADDER_CELL_S + CELL_OVERHEAD_S) * 0.65     # early stop: expected ~65 % of the rungs (PROPOSED), worst case = all
    return base + idle_s(m) + len(FRACS) * len(SEEDS) * (CELL_S + CELL_OVERHEAD_S)


def boot_worst_s(b: dict) -> float:
    if b["stage"] == "ladder":
        return BOOT_S["nano"] + STOP_S + WARM_S + idle_s("nano") + LADDER_N * (LADDER_CELL_S + CELL_OVERHEAD_S)
    if b["stage"] in ("freq", "capsep"):                   # audit r1 m1: every cell runs to the end of its drain window and is aborted
        return BOOT_S[b["model"]] + STOP_S + WARM_S + idle_s(b["model"]) + len(FRACS) * len(SEEDS) * (CELL_S + DRAIN_S + CELL_WORST_OVERHEAD_S)
    return boot_time_s(b)


def followup_worst_s(boots: list) -> float:
    """Audit r1 M6: worst case of the Job-internal INTERVAL-128 follow-up boots = RT_BOOTS_PER_RADIX boots per selected radix setting, lengths FOLLOWUP_LENGTHS only."""
    radix_sel = {b["radix"] for b in boots if b["stage"] == "retract"}
    return sum(RT_BOOTS_PER_RADIX * rt_boot_s(r, True, FOLLOWUP_LENGTHS, RT_INTERVALS[1]) for r in radix_sel)


def hard_cap_min(total_min: float) -> int:
    return int(-(-total_min * CAP_FACTOR // 1))


def time_model(plan=None, stages=None, configs=None, parts=None) -> dict:
    sel = select(plan or make_plan(), stages, configs, parts)
    per = {b["boot_id"]: boot_time_s(b) for b in sel["boots"]}
    fw = followup_worst_s(sel["boots"])
    worst = sum(boot_worst_s(b) for b in sel["boots"]) + fw
    total = sum(per.values()) / 60.0
    by_stage = {s: round(sum(boot_time_s(b) for b in sel["boots"] if b["stage"] == s) / 60.0, 1) for s in STAGES}
    cap = hard_cap_min(max(total, worst / 60.0))
    return {"per_boot_min": {k: round(v / 60.0, 1) for k, v in per.items()}, "by_stage_min": by_stage, "expected_min": round(total, 1),
            "worst_case_min": round(worst / 60.0, 1), "followup_worst_min": round(fw / 60.0, 1), "hard_cap_min": cap, "gpu_hours_expected": round(total / 60.0, 2),
            "within_360_min_principle": cap <= HARD_CAP_PRINCIPLE_MIN, "selection": sel["selection"], "n_boots": len(sel["boots"])}


def cap_for(stages, configs, parts=None) -> int:
    return time_model(None, stages, configs, parts)["hard_cap_min"]


def _cli(argv) -> int:
    cmd = argv[0] if argv else "plan"
    stages = argv[1].split(",") if len(argv) > 1 and argv[1] else list(DEFAULT_STAGES)
    configs = argv[2].split(",") if len(argv) > 2 and argv[2] else list(CONFIGS)
    parts = argv[3].split(",") if len(argv) > 3 and argv[3] else None
    if cmd == "cap":
        bad = selection_problems(stages, configs, parts)
        if bad:
            print("; ".join(bad), file=sys.stderr)
            return 2
        print(cap_for(stages, configs, parts))
        return 0
    plan = make_plan()
    print(json.dumps({"plan_sha": sha(plan), "problems": plan_problems(plan), "boots": len(plan["boots"]), "order": [b["boot_id"] for b in plan["boots"]],
                      "time_model": time_model(plan, stages, configs, parts)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
