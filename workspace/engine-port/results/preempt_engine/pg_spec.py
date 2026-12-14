#!/usr/bin/env python3
"""Constants, plan and prompt generator of the Pb-engine correctness gate + pause/resume cost measurement (GPU Job, 1 x A100).

Rules are in PG_RULES_2026-12-14.txt (registered BEFORE the submission).  Nothing here is a performance claim.  Stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENG = HERE.parents[1]
CONFIG_JSON = HERE / "preempt_config_nano_main_2026-12-14.json"

JOB = "pdmux-pg-gate"
SEED = 20261214
HOST, PORT = "127.0.0.1", 30000
NANO_ID = "nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base"
NANO_REV = "dc0661c829b14e5b9246c05cfa89094a0875e052"
READY_MARK = "The server is fired up and ready to roll!"
BOOT_TIMEOUT_S = 900.0
STOP_GRACE_S = 30.0
REQUEST_TIMEOUT_S = 600.0

ENGINE_DIGEST_DEFAULT = "8d8f67201199bd181f64aae043b6a8ec5c6772799dbf964081584684e9e9c858"
ENGINE_DIGEST_PREEMPT = "8a1443fc0fd70f5f201fc9f92f5d1175b7582b5ca70918fc956fdb0c11993e06"

CHUNK = 8192
MAX_PREFILL = 16384
SMALL_KV_TOKENS = 36864                      # G5a boot: --max-total-tokens (L 32768 + 64 fits; S 8192 is blocked by L's reserved remainder)
LOG_ENV = {"SGLANG_LOG_MS": "1", "SGLANG_LOG_FORWARD_ITERS": "1", "TZ": "UTC"}
LEAK_RX = r"leak|Traceback|Scheduler hit an exception|out of memory|KV cache pool is full|Retract requests|NotImplementedError|AssertionError"

# ---- G0 / G1 (single serial requests) ------------------------------------------------------------------------------
G0_LENGTHS = (1024, 8192, 32768, 65536)
G0_OUT = 64
G0_PASSES = 3

# ---- scenarios of G2-G6 --------------------------------------------------------------------------------------------
L_LEN_G = 32768
L_OUT_G = 64
S_PARK_LEN = 8192                            # S exactly one chunk: L parked for exactly one iteration (kind=parked)
S_YIELD_LEN = 2048                           # S smaller than the remaining chunk budget: yield (same iteration)
S_LONG_LEN = 32768                           # S = 4 aligned chunks: dwell of several iterations
S_DELAY_S = 0.4                              # S is sent this long after L (L chunk 1 lasts ~0.9 s)
S_SLACK_MARGIN_S = 2.0                       # S deadline override = P_hat(S) + c0 + margin  =>  slack at the first boundary ~ +1.5 s (0 <= slack < theta_p 4.0)
L_SLO_S = 600.0                              # L never urgent itself
D_PROMPT, D_OUT_G3, D_OUT_COST = 512, 600, 400
G3_DECODERS = 4
REPS_G = 3
GATE_THETA_G_S = 2.0                         # G6 only: widened from the config 0.1 so the gate window is reachable at ~0.9 s iteration boundaries (registered deviation)
GATE_FLOOD_N, GATE_FLOOD_LEN = 12, 1024

# ---- cost cells ----------------------------------------------------------------------------------------------------
COST_L = (16384, 32768, 65536)
COST_DWELL = {"yield": S_YIELD_LEN, "one": S_PARK_LEN, "long": S_LONG_LEN}
COST_D = (0, 16)
COST_REPS = 10
OFF_REPS = 5
BOOT_B_L = (32768,)
BUDGET_MIN = 140.0                           # no new cost round starts after this many minutes of Job runtime
HARDCAP_MIN = 170                            # timeout of the runner (pg_job.sh)
DECODE_STEPS_FOR_DELTA = 20


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def prompt_ids(tag: str, n: int) -> list:
    """Deterministic pseudo-random token ids (range 1000..99999) of length n for a tag; same tag -> same prompt in every boot."""
    rng = random.Random(f"{SEED}:{tag}")
    return [rng.randrange(1000, 100000) for _ in range(n)]


def load_config() -> dict:
    return json.loads(CONFIG_JSON.read_text())


def p_hat(cfg: dict, n: int) -> float:
    sm = cfg["service_model"]
    return sm["b1_s_per_tok"] * n + sm["b2_s_per_tok2"] * n * n


def s_slo(cfg: dict, n: int) -> float:
    return p_hat(cfg, n) + cfg["service_model"]["c0_s"] + S_SLACK_MARGIN_S


def chunks_of(n: int) -> list:
    out = []
    while n > 0:
        out.append(min(CHUNK, n))
        n -= out[-1]
    return out


# ---- boots ---------------------------------------------------------------------------------------------------------
def server_argv(extra=()) -> list:
    a = ["-m", "sglang.launch_server", "--model-path", NANO_ID, "--revision", NANO_REV, "--trust-remote-code", "--dtype", "bfloat16",
         "--attention-backend", "flashinfer", "--random-seed", "1", "--disable-piecewise-cuda-graph", "--disable-overlap-schedule",
         "--chunked-prefill-size", str(CHUNK), "--max-prefill-tokens", str(MAX_PREFILL), "--decode-log-interval", "1",
         "--host", HOST, "--port", str(PORT), "--enable-metrics"]
    return a + list(extra)


def pb_env(events_path: str, **over) -> dict:
    e = {"PDMUX_PREEMPT_PB": "1", "PDMUX_PREEMPT_CONFIG": str(CONFIG_JSON), "PDMUX_PREEMPT_LOG": events_path}
    e.update({k: str(v) for k, v in over.items()})
    return e


def make_plan() -> dict:
    """Boots in a fixed order (correctness first, cost last).  Cost rounds are shuffled inside a round with the Job seed (the same shuffle in boots A/B uses a different stream)."""
    rng = random.Random(f"{SEED}:plan")

    def cost_cells(Ls, with_ctrl=True):
        cells = [{"L": L, "dwell": d, "D": D} for L in Ls for d in COST_DWELL for D in COST_D]
        if with_ctrl:
            cells += [{"L": L, "dwell": "ctrl", "D": D} for L in Ls for D in COST_D]
        return cells

    boots = [
        {"id": "B1_default", "tree": "default", "env": {}, "extra": [], "program": ["g0"]},
        {"id": "B2_patched_off", "tree": "patched", "env": {}, "extra": [], "program": ["g0", "off_ctrl"]},
        {"id": "B3_pb_A", "tree": "patched", "env": "pb", "extra": [], "program": ["g1", "g2", "g3", "g4", "k1", "abort", "cost_A"]},
        {"id": "B4_pb_smallkv", "tree": "patched", "env": "pb", "extra": ["--max-total-tokens", str(SMALL_KV_TOKENS)], "program": ["g5a"]},
        {"id": "B5_gate", "tree": "patched", "env": "gate", "extra": [], "program": ["g6"]},
        {"id": "B6_pb_B", "tree": "patched", "env": "pb", "extra": [], "program": ["cost_B"]},
    ]
    rounds = {}
    for name, Ls, reps in (("cost_A", COST_L, COST_REPS), ("cost_B", BOOT_B_L, COST_REPS)):
        rr = []
        for r in range(reps):
            cells = cost_cells(Ls)
            rng.shuffle(cells)
            rr.append(cells)
        rounds[name] = rr
    off = []
    for r in range(OFF_REPS):
        cells = [{"L": L, "dwell": "ctrl", "D": D} for L in COST_L for D in COST_D]
        rng.shuffle(cells)
        off.append(cells)
    rounds["off_ctrl"] = off
    return {"job": JOB, "seed": SEED, "boots": boots, "rounds": rounds}
