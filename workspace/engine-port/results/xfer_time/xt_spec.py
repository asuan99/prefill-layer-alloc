#!/usr/bin/env python3
"""Registered constants, plan and command builders of the KV 전달 시간 (transfer time) Job (PREREG_XFER_TIME rev0, NOT SEALED).

One Job on 2 x A100: public PD disaggregation (prefill 1 on GPU 0, decode 1 on GPU 1), a direct dual-send client (no gateway),
concurrency 1.  Technical measurement, no policy comparison.  Engine code is not modified (pristine SGLang tree, no pdmux flag).

Cells = (model {nano, a31}) x (전송 경로 {tcp, nvlink}) x (input length).  A boot = one (model, path) pair; every pair is booted twice
(two blocks; inside a block the four pairs run in seeded random order), so model and path are not confounded with time.
Path rule (job_entry.sh swaps results/ for a volume symlink): paths use os.path.abspath, never Path.resolve().
All byte counts come from scripts/costmodel/analytic_terms.py (no hand arithmetic).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
ENG = HERE.parents[1]
sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
import analytic_terms as AT  # noqa: E402

JOB = "XFER"
SEED = 20261122                                   # Job seed: block order, length order (plan); prompts use PROMPT_SEED
PROMPT_SEED = 7                                   # same as the bring-up client (random-token prompts, exact length)

MODELS = ("nano", "a31")
PATHS = ("tcp", "nvlink")
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)
N_MEASURE = 20                                    # measured requests per (boot, length)
N_LEN_WARM = 1                                    # one flagged discard request at the start of each length group (new shapes)
N_CONN_WARM = 3                                   # flagged discard requests (1k) right after boot (connection set-up)
CONN_WARM_LEN = 1024
OUT_TOKENS = 16                                   # fixed (ignore_eos), temperature 0
N_BLOCKS = 2                                      # boots per (model, path)
BOOT_ATTEMPTS = 2                                 # a boot whose process died is INVALID; reboot once

# ---- server configuration (identical for every boot; bring-up NOTE.txt "Boot commands used") ---------------------
NANO_ID = "nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base"
NANO_REV = "dc0661c829b14e5b9246c05cfa89094a0875e052"
MEM_FRACTION = "0.7"
CTX = 66560                                       # >= 65536 input + output tokens (+ gate 64 out)
DECODE_MRR = 64                                   # not 4: pool index table size mismatch (upstream PR #24244), see PREREG
A31_MAMBA_CACHE = 64
HOST = "127.0.0.1"
PREFILL_PORT, DECODE_PORT, BOOTSTRAP_PORT, UNIFIED_PORT = 30000, 30001, 8998, 30000
SEED_SERVER = 1                                   # --random-seed
READY_MARK = "The server is fired up and ready to roll!"
BOOT_TIMEOUT_S = 900.0
REQUEST_TIMEOUT_S = 300.0
STOP_GRACE_S = 30.0

PATH_ENV = {
    "tcp": {"MC_FORCE_TCP": "1"},
    "nvlink": {"MC_INTRANODE_NVLINK": "1", "SGLANG_MOONCAKE_CUSTOM_MEM_POOL": "INTRA_NODE_NVLINK"},
}
PATH_ENV_NAMES = tuple(sorted({k for v in PATH_ENV.values() for k in v}))

# ---- gate (Nano, unified vs disaggregated greedy tokens) ------------------------------------------------------------
GATE_LENGTHS = (1024, 8192, 32768)
GATE_PROMPTS = 3
GATE_OUT_TOKENS = 64
GATE_LONG_LENGTHS = (65536,)                      # one prompt per boot: the longest length is stepped on before the measurement (audit M3)


def gate_keys() -> list:
    return [f"{L}:{i}" for L in GATE_LENGTHS for i in range(GATE_PROMPTS)] + [f"{L}:0" for L in GATE_LONG_LENGTHS]


def gate_requests() -> list:
    return [{"phase": "gate", "L": int(k.split(":")[0]), "tag": "gate", "k": int(k.split(":")[1]), "out_tokens": GATE_OUT_TOKENS} for k in gate_keys()]

# ---- metrics -------------------------------------------------------------------------------------------------------
XFER_METRIC = "sglang:kv_transfer_latency_ms"                  # histogram, ms; prefill.py:529-530 -> :629 (see PREREG sec 5)
STAGE_METRIC = "sglang:per_stage_req_latency_seconds"          # histogram, s, label `stage`
PREFILL_STAGE = "prefill_forward"                              # req_time_stats.py RequestStage.PREFILL_FORWARD (set_prefill_finished_time)
XFER_STAGE = "prefill_transfer_kv_cache"                       # same interval as the metric but ends at the Success poll (cross-check)

# ---- registered analysis rules (xt_analyze) -------------------------------------------------------------------------
BOOT_DISAGREE_FRAC = 0.10                         # max/min - 1 of the two boot medians
FOLD_BELOW, KEEP_FROM = 0.2, 0.5                  # 접는 기준: (전달 시간 / prefill 시간) at FOLD_LEN, a31, per path
FOLD_LEN = 32768
SLOPE_RATIO_EXPECTED = None                       # filled below from analytic terms (126,976 / 16,384)
MIN_FIT_CELLS = 3
NVLINK_SPEC_GBPS = 300.0                          # A100 SXM NVLink3: 600 GB/s total (NVIDIA A100 datasheet) = 300 GB/s per direction; vendor figure, not measured
MIN_DECODE_MAMBA = 64                             # decode boot log max_mamba_cache_size must be >= this (audit M2), else the boot is invalid before any request
EARLY_ABORT_BOOTS = 2                             # the first two measurement boots both ending in decode death stop the Job



def arch(model: str) -> "AT.Arch":
    return AT.nano9b_v2(4, 27) if model == "nano" else AT.nano9b_v2(31, 0)


def bytes_model(model: str) -> dict:
    """Transferred bytes = s + k*L (analytic_terms: state_bytes_per_request, kv_bytes_per_token)."""
    a = arch(model)
    return {"s": AT.state_bytes_per_request(a), "k": AT.kv_bytes_per_token(a)}


SLOPE_RATIO_EXPECTED = bytes_model("a31")["k"] / bytes_model("nano")["k"]       # 7.75


# ---- prompts ------------------------------------------------------------------------------------------------------
def make_prompt(length: int, tag: str, k: int) -> list:
    """Seeded random token ids, exactly `length` long, BOS first.  Same (length, tag, k) -> same prompt in every boot."""
    rng = random.Random(f"{PROMPT_SEED}:{tag}:{length}:{k}")
    return [1] + [rng.randrange(1000, 30000) for _ in range(length - 1)]


def ids_sha(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ---- plan ---------------------------------------------------------------------------------------------------------
def boot_requests(lengths) -> list:
    """Request list of one measurement boot: conn warm-up, then per length (in the boot's shuffled order) 1 flagged
    length-warm + N_MEASURE measured.  Each entry: phase, L, tag, k (prompt identity), out_tokens."""
    out = [{"phase": "conn_warm", "L": CONN_WARM_LEN, "tag": "conn", "k": i, "out_tokens": OUT_TOKENS} for i in range(N_CONN_WARM)]
    for L in lengths:
        out += [{"phase": "len_warm", "L": L, "tag": "lw", "k": i, "out_tokens": OUT_TOKENS} for i in range(N_LEN_WARM)]
        out += [{"phase": "meas", "L": L, "tag": "m", "k": i, "out_tokens": OUT_TOKENS} for i in range(N_MEASURE)]
    return out


def make_plan() -> dict:
    rng = random.Random(f"{JOB}:{SEED}")
    boots = []
    first = [(m, p) for m in MODELS for p in PATHS]
    rng.shuffle(first)
    for block in range(N_BLOCKS):
        combos = first if block % 2 == 0 else list(reversed(first))        # block 2 = reverse of block 1 (position balance)
        for m, p in combos:
            lens = list(LENGTHS)
            rng.shuffle(lens)
            boots.append({"boot_id": f"{JOB}_b{block}_{m}_{p}", "block": block, "model": m, "path": p, "mode": "disagg",
                          "lengths": lens, "requests": boot_requests(lens)})
    gate = []
    gate_reqs = gate_requests()
    conn = [{"phase": "conn_warm", "L": CONN_WARM_LEN, "tag": "conn", "k": i, "out_tokens": OUT_TOKENS} for i in range(N_CONN_WARM)]
    gate.append({"boot_id": f"{JOB}_gate_unified", "model": "nano", "path": None, "mode": "unified", "requests": gate_reqs})
    for p in PATHS:
        gate.append({"boot_id": f"{JOB}_gate_{p}", "model": "nano", "path": p, "mode": "disagg", "requests": conn + gate_reqs})
    return {"job": JOB, "seed": SEED, "models": list(MODELS), "paths": list(PATHS), "lengths": list(LENGTHS),
            "n_measure": N_MEASURE, "out_tokens": OUT_TOKENS, "gate": gate, "boots": boots}


def plan_problems(plan: dict) -> list:
    out = []
    ids = [b["boot_id"] for b in plan["boots"]] + [b["boot_id"] for b in plan["gate"]]
    if len(set(ids)) != len(ids):
        out.append("duplicate boot ids")
    pairs = sorted((b["model"], b["path"]) for b in plan["boots"])
    if pairs != sorted([(m, p) for m in MODELS for p in PATHS] * N_BLOCKS):
        out.append("boots are not N_BLOCKS x (model x path)")
    for blk in range(N_BLOCKS):
        if sorted((b["model"], b["path"]) for b in plan["boots"] if b["block"] == blk) != sorted((m, p) for m in MODELS for p in PATHS):
            out.append(f"block {blk} does not hold each (model, path) once")
    for b in plan["gate"]:
        if max(r["L"] for r in b["requests"]) + max(r["out_tokens"] for r in b["requests"]) > CTX:
            out.append(f"{b['boot_id']}: input + output exceeds --context-length {CTX}")
    for b in plan["boots"]:
        if sorted(b["lengths"]) != sorted(LENGTHS):
            out.append(f"{b['boot_id']}: lengths != registered")
        meas = [r for r in b["requests"] if r["phase"] == "meas"]
        for L in LENGTHS:
            if sum(1 for r in meas if r["L"] == L) != N_MEASURE:
                out.append(f"{b['boot_id']}: L={L} measured != {N_MEASURE}")
        if max(r["L"] for r in b["requests"]) + max(r["out_tokens"] for r in b["requests"]) > CTX:
            out.append(f"{b['boot_id']}: input + output exceeds --context-length {CTX}")
    if SLOPE_RATIO_EXPECTED != 126976 / 16384:
        out.append("expected slope ratio != 126,976/16,384")
    return out


# ---- commands -----------------------------------------------------------------------------------------------------
def model_args(model: str, variant_dir: str) -> list:
    if model == "nano":
        return ["--model-path", NANO_ID, "--revision", NANO_REV]
    return ["--model-path", variant_dir, "--load-format", "dummy", "--max-mamba-cache-size", str(A31_MAMBA_CACHE)]


def _common(model: str, variant_dir: str, disagg: bool) -> list:
    a = model_args(model, variant_dir) + [
        "--trust-remote-code", "--dtype", "bfloat16", "--attention-backend", "flashinfer", "--disable-radix-cache",
        "--mem-fraction-static", MEM_FRACTION, "--context-length", str(CTX), "--random-seed", str(SEED_SERVER),
        "--disable-piecewise-cuda-graph", "--host", HOST]
    if disagg:
        a += ["--disaggregation-transfer-backend", "mooncake"]
    return a


def server_argv(role: str, model: str, variant_dir: str = "") -> list:
    """`python -m sglang.launch_server ...` arguments (without the interpreter).  role: prefill | decode | unified."""
    if role == "prefill":
        return ["-m", "sglang.launch_server"] + _common(model, variant_dir, True) + [
            "--disaggregation-mode", "prefill", "--base-gpu-id", "0", "--chunked-prefill-size", "-1", "--enable-metrics",
            "--disaggregation-bootstrap-port", str(BOOTSTRAP_PORT), "--port", str(PREFILL_PORT)]
    if role == "decode":
        return ["-m", "sglang.launch_server"] + _common(model, variant_dir, True) + [
            "--disaggregation-mode", "decode", "--base-gpu-id", "1", "--max-running-requests", str(DECODE_MRR),
            "--port", str(DECODE_PORT)]
    if role == "unified":                          # gate reference: same flags, one server on GPU 0
        return ["-m", "sglang.launch_server"] + _common(model, variant_dir, False) + [
            "--base-gpu-id", "0", "--chunked-prefill-size", "-1", "--max-running-requests", str(DECODE_MRR),
            "--port", str(UNIFIED_PORT)]
    raise ValueError(role)


_SECRET = re.compile(r"(TOKEN|SECRET|PASSWORD|CREDENTIAL|API_?KEY|^VESSL|^HF_TOKEN|^HUGGING)", re.I)


def server_env(base: dict, path, cache_root: str) -> dict:
    """Environment of a server process: the Job's env minus secrets and every PDMUX_* knob, minus the other path's MC_*
    switches, plus this path's switches, plus per-(boot, role) cache directories (triton cache race precedent).
    The caller adds the role suffix to cache_root."""
    env = {k: v for k, v in base.items() if not _SECRET.search(k) and not k.startswith("PDMUX_")
           and k not in PATH_ENV_NAMES}
    env.update({"PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "LANG": "C.UTF-8",
                "TRITON_CACHE_DIR": f"{cache_root}/triton", "XDG_CACHE_HOME": f"{cache_root}/xdg",
                "FLASHINFER_WORKSPACE_BASE": f"{cache_root}/fi", "HF_MODULES_CACHE": f"{cache_root}/hfm"})
    if path is not None:
        env.update(PATH_ENV[path])
    return env


# ---- time model (minutes; derived from the bring-up facts, NOT measurements) ---------------------------------------------
BOOT_S = {"nano": 75.0, "a31": 60.0}              # bring-up: fired up 63 s (Nano), ~50 s (a31) after launch; + margin
STOP_S = 10.0
CONN_WARM_S = 5.0
DECODE16_S = {"nano": 0.20, "a31": 0.16}          # 16 output tokens at ~11 / ~9 ms (bring-up e2e minus prefill minus transfer)
CLIENT_S = 0.06                                   # two POSTs, two /metrics scrapes, json write
TCP_GBPS = 1.3                                    # bring-up reference (loopback, mooncake TCP), GB/s
NVLINK_S = {"nano": 0.0043, "a31": 0.0106}      # bring-up steady-state 8k medians (4.3 ms / 10.6 ms), scaled with bytes below
NANO_EFF_FLOPS = 130916340989952 / (0.009 + 0.111e-3 * 8192)       # Nano 8k [9 ms + 0.111 ms/token]: analytic FLOPs / time
A31_PREFILL_8K_S = 0.49                           # bring-up a31 8k e2e 0.79 s - ~0.29 s of 32-token decode - 0.011 s transfer [rough]
A31_EFF_FLOPS = AT.prefill_flops(arch("a31"), 8192)["total"] / A31_PREFILL_8K_S


def prefill_s(model: str, L: int) -> float:
    eff = NANO_EFF_FLOPS if model == "nano" else A31_EFF_FLOPS
    return AT.prefill_flops(arch(model), L)["total"] / eff


def xfer_s(model: str, path: str, L: int) -> float:
    b = bytes_model(model)
    nbytes = b["s"] + b["k"] * L
    if path == "tcp":
        return nbytes / (TCP_GBPS * 1e9)
    return NVLINK_S[model] * max(1.0, nbytes / (b["s"] + b["k"] * 8192))


def boot_time_s(model: str, path: str, lengths=LENGTHS) -> dict:
    n = N_MEASURE + N_LEN_WARM
    pf = sum(prefill_s(model, L) * n for L in lengths)
    xf = sum(xfer_s(model, path, L) * n for L in lengths)
    dec = DECODE16_S[model] * n * len(lengths)
    cli = CLIENT_S * n * len(lengths)
    total = BOOT_S[model] + CONN_WARM_S + pf + xf + dec + cli + STOP_S
    return {"prefill_s": pf, "xfer_s": xf, "decode_s": dec, "client_s": cli, "boot_s": BOOT_S[model], "total_s": total}


def gate_time_s() -> float:
    one = 0.0
    n_of = lambda L: GATE_PROMPTS if L in GATE_LENGTHS else 1  # noqa: E731
    for L in GATE_LENGTHS + GATE_LONG_LENGTHS:
        one += n_of(L) * (prefill_s("nano", L) + 0.011 * GATE_OUT_TOKENS + CLIENT_S)
    return 3 * (BOOT_S["nano"] + STOP_S + CONN_WARM_S) + 3 * one + sum(
        n_of(L) * xfer_s("nano", p, L) for p in PATHS for L in GATE_LENGTHS + GATE_LONG_LENGTHS)


def time_model() -> dict:
    per = {}
    for m in MODELS:
        for p in PATHS:
            per[f"{m}_{p}"] = boot_time_s(m, p)
    run_s = sum(v["total_s"] for v in per.values()) * N_BLOCKS
    g = gate_time_s()
    total_min = (run_s + g) / 60.0
    gpu0 = (sum(v["prefill_s"] for v in per.values()) * N_BLOCKS) / (run_s + g)
    gpu1 = (sum(v["decode_s"] for v in per.values()) * N_BLOCKS) / (run_s + g)
    return {"per_boot_pair": per, "per_pair_s": {k: v["total_s"] for k, v in per.items()}, "gate_min": g / 60.0,
            "runner_total_min": total_min, "hard_cap_min": hard_cap_min(total_min), "margin": 1.5,
            "prefill_gpu_busy_frac": gpu0, "decode_gpu_busy_frac": gpu1,
            "n_requests": len(LENGTHS) * (N_MEASURE + N_LEN_WARM) * len(MODELS) * len(PATHS) * N_BLOCKS
            + N_CONN_WARM * len(MODELS) * len(PATHS) * N_BLOCKS}


def hard_cap_min(total_min: float) -> int:
    return int(-(-total_min * 1.5 // 1))


HARD_CAP_MIN = hard_cap_min((sum(boot_time_s(m, p)["total_s"] for m in MODELS for p in PATHS) * N_BLOCKS + gate_time_s()) / 60.0)


if __name__ == "__main__":
    plan = make_plan()
    print(json.dumps({"plan_sha": sha(plan), "problems": plan_problems(plan), "boots": len(plan["boots"]),
                      "gate_boots": len(plan["gate"]), "hard_cap_min": HARD_CAP_MIN, "time_model": time_model()}, indent=1))
