#!/usr/bin/env python3
"""Registered constants, plan, command builders and time model of the KV 전달 시간 (부하) Job (PREREG_XFER_LOAD rev0 -> rev1 DRAFT, NOT SEALED).
rev1 draft v5 (2026-11-22, after probe 2 = a31 / NVLink, probe_2026-11-22/raw/a31nv1; reference values only): a31 step model refit to the decode-log medians at b = 8 / 9 / 16 / 17
  (the v4 extrapolation 14.0 ms at b = 16 was 24% too high: observed 11.3 ms); join window now includes the long request's own context term and a JOIN_MARGIN (b = 8, L = 32k joined
  windows were 1.57-1.73 s against a modelled 1.53 s -> 2 of 24 events had 1 join sham instead of 2); BOOT_S measured (a31 67-105 s, Nano 81-111 s; v4 had 60 / 75).
rev1 draft v3 (2026-11-22): sending-side numerator = (decode saw Success) - (prefill transfer-queue entry), denominator = same-boot n=1 prefill median (xl_analyze.s_cell_summary);
  s_expect_x / join_extra_ms_pred added (model expectation, formula check).  No runtime change: decode.log is already written by the runner.
rev1 draft (2026-11-22, after probe_2026-11-22/, reference values only): QUIET_S constant replaced by quiet_s() (D1), SHAM_PER_EVENT 3 -> 2, K_EVENTS 8 -> K_EVENTS (D2),
step model from the probe (decode-log step at b = 8 / 16 and cuda-graph padding).

One Job on 2 x A100, public PD disaggregation (prefill on GPU 0, decode on GPU 1), the same dual-send client as xfer_time.
Two sections per boot, both on the same boot (model x path):
  R  받는 쪽 부하: b background decode streams on the decode server; one long request at a time (4k / 32k) -> transfer time,
     background token spacing in and around the transfer window, and after the long request joined the decode batch.
  S  보내는 쪽 부하: no background; n long requests sent at once -> transfer time per request (incl. queue wait) and prefill time.
Reuses xfer_time/xt_spec.py (models, paths, server arguments, prompts, byte model, gate, metrics names).  The only server-argument
change against xt_spec.server_argv is --enable-request-time-stats-logging (log lines at request completion; see PREREG sec 3).
Paths: lexical (os.path.abspath, Path.parent), never Path.resolve(): in the Job results/ is a symlink to the volume.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
ENG = HERE.parents[1]
XT_DIR = HERE.parent / "xfer_time"                  # lexical sibling (results/xfer_time); both directories are copied into the volume
sys.path.insert(0, str(XT_DIR))
sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
import xt_spec as XS  # noqa: E402
import analytic_terms as AT  # noqa: E402

JOB = "XLOAD"
SEED = 20261123
MODELS, PATHS = XS.MODELS, XS.PATHS
N_BLOCKS = 2
BOOT_ATTEMPTS = XS.BOOT_ATTEMPTS
EXTRA_SERVER_FLAGS = ["--enable-request-time-stats-logging"]       # the only server-argument change vs xt_spec (both roles)

# ---- common warm-up -------------------------------------------------------------------------------------------------
N_CONN_WARM = XS.N_CONN_WARM                       # 1k discard requests after boot
BG_WARM_LEN = 128                                  # one discard request of the background prompt length (new prefill shape)
WARM_LENGTHS = (4096, 32768)                       # one single discard request per length (new shapes)
OUT_WARM = XS.OUT_TOKENS

# ---- R: receiving-side load -----------------------------------------------------------------------------------------
B_LIST = (0, 8, 16)                                # background decode streams; 0 = reference without background
R_LENGTHS = (4096, 32768)
K_EVENTS = 5                                       # long requests per (boot, b, length) [rev0: 8; rev1 draft: probe sham sd <= 1.6% -> MDE(n=10) <= 1.4%, see PREREG rev1 sec 10]
OUT_LONG = 128                                     # output tokens of the long request (post-join window ~ 100 steps)
BG_LEN = 128                                       # background prompt tokens (short input)
N_BG = 4000                                        # background output tokens (ignore_eos); epoch = N_BG tokens
NEED_TOK = 1000                                    # an epoch is renewed at an event boundary when the leading stream has <= this many left
RAMP_STAGGER_S = 0.15                              # between background launches (their own transfers are small; never inside an event)
SETTLE_S = 3.0                                     # after the last background first token, before the first event
QUIET_LEAD_S = 0.4                                 # analysis: quiet interval starts this long after the previous long request's last token (xl_analyze.r_boot)
QUIET_TAIL_S = 0.2                                 # ... and ends this long before the next send (SHAM_SPAN_S[1])
QUIET_MARGIN_S = 0.3                               # client overhead between events (scrapes, thread start/join, json writes) is not counted in the quiet interval
XFER_MARGIN = 1.25                                 # expected transfer time (xt_spec model) x this = the longest sham window the quiet interval must hold (D1)
SHAM_PER_EVENT = 2                                 # quiet-interval windows of the event's own length per event, for the transfer window AND for the join window [rev0: 3]
SHAM_SPAN_S = (None, QUIET_TAIL_S)                 # sham windows lie in [previous last token + QUIET_LEAD_S, t_send - QUIET_TAIL_S] (rev0 text said "t_send - 2.5 s": the code never used it)
QUIET_B0_S = 1.0                                   # b = 0 has no background streams: no sham windows, a short gap only
ARRIVAL_WIN_S = (0.05, 0.30)                       # rev1 descriptive: window [t_send - 0.05, t_send + 0.30] = the decode-side arrival of a long request: a DELIVERY-path stall of the bg streams (probe: 32k ~ 50-77 ms silence, then a burst, no token loss; 4k <= 1 step)
ABORT_TIMEOUT_S = 25.0                             # after POST /abort_request, bg streams must end within this; else drain naturally

# ---- S: sending-side load -------------------------------------------------------------------------------------------
OUT_S = XS.OUT_TOKENS                              # 16
PREFIX_N = 16                                      # rev1 v7: tokens of the label-blocking output comparison (S: all 16; R: the first 16 of its OUT_LONG)
S_CELLS = ((4096, 1), (4096, 4), (4096, 16), (32768, 1), (32768, 4), (32768, 8))
S_EXTRA_NANO = ((32768, 16),)                      # a31 cannot hold 16 x 32k (memory, see s_memory)
S_REPS = {1: 5, 4: 3, 8: 2, 16: 2}
S_REPS_CELL = {(4096, 16): 5}                       # rev1: the judging cell gets more repetitions (a rep = one burst of 16 x 4k; cheap: <= ~25 s per rep); see PREREG rev1 sec 7
S_GAP_S = 2.0                                      # idle after every burst
SHAPE_WARM = (4096, 4)                             # one discard burst: the batch-of-4 prefill shape (4 x 4096 = max_prefill_tokens)
MAX_PREFILL_TOKENS = 16384                         # server default (boot log server_args)

# ---- memory (computed from the registered pool sizes; analytic_terms for bytes) --------------------------------------------
POOL_TOKENS_OBSERVED = {"nano": {"prefill": 1333344, "decode": 1964172}, "a31": {"prefill": 365069, "decode": 365069}}   # xfer_time boot facts
DECODE_RESERVED_TOKENS = 512                       # server default num_reserved_decode_tokens (boot log server_args)
MEM_USE_LIMIT = 0.85                               # a cell is registered only if n*(L+reserved) <= this fraction of the smaller pool


def s_reps(L: int, n: int) -> int:
    return S_REPS_CELL.get((L, n), S_REPS[n])


def s_cells(model: str) -> list:
    return list(S_CELLS) + (list(S_EXTRA_NANO) if model == "nano" else [])


def s_memory(model: str, L: int, n: int) -> dict:
    need = n * (L + DECODE_RESERVED_TOKENS)
    pool = min(POOL_TOKENS_OBSERVED[model].values())
    kv = n * L * AT.kv_bytes_per_token(XS.arch(model))
    return {"tokens_needed": need, "pool_tokens": pool, "frac": need / pool, "kv_gb": kv / 1e9, "fits": need <= MEM_USE_LIMIT * pool}


def r_memory(model: str, L: int, b: int) -> dict:
    """R: one long request + b background streams (BG_LEN input + N_BG output each, plus the reserved decode tokens)."""
    need = (L + OUT_LONG + DECODE_RESERVED_TOKENS) + b * (BG_LEN + N_BG + DECODE_RESERVED_TOKENS)
    pool = min(POOL_TOKENS_OBSERVED[model].values())
    return {"tokens_needed": need, "pool_tokens": pool, "frac": need / pool, "fits": need <= MEM_USE_LIMIT * pool}


def r_len_ok(model: str) -> bool:
    return all(r_memory(model, L, max(B_LIST))["fits"] for L in R_LENGTHS)


# ---- analysis constants (xl_analyze) ---------------------------------------------------------------------------------
BOOT_DISAGREE_FRAC = XS.BOOT_DISAGREE_FRAC
# rev1 (user decision 2026-11-22): the receiving-side label input is the FRACTION OF THE TRANSFER'S OWN DURATION that decode lost (xl_analyze transfer_loss_fraction),
# not the window-mean spacing increase (rev0).  Lost decode ms and the window-mean increase are reported next to it and are NOT label inputs.
R_FOLD_BELOW_FRAC = 0.20                           # receiving side, per path, cell (L=32768, b=16): upper 95% bound of the lost fraction below this for BOTH models -> fold
R_KEEP_FROM_FRAC = 0.50                            # ... a31 lower 95% bound >= this AND Nano upper bound < R_FOLD_BELOW_FRAC -> keep; anything else -> hold (INTERMEDIATE)
R_RESOLVE_MAX_FRAC = 0.10                          # label only if the sham-based minimum detectable lost fraction (one-sided 95%, n events) is <= this (= half the fold line), else UNRESOLVED
R_WINDOW_INCREASE_REF = 0.10                       # rev0 line, kept as a DESCRIPTIVE reference for the window-mean increase (not a label input)
S_FOLD_BELOW, S_KEEP_FROM = 0.2, 0.5               # sending side: X / P1 (v3: X = decode-seen minus transfer-queue entry, P1 = same-boot n=1 prefill median); point estimate (mean over boots).  v8 (2026-11-23): REFERENCE lines for the descriptive rounding-interval flag only, not a judging threshold (the sending side gives no label)
S_CRIT_CELL = (4096, 16)                           # rev1: judging cell (rev0: (32768, 8))
S_REF_CELLS = ((32768, 8), (32768, 16))            # reference cells (v8: values only, label fixed DESCRIPTIVE_ONLY) (the 16 x 32k cell exists for Nano only: a31 cannot hold it, s_memory)
MIN_WINDOW_STEPS = 3                               # a transfer window shorter than this many baseline steps is padded (centered)
CLOCK_SKEW_MAX_S = 0.5                             # server `start=` minus client t_send must lie in [0, this]; else window alignment falls back
ARCH_GEOM = {"nano": (4, 27), "a31": (31, 0)}


# ---- commands ------------------------------------------------------------------------------------------------------------
def server_argv(role: str, model: str, variant_dir: str = "") -> list:
    return XS.server_argv(role, model, variant_dir) + EXTRA_SERVER_FLAGS


def server_env(base: dict, path, cache_root: str) -> dict:
    return XS.server_env(base, path, cache_root)


# ---- plan ---------------------------------------------------------------------------------------------------------------
def make_program(rng: random.Random, model: str, section_first: str) -> list:
    steps = [{"kind": "conn_warm", "k": i} for i in range(N_CONN_WARM)]
    steps.append({"kind": "bg_warm"})
    for L in WARM_LENGTHS:
        steps.append({"kind": "len_warm", "L": L})
    steps.append({"kind": "shape_warm", "L": SHAPE_WARM[0], "n": SHAPE_WARM[1]})
    r_steps = []
    for b in rng.sample(list(B_LIST), len(B_LIST)):
        blocks = [{"L": L, "K": K_EVENTS} for L in rng.sample(list(R_LENGTHS), len(R_LENGTHS))]
        r_steps.append({"kind": "R_phase", "b": b, "blocks": blocks})
    cells = s_cells(model)
    s_steps = [{"kind": "S_cell", "L": L, "n": n, "reps": s_reps(L, n)} for (L, n) in rng.sample(cells, len(cells))]
    return steps + (s_steps + r_steps if section_first == "S" else r_steps + s_steps)


def make_plan() -> dict:
    rng = random.Random(f"{JOB}:{SEED}")
    first = [(m, p) for m in MODELS for p in PATHS]
    rng.shuffle(first)
    boots = []
    for block in range(N_BLOCKS):
        combos = first if block % 2 == 0 else list(reversed(first))
        section_first = "S" if block % 2 == 0 else "R"                # sections swap their position between the two blocks
        for m, p in combos:
            boots.append({"boot_id": f"{JOB}_b{block}_{m}_{p}", "block": block, "model": m, "path": p, "mode": "disagg",
                          "section_first": section_first, "program": make_program(rng, m, section_first)})
    gate = []
    for g in XS.make_plan()["gate"]:                                 # same gate as xfer_time (Nano token equality), own ids
        g = dict(g)
        g["boot_id"] = g["boot_id"].replace(XS.JOB, JOB, 1)
        gate.append(g)
    return {"job": JOB, "seed": SEED, "models": list(MODELS), "paths": list(PATHS), "gate": gate, "boots": boots,
            "registered": {"B_LIST": list(B_LIST), "R_LENGTHS": list(R_LENGTHS), "K_EVENTS": K_EVENTS, "OUT_LONG": OUT_LONG, "N_BG": N_BG,
                           "S_CELLS": [list(c) for c in S_CELLS], "S_EXTRA_NANO": [list(c) for c in S_EXTRA_NANO], "S_REPS": S_REPS,
                           "S_REPS_CELL": {f"{k[0]}x{k[1]}": v for k, v in S_REPS_CELL.items()}, "S_CRIT_CELL": list(S_CRIT_CELL)}}


def sha(obj) -> str:
    return XS.sha(obj)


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
    firsts = {b["block"]: b["section_first"] for b in plan["boots"]}
    if len(set(firsts.values())) != len(firsts):
        out.append("section order does not differ between blocks")
    for b in plan["boots"]:
        prog = b["program"]
        rs = [s for s in prog if s["kind"] == "R_phase"]
        ss = [s for s in prog if s["kind"] == "S_cell"]
        if sorted(s["b"] for s in rs) != sorted(B_LIST):
            out.append(f"{b['boot_id']}: R phases != B_LIST")
        for s in rs:
            if sorted(x["L"] for x in s["blocks"]) != sorted(R_LENGTHS) or any(x["K"] != K_EVENTS for x in s["blocks"]):
                out.append(f"{b['boot_id']}: R blocks of b={s['b']} != registered")
        if sorted((s["L"], s["n"]) for s in ss) != sorted(s_cells(b["model"])):
            out.append(f"{b['boot_id']}: S cells != registered for {b['model']}")
        for s in ss:
            if s["reps"] != s_reps(s["L"], s["n"]):
                out.append(f"{b['boot_id']}: S reps of n={s['n']} != registered")
            if not s_memory(b["model"], s["L"], s["n"])["fits"]:
                out.append(f"{b['boot_id']}: S cell L={s['L']} n={s['n']} exceeds {MEM_USE_LIMIT} of the pool")
        if not r_len_ok(b["model"]):
            out.append(f"{b['boot_id']}: R long + {max(B_LIST)} background streams do not fit")
        if max(max(R_LENGTHS) + OUT_LONG, max(L for L, _ in S_CELLS) + OUT_S) > XS.CTX:
            out.append(f"{b['boot_id']}: input + output exceeds --context-length {XS.CTX}")
        if not any(s["kind"] == "shape_warm" for s in prog):
            out.append(f"{b['boot_id']}: no shape warm-up")
    if (max(R_LENGTHS) not in [L for L, _ in S_CELLS]) or SHAPE_WARM[0] * SHAPE_WARM[1] > MAX_PREFILL_TOKENS:
        out.append("registered lengths / shape warm-up inconsistent")
    return out


# ---- first-principles expectation of the sending-side ratio (NOT a measurement; PREREG sec 9) -----------------------------------------
def s_expect(model: str, path: str, L: int, n: int) -> dict:
    """Serial prefill in batches of floor(MAX_PREFILL_TOKENS / L) (min 1) requests, one FIFO transfer queue (single decode session -> one shard,
    conn.py:1586), transfer time per request from xt_spec.xfer_s.  Returns mean transfer-incl.-wait, mean prefill (batch forward) and their ratio."""
    bs = max(1, MAX_PREFILL_TOKENS // L)
    pf, xf = XS.prefill_s(model, L), XS.xfer_s(model, path, L)
    lat, fw, free, i = [], [], 0.0, 0
    t = 0.0
    while i < n:
        k = min(bs, n - i)
        t += k * pf
        for _ in range(k):
            fin = max(t, free) + xf
            free = fin
            lat.append(fin - t)
            fw.append(k * pf)
        i += k
    ml, mf = sum(lat) / len(lat), sum(fw) / len(fw)
    return {"latency_s": ml, "prefill_s": mf, "ratio": ml / mf}


def s_expect_x(model: str, path: str, L: int, n: int) -> dict:
    """rev1 draft v3 expectation of the sending-side ratio X / P1 (model, NOT a measurement).  Same serial prefill / FIFO transfer model as s_expect.  Numerator X = (decode saw Success) -
    (transfer-queue entry) = model transfer time incl. FIFO wait (the batch's requests enter the queue together when their forward ends) + the decode-side confirmation lateness
    (decode polls once per decode step: 0 .. 1 step, mean 1/2 step; step = step_s at batch min(n, 16)).  Denominator P1 = one request's solo prefill (XS.prefill_s), the same boot's n=1 median.
    Returns the transfer-only ratio plus the ratios with +1/2 and +1 decode step on the numerator (the detection limit of X), and the prefill-side confirmation delay bound
    P_max = one batch forward (the poll of a request that was missed in its own pass is only seen after the NEXT batch's forward ends; prefill.py:435-448)."""
    bs = max(1, MAX_PREFILL_TOKENS // L)
    pf, xf = XS.prefill_s(model, L), XS.xfer_s(model, path, L)
    lat, free, i, t = [], 0.0, 0, 0.0
    while i < n:
        k = min(bs, n - i)
        t += k * pf
        for _ in range(k):
            fin = max(t, free) + xf
            free = fin
            lat.append(fin - t)
        i += k
    x = sum(lat) / len(lat)
    step = step_s(model, min(n, max(CUDA_GRAPH_BS)))
    return {"x_s": x, "p1_s": pf, "ratio": x / pf, "ratio_plus_half_step": (x + step / 2) / pf, "ratio_plus_one_step": (x + step) / pf,
            "decode_step_s": step, "p_max_s": min(bs, n) * pf}


# ---- sustained cost after a long request joined the decode batch (formula check, rev1 draft v3; NOT a label) -------------------------------------
HBM_BYTES_PER_S = 2.039e12                         # A100 SXM 80GB peak, the BW of reports/cost_model/ANALYTIC_COST_FORMULAS.md (a0/b0/c0 table); the memory-bound LOWER bound of a time


def join_extra_ms_pred(model: str, L: int) -> float:
    """Extra HBM traffic per decode step caused by ONE more request of context L in the batch, as time: (2s + k*L) / BW  [ms] (analytic_terms.state_bytes_per_request s: the
    state is read and written; kv_bytes_per_token k: the L cached tokens are read).  Closed form of the 2026-10-22 formula set; computed here, never by hand.  Context growth
    during the 128 output tokens (+<=0.4% of 32k) is ignored."""
    a = XS.arch(model)
    return (2 * AT.state_bytes_per_request(a) + AT.kv_bytes_per_token(a) * L) / HBM_BYTES_PER_S * 1e3


# ---- time model (minutes; first-principles from xt_spec constants, NOT measurements) ------------------------------------------------
CUDA_GRAPH_BS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64)   # decode cuda_graph_bs (boot log server_args); a batch of b runs in the next graph size >= b
STEP_S = {"nano": 0.0121, "a31": 0.00853}           # decode step = STEP_S + STEP_PER_G_S * graph_size.  nano: probe 2026-11-22 decode-log medians 14.19 ms (b=8), 16.29 (b=16),
STEP_PER_G_S = {"nano": 0.00026, "a31": 0.0001906}   #   a31 v5: least-squares line through the probe-2 decode-log medians (graph 8: 9.91, 12: 11.20, 16: 11.30, 24: 13.15 ms; residual <= 0.4 ms; the steps are at mixed context, drift 6-11 % per 1000 tokens, see PREREG sec 10); v4 line 5.7 + 0.518 g.  Nano: 15.08 (9 -> graph 12), 17.73 (17 -> graph 24); fit residual <= 0.6 ms.  a31 (probe, b=8 -> 9.85 ms, 9 -> graph 12 -> 11.92 ms; b=16 is an extrapolation)
CLIENT_S = 0.3                                     # per event: scrape x2, thread start/join, json writes
CAP_FACTOR = 1.3                                   # hard cap = ceil(runner estimate x this)


def graph_size(b: int) -> int:
    return next((g for g in CUDA_GRAPH_BS if g >= b), b)


def step_s(model: str, b: int) -> float:
    return STEP_S[model] + STEP_PER_G_S[model] * graph_size(b)


JOIN_MARGIN = 1.25                                 # v5: join window the quiet interval must hold = nominal x this (probe 2: observed / nominal 1.03-1.13 at b = 16, 8; drift inside the window)


def join_window_nominal_s(model: str, b: int, L: int | None = None) -> float:
    """Expected length of the join window [first token, last token] of the long request: OUT_LONG steps at batch b + 1, each step longer by the joined request's own
    context term (xl_spec.join_extra_ms_pred, memory-bound lower bound; v5; L None = without it, the v4 form)."""
    extra = join_extra_ms_pred(model, L) / 1e3 if L else 0.0
    return OUT_LONG * (step_s(model, b + 1) + extra)


def join_window_s(model: str, b: int, L: int | None = None) -> float:
    """Join window length the quiet interval has to hold SHAM_PER_EVENT copies of (nominal x JOIN_MARGIN)."""
    return JOIN_MARGIN * join_window_nominal_s(model, b, L)


def sham_window_max_s(model: str, path: str, L: int, b: int) -> float:
    """Longest window the quiet interval has to hold SHAM_PER_EVENT copies of: the transfer window (>= 3 steps, expected transfer time x XFER_MARGIN) or the join window."""
    w_x = max(MIN_WINDOW_STEPS * step_s(model, b), XFER_MARGIN * XS.xfer_s(model, path, L))
    return max(w_x, join_window_s(model, b, L))


def quiet_s(model: str, path: str, L: int, b: int) -> float:
    """Idle time between the end of one long request and the next send (D1, rev1): the quiet interval [last token + QUIET_LEAD_S, next send - QUIET_TAIL_S] must hold
    SHAM_PER_EVENT non-overlapping windows of the longest registered window length (transfer or join) for THIS (model, path, L, b)."""
    if b == 0:
        return QUIET_B0_S
    return QUIET_LEAD_S + SHAM_PER_EVENT * sham_window_max_s(model, path, L, b) + QUIET_TAIL_S + QUIET_MARGIN_S


def r_event_s(model: str, path: str, L: int, b: int) -> float:
    return XS.prefill_s(model, L) + XS.xfer_s(model, path, L) + join_window_nominal_s(model, b, L) + quiet_s(model, path, L, b) + CLIENT_S


def r_phase_s(model: str, path: str, b: int) -> float:
    ev = sum(K_EVENTS * r_event_s(model, path, L, b) for L in R_LENGTHS)
    if b == 0:
        return ev
    ramp = b * RAMP_STAGGER_S + 1.0 + SETTLE_S + 1.0 + max(quiet_s(model, path, L_, b) for L_ in R_LENGTHS)      # rev1: the first event of an epoch also waits quiet_s
    usable_s = (N_BG - NEED_TOK) * step_s(model, b)
    n_epochs = max(1, -(-ev // usable_s))
    return ev + n_epochs * ramp


def s_rep_s(model: str, path: str, L: int, n: int) -> float:
    pf = XS.prefill_s(model, L)
    xf = XS.xfer_s(model, path, L)
    done = max(n * pf + xf, pf + n * xf)               # prefill is serial; transfers are serial in the one queue of the single decode session
    return done + OUT_S * step_s(model, n) + S_GAP_S + CLIENT_S


def s_cell_s(model: str, path: str, L: int, n: int) -> float:
    return s_reps(L, n) * s_rep_s(model, path, L, n)


BOOT_S = {"nano": 111.0, "a31": 105.0}            # v5: probe boots with fresh caches (ready after 81-111 s Nano, 67-105 s a31); xt_spec.BOOT_S (60 / 75) is kept for the sealed xfer_time


def boot_time_s(model: str, path: str) -> dict:
    warm = N_CONN_WARM * 0.3 + sum(XS.prefill_s(model, L) + XS.xfer_s(model, path, L) + 1.0 for L in WARM_LENGTHS) \
        + s_rep_s(model, path, SHAPE_WARM[0], SHAPE_WARM[1]) + 1.0
    r = sum(r_phase_s(model, path, b) for b in B_LIST)
    s = sum(s_cell_s(model, path, L, n) for (L, n) in s_cells(model))
    total = BOOT_S[model] + XS.STOP_S + XS.CONN_WARM_S + warm + r + s
    return {"boot_s": BOOT_S[model], "warm_s": warm, "R_s": r, "S_s": s, "total_s": total}


def time_model() -> dict:
    per = {f"{m}_{p}": boot_time_s(m, p) for m in MODELS for p in PATHS}
    run_s = sum(v["total_s"] for v in per.values()) * N_BLOCKS
    g = XS.gate_time_s()
    total_min = (run_s + g) / 60.0
    n_req_s = {m: sum(s_reps(L_, n) * n for (L_, n) in s_cells(m)) + 0 for m in MODELS}
    n_req_r = len(B_LIST) * len(R_LENGTHS) * K_EVENTS + sum(B_LIST) * 0
    return {"per_boot_pair_min": {k: {kk: round(vv / 60, 2) for kk, vv in v.items()} for k, v in per.items()},
            "gate_min": round(g / 60, 2), "runner_total_min": round(total_min, 1), "hard_cap_min": hard_cap_min(round(total_min, 1)),
            "gpu_hours_expected_2gpu": round(2 * total_min / 60, 2), "gpu_hours_at_cap_2gpu": round(2 * hard_cap_min(round(total_min, 1)) / 60, 2),
            "long_requests_per_boot": {"R": n_req_r, "S": n_req_s}}


def hard_cap_min(total_min: float) -> int:
    return int(-(-total_min * CAP_FACTOR // 1))


def hard_cap_registered() -> int:
    t = time_model()
    return t["hard_cap_min"]


HARD_CAP_MIN = hard_cap_registered()


if __name__ == "__main__":
    plan = make_plan()
    print(json.dumps({"plan_sha": sha(plan), "problems": plan_problems(plan), "boots": len(plan["boots"]), "gate_boots": len(plan["gate"]),
                      "hard_cap_min": HARD_CAP_MIN, "time_model": time_model()}, indent=1))
