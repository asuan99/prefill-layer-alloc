#!/usr/bin/env python3
"""Registered constants, plan, command builders and time model of the output-mismatch + background-count x graph-size grid Job
(DESIGN_xfer_grid_2026-11-23.html, PREREG_XFER_GRID rev0 DRAFT, NOT SEALED).

One Job on 2 x A100, NVLink only (no TCP), image = the xfer image of xfer_time / xfer_load.  Two sections:
  MM  (question a) mismatch section: the same 80 prompts of 4k tokens (5 bundles of 16 = the prompts of the earlier xfer_load cell S 4k x 16, reps 0..4) are sent
      to a UNIFIED Nano server (GPU 1 = the GPU the decode server of the disaggregated mode runs on) and to the DISAGGREGATED Nano pair; 3 boots each.
  GRID (question d) grid section: background streams b in {8, 11, 12, 15, 16, 23} x long request 4k / 32k, decode-server step times from the server log (primary)
      and from client chunk stamps (parallel), a31 (judging) and Nano (descriptive); 2 blocks (b order reversed in block 1).
Reuses xfer_load/xl_spec.py (R-section constants, quiet interval, time functions) and xfer_time/xt_spec.py (models, prompts, server arguments, gate) WITHOUT changing
them: both stay byte-identical to their seals.  Paths are lexical (os.path.abspath, Path.parent), never Path.resolve(): in the Job results/ is a symlink.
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
XL_DIR = HERE.parent / "xfer_load"                  # lexical siblings (results/xfer_load, results/xfer_time): copied into the volume with the rest of results/
XT_DIR = HERE.parent / "xfer_time"
sys.path.insert(0, str(XL_DIR))
sys.path.insert(0, str(XT_DIR))
sys.path.insert(0, str(ENG / "scripts" / "costmodel"))
import xl_spec as L  # noqa: E402
import xt_spec as XS  # noqa: E402
import analytic_terms as AT  # noqa: E402

JOB = "XGRID"
SEED = 20261124
MODELS = XS.MODELS                                   # ("nano", "a31")
PATH = "nvlink"                                      # the only transfer path (design sec 2: TCP is not part of this Job)
MAX_ATTEMPTS = 2                                     # boot attempts per boot (1 reboot); a boot whose transfer session died is never OK (rev0 repair, sec 5)
MAX_REBOOTS_TOTAL = 3                                # Job-wide: after this many reboots the remaining failing boots are not retried (time safety)

# ---- server configuration: xt_spec arguments + xl_spec EXTRA flag + decode log every step ---------------------------------
DECODE_LOG_INTERVAL = 1                              # --decode-log-interval (default 40): one "Decode batch [N]" line per step
LOG_ENV = {"SGLANG_LOG_MS": "1", "SGLANG_LOG_FORWARD_ITERS": "1"}     # ms stamps in log lines; [forward_ct] numbers (probe_2026-11-23 an2.py)
UNIFIED_GPU = 1                                      # the unified server sits on the GPU the decode server of the disaggregated mode uses
CUDA_GRAPH_BS = L.CUDA_GRAPH_BS                      # captured list (boot log "Capture cuda graph bs"); a boot whose log lacks 12/16/24 is invalid

# ---- MM: mismatch section ----------------------------------------------------------------------------------------------
MM_L = 4096
MM_N = 16                                            # prompts per bundle (sent at once)
MM_BUNDLES = 5
MM_OUT = 16                                          # output tokens (ignore_eos), temperature 0
MM_GAP_S = L.S_GAP_S                                 # idle after every bundle (= the earlier cell's gap)
MM_REPS = (1, 2, 3)                                  # repetition 1, 2 plain; 3 with logprob; then SERIAL (one request at a time)
MM_LP_REP = 3
LP_TOP_UNIFIED, LP_TOP_PREFILL, LP_TOP_DECODE = 2, 0, 2   # top_logprobs_num: unified body; disaggregated prefill body (0: top-2 there kills the prefill tokenizer manager); decode body
GRID_BLOCKS = 2                                      # a31 grid boots = grid blocks (the plan-size knob; default 2).  Blocks 0, 1 pair an a31 G boot with a Nano D grid boot; further blocks are a31 G boots only
N_BOOTS = {"U": 3, "D": 3, "G": GRID_BLOCKS}
D_GRID_INDEX = (0, 2)                                # of the 3 D boots in time order: the first and the last continue into the grid section
MM_STAGES = ("rep1", "rep2", "rep3_logprob", "serial")
SHAPE_WARM = L.SHAPE_WARM                            # one discard burst 4 x 4096 (tag s4r0), as in the earlier Job

# ---- GRID --------------------------------------------------------------------------------------------------------------
B_GRID = (8, 11, 12, 15, 16, 23)
WITHIN_GRAPH = ((8, 11), (12, 15), (16, 23))         # post-join batch b+1 pads to the same cuda graph (12 / 16 / 24)
BOUNDARY = ((11, 12), (15, 16))                      # the graph size changes across the pair
R_LENGTHS = L.R_LENGTHS                              # (4096, 32768)
K_EVENTS = 10                                        # per (boot, b, length): user decision 2026-12-01 "2부팅 10건" (xl_spec.K_EVENTS = 5 is the earlier Job's value; the time model patches it)
OUT_LONG, BG_LEN = L.OUT_LONG, L.BG_LEN
N_BG = 4000                                          # background output tokens of a grid epoch (the earlier Job's value; runner BgGrid uses THIS constant, not xl_spec.N_BG)
EPOCH_EVENTS = 2                                     # audit r2 (A): one 4k and one 32k event per background epoch; the epoch is renewed after every 2 events, whatever the real event time
EPOCH_COVER_MARGIN = 1.3                             # modelled epoch life x this must fit inside N_BG decode steps (plan_problems)
GRID_MODELS = ("a31", "nano")                        # a31 judges, Nano is descriptive
JUDGE_MODEL = "a31"
# step-time windows from the decode log (rev0, sec 4 of the PREREG)
PRE_WIN_S = (2.0, 0.5)                               # baseline before the event: [t_send - 2.0, t_send - 0.5]
POST_WIN_S = (0.4, 1.9)                              # baseline after the join ended: [t_dec_end + 0.4, t_dec_end + 1.9]  (inside the next quiet interval: quiet_s >= 0.4 + 2 w + 0.5)
JOIN_LINE_PAD_S = 0.1                                # decode-log lines of the join window: running-req == b + 1 inside [t_dec_first - pad, t_dec_end + pad]
MIN_JOIN_GAPS = 60                                   # fewer consecutive-step gaps in the join window than this (of ~128) -> event excluded (LOG_WINDOW_THIN; also catches a clock mismatch)
MIN_BASE_GAPS = 30                                   # same for each baseline window
MIN_EVENTS_CELL = 6                                  # valid events per (boot, b, length) cell (of K_EVENTS = 10; audit r2 C: 6); fewer -> that (boot, b) is incomplete
MAX_LEN_COUNT_DIFF = 2                               # audit r2 C: the valid counts of the two lengths of one (boot, b) differ by at most this
POS_RANGE_MAX = 0.25                                 # audit r2 B: mean epoch position of a length may differ by at most this between b values of a boot, else 가르지 못함
STALL_MIN_S = 0.2                                    # all-background-streams stall: every stream silent for the same > 0.2 s
SHARE_MIN = 2.0 / 3.0                                # the 2/3 share of the registered rule
N_BOOT = 2000
CI_Q = (0.025, 0.975)

# ---- MM analysis constants ------------------------------------------------------------------------------------------------
MM_DISAGG_ONLY_MIN_FRAC = 12 / 240                   # "분리 모드에서만": disaggregated pair-sum fraction >= 12/240 with the unified pair-sum 0
MM_REUSE_MIN_DIFF_PER_80 = 4                         # audit r2 D: with a disaggregated boot reused from a not-OK attempt, 분리 모드에서만 needs >= 4 / 80 in the pairs WITHOUT that boot
MM_CLOSE_PCT = 0.05                                  # "접전 자리": gap of the first mismatching position in the lowest 5 % of the boot's gap distribution ...
MM_CLOSE_SHARE = 0.90                                # ... for >= 90 % of the mismatching pairs
MM_FAR_PCT = 0.50                                    # outside the lower half -> counted separately per mode
DUMMY = (0.0, 0)                                     # (logprob 0.0, token id 0): the value disaggregated mode returns for the first token's top-k

JOIN_BATCH_TOL_S = 0.002                             # prefill-batch grouping of per-request log lines (forward-entry stamps within this)


def graph_size(b: int) -> int:
    return L.graph_size(b)


def graph_list_ok(captured) -> bool:
    """The captured cuda-graph list must contain exactly {12, 16, 24} between 9 and 24 (the sizes the grid's post-join batches pad to)."""
    return captured is not None and sorted(x for x in captured if 9 <= x <= 24) == [12, 16, 24]


def r_memory_grid(model: str, L_: int, b: int) -> dict:
    need = (L_ + OUT_LONG + L.DECODE_RESERVED_TOKENS) + b * (BG_LEN + N_BG + L.DECODE_RESERVED_TOKENS)
    pool = min(L.POOL_TOKENS_OBSERVED[model].values())
    return {"tokens_needed": need, "pool_tokens": pool, "frac": need / pool, "fits": need <= L.MEM_USE_LIMIT * pool}


def epoch_life_s(model: str, b: int, first: int) -> float:
    """Modelled life of one epoch: start-up (ramp, settle, the first quiet interval) + the two events (each incl. its trailing quiet interval)."""
    second = [x for x in R_LENGTHS if x != first][0]
    ramp = b * L.RAMP_STAGGER_S + 1.0 + L.SETTLE_S + 1.0 + L.quiet_s(model, PATH, first, b)
    return ramp + L.r_event_s(model, PATH, first, b) + L.r_event_s(model, PATH, second, b)


def epoch_cover_ok(model: str, b: int) -> bool:
    return all(EPOCH_COVER_MARGIN * epoch_life_s(model, b, f) <= N_BG * L.step_s(model, b) for f in R_LENGTHS)


def groups_ok() -> bool:
    """The registered grouping must be true of the captured list: pairs inside WITHIN_GRAPH share the post-join graph, BOUNDARY pairs do not."""
    return (all(graph_size(a + 1) == graph_size(b + 1) for a, b in WITHIN_GRAPH)
            and all(graph_size(a + 1) != graph_size(b + 1) for a, b in BOUNDARY))


def pred_diff_ms(model: str) -> float:
    """k * (32768 - 4096) / BW: formula expectation of the 32k - 4k step difference (xl_spec.join_extra_ms_pred -> analytic_terms; never by hand)."""
    return L.join_extra_ms_pred(model, max(R_LENGTHS)) - L.join_extra_ms_pred(model, min(R_LENGTHS))


# ---- prompts ---------------------------------------------------------------------------------------------------------------
def mm_prompt(bundle: int, i: int) -> list:
    """Bundle j, member i = the prompt of xfer_load run_burst(L=4096, n=16, rep=j) request i (tag s16r<j>): the same token ids as the earlier Job's cell S 4k x 16."""
    return XS.make_prompt(MM_L, f"s{MM_N}r{bundle}", i)


def mm_keys() -> list:
    return [(j, i) for j in range(MM_BUNDLES) for i in range(MM_N)]


# ---- commands --------------------------------------------------------------------------------------------------------------
def server_argv(role: str, model: str, variant_dir: str = "") -> list:
    a = XS.server_argv(role, model, variant_dir) + L.EXTRA_SERVER_FLAGS
    if role == "unified":
        i = a.index("--base-gpu-id")
        a[i + 1] = str(UNIFIED_GPU)
    if role in ("decode", "unified"):
        a += ["--decode-log-interval", str(DECODE_LOG_INTERVAL)]
    return a


def server_env(base: dict, path, cache_root: str) -> dict:
    env = XS.server_env(base, path, cache_root)
    env.update(LOG_ENV)
    env["TZ"] = "UTC"                                  # log stamps are read as UTC (xg_analyze.parse_decode_steps); the runner also checks the clock pair at the first warm-up
    return env


# ---- plan --------------------------------------------------------------------------------------------------------------------
def make_program(rng: random.Random, model: str, kind: str, block, b_order, first_len=None, k_events=None) -> list:
    k_events = K_EVENTS if k_events is None else k_events
    steps = [{"kind": "conn_warm", "k": i} for i in range(XS.N_CONN_WARM)]
    if kind in ("U", "D"):
        steps.append({"kind": "len_warm", "L": MM_L})
        steps.append({"kind": "shape_warm", "L": SHAPE_WARM[0], "n": SHAPE_WARM[1]})
        for rep in MM_REPS:
            steps.append({"kind": "MM_rep", "rep": rep, "lp": rep == MM_LP_REP})
        steps.append({"kind": "MM_serial"})
    if kind in ("D", "G") and block is not None:
        steps.append({"kind": "bg_warm"})
        for Lw in (min(R_LENGTHS), max(R_LENGTHS)):
            if not (kind == "D" and Lw == MM_L):          # D already warmed 4096 in the MM section
                steps.append({"kind": "len_warm", "L": Lw})
        for b in b_order:
            L1 = first_len[b][block % 2]                  # M1 (audit r1): which length opens the phase flips between blocks (per b)
            L2 = [x for x in R_LENGTHS if x != L1][0]
            # audit r2 (A): an epoch = 2 events (4k + 32k); the order of the two lengths flips EVERY epoch, so each length sits at epoch position 0 in exactly k/2 epochs
            blocks = [{"L": L_, "K": 1} for e in range(k_events) for L_ in ((L1, L2) if e % 2 == 0 else (L2, L1))]
            steps.append({"kind": "R_phase", "b": b, "blocks": blocks})
    return steps


def make_plan(n_blocks: int = None, k_events: int = None) -> dict:
    """n_blocks = a31 grid boots (the plan-size knob; default GRID_BLOCKS), k_events = events per (boot, b, length) (default K_EVENTS)."""
    n_blocks = GRID_BLOCKS if n_blocks is None else n_blocks
    k_events = K_EVENTS if k_events is None else k_events
    rng = random.Random(f"{JOB}:{SEED}")
    perm = rng.sample(list(B_GRID), len(B_GRID))
    lo_first = set(perm[:len(B_GRID) // 2])                                    # half of the b values start with 4k in even blocks, half with 32k
    first_len = {b: ((min(R_LENGTHS), max(R_LENGTHS)) if b in lo_first else (max(R_LENGTHS), min(R_LENGTHS))) for b in B_GRID}
    b_blk0 = rng.sample(list(B_GRID), len(B_GRID))
    b_orders = [b_blk0, list(reversed(b_blk0))]          # position-balanced: every b sits at p in block 0 and 5 - p in block 1
    start = rng.choice("UD")
    ud = [(start if i % 2 == 0 else ("D" if start == "U" else "U")) for i in range(N_BOOTS["U"] + N_BOOTS["D"])]
    counters = {"U": 0, "D": 0, "G": 0}
    seq = []
    for k in ud:
        seq.append((k, counters[k]))
        counters[k] += 1
    boots = []
    for kind, idx in seq:
        block = D_GRID_INDEX.index(idx) if (kind == "D" and idx in D_GRID_INDEX) else None
        boots.append({"kind": kind, "idx": idx, "block": block, "model": "nano"})
    out = []
    for bt in boots:
        if bt["kind"] == "D" and bt["block"] is not None:
            g = {"kind": "G", "idx": bt["block"], "block": bt["block"], "model": "a31"}
            if rng.random() < 0.5:
                out += [g, bt]
            else:
                out += [bt, g]
        else:
            out.append(bt)
    for blk in range(len(D_GRID_INDEX), n_blocks):                             # extra a31 grid blocks: inserted at seeded positions
        out.insert(rng.randrange(len(out) + 1), {"kind": "G", "idx": blk, "block": blk, "model": "a31"})
    full = []
    for pos, bt in enumerate(out):
        kind = bt["kind"]
        mode = "unified" if kind == "U" else "disagg"
        b_order = b_orders[bt["block"] % 2] if bt["block"] is not None else None
        full.append({"boot_id": f"{JOB}_{kind.lower()}{bt['idx']}", "kind": kind, "idx": bt["idx"], "pos": pos, "block": bt["block"], "model": bt["model"],
                     "mode": mode, "path": None if mode == "unified" else PATH, "b_order": b_order,
                     "program": make_program(rng, bt["model"], kind, bt["block"], b_order, first_len, k_events)})
    gate = []
    for g in XS.make_plan()["gate"]:                     # the xfer_time gate (Nano unified vs disaggregated greedy tokens), NVLink only, own ids
        if g["path"] not in (None, PATH):
            continue
        g = dict(g)
        g["boot_id"] = g["boot_id"].replace(XS.JOB, JOB, 1)
        gate.append(g)
    return {"job": JOB, "seed": SEED, "models": list(MODELS), "path": PATH, "gate": gate, "boots": full, "params": {"n_blocks": n_blocks, "k_events": k_events},
            "first_len": {str(b): list(v) for b, v in first_len.items()},
            "registered": {"B_GRID": list(B_GRID), "WITHIN_GRAPH": [list(x) for x in WITHIN_GRAPH], "BOUNDARY": [list(x) for x in BOUNDARY],
                           "R_LENGTHS": list(R_LENGTHS), "K_EVENTS": k_events, "MM": [MM_L, MM_N, MM_BUNDLES, MM_OUT], "N_BOOTS": {**N_BOOTS, "G": n_blocks},
                           "D_GRID_INDEX": list(D_GRID_INDEX), "MM_REPS": list(MM_REPS), "STALL_MIN_S": STALL_MIN_S, "SHARE_MIN": SHARE_MIN}}


def sha(obj) -> str:
    return XS.sha(obj)


def mm_memory_ok() -> bool:
    return True


def plan_problems(plan: dict) -> list:
    out = []
    ids = [b["boot_id"] for b in plan["boots"]] + [b["boot_id"] for b in plan["gate"]]
    if len(set(ids)) != len(ids):
        out.append("duplicate boot ids")
    kinds = [b["kind"] for b in plan["boots"]]
    nb, ke = plan["params"]["n_blocks"], plan["params"]["k_events"]
    for k, n in {**N_BOOTS, "G": nb}.items():
        if kinds.count(k) != n:
            out.append(f"{k} boots {kinds.count(k)} != {n}")
    ud = [k for k in kinds if k in "UD"]
    if any(a == b for a, b in zip(ud, ud[1:])):
        out.append("U and D boots do not alternate in time")
    if sorted(b["idx"] for b in plan["boots"] if b["kind"] == "D" and b["block"] is not None) != sorted(D_GRID_INDEX):
        out.append("grid-continuing D boots are not the registered ones")
    pos = {b["boot_id"]: b["pos"] for b in plan["boots"]}
    if sorted(pos.values()) != list(range(len(pos))):
        out.append("boot positions are not 0..n-1")
    if not groups_ok():
        out.append("WITHIN_GRAPH / BOUNDARY do not match the cuda-graph list")
    for blk in range(nb):
        in_blk = [b for b in plan["boots"] if b["block"] == blk]
        want = [("a31", "G"), ("nano", "D")] if blk < len(D_GRID_INDEX) else [("a31", "G")]
        if sorted((b["model"], b["kind"]) for b in in_blk) != want:
            out.append(f"block {blk} does not hold the registered boots {want}")
        if len({tuple(b["b_order"]) for b in in_blk}) != 1:
            out.append(f"block {blk}: the boots do not share one b order")
    ords = {blk: next((tuple(b["b_order"]) for b in plan["boots"] if b["block"] == blk), None) for blk in range(nb)}
    if nb >= 2 and (ords[0] == ords[1] or any(ords[k] != ords[k % 2] for k in range(nb))):
        out.append("b order does not alternate (forward / reversed) between blocks")
    # M1: inside every epoch the two lengths alternate; which length is first flips between blocks, per b, with the same orientation for every boot of a block
    first_by_blk = {}
    for b in plan["boots"]:
        if b["block"] is None:
            continue
        for s_ in [s_ for s_ in b["program"] if s_["kind"] == "R_phase"]:
            seqL = [x["L"] for x in s_["blocks"]]
            L1 = seqL[0]
            L2 = [x for x in R_LENGTHS if x != L1][0]
            want = [L_ for e in range(ke) for L_ in ((L1, L2) if e % 2 == 0 else (L2, L1))]
            if ke % 2 or len(seqL) != 2 * ke or any(x["K"] != 1 for x in s_["blocks"]) or seqL != want:
                out.append(f"{b['boot_id']}: events of b={s_['b']} are not {ke} epochs of (4k, 32k) with the order flipping every epoch (k must be even)")
            for ln in R_LENGTHS:
                pos0 = sum(1 for e in range(ke) if seqL[2 * e:2 * e + 2][0:1] == [ln]) if len(seqL) == 2 * ke else -1
                if pos0 != ke // 2:
                    out.append(f"{b['boot_id']}: b={s_['b']}: length {ln} is at epoch position 0 in {pos0} of {ke} epochs (must be {ke // 2})")
            first_by_blk.setdefault((s_["b"], b["block"]), set()).add(L1)
    for (bb, blk), v in first_by_blk.items():
        if len(v) != 1:
            out.append(f"b={bb} block {blk}: boots disagree on which length is first")
    for bb in B_GRID:
        n_lo = sum(1 for blk in range(nb) if first_by_blk.get((bb, blk)) == {min(R_LENGTHS)})
        n_hi = sum(1 for blk in range(nb) if first_by_blk.get((bb, blk)) == {max(R_LENGTHS)})
        if abs(n_lo - n_hi) > nb % 2 or n_lo + n_hi != nb:
            out.append(f"b={bb}: first-length position is not balanced over the blocks ({n_lo} x 4k first, {n_hi} x 32k first)")
    for b in plan["boots"]:
        prog = b["program"]
        k = b["kind"]
        if k in ("U", "D"):
            if [s["rep"] for s in prog if s["kind"] == "MM_rep"] != list(MM_REPS) or sum(1 for s in prog if s["kind"] == "MM_serial") != 1:
                out.append(f"{b['boot_id']}: MM section != registered")
            if [s["lp"] for s in prog if s["kind"] == "MM_rep"] != [r == MM_LP_REP for r in MM_REPS]:
                out.append(f"{b['boot_id']}: logprob repetition != registered")
        rs = [s for s in prog if s["kind"] == "R_phase"]
        if b["block"] is None and rs:
            out.append(f"{b['boot_id']}: grid phases in a boot without a block")
        if b["block"] is not None:
            if [s["b"] for s in rs] != list(b["b_order"]) or sorted(s["b"] for s in rs) != sorted(B_GRID):
                out.append(f"{b['boot_id']}: R phases != B_GRID in the block's order")
            for bb in B_GRID:
                m = r_memory_grid(b["model"], max(R_LENGTHS), bb)
                if not m["fits"]:
                    out.append(f"{b['boot_id']}: long {max(R_LENGTHS)} + {bb} background streams do not fit ({m['frac']:.2f} of the pool)")
                if not epoch_cover_ok(b["model"], bb):
                    out.append(f"{b['boot_id']}: a background epoch of b={bb} ({N_BG} tokens) does not cover its 2 events with margin {EPOCH_COVER_MARGIN}")
        if k in ("D", "G") and b["block"] is not None and k == "D":
            idx_mm = max(i for i, s in enumerate(prog) if s["kind"] == "MM_serial")
            idx_r = min(i for i, s in enumerate(prog) if s["kind"] == "R_phase")
            if idx_mm > idx_r:
                out.append(f"{b['boot_id']}: the mismatch section must come before the grid section")
        if max(max(R_LENGTHS) + OUT_LONG, MM_L + MM_OUT) > XS.CTX:
            out.append(f"{b['boot_id']}: input + output exceeds --context-length {XS.CTX}")
        if (b["mode"] == "unified") != (k == "U"):
            out.append(f"{b['boot_id']}: mode != kind")
    for g in plan["gate"]:
        if max(r["L"] for r in g["requests"]) + max(r["out_tokens"] for r in g["requests"]) > XS.CTX:
            out.append(f"{g['boot_id']}: input + output exceeds --context-length")
    if sorted(g["mode"] for g in plan["gate"]) != ["disagg", "unified"]:
        out.append("gate must hold one unified and one disaggregated NVLink boot")
    if len({mm_prompt(j, i)[1] for j, i in mm_keys()}) < 2 or len(mm_keys()) != MM_BUNDLES * MM_N:
        out.append("MM prompt set malformed")
    return out


# ---- time model (minutes; first-principles from xt_spec / xl_spec constants, NOT measurements) -------------------------------
def mm_burst_s(model: str, mode: str) -> float:
    if mode == "disagg":
        return L.s_rep_s(model, PATH, MM_L, MM_N)
    return MM_N * XS.prefill_s(model, MM_L) + MM_OUT * L.step_s(model, MM_N) + MM_GAP_S + L.CLIENT_S


def mm_serial_s(model: str, mode: str) -> float:
    one = XS.prefill_s(model, MM_L) + (XS.xfer_s(model, PATH, MM_L) if mode == "disagg" else 0.0) + MM_OUT * L.step_s(model, 1) + L.CLIENT_S
    return MM_BUNDLES * MM_N * one


def mm_section_s(model: str, mode: str) -> float:
    return len(MM_REPS) * MM_BUNDLES * mm_burst_s(model, mode) + mm_serial_s(model, mode)


def grid_section_s(model: str, k_events: int = None) -> float:
    """Sum over b of k epochs; every epoch = start-up (bg ramp, settle, first quiet interval) + one 4k and one 32k event (audit r2 A)."""
    k = K_EVENTS if k_events is None else k_events
    tot = 0.0
    for b in B_GRID:
        for e in range(k):
            f = R_LENGTHS[e % 2]
            tot += epoch_life_s(model, b, f)
    return tot


def warm_s(model: str, mode: str, kind: str, block) -> float:
    p = PATH if mode == "disagg" else None
    w = XS.N_CONN_WARM * 0.3
    xf = (lambda Lw: XS.xfer_s(model, PATH, Lw)) if mode == "disagg" else (lambda Lw: 0.0)
    lens = []
    if kind in ("U", "D"):
        lens.append(MM_L)
        w += mm_burst_s(model, mode) + 1.0
    if block is not None:
        w += XS.prefill_s(model, L.BG_WARM_LEN) + 1.0
        lens += [Lw for Lw in (min(R_LENGTHS), max(R_LENGTHS)) if not (kind == "D" and Lw == MM_L)]
    return w + sum(XS.prefill_s(model, Lw) + xf(Lw) + 1.0 for Lw in lens)


def boot_time_s(boot: dict, k_events: int = None) -> dict:
    m, mode, k = boot["model"], boot["mode"], boot["kind"]
    mm = mm_section_s(m, mode) if k in ("U", "D") else 0.0
    gr = grid_section_s(m, k_events) if boot["block"] is not None else 0.0
    wm = warm_s(m, mode, k, boot["block"])
    total = L.BOOT_S[m] + XS.STOP_S + (XS.CONN_WARM_S if mode == "disagg" else 0.0) + wm + mm + gr
    return {"boot_s": L.BOOT_S[m], "warm_s": wm, "MM_s": mm, "GRID_s": gr, "total_s": total}


def gate_time_s() -> float:
    """Nano unified + NVLink disaggregated gate boots (xt_spec.gate_time_s counts three boots; this Job has two)."""
    one = 0.0
    n_of = lambda L_: XS.GATE_PROMPTS if L_ in XS.GATE_LENGTHS else 1  # noqa: E731
    for L_ in XS.GATE_LENGTHS + XS.GATE_LONG_LENGTHS:
        one += n_of(L_) * (XS.prefill_s("nano", L_) + 0.011 * XS.GATE_OUT_TOKENS + XS.CLIENT_S)
    xf = sum(n_of(L_) * XS.xfer_s("nano", PATH, L_) for L_ in XS.GATE_LENGTHS + XS.GATE_LONG_LENGTHS)
    return 2 * (L.BOOT_S["nano"] + XS.STOP_S + XS.CONN_WARM_S) + 2 * one + xf


def time_model(plan: dict | None = None) -> dict:
    plan = plan or make_plan()
    per = {b["boot_id"]: boot_time_s(b, plan["params"]["k_events"]) for b in plan["boots"]}
    run_s = sum(v["total_s"] for v in per.values())
    g = gate_time_s()
    total_min = round((run_s + g) / 60.0, 1)
    one_gpu_s = sum(per[b["boot_id"]]["total_s"] for b in plan["boots"] if b["kind"] == "U") + (L.BOOT_S["nano"] + XS.STOP_S + XS.CONN_WARM_S) + g / 2   # unified boots (GPU 1 only) + the gate's unified boot (rough half of the gate)
    cap = hard_cap_min(total_min)
    return {"per_boot_min": {k: {kk: round(vv / 60, 2) for kk, vv in v.items()} for k, v in per.items()},
            "gate_min": round(g / 60, 2), "runner_total_min": total_min, "hard_cap_min": cap,
            "gpu_hours_expected_2gpu": round(2 * total_min / 60, 2), "gpu_hours_at_cap_2gpu": round(2 * cap / 60, 2),
            "one_gpu_only_min": round(one_gpu_s / 60, 1), "both_gpu_time_frac": round(1 - one_gpu_s / (run_s + g), 3),
            "minutes_by_kind": {k: round(sum(per[b["boot_id"]]["total_s"] for b in plan["boots"] if b["kind"] == k) / 60, 1) for k in "UDG"},
            "within_360_min_principle": total_min <= 360 and cap <= 360, "plan_sha": sha(plan), "params": plan["params"]}


def hard_cap_min(total_min: float) -> int:
    return int(-(-total_min * L.CAP_FACTOR // 1))


HARD_CAP_MIN = time_model()["hard_cap_min"]


if __name__ == "__main__":
    plan = make_plan()
    print(json.dumps({"plan_sha": sha(plan), "problems": plan_problems(plan), "boots": len(plan["boots"]), "gate_boots": len(plan["gate"]),
                      "order": [b["boot_id"] for b in plan["boots"]], "hard_cap_min": HARD_CAP_MIN, "time_model": time_model(plan)}, indent=1))
