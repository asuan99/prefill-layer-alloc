#!/usr/bin/env python3
"""Registered analysis of the output-mismatch + background-count x graph-size grid Job (PREREG_XFER_GRID rev0 DRAFT, NOT SEALED).  `xg_analyze.py RAW_DIR [--out JSON]`.

Output labels are the ones of the design (DESIGN_xfer_grid_2026-11-23.html sec 3 and 4); no rule is added after the data.  Pure functions are unit-tested on synthetic input
(tests/test_xfer_grid_analyze.py), and every rule has a test that FAILS when the rule is broken (mutation tests).

MM  question a: first-16-token mismatch counts between boots of one mode, within a boot (repetitions), concurrent vs one at a time; first mismatching position and token pair;
    difference of the two modes' ratios (95 % interval, boot PAIRS resampled); close-call rule from the logprob repetition (positions >= 1 only; position 0 counted per mode).
GRID question d: decode-server step times from the decode log (primary) and client chunk stamps (parallel): 32k - 4k step difference per background count b, divided by the
    formula k * (32768 - 4096) / BW; 2/3 rule across the three within-graph and two boundary intervals.
The "conservative choices" (rule gaps closed toward the safer label) are the constants / branches marked CHOICE-n; PREREG sec 5 lists them.
"""
from __future__ import annotations

import argparse
import bisect
import calendar
import json
import math
import os
import random
import re
import statistics as st
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import xg_spec as G  # noqa: E402  (puts xfer_load/ and xfer_time/ on sys.path)
import xl_analyze as XA  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_spec as XS  # noqa: E402

LABEL_NO_TRANSFER_NEEDED = "전달 없이도 생김"
LABEL_SAME_SIZE = "같은 크기"
LABEL_DISAGG_ONLY = "분리 모드에서만"
LABEL_CLOSE = "접전 자리"
LABEL_UNRESOLVED = "가르지 못함"
LABEL_GRAPH = "graph 크기 쪽"
LABEL_BG = "배경 건수 쪽"
LABEL_NOT_REPRODUCED = "재현 안 됨"

# CHOICE-4 (MM, "같은 크기"): the CI of the ratio difference is built from only 3 boot pairs per mode and is wide; "same size" is therefore NOT claimed when the point difference
# of the two ratios is itself as large as the registered disaggregated-only threshold.
MM_SAME_SIZE_MAX_ABS_DIFF = G.MM_DISAGG_ONLY_MIN_FRAC
# Switches of the grid conservative choices.  They are True in the registered analysis; the tests turn each one off to show that the rule it guards changes a label
# (a test that still passes with the rule broken would not be a test).
TOTAL_MUST_RESOLVE = True        # CHOICE-6
CONFLICT_BLOCKS = True           # CHOICE-11 (rev0.1): the two boots' boundary shares on opposite sides (one >= 2/3, the other <= 1/3) -> 가르지 못함


# =============================================================== parsers (decode log, unified log, prefill batch lines) ====================
_DEC_STEP = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?\] Decode batch \[(\d+)\], #running-req: (\d+),.*?cuda graph: (\w+)")
_UNI = re.compile(r"Req Time Stats\(rid=(?P<rid>[^,]+), input len=(?P<inp>\d+), output len=(?P<out>\d+), type=unified\): "
                  r"queue_duration=(?P<q>[\d.]+)ms, forward_duration=(?P<f>[\d.]+)ms, start_time=(?P<start>[\d.]+)")
_PBATCH2 = re.compile(r"Prefill batch(?: \[\d+\])?, #new-seq: (\d+), #new-token: (\d+)")
_SEC_CACHE: dict = {}


def _utc_sec(s: str) -> float:
    v = _SEC_CACHE.get(s)
    if v is None:
        v = float(calendar.timegm((int(s[0:4]), int(s[5:7]), int(s[8:10]), int(s[11:13]), int(s[14:16]), int(s[17:19]), 0, 0, 0)))
        _SEC_CACHE[s] = v
    return v


def parse_decode_steps(text: str) -> dict:
    """Decode-server step lines (one per step at --decode-log-interval 1): rows (wall_s, forward_ct, running, graph) sorted as written.  Wall time = the container's UTC
    stamp (probe_2026-11-23: same host as the client).  Without SGLANG_LOG_MS the stamps have 1 s resolution: flagged `ms_resolution` False."""
    rows, ms = [], True
    for ln in text.splitlines():
        m = _DEC_STEP.match(ln)
        if not m:
            continue
        frac = m.group(2)
        if frac is None:
            ms = False
        rows.append((_utc_sec(m.group(1)) + (float(frac) if frac else 0.0), int(m.group(3)), int(m.group(4)), m.group(5) == "True"))
    return {"rows": rows, "times": [r[0] for r in rows], "ms_resolution": ms and bool(rows)}


def parse_unified_stats(text: str) -> dict:
    """{rid: {forward_entry_s, ...}} from `type=unified` Req Time Stats lines: forward entry = start_time + queue_duration (the stamp shared by the requests of one prefill batch)."""
    out = {}
    for m in _UNI.finditer(text):
        g = m.groupdict()
        out[g["rid"]] = {"forward_entry_s": float(g["start"]) + float(g["q"]) / 1e3, "input_len": int(g["inp"]), "forward_s": float(g["f"]) / 1e3}
    return out


def prefill_batch_hist(text: str) -> dict:
    h = {}
    for m in _PBATCH2.finditer(text):
        k = f"seq{m.group(1)}_tok{m.group(2)}"
        h[k] = h.get(k, 0) + 1
    return h


def group_batches(entries: dict, tol: float = G.JOIN_BATCH_TOL_S) -> dict:
    """{key: batch members (sorted tuple of keys)} for {key: forward-entry stamp}: stamps closer than `tol` to their predecessor (in time order) belong to one forward."""
    order = sorted(entries, key=lambda k: entries[k])
    groups, cur, last = [], [], None
    for k in order:
        t = entries[k]
        if last is not None and t - last > tol:
            groups.append(cur)
            cur = []
        cur.append(k)
        last = t
    if cur:
        groups.append(cur)
    return {k: tuple(sorted(grp, key=str)) for grp in groups for k in grp}


# =============================================================== MM: pure rules ===========================================================
def is_dummy(entry) -> bool:
    """The (logprob 0.0, token id 0) pair the disaggregated mode returns for the first token's top-k."""
    return entry is not None and len(entry) >= 2 and float(entry[0]) == G.DUMMY[0] and int(entry[1]) == G.DUMMY[1]


def clean_top(pos_entries):
    """(valid entries, number of dummy values dropped) of one position's top-k list."""
    if not pos_entries:
        return [], 0
    ok = [e for e in pos_entries if not is_dummy(e)]
    return ok, len(pos_entries) - len(ok)


def gap_at(rec: dict, pos: int):
    """Logprob of the 1st minus the 2nd candidate at `pos`, dummy values dropped; None when fewer than two valid candidates (or no logprob payload)."""
    top = rec.get("lp_top")
    if not top or pos >= len(top):
        return None
    ok, _ = clean_top(top[pos])
    return (ok[0][0] - ok[1][0]) if len(ok) >= 2 else None


def first_diff(a, b, n: int = G.MM_OUT):
    for i in range(min(n, len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None


def compare_outputs(a: dict, b: dict) -> dict:
    """a, b = {key: request record (out_ids)} of two runs; keys present in both with >= MM_OUT tokens are compared."""
    n, diffs = 0, []
    for k in sorted(set(a) & set(b)):
        ia, ib = a[k].get("out_ids") or [], b[k].get("out_ids") or []
        if len(ia) < G.MM_OUT or len(ib) < G.MM_OUT:
            continue
        n += 1
        p = first_diff(ia, ib)
        if p is not None:
            diffs.append({"key": k, "pos": p, "tok": [ia[p], ib[p]]})
    return {"n": n, "n_diff": len(diffs), "diffs": diffs}


def pair_set(boot_ids: list) -> list:
    return [(x, y) for i, x in enumerate(boot_ids) for y in boot_ids[i + 1:]]


def ratio_diff_ci(d_pairs: list, u_pairs: list, seed: int = 1, B: int = G.N_BOOT) -> dict:
    """pairs = [(n_diff, n)] per boot pair.  Statistic = pooled ratio(D) - pooled ratio(U); the boot PAIRS are resampled within each mode (design sec 3)."""
    def pooled(ps):
        n = sum(p[1] for p in ps)
        return (sum(p[0] for p in ps) / n) if n else None
    pd_, pu = pooled(d_pairs), pooled(u_pairs)
    if pd_ is None or pu is None:
        return {"point": None, "lo": None, "hi": None}
    rng = random.Random(seed)
    s = []
    for _ in range(B):
        a = [rng.choice(d_pairs) for _ in d_pairs]
        c = [rng.choice(u_pairs) for _ in u_pairs]
        pa, pc = pooled(a), pooled(c)
        if pa is not None and pc is not None:
            s.append(pa - pc)
    s.sort()
    return {"point": pd_ - pu, "lo": s[int(G.CI_Q[0] * len(s))], "hi": s[min(len(s) - 1, int(G.CI_Q[1] * len(s)))]}


def gap_distribution(outs_lp: dict) -> list:
    """Sorted (prompt x position >= 1) gaps of one boot's logprob repetition (dummy values dropped)."""
    v = []
    for rec in outs_lp.values():
        for p in range(1, G.MM_OUT):
            g = gap_at(rec, p)
            if g is not None:
                v.append(g)
    return sorted(v)


def pct_rank(sorted_vals: list, x: float) -> float | None:
    return (bisect.bisect_right(sorted_vals, x) / len(sorted_vals)) if sorted_vals else None


def close_call(lp_by_boot: dict, boot_pairs: list) -> dict:
    """One mode.  lp_by_boot = {boot: {key: rec of the logprob repetition}}.  For each boot pair and key whose outputs first differ at position p >= 1: the gap (1st - 2nd
    logprob) at p of both runs; CHOICE-1: the LARGER of the two gaps, and its percentile in each boot's own gap distribution, the LARGER percentile (both choices make a
    'close' verdict harder).  close <= MM_CLOSE_PCT, far > MM_FAR_PCT.  A mismatch without two valid candidates in both runs is unclassifiable: it counts in the denominator of
    the close share (CHOICE-2: so it cannot help a 'close' verdict) and in neither the close nor the far count.  Position 0 is counted separately (its top-2 is a dummy in the
    disaggregated mode)."""
    dist = {b: gap_distribution(o) for b, o in lp_by_boot.items()}
    pos0, n_pos_ge1, close, far, unclass, rows = 0, 0, 0, 0, 0, []
    for (x, y) in boot_pairs:
        cmp_ = compare_outputs(lp_by_boot[x], lp_by_boot[y])
        for d in cmp_["diffs"]:
            if d["pos"] == 0:
                pos0 += 1
                continue
            n_pos_ge1 += 1
            ra, rb = lp_by_boot[x][d["key"]], lp_by_boot[y][d["key"]]
            ga, gb = gap_at(ra, d["pos"]), gap_at(rb, d["pos"])
            if ga is None or gb is None:
                unclass += 1
                rows.append({"pair": [x, y], "key": d["key"], "pos": d["pos"], "class": "unclassifiable"})
                continue
            pa, pb = pct_rank(dist[x], ga), pct_rank(dist[y], gb)
            pct = max(pa, pb)
            cls = "close" if pct <= G.MM_CLOSE_PCT else ("far" if pct > G.MM_FAR_PCT else "middle")
            close += cls == "close"
            far += cls == "far"
            rows.append({"pair": [x, y], "key": d["key"], "pos": d["pos"], "gap": max(ga, gb), "pct": pct, "class": cls})
    share = (close / n_pos_ge1) if n_pos_ge1 else None
    return {"n_mismatch_pos0": pos0, "n_mismatch_pos_ge1": n_pos_ge1, "n_close": close, "n_far": far, "n_unclassifiable": unclass,
            "close_share": share, "close_holds": bool(share is not None and share >= G.MM_CLOSE_SHARE), "rows": rows}


def mm_labels(u: dict, d: dict, ci: dict, cc_u: dict, cc_d: dict, adjudicable: bool, why: str = "", disagg_only_blocked: bool = False) -> dict:
    """The design's table.  u, d = {"n_diff", "n"} pair sums of the unified / disaggregated mode (design: /240 each).  Labels are not exclusive; empty -> 가르지 못함.
    CHOICE-3: the gap between 'disaggregated 12/240 or more' and 'unified 0' (U = 0 and 0 < D < 12/240, or U = D = 0) is 가르지 못함, never a verdict.
    The label list is coherent by construction: 분리 모드에서만 needs a unified count of 0 so it never sits next to 전달 없이도 생김 / 같은 크기; 같은 크기 needs 전달 없이도 생김;
    가르지 못함 stands alone (it is inserted only when no other main label exists); 접전 자리 is a descriptive extra that can follow any of them.  The REPRESENTATIVE label (`primary`)
    is the first element of the list: 전달 없이도 생김 > 분리 모드에서만 > 가르지 못함 (접전 자리 never first unless it is the only element, which cannot happen).
    CHOICE-5: if any input is missing (a boot, a request, a gate failure) nothing is labelled: NOT_ADJUDICATED."""
    if not adjudicable:
        return {"labels": [], "primary": f"NOT_ADJUDICATED_{why}", "detail": {}}
    labels, detail = [], {}
    fu = u["n_diff"] / u["n"]
    fd = d["n_diff"] / d["n"]
    if u["n_diff"] >= 1:
        labels.append(LABEL_NO_TRANSFER_NEEDED)
        contains0 = ci["lo"] is not None and ci["lo"] <= 0 <= ci["hi"]
        small = abs(fd - fu) < MM_SAME_SIZE_MAX_ABS_DIFF
        detail["same_size_inputs"] = {"ci_contains_zero": contains0, "abs_point_diff_below_threshold": small}
        if contains0 and small:
            labels.append(LABEL_SAME_SIZE)
    if u["n_diff"] == 0 and fd >= G.MM_DISAGG_ONLY_MIN_FRAC:
        if disagg_only_blocked:
            detail["disagg_only_blocked"] = "a disaggregated boot came from a not-OK attempt (audit r2 D) and the pairs WITHOUT it do not show the mismatch"
        else:
            labels.append(LABEL_DISAGG_ONLY)
            detail["disagg_only_via"] = "ratio"
    detail["far_from_close_call_by_mode"] = {"unified": cc_u["n_far"], "disaggregated": cc_d["n_far"]}      # descriptive only (audit r1 B2: no label from this path)
    if cc_u["close_holds"] or cc_d["close_holds"]:
        detail["close_call_modes"] = [m for m, c in (("unified", cc_u), ("disaggregated", cc_d)) if c["close_holds"]]
        labels.append(LABEL_CLOSE)
    main = [x for x in labels if x != LABEL_CLOSE]
    if not main:
        labels.insert(0, LABEL_UNRESOLVED)
        detail["no_mismatch_in_either_mode"] = u["n_diff"] == 0 and d["n_diff"] == 0
    return {"labels": labels, "primary": labels[0], "detail": detail}


# =============================================================== GRID: pure rules =========================================================
def window_gaps(rows: list, times: list, t0: float, t1: float, running: int) -> list:
    """Gaps (s) between consecutive decode steps (forward_ct + 1) that both have `running` requests, inside [t0, t1] (wall seconds), cuda graph True on both."""
    i, j = bisect.bisect_left(times, t0), bisect.bisect_right(times, t1)
    out = []
    for p, q in zip(rows[i:j], rows[i + 1:j]):
        if q[1] == p[1] + 1 and p[2] == running and q[2] == running and p[3] and q[3]:
            out.append(q[0] - p[0])
    return out


def window_graph_false(rows, times, t0, t1, running) -> int:
    i, j = bisect.bisect_left(times, t0), bisect.bisect_right(times, t1)
    return sum(1 for r in rows[i:j] if r[2] == running and not r[3])


def event_server_extra(dec: dict, w: dict, b: int, offset: float) -> dict:
    """One long-request event from the decode log.  w = {t_send, t_dec_first, t_dec_end} (client perf seconds); offset = wall - perf of the event's clock pair.
    join step = mean gap of steps with running == b + 1 inside [t_dec_first - pad, t_dec_end + pad]; baseline = linear interpolation (in time) between the mean gap of the
    bg-only steps (running == b) in [t_send - 2.0, t_send - 0.5] and in [t_dec_end + 0.4, t_dec_end + 1.9].  extra = join - baseline.  Missing / thin window -> excluded with a reason."""
    rows, times = dec["rows"], dec["times"]
    if not dec.get("ms_resolution"):
        return {"excluded": "LOG_NOT_MS_RESOLUTION"}
    ts, tf, te = w["t_send"] + offset, w["t_dec_first"] + offset, w["t_dec_end"] + offset
    pre_w = (ts - G.PRE_WIN_S[0], ts - G.PRE_WIN_S[1])
    post_w = (te + G.POST_WIN_S[0], te + G.POST_WIN_S[1])
    join_w = (tf - G.JOIN_LINE_PAD_S, te + G.JOIN_LINE_PAD_S)
    jg = window_gaps(rows, times, *join_w, b + 1)
    pg = window_gaps(rows, times, *pre_w, b)
    qg = window_gaps(rows, times, *post_w, b)
    if len(jg) < G.MIN_JOIN_GAPS:
        return {"excluded": "LOG_WINDOW_THIN_join", "n_join": len(jg)}
    if len(pg) < G.MIN_BASE_GAPS:
        return {"excluded": "LOG_WINDOW_THIN_pre", "n_pre": len(pg)}
    if len(qg) < G.MIN_BASE_GAPS:
        return {"excluded": "LOG_WINDOW_THIN_post", "n_post": len(qg)}
    jm, pm, qm = sum(jg) / len(jg), sum(pg) / len(pg), sum(qg) / len(qg)
    t_mid = (join_w[0] + join_w[1]) / 2
    t_pre, t_post = (pre_w[0] + pre_w[1]) / 2, (post_w[0] + post_w[1]) / 2
    base = pm + (qm - pm) * ((t_mid - t_pre) / (t_post - t_pre))
    return {"extra_ms": (jm - base) * 1e3, "join_ms": jm * 1e3, "base_ms": base * 1e3, "pre_ms": pm * 1e3, "post_ms": qm * 1e3,
            "n_join": len(jg), "n_pre": len(pg), "n_post": len(qg), "graph_false_join": window_graph_false(rows, times, *join_w, b + 1)}


def stall_intervals(curves: list, min_s: float = G.STALL_MIN_S) -> list:
    """Intervals (client perf seconds) in which EVERY background stream received no token for the same stretch longer than `min_s`: the intersection of the streams' gaps
    (consecutive chunk times further apart than min_s) is non-empty and longer than min_s.  curves = [(times, counts)] from xl_analyze.curve."""
    cur = None
    for ts, _ in curves:
        gaps = [(a, b) for a, b in zip(ts, ts[1:]) if b - a > min_s]
        if cur is None:
            cur = gaps
        else:
            nxt, i, j = [], 0, 0
            while i < len(cur) and j < len(gaps):
                lo, hi = max(cur[i][0], gaps[j][0]), min(cur[i][1], gaps[j][1])
                if hi - lo > 0:
                    nxt.append((lo, hi))
                if cur[i][1] < gaps[j][1]:
                    i += 1
                else:
                    j += 1
            cur = nxt
        if not cur:
            return []
    return [(a, b) for a, b in (cur or []) if b - a > min_s]


def overlaps(stalls: list, wins: list) -> bool:
    return any(lo < w1 and hi > w0 for (lo, hi) in stalls for (w0, w1) in wins if w1 > w0)


def mult_by_boot(cells: dict, pred_ms: float) -> dict:
    """cells = {(b, L): [values ms]} of ONE boot -> {b: (mean over 32k - mean over 4k) / pred} for every b; None if a cell has fewer than MIN_EVENTS_CELL values."""
    lo_L, hi_L = min(G.R_LENGTHS), max(G.R_LENGTHS)
    out = {}
    for b in G.B_GRID:
        a, c = cells.get((b, hi_L), []), cells.get((b, lo_L), [])
        ok = len(a) >= G.MIN_EVENTS_CELL and len(c) >= G.MIN_EVENTS_CELL and abs(len(a) - len(c)) <= G.MAX_LEN_COUNT_DIFF      # audit r2 C
        out[b] = ((sum(a) / len(a) - sum(c) / len(c)) / pred_ms) if ok else None
    return out


INC_NAMES = ("8->11", "11->12", "12->15", "15->16", "16->23")
INC_KIND = {"8->11": "within", "11->12": "boundary", "12->15": "within", "15->16": "boundary", "16->23": "within"}


def increments(m: dict) -> dict:
    d = {"8->11": m[11] - m[8], "11->12": m[12] - m[11], "12->15": m[15] - m[12], "15->16": m[16] - m[15], "16->23": m[23] - m[16]}
    d["total"] = m[23] - m[8]
    d["16-8"] = m[16] - m[8]
    d["boundary"] = d["11->12"] + d["15->16"]
    return d


BG_ZONE = (-1.0 / 3.0, 1.0 / 3.0)                      # B1 (audit r1): boundary share s wholly inside [-1/3, 1/3] -> 배경 건수 쪽
GRAPH_ZONE = (G.SHARE_MIN, 2.0 - G.SHARE_MIN)           # ... wholly inside [2/3, 4/3] -> graph 크기 쪽 (s < 0 or s > 4/3 means the boundary change is not part of the total: no label)
TAIL = G.CI_Q[0]                                         # 2.5 % allowed outside on each side


def grid_intervals(cells_by_boot: dict, pred_ms: float, seed: int = 1, B: int = G.N_BOOT) -> dict:
    """cells_by_boot = {boot: {(b, L): [values]}}.  Boots with every b complete (both lengths, >= MIN_EVENTS_CELL) are used; point = mean over boots.  The 95 % intervals come from a
    bootstrap that resamples EVENTS with replacement inside every (boot, b, length) cell (boots are kept fixed: with 2 boots a boot-level resample is impossible), recomputes the
    boot means of the multiples, the increments, the total T and the boundary share s = B / T (B = [m12 - m11] + [m16 - m15]) from the SAME resample, and takes the 2.5-97.5 %
    percentiles.  s is taken over draws with T > 0 only (the label already requires T's interval to exclude 0).  Per-boot values (incl. each boot's s) are returned next to it."""
    mb = {bid: mult_by_boot(c, pred_ms) for bid, c in cells_by_boot.items()}
    ok = sorted(bid for bid, m in mb.items() if all(v is not None for v in m.values()))
    if not ok:
        return {"n_boots": 0, "boots": [], "incomplete_boots": sorted(mb)}
    per_boot = {bid: increments(mb[bid]) for bid in ok}
    keys = list(INC_NAMES) + ["total", "16-8", "boundary"]
    point = {k: sum(per_boot[bid][k] for bid in ok) / len(ok) for k in keys}
    rng = random.Random(seed)
    draws = {k: [] for k in keys}
    s_draws = []
    n_bad = 0
    lo_L, hi_L = min(G.R_LENGTHS), max(G.R_LENGTHS)
    for _ in range(B):
        ms = []
        for bid in ok:
            m = {}
            for b in G.B_GRID:
                a = cells_by_boot[bid][(b, hi_L)]
                c = cells_by_boot[bid][(b, lo_L)]
                ra = sum(rng.choice(a) for _ in a) / len(a)
                rc = sum(rng.choice(c) for _ in c) / len(c)
                m[b] = (ra - rc) / pred_ms
            ms.append(increments(m))
        avg = {k: sum(x[k] for x in ms) / len(ms) for k in keys}
        for k in keys:
            draws[k].append(avg[k])
        if avg["total"] > 0:
            s_draws.append(avg["boundary"] / avg["total"])
        else:
            n_bad += 1                                       # audit r1 m1: a resample with T <= 0 fails BOTH labels (counted outside every zone)
    inc = {}
    for k in keys:
        d = sorted(draws[k])
        inc[k] = {"point": point[k], "lo": d[int(G.CI_Q[0] * B)], "hi": d[min(B - 1, int(G.CI_Q[1] * B))], "by_boot": [per_boot[bid][k] for bid in ok]}
    sd = sorted(s_draws)
    s_by_boot = [(per_boot[bid]["boundary"] / per_boot[bid]["total"]) if per_boot[bid]["total"] > 0 else None for bid in ok]
    share = {"point": (point["boundary"] / point["total"]) if point["total"] > 0 else None, "by_boot": s_by_boot,
             "lo": sd[int(G.CI_Q[0] * len(sd))] if len(sd) >= 20 else None, "hi": sd[min(len(sd) - 1, int(G.CI_Q[1] * len(sd)))] if len(sd) >= 20 else None, "n_draws": len(sd),
             "n_bad": n_bad, "n_total": B, "draws": [round(x, 5) for x in sd]}
    return {"n_boots": len(ok), "boots": ok, "incomplete_boots": sorted(set(mb) - set(ok)), "mult_by_boot": {bid: mb[bid] for bid in sorted(mb)}, "inc": inc, "share": share,
            "mult_point": {b: sum(mb[bid][b] for bid in ok) / len(ok) for b in G.B_GRID}}


def _contains0(x: dict) -> bool:
    return x["lo"] <= 0 <= x["hi"]


def position_balance(pos_rows: list) -> dict:
    """pos_rows = [(b, L, epoch_pos)] of the VALID events of ONE boot.  Mean epoch position (0 / 1) of each length at each b; `range` = max over lengths of (max - min over b).  Missing events can
    unbalance a b (the runner's plan is exactly 5 : 5), and a length-dependent position pattern would then enter m(b) as a b-dependent bias."""
    acc = {}
    for b, L_, p in pos_rows:
        acc.setdefault((L_, b), []).append(p)
    out, rng = {}, 0.0
    for L_ in sorted({k[0] for k in acc}):
        means = {b: sum(v) / len(v) for (l2, b), v in acc.items() if l2 == L_}
        out[L_] = means
        if means:
            rng = max(rng, max(means.values()) - min(means.values()))
    return {"mean_pos": out, "range": rng}


def share_in_zone(sh: dict, zone: tuple) -> bool:
    """The 95 % bootstrap interval of s lies wholly inside `zone`: at most 2.5 % of ALL resamples (T <= 0 ones included, they count as outside on both sides) fall below the zone and
    at most 2.5 % above it."""
    d, n_bad, n = sh["draws"], sh["n_bad"], sh["n_total"]
    below = n_bad + bisect.bisect_left(d, zone[0])
    above = n_bad + (len(d) - bisect.bisect_right(d, zone[1]))
    return below <= TAIL * n and above <= TAIL * n


def grid_label(gi: dict) -> dict:
    """rev0.1 rule + audit r1 repairs.  T = m(23) - m(8); B = [m(12)-m(11)] + [m(16)-m(15)]; s = B / T.
    Order: (1) fewer than two complete boots -> 가르지 못함; (2) the b=8 vs b=16 interval contains 0 -> 재현 안 됨; (3) CHOICE-6: T > 0 and T's interval excludes 0, else 가르지 못함;
    (4) 배경 건수 쪽 needs the whole interval of s inside BG_ZONE = [-1/3, 1/3] AND (CHOICE-11, M3) the point value s of EVERY complete boot inside the same zone; graph 크기 쪽 the same with
    GRAPH_ZONE = [2/3, 4/3]; a boot with T <= 0 is in no zone; resamples with T <= 0 count as outside both zones (m1); else 가르지 못함 (CHOICE-12 = this order).  Linear in b gives s = 2/15,
    steps only at the boundaries give s = 1; s < 0 or s > 4/3 (boundary change falls / outweighs the total) gets no label.  The interval resamples events inside boots: it carries no
    boot-to-boot variation, which is why every boot must sit in the zone."""
    if gi.get("n_boots", 0) < 2:
        return {"label": LABEL_UNRESOLVED, "reason": "fewer than 2 boots complete in every (b, length) cell"}
    inc, sh = gi["inc"], gi["share"]
    if _contains0(inc["16-8"]):
        return {"label": LABEL_NOT_REPRODUCED, "reason": "b=8 vs b=16 multiple difference interval contains 0"}
    tot = inc["total"]
    if TOTAL_MUST_RESOLVE and (tot["point"] <= 0 or _contains0(tot)):
        return {"label": LABEL_UNRESOLVED, "reason": "total change (b=8 -> b=23) not resolved above 0"}
    if gi.get("position_range") is not None and gi["position_range"] > G.POS_RANGE_MAX:
        return {"label": LABEL_UNRESOLVED, "reason": f"mean epoch position of a length differs by {gi['position_range']:.2f} > {G.POS_RANGE_MAX} between b values (events were lost unevenly)"}
    if sh["point"] is None or not sh.get("draws"):
        return {"label": LABEL_UNRESOLVED, "reason": "boundary share not defined (total change not positive in enough draws)"}
    info = {"share": sh["point"], "share_lo": sh["lo"], "share_hi": sh["hi"], "share_by_boot": sh["by_boot"], "share_resamples_with_T_le_0": sh["n_bad"]}

    def boots_in(zone):
        return all(x is not None and zone[0] <= x <= zone[1] for x in sh["by_boot"])
    for zone, lab, name in ((GRAPH_ZONE, LABEL_GRAPH, "[2/3, 4/3]"), (BG_ZONE, LABEL_BG, "[-1/3, 1/3]")):
        if share_in_zone(sh, zone):
            if CONFLICT_BLOCKS and not boots_in(zone):
                return {"label": LABEL_UNRESOLVED, "reason": f"the interval is inside {name} but a boot's own s is not", **info}
            return {"label": lab, "reason": f"whole boundary-share interval (and every boot's s) inside {name}", **info}
    return {"label": LABEL_UNRESOLVED, "reason": "boundary-share interval is not wholly inside [-1/3, 1/3] or [2/3, 4/3]", **info}


# =============================================================== raw loading =============================================================
def mm_requests(events: list) -> dict:
    """{(rep, bundle, i): request record} of one boot attempt."""
    out = {}
    for e in events:
        if e.get("kind") == "MM_BURST":
            for r in e["requests"]:
                out[(e["rep"], e["bundle"], r["i"])] = r
    return out


def rep_outputs(reqs: dict, rep) -> dict:
    return {(b, i): r for (rp, b, i), r in reqs.items() if rp == rep and not r.get("error")}


def mm_boot_complete(reqs: dict) -> bool:
    need = len(G.mm_keys())
    return all(len(rep_outputs(reqs, rp)) == need for rp in (1, 2, 3, "serial"))


def batch_membership(reqs: dict, boot_dir: Path, mode: str) -> dict:
    """{(rep, bundle, i): (prefill batch members as (bundle, i) tuples)} from the server log: disaggregated = prefill.log lines by bootstrap_room, unified = unified.log by rid."""
    if mode == "unified":
        txt = (boot_dir / "unified.log").read_text(errors="replace") if (boot_dir / "unified.log").exists() else ""
        stats = parse_unified_stats(txt)
        key_of = {k: r.get("rid") for k, r in reqs.items()}
    else:
        txt = (boot_dir / "prefill.log").read_text(errors="replace") if (boot_dir / "prefill.log").exists() else ""
        stats = XA.parse_req_time_stats(txt)
        key_of = {k: r.get("room") for k, r in reqs.items()}
    out = {}
    for rp in (1, 2, 3, "serial"):
        ent = {(k[1], k[2]): stats[key_of[k]]["forward_entry_s"] for k in reqs if k[0] == rp and key_of.get(k) in stats}
        grp = group_batches(ent)
        for kk, members in grp.items():
            out[(rp,) + kk] = members
    return out


def batch_size_hist(bm: dict, rep) -> dict:
    """{batch size: number of requests of repetition `rep` that ran in a prefill batch of that size} from batch_membership."""
    h = {}
    for k, v in bm.items():
        if k[0] == rep:
            h[str(len(v))] = h.get(str(len(v)), 0) + 1
    return dict(sorted(h.items()))


def load_attempt(raw: Path, meta: dict):
    p = XA.last_ok_attempt(raw / "boots", meta["boot_id"])
    if p is None:
        return None
    return {"meta": meta, "dir": p, "events": XA.read_events(p)}


def load_mm_fallback(raw: Path, meta: dict):
    """Audit r1 m10 (registered rule): a D boot whose attempts all ended not-OK (e.g. the session died inside the grid section and the reboot cap was reached) still gives its
    mismatch data when the attempt passed the health check at the end of the serial section (`MM_serial_end`: no session-death pattern, prefill HTTP alive) and every MM request is
    present.  The latest such attempt is used for the mismatch section ONLY (never for the grid)."""
    if meta["kind"] != "D":
        return None
    for p in sorted(Path(raw / "boots").glob(f"{meta['boot_id']}.attempt*"), reverse=True):
        r = p / "result.json"
        if not r.exists():
            continue
        res = json.loads(r.read_text())
        ok = [h for h in res.get("health_log", []) if h.get("where") == "MM_serial_end"]
        if ok and not ok[-1].get("n_session_hits") and ok[-1].get("prefill_http_ok"):
            ev = XA.read_events(p)
            if mm_boot_complete(mm_requests(ev)):
                return {"meta": meta, "dir": p, "events": ev, "mm_only_from_not_ok_attempt": res.get("status")}
    return None


# =============================================================== substrate (GPU clocks) ===================================================
def parse_smi_rows(rows: list) -> list:
    """nvidia-smi csv rows 'index, clocks.sm [MHz], clocks.mem [MHz], power.draw [W], temperature.gpu, throttle bitmask'."""
    out = []
    for r in rows:
        f = [x.strip() for x in r.split(",")]
        if len(f) < 6:
            continue
        num = lambda s: float(re.sub(r"[^0-9.]", "", s) or "nan")  # noqa: E731
        try:
            mask = int(f[5], 16) if f[5].lower().startswith("0x") else int(f[5])
        except ValueError:
            mask = None
        out.append({"gpu": int(f[0]), "sm_mhz": num(f[1]), "mem_mhz": num(f[2]), "power_w": num(f[3]), "temp_c": num(f[4]), "throttle_mask": mask})
    return out


IDLE_BIT = 0x1                                           # clocks_throttle_reasons: GpuIdle is not a limit


def substrate_summary(boot_events: list) -> dict:
    """Per R phase (b): the smi snapshots at the phase start and end (GPU clocks, power, throttle reasons).  `limited` = any snapshot with a non-idle throttle bit."""
    out = {}
    for e in boot_events:
        if e.get("kind") == "MARK" and e.get("name") in ("R_phase_start", "R_phase_end") and e.get("smi"):
            rows = parse_smi_rows(e["smi"].get("rows", []))
            d = out.setdefault(e["b"], {"snapshots": []})
            d["snapshots"].append({"at": e["name"], "rows": rows})
    for b, d in out.items():
        sm = [r["sm_mhz"] for s in d["snapshots"] for r in s["rows"] if r["gpu"] == 1 and r["sm_mhz"] == r["sm_mhz"]]
        d["gpu1_sm_mhz_mean"] = (sum(sm) / len(sm)) if sm else None
        d["limited"] = any((r["throttle_mask"] or 0) & ~IDLE_BIT for s in d["snapshots"] for r in s["rows"])
    return out


# =============================================================== analysis driver =========================================================
def analyze_mm(boots: dict, gate_ok: bool) -> dict:
    """boots = {boot_id: loaded attempt} of the U / D boots.  CHOICE-8: the registered boot-pair counts (and the concurrent-vs-serial counts) use repetition 1 only; repetition 2 is
    descriptive (the design says 'boot pairs 3 x 80' without naming the repetition; repetition 1 is the one that matches the earlier Job's single pass)."""
    res = {"modes": {}}
    reqs = {bid: mm_requests(b["events"]) for bid, b in boots.items()}
    by_mode = {"U": sorted(bid for bid, b in boots.items() if b["meta"]["kind"] == "U"), "D": sorted(bid for bid, b in boots.items() if b["meta"]["kind"] == "D")}
    complete = {bid: mm_boot_complete(reqs[bid]) for bid in boots}
    for mode, ids in by_mode.items():
        out = {"boots": ids, "complete": {i: complete[i] for i in ids}}
        pairs = pair_set(ids)
        out["boot_pairs_rep1"] = [dict(pair=list(p), **{k: v for k, v in compare_outputs(rep_outputs(reqs[p[0]], 1), rep_outputs(reqs[p[1]], 1)).items()}) for p in pairs]
        out["boot_pairs_rep2_descriptive"] = [dict(pair=list(p), **{k: v for k, v in compare_outputs(rep_outputs(reqs[p[0]], 2), rep_outputs(reqs[p[1]], 2)).items() if k != "diffs"}) for p in pairs]
        out["within_boot_rep1_vs_rep2"] = {i: {k: v for k, v in compare_outputs(rep_outputs(reqs[i], 1), rep_outputs(reqs[i], 2)).items()} for i in ids}
        out["concurrent_vs_serial"] = {i: {k: v for k, v in compare_outputs(rep_outputs(reqs[i], 1), rep_outputs(reqs[i], "serial")).items()} for i in ids}
        out["logprob_rep3_vs_rep1_same_boot_descriptive"] = {i: {k: v for k, v in compare_outputs(rep_outputs(reqs[i], 1), rep_outputs(reqs[i], 3)).items() if k != "diffs"} for i in ids}
        lp = {i: rep_outputs(reqs[i], 3) for i in ids}
        out["close_call"] = close_call(lp, pairs)
        out["dummy_values_dropped_rep3"] = sum(clean_top(pos)[1] for i in ids for r in lp[i].values() for pos in (r.get("lp_top") or []))
        out["first_diff_positions_rep1"] = sorted(d["pos"] for p in out["boot_pairs_rep1"] for d in p["diffs"])
        cnt = {}
        for p in out["boot_pairs_rep1"]:
            for d in p["diffs"]:
                kk = f"{d['tok'][0]}|{d['tok'][1]}"
                cnt[kk] = cnt.get(kk, 0) + 1
        out["first_diff_token_pairs_rep1"] = dict(sorted(cnt.items(), key=lambda kv: -kv[1]))
        out["position0_mismatches_rep1"] = sum(1 for p in out["boot_pairs_rep1"] for d in p["diffs"] if d["pos"] == 0)
        bm = {i: batch_membership(reqs[i], boots[i]["dir"], boots[i]["meta"]["mode"]) for i in ids}
        out["prefill_batch_sizes_rep1"] = {i: batch_size_hist(bm[i], 1) for i in ids}
        out["prefill_batch_log_lines_descriptive"] = {i: prefill_batch_hist((boots[i]["dir"] / ("unified.log" if boots[i]["meta"]["mode"] == "unified" else "prefill.log")).read_text(errors="replace")
                                                                           if (boots[i]["dir"] / ("unified.log" if boots[i]["meta"]["mode"] == "unified" else "prefill.log")).exists() else "") for i in ids}   # '#new-seq' of the log, all requests incl. warm-up: a cross-check of the grouping, not a label input
        for p in out["boot_pairs_rep1"]:                                      # batch composition around every mismatch (descriptive)
            for d in p["diffs"]:
                b_, i_ = d["key"]
                a, c = (bm[p["pair"][0]].get((1, b_, i_)), bm[p["pair"][1]].get((1, b_, i_)))
                d["batch_peers"] = [list(a or ()), list(c or ())]
                d["same_batch_composition"] = (a == c) if (a is not None and c is not None) else None
        out["n_pairs_same_batch_composition_when_mismatch"] = sum(1 for p in out["boot_pairs_rep1"] for d in p["diffs"] if d.get("same_batch_composition"))
        res["modes"][mode] = out
    mu, md = res["modes"]["U"], res["modes"]["D"]
    sums = lambda m: {"n_diff": sum(p["n_diff"] for p in m["boot_pairs_rep1"]), "n": sum(p["n"] for p in m["boot_pairs_rep1"]), "n_pairs": len(m["boot_pairs_rep1"])}  # noqa: E731
    u, d = sums(mu), sums(md)
    res["pair_sums"] = {"U": u, "D": d}
    full = G.MM_N * G.MM_BUNDLES
    have_all = (len(mu["boots"]) == G.N_BOOTS["U"] and len(md["boots"]) == G.N_BOOTS["D"] and all(complete.values())
                and u["n"] == full * G.N_BOOTS["U"] * (G.N_BOOTS["U"] - 1) // 2 and d["n"] == full * G.N_BOOTS["D"] * (G.N_BOOTS["D"] - 1) // 2)
    why = "" if (have_all and gate_ok) else ("gate" if not gate_ok else "missing_boots_or_requests")
    ci = ratio_diff_ci([(p["n_diff"], p["n"]) for p in md["boot_pairs_rep1"]], [(p["n_diff"], p["n"]) for p in mu["boot_pairs_rep1"]]) if have_all else {"point": None, "lo": None, "hi": None}
    res["ratio_diff_ci"] = ci
    reused = [i for i in md["boots"] if boots[i].get("mm_only_from_not_ok_attempt")]
    excl = [p_ for p_ in md["boot_pairs_rep1"] if not any(i in p_["pair"] for i in reused)] if reused else md["boot_pairs_rep1"]
    n_ex, d_ex = sum(p_["n"] for p_ in excl), sum(p_["n_diff"] for p_ in excl)
    blocked = bool(reused) and (n_ex == 0 or d_ex < G.MM_REUSE_MIN_DIFF_PER_80 * n_ex / 80.0)
    res["reused_boot_check"] = {"reused": reused, "pairs_without_reused": [p_["pair"] for p_ in excl], "n_diff": d_ex, "n": n_ex, "blocked": blocked}
    res["labels"] = mm_labels(u, d, ci, mu["close_call"], md["close_call"], have_all and gate_ok, why, blocked) if (u["n"] and d["n"]) else \
        {"labels": [], "primary": "NOT_ADJUDICATED_no_pairs", "detail": {}}
    return res


def analyze_grid(boots: dict, gate_ok: bool) -> dict:
    """boots = {boot_id: loaded attempt} of the boots with a grid section (D with block, G).  CHOICE-9 (all-stream stall filter): a stall (stall_intervals) that overlaps an event's own
    windows (baseline before, delivery, transfer, join, baseline after) excludes that event from BOTH values; a stall that lies in no event's own windows (quiet interval / ramp tail)
    leaves the server-log values alone (each event has its own baselines) but excludes the whole epoch from the client-chunk values (their drift fit pools the epoch's quiet intervals).
    The excluded events are counted and reported.  CHOICE-10: a (boot, b, length) cell needs >= MIN_EVENTS_CELL valid events and a boot needs every cell, else the boot is not used for
    the intervals (fewer than two complete boots -> 가르지 못함)."""
    res = {"models": {}, "stalls": [], "events": {}, "substrate": {}}
    cells = {"server": {}, "client": {}}
    positions = {"server": {}, "client": {}}
    n_excl = {}
    for bid, bt in sorted(boots.items()):
        meta, ev, d = bt["meta"], bt["events"], bt["dir"]
        model = meta["model"]
        dtxt = (d / "decode.log").read_text(errors="replace") if (d / "decode.log").exists() else ""
        dec = parse_decode_steps(dtxt)
        ptxt = (d / "prefill.log").read_text(errors="replace") if (d / "prefill.log").exists() else ""
        rts = XA.parse_req_time_stats(ptxt)
        bg = XA.read_bg(d)
        starts = {(e["b"], e["epoch"]): e for e in ev if e.get("kind") == "BG_EPOCH_START"}
        events = [e for e in ev if e.get("kind") == "R_event"]
        # stalls per epoch
        stall_rooms, epoch_contaminated, stall_rows = set(), set(), []
        wins_of = {}
        for e in events:
            w = XA.r_event_windows(e, rts.get(e["room"]))
            ts = w["t_send"]
            wl = {"pre": (ts - G.PRE_WIN_S[0], ts - G.PRE_WIN_S[1]), "arrival": (ts - L.ARRIVAL_WIN_S[0], ts + L.ARRIVAL_WIN_S[1])}
            if w["t_q"] is not None and w["t_c"] is not None:
                wl["transfer"] = (w["t_q"], w["t_c"])
            if w["t_dec_first"] and w["t_dec_end"]:
                wl["join"] = (w["t_dec_first"], w["t_dec_end"])
                wl["post"] = (w["t_dec_end"] + G.POST_WIN_S[0], w["t_dec_end"] + G.POST_WIN_S[1])
            wins_of[id(e)] = (w, wl)
        for (b, ep), recs in sorted(bg.items()):
            curves = [c for c in (XA.curve(r["chunks"]) for r in recs) if c[0]]
            stalls = stall_intervals(curves) if curves else []
            evs = [e for e in events if e["b"] == b and e.get("epoch", 0) == ep]
            span_lo = (starts[(b, ep)]["t_ns"] / 1e9) if (b, ep) in starts else min([wins_of[id(e)][0]["t_send"] for e in evs] or [0.0])
            span_hi = max([(wins_of[id(e)][0]["t_dec_end"] or wins_of[id(e)][0]["t_send"]) for e in evs] or [span_lo]) + G.POST_WIN_S[1]
            in_span = [s for s in stalls if s[1] > span_lo and s[0] < span_hi]
            ev_windows = [wins_of[id(e)][1][n] for e in evs for n in ("arrival", "transfer", "join") if n in wins_of[id(e)][1]]   # the events' own delivery / transfer / join windows
            for s in in_span:
                hit = [e for e in evs if overlaps([s], list(wins_of[id(e)][1].values()))]
                for e in hit:
                    stall_rooms.add(e["room"])
                if not overlaps([s], ev_windows):
                    epoch_contaminated.add((b, ep))                                    # outside every event's own windows: it lies in a quiet interval / ramp tail
                stall_rows.append({"boot": bid, "b": b, "epoch": ep, "t0": s[0], "t1": s[1], "dur_s": s[1] - s[0], "events_hit": [e["k"] for e in hit]})
        res["stalls"] += stall_rows
        ref_excl = {(bid, e["room"]) for e in events if e["room"] in stall_rooms or (e["b"], e.get("epoch", 0)) in epoch_contaminated}
        # client-based
        cl = XA.r_boot(ev, bg, rts, frozenset(ref_excl), bid)
        client_vals = {}
        for r in cl:
            if r.get("join_extra_ms") is not None and r["b"] > 0:
                client_vals.setdefault((r["b"], r["L"]), []).append(r["join_extra_ms"])
        # server-based
        srv_vals, rows_out = {}, []
        for e in events:
            w, _ = wins_of[id(e)]
            row = {"b": e["b"], "L": e["L"], "k": e["k"], "epoch": e.get("epoch", 0), "epoch_pos": e.get("epoch_pos"), "reason": None}
            if e.get("error") or not (e.get("bg_alive_before") and e.get("bg_alive_after")):
                row["reason"] = "EVENT_ERROR_OR_BG_DEAD"
            elif e["room"] in stall_rooms:
                row["reason"] = "BG_ALL_STALL_IN_WINDOW"
            elif not (w["t_dec_first"] and w["t_dec_end"]) or not e.get("wall_ref"):
                row["reason"] = "NO_STAMPS"
            else:
                off = e["wall_ref"]["wall_s"] - e["wall_ref"]["perf_ns"] / 1e9
                x = event_server_extra(dec, w, e["b"], off)
                row.update(x)
                if "excluded" in x:
                    row["reason"] = x["excluded"]
                else:
                    srv_vals.setdefault((e["b"], e["L"]), []).append(x["extra_ms"])
            rows_out.append(row)
        res["events"][bid] = rows_out
        n_excl[bid] = {"events": len(events), "server_valid": sum(len(v) for v in srv_vals.values()), "client_valid": sum(len(v) for v in client_vals.values()),
                       "stall_excluded": sum(1 for r in rows_out if r["reason"] == "BG_ALL_STALL_IN_WINDOW"),
                       "client_epoch_contaminated_events": sum(1 for e in events if (e["b"], e.get("epoch", 0)) in epoch_contaminated),
                       "other_excluded": sum(1 for r in rows_out if r["reason"] and r["reason"] != "BG_ALL_STALL_IN_WINDOW"),
                       "graph_false_join_lines": sum(r.get("graph_false_join", 0) for r in rows_out)}
        cells["server"][bid], cells["client"][bid] = srv_vals, client_vals
        pos_of = {(e["b"], e["k"]): e.get("epoch_pos") for e in events}
        positions["server"][bid] = [(r["b"], r["L"], r["epoch_pos"]) for r in rows_out if r["reason"] is None and r["epoch_pos"] is not None]
        positions["client"][bid] = [(r["b"], r["L"], pos_of.get((r["b"], r["k"]))) for r in cl if r.get("join_extra_ms") is not None and r["b"] > 0 and pos_of.get((r["b"], r["k"])) is not None]
        res["substrate"][bid] = substrate_summary(ev)
    res["exclusion_counts"] = n_excl
    by_cell = {}
    for bid, rows in res["events"].items():
        for r in rows:
            c = by_cell.setdefault(bid, {}).setdefault(f"b{r['b']}|L{r['L']}", {"events": 0, "server_valid": 0, "excluded_stall": 0, "excluded_other": 0})
            c["events"] += 1
            c["server_valid"] += 1 if r["reason"] is None else 0
            c["excluded_stall"] += 1 if r["reason"] == "BG_ALL_STALL_IN_WINDOW" else 0
            c["excluded_other"] += 1 if (r["reason"] and r["reason"] != "BG_ALL_STALL_IN_WINDOW") else 0
    res["exclusion_by_cell"] = by_cell                        # audit r1 m5: the stall filter also drops events of the server-log value; reported per (boot, b, length)
    for model in G.GRID_MODELS:
        ids = sorted(b for b, bt in boots.items() if bt["meta"]["model"] == model)
        if not ids:
            continue
        pred = G.pred_diff_ms(model)
        out = {"pred_diff_ms": pred, "boots": ids, "judging": model == G.JUDGE_MODEL}
        for src in ("server", "client"):
            gi = grid_intervals({i: cells[src][i] for i in ids}, pred)
            pb = {i: position_balance(positions[src][i]) for i in ids}
            gi["position_by_boot"] = pb
            gi["position_range"] = max([v["range"] for v in pb.values()] or [0.0]) if all(positions[src].get(i) for i in ids) else float("inf")
            lab = grid_label(gi)
            if model != G.JUDGE_MODEL:
                lab = dict(lab, descriptive_only=True)          # Nano is descriptive; a31 judges
            if not gate_ok:
                lab = dict(lab, gate_failed=True)               # audit r1 m7: a failed (or missing) gate is stated next to every grid label
            out[src] = {"intervals": gi, "label": lab}
        out["primary_label"] = out["server"]["label"]["label"] + ("" if model == G.JUDGE_MODEL else " (기술값)") + ("" if gate_ok else " [gate 실패]")
        res["models"][model] = out
    return res


def analyze(raw: Path) -> dict:
    raw = Path(raw)
    plan = json.loads((raw / "plan.json").read_text())["plan"]
    gate = json.loads((raw / "gate.json").read_text()) if (raw / "gate.json").exists() else {}
    gate_ok = not (gate.get("invalid_paths") or []) and bool(gate) and not gate.get("skipped")
    loaded, skipped = {}, []
    for b in plan["boots"]:
        lb = load_attempt(raw, b)
        if lb is None:
            skipped.append({"boot_id": b["boot_id"], "reason": "no OK attempt"})
        else:
            loaded[b["boot_id"]] = lb
    mm_boots = {k: v for k, v in loaded.items() if v["meta"]["kind"] in ("U", "D")}
    for b in plan["boots"]:
        if b["kind"] == "D" and b["boot_id"] not in loaded:
            fb = load_mm_fallback(raw, b)
            if fb is not None:
                mm_boots[b["boot_id"]] = fb
    grid_boots = {k: v for k, v in loaded.items() if v["meta"].get("block") is not None}
    res = {"plan_sha": G.sha(plan), "skipped_boots": skipped, "gate": gate.get("paths"), "gate_ok": gate_ok,
           "boot_attempts": None}
    if (raw / "RUN_DONE.json").exists():
        rd = json.loads((raw / "RUN_DONE.json").read_text())
        res["boot_attempts"] = {b["boot_id"]: b["attempts"] for b in rd["boots"]}
        res["reboots_used"] = rd.get("reboots_used")
    res["MM"] = analyze_mm(mm_boots, gate_ok) if mm_boots else {"labels": {"primary": "NOT_ADJUDICATED_no_boots"}}
    res["GRID"] = analyze_grid(grid_boots, gate_ok) if grid_boots else {"models": {}}
    res["mm_from_not_ok_attempt"] = sorted(k for k, v in mm_boots.items() if v.get("mm_only_from_not_ok_attempt"))
    res["labels"] = {"MM": res["MM"]["labels"]["primary"], "MM_all": res["MM"]["labels"].get("labels"),
                     **{f"GRID|{m}": v["primary_label"] for m, v in res["GRID"]["models"].items()}}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = analyze(Path(a.raw))
    txt = json.dumps(r, indent=1, sort_keys=True, default=str)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt if not a.out else json.dumps({"labels": r["labels"], "skipped": r["skipped_boots"]}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
