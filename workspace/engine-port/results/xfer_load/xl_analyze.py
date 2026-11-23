#!/usr/bin/env python3
"""Registered analysis of the KV 전달 시간 (부하) Job (PREREG_XFER_LOAD rev0, NOT SEALED).  `xl_analyze.py RAW_DIR [--out JSON]`.

Descriptive + the registered labels only (no new rules after the data).  Pure functions are unit-tested on synthetic input.
Sections
  S  per (model, path, L, n): sending-side ratio X / P1 (rev1 draft v3, see s_cell_summary): X_i = (decode saw Success) - (prefill transfer-queue entry), joined per
     bootstrap_room from the prefill AND decode request-time-stats lines; P1 = the same boot's n=1 prefill median; label at (L=4096, n=16).  The engine metric as it is
     (sglang:kv_transfer_latency_ms = prefill-side poll completion - queue entry) is kept next to it as `engine_metric_as_is` (not a label input), plus the
     confirmation delay P_i = poll completion - decode-seen (descriptive).
  R  per (model, path, b, L): (i) transfer time vs the same boot's b=0, (ii) background token spacing in the transfer window vs quiet-interval windows,
     (iii) spacing after the long request joined the decode batch; sham (placebo) spread -> minimum detectable increase; label at (L=32768, b=16).
Window / token-curve rules: see PREREG sec 7.  Background token curve = piecewise-linear interpolation of (chunk time, cumulative tokens).
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import itertools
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
import xl_spec as L  # noqa: E402

T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812, 12: 1.782, 15: 1.753, 20: 1.725,
       30: 1.697, 60: 1.671}          # one-sided 95% t quantiles (table, df -> value; nearest lower key)


def t95(df: int) -> float:
    ks = sorted(T95)
    k = max([x for x in ks if x <= max(1, df)] or [ks[0]])
    return T95[k]


# ------------------------------------------------------------------ prefill log ----------------------------------------------------------
_RTS = re.compile(
    r"Req Time Stats\(rid=(?P<rid>[^,]+), bootstrap_room=(?P<room>\d+), input len=(?P<inp>\d+), output len=(?P<out>\d+), type=prefill\): "
    r"bootstrap_queue_duration\((?P<bq>[\d.]+)ms\) (?:= bootstrap\((?P<bs>[\d.]+)ms\) \+ alloc_wait\((?P<aw>[\d.]+)ms\); )?"
    r"queue_duration=(?P<q>[\d.]+)ms, forward_duration=(?P<f>[\d.]+)ms, start=(?P<start>[\d.]+), "
    r"transfer_speed=(?P<sp>[\d.]+)GB/s, transfer_total=(?P<mb>[\d.]+)MB, #retries=(?P<r>\d+)")


SPEED_HALF_ULP = 0.005          # GB/s: half of the last printed decimal of transfer_speed

_RTS_DEC = re.compile(
    r"Req Time Stats\(rid=(?P<rid>[^,]+), bootstrap_room=(?P<room>\d+), input len=(?P<inp>\d+), output len=(?P<out>\d+), type=decode\): "
    r"prealloc_queue_duration\((?P<pq>[\d.]+)ms\) (?:= bootstrap\((?P<bs>[\d.]+)ms\) \+ alloc_wait\((?P<aw>[\d.]+)ms\); )?"
    r"transfer_duration=(?P<td>-?[\d.]+)ms; queue_duration=(?P<q>[\d.]+)ms, forward_duration=(?P<f>[\d.]+)ms, start=(?P<start>[\d.]+)")
_MAXPF = re.compile(r"max_prefill_tokens=(\d+)")
_PBATCH = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+)")


def parse_req_time_stats(text: str) -> dict:
    """{bootstrap_room: dict} from the prefill server's per-request lines.  latency_s = transfer_total / 1024 / speed (queue entry -> completion);
    completion_s = start + bootstrap_queue + queue + forward (server perf_counter = CLOCK_MONOTONIC)."""
    out = {}
    for m in _RTS.finditer(text):
        g = m.groupdict()
        sp, mb = float(g["sp"]), float(g["mb"])
        bq, q, f = float(g["bq"]) / 1e3, float(g["q"]) / 1e3, float(g["f"]) / 1e3
        lat = (mb / 1024.0) / sp if sp > 0 else None
        comp = float(g["start"]) + bq + q + f
        # speed is printed with 2 decimals (req_time_stats.py:970-975): the restored latency lies in [total/(speed+0.005), total/(speed-0.005)]
        lat_lo = (mb / 1024.0) / (sp + SPEED_HALF_ULP) if sp > 0 else None
        lat_hi = (mb / 1024.0) / (sp - SPEED_HALF_ULP) if sp > SPEED_HALF_ULP else None
        out[int(g["room"])] = {"bootstrap_entry_s": float(g["start"]), "wait_entry_s": float(g["start"]) + bq, "forward_entry_s": float(g["start"]) + bq + q,
                               "poll_s": comp, "lat_lo_s": lat_lo, "lat_hi_s": lat_hi,
                               "input_len": int(g["inp"]), "bootstrap_queue_s": bq, "queue_s": q, "forward_s": f, "start_s": float(g["start"]),
                               "speed_gb_s": sp, "total_mb": mb, "retries": int(g["r"]), "latency_s": lat, "completion_s": comp,
                               "prefill_s": (f - lat) if lat is not None else None,
                               "queue_entry_s": (comp - lat) if lat is not None else None}
    return out


def parse_decode_stats(text: str) -> dict:
    """{bootstrap_room: dict} from the decode server's per-request lines (disaggregation/decode.py:1030 sets wait_queue_entry_time when the receiver polls Success).
    seen_s = start + prealloc_queue_duration + transfer_duration = the instant the decode scheduler saw Success (req_time_stats.py:975-1013; same node, same
    CLOCK_MONOTONIC as the prefill server's `start`).  `start=` is printed with 1 ms resolution (audit m1): seen_s and every time built from it is good to about +-1 ms per request."""
    out = {}
    for m in _RTS_DEC.finditer(text):
        g = m.groupdict()
        pq, td = float(g["pq"]) / 1e3, float(g["td"]) / 1e3
        out[int(g["room"])] = {"input_len": int(g["inp"]), "start_s": float(g["start"]), "prealloc_s": pq, "transfer_s": td, "seen_s": float(g["start"]) + pq + td}
    return out


def confirm_row(rt: dict | None, dt: dict | None) -> dict | None:
    """One request, both sides joined.  Returns
      x_point_s  X_i = decode-seen - transfer-queue entry, entry restored as poll_s - total/1024/speed  (= engine latency - P_i)
      x_lo_s/x_hi_s  the same over the rounding interval of the printed speed, clipped to [0, seen - forward_entry]
      p_s        P_i = prefill poll completion - decode-seen (the confirmation delay).  Each is a sum of the printed `start=` (1 ms resolution, audit m1) and
                 durations printed to 0.01 ms, so the per-request value carries a rounding error of about +-1 ms (start of the two servers rounded separately);
                 positions of P_i and of the windows built from them are not better than that
      lat_s      the engine metric as it stands (poll completion - entry)
    None when a side is missing or the speed is 0."""
    if not rt or not dt or rt.get("latency_s") is None:
        return None
    seen = dt["seen_s"]
    p = rt["poll_s"] - seen
    x = rt["latency_s"] - p
    cap = seen - rt["forward_entry_s"]
    lo = rt["lat_lo_s"] - p if rt.get("lat_lo_s") is not None else None
    hi = rt["lat_hi_s"] - p if rt.get("lat_hi_s") is not None else None
    lo = max(0.0, lo) if lo is not None else None
    hi = min(cap, hi) if hi is not None else cap
    return {"x_point_s": x, "x_lo_s": lo, "x_hi_s": hi, "p_s": p, "lat_s": rt["latency_s"], "seen_s": seen, "entry_s": seen - x}


def batch_sizes(rts: list) -> list:
    """Sizes of the prefill batches the given requests ran in, in forward order: requests of one batch share forward_entry_s (set once per batch)."""
    fe = sorted(r["forward_entry_s"] for r in rts)
    out, cur, last = [], 0, None
    for t in fe:
        if last is None or t - last <= BATCH_TOL_S:
            cur += 1
        else:
            out.append(cur)
            cur = 1
        last = t
    if cur:
        out.append(cur)
    return out


BATCH_TOL_S = 0.001


def boot_log_facts(prefill_text: str) -> dict:
    m = _MAXPF.search(prefill_text)
    hist = {}
    for g in _PBATCH.finditer(prefill_text):
        k = (int(g.group(1)), int(g.group(2)))
        hist[k] = hist.get(k, 0) + 1
    return {"max_prefill_tokens": int(m.group(1)) if m else None,
            "prefill_batch_lines": {f"seq{k[0]}_tok{k[1]}": v for k, v in sorted(hist.items())}}


# ------------------------------------------------------------------ token curve / windows --------------------------------------------------
def curve(chunks) -> tuple:
    """Sorted (t_s list, n list) from [(t_ns, n)] with n >= 0; duplicates of n keep the first time."""
    pts = sorted((t / 1e9, n) for t, n in chunks if n is not None and n >= 0)
    ts, ns = [], []
    for t, n in pts:
        if ns and n == ns[-1]:
            continue
        ts.append(t)
        ns.append(n)
    return ts, ns


def n_at(cv, t: float):
    ts, ns = cv
    if not ts or t < ts[0] or t > ts[-1]:
        return None
    i = bisect.bisect_right(ts, t)
    if i == len(ts):
        return float(ns[-1])
    t0, t1, n0, n1 = ts[i - 1], ts[i], ns[i - 1], ns[i]
    return n0 + (n1 - n0) * ((t - t0) / (t1 - t0)) if t1 > t0 else float(n1)


def window_step(curves, t_lo: float, t_hi: float):
    """Mean seconds per token over [t_lo, t_hi], pooled over streams: (t_hi - t_lo) / mean_i dN_i.  None if any stream does not cover it."""
    d = []
    for cv in curves:
        a, b = n_at(cv, t_lo), n_at(cv, t_hi)
        if a is None or b is None:
            return None
        d.append(b - a)
    m = sum(d) / len(d) if d else 0.0
    return (t_hi - t_lo) / m if m > 0 else None


def sham_windows(q_lo: float, q_hi: float, w: float, m: int) -> list:
    """m non-overlapping windows of length w, evenly spread inside [q_lo, q_hi]; fewer if they do not fit."""
    span = q_hi - q_lo
    k = min(m, int(span // w)) if w > 0 else 0
    if k <= 0:
        return []
    slot = span / k
    return [(q_lo + (j + 0.5) * slot - w / 2, q_lo + (j + 0.5) * slot + w / 2) for j in range(k)]


def pad_window(t_lo: float, t_hi: float, step_ref: float, steps=L.MIN_WINDOW_STEPS) -> tuple:
    need = steps * step_ref
    if t_hi - t_lo >= need:
        return t_lo, t_hi
    mid = (t_lo + t_hi) / 2
    return mid - need / 2, mid + need / 2


# ------------------------------------------------------------------ statistics ----------------------------------------------------------
def boot_ci(groups: list, seed=1, B=2000) -> dict:
    """groups = [[values of boot 1], [values of boot 2], ...]; statistic = mean over boots of the boot mean; cluster bootstrap (resample events within
    boots).  Returns point, lo, hi (95%, percentile), n_events."""
    groups = [g for g in groups if g]
    if not groups:
        return {"point": None, "lo": None, "hi": None, "n_events": 0}
    pt = sum(sum(g) / len(g) for g in groups) / len(groups)
    rng = random.Random(seed)
    stats = []
    for _ in range(B):
        stats.append(sum(sum(rng.choice(g) for _ in g) / len(g) for g in groups) / len(groups))
    stats.sort()
    return {"point": pt, "lo": stats[int(0.025 * B)], "hi": stats[min(B - 1, int(0.975 * B))], "n_events": sum(len(g) for g in groups)}


def mde(sd: float, n: int):
    """Minimum detectable increase (one-sided 95%) of a mean of n events whose contrast has spread sd."""
    return None if (sd is None or n < 2) else t95(n - 1) * sd / math.sqrt(n)


# ------------------------------------------------------------------ raw loading --------------------------------------------------------
def last_ok_attempt(bdir_root: Path, boot_id: str):
    best = None
    for p in sorted(Path(bdir_root).glob(f"{boot_id}.attempt*")):
        r = p / "result.json"
        if r.exists() and json.loads(r.read_text()).get("status") == "OK":
            best = p
    return best


def read_events(p: Path) -> list:
    f = p / "events.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def read_bg(p: Path) -> dict:
    out = {}
    for f in sorted((p / "bg").glob("bg_b*_e*.jsonl.gz")) if (p / "bg").exists() else []:
        m = re.match(r"bg_b(\d+)_e(\d+)\.jsonl\.gz", f.name)
        with gzip.open(f, "rt") as fh:
            out[(int(m.group(1)), int(m.group(2)))] = [json.loads(x) for x in fh]
    return out


# ------------------------------------------------------------------ token cross-check (audit B1; rev1 v7 rule) -----------------------------------
TOKEN_CHECK_MODEL = "nano"       # the same-weights model: greedy outputs of one prompt must agree across boots and paths (a31 is a dummy-weight variant)


def tok_view(rec: dict) -> dict | None:
    """What a record offers for the comparison: ids (new runner: S 16 / R 128 ids), p16 = the hash that blocks labels, full = whole-output hash.
    Legacy records (no out_ids / out_sha16; the 2026-11-22 probe raw) have only `out_sha`: it is used as p16 (strict for R: 128 tokens) and flagged `legacy`."""
    ids = rec.get("out_ids")
    if ids is not None:
        ids = list(ids)
        return {"ids": ids, "p16": L.XS.ids_sha(ids[:L.PREFIX_N]), "full": L.XS.ids_sha(ids), "legacy": False}
    if rec.get("out_sha16"):
        return {"ids": None, "p16": rec["out_sha16"], "full": rec.get("out_sha"), "legacy": False}
    if rec.get("out_sha"):
        return {"ids": None, "p16": rec["out_sha"], "full": rec["out_sha"], "legacy": True}
    return None


def first_diff_index(a, b):
    """Index of the first token at which two id lists differ (a length difference counts at the shorter length); None when identical."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _first_diff_tokens(a, b):
    """[token of a, token of b] at the first differing index (None for a side that ended); None when identical."""
    i = first_diff_index(a, b)
    if i is None:
        return None
    return [a[i] if i < len(a) else None, b[i] if i < len(b) else None]


def s_token_descriptive(boots: dict) -> dict:
    """v8 descriptive block of the sending-side first-16-token differences (no label, no exclusion), per model (both models, every boot pair: NVLink vs TCP and boot vs boot):
    {model: {"boot_meta": {boot: {path, block}}, "pairs": {"a|b": {"S|L|n": {compared, prefix16_mismatch, late_only_mismatch, first_diff_index, first_diff_unknown}}},
             "mismatch_requests_by_path_L_n": {"path|L|n": groups}, "groups": [{key (L,n,rep,i), boots (hash prefixes), first_diff_index, first_diff_tokens}]}}."""
    out = {}
    for m in L.MODELS:
        tcm = token_cross_check(boots, m)
        pairs = {f"{a}|{b}": {k: dict(v, first_diff_index=sorted(v["first_diff_index"])) for k, v in sorted(cells.items()) if k.startswith("S|")}
                 for (a, b), cells in sorted(tcm.get("pairs", {}).items())}
        out[m] = {"boot_meta": {bid: {"path": b["meta"]["path"], "block": b["meta"].get("block")} for bid, b in sorted(boots.items()) if b["meta"]["model"] == m},
                  "pairs": {k: v for k, v in pairs.items() if v},
                  "mismatch_groups_by_path_L_n": {f"{p}|L{L_}|n{n}": v for (p, L_, n), v in sorted(tcm["counts"]["S"].items())},
                  "groups": [g for g in tcm["groups"] if g["kind"] == "S"]}
    return out


def token_cross_check(boots: dict, model: str = TOKEN_CHECK_MODEL) -> dict:
    """Compare the output of the SAME prompt over the given model's boots (2 paths x 2 blocks).  Same prompt = same key:
      S : (L, n, rep, i)  -- the 16 output tokens of every request of a measured burst (S_rep, phase meas, no error)
      R : (b, L, k)       -- the long request of an R_event (no error)
    Rule (rev1 v7; v8: S keys are only counted and reported, never excluded and never a label input; the rule below blocks R only): the comparison that BLOCKS is the first PREFIX_N (16) tokens (S: all 16; R: the first 16 of 128).  A missing or stale state shows in the first decode tokens
    (the previous Job's gate and the audit's repair proposal were first-16 too).  A key whose boots disagree in the first 16 is a TOKEN_MISMATCH group: every request of the group
    (in every boot that has it) is excluded from the analysis input (it cannot be said which boot is right) and counted.  A key that agrees over the first 16 but not over the whole
    output (R only) is NOT excluded: it is reported (per boot pair and cell: count and the index of the first differing token).  Background requests have no hash and are not compared.
    A key seen in one boot only is not checkable (counted as `singletons`).
    Returns {groups, excluded: {(boot, room)}, counts: {S: {(path, L, n): k}, R: {(path, b, L): k}}, checked, singletons, pairs, legacy_records}.
    pairs = {(boot_a, boot_b): {"R|b|L" or "S|L|n": {compared, prefix16_mismatch, late_only_mismatch, first_diff_index: [..], first_diff_unknown}}}."""
    seen = {}
    legacy = 0
    for bid, b in boots.items():
        if b["meta"]["model"] != model:
            continue
        for ev in b["events"]:
            if ev.get("kind") == "S_rep" and ev.get("phase") == "meas":
                for r in ev.get("requests", []):
                    v = None if r.get("error") else tok_view(r)
                    if v:
                        legacy += v["legacy"]
                        seen.setdefault(("S", (ev["L"], ev["n"], ev["rep"], r["i"])), {})[bid] = (r.get("room"), v)
            elif ev.get("kind") == "R_event" and not ev.get("error"):
                v = tok_view(ev)
                if v:
                    legacy += v["legacy"]
                    seen.setdefault(("R", (ev["b"], ev["L"], ev["k"])), {})[bid] = (ev.get("room"), v)
    groups, excluded = [], set()
    counts = {"S": {}, "R": {}}
    checked = {"S": 0, "R": 0}
    single = {"S": 0, "R": 0}
    pairs = {}
    for (kind, key), per in sorted(seen.items()):
        if len(per) < 2:
            single[kind] += 1
            continue
        checked[kind] += 1
        cellk = f"R|b{key[0]}|L{key[1]}" if kind == "R" else f"S|L{key[0]}|n{key[1]}"
        for ba, bb in itertools.combinations(sorted(per), 2):
            va, vb = per[ba][1], per[bb][1]
            c = pairs.setdefault((ba, bb), {}).setdefault(cellk, {"compared": 0, "prefix16_mismatch": 0, "late_only_mismatch": 0, "first_diff_index": [], "first_diff_unknown": 0})
            c["compared"] += 1
            p16_bad = va["p16"] != vb["p16"]
            full_bad = p16_bad or (va["full"] is not None and vb["full"] is not None and va["full"] != vb["full"])
            c["prefix16_mismatch"] += p16_bad
            c["late_only_mismatch"] += (full_bad and not p16_bad)
            if full_bad:
                if va["ids"] is not None and vb["ids"] is not None:
                    c["first_diff_index"].append(first_diff_index(va["ids"], vb["ids"]))
                else:
                    c["first_diff_unknown"] += 1
        if len({v["p16"] for _, v in per.values()}) == 1:
            continue
        groups.append({"kind": kind, "key": list(key), "boots": {bid: v["p16"][:12] for bid, (_, v) in sorted(per.items())},
                       "first_diff_index": {f"{ba}|{bb}": first_diff_index(per[ba][1]["ids"], per[bb][1]["ids"]) for ba, bb in itertools.combinations(sorted(per), 2)
                                            if per[ba][1]["ids"] is not None and per[bb][1]["ids"] is not None},
                       "first_diff_tokens": {f"{ba}|{bb}": _first_diff_tokens(per[ba][1]["ids"], per[bb][1]["ids"]) for ba, bb in itertools.combinations(sorted(per), 2)
                                             if per[ba][1]["ids"] is not None and per[bb][1]["ids"] is not None}})
        for bid, (room, _) in per.items():
            if kind == "S":                                    # v8: S mismatches are descriptive; the request stays in the S input (counted below, reported in S_token_descriptive)
                path = boots[bid]["meta"]["path"]
                ck = (path, key[0], key[1])
                counts[kind][ck] = counts[kind].get(ck, 0) + 1
                continue
            excluded.add((bid, room))
            path = boots[bid]["meta"]["path"]
            ck = (path, key[0], key[1])                       # S: (path, L, n)   R: (path, b, L)
            counts[kind][ck] = counts[kind].get(ck, 0) + 1
    return {"groups": groups, "excluded": excluded, "counts": counts, "checked": checked, "singletons": single, "pairs": pairs, "legacy_records": legacy}


def token_mismatch_report(tc: dict) -> dict:
    """JSON-able form of token_cross_check (excluded set -> count; counts keyed by string)."""
    pairs = {f"{a}|{b}": {k: dict(v, first_diff_index=sorted(v["first_diff_index"])) for k, v in sorted(cells.items())} for (a, b), cells in sorted(tc.get("pairs", {}).items())}
    late = {}
    for cells in tc.get("pairs", {}).values():
        for k, v in cells.items():
            late[k] = late.get(k, 0) + v["late_only_mismatch"]
    return {"model": TOKEN_CHECK_MODEL, "checked_groups": tc["checked"], "single_boot_keys_unchecked": tc["singletons"],
            "mismatch_groups": tc["groups"], "n_excluded_requests": len(tc["excluded"]),
            "S_by_path_L_n": {f"{p}|L{L_}|n{n}": v for (p, L_, n), v in sorted(tc["counts"]["S"].items())},
            "R_by_path_b_L": {f"{p}|b{b}|L{L_}": v for (p, b, L_), v in sorted(tc["counts"]["R"].items())},
            "full_output_by_boot_pair_and_cell": pairs, "late_only_mismatch_pairs_by_cell": dict(sorted(late.items())),
            "legacy_records_without_ids": tc.get("legacy_records", 0),
            "hash_scope": {"S": "all 16 output tokens (v8: descriptive only, no label, requests not excluded; see S_token_descriptive)", "R": "first-16 output tokens of the long request (label-blocking); the whole 128 tokens is descriptive (late-only differences are not excluded)",
                           "background": "not compared"}}


# ------------------------------------------------------------------ section S ----------------------------------------------------------
def s_section(boots: dict, excluded=frozenset()) -> dict:
    """boots: {boot_id: {"meta": {model, path, block}, "events": [...], "rts": {room: ...}, "dts": {room: ...}}} -> {(model,path,L,n): per-boot lists}.
    Only kind=S_rep, phase=meas records enter (warm-up and shape-warm bursts are not read).  `excluded` = {(boot_id, room)} of TOKEN_MISMATCH requests (audit B1): dropped."""
    cells = {}
    for bid, b in boots.items():
        m = b["meta"]
        dts = b.get("dts") or {}
        for ev in b["events"]:
            if ev.get("kind") != "S_rep" or ev.get("phase") != "meas":
                continue
            reqs = []
            for r in ev["requests"]:
                room = r.get("room")
                if (bid, room) in excluded:
                    continue
                rt = b["rts"].get(room)
                reqs.append({"i": r["i"], "room": room, "rt": rt, "dt": dts.get(room), "cf": confirm_row(rt, dts.get(room)), "client_pf_s": r.get("prefill_resp_s")})
            n_log = sum(1 for r in reqs if r["rt"] and r["rt"]["latency_s"] is not None)
            agg_mean_ms = (ev["kv_xfer_ms"] / ev["kv_xfer_count"]) if ev.get("kv_xfer_count") else None
            log_mean_ms = (1e3 * sum(r["rt"]["latency_s"] for r in reqs if r["rt"] and r["rt"]["latency_s"] is not None) / n_log) if n_log else None
            key = (m["model"], m["path"], ev["L"], ev["n"])
            c = cells.setdefault(key, {})
            c.setdefault(bid, []).append({"rep": ev["rep"], "reqs": reqs, "agg_mean_ms": agg_mean_ms, "log_mean_ms": log_mean_ms,
                                          "agg_count": ev.get("kv_xfer_count"), "n_log": n_log, "n": ev["n"],
                                          "buckets": ev.get("xfer_buckets")})
    return cells


def rep_x(rep: dict) -> dict | None:
    """Mean X over one burst (rev1 draft v3).  X_i = (decode saw Success) - (prefill transfer-queue entry).
    Source 1 `metric_sum` (all n requests joined and the metric counted n): mean X = (metric sum / n) - mean P_i.  The metric sum is the engine's own histogram sum (exact,
      not rounded) = sum of (poll completion - entry); P_i = poll completion - decode-seen is a difference of two log sums whose `start=` terms are printed to 1 ms (audit m1:
      per-request error about +-1 ms, random in sign; durations are 0.01 ms), so the mean X has no SPEED rounding but carries the 1 ms `start=` resolution (averaged over the burst).
    Source 2 `log_rounded` (anything missing): mean of the per-request X_i with the entry restored from the printed (2-decimal) speed; the rounding interval is returned.
    The per-request X_i never has an exact source (the queue-entry instant is not printed), only the burst mean does."""
    cfs = [q["cf"] for q in rep["reqs"] if q.get("cf")]
    if not cfs:
        return None
    n = rep["n"]
    pm = sum(c["p_s"] for c in cfs) / len(cfs)
    if rep.get("agg_mean_ms") and len(cfs) == n and rep.get("agg_count") == n:
        x = rep["agg_mean_ms"] / 1e3 - pm
        return {"x_mean_s": x, "x_lo_s": x, "x_hi_s": x, "source": "metric_sum", "p_mean_s": pm, "n_joined": len(cfs)}
    los = [c["x_lo_s"] for c in cfs]
    his = [c["x_hi_s"] for c in cfs]
    return {"x_mean_s": sum(c["x_point_s"] for c in cfs) / len(cfs), "x_lo_s": (sum(los) / len(los)) if None not in los else None,
            "x_hi_s": (sum(his) / len(his)) if None not in his else None, "source": "log_rounded", "p_mean_s": pm, "n_joined": len(cfs)}


def solo_prefill_s(reps: list) -> float | None:
    """Denominator P1 of one boot: median over its n=1 (same length) bursts of (transfer-queue entry - forward entry) = forward_duration - engine latency.  A one-request burst
    has an exact engine latency (metric sum / count 1), so the median has no speed rounding; the printed-speed latency is the fallback."""
    v = []
    for r in reps:
        if r["n"] != 1 or not r["reqs"] or not r["reqs"][0]["rt"]:
            continue
        rt = r["reqs"][0]["rt"]
        lat = (r["agg_mean_ms"] / 1e3) if (r.get("agg_mean_ms") and r.get("agg_count") == 1) else rt.get("latency_s")
        if lat is not None:
            v.append(rt["forward_s"] - lat)
    return st.median(v) if v else None


def s_cell_summary(per_boot: dict, n1_by_boot: dict, p1_by_boot: dict | None = None) -> dict:
    """per_boot {boot: [rep dicts]}; n1_by_boot {boot: median engine latency_s of the n=1 cell of the same (model, path, L)} (descriptive inferred wait);
    p1_by_boot {boot: P1 = solo_prefill_s}.

    LABEL INPUT (rev1 draft v3): ratio_mean_over_boots = mean over boots of [ mean_X of the boot's cell / P1 of the boot ], where mean_X = mean over the cell's requests of
    X_i = (decode saw Success) - (prefill transfer-queue entry) (rep_x), P1 = the same boot's n=1 prefill median at the same length.  `ratio_lo/hi_mean_over_boots` = the same over
    the speed-rounding interval of the printed speed (equal to the point when every rep has the exact metric_sum source).  A boot without P1 or without any X contributes
    nothing; no boot at all -> None (the label becomes NOT_ADJUDICATED).

    NOT A LABEL INPUT: `engine_metric_as_is` = the old definition kept under its own name: mean(engine latency = prefill poll completion - entry) / mean(per-request
    forward_duration - latency) (ratio of means over all requests of the boot, then the mean over boots), the engine latency's quantiles, and the same numerator over P1
    (`ratio_over_p1`).  `confirm_delay_s` = P_i = poll completion - decode-seen per request (descriptive).  `batch_sizes_by_rep` = prefill batch sizes the burst ran in."""
    out = {"boots": {}}
    ratios, ratios_lo, ratios_hi, as_is, as_is_p1, rep_groups = [], [], [], [], [], []
    for bid, reps in per_boot.items():
        lat, pf, wait, mism, cfs, bsz = [], [], [], [], [], []
        rx = [(r, rep_x(r)) for r in reps]
        for r in reps:
            rt_ok = [q["rt"] for q in r["reqs"] if q["rt"] and q["rt"]["latency_s"] is not None]
            bsz.append(batch_sizes([q["rt"] for q in r["reqs"] if q["rt"]]))
            for q in r["reqs"]:
                rt = q["rt"]
                if q.get("cf"):
                    cfs.append(q["cf"])
                if rt and rt["latency_s"] is not None:
                    lat.append(rt["latency_s"])
                    if rt["prefill_s"] is not None:
                        pf.append(rt["prefill_s"])
                    if n1_by_boot.get(bid):
                        wait.append(rt["latency_s"] - n1_by_boot[bid])
            if r["agg_mean_ms"] and r["log_mean_ms"]:
                mism.append(abs(r["log_mean_ms"] / r["agg_mean_ms"] - 1))
        p1 = (p1_by_boot or {}).get(bid)
        ok = [(r, x) for r, x in rx if x]
        wsum = sum(x["n_joined"] for _, x in ok)
        xm = sum(x["x_mean_s"] * x["n_joined"] for _, x in ok) / wsum if wsum else None
        xlo = sum(x["x_lo_s"] * x["n_joined"] for _, x in ok) / wsum if wsum and all(x["x_lo_s"] is not None for _, x in ok) else None
        xhi = sum(x["x_hi_s"] * x["n_joined"] for _, x in ok) / wsum if wsum and all(x["x_hi_s"] is not None for _, x in ok) else None
        src = {}
        for _, x in ok:
            src[x["source"]] = src.get(x["source"], 0) + 1
        ratio = (xm / p1) if (xm is not None and p1) else None
        have, want = len(lat), sum(r["n"] for r in reps)
        eng_ratio = (sum(lat) / len(lat)) / (sum(pf) / len(pf)) if lat and pf else None
        eng_p1 = (sum(lat) / len(lat)) / p1 if lat and p1 else None
        out["boots"][bid] = {"n_requests": want, "n_with_log": have, "n_joined": sum(1 for r in reps for q in r["reqs"] if q.get("cf")),
                             "x_boot_mean_s": xm, "x_rep_sources": src, "p1_s": p1, "ratio": ratio,
                             "ratio_lo": (xlo / p1) if (xlo is not None and p1) else None, "ratio_hi": (xhi / p1) if (xhi is not None and p1) else None,
                             "x_point_s": _q([c["x_point_s"] for c in cfs]), "confirm_delay_s": _q([c["p_s"] for c in cfs]),
                             "confirm_delay_negative": sum(1 for c in cfs if c["p_s"] < -NEG_CONFIRM_TOL_S), "batch_sizes_by_rep": bsz,
                             "engine_metric_as_is": {"latency_s": _q(lat), "prefill_s": _q(pf), "ratio_mean": eng_ratio, "ratio_over_p1": eng_p1,
                                                     "inferred_wait_s": _q(wait), "log_vs_metric_max_rel_diff": max(mism) if mism else None}}
        if ratio is not None:
            ratios.append(ratio)
            if out["boots"][bid]["ratio_lo"] is not None:
                ratios_lo.append(out["boots"][bid]["ratio_lo"])
            if out["boots"][bid]["ratio_hi"] is not None:
                ratios_hi.append(out["boots"][bid]["ratio_hi"])
            rep_groups.append([x["x_mean_s"] / p1 for _, x in ok])
        if eng_ratio is not None:
            as_is.append(eng_ratio)
        if eng_p1 is not None:
            as_is_p1.append(eng_p1)
    meds = [v["engine_metric_as_is"]["latency_s"]["median"] for v in out["boots"].values() if v["engine_metric_as_is"]["latency_s"]]
    xs = [v["x_boot_mean_s"] for v in out["boots"].values() if v["x_boot_mean_s"] is not None]
    out["boot_disagree"] = (max(xs) / min(xs) - 1) > L.BOOT_DISAGREE_FRAC if len(xs) >= 2 and min(xs) > 0 else None
    out["engine_metric_boot_disagree"] = (max(meds) / min(meds) - 1) > L.BOOT_DISAGREE_FRAC if len(meds) >= 2 and min(meds) > 0 else None
    out["ratio_mean_over_boots"] = sum(ratios) / len(ratios) if ratios else None
    out["ratio_lo_mean_over_boots"] = sum(ratios_lo) / len(ratios_lo) if len(ratios_lo) == len(ratios) and ratios else None
    out["ratio_hi_mean_over_boots"] = sum(ratios_hi) / len(ratios_hi) if len(ratios_hi) == len(ratios) and ratios else None
    out["engine_metric_as_is_ratio_mean_over_boots"] = sum(as_is) / len(as_is) if as_is else None
    out["engine_metric_over_p1_mean_over_boots"] = sum(as_is_p1) / len(as_is_p1) if as_is_p1 else None
    out["rep_ratio_ci"] = boot_ci(rep_groups)
    xs_ok = [v["x_boot_mean_s"] for v in out["boots"].values() if v["x_boot_mean_s"] is not None and v["ratio"] is not None]
    out["x_mean_over_boots_s"] = sum(xs_ok) / len(xs_ok) if xs_ok else None                  # companion value (not a label input): absolute numerator X-bar
    out["any_log_rounded_rep"] = any(v["x_rep_sources"].get("log_rounded") for v in out["boots"].values())
    # v4: a cell whose numerator is not (entirely) the exact metric_sum and whose rounding interval covers a label line must not give a point label.  Exact source -> False.
    out["rounding_blocks_label"] = (bool(crosses_line(out["ratio_mean_over_boots"], out["ratio_lo_mean_over_boots"], out["ratio_hi_mean_over_boots"]))
                                    if out["any_log_rounded_rep"] and out["ratio_mean_over_boots"] is not None else False)
    return out


def crosses_line(point, lo, hi, lines=(None, None)) -> bool | None:
    """Descriptive (not a label input): does the speed-rounding interval [lo, hi] of a boot-mean ratio cover a label line?  None = interval unknown (no printed-speed bound).
    With the exact metric_sum source lo == hi == point and the answer is False unless the point sits on a line."""
    if point is None:
        return None
    if lo is None or hi is None:
        return True
    a, b = min(lo, point), max(hi, point)
    return any(a < x <= b for x in (lines[0] if lines[0] is not None else L.S_FOLD_BELOW, lines[1] if lines[1] is not None else L.S_KEEP_FROM))


NEG_CONFIRM_TOL_S = 0.040                # P_i is NEGATIVE by up to one decode step when decode polls late (probe: -17 ms Nano, -10 ms a31); below -40 ms (> 2 steps) the two logs disagree on clock or order: counted and shown


S_LABEL = "DESCRIPTIVE_ONLY"


def s_label(ratio_by_model=None, blocked=(), token_mismatch=()) -> str:
    """rev1 v8 (user decision U8, 2026-11-23, made AFTER probe 3): the sending side (S) gives no fold/keep/hold label.  Whatever the inputs (ratios, printed-speed rounding
    intervals, first-16 token mismatches, a missing cell), the answer is the fixed string S_LABEL; the values stay in `S`, `S_descriptive` and `S_token_descriptive`.
    The arguments are accepted only so that the call site and the old signature stay unchanged; none is read."""
    return S_LABEL


def s_read_together(cells: dict) -> dict:
    """v4 companion values printed next to the sending-side values (v8: there is no sending-side label any more; the S_FOLD_BELOW / S_KEEP_FROM lines are reference lines for the
    descriptive rounding-interval flag only): per path at the judging cell the ratio a31 / Nano
    and both models' absolute numerator X-bar (ms).  Needed because at 4k even the hybrid keeps a fixed state as most of the transferred bytes, so the label is expected to
    be a hold and does not show the model difference (model 0.89 vs 9.4 on TCP)."""
    n, a = cells.get("nano") or {}, cells.get("a31") or {}
    rn, ra = n.get("ratio_mean_over_boots"), a.get("ratio_mean_over_boots")
    xn, xa = n.get("x_mean_over_boots_s"), a.get("x_mean_over_boots_s")
    return {"ratio_a31_over_nano": (ra / rn) if (rn and ra is not None) else None,
            "x_mean_ms": {"nano": xn * 1e3 if xn is not None else None, "a31": xa * 1e3 if xa is not None else None}}


def s_structural_hold(s_cells: dict, pth: str, label: str) -> dict:
    """audit M2 (descriptive value only; v8: `label` is accepted and not read).  The sending-side value of a path is a STRUCTURAL hold flag when Nano's own single-request ratio at the judging length
    (cell (L, n=1), no queue at all) is already >= S_FOLD_BELOW: no concurrency level can bring the n=16 ratio below the fold line then, so the label cannot be a measured
    verdict (TCP: probe Nano 4k n=1 ratio ~0.36).  `measurement_anomaly` = structural but the judging-cell Nano ratio < S_FOLD_BELOW (not expected: read as a measurement fault)."""
    L_, n_ = L.S_CRIT_CELL
    one = (s_cells.get(f"nano|{pth}|L{L_}|n1") or {}).get("ratio_mean_over_boots")
    jud = (s_cells.get(f"nano|{pth}|L{L_}|n{n_}") or {}).get("ratio_mean_over_boots")
    structural = one is not None and one >= L.S_FOLD_BELOW
    return {"structural_hold": bool(structural), "nano_n1_ratio_floor": one, "nano_judging_ratio": jud,
            "measurement_anomaly": bool(structural and jud is not None and jud < L.S_FOLD_BELOW),
            "note": "label is not a measured verdict (Nano single-request floor >= fold line)" if structural else None}


def _q(v: list):
    if not v:
        return None
    s = sorted(v)
    pick = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return {"n": len(s), "median": st.median(s), "mean": sum(s) / len(s), "p90": pick(0.9), "max": s[-1], "min": s[0]}


# ------------------------------------------------------------------ section R ----------------------------------------------------------
def r_event_windows(ev: dict, rt: dict | None) -> dict:
    """Transfer window [t_q, t_c] in client seconds: from the server log line when its clock agrees (skew in [0, CLOCK_SKEW_MAX_S]), else
    from the client's prefill-return stamp minus the metric latency (fallback, flagged)."""
    lat_metric = ev["kv_xfer_ms"] / 1e3 if ev.get("kv_xfer_count") == 1 else None
    t_send = ev["t_send_ns"] / 1e9
    src = "none"
    t_q = t_c = None
    if rt and rt.get("queue_entry_s") is not None:
        skew = rt["start_s"] - t_send
        if 0.0 <= skew <= L.CLOCK_SKEW_MAX_S:
            t_q, t_c, src = rt["queue_entry_s"], rt["completion_s"], "server_log"
    if src == "none" and lat_metric is not None and ev.get("t_pf_resp_ns"):
        t_c = ev["t_pf_resp_ns"] / 1e9
        t_q, src = t_c - lat_metric, "client_fallback"
    return {"t_send": t_send, "t_q": t_q, "t_c": t_c, "source": src,
            "t_dec_first": (ev["t_dec_first_ns"] / 1e9) if ev.get("t_dec_first_ns") else None,
            "t_dec_end": (ev["t_dec_end_ns"] / 1e9) if ev.get("t_dec_end_ns") else None}


def r_event_contrasts(w: dict, curves: list, q_lo: float, base_step, seed: int) -> dict:
    """Event and placebo contrasts of one long request, relative to the epoch's quiet baseline.  base_step: a float (constant baseline step) or a callable
    base(lo, hi) -> predicted step over that window (rev1: drift-corrected, see quiet_fit)."""
    out = {"transfer": None, "join": None, "join_extra_ms": None, "placebo_transfer": [], "placebo_join": [], "arrival_token_loss_ms": None, "arrival_max_gap_ms": None}
    bf = base_step if callable(base_step) else (lambda lo, hi: base_step)
    if w["t_q"] is None or base_step is None:
        return out
    ref = bf(w["t_send"] - 0.5, w["t_send"])
    a0, a1 = w["t_send"] - L.ARRIVAL_WIN_S[0], w["t_send"] + L.ARRIVAL_WIN_S[1]     # descriptive only (never a label input): decode-side arrival of the long request
    sa = window_step(curves, a0, a1)
    out["arrival_token_loss_ms"] = ((1.0 - bf(a0, a1) / sa) * (a1 - a0) * 1e3) if sa else None     # (window length - tokens made x baseline step): decode time actually lost
    gaps = []
    for cv in curves:                                                                             # delivery gap: longest silence of a stream inside the window (probe: 32k ~ 50-77 ms,
        tt = [t for t in cv[0] if a0 <= t <= a1]                                                  # tokens then arrive as a burst -> no token loss: a delivery-path stall, not a decode stall)
        gaps.append(max([y - x for x, y in zip(tt, tt[1:])] or [0.0]) * 1e3)
    out["arrival_max_gap_ms"] = st.median(gaps) if gaps else None
    lo, hi = pad_window(w["t_q"], w["t_c"], ref)
    s = window_step(curves, lo, hi)
    out["transfer"] = (s / bf(lo, hi) - 1) if s else None
    out["w_transfer"] = hi - lo
    # rev1, descriptive: decode time lost inside the transfer window in ms (window length x (1 - baseline/step)); and as a fraction of the transfer's own duration.
    # The relative increase of a window padded to >= 3 steps is diluted when the transfer is shorter than the window (NVLink: 3.7 ms in 43 ms), the fraction is not.
    out["transfer_loss_ms"] = ((1.0 - bf(lo, hi) / s) * (hi - lo) * 1e3) if s else None
    out["transfer_ms_window"] = (w["t_c"] - w["t_q"]) * 1e3
    # audit M1 (descriptive companion, NOT a label input): the padded window is centred on the transfer, so when the transfer is shorter than 3 steps it runs past the
    # delivery completion t_c into the first decode steps of the joined long request.  Variant with the end pinned to t_c: [t_c - w, t_c], same width w.  Its sham windows are
    # the same windows (same width, positions are arbitrary), so the sham spread and the minimum detectable loss are the same numbers.
    out["window_past_tc_ms"] = max(0.0, hi - w["t_c"]) * 1e3
    lo_c = w["t_c"] - (hi - lo)
    s_c = window_step(curves, lo_c, w["t_c"])
    out["transfer_loss_ms_tc"] = ((1.0 - bf(lo_c, w["t_c"]) / s_c) * (hi - lo) * 1e3) if s_c else None
    out["placebo_loss_ms"] = []
    q_hi = w["t_send"] - L.SHAM_SPAN_S[1]
    for (a, b_) in sham_windows(q_lo, q_hi, hi - lo, L.SHAM_PER_EVENT):
        ss = window_step(curves, a, b_)
        if ss:
            out["placebo_transfer"].append(ss / bf(a, b_) - 1)
            out["placebo_loss_ms"].append((1.0 - bf(a, b_) / ss) * (b_ - a) * 1e3)
    if w["t_dec_first"] and w["t_dec_end"]:
        js = window_step(curves, w["t_dec_first"], w["t_dec_end"])
        out["join"] = (js / bf(w["t_dec_first"], w["t_dec_end"]) - 1) if js else None
        out["join_extra_ms"] = ((js - bf(w["t_dec_first"], w["t_dec_end"])) * 1e3) if js else None     # extra decode step (ms) the background streams pay while the long request is in the batch
        wj = w["t_dec_end"] - w["t_dec_first"]
        out["w_join"] = wj
        for (a, b_) in sham_windows(q_lo, q_hi, wj, L.SHAM_PER_EVENT):
            ss = window_step(curves, a, b_)
            if ss:
                out["placebo_join"].append(ss / bf(a, b_) - 1)
    return out


def event_baseline(curves, quiet: list, own, base_all):
    """Leave-one-quiet-out baseline of one event (rev1 D2): the fit WITHOUT the event's own quiet interval `own` (its sham windows would otherwise be in-sample for the fit
    and their spread understated); with no other interval, or no own interval, the all-epoch fit.  Pure function so a test can switch the leave-out off (audit M5)."""
    others = [q for q in quiet if q != own]
    return (quiet_fit(curves, others) if (curves and others and own is not None) else None) or base_all


def quiet_fit(curves, quiet: list, wlen: float = 0.25, min_pts: int = 6):
    """Drift-corrected baseline of one epoch (rev1, D2).  The background streams advance in lockstep and the decode step grows with the context they have built
    (probe 2026-11-22: Nano +0.5% per 45 s, a31 +7% per 12 s).  Fit step = a + c * N (N = mean cumulative token index over the streams) on wlen-second windows inside the
    quiet intervals; the baseline of a window is the fit at that window's mean N.  Falls back to the constant pooled step when there are fewer than min_pts windows or
    no spread in N.  Returns a callable base(lo, hi) -> seconds per token, or None if no data."""
    pooled = epoch_quiet_base(curves, quiet)
    if pooled is None:
        return None
    xs, ys = [], []
    for lo, hi in quiet:
        t = lo
        while t + wlen <= hi:
            s = window_step(curves, t, t + wlen)
            ns = [n_at(cv, t + wlen / 2) for cv in curves]
            if s and all(n is not None for n in ns):
                xs.append(sum(ns) / len(ns))
                ys.append(s)
            t += wlen
    c = 0.0
    a0 = pooled
    if len(xs) >= min_pts and max(xs) - min(xs) > 50:
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx > 0:
            c = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            a0 = my - c * mx

    def base(lo, hi):
        ns = [n_at(cv, (lo + hi) / 2) for cv in curves]
        ns = [n for n in ns if n is not None]
        if not ns or c == 0.0:
            return pooled
        v = a0 + c * (sum(ns) / len(ns))
        return v if v > 0 else pooled
    base.slope_s_per_token = c
    base.pooled = pooled
    return base


def epoch_quiet_base(curves, quiet: list):
    """Pooled seconds-per-token over a list of (lo, hi) quiet intervals of one epoch."""
    tot_t, tot_n = 0.0, 0.0
    for lo, hi in quiet:
        ds = []
        for cv in curves:
            a, b = n_at(cv, lo), n_at(cv, hi)
            if a is None or b is None:
                ds = None
                break
            ds.append(b - a)
        if ds:
            tot_t += hi - lo
            tot_n += sum(ds) / len(ds)
    return (tot_t / tot_n) if tot_n > 0 else None


def r_boot(events: list, bg: dict, rts: dict, excluded=frozenset(), boot_id=None) -> list:
    """Per-event records of one boot: [{b, L, k, epoch, xfer_ms, source, transfer, join, placebo_*}].
    Input filter (one line): kind=R_event, no error, background alive before AND after, not a TOKEN_MISMATCH room (audit B1).  An event that fails the filter is kept as a record
    (counted) but gets no contrast, and the quiet interval that FOLLOWS it is not used (audit M5: its stall may lie in the interval, and a failed event can lack its end stamp)."""
    out = []
    starts = {(e["b"], e["epoch"]): e for e in events if e.get("kind") == "BG_EPOCH_START"}
    by_ep = {}
    for e in events:
        if e.get("kind") == "R_event":
            by_ep.setdefault((e["b"], e.get("epoch", 0)), []).append(e)
    for (b, ep), evs in sorted(by_ep.items()):
        evs.sort(key=lambda e: e["seq"])
        rows = []
        curves = None
        if b > 0:
            recs = bg.get((b, ep), [])
            curves = [curve(r["chunks"]) for r in recs]
            curves = [c for c in curves if c[0]]
        prev_end = (starts[(b, ep)]["t_ns"] / 1e9) if (b, ep) in starts else None
        quiet = []
        pre = []
        prev_bad = False
        for e in evs:
            w = r_event_windows(e, rts.get(e["room"]))
            q_lo = (prev_end + L.QUIET_LEAD_S) if (prev_end is not None and not prev_bad) else None
            if q_lo is not None:
                quiet.append((q_lo, w["t_send"] - L.SHAM_SPAN_S[1]))
            pre.append((e, w, q_lo))
            prev_end = w["t_dec_end"] if w["t_dec_end"] else prev_end
            prev_bad = bool(e.get("error")) or not (e.get("bg_alive_before") and e.get("bg_alive_after"))
        base_all = quiet_fit(curves, quiet) if (curves and quiet) else None
        q_of = {id(p[0]): (p[2], p[1]["t_send"] - L.SHAM_SPAN_S[1]) for p in pre if p[2] is not None}
        for i, (e, w, q_lo) in enumerate(pre):
            # leave-one-quiet-out (rev1): the baseline used for an event and for its own sham windows is fitted WITHOUT that event's quiet interval
            # (otherwise the sham windows are in-sample for the fit and their spread is understated); one interval -> the all-epoch fit
            own = q_of.get(id(e))
            base = event_baseline(curves, quiet, own, base_all)
            rec = {"b": b, "L": e["L"], "k": e["k"], "epoch": ep, "arrival_token_loss_ms": None, "arrival_max_gap_ms": None, "xfer_ms": e["kv_xfer_ms"] if e.get("kv_xfer_count") == 1 else None,
                   "window_source": w["source"], "error": e.get("error"), "bg_alive_both": e.get("bg_alive_before") and e.get("bg_alive_after"),
                   "token_mismatch": (boot_id, e.get("room")) in excluded}
            if b > 0 and curves and base and q_lo is not None and not e.get("error") and rec["bg_alive_both"] and not rec["token_mismatch"]:
                rec.update(r_event_contrasts(w, curves, q_lo, base, seed=e["seq"]))
                rec["base_step_ms"] = (base(w["t_send"] - 0.5, w["t_send"]) if callable(base) else base) * 1e3
                rec["base_drift_pct_per_1000_tokens"] = (100.0 * base.slope_s_per_token * 1000.0 / base.pooled) if callable(base) else 0.0
            out.append(rec)
    return out


def r_cell_summary(per_boot_recs: dict, b0_xfer_by_boot: dict) -> dict:
    """per_boot_recs {boot: [event records of one (model, path, b, L)]}."""
    tr = boot_ci([[r["transfer"] for r in recs if r.get("transfer") is not None] for recs in per_boot_recs.values()])
    jn = boot_ci([[r["join"] for r in recs if r.get("join") is not None] for recs in per_boot_recs.values()])
    plc = [x for recs in per_boot_recs.values() for r in recs for x in r.get("placebo_transfer", [])]
    plj = [x for recs in per_boot_recs.values() for r in recs for x in r.get("placebo_join", [])]
    sd = st.pstdev(plc) if len(plc) >= 5 else None
    sdj = st.pstdev(plj) if len(plj) >= 5 else None
    xf = {}
    for bid, recs in per_boot_recs.items():
        v = [r["xfer_ms"] for r in recs if r.get("xfer_ms") is not None]
        xf[bid] = {"n": len(v), "median_ms": st.median(v) if v else None, "vs_b0": (st.median(v) / b0_xfer_by_boot[bid] if v and b0_xfer_by_boot.get(bid) else None)}
    n_tr = tr["n_events"]
    loss = boot_ci([[r["transfer_loss_ms"] for r in recs if r.get("transfer_loss_ms") is not None] for recs in per_boot_recs.values()])
    lossf = boot_ci([[r["transfer_loss_ms"] / r["transfer_ms_window"] for r in recs if r.get("transfer_loss_ms") is not None and r.get("transfer_ms_window")] for recs in per_boot_recs.values()])
    # audit M1 companions (not label inputs): end pinned to t_c; audit m4: per-boot mean of the label's own statistic
    loss_tc = boot_ci([[r["transfer_loss_ms_tc"] for r in recs if r.get("transfer_loss_ms_tc") is not None] for recs in per_boot_recs.values()])
    lossf_tc = boot_ci([[r["transfer_loss_ms_tc"] / r["transfer_ms_window"] for r in recs if r.get("transfer_loss_ms_tc") is not None and r.get("transfer_ms_window")]
                        for recs in per_boot_recs.values()])
    past = [r["window_past_tc_ms"] for recs in per_boot_recs.values() for r in recs if r.get("window_past_tc_ms") is not None]
    by_boot = {bid: {"n": len(v), "loss_fraction_mean": (sum(v) / len(v)) if v else None}
               for bid, v in ((bid, [r["transfer_loss_ms"] / r["transfer_ms_window"] for r in recs if r.get("transfer_loss_ms") is not None and r.get("transfer_ms_window")])
                              for bid, recs in per_boot_recs.items())}
    by_boot_tc = {bid: (sum(v) / len(v)) if v else None
                  for bid, v in ((bid, [r["transfer_loss_ms_tc"] / r["transfer_ms_window"] for r in recs if r.get("transfer_loss_ms_tc") is not None and r.get("transfer_ms_window")])
                                 for bid, recs in per_boot_recs.items())}
    n_tokmm = sum(1 for recs in per_boot_recs.values() for r in recs if r.get("token_mismatch"))
    plms = [x for recs in per_boot_recs.values() for r in recs for x in r.get("placebo_loss_ms", [])]
    sdms = st.pstdev(plms) if len(plms) >= 5 else None
    tms = [r["transfer_ms_window"] for recs in per_boot_recs.values() for r in recs if r.get("transfer_ms_window")]
    mde_ms = mde(sdms, loss["n_events"])
    arr = [r["arrival_token_loss_ms"] for recs in per_boot_recs.values() for r in recs if r.get("arrival_token_loss_ms") is not None]
    arg = [r["arrival_max_gap_ms"] for recs in per_boot_recs.values() for r in recs if r.get("arrival_max_gap_ms") is not None]
    jx = boot_ci([[r["join_extra_ms"] for r in recs if r.get("join_extra_ms") is not None] for recs in per_boot_recs.values()])
    return {"join_extra_ms": jx, "transfer_loss_ms": loss, "transfer_loss_fraction": lossf,
            "transfer_loss_ms_end_at_tc": loss_tc, "transfer_loss_fraction_end_at_tc": lossf_tc, "window_past_tc_ms_median": st.median(past) if past else None,
            "loss_fraction_by_boot": by_boot, "loss_fraction_end_at_tc_by_boot": by_boot_tc, "token_mismatch_events": n_tokmm, "placebo_loss_ms_sd": sdms, "mde_loss_ms": mde_ms,
            "mde_loss_fraction": (mde_ms / st.median(tms)) if (mde_ms is not None and tms) else None,
            "arrival_token_loss_ms_median": st.median(arr) if arr else None, "arrival_max_gap_ms_median": st.median(arg) if arg else None, "arrival_n": len(arr), "transfer_window_rel_increase": tr, "join_window_rel_increase": jn, "placebo_n": len(plc), "placebo_sd": sd, "mde_transfer": mde(sd, n_tr),
            "placebo_join_n": len(plj), "placebo_join_sd": sdj, "mde_join": mde(sdj, jn["n_events"]), "xfer": xf,
            "window_sources": sorted({r["window_source"] for recs in per_boot_recs.values() for r in recs})}


def boot_ci_diff(big: dict, small: dict, seed=1, B=2000) -> dict:
    """big/small = {boot: [event values]} of the 32k and the 4k arm.  Statistic = mean over boots (that have both arms) of [boot mean(big) - boot mean(small)];
    cluster bootstrap resamples events within each arm of each boot.  Returns point, lo, hi (95% percentile), n_boots, n_events_big/small."""
    ids = [b for b in big if big[b] and small.get(b)]
    if not ids:
        return {"point": None, "lo": None, "hi": None, "n_boots": 0, "n_events_big": 0, "n_events_small": 0}
    mean = lambda g: sum(g) / len(g)   # noqa: E731
    pt = sum(mean(big[b]) - mean(small[b]) for b in ids) / len(ids)
    rng = random.Random(seed)
    stats = sorted(sum(mean([rng.choice(big[b]) for _ in big[b]]) - mean([rng.choice(small[b]) for _ in small[b]]) for b in ids) / len(ids) for _ in range(B))
    return {"point": pt, "lo": stats[int(0.025 * B)], "hi": stats[min(B - 1, int(0.975 * B))], "n_boots": len(ids),
            "n_events_big": sum(len(big[b]) for b in ids), "n_events_small": sum(len(small[b]) for b in ids)}


def join_diff_check(model: str, b: int, recs_big: dict, recs_small: dict, L_big: int = 32768, L_small: int = 4096) -> dict:
    """Formula check of the cost that persists after a long request has joined the decode batch (rev1 draft v3, NOT a label).  recs_* = {boot: [r_boot records of one (path, b, L)]}.
    Measured: (extra step ms at L_big) - (extra step ms at L_small), same boot and same b (the cuda-graph padding for b+1 and the 2s state term cancel), and the same in relative terms.
    Predicted: analytic_terms memory-bound extra traffic per step of one joined request, (2s + k*c)/BW (xl_spec.join_extra_ms_pred), difference = k*(L_big - L_small)/BW.
    Residual = measured - predicted (point and 95% interval of the measured difference)."""
    g = lambda recs, key: {bid: [r[key] for r in rs if r.get(key) is not None] for bid, rs in recs.items()}   # noqa: E731
    ms = boot_ci_diff(g(recs_big, "join_extra_ms"), g(recs_small, "join_extra_ms"))
    rel = boot_ci_diff(g(recs_big, "join"), g(recs_small, "join"))
    pred = {"extra_ms_big": L.join_extra_ms_pred(model, L_big), "extra_ms_small": L.join_extra_ms_pred(model, L_small),
            "diff_ms": L.join_extra_ms_pred(model, L_big) - L.join_extra_ms_pred(model, L_small)}
    pred["step_ms_model"] = L.step_s(model, b) * 1e3
    pred["diff_rel_model_step"] = pred["diff_ms"] / pred["step_ms_model"]
    per_len = {}
    for tag, recs in (("big", recs_big), ("small", recs_small)):
        per_len[tag] = {"extra_ms": boot_ci(list(g(recs, "join_extra_ms").values())), "rel": boot_ci(list(g(recs, "join").values()))}
    res = {"measured_diff_ms": ms, "measured_diff_rel": rel, "predicted": pred, "per_length": per_len,
           "residual_ms": (ms["point"] - pred["diff_ms"]) if ms["point"] is not None else None,
           "residual_ms_lo": (ms["lo"] - pred["diff_ms"]) if ms["lo"] is not None else None,
           "residual_ms_hi": (ms["hi"] - pred["diff_ms"]) if ms["hi"] is not None else None}
    return res


def r_label(sum_by_model: dict, token_mismatch: int = 0) -> str:
    """Registered label for one path at (L=32768, b=16) from {"nano": cell summary, "a31": cell summary} (rev1, user decision 2026-11-22).
    Input = transfer_loss_fraction (decode time lost inside the transfer window / the transfer's own duration), per event, cluster bootstrap over boots, 95% interval
    (rev0's way kept: the fold line is tested on the UPPER bound, the keep line on the LOWER bound).
      FOLD         both models: upper bound < R_FOLD_BELOW_FRAC (0.20)
      KEEP         a31 lower bound >= R_KEEP_FROM_FRAC (0.50) and Nano upper bound < R_FOLD_BELOW_FRAC
      INTERMEDIATE anything else
    A model without placebo windows, or whose sham-based minimum detectable fraction (mde_loss_fraction) exceeds R_RESOLVE_MAX_FRAC (0.10), makes the label UNRESOLVED.
    audit B1: `token_mismatch` = number of Nano long requests of the judging cell (this path) whose output hash disagreed across boots in the FIRST 16 tokens (token_cross_check, rev1 v7; a difference only after token 16 is not counted): >= 1 -> UNRESOLVED.  audit M1/m4: the end-at-t_c variant and the per-boot values are in label_detail, not label inputs.
    Lost decode ms and the window-mean increase are in the cell summaries and in label_detail; they are not label inputs."""
    if token_mismatch:
        return f"UNRESOLVED_token_mismatch_(nano_events={token_mismatch})"
    pts = {}
    for m, s in sum_by_model.items():
        f, d = s.get("transfer_loss_fraction"), s.get("mde_loss_fraction")
        if not f or f["point"] is None or d is None or d > L.R_RESOLVE_MAX_FRAC:
            return "UNRESOLVED_not_foldable_(placebo_missing_or_MDE_above_limit)"
        pts[m] = f
    if len(pts) < 2:
        return "NOT_ADJUDICATED_missing_cell"
    if all(f["hi"] < L.R_FOLD_BELOW_FRAC for f in pts.values()):
        return "FOLD"
    if pts["a31"]["lo"] >= L.R_KEEP_FROM_FRAC and pts["nano"]["hi"] < L.R_FOLD_BELOW_FRAC:
        return "KEEP"
    return "INTERMEDIATE_neither_rule"


def r_label_detail(sum_by_model: dict) -> dict:
    """Descriptive values printed next to the R label (never label inputs): lost fraction (point, 95%), lost ms, window-mean increase, mde, arrival stall."""
    out = {}
    for m, s in sum_by_model.items():
        out[m] = {"loss_fraction": s.get("transfer_loss_fraction"), "loss_ms": s.get("transfer_loss_ms"), "window_rel_increase": s.get("transfer_window_rel_increase"),
                  "mde_loss_fraction": s.get("mde_loss_fraction"), "mde_loss_ms": s.get("mde_loss_ms"),
                  "arrival_max_gap_ms_median": s.get("arrival_max_gap_ms_median"), "arrival_token_loss_ms_median": s.get("arrival_token_loss_ms_median"),
                  # audit M1: label input is the padded-window value, which cannot tell the transfer window from the first decode step of the joined long request and
                  # can only be inflated by it (conservative toward fold); the variant with the end pinned to t_c is next to it.  audit m4: per-boot values.
                  "loss_fraction_end_at_tc": s.get("transfer_loss_fraction_end_at_tc"), "loss_ms_end_at_tc": s.get("transfer_loss_ms_end_at_tc"),
                  "window_past_tc_ms_median": s.get("window_past_tc_ms_median"), "loss_fraction_by_boot": s.get("loss_fraction_by_boot"),
                  "loss_fraction_end_at_tc_by_boot": s.get("loss_fraction_end_at_tc_by_boot"), "token_mismatch_events": s.get("token_mismatch_events")}
    return out


# ------------------------------------------------------------------ driver -------------------------------------------------------------
def load_boot(p: Path, meta: dict) -> dict:
    """One boot attempt directory (events.jsonl, prefill.log, decode.log, bg/) -> the structures the analysis reads."""
    ptxt = (p / "prefill.log").read_text(errors="replace") if (p / "prefill.log").exists() else ""
    dtxt = (p / "decode.log").read_text(errors="replace") if (p / "decode.log").exists() else ""
    rts, dts = parse_req_time_stats(ptxt), parse_decode_stats(dtxt)
    return {"meta": meta, "events": read_events(p), "rts": rts, "dts": dts, "n_log_lines": len(rts), "n_decode_lines": len(dts), "facts": boot_log_facts(ptxt), "dir": p}


def s_summaries(boots: dict, excluded=frozenset()) -> dict:
    """{ "model|path|L<L>|n<n>": s_cell_summary } for the S bursts of the given loaded boots (`excluded` = TOKEN_MISMATCH (boot, room) pairs, dropped)."""
    cells = s_section(boots, excluded)
    n1, p1 = {}, {}
    for (m, pth, L_, n), per_boot in cells.items():
        if n == 1:
            n1[(m, pth, L_)] = {bid: st.median([q["rt"]["latency_s"] for r in reps for q in r["reqs"] if q["rt"] and q["rt"]["latency_s"] is not None] or [float("nan")])
                                for bid, reps in per_boot.items()}
            p1[(m, pth, L_)] = {bid: solo_prefill_s(reps) for bid, reps in per_boot.items()}
    out = {}
    for (m, pth, L_, n), per_boot in sorted(cells.items()):
        out[f"{m}|{pth}|L{L_}|n{n}"] = s_cell_summary(per_boot, {k: v for k, v in n1.get((m, pth, L_), {}).items() if v == v},
                                                      {k: v for k, v in p1.get((m, pth, L_), {}).items() if v is not None})
    return out


def analyze(raw: Path) -> dict:
    raw = Path(raw)
    plan = json.loads((raw / "plan.json").read_text())["plan"]
    gate = json.loads((raw / "gate.json").read_text()) if (raw / "gate.json").exists() else {}
    invalid = set(gate.get("invalid_paths") or [])
    boots, rboot, skipped = {}, {}, []
    for b in plan["boots"]:
        p = last_ok_attempt(raw / "boots", b["boot_id"])
        if p is None:
            skipped.append({"boot_id": b["boot_id"], "reason": "no OK attempt"})
            continue
        if b["model"] == "nano" and b["path"] in invalid:
            skipped.append({"boot_id": b["boot_id"], "reason": f"gate INVALID path {b['path']}"})
            continue
        lb = load_boot(p, b)
        boots[b["boot_id"]] = lb
    tc = token_cross_check(boots)
    for bid, lb in boots.items():
        rboot[bid] = r_boot(lb["events"], read_bg(lb["dir"]), lb["rts"], tc["excluded"], bid)
    res = {"plan_sha": L.sha(plan), "skipped_boots": skipped, "per_request_log_lines": {k: v["n_log_lines"] for k, v in boots.items()},
           "decode_log_lines": {k: v["n_decode_lines"] for k, v in boots.items()},
           "boot_facts": {k: v["facts"] for k, v in boots.items()},
           "max_prefill_tokens_mismatch": sorted(k for k, v in boots.items() if v["facts"]["max_prefill_tokens"] != L.MAX_PREFILL_TOKENS),
           "S": {}, "R": {}, "JOIN_CHECK": {}, "labels": {}}
    res["token_check"] = token_mismatch_report(tc)
    res["S"] = s_summaries(boots, tc["excluded"])
    res["S_token_descriptive"] = s_token_descriptive(boots)
    res["S_descriptive"] = {}
    rc = {}
    for bid, recs in rboot.items():
        m = boots[bid]["meta"]
        for r in recs:
            rc.setdefault((m["model"], m["path"], r["b"], r["L"]), {}).setdefault(bid, []).append(r)
    for (m, pth, b, L_), per_boot in sorted(rc.items()):
        b0 = {bid: st.median([r["xfer_ms"] for r in rc.get((m, pth, 0, L_), {}).get(bid, []) if r.get("xfer_ms") is not None] or [float("nan")]) for bid in per_boot}
        res["R"][f"{m}|{pth}|b{b}|L{L_}"] = r_cell_summary(per_boot, {k: v for k, v in b0.items() if v == v})
    for (m, pth, b, L_), per_boot in sorted(rc.items()):
        if b > 0 and L_ == max(L.R_LENGTHS) and (m, pth, b, min(L.R_LENGTHS)) in rc:
            res["JOIN_CHECK"][f"{m}|{pth}|b{b}"] = join_diff_check(m, b, per_boot, rc[(m, pth, b, min(L.R_LENGTHS))], max(L.R_LENGTHS), min(L.R_LENGTHS))
    res["label_detail"] = {}
    for pth in L.PATHS:
        if pth in invalid:
            for k in ("S", "R"):
                res["labels"][f"{k}|{pth}"] = "INVALID_gate"
            for (L_, n_) in L.S_REF_CELLS:
                res["labels"][f"S_ref{L_}x{n_}|{pth}"] = "INVALID_gate"
            continue
        def ratios_at(cell):
            out = {}
            for m in L.MODELS:
                c = res["S"].get(f"{m}|{pth}|L{cell[0]}|n{cell[1]}")
                out[m] = c["ratio_mean_over_boots"] if c else None
            return out

        def blocked_at(cell):
            return [m for m in L.MODELS if (res["S"].get(f"{m}|{pth}|L{cell[0]}|n{cell[1]}") or {}).get("rounding_blocks_label")]
        def tokmm_S(cell):                                               # Nano requests with disagreeing hashes in this cell on this path
            return tc["counts"]["S"].get((pth, cell[0], cell[1]), 0)
        res["labels"][f"S|{pth}"] = s_label(ratios_at(L.S_CRIT_CELL), blocked_at(L.S_CRIT_CELL), [TOKEN_CHECK_MODEL] if tokmm_S(L.S_CRIT_CELL) else [])
        res["S_descriptive"][pth] = {m: {k: (res["S"].get(f"{m}|{pth}|L{L.S_CRIT_CELL[0]}|n{L.S_CRIT_CELL[1]}") or {}).get(k)
                                              for k in ("ratio_mean_over_boots", "ratio_lo_mean_over_boots", "ratio_hi_mean_over_boots", "rep_ratio_ci",
                                                        "engine_metric_as_is_ratio_mean_over_boots", "engine_metric_over_p1_mean_over_boots")} for m in L.MODELS}
        for m in L.MODELS:
            c = res["S"].get(f"{m}|{pth}|L{L.S_CRIT_CELL[0]}|n{L.S_CRIT_CELL[1]}") or {}
            res["S_descriptive"][pth][m]["rounding_interval_crosses_line"] = crosses_line(c.get("ratio_mean_over_boots"), c.get("ratio_lo_mean_over_boots"), c.get("ratio_hi_mean_over_boots"))
        res["S_descriptive"][pth]["read_together"] = s_read_together(
            {m: res["S"].get(f"{m}|{pth}|L{L.S_CRIT_CELL[0]}|n{L.S_CRIT_CELL[1]}") for m in L.MODELS})
        res["S_descriptive"][pth]["token_mismatch_requests_judging_cell"] = {TOKEN_CHECK_MODEL: tokmm_S(L.S_CRIT_CELL)}
        res["S_descriptive"][pth]["structural_hold"] = s_structural_hold(res["S"], pth, res["labels"][f"S|{pth}"])
        for m in L.MODELS:                                               # audit m3 (confirmation delay below -40 ms: the two logs disagree) and m4 (per-boot values)
            c = res["S"].get(f"{m}|{pth}|L{L.S_CRIT_CELL[0]}|n{L.S_CRIT_CELL[1]}") or {}
            res["S_descriptive"][pth][m]["confirm_delay_negative_below_-40ms"] = sum(v["confirm_delay_negative"] for v in (c.get("boots") or {}).values())
            res["S_descriptive"][pth][m]["ratio_by_boot"] = {bid: v.get("ratio") for bid, v in (c.get("boots") or {}).items()}
        for (L_, n_) in L.S_REF_CELLS:                                   # reference labels (not the registered cell)
            res["labels"][f"S_ref{L_}x{n_}|{pth}"] = s_label(ratios_at((L_, n_)), blocked_at((L_, n_)), [TOKEN_CHECK_MODEL] if tokmm_S((L_, n_)) else [])
        cell = {m: res["R"].get(f"{m}|{pth}|b{max(L.B_LIST)}|L{max(L.R_LENGTHS)}") for m in L.MODELS}
        r_tokmm = tc["counts"]["R"].get((pth, max(L.B_LIST), max(L.R_LENGTHS)), 0)
        res["labels"][f"R|{pth}"] = r_label(cell, r_tokmm) if all(cell.values()) else "NOT_ADJUDICATED_missing_cell"
        if all(cell.values()):
            res["label_detail"][f"R|{pth}"] = r_label_detail(cell)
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
