#!/usr/bin/env python3
"""Registered analysis of the KV 전달 시간 (부하) Job (PREREG_XFER_LOAD rev0, NOT SEALED).  `xl_analyze.py RAW_DIR [--out JSON]`.

Descriptive + the registered labels only (no new rules after the data).  Pure functions are unit-tested on synthetic input.
Sections
  S  per (model, path, L, n): per-request transfer time incl. queue wait (prefill log line), prefill time, ratio, inferred wait; label at (L=32768, n=8).
  R  per (model, path, b, L): (i) transfer time vs the same boot's b=0, (ii) background token spacing in the transfer window vs quiet-interval windows,
     (iii) spacing after the long request joined the decode batch; sham (placebo) spread -> minimum detectable increase; label at (L=32768, b=16).
Window / token-curve rules: see PREREG sec 7.  Background token curve = piecewise-linear interpolation of (chunk time, cumulative tokens).
"""
from __future__ import annotations

import argparse
import bisect
import gzip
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
        out[int(g["room"])] = {"input_len": int(g["inp"]), "bootstrap_queue_s": bq, "queue_s": q, "forward_s": f, "start_s": float(g["start"]),
                               "speed_gb_s": sp, "total_mb": mb, "retries": int(g["r"]), "latency_s": lat, "completion_s": comp,
                               "prefill_s": (f - lat) if lat is not None else None,
                               "queue_entry_s": (comp - lat) if lat is not None else None}
    return out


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


# ------------------------------------------------------------------ section S ----------------------------------------------------------
def s_section(boots: dict) -> dict:
    """boots: {boot_id: {"meta": {model, path, block}, "events": [...], "rts": {room: ...}}} -> {(model,path,L,n): per-boot lists}."""
    cells = {}
    for bid, b in boots.items():
        m = b["meta"]
        for ev in b["events"]:
            if ev.get("kind") != "S_rep" or ev.get("phase") != "meas":
                continue
            reqs = []
            for r in ev["requests"]:
                rt = b["rts"].get(r.get("room"))
                reqs.append({"i": r["i"], "room": r.get("room"), "rt": rt, "client_pf_s": r.get("prefill_resp_s")})
            n_log = sum(1 for r in reqs if r["rt"] and r["rt"]["latency_s"] is not None)
            agg_mean_ms = (ev["kv_xfer_ms"] / ev["kv_xfer_count"]) if ev.get("kv_xfer_count") else None
            log_mean_ms = (1e3 * sum(r["rt"]["latency_s"] for r in reqs if r["rt"] and r["rt"]["latency_s"] is not None) / n_log) if n_log else None
            key = (m["model"], m["path"], ev["L"], ev["n"])
            c = cells.setdefault(key, {})
            c.setdefault(bid, []).append({"rep": ev["rep"], "reqs": reqs, "agg_mean_ms": agg_mean_ms, "log_mean_ms": log_mean_ms,
                                          "agg_count": ev.get("kv_xfer_count"), "n_log": n_log, "n": ev["n"],
                                          "buckets": ev.get("xfer_buckets")})
    return cells


def s_cell_summary(per_boot: dict, n1_by_boot: dict, n1pf_by_boot: dict | None = None) -> dict:
    """per_boot {boot: [rep dicts]}; n1_by_boot {boot: median latency_s of the n=1 cell of the same (model, path, L) in that boot}; n1pf_by_boot: the same for prefill_s.
    Label input (rev0 rule kept): ratio_mean = mean(latency incl. queue wait) / mean(prefill_s) over ALL requests of the boot's cell (ratio of means), then the mean over boots.
    prefill_s of a request = ITS OWN log line's forward_duration minus its transfer time (xl_analyze.parse_req_time_stats): the forward time of the prefill batch it ran in,
    so requests batched together share it (k x single-request prefill for k batched requests).  Descriptive next to it: ratio_solo_prefill (same numerator, denominator =
    the same boot's n=1 prefill median) and rep_ratio_ci (95% cluster bootstrap of the per-rep ratios, resampling reps within boots)."""
    out = {"boots": {}}
    all_ratio, all_solo, rep_groups = [], [], []
    for bid, reps in per_boot.items():
        lat, pf, wait, mism = [], [], [], []
        rep_ratios = []
        for r in reps:
            rl = [q["rt"]["latency_s"] for q in r["reqs"] if q["rt"] and q["rt"]["latency_s"] is not None]
            rp = [q["rt"]["prefill_s"] for q in r["reqs"] if q["rt"] and q["rt"]["prefill_s"] is not None]
            if rl and rp:
                rep_ratios.append((sum(rl) / len(rl)) / (sum(rp) / len(rp)))
            for q in r["reqs"]:
                rt = q["rt"]
                if rt and rt["latency_s"] is not None:
                    lat.append(rt["latency_s"])
                    if rt["prefill_s"] is not None:
                        pf.append(rt["prefill_s"])
                    if n1_by_boot.get(bid):
                        wait.append(rt["latency_s"] - n1_by_boot[bid])
            if r["agg_mean_ms"] and r["log_mean_ms"]:
                mism.append(abs(r["log_mean_ms"] / r["agg_mean_ms"] - 1))
        have = len(lat)
        want = sum(r["n"] for r in reps)
        ratio = (sum(lat) / len(lat)) / (sum(pf) / len(pf)) if lat and pf else None
        out["boots"][bid] = {"n_requests": want, "n_with_log": have, "latency_s": _q(lat), "prefill_s": _q(pf), "ratio_mean": ratio,
                             "inferred_wait_s": _q(wait), "log_vs_metric_max_rel_diff": max(mism) if mism else None}
        if ratio is not None:
            all_ratio.append(ratio)
            solo = (n1pf_by_boot or {}).get(bid)
            out["boots"][bid]["ratio_solo_prefill"] = (sum(lat) / len(lat)) / solo if solo else None
            if solo:
                all_solo.append(out["boots"][bid]["ratio_solo_prefill"])
        out["boots"][bid]["rep_ratios"] = rep_ratios
        rep_groups.append(rep_ratios)
    meds = [v["latency_s"]["median"] for v in out["boots"].values() if v["latency_s"]]
    out["boot_disagree"] = (max(meds) / min(meds) - 1) > L.BOOT_DISAGREE_FRAC if len(meds) >= 2 and min(meds) > 0 else None
    out["ratio_mean_over_boots"] = sum(all_ratio) / len(all_ratio) if all_ratio else None
    out["ratio_solo_prefill_mean_over_boots"] = sum(all_solo) / len(all_solo) if all_solo else None
    out["rep_ratio_ci"] = boot_ci(rep_groups)
    return out


def _q(v: list):
    if not v:
        return None
    s = sorted(v)
    pick = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return {"n": len(s), "median": st.median(s), "mean": sum(s) / len(s), "p90": pick(0.9), "max": s[-1], "min": s[0]}


def s_label(ratio_by_model: dict) -> str:
    """Registered label at (L=32768, n=8).  ratio_by_model {"nano": r, "a31": r} (mean transfer incl. wait / mean prefill)."""
    n, a = ratio_by_model.get("nano"), ratio_by_model.get("a31")
    if n is None or a is None:
        return "NOT_ADJUDICATED_missing_cell"
    if n < L.S_FOLD_BELOW and a < L.S_FOLD_BELOW:
        return "FOLD"
    if a >= L.S_KEEP_FROM and n < L.S_FOLD_BELOW:
        return "KEEP"
    return "INTERMEDIATE_neither_rule"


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
    out = {"transfer": None, "join": None, "placebo_transfer": [], "placebo_join": [], "arrival_token_loss_ms": None, "arrival_max_gap_ms": None}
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
        wj = w["t_dec_end"] - w["t_dec_first"]
        out["w_join"] = wj
        for (a, b_) in sham_windows(q_lo, q_hi, wj, L.SHAM_PER_EVENT):
            ss = window_step(curves, a, b_)
            if ss:
                out["placebo_join"].append(ss / bf(a, b_) - 1)
    return out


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


def r_boot(events: list, bg: dict, rts: dict) -> list:
    """Per-event records of one boot: [{b, L, k, epoch, xfer_ms, source, transfer, join, placebo_*}]."""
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
        for e in evs:
            w = r_event_windows(e, rts.get(e["room"]))
            q_lo = (prev_end + L.QUIET_LEAD_S) if prev_end is not None else None
            if q_lo is not None:
                quiet.append((q_lo, w["t_send"] - L.SHAM_SPAN_S[1]))
            pre.append((e, w, q_lo))
            prev_end = w["t_dec_end"] if w["t_dec_end"] else prev_end
        base_all = quiet_fit(curves, quiet) if (curves and quiet) else None
        q_of = {id(p[0]): (p[2], p[1]["t_send"] - L.SHAM_SPAN_S[1]) for p in pre if p[2] is not None}
        for i, (e, w, q_lo) in enumerate(pre):
            # leave-one-quiet-out (rev1): the baseline used for an event and for its own sham windows is fitted WITHOUT that event's quiet interval
            # (otherwise the sham windows are in-sample for the fit and their spread is understated); one interval -> the all-epoch fit
            own = q_of.get(id(e))
            others = [q for q in quiet if q != own]
            base = (quiet_fit(curves, others) if (curves and others and own is not None) else None) or base_all
            rec = {"b": b, "L": e["L"], "k": e["k"], "epoch": ep, "arrival_token_loss_ms": None, "arrival_max_gap_ms": None, "xfer_ms": e["kv_xfer_ms"] if e.get("kv_xfer_count") == 1 else None,
                   "window_source": w["source"], "error": e.get("error"), "bg_alive_both": e.get("bg_alive_before") and e.get("bg_alive_after")}
            if b > 0 and curves and base and q_lo is not None and not e.get("error") and rec["bg_alive_both"]:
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
    plms = [x for recs in per_boot_recs.values() for r in recs for x in r.get("placebo_loss_ms", [])]
    sdms = st.pstdev(plms) if len(plms) >= 5 else None
    tms = [r["transfer_ms_window"] for recs in per_boot_recs.values() for r in recs if r.get("transfer_ms_window")]
    mde_ms = mde(sdms, loss["n_events"])
    arr = [r["arrival_token_loss_ms"] for recs in per_boot_recs.values() for r in recs if r.get("arrival_token_loss_ms") is not None]
    arg = [r["arrival_max_gap_ms"] for recs in per_boot_recs.values() for r in recs if r.get("arrival_max_gap_ms") is not None]
    return {"transfer_loss_ms": loss, "transfer_loss_fraction": lossf, "placebo_loss_ms_sd": sdms, "mde_loss_ms": mde_ms,
            "mde_loss_fraction": (mde_ms / st.median(tms)) if (mde_ms is not None and tms) else None,
            "arrival_token_loss_ms_median": st.median(arr) if arr else None, "arrival_max_gap_ms_median": st.median(arg) if arg else None, "arrival_n": len(arr), "transfer_window_rel_increase": tr, "join_window_rel_increase": jn, "placebo_n": len(plc), "placebo_sd": sd, "mde_transfer": mde(sd, n_tr),
            "placebo_join_n": len(plj), "placebo_join_sd": sdj, "mde_join": mde(sdj, jn["n_events"]), "xfer": xf,
            "window_sources": sorted({r["window_source"] for recs in per_boot_recs.values() for r in recs})}


def r_label(sum_by_model: dict) -> str:
    """Registered label for one path at (L=32768, b=16) from {"nano": cell summary, "a31": cell summary} (rev1, user decision 2026-11-22).
    Input = transfer_loss_fraction (decode time lost inside the transfer window / the transfer's own duration), per event, cluster bootstrap over boots, 95% interval
    (rev0's way kept: the fold line is tested on the UPPER bound, the keep line on the LOWER bound).
      FOLD         both models: upper bound < R_FOLD_BELOW_FRAC (0.20)
      KEEP         a31 lower bound >= R_KEEP_FROM_FRAC (0.50) and Nano upper bound < R_FOLD_BELOW_FRAC
      INTERMEDIATE anything else
    A model without placebo windows, or whose sham-based minimum detectable fraction (mde_loss_fraction) exceeds R_RESOLVE_MAX_FRAC (0.10), makes the label UNRESOLVED.
    Lost decode ms and the window-mean increase are in the cell summaries and in label_detail; they are not label inputs."""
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
                  "arrival_max_gap_ms_median": s.get("arrival_max_gap_ms_median"), "arrival_token_loss_ms_median": s.get("arrival_token_loss_ms_median")}
    return out


# ------------------------------------------------------------------ driver -------------------------------------------------------------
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
        log = (p / "prefill.log").read_text(errors="replace") if (p / "prefill.log").exists() else ""
        rts = parse_req_time_stats(log)
        ev = read_events(p)
        boots[b["boot_id"]] = {"meta": b, "events": ev, "rts": rts, "n_log_lines": len(rts)}
        rboot[b["boot_id"]] = r_boot(ev, read_bg(p), rts)
    res = {"plan_sha": L.sha(plan), "skipped_boots": skipped, "per_request_log_lines": {k: v["n_log_lines"] for k, v in boots.items()},
           "S": {}, "R": {}, "labels": {}}
    cells = s_section(boots)
    n1, n1pf = {}, {}
    for (m, pth, L_, n), per_boot in cells.items():
        if n == 1:
            n1[(m, pth, L_)] = {bid: st.median([q["rt"]["latency_s"] for r in reps for q in r["reqs"] if q["rt"] and q["rt"]["latency_s"] is not None] or [float("nan")])
                                for bid, reps in per_boot.items()}
            n1pf[(m, pth, L_)] = {bid: st.median([q["rt"]["prefill_s"] for r in reps for q in r["reqs"] if q["rt"] and q["rt"]["prefill_s"] is not None] or [float("nan")])
                                  for bid, reps in per_boot.items()}
    for (m, pth, L_, n), per_boot in sorted(cells.items()):
        res["S"][f"{m}|{pth}|L{L_}|n{n}"] = s_cell_summary(per_boot, {k: v for k, v in n1.get((m, pth, L_), {}).items() if v == v},
                                                          {k: v for k, v in n1pf.get((m, pth, L_), {}).items() if v == v})
    rc = {}
    for bid, recs in rboot.items():
        m = boots[bid]["meta"]
        for r in recs:
            rc.setdefault((m["model"], m["path"], r["b"], r["L"]), {}).setdefault(bid, []).append(r)
    for (m, pth, b, L_), per_boot in sorted(rc.items()):
        b0 = {bid: st.median([r["xfer_ms"] for r in rc.get((m, pth, 0, L_), {}).get(bid, []) if r.get("xfer_ms") is not None] or [float("nan")]) for bid in per_boot}
        res["R"][f"{m}|{pth}|b{b}|L{L_}"] = r_cell_summary(per_boot, {k: v for k, v in b0.items() if v == v})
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
        res["labels"][f"S|{pth}"] = s_label(ratios_at(L.S_CRIT_CELL))
        res["label_detail"][f"S|{pth}"] = {m: {k: (res["S"].get(f"{m}|{pth}|L{L.S_CRIT_CELL[0]}|n{L.S_CRIT_CELL[1]}") or {}).get(k)
                                              for k in ("ratio_mean_over_boots", "ratio_solo_prefill_mean_over_boots", "rep_ratio_ci")} for m in L.MODELS}
        for (L_, n_) in L.S_REF_CELLS:                                   # reference labels (not the registered cell)
            res["labels"][f"S_ref{L_}x{n_}|{pth}"] = s_label(ratios_at((L_, n_)))
        cell = {m: res["R"].get(f"{m}|{pth}|b16|L32768") for m in L.MODELS}
        res["labels"][f"R|{pth}"] = r_label(cell) if all(cell.values()) else "NOT_ADJUDICATED_missing_cell"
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
