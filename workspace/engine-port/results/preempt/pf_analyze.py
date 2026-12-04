#!/usr/bin/env python3
"""Analysis of the preemption-frequency + retraction-cost Job raw directory (PREREG rev1 sec 4, 5, 7; audit r1 applied 2026-12-03).  CPU only.

  pf_analyze.py RAW [--out ANALYSIS.json] [--transfer ANALYSIS_REGISTERED_LOCAL.json]

Numbers only: per-cell counts and fractions (client meta_info.total_retractions, server /metrics counters, server log strings), admission wait, TTFT / token ITL
percentiles, auxiliary-SLO share, retraction re-computation gaps and the ITL of the other requests inside them, the sec 5 label as a function of integer counts.
The label function is pf_rules.frequency_label; this module only feeds it.  No claim text is produced here (result-analyst reads this output).
Event windows: the server log (wall-clock UTC stamps) is mapped onto the client clock through the (perf_ns, wall_s) pair stored with every cell / pass.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import pf_spec as S  # noqa: E402
import pf_rules as R  # noqa: E402
import pf_logparse as LP  # noqa: E402
import xt_spec as XS  # noqa: E402

MATCH_MIN_RATIO = 2.0                                  # PROPOSED: a re-computation gap is at least this multiple of the request's own median token interval (ordinary gaps near a log stamp are not windows)
MATCH_TOL_S = 1.0                                      # an event stamp may precede the last pre-retraction token by this much (clock pair + log stamp resolution)
NULL_SEED = 20261204
NULL_WINDOWS_PER_EVENT = 3
PCT = (50, 95, 99)


def read_jsonl_gz(path) -> list:
    with gzip.open(path, "rt") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


# ---------------------------------------------------------------- per-request series ------------------------------------------------------
def chunk_times(rec) -> list:
    """[(t_s relative to the send, n)] from chunks_ms; a chunk without a count (-1) advances the count by one."""
    out, n = [], 0
    for ms, c in rec.get("chunks_ms") or []:
        n = c if c is not None and c >= 0 else n + 1
        out.append((ms / 1000.0, n))
    return out


def itl_values(rec) -> list:
    """Per-token inter-token intervals (s): the gap between consecutive chunks spread evenly over the tokens the later chunk carried."""
    ch = chunk_times(rec)
    out = []
    for (t0, n0), (t1, n1) in zip(ch, ch[1:]):
        d = n1 - n0
        if d > 0:
            out.extend([(t1 - t0) / d] * d)
    return out


def ttft_s(rec):
    if rec.get("t_first_ns") is None or rec.get("t_send_ns") is None:
        return None
    return (rec["t_first_ns"] - rec["t_send_ns"]) / 1e9


def abs_chunks_ns(rec) -> list:
    """[(t_ns absolute, n)] in the client perf clock."""
    return [(rec["t_send_ns"] + int(round(t * 1e9)), n) for t, n in chunk_times(rec)]


def pctl(vals, qs=PCT) -> dict:
    return {f"p{q}": R.percentile(vals, q) for q in qs} | {"n": len(vals)}


# ---------------------------------------------------------------- retraction gaps ---------------------------------------------------------
def wall_to_ns(wr: dict, wall_s: float) -> int:
    return int(wr["perf_ns"] + (wall_s - wr["wall_s"]) * 1e9)


def match_retraction_gaps(records: list, event_times_wall: list, wr: dict, tol_s: float = MATCH_TOL_S) -> list:
    """Windows of re-computation: for every request with total_retractions = k >= 1, the k longest gaps between consecutive stream chunks that contain a log event time
    (event stamp in [gap start - tol, gap end]) and are at least MATCH_MIN_RATIO x the request's median token interval.  Retractions without such a gap stay unmatched
    (n_unmatched in the pass analysis = total_retractions - windows).  Gap = last token before the retraction -> first token after re-admission (includes waiting for the next forward;
    the draft's "회수 시각부터 재입장 뒤 첫 토큰까지" with the retraction instant bounded by the log stamp).
    -> [{request_id, a_ns, b_ns, gap_s, event_ns, n_events_in}] sorted by event time."""
    ev = sorted(wall_to_ns(wr, t) for t in event_times_wall)
    tol = int(tol_s * 1e9)
    out = []
    for rec in records:
        k = rec.get("total_retractions") or 0
        if k < 1 or rec.get("t_send_ns") is None:
            continue
        ch = abs_chunks_ns(rec)
        med = R.median(itl_values(rec)) or 0.0
        cand = []
        for (a, _), (b, _) in zip(ch, ch[1:]):
            if (b - a) / 1e9 < MATCH_MIN_RATIO * med:
                continue
            inside = [e for e in ev if a - tol <= e <= b]
            if inside:
                cand.append({"request_id": rec["request_id"], "a_ns": a, "b_ns": b, "gap_s": (b - a) / 1e9, "event_ns": min(max(inside[0], a), b), "n_events_in": len(inside)})
        cand.sort(key=lambda c: -c["gap_s"])
        out.extend(cand[:k])
    out.sort(key=lambda c: c["event_ns"])
    return out


def other_itl_in(records: list, exclude_ids: set, t0_ns: int, t1_ns: int) -> list:
    """Per-token intervals (s) of requests in `records` whose chunk interval ends inside (t0, t1] and which are not in `exclude_ids`."""
    out = []
    for rec in records:
        if rec["request_id"] in exclude_ids or rec.get("t_send_ns") is None:
            continue
        ch = abs_chunks_ns(rec)
        for (a, na), (b, nb) in zip(ch, ch[1:]):
            if t0_ns < b <= t1_ns and nb > na:
                out.extend([(b - a) / 1e9 / (nb - na)] * (nb - na))
    return out


def side_effect(windows: list, records: list, event_wall_times: list, wr: dict, span_ns: tuple, seed: int = NULL_SEED) -> dict:
    """ITL of the other (not retracted) requests inside the retraction windows vs inside null windows of the same lengths placed at random times of the same cell
    where no event lies within the window +- 1 s.  Difference of medians / p95s is the descriptive quantity (PREREG sec 4, last-but-one row)."""
    ev = sorted(wall_to_ns(wr, t) for t in event_wall_times)
    ret_ids = {r["request_id"] for r in records if (r.get("total_retractions") or 0) >= 1}
    win_vals, null_vals, n_null = [], [], 0
    rng = random.Random(seed)
    lo, hi = span_ns
    pad = int(MATCH_TOL_S * 1e9)
    for w in windows:
        a, b = w["event_ns"], w["b_ns"]
        win_vals.extend(other_itl_in(records, ret_ids, a, b))
        dur = b - a
        if dur <= 0 or hi - lo <= dur:
            continue
        got = 0
        for _ in range(NULL_WINDOWS_PER_EVENT * 20):
            s0 = rng.randrange(lo, hi - dur)
            if any(s0 - pad <= e <= s0 + dur + pad for e in ev):
                continue
            null_vals.extend(other_itl_in(records, ret_ids, s0, s0 + dur))
            n_null += 1
            got += 1
            if got >= NULL_WINDOWS_PER_EVENT:
                break
    d = {"n_windows": len(windows), "n_null_windows": n_null, "window": pctl(win_vals), "null": pctl(null_vals)}
    for q in ("p50", "p95"):
        a_, b_ = d["window"].get(q), d["null"].get(q)
        d[f"diff_{q}_s"] = (a_ - b_) if a_ is not None and b_ is not None else None
    return d


def prefill_extend_tokens(stats_rows: list, wr: dict, a_ns: int, b_ns: int) -> dict:
    """Prefill-batch lines inside [a, b]: the extend (new) tokens the server prefilled while the retracted request re-entered (sum and list; the lines are not
    attributed to a request -- the batch can also hold other requests' chunks)."""
    t0, t1 = wr["wall_s"] + (a_ns - wr["perf_ns"]) / 1e9, wr["wall_s"] + (b_ns - wr["perf_ns"]) / 1e9
    rows = [r for r in stats_rows if r["kind"] == "prefill" and t0 <= r["t"] <= t1 and r["new_token"] is not None]
    return {"n_batches": len(rows), "new_tokens": sum(r["new_token"] for r in rows), "cached_tokens": sum((r["cached_token"] or 0) for r in rows),
            "per_batch": [r["new_token"] for r in rows][:64]}


# ---------------------------------------------------------------- cells (frequency / ladder) ---------------------------------------------
def load_cell(cdir) -> tuple:
    cdir = Path(cdir)
    return json.loads((cdir / "cell.json").read_text()), read_jsonl_gz(cdir / "requests.jsonl.gz")


def idle_calibration(bdir) -> dict:
    """{idle_ttft: {L: median s}, idle_step_s: median per-token interval} from idle.json of a boot (None when absent)."""
    p = Path(bdir) / "idle.json"
    if not p.exists():
        return {"idle_ttft": {}, "idle_step_s": None}
    d = json.loads(p.read_text())
    tt = {int(L): R.median(v["ttft_s"]) for L, v in d.items() if v["ttft_s"]}
    steps = [x for v in d.values() for x in v["step_s"]]
    return {"idle_ttft": tt, "idle_step_s": R.median(steps)}


def cell_summary(meta: dict, records: list, log_text: str, idle: dict | None = None) -> dict:
    """One cell (or ladder rung): counts, fractions, admission wait, latency, log events inside the load window."""
    sent = [r for r in records if r.get("t_send_ns") is not None]
    t0w = meta["t_load_start_wall"]
    t1w = t0w + meta["cell_s"] + meta["drain_s"] + 5.0
    # capsep audit r1 B1: replay returns as soon as every request ended (it does not wait out the drain) and the next cell starts ~3 s later, so the fixed window above
    # reached into the NEXT cell's load (Job 3: 26 % of one 0.6-cell window).  The window ends at the post-cell /metrics scrape when that came first.
    w1_scr = (meta.get("metrics1") or {}).get("wall_s")
    if w1_scr is not None:
        t1w = min(t1w, w1_scr)
    st = LP.parse_stats(log_text)
    rows = [r for r in st["rows"] if t0w <= r["t"] < t1w]
    ev = LP.parse_retract_log(log_text)
    ev_t = [t for t in ev["event_times"] if t0w <= t < t1w]
    lines_in = [e for e in ev["events"] if e["t"] is not None and t0w <= e["t"] < t1w]
    cnt = {k: sum(1 for e in lines_in if (k == LP.STR_POOL_FULL and e["pool_full"]) or (k == LP.STR_RETRACTED and e["kind"] == "retract")
                  or (k == LP.STR_TESTING and e["testing"]) or (k == LP.STR_ABORT_LAST and e["kind"] == "aborted_last")) for k in ev["counts"]}
    uni = LP.parse_req_time_stats(log_text)
    logged = [uni[r["rid"]] for r in sent if r["rid"] in uni]
    waits = [u["queue_s"] for u in logged if not u["retracted"]]          # M5: a negative queue_duration marks a retracted request, not an admission wait
    retr = [(r.get("total_retractions") or 0) for r in sent]
    m0, m1 = meta["metrics0"]["metrics"], meta["metrics1"]["metrics"]
    # B1: the retraction counters are lazy (absent before the first retraction): absent = 0 when the scrape itself is good (an always-on metric present, no scrape error)
    have_m = LP.scrape_ok(m0) and LP.scrape_ok(m1) and not meta["metrics0"].get("error") and not meta["metrics1"].get("error")
    md = LP.retract_delta(m0, m1) if have_m else {}
    w0, w1 = meta["metrics0"].get("wall_s", t0w), meta["metrics1"].get("wall_s", t1w)
    log_ret = LP.retract_lines_in(ev["events"], w0, w1)
    metric_ev = int(round(md.get(LP.METRIC_RETRACTED_REQS, 0.0))) if have_m else None
    log_mismatch = bool(have_m and ((metric_ev == 0) != (log_ret["lines"] == 0)))
    # M1: bounds of the retracted-request count: lower = distinct requests the client saw retracted; upper adds every metric event the client did not see (a request retracted
    # and then aborted before re-admission has no total_retractions: tokenizer_manager.py:2173-2213)
    client_distinct, client_events = sum(1 for x in retr if x >= 1), sum(retr)
    # audit r2 MINOR: unseen retracted requests are bounded by the sent requests that did not complete normally (repeat retractions of one unseen request do not inflate it)
    unseen = min(max(0, metric_ev - client_events), max(0, len(sent) - sum(1 for r in sent if not r.get("error") and not r.get("aborted_at_drain") and r.get("finish") in ("length", "stop")))) if have_m else 0
    in_tok = sum(r["input_len"] for r in sent)
    ttft = [t for t in (ttft_s(r) for r in sent) if t is not None]
    itl_all, itl_p95_req = [], {}
    for r in sent:
        v = itl_values(r)
        itl_all.extend(v)
        if v:
            itl_p95_req[r["request_id"]] = R.percentile(v, 95)
    done = [r for r in sent if not r.get("error") and not r.get("aborted_at_drain") and r.get("finish") in ("length", "stop")]
    aux = None
    if idle and idle.get("idle_ttft") and idle.get("idle_step_s"):
        ok = sum(1 for r in sent if R.aux_slo_ok(ttft_s(r), itl_p95_req.get(r["request_id"]), r["input_len"], idle["idle_ttft"], idle["idle_step_s"]) and r in done)
        aux = {"ok": ok, "of": len(sent), "share": ok / len(sent) if sent else None, "rule": f"TTFT<={S.AUX_TTFT_MULT}x idle(L), ITL p95<={S.AUX_ITL_MULT}x idle step; judged only on completed requests"}
    end_ns = max([r["t_end_ns"] for r in sent if r.get("t_end_ns")], default=None)
    sbl = R.short_behind_long([{"input_len": r["input_len"], "t_sent": r["t_send_ns"] / 1e9,
                                "t_first": (r["t_first_ns"] / 1e9 if r.get("t_first_ns") else None)} for r in sent])
    sbl.pop("ttft_s", None)
    return {"cell_id": meta["cell_id"], "boot_id": meta["boot_id"], "config": meta["config"], "seed": meta["seed"], "frac": meta["frac"], "rate": meta["rate"],
            "realized_rate": meta["realized_rate"], "trace_hash": meta["trace_hash"], "excluded": meta["excluded"],
            "n_requests": meta["n_requests"], "n_sent": len(sent), "n_done": len(done), "n_error": sum(1 for r in sent if r.get("error") and not r.get("aborted_at_drain")),
            "n_aborted_at_drain": meta["aborted_at_drain"], "n_unobserved_retr": sum(1 for r in sent if r.get("total_retractions") is None),
            "retracted_reqs": client_distinct, "retracted_reqs_hi": min(len(sent), client_distinct + unseen), "retractions_total": client_events, "input_tokens": in_tok,
            "metrics_available": have_m, "retract_counter_present": bool(have_m and LP.METRIC_RETRACTED_REQS in m1), "metrics_delta": md,
            "flush_ok": bool((meta.get("flush") or {}).get("ok")), "flush": meta.get("flush"),
            "retract_log_crosscheck": {"metric_events": metric_ev, "log_lines": log_ret["lines"], "log_n": log_ret["n"], "mismatch": log_mismatch, "window_wall": [w0, w1]},
            "recomputed_tokens": (md[LP.METRIC_RETRACTED_IN] + md[LP.METRIC_RETRACTED_OUT]) if have_m else None,
            "server_prompt_tokens": md.get(LP.METRIC_PROMPT_TOKENS) if have_m else None,
            "client_vs_metric_retractions": {"client": client_events, "metric": md.get(LP.METRIC_RETRACTED_REQS) if have_m else None},
            "log_counts_in_window": cnt, "log_event_source": ev["event_source"], "log_n_events": len(ev_t), "log_ms_resolution": st["ms_resolution"],
            "queue": {"max": max([r["queue"] for r in rows if r["queue"] is not None], default=None),
                      "mean": R.percentile([r["queue"] for r in rows if r["queue"] is not None], 50), "n_lines": len(rows)},
            "mamba_usage": {"max": max([r["mamba_usage"] for r in rows if r["mamba_usage"] is not None], default=None),
                            "p50": R.percentile([r["mamba_usage"] for r in rows if r["mamba_usage"] is not None], 50)},
            "running": {"max": max([r["running"] for r in rows if r["running"] is not None], default=None),
                        "n_gt_low_cap": sum(1 for r in rows if r["running"] is not None and r["running"] > S.CAPSEP_LOW_CAP),
                        "n_ge_low_cap": sum(1 for r in rows if r["running"] is not None and r["running"] >= S.CAPSEP_LOW_CAP),
                        "n_lines": sum(1 for r in rows if r["running"] is not None)},
            "token_usage": {"max": max([r["token_usage"] for r in rows if r["token_usage"] is not None], default=None),
                            "p50": R.percentile([r["token_usage"] for r in rows if r["token_usage"] is not None], 50)},
            "queue_series": [[round(r["t"] - t0w, 3), r["queue"]] for r in rows if r["queue"] is not None and 0 <= r["t"] - t0w < meta["cell_s"]], "cell_s": meta["cell_s"],
            "admission_wait_s": {**pctl(waits), "n_matched": len(waits), "n_retracted_marked": sum(1 for u in logged if u["retracted"]), "n_unlogged": len(sent) - len(logged)},
            "client_wait_s": client_wait(sent, meta), "ttft_s": pctl(ttft), "itl_s": pctl(itl_all), "req_itl_p95_s": pctl(list(itl_p95_req.values())),
            "aux_slo": aux, "short_behind_long": sbl, "makespan_s": ((end_ns - meta["wall_ref"]["perf_ns"]) / 1e9 if end_ns else None),
            "throttle": throttle_flags(meta.get("smi0", {}), meta.get("smi1", {}))}


def client_wait(sent: list, meta: dict) -> dict:
    """Client-side wait indicator of the caution sentence (audit r1 M5): TTFT of EVERY sent request.  A request without a first token is censored at its last observed instant
    (end of stream, or the end of the cell + drain window) -- a lower bound, never dropped."""
    end_ns = meta["wall_ref"]["perf_ns"] + int((meta["cell_s"] + meta["drain_s"]) * 1e9)
    vals, cens = [], 0
    for r in sent:
        if r.get("t_first_ns") is not None:
            vals.append((r["t_first_ns"] - r["t_send_ns"]) / 1e9)
        else:
            cens += 1
            vals.append(max(0.0, ((r.get("t_end_ns") or end_ns) - r["t_send_ns"]) / 1e9))
    return {**pctl(vals), "n_censored": cens}


def valid_run(c: dict) -> tuple:
    """A (boot, seed) cell counts as a run of the label only with: a good /metrics scrape (always-on metric present; the retraction counters may be absent = 0), the same-window
    log agreeing with the counter on zero vs non-zero retractions (B1), a successful pre-cell /flush_cache (M4), server answered (n_done > 0), every request sent."""
    why = []
    if not c["metrics_available"]:
        why.append("metrics scrape failed or no always-on metric")
    if (c.get("retract_log_crosscheck") or {}).get("mismatch"):
        why.append("retraction counter and server log disagree on zero vs non-zero retractions")
    if c.get("flush_ok") is not True:
        why.append("pre-cell /flush_cache did not succeed")
    if c["n_done"] == 0:
        why.append("no request completed")
    if c["n_sent"] < c["n_requests"]:
        why.append("requests not sent")
    return (not why), why


def throttle_flags(*snaps) -> dict:
    """Throttle-reason bitmasks seen in the nvidia-smi rows (field clocks_throttle_reasons.active, hex).  0x1 = idle, 0x0 = none are not flags."""
    bad, power, clk = set(), [], []
    for s in snaps:
        for row in s.get("rows", []):
            f = [x.strip() for x in row.split(",")]
            if len(f) < 11:                                  # SMI_Q of pf_runner has 11 fields
                continue
            try:
                mask = int(f[-1], 16)
            except ValueError:
                continue
            if mask & ~0x1:
                bad.add(f[-1])
            power.append(f[6])
            clk.append(f[4])
    return {"throttle_masks": sorted(bad), "flagged": bool(bad), "power_draw_seen": power[:2], "sm_clock_seen": clk[:2]}


# ---------------------------------------------------------------- pooling / label ------------------------------------------------------------
def pool(summaries: list) -> dict:
    """{(config, frac): pooled counts over valid runs}.  requests = requests SENT (registered denominator); retracted = lower bound, retracted_hi = upper bound (M1)."""
    out = {}
    for c in summaries:
        ok, why = valid_run(c)
        k = (c["config"], c["frac"])
        e = out.setdefault(k, {"retracted": 0, "retracted_hi": 0, "requests": 0, "recomputed_tokens": 0, "prefill_tokens": 0, "n_runs": 0, "n_invalid": 0, "invalid_why": [], "rate": c["rate"],
                               "p95_wait_s": [], "p95_log_wait_s": [], "queue_series": [], "runs": []})
        if not ok:
            e["n_invalid"] += 1
            e["invalid_why"].append({"cell": f"{c['boot_id']}/{c['cell_id']}", "why": why})
            continue
        e["retracted"] += c["retracted_reqs"]
        e["retracted_hi"] += c.get("retracted_reqs_hi", c["retracted_reqs"])
        e["requests"] += c["n_sent"]
        e["recomputed_tokens"] += int(round(c["recomputed_tokens"]))
        e["prefill_tokens"] += c["input_tokens"]
        e["n_runs"] += 1
        w = (c.get("client_wait_s") or {}).get("p95")                     # M5: caution sentence = client TTFT basis (nothing missing)
        if w is not None:
            e["p95_wait_s"].append(w)
        wl = c["admission_wait_s"].get("p95")
        if wl is not None:
            e["p95_log_wait_s"].append(wl)
        if c.get("queue_series") is not None:
            e["queue_series"].append(([x[0] for x in c["queue_series"]], [x[1] for x in c["queue_series"]], c.get("cell_s")))
        e["runs"].append(f"{c['boot_id']}/{c['cell_id']}")
    return out


def sat12_of(pooled: dict) -> dict:
    """M3: the registered saturation rule once on the pooled waiting-count series of the valid runs of the 1.2 lambda_sat cell (Nano radix ON)."""
    e = pooled.get(("n_on", 1.2))
    if not e or not e["queue_series"]:
        return {"status": "ABSENT", "saturated": False, "n_runs": 0}
    if len(e["queue_series"]) < S.MIN_RUNS:       # audit r2 MINOR: the registered check needs >= MIN_RUNS valid runs
        return {"status": "TOO_FEW_RUNS", "saturated": False, "n_runs": len(e["queue_series"])}
    cell_s = e["queue_series"][0][2]
    return R.saturation_pooled([(t, w) for t, w, _ in e["queue_series"]], cell_s=cell_s)


def judged_label(pooled: dict) -> dict:
    cells = {f: pooled[("n_on", f)] for f in S.FRACS if ("n_on", f) in pooled}
    sat12 = sat12_of(pooled)
    lab = R.frequency_label(cells, sat12=sat12)
    surge = R.admission_surge({f: R.median(pooled[("n_on", f)]["p95_wait_s"]) for f in S.FRACS if ("n_on", f) in pooled and pooled[("n_on", f)]["p95_wait_s"]})
    surge_log = R.admission_surge({f: R.median(pooled[("n_on", f)]["p95_log_wait_s"]) for f in S.FRACS if ("n_on", f) in pooled and pooled[("n_on", f)]["p95_log_wait_s"]})
    return {**R.label_with_caution(lab, surge), "surge": surge, "surge_log_descriptive": surge_log, "sat12": sat12,
            "cells": {str(f): {k: v for k, v in c.items() if k not in ("p95_wait_s", "p95_log_wait_s", "queue_series", "runs", "invalid_why")} for f, c in cells.items()},
            "scope": "Nano radix ON, target cells 0.6 / 0.9 lambda_sat pooled over boots and seeds; 1.2 lambda_sat, radix OFF and a31 are unlabeled descriptive values"}


def consistency(summaries: list) -> dict:
    """Same (frac, seed) cells of different configs must replay the same trace (hash); realized-rate spread per cell."""
    by = {}
    for c in summaries:
        by.setdefault((c["frac"], c["seed"]), set()).add(c["trace_hash"])
    return {"trace_hash_equal_across_configs": all(len(v) == 1 for v in by.values()), "cells": {f"{k[0]}/s{k[1]}": len(v) for k, v in sorted(by.items(), key=str)}}


# ---------------------------------------------------------------- forced retraction (sec 7) ---------------------------------------------------
def rt_boot_cells(bdir) -> dict:
    """{L: {"meta": L{L}.json, "passes": [{"kind", "k", "records"}]}} of one boot attempt directory."""
    out = {}
    for p in sorted((Path(bdir) / "rt").glob("L*.json")):
        meta = json.loads(p.read_text())
        if meta.get("skipped"):
            out[meta["L"]] = {"meta": meta, "passes": []}
            continue
        passes = []
        for ps in meta["passes"]:
            f = Path(bdir) / "rt" / f"L{meta['L']}_{ps['kind']}{ps['k']}.jsonl.gz"
            passes.append({**ps, "records": read_jsonl_gz(f) if f.exists() else []})
        out[meta["L"]] = {"meta": meta, "passes": passes}
    return out


def rt_pass_analysis(ps: dict, log_text: str, forced: bool = False) -> dict:
    """`forced` = the boot carries SGLANG_TEST_RETRACT.  A forced pass with ZERO log events (`#retracted_reqs: N >= 1` lines in the pass window) is INVALID (audit r1 m2: no
    substitute event definition, 'pass ran but the switch did nothing' must not pass); a pass whose pre-pass /flush_cache failed is invalid too (M4)."""
    recs = ps["records"]
    wr = ps["wall_ref"]
    t1w = ps["metrics1"]["wall_s"]
    ev = LP.parse_retract_log(log_text)
    evt = [t for t in ev["event_times"] if wr["wall_s"] - 1.0 <= t <= t1w + 1.0]
    wins = match_retraction_gaps(recs, evt, wr)
    stats_rows = LP.parse_stats(log_text)["rows"]
    span = (wr["perf_ns"], wr["perf_ns"] + int((t1w - wr["wall_s"]) * 1e9))
    se = side_effect(wins, recs, evt, wr, span)
    for w in wins:
        w["extend"] = prefill_extend_tokens(stats_rows, wr, w["event_ns"], w["b_ns"])
    retr = [(r.get("total_retractions") or 0) for r in recs]
    m0_, m1_ = ps["metrics0"]["metrics"], ps["metrics1"]["metrics"]
    md = LP.retract_delta(m0_, m1_) if LP.scrape_ok(m0_) and LP.scrape_ok(m1_) else {}
    inv = []
    if forced and len(evt) == 0:
        inv.append("forced pass with zero log retraction events")
    if (ps.get("flush") or {}).get("ok") is not True:
        inv.append("pre-pass /flush_cache did not succeed")
    return {"valid": not inv, "invalid_why": inv, "kind": ps["kind"], "k": ps["k"], "n_req": len(recs), "n_err": sum(1 for r in recs if r.get("error")), "retracted_reqs": sum(1 for x in retr if x >= 1),
            "retractions_total": sum(retr), "n_unmatched": max(0, sum(retr) - len(wins)), "log_events": len(evt), "event_source": ev["event_source"], "n_windows": len(wins), "recompute_gap_s": [w["gap_s"] for w in wins],
            "windows": [{k: w[k] for k in ("request_id", "gap_s", "n_events_in", "extend")} for w in wins], "window_ns": [(w["event_ns"], w["b_ns"]) for w in wins],
            "overlap_frac": R.window_overlap_frac([(w["event_ns"], w["b_ns"]) for w in wins]), "side_effect": se,
            "metrics_delta": md, "out_ids_first": {r["request_id"]: (r.get("out_ids") or [])[:S.RT_IDS_COMPARED] for r in recs}, "retr_by_req": {r["request_id"]: (r.get("total_retractions") or 0) for r in recs},
            "ttft_s": pctl([t for t in (ttft_s(r) for r in recs) if t is not None]), "e2e_s": pctl([(r["t_end_ns"] - r["t_send_ns"]) / 1e9 for r in recs if r.get("t_end_ns") and r.get("t_send_ns")])}


def rt_boot_analysis(bdir) -> dict:
    bdir = Path(bdir)
    log = (bdir / "server.log").read_text(errors="replace") if (bdir / "server.log").exists() else ""
    boot = json.loads((bdir / "boot.json").read_text()) if (bdir / "boot.json").exists() else {}
    res = {"boot_dir": bdir.name, "interval": boot.get("retract_interval"), "lengths": {}}
    for L, d in rt_boot_cells(bdir).items():
        if not d["passes"]:
            res["lengths"][L] = {"skipped": d["meta"].get("skipped")}
            continue
        passes = [rt_pass_analysis(p, log, forced=boot.get("retract_interval") is not None) for p in d["passes"]]
        meas = [p for p in passes if p["kind"] == "meas" and p["valid"]]
        gaps = [g for p in meas for g in p["recompute_gap_s"]]
        res["lengths"][L] = {"conc": d["meta"]["conc"], "conc_fallback": d["meta"]["conc_fallback"], "passes": passes, "recompute_gap_median_s": R.median(gaps),
                             "n_gaps": len(gaps), "n_invalid_passes": sum(1 for p in passes if not p["valid"]), "overlap_frac": (sum(p["overlap_frac"] * p["n_windows"] for p in meas) / max(1, sum(p["n_windows"] for p in meas)))}
    return res


def rt_followup_lengths(forced_dirs) -> list:
    """Lengths of one radix setting whose pooled INTERVAL-64 re-admission windows overlap above RT_OVERLAP_MAX in any forced boot (-> run INTERVAL 128)."""
    bad = set()
    for d in forced_dirs:
        for L, v in rt_boot_analysis(d)["lengths"].items():
            if v.get("overlap_frac") is not None and R.needs_interval_128(v["overlap_frac"]):
                bad.add(L)
    return sorted(bad)


def rt_id_compare(forced: dict, control: dict) -> dict:
    """First-128-token comparison per (length, pass k, request): retracted vs not, against the control boot (same prompts); control pass-to-pass baseline."""
    out = {}
    for L, v in forced["lengths"].items():
        c = control["lengths"].get(L)
        if not c or "passes" not in v or "passes" not in c:
            continue
        diff_ret = n_ret = diff_non = n_non = 0
        for pf in (p for p in v["passes"] if p["kind"] == "meas"):
            for pc in (p for p in c["passes"] if p["kind"] == "meas" and p["k"] == pf["k"]):
                for rid, ids in pf["out_ids_first"].items():
                    ref = pc["out_ids_first"].get(rid)
                    if ref is None:
                        continue
                    same = R.first_ids_equal(ids, ref)
                    if pf["retr_by_req"].get(rid, 0) >= 1:
                        n_ret += 1
                        diff_ret += (not same)
                    else:
                        n_non += 1
                        diff_non += (not same)
        base_n = base_d = 0
        ms = [p for p in c["passes"] if p["kind"] == "meas"]
        if len(ms) >= 2:
            for rid, ids in ms[0]["out_ids_first"].items():
                ref = ms[1]["out_ids_first"].get(rid)
                if ref is not None:
                    base_n += 1
                    base_d += (not R.first_ids_equal(ids, ref))
        out[L] = {"retracted": {"differ": diff_ret, "of": n_ret}, "not_retracted": {"differ": diff_non, "of": n_non}, "control_pass_to_pass": {"differ": base_d, "of": base_n}}
    return out


def extrapolate_tcp(points_ms: dict, L: int) -> dict:
    """Straight-line fit of transfer time (ms) against bytes (analytic_terms via xt_spec.bytes_model, Nano) over the measured lengths; value at L, flagged 'extrapolated'
    when L is outside the measured lengths."""
    b = XS.bytes_model("nano")
    xs = [b["s"] + b["k"] * x for x in sorted(points_ms)]
    ys = [points_ms[x] for x in sorted(points_ms)]
    slope = R.ols_slope(xs, ys)
    if slope is None:
        return {"ms": None, "extrapolated": True}
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    icpt = my - slope * mx
    return {"ms": icpt + slope * (b["s"] + b["k"] * L), "extrapolated": L not in points_ms}


def ratio_table(recompute_med_s: dict, transfer_ms: dict) -> list:
    """'옮기기 ÷ 다시 계산' per (radix, length): transfer_ms = {"tcp": {L: ms}, "nvlink": {L: ms}} (xfer_time cells, Nano).  126,976 TCP: extrapolation marked; NVLink: blank
    (not a single function of the bytes).  recompute_med_s = {(radix, L): s}."""
    rows = []
    for (radix, L), rc in sorted(recompute_med_s.items()):
        row = {"radix": radix, "L": L, "recompute_s": rc}
        for path in ("tcp", "nvlink"):
            pts = transfer_ms.get(path, {})
            if L in pts:
                t, ex = pts[L], False
            elif path == "tcp" and pts:
                e = extrapolate_tcp(pts, L)
                t, ex = e["ms"], True
            else:
                t, ex = None, None
            row[path] = {"transfer_ms": t, "extrapolated": ex, "ratio": (t / 1000.0 / rc) if t is not None and rc else None}
        rows.append(row)
    return rows


def load_transfer(path) -> dict:
    """{path: {L: ms}} for Nano from the xfer_time registered analysis (cells['nano|<path>|<L>']['rep_ms'])."""
    d = json.loads(Path(path).read_text())
    out = {"tcp": {}, "nvlink": {}}
    for k, v in d["cells"].items():
        m, p, L = k.split("|")
        if m == "nano" and p in out and v.get("rep_ms") is not None:
            out[p][int(L)] = v["rep_ms"]
    return out


# ---------------------------------------------------------------- Job level --------------------------------------------------------------------
def boot_dirs(raw: Path) -> list:
    return sorted((raw / "boots").glob("*.attempt*")) if (raw / "boots").exists() else []


def idle_ttft_gap(given: dict, job3_tables: list) -> dict:
    """Audit r1 M3 disclosure: no-load TTFT per length measured in the ladder Job (Job 2, from the provenance of LAMBDA_SAT_GIVEN.json) vs in this Job (median over its boots).
    A ratio far from 1 = the two Jobs ran on nodes of different speed (lambda_sat position doubtful); descriptive, no threshold."""
    j2 = ((given or {}).get("provenance") or {}).get("idle_ttft_s") or {}
    out = {}
    for L in sorted({int(k) for k in j2} | {L for t in job3_tables for L in t}):
        v3 = [t[L] for t in job3_tables if L in t]
        a, b = j2.get(str(L)), R.median(v3) if v3 else None
        out[str(L)] = {"job2_s": a, "job3_s": b, "ratio_job3_over_job2": (b / a) if a and b else None, "n_job3_boots": len(v3)}
    return out


def analyze(raw, transfer_path=None) -> dict:
    raw = Path(raw)
    out = {"raw": str(raw), "boots": {}, "freq": {}, "ladder": None, "retract": {}, "flags": []}
    run = json.loads((raw / "RUN_DONE.json").read_text()) if (raw / "RUN_DONE.json").exists() else None
    out["run_done"] = bool(run)
    status = {b["boot_id"]: b for b in (run or {}).get("boots", [])}
    summaries, drivers = [], {}
    rt = {}
    for bd in boot_dirs(raw):
        boot = json.loads((bd / "boot.json").read_text()) if (bd / "boot.json").exists() else None
        if not boot:
            continue
        bid = boot["boot_id"]
        out["boots"][bd.name] = {"status": json.loads((bd / "result.json").read_text())["status"] if (bd / "result.json").exists() else None,
                                 "facts": {k: boot["facts"].get(k) for k in ("max_total_num_tokens", "max_running_requests", "context_len", "max_mamba_cache_size",
                                                                              "chunked_prefill_size", "cuda_graph_captured", "disable_radix_cache")},
                                 "fingerprint": boot["fingerprint"].get("manifest_sha256"), "server_args": boot["facts"].get("server_args")}
        clk = json.loads((bd / "clk_snapshots.json").read_text()) if (bd / "clk_snapshots.json").exists() else []
        for snap in clk:
            for row in snap.get("rows", []):
                f = [x.strip() for x in row.split(",")]
                if len(f) > 3:
                    drivers.setdefault(f[3], set()).add(bd.name)
                    out["boots"][bd.name]["gpu_uuid"] = f[1]
        out["boots"][bd.name]["throttle"] = throttle_flags(*clk)
        log = (bd / "server.log").read_text(errors="replace") if (bd / "server.log").exists() else ""
        idle = idle_calibration(bd)
        if boot["stage"] in ("freq", "ladder", "capsep") and (bd / "cells").exists():
            for cd in sorted((bd / "cells").iterdir()):
                if not (cd / "cell.json").exists():
                    continue
                meta, recs = load_cell(cd)
                if boot["stage"] in ("freq", "capsep"):
                    s_ = cell_summary(meta, recs, log, idle)
                    s_["stage"], s_["part"], s_["boot_dir"] = boot["stage"], boot.get("part"), bd.name
                    summaries.append(s_)
        if boot["stage"] == "ladder" and (bd / "ladder.json").exists():
            out["ladder"] = json.loads((bd / "ladder.json").read_text())
        if boot["stage"] == "retract":
            rt[(boot["config"], boot["retract_interval"], bid, bd.name)] = rt_boot_analysis(bd)
    if len(drivers) > 1:
        out["flags"].append({"SUBSTRATE_WARNING": "driver version changed inside the Job", "drivers": {k: sorted(v) for k, v in drivers.items()}})
    if any(b["throttle"]["flagged"] for b in out["boots"].values()):
        out["flags"].append({"THROTTLE": "throttle-reason bits seen in nvidia-smi snapshots (see boots[*].throttle)"})
    pooled = pool(summaries)
    prov = raw / "LAMBDA_SAT_GIVEN.json"
    if prov.exists():
        out["lambda_sat_given"] = json.loads(prov.read_text())
        out["idle_ttft_gap"] = idle_ttft_gap(out["lambda_sat_given"], [idle_calibration(bd)["idle_ttft"] for bd in boot_dirs(raw) if bd.name.startswith(("PF_n_on_b", "PF_n_off_b", "PF_a31_on_b", "PF_n_off_c"))])
    out["freq"] = {"cells": [{k: v for k, v in c.items()} for c in summaries], "consistency": consistency(summaries) if summaries else None,
                   "pooled": {f"{k[0]}|{k[1]}": {kk: vv for kk, vv in v.items() if kk not in ("p95_wait_s", "p95_log_wait_s", "queue_series")} for k, v in pooled.items()},
                   "label": judged_label(pooled) if summaries and any(k[0] == "n_on" for k in pooled) else None}
    if any(c.get("stage") == "capsep" for c in summaries):
        out["capsep"] = capsep_job(out["boots"], summaries)
    # retract: pool by (config, interval)
    rr = {}
    for (cfg, interval, bid, bname), a in rt.items():
        rr.setdefault((cfg, interval), []).append((bid, a))
    recompute_med = {}
    for (cfg, interval), lst in sorted(rr.items(), key=str):
        radix = "on" if cfg == "n_on" else "off"
        key = f"{radix}|interval={interval}"
        per_len = {}
        for L in S.RT_LENGTHS:
            vals = [a["lengths"][L] for _, a in lst if L in a["lengths"] and "passes" in a["lengths"][L]]
            gaps = [g for v in vals for p in v["passes"] if p["kind"] == "meas" and p["valid"] for g in p["recompute_gap_s"]]
            se = [p["side_effect"] for v in vals for p in v["passes"] if p["kind"] == "meas" and p["valid"]]
            per_len[str(L)] = {"n_boots": len(vals), "per_boot_median_s": [v["recompute_gap_median_s"] for v in vals], "median_s": R.median(gaps), "n_gaps": len(gaps),
                               "side_effect_diff_p50_s": R.median([s["diff_p50_s"] for s in se if s["diff_p50_s"] is not None]),
                               "side_effect_diff_p95_s": R.median([s["diff_p95_s"] for s in se if s["diff_p95_s"] is not None]),
                               "overlap_frac_by_boot": [v["overlap_frac"] for v in vals],
                               "retractions_client": sum(p["retractions_total"] for v in vals for p in v["passes"] if p["kind"] == "meas" and p["valid"]),
                               "retractions_metric": sum((p["metrics_delta"].get(LP.METRIC_RETRACTED_REQS) or 0) for v in vals for p in v["passes"] if p["kind"] == "meas" and p["valid"]),
                               "n_invalid_passes": sum(v["n_invalid_passes"] for v in vals),
                               "conc": vals[0]["conc"] if vals else None, "conc_fallback": vals[0]["conc_fallback"] if vals else None}
            if interval is not None and per_len[str(L)]["median_s"] is not None:
                recompute_med[(radix, L)] = per_len[str(L)]["median_s"]
        out["retract"][key] = {"lengths": per_len}
    for cfg in ("n_on", "n_off"):
        f = [a for (c, i, _, _), a in rt.items() if c == cfg and i is not None]
        c = [a for (c_, i, _, _), a in rt.items() if c_ == cfg and i is None]
        if f and c:
            out["retract"][f"{'on' if cfg == 'n_on' else 'off'}|ids_forced_vs_control"] = rt_id_compare(f[0], c[0])
    if transfer_path and recompute_med:
        out["transfer_ratio"] = ratio_table(recompute_med, load_transfer(transfer_path))
    out["status"] = status
    return out


# ---------------------------------------------------------------- cap separation (PREREG_PREEMPT_CAPSEP rev0) ------------------------------------
def capsep_pool_check(boots: dict, summaries: list) -> dict:
    """Inside one Job (capsep audit r1 M3): EVERY capsep boot that produced a cell, plus every OK capsep boot, enters the check -- the same population as the roll-up.
    Both arms must be present, Mamba slots = pinned 174, realized caps = the arm's value, and the KV pools must agree within CAPSEP_POOL_TOL (registered: exactly equal)."""
    with_cells = {c.get("boot_dir") for c in summaries if c.get("stage") == "capsep"}          # capsep audit r2 new-1: the exact attempt directory that left the cells
    keys = [k for k, v in boots.items() if k.startswith("PF_n_off_c") and (v.get("status") == "OK" or k in with_cells)]
    toks = {k: boots[k]["facts"].get("max_total_num_tokens") for k in keys}
    slots = {k: boots[k]["facts"].get("max_mamba_cache_size") for k in keys}
    caps = {k: boots[k]["facts"].get("max_running_requests") for k in keys}
    arm_of = {k: ("n_off_c174" if k.startswith("PF_n_off_c174") else "n_off_c58") for k in keys}
    vals = [v for v in toks.values() if v]
    med = R.median(vals) if vals else None
    why = []
    if sorted(set(arm_of.values())) != sorted(S.CAPSEP_CONFIGS):
        why.append(f"arms present {sorted(set(arm_of.values()))}")
    if not vals or len(vals) != len(toks) or any(abs(v - med) > S.CAPSEP_POOL_TOL * med for v in vals):
        why.append(f"KV pools {toks}")
    if any(s != S.CAPSEP_SLOTS for s in slots.values()):
        why.append(f"Mamba slots {slots}")
    if any(caps[k] != S.CAPSEP_CONFIGS[arm_of[k]]["expect_cap"] for k in keys):
        why.append(f"caps {caps}")
    return {"ok": not why, "why": why, "max_total_num_tokens": toks, "max_mamba_cache_size": slots, "caps": caps}


def capsep_treated(summaries: list) -> dict:
    """{frac: {"runs": VALID cap-174 runs with a stats line #running-req > 58, "seeds": distinct seeds among them}} (audit r1 MINOR 5: treated needs >= 2 runs over >= 2 seeds).
    Stats lines = every scheduler stats line in the cell window (prefill batch lines and decode lines every decode_log_interval steps), registered (audit r1 MINOR 4)."""
    out = {}
    for c in summaries:
        if c["config"] != "n_off_c174" or not valid_run(c)[0]:
            continue
        e = out.setdefault(c["frac"], {"runs": 0, "seeds": set()})
        if (c.get("running") or {}).get("n_gt_low_cap", 0) > 0:
            e["runs"] += 1
            e["seeds"].add(c["seed"])
    return {f: {"runs": e["runs"], "seeds": len(e["seeds"])} for f, e in out.items()}


def capsep_descr(summaries: list) -> dict:
    """Descriptive per (arm, frac, part, seed): counts, running / queue / KV usage, TTFT percentiles -- no threshold."""
    rows = {}
    for c in sorted(summaries, key=lambda c: (c["config"], c["frac"], str(c.get("part")), c["seed"])):
        if c.get("stage") != "capsep":
            continue
        rows[f"{c['config']}|{c['frac']}|{c.get('part')}|s{c['seed']}"] = {
            "valid": valid_run(c)[0], "n_sent": c["n_sent"], "n_done": c["n_done"], "retracted": c["retracted_reqs"], "retracted_hi": c["retracted_reqs_hi"],
            "recomputed_tokens": c["recomputed_tokens"], "input_tokens": c["input_tokens"], "running": c.get("running"), "queue_max": c["queue"]["max"],
            "token_usage_max": c["token_usage"]["max"], "ttft_s": c["ttft_s"], "client_wait_p95_s": (c.get("client_wait_s") or {}).get("p95"),
            "n_aborted_at_drain": c["n_aborted_at_drain"], "realized_rate": c["realized_rate"], "trace_hash": c["trace_hash"], "rate": c["rate"]}
    return rows


def capsep_boot_status(raw: Path, status: dict) -> dict:
    """{arm: (run status, log tail)} of the Job's capsep boots (RUN_DONE status; the tail from the last attempt's result.json)."""
    out = {}
    for bid, b in status.items():
        if not bid.startswith("PF_n_off_c"):
            continue
        arm = "n_off_c174" if bid.startswith("PF_n_off_c174") else "n_off_c58"
        tail = None
        att = (b.get("attempts") or [{}])[-1].get("attempt")
        rp = Path(raw) / "boots" / f"{bid}.attempt{att}" / "result.json"
        if rp.exists():
            tail = json.loads(rp.read_text()).get("log_tail")
        out[arm] = {"status": b.get("status"), "last_attempt_status": (b.get("attempts") or [{}])[-1].get("status"),
                    "reason": (b.get("attempts") or [{}])[-1].get("reason"), "log_tail": tail}
    return out


def capsep_job(boots: dict, summaries: list) -> dict:
    cs = [c for c in summaries if c.get("stage") == "capsep"]
    pooled = pool(cs)
    return {"pool_check": capsep_pool_check(boots, cs), "treated": {str(k): v for k, v in capsep_treated(cs).items()},
            "pooled": {f"{k[0]}|{k[1]}": {kk: vv for kk, vv in v.items() if kk not in ("p95_wait_s", "p95_log_wait_s", "queue_series")} for k, v in pooled.items()},
            "runs": capsep_descr(cs), "parts": sorted({str(c.get("part")) for c in cs})}


def analyze_capsep(raws: list) -> dict:
    """PREREG_PREEMPT_CAPSEP rev0 sec 5: the label over EXACTLY the two capsep Jobs (parts A and B, capsep audit r1 M3).  Each Job closes its own arm comparison; counts
    are pooled over the two Jobs.  Withheld (never silently n < 4): a raw count other than 2, a part repeated / missing, an arm missing in a Job, a failed pool check,
    different lambda_sat provenance / rates / trace windows between the Jobs; '판정 불가(상한 174 부팅 사망)' when a cap-174 boot did not finish while its Job's cap-58 boot did."""
    per, allc, why, died = {}, [], [], []
    if len(raws) != 2:
        why.append(f"{len(raws)} raw directories (exactly the two capsep Jobs A and B are pooled)")
    lam = set()
    for raw in raws:
        d = analyze(raw)
        cj = d.get("capsep")
        st = capsep_boot_status(raw, d.get("status") or {})
        g = d.get("lambda_sat_given") or {}
        lam.add(json.dumps({"lambda_sat": g.get("lambda_sat"), "job": (g.get("provenance") or {}).get("job_name"), "sha": (g.get("provenance") or {}).get("sha256"),
                            "rates": g.get("rates")}, sort_keys=True))
        if not cj:
            per[str(raw)] = {"error": "no capsep cells", "boot_status": st}
            why.append(f"{raw}: no capsep cells")
            continue
        per[str(raw)] = {"parts": cj["parts"], "pool_check": cj["pool_check"], "treated": cj["treated"], "flags": d["flags"], "boot_status": st}
        if not cj["pool_check"]["ok"]:
            why.append(f"{raw}: pool check {cj['pool_check']['why']}")
        if len(cj["parts"]) != 1:
            why.append(f"{raw}: parts {cj['parts']} (one part per Job)")
        s174, s58 = st.get("n_off_c174") or {}, st.get("n_off_c58") or {}
        if s174.get("status") != "done" and s58.get("status") == "done":
            # capsep audit r2 new-2: label 0a only for a boot that died / failed to come up / stopped mid-way; BOOT_INVALID (realized cap / slots / clock) goes to 0b
            if s174.get("status") == "INCOMPLETE" or s174.get("last_attempt_status") in ("DEAD", "BOOT_FAIL"):
                died.append(f"{raw}: status {s174.get('status')}, last attempt {s174.get('last_attempt_status')} ({s174.get('reason')})")
            else:
                why.append(f"{raw}: cap-174 boot {s174.get('status')} / {s174.get('last_attempt_status')} ({s174.get('reason')})")
        allc += [c for c in d["freq"]["cells"] if c.get("stage") == "capsep"]
    parts = sorted(p for v in per.values() for p in v.get("parts", []))
    if parts != sorted(S.CAPSEP_PARTS):
        why.append(f"parts {parts} != {sorted(S.CAPSEP_PARTS)}")
    if len(lam) != 1:
        why.append("the two Jobs carry different lambda_sat provenance / rates")
    hashes = {}
    for c in allc:
        hashes.setdefault((c["frac"], c["seed"]), set()).add(c["trace_hash"])
    if any(len(v) != 1 for v in hashes.values()):
        why.append("the same (frac, seed) cell replayed different trace windows")
    pooled = pool(allc)
    treated = capsep_treated(allc)
    if died:
        lab = {"label": R.CS_DIED, "reason": f"cap-174 boot did not finish while the cap-58 boot did: {died} (log tails in jobs[*].boot_status)"}
    elif why:
        lab = {"label": "판정 불가", "reason": "; ".join(why)}
    else:
        lab = R.capsep_label(pooled, treated, True)
    return {"label": lab, "jobs": per, "parts": parts, "treated": {str(k): v for k, v in treated.items()},
            "pooled": {f"{k[0]}|{k[1]}": {kk: vv for kk, vv in v.items() if kk not in ("p95_wait_s", "p95_log_wait_s", "queue_series")} for k, v in pooled.items()},
            "runs": capsep_descr(allc),
            "strength": {f"{c['config']}|{c['frac']}": {"running_max": max([r["running"]["max"] or 0 for r in allc if r["config"] == c["config"] and r["frac"] == c["frac"] and r.get("running")], default=None),
                                                         "token_usage_max": max([r["token_usage"]["max"] or 0 for r in allc if r["config"] == c["config"] and r["frac"] == c["frac"]], default=None)}
                         for c in allc},
            "scope": "Nano radix OFF, Mamba slots 174, running-request cap 174 vs 58, absolute rates 0.6/0.9/1.2 x lambda_sat of the radix-ON ladder (Job 2); "
                     "radix ON (Job 3) is not part of this comparison"}


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "capsep":
        ap = argparse.ArgumentParser(prog="pf_analyze.py capsep")
        ap.add_argument("raws", nargs="+")
        ap.add_argument("--out")
        a = ap.parse_args(argv[1:])
        d = analyze_capsep(a.raws)
        if a.out:
            Path(a.out).write_text(json.dumps(d, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({"label": d["label"], "parts": d["parts"], "treated": d["treated"]}, indent=1, ensure_ascii=False, default=str))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--out")
    ap.add_argument("--transfer")
    a = ap.parse_args(argv)
    d = analyze(a.raw, a.transfer)
    txt = json.dumps(d, indent=1, sort_keys=True, default=str)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    lab = (d["freq"] or {}).get("label")
    print(json.dumps({"label": lab, "ladder": (d["ladder"] or {}).get("status"), "lambda_sat": (d["ladder"] or {}).get("lambda_sat"), "flags": d["flags"],
                      "n_cells": len(d["freq"]["cells"]), "capsep": ({"pool_check": d["capsep"]["pool_check"], "treated": d["capsep"]["treated"]} if d.get("capsep") else None)},
                     indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
