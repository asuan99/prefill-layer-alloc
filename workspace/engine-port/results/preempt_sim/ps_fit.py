#!/usr/bin/env python3
"""Service-time coefficients of the substrate, fitted on preempt Job 2 (ladder boot PF_ladder) ONLY (plan A-1: fit set = Job 2, gate set = Job 3).
CPU 재분석·미감사·인용 불가.  No Job 3 number enters this file.

  prefill  : idle TTFT(L) = c0 + b1*L + b2*L^2  (Job 2 idle.json, 6 lengths 1k-127k, [측정] -> fit [유도]).  Chunk [o, o+c) of a request costs F(o+c) - F(o),
             F(x) = b1*x + b2*x^2; c0 = per-request non-GPU latency (front end + output), added to TTFT only.
  decode   : step(b, ctx) = a0 + a1*b + a2*ctx  from pairs of consecutive "Decode batch" log lines 40 forward iterations apart (decode_log_interval 40, global forward
             counter: a difference of exactly 40 means no prefill iteration in between), b = #running-req, ctx = #full token (both averaged over the pair).
Output: out_<date>/coeffs_job2.json
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import ps_load as LD  # noqa: E402

sys.path.insert(0, str(LD.PF))
import pf_logparse as LP  # noqa: E402

_LINE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)\] (Prefill|Decode) batch \[(\d+)\], (.*)")
_RUN = re.compile(r"#running-req: (\d+)")
_FULL = re.compile(r"#full token: (\d+)")
_NEWTOK = re.compile(r"#new-token: (\d+)")
_NEWSEQ = re.compile(r"#new-seq: (\d+)")
_CACHED = re.compile(r"#cached-token: (\d+)")


def parse_batches(text: str) -> list:
    out = []
    for ln in text.splitlines():
        m = _LINE.search(ln)
        if not m:
            continue
        rest = m.group(5)
        g = lambda rx: (int(rx.search(rest).group(1)) if rx.search(rest) else None)  # noqa: E731
        out.append({"t": LP.utc_sec(m.group(1)) + float(m.group(2)), "kind": m.group(3).lower(), "ct": int(m.group(4)), "running": g(_RUN), "full": g(_FULL),
                    "new_token": g(_NEWTOK), "new_seq": g(_NEWSEQ), "cached": g(_CACHED)})
    return out


def fit_prefill(idle: dict) -> dict:
    L, T = [], []
    for k, v in idle.items():
        for t in v["ttft_s"]:
            L.append(int(k))
            T.append(t)
    L, T = np.array(L, float), np.array(T, float)
    X = np.stack([np.ones_like(L), L, L * L], 1)
    W = 1.0 / T                                                   # relative-error weighting (lengths span 1k-127k; unweighted LS gave c0 < 0 and -10 % at 1k)
    coef, *_ = np.linalg.lstsq(X * W[:, None], T * W, rcond=None)
    pred = X @ coef
    rel = (pred - T) / T
    return {"c0_s": float(coef[0]), "b1_s_per_tok": float(coef[1]), "b2_s_per_tok2": float(coef[2]), "n_points": int(len(L)),
            "max_abs_rel_resid": float(np.max(np.abs(rel))), "resid_by_L": {int(l): float(r) for l, r in zip(L, rel)}, "L_range": [int(L.min()), int(L.max())]}


def fit_decode(rows: list) -> dict:
    X, y = [], []
    for a, b in zip(rows, rows[1:]):
        if a["kind"] == "decode" and b["kind"] == "decode" and b["ct"] - a["ct"] == 40 and a["running"] and b["running"]:
            X.append([1.0, 0.5 * (a["running"] + b["running"]), 0.5 * (a["full"] + b["full"])])
            y.append((b["t"] - a["t"]) / 40.0)
    X, y = np.array(X), np.array(y)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    rel = (pred - y) / y
    return {"a0_s": float(coef[0]), "a1_s_per_req": float(coef[1]), "a2_s_per_tok": float(coef[2]), "n_pairs": int(len(y)),
            "b_range": [float(X[:, 1].min()), float(X[:, 1].max())], "ctx_range": [float(X[:, 2].min()), float(X[:, 2].max())],
            "median_abs_rel_resid": float(np.median(np.abs(rel))), "p90_abs_rel_resid": float(np.percentile(np.abs(rel), 90)),
            "resid_by_b_bin": {f"{lo}-{hi}": float(np.median(rel[(X[:, 1] >= lo) & (X[:, 1] < hi)])) if np.any((X[:, 1] >= lo) & (X[:, 1] < hi)) else None
                               for lo, hi in ((1, 4), (4, 16), (16, 40), (40, 59))}}


def main(out_dir: Path) -> dict:
    bd = LD.boot_dir(LD.JOB2, LD.JOB2_BOOT)
    rows = parse_batches((bd / "server.log").read_text(errors="replace"))
    res = {"label": "CPU 재분석·미감사·인용 불가 — fit set = preempt Job 2 (PF_ladder) only", "source": str(bd),
           "prefill": fit_prefill(LD.idle(LD.JOB2, LD.JOB2_BOOT)), "decode": fit_decode(rows)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "coeffs_job2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    r = main(HERE / ("out_" + (sys.argv[1] if len(sys.argv) > 1 else "2026-12-14")))
    print(json.dumps(r, indent=1, ensure_ascii=False))
