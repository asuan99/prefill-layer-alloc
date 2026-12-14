#!/usr/bin/env python3
"""Metrics shared by the measured data and the simulator output.  CPU 재분석·미감사·인용 불가.

A "request outcome" is a dict with at least: request_id, input_len, send_s, first_s (None = no first token), end_s, tok_t (cell-clock time of every token,
first token included).  TTFT = first_s - send_s, as pf_analyze.client_wait (a request without a first token is censored at its end / the cell limit).
"""
from __future__ import annotations

import bisect
import math
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent / "preempt"))
from pf_rules import percentile  # noqa: E402,F401

# length classes (plan sec 5): S <4k, M 4k-16k, L 16k-32k, XL >=32k
CLASS_EDGES = (4096, 16384, 32768)
CLASS_NAMES = ("S", "M", "L", "XL")


def length_class(L: int) -> str:
    return CLASS_NAMES[bisect.bisect_right(CLASS_EDGES, L - 1)] if L > 0 else "S"


def ttft(q: dict, censor_at: float | None = None):
    if q.get("first_s") is not None:
        return q["first_s"] - q["send_s"]
    end = q.get("end_s") if q.get("end_s") is not None else censor_at
    return None if end is None else max(0.0, end - q["send_s"])


def pctl(vals: list) -> dict:
    v = [x for x in vals if x is not None]
    return {"n": len(v), "p50": percentile(v, 50), "p95": percentile(v, 95), "p99": percentile(v, 99), "mean": (sum(v) / len(v)) if v else None}


def by_class(reqs: list, fn) -> dict:
    out = {c: [] for c in CLASS_NAMES}
    for q in reqs:
        out[length_class(q["input_len"])].append(fn(q))
    return out


# ---------------------------------------------------------------- SLO
class Floor:
    """No-load TTFT floor(L) [측정]: piecewise-linear interpolation of the per-length idle TTFT medians (Job 3 idle.json, both boots pooled).
    Below the smallest measured length: the line through the two smallest points (clamped >= 0).  Above the largest: the line through the two largest (flagged)."""

    def __init__(self, points: dict):
        self.L = sorted(points)
        self.T = [points[x] for x in self.L]

    def __call__(self, L: float) -> float:
        xs, ys = self.L, self.T
        if L <= xs[0]:
            a = (ys[1] - ys[0]) / (xs[1] - xs[0])
            return max(0.0, ys[0] + a * (L - xs[0]))
        if L >= xs[-1]:
            a = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            return ys[-1] + a * (L - xs[-1])
        i = bisect.bisect_right(xs, L) - 1
        f = (L - xs[i]) / (xs[i + 1] - xs[i])
        return ys[i] + f * (ys[i + 1] - ys[i])

    def extrapolated(self, L: float) -> bool:
        return L > self.L[-1]


def floor_from_idle(idle_list: list) -> Floor:
    pts = {}
    for idle in idle_list:
        for k, v in idle.items():
            pts.setdefault(int(k), []).extend(v["ttft_s"])
    return Floor({L: sorted(v)[len(v) // 2] if len(v) % 2 else 0.5 * (sorted(v)[len(v) // 2 - 1] + sorted(v)[len(v) // 2]) for L, v in pts.items()})


def ttft_deadline(L: int, k: float, floor: Floor, t_min: float) -> float:
    return max(t_min, k * floor(L))


def itl_gaps(q: dict) -> list:
    t = q.get("tok_t") or []
    return [b - a for a, b in zip(t, t[1:])]


def itl_p95(q: dict):
    g = itl_gaps(q)
    return percentile(g, 95) if g else None


def cumulative_ok(q: dict, tpot: float, eps: float = 1e-9) -> bool:
    """Every token i (i = 1.. after the first) arrives by first + i * tpot.  A request with no tokens beyond the first passes trivially."""
    t = q.get("tok_t") or []
    if not t:
        return False
    f = t[0]
    return all(ti <= f + i * tpot + eps for i, ti in enumerate(t))


def cumulative_late_frac(q: dict, tpot: float) -> float:
    t = q.get("tok_t") or []
    if len(t) < 2:
        return 0.0
    f = t[0]
    return sum(1 for i, ti in enumerate(t) if ti > f + i * tpot + 1e-9) / (len(t) - 1)


def attainment(reqs: list, k: float, floor: Floor, t_min: float, tpot: float | None = None, mode: str = "ttft", censor_at=None) -> dict:
    """mode: 'ttft' (TTFT <= T_i) | 'cum' (TTFT ok AND cumulative token deadlines) | 'itl' (TTFT ok AND request ITL p95 <= tpot).  Overall and per class."""
    ok_all, per = [], {c: [] for c in CLASS_NAMES}
    for q in reqs:
        t = ttft(q, censor_at)
        ok = (q.get("first_s") is not None) and t is not None and t <= ttft_deadline(q["input_len"], k, floor, t_min)
        if ok and mode == "cum":
            ok = cumulative_ok(q, tpot)
        elif ok and mode == "itl":
            p = itl_p95(q)
            ok = p is None or p <= tpot
        ok_all.append(ok)
        per[length_class(q["input_len"])].append(ok)
    frac = lambda v: (sum(v) / len(v)) if v else None  # noqa: E731
    return {"all": frac(ok_all), "n": len(ok_all), "class": {c: frac(v) for c, v in per.items()}, "class_n": {c: len(v) for c, v in per.items()}}


# ---------------------------------------------------------------- paired comparison (same arrivals)
def rank(v: list) -> list:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a: list, b: list):
    if len(a) < 3:
        return None
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def paired(a_reqs: list, b_reqs: list, censor_a=None, censor_b=None) -> dict:
    """Per-request comparison of two outcome lists of the SAME arrivals (joined on request_id): TTFT abs diff median / p90, Spearman, cell & class p95 ratio."""
    bi = {q["request_id"]: q for q in b_reqs}
    xa, xb, cls = [], [], []
    for q in a_reqs:
        r = bi.get(q["request_id"])
        if r is None:
            continue
        ta, tb = ttft(q, censor_a), ttft(r, censor_b)
        if ta is None or tb is None:
            continue
        xa.append(ta)
        xb.append(tb)
        cls.append(length_class(q["input_len"]))
    d = sorted(abs(x - y) for x, y in zip(xa, xb))
    rel = sorted(abs(x - y) / max(y, 1e-9) for x, y in zip(xa, xb))
    out = {"n": len(xa), "abs_diff_median_s": percentile(d, 50), "abs_diff_p90_s": percentile(d, 90), "rel_diff_median": percentile(rel, 50),
           "spearman": spearman(xa, xb), "p95_a": percentile(xa, 95), "p95_b": percentile(xb, 95), "p50_a": percentile(xa, 50), "p50_b": percentile(xb, 50)}
    out["p95_ratio"] = out["p95_a"] / out["p95_b"] if out["p95_b"] else None
    out["class"] = {}
    for c in CLASS_NAMES:
        ia = [x for x, k in zip(xa, cls) if k == c]
        ib = [y for y, k in zip(xb, cls) if k == c]
        if ia:
            pa, pb = percentile(ia, 95), percentile(ib, 95)
            out["class"][c] = {"n": len(ia), "p95_a": pa, "p95_b": pb, "p95_ratio": (pa / pb) if pb else None, "p50_a": percentile(ia, 50), "p50_b": percentile(ib, 50)}
    return out
