#!/usr/bin/env python3
"""Registered rules of the preemption-frequency Job as pure functions (PREREG rev1 sec 3, 5, 7; audit r1 applied 2026-12-03).  CPU only.

  * saturation rule: slope of the waiting-request count over the second half of a cell, moving-block bootstrap 95 % interval, lower bound > 0 -> saturated
  * lambda_sat = first saturated rung of the ladder
  * sec 5 label (접음 / 유지 / 보류) on integer counts (no float comparison at the 1 % and 5 % edges), the admission-wait caution sentence
  * forced-retraction rules: overlap of re-admission windows (INTERVAL 64 -> 128), first-128-token comparison
  * auxiliary length-proportional SLO from the idle calibration
  * cap separation label (PREREG_PREEMPT_CAPSEP rev0, 2026-12-04): radix OFF, running-request cap 174 vs 58
"""
from __future__ import annotations

import math
import os
import random
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import pf_spec as S  # noqa: E402


# ---------------------------------------------------------------- generic statistics ----------------------------------------------
def percentile(vals, q: float):
    """Linear-interpolated percentile (q in 0..100); None for an empty list."""
    v = sorted(vals)
    if not v:
        return None
    if len(v) == 1:
        return float(v[0])
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return float(v[lo] + (v[hi] - v[lo]) * (k - lo))


def median(vals):
    return percentile(vals, 50)


def ols_slope(xs, ys):
    """Least-squares slope; None when fewer than 2 points or no x variance."""
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def block_bootstrap_slope(xs, ys, block=S.SAT_BLOCK, n_boot=S.SAT_BOOT, alpha=S.SAT_ALPHA, seed=S.SAT_SEED) -> dict:
    """OLS slope with a moving-block bootstrap percentile interval over (x, y) pairs in time order (blocks of `block` consecutive points)."""
    n = len(xs)
    b = ols_slope(xs, ys)
    if b is None:
        return {"slope": None, "lo": None, "hi": None, "n": n}
    block = max(1, min(block, n))
    rng = random.Random(seed)
    starts = n - block + 1
    k = int(math.ceil(n / block))
    sl = []
    for _ in range(n_boot):
        idx = []
        for _ in range(k):
            s0 = rng.randrange(starts)
            idx.extend(range(s0, s0 + block))
        idx = idx[:n]
        s = ols_slope([xs[i] for i in idx], [ys[i] for i in idx])
        if s is not None:
            sl.append(s)
    if not sl:
        return {"slope": b, "lo": None, "hi": None, "n": n}
    return {"slope": b, "lo": percentile(sl, 100 * alpha / 2), "hi": percentile(sl, 100 * (1 - alpha / 2)), "n": n}


def bin_series(times, values, t0: float, t1: float, bin_s: float = S.SAT_BIN_S) -> tuple:
    """Mean of `values` in consecutive bins of bin_s over [t0, t1); returns (bin centre times, bin means); empty bins are skipped."""
    nb = int(math.floor((t1 - t0) / bin_s + 1e-9))
    acc = [[0.0, 0] for _ in range(nb)]
    for t, v in zip(times, values):
        if t0 <= t < t0 + nb * bin_s:
            j = int((t - t0) // bin_s)
            acc[j][0] += v
            acc[j][1] += 1
    xs, ys = [], []
    for j, (s, c) in enumerate(acc):
        if c:
            xs.append(t0 + (j + 0.5) * bin_s)
            ys.append(s / c)
    return xs, ys


# ---------------------------------------------------------------- saturation rule (PREREG sec 3) ------------------------------------
def saturation(times, waiting, cell_s: float = S.CELL_S, **kw) -> dict:
    """`times` = seconds since the cell's load start, `waiting` = waiting-request count samples (server stats lines).  Second half = [cell_s/2, cell_s).
    saturated  <=>  95 % interval lower bound of the slope > 0.  Too few bins -> status NO_DATA, saturated False (never saturates by default)."""
    xs, ys = bin_series(times, waiting, cell_s / 2.0, cell_s, kw.pop("bin_s", S.SAT_BIN_S))
    if len(xs) < S.SAT_MIN_BINS:
        return {"status": "NO_DATA", "saturated": False, "n_bins": len(xs), "slope": None, "lo": None, "hi": None}
    r = block_bootstrap_slope(xs, ys, **kw)
    sat = r["lo"] is not None and r["lo"] > 0
    return {"status": "OK", "saturated": bool(sat), "n_bins": len(xs), **{k: r[k] for k in ("slope", "lo", "hi")}}


def saturation_pooled(series: list, cell_s=None, bin_s=None, block=None, n_boot=None, alpha=None, seed=None) -> dict:
    """Audit r1 M3: the SAME saturation rule once on the pooled waiting-count series of several runs of one cell (the 1.2 lambda_sat cell of the frequency Job, the valid
    runs together).  series = [(times, waiting)] one per run, times = seconds since that run's load start.  Each run is binned over its second half; one OLS slope over all
    pooled bins; the moving-block bootstrap resamples blocks of consecutive bins INSIDE each run (a block never straddles two runs).  saturated <=> lower bound > 0.
    Fewer than SAT_MIN_BINS pooled bins (or no run) -> NO_DATA, never saturated.  Registered constants are read at call time (as `saturation`)."""
    cell_s = S.CELL_S if cell_s is None else cell_s
    bin_s = S.SAT_BIN_S if bin_s is None else bin_s
    block = S.SAT_BLOCK if block is None else block
    n_boot = S.SAT_BOOT if n_boot is None else n_boot
    alpha = S.SAT_ALPHA if alpha is None else alpha
    seed = S.SAT_SEED if seed is None else seed
    runs = []
    for t, w in series:
        xs, ys = bin_series(t, w, cell_s / 2.0, cell_s, bin_s)
        if xs:
            runs.append((xs, ys))
    nb = sum(len(r[0]) for r in runs)
    if nb < S.SAT_MIN_BINS:
        return {"status": "NO_DATA", "saturated": False, "n_bins": nb, "n_runs": len(runs), "slope": None, "lo": None, "hi": None}
    def _fe(parts):
        # audit r2 D1: run fixed effect -- subtract each run's own x and y mean before pooling, so run-to-run level differences never enter the slope or its interval
        fx, fy = [], []
        for xs, ys in parts:
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            fx.extend(x - mx for x in xs)
            fy.extend(y - my for y in ys)
        return fx, fy

    ax, ay = _fe(runs)
    b = ols_slope(ax, ay)
    if b is None:
        return {"status": "NO_DATA", "saturated": False, "n_bins": nb, "n_runs": len(runs), "slope": None, "lo": None, "hi": None}
    rng = random.Random(seed)
    sl = []
    for _ in range(n_boot):
        parts = []
        for xs, ys in runs:
            n = len(xs)
            bl = max(1, min(block, n))
            starts = n - bl + 1
            idx = []
            for _k in range(int(math.ceil(n / bl))):
                s0 = rng.randrange(starts)
                idx.extend(range(s0, s0 + bl))
            idx = idx[:n]
            parts.append(([xs[i] for i in idx], [ys[i] for i in idx]))
        v = ols_slope(*_fe(parts))
        if v is not None:
            sl.append(v)
    if not sl:
        return {"status": "NO_DATA", "saturated": False, "n_bins": nb, "n_runs": len(runs), "slope": b, "lo": None, "hi": None}
    lo, hi = percentile(sl, 100 * alpha / 2), percentile(sl, 100 * (1 - alpha / 2))
    return {"status": "OK", "saturated": bool(lo > 0), "n_bins": nb, "n_runs": len(runs), "slope": b, "lo": lo, "hi": hi}


def first_saturated(rungs: list) -> dict:
    """rungs = [{"rate": r, "saturation": {...}}] in ascending rate.  lambda_sat = rate of the first saturated rung.
    status OK | SATURATED_AT_FLOOR (the first rung already saturates: lambda_sat is below the grid) | NO_SATURATION (none does) | NO_DATA (a rung before the first
    saturated one had no data)."""
    for i, r in enumerate(rungs):
        st = r["saturation"]
        if st["status"] == "NO_DATA":
            return {"status": "NO_DATA", "lambda_sat": None, "rung": i}
        if st["saturated"]:
            return {"status": "SATURATED_AT_FLOOR" if i == 0 else "OK", "lambda_sat": r["rate"] if i > 0 else None, "rung": i, "first_saturated_rate": r["rate"]}
    return {"status": "NO_SATURATION", "lambda_sat": None, "rung": None}


# ---------------------------------------------------------------- sec 5 label ----------------------------------------------------
def frac_lt_pct(num: int, den: int, pct: int) -> bool:
    """num/den < pct % on integers."""
    return den > 0 and num * 100 < den * pct


def frac_ge_pct(num: int, den: int, pct: int) -> bool:
    return den > 0 and num * 100 >= den * pct


def _label_on(cells: dict, retracted_key: str) -> str:
    fold = all(frac_lt_pct(cells[f][retracted_key], cells[f]["requests"], S.FOLD_PCT) and frac_lt_pct(cells[f]["recomputed_tokens"], cells[f]["prefill_tokens"], S.FOLD_PCT)
               for f in S.JUDGED_FRACS)
    keep = any(frac_ge_pct(cells[f][retracted_key], cells[f]["requests"], S.KEEP_PCT) or frac_ge_pct(cells[f]["recomputed_tokens"], cells[f]["prefill_tokens"], S.KEEP_PCT)
               for f in S.JUDGED_FRACS)
    if keep:                                           # cannot coincide with fold (fold needs both < 1 %)
        return "유지"
    return "접음" if fold else "보류"


_REASON = {"유지": "a target cell has a retracted-request or recomputed-token fraction >= 5 %", "접음": "both target cells below 1 % in both fractions",
           "보류": "between 1 % and 5 %: PD-mux fixed-split arm decision (user)"}
UNLOCATED = "판정 불가(λsat 위치 미확인)"
UNOBSERVED = "판정 불가(회수 관측 누락)"


def frequency_label(cells: dict, min_runs: int = S.MIN_RUNS, sat12=None) -> dict:
    """cells = {frac: {"retracted": int (lower bound), "retracted_hi": int (upper bound, default = retracted), "requests": int (= requests SENT, the registered denominator),
    "recomputed_tokens": int, "prefill_tokens": int, "n_runs": int}} for the target cells (0.6, 0.9; pooled over boots and seeds).  Rule (PREREG sec 5, Nano radix ON):
      접음  both target cells: retracted-request fraction < 1 %  AND  recomputed-token fraction < 1 %
      유지  either target cell: either fraction >= 5 %
      보류  otherwise
    Audit r1 additions, applied in this order (each an extra reason for withholding, never a changed boundary):
      n_runs < min_runs in a target cell -> '판정 불가 (n<4)' (gate 3); a missing target cell -> withheld too.
      M1: the label is computed on the lower bound AND on the upper bound of the retracted-request count; different labels -> '판정 불가(회수 관측 누락)'.
      M3: `sat12` = the saturation verdict of the pooled 1.2 lambda_sat cell (pf_rules.saturation_pooled); not saturated (or absent / NO_DATA) -> '판정 불가(λsat 위치 미확인)'.
          The label the data would give is kept in `label_if_located` for the record (it is not a label)."""
    why = []
    for f in S.JUDGED_FRACS:
        c = cells.get(f)
        if c is None:
            why.append(f"cell {f} absent")
        elif c["n_runs"] < min_runs:
            why.append(f"cell {f}: {c['n_runs']} valid runs < {min_runs}")
        elif c["requests"] <= 0 or c["prefill_tokens"] <= 0:
            why.append(f"cell {f}: empty denominator")
    if why:
        return {"label": "판정 불가", "reason": "; ".join(why)}
    lo_cells = {f: dict(c, retracted_hi=c.get("retracted_hi", c["retracted"])) for f, c in cells.items()}
    lab_lo = _label_on(lo_cells, "retracted")
    lab_hi = _label_on(lo_cells, "retracted_hi")
    if lab_lo != lab_hi:
        return {"label": UNOBSERVED, "reason": f"retracted-request count bounds give different labels: lower bound {lab_lo}, upper bound {lab_hi} (a request retracted and then aborted "
                                               "before re-admission carries no total_retractions; upper = client distinct + max(0, metric delta - client events))",
                "label_lower": lab_lo, "label_upper": lab_hi}
    out = {"label": lab_lo, "reason": _REASON[lab_lo], "label_lower": lab_lo, "label_upper": lab_hi}
    if not (sat12 or {}).get("saturated"):
        st = (sat12 or {}).get("status", "ABSENT")
        return {"label": UNLOCATED, "reason": f"the pooled 1.2 lambda_sat cell is not saturated by the registered rule (status {st}): the nominal 0.6 / 0.9 positions are unconfirmed",
                "label_if_located": lab_lo, "label_lower": lab_lo, "label_upper": lab_hi}
    return out


def admission_surge(p95_wait_s: dict) -> dict:
    """Caution sentence trigger (PREREG sec 5): the admission wait jumps before 1.2 lambda_sat, i.e. between the 0.6 and 0.9 cells (PROPOSED numeric rule):
    p95(0.9) >= SURGE_FACTOR x p95(0.6) and p95(0.9) >= SURGE_MIN_S."""
    a, b = p95_wait_s.get(0.6), p95_wait_s.get(0.9)
    if a is None or b is None:
        return {"surge": False, "known": False}
    return {"surge": bool(b >= S.SURGE_FACTOR * max(a, 1e-9) and b >= S.SURGE_MIN_S), "known": True, "p95_0.6": a, "p95_0.9": b}


CAUTION_SENTENCE = "압박은 회수가 아니라 첫 토큰 시간 기준 대기 급증으로 나타남"


def label_with_caution(label: dict, surge: dict) -> dict:
    out = dict(label)
    if label["label"] == "접음" and surge.get("surge"):
        out["caution"] = CAUTION_SENTENCE
    return out


# ---------------------------------------------------------------- cap separation (PREREG_PREEMPT_CAPSEP rev0) ------------------------------------
CAPSEP_FRACS = (0.6, 0.9, 1.2)                         # all three cells are judged cells of the cap comparison (the cap binds most at the highest load)
CAPSEP_PCT = 1                                         # "회수 있음" / "회수 없음" boundary = the rev1 접음 boundary
CAPSEP_TREAT_MIN_RUNS = 2                              # treatment shown in a cell: the cap-174 arm ran more than 58 requests (a stats line #running-req > 58) in >= this many valid runs
CAPSEP_TREAT_MIN_SEEDS = 2                             # ... covering >= this many distinct seeds (trace windows) -- capsep audit r1 MINOR 5 (same-seed runs replay one window)
CS_LA = "상한이 회수를 가림(캐시 끔)"
CS_LB = "상한 무관(캐시 끔, 상한 174에서도 회수 없음)"
CS_LB0 = "처치 미발현(상한 174 arm도 동시 요청 58을 넘지 않음)"
CS_LC = "캐시 끔 자체로 회수(상한 58에서도 회수)"
CS_UNOBS = "판정 불가(회수 관측 누락)"
CS_NOTREAT = "판정 불가(차이가 처치 미발현 칸에서)"
CS_DIED = "판정 불가(상한 174 부팅 사망)"


def capsep_cell_state(c: dict, pct: int = CAPSEP_PCT) -> str:
    """'있음' when the LOWER retracted-request bound or the recomputed tokens reach pct % of the sent requests / their input tokens; '없음' when the UPPER bound and the recomputed
    tokens are both below pct %; otherwise '불명' (the bounds straddle the boundary: a retracted-then-aborted request the client did not see)."""
    hi = c.get("retracted_hi", c["retracted"])
    tok_ge = frac_ge_pct(c["recomputed_tokens"], c["prefill_tokens"], pct)
    if frac_ge_pct(c["retracted"], c["requests"], pct) or tok_ge:
        return "있음"
    if frac_lt_pct(hi, c["requests"], pct) and not tok_ge:
        return "없음"
    return "불명"


def capsep_label(cells: dict, treated: dict, pool_ok: bool, min_runs: int = S.MIN_RUNS) -> dict:
    """cells = {(config, frac): pooled counts over the valid runs of BOTH capsep Jobs (keys of pf_analyze.pool)}; treated = {frac: {"runs": valid cap-174 runs with a stats line
    #running-req > 58, "seeds": distinct seeds among them}}; pool_ok = inside each Job both arms' KV pools agree within CAPSEP_POOL_TOL.  Rule (PREREG_PREEMPT_CAPSEP rev0 sec 5), applied in this order:
      withheld  any (arm, frac) cell absent / n_runs < min_runs / empty denominator, or pool_ok False                   -> '판정 불가'
      any cell '불명'                                                                                                   -> CS_UNOBS
      LC  some frac: cap-58 arm '있음'                                                                                  -> CS_LC
      LA  some frac: cap-174 '있음' and cap-58 '없음', and that frac treated (>= CAPSEP_TREAT_MIN_RUNS runs over 58)      -> CS_LA
          (cap-174 '있음' / cap-58 '없음' only in untreated fracs                                                        -> CS_NOTREAT)
      LB  every cell '없음' and at least one frac treated                                                               -> CS_LB
      LB0 every cell '없음' and no frac treated                                                                         -> CS_LB0"""
    arms = sorted(S.CAPSEP_CONFIGS)
    why = []
    for a in arms:
        for f in CAPSEP_FRACS:
            c = cells.get((a, f))
            if c is None:
                why.append(f"{a}/{f} absent")
            elif c["n_runs"] < min_runs:
                why.append(f"{a}/{f}: {c['n_runs']} valid runs < {min_runs}")
            elif c["requests"] <= 0 or c["prefill_tokens"] <= 0:
                why.append(f"{a}/{f}: empty denominator")
    if not pool_ok:
        why.append(f"the two arms' KV pools differ by more than {S.CAPSEP_POOL_TOL:.0%} inside a Job (the arms would differ in more than the cap)")
    if why:
        return {"label": "판정 불가", "reason": "; ".join(why)}
    st = {(a, f): capsep_cell_state(cells[(a, f)]) for a in arms for f in CAPSEP_FRACS}
    def _tr(v):
        v = v or {"runs": 0, "seeds": 0}
        return v["runs"] >= CAPSEP_TREAT_MIN_RUNS and v["seeds"] >= CAPSEP_TREAT_MIN_SEEDS
    tr = {f: _tr(treated.get(f)) for f in CAPSEP_FRACS}
    base = {"states": {f"{a}|{f}": v for (a, f), v in st.items()}, "treated": {str(f): v for f, v in tr.items()}}
    if any(v == "불명" for v in st.values()):
        return {"label": CS_UNOBS, "reason": "a cell's retracted-request bounds straddle the 1 % boundary", **base}
    if any(st[("n_off_c58", f)] == "있음" for f in CAPSEP_FRACS):
        return {"label": CS_LC, "reason": "the cap-58 arm reaches 1 % in some cell: with radix OFF the cap of Job 3 does not prevent retraction", **base}
    diff = [f for f in CAPSEP_FRACS if st[("n_off_c174", f)] == "있음" and st[("n_off_c58", f)] == "없음"]
    if diff:
        if any(tr[f] for f in diff):
            return {"label": CS_LA, "reason": f"cap 174 >= 1 % and cap 58 < 1 % in treated cell(s) {[f for f in diff if tr[f]]}", **base}
        return {"label": CS_NOTREAT, "reason": f"cap 174 >= 1 % and cap 58 < 1 % only in cells where the cap-174 arm never ran > 58 requests in >= {CAPSEP_TREAT_MIN_RUNS} runs: {diff}", **base}
    if any(tr.values()):
        return {"label": CS_LB, "reason": "every cell < 1 % in both arms although the cap-174 arm ran more than 58 requests", **base}
    return {"label": CS_LB0, "reason": "every cell < 1 % in both arms and the cap-174 arm never ran more than 58 requests in enough runs: the cap was not exercised", **base}


# ---------------------------------------------------------------- forced retraction ---------------------------------------------------
def window_overlap_frac(windows: list) -> float:
    """windows = [(start, end)] re-admission windows (retraction event -> first token after re-admission) of one (radix, length) cell, all requests and passes of one
    boot.  Share of windows that overlap another window; 0.0 when fewer than 2."""
    w = sorted(windows)
    n = len(w)
    if n < 2:
        return 0.0
    hit = [False] * n
    for i in range(n):
        for j in range(i + 1, n):
            if w[j][0] >= w[i][1]:
                break
            hit[i] = hit[j] = True
    return sum(hit) / n


def needs_interval_128(overlap_frac: float) -> bool:
    return overlap_frac > S.RT_OVERLAP_MAX


def first_ids_equal(a, b, n: int = S.RT_IDS_COMPARED) -> bool:
    return list(a[:n]) == list(b[:n]) and len(a) >= min(n, len(b)) and len(b) >= min(n, len(a))


# ---------------------------------------------------------------- auxiliary SLO -------------------------------------------------------
def interp_length(table: dict, L: int):
    """Piecewise-linear interpolation (flat extrapolation) of {length: value}."""
    ks = sorted(table)
    if not ks:
        return None
    if L <= ks[0]:
        return table[ks[0]]
    if L >= ks[-1]:
        return table[ks[-1]]
    for a, b in zip(ks, ks[1:]):
        if a <= L <= b:
            return table[a] + (table[b] - table[a]) * (L - a) / (b - a)
    return None


def aux_slo_ok(ttft_s, itl_p95_s, input_len: int, idle_ttft: dict, idle_step_s: float) -> bool:
    """TTFT <= 3 x idle TTFT(length) AND request ITL p95 <= 2 x idle decode step.  A request without a first token is a miss."""
    if ttft_s is None:
        return False
    lim = interp_length(idle_ttft, input_len)
    if lim is None or idle_step_s is None:
        return False
    if ttft_s > S.AUX_TTFT_MULT * lim:
        return False
    return itl_p95_s is None or itl_p95_s <= S.AUX_ITL_MULT * idle_step_s


def short_behind_long(reqs: list) -> dict:
    """reqs = [{"input_len", "t_sent", "t_first"}] (client clock, seconds; t_first None = no token).  Short (< SHORT_MAX) requests whose arrival falls inside
    [t_sent, t_first) of a long (> LONG_MIN) request: their TTFTs (descriptive value, PREREG sec 5)."""
    longs = [(r["t_sent"], r["t_first"]) for r in reqs if r["input_len"] > S.LONG_MIN and r["t_first"] is not None]
    out = []
    for r in reqs:
        if r["input_len"] < S.SHORT_MAX and r["t_first"] is not None and any(a <= r["t_sent"] < b for a, b in longs):
            out.append(r["t_first"] - r["t_sent"])
    return {"n": len(out), "ttft_s": out, "median_s": median(out), "p95_s": percentile(out, 95), "n_long": len(longs)}
