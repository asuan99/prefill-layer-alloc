#!/usr/bin/env python3
"""Single-interval relabel of the prior preempt_sim results, run ONCE.  CPU 재계산 · 인용 불가 · 투자 관문 맥락(서빙 이득 인용 금지).

Rule (registered before this file): RELABEL_RULE_single_interval_2026-12-18.html, commit 8d943c3c + amendments 1-6 in 577a9ef2.
This is the first post-hoc rule change for every result below; the values were seen as forecasts first (RELABEL_CHECK_2026-12-18.md) -> not a blind relabel (caveat A-1).

  python3 relabel_single_rule.py          -> out_2026-12-18/RELABEL_single_rule.json   (refuses if the output exists)

Sealed simulators / analyzers are imported, never edited; every result is re-simulated (or re-read, serving) and checked against its registered output first.
A result whose re-run does not match its registered output gets status REPRO_FAIL and no label.

Cell = (judged quantity, point [descriptive], interval, threshold c, condition op).  3-way (rule sec 1-3): interval entirely on the condition side -> 통과,
entirely on the other side -> 실패, contains c -> UNRESOLVED; a value equal to c follows the registered inequality.
Combination (sec 1-4): in registered priority order, the first failing cell's registered failure label; else UNRESOLVED if any cell is UNRESOLVED; else the pass label.
Point-only qualifiers (NO_ROOM: base >= 95 %) make no label (sec 1-5); they are written next to the label as descriptive values.
Small n (<= 8 independent units): a t interval (df n-1) of the per-unit differences is written as a descriptive value only (sec 1-7).
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "preempt_engine"))

import ps_metrics as M  # noqa: E402

OUT = HERE / "out_2026-12-18" / "RELABEL_single_rule.json"
SEED, NB = 20261214, 10000                      # rule sec 1-2 default (= ps_gate.BOOT_SEED, N_BOOT)
TCRIT = {3: 3.182446305284263, 5: 2.570581835636314, 7: 2.364624251592785, 15: 2.131449545559323}   # t(0.975, df)
PROCS = 24
PASS, FAIL, UNRES = "통과", "실패", "UNRESOLVED"
TOL = 1e-9
HEADER = ("CPU 재계산 · 인용 불가 · 투자 관문 맥락 — 서빙 이득 인용 금지. 단일 규칙 라벨 = 같은 값을 예보로 본 뒤 등록한 사후 규칙 변경 1회째의 라벨이며, "
          "블라인드 재판정이 아니다(A-1). 등록 라벨은 각자의 등록 규칙 아래 참으로 남는다.")
CAVEATS = {
    "A-1": "단일 규칙 라벨은 같은 값을 예보로 본 뒤 등록한 사후 규칙 변경 1회째의 라벨이며, 블라인드 재판정이 아니다.",
    "A-2": "1대 재생 관문의 '통과'는 창 단위 백분위 bootstrap에서 S 등급 decode 손실 하한 −2.71 %p로 문턱 −3 %p와 0.29 %p 떨어져 있다. 여유 있는 통과로 인용하지 않는다.",
    "A-3": "'상한 174로도 남는 자리 부족(응답 ×12·32k 이상 50 %·0.75)'은 난수 6개의 백분위 bootstrap [5.0, 20.9]에 기대며, 같은 난수의 t 구간 [0.8, 24.1]에서는 UNRESOLVED다. 정지 자리 확장의 동기로 인용하지 않는다.",
    "A-4": "FCFS 보정 관문 PASS는 구간 방법이 등록되지 않은 점 규칙 라벨이며 단일 규칙 재판정을 거치지 않았다(문턱과의 거리는 크다).",
    "A-5": "2대 0.60의 NO_ROOM은 점 한정자 제외로 NO_GAIN이 됐다. '이 부하에서는 좋은 배분만으로 충분하다'는 NO_ROOM 해석을 인용하지 않는다.",
}


# ===================================================================== pure rule functions (unit-tested) =====================================================
def _holds(x, c, op):
    return {">=": x >= c, ">": x > c, "<=": x <= c, "<": x < c}[op]


def tri(interval, c, op):
    """3-way cell label.  op = the condition that must hold (the safe / condition side).  Equality follows op."""
    lo, hi = interval
    if lo is None or hi is None:
        return UNRES
    if op in (">=", ">"):
        if _holds(lo, c, op):
            return PASS
        if not _holds(hi, c, op):
            return FAIL
        return UNRES
    if op in ("<=", "<"):
        if _holds(hi, c, op):
            return PASS
        if not _holds(lo, c, op):
            return FAIL
        return UNRES
    raise ValueError(op)


def cell(name, point, interval, c, op, fail_label=None, reg="point", unit="%p", **extra):
    """reg = how the registered rule read this cell: 'point' (point estimate), 'lo' / 'hi' (a registered interval bound).  The registered cell label is 2-way."""
    lab = tri(interval, c, op)
    reg_x = {"point": point, "lo": interval[0], "hi": interval[1]}[reg]
    reg_lab = None if reg_x is None else (PASS if _holds(reg_x, c, op) else FAIL)
    return {"cell": name, "point": point, "interval": list(interval), "c": c, "op": op, "unit": unit, "label": lab, "fail_label": fail_label,
            "registered_read": reg, "registered_cell_label": reg_lab, "changed": lab != reg_lab, **extra}


def combine(cells, pass_label):
    """Rule sec 1-4: registered priority order = list order."""
    for x in cells:
        if x["label"] == FAIL:
            return x["fail_label"]
    if any(x["label"] == UNRES for x in cells):
        return UNRES
    return pass_label


def kleene_and(labels):
    if any(x == FAIL for x in labels):
        return FAIL
    return PASS if all(x == PASS for x in labels) else UNRES


def kleene_or(labels):
    if any(x == PASS for x in labels):
        return PASS
    return FAIL if all(x == FAIL for x in labels) else UNRES


def ladder(rungs, fallback):
    """rungs = [(label, 3-way truth of the rung)], 'first that holds' (GATE_THETA).  An UNRESOLVED rung stops the ladder: which rung holds cannot be decided."""
    for lab, truth in rungs:
        if truth == PASS:
            return lab
        if truth == UNRES:
            return UNRES
    return fallback


def gain_cells(d, ci, d_dec, ci_dec, fail_gain="NO_GAIN", fail_dec="GAIN_BUT_DECODE_LOSS"):
    """Amendment 1: 'difference >= 3 pp AND lower bound > 0' -> two cells (c = 3, c = 0) on the same interval, plus the decode-loss cell (loss <= 3 pp).  pp units."""
    return [cell("차이 ≥ 3 %p", d, ci, 3.0, ">=", fail_gain, reg="point"),
            cell("하한 > 0", d, ci, 0.0, ">", fail_gain, reg="lo"),
            cell("decode 손실 ≤ 3 %p (Δdec ≥ −3)", d_dec, ci_dec, -3.0, ">=", fail_dec, reg="point")]


def shortage_label(cells):
    """SEATS: '부족' iff both the difference and the lower-bound cell hold."""
    return combine([dict(x, fail_label="부족 없음") for x in cells], "부족")


def seats_stage(labels_174):
    """Amendment 2: any cap-174 cell '부족' -> stage 2; every cap-174 cell '부족 없음' -> fold; else UNRESOLVED."""
    if any(x == "부족" for x in labels_174):
        return "2단계 진행"
    if all(x == "부족 없음" for x in labels_174):
        return "접기"
    return UNRES


def display_state(cells):
    """COST_RULE display: each cell's condition = the safe side (꺼짐).  On = some cell entirely on the risk side.  Amendment 3: UNRESOLVED is acted on like 켜짐."""
    labs = [x["label"] for x in cells]
    state = "켜짐" if FAIL in labs else (UNRES if UNRES in labs else "꺼짐")
    return {"state": state, "action": "사용자에게 먼저 보임" if state in ("켜짐", UNRES) else "없음"}


def boot_stat(stat, units, nb=NB, seed=SEED):
    """Rule sec 1-2 default: paired resampling of the independent units with replacement, statistic recomputed on the resampled set, percentile 2.5 / 97.5
    (ps_metrics.percentile).  The RNG sequence is the one of ps_gate.boot_ci (random.Random(seed), rng.choice per unit)."""
    rng = random.Random(seed)
    v = []
    for _ in range(nb):
        s = [rng.choice(units) for _ in units]
        x = stat(s)
        if x is not None:
            v.append(x)
    v.sort()
    return [M.percentile(v, 2.5), M.percentile(v, 97.5)]


def t_interval(vals):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    n = len(v)
    if n < 2:
        return None
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    h = TCRIT[n - 1] * sd / math.sqrt(n)
    return {"mean": m, "sd": sd, "lo": m - h, "hi": m + h, "df": n - 1, "n": n, "t_label_descriptive_only": True}


def t_note(t, c, op):
    """What the descriptive t interval would read (NOT a label; rule sec 1-7)."""
    return None if t is None else {"interval": [t["lo"], t["hi"]], "would_read": tri((t["lo"], t["hi"]), c, op), "df": t["df"]}


def close(a, b, tol=TOL):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


class Repro:
    def __init__(self):
        self.n, self.bad = 0, []

    def eq(self, what, got, reg):
        self.n += 1
        if not close(got, reg):
            self.bad.append({"what": what, "rerun": got, "registered": reg})

    def ok(self):
        return not self.bad

    def report(self):
        return {"checks": self.n, "mismatches": self.bad[:20], "n_mismatch": len(self.bad), "status": "OK" if self.ok() else "REPRO_FAIL"}


def changed_count(cells):
    return sum(1 for x in cells if x["changed"])


def pp_(x):
    return None if x is None else 100.0 * x


def pp_ci(ci):
    return [100.0 * ci[0], 100.0 * ci[1]]


# ===================================================================== workers (top level, forked pools) =====================================================
def _w_main(a):
    import ps_gate as G
    import ps_run as R
    name, key, w = a
    return name, key, w, R.simulate(json.loads(key), G.CONDS[name], w)


def _w_theta(a):
    import gate_theta_sim as GT
    return GT.job(a)


def _w_cost(a):
    import cost_rule_sim as C
    return C._job(a)


def _w_two(a):
    import twogpu_sim as T
    load, key, w = a
    rate, n_win = T.LOADS[load]
    return (load,) + T._job((key, w, rate, n_win, 2))


def _w_conv(a):
    import conv_sim as CV
    load, key, s = a
    return (load,) + CV._job((key, s, CV.LOADS[load]))


def _w_seat(a):
    import seat_sim as S
    return S._job(a)


def _w_evict(a):
    import evict_sim as EV
    return EV._job(a)


def _w_drift(a):
    import drift_sim as DR
    return DR._job(a)


def pool_map(fn, jobs):
    with Pool(PROCS) as p:
        return list(p.imap_unordered(fn, jobs, chunksize=1))


# ===================================================================== results ===================================================================================
MAIN_CONDS = ["main", "k3", "k10", "tpot3", "rc_mid", "rc_off", "r0.300", "r0.375", "r0.469", "r0.659"]


def r_main():
    import ps_gate as G
    E = {n: json.loads((G.OUT / f"EVAL_{n}.json").read_text()) for n in MAIN_CONDS}
    jobs = [(n, e["arms"][lab], w) for n, e in E.items() for lab in ("P*", "N*") for w in e["windows"]]
    res = {}
    for n, k, w, r in pool_map(_w_main, jobs):
        res.setdefault(n, {}).setdefault(k, {})[w] = r
    out = {}
    for n, e in E.items():
        wins = e["windows"]
        a, b = res[n][e["arms"]["P*"]], res[n][e["arms"]["N*"]]
        rp = Repro()
        for lab, pw in (("P*", a), ("N*", b)):
            for w in wins:
                rp.eq(f"{lab} win {w} counts", {x: pw[w][x] for x in ("n", "ok_ttft", "ok_dec", "ok")}, {x: e["per_window"][lab][str(w)][x] for x in ("n", "ok_ttft", "ok_dec", "ok")})
        j = G.judge(a, b, wins, e["degenerate_F0_ttft"]["degenerate"])
        rp.eq("delta_ttft", j["delta_ttft"], e["delta_ttft"]); rp.eq("ci_ttft (registered interval)", j["ci_ttft"], e["ci_ttft"])
        rp.eq("delta_dec", j["delta_dec"], e["delta_dec"]); rp.eq("label_gate", j["label_gate"], e["label_gate"])
        for c in M.CLASS_NAMES:
            rp.eq(f"class {c}", {x: j["class"][c][x] for x in ("n", "eligible", "d_ttft", "d_dec", "ci_ttft")}, {x: e["class"][c][x] for x in ("n", "eligible", "d_ttft", "d_dec", "ci_ttft")})
        row = {"registered_label": e["label_gate"], "registered_criteria": e["criteria"], "windows": len(wins), "arms": {"P*": e["arms"]["P*"], "N*": e["arms"]["N*"]},
               "repro": rp.report()}
        if not rp.ok():
            row["status"] = "REPRO_FAIL"
            out[n] = row
            continue
        ci_dec = G.boot_ci(a, b, "ok_dec", wins)
        cells = [cell("1 Δ첫토큰 하한 > 0", pp_(j["delta_ttft"]), pp_ci(j["ci_ttft"]), 0.0, ">", "불통과-이득 없음", reg="lo"),
                 cell("2 Δ첫토큰 ≥ 3 %p", pp_(j["delta_ttft"]), pp_ci(j["ci_ttft"]), 3.0, ">=", "불통과-이득 없음", reg="point")]
        for c in M.CLASS_NAMES:
            if j["class"][c]["eligible"]:
                cells.append(cell(f"3 등급 {c} Δ첫토큰 ≥ −3", pp_(j["class"][c]["d_ttft"]), pp_ci(j["class"][c]["ci_ttft"]), -3.0, ">=", "불통과-등급 손실", n=j["class"][c]["n"]))
        cells.append(cell("4 decode 전체 Δ ≥ −3", pp_(j["delta_dec"]), pp_ci(ci_dec), -3.0, ">=", "불통과-가드레일"))
        for c in M.CLASS_NAMES:
            if j["class"][c]["eligible"]:
                cells.append(cell(f"4 decode 등급 {c} Δ ≥ −3", pp_(j["class"][c]["d_dec"]), pp_ci(G.boot_ci(a, b, "ok_dec", wins, c)), -3.0, ">=", "불통과-가드레일", n=j["class"][c]["n"]))
        if e["degenerate_F0_ttft"]["degenerate"]:
            lab = "판정 안 함 (F0 퇴화)"
        else:
            lab = combine(cells, "통과")
        if n == "r0.659":
            lab = f"규칙 적용 시 {lab} — 판정 아님(PREREG §8: 0.9 λsat 이상 판정 문장 금지)"
        sm = lambda pw, key: sum(pw[w][key] for w in wins) / sum(pw[w]["n"] for w in wins)  # noqa: E731
        itl = lambda pw: sum(pw[w]["attain_itl"] * pw[w]["n"] for w in wins) / sum(pw[w]["n"] for w in wins)  # noqa: E731
        row.update({"status": "OK", "cells": cells, "single_rule_label": lab, "n_cells_changed": changed_count(cells),
                    "descriptive": {"F0_ttft_point_validity": e["degenerate_F0_ttft"], "registered_t_interval_ttft_df15_pp": pp_ci(e["t_interval_ttft_descriptive"]),
                                    "attain_P*_N*": {"ttft": [sm(a, "ok_ttft"), sm(b, "ok_ttft")], "dec": [sm(a, "ok_dec"), sm(b, "ok_dec")], "ttft_and_cum (rev0)": [sm(a, "ok"), sm(b, "ok")],
                                                     "goodput_TTFT_and_ITLp95 (PD-mux 정의, 기술값)": [itl(a), itl(b)]}}})
        if len(wins) <= 8:                                      # small n: t interval of per-window differences, descriptive
            per = lambda key: [100 * (a[w][key] - b[w][key]) / a[w]["n"] for w in wins]  # noqa: E731
            row["descriptive"]["t_df%d" % (len(wins) - 1)] = {"Δ첫토큰": t_note(t_interval(per("ok_ttft")), 3.0, ">="), "Δdecode": t_note(t_interval(per("ok_dec")), -3.0, ">=")}
        if n == "main":
            row["decision_unit"] = {"registered": "관문 통과 → 엔진 작업 착수 근거", "single_rule": "관문 통과 → 엔진 작업 착수 근거" if lab == "통과" else f"관문 {lab}"}
            row["decision_unit_unchanged"] = lab == "통과"
        else:
            row["decision_unit"] = "기술값 조건 — 결정 단위 없음(PREREG §6.4)"
            row["decision_unit_unchanged"] = True
        out[n] = row
    return out


def r_gate_theta():
    import gate_theta_sim as GT
    import posthoc_engine_retune as PR
    reg = json.loads((HERE / "out_2026-12-17" / "GATE_THETA.json").read_text())
    labs = ["N3", "N6@1.0", "N6@2.0"]
    res = {}
    for lab, k, r in pool_map(_w_theta, [(l, k) for l in labs for k in PR.EVAL]):
        res.setdefault(lab, {})[k] = r
    import ps_gate as G
    W = PR.EVAL
    V = {l: GT.summ(res[l]) for l in labs}
    rp = Repro()
    for l in labs:
        for x in ("n", "ttft_attain", "dec_attain", "joint_attain", "goodput", "max_stall_p95", "ttft_p99"):
            rp.eq(f"eval {l} {x}", V[l][x], reg["eval"][l][x])
    D = {}
    for l in labs[1:]:
        D[l] = {m: {"d_pp": 100 * (V[l][f] - V["N3"][f]), "ci_pp": [100 * x for x in G.boot_ci(res[l], res["N3"], o, W)[:2]]} for m, f, o in (("ttft", "ttft_attain", "ok_ttft"), ("dec", "dec_attain", "ok_dec"))}
        for m in ("ttft", "dec"):
            rp.eq(f"eval_minus_N3 {l} {m}", D[l][m], {x: reg["eval_minus_N3"][l][m][x] for x in ("d_pp", "ci_pp")})
    row = {"registered_label": reg["verdict"], "picked_on_tune (registered selection, not a cell)": reg["picked_on_tune"], "repro": rp.report()}
    if not rp.ok():
        row["status"] = "REPRO_FAIL"
        return row
    mg = lambda l, s: M.percentile([x for w in s for x in res[l][w]["maxgap"]], 95)  # noqa: E731
    stall = {}
    for l in labs[1:]:
        stall[l] = cell(f"최대 멈춤 p95 {l} − N3 < 0", mg(l, W) - mg("N3", W), boot_stat(lambda s, l=l: mg(l, s) - mg("N3", s), W), 0.0, "<", unit="s")
    pick = reg["picked_on_tune"]
    g = lambda th: f"N6@{th}"  # noqa: E731
    gain = lambda th: [cell(f"{g(th)} 누적 차이 ≥ 3", D[g(th)]["dec"]["d_pp"], D[g(th)]["dec"]["ci_pp"], 3.0, ">="),  # noqa: E731
                       cell(f"{g(th)} 누적 하한 > 0", D[g(th)]["dec"]["d_pp"], D[g(th)]["dec"]["ci_pp"], 0.0, ">", reg="lo")]
    r1 = []
    if pick in (1.0, 2.0):
        r1 = gain(pick) + [cell(f"{g(pick)} 첫토큰 하한 > −3", D[g(pick)]["ttft"]["d_pp"], D[g(pick)]["ttft"]["ci_pp"], -3.0, ">", reg="lo"), stall[g(pick)]]
    t1 = kleene_and([x["label"] for x in r1]) if r1 else FAIL
    r2 = {th: gain(th) + [cell(f"{g(th)} 첫토큰 차이 ≤ −3", D[g(th)]["ttft"]["d_pp"], D[g(th)]["ttft"]["ci_pp"], -3.0, "<=")] for th in (1.0, 2.0)}
    t2 = kleene_or([kleene_and([x["label"] for x in v]) for v in r2.values()])
    r3 = {th: [cell(f"{g(th)} 누적 상한 < 3", D[g(th)]["dec"]["d_pp"], D[g(th)]["dec"]["ci_pp"], 3.0, "<", reg="hi")] for th in (1.0, 2.0)}
    t3 = kleene_and([x["label"] for v in r3.values() for x in v])
    lab = ladder([("기준값 문제", t1), ("맞바꿈", t2), ("방식의 한계", t3)], "미결")
    allc = r1 + [x for v in r2.values() for x in v] + [x for v in r3.values() for x in v]
    row.update({"status": "OK", "rungs": {"기준값 문제": {"truth": t1, "cells": r1}, "맞바꿈": {"truth": t2, "cells": r2}, "방식의 한계": {"truth": t3, "cells": r3}},
                "single_rule_label": lab, "n_cells_changed_rung1": changed_count(r1), "n_cells_changed_all": changed_count(allc),
                "ladder_reading": "위에서부터 먼저 맞는 것; 칸 3분은 Kleene AND/OR로 사다리 칸에 합침, UNRESOLVED 사다리 칸에서 멈춤(규칙 1의 4의 사다리 적용 — 해석 공시)",
                "decision_unit": {"registered": reg["verdict"], "single_rule": lab}, "decision_unit_unchanged": lab == reg["verdict"],
                "descriptive": {"max_stall_p95_s": {l: mg(l, W) for l in labs}, "stall_cells_other_threshold": stall}})
    return row


def r_cost_flags():
    import cost_rule_sim as C
    import posthoc_engine_retune as PR
    reg = json.loads((HERE / "out_2026-12-17" / "COST_RULE_eval_0.4394.json").read_text())
    arms = ("FP1", "FN", "N3")
    res = {}
    for a, w, r in pool_map(_w_cost, [("eval", a, w, 0.4394) for a in arms for w in PR.EVAL]):
        res.setdefault(a, {})[w] = r
    W = PR.EVAL
    S = {a: C.summ(res[a]) for a in arms}
    rp = Repro()
    for a in arms:
        for x in ("n", "joint", "ttft", "dec", "goodput", "ttft_p50", "ttft_p95", "ttft_p99", "class_n", "class_joint"):
            rp.eq(f"{a} {x}", S[a][x], reg["arms"][a][x])
    row = {"registered_flags": {"vs FN": reg["labels"]["Q1_flags_vs_FN"], "vs N3": reg["labels"]["Q1_flags_vs_N3"]}, "repro": rp.report(),
           "not_recomputed": {"Q1": reg["labels"]["Q1_preempt"], "Q2": reg["labels"]["Q2_formula_vs_tuned"], "why": "규칙 §3: Q1·Q2는 이미 구간 판정"}}
    if not rp.ok():
        row["status"] = "REPRO_FAIL"
        return row
    p99 = lambda a, s: M.percentile([x for w in s for x in res[a][w]["ttft"]], 99)  # noqa: E731
    att = lambda a, s, k: 100 * sum(res[a][w][k] for w in s) / sum(res[a][w]["n"] for w in s)  # noqa: E731

    def catt(a, s, c):
        n = sum(res[a][w]["class_n"][c] for w in s)
        return None if n == 0 else 100 * sum(res[a][w]["class_ok"][c] for w in s) / n

    def cdrop(ref, s, c):
        x, y = catt(ref, s, c), catt("FP1", s, c)
        return None if x is None or y is None else x - y
    comp = {}
    for ref in ("FN", "N3"):
        cells = [cell("첫토큰 p99 비율 ≤ 1.25", p99("FP1", W) / p99(ref, W), boot_stat(lambda s, ref=ref: p99("FP1", s) / p99(ref, s), W), 1.25, "<=", "켜짐", unit="×"),
                 cell("첫토큰 손실 ≤ 3 %p", att(ref, W, "ok_ttft") - att("FP1", W, "ok_ttft"), boot_stat(lambda s, ref=ref: att(ref, s, "ok_ttft") - att("FP1", s, "ok_ttft"), W), 3.0, "<=", "켜짐")]
        for c in M.CLASS_NAMES:
            if S["FP1"]["class_n"][c] >= 200:
                cells.append(cell(f"등급 {c} 둘 다 손실 ≤ 3 %p", cdrop(ref, W, c), boot_stat(lambda s, ref=ref, c=c: cdrop(ref, s, c), W), 3.0, "<=", "켜짐", n=S["FP1"]["class_n"][c]))
        for x in cells:
            x["display_cell"] = {PASS: "꺼짐", FAIL: "켜짐", UNRES: UNRES}[x["label"]]
            x["registered_display_cell"] = {PASS: "꺼짐", FAIL: "켜짐"}[x["registered_cell_label"]]
        dsp = display_state(cells)
        reg_on = any(x["registered_display_cell"] == "켜짐" for x in cells)
        comp[f"vs {ref}"] = {"cells": cells, "display": dsp, "registered_display": "켜짐" if reg_on else "꺼짐", "n_cells_changed": changed_count(cells),
                             "decision_unit_unchanged": (dsp["action"] != "없음") == reg_on}
    row.update({"status": "OK", "comparators": comp, "single_rule_label": {k: v["display"]["state"] for k, v in comp.items()},
                "decision_unit": {k: {"registered": "사용자에게 먼저 보임" if v["registered_display"] == "켜짐" else "없음", "single_rule": v["display"]["action"]} for k, v in comp.items()},
                "decision_unit_unchanged": all(v["decision_unit_unchanged"] for v in comp.values()),
                "note": "표시는 라벨이 아니라 '사용자에게 먼저 보임' 조치의 촉발 조건(규칙 §3); UNRESOLVED는 켜짐과 같은 조치(보완 3)"})
    return row


def _gain_block(a, b, units, base_ttft):
    """a, b = per-unit dicts with n / ok_ttft / ok_dec (the twogpu-style simulators).  Returns cells, label, small-n t notes and the NO_ROOM point value."""
    import ps_gate as G
    att = lambda pw, k: sum(pw[u][k] for u in units) / sum(pw[u]["n"] for u in units)  # noqa: E731
    d, ci = pp_(att(a, "ok_ttft") - att(b, "ok_ttft")), pp_ci(G.boot_ci(a, b, "ok_ttft", units))
    dd, cid = pp_(att(a, "ok_dec") - att(b, "ok_dec")), pp_ci(G.boot_ci(a, b, "ok_dec", units))
    cells = gain_cells(d, ci, dd, cid)
    per = lambda k: [100 * (a[u][k] / a[u]["n"] - b[u][k] / b[u]["n"]) for u in units]  # noqa: E731
    desc = {"no_room_point_qualifier (라벨 아님)": {"base_ttft": base_ttft, "base_ge_95": base_ttft >= 0.95}}
    if len(units) <= 8:
        desc[f"t_df{len(units) - 1} (기술값)"] = {"차이 ≥ 3": t_note(t_interval(per("ok_ttft")), 3.0, ">="), "하한 > 0": t_note(t_interval(per("ok_ttft")), 0.0, ">"),
                                                "decode Δ ≥ −3": t_note(t_interval(per("ok_dec")), -3.0, ">=")}
    return cells, combine(cells, "GAIN"), desc


def _cmp_repro(rp, tag, a, b, units, regc):
    import ps_gate as G
    att = lambda pw, k: sum(r[k] for r in pw.values()) / sum(r["n"] for r in pw.values())  # noqa: E731  (run 1 defect: summed over all units, KeyError on one-unit dicts)
    a, b = {u: a[u] for u in units}, {u: b[u] for u in units}
    rp.eq(f"{tag} d_ttft", att(a, "ok_ttft") - att(b, "ok_ttft"), regc["d_ttft"])
    rp.eq(f"{tag} ci_ttft (registered interval)", G.boot_ci(a, b, "ok_ttft", units), regc["ci_ttft"])
    rp.eq(f"{tag} d_dec", att(a, "ok_dec") - att(b, "ok_dec"), regc["d_dec"])
    rp.eq(f"{tag} per_window", [att({u: a[u]}, "ok_ttft") - att({u: b[u]}, "ok_ttft") for u in units], regc["per_window"])


def r_twogpu():
    import twogpu_sim as T
    loads = ("0.60", "0.75")
    reg = {l: json.loads((HERE / "out_2026-12-16" / f"TWOGPU_{l}.json").read_text()) for l in loads}
    jobs = [(l, reg[l]["best"][g], w) for l in loads for g in ("N6", "P", "P+move") for w in reg[l]["eval_windows"]]
    res = {}
    for l, k, w, r in pool_map(_w_two, jobs):
        res.setdefault(l, {}).setdefault(k, {})[w] = r
    out = {}
    for l in loads:
        o, ev = reg[l], reg[l]["eval_windows"]
        A = {g: res[l][o["best"][g]] for g in ("N6", "P", "P+move")}
        rp = Repro()
        for g in A:
            s = T.summ(A[g])
            for x in ("n", "ttft", "dec", "goodput"):
                rp.eq(f"{g} {x}", s[x], o["arms"][g][x])
        _cmp_repro(rp, "Q1", A["P"], A["N6"], ev, o["Q1_P_vs_N6"])
        _cmp_repro(rp, "Q2", A["P+move"], A["P"], ev, o["Q2_move_vs_P"])
        row = {"registered_labels": o["labels"], "units": f"평가 창 {len(ev)}", "repro": rp.report()}
        if not rp.ok():
            row["status"] = "REPRO_FAIL"
            out[l] = row
            continue
        q = {}
        for qn, (x, y) in (("Q1", ("P", "N6")), ("Q2", ("P+move", "P"))):
            cells, lab, desc = _gain_block(A[x], A[y], ev, o["arms"][y]["ttft"])
            q[qn] = {"cells": cells, "single_rule_label": lab, "registered_label": o["labels"][qn], "n_cells_changed": changed_count(cells), "descriptive": desc}
        row.update({"status": "OK", "questions": q})
        out[l] = row
    gain_any = lambda key: any(out[l].get("questions", {}).get(qn, {}).get(key) == "GAIN" for l in loads for qn in ("Q1", "Q2"))  # noqa: E731
    reg_any = any(reg[l]["labels"][qn] == "GAIN" for l in loads for qn in ("Q1", "Q2"))
    ok = all(out[l]["status"] == "OK" for l in loads)
    out["decision_unit"] = {"rule": "판정 부하 두 곳에서 Q1·Q2가 모두 GAIN이 아니면 2대 선점 중심 엔진 작업을 권하지 않음",
                            "registered": "권하지 않음" if not reg_any else "검토 근거", "single_rule": (("권하지 않음" if not gain_any("single_rule_label") else "검토 근거") if ok else "REPRO_FAIL")}
    out["decision_unit_unchanged"] = ok and (gain_any("single_rule_label") == reg_any)
    return out


def r_conv():
    import conv_sim as CV
    import twogpu_sim as T
    CV.trace()
    loads = ("0.60", "0.75")
    reg = {l: json.loads((HERE / "out_2026-12-16" / f"CONV_{l}.json").read_text()) for l in loads}
    need = sorted({g for ab in CV.QUESTIONS.values() for g in ab})
    jobs = [(l, reg[l]["best"][g], s) for l in loads for g in need for s in CV.EVAL]
    jobs = sorted(set(jobs))
    res = {}
    for l, k, s, r in pool_map(_w_conv, jobs):
        res.setdefault(l, {}).setdefault(k, {})[s] = r
    out = {}
    for l in loads:
        o = reg[l]
        A = {g: res[l][o["best"][g]] for g in need}
        rp = Repro()
        for g in need:
            s = T.summ(A[g])
            for x in ("n", "ttft", "dec", "goodput"):
                rp.eq(f"{g} {x}", s[x], o["arms"][g][x])
        for qn, (x, y) in CV.QUESTIONS.items():
            _cmp_repro(rp, qn, A[x], A[y], CV.EVAL, o["questions"][qn])
        row = {"registered_labels": o["labels"], "units": f"표본 {len(CV.EVAL)} (한 기록에서 뽑아 서로 겹침)", "repro": rp.report()}
        if not rp.ok():
            row["status"] = "REPRO_FAIL"
            out[l] = row
            continue
        q = {}
        for qn, (x, y) in CV.QUESTIONS.items():
            cells, lab, desc = _gain_block(A[x], A[y], CV.EVAL, o["arms"][y]["ttft"])
            q[qn] = {"cells": cells, "single_rule_label": lab, "registered_label": o["labels"][qn], "n_cells_changed": changed_count(cells), "descriptive": desc}
        row.update({"status": "OK", "questions": q})
        out[l] = row
    ok = all(out[l]["status"] == "OK" for l in loads)
    lab = lambda l, qn, src: (out[l]["questions"][qn]["single_rule_label"] if src == "single" else reg[l]["labels"][qn])  # noqa: E731

    def decide(src):
        q3 = any(lab(l, "Q3 answer-end states only", src) == "GAIN" for l in loads)
        q15 = any(lab(l, qn, src) == "GAIN" for l in loads for qn in ("Q1 preemption", "Q5 preemption with Q2 and Q3 in place"))
        return {"Q3 GAIN → 상태 위치 연구 후보": q3, "Q1·Q5 GAIN 있음(앞 판단 바꿈)": q15}
    out["decision_unit"] = {"registered": decide("reg"), "single_rule": decide("single") if ok else "REPRO_FAIL"}
    out["decision_unit_unchanged"] = ok and decide("reg") == decide("single")
    return out


def r_seats():
    import seat_sim as S
    import ps_gate as G
    import twogpu_sim as T
    reg = json.loads((HERE / "out_2026-12-16" / "SEATS.json").read_text())
    judged = [(o, l, r) for o in S.OUTS for l in S.LONG for r in (0.60, 0.75)]
    jobs = [(c, o, l, r, s) for (o, l, r) in judged for c in S.CAPS for s in S.SEEDS]
    res = dict(pool_map(_w_seat, jobs))
    regrow = {(x["out_mult"], x["long_share"], x["rho"]): x for x in reg["cells"]}
    cells_out, rp = [], Repro()
    pws = {}
    for (o, l, r) in judged:
        pw = {c: {s: res[(c, o, l, r, s)] for s in S.SEEDS} for c in S.CAPS}
        pws[(o, l, r)] = pw
        rg = regrow[(o, l, r)]
        for c in S.CAPS:
            for x in ("n", "ttft", "dec", "goodput"):
                rp.eq(f"{(o, l, r)} {c} {x}", {"n": sum(v["n"] for v in pw[c].values()), "ttft": T.att(pw[c]), "dec": T.att(pw[c], "ok_dec"), "goodput": T.att(pw[c], "ok_goodput")}[x], rg["arms"][c][x])
        for c in ("58", "116", "174"):
            nm = rg["arms"][c]["none_minus"]
            rp.eq(f"{(o, l, r)} {c} none_minus d", T.att(pw["none"]) - T.att(pw[c]), nm["d"])
            rp.eq(f"{(o, l, r)} {c} none_minus ci (registered interval)", G.boot_ci(pw["none"], pw[c], "ok_ttft", S.SEEDS), nm["ci"])
    row = {"registered": "2단계 진행(축출 비교, EVICT_RULES 대상 3칸)", "units": f"난수 {len(S.SEEDS)}", "repro": rp.report()}
    if not rp.ok():
        row["status"] = "REPRO_FAIL"
        return row
    lab174, n_changed = [], 0
    for (o, l, r) in judged:
        pw, rg = pws[(o, l, r)], regrow[(o, l, r)]
        caps = {}
        for c in ("58", "116", "174"):
            d, ci = pp_(T.att(pw["none"]) - T.att(pw[c])), pp_ci(G.boot_ci(pw["none"], pw[c], "ok_ttft", S.SEEDS))
            cs = [cell(f"부족 차이 ≥ 3 (none − {c})", d, ci, 3.0, ">="), cell(f"부족 하한 > 0 (none − {c})", d, ci, 0.0, ">", reg="lo")]
            sl = shortage_label(cs)
            per = [100 * (pw["none"][s]["ok_ttft"] - pw[c][s]["ok_ttft"]) / pw["none"][s]["n"] for s in S.SEEDS]
            caps[c] = {"cells": cs, "single_rule_label": sl, "registered_shortage": rg["arms"][c]["none_minus"]["shortage"],
                       "registered_label": "부족" if rg["arms"][c]["none_minus"]["shortage"] else "부족 없음", "t_df5 (기술값)": t_note(t_interval(per), 3.0, ">=")}
            n_changed += changed_count(cs)
            if c == "174":
                lab174.append(sl)
            if c in ("116", "174"):                       # registered stage-2 path "raising the cap costs > 3 pp decode": descriptive cell, outside amendment 2
                dd, cid = pp_(T.att(pw["58"], "ok_dec") - T.att(pw[c], "ok_dec")), pp_ci(G.boot_ci(pw["58"], pw[c], "ok_dec", S.SEEDS))
                caps[c]["decode_loss_cell_58_minus_cap (보완 2 결합 밖, 기술)"] = cell(f"decode 손실 58 − {c} ≤ 3", dd, cid, 3.0, "<=")
        cells_out.append({"out_mult": o, "long_share": l, "rho": r, "caps": caps})
    stage = seats_stage(lab174)
    row.update({"status": "OK", "cells": cells_out, "single_rule_label": stage, "n_cells_changed": n_changed,
                "n_cells_174_unresolved": sum(1 for x in lab174 if x == UNRES), "n_cells_174_shortage": sum(1 for x in lab174 if x == "부족"),
                "decision_unit": {"registered": "2단계 진행", "single_rule": stage}, "decision_unit_unchanged": stage == "2단계 진행"})
    return row


def r_evict():
    import evict_sim as EV
    import twogpu_sim as T
    reg = json.loads((HERE / "out_2026-12-16" / "EVICT.json").read_text())
    groups = ("best non-preemptive", "evict+recompute", "evict+host")
    jobs = sorted({(json.dumps(x["arms"][g]["spec"], sort_keys=True), tuple(x["cell"]), s) for x in reg["cells"] for g in groups for s in EV.EVAL}, key=str)
    res = dict(pool_map(_w_evict, jobs))
    out, n_changed, rp = [], 0, Repro()
    for x in reg["cells"]:
        cl = tuple(x["cell"])
        pw = {g: {s: res[(json.dumps(x["arms"][g]["spec"], sort_keys=True), cl, s)] for s in EV.EVAL} for g in groups}
        for g in groups:
            rp.eq(f"{cl} {g} ttft", T.att(pw[g]), x["arms"][g]["ttft"]); rp.eq(f"{cl} {g} dec", T.att(pw[g], "ok_dec"), x["arms"][g]["dec"])
        for g in ("evict+recompute", "evict+host"):
            _cmp_repro(rp, f"{cl} {g}", pw[g], pw["best non-preemptive"], EV.EVAL, x["cmp"][g])
        out.append((x, cl, pw))
    row = {"registered_labels": {str(x["cell"]): x["labels"] for x in reg["cells"]}, "units": f"난수 {len(EV.EVAL)}", "repro": rp.report()}
    if not rp.ok():
        row["status"] = "REPRO_FAIL"
        return row
    cells = []
    for x, cl, pw in out:
        q = {}
        for g in ("evict+recompute", "evict+host"):
            cs, lab, desc = _gain_block(pw[g], pw["best non-preemptive"], EV.EVAL, x["arms"]["best non-preemptive"]["ttft"])
            q[g] = {"cells": cs, "single_rule_label": lab, "registered_label": x["labels"][g], "n_cells_changed": changed_count(cs), "descriptive": desc}
            n_changed += changed_count(cs)
        cells.append({"cell": list(cl), "arms": q})
    gain = any(v["single_rule_label"] == "GAIN" for c in cells for v in c["arms"].values())
    row.update({"status": "OK", "cells": cells, "n_cells_changed": n_changed,
                "decision_unit": {"registered": "후보를 접는다", "single_rule": "후보를 접는다" if not gain else "GAIN 칸 있음 → 긴 응답 기록 확인"}, "decision_unit_unchanged": not gain})
    return row


def r_drift():
    import drift_sim as DR                      # patches twogpu_sim.route for 'A<w>' routers only (others delegate unchanged); imported last
    import twogpu_sim as T
    reg = json.loads((HERE / "out_2026-12-16" / "DRIFT.json").read_text())
    judged = [x for x in reg["cells"] if x["scenario"] in ("slow", "fast")]
    jobs = sorted({(x["picks"][g], x["scenario"], x["rho"], s) for x in judged for g in ("N6", "P") for s in DR.EVAL})
    res = {}
    with Pool(PROCS) as p:
        for a, r in p.imap_unordered(_w_drift, jobs, chunksize=1):
            res[a] = r
    rp, outs = Repro(), []
    Q = "Q1 P - N6, each with its best routing"
    for x in judged:
        pw = {g: {s: res[(x["picks"][g], x["scenario"], x["rho"], s)] for s in DR.EVAL} for g in ("N6", "P")}
        for g in ("N6", "P"):
            rp.eq(f"{x['scenario']} {x['rho']} {g} ttft", T.att(pw[g]), x["arms"][g]["ttft"]); rp.eq(f"{x['scenario']} {x['rho']} {g} dec", T.att(pw[g], "ok_dec"), x["arms"][g]["dec"])
        _cmp_repro(rp, f"{x['scenario']} {x['rho']} Q1", pw["P"], pw["N6"], DR.EVAL, x["cmp"][Q])
        outs.append((x, pw))
    row = {"registered_labels": {f"{x['scenario']} {x['rho']}": x["label"] for x in judged}, "units": f"난수 {len(DR.EVAL)}", "repro": rp.report()}
    if not rp.ok():
        row["status"] = "REPRO_FAIL"
        return row
    cells, n_changed = [], 0
    for x, pw in outs:
        cs, lab, desc = _gain_block(pw["P"], pw["N6"], DR.EVAL, x["arms"]["N6"]["ttft"])
        cells.append({"scenario": x["scenario"], "rho": x["rho"], "cells": cs, "single_rule_label": lab, "registered_label": x["label"], "n_cells_changed": changed_count(cs), "descriptive": desc})
        n_changed += changed_count(cs)
    gain = any(c["single_rule_label"] == "GAIN" for c in cells)
    row.update({"status": "OK", "cells": cells, "n_cells_changed": n_changed,
                "decision_unit": {"registered": "네 칸 GAIN 없음 → 선점을 논문 중심으로 권하지 않음", "single_rule": "네 칸 GAIN 없음 → 선점을 논문 중심으로 권하지 않음" if not gain else "GAIN 칸 있음"},
                "decision_unit_unchanged": not gain})
    return row


def r_serve():
    import sv_analyze as SV
    import sv_spec as VS
    regp = HERE.parent / "preempt_engine" / "SV_COMPARE_2026-12-17.json"
    reg = json.loads(regp.read_text())
    pa, pb = (ROOT / reg["attempts"][p][0]["path"] for p in ("A", "B"))
    res = SV.compare(pa, pb, VS.BOOT_REPS)
    d, rd = res.get("decision") or {}, reg["decision"]
    rp = Repro()
    rp.eq("verdict", res.get("verdict"), reg["verdict"])
    for k in ("n_rounds", "per_round_delta_pp", "delta_mean_pp", "delta_sd_pp", "t_ci_df3_pp", "gain_label", "verdict", "pooled_ttft_attain", "pooled_dec_attain", "decode_loss_overall_pp",
              "ttft_class_loss_fail", "harm_flags", "bootstrap_ci_pp_descriptive", "degenerate_check"):
        rp.eq(f"decision.{k}", d.get(k), rd[k])
    for c in M.CLASS_NAMES:
        rp.eq(f"class {c}", {x: d.get("class", {}).get(c, {}).get(x) for x in ("n", "eligible", "ttft_loss_pp", "joint_loss_pp", "dec_loss_pp")}, {x: rd["class"][c][x] for x in ("n", "eligible", "ttft_loss_pp", "joint_loss_pp", "dec_loss_pp")})
    regr = {R["round"]: R for R in reg["rounds"]}
    for R in res.get("rounds", []):
        if R["validity"]["valid"]:
            for a in R["met"]:
                rp.eq(f"round {R['round']} {a} counts", {x: R["met"][a][x] for x in ("n", "ok_ttft", "ok_dec", "ok_joint_strict")}, {x: regr[R["round"]]["met"][a][x] for x in ("n", "ok_ttft", "ok_dec", "ok_joint_strict")})
    row = {"registered_label": reg["verdict"], "units": "라운드 4 (t, df 3)", "repro": rp.report()}
    if not rp.ok():
        row["status"] = "REPRO_FAIL"
        return row
    valid = sorted([R for R in res["rounds"] if R["validity"]["valid"]], key=lambda R: R["round"])
    tci = d["t_ci_df3_pp"]
    gain = [cell("이득 차이 ≥ 3 %p (라운드 평균 Δ)", d["delta_mean_pp"], tci, 3.0, ">=", "FAIL_NO_GAIN", reg="point"),
            cell("이득 하한 > 0", d["delta_mean_pp"], tci, 0.0, ">", "FAIL_NO_GAIN", reg="lo")]
    if d["degenerate_check"] == "degenerate":
        lab = "NO_VERDICT_DEGENERATE"
    else:
        lab = combine(gain, "GAIN")
        if lab == "GAIN":
            lab = "GAIN — 보완 5: 최종 라벨은 이득 칸, 손해 칸 결합 미정의(사용자 결정)"

    def per_round(fn):
        return [fn(R["met"]["N6"], R["met"]["P"]) for R in valid]
    harm = []
    for c in M.CLASS_NAMES:
        if d["class"][c]["eligible"]:
            v = per_round(lambda a, b, c=c: 100 * (a["ok_ttft_class"][c] / a["class_n"][c] - b["ok_ttft_class"][c] / b["class_n"][c]))
            t = t_interval(v)
            harm.append(cell(f"등급 {c} 첫토큰 손실 ≤ 3 (N6 − P)", d["class"][c]["ttft_loss_pp"], [t["lo"], t["hi"]], 3.0, "<=", "손해", per_round=v, t_center=t["mean"], n=d["class"][c]["n"]))
    v = per_round(lambda a, b: 100 * (a["ok_dec"] / a["n"] - b["ok_dec"] / b["n"]))
    t = t_interval(v)
    harm.append(cell("전체 누적 손실 ≤ 3 (N6 − P)", d["decode_loss_overall_pp"], [t["lo"], t["hi"]], 3.0, "<=", "손해", per_round=v, t_center=t["mean"]))
    for c in M.CLASS_NAMES:
        if d["class"][c]["eligible"]:
            v = per_round(lambda a, b, c=c: 100 * (a["ok_joint_strict_class"][c] / a["class_n"][c] - b["ok_joint_strict_class"][c] / b["class_n"][c]))
            t = t_interval(v)
            harm.append(cell(f"등급 {c} 둘 다 손실 ≤ 3 (N6 − P)", d["class"][c]["joint_loss_pp"], [t["lo"], t["hi"]], 3.0, "<=", "손해", per_round=v, t_center=t["mean"], n=d["class"][c]["n"]))
    row.update({"status": "OK", "gain_cells": gain, "harm_cells (칸 라벨만, 결합 밖 — 보완 5)": harm, "single_rule_label": lab,
                "n_cells_changed": changed_count(gain) + changed_count(harm), "n_harm_cells": len(harm),
                "note": "손해 칸의 점은 등록 합산값, 구간은 라운드별 손실의 t(df 3); 둘의 중심은 다를 수 있다(t_center).",
                "decision_unit": {"registered": reg["verdict"], "single_rule": lab}, "decision_unit_unchanged": lab == reg["verdict"],
                "substrate (기술, sv_analyze.substrate 그대로)": res.get("substrate")})
    return row


def r_fcfs_distance():
    """Not recomputed (rule sec 3): descriptive distance table, point vs threshold."""
    cal = json.loads((HERE / "out_2026-12-14" / "calib_job3.json").read_text())
    rows = []
    for nm in ("f0.6_s1", "f0.6_s2", "f0.9_s1", "f0.9_s2"):
        c = cal["cells"][nm]
        cm = c["cmp"]
        cls = {k: abs(v["p95_ratio"] - 1) for k, v in cm["class"].items() if v["n"] >= 30}
        rows.append({"cell": nm, "(i) |p95비 − 1| ≤ 0.15": {"point": abs(cm["p95_ratio"] - 1), "c": 0.15, "margin": 0.15 - abs(cm["p95_ratio"] - 1)},
                     "(ii) rel|d| 중앙 ≤ 0.15": {"point": cm["rel_diff_median"], "c": 0.15, "margin": 0.15 - cm["rel_diff_median"]},
                     "(iii) Spearman ≥ 0.90": {"point": cm["spearman"], "c": 0.90, "margin": cm["spearman"] - 0.90},
                     "(iv) 등급 |p95비 − 1| ≤ 0.20 (n≥30, 최악)": {"point": max(cls.values()), "c": 0.20, "margin": 0.20 - max(cls.values())},
                     "(v) cap 비율 차 ≤ 0.10, 완료 같음": {"point": abs(c["cap_frac_sim"] - c["cap_frac_obs"]), "c": 0.10, "margin": 0.10 - abs(c["cap_frac_sim"] - c["cap_frac_obs"]),
                                                     "completed_equal": cm["completed_sim"] == cm["completed_obs"]}})
    return {"status": "NOT_RECOMPUTED", "registered_label": "PASS", "single_rule_label": None, "reason": "구간 방법 미등록 · 독립 단위 정의 없음(규칙 §3) — 점과 문턱의 거리 표만(A-4)",
            "distance_table": rows, "decision_unit_unchanged": True}


STEPS = [("RESULT_PREEMPT_SIM main + 기술값 9조건", r_main), ("RESULT_GATE_THETA", r_gate_theta), ("RESULT_COST_RULE 표시", r_cost_flags), ("RESULT_TWOGPU", r_twogpu),
         ("CONV_*", r_conv), ("RESULT_SEATS", r_seats), ("RESULT_EVICT", r_evict), ("RESULT_DRIFT", r_drift), ("RESULT_SERVE_pb_vs_n6", r_serve),
         ("GATE_RESULT_2026-12-14 (FCFS 보정)", r_fcfs_distance)]


def _git(*a):
    return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True).stdout.strip()


def main():
    if OUT.exists():
        sys.exit(f"refuse: {OUT} exists (one run)")
    rule = HERE / "RELABEL_RULE_single_interval_2026-12-18.html"
    if _git("status", "--porcelain", "--", str(rule)) or not _git("log", "-1", "--format=%h", "--", str(rule)):
        sys.exit("refuse: rule file must be committed and unmodified")
    t0 = time.time()
    out = {"label": HEADER, "rule": {"file": rule.name, "commits": ["8d943c3c", "577a9ef2"], "rule_last_commit": _git("log", "-1", "--format=%h", "--", str(rule))},
           "head": _git("rev-parse", "--short", "HEAD"), "started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "caveats": CAVEATS,
           "not_recomputed": {"Q1·Q2 (비용 식)": "이미 구간 판정(Q1 GAIN, Q2 NOT_WORSE×2) — 규칙 §3", "PG/PGU 정확성": "추정량 없는 정확성 판정 — 규칙 §3",
                              "TWOGPU·CONV 0.90, DRIFT 고정 구성": "등록상 기술값(판정 밖) — 라벨 대상 아님"},
           "results": {}, "step_seconds": {}}
    for name, fn in STEPS:
        ts = time.time()
        try:
            out["results"][name] = fn()
        except Exception:                                  # noqa: BLE001 — one step failing must not hide the others; no label for it
            out["results"][name] = {"status": "ERROR", "traceback": traceback.format_exc()}
        out["step_seconds"][name] = round(time.time() - ts, 1)
        print(f"{name}: {round(time.time() - ts, 1)} s", flush=True)
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    print("elapsed", out["elapsed_s"], "s ->", OUT)


if __name__ == "__main__":
    main()
