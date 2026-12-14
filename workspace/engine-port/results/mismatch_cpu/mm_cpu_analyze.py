#!/usr/bin/env python3
"""CPU 재분석·미감사·인용 불가 — 동시 요청 출력 불일치(선점 없음)를 기존 원자료로 좁힌다.

입력: xfer_grid Job pdmux-xfer-grid-e6ccbb4-20261201104622 raw (mm_cpu_load.py), 보조 자료(mm_cpu_secondary.py).
출력: MISMATCH_CPU_2026-12-14.json (같은 디렉터리).
모든 값에 [측정] / [유도] 표시를 단다.  사후 탐색이다(사전 등록 없음): 결과는 가설과 "맞는다 / 안 맞는다 / 가를 수 없다"로만 쓴다.

용어(보고서와 동일)
  prefill 크기   = 그 요청이 들어간 prefill 묶음의 요청 수 n (1..4, 4k 프롬프트라 토큰 수 = 4096 n) [유도: 로그 시각 묶기, xg_analyze.batch_membership]
  prefill 등급   = n==4 이면 '4개', 1..3 이면 '1-3개' (아래 표 A3에서 데이터가 이렇게 나눈다 — 사후 구분)
  decode 경로    = 위치 1..15 를 만든 decode 걸음마다의 실제 묶음 요청 수(#running-req) 줄 [유도: 로그 순서, mm_cpu_load.decode_windows]
  logprob 차이   = 두 실행이 같은 앞 토큰을 낸 자리에서, 고른 토큰의 logprob 차의 절댓값(rep 3 만 있음) [측정값의 차]
"""
from __future__ import annotations

import collections
import itertools
import json
import os
import statistics as st
import sys
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import mm_cpu_load as M  # noqa: E402

A, G = M.A, M.G
LABEL = "CPU 재분석·미감사·인용 불가"
OUT = HERE / "MISMATCH_CPU_2026-12-14.json"


def pf_class(n):
    return None if n is None else ("4개" if n == 4 else "1-3개")


def mode_ids(R, mode):
    return sorted(k for k, v in R.items() if v["mode"] == mode)


def fisher(a, b, c, d):
    """[[a,b],[c,d]] 양측 Fisher 정확 검정.  쌍은 서로 독립이 아니다(같은 프롬프트가 3쌍에 나옴): p 값은 기술용."""
    odds, p = fisher_exact([[a, b], [c, d]])
    return {"table": [[a, b], [c, d]], "p_two_sided": p, "odds_ratio": (None if odds != odds or odds == float("inf") else odds), "odds_inf": odds == float("inf")}


# ------------------------------------------------------------------ 1. 재현 -------------------------------------------------------------
def reproduce(boots, R):
    mm = A.analyze_mm(boots, True)
    out = {"tag": "[측정] 봉인 함수 xg_analyze.analyze_mm 그대로", "pair_sums_rep1": mm["pair_sums"], "labels": mm["labels"]["labels"],
           "first_diff_positions_rep1": {m: mm["modes"][m]["first_diff_positions_rep1"] for m in "UD"},
           "token_pairs_rep1": {m: mm["modes"][m]["first_diff_token_pairs_rep1"] for m in "UD"},
           "within_boot_rep1_vs_rep2": {m: {b: [v["n_diff"], v["n"]] for b, v in mm["modes"][m]["within_boot_rep1_vs_rep2"].items()} for m in "UD"},
           "concurrent_vs_serial_same_boot": {m: {b: [v["n_diff"], v["n"]] for b, v in mm["modes"][m]["concurrent_vs_serial"].items()} for m in "UD"},
           "close_call": {m: {k: v for k, v in mm["modes"][m]["close_call"].items() if k != "rows"} for m in "UD"},
           "close_call_rows": {m: mm["modes"][m]["close_call"]["rows"] for m in "UD"}}
    serial = {}
    for kind, mode in (("U", "unified"), ("D", "disagg")):
        ids = mode_ids(R, mode)
        reqs = {i: A.mm_requests(boots[i]["events"]) for i in ids}
        rows = []
        for x, y in A.pair_set(ids):
            c = A.compare_outputs(A.rep_outputs(reqs[x], "serial"), A.rep_outputs(reqs[y], "serial"))
            rows.append([x, y, c["n_diff"], c["n"]])
        serial[kind] = rows
    out["serial_across_boots"] = serial
    # 한 번에 하나씩: 통합 vs 분리 (서로 다른 GPU·서버 — 참고용)
    xu = [A.mm_requests(boots[i]["events"]) for i in mode_ids(R, "unified")]
    xd = [A.mm_requests(boots[i]["events"]) for i in mode_ids(R, "disagg")]
    cm = [A.compare_outputs(A.rep_outputs(a, "serial"), A.rep_outputs(b, "serial")) for a in xu for b in xd]
    out["serial_unified_vs_disagg"] = {"n_diff": sum(c["n_diff"] for c in cm), "n": sum(c["n"] for c in cm), "n_pairs": len(cm),
                                       "tag": "[측정] 통합 3 boot x 분리 3 boot 의 한 번에 하나씩 출력 비교(prefill 1개·decode 1개 경로가 두 모드에서 같다)"}
    ok = (mm["pair_sums"]["U"]["n_diff"], mm["pair_sums"]["U"]["n"], mm["pair_sums"]["D"]["n_diff"], mm["pair_sums"]["D"]["n"]) == (18, 240, 40, 240)
    ok = ok and sum(r[2] for r in serial["U"]) == 0 and sum(r[2] for r in serial["D"]) == 0
    out["reproduced_18_40_0"] = ok
    return out, mm


# ------------------------------------------------------------------ 2. prefill 묶음 구성 --------------------------------------------------
def composition(R):
    out = {"tag": "[유도] prefill 묶음 = 서버 로그 요청 시각 2 ms 묶기(xg_analyze.group_batches); 불일치 = [측정] 첫 16 토큰 비교"}
    for mode in ("unified", "disagg"):
        ids = mode_ids(R, mode)
        o = {}
        # (a) boot 쌍, rep 1/2/3 각각: n 쌍별 불일치
        for rep in (1, 2, 3):
            by_npair, by_cls, by_mem = collections.Counter(), collections.Counter(), collections.Counter()
            for x, y in itertools.combinations(ids, 2):
                for k, a in R[x]["rows"].items():
                    if k[0] != rep:
                        continue
                    c = R[y]["rows"][k]
                    d = A.first_diff(a["out_ids"], c["out_ids"]) is not None
                    np_ = "-".join(map(str, sorted((a["pf_n"], c["pf_n"]))))
                    by_npair[(np_, d)] += 1
                    by_cls[(pf_class(a["pf_n"]) == pf_class(c["pf_n"]), d)] += 1
                    by_mem[(a["pf_members"] == c["pf_members"], d)] += 1
            o[f"boot_pairs_rep{rep}"] = {
                "by_n_pair": {k: {"mismatch": by_npair[(k, True)], "n": by_npair[(k, True)] + by_npair[(k, False)]} for k in sorted({k for k, _ in by_npair})},
                "same_class": {"mismatch": by_cls[(True, True)], "n": by_cls[(True, True)] + by_cls[(True, False)]},
                "diff_class": {"mismatch": by_cls[(False, True)], "n": by_cls[(False, True)] + by_cls[(False, False)]},
                "same_members": {"mismatch": by_mem[(True, True)], "n": by_mem[(True, True)] + by_mem[(True, False)]},
                "fisher_class_vs_mismatch": fisher(by_cls[(False, True)], by_cls[(False, False)], by_cls[(True, True)], by_cls[(True, False)]),
            }
        # (b) 같은 boot rep1 vs rep2
        cls = collections.Counter()
        for b in ids:
            for k, a in R[b]["rows"].items():
                if k[0] != 1:
                    continue
                c = R[b]["rows"][(2,) + k[1:]]
                d = A.first_diff(a["out_ids"], c["out_ids"]) is not None
                cls[(pf_class(a["pf_n"]) == pf_class(c["pf_n"]), a["pf_members"] == c["pf_members"], d)] += 1
        o["within_boot_rep1_vs_rep2"] = {f"same_class={sc}|same_members={sm}": {"mismatch": cls[(sc, sm, True)], "n": cls[(sc, sm, True)] + cls[(sc, sm, False)]}
                                         for sc in (True, False) for sm in (True, False) if cls[(sc, sm, True)] + cls[(sc, sm, False)]}
        # (c) 같은 boot rep1(동시) vs serial: 자기 prefill 크기별
        cs = collections.Counter()
        for b in ids:
            for k, a in R[b]["rows"].items():
                if k[0] != 1:
                    continue
                s = R[b]["rows"][("serial",) + k[1:]]
                cs[(a["pf_n"], A.first_diff(a["out_ids"], s["out_ids"]) is not None)] += 1
        o["concurrent_rep1_vs_serial_by_own_n"] = {str(n): {"mismatch": cs[(n, True)], "n": cs[(n, True)] + cs[(n, False)]} for n in sorted({n for n, _ in cs})}
        # (d) 자기 prefill 크기 분포
        o["own_n_hist_rep1"] = {b: dict(collections.Counter(str(r["pf_n"]) for k, r in R[b]["rows"].items() if k[0] == 1)) for b in ids}
        out[mode] = o
    return out


# ------------------------------------------------------------------ 3. decode 경로 ------------------------------------------------------
def decode_paths(R):
    out = {"tag": "[유도] 요청별 위치 1..15 의 decode 묶음 요청 수(로그 순서 재구성). 패딩 graph 크기 = 잡아 둔 graph 크기 중 그 수 이상인 가장 작은 값"}
    for mode in ("unified", "disagg"):
        ids = mode_ids(R, mode)
        o = {}
        hist = collections.Counter()
        for b in ids:
            for k, r in R[b]["rows"].items():
                if k[0] == "serial":
                    hist[("serial", tuple(sorted(set(r["dec_running"]))))] += 1
                else:
                    hist[("concurrent", tuple(sorted(set(r["dec_running"]))))] += 1
        o["running_sets"] = {f"{a}|{list(b)}": n for (a, b), n in sorted(hist.items(), key=lambda kv: -kv[1])}
        # 불일치 쌍(rep1/2): 첫 차이 위치 p 앞(위치 1..p 를 만든 걸음)에서 decode 경로가 달랐는가, p 걸음 자체에서 달랐는가 — vs 불일치 없는 쌍(같은 위치 분포로 비교)
        rows = []
        for rep in (1, 2):
            for x, y in itertools.combinations(ids, 2):
                for k, a in R[x]["rows"].items():
                    if k[0] != rep:
                        continue
                    c = R[y]["rows"][k]
                    p = A.first_diff(a["out_ids"], c["out_ids"])
                    first_dec = next((q + 1 for q in range(15) if a["dec_running"][q] != c["dec_running"][q]), None)   # 첫 차이 decode 걸음이 만든 위치
                    first_pad = next((q + 1 for q in range(15) if a["dec_padded"][q] != c["dec_padded"][q]), None)
                    rows.append({"rep": rep, "pair": [x, y], "key": list(k[1:]), "p": p, "same_class": pf_class(a["pf_n"]) == pf_class(c["pf_n"]),
                                 "first_dec_diff_pos": first_dec, "first_pad_diff_pos": first_pad,
                                 "step_p_differs": (p is not None and p >= 1 and a["dec_running"][p - 1] != c["dec_running"][p - 1]),
                                 "drop_at_p": (p is not None and p >= 2 and (a["dec_running"][p - 1] < a["dec_running"][p - 2] or c["dec_running"][p - 1] < c["dec_running"][p - 2]))})
        mis = [r for r in rows if r["p"] is not None]
        o["n_pairs"] = len(rows)
        o["n_mismatch"] = len(mis)
        # 설명 원천: prefill 등급 차이(모든 위치에 영향) 또는 위치 p 이전의 decode 경로 차이
        def src(r):
            if not r["same_class"]:
                return "prefill 등급 다름"
            if r["first_dec_diff_pos"] is not None and (r["p"] is None or r["first_dec_diff_pos"] <= r["p"]):
                return "prefill 등급 같음·decode 경로 p 이전에 다름"
            if r["first_dec_diff_pos"] is not None:
                return "prefill 등급 같음·decode 경로 p 이후에만 다름"
            return "prefill 등급 같음·decode 경로 같음"
        tab = collections.Counter((src(r), r["p"] is not None) for r in rows)
        o["mismatch_by_source"] = {s: {"mismatch": tab[(s, True)], "n": tab[(s, True)] + tab[(s, False)]} for s in sorted({s for s, _ in tab})}
        # 같은 prefill 등급만: decode 경로(1..15 어디든) 다름 vs 같음 x 불일치 — Fisher
        sc = [r for r in rows if r["same_class"]]
        a_ = sum(1 for r in sc if r["first_dec_diff_pos"] is not None and r["p"] is not None)
        b_ = sum(1 for r in sc if r["first_dec_diff_pos"] is not None and r["p"] is None)
        c_ = sum(1 for r in sc if r["first_dec_diff_pos"] is None and r["p"] is not None)
        d_ = sum(1 for r in sc if r["first_dec_diff_pos"] is None and r["p"] is None)
        o["same_class_decode_diff_vs_mismatch"] = fisher(a_, b_, c_, d_) if (a_ + b_) and (c_ + d_) else {"table": [[a_, b_], [c_, d_]], "p_two_sided": None}
        # 위치 일치 검정: 불일치 p 에서 그 걸음의 묶음 수가 두 실행 간 달랐던 비율 vs 같은 p 의 불일치 없는 쌍(귀무)
        pos_tab = []
        for p in sorted({r["p"] for r in mis if r["p"] and r["p"] >= 1}):
            m_ = [r for r in mis if r["p"] == p]
            null = [r for r in rows if r["p"] is None]
            m_k = sum(1 for r in m_ if r["step_p_differs"])
            n_k = sum(1 for r in null if R[r["pair"][0]]["rows"][(r["rep"],) + tuple(r["key"])]["dec_running"][p - 1] != R[r["pair"][1]]["rows"][(r["rep"],) + tuple(r["key"])]["dec_running"][p - 1])
            pos_tab.append({"p": p, "mismatch_n": len(m_), "mismatch_step_differs": m_k, "null_n": len(null), "null_step_differs": n_k,
                            "fisher": fisher(m_k, len(m_) - m_k, n_k, len(null) - n_k)})
        o["step_at_p_differs_vs_null"] = pos_tab
        o["mismatch_drop_at_p"] = sum(1 for r in mis if r["drop_at_p"])
        o["rows_mismatch"] = mis
        out[mode] = o
    return out


# ------------------------------------------------------------------ 4. logprob 같음/다름 -------------------------------------------------
def logprob_identity(R):
    """rep 3 boot 쌍.  같은 앞 토큰을 낸 자리마다 고른 토큰 logprob 이 비트 단위로 같은가.  [측정값의 비교]  분류 기준(prefill 크기·decode 경로)은 [유도]."""
    out = {"tag": "[측정] rep3 logprob(float32→JSON) 비교; 분류는 [유도]"}
    deltas_nz = []
    for mode in ("unified", "disagg"):
        ids = mode_ids(R, mode)
        pos0 = collections.Counter()
        pos_ge1 = collections.Counter()
        first_step = collections.Counter()
        idx = collections.Counter()
        for x, y in itertools.combinations(ids, 2):
            for k, a in R[x]["rows"].items():
                if k[0] != 3:
                    continue
                c = R[y]["rows"][k]
                d0 = a["lp_tok"][0][0] != c["lp_tok"][0][0]
                pos0[("-".join(map(str, sorted((a["pf_n"], c["pf_n"])))), d0)] += 1
                if a["pf_n"] == c["pf_n"]:
                    idx[(a["pf_idx"] == c["pf_idx"], a["pf_members"] == c["pf_members"], d0)] += 1
                for p in range(1, 16):
                    if a["out_ids"][:p + 1] != c["out_ids"][:p + 1]:
                        break
                    dl = abs(a["lp_tok"][p][0] - c["lp_tok"][p][0])
                    same_cls = pf_class(a["pf_n"]) == pf_class(c["pf_n"])
                    raw_same = a["dec_running"][:p] == c["dec_running"][:p]
                    pad_same = a["dec_padded"][:p] == c["dec_padded"][:p]
                    dec = "decode 경로 같음" if raw_same else ("묶음 수 다름·패딩 graph 같음" if pad_same else "패딩 graph 도 다름")
                    pos_ge1[("prefill 등급 같음" if same_cls else "prefill 등급 다름", dec, dl != 0)] += 1
                    if dl != 0:
                        deltas_nz.append({"mode": mode, "p": p, "delta": dl, "same_cls": same_cls, "dec": dec})
                if a["pf_n"] == c["pf_n"] and not d0:
                    for q in range(15):
                        if a["dec_running"][q] != c["dec_running"][q]:
                            p = q + 1
                            if a["out_ids"][:p + 1] == c["out_ids"][:p + 1]:
                                first_step[("-".join(map(str, sorted((a["dec_running"][q], c["dec_running"][q])))),
                                            M.padded(a["dec_running"][q]) == M.padded(c["dec_running"][q]),
                                            a["lp_tok"][p][0] != c["lp_tok"][p][0])] += 1
                            break
        out[mode] = {
            "pos0_by_n_pair": {k: {"differ": pos0[(k, True)], "same": pos0[(k, False)]} for k in sorted({k for k, _ in pos0})},
            "pos0_same_n_by_order_members": {f"same_idx={i}|same_members={m}": {"differ": idx[(i, m, True)], "same": idx[(i, m, False)]}
                                             for i in (True, False) for m in (True, False) if idx[(i, m, True)] + idx[(i, m, False)]},
            "pos_ge1": {f"{a}|{b}": {"differ": pos_ge1[(a, b, True)], "same": pos_ge1[(a, b, False)]} for a, b in sorted({(a, b) for a, b, _ in pos_ge1})},
            "first_differing_decode_step_same_prefill_n": {f"묶음 수 {k}|패딩 같음={pd}": {"differ": first_step[(k, pd, True)], "same": first_step[(k, pd, False)]}
                                                           for k, pd in sorted({(k, pd) for k, pd, _ in first_step})},
        }
    # 통합 vs 분리 위치 0 (prefill 은 각각 GPU1 통합 서버 / GPU0 분리 prefill 서버): 같은 prefill 크기면 비트 같음?
    xu, xd = mode_ids(R, "unified"), mode_ids(R, "disagg")
    cross = collections.Counter()
    for x in xu:
        for y in xd:
            for k, a in R[x]["rows"].items():
                if k[0] != 3:
                    continue
                c = R[y]["rows"][k]
                cross[("-".join(map(str, sorted((a["pf_n"], c["pf_n"])))), a["lp_tok"][0][0] != c["lp_tok"][0][0])] += 1
    out["pos0_unified_vs_disagg_by_n_pair"] = {k: {"differ": cross[(k, True)], "same": cross[(k, False)]} for k in sorted({k for k, _ in cross})}
    dv = sorted(d["delta"] for d in deltas_nz)
    out["nonzero_delta_summary"] = {m: _qs([d["delta"] for d in deltas_nz if d["mode"] == m]) for m in ("unified", "disagg")}
    out["nonzero_delta_all"] = _qs(dv)
    return out


def _qs(v):
    v = sorted(v)
    if not v:
        return {"n": 0}
    q = lambda f: v[min(len(v) - 1, int(f * len(v)))]  # noqa: E731
    return {"n": len(v), "min": v[0], "p10": q(0.10), "median": q(0.5), "p90": q(0.9), "max": v[-1]}


# ------------------------------------------------------------------ 5. 위치·여유 --------------------------------------------------------
def position_margin(R, mm):
    out = {"tag": "[측정] 출력 토큰·rep3 top-2 logprob; 갈림 자리 정의는 [유도](사후)"}
    # 갈림 자리: 앞 토큰이 2254 이고 그 자리 토큰이 1317 또는 1455 인 위치 (serial 출력 기준; 사후 정의)
    for mode in ("unified", "disagg"):
        ids = mode_ids(R, mode)
        fork_pos = {}
        for k, r in R[ids[0]]["rows"].items():
            if k[0] != "serial":
                continue
            o = r["out_ids"]
            fp = [p for p in range(1, 16) if o[p - 1] == M.FORK_PREV and o[p] in (1317, 1455)]
            fork_pos[k[1:]] = fp
        o = {"prompts_with_fork_in_16": sum(1 for v in fork_pos.values() if v), "n_prompts": len(fork_pos),
             "fork_position_hist": dict(collections.Counter(str(v[0]) for v in fork_pos.values() if v))}
        # 첫 차이 위치 vs 갈림 자리
        mis_rows = []
        for rep in (1, 2, 3):
            for x, y in itertools.combinations(ids, 2):
                for k, a in R[x]["rows"].items():
                    if k[0] != rep:
                        continue
                    c = R[y]["rows"][k]
                    p = A.first_diff(a["out_ids"], c["out_ids"])
                    if p is None:
                        continue
                    prev = a["out_ids"][p - 1] if p >= 1 else None
                    mis_rows.append({"rep": rep, "p": p, "prev": prev, "tok": [a["out_ids"][p], c["out_ids"][p]], "at_fork": prev == M.FORK_PREV and set([a["out_ids"][p], c["out_ids"][p]]) == {1317, 1455}})
        o["first_diff_all_reps"] = {"n": len(mis_rows), "at_fork_2254": sum(1 for r in mis_rows if r["at_fork"]),
                                    "pos_hist": dict(sorted(collections.Counter(str(r["p"]) for r in mis_rows).items(), key=lambda kv: int(kv[0]))),
                                    "not_at_fork": [r for r in mis_rows if not r["at_fork"]]}
        # 여유(top1 - top2) : rep3 의 갈림 자리 vs 전체 위치(>=1)
        gaps_all, gaps_fork = [], []
        for b in ids:
            for k, r in R[b]["rows"].items():
                if k[0] != 3:
                    continue
                for p in range(1, 16):
                    g = A.gap_at(r, p)
                    if g is None:
                        continue
                    gaps_all.append(g)
                    if r["out_ids"][p - 1] == M.FORK_PREV and r["out_ids"][p] in (1317, 1455):
                        gaps_fork.append(g)
        gaps_all.sort()
        o["gap_all_pos_ge1"] = _qs(gaps_all)
        o["gap_at_fork"] = _qs(gaps_fork)
        o["gap_at_fork_percentile_in_all"] = {"median": A.pct_rank(gaps_all, st.median(gaps_fork)) if gaps_fork else None,
                                              "max": A.pct_rank(gaps_all, max(gaps_fork)) if gaps_fork else None}
        # 봉인 close_call 행(rep3 boot 쌍 불일치 자리의 여유와 백분위)
        cc = mm["modes"]["U" if mode == "unified" else "D"]["close_call"]["rows"]
        o["close_call_rows_gap"] = _qs([r["gap"] for r in cc if "gap" in r])
        o["close_call_rows_pct"] = _qs([r["pct"] for r in cc if "pct" in r])
        out[mode] = o
    return out


def alignment_check(boots):
    """[유도] (보조, 순환 위험: 규칙 자체로 정렬을 고름 — 감사 r1 MAJOR 3) decode 창 정렬 점검: 창을 한 걸음 앞/뒤로 밀면 '같은 prefill 등급·같은 decode 경로인데 logprob 다름'(위반)이 생기는가 (분리 모드 rep3)."""
    out = {"tag": "[유도] 보조 점검 — 규칙 위반 수(정렬 근거로 쓰지 않음; 근거는 A3c)"}
    for s in (-1, 0, 1):
        R = M.build_requests(boots, shift=s)
        c = collections.Counter()
        for x, y in itertools.combinations(mode_ids(R, "disagg"), 2):
            for k, a in R[x]["rows"].items():
                if k[0] != 3:
                    continue
                b = R[y]["rows"][k]
                if pf_class(a["pf_n"]) != pf_class(b["pf_n"]):
                    continue
                for p in range(1, 16):
                    if a["out_ids"][:p + 1] != b["out_ids"][:p + 1]:
                        break
                    c[(a["dec_running"][:p] == b["dec_running"][:p], a["lp_tok"][p][0] != b["lp_tok"][p][0])] += 1
        out[f"shift{s:+d}"] = {"same_path_differ(위반)": c[(True, True)], "same_path_same": c[(True, False)], "diff_path_differ": c[(False, True)], "diff_path_same": c[(False, False)]}
    return out


ENGINE_SOURCE = {
    "tag": "[측정: 소스 읽기] /home/wonho/Experiments/KISTI/sglang_engine_dev/python/sglang (읽기 전용, 2026-12-14)",
    "deterministic_flag": "srt/server_args.py enable_deterministic_inference; _handle_deterministic_inference (줄 번호: Job 이 돌린 pristine v0.5.10 기준 3421 — 감사 r1 확인값, 이 작업에는 pristine 사본 없음; dev 작업본 기준 3432-3529, 아래 줄 번호도 dev 작업본 기준) — 모델 종류(하이브리드 Mamba) 검사·assert 없음. "
                          "DeepSeek 계열만 별도 제약. attention backend 는 flashinfer/fa3/triton 허용(:159); flashinfer 면 radix cache 꺼짐(:3505-3511); sampling backend pytorch 로 바뀜(:3452).",
    "what_it_changes": "srt/model_executor/model_runner.py:615-618 enable_batch_invariant_mode(): aten::mm/addmm/_log_softmax/mean.dim/bmm 을 배치 불변 커널로 교체 "
                       "(srt/batch_invariant_ops/batch_invariant_ops.py:941-962); srt/layers/layernorm.py:187-193 RMSNorm 배치 불변판; "
                       "srt/layers/attention/flashinfer_backend.py:182-200 decode tensor core 사용·prefill/decode split tile 고정(4096/2048)·cuda graph kv split 끔, :489 ragged prefill 끔.",
    "mamba_path": "srt/layers/attention/mamba/*.py, mamba/ops/*.py, hybrid_linear_attn_backend.py 에 deterministic / batch_invariant 분기 0건(grep). "
                  "즉 플래그를 켜도 Mamba 커널(ssd chunk scan, causal conv1d, selective state update, gated RMSNorm)은 그대로 — 이 커널들이 원래 배치 불변인지는 소스만으로 미확인.",
    "disagg_compat": "server_args 의 deterministic 처리에 분리 모드(disaggregation_mode) 검사 없음 — 켜지는지·분리 모드에서 동작하는지는 미실측.",
    "cuda_graph_bs": "srt/server_args.py:611 cuda_graph_bs: List[int] (명령행 --cuda-graph-bs 로 목록 지정); srt/model_executor/cuda_graph_runner.py:454-488 목록 그대로 잡음 "
                     "(max-running-requests 보다 큰 값만 걸러짐); :683-687 padding 켜짐(기본)이면 bs <= 최댓값인 묶음은 가장 가까운 큰 graph 로 채워 실행. "
                     "=> --cuda-graph-bs 16 이면 1..16 묶음이 모두 크기 16 graph 하나로 실행된다(한 크기 고정 가능). --disable-cuda-graph 로 graph 자체를 끌 수도 있다.",
    "scheduler_truncation": "srt/managers/scheduler.py:1212-1227 init_deterministic_inference_config — 결정적 모드에서 flashinfer 면 SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE(기본 4096)를 truncation_align_size 로 써서 prefill 을 그 단위로 맞춰 자른다(:2475 에서 전달). 즉 결정적 모드는 prefill 묶음 구성 자체도 바꾼다.",
    "version_note": "읽은 소스 = 이 프로젝트 dev 작업본(sglang_engine_dev). Job 은 pristine SGLang v0.5.10 트리로 돌았다(boot 의 engine_tree_*.json: engine_tree='pristine', manifest sha256 1bd84d88… — A7b 에 boot 별 기록). 감사 r1: dev 작업본과 pristine 은 server_args.py 에서 +11 줄 차이(줄 번호 차의 원인), 위 내용 진술은 두 트리에서 같음.",
}


def alignment_running_check(boots):
    """[유도] 창 정렬의 독립 점검(감사 r1 MAJOR 3, 감사자 chk8 과 같은 규칙).  분리 모드 decode.log 에서 요청 창의 첫 걸음 묶음 수가 바로 앞 걸음보다 크면 '들어옴',
    창 마지막 걸음 다음 걸음의 묶음 수가 마지막 걸음보다 작으면 '나감'.  정합 = 둘 다, 모순 = 한쪽만, 판단 불가 = 둘 다 아님(다른 요청 증감과 겹침).
    logprob·출력은 쓰지 않는다(규칙 위반 수 34/654 와 독립)."""
    import bisect
    out = {"tag": "[유도] running 증감 정합 — 출력·logprob 을 쓰지 않는 창 정렬 점검", "boots": {}}
    for bid, b in sorted(boots.items()):
        if b["meta"]["mode"] != "disagg":
            continue
        reqs = A.mm_requests(b["events"])
        rooms = {r.get("room"): k for k, r in reqs.items()}
        seq = M.parse_seq((b["dir"] / "decode.log").read_text(errors="replace"))
        dpos = [i for i, r in enumerate(seq) if r[0] == "D"]
        o = {}
        for shift in (-1, 0, 1):
            c = collections.Counter()
            for j, r in enumerate(seq):
                if r[0] != "F" or r[1] not in rooms or rooms[r[1]][0] == "serial":
                    continue
                k = bisect.bisect_left(dpos, j)
                npre, npost = 14 - shift, 1 + shift
                if k - npre - 1 < 0 or k + npost >= len(dpos):
                    c["창 밖"] += 1
                    continue
                first, prev, last, nxt = dpos[k - npre], dpos[k - npre - 1], dpos[k + npost - 1], dpos[k + npost]
                joined, left = seq[first][2] > seq[prev][2], seq[nxt][2] < seq[last][2]
                c["정합" if joined and left else ("모순" if joined != left else "판단 불가")] += 1
            o[f"shift{shift:+d}"] = dict(c)
        out["boots"][bid] = o
    return out


def order_confound(R):
    """[유도] burst 안 prefill 묶음 순번(첫·마지막 대 가운데)과 묶음 크기 4 의 교락(감사 r1 MAJOR 5).
    어긋난 경우(4건인데 첫/마지막, 또는 1–3건인데 가운데)의 반복 3 위치 0 logprob 이 크기 쪽 값과 같은지 순번 쪽 값과 같은지."""
    edge = lambda r: "가운데" if 0 < r["pf_batch_ordinal"] < r["pf_n_batches"] - 1 else "첫·마지막"  # noqa: E731
    out = {"tag": "[유도] 묶음 순번 교락"}
    for mode in ("unified", "disagg"):
        ids = mode_ids(R, mode)
        t = collections.Counter()
        disc = []
        for b in ids:
            for k, r in R[b]["rows"].items():
                if k[0] == "serial":
                    continue
                t[(r["pf_n"] == 4, edge(r))] += 1
                if (r["pf_n"] == 4) != (edge(r) == "가운데"):
                    disc.append((b, k))
        rows = []
        for b, k in disc:
            if k[0] != 3:
                continue
            r = R[b]["rows"][k]
            v = r["lp_tok"][0][0]
            others = [R[o]["rows"][k] for o in sorted(R) if o != b]          # 위치 0 은 prefill 만의 값이라 두 모드 6 boot 모두를 참조(A4 통합×분리 비교 근거)
            same_size = [x["lp_tok"][0][0] for x in others if (x["pf_n"] == 4) == (r["pf_n"] == 4)]
            opp_size = [x["lp_tok"][0][0] for x in others if (x["pf_n"] == 4) != (r["pf_n"] == 4)]
            opp_size_same_order = [x["lp_tok"][0][0] for x in others if (x["pf_n"] == 4) != (r["pf_n"] == 4) and edge(x) == edge(r)]
            # 크기 쪽과 일치 = 같은 크기 등급 값과 모두 같고 반대 등급 값과 모두 다름; 순번 쪽과 일치 = 반대 등급이지만 같은 순번인 값과 같음
            rows.append({"boot": b, "key": list(k), "n": r["pf_n"], "order": edge(r),
                         "matches_size_side": all(v == u for u in same_size) and all(v != u for u in opp_size) and bool(same_size or opp_size),
                         "matches_order_side": any(v == u for u in opp_size_same_order), "n_same_size_refs": len(same_size), "n_opp_size_refs": len(opp_size)})
        out[mode] = {"n4_in_middle": t[(True, "가운데")], "n4_total": t[(True, "가운데")] + t[(True, "첫·마지막")],
                     "n13_in_middle": t[(False, "가운데")], "n13_total": t[(False, "가운데")] + t[(False, "첫·마지막")],
                     "discordant_requests_all_reps": len(disc), "discordant_bursts": sorted({(b, k[0], k[1]) for b, k in disc}),
                     "discordant_rep3_rows": rows,
                     "rep3_matches_size_side": sum(1 for x in rows if x["matches_size_side"]), "rep3_matches_order_side": sum(1 for x in rows if x["matches_order_side"])}
    return out


def effective_n(R):
    """[유도] 유효 표본(감사 r1 MINOR 3): 불일치가 있는 (프롬프트, 반복) 단위·프롬프트 수, 같은 경로 쌍의 프롬프트 수, 처음 갈린 decode 걸음 위치."""
    out = {"tag": "[유도] 유효 표본 크기"}
    for mode in ("unified", "disagg"):
        ids = mode_ids(R, mode)
        units, prompts = set(), set()
        for rep in (1, 2, 3):
            for k in [k for k in R[ids[0]]["rows"] if k[0] == rep]:
                if any(A.first_diff(R[x]["rows"][k]["out_ids"], R[y]["rows"][k]["out_ids"]) is not None for x, y in itertools.combinations(ids, 2)):
                    units.add(k)
                    prompts.add(k[1:])
        out[mode] = {"mismatch_units_prompt_rep": len(units), "mismatch_prompts": len(prompts)}
    ids = mode_ids(R, "disagg")
    sp, fd, fdk = set(), collections.Counter(), set()
    for x, y in itertools.combinations(ids, 2):
        for k, a in R[x]["rows"].items():
            if k[0] != 3:
                continue
            b = R[y]["rows"][k]
            if pf_class(a["pf_n"]) == pf_class(b["pf_n"]) and a["dec_running"] == b["dec_running"]:
                sp.add(k)
            if a["pf_n"] == b["pf_n"] and a["lp_tok"][0][0] == b["lp_tok"][0][0]:
                for q in range(15):
                    if a["dec_running"][q] != b["dec_running"][q]:
                        if a["out_ids"][:q + 2] == b["out_ids"][:q + 2]:
                            fd[q + 1] += 1
                            fdk.add(k)
                        break
    out["disagg_same_class_same_full_path_prompts_rep3"] = len(sp)
    out["disagg_first_divergent_step_position_hist"] = dict(sorted(fd.items()))
    out["disagg_first_divergent_step_prompts"] = len(fdk)
    return out


def main():
    boots = M.load_boots()
    R = M.build_requests(boots)
    res = {"label": LABEL, "run": M.RUN, "raw": str(M.RAW), "note": "사후 탐색(사전 등록 없음). [측정]=원자료 그대로, [유도]=로그 재구성·분류.",
           "window_checks": {"tag": "[유도] decode 창 재구성 점검", **M.window_checks(R)}}
    rep, mm = reproduce(boots, R)
    res["A1_reproduce"] = rep
    if not rep["reproduced_18_40_0"]:
        res["STOP"] = "18/240, 40/240, 0/80 재현 실패 — 이후 분석 중단"
        OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
        return 1
    res["A2_composition"] = composition(R)
    res["A3_decode_paths"] = decode_paths(R)
    res["A3b_alignment_check"] = alignment_check(boots)
    res["A3c_alignment_running_check"] = alignment_running_check(boots)
    res["A3d_order_confound"] = order_confound(R)
    res["A3e_effective_n"] = effective_n(R)
    res["A4_logprob_identity"] = logprob_identity(R)
    res["A5_position_margin"] = position_margin(R, mm)
    res["A7_engine_source"] = ENGINE_SOURCE
    jt = {}
    for bid, b in sorted(boots.items()):
        for f in sorted(b["dir"].glob("engine_tree_*.json")):
            j = json.loads(f.read_text())
            jt[f"{bid}/{f.name}"] = {"engine_tree": j.get("engine_tree"), "tree_manifest_sha256": (j.get("tree") or {}).get("tree_manifest_sha256") or j.get("engine_tree_ref_sha256")}
    res["A7b_job_engine_tree"] = {"tag": "[측정] boot 별 engine_tree_*.json", **jt}
    sec = HERE / "SECONDARY_2026-12-14.json"
    if sec.exists():
        res["A6_secondary"] = json.loads(sec.read_text())
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({k: res[k] for k in ("window_checks",)}, ensure_ascii=False, default=str)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
