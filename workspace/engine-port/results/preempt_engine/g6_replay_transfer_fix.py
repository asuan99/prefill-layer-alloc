#!/usr/bin/env python3
"""G6 재생→서빙 전이 기술값 결함 수리(결과 감사 r1 §6, 1회 재계산).

분석기(봉인, 바이트 불변)는 재생 값을 8창 합산으로, 서빙 값을 유효 7창 합산으로 비교했다(창 집합 불일치).
수리 규칙(감사 r1 §6, 재계산 전 명시): 재생 = analysis_g6_replay_ref.json per_window를 유효 라운드 창에 대해 n 가중 합산,
서빙 = 같은 창 합산(G6_RESULT.json descriptive.pooled). |차| > 5 %p면 "깨짐", 아니면 "깨지지 않음". 라벨 아님, 기술값.
"""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
ref = json.load(open(os.path.join(H, "analysis_g6_replay_ref.json")))
res = json.load(open(os.path.join(H, "g6_runs/analysis/G6_RESULT.json")))
valid = sorted(r["k"] for r in res["descriptive"]["per_round"])
out = {"rule": "VERDICT_g6_result_r1 §6", "valid_windows": valid, "arms": {}}
for a in ("F0", "N3", "FN", "FP1"):
    pw = ref["arms"][a]["per_window"]
    n = sum(pw[str(k)]["n"] for k in valid)
    rb = sum(pw[str(k)]["n"] * pw[str(k)]["both_pct"] for k in valid) / n
    rt = sum(pw[str(k)]["n"] * pw[str(k)]["ttft_pct"] for k in valid) / n
    s = res["descriptive"]["pooled"][a]
    assert s["n"] == n, (a, s["n"], n)
    db, dt = 100 * s["both"] - rb, 100 * s["ttft"] - rt
    out["arms"][a] = {"n": n, "replay_both": rb, "serve_both": 100 * s["both"], "diff_both_pp": db,
                      "replay_ttft": rt, "serve_ttft": 100 * s["ttft"], "diff_ttft_pp": dt,
                      "broken": abs(db) > 5 or abs(dt) > 5}
out["replay_delta_FP1_minus_FN_both"] = out["arms"]["FP1"]["replay_both"] - out["arms"]["FN"]["replay_both"]
out["serve_delta_FP1_minus_FN_both_pooled"] = out["arms"]["FP1"]["serve_both"] - out["arms"]["FN"]["serve_both"]
json.dump(out, open(os.path.join(H, "g6_runs/analysis/G6_REPLAY_TRANSFER_FIX.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
