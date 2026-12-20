#!/usr/bin/env python3
"""G6 서빙 결과 라인차트(기술 그림, 판정 아님). 입력 = g6_runs/analysis/G6_RESULT.json(봉인 분석기 출력)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(H, "..", "g6_runs/analysis/G6_RESULT.json")))
D = r["descriptive"]; PR = D["per_round"]; C = D["per_cell"]
ARMS = ["F0", "N3", "FN", "FP1"]
LAB = {"F0": "F0 FCFS", "N3": "N3 SEDF", "FN": "FN SEDF+기한문", "FP1": "FP1 FN+경계정지1"}
COL = {"F0": "#9e9e9e", "N3": "#1f77b4", "FN": "#ff7f0e", "FP1": "#d62728"}
for f in ["NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "Noto Sans KR"]:
    from matplotlib import font_manager
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
ks = [p["k"] for p in PR]
fig, ax = plt.subplots(2, 2, figsize=(13, 9))
a = ax[0, 0]
for m in ARMS:
    a.plot(ks, [100 * p[m]["both"] for p in PR], "o-", color=COL[m], label=LAB[m])
a.set(title="(a) 창별 '둘 다' 달성률 (TTFT·TPOT 모두 만족)", xlabel="trace 창 k (Job 3=k8 무효, 빠짐)", ylabel="%"); a.legend(fontsize=8); a.grid(alpha=.3)
a = ax[0, 1]
for m, key in [("both", "둘 다"), ("ttft", "첫 토큰")]:
    a.plot(ks, [100 * (p["FP1"][m] - p["FN"][m]) for p in PR], "o-", label=f"FP1 − FN {key}")
a.axhline(0, color="k", lw=.8); a.axhline(3, color="k", ls=":", lw=.8, label="헤드라인 문턱 3 %p")
ci = r["verdict"]["ci_975"]; a.axhspan(ci["lo"], ci["hi"], color="#d62728", alpha=.08, label=f"'둘 다' 97.5% 구간 [{ci['lo']:.1f}, {ci['hi']:.1f}]")
a.set(title="(b) 판정 짝 FP1 − FN, 창별 차", xlabel="trace 창 k", ylabel="%p"); a.legend(fontsize=8); a.grid(alpha=.3)
a = ax[1, 0]
xs = [1.0, 0.98, 0.95]; keys = ["both", "both_x0.98", "both_x0.95"]
for m in ARMS:
    a.plot(xs, [100 * D["pooled"][m][k] for k in keys], "o-", color=COL[m], label=LAB[m])
a.invert_xaxis(); a.set(title="(c) 채점 TPOT 조임에 따른 '둘 다' (합산 7창)", xlabel="채점 TPOT 배율 (1.0 = 69.03 ms)", ylabel="%"); a.legend(fontsize=8); a.grid(alpha=.3)
a = ax[1, 1]
for m in ARMS:
    a.plot(ks, [C[f"J{p['job_index']}_{m}"]["ttft_s"]["p95"] for p in PR], "o-", color=COL[m], label=LAB[m])
a.set_yscale("log"); a.set(title="(d) 창별 TTFT p95 (로그 축)", xlabel="trace 창 k", ylabel="s"); a.legend(fontsize=8); a.grid(alpha=.3, which="both")
fig.suptitle("G6 서빙 비교 (A100·Nemotron-Nano-9B-v2·Mooncake 고정 창, 유효 7라운드) — 기술 그림, 등록 문장 밖 인용 금지", fontsize=11)
fig.tight_layout(); out = os.path.join(H, "fig_g6_serve.png"); fig.savefig(out, dpi=130); print(out)
