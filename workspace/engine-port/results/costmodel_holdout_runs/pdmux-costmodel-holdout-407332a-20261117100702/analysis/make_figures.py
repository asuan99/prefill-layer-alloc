#!/usr/bin/env python3
"""Figures of the D* r1 hold-out analysis (descriptive).  Inputs: holdout_result.json (sealed analyzer), extra_analysis.json,
the committed prediction file.  Output: figures/*.png.  CPU only."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(os.path.abspath(__file__)).parent
REPO = HERE.parents[5]
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
for fam in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
    if any(fam in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False

S = json.loads((HERE / "holdout_result.json").read_text())
X = json.loads((HERE / "extra_analysis.json").read_text())
P = json.loads((REPO / "reports/cost_model/dstar/r1/holdout_w1_predictions.json").read_text())
DS = (16, 24, 34, 44, 64)
COL = {16: "#1f77b4", 24: "#ff7f0e", 34: "#2ca02c", 44: "#d62728", 64: "#9467bd"}
SEEDS = ("301", "302", "303", "304")


def rungs(D):
    return sorted(S["per_D"][str(D)]["rungs"], key=float)


# (a) attainment vs arrival rate, 0.90 line, r1 / r0 predicted brackets
fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
for ax, D in zip(axes, DS):
    rs = rungs(D)
    x = [float(r) for r in rs]
    y = [S["per_D"][str(D)]["rungs"][r]["attainment"] for r in rs]
    b1 = P["per_D"][str(D)]["r1_bracket"]
    b0 = P["per_D"][str(D)]["r0_bracket"]
    ax.axvspan(b1[0], b1[1], color="#2ca02c", alpha=0.18, label="r1 예측 구간")
    ax.axvspan(b0[0], b0[1], color="#7f7f7f", alpha=0.18, hatch="//", label="r0 예측 구간")
    for v in P["per_D"][str(D)]["r1_lam_cap_rho_1.13_1.16_1.19"]:
        ax.axvline(v, color="#2ca02c", lw=0.8, ls=":")
    ax.axvline(P["per_D"][str(D)]["r0_lam_cap"], color="#555", lw=0.8, ls="--")
    ax.plot(x, y, "o-", color=COL[D], lw=2, label="실측 (4 seed 합산)")
    ax.axhline(0.90, color="k", lw=1, ls="--")
    mb = S["per_D"][str(D)]["bracket"]
    ax.set_title(f"D{D}  실측 구간 [{mb[0]}, {mb[1]})", fontsize=11)
    ax.set_xlabel("도착률 (req/s, 등록 단)")
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.2f}" for v in x], rotation=60, fontsize=8)
    ax.minorticks_off()
    ax.grid(alpha=0.3)
axes[0].set_ylabel("달성률 (good / 전체)")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("(a) 분할별 도착률-달성률, 점선 0.90 = 통과 기준. 녹색 띠 r1, 회색 빗금 r0 예측 구간; 녹색 점선 r1 용량(ρ 1.13/1.16/1.19), 회색 파선 r0 용량", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "a_attainment_vs_rate.png", dpi=130)
plt.close(fig)

# (b) per-seed attainment dots
fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
mk = {"301": "o", "302": "s", "303": "D", "304": "^"}
for ax, D in zip(axes, DS):
    rs = rungs(D)
    for s in SEEDS:
        y = [S["per_D"][str(D)]["rungs"][r]["attainment_per_seed"][s] for r in rs]
        ax.plot(range(len(rs)), y, mk[s], ls="none", ms=7 if s == "303" else 5,
                color="#d62728" if s == "303" else "#555", alpha=0.9 if s == "303" else 0.6, label=f"seed {s}")
    ax.plot(range(len(rs)), [S["per_D"][str(D)]["rungs"][r]["attainment"] for r in rs], "-", color=COL[D], lw=1.5, label="합산")
    ax.axhline(0.90, color="k", lw=1, ls="--")
    ax.set_xticks(range(len(rs)))
    ax.set_xticklabels([f"{float(r):.2f}" for r in rs], rotation=60, fontsize=8)
    ax.set_title(f"D{D}", fontsize=11)
    ax.set_xlabel("도착률 (req/s)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("seed별 달성률")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("(b) seed별 달성률 (빨간 마름모 = seed 303). 4.788 단에서 D34·D44·D64 모두 seed 303만 낮다", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "b_attainment_per_seed.png", dpi=130)
plt.close(fig)

# (c) failure reason stacked bars
KEYS = [("ITL", "#1f77b4", "ITL"), ("TTFT", "#d62728", "TTFT"), ("TTFT_ITL", "#9467bd", "TTFT+ITL"),
        ("DRAIN", "#8c564b", "drain"), ("ERROR", "#000000", "오류")]
fig, axes = plt.subplots(1, 5, figsize=(20, 4.2), sharey=True)
for ax, D in zip(axes, DS):
    rs = rungs(D)
    bottom = [0.0] * len(rs)
    for k, c, lab in KEYS:
        v = [S["per_D"][str(D)]["rungs"][r]["fail_share"].get(k, 0.0) for r in rs]
        ax.bar(range(len(rs)), v, bottom=bottom, color=c, label=lab)
        bottom = [a + b for a, b in zip(bottom, v)]
    ff = S["per_D"][str(D)]["bracket"][1]
    if ff is not None:
        i = rs.index(str(ff))
        ax.annotate("첫 실패", (i, bottom[i]), xytext=(i, min(bottom[i] + 0.12, 1.02)), ha="center", fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.axhline(0.10, color="k", lw=0.8, ls="--")
    ax.set_xticks(range(len(rs)))
    ax.set_xticklabels([f"{float(r):.2f}" for r in rs], rotation=60, fontsize=8)
    ax.set_title(f"D{D}", fontsize=11)
    ax.set_xlabel("도착률 (req/s)")
    ax.grid(alpha=0.3, axis="y")
axes[0].set_ylabel("실패 요청 비율 (사유별)")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("(c) 실패 사유 누적 (분류 순서 = 봉인 분석기: 오류 → drain → TTFT(±ITL) → ITL). 파선 0.10 = 달성률 0.90 경계", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "c_fail_reasons.png", dpi=130)
plt.close(fig)

# (d) ITL p95 and TTFT p95 vs arrival rate
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
for D in DS:
    rs = rungs(D)
    x = [float(r) for r in rs]
    a1.plot(x, [S["per_D"][str(D)]["rungs"][r]["itl_ms"]["p95"] for r in rs], "o-", color=COL[D], label=f"D{D}")
    a2.plot(x, [S["per_D"][str(D)]["rungs"][r]["ttft_ms"]["p95"] for r in rs], "o-", color=COL[D], label=f"D{D}")
    over = [float(r) for r in rs if X["rows"][str(D)][r]["ttft_le_slo_share"] < 0.5]
    a2.plot(over, [S["per_D"][str(D)]["rungs"][str(v) if str(v) in S["per_D"][str(D)]["rungs"] else r]["ttft_ms"]["p95"]
                   for v, r in zip(over, [r for r in rs if float(r) in over])], "x", color="k", ms=9)
a1.axhline(60, color="k", ls="--", lw=1)
a1.set_title("token ITL p95 (단 전체 token 풀, 요청 판정은 요청 내부 p95)")
a1.set_ylabel("ms")
a2.axhline(3000, color="k", ls="--", lw=1)
a2.set_yscale("log")
a2.set_title("TTFT p95 (x = TTFT≤SLO 비율 0.5 미만: 과부하 단)")
a2.set_ylabel("ms (log)")
for a in (a1, a2):
    a.set_xlabel("도착률 (req/s)")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.suptitle("(d) 분할별 ITL p95·TTFT p95 대 도착률. 파선 = SLO (ITL 60 ms, TTFT 3000 ms)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "d_itl_ttft_p95_vs_rate.png", dpi=130)
plt.close(fig)

# (e) seed 303 @ 4.788: arrival count and TTFT median per 10 s window, D34 cell (+ D64)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.4))
for s in SEEDS:
    c = X["seed303"]["cells"][f"HOLDW1_D34_r4.788_s{s}"]
    t = [i * 10 + 5 for i in range(len(c["arrivals_10s"]))]
    st = dict(color="#d62728", lw=2.2) if s == "303" else dict(color="#888", lw=1)
    a1.plot(t, [sum(c["arrivals_10s"][:i + 1]) for i in range(len(t))], label=f"seed {s} (실현 {c['realized_rate']:.2f} req/s)", **st)
    a2.plot(t, c["ttft_median_10s"], label=f"seed {s}", **st)
a1.set_title("누적 도착 수 (같은 열이 모든 분할에 들어감), 4.788 단")
a1.set_xlabel("셀 안 시각 (s)")
a1.set_ylabel("누적 도착")
a2.axhline(3000, color="k", ls="--", lw=1)
a2.set_yscale("log")
a2.set_title("D34 4.788 단: 10 s 창별 도착 요청 TTFT 중앙값")
a2.set_xlabel("도착 시각 (s)")
a2.set_ylabel("ms (log)")
for a in (a1, a2):
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "e_seed303_arrivals_ttft.png", dpi=130)
plt.close(fig)
print(sorted(p.name for p in FIG.glob("*.png")))
