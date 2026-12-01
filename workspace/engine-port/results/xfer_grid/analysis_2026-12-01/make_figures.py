#!/usr/bin/env python3
"""Figures of the xfer_grid report.  Reads REPORT_DATA.json (made by xg_report_data.py)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), "figures")
os.makedirs(FIG, exist_ok=True)
d = json.load(open(os.path.join(HERE, "REPORT_DATA.json")))
BS = [8, 11, 12, 15, 16, 23]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
try:
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
except Exception:  # noqa: BLE001
    pass


def shade(ax):
    for (x0, x1, lab, c) in ((7.5, 11.5, "graph 12", "#eef"), (11.5, 15.5, "graph 16", "#efe"), (15.5, 23.5, "graph 24", "#fee")):
        ax.axvspan(x0, x1, color=c, zorder=0)
        ax.text((x0 + x1) / 2, 0.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="#555")
    for x in (11.5, 15.5):
        ax.axvline(x, color="#444", ls=":", lw=1)


# (a) multiples by b
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, m, ttl in zip(axs, ("a31", "nano"), ("a31 (판정)", "Nano (기술값)")):
    g = d["grid"][m]
    shade(ax)
    for j, bid in enumerate(g["boots"]):
        ys = [g["server"]["mult_by_boot"][bid][str(b)] for b in BS]
        ax.plot(BS, ys, "o", color=["#1b6ca8", "#d95f02"][j], ms=5, alpha=0.8, label=f"서버 로그 값, 부팅 {bid[-2:]}")
    ax.plot(BS, [g["server"]["mult_point"][str(b)] for b in BS], "-", color="k", lw=1.5, label="서버 로그 값 평균")
    ax.plot(BS, [g["client"]["mult_point"][str(b)] for b in BS], "--", color="#777", lw=1.2, marker="x", label="클라이언트 chunk 값 평균(병기)")
    ax.set_xticks(BS)
    ax.set_xlabel("배경 decode 스트림 수 b (점선 = graph 크기 경계: 합류 뒤 배치 b+1이 쓰는 graph 12 | 16 | 24)")
    ax.set_ylabel("(32k−4k 합류 뒤 step 간격 차) ÷ 식 값")
    ax.set_title(f"{ttl}: 식 값 {g['pred_diff_ms']:.2f} ms")
    ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "a_multiple_by_b.png"), dpi=140)
plt.close(fig)

# (b) boundary share distribution
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, m, ttl in zip(axs, ("a31", "nano"), ("a31 (판정)", "Nano (기술값)")):
    g = d["grid"][m]["server"]
    ax.axvspan(-1 / 3, 1 / 3, color="#cfe3ff", alpha=0.7, label="배경 건수 쪽 구역 [−1/3, 1/3]")
    ax.axvspan(2 / 3, 4 / 3, color="#ffd9cf", alpha=0.7, label="graph 크기 쪽 구역 [2/3, 4/3]")
    ax.hist(d["grid"][m]["share_draws_server"] if "share_draws_server" in d["grid"][m] else g["share_draws"], bins=40, color="#444", alpha=0.8)
    sh = g["share"]
    ax.axvline(sh["point"], color="k", lw=1.5, label=f"점값 {sh['point']:.3f}")
    for j, v in enumerate(sh["by_boot"]):
        ax.axvline(v, color=["#1b6ca8", "#d95f02"][j], ls="--", lw=1.2, label=f"부팅 {j} s = {v:.3f}")
    ax.axvline(sh["lo"], color="#c00", ls=":", lw=1)
    ax.axvline(sh["hi"], color="#c00", ls=":", lw=1, label=f"95% 구간 [{sh['lo']:.3f}, {sh['hi']:.3f}]")
    ax.set_xlim(-0.6, 1.6)
    ax.set_xlabel("경계 몫 s = [m(12)−m(11) + m(16)−m(15)] ÷ [m(23)−m(8)]  (이벤트 재표집 2000회)")
    ax.set_ylabel("재표집 횟수")
    ax.set_title(ttl)
    ax.legend(fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "b_boundary_share.png"), dpi=140)
plt.close(fig)

# (c) mismatch counts and first-differing positions
mm = d["mm"]["modes"]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
ax = axs[0]
xs, labs, cols = [], [], []
i = 0
for mode, col in (("U", "#1b6ca8"), ("D", "#d95f02")):
    for (pair, nd, n) in mm[mode]["pairs_rep1"]:
        ax.bar(i, nd, color=col)
        ax.text(i, nd + 0.3, str(nd), ha="center", fontsize=8)
        labs.append("+".join(p[-2:] for p in pair))
        i += 1
    i += 0.6
    xs.append(i)
ax.set_xticks([0, 1, 2, 3.6, 4.6, 5.6])
ax.set_xticklabels(labs, fontsize=8)
ax.set_ylabel("앞 16토큰이 갈린 건수 (/80)")
ax.set_title(f"부팅 쌍별(반복 1): 통합 {d['mm']['pair_sums']['U']['n_diff']}/240, 분리 {d['mm']['pair_sums']['D']['n_diff']}/240")
ax.set_ylim(0, 17)
ax.text(0.02, 0.95, "파랑 = 통합 서버, 주황 = 분리 모드", transform=ax.transAxes, fontsize=8, va="top")
ax = axs[1]
w = 0.4
for k, (mode, col, lab) in enumerate((("U", "#1b6ca8", "통합"), ("D", "#d95f02", "분리"))):
    h = np.bincount(mm[mode]["first_diff_positions"], minlength=16)
    ax.bar(np.arange(16) + (k - 0.5) * w, h, width=w, color=col, label=lab)
ax.set_xlabel("처음 갈린 위치(0 = 첫 토큰)")
ax.set_ylabel("건수 (세 부팅 쌍 합)")
ax.set_title("처음 갈린 위치 분포")
ax.legend()
ax = axs[2]
labs, vals = [], []
for mode in ("U", "D"):
    cs = mm[mode]["concurrent_vs_serial"]
    for bid, (nd, n) in cs.items():
        labs.append(bid[-2:])
        vals.append(nd)
ax.bar(range(6), vals, color=["#1b6ca8"] * 3 + ["#d95f02"] * 3)
ax.set_xticks(range(6))
ax.set_xticklabels(labs)
ax.set_ylabel("동시 대 한 건씩 갈린 건수 (/80, 같은 부팅)")
ax.set_title("같은 부팅 안: 동시 전송 대 한 건씩")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "c_mismatch.png"), dpi=140)
plt.close(fig)

# (d) power-cap fraction by b: prefill GPU for 32k / 4k events, decode GPU in phases
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
rows = d["substrate"]["prefill_gpu_by_b_length"]
for m, ls in (("a31", "-"), ("nano", "--")):
    for L_, col in ((4096, "#1b6ca8"), (32768, "#d95f02")):
        ys = [next(r["cap0"] for r in rows if r["model"] == m and r["b"] == b and r["L"] == L_) for b in BS]
        axs[0].plot(BS, ys, ls, marker="o", color=col, label=f"{m} {L_ // 1024}k")
axs[0].set_title("prefill GPU(GPU 0): 긴 요청 prefill·전달 구간의 SwPowerCap 표본 비율")
axs[0].set_xlabel("b")
axs[0].set_ylabel("비율")
axs[0].legend(fontsize=7)
for key, ls in (("a31|gpu0", "-"), ("a31|gpu1", "-"), ("nano|gpu0", "--"), ("nano|gpu1", "--")):
    ys = [d["substrate"]["by_b"][key][str(b)]["cap"] for b in BS]
    axs[1].plot(BS, ys, ls, marker="o", label=key)
axs[1].set_title("b 단계 전체의 SwPowerCap 표본 비율(GPU별)")
axs[1].set_xlabel("b")
axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "d_throttle_by_b.png"), dpi=140)
plt.close(fig)
print("figures ok")
