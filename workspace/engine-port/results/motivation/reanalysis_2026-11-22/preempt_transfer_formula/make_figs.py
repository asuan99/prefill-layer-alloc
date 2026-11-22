"""Figures for the preempt-and-transfer formula note (reads out.json). Formula values, not measurements."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
HERE = os.path.dirname(os.path.abspath(__file__))
for f in fm.findSystemFonts():
    if "NotoSansCJK-Regular" in f: fm.fontManager.addfont(f); plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name(); break
plt.rcParams["font.family"] = ["Noto Sans CJK KR"] if any(f.name == "Noto Sans CJK KR" for f in fm.fontManager.ttflist) else plt.rcParams["font.family"]
d = json.load(open(os.path.join(HERE, "out.json")))
COL = {"a4": "#2a78d6", "a13": "#eb6834", "a22": "#1baf7a", "a31": "#eda100"}
NAME = {"a4": "attention 4 · Mamba 27 (Nano)", "a13": "attention 13 · Mamba 18", "a22": "attention 22 · Mamba 9", "a31": "attention 31 · Mamba 0"}
INK, MUTE, GRID, BG = "#1f1f1e", "#6b6a63", "#e4e3dd", "#fcfcfb"
def base(title, xl, yl):
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=160); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_title(title, loc="left", fontsize=12.5, color=INK, pad=12); ax.set_xlabel(xl, color=MUTE); ax.set_ylabel(yl, color=MUTE)
    ax.grid(True, which="major", color=GRID, lw=0.8); ax.tick_params(colors=MUTE, length=0)
    for s in ax.spines.values(): s.set_visible(False)
    xs = [r["ctx"] for r in d["variants"]["a4"]["rows"]]
    ax.set_xticks(xs); ax.set_xticklabels([f"{x // 1024}k" for x in xs]); ax.set_xlim(xs[0] * 0.9, xs[-1] * 2.6)
    return fig, ax, xs
def lines(ax, xs, key, scale, fmt, dy={}, loc="upper left"):
    for v, c in COL.items():
        ys = [r[key] / scale for r in d["variants"][v]["rows"]]
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=4.5, mec=BG, mew=1, label=NAME[v])
        ax.annotate(f"{v}  {fmt(ys[-1])}", (xs[-1], ys[-1]), xytext=(8, dy.get(v, 0)), textcoords="offset points", va="center", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc=loc)

fig, ax, xs = base("요청 하나를 옮길 때 보내야 하는 양  B(c) = s + k·c   (식 계산, 측정 아님)", "멈춘 시점의 문맥 길이 c (토큰)", "전송 바이트 (GB)")
lines(ax, xs, "bytes", 1e9, lambda y: f"{y:.1f} GB")
cx = d["c_layer_equal"]; ax.axvline(cx, color=MUTE, lw=1, ls=(0, (4, 3)))
ax.annotate(f"c = {cx:,.0f} 토큰\nattention 한 층 = Mamba 한 층\n(이보다 길면 Mamba가 많을수록 적게 보냄)", (cx, 0.066), xytext=(8, 0), textcoords="offset points", fontsize=9, color=MUTE, va="bottom")
ax.set_ylim(0.06, 22)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fig1_transfer_bytes.png"), facecolor=BG); plt.close(fig)

fig, ax, xs = base("옮기기가 다시 계산보다 싸지는 전달 속도  v*(c) = B(c) ÷ T_re(c)   (식 계산, 측정 아님)", "멈춘 시점의 문맥 길이 c (토큰)", "전달 속도 (GB/s) — 선보다 위면 옮기기가 유리")
lines(ax, xs, "v_breakeven_Bps", 1e9, lambda y: f"{y:.2f}", dy={"a22": -5, "a31": 5}, loc="lower left")
ax.axhline(1.3, color=MUTE, lw=1, ls=(0, (4, 3))); ax.annotate("1.3 GB/s = bring-up 참고값(TCP loopback, 측정 아님)", (xs[-1] * 2.5, 1.3), xytext=(0, 5), textcoords="offset points", fontsize=9, color=MUTE, ha="right", va="bottom")
ax.set_ylim(0.09, 3)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "figures", "fig2_breakeven_speed.png"), facecolor=BG); plt.close(fig)
