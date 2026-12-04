"""Inline-SVG line charts for ANALYSIS_PREEMPT_2026-12-04.html (reads report_data_2026-12-04.json, writes figs_2026-12-04.html fragments).
Log-log axes; colors are CSS variables so light/dark both work.  Hover = <title> per point."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "report_data_2026-12-04.json").read_text())
LENS = ["1024", "4096", "16384", "32768", "65536", "126976"]
LLAB = {"1024": "1k", "4096": "4k", "16384": "16k", "32768": "32k", "65536": "64k", "126976": "124k"}
W, H, ML, MR, MT, MB = 640, 300, 64, 110, 16, 44


def chart(series, xs, xlab, ylab, ylog=True, xlog=True, yfmt=lambda v: f"{v:g}", xticks=None, yticks=None, title=""):
    allx = [x for s in series for x, _ in s["pts"]]
    ally = [y for s in series for _, y in s["pts"] if y and y > 0]
    fx = (lambda v: math.log10(v)) if xlog else (lambda v: v)
    fy = (lambda v: math.log10(v)) if ylog else (lambda v: v)
    x0, x1 = fx(min(allx)), fx(max(allx))
    y0, y1 = (min(fy(v) for v in (yticks or ally)), max(fy(v) for v in (yticks or ally)))
    if not ylog:
        y0 = 0
    px = lambda v: ML + (fx(v) - x0) / (x1 - x0) * (W - ML - MR)
    py = lambda v: MT + (1 - (fy(v) - y0) / (y1 - y0)) * (H - MT - MB)
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}" class="chart">']
    for t in (yticks or []):
        o.append(f'<line x1="{ML}" x2="{W-MR}" y1="{py(t):.1f}" y2="{py(t):.1f}" class="grid"/><text x="{ML-6}" y="{py(t)+4:.1f}" class="tick" text-anchor="end">{yfmt(t)}</text>')
    for t, lab in (xticks or []):
        o.append(f'<text x="{px(t):.1f}" y="{H-MB+16}" class="tick" text-anchor="middle">{lab}</text>')
    o.append(f'<line x1="{ML}" x2="{W-MR}" y1="{H-MB}" y2="{H-MB}" class="axis"/>')
    o.append(f'<text x="{(ML+W-MR)/2}" y="{H-6}" class="lab" text-anchor="middle">{xlab}</text>')
    o.append(f'<text x="14" y="{(MT+H-MB)/2}" class="lab" text-anchor="middle" transform="rotate(-90 14 {(MT+H-MB)/2})">{ylab}</text>')
    for s in series:
        pts = [(px(x), py(y), x, y) for x, y in s["pts"] if y and y > 0]
        d = " ".join(f"{'M' if i == 0 else 'L'}{a:.1f},{b:.1f}" for i, (a, b, _, _) in enumerate(pts))
        dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
        o.append(f'<path d="{d}" fill="none" stroke="var({s["color"]})" stroke-width="2"{dash}/>')
        for a, b, x, y in pts:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="var({s["color"]})" stroke="var(--surface)" stroke-width="2"><title>{s["name"]} · {s["xfmt"](x)}: {yfmt(y)}</title></circle>')
        a, b, _, _ = pts[-1]
        o.append(f'<text x="{a+10:.1f}" y="{b+4+s.get("dy",0):.1f}" class="dl">{s["name"]}</text>')
    o.append("</svg>")
    return "\n".join(o)


def fig_gap():
    g = D["gap"]
    lx = lambda x: LLAB[str(x)]
    s = [{"name": "캐시 끔", "color": "--s1", "dy": 12, "xfmt": lx, "pts": [(int(L), g["off|interval=64"][L]["med"]) for L in LENS]},
         {"name": "캐시 켬", "color": "--s2", "xfmt": lx, "pts": [(int(L), g["on|interval=64"][L]["med"]) for L in LENS]},
         {"name": "무부하 TTFT", "color": "--muted", "dash": True, "dy": -10, "xfmt": lx, "pts": [(int(L), D["idle_ttft"][L]) for L in LENS]}]
    return chart(s, None, "입력 길이(토큰, 로그)", "초(로그)", yticks=[0.05, 0.1, 0.5, 1, 5, 10, 20], xticks=[(int(L), LLAB[L]) for L in LENS],
                 yfmt=lambda v: f"{v:g} s" if v >= 1 else f"{v*1000:.0f} ms", title="회수 뒤 다음 토큰까지 간격")


def fig_nb():
    nb = D["neighbor"]
    lx = lambda x: LLAB[str(x)]
    p99 = lambda arm, L: nb[arm][L]["p99"]
    s = [{"name": "강제 회수·캐시 끔", "color": "--s1", "xfmt": lx, "pts": [(int(L), (p99("off_forced0", L) + p99("off_forced1", L)) / 2) for L in LENS]},
         {"name": "강제 회수·캐시 켬", "color": "--s2", "xfmt": lx, "pts": [(int(L), (p99("on_forced0", L) + p99("on_forced1", L)) / 2) for L in LENS]},
         {"name": "대조(회수 없음)", "color": "--muted", "dash": True, "xfmt": lx, "pts": [(int(L), (p99("off_control0", L) + p99("on_control0", L)) / 2) for L in LENS]}]
    return chart(s, None, "입력 길이(토큰, 로그)", "토큰 간격 p99(로그)", yticks=[0.01, 0.1, 1, 10, 20], xticks=[(int(L), LLAB[L]) for L in LENS],
                 yfmt=lambda v: f"{v:g} s" if v >= 1 else f"{v*1000:.0f} ms", title="회수되지 않은 요청의 토큰 간격 p99")


def fig_ladder():
    lad = D["ladder"]
    s = [{"name": "TTFT p50", "color": "--s1", "xfmt": lambda x: f"{x:.3f} req/s", "pts": [(r["real"], r["ttft_p50"]) for r in lad]}]
    return chart(s, None, "실현 요청률(req/s)", "TTFT p50(초, 로그)", xlog=False, yticks=[1, 2, 5, 10, 20, 50, 100],
                 xticks=[(r["real"], f'{r["rate"]:g}') for r in lad], yfmt=lambda v: f"{v:g} s", title="사다리 칸별 TTFT")


if __name__ == "__main__":
    out = {"gap": fig_gap(), "nb": fig_nb(), "ladder": fig_ladder()}
    (HERE / "figs_2026-12-04.json").write_text(json.dumps(out, ensure_ascii=False))
    print("ok", {k: len(v) for k, v in out.items()})
