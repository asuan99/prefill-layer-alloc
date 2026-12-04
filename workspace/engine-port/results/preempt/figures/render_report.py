"""Render ANALYSIS_PREEMPT_2026-12-04.html from the template + figs + report data (all numbers from report_data_2026-12-04.json)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "report_data_2026-12-04.json").read_text())
F = json.loads((HERE / "figs_2026-12-04.json").read_text())
T = (HERE / "report_template_2026-12-04.html").read_text()

rows = []
for frac in ("0.6", "0.9", "1.2"):
    cs = [c for c in D["freq_cells"] if str(c["frac"]) == frac]
    cl = D["freq_label"]["cells"][frac]
    real = sorted({round(c["realized_rate"], 3) for c in cs})
    t50 = sorted(c["ttft"]["p50"] for c in cs)
    t95 = sorted(c["ttft"]["p95"] for c in cs)
    rows.append(f"<tr><td>{frac} λsat ({cl['rate']} req/s)</td><td>{', '.join(str(r) for r in real)}</td><td>{cl['requests']:,}</td><td>{cl['retracted']} / {cl['retracted_hi']}</td>"
                f"<td>{t50[0]:.1f}–{t50[-1]:.1f} s</td><td>{t95[0]:.1f}–{t95[-1]:.1f} s</td></tr>")
lad = []
for r in D["ladder"]:
    lad.append(f"<tr><td>{r['rate']}</td><td>{r['real']:.3f}</td><td>{r['slope']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]</td><td>{'포화' if r['sat'] else '—'}</td><td>{r['ttft_p50']:.1f} s</td><td>{r['ttft_p95']:.1f} s</td></tr>")
gap = []
for L, lab in (("1024", "1k"), ("4096", "4k"), ("16384", "16k"), ("32768", "32k"), ("65536", "64k"), ("126976", "124k")):
    off, on = D["gap"]["off|interval=64"][L], D["gap"]["on|interval=64"][L]
    nb = D["neighbor"]
    p99 = lambda a: (nb[a + "0"][L]["p99"] + nb[a + "1"][L]["p99"]) / 2
    gap.append(f"<tr><td>{lab}</td><td>{off['med']:.3f} s</td><td>{D['idle_ttft'][L]:.3f} s</td><td>{on['med']*1000:.0f} ms</td><td>{p99('off_forced'):.3f} s</td><td>{nb['off_control0'][L]['p99']*1000:.0f} ms</td><td>{p99('on_forced')*1000:.0f} ms</td></tr>")
lab = D["freq_label"]
out = (T.replace("{{FIG_GAP}}", F["gap"]).replace("{{FIG_NB}}", F["nb"]).replace("{{FIG_LADDER}}", F["ladder"])
       .replace("{{FREQ_ROWS}}", "\n".join(rows)).replace("{{LADDER_ROWS}}", "\n".join(lad)).replace("{{GAP_ROWS}}", "\n".join(gap))
       .replace("{{SAT12}}", f"기울기 {lab['sat12']['slope']:.3f}, 95% CI [{lab['sat12']['lo']:.3f}, {lab['sat12']['hi']:.3f}], run {lab['sat12']['n_runs']}개"))
assert "{{" not in out
(HERE.parent / "ANALYSIS_PREEMPT_2026-12-04.html").write_text(out)
print("written")
