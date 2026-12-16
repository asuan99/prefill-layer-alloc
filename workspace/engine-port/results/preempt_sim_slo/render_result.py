#!/usr/bin/env python3
"""RESULT_SLO_2026-12-16.html + figure from EVAL_SLO_*.json and READOUT_SLO.json (no replay).  CPU 재분석·미감사·인용 불가."""
import json
import os
from pathlib import Path

import slo_gate as G
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path(os.path.abspath(__file__)).parent
O = H / "out_2026-12-16"
FORMS = {"mult": "곱셈식", "add": "덧셈식", "long_only": "긴 요청만 조임", "short_only": "짧은 요청만 풂"}
KS = (3, 5, 10)
NM = {"F0": "F0(FCFS, Premix형 자리)", "B": "Bullet형", "X": "MuxWise형", "XT": "MuxWise형, 늦은 요청 뒤로", "XS": "MuxWise형, 짧은 순"}
e = {(f, k): json.loads((O / f"EVAL_SLO_{f}_k{k}.json").read_text()) for f in FORMS for k in KS}
ro = json.loads((O / "READOUT_SLO.json").read_text())
SG = {"+": "양", "-": "음", "0": "구별 안 됨"}
ST = {"kept": "유지", "little_room": "부호 미확인, 여지 작음(N* ≥ 0.90)", "depends_on_length_proportional_room": "임계가 길이에 비례해 늘어나는 데 의존", "lost_but_kept_when_only_long_tightened": "유지 안 됨, 긴 요청만 조이면 유지",
      "lost_cause_unresolved": "유지 안 됨, 원인 미상", "no_candidate": "판정할 정책 없음"}


def versus(x, a, b):
    """Difference of two evaluated arms from the stored window counts (same resampling as the gate)."""
    o = x["ok_ttft"]
    t = lambda q: {int(w): {"ok_ttft": v[0], "n": v[1]} for w, v in o[q].items()}  # noqa: E731
    return {"d_ttft": sum(o[a][w][0] - o[b][w][0] for w in o[a]) / sum(v[1] for v in o[a].values()), "ci95": G.boot_ci(t(a), t(b), "ok_ttft", G.S.EVAL)}


d = lambda c, ci=True: f"{100 * c['d_ttft']:+.1f}" + (f" [{100 * c['ci95'][0]:.1f}, {100 * c['ci95'][1]:.1f}]" if ci else "")  # noqa: E731
p3 = lambda x: f"{x:.3f}"  # noqa: E731


def tab(head, rows):
    return "<div class='s'><table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</table></div>"


plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 10})
fig, axs = plt.subplots(1, 4, figsize=(13, 4.3), sharey=True)
for ax, f in zip(axs, FORMS):
    for off, a, col, mk in ((-0.12, "P*", "#2a78d6", "o"), (0.12, "Pb", "#eb6834", "s")):
        c = [e[f, k]["cmp"][f"{a}-N*"] for k in KS]
        y = [100 * x["d_ttft"] for x in c]
        ax.errorbar([i + off for i in range(3)], y, yerr=[[v - 100 * x["ci95"][0] for v, x in zip(y, c)], [100 * x["ci95"][1] - v for v, x in zip(y, c)]], fmt=mk, color=col, ms=8, lw=2, capsize=3,
                    label={"P*": "P* (decode 이유 정지 포함)", "Pb": "Pb 정책 (decode gate 없음)"}[a])
    ax.axhline(0, color="#191919", lw=1)
    ax.axhline(3, color="#8a8a8a", lw=1, ls="--")
    ax.set_xticks(range(3), [f"k = {k}" for k in KS]); ax.set_xlim(-0.5, 2.5); ax.set_title(FORMS[f], fontsize=11); ax.grid(axis="y", color="#e6e6e6", lw=0.7); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("비선점 최선 대비 TTFT 달성률 차 (%p)")
axs[3].text(2.45, 3.15, "3 %p", ha="right", color="#666666", fontsize=9)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
fig.suptitle("덧셈식에서는 Pb 정책이 비선점 최선(N*)과 구별되지 않는다 (평가 창, 95 % 구간, CPU 재분석·미감사·인용 불가)", fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(H / "figures/result_gain_by_formula.png", dpi=140)

main = tab(["임계 식", "k", "F0", "N*", "P*", "Pb", "Δ(P* − N*) %p", "부호", "Δ(Pb − N*) %p", "부호", "decode 이유 정지 / P* 정지", "P* rev1 라벨", "Pb rev1 라벨"],
           [[FORMS[f], k] + [p3(x["summary"][a]["ttft"]["attain"]) for a in ("F0", "N*", "P*", "Pb")] + [d(x["cmp"]["P*-N*"]), SG[x["cmp"]["P*-N*"]["sign"]], d(x["cmp"]["Pb-N*"]), SG[x["cmp"]["Pb-N*"]["sign"]],
             "{:,} / {:,}".format(*ro["pause_for_decode"][f"{f}_k{k}"]["P*"]), x["cmp"]["P*-N*"]["rev1_label"], x["cmp"]["Pb-N*"]["rev1_label"]] for (f, k), x in e.items()])
read = tab(["정책", "k = 3", "k = 5", "k = 10"], [[a] + [ST[ro["formula"][a]["per_k"][str(k)]] for k in KS] for a in ("P*", "Pb")])
wide = lambda c: f"[{100 * c['ci98_3'][0]:.1f}, {100 * c['ci98_3'][1]:.1f}] · [{100 * c['t_interval'][0]:.1f}, {100 * c['t_interval'][1]:.1f}]"  # noqa: E731
wid = tab(["임계 식", "k", "P* − N*: 98.3 % · 창별 t", "Pb − N*: 98.3 % · 창별 t"], [[FORMS[f], k, wide(e[f, k]["cmp"]["P*-N*"]), wide(e[f, k]["cmp"]["Pb-N*"])] for f in ("add", "long_only") for k in KS])
cls = tab(["임계 식", "k", "정책"] + ["S", "M", "L", "XL"], [[FORMS[f], k, a] + [f"{100 * v['d_ttft']:+.1f} ({SG[v['sign']]})" for v in x["cmp"][f"{a}-N*"]["class"].values()] for (f, k), x in e.items() for a in ("P*", "Pb")])
prior = tab(["비교"] + [f"k = {k}" for k in KS], [[f"P* − {NM[a]}"] + [f"{d(e['mult', k]['cmp'][f'P*-{a}'])} {SG[e['mult', k]['cmp'][f'P*-{a}']['sign']]}" for k in KS] for a in NM] +
            [["P* − (MuxWise형 정지 + P* 대기열), 기술값"] + [f"{d(e['mult', k]['cmp']['P*-XQ'])} {SG[e['mult', k]['cmp']['P*-XQ']['sign']]}" for k in KS]])
chunk = tab(["chunk", "비교"] + [f"k = {k}" for k in KS], [[m[1:], f"같은 chunk: P* − {NM[a]}"] + [f"{d(e['mult', k]['cmp_chunk'][m][f'P*-{a}'])} {SG[e['mult', k]['cmp_chunk'][m][f'P*-{a}']['sign']]}" for k in KS] for m in ("c2048", "c1024") for a in NM] +
            [[m[1:], f"{NM[a]}(이 chunk) − P*(8,192)"] + [f"{d(e['mult', k]['cmp_chunk'][m][f'{a}(this chunk)-P*(8192)'])} {SG[e['mult', k]['cmp_chunk'][m][f'{a}(this chunk)-P*(8192)']['sign']]}" for k in KS] for m in ("c2048", "c1024") for a in NM])
oth = tab(["임계 식", "k"] + [f"P* − {NM[a]}" for a in ("B", "X", "XT", "XS")], [[FORMS[f], k] + [f"{d(e[f, k]['cmp'][f'P*-{a}'])} {SG[e[f, k]['cmp'][f'P*-{a}']['sign']]}" for a in ("B", "X", "XT", "XS")] for f in ("add", "long_only", "short_only") for k in KS])
k1 = tab(["임계 식", "k", "Δ(P* − N6) %p", "부호", "그중 XL", "rev1 라벨", "Δ(P* − MuxWise형) %p"], [[FORMS[f], k, d(x["P*-N6"]), SG[x["P*-N6"]["sign"]], f"{100 * x['P*-N6']['class']['XL']['d_ttft']:+.1f}", x["P*-N6"]["rev1_label"], d(x["P*-X"])]
                                                                                              for f in FORMS for k in KS for x in [e[f, k]["cmp_k1"]]])
k1s = lambda f, k: f"{100 * e[f, k]['summary_k1']['P*']['acts']['pause_p_for_decode'] / e[f, k]['summary_k1']['P*']['acts']['pause_p']:.0f}"  # noqa: E731
p99 = lambda f, k, a: f"{e[f, k]['summary'][a]['ttft_s']['p99']:.1f}"  # noqa: E731
assert all(e[f, k]["summary"]["F0"]["ttft_s"]["p99"] < min(e[f, k]["summary"][a]["ttft_s"]["p99"] for a in ("N*", "P*", "Pb")) for f in FORMS for k in KS)


def rate(s):
    c, q = s["checks"]["XL"], s["holds"]["XL"]
    return f"{q:,} / {c:,} ({100 * q / c:.0f} %)" if c else "—"


desc = tab(["임계 식", "k", "정책", "TTFT p50 / p95 / p99 (s)", "정지(양보 · 주차)", "동시 주차 최대", "체류 p99 / 최대 (s)", "XL이 멈출 요청일 때 정지 조건 성립 / 검사", "decode 쪽 누적", "TTFT ∧ 누적", "TTFT ∧ ITL p95"],
           [[FORMS[f], k, a, " / ".join(f"{s['ttft_s'][q]:.1f}" for q in ("p50", "p95", "p99")), f"{s['acts']['pause_p']:,} ({s['acts']['pause_yield']:,} · {s['acts']['pause_parked']:,})", s["max_parked"],
             f"{s['dwell_s']['p99']:.0f} / {s['dwell_s']['max']:.0f}" if s["dwell_s"] else "—", rate(s), p3(s["dec"]["attain"]), p3(s["joint"]["attain"]), p3(s["ttft_and_itl_p95"])]
            for f in ("mult", "add", "long_only", "short_only") for k in KS for a in ("N*", "P*", "Pb") for s in [e[f, k]["summary"][a]]])
D = lambda f, k, n: d(e[f, k]["cmp"][n])  # noqa: E731
neg = lambda f, k, n: ", ".join(x for x, v in e[f, k]["cmp"][n]["class"].items() if v["sign"] == "-") or "없음"  # noqa: E731
sh = lambda f, k: 100 * ro["pause_for_decode"][f"{f}_k{k}"]["P*"][0] / ro["pause_for_decode"][f"{f}_k{k}"]["P*"][1]  # noqa: E731
itl = lambda f, k, a: p3(e[f, k]["summary"][a]["ttft_and_itl_p95"])  # noqa: E731
xr = lambda f, k: 100 * e[f, k]["summary"]["P*"]["holds"]["XL"] / e[f, k]["summary"]["P*"]["checks"]["XL"]  # noqa: E731
assert ro["prior"]["higher_than_every_prior_arm_all_k"]
assert [ro["formula"]["P*"]["per_k"][str(k)] for k in KS] == ["kept", "kept", "little_room"]
assert [ro["formula"]["Pb"]["per_k"][str(k)] for k in KS] == ["depends_on_length_proportional_room", "lost_but_kept_when_only_long_tightened", "little_room"]
STATUS = "결과 감사 r1(AUDIT_result_r1_2026-12-16.md, BLOCKER 0·MAJOR 5·MINOR 6) 반영본. 수치와 판독 라벨은 재현됐고, 감사 전 판의 “Pb 규칙의 이득이 사라진다”는 해석은 반증돼 고쳤다."
html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>선점 재생의 TTFT 기준 확인과 선행 규칙 비교: 결과</title><style>
body{{font:15px/1.65 system-ui,sans-serif;max-width:1180px;margin:2em auto;padding:0 1em;color:#191919;background:#fff}}table{{border-collapse:collapse;font-size:13px;margin:1em 0}}
td,th{{border:1px solid #ccc;padding:4px 7px;text-align:left;vertical-align:top}}.n{{background:#f4f4f4;padding:.6em 1em}}.s{{overflow-x:auto}}img{{max-width:100%}}h2{{margin-top:1.8em}}</style></head><body>
<h1>선점 재생의 TTFT 기준 확인과 선행 규칙 비교: 결과</h1>
<p class="n">CPU 재분석·미감사·인용 불가 (2026-12-16). {STATUS} 사전등록 PREREG_SLO_rev1_2026-12-16.html(봉인 2b5ee19d), 튜닝 선택 커밋 1ab252d4, 평가 창 1회 968e7953. 곱셈식 F0·N*·P*는 봉인된 관문 값과 일치했다. 값은 FCFS만 보정된 재생 시뮬레이터의 것이며 GPU 측정이 아니다.</p>
<h2>1. 판독</h2>
<ol><li><b>기준 질문, P*:</b> 덧셈식에서 k = 3({D('add', 3, 'P*-N*')} %p)과 k = 5({D('add', 5, 'P*-N*')} %p)는 부호가 유지된다. k = 10({D('add', 10, 'P*-N*')} %p)은 부호가 확인되지 않았고, 비선점 정책이 이미 {p3(e['add', 10]['summary']['N*']['ttft']['attain'])}이라 이득이 날 여지가 작다(창 12 하나를 빼면 양이 되는 경계값이다). 세 k가 모두 유지된 것이 아니므로 “덧셈식에서도 부호가 유지된다”는 전체 문장은 쓰지 않는다. k = 5와 k = 10의 값은 3 %p에 못 미치고, rev1 네 조건은 세 k 모두 불통과이며, 손해 본 등급은 k = 3 {neg('add', 3, 'P*-N*')}, k = 5 {neg('add', 5, 'P*-N*')}이다.</li>
<li><b>기준 질문, Pb 정책(decode gate 없음):</b> 덧셈식의 어느 k에서도 부호가 유지되지 않는다({D('add', 3, 'Pb-N*')}, {D('add', 5, 'Pb-N*')}, {D('add', 10, 'Pb-N*')} %p). k = 3에서 이득은 임계가 길이에 비례해 늘어나는 데 의존한다. 긴 요청의 여유, 여유순 정렬의 길이 정보, 전체 기준의 빡빡함 중 무엇 때문인지는 가르지 못한다. k = 5에서는 긴 요청만 조이면 유지되므로({D('long_only', 5, 'Pb-N*')} %p) 길이 비례 여유로 귀속하지 않는다. 다만 이 값은 98.3 % 구간이 0을 포함하고, 감사 r1의 계산에서 창 하나를 뺀 16가지 중 5가지는 95 % 구간도 0을 포함하는 약한 근거다({wide(e['long_only', 5]['cmp']['Pb-N*']).split(' · ')[0]}). k = 10은 여지가 작다. 긴 요청만 조이는 식에서 양이 아닌 k는 Pb의 k = 3({D('long_only', 3, 'Pb-N*')} %p)이고, P*에는 없다. 덧셈식에서 Pb가 손해 본 등급은 k = 3 {neg('add', 3, 'Pb-N*')}, k = 5 {neg('add', 5, 'Pb-N*')}이며 세 값 모두 3 %p에 못 미치고 rev1 네 조건은 세 k 모두 불통과다. decode 쪽 Δ는 {100 * e['add', 3]['cmp']['Pb-N*']['d_dec']:+.1f} / {100 * e['add', 5]['cmp']['Pb-N*']['d_dec']:+.1f} / {100 * e['add', 10]['cmp']['Pb-N*']['d_dec']:+.1f} %p다. <b>이 비교는 정지 규칙 하나의 효과가 아니다.</b> N*에는 decode gate와 짧은 순 정렬이 들어갈 수 있고 Pb에는 없다. 정렬이 같은 N3(여유순, 정지와 gate 없음)과 비교하면 Pb는 덧셈식 세 k에서 {d(versus(e['add', 3], 'Pb', 'N3'))}, {d(versus(e['add', 5], 'Pb', 'N3'))}, {d(versus(e['add', 10], 'Pb', 'N3'))} %p 높다(기술값, 모두 3 %p 미만).</li>
<li><b>둘의 차이:</b> 덧셈식 P*의 정지 중 {sh('add', 3):.0f} / {sh('add', 5):.0f} / {sh('add', 10):.0f} %는 decode가 급해서 멈춘 것이다(건수 비중이며 이득의 몫이 아니다. 곱셈식 {sh('mult', 3):.0f} / {sh('mult', 5):.0f} / {sh('mult', 10):.0f} %). 덧셈식 P*의 이득을 Pb 규칙의 이득으로 쓰지 않는다.</li>
<li><b>선행 규칙 질문:</b> 곱셈식에서 열다섯 비교가 모두 양이다. 같은 8,192 토큰 chunk 경계에서 규칙만 비교하면 P*는 선행 규칙을 본뜬 정책 각각보다 TTFT 달성률이 높다. 작은 chunk에서도 같은 chunk끼리는 세 k 모두 P*의 TTFT 달성률이 높다(chunk 2,048·k = 3의 “TTFT ∧ ITL p95”는 P* {p3(e['mult', 3]['summary_chunk']['c2048']['P*']['ttft_and_itl_p95'])}, 늦은 요청을 뒤로 보내는 MuxWise형 {p3(e['mult', 3]['summary_chunk']['c2048']['XT']['ttft_and_itl_p95'])}으로 반대다). 그러나 2,048·1,024 토큰에서 멈추는 MuxWise형 세 가지는 세 k 모두 8,192 토큰의 P*보다 높다(작은 chunk의 추가 비용이 모형에 없어 낙관적인 값). 덧셈식 k = 5, 10에서는 선행형 최선과 구별되지 않는다. 이 결론은 동시 주차에 제한이 없는 P*의 것이며 엔진 형태로 옮겨지지 않는다(5절).</li></ol>
{read}
<img src="figures/result_gain_by_formula.png" alt="임계 식과 k별 P*와 Pb의 이득">
<h2>2. 전체 표</h2>{main}<p>k별 실패 문장에 쓰는 더 넓은 구간(%p).</p>{wid}
<h3>Pb 정책과 N3: 정렬이 같은 비교 (기술값, 사전등록에 없던 비교)</h3><p>감사 r1이 지적한 뒤 저장된 건수로 계산했다. 둘 다 여유순 정렬이고 decode gate가 없다. 포기 시간과 끼워 넣기는 각자 튜닝한 값이다.</p>{tab(["임계 식"] + [f"k = {k}" for k in KS], [[FORMS[f]] + [d(versus(e[f, k], "Pb", "N3")) for k in KS] for f in FORMS])}
<h2>3. 등급별 Δ TTFT (%p, N* 대비)</h2><p>길이 등급 사이에서는 부호와 교차 k만 비교한다.</p>{cls}
<h2>4. 선행 규칙을 본뜬 정책과의 비교</h2><p>곱셈식, chunk 8,192. 차이의 크기는 우리가 정한 대기열 순서에 의존하므로 인용하지 않는다.</p>{prior}
<p>선행형 최선(튜닝 창에서 고름)과의 Δ(기술값): 곱셈식 {" / ".join(d(e["mult", k]["cmp"]["P*-prior_best"]) for k in KS)} %p로 셋 다 3 %p 미만, 덧셈식 {" / ".join(d(e["add", k]["cmp"]["P*-prior_best"]) for k in KS)} %p다.</p>
<p>선행형의 N* 대비 decode 쪽 Δ(%p, 곱셈식).</p>{tab(["정책"] + [f"k = {k}" for k in KS], [[NM[a]] + [f"{100 * e['mult', k]['cmp'][f'{a}-N*']['d_dec']:+.1f}" for k in KS] for a in NM])}
<p>작은 chunk(기술값).</p>{chunk}<p>다른 임계 식(기술값). 덧셈식 k = 5와 10에서 P*는 늦은 요청을 뒤로 보내는 MuxWise형과 구별되지 않는다.</p>{oth}
<h2>5. 엔진에 넣는 형태: 동시 주차 1개 제한 (기술값)</h2>
{k1}
<ul><li>이 형태의 P* 정지 중 decode 이유는 곱셈식 k = 3, 5에서 {k1s("mult", 3)}, {k1s("mult", 5)} %, 덧셈식에서 {k1s("add", 3)}, {k1s("add", 5)}, {k1s("add", 10)} %다. 1절의 값은 제한 없는 형태의 것이다. 이 값을 Pb 규칙의 이득으로 쓰지 않는다.</li>
<li>이 표의 N6에는 짧은 순 정렬이 없어 N*보다 약한 칸이 있다. 같은 P*를 N*와 비교한 덧셈식 값은 감사 r1의 재생 계산으로 +4.0 [3.1, 4.9], +2.0 [1.4, 2.7], +0.7 [−0.1, 1.5] %p이며 k = 10은 구별되지 않는다.</li>
<li>곱셈식에서 이 형태의 P*는 “MuxWise형, 짧은 순”과 k = 5에서 +0.2 [−0.2, 0.6], k = 10에서 −0.3 [−0.8, 0.1] %p로 구별되지 않는다(감사 r1의 재생 계산). 선행형 쪽에는 이 형태의 엔진 제약을 넣지 않았으므로 조건이 같지 않다.</li>
<li>“TTFT ∧ ITL p95”는 곱셈식 k = 5에서도 P* {p3(e["mult", 5]["summary_k1"]["P*"]["ttft_and_itl_p95"])}, N6 {p3(e["mult", 5]["summary_k1"]["N6"]["ttft_and_itl_p95"])}로 P*가 낮다.</li></ul>
<h2>6. 함께 내는 값</h2><p>덧셈식에서 P*는 TTFT 달성률이 N*보다 높은 k에서도 “TTFT ∧ ITL p95”가 N*보다 낮다(k = 3 {itl('add', 3, 'P*')} 대 {itl('add', 3, 'N*')}, k = 5 {itl('add', 5, 'P*')} 대 {itl('add', 5, 'N*')}). Pb는 더 높다({itl('add', 3, 'Pb')}, {itl('add', 5, 'Pb')}). 덧셈식에서 P*의 TTFT p99는 세 k 모두 N*보다 길다({", ".join(p99("add", k, "P*") + " 대 " + p99("add", k, "N*") for k in KS)} s). F0는 {p99("mult", 5, "F0")} s로, 네 임계 식의 모든 k에서 N*·P*·Pb보다 짧다. 모두 점추정이다. 정지 조건의 성립 비율은 정책 사이에서 비교하지 않는다.</p>{desc}
<h2>7. 사전 예측과 대조</h2>
{tab(["예측 (실행 전)", "결과"], [
["XL이 멈출 요청일 때 정지 조건의 성립 비율이 k = 5에서 곱셈식의 절반 아래", f"빗나감. 곱셈식 {xr('mult', 5):.0f} %, 덧셈식 {xr('add', 5):.0f} %로 절반을 조금 넘는다(선택된 설정이 달라 엄밀한 비교는 아님)."],
["덧셈식 전체 Δ: k = 5, 10에서 양, k = 3에서 양이거나 구별 안 됨", "P*는 k = 3, 5 맞음, k = 10 빗나감(구별 안 됨)."],
["덧셈식 XL의 Δ: k = 3, 5에서 음", "맞음."],
["대조의 전체 Δ: 같은 k의 곱셈식보다 작고 k = 5, 10에서 양", "맞음(P*)."],
["MuxWise형은 F0보다 높고 P*보다 낮으며, 차이의 상당 부분은 대기열에서 옴", "곱셈식에서 맞음. 대기열을 P*와 같게 하면 차이가 절반 이하로 준다."]])}
<h2>8. 쓰지 않는 문장과 해석 범위</h2>
<ol><li>P*와 선행형의 차이는 같은 8,192 토큰 chunk 경계에서 규칙만 비교한 값이다. layer 경계에서 멈추는 MuxWise 시스템보다 낫다는 뜻으로도, 주차 1개 제한 엔진 형태가 선행형보다 낫다는 뜻으로도 쓰지 않는다.</li>
<li>선행형과의 차이 크기는 우리가 정한 대기열 순서와 늦은 요청 처리에 의존하므로 크기를 인용하지 않는다.</li>
<li>P*의 이득을 Pb 규칙의 이득으로 쓰지 않는다. Pb − N*가 0 근처인 것을 “Pb 규칙의 이득이 없다”로도 쓰지 않는다.</li>
<li>덧셈식은 긴 요청의 여유와 함께 여유순 정렬의 길이 정보도 없앤다. 부호 변화를 하나로 귀속하지 않는다. “SLO 식과 무관하게 이득이 있다”고 쓰지 않는다.</li>
<li>이 결과는 FCFS만 보정된 재생의 값이고 이미 쓴 평가 창의 재사용이다. 서빙 이득, 독립 재현, TTFT 꼬리 개선으로 인용하지 않으며 CONSENSUS §6 등급은 바꾸지 않는다.</li></ol>
<p>Premix의 규칙은 이 trace와 이 엔진의 캐시에서 시험하지 못했다. 봉인된 관문 판정(k = 5, 곱셈식, 통과)은 바뀌지 않는다. cost model 기여: 없음(측정이 아니라 재생 계산).</p>
</body></html>"""
(H / "RESULT_SLO_2026-12-16.html").write_text(html)
import re  # noqa: E402
t = re.sub(r"</t[dh]>", " | ", re.sub(r"(?s)<style.*?</style>", "", html))
print(re.sub(r"\n\s*\n+", "\n", re.sub(r"<[^>]+>", "", re.sub(r"</(tr|p|li|h\d)>", "\n", t))))
