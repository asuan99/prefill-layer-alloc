"""Figure + HTML of the two-GPU comparison, numbers read from out_2026-12-16 only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = Path(__file__).parent / "out_2026-12-16"
O = {l: json.loads((D / f"TWOGPU_{l}.json").read_text()) for l in ("0.60", "0.75", "0.90")}
H = json.loads((D / "TWOGPU_POSTHOC.json").read_text())
R = [("S16384|none", "length split 16k"), ("PW|none", "predicted wait"), ("LW|none", "least work"), ("RR|none", "round robin")]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
x = range(3)
for j, (k, n) in enumerate([("one", "1 GPU")] + R):
    c = [O[l]["one_gpu"]["P_vs_N6"] if k == "one" else O[l]["per_router_P_minus_N6"][k] for l in O]
    y = [100 * v["d_ttft"] for v in c]
    e = [[a - 100 * v["ci_ttft"][0] for a, v in zip(y, c)], [100 * v["ci_ttft"][1] - a for a, v in zip(y, c)]]
    ax[0].bar([i + 0.16 * (j - 2) for i in x], y, 0.15, yerr=e, capsize=2, label=n, color=["#555", "#0072B2", "#56B4E9", "#E69F00", "#D55E00"][j])
ax[0].axhline(3, color="k", ls="--", lw=.8); ax[0].set_xticks(list(x), list(O)); ax[0].set_xlabel("load per GPU / saturation"); ax[0].set_ylabel("preemption gain P - N6 (pp)"); ax[0].legend(fontsize=8)
ax[0].set_title("Gain from preemption, by routing (simulated)", fontsize=10)
for k, n, c in [("S16384|none", "length split 16k", "#0072B2"), ("LW|none", "least work", "#E69F00")]:
    for a, ls in (("N6", "--"), ("P", "-")):
        ax[1].plot(list(x), [100 * O[l]["router_table"][f"{a}|{k}"]["ttft"] for l in O], ls=ls, marker="o", color=c, label=f"{a}, {n}")
ax[1].set_xticks(list(x), list(O)); ax[1].set_xlabel("load per GPU / saturation"); ax[1].set_ylabel("TTFT attainment (%)"); ax[1].set_ylim(50, 100); ax[1].legend(fontsize=8); ax[1].set_title("Routing matters more than preemption (simulated)", fontsize=10)
fig.tight_layout(); fig.savefig(D / "twogpu_gain.png", dpi=150)
p = lambda v: f"{100 * v:.1f}"
d = lambda c: f"{100 * c['d_ttft']:+.1f} [{100 * c['ci_ttft'][0]:+.1f}, {100 * c['ci_ttft'][1]:+.1f}]"
rows = "".join(f"<tr><td>{l}{' (기술값)' if l == '0.90' else ''}</td><td>{p(o['arms']['F0']['ttft'])}</td><td>{p(o['arms']['N6']['ttft'])}</td><td>{p(o['arms']['P']['ttft'])}</td><td>{d(o['Q1_P_vs_N6'])}</td><td>{o['labels']['Q1'] if l != '0.90' else '—'}</td><td>{d(o['one_gpu']['P_vs_N6'])}</td></tr>" for l, o in O.items())
rt = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{p(O[l]['router_table']['N6|' + k]['ttft'])}</td><td>{d(O[l]['per_router_P_minus_N6'][k])}</td>" for l in O) + "</tr>" for k, n in (("S16384|none", "길이 16k 기준 분리"), ("PW|none", "예상 대기가 짧은 쪽"), ("LW|none", "남은 일감이 적은 쪽"), ("RR|none", "번갈아")))
html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>2대 시뮬레이터 비교 결과</title><style>body{{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;line-height:1.55}}table{{border-collapse:collapse;margin:.6rem 0}}td,th{{border:1px solid #bbb;padding:.25rem .5rem}}img{{max-width:100%}}</style></head><body>
<p><b>CPU 재분석 · 미감사 · 인용 불가 · 전부 [유도]. 2대 실측 보정 없음. 서빙 이득이 아니다.</b> 기준: <code>TWOGPU_RULES_2026-12-16.html</code>(커밋 cdfd19a5, 평가 전).</p>
<h1>2대에서는 요청을 길이로 나누는 것이 선점보다 훨씬 중요하다 (시뮬레이터)</h1>
<h2>1. GPU 안 선점</h2><p>첫 토큰 기한 달성률(%). 각 정책은 홀수 창에서 고른 가장 좋은 배분을 쓴다(판정 부하에서는 모두 16k 길이 분리).</p>
<table><tr><th>GPU당 부하 / λsat</th><th>F0</th><th>N6</th><th>P</th><th>P − N6 (%p)</th><th>라벨</th><th>1대 P − N6</th></tr>{rows}</table>
<h2>2. 배분 방식별</h2><table><tr><th rowspan="2">배분</th>{''.join(f'<th colspan="2">{l}</th>' for l in O)}</tr><tr>{'<th>N6</th><th>P − N6</th>' * 3}</tr>{rt}</table><p>배분이 나쁠수록 선점의 이득이 크다. 배분별 값은 기술값이다.</p><img src="twogpu_gain.png" alt="선점 이득과 배분">
<h2>3. GPU 간 상태 이동</h2><p>등록 비교의 라벨은 0.60 {O['0.60']['labels']['Q2']}, 0.75 {O['0.75']['labels']['Q2']}이다. 다만 "이동"에 항상 "대기 요청 가져오기"를 묶어, 가장 좋은 길이 분리와 섞이면 불리한 비교가 됐다(설계 결함). 같은 배분에서 이동만 켜고 끈 사후 비교는 0.60에서 {d(H['0.60']['move-steal'])}, 0.75에서 {d(H['0.75']['move-steal'])} %p로 효과가 없다. 길이 분리와 이동만 결합한 경우는 시험하지 않았다.</p>
<h2>4. goodput (사후 확인)</h2><p>고른 설정끼리는 P가 크게 높지만 decode 보류 문턱이 달라서다(N6 0.1 s, P 0.05 s). 문턱을 같게 하면 P − N6 goodput은 0.05 s에서 {100*H['0.60']['P-N6 same gate']['0.05']['d_goodput']:+.1f}/{100*H['0.75']['P-N6 same gate']['0.05']['d_goodput']:+.1f}, 0.1 s에서 {100*H['0.60']['P-N6 same gate']['0.1']['d_goodput']:+.1f}/{100*H['0.75']['P-N6 same gate']['0.1']['d_goodput']:+.1f} %p(부하 0.60/0.75)다. 선점의 goodput 이득으로 읽지 않는다.</p>
<h2>5. 등록 기준에 따른 판단</h2><p>판정 부하 두 곳에서 GPU 안 선점과 이동이 모두 GAIN이 아니다. 따라서 "선점이 2대에서 첫 토큰 기한을 올린다"를 논문 중심 주장으로 삼는 엔진 작업은 권하지 않는다.</p>
<h2>6. 한계</h2><ul><li>Nano·Mooncake 대화 trace·k=5 하나. 16k 분리가 잘 맞는 길이 분포일 수 있다. 길이 비율이 시간에 따라 바뀌거나 배분을 미리 맞추지 못하는 경우는 시험하지 않았다.</li><li>접두 캐시 재사용을 배분에 넣지 않았다.</li><li>평가 창 8개(0.90은 7개). 보정 관문은 1대 F0만 확인했다.</li><li>0.90의 1대 참고값은 trace 길이 때문에 창 수를 32에서 16으로 줄였다(기준 커밋 뒤 수정, 판정과 무관).</li></ul></body></html>"""
(D / "RESULT_TWOGPU_2026-12-16.html").write_text(html)
