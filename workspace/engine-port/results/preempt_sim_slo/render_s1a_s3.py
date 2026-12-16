#!/usr/bin/env python3
"""Figure + HTML for S1 item 1 and S3, from out_2026-12-16/S3_coords.json and the sealed TUNED/EVAL files.  CPU 재분석·미감사·인용 불가."""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(os.path.abspath(__file__)).parent
SIM = HERE.parent / "preempt_sim"
sys.path.insert(0, str(SIM))
import ps_metrics as M  # noqa: E402

r = json.loads((HERE / "out_2026-12-16/S3_coords.json").read_text())
KS = ("3", "5", "10")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False, "font.size": 10})
fl = M.Floor({int(k): v for k, v in r["floor_points"].items()})
xs = [round(1024 * 1.02 ** i) for i in range(244)]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
for ax, k in zip(axs, KS):
    ax.plot(xs, [fl(x) for x in xs], color="#8a8a8a", lw=1.5, ls="--", label="단독 TTFT floor(L)")
    ax.plot(xs, [max(0.5, int(k) * fl(x)) for x in xs], color="#2a78d6", lw=2, label="곱셈식 임계 k × floor")
    ax.plot(xs, [max(0.5, fl(x) + r["s_k_s"][k]) for x in xs], color="#eb6834", lw=2, label="덧셈식 임계 floor + s")
    for i, t in enumerate(r["table"][:4]):
        ax.plot([t["L"]] * 2, [t["fcfs_class_p50_s"], t["fcfs_class_p95_s"]], color="#191919", lw=1.5, label="FCFS 재생 등급별 p50(●)–p95(▲)" if i == 0 else None)
        ax.plot(t["L"], t["fcfs_class_p50_s"], "o", color="#191919", ms=8, mec="white")
        ax.plot(t["L"], t["fcfs_class_p95_s"], "^", color="#191919", ms=8, mec="white")
        ax.text(t["L"], t["fcfs_class_p95_s"] * 1.25, t["class"], ha="center", color="#191919")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([1024 * 2 ** i for i in range(8)], ["1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k"])
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100], ["0.1", "0.3", "1", "3", "10", "30", "100"]); ax.minorticks_off()
    ax.set_title(f"k = {k}, s = {r['s_k_s'][k]:.2f} s", fontsize=11); ax.grid(color="#e6e6e6", lw=0.7); ax.set_xlabel("입력 길이 (토큰)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axs[0].set_ylabel("초 (로그 축)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
fig.suptitle("TTFT 임계의 초 단위 위치 — 두 식은 중앙값 7,033 토큰에서 만난다 (CPU 재분석·미감사·인용 불가)", fontsize=12)
fig.tight_layout(rect=(0, 0.07, 1, 1))
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures/s3_thresholds.png", dpi=140)

ev = {c: json.loads((SIM / f"out_2026-12-14/EVAL_{c}.json").read_text()) for c in ("k3", "main", "k10")}
tu = {c: json.loads((SIM / f"out_2026-12-14/TUNED_{c}.json").read_text()) for c in ev}
PD = '{"arm": "Pd", "mixed": false, "tau": 0.0, "theta_g": 0.05, "theta_p": 4.0}'
name = lambda s: " ".join(f"{k}={v}" if k != "arm" else v for k, v in json.loads(s).items())  # noqa: E731
same = "".join(f"<tr><td>{e['cond']['k']}</td><td>{name(e['arms']['N*'])}</td><td>{name(e['arms']['P*'])}</td>"
               f"<td>{tu[c]['summary'][PD]['acts']['pause_p']}</td><td>{tu[c]['summary'][PD]['acts']['pause_parked']}</td>"
               f"<td>{tu[c]['summary'][PD]['dec']['attain']:.4f}</td></tr>" for c, e in ev.items())
f2 = lambda x: f"{x:.2f}"  # noqa: E731
body = ""
for t in r["table"]:
    body += (f"<tr><td>{t['row']}</td><td>{t['L']:,.0f}</td><td>{t['class']}</td><td>{f2(t['floor_s'])}{'' if t['measured'] else ' *'}</td>"
             + "".join(f"<td>{f2(t['mult_s'][k])}{' †' if t['mult_tmin_binds'][k] else ''}</td>" for k in KS)
             + "".join(f"<td>{f2(t['add_s'][k])}</td>" for k in KS)
             + f"<td>6</td><td>{t['bullet_arxiv_s']:.1f}</td><td>{'2' if t['dynamollm_s'] else '—'}</td><td>30</td><td>{f2(t['fcfs_class_p50_s'])}</td><td>{f2(t['fcfs_class_p95_s'])}</td></tr>")
html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>선점 재생 SLO 확인: 임계를 읽는 지점과 초 단위 좌표</title><style>
body{{font:15px/1.6 system-ui,sans-serif;max-width:1180px;margin:2em auto;padding:0 1em;color:#191919;background:#fff}}table{{border-collapse:collapse;font-size:13px;margin:1em 0}}
td,th{{border:1px solid #ccc;padding:4px 7px;text-align:right}}td:first-child,th{{text-align:left}}.l td{{text-align:left}}img{{max-width:100%}}.n{{background:#f4f4f4;padding:.6em 1em}}.s{{overflow-x:auto}}</style></head><body>
<h1>선점 재생 SLO 확인: 임계를 읽는 지점과 초 단위 좌표</h1>
<p class="n">CPU 재분석·미감사·인용 불가 (2026-12-16). 기준 커밋 14a33afc. 봉인된 preempt_sim 파일은 수정하지 않았다. 기준 이름: slowdown 기준 SLO (k × floor).</p>
<h2>1. 정책이 TTFT 임계를 읽는 지점</h2>
<div class="s"><table class="l"><tr><th>위치 (results/preempt_sim/)</th><th>하는 일</th><th>해당 정책</th></tr>
<tr><td>ps_run.py:94 → ps_views.py:40</td><td>T_i = max(0.5, k·floor)로 절대 기한을 만들어 정책에 보여 준다</td><td>전부(F0은 정책 객체 없음)</td></tr>
<tr><td>ps_policy.py:88</td><td>기한순 정렬</td><td>N2</td></tr>
<tr><td>ps_policy.py:53</td><td>여유 = 기한 − 지금 − 남은 prefill 예측 − c0. 아래 세 곳이 이 값을 쓴다</td><td>N1t·N3·N5·N6·Pb·Pc·Pd</td></tr>
<tr><td>ps_policy.py:103</td><td>대기열 순서와 포기(여유 &lt; −τ)</td><td>위와 같음</td></tr>
<tr><td>ps_policy.py:130</td><td>가장 급한 대기 요청 고르기(정지의 방아쇠, 여유 &lt; θ_p)</td><td>Pb·Pc·Pd</td></tr>
<tr><td>ps_policy.py:144</td><td>멈출 요청의 여유 &gt; 급한 요청의 prefill 예측</td><td>Pb·Pc·Pd</td></tr>
<tr><td>ps_run.py:110 → ps_metrics.py:116</td><td>채점(정책 아님). 같은 k를 쓴다</td><td>전부</td></tr></table></div>
<p>F0·N1·N4와 참고 arm O는 TTFT 임계를 읽지 않는다. 첫 토큰이 나온 요청의 여유(ps_policy.py:52)는 TPOT만 읽는다.</p>
<h2>2. 기존 k = 3, 10 값의 성격</h2>
<p><b>재채점이 아니라 그 k로 다시 튜닝하고 다시 실행한 값이다.</b> 조건마다 TUNED 파일과 EVAL 파일이 따로 있고, 정책에 준 기한과 채점 임계가 같은 k에서 나온다. 같은 설정(Pd, τ 0, θ_g 0.05, θ_p 4)의 튜닝 창 정지 횟수와 decode 쪽 달성률이 k마다 다르다. 재채점이었다면 같아야 한다.</p>
<div class="s"><table><tr><th>k</th><th>선택된 N*</th><th>선택된 P*</th><th>같은 Pd 설정의 정지 횟수</th><th>그중 주차</th><th>decode 쪽 달성률</th></tr>{same}</table></div>
<h2>3. 초 단위 좌표</h2>
<img src="figures/s3_thresholds.png" alt="k별 곱셈식과 덧셈식 임계, 단독 TTFT, FCFS 등급별 TTFT">
<div class="s"><table><tr><th rowspan="2">행</th><th rowspan="2">길이</th><th rowspan="2">등급</th><th rowspan="2">floor(L)</th><th colspan="3">곱셈식 임계 (s), k =</th><th colspan="3">덧셈식 임계 (s), s_k의 k =</th><th colspan="4">외부 좌표 (s)</th><th colspan="2">FCFS 재생, 그 등급 (s)</th></tr>
<tr><th>3</th><th>5</th><th>10</th><th>3</th><th>5</th><th>10</th><th>MLPerf 405B<br>server P99</th><th>Bullet<br>arXiv-Sum</th><th>DynamoLLM</th><th>Mooncake</th><th>p50</th><th>p95</th></tr>{body}</table></div>
<ul><li>* 실측점이 없는 길이의 구간 선형 보간. 실측 길이는 1,024·4,096·16,384·32,768·65,536·126,976이고, 길이마다 4–6회, 126,976만 2회(부팅 2개 합산) 중앙값이다. 124k = 126,976.</li>
<li>† 하한 0.5 s가 걸린 값.</li>
<li>덧셈식: 평가 창 16개의 입력 길이 중앙값 {r['L_p50']:,} 토큰, floor = {r['floor_L_p50_s']:.3f} s, s = {', '.join(f2(r['s_k_s'][k]) for k in KS)} s (k = 3, 5, 10). s 공식은 아직 확정 전의 추천값이다.</li>
<li>FCFS 열은 그 행이 속한 등급 전체의 값이며 그 길이만의 값이 아니다. 0.4394 req/s, 평가 창 16개, {r['n']:,}건(S {r['class_n']['S']:,} · M {r['class_n']['M']:,} · L {r['class_n']['L']} · XL {r['class_n']['XL']}). 등급별 분위수가 저장돼 있지 않아 F0만 다시 재생했고, 건수·달성 수·창별 분위수가 봉인된 EVAL_main.json과 일치했다.</li>
<li>외부 좌표는 위치 표시이며 이식 근거가 아니다. MLPerf: 모델 규모와 GPU 수가 다름. Bullet 1.5 ms/token × L: 분자가 TTFT인지 prefill 시간인지 미확인. DynamoLLM: 8,192 이하 구간값, 단독 지연의 5배를 구간표로 굳힌 값. Mooncake: 실배포 실험값.</li></ul>
</body></html>"""
(HERE / "S1a_S3_COORDS_2026-12-16.html").write_text(html)
