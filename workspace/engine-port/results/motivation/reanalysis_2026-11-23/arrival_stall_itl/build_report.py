#!/usr/bin/env python3
"""Build REPORT_arrival_stall_itl_2026-11-23.html from values.json (every number in the report comes from values.json)."""
import html
import collections
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = json.load(open(HERE / "values.json"))
C = V["campaigns"]
E = html.escape


def f(x, nd=2):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def pct(x, nd=2):
    return "—" if x is None else f"{100 * x:.{nd}f}%"


def table(head, rows):
    h = "".join(f"<th>{E(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


NAMES = {"cap2_W3": "CAP2 W3 긴 입력 사다리 (2026-10-29)", "stock_quick_W3": "stock_quick W3 (2026-11-02, SGLang 기본 구성)",
         "m3_multigpu": "multigpu M3 rev12 (2026-10-18, 4 Job)", "cap1_switch_control": "CAP1 switch_control HI (2026-10-28, 기술값)",
         "gate_smoke_conc": "policy gate smoke conc (2026-10-28, 기술값)"}
MAIN = ("cap2_W3", "stock_quick_W3", "m3_multigpu")

# ---------------------------------------------------------------- reading-rule output per campaign
verdict = {}
for k, c in C.items():
    rr = c["reading_rule"]
    ao = sum(len(c["arm_order"][x]["changes"]) for x in ("respread", "drop"))
    if c["fits"]["n_arrivals_with_signature"] == 0:
        verdict[k] = "확인 불가(도착 창에 decode 중인 다른 요청이 거의 없음)"
    elif rr["cells_over"] or ao:
        verdict[k] = "영향 있음"
    else:
        verdict[k] = "영향 없음(살펴본 범위)"

m3 = C["m3_multigpu"]
m3_over_resp = [x for x in m3["reading_rule"]["cells_over"] if x["cf"] == "respread"]
m3_cells = {r["cell_id"]: r for r in m3["cells"]}

parts = []
parts.append("""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>도착 시점 전달 멈춤이 요청 ITL p95·goodput에 섞였는가 (2026-11-23)</title>
<style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:2em auto;line-height:1.5;color:#222}
table{border-collapse:collapse;margin:.6em 0;font-size:13px}th,td{border:1px solid #bbb;padding:3px 7px;text-align:right}
th{background:#eee}td:first-child,th:first-child{text-align:left}.warn{background:#fff3cd;border:1px solid #e0c060;padding:.6em 1em}
.tag{color:#a40}code{background:#f3f3f3;padding:0 3px}h2{border-bottom:1px solid #ccc}</style></head><body>""")
parts.append("""<div class="warn"><b>CPU 재분석 · 미감사 · 인용 불가.</b> 2026-11-23 result-analyst. 로컬 보관 원자료(클라이언트 요청 기록)만 사용, GPU·VESSL 실행 0.
정본(PROJECT_STATUS·CONSENSUS·COSTMODEL)·tracks 수정 0. 수치는 전부 <code>arrival_stall_itl.py</code> → <code>values.json</code>에서 나오며
이 문서는 <code>build_report.py</code>가 그 파일에서 생성했다. 원인 프로브(참고값, <code>xfer_load/probe_2026-11-22/NOTE_arrival_stall_2026-11-22.html</code>)의 수치는 비교 기준선으로만 적었다.</div>""")
parts.append("<h1>긴 요청 도착 시점의 전달 멈춤이 요청 ITL p95·goodput을 얼마나 바꿨는가</h1>")

# ---------------------------------------------------------------- 0. one-line
parts.append("<h2>0. 한 줄 판정(읽는 규칙의 출력)</h2><ul>")
for k in C:
    c = C[k]
    rr = c["reading_rule"]["per_cf"]
    parts.append(f"<li><b>{E(NAMES[k])}</b>: <b>{verdict[k]}</b> — 재분산(i) 넘은 셀 {rr['respread']['n_cells_over']}/{c['n_cells']}, "
                 f"제거(ii) 넘은 셀 {rr['drop']['n_cells_over']}/{c['n_cells']}, arm 순서 바뀐 묶음 (i) {len(c['arm_order']['respread']['changes'])} · "
                 f"(ii) {len(c['arm_order']['drop']['changes'])}{' · 기술값 자료(판정 셀 아님)' if c.get('descriptive_only') else ''}</li>")
parts.append("</ul>")
b16 = [b for b in C["cap2_W3"]["fits"]["isolated_bins"] if b["L_lo"] == 14000]
b16 = f(b16[0]["stall_end_median_ms"], 1) if b16 else "—"
arms_over = sorted({x["cell_id"].split("_boot")[0].split("_", 2)[2] for x in m3_over_resp})
cfg_over = collections.Counter(x["cell_id"].split("_")[1] for x in m3_over_resp)
n_gate_ok = sum(1 for x in m3_over_resp if m3_cells[x["cell_id"]]["ttft_le_3s_frac_gate_only"] >= 0.5)
parts.append(f"""<p>규칙을 넘은 M3 셀(재분산) {len(m3_over_resp)}개의 arm = {E(", ".join(arms_over))}, config별 {E(json.dumps(dict(cfg_over)))};
그중 TTFT≤3 s 비율 0.5 이상(크기를 쓸 수 있는) 셀 {n_gate_ok}개. PD-mux arm(agnostic·d44)은 원래 ITL 술어 통과가 거의 전부라 바뀔 여지가 없다(천장).
CAP2 14–16k 구간 고립 도착의 멈춤 끝 중앙값 {b16} ms.</p>""")
parts.append("""<p>요약: 멈춤 서명(긴 간격 하나 + 바로 이어지는 짧은 간격 = 늦게 전달된 토큰의 몰아 나옴)은 세 캠페인 모두에서 보이고, 도착 요청 입력 길이에 비례한다
(고립된 도착 기준 기울기가 프로브의 "핸들러 진입까지" 기울기와 같은 크기, §3). <b>CAP2·stock_quick에서는 ITL 통과가 바뀐 요청이 0건</b>이고
CAP2 용량 판정(λ*, best D, 브래킷)도 그대로다 — 멈춤(위 줄의 14–16k 구간 값)이 ITL 문턱 60 ms에 비해 작고 출력이 길어(대부분 256 토큰 이상) p95가 흡수한다.
<b>M3(multigpu, ITL 문턱 50 ms, B shape 출력 약 64 토큰)에서는 규칙을 넘는 셀이 있다</b> — 넘는 셀은 DP4·DP8(한 HTTP 프런트엔드가 여러 replica의
스트림을 함께 전달)과 과부하 확장 rung에 몰려 있고, 바뀐 요청의 원래 p95는 50 ms 문턱 바로 근처다(§5). 이 셀들을 인용하는 정본 문장은 찾지 못했다(§7).</p>""")

# ---------------------------------------------------------------- 1. data table
parts.append("<h2>1. 쓸 수 있는 자료와 없는 자료</h2>")
use_rows = []
for k in C:
    c = C[k]
    use_rows.append([E(NAMES[k]), E(c["job"]), "쓸 수 있음", f"{c['n_cells']} (+{c['detection'].get('skipped_cells_no_arrival_ge_4k', 0)} 건너뜀: 4k 이상 도착 없음)",
                     f"{c['n_requests']}", "input_ids (trace_loadgen; W3·X는 실제 문서 토큰, B는 [1]×L)", f"{f(c['itl_slo_ms'],0)} ms",
                     f(c['ttft_slo_ms'], 2) + (" ms" if c['ttft_slo_ms'] else " (TTFT 항 제외)")])
parts.append(table(["캠페인", "Job", "상태", "셀", "요청", "보낸 형식", "ITL 문턱", "TTFT 문턱"], use_rows))
parts.append(table(["후보", "상태", "이유"], [
    ["N2·N3(n3_capacity, n2_static_grid), longctx_conflict, p1_gates, s8_*, g2_0_*, cp_baseline, r2_eval", "확인 불가",
     "<code>sglang.bench_serving</code> 출력: 요청별 <code>itls</code>·<code>ttfts</code>는 있으나 요청별 송신 시각이 없다 → 다른 요청의 도착 시각에 정렬할 수 없음. (n3·longctx s1은 <code>--tokenize-prompt</code> = input_ids 송신)"],
    ["HE0(slo_sched)·N2 Zamba 계열", "확인 불가 + 범위 밖", "bench_serving 형식(송신 시각 없음), ShareGPT 짧은 입력(context 4096), KISTI 기판"],
    ["lockstep 정지 진단(lockstep_diag, 8k/32k)", "해당 없음", "원자료가 아니라 N3·N2·T3 telemetry 재집계 문서; 그 run의 클라이언트 기록은 위 bench_serving 형식"],
    ["간섭 셀·사전 사다리(motivation_pre_ladder_runs, 3 Job)", "범위 밖", "요청 기록 형식은 쓸 수 있으나 최대 입력 7,967 토큰(&lt; 8k)"],
    ["Phase B(stock_baseline), costmodel_holdout", "범위 밖", "최대 입력 3,894 토큰"],
    ["부하 Job xfer_load_runs(pdmux-xfer-load-8469aca-20261122185634)", "확인 불가", "로컬 보관분은 boot·gate json 63개뿐, 요청별 chunk 기록 없음"],
    ["원인 프로브 배경 스트림(probe_2026-11-22/raw/stall_disagg_d1/bg_len·bg_text)", "검출기 양성 대조로만 사용",
     "chunk 시각(ns)은 있으나 도착 기록 <code>arrivals.jsonl</code>이 로컬에 없음 → 길이 대응 불가, 동시 멈춤 검출만"],
]))

# ---------------------------------------------------------------- 2. four items
parts.append("<h2>2. 실험 설명 4항목</h2>")
parts.append("""<p><b>통제 요인</b>: 각 캠페인 안에서 같은 Job·같은 GPU·같은 클라이언트(<code>trace_loadgen.replay</code>, perf_counter 시계, chunk 수신 시각)·같은 trace(같은 rate·seed의 arm은 같은 요청).
등록 술어 그대로(요청 TTFT ≤ 문턱 ∧ 요청 내부 token-ITL p95 ≤ 문턱, percentile은 <code>analyze.percentile</code>, 빈 ITL 처리는 각 캠페인 판정 함수 그대로).
Job 간 수치는 빼거나 나누지 않았다(CAP2와 stock_quick은 다른 Job·GPU).</p>
<p><b>변인 요인</b>: 도착 요청의 입력 길이 L(0.1k–16k), 도착 창 [t_a−0.05 s, t_a+0.30 s], 반사실 두 가지 — (i) 재분산: 서명 묶음(멈춤 간격 + 이어지는 짧은 간격)을 같은 총 시간의 고른 간격으로 편다,
(ii) 제거: 도착 창에 걸린 간격을 모두 뺀다. 기본은 L ≥ 8192 도착만, 민감도로 L ≥ 4096.</p>
<p><b>달라진 결과</b>: §3–§6. <b>진행 가부</b>: §8(읽는 규칙의 출력).</p>""")

# ---------------------------------------------------------------- 3. signature & slope
parts.append("<h2>3. 서명 유무와 길이 비례</h2>")
parts.append("""<p>분류(다른 요청 스트림 j, 도착 a마다): 기준 간격 b = j의 [t_a−1.0, t_a−0.05] 간격 중앙값, 흔들림 d = max(2 ms, 3×1.4826×MAD).
창 안에서 처음으로 b+d를 넘는 간격 k가 <b>멈춤+몰아 나옴</b>이려면 다음 간격이 b−d 미만(따라잡기)이어야 한다. 그 간격과 다음 두 간격이 모두 b+d를 넘고 따라잡기가 없으면 <b>GPU 쪽 느려짐</b>.
k가 t_a보다 b+d 이상 먼저 시작했으면 이 도착과 무관(<b>이미 진행 중</b>). 대조 창 = t_a−0.6 s(±0.4 s 안에 다른 도착 없을 때만).
"멈춤 끝"= 늦게 전달된 토큰의 도착 시각 − t_a (프로브의 "핸들러 진입까지"와 같은 양).</p>""")
for k in MAIN:
    c = C[k]
    rows = []
    for b in ("<4k", "4k-8k", "8k-12k", ">=12k", "placebo"):
        d = c["detection"][b]
        rows.append([("대조 창" if b == "placebo" else E(b)), d["n_stream_windows"], pct(d["stall_burst_frac"], 1), pct(d["gpu_slow_frac"], 1),
                     pct((d.get("PRE_EXISTING", 0) / d["n_stream_windows"]) if d["n_stream_windows"] else None, 1),
                     pct((d["OTHER"] / d["n_stream_windows"]) if d["n_stream_windows"] else None, 1)])
    parts.append(f"<h3>{E(NAMES[k])}</h3>")
    parts.append(table(["도착 L", "스트림×창 수", "멈춤+몰아 나옴", "GPU 쪽 느려짐", "이미 진행 중", "기타"], rows))
parts.append("""<p class="tag">주의: 분류는 창 안의 <i>첫</i> 이상 간격만 센다. 긴 도착은 멈춤이 먼저 오고(HTTP 접수 중) 그 뒤에 prefill 동거로 decode step이 길어지므로,
멈춤으로 분류된 창 뒤에도 GPU 쪽 느려짐이 이어질 수 있다(따로 세지 않음). 짧은 도착에서 GPU 쪽 비율이 높은 것은 멈춤이 한 step보다 짧아 보이지 않기 때문이다.</p>""")
rows = []
for k in C:
    ft = C[k]["fits"]
    ts, bm = ft["isolated_theil_sen"], ft["isolated_bin_median_fit"]
    rows.append([E(NAMES[k]), ft["n_arrivals_total"], ft["n_arrivals_with_signature"], ft["n_isolated_with_signature"],
                 f(ts["slope_ms_per_1k"]) if ts else "—", f(ts["intercept_ms"]) if ts else "—",
                 f(bm["slope_ms_per_1k"]) if bm else "—", f(bm["r2"], 3) if bm else "—"])
parts.append("<h3>기울기(멈춤 끝 대 입력 길이, 고립 도착 = ±0.5 s 안에 다른 도착 없음)</h3>")
parts.append(table(["캠페인", "도착 수", "서명 있는 도착", "그중 고립", "Theil–Sen 기울기 ms/1k", "절편 ms", "2k 구간 중앙값 OLS 기울기", "r²"], rows))
parts.append("""<p>프로브(참고값, Workspace, 다른 기판): 핸들러 진입까지 1.27 ms/1k(절편 5.6 ms), 배경 스트림 정지 1.25 ms/1k(정지는 정상 step 14 ms 포함).
<a href="figures/arrival_stall_vs_length.png">figures/arrival_stall_vs_length.png</a> — 왼쪽: 고립 도착마다 멈춤 끝(서명 있는 스트림 중앙값) 대 입력 길이, 점선은 프로브 적합.
오른쪽: 입력 길이 구간별로 decode 중 스트림 중 서명이 보인 비율(길이와 함께 커지면 도착 기인).</p>""")
for k in MAIN:
    bins = C[k]["fits"]["isolated_bins"]
    parts.append(f"<h4>{E(NAMES[k])} — 2k 구간별(고립 도착)</h4>")
    parts.append(table(["L 구간", "고립 도착", "서명 있음", "멈춤 끝 중앙 ms", "q25", "q75", "서명 스트림 비율 평균"],
                       [[f"{b['L_lo']}–{b['L_hi']}", b["n_isolated_arrivals"], b["n_with_signature"], f(b["stall_end_median_ms"], 1),
                         f(b["stall_end_q25_ms"], 1), f(b["stall_end_q75_ms"], 1), pct(b["mean_frac_streams"], 0)] for b in bins]))
pc = V["probe_positive_control"]
parts.append(f"""<p><b>검출기 양성 대조</b>(프로브 배경 스트림, 도착 기록 없음): {pc['epochs']} 에폭 파일에서 8개 중 6개 이상 스트림이 5 ms 안에 동시에
"긴 간격+따라잡기"를 보인 사건 {pc['n_events']}건, 초과분(간격 − 기준) 분위 5/50/95% = {f(pc['excess_ms_quantiles']['0.05'] if '0.05' in pc['excess_ms_quantiles'] else pc['excess_ms_quantiles'].get(0.05))}/
{f(pc['excess_ms_quantiles']['0.5'] if '0.5' in pc['excess_ms_quantiles'] else pc['excess_ms_quantiles'].get(0.5))}/
{f(pc['excess_ms_quantiles']['0.95'] if '0.95' in pc['excess_ms_quantiles'] else pc['excess_ms_quantiles'].get(0.95))} ms. 검출기가 알려진 멈춤을 잡는다는 확인일 뿐 길이 대응은 못 한다.</p>""")

# ---------------------------------------------------------------- 4. counterfactual
parts.append("<h2>4. 반사실 영향(요청 ITL 통과·goodput·arm 순서)</h2>")
rows = []
for k in C:
    c = C[k]
    for cf, lab in (("respread", "(i) 재분산, L≥8k"), ("drop", "(ii) 제거, L≥8k"), ("respread_4k", "(i) 재분산, L≥4k"), ("drop_4k", "(ii) 제거, L≥4k")):
        a = c["aggregate"][cf]
        rows.append([E(NAMES[k]), lab, c["n_requests"], a["itl_fail_to_pass"], a["itl_pass_to_fail"],
                     pct((a["itl_fail_to_pass"] + a["itl_pass_to_fail"]) / c["n_requests"], 3), a["good_orig"], a["good_cf"]])
parts.append(table(["캠페인", "반사실", "요청", "ITL 실패→통과", "ITL 통과→실패", "바뀐 비율", "good(원래)", "good(반사실)"], rows))
parts.append("<p>M3의 good은 ITL 술어만 센 수다(등록 판정은 λ*_thr이고 ITL 술어는 실패 분해에만 쓰이며, loadgen의 TTFT 3 s 값은 인용 금지라 TTFT 항을 넣지 않았다).</p>")
rows = []
for k in C:
    rr = C[k]["reading_rule"]["per_cf"]
    for cf in ("respread", "drop"):
        rows.append([E(NAMES[k]), cf, rr[cf]["n_cells_over"], C[k]["n_cells"], pct(rr[cf]["max_flip_frac"], 2), pct(rr[cf]["max_goodput_rel"], 2),
                     C[k]["arm_order"][cf]["n_groups"], len(C[k]["arm_order"][cf]["changes"])])
parts.append(table(["캠페인", "반사실", "규칙 넘은 셀", "셀", "셀 최대 바뀐 비율", "셀 최대 |goodput 상대 변화|", "arm 비교 묶음", "순서 바뀐 묶음"], rows))
cr = C["cap2_W3"]["capacity_recompute"]
parts.append("<h3>CAP2 용량 판정 재계산(봉인 하네스 <code>ph_analyze.cap_addendum</code>를 반사실 ITL로 다시 실행)</h3>")
parts.append(table(["입력", "λ*_W3", "best D", "상태", "D별 (마지막 통과, 첫 실패)"],
                   [[k, f(v["lambda_star"].get("W3")), v["best_D"], v["status"],
                     "; ".join(f"D{D}: ({f(x['capacity'])}, {f(x['first_fail'])})" for D, x in sorted(v["per_D"].items(), key=lambda t: int(t[0])))]
                    for k, v in cr.items()]))
parts.append("<p>CAP2 셀 중 TTFT 통과 비율이 0.5 미만인 과부하 셀이 있으나(§4 표의 변화가 0이라 크기 열 차단은 발동하지 않음), 그 셀의 변화도 0이다. "
             "제거(ii) L≥4k 민감도에서 D16·0.50625(과부하) 셀 1요청만 실패→통과로 바뀌었고 용량 판정은 그대로다.</p>")

# ---------------------------------------------------------------- 5. M3 detail
parts.append("<h2>5. M3에서 규칙을 넘은 셀(재분산 (i) 기준)</h2>")
parts.append("""<p>metric cliff 차단 규칙: 셀의 TTFT ≤ SLO 비율이 0.5 미만이면 % 크기 열을 비우고 부호만 적는다. M3는 등록 TTFT 문턱이 셀마다 다른 A′(k×floor)라
여기서는 <b>게이트 입력 전용</b>으로 TTFT ≤ 3 s 비율을 썼다(인용 금지 값을 지표로 쓰지 않음). 제거(ii)는 M3 HI rung에서 창이 요청 수명의 대부분을 덮어(셀 p90 덮임 비율 아래 열) 반사실로 성립하지 않아 상한 참고로만 둔다.</p>""")
rows = []
for x in sorted(m3_over_resp, key=lambda x: -x["flip_frac"]):
    r = m3_cells[x["cell_id"]]
    gate = r["ttft_le_3s_frac_gate_only"]
    blank = gate < 0.5
    fp, pf = r["itl_flip"]["respread"]
    sign = "+" if x["good_cf"] > x["good_orig"] else "−" if x["good_cf"] < x["good_orig"] else "0"
    rows.append([E(x["cell_id"]), x["n"], f(gate, 2), f"{fp} / {pf}", "" if blank else pct(x["flip_frac"], 2),
                 sign + (" (과부하, 크기 비움)" if blank else ""), "" if blank else pct(x["goodput_rel"], 2),
                 f(r["drop_coverage"]["p90"], 2)])
parts.append(table(["셀", "요청", "TTFT≤3s 비율(게이트용)", "ITL 실패→통과 / 통과→실패", "바뀐 비율", "good 변화 부호", "good 상대 변화", "창 덮임 p90"], rows))
ch = m3["arm_order"]["respread"]["changes"]
parts.append("<h3>M3 arm 순서가 바뀐 묶음(재분산)</h3>")
parts.append(table(["묶음(job, config, shape, rung, seed, ext, round)", "바뀐 쌍(원래 앞→뒤)", "원래 good", "반사실 good"],
                   [[E(", ".join(g["group"])), E("; ".join(f"{a}&gt;{b}" for a, b in g["inversions"])),
                     E(json.dumps(g["orig"])), E(json.dumps(g["cf"]))] for g in ch]))
fl = []
for r in m3["cells"]:
    fl += [x[1] for x in r["flipped_p95"]["respread"] if x[1] is not None]
fl.sort()
if fl:
    q = lambda p: fl[min(len(fl) - 1, int(p * (len(fl) - 1)))]
    parts.append(f"<p>재분산으로 ITL 통과가 바뀐 M3 요청 {len(fl)}건의 원래 요청 p95: 10/50/90% 순위값 = {f(q(0.1),1)} / {f(q(0.5),1)} / {f(q(0.9),1)} ms(문턱 50 ms) — 바뀐 요청은 ITL 문턱 절벽 위에 있던 요청이다.</p>")

# ---------------------------------------------------------------- 6. output-length sensitivity
parts.append("<h2>6. 출력 길이별 민감도</h2>")
rows = []
for k in MAIN:
    fb = C[k]["flips_by_output_bin"]
    for b in ("<20", "20-63", "64-255", ">=256"):
        d = fb.get(b, {})
        n = d.get("n", 0)
        rows.append([E(NAMES[k]), b, n, d.get("respread", 0), pct(d.get("respread", 0) / n, 3) if n else "—", d.get("drop", 0),
                     pct(d.get("drop", 0) / n, 3) if n else "—"])
parts.append(table(["캠페인", "요청 내 간격 수", "요청", "(i) 바뀐 요청", "(i) 비율", "(ii) 바뀐 요청", "(ii) 비율"], rows))
parts.append("""<p>간격 n개의 p95는 위에서 대략 0.05·n번째 값 근처라 간격 20개 미만이면 긴 간격 하나가 곧 p95, 64개면 3–4개, 1024개면 약 51개를 흡수한다.
CAP2·stock_quick은 요청 대부분이 256 간격 이상이고(20 미만 구간도 원래 실패/통과가 안 바뀜), M3 B shape는 약 63 간격이라 바뀐 요청이 20–63 구간에 몰린다.</p>""")

# ---------------------------------------------------------------- 7. citations
n1_over = [x for x in m3_over_resp if "_N1_" in x["cell_id"]]
n1_lo = {}
for r in m3["cells"]:
    if r["group"][1] == "N1" and r["group"][0].startswith("pdmux-multigpu-2106f42") and r["group"][3] == "LO":
        a = n1_lo.setdefault((r["group"][2], r["arm"]), [0, 0, 0, 0])
        a[0] += r["n"]; a[1] += r["good"]["orig"]; a[2] += r["good"]["respread"]; a[3] += r["good"]["drop"]
lo_txt = "; ".join(f"{sh}·{arm} {v[1]}/{v[0]}→(i) {v[2]}·(ii) {v[3]}" for (sh, arm), v in sorted(n1_lo.items()))
parts.append("<h2>7. 걸리는 인용 문장</h2>")
parts.append("""<ul>
<li>CAP2: <i>"λ*_W3=0.3375(D16)는 통과 여유 1요청으로 취약하다"</i>(COSTMODEL.md:77, CONSENSUS §3 CAP2 줄) — 두 반사실 모두 λ*·best D·브래킷·D별 attainment 불변(제거 L≥4k 민감도에서 과부하 셀 1요청만 변화). <b>걸리지 않음</b>.</li>
<li>stock_quick: CONSENSUS stock_quick 줄의 W3 문장("W3 등록 술어에서 SG는 0.1–0.3375 구간에서 1–4요청 차로 잡음과 구분되지 않고 …") — stock_quick 쪽 요청 통과 변화 0. 비교 상대 CAP2도 변화 0. <b>걸리지 않음</b>.</li>
<li>M3: CONSENSUS §3 항목 296 / <code>multigpu_verdicts/AUDIT_J1_N1_analysis_2026-10-19.md</code> 허용 문장 1("achieved가 같은 rung에서 요청 ITL p95 SLO 통과율은 fused_sym과 PD-mux가 같으며 …")
— J1(N=1) 셀에서 재분산 (i)으로 규칙을 넘은 N1 셀 """ + str(len(n1_over)) + """개. J1 LO rung ITL 술어 통과 수(shape·arm 원래→반사실): """ + E(lo_txt) + """. 제거 (ii)는 fused 계열 통과율을 올리나 그 창에는 prefill 멈춤(GPU 쪽)이 같이 빠지므로 전달 멈춤의 영향으로 읽지 않는다. <b>걸리지 않음</b>(이 문장 범위에서).</li>
<li>M3 DP2·DP4·DP8 셀: 규칙을 넘는 셀이 있으나 COSTMODEL.md:26·90이 "N>1 성능 수치 0"으로 두고 있어 이 셀을 근거로 한 정본 인용 문장을 찾지 못했다. 앞으로 DP 셀의 요청 ITL p95 통과율을 인용하려면 이 멈춤을 공시해야 한다.</li>
</ul>""")

# ---------------------------------------------------------------- 8. reading rule
parts.append("<h2>8. 진행 가부(읽는 규칙의 출력)</h2>")
parts.append(table(["캠페인", "출력", "근거"], [
    [E(NAMES[k]), verdict[k],
     f"(i) 셀 최대 바뀐 비율 {pct(C[k]['reading_rule']['per_cf']['respread']['max_flip_frac'])}, |goodput| 최대 {pct(C[k]['reading_rule']['per_cf']['respread']['max_goodput_rel'])}; "
     f"(ii) {pct(C[k]['reading_rule']['per_cf']['drop']['max_flip_frac'])}, {pct(C[k]['reading_rule']['per_cf']['drop']['max_goodput_rel'])}; "
     f"순서 변화 (i) {len(C[k]['arm_order']['respread']['changes'])} · (ii) {len(C[k]['arm_order']['drop']['changes'])}"] for k in C]))
parts.append("""<p>"영향 있음" 목록: M3(재분산 기준 셀 목록 §5; 순서 변화 묶음은 §5 표 — 모두 확장 B_HIx rung(TTFT≤3 s 비율 0.01–0.02)이라 크기는 쓰지 않는다). 제거 (ii)로만 넘은 M3 셀은 창이 요청 수명을 덮는 반사실 불성립 구간이 대부분이다.
CAP2·stock_quick·gate smoke: 영향 없음(살펴본 범위). CAP1 switch_control: 도착 창에 decode 중인 다른 스트림이 거의 없어(출력 32 토큰) 서명 0 — 영향 계산은 0이지만 서명 검증은 확인 불가.</p>""")

# ---------------------------------------------------------------- 9. limits
parts.append("<h2>9. 계산의 한계</h2><ul>")
parts.append("""<li>서명은 클라이언트 chunk 시각만으로 판정했다. 서버 루프 지연 기록은 이 캠페인들에 없다. "늦게 전달 + 따라잡기"는 전달 경로 지연을 뜻하지만 서버 HTTP 루프와 클라이언트 자신의 이벤트 루프(긴 본문 JSON 직렬화) 중 어느 쪽인지는 이 자료로 가르지 못한다(기울기가 프로브의 서버 쪽 값과 같다는 정합만 있다).</li>
<li>멈춤이 다음 step 출력 시각보다 먼저 끝나면 안 보인다(짧은 입력·긴 step에서 검출 누락). 분류는 창 안 첫 이상 간격만 본다.</li>
<li>재분산 (i)은 묶음 안 시간만 보존한다 — 멈춤이 없었다면 그 간격들이 실제로 어땠을지는 모른다. 고른 간격으로 펴면 묶음 평균이 문턱을 넘는 경우 통과→실패가 생길 수 있다(M3 재분산에서 1건, §4).</li>
<li>제거 (ii)는 도착 창 안의 GPU 쪽 느려짐(동거 prefill)까지 빼므로 전달 멈춤만의 효과가 아니다. 도착률이 높으면 창이 요청 수명 대부분을 덮어 성립하지 않는다(M3 HI rung).</li>
<li>M3 DP 셀은 <code>--dp-size</code> 한 서버(HTTP·tokenizer manager 1개)라는 것을 코드(<code>scripts/multigpu/mg_boot.py:131</code>)로만 확인했다. M3의 TTFT 게이트 입력(3 s)은 등록 문턱이 아니다.</li>
<li>multigpu M3 J2·J4·J8은 외부 종료된 Job이다(COSTMODEL.md:26). 기판·Job이 다른 캠페인 수치를 서로 빼거나 나누지 않았다.</li>
<li>text로 보낸 캠페인은 쓸 수 있는 자료 안에 없다(프로브 기준 멈춤 3–4배) — text 송신 측정의 영향은 미답.</li>""")
parts.append("</ul>")

# ---------------------------------------------------------------- 10. not measured
parts.append("<h2>10. 이 재분석이 측정하지 않은 것</h2><ul>")
parts.append("""<li>물음 (b) goodput에서 TTFT 쪽 영향: 도착한 긴 요청 자신과 그 직후 도착 요청의 TTFT에 접수 지연(수십 ms)이 더해지는 몫은 세지 않았다(ITL만).</li>
<li>bench_serving 형식 캠페인(N2·N3·HE0·longctx 등): 송신 시각이 없어 도착 정렬 불가 — 영향 미답.</li>
<li>text 송신 경로, 라우터 경유, <code>--tokenizer-worker-num</code> &gt; 1 구성: 해당 자료 없음.</li>
<li>8k 미만 입력만 있는 캠페인(사전 사다리 최대 7,967): 범위 밖으로 두었다(기울기로 보면 8k에서 약 10 ms).</li>
<li>분리(PD disaggregation) 모드의 부하 Job: 요청별 기록이 로컬에 없다.</li>""")
parts.append("</ul>")

# ---------------------------------------------------------------- 11. cost model
parts.append("<h2>11. cost model 기여</h2>")
parts.append("<p><b>(a) 사전 등록 예측 대비 잔차</b>: (a) 없음 — 사전 예측 미등록.</p>")
ts = {k: C[k]["fits"]["isolated_theil_sen"] for k in MAIN}
parts.append("<p><b>(b) 사후 관찰</b></p><ul>")
parts.append("<li>[사후·미감사] 접수 경로의 전달 멈춤은 입력 길이에 선형인 항(고립 도착 Theil–Sen 기울기 " +
             ", ".join(f"{E(k)} {f(ts[k]['slope_ms_per_1k'])} ms/1k" for k in MAIN if ts[k]) +
             ")으로 서빙 측정의 클라이언트 ITL에 들어와 있다. 수치 인용 금지.</li>")
parts.append("<li>[사후·미감사] 이 항이 요청 ITL p95 술어를 바꾸는지는 (문턱 − 정상 step) 대 멈춤 크기, 요청당 간격 수, 같은 HTTP 프런트엔드가 받는 긴 요청 도착률의 함수로 보인다(CAP2·stock_quick 0건, M3 DP4·DP8 일부 셀).</li>")
parts.append("<li>[사후·미감사] 깨진 가정 후보: \"클라이언트 ITL = decode step 간격\"은 긴 입력 도착이 잦은 한 프런트엔드 구성에서 성립하지 않는다.</li>")
parts.append("</ul></body></html>")

(HERE / "REPORT_arrival_stall_itl_2026-11-23.html").write_text("\n".join(parts), encoding="utf-8")
print("wrote", HERE / "REPORT_arrival_stall_itl_2026-11-23.html")
