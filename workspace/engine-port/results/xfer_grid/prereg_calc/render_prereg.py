#!/usr/bin/env python3
"""Renders PREREG_XFER_GRID_rev0_2026-11-23.html from the harness constants (numbers in the document come from code, not from hand).  Not part of the harness digest."""
import html
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
XG = os.path.dirname(HERE)
sys.path.insert(0, XG)
import xg_analyze as A  # noqa: E402
import xg_spec as G  # noqa: E402
import xl_spec as L  # noqa: E402
import xt_spec as XS  # noqa: E402

plan = G.make_plan()
N_SIM, B = 200, 300
tm = G.time_model(plan)
sim = open(os.path.join(HERE, "power_sim_output.txt")).read()
e = html.escape


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><tr>{h}</tr>{b}</table>'


boot_rows = []
for b in plan["boots"]:
    t = tm["per_boot_min"][b["boot_id"]]
    prog = []
    if b["kind"] in ("U", "D"):
        prog.append("불일치 구간(반복 1·2·3[logprob]·한 건씩)")
    if b["block"] is not None:
        prog.append(f"격자 구간(블록 {b['block']}, b 순서 {'→'.join(map(str, b['b_order']))})")
    boot_rows.append([b["pos"] + 1, b["boot_id"], {"U": "U", "D": "D", "G": "G"}[b["kind"]], b["model"] + (" (실가중치)" if b["model"] == "nano" else " (dummy 가중치)"),
                      "통합 서버, GPU 1" if b["mode"] == "unified" else "분리 모드 NVLink (prefill GPU 0, decode GPU 1)", "<br>".join(prog), f"{t['total_s']:.1f}"])
gate_t = tm["gate_min"]
pred_a31, pred_nano = G.pred_diff_ms("a31"), G.pred_diff_ms("nano")
choices = [
    ("1", "접전 자리 — 갈린 자리의 1위·2위 차", "두 실행의 차 중 <b>큰 쪽</b>, 그 백분위는 두 부팅 각각의 분포에서 낸 값 중 <b>큰 쪽</b>.", "접전이라는 주장을 어렵게 하는 쪽"),
    ("2", "접전 자리 — 2위가 없는 갈림", "분류 불가로 세고, 접전 비율의 분모에는 넣고 접전·밖 어느 쪽 건수에도 넣지 않는다.", "분류 불가가 접전 판정을 돕지 못하게"),
    ("3", "분리 모드에서만 ↔ 가르지 못함 사이", "통합 0/240이고 분리 1–11/240, 또는 둘 다 0/240이면 <b>가르지 못함</b>(둘 다 0이면 '두 모드 모두 불일치 없음'을 병기).", "표에 없는 구간을 판정으로 메우지 않음"),
    ("4", "같은 크기", "구간이 0을 포함하는 것에 더해 두 비율의 <b>점 차이 절대값이 12/240 미만</b>일 것(부팅 쌍 3개로 낸 구간은 넓어 0을 쉽게 포함하므로).", "'같다'는 주장을 어렵게 하는 쪽"),
    ("5", "입력이 빠졌을 때", "부팅·요청이 하나라도 모자라거나 gate가 실패하면 라벨을 내지 않는다(NOT_ADJUDICATED_*).", "온전하거나 아무 것도 아님"),
    ("6", "격자 — 총 변화 T", "T가 <b>양수이고 95% 구간이 0을 제외</b>해야 경계 몫 s를 쓴다. 아니면 가르지 못함(b=8·16 차이가 0을 포함하면 재현 안 됨).", "분모가 불확실한 채 비율을 내지 않음"),
    ("7", "(삭제됨, rev0.1)", "rev0의 '0을 포함 + ±(1/3)T 안' 조건은 메인 세션 결정으로 삭제하고 경계 몫 구간 하나로 대체했다.", "—"),
    ("8", "불일치 구간 — 부팅 쌍 집계에 쓰는 반복", "<b>반복 1만</b>(앞 Job의 한 번 통과와 같은 조건). 반복 2·한 건씩·logprob 반복은 기술값. 한 건씩 대비도 반복 1 기준.", "설계안이 반복을 지정하지 않아 정함"),
    ("9", "배경 전체 멈춤 필터의 적용 범위", "멈춤이 한 이벤트의 자기 창(앞 기준선·도착 창·전달 창·합류 창·뒤 기준선)에 걸리면 그 이벤트를 두 값 모두에서 제외. 어느 이벤트의 창에도 없는 곳(조용한 구간·램프 꼬리)에 있으면 서버 로그 값은 그대로(이벤트마다 자기 기준선) 두고 <b>클라이언트 chunk 값은 그 에폭 전체</b>를 제외(드리프트 보정이 에폭의 조용한 구간을 모아 쓰므로).", "오염 가능한 쪽을 모두 뺌"),
    ("10", "격자 — 셀·부팅 완전성", "(부팅, b, 길이) 셀은 유효 이벤트 ≥6(10건 중), 부팅은 6개 b 전부 온전해야 구간에 쓴다. 온전한 부팅이 2개 미만이면 가르지 못함.", "빈 셀을 보간하지 않음"),
    ("11", "격자 — 모든 부팅이 구역 안 (M3)", "s의 구간이 구역 안이어도 <b>온전한 부팅 전부의 s 점값이 같은 구역 안</b>에 있어야 라벨을 낸다(부팅 하나의 T가 0 이하이면 어느 구역에도 없음). 재표집이 부팅을 고정해 부팅 사이 변동을 못 보기 때문.", "구간이 좁아도 부팅이 갈리면 라벨 없음"),
    ("12", "격자 라벨 우선순위·구역 (s 기준)", "① 온전한 부팅 2개 미만 → 가르지 못함 ② b=8·16 차이가 0 포함 → 재현 안 됨 ③ T 미확정 → 가르지 못함 ④ s 구간 <b>전체</b>가 [2/3, 4/3] 안이고 모든 부팅의 s도 그 안 → graph 크기 쪽, [−1/3, 1/3] 안이면 배경 건수 쪽(B1: s&lt;0 이나 s&gt;4/3는 라벨 없음), 그 밖 가르지 못함. T≤0인 재표집은 두 라벨 모두 실패로 센다(구역 밖 2.5% 허용에 포함).", "재현이 안 되면 귀속 라벨을 내지 않음; 경계 변화가 총 변화 밖이면 라벨 없음"),
    ("13", "(삭제됨, 감사 B2)", "logprob 반복에서 하위 50% 밖 갈림은 라벨을 만들지 않고 모드별 건수만 기술값으로 낸다(far_from_close_call_by_mode). 통합 0건 조건 없이 '분리 모드에서만'을 붙여 모순된 조합이 나오던 경로를 없앴다.", "모순 없는 라벨 목록"),
    ("14", "불일치 자료의 재부팅 한도 처리 (m10)", "D 부팅의 시도가 격자 구간에서 죽어 재부팅 한도에 걸려도, 그 시도가 MM_serial_end 건강 확인(세션 사망 패턴 0·prefill HTTP 정상)을 통과했고 MM 요청이 전부 있으면 그 시도의 불일치 자료를 쓴다(격자에는 쓰지 않음). 구현: <code>xg_analyze.load_mm_fallback</code>.", "OK가 아닌 시도의 자료 사용을 건강 확인이 통과한 부분에 한정"),
    ("15", "불일치 라벨 목록과 대표 라벨 (B2)", "목록 순서는 [전달 없이도 생김, (같은 크기)] 또는 [분리 모드에서만] 또는 [가르지 못함] 뒤에 [접전 자리](기술 덧붙임). 분리 모드에서만은 통합 0건일 때만, 같은 크기는 전달 없이도 생김일 때만 붙고 가르지 못함은 단독이다. <b>대표 라벨 = 목록 첫째</b>. 시험이 무작위 입력 3000개에서 모순 조합이 없음을 검사한다.", "라벨 조합이 서로 모순되지 않음"),
    ("16", "격자 — 에폭 위치 균형 (2차 감사 B)", "(부팅, b)마다 유효 이벤트의 길이별 평균 에폭 위치(0/1)를 내고, 한 길이의 평균이 b 사이에서 0.25를 넘게 다르면 가르지 못함(멈춤 필터·StepVoid로 이벤트가 빠져 5:5가 깨진 경우). 위치 정보가 없으면 같은 취급.", "빠진 이벤트로 위치 무늬가 b 의존 편향이 되는 것을 막음"),
    ("17", "격자 — 셀 균형 (2차 감사 C)", "셀 유효 ≥6건이고 같은 (부팅, b)에서 두 길이의 유효 건수 차가 2 이하여야 한다. 5건만 남은 셀·10/4 또는 10/7로 남은 셀이 있는 부팅은 불완전(선택 10과 함께).", "기본 3→6으로 올림"),
    ("18", "불일치 — 재사용한 D 부팅 (2차 감사 D)", "OK가 아닌 시도에서 불일치 자료를 가져온 D 부팅이 있으면 \"분리 모드에서만\"은 그 부팅을 뺀 쌍에서도 80건당 4건 이상일 때만(뺄 쌍이 없으면 라벨 없음). 구현: <code>mm_labels(disagg_only_blocked)</code>.", "재사용 부팅 쌍에만 몰린 불일치로 라벨을 내지 않음"),
    ("19", "시계쌍 확인 불가 (2차 감사 E)", "첫 워밍업 뒤 decode 로그에서 시계를 확인할 Decode 줄이 하나도 없으면 BOOT_INVALID.", "조용한 통과 없음"),
]
sec_gap = table(["번호", "빈틈", "정한 것", "방향"], [[c[0], c[1], c[2], c[3]] for c in choices])

import re as _re
_rx = _re.compile(r"\s+(.{1,31}?)\s+truth (.+?)\s+boots (\d) K\s+(\d+): correct\s+(\d+)\s+wrong\s+(\d+)\s+miss\s+(\d+)")
_tab = {}
for ln in sim.splitlines():
    m = _rx.match(ln)
    if m and ": correct" in ln:
        _tab.setdefault((m.group(1).strip(), m.group(2).strip()), {})[f"{m.group(3)}x{m.group(4)}"] = (m.group(5), m.group(6), m.group(7))
def _c(cond, truth, plan="2x10"):
    v = _tab[(cond, truth)][plan]
    return f"{v[0]}/{v[1]}/{v[2]}"


_wmax = max(int(v["2x10"][1]) for (c_, t_), v in _tab.items() if c_ in ("A full size, measured sd", "B half size, measured sd", "C full size, 2 x sd", "D position pattern x1", "E position pattern x2", "F boot effect sd 0.1 ms", "G boot effect sd 0.3 ms", "H event time x0.7, pattern x1", "I event time x1.0, pattern x1"))
_rows = []
for (cond, truth), v in _tab.items():
    _rows.append([cond, truth] + [("/".join(v[k]) if k in v else "—") for k in ("2x10", "4x10")])
GRID_TABLE = table(["조건", "참", "<b>확정 계획 2부팅×10건</b> (맞음/틀림/놓침)", "참고: a31 격자 4부팅×10건"], _rows)
CAND = []
for _a in ((2, 10), (4, 10), (2, 6)):
    _p = G.make_plan(*_a)
    _t = G.time_model(_p)
    CAND.append([f"a31 격자 부팅 {_a[0]} × 길이당 {_a[1]}건" + (" (확정, 2026-12-01)" if _a == (2, 10) else " (참고)"), G.sha(_p)[:16], _t["runner_total_min"], _t["hard_cap_min"], f"{_t['gpu_hours_expected_2gpu']} / {_t['gpu_hours_at_cap_2gpu']}"])
CAND_TABLE = table(["계획 후보", "plan sha(앞 16자)", "러너 추정(분)", "상한(분)", "GPU-h 기대 / 상한"], CAND)
MM_SIM = sim[sim.index("MM:"):]
VERDICT = open(os.path.join(HERE, "verdict_text.html")).read() if os.path.exists(os.path.join(HERE, "verdict_text.html")) else ""
_wins, _pers = [], []
for _b in G.B_GRID:
    for _f in G.R_LENGTHS:
        _wins.append(G.PRE_WIN_S[0] - G.PRE_WIN_S[1] + L.join_window_nominal_s("a31", _b, _f) + G.POST_WIN_S[1] - G.POST_WIN_S[0])
        _pers.append(L.r_event_s("a31", G.PATH, _f, _b))
_win_s, _per_s = sum(_wins) / len(_wins), sum(_pers) / len(_pers)
ev_per_model_boot = len(G.B_GRID) * len(G.R_LENGTHS) * G.K_EVENTS
n_mm_req_boot = G.MM_BUNDLES * G.MM_N * 4

doc = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><title>사전등록 rev1 (봉인본, 2026-12-01): 출력 불일치 대조 + 배경 건수·graph 크기 격자 Job</title>
<style>body{{font-family:system-ui,'Noto Sans KR',sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;line-height:1.55;color:#111}}
table{{border-collapse:collapse;margin:10px 0;font-size:13.5px}}td,th{{border:1px solid #bbb;padding:4px 8px;vertical-align:top}}th{{background:#eee}}
.warn{{background:#fff3cd;border:1px solid #e0c36a;padding:8px 12px}}.bad{{background:#fde2e2;border:1px solid #d99;padding:8px 12px}}code,pre{{background:#f4f4f4;font-size:12.5px}}pre{{padding:8px;overflow:auto}}
h2{{border-bottom:2px solid #444;padding-bottom:3px;margin-top:34px}}</style></head><body>
<h1>사전등록 rev1 (봉인본) — 출력 불일치 대조 + 배경 건수·graph 크기 격자 Job</h1>
<p class="warn"><b>봉인본 rev1</b> (2026-12-01). 하네스 감사 2회(소진) 뒤 확정했다. 하네스 지문 <code>HARNESS_DIGEST.txt</code>와 봉인 기록 <code>SEAL_NOTE_2026-12-01.txt</code>가 이 문서를 만든 하네스 바이트를 고정한다(지문은 이 html을 덮지 않는다 — 본문은 SEAL_NOTE의 sha256과 커밋으로 고정). 측정 0, 제출 0. 이 문서의 이전 판은 <code>PREREG_XFER_GRID_rev0_2026-11-23.html</code>(미봉인 초안, 이력). 아래 "기대값"은 설계안과 앞 Job 판정서에서 가져온 사전 값이지 결과가 아니다.
설계의 정본은 <code>DESIGN_xfer_grid_2026-11-23.html</code>(§2 구성, §3 불일치 구간, §4 격자 구간, §5 고쳐 넣을 것, §6b Workspace 확인 결과, §7 결정)이고, 이 문서는 그 규칙을 코드 그대로 옮기고 설계안이 비워 둔 곳을 §5에서 한 줄씩 정한다.
Workspace 확인(<code>probe_2026-11-23/</code>)의 수치는 참고값이며 인용하지 않는다.</p>

<h2>0. 결정 기록</h2>
<p><b>사용자 결정(2026-12-01)</b>: 계획 크기는 "<b>2부팅 10건으로 진행</b>". 곧 a31 격자 부팅 2개 × 길이당 이벤트 10건(= (부팅, b, 길이) 셀당 10건; 에폭 10개 × (4k 1건 + 32k 1건) = 20건). <b>Nano 격자 부팅(D 격자 2개)도 같은 길이당 10건</b>이다: <code>time_model</code>의 {tm['runner_total_min']}분은 a31 G 부팅 2개(각 {tm['per_boot_min']['XGRID_g0']['total_s']:.1f}분)와 Nano D 격자 부팅 2개(각 {tm['per_boot_min']['XGRID_d0']['total_s']:.1f}분 = 부팅·워밍업 + 불일치 구간 {tm['per_boot_min']['XGRID_d0']['MM_s']:.1f}분 + 격자 {tm['per_boot_min']['XGRID_d0']['GRID_s']:.1f}분) 모두에 <code>k_events=10</code>을 쓴다(한 에폭 = 배경 시작 + 이벤트 2건). 기본값: <code>xg_spec.GRID_BLOCKS = 2</code>, <code>K_EVENTS = 10</code>, plan sha {G.sha(plan)}, <code>cap_min</code> {G.HARD_CAP_MIN}. 이 문서의 계획 전문·시간 모형·검출력 본문은 이 확정 계획 기준이고, 다른 크기(a31 격자 4부팅×10건 등)는 참고다.</p>
<p><b>실행 전 공시(검출력 한계, §6; 확정 계획 2부팅×10건, 에폭 구조 수리 뒤 표)</b>: 효과 크기가 절반이면 경계만(graph 쪽) 참의 맞는 라벨이 {_c("B half size, measured sd", "boundary steps only (s=1)")}, 흩어짐(이벤트 sd)이 2배이면 {_c("C full size, 2 x sd", "boundary steps only (s=1)")}, 에폭 위치 무늬가 2배(−0.64 ms/에폭 위치)이면 {_c("E position pattern x2", "boundary steps only (s=1)")}(맞음/틀림/놓침)이다. 부팅 효과 sd 0.3 ms에서는 틀린 라벨이 최대 {_wmax}/200(반반 섞임 {_c("G boot effect sd 0.3 ms", "half and half (s=1/2)")})이다. 서버 로그 값의 이벤트 흩어짐은 실측이 없다(앞 Job은 로그 간격 40; 시뮬레이션의 sd는 클라이언트 chunk 값 실측). 등록 구조: 배경 스트림을 <b>이벤트 2건(4k 1 + 32k 1)마다</b> 갈아 끼우고 에폭마다 두 길이의 순서를 뒤집는다 — 모든 (부팅, b)에서 각 길이가 에폭 위치 0과 1에 정확히 5:5로 놓이며, 이 구성은 실제 이벤트 시간과 무관하다(2차 감사: 옛 토큰 기준 갈아 끼움은 이벤트가 모형보다 짧으면 b마다 에폭 크기가 달라져 위치 무늬가 반반 섞임 참을 graph 쪽으로 라벨했다: §6의 OLD 행).</p>
<h2>1. 이 Job이 답하는 질문</h2>
<table><tr><th>번호</th><th>질문</th><th>답이 나오는 곳</th></tr>
<tr><td>Q1</td><td>Nano에서 4k 요청 16건을 동시에 보낼 때 같은 프롬프트의 앞 16토큰이 갈리는 일이 <b>전달 없이도</b>(통합 서버) 생기는가.</td><td>불일치 구간, 통합 3부팅의 쌍 합계</td></tr>
<tr><td>Q2</td><td>생긴다면 분리 모드가 <b>더하는 몫</b>이 있는가(같은 크기 / 분리에서만 / 가르지 못함).</td><td>불일치 구간, 두 모드 비율 차 구간과 접전 자리 규칙</td></tr>
<tr><td>Q3</td><td>32k가 합류한 뒤 토큰 간격 증가(32k−4k)가 식의 몇 배인지가 배경 건수를 따라 오르는가, cuda graph 크기가 바뀌는 곳에서 오르는가.</td><td>격자 구간, a31 서버 decode 로그 값(판정). Nano는 기술값.</td></tr>
<tr><td>Q4 (부수)</td><td>서버 decode 로그 step 시각 값과 클라이언트 chunk 시각 값이 같은 방향·비슷한 크기로 읽히는가.</td><td>격자 구간, 두 값의 나란한 표</td></tr></table>
<p>질문을 줄이지 않았다: 시간이 360분 원칙 안({tm['runner_total_min']}분)이어서 arm을 줄일 이유가 없다. Q1–Q2는 한 Job의 통합·분리 arm을 같은 노드에서 비교한다(요청이 묶이는 시점의 CPU 흔들림이 노드마다 달라 불일치율 차를 전달 탓으로 돌릴 수 없게 되는 것을 막기 위해).</p>

<h2>2. 통제 요인과 변인 요인</h2>
{table(["구간", "통제 요인", "변인 요인"], [
["불일치 (Q1·Q2)", "모델 Nano 실가중치(rev dc0661c8…), 프롬프트 80개(4k, 16개씩 5묶음; 앞 Job 보내는 쪽 4k×16 셀의 반복 0..4와 같은 생성 규칙 <code>make_prompt(4096, 's16r&lt;j&gt;', i)</code>, 같은 토큰), 출력 16토큰, temperature 0, ignore_eos, 서버 인자(bfloat16·flashinfer·radix OFF·piecewise OFF·chunked prefill 끔), 서버 seed 1, 같은 Job·노드, 로그 인자(아래)",
 "모드(통합 / 분리 NVLink) · 부팅(모드별 3) · 같은 부팅 안 반복(1, 2, 3[logprob]) · 보내는 방식(묶음당 16건 동시 / 한 건씩)"],
["격자 (Q3·Q4)", f"분리 모드 NVLink, 배경 스트림(입력 {G.BG_LEN}·출력 {G.N_BG}, ignore_eos), 긴 요청 출력 {G.OUT_LONG}, 길이당 이벤트 {G.K_EVENTS}회, 조용한 구간·sham 창·드리프트 보정 기준선(앞 Job 받는 쪽 구간과 같은 절차, xl_runner/xl_analyze 재사용), 부팅 2회(블록 순서 뒤집음), cuda graph ON·piecewise OFF·max-running 64·KV 풀 고정",
 f"배경 건수 b ∈ {{{', '.join(map(str, G.B_GRID))}}} (합류 뒤 배치 b+1이 쓰는 graph: {', '.join(str(G.graph_size(b+1)) for b in G.B_GRID)}) · 긴 요청 길이 4k / 32k · 모델(a31 판정, Nano 기술값)"]])}
<p>모든 서버(통합·분리 prefill·decode)에 같은 로그 인자를 켠다: decode(또는 통합) 서버 <code>--decode-log-interval {G.DECODE_LOG_INTERVAL}</code>, 환경변수 <code>SGLANG_LOG_MS=1</code>·<code>SGLANG_LOG_FORWARD_ITERS=1</code>, 양쪽 <code>--enable-request-time-stats-logging</code>. 불일치 구간의 두 모드가 로그 부담 면에서 같고, 앞 Job(로그 간격 40)과는 다르다 — 앞 Job 값과 직접 빼지 않는다.
통합 서버는 분리 모드의 decode가 도는 <b>GPU 1</b>에 올린다(<code>--base-gpu-id 1</code>).</p>

<h2>3. 계획 전문 (<code>xg_spec.make_plan</code>, seed {G.SEED}, plan sha {G.sha(plan)[:16]}…)</h2>
<p>이미지는 앞 Job과 같은 <code>sglang-py312-xfer-runtime</code>(vessl.xfer.env의 digest). A100 ×2 한 Job, NVLink만. 부팅 순서는 seed로 섞되 U와 D가 시간상 번갈아 온다. 격자 두 블록은 b 순서를 뒤집는다(블록 0의 순서를 seed로 섞고 블록 1은 그 역순 — 각 b가 위치 p와 5−p에 한 번씩 놓임). 블록마다 D 격자 부팅(Nano)과 G 부팅(a31)이 같은 b 순서를 쓴다.</p>
{table(["순서", "부팅", "종류", "모델", "모드", "프로그램", "러너 추정(분)"], boot_rows)}
<p>gate(앞 Job과 같은 Nano 통합 대 분리 토큰 일치, NVLink만): 통합 1부팅 + 분리 1부팅, 약 {gate_t}분. 부팅 순서 맨 앞. gate가 PASS가 아니면 불일치 라벨은 NOT_ADJUDICATED_gate, Nano 격자는 기술값 표기에 gate 실패를 병기한다.</p>
<p><b>불일치 구간 한 부팅의 순서</b>: 연결 워밍업 {XS.N_CONN_WARM}건 → 4k 한 건 워밍업 → 4×4k 묶음 워밍업(앞 Job과 같은 <code>s4r0</code>) → 반복 1(5묶음을 차례로, 묶음마다 16건 동시, 묶음 사이 {G.MM_GAP_S}s) → 반복 2(같은 5묶음) → 반복 3(logprob: 통합 <code>top_logprobs_num={G.LP_TOP_UNIFIED}</code>; 분리는 prefill 본문 {G.LP_TOP_PREFILL}, decode 본문 {G.LP_TOP_DECODE} — 두 본문의 차이는 이 값 하나뿐) → 같은 80개를 한 건씩. 부팅당 {n_mm_req_boot}요청. 요청마다 출력 토큰 전체·logprob·상위 2개·(rid 또는 bootstrap_room)를 남기고, prefill 묶음 구성은 서버 로그의 Req Time Stats에서 분석 때 복원한다(같은 forward 진입 시각을 가진 요청이 한 묶음; 분리는 prefill.log의 bootstrap_room, 통합은 unified.log의 rid). 반복마다 prefill 서버 생존(HTTP 탐침 + 로그 패턴)을 확인하고, 분리 모드 logprob의 더미 값((0.0, id 0))은 분석에서 뺀다.</p>
<p><b>격자 구간</b>: 불일치 구간 뒤 이어서(D 격자 부팅) 또는 처음부터(G 부팅). 배경 워밍업·4k·32k 길이 워밍업 후 b별 R 단계(<b>에폭 = 배경 스트림 한 벌 + 이벤트 2건(4k 1, 32k 1)</b>, 단계마다 에폭 {G.K_EVENTS}개, 에폭마다 두 길이의 순서를 뒤집음, 단계의 첫 길이는 b마다 정하고 블록 사이에서 뒤집음; 배경은 이벤트 2건마다 갈아 끼우며 실제 이벤트 시간과 무관; 배경 스트림은 {G.N_BG}토큰이고 모형상 에폭 수명 ×{G.EPOCH_COVER_MARGIN}이 그 안에 들어가는지 <code>plan_problems</code>가 검사, 남는 토큰은 갈아 끼울 때 abort_all로 버려 다음 에폭과 겹치지 않음). 메모리: a31 32k + 배경 23건은 풀의 {L.r_memory('a31', 32768, 23)['frac']:.0%}(한도 {L.MEM_USE_LIMIT:.0%}) — <code>plan_problems</code>가 매 계획에서 검사한다. 단계 시작·끝마다 GPU 클럭·전력·throttle 사유(nvidia-smi)를 기록한다. 부팅마다 캡처된 cuda graph 목록(부팅 로그)에서 <b>9–24 사이가 정확히 12·16·24</b>인지 검사하고 아니면 BOOT_INVALID. 첫 워밍업 직후 decode 로그 시계쌍(UTC, 오차 ≤ 20 s)을 검사하고, Decode 줄이 하나도 없어 확인할 수 없어도 BOOT_INVALID(조용히 통과하지 않음).</p>
<p><b>앞 Job 결함 수리(설계안 §5)</b>: (1) 배경 전체 멈춤 필터 — 아래 §4 (2) 전달 세션 사망 시 재부팅 — 아래 (3) 긴 요청 도착 창의 전달 멈춤은 서술값(arrival_*)으로 두고 판정 창에서 제외(서버 step 시각 값은 원래 영향 없음) (4) 요청별 출력 전체와 prefill 묶음 구성 기록.</p>
<p><b>세션 사망·재부팅</b>: 각 반복·이벤트 뒤에 (a) decode·prefill 로그를 증분으로 읽어 고정 패턴({', '.join('<code>'+e(p.decode())+'</code>' for p in __import__('xg_runner').SESSION_DEAD_PATTERNS)}) 적중, (b) 분리 모드는 prefill HTTP(<code>/metrics</code>) 탐침 실패, (c) 프로세스 사망을 본다. (a)(b) 중 하나라도 있으면 그 시도는 <b>SESSION_DEAD</b>이고 OK가 아니다. 시도는 부팅당 최대 {G.MAX_ATTEMPTS}회(재부팅 1), Job 전체 재부팅은 최대 {G.MAX_REBOOTS_TOTAL}회. 한도를 넘으면 그 부팅은 INCOMPLETE로 남고 분석은 그 부팅을 쓰지 않는다(라벨은 CHOICE-5로 NOT_ADJUDICATED). 불일치 구간의 요청 오류도 시도 실패(MM_ERROR)다.</p>

<h2>4. 읽는 규칙 (실행 전 고정; 코드 <code>xg_analyze.py</code>가 이 문장을 그대로 구현)</h2>
<h3>4a. 불일치 구간 — 설계안 §3 표</h3>
{table(["출력 라벨", "조건", "뜻"], [
[A.LABEL_NO_TRANSFER_NEEDED, "통합 모드 부팅 쌍 합계가 1건 이상", "불일치에 전달이 필요하지 않다"],
[A.LABEL_SAME_SIZE, "위에 더해, 두 모드의 부팅 쌍 합계 비율(각 /240)의 차이 95% 구간(부팅 쌍을 단위로 한 재표집)이 0을 포함 [+ 선택 4]", "분리 모드가 더하는 몫을 이 Job 해상도에서 찾지 못함"],
[A.LABEL_DISAGG_ONLY, "통합 0/240이고 분리 12/240 이상 (logprob 반복의 하위 50% 밖 갈림은 라벨이 아니라 모드별 건수 기술값 [선택 13 삭제])", "전달 경로 또는 분리 모드의 다른 차이(서버 인자도 다르다: 통합 서버만 <code>--max-running-requests 64</code>를 따로 받고 분리 prefill만 <code>--enable-metrics</code>)가 원인 후보. 서빙 비교 전에 엔진 확인"],
[A.LABEL_UNRESOLVED, "그 밖 [선택 3·5]", "라벨 없음"],
[A.LABEL_CLOSE, "logprob를 켠 반복에서, 처음 갈린 자리(위치 1 이후)의 1위·2위 차가 그 부팅의 전체 (프롬프트 × 위치≥1) 차 분포의 하위 5% 안인 비율이 90% 이상 [선택 1·2]", "갈림이 두 후보가 거의 같은 자리에서만 난다(기술값). 위치 0에서 갈린 건은 모드별 건수로 따로 센다"]])}
<p>계산: 부팅 쌍 = 모드당 3부팅의 3쌍 × 80프롬프트(반복 1) = 240비교. 처음 갈린 위치와 그 자리 토큰 쌍을 모든 갈림에 대해 기록. 같은 부팅 안 반복(반복 1 대 2)·동시 대 한 건씩(반복 1 대 한 건씩)은 부팅별 건수. 분리 모드 logprob에서 첫 토큰(위치 0)의 상위 2개는 더미이므로 위치 0은 접전 규칙에서 빠진다.</p>
<h3>4b. 격자 구간 — rev0.1 규칙 (메인 세션 결정 2026-11-23으로 설계안 §4의 '한쪽 묶음 ≥ 2/3 그리고 다른 묶음 구간이 0 포함' 조건을 경계 몫 구간 하나로 바꿈; 사용자 승인 아님)</h3>
<p>정의: m(b) = 32k−4k 배수. 총 변화 T = m(23) − m(8). 경계 변화 B = [m(12) − m(11)] + [m(16) − m(15)]. 경계 몫 s = B / T. (b에 선형이면 s = 2/15, 경계에서만 오르면 s = 1.) <b>무엇을 재표집하나</b>: (부팅, b, 길이) 셀 안의 이벤트를 복원추출하고(부팅은 고정), 같은 재표집에서 부팅별 배수 → 증분 → T·B → 부팅 평균 → s를 다시 계산해 {G.N_BOOT}회의 2.5–97.5%를 구간으로 쓴다(s는 T&gt;0인 재표집만).</p>
{table(["출력 라벨", "조건 (위에서부터 처음 맞는 것)"], [
[A.LABEL_UNRESOLVED, "① 온전한 부팅이 2개 미만 [선택 10]"],
[A.LABEL_NOT_REPRODUCED, "② b=8과 b=16의 배수 차 95% 구간이 0을 포함 (앞 Job의 증가가 다시 나오지 않음)"],
[A.LABEL_UNRESOLVED, "③ T가 양수가 아니거나 T의 95% 구간이 0을 포함 [선택 6]"],
[A.LABEL_GRAPH, "④ s의 95% 구간 <b>전체</b>가 [2/3, 4/3] 안 <b>그리고</b> 온전한 부팅 전부의 s 점값이 [2/3, 4/3] 안 [선택 11·12]"],
[A.LABEL_BG, "④ s의 95% 구간 <b>전체</b>가 [−1/3, 1/3] 안 <b>그리고</b> 온전한 부팅 전부의 s 점값이 [−1/3, 1/3] 안 [선택 11·12]"],
[A.LABEL_UNRESOLVED, "⑤ 그 밖 (구간이 구역을 걸치거나 구역 밖; 부팅 하나가 구역 밖; T≤0 재표집이 2.5% 초과) [선택 12]"]])}
<p>"구간 전체가 구역 안" = 전체 재표집 중 구역 아래로 나간 것이 2.5% 이하이고 위로 나간 것이 2.5% 이하(T≤0인 재표집은 양쪽에 센다). 해석: <b>'배경 건수 쪽'은 총 변화가 graph 경계에 몰리지 않았다는 뜻이지 배경 건수가 원인이라는 뜻이 아니다.</b></p>
<p>배수 = (32k 이벤트 평균 − 4k 이벤트 평균, ms) ÷ <code>k·Δc/BW</code> (a31 {pred_a31:.2f} ms, Nano {pred_nano:.2f} ms; <code>xl_spec.join_extra_ms_pred</code> → <code>analytic_terms.py</code>, 손계산 아님). 이벤트 값 = (합류 구간 step 평균) − (합류 직전·직후 두 기준선의 시간 보간), 모두 decode 서버 로그의 step 시각에서: 합류 구간 = <code>[t_dec_first−{G.JOIN_LINE_PAD_S}, t_dec_end+{G.JOIN_LINE_PAD_S}]</code>의 <code>#running-req = b+1</code>, 기준선 = <code>[t_send−{G.PRE_WIN_S[0]}, t_send−{G.PRE_WIN_S[1]}]</code>와 <code>[t_dec_end+{G.POST_WIN_S[0]}, t_dec_end+{G.POST_WIN_S[1]}]</code>의 <code>#running-req = b</code>, forward 번호가 1씩 증가하는 연속 step 쌍만, cuda graph True만. 윈도우 gap 수가 합류 {G.MIN_JOIN_GAPS}·기준선 {G.MIN_BASE_GAPS} 미만이면 그 이벤트는 제외(LOG_WINDOW_THIN; 로그가 밀리초 해상도가 아니거나 시계쌍이 어긋난 경우도 여기서 걸린다). 병기 = 클라이언트 chunk 시각 기준(앞 Job과 같은 xl_analyze 값). 구간 = (부팅, b, 길이) 셀 안 이벤트 재표집 {G.N_BOOT}회의 2.5–97.5% + 부팅별 값. Nano는 같은 규칙을 기술값으로 표시(판정은 a31).</p>
<h3>4c. 배경 전체 멈춤 필터 (앞 Job B1 수리, 고정)</h3>
<p><b>정의</b>: 한 에폭의 배경 스트림 <b>전부</b>가 같은 구간에서 연속 {G.STALL_MIN_S} s 넘게 토큰을 받지 못한 구간(각 스트림의 청크 사이 간격 중 {G.STALL_MIN_S} s 넘는 것들의 교집합이 {G.STALL_MIN_S} s 넘게 이어짐). <b>적용</b>: 선택 9. 제외한 이벤트·에폭 건수와 멈춤 목록(부팅·b·에폭·시각·길이)을 분석 출력에 그대로 낸다. 문턱 {G.STALL_MIN_S} s는 앞 Job 판정서가 말한 "배경 전체 멈춤 4.37 s"와 정상 step(10–20 ms)·도착 창 전달 멈춤(32k에서 약 50–77 ms)을 가르는 값으로 실행 전에 고정한다.</p>
<h3>4d. 축약 입력 필터 (한 줄씩)</h3>
{table(["라벨", "입력 레코드의 종류", "창", "필터", "등록 부하 비율 예보", "변이 테스트"], [
["전달 없이도 생김 · 같은 크기 · 분리 모드에서만 · 가르지 못함(불일치)", "<code>events.jsonl</code>의 <code>MM_BURST</code> (워밍업 <code>WARM</code>, <code>MARK</code>, <code>HEALTH</code>는 읽지 않음)", "반복 1의 5묶음 × 16건(쌍 비교), 부팅 쌍 모드당 3", "오류 없는 요청·출력 ≥16토큰; 부팅은 마지막 OK 시도(또는 선택 14의 건강 확인 통과 시도); 쌍 집계는 반복 1만(선택 8)", "읽는 레코드 100%가 등록 구간의 MM_BURST(반복 1: 80건/부팅; 부팅당 MM 요청 320건 중 80건이 쌍 집계 입력)", "있음: <code>MMLabelTest</code> (문턱·같은 크기·결손), <code>test_label_lists_are_never_contradictory</code>, <code>test_mismatch_data_of_a_not_ok_attempt…</code>"],
["접전 자리", "<code>MM_BURST</code> (반복 3, logprob)", "반복 3의 80건", "위치 ≥1의 갈림만; 더미((0.0, id 0))를 뺀 상위 2개가 둘 다 있어야 분류; 위치 0은 모드별 건수", "반복 3 = 부팅당 MM 요청의 25%(80/320)", "있음: <code>CloseCallTest</code>, <code>SurvivorTest</code>"],
["재현 안 됨 · 가르지 못함(격자)", "<code>R_event</code>와 decode 로그의 <code>Decode batch</code> 줄", "이벤트의 앞 기준선 [t_send−2, t_send−0.5], 합류 [t_dec_first−0.1, t_dec_end+0.1], 뒤 기준선 [t_dec_end+0.4, +1.9] (시계쌍으로 클라이언트 시계에 맞춤)", "오류 없음·배경 생존 전후·자기 창에 배경 전체 멈춤 없음; 줄은 <code>#running-req</code>=b(기준선)/b+1(합류), cuda graph True, 연속 forward 번호; 창 밖 줄은 읽지 않음", f"이벤트당 읽는 창 ≈ {_win_s:.1f} s / 이벤트 주기 ≈ {_per_s:.1f} s = 약 {_win_s/_per_s:.0%} (a31 평균, 모형; 나머지 로그 줄은 입력이 아님)", "있음: <code>ServerExtraTest</code> (창 밖 줄·시계쌍·얇은 창), <code>SurvivorTest</code> (앞 기준선 창)"],
["배경 건수 쪽 · graph 크기 쪽", "위와 같음 (서버 로그 값이 판정, 클라이언트 chunk 값은 병기)", "위와 같음", "위 필터 + 셀(부팅, b, 길이)당 유효 이벤트 ≥6, 두 길이 건수 차 ≤2, 부팅은 6개 b 전부 온전 [선택 10·17]; 평균 에폭 위치 b 간 차 ≤0.25 [선택 16]; 클라이언트 값은 추가로 선택 9의 에폭 제외 + <code>xl_analyze.r_boot</code>의 기존 필터", "위와 같음", "있음: <code>GridLabelTest</code> (구역·T·부팅 구역·T≤0), <code>OldStructureDefectTest</code> (옛 구조 결함 재현·새 구조 불변), 위치 균형·셀 균형 시험"]])}
<p>기술값(라벨 입력 아님): 멈춤 목록과 (부팅, b, 길이)별 제외 건수, GPU 클럭·전력·throttle(<code>limited</code>), 합류 창의 cuda graph False 줄 수(<code>graph_false_join</code>), <code>prefill_batch_hist</code>와 서버 로그 <code>#new-seq</code>의 대조, 하위 50% 밖 갈림 건수.</p>
<p>기술값(라벨 입력 아님): 멈춤 목록과 (부팅, b, 길이)별 제외 건수, GPU 클럭·전력·throttle(<code>limited</code>), 합류 창의 cuda graph False 줄 수(<code>graph_false_join</code>), <code>prefill_batch_hist</code>와 서버 로그 <code>#new-seq</code>의 대조, 하위 50% 밖 갈림 건수.</p>

<h2>5. 설계안이 비워 둔 곳 — 가장 보수적인 쪽으로 정한 선택</h2>
<p>아래는 설계안의 규칙을 코드로 옮기며 마주친 빈틈이다. 임의로 메우지 않고 라벨을 덜 내는 쪽으로 정했고, 선택마다 코드에 스위치(상수)가 있어 시험이 그 선택을 끄면 라벨이 바뀌는지 확인한다(변이 시험).</p>
{sec_gap}
<p class="warn">선택 7은 rev0.1에서 삭제됐다. 위 선택 중 6·10·11·12가 격자 규칙에 남는다. 검출력은 §6.</p>

<h2>6. 검출력 사전 계산 (CPU 시뮬레이션, 측정 아님; 이벤트 sd는 앞 Job 실측)</h2>
<p>스크립트 <code>prereg_calc/power_sim.py</code>(출력 <code>power_sim_output.txt</code>)가 위 분석 함수(<code>grid_intervals</code>·<code>grid_label</code>·<code>ratio_diff_ci</code>·<code>mm_labels</code>)를 그대로 부른다. 시뮬레이션 {N_SIM}회, 재표집 {B}회.</p>
<h3>6a. 이벤트 sd — 앞 Job(xfer_load) 실측</h3>
<p>출처: 앞 Job 회수본 raw(<code>xfer_load_runs/pdmux-xfer-load-8469aca-20261122185634/raw/boots/XLOAD_b{{0,1}}_{{a31,nano}}_nvlink.attempt0/</code>의 <code>events.jsonl</code> R_event 레코드와 <code>bg/*.jsonl.gz</code>)을 봉인 분석기 <code>xl_analyze.r_boot</code>에 통과시킨 이벤트별 레코드의 필드 <code>join_extra_ms</code>(클라이언트 chunk 기준). 스크립트 <code>prereg_calc/measure_sd.py</code>, 출력 <code>measure_sd_output.txt</code>. 같은 (부팅, b, 길이) 셀 안 이벤트 사이 sd는 셀별 분산을 자유도로 가중해 합쳤다(NVLink, b=8·16, 셀당 5건, 셀 8개, 이벤트 40건):</p>
{table(["모델", "이벤트 sd 합침(ms)", "4k", "32k", "부팅 사이 sd(셀 평균, ms, RMS, 4쌍)", "참고: 32k−4k 차(ms) 부팅0 / 부팅1"], [
["a31", "0.138", "0.022", "0.194", "0.010", "b=8: 2.163 / 2.173, b=16: 3.970 / 4.002"],
["Nano", "0.033", "0.018", "0.044", "0.019", "b=8: 0.317 / 0.319, b=16: 0.615 / 0.565"]])}
<p>한계: 앞 Job은 서버 로그 간격 40이라 <b>서버 step 시각 값의 sd는 실측이 없다</b>(이 Job이 처음 잰다). 위 sd는 클라이언트 chunk 값이고 b=8·16 두 점에서만 잰 것이다. 부팅이 2개뿐이라 부팅 사이 sd 0.010 ms는 4쌍에서 나온 값이다. 그래서 시뮬레이션은 실측 sd와 그 2배를 모두 돌렸다. 부팅 사이 sd는 이벤트 sd보다 훨씬 작아 시뮬레이션에 넣지 않았다.</p>
<h3>6b. 격자 라벨 — 맞는 라벨 / 틀린 라벨</h3>
<p>시뮬레이션은 수리된 규칙(구역 [−1/3, 1/3]·[2/3, 4/3], 모든 부팅 구역 안, T≤0 재표집 실패 계산, 셀 ≥6건·건수 차 ≤2)과 등록된 에폭 구조(이벤트 2건마다 배경 교체, 에폭마다 순서 뒤집기)를 그대로 부른다. <b>모의한 참의 범위</b>: a31, 경계 몫 s ∈ {{2/15(b에 선형), 1(경계에서만), 1/2(반반), −0.6(경계에서 떨어짐), 1.6(경계가 총 변화를 넘음)}}와 평평. 8→16 증가 크기는 앞 Job 값 1.02×식 값(전체)과 그 절반. 이벤트 sd는 실측(4k 0.022 · 32k 0.194 ms)과 그 2배. 추가 조건: 에폭 위치 무늬(앞 Job 값 −0.32 ms/위치를 32k 값에서 에폭 위치 0→1로 빼는 것으로 모의; ×1, ×2), 이벤트 시간 ×0.7·×1.0(등록 구조에서는 구성이 같으므로 결과도 같고, OLD 행은 폐기한 토큰 기준 갈아 끼움이 실제 이벤트 시간 ×0.7에서 무엇을 했는지 보인다), (부팅, b)마다 독립인 부팅 효과 sd 0.1·0.3 ms. 이 범위 밖의 참(예: 위치 무늬가 4k에도 있음, 부팅 효과가 b에 걸쳐 상관)에서의 틀린 라벨 수는 이 표가 말하지 않는다. <b>맞음</b> = 참을 이름 붙인 라벨(평평은 재현 안 됨; 선형은 배경 건수 쪽; 경계만은 graph 크기 쪽). <b>틀림</b> = 참이 갖지 않는 귀속 라벨(반반·−0.6·1.6·평평에서 붙는 모든 귀속 라벨, 선형에서 graph 쪽, 경계만에서 배경 쪽). <b>놓침</b> = 가르지 못함, 또는 평평이 아닌데 재현 안 됨. 200회 중 횟수.</p>
{GRID_TABLE}
<h3>6c. 불일치 구간 (모형 가정: 일부 프롬프트가 깨지기 쉬워 부팅마다 두 출력 중 하나를 같은 확률로 냄)</h3>
<pre>{e(MM_SIM)}</pre>
<p>{VERDICT}</p>
<p>불일치 구간은 쌍 합계 비교가 거칠다: 통합·분리가 실제로 같은 크기(f 0.2/0.2)여도 "같은 크기"는 약 절반만 붙는다(선택 4가 점 차이 5% 미만을 요구해 보수적). 반대로 분리가 두 배(0.2/0.4)여도 구간이 0을 포함해 "분리 모드에서만"이 아닌 "전달 없이도 생김"만 붙는다 — 이 Job의 해상도는 "분리에 더해지는 몫이 12/240을 넘는지"까지이고 크기 비교는 아니다.</p>

<h2>7. 기대값과 어긋날 때의 뜻</h2>
{table(["사전 예상(설계안·앞 Job 판정서)", "어긋나면"], [
["통합 모드에서도 부팅 쌍별 10–30%가 갈리고, 한 건씩은 0, 접전 자리", "통합이 0이면 예상이 틀렸고 state 전달(또는 분리 모드의 다른 차이) 쪽을 본다. 한 건씩에서도 갈리면 묶음 크기 1에서도 생기는 원인이라 앞 Job 관찰(한 건씩 0)과 어긋난다. 같은 부팅 안 반복에서 갈리면 부팅(가중치 적재·graph 캡처)이 아니라 요청이 묶이는 시점의 흔들림 쪽."],
[f"a31 b=8·16에서 32k−4k 차 2.17·3.99 ms(앞 Job, 클라이언트 chunk 기준), 식 {pred_a31:.2f} ms의 1.2·2.2배", "서버 로그 값이 클라이언트 값과 방향이 다르면 앞 Job 증가의 한 몫이 도착 멈춤·chunk 지연일 수 있다. b=8과 b=16 차이가 0이면 '재현 안 됨' — 앞 Job 증가는 이 계측에서 다시 나오지 않았다는 뜻이며 앞 Job 증가가 없었다는 뜻이 아니다."],
["Nano 총 변화 약 0.27 ms로 이 격자에서 가르기 어렵다", "Nano가 a31과 같은 쪽으로 읽히면 기술값으로만 병기. 다른 쪽이면 모델 차이를 말하지 않고 두 값을 나란히 둔다."],
["로그 간격 1의 오버헤드가 step 시간에 섞인다", "미측정. 서버 로그 값의 절대 수준은 앞 Job(간격 40) 값과 직접 빼지 않는다."]])}

<h2>8. 인용 범위·금지 문장</h2>
<p><b>인용 가능(결과가 나온 뒤, 감사 뒤에만)</b>: 이 노드·이 조건(VESSL A100-SXM ×2 한 노드, 공개 SGLang 분리 모드 단일 decode 서버, Nano 실가중치·a31 dummy 가중치)에서 등록 라벨과 그 수치·구간(이벤트 재표집 구간임을 밝힘), 부팅별 값, 제외 건수.</p>
<p><b>금지 문장</b>(앞 Job 판정서 승계 + 이 Job 추가, 5개):</p>
<ul>
<li>다른 노드에서 잰 Job(xfer_time·xfer_load)과의 정량 비교 문장, 모델 간 절대 크기 비교(Nano 대 a31), 서버 decode step의 절대 수준("x ms 늘었다") — 말할 수 있는 것은 같은 조건 안 길이 차(32k−4k)와 그 ÷ 식 배수.</li>
<li>"state 전달이 정확하다" / "state 전달이 깨진다" / "Nano 불일치는 state 전달 오류다" / "Nano 불일치는 접전 토큰(수치 차)이다" / "a31에서 불일치가 0이므로 전달은 정확하다" — 어느 라벨이 나와도. (분리에서만이면 '전달 경로 또는 분리 모드의 다른 차이가 원인 후보, 서빙 비교 전에 엔진 확인'까지.)</li>
<li>"식에 항을 더한다" / "식에 b 의존 항이 필요하다" / "배경 건수에 비례하는 항이 식에 없다" / "graph 크기가 원인이다" / "배경 건수가 원인이다" — 라벨은 '쪽'이며 기전 귀속이 아니다.</li>
<li>"'배경 건수 쪽'은 총 변화가 graph 경계에 몰리지 않았다는 뜻이지 배경 건수가 원인이라는 뜻이 아니다. 구역 [−1/3, 1/3]에는 경계에서 약간 떨어지는 참도 들어간다." 를 빼고 라벨만 인용하는 문장.</li>
<li>격자 구간을 부팅 간 분산을 담은 구간으로 쓰는 문장. 올바른 문장: "격자 구간은 부팅 안 이벤트 재표집 구간이며 부팅 사이 변동을 담지 않는다. 이 Job의 라벨은 부팅들에서 같은 방향인 치우침을 배제하지 못한다."</li>
</ul>

<h2>9. 한계 공시</h2>
<ul>
<li>부팅이 모드·모델당 2–3회라 <b>부팅 단위 구간은 없다</b>. 격자 구간은 부팅 안 이벤트 재표집이고 부팅 간 분산을 담지 않는다(앞 Job R6). 두 부팅 방향이 다르면 가르지 못함으로 둔다. 불일치 비율 차 구간은 부팅 쌍 3개를 재표집하지만 세 쌍이 부팅을 공유해 독립이 아니다.</li>
<li>통합 서버 1개 대 분리 서버 2개: 호스트 CPU·프로세스 수 조건이 완전히 같지 않다. 요청이 묶이는 시점의 차가 모드 효과에 섞일 수 있다.</li>
<li>로그 간격 1의 오버헤드(로그 쓰기가 step 시간에 섞임)는 미측정이며 앞 Job과 서버 인자가 다르다. 로그 해상도 1 ms — 이벤트당 합류 창 약 128 step 평균으로 읽는다.</li>
<li>프로브(Workspace, 4k 1–2건, 오름차순 한 번)에서 배치 12→13·16→17의 step 증가가 0.5–1.3 ms였고 a31은 경계가 아닌 곳에서도 비슷했다. 해상도·교락이 있으므로 라벨 해상도는 §6의 시뮬레이션으로 읽는다.</li>
<li>a31은 dummy 가중치(state 0바이트 변형)라 불일치 대조가 안 된다 — 그래서 불일치 구간에 넣지 않았다. a31 격자 값은 가중치 값에 의존하지 않는 시간(step·전달) 값만 읽는다.</li>
<li>첫 토큰(prefill이 내는 토큰)의 상위 2개는 분리 모드에서 얻지 못한다. 위치 0 갈림은 모드별 건수만 센다. 분리 모드 logprob 요청의 prefill 본문(top 0)과 decode 본문(top 2)이 다르다(차이는 이 값 하나).</li>
<li>한 b 단계의 첫 이벤트는 그 b의 첫 사용 비용(JIT·graph 첫 재생)을 흡수할 수 있다. b 순서를 블록마다 뒤집어 균형을 맞출 뿐 따로 빼지 않는다.</li>
<li>에폭 안 위치 치우침: 앞 Job 원자료에서 a31 b=16 32k 값이 에폭 안 위치 0/1/2에 따라 5.16/4.84/4.52 ms로 두 부팅에서 같게 나왔다(흩어짐이 아니라 위치 무늬). 이 Job은 배경을 이벤트 2건마다 갈아 끼우고 에폭마다 두 길이의 순서를 뒤집어, 모든 (부팅, b)에서 각 길이가 에폭 위치 0과 1에 5:5로 놓인다(실제 이벤트 시간과 무관). 그러면 위치 무늬는 길이마다 b에 관계없이 같은 평균 편향이 되어 b 사이 차이에서 빠진다. 이는 구성의 성질이며 실행에서 이벤트가 빠지면 깨질 수 있어 분석기가 평균 위치 차 &gt;0.25를 가르지 못함으로 처리한다(선택 16). 무늬의 원인(U자 드리프트 등)은 모른다. 위치는 0·1 두 값뿐이므로 앞 Job의 위치 0/1/2 무늬가 위치 2 이상에서 어떻게 이어지는지는 이 Job에서 확인하지 않는다.</li>
<li>격자 구간은 부팅 안 이벤트 재표집이라 부팅 사이 변동을 담지 않는다(선택 11이 모든 부팅의 s를 구역 안에 요구해 보강). 라벨은 부팅들에서 같은 방향인 치우침을 배제하지 못한다.</li>
<li>배경 전체 멈춤 필터는 서버 로그 값에서도 이벤트를 제외한다(등록대로). 제외 건수는 (부팅, b, 길이)별로 낸다.</li>
<li>기술값으로만 읽는 것: GPU 클럭·throttle(<code>limited</code>), <code>graph_false_join</code>, 접전 밖 건수, 서버 로그 #new-seq 대조.</li>
<li>시간 모형은 first-principles(앞 Job 상수)이며 실측이 아니다. 앞 Job은 모형 110.3분 대비 실측 약 97.6분(컨테이너 시간)이었다.</li>
</ul>

<h2>10. 시간·GPU 사용 계산</h2>
{table(["항목", "값"], [
["러너 추정 합계", f"{tm['runner_total_min']} 분 (gate {tm['gate_min']} + 부팅 8개: U {tm['minutes_by_kind']['U']} · D {tm['minutes_by_kind']['D']} · G {tm['minutes_by_kind']['G']} 분)"],
[f"상한 (×{L.CAP_FACTOR})", f"{tm['hard_cap_min']} 분 (xg_job.sh의 cap_min과 같은지 시험이 검사)"],
["GPU-h (2장 할당 기준)", f"기대 {tm['gpu_hours_expected_2gpu']} / 상한 {tm['gpu_hours_at_cap_2gpu']}"],
["두 GPU를 함께 쓰는 시간 비율", f"{tm['both_gpu_time_frac']:.1%} (GPU 1장만 쓰는 시간 {tm['one_gpu_only_min']}분: 통합 U 부팅 3개 + gate의 통합 부팅)"],
["360분 원칙", f"러너 추정·상한 모두 안(상한 {tm['hard_cap_min']}분 ≤ 360)"],
["재부팅 여유", f"상한 ×1.3은 러너 추정 {tm['runner_total_min']}분에 약 {tm['hard_cap_min']-tm['runner_total_min']:.0f}분을 더한다. 가장 긴 부팅(D 격자, 약 {max(v['total_s'] for v in tm['per_boot_min'].values()):.0f}분)을 한 번 다시 돌리면 약 {tm['hard_cap_min']-tm['runner_total_min']-max(v['total_s'] for v in tm['per_boot_min'].values()):.0f}분이 남는다 — 재부팅 3회 한도는 시간이 아니라 상한이 먼저 막는다."],
["운영 규약과의 거리", f"운영 모델의 'Job당 ≲3–4 GPU-h'를 넘는다(기대 {tm['gpu_hours_expected_2gpu']}, 상한 {tm['gpu_hours_at_cap_2gpu']} GPU-h). 360분 원칙({tm['hard_cap_min']}분 ≤ 360)은 지킨다. 사용자 결정(2026-12-01)으로 이 크기를 연다."]])}
<p><b>계획 크기 후보</b>(M2: 계획 크기는 사용자 결정으로 <b>2부팅 × 길이당 10건</b>; 인자 <code>xg_spec.GRID_BLOCKS</code>·<code>K_EVENTS</code>가 기본값이며 값을 바꾸면 plan sha와 <code>xg_job.sh</code>의 <code>cap_min</code>이 바뀐다. 아래 다른 후보는 참고):</p>
{CAND_TABLE}
<p>U를 따로 1-GPU Job으로 떼지 않는다("한 비교의 arm은 한 Job 안에" 규약).</p>

<h2>11. cost model에 올릴 수 있는 범위</h2>
<p>올려도 됨(이 기판·이 조건의 값, 감사 뒤): a31 32k−4k 합류 뒤 step 간격 증가의 배수 표(서버 로그 기준·클라이언트 기준 병기)와 부팅별 값 — "피크 대역폭 하한 대비 배수"로. 불일치 구간 건수 표(통합·분리, 부팅 쌍별)는 비용 항이 아니라 엔진 상태 정보다.<br>
올리면 안 됨: "식에 없는 항"·b 의존 항·graph 크기 항(라벨이 나와도 귀속은 아님), Nano 대 a31 크기 비교, 불일치율의 정량 모형. 채우는 COSTMODEL 칸: <b>미지정</b>(전달·받는 쪽 간섭 칸의 지정은 main promote).</p>

<h2>12. 앞 Job 결함 대응표</h2>
{table(["앞 Job 결함", "이 Job의 처리", "시험"], [
["B1 배경 전체 멈춤 한 에폭이 TCP 라벨을 미결로 만듦(필터 없음)", "§4c 정의·문턱 고정, 이벤트·에폭 제외와 건수 보고(선택 9)", "StallTest, EndToEndGridTest(join 창·조용한 구간 멈춤), 필터 끄면 건수·값이 바뀌는 변이"],
["전달 세션 사망 부팅을 OK로 둠(러너 설계 공백)", f"SESSION_DEAD 시도는 OK가 아님, 재부팅(부팅당 {G.MAX_ATTEMPTS}회, Job {G.MAX_REBOOTS_TOTAL}회)", "SessionDeathTest(실제 사망 로그 줄 4개를 fixture로, 정상 로그 0 적중)"],
["도착 창 전달 멈춤이 판정 창에 섞임(R6 유사)", "서술값(arrival_*)으로만 두고 서버 step 시각 값에서는 창 자체를 쓰지 않음", "합성 timeline(도착 멈춤은 로그 step에 안 보임)"],
["출력 일부·묶음 구성 미기록(S3·D)", "요청별 출력 전체·logprob·상위 2개·rid/room 기록, 묶음 구성은 로그 복원", "MMTest, batch grouping 시험"],
["xl_job.sh `../..` 경로로 55초 실패", "사전식 경로만(<code>$here/../xfer_load</code> 한 단계는 results/ 안), 레이아웃 시험", "JobSymlinkLayoutTest"]])}

<h2>13. 설계안과 달라진 점</h2>
<ul>
<li>불일치 구간 부팅(U·D)에도 <b>같은 로그 인자</b>(decode 로그 간격 1, SGLANG_LOG_MS·FORWARD_ITERS)를 켠다 — 설계안은 격자 decode 서버만 적었다. 두 모드가 로그 부담이 같고 D 3부팅이 서로 같은 조건이 되도록. 대가: 앞 Job(간격 40)의 9–24/80과 조건이 달라 직접 비교하지 않는다.</li>
<li>"5묶음 동시 전송"을 <b>묶음마다 16건 동시, 묶음 5개는 차례로(간격 {G.MM_GAP_S}s)</b>로 구현했다(앞 Job 셀이 반복 0..4를 그렇게 보냈다). 80건을 한꺼번에 보내지 않는다.</li>
<li>격자 두 블록의 b 순서는 "블록마다 다르게 섞는다"를 <b>역순</b>으로 구현했다(위치 균형).</li>
<li>(감사 M1·2차 A 수리) 격자 에폭은 4k 1건 + 32k 1건이고 에폭마다 순서를 뒤집는다(rev0는 4k 5건 뒤 32k 5건, 1차 수리는 한 에폭 안 번갈아 보내기 + 토큰 기준 갈아 끼움). 단계의 첫 길이는 b마다 정하고 블록 사이에서 뒤집는다. 배경 스트림은 이벤트 2건마다 갈아 끼운다(시간 모형은 에폭 시작 비용을 에폭마다 센다). <code>plan_problems</code>가 모든 (부팅, b)에서 각 길이의 에폭 위치 0/1이 5:5인지, 블록 사이 균형, 배경이 에폭을 덮는지 검사한다.</li>
<li>(2차 감사 C·D·E) 셀 문턱 3→6과 두 길이 건수 차 ≤2, 재사용 D 부팅의 분리 모드에서만 조건, 시계쌍 확인 불가 시 BOOT_INVALID.</li>
<li>격자의 4k 길이 워밍업을 D 부팅에서는 불일치 구간의 4k 워밍업이 대신한다.</li>
<li>격자 이벤트에 토큰 교차 대조(앞 Job의 TOKEN_MISMATCH 제외)를 적용하지 않는다 — 합류 비용은 토큰 값에 의존하지 않는다는 가정.</li>
<li>gate는 NVLink 한 경로만(설계안 'NVLink만'). 앞 Job의 xt_spec gate 로직 재사용.</li>
<li>설계안 §6의 "a31 메모리 확인"은 계획 검사(<code>plan_problems</code>)로 넣었다 — Workspace 실측은 아직 없다.</li>
</ul>

<h2>14. 봉인 전 남은 절차</h2>
<ol><li>하네스 감사 1회(메인 세션 지시)</li><li>§6의 검출력 결과에 따른 부팅·이벤트 결정</li><li>봉인: <code>HARNESS_DIGEST.txt</code> 생성(<code>xg_digest.py make</code>), SEAL_NOTE</li><li><code>launch.sh --campaign xfer_grid --target workspace/engine-port/results/xfer_grid/xg_job.sh --env PDMUX_XGRID_SEALED=1</code> dry-run → 승인 → 제출 → <code>fetch.sh</code> → 분석 → 결과 감사 1회</li></ol>
<p>환경 변수는 <code>PDMUX_XGRID_SEALED=1</code>(봉인 뒤)·<code>PDMUX_XGRID_TEST_MODE=1</code>(CPU 시험)만 열린다. 앞 Job의 봉인 파일(xfer_time·xfer_load)은 한 바이트도 바꾸지 않았고 이 Job의 digest가 그 파일들의 sha256을 포함한다.</p>
</body></html>
"""
out = os.path.join(XG, "PREREG_XFER_GRID_rev1_2026-12-01.html")
open(out, "w").write(doc)
print("wrote", out, len(doc))
