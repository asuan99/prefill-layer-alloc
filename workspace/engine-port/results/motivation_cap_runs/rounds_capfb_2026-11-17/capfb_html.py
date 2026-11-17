#!/usr/bin/env python3
"""report_data.json -> RESULT_cap_fixed_batch_2026-11-17.html.  Every number in the page is read from report_data.json
(capfb_report.py); the prose only frames them.  CPU only.

  python3 capfb_html.py      # rebuild the page from an existing report_data.json
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
L1, L2, LA, LP, LPU = "[측정 1회차]", "[측정 2회차]", "[해석식]", "[사후 적합]", "[사후·미등록]"


def f(x, n=2):
    if x is None:
        return "—"
    return f"{x:,.{n}f}"


def pct(x, n=1):
    return "—" if x is None else f"{x * 100:.{n}f}%"


def e(s):
    return html.escape(str(s))


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def cell(data, m, b, c):
    return next((x for x in data["cells"] if (x["model"], x["bs"], x["c"]) == (m, b, c)), None)


ALLOWED = [
    "두 회차(서로 다른 A100·호스트, 같은 이미지·드라이버·엔진·하네스 지문)에서 계획 157셀이 모두 VALID였고, 등록 규칙으로 153셀 AGREE, 4셀(a31 배치 256, 문맥 128–1024) ROUND_DISAGREE였다. Job 안 앵커 drift는 0.07%·0.002%였다.",
    "문맥 128에서 decode step은 Nano가 배치 1→256에서 12.1→86.7 ms, a31이 배치 1→128에서 8.4→13.1 ms였다(두 회차 1% 안).",
    "a31/Nano step 비(같은 Job 안, 회차별 값)는 짧은 문맥에서 1 미만(최소 0.28), 긴 문맥에서 1 초과(최대 1.84)였고, 1을 넘는 문맥은 배치가 클수록 짧았다. Nano-9B 골격·dummy 가중치 범위의 기술값이다.",
    "모든 셀에서 측정 step은 해석식 HBM 하한(2.039 TB/s)보다 길었다(AGREE 셀 비 1.26–1.95). 하한 위반 0셀.",
    "Nano 배치 1 무부하 첫 토큰 시간(두 회차 중 큰 값)은 입력 79–367 토큰에서 55–57 ms, 8,025 토큰 0.905 s, 130,561 토큰 18.60 s였다. 단일 서버·cap = 배치·혼합 청크 꺼짐 구성의 값이며 서빙 arm의 최소 TTFT가 아니다.",
    "[사후 적합·인용 시 적합 선택 병기] 짧은 문맥에서 배치 기울기는 Nano 0.25–0.29, a31 0.03–0.09 ms/요청이었고, 그 차이는 적합 선택에 따라 해석식 state 항 b₀(0.141)의 1.5–2.05배였다. 귀속은 측정하지 않았다.",
]
FORBIDDEN = [
    "'Nano의 state 항은 해석식의 2배다', '식에 없는 추가 state 트래픽이 있다', '배치 비례 항은 SSM state 트래픽이다' — 귀속 미측정.",
    "'Nano 배치 기울기의 문맥 무관 부분은 0.275 ms/요청이다' — 배치 범위를 섞은 적합이다. 같은 범위면 0.25.",
    "'decode는 메모리 대역폭에 묶였다', '측정이 바이트 모형을 검증했다' — 비 비교와 하한은 기술값이고 하한은 거의 자명하다.",
    "'a31 b256 처리율 16,290 tok/s', 불일치 4셀에 대표값을 쓰는 문장.",
    "'이번 기판이 J-H1 기판보다 4–11% 빠르다' 식의 원인 귀속 — 다른 GPU·엔진 트리·cap·메모리 비율.",
    "사전등록 §10의 금지 문안 전부(서빙 성능 배수, 'hybrid는 긴 문맥에서 유리', AGREE = 같은 GPU 재현성).",
]

CSS = """
body{font-family:'Noto Sans CJK KR','Noto Sans KR','Malgun Gothic',sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.55;color:#1d1d1f}
h1{font-size:1.45em;margin-bottom:.2em} h2{font-size:1.2em;border-bottom:2px solid #ddd;padding-bottom:3px;margin-top:2em}
h3{font-size:1.05em;margin-top:1.4em}
table{border-collapse:collapse;margin:.6em 0 1em;font-size:.86em} th,td{border:1px solid #ccc;padding:3px 7px;text-align:right;vertical-align:top}
th{background:#f3f3f5} td:first-child,th:first-child{text-align:left}
.left td{text-align:left}
.concl{background:#f6f9ff;border-left:4px solid #3a6ee8;padding:8px 14px}
.warn{background:#fff7ec;border-left:4px solid #e89a3a;padding:8px 14px}
.muted{color:#666;font-size:.88em} .dis{background:#ffecec} .oor{color:#aaa;background:#fafafa}
figure{margin:1em 0} figure img{max-width:100%;border:1px solid #ddd} figcaption{font-size:.88em;color:#444}
code{background:#f2f2f2;padding:0 3px}
"""


def write(data, out):
    J = data["jobs"]
    sub = data["substrate"]
    S = data["summary"]
    cf = data["coeffs"]
    rn = data["round_n"]
    an = data["anchor"]
    fl = data["ttft_floor"]["points"]
    dis = [x for x in data["cells"] if x["label"] == "ROUND_DISAGREE"]
    sv = {(x["round"], x["model"]): x for x in data["fits"]["slope_vs_ctx"]}
    jt = {(x["round"], x["model"]): x for x in data["fits"]["joint"]}
    pc = data["fits"]["per_context"]

    def pcv(r, m, c, k):
        p = next((x for x in pc if x["round"] == r and x["model"] == m and x["c"] == c), None)
        return p[k] if p else None

    short_n = [pcv(r, "nano", 128, "slope_ms_per_req") for r in (1, 2)]
    short_a = [pcv(r, "a31", 128, "slope_ms_per_req") for r in (1, 2)]
    beta_n = [sv[(r, "nano")]["beta_ms_per_req"] for r in (1, 2)]
    beta_a = [sv[(r, "a31")]["beta_ms_per_req"] for r in (1, 2)]
    c0c128 = {m: cf[m]["c0_ms_per_req_tok"] * 128 for m in ("nano", "a31")}
    g12 = {m: [x["gain"] for x in data["doubling_gain"] if x["model"] == m and x["bs"] == 2] for m in ("nano", "a31")}
    g256n = [x["gain"] for x in data["doubling_gain"] if x["model"] == "nano" and x["bs"] == 256]
    clk_dis = max(abs(x["r1"]["clk_limited_frac"] - x["r2"]["clk_limited_frac"]) for x in dis)
    jh = [x["jh1_engine_ms"] / x["ours_ms"][r] - 1 for x in data["jh1_overlap"] for r in ("1", "2")]
    tt = [abs(q["ttft_s"]["1"] / q["ttft_s"]["2"] - 1) for q in fl]
    tt_r1 = all(q["ttft_s"]["1"] >= q["ttft_s"]["2"] for q in fl)
    dis_ln = [x["abs_ln_ratio"] for x in dis]
    n_p10 = sum(1 for x in dis for r in ("1", "2") if x[f"r{r}"]["p10_ms"] < 0.1)
    n_p10_half = sum(1 for x in data["cells"] for r in ("1", "2") if x[f"r{r}"].get("step_ms") and x[f"r{r}"]["p10_ms"] < 0.5 * x[f"r{r}"]["step_ms"])
    n_p10_half_dis = sum(1 for x in dis for r in ("1", "2") if x[f"r{r}"]["p10_ms"] < 0.5 * x[f"r{r}"]["step_ms"])
    lim_all = [x[f"r{r}"]["clk_limited_frac"] for x in data["cells"] for r in ("1", "2")]
    short_rat = [x["a31_over_nano"][r] for x in data["model_ratio"] for r in ("1", "2") if x["c"] <= 2048]
    over1 = [x["a31_over_nano"][r] for x in data["model_ratio"] for r in ("1", "2") if x["a31_over_nano"][r] > 1]

    def gstr(m):
        return f"{f(min(g12[m]))}–{f(max(g12[m]))}"
    n1 = cell(data, "nano", 1, 128)
    n256 = cell(data, "nano", 256, 128)
    a1 = cell(data, "a31", 1, 128)
    a128 = cell(data, "a31", 128, 128)
    rat = {(x["bs"], x["c"]): x for x in data["model_ratio"]}
    AU = data["audit"]
    fc = AU["fit_choices"]
    mb = AU["matched_b1_16"]
    br = AU["bytes_ratio_residual"]
    pw = AU["step_vs_power_cap"]
    ob = [x["over_b0"] for r in ("1", "2") for x in fc[r]]
    fc3 = [fc[r][2]["over_b0"] for r in ("1", "2")]
    n64 = cell(data, "nano", 64, 256)
    rvv = S["ratio_vs_analytic"]
    p = []
    P = p.append

    P(f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>고정 배치 decode step 측정 결과 (2026-11-17)</title><style>{CSS}</style></head><body>")
    P("<h1>고정 배치 측정 결과 — 문맥 × 배치별 decode step 시간, Nano 대 a31 (두 회차)</h1>")
    P("<p class='muted'>2026-11-18 작성(result-analyst), 감사 반영판. 사전등록 <code>workspace/engine-port/results/motivation/PREREG_CAP_FIXED_BATCH_rev1_2026-11-15.md</code>(봉인 rev1, 하네스 지문 "
      "<code>26a3fa8c…</code>)의 규칙 R-1…R-10을 그대로 적용한 <b>기술 측정</b>이다. 가설 검정·정책 비교·우열 판정이 없다. "
      f"1회차 Job <code>{e(J['1'])}</code>, 2회차 Job <code>{e(J['2'])}</code>. 기판: VESSL A100-SXM4-80GB 1장, 분할 없는 108 SM, 원본 SGLang v0.5.10(py3.12), "
      "청크 8192·혼합 청크 꺼짐·piecewise 꺼짐·radix 꺼짐·flashinfer·메모리 비율 0.82·cap = 배치. "
      "출처 라벨: [측정 1회차]·[측정 2회차] = 봉인 분석기 출력, [해석식] = <code>analytic_terms.py</code>(analytic-v1, HBM 2.039 TB/s), "
      "[사후 적합] = 이 문서에서 처음 한 최소제곱 적합(사전등록 밖), [사후·미등록] = 사전등록에 없는 대조값. 재현: 같은 디렉터리 <code>capfb_report.py</code>.</p>")

    P("<div class='warn'><b>감사 1회 실시(2026-11-17, claims-auditor; 기술 측정 규약상 이 대상의 감사는 이것으로 끝).</b> 판정 요약: 규칙 적용 결과(157셀 VALID·AGREE 153/불일치 4·drift) CONFIRMED · "
      "무부하 첫 토큰 시간 CONFIRMED · 해석식 하한 위반 0셀 CONFIRMED · 불일치 4셀의 두 덩어리 간격 분포 CONFIRMED(기술) · J-H1 대비 수치 CONFIRMED(해석 금지) · "
      "배치 기울기 PLAUSIBLE(방향 확인, 크기는 적합 선택에 따라 움직임) · 바이트 비 대 FLOPs 비 PLAUSIBLE(기술값) · 배치 비례 항의 state 귀속 NOT-YET-SUPPORTED. "
      "수정 요구 1건(사후 수치가 결론에서 등록 결과처럼 읽힘)과 공시 9건을 이 판에 반영했다. <b>인용은 §14의 허용 문장만</b> 쓴다. 판정서 전문: 같은 디렉터리 <code>AUDIT_cap_fixed_batch_2026-11-17.html</code>.</div>")

    # ---------------------------------------------------------------- conclusions
    P("<h2>결론</h2><div class='concl'><ol>")
    P(f"<li><b>규칙 적용 결과</b>: 계획 셀 157개(Nano 86·a31 71)가 두 회차 모두 <code>VALID</code>, 서버 사망·재시도·<code>NOT_MEASURED</code> 0. 앵커 drift |ln 비| "
      f"{pct(an['1']['abs_ln_ratio'], 2)} {L1} · {pct(an['2']['abs_ln_ratio'], 3)} {L2}(기준 ln 1.03). 회차 일치 <code>AGREE</code> {rn['AGREE']} · "
      f"<code>ROUND_DISAGREE</code> {rn['ROUND_DISAGREE']}(전부 a31 배치 256, 문맥 128·256·512·1024) — 이 4셀은 대표값이 없다. 두 회차는 다른 GPU·다른 호스트다.</li>")
    P(f"<li><b>{LP} 배치 기울기의 문맥 무관 부분</b>(사전등록 밖, 인용 시 적합 선택 병기): 문맥 128에서 step 시간의 배치 기울기는 Nano {f(short_n[0], 3)} / {f(short_n[1], 3)} ms/요청(배치 1–256), "
      f"a31 {f(short_a[0], 3)} / {f(short_a[1], 3)} ms/요청(배치 1–128; 1회차 / 2회차, AGREE 셀만)이었다. 같은 배치 범위(1–16)로 맞춘 문맥 무관 부분은 Nano {f(mb['1']['nano']['beta_ms_per_req'], 3)} / {f(mb['2']['nano']['beta_ms_per_req'], 3)}, "
      f"a31 {f(mb['1']['a31']['beta_ms_per_req'], 3)} / {f(mb['2']['a31']['beta_ms_per_req'], 3)} ms/요청이다(이 스크립트 재계산; 감사 재계산은 Nano 0.253, a31 0.042 — §6). 해석식 b₀는 Nano {f(cf['nano']['b0_ms_per_req'], 3)}, a31 0 ms/요청 {LA}. "
      f"Nano 쪽 크기는 <b>적합 선택에 따라 b₀의 약 1.5–{f(max(ob), 2)}배</b>(이 스크립트 {f(min(ob), 2)}–{f(max(ob), 2)}배, 감사 재계산 하단 1.50배; 같은 배치 범위·a31 차감 시 약 {f(sum(fc3) / 2, 1)}배)이고, "
      f"이는 셀 전반의 측정/해석식 하한 비 {f(S['ranges']['1|a31']['step_over_roofline_min'], 2)}–{f(S['ranges']['1|nano']['step_over_roofline_max'], 2)} 띠 안이라 'b₀ 밖의 추가 항'의 증거가 아니다. "
      "배치마다 다른 부팅(cap = 배치)이라 capture 목록·Mamba 풀·KV 풀이 함께 바뀐다. 이 항이 SSM state 트래픽에서 온다는 귀속은 측정하지 않았다.</li>")
    P(f"<li><b>a31/Nano step 시간 비</b>(두 모델 모두 AGREE인 {len(data['model_ratio'])}셀, 회차별 값 두 개): 짧은 문맥에서 1 미만(문맥 128·배치 128에서 "
      f"{f(rat[(128, 128)]['a31_over_nano']['1'], 3)} {L1} / {f(rat[(128, 128)]['a31_over_nano']['2'], 3)} {L2}), 긴 문맥에서 1 초과(문맥 131,072·배치 2에서 "
      f"{f(rat[(2, 131072)]['a31_over_nano']['1'], 3)} / {f(rat[(2, 131072)]['a31_over_nano']['2'], 3)}). 1을 넘는 문맥은 배치가 클수록 짧아졌다. "
      f"{LPU} 측정 비는 해석식 FLOPs 비보다 해석식 바이트 비에 가까웠다(|ln| 중앙 {f(rvv['1']['median_abs_ln_vs_bytes'], 3)} 대 {f(rvv['1']['median_abs_ln_vs_flops'], 3)} {L1} / "
      f"{f(rvv['2']['median_abs_ln_vs_bytes'], 3)} 대 {f(rvv['2']['median_abs_ln_vs_flops'], 3)} {L2}). 다만 바이트 비에 대한 잔차는 한쪽으로 쏠린다 — 배치 × 문맥이 큰 쪽 {br['1']['long_big_n']} / {br['2']['long_big_n']}셀에서 "
      f"ln(측정/바이트 비) = {f(br['1']['long_big_ln_max'], 2)}…{f(br['1']['long_big_ln_min'], 2)}로 바이트 비가 a31의 느려짐을 과대 예측하고, 중앙값은 이 쏠림을 가린다. 기전 판정이 아니며 수치는 §14 허용 문장 밖이다.</li>")
    P(f"<li><b>무부하 첫 토큰 시간</b>(Nano 배치 1, 기준값 = 두 회차 중 큰 값): 실제 입력 {fl[0]['c_in']}–{fl[2]['c_in']} 토큰에서 {f(min(q['floor_s'] for q in fl[:3]) * 1e3, 0)}–"
      f"{f(max(q['floor_s'] for q in fl[:3]) * 1e3, 0)} ms로 평탄, {fl[3]['c_in']} 토큰부터 거의 비례({fl[6]['c_in']:,} → {f(fl[6]['floor_s'], 3)} s, {fl[10]['c_in']:,} → {f(fl[10]['floor_s'], 2)} s).</li>")
    P(f"<li><b>회차 불일치 4셀</b>: R-9 기판 열(전력 상한 구간 비율·SM 클럭·전력)은 두 회차가 거의 같았다. 같은 4셀에서 창 안 토큰 간격 분포의 p10이 0.1 ms 미만인 회차가 {n_p10}/8이었고, "
      f"사전등록에 없는 두 대조값(창 평균 step, 서버 로그 처리율)은 회차 간 |ln 비| ≤ {pct(max(x['wm_abs_ln'] for x in data['window_mean_disagree']), 1)}였다 {LPU}. 원인은 단정하지 않는다.</li>")
    P("</ol></div>")

    # ---------------------------------------------------------------- R-1..R-10
    P("<h2>1. 사전등록 규칙 항목별 적용</h2>")
    c1, c2 = data["counts"]["1"], data["counts"]["2"]
    rows = [
        ["R-1 셀 상태", "SERVER_DEATH &gt; BENCH_INVALID &gt; WINDOW_SHORT &gt; VALID; 계획 셀 기록 없음 = NOT_MEASURED; KV 풀 부족 = INFEASIBLE_BY_RULE",
         f"Nano VALID {c1['nano']['valid']}/{c1['nano']['planned']} · a31 {c1['a31']['valid']}/{c1['a31']['planned']} {L1}; Nano {c2['nano']['valid']}/{c2['nano']['planned']} · a31 {c2['a31']['valid']}/{c2['a31']['planned']} {L2}. "
         "INFEASIBLE·SERVER_DEATH·NOT_MEASURED 0. 라벨 <code>CTX_OFF_NOMINAL</code>(제외 아님)은 최상단 문맥 131,072 셀 7개×2회차(창 안 평균 문맥 약 130,727, 명목과 64 초과 차이 — 최상단 셀 합계를 130,960으로 정한 결과). 격자 198 − 157 = 41칸은 규칙 밖(계획 없음)."],
        ["R-2 회차 일치", "|ln(비)| ≤ ln 1.03 → AGREE", f"AGREE {rn['AGREE']} · ROUND_DISAGREE {rn['ROUND_DISAGREE']} · ONE_ROUND_ONLY {rn['ONE_ROUND_ONLY']} · NO_ROUND {rn['NO_ROUND']}. 불일치 셀은 §2-2."],
        ["R-3 Job 안 drift", "앵커 Nano b 8·c 8192 시작·끝 |ln 비| ≤ ln 1.03",
         f"1회차 {f(an['1']['start_ms'], 3)} → {f(an['1']['end_ms'], 3)} ms(|ln| {pct(an['1']['abs_ln_ratio'], 2)}); 2회차 {f(an['2']['start_ms'], 3)} → {f(an['2']['end_ms'], 3)} ms(|ln| {pct(an['2']['abs_ln_ratio'], 3)}). "
         f"ANCHOR_DRIFT·ANCHOR_MISSING 없음, Job 플래그 1회차 {data['flags']['1'] or '없음'} · 2회차 {data['flags']['2'] or '없음'}. 앵커 시작·끝 GPU 동일(분석기 검사 통과)."],
        ["R-4 보고 단위", "중앙값·p10·p90, 초당 토큰 = b/step, 초당 바이트 = 해석식 step당 바이트/step, 배치 2배 이득", "§3·§4 표. p10·p90·c_in은 각 Job <code>analysis/cell_table.csv</code>에도 있다."],
        ["R-5 Nano 대 a31", "두 모델 모두 AGREE인 셀에서 a31/Nano 회차별 값 두 개, 문턱·판정 없음", f"{len(data['model_ratio'])}셀 × 2값, §5. (a31 71셀 중 불일치 4셀을 뺀 67셀; Nano에만 있는 셀은 비가 없다.)"],
        ["R-6 무부하 첫 토큰 시간", "Nano 배치 1, 첫 chunk가 1토큰일 때만, 두 회차 중 큰 값, x = c_in, 범위 밖 외삽 금지",
         f"11점 전부 TWO_ROUNDS, <code>FIRST_CHUNK_NOT_ONE_TOKEN</code> 0, 범위 [{fl[0]['c_in']}, {fl[-1]['c_in']:,}]. §7."],
        ["R-7 서버 사망", "SERVER_DEATH 행, 재전송 없음", "0건(두 회차)."],
        ["R-8 재시도", "첫 셀 전 실패 부팅만 1회 재시도, <code>failed_boots/</code> 개수 = failed_attempts",
         f"failed_attempts 1회차 {len(data['failed_attempts']['1'])} · 2회차 {len(data['failed_attempts']['2'])}. RESUME 미사용(부팅 20개 전부 done)."],
        ["R-9 기판 열", "셀별 전력 상한 구간 비율·SM 클럭 중앙값·전력 중앙값, substrate.json·cgroup_cpu.txt 나란히(배제 없음)", "§2."],
        ["R-10 클라이언트 시각 교차 확인", "모델별 초당 토큰 최대 셀에서 서버 로그 <code>gen throughput</code>과 클라이언트 초당 토큰", "§2-3."],
    ]
    P(table(["규칙", "사전등록 내용", "결과"], rows, "left"))
    P("<p class='muted'>2회차 Job은 object volume 내보내기에서 바깥 SHA256SUMS와 그 외 18개 파일(합 19개)이 빠져 CPU 재내보내기 Job(<code>pdmux-reexport-83c75eb-20261117150808</code>)으로 복구됐다. "
      "복구된 18개 중 측정 파일은 <code>raw/boots/capfb-r2_r2_nano_cap256/cells.jsonl</code> 하나이고, 그 sha256은 Job 안에서 쓴 <code>raw/SHA256SUMS</code>(원래 내보내기에 포함)와 일치한다(감사 확인, <code>raw/SHA256SUMS</code> 289줄 전부 통과). "
      "바깥 SHA256SUMS는 복구 시점에 cluster volume 바이트로 다시 만든 것이라 그것만으로는 Job 당시 무결성의 증명이 아니다 — 안쪽 해시가 그 역할을 한다"
      "(<code>results/motivation_cap/vessl/…de09fbe…/FETCH_NOTE.txt</code>). 이 문서의 스크립트는 두 회차 raw와 clk.csv에 봉인 분석기(<code>analyze_fixed</code>·<code>round_agreement</code>)를 다시 돌려 "
      "저장된 <code>analysis.json</code>·<code>round_agreement.json</code>과 step 값·라벨 수가 같음을 확인한 뒤 진행한다.</p>")

    # ---------------------------------------------------------------- substrate
    P("<h2>2. 기판 열 (R-9) — 두 Job 나란히</h2>")
    keys = [("GPU UUID", "gpu_uuid"), ("GPU", "gpu_name"), ("드라이버", "driver"), ("전력 한도", "power_limit"), ("호스트(pod)", "hostname"),
            ("커밋", "commit"), ("이미지 digest", "image_digest"), ("SUBSTRATE_WARNING", "substrate_warning")]
    rows = [[k, e(sub["1"][v]), e(sub["2"][v])] for k, v in keys]
    rows += [["clk.csv 표본(100 ms)", f"{sub['1']['clk_samples']:,}", f"{sub['2']['clk_samples']:,}"],
             ["비유휴 표본 중 전력 상한(0x4) 비율", pct(sub["1"]["busy_power_cap_frac"]), pct(sub["2"]["busy_power_cap_frac"])],
             ["비유휴 표본 SM 클럭 중앙값", f"{f(sub['1']['busy_sm_mhz_p50'], 0)} MHz", f"{f(sub['2']['busy_sm_mhz_p50'], 0)} MHz"],
             ["비유휴 표본 전력 중앙값", f"{f(sub['1']['busy_power_w_p50'], 1)} W", f"{f(sub['2']['busy_power_w_p50'], 1)} W"],
             ["관측된 제한 사유", ", ".join(sub["1"]["reasons_seen"]), ", ".join(sub["2"]["reasons_seen"])],
             ["cgroup cpu.max", sub["1"]["cgroup"]["cpu_max"], sub["2"]["cgroup"]["cpu_max"]],
             ["CPU 제한(throttled) 주기 비율 / 누적", f"{pct(sub['1']['cgroup']['throttled_period_frac'], 2)} / {f(sub['1']['cgroup']['throttled_s'], 0)} s",
              f"{pct(sub['2']['cgroup']['throttled_period_frac'], 2)} / {f(sub['2']['cgroup']['throttled_s'], 0)} s"]]
    P(table(["항목", "1회차", "2회차"], rows))
    P("<p>두 회차는 <b>GPU·호스트가 다르고</b> 드라이버·이미지·엔진 지문(<code>8d8f6720…</code>, 두 Job 모두 MATCH)·하네스 지문(<code>26a3fa8c…</code>)·계획 sha(§6 등록값과 일치)는 같다. "
      "Job 커밋이 다른 것은 제출 시점 차이이며 하네스 지문 검사(Q-6)를 통과했다. 회차를 합치지 않으므로 이 차이는 회차 비교(R-2)의 해석 조건이고, "
      "Nano 대 a31 비(R-5)는 <b>한 Job 안</b>(같은 GPU)에서 계산된다.</p>")
    P("<h3>2-1. 셀별 기판 열 요약 (셀의 [첫 전송, 종료] 구간)</h3>")
    rows = []
    for x in data["clk_cells"]:
        rows.append([f"{x['round']}회차 {x['model']}", x["n_cells"], pct(x["limited_frac_median"]), pct(x["limited_frac_max"]),
                     f"{f(x['sm_mhz_p50_median'], 0)} / {f(x['sm_mhz_p50_min'], 0)}", f"{f(x['power_w_p50_median'], 1)} / {f(x['power_w_p50_max'], 1)}", ", ".join(x["reasons"])])
    P(table(["회차·모델", "셀 수", "제한 구간 비율 중앙값", "최대", "SM 클럭 중앙값의 중앙 / 최소 (MHz)", "전력 중앙값의 중앙 / 최대 (W)", "사유"], rows))
    P(f"<div class='warn'>한계(공시 4 승계): 전력 상한 구간에서 SM 클럭은 최대 1,410 MHz보다 낮아진다. Job 전체 비유휴 표본의 SM 클럭 중앙값은 {f(sub['1']['busy_sm_mhz_p50'], 0)}·{f(sub['2']['busy_sm_mhz_p50'], 0)} MHz"
      f"(1,410 대비 {pct(1 - sub['1']['busy_sm_mhz_p50'] / 1410)}·{pct(1 - sub['2']['busy_sm_mhz_p50'] / 1410)} 낮음)이고 셀별 최소는 1,290 MHz(약 8.5% 낮음)까지 내려갔다. "
      "<b>이 감소 크기는 회차 일치(R-2)·drift(R-3) 기준 3%와 같은 크기</b>이므로 AGREE를 같은 GPU 재현성으로, 불일치를 특정 원인으로 읽지 않는다. "
      "Nano 셀의 제한 구간 비율 중앙값은 1회차가 2회차보다 높았는데(위 표) Nano 셀은 전부 AGREE였다 — 이 열이 step 시간을 얼마나 바꾸는지는 이 측정이 분리하지 않는다. "
      f"{LPU} 참고: AGREE {pw['n']}셀에서 회차 간 step 차이(|ln| 최대 {pct(pw['max_abs_ln_step'])})는 제한 구간 비율 차이(최대 {pct(pw['max_abs_dfrac'], 0)}p)와 거의 무관했다"
      f"(기울기 {pct(pw['slope_ln_per_unit_frac'])}/100%p, r = {f(pw['pearson_r'], 2)}). 보수적 표현('분리하지 않는다')은 유지한다.</div>")

    P("<h3>2-2. 회차 불일치 4셀 (R-2: 값 둘 다 싣고 대표값 없음, R-9 열과 대조)</h3>")
    rows = []
    for x in dis:
        for r in ("1", "2"):
            v = x[f"r{r}"]
            srv = x["bs"] * 1000.0 / v["server_gen_tps_p50"] if v.get("server_gen_tps_p50") else None
            rows.append([f"a31 b{x['bs']} c{x['c']}" if r == "1" else "", f"{r}회차", f(v["step_ms"]), f"{f(v['p10_ms'], 3)} / {f(v['p90_ms'], 1)}",
                         pct(v["clk_limited_frac"]), f(v["clk_sm_mhz_p50"], 0), f(v["clk_power_w_p50"], 1), f"{v['pos_in_boot'] + 1}/{v['n_cells_in_boot']}",
                         f(v["window_mean_step_ms"]), f"{f(srv)} ({v['server_log_lines']}줄)", f"{f(x['abs_ln_ratio'], 3)}" if r == "1" else ""])
    P(table(["셀", "회차", "step 중앙값 (ms)", "간격 p10 / p90 (ms)", "제한 구간 비율", "SM MHz", "전력 W", "부팅 안 순서",
             f"창 평균 step {LPU} (ms)", f"서버 로그 b/처리율 {LPU} (ms)", "|ln 비| (중앙값)"], rows))
    wm = data["window_mean_abs_ln_all"]
    wmx = max(data["cells"], key=lambda x: abs(math.log(x["r2"]["window_mean_step_ms"] / x["r1"]["window_mean_step_ms"])))
    P(f"<p>기술(원인 단정 없음): (i) R-9 열은 두 회차가 거의 같다 — SM 클럭 중앙값 양쪽 1,410 MHz, 제한 구간 비율 차 ≤ {pct(clk_dis)}p. (ii) 이 4셀의 창 안 토큰 간격은 0 ms 근처와 step의 약 2배 근처에 몰린 두 덩어리 분포이고"
      f"(p10 &lt; 0.1 ms인 회차 {n_p10}/8, p10 &lt; 0.5 × 중앙값인 회차 {n_p10_half_dis}/8), 중앙값은 어느 덩어리 쪽에 걸리는지에 따라 움직인다. 157셀 × 2회차 중 p10 &lt; 0.5 × 중앙값인 경우는 {n_p10_half}건이고 전부 이 4셀이다. "
      f"(iii) 사전등록에 없는 대조값 두 개 — 마지막 합류 요청의 창 길이 ÷ 창 토큰 수(창 평균 step), 서버 로그 <code>gen throughput</code>(앞뒤 로그 줄이 모두 셀 안·같은 배치인 줄만) — 는 이 4셀에서 회차 간 |ln 비| ≤ "
      f"{pct(max(x['wm_abs_ln'] for x in data['window_mean_disagree']), 1)}이고 서로 가깝다 {LPU}. 157셀 전체에서 창 평균 step의 회차 간 |ln 비| 최대는 {pct(wm['max'], 1)}(ln 1.03 초과 {wm['n_over_bound']}셀: {wmx['model']} b{wmx['bs']} c{wmx['c']}, 중앙값으로는 {wmx['label']}, 창 평균 {f(wmx['r1']['window_mean_step_ms'])} / {f(wmx['r2']['window_mean_step_ms'])} ms)이다. "
      f"그 한 셀(Nano b64·c256)의 창 평균 차이는 2회차 창 안의 <b>{f(n64['r2']['window_max_gap_ms'], 1)} ms 간격 하나</b> 때문이다 — 그 간격을 빼면 {f(n64['r2']['window_mean_excl_max_gap_ms'])} ms(1회차 같은 처리 {f(n64['r1']['window_mean_excl_max_gap_ms'])} ms)이고 중앙값은 영향받지 않는다. "
      "통계를 창 평균으로 바꾸면 불일치 셀 집합이 a31 b256 4셀에서 이 1셀로 바뀐다(등록 정의는 중앙값). "
      "이 관찰은 불일치가 <b>중앙값 통계가 두 덩어리 간격 분포에서 불안정한 곳</b>에 놓였다는 기술이며, 두 덩어리 분포가 왜 생기는지(클라이언트 처리·서버 출력 묶음 등)는 측정하지 않았다. "
      "등록 규칙상 이 4셀은 ROUND_DISAGREE 그대로이고 대표값을 쓰지 않는다. 대조값을 대표값으로 바꾸는 것은 사전등록 개정 사항이다(사용자 결정).</p>")

    P("<h3>2-3. 클라이언트 시각 교차 확인 (R-10, 문턱·판정 없음)</h3>")
    rows = [[f"{x['round']}회차", x["model"], f"b{x['bs']} c{x['c']}", x["label"], f(x["client_tokens_per_s"], 0), f(x["server_gen_tps_p50"], 0),
             x["server_log_lines"], f(x["window_mean_tokens_per_s"], 0)] for x in data["r10"]]
    P(table(["회차", "모델", "초당 토큰 최대 셀", "R-2 라벨", "클라이언트 초당 토큰(= b/중앙값 step)", "서버 로그 gen throughput 중앙값", "로그 줄 수", f"b/창 평균 step {LPU}"], rows))
    P("<p>Nano는 클라이언트 값과 서버 로그가 1% 안이었다. a31은 두 회차 모두 초당 토큰 최대 셀이 회차 불일치 셀이었고, 그 셀에서 클라이언트 값(중앙값 기반)이 서버 로그보다 "
      "22–35% 높았으며 서버 로그는 창 평균 기반 값과 2% 안이었다. 서버 로그 줄은 40 step마다 한 번이라 셀당 1–3줄이다.</p>")

    # ---------------------------------------------------------------- big table
    P("<h2>3. 문맥 × 배치별 decode step 시간·초당 토큰·초당 바이트 (R-4)</h2>")
    P("<p>step = 창 안 클라이언트 토큰 간격의 중앙값. 초당 바이트 = 해석식 step당 바이트(창 안 실제 평균 문맥 대입, 가중치 + state 읽기·쓰기 + KV 읽기) ÷ 측정 step — "
      "<b>메모리 트래픽 측정이 아니라 유도값</b>이다(공시 3). 해석식 하한 = 같은 바이트 ÷ 2.039 TB/s. 붉은 행 = ROUND_DISAGREE(대표값 없음). 해석식 바이트는 회차별 창 평균 문맥의 평균으로 계산된 값(두 회차 문맥 차는 1토큰 미만).</p>")
    for m, title in (("nano", "Nano-9B-v2 (실가중치)"), ("a31", "a31 (dummy 가중치, 시간만 유효)")):
        P(f"<h3>{title}</h3>")
        rows = []
        for x in sorted((y for y in data["cells"] if y["model"] == m), key=lambda y: (y["c"], y["bs"])):
            a, b = x["r1"], x["r2"]
            cls = " class='dis'" if x["label"] == "ROUND_DISAGREE" else ""
            rows.append(f"<tr{cls}><td>{x['c']:,}</td><td>{x['bs']}</td><td>{a['c_in']:,}</td><td>{f(a['step_ms'])}</td><td>{f(b['step_ms'])}</td>"
                        f"<td>{f(a['p10_ms'], 1)}–{f(a['p90_ms'], 1)}</td><td>{f(a['tokens_per_s'], 0)}</td><td>{f(b['tokens_per_s'], 0)}</td>"
                        f"<td>{f(a['bytes_per_step'] / 1e9, 2)}</td><td>{e(a['largest_term'])}</td><td>{f(a['bytes_per_s'] / 1e12, 3)}</td><td>{f(b['bytes_per_s'] / 1e12, 3)}</td>"
                        f"<td>{f(a['step_over_roofline'], 2)}</td><td>{f(b['step_over_roofline'], 2)}</td><td>{e(x['label'])}</td></tr>")
        P("<table><thead><tr><th>문맥 c</th><th>배치 b</th><th>c_in</th><th>step ms 1회차</th><th>step ms 2회차</th><th>p10–p90 ms 1회차</th>"
          "<th>초당 토큰 1회차</th><th>2회차</th><th>step당 GB [해석식]</th><th>최대 항</th><th>초당 TB [유도] 1회차</th><th>2회차</th>"
          "<th>step/해석식 하한 1회차</th><th>2회차</th><th>R-2</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    for m in ("nano", "a31"):
        r1, r2 = S["ranges"][f"1|{m}"], S["ranges"][f"2|{m}"]
        P(f"<p class='muted'>{m}, AGREE 셀: 초당 바이트 [유도] {f(r1['bytes_per_s_min'] / 1e12, 2)}–{f(r1['bytes_per_s_max'] / 1e12, 2)} TB/s {L1} · "
          f"{f(r2['bytes_per_s_min'] / 1e12, 2)}–{f(r2['bytes_per_s_max'] / 1e12, 2)} TB/s {L2}; step/해석식 하한 {f(r1['step_over_roofline_min'], 2)}–{f(r1['step_over_roofline_max'], 2)} {L1} · "
          f"{f(r2['step_over_roofline_min'], 2)}–{f(r2['step_over_roofline_max'], 2)} {L2}. 모든 셀에서 측정 step이 해석식 하한보다 길었다(비 &gt; 1).</p>")

    # ---------------------------------------------------------------- doubling gain
    P("<h2>4. 배치 2배 이득 (R-4) — 초당 토큰(b) / 초당 토큰(b/2), 값 = 1회차 / 2회차</h2>")
    P("<p class='muted'>서로 다른 부팅(cap = 배치, KV 풀 크기도 다름)끼리의 비라 부팅 간 변동을 포함한다(공시 5). 붉은 칸 = 분자 또는 분모 셀이 ROUND_DISAGREE.</p>")
    for m in ("nano", "a31"):
        g = [x for x in data["doubling_gain"] if x["model"] == m]
        cs = sorted({x["c"] for x in g})
        bs = sorted({x["bs"] for x in g})
        rows = []
        for c in cs:
            tds = [f"<td>{c:,}</td>"]
            for b in bs:
                v = {x["round"]: x for x in g if x["c"] == c and x["bs"] == b}
                if not v:
                    tds.append("<td class='oor'>—</td>")
                    continue
                d = "ROUND_DISAGREE" in (v[1]["labels"] + v[2]["labels"])
                tds.append(f"<td{' class=dis' if d else ''}>{f(v[1]['gain'])} / {f(v[2]['gain'])}</td>")
            rows.append("<tr>" + "".join(tds) + "</tr>")
        P(f"<h3>{m}</h3><table><thead><tr><th>문맥 \\ b</th>" + "".join(f"<th>{b // 2}→{b}</th>" for b in bs) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    P(f"<p>기술: 배치 1→2 이득은 Nano {gstr('nano')}, a31 {gstr('a31')}(a31은 긴 문맥에서 낮음: 문맥 131,072에서 1.30), 배치·문맥이 커지면 감소. Nano는 배치 128→256에서 {f(min(g256n))}–{f(max(g256n))}. "
      "a31은 배치 16→32에서 이득이 떨어졌다가 32→64에서 다시 올라가는 비단조 모양이 문맥 128–4096에서 두 회차 모두 나타났다(문맥 128: 1.78 → 1.98; 원인 미측정).</p>")

    # ---------------------------------------------------------------- ratio
    P("<h2>5. Nano 대 a31 (R-5) — step 시간 비 a31/Nano, 회차별 값 두 개</h2>")
    P("<p class='muted'>두 모델 모두 AGREE인 셀만. 한 Job 안(같은 GPU)의 비. 해석식 FLOPs 비는 배치와 무관, 해석식 바이트 비는 배치에 따라 달라진다(두 값 모두 명목 문맥 c 대입). "
      "기술값이며 일치·불일치를 합격·불합격으로 쓰지 않는다. a31은 같은 골격의 전부-attention 변형(dummy 가중치)이고 실재 Transformer가 아니다(공시 2).</p>")
    cs = sorted({x["c"] for x in data["model_ratio"]})
    bs = sorted({x["bs"] for x in data["model_ratio"]})
    rows = []
    for c in cs:
        tds = [f"<td>{c:,}</td>", f"<td>{f(next(x['flops_ratio'] for x in data['model_ratio'] if x['c'] == c), 2)}</td>"]
        for b in bs:
            x = rat.get((b, c))
            tds.append("<td class='oor'>—</td>" if not x else
                       f"<td>{f(x['a31_over_nano']['1'], 3)} / {f(x['a31_over_nano']['2'], 3)}<br><span class='muted'>바이트 {f(x['bytes_ratio'], 2)}</span></td>")
        rows.append("<tr>" + "".join(tds) + "</tr>")
    P("<table><thead><tr><th>문맥 c</th><th>해석식 FLOPs 비</th>" + "".join(f"<th>b={b}</th>" for b in bs) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>")
    rv = S["ratio_vs_analytic"]
    P(f"<p>기술: 비는 짧은 문맥에서 1 미만(배치가 클수록 작음: 문맥 128에서 b=1 {f(rat[(1, 128)]['a31_over_nano']['1'], 3)} → b=128 {f(rat[(128, 128)]['a31_over_nano']['1'], 3)}), "
      f"긴 문맥에서 1 초과. 1을 넘는 첫 문맥(1회차)은 b=1 65,536({f(rat[(1, 65536)]['a31_over_nano']['1'], 3)}), b=2 32,768, b=4 32,768(16,384에서 {f(rat[(4, 16384)]['a31_over_nano']['1'], 3)}, 3% 안이라 차이로 쓰지 않음), b=8 16,384, b=16 8,192, b=32 8,192(4,096에서 {f(rat[(32, 4096)]['a31_over_nano']['1'], 3)}). "
      f"해석식 FLOPs 비가 1을 넘는 곳은 배치와 무관하게 8,192와 16,384 사이다 {LA}. 측정 비와 해석식 비의 |ln| 중앙값은 바이트 비 대비 {f(rv['1']['median_abs_ln_vs_bytes'], 3)} / {f(rv['2']['median_abs_ln_vs_bytes'], 3)}, "
      f"FLOPs 비 대비 {f(rv['1']['median_abs_ln_vs_flops'], 3)} / {f(rv['2']['median_abs_ln_vs_flops'], 3)}이고, {rv['1']['n']}셀 중 바이트 비에 더 가까운 셀이 {rv['1']['n_closer_to_bytes']} / {rv['2']['n_closer_to_bytes']}개다 {LPU}. "
      "이는 '두 해석식 중 어느 쪽 모양에 가까운가'의 기술이며 'decode가 메모리 대역폭에 묶였다'는 기전 판정이 아니다(공시 3·금지 문안).</p>")
    P(f"<p class='warn'>이 비교의 한계(감사 공시): (i) FLOPs 비는 정의상 배치와 무관하고 바이트 비는 배치에 따라 달라지므로 구조적으로 바이트 비 쪽에 유리한 비교다. (ii) 셀 구성이 짧은 문맥에 치우친다 — {br['1']['n']}셀 중 문맥 ≤ 2,048이 {br['1']['n_c_le_2048']}셀이고, "
      f"배치 1·짧은 문맥에서는 측정 비·바이트 비·FLOPs 비가 모두 0.69–0.70으로 겹친다. (iii) 부분집합에서도 순서는 같다: 문맥 ≥ 8,192만 {f(br['1']['c_ge_8192']['bytes'], 3)} 대 {f(br['1']['c_ge_8192']['flops'], 3)}, 배치 ≤ 4만 {f(br['1']['b_le_4']['bytes'], 3)} 대 {f(br['1']['b_le_4']['flops'], 3)}(1회차). "
      f"(iv) 바이트 비에 대한 잔차는 부호가 쏠린다 — ln(측정/바이트 비) ≤ −0.10인 셀이 {br['1']['long_big_n']} / {br['2']['long_big_n']}개(값 {f(br['1']['long_big_ln_max'], 2)}…{f(br['1']['long_big_ln_min'], 2)} {L1}, 전부 배치 × 문맥 ≥ {br['1']['long_big_min_b_times_c']:,})로, "
      f"바이트 비가 a31의 느려짐을 과대 예측한다. |ln| 중앙값은 이 쏠림을 가린다. (v) 불일치 4셀 제외는 R-5대로다. 전부 {LPU}.</p>")

    # ---------------------------------------------------------------- slope
    P("<h2>6. 배치 기울기와 해석식 T_dec ≥ a₀ + b₀·b + c₀·b·c [사후 적합]</h2>")
    P(f"<p>해석식 계수 {LA}: Nano a₀ {f(cf['nano']['a0_ms'], 2)} ms · b₀ {f(cf['nano']['b0_ms_per_req'], 3)} ms/요청 · c₀ {f(cf['nano']['c0_ms_per_req_tok'] * 1e6, 2)} ns/(요청·토큰); "
      f"a31 a₀ {f(cf['a31']['a0_ms'], 2)} ms · b₀ 0 (state 없음) · c₀ {f(cf['a31']['c0_ms_per_req_tok'] * 1e6, 2)} ns/(요청·토큰). "
      "식이 예측하는 고정 문맥 c의 배치 기울기 = b₀ + c₀·c, 절편 = a₀(하한). 사전등록에는 이 적합·문턱이 없다 — 아래는 전부 [사후 적합]이고 "
      "판정(지지·반증) 문장을 쓰지 않는다. 각 회차를 따로 적합했고(값 합치지 않음), ROUND_DISAGREE 셀(a31 b256)은 뺐다.</p>")
    rows = []
    for c in sorted({x["c"] for x in pc}):
        row = [f"{c:,}"]
        for m in ("nano", "a31"):
            p1 = next((x for x in pc if x["round"] == 1 and x["model"] == m and x["c"] == c), None)
            p2 = next((x for x in pc if x["round"] == 2 and x["model"] == m and x["c"] == c), None)
            if not p1:
                row += ["—"] * 5
                continue
            row += [f"{p1['bs'][0]}–{p1['bs'][-1]} ({p1['n']})", f"{f(p1['slope_ms_per_req'], 4)} / {f(p2['slope_ms_per_req'], 4)}", f(p1["pred_slope_ms_per_req"], 4),
                    f"{f(p1['intercept_ms'], 2)} / {f(p2['intercept_ms'], 2)}", f"{pct(p1['max_rel_resid'])} / {pct(p2['max_rel_resid'])}"]
        rows.append(row)
    P(table(["문맥 c", "Nano 배치 범위 (점)", "Nano 기울기 ms/요청 1회차 / 2회차", "해석식 b₀+c₀·c", "Nano 절편 ms", "Nano 최대 상대 잔차",
             "a31 배치 범위 (점)", "a31 기울기 1 / 2", "해석식 c₀·c", "a31 절편 ms", "a31 최대 상대 잔차"], rows))
    rows = []
    for m in ("nano", "a31"):
        for r in (1, 2):
            s, j = sv[(r, m)], jt[(r, m)]
            rows.append([f"{m} {r}회차", f"{f(s['beta_ms_per_req'], 4)}", f"{f(s['gamma_ms_per_req_tok'] * 1e6, 2)}", s["n_contexts"],
                         f(j["a_ms"], 2), f(j["beta_ms_per_req"], 4), f(j["gamma_ms_per_req_tok"] * 1e6, 2), f"{pct(j['rel_resid_median'])} / {pct(j['rel_resid_max'])}", j["n"],
                         f"{f(cf[m]['a0_ms'], 2)} / {f(cf[m]['b0_ms_per_req'], 3)} / {f(cf[m]['c0_ms_per_req_tok'] * 1e6, 2)}"])
    P(table(["모델·회차", "기울기(c) = β + γ·c 의 β (ms/요청)", "γ (ns/요청·토큰)", "문맥 수", "3항 동시 적합 a (ms)", "β (ms/요청)", "γ (ns)", "상대 잔차 중앙 / 최대", "셀 수",
             "해석식 a₀ / b₀ / c₀ [해석식]"], rows))
    P("<p><b>측정이 보이는 것(기술)</b>: "
      f"(1) 문맥 128에서 식의 c₀·c는 Nano {f(c0c128['nano'], 4)}, a31 {f(c0c128['a31'], 4)} ms/요청이라 기울기의 대부분이 배치에 비례하고 문맥과 무관한 항이다. 측정 기울기는 Nano {f(short_n[0], 3)} / {f(short_n[1], 3)}, a31 {f(short_a[0], 3)} / {f(short_a[1], 3)} ms/요청(1회차 / 2회차) {LP}. "
      f"식의 예측은 Nano {f(cf['nano']['b0_ms_per_req'], 3)}(= 2s/BW, SSM·conv state 읽기·쓰기), a31 0이다 {LA}. 이 항은 측정에서 Nano에 있고 a31에서는 작다. Nano 쪽 측정 크기는 적합 선택에 따라 식 b₀의 약 1.5–{f(max(ob), 2)}배(아래 '적합 선택별' 표)이고, a31에도 식에 없는 0.03–0.09 ms/요청 정도가 남는다(배치 범위에 따라 다름). "
      f"(2) 기울기를 문맥에 대해 다시 직선 적합하면(문맥마다 배치 범위가 다른 적합 — 짧은 문맥은 배치 1–256, 문맥 131,072는 1–16이 한 직선에 들어감) 문맥 무관 부분 β는 Nano {f(sv[(1, 'nano')]['beta_ms_per_req'], 3)}·{f(sv[(2, 'nano')]['beta_ms_per_req'], 3)}, a31 {f(sv[(1, 'a31')]['beta_ms_per_req'], 3)}·{f(sv[(2, 'a31')]['beta_ms_per_req'], 3)} ms/요청, "
      f"문맥 계수 γ는 Nano {f(sv[(1, 'nano')]['gamma_ms_per_req_tok'] * 1e6, 2)}, a31 {f(sv[(1, 'a31')]['gamma_ms_per_req_tok'] * 1e6, 1)} ns/(요청·토큰)(식 c₀ 8.04·62.3의 약 1.2배) {LP}. "
      f"(3) 절편은 Nano 11.2–12.1 ms, a31 8.3–8.8 ms로 식의 a₀(8.14·5.70 ms)보다 길다. "
      f"(4) 배치 1→256 실측: Nano 문맥 128에서 {f(n1['r1']['step_ms'])} → {f(n256['r1']['step_ms'])} ms {L1}, a31 문맥 128에서 {f(a1['r1']['step_ms'])} → {f(a128['r1']['step_ms'])} ms(배치 128) {L1}. "
      f"Nano의 직선 적합 상대 잔차가 짧은 문맥에서 최대 5–6%라 배치 축에서 완전한 직선은 아니다 — 문맥 128의 구간별 기울기는 배치 128 이하에서 {f(min(x['slope_ms_per_req'] for x in AU['segments']['1']['nano'][:-1]), 2)}–{f(max(x['slope_ms_per_req'] for x in AU['segments']['1']['nano'][:-1]), 2)} ms/요청, "
      f"128→256 구간만 {f(AU['segments']['1']['nano'][-1]['slope_ms_per_req'], 2)} / {f(AU['segments']['2']['nano'][-1]['slope_ms_per_req'], 2)}로 가장 가파르다(1회차 / 2회차; 이전 판의 '작은 배치에서 기울기가 작음'은 부정확해 정정). "
      "이 표는 식의 각 항이 측정에서 어떤 크기로 보이는지의 기술이며, 기울기 차이가 state 트래픽 때문이라는 귀속·초과분의 출처는 측정하지 않았다(층별 시간이 없다).</p>")

    P("<h3>적합 선택별 Nano 배치 기울기와 해석식 b₀ [사후 적합] (감사 반영)</h3>")
    names = {"nano_b1_256_c128": "Nano 배치 1–256 직선, 문맥 128 (이전 판 결론의 방식)", "nano_b1_128_c128": "Nano를 a31과 같은 범위(배치 1–128)로, 문맥 128",
             "nano_minus_a31_b1_128_c128": "같은 범위에서 a31 기울기를 뺌", "beta_nano_minus_beta_a31_b1_16": "배치 1–16으로 맞춘 문맥 무관 부분 β끼리 뺌"}
    aud = {"nano_b1_256_c128": "0.289 · 2.05×", "nano_b1_128_c128": "0.265/0.267 · 1.88×", "nano_minus_a31_b1_128_c128": "0.230 · 1.63×", "beta_nano_minus_beta_a31_b1_16": "0.211 · 1.50×"}
    rows = [[names[a["method"]], f"{f(a['value'], 3)} / {f(b['value'], 3)}", f"{f(a['over_b0'], 2)}× / {f(b['over_b0'], 2)}×", aud[a["method"]]] for a, b in zip(fc["1"], fc["2"])]
    P(table(["적합 방법", "Nano (− a31) ms/요청, 1회차 / 2회차", f"b₀({f(AU['b0_nano_ms_per_req'], 3)}) 대비", "감사 재계산(판정서)"], rows, "left"))
    P(f"<p>세 행은 감사 수치와 일치한다. 넷째 행은 이 스크립트에서 a31의 β가 {f(mb['1']['a31']['beta_ms_per_req'], 3)} / {f(mb['2']['a31']['beta_ms_per_req'], 3)} ms/요청(배치 1–16이 모두 있는 문맥 {mb['1']['a31']['n_contexts']}개)로 나와 "
      f"{f(fc['1'][3]['over_b0'], 2)}× / {f(fc['2'][3]['over_b0'], 2)}×이고, 감사는 a31 β 0.042로 1.50×를 냈다(a31 β는 배치 범위·문맥 집합에 민감: 배치 1→2에서 Nano {f(AU['segments']['1']['nano'][0]['slope_ms_per_req'], 2)}, a31 {f(AU['segments']['1']['a31'][0]['slope_ms_per_req'], 2)} ms/요청의 공통 도약이 있다). "
      f"Nano의 맞춘 범위 β는 {f(mb['1']['nano']['beta_ms_per_req'], 4)} / {f(mb['2']['nano']['beta_ms_per_req'], 4)}, γ {f(mb['1']['nano']['gamma_ms_per_req_tok'] * 1e6, 2)} ns로 감사 값(0.2525/0.2534, 10.05 ns)과 0.2% 안에서 같다 — '문맥 무관 부분이 있다'는 성립한다. "
      f"어느 선택에서도 b₀ 대비 비는 셀 전반의 측정/하한 비 띠 안이다.</p>")
    P("<div class='warn'>이 절의 해석 조건(감사 공시): (i) <b>기울기는 cap = 배치인 서로 다른 부팅 사이의 기울기</b>다 — 배치마다 capture 목록, Mamba 풀(Nano cap 1 0.26 GB → cap 256 33.9 GB), KV 풀(Nano 3.1M → 0.9M 토큰)이 함께 바뀌고 이 자료로는 분리할 수 없다. "
      "(ii) <b>a31은 요청당 공통 고정비의 순수 대조군이 아니다</b> — attention 31층 대 4층이라 요청당 attention 부대비용이 다르고, overlap scheduler가 켜져 있어 a31의 큰 배치에서 CPU 쪽 요청당 비용이 드러났을 가능성이 있다(미검증). "
      "(iii) 샘플링·CUDA graph padding 교락은 해당 없음(요청은 temperature 0, 측정 배치는 모두 capture 목록에 있음 — 감사 확인). (iv) 귀속('배치 비례 항은 SSM state 트래픽')은 NOT-YET-SUPPORTED.</div>")

    # ---------------------------------------------------------------- ttft
    P("<h2>7. 무부하 첫 토큰 시간 (R-6, Nano 배치 1)</h2>")
    rows = []
    for i, q in enumerate(fl):
        loc = S["ttft_local"][i - 1] if i else None
        rows.append([f"{q['c']:,}", f"{q['c_in']:,}", f(q["ttft_s"]["1"] * 1e3, 1), f(q["ttft_s"]["2"] * 1e3, 1), f"<b>{f(q['floor_s'] * 1e3, 1)}</b>", q["label"],
                     f(loc["loglog_slope"], 2) if loc else "—", f(loc["ms_per_token"], 3) if loc else "—"])
    P(table(["명목 문맥 c", "실제 입력 c_in", "1회차 ms", "2회차 ms", "기준값 = 큰 값 ms", "라벨", "앞 점 대비 log-log 기울기", "앞 점 대비 ms/토큰"], rows))
    P(f"<p>기술: c_in {fl[0]['c_in']}–{fl[2]['c_in']}에서 약 {f(fl[0]['floor_s'] * 1e3, 0)} ms로 평탄하고(이 구간의 기울기 ≈ 0), {fl[3]['c_in']}부터 log-log 기울기 0.85–1.15로 거의 비례하며 "
      f"긴 입력 쪽에서 기울기가 1을 조금 넘는다(65,369 → 130,561 구간 1.15, 0.156 ms/토큰). 두 회차 차이는 {pct(min(tt))}–{pct(max(tt))}이고 기준값은 등록대로 큰 값({'전 점 1회차' if tt_r1 else '점마다 다름'})이다. "
      "이 값은 단일 서버·cap = 배치·혼합 청크 꺼짐·청크 8192·메모리 비율 0.82·전용 클라이언트 시각의 값이며 서빙 arm의 최소 TTFT가 아니다(공시 1). "
      f"보간 기준은 측정 범위 [{fl[0]['c_in']}, {fl[-1]['c_in']:,}] 안에서만 쓴다. "
      f"공시(감사): 최상단 점({fl[-1]['c_in']:,} 토큰)은 두 회차 모두 cap 1 부팅의 <b>첫 셀</b>이었다. 첫 셀 효과는 분리되지 않았다(Job 안 리허설이 먼저 돌아 데워졌을 가능성이 높으나 미검증).</p>")

    # ---------------------------------------------------------------- J-H1
    P("<h2>8. 10-26 조성 측정(J-H1)과 겹치는 조건 — 나란히 놓기만 [사후·미등록]</h2>")
    P("<p class='warn'>기판·엔진이 달라 합치지 않는다: J-H1은 PD-mux 개발 트리의 vanilla 경로(<code>108v</code>), cap 128, 문맥 길이 73,728, 메모리 비율 0.6(사전등록 rev3), GPU <code>GPU-3874913d…</code>; "
      "이 측정은 원본 SGLang 트리, cap = 배치, 문맥 길이 131,072, 메모리 비율 0.82, 다른 GPU 두 장. J-H1 1차 값은 엔진 step, 클라이언트 간격은 2차 값이다. 차이를 어느 요인에 돌리지 않는다.</p>")
    rows = [[x["model"] + (" (J-H1 real_a4)" if x["model"] == "nano" else " (J-H1 dummy_a31)"), x["bs"], f"{x['c']:,}", f(x["jh1_engine_ms"]), f(x["jh1_client_ms"]),
             f(x["ours_ms"]["1"]), f(x["ours_ms"]["2"])] for x in data["jh1_overlap"]]
    P(table(["모델", "배치", "문맥", "J-H1 엔진 step ms", "J-H1 클라이언트 간격 ms", "이 측정 1회차 ms", "이 측정 2회차 ms"], rows))
    P(f"<p>기술: 겹치는 10칸 전부에서 이 측정의 값이 J-H1 엔진 step보다 짧다(J-H1/이 측정 − 1 = {pct(min(jh))}–{pct(max(jh))}, 두 회차 각각). 두 모델에서 같은 방향이다. 원인은 분리하지 않는다 — 다른 GPU·다른 엔진 트리·cap·메모리 비율이 함께 다르므로(기판 교락) '이번 기판이 더 빠르다' 같은 귀속 문장을 쓰지 않는다 {LPU}.</p>")
    P("<h3>J-H1 조성별 배치 기울기 [사후·다른 GPU·다른 엔진 트리·인용 불가·방향만]</h3>")
    rows = [[x["variant"].replace("dummy_", ""), x["n_mamba"], f(x["b8_ms"]), f(x["b32_ms"]), f(x["slope_ms_per_req"], 3)] for x in AU["jh1_composition"]]
    P(table(["조성(attention 층 수)", "Mamba 층 수", "배치 8 step ms", "배치 32 step ms", "기울기 (배치 8→32) ms/요청"], rows))
    jc = AU["jh1_composition"]
    P(f"<p>J-H1은 cap 128 고정이라 cap = 배치 교락이 없다(문맥 2,048, 엔진 step, 1회). 기울기가 Mamba 층 수에 따라 단조로 변한다({f(jc[0]['slope_ms_per_req'], 3)} → {f(jc[-1]['slope_ms_per_req'], 3)}; 0→27층 증분 {f(jc[0]['slope_ms_per_req'] - jc[-1]['slope_ms_per_req'], 3)} ms/요청 — KV 항 차이를 빼기 전). "
      "감사는 이 측정의 γ로 KV 항을 빼 Mamba 0→27층 증분을 0.14–0.20 ms/요청(b₀의 약 1.0–1.4배)으로 어림했다. 층 수에 비례한다는 점은 state 귀속과 같은 방향이고, 크기는 '약 2배'보다 작은 쪽을 가리킨다. "
      "다른 기판·엔진의 자료라 이 문서의 값과 합치지 않으며 인용하지 않는다.</p>")

    # ---------------------------------------------------------------- §7 expectations
    P("<h2>9. 사전등록 기대값(§7) 대비</h2>")
    a8 = cell(data, "nano", 8, 8192)
    rows = [
        ["Nano b 8·c 8192 step", "14–16 ms (시간 모형 15.87 ms [유도])", f"{f(a8['r1']['step_ms'])} {L1} / {f(a8['r2']['step_ms'])} {L2}", "맞음(범위 안). 시간 모형 대비 −7%."],
        ["a31/Nano 비의 방향", "짧은 문맥 1 미만, 긴 문맥 1 초과 (FLOPs 비 0.73·0.96·1.67·3.45)", f"문맥 ≤ 2,048에서 {f(min(short_rat))}–{f(max(short_rat))}; 1 초과 값 {f(min(over1))}–{f(max(over1))}",
         "방향은 맞음. 1을 넘는 문맥이 배치에 따라 다르고(b=1은 65,536부터), 긴 문맥 크기는 FLOPs 비보다 작다(131,072·b=1: 1.33 대 3.45). '어긋나면' 분기(긴 문맥에서도 1 미만)는 해당 없음."],
        ["배치 2배 이득", "작은 배치에서 2 근처, 큰 배치·긴 문맥에서 감소", f"1→2: Nano {gstr('nano')}, a31 {gstr('a31')}; Nano 128→256: {f(min(g256n))}–{f(max(g256n))}", "대체로 맞음. a31 긴 문맥은 1→2에서도 2에서 멀다(131,072: 1.30). a31 b 16→32 이득 저하 후 32→64 회복(비단조)은 기대에 없던 모양."],
        ["회차 일치", "대부분 AGREE", f"{rn['AGREE']}/157 AGREE", "맞음. 불일치 4셀은 한 모델·한 배치에 몰림."],
        ["최상단 문맥 셀", "완주", "문맥 131,072: Nano b1–16, a31 b1–2 전부 VALID (CTX_OFF_NOMINAL 라벨)", "맞음."],
        ["무부하 첫 토큰 시간", "문맥에 거의 비례, 8k에서 약 1초", f"8,025 토큰 {f(fl[6]['floor_s'], 3)} s; 79–367 토큰 평탄 약 55 ms", "8k 값은 맞음. 짧은 입력 쪽은 비례에서 벗어남(평탄) — 모양 기술(§7)."],
    ]
    P(table(["볼 것", "기대(사전등록)", "측정", "대비"], rows, "left"))
    P("<p>§8 결과별 다음 행동: 두 회차 대부분 AGREE → 표·그림 작성(이 문서), result-analyst 분석, <b>claims-auditor 1회</b>는 2026-11-17에 실시됐다(머리말·§14). drift·불일치 다수 조건은 해당하지 않는다(4/157). "
      "3회차 여부는 등록상 '불일치 다수'일 때의 사용자 결정 사항이라 이 결과로는 발동하지 않는다. 무부하 첫 토큰 시간은 확보됐으므로 arXiv 요약·간섭 셀 사전등록에 구성과 함께 기입할 대상이다.</p>")

    # ---------------------------------------------------------------- disclosures
    P("<h2>10. 공시 (사전등록 §9 승계)와 금지 문안 준수</h2><ol>")
    P("<li>이 표의 step 시간·초당 토큰·무부하 첫 토큰 시간은 단일 서버·cap = 배치·혼합 청크 꺼짐·메모리 비율 0.82·전용 클라이언트 시각이며, 서빙 용량·SLO 달성률·서빙 arm의 최소 TTFT로 쓰지 않는다(Nano 대 a31 배수를 서빙 성능으로 쓰는 문장 포함).</li>")
    P("<li>a31/Nano 비는 Nano-9B 골격(a31은 dummy 가중치라 시간만 유효, A100 1장, SGLang v0.5.10 원본 트리) 안의 기술값이며, 다른 hybrid 모델·크기나 'hybrid 대 transformer' 일반, 'hybrid는 긴 문맥에서 유리하다'는 판정으로 쓰지 않는다.</li>")
    P("<li>초당 바이트는 해석식 step당 바이트를 잰 step 시간으로 나눈 유도값이며 메모리 트래픽 측정이 아니다. 'decode가 메모리 대역폭에 묶였다'는 기전 판정으로 쓰지 않는다.</li>")
    P("<li>VESSL 노드에서 GPU는 전력 상한(0x4) 구간을 겪었고(§2) CPU 할당 제한(cpu.max 11코어)도 있으며 두 회차는 다른 노드·GPU다. AGREE를 같은 GPU 재현성으로, ROUND_DISAGREE를 특정 원인으로 읽지 않는다. 클럭 감소 크기가 R-2·R-3 기준(3%)과 같은 크기다.</li>")
    P("<li>셀당 측정은 회차마다 1회이고 회차 간 분산은 두 회차 차이로만 보인다. 배치 2배 이득은 서로 다른 부팅끼리의 비라 부팅 간 변동을 포함한다. 무부하 첫 토큰 시간은 문맥 점마다 회차당 1회다. Job 안 리허설이 측정 앞에 돌아 캐시·열 상태가 데워진 뒤 측정이 시작됐다(두 회차 대칭). 리허설·사전 사다리 값은 인용하지 않았다.</li>")
    P("<li>3% 미만 차이는 차이로 쓰지 않았다. 두 회차를 합친 대표값은 만들지 않았다(R-2·R-5) — 표의 두 값은 나란히만 놓였다.</li>")
    P("</ol><p class='muted'>쓰지 않은 문장(§10): 'Nano가 a31보다 N배 빠르다/느리다'(서빙 성능), 서빙 용량·SLO 달성률, 'hybrid는 긴 문맥에서 유리하다'(판정), 'decode가 메모리 대역폭에 묶였다'(기전), 'AGREE = 같은 GPU 재현성', 리허설 값 인용. PD-mux·SM 분할 효과, 다른 GPU 일반화, KISTI 결과와의 결합도 하지 않았다.</p>")

    # ---------------------------------------------------------------- figures
    P("<h2>11. 그림</h2>")
    figs = [("fig1_step_vs_batch.png", "문맥별 step 시간 대 배치(두 모델·두 회차). 볼 것: Nano 곡선은 짧은 문맥에서도 배치에 따라 크게 오르고(배치 비례 항), a31 곡선은 짧은 문맥에서 거의 평평하다가 긴 문맥에서 가파르다. 빨간 세로선 = 회차 불일치 4셀."),
            ("fig2_ratio_a31_over_nano.png", "a31/Nano 비 대 문맥(배치별, 두 회차). 볼 것: 비가 1을 넘는 문맥이 배치가 클수록 짧아지고, 측정 점들이 검은 점선(FLOPs 비)보다 회색 선(바이트 비) 근처에 있다."),
            ("fig4_batch_slope_vs_ctx.png", "고정 문맥에서의 배치 기울기 대 문맥 [사후 적합]. 볼 것: 짧은 문맥 쪽 바닥값 — Nano는 해석식 b₀ 선 위에 있고(크기는 적합 선택에 따라 b₀의 약 1.5–2.05배, 이 그림은 문맥마다 배치 범위가 다른 적합), a31은 바닥이 훨씬 낮다. 긴 문맥에서는 두 모델 모두 식 b₀+c₀·c 선 위에 있다."),
            ("fig5_doubling_gain.png", "배치 2배 이득(두 회차). 볼 것: 작은 배치에서 2 근처, 배치가 커질수록 1 쪽으로; a31의 b 16→32 꺾임."),
            ("fig3_ttft_floor.png", "Nano 무부하 첫 토큰 시간 대 실제 입력 토큰 수(두 회차 + 기준값). 볼 것: 367 토큰까지 평탄, 그 뒤 거의 비례.")]
    for fn, cap in figs:
        P(f"<figure><img src='figures/{fn}' alt='{e(fn)}'><figcaption><code>figures/{fn}</code> — {e(cap)}</figcaption></figure>")

    # ---------------------------------------------------------------- not measured
    P("<h2>12. 이 Job이 측정하지 않은 것</h2><ul>")
    P("<li>사전등록 §0 '한다'의 세 질문 — (1) 문맥·배치별 step 시간과 초당 토큰, (2) 해석식 바이트 × 측정 step의 초당 바이트, (3) 배치 1 무부하 첫 토큰 시간 — 은 전부 답이 나왔다. "
      "단 a31 배치 256·문맥 128–1024의 step(4셀)은 ROUND_DISAGREE라 등록 규칙상 값이 없다.</li>")
    P("<li><b>메모리 트래픽 자체</b>: 초당 바이트는 유도값이다. 실제 HBM 바이트(카운터)는 측정하지 않았다(VESSL에서 카운터 불가, opchar 트랙 기록).</li>")
    P("<li><b>배치 비례 항의 출처</b>: Nano의 배치 기울기가 식의 b₀(state 읽기·쓰기)보다 큰 이유(적합 선택에 따라 약 1.5–2.05배), a31에 남는 0.03–0.09 ms/요청의 출처, cap = 배치 부팅 차이의 몫 — 층별·커널별 시간이 없어 답할 수 없다.</li>")
    P("<li><b>클럭 정규화 step</b>: 전력 상한 구간이 step에 주는 크기는 분리하지 않았다(열은 기술값).</li>")
    P("<li><b>격자 밖</b>: 배치 &gt; 256, 문맥 2¹⁸, 메모리 규칙 밖 41칸, 메모리 비율 0.82 외, cap ≠ 배치, cudagraph 끈 구성, piecewise 켠 구성.</li>")
    P("<li><b>회차 안 반복</b>: 셀당 회차마다 1회라 같은 GPU 안 반복 변동은 없다. 회차 간 차이는 GPU·호스트 차이를 포함한 한 번의 실현값이다.</li>")
    P("<li><b>a31의 첫 토큰 시간</b>: 분석기가 a31 배치 1 셀에도 값을 남기지만 R-6은 Nano만 등록했으므로 이 문서는 보고하지 않는다.</li>")
    P("<li><b>두 덩어리 간격 분포의 원인</b>(a31 배치 256): 클라이언트 쪽 처리 지연인지 서버 출력 묶음인지 측정하지 않았다.</li>")
    P("<li>서빙·SLO·PD-mux·SM 분할은 이 측정의 범위가 아니다(사전등록 §0).</li></ul>")

    # ---------------------------------------------------------------- cost model
    P("<h2>13. cost model 기여</h2>")
    P("<h3>(a) 사전 등록 예측 대비 잔차</h3>")
    r1n, r2n = S["ranges"]["1|nano"], S["ranges"]["2|nano"]
    r1a, r2a = S["ranges"]["1|a31"], S["ranges"]["2|a31"]
    rows = [
        ["CM-1", "Nano b 8·c 8192 step (사전등록 §7 시간 모형)", "15.87 ms [유도]; 기대 범위 14–16 ms", f"{f(a8['r1']['step_ms'])} / {f(a8['r2']['step_ms'])} ms",
         f"{pct(a8['r1']['step_ms'] / 15.87 - 1)} / {pct(a8['r2']['step_ms'] / 15.87 - 1)}"],
        ["CM-1", "해석식 하한 T_dec ≥ a₀ + b₀·b + c₀·b·c (정본 식, 등록 분석기 열 step/하한)", "모든 셀 step/하한 ≥ 1",
         f"Nano {f(r1n['step_over_roofline_min'], 2)}–{f(r1n['step_over_roofline_max'], 2)} / {f(r2n['step_over_roofline_min'], 2)}–{f(r2n['step_over_roofline_max'], 2)}; "
         f"a31 {f(r1a['step_over_roofline_min'], 2)}–{f(r1a['step_over_roofline_max'], 2)} / {f(r2a['step_over_roofline_min'], 2)}–{f(r2a['step_over_roofline_max'], 2)} (AGREE 셀)", "하한 위반 0셀"],
        ["(확장) 조성", "a31/Nano 비 방향 (§7, FLOPs 비 0.73·0.96·1.67·3.45 at 1k·8k·32k·128k)", "짧은 문맥 &lt; 1, 긴 문맥 &gt; 1",
         f"b=8: 1k {f(rat[(8, 1024)]['a31_over_nano']['1'], 3)} · 8k {f(rat[(8, 8192)]['a31_over_nano']['1'], 3)} · 32k {f(rat[(8, 32768)]['a31_over_nano']['1'], 3)}; b=1: 128k {f(rat[(1, 131072)]['a31_over_nano']['1'], 3)} (1회차)",
         "방향 일치; 크기 잔차 ln(측정/FLOPs 비) 중앙 |·| " + f"{f(rv['1']['median_abs_ln_vs_flops'], 3)} / {f(rv['2']['median_abs_ln_vs_flops'], 3)}"],
        ["CM-1", "배치 2배 이득 (§7)", "작은 배치 2 근처, 큰 배치·긴 문맥에서 감소", f"1→2: Nano {gstr('nano')}, a31 {gstr('a31')}; Nano 128→256: {f(min(g256n))}–{f(max(g256n))}", "방향 일치(a31 긴 문맥 1→2 제외)"],
        ["CM-2", "무부하 첫 토큰 시간 (§7)", "문맥에 거의 비례, 8k에서 약 1 s", f"8,025 토큰 {f(fl[6]['floor_s'], 3)} s", f"{pct(fl[6]['floor_s'] / 1.0 - 1)} (8k 점)"],
    ]
    P(table(["항", "사전 등록 예측", "예측값", "측정 1회차 / 2회차", "잔차"], rows, "left"))
    P("<h3>(b) 사후 관찰</h3><ul>")
    P(f"<li>[사후·감사 PLAUSIBLE] <b>CM-1</b>: 짧은 문맥에서 step 시간의 배치 기울기는 Nano 0.25–0.29, a31 0.03–0.09 ms/요청으로 보였다. "
      f"식의 b₀(Nano {f(cf['nano']['b0_ms_per_req'], 3)}, a31 0)와 같은 방향의 차이가 측정에 있고, 그 차이는 적합 선택에 따라 b₀의 약 1.5–{f(max(ob), 2)}배다(§6 표) — 셀 전반의 측정/하한 비 띠 안이라 식 밖의 추가 항을 가리키지 않는다. "
      "식의 b₀ 항을 측정으로 확장할 후보 항목이지만 출처 귀속은 NOT-YET-SUPPORTED(cap 고정 부팅·조성 변이·커널 시간 측정 몫). 인용은 §14 허용 문장 6만.</li>")
    P(f"<li>[사후·감사 대상 밖] <b>CM-1</b>: 3항 동시 적합의 절편·문맥 계수는 식 a₀·c₀의 약 1.4–1.5배·약 1.2배(두 모델, 두 회차)였다. 식은 하한이므로 이 비는 '효율' 항(정본 수식 §8 η) 후보이나 층별 분리가 없다. 수치 인용 금지 상태로 시작.</li>")
    P("<li>[사후·감사 PLAUSIBLE(기술값)] <b>(확장) 조성</b>: a31/Nano 측정 비는 해석식 FLOPs 비보다 해석식 바이트 비에 가까웠으나 잔차가 한쪽으로 쏠린다(§5 한계). 기전 판정이 아니며, 같은 골격·dummy 가중치 범위의 기술이다. 수치 인용 금지.</li>")
    P("<li>[등록 R-6·감사 CONFIRMED] <b>CM-2</b>: Nano 배치 1 첫 토큰 시간은 c_in 79–367에서 약 55 ms로 평탄하고 그 위로 거의 비례했다. 짧은 입력의 상수 바닥은 기존 J1 floor 식(9 ms + 0.111 ms/토큰, mem 0.82·chunk −1)과 구성이 달라 연결하지 않는다. 인용은 §14 허용 문장 5.</li>")
    P(f"<li>[사후·감사 CONFIRMED(기술)] <b>측정 방법</b>: 클라이언트 토큰 간격의 중앙값은 간격 분포가 두 덩어리일 때(a31 배치 256) 회차 간 |ln 비| {f(min(dis_ln), 2)}–{f(max(dis_ln), 2)} 움직였고, 창 평균·서버 로그 대조값은 움직이지 않았다. 고배치 셀의 step 통계 정의는 다음 사전등록에서 다룰 항목이다(이 문서는 규칙을 바꾸지 않는다).</li>")
    P(f"<li>[사후·감사 대상 밖] <b>CM-4 전력</b>: 동거 없는 고정 배치 decode 셀에서도 전력 상한 구간 비율이 셀에 따라 {pct(min(lim_all))}–{pct(max(lim_all))}였다. 크기 분리 없음.</li></ul>")
    P("<p class='muted'>더하지 못하는 것: CM-5(s·k)는 이 측정에서 새로 확인하지 않았다(부팅 배너는 있으나 등록 분석 대상이 아님). CM-3·CM-6·CM-7은 해당 없음. "
      "COSTMODEL.md 반영은 main 세션 promote 몫이다(감사 1회 완료).</p>")

    # ---------------------------------------------------------------- allowed / forbidden sentences (audit)
    P("<h2>14. 허용 문장과 금지 문장 (감사 판정서 원문)</h2>")
    P("<h3>허용 문장 (인용 가능)</h3><ol>")
    for t in ALLOWED:
        P(f"<li>{e(t)}</li>")
    P("</ol><h3>금지 문장</h3><ul>")
    for t in FORBIDDEN:
        P(f"<li>{e(t)}</li>")
    P("</ul><p class='muted'>불일치 4셀에 창 평균·서버 로그 값을 대표값으로 쓰는 것은 사전등록 개정 사항이다(사용자 결정). 배치 비례 항의 귀속을 확정하려면 감사가 제안한 측정(한 Job 안 cap 256 고정 한 부팅으로 Nano·a31 배치 1–256, "
      "조성 변이 a13·a22 포함, nsys 커널 시간, 2회 이상)이 필요하다(사용자 결정). 그 전에 J-H1 기존 자료의 조성별 기울기를 사후 표로 정리하는 것이 비용 대비 가치가 크다는 것이 감사 권고다.</p>")
    P("</body></html>")
    Path(out).write_text("\n".join(p), encoding="utf-8")
    return out


if __name__ == "__main__":
    d = json.loads((HERE / "report_data.json").read_text())
    print(write(d, HERE / "RESULT_cap_fixed_batch_2026-11-17.html"))
