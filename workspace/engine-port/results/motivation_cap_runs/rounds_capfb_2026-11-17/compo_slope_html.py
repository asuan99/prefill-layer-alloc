#!/usr/bin/env python3
"""compo_slope_data.json -> RESULT_composition_batch_slope_2026-11-18.html.  Every number in the page is read from
compo_slope_data.json (compo_slope_report.py); the prose only frames them.  CPU only."""
from __future__ import annotations

import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "RESULT_composition_batch_slope_2026-11-18.html"
COMP = ["a4", "a13", "a22", "a31"]
NM = {"a4": 27, "a13": 18, "a22": 9, "a31": 0}
CTXFREE = ["M3", "M4", "M4r", "M5a", "M5b"]
ALL = ["M1", "M2"] + CTXFREE


def f(x, n=3):
    return "—" if x is None else f"{x:,.{n}f}"


def e(s):
    return html.escape(str(s))


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


CSS = """
body{font-family:'Noto Sans CJK KR','Noto Sans KR','Malgun Gothic',sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.55;color:#1d1d1f}
h1{font-size:1.45em;margin-bottom:.2em} h2{font-size:1.2em;border-bottom:2px solid #ddd;padding-bottom:3px;margin-top:2em}
h3{font-size:1.05em;margin-top:1.4em}
table{border-collapse:collapse;margin:.6em 0 1em;font-size:.86em} th,td{border:1px solid #ccc;padding:3px 7px;text-align:right;vertical-align:top}
th{background:#f3f3f5} td:first-child,th:first-child{text-align:left}
.left td{text-align:left}
.concl{background:#f6f9ff;border-left:4px solid #3a6ee8;padding:8px 14px}
.warn{background:#fff7ec;border-left:4px solid #e89a3a;padding:8px 14px}
.muted{color:#666;font-size:.88em} .neg{background:#ffecec}
figure{margin:1em 0} figure img{max-width:100%;border:1px solid #ddd} figcaption{font-size:.88em;color:#444}
code{background:#f2f2f2;padding:0 3px}
"""


def main():
    d = json.load(open(HERE / "compo_slope_data.json"))
    A = d["analytic"]
    pl = d["per_layer_b0_ms"]
    C = d["composition"]
    boots = {r["boot"]: r for r in d["jh1_boots"]}
    prim = {k: boots[v] for k, v in d["primary_boots"].items()}
    meth = {m["id"]: m for m in d["methods"]}
    capc = d["capfb_composition"]
    sp = d["a4_boot_spread_jh1"]
    jsp = d["ja_spread"]

    ratios = {m: C[m]["per_layer_over_b0"] for m in CTXFREE}
    rmin, rmax = min(ratios.values()), max(ratios.values())
    m_min = min(ratios, key=ratios.get)
    m_max = max(ratios, key=ratios.get)
    a4b0 = [C[m]["a4_over_b0"] for m in CTXFREE]
    mono_all = all(C[m]["monotone_more_mamba_higher"] for m in CTXFREE + ["M1"])
    bootmono = min(C[m]["boot_frac_monotone"] for m in CTXFREE + ["M1"])
    icpt = [C[m]["ols_intercept_nM0"] for m in CTXFREE]
    above = [m for m in CTXFREE if ratios[m] > 1]
    below = [m for m in CTXFREE if ratios[m] < 1]
    cap_r = {m: [capc[m][r]["end_over_b0"] for r in ("1", "2")] for m in CTXFREE + ["M1"]}
    c128 = [capc[k][r]["end_over_b0"] for k in ("C128 1-8", "C128 8-32") for r in ("1", "2")]
    hw = [(C[m]["per_layer_over_b0_ci"][1] - C[m]["per_layer_over_b0_ci"][0]) / 2 for m in CTXFREE]
    a4rng = [sp[m]["range"] / 27 / pl for m in CTXFREE]
    cap_gap = max(abs(C[m]["per_layer_over_b0"] - x) for m in CTXFREE + ["M1"] for x in cap_r[m])
    sbs = {x["method"]: x for x in d["side_by_side"]}
    m1_gap = [x / sbs["M1"]["ja_nano_min"] - 1 for x in sbs["M1"]["capfb_nano"]]
    kv128 = A["a31"]["c0_ms_per_req_tok"] * 128

    P = []
    P.append(f"<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>조성별 배치 기울기 — J-H1 기존 자료 재정리 (2026-11-18)</title><style>{CSS}</style></head><body>")
    P.append("<h1>조성별 decode 배치 기울기 — 10월 조성 측정(J-H1) 기존 자료 재정리, 고정 배치 측정과 같은 축</h1>")
    P.append(
        "<p class='muted'>2026-11-18 작성(result-analyst). <b>지위: 새 측정 0, 사전등록 밖 [사후·미등록] 재분석, 감사 전 — 이 문서의 수치는 전부 인용 금지 상태로 시작한다.</b> "
        "사용자 결정(2026-11-18): 귀속 확인 Job 설계 전에 J-H1 기존 원자료를 조성별 기울기 표로 먼저 정리. "
        f"해석식 값은 <code>scripts/costmodel/analytic_terms.py</code>({e(d['version'])}, <code>decode_coefficients</code>, HBM {d['hbm_bytes_per_s']:.4g} B/s)만으로 계산했다. "
        "재현: 같은 디렉터리 <code>compo_slope_report.py</code>(→ <code>compo_slope_data.json</code>, 그림 2개, 이 페이지). "
        "출처 라벨: [J-H1] = 봉인 하네스가 Job 안에서 낸 <code>analysis.json</code>의 창별 엔진 step, [J-A] = 같은 캠페인 J-A1·J-A2 Nano 실가중치, "
        "[고정 배치 n회차] = 이 디렉터리 <code>report_data.json</code>(봉인 분석기 출력), [해석식] = analytic_terms.py, [사후 적합] = 이 문서에서 처음 한 계산.</p>")
    P.append(
        "<p class='muted'><b>원자료 상태</b>: J-H1 boot 원자료(창 안 step 간격 열, 서버 로그, telemetry)는 클러스터 볼륨 <code>/data/costterms/J-H1_r1</code>에만 있고(<code>RAW_LOCATION.txt</code>) 로컬·저장소에 없다. "
        "로컬에 있는 것은 하네스 요약 <code>analysis.json</code>(셀마다 창 4개, 창마다 300 간격의 엔진 step 중앙값 <code>S_eng_ms</code>, 클라이언트 간격, GPU 시간)과 Job 메타(<code>results/costterms_jh1/vessl/…/meta/</code>)다. "
        "이 표에 필요한 셀별 step은 요약만으로 충분하다. 없어서 못 한 것: 창 안 간격 분포 재계산, 창별 클럭 정렬(J-H1은 T3 boot가 없어 (wall, monotonic) 쌍이 없음 — 기존 RESULT도 <code>NOT_COMPUTED</code>), 배치 8·32 밖의 배치.</p>")
    P.append(
        "<p class='muted'><b>방법 선택 시점 공시</b>: 아래 적합 방법 7개(M1–M5b)는 J-H1 셀 격자와 감사서의 기존 값(0.289·0.265·0.248·0.219)을 본 뒤, 기울기 수치를 계산하기 전에 정했다. "
        "사전등록된 방법이 아니다. 접는 기준은 사용자 지시문(아래 §8) 그대로이며, 계산 전에 주어진 것으로 취급했다.</p>")

    # ---------------- conclusion
    P.append("<h2>결론</h2><div class='concl'>")
    P.append(
        f"<p><b>방향(단조) 판정: 유지</b>(한 Job·조성당 boot 1개 범위의 기술값 — 부팅 반복 기준으로는 underpowered). 문맥 무관 부분을 추정하는 다섯 방법(M3·M4·M4r·M5a·M5b)과 문맥 2,048 두 점 기울기(M1) 모두에서 배치 기울기가 Mamba 층 수 순서 a4 &gt; a13 &gt; a22 &gt; a31로 단조였다 "
        f"(창 단위 재표집 {d['nboot']:,}회 중 단조 비율 최소 {bootmono:.4f}). Nano 골격(a4)의 문맥 무관 부분은 해석식 b₀({f(A['a4']['b0_ms_per_req'])} ms/요청)의 {min(a4b0):.2f}–{max(a4b0):.2f}배로, "
        "고정 배치 측정의 '해석식 하한보다 크다'와 같은 방향이다 [J-H1, 사후 적합].</p>")
    P.append(
        f"<p><b>크기(층당 증분 대 해석식 층당 b₀): 방법에 따라 1을 사이에 두고 갈린다.</b> Mamba 층 하나당 기울기 증분(네 조성 직선 적합)은 해석식 층당 값({pl:.5f} ms/요청)의 "
        f"{rmin:.2f}배({m_min})–{rmax:.2f}배({m_max})다. 1보다 큰 방법 {', '.join(above)}, 1보다 작은 방법 {', '.join(below)}. "
        "갈림의 출처는 a31 쪽 KV 항을 어떻게 빼느냐다 — 해석식 c₀를 문맥 8,192에서 빼면(M5b) a31의 측정 문맥 계수가 c₀보다 큰 몫이 '공통 부분'으로 남아 증분이 줄어든다. "
        f"창 재표집 95% 구간의 반폭({min(hw):.2f}–{max(hw):.2f}배)과 a4 부팅 3개의 범위를 같은 비로 옮긴 값({min(a4rng):.2f}–{max(a4rng):.2f}배)은 이 방법 간 차이보다 훨씬 작다 → 불확실성의 주성분은 잡음이 아니라 <b>추정 방법</b>이다. "
        f"조성 사이 공통 부분(n_M = 0 절편)도 방법에 따라 {min(icpt):.3f}–{max(icpt):.3f} ms/요청으로 움직인다.</p>")
    P.append(
        f"<p><b>고정 배치 측정(cap = 배치)과의 일관성: 같은 방법끼리 놓으면 일관.</b> 같은 5셀·같은 추정 방법으로 고정 배치 측정의 Nano·a31 두 점에서 낸 층당 증분/b₀는 "
        f"M3 {cap_r['M3'][0]:.2f}/{cap_r['M3'][1]:.2f}, M4r {cap_r['M4r'][0]:.2f}/{cap_r['M4r'][1]:.2f}, M5a {cap_r['M5a'][0]:.2f}/{cap_r['M5a'][1]:.2f}, M5b {cap_r['M5b'][0]:.2f}/{cap_r['M5b'][1]:.2f}(1회차/2회차)로 "
        f"J-H1의 같은 방법 값({ratios['M3']:.2f}·{ratios['M4r']:.2f}·{ratios['M5a']:.2f}·{ratios['M5b']:.2f})과 방법 순서·크기가 비슷하다. "
        f"KV 항 차감이 필요 없는 문맥 128(고정 배치 측정에만 있음)에서는 {min(c128):.2f}–{max(c128):.2f}배다. 두 자료는 cap·엔진 트리·이미지·메모리 비율·GPU가 함께 달라(§6) 값을 합치지 않는다.</p>")
    P.append(
        "<p><b>접는 기준 적용(§8)</b>: 기준 문언의 '단조'와 '증분의 부호'는 모든 방법에서 유지 → 기준상 접지 않는다. "
        "다만 '층당 증분이 해석식 층당 b₀보다 큰가'의 부호는 방법에 따라 바뀐다 — 이 항목을 기준의 '부호'로 읽으면 접는 조건에 해당한다. 어느 읽기를 쓸지는 사용자 결정이다. "
        "<b>Job 필요 여부</b>: 방향만 필요하면 <b>불필요</b>(기존 자료로 답함). 층당 크기·귀속이 필요하면 <b>필요</b> — 기존 자료로 못 가르는 것은 (i) 짧은 문맥이 없어 생기는 KV 차감 방법 의존, (ii) 조성 변이에서 n_A + n_M = 31이라 생기는 Mamba·attention 요청당 비용의 공선성 두 가지다(§9).</p>")
    P.append("</div>")

    # ---------------- 1. data
    P.append("<h2>1. 자료와 조건</h2>")
    rows = []
    for r in sorted(d["jh1_boots"], key=lambda r: (r["t_start_mono"] is None, r["t_start_mono"] or 0)):
        rows.append([e(r["boot"]), f"a{r['n_attn']}", r["n_mamba"], "실가중치" if r["load_format"] == "auto" else "dummy",
                     "T1·T2 (telemetry ON)" if r["kind"] == "T1T2" else "계측 OFF 진단 짝", e(r["stat"]),
                     "4" if all(v["n"] == 4 for v in r["window_spread"].values()) else "/".join(str(v["n"]) for v in r["window_spread"].values()),
                     "—" if r["t_start_mono"] is None else f"{r['t_start_mono']:.0f}"])
    P.append("<p>J-H1(<code>pdmux-costterms-jh1-6180cfd-20261026121507</code>, VESSL A100 GPU <code>GPU-3874913d…</code>, 108v vanilla 경로 = 분할 없는 108 SM, cap 128 고정, context 73,728, mem 0.6, chunk −1, cudagraph ON). "
             "셀 = 배치 {8, 32} × 문맥 {2,048, 8,192} + (8, 32,768) 공통 5셀(배치 32·문맥 32,768은 등록 규칙상 실행 불가). 셀값 = 창 4개 중앙값의 중앙값.</p>")
    P.append(table(["boot", "조성", "Mamba 층", "가중치", "종류", "셀값 통계", "셀당 창", "첫 창 시각(monotonic s, 부팅 순서)"], rows))
    P.append("<p class='muted'>부팅 순서는 a4(dummy) → a22 → a13 → a31 → a4(실가중치)로 Mamba 층 수 순서와 다르다 — 조성 순서의 단조성이 시간 drift로 생겼을 가능성을 낮춘다. 계측 OFF 짝은 엔진 step이 없어 클라이언트 간격을 쓴다. "
             "조성 비교의 주 계열은 dummy·telemetry ON 네 boot(a4 dummy, a13, a22, a31)이고 a4는 실가중치·OFF 짝까지 boot 3개다. a13·a22·a31은 boot 1개씩(n = 1)이다.</p>")
    P.append("<p>보조 자료: [J-A] J-A1·J-A2(서로 다른 GPU, Nano 실가중치, 108v·108u, cap 128 고정, context 131,072, 셀당 창 1개; 배치 {1, 8, 32, 48, 96}) — Nano 기울기의 부팅·GPU 간 범위와 배치 범위 민감도. "
             "[고정 배치] 이 디렉터리 두 회차(원본 SGLang 트리, cap = 배치, mem 0.82, Nano 실가중치·a31 dummy) — 같은 5셀만 골라 같은 방법을 적용.</p>")

    # ---------------- 2. cells
    P.append("<h2>2. 셀값 — 조성별 decode step 시간 [J-H1]</h2>")
    cells = ["8,2048", "32,2048", "8,8192", "32,8192", "8,32768"]
    rows = []
    for k in COMP:
        r = prim[k]
        rows.append([f"{k} (Mamba {NM[k]})"] + [f"{r['cells'][c]:.3f}<br><span class='muted'>±{100 * r['window_spread'][c]['rel_range'] / 2:.2f}%</span>" for c in cells])
    for name in ("jh1_real_a4", "jh1_off_dummy_a4"):
        r = boots[name]
        rows.append([f"a4 {'실가중치' if 'real' in name else '계측 OFF(클라이언트)'}"] + [f"{r['cells'][c]:.3f}" for c in cells])
    P.append(table(["조성 \\ (배치, 문맥)"] + [f"({c.replace(',', ', ')})" for c in cells], rows))
    P.append("<p class='muted'>± = 창 4개 최대–최소 범위의 절반을 중앙값으로 나눈 값(창 단위 변동). 단위 ms.</p>")

    # ---------------- 3. methods table
    P.append("<h2>3. 적합 방법별 배치 기울기와 해석식 [J-H1, 사후 적합]</h2>")
    P.append(table(["방법", "종류", "정의"], [[m, "문맥 고정 원 기울기(KV 항 포함)" if meth[m]["kind"] == "raw" else "문맥 무관 부분 추정", e(meth[m]["desc"])] for m in ALL], "left"))
    P.append("<p class='muted'>J-H1에는 배치가 8·32 두 개뿐이라 고정 배치 보고서의 '배치 1–16 직선'·'배치 1–256 직선' 같은 배치 범위 변형은 만들 수 없다 — 배치 범위 민감도는 §5의 J-A(Nano 한정)와 고정 배치 측정으로 본다. "
             "M4·M4r의 a22·a31 값은 봉인 하네스에서 형 채택 기준 미달(<code>FORM_INADEQUATE_T1_108v</code>)인 F1의 계수이고, 등록 규칙(PREREG §1-9 AJ-2)상 그 b와 b–n_M 기울기는 <code>NA_FORM</code>이다 — 여기서는 사후 비교용으로만 싣는다. "
             "M4r은 하네스 <code>ct_fit.rel_lstsq</code>를 그대로 불러 하네스 계수를 3×10⁻⁵ ms/요청 안에서 재현했다.</p>")
    rows = []
    for m in ALL:
        row = [m]
        for k in COMP:
            r = prim[k]
            v = r["est"][m]
            sd = r["boot_ci"][m]["sd"]
            if meth[m]["kind"] == "raw":
                an = r["analytic_slope"]["2048" if m == "M1" else "8192"]
                row.append(f"{v:.4f} ± {sd:.4f}<br><span class='muted'>해석식 {an:.4f} · 비 {v / an:.2f}</span>")
            else:
                b0 = A[k]["b0_ms_per_req"]
                row.append(f"{v:.4f} ± {sd:.4f}<br><span class='muted'>b₀ {b0:.4f} · " + (f"비 {v / b0:.2f}" if b0 > 0 else "b₀ = 0, 차 " + f"{v:.4f}") + "</span>")
        rows.append(row)
    P.append(table(["방법"] + [f"{k} (Mamba {NM[k]})" for k in COMP], rows))
    P.append("<p class='muted'>단위 ms/요청. ± = 창 단위 재표집(셀마다 창 4개 복원 추출, seed 1, 10,000회)의 SD — 같은 boot 안 창 변동만이며 부팅 간 변동은 §5. "
             "원 기울기의 해석식 = b₀ + c₀·문맥(그 문맥의 하한 기울기). 문맥 무관 추정의 해석식 = b₀.</p>")
    P.append("<p>원 기울기(M1·M2)의 측정/해석식 비는 문맥 2,048에서 " +
             " · ".join(f"{k} {prim[k]['ratio_raw_over_analytic']['M1']:.2f}" for k in COMP) + ", 문맥 8,192에서 " +
             " · ".join(f"{k} {prim[k]['ratio_raw_over_analytic']['M2']:.2f}" for k in COMP) +
             "로 조성에 따라 크게 다르지 않다. 문맥 8,192의 원 기울기 순서(a31이 가장 큼)는 해석식 하한 기울기의 순서와 같다 — KV 항 c₀·문맥이 attention 층 수에 비례해 커지기 때문이며, "
             "원 기울기 M2는 문맥 무관 부분의 추정이 아니므로 아래 단조 판정에서 제외한다(정의상 제외, 해석식이 같은 역전을 예측).</p>")

    # ---------------- 4. composition differences
    P.append("<h2>4. 조성 간 차이 — Mamba 층 수당 기울기 증분 [J-H1, 사후 적합]</h2>")
    rows = []
    for m in ["M1"] + CTXFREE:
        c = C[m]
        dif = c["adjacent_diffs"]
        rel = c["adjacent_diffs_rel"]
        rows.append([m, " · ".join(f"{x:+.4f} ({100 * y:.1f}%)" for x, y in zip(dif, rel)),
                     " · ".join(f"{x / 9:.5f}" for x in dif),
                     f"{c['ols_per_layer']:.5f} [{c['ols_per_layer_ci'][0]:.5f}, {c['ols_per_layer_ci'][1]:.5f}]",
                     f"{c['per_layer_over_b0']:.2f} [{c['per_layer_over_b0_ci'][0]:.2f}, {c['per_layer_over_b0_ci'][1]:.2f}]" if m != "M1" else f"({c['per_layer_over_b0']:.2f})",
                     f"{c['ols_intercept_nM0']:.4f}", f"{c['ols_max_abs_resid']:.4f}",
                     "예" if c["monotone_more_mamba_higher"] else "아니오", f"{c['boot_frac_monotone']:.4f}"])
    P.append(table(["방법", "인접 조성 차 a4−a13 · a13−a22 · a22−a31 (상대)", "인접 차 / 9층", "층당 증분(4점 직선) [95% 창 재표집]",
                    f"층당 증분 / 해석식 층당 b₀({pl:.5f})", "n_M = 0 절편(공통 부분)", "직선 잔차 최대", "단조", "재표집 단조 비율"], rows))
    P.append("<p class='muted'>단위 ms/요청(층당 증분은 ms/요청/층). M1은 KV 항이 섞인 원 기울기라 b₀ 대비 비를 괄호로만 둔다. 등록된 AJ-4(층 교체 회귀, PREREG §1-9)의 셀별 β1에서 같은 문맥의 배치 간 차를 내면 "
             "M1 층당 증분과 같은 값이 나온다(β1 = t_A − t_M, 등록 문서가 이미 공선성을 명시). 인접 조성 차는 모든 문맥 무관 방법에서 3%를 넘는다(최소는 M5b의 a4−a13).</p>")

    # ---------------- 5. variance
    P.append("<h2>5. 분산 — 조성 차이가 부팅·GPU 간 변동보다 큰가</h2>")
    rows = []
    for m in ["M1"] + CTXFREE:
        mind = min(abs(x) for x in C[m]["adjacent_diffs"])
        rows.append([m, " · ".join(f"{v:.4f}" for v in sp[m]["values"].values()), f"{sp[m]['range']:.4f}",
                     f"{jsp[m]['min']:.4f}–{jsp[m]['max']:.4f} ({jsp[m]['range']:.4f})", f"{mind:.4f}",
                     f"{mind / sp[m]['range']:.1f}×" if sp[m]["range"] > 0 else "—", f"{mind / jsp[m]['range']:.1f}×"])
    P.append(table(["방법", "J-H1 a4 boot 3개 (" + " · ".join(e(k) for k in sp["M1"]["values"]) + ")", "J-H1 a4 범위", "J-A Nano boot 4개 (GPU 2개·108u/108v) 범위",
                    "가장 작은 인접 조성 차", "÷ J-H1 a4 범위", "÷ J-A 범위"], rows))
    P.append("<p>n과 반복: 조성마다 boot 1개(a4만 3개), 셀마다 창 4개(창당 300 간격). 회차·seed 반복은 없다(J-H1은 1회 Job). "
             "같은 Job 안 부팅 간 변동의 대리값은 a4 boot 3개이고(실가중치·dummy·계측 OFF가 섞여 있어 순수 반복이 아님), GPU·Job 간 변동의 대리값은 J-A boot 4개다(Nano 실가중치, 문맥 131,072 boot, 108u/108v 섞임). "
             "모든 방법에서 가장 작은 인접 조성 차가 J-H1 a4 범위보다 크다. J-A 범위와 비교하면 M5b의 인접 차는 그 범위와 비슷하거나 작다 — 다만 조성 비교는 한 Job 안이라 J-A 범위는 보수적 기준이다. "
             "a13·a22·a31의 부팅 간 변동은 직접 측정되지 않았다(a4 값을 빌린 가정).</p>")
    rows = []
    for r in d["ja_nano"]:
        rows.append([e(r["boot"])] + [f"{v:.4f}" for v in r["segments_c2048"].values()])
    segk = list(d["ja_nano"][0]["segments_c2048"].keys())
    P.append("<h3>5-1. 배치 범위 민감도 — Nano, 문맥 2,048 [J-A, cap 128 고정, 사후]</h3>")
    P.append(table(["boot"] + [f"배치 {k}" if not k.startswith("OLS") else f"직선 {k[4:]}" for k in segk], rows))
    rows = []
    for x in d["capfb"]:
        rows.append([f"고정 배치 {x['round']}회차 {'Nano' if x['model'] == 'nano' else 'a31'}"] + [f"{x['segments'].get(k, float('nan')):.4f}" for k in x["segments"]])
    P.append(table(["자료 (cap = 배치)"] + [f"문맥 {k.split()[0][1:]} 배치 {k.split()[1]}" for k in d["capfb"][0]["segments"]], rows))
    P.append("<p class='muted'>cap 128 고정 boot에서도 Nano 기울기는 배치 48→96 구간이 가장 가파르다 — 고정 배치 측정에서 배치 128→256 구간이 가장 가팔랐던 모양이 cap = 배치 부팅만의 산물은 아니라는 쪽의 기술이다(다른 트리·GPU, 원인 미측정).</p>")

    # ---------------- 6. same axis
    P.append("<h2>6. 고정 배치 측정(cap = 배치)과 같은 축 [사후·미등록, 합치지 않음]</h2>")
    rows = []
    for x in d["side_by_side"]:
        m = x["method"]
        rows.append([m, f"{x['jh1_a4_dummy']:.4f} / {x['jh1_a4_real']:.4f}", f"{x['ja_nano_min']:.4f}–{x['ja_nano_max']:.4f}",
                     f"{x['capfb_nano'][0]:.4f} / {x['capfb_nano'][1]:.4f}", f"{x['jh1_a31']:.4f}", f"{x['capfb_a31'][0]:.4f} / {x['capfb_a31'][1]:.4f}"])
    P.append(table(["방법", "J-H1 a4 dummy / 실가중치", "J-A Nano 4 boot", "고정 배치 Nano 1 / 2회차", "J-H1 a31", "고정 배치 a31 1 / 2회차"], rows))
    rows = []
    for m in ["M1"] + CTXFREE:
        rows.append([m, f"{C[m]['per_layer_over_b0']:.2f}", f"{capc[m]['1']['end_over_b0']:.2f} / {capc[m]['2']['end_over_b0']:.2f}",
                     f"{C[m]['end_over_b0']:.2f}"])
    for k in ("C128 1-8", "C128 8-32"):
        rows.append([f"문맥 128 배치 {k.split()[1]} 두 점(고정 배치 전용)", "— (J-H1에 문맥 128 없음)", f"{capc[k]['1']['end_over_b0']:.2f} / {capc[k]['2']['end_over_b0']:.2f}", "—"])
    P.append(table(["방법", "J-H1 층당 증분 / b₀ (4조성 직선)", "고정 배치 (Nano − a31)/27 / b₀, 1 / 2회차", "J-H1 (a4 − a31)/27 / b₀ (같은 두 끝점)"], rows))
    P.append(f"<p>같은 방법끼리 비교하면 두 자료의 층당 증분/b₀는 같은 묶음으로 나뉜다 — M1·M5b가 1 미만, M4·M4r·M5a가 1.2–1.4 근처, M3가 가장 크다(M1과 M5b의 순서만 두 자료에서 바뀜). 같은 방법의 두 자료 차는 최대 {cap_gap:.2f}배다. Nano 원 기울기 M1은 고정 배치 측정이 J-A 최소값보다 {-100 * m1_gap[0]:.1f}% / {-100 * m1_gap[1]:.1f}% 작다(1 / 2회차) — "
             "기존 보고서 §8의 '고정 배치 측정 step이 J-H1보다 4–11% 짧다'와 같은 쪽이며 원인은 귀속하지 않는다. "
             "고정 배치 보고서의 '1.5–2.05배'는 Nano 기울기 전체(공통 부분 포함)를 b₀와 비교한 값이고, 이 표의 층당 증분/b₀는 a31과의 차이(조성에 비례하는 부분)만 본 값이다 — 같은 양이 아니다.</p>")
    P.append("<h3>6-1. 두 자료의 조건 차이(교락 목록)</h3>")
    conf = [
        ["cap", "128 고정(모든 배치가 한 boot)", "cap = 배치(배치마다 다른 boot; capture 목록·Mamba 풀·KV 풀 함께 변함)"],
        ["엔진 트리·경로", "PD-mux 개발 트리, 108v vanilla 경로(ENGINE_DIGEST 99bbef91…)", "원본 SGLang v0.5.10 트리(엔진 지문 8d8f6720…)"],
        ["이미지·파이썬", "sglang-runtime@1e0d335b…(파이썬 버전은 메타에 없음, 미확인)", "sglang-py312-runtime@4414b5f9…(py3.12); 두 이미지의 pip freeze sha는 같음(45c39de2…)"],
        ["가중치", "a4는 dummy와 실가중치 둘 다(W-INDEP HELD), a13·a22·a31 dummy", "Nano 실가중치, a31 dummy"],
        ["메모리 비율·context", "mem 0.6, context 73,728", "mem 0.82, context 131,072"],
        ["chunk·기타", "chunk −1, radix OFF, cudagraph ON", "chunk 8192, 혼합 청크 꺼짐, piecewise 꺼짐, radix 꺼짐"],
        ["step 통계", "엔진 step(decode_forward 시각) 창 중앙값, 창 4개", "클라이언트 토큰 간격 중앙값, 셀당 회차마다 창 1개"],
        ["계측", "I-4 ON(J-H1 OFF 짝 대비 |ln| 최대 1.91%, INSTR_EFFECT_DISCLOSED)", "봉인 하네스 계측(사전등록 rev1)"],
        ["부팅 수", "조성마다 1 boot(a4 3 boot)", "회차마다 모델×배치 boot 20개"],
        ["GPU·Job", "GPU-3874913d…, 1 Job", "GPU-6a4be368… / GPU-e9d45fa2…, 2 Job"],
        ["전력 한도·클럭", "400 W; Job 비유휴 표본 SW power cap 노출 36.4%, SM 중앙 1,410 MHz; T1 창별 노출은 정렬 불가(NOT_COMPUTED)", "400 W; 비유휴 노출 64.7% / 60.7%, SM 중앙 1,365 / 1,380 MHz; 셀별 노출 0–99.8%"],
        ["격자", "배치 {8, 32}, 문맥 {2k, 8k, 32k(배치 8만)}", "배치 1–256(2의 거듭제곱), 문맥 128–131,072"],
    ]
    P.append(table(["항목", "J-H1", "고정 배치 측정"], conf, "left"))
    P.append("<p class='muted'>기판은 같은 VESSL A100-SXM4-80GB·드라이버 580.178.04지만 GPU·Job이 달라 기판 교락이 있다. 이 문서는 두 자료의 값을 한 풀로 합치지 않고, 같은 방법의 결과를 나란히만 놓는다. KISTI 수치는 쓰지 않았다.</p>")

    # ---------------- 7. figures
    P.append("<h2>7. 그림</h2>")
    P.append("<figure><img src='figures/fig6_compo_step_vs_batch.png'><figcaption><b>그림 6</b> — 조성별 step 시간 대 배치(문맥 2,048·8,192). 볼 것: 문맥 2,048에서는 Mamba 층이 많은 조성(a4)일수록 배치 8→32 선이 가파르고, "
             "문맥 8,192에서는 attention 층이 많은 조성(a31)이 가장 가파르다(KV 항). 점선 = 조성별 해석식 하한, 옅은 선 = 고정 배치 측정 Nano·a31(cap = 배치).</figcaption></figure>")
    P.append("<figure><img src='figures/fig7_compo_slope_vs_mamba.png'><figcaption><b>그림 7</b> — 문맥 무관 부분 추정(방법별) 대 Mamba 층 수. 볼 것: 모든 방법의 선이 오른쪽으로 올라간다(단조). "
             "선의 기울기(층당 증분)를 검은 점선(해석식 b₀ = n_M × 층당 값)과 비교하면 M3·M4·M4r·M5a는 점선보다 가파르고 M5b는 완만하다 — 방법 의존이 여기서 보인다. 회색 점 = 고정 배치 측정 Nano(27)·a31(0)의 같은 방법 값.</figcaption></figure>")

    # ---------------- 8. verdict
    P.append("<h2>8. 판정과 접는 기준</h2>")
    P.append("<div class='warn'><p><b>접는 기준(사용자 지시문, 실행 전 기재로 취급)</b>: \"방향이 흐트러지면(단조 아님, 또는 적합 방법에 따라 부호 변화) 귀속 확인 Job 없이 접는다.\"</p></div>")
    rows = [
        ["(가) 조성 단조: 기울기 문맥 무관 부분이 Mamba 층 수와 함께 증가", "M1·M3·M4·M4r·M5a·M5b 전부 단조, 재표집 단조 비율 ≥ " + f"{bootmono:.4f}", "유지"],
        ["(나) 증분 부호: a4 − a31 > 0", "전 방법 양수(" + ", ".join(f"{m} {C[m]['adjacent_diffs'][0] + C[m]['adjacent_diffs'][1] + C[m]['adjacent_diffs'][2]:.3f}" for m in CTXFREE) + ")", "유지"],
        ["(다) Nano 골격 문맥 무관 부분 > 해석식 b₀", f"{min(a4b0):.2f}–{max(a4b0):.2f}배, 전 방법 1 초과", "유지"],
        ["(라) 층당 증분 > 해석식 층당 b₀ (초과분이 Mamba 층에 비례하는가)", f"{rmin:.2f}–{rmax:.2f}배 — {', '.join(above)} 1 초과 / {', '.join(below)} 1 미만", "<b>방법에 따라 부호 변화</b>"],
    ]
    P.append(table(["항목", "근거", "판정"], rows, "left"))
    P.append(f"<p><b>판정</b>: 방향(가·나·다)은 <b>실재(REAL, 기술 수준)</b> — 조성 n = 1 boot씩이라 부팅 간 변동은 a4로 빌린 가정이고, 차이는 그 대리 범위의 수 배다. "
             f"크기(라)는 <b>판정 불가(방법 의존)</b> — Nano 기울기의 b₀ 초과분이 Mamba 층에 비례한다는 귀속은 기존 자료로 성립하지 않는다(조성 비례 부분 {rmin:.2f}–{rmax:.2f}×b₀, 공통 부분 {min(icpt):.3f}–{max(icpt):.3f} ms/요청). "
             "기준 문언을 (가)·(나)로 읽으면 접지 않고, (라)까지 '부호'로 읽으면 접는다. 결정은 사용자 몫이다.</p>")

    # ---------------- 9. what a Job could add
    P.append("<h2>9. 방향이 유지될 때 Job이 추가로 가를 수 있는 것</h2>")
    P.append(f"<p>기존 자료로 못 가르는 것은 둘이다. 첫째, <b>KV 차감 방법 의존</b>: J-H1의 가장 짧은 문맥이 2,048이라 a31 기울기의 KV 항(해석식 c₀·2,048 = "
             f"{A['a31']['c0_ms_per_req_tok'] * 2048:.3f} ms/요청)이 a31 측정 기울기의 절반을 넘고, 그것을 해석식으로 빼느냐 측정 문맥 계수로 빼느냐가 (라)의 부호를 정한다. "
             f"cap 고정 한 boot에서 네 조성을 문맥 128(a31의 해석식 KV 항 c₀·128 = {kv128:.4f} ms/요청)로 재면 차감 없이 층당 증분을 읽을 수 있다 — 고정 배치 측정의 문맥 128 값이 그 방향을 미리 보이지만 cap = 배치 교락이 있다. "
             "둘째, <b>공선성</b>: 조성 변이는 층 수 합이 31로 고정이라 '층당 증분'은 (Mamba 층 요청당 비용 − attention 층 요청당 비용)이고(AJ-4 등록 문서의 β1 = t_A − t_M), 조성만으로는 두 항을 가를 수 없다. "
             "커널 시간(nsys, VESSL에서 가능)으로 Mamba decode 커널과 attention 커널의 요청당 시간을 따로 보면 이 공선성이 풀린다. "
             "Job이 가르지 못하는 것: 전력 상한 구간의 클럭 영향(VESSL에서 클럭 고정 불가), 실제 HBM 바이트(카운터 불가).</p>")
    P.append("<p><b>Job 필요 여부 판단</b>: 방향만이 목적이면 <b>불필요</b>. Nano의 b₀ 초과분을 Mamba 층(state 트래픽)에 귀속하는 문장이 필요하면 <b>필요</b>(위 두 가지는 기존 자료로 답이 나오지 않음). 설계는 이 문서 범위 밖이다.</p>")

    # ---------------- 10. not measured
    P.append("<h2>10. 이 분석(과 J-H1 Job)이 측정하지 않은 것</h2><ul>")
    P.append("<li>지시 1–5 대조: 조성별·문맥별 기울기 표(1) — 답함, 단 '배치 1–16' 같은 배치 범위 변형은 J-H1에 배치가 8·32뿐이라 Nano(J-A·고정 배치)에서만. 단조·뒤집힘·분산(2) — 답함, 조성별 부팅 반복과 회차 반복은 없음. 같은 축 비교·교락(3) — 답함. 접는 기준(4) — 적용함, 해석이 둘로 갈려 사용자 결정. 산출(5) — 이 페이지·스크립트·json·그림 2개.</li>")
    P.append("<li>a13·a22·a31의 부팅 간 변동(boot 1개씩), J-H1 회차 반복(Job 1개).</li>")
    P.append("<li>문맥 2,048 미만의 조성별 기울기 — 그래서 KV 차감 없는 추정이 없다.</li>")
    P.append("<li>배치 8·32 밖의 조성별 기울기(배치 범위 민감도는 Nano만).</li>")
    P.append("<li>층별·커널별 시간 — 조성 증분을 Mamba와 attention으로 나눌 수 없다.</li>")
    P.append("<li>T1 창별 클럭·전력 상한 노출(J-H1 정렬 불가), 실제 HBM 바이트.</li>")
    P.append("<li>창 안 간격 분포(원자료가 클러스터 볼륨에만 있음).</li></ul>")

    # ---------------- 11. cost model
    P.append("<h2>11. cost model 기여</h2>")
    P.append("<h3>(a) 사전 등록 예측 대비 잔차</h3>")
    P.append("<p>(a) 없음 — 사전 예측 미등록. 조성별 배치 기울기에 대한 등록 예측은 J-H1 PREREG(rev3)에도 고정 배치 사전등록(rev1)에도 없다. "
             "PREREG §1-9 AJ-2는 J-H1 b(n)과 b–n_M 기울기를 기술값으로만 등록했고 a22·a31은 형 미달로 <code>NA_FORM</code>이며, 그 절의 '비 state 0.099 ms/요청'은 '이면'으로 쓴 가정값이지 예측이 아니다.</p>")
    P.append("<h3>(b) 사후 관찰</h3><ul>")
    P.append(f"<li>[사후·미감사] CM-1: 같은 골격 4조성에서 배치 기울기의 문맥 무관 부분은 Mamba 층 수와 함께 단조로 커졌다(추정 방법 5가지 모두). 수치 인용 금지 상태로 시작.</li>")
    P.append(f"<li>[사후·미감사] CM-1: 층당 증분을 해석식 층당 b₀와 비교한 비는 추정 방법에 따라 1을 사이에 두고 갈렸고, 갈림의 출처는 a31 KV 항의 차감 방법이었다. 해석식 b₀를 측정으로 확장할 때 '조성 비례 부분'과 '공통 부분'의 배분은 아직 정해지지 않는다. 수치 인용 금지 상태로 시작.</li>")
    P.append("<li>[사후·미감사] CM-1: 문맥 2,048에서 원 배치 기울기의 측정/해석식 하한 비는 네 조성에서 비슷한 크기였다 — 초과가 조성 특이적이기보다 공통 배율처럼 보이는 기술이며, 기전 판정이 아니다. 수치 인용 금지 상태로 시작.</li>")
    P.append("<li>[사후·미감사] 측정 방법: 조성 변이는 층 수 합이 고정이라 조성 증분은 Mamba 층 비용과 attention 층 요청당 비용의 차로만 식별된다(등록 AJ-4가 이미 명시). 다음 설계에서 커널 시간으로 분리할 항목.</li>")
    P.append("</ul><p class='muted'>COSTMODEL.md 반영은 감사 뒤 main 세션의 promote 몫이다.</p>")
    P.append("</body></html>")
    OUT.write_text("\n".join(P), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
