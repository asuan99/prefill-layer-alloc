#!/usr/bin/env python3
"""Builds RESULT_dstar_r1_holdout_2026-11-18.html from holdout_result.json (sealed), extra_analysis.json, cliff_band.json and
the committed prediction file.  Every number in the tables is read from those files (no hand transcription)."""
import html
import json
import os
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
REPO = HERE.parents[5]
S = json.loads((HERE / "holdout_result.json").read_text())
X = json.loads((HERE / "extra_analysis.json").read_text())
CB = json.loads((HERE / "cliff_band.json").read_text())
P = json.loads((REPO / "reports/cost_model/dstar/r1/holdout_w1_predictions.json").read_text())
DS = ("16", "24", "34", "44", "64")
RUNGS = [1.8, 2.07, 2.3805, 2.7376, 3.1482, 3.6204, 4.1635, 4.788, 5.5062, 6.3322]
SEEDS = ("301", "302", "303", "304")


def idx(v):
    return None if v is None else min(range(len(RUNGS)), key=lambda i: abs(RUNGS[i] - v))


def f(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def tab(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def badge(v):
    c = {"HIT": "hit", "MISS": "miss"}.get(v, "und")
    return f'<span class="{c}">{v}</span>'


sc = S["score"]
# ---------------------------------------------------------------- score table
score_rows = []
for D in DS:
    m = S["per_D"][D]
    score_rows.append([f"D{D}", f"[{m['bracket'][0]}, {m['bracket'][1]})", m["label"],
                       f"[{P['per_D'][D]['r1_bracket'][0]}, {P['per_D'][D]['r1_bracket'][1]})",
                       badge(sc["H-1"]["r1"]["per_D"][D]),
                       f"[{P['per_D'][D]['r0_bracket'][0]}, {P['per_D'][D]['r0_bracket'][1]})",
                       badge(sc["H-1"]["r0"]["per_D"][D]),
                       m["first_fail_reason"]["main"], f(m["first_fail_reason"]["ITL_share"]), f(m["first_fail_reason"]["TTFT_share"]),
                       badge(sc["H-3"]["r1"]["per_D"][D]), badge(sc["H-3"]["r0"]["per_D"][D])])
score_tab = tab(["D", "실측 구간", "라벨", "r1 예측", "H-1 r1", "r0 예측", "H-1 r0", "첫 실패 주 사유", "ITL 비율", "TTFT·drain 비율",
                 "H-3 r1", "H-3 r0"], score_rows)
other_tab = tab(["항목", "r1", "r0"], [
    ["H-2 (D64 구간이 D34보다 엄격히 아래)", badge(sc["H-2"]["r1 (D64 strictly below D34)"]), badge(sc["H-2"]["r0 (D64 >= D34)"])],
    ["H-4 (D16 &lt; D24 &lt; D34)", badge(sc["H-4"]), badge(sc["H-4"]) + " (같은 항목)"],
    ["H-5 (D34가 나머지 네 분할 중 실측 최선의 한 단 이내)", badge(sc["H-5"]), "—"]])

# ---------------------------------------------------------------- recompute
R = X["recompute"]
rec_rows = [[k, f"{v:g}"] for k, v in R["max_abs"].items()]
rec_tab = tab(["열 (33단 전체)", "봉인 분석기와의 최대 절대 차"], rec_rows)

# ---------------------------------------------------------------- descriptive table
drows = []
for D in DS:
    for r, x in sorted(X["rows"][D].items(), key=lambda t: float(t[0])):
        over = x["ttft_le_slo_share"] < 0.5
        fs = x["fail_share"]
        c = x["clk"]
        drows.append([f"D{D}", r + (" †" if over else ""), f(x["attainment"]),
                      " / ".join(f(x["attainment_per_seed"][s], 3) for s in SEEDS),
                      " / ".join(f(v, 0) for v in x["ttft_ms"].values()),
                      " / ".join(f(v, 1) for v in x["itl_ms"].values()),
                      f(x["itl_over_slo_step_share"], 4), f(x["in_system_mean"], 1),
                      f(fs.get("ITL", 0), 3), f(fs.get("TTFT", 0), 3), f(fs.get("TTFT_ITL", 0), 3), f(fs.get("DRAIN", 0), 3), f(fs.get("ERROR", 0), 4),
                      f(x["ttft_le_slo_share"], 3), f(x["ttft_cliff_share"], 4),
                      f"{x['send_delay_ms']['p99']:.2f} / {x['send_delay_ms']['max']:.1f}",
                      f(c["sw_power_cap_frac_mean"], 3), f(c["sm_mhz_median"], 0), f(c["power_w_median"], 0),
                      ",".join(str(v) for v in x["switch_count"])])
desc_tab = tab(["D", "도착률", "달성률", "seed 301/302/303/304", "TTFT p50/p95/p99 ms", "ITL p50/p95/p99 ms", "60 ms 초과 step",
                "시스템 안 평균 요청 수", "실패 ITL", "TTFT", "TTFT+ITL", "drain", "오류", "TTFT≤SLO", "SLO ±5% 안", "송신 지연 p99/max ms",
                "SW power cap 노출", "SM MHz 중앙", "전력 W 중앙", "switch_count"], drows, "small")

# ---------------------------------------------------------------- seed 303
cells = X["seed303"]["cells"]
s_rows = []
for D in ("34", "44", "64", "24"):
    for s in SEEDS:
        c = cells[f"HOLDW1_D{D}_r4.788_s{s}"]
        s_rows.append([f"D{D}", s + (" ◆" if s == "303" else ""), c["boot"], c["start_utc"], f(c["attainment"]),
                       f(c["realized_rate"], 2), f(c["last_arrival_s"], 1), c["max_arrivals_10s"], c["max_arrivals_30s"], c["max_arrivals_60s"],
                       c["input_tokens_sum"], f(c["input_tokens_mean"], 0), c["n_input_ge_2000"], c["max_input_tokens_10s"], c["output_tokens_sum"],
                       f(c["ttft_p50"], 0), f(c["ttft_p95"], 0), f(c["itl_p95"], 1), f(c["in_system"], 1),
                       "—" if c["fail_arrival_first_s"] is None else f(c["fail_arrival_first_s"], 1),
                       f(c["send_delay_max_ms"], 1), f(c["clk"]["sw_power_cap_frac"], 3), f(c["clk"]["power_w_median"], 0)])
s303_tab = tab(["D", "seed", "boot", "시작(UTC)", "달성률", "실현 도착률 req/s", "마지막 도착 s", "최대 도착 10s", "30s", "60s",
                "입력 token 합", "입력 평균", "입력 ≥2000 건", "10s 최대 입력 token", "출력 token 합", "TTFT p50", "TTFT p95", "ITL p95",
                "시스템 안 평균", "첫 실패 요청 도착 s", "송신 지연 max ms", "power cap 노출", "전력 W 중앙"], s_rows, "small")
rr = X["seed303"]["realized_rate"]
rr_tab = tab(["등록 도착률"] + [f"seed {s}" for s in SEEDS],
             [[r] + [f(rr[r][s], 3) for s in SEEDS] for r in sorted(rr, key=float)])

# ---------------------------------------------------------------- sensitivity
SE = X["sensitivity_leave_one_seed_out"]
sens_rows = []
for k in ("all", "drop_301", "drop_302", "drop_303", "drop_304"):
    v = SE[k]
    sens_rows.append([{"all": "4 seed (봉인)"}.get(k, k.replace("drop_", "seed ") + " 제외"),
                      *[f"[{v['brackets'][D][0]}, {v['brackets'][D][1]})" for D in DS],
                      f(v["att_4788"]["34"]), " ".join(f"{D}:{v['H-1 r1'][D][0]}" for D in DS),
                      " ".join(f"{D}:{v['H-1 r0'][D][0]}" for D in DS),
                      badge(v["H-2 r1"]), badge(v["H-4"]), badge(v["H-5"])])
sens_tab = tab(["seed 집합", "D16", "D24", "D34", "D44", "D64", "D34 @4.788 달성률", "H-1 r1 (H/M)", "H-1 r0 (H/M)", "H-2 r1", "H-4", "H-5"],
               sens_rows, "small")
cb_rows = [[k, f(v["ttft_x0.95"]), f(v["ttft_x1.0"]), f(v["ttft_x1.05"]), f"{v['seed_mean']:.3f} ± {v['seed_sd']:.3f}"]
           for k, v in sorted(CB.items())]
cb_tab = tab(["분할@단", "TTFT 문턱 ×0.95", "×1.00 (등록)", "×1.05", "seed 달성률 평균 ± SD (n=4)"], cb_rows)

# ---------------------------------------------------------------- residual table (cost model a)
res_rows = []
for D in DS:
    m = idx(S["per_D"][D]["bracket"][0])
    p1 = idx(P["per_D"][D]["r1_bracket"][0])
    p0 = idx(P["per_D"][D]["r0_bracket"][0])
    res_rows.append([f"D{D}", m, p1, f"{m - p1:+d}", "/".join(f"{v:.3f}" for v in P["per_D"][D]["r1_lam_cap_rho_1.13_1.16_1.19"]),
                     "ITL", S["per_D"][D]["first_fail_reason"]["main"], p0, f"{m - p0:+d}", f"{P['per_D'][D]['r0_lam_cap']:.3f}",
                     {"16": "ITL", "24": "ITL"}.get(D, "TTFT")])
res_tab = tab(["D", "실측 하단 단 k", "r1 하단 k", "r1 잔차(단)", "r1 용량 [모델] ρ 1.13/1.16/1.19", "r1 구속", "실측 주 사유",
               "r0 하단 k", "r0 잔차(단)", "r0 용량 [모델]", "r0 구속"], res_rows)

# ---------------------------------------------------------------- audit sensitivity (claims audit, 2026-11-18)
AS = json.loads((HERE / "audit_sensitivity.json").read_text())
_AUD = {  # values stated in the audit verdict (k of the bracket floor per split, H-2 r1, H-5) -- for cross-check
    "registered (ITL 60 ms, whole cell)": ([1, 4, 6, 7, 7], "MISS", "HIT"),
    "first half of arrivals": ([1, 4, 7, 7, 7], "MISS", "HIT"),
    "second half of arrivals": ([1, 4, 6, 6, 7], "MISS", "HIT"),
    "ITL threshold 63 ms": ([2, 5, 6, 7, 7], "MISS", "HIT"),
    "ITL threshold 57 ms": ([0, 4, 6, 7, 7], "MISS", "HIT"),
    "ITL threshold 55 ms": ([0, 3, 5, 7, 7], "MISS", "MISS")}
_KO = {"registered (ITL 60 ms, whole cell)": "등록값 (ITL 60 ms, 셀 전체)", "first half of arrivals": "셀 앞 절반 도착만",
       "second half of arrivals": "셀 뒤 절반 도착만", "ITL threshold 63 ms": "ITL 문턱 63 ms (+5%)",
       "ITL threshold 57 ms": "ITL 문턱 57 ms (−5%)", "ITL threshold 55 ms": "ITL 문턱 55 ms (−8%)"}
as_rows, as_mismatch = [], 0
for name, v in AS["variants"].items():
    ks = [v[D]["k_lo"] for D in DS]
    h2, h5 = v["H-2 r1 (D64 strictly below D34)"], v["H-5"]
    same = (ks, h2, h5) == _AUD[name]
    as_mismatch += not same
    as_rows.append([_KO[name]] + [f"k{v[D]['k_lo']} · {v[D]['first_fail_main']} ({v[D]['first_fail_counts']['ITL']}/{v[D]['first_fail_counts']['TTFT_or_DRAIN']})"
                                  for D in DS] + [badge(h2), f"{badge(h5)} (차 {v['H-5 gap (best other - D34, rungs)']}단)",
                                                  "일치" if same else f"불일치 — 감사 값 {_AUD[name]}"])
as_tab = tab(["바꾼 것", "D16", "D24", "D34", "D44", "D64", "H-2 r1", "H-5", "감사 판정서 표와 대조"], as_rows, "small")
ps_rows = [[k.replace(" - ", " − ").replace(" @ ", " @ "), v["gt"], v["eq"], v["lt"]] for k, v in AS["paired_sign_per_seed"].items()
           if float(k.split("@")[1]) >= 4.1635]
ps_tab = tab(["분할 쌍 @ 등록 도착률", "앞 분할 달성률이 큰 seed 수", "같은 seed 수", "작은 seed 수"], ps_rows)
ci_rows = [[k, f(v["pooled"]), f"{v['seed_mean']:.3f} ± {v['t95_halfwidth']:.3f}", f(v["seed_sd"]), "포함" if v["includes_0.90"] else "불포함"]
           for k, v in AS["seed_t_interval_boundary_rungs"].items()]
ci_tab = tab(["분할 @ 단 (구간 하단·상단)", "4 seed 합산 달성률 (등록 규칙)", "seed 평균 ± t 95% 반폭 (자유도 3)", "seed SD", "0.90 포함 여부"], ci_rows)
sat_rows = [[k, v["n"], f(v["median_ms"], 1), v["n_over_60"], v["n_over_57"], v["n_over_55"]] for k, v in AS["per_request_itl_p95"].items()]
sat_tab = tab(["분할 @ 단", "요청 수", "요청별 ITL p95 중앙값 (ms)", "&gt; 60 ms", "&gt; 57 ms", "&gt; 55 ms"], sat_rows)

CJ = X["clk_job"]
_all = [(D, r, x) for D in DS for r, x in X["rows"][D].items()]
n_dly10 = sum(1 for _, _, x in _all if x["send_delay_ms"]["max"] > 10)
max_dly = max(x["send_delay_ms"]["max"] for _, _, x in _all)
sm_set = "/".join(sorted({f"{x['clk']['sm_mhz_median']:.0f}" for _, _, x in _all}))
cap_rng = ", ".join(f"D{D} {min(x['clk']['sw_power_cap_frac_mean'] for x in X['rows'][D].values()):.3f}–{max(x['clk']['sw_power_cap_frac_mean'] for x in X['rows'][D].values()):.3f}" for D in DS)
_rat = [v / float(r) for r, d in X["seed303"]["realized_rate"].items() for v in d.values()]
rr_lo, rr_hi = min(_rat), max(_rat)
itl_max = max(x["itl_ms"]["p95"] for D, _, x in _all if D in ("34", "44", "64"))
job = HERE.parent.name

doc = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>D* r1 hold-out 결과 분석 (2026-11-18)</title>
<style>
body{{font-family:"Noto Sans CJK KR","Noto Sans KR",sans-serif;max-width:1500px;margin:24px auto;padding:0 18px;line-height:1.55;color:#222}}
h1{{font-size:1.5em}} h2{{border-bottom:2px solid #ccc;padding-bottom:3px;margin-top:2em}} h3{{margin-top:1.4em}}
table{{border-collapse:collapse;margin:8px 0 14px}} th,td{{border:1px solid #bbb;padding:3px 7px;text-align:right}}
th{{background:#f0f0f0}} td:first-child,th:first-child{{text-align:left}}
table.small{{font-size:0.78em}} .hit{{color:#0a7a0a;font-weight:bold}} .miss{{color:#b00;font-weight:bold}} .und{{color:#a60}}
.box{{background:#f7f7f2;border-left:4px solid #888;padding:8px 14px;margin:10px 0}} .warn{{border-left-color:#c60}}
img{{max-width:100%;border:1px solid #ddd;margin:6px 0}} code{{background:#eee;padding:0 3px}} .tag{{color:#a60;font-weight:bold}}
</style></head><body>
<h1>D* 모형 r1 hold-out — 짧은 대화 워크로드의 일정 도착률 사다리, static 분할 5개 (결과 분석, 2026-11-18)</h1>
<p>Job <code>{job}</code> · Nemotron-Nano-9B-v2 · VESSL A100-SXM4-80GB 1장 (GPU UUID <code>GPU-ff9dc35e…</code>, 드라이버 580.178.04) ·
공개 PD-mux 루프, static 비sticky 분할 D ∈ {{16, 24, 34, 44, 64}} · W1 · 일정 Poisson 도착률 · prefill eager(decode CUDA graph ON) ·
사전등록 <code>PREREG_DSTAR_R1_HOLDOUT_rev1_2026-11-17.md</code>(봉인) · 작성: result-analyst. <b>기술 측정</b>이다 — 정책 비교·우열 판정이 아니고,
사전 예측의 항목별 HIT/MISS만 낸다. 판정값은 봉인 분석기 <code>ch_analyze.py</code> 출력(<code>analysis/holdout_result.json</code>) 그대로이며,
이 문서의 추가 값은 전부 [사후·기술값]이다. <b>감사 반영판</b>: claims-auditor 1회(2026-11-18, 판정서 <code>AUDIT_dstar_r1_holdout_2026-11-18.html</code>)의 B1·B2와 MINOR 6건을 반영했다(§10–§12). 인용은 §11 허용 문장만.</p>

<div class="box"><b>요약</b><br>
· 독립 재계산(원 segment 파일, 별도 코드)이 봉인 분석기의 33단 전부와 <b>차 0</b>으로 일치한다(요청 수·good·사유·percentile·seed별 달성률·구간).<br>
· 실측 구간: D16 [2.07, 2.38) · D24 [3.15, 3.62) · D34 [4.16, 4.79) · D44 [4.79, 5.51) · D64 [4.79, 5.51). 전부 BRACKETED, 비단조 없음.<br>
· 등록 항목: H-1 r1 D44·D64 MISS(나머지 HIT), r0 전부 HIT · <b>H-2 r1 MISS / r0 HIT</b> · H-3 r1 D34·D44·D64 MISS / r0 전부 HIT · H-4 HIT · H-5 HIT.<br>
· 등록 ITL 문턱 60 ms에서 D16·D24는 ITL로, D34·D44·D64는 TTFT로 실패한다(D34의 ITL 여유는 약 5% — 문턱 57 ms에서 첫 실패 사유가 동률, 55 ms에서 ITL로 바뀐다, §5). D34–D64에서는 과부하 단에서도 60 ms 초과 step 비율이 0.13% 이하이고 ITL p95(단 전체 token 풀)가 {itl_max:.1f} ms 이하다.<br>
· D34 구간은 seed 303 하나에 걸려 있다(seed 303 제외 시 D34 = [4.79, 5.51), D44·D64와 같은 단). 이 seed의 4.788 단 도착열은 718건이 131.9초에 들어온 열로, 실현 도착률이 5.44 req/s(등록 4.788)다. 원인 단정은 하지 않는다.<br>
· 접는 기준 §7: H-2 MISS 행과 H-5 HIT 행이 동시에 걸린다 — r1 lockstep 간격 항 철회·prefill 묶음 처리(A4) 재검토, 새 식은 새 사전 예측 없이 인용 금지. H-5 HIT는 "r1이 고른 D34가 실측 최선의 한 단 아래"라는 뜻이며 r1 용량 순서가 맞았다는 뜻이 아니다. <b>§7 첫 행의 "닫는다"는 사용자 결정 대기다</b>(감사 B2, §6).<br>
· 구간 위치의 정밀도는 ±1단이다(seed 하나, 셀 앞/뒤 절반, ITL 문턱 ±5%에 각각 한 단 움직인다). 경계 단의 통과/실패는 4 seed t 구간으로는 확정되지 않았다(§5).</div>

<h2>1. 무결성·재계산</h2>
<ul>
<li>셀 {R['n_cells']}/132, 요청 {R['n_requests']:,}건(PREREG 78,372와 같음). 끊긴 셀(<code>cells_cut</code>) 0, 서버 사망 셀 0, poisoned segment 파일 {R['poisoned_segment_files']}, boot 재시도 0(5 boot 전부 첫 시도 done), 무효 셀 0. <code>switch_count</code> 값 집합 = {R['switch_count_values']}.</li>
<li>run 레코드와 raw segment 파일의 요청(id·TTFT·token ITL·완료 시각)이 어긋난 셀: {R['run_record_vs_segment_mismatch_cells']}. 같은 (도착률, seed)의 요청 열이 다섯 분할에서 같음: {R['arrival_sequence_identical_across_splits']}.</li>
<li>오류 요청은 전체에서 1건(D16 2.7376 seed 302, <code>CLIENT_EXCEPTION</code> Connection reset by peer). 셀 무효 기준(0.5)과 무관.</li>
<li>재계산 경로: <code>analysis/extra_analysis.py</code>가 <code>raw/segments/&lt;셀&gt;/*.jsonl</code>를 직접 읽고, percentile을 별도로 구현(정본 규약과 같은 선형 보간), good = 오류 없음 ∧ TTFT ≤ 3000 ms ∧ 요청 내부 token ITL p95 ≤ 60 ms ∧ 완료 ≤ 그 셀 마지막 예정 도착 + 120 s, 사유 분류 순서는 PREREG §6(오류 → drain → TTFT(±ITL) → ITL).</li>
</ul>
{rec_tab}
<div class="box warn"><b>봉인 분석기 출력의 결함 1건(판정 무영향)</b>: <code>holdout_result.json</code>의 33단 행 중 <code>clk</code> 블록이 있는 행은 {R['sealed_rows_with_clk']}/{R['rows']}이다.
봉인 공용 파서 <code>ph_covariates.parse_clk</code>가 nvidia-smi 시각(컨테이너 UTC)을 분석 기계의 지역 시간대(이 기계 KST, +9 h)로 해석해 모든 셀 창에 표본이 0개가 됐다. 최상위 <code>"clk": true</code>는 파일을 읽었다는 뜻일 뿐이다.
등록 판정은 clk를 쓰지 않으므로 HIT/MISS에 영향이 없다. 이 문서의 clk 열은 <code>extra_analysis.py</code>가 UTC로 파싱해 meta의 <code>clk.csv</code>(224,295 표본)에서 계산했다.
또 회수된 <code>raw/clk/&lt;job&gt;.csv</code>는 meta <code>clk.csv</code>의 앞부분(끝 85줄 없음)이라 meta 쪽을 썼다. 봉인 파일은 고치지 않았다 — 수리 여부는 다음 하네스의 몫이다.</div>

<h2>2. 등록 채점 (봉인 분석기 값 그대로)</h2>
{score_tab}
{other_tab}
<p>H-2: 실측 D64 하단 = D34 하단 + 1단이므로 r1의 "D64가 D34보다 엄격히 아래"는 MISS, r0의 "D64 ≥ D34"는 HIT. H-3 r1 MISS 세 분할의 첫 실패 단에서 ITL 실패 비율은 0이다.
§6.1 검출력: 판정이 seed 하나로 바뀔 수 있는 항목은 §5 민감도에서 따로 보인다. <b>PREREG §6.1의 검출력 근거("±1단 오배치는 참 달성률이 0.90 ± 0.03 안인 단에서만 생긴다")는 분석 단위를 요청으로 잡은 것이라 성립하지 않았다</b>(감사 주장 7) — 실효 단위는 seed(도착열)이고 n = 4다. 영향받지 않는 것은 H-2와 H-4(D24 k4 대 D34 k6, 2단 차), 약해지는 것은 H-1의 경계 칸(r0 D16·D34, r1 D24)과 H-5의 "한 단 아래"라는 크기다.</p>
<img src="figures/a_attainment_vs_rate.png" alt="a">
<p>그림 (a): 각 분할의 4 seed 합산 달성률. 녹색 띠는 r1, 회색 빗금은 r0 예측 구간. D44·D64에서 r1 구간(3.62–4.16, 3.15–3.62)은 실측 곡선이 1.0에 붙어 있는 영역이다.</p>

<h2>3. 기술값 표 (PREREG §5 병기 항목)</h2>
<p>† = TTFT ≤ SLO 비율 0.5 미만(과부하 단). 이 단들의 달성률 값은 기록하되, 분할 간 차이의 % 크기는 쓰지 않는다(threshold-goodput이 셀 길이에 의존하는 영역; 게이트 metric cliff). ITL 열은 단 전체 token 풀의 percentile이고, 요청 판정은 요청 내부 p95다.
"시스템 안 평균 요청 수"는 도착→완료(대기 포함, PREREG §9-6). clk는 셀 창 평균의 SW power cap 노출 비율(이 Job의 throttle 표본은 전부 SW power cap 비트, 다른 비트 0), SM 클럭·전력은 셀별 중앙값의 중앙값. 전력 한도 400 W.</p>
{desc_tab}
<ul>
<li>Job 전체 clk: 표본 {CJ['samples']:,}, idle 외 사유 표본 {CJ['non_idle_reason_samples']:,} — 전부 SW power cap. 셀 창 안 표본 {CJ['samples_in_cell_windows']:,} 중 노출 {CJ['in_cells_sw_power_cap_frac']:.3f}. SM 클럭 단 중앙값은 33단 모두 {sm_set} MHz(최대 클럭 1410).</li>
<li>분할별 노출(단 평균의 범위): {cap_rng}. 분할당 boot 1개이고 boot 순서가 D34→D16→D24→D64→D44라 노출 차이는 분할·시각과 교락된다(PREREG §9-2·§9-9).</li>
<li>cgroup CPU: <code>nr_throttled</code> 62 / <code>nr_periods</code> 224,942, 누적 throttle 시간 약 208 s(6.2시간 Job 전체). 송신 지연 p99는 33단 모두 2.2 ms 이하이고, 최대값이 10 ms를 넘는 단은 {n_dly10}개(최대 {max_dly:.0f} ms)다.</li>
<li>switch_count = 0 (static arm, 132셀 전부 확인). split 체류는 셀마다 지정 D 하나(<code>split_dwell_note</code>: 동거 중 목표값이지 실현 할당 아님).</li>
</ul>
<img src="figures/c_fail_reasons.png" alt="c">
<p>그림 (c): D16·D24의 실패는 ITL(파랑), D34·D44·D64는 TTFT(빨강). D24는 4.79 단부터 TTFT와 ITL이 같이 실패한다(과부하).</p>
<img src="figures/d_itl_ttft_p95_vs_rate.png" alt="d">
<p>그림 (d): D34–D64의 ITL p95는 도착률을 올려도 도착률을 올려도 평평해지고 최대 {itl_max:.1f} ms로 60 ms를 넘지 않는다. TTFT p95는 4.16→4.79 사이에서 수백 ms에서 수천 ms로 뛴다.</p>

<h2>4. seed 303 @ 4.788 req/s — 본 것</h2>
<img src="figures/b_attainment_per_seed.png" alt="b">
{s303_tab}
<p>등록 도착률별 seed의 실현 도착률 ((n−1) / 마지막 예정 도착 시각):</p>
{rr_tab}
<img src="figures/e_seed303_arrivals_ttft.png" alt="e">
<h3>관찰 (원인 단정 아님)</h3>
<ul>
<li><b>도착열</b>: 4.788 단 seed 303 열은 718건이 131.9초 안에 도착한다 — 실현 도착률 5.44 req/s로 등록값보다 다음 단(5.51)에 가깝다. 같은 단 다른 seed는 4.41–4.91. 이 열은 네 분할에 같은 바이트로 들어갔다. 이 단에서 seed 303은 네 분할(D24 포함) 모두 달성률 최저이고, D24·D34에서는 seed 달성률 순서가 실현 도착률 순서와 같다(304 &gt; 301 &gt; 302 &gt; 303; D44·D64는 나머지 세 seed가 0.999–1.0으로 동률). 다른 단에서 seed 303의 실현 도착률은 등록값 근처다(5.5062 단에서는 오히려 네 seed 중 최저 5.41이며, 그 단에서 seed 303 달성률은 분할마다 순위가 다르다 — 실현 도착률만으로 seed 차이가 설명된다고 쓰지 않는다).</li>
<li><b>긴 프롬프트</b>: seed 303 열의 입력 token 합(157,119)·평균(219)·2,000 token 이상 요청 수(13)·10초 창 최대 입력 token(16,285)은 네 seed 범위 안이고 최대가 아니다(최대는 통과한 seed 301: 193,023 · 20건 · 26,205). 긴 프롬프트 군집은 관찰되지 않았다. 출력 token 합도 네 seed 중 둘째로 작다.</li>
<li><b>시간 경과</b>: D34 seed 303 셀에서 10초 창별 TTFT 중앙값이 약 30초 지점부터 계속 커져(약 1 s → 11 s) 셀 끝까지 줄지 않는다. 다른 seed는 일시 상승 뒤 내려온다. 첫 실패 요청의 도착 시각은 D34 52 s, D44 89 s, D64 95 s. 대기열이 쌓이는 모양이며, 실패 사유는 세 분할 모두 TTFT 100%다(ITL p95 43–57 ms).</li>
<li><b>전력 한도 창</b>: 세 seed-303 셀은 서로 다른 boot·시각(11:30, 14:41, 15:35 UTC)에 돌았다. power cap 노출 0.17 / 0.22 / 0.22는 같은 분할 다른 seed(0.12–0.24) 범위 안이고, 노출이 가장 큰 D64 seed 301 셀(0.243)은 달성률 1.0이다. 전력·SM 클럭 중앙값도 다른 seed와 같은 수준이다.</li>
<li><b>송신 지연</b>: D34 seed 303 셀의 최대 82 ms는 셀 시작 1.2 s 지점의 요청 1건이다(10 ms 초과 1건). 나머지 셀은 최대 4.6–6.6 ms. 실패 구간(52 s 이후)과 겹치지 않는다.</li>
<li><b>보지 못한 것</b>: 엔진 쪽 계측(PHASE_EVENTS·telemetry)이 꺼져 있어 batch 크기·prefill 묶음·대기열 길이를 엔진에서 직접 보지 못했다. "실현 도착률이 높은 열이 용량 경계 바로 위로 올라갔다"는 해석은 위 사실과 모순되지 않지만, 검증된 원인이 아니다.</li>
</ul>

<h2>5. 민감도 (사전등록 판정은 §2 값 그대로)</h2>
<p>봉인 채점 함수(<code>ch_analyze.split_capacity</code>·<code>score</code>)를 seed 목록만 메모리에서 바꿔 다시 부른 결과다. seed 303만 빼는 것은 사후 선택이므로, 네 seed 각각을 빼는 경우를 모두 보인다.</p>
{sens_tab}
<ul>
<li>seed 303 제외: D34 구간이 [4.79, 5.51)로 한 단 올라 D44·D64와 같은 단이 된다. H-2 r1은 여전히 MISS(같은 단은 "엄격히 아래"가 아님), H-4 HIT, H-5 HIT(동률), H-1 r1 D34 HIT 유지, H-3 사유 분류 변화 없음.</li>
<li>seed 301 제외: D16 [2.38, 2.74)·D24 [3.62, 4.16)로 각각 한 단 오른다(r0 H-1 D16이 MISS로 바뀜). 즉 단 판정의 seed 의존은 D34만의 일이 아니다 — D16 2.38 단(seed 301 0.784), D24 3.62 단(301·302 0.73·0.79)도 seed 하나가 판정을 가른다.</li>
<li>H-2·H-4·H-5는 다섯 경우 모두 같은 값이다. 흔들리는 것은 H-1의 일부 칸(r0 D16)과 구간 위치(D16·D24·D34의 ±1단)다.</li>
<li>seed 간 분산: 경계 단의 seed 달성률 SD는 0.04–0.24로, PREREG §6.1의 이항 표준오차(0.006–0.009)나 셀 내 상관 [제안] 값(0.015–0.03)보다 훨씬 크다(아래 표).</li>
</ul>
<h3>metric cliff (TTFT 문턱 ±5%, 기술값 — 재채점 아님)</h3>
{cb_tab}
<p>TTFT 문턱을 ±5% 움직여도 구간을 정하는 단의 통과/실패는 바뀌지 않는다(D34 4.788: 0.861–0.880, D44·D64 4.788: 0.936–0.965). <b>TTFT 문턱에 한해서는</b> 경계 단 판정을 흔드는 것이 문턱보다 seed(도착열) 쪽이다. TTFT가 SLO ±5% 안인 요청 비율은 전 단에서 4.4% 이하. <b>ITL 문턱은 그렇지 않다</b>(아래, 감사 B1).</p>
<h3>ITL 문턱 ±5%·셀 절반 (감사 B1 — 기술값, 재채점 아님) [사후]</h3>
<p><code>audit_sensitivity.py</code>가 raw segment에서 다시 계산했다. 칸 = 구간 하단 단 k · 첫 실패 주 사유 (첫 실패 단의 ITL 실패 요청 수 / TTFT·drain 실패 요청 수). SLO를 바꿔 본 행은 문턱 민감도 기술일 뿐, 그 SLO에서의 결과로 인용하지 않는다(재스코어 금지).</p>
{as_tab}
<ul>
<li>ITL 문턱 ±5%에서 D16·D24 구간이 한 단 움직인다(63 ms: k2·k5, 57 ms: D16 k0). 즉 ITL 구속 분할은 ITL 문턱의 metric cliff 위에 있다.</li>
<li>D34는 등록 문턱에서 TTFT 구속이지만 ITL 여유가 약 5%다: 57 ms에서 첫 실패 단의 ITL 365건 대 TTFT 366건(사실상 동률), 55 ms(−8%)에서는 ITL 구속으로 바뀌고 한 단 내려가 H-5가 MISS(2단 차)가 된다. D44·D64의 TTFT 구속은 55–63 ms 전부에서 유지된다.</li>
<li>셀 절반: 앞 절반만 보면 D34가 한 단 올라가고(k7), 뒤 절반만 보면 D44가 한 단 내려간다(k6). TTFT 구속 분할의 150초 구간은 대기열이 쌓이는 도중의 값이라 위로 치우친다 — 지속 용량은 같거나 낮다. PREREG §9-7은 ITL 구속 분할 쪽 치우침을 예상했으나 D16·D24는 두 절반에서 같았다.</li>
<li>H-2 r1은 여섯 경우 모두 MISS다. 감사 판정서의 표와 대조: 불일치 {as_mismatch}건.</li>
</ul>
<h3>요청별 ITL p95 (포화 단) [사후]</h3>
{sat_tab}
<p>D64는 6.33 req/s에서도 요청별 ITL p95가 60 ms를 넘는 요청이 0건이다. D34는 중앙값이 약 57 ms로 문턱 바로 아래다.</p>
<h3>seed 단위 쌍대 부호 (같은 도착열이 다섯 분할에 들어감) [사후]</h3>
{ps_tab}
<p>D64가 D34 이상인 것은 4.788에서 4/4 seed(동률 1 포함), 5.51·6.33에서 4/4 seed 엄격. 5.51 이상은 과부하 셀이라 부호만 쓰고 크기는 쓰지 않는다.</p>
<h3>4 seed t 구간 (경계 단) [사후]</h3>
{ci_tab}
<p>구간을 정하는 실패 단(D16 2.38, D24 3.62, D34·D44·D64의 경계)에서 seed 평균의 t 95% 구간이 0.90을 포함한다. 즉 경계 단의 통과/실패는 seed 단위로는 통계적으로 확정되지 않았고, 구간은 합산 비율 규칙의 출력이다.</p>

<h2>6. 접는 기준 §7 적용</h2>
<table><thead><tr><th>걸린 행</th><th>§7 문구 그대로의 다음 행동</th></tr></thead><tbody>
<tr><td>H-2 MISS</td><td>r1의 lockstep 간격 항을 철회하고 prefill 묶음 처리(A4)를 원인으로 재검토한다. 새 식은 새 사전 예측 없이는 인용하지 않는다.</td></tr>
<tr><td>H-5 HIT</td><td>Nano·A100·공개 루프·이 워크로드 범위에서 "모형이 고른 static 분할이 실측 최선의 한 단 이내"로 닫는다. result-analyst 분석 → claims-auditor 1회.</td></tr>
</tbody></table>
<ul>
<li><b>두 행이 동시에 걸린다.</b> §7은 두 행의 우선순위를 정하지 않았다. 내용상 충돌은 없다: H-5는 "고른 분할의 위치", H-2는 "식의 한 항"에 대한 것이다. 다만 H-5로 "닫는" 대상이 r1 식이면 그 식의 핵심 항(lockstep 간격)이 같은 Job에서 철회되므로, 닫는 문장은 "r1이 고른 분할 D34"의 위치 사실로만 쓸 수 있고 "r1 식이 맞다"로 쓸 수 없다. 어느 쪽으로 닫을지는 사용자 결정 몫이다.</li>
<li><b>감사 판정(B2) — "닫는다"는 사용자 결정 대기.</b> 철회 뒤에는 r1이 살아 있는 모형이 아니고 "r1에서 항을 뺀 식"은 새 식이라 둘째 행에 따라 인용할 수 없으므로, 첫 행의 "닫는다"를 걸 살아 있는 모형이 없다. r0로 바꿔 끼워 닫는 것은 사후 교체다(H-5는 r0에 대해 등록되지 않았다). 허용 폭 ±1단이면 다섯 분할 중 세 개(D34·D44·D64)가 H-5를 만족한다(기저 3/5). 선택지: <b>(a) 닫지 않음 — r1이 고른 분할의 위치 사실만 기록 [감사 권고]</b> · (b) 고원으로 기술(D34–D64가 ±1단 안), 모형 선택 주장 없음 [(a)와 같이 써도 됨] · (c) 새 식(A4 반영)의 사전 예측을 만들어 새 hold-out에서 시험(새 Job 필요). 결정 전에는 정본·COSTMODEL·CONSENSUS §6에 "모형이 best static을 고른다"로 올리지 않는다.</li>
<li><b>H-5 HIT의 뜻</b>: 실측 D34 하단(4.16)이 다른 네 분할의 최선(D44·D64 하단 4.79)의 한 단 아래다. r1은 D34 &gt; D44 &gt; D24 &gt; D64 &gt; D16 순서를 예측했으나 실측은 D44 = D64 ≥ D34 &gt; D24 &gt; D16이다. D34는 최선이 아니라 최선의 한 단 아래이고, r1이 D34를 고른 근거(D44·D64가 lockstep 간격 때문에 ITL로 막힘)는 H-2·H-3에서 관찰되지 않았다. 즉 맞은 것은 "고른 분할이 허용 폭 안"이지 "고른 이유"가 아니다.</li>
<li><b>H-5 HIT의 한계</b>: 허용 폭 ±1단(15%)은 [제안] 값이다. D34의 단은 seed 303 하나로 정해졌다(빼면 최선과 동률). 분할당 boot 1개라 boot 간 변동이 분할과 교락된다. 셀 150초는 지속 용량이 아니다. GPU 1대, 반복 없음. 이 셀은 일정 도착률 ShareGPT이며 정책 비교 벤치가 아니므로 D34·D44·D64 어느 것도 Nano 운영 기본 static(결정 40/43)으로 인용하지 않는다(PREREG §0).</li>
<li><b>H-2 MISS의 한계</b>: PREREG §9-9 — 입력 계수(비용 항·ρ)를 다른 GPU·Job에서 쟀으므로 MISS가 "식 구조 오류"인지 "기판 이동"인지 가르지 못한다. 그러나 D34–D64가 TTFT로 실패하고 ITL 초과 step이 0.13% 이하라는 관찰은 기판 이동만으로는 r1이 예측한 ITL 구속과 맞지 않는다는 방향을 준다(사후 관찰, 미감사).</li>
</ul>

<h2>7. r0 대비</h2>
<ul>
<li>r0는 이 hold-out에서 등록 항목 전부 HIT이다(H-1 5/5, H-2, H-3 5/5, H-4). 그러나 r0 H-1은 D16(r0 [1.80, 2.07), 실측 [2.07, 2.38))과 D34(r0 [4.79, 5.51), 실측 [4.16, 4.79))가 정확히 한 단 어긋난 채 허용 폭 끝에서 HIT이고, D16은 seed 301을 빼면 MISS가 된다. r0 용량 점추정의 D 순서(D16 &lt; D24 &lt; D34 &lt; D44 &lt; D64, 모델 값 1.92/3.575/4.86/5.03/5.295)는 실측 구간 순서와 모순되지 않지만, 상위 세 분할 중 D34만 한 단 아래로 나온 것은 r0 점추정이 그 사이를 가를 해상도가 없다는 뜻이기도 하다(D44·D64 실측이 같은 단).</li>
<li>r1을 만든 이유: 이전 R Job(implfix 플래그 OFF 대체물, 1 GPU, W1 EVAL 번갈이 셀) 채점에서 r0는 E-1…E-5 HIT, <b>E-6·E-7 MISS</b>(D16 LO 좋은 요청 비율을 0.023으로 예측 — A6 경성 ITL 문턱이 D16을 과도하게 막음), E-8 점추정 MISS였다(근거: <code>reports/CONSENSUS.md</code> implfix 항, <code>COSTMODEL.md</code> CM-1 행, <code>dstar_model_r1.py</code> 머리말). r1은 A6을 ITL 통과 비율로 바꾸고(변경 2) lockstep 간격 항(변경 1)을 넣었다.</li>
<li>이 hold-out에서 그 두 변경은 다르게 나왔다: r1의 D16 예측 [2.07, 2.38)은 실측과 같은 단(r0는 한 단 아래) — D16 쪽 수정 방향과 일치. 반면 lockstep 간격 항이 D44·D64를 ITL 구속으로 끌어내린 부분은 H-1 D44·D64 MISS(2·3단), H-2 MISS, H-3 MISS로 관찰되지 않았다. 이 분리는 각 변경을 따로 켠 모형을 돌려 본 것이 아니라 예측 구간의 위치로 읽은 것이다 — 변경별 기여 분해는 하지 않았다.</li>
<li>구속 종류: 첫 실패 단의 실패 사유 비율 — D16 ITL {S['per_D']['16']['first_fail_reason']['ITL_share']:.3f} / TTFT 0, D24 ITL {S['per_D']['24']['first_fail_reason']['ITL_share']:.3f} / TTFT 0, D34 ITL 0 / TTFT {S['per_D']['34']['first_fail_reason']['TTFT_share']:.3f}, D44 ITL 0 / TTFT {S['per_D']['44']['first_fail_reason']['TTFT_share']:.3f}, D64 ITL 0 / TTFT {S['per_D']['64']['first_fail_reason']['TTFT_share']:.3f}. r0의 구속 예측(D16·D24 ITL, D34 이상 슬롯 포화→TTFT)과 같은 모양이다. 단 r0가 말한 기전(슬롯 포화)을 이 Job이 엔진에서 직접 본 것은 아니다 — TTFT 실패와 시스템 안 요청 수 증가만 보았다.</li>
<li>과대해석 금지: r0 전 항목 HIT은 r0가 사전 예측 시험에서 맞았다는 기록이지, r0가 R Job에서 틀린 항목(E-6·E-7·E-8)이 해소됐다는 뜻이 아니다. 두 Job은 셀 종류(번갈이 trace 대 일정 도착률)와 GPU가 다르다.</li>
</ul>

<h2>8. 이 Job이 측정하지 않은 것</h2>
<ul>
<li>PREREG §6 질문 목록(H-1…H-5)은 전부 답이 나왔다(UNDECIDED_OPEN·NOT_SCORED 0). 아래는 질문 목록 밖이거나 설계상 관측하지 않은 것이다.</li>
<li>지속 용량: 셀 150초(PREREG §9-1). 600초 안정성 규칙과 다르다.</li>
<li>boot 간 변동: 분할당 boot 1개 — 분할 효과와 boot·시각·전력 노출이 교락(§9-2·§9-9). GPU 1대, 다른 GPU 반복 없음.</li>
<li>엔진 내부: PHASE_EVENTS·telemetry 꺼짐 — batch 크기, prefill 묶음 크기, 동거 중 decode 간격(= r1 lockstep 항의 직접 관측 대상), 대기열 길이 미관측. token ITL은 클라이언트 측 값이다.</li>
<li>seed 303 차이의 원인: 도착열 외 후보를 가를 엔진 자료 없음.</li>
<li>D44와 D64의 순서: 같은 단 — 이 사다리 해상도(15%)로는 가를 수 없다. D34와 D44·D64 사이도 seed 하나에 걸린 1단.</li>
<li>전력 한도의 분리: VESSL 컨테이너에서 전력 한도를 바꿀 수 없어 노출을 기록만 했다. piecewise CUDA graph ON 구성(prefill eager만).</li>
<li>H-2 MISS가 식 구조 때문인지 기판 이동 때문인지(§9-9) — 같은 GPU에서 비용 항을 다시 재지 않았다.</li>
<li>과도 구간 편향(§9-7)의 실제 크기.</li>
</ul>

<h2>9. cost model 기여</h2>
<h3>(a) 사전 등록 예측 대비 잔차</h3>
<p>잔차(단) = 실측 구간 하단의 사다리 번호 − 예측 구간 하단 번호 (사다리 k: 0 = 1.80 … 9 = 6.33). 모형 값은 예측 파일(<code>holdout_w1_predictions.json</code>, 커밋 <code>92c35729</code>) 그대로.</p>
{res_tab}
<table><thead><tr><th>항목</th><th>r1</th><th>r0</th></tr></thead><tbody>
<tr><td>H-2 순서 (D64 대 D34)</td><td>예측 D64 &lt; D34 · 실측 D64 = D34 + 1단 · MISS</td><td>예측 D64 ≥ D34 · HIT</td></tr>
<tr><td>H-4 (D16 &lt; D24 &lt; D34)</td><td>HIT</td><td>HIT</td></tr>
<tr><td>H-5 (D34 대 최선)</td><td>D34 = 최선 − 1단 · HIT</td><td>—</td></tr>
</tbody></table>

<h3>(b) 사후 관찰</h3>
<ul>
<li><span class="tag">[사후·미감사]</span> CM-1·CM-4: D34·D44·D64에서는 과부하 단까지 60 ms 초과 step 비율이 매우 작고 ITL p95가 60 ms 아래에서 평평하다. r1이 쓴 동거 중 decode 간격 = max(ρ·T_dec, T_span) 항이 이 셀에서 ITL 구속을 만들지 않았다. 정본 수식 §8 "lockstep·동기화" 칸(iteration = max(T_dec·ρ, T_span))의 서빙 근거 후보로 PREREG가 적은 기여는 이 Job에서 성립하지 않았다. 그 칸의 식 자체가 틀렸다는 뜻인지, W1의 짧은 프롬프트에서는 T_span이 작아 항이 걸리지 않는데 r1이 n_sp·도착률 계산에서 그 빈도를 크게 잡았다는 뜻인지는 엔진 계측 없이 가를 수 없다.</li>
<li><span class="tag">[사후·미감사]</span> CM-6: D34 이상에서 첫 실패가 TTFT(대기열)로 나오고 TTFT p95가 한 단 사이에서 수백 ms → 수천 ms로 뛴다. 이 영역의 용량은 분할보다 도착 처리율(prefill 처리)에 묶여 있는 모양이며, PREREG §7이 지목한 A4(prefill 묶음 처리 상각 없음)가 재검토 대상이다.</li>
<li><span class="tag">[사후·미감사]</span> 측정 방법: 150초 셀·n 고정 Poisson 열에서 seed별 실현 도착률이 등록값의 {rr_lo:.2f}–{rr_hi:.2f}배로 흩어지고, 경계 단의 seed 달성률 SD가 이항 표준오차의 수 배–수십 배였다. 다음 사다리 설계의 검출력 계산은 이항 SE가 아니라 seed(도착열) 분산으로 해야 한다.</li>
<li><span class="tag">[사후·미감사]</span> CM-4 전력: SW power cap 노출이 분할이 클수록 높은 경향(D16 0.04–0.07 대 D64 최대 0.25)이나 boot 순서와 교락되어 있고 SM 클럭 중앙값은 전부 최대 클럭이다.</li>
</ul>
<h3>COSTMODEL.md 진척표 반영 제안 (promote 몫, 범위: Nano-9B-v2 · A100 1장 · 공개 PD-mux 루프 · static 비sticky 분할 · W1 · 일정 도착률 · prefill eager · 150초 셀 · boot 1개/분할)</h3>
<ul>
<li><b>CM-1 행 더하기</b>: "D* r1 hold-out(일정 도착률 사다리, 1 Job·1 GPU): D16·D24 ITL 구속 구간 r1 HIT(잔차 0·−1단); A6 경성 문턱을 통과 비율로 바꾼 r1의 D16 위치가 실측과 같은 단."</li>
<li><b>CM-4 행 더하기·빼기</b>: 더하기 — "r1 lockstep 간격 항(동거 decode 간격 = max(ρ·T_dec, T_span))은 hold-out H-2 MISS로 §7에 따라 철회(D44 +2단, D64 +3단 잔차, D34 이상 첫 실패 단 ITL 실패 비율 0)". 빼기 — 정본 수식 §8 lockstep 칸의 "서빙 근거 후보"로 이 Job을 올리지 않는다.</li>
<li><b>CM-6 행 더하기</b>: "분할별 일정 도착률 용량 구간의 첫 직접 측정(규칙 출력: D16 [2.07, 2.38) · D24 [3.15, 3.62) · D34 [4.16, 4.79) · D44·D64 [4.79, 5.51), 위치 정밀도 ±1단); 등록 ITL 문턱 60 ms에서 D34 이상 TTFT 구속(D34의 ITL 여유 약 5% — 57 ms 동률·55 ms ITL 구속; D16·D24는 ITL ±5%에 한 단 이동); D34 단은 seed 하나 의존(빼면 D44·D64와 같은 단). 용량 절대값을 지속 용량으로 인용 금지."</li>
<li><b>D* 모형 상태</b>: r1 식은 철회 항을 포함하므로 "모형이 고른 static 분할이 실측 최선의 한 단 이내(H-5 HIT)"는 r1이 고른 분할의 위치 사실로만 기록(§7 첫 행 "닫는다"는 사용자 결정 뒤, 감사 B2). r0 hold-out 전 항목 HIT는 r0의 R Job MISS(E-6·E-7·E-8)와 같이 기록. 새 식(A4 반영 등)은 새 사전 예측 전 인용 금지.</li>
<li>claims-auditor 1회 완료(2026-11-18, 상한 1회). 남은 것은 사용자 결정 1건(§6). 위 (b) 사후 관찰의 [사후·미감사] 표기는 작성 시점 것이며, 감사가 허용한 문장은 §11뿐이다.</li>
</ul>
<h2>10. 감사 판정 요약 (claims-auditor 1회, 2026-11-18)</h2>
<table><thead><tr><th>주장</th><th>판정</th></tr></thead><tbody>
<tr><td>1. 실측 용량 구간</td><td>CONFIRMED(등록 규칙 출력으로서) / PLAUSIBLE(용량 추정으로서, ±1단)</td></tr>
<tr><td>2. H-2 r1 MISS → 간격 항 철회</td><td>CONFIRMED(MISS와 등록된 철회 행동; seed 제외·셀 절반·drain 120/60/없음·ITL 55/57/63·TTFT ±5% 전부 MISS) / 철회를 넘는 해석은 NOT-YET-SUPPORTED</td></tr>
<tr><td>3. H-5 HIT 문구·§7 첫 행</td><td>사실 문장 CONFIRMED / "닫는다"는 사용자 결정 필요(B2)</td></tr>
<tr><td>4. D16·D24 ITL 구속, D34 이상 TTFT 구속</td><td>PLAUSIBLE(조건부: 등록 문턱 60 ms에서; D34는 ITL cliff 위)</td></tr>
<tr><td>5. r0 hold-out 전 항목 HIT</td><td>PLAUSIBLE(기록으로만) / 지지 증거로는 NOT-YET-SUPPORTED</td></tr>
<tr><td>6. clk 결함 판정 무영향</td><td>CONFIRMED, 공시로 충분(MINOR) — 다른 캠페인 점검 1건</td></tr>
<tr><td>7. seed 간 SD ≫ 이항 표준오차</td><td>CONFIRMED(약화 요인): H-1 경계 칸·H-5 크기·구간 위치가 약해지고 H-2·H-4는 영향 없음</td></tr>
</tbody></table>
<p>철회 범위(주장 2): "r1에 쓴 동거 decode 간격 항, 이 셀(W1·prefill eager·budget 65536)에서의 적용"이다. lockstep 결합이 없다는 것, 정본 수식 §8 lockstep 칸의 식이 틀렸다는 것, A4가 원인이라는 것은 지지되지 않는다(A4는 §7이 정한 재검토 후보일 뿐). 전력 한도 노출은 D가 클수록 큰 방향(D64에 불리)이라 D64의 위치를 전력 노출로 설명할 수 없다(CAP1-R에서도 같은 모양).</p>
<h3>공시 (MINOR 6건)</h3>
<ol>
<li>셀 절반 민감도: 뒤 절반에서 D44가 한 단 내려가고 앞 절반에서 D34가 한 단 올라간다. 150초 구간은 TTFT 구속 분할에서 위로 치우친다(§5).</li>
<li>H-5의 기저 HIT 확률은 3/5다. r0가 고르는 D64도 HIT이다.</li>
<li>실행 중 분할이 실제로 지정 D였는지는 로그로 직접 확인되지 않는다(telemetry OFF). 서버 로그의 sm_counts와 ITL이 D에 단조라는 정황만 있다.</li>
<li><code>ph_covariates.parse_clk</code> 시간대 결함이 다른 캠페인의 로컬 재집계에 미쳤는지 점검이 필요하다(§1; 점검 결과는 <code>tracks/main.md</code>).</li>
<li>실현 도착률이 등록값의 {rr_lo:.2f}–{rr_hi:.2f}배로 흩어진다. seed 303은 4.788 단(5.44)이 5.51 단(5.41)보다 높다 — 단 축이 실현 도착률 기준으로는 단조가 아니다.</li>
<li>경계 단 판정은 seed 단위 신뢰구간으로 확정되지 않았다(§5 t 구간 표).</li>
</ol>

<h2>11. 허용 문장 · 금지 문장 (감사)</h2>
<h3>허용</h3>
<ul>
<li>"Nano-9B-v2, A100 1장, 공개 PD-mux 루프, static 비sticky, W1, 일정 도착률, prefill eager, 150초 셀, 분할당 boot 1개 조건에서, 등록 규칙의 출력 구간은 D16 [2.07, 2.38) · D24 [3.15, 3.62) · D34 [4.16, 4.79) · D44 · D64 [4.79, 5.51)이며, 위치 정밀도는 ±1단이다(seed, 셀 창, ITL 문턱 ±5%에 의존)."</li>
<li>"r1의 H-2는 MISS다. 사전등록 §7에 따라 r1의 동거 decode 간격 항(이 셀 적용)을 철회한다. D64는 batch 상한 포화에서도 요청별 ITL p95가 60 ms를 넘는 요청이 0건이었다."</li>
<li>"r1이 사전 등록으로 고른 D34는 이 셀에서 실측 최선(D44·D64)의 한 단 아래, 즉 허용 폭 안이었다. 같은 Job에서 r1이 그 분할을 고른 근거(D44·D64의 ITL 구속)는 관찰되지 않았다. 다섯 분할 중 세 개가 이 허용 폭을 만족한다."</li>
<li>"등록 ITL 문턱 60 ms에서 첫 실패 사유는 D16·D24가 ITL, D34–D64가 TTFT였다. D34의 ITL 여유는 약 5%다."</li>
<li>"r0의 사전 예측은 이 Job에서 전부 허용 폭 안이었다(그중 2건은 폭 끝). r0의 R Job MISS(E-6·E-7·E-8)와 함께 기록한다."</li>
<li>"D34–D64는 이 사다리 해상도에서 고원이다. D34와 D44·D64 사이 한 단은 seed 하나에 걸려 있다."</li>
</ul>
<h3>금지</h3>
<ul>
<li>"D* 모형(r1)이 Nano의 best static을 한 단 이내로 고른다 / 이 범위에서 닫혔다."</li>
<li>"D34(또는 D44·D64)가 Nano의 최선·운영 기본 static이다." (PREREG §0, 결정 40/43)</li>
<li>"lockstep 결합은 없다" / "정본 수식 §8 lockstep 칸이 반증됐다" / "A4가 원인이다."</li>
<li>"r0가 옳은 모형이다 / r0 복권 / r0로 닫는다."</li>
<li>"D34 이상은 ITL 문턱과 무관하게 TTFT 구속이다."</li>
<li>"SLO 문턱은 구간 판정을 바꾸지 않는다."</li>
<li>"용량 X req/s를 지속한다." (셀 150초)</li>
<li>"D64가 D34보다 X% 높다." (과부하 셀은 부호만)</li>
<li>"D34가 D44·D64보다 한 단 낮다(확정)."</li>
</ul>

<h2>12. 이 문서에서 감사 뒤 고친 곳</h2>
<ul>
<li>B1: §5 "SLO 문턱보다 seed 쪽이 크다"를 TTFT 문턱 한정으로 고치고 ITL ±5%·셀 절반·요청별 ITL p95·쌍대 부호·t 구간 표를 추가. 요약과 §9 CM-6 제안의 "D34 이상 TTFT 구속"에 등록 문턱 조건과 D34 ITL 여유 약 5%를 붙임.</li>
<li>B2: §6에 "닫는다"는 사용자 결정 대기임과 선택지 (a)(b)(c)·감사 권고 (a)를 적음.</li>
<li>§2에 PREREG §6.1 검출력 근거가 요청 단위라 성립하지 않았다는 점을 적음. §10 MINOR 6건 공시, §11 허용·금지 문장.</li>
<li>감사 표와 재계산(<code>audit_sensitivity.py</code>)의 대조: 불일치 {as_mismatch}건.</li>
</ul>
<p style="color:#666;font-size:0.85em">파일: <code>analysis/audit_sensitivity.py</code>/<code>.json</code> · <code>analysis/AUDIT_dstar_r1_holdout_2026-11-18.html</code> · <code>analysis/holdout_result.json</code>(봉인 분석기) · <code>analysis/extra_analysis.py</code>/<code>.json</code> · <code>analysis/cliff_band.py</code>/<code>.json</code> · <code>analysis/make_figures.py</code> · <code>analysis/build_report.py</code> · <code>analysis/figures/*.png</code></p>
</body></html>
"""
(HERE / "RESULT_dstar_r1_holdout_2026-11-18.html").write_text(doc)
print("ok")
