#!/usr/bin/env python3
"""Render ../ANALYSIS_XFER_TIME_2026-11-22.html from RECHECK.json + ANALYSIS_REGISTERED_LOCAL.json (run xt_recheck.py first).
Every number in the tables is read from those two files or from xt_spec (analytic_terms); the prose quotes rounded values of the same."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
XT = HERE.parent
sys.path.insert(0, str(XT))
import xt_spec as S  # noqa: E402

R = json.loads((HERE / "RECHECK.json").read_text())
A = json.loads((HERE / "ANALYSIS_REGISTERED_LOCAL.json").read_text())
OUT = XT / "ANALYSIS_XFER_TIME_2026-11-22.html"


def f(x, d=2):
    if x is None:
        return "—"
    return f"{x:,.{d}f}"


def tr(cells, th=False):
    t = "th" if th else "td"
    return "<tr>" + "".join(f"<{t}>{c}</{t}>" for c in cells) + "</tr>"


def table(head, rows, cls=""):
    return f"<table class='{cls}'>" + tr(head, True) + "".join(tr(r) for r in rows) + "</table>"


# ---- cell table ------------------------------------------------------------------------------------------------
cell_rows = []
for m in S.MODELS:
    for p in S.PATHS:
        for L in S.LENGTHS:
            c = A["cells"][f"{m}|{p}|{L}"]
            b0 = c["boots"][f"XFER_b0_{m}_{p}"]
            b1 = c["boots"][f"XFER_b1_{m}_{p}"]
            st = c["status"]
            stc = f"<b class='warn'>{st}</b>" if st != "OK" else st
            cell_rows.append([m, p, f"{L:,}", stc, f(b0["median_ms"]), f(b1["median_ms"]), f(c.get("boot_gap_frac", 0) * 100, 1),
                              f(c.get("rep_ms")), f(b0["prefill_median_ms"], 1), f(b1["prefill_median_ms"], 1), f(c.get("prefill_ms"), 1),
                              f(b0["ratio"], 4), f(b1["ratio"], 4), f(c.get("ratio_xfer_over_prefill"), 4),
                              f(R["bytes_per_cell_GB"][f"{m}|{L}"], 3), f(c.get("rate_GBps"), 2)])
cell_tab = table(["모델", "경로", "길이", "셀 상태", "전달 b0 (ms)", "전달 b1 (ms)", "부팅 차 (%)", "대표값 (ms)", "prefill b0 (ms)",
                  "prefill b1 (ms)", "prefill 대표 (ms)", "비 b0", "비 b1", "비 (대표)", "전송량 s+k·L (GB)", "셀 속도 (GB/s)"], cell_rows, "small")

# ---- fits ------------------------------------------------------------------------------------------------------
fit_rows = []
for key, ft in A["fits"].items():
    m, p = key.split("|")
    pb = ft["per_boot"]
    fit_rows.append([m, p, ft["n_cells"], f(ft["slope_ms_per_token"] * 1e3, 3), f(ft["intercept_ms"], 2), f(ft["r2"], 5),
                     f(ft["effective_rate_GBps"], 3 if p == "tcp" else 1),
                     f(ft.get("intercept_over_state_time"), 3) if m == "nano" else "s = 0",
                     " / ".join(f(pb[b]["slope_ms_per_token"] * 1e3, 3) for b in sorted(pb)),
                     " / ".join(f(pb[b]["intercept_ms"], 2) for b in sorted(pb))])
fit_tab = table(["모델", "경로", "적합 셀 수", "기울기 (µs/토큰)", "절편 (ms)", "R²", "실효 속도 k÷기울기 (GB/s)", "절편 ÷ (s ÷ 실효 속도)",
                 "부팅별 기울기 b0 / b1 (µs/토큰, 7길이)", "부팅별 절편 b0 / b1 (ms)"], fit_rows)

sr = A["slope_ratio_a31_over_nano"]
srv = R["slope_ratio_variants_a31_over_nano"]
sr_rows = []
for p in S.PATHS:
    sr_rows.append([p, f(sr[p]["ratio"], 2), f(sr[p]["rel_dev"] * 100, 1),
                    " / ".join(f(srv[p][b]["all7"], 2) for b in ("block0", "block1")),
                    " / ".join(f(srv[p][b]["L_ge_8192"], 2) for b in ("block0", "block1")),
                    " / ".join(f(srv[p][b]["inc_16k_32k"], 2) for b in ("block0", "block1")),
                    " / ".join(f(srv[p][b]["inc_32k_64k"], 2) for b in ("block0", "block1"))])
sr_tab = table(["경로", "등록 기울기 비 (OK 셀 대표값)", "7.75 대비 (%)", "부팅별 7길이 적합 b0 / b1", "부팅별 L≥8k 적합 b0 / b1",
                "증분 16k→32k b0 / b1", "증분 32k→64k b0 / b1"], sr_rows)

cb_rows = []
for p in S.PATHS:
    cb = R[f"common_bytes_fit_{p}"]
    rf = cb["residual_frac"]
    cb_rows.append([p, cb["n"], f(cb["rate_GBps"], 3 if p == "tcp" else 1), f(cb["intercept_ms"], 2), f(cb["r2"], 5),
                    f(min(rf.values()) * 100, 1) + " … " + f(max(rf.values()) * 100, 1)])
cb_tab = table(["경로", "셀 수 (두 모델)", "공통 속도 (GB/s)", "공통 절편 (ms)", "R²", "셀 잔차 범위 (%)"], cb_rows)

# ---- fold rule ---------------------------------------------------------------------------------------------------
fold = A["fold_rule"]
cf = R["fold_counterfactual_no_powercap"]
fold_rows = []
for p in S.PATHS:
    for i, c in enumerate(cf[p]):
        fold_rows.append([p if i == 0 else "", c["boot"].replace("XFER_", ""), f(c["ratio"], 4), c["interval"], f(c["frac_cap"] * 100, 0),
                          f(c["gpu0_mhz_mean_busy"], 0), f(c["ratio_if_1410"], 4), c["interval_if_1410"],
                          (f"prefill ×{f(c['prefill_factor_needed_to_reach_boundary'], 2)} 이어야 0.5 아래" if p == "tcp"
                           else f"prefill ×{f(c['prefill_factor_needed_to_reach_boundary'], 3)} (= 1/{f(1 / c['prefill_factor_needed_to_reach_boundary'], 0)})이어야 0.2 위"),
                          f"<b>{fold[p]['decision']}</b>" if i == 0 else ""])
fold_tab = table(["경로", "부팅", "부팅별 비 (a31, 32,768)", "구간", "GPU0 SwPowerCap 표본 (%)", "GPU0 평균 SM MHz (busy)",
                  "비 — 1410 MHz 가정 상한 보정", "보정 후 구간", "구간이 바뀌려면", "등록 판정"], fold_rows)

# ---- boot disagree ------------------------------------------------------------------------------------------------
bd_html = ""
for key, v in R["boot_disagree"].items():
    rows = []
    for bid, d in v["boots"].items():
        rows.append([bid.replace("XFER_", ""), d["position_in_boot"] + 1, f(d["median"]), f"{f(d['q25'])} – {f(d['q75'])}", f(d["min"]), f(d["max"]),
                     f(d["first10_median"]), f(d["last10_median"]), f(d["prefill_median_ms"], 1), f(d["gpu0_window"]["frac_swpowercap"] * 100, 0),
                     " ".join(f(x) for x in d["values_in_order"])])
    bd_html += (f"<h4>{key} — 부팅 차 {f(v['boot_gap_frac'] * 100, 1)}% (문턱 10%), 합친 중앙값 {f(v['pooled_median'])} ms, "
                f"등록 적합의 예측 {f(v['linear_fit_prediction_ms'])} ms, Mann-Whitney 양측 p = {v['mwu']['p_two_sided']:.4f} (기술값)</h4>")
    bd_html += table(["부팅", "부팅 안 길이 순서 (1–7)", "중앙값", "사분위", "최소", "최대", "앞 10건 중앙값", "뒤 10건 중앙값", "prefill 중앙값",
                      "GPU0 SwPowerCap (%)", "요청 20건 (전송 순서, ms)"], rows, "small")

# ---- throttle per boot --------------------------------------------------------------------------------------------
thr_rows = []
for bid, e in R["boots"].items():
    g0, g1 = e["gpu0"], e["gpu1"]
    thr_rows.append([bid.replace("XFER_", ""), e["t0_utc"][11:19] + " – " + e["t1_utc"][11:19], R["gpu0_swpowercap_samples_by_boot"].get(bid, 0),
                     f(g0["frac_swpowercap"] * 100, 0), f(g0["sm_mhz_mean_busy"], 0), f(g0["sm_mhz_min_busy"], 0), f(g0["power_w_mean_busy"], 0),
                     f(g1["frac_swpowercap"] * 100, 0)])
thr_tab = table(["부팅", "요청 구간 (UTC)", "GPU0 SwPowerCap 표본 수", "GPU0 SwPowerCap (%)", "GPU0 평균 SM MHz (busy)", "GPU0 최소 MHz",
                 "GPU0 평균 W (busy)", "GPU1 SwPowerCap (%)"], thr_rows, "small")
pf4_rows = [[k.split("|")[0], f"{int(k.split('|')[1]):,}", f(v["min"], 1), f(v["max"], 1), f(v["gap_frac"] * 100, 2)] for k, v in R["prefill_4boot_gap"].items()]
pf4_tab = table(["모델", "길이", "4부팅 prefill 중앙값 최소 (ms)", "최대 (ms)", "차 (%)"], pf4_rows, "small")
nps = R["nano_prefill_slope"]
pvc = R["prefill_vs_clock_within_cell"]

# ---- tcp intercept -----------------------------------------------------------------------------------------------
ti = R["tcp_intercept"]

# ---- prereg residuals (cost model (a)) -----------------------------------------------------------------------------
cells = A["cells"]
pred_rows = []
for m in S.MODELS:
    for p in S.PATHS:
        L = 32768
        pr = S.xfer_s(m, p, L) * 1e3
        ms = cells[f"{m}|{p}|{L}"].get("rep_ms")
        pred_rows.append([f"전달 시간 {m} {p} 32,768 (ms)", f(pr, 1), f(ms, 1), f((ms / pr - 1) * 100, 1)])
for m in S.MODELS:
    pr = S.prefill_s(m, 32768) * 1e3
    ms = cells[f"{m}|tcp|32768"]["prefill_ms"]
    ms2 = cells[f"{m}|nvlink|32768"].get("prefill_ms")
    pred_rows.append([f"prefill 시간 {m} 32,768 (ms, TCP 부팅 / NVLink 부팅)", f(pr, 0), f"{f(ms, 0)} / {f(ms2, 0)}", f"{f((ms / pr - 1) * 100, 1)} / {f((ms2 / pr - 1) * 100, 1)}"])
for p in S.PATHS:
    pr = S.xfer_s("a31", p, 32768) / S.prefill_s("a31", 32768)
    ms = [c["ratio"] for c in cf[p]]
    pred_rows.append([f"접는 기준 비 a31 {p} 32,768 (b0 / b1)", f(pr, 3), " / ".join(f(x, 4) for x in ms), " / ".join(f((x / pr - 1) * 100, 1) for x in ms)])
for p in S.PATHS:
    pred_rows.append([f"기울기 비 a31/Nano {p}", f(S.SLOPE_RATIO_EXPECTED, 2), f(sr[p]["ratio"], 2), f(sr[p]["rel_dev"] * 100, 1)])
pred_rows.append(["Nano 절편 ÷ 상태 전달 시간, TCP", "1", f(A["fits"]["nano|tcp"]["intercept_over_state_time"], 3), f((A["fits"]["nano|tcp"]["intercept_over_state_time"] - 1) * 100, 1)])
pred_rows.append(["Nano 절편 ÷ 상태 전달 시간, NVLink (PREREG: 1을 넘을 수 있음, 기술값)", "1 (상한 아님)", f(A["fits"]["nano|nvlink"]["intercept_over_state_time"], 2), "—"])
pred_rows.append(["a31 절편, TCP (ms)", "≈ 0", f(A["fits"]["a31|tcp"]["intercept_ms"], 1) + f" (부팅별 {f(ti['a31_intercept_per_boot']['XFER_b0_a31_tcp'], 1)} / {f(ti['a31_intercept_per_boot']['XFER_b1_a31_tcp'], 1)})", "—"])
pred_rows.append(["a31 절편, NVLink (ms)", "≈ 0", f(A["fits"]["a31|nvlink"]["intercept_ms"], 2), "—"])
pred_rows.append(["TCP 실효 속도 (GB/s; bring-up 참고 1.3, Nano / a31)", "1.3", f"{f(A['fits']['nano|tcp']['effective_rate_GBps'], 3)} / {f(A['fits']['a31|tcp']['effective_rate_GBps'], 3)}",
                  f"{f((A['fits']['nano|tcp']['effective_rate_GBps'] / 1.3 - 1) * 100, 1)} / {f((A['fits']['a31|tcp']['effective_rate_GBps'] / 1.3 - 1) * 100, 1)}"])
pred_tab = table(["항목", "사전 예측 (PREREG §4·§9, xt_spec)", "측정", "잔차 (%)"], pred_rows)

xc = A["crosscheck_metric_vs_e2e"]
xc_rows = [[k.split("|")[0], f"{int(k.split('|')[1]):,}", f(v["metric_diff_ms"], 1), f(v["decode_e2e_diff_ms"], 1), f(v["prefill_resp_diff_ms"], 1)]
           for k, v in sorted(xc.items(), key=lambda kv: (kv[0].split("|")[0], int(kv[0].split("|")[1])))]
xc_tab = table(["모델", "길이", "지표 차 TCP−NVLink (ms)", "decode e2e 차 (ms)", "prefill 응답 차 (ms)"], xc_rows, "small")

items = R["per_layer_transfer_items"]
_c = A["cells"]["a31|nvlink|32768"]["boots"]
NV_FLIP_MS = 0.2 * min(v["prefill_median_ms"] for v in _c.values())
NV_FLIP_X = NV_FLIP_MS / max(v["median_ms"] for v in _c.values())
NV_FLIP_GBPS = R["bytes_per_cell_GB"]["a31|32768"] / (NV_FLIP_MS * 1e-3)

HTML = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>KV 전달 시간 측정 분석 — pdmux-xfer-time-11abc86-20261122082705 (2026-11-22)</title>
<style>
body{{font-family:system-ui,'Noto Sans KR',sans-serif;max-width:1250px;margin:24px auto;padding:0 16px;line-height:1.55;color:#222}}
table{{border-collapse:collapse;margin:8px 0 16px}} td,th{{border:1px solid #bbb;padding:3px 7px;text-align:right;vertical-align:top}}
th{{background:#f0f0f0}} td:first-child,th:first-child{{text-align:left}} table.small{{font-size:12px}}
.warn{{color:#b00}} .box{{border:1px solid #999;background:#fafafa;padding:8px 12px;margin:10px 0}}
.tag{{background:#ffe9b3;padding:0 4px;font-size:12px}} code{{background:#f3f3f3;padding:0 3px}} h2{{border-bottom:1px solid #ccc}}
</style></head><body>
<h1>KV 전달 시간 측정 분석 (분리 모드, A100 ×2 한 Job)</h1>
<p>Job <code>pdmux-xfer-time-11abc86-20261122082705</code> (job-jh3uum6ndcga, rc 0, 2026-11-22 08:27:31–09:42:44 UTC). 사전등록
<code>PREREG_XFER_TIME_rev1_2026-11-22.html</code>(봉인)의 규칙만 썼다. 작성 2026-11-22, result-analyst. 정본 아님 — 반영은 감사 뒤 promote.
재계산: <code>analysis_2026-11-22/xt_recheck.py</code> → <code>RECHECK.json</code>·<code>RECHECK.txt</code>·<code>ANALYSIS_REGISTERED_LOCAL.json</code>, 이 문서는 <code>render_report.py</code>가 만든다.</p>

<div class="box"><b>한 줄 판정.</b> 등록 접는 기준(a31, 32,768, 부팅별): <b>TCP(같은 노드 loopback) = KEEP</b>(비 {f(cf['tcp'][0]['ratio'], 3)} / {f(cf['tcp'][1]['ratio'], 3)}),
<b>NVLink(노드 안) = FOLD</b>(비 {f(cf['nvlink'][0]['ratio'], 4)} / {f(cf['nvlink'][1]['ratio'], 4)}). 두 부팅이 같은 구간이고 경계까지 여유가 TCP ×{f(cf['tcp'][0]['prefill_factor_needed_to_reach_boundary'], 2)}, NVLink 약 1/{f(1 / cf['nvlink'][0]['prefill_factor_needed_to_reach_boundary'], 0)}–1/{f(1 / cf['nvlink'][1]['prefill_factor_needed_to_reach_boundary'], 0)}이다.
GPU 0의 SwPowerCap(전력 상한에 의한 클럭 하강)은 두 블록에 대칭으로 걸려 있었고 상한 보정(1410 MHz 가정)을 해도 구간이 바뀌지 않는다. 판정은 <b>등록 규칙상 성립</b>(표본 단위 부팅 n=2, 신뢰구간 없음, 여유에 의존 — PREREG §6).
TCP 전달 시간은 해석식 s + k·L에 한 속도({f(R['common_bytes_fit_tcp']['rate_GBps'], 2)} GB/s)로 두 모델 14셀 모두 ±{f(max(abs(x) for x in R['common_bytes_fit_tcp']['residual_frac'].values()) * 100, 1)}% 안에서 맞는다. NVLink는 바이트만으로 설명되지 않는다(모델별 계통 잔차 최대 {f(min(R['common_bytes_fit_nvlink']['residual_frac'].values()) * 100, 0)}%, 기울기 비 5.06 vs 7.75, 원인 미규명).</div>

<h2>1. 무결성 · 재현</h2>
<ul>
<li>원자료 <code>raw/SHA256SUMS</code> {R['sha256']['n_files']}파일 전부 일치(로컬 <code>sha256sum -c</code>와 스크립트 두 번).</li>
<li>등록 분석기 <code>xt_analyze.py</code>를 로컬에서 raw에 다시 돌린 결과가 Job 안 예비 분석 <code>ANALYSIS_PRELIM.json</code>과 <b>바이트 수준이 아닌 JSON 값 전체 일치</b>({R['registered_equals_prelim']}), 텍스트 출력(<code>ANALYSIS_PRELIM.txt</code>)도 diff 0.</li>
<li>하네스 지문: <code>xt_digest.py check</code> rc 0(로컬 체크아웃의 봉인 대상 파일이 HARNESS_DIGEST.txt와 같다). plan_sha <code>4ce23ec91880</code> = HARNESS_DIGEST의 plan_sha.</li>
<li>정확성 게이트: TCP·NVLink 모두 PASS(10/10 토큰 열 일치, 64k 1건 포함). 측정 요청 1,120건 전부 유효(무효 0), 재시도 0, Nano 경로·부팅 교차 출력 해시 불일치 0(TOKEN_MISMATCH 없음).</li>
<li>기판: 한 Job·한 호스트(<code>job-jh3uum6ndcga-mzpjb</code>), A100-SXM4-80GB ×2(GPU0 <code>GPU-e9d45fa2…</code> prefill, GPU1 <code>GPU-3864066f…</code> decode), 드라이버 580.178.04, 이미지 <code>…xfer-runtime@sha256:9ef3e14e…</code>, 커밋 11abc868. 모든 비교 arm(모델·경로·블록)이 같은 Job·같은 두 GPU이므로 기판 confound 없음. KISTI 수치와 섞지 않았다.</li>
<li>SGLang 코드 근거: 로컬 <code>sglang_engine_dev</code>의 <code>disaggregation/prefill.py</code>·<code>mooncake/conn.py</code>·<code>common/utils.py</code>·<code>observability/req_time_stats.py</code>·<code>environ.py</code>의 sha256이 Job의 <code>engine_tree_pristine_tree_manifest.sha256</code>과 같음을 확인하고 그 파일을 읽었다(아래 줄 번호는 그 파일 기준). mooncake C++(<code>batch_transfer_sync</code>의 NVLink 완료 의미)는 이 체크아웃에 없어 읽지 못했다.</li>
</ul>

<h2>2. 셀별 값 (등록 규칙)</h2>
<p>전달 시간 = <code>sglang:kv_transfer_latency_ms</code> 차분, prefill 시간 = <code>per_stage_req_latency_seconds{{stage="prefill_forward"}}</code> 차분, 부팅마다 유효 20건의 중앙값. 대표값 = 두 부팅 40건 중앙값(부팅 차 ≤ 10%일 때만).</p>
{cell_tab}
<p><img src="analysis_2026-11-22/figures/xfer_time_vs_length.png" width="760"><br>
볼 것: 위 두 계열(TCP)은 두 부팅이 겹치고 점선(적합)에 붙는다. 아래 두 계열(NVLink)은 ms 단위이고, Nano(청록)의 기울기가 a31(주황)의 1/5 정도라 기대 1/7.75보다 덜 벌어진다. 이 그림은 로그축이라 점선 직선이 곡선으로 보인다.</p>
<p><img src="analysis_2026-11-22/figures/ratio_vs_length.png" width="760"><br>
볼 것: 보라 점선(32,768)에서 a31 TCP(빨강)는 회색 보류 띠 위(유지 구간), a31 NVLink(주황)는 띠 아래 한참(접음 구간). 판정은 a31·32k에서만 한다(다른 점은 기술값).</p>

<h2>3. 선형 적합과 해석식 대조</h2>
<p>해석식 전송량 = s + k·L, <code>analytic_terms.py</code>(xt_spec.bytes_model): Nano s = {S.bytes_model('nano')['s']:,} B, k = {S.bytes_model('nano')['k']:,} B/토큰; a31 s = 0, k = {S.bytes_model('a31')['k']:,} B/토큰; 기대 기울기 비 {S.SLOPE_RATIO_EXPECTED}.</p>
{fit_tab}
{sr_tab}
<p>바이트 하나의 축으로 두 모델을 함께 적합(시간 = c₀ + (s+k·L) ÷ R, 경로별, OK 셀 전부):</p>
{cb_tab}
<ul>
<li><b>TCP</b>: 해석식 바이트가 전달 시간을 설명한다. 두 모델 14셀이 한 직선(공통 {f(R['common_bytes_fit_tcp']['rate_GBps'], 3)} GB/s, 절편 {f(R['common_bytes_fit_tcp']['intercept_ms'], 1)} ms, R² {f(R['common_bytes_fit_tcp']['r2'], 5)})에 잔차 ±4.2% 안에서 놓인다. 기울기 비 7.41(−4.4%), 부팅별 7.14 / 7.57. Nano 절편 116.6 ms는 상태 143,548,416 B를 Nano 자신의 실효 속도(1.252 GB/s)로 보낸 시간 114.6 ms의 1.017배(차 +2.0 ms), a31 속도(1.310 GB/s) 기준이면 109.6 ms의 1.064배.</li>
<li><b>NVLink</b>: 바이트 하나로는 안 맞는다. 공통 적합 잔차가 Nano 셀은 전부 음(−46…−8%), a31 짧은 길이는 양(+32%)으로 모델에 따라 계통적이다. 절편은 상태가 없는 a31(7.19 ms)이 Nano(3.73 ms)보다 크다. 기울기 비는 등록값 5.06, 부팅별·구간별 변형 3.65–6.00으로 어느 방식이든 7.75 아래(−23 … −53%).</li>
</ul>

<h2>4. 접는 기준 판정 (등록 규칙, 부팅별)</h2>
{fold_tab}
<p>“1410 MHz 가정 상한 보정” = 32k 셀의 GPU0 평균 busy 클럭 ÷ 1410으로 prefill을 줄인 값(prefill이 클럭에 정비례한다는 가장 불리한 가정; 실측 탄성은 §5c의 −0.23이라 실제 보정은 이보다 작다). 보정 방향은 비를 <b>키우는</b> 쪽이라 TCP 유지는 더 강해지고 NVLink 접음은 0.0094 / 0.0089로 그대로다. 사후 조정 아님 — 등록 판정은 표의 “등록 판정” 열이다.</p>
<p>NVLink 접음의 남는 의존: 지표의 끝점이 Success 통지라 비동기 복사 완료 포함 여부를 이 Job은 확인하지 못한다(PREREG §5·§10, 감사 B2). 판정이 뒤집히려면 a31 32k의 실제 복사가 약 {f(NV_FLIP_MS, 0)} ms(= 0.2 × 부팅 prefill 중앙값, 측정 전달 시간의 약 {f(NV_FLIP_X, 0)}배, 4.16 GB를 약 {f(NV_FLIP_GBPS, 1)} GB/s로) 걸려야 한다 — 이 Job의 자료로는 그 가능성을 배제하는 측정이 없고, 배제는 이 여유의 크기에 기대고 있다.</p>

<h2>5. 이상점</h2>
<h3>5a. BOOT_DISAGREE 2셀</h3>
{bd_html}
<ul>
<li>두 셀 모두 NVLink, 판정 셀이 아니다(PREREG §6이 NVLink 짧은 길이에서 날 수 있다고 예고한 종류). 등록 적합에서 빠졌다(Nano NVLink 6셀, a31 NVLink 6셀).</li>
<li><b>nano|nvlink|65536</b>: 12.92 vs 11.56 ms(차 1.36 ms, 11.8%). 분포가 겹친다(사분위 11.60–14.46 vs 11.26–13.36, p ≈ 0.045). 두 부팅 모두 값이 약 11–12 ms 무리와 약 13.3–15 ms 무리로 갈리고, b0에서 위 무리 비중이 크며 b0에만 18.66·19.86 ms 두 건이 있다. 순서(b0 3번째·b1 마지막), 앞/뒤 10건, GPU0 SwPowerCap(97% / 97%), prefill(7,891 / 7,901 ms)은 갈림을 설명하지 않는다. 두 무리가 생기는 원인은 <b>미규명</b>(요청별 전송 블록 수·poll 시점은 기록되지 않음, PREREG M6).</li>
<li><b>a31|nvlink|4096</b>: 10.48 vs 9.48 ms(차 1.00 ms, 10.6%). 분포가 이동해 있다(사분위 10.15–11.12 vs 8.72–9.74, p ≈ 0.0002). b0에서는 부팅의 마지막 길이(65,536 바로 뒤), b1에서는 첫 길이였다. 그러나 같은 “65,536 바로 뒤” 조건의 Nano NVLink b0 셀들(1k·4k·8k·32k)은 느려지지 않았으므로 순서 효과로 일반화되지 않는다. GPU0 SwPowerCap 83% / 73%, prefill 222.5 / 221.1 ms. 원인 <b>미규명</b>.</li>
<li>참고: 나머지 NVLink 12셀의 부팅 차는 1.3–5.6%, TCP 14셀은 0.2–8.8%. 1 ms 안팎의 부팅 간 이동은 NVLink의 ms 단위 값에서 10% 문턱에 닿는 크기다.</li>
</ul>

<h3>5b. NVLink 기울기 비 5.06 (기대 7.75)</h3>
<ul>
<li><b>고정 오버헤드·절편 탓이 아니다</b>(자료로 배제): 절편과 무관한 증분 기울기(16k→32k, 32k→64k)도 부팅별 비가 3.65–6.00이고, L ≥ 8k만 적합해도 4.22 / 4.83이다. 적합 잔차는 Nano ±0.20 ms, a31 ±1.19 ms로 직선 자체는 성립한다(R² 0.992 / 0.997).</li>
<li><b>Nano 기울기가 불안정하다</b>: 6셀 대표값 적합 115 µs/토큰, 부팅별 7길이 적합 138 / 119 µs/토큰 — 65,536 셀(BOOT_DISAGREE)의 포함 여부만으로 ±10% 이상 흔들린다. Nano NVLink 32k→64k 증분이 4.6 ms라서 1 ms 수준의 요청 간 흩어짐(5a)이 기울기에 직접 들어간다. 즉 Nano NVLink 기울기의 불확실성이 비 편차의 일부를 차지한다. 그래도 부팅별·구간별 어느 조합에서도 비가 6.0을 넘지 않으므로, 흩어짐만으로 7.75 대비 편차 전부를 설명하지는 못한다.</li>
<li><b>코드상 경로 구조 차이</b>(사실): NVLink 부팅은 <code>SGLANG_MOONCAKE_CUSTOM_MEM_POOL</code>로 custom mem pool이 켜지며, 이때 KV는 층·K/V별 항목마다 executor에 따로 제출된다(<code>mooncake/conn.py:665-679</code>). TCP는 모든 층을 한 번의 <code>batch_transfer_sync</code>로 묶는다(<code>:680-685</code>). 항목 수는 Nano {items['nano']}개, a31 {items['a31']}개, 항목당 토큰당 바이트는 두 모델 모두 {f(R['per_item_bytes_per_token']['nano'], 0)} B로 같다. 요청은 decode 세션 포트 합으로 한 큐에 들어가고(<code>:1584-1586</code>), 로그상 NVLink 복사 스트림을 만든 스레드는 부팅마다 2개(모델 무관)였다. 기울기 비가 어긋나는 쪽이 이 층별 제출 구조를 쓰는 경로라는 것은 관찰된 상관이다. 그러나 항목 수가 다르고 항목당 크기가 같으면 직렬이든 병렬(같은 동시성)이든 기울기 비는 62/8 = 7.75가 되어야 하므로, 이 구조만으로는 5.06이 나오지 않는다. 요청별 연속 구간 수(전송 블록 수)와 실제 동시성은 기록되지 않았다(PREREG M6). <b>원인 미규명.</b></li>
<li><b>NVLink “실효 속도” 읽는 법</b>(감사 B2·PREREG §6 NVLink 속도 표시 문구에 비추어): k ÷ 기울기는 Nano 142 GB/s, a31 218 GB/s로 같은 링크에서 모델에 따라 1.5배 다르고, Nano 값은 적합에 넣는 셀에 따라 118–142 GB/s로 움직인다. 따라서 이 수치는 <b>링크 대역폭이 아니라 이 엔진·이 지표가 관측한 모델 의존 계수</b>이며 하나의 “NVLink 속도”로 인용할 수 없다. 300 GB/s 제조사 수치를 넘은 셀·적합은 없어 exceeds_nvlink_spec 표시는 없지만, 표시가 없다는 것은 조기 Success가 없었다는 증거가 아니다(끝점 = Success 통지). 32k a31 25 ms는 4.16 GB ÷ 300 GB/s = 13.9 ms보다 길어 물리 하한과 모순되지 않는다는 것까지만 말할 수 있다.</li>
</ul>

<h3>5c. GPU 0 클럭 하강 (clk_summary 25,812 / 44,724 표본)</h3>
<ul>
<li><b>정체</b>: 25,812개 전부 <code>clocks_event_reasons = 0x4</code>(SwPowerCap, 400 W 전력 상한)이다. 열(0x20·0x40)·HW slowdown(0x8) 비트는 한 표본도 없다. clk_summary의 “throttle”은 GpuIdle(0x1) 외의 모든 비트를 세므로 이것이 전부다.</li>
<li><b>어디에 몰렸나</b>: 특정 부팅에 몰리지 않았다. 8개 측정 부팅 각각 3,061–3,217 표본, 게이트 부팅 각 약 220, 그 밖(부팅·종료 구간) 0. 같은 (모델, 경로)의 두 블록이 거의 같다(아래 표: a31 TCP 52/51%, Nano NVLink 89/89%, Nano TCP 77/78%, a31 NVLink 94/94%). 길이가 길수록(긴 prefill 연속 계산) 비율이 오르고(1k 0–51% → 64k 58–97%), GPU0 평균 busy 클럭은 1,308–1,410 MHz. GPU 1(decode, 16토큰만)은 0이다. 즉 prefill GPU가 연속 계산할 때의 전력 상한 도달이며, 시간에 따른 표류가 아니라 작업(모델×경로×길이)의 함수다.</li>
</ul>
{thr_tab}
<p><img src="analysis_2026-11-22/figures/gpu_clock_timeline.png" width="1000"><br>볼 것: 빨강(GPU0)이 측정 부팅 구간(색 띠) 안에서만 1,410 아래로 내려가고, 검은 눈금(SwPowerCap 표본)이 모든 띠에 고르게 있다.</p>
<ul>
<li><b>prefill 시간(비의 분모)에 미친 영향</b>: 같은 (모델, 경로) 두 부팅의 prefill 중앙값 차는 최대 {f(R['prefill_boot_gap_frac_max'] * 100, 2)}%. 같은 모델 4부팅(경로 포함)으로 넓혀도 최대 0.92%(a31 32k: TCP 부팅 2,997 ms, NVLink 부팅 3,020 ms — NVLink 부팅의 GPU0 클럭이 약 3.7% 낮다).
셀 안 요청별로 상대 prefill 시간을 상대 클럭(요청의 prefill 응답 구간 GPU0 busy 평균)에 회귀하면(L ≥ 8k, {pvc['n_req_L_ge_8192']}건) 기울기 {f(pvc['slope_relprefill_per_relclock_L_ge_8192'], 3)}, 상관 {f(pvc['pearson_relprefill_relclock_L_ge_8192'], 2)} — 클럭 1% 하강당 prefill 약 0.23% 증가. 평균 busy 클럭이 최대치보다 3–7% 낮으므로 prefill 부풀림은 약 0.7–1.5%로 추정되고(정비례 가정 상한이면 3–7%), 두 블록에 대칭이다.</li>
<li><b>부팅 간 일치</b>: 클럭 하강이 블록 대칭이고 prefill 부팅 차가 1% 미만이므로 BOOT_DISAGREE 2셀(전달 시간, 1 ms 단위)의 원인으로 볼 근거가 없다(두 셀의 SwPowerCap 비율은 97/97%, 83/73%).</li>
</ul>
{pf4_tab}
<ul>
<li><b>Nano prefill 기울기 vs CM-2 floor</b>: 이 Job의 prefill_forward 부팅 중앙값(4부팅 × 1k–16k 5길이) 적합 = {f(nps['1k_16k']['intercept_ms'], 1)} ms + {f(nps['1k_16k']['slope_ms_per_token'], 4)} ms/토큰(R² {f(nps['1k_16k']['r2'], 5)}), CM-2 무경합 floor 9 ms + 0.111 ms/토큰 대비 기울기 −1.3%. 1k–64k 전체로는 {f(nps['1k_64k']['slope_ms_per_token'], 4)} ms/토큰(이차항 때문에 큼). 다만 CM-2는 통합 모드 TTFT(mem 0.82)이고 이것은 분리 모드 prefill_forward 단계(mem 0.7, 큐 대기·전송 제외)라 같은 양이 아니다 — 참고로 분리 모드 decode TTFT(NVLink, 전달 포함) 중앙값은 1k {f(nps['ttft_disagg_vs_floor']['1024']['nvlink_decode_ttft_median_ms'], 0)} / 4k {f(nps['ttft_disagg_vs_floor']['4096']['nvlink_decode_ttft_median_ms'], 0)} / 16k {f(nps['ttft_disagg_vs_floor']['16384']['nvlink_decode_ttft_median_ms'], 0)} ms로 floor(123 / 464 / 1,828 ms)보다 1–8% 길다. 결론: SwPowerCap 아래에서도 Nano prefill 기울기는 floor와 구별되지 않는다(이 비교는 기술값, 판정 아님).</li>
<li><b>판정 부호를 바꿀 수 있나</b>: 아니다. 클럭 하강은 prefill을 늘려 비를 <b>줄이는</b> 방향이므로, 하강이 없었다면 TCP 비는 더 커져(유지 쪽) 구간이 바뀌지 않고, NVLink 비도 0.0089–0.0094로 0.2에서 멀다(§4 표). 비를 경계로 옮기려면 prefill이 TCP에서 ×2.06 길어지거나 NVLink에서 약 1/23–1/24로 짧아져야 하는데, 관측된 클럭 효과는 약 0.7–1.5%(정비례 상한 3–7%)다.</li>
</ul>

<h3>5d. 전달 시간 지표가 재는 것과 TCP 절편</h3>
<ul>
<li><b>시작</b>: prefill 이벤트 루프가 prefill 결과를 처리하며 <code>send_kv_chunk(req, last_chunk=True)</code>(<code>prefill.py:529</code>)로 전송 요청을 큐에 넣은 <b>직후</b> <code>set_prefill_transfer_queue_entry_time()</code>(<code>:530</code>). 그 앞의 <code>copy_done.synchronize()</code>(<code>:481</code>)와 prefill 끝 시각(<code>:500</code>)이 먼저이므로 prefill_forward 단계와 겹치지 않는다. 큐 투입(<code>FastQueue.put</code>)과 시작 시각 사이 간격은 Python 몇 줄뿐이다.</li>
<li><b>그 사이</b>: transfer worker 스레드가 KV(경로에 따라 한 번에 또는 층별)→ Mamba 상태(<code>_send_mamba_state</code>, 한 번의 batch 전송, Nano만) → aux 순서로 동기 전송을 마친 뒤 상태를 Success로 올린다(<code>mooncake/conn.py</code> transfer_worker).</li>
<li><b>끝</b>: prefill 이벤트 루프가 다음 바퀴의 poll에서 Success를 보고(<code>prefill.py:622</code>) <code>set_completion_time()</code>(<code>:653</code>). 해상도 = 루프 한 바퀴. 다른 끝점 <code>prefill_transfer_kv_cache</code> 단계(<code>:629</code>)와의 차는 모든 부팅·길이에서 중앙값 −0.04 … −0.09 ms로, 두 끝점이 같은 poll 바퀴임을 확인했다.</li>
<li>즉 이 지표 = “큐 투입 직후 → (KV + 상태 + aux 동기 전송) → 상태 Success → prefill 루프가 그 Success를 본 시각”. TCP에서는 동기 전송이 실제 바이트 이동을 포함하므로 전송 시간 + 루프 지연이다. NVLink에서 <code>batch_transfer_sync</code>가 GPU 복사 완료까지 기다리는지는 mooncake C++ 쪽이라 확인하지 못했다(미확인).</li>
<li><b>TCP 절편 정합</b>: Nano 절편 {f(ti['nano_intercept_ms'], 1)} ms(부팅별 {f(ti['nano_intercept_per_boot']['XFER_b0_nano_tcp'], 1)} / {f(ti['nano_intercept_per_boot']['XFER_b1_nano_tcp'], 1)}) vs 상태 s ÷ 실효 속도: Nano 자신의 속도 {f(ti['nano_rate_GBps'], 3)} GB/s로 {f(ti['state_time_at_nano_rate_ms'], 1)} ms(1.25 GB/s로 {f(ti['state_time_at_1p25_GBps_ms'], 1)} ms), a31 속도로 {f(ti['state_time_at_a31_rate_ms'], 1)} ms. 남는 몫 약 2 ms(Nano 속도 기준) ~ 7 ms(a31 속도 기준)는 a31 TCP 절편 {f(ti['a31_intercept_ms'], 1)} ms(부팅별 {f(ti['a31_intercept_per_boot']['XFER_b0_a31_tcp'], 1)} / {f(ti['a31_intercept_per_boot']['XFER_b1_a31_tcp'], 1)}, 큰 L 지렛대 탓에 ±25 ms로 불확정)와 같은 크기의 고정 지연으로 읽힌다. <b>정합</b>: Nano TCP 절편은 고정 상태 143.5 MB를 같은 TCP 속도로 보낸 시간 + 수 ms로 설명된다. 공통 바이트 적합(§3)이 두 모델을 한 직선에 놓는다는 것이 같은 사실의 다른 표현이다.</li>
<li>교차 확인(기술값, 완료 확인 아님): TCP−NVLink 지표 차와 decode e2e 차가 길이별로 1–2% 안에서 같다.</li>
</ul>
{xc_tab}

<h2>6. 실재하는가 · 인용 범위</h2>
<p><b>판정</b>: 등록 접는 기준 결과(TCP loopback KEEP, NVLink FOLD)는 <b>이 Job 범위에서 실재</b> — 두 부팅이 같은 구간, 여유 큼, 정확성 게이트 PASS, 무효 요청 0, 재계산 일치, 기판 단일. 다만 표본 단위는 부팅 n=2이고 신뢰구간이 없다(사전 등록된 설계; n≥4 정책 결론 게이트의 대상이 아닌 기술 측정의 등록 판정이다). TCP 전달 시간의 s + k·L 정합은 실재(두 모델 14셀 ±4.2%). NVLink 기울기·실효 속도는 실재하는 수치이나 <b>모델 의존·원인 미규명</b>이라 계수로 일반화할 수 없다.</p>
<p>범위: (i) TCP = <code>MC_FORCE_TCP=1</code>의 <b>같은 노드 loopback</b>, 노드 간 망 대표 아님. (ii) 동시 1건·무경합(부하 시 직렬 대기 없음). (iii) a31 = attention 31층·Mamba 0층 <b>dummy 가중치</b> 변형(출력 퇴화, a31 32k 4.16 GB 전송에는 정확성 방어 없음). (iv) 공개 SGLang 분리 모드(pristine 트리, mooncake 0.3.14), prefill eager, VESSL A100 SXM ×2 NV12 한 노드. (v) GPU0은 측정 내내 SwPowerCap 상태(블록 대칭).</p>
<p><b>인용 가능 문장</b></p>
<ul>
<li>“VESSL A100 ×2 한 노드, 공개 SGLang 분리 모드, 동시 1건에서 attention 31층 dummy 변형의 32k 요청 전달 시간 ÷ prefill 시간은 같은 노드 TCP loopback 경로에서 1.03 / 1.09(두 부팅), NVLink 경로에서 0.0088 / 0.0083이었다 — 등록 접는 기준으로 TCP 유지, NVLink 접음.”</li>
<li>“같은 조건의 TCP loopback 경로에서 엔진 지표 전달 시간은 해석식 전송량 s + k·L(Nano-9B-v2·a31)에 한 속도 약 1.31 GB/s와 절편 약 14 ms로 두 모델 14셀 모두 ±4.2% 안에서 맞았고, Nano 절편(117 ms)은 고정 상태 143.5 MB의 전달 시간과 정합했다.”</li>
<li>“같은 조건의 노드 안 NVLink 경로에서 엔진 지표 전달 시간은 32k에서 Nano 약 7.6 ms, a31 약 25 ms(Success 통지 기준)였다.”</li>
</ul>
<p><b>인용 금지 문장</b></p>
<ul>
<li>노드 사이 네트워크(이더넷·RDMA)에서의 전달 시간·접는 기준 판정.</li>
<li>“NVLink가 비동기 완료까지 포함해 X ms / Y GB/s” 또는 “NVLink 실효 속도 142(또는 218) GB/s”를 링크 속도로 쓰는 문장.</li>
<li>“기울기 비가 7.75와 맞는다/NVLink 전달 바이트가 해석식대로다”(NVLink는 불일치, 원인 미규명).</li>
<li>“hybrid의 이전 비용 차별점이 일반적으로 있다/없다”, 부하·동시성 있는 서빙에 대한 문장, 실제 가중치 31층 모델에 대한 정확성 문장.</li>
<li>BOOT_DISAGREE 2셀의 원인 단정, “SwPowerCap이 결과를 바꾸지 않았다”를 넘어선 “throttle 없음”(throttle은 있었다; 대칭이었을 뿐).</li>
</ul>

<h2>7. 이 Job이 측정하지 않은 것</h2>
<p>PREREG §1 질문 대조: Q1(선형·기울기·절편) 답함(NVLink는 BOOT_DISAGREE로 각 6셀). Q2(실효 속도) 답함 — 단 NVLink는 모델 의존이라 “경로마다 하나의 값”으로는 답이 나오지 않았다. Q3 TCP 답함(7.41, 1.017), NVLink는 불일치(5.06)로 답이 나왔으나 이유는 없다; a31 절편 ≈ 0: TCP 9.4 ms(부팅별 +42 / −7로 불확정), NVLink 7.2 ms(0이 아님). Q4 답함. Q5 답함(Nano PASS).</p>
<ul>
<li>NVLink 비동기 복사 완료 시점(지표 끝 = Success 통지; mooncake C++ 미확인). a31 4.16 GB 전송의 정확성.</li>
<li>요청별 전송 블록 수(연속 구간 수)와 KV 층별 제출의 실제 동시성 — NVLink 기울기 비 편차와 5a의 두 무리 원인을 가르는 데 필요하지만 기록되지 않음(PREREG M6).</li>
<li>노드 간 망, RDMA, 동시성 > 1(전송 큐 직렬 대기), chunked prefill on(층별·조각별 전송 중첩), radix on.</li>
<li>실제 가중치 attention-heavy 모델(a31은 dummy), Nano 외 hybrid 모델, 다른 SM 분할(이 Job은 PD-mux SM 분할 없음).</li>
<li>전력 상한 없는 prefill(GPU0이 측정 내내 SwPowerCap; 보정은 §5c 추정뿐).</li>
<li>표본 단위 부팅 n=2 — 부팅 간 계통 분산의 크기(NVLink에서 약 1 ms 규모가 2셀에서 관측)는 추정할 만큼 반복되지 않았다.</li>
</ul>

<h2>8. cost model 기여</h2>
<h3>(a) 사전 등록 예측 대비 잔차</h3>
{pred_tab}
<h3>(b) 사후 관찰</h3>
<ul>
<li><span class="tag">[사후·미감사]</span> TCP loopback 전달 시간 ≈ c₀ + (s + k·L) ÷ R, R ≈ 1.31 GB/s, c₀ ≈ 14 ms, 두 모델 공통(14셀 잔차 ±4.2%). 해석식 s·k가 TCP 전달 바이트를 설명한다는 형태 확인 — 인용 금지 상태로 시작.</li>
<li><span class="tag">[사후·미감사]</span> NVLink 전달 시간은 해석식 바이트의 단일 함수가 아니다: 같은 바이트에서 a31이 Nano보다 짧은 길이에서 느리고(절편 7.2 vs 3.7 ms, a31 s = 0), 긴 길이에서 바이트당 빠르다(k÷기울기 218 vs 142 GB/s). 층별 항목 수(62 vs 8)에 비례하는 항목당 고정 지연이 있다는 가설은 절편 방향과 맞지만 기울기 편차는 설명하지 못한다 — 미검증.</li>
<li><span class="tag">[사후·미감사]</span> 전달 속도 계수: TCP는 경로 계수 하나(≈1.25–1.31 GB/s)로 충분, NVLink는 경로 계수 하나로 부족(모델별 계수 필요). 둘 다 링크 대역폭이 아니라 엔진 관측값.</li>
<li><span class="tag">[사후·미감사]</span> prefill(GPU0) 클럭 탄성 ≈ −0.23(클럭 1% 하강당 prefill +0.23%, L ≥ 8k 셀 내 요청 640건) — SwPowerCap이 prefill 비용 계수에 주는 영향은 0.7–1.5% 규모로 추정.</li>
</ul>
</body></html>
"""
OUT.write_text(HTML)
print(OUT)
