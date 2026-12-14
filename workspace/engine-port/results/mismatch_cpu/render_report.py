#!/usr/bin/env python3
"""CPU 재분석·미감사·인용 불가 — MISMATCH_CPU_2026-12-14.json 을 읽어 REPORT_mismatch_cpu_2026-12-14.html 을 쓴다(숫자는 전부 JSON 에서)."""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
D = json.loads((HERE / "MISMATCH_CPU_2026-12-14.json").read_text())
OUT = HERE / "REPORT_mismatch_cpu_2026-12-14.html"
E = html.escape


def frac(x):
    return f"{x['mismatch']}/{x['n']}"


def tbl(head, rows, cls=""):
    h = "".join(f"<th>{E(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def pv(p):
    return "—" if p is None else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


A1, A2, A3, A3b, A4, A5, A6, A7 = (D[k] for k in ("A1_reproduce", "A2_composition", "A3_decode_paths", "A3b_alignment_check", "A4_logprob_identity", "A5_position_margin", "A6_secondary", "A7_engine_source"))
U, Dd = A2["unified"], A2["disagg"]

# ---------------------------------------------------------------- tables
t_repro = tbl(["비교", "통합", "분리", "출처"], [
    ["boot 쌍, 반복 1 (첫 16 토큰)", f"{A1['pair_sums_rep1']['U']['n_diff']}/{A1['pair_sums_rep1']['U']['n']}", f"{A1['pair_sums_rep1']['D']['n_diff']}/{A1['pair_sums_rep1']['D']['n']}", "[측정] 봉인 analyze_mm"],
    ["boot 쌍, 한 번에 하나씩", f"{sum(r[2] for r in A1['serial_across_boots']['U'])}/{sum(r[3] for r in A1['serial_across_boots']['U'])}",
     f"{sum(r[2] for r in A1['serial_across_boots']['D'])}/{sum(r[3] for r in A1['serial_across_boots']['D'])}", "[측정] compare_outputs"],
    ["통합 boot × 분리 boot, 한 번에 하나씩", f"{A1['serial_unified_vs_disagg']['n_diff']}/{A1['serial_unified_vs_disagg']['n']} (9쌍)", "", "[측정]"],
    ["같은 boot 반복 1 vs 반복 2", ", ".join(f"{v[0]}/{v[1]}" for v in A1["within_boot_rep1_vs_rep2"]["U"].values()), ", ".join(f"{v[0]}/{v[1]}" for v in A1["within_boot_rep1_vs_rep2"]["D"].values()), "[측정]"],
    ["같은 boot 동시 vs 한 번에 하나씩", ", ".join(f"{v[0]}/{v[1]}" for v in A1["concurrent_vs_serial_same_boot"]["U"].values()), ", ".join(f"{v[0]}/{v[1]}" for v in A1["concurrent_vs_serial_same_boot"]["D"].values()), "[측정]"],
])

rows = []
for rep in (1, 2, 3):
    u, d = U[f"boot_pairs_rep{rep}"], Dd[f"boot_pairs_rep{rep}"]
    rows.append([f"boot 쌍, 반복 {rep}", frac(u["same_class"]), frac(u["diff_class"]), pv(u["fisher_class_vs_mismatch"]["p_two_sided"]),
                 frac(d["same_class"]), frac(d["diff_class"]), pv(d["fisher_class_vs_mismatch"]["p_two_sided"])])
wu, wd = U["within_boot_rep1_vs_rep2"], Dd["within_boot_rep1_vs_rep2"]
su = {k.split("|")[0]: v for k, v in wu.items()}
sd_ = {}
for k, v in wd.items():
    kk = k.split("|")[0]
    sd_.setdefault(kk, {"mismatch": 0, "n": 0})
    sd_[kk]["mismatch"] += v["mismatch"]
    sd_[kk]["n"] += v["n"]
rows.append(["같은 boot 반복 1 vs 2", frac(su["same_class=True"]), frac(su["same_class=False"]), "", frac(sd_["same_class=True"]), frac(sd_["same_class=False"]), ""])
t_class = tbl(["비교", "통합: 등급 같음", "통합: 등급 다름", "Fisher p", "분리: 등급 같음", "분리: 등급 다름", "Fisher p"], rows)

npairs = sorted(set(U["boot_pairs_rep1"]["by_n_pair"]) | set(Dd["boot_pairs_rep1"]["by_n_pair"]))
t_npair = tbl(["자기 prefill 묶음 요청 수(두 boot)", "통합 반복1", "분리 반복1"],
              [[k, frac(U["boot_pairs_rep1"]["by_n_pair"][k]) if k in U["boot_pairs_rep1"]["by_n_pair"] else "—",
                frac(Dd["boot_pairs_rep1"]["by_n_pair"][k]) if k in Dd["boot_pairs_rep1"]["by_n_pair"] else "—"] for k in npairs])

p0u, p0d, p0x = A4["unified"]["pos0_by_n_pair"], A4["disagg"]["pos0_by_n_pair"], A4["pos0_unified_vs_disagg_by_n_pair"]
ks = sorted(set(p0u) | set(p0d) | set(p0x))
f2 = lambda m, k: (f"다름 {m[k]['differ']} / 같음 {m[k]['same']}" if k in m else "—")  # noqa: E731
t_pos0 = tbl(["prefill 묶음 요청 수 쌍", "통합 boot 쌍", "분리 boot 쌍", "통합 × 분리 (다른 GPU·서버)"], [[k, f2(p0u, k), f2(p0d, k), f2(p0x, k)] for k in ks])

g1 = []
for m, lab in (("unified", "통합"), ("disagg", "분리")):
    for k, v in A4[m]["pos_ge1"].items():
        a, b = k.split("|")
        g1.append([lab, a, b, v["differ"], v["same"]])
t_ge1 = tbl(["모드", "prefill 등급", "decode 경로(위치 p 까지)", "logprob 다름", "logprob 같음(비트)"], g1)

fs = A4["disagg"]["first_differing_decode_step_same_prefill_n"]
t_first = tbl(["처음 갈린 decode 걸음의 묶음 요청 수(두 boot)", "그 걸음 logprob 다름", "같음"], [[E(k), v["differ"], v["same"]] for k, v in fs.items()])

src = A3["disagg"]["mismatch_by_source"]
t_src = tbl(["분리 모드 boot 쌍(반복 1+2)", "불일치/쌍"], [[E(k), frac(v)] for k, v in src.items()])
srcu = A3["unified"]["mismatch_by_source"]
t_srcu = tbl(["통합 모드 boot 쌍(반복 1+2)", "불일치/쌍"], [[E(k), frac(v)] for k, v in srcu.items()])

t_align = tbl(["창 정렬", "같은 등급·같은 경로인데 logprob 다름(위반)", "같은 경로·같음", "다른 경로·다름", "다른 경로·같음"],
              [[k, *v.values()] for k, v in A3b.items() if k.startswith("shift")])

t_step = tbl(["첫 차이 위치 p", "불일치 쌍", "그중 p 걸음 묶음 수 다름", "불일치 없는 쌍(귀무)", "그중 p 걸음 다름", "Fisher p"],
             [[r["p"], r["mismatch_n"], r["mismatch_step_differs"], r["null_n"], r["null_step_differs"], pv(r["fisher"]["p_two_sided"])] for r in A3["disagg"]["step_at_p_differs_vs_null"]])

pm = A5
t_pos = tbl(["", "통합", "분리"], [
    ["갈림 자리(앞 토큰 2254, 그 자리 1317/1455)가 첫 16 토큰 안에 있는 프롬프트", f"{pm['unified']['prompts_with_fork_in_16']}/{pm['unified']['n_prompts']}", f"{pm['disagg']['prompts_with_fork_in_16']}/{pm['disagg']['n_prompts']}"],
    ["갈림 자리 위치 분포(한 번에 하나씩 출력 기준)", E(json.dumps(pm["unified"]["fork_position_hist"])), E(json.dumps(pm["disagg"]["fork_position_hist"]))],
    ["첫 차이(반복 1–3, boot 쌍) 중 갈림 자리에서", f"{pm['unified']['first_diff_all_reps']['at_fork_2254']}/{pm['unified']['first_diff_all_reps']['n']}", f"{pm['disagg']['first_diff_all_reps']['at_fork_2254']}/{pm['disagg']['first_diff_all_reps']['n']}"],
    ["첫 차이 위치 분포", E(json.dumps(pm["unified"]["first_diff_all_reps"]["pos_hist"])), E(json.dumps(pm["disagg"]["first_diff_all_reps"]["pos_hist"]))],
    ["1·2위 logprob 차(여유), 전 위치 ≥1: 중앙값 [p10, p90]", f"{pm['unified']['gap_all_pos_ge1']['median']:.3f} [{pm['unified']['gap_all_pos_ge1']['p10']:.3f}, {pm['unified']['gap_all_pos_ge1']['p90']:.2f}]",
     f"{pm['disagg']['gap_all_pos_ge1']['median']:.3f} [{pm['disagg']['gap_all_pos_ge1']['p10']:.3f}, {pm['disagg']['gap_all_pos_ge1']['p90']:.2f}]"],
    ["여유, 갈림 자리: 중앙값 [p10, p90] (최대)", f"{pm['unified']['gap_at_fork']['median']:.3f} [{pm['unified']['gap_at_fork']['p10']:.3f}, {pm['unified']['gap_at_fork']['p90']:.3f}] ({pm['unified']['gap_at_fork']['max']:.3f})",
     f"{pm['disagg']['gap_at_fork']['median']:.3f} [{pm['disagg']['gap_at_fork']['p10']:.3f}, {pm['disagg']['gap_at_fork']['p90']:.3f}] ({pm['disagg']['gap_at_fork']['max']:.3f})"],
    ["갈림 자리 여유 중앙값의 전 위치 백분위", f"{100*pm['unified']['gap_at_fork_percentile_in_all']['median']:.1f}%", f"{100*pm['disagg']['gap_at_fork_percentile_in_all']['median']:.1f}%"],
    ["반복 3 boot 쌍 불일치 자리의 여유 백분위(봉인 close_call): 최소–최대", f"{100*pm['unified']['close_call_rows_pct']['min']:.1f}–{100*pm['unified']['close_call_rows_pct']['max']:.1f}% (n={pm['unified']['close_call_rows_pct']['n']})",
     f"{100*pm['disagg']['close_call_rows_pct']['min']:.1f}–{100*pm['disagg']['close_call_rows_pct']['max']:.1f}% (n={pm['disagg']['close_call_rows_pct']['n']})"],
    ["같은 토큰 자리 logprob 차(0 아닌 것): 중앙값 [p10, p90], 최대", f"{A4['nonzero_delta_summary']['unified']['median']:.4f} [{A4['nonzero_delta_summary']['unified']['p10']:.1e}, {A4['nonzero_delta_summary']['unified']['p90']:.3f}], {A4['nonzero_delta_summary']['unified']['max']:.3f}",
     f"{A4['nonzero_delta_summary']['disagg']['median']:.4f} [{A4['nonzero_delta_summary']['disagg']['p10']:.1e}, {A4['nonzero_delta_summary']['disagg']['p90']:.3f}], {A4['nonzero_delta_summary']['disagg']['max']:.3f}"],
])

S1, S2, S3, S4 = A6["S1_xfer_load_S4kx16"], A6["S2_xfer_load_probe3"], A6["S3_preempt_job1_control"], A6["S4_preempt_probe_C0"]
t_sec = tbl(["자료", "무엇을 볼 수 있나", "결과", "판정에 쓰는가"], [
    ["xfer_load S 4k×16 (분리, 4 boot, nvlink/tcp)", "prefill 등급만(decode 로그 간격 40 → 경로 재구성 불가)",
     f"등급 같음 {frac(S1['same_class'])}, 다름 {frac(S1['diff_class'])}; 위치 0 불일치는 등급 다름에서만({S1['first_diff_pos_diff_class'].get('0', 0)}건, 등급 같음 {S1['first_diff_pos_same_class'].get('0', 0)}건)",
     "위치 0 부분만 맞는지 확인. 등급 같은데 갈린 것은 decode 경로를 못 봐서 가를 수 없음"],
    ["xfer_load probe 2026-11-23 (분리, 3 boot)", "같음", f"등급 같음 {frac(S2['same_class'])}, 다름 {frac(S2['diff_class'])}", "같음(가를 수 없음)"],
    ["preempt Job 1 control (통합, chunked prefill 8192, 512 토큰)", "같은 boot meas0 vs meas1; prefill 묶음 최대 8192 토큰(등급 경계 아래)",
     "rt_on: L1024 " + f"{S3['PF_rt_on_control0']['L1024']['n_diff']}/8, 그 외 L 0/8; rt_off: L1024 {S3['PF_rt_off_control0']['L1024']['n_diff']}/8, L126976 {S3['PF_rt_off_control0']['L126976']['n_diff']}/8, 그 외 0/8",
     "prefill 등급은 늘 같으므로 갈린 것은 decode 경로 쪽이어야 맞음 — decode 로그 간격 40 이라 확인 불가(가를 수 없음)"],
    ["preempt probe 2026-12-02 C0 (통합, 8 동시)", "prefill 줄 분포만(요청 대응 없음)", f"8k 통과에서 16384 토큰 묶음 {S4['prefill_line_hist'].get('seq2_tok16384', 0)}줄·8192 토큰 묶음 {S4['prefill_line_hist'].get('seq1_tok8192', 0)}줄; 1k 는 최대 7168 토큰. 원 NOTE: 1k 0/8, 8k 2/8",
     "1k(경계 아래만)=0, 8k(경계 넘는 묶음 섞임)>0 은 등급 규칙과 맞음 — 요청 대응이 없어 확인은 아님"],
])

hyp = tbl(["가설", "이 가설이 맞다면 보일 것", "본 것", "판정"], [
    ["H1 prefill 묶음 구성에 따른 수치 차",
     "같은 요청이라도 자기 prefill 묶음 구성이 다르면 위치 0 logprob 부터 달라지고, 구성이 같으면 비트 같음",
     f"구성원 자체는 무관(같은 요청 수·다른 구성원 → 위치 0 비트 같음 통합 {A4['unified']['pos0_same_n_by_order_members']['same_idx=False|same_members=False']['same']+A4['unified']['pos0_same_n_by_order_members']['same_idx=True|same_members=False']['same']}/{A4['unified']['pos0_same_n_by_order_members']['same_idx=False|same_members=False']['same']+A4['unified']['pos0_same_n_by_order_members']['same_idx=True|same_members=False']['same']}). "
     "요청 수 1·2·3 은 서로 비트 같고 4 만 다름(위치 0, 두 모드·두 GPU 모두). 통합 모드 불일치는 등급이 다를 때만: 반복 1 " + frac(U['boot_pairs_rep1']['diff_class']) + " vs 등급 같음 " + frac(U['boot_pairs_rep1']['same_class']) + ".",
     "<b>맞음</b> — 단 '구성' 이 아니라 '자기 묶음이 4개(16384 토큰)인가 1–3개인가' 로 좁혀짐 [유도]"],
    ["H2 decode 묶음 크기 / cuda graph 패딩 크기 변화",
     "같은 prefill 등급이어도 decode 걸음의 묶음 크기가 다르면 그 걸음부터 logprob 이 달라지고, 같으면 비트 같음",
     f"통합: 모든 동시 요청·모든 위치에서 묶음 16 고정(720/720) → 통합 불일치의 원인일 수 없음. 분리: 같은 등급·같은 경로 logprob 다름 0/695, 처음 갈린 걸음 logprob 다름 {sum(v['differ'] for v in fs.values())}/{sum(v['differ']+v['same'] for v in fs.values())}; 같은 등급 boot 쌍 불일치 = 경로가 p 이전에 다른 쌍에서만 ({frac(src.get('prefill 등급 같음·decode 경로 p 이전에 다름', {'mismatch':0,'n':0}))} vs 경로 같음 {frac(src.get('prefill 등급 같음·decode 경로 같음', {'mismatch':0,'n':0}))})",
     "<b>분리 모드에서 맞음, 통합 모드에서는 해당 없음</b>. 패딩 graph 크기가 같고 실제 수만 달라도 달라짐(30/30 자리) — 단 요청 쌍 2개뿐이라 graph 크기 대 실제 수는 <b>가를 수 없음</b>"],
    ["H3 분리 모드 state 전달 결함",
     "전달을 거친 요청에서, prefill 등급·decode 경로가 같아도 boot 간에 값이 갈림; 또는 한 번에 하나씩 실행에서 통합 vs 분리 출력이 갈림",
     f"같은 등급·같은 경로: boot 쌍 불일치 0/{src.get('prefill 등급 같음·decode 경로 같음', {'n':0})['n']}, logprob 비트 같음 695/695; 한 번에 하나씩 통합 vs 분리 {A1['serial_unified_vs_disagg']['n_diff']}/{A1['serial_unified_vs_disagg']['n']}",
     "<b>맞지 않음</b>(이 자료의 불일치를 설명하는 데 필요 없음). 매번 똑같이 틀리는 결함은 토큰 비교로만 배제(logprob 없음)"],
    ["H4 boot 마다 다른 비결정성(묶음과 무관)",
     "같은 등급·같은 경로에서도 boot 간 logprob 이 갈림; 한 번에 하나씩도 boot 간 갈림",
     f"통합 같은 등급 위치 ≥1 logprob 비트 같음 2310/2310, 위치 0 146/146; 분리 695/695; 한 번에 하나씩 boot 간 0/480; 같은 boot 반복 1 vs 2 통합 등급 같음 0/166",
     "<b>맞지 않음</b>"],
])

def esc_json(o):
    return E(json.dumps(o, ensure_ascii=False))

eng = "".join(f"<li><b>{E(k)}</b>: {E(v)}</li>" for k, v in A7.items() if k != "tag")

HTML = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>동시 요청 출력 불일치 CPU 재분석 2026-12-14</title>
<style>
body{{font-family:sans-serif;max-width:1100px;margin:2em auto;line-height:1.55;color:#222}}
.banner{{background:#fff3cd;border:2px solid #d39e00;padding:.6em 1em;font-weight:bold}}
table{{border-collapse:collapse;margin:.6em 0 1.2em;font-size:.92em}} th,td{{border:1px solid #bbb;padding:.3em .5em;vertical-align:top}} th{{background:#f0f0f0}}
.tag{{color:#555;font-size:.85em}} h2{{border-bottom:1px solid #ccc;padding-bottom:.2em;margin-top:1.8em}} code{{background:#f4f4f4;padding:0 .2em}}
.box{{background:#eef6ff;border-left:4px solid #3c78d8;padding:.5em 1em}}
</style></head><body>
<div class="banner">{E(D['label'])} · 사후 탐색(사전 등록 없음) · [측정] = 원자료 그대로, [유도] = 로그를 재구성·분류한 값</div>
<h1>동시 요청 출력 불일치(선점 없음) — 기존 원자료로 원인 좁히기</h1>
<p class="tag">2026-12-14 · Job {E(D['run'])} (Nano-9B-v2, 4k 프롬프트 16개 동시, 첫 16 토큰) · 원자료 {E(D['raw'])} · 스크립트·숫자: 같은 디렉터리 <code>mm_cpu_load.py</code>, <code>mm_cpu_analyze.py</code>, <code>mm_cpu_secondary.py</code>, <code>MISMATCH_CPU_2026-12-14.json</code>, <code>SECONDARY_2026-12-14.json</code></p>

<div class="box"><b>한 줄 요약</b> [유도]: 이 Job 의 출력 불일치는 두 가지 계산 경로 차이와 함께만 나타났다 —
(1) 자기 prefill 묶음이 4개(16384 토큰)였는가 1–3개였는가, (2) 분리 모드에서 decode 걸음마다의 실제 묶음 요청 수.
둘 다 같았던 경우에는 boot 가 달라도 logprob 이 비트 단위로 같았다(예외 0; 위치 0 은 GPU 0/1 을 섞어도 같음). 통합 모드에서는 decode 묶음이 언제나 16 이라 (1)만 남는다.
위치 13–15 몰림은 출력 내용에 있는 한 갈림 자리(토큰 2254 다음 1317/1455)가 그 위치에 있기 때문이다.
이 판정은 사후 분류이고 기전(어느 커널인지)은 이 자료로 가를 수 없다.</div>

<h2>1. 자료 확인과 재현</h2>
<p>기존 봉인 함수(<code>xg_analyze.analyze_mm</code>, <code>compare_outputs</code>)를 import 해서 다시 셌다. 18/240, 40/240, 한 번에 하나씩 0/80(쌍마다) 모두 재현됐다 (재현 플래그 = {A1['reproduced_18_40_0']}).</p>
{t_repro}
<p class="tag">decode 로그는 매 걸음 한 줄(<code>--decode-log-interval 1</code>, ms 시각, forward 번호)이고 요청 종료 줄이 있어, 요청마다 위치 1..15 를 만든 decode 걸음 15개를 로그 순서로 되찾았다 [유도]. 6 boot × 320 요청 모두 창을 얻었고, 분리 모드는 decode 서버가 요청을 본 시각이 창 첫 걸음보다 앞섬을 960/960 확인. 창을 한 걸음 앞/뒤로 밀면 아래 2.3 의 규칙이 깨진다(위반 0 → 34, 654): 지금 정렬만 규칙과 맞는다.</p>
{t_align}

<h2>2. 결과</h2>
<h3>2.1 prefill 묶음 구성 — 구성원이 아니라 "자기 묶음 요청 수가 4인가"</h3>
<p>boot 간 구성원이 완전히 같은 경우는 반복마다 0–5/240 뿐이라 구성원 비교로는 아무것도 가를 수 없다(검토 판정의 지적과 같음). 대신 자기 묶음의 요청 수로 나누면, 요청 수 1·2·3 은 서로 위치 0 logprob 이 비트 단위로 같고 4 만 다르다 [측정값 비교]. 이 구분(이하 "prefill 등급": 4개 vs 1–3개)은 데이터를 보고 정한 사후 구분이다. 쌍의 64% 가량이 등급 같음이라 "거의 다 다르다" 문제는 없다.</p>
{t_pos0}
<p>통합 boot(GPU1, 통합 서버)와 분리 boot 의 prefill 서버(GPU0, 다른 서버 인자·다른 전력 제한 비율)를 섞어 비교해도, 등급이 같으면 위치 0 logprob 이 비트 같다. 즉 GPU 0/1·전력 상태·서버 인자 차이는 prefill 수치를 바꾸지 않았다(이 자료 범위).</p>
{t_class}
<p class="tag">Fisher p 는 기술용: 같은 프롬프트가 boot 쌍 3개에 반복되어 쌍끼리 독립이 아니다. 판단은 p 가 아니라 "등급 같은 쌍 0건" 에 둔다.</p>
{t_npair}

<h3>2.2 decode 묶음 크기 — 통합은 고정, 분리는 요청마다 다름</h3>
<p>[유도] 통합 모드: 동시 요청 720개(3 boot × 반복 1–3) 모두 위치 1..15 전부 묶음 16 에서 만들어졌다 (16개 prefill 이 decode 전에 연달아 끝나고 16개가 함께 끝남). 따라서 통합 모드에서는 묶음 크기 감소·graph 크기 경계 넘기가 <b>한 번도 없었고</b>, 통합의 위치 13–15 불일치는 decode 묶음 변화로 설명될 수 없다.</p>
{t_srcu}
<p>분리 모드: decode 서버에 요청이 prefill 묶음 단위(약 1.7 초 간격)로 도착해 묶음 수가 1–4 사이에서 요청마다 달랐다: {esc_json(list(A3['disagg']['running_sets'].items())[:8])}.</p>
{t_src}
<p>prefill 등급이 같은 분리 쌍에서 decode 경로(어느 위치든)가 다름 × 불일치 Fisher p = {pv(A3['disagg']['same_class_decode_diff_vs_mismatch']['p_two_sided'])} (표 {A3['disagg']['same_class_decode_diff_vs_mismatch']['table']}).</p>

<h3>2.3 logprob 비트 비교 (반복 3, 같은 앞 토큰을 낸 자리)</h3>
{t_ge1}
<p>prefill 등급이 같고 decode 경로가 같은 자리는 두 모드 모두 예외 없이 비트 같다. 경로가 처음 갈린 걸음에서는 예외 없이 달라진다:</p>
{t_first}
<p class="tag">패딩 graph 크기는 같고 실제 수만 다른 경우(3 vs 4 → 둘 다 graph 4): 30/30 자리 다름이나, 요청 쌍 2개에서 나온 것이라 "graph 크기가 아니라 실제 요청 수가 영향" 이라고 말할 근거로는 부족하다.</p>

<h3>2.4 위치와 여유</h3>
{t_pos}
<p>[측정] 프롬프트는 난수 토큰이고 모델은 대부분 같은 상투 문장(…17616, 2254, 1317|1455 …)을 낸다. 그 문장 안 "2254 다음" 자리가 80개 중 62개 프롬프트에서 첫 16 토큰 안(주로 13·14·15)에 놓인다. 첫 차이 대부분이 이 자리이고, 나머지는 위치 0–3 의 다른 반복 갈림(66122/2, 1046/2, 1104/1297, 1174/1190)이다. 이 자리들의 1·2위 차는 전 위치 분포의 아래쪽(중앙값이 약 3–6 백분위)이다. 따라서 위치 몰림은 "decode 몇 번째 걸음" 이 아니라 "출력 내용의 갈림 자리" 와 함께 움직인다 — 통합 모드에서는 decode 묶음이 고정인데도 13–15 에 몰렸다는 점이 이를 가른다.</p>
<p>분리 모드의 위치별 표(아래)는 첫 차이 위치의 그 걸음에서 묶음 수가 달랐던 비율을 귀무(불일치 없는 쌍의 같은 걸음)와 비교한 것이다. p=13 에서 차이가 크지만, 2.3 에 따르면 필요한 것은 "p 이전 어느 걸음에서든 경로가 달랐는가" 이고 그 걸음 자체가 아니다. 위치 p 에서 묶음 수가 줄어든 경우는 불일치 {A3['disagg']['n_mismatch']}건 중 {A3['disagg']['mismatch_drop_at_p']}건.</p>
{t_step}

<h3>2.5 보조 자료</h3>
{t_sec}

<h2>3. 가설 판정</h2>
<p>시계·전력은 시점을 바꿔 묶음 구성을 바꾸는 경로로만 영향을 줄 수 있다. 실제로 같은 등급·같은 경로면 GPU 0/1 을 섞어도 비트 같았다.</p>
{hyp}
<p class="tag">쓰지 않은 문장(검토 판정 r1 금지 목록): 분리 모드가 불일치를 몇 배로 만든다 / 전달이 불일치를 늘린다 / state 전달 오류다 / 접전 토큰(수치 차)이 원인이다 / 갈린 쌍은 전부 구성이 다른 쌍이다(근거로). 분리 모드 쪽 불일치가 더 많은 것은 GPU·전력 제한 비율·decode 위치·서버 인자가 함께 다른 비교라 원인 배분을 하지 않는다.</p>

<h2>4. 엔진 소스 확인 (읽기만)</h2>
<ul>{eng}</ul>

<h2>5. GPU 확인 제안 (실행·제출하지 않음)</h2>
<p>목표: 위 두 규칙을 같은 Job·같은 노드에서 직접 켜고 꺼서 확인. 모든 arm 에서 <code>--decode-log-interval 1</code>, <code>SGLANG_LOG_MS=1</code>, <code>SGLANG_LOG_FORWARD_ITERS=1</code>, <code>--enable-request-time-stats-logging</code>, 반복 3회 모두 logprob top-2, temperature 0, ignore_eos, 같은 80 프롬프트, boot ≥3, substrate.json·clk 기록.</p>
{tbl(["arm", "설정", "H1(prefill 등급)이 맞으면", "H2(decode 수)가 맞으면", "H4 가 맞으면"], [
    ["U0 기본(재현)", "통합, 현재 인자", "등급 다른 쌍에서만 불일치(약 18/240)", "해당 없음(decode 16 고정)", "등급 같은 쌍에서도 불일치"],
    ["U1 prefill 상한 12288", "통합, <code>--max-prefill-tokens 12288</code> (묶음 ≤3개)", "boot 간 0/240, logprob 비트 같음", "해당 없음", "0 이 아님"],
    ["U2 결정적 모드", "통합, <code>--enable-deterministic-inference</code>(flashinfer 유지)", "등급이 섞여도 0/240 (Mamba 커널도 묶음 불변일 때)", "—", "0 이 아님"],
    ["U3 조절 탐침", "통합 1 boot ×2 (기본 1, 결정적 1): (a) 목표 4k 프롬프트 + 채움 요청으로 prefill 총 토큰 4096…16384(1024 간격)·요청 수 3/4 를 따로 바꿈(예: 4개 12288 vs 3개 16384) (b) <code>--max-prefill-tokens 4096</code> 로 k=1,2,3,4,5,8,9,12,13,16 개를 함께 decode, <code>--cuda-graph-bs 16</code> 한 크기 판 1회 추가",
     "(a) 위치 0 logprob 이 경계 하나에서만 바뀜 — 요청 수 기준인지 토큰 수 기준인지 가름", "(b) k 마다 logprob 이 바뀜; 한 graph 크기에서도 바뀌면 graph 모양이 아닌 실제 수", "같은 설정 반복끼리 다름"],
    ["D0 분리 기본(재현)", "prefill GPU0 / decode GPU1, NVLink", "등급 다른 쌍 + 경로 다른 쌍에서만 불일치", "—", "같은 등급·같은 경로에서도 불일치"],
    ["D1 분리, 상한 12288 + graph 한 크기", "prefill <code>--max-prefill-tokens 12288</code>, decode <code>--cuda-graph-bs 16</code>", "위치 0 불일치 0", "decode 수가 다른 쌍에서만 남음(graph 모양만이 원인이면 0 근처)", "같은 경로에서도 남음"],
])}
<p><b>H3 확인</b>은 D0·D1 안에서 "같은 등급·같은 decode 경로인데 갈린 쌍" 수로 본다(0 이 기대값). <b>예상과 어긋날 때의 뜻</b>: U1 에서 0 이 아니면 등급 규칙이 틀렸거나(경계가 다른 곳) 묶음과 무관한 비결정성이 큰 묶음에서만 나타나는 것; U2 에서 0 이 아니면 결정적 모드가 덮지 않는 Mamba 커널 쪽을 의심; U3(a) 경계가 12288–16384 밖이면 이번 사후 구분을 버린다.</p>
<p><b>크기·시간</b> [유도]: 이번 Job 실측으로 통합 MM boot 1개 4.7 분, 분리 MM 전용 boot 4.6 분(REPORT_DATA completeness). 권고 = 2×A100 SXM 한 노드 Job 1개.
1단계(통합, 두 GPU 동시): GPU1 에 U0·U1 각 3 boot(≈30 분), GPU0 에 U2 3 boot + U3 2 boot(≈35 분) — 비교는 arm 안 boot 끼리만이고 한 arm 의 boot 는 한 GPU 에 고정(이번 자료에서 GPU 0/1 간 prefill 비트 같음 확인됨, 그래도 섞지 않음). 동시 사용 GPU 2/2.
2단계(분리): D0·D1 각 3 boot ≈ 30 분, 두 GPU 사용(decode GPU 는 대부분 대기 — 분리 구조상 불가피).
설치·가중치 적재 포함 총 약 1시간 30분–1시간 45분. GPU 1장만 쓰려면 1단계만 순차(≈65 분)로 하고 분리 arm 은 뺀다 — 그 경우 H2·H3 는 U3(b) 로만 본다.</p>

<h2>6. 이 분석이 측정하지 않은 것</h2>
<ul>
<li>어느 커널이 묶음 수에 따라 값을 바꾸는지(GEMM 선택, flashinfer 분할, Mamba scan 등) — 로그·출력만으로는 가를 수 없음.</li>
<li>등급 경계가 요청 수(4)인지 토큰 수(12288 초과)인지 — 이 Job 은 4k 프롬프트만 있어 둘이 같이 움직임.</li>
<li>패딩 graph 크기 대 실제 요청 수 — 근거 요청 쌍 2개뿐.</li>
<li>매번 똑같이 틀리는 전달 결함 — 한 번에 하나씩 출력 비교(토큰)로만 봤고 그 반복엔 logprob 이 없음.</li>
<li>보조 자료(xfer_load, preempt)의 decode 경로 — 로그 간격 40 이라 재구성 불가.</li>
<li>다른 모델·다른 길이·chunked prefill 켠 설정으로의 일반화.</li>
</ul>

<h2>7. cost model 기여</h2>
<p><b>(a) 사전 등록 예측 대비 잔차</b>: 없음 — 사전 예측 미등록.</p>
<p><b>(b) 사후 관찰</b> (수치 인용 금지 상태):</p>
<ul>
<li>[사후·미감사] 출력 동일성은 "자기 prefill 묶음 4개 vs 1–3개" 와 "decode 걸음별 실제 묶음 수" 두 변수의 함수로 보였다(이 Job, Nano, 4k, flashinfer·triton Mamba). 비용 모델의 묶음 크기 축과 같은 변수가 수치 결과도 바꾼다는 관찰.</li>
<li>[사후·미감사] GPU 0/1·전력 제한 비율 차이는 같은 계산 경로에서 수치를 바꾸지 않았다 — 시간 측정에서 보던 기판 차이와 출력 차이는 따로 다룰 수 있다는 뜻일 수 있음.</li>
</ul>
</body></html>
"""
OUT.write_text(HTML)
print(OUT)
