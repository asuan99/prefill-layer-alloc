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

t_align = tbl(["창 정렬(보조 점검)", "같은 등급·같은 경로인데 logprob 다름", "같은 경로·같음", "다른 경로·다름", "다른 경로·같음"],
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


A3c, A3d, A3e, A7b = D["A3c_alignment_running_check"], D["A3d_order_confound"], D["A3e_effective_n"], D["A7b_job_engine_tree"]
VERDICT = "VERDICT_mismatch_cpu_r1_2026-12-14.html"

t_run = tbl(["boot", "창 정렬", "정합(들어옴·나감 둘 다 보임)", "모순(한쪽만)", "판단 불가(다른 요청 증감과 겹침)"],
            [[b, sh, v.get("정합", 0), v.get("모순", 0), v.get("판단 불가", 0)] for b, o in A3c["boots"].items() for sh, v in o.items()])
max_contra0 = max(o["shift+0"].get("모순", 0) for o in A3c["boots"].values())
fdh = A3e["disagg_first_divergent_step_position_hist"]
n_fd = sum(fdh.values())
n_fd1 = fdh.get("1", 0)
oc_u, oc_d = A3d["unified"], A3d["disagg"]

S1, S2, S3, S4 = A6["S1_xfer_load_S4kx16"], A6["S2_xfer_load_probe3"], A6["S3_preempt_job1_control"], A6["S4_preempt_probe_C0"]
t_sec = tbl(["자료", "볼 수 있는 것", "결과(기술값)", "판정에 쓰는가"], [
    ["xfer_load S 4k×16 (분리, 4 boot, nvlink/tcp)", "prefill 등급만(decode 로그 간격 40 → 경로 재구성 불가)",
     f"토큰 불일치: 등급 같음 {frac(S1['same_class'])} ({100*S1['mismatch_rate_same_class']:.0f}%), 다름 {frac(S1['diff_class'])} ({100*S1['mismatch_rate_diff_class']:.0f}%) — 등급과 거의 무관; 위치 0 첫 차이 등급 다름 {S1['first_diff_pos_diff_class'].get('0', 0)}건·같음 {S1['first_diff_pos_same_class'].get('0', 0)}건",
     "쓰지 않음"],
    ["xfer_load probe 2026-11-23 (분리, 3 boot)", "같음. /tmp 추출본 — 출처 tgz 와 추출 파일 sha256 은 SECONDARY JSON provenance 에 기록, 추출본은 사라질 수 있어 재현 불가 가능",
     f"등급 같음 {frac(S2['same_class'])}, 다름 {frac(S2['diff_class'])}", "쓰지 않음"],
    ["preempt Job 1 control (통합, chunked prefill 8192, 512 토큰)", "같은 boot meas0 vs meas1; prefill 묶음 최대 8192 토큰",
     "rt_on: L1024 " + f"{S3['PF_rt_on_control0']['L1024']['n_diff']}/8, 그 외 L 0/8; rt_off: L1024 {S3['PF_rt_off_control0']['L1024']['n_diff']}/8, L126976 {S3['PF_rt_off_control0']['L126976']['n_diff']}/8, 그 외 0/8",
     "쓰지 않음(decode 로그 간격 40 — 가를 수 없음)"],
    ["preempt probe 2026-12-02 C0 (통합, 8 동시)", "prefill 줄 분포만(요청 대응 없음)",
     f"8k 통과: 16384 토큰 묶음 {S4['prefill_line_hist'].get('seq2_tok16384', 0)}줄·8192 토큰 묶음 {S4['prefill_line_hist'].get('seq1_tok8192', 0)}줄; 1k 최대 7168 토큰. 원 NOTE: 1k 0/8, 8k 2/8",
     "쓰지 않음(요청 대응 없음)"],
])

hyp = tbl(["가설", "이 가설이 맞다면 보일 것", "본 것(기술값)", "판정"], [
    ["H1 prefill 묶음 구성에 따른 수치 차",
     "자기 prefill 묶음 구성이 다르면 위치 0 logprob 부터 달라지고, 같으면 비트 같음",
     f"구성원이 달라도 요청 수가 같으면 위치 0 비트 같음. 요청 수 1·2·3 끼리 같고 4 만 다름(두 모드·두 GPU). 통합 불일치는 등급 다른 쌍에서만(반복 1 {frac(U['boot_pairs_rep1']['diff_class'])} 대 등급 같음 {frac(U['boot_pairs_rep1']['same_class'])}). "
     f"교락: 4건 묶음은 burst 안 가운데 순번(통합 {oc_u['n4_in_middle']}/{oc_u['n4_total']}, 분리 {oc_d['n4_in_middle']}/{oc_d['n4_total']}); 둘이 어긋난 유일한 logprob 자료(d0 반복 3 bundle 2)는 {oc_d['rep3_matches_size_side']}/{len(oc_d['discordant_rep3_rows'])} 이 크기 쪽 값과 일치(n {len(oc_d['discordant_rep3_rows'])}, burst 1). 요청 수 4 대 토큰 16384 는 같이 움직임.",
     "맞음과 어긋나지 않음(사후·기술값). 원인 변수로 확정 아님 — 순번 교락은 burst 1개로만 갈라짐, 경계는 가를 수 없음"],
    ["H2 decode 묶음 크기 / cuda graph 패딩 크기 변화",
     "같은 prefill 등급이어도 decode 걸음 묶음 크기가 다르면 그 걸음부터 logprob 이 달라지고, 같으면 비트 같음",
     f"통합: 동시 요청 720 건 모든 위치에서 묶음 16(720/720) — 통합 불일치는 decode 묶음 크기 변화로 설명되지 않음. 분리: 같은 등급·같은 경로 logprob 다름 0/695; 처음 갈린 걸음 logprob 다름 {sum(v['differ'] for v in fs.values())}/{sum(v['differ']+v['same'] for v in fs.values())}, 그중 {n_fd1}/{n_fd} 이 위치 1(전달 직후 첫 decode).",
     "분리 모드에서 decode 진입 시점·묶음 수(전달 도착 시점과 교락)와 함께 움직임 — 묶음 수와 전달 도착 시점을 이 자료로 가를 수 없음. graph 크기 대 실제 수도 가를 수 없음"],
    ["H3 분리 모드 state 전달 결함",
     "prefill 등급·decode 경로가 같아도 boot 간 값이 갈림; 또는 한 번에 하나씩 실행에서 통합 vs 분리 출력이 갈림",
     f"같은 등급·같은 경로: boot 쌍 불일치 0/{src.get('prefill 등급 같음·decode 경로 같음', {'n':0})['n']}, logprob 비트 같음 695/695; 한 번에 하나씩 통합 vs 분리 토큰 {A1['serial_unified_vs_disagg']['n_diff']}/{A1['serial_unified_vs_disagg']['n']}",
     f"이 자료의 불일치를 설명하는 데 전달 결함이 필요하지 않았다. 단 분리 모드에서 경로가 처음 갈린 걸음 {n_fd}건 중 {n_fd1}건이 위치 1이라 전달 도착 시점과 decode 묶음 수를 가르지 못하고, 결정적 전달 결함은 logprob로 시험되지 않았다. 전달 정확성 주장 아님."],
    ["H4 boot 마다 다른 비결정성(묶음과 무관)",
     "같은 등급·같은 경로에서도 boot 간 logprob 이 갈림; 한 번에 하나씩도 boot 간 갈림",
     "통합 같은 등급 위치 ≥1 logprob 비트 같음 2310/2310, 위치 0 146/146; 분리 695/695; 한 번에 하나씩 boot 간 0/480; 같은 boot 반복 1 vs 2 통합 등급 같음 0/166",
     "맞지 않음(이 Job 범위)"],
])

CITABLE = [
    "그리드 Job pdmux-xfer-grid-e6ccbb4-20261201104622(Nano 4k 프롬프트 16건 동시, 앞 16토큰)의 불일치 건수(통합 18/240, 분리 40/240, 한 건씩 부팅 쌍마다 0/80, 통합×분리 한 건씩 0/720)는 봉인 분석 함수로 CPU에서 다시 세어 재현됐다.",
    "(사후·기술값) 같은 Job에서 첫 토큰의 logprob은 자기 prefill 묶음이 4건(16384 토큰)인가 1–3건인가에 따라 80개 프롬프트 모두에서 두 값으로 갈렸다. 같은 쪽이면 부팅·GPU(0/1)·모드가 달라도 비트 단위로 같았고(432/432), 다른 쪽이면 모두 달랐다(288/288). 이 구분은 데이터를 보고 정했으며 요청 수와 토큰 수가 함께 움직여 둘을 가르지 못한다.",
    "(사후·기술값) 통합 서버에서 앞 16토큰 불일치는 prefill 묶음 크기 등급이 다른 부팅 쌍에서만 나왔다(반복 1: 같음 0/154, 다름 18/86). 불일치가 있었던 21개 (프롬프트, 반복) 단위(프롬프트 12개)는 모두 등급 2:1 분할과 일치했다.",
    "(사후·기술값) 통합 서버의 동시 요청 720건은 위치 1–15를 모두 묶음 16인 decode 걸음에서 만들었다(서버 로그). 통합 모드 불일치는 decode 묶음 크기 변화로 설명되지 않는다.",
    "(사후·기술값) 분리 모드에서 prefill 등급이 같은 쌍의 불일치는 decode 진입 묶음 경로가 다른 쌍에서만 나왔다(32/198 대 0/106). 경로가 처음 갈린 자리는 108건 중 107건이 위치 1이어서, 이 자료는 decode 묶음 수와 전달 도착 시점을 가르지 못한다.",
    "(사후·기술값) 첫 차이 다수(통합 30/42, 분리 82/114)는 출력에 반복되는 한 갈림 자리(토큰 2254 다음 1317/1455)에서 났다. 이 자리는 80개 프롬프트 중 62개에서 앞 16토큰 안, 주로 위치 13–15에 있다. 원인 문장이 아니다.",
    "Job이 돌린 SGLang v0.5.10 트리에서 --enable-deterministic-inference는 하이브리드 모델 검사가 없고, Mamba 계층 코드에는 deterministic/batch-invariant 분기가 없다(소스 읽기). 이 플래그가 Nano의 불일치를 없애는지는 미실측이다.",
]
FORBIDDEN = [
    "불일치의 원인은 prefill 묶음 크기(4건/16384 토큰)다 · 16384 토큰 prefill이 수치를 바꾼다 · 경계는 요청 수 4다(또는 토큰 12288 초과다)",
    "분리 모드 불일치는 decode 묶음 크기 때문이다 · cuda graph 패딩 크기가 원인이다 · graph 크기가 아니라 실제 요청 수가 영향을 준다",
    "state 전달은 정확하다 · 전달 결함은 배제됐다 · H3은 반증됐다",
    "Nano 불일치는 접전 토큰(수치 차)이다 · 위치 13–15 몰림은 갈림 자리 때문이다 · decode 걸음 순번과 무관하다",
    "분리 모드가 불일치를 두 배로 만든다 · 전달이 불일치를 늘린다",
    "결정적 모드를 켜면 불일치가 사라진다 · GPU 0/1·전력 상태는 출력에 영향이 없다",
    "갈린 쌍은 전부 묶음 구성이 다른 쌍이었다(근거로) · Fisher p를 유의성 근거로 쓰는 문장 · 보조 자료(S1–S4)를 지지 근거로 쓰는 문장",
]
cit = "".join(f"<li>{E(s)}</li>" for s in CITABLE)
forb = "".join(f"<li>{E(s)}</li>" for s in FORBIDDEN)
eng = "".join(f"<li><b>{E(k)}</b>: {E(v)}</li>" for k, v in A7.items() if k != "tag")
jt = sorted({(v["engine_tree"], v["tree_manifest_sha256"]) for k, v in A7b.items() if k != "tag"})


def esc_json(o):
    return E(json.dumps(o, ensure_ascii=False))


gpu = tbl(["arm", "설정(이 arm 이 바꾸는 노브 하나)", "주 판정량과 기대값", "어긋나면 뜻"], [
    ["U0 기본(재현)", "통합, 현재 인자, GPU 하나에 boot 3 고정", "boot 쌍 위치 0 logprob 비트 같음 = 등급 같은 쌍만(이번 Job 처럼 약 64%)", "등급 같은 쌍에서도 다르면 이번 사후 구분 폐기"],
    ["U1 prefill 상한", "통합, <code>--max-prefill-tokens 12288</code>(묶음 ≤3건)", "H1(등급 규칙)이 맞으면 위치 0·위치 ≥1 모두 boot 쌍 비트 같음 100%", "하나라도 다르면 등급 규칙 폐기(경계가 다른 곳이거나 큰 묶음에서만 보이는 다른 비결정성)"],
    ["U2 결정적 모드(처방 효과 시험)", "통합, <code>--enable-deterministic-inference</code>(flashinfer 유지). 이 모드는 prefill 을 4096 단위로 자르므로(scheduler truncation_align_size) 묶음 구성 자체도 바뀜 — 원인 시험이 아니라 처방 효과 시험", "등급이 섞여도 비트 같음 100% 이면 처방 효과 있음", "다르면 결정적 모드가 덮지 않는 경로(Mamba 커널 등) 의심 — 원인 확정 아님"],
    ["U3(a) prefill 구성 탐침", "통합. 목표 4k 프롬프트 + 채움 요청으로 (요청 수, 총 토큰) = (3, 16384) 대 (4, 12288) 및 총 토큰 12288→16384(1024 간격). <b>실현 구성 확인·폐기 규칙</b>: 매 목표 요청의 실제 prefill 묶음(요청 수·#new-token)을 interval-1 로그와 2 ms 묶기로 확인, 계획과 다르면 그 시행 폐기, 칸마다 유효 시행 ≥3 못 채우면 그 칸은 '판정 없음'", "위치 0 logprob 이 바뀌는 칸이 요청 수 쪽인지 토큰 수 쪽인지", "두 칸 모두에서 바뀌거나 둘 다 안 바뀌면 단일 경계 가정 폐기"],
    ["U3(b) decode 수 탐침", "통합, <code>--max-prefill-tokens 4096</code> 로 k=1,2,3,4,5,8,9,12,13,16 건을 함께 decode(실현 k 를 로그로 확인, 다르면 폐기)", "같은 k 끼리 boot 간 비트 같음, k 사이 다름", "같은 k 에서도 boot 간 다르면 H4 쪽"],
    ["D0 분리 기본(재현)", "prefill GPU0 / decode GPU1, NVLink", "같은 등급·같은 decode 경로 쌍 비트 같음 100%", "아니면 H3·H4 쪽 재검토"],
    ["D1a 분리, prefill 상한만", "prefill 서버 <code>--max-prefill-tokens 12288</code>", "위치 0 boot 쌍 비트 같음 100%", "아니면 등급 규칙 폐기"],
    ["D1b 분리, graph 한 크기만", "decode 서버 <code>--cuda-graph-bs 16</code>", "graph 모양만이 원인이면 D0 보다 경로 차이 쌍의 비트 다름이 줄어듦", "그대로면 graph 모양 말고 실제 묶음 수·진입 시점 쪽"],
    ["D-k 전달 시점 대 decode 수", "분리. 목표 요청을 한 번에 하나씩(동시 전달 1 고정) 보내되, 먼저 전달돼 decode 중인 긴 출력 배경 요청 k ∈ {0,1,3,7,15} 건을 깔아 둠. 실현 k 는 interval-1 로그로 확인, 다르면 폐기. <b>하네스 구현 필요 — 실현 가능성은 engine-porter·experiment-runner 확인 후</b>", "decode 수가 변수면: 같은 k 끼리 boot 간 비트 같음, k 사이 다름(전달 도착은 늘 단독이라 시점 차가 없음)", "같은 k 에서도 boot 간 다르면 전달 도착 시점·전달 경로 쪽 — H3 재검토"],
])

QUESTIONS = [
    "Q1 통합 모드에서 prefill 묶음을 ≤3건으로 묶으면 boot 쌍 logprob 이 100% 비트 같아지는가 (U0·U1)",
    "Q2 위치 0 값을 가르는 것은 요청 수 4 인가, 총 토큰 16384 인가 (U3(a))",
    "Q3 decode 동시 수 k 만 바꾸면 값이 바뀌는가, graph 한 크기에서도 바뀌는가 (U3(b)·D1b)",
    "Q4 분리 모드에서 전달 도착 시점을 고정하고 decode 수만 바꿀 때 값이 어떻게 움직이는가 (D-k)",
    "Q5 같은 등급·같은 경로인데 비트가 다른 쌍이 하나라도 있는가 (D0·D1a·D-k — H3·H4)",
    "Q6 결정적 모드가 처방으로 동작하는가(원인 시험 아님) (U2)",
]
qs = "".join(f"<li>{E(q)}</li>" for q in QUESTIONS)

HTML = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>동시 요청 출력 불일치 CPU 재분석 2026-12-14</title>
<style>
body{{font-family:sans-serif;max-width:1100px;margin:2em auto;line-height:1.55;color:#222}}
.banner{{background:#fff3cd;border:2px solid #d39e00;padding:.6em 1em;font-weight:bold}}
.audit{{background:#fdecea;border:2px solid #c0392b;padding:.6em 1em;margin-top:.5em}}
table{{border-collapse:collapse;margin:.6em 0 1.2em;font-size:.92em}} th,td{{border:1px solid #bbb;padding:.3em .5em;vertical-align:top}} th{{background:#f0f0f0}}
.tag{{color:#555;font-size:.85em}} h2{{border-bottom:1px solid #ccc;padding-bottom:.2em;margin-top:1.8em}} code{{background:#f4f4f4;padding:0 .2em}}
.box{{background:#eef6ff;border-left:4px solid #3c78d8;padding:.5em 1em}}
</style></head><body>
<div class="banner">{E(D['label'])} · 사후 탐색(사전 등록 없음) · [측정] = 원자료 그대로, [유도] = 로그를 재구성·분류한 값</div>
<div class="audit"><b>감사 상태</b>: 결과 감사 r1 완료(BLOCKER 0 · MAJOR 6 · MINOR 4), 이 판은 r1 수정 반영본 — 판정서 <a href="{VERDICT}">{VERDICT}</a>.
<b>정본 미반영 · 트랙 수준 사후 기록</b>(인용 금지 문장이 많아 CONSENSUS·COSTMODEL 에 올리지 않음; 정본 경로는 GPU 확인 Job). 인용은 아래 §0 의 7문장만, 그 외 숫자·문장은 인용 불가.</div>
<h1>동시 요청 출력 불일치(선점 없음) — 기존 원자료로 범위 좁히기</h1>
<p class="tag">2026-12-14 · Job {E(D['run'])} (Nano-9B-v2, 4k 프롬프트 16개 동시, 첫 16 토큰) · 원자료 {E(D['raw'])} · 스크립트·숫자: 같은 디렉터리 <code>mm_cpu_load.py</code>, <code>mm_cpu_analyze.py</code>, <code>mm_cpu_secondary.py</code>, <code>render_report.py</code>, <code>MISMATCH_CPU_2026-12-14.json</code>, <code>SECONDARY_2026-12-14.json</code></p>

<h2>0. 인용 가능한 문장(감사 r1, 모두 사후·CPU 재분석·기술값, 이 Job 한정)과 인용 금지 문장</h2>
<ol>{cit}</ol>
<p><b>인용 금지</b>:</p><ul>{forb}</ul>

<div class="box"><b>요약</b> [유도·사후·기술값]: 이 Job 의 출력 불일치는 두 경로 차이와 함께만 나타났다 —
(1) 자기 prefill 묶음이 4개(16384 토큰)였는가 1–3개였는가(burst 안 가운데 순번과 교락), (2) 분리 모드에서 decode 진입 시점·묶음 수(전달 도착 시점과 교락).
둘 다 같았던 쌍에서는 boot 가 달라도 logprob 이 비트 단위로 같았다(예외 0). 통합 모드에서는 decode 묶음이 언제나 16 이라 (1)만 남는다.
위치 13–15 몰림은 출력 안의 한 갈림 자리(토큰 2254 다음 1317/1455)의 위치와 함께 움직였다(원인 문장 아님).
원인 변수·기전(어느 커널인지)은 이 자료로 가를 수 없다.</div>

<h2>1. 자료 확인과 재현</h2>
<p>기존 봉인 함수(<code>xg_analyze.analyze_mm</code>, <code>compare_outputs</code>)를 import 해서 다시 셌다. 18/240, 40/240, 한 번에 하나씩 0/80(쌍마다) 모두 재현됐다 (재현 플래그 = {A1['reproduced_18_40_0']}).</p>
{t_repro}
<p class="tag">decode 로그는 매 걸음 한 줄(<code>--decode-log-interval 1</code>, ms 시각, forward 번호)이고 요청 종료 줄이 있어, 요청마다 위치 1..15 를 만든 decode 걸음 15개를 로그 순서로 되찾았다 [유도]. 6 boot × 320 요청 모두 창을 얻었고, 분리 모드는 decode 서버가 요청을 본 시각이 창 첫 걸음보다 앞섬을 960/960 확인.</p>
<p><b>창 정렬 근거(출력·logprob 을 쓰지 않는 독립 점검)</b> [유도]: 요청 창의 첫 걸음에서 묶음 수가 바로 앞 걸음보다 늘었는가(들어옴), 창 다음 걸음에서 줄었는가(나감)를 분리 모드 동시 요청 240건/boot 에서 셌다. 지금 정렬(shift 0)은 정합 159–163/240·모순 ≤{max_contra0}, 한 걸음 뒤(+1)는 모순 84–95, 한 걸음 앞(−1)은 정합 98–102. 감사자 재계산(d0: 정합 163/240·모순 ≤4, +1 모순 89, −1 정합 102)과 같은 규칙·같은 값이고, 감사자는 d0·d1 shift 0 만 보아 모순 상한을 4 로 적었다 — 세 boot 전체로는 {max_contra0}.</p>
{t_run}
<p class="tag">보조(정렬 근거로 쓰지 않음 — 규칙 자체로 정렬을 고르면 순환): logprob 규칙 위반 수는 shift 0 에서 0, ±1 에서 34·654.</p>
{t_align}

<h2>2. 결과</h2>
<h3>2.1 prefill 묶음 구성 — 구성원이 아니라 "자기 묶음 요청 수가 4인가"(사후 구분)</h3>
<p>boot 간 구성원이 완전히 같은 경우는 반복마다 0–5/240 뿐이라 구성원 비교로는 아무것도 가를 수 없다. 자기 묶음의 요청 수로 나누면, 요청 수 1·2·3 은 서로 위치 0 logprob 이 비트 단위로 같고 4 만 다르다 [측정값 비교]. 이 구분(이하 "prefill 등급": 4개 vs 1–3개)은 데이터를 보고 정한 사후 구분이고, 요청 수와 토큰 수가 함께 움직여 둘을 가르지 못한다. 쌍의 64% 가량이 등급 같음이라 "거의 다 다르다" 문제는 없다.</p>
{t_pos0}
<p>통합 boot(GPU1)와 분리 boot 의 prefill 서버(GPU0)를 섞어 비교해도 등급이 같으면 위치 0 logprob 이 비트 같았다(432/432), 등급이 다르면 모두 달랐다(288/288) — 이 Job, 같은 계산 경로 범위의 기술값.</p>
<p><b>교락 공시(burst 안 묶음 순번)</b> [유도]: 4건 묶음은 거의 늘 burst 의 가운데 순번이었다(통합 {oc_u['n4_in_middle']}/{oc_u['n4_total']}, 분리 {oc_d['n4_in_middle']}/{oc_d['n4_total']}; 1–3건 묶음이 가운데인 경우 통합 {oc_u['n13_in_middle']}/{oc_u['n13_total']}, 분리 {oc_d['n13_in_middle']}/{oc_d['n13_total']}). 크기와 순번이 어긋난 logprob 자료는 d0 반복 3 bundle 2 한 burst 뿐이고, 거기서 {oc_d['rep3_matches_size_side']}/{len(oc_d['discordant_rep3_rows'])} 이 크기 쪽 값과 일치, 순번 쪽 값과 일치 {oc_d['rep3_matches_order_side']}건(n {len(oc_d['discordant_rep3_rows'])}, burst 1 — 순번 설명을 배제하기엔 부족).</p>
{t_class}
<p class="tag">Fisher p 는 기술용이며 유의성 근거로 쓰지 않는다(같은 프롬프트가 boot 쌍 3개에 반복되어 쌍끼리 독립이 아님). 유효 표본: 통합 불일치 {A3e['unified']['mismatch_units_prompt_rep']} (프롬프트, 반복) 단위·프롬프트 {A3e['unified']['mismatch_prompts']}개; 분리 불일치 프롬프트 {A3e['disagg']['mismatch_prompts']}개({A3e['disagg']['mismatch_units_prompt_rep']} 단위).</p>
{t_npair}

<h3>2.2 decode 묶음 크기 — 통합은 고정, 분리는 요청마다 다름</h3>
<p>[유도] 통합 모드: 동시 요청 720개(3 boot × 반복 1–3) 모두 위치 1..15 전부 묶음 16 에서 만들어졌다 (16개 prefill 이 decode 전에 연달아 끝나고 16개가 함께 끝남). 통합 모드 불일치는 decode 묶음 크기 변화로 설명되지 않는다(배제되는 것은 묶음 크기 변화뿐이며, 묶음 안 행 순서·슬롯 위치는 아님).</p>
{t_srcu}
<p>분리 모드: decode 서버에 요청이 prefill 묶음 단위(약 1.7 초 간격)로 도착해 진입 시점과 묶음 수가 1–4 사이에서 요청마다 달랐다: {esc_json(list(A3['disagg']['running_sets'].items())[:8])}.</p>
{t_src}
<p>경로가 처음 갈린 decode 걸음은 {n_fd}건 중 {n_fd1}건이 위치 1(전달 직후 첫 decode)이다 — 이 자료에서 "decode 묶음 수"와 "전달 도착 시점·동시 전달 수"는 완전히 함께 움직여 가를 수 없다. 같은 등급·전체 경로가 같은 쌍은 프롬프트 {A3e['disagg_same_class_same_full_path_prompts_rep3']}개(반복 3). Fisher 표(기술용) {A3['disagg']['same_class_decode_diff_vs_mismatch']['table']}.</p>

<h3>2.3 logprob 비트 비교 (반복 3, 같은 앞 토큰을 낸 자리)</h3>
{t_ge1}
<p>prefill 등급이 같고 decode 경로가 같은 자리는 두 모드 모두 예외 없이 비트 같다. 경로가 처음 갈린 걸음에서는 예외 없이 달라진다({n_fd1}/{n_fd} 이 위치 1):</p>
{t_first}
<p class="tag">"패딩 graph 같음·묶음 수 다름 30/30 자리"는 요청 쌍 2개에서 나온 값이라 인용 금지.</p>

<h3>2.4 위치와 여유</h3>
{t_pos}
<p>[측정] 프롬프트는 난수 토큰이고 모델은 대부분 같은 상투 문장(…17616, 2254, 1317|1455 …)을 낸다. 그 문장 안 "2254 다음" 자리가 80개 중 62개 프롬프트에서 첫 16 토큰 안(주로 13·14·15)에 놓인다. 첫 차이 다수가 이 자리이고, 나머지는 위치 0–3 의 다른 반복 갈림(66122/2, 1046/2, 1104/1297, 1174/1190)이다. 위치 13–15 몰림은 이 갈림 자리의 위치와 함께 움직였다 — 원인 문장 아님. 통합에서는 위치 p 가 곧 decode 걸음 p 라 둘을 원리상 가를 수 없고, 갈림 자리 정의(앞 토큰 2254)도 사후 정의다. 갈림 자리의 1·2위 차는 전 위치 분포의 아래쪽(중앙값 약 3–6 백분위)이다.</p>
<p>분리 모드 위치별 표(기술용): 첫 차이 위치 p 의 걸음에서 묶음 수가 달랐던 비율 대 불일치 없는 쌍. 위치 p 에서 묶음 수가 줄어든 경우는 불일치 {A3['disagg']['n_mismatch']}건 중 {A3['disagg']['mismatch_drop_at_p']}건.</p>
{t_step}

<h3>2.5 보조 자료 (판정에 쓰지 않음)</h3>
{t_sec}

<h2>3. 가설 판정</h2>
<p>시계·전력은 시점을 바꿔 묶음 구성·진입 시점을 바꾸는 경로로만 영향을 줄 수 있다.</p>
{hyp}
<p class="tag">분리 모드 쪽 불일치가 더 많은 것은 GPU·전력 제한 비율·decode 위치·서버 인자가 함께 다른 비교라 원인 배분을 하지 않는다.</p>

<h2>4. 엔진 소스 확인 (읽기만)</h2>
<ul>{eng}</ul>
<p class="tag">[측정] boot 별 engine_tree_*.json: {E(str(jt))} (9 파일 동일).</p>

<h2>5. GPU 확인 제안 (실행·제출하지 않음; 사전등록 초안 전 단계)</h2>
<p><b>답하려는 질문</b>:</p><ul>{qs}</ul>
<p><b>주 판정량</b> = boot 쌍 logprob 비트 같음 비율(위치 0 과 위치 ≥1 따로; 토큰 불일치 수 아님 — 토큰은 갈림 자리 여유에 따라 흔들려 비트 차를 다 드러내지 못함). 모든 arm 에서 <code>--decode-log-interval 1</code>, <code>SGLANG_LOG_MS=1</code>, <code>SGLANG_LOG_FORWARD_ITERS=1</code>, <code>--enable-request-time-stats-logging</code>, 반복 3회 모두 logprob top-2, temperature 0, ignore_eos, 같은 80 프롬프트, boot ≥3, 한 arm 의 boot 는 한 GPU 고정, substrate.json·clk 기록. 결과는 이번 Job 수치와 섞지 않는다(새 노드 = 다른 기판).</p>
{gpu}
<p><b>검출력 메모</b> [유도]: 이번 Job 에서 규칙은 예외 0 이었으므로 판정은 "하나라도 어긋나면 폐기" 로 둔다. boot 3 → boot 쌍 3, 프롬프트 80 → 위치 0 비교 240 개. U1 에서 H1 이 맞으면 240/240 같음이 기대값이고, 등급 규칙이 틀려 이번 Job 같은 섞임이 남으면 같음은 약 64%(이번 U 반복 3: 154/240)라 차이가 매우 크다. 묶음과 무관한 비결정성(H4)이 비교마다 확률 r 로 생긴다면 240 비교에서 하나 이상 볼 확률은 1−(1−r)^240: r=1% → 91%, r=0.5% → 70%, r=0.1% → 21%. 즉 boot 3 으로는 약 1% 이상의 H4 를 놓치기 어렵고 0.1% 수준은 가를 수 없다(boot 4 → 쌍 6·비교 480 이면 r=0.5% 에서 91%).</p>
<p><b>크기·시간</b> [유도]: 이번 Job 실측으로 통합 MM boot 1개 4.7 분, 분리 MM 전용 boot 4.6 분(REPORT_DATA completeness). 권고 = 2×A100 SXM 한 노드 Job 1개.
1단계(통합, 두 GPU 동시): GPU1 에 U0·U1 각 3 boot(≈30 분), GPU0 에 U2 3 boot + U3(a)·(b) 각 1–2 boot(≈35–45 분). 동시 사용 GPU 2/2.
2단계(분리): D0·D1a·D1b 각 3 boot ≈ 45 분, D-k 3 boot ≈ 30 분(하네스 구현 뒤 추정) — 두 GPU 사용(decode GPU 는 대부분 대기, 분리 구조상 불가피).
설치·가중치 포함 총 약 2–2.5 시간. GPU 1장만 쓰려면 1단계만 순차(≈75 분) — 그 경우 Q4·Q5 의 분리 모드 부분은 답하지 못한다.</p>

<h2>6. 이 분석이 측정하지 않은 것</h2>
<ul>
<li>원인 변수와 기전: prefill 쪽은 묶음 크기와 burst 안 순번이 교락(어긋난 burst 1개), 분리 decode 쪽은 묶음 수와 전달 도착 시점이 교락(107/108 위치 1). 어느 커널인지도 미확인.</li>
<li>등급 경계가 요청 수(4)인지 토큰 수(12288 초과)인지 — 이 Job 은 4k 프롬프트만 있어 둘이 같이 움직임.</li>
<li>패딩 graph 크기 대 실제 요청 수 — 근거 요청 쌍 2개뿐.</li>
<li>매번 똑같이 틀리는 전달 결함 — 한 번에 하나씩 출력 비교(토큰)로만 봤고 그 반복엔 logprob 이 없음.</li>
<li>통합 decode 묶음 안의 행 순서·슬롯 위치의 영향 — 묶음 크기만 고정임을 확인.</li>
<li>보조 자료(xfer_load, preempt)의 decode 경로 — 로그 간격 40 이라 재구성 불가, 판정에 쓰지 않음.</li>
<li>다른 모델·다른 길이·chunked prefill 켠 설정으로의 일반화.</li>
</ul>

<h2>7. cost model 기여</h2>
<p><b>(a) 사전 등록 예측 대비 잔차</b>: 없음 — 사전 예측 미등록.</p>
<p><b>(b) 사후 관찰</b> (수치 인용 금지; <b>promote 대상 아님</b> — 감사 r1 MINOR 4):</p>
<ul>
<li>[사후·미감사] 출력 동일성은 이 Job(Nano, 4k, flashinfer·triton Mamba)에서 "자기 prefill 묶음 4개 vs 1–3개"와 "분리 모드 decode 진입 시점·묶음 수(전달 도착 시점과 교락)"와 함께 움직였다. 비용 모델의 묶음 크기 축과 같은 변수가 수치 결과와도 함께 움직인다는 관찰.</li>
<li>[사후·미감사] 같은 등급·같은 경로에서는 GPU 0/1 을 섞은 위치 0 비교도 비트 같았다(이 Job 범위) — 출력 차이와 기판 시간 차이를 따로 다룰 수 있을지 모른다는 관찰일 뿐 일반화 아님.</li>
</ul>
</body></html>
"""
OUT.write_text(HTML)
print(OUT)
