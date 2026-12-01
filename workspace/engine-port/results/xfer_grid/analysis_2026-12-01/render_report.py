#!/usr/bin/env python3
"""Renders ANALYSIS_XFER_GRID_2026-12-01.html from REPORT_DATA.json (made by xg_report_data.py from the sealed analyzer output) and the sealed PREREG rev1 (verbatim sections)."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
XG = os.path.dirname(HERE)
d = json.load(open(os.path.join(HERE, "REPORT_DATA.json")))
prereg = open(os.path.join(XG, "PREREG_XFER_GRID_rev1_2026-12-01.html")).read()
i = prereg.index("<p><b>실행 전 공시")
DISCLOSURE = prereg[i:prereg.index("</p>", i) + 4]
j = prereg.index("<p><b>금지 문장")
FORBID = prereg[j:prereg.index("</ul>", j) + 5]
g = d["grid"]
mm = d["mm"]
ph = d["posthoc"]
sub = d["substrate"]
BS = ["8", "11", "12", "15", "16", "23"]


def T(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><tr>{h}</tr>{b}</table>'


f3 = lambda x: f"{x:.3f}"  # noqa: E731
f2 = lambda x: f"{x:.2f}"  # noqa: E731
pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
A31, NANO = g["a31"], g["nano"]


def ci(x, f=f3):
    return f"{f(x['point'])} [{f(x['lo'])}, {f(x['hi'])}]"


# ---------- tables
def mult_table(m):
    G_ = g[m]
    rows = []
    for src, name in (("server", "서버 로그 값"), ("client", "클라이언트 chunk 값(병기)")):
        for bid in G_["boots"]:
            rows.append([name, bid] + [f3(G_[src]["mult_by_boot"][bid][b]) for b in BS])
        rows.append([f"<b>{name} 평균</b>", ""] + [f"<b>{f3(G_[src]['mult_point'][b])}</b>" for b in BS])
        rows.append([f"{name} 평균, ms (배수×식 값 {G_['pred_diff_ms']:.2f})", ""] + [f"{G_[src]['mult_point'][b] * G_['pred_diff_ms']:.3f}" for b in BS])
    return T(["값", "부팅"] + [f"b={b}" for b in BS], rows)


def inc_table(m):
    G_ = g[m]
    names = [("8->11", "8→11 (같은 graph 12)", "안쪽"), ("11->12", "11→12 (graph 12→16)", "경계"), ("12->15", "12→15 (graph 16)", "안쪽"), ("15->16", "15→16 (graph 16→24)", "경계"),
             ("16->23", "16→23 (graph 24)", "안쪽"), ("boundary", "경계 변화 B", ""), ("total", "총 변화 T = m(23)−m(8)", ""), ("16-8", "m(16)−m(8)", "")]
    rows = []
    for k, lab, kind in names:
        x = G_["server"]["inc"][k]
        y = G_["client"]["inc"][k]
        rows.append([lab, kind, ci(x), " / ".join(f3(v) for v in x["by_boot"]), ci(y)])
    return T(["증분(배수)", "구분", "서버 로그 값 점값 [95%]", "부팅별 점값", "클라이언트 chunk 값 [95%]"], rows)


def share_table():
    rows = []
    for m, nm in (("a31", "a31 (판정)"), ("nano", "Nano (기술값)")):
        for src, sn in (("server", "서버 로그 값"), ("client", "클라이언트 chunk 값")):
            s = g[m][src]["share"]
            rows.append([nm, sn, f3(s["point"]), f"[{f3(s['lo'])}, {f3(s['hi'])}]", " / ".join(f3(v) for v in s["by_boot"]), s["n_bad"], g[m][src]["label"]["label"], e_(g[m][src]["label"]["reason"])])
    return T(["모델", "값", "경계 몫 s 점값", "95% 구간", "부팅별 s", "T≤0 재표집", "라벨", "라벨이 거친 마지막 단계"], rows)


def e_(s):
    return s.replace("<", "&lt;").replace(">", "&gt;")


def comp_table():
    rows = []
    for bid in d["run_done"]["order"] + ["XGRID_gate_unified", "XGRID_gate_nvlink"]:
        c = d["completeness"][bid]
        rows.append([bid, c["kind"], c["model"], c["mode"], d["run_done"]["attempts"].get(bid, ["OK"])[0] if bid in d["run_done"]["attempts"] else "OK(gate)", c["void_steps"], f"{c['minutes']:.1f}",
                     f"{d['time_model']['per_boot_min'].get(bid, float('nan')):.1f}" if bid in d["time_model"]["per_boot_min"] else "—", c["n_health"], c["n_health_bad"],
                     (f"{c['clock_offset_s'][0]:.2f}" if c["clock_offset_s"] else "—"), "예" if c["graph_ok"] else "아니오", c["mm_requests"] or "—", c["r_events"] or "—"])
    return T(["부팅", "종류", "모델", "모드", "시도 결과", "void 단계", "걸린 분", "모형 분", "건강 확인 횟수", "이상", "시계쌍 오차 s", "graph 9–24 = 12·16·24", "불일치 요청", "격자 이벤트"], rows)


def cell_table():
    rows = []
    for bid in ("XGRID_g0", "XGRID_g1", "XGRID_d0", "XGRID_d2"):
        c = d["grid_cells"][bid]
        row = [bid]
        for b in BS:
            row.append(" / ".join(f"{c[f'b{b}|L{L}']['server_valid']}" for L in (4096, 32768)))
        rows.append(row)
    return T(["부팅 (4k 유효 / 32k 유효, 모두 10건 중)"] + [f"b={b}" for b in BS], rows)


def pos_table():
    rows = []
    for m in ("a31", "nano"):
        for bid, v in g[m]["server"]["position_by_boot"].items():
            rows.append([m, bid, f2(v["range"]), " ".join(f"{L // 1024}k:" + "/".join(f"{v['mean_pos'][str(L)][b]:.1f}" for b in BS) for L in (4096, 32768))])
    return T(["모델", "부팅", "평균 에폭 위치 b 사이 최대 차 (한계 0.25)", "길이별 평균 위치 (b=8/11/12/15/16/23)"], rows)


def pairs_table():
    rows = []
    for mode, nm in (("U", "통합 서버"), ("D", "분리 모드(NVLink)")):
        o = mm["modes"][mode]
        rows.append([nm, "부팅 쌍 반복 1 (등록 입력)", " / ".join(f"{a[0][-2:]}+{a[0][-1]}…" if False else f"{'+'.join(x[-2:] for x in a[0])}: {a[1]}" for a in o["pairs_rep1"]), f"{sum(a[1] for a in o['pairs_rep1'])}/240"])
        rows.append([nm, "부팅 쌍 반복 2 (기술값)", " / ".join(f"{'+'.join(x[-2:] for x in a[0])}: {a[1]}" for a in o["pairs_rep2"]), f"{sum(a[1] for a in o['pairs_rep2'])}/240"])
        rows.append([nm, "같은 부팅 안 반복 1 대 2 (기술값)", " / ".join(f"{k[-2:]}: {v[0]}" for k, v in o["within_rep1_rep2"].items()), f"{sum(v[0] for v in o['within_rep1_rep2'].values())}/240"])
        rows.append([nm, "같은 부팅 안 동시(반복 1) 대 한 건씩 (기술값)", " / ".join(f"{k[-2:]}: {v[0]}" for k, v in o["concurrent_vs_serial"].items()), f"{sum(v[0] for v in o['concurrent_vs_serial'].values())}/240"])
        rows.append([nm, "logprob 켠(반복 3) 대 끈(반복 1) 출력, 같은 부팅 (기술값)", " / ".join(f"{k[-2:]}: {v[0]}" for k, v in o["lp_vs_plain"].items()), f"{sum(v[0] for v in o['lp_vs_plain'].values())}/240"])
    return T(["모드", "비교", "부팅(쌍)별 건수 (/80)", "합"], rows)


def pos_hist_table():
    rows = []
    for mode, nm in (("U", "통합"), ("D", "분리")):
        h = {}
        for p in mm["modes"][mode]["first_diff_positions"]:
            h[p] = h.get(p, 0) + 1
        rows.append([nm] + [h.get(p, 0) for p in (0, 1, 2, 3, 13, 14, 15)] + [len(mm["modes"][mode]["first_diff_positions"])])
    return T(["모드", "위치 0", "1", "2", "3", "13", "14", "15", "합"], rows)


def tok_table():
    rows = []
    for mode, nm in (("U", "통합"), ("D", "분리")):
        tp = mm["modes"][mode]["token_pairs"]
        rows.append([nm, ", ".join(f"{k.replace('|', ' ↔ ')}: {v}" for k, v in sorted(tp.items(), key=lambda kv: -kv[1]))])
    return T(["모드", "처음 갈린 자리의 토큰 쌍(순서 무시하지 않음, 건수)"], rows)


def cc_table():
    rows = []
    for mode, nm in (("U", "통합"), ("D", "분리")):
        o = mm["modes"][mode]
        c = o["close_call"]
        s = o["pct_summary"]
        rows.append([nm, c["n_mismatch_pos_ge1"], c["n_mismatch_pos0"], f"{c['n_close']} ({pc(c['close_share'])})", c["n_far"], c["n_unclassifiable"], f"{s['median']:.3f}", f"{s['min']:.3f}–{s['max']:.3f}", o["dummy_dropped"], "아니오(90% 미만)"])
    return T(["모드", "위치≥1에서 갈린 쌍 건수(반복 3)", "위치 0에서 갈린 건수", "접전(하위 5% 안) 건수·비율", "하위 50% 밖", "분류 불가", "갈린 자리의 백분위 중앙값", "백분위 범위", "더미 값 제거 건수", "접전 자리 라벨"], rows)


def sub_phase_table():
    rows = []
    for m in ("a31", "nano"):
        for gpu in (0, 1):
            by = sub["by_b"][f"{m}|gpu{gpu}"]
            rows.append([m, f"GPU {gpu} ({'prefill' if gpu == 0 else 'decode'})"] + [f"{pc(by[b]['cap'])} / {by[b]['sm']:.0f} MHz / {by[b]['temp']:.0f} °C" for b in BS])
    return T(["모델", "GPU", *[f"b={b}: SwPowerCap 표본 비율 / 평균 SM 클럭 / 평균 온도" for b in BS]], rows)


def sub_len_table():
    rows = []
    rr = sub["prefill_gpu_by_b_length"]
    for m in ("a31", "nano"):
        for L in (4096, 32768):
            rows.append([m, f"{L // 1024}k"] + [f"{pc(next(r['cap0'] for r in rr if r['model'] == m and r['b'] == int(b) and r['L'] == L))} / {next(r['sm0'] for r in rr if r['model'] == m and r['b'] == int(b) and r['L'] == L):.0f}" for b in BS])
    return T(["모델", "긴 요청", *[f"b={b}: prefill GPU SwPowerCap 비율 / 평균 클럭 MHz (송신~합류 첫 토큰)" for b in BS]], rows)


def sub_dec_len_table():
    rows = []
    rr = sub["by_b_length_join_window"]
    for m in ("a31", "nano"):
        for L in (4096, 32768):
            rows.append([m, f"{L // 1024}k"] + [f"{pc(next(r['cap1'] for r in rr if r['model'] == m and r['b'] == int(b) and r['L'] == L))} / {next(r['sm1'] for r in rr if r['model'] == m and r['b'] == int(b) and r['L'] == L):.0f}" for b in BS])
    return T(["모델", "긴 요청", *[f"b={b}: decode GPU 합류 창 SwPowerCap 비율 / 평균 클럭 MHz" for b in BS]], rows)


def mmsec_table():
    rows = []
    for r in sub["mm_section"]:
        rows.append([r["boot"], r["kind"], f"GPU {r['gpu']}", pc(r["cap"]), f"{r['sm_mean']:.0f}"])
    return T(["부팅", "종류", "GPU", "불일치 구간 SwPowerCap 표본 비율", "평균 SM 클럭 MHz"], rows)


def sd_table():
    rows = []
    for k, v in ph["sd"].items():
        rows.append([k.replace("|L", " ").replace("4096", "4k").replace("32768", "32k"), f"{v['event_sd_within_cell_ms']:.3f}", f"{v['boot_to_boot_sd_rms_ms']:.4f}", v["n_cells"]])
    return T(["모델 길이", "같은 (부팅, b, 길이) 셀 안 이벤트 sd (ms, 서버 로그 값)", "부팅 사이 sd (셀 평균 차 ÷√2, RMS, ms)", "셀 수"], rows)


def posfx_table():
    rows = []
    for k, v in ph["epoch_position_effect"].items():
        rows.append([k.replace("|L", " ").replace("4096", "4k").replace("32768", "32k"), f"{v['mean_pos1_minus_pos0_ms']:.3f} ± {v['se_ms']:.3f}", v["n_cells"], " / ".join(f"{v['by_b'][b]:.3f}" for b in BS)])
    return T(["모델 길이", "위치 1 − 위치 0 (ms, 같은 셀 안, 평균 ± 표준오차)", "셀 수", "b=8/11/12/15/16/23별"], rows)


def prior_table():
    prior = {"a31": (2.17, 3.99), "nano": (0.32, 0.59)}
    rows = []
    for m in ("a31", "nano"):
        G_ = g[m]
        rows.append([m, f"{prior[m][0]:.2f} / {prior[m][1]:.2f}", f"{G_['client']['mult_point']['8'] * G_['pred_diff_ms']:.2f} / {G_['client']['mult_point']['16'] * G_['pred_diff_ms']:.2f}",
                     f"{G_['server']['mult_point']['8'] * G_['pred_diff_ms']:.2f} / {G_['server']['mult_point']['16'] * G_['pred_diff_ms']:.2f}",
                     f"{prior[m][0] / G_['pred_diff_ms']:.2f} / {prior[m][1] / G_['pred_diff_ms']:.2f}", f"{G_['client']['mult_point']['8']:.2f} / {G_['client']['mult_point']['16']:.2f}", f"{G_['server']['mult_point']['8']:.2f} / {G_['server']['mult_point']['16']:.2f}"])
    return T(["모델", "앞 Job(xfer_load) 클라이언트 chunk 값 b=8 / 16 (ms)", "이 Job 클라이언트 chunk 값 (ms)", "이 Job 서버 로그 값 (ms)", "앞 Job ÷ 식", "이 Job 클라이언트 ÷ 식", "이 Job 서버 ÷ 식"], rows)


def forecast_table():
    sd = ph["sd"]
    pf = ph["epoch_position_effect"]
    rows = [
        ["이벤트 sd (a31, 4k / 32k, ms)", "0.022 / 0.194 (앞 Job 클라이언트 chunk 값 실측, 로그 간격 40)", f"{sd['a31|L4096']['event_sd_within_cell_ms']:.3f} / {sd['a31|L32768']['event_sd_within_cell_ms']:.3f} (서버 로그 값) — 32k가 약 {0.194 / sd['a31|L32768']['event_sd_within_cell_ms']:.1f}배 작음", "예보보다 좋음(검출력 예보는 보수적이었음)"],
        ["이벤트 sd (Nano, 4k / 32k, ms)", "0.017 / 0.044", f"{sd['nano|L4096']['event_sd_within_cell_ms']:.3f} / {sd['nano|L32768']['event_sd_within_cell_ms']:.3f}", "예보보다 작음"],
        ["부팅 사이 sd (a31, ms)", "0.010 (앞 Job 4쌍) → 시뮬레이션은 0.1·0.3 ms 가정", f"{sd['a31|L4096']['boot_to_boot_sd_rms_ms']:.4f} / {sd['a31|L32768']['boot_to_boot_sd_rms_ms']:.4f} (4k / 32k)", "가정(0.1·0.3 ms)보다 두 자릿수 작음. 단 부팅 2개·같은 노드·같은 GPU 쌍·같은 seed"],
        ["에폭 위치 무늬 (a31 32k)", "−0.32 ms / 위치(앞 Job 위치 0/1/2, 단계 순번이 아닌 에폭 안 위치)", f"위치 1 − 위치 0 = {pf['a31|L32768']['mean_pos1_minus_pos0_ms']:.3f} ± {pf['a31|L32768']['se_ms']:.3f} ms (4k는 {pf['a31|L4096']['mean_pos1_minus_pos0_ms']:.3f} ± {pf['a31|L4096']['se_ms']:.3f})", "방향은 같고 크기는 약 3분의 1; b=16·23에서 더 큼(−0.24, −0.20). 5:5 배치로 b 사이 차이에서 빠짐"],
        ["경계에서의 단계 위치", "예보 모형: 두 경계에 같은 크기의 계단(s=1)", "한 경계(15→16, graph 16→24)에만 계단: 증분 1.182, 다른 경계(11→12) 0.002", "s는 예보와 같은 1이지만 경계 사이 분배가 한쪽에 몰림"],
        ["선형(b 비례)·반반·s<0·s>1 참", "각 참에 대한 라벨 확률(§6)", "관측 s = 0.994 [0.958, 1.031]: 경계만 참과 일치", "—"],
        ["러너 시간 (컨테이너 start–end)", f"모형 {d['time_model']['runner_total_min']:.1f}분, 상한 {d['time_model']['hard_cap_min']}분", f"{(sum(c['minutes'] for c in d['completeness'].values())):.1f}분(부팅·gate 합) — 컨테이너 {d['timing']['start_utc'][11:16]}–{d['timing']['end_utc'][11:16]} = 160.4분", "모형보다 8.6% 짧음, 상한의 70%"],
        ["throttle", "공시: 클럭 고정 불가, 기록", "decode GPU는 격자 구간에서 SwPowerCap 0%, prefill GPU는 긴 요청 prefill 구간 94% (§4)", "예보 밖의 구조적 비대칭(길이와 GPU에 따라)"],
        ["불일치", "통합 부팅 쌍별 10–30%(설계안 사전 예상), 분리는 앞 Job에서 9–24/80", f"통합 {mm['pair_sums']['U']['n_diff']}/240 = {pc(mm['pair_sums']['U']['n_diff'] / 240)}, 분리 {mm['pair_sums']['D']['n_diff']}/240 = {pc(mm['pair_sums']['D']['n_diff'] / 240)}", "통합이 예상 하한보다 낮음; 분리가 통합의 2.2배"],
    ]
    return T(["예보에서 가정이었던 값", "예보 값", "실측", "비고"], rows)


def exploit_table():
    rows = []
    for kind, nm in (("U", "통합"), ("D", "분리")):
        t = ph["mismatch_vs_batch_composition"][kind]
        for rep in (1, 2):
            same = sum(v for k, v in t.items() if k.startswith(f"rep{rep}|same_composition=True"))
            same_m = t.get(f"rep{rep}|same_composition=True|mismatch=True", 0)
            diff = sum(v for k, v in t.items() if k.startswith(f"rep{rep}|same_composition=False"))
            diff_m = t.get(f"rep{rep}|same_composition=False|mismatch=True", 0)
            rows.append([nm, f"반복 {rep}", f"{same_m}/{same}", f"{diff_m}/{diff}"])
    return T(["모드", "반복", "두 부팅에서 prefill 묶음 구성이 같은 요청 쌍: 갈린 건수/쌍 수", "묶음 구성이 다른 요청 쌍: 갈린 건수/쌍 수"], rows)


def _ex(m, L, b):
    r = [x["extra"] for x in ph["step_levels"] if x["model"] == m and x["L"] == L and x["b"] == b]
    return sum(r) / len(r)


def step_table():
    rows = []
    lv = {(r["model"], r["boot"], r["b"], r["L"]): r for r in ph["step_levels"]}
    for m, bids in (("a31", ["XGRID_g0", "XGRID_g1"]), ("nano", ["XGRID_d0", "XGRID_d2"])):
        for L in (4096, 32768):
            for bid in bids:
                rows.append([m, f"{L // 1024}k", bid] + [f"{lv[(m, bid, int(b), L)]['extra']:.3f}" for b in BS])
    return T(["모델", "긴 요청", "부팅", *[f"b={b}" for b in BS]], rows)


def sens_note():
    s = ph["throttle_sensitivity"]
    return (f"합류 창에 decode GPU의 SwPowerCap 표본이 하나라도 있던 이벤트의 비율은 a31·Nano 모든 (b, 길이) 셀에서 0이었다. 그래서 '그런 이벤트를 뺀' 재계산은 등록 값과 같다(a31 s={s['a31|uncapped_only']['share']:.3f}, 라벨 {s['a31|uncapped_only']['label']}; "
            f"Nano s={s['nano|uncapped_only']['share']:.3f}, {s['nano|uncapped_only']['label']}).")


CSS = """body{font-family:system-ui,'Noto Sans KR',sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.55;color:#111}table{border-collapse:collapse;margin:10px 0;font-size:12.5px}
td,th{border:1px solid #bbb;padding:3px 7px;vertical-align:top}th{background:#eee}.warn{background:#fff3cd;border:1px solid #e0c36a;padding:8px 12px}.post{background:#eef4ff;border:1px solid #9bb;padding:8px 12px}
h2{border-bottom:2px solid #444;padding-bottom:3px;margin-top:34px}img{max-width:100%;border:1px solid #ccc}code{background:#f4f4f4}"""

doc = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>격자 Job 결과 보고서 (xfer_grid, 2026-12-01)</title><style>{CSS}</style></head><body>
<h1>출력 불일치 대조 + 배경 건수·graph 크기 격자 Job — 결과 보고서 (2026-12-01)</h1>
<p class="warn"><b>결과 감사 전 · 인용 불가.</b> Job <code>pdmux-xfer-grid-e6ccbb4-20261201104622</code> (job-8copkx671nfv, 한 노드 A100-SXM ×2, 이미지 digest 9ef3e14e…), 봉인 하네스(HARNESS_DIGEST c54dd5e2…, plan sha ee827596…)로 회수 raw를 로컬에서 다시 분석했다. 봉인 분석기 출력은 Job 안 예비 분석과 <b>전 필드가 같다</b>(JSON 전체 비교 차이 0). 이 보고서는 등록 결과와 사후 탐색을 절로 나눈다(§6, 사후 값은 파란 바탕).</p>

<h2>0. 등록 라벨과 그 범위</h2>
{T(["등록 라벨", "값", "근거 수치", "범위·읽는 법"], [
["격자 a31 (판정, 서버 로그 값)", "<b>graph 크기 쪽</b>", f"경계 몫 s = {g['a31']['server']['share']['point']:.3f}, 95% 구간 [{g['a31']['server']['share']['lo']:.3f}, {g['a31']['server']['share']['hi']:.3f}]가 [2/3, 4/3] 안, 부팅별 s {g['a31']['server']['share']['by_boot'][0]:.3f} / {g['a31']['server']['share']['by_boot'][1]:.3f}도 구역 안. 총 변화 T = {ci(g['a31']['server']['inc']['total'])}, m(16)−m(8) = {ci(g['a31']['server']['inc']['16-8'])}(0 제외). 클라이언트 chunk 값도 같은 라벨(s = {g['a31']['client']['share']['point']:.3f}).", "VESSL A100-SXM ×2 한 노드, 공개 SGLang 분리 모드 단일 decode 서버, a31(dummy 가중치), 배경 8–23건, 32k−4k 합류 뒤 step 간격 차 ÷ 식 값. <b>구간은 부팅 안 이벤트 재표집이며 부팅 사이 변동을 담지 않는다. '쪽'은 총 변화가 graph 경계에 몰렸다는 뜻이지 원인 귀속이 아니다</b> (§8). 이 라벨은 증가가 graph 경계에 몰렸다는 뜻이며, 두 경계 중 graph 16→24 경계(합류 뒤 배치 16→17) 한 곳에만 몰렸다. 이 설계는 graph 크기·배치 16 초과·패딩 변화를 가르지 못한다. 합류 전후 graph 크기는 로그에 찍히지 않아 캡처 목록으로 추론한 값이다."],
["격자 Nano (기술값)", "가르지 못함 (기술값)", f"s = {g['nano']['server']['share']['point']:.3f}, 구간 [{g['nano']['server']['share']['lo']:.3f}, {g['nano']['server']['share']['hi']:.3f}]가 구역 상한 4/3을 걸침(부팅별 {g['nano']['server']['share']['by_boot'][0]:.3f} / {g['nano']['server']['share']['by_boot'][1]:.3f}). T = {ci(g['nano']['server']['inc']['total'])}", "Nano는 기술값(판정은 a31). 같은 규칙을 적용했을 뿐 판정이 아니다."],
["불일치 (Nano, 앞 16토큰)", "<b>전달 없이도 생김</b>", f"통합 서버 부팅 쌍 합계 {mm['pair_sums']['U']['n_diff']}/240 (≥1건), 분리 모드 {mm['pair_sums']['D']['n_diff']}/240. 비율 차(분리−통합) {mm['ratio_diff_ci']['point'] * 100:.1f}%p [{mm['ratio_diff_ci']['lo'] * 100:.1f}, {mm['ratio_diff_ci']['hi'] * 100:.1f}] (부팅 쌍 3개 재표집)가 0을 제외하므로 <b>'같은 크기'는 붙지 않고</b>, 통합이 0이 아니므로 '분리 모드에서만'도 아니다. 접전 자리 라벨 없음(§3).", "Nano 실가중치, 4k 프롬프트 80개·16건 묶음 동시 전송, 출력 16토큰, 통합·분리 각 3부팅(같은 노드). a31은 이 구간에 없다. 쌍 3개가 부팅을 공유해 독립이 아니다. 분리 40/240은 통합 18/240의 2.2배이지만 두 모드는 GPU(0 대 1)·전력 제한 비율(약 62% 대 76%)·decode 배치 위치·서버 인자가 달라 차이를 전달에 귀속하지 않는다."]])}
<p>등록 라벨 3개 외의 모든 수치는 기술값이다. 서버 로그 값 = decode 서버 로그 step 시각에서 낸 합류 뒤 step 간격(합류 창, 앞뒤 기준선 보간)의 32k−4k 차이고, 이 문서의 '배수'는 그 값을 식 값 <code>k·Δc/BW</code>(a31 {g['a31']['pred_diff_ms']:.2f} ms, Nano {g['nano']['pred_diff_ms']:.2f} ms; <code>analytic_terms.py</code>가 계산, 손계산 아님)로 나눈 것이다.</p>

<h2>0-1. 통제 요인 · 변인 요인 · 달라진 결과 · 진행 가부</h2>
{T(["항목", "내용"], [
["통제 요인", "같은 Job·같은 노드(호스트 job-8copkx671nfv-47jns, 드라이버 580.178.04, GPU UUID 2개 고정), 모델(Nano 실가중치 rev dc0661c8…, a31 dummy 가중치 변형), 서버 인자(bfloat16·flashinfer·radix OFF·piecewise OFF·chunked prefill 끔·max-running 64·mem fraction 0.7·context 66560), 서버 seed 1, 프롬프트 80개(앞 Job S 4k×16 셀과 같은 토큰), 출력 16토큰/긴 요청 128토큰, temperature 0, 로그 인자(decode 로그 간격 1, 밀리초 시각), 배경 스트림(입력 128·출력 4000), 에폭 = 배경 한 벌 + 이벤트 2건(4k 1·32k 1, 에폭마다 순서 뒤집기, 각 길이가 에폭 위치 0·1에 5:5), 부팅 순서는 seed로 섞되 통합·분리 번갈아, cuda graph ON(캡처 목록 1,2,4,8,12,16,24,32,…)."],
["변인 요인", "모드(통합 서버 / 분리 NVLink) · 부팅(모드별 3, 격자는 모델별 2) · 반복(1, 2, 3[logprob]) · 보내는 방식(16건 동시 / 한 건씩) · 배경 건수 b ∈ {8, 11, 12, 15, 16, 23}(합류 뒤 배치 b+1이 쓰는 graph 12 / 16 / 24) · 긴 요청 길이 4k / 32k · 모델(a31 판정, Nano 기술값)."],
["달라진 결과", f"(1) 앞 Job은 b=8·16 두 점만 있어 8→16 증가를 배경 건수와 graph 크기로 가르지 못했다. 이 Job에서 a31의 32k−4k 배수는 b=8 {f3(A31['server']['mult_point']['8'])}, 11 {f3(A31['server']['mult_point']['11'])}, 12 {f3(A31['server']['mult_point']['12'])}, 15 {f3(A31['server']['mult_point']['15'])}로 평평하다가 b=16에서 {f3(A31['server']['mult_point']['16'])}로 뛰고 b=23 {f3(A31['server']['mult_point']['23'])}에서 다시 평평하다. 증분의 {A31['server']['inc']['15->16']['point'] / A31['server']['inc']['total']['point'] * 100:.0f}%가 15→16 한 경계에 있고 11→12 경계(graph 12→16)에는 {A31['server']['inc']['11->12']['point']:.3f}(95% [{A31['server']['inc']['11->12']['lo']:.3f}, {A31['server']['inc']['11->12']['hi']:.3f}])뿐이다. b에 비례하는 증가가 아니다. 이 라벨은 증가가 graph 경계에 몰렸다는 뜻이며, 두 경계 중 graph 16→24 경계(합류 뒤 배치 16→17) 한 곳에만 몰렸다. 이 설계는 graph 크기·배치 16 초과·패딩 변화를 가르지 못한다. (2) Nano는 모양이 같고(15→16 증분 {NANO['server']['inc']['15->16']['point']:.3f}) 그 밖은 안쪽 구간이 약간 내려가(−0.07~−0.15) 경계 몫이 1을 넘는다. (3) 불일치: 통합 서버에서도 18/240(7.5%)이 갈렸고(사전 예상 10–30%보다 낮음), 분리 모드는 40/240(16.7%)으로 통합의 2.2배다. 두 모드는 GPU(0 대 1)·전력 제한 비율(약 62% 대 76%)·decode 배치 위치·서버 인자가 달라 차이를 전달에 귀속하지 않는다. 통합·분리 모두 한 건씩 보낸 출력은 부팅 사이 0/80이다(사후, §6). (4) 서버 로그 값의 흩어짐은 예보(앞 Job 클라이언트 값)보다 작았다(§5).", ],
["진행 가부", "등록 결과(라벨 3개)는 모두 나왔고 8부팅·gate 전부 유효해 <b>결과 감사로 넘길 수 있다</b>. 이 결과만으로 쓸 수 있는 것은 §0의 문장과 §8의 허용 범위까지다: 귀속(graph 크기가 원인인지, 배치 17 이상에서 생기는 다른 경로인지)은 이 설계로 가르지 못한다(§7). 설계안에 적힌 다음 물음은 graph 크기 목록을 바꾼 부팅(합류 뒤 같은 배치에서 graph 크기만 바꿈)이며, 실행 여부는 사용자 결정이다. 불일치의 원인(전달인지 묶음 구성인지)은 이 Job의 등록 라벨이 가르는 범위 밖이고, 후속 측정을 고르는 것도 사용자 결정이다."]])}

<h2>1. 완결성</h2>
<p><b>요약</b>: 계획 8부팅 + gate 2부팅 전부 첫 시도에서 OK({d['run_done']['reboots_used']}회 재부팅, BOOT_INVALID 0, INCOMPLETE 0, void 단계 0, 중단 사유 '{d['run_done']['aborted'] or '없음'}'). gate(통합 대 분리 NVLink, Nano, 10개 프롬프트·최대 64k) {d['gate']['nvlink']['n_equal']}/{d['gate']['nvlink']['n']} 일치(PASS). 모든 부팅에서 건강 확인(세션 사망 패턴 0·prefill HTTP 정상·프로세스 생존)에 이상 0, prefill 서버 생존 전 구간 확인. 시계쌍 오차 최대 {max(abs(c['clock_offset_s'][0]) for c in d['completeness'].values() if c['clock_offset_s']):.2f} s(허용 20 s). 캡처된 cuda graph 목록은 모든 부팅에서 9–24 사이가 정확히 12·16·24. 서버 로그 오류·Traceback·세션 사망 패턴은 모든 로그에서 0.</p>
{comp_table()}
<p>불일치 구간: 부팅당 요청 320건(반복 1·2·3 각 80건 + 한 건씩 80건) 전부 오류 없이 16토큰을 받았다(불일치 요청 오류 {sum(c['mm_errors'] for c in d['completeness'].values())}건, prefill POST 오류 {sum(c['mm_pf_errors'] for c in d['completeness'].values())}건). 분리 모드 logprob 반복에서 첫 토큰 상위 2개의 더미 값((0.0, id 0))을 부팅당 160개, 모두 480개 제거했다(통합 0개).</p>
<h3>격자 셀별 유효 이벤트</h3>
<p>(부팅, b, 길이) 셀 {len(d['grid_cells']['XGRID_g0'])}개 × 4부팅 전부 <b>10건 중 10건 유효, 제외 0</b>(멈춤 필터 적용 건수 0, 배경 사망·오류 0, 서버 로그 창 얇음 0). 배경 전체 멈춤(모든 스트림이 같은 구간에서 0.2 s 넘게 토큰이 없음)은 한 번도 없었다. 합류 창의 cuda graph False 줄 0.</p>
{cell_table()}
<h3>위치 균형 검사 (선택 16)</h3>
<p>모든 부팅에서 두 길이의 평균 에폭 위치가 모든 b에서 정확히 0.5이므로 b 사이 최대 차 0(한계 0.25).</p>
{pos_table()}

<h2>2. 격자 구간 (등록 결과)</h2>
<p>배수 = (32k 이벤트 평균 − 4k 이벤트 평균, 합류 뒤 step 간격) ÷ 식 값. 위 줄 = 서버 로그 값(판정), 아래 줄 = 클라이언트 chunk 값(병기). 두 값의 b별 평균은 최대 {max(abs(A31['server']['mult_point'][b] - A31['client']['mult_point'][b]) for b in BS):.3f}(a31), {max(abs(NANO['server']['mult_point'][b] - NANO['client']['mult_point'][b]) for b in BS):.3f}(Nano) 배수 안에서 같다.</p>
<h3>a31 (판정)</h3>{mult_table('a31')}{inc_table('a31')}
<h3>Nano (기술값)</h3>{mult_table('nano')}{inc_table('nano')}
<h3>경계 몫 s와 라벨이 거친 규칙 단계</h3>{share_table()}
<p>a31: ① 온전한 부팅 2개 ✓ → ② m(16)−m(8) 구간 {ci(A31['server']['inc']['16-8'])}이 0을 제외해 '재현 안 됨' 아님 → ③ T {ci(A31['server']['inc']['total'])}가 양수이고 0 제외 → ④ 위치 균형 통과(차 0) → ⑤ s 구간 [{A31['server']['share']['lo']:.3f}, {A31['server']['share']['hi']:.3f}]이 [2/3, 4/3] 안이고 두 부팅의 s도 그 안(T≤0 재표집 0) → <b>graph 크기 쪽</b>. Nano: ①–④ 통과, ⑤에서 구간 상한 {NANO['server']['share']['hi']:.3f} &gt; 4/3(1.333)이라 어느 구역에도 들지 않아 가르지 못함(기술값). 구간 안쪽 값이 구역 [2/3, 4/3] 안에 있는 하한 {NANO['server']['share']['lo']:.3f}과 점값 {NANO['server']['share']['point']:.3f}은 구역 안이다.</p>
<p><img src="figures/a_multiple_by_b.png" alt="배수 b별"><br><b>그림 (a)</b>: 점 두 색 = 두 부팅의 서버 로그 값, 검은 선 = 평균, 점선 = 클라이언트 값. 볼 것: 11→12 경계(첫 점선)에서는 변화가 없고 15→16 경계(둘째 점선)에서 한 번에 뛰며, 같은 graph 구간 안은 평평하다.</p>
<p><img src="figures/b_boundary_share.png" alt="경계 몫"><br><b>그림 (b)</b>: 이벤트 재표집 2000회의 s 분포와 구역(파랑 = 배경 건수 쪽, 주황 = graph 크기 쪽). 볼 것: a31 분포 전체가 주황 구역 안, Nano는 오른쪽 꼬리가 4/3를 넘는다.</p>
<p><b>기술값(감사 재계산)</b>: 기준선 정의(앞 기준선만, 앞뒤 평균, 창 길이 등)를 바꾸면 s 점값이 0.92–0.99로 움직이지만 구역 판정은 바뀌지 않는다.</p>
<h3>앞 Job과의 관계</h3>
<p>앞 Job은 b=8·16 두 점에서 증가를 봤고, 크기 비교는 금지다(로그 간격·노드가 달라 정량 비교 문장을 쓰지 않는다; 등록 금지 문장 1).</p>

<h2>3. 불일치 구간 (등록 결과)</h2>
{pairs_table()}
<p>통합 서버 부팅 쌍 합계 {mm['pair_sums']['U']['n_diff']}/240, 분리 모드 {mm['pair_sums']['D']['n_diff']}/240. 비율 차(분리−통합) {mm['ratio_diff_ci']['point'] * 100:.1f}%p, 95% 구간 [{mm['ratio_diff_ci']['lo'] * 100:.1f}, {mm['ratio_diff_ci']['hi'] * 100:.1f}]%p(부팅 쌍 3개 단위 재표집; 쌍이 부팅을 공유해 독립이 아님). 라벨: 통합 ≥1건 → <b>전달 없이도 생김</b>; 같은 크기 아님(구간이 0 제외, 점 차이 {abs(mm['ratio_diff_ci']['point']) * 100:.1f}%p ≥ 12/240 = 5.0%p); 분리 모드에서만 아님(통합 {mm['pair_sums']['U']['n_diff']}건).</p>
<h3>처음 갈린 위치와 토큰 쌍</h3>{pos_hist_table()}{tok_table()}
<p>위치 0(첫 토큰, prefill이 내는 토큰)에서 갈린 건은 통합 {mm['modes']['U']['pos0']}건, 분리 {mm['modes']['D']['pos0']}건(반복 1, 세 쌍 합). 위치 13–15에 통합 {sum(1 for p in mm['modes']['U']['first_diff_positions'] if p >= 13)}건(전체 {len(mm['modes']['U']['first_diff_positions'])}건), 분리 {sum(1 for p in mm['modes']['D']['first_diff_positions'] if p >= 13)}건(전체 {len(mm['modes']['D']['first_diff_positions'])}건)이 몰려 있다. 앞 Job에서 가장 많던 쌍 1317 ↔ 1455가 이 Job에서도 가장 많다(분리 32건, 통합 12건).</p>
<h3>접전 자리 규칙 (logprob 반복, 위치 ≥1만)</h3>{cc_table()}
<p>접전 자리 라벨은 붙지 않는다(비율 22.7% / 20.0% &lt; 90%). 하위 50% 밖에서 갈린 건은 두 모드 모두 0건(기술값; 등록 규칙상 라벨 입력 아님).</p>
<p><img src="figures/c_mismatch.png" alt="불일치"><br><b>그림 (c)</b>: 왼쪽 = 부팅 쌍별 갈린 건수(파랑 통합, 주황 분리), 가운데 = 처음 갈린 위치(통합·분리), 오른쪽 = 같은 부팅 안 동시 전송 대 한 건씩 갈린 건수. 볼 것: 분리가 통합보다 쌍마다 높고, 대부분 위치 13–15에서 갈리며, 한 건씩과 동시 전송 사이에도 두 모드 모두 갈린다.</p>

<h2>4. 기판 공변량 (등록 기록)</h2>
<p>이 Job은 클럭·전력 제한을 고정할 수 없다. 컨테이너 샘플러(<code>meta/clk.csv</code>, GPU당 {sub['whole_job']['0']['n']} 표본)로 구간마다 기록했다. fetch가 낸 'throttle active' 경고의 실체: 활성이었던 사유는 <b>SwPowerCap(0x4) 하나뿐</b>이고 HwSlowdown·열 제한 비트는 한 번도 켜지지 않았다. 전 Job 표본 중 GPU 0(prefill GPU)은 {pc(sub['whole_job']['0']['cap_frac'])}, GPU 1(decode GPU·통합 서버 GPU)은 {pc(sub['whole_job']['1']['cap_frac'])}이다. 최고 온도 {sub['whole_job']['0']['temp_max']}/{sub['whole_job']['1']['temp_max']} °C.</p>
<h3>b별 (격자 단계 전체, 두 부팅 평균)</h3>{sub_phase_table()}
<p><b>decode GPU(GPU 1)는 모든 b 단계에서 SwPowerCap 0%, SM 클럭 1410 MHz 고정</b>이다. 서버 로그 값은 decode GPU의 step 간격이므로 격자 라벨 입력은 throttle에 노출되지 않았다. prefill GPU(GPU 0)는 단계 평균 10–13%가 SwPowerCap이고 b가 클수록 약간 낮다(12.9% → 10.6%, a31).</p>
<h3>길이별 (긴 요청 송신 → 합류 첫 토큰, prefill GPU) — 한쪽 묶음에 치우침</h3>{sub_len_table()}
<p><b>치우침이 있다</b>: prefill GPU의 SwPowerCap 표본 비율이 32k 긴 요청에서 약 93–96%, 4k에서 a31 47–59%, Nano 6–20%다(b에 따라 거의 변하지 않음). 32k prefill이 전력 한계에 걸려 prefill GPU 클럭이 1350–1364 MHz로 내려갔다. 이 값은 prefill·전달 구간의 값이고 등록 라벨 입력(decode step 간격)이 아니다.</p>
<h3>합류 창 (decode GPU)</h3>{sub_dec_len_table()}
<h3>불일치 구간 (통합 서버는 GPU 1, 분리 모드의 prefill은 GPU 0)</h3>{mmsec_table()}
<p>불일치 구간에서 통합 서버(GPU 1)는 구간의 약 76%가 SwPowerCap(평균 1375 MHz), 분리 모드의 prefill GPU(GPU 0)는 약 60–63%(1389 MHz), 분리 모드 decode GPU는 0%였다. 두 모드는 서로 다른 물리 GPU에서 다른 클럭 조건으로 돌았다. {sens_note()}</p>
<p><img src="figures/d_throttle_by_b.png" alt="throttle b별"><br><b>그림 (d)</b>: 왼쪽 = 긴 요청 prefill 구간의 prefill GPU 전력 제한 비율(길이별), 오른쪽 = b 단계 전체의 GPU별 비율. 볼 것: 길이 사이 큰 차이와 b 사이 작은 차이, decode GPU의 0.</p>

<h2>5. 예보 대 실측</h2>
{forecast_table()}
<p>(실행 전 공시 수치와 비교: 이 Job의 관측 s = 0.994는 예보 표의 '경계만(s=1)' 참에 해당하고, 예보는 그 참에서 효과 절반·흩어짐 2배 같은 어려운 조건에서도 129–200/200을 맞는 라벨로 보았다. 실측 흩어짐이 예보보다 작아 이 Job은 가장 쉬운 조건에 가까웠다.)</p>
<h3>시간</h3>
<p>컨테이너 {d['timing']['start_utc']} – {d['timing']['end_utc']} (160.4분), Job 전체(스케줄링·설치 포함) 10:46:43Z–13:45:14Z(178.5분), 비용 하한 container_hours 2.673. 러너 모형 {d['time_model']['runner_total_min']:.1f}분 대비 부팅·gate 합 {sum(c['minutes'] for c in d['completeness'].values()):.1f}분. 부팅별 실측 대 모형(분): 격자 Nano {d['completeness']['XGRID_d0']['minutes']:.1f}/{d['time_model']['per_boot_min']['XGRID_d0']:.1f}, a31 {d['completeness']['XGRID_g0']['minutes']:.1f}/{d['time_model']['per_boot_min']['XGRID_g0']:.1f}, 통합 {d['completeness']['XGRID_u0']['minutes']:.1f}/{d['time_model']['per_boot_min']['XGRID_u0']:.1f}, gate {d['completeness']['XGRID_gate_unified']['minutes'] + d['completeness']['XGRID_gate_nvlink']['minutes']:.1f}/{d['time_model']['gate_min']:.1f}. 상한 {d['time_model']['hard_cap_min']}분에는 닿지 않았다.</p>
<h3>실측 sd와 에폭 위치 무늬</h3>{sd_table()}{posfx_table()}

<h2>6. 사후 탐색 (등록 결과가 아님 · 결과를 본 뒤 한 계산)</h2>
<div class="post">
<p><b>이 절의 모든 값은 사후 탐색이다.</b> 등록 규칙·라벨 입력이 아니며 라벨을 바꾸지 않는다. 결과 감사가 따로 확인해야 한다.</p>
<h3>6-1. 불일치와 prefill 묶음 구성</h3>
<p>요청이 같은 forward에 들어간 묶음 구성(서버 로그의 Req Time Stats에서 복원)이 두 부팅에서 같은 요청 쌍과 다른 요청 쌍으로 나눠 갈린 건수를 셌다. 반복 1에서 갈린 모든 쌍(통합 18, 분리 40)은 묶음 구성이 서로 다른 쌍이었다. (960쌍 중 949쌍이 구성이 달라 정보가 없음.) 묶음 구성이 같은 쌍은 통합·분리 합쳐 반복 1·2에서 {sum(v for k, v in ph['mismatch_vs_batch_composition']['U'].items() if 'same_composition=True' in k) + sum(v for k, v in ph['mismatch_vs_batch_composition']['D'].items() if 'same_composition=True' in k)}쌍뿐이라(전체 960쌍 중) 같은 구성에서 갈리지 않는다고 말하기에는 표본이 너무 적다.</p>
{exploit_table()}
<p>또한 <b>한 건씩 보낸 80건(반복 '한 건씩')의 출력은 부팅 사이(통합 3쌍, 분리 3쌍) 모두 0/80</b>이었다: {', '.join(f"{a[0][-2:]}+{a[1][-2:]} {a[2]}/{a[3]}" for k in ('U', 'D') for a in ph['serial_across_boots'][k])}. 반면 같은 부팅 안 동시(반복 1) 대 한 건씩은 두 모드 모두 갈렸다(통합 {sum(v[0] for v in mm['modes']['U']['concurrent_vs_serial'].values())}/240, 분리 {sum(v[0] for v in mm['modes']['D']['concurrent_vs_serial'].values())}/240). 이 사실은 불일치가 동시 전송(묶음 구성·시점)에 따라 달라지는 출력에서 나온다는 것까지만 보여 주며, 전달이 정확하다/깨진다는 문장의 근거가 아니다(§8).</p>
<p><b>사후·기술값(감사 재계수 일치)</b>: (가) 한 건씩 보낸 80건의 출력은 분리 모드와 통합 서버 사이에서도 같았다: 통합 3부팅 × 분리 3부팅 9쌍 모두 0/80(80/80 같음). (나) 같은 부팅 안 반복 1 대 2는 통합 {sum(v[0] for v in mm['modes']['U']['within_rep1_rep2'].values())}/240, 분리 {sum(v[0] for v in mm['modes']['D']['within_rep1_rep2'].values())}/240이다. 분리 모드의 추가 불일치는 동시 전송 조건에서만 관측됐다.</p>
<h3>6-2. 접전 자리 백분위</h3>
<p>처음 갈린 자리(위치 ≥1)의 1위·2위 로그확률 차를 그 부팅 분포에서의 백분위로 보면 분리 44건은 {mm['modes']['D']['pct_summary']['min']:.3f}–{mm['modes']['D']['pct_summary']['max']:.3f}(중앙값 {mm['modes']['D']['pct_summary']['median']:.3f}), 통합 10건은 {mm['modes']['U']['pct_summary']['min']:.3f}–{mm['modes']['U']['pct_summary']['max']:.3f}이다. 등록 선(5%)을 넘은 것이 대부분이지만 전부 하위 8.2% 안이다. 등록 규칙(5% 안 비율 ≥90%)에는 미달이므로 접전 자리 라벨은 없다. 이 읽기는 선을 정한 뒤 값을 본 해석이다.</p>
<h3>6-3. throttle 민감도 · step 수준</h3>
<p>{sens_note()}</p>
<p>(비인용) 같은 (부팅, b, 길이)의 이벤트 평균 'extra'(합류 구간 step − 기준선, ms). 절대 수준은 인용하지 않는다(해상도 1 ms·로그 쓰기 시간 포함). 등록 문장으로 쓸 수 있는 것은 길이 차(32k−4k)와 식 값 배수다.</p>
{step_table()}
<p>이 표에서 읽히는 사후 관찰: 4k 긴 요청의 extra(a31 {', '.join(f"b={b}: {_ex('a31', 4096, int(b)):.2f}" for b in BS)} ms; Nano {', '.join(f"b={b}: {_ex('nano', 4096, int(b)):.2f}" for b in BS)} ms)는 b=8·12·16에서 올라간다. 캡처 목록(…, 8, 12, 16, 24)으로 추론하면 합류 전 배치 b와 합류 뒤 배치 b+1이 쓰는 graph 크기가 b=8(8→12)·12(12→16)·16(16→24)에서 달라지고 b=11·15·23에서는 같다(graph 크기는 로그에 찍히지 않아 추론이다). 그 패딩 변화의 몫은 4k와 32k에 모두 들어가 32k−4k 차에서는 빠진다. 반대로 32k−4k 차 자체는 b≤15(graph 12·16)에서 a31 약 2.1 ms, b≥16(graph 24)에서 약 4.2 ms로 수준이 갈린다(서버 로그 값 평균: {', '.join(f"b={b}: {g['a31']['server']['mult_point'][b] * g['a31']['pred_diff_ms']:.2f}" for b in BS)} ms). 이 관찰은 등록 라벨과 같은 값을 길이별로 풀어 본 것이고 새 규칙이나 원인 주장이 아니다.</p>
<p>decode GPU의 단계별 SM 클럭은 모든 b에서 1410 MHz로 같아, b 사이 step 기준선 차이를 클럭 차이로 설명할 근거는 이 기록에 없다.</p>
</div>

<h2>7. 결과 감사가 볼 약점 (스스로 꼽음)</h2>
<ol>
<li><b>부팅 2개의 구간.</b> 격자 구간은 부팅 안 이벤트 재표집이라 부팅 사이 변동을 담지 않는다. 실측 부팅 사이 차이는 매우 작았지만(셀 평균 차 ÷√2 RMS 0.002 ms 안팎) 두 부팅이 같은 노드·같은 GPU 쌍·같은 서버 seed·같은 프롬프트로 시간만 달리해 돌았다. 다른 노드나 GPU 쌍에서의 변동은 이 Job이 모른다.</li>
<li><b>라벨 '쪽'과 귀속.</b> 증가가 15→16 한 경계에 몰렸고 11→12 경계(graph 12→16)에는 없다. '경계 몫이 구역 [2/3, 4/3] 안'이라는 등록 라벨은 이 비대칭(두 경계 사이 분배 99.8% 대 0.2%)을 담지 않는다. b=15→16은 합류 뒤 배치 16→17로 graph 16→24이기도 하고 배치가 16을 넘는 지점이다. 이 설계는 graph 크기와 '배치 16 초과'를 가르지 못한다.</li>
<li><b>Nano 기술값의 구역 걸침.</b> s 구간 상한 1.355가 4/3를 넘는 것은 안쪽 구간의 감소(−0.07~−0.15)로 경계 변화가 총 변화보다 커진 데서 나온다. 구간·구역 선 근처의 값이라 재표집 시드에 민감할 수 있다(구간 하한 1.199).</li>
<li><b>서버 로그 값의 해상도·오버헤드.</b> 로그 시각 1 ms, 합류 창 약 128 step 평균으로 읽는다. 로그 간격 1의 오버헤드는 미측정이고 앞 Job(간격 40)과 서버 인자가 다르다. 절대 step 수준은 인용 금지.</li>
<li><b>위치 무늬.</b> 32k 값에 에폭 위치 1이 0보다 평균 {abs(ph['epoch_position_effect']['a31|L32768']['mean_pos1_minus_pos0_ms']):.2f} ms 낮은 무늬가 있다(b=16·23에서 더 큼). 5:5 배치로 b 사이 차이에서는 상쇄되지만 위치 0·1 두 값만 있어 앞 Job의 위치 2 이상 무늬는 이 Job으로 확인하지 못했다.</li>
<li><b>throttle의 비대칭.</b> decode GPU는 격자 구간에서 제한이 없었지만 prefill GPU는 32k 긴 요청 구간에서 약 94%가 SwPowerCap이다. 합류 창에는 걸치지 않았지만(decode GPU 0%) prefill·전달 시간에는 영향을 줄 수 있다(이 Job의 라벨 입력이 아님). 불일치 구간에서는 통합 서버(GPU 1, 76%)와 분리 prefill(GPU 0, 60–63%)이 서로 다른 GPU·클럭에서 돌았다. 두 모드의 불일치율 차이가 이 조건 차이와 교락될 수 있다.</li>
<li><b>불일치 비율 차 구간.</b> 부팅 쌍 3개가 부팅을 공유하고 재표집 단위가 3이라 구간이 거칠다. '같은 크기'를 붙이지 않은 판단은 점 차이 임계(12/240) 규칙 선택(선택 4)에도 걸려 있다. 점 차이 9.2%p는 임계를 넘었고 구간 하한(7.5%p)도 넘는다.</li>
<li><b>통합 서버 1개 대 분리 서버 2개.</b> 호스트 CPU 조건과 서버 인자(통합만 <code>--max-running-requests 64</code> 별도, prefill만 <code>--enable-metrics</code>)가 다르다. 통합 서버는 decode GPU(GPU 1)에 올렸다.</li>
<li><b>a31은 dummy 가중치.</b> 격자 a31 값은 시간 값이고 출력 값과 무관하지만, 가중치가 dummy여서 활성값 통계(예: 어텐션 분포)가 실제 모델과 다를 수 있다.</li>
<li><b>사후 탐색(§6)의 해석.</b> 묶음 구성이 다른 쌍에서만 갈린 것과 한 건씩 0/80은 표본·설계(구성이 같은 쌍 11개)로 원인을 가르지 못한다. 접전 백분위 읽기는 선을 정한 뒤의 해석이다.</li>
<li><b>설계 선택 하나.</b> 경계 몫 구역 [2/3, 4/3]과 [−1/3, 1/3]은 메인 세션 결정 뒤에 등록한 규칙이다. 구역 안이면 어떤 경계 분배도 같은 라벨이다.</li>
</ol>

<h2>8. 인용 금지 문장과 실행 전 공시 (사전등록 rev1에서 그대로)</h2>
{DISCLOSURE}
{FORBID}

<h2>9. cost model 기여 <span style="color:#a00">(감사 전 · 인용 불가)</span></h2>
<p>COSTMODEL.md의 어느 칸에 무엇을 더할 수 있는지만 적는다. 결과 감사 전이라 정본에 올리지 않고 인용하지 않는다.</p>
{T(["칸", "더할 수 있는 것(감사 뒤에만)", "더하면 안 되는 것"], [
["CM-1 decode step 시간 T_dec(bs, ctx) — 식 대조(부하 중 전달 Job의 '식 대조 표')", "a31·Nano의 '32k−4k 합류 뒤 step 간격 차 ÷ 식 값' 배수를 b=8·11·12·15·16·23 여섯 점에서(서버 로그 값, 클라이언트 값 병기), b=8–15 평평, 15→16에서 한 번(약 +1.18(a31)·+1.39(Nano) 배수), 16–23 거의 평평(a31 +0.06)이라는 모양. 이 라벨은 증가가 graph 경계에 몰렸다는 뜻이며, 두 경계 중 graph 16→24 경계(합류 뒤 배치 16→17) 한 곳에만 몰렸다. 이 설계는 graph 크기·배치 16 초과·패딩 변화를 가르지 못한다. 값은 이 노드·이 조건의 기술값이다. 앞 Job은 b=8·16 두 점이었다.", "'식에 항을 더한다'·'b 의존 항이 필요하다'·graph 크기나 배치 크기가 원인이라는 귀속, 모델 간 절대 크기 비교, 앞 Job 수치와의 정량 비교, step 절대 수준."],
["CM-4 동거 간섭 / (확장) GPU 사이 전달 비용 장부", "decode GPU의 SwPowerCap 0%·prefill GPU는 32k 긴 요청 구간에서 약 94%라는 기판 기록(이 노드 한정). 전달 시간·간섭의 크기 칸은 이 Job이 채우지 않는다.", "전력 제한이 격자 값에 영향을 줬거나 주지 않았다는 인과 문장."],
["엔진 상태(비용 항 아님)", "통합 서버·분리 모드의 앞 16토큰 불일치 건수 표(통합 18/240, 분리 40/240, 한 건씩 보낸 출력은 부팅 사이 0/80 [사후])는 비용 항이 아니라 엔진 정보다.", "'state 전달이 정확하다/깨진다', 불일치율의 정량 모형."]])}
<p>채우는 COSTMODEL 칸: CM-1(식 대조) — 지정은 main promote 몫. 이 Job이 채우지 않는 칸: CM-4 크기, CM-5, CM-6.</p>
<hr><p>생성: <code>analysis_2026-12-01/xg_report_data.py</code> → <code>REPORT_DATA.json</code>, <code>make_figures.py</code> → <code>figures/</code>, <code>render_report.py</code> → 이 문서. 봉인 분석기 출력 <code>analysis_2026-12-01/ANALYSIS_LOCAL.json</code>(Job 안 예비 분석과 전 필드 동일). raw는 <code>results/xfer_grid_runs/{d['run']}/raw</code>(git 밖 규약).</p>
</body></html>
"""
open(os.path.join(XG, "ANALYSIS_XFER_GRID_2026-12-01.html"), "w").write(doc)
print("written", len(doc))
