"""Renders ../ANALYSIS_XFER_LOAD_2026-11-23.html (2026-11-23, result-analyst).
Inputs (all in this directory):
  ANALYSIS_REGISTERED_LOCAL.json        sealed analyzer xl_analyze.py run locally on the fetched raw (== Job ANALYSIS_PRELIM.json)
  AUX_R_EVENTS_outside_seal.json        xl_aux_events.py   (outside the seal: per-event dump through the sealed functions)
  AUX_BG_STALLS_outside_seal.json       xl_aux_stalls.py   (outside the seal: all-stream background stalls)
  AUX_CLK_BY_BOOT_outside_seal.json     xl_aux_clk.py      (outside the seal: GPU clock reasons per boot)
  AUX_TCP_MDE_outside_seal.json         xl_aux_tcp_mde.py  (outside the seal: where the a31 TCP MDE came from)
Registered model predictions: xl_spec.s_expect_x / join values from the analyzer output (analytic_terms.py through xl_spec)."""
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import xl_spec as L  # noqa: E402

A = json.loads((here / "ANALYSIS_REGISTERED_LOCAL.json").read_text())
EV = json.loads((here / "AUX_R_EVENTS_outside_seal.json").read_text())
STALL = json.loads((here / "AUX_BG_STALLS_outside_seal.json").read_text())
CLK = json.loads((here / "AUX_CLK_BY_BOOT_outside_seal.json").read_text())
TMDE = json.loads((here / "AUX_TCP_MDE_outside_seal.json").read_text())
JOB = "pdmux-xfer-load-8469aca-20261122185634"


def f(x, d=3, pct=False):
    if x is None:
        return "—"
    if pct:
        return f"{100 * x:.{d}f}%"
    return f"{x:,.{d}f}"


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table class='{cls}'><tr>{h}</tr>{b}</table>"


def short(bid):
    return bid.replace("XLOAD_", "")


# ---------------------------------------------------------------- R table
r_rows = []
for pth in ("nvlink", "tcp"):
    for L_ in (32768, 4096):
        for b in (16, 8):
            for m in ("nano", "a31"):
                c = A["R"].get(f"{m}|{pth}|b{b}|L{L_}")
                if not c:
                    continue
                lf, lt = c["transfer_loss_fraction"], c["transfer_loss_fraction_end_at_tc"]
                judging = (L_ == 32768 and b == 16)
                by = " / ".join(f(v["loss_fraction_mean"], 2, True) + f" (n={v['n']})" for v in c["loss_fraction_by_boot"].values())
                xf = " / ".join(f(v["median_ms"], 1) for v in c["xfer"].values())
                vb = " / ".join(f(v["vs_b0"], 2) for v in c["xfer"].values())
                r_rows.append([("<b>" if judging else "") + f"{m} · {pth} · {L_ // 1024}k · b={b}" + (" (판정 셀)</b>" if judging else ""),
                               lf["n_events"], f(lf["point"], 2, True), f"[{f(lf['lo'], 2, True)}, {f(lf['hi'], 2, True)}]", by,
                               f(c["mde_loss_fraction"], 2, True), f"{c['placebo_n']} / {c['placebo_join_n']}",
                               f(lt["point"], 2, True) + f" [{f(lt['lo'], 1, True)}, {f(lt['hi'], 1, True)}]", f(c["window_past_tc_ms_median"], 1),
                               f(c["transfer_loss_ms"]["point"], 2), xf, vb, f(c["arrival_max_gap_ms_median"], 0), c["token_mismatch_events"]])

# ---------------------------------------------------------------- JOIN table
j_rows = []
for m in ("nano", "a31"):
    for pth in ("nvlink", "tcp"):
        for b in (8, 16):
            c = A["JOIN_CHECK"].get(f"{m}|{pth}|b{b}")
            if not c:
                continue
            d = c["measured_diff_ms"]
            pr = c["predicted"]["diff_ms"]
            j_rows.append([f"{m} · {pth} · b={b}", f"{d['n_boots']} ({d['n_events_big']} / {d['n_events_small']})",
                           f"{f(d['point'], 3)} [{f(d['lo'], 3)}, {f(d['hi'], 3)}]", f(c["measured_diff_rel"]["point"], 2, True),
                           f(pr, 3), f"{f(c['residual_ms'], 3)} [{f(c['residual_ms_lo'], 3)}, {f(c['residual_ms_hi'], 3)}]",
                           f(d["point"] / pr, 2) if d["point"] is not None else "—",
                           f(c["per_length"]["small"]["extra_ms"]["point"], 2), f(c["per_length"]["big"]["extra_ms"]["point"], 2),
                           f(c["predicted"]["extra_ms_small"], 3) + " / " + f(c["predicted"]["extra_ms_big"], 3)])

# ---------------------------------------------------------------- S tables
s_rows = []
for L_, n in ((4096, 16), (4096, 4), (4096, 1), (32768, 16), (32768, 8), (32768, 4), (32768, 1)):
    for pth in ("nvlink", "tcp"):
        for m in ("nano", "a31"):
            c = A["S"].get(f"{m}|{pth}|L{L_}|n{n}")
            if not c:
                continue
            bs = c["boots"]
            rb = " / ".join(f(v["ratio"], 4) for v in bs.values())
            src = " / ".join(",".join(f"{k} {v2}" for k, v2 in v["x_rep_sources"].items()) or "없음" for v in bs.values())
            p1 = " / ".join(f(v["p1_s"] * 1e3 if v["p1_s"] else None, 1) for v in bs.values())
            ci = c["rep_ratio_ci"]
            crit = (L_, n) == tuple(L.S_CRIT_CELL)
            s_rows.append([("<b>" if crit else "") + f"{m} · {pth} · {L_ // 1024}k · n={n}" + (" (등록 셀)</b>" if crit else ""),
                           f(c["ratio_mean_over_boots"], 4), rb, f"[{f(ci['lo'], 4)}, {f(ci['hi'], 4)}] (rep {ci['n_events']})",
                           f(c["ratio_lo_mean_over_boots"], 4) + " – " + f(c["ratio_hi_mean_over_boots"], 4),
                           f(c["x_mean_over_boots_s"] * 1e3 if c["x_mean_over_boots_s"] is not None else None, 1), p1, src,
                           f(c["engine_metric_as_is_ratio_mean_over_boots"], 3), {True: "예", False: "아니오", None: "—"}[c["boot_disagree"]]])

# registered model predictions (xl_spec.s_expect_x) vs measured
pred_rows = []
for (L_, n) in ((4096, 16), (32768, 8)):
    for pth in ("tcp", "nvlink"):
        for m in ("nano", "a31"):
            e = L.s_expect_x(m, pth, L_, n)
            c = A["S"].get(f"{m}|{pth}|L{L_}|n{n}") or {}
            meas = c.get("ratio_mean_over_boots")
            nb = sum(1 for v in (c.get("boots") or {}).values() if v["ratio"] is not None)
            pred_rows.append([f"S X̄÷P1 {m} · {pth} · {L_ // 1024}k · n={n}", f(e["ratio"], 4), f(meas, 4) + (f" (부팅 {nb})" if nb != 2 else ""),
                              f(100 * (meas / e["ratio"] - 1), 1) if meas is not None else "—"])
for m in ("nano", "a31"):
    for pth in ("nvlink", "tcp"):
        for b in (8, 16):
            c = A["JOIN_CHECK"].get(f"{m}|{pth}|b{b}")
            d = c["measured_diff_ms"]
            pred_rows.append([f"합류 32k−4k step 증가 {m} · {pth} · b={b} (ms)", f(c["predicted"]["diff_ms"], 3),
                              f"{f(d['point'], 3)} [{f(d['lo'], 3)}, {f(d['hi'], 3)}]" + (" (부팅 1)" if d["n_boots"] < 2 else ""),
                              f(100 * (d["point"] / c["predicted"]["diff_ms"] - 1), 0)])

# ---------------------------------------------------------------- token check
tc = A["token_check"]
pair_rows = []
for pair, cells in tc["full_output_by_boot_pair_and_cell"].items():
    a, b_ = pair.split("|")
    def cnt(k):
        v = cells.get(k)
        return f"{v['prefix16_mismatch']} / {v['late_only_mismatch']} / {v['compared']}" if v else "—"
    def idx(k):
        v = cells.get(k)
        return ", ".join(str(i) for i in v["first_diff_index"]) if v and v["first_diff_index"] else ""
    pair_rows.append([f"{short(a)} ↔ {short(b_)}", cnt("R|b16|L32768"), cnt("R|b8|L32768"), cnt("R|b16|L4096") + (f" <span class='sm'>[{idx('R|b16|L4096')}]</span>" if idx('R|b16|L4096') else ""),
                      cnt("R|b8|L4096") + (f" <span class='sm'>[{idx('R|b8|L4096')}]</span>" if idx('R|b8|L4096') else ""), cnt("R|b0|L4096") + " · " + cnt("R|b0|L32768")])
r_groups = [g for g in tc["mismatch_groups"] if g["kind"] == "R"]
rg_rows = []
for g in r_groups:
    toks = sorted({tuple(sorted(t)) for t in g["first_diff_tokens"].values() if t})
    rg_rows.append([f"b={g['key'][0]}, {g['key'][1] // 1024}k, k={g['key'][2]}", ", ".join(f"{short(k)}: {v[:8]}" for k, v in g["boots"].items()),
                    ", ".join(sorted({str(v) for v in g["first_diff_index"].values() if v is not None})), ", ".join(str(t) for t in toks)])

std = A["S_token_descriptive"]
sp_rows = []
for m in ("nano", "a31"):
    for pair, cells in std[m]["pairs"].items():
        a, b_ = pair.split("|")
        pa, pb = std[m]["boot_meta"][a]["path"], std[m]["boot_meta"][b_]["path"]
        kind = "같은 경로, 다른 블록" if pa == pb else "NVLink ↔ TCP"
        def sc(k):
            v = cells.get(k)
            return f"{v['prefix16_mismatch']} / {v['compared']}" if v else "—"
        v16 = cells.get("S|L4096|n16")
        sp_rows.append([m, f"{short(a)} ↔ {short(b_)}", kind, sc("S|L4096|n16"), sc("S|L4096|n4"), sc("S|L4096|n1"), sc("S|L32768|n16") if m == "nano" else sc("S|L32768|n8"),
                        ", ".join(str(i) for i in v16["first_diff_index"]) if v16 and v16["first_diff_index"] else "없음"])
tok_pairs = {}
for g in std["nano"]["groups"]:
    for t in g["first_diff_tokens"].values():
        if t:
            k = tuple(sorted(t))
            tok_pairs[k] = tok_pairs.get(k, 0) + 1
tp_total = sum(tok_pairs.values())
tp_top = sorted(tok_pairs.items(), key=lambda kv: -kv[1])[:5]
n_groups_16 = sum(1 for g in std["nano"]["groups"] if g["key"][:2] == [4096, 16])
n_groups_4 = sum(1 for g in std["nano"]["groups"] if g["key"][:2] == [4096, 4])

# ---------------------------------------------------------------- substrate
clk_rows = []
for k, v in CLK["boots"].items():
    g0, g1 = v["gpu0"], v["gpu1"]
    clk_rows.append([short(k.replace(".attempt0", "")), g0["n"], f(g0["frac_swpowercap"], 1, True), f(g0["busy_sm_mhz_mean"], 0), f(g0["max_power_w"], 0),
                     f(g1["frac_any_non_idle_reason"], 1, True), f(g1["busy_sm_mhz_mean"], 0)])
stall_rows = []
for s in STALL:
    hits = [f"{x['L'] // 1024}k k={x['k']}" + (" (합류 창 안)" if x["stall_in_join_window"] else " (멈춤 시작 뒤 12 s 안에 송신)") for x in s["events_in_epoch"]
            if x["stall_in_join_window"] or 0 < x["t_send_minus_stall_start_s"] < 12]
    stall_rows.append([short(s["boot"]), s["b"], s["epoch"], f(s["stall_s"], 2), ", ".join(hits) or "뒤 12 s 안에 보낸 이벤트 없음"])

# boot table
rd = json.loads((here.parent.parent / "xfer_load_runs" / JOB / "RUN_DONE.json").read_text())
gate = json.loads((here.parent.parent / "xfer_load_runs" / JOB / "gate.json").read_text())
boot_rows = []
for bb in rd["boots"]:
    at = bb["attempts"]
    ev = EV.get(bb["boot_id"], {}).get("events", [])
    boot_rows.append([short(bb["boot_id"]), len(at) - 1, at[-1]["status"], at[-1]["n_done"], len(at[-1]["void_steps"]), len(ev),
                      sum(1 for r in ev if r["error"]), sum(1 for r in ev if r["token_mismatch"]),
                      sum(1 for r in ev if r["b"] > 0 and r["transfer_loss_ms"] is not None)])

rl = A["labels"]
ld = A["label_detail"]
nv, tcp = ld["R|nvlink"], ld["R|tcp"]
sd = A["S_descriptive"]
late = tc["late_only_mismatch_pairs_by_cell"]
tm = TMDE

html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>부하 중 KV 전달 측정 분석 — {JOB} (2026-11-23)</title>
<style>
body{{font-family:system-ui,'Noto Sans KR',sans-serif;max-width:1300px;margin:24px auto;padding:0 16px;line-height:1.55;color:#222}}
table{{border-collapse:collapse;margin:8px 0 16px}} td,th{{border:1px solid #bbb;padding:3px 7px;text-align:right;vertical-align:top}}
th{{background:#f0f0f0}} td:first-child,th:first-child{{text-align:left}} table.small{{font-size:12px}} .sm{{font-size:11px;color:#555}}
.warn{{color:#b00}} .box{{border:1px solid #999;background:#fafafa;padding:8px 12px;margin:10px 0}} .q{{border-left:4px solid #888;padding:4px 10px;background:#f7f7f7;margin:6px 0}}
.tag{{background:#ffe9b3;padding:0 4px;font-size:12px}} code{{background:#f3f3f3;padding:0 3px}} h2{{border-bottom:1px solid #ccc}}
</style></head><body>
<h1>부하 중 KV 전달 측정 분석 (분리 모드, A100 ×2 한 Job)</h1>
<p><b>문안 수정(2026-11-23, 2회차 diff 감사 반영)</b>: 결과 감사 1회차 판정서(<code>VERDICT_xfer_load_r1_2026-11-23.html</code>)가 요구한 4건을 반영했다 — “최소 검출 비율”을 “sham 기반 최소 검출 비율”로, 드리프트 기울기에 판정 셀 에폭 값 병기, 다른 노드 Job(xfer_time)과의 산문 비교 2곳 정리, 배경 전체 멈춤 표의 라벨과 창 대조 문장(1회차의 위치별 건수는 2회차 감사에서 분석기 창 정의와 맞지 않아 싣지 않았다). 등록 라벨·표의 수치·봉인 분석기 출력은 바뀌지 않았다.</p>
<p>Job <code>{JOB}</code> (job-0tculwwa1m9n, rc 0, 컨테이너 2026-11-22 19:03:11–20:40:43 UTC). 사전등록
<code>PREREG_XFER_LOAD_rev1_2026-11-23.html</code>(v8.1, 봉인 지문 <code>6a45e349…</code>)의 규칙만 썼다. 작성 2026-11-23, result-analyst. 정본 아님 — 반영은 감사 뒤 promote.
등록 분석기 출력: <code>analysis_2026-11-23/ANALYSIS_REGISTERED_LOCAL.json</code>. 봉인 밖 보조 계산은 <code>analysis_2026-11-23/xl_aux_*.py</code>(이름에 <code>outside_seal</code>이 붙은 JSON)이고 본문에 <span class="tag">봉인 밖</span>으로 표시했다. 이 문서는 <code>analysis_2026-11-23/render_report.py</code>가 만든다. 커밋 주의: <code>ANALYSIS_REGISTERED_LOCAL.json</code>, Job의 <code>ANALYSIS_PRELIM.json</code>, <code>AUX_R_EVENTS_outside_seal.json</code> 세 파일은 인용 정지 검사(<code>check_citation_stops.py</code>)가 부동소수 자릿수가 인용 정지 목록의 숫자와 우연히 일치해 걸려 커밋하지 않았다(작업 트리에만 있음, 원자료에서 다시 만들 수 있다).</p>

<div class="box"><b>한 줄 요약.</b> 받는 쪽(R) 등록 라벨: <b>NVLink = FOLD</b>(판정 셀 32k·b=16, 전달 대비 잃은 decode 시간 비율 Nano {f(nv['nano']['loss_fraction']['point'], 1, True)} [{f(nv['nano']['loss_fraction']['lo'], 1, True)}, {f(nv['nano']['loss_fraction']['hi'], 1, True)}], a31 {f(nv['a31']['loss_fraction']['point'], 1, True)} [{f(nv['a31']['loss_fraction']['lo'], 1, True)}, {f(nv['a31']['loss_fraction']['hi'], 1, True)}], 접는 선 20%),
<b>TCP = UNRESOLVED</b>(a31 sham 기반 최소 검출 비율 {f(tcp['a31']['mde_loss_fraction'], 1, True)} &gt; 10% — 원인은 a31·TCP 블록 1의 한 에폭에서 배경 스트림 전체가 4.37 s 멈춘 일 하나, §5).
a31·TCP 블록 1 부팅은 중간에 전달 세션이 죽어 R b=16 4k·b=0과 S 전부가 비었다(재시도 0; 러너는 부팅을 OK로 기록). 얹고 있는 비용 식 대조: b=8에서 측정이 식의 1.2–1.4배, b=16에서 2.2–2.6배(a31·Nano NVLink). 보내는 쪽(S)은 라벨 없이 값만 낸다: NVLink 4k·16 X̄÷P1 Nano {f(sd['nvlink']['nano']['ratio_mean_over_boots'], 4)}, a31 {f(sd['nvlink']['a31']['ratio_mean_over_boots'], 4)}.</div>

<h2>0. 요약 (4항목)</h2>
<table><tr><th>항목</th><th>내용</th></tr>
<tr><td>통제 요인</td><td style="text-align:left">한 Job·한 호스트·같은 두 GPU(GPU0 prefill, GPU1 decode), 같은 이미지·커밋·서버 인자(cudagraph ON, max_prefill_tokens 16384 전 부팅 확인), 같은 프롬프트·순서(두 블록), 봉인 하네스. 정확성 게이트(통합 대 분리, Nano 10/10) 두 경로 PASS.</td></tr>
<tr><td>변인 요인</td><td style="text-align:left">모델 {{Nano(실제 가중치), a31(dummy 가중치 attention 31층 변형)}} × 경로 {{TCP, NVLink}} × 블록 2. 받는 쪽: 배경 decode 스트림 b ∈ {{0, 8, 16}} × 긴 요청 길이 {{4k, 32k}} × 5건. 보내는 쪽: 동시 긴 요청 n ∈ {{1, 4, 8, 16}} × 길이 {{4k, 32k}}.</td></tr>
<tr><td>달라진 결과</td><td style="text-align:left">NVLink에서 긴 요청 전달 동안 배경 decode가 잃는 시간은 전달 시간의 Nano 약 5%, a31 약 10%(둘 다 접는 선 20%보다 8%p 이상 아래) → 등록 라벨 FOLD. TCP는 잃는 비율 점값이 0.4–0.5%로 작지만 한 번의 배경 전체 멈춤 때문에 검출 조건을 못 넘어 UNRESOLVED. 합류한 긴 요청이 남아 있는 동안의 step 증가(32k−4k)는 식보다 크고, b=16에서 더 크게 벗어난다.</td></tr>
<tr><td>진행 가부</td><td style="text-align:left">NVLink 받는 쪽: 등록 규칙상 답이 났다(감사 대상). TCP 받는 쪽: 등록 라벨을 원하면 a31·TCP 두 블록 재측정이 필요하다(부팅 1회로는 블록 간 대조가 없다). 멈춤·세션 사망의 원인은 이 Job으로 가릴 수 없다. 결정은 사용자 몫.</td></tr></table>

<h2>1. 회수 · 무결성 · 지문</h2>
<ul>
<li><code>fetch.sh xfer_load {JOB}</code>(env <code>vessl.xfer.env</code>): 186파일 내려받음, <code>DONE</code> = <code>exit_code=0 2026-11-22T20:40:50Z</code>, <code>SHA256SUMS</code> 전부 통과, 충돌 0(__pycache__ 3개는 충돌 검사 제외 — 규약대로). 원자료 <code>raw/SHA256SUMS</code> 로컬 재검증 통과.</li>
<li>지문: 로컬 <code>xl_digest.py check --file HARNESS_DIGEST.txt</code> rc 0. Job 커밋 <code>8469aca3</code>의 HARNESS_DIGEST.txt 지문 = 봉인 지문 <code>6a45e349f525769db896831691df789f95b7e8d7b06d589d4918bb2b079d2c66</code>(같음). 제출 명령에 <code>PDMUX_XLOAD_SEALED=1</code>(dry-run v8 기록)이고 xl_job.sh는 그 경우 지문 불일치면 rc 13으로 멈추는데 Job은 rc 0. <code>RUN_DONE.json</code>의 plan_sha <code>8d31d76e…</code> = HARNESS_DIGEST plan_sha. 커밋 8469aca3 이후 봉인 대상 파일 변경 0.</li>
<li>등록 분석기 <code>xl_analyze.py</code>(수정 없음)를 로컬에서 raw에 다시 돌린 결과가 Job 안 <code>ANALYSIS_PRELIM.json</code>과 JSON 값 전체 일치(True).</li>
<li>기판: 한 Job·한 호스트(<code>job-0tculwwa1m9n-zr7nx</code>), A100-SXM4-80GB ×2(GPU0 <code>GPU-b35f5993…</code>, GPU1 <code>GPU-ba46e93f…</code>), 드라이버 580.178.04, 이미지 <code>…xfer-runtime@sha256:9ef3e14e…</code>, 전력 한도 400 W. 모든 비교(모델·경로·블록)가 같은 Job·같은 두 GPU라 기판 confound 없음. 직전 xfer_time Job과 노드·GPU가 다르다(GPU-e9d45fa2…) — 두 Job 수치를 한 풀에 섞지 않았다. KISTI 수치와 섞지 않았다.</li>
<li>CPU cgroup: 22 CPU 한도(<code>cpu.max 2200000 100000</code>), Job 동안 throttle 140회.</li>
</ul>

<h3>1a. 게이트 · 부팅</h3>
<p>게이트: 통합 서버 기준 <code>XLOAD_gate_unified</code> 대비 TCP {gate['paths']['tcp']['n_equal']}/{gate['paths']['tcp']['n']}, NVLink {gate['paths']['nvlink']['n_equal']}/{gate['paths']['nvlink']['n']} 일치 → 둘 다 PASS, INVALID 경로 없음. 부팅 순서(블록 0 → 1): a31 NVLink, Nano TCP, Nano NVLink, a31 TCP | a31 TCP, Nano NVLink, Nano TCP, a31 NVLink. 8개 부팅 전부 첫 시도(attempt 0)로 끝났고 재시도 0.</p>
{table(["부팅", "재시도", "상태", "끝낸 단계", "VOID 단계", "R 이벤트", "오류 이벤트", "토큰 불일치로 뺀 이벤트", "대조값이 나온 이벤트(b&gt;0)"], boot_rows)}
<p class="warn"><b>a31·TCP 블록 1(<code>b1_a31_tcp</code>)</b>: 20:04:04 R b=16·32k k=4에서 prefill 쪽 <code>KVTransferError … Failed to send kv chunk</code>, 이어서 <code>Decode instance could be dead, remote mooncake session … is not alive</code>가 이후 모든 요청에서 반복됐다(VOID 단계 {len(rd['boots'][4]['attempts'][0]['void_steps'])}개: R b=16 32k k=4, 4k k=0·1, 배경 정착 실패, R b=0 10건, S 6개 셀 전부). decode 로그에도 같은 시각부터 <code>Failed to get kvcache from prefill instance, it might be dead</code>만 있고 그 앞에 경고·오류 줄은 없다. 러너는 이 부팅을 <code>status OK</code>로 남겨 재부팅하지 않았다(§8 의심점 4). 결과: a31·TCP의 R b=16 4k, R b=0(Q3 기준), S 전 셀이 <b>블록 0 하나뿐</b>이다.</p>
<p>제외된 요청: R TOKEN_MISMATCH(앞 16토큰 불일치) 요청 {tc['n_excluded_requests']}건(= Nano 3개 키 × 4부팅, 모두 4k 셀, 판정 셀 0건). S는 v8 규칙대로 불일치 요청을 빼지 않는다. 그 밖에 등록 필터(오류·배경 사망·실패 이벤트 뒤)로 빠진 R 이벤트는 a31·TCP 블록 1의 오류 13건뿐이고, 필터는 통과했으나 기준선이 깨져 대조값이 나오지 않은 이벤트가 1건(같은 부팅 b=16 32k k=0, §5) 있다.</p>

<h3>1b. GPU 클럭 (기판 기록) <span class="tag">봉인 밖</span></h3>
<p>clk_summary: 전체 표본 {CLK['whole_job']['0']['n']:,}개(GPU별) 중 GPU 0에서 {f(CLK['whole_job']['0']['frac_swpowercap'], 1, True)}가 throttle 표시. 원인 비트는 전부 <code>0x4 SwPowerCap</code>(400 W 전력 상한)이고 열(0x20·0x40)·HW slowdown(0x8)은 0이다. GPU 1(decode)은 0. 부팅 구간(ready → end)별:</p>
{table(["부팅", "GPU0 표본", "GPU0 SwPowerCap 비율", "GPU0 busy 평균 MHz", "GPU0 최대 W", "GPU1 비idle 사유 비율", "GPU1 busy 평균 MHz"], clk_rows, "small")}
<p>읽는 법: 같은 (모델, 경로)의 두 블록이 거의 같다(Nano 48–52%, a31 NVLink 38/38%, a31 TCP 28/25% — 블록 1은 일찍 끝남). prefill GPU가 연속 계산할 때 전력 상한에 닿는 것이며(다른 노드에서 돈 xfer_time Job에서도 본 양상이나 두 Job의 값은 서로 비교하지 않는다), 받는 쪽 값은 decode GPU(GPU1, throttle 0)의 토큰 간격에서 나온다. 보내는 쪽 분모 P1(prefill 시간)은 이 상한이 걸린 상태의 값이다.</p>

<h2>2. 받는 쪽(R) — 등록 라벨과 셀 값</h2>
<p>통계량 = 전달 창(3 step 대칭 패딩)에서 잃은 decode 시간 ÷ 그 전달의 길이(<code>transfer_loss_fraction</code>), 이벤트마다, 부팅 안 이벤트를 재표집하는 군집 부트스트랩 95% 구간. 기준선은 드리프트 보정(step = a + c·누적 토큰, 자기 조용한 구간 제외). 라벨 규칙: 두 모델 모두 상한 &lt; 20% → FOLD / a31 하한 ≥ 50% 이고 Nano 상한 &lt; 20% → KEEP / 그 밖 INTERMEDIATE; 어느 모델이든 sham 기반 최소 검출 비율 &gt; 10%면 UNRESOLVED; 판정 셀 Nano 앞 16토큰 불일치 ≥ 1건이면 UNRESOLVED.</p>
<table><tr><th>경로</th><th>등록 라벨</th><th>Nano 상한 / 선까지</th><th>a31 상한 / 선까지</th><th>sham 기반 최소 검출 비율 Nano / a31</th><th>판정 셀 Nano 앞 16 불일치</th><th>판정 셀 17번째 이후만 갈린 건수</th></tr>
<tr><td>NVLink</td><td><b>{rl['R|nvlink']}</b></td><td>{f(nv['nano']['loss_fraction']['hi'], 1, True)} / {f(0.2 - nv['nano']['loss_fraction']['hi'], 1, True)}p</td><td>{f(nv['a31']['loss_fraction']['hi'], 1, True)} / {f(0.2 - nv['a31']['loss_fraction']['hi'], 1, True)}p</td><td>{f(nv['nano']['mde_loss_fraction'], 2, True)} / {f(nv['a31']['mde_loss_fraction'], 2, True)}</td><td>0</td><td>{late['R|b16|L32768']}</td></tr>
<tr><td>TCP</td><td><b>{rl['R|tcp']}</b></td><td>{f(tcp['nano']['loss_fraction']['hi'], 2, True)}</td><td>{f(tcp['a31']['loss_fraction']['hi'], 2, True)}</td><td>{f(tcp['nano']['mde_loss_fraction'], 2, True)} / <span class="warn">{f(tcp['a31']['mde_loss_fraction'], 1, True)}</span></td><td>0</td><td>{late['R|b16|L32768']}</td></tr></table>
<p>R 전체(판정 셀 밖 포함): 앞 16토큰 불일치 키 3개(모두 4k: b=8 k=0·k=1, b=16 k=0), 17번째 이후만 갈린 부팅 쌍 b=16·4k {late['R|b16|L4096']}건, b=8·4k {late['R|b8|L4096']}건, 32k 셀 0건(§4).</p>
<p>셀 전체(등록 분석기 셀 요약; 비율은 %):</p>
{table(["셀", "이벤트", "잃은 비율 점", "95% 구간", "부팅별 평균 (b0 / b1)", "sham 기반 최소 검출 비율", "sham 수 전달 / 합류", "끝을 t_c에 고정한 변형 [95%]", "창이 t_c를 넘는 길이 중앙 (ms)", "잃은 시간 점 (ms)", "전달 시간 중앙 b0 / b1 (ms)", "b=0 대비 (Q3) b0 / b1", "도착 정지 중앙 (ms)", "토큰 불일치 이벤트"], r_rows, "small")}
<p><img src="analysis_2026-11-23/figures/r_loss_fraction_by_cell.png" width="1000"><br>
볼 것: 왼쪽(NVLink) 보라 띠 안(판정 셀)의 두 점과 위쪽 막대 끝이 빨간 점선(20%)보다 아래다 — FOLD. 검은 짧은 선은 부팅별 평균: Nano는 두 부팅이 6.7%와 3.6%로 벌어져 있다. 오른쪽(TCP)은 모든 점이 0 근처인데 a31 판정 셀의 빈 삼각형(sham 기반 최소 검출 비율 18%)만 회색 점선(10%) 위에 있어 UNRESOLVED다.</p>
<p>검출 조건 기술값: 드리프트 보정 기울기(1000토큰당, 부팅 중앙) Nano 0.98–1.00%, a31 6.2–8.5%(전 셀을 합친 부팅 중앙값이다, 블록 1 TCP가 6.2%; NVLink 판정 셀 에폭만 보면 a31 10.5–11.9% — 감사 r1 재계산, <code>VERDICT_xfer_load_r1_2026-11-23.html</code>) <span class="tag">봉인 밖 덤프</span>. sham 창은 이벤트당 전달 2 + 합류 2 규칙대로 판정 셀에서 NVLink 20/20, TCP Nano 20 · a31 16(블록 1의 이벤트 3건분). decode 확인 한 step 편향 한계(§12 공시 항목): 최대 step ÷ P1 = Nano 0.036, a31 0.052(사전등록 모형 값, 보내는 쪽 비에 해당).</p>
<div class="q"><b>C1</b>(그대로 승계): “NVLink 받는 쪽 손실 비율은 전달 창과 긴 요청의 합류 첫 step을 가르지 못한 값이다. ‘전달 자체가 decode를 X% 멈췄다’로 인용하지 않는다.” — 이 Job에서 끝을 t_c에 고정한 변형은 Nano {f(nv['nano']['loss_fraction_end_at_tc']['point'], 1, True)} [{f(nv['nano']['loss_fraction_end_at_tc']['lo'], 1, True)}, {f(nv['nano']['loss_fraction_end_at_tc']['hi'], 1, True)}], a31 {f(nv['a31']['loss_fraction_end_at_tc']['point'], 1, True)} [{f(nv['a31']['loss_fraction_end_at_tc']['lo'], 1, True)}, {f(nv['a31']['loss_fraction_end_at_tc']['hi'], 1, True)}]이고, 패딩 창이 t_c를 넘는 길이 중앙은 Nano {f(nv['nano']['window_past_tc_ms_median'], 1)} ms, a31 {f(nv['a31']['window_past_tc_ms_median'], 1)} ms다(두 값 모두 라벨 입력 아님).</div>

<h2>3. 얹고 있는 비용 — 식 대조 (Q7, 라벨 없음)</h2>
<p>양 = 같은 부팅·같은 b에서 (32k 긴 요청이 합류해 있는 동안의 배경 step 증가) − (4k의 같은 값), 부팅별 차의 평균, 사건 재표집 95%. 예측 = (2s + k·c) ÷ BW의 길이 차(analytic_terms.py 경유 xl_spec.join_extra_ms_pred, BW = A100 SXM 피크 2.039 TB/s; 분석기 출력 값을 그대로 옮김): Nano {f(A['JOIN_CHECK']['nano|nvlink|b8']['predicted']['diff_ms'], 3)} ms, a31 {f(A['JOIN_CHECK']['a31|nvlink|b8']['predicted']['diff_ms'], 3)} ms. 피크 대역폭 기준이라 시간의 하한이다.</p>
{table(["모델 · 경로 · b", "부팅 (사건 32k / 4k)", "측정 차 ms [95%]", "측정 차 (상대)", "예측 차 ms", "잔차 ms [95%]", "측정 ÷ 예측", "측정 4k (ms)", "측정 32k (ms)", "예측 4k / 32k (ms)"], j_rows, "small")}
<p><img src="analysis_2026-11-23/figures/join_diff_vs_formula.png" width="900"><br>
볼 것: 검은 막대(식)와 점(측정)의 거리. b=8은 막대 바로 위(a31 +0.38 ms, Nano NVLink +0.09 ms), b=16은 막대에서 멀다(a31 +2.2 ms, Nano NVLink +0.36 ms). Nano TCP 두 점은 막대에서 떨어져 있고 구간이 넓은데 이것은 아래 두 이벤트 때문이다.</p>
<p class="warn">Nano TCP 두 칸은 단일 이벤트에 끌려간 값이다 <span class="tag">봉인 밖 덤프로 확인</span>: b=8은 블록 0 32k k=3의 합류 창 값 46.73 ms(나머지 32k 9건 0.89–0.91 ms) — 그 합류 창 안에 배경 스트림 전체가 5.87 s 멈춘 구간이 있다(§5). b=16은 블록 1 4k k=4의 6.63 ms(나머지 4k 7건 1.25–1.63 ms) — 합류 창 안 0.70 s 멈춤. 등록 분석기에는 이런 이벤트를 거르는 필터가 없다(§8 의심점 1). 같은 b의 NVLink 값과 나머지 이벤트들(b=8: 32k 약 0.90, 4k 약 0.58 ms)은 Nano NVLink와 같은 대역이지만, 이것은 봉인 밖 관찰이며 등록 값을 대신하지 않는다. a31·TCP b=16은 블록 1에 4k 이벤트가 없어 부팅 1개 값이고, 같은 칸의 32k 길이별 측정(per_length) 점값 −645 ms는 블록 1 에폭 1의 기준선이 4.37 s 멈춤 때문에 깨진 이벤트(합류 값 −5,195 ms)가 섞인 것이다(차 계산에는 들어가지 않음).</p>

<h2>4. 보내는 쪽(S) — 기술값만 (라벨 없음, v8)</h2>
<p>등록 분석기 S 라벨은 입력과 무관하게 고정 문자열 <code>{rl['S|nvlink']}</code>(S|nvlink, S|tcp, 참고 셀 전부). 값: X̄ = 묶음 평균(decode가 Success를 본 시각 − prefill 전달 큐 투입 시각), P1 = 같은 부팅·같은 길이 동시 1건 prefill 중앙값. 반올림 구간은 출처가 전부 <code>metric_sum</code>이면 폭 0이다.</p>
{table(["셀", "X̄÷P1 (부팅 평균)", "부팅별 b0 / b1", "rep 수준 95%", "반올림 구간", "X̄ (ms)", "P1 b0 / b1 (ms)", "X̄ 출처 b0 / b1", "엔진 지표 그대로의 비(병기)", "부팅 불일치 표시"], s_rows, "small")}
<p>등록 셀(4k·16) 함께 읽는 값: a31 비 ÷ Nano 비 = NVLink {f(sd['nvlink']['read_together']['ratio_a31_over_nano'], 2)}, TCP {f(sd['tcp']['read_together']['ratio_a31_over_nano'], 2)}(a31 TCP는 블록 0 하나); X̄ NVLink Nano {f(sd['nvlink']['read_together']['x_mean_ms']['nano'], 1)} / a31 {f(sd['nvlink']['read_together']['x_mean_ms']['a31'], 1)} ms, TCP Nano {f(sd['tcp']['read_together']['x_mean_ms']['nano'], 1)} / a31 {f(sd['tcp']['read_together']['x_mean_ms']['a31'], 1)} ms. 반올림 구간이 참고선(0.2·0.5)을 가로지르는가: 등록 셀 4칸 모두 아니오. 확인 지연 &lt; −40 ms: 등록 셀 0건.</p>
<p><code>structural_hold</code>(= Nano 동시 1건 비 ≥ 0.2 여부): TCP <b>{sd['tcp']['structural_hold']['structural_hold']}</b>(Nano 4k·1건 비 {f(sd['tcp']['structural_hold']['nano_n1_ratio_floor'], 3)}), NVLink <b>{sd['nvlink']['structural_hold']['structural_hold']}</b>(Nano 4k·1건 비 {f(sd['nvlink']['structural_hold']['nano_n1_ratio_floor'], 4)}).</p>
<p class="warn">S 기술값의 이상: Nano·TCP 4k·4(참고 셀)의 블록 1 값이 −1.94(X̄ −873 ms)다. 그 부팅의 한 묶음에서 12건 중 11건만 두 서버 로그가 결합돼 출처가 <code>log_rounded</code>로 넘어갔고, 반올림 복원으로 만든 점값이 자기 반올림 구간(0.397–1.853) 밖에 있다(§8 의심점 3). 등록 셀이 아니며 이 값은 인용하지 않는다.</p>
<p><img src="analysis_2026-11-23/figures/s_ratio_by_n.png" width="1000"><br>
볼 것: 실선(NVLink)은 0.2 점선보다 한 자릿수 이상 아래, 점선(TCP)은 Nano가 0.2와 0.5 사이·위, a31이 1 위다. 동시 요청 n이 늘 때 4k에서 비가 오르는 폭(n=1 → 16): Nano NVLink 0.010 → 0.017, a31 NVLink 0.041 → 0.073, Nano TCP 0.36 → 0.79, a31 TCP 1.59 → 7.73(블록 0). 기술값이며 판정선이 아니다.</p>

<h3>4a. 앞 16토큰 불일치 (기술값, 부팅 쌍별)</h3>
<p>Nano의 같은 프롬프트 출력이 부팅 사이에서 앞 16토큰 안에서 갈린 요청 수 / 비교 수. S는 출력이 16토큰이라 전체가 대조 대상이다. 4k·16 기준 갈린 키(프롬프트)는 80개 중 {n_groups_16}개, 4k·4는 12개 중 {n_groups_4}개, 4k·1과 32k 셀은 0개다.</p>
{table(["모델", "부팅 쌍", "종류", "4k·16", "4k·4", "4k·1", "32k·16 (a31은 32k·8)", "4k·16 처음 갈린 위치 (0부터)"], sp_rows, "small")}
<p>읽는 법: (i) 같은 경로 부팅 사이(NVLink↔NVLink 9/80, TCP↔TCP 24/80)와 경로 사이(15–22/80)가 같은 크기다. (ii) 처음 갈린 위치는 12–15에 몰려 있고 0–3도 있다(0은 첫 decode 토큰). (iii) 처음 갈린 자리의 토큰 쌍(4k·16과 4k·4, 부팅 쌍별로 센 합)은 {tp_total}건 중 {tp_top[0][1]}건이 {list(tp_top[0][0])}이다(다음: {', '.join(f'{list(k)} {v}건' for k, v in tp_top[1:4])}). (iv) a31(dummy 가중치; 출력 80개가 모두 서로 다름)은 비교된 부팅 쌍 3개 모두 0/80 — a31·TCP 블록 1은 S가 없어 그 부팅이 낀 쌍은 없다. 이 숫자로 할 수 있는 말은 §7의 허용 문장뿐이다.</p>

<h3>4b. 받는 쪽(R) 출력 대조 (부팅 쌍별: 앞 16 불일치 / 17번째 이후만 / 비교 수)</h3>
{table(["부팅 쌍", "32k·b=16 (판정 셀)", "32k·b=8", "4k·b=16 [처음 갈린 위치]", "4k·b=8 [처음 갈린 위치]", "b=0 4k · 32k"], pair_rows, "small")}
{table(["앞 16 불일치 키", "부팅별 앞 16 해시", "처음 갈린 위치", "그 자리 토큰 쌍"], rg_rows, "small")}
<p>R의 불일치는 전부 4k 셀이고 처음 갈린 위치 13·15(앞 16 안)와 16·108(뒤쪽)이다. 그 자리 토큰 쌍은 S에서 가장 많은 쌍과 같은 [1317, 1455]다. 판정 셀(32k·b=16)과 32k·b=8은 128토큰 전체가 6개 부팅 쌍 모두에서 같았다(0/30, 0/30).</p>

<h2>5. 배경 전체 멈춤 <span class="tag">봉인 밖</span></h2>
<p>배경 스트림 전부가 동시에 0.2 s 넘게 토큰을 받지 못한 구간(<code>xl_aux_stalls.py</code>):</p>
{table(["부팅", "b", "에폭", "멈춤 (s)", "가까운 이벤트(합류 창 겹침 / 멈춤 시작 뒤 12 s 안 송신)"], stall_rows, "small")}
<ul>
<li>a31·TCP 블록 1, b=16 에폭 1의 4.37 s 멈춤은 32k k=0의 decode 종료 약 1 s 뒤, k=1의 조용한 구간 안이다. decode 로그에 20:02:29 → 20:02:34 사이 줄이 하나도 없다(decode 배치 줄은 평소 0.5 s 간격, 경고·오류 줄 없음). 이 구간에 놓인 sham 손실이 3,110 ms·277 ms로 나와 판정 셀 sham 표준편차가 752 ms가 됐고, sham 기반 최소 검출 비율이 18.1%로 올라 TCP 라벨이 UNRESOLVED가 됐다.</li>
<li>확인 계산(라벨을 다시 매기지 않는다): 봉인 분석기와 같은 식으로 부팅별 sham 기반 최소 검출 비율은 블록 0 {f(tm['a31|XLOAD_b0_a31_tcp']['mde_fraction'], 2, True)}, 블록 1 {f(tm['a31|XLOAD_b1_a31_tcp']['mde_fraction'], 1, True)}; 멈춤이 걸린 에폭(이벤트 1건, sham 2개)을 빼면 {f(tm['a31|both_boots_without_stalled_epoch']['mde_fraction'], 2, True)}. 즉 UNRESOLVED는 이 멈춤 하나에서 왔다. 등록 라벨은 UNRESOLVED 그대로다 — 등록 규칙에 사후 필터를 넣으면 그것이 새 규칙이 된다.</li>
<li>멈춤 13건 중 12건이 TCP 부팅(Nano TCP 7, a31 TCP 블록 1의 5), 1건이 a31 NVLink, Nano NVLink 0건. a31 NVLink의 1건은 그 에폭 마지막 이벤트의 decode 종료 뒤라 봉인 분석기의 어느 창(조용한 구간·전달 창·합류 창)에도 걸리지 않았고, NVLink 판정 셀과 식 대조 NVLink 칸에는 멈춤이 들어가지 않았다(감사 r2 대조). TCP UNRESOLVED는 a31 TCP b=16 에폭 1의 4.37 s 멈춤(조용한 구간)에서 왔다. 1회차 판정서의 위치별 건수(합류 창 2 / 조용한 구간 5 / 에폭 꼬리 6, 분석 창 7건)는 분석기 창 정의와 맞지 않아(감사 r2) 인용하지 않는다. 원인(서버 프로세스 정지, CPU 한도 throttle, 파이썬 GC 등)은 로그로 가리지 못했다 — 미규명.</li>
</ul>

<h2>6. 사전 참고값(프로브) 대비 · 실재성</h2>
{table(["항목", "기대(프로브 참고값)", "이 Job", "어긋남"], [
    ["R NVLink Nano 잃은 비율(판정 셀)", "5–8%", f"{f(nv['nano']['loss_fraction']['point'], 1, True)} [{f(nv['nano']['loss_fraction']['lo'], 1, True)}, {f(nv['nano']['loss_fraction']['hi'], 1, True)}], 부팅 6.7% / 3.6%", "범위 안(블록 1 부팅 값은 아래)"],
    ["R NVLink a31 잃은 비율(판정 셀)", "약 11%", f"{f(nv['a31']['loss_fraction']['point'], 1, True)} [{f(nv['a31']['loss_fraction']['lo'], 1, True)}, {f(nv['a31']['loss_fraction']['hi'], 1, True)}], 부팅 10.6% / 9.9%", "약간 낮음, 구간이 11% 포함"],
    ["식 대조 a31 (32k−4k)", "2.2–3.9 ms", "NVLink 2.17 / 3.99, TCP 2.17 / 3.76(부팅 1) ms (b=8 / 16)", "b=8이 하단 바로 아래, b=16 NVLink가 상단 바로 위"],
    ["식 대조 Nano", "0.3–0.6 ms", "NVLink 0.32 / 0.59, TCP 4.90 / −0.09 ms", "TCP 두 칸은 단일 이벤트에 끌려감(§3)"],
    ["S NVLink 4k·16 Nano", "≈ 0.02", f(sd['nvlink']['nano']['ratio_mean_over_boots'], 4), "맞음"],
    ["S NVLink 4k·16 a31", "≈ 0.07", f(sd['nvlink']['a31']['ratio_mean_over_boots'], 4), "맞음"],
    ["R TCP 검출 조건(a31 b=16은 프로브 미확인 셀 (c))", "충족 예상", f"a31 sham 기반 최소 검출 비율 {f(tcp['a31']['mde_loss_fraction'], 1, True)}", "미달 — 4.37 s 멈춤 하나(§5)"],
    ["부팅 완주", "8부팅 완주(하드 캡 안에 재부팅 1회 여유)", "8부팅 OK 표시, 그러나 a31 TCP 블록 1은 중간 세션 사망", "예상 못 한 사건; 러너가 재부팅하지 않음"],
    ["S 4k·16 앞 16 불일치(프로브 3)", "NVLink↔TCP 4/32, NVLink↔NVLink 6/32", "NVLink↔TCP 15–22/80, NVLink↔NVLink 9/80, TCP↔TCP 24/80", "비율이 비슷하거나 더 높다(12–30%)"],
    ["R 128토큰 불일치(프로브 1·3)", "b=8·4k에 몇 건, index 16 1건", "4k만: 앞 16 안 3키(13·15), 뒤쪽 16·108", "판정 셀은 0"],
], "small")}
<div class="box"><b>실재하는가.</b>
<ul style="margin:0">
<li><b>R NVLink = FOLD</b>: 등록 규칙상 성립. 두 블록 모두 같은 쪽(Nano 6.7% / 3.6%, a31 10.6% / 9.9%), 상한이 선에서 Nano 14.0%p, a31 8.4%p 떨어져 있고 sham 기반 최소 검출 비율(1.2%, 0.6%)이 10%보다 훨씬 작다. 한계: 구간은 부팅 안 이벤트 재표집이라 부팅 간 분산을 담지 않는다(블록 n=2, 같은 프롬프트·순서라 독립 표본 아님). Nano의 두 블록 차(약 2배)는 구간 폭보다 크다 — 점값 하나를 “Nano의 손실은 x%”로 인용하지 않는다. 20% 선은 프로브를 본 뒤 정해졌다(C2). sham 기반 최소 검출 비율은 라벨의 검출 한계로 인용하지 않는다(m5).</li>
<li><b>R TCP = UNRESOLVED</b>: 실재 여부 판정 불가. 점값(0.4–0.5%)은 작지만 등록 검출 조건을 못 넘었고 a31은 5건인 블록 0과 3건뿐인 블록 1이다. “TCP에서 받는 쪽 손실이 작다”를 결론으로 쓰지 않는다.</li>
<li><b>식 대조</b>: a31(b=8·16, NVLink·TCP)과 Nano NVLink(b=8·16)는 두 부팅 구간이 좁고(±0.03–0.15 ms) 서로 맞는다 — 잔차 표는 기록으로 실재. Nano TCP 두 칸은 단일 이벤트 오염이라 잔차로 읽지 않는다. a31 TCP b=16은 부팅 1개.</li>
<li><b>S</b>: 판정 없음. NVLink 등록 셀은 두 부팅이 0.2% 안(Nano)·1.4% 안(a31)에서 같고 rep 구간이 좁다. TCP a31은 블록 하나.</li>
</ul></div>

<h2>7. 인용 규칙 (§14 승계, 문장 그대로)</h2>
<div class="q"><b>C1</b> “NVLink 받는 쪽 손실 비율은 전달 창과 긴 요청의 합류 첫 step을 가르지 못한 값이다. ‘전달 자체가 decode를 X% 멈췄다’로 인용하지 않는다.”</div>
<div class="q"><b>C2</b> “받는 쪽 접음은 문턱 0.20에서의 판정이고 이 문턱은 프로브 1 손실 비율을 본 뒤 정해졌다. 0.10이었다면 a31 NVLink는 보류로 예보됐다. R 출력 대조를 앞 16토큰으로 한 규칙(v7)은 프로브 1의 128토큰 불일치 3/24를 본 뒤 정했다. 기존 자료에서는 판정 셀 결과가 128토큰 규칙과 같지만(0건), 프로브 3에서 관측된 R 갈림은 index 16, 곧 경계 바로 다음 토큰이었다.”
<br><span class="sm">이 Job에서: 판정 셀은 128토큰 규칙으로도 0건이라 결과가 같다. 판정 셀 밖 4k에서는 처음 갈린 위치 13·15(앞 16 안, 제외됨)와 16·108(뒤쪽, 제외 안 됨)이 나왔다. 문턱 0.10이었다면 a31 NVLink 판정 셀(상한 {f(nv['a31']['loss_fraction']['hi'], 1, True)})은 FOLD가 아니다.</span></div>
<div class="q"><b>C3′</b> “보내는 쪽 비 X̄ ÷ P1은 decode 확인 기준 분자(프로브 뒤 채택)의 값이다. 엔진 지표 그대로면 값이 다르다(a31 NVLink 4k·16: 0.07 대 0.34, 프로브 참고). 판정이 아니며 prefill 쪽 KV 점유 시간에 대한 문장이 아니다.”
<br><span class="sm">이 Job에서 a31 NVLink 4k·16: {f(sd['nvlink']['a31']['ratio_mean_over_boots'], 3)} 대 엔진 지표 그대로 {f(sd['nvlink']['a31']['engine_metric_as_is_ratio_mean_over_boots'], 3)}.</span></div>
<div class="q"><b>C4′</b> “TCP 보내는 쪽 Nano 비는 동시 1건 하한(≈0.36)이 정하는 구조적 값이다. a31÷Nano 비는 사후 병기값이라 차별점의 근거가 아니다.”
<br><span class="sm">이 Job에서 Nano TCP 4k 동시 1건 비 {f(sd['tcp']['structural_hold']['nano_n1_ratio_floor'], 3)}(부팅 0.401 / 0.315).</span></div>
<div class="q"><b>C5</b> “같은 노드·단일 decode 세션(큐 1개)·22-CPU cgroup·eager prefill 분모·부팅 2회(구간에 부팅 간 분산 없음)·NVLink 끝점 = Success 통지 범위의 값이다. 접음은 ‘간섭·비용 없음’이 아니며 노드 간·선점 이전·hybrid 일반·정책 효과로 확장하지 않는다. Nano 출력 일치는 부팅 사이 greedy argmax의 일치이지 상태 전달이 정확하다는 증거가 아니다. 무작위 토큰 프롬프트·ignore_eos에서 출력은 상당 부분 프롬프트와 무관한 열로 빠진다(프로브 3: S 33/35, R 4k 10/10, R 32k 0/10). R 판정을 ‘상태 전달이 정확함이 확인된 상태에서’로 서술하지 않는다.”
<br><span class="sm">이 Job에서 추가: a31·TCP는 블록 1이 중간에 끊겨 많은 칸이 부팅 1개다. Nano S 4k·16 출력은 80건 중 서로 다른 열이 46개였다(같은 출력 열이 여러 프롬프트에서 나옴).</span></div>
<p>금지(§14 요약): S에 대한 접음·유지·보류 문장, “동시 요청에서 state 전달이 정확하다/깨진다” 둘 다, “부하 시 전달이 X이다” 일반화, “접음 = 간섭·비용 없음”, 정책 효과, prefill 쪽 KV 점유 시간 문장, 서버 내부 step 문장(이 값은 클라이언트 chunk 시각 기준), UNRESOLVED를 “증가 없음”으로 읽기, sham 기반 최소 검출 비율을 라벨 검출 한계로 인용, 노드 간·선점 이전·NVLink 복사 완료 문장.</p>
<p>허용(값만): “보내는 쪽 4k·동시 16건의 X̄ ÷ P1은 NVLink Nano {f(sd['nvlink']['nano']['ratio_mean_over_boots'], 4)}(부팅 {f(sd['nvlink']['nano']['ratio_by_boot']['XLOAD_b0_nano_nvlink'], 4)} / {f(sd['nvlink']['nano']['ratio_by_boot']['XLOAD_b1_nano_nvlink'], 4)}), a31 {f(sd['nvlink']['a31']['ratio_mean_over_boots'], 4)}({f(sd['nvlink']['a31']['ratio_by_boot']['XLOAD_b0_a31_nvlink'], 4)} / {f(sd['nvlink']['a31']['ratio_by_boot']['XLOAD_b1_a31_nvlink'], 4)}), TCP Nano {f(sd['tcp']['nano']['ratio_mean_over_boots'], 3)}, a31 {f(sd['tcp']['a31']['ratio_mean_over_boots'], 2)}(블록 0만)이다(반올림 구간 폭 0); 같은 프롬프트의 출력이 앞 16토큰에서 갈린 요청은 부팅 쌍별 9–24/80건이었고 처음 갈린 위치는 0–15(대부분 12–15)였다.”</p>

<h2>8. 분석기·러너에서 발견한 의심점 (고치지 않았다)</h2>
<ol>
<li><b>배경 전체 멈춤을 거르는 필터가 없다</b>(<code>xl_analyze.r_boot</code>의 입력 필터는 오류·배경 생존·토큰 불일치뿐). 멈춤이 sham 구간에 놓이면 sham 표준편차가 커져 UNRESOLVED가 되고(a31 TCP), 합류 창에 놓이면 그 이벤트 하나가 식 대조 평균을 끌고 간다(Nano TCP b=8 4.90 ms, b=16 −0.09 ms). 등록 규칙 그대로의 결과이며 사전등록 §2 한계(“sham이 모자랄 수 있다”)는 길이 부족만 다뤘다.</li>
<li><b>드리프트 보정 기준선이 멈춤 구간으로 맞춰지면 깨진 값이 셀 요약(기술값)에 들어간다</b>: a31 TCP b=16 32k 블록 1 k=0의 합류 값 −5,195 ms, 드리프트 기울기 −61,553%/1000토큰. 판정 입력(잃은 비율)에는 그 이벤트 값이 없지만(창 계산이 None), 셀의 <code>join_extra_ms</code>·<code>per_length</code>에는 들어갔다.</li>
<li><b><code>log_rounded</code> 점값이 자기 반올림 구간 밖</b>: <code>confirm_row</code>가 구간 양끝은 [0, seen − forward 진입]으로 자르지만 점값은 자르지 않는다. Nano TCP 4k·4 블록 1에서 X̄ −873 ms(구간 0.397–1.853 비). 등록 셀·라벨 무관(S는 라벨 없음), 참고 셀의 기술값만 오염.</li>
<li><b>러너가 전달 세션이 죽은 부팅을 OK로 남긴다</b>: <code>b1_a31_tcp</code> VOID 단계 20개, <code>n_done</code> 10(다른 a31 부팅 16)인데 status OK·재부팅 없음. 하드 캡(144분) 안에 재부팅 여유가 있었으나(컨테이너 실제 약 97.6분) 쓰이지 않았다. 사전등록 m8은 DEAD 재부팅을 전제로 했다.</li>
<li>a31·TCP 판정 셀 이벤트 수 8(5 + 3)인데 <code>xfer</code> 중앙값은 블록 1에서 4건 — 블록 1 k=0은 전달 시간은 있으나 대조값이 없는(기준선 깨짐) 이벤트라 두 숫자가 다르다. 오류는 아니나 표를 읽을 때 n이 다르다.</li>
</ol>

<h2>9. 이 Job이 측정하지 않은 것</h2>
<p>PREREG §1 질문 대조: Q1(보내는 쪽 비) 답함 — a31 TCP는 블록 0 하나. Q2(추정 대기 = n=1 대비 차) 기술값 있음(등록 셀 엔진 지표 기준 중앙: Nano NVLink 7.8 / 7.7 ms, Nano TCP 1.41 / 1.42 s, a31 NVLink 586 / 582 ms, a31 TCP 1.35 s 블록 0). Q3(b=0 대비 전달 시간) 답함 — a31 TCP 블록 1은 b=0이 없어 비교 없음. Q4 NVLink 답함(FOLD), <b>TCP 답 없음(UNRESOLVED)</b>. Q5(합류 뒤 step) 답함. Q6(통합 대 분리 출력 일치) 게이트 PASS로 답함. Q7 답함 — Nano TCP 두 칸은 단일 이벤트 오염, a31 TCP b=16은 부팅 1개.</p>
<ul>
<li>a31·TCP 블록 1: S 전 셀, R b=0, R b=16 4k(k=0–4), R b=16 32k k=4가 없다. 따라서 a31·TCP는 부팅 간 대조가 없는 칸이 많다.</li>
<li>배경 전체 멈춤(0.2–5.9 s, 13건)과 mooncake 세션 사망의 원인 — 로그에 근거가 없다.</li>
<li>S 4k·16 앞 16토큰 불일치의 원인(수치 차인지 state 전달인지) — 통합 모드 대조가 이 Job에 없다. R 4k의 13·15번째 갈림도 같다.</li>
<li>전력 상한 없는 prefill(GPU0이 측정 중 25–52% 구간에서 SwPowerCap).</li>
<li>노드 간 망·RDMA, 선점 이전, chunked prefill on, radix on, decode 서버 2개 이상(큐 여러 개), 실제 가중치 attention 모델(a31은 dummy), Nano 외 hybrid 모델, PD-mux SM 분할.</li>
<li>합류 뒤 b=16에서 식보다 큰 잔차의 원인(cuda graph 패딩 b=17→24는 두 길이에 같아 차에서 상쇄된다는 것이 설계 전제였다 — 그 전제가 맞는지 이 Job은 따로 재지 않았다).</li>
</ul>

<h2>10. cost model 기여</h2>
<h3>(a) 사전 등록 예측 대비 잔차</h3>
<p>예측 = 사전등록 §4 모형(<code>xl_spec.s_expect_x</code>)과 §9 식(<code>xl_spec.join_extra_ms_pred</code> → <code>analytic_terms.py</code>). 프로브 참고값은 예측이 아니라 여기에 넣지 않았다(§6).</p>
{table(["항목", "사전 예측", "측정", "잔차 (%)"], pred_rows)}
<h3>(b) 사후 관찰</h3>
<ul>
<li><span class="tag">[사후·미감사]</span> 합류한 긴 요청 1건의 길이 의존 비용(32k−4k)은 b=8에서 식 (k·Δc)÷BW의 1.2–1.4배로 식의 형태(길이에 선형, 모델별 k)와 맞고, b=16에서 2.2–2.6배로 벗어난다. 배경 배치 크기에 따라 길이 항의 계수가 커지는 형태 — b가 두 점뿐이라 함수 형태는 정해지지 않았다. 인용 금지 상태로 시작.</li>
<li><span class="tag">[사후·미감사]</span> NVLink에서 전달 동안 배경 decode가 잃는 시간은 a31 32k 약 2.8 ms(전달 약 25 ms), Nano 32k 약 0.4 ms(전달 약 7–8 ms) — 받는 쪽 비용 항이 전달 시간의 수 % ~ 10% 규모라는 기술. C1 때문에 “전달이 멈춘 시간”으로 쓰지 않는다.</li>
<li><span class="tag">[사후·미감사]</span> 보내는 쪽 X̄는 동시 요청 수에 따라 커진다(n=1 대비 차는 추정 대기이지 직접 잰 큐 대기가 아니다; 4k NVLink n=1 → 16: Nano 4.5 → 7.9 ms, a31 8.9 → 16.0 ms; TCP Nano 161 → 356 ms, a31 351 → 1,707 ms). 모형(§4)은 TCP 등록 셀을 11–18% 높게, NVLink를 26–39% 높게 예측했다.</li>
<li><span class="tag">[사후·미감사]</span> 깨진 가정 후보: “같은 b의 두 길이에서 cuda graph 패딩과 2s가 상쇄된다”(§9 설계 전제)는 b=16 잔차가 b=8의 약 6배(a31)인 것과 함께 보면 확인이 필요하다.</li>
</ul>
</body></html>
"""
(here.parent / "ANALYSIS_XFER_LOAD_2026-11-23.html").write_text(html)
print("written", here.parent / "ANALYSIS_XFER_LOAD_2026-11-23.html", len(html))
