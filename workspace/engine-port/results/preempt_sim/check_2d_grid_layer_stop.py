#!/usr/bin/env python3
"""2차원 격자 확인 ① 층 경계 정지·재개 비용 — 기존 자료만으로 (CPU · 미감사 · 인용 불가 · 투자 관문 입력도 아닌 점검표).

새 측정 0, GPU 0. 바이트는 analytic_terms.py(analytic-v1)로만 계산한다. 층 시간은 M-a(실측 1회, 인용 불가) 또는
layerspan 3단계 맞춤(미감사)을 읽어 [유도]로 조합한다. chunk 시간은 G5 봉인 config의 식(F + c0)으로 낸다.
실행:  python3 -I check_2d_grid_layer_stop.py            -> CHECK_2d_grid_layer_stop_2026-12-20.json + .html (같은 폴더)
"""
import json, os, sys, html
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(H, "../../../.."))                     # preemptsim worktree
LS = os.path.abspath(os.path.join(ROOT, "../prefill-layer-alloc-layerspan"))  # read-only
sys.path.insert(0, os.path.join(ROOT, "workspace/engine-port/scripts/costmodel"))
import analytic_terms as at                                                  # noqa: E402

P_S2 = os.path.join(LS, "reports/layerspan_xfer_2026-12-16/s2_disposition.json")
P_MA = os.path.join(LS, "workspace/engine-port/results/layer_time/runs/pdmux-layer-time-72c51a5-20261216062056/ANALYSIS.json")
P_LT = os.path.join(LS, "workspace/engine-port/results/layer_time/result_2026-12-17/LT_DERIVED.json")
P_CG = os.path.join(ROOT, "workspace/engine-port/results/preempt_engine/cg_runs/pdmux-preempt-engine-180cd92-20261219160505/analysis/CG_RESULT.json")
P_CFG = os.path.join(ROOT, "workspace/engine-port/results/preempt_engine/preempt_config_nano_costgate_2026-12-18.json")

A = at.nano9b_v2()
PAT = "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"     # layerspan s2_disposition.py:9 (56층, M 27 · - 25 · * 4)
assert len(PAT) == 56 and PAT.count("M") == A.n_M and PAT.count("*") == A.n_A
C = 8192                                                                    # 현 엔진 chunked_prefill_size (sv_spec.py:60)
LENS = (8192, 32768, 65536)

# ---------- 바이트 (analytic_terms) ----------
k = at.kv_bytes_per_token(A)
s = at.state_bytes_per_request(A)
sM = s // A.n_M
act = 2 * A.d * A.beta          # hidden_states + residual, bf16 (layerspan 1단계 코드 읽기: nemotron_h.py:872-883)

# ---------- 층 시간 ----------
ma = json.load(open(P_MA))["cells"]
s2 = json.load(open(P_S2))["layer_fit_108"]
lt = json.load(open(P_LT))
MA = {L: {t: ma[f"solo108_{L}"][t][0] for t in "MFA"} for L in LENS}      # [측정] 1회·GPU 1장·인용 불가
MAco = {L: {t: ma[f"co64_{L}"][t][0] for t in "MFA"} for L in LENS}

# 맞춤 1 (M-a 3점): Mamba·MLP는 토큰 비례, attention은 a1 L + a2 L^2 (가중 최소제곱)
Ls = np.array(LENS, float)
mM = float(np.mean([MA[L]["M"] / L for L in LENS])); mF = float(np.mean([MA[L]["F"] / L for L in LENS]))
ya = np.array([MA[L]["A"] for L in LENS]); X = np.stack([Ls, Ls ** 2], 1); w = 1 / ya
(a1, a2), *_ = np.linalg.lstsq(X * w[:, None], ya * w, rcond=None)
FIT = {"ma": dict(M=mM, F=mF, a1=float(a1), a2=float(a2)),
       "s2": dict(M=s2["M_ms_per_tok"], F=s2["F_ms_per_tok"], a1=s2["A_lin"], a2=s2["A_quad"])}
fit_resid = {L: {t: (lambda p: (p / MA[L][t] - 1) * 100)(
    FIT["ma"]["M"] * L if t == "M" else FIT["ma"]["F"] * L if t == "F" else FIT["ma"]["a1"] * L + FIT["ma"]["a2"] * L * L) for t in "MFA"} for L in LENS}


def lay(fit, c, x, x0=0):
    """토큰 x0..x를 층 종류 c가 계산하는 시간(ms). attention의 chunk 비용 = 전체 식의 차 [가설: 앞 prefix 길이만큼 비용이 는다]."""
    f = FIT[fit]
    if c == "M":
        return f["M"] * (x - x0)
    if c == "-":
        return f["F"] * (x - x0)
    return f["a1"] * (x - x0) + f["a2"] * (x * x - x0 * x0)


def resid_wait(ts):
    """정지 요청이 prefill 시간 축에 균일하게 도착할 때 다음 경계까지 평균 대기 = Σt²/(2Σt) (M-a lt_derive.py와 같은 식). 최대 = max t."""
    ts = np.asarray(ts, float)
    return float((ts ** 2).sum() / (2 * ts.sum())), float(ts.max()), float(ts.sum())


# ---------- G5 config 식 ----------
cfg = json.load(open(P_CFG))
b1, b2, c0 = cfg["service_model"]["b1_s_per_tok"], cfg["service_model"]["b2_s_per_tok2"], cfg["service_model"]["c0_s"]
a0 = cfg["decode_model"]["a0_s"]
Fs = lambda x: b1 * x + b2 * x * x                                          # ps_engine.py:107-108 (c0 따로)

cg = json.load(open(P_CG))
q11 = cg["Q11"]
f_by_nr = {nr: q11["intervals"][f"median_nr{nr}"] for nr in (1, 8, 16, 32, 56)}
f_est = {nr: float(np.mean(v)) for nr, v in f_by_nr.items()}
nr0_pF = {int(c): v * 1e3 for c, v in q11["descriptive"]["nr0_p_minus_F_by_c"].items()}

rows = []
for L in LENS:
    n_ch = -(-L // C)
    bounds = [(i * C, min(L, (i + 1) * C)) for i in range(n_ch)]
    r = {"L": L, "n_chunks": n_ch}
    for fit in ("ma", "s2"):
        # (가) 현 엔진: chunk 경계에서만 멈춤 -> 대기 단위 = chunk 하나(56층 합)
        tch = [sum(lay(fit, c, x, x0) for c in PAT) for x0, x in bounds]
        r[f"ga_{fit}"] = resid_wait(tch)
        # (나) 한 층씩 발행하는 가상 엔진: 대기 단위 = (chunk, 층) 칸 하나
        tg = [lay(fit, c, x, x0) for x0, x in bounds for c in PAT]
        r[f"na_{fit}"] = resid_wait(tg)
        r[f"na_lastchunk_max_{fit}"] = max(lay(fit, c, bounds[-1][1], bounds[-1][0]) for c in "M-*")
        # (다) 한 층씩 발행하는 가상 layer span 엔진: 대기 단위 = 전체 prompt 길이의 층 하나
        td = [lay(fit, c, L) for c in PAT]
        r[f"da_{fit}"] = resid_wait(td)
    # (다) M-a 직접 값 (맞춤 없이)
    td_meas = [MA[L]["M"] if c == "M" else MA[L]["F"] if c == "-" else MA[L]["A"] for c in PAT]
    r["da_meas"] = resid_wait(td_meas)
    # (가) G5 식: chunk 반복 = F(x) - F(x0) + c0  (Q1 재개 덩어리 1.002·Q2 32k-64k 0.987-0.989, ITER_SYNC·닫힌 배치에서 식 안)
    tg5 = [(Fs(x) - Fs(x0) + c0) * 1e3 for x0, x in bounds]
    r["ga_g5"] = resid_wait(tg5)
    # 정지 때 붙잡아 둘 것 (같은 GPU, 옮기지 않음)
    r["held_ga"] = 0
    r["held_na"] = act * min(C, L)
    r["held_da"] = act * L
    r["rollback_copy_na_max"] = s                       # (나) chunk 중간이면 앞 층 Mamba 상태가 이미 갱신됨 -> chunk 시작점으로 되돌릴 사본(상한 = Mamba 27층 전부)
    rows.append(r)

# ---------- 작은 chunk로 (가)의 대기를 줄일 때의 반복 수 (참고, [유도]) ----------
small = []
for L in (32768, 65536):
    for cc in (8192, 2048, 1024):
        n = -(-L // cc)
        bounds = [(i * cc, min(L, (i + 1) * cc)) for i in range(n)]
        t = [(Fs(x) - Fs(x0) + c0) * 1e3 for x0, x in bounds]
        mw, mx, tot = resid_wait(t)
        small.append(dict(L=L, chunk=cc, iters=n, extra_iters_vs_8192=n - (-(-L // 8192)), extra_c0_ms=(n - (-(-L // 8192))) * c0 * 1e3,
                          mean_wait=mw, max_wait=mx, total=tot, nr0_pF_ms=nr0_pF.get(cc)))

out = dict(
    label="CPU · 미감사 · 인용 불가 · [유도]는 서빙 이득이 아님 (게이트 1)",
    analytic_version=at.VERSION, model="Nemotron-Nano-9B-v2-Base (analytic_terms.nano9b_v2; layerspan s2·G5 config와 같은 모델)",
    const=dict(k_B_per_tok=k, s_B=s, sM_B=sM, act_B_per_tok=act, act_chunk_B=act * C, act_chunk_kv_tok_equiv=act * C / k, c0_ms=c0 * 1e3, a0_ms=a0 * 1e3),
    fit=FIT, fit_resid_pct_vs_MA=fit_resid, MA_solo108=MA, MA_co64=MAco,
    MA_issue_lead_64k_s=lt["issue_lead_64k_s"],
    q11_f_by_nr_interval=f_by_nr, q11_f_times_a0_ms={nr: [v[0] * a0 * 1e3, v[1] * a0 * 1e3] for nr, v in f_by_nr.items()},
    q11_nr0_p_minus_F_ms=nr0_pF, q1=cg["Q1"]["estimate"], q1_ci=cg["Q1"]["ci95"],
    q2={L: v["estimate_mean"] for L, v in cg["Q2"]["per_length"].items()},
    rows=rows, small_chunk=small)


def mb(x):
    return f"{x / 1e6:,.1f}"


def ms(x):
    return f"{x:,.1f}"


def tbl(head, body):
    h = "<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in head) + "</tr>"
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body)
    return f"<table>{h}{b}</table>"


R = {r["L"]: r for r in rows}
K = out["const"]
cut = lambda L: f"{L // 1024}k"

# 표 1: 성분표 (값 + 출처 + 등급)
comp = [
    ["정지 때 붙잡아 둘 상태 (같은 GPU, 옮기지 않음)",
     "(가) 추가 0 — chunk 경계에서는 KV·Mamba 칸만 남고 둘 다 원래 자리에 있다.<br>(나) chunk의 hidden + residual = "
     f"{K['act_B_per_tok']:,} B/토큰 × 8,192 = <b>{mb(K['act_chunk_B'])} MB</b>(KV {K['act_chunk_kv_tok_equiv']:,.0f}토큰 분량), 길이와 무관.<br>"
     f"(다) 같은 식 × L: 8k {mb(R[8192]['held_da'])} · 32k {mb(R[32768]['held_da'])} · 64k {mb(R[65536]['held_da'])} MB.",
     "analytic_terms.py(d·β) + layerspan 보고서 1단계 표(코드 nemotron_h.py:872–883)", "[유도] 바이트 · 텐서 모양은 코드 읽기, dtype 실행 확인 안 됨"],
    ["끝난 층의 KV·Mamba 상태",
     "세 방식 모두 제자리(옮기지 않음). Mamba는 층 forward 안에서 제자리 갱신 → (나)에서 chunk n의 앞 ℓ층은 이미 새 상태, 뒤 층은 이전 chunk 상태. 이어 가기만 하면 추가 비용 없음.",
     "layerspan 보고서 1단계 'split prefill 도중 남는 것'(mamba.py:509–519, :562)", "[유도] 코드 읽기"],
    ["되돌리기 사본 (정지 중 그 요청을 빼야 할 때만)",
     f"(나)만 해당: chunk 시작점으로 돌아가려면 앞 ℓ층 Mamba 상태의 이전 값이 필요 — 상한 s = {mb(s)} MB(층당 {mb(sM)} MB). 사본 없이는 chunk 시작부터 다시 계산도 불가. (가)는 경계라 필요 없음, (다)는 prompt 시작부터.",
     "analytic_terms.state_bytes_per_request", "[가설] 엔진이 정지 중 요청을 빼는 경로를 둘지 미정(현 preempt 엔진 K=1, 정지 요청 abort는 abort_parked로만 시험됨)"],
    ["멈출 수 있을 때까지의 대기",
     "아래 표 2. (가) chunk 하나 ≈ 0.9–1.2 s, (나) 칸 하나 ≈ 23–50 ms, (다) 층 하나 23–234 ms — 단, (나)(다)는 <b>한 번에 한 층만 발행하는 가상 엔진</b>의 값. 현 PD-mux 루프는 64k 56층을 1.2 s 안에 모두 발행하므로 실제 대기는 남은 prefill 전체.",
     "M-a RESULT(층 시간·발행 구간) · layerspan s2 · G5 config 식", "(가) [유도: 식, Q1·Q2가 닫힌 배치에서 식 안] · (나) [유도: 맞춤 외삽, chunk 단위 층 시간 미측정] · (다) 층 시간 [측정, 인용 불가]"],
    ["한 층씩 발행할 때 층 사이 GPU 대기",
     "<b>미측정</b>. M-a의 '발행을 기다림 0건'은 발행을 제한하지 않은(앞서 발행) 실행의 값이라 이 칸을 채우지 못한다. 정지 판단을 층마다 하려면 발행 앞섬을 1–몇 층으로 묶어야 하고 그 대가가 이 칸이다.",
     "M-a RESULT 발행 플래그 · 주의 5", "미측정"],
    ["추가 반복 (정지 1회당)",
     f"(가) 0: chunk 경계 정지는 반복을 늘리지 않는다. 정지 +1.0 ms·재개 중앙값 0 ms, 재개 덩어리 = c0 + 식 × {out['q1']:.3f}.<br>"
     f"(나) +1: chunk 하나의 forward가 두 반복(층 0..ℓ−1 / ℓ..55)으로 갈린다. 반복 1회의 고정비 후보 = 식 절편 c0 {K['c0_ms']:.1f} ms; prefill만 하는 작은 덩어리의 측정 − 식 = "
     f"{min(nr0_pF[c] for c in (1024, 2048)):.1f}–{max(nr0_pF[c] for c in (128, 256)):.1f} ms(c 128–2048). c0 중 반복마다 드는 몫과 층마다 드는 몫의 비율은 <b>미측정</b>.<br>"
     "(다) PD-mux는 이미 span마다 따로 발행하므로 반복 수는 늘지 않으나 아래 metadata 재초기화가 든다.",
     "tracks/preemptsim.md:10 · GATE_RESULT_pg_2026-12-14.txt:39–41 · CG_RESULT.json Q1·Q11 · preempt_config_nano_costgate_2026-12-18.json", "(가) [측정, 닫힌 배치] · (나) [유도] 후보(상한 아님: 닫힌 배치 양보 1회 28–40 ms가 c0를 넘는다), 분해 미측정"],
    ["metadata 다시 세우기 (재개 때)",
     "(나)(다): 다른 요청의 반복이 끼면 backend에 하나뿐인 attention metadata가 덮인다 → 재개 때 다시 세워야 하고, 그 인자(reinit_attn_backend)를 현 실행 경로가 넘기지 않는다. 시간 <b>미측정</b>. (가): 반복마다 원래 세우므로 추가 없음.",
     "layerspan 보고서 1단계 추가 제약 ②(tp_worker.py:545–547, hybrid_linear_attn_backend.py:735–737)", "[유도] 코드 읽기 · 시간 미측정"],
    ["섞인 반복 고정비 f (decode와 한 반복에 섞을 때)",
     "층 일부만 남은 chunk는 decode 토큰과 같은 forward에 넣을 수 없다(decode는 56층을 다 지나야 한다) → (나)의 정지 구간에 도는 decode는 decode만 하는 반복이고, f는 (나)의 정지 비용 성분이 아니다. "
     "f는 정지 성분이 아니다. chunk와 decode를 섞는 경로(mixed chunk)의 비용으로, (가)형 기준선의 값이며 (나)의 chunk 축이 mixed chunk를 켜면 (나) 자신의 비용도 된다(범위 감사 r1 2(b)). 값: " +
     ", ".join(f"nr{nr} [{f_by_nr[nr][0]:.2f}, {f_by_nr[nr][1]:.2f}]" for nr in (1, 8, 16, 32, 56)) +
     f" (단위 없음, a0 = {K['a0_ms']:.2f} ms의 배수 → f·a0 ≈ " + ", ".join(f"{out['q11_f_times_a0_ms'][nr][0]:.0f}" for nr in (1, 8, 16, 32, 56)) + " ms).",
     "CG_RESULT.json Q11(F_IMPRECISE, 집단당 반복 1회, ITER_SYNC 닫힌 배치)", "[측정] 기술값 · 'f ≈ 6'·'decoder 수에 비례'를 모형 사실로 쓰지 않음(VERDICT 금지 6)"],
    ["재계산",
     "세 방식 모두 상태를 붙잡아 두면 0. (나)에서 activation을 버리면 chunk 시작부터 앞 ℓ층을 다시 해야 하는데, 앞 층 Mamba 상태가 이미 갱신돼 있어 되돌리기 사본 없이는 불가. (다)에서 버리면 prompt 전체의 앞 ℓ층.",
     "위 두 행에서 따라 나옴", "[유도]"],
]

# 표 2: 대기
wait_rows = []
for L in LENS:
    r = R[L]
    wait_rows.append([cut(L), "(가) chunk 8,192 (현 preempt 엔진)", f"{ms(r['ga_g5'][1])} / {ms(r['ga_g5'][0])}", f"{ms(r['ga_ma'][1])} / {ms(r['ga_ma'][0])}",
                      "있음: 정지는 chunk 경계" + (" (8k는 chunk 하나 = prompt 전체라 prefill 도중 정지 불가)" if L == C else ""), "식 [유도] · M-a 맞춤 [유도]"])
    wait_rows.append([cut(L), "(나) 2차원 격자 chunk 8,192 × 층", "—", f"{ms(r['na_ma'][1])} / {ms(r['na_ma'][0])}  (s2 맞춤 {ms(r['na_s2'][1])} / {ms(r['na_s2'][0])})",
                      "없음: 한 층씩 발행하는 엔진이 필요", "[유도] 맞춤 외삽 · chunk 단위 층 시간 미측정"])
    wait_rows.append([cut(L), "(다) layer span (PD-mux)", "—", f"{ms(r['da_meas'][1])} / {ms(r['da_meas'][0])}",
                      f"없음: 현 루프는 남은 prefill 전체(64k, M-a 세 칸: 56층 발행 ≤ {max(v['issue_span_max'] for v in lt['issue_lead_64k_s'].values()):.2f} s, GPU 실행 {min(v['gpu_s_min'] for v in lt['issue_lead_64k_s'].values()):.1f}–{max(v['gpu_s_max'] for v in lt['issue_lead_64k_s'].values()):.1f} s [측정])",
                      "층 시간 [측정, 인용 불가]"])

# 표 3: 정지 1회의 대가 vs 대기 (산수만)
cmp_rows = []
for L in (32768, 65536):
    r = R[L]
    cmp_rows.append([cut(L), f"{ms(r['ga_g5'][1])} → {ms(r['na_ma'][1])}", f"{ms(r['ga_g5'][0])} → {ms(r['na_ma'][0])}",
                     f"+1 반복 ≈ c0 {K['c0_ms']:.1f} ms (+ metadata 재초기화 미측정 + 층 사이 GPU 대기 미측정)",
                     f"+{mb(K['act_chunk_B'])} MB / 정지 요청 1개"])

small_rows = [[cut(x["L"]), f"{x['chunk']:,}", x["iters"], f"+{x['extra_iters_vs_8192']}", f"{x['extra_c0_ms']:,.0f}",
               "—" if x["nr0_pF_ms"] is None else f"{x['nr0_pF_ms']:.1f}", f"{ms(x['max_wait'])} / {ms(x['mean_wait'])}"] for x in small]

fitres = [[cut(L)] + [f"{fit_resid[L][t]:+.1f}" for t in "MFA"] for L in LENS]

CSS = ("body{font-family:system-ui,'Noto Sans KR',sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;line-height:1.6;color:#1a1a1a}"
       "table{border-collapse:collapse;margin:.8em 0 1.4em;font-size:.92em}td,th{border:1px solid #bbb;padding:.35em .6em;vertical-align:top;text-align:left}"
       "th{background:#f0f0f0}.lab{background:#fff4d6;border:1px solid #e0c060;padding:.6em 1em}h2{margin-top:1.8em;border-bottom:1px solid #ddd}code{background:#f4f4f4;padding:0 .2em}")

doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>2차원 격자 확인 ① 층 경계 정지·재개 비용 (2026-12-20)</title><style>{CSS}</style></head><body>
<h1>2차원 격자 확인 ① — 층 경계 정지·재개 비용 (2026-12-20)</h1>
<p class="lab"><b>CPU · 미감사 · 인용 불가.</b> GPU 실행 0, 새 측정 0. 기존 자료를 다시 읽고 조합했다. [유도] 값은 서빙 이득이 아니며 투자 관문으로도 아직 쓰지 않는다(게이트 1).
층 시간 M-a는 실측 1회(GPU 1장, 전력 한도 클럭)이고 인용 불가, layerspan 보고서는 미감사다. 모델 = Nemotron-Nano-9B-v2-Base(<code>analytic_terms.nano9b_v2</code>, {html.escape(at.VERSION)}).
대상 결정: <code>DECISION_2026-12-19_prefill_unit.md</code>(실행 단위 = (나) 2차원 격자, 확인은 G5 뒤).</p>

<h2>결론</h2>
<ol>
<li><b>같은 GPU에서 멈추고 이어 가는 경우</b>, 층 경계 정지가 chunk 경계 정지보다 더 드는 것은 네 가지다: (1) chunk의 hidden + residual {mb(K['act_chunk_B'])} MB를 정지 동안 붙잡아 둠 [유도], (2) 반복 1회 추가(후보 c0 {K['c0_ms']:.1f} ms, 분해 미측정), (3) 재개 때 attention metadata 다시 세우기(미측정, 현 경로에 인자 없음), (4) 한 층씩 발행할 때의 층 사이 GPU 대기(미측정). 재계산은 0이고 KV·Mamba 상태는 옮기지 않는다.</li>
<li>대가로 줄어드는 것은 멈출 수 있을 때까지의 대기다: 32k·64k에서 최대 약 {ms(R[32768]['ga_g5'][1])}·{ms(R[65536]['ga_g5'][1])} ms(chunk 하나) → 약 {ms(R[32768]['na_ma'][1])}·{ms(R[65536]['na_ma'][1])} ms(칸 하나) [유도]. 64k의 (나) 최대는 마지막 chunk의 attention 층이고(layerspan 표의 26 ms는 가운데 chunk 값), 앞 prefix 길이에 따라 커진다는 가설에 기댄다.</li>
<li><b>지금 정할 수 있는 것</b>: 성분 목록, 바이트(길이와 무관한 {mb(K['act_chunk_B'])} MB 대 layer span의 길이 비례), 재계산 0, f가 (나)의 정지 성분이 아니라는 점. <b>측정이 필요한 것</b>: (2)의 실제 값, (3), (4), 그리고 prefix가 긴 chunk의 층 시간.</li>
<li><b>층 축 자료가 없다(범위 감사 r1 2(c) 정정: "어긋나는 자료 없음"은 부재 증거라 쓰지 않는다).</b> 미측정 칸 (4) 층 단위 발행의 층 사이 GPU 대기는 정지 1회당 비용이 아니라 층 단위 판정을 켜 두는 동안 모든 prefill이 내는 상시 비용이며, M-a의 64k 56층 발행 시간(solo 0.64 s, co64 1.12 s, 층당 약 11–20 ms; PD-mux 루프 값이라 (4)의 측정은 아님)이 (나) 칸의 층 GPU 시간(MLP 9.4·Mamba 23 ms)과 같은 크기임을 시사한다. 다만 (나)의 대기 이득은 한 번에 한 층(또는 몇 층)만 발행하는 엔진을 전제하며, 현 엔진 둘 다 그 형태가 아니다(표준 스케줄러는 chunk 단위, PD-mux 루프는 앞서 발행·chunked prefill 금지).</li>
<li>단위 정정 하나: G5 Q11의 f(nr1 2.2 … nr56 20.0)는 <b>ms가 아니라 a0({K['a0_ms']:.2f} ms)의 배수</b>다(PREREG §3-5 정의, <code>cg_analyze.py</code> m_group_probes). ms로 바꾸면 f·a0 ≈ {', '.join(f"{out['q11_f_times_a0_ms'][nr][0]:.0f}" for nr in (1, 8, 16, 32, 56))} ms. <code>tracks/preemptsim.md:16</code>의 "2.2–20 ms"는 단위 표기가 틀렸다(판정·라벨은 불변).</li>
</ol>

<h2>1. 성분표</h2>
<p>같은 GPU에서 멈춘 채 두었다가 이어 가는 경우(layerspan 보고서의 처분 (a))만 본다. 다른 GPU로 옮기는 경우의 전송 바이트·대기는 layerspan 보고서 2단계에 있고 여기서 다시 내지 않는다.</p>
{tbl(["성분", "값 (가)/(나)/(다)", "출처", "등급"], comp)}

<h2>2. 멈출 수 있을 때까지의 대기 (ms, 최대 / 평균)</h2>
<p>평균은 정지 요청이 prefill 시간 축에 균일하게 도착한다는 가정의 Σt²/(2Σt)이다(M-a <code>lt_derive.py</code>와 같은 식). 108 SM·decode 동거 없음. (가)의 "식" 열은 G5 config의 F(x) − F(x0) + c0(Q1 재개 덩어리 {out['q1']:.3f}배, Q2 32k–64k {min(out['q2'].values()):.3f}–{max(out['q2'].values()):.3f}배로 닫힌 배치·ITER_SYNC에서 식 안).
층 시간 열은 M-a 3점 맞춤(Mamba·MLP 토큰 비례, attention a1·L + a2·L²)이며, chunk의 attention은 전체 식의 차 a1·C + a2·(x² − x0²)로 둔 [가설]이다.</p>
{tbl(["길이", "방식", "식 (G5 config)", "층 시간 (M-a 맞춤)", "현 엔진에서 그 대기가 실현되는가", "등급"], wait_rows)}
<p>M-a 맞춤의 잔차(%, 맞춤 ÷ 측정 − 1): attention이 3점에 두 모수라 완전히 맞지 않는다.</p>
{tbl(["길이", "Mamba", "MLP", "attention"], fitres)}
<p>64k의 (나) 최대 {ms(R[65536]['na_ma'][1])} ms는 마지막 chunk(57,344–65,536)의 attention 층이다. 같은 칸의 Mamba는 {ms(FIT['ma']['M'] * C)} ms. 32k에서도 마지막 chunk에서는 attention이 Mamba보다 길다({ms(R[32768]['na_lastchunk_max_ma'])} ms). M-a는 prompt 전체를 한 번에 넣은 실행만 쟀고 prefix가 긴 chunk의 층 시간은 재지 않았다.</p>

<h2>3. 정지 1회의 대가와 줄어드는 대기 (산수만, 비교 판정 아님)</h2>
{tbl(["길이", "최대 대기 (가) → (나) ms", "평균 대기 (가) → (나) ms", "(나) 정지 1회 추가 시간", "(나) 정지 1회 추가 메모리"], cmp_rows)}
<p>이 표는 두 양을 나란히 놓을 뿐이다. 정지가 몇 번 일어나는지, 줄어든 대기가 SLO에 어떻게 이어지는지는 정책·부하에 달렸고 여기서 계산하지 않는다.
닫힌 배치 측정의 참고값: chunk 경계 양보(yield) 1회가 L prefill 전체에 더한 시간은 28–40 ms(작은 L chunk 반복 하나 + 2-seq 배치, Job-2 식 의존) [측정, <code>GATE_RESULT_pg_2026-12-14.txt:41</code>] — 반복 하나가 늘 때의 크기가 c0 한 개보다 클 수 있음을 보여 주는 자료다.</p>

<h2>4. 참고: (가)에서 chunk를 줄여 대기를 줄이면 (식 [유도])</h2>
<p>(가)도 chunk를 줄이면 대기가 준다. 대신 정지가 없어도 모든 prefill이 반복을 더 쓴다. 2차원 격자도 층 단위 발행을 켜 두는 한 미측정 칸 (4)의 상시 비용을 낼 수 있으므로 "대가를 정지할 때만 낸다"고 쓰지 않는다(범위 감사 r1 2(d)). nr0 측정 − 식 값은 집단당 1회 기술값이라 c0 분해에 쓰지 않는다. prefill만 하는 작은 덩어리의 측정 − 식 값(G5 Q11 nr = 0, 기술값)을 함께 둔다.</p>
{tbl(["길이", "chunk", "반복 수", "8,192 대비 추가 반복", "추가 반복 × c0 (ms)", "그 c의 측정 − 식 (ms, nr0)", "최대 / 평균 대기 (ms)"], small_rows)}
<p>SLO 재생 결과(<code>results/preempt_sim_slo/RESULT_SLO_2026-12-16.html</code> 1절·4절 작은 chunk 표)는 2,048·1,024 chunk 행에 이 추가 비용을 넣지 않았다고 스스로 적었다("작은 chunk의 추가 비용이 모형에 없어 낙관적인 값", :6). 위 nr0 열이 그 빈칸의 첫 측정 근사지만 집단당 반복 1회의 기술값이다.</p>

<h2>5. 지금 정할 수 있는 것 / 측정이 필요한 것</h2>
<p><b>지금 정할 수 있는 것</b> [유도, 미감사]</p>
<ul>
<li>층 경계 정지의 비용 성분 목록(1절)과, 같은 GPU에서는 상태 이전·재계산이 0이라는 점.</li>
<li>정지 때 붙잡는 activation: (나)는 길이와 무관한 {mb(K['act_chunk_B'])} MB, (다)는 길이 비례(64k {mb(R[65536]['held_da'])} MB).</li>
<li>섞인 반복 고정비 f는 (나)의 정지 비용 성분이 아니다(부분 chunk를 decode와 같은 forward에 섞을 수 없음). f는 (가)형 섞기 기준선 쪽 값이다.</li>
<li>(나)의 대기 이득은 발행 앞섬을 층 단위로 묶는 엔진을 전제한다 — 이것은 비용이 아니라 엔진 작업 범위다.</li>
</ul>
<p><b>측정이 필요한 것</b></p>
<ul>
<li>(2) 반복 1회 추가의 실제 시간 — c0를 반복 몫과 층 몫으로 나누는 값.</li>
<li>(3) 재개 때 metadata 다시 세우는 시간.</li>
<li>(4) 발행 앞섬을 1–몇 층으로 묶었을 때 층 사이 GPU 대기.</li>
<li>prefix가 긴 chunk(예: 57,344 + 8,192)의 층별 시간 — (나) 최대 대기의 근거.</li>
</ul>
<p><b>그것을 닫는 최소 측정(한 문단).</b> GPU 1장, Nano, 108 SM, decode 동거 없음, 닫힌 배치에서 32k·64k prompt를 chunk 8,192로 prefill하되, 마지막 chunk 하나만 층 ℓ ∈ {{14, 28, 42}}에서 둘로 갈라 두 반복으로 실행하는 변형과 가르지 않는 대조를 같은 boot 안에서 번갈아 각 n ≥ 10회 돌린다(갈림 사이에 다른 요청 없음 / decode 1반복 끼움 두 경우). 재는 것은 L prefill 전체 시간의 차(= 정지 1회의 추가 시간, metadata 재초기화 포함), 가른 반복 각각의 GPU 구간, 층 사이 GPU 빈 시간, 출력 토큰 일치다. 이 변형은 표준 스케줄러에 층 단위 split forward를 넣는 엔진 작업이 먼저 필요하므로, 측정 설계는 그 작업 범위가 정해진 뒤 별도 사전등록으로 한다.</p>

<h2>6. (나) 결정과의 대조</h2>
<ul>
<li>판단 불가(범위 감사 r1 2(c)(d)): 층 경계 정지의 추가 비용 후보(반복 1회 ≈ c0 {K['c0_ms']:.1f} ms, 닫힌 배치 양보 참고값 28–40 ms)는 줄어드는 최대 대기(약 1.0–1.2 s → 26–51 ms)보다 한 자릿수 이상 작지만 [유도], 미측정 칸 (4)는 정지당이 아닌 상시 비용이라 이 "정지당 비용 대 대기" 비교 틀 자체가 (나)를 판정하지 못한다. (3)(4)는 측정이 필요하다.</li>
<li>주의할 자료: 64k 마지막 chunk에서는 (나)의 대기 단위가 Mamba가 아니라 attention 층이 된다는 [유도](M-a의 64k 전체 prompt attention 233.7 ms가 Mamba보다 긴 것과 같은 방향). 길이가 길수록 (나)의 최대 대기가 늘어난다(layerspan 124k 가운데 chunk 50 ms와 같은 경향).</li>
<li>쓰지 않는 문장: "(나)가 (가)·(다)보다 낫다", "층 경계 정지 비용은 c0다", "정지·재개 비용은 서빙 이득을 지우지 않는다"(VERDICT 금지 1), "f ≈ 6"(금지 6), 층 시간을 서빙 이득으로 쓰는 문장(M-a 금지).</li>
</ul>

<h2>출처</h2>
<ul>
<li>layerspan 보고서(미감사): <code>../prefill-layer-alloc-layerspan/reports/layerspan_xfer_2026-12-16/REPORT_layerspan_2026-12-16.html</code> 1단계(코드 줄), 2단계 표; <code>s2_disposition.py:9–16, :42–46</code>; <code>s2_disposition.json</code> layer_fit_108.</li>
<li>M-a(실측 1회·인용 불가): <code>../prefill-layer-alloc-layerspan/workspace/engine-port/results/layer_time/runs/pdmux-layer-time-72c51a5-20261216062056/ANALYSIS.json</code>, <code>result_2026-12-17/LT_DERIVED.json</code>(issue_lead_64k_s), RESULT 주의 5, 감사 <code>AUDIT_result_r1_r2_2026-12-17.md</code>.</li>
<li>G5(봉인 분석·감사 r1): <code>results/preempt_engine/cg_runs/pdmux-preempt-engine-180cd92-20261219160505/analysis/CG_RESULT.json</code> Q1·Q2·Q11; <code>VERDICT_costgate_result_r1_2026-12-20.md</code>(금지 문장 준수); 식 <code>preempt_config_nano_costgate_2026-12-18.json</code>, <code>ps_engine.py:107–108</code>; f 정의 <code>PREREG_COSTGATE_GATE_rev1_2026-12-19.html</code> §3-5(:172).</li>
<li>정지·재개: <code>tracks/preemptsim.md:10</code>, <code>results/preempt_engine/GATE_RESULT_pg_2026-12-14.txt:39–41</code>.</li>
<li>SLO 재생: <code>results/preempt_sim_slo/RESULT_SLO_2026-12-16.html</code>:6, :19.</li>
<li>재현: <code>python3 -I results/preempt_sim/check_2d_grid_layer_stop.py</code> → 같은 폴더 <code>CHECK_2d_grid_layer_stop_2026-12-20.json</code>·<code>.html</code>.</li>
</ul>
</body></html>
"""

json.dump(out, open(os.path.join(H, "CHECK_2d_grid_layer_stop_2026-12-20.json"), "w"), ensure_ascii=False, indent=1, default=float)
open(os.path.join(H, "CHECK_2d_grid_layer_stop_2026-12-20.html"), "w").write(doc)
for r in rows:
    print(r["L"], "ga_g5", [round(x, 1) for x in r["ga_g5"]], "ga_ma", [round(x, 1) for x in r["ga_ma"]], "na_ma", [round(x, 1) for x in r["na_ma"]],
          "na_s2", [round(x, 1) for x in r["na_s2"]], "da_meas", [round(x, 1) for x in r["da_meas"]], "held_na MB", round(r["held_na"] / 1e6, 1), "held_da MB", round(r["held_da"] / 1e6, 1), file=sys.stderr)
print(out["const"], FIT, fit_resid, file=sys.stderr)
