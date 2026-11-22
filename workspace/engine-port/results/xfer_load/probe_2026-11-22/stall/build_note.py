#!/usr/bin/env python3
"""Builds NOTE_arrival_stall_2026-11-22.html from the raw analysis files (all numbers in the tables come from files; text claims are in this script).  REFERENCE ONLY."""
import collections, gzip, json, re, statistics as st, sys
from pathlib import Path
P = Path(__file__).resolve().parent.parent
RAW = P / "raw"
A = {k: json.load(open(RAW / f"stall_{k}" / "analysis.json")) for k in ("disagg_d1", "unified_u1", "disagg_tw2_t1", "disagg_d2")}


def by(rows, key=lambda r: (r["kind"], r["L"]), phase=None):
    out = collections.defaultdict(list)
    for r in rows:
        if phase and r["phase"] != phase:
            continue
        out[key(r)].append(r)
    return out


def med(v): return st.median(v) if v else None
def f1(x): return "–" if x is None else f"{x:.1f}"
def rng(v, nd=0): return "–" if not v else f"{st.median(v):.{nd}f} ({min(v):.{nd}f}–{max(v):.{nd}f})"
def vals(rs, k): return [r[k] for r in rs if r.get(k) is not None]


def table(head, rows, cls=None):
    h = "<tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    b = "".join("<tr>" + "".join((f'<td class="l">{c}</td>' if i == 0 else f"<td>{c}</td>") for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f"<table>{h}{b}</table>"


# ---- 1. length table (disagg d1, phase len, decode server only, no prefill)
g = by(A["disagg_d1"]["rows"], phase="len")
order = [("accepted", L) for L in (1024, 4096, 8192, 16384, 32768, 65536)] + [("rejected_overlen", L) for L in (70000, 100000, 200000)]
t1 = []
for k in order:
    rs = g[k]
    t1.append([f"{'수용(KV 없이 대기)' if k[0]=='accepted' else '거부(컨텍스트 초과)'} · {k[1]:,}", len(rs), f"{med(vals(rs,'bytes'))/1e3:.0f}", rng(vals(rs, "stall_ms_median")), rng(vals(rs, "enter_delay_ms")),
               rng(vals(rs, "loop_lag_max_ms")), f"{med(vals(rs,'burst_chunks_median')):.0f}", f"{med(vals(rs,'n_stalled_streams')):.0f}/8", f"{med(vals(rs,'loss_ms_median')):.1f}"])
fits = A["disagg_d1"]["fits"]
def fitrow(n, k):
    x = fits[f"{n}:{k}"]; return f"{x['slope_ms_per_1k']:.2f}", f"{x['intercept_ms']:.1f}", f"{x['r2']:.3f}", x["n"]
t1f = [[lab] + list(fitrow(n, k)) for lab, n, k in (("배경 스트림 정지(8개 중앙값)", "accepted_ids", "stall_ms_median"), ("핸들러 진입까지(t_enter − t_send)", "accepted_ids", "enter_delay_ms"),
                                                    ("이벤트 루프 지연 최대", "accepted_ids", "loop_lag_max_ms"),
                                                    ("(수용+거부 합) 정지", "accepted+rejected_ids", "stall_ms_median"), ("(수용+거부 합) 루프 지연", "accepted+rejected_ids", "loop_lag_max_ms"))]
# ---- 2. py-spy
def spy(f):
    c = collections.Counter(); tot = 0
    for ln in open(f):
        stck, _, n = ln.rstrip("\n").rpartition(" "); n = int(n); tot += n
        if "APIRoute.handle" in stck:
            c["route"] += n
            if "ModelField.validate" in stck: c["validate"] += n
            elif "json/decoder" in stck or "Request.json" in stck: c["json"] += n
            elif "send_pyobj" in stck: c["send"] += n
            else: c["other"] += n
    return c, tot
sp = {nm: spy(RAW / "stall_disagg_d1" / f"pyspy_{nm}_main.raw") for nm in ("base", "a32k", "r100k")}
t2 = []
for nm, lab in (("base", "배경만(도착 없음), 12 s"), ("a32k", "32k 수용 도착 5회, 12 s"), ("r100k", "100k 거부 도착 5회, 12 s")):
    c, tot = sp[nm]; r = c["route"]
    t2.append([lab, tot, r, f"{c['validate']} ({100*c['validate']/r:.0f}%)" if r else "0", f"{c['json']} ({100*c['json']/r:.0f}%)" if r else "0", c["send"], c["other"]])
def total_samples(f): return sum(int(l.rstrip().rpartition(" ")[2]) for l in open(f))
t2b = [[proc, *(total_samples(RAW / "stall_disagg_d1" / f"pyspy_{nm}_{proc}.raw") for nm in ("base", "a32k", "r100k"))] for proc in ("main", "sched", "detok")]
# ---- 3. in-server decomposition d2
g2 = by(A["disagg_d2"]["rows"])
t3 = []
for k in sorted(g2, key=lambda k: k[1]):
    rs = g2[k]
    fv = lambda name: [r["fn_ms"].get(name, 0) for r in rs]
    t3.append([f"{k[0]} · {k[1]:,}", len(rs), rng(vals(rs, "enter_delay_ms")), rng(vals(rs, "loop_lag_max_ms")), rng(fv("ModelField.validate")), rng(fv("starlette.Request.json(wall, incl. body)")),
               rng([r["fn_ms"].get("TokenizerManager._send_one_request", 0) for r in rs], 1)])
ratios = []
for r in A["disagg_d2"]["rows"]:
    if r["L"] >= 32768:
        f = r["fn_ms"]; ratios.append(((f.get("ModelField.validate", 0) + f.get("starlette.Request.json(wall, incl. body)", 0)) / r["loop_lag_max_ms"],
                                       f.get("ModelField.validate", 0) / r["loop_lag_max_ms"], f.get("starlette.Request.json(wall, incl. body)", 0) / r["loop_lag_max_ms"]))
expl = med([x[0] for x in ratios]); expl_min = min(x[0] for x in ratios); expl_max = max(x[0] for x in ratios)
# ---- 4. standalone validate
txt = open(RAW / "stall_intake_cost_server_venv.txt").read().splitlines()
t4 = []
for ln in txt:
    m = re.match(r"L=\s*(\d+) body=\s*([\d.]+) kB\s+json.loads ([\d.]+) ms\s+validate\(mini\) med ([\d.]+) max [\d.]+ ms\s+validate\(mini List\[int\] only\) med ([\d.]+) ms\s+validate\(real, as FastAPI: from_attributes\) med ([\d.]+)", ln)
    if m: t4.append([f"{int(m[1]):,}", m[2], m[3], m[4], m[5], m[6]])
# ---- 5. unified
gu = by(A["unified_u1"]["rows"])
t5 = []
for k in order:
    if k in gu:
        rs = gu[k]
        t5.append([f"{'수용' if k[0]=='accepted' else '거부'} · {k[1]:,}", len(rs), rng(vals(rs, "stall_ms_median")), rng(vals(rs, "enter_delay_ms")), rng(vals(rs, "loop_lag_max_ms")),
                   rng(vals(rs, "health_max_ms")), f"{med(vals(rs,'loss_ms_median')):.1f}"])
# ---- 6. text vs ids (d1, phase text)
gt = by(A["disagg_d1"]["rows"], key=lambda r: (r.get("mode", "ids"), r["L"]), phase="text")
t6 = []
for k in sorted(gt, key=lambda k: (k[1], k[0])):
    rs = gt[k]
    tk = [r["fn_ms"].get("TokenizerManager._tokenize_one_request(wall)", 0) for r in rs]
    t6.append([f"{'text' if k[0]=='text' else 'input_ids'} · {k[1]:,}", len(rs), f"{med(vals(rs,'bytes'))/1e3:.0f}", rng(vals(rs, "stall_ms_median")), rng(vals(rs, "enter_delay_ms")), rng(tk), rng(vals(rs, "loop_lag_max_ms"))])
# ---- 7. tw2
g7 = by(A["disagg_tw2_t1"]["rows"])
t7 = []
for k in order:
    rs = g7[k]
    t7.append([f"{k[0]} · {k[1]:,}", len(rs), " ".join(str(int(x)) for x in vals(rs, "n_stalled_streams")), rng(vals(rs, "stall_ms_max")), rng(vals(g[k], "stall_ms_max"))])
# ---- 8. prefill server (d1 health_prefill)
arr = [json.loads(x) for x in open(RAW / "stall_disagg_d1" / "arrivals.jsonl") if '"health_prefill"' in x]
ins = [json.loads(x) for x in open(RAW / "stall_disagg_d1" / "instr_prefill.jsonl")]
hp = [json.loads(x) for x in open(RAW / "stall_disagg_d1" / "health_prefill.jsonl")]
pv = sorted((b - a) / 1e6 for a, b, _ in hp)
t8 = []
for L_ in (32768, 100000):
    rs = [a for a in arr if a["L"] == L_]
    ent, lag, poll = [], [], []
    for a in rs:
        ts = a["t_send_ns"]
        e = [x for x in ins if x["ev"] == "enter" and x["rid"] == a["rid"][:24]]
        ent.append((e[0]["t"] - ts) / 1e6)
        lag.append(max([x["lag_ms"] for x in ins if x["ev"] == "lag" and ts - 1e7 <= x["t"] <= ts + 3e8] or [0]))
        poll.append(max((b - a_) / 1e6 for a_, b, _ in hp if ts - 5e7 <= a_ <= ts + 3e8))
    t8.append([f"{L_:,} ({'수용' if L_ < 66000 else '거부'})", len(rs), rng(ent), rng(lag), rng(poll)])
poll_base = f"중앙값 {med(pv):.2f} ms, p99 {pv[int(.99*len(pv))]:.2f} ms (n={len(pv)})"

CSS = open(P / "NOTE_probe_2026-11-22.html").read().split("<style>")[1].split("</style>")[0]
html = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>도착 정지 원인 프로브 노트 2026-11-22 (참고값·측정 아님)</title><style>{CSS}</style></head><body>
<h1>긴 요청 도착 시 토큰 전달 정지 — 원인 프로브 (2026-11-22)</h1>
<div class="warn"><b>참고값·측정 아님.</b> VESSL Workspace <code>pdmux-disagg</code>(A100-SXM ×2, 호스트 main-wsp-0wi0wa3c075o, 드라이버 580.178.04, SM 클럭 고정 불가)에서 한 원인 프로브다. Job이 아니고 대조 arm·봉인·사전등록이 없다. 이 문서의 수치는 인용 금지이며 설계 입력·한계 서술에만 쓴다. 부팅은 4회(분리 3: d1·tw2_t1·d2, 통합 1: u1; 같은 Nano 실가중치, 서버 인자는 xl_spec.server_argv 그대로 + 아래 표시한 변경). 부팅 간 반복 없음. Job 제출·이미지 빌드·push 없음. 엔진 코드 수정 없음 — <code>sgl_wrap.py</code>가 메서드를 <b>감싸서</b>(타이머·루프 지연 감시) <code>sglang.launch_server</code>를 그대로 실행한다(감싼 서버의 오버헤드는 측정하지 않았다).</div>

<h2>0. 결론 한 장</h2>
<div class="ok"><b>원인 = HTTP·tokenizer manager 프로세스(= <code>launch_server</code> 메인 프로세스)의 이벤트 루프가, 도착한 요청 본문을 FastAPI가 pydantic으로 검증하는 동안 길이에 비례해 막힌다.</b>
함수: <code>fastapi/_compat/v2.py:182 ModelField.validate → pydantic TypeAdapter.validate_python</code> (대상 = <code>GenerateReqInput</code>, 필드 <code>input_ids: Optional[Union[List[List[int]], List[int]]]</code>, <code>io_struct.py:137</code>)이 이벤트 루프 지연의 <b>{100*med([x[1] for x in ratios]):.0f}%</b>, 같은 경로의 <code>starlette Request.json</code>(본문 수신 + <code>json.loads</code>)이 <b>{100*med([x[2] for x in ratios]):.0f}%</b>(32k·64k·100k 도착 {len(ratios)}회, 합 중앙값 <b>{100*expl:.1f}%</b>, 범위 {100*expl_min:.0f}–{100*expl_max:.0f}%). 미설명 잔여 ≈ {100*(1-expl):.1f}%(1–4 ms: h11 헤더 파싱·라우팅 등 감싸지 않은 부분; 측정 안 함).
<ul><li>길이에 선형: 기울기 약 <b>1.1–1.3 ms / 1k 토큰</b>, 절편은 배경 1 step(14 ms) (§1).</li>
<li>scheduler·GPU·KV·전달·분리 모드와 <b>무관</b>: 컨텍스트 초과로 <b>거부되는</b> 요청(스케줄러·GPU에 닿지 않음)도 같은 크기로 막고(§1), 통합 서버에서도 재현되며(§3), prefill 서버의 이벤트 루프도 같은 만큼 막힌다(§6). 토큰 손실 ≈ 0(§7).</li>
<li>접수 경로 일반 문제다(SGLang HTTP 접수). 분리 모드 decode 고유가 아니다.</li>
<li><b>회피하는 공개 서버 설정은 찾지 못했다.</b> <code>--tokenizer-worker-num 2</code>는 정지를 같은 worker에 붙은 스트림으로 한정할 뿐 없애지 못한다(8개 중 1–7개가 멈춤, §5). <code>text</code>로 보내면 더 나쁘다(§4). 배치 토크나이저 옵션은 text 경로 전용(코드 확인, 시험 안 함).</li></ul></div>

<h2>1. 정지 길이 vs 입력 길이 (질문 A1)</h2>
<p>배경 decode 8건(입력 128, 출력 4000) 위에서 별도 프로세스가 <b>decode 서버에만</b> 요청 1건을 보낸다(<code>bootstrap_*</code> 포함 → 수용된 요청은 KV가 오지 않아 대기, 2 s 뒤 <code>/abort_request</code>). 길이 6개 × 6회(수용) + 컨텍스트(66560) 초과 3개 길이 × 5회(거부) = 51회 무작위 순서, 3.5 s 간격, 배경은 에폭마다 갱신(raw/stall_disagg_d1/bg_len). 정지 = 도착 순간 [t−50 ms, t+600 ms]에서 스트림이 chunk를 못 받은 가장 긴 시간의 8개 스트림 중앙값(정상 step 14.1 ms 한 번 포함). 루프 지연 = 서버 안 asyncio 1 ms 타이머의 지연(3 ms 이상만 기록). 핸들러 진입 = <code>TokenizerManager.generate_request</code> 진입 시각 − 클라이언트 전송 시각(같은 CLOCK_MONOTONIC).</p>
{table(["셀(길이=토큰)","n","본문 kB","정지 ms 중앙(최소–최대)","핸들러 진입까지 ms","루프 지연 최대 ms","따라잡기 chunk 수(&lt;5 ms 간격)","멈춘 스트림","손실 ms(중앙)"], t1)}
<p class="note">따라잡기: 정지 뒤 밀린 토큰이 chunk 하나에 토큰 1개씩, 5 ms 미만 간격으로 몰려오는 chunk 수. 손실 ms = [t−0.5 s, t+1.5 s]에서 (도착 전 속도로 기대한 토큰 − 받은 토큰) × step — 길이와 무관하게 약 2 ms(≈ 0.15 토큰)이고 정지(15–234 ms)와 상관이 없다.</p>
<p>선형 적합(수용 36회 / 수용+거부 51회, 최소제곱; 단위 ms per 1k 토큰):</p>
{table(["대상","기울기(ms/1k)","절편(ms)","r²","n"], t1f)}

<h2>2. 어느 프로세스·함수인가 (질문 A2)</h2>
<p>세 프로세스(메인=HTTP·tokenizer manager, <code>sglang::scheduler</code>, <code>sglang::detokenizer</code>)를 <code>py-spy record -r 400 --nonblocking -f raw</code>로 동시에 12 s씩 3번 기록(배경 8건 위; 도착 없음 / 32k 수용 5회 / 100k 거부 5회). 샘플 수는 요청 속도(400 Hz)보다 훨씬 적어(메인 프로세스는 대부분 이벤트 루프 대기 한 프레임) <b>시간으로 환산하지 않고 비율만</b> 쓴다.</p>
{table(["기록","메인 프로세스 총 샘플","그중 라우트 핸들러(<code>APIRoute.handle</code>) 아래","⊃ <code>ModelField.validate</code>(pydantic)","⊃ json 디코드","⊃ <code>send_pyobj</code>","⊃ 그 외"], t2)}
<p>도착이 없으면 라우트 핸들러 샘플이 0이고, 도착이 있으면 그 샘플 중 대부분이 <code>fastapi/_compat/v2.py:182 ModelField.validate → TypeAdapter.validate_python</code>(pydantic/type_adapter.py:441) 안이다. 다른 두 프로세스의 총 샘플:</p>
{table(["프로세스","도착 없음","32k 수용 5회","100k 거부 5회"], t2b)}
<p>scheduler는 도착 구간에 새 함수가 늘지 않는다(차이는 수용 요청이 KV를 기다리며 <code>DecodeTransferQueue.pop_transferred</code>를 폴링하는 샘플 약 23개뿐이고 100k 거부 때는 0) — 막힌 것이 아니다. detokenizer는 <code>recv_pyobj</code> 대기가 전부(샘플 130–131, 차이 없음).</p>
<p><b>서버 안 직접 계측</b>(<code>sgl_wrap.py</code>가 <code>ModelField.validate</code>·<code>Request.json</code>·<code>Request.body</code>를 감쌈; 별도 부팅 d2, 도착 16회):</p>
{table(["셀","n","핸들러 진입까지 ms","루프 지연 최대 ms","<code>ModelField.validate</code> ms","<code>Request.json</code>(본문 수신+json.loads) ms","핸들러 안 <code>_send_one_request</code>(pickle+zmq send) ms"], t3)}
<p>핸들러 안(<code>normalize_batch_and_arguments</code>, <code>_validate_one_request</code>, <code>_create_tokenized_object</code>, <code>_send_one_request</code>)은 합쳐 1–3 ms로 길이에 거의 무관하다. 후보로 지목됐던 <code>log_received_request</code>는 <code>--log-requests</code>를 켜지 않아 꺼져 있고, <code>--enable-request-time-stats-logging</code>은 요청 완료 시 줄을 쓸 뿐 접수 구간에 시간을 쓰지 않았다(감싼 함수 기록에 없음).</p>
<h3>서버 venv에서 실제 <code>GenerateReqInput</code> 검증 시간 (<code>intake_cost.py</code>, 서버 서비스가 꺼진 Workspace, pydantic 2.13.4, py3.12)</h3>
{table(["길이","본문 kB","json.loads ms","축소 dataclass(같은 Union) 검증 ms","축소(<code>List[int]</code>만) ms","실제 클래스(FastAPI와 같은 <code>from_attributes</code>) ms"], t4)}
<p>해석: ① 실제 클래스와 축소 dataclass가 같다 → 비용은 <code>input_ids</code>의 타입 <code>Union[List[List[int]], List[int]]</code>에서 나온다. ② 같은 필드를 <code>List[int]</code> 하나로만 적으면 검증이 약 <b>7배</b> 싸다(32k에서 3.4 ms 대 23.6 ms). 즉 비용의 대부분이 Union 때문일 가능성이 크다. 단 이것은 필드 타입만 바꾼 변형 시험의 결과이고, 그 이유가 pydantic의 Union 순차 시도인지는 pydantic 내부를 보지 않아 <b>미확인</b>이다. ③ 그러나 <b>서버 안에서는 같은 검증이 위 표대로 약 2배 느리다</b>(32k: 서버 안 {f1(med([r['fn_ms'].get('ModelField.validate') for r in A['disagg_d2']['rows'] if r['L']==32768]))} ms 대 독립 실행 약 21–24 ms) — 독립 실행은 단일 스레드 CPU 한 코어의 한계 값이고 서버 안에서의 추가 지연(CPU 경합·캐시·다른 스레드)의 원인은 규명하지 않았다. 로컬 PC(pydantic 2.12.3, py3.13)의 값(32k 12.5 ms)은 이보다 더 빠르다: 기판·버전 의존.</p>

<h2>3. 통합(unified) 서버에서도 재현되나 (질문 A3)</h2>
<p><b>예: 재현된다.</b> 통합 서버 1대(GPU 0, <code>--chunked-prefill-size 2048</code> — 32k prefill이 GPU를 몇 초 독점해 도착 정지를 가리는 것을 피하려 바꿈, 부팅 u1)에 배경 8건 위에서 같은 시험(길이당 3회, 거부 3개 길이 4–5회). <b>수용된 요청은 GPU prefill이 섞여 정지 수치를 도착 효과로만 읽을 수 없다</b>(1k–8k 셀에서 정지 60–446 ms·손실 123–978 ms는 청크 prefill이 decode step을 늘린 것). 깨끗한 증거는 <b>거부(컨텍스트 초과)</b> 행(스케줄러·GPU 도달 없음)과 서버 안 루프 지연·모델 정보 엔드포인트 폴링(<code>/model_info</code> 5 ms 간격) 지연이다.</p>
{table(["셀","n","정지 ms","핸들러 진입 ms","루프 지연 ms","폴링 최대 지연 ms","손실 ms(중앙)"], t5)}

<h2>4. 보내는 방식 의존 (질문 A4)</h2>
<p><b>(a) 텍스트로 보내기</b>(같은 길이, 단일 토큰 단어 이어붙임, 분리 서버 d1): 검증 비용은 사라지지만(핸들러 진입 3–10 ms) 서버의 <b>동기 토크나이저 호출이 이벤트 루프에서 돌아</b> 더 길게 막는다. 입력 id 대비 32k에서 약 3–4배(정지 159–248 ms 대 약 60 ms).</p>
{table(["보내는 형식 · 길이","n","본문 kB","정지 ms 중앙","핸들러 진입 ms","<code>_tokenize_one_request</code> 벽시계 ms","루프 지연 최대 ms"], t6)}
<p><b>(b) 공개 설정</b>(코드 확인 후 가능한 것만): ① <code>--tokenizer-worker-num 2</code> 시험함(§5) — 부분 완화. ② <code>--enable-tokenizer-batch-encode</code>·<code>--enable-dynamic-batch-tokenizer</code>는 코드상 <b>text 입력 토크나이즈 경로</b>에만 쓰이고(<code>tokenizer_manager.py:638–644</code>; pre-tokenized <code>input_ids</code>에는 “필요 없음”이라고 경고, <code>:1056–1064</code>) 검증 비용과 무관 → <b>시험하지 않음</b>. ③ 긴 요청을 다른 HTTP 경로(<code>/v1/completions</code> 등)로 보내거나 압축 본문을 쓰는 방법은 <b>시험하지 않음</b>(같은 FastAPI·pydantic 접수라 예상은 비슷하나 미확인).</p>

<h2>5. 설정 시험: <code>--tokenizer-worker-num 2</code> (질문 A4b)</h2>
<p>decode 서버를 2개 tokenizer worker로 부팅(t1; 길이당 3회, 거부 4–5회, 서버 안 계측은 메인 프로세스에만 걸려 worker의 함수 기록 없음). 배경 스트림은 두 worker에 나뉘어 붙고, 긴 요청은 한 worker에 붙어 <b>그 worker의 스트림만</b> 멈춘다(에폭 안에서 멈춘 스트림 수가 7·1, 4·4, 3·5처럼 같은 분할을 따름).</p>
{table(["셀","n","멈춘 스트림 수(8개 중), 도착별","정지 최대 ms 중앙(최소–최대) — worker 2","같은 셀 worker 1(§1)"], t7)}
<p>해석: 정지는 없어지지 않고 영향받는 스트림이 worker 분할만큼 줄어든다(1–7개 중 어느 쪽이 걸리는지는 연결이 어느 worker에 배정되는지에 달려 통제 불가). 서버 인자가 바뀌고(다중 worker 경로) 분리 모드와의 호환·부작용은 이번에 부팅 1회·셀당 3–5회로만 봤다. <b>측정 하네스의 통제 변수로는 부적합</b>(스트림→worker 배정이 무작위).</p>

<h2>6. prefill 서버에도 같은 정지가 있나 (질문 A5)</h2>
<p>prefill 서버는 클라이언트 스트림을 내지 않아 “스트림이 멈춘다”는 해당 없음. 대신 prefill 서버에 직접 32k(수용, prefill이 돌고 abort)와 100k(거부) 요청을 4회씩 보내며 <code>/model_info</code>를 5 ms 간격으로 폴링하고 서버 안 루프 지연을 기록했다(d1). 평소 폴링 지연: {poll_base}.</p>
{table(["길이(종류)","n","핸들러 진입 ms","루프 지연 최대 ms","폴링 최대 지연 ms"], t8)}
<p>decode 서버와 같은 크기로 prefill 서버의 이벤트 루프도 막힌다. 영향: 듀얼 센드(prefill·decode 양쪽에 같은 입력 POST)에서는 두 서버가 각자 같은 시간 동안 접수 경로가 막힌다. <b>이 막힘이 prefill 쪽 전달 큐·bootstrap 시각에 미치는 영향은 측정하지 않았다</b>(§10).</p>

<h2>7. GPU step 지연인가 전달 지연인가 (질문 A6)</h2>
<p><b>전달(HTTP 접수·응답) 지연이다. GPU step 지연이 아니다.</b> 근거 4개: ① 정지 뒤 밀린 토큰이 <b>step 하나당 chunk 하나</b>로 5 ms 미만 간격에 몰려온다(따라잡기 chunk 수 = 정지 ÷ 14 ms에 근접: 32k 3개, 65k 6개, 100k 거부 10개, 200k 거부 16개 — §1 표). GPU가 늦었다면 따라잡을 수 없다. ② [t−0.5 s, t+1.5 s]의 토큰 수 손실은 길이와 무관하게 중앙 약 2 ms(≈ 0.15 토큰)로, 15–234 ms의 정지와 상관이 없다(§1 표 마지막 열). ③ scheduler 프로세스의 py-spy 샘플은 도착이 있어도 없어도 같다(§2). ④ 컨텍스트 초과로 <b>거부되는</b> 요청(scheduler로 가지 않음)이 같은 크기의 정지를 만든다. 서버 로그의 step 진행(<code>Decode batch</code> 줄)은 40 step 간격이라 60 ms를 분해하지 못해 쓰지 않았다.</p>

<h2>8. 설명된 비율·미설명 잔여·한계</h2>
<ul>
<li><b>설명된 비율</b>: 서버 안 이벤트 루프 지연 중 <code>ModelField.validate</code> {100*med([x[1] for x in ratios]):.0f}% + <code>Request.json</code> {100*med([x[2] for x in ratios]):.0f}% = <b>{100*expl:.1f}%</b>(범위 {100*expl_min:.0f}–{100*expl_max:.0f}%, n={len(ratios)}). 클라이언트가 보는 정지는 루프 지연에 chunk 전달 주기(≤ 1 step)가 더해진 값이다(32k 이상 도착에서 정지 − 루프 지연: d1 중앙 11.0 ms(2.2–18.5, n=42), d2 중앙 12.7 ms(2.5–18.3, n=12)).</li>
<li><b>미설명</b>: (i) 루프 지연의 1–10%(감싸지 않은 구간); (ii) 같은 검증이 서버 안에서 독립 실행보다 약 2배 느린 이유; (iii) Union이 비용의 주원인이라는 점은 필드 타입만 바꾼 축소 dataclass 변형(약 7배 차이)으로만 확인(pydantic 내부 미확인); (iv) 이 정지가 <b>실서비스 구성의 다른 클라이언트·헤더</b>(예: 라우터 경유)에서도 같은지.</li>
<li><b>한계</b>: 부팅 4회·단일 Workspace 호스트(22-CPU cgroup, 같은 구성이라는 보장은 Job에 없음); 정지 크기는 CPU·pydantic 버전에 의존(로컬 PC 12.5 ms / 서버 독립 21–24 ms / 서버 안 35–48 ms @32k); 비교 대조 arm은 같은 부팅 안에서 길이·종류 무작위 순서로 섞었으나 부팅 반복은 없다.</li>
<li><b>측정 설계에 대한 함의</b>(사전등록 §8): 이 정지는 요청 한 건의 접수 순간에 일어나며 <b>전달 창과 겹치지 않는다</b>(전달은 prefill 이후, 4k prefill 0.45 s·32k 3.9 s 뒤). 단 16건 동시 접수(보내는 쪽 4k·16)에서는 각 서버의 HTTP 루프가 요청당 약 5–10 ms(4k)씩 직렬로 막힌다(§1 표 4k 셀 진입 지연 7.7 ms 중앙) → 마지막 요청은 ≈0.1 s 늦게 접수될 수 있다. 라벨 입력(전달 시간·prefill 시간)이 서버 로그에서 오므로 직접 오염되는지는 미확인.</li></ul>
<h2>9. 파일</h2>
<p><code>probe_2026-11-22/stall/</code>: <code>sgl_wrap.py</code>(계측 래퍼), <code>stall_driver.py</code>(부팅·배경·도착 구동), <code>arr_send.py</code>(별도 프로세스 송신), <code>health_poll.py</code>(폴링), <code>stall_analyze.py</code>, <code>intake_cost.py</code>(독립 검증 시간), <code>build_note.py</code>(이 문서 생성). 원자료: <code>raw/stall_disagg_d1</code>(길이·텍스트·py-spy·prefill 폴링), <code>raw/stall_disagg_d2</code>(서버 안 검증 계측), <code>raw/stall_unified_u1</code>, <code>raw/stall_disagg_tw2_t1</code>, <code>raw/stall_intake_cost_server_venv.txt</code>, <code>raw/stall_workspace_facts.txt</code>; 각 디렉터리의 <code>analysis.json</code>·<code>analysis_print.txt</code>. 서버 로그는 <code>.log.gz</code>.
이 프로브가 채우는 COSTMODEL 칸: 미지정(측정 아님).</p>
</body></html>"""
(P / "NOTE_arrival_stall_2026-11-22.html").write_text(html)
print("written", len(html), "expl", expl, expl_min, expl_max, len(ratios))
