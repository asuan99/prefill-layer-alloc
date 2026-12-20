# 다른 세션용 프롬프트 — 섞은 반복 고정비 f 분해 측정과 그 의미 정리 (2026-12-20, preemptsim 세션 작성)

> 사용법: 새 세션을 열고 아래 "프롬프트" 블록을 붙여 넣는다. 트랙을 새로 열지(이름은 사용자 동의 필요), 기존 트랙(layerspan 등)에 붙일지는
> 그 세션 첫 단계에서 사용자에게 묻는다. 이 문서는 작업 지시 초안이며 판정·수치를 새로 내지 않는다.
> 층 축·layer span 엔진 작업 프롬프트(`HANDOFF_PROMPT_engine_layer_axis_2026-12-20.md`)와는 **별도 세션**이다(2026-12-20 사용자 지시).

## 프롬프트

```
[배경 — 재도출 금지]
preemptsim 트랙(worktree ../prefill-layer-alloc-preemptsim, branch preempt-sim)의 G5 GPU 관문 Job은 Nemotron-Nano-9B-v2,
SGLang v0.5.10, A100 80GB, cudagraph-ON, chunked prefill 8192에서 "섞은 반복"(decode 토큰 + 작은 prefill 덩어리를 한 forward에,
--enable-mixed-chunk)의 고정비 f를 쟀다(Q11 F_IMPRECISE). f는 a0 = 12.79 ms의 배수이고 running decoder 1·8·16·32·56에서
2.2·4.1·6.1·11.0·20.0배(≈ +28·53·78·141·255 ms). 측정 조건 = 반복마다 CUDA sync(ITER_SYNC)로 직렬화한 닫힌 배치, 집단당 반복 1회.
문헌 대조(미감사)는 이 값이 Sarathi-Serve Fig 9(같은 A100, dense, vLLM 계열, decode 배치 1→64에서 섞기 추가 시간 약 10 ms로 거의 일정)와
크기·꼴 모두 어긋난다고 정리했다. 코드 대조: MIXED는 CUDA graph 대상 밖(sglang forward_batch_info.py:167-173 is_cuda_graph),
hybrid backend는 MIXED 배치의 decode 요청도 extend 경로로 보냄(hybrid_linear_attn_backend.py:905-918). 원인은 미분해·가설.
사용자 지시(2026-12-20): "f 분해 측정은 다른 세션에서 추가로 진행, 그 세션에서는 f 분해 측정이 어떤 의미를 갖는 부분들인지도 확인하고 정리할 것."

[먼저 읽을 것 — preemptsim worktree 안, 읽기만]
- workspace/engine-port/results/preempt_sim/LIT_mixed_iteration_cost_2026-12-20.html (문헌·코드 대조, 쓸 문장·금지 문장, 제안 측정)
- workspace/engine-port/results/preempt_engine/PREREG_COSTGATE_GATE_rev1_2026-12-19.html §3-5(M 칸·f 정의)·§8-3(기준선 분기)·§13
- workspace/engine-port/results/preempt_engine/cg_runs/pdmux-preempt-engine-180cd92-20261219160505/analysis/CG_RESULT.json Q11·Q12, cg_analyze.py:1458(f 식)
- workspace/engine-port/results/preempt_engine/VERDICT_costgate_result_r1_2026-12-20.md (Q11·Q12 감사, M-a·M-b·M-c caveat)
- workspace/engine-port/results/preempt_engine/RESULT_g6_sarathi_forecast_2026-12-20.html (Sarathi@b 예보, 결함 수리 1회, FOLD)
- workspace/engine-port/results/preempt_engine/VERDICT_g6_prereg_r1/r2_2026-12-20.md (짝 B 강등 경위)
- workspace/engine-port/results/preempt_sim/RESULT_BASELINE_2026-12-19.html, BASELINE_RULES_2026-12-19.html (기준선 재생 BLOCKER: f 가정 의존)
- main: prefill-layer-alloc/COSTMODEL.md 진척표(CM-1 decode step, CM-3 전환·경계, CM-4 동거 간섭), reports/cost_model/ANALYTIC_COST_FORMULAS.md

[1단계 — 의미 정리 (CPU, 측정 전, 첫 산출물 HTML 1장)]
f 분해 측정이 "무엇을 가르고, 각 결과가 무엇을 바꾸는가"를 먼저 정리한다. 최소한 아래를 표로:
 (가) 측정 결과 경우의 수 → 해석:
     h(decoder당 섞기 추가) ≈ 0 vs > 0 · k(섞기 상수) 크기 · dense 대조에서 h ≈ 0인가 · sync 켬/끔 차이 · nsys 분해(Mamba 커널 / attention /
     커널 사이 CPU 공백 / eager 발행)
 (나) 각 경우가 영향을 주는 곳:
     ① 기존 기법 기준선(Sarathi@b·적응덩어리)을 이 기판에서 공정하게 세울 수 있는가 — G6에서 짝 B를 뺀 근거(RESULT_g6_sarathi_forecast)가
        "기법 한계"인지 "SGLang 경로 비용"인지
     ② G5 §8-3 기준선 재생 재등록(F_IMPRECISE 합집합 격자 → 예상 UNRESOLVED)을 f(n) 모형으로 다시 할 근거가 되는가(사후 모형 변경 공시 필요)
     ③ 비용 모델: 어느 CM 칸(CM-1 decode step의 섞인 경로 항? 새 칸?)에 들어가는지, 해석 식(analytic-v1)과의 관계 — 칸 신설은 main promote 몫,
        여기서는 제안만
     ④ 선점 트랙 주장과의 관계: "섞기보다 막기·멈추기" 같은 해석은 세션 해석·미감사·인용 금지 상태다. 분해 결과가 그 해석을 받치거나
        깨는 조건을 적되 주장으로 올리지 않는다
     ⑤ 엔진 수정 가능성: 경로 수정판(MIXED를 graph에 태움 / decode를 분리 실행)이 의미 있는 기준선이 되는지, 그 작업 규모
 (다) 하지 않는 해석: 서빙 이득·부호, "hybrid에서 Sarathi는 원리적으로 안 된다", "SSM 구조 때문", "문헌의 N배"(LIT 문서 4절 금지 문장)
 (라) 측정이 G6 결과 해석을 바꾸는가 — G6는 FN·FP1(섞지 않음)만 판정하므로 원칙적으로 독립임을 확인하고, 예외가 있으면 적는다.
 이 1장은 claims-auditor 1회 검토(대상당 최대 2회) 뒤 사용자에게 보고하고, 측정 착수 인가를 받는다.

[2단계 — 측정 (사용자 인가 뒤)]
 2a. (n, c) 격자 n ∈ {1, 8, 16, 32, 56} × c ∈ {1, 16, 256, 1024}, decode만 대 MIXED를 같은 배치로. 적합 T = a + b·n + g·c + h·n·1[mixed] + k·1[mixed].
     c = 1에서도 h > 0이면 덩어리 계산이 아니라 경로 비용.
 2b. dense 대조: 같은 SGLang 빌드에서 Llama-3.1-8B(Base, 기존 프로젝트의 dense 대비 모델)로 같은 격자.
 2c. nsys 커널 시간(VESSL에서 커널 시간 가능, 하드웨어 카운터 불가)으로 h를 커널별·CPU 공백으로 분해.
 2d. sync 효과: 반복 sync 계측 대 CUDA event 비동기 계측.
 (선택·보조) vLLM V1 같은 모델 — 엔진 간 대조라 confound 큼, 하지 않는 것이 기본.
 판정 규칙(구간 방법·문턱·"경로 비용" 판정 조건)은 실행 전 PREREG로 등록 → 설계 감사 → 하네스 → 하네스 감사 → 봉인 → dry-run → 사용자 승인 → 제출.
 G5 봉인 파일·src/multiplex/preempt_pb.py는 바꾸지 않는다(필요하면 새 파일·새 플래그). G6 하네스(g6_*)는 preemptsim 세션 소관이라 건드리지 않는다.

[하지 않는 것]
- preemptsim·layerspan worktree 파일 수정(읽기만), 정본(PROJECT_STATUS·CONSENSUS·COSTMODEL·MEMORY) 쓰기(main promote 몫), push.
- Zamba 실험, 로컬 GPU 서빙, 결과를 서빙 이득으로 인용(게이트 1).

[규율]
- 엔진 패치는 engine-porter(correctness gate 먼저), 결론은 claims-auditor(대상당 최대 2회), 결과는 result-analyst(마지막 절 "cost model 기여").
- GPU = VESSL Job만: launch.sh dry-run → 사용자 승인 → --submit → fetch.sh(DONE+sha256). Job 보고는 진행도 표 + 기대값 + 어긋날 때의 뜻.
- 보고서는 HTML, 상의 없는 새 용어 금지, 측정은 번호가 아니라 동작 이름으로. 커밋 전 check_citation_stops.py. 결정·감사는 즉시 `handoff 결정`.
```
