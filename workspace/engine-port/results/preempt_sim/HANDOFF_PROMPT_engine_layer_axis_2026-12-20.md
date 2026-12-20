# 다른 세션용 프롬프트 — 층 축·layer span 엔진 작업 (2026-12-20, preemptsim 세션 작성)

> 사용법: 새 세션(권고: 기존 **layerspan** 트랙 worktree `../prefill-layer-alloc-layerspan`에서 — 그 트랙 파일 "다음 행동 3"이 바로 이 엔진 작업을 "선점 결정 뒤"로 미뤄 두었다)을 열고 아래 "프롬프트" 블록을 붙여 넣는다. 새 트랙을 따로 열지, layerspan 트랙을 이어 쓸지는 사용자 결정이다(새 트랙 이름은 사용자 동의 없이 만들지 않는다).
> 이 문서는 preemptsim 세션이 쓴 작업 지시 초안이다. 판정·수치를 새로 내지 않는다.

## 프롬프트

```
/catch-up layerspan

[배경 — 재도출 금지]
preemptsim 트랙(worktree ../prefill-layer-alloc-preemptsim, branch preempt-sim)은 2026-12-20 사용자 결정으로
G6(1대 서빙 비교) 등록을 쓰고 있다: 평가 시스템 = prefill 실행 단위 (나) 2차원 격자(chunk × 층)의 chunk 축 사례,
layer span(공개 SGLang PD-mux) arm은 G6에서 빼고 별도 작업으로 미뤘다. 사용자 지시(2026-12-20): "엔진 수정 작업이
대규모로 필요하고 G6와 독립이므로 따로 워크로드·세션을 할당해 확인한다." 이 세션이 그 작업을 맡는다.

[먼저 읽을 것 — preemptsim worktree 안, 읽기만]
- workspace/engine-port/results/preempt_sim/DECISION_2026-12-19_prefill_unit.md   (실행 단위 (나) 결정)
- workspace/engine-port/results/preempt_sim/DECISION_2026-12-20_G6_preconditions.md (G6 전 세 결정, layer span 제외)
- workspace/engine-port/results/preempt_sim/OPTIONS_G6_decisions_2026-12-20.html 4절 (결정 2 상세: 넣으려면 해야 할 일, 넣어도 닫히지 않는 것, 별도 Job 스케치)
- workspace/engine-port/results/preempt_sim/VERDICT_2d_grid_scope_r1_2026-12-20.md (범위 감사 r1: 금지 F1–F5, 최소 측정이 닫는 것·못 닫는 것)
- workspace/engine-port/results/preempt_sim/CHECK_2d_grid_layer_stop_2026-12-20.html ([유도] 성분표, 미측정 칸 (2)(3)(4))
- layerspan 트랙: reports/layerspan_xfer_2026-12-16/REPORT_layerspan_2026-12-16.html, M-a RESULT(인용 불가)

[작업 범위 — 세 갈래, 서로 독립. 각 갈래 착수 전 사용자 인가]
갈래 1. layer span 비교 준비(공개 PD-mux 루프, Nemotron-Nano-9B-v2)
  1a. Nano 위 PD-mux 출력 일치(정확성) 게이트 — 정본(PROJECT_STATUS, 2026-09)은 "Nano에서 PD-mux가 정확하다"고
      쓰지 않는다(부팅·서빙·용량만). main에서 그 뒤 게이트 기록이 있는지 먼저 확인.
  1b. decode-heavy static 분할 튜닝 창 설계(G6와 같은 trace·SLO·튜닝 예산 — G6 PREREG 확정 뒤 맞춘다).
      동적 분할은 단일 GPU 동적 제어 死因·층 경계 SM 전환 死 계열과 섞이므로 넣으려면 이유와 범위를 등록.
  1c. 비교 Job 자체(G6 승자 arm 대 PD-mux 최적 static)는 G6 결과 뒤. 판정 문장 범위 = "이 셀에서 chunk 축 선점
      vs 공개 PD-mux layer span"(기전 귀속 불가, MuxWise·Bullet 동일시 금지).
갈래 2. (나) 층 축 정지 엔진 작업(선점 엔진 = 표준 스케줄러 + src/multiplex/preempt_pb.py 위)
  2a. 최소 측정: 마지막 chunk를 층 14·28·42에서 가름(n≥10) — 정지 1회 추가 시간(metadata 다시 세우기 포함)·GPU 구간·
      출력 일치. 판정 규칙(구간 방법·문턱)을 실행 전 등록.
  2b. 상시 비용 arm "발행 앞섬 1·2·4층, 정지 없음" — 층 단위 판정을 켜 두는 동안 모든 prefill이 내는 비용(미측정 칸 4).
  2c. 엔진 설계 사실(코드 읽기 [유도]): 재개 때 attention metadata 재초기화 인자(reinit_attn_backend)가 현 경로에
      없음, 끼어드는 반복이 다른 prefill일 때 metadata·Mamba 상태 인덱스 정확성, hidden+residual 146.8 MB 보유.
  범위 감사 r1 3: 층 경계 SM 전환 死 계열의 재명명은 아니지만 死因 기전(층마다 호스트 조율 비용)을 공유한다 —
  층 축 이득 주장은 엔진 측정 전 금지(F1–F4).

갈래 3. 섞은 반복 고정비 f 분해(2026-12-20 사용자 결정으로 추가 — 근거 `workspace/engine-port/results/preempt_sim/LIT_mixed_iteration_cost_2026-12-20.html`)
  G5 Q11 f(decoder 1·8·16·32·56에서 a0 12.79 ms의 2.2·4.1·6.1·11.0·20.0배, ITER_SYNC 닫힌 배치)는 Sarathi-Serve Fig 9
  (같은 A100, dense, bs 무관 약 10 ms)와 크기·꼴이 어긋난다. 코드: MIXED는 is_cuda_graph 밖(forward_batch_info.py:167-173),
  hybrid backend는 MIXED의 decode도 extend 경로(hybrid_linear_attn_backend.py:905-918). 가를 측정(한 Job·여러 arm):
  3a. (n, c) 격자 n∈{1,8,16,32,56} × c∈{1,16,256,1024}, decode만 대 MIXED 같은 배치, T = a + b·n + g·c + h·n·1[mixed] + k·1[mixed]
  3b. dense 대조: 같은 SGLang 빌드 Llama-3.1-8B(Base) 같은 격자 · 3c. nsys 커널 시간으로 h 분해 · 3d. sync 켬 대 CUDA event 비동기 계측.
  판정 규칙은 실행 전 등록. 결과는 기존 기법(Sarathi·적응덩어리) 기준선을 공정하게 세울 수 있는지의 전제다. 금지 문장은 LIT 문서 4절.

[하지 않는 것]
- preemptsim worktree의 파일 수정(읽기만). G6 하네스·봉인 파일, src/multiplex/preempt_pb.py를 바꾸는 패치는
  preemptsim 세션과 먼저 맞춘다(G6 봉인 바이트에 들어가므로 G6 봉인 뒤에는 새 파일·새 플래그로만).
- 적응덩어리 엔진 작업(12-19 순서 결정: G6 결과 뒤) — 이 세션 범위 밖, 사용자가 따로 인가할 때만.
- Zamba 실험, 로컬 GPU 서빙, 정본(PROJECT_STATUS·CONSENSUS·COSTMODEL·MEMORY) 쓰기(main promote 몫), push.

[규율]
- 엔진 패치는 engine-porter, correctness gate 먼저. 결론은 claims-auditor(대상당 최대 2회). 결과는 result-analyst.
- GPU = VESSL Job만: launch.sh dry-run → 사용자 승인 → --submit → fetch.sh(DONE+sha256). Job 보고는 진행도 표 + 기대값.
- 사전등록(PREREG) → 설계 감사 → 하네스 → 하네스 감사 → 봉인 → dry-run → 제출. 보고서는 HTML. 상의 없는 새 용어 금지.
- 게이트 1: 재생·식·[유도] 값은 서빙 이득으로 인용하지 않는다. 커밋 전 check_citation_stops.py.
- 트랙 파일만 갱신(handoff), 결정·감사가 나오면 즉시 `handoff 결정`.

[첫 산출물]
갈래 1·2·3 각각의 작업 계획 1장(HTML): 단계, 필요한 엔진 변경 파일 목록(코드 읽기로 확인), CPU로 먼저 할 수 있는 것,
GPU Job 크기 추정, G6와 겹치는 파일(충돌 위험), 착수 순서 권고. 사용자 인가 전 엔진 코드를 고치지 않는다.
```
