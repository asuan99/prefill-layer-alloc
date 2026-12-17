# TRACK: preemptsim   (worktree `../prefill-layer-alloc-preemptsim`, branch `preempt-sim`) — 파일 위치 `<worktree>/tracks/preemptsim.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.

## 목표
다중 GPU 선점형 스케줄링(2026-12-05·12-13 결정, `reports/decisions/DECISIONS_external_2026-12-14.md`[main])이 hybrid LLM 서빙 논문의 중심이 될 수 있는지 판단: CPU 관문 → 엔진 정확성 → 1대 서빙 비교 → 2대.
## cost model 기여
- 채우는 칸: CM-7(대화 상태 재사용) 후보, 선점 처분 비용은 칸 없음(promote 때 제안)
- 이번에 알게 된 것: 정지 +1.0 ms·재개 중앙값 0 ms[측정, 닫힌 배치, 1 GPU]. 시간을 늘린 재생은 대화 재사용을 거의 없앤다(Job 3에서 512토큰 초과 재사용 0건[측정]).
- promote 필요: 예 (결정·감사) — 결정 원문은 아래 "결정", 감사 = `AUDIT_harness_r1/r2`·`AUDIT_result_r1`(preempt_sim), `AUDIT_serve_harness_r1/r2`·`VERDICT_serve_result_r1_2026-12-17.md`(preempt_engine), `VERDICT_mismatch_cpu_r1`. claim 등급 변경 없음. 메모리 색인에 `no-job-time-limit.md` 한 줄 추가 필요.
## 현재 상태 (2026-12-17)
- **1대 재생 관문 통과**(감사 r1): P − N6 +6.4 %p, 엔진 제약을 넣으면 +5.0 %p [유도]. 투자 관문이며 서빙 이득 아님. `workspace/engine-port/results/preempt_sim/RESULT_PREEMPT_SIM_2026-12-14.html`
- **엔진 구현·GPU 정확성 시험 완료**(엔진 `8a1443fc`): G2/G3 등록 라벨 INCONCLUSIVE(규칙 오류), 일반 재개 경로 새 칸 PASS. `workspace/engine-port/results/preempt_engine/GATE_RESULT_*.txt`
- **1대 서빙 비교 완료: 등록 판정 UNRESOLVED(미결)** [측정, 감사 r1 라벨 CONFIRMED]. P−N6 첫 토큰 기한 +4.78 %p, t 구간 [−0.65, +10.20], 손해 조건·엔진 오류 없음. `workspace/engine-port/results/preempt_engine/RESULT_SERVE_pb_vs_n6_2026-12-17.html`, 인용은 `VERDICT_serve_result_r1_2026-12-17.md` 5절만.
  - 사후: 새로 지킨 64건 중 누적 출력 기한까지 지킨 것 1건. goodput F0 73.2·N3 80.5·N6 70.9·P 71.5. 단 gate는 긴 멈춤을 짧게 나눔(최대 멈춤 p95 N3 61 s → N6 14 s → P 10 s)이고 이 goodput은 멈춤 횟수에 민감.
  - 원인(사후): 보호 기준 0.1초가 prefill 한 덩어리 0.92초보다 작아 decode 1–2번마다 prefill이 끼어듦(6→270회), 멈춤만 쪼개짐. `workspace/engine-port/results/preempt_engine/SV_GATE_CAUSE_2026-12-17.json`
  - 기준값 1–2초 CPU 계산(규칙 선커밋, 미감사 [유도]): 라벨 "기준값 문제". 참고로 본 선점 정책은 1초에서 둘 다 달성 50.6 %(순서만 43.0, 보호만 45.2). `workspace/engine-port/results/preempt_sim/RESULT_GATE_THETA_2026-12-17.html`
  - 시뮬레이터: 첫 토큰은 ±5 %p 안, goodput은 전이 안 됨(N6 5.8 %p 과대).
  - 프롬프트 892~120,633(중앙 7.7k), 32k 이상 63건뿐이라 long-context 주장 불가.
- **2대 CPU 계산 5건, 모두 [유도]·미감사·기준 선커밋, GAIN 0건** (`workspace/engine-port/results/preempt_sim/out_2026-12-16/`)
  - 독립 요청: P−N6 +1.1 %p(`RESULT_TWOGPU`) · 대화 재사용 +0.7~0.8, 상태 복사·정지 요청 이동·응답 끝 저장 이득 없음(`CONV_*.json`)
  - 자리 부족·출력 중 요청 축출 이득 없음(`RESULT_SEATS_EVICT`; 평가 표본에 부족이 거의 없던 약점)
  - 요청 구성 변화: +1.6~2.7 %p, NO_GAIN 3·UNRESOLVED 1(`RESULT_DRIFT`)
- **관련 연구**: Premix(arXiv 2612.17776, 2026-12-10)가 prefill 양보·상태 인지 배분·GPU 간 상태 이동을 결합. 출력 중 요청은 다루지 않음. `workspace/engine-port/results/preempt_sim/RELATED_premix_2026-12-16.html`
- "응답 끝 상태만 저장"은 기존 기능(Marconi, SGLang)이고 Nano 기본 대화 형식은 과거 추론을 지워 그 상태가 안 맞을 가능성이 높음(토큰열 미확인).
- B(동시 요청 출력 불일치): CPU 분석·감사 r1 완료, 원인 미귀속, GPU 확인 제안만.
### 결정 (사용자)
- 2026-12-14 엔진 착수·관문 결과는 claim 미반영: `workspace/engine-port/results/preempt_sim/DECISION_2026-12-14_engine_start.md`
- 2026-12-15 서빙 설계 4건, 주장 = 첫 토큰 기한, 판정 규칙 5건 변경 · 2026-12-16 Job 시간 제한 없음, P 면책 = 창 안 이 GPU의 하드웨어 Xid 8종만, 끊긴 Job의 온전한 P 오류는 불합격: 모두 PREREG rev1 0·0-1절
- 2026-12-16 Job A 제출 승인, A가 유효하면 B도 승인(둘 다 유효하게 종료).
## 다음 행동
1. **CPU 확인 계산 한 번**(2026-12-17 사용자: "handoff 후 다른 세션에서 이어서 진행"). 아직 시작 안 함. 규칙 작성·선커밋 → 실행 → 결과 감사 1회.
   - 비교: 순서+보호(N6) 대 순서+보호+선점(P). 보호 기준값(1초 근처 포함)은 정책마다 튜닝 창에서 다시 고른다.
   - 주 지표: 첫 토큰 기한과 누적 출력 기한을 둘 다 지킨 비율. 첫 토큰 긴 지연(p99)이 나빠지는 한도를 미리 등록(P 1초는 76 s, 순서만 47 s).
   - 자료: 0.6 λsat의 32창은 모두 이미 봤다. 새 창이나 다른 부하를 쓰고, 이미 본 부하(`out_2026-12-14/EVAL_r0.*`)는 공시한다.
   - 출발 코드: `workspace/engine-port/results/preempt_sim/gate_theta_sim.py`(엔진 제약은 `posthoc_engine_retune.py`).
2. GPU Job은 승인 없음. 1대 서빙의 같은 자료 재판정·재튜닝, 이번 네 창과의 합산 금지.
## 사용자 결정 대기
- **무엇**: 선점을 논문 중심으로 두는 2026-12-13 결정을 유지할지, 중심 주장의 지표를 무엇으로 할지(첫 토큰 기한만 / 둘 다 지킨 비율).
  **왜 지금**: 1대 서빙 미결, CPU 계산 5건에 GAIN 없음, Premix가 조합을 먼저 구현. 단 모두 보호 기준값 0.5초 이하였고, 1초에서는 선점이 둘 다 지킨 비율 +5.4 %p(N6 1초 대비, 참고 관찰·구간 미계산·[유도]).
  **선택지 + 권고**: 위 CPU 확인까지 보류 [권고], 거기서 이득이 없으면 중심에서 내림. 웹 논의 프롬프트(`workspace/engine-port/results/preempt_sim/PROMPT_claude_web_2026-12-17.txt`)에는 기준값 분석이 없다.
## 실행 중·미회수 Job
- 없음. Job A·B 회수 완료, 원장 `workspace/engine-port/results/preempt_serve/vessl_jobs.tsv`.
## 금지 서술 (링크만)
`VERDICT_mismatch_cpu_r1_2026-12-14.html` 인용 금지 문장 · PREREG rev1 11절 · 시뮬레이터 값을 서빙 이득으로 인용 금지
## 최근 로그 (최근 5개)
- 2026-12-17(3): 사용자 지시로 CPU 확인 계산을 다음 세션으로 넘김. 보고에는 라벨 대신 기본/순서만/순서+보호/순서+보호+선점으로 쓴다.
- 2026-12-17(2): 출력 보호 손실 원인 분석, 기준값 1–2초 CPU 계산.
- 2026-12-17: Job A·B 회수(유효), 등록 판정 UNRESOLVED, 결과 감사 r1 반영.
- 2026-12-16: rev1 봉인, Job A 제출, 2대 CPU 계산 5건, Premix 대조, 방향 결정 대기.
- 2026-12-15: GPU 정확성 시험 Job 2개 회수, 엔진 제약 재튜닝, 서빙 비교 설계 결정.
