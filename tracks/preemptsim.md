# TRACK: preemptsim   (worktree `../prefill-layer-alloc-preemptsim`, branch `preempt-sim`) — 파일 위치 `<worktree>/tracks/preemptsim.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.

## 목표
다중 GPU 선점형 스케줄링(2026-12-05·12-13 결정, `reports/decisions/DECISIONS_external_2026-12-14.md`[main])이 hybrid LLM 서빙 논문의 중심이 될 수 있는지 판단: CPU 관문 → 엔진 정확성 → 1대 서빙 비교 → 2대.
## cost model 기여
- 채우는 칸: CM-7(대화 상태 재사용) 후보, 선점 처분 비용은 칸 없음(promote 때 제안)
- 이번에 알게 된 것: 정지 +1.0 ms·재개 중앙값 0 ms[측정, 닫힌 배치, 1 GPU]. 시간을 늘린 재생은 대화 재사용을 거의 없앤다(Job 3에서 512토큰 초과 재사용 0건[측정]).
- promote 필요: 예 (결정·감사; 12-17 비용 식 규칙 감사 r1/r2 포함) — 결정 원문은 아래 "결정", 감사 = `AUDIT_harness_r1/r2`·`AUDIT_result_r1`·`AUDIT_serve_chunk_time_r1/r2`(preempt_sim), `AUDIT_serve_harness_r1/r2`·`VERDICT_serve_result_r1_2026-12-17.md`(preempt_engine), `VERDICT_mismatch_cpu_r1`. claim 등급 변경 없음. 메모리 색인에 `no-job-time-limit.md` 한 줄 추가 필요.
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
- **출력 보호 기준을 비용 식으로(2026-12-17, CPU, 봉인 `9264d1f1` → 평가 1회 `13b8bafd`)**: 결과 `RESULT_COST_RULE_2026-12-17.html`, 결과 감사 r1 CONFIRMED(서술 수리 반영). 규칙 감사 r1 NO-GO → r2 GO-with-caveats.
  - Q1 GAIN: 식 기준 보호+정지 − 보호만 둘 다 +7.0 %p [6.2, 7.9](16/16 창 양수), 현실 오차 +6.8. Q2 NOT_WORSE(상수 대비 +15.8·+16.3). 이득은 출력 보호용 덩어리 경계 정지(긴급 정지 +0.3).
  - 표시: FN 대비 p99 1.31 [1.02, 1.46]배 UNRESOLVED(단일 규칙, 켜짐과 같은 조치), 순서만 대비 S 둘 다 −11.6 %p·p99 3.74배·첫 토큰 −9.3 %p. goodput은 순서만 최고, FP1 − FN goodput +2.1. 배수 0.9이면 순서만보다 낮음. 정지 자리 4개(엔진에 없음) +7.9 %p·p99 144 s. 인용 금지 C1–C5.
- **서빙 부하 prefill 시간 대 식(2026-12-17, 기존 자료, GPU 0)**: `RESULT_SERVE_CHUNK_TIME_2026-12-17.html` rev2(결과 감사 r1이 rev1 판정 REFUTED → 처방대로 수리, 사후 변경 2회 공시). 새 요청·2k–약 16k: 체계 오차 없음(r_c0 0.992 [0.990, 0.994]), p95 1.041 [1.023, 1.119] → UNRESOLVED(1.10 경계). P 재개·이어지는 덩어리 32행 r_c0 1.13·p95 1.61(원인 미상). 32k 이상·재개 덩어리 미측정.
- **이전 결과 단일 구간 규칙 재판정·K>1 준비(2026-12-18, CPU, 새 측정 0)**: 수리 규칙(감사 r1 GO-with-caveats, 577a9ef2)으로 1회 재계산(`relabel_single_rule.py`, 재현 검사 결함 수리 뒤 재실행 — 공시) → 결정 단위 불변, 칸 라벨 62개 변경(규칙 변경), 철회 0; 1대 관문 통과 여유 0.23 %p(M decode, A-2), FN p99 표시 UNRESOLVED, 2대 0.60 NO_ROOM→NO_GAIN, 자리 부족 3칸 미결. 결과 문서에 재판정 상자 추가. 오염 검증: 엔진 digest가 모듈을 못 봄·시험이 K≤1을 고정 못 함(→ 고정 시험 33개 `test_preempt_pb_pin.py`, 변이 8/9 잡음, 1개는 K≤1 동치)·FP4는 K=1 모양. 고정 태그 5개(`preemptsim-*`), 봉인 재검증 `SEAL_REVERIFY_2026-12-18.txt`. 지표 관계 분석 `RESULT_METRIC_RELATIONS_2026-12-18.html`(미감사). 설계 `DESIGN_kpark_engine_2026-12-18.html` rev2(재감사 r2: §6-4·§6-5 GO-with-caveats, caveat 상한 도달). §6-4 완료: `kpark_sim.py`가 K=0·1에서 엔진과 결정 일치(1,200 trace), 튜닝 창만(`KPARK_SIM_REPORT_2026-12-18.md`). **발견: 기존 시뮬레이터의 입력 예산 멈춤이 죽은 코드**(ps_engine.py:192) — 튜닝 창에서 FN +5.75 %p, FP1 − FN +7.96 → +5.60 %p; 비용 식·1대 재생·FCFS 보정이 같은 코드.
- **기존 기법 기준선 재생(2026-12-19, CPU, 사용자 결정 "이름 변경 + 빠진 기준선 넣어 검사")**: arm 이름 = 기존 기법 기준(FCFS·SEDF·SEDF+고정보호·SEDF+고정보호+경계선점·SEDF+기한문·SEDF+기한문+경계정지1, 새 기준선 Sarathi@b·적응덩어리). 대응표 `MAP_techniques_engine_experiments_verdicts_2026-12-19.html` 1-2절. 규칙 765da455 → 평가 1회 e570627a → `RESULT_BASELINE_2026-12-19.html` rev1. 결과 감사 r1: 계산 CONFIRMED, **라벨 승계 BLOCKER**(섞인 반복 고정비 a0의 0.75–1.25배에서 세 라벨 모두 바뀜, 인용 금지 6 > 상한). 승계 = "판정 불가, 섞인 반복 시간 측정 먼저". FN·FP1이 기존 기법을 넘는다는 주장 서지 않음(CONFIRMED). "경계정지1이 비용 오차에 강하다" REFUTED. `AUDIT_baseline_result_r1_2026-12-19.md`.
### 결정 (사용자)
- 2026-12-14 엔진 착수·관문 결과는 claim 미반영: `workspace/engine-port/results/preempt_sim/DECISION_2026-12-14_engine_start.md`
- 2026-12-15 서빙 설계 4건, 주장 = 첫 토큰 기한, 판정 규칙 5건 변경 · 2026-12-16 Job 시간 제한 없음, P 면책 = 창 안 이 GPU의 하드웨어 Xid 8종만, 끊긴 Job의 온전한 P 오류는 불합격: 모두 PREREG rev1 0·0-1절
- 2026-12-16 Job A 제출 승인, A가 유효하면 B도 승인(둘 다 유효하게 종료).
## 다음 행동
1. 사용자 결정(아래) 뒤 진행. 권고: 정지 자리 확장 엔진 작업 설계(재개 덩어리 시간 기록을 같은 GPU 정확성 Job에 넣기) → 짧은 요청 손해 항.
2. GPU Job은 승인 없음. 대화 trace 0.6 λsat 32창은 식 규칙으로 모두 봤다(새 식 평가 자료 없음).
## 사용자 결정 대기
- **GPU 관문 하네스 수집부(2026-12-19)**: cg_spec·cg_runner·cg_job.sh + 시험 47(cc38d22b→2901fbe4). 하네스 감사 r1 NO-GO(엔진이 M1 mixed chunk 거부 → 수리 90d06dad; C1 닫힌 칸 S2 값 실현 불가 — 내 산수 오류, 철회) → 사용자 결정 (다) S2 변형을 GPU에서 등록 순서대로 돌리고 처음 실현된 변형에서 판정(CPU 가짜 세계 값 고르기 철회) → r2(상한) **GO-with-caveats**, 봉인 전 필수 1–3 완료. 남음: 분석기 cg_analyze·Q10 재생 스크립트(감사 조건 r1 1–8 + r2 1–6) → placeholder(홀수 창 hash, CONFIG_SHA256)·CG_HARNESS_SHA256 → 장부 1회 → 봉인 → dry-run 승인. `AUDIT_cg_harness_r1/r2_2026-12-19.md`.
- **GPU 관문 PREREG rev1(2026-12-19, 사용자 "권고대로 진행")**: rev1 ea7cbbe8(Q10 분포 재생 분기, C1a 단순화, Wilson 381, (나) 삭제, 한 Job 14창 약 6 h, 섞인 반복 칸 M: Q11 f·Q12 mixed chunk). 엔진 iter_comp 측정 필드 45c145e3 + r2 B-1 수리(모듈 eb99bbfc). 재감사 r2(상한) **GO-with-caveats(검출력 Q10)**, 필수 문구 1–7 반영. **실행 전 사용자 확인 필요**: "Q10 예상 결과 = UNRESOLVED → FN − N3 공동 주 짝; 나머지 산출 도달 가능". 다음 = 하네스 수집부(cg_spec·cg_runner·cg_job) → 하네스 감사 → 봉인 → dry-run 승인. `AUDIT_costgate_gate_prereg_r2_2026-12-19.md`.
- **기준선 감사 r1 뒤(2026-12-19)**: (1) G5 rev1에 섞인 반복 시간 칸 추가(c 9종 × 실행 중 요청 5종 × ctx 3, Nano mixed chunk 출력 일치) — 권고 예 (2) 측정 뒤 재생 재등록(f 측정 구간, Sarathi b 32 간격, 적응 여유 튜닝 대칭) (3) 적응덩어리 엔진 작업(새, mixed chunk 위) 착수 시점.
- **기존 시뮬레이터 결함(입력 예산 멈춤 죽은 코드) 처리**: 권고 = 결함 수리로 영향 결과를 등록 규칙 그대로 1회 재계산(값이 바뀐 것은 철회), 기대값 계산은 그 뒤. `KPARK_SIM_REPORT_2026-12-18.md`.
- **비용 식 보호 엔진 설계(2026-12-18)**: `DESIGN_costgate_engine_2026-12-18.html` rev0, 감사 r1 `AUDIT_costgate_design_r1_2026-12-18.md`: 1–3단계 GO-with-caveats(B-1–B-5), 관문·비교는 설계 미완. 엔진 구현 c23a7413(CPU 시험 통과, GPU 관문 전). GPU 관문 PREREG rev0 감사 r1 **NO-GO**(N2·N3, `AUDIT_costgate_gate_prereg_r1_2026-12-18.md`). **'재개 덩어리 1.13'은 시작 위치 아티팩트로 해석 철회**(시뮬레이터 단위 중앙 1.07); 경험 분포 재생 FP1 − FN +1.0 [−0.6, 2.5] — 꼬리 이상치가 이득을 지움. FN − N3가 '둘 다 서빙 전이' 질문에 견고. 결정 대기(통합 표는 대화 2026-12-18).
- **정지 자리 확장 남은 결정**: (1) 주 지표(권고: 둘 다를 주로·첫 토큰을 함께 라벨로, 근거는 기전만 — `RESULT_METRIC_RELATIONS` 6절 조건) (2) §6-5 엔진 수정 착수(감사 승인 있음, 사용자 순서상 §6-4 결정 일치 시험 결과 뒤). 태그·재판정·§6-1–4 착수는 2026-12-18 승인·완료/진행.
- **식 기준 GAIN 뒤 엔진 착수 전 3건**(규칙 §8, FN 대비 p99 표시 먼저 보임): (1) 짧은 요청 손해 항 (2) 정지 자리 확장(K>1, Mamba 칸·KV 보유) (3) 서빙 덩어리 시간 체계 오차 — 결과 감사 r2(상한) 최종 UNRESOLVED: 새 요청 2k–16k 중앙값 오차 ≤1 %(해소), 꼬리 p95 1.041 [1.023, 1.119]는 기존 자료로 답 불가(1.10 초과 요청 3개), 32k 이상·재개 덩어리는 서빙 자료 필요(GPU Job 여부 결정). `AUDIT_serve_chunk_time_r2_2026-12-17.md`. 권고 다음 = (2).
- **선점을 논문 중심으로 유지할지·중심 지표** — (2)까지 결과 보고 결정(권고). 이득 원천이 대기 요청 선점이 아니라 출력 보호용 정지라 "선점" 정의 재검토 필요.
## 실행 중·미회수 Job
- 없음. Job A·B 회수 완료, 원장 `workspace/engine-port/results/preempt_serve/vessl_jobs.tsv`.
## 금지 서술 (링크만)
`VERDICT_mismatch_cpu_r1_2026-12-14.html` 인용 금지 문장 · PREREG rev1 11절 · 시뮬레이터 값을 서빙 이득으로 인용 금지
## 최근 로그 (최근 5개)
- 2026-12-18: 감사 에이전트에 점·구간 단일 규칙(main 7e1baeff), 서빙 덩어리 시간 감사 r2 UNRESOLVED, 이전 결과 라벨 점검·K>1 오염 검증, 설계 초안.
- 2026-12-17(5): 서빙 부하 prefill 시간을 기존 자료로 측정, 결과 감사 r1로 rev1 판정 철회, rev2 UNRESOLVED(체계 오차 없음).
- 2026-12-17(4): 출력 보호 기준 비용 식 규칙(감사 r1 NO-GO·r2 GO), 봉인·평가 1회 Q1 GAIN, 결과 감사 r1 CONFIRMED(서술 수리).
