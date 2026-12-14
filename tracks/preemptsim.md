# TRACK: preemptsim   (worktree `../prefill-layer-alloc-preemptsim`, branch `preempt-sim`) — 파일 위치 `<worktree>/tracks/preemptsim.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.
> 2026-12-14 harness 수정으로 등록(트랙 파일 없이 시작된 작업을 사후 등록). 아래 상태는 결과 파일에서 옮겼고 세션 대화는 보지 못했다 — 이 트랙 세션이 다음 handoff에서 덮어쓸 것.

## 목표
다중 GPU 선점형 스케줄링(2026-12-05·12-13 결정, `reports/decisions/DECISIONS_external_2026-12-14.md`)의 **투자 관문**: GPU 0으로 (A) deadline 여유 기반 선점이 비선점 최선보다 달성률을 올리는가(재생 시뮬레이터), (B) 동시 요청 출력 불일치의 원인 좁히기.
## cost model 기여
- 채우는 칸: 미지정(선점 처분 비용 항은 COSTMODEL에 칸 없음 — promote 때 제안)
- 이번에 알게 된 것: 없음(전부 CPU 재분석·미감사·인용 불가)
- promote 필요: 예 (결정) — `DECISIONS_external_2026-12-14.md`
## 현재 상태
- A 보정 관문 **PASS**(`workspace/engine-port/results/preempt_sim/GATE_RESULT_2026-12-14.txt`, 규칙 `CALIB_RULE_2026-12-14.txt` 실행 전 커밋 `f339e707`): Job 2로 적합·Job 3로 관문, 4칸 p95 비 1.004–1.053, 요청별 상대 오차 중앙값 0.023–0.037. 보정 범위 = FCFS만.
- A 주 지표 퇴화: TTFT ∧ 누적 deadline은 0.9·1.2 λsat에서 FCFS <10 % → 주 칸을 0.6 λsat로(사전등록 초안 §6.1).
- A 사전등록 `PREREG_PREEMPT_SIM_rev0_DRAFT_2026-12-14.html` 초안·미감사·미봉인.
- B 결과 감사 r1(1/2 사용) `workspace/engine-port/results/mismatch_cpu/VERDICT_mismatch_cpu_r1_2026-12-14.html`: BLOCKER 0·MAJOR 6·MINOR 4, 인용 금지 문장 상한 초과 → 정본 미반영·트랙 수준 사후 기록. 정본 경로는 GPU 확인 Job.
## 다음 행동
1. 사전등록 초안 사용자 검토 → 정책 코드·시험 → claims-auditor 하네스 감사 1회(새 "재생 시뮬레이터 층" 적용) → 수리 → 봉인.
2. B: 감사 r1 MAJOR 6건 반영 → 2회째는 diff만.
## 사용자 결정 대기
- **사전등록 rev0 초안 검토** — 봉인 전 사용자 확인 요청(수정 프롬프트 진행 3) / 주 칸 0.6 λsat·등급 최소 건수 200 확정 여부.
## 실행 중·미회수 Job
- 없음(GPU 0)
## 금지 서술 (링크만)
`VERDICT_mismatch_cpu_r1_2026-12-14.html` 인용 금지 문장 · 재생 결과는 서빙 이득으로 인용 금지(claims-auditor N4 예외 조건)
## 최근 로그 (최근 5개)
- 2026-12-14: 트랙 파일 사후 등록(harness P0 수정). 보정 관문 PASS, 사전등록 초안, 불일치 CPU 분석·감사 r1.
