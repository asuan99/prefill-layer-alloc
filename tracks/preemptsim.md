# TRACK: preemptsim   (worktree `../prefill-layer-alloc-preemptsim`, branch `preempt-sim`) — 파일 위치 `<worktree>/tracks/preemptsim.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.
> 2026-12-14 harness 수정으로 등록(트랙 파일 없이 시작된 작업을 사후 등록). 아래 상태는 결과 파일에서 옮겼고 세션 대화는 보지 못했다 — 이 트랙 세션이 다음 handoff에서 덮어쓸 것.

## 목표
다중 GPU 선점형 스케줄링(2026-12-05·12-13 결정, `reports/decisions/DECISIONS_external_2026-12-14.md`)의 **투자 관문**: GPU 0으로 (A) deadline 여유 기반 선점이 비선점 최선보다 달성률을 올리는가(재생 시뮬레이터), (B) 동시 요청 출력 불일치의 원인 좁히기.
## cost model 기여
- 채우는 칸: 미지정(선점 처분 비용 항은 COSTMODEL에 칸 없음 — promote 때 제안)
- 이번에 알게 된 것: 없음(전부 CPU 재분석·미감사·인용 불가)
- promote 필요: 예 (결정·감사) — `DECISIONS_external_2026-12-14.md` · `DECISION_2026-12-14_engine_start.md`(claim 미반영, 결정만) · 감사 판정 `AUDIT_harness_r1/r2`, `AUDIT_result_r1`, `VERDICT_mismatch_cpu_r1`
## 현재 상태
- **A 재생 관문 = 통과**(봉인 `24e6e982`, 평가 1회 `af21713f`; 결과 `workspace/engine-port/results/preempt_sim/RESULT_PREEMPT_SIM_2026-12-14.html`): 1대·0.6 λsat·k=5에서 선점 P* 대 비선점 최선 N*(N6) TTFT 달성률 Δ +6.4 %p [5.7, 7.0], decode 쪽 −0.1 %p. 이득 원천 = Pb 규칙(Pd−Pb +0.02 %p), 회수·decode 희생은 미시험(발동 0). 결과 감사 r1(1/2) `AUDIT_result_r1_2026-12-14.md`: 라벨 재현, BLOCKER 0, MAJOR 4·MINOR 4 반영. 사후 기술값: 동시 주차 ≤1에서 +4.6 %p, 재개당 0.5 s면 decode 가드레일 실패, P* TTFT p99 > FCFS. 투자 관문이며 서빙 이득 인용 금지.
- B 불일치 CPU 분석: 결과 감사 r1(1/2) 반영 완료(`mismatch_cpu/VERDICT_mismatch_cpu_r1_2026-12-14.html`), 정본 미반영·트랙 수준 사후 기록. GPU 확인 제안(미제출).
- **결정(2026-12-14, 사용자 "1 권고대로 반영 및 2 진행", `workspace/engine-port/results/preempt_sim/DECISION_2026-12-14_engine_start.md`)**: (1) 관문 결과는 claim으로 올리지 않고 "엔진 작업 착수 근거" 결정만 기록 (2) Pb형 엔진 구현 착수(진행 chunk 1 + 주차 1, 양보 경로 포함, 재개 비용 예산 < 약 0.2 s), 서빙 실증은 Pb형 대 N6형 같은 Job·n≥4·cudagraph-ON.
- **GPU 정확성 게이트(2026-12-15 완료, Job 2개, 엔진 `8a1443fc`)**: G0·G1·G4·K1·ABORT·G5a·G6 PASS, G2/G3 등록 라벨 INCONCLUSIVE(규칙 오류; 사후 판독 PASS), 일반 재개 경로 새 칸 PASS. 재개 비용 중앙값 0 ms·정지 +1 ms(닫힌 배치). `results/preempt_engine/GATE_RESULT_pg_2026-12-14.txt`·`GATE_RESULT_unforced_2026-12-15.txt`.
- **결정(2026-12-15, 사용자 "진행")**: 서빙 비교 = F0·N3·N6·P(=Pb+N6 gate), gate 없는 Pb 제외 · Job 2개×2 라운드 · 엔진 `8a1443fc` 고정 · 시뮬레이터 미반영 2건은 공시만. 매개변수 = 엔진 제약 재튜닝값(`preempt_sim/out_2026-12-15/`). 문서 `results/preempt_engine/PREREG_SERVE_pb_vs_n6_rev0.1_DRAFT_2026-12-15.html`.
- **결정(2026-12-15, 사용자 "진행")**: 서빙 비교 주장 = 첫 토큰 기한까지(goodput 아님, 예상은 오히려 하락), 감사 r1(1/2) 지적에 따른 판정 규칙 5건 변경. `results/preempt_engine/AUDIT_serve_harness_r1_2026-12-15.md`, `PREREG_SERVE_pb_vs_n6_rev0.2_DRAFT_2026-12-15.html` 0-1절.
- **결정(2026-12-16, 사용자)**: Job에 시간 제한을 걸지 않는다(예상 시간은 예측용). 서빙 하네스의 190분 한도 삭제, `PREREG_SERVE_pb_vs_n6_rev0.4_DRAFT_2026-12-16.html`.
- **결정(2026-12-16, 사용자 "권고대로 진행")**: P의 면책 = 창 안 이 GPU의 하드웨어 Xid 8종만, 밖에서 끊긴 Job이라도 온전히 기록된 P 오류는 불합격. rev1 봉인 `PREREG_SERVE_pb_vs_n6_rev1_2026-12-16.html` + `SV_HARNESS_SHA256`. 감사 r2 뒤 수정은 시험으로만 확인.
- **2대 시뮬레이터 비교(2026-12-16, [유도]·미감사, 기준 선커밋 `cdfd19a5`)**: 길이 16k 분리 배분에서 P−N6 = +1.1 %p(0.60·0.75 λsat, 1대 +5.0·+3.5), 라벨 NO_ROOM·NO_GAIN. 배분이 나쁠수록 선점 이득이 크다(번갈아 +5~6). `results/preempt_sim/out_2026-12-16/RESULT_TWOGPU_2026-12-16.html`.
- **대화 재사용 세기(2026-12-16, [유도]·미감사)**: 지금 재생 방식(시간 약 7.7배 늘림)은 이어지는 대화의 재사용을 사실상 없앤다(Job 3 실측: 512토큰 넘는 재사용 0건). 대화 단위로 골라 같은 부하를 만들면 GPU 메모리 안에서 약 10%, KV 한도만 보면 27%, 무제한 32%. 파일 `results/preempt_sim/reuse_*.py`, `out_2026-12-16/REUSE_*.json`.
- **관련 연구 대조(2026-12-16)**: Premix(arXiv 2612.17776)가 prefill 양보·상태 인지 배분·GPU 간 상태 이동을 이미 결합. 출력 중 요청은 다루지 않음. `results/preempt_sim/RELATED_premix_2026-12-16.html`. "응답 끝 상태만 저장"은 기존 기능이고 Nano 기본 대화 형식에서는 재사용이 안 될 가능성이 높음.
- **대화 재사용을 넣은 2대 비교(기준 `cb8a737f`)**: P−N6 +0.7(0.60)·+0.8(0.75) %p, 상태 복사·응답 끝 저장·정지 요청 이동 모두 NO_GAIN/NO_ROOM. `out_2026-12-16/CONV_*.json`.
- **출력 중 요청 축출(기준 `ac2282f5`)**: 세 칸 모두 NO_GAIN → 후보 접음(평가 표본에 부족이 거의 없었다는 약점 공시). `out_2026-12-16/RESULT_SEATS_EVICT_2026-12-16.html`.
## 다음 행동
1. 서빙 비교 Job A 회수·유효성 확인 → Job B 제출(승인됨) → 두 Job이 끝난 뒤 비교 → 결과 감사.
2. 선택: 관문 결과 감사 r2(diff만), B 감사 r2.
## 사용자 결정 대기
- 논문 중심 주장: 2026-12-16 CPU 계산 넷(배분·대화 재사용·상태 이동·축출)이 모두 선점 이득을 지지하지 않고 Premix가 조합을 선점함. 12-13 결정(선점 중심)을 유지할지. 권고 = 새 선점 실험을 멈추고 방향 재검토.
## 실행 중·미회수 Job
- Job A `pdmux-preempt-serve-ee88f67-20261216000711`(제출 2026-12-16 00:07 UTC, 배정 대기)
## 금지 서술 (링크만)
`VERDICT_mismatch_cpu_r1_2026-12-14.html` 인용 금지 문장 · 재생 결과는 서빙 이득으로 인용 금지(claims-auditor N4 예외 조건)
## 최근 로그 (최근 5개)
- 2026-12-15: GPU 정확성 게이트 2 Job 회수, 엔진 제약 재튜닝, 서빙 비교 설계 결정 4건.
- 2026-12-14(2): 사전등록 rev1 봉인·튜닝·평가 1회(통과), 기술값 조건, 결과 감사 r1 반영, 결정(claim 미반영·엔진 착수).
- 2026-12-14: 트랙 파일 사후 등록(harness P0 수정). 보정 관문 PASS, 사전등록 초안, 불일치 CPU 분석·감사 r1.
