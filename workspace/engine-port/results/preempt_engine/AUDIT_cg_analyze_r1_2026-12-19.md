# 분석기 감사 r1 (2회 중 1회째) — cg_analyze.py · cg_q10_replay.py · test_cg_analyze.py (e8714968), 2026-12-19, claims-auditor (메인 세션이 옮겨 적음)
새 라벨 추정량 없음. CPU, PYTHONDONTWRITEBYTECODE=1. 시험 68 재실행 OK. scratch aud/e1.py·e3.py·e4.py·e6.py.

## 종합: GO-with-fixes (지금 바이트로 봉인 불가), 死因 0
라벨 규칙은 등록대로: Q1 독립 재구현 표본 5/5 일치(구간 차 ≤ 0.0004), Q2 t 구간 1e-9, Wilson 380 → 0.98999 INCONCLUSIVE / 381 → 0.990018 PASS, Q10 비율 1에서 16/16 원본 KEngine과 동일, 곱한 덩어리 parked 1662 + yield 28 = 재개 카운터, trivial 0, 주입 뒤 복원.

## BLOCKER
B-1 봉인 목록 누락(cg_spec.py:179-185): cg_analyze.py, cg_q10_replay.py, test_cg_analyze.py, Q10 import(kpark_sim, cost_rule_sim, posthoc_engine_retune, ps_engine, ps_run와 하위 import). 출력 눈가림 선택은 코드 바이트가 자료보다 먼저 고정돼야 우회 불가; 프로세스 안 selection.json sha 확인은 장식. 수리: 전부 CG_HARNESS_SHA256에, CG_RESULT.json에 분석기 자신의 sha.

## MAJOR
M-1 Q9가 R 창 요청 오류를 안 셈(cg_analyze.py:1110-1115) — E1: 창 요청 하나에 Scheduler 예외 → Q9 PASS. 수리: window 칸 포함, error ∧ ¬aborted_at_drain.
M-2 Q9 R14 진행 보장 불변식 미구현(엔진에 위반 이벤트 없음). 수리: ITER_SYNC boot(R·C1·L·M1)에서 iter_sync·iter_comp로 판정, C2–C4는 판정 불가 범위 공시.
M-3 Q7-R·C1b "max_parked ≤ 1"은 항등식(preempt_pb.py:567, 정지 자리 하나) → 사용자 결정 U1.
M-4 C3 대 C4에서 c1b·c1c 출력 비교가 조용히 빠짐(러너가 out_ids 미저장) → 러너 keep_ids=True(요청 본문 불변), 분석기는 미비교 짝 수 보고·> 0이면 그 프로그램 INCONCLUSIVE.
M-5 C3 대 C4 (ii)는 서명 조건 때문에 거의 항등식 — E2b: C4 trial 1/3에 정지 추가 → PASS(짝 2), 전부면 INCONCLUSIVE, FAIL 없음 → 사용자 결정 U2.
M-6 Q10 병합이 비등록 재생(reps 50 dry-run)을 받음 → registered_reps·seed 20261218·TUNE 16·kinds (parked, yield) 아니면 거부.

## MINOR
Q6 결합 미검증이면 FAIL도 INCONCLUSIVE(LOG_JOIN)로(E6: 오프셋 3이면 chunk_left 420/420 일치 — 보호 규칙 필요, 시각 일관성 0/423이 잡음) · 시계 offset 편향(_emit t = hook 시작, wall = 기록 시점; boot 이벤트만의 offset 병기) · CC 필터 n ≥ 2048·요청 오류 제외 누락 · T975 df 15까지(16 초과 KeyError) · C1b problems trial 처리 일관성 · Q8 우선순위 문장(REF 불안정 vs TEST 불일치) · Q12 섞임 실현 정의 등록 문장 · M0 장면 오류 표시 · §7 Q12 첫 줄 문장 · 8-4에 Q7 칸별 라벨 · Q7 FN에 #new-token ≤ chunk_left 독립 대조.

## 15개 판단 분류
(1) 허용 + 등록 문장, FAIL도 내리도록 수리 (2) 허용 + 공시(부분 항등) (3) 등록 변경 U4 (4) 허용 + 등록 문장 (5) 문언 일치, 정지 0회 FAIL은 U3 (6) 허용 + 공시 (7) 집계 허용, R 칸 판정은 항등식(M-3, U1) (8) 결함 M-4 + 항등성 M-5(U2) (9) 허용 + 등록 문장 (10) 상태 목록 허용, 창 칸 오류·R14 결함(M-1, M-2) (11) 허용 + 등록 문장 (12) 허용 + 등록 문장 (13) 등록 변경 U5 (14) 등록 일치 (15) offset 종류·꼬리 미보고 일치, 중복 제거·창 소속 허용, CC 결함(MINOR), offset 편향 공시.

## 사용자 결정
U1 max_parked 항등식: (a) 이벤트 열에서 동시 정지 수 재구성(정지 중 rid의 resume·abort_parked 없이 다른 park → 위반)으로 판정량 교체 — 권고 / (b) 항등식 공시.
U2 C3 대 C4 (ii): (a) (iii) 유지 + 서명 불일치 짝 수·그 짝의 정지·재개 열 차이 기술값 + 인용 금지 "C3 대 C4 PASS는 서명이 같은 짝의 출력과 정지 reason이 같다는 뜻이다. COST_LOG가 정지·재개 궤적을 바꾸지 않았다는 뜻이 아니다."(C_closed 4개째) — 권고 / (b) 서명 조건 없이 tid 짝 전체(시각 deadline 때문에 거짓 FAIL 위험).
U3 C1b (ii) 정지 0회: (a) 문자 그대로 / (b) 정지 0회 trial = 미실현, 정지 ≥ 2·max_parked 위반·미완료만 어느 변형에서든 FAIL — 권고.
U4 Q6 모집단: §1 표를 "R 칸"으로 정정 — 권고.
U5 Q5 (b): 구현(serve_chunk_time rev2 방법 이식) — 권고 / 등록에서 삭제.
U6 (1)(4)(9)(11)(12)(15) 구현 선택을 봉인 PREREG에 한 문단으로(라벨 불변).

## 봉인 전 필수
1 B-1 2 M-1·M-2·M-4·M-6 수리 + 되돌린 변이에서 실패 확인 3 U1–U6 결정 반영(봉인 바이트 전) 4 MINOR 중 Q6 결합 FAIL 처리·CC 필터·T975 5 장부·변이 기록은 봉인 바이트 확정 뒤 1회. r2는 이후 diff만.
