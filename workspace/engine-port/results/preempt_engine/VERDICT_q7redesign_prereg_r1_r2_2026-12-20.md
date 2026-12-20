# VERDICT — Q7 재설계 PREREG 초안 설계 감사 r1 (2026-12-20, claims-auditor, 상한 2회 중 1회)

대상: `PREREG_Q7_REDESIGN_DRAFT_2026-12-20.html` rev0 + `q7r_forecast.py` v1. 판정 **GO-with-repairs**, BLOCKER 0, 死因 0. FN 이탈(chunk_rid None인 gate-on 반복을 실현으로 셈)은 건전·비항등식(엔진이 gate를 무시하면 `cg_analyze.py:1135` chunk None 분기가 모순을 낸다). 대가: FN hold_new 경로는 거의 시험되지 않음.

| # | 등급 | 내용 | 수리(rev0.1에 반영) |
|---|---|---|---|
| 1 | MAJOR | 이탈 문단 사실 오류: G5 trial 밖 gate=true 9건은 decoder 3개가 기다리던 반복(joins 3, B 0.169). "waiting ≥ 1"로는 구별 불가(confound 13) | 문장 정정, FN 신원 조건 B ≥ 0.9·F(L_FL) ∧ FL 송신 뒤 ∧ parked None, 변이 시험 (a)(b) |
| 2 | MAJOR | 예보가 FS 시간축 도착·여유 순서 B·PB urgent 정지(θ_p)·강제 재개를 빠뜨림 | 예보 v2(엔진 함수 직접 호출), FS 기한 override 30 s로 urgent 경로 분리 |
| 3 | MAJOR | 변형 간 FAIL 승계 규칙 없음 | (R1)(R2) 등록 |
| 4 | MAJOR | 라벨 결합 미등록(현 q7_gate는 gate-on 하나면 PASS) | (R3) 새 함수, 덮어쓰기 금지 |
| 5 | MAJOR | FP1 "자리 없음 → decode_park_refused" 분기는 이 구도에서 미시험 | 검사 열에서 제외, caveat C2 |
| 6 | MAJOR | 프로그램 제자리 교체는 G5 재현을 깸 | 새 이름 c1c_fl·c2a_fl 추가 |
| 7 | MINOR | 스케줄 A/B는 코드 사실(A) | scheduler.py:2273, 2286 인용 |
| 8 | MINOR | C2 ITER_SYNC 0 | 공시 |
| 9 | MINOR | trial 끝 조건이 V2 완료를 덮는지 | 하네스 시험 |
| 10 | MINOR | C3/C4 c1c 짝 재측정 안 함 | 공시로 충분 |

승계 caveat C1–C3(3개, 상한 안) = PREREG rev0.1 8절. 다음 감사(r2)가 마지막, diff 중심. r2에서도 死因이 남으면 사용자 결정.

---
# r2 (마지막, 2026-12-20, diff 13cdcf02..57204d19) — **GO-with-repairs**, 死因 0·BLOCKER 0
- MAJOR-1–6 수리 확인. FN 신원 조건이 G5 trial 밖 사례(B 0.169)를 뺀다; gate 무시 엔진은 cg_analyze.py:1135에서 모순 → (R1)로 FAIL. 예보 v2 제어 흐름 = preempt_pb.py:603-664·:755 순서와 일치. FS 기한 30 s에서 urgent 정지 0/96(s_j ≥ 24 s ≫ θ_p ≤ 1.24 s), 기본 기한이면 FP1 반복 2에서 1회.
- 새 문제: FS override는 FN 시험 분기를 바꾸지 않음; chunk_rid = FL 조건은 구조상 편향 없음; 실현 기준 선택은 행동·출력을 보지 않아 편향 아님.
- MINOR-A: 판정 가능 반복만 실현으로 셈 → (R5) 등록. MINOR-B: ε 1.2에서 FP1 실현 1개/trial, ITER_SYNC·호스트 시간 모형 밖 → 공시, 거짓 PASS 경로 없음. 권고 caveat C4 추가(누적 4).
- 반전 시험: FN 문턱 0.5–1.0·ε 0.95–1.2·S0 2.0–3.5·시계 offset 모두 판정 변화 없음.
- 결론: (R5)·공시 반영 시 이 설계의 PASS는 §8-4를 정당하게 해제. 감사 2/2 완료 → 사용자 확인 → 하네스 작성·감사. (rev0.2에 반영)
