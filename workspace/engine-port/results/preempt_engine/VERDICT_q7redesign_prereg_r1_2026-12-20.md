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
