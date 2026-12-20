# G6 비교 PREREG 설계 감사 r2 (최종, 2회 중 2회) — 2026-12-20

대상 diff `01ed04b9..5404fdee` + Sarathi 예보(8939eb5f). 감사자 claims-auditor(read-only). 새 추정량 0. 예보 재실행 출력 바이트 동일.
판정: **GO-with-repairs**. 판정 짝 FP1−FN 死因 0. 수리는 봉인 전 문구·스크립트. 3회째 감사 없음 → U1은 사용자 결정.

## N1 (MAJOR) 예보가 a0를 두 번 셈
Q11 정의 `f_i = (dt − F(c) − (d_i − a0))/a0`(cg_analyze.py:1458) → T = F(b) + (d − a0) + f·a0. `g6_sarathi_forecast.py` `T()`는 F + a0 + a1·nr + a2·ctx + f·a0로 a0(12.79 ms)를 한 번 더 더함. 수리값[유도]: nr_med 7 고정부 52.0 ms(64.8 아님) · 가능한 b 있음: 최대 96(Lu)/64(Uu) · 그 b 용량 0.22/0.15 req/s < 0.483 → **FOLD 불변**(no-b 가지가 아니라 용량 가지) · b=256 용량 0.477(ρ≈0.92), 섞인 반복 66%가 TPOT 초과(100% 아님). 철회 문장: "가능한 b 0개", "고정 부분 약 65 ms", "용량 0.43 < 부하 → 과부하"(RESULT·JSON·PREREG §0/§3). 결과: rev0의 대체값 b=256은 "b 불가"일 때만이었으므로 근거 규칙이 없어짐; 규칙상 b = 64–96, 예측 ρ≈2–3. 수리: `T` 고침(nr≥1에서 a0 뺌)·재실행·"결함 수리 1회, 값 철회·라벨 FOLD 불변" 재커밋·SAR 문구 재작성.
예보 확인(N1 외 통과): 규칙 커밋 53f02047(20:19) → 예보 8939eb5f(20:22) 순서 · 기계적 적용 · TPOT 69.03 = config slo.tpot_s · f 단위 a0 배수 · nr 분포 = 이전 서빙 N3 server.log 4개(prefill 2136줄). 반전 시험: nr_med→nr=1 불변(최대 b 192, 용량 0.34) · 용량 문턱은 b≥288(수리)/320(스크립트) 필요, 가능 b 범위와 안 겹침 · f 양 끝 불변. MINOR: 로그에 예열·프로브 prefill 포함 → Lbar↓·용량↑ = KEEP 쪽 편향이라 FOLD 견고, 공시.

## r1 지적 처리
| # | 상태 | 비고 |
|---|---|---|
| 1 | PARTIAL | 짝 B 강등 §0/§3/§12 D-1, 예보 수치 오류(N1)·SAR b 규칙 없음 |
| 2 | REPAIRED | T 제거, A-1 조건부 문구, preempt_pb.py 참조 §1 |
| 3 | REPAIRED | §5 0.98×/0.95× 곡선, 스로틀 비율, decode step 비, A-5 원문 |
| 4 | REPAIRED | t(.9875,7)=2.841, h=1.004·SD → 1.41/2.51/3.42/5.02 |
| 5 | REPAIRED | 8 Job × 1 round, 단위 = round |
| 6 | REPAIRED | GPU UUID 노드, 공변량만 |
| 7 | PARTIAL | 우선순위 라벨 상호배타, 그러나 headline 분할이 점 라벨(N2); NO_COMPARISON의 F0 퇴화 시험이 유효 F0 round 0이면 미정의(minor) |
| 8–11 | REPAIRED | 튜닝 비대칭 §3, 처치 셋, 4/4 순서, §9 고정 문장 |
기타: 판정 짝 하나에 97.5% 유지 = 데이터 전 고정한 더 엄격한 수준, 수용 — **97.5%를 유일한 판정 CI 수준으로 등록**(분석기 상수 일치 확인). caveat A = 5(상한), Q10 고정 문장은 G5 결과 공시라 셈 밖; 6번째면 "설계 재작성". A-4·10.3 h 추정 OK: drain 상한 600+300 s(sv_runner.py:120), 칸마다 새 서버라 대기열 이월 없음, SAR 최악 초과 Job당 +3 min.

## 새 지적
- N2 MAJOR(confound 16): §7-1 3순위·§8 A_ABOVE 두 행이 점 Δ≥3으로 갈림(§6 스스로 경계 칸 "실제로 반반"). 수리: 문턱 3에 구간 3분(가드레일과 같은 형식) L>3 HEADLINE / U<3 NOT_HEADLINE / 그 밖 HEADLINE_UNRESOLVED → "Δ<3" 행; 도달표 갱신(L>3은 Δ ≥ 3 + h, 예 Δ=5면 SD ≤ 1.9).
- N3 MINOR: "끊긴 Job은 새 이름으로 같은 창"은 인프라 손실(DONE 없음·VESSL 실패)만 허용; 판정 arm 오류·trace hash 불일치·FAULT로 무효인 round 재제출 금지(선택적 중단).
- N4 MINOR: FP1이 SAR 직후 3 Job(J3/J4/J8), FN 2 Job(J5/J6) — 포화 근처 arm 옆 순서 불균형(confound 5). 수리: SAR을 모든 Job 마지막에 두거나 제거.
- N5 MINOR: "Sarathi는 예보와도 대조"에 등록 비교량 없음 → 기술값만, 라벨·문장 없음; 금지 문장에 "Sarathi@b가 과부하/붕괴"(b 명시 없이) 추가.

## U1 (사용자 결정) — SAR arm
무엇: SEDF+Sarathi@b 기술 arm(10.3 h 중 약 1.8 h). 왜: N1 수리 뒤 b=256은 규칙 근거 없음; 규칙의 b(64–96)는 ρ 2–3 예측 → 대량 abort·정보 없음; 분기표 어느 행도 SAR에 의존 안 함, 기존 기법 비교 문장도 안 나옴. 선택: (a) SAR 제거, 약 8.5 h **[권고]** (b) b=256을 규칙 없는 기술 점으로 명시, 모든 Job 마지막 (c) 규칙의 b(64 또는 96, 끝점은 사용자 선택), 과부하 예상. 판정 짝 FP1−FN은 셋 모두 영향 없음.
