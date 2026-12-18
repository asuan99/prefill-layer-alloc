# 규칙층 재감사 r2 (2회째·상한) — DESIGN_kpark_engine rev1 (b5b4d93c), 2026-12-18, claims-auditor (메인 세션이 옮겨 적음)
투자 관문 · 서빙 이득 인용 금지 · 보정 범위 = FCFS(1대, Job 3 관문 셀). 추정량 공시: 새 라벨·추정량 없음, 코드 대조만.
범위: git diff b0a74faa b5b4d93c. 대조: preempt_pb.py, preempt_pb_scheduler.patch, posthoc_engine_retune.py, ps_engine.py, 로컬 dev tree schedule_policy.py(PrefillAdder)·scheduler.py(패치 미적용 트리).

## 판정
- §6-4(kpark_sim 구현 + 시험): GO-with-caveats — 구현·시험까지만. 기대값 판정 실행은 주 지표·판정 규칙 등록 전이라 승인 대상 아님. 조건 C1–C4를 설계 문언에 반영 후 시험 oracle 작성.
- §6-5(엔진 수정): GO-with-caveats — CPU 코드·opt-in·CPU 가짜 세계 시험까지. 조건: C1–C4 반영 + tests/test_preempt_pb_pin.py(8e71a747)가 고치지 않은 채 통과. GPU 관문 Job은 launch dry-run·사용자 승인 별도. §8 순서("엔진 수정은 4번 결과 보고")는 사용자 결정.
- 死因 0, 새 caveat 0, B-1~B-5 상속 → caveat 상한 도달: 결과 단계에서 인용 금지 문장이 하나라도 더 붙으면 정본에 올리지 않고 설계 재작성.

## B1–B7 대조
B1 정확(시뮬레이터 D1에 batch_is_full 없음 → C2) · B2 정확 · B3 부분: 실제 식 schedule_policy.py:447-475에 × new_token_ratio·CLIP·hybrid-SSM 분기, "함수 하나 공유"는 R6과 충돌 → C3 · B4 근거 틀림: add_chunked_req(:602-606)가 _rem_tokens ≤ 0이면 rem_chunk_tokens로 대체 → B4 없이도 진행, r1 S4 "진행 없는 반복" 재현 안 됨, B4는 덩어리를 작게 만들 수 있음(비단조), K=1 효과 없음, hook 6에서만 의미 → C4 · B5 정확 · B6 정확(order()는 원소별 키 정렬, 부분집합 정렬도 같은 결과) · B7 문언 거짓: 현 K=1 코드가 위반(running 0, 정지 1, 긴 대기 요청이 먼저 입장해 덩어리로 이어지는 동안 정지 요청 0토큰 — 정상 동작) → C1 · S11 정확.

## 새 자유 표면
R7 K=1 기준 둘(FP1 동치 vs 엔진 결정 일치)은 동시 만족 불가: (a) D1 batch_is_full(엔진만) (b) hook 1 강제 조건(엔진 batch_is_full ∨ 대기 없음 / 시뮬 KV 막힘 :156) (c) hook 1 D5(시뮬만 :142, :157) (d) 재개 덩어리 크기(엔진 min(rem_chunk, rem_total), ≤0이면 rem_chunk / 시뮬 :144, :191은 rem_total 미참조) → C2 · S5 출력 보호 정지 적용 여부 미정 → C3 · S5 함수 위치(R6) → C3 · B4 여부 → C4. 반전 시험: 전부 예보 불가(새 시뮬레이터 없음) → 死因 아님; caveat 상한이라 문언으로 표면 제거.

## §5 등록 조건
r1 §5 요구 항목 수준 충족. 등록 때 채울 필드: 가드레일 문턱·구간 방법, 비퇴화 수치 문턱·퇴화 시 결과, 시뮬레이터 층 표의 민감도 범위 + 서비스 시간 계수 행 + 루프 구조 행.

## 조건 C1–C4 (설계 문언, 재감사 없이 시험으로 검증)
C1 R14 불변식: "정지 ≥ 1, 실행 중·덩어리 요청 없음, 이번 반복 입장 목록이 비면 이번 반복에 정지 요청 하나가 1토큰 이상 진행" + "정지 ≥ 1인 동안 진행 0토큰 반복 없음"; 현 K=1 코드에서 먼저 통과, 변이(after_loop 강제 제거)에서 실패.
C2 R7: 새 시뮬레이터는 모든 K에서 엔진 의미; 결정 일치 시험 K ∈ {1,2,4}; FP1 동치 → 창별 건수 차이 보고 + (a)–(d); §5 K=1 arm = 새 시뮬레이터 K=1 값(FP1 70.09 아님).
C3 S5: A = schedule_policy.py:447-475 식 그대로(× new_token_ratio, CLIP, hybrid-SSM 분기, mixed 0), "ratio로 줄인 추정이라 끝까지 갈 KV 보장 안 함" 공시, 출력 보호 정지에도 적용(권고), 공유 방식(중립 순수 산술 모듈 vs 두 구현 + 교차 시험) 선택.
C4 B4: 근거 정정, 권고 = B4 빼고 자기 몫만 해제 / 대안 = 유지하되 시뮬레이터에 min(rem_chunk, rem_total)·≤0 대체를 양 경로에. K=1 불변.
감사 횟수: B 2회째(상한). C2 선택이 시험에서 성립하지 않으면 감사로 돌아오지 말고 사용자 결정.

## 메인 세션 처리(2026-12-18)
C1–C4 반영 → DESIGN rev2. 선택: C3 출력 보호 정지에도 적용, 공유 = 두 구현 + 교차 시험(R6 유지) · C4 권고안(자기 몫만 해제, 시뮬레이터 재개 덩어리 크기는 엔진과 같이).
