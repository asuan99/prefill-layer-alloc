# 하네스 감사 r2 (2회 중 마지막) — GPU 관문 Job 수집부, diff 28774ee1..766737c2, 2026-12-19, claims-auditor (메인 세션이 옮겨 적음)
새 라벨 추정량 없음. CPU 정적 대조, scratch 변이 26개(PYTHONDONTWRITEBYTECODE=1), job2 식 시간 모형 [유도] 예보. 스크립트 scratch tools/mut.py·m1.json·m2.json·tm.py.

## 종합: 봉인 가능 — GO-with-caveats (死因 0)
B-1 수리 확인, B-2는 사용자 결정 (다)로 해소(식 시간 예보에서 C1a 세 arm 모두 실현, C1b는 C1에서 +9.6 %까지), MAJOR 1–4 수리 확인. 새 MAJOR 2건(N-1 시험, N-2 문언)은 기계적. 아래 "봉인 전 필수"를 마친 바이트로만 봉인. 3회차 감사 없음 — 완료 확인은 메인 세션이 시험 통과와 문언 대조로.

## 수리 확인
B-1 엔진: _mixed_ok = pb ∧ K0 ∧ ¬gate ∧ ¬cost ∧ ¬cost_log, sha 90d06dad 일치. 변이 e3(K0 제거)·e4(gate 제거)는 행동 시험이 잡음, e2(cost 제거)는 동치 변이, e1(cost_log 제거)은 행동 시험 통과·sha 고정만 잡음 → N-5(MINOR). World test_C11b는 로컬 엔진 없어 skip. · B-1 하네스: BOOT_MIXED_EXPECT에 L, M0·L에 flag/ M1에서 빼기 변이 → BOOT_INVALID, TestEngineValidate 양방향. · B-2 (a) 예보 아래 표 · (b) 부분(선택되지 않은 변형의 FAIL·C3 대 C4 정의역 미등록 → N-2) · (c) 자료 확인(조건부: C3·C4에는 iter_comp 없음; 변형 배선 시험 없음 → N-1) · MAJOR 1–3 확인(변이 h8–h11·h14–h16) · MAJOR 4 상수만 확인 · MINOR 대부분 확인(h12·h13·h17).

## B-2 실현 예보 [유도] (반복 시간 = F(o+c) − F(o) + c0, 시간 척도 e = −10…+10 %, 21점)
C1a (1.2,3.0)·(1.2,4.0)·(1.2,2.0): C1 21/21, C3·C4 21/21. C1b (2048,2.3,1.0): C1 20/21(e ≥ +9.7 % 실패), C3·C4 21/21 · (2048,2.3,0.8): 20/21 / 20/21(+10 % 실패) · (2048,2.3,1.3): 20/21 / 21/21 · (8192,1.5,2.0): 0/21 / 21/21. C1b 상한 기전: refuse 경계 t3에서 s_i(S1) = 3.317 − t3 > p̂(S2 2048) = 0.226 → t3 ≤ 3.091 s, 예보 t3 2.818 s.

## 새 지적
N-1(MAJOR 시험): 변형 배선 변이 h2–h6가 47개 시험 통과 → 요청 사양에서 trial별 S2 n·delay·slo·phase 대조 시험. N-2(MAJOR 문언): 선택되지 않은 변형의 FAIL 처분, C3 대 C4 정의역 → 등록 문장 (i)–(iii). N-3 실행 순서 문언, N-4 "PG K1과 같다" 낡음, N-5 PB+K0+COST_LOG(gate 없음) 음성 사례, N-6 시험 이름.

## 봉인 전 필수
1 N-1 시험 + h2–h6 실패 확인, N-5 사례 2 PREREG 등록 문장 (i)–(iii) 3 N-3·N-4 문언 4 placeholder: CONFIG_SHA256, 홀수 창 14개 WINDOW_HASH·WINDOW_N(preflight --print-registry; seal-check 현재 29건) 5 CG_HARNESS_SHA256을 CG_SEAL_FILES 16개 + 봉인 PREREG 하나(DRAFT 이름 확정)로 트리 최종 뒤 작성; EXPECT_PB_SHA256 90d06dad는 엔진을 더 고치지 않을 때만 유효 6 장부·변이 기록은 봉인 바이트 확정 뒤 1회, PYTHONDONTWRITEBYTECODE=1.

## caveat (닫힌 칸 결과, 인용 금지 문장) — PREREG §0 앞 r2 문단에 문자 그대로.

## 분석기·Q10 재생 조건(r1의 1–8에 추가)
1 변형 선택을 출력 없이 먼저 계산(iter_comp·resume·refuse·요청 시각만) → selection.json(sha) 뒤에 출력 비교; 선택 함수가 출력 ids·logprob를 읽지 않음을 필드·AST 시험 2 C1 유효 서명: iter_comp 한 반복에 S2 2048 + L 6144, resume parked·position 1, L offset 기록(C1 예보 16384, C3·C4 8192), S2가 그 반복에 late 아님; 변형별 실현 건수·비실현 사유 표 3 C3·C4에는 iter_comp 없음 — 짝 서명은 resume (kind, position, prefilled)와 server.log prefill 줄(형식 먼저)로만, chunk_tokens 쓰지 않음 4 C1b는 refuse·정지 수·max_parked·완료를 변형 × trial 표로, 실측 t3 대 예보 2.818 s 기술값 5 (i)–(iii) 그대로 구현, 규칙마다 가능한 결과→라벨 표를 docstring에 먼저 6 Q9·Q12 FAIL 모집단 = RUN_DONE.boot_runs_all + origin_jobs/, M 결손은 probe_table.

## 메인 세션 처리(2026-12-19)
필수 1: 시험 check_s2_variant_wiring(요청 레코드 meta에 runner가 예약한 delay_s를 남기게 하고 n·slo·delay·phase·tid 대조; 시험 시계가 sleep을 줄여서 실제 송신 시각 대신 예약 값을 대조), 변이 h2·h3b(c1b delay 고정)·h4·h5·h6 모두 실패 확인(c1a 변형은 delay가 모두 1.2라 원 h3는 동치 변이), N-5 사례 추가, 시험 이름 정정; 47 + cost 15 OK. 필수 2·3: PREREG에 반영. 필수 4–6은 분석기 작성 뒤 봉인 단계.
