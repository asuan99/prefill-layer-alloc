# 규칙층 재감사 r2 (2회 중 2회째, 마지막) — PREREG_COSTGATE_GATE rev1 (ea7cbbe8) + 엔진 45c145e3, 2026-12-19, claims-auditor (메인 세션이 옮겨 적음)
투자 관문 · 서빙 이득 인용 금지 · 보정 범위 = FCFS(F0). 새 라벨 추정량 없음. 반전 시험에는 이전 서빙 P boot 4개의 resume kind·forced·position 집계와 r1 수치만 썼다. scratch rev1.txt.

## 종합: GO-with-caveats(검출력: Q10), 死因 0
- r1 死因 N2(중앙값 라벨 → 분기)는 Q10 분포 재생으로, N3(C1a 생성 불가)은 기준 단순화로 해소.
- 이 등급은 실행 승인이 아니다. 실행하려면 (1) 사용자 확인 "Q10 예상 결과 = UNRESOLVED. 그러면 §8-1 둘째 행(FN − N3 공동 주 짝)이 실행된다. 이 Job의 나머지 산출(Q11·Q12·Q2·Q6–Q9)은 도달 가능하다." (2) 아래 B-1·B-2, J-1–J-4를 문구대로 수리해야 한다. 기계적 수리이므로 규칙층 재감사는 없다(상한). 대조는 하네스 감사가 한다. 문구와 다른 수리는 새 설계 → 사용자 결정.

## 수리 확인
M-1 수리됨(잔여 m-8, §5의 "1.12 부근 0" 문장은 r1에 없는 주장 → J-4) · M-2 수리됨(낡은 문장 잔존 → m-7) · M-3 부분(hook 1 강제 재개는 add_chunked_req → can_run_list → comp에 잡힘, extend는 잘린 뒤 값. hook 6 D2 강제 재개는 빠짐 → B-1. §10 Q1 행 kind 충돌 → J-4) · M-4 수리됨(조건부: S2 순서 미등록 → J-3) · M-5 수리됨(381 정확: 381/(381+3.8416)=0.99002. 시계 사상 미등록 → B-2) · M-6 수리됨.

## BLOCKER
- B-1(엔진, confound 13): _iter_comp가 after_loop 맨 앞이라 D2 _add_parked(forced) 이전에 기록 → D2 재개 반복이 comp=[]. 수리: 기록을 after_loop 마지막(모든 반환 경로)으로 + D2 시험 + 순서 되돌림 변이에서 실패 확인 + 플래그 끈 동일성.
- B-2(Q6·Q7 모집단): 엔진 시각과 클라이언트·server.log 시각의 사상, "확정 불가" 경계 폭 δ 미등록 → 자유 표면. 등록 문구는 PREREG §0-r2 2.

## MAJOR
- J-1(confound 14, r1 N2와 같은 구조): 시뮬레이터 총량은 평균이 정하는데 Q11은 중앙값 하나, c·nr 합산이 이질성을 가림. 합집합 구간 [Lu, Uu] 규칙과 "prefill만 하는 반복에 고정비 안 넣음"(이중 계산 표면 닫기). 문구는 §0-r2 3.
- J-2(항등식 위험): iter_comp.mixed_chunk = s.is_mixed_chunk는 boot 설정값(scheduler.py:906-909), 실제 섞임은 :2551-2562. 섞임 실현 규칙(decoder 클라이언트 토큰 수). 문구 §0-r2 4.
- J-3(C1a 실현): L=32768의 남은 길이는 8192 배수라 L이 앞서면 S2가 못 들어감. S2 deadline·서명 규칙. 문구 §0-r2 5.
- J-4(문서 내부 충돌): §10 Q1 행, §5 "1.12 부근 0" 삭제, o = iter_comp offset.

## MINOR m-1–m-8
m-1 1 ms 양자화 문장 틀림(ITER_SYNC 시계 = synchronize 뒤 perf_counter) · m-2 c=8192 탐침은 F(8192 − nr) · m-3 (집단 × c) 층화 재표집 · m-4 decode만 하는 반복 = iter_comp 없음 또는 comp=[] · m-5 짝 없는 resume 건수 경로별 보고 · m-6 caveat 결과별 배분표 · m-7 낡은 문장 · m-8 Q10 곱하는 덩어리 규약.

## 반전 시험 (요지)
Q10 c0 규약 뺌↔안 뺌 → 불변(+0.93 [−0.24, 2.12] / +1.00 [−0.59, 2.52], 둘 다 UNRESOLVED) · Q10 직렬화 몫 1.05 → 반전 미생성, 방향은 FP1에 불리(R-1) · Q12 "0 포함 → PASS" → 이름만 바뀜, 형식 위반이라 UNRESOLVED로 · Q11 합산 영역 → 원자료 없음(J-1) · Q6 δ 0→∞ → 경계 결함이 FAIL→PASS 가능(B-2) · D2 누락 → 단위 수 감소(값 비의존).

## caveat 결과별 배분 (각 ≤ 5)
R/Q10: 설계 감사 C1, r1 C3′·G-a·G-c, R-1(문장은 PREREG §13). L/Q2: r1 G-b. M/Q11·Q12: M-a, M-b, M-c(문장은 PREREG §13).

## 봉인 전 필수 문구 1–7
B-2 offset·δ · J-1 합집합·고정비 · J-2 섞임 실현 · J-3 S2 순서·서명 · Q12 라벨(D_M1=0 또는 hi≤0 → PASS / lo>0 → MIXED_WORSE / 그 밖 UNRESOLVED, §8-3 같은 행) · J-4 두 정정 · 결과 첫 줄 "Q10 예보 = UNRESOLVED. 이 Job은 FP1 − FN을 주 짝으로 올릴 가능성이 낮다."

## 하네스 작성 범위
지금: cg_spec·cg_runner·cg_job.sh 수집부(C1–C4, M1/M0, L, R 14창, A/B 2창, 기판·클럭). 러너는 모든 요청의 토큰별 클라이언트 수신 시각, server.log, preempt_events.jsonl(iter_sync·iter_comp)을 저장. 열어 둘 자리: C1a S2 deadline 값(J-3 문구 뒤), 모듈 sha 고정(B-1 커밋 뒤). 아직 쓰지 말 것: cg_analyze, Q10 재생 스크립트(문구 1–6 반영 뒤). 변이 t1–t10·B-1 순서 되돌림 시험은 봉인 바이트 확정 뒤 장부로 한 번.

## 메인 세션 처리(2026-12-19)
B-1 엔진 수리(after_loop finally, 모듈 eb99bbfc), 시험 test_iter_comp_sees_d2_forced_resume 추가, 순서 되돌린 scratch 사본에서 그 시험 실패 확인, 80 OK. 문구 1–7·m-1–m-8을 PREREG §0-r2와 본문에 반영(§4 Q11·§8-3 표를 J-1에 맞춤).
