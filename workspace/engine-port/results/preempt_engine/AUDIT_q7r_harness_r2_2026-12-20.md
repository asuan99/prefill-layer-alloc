# Q7 재설계 하네스 감사 r2 (최종, 2회 중 2회) — 2026-12-20

- 감사자: claims-auditor (read-only), 대상 diff `c2f18f6f..c457a09b`
- 판정: **GO** (死因 0, BLOCKER 0). r1 11건 전부 REPAIRED. 감사 상한 도달 — 같은 설계 3회째 감사 없음.

## 실행한 검사
- 시험 4모듈 183/183 OK; G5 `sha256sum -c CG_HARNESS_SHA256` 34/34 OK.
- 되돌림 변이: 수리를 하나씩 되돌려 새 시험 실패 확인(#2 세 변이, #5, #7 두 변이, #8 `>=`→`>`, #9 자르기 삭제).
- 봉인 모의(scratch): rev1 복사본 + `q7r_mkseal.sh` → 봉인 목록 42줄(engine_digest 포함), 봉인 뒤 새 시험 37/37 OK, `prereg_path`=rev1.
- #7 거짓 FAIL 경로 없음: `preempt_pb.py:626-638` gate=true 반복은 `_park(s,"decode")`만, 대상=chunked_req, cost 기록 chunk_rid 동일(`:720,763`); urgent(`:659`) 도달 불가.
- PREREG rev0.3 word-diff: 표시된 `[하네스 감사 r1 #n]` 문장(§2 #1, §3 #6, §5 R1 #2·#7, R2 #10) + §9 표 5행 외 변경 없음.

## 새 지적 (MINOR 2, GPU 낭비 없음, 재감사 불요)
- N-a 시험 강도: `res["Q9"]`를 상수로 바꾼 변이를 못 잡음 → 수리: 봉인된 `A.q9` 결과와 정확히 같음을 단언.
- N-b 분석기: 봉인 뒤 rev1이 2개 이상이면 조용히 DRAFT로 후퇴 → 수리: `analyze()` 진입 시 거부.

## 사후 조치 (이 세션, 감사 뒤)
- N-a·N-b 수리 반영. N-a 단언은 변이(`{"label":"PASS"}`)에서 실패·원복에서 통과 확인. N-b 거부 시험 추가. 4모듈 184/184 OK, G5 봉인 34/34.
