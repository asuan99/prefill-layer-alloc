# G6 하네스 감사 r2 (최종, 2회 중 2회) — 2026-12-20

대상 diff `86da4042..644574c8`. 감사자 claims-auditor(read-only). 새 추정량 0. 판정: **GO-with-repairs** — MAJOR 3(R1–R3)은 봉인 전 분석기 코드 수리, PREREG 문턱·라벨 불변, 死因 0(자료 없음, 반전 수치 불가). 3회째 감사 없음 — R1–R3 확인은 메인 세션의 봉인 모의 시험 실행(감사 아님).

## 실행
6 모듈 225 OK · CG 34/34, Q7R 42/42 · `g6_replay_ref.py` scratch 재실행 출력 바이트 동일(F0 42.49/76.35, N3 42.39/84.45, FN 69.10/73.20, FP1 74.68/75.82, arm당 n=2097; 16창 합산 = BASELINE_eval 자체 검사 통과) · 봉인 모의(git archive + rev1 이름 복사 + g6_mkseal.sh → 46파일): **봉인 사본에서 g6 시험 41개 중 2 FAIL·1 skip**(skip은 예정). 실패 `test_final_counts_lost_indices_as_void`(test_g6_analyze.py:359)·`test_round_validity_faults_and_partial_compare`(:291) — 봉인 뒤 `committed_seal_sha()`(g6_analyze.py:137)가 실제 G6_HARNESS_SHA256을 읽고 시험 raw에 harness_seal_sha256.txt가 없어 round 2가 void. 두 시험 파일이 봉인 목록이라 재봉인 없이는 통과 불가.

## 지적별
| # | 상태 | 근거(g6_analyze.py) |
|---|---|---|
| 1 | **PARTIAL (MAJOR)** | TERMINATED/RUN_DONE 없음 규칙(:511)·완료 사본 정확히 1개(:533-560)·사본 상태 기록은 됨. (a) `carried_faults`가 J에 problem이 하나라도 있으면 [](:520) — 선점된 사본은 raw SHA256SUMS가 없어(g6_job.sh :88 전 종료) "SHA256SUMS missing"이 붙고 창 결함이 조용히 승계 안 됨; 시험은 완전한 raw를 메모리에서 고쳐 실제 경우에 안 닿음. (b) `--final`이 lost가 아니라 missing 전부를 void(:672, :684) — 완료 raw를 빼기만 해도 void. (c) `--allow-partial`이 `would_be`를 보여 줌(:699) → 라벨 보고 재실행 대 `--final` 선택 가능, 재실행 횟수 미등록. **`--final`은 등록 규칙이 아니라 자유 표면.** |
| 2 | **PARTIAL (MAJOR)** | 검사 자체는 맞고 변이 시험 있음(:146-157, :184). 그러나 committed가 None이면(:146, :657) 봉인된 raw(harness_seal_sha256.txt 있음 또는 prereg_sealed true)도 provenance_checked:false로 판정 라벨 → REFUSE여야 함. |
| 3 | REPAIRED | PREREG :122 등록 추가 표시, Random("20261220:S"/"XL")·vals[int(.025R)]/vals[min(R−1,int(.975R))]·R=10000 코드 일치(:461, :470; spec :28), 추정량 차이 명시. |
| 4 | REPAIRED | g6_runner.py:68 replay_entered, :70-73 wall_ref, 분석기 :250, 클라이언트 쪽 엄격 규칙 공시. |
| 5 | REPAIRED (MINOR 남음) | 재현·봉인. REPLAY_REF는 describe(:623)에서만, 결과 주석 기술값 — 게이트 1 준수. ±5 pp 규칙은 §8(137줄)에만. PREREG 48줄·수리표 216줄 "10절"은 "8절"이어야. |
| 6–8 | REPAIRED | PREREG :119 · g6_job.sh:75 TZ=UTC · multi_token_chunks(:71) + 시험. |
PREREG diff: 표시된 수리 줄·수리표 외 변경 없음(48줄 상호참조 주석은 #5). caveat 5 유지.

## 봉인 전 수리
- R1 (#1): carried_faults에서 인프라 손실 사본은 SHA256SUMS 없음·목록 밖 problem만 무시, 그 밖 problem은 copies에 "unopened: 이유"로(조용히 건너뛰지 않음); 디스크 raw(SHA256SUMS 삭제 + RUN_DONE TERMINATED + FN 창 결함)로 load_job → select_jobs 시험; `--final`은 lost index만 void·사본 0개 index는 거부·`--allow-partial`과 배타(또는 would_be 제거); **PREREG 7-1에 재실행 예산 등록**(예: index당 최대 1회) + 예산 소진 뒤에만 `--final` 허용.
- R2 (#2): committed None ∧ (prereg_sealed ∨ 어떤 raw에 harness_seal_sha256.txt) → REFUSE, 변이 시험.
- R3 (새): 위 두 시험을 봉인 무관하게(committed=None 명시 전달 또는 맞는 harness_seal_sha256.txt 작성) → scratch 봉인 모의 0 FAIL 확인 뒤 실제 봉인.
- R4 (MINOR): PREREG 48·216줄 "10절" → "8절".

## 사용자 결정
- 손실 index 재실행 예산(권고 1) — 숫자 없으면 `--final`은 재량 중단 규칙.
- 강제 종료(DONE 없음) 사본은 fetch.sh:29가 거부 → 그 안의 창 결함은 검사 불가 — 봉인 PREREG에 caveat가 아닌 사실로 적기 권고(caveat 상한 5).
