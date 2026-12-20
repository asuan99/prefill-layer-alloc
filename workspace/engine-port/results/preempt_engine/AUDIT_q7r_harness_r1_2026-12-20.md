# Q7 재설계 하네스 감사 r1 (최대 2회 중 1회) — 2026-12-20

- 감사자: claims-auditor (read-only), 대상 커밋 `c2f18f6f` (봉인 전, GPU 실행 없음)
- 판정: **GO-with-repairs** (BLOCKER 0, MAJOR 2, MINOR 9). 수리는 전부 CPU, mkseal 전.

## 확인된 것
- 새 시험 31/31 OK, G5 cg 시험 146/146 OK. G5 `sha256sum -c CG_HARNESS_SHA256`(engine-port/ 기준) 34/34 OK.
- c2f18f6f의 PREREG 변경은 문구(tag 줄 + §2 구현 한 줄)뿐, 등록 내용 불변.
- 상수(§3)·실현 규칙(§4)·R3/R4/R5·변이 (a)(b)(c)가 실제 코드 경로를 탐·rc 13/16·rev1 없으면 봉인 거부·`closed_fl` 프로세스 내 등록·caveat C1–C4 원문·hold_new 기술값만 — 모두 등록대로.

## 발견
1. **MAJOR** Q9(FAIL 계수 규칙, 모든 Job·모든 boot)를 계산하지 않음 (`q7r_analyze.py:149-163`). 수리: `res["Q9"]=A.q9(raw)` 별도 라벨, rev1에 "Q9 별도 보고".
2. **MAJOR** R1 구멍 두 개: (a) problems 있는 trial은 `q7_gate`가 모순 검사를 건너뜀 (`cg_analyze.py:1121-1122`); (b) DONE 아닌 cell은 `combine` 전에 INCONCLUSIVE 반환 (`q7r_analyze.py:107-108`). 실패 예: V0 trial0에 problem + gate-on 창 안 prefill 줄, trial1·2 깨끗이 실현 → PASS(등록상 FAIL). 수리 (i) 채택 권고: 모든 trial(FAILED cell의 trials.json 포함)을 problems 비운 채 모순 검사, 실현 판정은 problems trial 제외.
3. MINOR 봉인 후 실패할 시험 2개 (`test_q7r_harness.py:78-79`, `:166-170`) → G5 방식(트리 복사 후 거부 시험)으로.
4. MINOR plan·분석기·caveat 시험이 DRAFT PREREG를 가리킴 (`q7r_spec.py:44`, `q7r_analyze.py:37`, `test_q7r_analyze.py:246`) → rev1 glob 해석, rev1 sha256을 결과에 기록.
5. MINOR "resume 없음" 미강제 (`cg_runner.run_boot`가 DONE cell 건너뜀) → out/cells·out/boots 존재 시 EXIT_PREFLIGHT.
6. MINOR §3 문구("decoder 끝까지 대기")와 코드(FL/FS join 뒤 decoder abort, `cg_runner.py:357-361`) 불일치 → rev1 문구 수정. 라벨 영향 없음.
7. MINOR FP1 park 검사가 §4("FL, reason decode")보다 약함 (`cg_analyze.py:1123,1145`). 엔진상 다른 park 불가라 false-PASS 경로 없음 → (FL rid, decode) 아닌 park 계수 추가, rev1에 모순/기술 중 무엇인지 등록.
8. MINOR 변이 (a)가 거침(B=0.169 vs 0.9F=3.03) → B=0.9F 정확히·±ε 사례 추가.
9. MINOR "timing_view만 읽음"이 구조적이지 않음 → requests를 `A.ALLOWED_REQ_FIELDS`로 잘라도 `realizing()` 결과 동일함을 시험.
10. MINOR R2 "첫 실현 variant" 두 해석(≥2/3 실현된 첫 variant vs 하나라도 실현된 첫 variant). 반전: V0 1/3·V1 3/3이면 PASS↔INCONCLUSIVE. forecast v2상 전 variant 실현이라 실제 반전 예상 없음 → rev1에 해석 명시.
11. MINOR (G5 상속) `scripts/bootstrap/engine_digest.py`가 봉인 목록 밖 → `Q7R_SEAL_FILES`에 추가.

## GPU 실행 낭비 가능성
1·2 수리 뒤 없음. 1·2·7·10은 rev1 PREREG 문구 필요. r2(마지막)는 이 항목들의 diff만 본다.
