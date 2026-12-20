# AUDIT lcg_analyze r2 (2026-12-21, claims-auditor, read-only, 마지막) — diff `71f394a9..3c170af3`만

(저장 주체: 메인 세션 — 감사 회신 본문 옮김. Job 결과 0a0800c-*는 열지 않음. 기존 시험 64 통과.)

## 판정: NO-GO (상한 도달 → 사용자 결정)

### 死因 1 (이번 diff가 새로 만듦: R-1 과적용)
`q_g0`에서 서명이 짝지어지지 않은 M 반복은 `compare_pair(judged=False)` 뒤 `continue` → 출력 불일치뿐 아니라 U1·U2 **요청 오류**까지 기술값으로 사라짐(diff 전에는 `request_problem`이 UNRESOLVED block).

| 변이(봉인 fake 고정물) | G0 | GATE |
|---|---|---|
| 없음 | PASS | PASS |
| U2 `M:0:3` error만 | UNRESOLVED | INCOMPLETE |
| U2 `M:0:3` error + rep0 `#new-seq` 1→2 | **PASS** | **PASS** |

PASS 쪽 이동, PREREG rev1.3 §4 "요청 오류는 FAIL 증거(뺄 수 없음)" 위반. r1 R-1 처방 대상은 출력 불일치뿐. 오류 요청은 배치 구성을 바꿔 서명 불일치와 함께 일어날 수 있음(우연 아님).
최소 수리: unpaired 분기 `continue` 앞에서 U1·U2 레코드 `request_problem` 검사 → 있으면 `q.block(UNRESOLVED, f"{k}: U request problem ...")`, 출력 비교만 기술값. 시험: 표 3행 변이 → G0 UNRESOLVED·GATE INCOMPLETE.

### 수리 검증 (반증 실패)
- R-1 나머지: 서명 같은 반복의 불일치는 여전히 BASELINE_UNSTABLE(`M:1:3` 시험), 기술값은 `q.descriptive`에만(judged·mismatches·blocks 밖). 서명을 전부 못 읽으면 G0가 M 없이 PASS할 수 있으나 같은 원인으로 G4 NOT_REALIZED → GATE PASS 아님(死因 아님).
- R-2: request_errors·boot_gate 사망·누수 FAIL·extra_run_evidence는 미실현 판정보다 먼저 무조건 실행. (a)·(b) `why` 독립.
- cached_tokens 생략: §5 G7 문언에 맞음. §6은 UNRESOLVED·NOT_REALIZED 순위 없음(둘 다 INCOMPLETE), 질문 라벨 순위는 기존 `BLOCK_ORDER`. cached 분기는 FAIL을 내는 길이 없어 숨는 FAIL 없음(상세 문구 하나만 잃음).
- R-3: D-2 q_g5에서, 중복 제거. m-1–m-4 글자 일치, m-4 조건부·시험 있음.

### 사용자 결정 필요
(권고) 지정 수리 + 표 3행 시험, fetch 전 시험 통과만 확인하고 감사 없이 확정 / 지금 코드 + 공시(비권고) / 3회째 감사(상한 규칙상 비권고).
