# 규칙 감사 r2 (마지막): cost_rule_sim / COST_RULE_RULES_2026-12-17

claims-auditor, 2026-12-17, 대상당 2회 중 2회째. 수리 diff `8af8fe0f..2c0a7ba6`만 봄. 읽기 전용, eval 미실행. (감사 보고를 메인 세션이 옮겨 적음.)

## 판정: GO-with-caveats
- 사인 0, BLOCKER 0. 등록 caveat C1–C5(상한 5에 도달) — 결과 문서에서 인용 금지 문장이 하나라도 더 필요하면 정본에 올리지 않고 설계 재작성으로 넘긴다.
- 봉인(“초안” 삭제 + 커밋)은 사용자 승인 뒤에만.

## 수리 확인
- B1: `windows("eval")` = `PR.EVAL`(짝수 16창), `R.window`; 튜닝 창과 겹침 0/4,249, 상수 arm 기존 결과 공시.
- B2: §6 검출력(표준오차 0.97/0.80 %p, P(GAIN)) 수치 타당, Q2 거의 예정 명시.
- M1–M5: Q1 두 조건 일치 규칙(`test_gain_needs_both_conditions`), noPb·bias·정지 10 ms 기술값 arm, NO_GAIN 조치 범위 축소.
- m1–m7: `block(skip_chunked)` 정지 자리, 창별 seed·부분 공통 난수 공시, eval 가드(비율 고정·의존 파일 14개·결과 존재/추적).
- 직접 확인: unittest 8/8, `eval_guard(0.4394, …)` → "rules file is still a draft". eval 미실행.

## 새 MINOR (봉인 비차단)
1. `test_cost_rule.py` `test_draft`가 실제 규칙 파일의 "초안"에 기대 봉인 뒤 실패 → 가짜 RULES·DEPS=[]로.
2. 규칙 §6 "Q2가 실제로 가르는 것은 체계 편향 쪽"이 §7과 어긋남 → "Q2를 뒤집는 것은 약 12 % 이상의 체계 과소추정뿐이며, 이 계산은 그것을 판정하지 않는다(C4)."
3. DEPS에 `test_cost_rule.py` 없음(영향 없음).

결과 문서는 규칙 §10의 C1–C5를 문자 그대로 승계한다.
다음: 사용자 봉인 승인 → 봉인 커밋 → `eval 0.4394` 1회 → 결과 감사 1회.

## 메인 세션 처리(2026-12-17)
MINOR 1–3 모두 수리(봉인 전). unittest 8/8.
