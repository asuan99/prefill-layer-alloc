# 사용자 결정 2026-12-20 — G6 전 세 결정 (권고 묶음 채택)

출처: preemptsim 세션 대화(2026-12-20). 결정 전 정리 = `OPTIONS_G6_decisions_2026-12-20.html`(커밋 260208ce).

## 사용자 문장 (그대로)
> 권고대로 진행하되 결정 2의 항목에 대해서는 더 자세히 정리해서 설명할 것

## 해석 (이 세션)
1. 결정 1 = **C**: G6에 Sarathi@b를 엔진 arm으로 직접 측정(표준 스케줄러 + `--enable-mixed-chunk` + 덩어리 b, b 규칙은 G6 PREREG에서 실행 전 등록, FN·FP1과 같은 튜닝 예산). Q12 UNRESOLVED 공시. 적응덩어리 엔진 작업은 G6 결과 뒤. §8-3 재생 재등록은 하지 않거나 등록 이행용 기술값으로만(G6 PREREG에서 명시).
2. 결정 2 = **B**: G6에서 layer span(공개 SGLang PD-mux) arm 제외, 별도 Job으로 미룸. 금지 F5 유지, 논문 평가 범위 = 격자의 chunk 축 사례. 사용자 요청에 따라 결정 2 상세 설명을 `OPTIONS_G6_decisions_2026-12-20.html` 4절에 추가.
3. 결정 3 = 주 지표 "둘 다"(채점 TPOT 고정) + 첫 토큰 기한 별도 라벨(전체·S·XL 가드레일), 허용 지각 곡선 기술값, goodput 기술값 열 · 주 짝 FP1 − FN + FN − Sarathi@b · 동기화 없는 재개 꼬리 측정(FP1, ITER_SYNC 0, 노드 n≥4, r_sim>1.10 비율 문턱) 포함.

## 성격
결정(방향·G6 설계 입력). 성능 주장 아님, claim 등급 변경 0. G6 PREREG 초안 → 설계 감사(최대 2회) → 하네스 → 봉인 → dry-run → 제출 승인 순서는 불변.

---
# 추가 결정 2026-12-20 (G6 설계 감사 r1 NO-GO 뒤) — `results/preempt_engine/VERDICT_g6_prereg_r1_2026-12-20.md`
## 사용자 문장 (그대로)
> 권고대로 진행
## 해석
1. Sarathi@b 짝 B: 봉인 전 CPU 용량·반복 시간 예보(Q11 f [Lu, Uu] 전체, N3 서빙 nr 분포)를 먼저 커밋. 접는 기준(실행 전 고정): 용량 < 1.1 × 0.4394 req/s 또는 구간 어디서든 b 불가 → B를 판정 짝에서 내리고 기술값 arm 또는 arm 제거(예보 결과로 rev1에 명시). 12-20 결정 1(C)의 판정 짝 지위는 이 예보에 조건부.
2. 재개 꼬리: (b) 미측정 위험으로 명시(라벨 T 제거). FP1 − FN 결과는 "재개 꼬리 ≲1.1×일 때만" 조건부 서술. 12-20 결정 3의 "재개 꼬리 측정 포함"을 대체.
3. 배치: 8 Job × 1 round(노드 = GPU UUID 고유 수).

---
# 추가 결정 2026-12-20 (G6 설계 감사 r2 U1) — `results/preempt_engine/VERDICT_g6_prereg_r2_2026-12-20.md`
## 사용자 문장 (그대로)
> 진행
(직전 질문: "Sarathi@b arm을 빼고 남은 수리를 반영해 rev1을 마무리하고, 별도로 venue-strategist에게 문헌 확인을 맡길까요?")
## 해석
1. U1 = (a) SAR arm 제거. 제거 근거 문구 = "이 Job에서 그 arm이 정보를 주지 못한다"(Sarathi 기법 자체에 대한 판단 아님; f는 SGLang mixed chunk 경로·ITER_SYNC 닫힌 배치 값).
2. 감사 r2 수리(N1 예보 a0 이중 계산 수리·재커밋, N2 headline 구간 3분, N3 재실행 조건, N5 금지 문장, 97.5% 단일 판정 수준) 반영해 rev1 마무리.
3. 문헌 확인(Niyama·Medha·FlowPrefill·SCORPIO v2·SLOWEAVE·Sarathi-Serve: 기판, 반복 시간 모형의 고정비 항, 섞기 오버헤드 보고, 평가 조건, 우리 f와 같은 단위 대조) — venue-strategist.
4. 정정: "섞기보다 멈추기가 자연스럽다"는 세션 해석·미감사, 인용 금지. 적응덩어리도 섞은 반복 고정비 f를 받으므로 비교 공백을 채우는 수단으로 단정하지 않는다.

---
# 추가 결정 2026-12-20 (문헌 대조 뒤) — `results/preempt_sim/LIT_mixed_iteration_cost_2026-12-20.html`
## 사용자 문장 (그대로)
> G6 하네스 작성 진행, f 분해 측정은 엔진 작업 세션으로 넘김
## 해석
1. G6 하네스 작성 → 하네스 감사(최대 2회) → 봉인 → dry-run → 제출 별도 승인. 기준 = `PREREG_G6_SERVE_DRAFT_2026-12-20.html` rev1.1(b0810b38).
2. 섞은 반복 고정비 f 분해 측정은 엔진 작업 세션 범위로 이관 — 프롬프트 `HANDOFF_PROMPT_engine_layer_axis_2026-12-20.md`에 갈래 3으로 추가.
