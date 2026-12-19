# 사용자 결정 2026-12-19 — prefill 실행 단위 · G5 봉인 진행

출처: preemptsim 세션 대화(2026-12-19). 결정 전 정리는 이 세션 응답(근거: layerspan
`reports/layerspan_xfer_2026-12-16/REPORT_layerspan_2026-12-16.html`, 12-16 layerspan 결정 `5016f998`,
`results/preempt_sim_slo/RESULT_SLO_2026-12-16.html` 4.6절 작은 chunk 기술값).

## 질문
선점 논문의 prefill 실행 단위: (가) chunked prefill 한정 · (나) 2차원 격자(chunk × 층) · (다) layer span(PD-mux, MuxWise·Bullet형).

## 사용자 문장 (그대로)
> 이에 대한 부분들에 대해서 확인해볼 필요가 있을 것 같은데? (나)의 2차원 격자로 결정할 필요가 있고, 권고대로 진행하는 게 우선적으로 보이네. G5에 대한 봉인 및 실행을 진행한 이후에 확인해볼 것

## 해석 (이 세션)
1. 실행 단위 방향 = **(나) 2차원 격자**. 확인(claims-auditor 범위 감사 1회 포함)은 **G5 봉인·실행 뒤**에 한다.
2. 권고대로 **G5 봉인 1–5단계 진행**(이 문장이 "봉인 진행 여부" 대기를 해소). GPU 제출은 dry-run 보고 뒤 별도 승인.
3. G5 등록 내용은 바꾸지 않는다(G5는 chunk 축 값 — 재개 덩어리 시간·섞인 반복 고정비 f — 을 잰다. 층 축 정지 비용은 G5 범위 밖).

## 성격
결정(방향). 성능 주장 아님, claim 등급 변경 0. 층 경계 정지·재개 비용(layerspan 제안 CM-8)은 미측정 칸으로 남는다.
