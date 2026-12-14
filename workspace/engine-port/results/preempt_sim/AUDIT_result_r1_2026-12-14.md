# 결과 감사 r1 (2회 중 1회) — preempt-sim 재생 관문, 커밋 ce821a8e (main bb2137b9), 2026-12-14
CPU 재분석·미감사·인용 불가. 감사자 claims-auditor(읽기 전용), 답변을 메인 세션이 옮겨 적음. 투자 관문 · 서빙 이득 인용 금지 · 보정 범위 = FCFS 경로만.

결론: 관문 라벨 "통과" 독립 재계산 재현. BLOCKER 0, 死因 0, MAJOR 4, MINOR 4. 엔진 작업 진행을 막을 근거 없음.
- 절차 C1 CONFIRMED: digest rc 0, PREREG sha = SEAL_NOTE, 커밋 순서 봉인 24e6e982 → TUNED_main 80a71ae5 → EVAL_main af21713f → 기타 TUNED 0be967f1 → 기타 EVAL·보고서 ce821a8e, TUNED 10개 digest 853ae5bf. 커밋 안 된 실행의 부재는 git으로 증명 불가.
- C2 주 라벨 CONFIRMED: 4249건, F0 0.7677 · N* 0.8360 · P* 0.8997, Δ +6.378 %p [5.69, 7.03](별 seed bootstrap [5.70, 7.02], t-구간 [5.66, 7.14]); 16개 창 모두 양수(+3.8…+8.3) → metric cliff 아님. 등급 S +5.2/−1.6 · M +9.8/−2.1 · L +1.9/+3.6 · XL −0.4/+13.3; decode 전체 −0.07 %p.
- C3 REFUTED(귀속): 성분 (d) "decode 이유 정지" — 평가 창 Pd−Pb = +0.02 %p, decode 이유 정지 24/1033; 실체는 Pb 규칙.
- C4 PLAUSIBLE(조건부): P*·평가 창 사후 probe, 주차 재개당 0.1/0.2/0.5 s → TTFT 0.899/0.896/0.883, decode −0.6/−1.2/−3.0 %p, S −2.2/−2.8/−5.0 %p. 가드레일은 0.2–0.5 s 사이에서 깨짐. 보고서 "0.1–0.2 s" 문장은 감사 r2의 Pb[τ5,θp4]·튜닝 창 값임을 밝힐 것.
- C5 P̂ 정확도: 요청별 로그 잡음 sd 0.3에도 Δ 불변(영향 작음).
- C6 집계 CONFIRMED(양보 664/1033): 주차만 0.923·S decode −6.8 %p(가드레일 실패), 양보 위주 0.881(+4.5)·decode −0.1 → decode 보호는 양보 경로 덕분.
- C7 NOT-YET-SUPPORTED(보정 범위 안): 동시 주차 최대 5, 주차 KV 최대 약 168k, 정지 요청 631(약 15 %, 입력 중앙 26k), 체류 p50 0 · p90 5.6 · p99 32 · 최대 65 s — 보정 밖(confound 14).
- C8 CONFIRMED이나 공허: 회수·decode 정지 발동 0 → 성분 (c)와 회수 비용 민감도는 "미시험".
- C9 PLAUSIBLE: 비선점 83개로 충분; 이득의 상당 부분은 "진행 중 chunk보다 급한 요청을 먼저 배치"라는 얕은 변경.
- C10–C14: 옮겨 적기 CONFIRMED; r0.300 S decode −4.2 누락(MINOR); 2대·창 공시 맞음; mixed 비용은 main 무영향.
- 누락: TTFT p99 창별 중앙값 F0 17.9 · N* 40.6 · P* 27.2 s, 평균 4.01/4.76/3.28 s — P* p99 > F0.
MAJOR: 1 성분 (d) 이름·caveat 표현 · 2 등록 기술값(TTFT 분위수, 체류 분포) 누락 + "P* p99 > F0" 공시 · 3 보정 밖 흔적 공시 · 4 0.9 λsat "통과 (기술값)" 표기가 PREREG §8 금지와 충돌.
MINOR: 1 r0.300 S −4.2 누락 · 2 성분 (c) "미시험" · 3 정지 비용 문장 대상 명시 · 4 rc_mid·rc_off 동일 사유("검사되지 않음").
인용: caveat 상한 초과 → CONSENSUS §1/§6 claim 비권고, "엔진 작업 착수 근거" 결정만 기록(사용자 확인 필요). 허용 문장·부속 2·추가 금지 문장 5는 RESULT 보고서 "인용 범위" 절에 원문 수록.
엔진 작업 전 CPU 확인 권고: 동시 주차 K {1,2,∞}, 재개 비용 0–0.5 s 표, TTFT 분위수·체류 분포 → posthoc_main_eval.py로 수행(사후·미등록); (선택) 양보/주차 분해 정식 재계산.
서빙 실증 전 필수: Pb형 엔진 구현(양보 경로 포함) 대 N6형 비선점, 같은 Job, n ≥ 4 라운드, 짝지은 CI, cudagraph-ON, 같은 trace hash; 정지·재개 실비용과 Mamba 칸 상주 비용 측정.
감사자 스크립트: 세션 scratchpad recompute.py, probe.py, probe2.py, probe3.py (git 밖).
