# TRACK: preemptsim_slo   (worktree `../prefill-layer-alloc-slocheck`, branch `preempt-sim-slocheck`)

> 재생 관문의 TTFT 기준 확인(CPU, GPU 0). 기준 커밋 `14a33afc`. 값은 전부 CPU 재분석·미감사·인용 불가.
> 쓰기 범위: 이 파일과 `workspace/engine-port/results/preempt_sim_slo/`만. 봉인된 `preempt_sim/`은 읽기만. push·병합은 사용자 결정.

## 현재 상태 (2026-12-16)
- S1 완료(새 실행 없음): 기존 k = 3·5·10은 각 k로 튜닝·실행한 봉인값. 전체 Δ(P* − N*) 세 점 모두 양, 95 % 구간 0 배제. XL은 k = 3에서 음. rev1 네 조건 통과는 k = 5뿐.
- S3 완료: `workspace/engine-port/results/preempt_sim_slo/S1a_S3_COORDS_2026-12-16.html`.
- S2·S4: 사용자 승인(2026-12-16 "진행", 초안의 선택 5건 + 주차 1개 제한 형태 추가). 사전등록 `workspace/engine-port/results/preempt_sim_slo/PREREG_SLO_rev1_2026-12-16.html`. 구현·시험 완료, 합격 검사 통과(봉인된 튜닝 843개 + 주차 1개 제한 117개 재현, 차이 0).
- 사용자 결정(2026-12-16 "권고대로 진행"): s_k = (k − 1) × floor(L_p50) · 긴 요청만 조이는 대조 · Premix형은 FCFS 퇴화로만 보고.
- 하네스 감사 r1(1/2) = GO-with-fixes, BLOCKER 3·MAJOR 6·MINOR 8 (`workspace/engine-port/results/preempt_sim_slo/AUDIT_harness_r1_2026-12-16.md`). BLOCKER 3건 재현 확인. 설계와 무관한 수리 완료: 봉인·1회 실행 가드(M6), 시험(M2, 판독 함수 시험 제외), 비교 항목 Pb−N*·P*−Pb·P*−F0. 감사자가 덧셈식·대조 칸의 튜닝 창 값을 먼저 봤으므로 사전등록 6절 예측은 고치지 않는다.
- 평가 창에서 임계를 읽는 새 정책 실행 0건. 미봉인.
- 사용자 결정(2026-12-16 "진행", 감사 r1 뒤): 판독 규칙 교체 · 더 강한 MuxWise형 2종 · 작은 chunk 기술값 · 짧은 요청만 푸는 식. 모두 반영.
- 하네스 감사 r2(2/2, 마지막) = GO-after-listed-fixes, BLOCKER 0 (`AUDIT_harness_r2_2026-12-16.md`). 지적 문장·시험 반영, 실행 코드는 감사 대상 커밋과 동일. 봉인 `SEAL_NOTE_PREEMPT_SLO.txt`.
## 다음 행동
12칸 튜닝 → TUNED 커밋 → 평가 1회 → 결과 보고 → 결과 감사.
## 사용자 결정 대기
- 없음
- promote 필요: 아니오
