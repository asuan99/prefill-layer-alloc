# TRACK: preemptsim_slo   (worktree `../prefill-layer-alloc-slocheck`, branch `preempt-sim-slocheck`)

> 재생 관문의 TTFT 기준 확인(CPU, GPU 0). 기준 커밋 `14a33afc`. 값은 전부 CPU 재분석·미감사·인용 불가.
> 쓰기 범위: 이 파일과 `workspace/engine-port/results/preempt_sim_slo/`만. 봉인된 `preempt_sim/`은 읽기만. push·병합은 사용자 결정.

## 현재 상태 (2026-12-16)
- S1 완료(새 실행 없음): 기존 k = 3·5·10은 각 k로 튜닝·실행한 봉인값. 전체 Δ(P* − N*) 세 점 모두 양, 95 % 구간 0 배제. XL은 k = 3에서 음. rev1 네 조건 통과는 k = 5뿐.
- S3 완료: `workspace/engine-port/results/preempt_sim_slo/S1a_S3_COORDS_2026-12-16.html`.
- S2·S4: 사전등록 rev0 초안 `workspace/engine-port/results/preempt_sim_slo/PREREG_SLO_rev0_DRAFT_2026-12-16.html` (미감사·미봉인·미구현·미실행).
- 사용자 결정(2026-12-16 "권고대로 진행"): s_k = (k − 1) × floor(L_p50) 확정 · 긴 요청만 조이는 대조 추가 · Premix형은 full hit를 먼저 세고 거의 없으면 FCFS 퇴화로만 보고(실측 0/513건, 무한 캐시 상한 88/4249건 → 퇴화 보고).
## 다음 행동
초안 승인 뒤: 새 모듈 구현·시험 → 하네스 감사 → 봉인 → 튜닝 → 평가 1회.
## 사용자 결정 대기
- 사전등록 rev0 초안 승인.
- promote 필요: 아니오
