# TRACK: preemptsim_slo   (worktree `../prefill-layer-alloc-slocheck`, branch `preempt-sim-slocheck`)

> 재생 관문의 TTFT 기준 확인(CPU, GPU 0). 기준 커밋 `14a33afc`. 값은 전부 CPU 재분석·미감사·인용 불가.
> 쓰기 범위: 이 파일과 `workspace/engine-port/results/preempt_sim_slo/`만. 봉인된 `preempt_sim/`은 읽기만. push·병합은 사용자 결정.

## 현재 상태 (2026-12-16)
- S1 1번 완료: 기존 k = 3·10은 재채점이 아니라 그 k로 튜닝·실행한 값(`EVAL_k3/k10.json`). 새 실행 필요 없음.
- S3 완료: `workspace/engine-port/results/preempt_sim_slo/S1a_S3_COORDS_2026-12-16.html`. F0만 재생(봉인값과 일치), 새 정책·튜닝 0.
- S1 나머지·S2·S4: 시작 전. 사전등록 초안을 사용자에게 보인 뒤 감사·봉인.
## 사용자 결정 대기
- 초안 작성으로 넘어갈지, 덧셈식의 slack 공식, 긴 요청만 조이는 대조를 더할지, Premix형의 캐시 적중 처리.
- promote 필요: 아니오
