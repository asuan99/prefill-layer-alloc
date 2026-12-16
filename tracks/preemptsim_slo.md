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
- 봉인 `2b5ee19d` → 튜닝 `1ab252d4` → 평가 1회 `968e7953`. 결과 `workspace/engine-port/results/preempt_sim_slo/RESULT_SLO_2026-12-16.html`, 결과 감사 r1(1/2) `AUDIT_result_r1_2026-12-16.md`(BLOCKER 0, MAJOR 5·MINOR 6 반영).
- 판독(재생값, 서빙 인용 금지): 덧셈식에서 P*는 N* 대비 k = 3·5 유지, k = 10 여지 작음(rev1 네 조건은 세 k 모두 불통과, XL 손실). decode gate가 없는 Pb 정책은 세 k 모두 N*와 구별 안 됨. 단 정지 규칙 하나의 효과가 아니며, 정렬이 같은 N3보다는 세 k 모두 높음(+1.9 ~ +2.3 %p).
- 곱셈식·chunk 8,192에서 P*는 선행형 각각보다 세 k 모두 높음(주차 제한 없는 형태만). 작은 chunk로 멈추는 MuxWise형은 8,192의 P*보다 높음(낙관적 모형).
- 사용자 결정(2026-12-16 "회수 뒤 병합 진행"): 서빙 Job 두 개(A·B)의 회수가 preempt-sim에 커밋된 뒤 이 브랜치를 preempt-sim으로 병합한다. push 없음.
- 2026-12-17: 병합 조건 충족. Job A(`…ee88f67…`)·B(`…7b62f98…`) 모두 유효·회수 커밋됨(`7b62f980`, `a583ced4`), 서빙 비교도 커밋됨(`382e5660`, 그 트랙의 결과). 겹치는 파일 0개, preempt-sim worktree 미커밋 변경 0 → 이 커밋 뒤 `git merge --no-ff`.
## 다음 행동
1. 없음(병합 뒤 이 트랙은 닫힘). 선택: 결과 감사 2/2(수리 diff만).
## 사용자 결정 대기
- 서빙 결과를 보고할 때 반영할지: 정지 이유별 건수, 주장 범위를 곱셈식 k = 5로 한정, 작은 chunk(서빙 사전등록은 이미 실행돼 바꿀 수 없음).
- promote 필요: 아니오(사용자 승인 전 정본 반영 금지)
