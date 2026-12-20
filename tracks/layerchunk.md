# TRACK: layerchunk   (worktree `../prefill-layer-alloc-layerchunk`, branch `layerchunk`, 기준 preempt-sim `5404fdee`) — 파일 위치 `<worktree>/tracks/layerchunk.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.

## 목표
layer span × token chunk 2차원 격자로 prefill을 실행하는 엔진과, 그 위 선점형 스케줄링의 이득 확보(사용자 결정 2026-12-20). 이 트랙 최우선 = 2차원 격자 설계·엔진 수정.
## cost model 기여
- 채우는 칸(후보): layerspan 제안 CM-8(선점 처분 비용)의 층 경계 정지 성분 — 정지 1회 추가 시간·metadata 다시 세우기·층 단위 발행 상시 비용. 아직 측정 0.
- promote 필요: 예 (결정: 2026-12-20 새 트랙·worktree·기준 커밋·최우선 순위)
## 현재 상태 (2026-12-20)
- 엔진 설계 rev0(미감사): `reports/layerchunk/DESIGN_layerchunk_engine_2026-12-20.html` — 단계 E0 배선 · E1 층 구간 실행(2b 상시 비용) · E2 강제 끼움(2a 최소 측정·reinit 변이) · E3 decode 급할 때 층 경계 정지(정책) · E4 다른 prefill 끼움(뒤로).
- 코드 읽기에서 새로 찾은 위험: 칸 사이 반복에서 `stash_chunked_request`가 돌면 Mamba radix cache가 층마다 다른 시점의 상태를 fork해 저장(설계 3절 I2).
- 작업 계획 2장(갈래 1·2, layerspan 세션에서 작성, cherry-pick): `reports/engine_layer_axis_2026-12-20/`.
- 엔진 구현 E0–E2 커밋 `53ca061e`(CPU 전용, GPU 0, 정확성·성능 주장 0): 새 `src/multiplex/layerchunk.py`, `layerchunk_scheduler.patch`(삽입 전용 6 hunk)·`layerchunk_tp_worker.patch`(reinit 전달), sync 블록 `PDMUX_LAYERCHUNK_ENGINE`(조각만 있으면 rc 5, 사이드카 `.layerchunk_engine`). 새 테스트 38 OK. ENGINE_DIGEST: off `8d8f6720` 불변, on `5811ad11`, on+preempt `2030d8c4`, preempt 단독 `8a1443fc` 불변. preempt 패치와 적용 순서 무관(fuzz 0).
- 전체 회귀 3490건 중 실패 42·오류 30(sgl_kernel 부재·PDMUX_ROOT·미추적 결과·옛 해시 — 원인 판독만, 기준선 실행 안 함).
- GPU 게이트 위험(구현 보고): ① 비트 일치 기준은 plan 56 또는 piecewise graph off stock(플래그 off는 piecewise 재생 가능) ② no-reinit 변이가 불일치를 못 내면 UNRESOLVED ③ no-stash-skip 변이는 마지막 아닌 chunk에서만 — 긴 프롬프트·radix ON·같은 prefix 재요청 필요 ④ opt-in 없이 빌드한 트리에서 `PDMUX_LAYERCHUNK=1`은 조용히 stock → 하네스가 사이드카 라벨 요구 ⑤ decode_probe는 SPLIT_PREFILL 미계측 ⑥ admin endpoint 미방어 ⑦ sync 스크립트 바이트 변경 → PG/PGU/SV 하네스 봉인은 이 branch에서 깨짐(G6 봉인 목록엔 없음).
## 다음 행동
1. 설계·구현 리뷰(review-lead) → GPU 정확성 게이트 PREREG(위험 ①–④ 반영).
2. GPU 정확성 게이트 Job(launch.sh dry-run → 사용자 승인).
3. 갈래 1(Nano PD-mux 출력 일치 게이트)은 이 트랙 우선순위 뒤.
## 사용자 결정 대기
- 없음(아래 결정 반영 중).
- **결정(2026-12-20, 사용자) 2차**: ① env 이름 `PDMUX_LAYERCHUNK_*` 그대로 확정. ② E3 판단식 수정 필요 — 끊을 수 없는 단위가 층 구간 하나만이 아니라 chunk도 포함되는 2차원 격자이므로 식을 그에 맞게 고친다. ③ 다른 prefill 끼움(E4) 검토 — 여러 요청을 배치 처리하므로 일부 요청은 옮기고 일부는 계속 실행해야 하는데, 둘이 한 배치에 있으면 동기화·재구성 문제가 생길 수 있음 → 확인. ④ 설계·구현 리뷰 진행 + GPU 정확성 게이트 PREREG 작성.
- **결정(2026-12-20, 사용자)**: "새로운 워크트리를 기반으로 엔진 수정 진행 … 본 트랙에서는 2차원 격자에 대한 설계 및 엔진 수정을 최우선 사항으로" · 이름 `layerchunk` · 기준 preempt-sim HEAD. G6 봉인 파일(`preempt_pb.py`·`preempt_pb_scheduler.patch`)은 이 branch에서도 고치지 않음.
## 실행 중·미회수 Job
- 없음.
## 금지 서술 (링크만)
범위 감사 r1 F1–F5(`results/preempt_sim/VERDICT_2d_grid_scope_r1_2026-12-20.md`) · 층 시간 M-a 인용 불가 · 식·[유도] 값 서빙 이득 인용 금지.
## 최근 로그
- 2026-12-20: 트랙 시작, 설계 rev0, 작업 계획 2장. E0–E2 CPU 구현 `53ca061e`.
