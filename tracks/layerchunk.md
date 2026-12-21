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
- 구현 독립 리뷰 r1(`reports/layerchunk/REVIEW_impl_r1_2026-12-20.html`): BLOCKER 0·MAJOR 4(M1 logprob 거부로 비트 일치 판정 불가·루프 안 예외 / M2 stash 변이는 radix 재요청 없으면 공허 / M3 reinit 변이는 decode가 돌 때 서버 오류로만 검출 / M4 끼움 장면 배치 크기 맞춤 필요)·MINOR 6·NOTE 5.
- E3 수정 식·E4 배치 분할 설계(`reports/layerchunk/DESIGN_E3_formula_E4_batch_split_2026-12-20.html`, 미감사): B = 다음 decode 가능 경계까지 시간, 계획 56이면 봉인 식과 같음; E4 권고 O2(다른 prefill은 chunk 경계에서만, 새 장치 없음).
- GPU 정확성 게이트 PREREG rev0 초안: `workspace/engine-port/results/layerchunk_gate/PREREG_LCGATE_rev0_DRAFT_2026-12-20.html`(boot 9개·약 1.5–2.5 h [유도], 봉인 전).
- **감사 판정(2026-12-20)**: 게이트 PREREG rev0 설계 감사 r1 = **NO-GO**(死因 3: FORCE 순번이 전역 순번·warmup 포함 / G5 ℓ {14,28,42}에서 Mamba 다음 칸 구조상 0건 / n_A > D 후보에서 oracle 무효), 필수 수리 13 → rev1, r2가 마지막(`workspace/engine-port/results/layerchunk_gate/AUDIT_lcgate_prereg_r1_2026-12-20.md`). promote 필요: 예.
- 리뷰 수리 커밋 `4f94a494`(CPU): 출력 token logprob 분할 경로 통과(입력 logprob 등은 요청 단위 400 거부), boot 거부(piecewise·비flashinfer·preempt 런타임 동시), fuzz 0, flush_cache·가중치 갱신 칸 사이 거부, 카운터·boot 줄·summary·wall 기록. ENGINE_DIGEST A `8102d7cb`, A+preempt `16496f15`, off `8d8f6720`·preempt `8a1443fc` 불변. 회귀: 기준 5404fdee와 실패 집합 동일(67), 새 시험 56 OK. 미수리 공시: chunk 중 release_memory_occupation, handle_rpc_request.
- **감사 판정(2026-12-20)**: 게이트 PREREG rev1 재감사 r2(상한) = 쓰인 그대로 NO-GO, 기계적 결함 4(D1 /health가 1-token 생성으로 순번 소비 · D2 AR FORCE 순번이 decode 요청에 걸림 · D3 server.log 초 해상도 · D4 거부 요청 abort prefill이 stock_fallback로 A3 boot INVALID), 수리 문언 R1–R10(`.../AUDIT_lcgate_prereg_r2_2026-12-20.md`). promote 필요: 예.
- 게이트 수집 하네스 `eee950bc`(CPU, 새 시험 52 OK, 봉인 막힘: G8 결정·PREREG DRAFT 이름). 하네스가 정한 미등록 선택(rev1.2에서 17건으로 공시)(모델 = Nemotron-Nano-9B-v2-Base rev dc0661c8, 가중치 갱신 pause 괄호, VR 실현 = mut_reinit_skipped 증가, ignore_eos 등)은 봉인 전 PREREG에 등록 변경으로 공시 필요.
- E3 (가) CPU 구현 `6da4719b`(branch `layerchunk-e3`, 기준 `bcbb2721`, GPU 0, 정확성·성능 주장 0): `PDMUX_LAYERCHUNK_DECODE_GATE=1`+`PDMUX_LAYERCHUNK_E3_CONFIG`(기본값 없음, 계수 `_status: prior` = FLOP 몫 [유도]·η=ω=ρ=0 자리값), 층 경계에서 봉인 `cost_theta_g`·`decode_urgent` 그대로 호출. m5 거부는 PB/GATE 고정 θ와 E1/E3 조합만 풂. 봉인 파일·패치 바이트 불변(git diff 0). 새 시험 25(+기존 56) OK, 전체 회귀 실패 집합 기준과 같음(기준만 실패 1건 = 동시 실행 흔들림 추정). 설계 `reports/layerchunk/DESIGN_E3a_2026-12-21.html`(그 branch). ★ENGINE_DIGEST가 E2·E3 바이트를 못 가름(`layerchunk.py` 미해시) → E2 게이트 하네스는 라벨 `layerchunk_sha256` 값을 고정해야 함.
- PREREG rev1.2·하네스 G8 제외 `35588f26`(boot 19, 약 2.3–3.8 h [유도], 재시도 최대 41, seal-check 문제 0, 시험 107 OK).
- **감사 판정(2026-12-21)**: 하네스 감사 r1 = **NO-GO**(`workspace/engine-port/results/layerchunk_gate/AUDIT_lcg_harness_r1_2026-12-21.md`). 거짓 PASS 경로 없음. BLOCKER F1: VR이 예상대로 서버 오류로 죽으면 `mut_reinit_skipped`가 forward 전에 오르지만 카운터 실린 기록은 forward 뒤에만 나와 JSONL에 0만 남음 → V1 UNRESOLVED → GATE INCOMPLETE 예정. MAJOR F2(장면 중 사망 시 realization KeyError)·F3(판정 코드 lcg_analyze.py 미고정 → fetch 전 커밋·감사 1회). MINOR F4 이어받기 미등록·F5 STRICT_MEM_CHECK_DURING_IDLE 미세척·F6 공시 4건 추가·F7 노트 부록. 수리 R-1(사용자 선택)–R-4, r2(마지막)는 수리 diff만. promote 필요: 예.
- 하네스 수리 `5efcda9f`(R-1–R-4·F7, PREREG rev1.3, 공시 21건, 시험 113 OK). **감사 판정(2026-12-21)**: 하네스 재감사 r2(상한) = **GO with MINOR**(m1 ABORT_B fallback 시험 미고정·m2 stream wall은 수신 시각 → analyzer 공시·m3 rev1.2 이력 표기; 봉인 바이트 불변), `.../AUDIT_lcg_harness_r2_2026-12-21.md`. 봉인 `LCG_HARNESS_SHA256` 14줄(PREREG rev1.3 sha b8bf904d…). 봉인 뒤 조건 C1: `lcg_analyze.py`를 fetch 전에 커밋·sha 기록·감사 1회. promote 필요: 예.
- **감사 판정(2026-12-21)**: 봉인 뒤 경로 수리(`a806f360→4e33b4a0`) 감사 r1 = **GO with MINOR**(수리 최소·등록값 불변 plan_sha 동일, Job 경로 전수 symlink 문제 0; MINOR: tree A 구축 경로[install_runtime.sh 2번째 트리]는 첫 Job에서 처음 실행 — 결과 문서 공시, 다음 봉인 때 lcg_job.sh symlink 배치 시험 추가). 판정서 파일 없음(회신만). 사용자 사전 지시(GO면 바로 재제출)로 재제출. promote 필요: 예.
- 판정 코드 `lcg_analyze.py` `6d9a055b`(fetch 전, C1): sha256 `1bf1dfe11098b131cd3806a8eafc9dcd726dba1b1a2cc822eb2d37f31dbce63a`, 시험 `test_lcg_analyze.py` 62 OK(봉인 runner + fake 19 boot 원자료), 변이 35/35 KILLED, 보수 읽기 C-1–C-20(파일 머리). 감사 대기. 주의: VR 사망 시 늦은 B 기록이 BOOT_SHA256SUMS를 깨면 VR INVALID → V1 INVALID(C-6 엄격 읽기).
- 판정 코드 수리 `3c170af3`(sha256 `1547ba5d4006d3fa1083471b789bb87cbdfe5dc02edcba83f44f33fb8b60cc8e`). **감사 판정(2026-12-21)**: analyzer r1 NO-GO(G0 서명 무시·G7 미실현 칸 비교) → r2(상한) = **NO-GO**: R-1 과적용으로 서명 불일치 반복의 U 요청 오류가 사라져 G0/GATE가 PASS로 뒤집힘(`.../AUDIT_lcg_analyze_r2_2026-12-21.md`). promote 필요: 예.
## 다음 행동
1. launch.sh dry-run → 사용자 승인 → --submit → fetch.sh(DONE+sha256). 회수 전 `lcg_analyze.py` 작성·커밋·감사(C1).
2. GPU 정확성 게이트 Job(launch.sh dry-run → 사용자 승인).
3. 갈래 1(Nano PD-mux 출력 일치 게이트)은 이 트랙 우선순위 뒤.
## 사용자 결정 대기
- **결정(2026-12-21, 사용자) 9차**: G7(a) = (A) 권고 — 엔진 불변, 실현 조건 정정(abort 송신 시각이 둘째 chunk 첫 cell~chunk_end 안·그 뒤 chunk 진행·finish=abort, 기존 `abort_inflight` 조건과 OR) 새 사전등록 addendum + U1·A1 boot 2개 새 Job. G7 = Job 3의 (b) + 새 Job의 (a). promote 필요: 예.
- **감사 판정(2026-12-21)**: G7a addendum·하네스·판정 코드(`25953a43`) 합동 감사 r1 = **NO-GO**(`.../AUDIT_lcg_g7a_r1_2026-12-21.md`): MAJOR 1 새 Job의 G6/S/M 요청 오류·U1과의 출력 차이를 FAIL 증거로 안 셈 · MAJOR 2 [정정]은 칸 사이 중단을 실현하지 않음(8 chunk 전부 실행) → 조건 (3)을 정확히 8 chunk로 조이고 범위 문언 추가. MINOR 3–6(Job 3 integrity·내부 abort 구분·#18 예외·Job 3 VERDICT sha 고정), plan_sha 고정. 수리 뒤 r2(마지막, diff만). promote 필요: 예.
- **결정(2026-12-21, 사용자) 8차**: analyzer r2 死因 = (1) 권고 — unpaired G0 반복에도 U 요청 오류 검사 복원(UNRESOLVED) + 재현 시험, 감사 없이 확정(감사 상한). 확정 판정 코드 sha256 `84cc4ac75f46f9b504051a3c1ef13ceee237a96d82276b07d77a608bb3e55486`(시험 65 OK, 수리 되돌린 변이는 새 시험 실패, 하네스 봉인 그대로). 회수 뒤 이 바이트로만 판정. promote 필요: 예.
- **결정(2026-12-21, 사용자) 7차**: 하네스 감사 R-1 = (A) 권고 — 엔진 불변, 하네스가 스트림 사건마다 (wall, completion_tokens) 기록 + PREREG rev1.3에 V1 사망 경로 증거 규칙(조건 4개). R-2–R-4 함께 수리 → 재감사 r2(마지막, 수리 diff만). promote 필요: 예.
- E3 (가) 구현이 남긴 결정(급하지 않음, E3 GPU 측정 PREREG 때): `lost` 집합을 GATE와 공유(현재) vs 분리 · E1+preempt 조합 허용(현재, 끼움 없는 대조군) · 계수 측정 전 E3 실행 시 자리값 0 대신 보수값 · 경계당 끼움 횟수 상한 · E3 + no-reinit 변이 조합.
- **결정(2026-12-21, 사용자) 6차**: G8 = (1) 게이트 판정에서 뺌. 근거 공시 = 입장 예약 구조 논증[유도](하네스 노트 §2)·CPU 시험 C5·I4, GPU 확인 주장 없음. AR boot 일정에서 제외(기술값 boot도 두지 않음 — 기본값). E3·E4 GPU 게이트에서 retract 항목 재등록(끼움 횟수 상한 없음·다른 prefill 입장으로 KV 압박이 실제로 생길 수 있음). 등록 변경은 하네스 감사가 확인(3차 결정 규칙). promote 필요: 예.
- **결정(2026-12-21, 사용자) 5차**: (가) 엔진 코드는 별도 branch `layerchunk-e3`(worktree `../prefill-layer-alloc-layerchunk-e3`, 기준 `bcbb2721`)에서 지금 CPU로. E2 게이트는 `layerchunk` branch 바이트(`4f94a494`, 지문 `8102d7cb`)로 진행, PASS 뒤 병합. promote 필요: 예.
- **결정(2026-12-21, 사용자) 4차**: E3 chunk 축 판단은 단계적 — 먼저 (가) chunk 축 = 봉인 preempt_pb 고정 θ, 층 축 = layerchunk 새 식 → 계수 측정 Job → (나) 두 축 모두 layerchunk 새 식(봉인 파일 불변, 계획 56 재현 검증 포함). promote 필요: 예.
- **결정(2026-12-20, 사용자) 3차**: 계수 측정 = 게이트 PASS 뒤 별도 Job · 재감사 r2 = 권고 (A) R1–R10 문언 그대로 반영(PREREG rev1.1, 3차 규칙 감사 없음, 하네스 감사가 확인). promote 필요: 예.
- **결정(2026-12-20, 사용자) 2차**: ① env 이름 `PDMUX_LAYERCHUNK_*` 그대로 확정. ② E3 판단식 수정 필요 — 끊을 수 없는 단위가 층 구간 하나만이 아니라 chunk도 포함되는 2차원 격자이므로 식을 그에 맞게 고친다. ③ 다른 prefill 끼움(E4) 검토 — 여러 요청을 배치 처리하므로 일부 요청은 옮기고 일부는 계속 실행해야 하는데, 둘이 한 배치에 있으면 동기화·재구성 문제가 생길 수 있음 → 확인. ④ 설계·구현 리뷰 진행 + GPU 정확성 게이트 PREREG 작성.
- **결정(2026-12-20, 사용자)**: "새로운 워크트리를 기반으로 엔진 수정 진행 … 본 트랙에서는 2차원 격자에 대한 설계 및 엔진 수정을 최우선 사항으로" · 이름 `layerchunk` · 기준 preempt-sim HEAD. G6 봉인 파일(`preempt_pb.py`·`preempt_pb_scheduler.patch`)은 이 branch에서도 고치지 않음.
## 실행 중·미회수 Job
- **회수(2026-12-21)** `pdmux-layerchunk-gate-0a0800c-20261220190243`(slug `job-v4o6i1fwbqz6`, 봉인 바이트 `4e33b4a0`, sg312 image): rc 0, 44 분, boot 19 전부 1회(재시도 0), fetch DONE+sha256·raw SHA256SUMS OK. 확정 판정 코드(sha `84cc4ac7…`) 결과 `lcg_runs/…0190243/VERDICT.json`·`SUMMARY.html`: **GATE INCOMPLETE** — G0–G6·G9 PASS(판정 짝 41/28/28/30/48/20/4/6, FAIL 0), V1 DETECTED(VR 서버 사망 rc -9, mamba `num_actual_tokens == projected_states.shape[0]` AssertionError = §7 예상), V2 DETECTED, **G7 NOT_REALIZED**: (b) IAB 실현, (a) A1 abort는 둘째 chunk(ord 64) 진행 중에 닿았으나 stock `abort_request`가 `cur_batch.reqs`로 먼저 `to_finish`를 세워 hook이 건너뜀 → `abort_inflight` 기록 0(요청은 finish=abort·서버 생존·누수 0·재송신/이후 요청 = U1 기술값 equal). 원인 판독: decode 끼움 없는 장면에선 hook 경로가 구조상 안 탐. GPU clock throttle 표본 4545/26888(정확성 판정엔 무관, 공시).
- 실패·회수: 1차 `…a806f36-20261220183420` rc 16(경로 resolve, 수리 `4e33b4a0`) · 2차 `…8d5b014-20261220185902` rc 13(py3.14 image로 제출한 운영 실수, 하네스 image 확인이 boot 전에 막음). 둘 다 boot 0·측정 0.
## 금지 서술 (링크만)
범위 감사 r1 F1–F5(`results/preempt_sim/VERDICT_2d_grid_scope_r1_2026-12-20.md`) · 층 시간 M-a 인용 불가 · 식·[유도] 값 서빙 이득 인용 금지.
## 최근 로그
- 2026-12-20: 트랙 시작, 설계 rev0, 작업 계획 2장. E0–E2 CPU 구현 `53ca061e`. 리뷰 r1·수리 `4f94a494`. 게이트 PREREG rev0 NO-GO → rev1.
