# TRACK: main — hybrid 서빙 비용 모델 · 비용 항 측정 하네스 · G0/M3   (worktree `prefill-layer-alloc`, branch `main`)

> 이 트랙의 현재 상태 유일본(60줄 이내). 이력은 git, 세부는 링크. 정본 반영은 promote.

## 목표
결정 14: **주 목적 = Nemotron-Nano-9B-v2 서빙 비용 모델(C)**(단일 GPU + TP2 항). PD-mux 이득(G)은 검증 대상, "왜 hybrid"(H)는 조성 스윕(결정 24) + Llama 참조점. 수식 기반 = 정본 수식(결정 27). **결정 38: 측정 우선, 데이터 없이 설계·감사를 쌓지 않음.**
## cost model 기여
- 채우는 칸: CM-1(T1)·CM-2(T2·T2′)·CM-4(T3)·CM-5(T4)·CM-6·(확장) TP2·조성. 사전값 = analytic-v1(`reports/cost_model/ANALYTIC_COST_FORMULAS.md`, 계산 `scripts/costmodel/analytic_terms.py`)
- 비용 항 캠페인(10-26): `cap_char/RESULT_costterms_2026-10-26.md` §17(5차 반영) · Phase B(11-02~04): 감사 r1 허용 문안 A1–A11 `stock_baseline/AUDIT_result_phaseB_{claims,recompute}_r1_2026-11-07.md`(9차 반영)
- 이번 세션(11-08~09, CPU, 정본 아님): Mamba2 CUDA graph 코드 대조 `reports/engine_review/2026-11-08_mamba_cudagraph/`(두 엔진 모두 decode Mamba graph·padding 칸 커널 마스킹, prefill Mamba eager split op; SGLang만 Mamba prefill metadata GPU→CPU 동기화) · motivation 공백 정리와 측정별 예상 값 `reports/motivation_gap_2026-11-09/`(M4a 예비: 합성 15셀 중 4셀만 hybrid 항이 D\*를 바꿈, 입력 1k–4k; 메모리 하한상 문맥 약 2.8k 이상에서 Nano decode < Llama) — 사전 예측, 인용 금지
- promote 필요: 아니오 — 8·9차(2026-11-07)·10차(2026-11-10)·11차(2026-11-15: 사전등록 봉인 2건·감사 3회, 측정 결과 0). 11-08~09 코드 검토·예상 값은 사전 예측이라 미반영
- 이번 세션(2026-11-16, CPU 재분석·미감사·인용 불가, 스크립트 `workspace/engine-port/results/motivation/reanalysis_2026-11-16/`): 사전 사다리와 10-29 긴 입력 사다리 원자료를 시간 지표로 재집계. **promote 필요: 예 (결정)** — 층 종류별 decode SM 스케일링을 Job으로 확인(사용자 2026-11-16), 지문·구성 대조가 유지되면 Workspace 실행도 공시 조건으로 수용 가능(사용자 2026-11-16)
- 이번 세션(2026-11-16 2차, CPU 재집계·미감사·인용 불가, 스크립트와 값 `workspace/engine-port/results/motivation/reanalysis_2026-11-16/span_sm_mooncake/NOTE.txt`): implfix 게이트 Job 2개의 span별 GPU 시간(Nano, 32k 요청 하나, 2층 span, prefill 108/74/54 SM)에서 Mamba와 MLP의 SM 반응이 같고(74/108 1.342·1.341, 54/108 1.806·1.809) attention만 1.371·1.867, 74 SM 위는 층 종류 공통 포화, decode 동거가 첫 span을 약 10–12% 늦춤. CM-2의 prefill SM 항과 정본 수식 §8 층 종류별 효율 항의 첫 서빙 자료이나 설계된 측정이 아님(SM 3점·길이 1개). 정본 미반영
## 현재 상태 (2026-11-16 2차)
- **지금**: 본 측정 Job 4개 배정 대기 계속(08:26Z 전부 scheduling, 결과 0). 이번 세션은 방향 논의와 CPU 확인만 했고 사용자 결정으로 확정된 것은 없다
- **논의에서 정리된 것(사용자와 공유, 결정 아님)**: (1) 단일 GPU SM 재배분 계열(층 종류별·span 단위·시간 기준 span과의 조합)은 처리량·TTFT 이득 상한 약 0.2%(위 재집계, 비중 × 스케일링 차이)로 정책 근거 없음. ITL을 고르게 하는 용도는 '겹친 span 구성별 decode 지연'이 미측정이라 값이 없을 뿐이고 기대값 낮음 (2) hybrid 고유성은 Mamba의 고정 크기 상태 하나에서 나온다 — 요청당 상주 메모리 s, decode step당 상태 읽기·쓰기(트래픽 식 `b₀·b`, a31에서는 0), 덮어쓰기라 정확히 같은 지점에서만 재사용, 진행 전체가 고정 크기. KV가 작다·긴 문맥에서 싸다는 attention 층이 적어 생기는 계수 차이 (3) 논문은 기법·특성화 모두 지금은 성립하지 않는다(긍정 결과 0, 규칙으로 쓸 측정 0)
- **식 읽기 정정**: 'Mamba는 비용 식에서 MLP와 같은 자리'는 연산량 식에서만 맞고 메모리 트래픽 식에서는 틀리다(가중치는 배치 공유라 `a₀`, 요청 수 비례 항은 Mamba 상태뿐). 재배분 이득은 비율 차이 × 시간 비중이므로 '층 종류별 스케일링 3% 이내면 닫음' 기준은 비중을 곱한 이득 상한 기준으로 바꿔야 함. 비용 모델 입력은 대표 길이 하나가 아니라 항별 통계(선형 항 ΣL, attention 이차항 ΣL², 메모리 n과 ΣL, decode b와 Σc, 꼬리 지표는 길이 상위 분위)
- **새 큰 그림(사용자와 정리, 결정 전)**: GPU 한 장 안은 공간 분할 고정(지금까지 결과가 근거) / GPU 사이에서 요청 배치·이동을 스케줄링 / hybrid 차별점은 고정 상태에서 찾음 — 후보 = 요청 수가 묶는 동시 실행 상한(Job 4개가 측정), 요청을 옮길 때의 메모리 양 s + k·L(Nano 대 a31 유도: 약 1.3k 토큰 미만은 hybrid가 더 큼, 32k 6.1배·128k 7.3배 작음, `move_cost.py`), 상태 재사용이 정확 일치뿐이라 같은 대화를 같은 GPU로 보내는 배치. 전부 식·추론이고 서빙 측정 0. 사용자 제안: semi-disaggregated(겸용·prefill 전용·decode 전용 worker 혼합) — Nano decode가 D34–D64에서 평평해 decode 전용은 SM이 남을 가능성(유도)
- **프로젝트 범주 후보**: A hybrid 전용 multi-GPU 스케줄러(교수 방향에 가장 가까움, 근거 0) · B 공간 분할 worker를 쓰는 일반 multi-GPU SLO 스케줄러(긍정 결과 가능성 가장 높음, hybrid 논문 아님) · C 특성화·비용 모델(단독으로 약함) · D 상태 관리(Marconi와 겹침). A는 B 위에 쌓을 수 있음
- **대조한 외부 자료(이번 세션, 직접 읽음)**: Tropical(arXiv 2606.16264, DAC로 보임) = A100 8장·worker 4개·InternLM-20B·Mooncake, decode worker의 TPOT 여유에 prefill을 시간 분할로 끼워 넣음, 90% 달성 기준 약 2배, TPOT는 요청별 평균 / Mooncake FAST'25 공개 trace 직접 집계: conversation 입력 p50 6,909·p95 39,552, 16k 이상 요청 22.7%(입력 토큰의 62.7%), 출력 p50 350 → 긴 prefill과 긴 decode가 겹치는 실환경은 있음(연기 결정 2026-11-09와 별개로 분포만 확인) / 프로젝트 워크로드 중 16k 이상은 LooGLE뿐(출력 p50 7) / 코딩 에이전트 부류는 접두 캐시 적중이 높아 새 prefill은 짧음(블로그 수준 확인)
- **코드·계측 확인(CPU)**: 공개 루프에서 decode step은 선발행된 prefill span과 GPU에서 겹친다(반복마다 동기화는 decode stream뿐) · `PDMUX_PHASE_DIAG`가 span별 층 범위·GPU 시간·배치 요청 수·토큰을 기록(implfix 게이트·정책 Job에만 있음, 10-29 긴 입력 사다리·사전 사다리에는 없음) · `PDMUX_SLO_SPAN_TYPE`는 Zamba2 모델 코드에만 있어 Nano에서 무동작 · span 층 수는 배치 총 토큰으로 정해지고 본 측정 스크립트에 `--max-prefill-tokens` 인자가 없어 기본 16,384로 보임(미확정) · implfix 11-01 봉인 Job: 발행 깊이 제한+시간 span을 켠 쪽이 기준보다 낮음, 층 종류별 시간 span은 영역 미실현으로 무효
- **층 종류별 decode 매핑 도구(에이전트, 미병합)**: branch `worktree-agent-a65fa9d251802788b` `6a175b27` — `scripts/nsys/decode_layer_split.py` + 시험 17개 통과(합성 입력), NVTX 구간과 층 RMSNorm 경계 두 방법 대조. 실제 Nano decode graph에서 층별 분리 여부·nsys 2025.5.2 스키마·`--enable-layerwise-nvtx-marker` 부팅은 GPU 미검증
- **이전 결정(2026-11-09~15, 10·11차 promote로 정본 반영)**: 비교 기준선·워크로드·실험 순서·측정 규모·간섭 셀 5 arm·상한 측정 셀·SG 기준선·arXiv 출력 조건 — `reports/motivation_gap_2026-11-09/roadmap.html`, PROJECT_STATUS 10·11차 블록. 2026-11-16 1차 재분석(실패 축, 완료 시각 D16–D44 3–6%)은 `reanalysis_2026-11-16/NOTE.txt`
## 다음 행동
1. **(다음 시작점)** 새 큰 그림 이어가기, GPU 없이 할 수 있는 확인 셋: (a) SGLang 분리 모드가 Mamba 상태를 GPU 사이로 넘길 수 있는지 코드 확인(안 되면 semi-disaggregated 전체가 구현부터) (b) 문헌 확인(venue-strategist): 공간 분할 worker + worker 간 SLO 배치 조합의 선행 여부, hybrid의 요청 배치·이동·선점 연구, Flex(2610.37432) 대조 (c) Mooncake conversation trace로 긴 요청이 짧은 요청을 막는 빈도 어림(판단용 계산, 주장 근거 아님)
2. Job 4개 종료 알림 → `fetch.sh motivation_cap <name>` → `mo_cap_analyze.py rounds`/`arms` → 진행도 표·기대 대비 결과. 이번에 추가로 읽을 것: 요청 수가 동시 실행 상한을 묶는 구간이 서빙에서 나오는가, 고정 배치에서 `b₀·b` 항이 Nano와 a31에서 갈리는가
3. 층 종류별 decode Job(사용자 결정 2026-11-16)은 방향 논의 뒤로: 구성은 세 칸(decode 단독의 층 종류별 SM 반응 / prefill은 span 단위로 8k·16k·32k와 같은 ΣL의 짧은 요청 여러 개 대 긴 요청 하나 / 긴 prefill 동거 시 겹친 span 구성별 decode step 시간, decode 출력을 길게)으로 논의됨, 설계안 미작성. 발행 깊이 1이면 nsys 없이 span 계측만으로 동거 칸을 읽을 수 있음
4. 미확인: 본 측정 Job의 배치 토큰 상한 실제 값 · vLLM arm의 배치당 토큰 예산 · 사전 사다리 2차 회수본 DONE 없음·segments 81개 누락 · 교수 페이지 '약 63시간' 문장 · implfix 트랙 promote 표시 · C2(decode SM 민감도 2.36–2.91×) 실험의 cudagraph 설정
## 사용자 결정 대기
- **프로젝트 범주** / 단일 GPU SM 분할로는 논문이 서지 않음, 교수 방향은 multi-GPU / A hybrid 전용 multi-GPU · B 일반 multi-GPU 공간 분할 스케줄러 · A를 B 위에(권고, 다음 행동 1의 확인 뒤 결정) · C 특성화만. 교수 보고는 2026-11-16 회의에서 하지 않음 — 보고 시점·내용도 이 결정에 포함
- **층 종류별 decode Job** / 방향이 multi-GPU로 가면 우선순위가 내려감 / 동거 칸만 1회(권고: 접는 문턱 = 구성별 지연 차이 × 시간 비중, 값 미정) · 세 칸 전부 · 보류. 매핑 도구 branch 병합 여부와 확인 실행 문턱 셋(미분류 시간 비율 상한, 두 방법 일치율 하한, replay 간 노드 집합 일치 하한)도 같이
- **Mooncake 재편입** / 연기(2026-11-09)했으나 conversation trace가 긴 prefill + 긴 decode 실환경임을 확인 / 주 워크로드에 추가(도착률 축소 필요) · 간섭 셀을 이 분포로 교체 · 연기 유지
- **이번 세션 재집계 감사** / span별 SM 반응 값은 미감사 / claims-auditor 1회 · 설계된 Job에서 다시 잼(권고) · 그대로 참고용
- **서빙 상한 비교 Job 2개** / 대기열에 있음, 요청 수 상한 판정의 첫 서빙 자료 / 유지(권고) · 취소(되돌릴 수 없음)
- **평가 지표 추가** / 주 지표(요청 ITL p95 goodput)는 그대로, 평균 TPOT·요청별 최대 간격·완료 시각을 보조 열로 등록(권고) — Tropical은 요청별 평균 TPOT를 씀 / 간섭 셀에 vLLM arm 추가 여부 · 1단계(7 arm) 축소 여부
- **작업 방식 메모리 저장** / (a) 새 측정 설계 전 기존 원자료가 같은 질문에 답하는지 확인 (b) 실험 순서는 '방향을 가르는 값 ÷ 비용', 접는 기준을 실행 전에 적음 / 저장(권고) · 보류
- **간섭 셀 도착률 규칙·1단계 격자 단 수(2026-11-15 정리)** / 간섭: 0.5·0.911·1.23(권고) · 0.675·0.911·1.23 / 1단계: 4단 · 5단(권고 쪽) · 6단 — 프로젝트 범주 결정에 종속
- **비용 수식 v2** / FLOPs·decode 항은 Mamba2 전용, causal 계수·ReplaySSM 인용·2s 커널 종속 / 층별 상태 항 분리(코드·문서·버전 동시, 대조 모델 측정 뒤 권고) · 보류
- **HE0 셀 부하 재정의·통합 정책 측정 후속·보고서 후속** / 단일 GPU 정책 계열 — 프로젝트 범주가 multi-GPU로 정해지면 닫을지 함께 결정. 원문: `policy_tune/MEMO_HE0_cell_load_redefinition_2026-10-30.md`, implfix `RESULT_policy_implfix_2026-11-01.md`(하네스 PC 창 수정 + 플래그 분리 재측정 권고), 보고서 후속 (a)–(d)는 직전 커밋 `8d1e831c`의 이 절
- **HyMux 원고·multi-GPU 위치** / 원고: 낮춤 · 구현 · 보류 / multi-GPU 위치는 프로젝트 범주 결정으로 대체
- **봉인 문서 정오·잔여 정리** / worktree `agent-a33b…`·`agent-af8a…`·`agent-a65f…`(매핑 도구) 정리 · `fix/gate14-tci-analyze` 유지 · `handoff-report/claude_web_review_prompt_2026-10-28.md` 커밋 여부 · `/tmp/gate_t_*` 11개 삭제(권고) · 구판 runtime manifest 갱신(권고) · presubmit 차단 2건 범위 한정 OVERRIDE(권고) · roofline η 수식 §6 한 줄(권고) · 진단 PREREG rev2 addendum(`7af52ffb`) 문턱 그대로(권고)
## 실행 중·미회수 Job
- 회수 완료(이력): 고정 배치 리허설 7차 `pdmux-motivation-cap-e6064d2-20261114143917`(27분, 부팅 20개 done) · 사전 사다리 1–4차(측정 아님, 인용 불가). Job 안 리허설·부팅 재시도·부분 실패 경로는 GPU 미실행(시험 `tests/test_motivation_retry.py`)
- **본 측정 Job 4개 제출·배정 대기(2026-11-15 제출, 2026-11-16 08:26Z 현재 전부 scheduling)**: 고정 배치 1·2회차 `pdmux-motivation-cap-7b5819f-20261115095207`·`pdmux-motivation-cap-309bea2-20261115095232`(09:52Z, 지문 `26a3fa8c…`, 봉인본 `results/motivation/PREREG_CAP_FIXED_BATCH_rev1_2026-11-15.md`) · 서빙 상한 비교 SG mixed `pdmux-motivation-cap-37e7e90-20261115122244`(창 720분)·PD-mux `pdmux-motivation-cap-881dc86-20261115122254`(창 540분)(12:22Z, 지문 `c5edd150…`, 봉인본 `results/motivation/PREREG_CAP_MEM_SERVING_rev1_2026-11-15.md`). 회수 = `fetch.sh motivation_cap <name>`, 서빙 두 Job이 끝나면 `mo_cap_analyze.py arms`로 고정 규칙을 읽는다. 기대값·결정·감사 처리는 두 봉인본(§7·§12/§13)과 PROJECT_STATUS 11차 블록. · **사전 사다리 1–4차 완료(측정 아님, 인용 불가)**: 네 대상 격자 확보 `results/motivation_pre_ladder_runs/<job>/analysis/pre_ladder.json`(미추적) — sharegpt SG mixed 엄격 1.23/1.66·기본 1.66/2.24·느슨 2.24/3.03, PD-mux 2.24/3.03·5.52/7.45·7.45/10.05; 간섭 짧은 쪽 자격 단 0.5–1.23; openchat PD-mux 엄격은 0.25에서도 미달; arXiv 요약 엄격은 무부하 상한이 0.9 미만(입력 p50 6,484). promote 필요: 아니오(11차 반영)
## 금지 서술 (링크만)
128k 프로브 감사 금지 문안 · gate 감사 r1/r2 · telemetry 비대칭 감사 §3 · PREREG §9-2·§1-9 · RESULT_costterms §17 · Phase B 판정서 인용 금지 · `reports/audit/2026-11-08_unaudited_r1/` 각 판정서 · "슬롯 상한이 hybrid 고유" · M3 판정서 · J1 크기 문장 · AJ-2 J-H1 값 · 이번 세션 예상 값(`predict.json`)은 측정 아님
## 최근 로그
- 2026-11-16 2차(main): catch-up, 매핑 도구 에이전트 위임·회수(미병합), 정본 수식으로 hybrid 고유 항 정리, span 구성·배치 계산, implfix 게이트 telemetry로 span별 SM 반응 재집계, 루프 겹침·계측 코드 확인, Mooncake trace 집계, Tropical 대조, 방향 논의(단일 GPU SM 재배분 정리 → multi-GPU 큰 그림·semi-disaggregated)
- 2026-11-16(main): catch-up, 새 설계 실험 검토, 사전 사다리·10-29 긴 입력 사다리 CPU 재분석(실패 축·문헌식 SLO·시간 지표·그림 2개), 문헌 TTFT·TPOT 기준 대조, Workspace 생성·시작 시도(용량 거절), 방향·설계 상태·맴도는 원인 논의, 층 종류별 decode Job 확인 결정
- 2026-11-13~16(main): 사전 사다리 4차 회수, 고정 배치·서빙 상한 비교 사전등록 봉인(감사 1회·2회), 본 측정 Job 4개 제출, promote 11차, 교수 보고 페이지 개편·감사 반영, 대기 Job 실패 가능성 검토
- 2026-11-10~12(main): 단기 Job 3·4차 회수(a31 비-hybrid 부팅 PASS)·main 병합·worktree 삭제, KV 용량 차이 설명(블록 1312 반올림), 로드맵 v7, 하네스 잔여 4건 구현(GPU 미실행, 회귀 2,066개 중 실패 62 = main 기록과 같은 수·전부 sglang import)
- 2026-11-11~12(main): 교수 보고 후속 — static D 이동·부류별 굶김 근거 검토, D 스윕 seed 간 분산 재집계, 간섭 셀 설계 변경을 로드맵에 반영·재발행(Job 시간 정정: 7 arm seed 8 한 Job 약 38시간, 5 arm seed 4 Job 2개 약 34시간) · 사용자 승인(11-12): 토큰 파일 볼륨 업로드, 이 변경분 커밋 · 상한 측정 하네스 구현 중(branch `worktree-agent-a9085be06a95ec059`, 미병합)
