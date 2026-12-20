# TRACK: preemptsim   (worktree `../prefill-layer-alloc-preemptsim`, branch `preempt-sim`) — 파일 위치 `<worktree>/tracks/preemptsim.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.

## 목표
다중 GPU 선점형 스케줄링(2026-12-05·12-13 결정, `reports/decisions/DECISIONS_external_2026-12-14.md`[main])이 hybrid LLM 서빙 논문의 중심이 될 수 있는지 판단: CPU 관문 → 엔진 정확성 → 1대 서빙 비교 → 2대.
## cost model 기여
- 채우는 칸: CM-7(대화 상태 재사용) 후보, 선점 처분 비용은 칸 없음. 이번 Job이 채울 후보: 재개 덩어리 시간 분포·섞인 반복 고정비 f(칸 번호 미지정, promote 때 제안).
- 알게 된 것: 정지 +1.0 ms·재개 중앙값 0 ms[측정, 닫힌 배치]. "재개 덩어리 1.13"은 분모 결함으로 해석 철회(시뮬레이터 단위 중앙 1.07). 기준선 재생 라벨은 섞인 반복 고정비 가정에 의존(판정 불가).
- promote 필요: 예 (결정: 12-21 G6 이후 (가)·C′(i) — FN·FP1 < N3 정본 goodput 기술값 기록) · 예 (결과 분석·감사: **G6 서빙 비교 A_ABOVE·HEADLINE_UNRESOLVED, 결과 감사 r1 전부 CONFIRMED** — §6 반영 범위는 VERDICT_g6_result_r1 §10 문장 2–5로 한정) · 예 (감사: G6 설계 감사 r1 NO-GO → r2 GO-with-repairs; G6 하네스 감사 r1·r2 GO-with-repairs) · 예 (결정: 12-20 G6 전 세 결정) · 예 (결과 분석·감사: Q7 재설계 Job PASS·결과 감사 r1 CONFIRMED → §8-4 해제; 하네스 감사 r1 → r2 GO) · 예 (결정·감사·결과 분석·감사: G5 재개 덩어리 시간 분포·f의 decoder 수 의존[측정, ITER_SYNC 직렬화]) — 12-14~12-19 결정(12-19 실행 단위 2차원 격자 포함)·감사 원문은 아래 링크와 `results/preempt_{sim,engine}/AUDIT_*`·`VERDICT_*`. claim 등급 변경 없음. 메모리 색인 `no-job-time-limit.md` 한 줄 추가 필요.
## 현재 상태 (2026-12-21)
- **G6 서빙 비교(2026-12-21, 8 Job 전부 DONE·회수, 유효 7라운드 — Job 3은 판정 arm 간 KV 풀 크기 1–4 토큰 불일치로 봉인 분석기 규칙상 무효, 인프라 손실 아니라 재실행 안 함)**: FP1 − FN '둘 다' **+4.50 %p [2.20, 6.81]**(97.5 % t, df 6) → **A_ABOVE·HEADLINE_UNRESOLVED**, 첫 토큰 TTFT_ABOVE +2.16 [0.93, 3.39], 가드레일 전체·S OK, XL UNRESOLVED. 결과 문서 `results/preempt_engine/RESULT_G6_SERVE_2026-12-21.html`, 결과 감사 r1 `VERDICT_g6_result_r1_2026-12-21.md`(라벨 전부 CONFIRMED, 반전 0, 다음 감사가 마지막). 공시: 0.95× 조임에서 7/7 라운드 부호 반전(A-5 실현) · N3가 첫 토큰·goodput에서 FN·FP1보다 7/7 높음 · FN·FP1 TTFT p95 42–265 s · 재생 전이 결함 수리 1회(같은 7창, FP1 −4.88, 깨지지 않음, 여유 0.12 %p) · Xid 미확인. 분기 = FP1을 주 시스템으로 올리지 않음, 다음은 사용자 결정.
- 이전 결과 요약(12-14~12-18): 1대 재생 관문 통과[유도] · 엔진 GPU 정확성 시험 · 1대 서빙 P−N6 UNRESOLVED(+4.78 [−0.65, 10.20]) · 2대 CPU 5건 GAIN 0 · 비용 식 재생 Q1 GAIN(결함 수리 뒤 +5.1 [4.1, 6.1]) · 단일 구간 재판정. 세부와 링크는 `workspace/engine-port/results/preempt_sim/MAP_techniques_engine_experiments_verdicts_2026-12-19.html`(기법·엔진·실험·판정서 대조표).
- **arm 이름 = 기존 기법 기준(12-19 결정)**: FCFS(F0)·SEDF(N3)·SEDF+고정보호(N6)·SEDF+고정보호+경계선점(P)·SEDF+기한문(FN)·SEDF+기한문+경계정지1(FP1), 기준선 Sarathi@b·적응덩어리. 대응 기존 연구 = MAP 1-2절(Niyama·Medha·FlowPrefill·SCORPIO·SLOWEAVE 본문 확인).
- **기준선 재생**(`RESULT_BASELINE_2026-12-19.html` rev1): 계산 CONFIRMED, 라벨 승계 BLOCKER(섞인 반복 고정비 의존). FN·FP1이 기존 기법을 넘는다는 주장 서지 않음. "경계정지1이 비용 오차에 강하다" REFUTED.
- **GPU 관문 Job(G5) 봉인(68036b82)·실행·회수 완료(2026-12-20, 23 boot OK·46칸 shortfall 0·seal SEALED_OK). 분석(봉인 분석기, 감사 전, `results/preempt_engine/cg_runs/pdmux-preempt-engine-180cd92-20261219160505/analysis/CG_RESULT.json`)**: Q1·Q2·Q3 OK_FOR_MARGIN(재개 덩어리 측정÷식 1.002 [0.999, 1.003]; 32k–64k 0.987–0.989) · Q6·Q8·Q9 PASS · **Q7 INCONCLUSIVE**(C1c FP1·C2a FN 기한문 켜짐 0회 — flood 칸 여유 1.5–2.7 s ≫ θ_g; 엔진 결함 증거 아님, 칸 설계) → **§8-4 G6 제출 금지, 두 칸 새 PREREG 재설계** · **Q10 FP1_ABOVE +4.8 [4.1, 6.8] %p**(예보 UNRESOLVED와 다름, [유도]·서빙 이득 인용 금지) → §8-1 주 짝 후보 = FP1 − FN · **Q11 F_IMPRECISE**(f = a0(12.8 ms)의 배수, decoder 수 따라 2.2–20배 ≈ 28–255 ms — 12-20 단위 정정) → §8-3 재등록은 합집합 격자에서 라벨 같을 때만 · Q12 UNRESOLVED. **결과 감사 r1(`results/preempt_engine/VERDICT_costgate_result_r1_2026-12-20.md`): 라벨 전부 CONFIRMED·등록 이탈 없음; Q10 원인 = 측정 분포에 꼬리 없음(≥1.2 1/585), 재개 꼬리 ×1.2면 −7.0 %p로 뒤집힘(기술값) — 동기화 없는 재개 꼬리 미측정; Q7 재설계 GO; FP1−FN 후보 GO-with-caveats; §8-3 재등록 예상 = UNRESOLVED; 다음 감사가 마지막.** SW power cap 플래그(0x4) 이전 Job과 같은 양상, 기판 공시. 분석기 첫 줄 "예보 = UNRESOLVED"는 등록된 고정 문구.
  - 감사 기록: `AUDIT_costgate_gate_prereg_r1/r2`, `AUDIT_cg_harness_r1/r2`, `AUDIT_cg_analyze_r1/r2`. 결과 문서 승계 인용 금지 = C_closed 4·R_Q10 5(상한)·M 3·L 1. 23 boot·46 칸·약 6 h(예측).
- **Q7 재설계 Job(2026-12-20, `pdmux-preempt-engine-276ec34-20261220095000`, PREREG rev1 봉인 `d86b4814`, 하네스 감사 r1 GO-with-repairs → r2 GO)**: c1c_fl(FP1) PASS · c2a_fl(FN) PASS · Q7 전체 PASS · Q9 PASS → **§8-4 G6 차단 해제**. 18/18 trial 실현·모순 0, 실현 반복 V0/V1/V2 FP1 2/4/6 · FN 18–19/58/112([유도] 예보 범위 안). **결과 감사 r1 전부 CONFIRMED**(`results/preempt_engine/VERDICT_q7redesign_result_r1_2026-12-20.md`; 공허한 PASS 아님 원자료 전수 확인; 쓸 문구·금지 문장 8개; SW power cap 0x4 trial 구간 약 53% 기판 공시; 다음 감사가 마지막).
### 결정 (사용자)
- **12-21**: G6 뒤 (가) G6 그대로 기록 → 주 지표 선택지(`results/preempt_sim/OPTIONS_main_metric_2026-12-21.html` rev1, 비판 검토 r1 반영) → **C′(i) 채택**: "FN·FP1은 정본 goodput·첫 토큰에서 N3를 넘지 못함(기술값, 서빙 7/7·재생 23 arm)"을 1대 결과로 기록(RESULT_G6 8절). (ii) 새 arm 재생 관문 불채택, 2대 단계 보류. 비교 arm은 전부 기존 기법 재현·단순화(MAP 1-2절). 원문 `results/preempt_sim/DECISION_2026-12-21_post_G6.md`.
- **12-19 prefill 실행 단위 = (나) 2차원 격자(chunk × 층)** + G5 봉인·실행 진행(봉인 대기 해소). 확인(범위 감사 1회 포함)은 G5 실행 뒤. G5 등록 불변(chunk 축만 잼, 층 축 정지 비용은 미측정 칸). 원문 `results/preempt_sim/DECISION_2026-12-19_prefill_unit.md`.
- 12-14 엔진 착수(`results/preempt_sim/DECISION_2026-12-14_engine_start.md`) · 12-15/16 서빙 설계·Job 시간 제한 없음·P 면책(PREREG_SERVE rev1 0·0-1절) · 12-16 Job A·B 승인(완료).
- 12-18~12-19(이 세션 대화): 감사 규칙 단일 점·구간(main 7e1baeff) · 결함 수리 재계산 · 비용 식 보호 엔진 착수 · GPU 관문 rev1 권고안 · arm 이름 변경 + 기준선 추가 · 섞인 반복 칸 추가·측정 뒤 재생 재등록·적응덩어리 엔진은 그 뒤 · 하네스 결정 4건 · S2 변형 방식 (다) · 분석기 U1–U6. 원문은 각 PREREG·AUDIT의 "사용자 결정" 문단.
## 다음 행동
1. **사용자 계획(12-21): 다음 세션에서 프로젝트 전체 평가를 정리·재고**(이 트랙 단독이 아님 — main 세션 또는 별도 세션 권장). 이 트랙의 입력 = RESULT_G6 8절·OPTIONS_main_metric rev1·MAP 1-2절·아래 결정 대기.
2. 방향 재설정 사용자 결정(아래) → 결정 원문 기록 → promote 요청(main: G6 결과·감사·12-21 결정 2건). 이 트랙에서 새 Job·새 설계 착수 없음.
## 사용자 결정 대기
- **무엇**: 선점 트랙 방향 재설정(12-21 결정 C′(i) 실행 뒤, `results/preempt_sim/DECISION_2026-12-21_post_G6.md`). **왜 지금**: FN·FP1이 정본 goodput·첫 토큰에서 N3를 못 넘음(기술값, 서빙·재생) + arm 전부 기존 기법 재현 → 12-13 외부 결정("선점을 논문 중심으로")의 전제가 약해짐.
  **선택지**: (a) 측정·특성화로 재편(섞인 반복 고정비 f·정지/재개 비용·지표 상충) — f 분해 세션 1단계 결과를 기다려 정함 [권고] · (b) SEDF 계열로 2대 단계 진행 · (c) 선점 트랙 종료, main 복귀.
- 층 축·layer span 엔진 작업 = 다른 세션(`results/preempt_sim/HANDOFF_PROMPT_engine_layer_axis_2026-12-20.md`) · f 분해 = 별도 세션(`results/preempt_sim/HANDOFF_PROMPT_f_decomposition_2026-12-20.md`). G6 전 결정 원문 `results/preempt_sim/DECISION_2026-12-20_G6_preconditions.md`.
## 실행 중·미회수 Job
- 없음. G6 원자료 = `results/preempt_engine/g6_runs/<job>/raw.tar.gz`(+.sha256) 8개, 분석 `g6_runs/analysis/`. Q7 재설계·G5 원자료는 각 `q7r_runs/`·`cg_runs/`의 raw.tar.gz.
## 금지 서술 (링크만)
`VERDICT_mismatch_cpu_r1_2026-12-14.html` 인용 금지 · PREREG_SERVE rev1 11절 · 시뮬레이터 값을 서빙 이득으로 인용 금지 · RESULT_BASELINE 4-2절 · 각 AUDIT의 인용 금지 문장.
## 최근 로그 (최근 5개)
- 2026-12-21(2): 라인차트·주 지표 선택지 rev1(비판 검토 r1 GO-with-repairs, C→C′) → 사용자 C′(i) 결정: FN·FP1 < N3(정본 goodput·첫 토큰, 기술값) 1대 결과로 기록.
- 2026-12-21: G6 8 Job 회수(전부 DONE, Job 3 무효) → g6_analyze A_ABOVE·HEADLINE_UNRESOLVED → 결과 감사 r1 CONFIRMED → 재생 전이 결함 수리 1회 → 결과 문서.
- 2026-12-20(2): Q7 재설계 하네스 작성·감사 r1/r2 → 봉인·dry-run·제출·회수 → c1c_fl·c2a_fl·Q7·Q9 PASS, 결과 감사 r1 CONFIRMED, §8-4 해제.
- 2026-12-20: G5 봉인·제출·회수·분석·결과 감사 r1 · Q7 재설계 초안·감사 r1 · 2차원 격자 ①·③ 범위 감사 r1(Q7 INCONCLUSIVE → G6 제출 금지, Q10 FP1_ABOVE 조건부, Q11 F_IMPRECISE).
- 2026-12-19(3): 분석기 cg_analyze·Q10 재생 작성 → 분석기 감사 r1/r2 통과, 봉인 차단 수리(a549e503). 봉인 직전 handoff.
