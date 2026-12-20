# TRACK: preemptsim   (worktree `../prefill-layer-alloc-preemptsim`, branch `preempt-sim`) — 파일 위치 `<worktree>/tracks/preemptsim.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.

## 목표
다중 GPU 선점형 스케줄링(2026-12-05·12-13 결정, `reports/decisions/DECISIONS_external_2026-12-14.md`[main])이 hybrid LLM 서빙 논문의 중심이 될 수 있는지 판단: CPU 관문 → 엔진 정확성 → 1대 서빙 비교 → 2대.
## cost model 기여
- 채우는 칸: CM-7(대화 상태 재사용) 후보, 선점 처분 비용은 칸 없음. 이번 Job이 채울 후보: 재개 덩어리 시간 분포·섞인 반복 고정비 f(칸 번호 미지정, promote 때 제안).
- 알게 된 것: 정지 +1.0 ms·재개 중앙값 0 ms[측정, 닫힌 배치]. "재개 덩어리 1.13"은 분모 결함으로 해석 철회(시뮬레이터 단위 중앙 1.07). 기준선 재생 라벨은 섞인 반복 고정비 가정에 의존(판정 불가).
- promote 필요: 예 (감사: Q7 재설계 하네스 감사 r1 GO-with-repairs → r2 GO[최종]) · 예 (결정·감사·결과 분석·감사: G5 재개 덩어리 시간 분포·f의 decoder 수 의존[측정, ITER_SYNC 직렬화]) — 12-14~12-19 결정(12-19 실행 단위 2차원 격자 포함)·감사 원문은 아래 링크와 `results/preempt_{sim,engine}/AUDIT_*`·`VERDICT_*`. claim 등급 변경 없음. 메모리 색인 `no-job-time-limit.md` 한 줄 추가 필요.
## 현재 상태 (2026-12-20)
- 이전 결과 요약(12-14~12-18): 1대 재생 관문 통과[유도] · 엔진 GPU 정확성 시험 · 1대 서빙 P−N6 UNRESOLVED(+4.78 [−0.65, 10.20]) · 2대 CPU 5건 GAIN 0 · 비용 식 재생 Q1 GAIN(결함 수리 뒤 +5.1 [4.1, 6.1]) · 단일 구간 재판정. 세부와 링크는 `workspace/engine-port/results/preempt_sim/MAP_techniques_engine_experiments_verdicts_2026-12-19.html`(기법·엔진·실험·판정서 대조표).
- **arm 이름 = 기존 기법 기준(12-19 결정)**: FCFS(F0)·SEDF(N3)·SEDF+고정보호(N6)·SEDF+고정보호+경계선점(P)·SEDF+기한문(FN)·SEDF+기한문+경계정지1(FP1), 기준선 Sarathi@b·적응덩어리. 대응 기존 연구 = MAP 1-2절(Niyama·Medha·FlowPrefill·SCORPIO·SLOWEAVE 본문 확인).
- **기준선 재생**(`RESULT_BASELINE_2026-12-19.html` rev1): 계산 CONFIRMED, 라벨 승계 BLOCKER(섞인 반복 고정비 의존). FN·FP1이 기존 기법을 넘는다는 주장 서지 않음. "경계정지1이 비용 오차에 강하다" REFUTED.
- **GPU 관문 Job(G5) 봉인(68036b82)·실행·회수 완료(2026-12-20, 23 boot OK·46칸 shortfall 0·seal SEALED_OK). 분석(봉인 분석기, 감사 전, `results/preempt_engine/cg_runs/pdmux-preempt-engine-180cd92-20261219160505/analysis/CG_RESULT.json`)**: Q1·Q2·Q3 OK_FOR_MARGIN(재개 덩어리 측정÷식 1.002 [0.999, 1.003]; 32k–64k 0.987–0.989) · Q6·Q8·Q9 PASS · **Q7 INCONCLUSIVE**(C1c FP1·C2a FN 기한문 켜짐 0회 — flood 칸 여유 1.5–2.7 s ≫ θ_g; 엔진 결함 증거 아님, 칸 설계) → **§8-4 G6 제출 금지, 두 칸 새 PREREG 재설계** · **Q10 FP1_ABOVE +4.8 [4.1, 6.8] %p**(예보 UNRESOLVED와 다름, [유도]·서빙 이득 인용 금지) → §8-1 주 짝 후보 = FP1 − FN · **Q11 F_IMPRECISE**(f = a0(12.8 ms)의 배수, decoder 수 따라 2.2–20배 ≈ 28–255 ms — 12-20 단위 정정) → §8-3 재등록은 합집합 격자에서 라벨 같을 때만 · Q12 UNRESOLVED. **결과 감사 r1(`results/preempt_engine/VERDICT_costgate_result_r1_2026-12-20.md`): 라벨 전부 CONFIRMED·등록 이탈 없음; Q10 원인 = 측정 분포에 꼬리 없음(≥1.2 1/585), 재개 꼬리 ×1.2면 −7.0 %p로 뒤집힘(기술값) — 동기화 없는 재개 꼬리 미측정; Q7 재설계 GO; FP1−FN 후보 GO-with-caveats; §8-3 재등록 예상 = UNRESOLVED; 다음 감사가 마지막.** SW power cap 플래그(0x4) 이전 Job과 같은 양상, 기판 공시. 분석기 첫 줄 "예보 = UNRESOLVED"는 등록된 고정 문구.
  - 감사 기록: `AUDIT_costgate_gate_prereg_r1/r2`, `AUDIT_cg_harness_r1/r2`, `AUDIT_cg_analyze_r1/r2`. 결과 문서 승계 인용 금지 = C_closed 4·R_Q10 5(상한)·M 3·L 1. 23 boot·46 칸·약 6 h(예측).
### 결정 (사용자)
- **12-19 prefill 실행 단위 = (나) 2차원 격자(chunk × 층)** + G5 봉인·실행 진행(봉인 대기 해소). 확인(범위 감사 1회 포함)은 G5 실행 뒤. G5 등록 불변(chunk 축만 잼, 층 축 정지 비용은 미측정 칸). 원문 `results/preempt_sim/DECISION_2026-12-19_prefill_unit.md`.
- 12-14 엔진 착수(`results/preempt_sim/DECISION_2026-12-14_engine_start.md`) · 12-15/16 서빙 설계·Job 시간 제한 없음·P 면책(PREREG_SERVE rev1 0·0-1절) · 12-16 Job A·B 승인(완료).
- 12-18~12-19(이 세션 대화): 감사 규칙 단일 점·구간(main 7e1baeff) · 결함 수리 재계산 · 비용 식 보호 엔진 착수 · GPU 관문 rev1 권고안 · arm 이름 변경 + 기준선 추가 · 섞인 반복 칸 추가·측정 뒤 재생 재등록·적응덩어리 엔진은 그 뒤 · 하네스 결정 4건 · S2 변형 방식 (다) · 분석기 U1–U6. 원문은 각 PREREG·AUDIT의 "사용자 결정" 문단.
## 다음 행동
1. Q7 재설계 PREREG `results/preempt_engine/PREREG_Q7_REDESIGN_DRAFT_2026-12-20.html` rev0.3(설계 감사 r1·r2 GO-with-repairs `VERDICT_q7redesign_prereg_r1_r2_2026-12-20.md`; rev0.3 = 하네스 감사 r1 수리 문구) → 사용자 확인(12-20 "진행") → 하네스 작성(새 파일 `q7r_*`, G5 봉인 파일 불변) → 하네스 감사 r1 GO-with-repairs(`AUDIT_q7r_harness_r1_2026-12-20.md`, MAJOR 2·MINOR 9) 수리 → **하네스 감사 r2 GO(최종, `AUDIT_q7r_harness_r2_2026-12-20.md`; MINOR N-a·N-b 수리 반영)** → **봉인 완료(12-20 사용자 "진행", `d86b4814`: rev1 `PREREG_Q7_REDESIGN_rev1_2026-12-20.html` + `Q7R_HARNESS_SHA256` 42파일) → dry-run 완료 → 제출·회수(12-20, DONE+sha256) → **분석 c1c_fl PASS·c2a_fl PASS·Q7 PASS(§8-4 해제 예정)·Q9 PASS, 18/18 trial 실현·모순 0 — 결과 감사 r1 진행 중**** → `q7r_mkseal.sh` → dry-run → 2차원 격자 확인(① CPU 정리 `results/preempt_sim/CHECK_2d_grid_layer_stop_2026-12-20.html`[유도]: 층 축 자료 없음, 미측정 = 재개 metadata·층 단위 발행 상시 비용(M-a 발행 시간이 같은 크기 시사); ③ 범위 감사 r1 GO-with-scope-limits `results/preempt_sim/VERDICT_2d_grid_scope_r1_2026-12-20.md` — (나)는 설계 공간, 평가는 chunk 축 사례, 금지 F1–F5; ② layer span arm 사용자 결정) → 기준선 재생 재등록(f 합집합 격자) → G6 비교 PREREG(동기화 없는 재개 꼬리 측정 포함 또는 미측정 위험 명시).
## 사용자 결정 대기
- **G6 이후 방향**(G5 결과 뒤): 주 지표("둘 다" 주 + 첫 토큰 라벨 권고), 주 짝(§8-1 FP1 − FN 후보, 감사 GO-with-caveats), 기준선 arm — **실행 단위 (나) 2차원 격자 결정에 맞춰 layer span(MuxWise·Bullet형) 선행 arm 포함 여부 추가** —, 적응덩어리 엔진 착수(= 정지 단위 질문과 겹침), 층 경계 정지 엔진 작업 착수, K>1 보류, 선점을 논문 중심으로 유지할지(이득 원천이 출력 보호 정지라 "선점" 정의 재검토).
## 실행 중·미회수 Job
- 없음. Q7 재설계 원자료 = `results/preempt_engine/q7r_runs/pdmux-preempt-engine-276ec34-20261220095000/raw.tar.gz`(+.sha256). G5 원자료 = `results/preempt_engine/cg_runs/pdmux-preempt-engine-180cd92-20261219160505/raw.tar.gz`(+.sha256, raw/는 git 밖).
## 금지 서술 (링크만)
`VERDICT_mismatch_cpu_r1_2026-12-14.html` 인용 금지 · PREREG_SERVE rev1 11절 · 시뮬레이터 값을 서빙 이득으로 인용 금지 · RESULT_BASELINE 4-2절 · 각 AUDIT의 인용 금지 문장.
## 최근 로그 (최근 5개)
- 2026-12-20: G5 봉인·제출·회수·분석·결과 감사 r1 · Q7 재설계 초안·감사 r1 · 2차원 격자 ①·③ 범위 감사 r1(Q7 INCONCLUSIVE → G6 제출 금지, Q10 FP1_ABOVE 조건부, Q11 F_IMPRECISE).
- 2026-12-19(3): 분석기 cg_analyze·Q10 재생 작성 → 분석기 감사 r1/r2 통과, 봉인 차단 수리(a549e503). 봉인 직전 handoff.
- 2026-12-19(2): 하네스 수집부 작성 → 하네스 감사 r1 NO-GO(M1 mixed 거부·S2 값 산수 오류) → 수리·(다) 변형 방식 → r2 GO.
- 2026-12-19(1): 기법·엔진·실험·판정서 대조표, arm ↔ 기존 기법, 기준선 재생(라벨 승계 BLOCKER), GPU 관문 PREREG rev1·재감사 r2 GO.
- 2026-12-18: 감사 규칙 단일 점·구간, 이전 결과 재판정, K>1 설계·kpark_sim, 입력 예산 결함 수리, 비용 식 보호 엔진(c23a7413), 관문 PREREG rev0 NO-GO.
