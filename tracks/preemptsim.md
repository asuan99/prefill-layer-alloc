# TRACK: preemptsim   (worktree `../prefill-layer-alloc-preemptsim`, branch `preempt-sim`) — 파일 위치 `<worktree>/tracks/preemptsim.md`

> 이 트랙의 현재 상태 유일본. 60줄 이하. 덮어쓰기로 갱신하고 이력은 git, 세부는 링크.
> 쓰는 주체: 이 트랙 세션의 handoff. 정본(COSTMODEL·PROJECT_STATUS·CONSENSUS·MEMORY)은 main의 promote만.

## 목표
다중 GPU 선점형 스케줄링(2026-12-05·12-13 결정, `reports/decisions/DECISIONS_external_2026-12-14.md`[main])이 hybrid LLM 서빙 논문의 중심이 될 수 있는지 판단: CPU 관문 → 엔진 정확성 → 1대 서빙 비교 → 2대.
## cost model 기여
- 채우는 칸: CM-7(대화 상태 재사용) 후보, 선점 처분 비용은 칸 없음. 이번 Job이 채울 후보: 재개 덩어리 시간 분포·섞인 반복 고정비 f(칸 번호 미지정, promote 때 제안).
- 알게 된 것: 정지 +1.0 ms·재개 중앙값 0 ms[측정, 닫힌 배치]. "재개 덩어리 1.13"은 분모 결함으로 해석 철회(시뮬레이터 단위 중앙 1.07). 기준선 재생 라벨은 섞인 반복 고정비 가정에 의존(판정 불가).
- promote 필요: 예 (결정·감사) — 12-14~12-19 결정(12-19 실행 단위 2차원 격자 포함)·감사 원문은 아래 링크와 `results/preempt_{sim,engine}/AUDIT_*`·`VERDICT_*`. claim 등급 변경 없음. 메모리 색인 `no-job-time-limit.md` 한 줄 추가 필요.
## 현재 상태 (2026-12-19)
- 이전 결과 요약(12-14~12-18): 1대 재생 관문 통과[유도] · 엔진 GPU 정확성 시험 · 1대 서빙 P−N6 UNRESOLVED(+4.78 [−0.65, 10.20]) · 2대 CPU 5건 GAIN 0 · 비용 식 재생 Q1 GAIN(결함 수리 뒤 +5.1 [4.1, 6.1]) · 단일 구간 재판정. 세부와 링크는 `workspace/engine-port/results/preempt_sim/MAP_techniques_engine_experiments_verdicts_2026-12-19.html`(기법·엔진·실험·판정서 대조표).
- **arm 이름 = 기존 기법 기준(12-19 결정)**: FCFS(F0)·SEDF(N3)·SEDF+고정보호(N6)·SEDF+고정보호+경계선점(P)·SEDF+기한문(FN)·SEDF+기한문+경계정지1(FP1), 기준선 Sarathi@b·적응덩어리. 대응 기존 연구 = MAP 1-2절(Niyama·Medha·FlowPrefill·SCORPIO·SLOWEAVE 본문 확인).
- **기준선 재생**(`RESULT_BASELINE_2026-12-19.html` rev1): 계산 CONFIRMED, 라벨 승계 BLOCKER(섞인 반복 고정비 의존). FN·FP1이 기존 기법을 넘는다는 주장 서지 않음. "경계정지1이 비용 오차에 강하다" REFUTED.
- **GPU 관문 Job(G5) — 봉인 직전**. 모든 감사 상한 도달·통과:
  - 등록 문서 `results/preempt_engine/PREREG_COSTGATE_GATE_rev1_DRAFT_2026-12-19.html`(rev1.1 + 12-19 결정·등록 문장 문단들). 규칙층 감사 r1 NO-GO → r2 GO-with-caveats(검출력 Q10, 사용자 확인 완료).
  - 엔진 `src/multiplex/preempt_pb.py` sha **90d06dad…**(비용 식 보호 c23a7413 + iter_comp 측정 필드 + D2 순서 수리 + mixed chunk는 측정 모드만 허용). 스케줄러 패치 f963279e·ENGINE_DIGEST 8a1443fc 불변.
  - 하네스 `cg_spec.py`·`cg_runner.py`·`cg_job.sh`(23 boot·46 칸·약 6 h; C1–C4·M1/M0·L·R 14창·A/B 2창) — 하네스 감사 r1 NO-GO → r2 GO-with-caveats. S2는 등록 변형을 GPU에서 돌리고 처음 실현된 변형에서 판정(CPU 가짜 세계 값 고르기 철회).
  - 분석기 `cg_analyze.py` + Q10 재생 `results/preempt_sim/cg_q10_replay.py` — 분석기 감사 r1 GO-with-fixes(U1–U6 결정 반영) → r2 GO-with-caveats, 봉인 차단 N-1·N-2 수리 완료(a549e503).
  - 시험: `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest tests.test_cg_analyze tests.test_cg_harness` = 146 OK; 엔진 pin+pb+cost 81 OK.
  - 감사 기록: `AUDIT_costgate_gate_prereg_r1/r2`, `AUDIT_cg_harness_r1/r2`, `AUDIT_cg_analyze_r1/r2`(모두 results/preempt_engine/). 결과 문서가 승계할 인용 금지 = C_closed 4·R_Q10 5(상한)·M 3·L 1.
  - SGLang 스트림 output_ids는 기본(incremental_streaming_output=False)에서 누적 — tokenizer_manager.py:1609-1617 확인, boot 인자에 해당 옵션 없음.
### 결정 (사용자)
- **12-19 prefill 실행 단위 = (나) 2차원 격자(chunk × 층)** + G5 봉인·실행 진행(봉인 대기 해소). 확인(범위 감사 1회 포함)은 G5 실행 뒤. G5 등록 불변(chunk 축만 잼, 층 축 정지 비용은 미측정 칸). 원문 `results/preempt_sim/DECISION_2026-12-19_prefill_unit.md`.
- 12-14 엔진 착수(`results/preempt_sim/DECISION_2026-12-14_engine_start.md`) · 12-15/16 서빙 설계·Job 시간 제한 없음·P 면책(PREREG_SERVE rev1 0·0-1절) · 12-16 Job A·B 승인(완료).
- 12-18~12-19(이 세션 대화): 감사 규칙 단일 점·구간(main 7e1baeff) · 결함 수리 재계산 · 비용 식 보호 엔진 착수 · GPU 관문 rev1 권고안 · arm 이름 변경 + 기준선 추가 · 섞인 반복 칸 추가·측정 뒤 재생 재등록·적응덩어리 엔진은 그 뒤 · 하네스 결정 4건 · S2 변형 방식 (다) · 분석기 U1–U6. 원문은 각 PREREG·AUDIT의 "사용자 결정" 문단.
## 다음 행동 (새 세션 시작점: 봉인)
1. 빈칸 채우기(CPU): `cg_spec.CONFIG_SHA256` = preempt_config_nano_costgate_2026-12-18.json sha, R 14창 `WINDOW_HASH`·`WINDOW_N` = `python3 results/preempt_engine/cg_runner.py preflight --trace <trace> --print-registry`; `EXPECT_PB_SHA256` 90d06dad 확인; `cg_spec.seal_problems() == []`.
2. PREREG를 DRAFT 이름에서 확정 이름 하나로(`PREREG_COSTGATE_GATE_rev1_*.html` glob에 정확히 하나, "초안" 표시 제거).
3. `CG_HARNESS_SHA256` 생성 = `CG_SEAL_FILES` + 봉인 PREREG, engine-port 상대 경로(빈칸 채운 뒤). 자기 자신·idle.json·trace 제외.
4. 최종 바이트에서 시험 전체 → 변이 장부 1회(하네스 r1/r2 + 분석기 59 + 56 + 17), 이후 바이트 변경 시 재봉인.
5. 봉인 커밋 → `scripts/vessl/launch.sh` dry-run 보고 → 사용자 제출 승인 → `--submit` → `fetch.sh`. (봉인 진행은 12-19 승인됨.)
6. Job 뒤: 2차원 격자 확인(층 경계 정지 비용·layer span arm·범위 감사) + cg_analyze → Q10 재생(1,000회) 병합 → 결과 감사 → §8 분기 → 기준선 재생 재등록(f 측정값) → G6 비교 PREREG.
## 사용자 결정 대기
- **G6 이후 방향**(G5 결과 뒤): 주 지표("둘 다" 주 + 첫 토큰 라벨 권고), 주 짝(FN−N3 권고, Q10 분기대로), 기준선 arm — **실행 단위 (나) 2차원 격자 결정에 맞춰 layer span(MuxWise·Bullet형) 선행 arm 포함 여부 추가** —, 적응덩어리 엔진 착수(= 정지 단위 질문과 겹침), 층 경계 정지 엔진 작업 착수, K>1 보류, 선점을 논문 중심으로 유지할지(이득 원천이 출력 보호 정지라 "선점" 정의 재검토).
## 실행 중·미회수 Job
- 없음. 원장 `workspace/engine-port/results/preempt_serve/vessl_jobs.tsv`, `results/preempt_engine/vessl_jobs.tsv`.
## 금지 서술 (링크만)
`VERDICT_mismatch_cpu_r1_2026-12-14.html` 인용 금지 · PREREG_SERVE rev1 11절 · 시뮬레이터 값을 서빙 이득으로 인용 금지 · RESULT_BASELINE 4-2절 · 각 AUDIT의 인용 금지 문장.
## 최근 로그 (최근 5개)
- 2026-12-19(3): 분석기 cg_analyze·Q10 재생 작성 → 분석기 감사 r1/r2 통과, 봉인 차단 수리(a549e503). 봉인 직전 handoff.
- 2026-12-19(2): 하네스 수집부 작성 → 하네스 감사 r1 NO-GO(M1 mixed 거부·S2 값 산수 오류) → 수리·(다) 변형 방식 → r2 GO.
- 2026-12-19(1): 기법·엔진·실험·판정서 대조표, arm ↔ 기존 기법, 기준선 재생(라벨 승계 BLOCKER), GPU 관문 PREREG rev1·재감사 r2 GO.
- 2026-12-18: 감사 규칙 단일 점·구간, 이전 결과 재판정, K>1 설계·kpark_sim, 입력 예산 결함 수리, 비용 식 보호 엔진(c23a7413), 관문 PREREG rev0 NO-GO.
- 2026-12-17: 서빙 비교 결과·감사, 비용 식 규칙 재생 Q1 GAIN, 서빙 부하 prefill 시간 대 식.
