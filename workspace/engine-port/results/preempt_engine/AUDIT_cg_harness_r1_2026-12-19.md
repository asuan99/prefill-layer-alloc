# 하네스 감사 r1 (2회 중 1회째) — GPU 관문 Job 수집부 (cg_spec / cg_runner / cg_job.sh / test_cg_harness, 28774ee1), 2026-12-19, claims-auditor (메인 세션이 옮겨 적음)
새 라벨 추정량 없음. CPU 정적 대조와 등록 config job2 계수 식 계산. 변이는 scratch 사본에서.

## 종합: NO-GO (지금 바이트로 봉인 불가) — BLOCKER 2, MAJOR 4, MINOR 다수. 나머지 수집부(토큰별 시각, 이벤트, 기판, DONE/sha, 재실행)는 대체로 건전. r2는 수리 diff만.

## BLOCKER
- B-1(confound 2): 엔진 validate()가 --enable-mixed-chunk를 거부(preempt_pb.py:501, test_preempt_pb.py:776) → M1 BOOT_FAIL → Q11 INSUFFICIENT·Q12 FAIL, 그 FAIL을 "SGLang mixed chunk 불가"로 거짓 귀속. 하네스 시험은 from_env만 불러 못 잡음. 수리: 측정 모드(pb ∧ K=0 ∧ ¬gate ∧ ¬cost ∧ ¬cost_log)만 허용 + 양방향 시험 + 넓힌 변이 실패 확인 + 모듈 sha 재고정 + 하네스에 validate() 시험. iter_comp는 mixing 전에 기록되어 comp에 decode가 없음(J-2가 전제).
- B-2: C1(COST=1) 닫힌 칸 값은 PG 상수 θ_p 4.0용. COST 식 θ_p ≈ 1.048 s(L 진행 8192)에서 [유도, 식 시간]: C1a — S1이 둘째 경계 1.891 s에서야 L을 정지, S2(1.2 s 송신, 여유 0.5)는 −0.191로 이미 late, 재개 반복 2.818 s에 −1.118 → L 단독 재개, S2+L 서명 불성립(상수 θ C3/C4도 재개 1.855 s에 −0.155로 같음). 2026-12-19 결정 (4)의 근거 "재개 반복에서 S2 여유 ≈ 0.5 s"는 산수 오류(여유 = 0.5 − (재개 시각 − S2 도착)). C1b — S1 경계 2.818 s에서 s_i 0.499 < p̂(S2) 0.917로 정지 안 함, 3.781 s에 S2 late → refuse 0 → NOT_REALIZED. 모자라는 폭 1.1 s / 0.42 s / 0.16 s는 시간 오차로 못 메움 → Q8·Q7-C1b INCONCLUSIVE 예정 → §8-4로 G6 금지. 사용자 결정: (가) World(F(n) 시간 모형)에 실제 PreemptController를 넣어 식 시간 ±10 %에서 C1a 서명과 C1b refuse가 모두 실현되는 값을 CPU로 골라 등록(권고; 식 계산상 S2 여유 ≈ 2.0 s면 C1 재개 반복 S2 여유 +0.37 s, 정렬 [S1, S2, L]이나 World로 확인 뒤에만) / (나) NOT_REALIZED 예정 수용.

## MAJOR
1. 재실행이 FAIL 증거를 지울 수 있음: Q9·Q12 FAIL 조건 = 칸 FAILED 조건이고 --resume-from으로 재실행 가능; carry_over는 DONE 칸이 가리키는 boot만 복사. 수리: 등록 문장 "Q9·Q12 FAIL은 모든 Job의 모든 boot run(격리 칸 포함)에서 센다. 재실행은 FAIL을 지우지 않는다." + carry_over가 원 Job boots/ 전체·실패 boot result.json·원 RUN_DONE을 가져옴.
2. --resume-from이 원본 PLAN plan_sha·harness_check·preempt_pb sha를 대조하지 않음, 기판 파일도 안 가져옴.
3. PROBES_SHORT 칸 = FAILED → 무거운 층이 빠져 Q11 합산이 가벼운 쪽으로 기움. 수리: 보낸 탐침이 완결된 칸은 DONE(shortfall 기록) + 등록 문장 "층별 탐침 수와 결손을 표로 내고, 결손 층은 재실행하지 않는다(또는 재실행 시 노드를 공변량으로 공시)."
4. 2026-12-19 결정 4건이 시험으로 고정 안 됨(값 되돌린 변이 4개 통과). 등록 상수 고정 시험 추가.

## MINOR
stale 주석·docstring(cg_spec.py:8, :102-103, :154 "radix hits" 거짓 — settle이 flush, cg_runner.py:429-430, :501) · 닫힌 칸 칸 단위 바이트 구간 [0, b](trial 구간만 쓸 것) · 변이 생존 m9(iter_sync 미기대 검사 제거)·m11(carry_over sums 검증 제거)·m12(M 탐침 logprob)·m13(M1·M0 enable_mixed_chunk 검사 제거) · cell_is_done이 sums·range sha를 boot 파일과 대조 안 함 · EXPECT_PB_SHA256 원천 일원화·사이드카 manifest 대조 · TEST_MODE+TEST_RUN에서 GPU 보이면 거부 · PDMUX_CG_BOOTS 부분 실행은 재실행 외 금지 문장 · C3/C4 c1a trial 순서 seed에서 boot id 제외 · M 집단 순서 섞기 공시 · /metrics 전후 모든 boot · summary 파일 raw SHA256SUMS 밖 · CG_HARNESS_SHA256 봉인 목록에 import 전부(sv_spec, sv_runner, pf_spec, pf_runner, pf_trace, pf_logparse, pf_rules, pf_analyze, xt_runner, xt_spec, analytic_terms, config, PREREG, 시험) · stale __pycache__가 변이 결과를 오염(장부는 PYTHONDONTWRITEBYTECODE=1).

## 점검 결과
칸·env·argv 일치(B-1 제외), 홀수 창 seed 100+k 확인 · 저장 OK(_emit은 wall 있음, _emit_light 없음; M·L boot는 boot 이벤트 1개뿐이라 offset n=1 공시) · M 탐침 식별 가능(B-1 전제; nr 56 × 16k에서 탐침 구간 decode 약 6000 < 8184로 한 라운드 충분) · 유효성 검사 대체로 비항등, 표본 변이 13개 중 5개 잡힘 · 사후 선택 표면은 MAJOR 1–3.

## 분석기·Q10 재생에 넘길 조건
1 시각 변환(runner perf_counter_ns + wall_ref, 엔진 offset = boot/park/resume/gate (wall − t) 중앙값, 두 사상 차 ≈ 0 일관성 보고) 2 닫힌 칸은 trial 구간·t0–t1, 창 칸 Q1 필터는 시각 3 추정은 DONE 칸만, FAILED·격리·모든 boot run은 Q9·Q12 FAIL 집계에만 4 iter_sync·iter_comp는 (boot run, iter)로 결합, decode만 = iter_comp 없음 또는 comp=[] 5 C2에는 iter_comp 없음 — Q7 입장 증거는 server.log prefill 줄(형식 먼저 확인) 6 Q11 섞임 실현은 J-2로만, 층별 결손 표 7 Q10 창 대응은 row로(id 접두 다름) 8 재실행 칸은 노드 공변량.

## 메인 세션 처리(2026-12-19)
B-1 엔진 수리(_mixed_ok, 모듈 90d06dad), 엔진 없이 도는 시험 test_validate_mixed_chunk_only_order_only(넓힌 변이에서 실패 확인) + World 시험 test_C11b(로컬 엔진 트리 없어 skip), pin+pb+cost 81 OK. B-2는 사용자 결정 대기. MAJOR 1–4·MINOR는 하네스 수리 대상.
