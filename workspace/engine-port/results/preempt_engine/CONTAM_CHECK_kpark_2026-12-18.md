# 정지 자리 확장(K>1)의 기존 결과 오염 경로 검증 (2026-12-18, engine-porter 읽기 전용, 메인 세션이 옮겨 적음)

worktree HEAD aa04d88a, CPU만, 저장소 수정 0. scratchpad /tmp/claude-1000/s/950727573325/scratchpad/contam/ (mutate.py, sv_compare_rerun.json, arch_*).

## 확인 실행
| 확인 | 결과 |
|---|---|
| test_preempt_pb.py | 33 OK |
| test_sv_serve*.py | 85 OK |
| 전체 unittest discover | 25분 내 미종료, 중단 — 판정 없음 |
| 봉인 HEAD 기준 | PGU OK, SV OK, **PG FAIL**(795adfe1에서 실행 뒤 pg_analyze 수정, K 작업과 무관; 02c0b51 기준 OK) |
| 봉인 Job 커밋 기준 | PG 02c0b51·PGU 9008f63·SV ee88f67, 7b62f98 전부 OK |
| ps_digest.py check | rc 0 (853ae5bf) |
| sv_analyze compare 재실행 | SV_COMPARE와 같음(경로 4필드 제외) |
| ENGINE_DIGEST, 원 모듈 vs 변이 모듈 | 둘 다 8a1443fc — digest가 preempt_pb.py 변경을 못 봄 |

## 큰 구멍 3
1. 엔진 digest가 preempt_pb.py를 보지 못한다. 구분 정보는 사이드카 runtime_source_manifest.sha256.preempt_engine(preempt_pb_sha256=7e864a26…, 현존 4 Job 모두 같음)뿐인데 sv_analyze:749·sv_spec:26·pg_analyze는 읽지 않는다 → 모듈만 바꾼 새 원자료를 옛 엔진 원자료로 받아들인다.
2. 현 시험이 K=1·K=0 동작을 고정하지 못한다. 변이 9개 중 6개가 33개 시험 전부 통과: k0_allows_park(K=0에서 정지 — N3 정체성), reserve_no_out(D4), held_always, forced_only_full, park_event_schema, maxparked_counter. 실패한 것: resume_front(11), seat_need_3(3), abort_prefix_eq(1). C0 시험(test_preempt_pb.py:624)은 런타임 OFF만 본다; 이벤트 스트림 시험 0, K=0 엔진 세계 시험 0.
3. 동기 근거 FP4는 사실상 K=1 모양(posthoc_engine_retune.py:177-189 D4·parked 경로를 paused_p[0]에만, 나머지는 일반 신규 경로로 재입장; :93 D1이 정지 좌석을 안 뺌) → K-정확 엔진은 FP4가 가정한 것보다 KV를 더 예약. FP4 +7.9를 기대값으로 쓰면 예측과 처치가 어긋남.

## C1 단일 칸 → 목록 일반화 시 K=1 동작이 바뀔 수 있는 지점
can_park :405-406 · D1 :451(기존 정지 좌석 미차감) · 강제 재개 :456-458, :539-544, _add_parked :510-532(_unreserve 전체 해제·D5 재예약) · admission_candidates :469-487(identity 비교) · reserve/_unreserve :490-503(스칼라 _reserved) · held_slots :506-508 · _resumed :389-403(스칼라 _park_t/_park_iter/_park_reason) · on_abort :547-556 · 카운터 max_parked :383(pg_analyze:294 `mp <= 1`, sv_analyze:452) · **스케줄러 패치의 `.parked` 단일 속성 가정**(루프 `req is _pdmux_pb.parked`, is_fully_idle `parked is None` → 빈 목록이면 idle 판정이 영원히 False, 정지 요청이 add_one_req로 들어가 이중 잡힘).

## C2 해시·봉인
모듈·패치 수정 → PG/PGU/SV_HARNESS_SHA256 HEAD에서 FAIL(fail-closed, 정상 표지; 옛 결과는 Job 커밋 checkout으로 검증 가능). cost_rule eval_guard DEPS는 preempt_sim 안 파일뿐 → 엔진 수정으로 안 깨짐. 감사 문서 행번호 인용(AUDIT_serve_harness_r1:125 preempt_pb.py:496-497, AUDIT_serve_chunk_time_r1:26 :173)은 line_citations 등록 밖.

## C3 시뮬레이터 결합
results/preempt_sim/*.py·sv_sim_refs.py는 preempt_pb.py를 import하지 않음 → 엔진 수정이 기존 CPU 결과를 바꾸는 경로 없음. 위험은 시뮬레이터 수정 쪽: posthoc_engine_retune.py가 허브(cost_rule·evict·gate_theta·seat·twogpu·sv_sim_refs가 import), ps_digest.py는 ps_*.py glob.

## C4 텔레메트리
필드 추가는 옛 자료 해석 불변(.get 기본값). 위험은 이름·의미 변경: refuse.why=="max_parked"(pg_analyze:293, sv_analyze:434), resume.kind·forced(pg_analyze:243/280/407, pgu_analyze:42/85, sv_analyze:412-431), c.max_parked, park.reason 기본 "urgent"(sv_analyze:409). unset 기본값을 1에서 바꾸면 N6 echo 불일치로 새 실행 거부(fail-closed).

## C5 다른 트랙
preempt_pb.py는 main·direction-checks·layerspan-xfer·preempt-sim-slocheck에 같은 바이트(7e864a26). 기본 sync(unset/0)는 설치·패치 안 함 → 다른 트랙 Job 엔진에 안 섞임(pdmux-layer-time-72c51a5 = 8d8f6720, 라벨 없음). 결합점: sync_engine_tree.sh·engine_digest.py 수정은 layerspan LT_HARNESS_SHA256·multigpu 등록을 깸; 공유 로컬 트리 ~/Experiments/KISTI/sglang_engine_dev를 opt-in으로 sync하면 다른 worktree 기본 sync rc 5, C0·TestBuildOptIn 조용히 skip.

## C6 자원 회계
K는 런타임 env, boot pool 불변(SV 16 boot: max_mamba_cache_size 174, max_running_requests 58, max_total_num_tokens 1,702,371, chunk 8192) → 같은 Job의 F0/N3/N6 용량은 K와 무관. P arm은 K개가 좌석·Mamba 칸·KV 예약을 쥠(K=1 예약 KV token·s 라운드당 0.92M–2.95M, refuse_infeasible 0). K=4·긴 프롬프트면 예약이 전체 KV의 약 30 %까지(손계산 상한, 측정 아님) → 옛 λ에서 metric cliff 위험.

## 요구사항 R1–R14 (설계 문서 DESIGN_kpark_engine_2026-12-18.html §3에 승계)
R1 K=1 궤적 바이트 동일(고정 시험, 변이 6종 전부 FAIL해야) · R2 K=0 정지 0·궤적 동일, unset 기본 1 유지 · R3 패치의 .parked 두 곳 명시 수정, D1 정지 좌석 차감, held_slots = can_run_list 밖 정지 수, 재개는 add_chunked_req만, identity 비교 · R4 분석기가 사이드카 preempt_pb_sha256(·새 digest)을 유효성 조건으로, 옛 원자료와 안 섞음 · R5 기존 이벤트 키·의미 동결, 추가만; c.max_parked = 동시 최대 정지 수; 스키마 시험 · R6 시뮬레이터에 엔진 import 금지, posthoc_engine_retune.py·ps_*.py 수정 금지, 새 모델은 ps_ 아닌 새 파일 · R7 엔진 K 의미를 먼저 고정하고 같은 의미 시뮬레이터로 기대값 재계산, FP4 +7.9 직접 사용 금지 · R8 봉인 분석기(sv_analyze·pg_analyze·pgu_analyze·sv_spec) 수정 금지, 새 캠페인은 새 디렉터리·하네스·봉인 · R9 감사 문서 행번호는 고정 태그 기준 공시, 감사 문서 수정 금지 · R10 sync_engine_tree.sh·engine_digest.py·install_runtime.sh 수정 금지 · R11 opt-in 트리 시험은 scratch 사본만 · R12 같은 Job arm은 같은 엔진 바이트·boot 인자·fresh boot, boot facts 동일성 검사 · R13 K>1 arm 용량 먼저, 예약 KV token·s·정지 Mamba 칸·s·동시 정지 분포·refuse_infeasible 보고 · R14 GPU 정확성 관문(K=1 동치 + K>1 안전) 전 성능 측정 금지.

## 선행 순서
1 현 상태 고정 태그(HEAD + 4 Job 커밋) · 2 봉인 재검증 기록 · 3 현 코드 기준 시험 먼저 추가·커밋(K=1 고정, K=0, 이벤트 스키마·카운터, 변이 6종) · 4 K 의미 설계 + 같은 의미 새 시뮬레이터 · 5 엔진 수정(3번 시험이 수정 없이 통과) · 6 새 캠페인 하네스(감사·봉인) · 7 GPU 정확성 관문, 측정은 그 뒤.
