# AUDIT — layerchunk 정확성 게이트 PREREG rev0 설계 감사 r1 (2026-12-20, claims-auditor, 규칙층·하네스 전)

대상: `PREREG_LCGATE_rev0_DRAFT_2026-12-20.html`. 판정 추정량 = 비트 일치(결정적 비교, confound 16 해당 없음). 읽기 전용. 엔진은 커밋 53ca061e + 진행 중 수리 작업트리를 함께 읽음.

## 등급: NO-GO (rev0) — 死因 3건(N2 2, N3 1), rev1 문언·boot 표 수리로 닫힘. 재감사 r2 = diff만 보는 마지막 회차.

## 반전 시험 표
| 자유 표면 | 민 범위 | 판정 변화 | 근거 |
|---|---|---|---|
| FORCE k 의미 | 등록 "B의 chunk 순번" vs 코드 boot 이후 전역 순번 | 死因(N2): G5 NOT_REALIZED 또는 엉뚱한 요청에서 실현 | layerchunk.py:27, :437-440(WIP); warmup이 순번 0(http_server.py:1793-1797,1922); A3·A1에서 S 12요청이 먼저 순번 사용 |
| G5 ℓ {14,28,42}, 다음 층 종류 | 모델 패턴 전수 | 死因(N3): Mamba 다음 칸 구조상 0건 → GATE PASS 도달 불가 | 패턴(scripts/compo/make_variant.py:68) P[14]=*, P[28]=P[42]=-(MLP); 세 cut 앞 층 모두 M; [42,56) attention 없음(attention 14·21·30·39) |
| 후보 n_A 24·48, D=16 | n_A>D | 死因(N2): 거짓 FAIL·거짓 V1 DETECTED | 창 뒤 A 잔존 → B·A 배치 크기 2 decode, B oracle 무효(M4가 B에도) |
| G8 B 기준 | 설계 그대로 | 거짓 FAIL | B가 decode 여러 개와 함께 decode |
| G4 짝짓기 | 규칙 미등록 | 반전 미확인, 규칙 보완 | 같은 서명 U 반복 여럿 |
| "안전 설정"(VR·VS) | 정의 없음 | 미등록 자유 표면 | §3-6 |
| 대체 기준 | 봉인 전 1택 | 반전 없음, caveat | §4 |

## 필수 수리 (rev1)
1. [死因] FORCE 순번: "SEL = boot 이후 전역 split batch 순번(warmup 포함). 장면 I·abort(b)·VR은 I 전용 boot, 순서 warmup → A → B 고정. B chunk k 전역 순번 = 2+k. harness는 /health만(/health_generate 금지). stop 실린 cell 기록 ord가 chunk_end.rids로 B의 k번째 chunk임이 확인될 때만 실현." (대안: 엔진이 요청 상대 순번.)
2. [死因] G5 커버리지: A1(every:1) ℓ ∈ {13, 14, 15}; A3(14,28,42) ℓ ∈ {14, 42}; k ∈ {0, 2, last=3}. 문언: "재개 첫 층이 Mamba인 칸·attention인 칸 각 ≥1, 그리고 마지막 chunk에서 멈춤 ≥1."
3. [死因] oracle 유효: 후보 (n_A, D) = (8,16) → (24,32) → (48,64). 실현 = B stop 다음 cell에 interleaved_before ≥1, reinit=true, 그 창에서 interleave_skipped_empty 증가(A 창 안 종료). 선 짝에서만 A·B 전체 64 token 판정. V1 불일치도 이 짝에서만 DETECTED; 서버 오류는 어디서나.
4. G8: B는 첫 출력 token id·logprob(B 마지막 chunk, chunk_end.rids == {B})로 판정, 전체 출력 기술값. 시계: JSONL wall clock 추가 또는 boot 기록 offset 등록. layerchunk.py:348이 SGLANG_TEST_RETRACT 거부 → "KV 압박만" 확정.
5. FORCE 오염 분리: S·M·G6·abort(a) boot에는 FORCE 없음. §3-6에 I 전용 boot 전부(예 A1 6 + A3 2~4 + abort(b) 1 + VR 1), 후보 재시도 boot 단위.
6. 런타임 실현 양성 증거: 모든 A 런타임 boot에 'PDMUX layerchunk ON' 줄·등록 plan JSONL boot 기록, cells == Σ chunk × n_cells(plan), stock_fallback == 0, sglang.__file__ ⊂ 트리 A. 어기면 boot INVALID, 그 boot PASS 0. A0·U에는 ON 줄·JSONL 없음. 카운터(mut_reinit_skipped·mut_stash·interleave_skipped_empty) 미출력·summary() 호출처 없음 → 출력 필요.
7. FAIL 은폐 차단: (a) BASELINE_UNSTABLE이어도 서버 사망·누수·거부 실패는 FAIL, 출력 불일치만 UNRESOLVED (b) 미실현 후보·NOT_REALIZED 칸 출력도 전부 비교 기록, 유효 짝 불일치 = FAIL (c) G6 arm cached_tokens ≠ U1 둘째 cached_tokens → FAIL, U1 자신이 16384 아닐 때만 NOT_REALIZED (d) G7 서버 사망·누수 = abort 위치 무관 FAIL (e) G9 지원 안 되는 요청이 오류 없이 처리 = FAIL.
8. G7 시점: harness가 JSONL을 따라 읽고 POST /abort_request {rid}; (a) 대상 chunk cell 기록 직후, (b) stop 기록 직후. 실현: abort_inflight ord가 대상 chunk이고 0 < next_cell < n_cells → (a); stop과 다음 cell 기록 사이 → (b). (a) 뒤 abort prompt 재송신해 U1 단독과 비교·cached_tokens 기록. (b)에서 A 출력도 판정.
9. G9 범위 봉인: 거부 종류 열거(입력 logprob, max_new_tokens 0, grammar, hidden_states). 지원 안 되는 요청을 32768 지원 요청과 동시에, 지원 요청 출력 = U. 칸 사이 /flush_cache(N1)·가중치 갱신(N3) → 실패 응답·생존·이후 출력 일치. G9는 boot 마지막 장면. m1·m5는 CPU 시험으로 닫힌다는 표를 §1에.
10. 고정 인자: --chunked-prefill-size 8192 명시(기본 4096~16384, server_args.py:1170-1226). boot마다 후처리된 server_args(attention_backend, disable_piecewise_cuda_graph, chunked_prefill_size, overlap, mamba strategy, page_size, random_seed, max_total_tokens(AR 제외)) 덤프, arm 간 다르면 rc 중단.
11. "안전 설정"·G4 짝: "A arm 반복은 같은 서명의 모든 U1 반복과 비교. U1 같은 서명 반복끼리 다르면 G0 위반 기록." M 3회는 반복마다 새 prompt.
12. V MISSED: "MISSED → 짝 G는 INCONCLUSIVE(VACUOUS), GATE는 PASS 아님, 설계 재검토." V2는 _insert_helper가 기존 노드 mamba_value를 덮지 않아(mamba_radix_cache.py:1158-1170) 물린다 [유도].
13. Job 크기: boot 약 18~20개(+재시도), 약 2.5~4 h, 재시도 최대 약 5 h. 사용률 재작성.

## MINOR
- prompt 8193(1-token 마지막 chunk)·SSD chunk 비정렬 길이(예 12345) 추가.
- G6 쌍을 boot 첫 장면(warmup 직후)으로, 또는 mamba pool 크기 기록.
- logprob_start_len=-1이 request_refusal(0 ≤ start < n) 통과 확인.
- §0 "radix 켬(따로 표시한 칸 제외)" 삭제.
- G7 누수: SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE 기본 True(environ.py:220, common.py:3772); "idle = /get_load 0 뒤 ≥1 s" 등록.
- G2 FAIL이면 G3~G8을 A56 기준으로도 기술값 병기 — 지금 등록.
- boot별 substrate.json·clk_summary 보존(confound 11).

## 결과 문서에 그대로 넣을 문장
1. "이 게이트는 정확성(출력 token id·출력 logprob 비트 일치와 변이 검출)만 본다. 시간·이득 주장은 0이며, 이 결과를 층 축 이득의 근거로 인용하지 않는다."
2. "V1 DETECTED가 서버 오류로만 나온 경우는 스위치가 배선되어 있다는 뜻이지 reinit이 완전하다는 뜻이 아니다. 완전성 쪽 증거는 G5다."
3. "G5·G8의 전체 출력 비교는 decode 요청이 배치 크기 1로 돈 것이 기록으로 확인된 짝에 한정한다. 그 밖의 짝의 전체 출력은 기술값이며 정확성의 증거도 반증도 아니다."
4. "G8의 'B retract 0'은 구조상(진행 중 요청은 running_batch 밖) 거의 항등이다. G8의 정보는 끼움 창 안에서 retract가 실현된 상태에서 B의 첫 출력이 같았다는 데 있다."
5. "PASS는 등록된 모양(Nemotron-Nano-9B-v2, flashinfer, piecewise CUDA graph 끔, overlap 끔, mixed chunk 끔, chunk 8192, 등록된 prompt 길이·멈춤 층·chunk 순번, 강제 끼움 decode 배치 크기 1)에 한정한다. triton·fa3, piecewise CUDA graph 켬, E3 정책 끼움, 다른 모델로 확장하지 않는다."
6. (대체 기준 시) "이 게이트는 token id만 비교했다. greedy argmax를 바꾸지 않는 수치 차이는 잡지 못한다."
권고: caveat 상한(5) 때문에 rev1에서 3과 4를 하나로 합칠 것.

열린 항목: "(구현 뒤 확인)"(ENGINE_DIGEST, KV 축소 값, 거부 종류)은 수리 커밋 뒤 rev1에서 채움, r2는 그 diff만.
