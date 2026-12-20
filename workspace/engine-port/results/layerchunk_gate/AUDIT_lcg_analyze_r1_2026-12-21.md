# AUDIT lcg_analyze r1 (2026-12-21, claims-auditor, read-only) — `lcg_analyze.py` 6d9a055b / sha256 1bf1dfe1…

(저장 주체: 메인 세션 — 감사 에이전트가 회신한 본문을 요약 없이 핵심 그대로 옮김. 결과 디렉터리 lcg_runs·vessl/…0a0800c-*는 열지 않은 채 판정.)

## 판정: NO-GO
死因 2건(몇 줄 수리). 등록이 FAIL인 곳에서 INCOMPLETE를 내는 경로 1건, 등록이 NOT_REALIZED인 곳에서 FAIL을 내는 경로 1건. 거짓 PASS 경로는 찾지 못함. 이 대상 1회째, r2는 diff만.

반전 재현: 봉인 fake 고정물(`test_lcg_analyze.setUpModule`) scratch 사본 변이(scratchpad `rev.py`, 휘발성). 기존 시험 62 통과.

| 자유 표면 | 민 범위 | 판정 변화 |
|---|---|---|
| G0의 M 짝 규칙(C-3 끝 "서명과 무관하게 비교") | U2 M rep0 Prefill 줄 6개 `#new-seq 1→2` + U2 `M:0:3` lp 비트 1 + A3 `S:512:0` 실제 불일치 1 | analyzer: G0 BASELINE_UNSTABLE → G3 UNRESOLVED, GATE INCOMPLETE. 등록 독해: G0 PASS(rep0은 짝 아님), G3 FAIL, GATE FAIL |
| G7 미실현 칸 출력 비교(C-11) | IAB `abort_inflight` 삭제(미실현) + IAB `I:A` lp 비트 1 | analyzer: G7 FAIL, GATE FAIL. 등록: G7 NOT_REALIZED, GATE INCOMPLETE |

**死因 1 (G0).** §3-3 "U1의 같은 서명 반복끼리 다르면 G0 위반", §4 "G4는 서명까지". 반복마다 prompt가 바뀌므로 성립하는 독해는 "U1·U2에서 서명이 같은 반복끼리"뿐. `q_g0`(:691-695)는 서명이 달라도 비교 → batch 도착 경쟁 같은 비결함 원인으로 BASELINE_UNSTABLE → G1–G9 출력 불일치 FAIL 전부 UNRESOLVED("FAIL은 지우지 않는다" 위반). PASS 쪽이 아니라는 것만으로 보수적 독해가 아니다.

**死因 2 (G7).** §5 G7: "abort가 등록 시점에 닿지 않음 → 그 칸 NOT_REALIZED(사망·누수는 여전히 FAIL)". `q_g7`는 미실현이어도 ABA:resend·PA:after(:884-896), IAB I:A·PB:after(:910-911)를 판정 짝으로 비교. 거짓 FAIL 기전: (b) 미실현이면 A의 남은 decode가 {A,B} 배치로 돌아 U1 혼자 순차와 logprob 비트가 정당하게 다를 수 있음. G5는 같은 상황을 기술값으로 처리 → 규칙 간 불일치.

## 최소 수리 (fetch 전)
- **R-1** `lcg_analyze.py:671-695`: G0 M 키는 반복별 `m_signature(u1, rep)`·`m_signature(u2, rep)`가 둘 다 읽히고 같을 때만 판정. 다르거나 못 읽으면 descriptive(불일치 기록하되 mismatches·blocks에 넣지 않음). C-3 끝 문장 수정. 시험: "U 서명 다르고 출력 다름 → G0 PASS, A3 S 불일치 → G3 FAIL".
- **R-2** `:880-896`·`:908-911`: (a)·(b)의 `why`가 비어 있지 않으면 그 칸 출력 비교 `judged=False`((a) ABA:resend·PA:after, (b) I:A·PB:after). `request_errors`(:864·:901)·`boot_gate` 사망·누수 FAIL은 유지. C-11 문언 수정, `test_abort_not_reached`(test :503-504) 단언을 NOT_REALIZED로, 미실현 IAB + I:A 불일치 → NOT_REALIZED 시험 추가.
- **R-3 (MINOR)**: `q_g5`가 `i_realization`을 부를 때 `ctx.disclosures.append(DISCLOSURE_D2)`(지금은 V1 생존 경로 :1032에서만 → GATE PASS 경로에서 D-2 누락).

## 질문 답 요약
1. C-6 엄격 독해 수용. 실 Job에서 늦은 기록은 생기지 않음[유도](watchdog SIGQUIT srt/utils/watchdog.py:163,:221 → tokenizer_manager 프로세스 트리 종료 :1516 → 소켓 닫힘 → B 스레드 기록 후 종료, `jb.join` 반환 전 lcg_runner.py:500). 멈춤(비사망)이면 V1은 생존 경로 mut 0 → UNRESOLVED. "늦은 append 공시만" 완화는 봉인 안 된 바이트로 판정 = PASS 쪽 이동, 불허.
2. C-2 거짓 NOT_REALIZED 가능성 낮음(warmup dp1 단일 요청 http_server.py:1801-1804, 창 안 running batch = A만, (e) 여유 수십–수백 ms 대 수 ms). 유효 짝을 좁혀 FAIL을 NOT_REALIZED로 바꿀 수는 있으나 §11 문장 3이 기록 확인을 요구하므로 허용.
3. C-3 줄 형식 확인(common.py:1136-1141, metrics_mixin.py:389, output_processor_mixin.py:328): stock은 chunk당 1줄, layerchunk는 비최종 cell 줄 없음(layerchunk.py:672-673), 최종 cell chunk_end 직후 chunk당 1줄(:683) → zip 대조 성립. dev 트리와 봉인 트리 U·A의 동일성은 digest 대조 안 함[유도: 패치가 scheduler.py·tp_worker만].
4. C-4 등록 충실(flush는 `is_fully_idle()` 요구 scheduler.py:2946-2964 → 성공 = 이상; 갱신 처리 :975-984는 rev1.3 (b)와 일치). C-5: G4·G6 FAIL 칸에 사망 없음 → 그 라벨은 등록 밖이나 arm boot가 G1–G3 arm이라 GATE 불변 → m-1 공시.
5. `v1_death_path` = rev1.3 (a) 글자 대응 일치, D-1 문장 = m2 본문 일치.

그 밖 반증 실패: GATE 합성(:1131-1141) = §6, 무결성은 PASS만 INCOMPLETE로, 빈 짝 UNRESOLVED, G5 사다리 = runner `next_candidate`, 커버리지 HYBRID_PATTERN 실측, VACUOUS·V2→G6, 누수 정규식(scheduler_runtime_checker_mixin.py:248,:282), env 덤프 `SGLANG_` 기록.

## MINOR 공시 문장 (analyzer 공시, §11 상한 무관)
- m-1: "G4·G6 라벨의 서버 사망·누수 FAIL은 등록 §5 G4·G6 FAIL 칸에 없는 analyzer 판독(C-5)이다. G4·G6 arm boot는 모두 G1–G3 arm이라 GATE 라벨은 바뀌지 않는다."
- m-2: "G4 서명은 server.log Prefill 줄의 (#new-seq, #new-token, #cached-token) 열로, 등록 서명(rid 집합·rid별 extend 길이)보다 거칠다. runtime boot에서는 chunk_end.rids로 rid 수만 대조했다."
- m-3: "S 요청에서 cached_tokens ≠ 0인 것은 등록(§3-1)대로 뺐고, 1건이라도 빠지면 그 질문을 PASS로 내지 않았다(INVALID, 등록보다 엄격)."
- m-4 (발생 시만): "봉인(BOOT_SHA256SUMS) 뒤 기록으로 해시가 깨진 boot는 INVALID로 처리했다. 등록 §2 목록 밖의 analyzer 무결성 판독이며 PASS 쪽으로 움직이지 않는다."

r2는 R-1–R-3 diff와 새 시험만. r2에서도 死因이 남으면 사용자 결정.
