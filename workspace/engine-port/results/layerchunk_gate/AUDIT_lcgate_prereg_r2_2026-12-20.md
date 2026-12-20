# AUDIT — layerchunk 정확성 게이트 PREREG rev1 재감사 r2 (2026-12-20, claims-auditor, 규칙층 마지막 회차, diff만)

대상: `PREREG_LCGATE_rev1_DRAFT_2026-12-20.html`. 대조: r1 판정서, layerchunk.py @4f94a494, layerchunk_scheduler.patch, make_variant.py:68, dev tree(http_server.py, environ.py, utils/common.py, tokenizer_manager.py, schedule_batch.py, scheduler.py, mamba_radix_cache.py). 추정량 = 비트 일치(confound 16 해당 없음).

## 판정: 쓰인 그대로는 NO-GO. 감사 상한 도달 → 사용자 결정.

r1 수리 2·3·5·6·8·10·11·12·13과 MINOR 7은 문언대로 닫힘. 엔진과 일치: 층 패턴 P[13]=M, P[14]=*, P[15]=-, P[28]=P[42]=-, attention 14/21/30/39; 등록 ℓ 전부 내부 cut(layerchunk.py:363); I·I-AB FORCE 2+k·4:14:16 일관; 변이 env 이름 RUNTIME_ENVS 안, 짝 규칙(:255-263, :366); 기록 필드(ord, interleaved_before, reinit, stop, c, wall, chunk_end.rids, abort_inflight, next_cell) 존재; G6 실현 {8192,16384} 타당(mamba_radix_cache.py:659-663); request_refusal이 logprob_start_len=-1 통과.

남은 결함 4(D1은 r1 처방 자체의 자기 적용 실패, 게이트 #113):
- D1(N3, 수리 1 파손): /health = /health_generate 같은 handler(http_server.py:476-500), SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION 기본 True(environ.py:493) → /health마다 1-token generate, idle이면 split batch 순번 소비(scheduler.py:1619). 준비 확인 첫 200이 A를 순번 2, B chunk k를 3+k로 밀어 G5·V1·G7(b)·G8 모두 NOT_REALIZED, GATE는 구조상 INCOMPLETE.
- D2(공허 PASS): AR boot는 B 앞에 decode 요청 8개 → B chunk 1 ≠ 순번 3, FORCE 3:14:64가 decode 요청 prefill에서 멈춤. §3-5 실현 조건에 rids={B} 확인 없음 → B가 한 번도 안 멈춰도 G8 PASS.
- D3(공허 PASS): SGLANG_LOG_MS 기본 False → server.log 시각 1 s 해상도(utils/common.py:1136-1141), 창 ≈ 1 s라 "retract가 [stop wall, 다음 cell wall] 안" 판정 불가.
- D4(INVALID 은폐): 거부된 max_new_tokens=0 요청의 1-token abort prefill은 prefill-only로 남아 혼자 배치되면 stock_fallback(schedule_batch.py:884-889; test_layerchunk.py:436-437) → §2 "stock_fallback == 0, G9 예외 없음"이면 A3 boot 전체 INVALID, G3·G4·G6의 A3 몫이 함께 무너짐. §2 괄호 문장은 거짓.

사용자 결정 3줄: 무엇 = rev1에 기계적 결함 4(D1–D4), 각각 GATE PASS 차단 또는 공허 PASS. 왜 = 2회차(상한), D1은 r1 처방에서 나옴. 선택지 = (A, 권고) R1–R10 문언 그대로 반영(새 문턱·격자·arm 없음), 하네스 감사가 하네스 항목으로 확인, 등급 GO-with-caveats + 문장 5 / (B) 3차 규칙 감사(상한 위반) / (C) G8·G9를 이 게이트에서 빼고 따로 등록.

## 필수 수리 문언
R1(§3 머리, "하네스는 /health만…" 대체): "모든 boot의 서버 env에 SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0을 넣는다(기본 True면 /health도 1-token 생성 요청을 보내 idle일 때 split batch 순번을 먹는다; http_server.py:476-500, environ.py:493). 준비 확인은 이 설정 아래의 /health 200만 쓰고 /health_generate는 금지. 이 env는 boot env 덤프에 남기고 arm 사이에 다르면 rc 16. I 계열(I-A1·I-A3·I-AB·VR) boot에서 B의 첫 chunk_end 앞 chunk_end 기록 수가 2(warmup, A)가 아니고, AR boot에서 9(warmup, decode 요청 8)가 아니면, 그 boot의 G·V 칸은 NOT_REALIZED."
R2(§3-5, boot 표 18행): "decode 요청 8개는 한 번에 하나씩, 직전 요청의 첫 token 수신 뒤 보낸다(각 4096 ≤ 8192: 요청마다 split batch 1개, 순번 1–8). B는 순번 9부터; FORCE = PDMUX_LAYERCHUNK_FORCE=10:14:64(B의 chunk 1). 실현 조건에 추가: stop 필드가 실린 cell 기록의 ord = 10, 그 ord의 chunk_end.rids = {B}, rids = {B}인 chunk_end 4개." 18행 "FORCE 3:14:64" → "FORCE 10:14:64", §3-5 "(2+1)" 삭제.
R3(§3-5 시계): "모든 boot env에 SGLANG_LOG_MS=1(기본이면 server.log 시각이 초 단위, utils/common.py:1136-1141). retract 실현 = 'KV cache pool is full. Retract requests.' 줄의 ms 시각을 서버 프로세스 TZ로 epoch 변환한 값이 [stop cell 기록 wall, 다음 cell 기록 wall] 안. 경계에서 ±1 ms 안은 창 밖으로 센다."
R4(§5 G8 FAIL 칸): "B rid retract ≥ 1" 삭제. 추가: "B의 마지막 chunk_end 뒤 B rid가 다른 chunk_end.rids에 다시 나타나면(prefill 뒤 stock retract) 기술값." (진행 중 B는 구조상 retract 안 됨, prefill 뒤 retract는 stock 동작 → 거짓 FAIL 방지)
R5(§2 boot 유효): G9 괄호를 "stock_fallback == 0. 예외: G9 boot에서 rids가 전부 reject_request 기록을 가진 rid인 stock_fallback 기록(max_new_tokens = 0 거부 요청의 1-token abort prefill이 혼자 배치될 때, schedule_batch.py:884-889)은 세지 않는다. 그 밖의 stock_fallback ≥ 1 → INVALID."로 대체.
R6(§3-6 G9 (i)): "지원 안 되는 요청은 지원 요청의 첫 cell 기록을 본 직후 보낸다. 엔진 거부 셋(입력 token logprob, max_new_tokens = 0, regex)의 실현 = 그 rid의 reject_request 기록; 오류 응답인데 기록이 없으면 그 종류 NOT_REALIZED. input_embeds(radix 켬, tokenizer_manager.py:677-683)·return_hidden_states(--enable-return-hidden-states 없음, :850-856)는 tokenizer가 먼저 400을 내므로 엔진 경로를 지나지 않는다: 기대 = 오류 응답·reject_request 기록 0, 오류 없이 처리되면 FAIL, 엔진 거부 증거로 세지 않는다. 지원 요청 출력은 그 rid의 chunk_end 4개가 모두 rids = {그 rid}일 때만 판정하고 아니면 기술값. 서버 사망·지원 안 되는 요청의 무오류 처리·flush·갱신 성공은 어디서나 FAIL."
R7(§3-7 19행, §3-2): "VR은 §3-2 후보 사다리를 그대로 따른다: FORCE = 3:14:<D>, (n_A, D) = (8,16) → (24,32) → (48,64), 실현 조건 §3-2와 같음; V1은 실현된 후보에서만 판정." 19행 "3:14:16" → "3:14:<D 후보>".
R8(§5 G5 PASS 칸): "A·B 전체 64 token" → "A 전체 n_A token·B 전체 64 token". §3-2에 추가: "rids = {B}인 chunk_end 수가 4가 아니면 그 boot는 NOT_REALIZED(k = 3을 마지막 chunk 커버리지로 세지 않는다)."
R9(§3-4 (a) 재송신): "재송신 기준: cached_tokens = 0이면 U1 단독. cached_tokens > 0이면 U1 G6 쌍의 첫(cold)·둘째(cached) 출력이 비트 일치할 때만 U1 단독과 비교해 판정하고, 아니면 재송신 출력은 기술값(서버 사망·누수 FAIL은 그대로)."
R10(MINOR): §0-rev1 표 5번 절 표시 → §3-7, 9번 → §1·§3-6.

## 남은 caveat(차단 아님)
- G8은 PrefillAdder token 예약 때문에 max_total_tokens 압박으로 실현 안 될 수 있음 — §12 하네스 CPU 확인으로 이미 미룸, 결과는 거짓 라벨이 아니라 NOT_REALIZED.
- "약 5 h" 재시도 상한은 예보.

## 결과 문서 그대로 문장(5, 상한)
1. "이 게이트는 정확성(출력 token id·출력 logprob 비트 일치와 변이 검출)만 본다. 시간·이득 주장은 0이며, 이 결과를 층 축 이득의 근거로 인용하지 않는다."
2. "V1 DETECTED가 서버 오류로만 나온 경우는 스위치가 배선되어 있다는 뜻이지 reinit이 완전하다는 뜻이 아니다. 완전성 쪽 증거는 G5다."
3. "G5·G8의 전체 출력 비교는 decode 요청이 배치 크기 1로 돈 것이 기록으로 확인된 짝에 한정하고(그 밖의 전체 출력은 증거도 반증도 아닌 기술값), G8의 'B retract 0'은 구조상 거의 항등이라 G8의 정보는 끼움 창 안 retract 실현 상태에서 B의 첫 출력이 같았다는 데 있다."
4. "PASS는 등록된 모양(Nemotron-Nano-9B-v2, flashinfer, piecewise CUDA graph 끔, overlap 끔, mixed chunk 끔, chunk 8192, 등록된 prompt 길이·멈춤 층·chunk 순번, 강제 끼움 decode 배치 크기 1)에 한정한다. triton·fa3, piecewise CUDA graph 켬, E3 정책 끼움, 다른 모델로 확장하지 않는다."
5. "G9의 엔진 거부 경로 증거는 입력 token logprob·max_new_tokens 0·grammar 셋에 한정한다. input_embeds·return_hidden_states는 이 등록 모양(radix 켬, hidden states 반환 끔)에서 tokenizer가 먼저 거부해 엔진 경로를 지나지 않았다."
