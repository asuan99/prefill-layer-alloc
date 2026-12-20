# AUDIT — layerchunk GPU 정확성 게이트 수집 하네스 r1 (2026-12-21, claims-auditor, read-only)

대상: branch `layerchunk` HEAD `35588f26` · PREREG rev1.2 · lcg_spec.py / lcg_runner.py / lcg_job.sh / lcg_mkseal.sh / NOTE · tests/test_lcg_harness.py · 엔진 E2 바이트(`layerchunk.py` a83e270a, 커밋 4f94a494).
감사 횟수: 이 대상 1회째(상한 2). 추정량 교체 없음(등록 규칙 그대로 읽음). 이 판정서는 라벨을 새 추정량으로 내지 않는다.

## 판정: NO-GO (봉인 보류) — 필수 수리 4 (아래 R-1–R-4), 모두 작고 GPU 불필요

거짓 PASS 경로는 찾지 못했다. 막는 이유는 등록 §7이 예상하는 V1 결과(서버 오류로 DETECTED)가
등록 V1 규칙과 E2 엔진 기록 순서 아래에서 **관측 불가**하다는 점이다. 그러면 GATE는 예상대로 가도 INCOMPLETE가 된다(F1).

실행 확인: `python -m unittest tests/test_lcg_harness.py` 51 OK(170 s) · `lcg_runner.py seal-check` → `{"problems": []}` rc 0.
변이 시험(복사본 /tmp/.../scratchpad/mut): 10개 중 9개 KILLED(pre=2 검사·cells 합 검사·env 이름 지우기·사이드카 layerchunk_sha256·DEAD 재시도·pins·VR 카운터·stock_fallback 예외·abort(b) 사이 검사). SURVIVED 1 = `tree_check`의 layerchunk.py sha 비교(lcg_runner.py:1157). 같은 검사가 lcg_job.sh:91 `cmp`와 사이드카(시험됨)에도 있어 NOTE로만 둔다.

## Findings

**F1 [BLOCKER for GATE PASS reachability] VR이 죽으면 V1의 카운터 증거가 기록되지 않는다.**
`layerchunk.py:601-603`은 forward(`:612`) **전에** `mut_reinit_skipped`를 올린다. 하지만 카운터가 실린 기록은 `after_forward`(`:672`/`:682`)에서만 나온다.
그래서 재개 cell이 forward 안에서 죽으면(§7 예상: DecodeMetadata에 prefill_wrappers 없음 → 예외 → scheduler가 SIGQUIT → 부모가 `kill_process_tree` SIGKILL) JSONL에는 `mut_reinit_skipped = 0`만 남는다.
atexit summary가 이 값을 구할 수는 있지만 부모의 SIGKILL과 경쟁한다 [유도: scheduler.py:3689-3692, tokenizer_manager.py:2559-2568, utils/common.py:1038-1068].
하네스 자신의 fake도 같다. `die_on_mut` VR을 돌리면 모든 기록에서 `max mut_reinit_skipped = 0`, status DEAD였다.
등록 §5 V1의 "mut_reinit_skipped = 0 → UNRESOLVED"를 적용하면 V1 = UNRESOLVED이고, 따라서 GATE INCOMPLETE가 예정된다. 거짓 라벨은 아니지만 Job 하나(약 3.8–6.4 h)가 V1 재등록용이 된다.
등록 문장 2("V1 DETECTED가 서버 오류로만 나온 경우…")가 전제한 경로가 닫혀 있는 셈이다.

**F2 [MAJOR] boot가 장면 안에서 죽으면 realization 장부가 날아간다.**
`lcg_runner.py:819/821/823/826`의 `scene_res["I"]` 등은 장면이 `ServerDead`로 끝나 키가 없으면 KeyError를 낸다. 결과는 `realization = {"error": "KeyError: 'I'", "realized": false}`이고 parts·final_counters가 없다(fake VR 사망으로 재현).
원자료(layerchunk.jsonl·requests.jsonl·server.log)는 남으므로 FAIL 증거를 잃지는 않는다. 다만 V1·G7(b)·G9의 사망 경로가 정확히 이 경우다.

**F3 [MAJOR, 절차] 같음 판정·라벨·GATE 종합이 봉인 코드에 없다.**
같음 판정(토큰 id + logprob 비트), G0–G9/V1/V2 라벨, GATE 종합은 `lcg_analyze.py`가 맡는데, 이 파일은 "봉인 뒤"로 등록돼 있다(PREREG §10, lcg_mkseal.sh:3).
수집은 필요한 원자료를 모두 남긴다: out_ids·lp(누적 스트림 확인: tokenizer_manager.py:1148-1160, :1720-1730)·cached_tokens·chunk_end.rids·server.log·env 덤프.
그러나 아래 선택은 코드로 아직 고정되지 않았다.
- 빠진 등록 짝 → PASS 아님
- "decode 배치 크기 1이 기록으로 확인"의 판독 방법(하네스는 decode step별 배치 크기를 기록하지 않는다. 판독 근거는 A의 t_end와 B의 t_first, chunk_end 순서뿐)
- G4 서명 파싱
- G9 flush/update 실현과 refuse 기록의 결부
봉인 전 수리 대상은 아니다. **fetch.sh 전에** 커밋하고 sha를 트랙 파일에 적어야 한다(아래 조건 C1).

**F4 [MINOR] `PDMUX_LCG_RESUME_FROM`·`PDMUX_LCG_BOOTS`는 등록되지 않았다(confound 11).**
`resume_problems`(lcg_runner.py:1003-1017)는 plan sha·봉인·트리 지문만 비교하고 host·GPU uuid·드라이버는 비교하지 않는다. 넘겨받은 boot는 pins/env 교차 비교(`state["pins"]`, :875)도 거치지 않는다.
§0의 "같은 Job·같은 노드"와 충돌한다. 다른 노드 사이의 비트 일치 비교는 거짓 FAIL을 낼 수 있다.

**F5 [MINOR] `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE`이 Job env에서 그대로 넘어간다.**
§3 머리는 "기본 True면 누수 검사가 돈다"를 G7·G9 누수 판정의 근거로 쓴다. 하지만 하네스는 이 변수를 지우지도 단언하지도 않는다(lcg_spec.py:86-87). Job env에 0이 있으면 누수 검사가 공허해진다.

**F6 [MINOR] 공시되지 않은 하네스 선택 4건 (17건 목록 밖).**
(18) resume/boots 재실행 경로(F4).
(19) "서버 프로세스의 sglang.__file__"을 같은 env의 **별도 인터프리터**로 확인한다(lcg_runner.py:868-869). 런타임 boot는 ON 줄이 보강한다.
(20) G9 비지원 요청 본문:
- max_new_tokens 8, regex `[a-z]+`
- input_embeds는 8차원 벡터 1개. tokenizer가 radix 검사로 먼저 거부하므로(tokenizer_manager.py:677-683) 차원은 닿지 않는다.
- 첫 cell 기록을 못 봐도 보내고 `sent_after_first_cell=false`로 기록한다(lcg_runner.py:548-579).
(21) out_ids를 `output_token_logprobs`의 id에서 만든다. `output_ids` 필드는 따로 저장하지 않는다(:379).
모두 판정 쪽으로 기울이지 않는다. 다만 공시 목록이 "권위 있는 목록"을 자처하므로 넣어야 한다.

**F7 [MINOR] NOTE가 낡았다.**
NOTE §2·§5·§6은 G8 미결·`RETRACT_RX`·"2 / 9"를 아직 말한다. PREREG §0-rev1.2 (a)가 NOTE §2를 구조 논증 출처로 인용하므로 NOTE 본문은 그대로 두고 날짜 붙은 부록 한 줄을 다는 편이 좋다: "2026-12-21 G8 제외(사용자 결정 6차), §2는 구조 논증 출처로만 유효, §6 미결 항목은 닫힘".

**F8 [NOTE] G9(ii)에서 pause가 chunk 경계(진행 중 chunk 없음)에 떨어진 경우.**
그러면 stock 갱신이 성공하고, §3-6 "갱신 성공은 어디서나 FAIL"과 §5 "칸 사이에 닿지 않음 → NOT_REALIZED"가 충돌한다.
pause는 첫 cell 기록 수 ms 뒤에 보내므로 cell 1–2 경계에 떨어질 것으로 예상한다 [유도]. 하네스는 update_wall과 refuse_inflight 기록을 남긴다. rev1.3을 낼 때 우선순위 한 줄을 넣기를 권한다(아래 R-1 문언 끝).

**F9 [NOTE] 공시 #1 vs 문장 4.** 문장 4의 "Nemotron-Nano-9B-v2"는 실제로 `-Base` rev dc0661c8이다. 결과 문서는 공시 #1을 함께 인용하라.

## 질문별

**Q1 (등록 그대로인가)**
등록과 일치하는 항목:
- boot 19개, 순서·트리·plan(U2가 17행, 재시도는 해당 행 바로 뒤 — appendleft)
- FORCE 2+k / VR 3:14:<D> / IAB 4:14:16, (k, ℓ) 10종
- 사다리 (8,16)→(24,32)→(48,64), 재시도 최대 2
- warmup=0 순번, `/health`만 쓰고 HEALTH_ENDPOINT_GENERATION=0(음성 대조 시험 있음)
- 실현 조건 R1/R8/§3-2(비항등. 각 conjunct를 지운 변이가 KILLED), abort (a)(b), R5 예외, server_args·env 교차 비교(max_total_tokens 포함)
- 사이드카·트리 지문
- 문장 5개(r2 원문과 글자 일치)
없는 것: 같음 판정·라벨·GATE 종합(F3, 등록상 봉인 뒤). 등록되지 않은 행동: F4·F6.

**Q2 (17건)** 각각을 점검했다. 판정을 PASS 쪽으로 기울이거나 FAIL을 숨기는 것은 없다.
- #2 pause 괄호: 없으면 갱신이 lock에서 기다렸다 stock으로 성공해 거짓 FAIL이 나므로, 괄호가 오히려 거부 경로를 닿게 한다.
- #3: 사망하지 않는 경로에서는 비항등이다. 사망 경로는 F1.
- #8: 공변량만 기록하는 것은 타당하다(파생값).
- #17: 엔진은 SGLANG_TEST_RETRACT만 읽는다(layerchunk.py:728-734). 정확한 이름 목록으로 충분하다.
공시는 불완전하다 → F6 4건.

**Q3 (G8 제외)** 일관된다.
- 코드: AR/retract 상수·장면 없음. `seal_problems`가 재도입을 막는다(시험 있음).
- PASS 정의 §6, boot 19, 재시도 41(= 19 + 10×2 + 1×2), 시간 §8: 서로 일치.
- 구조 논증은 [유도]로만 적혀 있고 GPU 주장은 없다(산수 65544 + G < 65600 + G 재확인).

**Q4 (거짓 PASS/FAIL)**
- 거짓 PASS: 하네스 안에서는 찾지 못했다. 빈 짝 → PASS 위험은 analyzer 몫이다(F3).
- E3 바이트(`layerchunk.py` 8202f2b0…, 패치 동일 → ENGINE_DIGEST 동일)는 세 곳에서 거부된다: 봉인 sha·`seal_problems`, 사이드카 `layerchunk_sha256`, `cmp`(lcg_job.sh:91).
- env: PDMUX_* 전부 지운다. SGLANG_TEST_RETRACT 계열도 지운다(F5 예외).
- INVALID/DEAD boot의 원자료는 보존하고, DEAD는 재시도하지 않는다.
- 거짓 FAIL 경로: F4(교차 노드), F8(희박).

**Q5 (변이 시험)** 위 10개 중 9개 KILLED. 사망 경로 시험(test_lcg_harness.py:1107-1118)은 DEAD·재시도 없음만 확인하고 V1 증거는 확인하지 않는다 → F1·F2를 숨겼다.

## 필수 수리 (봉인 전)

**R-1 (F1)** 셋 중 하나를 사용자가 고른다.

(A, 권고) PREREG rev1.3 등록 변경과 하네스 소수정.
하네스 수정: `HttpClient.generate`(lcg_runner.py:178-199)가 스트림 사건마다 `(wall, completion_tokens)`를 기록에 남긴다(scene I·VR의 A 요청). 사망 fake로 시험을 추가한다.
rev1.3 문언(그대로):
> "V1 사망 경로 증거(rev1.3, 실행 전 등록): VR boot에서 서버가 죽고 mut_reinit_skipped ≥ 1 기록이 없을 때, 다음 넷이 모두 서면 mut_reinit_skipped ≥ 1로 센다 — (1) B 첫 chunk_end 앞 chunk_end 2개(R1)와 rids = {B}인 ord 2 chunk_end, (2) ord 3·b = 14·stop = D인 cell 기록, (3) A 요청의 누적 출력 token 수가 ord 2 chunk_end wall 이전 마지막 스트림 사건보다 stop cell 기록 wall 이후 스트림 사건에서 더 크다(끼움 decode가 돌아 dirty = true, layerchunk.py:577·:601-603 [유도]), (4) 그 뒤 ord 3 cell 기록 0. 하나라도 빠지면 등록 규칙 그대로(mut_reinit_skipped = 0 → UNRESOLVED)."

결과 → 라벨:
| 경우 | V1 |
|---|---|
| 사망 + (1)–(4) 모두 | DETECTED(서버 오류) |
| 사망 + 하나라도 빠짐 | UNRESOLVED |
| 생존 | 등록 규칙 그대로 |

권하는 한 줄(F8): "G9(ii) 갱신 성공이라도 refuse_inflight 기록이 없고 pause 시점에 진행 중 chunk가 없었으면(update_wall이 어느 chunk의 첫 cell 기록과 chunk_end wall 사이에도 없음) NOT_REALIZED."

(B) 엔진이 forward 전에 기록을 남긴다. E2 바이트가 바뀌므로 새 sha·리뷰·지문 재봉인이 필요해 무겁다.

(C) 예상 V1 = UNRESOLVED를 받아들이고 그대로 돌린다. 이것은 GO-with-caveats(검출력)이므로, 사용자에게 "예상 GATE = INCOMPLETE"를 알리고 승인을 받아야 한다.

**R-2 (F2)** `realization_of`(lcg_runner.py:813-836)에서 `scene_res.get(s) or {}`를 쓰고, rid는 `sc.rid("I:B")` 등으로 결정론적으로 만든다. target_ord는 장면이 남긴 값이 없을 때 `None`으로 둔다(실현 False, 이유를 기록). 사망 fake 시험에서 `parts["I"]["stop_index"] is not None`을 단언한다.

**R-3 (F5)** lcg_spec.py:86 `ENV_SCRUB_NAMES`에 `"SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE"`를 더한다(기본 True 복원). 시험 한 줄을 추가한다.

**R-4 (F4·F6)** 봉인 모드에서 `PDMUX_LCG_RESUME_FROM`을 거부하거나(lcg_job.sh:30, 최소 수리), `resume_problems`가 `substrate_runner.json`의 GPU uuid·driver·host 일치를 요구하게 한다.
PREREG §0-rev1.2 (c)(또는 rev1.3)에 #18–#21을 더한다. 한 줄 문언:
> "#18 resume/boots 재실행: 이 게이트 라벨은 한 Job 안의 boot로만 내고, 넘겨받은 boot와의 비교는 기술값이다. #19 sglang.__file__은 같은 env의 별도 인터프리터로 확인. #20 G9 비지원 요청 본문(max_new_tokens 8, regex [a-z]+, input_embeds 8차원 1개, 첫 cell 기록 미관측이면 플래그 달고 송신). #21 out_ids = output_token_logprobs의 token id."

## 조건 (봉인 뒤, 차단 아님)

- C1 (F3): `lcg_analyze.py`는 fetch.sh **전에** 커밋하고 sha를 트랙 파일에 적는다. 같은 하네스 감사 1회를 거친다. 등록 짝 누락 → INCONCLUSIVE, env 덤프로 누수 검사 켜짐 확인, R-1 규칙을 구현한다.
- C2: 인용 금지 문장은 5개(상한)로 유지한다. F9·G8 미판정은 새 문장이 아니라 문장 3·4의 rev1.2 주석과 공시 #1을 함께 인용하는 방식으로 처리한다.
- 재감사(r2, 마지막)는 R-1–R-4 diff만 본다.
