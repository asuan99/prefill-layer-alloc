# AUDIT — layerchunk GPU 정확성 게이트 수집 하네스 r2 (2026-12-21, claims-auditor, read-only, 마지막)

(저장 주체: 메인 세션 — 감사 에이전트는 Write 도구가 없어 본문을 회신했고, 아래는 그 본문을 그대로 옮긴 것이다.)

- 대상: `git diff 8797aae5 5efcda9f` (커밋 5efcda9f)만. 수리 R-1–R-4·F7, 사용자 결정 7차(R-1 = A).
- 감사 횟수: 이 대상 2회째(상한).
- 추정량: r1·rev1.3 등록 그대로. 새 추정량 도입 없음.

## 판정: GO with MINOR

Harness를 그대로 봉인한다. 死因 0. 아래 MINOR 3건은 봉인 바이트를 바꾸지 않는다. C1(analyzer 감사)과 결과 문서가 이것을 이어받는다.

**실행 확인**
- `test_lcg_harness.py`: 57 OK (232 s)
- `test_layerchunk.py` + `test_layerchunk_build.py`: 56 OK
- `lcg_runner.py seal-check` → `{"problems": []}`, rc 0
- scratch에서 `lcg_mkseal.sh` 실행: rc 0. 목록 14줄, PREREG 줄은 `PREREG_LCGATE_rev1.3_2026-12-21.html` 하나(sha b8bf904d…).

**변이 시험** (scratch 복사본, 새 시험 5개 대상): 10개 중 9개 KILLED.

| 변이 | 결과 |
|---|---|
| M1 stream_events append 제거 | KILLED |
| M2 I 장면 KeyError 복원 | KILLED |
| M3 ABORT_A KeyError 복원 | KILLED |
| M4 target_ord None `why` 제거 | KILLED |
| M5 IDLE scrub 제거 | KILLED |
| M6 R-4 줄 제거 | KILLED |
| M7 R-4가 RESUME만 검사 | KILLED |
| M8 stream wall을 t_send 상수로 | KILLED |
| M9 record가 stream_events 버림 | KILLED |
| M10 ABORT_B fallback force_ord +1 | **SURVIVED** (m1) |

## 수리별

**R-1 — 반영됨**
- 하네스: `HttpClient.generate`(lcg_runner.py:169, :193)가 스트림 사건마다 `[wall(), 누적 completion_tokens]`를 남기고, `_record`(:386) 경로로 `requests.jsonl`의 `stream_events`에 실린다. 예외가 나도 `out`은 반환되어 연결이 끊긴 요청도 그때까지의 사건을 보존한다. M 묶음은 스트림이 아니므로 `[]`(공시 #5와 일치, 시험이 단언).
- 판독 가능성: 사망 fake VR에서 JSONL의 `max mut_reinit_skipped = 0`(F1 재현). 같은 파일만으로 조건 (1)–(4)가 모두 True로 판독되고, (3)·(4)는 같은 파일 위에서 각각 거짓으로 뒤집힌다(시험 :1196-1211). 결정 가능.
- 실엔진에서 (3) 관측 [유도]: VR은 사다리상 n_A ≤ D라서 실현 조건대로면 A가 끼움 창 안에서 끝난다(layerchunk.py:568-578). A의 마지막 사건과 HTTP 종료가 사망 전 resume cell 앞에서 나오며, 사망 직전 사건 하나가 경쟁에서 져도 앞선 n_A−1 ≥ 7개 사건이 남는다.
- PREREG rev1.3: r1 규칙 문언(464자)·결과→라벨 표 3행·F8 한 줄(137자)·#18–#21(262자)이 r1 원문과 부분문자열로 글자 일치(프로그램 대조). §11은 rev1.2와 바이트 동일·`<li>` 5개, §0-rev1.2도 바이트 동일. §5 V1·G9 칸의 rev1.3 주석은 규칙과 모순 없음(사망했어도 ≥1 기록이 있으면 "이 칸 그대로" → 서버 오류로 DETECTED).
- glob·봉인 목록은 rev1.3만(lcg_spec.py:280, mkseal 출력). rev1.2는 SUPERSEDED 머리만, 봉인 목록 밖.

**R-2 — 반영됨, 해석 충실·편향 없음**
- `realization_of`(:821-830)는 `scene_res.get(s) or {}`, rid는 결정론적 `lcg.<boot>.<key>.end`(:360-361), 장면 코드 key(`I:B`, `ABA:abort`)와 일치.
- ABORT_B fallback `FORCE_ORD0 + k`: `scene_abort_b`의 식(:530)과 같음 — 재구성이지 추정이 아님.
- ABORT_A `target_ord = None` + `why`: target은 실행 시점 `n_chunk_end()`에 달림(:510-511) → 사망 boot에서 재구성 불가, `None` → realized False가 정직한 처리.
- 편향 없음: 재시도는 status OK boot에만(:984) → 사망 boot 장부는 후보 선택에 안 들어가는 기술값. 사망 = FAIL 또는 death-evidence 판정은 analyzer가 원자료로 하며, 장부의 "realized False"가 FAIL을 NOT_REALIZED로 바꾸는 경로는 하네스 안에 없음.

**R-3 — 반영됨.** `ENV_SCRUB_NAMES`(lcg_spec.py:87)에 IDLE. U1·A3 server_env에서 BUSY·IDLE 모두 지워짐(시험, M5 KILLED).

**R-4 — 반영됨.** lcg_job.sh:36이 `mkdir`(:37)보다 앞에서 SEALED + RESUME_FROM 또는 BOOTS를 rc 16 ABORT_CONFIG로 거부(시험이 `raw` 미생성 단언). TEST_MODE는 둘 다 받음(rc 0). runner는 이 변수를 env에서 직접 읽지 않고 job.sh가 넘기는 `--resume-from`·`--boots`(:55-56)로만 받음 → 봉인 진입점에서 다른 경로 없음. #18–#21 글자 그대로, "공시 합계 21건" 명기.

**F7 — 반영됨.** NOTE 끝 부록 한 줄, 본문 불변, r1 권고와 같음.

## 추가 질문
- **V1 판독기가 harness 밖 — 수용.** 등록(§10)·r1 C1에 따라 판정 코드는 봉인 뒤 `lcg_analyze.py`. 시험 쪽 helper는 "파일로 충분하다"는 결정 가능성 증명일 뿐 판정이 아니며, analyzer가 복사할 근거로 인용하지 말 것.
- **daemon-thread FileNotFoundError — 실행에 무해(시험 아티팩트).** fake 서버가 "사망" 뒤에도 B 소켓을 열어 둬 B 스레드가 request_timeout 60 s 동안 살아 tempdir 삭제 뒤 기록을 씀(사망 시험 각 ~62 s의 원인). 실 Job에서는 서버 프로세스 트리 사망 또는 `srv.stop()`으로 연결이 닫혀 즉시 반환. 늦은 기록은 같은 boot `requests.jsonl`에 남고 realization 장부(기술값)에서만 빠짐. VR은 18행(마지막 아님)이라 SHA256SUMS 전에 끝나고, 19행 VS는 동기 `send`만 써 남는 스레드 없음. 사망 경로 수리로 새로 생긴 결함 아님.

## MINOR (봉인 바이트 불변, 문장 그대로 승계)

- **m1** (M10 SURVIVED): "R-2의 ABORT_B fallback `force_ord = FORCE_ORD0 + k`는 scene_abort_b와 같은 식이지만 시험으로 고정되지 않았다. 사망한 boot의 realization 장부(기술값)에만 닿고 재시도·라벨에는 닿지 않는다."
- **m2** (조건 (3)의 시각, analyzer C1용 구현 주석, 새 인용 금지 문장 아님): "`stream_events`의 wall은 클라이언트 수신 시각이다. 엔진 기록 wall과 같은 호스트 시계지만 생성 시각보다 늦다. (3)이 거짓으로 서려면 ord 2 chunk_end 전에 생성된 token이 stop cell 기록 뒤에야 수신돼야 한다. E2에서는 ord 2 시작부터 stop cell까지 decode가 돌지 않으므로[유도, layerchunk.py:568-578], 그러려면 수신 지연이 B 첫 chunk 시간을 넘어야 한다. analyzer는 (3) 판독 시 이 사실을 결과 문서에 공시한다."
- **m3** (표기): "lcg_runner.py:2·:11과 lcg_spec.py:201·:284·:293·:295의 'rev1.2' 표기는 rev1.3에 그대로 남은 §0-rev1.2 절을 가리키는 이력 표기이며, 봉인 대상 PREREG는 rev1.3 하나다." 고치려면 봉인 전에. 고치지 않아도 판정 같음.

## 봉인 뒤 조건 (차단 아님, 유지)
- **C1**: `lcg_analyze.py`는 fetch.sh 전에 커밋하고 sha를 트랙 파일에 적는다. 같은 하네스 감사 1회. 확인: rev1.3 §0-rev1.3 (a) 규칙을 조건 넷·표 그대로 구현(m2 공시 포함) · (b) G9(ii) 우선순위 · 등록 짝 누락 → INCONCLUSIVE · env 덤프로 누수 검사 켜짐(IDLE·BUSY 부재) · r1 F3 미고정 선택 4건(빠진 짝, decode 배치 1 판독, G4 서명 파싱, G9 refuse 결부)을 코드로 고정.
- **C2**: 인용 금지 문장은 5개(§11, 바이트 불변) 유지. F9·G8 미판정은 공시 #1·rev1.2 주석 동반 인용으로 처리. m1–m3은 공시·구현 주석이라 상한 소모 없음.
- 이 대상 감사는 상한(2회) 도달. 봉인 뒤 바이트가 바뀌면 이 판정은 승계되지 않음(새 대상).

## 근거 산출물
- 수리 커밋 diff: `git diff 8797aae5 5efcda9f`
- 변이 스크립트·scratch 복사본: 세션 scratchpad(`mut.py`, `r2/`; 시험용 `LCG_HARNESS_SHA256`은 scratch에만, 실제 폴더에 쓰지 않음) — 휘발성
- r1 판정서: `AUDIT_lcg_harness_r1_2026-12-21.md` · PREREG: `PREREG_LCGATE_rev1.3_2026-12-21.html`
