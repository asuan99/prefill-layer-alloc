# 하네스 감사 r1 — 선점 빈도·회수 비용 (PREREG rev1 DRAFT, main 95d99578)

감사자: claims-auditor, 2026-12-03, 1/2회. 읽기 전용(변이 시험은 scratchpad 사본). 이 파일은 메인 세션이 감사 보고를 옮겨 적은 것이다.

## 결론
- 봉인 가부: **수정 후 봉인**(재설계 불필요). 현 바이트는 NO-GO — BLOCKER 1건이 회수 0 세계에서 라벨을 "접음" 대신 "판정 불가"로 만든다.
- 아래 수정 반영 시 예상 GO-with-caveats(caveat ≤5). 원래 시험 181개 통과(skip 1)는 위 문제를 잡지 못했다.

## BLOCKER
**B1. SGLang 회수 카운터는 첫 회수 전까지 /metrics에 값 줄이 없다 → 하네스가 "카운터 부재 = run 무효"로 처리.**
SGLang: `observability/metrics_collector.py:295-310`(labelnames Counter), `.labels()` 최초 호출은 `increment_retracted_reqs`(`:885-890`), 호출 조건 `scheduler.py:2599` `len(retracted_reqs) > 0`. 하네스: `pf_analyze.py:196`(m0·m1 모두 있어야 have_m), `:239-240`(없으면 무효), `pf_rules.py:141`(유효 <4 → 판정 불가). 실제 함수 재현: 0.6·0.9 모두 유효 run 0/4 → 판정 불가. 셀 순서에 따른 선택 편향도 생김. 가짜 엔진(`preempt_synth.py:81-83`)이 0 카운터를 늘 내보내고 `test_preempt_runner.py:224-225`가 이를 정답으로 고정.
수정: /metrics 수집 성공 + 상시 지표(`sglang:num_running_reqs` 또는 `prompt_tokens_total`) 존재 시 회수 카운터 부재 = 0, 같은 창 로그 `#retracted_reqs: N≥1` 줄 0건과 교차 확인(불일치면 무효). 가짜 엔진은 첫 회수 전 카운터 미노출로, "회수 0 → 접음" 끝단 시험 추가.

## MAJOR
- **M1** 회수 뒤 재입장 전 drain abort된 요청이 분자에서 빠지고 분모에만 남음(접음 쪽 치우침). 대기열 abort 경로(`scheduler.py:3206-3219` → `tokenizer_manager.py:2173-2213`)는 meta_info에 `total_retractions` 없음; `pf_runner.py:116-132` 마지막 값 유지, `pf_analyze.py:194,219` `or 0`, 분모 n_sent(`:281`); 계산된 `n_unobserved_retr`(`:218`)·`client_vs_metric_retractions`(`:223`)를 `valid_run`(`:236-245`)이 안 씀; `test_preempt_analyze.py:267`이 고정. 수정: 분자 상한 = client_distinct + max(0, metric_delta(requests_total) − client_events), 하한·상한 라벨이 다르면 "판정 불가(회수 관측 누락)", 분모 규약 §5에 등록.
- **M2** Job 2→3 λsat이 자유 표면(`pf_job.sh:12,34`, `pf_runner.py:580-582`). 수정: `ladder_rates()` 원소 검사 + Job 2 `LADDER_RESULT.json` status OK·sha256·Job 이름 일치 시에만 수용, `LAMBDA_SAT_GIVEN.json` 기록.
- **M3** λsat 과소 추정만 거짓 접음으로 이어짐(사다리 누적 위양성 α 0.025/0.05/0.10에서 0.14/0.26/0.47[산술, rung 6개], Job 3 노드가 더 빠를 때). 수정: 라벨 조건에 "Job 3의 1.2 λsat 셀이 같은 포화 규칙(4 run 합친 대기열 계열에 한 번 검정)으로 포화"를 추가, 아니면 "판정 불가(λsat 위치 미확인)"; Job 2·3 무부하 TTFT 차 공시.
- **M4** 셀 시작 전 flush 실패해도 run 유효(`pf_runner.py:369`; idle 아니면 400, `http_server.py:720-733`, `scheduler.py:3089`). 수정: timeout/재시도, `valid_run`에 flush.ok.
- **M5** 입장 대기에서 회수·abort 요청 누락 → p95 과소 → 주의 문장 덜 켜짐(`req_time_stats.py:590-610` 음수 queue_duration, `pf_logparse.py:28-29` 정규식이 "-" 못 읽음). 수정: 음수 허용·"회수됨" 표시, 미로그 요청 수 공시, 또는 클라이언트 TTFT 대체 등록.
- **M6** Job 1 cap 218분에 INTERVAL 128 후속 부팅 미포함. 기대 167.2분 + 후속(64k·127k만 약 78분 → 245분; 전 길이 4부팅 약 106분 → 273분). 수정: cap에 후속 반영 또는 후속 별도 Job.

## MINOR
- m1 Job 3 최악(12셀 모두 drain 300초+abort) 약 202분 > cap 198 → cap 약 210분.
- m2 "Testing retraction" 대체 규칙은 죽은 코드(Testing 줄에 늘 `#retracted_reqs` 동반, `scheduler.py:2620-2626`; 살아나면 n=0 줄 약 75%가 섞임). 사전등록 문장 삭제, "사건 0건이면 pass 무효"를 `rt_pass_analysis`에 구현.
- m3 재계산 토큰 분자는 회수 요청의 입력+출력 전부(`scheduler.py:2600-2607`) — 캐시 켬에서 상한(유지 쪽 보수적), 공시(C2).
- m4 주의 문장 추정량(run별 p95 중앙값, `pf_analyze.py:295`)을 사전등록에 등록.
- m5 사다리 NO_SATURATION(>2.79)·NO_DATA 처리를 §3에 "사용자 결정"으로 등록.
- m6 부팅 로그 context_len 부재 시 통과(`pf_runner.py:221`) → 부재도 무효 또는 서버 인자 dump로 확인.
- m7 회차별 flush 시험이 항등식(변이 "본 회차 flush 생략·ok만 기록" 생존). 가짜 엔진 flush 수신 횟수를 단언.
- m8 `pf_job.sh:2-3,37`, `pf_runner.py:2`, `pf_rules.py:2`, `pf_logparse.py:2` 문구가 rev0.2.
- m9 §7 회수는 배치에서 출력이 가장 적은 요청 하나에 반복(`schedule_batch.py:1955-1985`) → 독립 표본 적음 공시(C4).

## 대조 요약
셀·seed·창, 1%·5% 정수 비교(변이 잡힘), n≥4, 포화 규칙, §7 회차 flush(구현 맞음·시험 약함), INTERVAL 128 후속(cap 미포함), 빈도 부팅 스위치 제거(변이 잡힘), 서버 인자 금지 목록, ladder 미혼입(`pf_analyze.py:490`), 로그 문자열(v0.5.10과 일치), 메트릭 이름(일치, 부재 의미만 다름 — B1).

## 등록 caveat (수정 뒤에도 남음)
- C1 "0.6·0.9 λsat은 Job 2 사다리에서 처음 포화로 판정된 rung 기준 명목 부하이며, 판정 셀의 실제 부하 위치는 Job 3의 1.2 λsat 포화 확인으로만 뒷받침된다."
- C2 "'다시 계산한 토큰 비율'의 분자는 회수된 요청의 입력+출력 토큰 전부이며, 접두 캐시 켬에서는 실제로 다시 계산한 토큰의 상한이다."
- C3 "옮기기 ÷ 다시 계산 표는 다른 Job·다른 서버 인자(분리 모드)의 전달 시간과, 이 Job의 재입장 대기를 포함한 회수 간격을 나눈 기술값이다. 비율은 하한 쪽이며 기판 차이를 포함한다."
- C4 "회수 강제 측정의 회수는 배치에서 출력이 가장 적은 요청 하나에 반복해서 일어나므로, 부팅·회차당 독립 회수 요청은 1개 수준이다."
- C5 (M5 미수정 시만) "입장 대기는 끝까지 처리된 요청의 첫 입장 대기만 포함한다."

## 다음
B1·M1–M6 반영(m2·m5·m7 동반) → r2는 diff만 → 死因 남으면 사용자 결정 → 봉인.
