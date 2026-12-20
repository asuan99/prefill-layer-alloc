# G6 하네스 감사 r1 (최대 2회 중 1회) — 2026-12-20

대상 커밋 `86da4042`(봉인 전, GPU 실행 없음). 감사자 claims-auditor(read-only). 새 추정량 0.
판정: **GO-with-repairs** (BLOCKER 0, MAJOR 3, MINOR 5). 수리는 봉인 전, r2는 수리 1–8 diff만.

## 확인(지적 없음)
시험 g6 35 OK, cg+q7r 184 OK · CG 34/34, Q7R 42/42 (SV_HARNESS_SHA256은 G5 엔진 변경으로 preempt_pb.py 불일치 — G6는 cg_spec.EXPECT_PB_SHA256로 고정하므로 무관, 정보) · PREREG diff 정확히 1줄 · arm env F0={} / N3 PB1·MAX_PARKED0·ITER_SYNC0 / FN = C2 GATE1·COST1·ITER_SYNC0 / FP1 = AB_OFF PB1·GATE1·COST1·MAX_PARKED1·ITER_SYNC0(cg_spec.py:124,131,137,144), 전 arm 같은 argv(G5의 --decode-log-interval 1은 모두 빠짐) · 창·seed·k=4/12/20/28 hash 재계산 시험 · Williams 위치·인접 짝 각 2회, FN/FP1 먼저 4/4 · t 분위 df 5–7 scipy 일치, df = 유효 round − 1, NO_COMPARISON <6 등록됨(7-1), 3분·headline 같은 97.5% 구간(g6_analyze.py:373-380) · caveat A-1–A-5 원문, 재개 꼬리 미측정 명시, GPU UUID Job·칸별 · resume 없음(g6_runner.py:126), rc 게이트 정상 · 봉인 목록 43파일 = 새 인터프리터 로드 모듈 전부(지연 import는 numpy뿐) · 모드 검사 dispatch는 try/finally로 넣고 빼며 G5 검사 가리지 않음 · 변이 시험은 실제 classify_round · "둘 다" = joint_strict(TTFT ≤ T_i ∧ 완료 ∧ 토큰 i ≤ 첫 토큰 + i·69.03 ms) = 등록 정의, 이전 서빙 4144요청에서 chunk당 토큰 >1 없음 · decode step 비 기술값 타당 · 시간 추정 코드 62.8 min/Job(4×13.7 + 8; 빌더 54.8은 setup 8분 누락) = PREREG 1.1 h·8.5 h와 일치.

## 지적
1. **MAJOR 사본 중복 규칙 ≠ 등록된 인프라 손실**(g6_analyze.py:453-472). 실패: VESSL 선점 SIGTERM에도 runner가 RUN_DONE(status TERMINATED)을 써서(g6_runner.py:147-158) 정상 재실행과 함께 REFUSED → 데이터 뒤 규칙 변경 필요; RUN_DONE 없는 사본은 열어 보지 않고 버려 FN/FP1 창 결함이 재실행 뒤로 숨음. 수리: RUN_DONE 없음 또는 TERMINATED만 인프라 손실, 다른 사본 정확히 1개 요구, 버린 사본마다 arm_findings 실행해 판정 arm이 창을 시작했고 창 결함이 있으면 결함 round로 승계, 모든 사본 상태 G6_RESULT 기록, 영구 손실 index를 무효 round로 세는 최종 결정 옵션(없으면 missing이 7 유효 round 판정을 영구 차단).
2. **MAJOR raw별 하네스 출처 미검사**(load_job :107-134). harness_seal_sha256.txt·엔진 digest match=True·preempt_pb_sha256.txt·plan_sha/server_argv를 읽지 않음(sv_analyze.py:732,749는 검사). 실패: Job 사이 재봉인·다른 커밋 제출이 경고 없이 섞임. 수리: seal sha 없음·Job 간 불일치·커밋된 G6_HARNESS_SHA256과 불일치, digest ≠ match=True, pb sha ≠ EXPECT_PB_SHA256, plan_sha ≠ 등록 make_plan(j) → 무효(또는 REFUSE), 각 변이 시험.
3. **MAJOR "[하네스 구현]" 줄은 구현이 아니라 등록 추가**(라벨 규칙 TTFT_* 3분·가드레일 구간 방법). 데이터 전이라 허용, 봉인 노트에 "등록 추가"로. 분위 정의(vals[int(0.025R)], vals[min(R−1, int(0.975R))])·seed 유도(random.Random("20261220:S"/"XL")) 빠짐 — 판정 규칙 형식 §2 요구. bootstrap은 8창을 고정 층으로 취급해 "ALL"의 round t보다 좁음 → round t로 바꾸면 S/XL이 UNRESOLVED 쪽으로만 움직이고 주 행 불변(死因 아님); 추정량이 다름을 줄에 명시.
4. MINOR sv_replay와 wall_ref_replay 사이 예외 → round 무효(g6_runner.py:68-74; started=:169). 그 구간 호출은 자체 예외 처리라 하네스 버그만 도달, 엔진 결함의 조용한 무효 경로는 못 찾음. 수리: sv_replay 전 replay_entered=True, 반환 직후 wall_ref, "들어갔는데 wall_ref 없음"은 창 결함. 역방향: 창 시작 뒤 클라이언트 runner_error를 FAULT로 셈(:206) — PREREG 서버 쪽 결함 목록보다 엄격, 구현 줄에 공시.
5. MINOR 재생 전이가 16창 합친 재생값 사용(g6_spec.py:121; :535-541) vs PREREG §8 "같은 창의 재생 값" — PREREG 자기모순, "전이 깨짐"(±5 pp) 플래그가 어느 쪽인지에 달림. 수리: 봉인 전 CPU로 G6 8창 재생값 등록 또는 16창 합산을 PREREG에 명시.
6. MINOR 기술 arm 무효/제외 불일치(:258-268): F0/N3 trace·모드 불일치는 round 무효, flush 실패는 그 arm만 제외(선례 sv_analyze :203 동일) — 구현 줄 하나로 명시.
7. MINOR clk.csv를 UTC로 읽는데 nvidia-smi는 컨테이너 시간대(g6_job.sh:75; :315-342) → 호출에 TZ=UTC.
8. MINOR 최대 chunk 증가 >1인 요청 수 계수(chunks_ms[i][1]) 추가 — G6 자료에서 chunk = 토큰 가정 확인.

caveat 상한: A-1–A-5로 이미 5개. 수리로 "인용 금지" caveat 문장을 늘리지 말 것 — 공시는 기술 주석·구현 줄로.
반전 시험: S/XL 구간 방식 → 주 라벨 불변 · F0/N3 무효/제외 → 유효 round 수만 줄 수 있음 · 재생 기준 16/8창 → 플래그만 · 사본 규칙 → REFUSED 또는 결함 숨김, 라벨 반전은 아님.
