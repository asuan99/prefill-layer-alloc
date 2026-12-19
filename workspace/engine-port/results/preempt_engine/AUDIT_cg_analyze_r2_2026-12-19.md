# 분석기 감사 r2 (2회 중 마지막) — cg_analyze · cg_q10_replay, diff 18361b2a..b89ed76f, 2026-12-19, claims-auditor (메인 세션이 옮겨 적음)
새 라벨 추정량 없음. CPU, PYTHONDONTWRITEBYTECODE=1. 시험 139(88 + 51) OK, scratch 변이 15 전부 사살(r2mut/mut.py, r2_mods.py).

## 종합: GO-with-caveats — 死因 0. 봉인 전 필수 2건(N-1, N-2, 기계적) 수리 뒤 봉인 가능. 3회차 없음 — 메인 세션이 시험으로 확인.
caveat 누적: C_closed 4, R_Q10 5(상한), M 3, L 1. 이번 감사가 추가하는 인용 금지 문장 없음.

## 수리 확인
B-1 불완전(→ N-1·N-2): ps_run.window()가 함수 안에서 늦게 import하는 ps_windows.py가 봉인 밖, 봉인 시험은 import 시점 sys.modules·builtins.open만 봄. 분석기·재생 sha 기록 확인. M-1 확인. M-2 R14 확인(정상 엔진 거짓 FAIL 경로 없음; (a) 위반 ⊆ (b) 위반이라 (a)는 독립 힘 없음 → N-5). M-4 확인. M-6 확인(raw_inputs_sha256 대조 없음 → N-2). U1 확인(K=1 엔진에서는 이벤트 유실·순서 결함일 때만 FAIL → N-6). U2–U6 확인. r1 MINOR 확인.

## 작성자 선택 (1)–(8)
(1) c1a S1 제외 허용 + 등록 문장 (2) FAIL 우선 허용 (3) c1c decoder 제외 허용 (4) R14에 M0 허용 (5) output_ids 일부만 오면 거짓 PASS 가능 → N-3 (6) 시험 세계 D2 허용 (7) min(B, 2000) 허용 (8a) R 0칸 Q7-R PASS는 공허 → N-4(MINOR, §8-4 불변) (8b) idle.json 미대조 결함 → N-2(등록값 HARNESS_DIGEST_PREEMPT_SIM.txt "raw" 16c8797e…d042d041 / 843b2540…4f776fd9, 현재 파일과 일치).

## 새 지적
N-1(봉인 차단): CG_SEAL_FILES에 results/preempt_sim/ps_windows.py, 봉인 시험이 run_arm 실행 뒤 sys.modules 수집(분석기도 analyze 1회 뒤), PREREG 문장 정정, 고친 시험이 현재 목록에서 실패해야 함.
N-2(봉인 차단): Q10 병합 거부에 raw_inputs_sha256 == 등록값(None도 거부), 변이 시험.
N-3(MINOR, 권고): C3 대 C4 (i)·Q12에서 len(out_ids) ≠ n_tokens면 출력 미비교.
N-4(MINOR): R boot 0개 또는 R park 0이면 Q7-R INCONCLUSIVE(NOT_REALIZED), R park 수 출력.
N-5(공시): R14 (a) ⊆ (b); (a) 전제 실현 반복 수 출력; "1토큰 이상 진행"은 comp 소속만, extend > 0 미검사.
N-6(공시): U1 문단에 "K=1 코드는 정지 자리 하나를 구조적으로 강제하므로(can_park, _resumed), 동시 정지 PASS는 이벤트 열이 그 구조와 모순되지 않았다는 확인이며 K>1 안전의 증거가 아니다."(인용 금지로 올리지 않음).

## 봉인 전 필수·절차
1 N-1·N-2 수리 + PREREG 정정(N-3–N-5 권고), 되돌린 상태에서 시험 실패 확인 2 placeholder: CONFIG_SHA256, R 14창 WINDOW_HASH·WINDOW_N(preflight --print-registry), EXPECT_PB_SHA256 90d06dad 확인됨, seal_problems() == [] 3 PREREG glob에 정확히 하나(DRAFT 사본 정리) 4 CG_HARNESS_SHA256 = CG_SEAL_FILES(+ ps_windows, N-2를 파일로 하면 digest 파일) + 봉인 PREREG, engine-port 상대 경로, placeholder 채운 뒤; 자기 자신·idle.json·trace 제외 5 최종 바이트에서 시험 전체 뒤 장부 1회(하네스 r1/r2 변이 + 분석기 59 + 56 + N-1/N-2/N-3), 이후 바이트 변경 시 재봉인·재장부 6 분석 뒤 CG_RESULT analyzer_sha256·q10_replay_sha256을 봉인 줄과 대조(자동화 권장) 7 결과 문서 승계 인용 금지: C_closed 4, R_Q10 5, M 3, L 1.
