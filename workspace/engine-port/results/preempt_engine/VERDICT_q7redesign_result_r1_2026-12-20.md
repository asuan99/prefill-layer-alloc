# Q7 재설계 결과 감사 r1 (상한 2회 중 1회) — 2026-12-20

투자 관문 · 서빙 이득 인용 금지. 대상: Job `pdmux-preempt-engine-276ec34-20261220095000`, PREREG `PREREG_Q7_REDESIGN_rev1_2026-12-20.html`(봉인 `d86b4814`), 결과 `q7r_runs/pdmux-preempt-engine-276ec34-20261220095000/analysis/Q7R_RESULT.json`. 감사자 claims-auditor(read-only). 새 추정량 0.

## 판정
| 라벨 | 결과 | 감사 |
|---|---|---|
| c1c_fl (FP1) | PASS | CONFIRMED (범위는 아래 문구) |
| c2a_fl (FN) | PASS | CONFIRMED |
| Q7 전체 (R4: G5 C1b·C3_vs_C4·R + 위 둘) | PASS | CONFIRMED |
| Q9 | PASS | CONFIRMED (별도 라벨; R14는 C1만 판정, C2 판정 불가 공시) |
| §8-4 | Q7 조건 해제 | CONFIRMED |

## 근거
- 재현: 분석기 재실행 출력이 회수본과 바이트 동일. raw SHA256SUMS 46 OK, raw.tar.gz sha 614ce236… 일치, seal_check problems [], Q7R_HARNESS_SHA256 42 OK, 봉인 다이제스트 029e5d7a… 일치. `git diff d86b4814 276ec34f` = 트랙 파일 한 줄. 엔진 다이제스트 일치, preempt_pb 90d06dad, 두 boot mode_ok.
- 규칙 이탈 없음: R1 18 trial 전부 problems 비운 채 모순 0 · R2 V0 3/3 → 선택 V0 · R3 단일 `combine` · R5 판정 불가 0. FS 36건 기한 override 30.0, FL override 없음.
- 공허한 PASS 아님(원자료 전수): 18 trial 모두 prefill new-token 합 = L_FL+4096(빠진 prefill 없음); chunk None gate-on 창마다 Decode batch 줄 존재(C1 508/508, C2 573/573), 창 안 prefill 줄 0(FN V0의 1줄은 hold_new 허용). 창 끝 여유 최소 0.8 ms — 넘어가면 거짓 FAIL 방향. FP1 C1 boot 정지 36건 전부 (FL, decode), urgent 0, FS 4개는 정지 동안 대기 후 FL 마지막 덩어리와 한 배치 입장. FN(v1-0) FL 송신 뒤 gate-on 58반복(B 5.48 < θ_g 6.05), 문 꺼진 직후 FL 첫 덩어리 시작 — 실제로 기다리던 FL을 막음.
- 스로틀: SW power cap 0x4 1108/3951 샘플, trial 구간 약 53%; prefill 처리량 trial 안 7960→7357 tok/s(기술값). 라벨은 기록-행동 논리 일치라 영향 경로 없음, 실현 횟수만 기판 기술값. R4는 다른 Job(G5) 라벨과 등록된 결합 — 크기 비교 아님, 같은 Job 아님은 공시.

## 쓸 수 있는 문구
"닫힌 배치(decoder 4개, FL 1개, FS 4×1024 기한 30 s), A100 1장에서 식이 켠 기한문 기록 1,079개(FP1 실현 36, FN 실현 565)와 서버 행동 사이에 모순이 0이다. FP1은 gate-on·can_pause·자리 빔인 모든 반복에서 FL을 덩어리 경계에서 정지시켰고, FN은 FL이 기다리는 gate-on 반복에서 새 입장을 하나도 내지 않았다. 실현 반복 V0/V1/V2는 FP1 2/4/6, FN 18–19/58/112로 [유도] 예보 범위 안이다." + 등록 caveat C1–C4 승계 + 기판 공시("단일 VESSL 노드, 클럭 고정 불가, SW power cap 0x4가 trial 구간 약 절반. 실현 횟수는 이 기판의 기술값").

## 쓰면 안 되는 문장
1. 기한문·경계 정지가 서빙 부하에서 맞게 켜진다 / FN·FP1의 서빙 이득이나 부호.
2. FP1이 FN보다 낫다(못하다) — FP1−FN 비교는 이 Job에 없음.
3. 예보 v2가 검증됐다 / 정지·재개 꼬리 비용이 예보와 같다.
4. hold_new 분기가 확인됐다(FN V0 trial당 1회, 기술값, C2 동기화 없음).
5. decode_park_refused 분기·urgent 대 gate 경쟁이 확인됐다(C2·C4).
6. C2(FN) boot의 R14가 검증됐다(ITER_SYNC 0, 판정 불가).
7. G6를 제출할 수 있다 / G6 주 짝이 확정됐다.
8. power cap·단일 노드는 영향이 없다.

## 결과와 G6 PREREG 필수 항목(차단 아님)
§8-4가 요구하는 Q6·Q7·Q8·Q9 모두 PASS → 차단 해제. G6 PREREG에 남는 것: (i) 동기화 없는 재개 꼬리 측정(FP1, ITER_SYNC 0, 노드 n≥4, r_sim>1.10 비율 문턱) 포함 또는 미측정 위험 명시 · (ii) Q10 FP1_ABOVE 뜻은 PLAUSIBLE(꼬리 ≲1.1×일 때만) · (iii) §8-3 Q11 F_IMPRECISE·Q12 UNRESOLVED — 기준선 재생 재등록·기준선 arm 사용자 결정 · (iv) 설계 감사 C5: FP1−FN이 처치 셋을 함께 바꿈. 이 결과의 다음 감사가 마지막(2회째).
