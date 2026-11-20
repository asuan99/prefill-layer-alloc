# CONSENSUS — engine-port PD-mux 연구의 합의점 (2026-10-19부터 정본 위계 2순위 · claim 등급 정본은 맨 끝 §6)

> **현재 전체 정본:** [`../PROJECT_STATUS.md`](../PROJECT_STATUS.md).
> 이 문서는 dual-worker/R2 이전까지 확정된 phase separation, layer-granular
> negative result, entanglement, single-worker dynamic 결과의 정본으로 유지한다.

최종 갱신: 2026-10-13 rev95 **(doc-steward — N2(3-a) Job-EA `pdmux-n2-static-grid-7e09cc3-20261013022149` 재집계·결과 감사 반영[死因 0·등록 라벨 반전 0·기계적 `CONFIRMED(scoped)`; ρ 크기는 '동거 + 전력 한도 클럭 하락' 합성값, 전력 무관 간섭 크기 `NOT-YET-SUPPORTED`], 규칙 봉인 rev18 `5ea2a60`[digest `56473d6f…`]·하네스 봉인 PROFILE+EA `7e09cc3`[`9257845f…`]; 새 성능·정책 판정 0건·게이트 #6·HE0·Claim D/E 불변; §1 행 38 신설[성분 측정 결과 — 정책 판정 아님 명시], §3 항목293–295 신설[게이트 #268–270·교훈 281–283과 짝, 세 번호는 서로 다른 축; 판정서 교훈 4는 게이트 #113 재확인], §5 항목23 신설·항목22는 HISTORICAL)**. 직전: 2026-10-12 rev94 **(doc-steward — N2(3-a) 규칙 봉인 갱신 `5e29990`[digest `fc9e6404…`]·Job-PROFILE 하네스 재봉인 `a5de2d6`[`97334df9…`]·두 번째 Job 완주 exit 0 + 회수 sha256 OK 결과 감사 대기 상태 반영; 새 성능 판정 0건·게이트 #6·HE0·Claim D/E 불변; §3 항목292 신설[게이트 #267·교훈 280과 짝, 세 번호는 서로 다른 축], 교훈 270 재확인 追記, §5 항목22 신설·항목21의 rev92 서술은 HISTORICAL; §1에 N2 판정 행 없음)**. 직전: 2026-10-11 rev93 **(doc-steward, 2차 — AMD 병행 트랙 제안 설계 논의 등재: §3 항목290–291·§4 표 행; 새 성능 판정 0건·Claim/게이트 #6/HE0/§1-3/§1-4 불변)**. 직전: 2026-10-11 rev92 **(doc-steward — N2(3-a) 규칙 봉인 `fcc0b9e`·Job-PROFILE 하네스 `1037655`(미봉인)·rev17 진행 중 상태 반영; 새 성능 판정 0건·게이트 #6·HE0·Claim D/E 불변)**: §3 항목289 신설(게이트 #264와 짝), §5 항목21 갱신. 직전: 2026-10-08 rev91 **(doc-steward — N3 shape B 4회차(rev7) 완주·결과 감사 반영[Job `pdmux-n3-capacity-93c3cca-20261007064124`, 48/48 boot, 死因 0, 라벨 3개 기계적 `CONFIRMED`, `OBSERVER_FAIL`, 3회차와 다른 GPU·재현 아님] + N2(3-a) draft rev8 상태 등재; 새 성능 판정 0건·게이트 #6(부분 측정, 미닫힘)·HE0·Claim D/E 등급 불변)**: §1 신규 행 37(허용 문안 문자 그대로 + 금지 18항목 + N3VR-12…20), §3 항목286–288(신규 교훈 3건, 게이트 #262–263과 짝), §5 항목20 갱신·항목21 신설. 직전: 2026-10-07 rev90 **(doc-steward — §3 항목265 doc_facts 구조 수리 (i) 해소 등재[사용자 승인 "C 진행", 앵커 `27bbae7`=155]; 새 성능 판정 0건·Claim 등급·게이트 #6·HE0 불변; §5 항목18 ⑥ E2 r2 결과 문서 배너 완료 재확인)** 직전: 2026-10-06 rev89 **(doc-steward, 2차 — N3 shape B 3회차(rev6) 완주·결과 감사 반영, VESSL 컨테이너 3.838 h·새 성능 판정 0건·게이트 #6 불변(부분 측정, 미닫힘)·λ0R-8(iii)·HE0·Claim 등급 불변)**: Job `pdmux-n3-capacity-38ed3f4-20261006092813`(43/48 boot, 死因 0, 라벨 기계적 `CONFIRMED` — k=3 `CAPACITY_BRACKETED_3` [0.15, 0.22), k=5/10 `UNRESOLVED_N_BELOW_4`)의 결과 감사(`workspace/engine-port/results/n3_capacity/VERDICT_result_n3_B_r3_2026-10-06.md`)를 §1 신규 행 36(허용 문안 문자 그대로 + 금지 문안 17항목 + N3VR-1…11), §3 항목284–285(신규 교훈 2건), §5 항목20(열린 결정 4건)으로 등재했다. 상세 `PROJECT_STATUS.md` 최상단 (a′)·"다음 실험 gate" #19.

이전: 2026-10-06 rev88 (1차) **(doc-steward — E2 sticky 대조 VESSL 재실행 r2 결과 감사 반영 + N3 shape B 2회 제출 상태 등재, VESSL GPU 지출(E2 r2 컨테이너 1.953 h·N3 두 Job 0.016 h/0.139 h)·새 성능 판정 0건·게이트 #6·λ0R-8(iii)·HE0·Claim 등급 전부 불변)**: Job `pdmux-e2-sticky-vessl-22c8c64-20261006020317`이 20/20 boot로 완주했고 결과 감사(`workspace/engine-port/results/r2_eval/e2_sticky_vessl/VERDICT_result_e2_vessl_r2_2026-10-06.md`)는 死因 0·라벨 기계적 `CONFIRMED`다. §1 신규 행 35와 §5 열린 항목 18에 허용 문안을 문자 그대로 옮겼다. N3는 §5 열린 항목 19(rev6 사용자 결정 대기). 상세 `PROJECT_STATUS.md` 최상단 배너(2026-10-06)·"다음 실험 gate" #19.

이전: 2026-10-04 rev87 **(doc-steward, 2차 세션 —
N4(D-SEM) 종결 등재 + TTFT SLO 방법론 A′ 채택, GPU 0·새 성능
판정 0건·게이트 #6·λ0R-8(iii)·HE0·Claim 등급 전부 불변)**: N4가
anchor §8의 "3-b"를 "target D44 분할 arm의 처리율 포화 λ\*"로
한정하고 SLO 용량·정상성을 N3로 재배정, 16k–64k를 미측정 열린
항목으로 등재했다(§5 열린 항목 17 신설). λ0R-8(iii) 문구가
충분조건처럼 읽히던 곳(§4 living-doc 표 위 행)을 정정했다.
`reports/slo_definition_rationale_2026-10-04.md`의 TTFT SLO
원안은 claims-auditor 감사(`reports/AUDIT_slo_method_2026-10-04.md`)
에서 수정판 A′로 확정(사용자 승인)됐다 — TTFT 임계값 T는
처치가 아니라 판독 눈금, 결정점 k∈{3,5,10}+연속 곡선, ITL 50 ms
는 정책 arm 고정·static arm만 사다리 재채점. `longcontext_
trace_plan.md` §4.3 처방을 A′로 재배정(P-7). 상세
`handoff-report/VERDICT_n4_dsem_rules_2026-10-04.md`,
`reports/AUDIT_slo_method_2026-10-04.md`,
`reports/paper/EXPERIMENT_ROADMAP.md` 최상단 배너(2026-10-04
2차).

이전: 2026-10-04 rev86 **(doc-steward — λ0 VESSL 재앵커
결과 감사 반영 + VESSL 실행 기반 완성(B0–B5 PASS) + E-1 cap
대조 VESSL 사전등록 rev1 등재, VESSL GPU 지출(λ0 Job 컨테이너
1.894 h + B0/B5 소규모 프로브)·새 성능 판정 0건·게이트 #6·
λ0R-8(iii)·HE0·Claim 등급 전부 불변)**: Job
`pdmux-lambda0-vessl-1d47d3e-20261004084945`(VESSL
A100-SXM4-80GB 1장 `GPU-3be4c7da…`, host `job-mhhyqwkzwyir-6b2ll`,
2026-10-04, container 1.894 h)가 KISTI job 908623의 rev5 판정
경로를 바이트 동일하게 재실행했다. claims-auditor 결과 감사
(`workspace/engine-port/results/r2_eval/lambda0_vessl/
VERDICT_result_lambda0_vessl_2026-10-04.md`, 死因 0)의 §6 정본
반영 문장을 문자 그대로 옮긴다:

> λ0 VESSL 재앵커(Job `pdmux-lambda0-vessl-1d47d3e-20261004084945`,
> VESSL A100-SXM4-80GB 1장 `GPU-3be4c7da…`, host
> `job-mhhyqwkzwyir-6b2ll`, 2026-10-04, container 1.894 h)는 rev5
> 판정 경로를 바이트 동일하게 재실행해 두 shape 모두
> `KNEE_BRACKETED` + `SEED_REPEAT_HOLDS`를 냈다. 등록 §4-4 규칙상
> 이 Job의 λ\*는 KISTI job 908623의 λ\*와 **구별되지 않는다**(|Δ|
> A 1.95%, B 0.97% < 3%; 범위 비중첩 조건만 참). 이는 두 Job이
> 실행된 그대로의 값에 대한 서술이다. "VESSL과 KISTI의 용량이
> 같다", "KISTI의 λ\*·격자·HE0·정책 순위·caveat 수치를 VESSL에
> 이식할 수 있다"는 쓰지 않는다. 성능 판정 0건. 게이트 #6,
> λ0R-8(iii), HE0, Claim 등급은 불변이다.

인용 가능한 λ\* 값·산포 문장(LV-6)·인용 금지 caveat(LVR-1…4)는
§6 허용형 문자 그대로(`PROJECT_STATUS.md` 최상단 배너(2026-10-04)
참조). 규칙층 감사(`VERDICT_lambda0_vessl_rules_2026-10-04.md`,
LV-1…14)도 `GO-with-caveats`로 선행했다. 병행해서 (i) VESSL
실행 기반이 완성됐다(`handoff-report/vessl_operating_model_
2026-10-02.md` §9–§11, B0–B5 전부 PASS — 배관 사실, 기판 동등성
판정 아님) (ii) **E-1 cap 대조 VESSL 사전등록 rev1**
(`workspace/engine-port/results/e1_cap_vessl/`)이 규칙층
`GO-with-caveats`(死因 0, caveat E1C-1…9)로 등재됐으나 **미실행**
— 블록 1 제출 전 사용자 결정 3건 동결 필요(블록 수 6/4·D arm
포함 여부·`BOOT_S`/`RUN_NEED_S` 追記, E1C-9). ★**E1C-1**: 어느
라벨이 나와도 KISTI HE0의 후보 (7) 판정은 바뀌지 않는다. §4
living-doc 표에 신규 행 3건, §5 열린 항목 16 신설. 상세
`workspace/engine-port/results/r2_eval/lambda0_vessl/`,
`workspace/engine-port/results/e1_cap_vessl/`,
`handoff-report/vessl_operating_model_2026-10-02.md` §9–§11.

이전: 2026-10-02 rev85 **(doc-steward — claims-auditor
FOLLOWUP 결과 감사 반영, GPU 0·새 성능 판정 0건·HE0 등급·부호·
정책 순위 전부 불변)**: rev84가 "C-1/귀속 감사 대기"로 보류했던
D-8(§1-10)·§1-11(+§2-1·§2-3)을 FOLLOWUP 결과 감사
(`AUDIT_FOLLOWUP_VERDICT_2026-10-02.md`, `MIXED`)로 이번 rev에서
반영한다. **핵심 4건**: (i) **856964 no-gate 붕괴** — "컨트롤러
전환이 촉발했다"는 귀속은 **REFUTED**(정지 6회 중 전환이 앞선
경우 0회, 정지 시점 컨트롤러는 전부 anchor d24). 대신 "서버
전체 정지(비컨트롤러, 호스트/job별 I/O 미확정)가 촉발 —
REAL(scoped, n=1)"로 교체, 반사실 분석으로 정지 후 초과 실패
78건 중 **~76건이 순수 backlog로 설명**돼 FOLLOWUP 자신의
서술("59%만 귀속·41% 분리불가")보다 **더 강하게** 성립한다.
"클라이언트 아티팩트"(`SYNTHESIS_2026-10-01.md` §2-4) 기울임도
**REFUTED**. "게이트=견고성(0/9 대 1/4)"·"16배 타이트"(해석으로서)는
**`NOT-YET-SUPPORTED`** — gate 9런이 이런 서버 정지류를 한 번도
겪지 않아 이 캠페인은 게이트의 견고성 효과를 시험하지 못했다.
(ii) **§1-10 D-8** — "1회 이동 후 113회 전부 거부 ⇒ d34 영구
고정"·"bind+GATE ≈ d34-static − 0.039(정착 비용)"은 원시
SLO-BIND/FEAS 줄 전수 재확인으로 **인용 금지**(113회는 어느
런에서도 재현되지 않음, d34 "영구 고정"은 9런 중 2런뿐). C-1
자리분해는 셋으로 분리된다 — "앉은 자리만으로 설명"
`PLAUSIBLE(조건부)`(귀무 채택형, 허용 폭이 사후 제외집합에 따라
0.058–0.143 req/s로 2.5배 변동) · "고유 페널티(R<−2SD) 미검출"
`CONFIRMED(scoped)` · "고유 페널티 ~1% 초과 배제"라는 **검출력
주장은 REFUTED**(0-전환 3런 vs d24 대조가 FOLLOWUP 자기 제외
규칙 아래서 부호 반전, +1.0%→−0.73%). (iii) **C-4 cap 48 구속** —
"문자 기준 과반 NOT-REAL"은 등록 기준(대기열 조건 없는 "HI
running≥46 시간비 과반")과 불일치해 **REFUTED**로 정정한다 —
정의별로 라벨이 뒤집힌다(cap occupancy≥46 과반 0.516[0.47–0.57],
엄격 정의 =48∧queue 비과반 0.42) ⇒ C-4는 후보(7)에 라벨을 못
매긴다(E-1만 가름, 엄격 정의를 등록 상수로 승격하지 않음).
(iv) **self-test**는 부분 항등식이다 — 6건 중 실제 함수를 호출하는
것은 3건뿐이고 핵심 함수(`c1`·`running_and_queue`·`c4_run`·
`stall_events`·`index_paired_attribution`·`zero_transition_contrast`)는
전부 미시험 — **"무변이 4 PASS/변이 2 KILLED"를 검증 근거로
인용 금지**. (v) **동거율(co-residency rate) 정의 확정(사용자
직접 지시)**: "동거율"=**(a) prefill in-flight 구간 ∩ decode-active
벽시간**. "(b) 분할 하에서 실행된 decode 시간"은 별개 양("분할 하
decode 시간비")으로 부른다. §1-4의 HI 시간가중 동거율 31/39/57%는
정의 (a)의 추정값이나, result-analyst 재구성 self-test v2(합성
16 시나리오 중 11개 실패, 상향 편향 +1.4~+6.1pp)로 재구성 자체가
미검증이고, 독립 추정량(decode 감속 기반)은 구조상 (b)에 가까운
양을 재 (a)를 좁히지 못한다(`INCONCLUSIVE`). (a)의 폭을 좁히는
길은 per-iteration telemetry 재실행뿐(GPU, 사용자 결정 대기). 상세
`CORESIDENCY_2026-10-02.md`(claims-auditor 결과 감사 전, 이 정의
결정만 사용자가 직접 확정). **바뀌지 않는 것**: d44가 최적이고
동적(HE0)이 best-static을 못 넘는다는 부호·Claim D/E 등급·정책
순위·layer-type 死 전부 **불변**(재도출 없음). 적용: §1-4(co-residency
정의 추기)·§1-10·§1-11 본문 교정(원문은 취소선 보존 + 인용 금지
명시, 삭제 아님) + §2 "철회·불확실" 표 항목1·항목3(§2-1·§2-3)
동반 정정. §1-17(tight-SLO 게이트 증거, 860xxx)은 범위 밖 —
건드리지 않음. 상세 `workspace/engine-port/
results/he0_contamination_2026-10-01/AUDIT_FOLLOWUP_VERDICT_2026-10-02.md`.

이전: 2026-10-02 rev84 **(doc-steward — 사용자 승인 "B
진행": HE0 범위 축소 문구 반영, GPU 0·새 성능 판정 0건·HE0
등급·부호·정책 순위 전부 불변)**: rev83이 "열린 긴장"으로만
등재했던 HE0 오염 감사(`AUDIT_LOGIC_VERDICT_2026-10-01.md` D-1…
D-8)를 §1-4/§1-6/§1-7/§1-10/§1-11/§1-13/§1-17/§1-20 본문에
**실제 반영**했다(지난 rev의 "포인터만"에서 전진). ★★병행
claims-auditor 결과감사(`AUDIT_RESULT_VERDICT_2026-10-02.md`,
`MIXED`)가 정량 재집계의 핵심 해석 1건을 **REFUTED**로
정정했다 — "legacy −2.7% < 3% 게이트 ⇒ headline 자격 없음"은
**도착률에 묶인 LO phase 희석값**을 쓴 것이었고, 처치가
실제로 작용하는 HI phase에서 cliff 밖 술어(legacy·ITL≥65ms)로는
**−6.8~−6.9%**(unpaired 95% CI 약 [−8,−5.5]%)다 — "3% 게이트
미만"이라는 표현은 **쓰지 않는다**. 반면 "정본 술어(ITL p95
60ms) −19.9%/−49.8%는 ITL p95 55–62ms 절벽 증폭(65ms 재채점
시 −2.8%/−6.9%)"과 "부호는 CONFIRMED(scoped)"는 결과감사가
**CONFIRMED**했다. **적용한 것(이번 rev)**: D-1(§1-7, positioning
재서술 + 위 정정된 효과크기)·D-2(§1-7 헤더·§1-17 두 행·"실전
권고", SLO 점 한정)·D-3(§1-4, cap48 backlog는 정합이지 증거
아님으로 하향)·D-4(§1-20, "디바이스간 headroom" 인용금지)·
D-5(§1-6·§1-13, LO 무관심은 goodput 함수 조건부)·D-7("decode-
heavy" 라벨 캐비어트). **보류한 것(이번 rev 미반영 — 사용자
지시)**: D-8(§1-10 "d34 영구 고정" 재서술, C-1 자리분해 잔차가
claims-auditor 결과감사에서 "bind+GATE 주 성분에 불성립"으로
추가 지적돼 더 미확정) · §1-11(856964 no-gate 붕괴 귀속, 결과
감사가 "클라이언트 아티팩트" 기울임을 과장으로 판정해 중립
유지) — 둘 다 "C-1/귀속 감사 대기" 보류 표시만 추가, **결과
감사 전**인 result-analyst 후속(`FOLLOWUP_2026-10-02.md`: C-1 =
bind+GATE positioning REAL(scoped)·고유 페널티 NOT-REAL / 856964
= 서버측 비컨트롤러 정지 촉발 REAL(scoped,n=1)·컨트롤러 귀속
NOT-REAL·클라이언트 아티팩트도 NOT-REAL)도 같은 자리에 포인터만
추가(claims-auditor 결과 감사 대기, 본문 미반영). **바뀌지
않는 것**: HE0(부호)·layer-type 死·정책 순위·Claim D/E 등급
전부 **불변**(재도출 없음) — 문구만 좁아졌다. 커밋은 아직
하지 않았다(사용자 지시 대기). 상세 `PROJECT_STATUS.md`
최상단 배너(2026-10-02 갱신), `workspace/engine-port/results/
he0_contamination_2026-10-01/{AUDIT_LOGIC_VERDICT_2026-10-01,
AUDIT_RESULT_VERDICT_2026-10-02,SYNTHESIS_2026-10-01}.md`.

이전: 2026-10-02 rev83 **(doc-steward — HE0 오염 감사 종합 +
부속 문서 4건 등재, GPU 0·새 성능 판정 0건·Claim 등급 변경
0건)**: 2026-09-28 저녁~2026-10-01 세션(`handoff-report/
session_handoff_2026-10-02.md`) 산출물 반영. 부속 문서 4건
(cost model 설계공간·선행 cost model 정리·정의 사각지대·핵심
동기 검토 rev2, 전부 `system_design_anchor_2026-09-30.md`의
자식 문서) §4 신설. 핵심 동기 검토 rev2 확정 범위: "코어 vs
mixer가 L≳2k에서 L^1.92/L^0.95"(스코프 필수)+조건부 per-op
교차점 ≈2.75k(백엔드 의존); "span 비용=조성×길이"는 NOT-YET-
SUPPORTED; "decode SSM은 SM 둔감"은 §1-21·C2가 반증한 명제라
사용 금지(CM-1·X-7 전제 철회). A4 분리 재구성 `NO-GO`(死因 2,
`workspace/engine-port/results/hybrid_sched_s0/
audit_a4_split_2026-10-01/VERDICT.md`)의 귀결: **단일 모델의
P_hyb vs fitted P_gen 표 발산은 재매개화 항등식(D≡0)** —
hybrid 귀속은 모델 hold-out만 성립. ★★**HE0 오염 감사 — "열린
긴장" 등재(논리 감사 `MIXED` × 정량 재집계 대조,
`workspace/engine-port/results/he0_contamination_2026-10-01/
SYNTHESIS_2026-10-01.md`)**: **부호는 견고**(오염으로 안
뒤집힘)하나 **headline은 크기·범위 과장** — legacy 효과
−2.7%(<3% 게이트) · 정본 술어 −19.9%는 ITL p95 59–61ms metric
cliff 증폭 · bind+GATE는 d44 미도달(허수아비) · TTFT 차이
95%+가 공유 대기열 · 신규 후보 running cap 48=mamba pool 48
포화 한정 가능성(E-1 대조만 가름, 미실행) · §1-7/§1-10/§1-11/
§1-17에 **포인터만** 부착(본문 문구는 이번 회차 미변경, 축소는
사용자 결정 대기), §5 열린 항목 15 신설. §3 항목18·항목9 계열에
교훈 2건 追記(새 항목 번호 미신설). **바뀌지 않는 것**:
HE0(부호)·layer-type 死·정책 순위·Claim D/E 등급 전부 **불변**
(재도출 없음). 상세 `PROJECT_STATUS.md` 최상단 배너(2026-10-02),
`handoff-report/session_handoff_2026-10-02.md`. **커밋
금지**(작업 트리 편집만, 사용자 지시 대기).
★★★**반증(rev84, 2026-10-02) — 위 "legacy 효과 −2.7%(<3% 게이트)"
해석은 claims-auditor 결과감사(`AUDIT_RESULT_VERDICT_2026-10-02.md`)로
REFUTED**: −2.7%는 도착률에 묶인 LO phase 희석값이고, 처치가
작용하는 HI phase에서 cliff 밖 술어로는 **−6.8~−6.9%**다 —
"3% 게이트 미만이라 headline 자격 없다"는 쓰지 않는다. 상세는
아래 rev84 항목.

이전: 2026-09-30 rev82 **(doc-steward — 설계 기준선(anchor)
등재, GPU 0·새 성능 판정 0건·Claim 등급 변경 0건)**:
`reports/system_design_anchor_2026-09-30.md`를 프로젝트 전체의
**설계 기준선(main anchor)**으로 고정(사용자 지시 2026-09-30) —
결과 정본이 아니라 향후 실험 카드·사전등록·엔진 수정의 좌표계,
정본 위계(`PROJECT_STATUS.md` > `reports/paper/` > 이 문서)와
충돌 없음. 요지: SM 배분형 단일-GPU PD-mux 스케줄러(Bullet/
MuxWise 계열)를 hybrid로 확장하는 일이 "자명하지 않다"는 것이
검증 대상 주장으로 재정의됐고, 첫 검증(S0 rev1, offline 결정
발산 검사)은 claims-auditor 규칙층 감사에서 **`NO-GO`**(설계
결함: K1 항등식[발산률이 계산 전 연역, `attn_ratio` 무관] · K2
대조군 G-PAUSE가 Bullet의 허수아비 — 방향 판정 아님, 死因 5·
차단 7·반증 실패 6, `workspace/engine-port/results/hybrid_sched_
s0/audit_s0_rules_2026-09-30/VERDICT.md`). 사용자 결정 2건:
①Bullet의 "future work" 예고는 인용 의무이지 novelty 감점
근거가 아니다 ②엔진 수정 비용(pause manager 신규)은 중단
사유가 아니다. 증거 사다리(순서 고정): 3-a 실측 decode
프로파일 → S0′(예측기 3판 결정 발산) → S1(pause manager) →
5-a → 5-b. §4 living-doc 표에 `system_design_anchor_2026-09-30.md`·
`ttft_measurement_definition_review_2026-09-28.md`([제안]) 행
신설, §5 열린 항목 14(MuxWise식 arm)에 S0 rev1 요지 부기, §3
항목9에 2026-09-30 재발 사례 한 줄 追記(**새 항목 번호 신설
없음**). **바뀌지 않는 것**: HE0·layer-type 死·정책 순위·Claim
D/E 등급·게이트#6/#13/#16·stake #1 전부 불변(재도출 없음).
상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-30),
`workspace/engine-port/results/hybrid_sched_s0/
DESIGN_S0_REV1_2026-09-30.md`·`engine_porter_review_2026-09-30.md`,
`reports/ttft_measurement_definition_review_2026-09-28.md`,
`handoff-report/session_handoff_2026-09-28.md` 追記 2. **커밋
금지**(작업 트리 편집만, 사용자 지시 대기).

이전: 2026-09-24 rev81 **(doc-steward — 2026-09-22 코드 근거
감사 `reports/audit/2026-09-22_scope_lineage/` I-1 정정 반영,
사용자 승인 2026-09-24, GPU 0·새 성능 판정 0건)**: 위 rev80
배너의 "이 프로젝트가 쓰는 것은 전적으로 `manual_divisions`
경로" 서술을 **55/59**(`yaml.safe_load` 전수 파싱)로 스코프
정정(아래 rev80 문단에 인라인 반영, §3 항목280 신설). §3
항목281–283 신설(sticky ON이 PART 라벨 의미를 바꿈[분해
재집계, 90.4%가 prefill-idle] · dual-worker admission 계측 vs
`FixedPolicy`에서 미발화하는 admission-limited 제어의 구별 ·
upstream pdmux 계보=MuxWise engine 층 + 선행 보고 중복[MuxWise
§3.3.1·Bullet §3.2.3] + preprint/camera-ready 판본 함정). §5
열린 항목 11 신설(Bullet §4.4 vs HE0 — claims-auditor 회부, 판정
없음). §4 living-doc 행(문서 자체 L7277 부근, `gpu_rental_checklist_
2026-09-18.md` 행)의 같은 "전적으로 manual_divisions" 문구도
동일 정정. **바뀌지 않는 것**: 로컬(sm120) 미실행 결론(실효
사유 3건 그대로) · A100 결과(자동 격자 경로도 cc8이므로 정상
동작) · HE0·layer-type 死·정책 순위·Claim D/E 등급·게이트#6·
게이트#13/#16·stake #1 전부 **불변**(재도출 없음). **영향
범위**: 이식성 함의 — 자동 격자 캠페인(P1.7 4모델·P1-opint·
`p1_gates/gate2` HOLB)을 다른 기판(major 상이)에서 재실행하면
`get_arch_constraints` 상수가 **직접 적용**된다(§1 rev80 문단의
"미발화"는 `manual_divisions` 계열[E1/S2/λ0/E2] 한정으로 좁아짐).
새 성능 판정 0건·GPU 지출 0. 상세 `PROJECT_STATUS.md` 최상단
배너(2026-09-24 정정), `handoff-report/gpu_rental_checklist_
2026-09-18.md` §0(나)·§4·§5, `handoff-report/vessl_execution_
plan_2026-09-24.md`·`vessl_cloud_setup_plan_2026-09-24.md`(VESSL은
A100 cc8이라 자동 격자 상수가 KISTI와 동일 — 실행 계획 영향
없음), `workspace/engine-port/results/r2_eval/e2_sticky_prereg/
VERDICT_e2_substrate_portability_2026-09-18.md`(라인 ~165 정정
배너). **커밋 금지**(사용자 승인 전까지 작업 트리에만 반영 —
커밋은 git-committer 소관).

이전: 2026-09-21 rev80 **(doc-steward — 2026-09-18~2026-09-21
로컬 세션 산출물 정본 반영, GPU 0·새 성능 판정 0건)**:
`handoff-report/gpu_rental_checklist_2026-09-18.md`(§0, upstream
`v0.5.10` 1차 확인 — "major 10+ `ValueError`"는 자동 격자
(`divide_sm`) 경로 한정 — ★**스코프 정정(2026-09-22, 코드
근거 감사 `reports/audit/2026-09-22_scope_lineage/`): "이 프로젝트가
쓰는 것은 전적으로 `manual_divisions` 경로"는 거짓이다 —
`yaml.safe_load` 전수 파싱 결과 **55/59**이고, 나머지 4개
(`pdmux_a100_smoke.yml`, byte-identical, sha256 `8e991318…`)는
`manual_divisions` 키가 없어 **자동 격자(`divide_sm`) 경로로 간다**.
이 config를 쓰는 job script가 27개이며 그 안에 **P1.7 4모델**·
**P1-opint 운영점(873944/873945)**·**p1_gates/gate2 HOLB**(§1 rev44
residency 수치의 원 캠페인)가 들어 있다 ⇒ `get_arch_constraints`는
**우리 실행 경로에서 발화한 적이 있다**. "미발화"는 `manual_divisions`
계열 캠페인(E1/S2/λ0/E2) **한정**으로만 참이다. 로컬 미실행 결론은
**불변**(A100은 major 8, 실효 사유 3건 그대로). 상세 §3 항목280)
+ `.../VERDICT_e2_substrate_portability_
2026-09-18.md`(claims-auditor 규칙층 감사 — E2 기판 이식성:
기판[A100→A100] 자체는 死因 0이나 하네스 텍스트·예산 집행기
(`--time` 하드 캡)·과금 모형이 걸려 **`REFUTED`**[기존 OVERRIDE
그대로 무효, 새 OVERRIDE 필요] — ★**새 OVERRIDE 승인은 사용자
결정 사항**[doc-steward 승인 아님, 미승인 상태로 등재], 신규
caveat 제안 **E2C-36…E2C-39**는 판정서 참조로만 승계하고 E2
사전등록 본문[PREREG rev1–3]은 등록 무결성 보존을 위해
편집하지 않음) + `env/cpu_regression_baseline_2026-09-18.md`
(로컬 정본 CPU 회귀 기준선 = miniconda base `python3` 598
tests/failures=26/errors=13/skipped=3/~296초 — "140 tests/73초"는
**이전 머신[KISTI Neuron] 값**이라 로컬에 그대로 적용 불가, 3곳
[`migration_plan_local_dev_remote_gpu_2026-09-18.md`·
`session_handoff_2026-09-17.md`·`tools/claude/agents/
experiment-runner.md`] 정정) + `results/local_smoke_5060ti_
2026-09-18/`(로컬 GPU[sm_120] vLLM 3B 스모크, 게이트 1 배너
포함 — 어떤 결론의 근거도 아님) + `handoff-report/
vllm_baseline_stack_2026-09-18.md`(vLLM 대조군 스택 정리, 등재만)
+ `handoff-report/ssm_kernel_sm_partition_2026-09-21.md`(SSM
커널×green-context SM 분할 코드 사실 정리, 등재만) +
venue-strategist residency prior-art 조사(2026-09-21,
`reports/paper/venue_positioning.md` §0.2 신설 + §6 MuxWise
"검증 필요" 해소[ASPLOS'26 확정, DOI 10.1145/3779212.3790236]) +
`reports/longcontext_trace_plan.md` §5/§8 갱신(trace 후보 확장 +
radix 결정 선결 게이트 승격). `CLAUDE.md`(작업 루트,
`tools/claude/workspace/CLAUDE.workspace.md` 동기화 완료) "환경 /
실행" 절 정정 — 로컬 미실행 **결론은 불변**(실효 사유 = `sgl_
kernel` sm120 빌드 부재·16GB로 9B 불가·게이트 1), 바뀐 것은
"왜 안 되는가"의 정확도뿐이며 "major 10+에서 돌아간다"로
확장하면 거짓(§3 항목278이 이 함정을 명시). 신규 방법론 게이트
2건(**#258–259**, §3 항목278–279). **A100 GPU 지출 0·새 성능
판정 0건·Claim D/E 등급 불변**(둘 다 미검증)·HE0·layer-type
死·정책 순위·게이트#6·게이트#13/#16·stake #1 전부 **불변**
(재도출 없음). 정본끼리 모순 0건(발견 시 이 자리에 등재하기로
함, 이번 회차엔 없음). 상세 `PROJECT_STATUS.md` 최상단 배너
(2026-09-21). **커밋 금지**(사용자 승인 전까지 작업 트리에만
반영 — 커밋은 git-committer 소관·사용자 지시 대기).

이전: 2026-09-15 rev79 **(doc-steward — E2(sticky 분할
대조) 트랙 신설 + 신규 게이트 4건[#254–257, §3 항목274–277] +
E2C-19-b 인용 금지 정정)**: 작업 수행일 2026-09-15, 문서 반영
2026-09-16. 설계 **E2-α**(대조 arm 같은 job), 20 boot, 등록
예산 **1.803 GPU-h**(최악 2.338, 하드캡 3.0), 규칙층
3회차+하네스층 2회차=감사 5회 전부 최종 `GO-with-caveats`
(死因 0) — **아직 실행 안 됨, GPU 지출 0·라벨 0건**. ★신규
블로커: SLURM 계정이 2026-09-15부터 전 파티션 제출 거부
(`--test-only`도 거부, association·QOS 한도 비어 있음, 파일
시스템 쿼터 정상 ⇒ KISTI 외부 계정 관리 시스템, 원인은 만료
vs 한도초과 **미확정**·정황은 만료 쪽, 마지막 접수 job
908623[2026-09-14T21:30 정상 완주], 누적 1,153 jobs/3,698.3
CPU-h). OVERRIDE 장부: 기존 2건 소진(D-none 908534·λ0
908623), **3번째(E2) 사용자 승인·미소진**(계정 복구 시 재승인
불필요). ★★**E2C-19-b(doc-steward 회부)**: 위 rev78 문단의
§1-25·§1-26(B) 재현 문장에 든 **13.5/85.6/91.9**(λ0 판정서
§4-A 2열[시간가중])는 E2 사전등록 3회차 독립 탐색(10/160/256
변형)이 전부 재현 실패해 **인용 금지**가 됐다(E2C-8′, 최소
최대오차 1.44pp) — 등록 규약(다음 비-startup 스냅샷까지·무캡)의
같은 셀 값은 **a_r4 13.64%·b_r3 97.63%**로 눈금이 다르다.
아래 rev78 문단 및 §3 항목268에 追記로 표시. GPU 장부 불변(R2
correctness 1.322778·λ0 1.391389 GPU-h, E2 신규 지출 0). 새
성능 판정 0건·Claim D/E 등급 불변(둘 다 미검증)·HE0·layer-type
死·정책 순위·stake #1·게이트#6·게이트#13/#16·C2 인용정지·P2
블로커 ①②③ 전부 불변. 상세 `PROJECT_STATUS.md` 최상단
배너(2026-09-15(6)). **커밋 금지**(핸드오프 커밋에 함께
묶인다).

이전: 2026-09-14(5) rev78 **(doc-steward — ★job 908623
(λ0 0단계) 결과 감사 등재 + 신규 게이트 6건[#248–253, §3
항목268–273])**: job 908623(gpu38, `sacct` COMPLETED
01:23:29=5,009s, **1.391389 GPU-h** — λ0 트랙 최초 GPU 지출)
`VERDICT`(11셀 완주, `KNEE_BRACKETED[A]`·`KNEE_BRACKETED[B]`,
`SEED_REPEAT_HOLDS` 양쪽, 死因 0) — 라벨은 기계적 산물
**CONFIRMED**(전 아티팩트 바이트 재현, digest 11/11 일치, 변이
54/54 blocked). λ\*(A) ≈ **3.05 req/s**(±0.6%, n=2, @창
131.01s·N=400) · λ\*(B) ≈ **0.696 req/s**(±0.3%, n=2, @창
286.85s·N=200) — **17자리 인용 금지**(λ0R-7). ★★**최대 신규
발견**: `runtime_snapshot` 실현 분할 재집계 결과 **λ\*(A)는
D44 측정이 아니다** — 그 셀의 decode-busy 시간 85.6–95.0%가
비분할 `(0,108)`, D44 점유는 4.5–13.5%뿐(λ\*(B)를 공급한 셀은
반대로 90.7–91.9%가 D44). ★**2026-09-15 인용 금지 追記(E2C-8′,
E2C-19-b)**: 위 세 수치(85.6–95.0%/4.5–13.5%/90.7–91.9%)는
λ0 판정서 §4-A **2열(시간가중)** 값이며 그 열은 E2 사전등록
3회차 독립 재현 탐색(10/160/256변형)에서 전부 실패해 **인용
금지**가 됐다 — 등록 규약(다음 비-startup 스냅샷까지·무캡)의
같은 셀 값은 **a_r4 13.64%·b_r3 97.63%**다. 아래 문장의 방향
(λ\*(A)는 D44 측정이 아니다)은 다른 두 독립 추정량(§3 항목268
본문의 8.6%/17.2%·91.0%/82.8% 열)에서도 재현돼 **불변**이나,
정확한 크기는 이 눈금으로만 인용할 것(상세 §3 항목268 追記).
이는 새 기전이 아니라 **§1-25·§1-26(B)의 재현**(`E1_DECODE_
REALIZED` 4–19%)이며 그 때문에 `g`를 은퇴시킨 것과 **같은
구조의 교락** — NPC-I가 shape A에서 caveat→**반증**으로
승격(λ0R-8), λ\*(A)로 B4/true-dual을 B1에 정규화하는 설계는
이 교락을 진다. P2 블로커 갱신: **①λ0
`NO-GO` 해소**·②W4 λ\* 실측 부재 **부분 이동·미해소**(정의가
`throughput_saturation`≠`slo_sustainable`이라 ②③이 사실은 같은
블로커, +두 λ\*가 서로 다른 실현 분할에서 측정돼 "한 arm의 두
phase 용량"조차 성립 안 함)·③게이트#6 **불변**. 그 밖:
λ\*(B)와 인용금지 λ_inf(B)가 0.2377%로 "일치"하나 seed 재현차
(0.310%)보다 작고 순서(λ_inf가 상한 프로브)도 미약하게
깨져 **N-8을 되살리지 않는다**(λ0R-1, 최대 위험) · λ\*(A)는
`--max-running-requests 48`이 구속(λ0R-3) · 게이트#6 재채점
결과 B는 범위 사유·A는 커버리지 사유로 열려 있음(λ0R-9) ·
arm 비동일성 1파일(`multiplexing_mixin.py`, 무영향은 코드
독해 추론이며 측정된 null 아님) · "제출 전 커밋" 절차 위반
(사후 완화로 死因 아님, λ0R-10) · `ACH_HI`를 조이는 방향이
미등록 자유 표면(λ0R-6). GPU 장부: λ0 트랙 신규
**1.391389 GPU-h**(첫 지출), R2 correctness 트랙 불변
1.322778 GPU-h. 새 성능 판정 0건·Claim D/E 등급 불변(둘 다
미검증)·HE0·layer-type 死·정책 순위·stake #1·게이트#13/#16·
C2 인용정지 전부 불변. 상세 `PROJECT_STATUS.md` 최상단
배너(2026-09-14(5)). **커밋 금지**(핸드오프 커밋에 함께
묶인다).

이전: 2026-09-14(4) rev77 **(doc-steward — ★job 908534
(D-none 대조) 결과 감사 등재 + λ0 rev5 규칙층 감사 등재 +
신규 게이트 7건[#241–247, §3 항목261–267])**: job 908534(gpu41,
0.215278 GPU-h) `VERDICT PASS` — "수리가 907959 OOM의 원인"
판정이 `PLAUSIBLE(조건부)` → **`CONFIRMED(scoped)`로 승급**
(결과 감사 §3 (A)(B) 두 문장만 인용 가능, "지배 원인" 서술은
감사가 명시 거부, 승급으로 안 닫히는 것 11항 동시 등재 —
특히 Claim D 선결 0건 폐쇄·P2 블로커 3개 불변·성능 판정 0건).
λ0 rev5는 규칙층 감사 **`GO-with-caveats`**(死因 0) — 신규
발견 λ5C-1(shape B의 F5 앵커 자격 술어가 이 구성에서
구조적으로 도달 불가), 게이트 #6은 이 결과로도 닫히지
않는다(λ5C-8), GPU 신규 지출 0·**아직 미제출**(사용자 승인
후 engine-porter 코드 권고 반영 대기). GPU 장부 갱신: R2
correctness 트랙 1.107500→**1.322778 GPU-h**(등록
1.170278/등록 밖 0.152500, 등록 상한 대비 +9.28%). 4번째
미등록 축 갱신(gpu38→43→40→41) — **게이트 #233은 여전히
열려 있다**. 신규 게이트 7건은 전부 새 성능 판정 0건: 승계
술어 목록이 캠페인 설계 변경으로 문자 그대로 거짓이 됨(#241)·
"보수적 변경" 자기점검은 도달성 보장 안 함(#242)·다른
캠페인 문턱을 역할 반대로 인용(#243)·로그 인쇄 시점↔계측
epoch 혼동(#244, 정정이 결과를 강화)·자기보고 수치를 전역
단조 카운터에 묶은 취약성(#245)·동시 편집 트랙의 중간
상태를 게이트 사실로 등재(#246)·앵커 자격 술어의 구조적
도달 불가(#247, λ5C-1). 새 성능 판정 0건·Claim D/E 등급
불변(둘 다 미검증)·HE0·layer-type 死·정책 순위·stake #1·
게이트#13/#16·C2 인용정지 전부 불변. 상세 `PROJECT_STATUS.md`
최상단 배너(2026-09-14(4)). **커밋 금지**(핸드오프 커밋에
함께 묶인다).

이전: 2026-09-14(3) rev76 **(doc-steward — 정본 인용
부패 4건 수정[engine-porter 등록성 검사 발견] + 신규 게이트
3건[#238–240, §3 항목258–260] + presubmit 차단 2건을 현재
블로커로 등재)**: `generate_campaign.sh:10`(3문서 인용, 경로
오기·"기본값 4 미측정" 주장이 W4 fail-closed 구현[커밋
`8507cee`]으로 이제 거짓)·`r2_eval.sbatch:26→:69-70`(3문서,
`PDMUX_ENGINE_COMMIT`, 커밋 `09a8075`)·`r2_eval.sbatch:100→
:180`(`PROJECT_STATUS.md`, `context_limit` 호출) — 전부
[HIST]+dated 追記로 처리(삭제 없음), λ\* 자체 미측정(게이트
#6·λ0 `NO-GO`)은 불변. 범위 제한(line-citation `__scope__`가
controller.py/profile.py만 등록)이 부패를 숨겼다는 사실도
등재. 신규 게이트 3건은 전부 engine-porter 측정 귀속·새 성능
판정 0건: 감사자 교정 정규식이 실행 엔진 의존 실효 항등식
(#238)·`git show HEAD:` 대조가 W4 커밋 순간 자기부정(#239,
세션 시작 시 전체 스위트 이미 red[645 tests, errors=2])·
`presubmit.py`(`design_reachability.py`)가 read-only 아님
(#240). presubmit 차단 2건(M4R `SINGLE_LABEL_FORCED`·TC1
`RESTRICTIONS_INERT`)은 살아 있는 설계 결함으로 재확인 —
다음 R2 job 제출은 범위 한정 OVERRIDE 문서+사용자 승인
선행조건. M4R `sm_match` "why"의 2026-09-09 부분정정(⟸
방향만 참) 이후 미재유도 플래그도 병기. 새 성능 판정 0건·
Claim D/E 등급 불변(둘 다 미검증)·HE0·정책 순위·stake #1·
게이트#13/#16·C2 인용정지 전부 불변. 상세 `PROJECT_STATUS.md`
최상단 배너(2026-09-14(3)). **커밋 금지**(핸드오프 커밋에
함께 묶인다).

이전: 2026-09-14(2) rev75 **(doc-steward — ★job 908179
결과 감사 등재)**: job 908179(등록 튜플 최초 실행,
0.165556 GPU-h) `VERDICT PASS` — C1 스코프 술어 (1)–(11) 전부
참(`NO_VERDICT_SCOPE` 아님), 비트 단위 재현. TD 2/2가 907959를
죽였던 바로 그 14-seq/10,125-token 배치를 완주. ★"수리가
OOM을 고쳤다" = **`PLAUSIBLE(조건부)`, `CONFIRMED` 아님**(조건 =
`PDMUX_WORKER_GRAD_GUARD=none` 대조 arm 1회 — 무수정으로는
실행 불가, 반증 시도 4건 실패했으나 반증 실패≠확증). 메모리축:
`peak(TD1)=peak(TD2)=peak(L2)`(차 0 B, 9/36 epoch 완전 arm
분리로 계측기 5MiB 해상력 실증됨), L1 이탈은 arm 아닌 boot
수준 산포(3 job 교차 확인 — arm도 위치도 안 고정). **Claim D
선결 #5는 새로 닫힌 게 아니라 (Zamba2,triton)에서 이미 닫혀
있던 술어가 두 번째 (모델,백엔드,ctx) 쌍으로 스코프 확장된
것** — Claim D 등급 미검증 불변, **PASS는 P2 착수를 승인하지
않는다**(NP-8). ★GPU 장부 드리프트 정정 — `sacct` 기준으로
통일(이전 배너 "0.78583" 내부 반올림 불일치 −0.00361 GPU-h
확인, 이번부터 정확 초 단위 채택): R2 correctness 트랙 누적
**1.107500 GPU-h**(등록 0.955000/등록 밖 0.152500). ★4번째
미등록 축(노드/물리 GPU, gpu38→gpu40) 발견 — 메모리 채널은
닫혔으나 축 자체가 사전등록 §10에 없었다. 신규 게이트 6건
(#232–237, 이 문서 §3 항목252–257) — #232는 긍정 사례(계측기
해상력 실증 없이 "바이트 동일"을 인용하지 말 것). 새 성능
판정 0건·Claim D/E 등급 불변(둘 다 미검증)·HE0·정책 순위·
stake #1·게이트#13/#16·C2 인용정지·Zamba2/triton 동결 전부
불변. 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-14(2)).
**커밋 금지**(핸드오프 커밋에 함께 묶인다).

이전: 2026-09-14 rev74 **(doc-steward — ★2026-09-13
저녁~2026-09-14 새벽 세션 산출물 정본 반영 1회 패스)**:
사용자 결정 4건[W4=phase별 독립 λ\*·옵션A 수리+arm대칭
메모리계측→재실행·rev4 검정력공시 수용→실행·모델/백엔드/ctx
승계] + R2 correctness 트랙 GPU 실측 2건 등재[job 907959
`FAIL`=true-dual OOM `CONFIRMED(scoped)`·job 908020 `PASS`-
등록밖, 트랙 누적 0.43→**0.93833 GPU-h**(등록 0.78583/등록밖
0.15250 분리표기)] + ★엔진 실물 결함 발견+수리[worker thread가
`inference_mode` 밖에서 autograd 켠 채 forward, 노출 경로
`mixer2_rms_norm_gated.py:97`(bare Parameter, `n_groups≠1`
전용) — NemotronH(n_groups=8)만 노출·Zamba2/Falcon-H1/Granite
(전부 n_groups=1)는 구조적 면역, 수리=`_activate_role_
context`에 grad guard(`inference_mode`), 커밋 `a9cd8dd`] +
λ_inf(A)=3.0939 req/s 측정(legacy·warmup·cudagraph ON 한정,
분할 혼합비 미측정)·λ_inf(B)=0.6956 인용 금지[N-8, 사전등록
레시피로 셀별 재계산하면 최댓값 2, 하네스가 쓴 48은 전역
최댓값]·N-7 정정[I2 프로브는 D44가 아니라 비분할 108SM 값 —
엔진은 prefill∧decode 동시성에서만 D44를 씀] + 사전등록
재감사 이력 4+4연속 등재[재실행 사전등록 rev1 `NO-GO`→rev2
`GO-with-caveats`(사후 ★철회, A908-7)→job 908020(등록 밖,
Zamba2-2.7B/triton/ctx4096)→rev3 `NO-GO`(死因 N2, C1 스코프
술어 항목(9)의 참 분지 ∅)→rev4 `GO-with-caveats`(死因0, caveat
RA4-1…12); λ0(캠페인 0단계) 사전등록 rev2 `NO-GO`(死因 N2,
비포화 영점 미등록)→rev3 `NO-GO`(死因 N3, shape B 브래킷
정의역 ∅ — 감사자 자기 처방[rev2 D16/D17]이 만든 死因을
자기 철회)→rev4 `NO-GO`(死因 N1+N2, F5 앵커 술어가 live에서
실효 항등식 + 수리 시 shape B 13격자점 중 5점·shape A 12점 중
3점 라벨 반전), 전부 GPU 0] + job 908179(rerun rev4 등록
튜플 최초 실행으로 추정 — 작성 시작 시 RUNNING, 작성 완료
시 `sacct` 확인 결과 `COMPLETED` exit 0·4 boot 전부 완주,
★verdict 미독·미감사, 결과는 다음 패스) + 신규 방법론 게이트
31건(#201–231, 이 문서 §3 항목221–251 신설). 새 성능 판정
0건·이 패스 GPU 신규지출 0(전부 이미
지출된 세션 결과의 재등재)·Claim D/E 등급 불변(둘 다
미검증)·HE0·정책 순위·stake #1·게이트#13/#16·C2 인용정지
전부 불변. **overclaim 금지**: job 907959 FAIL의 귀속은 "이
스코프 튜플·이 배치"에 scoped(NOT-YET-SUPPORTED로 일반화
금지), grad-guard 수리는 아직 GPU로 검증되지 않았다(job
908179가 그 검증, 결과 미등재), λ_inf(B)는 인용 불가, rerun
rev4 `GO-with-caveats`는 "true-dual 아키텍처가 옳다"가
아니다(RA4-7: 어떤 PASS도 "새 쌍에서 S/O층 토큰 id 동일 +
cudagraph 유지" 한 문장만 인증). 상세 `PROJECT_STATUS.md`
최상단 배너(2026-09-14). **커밋 금지**(핸드오프 커밋에 함께
묶인다).

이전: 2026-09-13(3) rev73 **(doc-steward — ★캠페인
0단계[λ*] 사전등록 `NO-GO` 등재[死因 N2+N3, GPU 0·미실행] +
감사 파생 사실 7건 등재[게이트 #6 미충족이 최우선] +
2026-09-13(2) 배너의 W4 decode phase 오독 정정
[(64,512)→(256,512)] + 신규 게이트 5건[#196–200, §3
항목216–220] + `EXPERIMENT_ROADMAP.md` P2 열린 항목 신설[단일
λ*가 W4 phase 둘을 동시에 파라미터화 못 함, 사용자 결정
대기])**: 판정서 원문 = `workspace/engine-port/results/
r2_eval/lambda0_prereg/VERDICT_lambda0_rules_2026-09-13.md`
(358행). 死因 **N2**(client `--seed` 미등록 — 비포화 셀의
achieved/offered는 포화도가 아니라 도착 실현 계수 `1/Ē`,
905835 12/12 셀 동일 방향 −2.0σ, seed 40개 모의 실패율
15–28%, N≥1537 요구; + shape A 사다리 4점 미등록으로
`BRACKETED↔NOT_BRACKETED` 반전 예시 3건) + **N3**(W4 근사
예보의 정의역 `∅` — `workloads.py:159-160` 실행 확인 결과 W4
decode phase는 근사가 아니라 정확히 (256,512)=W3 자체, (in
64, out 512)는 저장소에 존재하지 않음). 제출 차단 운영 결함
3건(`UNRESOLVED` 도달 불가·`shape` KeyError·sbatch/analyzer
부존재). ★측정 격자·승계 규칙(R1/R5)은 건강함을 보관 cell
JSON 9개 직접 투입으로 비트 단위 재현해 확인 — D1–D15 적용 후
재감사에서 `GO`/`GO-with-caveats` 가능. **최우선 파생 사실**:
이 단계는 방법론 게이트 #6("용량 먼저 측정")을 **닫지 못한다**
— 905835 d44를 정본 goodput 술어로 재채점하면 0.59·λ*에서
goodput 53.8%·0.89·λ*에서 5.8%·1.27·λ*에서 0.8%로, SLO 절벽이
**0.59×λ*_throughput 아래**에 있다(λ*_SLO<0.59×λ*_thr). 두
λ*(A≈2.1–2.5, B=0.675)는 **W4를 파라미터화하지 못한다**(상호
배타 — 어떤 단일 스칼라도 prefill·decode phase를 동시에
0.80×로 못 만듦) ⇒ `EXPERIMENT_ROADMAP.md` P2에 열린 항목
등재(워크로드 정의 자체[phase별 독립 λ*] 개정 여부 사용자 결정
대기). ctx 16384/mem 0.82는 구속 자원(`max_mamba_cache_size=
max_running_requests=48`, KV 6.6× 과공급)을 바꾸지 않아 앵커
0.675의 provisional 강등으로 충분. R4(MODEL_HOLDS) 닫힌 형태는
`pred=μ_ach·out·itl_load`로 환원되는 항등식이었음을 재확인(λ0
불승계는 옳음). 인용 금지 Q1–Q5(게이트 #6 불충족·correctness
미확인·W4 파라미터화 불가·B1≠시스템 용량·W1/5/6/7/8/9 라벨
불변) + 필수 병기 6항, 판정서 §5·§6 문자 승계. 신규 방법론
게이트 5건(#196–200, §3 항목216–220). 새 성능 판정 0건·GPU
0(감사는 기존 원자료+CPU만 사용)·Claim D/E 등급 불변(둘 다
미검증)·HE0·정책 순위·stake #1 전부 불변. **overclaim 금지**:
λ*는 측정되지 않았다(사전등록이 NO-GO) — 905835의 값(D16
0.933/D44 0.675/D92 0.187)은 8192-in/96-out·ctx 8192·mem 0.80
조건의 **기존** 측정이며 새 캠페인의 λ*가 아니다. 상세
`PROJECT_STATUS.md` 최상단 배너(2026-09-13(3)).
이전(2026-09-13(2) rev72) **(doc-steward — ★세 번째
사용자 결정[attention 백엔드 `triton`→`flashinfer` 전환] +
engine-porter Nano-9B-v2-Base 모델 지원 검증 `GO`[job 905835
재인용, GPU 0 이 세션] + λ* 기존 측정 확인[arm별 5× 상이, 단일
스칼라 캠페인 설계 문제 신규 등재] + provenance manifest 확장
사실 등재[커밋 `87213a9`, 이미 커밋] + 신규 게이트 1건[#195,
§3 항목215] + §3 항목103/게이트#83 追記[교차-트랙 위험이
Nano-9B-v2에서 재현])**: `--attention-backend triton`이
NemotronH에서 엔진에 거부됨(CPU-only `ServerArgs` 재현,
`server_args.py:1959` assert)을 확인하고 사용자가 flashinfer로
전환 — X1의 발견(`triton_attention_num_kv_splits` 포함)과
907100·907456 correctness 결론은 **(Zamba2-2.7B, triton) 한정
동결**, 새 (모델·백엔드) 쌍은 correctness 게이트를 새로 쌓아야
한다(스코프 튜플에 `attention_backend=flashinfer`·
`model=nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base`·
`context_length=16384` 필요). `r2_correctness.sbatch`·
`engine_bench_runner.sh`(커밋 `87213a9`)에 백엔드 노브 신설,
기본값 `triton` 불변(Zamba2 재현 보존). engine-porter의 모델
지원 검증 = **`GO`**: job 905835(2026-09-09, 1.11 GPU-h,
longctx_conflict 트랙 기존 지출)가 Nano-9B-v2-Base를 flashinfer·
PD-mux ON·cudagraph ON·ctx 8704로 12/12 cell boot(BOOT_FAILED
0), 가중치 완전성(4 shard 16.56 GiB, index 341/341 일치,
Σparams 8.888B)·config↔가중치 전수 대조·KV cell_size 16 KiB/
token 확인. ctx 권고=16384(트레이스 최대 요구 8320토큰의 2×
여유). 잠복 위험 3건(미수정, 등재만): `mamba2_cache_params`의
미선언 `self.n_groups` 의존·`config.expand` stale(미사용)·
`piecewise_cuda_graph_disabled_model_archs` 목록 부재(cps>0
arm 생기면 재개). **λ\* = 이미 측정돼 있음**(같은 job의
`c_capacity.sbatch`, `PREREG_CAPACITY_2026-09-09.md` 사전등록+
감사 완료): D16 0.933 req/s(R5 MEASURED)·D44 0.675·D92 0.187
(전부 `KNEE_BRACKETED`) — arm별 5× 차이인데 `generate_
campaign.sh`가 W1–W9에 단일 스칼라를 쓰는 것은 "기본값 미측정"
보다 깊은 설계 문제로 열어둠(0단계 사전등록 대상). ★★정정
(2026-09-13(3), λ0 규칙층 감사 §S8/N3): 아래 "1차 캠페인에
필요한 shape는 3개" 서술의 W4 decode phase "(64, 512)"는
**오독**이었다 — 실제로는 (256, 512)이고 W3 전부와 정확히
같다(근사 아님). 필요 shape는 3개가 아니라 **2개뿐**. **provenance
구멍 해소**(커밋 `87213a9`, GPU 0): 모델 구현이 manifest 안으로
(17→24항목, 신규 7줄 append·기존 순서 바이트 동일) — job
905835의 manifest는 이 수정 이전이라 여전히 17줄·`models/`는
mamba2·zamba2뿐인 채로 NemotronH를 서빙해 모델 구현 provenance
0이었음이 실증됨(신규 게이트 #195). correctness 하네스 ctx
하드코딩 제거(`R2C_CTX`, Zamba2 4096 재현 보존)·`campaign.json`
schema v2(model·context_length)·`cuda_graph` 읽히게 배선. 전체
463 tests OK(신규 37). **overclaim 금지**: 새 모델에서 아직
correctness 게이트가 돌지 않았다 — 있는 것은 부팅·서빙 사실과
capacity 측정뿐. 새 성능 판정 0건·GPU 0(이 세션 신규 지출 0,
job 905835 1.11 GPU-h는 longctx_conflict 트랙 기존 지출 안에
이미 포함)·Claim D/E 등급 불변(둘 다 미검증)·HE0·정책 순위·
stake #1 전부 불변. 상세 `PROJECT_STATUS.md` 최상단 배너
(2026-09-13(2)).
이전(2026-09-13 rev71) **(doc-steward — ★정본 산술 정정
(최우선, "약 270"은 중복계수 → 고유 225/가능 180) + X3 사전등록
규칙층 감사 `GO-with-caveats`(死因 0·차단 D1–D13, GPU 0·미실행,
같은 세션에서 사용자 결정으로 즉시 무효화) + 사용자 결정 2건
(①모델 교체 Zamba2-2.7B→NemotronH Nano-9B-v2-Base ②1차
캠페인 범위=Claim D+P3) + 새 선결 1건(λ*/`sustainable_rate`
미측정) + 신규 방법론 게이트 5건)** — **정정**: 2026-09-12(5)이
등재한 "생성 405 run 중 약 270이 실행 불가"는 **중복 계수**다.
X3 규칙층 감사가 포함-배제로 재계산: **고유 차단 = 225**
(135[W2/4/5]+90[B2/8]+45[B6] − 30[W2/4/5×B2,B8] −
15[W2/4/5×B6]), **실행 가능 = 180**(W1·W3·W6·W7·W8·W9 ×
5 rep × B0·B1·B3·B4·B5·B7). ★**X3 규칙층 감사 요지(GPU 0,
미실행)**: 死因 0(자유표면 14개 전수, 등록 라벨 반전 0건) +
차단 D1–D13. 사실 정정 3건 — F1이 측정 안 한 것을 측정했다고
말함(러너 코드를 한 줄도 실행하지 않는다, 선결 #2 "러너 설정"은
X3가 안 닫음) · F2의 "eval 계측 구성으로 전이"가 3중 과대
(관측자 2/4만 시험·엔진 소스 핀 대 캠페인 HEAD 불일치·타이밍→
토큰 결합이 실측된 C층 제외) · F3 기전 크기 오류(probe-boot
26/32=81% 적중, 32칸 전칭 요구가 진짜 이유). 묶음(seed 1000+
forced OFF)은 seed→토큰 경로 부재로 confound #10 아님(단
"동시 증명"은 과대, seed 쪽은 코드 연역). 엔진 핀 충분성
실측(핀 전 13 OK/4 FAILED=핀 대상 4개). ★감사자 자기 철회(3회차
누적 4건): 자기 OS §8 문장 "X3는 성능 트랙 전체를 연다"를
철회 — 캠페인 블로커 3개 중 X3가 제거하는 것은 0개.
★**사용자 결정 2건(같은 세션, X3를 즉시 무효화)**: (1) **모델
교체** — Zamba2-2.7B→`NemotronHForCausalLM` Nano-9B-v2-Base
(ctx 131072, W2/4/5의 8192-토큰 트레이스가 무수정으로 돎).
X3(rev1)·907100·907456·X1은 전부 **Zamba2-2.7B 기준으로 동결**
(X3는 SUPERSEDED, OS도 같은 취급 대상으로 표시만). 새 모델은
R2 correctness 게이트를 새로 쌓아야 하고, Nano-9B-v2는 서빙된
적이 없어 engine-porter CPU-only 검증 중(GO/NO-GO 전 GPU 계획
없음). ★교차 트랙 위험: TC1 트랙이 이미 NemotronH+`triton`
부팅 거부(§3 항목103/게이트#83)를 확인했는데 R2 correctness
조건 튜플은 `--attention-backend triton`이라 재확인 필요.
provenance 구멍: `sync_engine_tree.sh`가 nemotron_h를 수동
복사한다면서 manifest 17항목엔 zamba2·mamba2뿐. (2) **1차
캠페인 범위** = Claim D+P3까지 — P2는 B1/B4 arm과 W3+W4
워크로드만 필요(차단 225 중 135는 Claim E/oracle 쪽과 독립).
실행 순서: (0)λ* 측정→(1)새 모델 R2 correctness→(2)P1→(3)P2→
(4)P3→(5)Claim E. ★**새 선결**: `generate_campaign.sh:10`의
`sustainable_rate`(λ*) 기본값 4가 미측정(게이트 #6 위반, 워크로드
전부 λ*의 분수로 정의됨). 신규 방법론 게이트 5건 G-X3-1…5
(`#190–194`, §3 항목210–214). GPU 장부: 이 트랙 0.43 GPU-h
**불변**(전부 미실행/코드+문서 작업). **이전 정정(2026-09-12(5))**:
2026-09-12(3)이
등재한 "B3 두 job 합쳐 n=4/arm ⇒ 프로젝트 게이트 3(n≥4) 충족"
문장(아래 §5-8(a) "다음 실험" 항목2)을 claims-auditor가 B3
판정서 §8에서 철회했다 — 한 job의 4 boot은 같은 노드·같은 물리
GPU·같은 warmup·같은 `TRITON_CACHE_DIR`을 공유하는 순차 실행이라
독립 런이 아니고, 게이트 3은 *독립 런* n≥4를 요구한다. 인용 금지
**B3C-3** 신설, 해당 항목에 취소선 대신 ★철회 표시 부착(원문
보존). **정정 2(산술)**: X1 결과 판정서(`audit_x1_2026-09-12/
VERDICT.md`) §3.3 표의 907100 "cross-arm 합 22"는 **25**가
맞다(7+7+4+7=25; B3·OS 두 판정서가 각각 독립 재계산으로 확인).
이 문서 본문은 합계를 직접 인용한 적이 없어 수정 불필요, 근원
판정서에 정정 追記를 부착했다.

**B3(GPU 0, 미실행)**: 동일-arm 4 boot × 2 job(`L L L L`/
`TD TD TD TD`, 0.31 GPU-h) 사전등록 — **死因 N2 발화(반전
3건)**: (R1) E4를 2-2 단위 총수(n_22)로 조건부 읽으면 실제
907456의 n_22=0에서 "귀무로 재현 안 됨"이 "측정 불가"로 뒤집힘
(R2) F4 문턱 여집합에 **31–59% 무라벨**(n_22=3에서 최빈값)
(R4) 한 boot의 빈 `phase_c`만으로 `E4=0`이 인쇄돼 측정 실패가
결론 분기를 발화(실증). 부수: selftest 4종 중 3종 통과(E4
배선 변이가 907100에서 3 대신 0을 출력하며 통과) · TD-only
job은 `s_ref_ok` 공허 참(`r2_correctness_check.py:471`) 때문에
같은 사건이 L-only=`NO_VERDICT_INFRA`/TD-only=`VERDICT FAIL`로
갈림 · TD-only에선 B6이 계산되지 않음. 구매 권고: rev2가
`GO-with-caveats`가 되어도 B3를 먼저 사지 않는다 — 아래 "OS"가
같은 비용으로 게이트 런을 1→2로 늘리는 유일한 선택지다(B3
2 job은 +0).

**OS(순서 교환, 규칙층만, 미실행)**: `R2C_ORDER="L TD TD L"` 1
job(0.154 GPU-h) — **死因 0**(자유표면 20개 전수, 등록 라벨
반전 0건), 차단 조건 D1–D8. 무수정 checker를 이 순서로 실제
실행해 `VERDICT PASS` 확인(B3가 죽던 자리). 필수 등재 사실:
(D2) 엔진 소스 핀은 장식이 아니라 하중재 — 작업 트리
`dual_worker.py`가 38c1aca 대비 +172줄(A2의 H2, true-dual hot
loop)이고 미커밋이었다(D1은 A1 커밋으로 이미 해소). (D3 —
★철회) "L이 항상 먼저라는 조건을 제거한다"는 거짓(L1은 여전히
위치 1, 감사자 자신의 B3 §7에서 철회). (D4 — 가장 중요) 이
순서의 arm 경계 `{1,4}|{2,3}`은 동시에 "외곽-중앙" 위치 모양이라
이 설계는 둘을 구별하지 못한다(C24 1건, 균등 기대 1.33 미만,
유일한 관측 위치구조[위치1 고립]는 p≈0.57 미확립이며 3-1을
만들어 초점에서 제외). 구매 순서 권고 변경: **A1 커밋 → X3 →
OS**(OS는 어떤 선결도 안 닫고, 재현 대상 자신이 1/3 확률 사건).

**A1/A2/A4 구현(커밋 3건, GPU 0)**: r2_eval sbatch spool-copy
경로 결함 수리 + ctx 스크리닝, dual-worker 텔레메트리 H2–H5
수리(판정 규칙 무영향), controller.py/profile.py line-citation
앵커 38항목 등록(0 violation) + 도구 결함 2건 수리. 전체 CPU
**426 tests OK**(직전 362). **★사용자 결정 대기**: 생성되는
405 run 중 약 270이 현 구성으로 실행 불가(W2/W4/W5 135 run이
8192-토큰 프롬프트로 Zamba2 ctx 4096 초과, B2/B8 90 run이
`requires_offline_oracle`, B6 45 run이 미바인딩 변수 오류) —
Claim E 캠페인은 모델/워크로드 교체 결정 없이는 돌 수 없다.
잠복 결함 다수(로그 경로·module load·TRITON_CACHE_DIR 등)는
미수정으로 등재만 함(engine-porter 이관). 인용 drift 검토 결과
controller.py/profile.py 최종 교정본은 이미 세 정본 문서
2026-09-12(4) 追記에 정확히 실려 있었음을 확인했고, 남아 있던
"그대로 유효" 서브리스트의 `:87`(빈 줄)·`:65`(실제
`upper_bound_itl_ms`, `admission_limited`는 `:68`) 오류만
정정했다.

신규 방법론 게이트 10건: **#180–184**(G-B3-1…5, `§3`
항목200–204) · **#185–189**(G-OS-1…5, `§3` 항목205–209,
#189=긍정 사례). 새 성능 판정 0건·Claim D/E 등급 불변(둘 다
미검증)·HE0·정책 순위·stake #1 전부 불변. GPU 장부: 이 트랙
0.43 GPU-h **불변**(B3/OS 미실행, A1/A2/A4는 코드 작업).
**판단 근거(rev69→rev70)**: 신규 방법론 게이트 10건이 이번
세션 산출이므로 2026-09-12(2)가 확립한 선례("신규 방법론
게이트는 그 자체로 CONSENSUS rev 사유")를 그대로 적용한다.
여기에 더해 이번 회차는 이전 정본 문장의 **철회**(B3C-3)와
근원 판정서의 **산술 오류 정정**을 포함해 단순 코드 사실
등재보다 무거운 갱신이다. 상세는 `PROJECT_STATUS.md` 최상단
배너(2026-09-12(5))·§3 항목200–209(아래, 신설), `reports/
paper/{CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP,DOCUMENT_
STATUS}.md`, `MEMORY.md`·`memory/{deconfound-measurement-
lessons,slo-aware-scheduling-track}.md`. **OS·B3는 미실행이므로
어떤 결과도 등재하지 않았다.**

**판단 근거(rev70→rev71)**: 신규 방법론 게이트 5건(G-X3-1…5)이
이번 세션 산출이므로 같은 선례를 그대로 적용한다. 여기에 더해
이번 회차는 (1) 정본 산술 정정(고유 225/가능 180) (2) 사용자의
구조적 결정 2건(모델 교체·캠페인 범위, 하위 트랙 다수에 파급)
(3) X3 사전등록의 같은 세션 내 발행→즉시 무효화를 포함해 단순
코드 사실 등재보다 무거운 갱신이다. 상세는 `PROJECT_STATUS.md`
최상단 배너(2026-09-13)·§3 항목210–214(아래, 신설), `reports/
paper/{CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP,DOCUMENT_
STATUS}.md`, `MEMORY.md`·`memory/{deconfound-measurement-
lessons,slo-aware-scheduling-track}.md`. **X3·OS·B3 전부
미실행이므로 어떤 성능 결과도 등재하지 않았다.**

이전: 2026-09-12(5) rev70 **(doc-steward — 정정 2건[최우선:
X1 §12-2 유래 "n=4/arm=게이트 3 충족" 철회 + X1 §3.3 cross-arm
22→25 산술 정정] + B3 사전등록 `NO-GO`[死因 N2, GPU 0·미실행] +
OS 사전등록 규칙층 `GO-with-caveats`[死因 0, GPU 0·미실행] +
A1/A2/A4 구현 등재[커밋 `09a8075`·`ae7830e`·`3153260`, GPU 0],
신규 방법론 게이트 10건)** — 전문은 위 "이전 정정(2026-09-12(5))"
단락과 "B3"·"OS"·"A1/A2/A4"·§3 항목200–209 참조.

이전: 2026-09-12(4) rev69 **(doc-steward — Claim E
컨트롤러 코드, engine-porter A안 구현으로 2026-09-12(2) 긴장
2건 해소 + 신규 방법론 게이트 3건, GPU 0·작업트리 미커밋)** —
2026-09-12(2)가 미해결로 등재했던 긴장 2건(로드맵 `:976` 즉시
upshift 지연·`:979` occupancy 90% 단독 트리거 무발화)이 사용자
승인 A안 구현으로 해소됐다: `_live_underprediction` 술어를
단일 정의원 헬퍼로 추출해 `evaluation_due`의 독립 disjunct로
승격(`:975` 케이던스와 별개 조항 유지)했고, 그 필수 동반
수리로 overload streak 증가를 케이던스 epoch당 최대 1회로
게이팅하는 별도 epoch 마커를 신설했다(없으면 admission 제한이
연속 2 iteration[≈27–85ms]만에 걸렸을 것). `:979`는 점유율 90%
단독 트리거를 복원하되 `target≥D108 AND upper_bound>SLO`
결합은 profile-less hybrid arm의 무조건 throttle을 막기 위해
**의도적으로 유지**했다(순수 OR 금지). `bucket_changed`가
서빙 경로에서 미구현임을 코드 docstring에 명시하고, 감사
가능성 필드 2건(`SplitDecision.off_cadence` + 텔레메트리
`controller_decision.off_cadence`)을 신설했다. 검증: 전체 CPU
**362 tests OK**(직전 343, +19), 변이 12종(M1–M12) 전부 실패
확인, `check_line_citations.py --check --all` 50 compared **0
violation**(doc-steward 독립 재확인). `FixedPolicy`/Claim D
경로는 6개 이름 부재로 테스트 고정(불변). 이 등재로 신규
방법론 게이트 3건(§3 항목197–199, 신설)이 생겨 rev를 올린다 —
**판단 근거**: 코드 사실 자체는 2026-09-12(1차) 선례로는 rev
사유가 아니나, 2026-09-12(2)가 확립한 후속 선례("신규 방법론
게이트는 그 자체로 CONSENSUS rev 사유")를 적용했다. **새 성능
판정 0건·Claim D/E 등급 불변(둘 다 미검증)·HE0·정책 순위·
stake #1 전부 불변.** ★열린 항목(미결정, 성능 미측정): dwell이
upshift 면제라 위반이 지속되면 상태 사다리가 연속 iteration마다
한 칸씩 올라갈 수 있다(`D16→24→34→44→108`이 4 iteration
[≈40ms], 이전 판본은 4 epochs[≥400ms]) — "epoch당 한 칸으로
제한할 것인가"는 다음 세션/사용자 판단 대기. 상세
`PROJECT_STATUS.md` 최상단 배너(2026-09-12(4)), `reports/
paper/{CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP}.md` 갱신,
`MEMORY.md`·`memory/{deconfound-measurement-lessons,slo-aware-
scheduling-track}.md` 갱신.

이전: 2026-09-12(3) rev68 **(doc-steward — X1 결과 등재:
job 907456 완주(0.154 GPU-h, node gpu42) + claims-auditor 결과
감사 `CONFIRMED(scoped)`, 새 성능 판정 0건·Claim D 등급
불변[미검증]·HE0·정책 순위·stake #1 전부 불변)** — 2026-09-12(2)가
등재한 X1 사전등록 rev2(`GO-with-caveats`)가 job
907456(gpu42, GPU UUID `GPU-7a590213`, 2026-09-12 19:11:22–
19:20:36 KST, 9m14s = **0.154 GPU-h**, commit `19b9d8d`
[`src/multiplex`는 `38c1aca` 복원], `--triton-attention-num-kv-
splits 2`, checker sha `ec355e17…` 무수정, 사전등록 sha
`54e76c9a…`)로 완주했다. claims-auditor 결과 감사(원문 전사
`workspace/engine-port/results/r2_correctness/audit_x1_2026-
09-12/VERDICT.md`, 357행, sha256 `f1d8e64e91f2a251fdbbd76a
2947bb853709efcbdff570219ced5fda53aeedc7`) 총괄
**`CONFIRMED(scoped)`** — 등록 예보 F1–F4 전부 충족, `VERDICT
PASS`와 교차-잡 불일치 8/96이 독립 재현되며 공허성 없음(TD 경로·
비복사·작업량 일치·퇴화 0/56·8,448 토큰 비교 불일치 0), 귀속
성립(귀무대조 2건: 등록 `907032→907100` S 0/32 + 감사자가 추가한
비등록 `907032→907456` S 2/32 전부 S05@25), 엔진 소스 manifest
17/17 바이트 동일.

★메인 세션이 쓰려던 해석 문장 하나는 **`REFUTED`**됐다 — "O
층에서 뒤집힌 O06이 D44를 밟는 probe prefill의 민감도를
보정한다"는 거짓이다. 뒤집힌 두 단위(S05·O06)의 decode는 둘 다
비분할 `stream_index 5`(0/108)에서 돌았고, D44(idx 4)에서 돈
유일한 **교란된** decode(O 층 background 행, bs=1 구간 112/159
step)는 **0/32**로 뒤집히지 않았다 ⇒ **X1은 D44 운영점의 측정층
민감도를 보정하지 않는다**(신규 인용 금지 X1C-10). "24/24
교란"은 단위 지시함수였다 — 스텝 커버리지는 **1,142/1,384 =
82.5%**이고, 직전 회차가 가장 민감하다고 지목한 비복사형 단기
6단위가 전부 부분 커버리지다(S00 5/63·S03 6/63·S02 10/63·S01
24/63·S04 36/63·S13 55/63). F3: C01 arm-분리 소멸은 사실이나
"arm-분리 = 0"의 2/3(C10·C19)는 **L2가 옛 TD 값으로 이탈**한
결과이고(`{L1}`/`{L2,TD1,TD2}`) L-L 불일치는 4→5로 증가했다 —
불일치 단위 수는 8→6이나 **Σ(등가류−1)은 10→10 불변**(C00·C16은
3류→4류) ⇒ "C 불일치가 줄었다"는 서술 금지(X1C-12). 선결
#1–#5 전부 상태 불변(#5 cudagraph-ON은 재확인이나 등급 변화
없음, #2는 오히려 X1의 within-job 시험이 더 약함). R2C-1…16·
P-1…7·HE0·정책 순위·stake #1 전부 불변. **X1은 어떤 게이트도
닫지 않는다.**

새 방법론 게이트 5건: **#172–176**(G-X1-1…5, §3 항목192–196
[신설] 대응, **#176은 긍정 사례**[교란 노브 자신에 대해
"target이 아니라 realized"를 요구 — args 덤프 + cudagraph
capture 메모리 변화 2채널로 확인]). 엔진/하네스 결함 2건(게이트
아님, engine-porter 이관): (i) `decode_step_count`가 전 boot·전
스냅샷 0(죽은 필드), (ii) `worker_overlap_ratio`가 TD boot에서도
전부 0.0이고 실제 값은 `host_worker_overlap_ratio`에만 있음
(게이트#166 G-2 재발 위험).

GPU 장부: 이 트랙 0.28 → **0.43 GPU-h**(longctx_conflict 15.42
GPU-h 장부와 별개). **판단 근거(rev67→rev68)**: 2026-09-12(2)는
X1의 **규칙층**(제출 전) 감사였고 GPU 실행 결과가 없어 신규
게이트 반영만으로 rev를 올렸으나, 이번은 **GPU 캠페인 실행
결과 + claims-auditor 결과 감사 판정**(F1–F4 충족 판정·
`CONFIRMED(scoped)`·메인 세션 해석 문장 1건 `REFUTED`)이라
이전 결과-등재 세션들의 관례(Q-A 캠페인 rev64, R2 true-dual
correctness 결과 rev65/66)를 따라 이번에도 rev를 올린다. 상세
아래 §5-8(a) 追記·§3 항목192–196(신설).
이전: 2026-09-12(2) rev67 **(doc-steward — X1 사전등록
규칙층 감사가 산출한 신규 방법론 게이트 2건만 반영, 새 성능
판정 0건·Claim D 등급 불변[미검증]·HE0·정책 순위·stake #1 전부
불변, GPU 0[X1 job 실행 중 — 결과 미등재])** — X1(민감도 양성
대조+C 층 기전 판별) 사전등록 rev1이 제출 전 감사에서 반증돼
SUPERSEDED됐다(死因: `MIN_BLOCK_KV=32` 커널 양자화 미반영으로
"강제 6 ⇒ 24/24 교란"이 거짓, 실효 18/24). 유효 rev2
(`--triton-attention-num-kv-splits 2` CLI 단일 노브 + 엔진
소스 `38c1aca` 고정)는 claims-auditor 규칙층 감사
`GO-with-caveats`(死因 0, 반전 0/7표면)를 받았다(`workspace/
engine-port/results/r2_correctness/x1_prereg/
VERDICT_x1_rules_2026-09-12.md`). 신규 방법론 게이트 2건: **#170**
(§3 항목190, 양성대조의 "교란됨" 판정은 API 근사가 아니라 커널
실효 granularity로 해야 한다 — 게이트#9 계열 스무 번째 재발) ·
**#171**(§3 항목191, 교란 노브를 도입하는 실험은 그 교란과
무관한 배경 축을 참조 실행과 고정해 드리프트를 통제하라).
X1은 아직 실행되지 않았다(job 실행 중) — X1은 Claim D 선결을
하나도 닫지 않는다. 별도로 같은 세션에서 Claim E 선결 코드↔
로드맵 불일치 3건이 해소되고(커밋 `3f188bb`) 게이트 #157(도구
파일 버전관리 이관)이 완료됐으나(커밋 `4027257`), 이 둘은 코드/
도구 사실 등재이며 새 분석 결론이 아니므로 직전 세션이 세운
선례(2026-09-12(1차): "코드 사실 등재는 CONSENSUS rev 불필요")를
따라 이 문서에는 반영하지 않는다(`PROJECT_STATUS.md`·
`reports/paper/{CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP}.md`에만
등재). 상세 아래 §5-8(a) 追記·§3 항목190·191(신설)·177(追記).
이전: 2026-09-11(3) rev66 **(doc-steward — R2 true-dual
GPU correctness 트랙 등재, 새 성능 판정 0건·Claim D 등급
불변[미검증]·HE0·정책 순위·stake #1 전부 불변, 이 세션은 문서
등재분[GPU 0] — 트랙 자체는 오늘 0.12+0.16≈**0.28 GPU-h**
기지출[이 트랙 최초 지출])** — 2026-09-11 커밋 `02918e8`가
admission latch(`r2_admission_limited`) stale-True 버그를
수정했다(2026-07-24 사용자 결정으로 걸린 보류를 해제, 사용자
R2 복귀 결정). 재실행 job 907032(0.12 GPU-h)는 **FAIL** —
true-dual 두 boot 모두 split-prefill ownership race로
크래시했다(구현 사실). 경합 수정 커밋 `874873b`, 이어 판정
규칙을 TD 출력이 나오기 전에 사전 고정한 하네스 v2 커밋
`e16e93f`. job 907100(19:37–19:47 KST, ≈0.16 GPU-h, 아티팩트
커밋 `ea99191`)은 **PASS**했다.

claims-auditor 결과 감사(`workspace/engine-port/results/
r2_correctness/audit_r2corr_2026-09-11/VERDICT.md`)가 S16
순차+O8 단일-probe 중첩 프로토콜 한정으로 **`CONFIRMED(scoped)`**
— 무스코프(동시 부하[C 층] 포함 "같은 토큰")는 관측으로
**`REFUTED`**(C01·C10·C19 3/32 arm-분리 불일치, 원인 미확정,
TD 결함 귀속은 `NOT-YET-SUPPORTED`). 닫힌 Claim D 선결은
#5(cudagraph-ON 호환, scoped) 하나, 부분 해소는 #2(GPU
correctness, S/O 범위)뿐이다. #1(admission latch)은 코드
수정만 있고 FixedPolicy에서 그 경로가 한 번도 발화하지 않아
GPU 발화 관측은 이번에도 0이다. **Claim D 등급 영향 0(미검증
유지), 새 성능 판정 0건.**

등재 한 줄(판정서 §7.2, 문자 승계): *"R2 true-dual GPU
correctness: job 907100 PASS, `CONFIRMED(scoped)`, S/O 프로토콜
한정. 인용 금지 R2C-1…16과 필수 병기 P-1…7을 판정서에서 문자
그대로 승계한다. 새 성능 판정 0건, Claim D 등급 불변, HE0
불변."*

★**정정 추기**: 아티팩트 커밋 `ea99191`의 메시지 "since B8/O3
confirmed the realized split was D44"는 **R2C-9**로 정정한다
— 직접 근거는 `controller_decision` 텔레메트리(target=current=44,
60/60)이고 B8/O3는 표본 기반 검사라 근거로 부정확했다(커밋
자체는 재작성하지 않는다).

★★인용 금지 R2C-1…16(소재 = VERDICT §5) 요지: R2C-1(무스코프
"같은 토큰" 금지)·R2C-2("동시/서빙 부하에서 TD≡legacy" 금지)·
R2C-3(C 층 불일치를 "TD 결함"·"무해 노이즈" 양쪽으로 단정 금지)·
R2C-5(토큰 동치가 D44 실현을 확인한다는 주장 금지)·R2C-11
(스레드 안전성 검증 완료 주장 금지)·R2C-14(무스코프 "Claim D
증거" 금지) 외 전문·필수 병기 P-1…7은 VERDICT §5에 문자 승계.
인용 금지 총계 **116건**(기존 100+R2C 16, 트랙별 계수는 총계와
별개로 유지: Q-A 계보 80+QB 20+R2C 16).

★★신규 방법론 게이트 3건(#167–169, 기존 #1–166과 대조해 중복
없음) — **#167**(G-1, 진단 층 강등이 주장 스코프를 좁히지
않는다) · **#168**(G-2, 같은 이름 텔레메트리 필드가 arm마다
다른 술어로 채워질 수 있다) · **#169**(G-4, 워커 경로를 탔다는
것은 동시 실행의 증거가 아니다). 追記 3건(신규 번호 없음):
**G-3**(§3 항목70 追記, 동치 게이트의 검출력은 스코어러 변이
테스트로 보증되지 않는다) · **G-5**(§1-9·§3 항목130 追記,
파티션 실현은 "어느 계산이 그 분할 위에서 돌았는가"로 적어라)
· **G-6**(§3 항목115 追記, 검증 표적=기본 동작이면 실현 검사는
두 가설을 구별 못 한다).

★기존 불변 배너 전부 승계. 후속 실험 X1–X3(각≈0.16 GPU-h)·
하네스 결함 H1–H3은 **미실행·미승인**(사용자 판단 대기). GPU
지출 이번 0.28 GPU-h(트랙 최초 지출, longctx_conflict 트랙
누적 15.42 GPU-h와 별개). 정본 반영: `PROJECT_STATUS.md`
최상단 배너·"다음 실험 gate" 항목1–4 追記·"방법론 게이트"
#167–169 신설(+#1·#50·#95·#114 追記), `reports/paper/
{CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP}.md` Claim D/R2 절
갱신, `MEMORY.md` 포인터 갱신·`memory/slo-aware-scheduling-
track.md`[2026-09-11(3)]·`memory/deconfound-measurement-
lessons.md` 항목165–167 신설. 상세 아래 §5-8(a) 追記·§3 항목
187–189, `workspace/engine-port/results/r2_correctness/
{job_907032/, job_907100/, audit_r2corr_2026-09-11/VERDICT.md}`.

이전: 2026-09-11(2) rev65 **(doc-steward — Q-B′ 사전등록
규칙층+결과 감사[`audit_qb_rules_2026-09-11/VERDICT.md`]
`GO-with-caveats` 등재, 새 성능 판정 0건·arm 순위 0건·정책
순위 변경 0건·HE0 불변·stake #1 불변, GPU 0, 트랙 누적 **15.42
GPU-h 불변**)** — claims-auditor가 `PREREG_QB_LOOPGAIN_2026-
09-11.md`(751행, Q-B의 공통-λ 후계)를 규칙층+결과 감사 겸으로
심사했다: **死因 0·N1–N4 미발화·반전 0/23표면**(초안 14표면
재검+감사 추가 9표면). **등재 전 필수 수리 D1–D9**(전부 GPU 0,
문면·계산기 편집)**를 조건으로 "가(可)"** — D9(버전관리
미추적)는 git-committer 소관, 나머지는 원자료 문서에 이미
반영.

**명칭 변경 Q-B → Q-B′**("공통 λ에서 decode 평균 ITL 차의
노출·인구 합성 표준화 분해, 경로 cf 지정") — 원 Q-B("SM-split
액추에이터 자기상쇄 루프 이득")가 프로브 C에서 보고한 교락
수치(out=96 14.953×=`X`비4.998×체류비2.992, out=384
23.713×=5.194×4.565)는 **Little 항등식**(도착 로그 몫
59.5%/52.0%)으로 소진됨이 raw에서 독립 확인됐고, 공통-λ
설계 자체가 원 교락의 도착 채널을 구조적으로 끈다
(`dL/dD`가 Q-A `Δ_mean`의 재척도로 붕괴, 36/36 차이 0.0ms로
재현, 판정서 §3(c)). "루프 이득"·"액추에이터"·"자기상쇄"·
"되돌린다"는 인용 문장에서 **퇴역**한다 — 정적 arm 사이에는
되먹임 루프가 없다(QB-8).

**Stage 0**은 기존 원자료(Q-A 192+P7 36 bench, 228/228
cudagraph-ON·pdmux·flashinfer·`max_running_requests=48`·
homog6·`random_range_ratio=1.0`)에서 **GPU 0**로 계산했다.
유일한 신규 측정량은 클라이언트측 토큰 노출 계측기 `E`(decode
step 발사 시점에 다른 요청이 첫 토큰 전 상태인 토큰의 비율) —
검증: 시드 재구성 타임라인 2ms 이내 정렬 96.26–96.88%, 네 arm
모두 비노출 p95<노출 p05, 위약 최대 0.039ms(CI가 0을 배제하는
칸은 1/78뿐), 구간을 50ms 일찍 끊은 변이에서는 위약이 0.704ms
로 실패(⇒ 작동하는 검사임을 입증). `E`는 등록 `ρ`의 재진술이
아니다(ρ-대리 R² 0.529, corr(ΔE,Δρ) 0.667[36쌍]). **등재는
"Q-B′ 탐색적 계측 기록(사후 정의)"으로만** — 게이트#150형
방어 자산(실행 전 예보)이 없다(판정서 §3(a) 제약 6개 전부
준수: 모든 수치에 "탐색(사후 정의)" 표지·1차 경로는 "값을 본
뒤의 지정"으로 병기·부호 진술 0개 유지·Q-A 칸 CI는 등록
trace 조건부·명칭은 Q-B′·Stage 1을 실행해도 Stage 0은 탐색
지위에서 올라가지 않음).

1차 성분(경로 cf, 탐색·등록 trace 조건부): 39 pair-cell에서
`K@D` +0.08…+16.33ms·`S@D′` −0.10…−18.46ms이며 32/39칸에서
CI가 0을 배제(1시드 rung CI 선택과 무관). 분해는 경로 의존이다
— `G` 중앙값은 등록 층에서 cf 0.809/sf 0.410, 외삽이 전혀 없는
e-only 조건화에서도 0.815/0.516으로 남는다(차이는 외삽이 아니라
상호작용 `I`[39/39 음]에서 온다). **Stage 1(≈2.9 GPU-h)은
실행이 허가되나 저자·감사 모두 비권고**(하류 소비자 없음 —
QB-8·QB-9가 HE0·stake #1 사용을 막고, 등록 예측 0개라 확증도
구조적으로 살 수 없다). **미실행, GPU 0.**

★★**인용 금지 QB-1…QB-20**(문자 소재 = `PREREG_QB_LOOPGAIN_
2026-09-11.md` §12·판정서 §5.2, 전문은 정본에 복사하지 않고
소재만 가리킨다) — 특히: **QB-1** `G`(합성/공급 비, 경로 cf)를
1과 비교해 인용 금지, 이질 39칸의 풀 중앙값 0.809를 단일 수
"루프 이득"으로 인용 금지 · **QB-6** 모든 Q-B′ 수치 문장에
"탐색(사후 정의)" 표지 필수 · **QB-8** Q-B′로 HE0의 기전을
설명했다고 쓰거나 `G`를 "제어 루프 이득"·"액추에이터 이득"이라
부르지 마라 · **QB-9** λ·모양 간 `G`/`E`/`K` 비교로 stake #1
("최적 split 위치가 움직인다/안 움직인다")을 쓰지 마라 · **QB-13**
`Δ`(Q-A `Δ_mean`의 방향반전)의 부호 계수 인용 금지(N-1 문자
승계) · **QB-15** Q-B′를 원 Q-B("자기상쇄 루프 이득")의 답으로
인용 금지(위 Little 항등식 소진 참조). 필수 병기 ⓐ–ⓕ(ⓐ미처치
바닥 arm-무관 13.0064–13.0158ms·TTFT 0.8768–0.8785s · ⓑ
`|𝒜(λ)|`는 처치강도 순감소함수 · ⓒ저부하외삽노출 144/152
[94.74%] · ⓓ"탐색(사후 정의)" · ⓔQ-A 칸은 등록 trace 조건부
[P7 3칸 제외] · ⓕ경로 표지 "cf"). **인용 금지 총계 100건**
(Q-A 계보 80 + QB 20).

★★신규 방법론 게이트 4건(#163–#166, 판정서 §6 처분대로, 기존
#119–162와 대조해 중복 없음) — **#163**(G-α, 분해 성분을 그
대수적 주항으로 회귀한 R²는 "정보 내용"의 증거가 아니라 항등식
잔차의 크기다 — 게이트#9 계열 19번째 재발) · **#164**(G-β+G-γ
병합, 비고유[경로 의존] 분해에서 경로 지정의 방향 귀결은 대수로
정해질 수 있다 — 지정 전에 그 방향을 계산해 공개하고, 경로
의존을 "외삽" 탓으로 돌리기 전에 두 경로가 모두 지지되는 거친
층에서도 차이가 남는지 확인하라) · **#165**(G-ζ, 층을 세분하는
강건성·반전 시험은 지지 결손을 만들어 채움 규칙의 산물을
"민감도"로 보고하게 할 수 있다 — off-support 질량과 같은 층의
원자료 분포를 병보고하라) · **#166**(G-η, 인계된 질문 정의가
항등식으로 소진되면[Little: 도착 비×체류 비] 그 "정식 판본"은
다른 질문이다 — 이름을 바꿔 등록하고 원 질문의 소진을 명시하라,
Q-B→Q-B′ 사례). 追記 3건(신규 번호 없음): **#160**(G-δ 사례 —
코드의 금지 산출 선언[`does_not_produce`]과 실제 출력 키가
어긋날 수 있다, `qb_forecast.py`:482 vs :624–630) · **#159**
(G-ε 사례 — "모든 수는 계산기 JSON에서 기계적으로 옮겼다" 같은
출처 선언도 전수 검사 대상, §3.6 표에 정의가 섞여 있었음) ·
**#83**/교훈88(G-θ 사례 — 엔진 강제 합 108 아래의 표준화 반사실
[`M[D,D′]`]은 어느 할당에도 대응하지 않는다, QB-11). `CONSENSUS
§3` 대응: 신규 항목182(게이트#162)·183(#163)·184(#164)·185
(#165)·186(#166), 追記는 항목179·180·103.

★기존 불변 배너 전부 승계(HE0·정책 순위·gate #13/#16 "닫았다"
금지·switch-cost "닫았다" 금지·C2 인용정지(a)(b)·§1-24·게이트
#14 "닫았다" 금지·stake #1 구조 판정 — 이 판정서도 **어떤
게이트도 닫지 않는다**고 명시). ★직전 핸드오프 열린 항목5
(`CONSENSUS §3` 후보 항목182 미등재, 게이트#162 대응)을 이번
rev에서 **등재 처리**한다 — #162 자신이 "필요 시 다음
CONSENSUS.md 개정에서 재평가"를 조건으로 걸었고, 이 rev가 바로
그 개정이다.

GPU 지출 이번 0. 트랙 누적 **15.42 GPU-h 불변**(Q-B′ Stage 0은
GPU 0 계측, Stage 1 미실행). ★R2 쪽(job 907032 FAIL·true-dual
경합 수정 `874873b`·하네스 v2 `e16e93f`)은 재실행 결과가 오면
**별도 rev**에서 등재한다 — 이번 rev는 Claim D 행에 latch 수정
`02918e8` 완료(보류 해제, 사용자 R2 복귀 결정)라는 **코드 사실
한 줄만** 반영(성능 판정 아님). 정본 반영: `PROJECT_STATUS.md`
최상단 배너·"다음 실험 gate" longctx_conflict 행·"방법론 게이트"
#163–166 신설(+#159·#160 追記), `reports/paper/{CLAIM_EVIDENCE_
MATRIX,EXPERIMENT_ROADMAP}.md` Q-B′ 관련 절 갱신(등급 변경
0건), `MEMORY.md` 포인터 갱신·`memory/slo-aware-scheduling-
track.md`[2026-09-11(2)]·`memory/deconfound-measurement-
lessons.md` 항목161–164 신설. 상세 §5-6 追記·§3 항목182–186,
`workspace/engine-port/results/longctx_conflict/{PREREG_QB_
LOOPGAIN_2026-09-11.md, audit_qb_rules_2026-09-11/VERDICT.md}`.

이전: 2026-09-11 rev64 **(doc-steward — Q-A `REGRET`
캠페인[jobs 906504–906507] 완주 + 독립 결과 감사 등재, 새 성능
판정 0건·arm 순위 0건·정책 순위 변경 0건·HE0 불변·stake #1
불변, 문서 등재분[GPU 0], 캠페인 자체 **10.641 GPU-h** 기지출)**
— 캠페인 4/4 `COMPLETED 0:0`(main 192/192·포화 20/20·부팅
16/16·`SELFCHECK_PASSED` 4/4·manifest 4라운드 동일·등록 정합
192=192·교차검증 최대 5.847e-06, 벽시계 38,308s=10.641 GPU-h
[예산+2.3%], 운영점 cudagraph-ON 192/192).

claims-auditor read-only 결과 감사(`audit_qa_result_2026-09-11/
VERDICT.md`) — `qa_analyze.py` 미사용, raw에서 등록 정의 독립
재구현해 Δ행렬·CI·`sign_agree`·분산성분·모드·포화·makespan·
span **전 항목 4자리 일치**(불일치 0건). 해석 규율 준수 확인.
사실-보고 절 결함 9건(D1–D9) 중 **D1**(§15 #1이 σ_req-free
`Δ(d44,d54)`를 "6칸"으로 적었으나 §6.3(옳음)은 **8칸**[1·1·2·
1·2·2·3·3] — 자기모순)·**D2**(§13.2 `1.958×`·"변동≤1.6%"가
네 독법[`split_fired` 1.9683·`f_time` 1.9865·arm평균 1.9486/
1.9601] 어디서도 재현 안 됨)·**D3**(§15 #5가 `gap≥4ms` **항등식**
을 "작동하는 참인 주장"으로 서술 — §16이 문자 승계한 rev8 6-7과
자기모순, **게이트#9 18번째 재발**)은 등재 전 정정 필수, **D9**
(산출 8 라벨 `STRUCTURALLY VACANT[대상 부재]`는 과잉 — 정확
처분은 "미이행, 사유: rev5가 보간 기저를 폐기해 등록 기저가
남지 않음")는 라벨 강등 필수. **전부 원자료 문서에 이미 반영·
커밋됨**(`bc0033c`, 2026-09-11, D7[도구 미커밋]도 이행) —
doc-steward는 정본에만 반영한다.

**정본 등재 가부 = 조건부 가(可) — "계측 기록"으로만**(감사
판정서 §9, 조건 전부 충족: D1·D2·D3 정정 + D9 라벨 강등 +
도구/결과 JSON/결과 MD 커밋). 아래는 판정서 §9-1·§9-2·§9-3을
**그대로** 옮긴 것이며 doc-steward가 새로 만든 해석·판정은
없다.

★★**§9-1 정본 가능 10건**: ① 캠페인 완주 통계·**10.641 GPU-h**·
cudagraph-ON 192/192 ② 등록 estimand(쌍 페어드 차 행렬 72칸/
288[칸,추정량]) 전수 산출, 등록 허가 `sign_agree=4`는 **어느
칸에서도 발화하지 않음**(무순서 36칸 최대 3, 단 2칸이며 그
2칸도 대칭 진단에서 2로 내려간다 — rev6이 제출 전에 문자로
적어 둔 결과) ③ ⛔이 결과를 "효과가 없다"·"차이가 관측되지
않았다"로 옮겨 적는 것은 금지(rev8 6-1 문자 승계) ④ 허가
미발화의 지배 원인은 이 캠페인 안에서 이중계상 항이 아니라
**네 추정량 사이의 실제 부호 불일치**다 — 무순서 36칸 중
**17칸**에서 두 추정량이 각각 CI로 0을 배제한 채 반대 부호이며,
`σ_req`를 빼면 **22칸으로 늘어난다** ⑤ `n_boot=4`(df=3)에서
**`σ_boot`를 분해하지 못한다**(양수 5·미검출 59·퇴화 43,
인용 가능은 **비퇴화 상한 21건[0.03–1.40%]**뿐, ⛔"부팅 효과
없다" 금지) ⑥ 계측 건전: 도착 창 예보 135.76–158.82s ↔ 관측
135.81–158.98s, 상대오차 평균 **0.2236%**. `max_running_
requests=48` **비구속**(최대 14.311) ⑦ d92 `μ_p` 갱신: 0.1885
(n=1) → **0.1834±0.0002**(n=4, −2.7%). **격자·`ρ`는 등록값
0.1885로 수행됐고 바뀌지 않았다** ⑧ d16/d44/d54 셀의 **144/
152(94.74%)**가 저장소 미측정 `X` 영역 아래(스코프: ctx=8192·
arm 태그) — 가치이자 한계, 검정력 예보 전부가 그 영역에서
외삽 ⑨ 미처치 바닥은 arm-무관: **13.0064–13.0158ms(0.072%)·
TTFT 0.8768–0.8785s(0.20%)**. rev6 6-8 인용 수치는 선행 자료
값이고 이 캠페인 TTFT 바닥은 그 범위 아래 ⑩ 등록 축(P)과
진단 축(R)에서 **144 점추정 중 49건(34.0%)** 부호 반대(갈릴
수 있는 108건 중 **45.4%**) ⇒ 추정량 축은 이 estimand에서
답을 바꾸는 자유 표면이다.

★★**§9-2 정본에 쓸 수 없는 문장(N-1…N-12, 문자 그대로 승계,
소재 = 판정서 §9-2·`RESULT_QA_REGRET_2026-09-11.md` §16) —
총 인용 금지 **80건**(rev1–8 68 + 이 결과 감사 12)**:

> **N-1.** ⛔`Δ` 행렬에서 어떤 arm 순서도 꺼내지 마라. 단독
> 추정량 행의 0 배제(68/144)를 arm 비교로 인용 금지 — 무순서
> 36칸 중 **17칸**에서 두 추정량이 0을 배제한 채 반대 부호다.
> 등록 허가는 **0칸 발화**.
> **N-2.** ⛔"최대 부호 일치는 3"조차 자에 의존한다 — 그 2칸은
> 전부 1시드 rung이고 대칭 진단에서 2다. 1시드 rung을 2시드와
> 같은 자로 비교 금지(rev8 6-5).
> **N-3.** ⛔`sign_agree = 4`를 "통과할 수 있었던 문턱"으로
> 서술 금지(rev8 6-2).
> **N-4.** ⛔이 캠페인의 σ_req-free 결과를 "rev8 판정서가
> 틀렸다"·"서사가 바뀐다"로 쓰지 마라. 그 투영은 판정서 자신이
> **P7 부하·모양 A·`homog6`·N 재표집 한정**으로 스코프했고
> 게이트 #32는 **양방향**이다. 쓸 수 있는 것은 *"그 투영은
> 이 캠페인으로 전이되지 않는다"*까지.
> **N-5.** ⛔같은 `λ`의 arm들은 처치 강도가 맞춰져 있지 않다
> (`ρ(d92)/ρ(D) = μ_p(D)/μ_p(d92)` 항등식 **4.754×**; λ=0.09
> 에서 0.110 ↔ 0.512). **`Δ` 행렬의 어떤 칸도 "split만 다른
> 비교"가 아니다.** `|𝒜(λ)|`은 처치 강도의 **순감소 함수**.
> **N-6.** ⛔`Δ_ttft`의 d92 칸을 독립 관측으로 인용 금지
> (rev6 6-12).
> **N-7.** ⛔`gap` 최솟값·"`gap<4` 0건"을 측정 결과로 인용
> 금지 — **항등식이다**(rev8 6-7).
> **N-8.** ⛔route B의 `w`·`f_time`·`1.958×`를 rung별 처치
> 강도로 인용 금지(rev8 6-10). **추가**: §13.2의 인용 범위와
> `1.958×`·"변동 ≤1.6%"는 어느 독법에서도 재현되지 않는다 ⇒
> 정정 전 그 절의 어떤 수도 인용 금지.
> **N-9.** ⛔산출 8을 "LOO를 통과했다"로 읽지 말고 "구조적으로
> 대상이 없다"로도 쓰지 마라 — **미이행**이며 사유는 "rev5가
> 보간 기저를 폐기". 선행 `RESULT_QA_LADDER_LOO`는 같은 시험을
> **`VOID`**로 자기 판정했다.
> **N-10.** ⛔stake #1은 어떤 판본으로도 열리지 않는다(양방향
> 금지, 교훈 88).
> **N-11.** ⛔P7·프로브 C·Step 1의 `σ`·`r_itl`을 이 캠페인으로,
> 또는 역방향으로 옮기지 마라(게이트 #32 양방향).
> **N-12.** ⛔rev1–rev8 인용 금지 68건 전부 유효(§16 문자
> 승계, 68/68 원문 대조 완료).

★★**§9-3 기존 기재 변경 3건**: `μ_p_ref(d92)` 인용처에
**`0.1834±0.0002(n_boot=4)` 병기**(격자·`ρ` 정의는 0.1885
불변) · rev6 6-8의 미처치 바닥 TTFT 범위 인용처에 *"선행 자료
값이며 이 캠페인 실측은 0.8768–0.8785s로 그보다 낮다"* 병기 ·
**"새 성능 판정 0건·arm 순위 0건·정책 순위 변경 0건·HE0
불변·stake #1 불변"이 감사 전수 확인으로 참**임을 등재.

★★**GPU 장부 갱신**: 트랙 누적 **4.78 → 15.42 GPU-h**(이
캠페인 10.641 완주분 가산) — 이 트랙 **최초의 완주된 캠페인**.

★★**신규 게이트 4건(#158–#161, 판정서 §11 G-a/G-b/G-c + 메인
세션 발의 1건, 기존 #119–157과 대조해 중복 없음)**: **#158**
(G-a, 절 폐기 시 그 절을 입력으로 쓰는 산출 목록 항목이 고아로
남을 수 있다 — 폐기는 산출 목록까지 전파 확인해야 한다. rev5가
rev2 §2.4를 폐기하며 산출 8을 남겼고 감사 3회를 통과, 교훈89의
산출-목록 판본) · **#159**(G-b, 결과 문서 요약 표가 본문 절과
다른 수를 실을 수 있다 — 요약 표는 본문에서 기계 파생하거나
교차 대조 자기점검을 넣어라. D1: 8칸↔6칸) · **#160**(G-c,
인용 금지를 문자 승계해 놓고 같은 문서의 다른 절이 그 금지
대상을 "참인 주장"으로 재긍정할 수 있다 — 승계 목록과 본문
주장의 술어 대조 필요. D3, 게이트#9의 18번째 재발) · **#161**
(메인 세션 발의: 요약에 쓴 통계의 출처 표본이 요약이 주장하는
전체 표본이 아니라 부분[예: 라운드 1개]일 수 있다. D2의
`1.958×`가 실제로는 4라운드 중 라운드 1 단독 값이었음 — G-b
[#159]와 인접하나 판정 대상[개수 불일치 vs 출처 표본 불일치]
이 달라 별개 유지). 전문 §3 항목178–181.

★기존 불변 배너 전부 승계(HE0·정책 순위·gate #13/#16 "닫았다"
금지·switch-cost "닫았다" 금지·C2 인용정지(a)(b)·§1-24·
게이트#14 "닫았다" 금지·stake #1 구조 판정 — **감사가 전수
확인**). 상세 §5-6 追記·§3 항목178–181,
`workspace/engine-port/results/longctx_conflict/{RESULT_QA_
REGRET_2026-09-11.md, audit_qa_result_2026-09-11/VERDICT.md}`.

이전: 2026-09-10 rev63 **(5차 세션, doc-steward — Q-A rev8·
rev9 "실행 중" 분석 정의 등록 + rev8 판정서 등재, 새 성능 판정
0건·arm 순위 0건·정책 순위 변경 0건·HE0 불변, GPU 0)** — 캠페인
(jobs 906504–906507, PENDING/RUNNING)이 도착하기 전에
result-analyst가 분석기(`probes/qa_analyze.py`)를 작성하다가
**4추정량(`pooled_p95`·`median`·`mean`·`trim10`)이 어느 배열의
범함수인지 rev7까지 문면에 없었다**는 것을 자기점검(`qa_analyze_
selfcheck.json`)으로 발견했다 — 미등록 축 R(요청별 `itl95`)에서는
캠페인의 유일한 등록 허가 `sign_agree=4`가 3쌍×3 N **전부**에서
발화하지만, rev6/rev7이 실제로 쓴 등록 축 P(풀링 토큰 ITL)에서는
**한 번도 발화하지 않는다** — 즉 rev7 제출 시점까지 축 자체가
`N2`급 자유 표면이었다.

**rev8**(`audit_qa_rev8_2026-09-10/VERDICT.md`) **`GO-with-
caveats`(死因 0·반전 0/10표면)** — A1이 `PRIMARY_AXIS := 풀링
토큰 ITL 배열`을 등록해 이 표면을 봉인했다. **사후 선택이
아니라 정합성 복원**(3+1갈래: ① rev7 §2·rev6 §1(d)의 연역
[`mean`은 균일성으로만 덮임] ② ★rev6 §3이 제출 전에 적어 둔
예보 12값 자체가 축 P의 값 ③ 이해상충 방향이 반대[A1이 **자기
캠페인의 허가를 죽이는 쪽**을 골랐다] ④ 시각순서[자기점검
18:16:42 < 첫 bench 18:17:49 < rev8 18:22:08]). ⚠️단 그 대가로
`Δ(d44,d54)`에서는 rev8 자신이 이중계상이라 인정한
`σ̂_req²/8` 항 하나가 허가를 단독 결정한다(빼면 4/4, 넣으면
2/4–3/4).

**rev9**는 판정서 처방 P2–P5(전부 비용 0·GPU 0)를 이행한다:
코드에만 있던 분석 상수 4건(`σ̂_req` **페어드** 재표집·
부트스트랩 `B=10000`/seed 1·모드 **값 정렬**·`UNTREATED_TOL=
1.10×ITL_SOLO`)을 **현재 구현 그대로** 등록·1시드 rung 대칭
진단 병기(등록식 불변)·등록 산출 7 구현·**rev8 erratum 3건
정정**(§A3 "3.5–3.9배"는 반폭÷SE **단위 오류**, 옳게는 SE
기준 1.06–1.22×[`median`@`Δ(d44,d54)`만 4.33×] · CI 상단
전정밀도 1.713666[rev8의 1.71373은 SD 재반올림] · 표 열이름
`pooled_p95` 행 부정확).

★★**승계 인용 금지 총계 68건**(rev1–rev7 55건 + rev8 판정서
13건, 전문은 옮기지 않는다 — 소재만 `PREREG_QA_REGRET_
REV{1..7}_2026-09-10.md`·`audit_qa_{rules,rev3,rev4,rev5,rev6}_
2026-09-10/VERDICT.md`[55건]·`audit_qa_rev8_2026-09-10/
VERDICT.md` §6[13건]). 문자 그대로 승계할 핵심 3건: ⓐ 부호
진술을 못 해도 "효과 없음"으로 쓰기 금지(원인이 쌍마다 다르다)
ⓑ `sign_agree=4`를 "통과 가능했던 문턱"으로 쓰기 금지(등록
투영 9칸 전부 ≤3/4) ⓒ 1시드 rung의 `sign_agree`를 다른 rung과
같은 자로 비교 금지(A2가 反보수, 최소 여유 0.25% < MC 오차
0.7%).

★★신규 방법론 게이트 8건 등재(#149–#156, rev8 판정서 §8의
후보 α–ι 9건 중 ε 1건은 기존 #130에 사례 追記) — 최고 전이가치
3건: **#149**(α, 추정량 이름 등록≠추정량 등록 — 어느 배열의
범함수인가가 판정을 뒤집는다) · **#150**(β, 사전등록의 자기
예보 수치가 미등록 정의를 사후에 특정한다 — 방어 자산) ·
**#151**(γ, 실행 중 분석 정의 수정은 허가를 여는/닫는 쪽인지
수치로 먼저 보고하라). 전문 §3 항목169–177(+항목150 追記).
★★★도구 파일 버전관리 밖 등재(신규 게이트 **#157**):
`/scratch/ehmoon/whlee/.claude/agents/claims-auditor.md`(63→109
줄, SHA-256
`47e800cf6b663752730c492137f06cab7ede58d29c38dea6f55211656835ae02`
— **2026-09-11 doc-steward 追記**: 경로 1줄 정정(존재하지 않는
`workspace/engine-port/reports/CONSENSUS.md` → `reports/
CONSENSUS.md`), 규칙 내용 불변. 새 SHA-256 =
`e7c2dedfe53527a84a0990c50607135d9ba4200d85a151f919aa7f81e7ed93b8`)
가 있는 워크스페이스는 git
저장소가 아니다 — 오늘 커밋 `d869751`·`e2c2ba1`에 이 파일이
들어갈 수 없었다(교훈 항목97의 뒷면: 도구는 고쳐졌으나 그 수정이
버전관리에 없다). 캠페인 결과·기대는 이 세션도 **0건**(트랙
누적 4.78 GPU-h 불변). ★기존 불변 배너 전부 승계(HE0·정책
순위·gate #13/#16 "닫았다" 금지·switch-cost "닫았다" 금지·C2
인용정지(a)(b)·§1-24·게이트#14 "닫았다" 금지·stake #1 구조
판정). 상세 §5-6 追記·§3 항목169–177,
`workspace/engine-port/results/longctx_conflict/{PREREG_QA_
REGRET_REV8_2026-09-10.md, PREREG_QA_REGRET_REV9_2026-09-10.md,
audit_qa_rev8_2026-09-10/VERDICT.md}`.

이전: 2026-09-10 rev62 **(4차 세션, doc-steward — `longctx_
conflict` Q-A 트랙 rev2→rev7 규칙층 감사 계보 전체 등재 + 캠페인
제출 반영, 새 성능 판정 0건·arm 순위 0건·정책 순위 변경 0건·HE0
불변, GPU 0[이번 세션 문서 등재분])** — Q-A(고정 split의 regret
프론티어, 쌍 페어드 차 행렬 estimand)가 **이 트랙 최초의
`GO-with-caveats`**를 받았다. 계보: rev2(`.../longctx_conflict/
audit_qa_rules_2026-09-10/VERDICT.md`) `NO-GO`(N2, 반전5건 —
실행상한이 셀 실행 자격을 난수[`span_factor`]의 함수로 만듦,
트랙 계열 누적 18연속) → rev3 `NO-GO`(반전3건 — 포락선 정의역이
측정량, 반전 1.52→**25.52ms**[16.8×]) → rev4 `NO-GO`(반전3건 —
`min`이 고르는 기준 arm이 추정량의 함수[argmin `pooled_p95`=d54
vs `median`=d16], 시드 동결이 rung-앨리어스 편향으로 전환
[σ_seed/σ_boot 3.30×]) → rev5 `NO-GO`(반전1건 W1세다리 —
`c_valley`의 유도규칙 ↔ `{14,16,18}` 격자가 반대 라벨) →
**rev6 `GO-with-caveats`(死因0·반전0/6표면)** — W1이 실제로
죽음(`gap<4ms` 게이트는 정의상 항등식이라 발화 불가하나 d92는
미등록 제3경로로 여전히 배제돼 결과 불변) → rev7(제출 판본,
T1–T6 문면 수리, 측정 계획 변경 0). ★★**"N연속 `NO-GO`" 장부는
rev6에서 끊긴다** — 단 **결정 규칙 6개를 유지한 채 반전 시험을
통과한 첫 설계**이지 P7식 "결정 규칙 0개로 우회"가 아니다.
**캠페인 제출·결과 없음**: `probes/qa_regret.sbatch`, jobs
**906504–906507**, 승인 예산 **≈10.1 GPU-h**(Stage A 폐지로
10.4→10.1), **PENDING·완료 0/4·결과 0건**(트랙 누적 4.78에
미가산). 계측 자산 3건 승계(`span_factor`·`X` 예보식·
`RESULT_QA_LADDER_LOO`[형식상 PASS·판정 `VOID`]). 정본 정정
3건: rev4 §3-C "d92 전 arm 미처치 모드 수렴"은 미측정 · rev6
§2-(1) "d92 좁은 이봉"은 거짓(d92는 단봉) · 게이트#117은 페어드
`Δ` estimand에 비전이(R² 0.116/0.130). 필수 병기 3종: ① 미처치
바닥 arm-무관(median-ITL 최소 13.016–13.079ms·최소TTFT
0.883–0.903s, 기전 §3 항목26) ② `|𝒜(λ)|` 처치강도 순감소함수
③ 저부하 외삽노출 18/19셀. stake #1 구조 판정 불변. 신규
방법론 게이트 30건(§3 항목139–168, `PROJECT_STATUS.md` #119–
#148, 원후보 35건을 중복 5쌍 병합). 상세 §3 항목139–168·§5-6
追記, `.../longctx_conflict/{PREREG_QA_REGRET_2026-09-10.md,
PREREG_QA_REGRET_REV{3,4,5,6,7}_2026-09-10.md, audit_qa_rules_
2026-09-10/VERDICT.md, audit_qa_rev{3,4,5,6}_2026-09-10/
VERDICT.md}`.

이전: 2026-09-10 rev61 **(3차 세션, doc-steward — 정본 번호
불일치 확정 정리, 새 성능 판정 0건·등급 변경 0건·GPU 0)** —
"저장소가 같은 진단을 두 번 냈는데 정본이 안 바뀌면 도구 규율
실패"라는 교훈이 **게이트 #14(§3 항목27)**와 **"게이트 #18"/
"항목18"**이라는 두 라벨로 병존해 온 것을 확정 정리 — 사실
확인 결과 **정본 번호는 오직 #14/§3 항목27뿐**이다(실제 게이트
#18="과부하 arm 비교는 시스템 상수가 아니다"[§3 항목32], 실제
§3 항목18="자기가 검증하려는 코드를 복사한 게이트는 항등식"
[게이트#9 계열] — 둘 다 이 개념과 무관한 별개 교훈으로 이미
점유돼 있었다). 오인용의 근원은 `memory/deconfound-measurement-
lessons.md`(장기 메모리)의 **제3의 독립 내부 순번**(그 파일
자체 1–117)에서 이 개념이 우연히 그 파일 자신의 18번째 항목과
일치했던 것이 `CONSENSUS.md` §3의 항목18과 혼동된 것. 전수
grep 조사로 §3 항목27·58·59·69·117·123·135 및
`PROJECT_STATUS.md` "방법론 게이트" #40·#49·#97·#101·#103·#115
서술과 `MEMORY.md`·양쪽 memory topic 파일의 재발 사례를 모두
찾아 원문은 보존한 채 오인용 정정 태그를 追記했다(각 사례의
"정본이 이미 가진 진단이 흡수·조회되지 않았다"는 판정 자체는
유효, 바뀐 것은 번호 표기뿐). §3 머리말에 두 번호 축
(`PROJECT_STATUS.md` "게이트 #N" ↔ 이 섹션 "§3 항목M")의 대응
규칙을 명문화하는 안내문을 신설했다. 상세 §3 머리말·항목27
追記. ★**새 성능 판정 0건 · arm 순위 0건 · 정책 순위 변경 0건 ·
HE0 불변.**

이전: 2026-09-10 rev60 **(2차 세션, doc-steward — 연구 규율
변경 반영, 성능 판정 아님·GPU 0)** — 사용자 결정(2026-09-10)으로
규칙층 적대 감사(사전등록 설계 심사)의 차단 기준을 **"자유
표면이 존재한다"에서 "그 자유도가 등록 판정을 실제로
뒤집는가"(반전 시험)로 전환**하고, 등급에 **`GO-with-caveats`**
(死因 0·등록 caveat ≥1, 실행 승인 — 선례 gate #13 rev3)를
부활시켰다. 배경: `longctx_conflict` 트랙 계열 규칙층 감사
**17연속 `NO-GO`**(통과한 유일한 설계는 결정 규칙을 0개로 만든
순수 계측) 이후 `handoff-report/session_handoff_2026-09-10.md`
"열린 항목" #3의 "감사 프로세스에 정지 조건이 없다" 진단을
사용자가 채택. **도구가 이미 고쳐졌다**: `.claude/agents/
claims-auditor.md`에 "## 규칙층 감사 (사전등록 설계 심사) —
등급과 차단 기준" 절 신설(63→109줄, 반전 시험 절차 + `GO`/
`GO-with-caveats`/`NO-GO`[N1–N4] 판정 기준 인코딩) — **교훈
항목97**(게이트 등재돼도 도구가 안 고치면 재발, 게이트#14의
4번째 재발)의 직접 적용. **남는 위험**: 반전 계산 자체가 새
자유 표면이 될 수 있다(`PREREG_P6_ITL_ORDER` 판정서 전례, 자유
표면이 사전등록 예측 자신·그 정의역으로 한 층 위로 올라감) —
도구 절이 "반전 계산에 쓴 원자료·격자·추정량을 명시하라"로
방어했으나 완전 해소 아님. **이 변경은 제1원칙(정책 주장은
반드시 서빙 실증)·기존 confound 카탈로그·인용 금지 목록·HE0를
전혀 건드리지 않으며, 기존 17연속 `NO-GO` 판정들을 소급
재판정하지 않는다**(그 死因들이 새 기준에서도 `NO-GO`였을
것이라는 서술은 검증되지 않았으므로 쓰지 않는다 — "소급 적용
없음"만 참). 신규 게이트 §3 항목138(#118). ★**새 성능 판정 0건 ·
arm 순위 0건 · 정책 순위 변경 0건 · HE0 불변 · GPU 0.** 상세 §3
항목138, `.claude/agents/claims-auditor.md`,
`handoff-report/session_handoff_2026-09-10.md` "열린 항목" #3.

이전: 2026-09-10 rev59 **(1차 세션, doc-steward, Step 1[job 905958]+
P7[job 905994] 계측 반영)** — `longctx_conflict` 트랙 계측 2건,
**전부 순수 계측**. Step 1(0.244 GPU-h, `pdmux_homog6.yml` D=54
추가, `BOOT_OK` 4/4)이 死因 Y4(공통 `W` 실현 불가)를 arm 집합
수리로 닫음 — `μ_p` 0.9143/0.6666/0.5772(d54)/0.1885, 등록 규칙
`W=0.491`·`ρ=0.537/0.737/0.851`·도착 창 183.3s 전 arm 동일. 라벨러
정정: `mu_p_spread=4.849×`는 부팅한 4 arm 전부에서 계산돼 목표가
가리키는 양이 아님 — P7 등록 집합 `{16,44,54}`는 1.584× PASS.
P7(2.606 GPU-h, 12/12부팅·36/36·12/12, 교차검증 최대 2.66e-06)이
이 트랙 최초 자기 워크로드 부팅간 분산 계측 완주 — **`σ_boot`는
`n_boot=4`(df=3)에서 분해 안 됨**(3arm×2지표 전부 분산성분 원값
음수→0클립=**미검출**), 산출물은 F-검정 95% 상한: `itl95`
2.6–3.2%(부하보정 2.7–3.0%)·`μ_p` 2.4–6.1%. ★★★후속 설계를
바꾸는 발견: **`σ_seed`는 잡음이 아니라 부하다** — 시드별 실현
도착률 폭 1.50×가 `L_decode` 산포를 R²=0.95–0.99로 설명(잔차
1.6–4.2%로 붕괴) ⇒ 검정력 계산엔 `span_hat`을 공변량으로 넣어야
하며 `RESULT_RULEPOWER §7`·부록A의 `SIG_BOOT` 검정력 표에 직접
걸린다(수치 수입은 게이트#32로 금지, 방법론만 적용). `span_hat`
복원식이 독립 표본 36건에서 평균 |오차| 0.207%(12셀 0.077%와
합쳐 두 캠페인 48표본 검증). 신규 인용 금지 3건(TTFT 확률지배는
관측 사실일 뿐·`L_decode` σ_boot 상한 "0.0%"는 퇴화·"부팅 효과
없음" 주장 금지). stake #1은 여전히 구매 불가로 종결 상태
유지(변경 없음) — 후계 질문 Q-A·Q-B가 이제 검정력 계산 가능.
신규 게이트 §3 항목136–137(#116–117). GPU 지출 이번 **2.850
GPU-h**(트랙 누적 ≈**4.78 GPU-h**) · **새 성능 판정 0건 · arm
순위 0건 · 정책 순위 변경 0건 · HE0 불변.** 상세 §3 항목136–137·
§5-6 追記. `workspace/engine-port/results/longctx_conflict/
{RESULT_S1_ARMFIX_2026-09-09.md, RESULT_P7_ITL_SIGMA_2026-09-10.md,
PREREG_P7_ITL_SIGMA_2026-09-09.md}`. 근거 커밋 `7cd2d3f`·`b3b8b91`.

이전: 2026-09-09 rev58 **(2차 세션, 같은 날 연속,
doc-steward)** — `longctx_conflict` 트랙 GPU 계측 프로브
1건(프로브 C, job 905835, **1.11 GPU-h**, 12/12셀) + 규칙층
사전등록 3판본(`PREREG_SWEEP` rev1·rev2·`PREREG_P6_ITL_ORDER`)
**전부 `NO-GO`**(트랙 계열 누적 **17연속**) + ★★**stake #1 구조
판정**(공통-`W` 설계로는 답 불가 — 스코프 선언) + ★★**선행연구
사실**(`muxwise/{sharegpt.yml,loogle.yml}`가 이미 워크로드별
SM 분할표를 출하) + 계측 자산 2건 승계(`L_decode_exact`·
`span_hat`) + 정정 3건 + 신규 방법론 게이트 후보 11건 **전부
등재**(§3 항목124–134) + ★게이트 #115 신설(§3 항목135, 전사
누락 자체를 교훈으로) + 사실 정정 2건. GPU 지출 **1.11 GPU-h
(트랙 누적 ≈1.93 GPU-h) · 새 성능 판정 0건 · arm 순위 0건 ·
정책 순위 변경 0건 · 등급 변경 0건 · HE0 불변.**

★★**정정(같은 세션, doc-steward 자기 정정)**: 이 rev58은 최초
게이트 #104–106·#111–114 **7건만** 등재해 기록됐다 —
`audit_sweep_rev2_2026-09-09/VERDICT.md`로 판정서를 옮기며
"신규 방법론 게이트 후보 4건(#107–110)" 절이 메인 세션 전사
과정에서 누락돼 있었기 때문. 원인 확인·원문 복원 후 **#107–110
도 등재**했고, 이 전사 누락 자체를 **게이트 #115**로 신설했다.

**(A) 프로브 C `CAPACITY`(job 905835, 1.11 GPU-h, 12/12셀)**:
R1 `KNEE_BRACKETED` 3 arm 전부 통과. **R2 `P_C1`(out=96 max
`L_decode`<3.0) `REFUTED`**(max=3.974) — *"`R`이 decode 인구
천장을 정한다"*는 반증. R3 `P_C2`(out=384) `SUPPORTED`(max=
22.826). R4 `MODEL_HOLDS`는 통과했으나 **대수적 항등식**(모형
검증 아님). R5 `MU_P_D16` MEASURED 0.9331 req/s(오차 0.7%).
★**후보 교락(미감사)**: 자기 포화점에서도 decode SM을 덜 받은
arm이 `L_decode`가 더 크다(14.9×/23.7×) — 공급↓·수요↑가 같은
방향으로 겹친다. ★★정정 배너: `RESULT_CAPACITY_PRECOMP §3·
§4.1·§4.2` **철회**(§1·§2·§4.3·§4.4는 유효).

**(B) 규칙층 3판본, 전부 `NO-GO`**: `PREREG_SWEEP` rev1(死因5
[W1–W5]·차단13, 누적15연속) — `ARGMAX_MOVES`가 이미 측정된
ITL95 표의 함수(게이트#9 15번째 재발)·절벽회피=답선택(死因
W2)·`n=6`이 부팅 아니라 시드(死因W3). 부록A: 감사 헤드라인
2건 미재현(**인용금지**)이나 등록 운영점 1·2위차 0.5%p로
`NO-GO` 강화. rev2+`PREREG_P5`(死因6[X1–X6]·차단16, 누적
16연속) — `T1 REDUCIBLE`이 §0 두 단조성 전제의 연역(死因X1),
격자 4모서리가 새 문턱(死因X2), `N` 제약의 RNG 모형 불일치
근거가 **존재하지 않음**(死因X6, 철회). `PREREG_P6_ITL_ORDER`
(死因7[Y1–Y7]·차단13, 누적17연속) — E1·E2가 rev2 §0의 전제
그 자체(死因Y1, 메인 세션 독립재현 E1 16/16 만장일치), E2
정의역 `𝒯`가 9판본 중 6판본 공집합(死因Y2), 공통 `W` 처방이
자기 제약과 양립불가(死因Y4, **처방자도 함께 죽음**).

**(C) ★★stake #1 구조 판정(스코프 선언 — 반증 아님)**: *"최적
static split 위치가 워크로드 모양에 따라 움직이는가"*는 **이
기판의 공통-`W` 설계로는 답할 수 없다** — `prefill SM+decode
SM=108`이 엔진 강제라 `μ_p(D)`와 `itl(·,D)`를 분리 불가, 두
단조성이 상쇄가 아니라 **보강**하므로 순서 역전이 구조적으로
도달 불가(교훈 항목88). 독립 근거 2건(`audit_p6_rules` Y1-(f)·
venue-strategist "조건부 결정적"). ⚠️"장문에서 최적점이 안
움직인다"는 즉시 게이트 위반 — "구매 불가"로만 서술.

**(D) ★★선행연구 사실**: 저장소 내 `workspace/engine-port/
external/muxwise/{sharegpt.yml, loogle.yml}`가 **같은 하드웨어·
엔진에서 워크로드별로 다른 SM 분할표를 이미 출하**한다 —
ShareGPT `sm_group_num:8`·`decode_bs=1`→decode 20 SM, LooGLE
`sm_group_num:5`·같은 조건→decode 52 SM. `decode_bs_threshold`
필드가 분할점이 decode 배치에 따라 이동함을 인코딩 ⇒ stake
#1의 긍정 답은 최근접 선행이 이미 전제·배포 중.

★★**정정 追記(2026-09-10, 2차 세션, doc-steward, 두 yml 직접
재확인)**: 위 "같은 하드웨어"는 **틀렸다**. `sharegpt.yml`
(`sm_group_num:8`, 6행 `[112,20,1][104,28,5][96,36,10][80,52,15]
[64,68,20][56,76,25]`)과 `loogle.yml`(`sm_group_num:5`, 3행
`[80,52,1][64,68,5][56,76,10]`) **전 행이 `prefill_sm+decode_sm
=132`**다 — H100/H200급 132-SM 다이 대상이며 **우리 A100 108-SM
기판이 아니다.** 승계되는 것은 **구조적 사실뿐**이다: 최근접
선행이 워크로드별로 다른 SM 분할표를 출하하고
`decode_bs_threshold` 필드로 "분할점이 decode 배치에 따라
이동"을 자료구조에 인코딩한다는 것 — **SM 수치(decode 20 vs
52)는 132-SM 다이의 값이라 우리 108-SM 격자(`D∈{16,44,54,92}`)와
비교·이식 금지.** ★★**게이트 #14/#18 사례(신규 번호 없음)**: 이
표(loogle 3행 포함)는 **2026-08-28** `reports/impl_vs_external_
pdmux_2026-08-28.md` §2.5–2.6에 **이미 문서화**돼 있었다 —
정본이 12일간 흡수하지 않다가 2026-09-09에 "선행연구 발견"으로
재기록됐다(§3 항목27 追記 참조). `reports/paper/
venue_positioning.md` §5(2026-09-10 1차 세션, 이미 이 caveat
반영)·`CLAIM_EVIDENCE_MATRIX.md:264`·`PROJECT_STATUS.md`도 동일
정정 반영.

★★**註記(2026-09-28, doc-steward)**: 위 (D)·정정 追記가 인용하는
`workspace/engine-port/external/muxwise/{sharegpt.yml, loogle.yml}`
경로는 **이 저장소에 존재하지 않는다**(`external/` 디렉터리 자체가
없음, `reports/audit/2026-09-28_contributions/AUDIT_1_prior_art_and_arm_2026-09-28.md`
"출처 결함" 절). 유일한 사본은 저장소 밖 `~/Experiments/muxwise/
sglang-slo_config/{sharegpt,loogle}.yml`이며 그 **출처는 미검증**
(`reports/audit/2026-09-22_scope_lineage/REPORT.md:339/349` — 로컬
아카이브가 `~/Downloads/muxwise.zip`에서 왔고 sglang v0.5.3rc0
기반이라는 것만 확인됨, 공식 배포 여부는 미확인). 위 표의 **파일
내용 자체**(필드·수치·행 수)는 그 아카이브를 직접 읽어 검증됐다
(REPORT.md §3.1–3.2, `CLAIM_EVIDENCE_MATRIX.md` 대응 항목) —
검증되는 것은 **내용**이고, **출처(제공자·정본성)는 검증되지
않았다**. 이 구분을 무너뜨려 "저장소 내 1차 증거"로 재서술하지
말 것.

**(E) 계측 자산 2건 승계**: `L_decode_exact`(Little 적분형,
구간 부과 아티팩트에 구조적 면역, 12셀 교차검증 최대 오차
1.845e-06) · `span_hat`(도착 스팬 복원, 12셀 평균 |오차|
0.0767%).

**(F) 정정 3건**: ① `RESULT_CAPACITY_PRECOMP §3·§4.1·§4.2` 철회
② `audit_sweep_rules` W5-b "0.5% 일치" 무효(계산-대-계산)이나
결론 생존 ③ 프로브 C `REPORT §5-B` "0.5% 이내"는 저부하 한정
우연이나 `span_hat`으로 결론 강화.

**(G) ★사실 정정 2건**: ① 트랙 누적 GPU는 **≈1.93 GPU-h**(프로브
C가 유일 GPU 실측이 아님). ② "17연속 `NO-GO`"는 stake #1에 대한
17회 시도가 아니라 `longctx_conflict` 자체 판정서 **8건** +
`cp_baseline`/D1 트랙 상속분 9건의 합 — 서로 다른 두 질문이
같은 死因 서명(게이트#9류)으로 죽었다는 점이 진단상 중요.

⚠️**미감사 가설(정본 아님)**: "§1-20의 +2% coupled ceiling이
층위 1 아티팩트일 수 있다" — claims-auditor 미회부, 판정처럼
쓰지 말 것.

상세는 §3 항목124–135·§5-6 追記 참조. `PROJECT_STATUS.md`
"다음 실험 gate" #7 追記·"방법론 게이트" #104–115, `handoff-report/
session_handoff_2026-09-09.md`.

이전: 2026-09-09 rev57 **(1차 세션, doc-steward)** —
`longctx_conflict` 트랙 규칙층 사전등록 **두 판본 추가**
(`PREREG_L1` rev3·`PREREG_RATIO` rev4) **전부 `NO-GO`**(트랙
계열 누적 **14연속**) + 결과 감사 1건(`RESULT_DUTYCYCLE_G16`)도
`NO-GO`((B) 방향만 생존, (C)·(D) 철회) + ★★**이 트랙 최초 GPU
지출**(계측 프로브 5건, **0.818 GPU-h**, 전부 등록 라벨) +
★**정본 정정**(M4R "G16 28파일 39,849구간 반례 0"이 한 방향만
참) + 신규 방법론 게이트 3건(§3 항목121–123). GPU 지출 **0.818
GPU-h · 새 성능 판정 0건 · arm 순위 0건 · 정책 순위 변경 0건 ·
등급 변경 0건 · HE0 불변.**

**자유 표면 이동 계보(갱신)**: 자 → 추정량 → 격자 m → 목표→할당
→ 게이트의 표본화율·문턱 → 판정 면의 미정규화 축 → **처치
듀티사이클 `f`**(신규).

**(A) 규칙층 2판본, 전부 `NO-GO`**: `PREREG_L1` rev3(死因4·
차단11, 트랙 계열 누적 13연속) — 판정 면 `S_norm`이 ITL 결합항을
정규화하지 않아 도착률 규칙이 decode 동시성을 ctx와 ≈15× 공선
으로 묶는다(死因 3F1). `PREREG_RATIO` rev4(死因3·차단12, 트랙
계열 누적 **14연속**) — 자유 표면이 **처치 실현 듀티사이클
`f`**로 옮겨 앉음(死因 R1, 앵커 셀 `f≈0.004`가 등록 문턱 0.20을
51배 차이로 자기 기각). 결과 감사 `RESULT_DUTYCYCLE_G16`도
`NO-GO`(死因3·차단7) — (B) 방향만 생존, (C)(`f∝1/prefill_SM`
정량 일치)·(D)(드리프트 0) 철회(死因 R3: `f≈ρ_pf` 전제가 반증 —
g16 28파일 전수 `split∧pab==0` **1,643건**[split의 35.8%]).

**(B) ★이 트랙 최초 GPU 지출 — 프로브 5건, 0.818 GPU-h**: P3
`BOOT_SANITY`(균질화 config 3 arm 부팅 확인)·P1 `SPLIT_FIRES`
(처치 발화 확인, f_time 0.99)·P3-C `DIVISION_COST`(균질화 비용
0.051%)·P2 `FLOOR`(`floor_ref`·`itl_solo` 계측)·P4 `SKEW`(예측1
지지/예측2 **VOID**[등록 문턱 3×가 산술적으로 도달 불가]/예측3
지지). ★설계를 무너뜨린 실측: `itl_solo` 13.0ms(가정의 1/3) ⇒
`RATIO` `C` 상한 0.703→0.229.

**(C) ★★정본 정정**: M4R F1/F1′가 인용한 "G16 28파일 39,849구간
전수 반례 0"(§4 registry m4r_confinement 행, §1-25 인접,
`CLAIM_EVIDENCE_MATRIX.md:264`)은 **한 방향만 참**이다 —
`audit_dutycycle_2026-09-08/VERDICT.md` 死因 R3의 같은 28파일
재집계가 `split∧pab==0` 1,643건(35.8%)을 확인했다(`nonsplit∧
pab>0`은 0건 그대로). 반증되는 것은 **스냅샷 기록 시점의 동치**
(record-skew)이지 코드 분기 술어가 아니며, **M4R F1/F1′의
`NO-GO` 판정은 뒤집히지 않는다.**

**(D) 다음 방향(합의, 미등록)**: `R≈0.3–0.45`에서 knee 이상
부하로 1요인(ctx·out 고정) static split 스윕, `n≥6`(검정력
0.868).

⚠️**미감사 가설(정본 아님)**: "§1-20의 +2% coupled ceiling이
층위 1 아티팩트일 수 있다" — claims-auditor 미회부, 판정처럼
쓰지 말 것.

상세는 §3 항목121–123·§5-6 追記·§4 registry 참조. `PROJECT_STATUS.md`
"다음 실험 gate" #7 追記·#101–103, `handoff-report/
session_handoff_2026-09-09.md`.

이전: 2026-09-08 rev56 **(2차 세션, 같은 날 연속, doc-steward)**
— ★★★게이트 #14 도구 수리를 별도 브랜치에서 착수(main 미병합) +
★★`longctx_conflict` 트랙 신설(사용자 발의, long-context
우선순위화) — 규칙층 적대 감사 3회(도구 설계 1회·트랙 rev1·rev2
각 1회) **전부 `NO-GO`**. GPU 지출 **0 · 새 성능 판정 0건 · arm
순위 0건 · 정책 순위 변경 0건 · 등급 변경 0건.**

**(A) 게이트 #14 도구 수리**: t-CI 3함수를 브랜치에 추가, 검증
(행동 보존 5,100키 불일치 0·회귀 314 OK·변이 4/4 killed) 통과.
설계서 규칙층 감사 `NO-GO`(死因4·차단12) — 死因 F1만 수리(판정
경로 n 하한 부재, n=2에서도 headline=True, 게이트 #3 하한을
*추가*하는 변이를 이 수리의 새 테스트가 죽임), F2–F4·차단
12건은 열려 있다. **"게이트 #14를 닫았다" 여전히 금지** — main은
원본 그대로. `AUDIT_DEBT_2026-08-23.md` §10.3 P0-4 = **부분
이행**. ★신규 게이트 후보 3건(§3 항목118–120): (i) 판정 경로의
하한 부재는 추정량 교체로 드러나지 않는다 (ii) 감사 지적 자체가
과장일 수 있다("venv에 scipy 없음"은 참, 과장된 것은 함의 —
7파일 10지점 상속·미수리) (iii) 구간 부과 규칙이 순간 상태를
지속 상태로 바꾼다(25.70 s가 표본화율의 함수).

**(B) `longctx_conflict` 트랙 신설**: §5-6 재개 시도, rev1(死因8·
차단11)·rev2(死因9·차단12) 둘 다 `NO-GO`(트랙 계열 누적
**12연속**). ★Stage 0 잔류 GPU-0 재측정(정본 함수)이 스윕 27셀
발화 확인(0.6986–0.9994)·D108 9셀이 실은 16 SM임을 재확인
(§1-21/C1과 같은 방향). ★★신규 confound `C-R`을 같은 세션이
스스로 강등(지배 성분은 기전 아닌 계측 아티팩트). 감사
**2F9(신규)**: decode-only+prefill 유휴+sticky는 PD-mux 운영점이
아니다. **방향 판정**: (ㄴ) L1 직행(ITT) 채택(⚠️미감사),
(ㄱ)은 보류(기각 사유는 비용 아닌 2F9). **L−2는 여전히 "게이트
미실행"** — 상태 불변. 상세는 §4 living-docs 표·§5-6 追記 참조.

★기존 불변 배너 전부 승계: HE0·정책 순위·gate #13/#16 "닫았다"
금지·switch-cost "닫았다" 금지·C2 인용정지 (a)(b)·`§1-24`·W1
크기 인용 금지·"장문에서 PD-mux가 decode를 보호한다" 정본 승격
금지·job 893663 일반화 금지 전부 유지. 상세
`handoff-report/session_handoff_2026-09-08.md` "2차 세션" 절.

이전: 2026-09-08 rev55 **(1차 세션, doc-steward)** — ★★★**cp_baseline/D1
트랙 규칙층 3판본(rev1→rev2→rev3) + 적대 감사 3회, 전부 `NO-GO`**
(트랙 누적 **10연속**) + ★★**게이트 #14 재발 기전 확정** — GPU
지출 **0**.** D1("운영점을 사지 말고 SLO 축을 sweep한다")의
규칙층을 GPU 0으로 설계해 적대 감사에 부쳤다. 각 회차 단일 판정
답이 자유 표면의 이동 경로를 이름 붙였다 — **자(yardstick,
rev1 死因 U1–U8) → 추정량(rev2 死因 V1–V10) → 격자 크기 `m`
(rev3 死因 W1–W10)**: 판정 임계값 `t_crit`이 이름 없는 호출자
인자이고 유일한 등록 호출부는 보정 없는 값을 넘긴다 — 보정
강도를 정하는 `m`은 등록되지 않은 실현량(실측 t 3.810[m=4]↔
8.592[m=142]).

감사가 요구한 GPU-0 선행 계산 두 건 이행. **A1(자 편향)**: AF-1
실측 바닥 × 캠페인 토크나이저 버킷 점유로 등록 쌍(`cp2048` vs
`d44`)의 차등 편향 = **TTFT −5.07% / ITL p95 +5.97%** — 두 축이
**반대 부호**이고 둘 다 3%를 넘어 **단일 자가 등록 예측(TTFT
축 교차)의 형태를 무부하에서 만들 수 있었음**을 확정. **A2**:
`D5`(트랙 축소) **발동 조건 불성립**(사다리 양 끝 22–58%는 마진
3%짜리 질문의 가격보다 한 자릿수 배 큼) — 단 **Stage V(n=2)는
MDE 70.98%로 통계적으로 빈 게이트**임을 확정(rev2에서 수리
아니라 삭제).

★★**게이트 #14가 한 달째 도구에서 반대로 안내되고 있음을 확정.**
9회차(rev2) 死因 V2(percentile bootstrap n=4 위양성 ~20%)는
신규 발견이 아니라 게이트 **#14**(2026-08-06, §3 항목27)의
**네 번째 재발**(항목18 계열[★오인용 정정 2026-09-10: "항목18"이
아니라 §3 **항목27** 자신의 계열이다 — 상세 §3 항목27 追記]) — 정본
coverage를 이 세션이 독립
재현(n=4 .802/n=5 .838/n=6 .860/n=8 .882). ★재발 기전:
`benchmarks/pdmux_eval/analyze.py`가 t-CI 함수를 아예 제공하지
않고, docstring이 percentile bootstrap을 권장하며, CLI가 n
가드 없이 호출한다 — **게이트는 문서에 있고 도구는 정반대를
말한다.** `reports/AUDIT_DEBT_2026-08-23.md` §10에 도구 부채로
등재, 게이트 #14 본문(§3 항목27)에 追記. ⚠️도구는 고치지
않았다(파급이 트랙 밖 — 사용자 승인 필요). ⚠️스코프 미확인:
다른 트랙의 인용 CI가 어느 추정량에서 나왔는지 이 세션은
조사하지 않았다.

★메인 세션 자기 정정 1건(게이트 #80 사례): "감사의 `len >= cps`
진단은 틀렸다"는 2026-09-07 보고 자체가 틀렸다 — `(정본 규약,
>=)`와 `(기본 규약, >)`가 둘 다 79.6748%로 관측 동치인데 규약과
부등호를 동시에 바꿔 한쪽을 기각했다(confound #10의 진단 판본,
★메인 세션 자신이 위반). 등록 상수 5개는 불변, 원인 진술만 철회.

★신규 방법론 게이트 5건(§3 항목113–117, 전부 이 세션이 직접
측정·확인): **#93** 다중비교 보정은 강도 `m`을 함께 등록해야
완결된다 · **#94** 기각과 동등성은 반대 방향의 보수성을 요구한다
· **#95** 두 설명이 관측 동치면 기각에 변수 하나만 바꿔야 한다
(★메인 세션 자신의 위반이 실측 사례) · **#96** 판별식을 자기
저작 픽스처로 대체하면 양성대조가 된다 · **#97** 게이트가
등재돼도 도구가 반대로 안내하면 재발한다(항목18[=§3 항목27,
★오인용 정정 2026-09-10 — 상세 §3 항목27 追記]의 강화형,
게이트 #14의 네 번째 발화).

★★원래 질문(chunked prefill vs PD-mux 정책 비교)은 이 세션에서도
0건 측정 — 트랙 누적 **10연속** `NO-GO`. **새 성능 판정 0건 ·
arm 순위 0건 · 정책 순위 변경 0건 · 등급 변경 0건.** 불변: HE0·
정책 순위·gate #13/#16 "닫았다" 금지·switch-cost "닫았다" 금지·
C2 인용정지 (a)(b)·`CONSENSUS §1-24`·"TTFT 6000/ITL 60에서
d44가 2.4배" 인용 금지(대수적 변환 포함)·"장문에서 PD-mux가
decode를 보호한다" 정본 승격 금지 전부 유지. 정본 반영:
`PROJECT_STATUS.md` 최상단 배너·cp_baseline 레지스트리 행
追記·"방법론 게이트" #93–97 신설+#14 追記, `reports/CONSENSUS.md`
rev54→**rev55**. 상세 `workspace/engine-port/results/cp_baseline/`,
`handoff-report/session_handoff_2026-09-08.md`.**

이전: 2026-09-07 rev54 (doc-steward — ★★★**cp_baseline 트랙
AF-1 완주 = 이 트랙 첫 실질 라벨 + 경로 (a) 폐쇄 사유 확정** —
규칙층 rev6이 이 트랙 최초 `GO`를 받은 뒤 하네스·스모크 2회
(계측 결함 2건 수리)를 거쳐 6 boot(0.88 GPU-hr, 11 job)로 등록
분석기를 **1회** 실행, **`STRATUM_DEPENDENT` → 분기 `b`**를 냈다
(사다리만 `intact`↔`pruned`, 분기 `b`의 등록 처방인 사다리 전수
공표에서 **ITL 축은 어느 조합에서도 못 떨어짐** — 실체는 TTFT
축 단 한 행). 등록 예측 5건 중 3건이 틀림(§5.1이 "틀리는 것이
결과"로 등록해 산출물). ★이월 항목 해소: `d44` q=0.99 부팅간
SD 52.69ms = `plain`의 4.35배(귀속 안 함, arm이 묶임). 이어
사용자 지시로 "층을 고정할 근거"를 제안했으나 규칙층 감사
`NO-GO`(死因 7건, 단일질문답 "이름만 바꿨다")를 받아 수용했고,
1차 출처 재조회 + 관련연구 조사(392줄)로 **경로 (a)("외부
앵커 좌표 하나를 운영점으로 등록")가 닫힌 이유는 우리 측정이
아니라 그런 좌표가 존재하지 않기 때문**임을 확정했다(DistServe
OSDI'24 자신이 *"there exists no available SLO settings"* 라
적고, long-context에 인터랙티브 100–400ms를 적용한 논문은
문헌 조사에서 0건). ★신규 방법론 게이트 3건(§3 항목110–112):
**#90/항목110** 금지문 목록 자신이 거짓 진술을 담을 수 있다
(死因 U4, 게이트 #75=항목95의 금지문 판본) · **#91/항목111**
모집단 선별이 답을 정할 수 있다 — 분위수는 모집단을 명명해야
뜻을 갖는다(死因 U2, AF-1 풀=코퍼스 상위 2.12%라 `anchor=unique`
는 사슬이 아니라 풀 선택이 정함[코퍼스 p99에선 `multiple`],
게이트 #81=항목101의 모집단 판본) · **#92/항목112** 외부 앵커를
쓰는 트랙은 1차 출처 스냅샷을 남겨야 한다(`serving_slo_survey.md`
가 URL만 남겨 재조회 필요, 재조회가 §2 인용보다 많이 찾아냈고
DistServe SLO-scale 오인용 1건도 함께 드러남). ★**정정**:
`serving_slo_survey.md` §2의 "DistServe SLO scale = 무경쟁
단일 요청 실행 지연의 배수" 귀속이 1차 출처(arXiv 2401.09670v3)
와 불일치(본문은 **Table 1 절대 SLO의 선형 배수**) — 무경쟁
지연을 분모로 쓰는 것은 Splitwise·Mooncake·LoongServe. 서베이
문서에 정정 배너 부착(이 문서 §1-16/§4가 이 구체 문구를 인용한
적은 없어 grep 확인 후 별도 수정 불요, §4 living-doc 행에
정정 배너 포인터만 追記). ★overclaim 금지 재확인 — 이 세션
**새 성능 판정 0건**: `STRATUM_DEPENDENT`는 계측·설계 판정이지
정책 판정이 아니고, `d44` 꼬리 SD 4.35배는 관측이지 arm 순위가
아니다. 불변: HE0·정책 순위·gate #13/#16 "닫았다" 금지·switch-cost
"닫았다" 금지·C2 인용정지 (a)(b)·`CONSENSUS §1-24` 전부 유지.
정본 반영: `PROJECT_STATUS.md` 최상단 배너·cp_baseline 레지스트리
행 追記·"방법론 게이트" #90–92 신설, `reports/CONSENSUS.md`
rev53→**rev54**. 상세 `workspace/engine-port/results/cp_baseline/`,
`handoff-report/session_handoff_2026-09-07.md`.**

이전: 2026-09-03 rev53 (doc-steward — ★★★**cp_baseline 트랙
5·6회차 규칙층 감사(누적 6연속, 둘 다 `NO-GO`) + 구조적 원인 첫
측정** — 2026-09-01 저녁 개시 3일 연속 세션. 5회차(CP-2 rev1) 死因
**H1–H8**, 그림자 **81%**; 6회차(CP-2 rev2) 死因 **F1–F8**, 그림자
**88%(트랙 최고)** — 단일 판정 질문 답: *"수리의 절반이 조건
등록이 아니라 조건 삭제였다. 삭제는 감사에 안 잡힌다 — 없는
것은 grep되지 않기 때문."* GPU **18 job 5.78 GPU-hr**(전부
`COMPLETED 0:0`) — **새 성능 판정 0건**. ★★**W1**(Nemotron-
Nano-9B-v2, 32/32셀, 1.56 GPU-hr)이 이 트랙이 다섯 번 죽은
**구조적 원인을 처음 측정**: `d44`와 chunked-prefill(cp) 두
가족이 **서로 다른 SLO 다리**에 묶여 등록 사다리 안에서 비교
부호가 뒤집힌다(TTFT2000/ITL40=cp 우세 ↔ TTFT6000/ITL60=d44
2.4×, **n=1 — 순위 아님, 구조 관측**). **V-probe**(8 job, 2.16
GPU-hr)가 5회차 死因 H1(무처치 분산이 3% 마진을 삼킴)을 확증
(job-내 Δ SD `fused_default` 1.99%/`d44` 6.13%, ⚠️arm×노드
완전 교락이라 두 SD 비교 금지). **ShareGPT 전수 센서스**(92,824행,
GPU 0)는 `cps 8192` 초과가 캡 4000 하 0건·무제한도 56건뿐임을
확인 — 정본 trace에서 chunked-prefill 처치가 **발화한 적이
없었다**. **correctness gate**(1.20 GPU-hr)는 56 비교 중 55
바이트 동일로 통과(동시성 미검증). **모델 부팅 스모크**(0.36
GPU-hr)는 게이트 #83의 백엔드 강제가 **`nemotron_h` 계열에만**
걸림을 확인. **설계 결정(사용자)**: piecewise CUDA graph 전 arm
OFF(부수로 F3/G4 교락 닫힘) · W1용 모델을 Nemotron-Nano-9B-v2+
flashinfer로 전환(★정본 정책 결과[Zamba2-2.7B/ctx4096]와 직접
연결 단절). ★**도구·장부 결함 2건**: `presubmit.py`가 read-only가
아님(실행이 타 트랙 인증서 재작성, 다른 세션의 미커밋 작업이
소실됐다가 이 세션이 재생성해 복구) · **4회차 死因 G8이 정본
장부에서 2026-09-01 등재 시점부터 누락**돼 있었음을 이 세션이
발견해 정정(G2·G3·G7·G8 미해소, G4는 rev4에서 수리됨·미감사).
★신규 방법론 교훈 2건(§3 항목108–109). ★★**원래 질문(chunked
prefill vs pdmux 정책 비교)은 이 트랙 전체에서 여전히 0건
측정** — 이 세션은 "왜 0건인가"를 측정으로 답했을 뿐이다. 불변:
HE0·정책 순위·gate #13/#16 "닫았다" 금지·switch-cost "닫았다"
금지·C2 인용정지 (a)(b)·`CONSENSUS §1-24` 전부 유지. 정본 반영:
`PROJECT_STATUS.md` 최상단 배너·cp_baseline 레지스트리 행 追記·
"방법론 게이트" #88–89 신설, `reports/CONSENSUS.md`
rev52→**rev53**. 상세 `workspace/engine-port/results/cp_baseline/`,
`handoff-report/session_handoff_2026-09-03.md`.**

이전: 2026-09-01 rev52 (doc-steward — ★★★**cp_baseline
(chunked-prefill baseline) 트랙 정본 반영** — 사용자 요청("정책
비교군 정리 + chunked prefill을 비교 대상으로 추가")에서 출발한
캠페인이 **규칙층 적대 감사 4회 전부 `NO-GO`**(CP-1 rev1 死因9·
rev2 死因7[71%가 직전 수리의 그림자]·CP-0 rev1[3회차] 死因6·
CP-0 rev3[4회차] 死因8[24건 중 11건=46%가 순수 전파 실패])를
받고 정책 판정 트랙에서 계측·축 검증 트랙으로 내려앉았다. GPU
4 job **1.36 GPU-hr**(899768 0.248·900053 0.246·900054 0.139·
900067 0.729, 전부 `COMPLETED 0:0`) — **새 성능 판정 0건**.
**P1 계측**: 1차(899768) `P1_BLOCKED_INSTRUMENT`(하네스×텔레메트리
상호작용, kill 시퀀스가 SIGTERM 없이 SIGKILL) → 3중 수리 후
재실행(900053) `P1_ACCEPTED` 7/7. ★**F3 기전 관측 확인**(그전까지
코드 독해뿐): `--chunked-prefill-size`가 prefill 예산과 **piecewise
CUDA graph 캡처 범위**를 동시 결정 — cps −1서 캡처 목록 len 0
관측(스코프: Zamba2-2.7B·이 트리·arm당 부팅 n=1, 정본 pdmux arm
파급은 **미검증 관측**일 뿐 판정 아님). **G1 프로브**(job 900067):
등록 술어(threshold 0.80, 격자{2,4,8})는 두 arm `CAPACITY_
BRACKETED`를 내나 rate 8에서도 달성 처리량이 단조 상승(+12.4%/
+7.0%) ⇒ **이 축·이 격자·이 임계로는 포화 미식별**(계측 축
판정, arm/정책 판정 아님). ★신규 방법론 교훈 4건(§3 항목104–107)
+ 항목90·100 追記 2건(자기검사 오라클 부재·판본이력↔본문 모순·
전파실패 정량화 46%·`check_version_sweep.py` 신설). ★**날짜
정정**: cp_baseline 산출물 다수가 파일명·본문 날짜를 2026-08-28로
오기(실제 2026-09-01) — 개명 없이 배너+`DATE_CORRECTION_NOTE.md`
로 정정. ★★**원래 질문(chunked prefill vs pdmux 정책 비교)은
이 트랙 전체에서 여전히 0건 측정.** 불변: HE0·정책 순위·gate
#13/#16 "닫았다" 금지·switch-cost "닫았다" 금지·C2 인용정지
(a)(b)·`CONSENSUS §1-24` 전부 유지. 정본 반영: `PROJECT_STATUS.md`
"다음 실험 gate" #11 레지스트리 cp_baseline 행 신설·"방법론 게이트"
#84–87 신설+#70·#80 追記, `reports/CONSENSUS.md` rev51→**rev52**.
상세 `workspace/engine-port/results/cp_baseline/`, `handoff-report/
session_handoff_2026-09-01.md`.**

이전: 2026-08-28 rev51 (같은 날 2차, doc-steward — ★★★
`deprecated_v2/README.md` 초안 **비준 완료**(§7) — 정본 등재
`1c6bb59` 이후 발견분 반영: **백엔드 강제 교락**(Nemotron-H+`triton`
부팅 거부·Zamba2+`flashinfer` 스케줄러 사망 2/2, job 896776) ⇒
"모델 고정·백엔드만 변경" 셀 불가능, §1-3(Diff A/B)·C2 국소 탄력도에
**백엔드 스코프 배너** 부착. **TC1 모델 전환**(Zamba2-2.7B→
Nemotron-Nano-9B-v2, 대조 arm Qwen2.5-7B). **TC1 P3**(jobs
896689/896690) `MEASUREMENT_ABSENT` — 등록된 두 뿔보다 나쁜
**"셋째 뿔"**(배선이 아니라 물리: Qwen 동시성 미발생). **TC1 rev3
규칙층 감사** `NO-GO`(死因 F8–F12, 단일질문답=**"네 번째 고리다"**).
**도구 자기감사**(commit `5d180a6`) — `design_reachability.py`가
자기 spec을 잘못 통과시킨 결함 발견, `RESTRICTIONS_INERT` 등
신설(`TOOL_REV 2`, 레지스트리 append-only 전환) ⇒ TC1 rev3 spec
판정 `DISCRIMINATING`→**`BLOCKED`**로 하향. **신규 게이트 #83/
§3 항목103**(엔진이 강제하는 상호배타 지원영역은 설계로 못 넘는
교락 — 게이트 #10의 변종 아님, 검증 결과 #10의 실제 텍스트는
"여집합 음성대조"). `knee2d` 하네스 스테일(`ZBPT`/`ZBPT2` grep
불일치)을 `reports/AUDIT_DEBT_2026-08-23.md`에 등재. 이 비준 세션
자체 GPU 지출 **0** · 새 성능 판정 0건 · HE0·정책 순위·기존 인용정지
전부 불변. `CONSENSUS §1-24`는 **여전히 반증되지 않았다.**
`deprecated_v2/`는 **정본이 아니다**(스코프 명시 장치).**

★★★**TC1 rev3(2026-08-28) — 규칙층 감사 `NO-GO`, 死因 F8–F12,
단일 판정질문 답 = "네 번째 고리다"**: F5(4상태 재정의)·F6(부호→
상호작용)·F7(0-주입 폐기)이 지목 좌표에서는 전부 옳았으나 각각
새 강제를 만들었다 — F8 주효과 축이 사라져 `both_lose`(HE0
일반화)와 `both_win`(정본 재검토 사유)이 같은 라벨로 접힘·F9
사구간이 재척도돼 넓어짐(1.24–6.00pp)·F10 `control` 가드가
nuisance 모수로 강제(모델 간 수준차 40.2%)·F11 도달가능성
메타검사가 ctrl 축에 무력·F12 봉쇄 상태 estimand 비식별.

★★★**TC1 P3(job 896689/896690, Qwen2.5-3B 대조 프로브) —
`MEASUREMENT_ABSENT`, 등록된 두 뿔보다 나쁜 "셋째 뿔"**: 사전등록은
`BOTH_BLOCKED`/`ASYMMETRIC_TREATMENT`를 등록했으나 실제는 Qwen의
"동적" 분기가 **호출조차 되지 않음**(HI phase TTFT p50 44.9ms vs
Zamba2 1344.8ms ⇒ split-prefill 동시성이 물리적으로 발생 안 함,
배선 결함 아님 — 게이트 #21). ⇒ 모델귀속 대조는 긴 프롬프트로
동시성을 강제해야 성립한다는 실측 근거.

★★★**모델 전환**: Zamba2-2.7B(ctx 4096, 물리적으로 긴 프롬프트
불가)를 이어갈 수 없어 **Nemotron-Nano-9B-v2-Base**(8.89B, ctx
131072, attn4/mamba27/mlp25)로 전환, 대조 arm **Qwen2.5-7B**. 부팅
스모크(jobs 896760/764/767)가 배관 확인(`triton` 부팅 거부→
`flashinfer`로 `boot_ok=1`·cudagraph 캡처·긴 프롬프트서 컨트롤러
이동 2회). 이 전환 과정에서 아래 백엔드 강제 교락이 드러났다.

★★★**백엔드 강제 교락**(job 896776, 상세 `deprecated_v2/README.md`):
Nemotron-H 계열+`triton`=**부팅 거부**(`server_args.py:1959` 하드
assert) / Zamba2+`flashinfer`=**스케줄러 사망**(2/2, `illegal
memory access`) ⇒ 두 모델 계열의 동작 가능 백엔드가 **서로소** —
"모델 고정, 백엔드만 변경" 대조 셀이 이 기판에 존재하지 않는다.
이 발견 자체는 **정본 §1-3(Diff A/B)·C2 국소 탄력도가 이미 안고
있던 triton+flashinfer 혼합 캐비어트를 "연구자 선택"에서 "엔진
강제"로 재분류**한다(가장 가까운 기존 선례는 §3 항목5의
`--max-running-requests` 교차-arm 결합이나 스코프가 다름 — 신규
게이트, 아래 §3 항목103). ★§1-3·C2 관련 수치는 **불변**, 다만
**Nemotron-H 계열로 이전 금지**가 이제 명시적이다.

★★**도구 자기감사**(commit `5d180a6`): TC1 rev3 규칙층 감사가
`design_reachability.py` 자신을 겨눠 결함을 찾았다 — rev1이
`ctrl_H`를 무엇으로 고정해도 라벨이 안 바뀌는(`design_sub =
grid_sub/3`, 균일 재척도) 경우를 `unreachable_by_design: []`로
잘못 통과시켰다. `TOOL_REV 2`가 `RESTRICTIONS_INERT`·
`RESTRICTION_DROPPED_UNEXPLAINED`·`PRIOR_UNREGISTERED`를 신설하고
레지스트리를 **append-only**로 바꿨다 — TC1 rev3 spec 판정은
`DISCRIMINATING`에서 **`BLOCKED`**로 하향된다.

이전: 2026-08-28 rev50 (같은 날 1차, doc-steward — ★★★**TC1
(모델귀속)·M4R(confinement) 두 트랙 규칙층 감사 각 2회(rev1·rev2),
전부 `NO-GO`** + GPU 실측 1건(job 896565, ≈0.20 GPU-hr,
`F2_CONFIRMED`) + GPU 0 프로브 5건 + 설계층 도달가능성 메타검사
신설 + 제출 게이트 신설로 규율 도구 4종 첫 등록 실행 지점 확보.
이하는 그 세션이 남긴 상세.**

★**TC1**(`workspace/engine-port/results/tc1_model_attrib/`) —
Zamba2 컨트롤러를 자기 Stage-1 argmax(d44)에 anchor시켜
model-attribution 대조를 세우려는 설계. rev1 F2: anchor=argmax로
고정하면 컨트롤러가 그 자리에 앉아버려(§1-10 ratchet 재확인)
`NO_FLIP_BOTH_LOSE`가 기전적으로 강제됨 — job 896565가 실측
확정(`SW=0`·`gpC=3.232`), 단 서버 로그 `SLO-FEAS refused=152`로
"죽음"이 아니라 "봉쇄"임이 드러남(rev2 재감사 B29, ★메모리항목
21의 거울상). rev2: `visits_argmax` 신설로 우회 시도했으나 강제의
**이름만** 바뀜(`CONTROLLER_DEGENERATE`, d34↔d44 격차 1.5%<δ/2가
판정을 가름) + δ 미재도출로 최빈 결과가 `INCONCLUSIVE`(P≈0.66) +
§7 세 대조 전부 반증불가. 설계층 도달가능성: 시나리오 A(정본이
지지하는 좌표) = `NOTHING_PURCHASABLE`(캠페인 정보량 전체가
argmax 추첨 하나에 걸림). rev3 작성 완료·★감사 대기.

★**M4R**(`workspace/engine-port/results/m4r_confinement/`) —
§1-24·§1-26(B) 후속. rev1 F1: 노출변수 `R`이 정본 등재 항등식
(`decode_sms≠108 ⟺ prefill_active_batch_size>0`)과 aliased — SM
맞추면 R이 1.762→1.097로 붕괴, 부호가 108/D와 같은 모양으로
confinement 예측과 반대 방향. rev2가 `R_matched`로 estimand를
이관했으나 F1′: `sm_match` 가드 자체가 엔진이 강제하는 항등식
(28파일 39,849구간 반례 0★2026-09-09 정정, 아래 참조)이고 "SM
매칭"은 구간의 왼쪽 끝점에서만 성립 — 자유 다리는 파티션 복원
지연 구간 자체(65–87%가 앞뒤 모두 108 SM). batch 층화 시 108/D
서명 재출현. 7셀 중 6셀이 자기
가드에 막히고 유일 생존 셀은 `RESIDUAL_INCONCLUSIVE`(블록 t-CI
7/7이 1 포함). 도달가능성: `SINGLE_LABEL_FORCED`. **유일한 해소
경로 = `PDMUX_STICKY_PARTITION=1` 신규 측정.**

★★**설계층 도달가능성 메타검사 신설**(`scripts/discipline/
design_reachability.py`) — 규칙 파일의 `T2_reachable`은 격자
내부 성질이라 설계층 도달불가를 못 잡는다; 이 도구는 "등록된
설계+이미 측정된 데이터가 실제로 낼 수 있는 실질 라벨"을 묻는다.
두 트랙에서 독립 발화(신규 방법론 교훈, §3 항목101). ★**제출
게이트 신설**(`presubmit.py`) — 규율 도구 4종의 첫 등록 실행
지점, 현재 `exit=1`(TC1 rev3 spec `OK` / M4R rev2 spec `BLOCK`).

★**인용 규율 발견**: 번호 체계가 **넷**(`CLAUDE.md`·
`PROJECT_STATUS`·`CONSENSUS §3`·메모리 topic)인데 다수 사전등록이
둘로만 셈(§3 항목102). `stage0ppp_a0_rule.py:2`의 `(gate #66)`은
오인용(정답 = 항목81/게이트 #61) — ★파일은 완주 실험 A0의 동결
규칙 정본이라 **제자리 수정 금지**, `PROJECT_STATUS.md` 정오표로만
처리. TC1 rev1의 정정문 자체도 같은 문장 안에서 다시 틀렸다
(rev2가 정정).

★★**불변**: HE0·정책 순위·gate #13/#16 "닫았다" 금지·switch-cost
"닫았다" 금지·C2 인용정지 (a)(b)·`CONSENSUS §1-24` 전부 유지. 상세
`workspace/engine-port/results/{tc1_model_attrib,m4r_confinement}/`,
`workspace/engine-port/results/REACHABILITY_FINDING_2026-08-28.md`,
`workspace/engine-port/scripts/discipline/PRESUBMIT_CHECKLIST.md`,
`PROJECT_STATUS.md` 최상단 절.

이전: 2026-08-26 rev49 (doc-steward — ★★★**kernel_mech A1(엔진
기판) sticky 재설계(rev2) 규칙층 감사 **3회, 전부 `NO-GO`**(1·3
회차 死因 없음·차단만, ★2회차 판정서는 파일로 저장되지 않음) +
★A1 스모크 **job 893663**(GPU ≈0.014 GPU-hr, 채점 판정 0건·세
항목 PASS, ★n=1) + NSL **③②E-B 묶음**이 그 트랙 첫 규칙층 감사를
받아 `NO-GO`(★死因 4건) + 규율 도구 2종 신설(`check_line_
citations.py`·`check_doc_facts.py`) + 신규 방법론 교훈 5건
등재(§3 항목96–100, 항목35·93에 짧은 追記). 이 세션 GPU 지출 =
**0.014 GPU-hr(job 893663)뿐** · 새 성능 판정 0건 · HE0·정책
순위·기존 인용정지 전부 불변.**

★**kernel_mech A1 sticky 재설계** — 시간창 조인 대신 부팅 5개로
분리(B-U/B-S16/B-G/B-S16′[nsys-OFF]/B-D92). 1차 추정량 규칙을
새 파일 `a1/a1_primary_rule.py`로 신설(A0 규칙은 동결 — 채점
해시 보존). 규칙층 감사 3회: 1회차(死因 A1 미해소·A2 조건부
소멸, 런킬러 B1′–B5 — ★B5 "Ha8+sticky 부팅 선례 없다"가 거짓,
job 872800이 그 job) · 2회차(파일 미저장, 요지는 설계문서
§6.8·§7 — ★P5 인용 도구가 거짓 인용 인증) · 3회차(런킬러 R1–R4,
상태오보·거짓금지문·출처허위 3회째 재발 — ★★형태 명명 **"수리는
국소, 주장은 전역"**). ★★**GPU 실측 — A1 스모크 job 893663**
(2026-08-26, ≈0.014 GPU-hr): (a) `E1_DECODE_REALIZED(16)=1.0000`
(batch-sync, §5.1a 모집단 간극을 닫음) (b) `decode_iterations`
0→415 (c) `PDMUX_GREEN_READOUT` 첫 실행, 드라이버 `smCount=16`
확인. ★한정: n=1·35.5초, 채점 판정 0건(배관 스모크).

★**NSL ③②E-B 묶음 + 그 트랙 첫 규칙층 감사** `NO-GO`, ★死因
4건: D1(`WORKLOAD_NOT_SATURATING`이 실질 성공을 버림) · D2
(TOOLLIMIT 유일 술어에 관측 채널 없음) · D3(추정량이 순서통계량
+ 거울 대칭 검사를 격자 인공물 근거로 삭제) · D4(cap 축 제거가
답을 미리 정함). ★★§4.1 헤드라인이 거짓으로 확인(A1 3회차 6
가족 중 4개만 베끼고 그 회차 런킬러 3개 누락).

★**규율 도구 2종 신설** — `check_line_citations.py`(드리프트
검출·재베이스 거부·고아 키, 한계: bare `:NNN` 미포착 +
`--snapshot`이 거짓 인증을 낼 수 있음) · `check_doc_facts.py`
(11 facts, 표는 못 읽음). ★**신규 방법론 교훈 5건**: 인용 도구
자기실패(항목96) · 추정량=순서통계량(항목97) · 계측완전성=
기전목록(항목98) · de-confound 처방=자유모수(항목99) · "수리는
국소, 주장은 전역"(항목100). 항목35(gate #21)에 NSL D1 재발,
항목93(gate #73)에 mirror-check 삭제 재발을 각각 追記.

★★**불변**: HE0·정책 순위·gate #13/#16 "닫았다" 금지·switch-cost
"닫았다" 금지·C2 인용정지 (a)(b) 전부 유지. 상세
`handoff-report/session_handoff_2026-08-26.md`, `PROJECT_STATUS.md`
최상단 절, `workspace/engine-port/results/kernel_mech/
{DESIGN_A1_REV2_STICKY_2026-08-25.md,
audit_a1_rev2_rules_2026-08-25/VERDICT.md,
audit_a1_rev2_rules_3rd_2026-08-25/VERDICT.md,
a1_smoke/RESULT_A1_SMOKE_893663_2026-08-26.md}`, `workspace/
engine-port/results/nsl_lever/audit_nsl_bundle_2026-08-26/
VERDICT.md`.

이전: 2026-08-25 rev48 (doc-steward — ★★★**kernel_mech Stage 0‴ A0
완주[KSET_CONSTRUCTIBLE, job 892554→892556, 기판 한정] + NSL ①
[BRACKET_DECIDES] + NSL E-A[ARITHMETIC_CONFIRMED, job 892561] 메인
세션 등재분 검증·정규화 + kernel_mech **A1**(엔진 기판) 규칙층 감사
`NO-GO`(★死因 2건 A1·A2, 이 감사 사슬 최초) **신규 등재**[메인
세션이 §4에 채우지 않은 항목, doc-steward가 이번 절차로 채움] +
본 문서 §1 항목1·항목31의 표 무결성 결함 2건(이스케이프 안 된 `\|`
2쌍·원시 개행 1건) 수리. 이 정규화 세션 GPU 지출 0 · 인용하는 결과
GPU 지출 0.124 GPU-hr(job 892554/892556/892561, 이미 집행) · 새
성능 판정 0건 · HE0·정책 순위 불변.**

★**kernel_mech A1 규칙층 감사 `NO-GO`** — 死因 A1(nsys `streamId`는
**리포트 로컬**이라 별도 부팅 간 `stream="match"`가 원리적으로 불가,
정합 세계 663,552 전부에서 `KSET_CONSTRUCTIBLE` 0건) · 死因 A2
(E-L2·E-L4가 같은 커널·같은 이름이라 A0의 행선택 술어가 대응물이
없음, 순환 아니면 미정의 시계 다리). 런킬러 `decode_step_count`
저장소 전체 0건. 재설계 권고 = **`PDMUX_STICKY_PARTITION`**(구현
완료·correctness gate PASS·`E1_DECODE_REALIZED` 0.0839→1.0000)
기반 부팅 분리로 뿌리(3% 듀티 95회 교차) 제거. rev7·rev8 차단
(B1–B5·B7/C1–C10)은 A0·A1 어느 쪽도 건드리지 않아 불변. 상세 §4
신설 행, `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리 A1 행.

★**NVTX 근거 정정 6개 문서 배너 부착 재확인 완료**(doc-steward
독립 검증, 변경 없음). ★**표 무결성 수리**: §1 항목1(`\|A1−A2\|`·
`\|효과\|` 절댓값 표기 이스케이프 누락), §1 항목31(원시 개행으로
물리 줄 2개에 걸쳐 있던 행) — 내용 변경 없이 렌더링만 정정, 저장소
전체 재스캔으로 잔여 결함 0건 확인.

이전: 2026-08-23 rev46 (2차 세션, doc-steward — ★★★**P0-A 결과 정본
등재 + kernel_mech rev7 규칙층 NO-GO + NSL-1 신규 트랙 반영. 이 등재
세션 자체의 GPU 지출은 0, 인용하는 P0-A 결과는 이미 0.054 GPU-hr
지출됨.**
★**P0-A(cudagraph replay × green-context SM 한정) 결과 도착** — job
**890893**(2026-08-23, gpu43, GPU 0.054 GPU-hr), 판정
`CONFINEMENT_PRESERVED_THROUGH_GRAPH_REPLAY`, claims-auditor
**`CONFIRMED with conditions`**(조건 C1–C8, `workspace/engine-port/
results/bcg_probe/audit_p0a_result_890893_2026-08-23/VERDICT.md`) —
S3·G1-d의 **또 하나의 L0 관측**(R0의 자매 관측, 서빙·cudagraph 미측정
이라 트랙은 여전히 닫히지 않는다). 확정 문구는 §1-1(Gate 1 블록)
추가분에 ①–⑦ 그대로 옮김.
★**kernel_mech rev7(전체) 규칙층 감사 `NO-GO`**(차단 C1–C10, ★死因
없음 — rev6와 같은 계열의 국소·명세층 NO-GO). 값어치 판정 = **2단
분할 구매 권고**(Stage 0′만 선행 ≈0.2–0.4 GPU-hr은 값한다, Stage A
12부팅+`U_infl` 4부팅은 조건부).
★**신규 트랙 NSL-1**(non-SM-split admission lever — ★`E-1`
[`results/bsweep_regime/`]과 **무관**, 이름 충돌 경고 필수) —
**rev1 규칙층 `NO-GO`**(死因 F1–F3: 결정량이 데이터 관측 전에
자기제조[G17 死因의 문자 그대로 재발]·등록 arm×워크로드×SLO×메트릭
조합이 저장소에 존재한 적 없음[rev1의 근거 인용 자체가 위반]·
cap↔실현 D 앨리어스) → **rev2 작성**(F1–F15 수리 시도, ★**미감사**).
★**신규 인용금지 1건** — NSL-1 rev1이 2026-08-01 E1 전제 실험 4건
(870295/870296/870297/870301, claims-auditor 미통과)을 인용해 [CS-OK]
`citation_stops.tsv`에 기계 규칙 신설, 신설 즉시 rev1을 소급 적발.
★**감사 부채 목록 신설**(`reports/AUDIT_DEBT_2026-08-23.md` — 층별
전수 + 우선순위, 포인터는 `PROJECT_STATUS.md` "다음 실험 gate" #11).
§1-1(Gate 1 블록)에 P0-A addendum·§4에 living-doc 행 3개 신설
(P0-A 결과·kernel_mech rev7·NSL-1). **금지 문장 승계**: "구멍 C가
닫혔다"·"P0-A가 R4에 답했다"·"cudagraph-ON 운영점에서 한정이
유지된다"·"한정은 캡처 시점에 박힌다"·"물리 SM"·"기판이 R0와
일치한다"·"양성 하한 155/476 통과"(문턱은 1)·"하네스가 옳다고
판정됐다"·"rev7이 C1–C10만 고치면 GO다"·"5연속 NO-GO ⇒ 트랙
종결"·"NSL-1이 admission 축을 쟀다"·"§5-8(b) admission 갈래를
닫았다". ★★**불변**: HE0·정책 순위·gate #13/#16 "닫았다" 금지·
switch-cost "닫았다" 금지 전부 유지. **새 성능 판정 0건 · 등급 변경
0건 · 정책 순위 변경 0건.** 상세 `PROJECT_STATUS.md` 최상단 배너
(2차 세션)·"다음 실험 gate" #11 레지스트리(P0-A 행 갱신·kernel_mech
rev7 행 신설·NSL-1 행 신설)·`reports/paper/CLAIM_EVIDENCE_MATRIX.md:704`
(S3, P0-A를 두 번째 L0 관측으로 追記).

이전: 2026-08-24 rev47 (doc-steward — ★★★**F2 양성대조 결과 반영
[결과-audit C4 폐쇄] + kernel_mech rev8 규칙층 재감사 `NO-GO`
[死因 없음, Stage 0″ 하위-후보 신설] + NSL-1 rev3 규칙층 재감사
`NO-GO`[死因 H1·H2, ★HE0 불변을 재확인하는 정본 술어 서술 추가] +
메인 세션 반복 실패 3회 등재[AUDIT_DEBT §6, 신규 방법론 게이트].
GPU 지출 = **결과 인용분 0.017 GPU-hr뿐**(job 891612) · 이 등재
세션 자체는 0. 새 성능 판정 **0건**.**

★**F2 양성대조 — job 891612**(2026-08-24, gpu43, 1분03초, exit
`0:0`, GPU 0.017 GPU-hr, 판정 `REPLAY_IS_THE_WRITER`,
`workspace/engine-port/results/bcg_probe/p0a_f2_verdict_891612.json`
[★인용 대상은 `.json`만, 게이트 #56]). 같은 green-decode 스트림
위 두 레그가 **replay 유무 한 단계만** 다름: `capture_only`(25/25
캡처, replay 0회) → **census 라벨 0개** / `capture_replay`(25/25
캡처, 25회 replay) → **34개**. ⇒ ★**P0-A 890893 결과-audit의 남은
전제(§5-C4, "census 텐서를 쓴 것은 replay다")가 **닫힌다**** —
890893의 집합 술어가 "아무도 replay하지 않은 텐서" 위에서 공허하게
만족됐을 가능성이 배제됐다. ★**닫는 것은 C4 하나뿐**: 성능 주장
0건·게이트 0건·한정(§6 스코프 4건)에 대해 무언·구멍 C·R4 무답.
shim은 인용 하네스에서 **subclass**(재구현 아님)했고,
`GraphLaunchShim.__getitem__` 소스가 890893을 실행한 커밋
(`0ba9394`)과 이번 HEAD(`61adc343`)에서 **동일**함을 확인해 F2가
탄 launch 경로가 890893의 것과 같음을 보였다. §1-1(Gate 1 블록)에
F2 addendum 追記.

★**`kernel_mech` rev8 규칙층 재감사** — `NO-GO`(차단 D1–D9,
★**死因 없음**, `workspace/engine-port/results/kernel_mech/
audit_kernel_mech_rev8_2026-08-23/VERDICT.md`). 핵심: **C1은
닫히지 않았다**(rev7이 새로 놓은 `A5′_KERNEL_COUNT`가 균일
오귀속에 무력 — 커널 카운트는 불변인데 `gap_frac`이 +75% 틀린
셀이 이상률 0.000으로 통과) · **C8 수리는 진짜**(이 트랙 첫
모수화 변이 통과, 변이본 S6a/b/c 전부 FAIL 확인) · 값어치 = ★**Stage
0′는 오늘 구매 자체가 불가능**(§9의 `P7`이 곧 NVTX 패치
오버헤드인데 그 패치가 미작성). 감사 권고: **더 작은 `Stage 0″`
(P0 + NVTX 없는 P3a, ≈0.05–0.1 GPU-hr, ★엔진 패치 0)만 값한다**,
단 그것도 **자체 규칙층 통과가 필요**하다.

★**`Stage 0″` 사전등록 신설** — `workspace/engine-port/results/
kernel_mech/PREREG_STAGE0PP_2026-08-23.md`(★**미감사**, 규칙층
초안, 게이트 #34 1단, GPU 지출 0, 미제출). `kernel_mech` 전 판본
(rev1–rev8)의 결정량이 서 있는 `K_set(k)` 집합이 **이 기판에서
구성 가능한지 아무도 재 본 적이 없다**는 것을 예/아니오 3문항 +
상수 1개로 판정 — 실패(`TOOL_CANNOT_DEFINE_K_SET`)면 rev1–rev8의
결정량이 전부 구성 불가로 등재되고 트랙은 P1 프로브(Stage B 폐기,
2026-08-20)와 같은 형태로 도구 타당성 판정을 받아 끝난다.

★**NSL-1 rev3 규칙층 재감사** — `NO-GO`(死因 **H1·H2**, 차단
H3–H11, `workspace/engine-port/results/nsl_lever/
audit_nsl1_rules_rev3_2026-08-23/VERDICT.md`). ★**H1**: rev3이
rev2 판정서의 **attainment %(pp)** 를 **ITL 밀리초로 오독**하고
중심 논증을 세웠다 — 실측하면 **HI에서 ITL 다리가 TTFT보다 더
세게 문다**(통과율 12.08% vs 30.46%, chat 300/50, d44). ★**H2**:
유일한 생존 전제 *"cap이 문다"* 가 **미증명** — Little 법칙
동시성은 **in-system 인구**(대기+실행)이지 running batch가
아니고, rate 10·12에서 **cap 48을 초과**(63.96·83.06)해 그 근거로
못 쓴다. ★**금지 문장 신설 5건**(판정서 §9): *"cap은 TTFT
다리에만 작용한다"* · *"HI에서 ITL 다리는 안 문다"* · *"HI 동시성
44.19/48이므로 cap은 문다"* · *"rate 6–8은 정본이 절벽으로 판정한
대역"* · *"정본 goodput은 TTFT-only 지표였으므로 HE0가 흔들린다"*.

★★**정본 술어에 대한 서술 등재(판정서 §7 — 성능 판정 아님)**:
정본 변화-trace 하네스(`sharegpt_vary_bench.sbatch:88,92`,
`interactive_bench.sbatch` 동일)가 실제로 채점하는 다리는 게이트
#4의 p95가 아니라 **`mean`-ITL**이고, 그 다리가 이 운영점(정본
SLO 3s/60ms)에서 제거하는 양은 **0.00–1.21 pp**뿐이라 정본
변화-trace goodput은 **TTFT 통과율과 경험적으로 구분 불가**하다
⇒ *"어떤 정책이 ITL 다리를 통해 goodput을 바꿨다"* 형태의 주장은
**이 하네스 채점으로 지지되지 않는다**. ★★**그러나 HE0는
흔들리지 않는다**(세 갈래 확인): (i) 정본이 **이미 p95로
재채점**했고(§1-13 각주, 2026-08-05) 그 술어에서 ITL 다리는
**지배적 판별항**(순위 보존·강화) (ii) **§1-17(tight SLO, 10σ)은
rate 8에서** 측정(바닥 regime 아님) (iii) **rate 12×chat 300/50은
정본이 명시 기각한 조합**(`retune_plan §8`). ⇒ 이건 **같은
진단의 세 번째 재발**이다(`CONSENSUS.md` §1-1 *"goodput ≡
throughput 항등"* · §5-4 인근 *"joint 0/192 완전분리 — 오라클
미정의"*). **권고**: 결과표에 "이 운영점에서 어느 다리가
구속하는가"를 필수 병기하고, **p95 다리에도 임계 사다리**(PS
내부 게이트 #12/CLAUDE.md 게이트 #6)를 요구. §1-7(HE0)에 이
서술 追記.

★★**요청-내부 ITL p95 자체의 metric cliff 신규 확인**(판정서
§6(d)): monolithic prefill(`--chunked-prefill-size -1`)이 만드는
고정폭 스톨 때문에 전 토큰 ITL 히스토그램이 **58–60ms에 이봉
모드**를 갖고, 정본 60ms 임계가 **그 모드 위**, chat 50ms 임계가
**그 아래 바닥**에 앉는다(d24: 55ms 10.2%→65ms 99.3%) — ★게이트
#6(metric cliff)이 지금까지 TTFT 다리에만 적용돼 왔는데 **ITL
다리에도 동일한 절벽**이 있다(PLAUSIBLE — 서빙 직접 개입으로
분리 안 했으므로 CONFIRMED 아님).

★**메인 세션 반복 실패 3회 등재**(`reports/AUDIT_DEBT_2026-08-23.md`
§6) — 같은 오류(검증 칸에 "무엇을 했다"가 아니라 "무엇일
것이다"를 적음)가 이번 세션 메인 작업에서 **3회**(kernel_mech
rev7 C1·P0-A rev8 헤더의 "H1–H7 전부 닫았다"·kernel_mech rev8
D1) — ★**3번은 1번을 수리하는 항목 안에서 재발**했다. ★**doc-steward
판단**: 이미 있는 게이트(PS #62/CONSENSUS §3 항목82/topic #67
"이력표 각 행에 검증 방법을 병기하라")는 **지켰으나**(세 건 다
검증 칸이 있었다) 그 칸의 **내용이 검증이 아니라 예측**이었다는
점에서 **한 단계 더 강한 새 규칙이 필요**하다고 판단해
**신규 게이트로 승격**한다(§3 항목90, PS "방법론 게이트" #70) —
단순 追記가 아니라 새 항목으로 등재한 이유는 요구사항이
"검증 칸의 존재"에서 "그 칸 내용이 이미 실행된 것"으로 **범위가
넓어졌기 때문**이다. ★부수 판단: NSL-1 rev3의 H1(단위 오독)도
**검증 없이 단정**했다는 점에서 이 메타-패턴의 **네 번째 사례로
볼 수 있으나**, 그 구체 기전(라벨/단위 오해)은 이 항목이 아니라
topic 항목61·63/§3 항목76·78 계열(라벨·필드명의 의미를 코드와
대조하지 않고 추정)의 **세 번째 재발**로 등재한다(§3 항목87) —
**두 계열 모두에 판단을 병기**하며 어느 한쪽으로 강제 흡수하지
않는다.

§3 항목87–90 신설(4건: NSL-1 부록 A·B·C + AUDIT_DEBT §6),
`PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리에 F2 행(P0-A
행 追記)·kernel_mech rev8 행 신설·Stage 0″ 행 신설·NSL-1 rev3
행 追記·#17 갱신·"방법론 게이트" #67–70 신설.
**금지 문장 승계**: "구멍 C가 닫혔다"·"P0-A가 R4에 답했다"·
"cudagraph-ON 운영점에서 한정이 유지된다"·"기판이 R0와
일치한다"·"양성 하한 통과"(문턱은 1)·"rev7/rev8이 차단만
고치면 GO다"·"kernel_mech 트랙을 닫았다"·"Stage 0″가 트랙을
열었다"·"NSL-1이 admission 축을 쟀다"·"cap 축이 무력함이
확인됐다"·"rev3이 규칙층을 통과했다"·위 NSL-1 신설 5건 전부.
★★**불변**: HE0·정책 순위·gate #13/#16 "닫았다" 금지·switch-cost
"닫았다" 금지·C2 인용정지 (a)(b) 전부 유지. **새 성능 판정 0건 ·
등급 변경 0건 · 정책 순위 변경 0건.** 상세 `workspace/engine-port/
results/bcg_probe/p0a_f2_verdict_891612.json`, `workspace/
engine-port/results/kernel_mech/{audit_kernel_mech_rev8_2026-08-23/
VERDICT.md, PREREG_STAGE0PP_2026-08-23.md}`, `workspace/
engine-port/results/nsl_lever/audit_nsl1_rules_rev3_2026-08-23/
VERDICT.md`, `reports/AUDIT_DEBT_2026-08-23.md` §6.
★★**같은 날(2026-08-24) 추가 3건 — 메인 세션, GPU 지출 0 · 새 성능 판정
0건**(위 등재 이후 도착·작성분): **(1) Stage 0″ 규칙층 감사 `NO-GO`**
(claims-auditor, 차단 E1–E11, ★死因 없음) — ★**E1이 정본에 등록돼 있던
중단 규칙을 반증**했다(`PROJECT_STATUS.md`의 *"Q1/Q2가 아니오면
kernel_mech 트랙은 여기서 끝난다"* 는 **취소선 처리 + 인용 금지**;
`TOOL_CANNOT_DEFINE_K_SET`는 **재설계 조건**이고 생존 경로가 4개 있다),
★E2 양성대조 0건이라 **배관 실패가 트랙 종결로 등재될 구조**, ★E4
하네스가 틀렸다(Q1·Q2는 **엔진 불요**), ★E10 규칙이 산문뿐(**전날 등재한
게이트 #66의 즉시 재발**). **(2) NVTX 근거 정정** — kernel_mech
rev5–rev8·B6·Stage 0″ **6개 문서**가 상속한 *"`grep -rn nvtx src/` =
0건"* 이 ★**틀린 트리**를 봤다(실제 엔진엔 NVTX가 4개 파일에 있다).
★**결론은 유지되나 이유가 다르다**(모듈 forward hook이라 replay에서
미발화 + layerwise라 스텝 경계 아님) ⇒ ★★**귀결**: 스텝당 `replay()`가
1회이므로 **NVTX 없이도** graph-launch row가 경계와 `K_set(k)`를 함께
줄 수 있어 **선행조건이 불필요할 수 있다**(★미측정 가설). **(3) Stage
0‴ A0 사전등록 신설**(규칙층 ★미감사) — 엔진 없음 · 대조 3겹 · ★규칙을
**코드로 고정 + 8,192 세계 전수 열거**(mutant 12개 전부 load-bearing,
판별 검사가 지정 mutant에서 **실제로 실패함을 메타 검사로 실증**;
초판 검사 1건이 항등식이어서 첫 실행에 자기 검출 = 게이트 #9의
17번째 재발 ⇒ ★**철회됨**, 아래 정정 참조) · 비exclusive ≈0.03–0.05 GPU-hr. 부수: 정본 표
**5행의 이스케이프 안 된 `|`** 수리(`PROJECT_STATUS.md` 3행 ·
`CONSENSUS.md` §4 2행 — 셀이 갈려 표가 깨져 있었다).
**금지 문장 신설**: *"`TOOL_CANNOT_DEFINE_K_SET`는 트랙 종결 조건이다"* ·
*"엔진에 NVTX가 없다"* · *"NVTX 선행조건이 사라졌다"* ·
*"nsys는 green-context 커널을 낸다"*(A0 실행 전) ·
*"Stage 0‴가 규칙층을 통과했다"*(미감사). ★**불변**: HE0 · 정책 순위 ·
gate #13/#16 "닫았다" 금지 · switch-cost "닫았다" 금지 ·
*"kernel_mech 트랙을 열었다/닫았다"* 금지 · C2 인용정지 (a)(b).
상세 `workspace/engine-port/results/kernel_mech/{audit_stage0pp_2026-08-23/
VERDICT.md, NVTX_EVIDENCE_CORRECTION_2026-08-24.md,
stage0ppp/PREREG_STAGE0PPP_A0_2026-08-24.md}`.

이전 rev46: 2026-08-23 (2차 세션, doc-steward — ★★★**P0-A 결과 정본
등재 + kernel_mech rev7 규칙층 NO-GO + NSL-1 신규 트랙 반영. 이 등재
세션 자체의 GPU 지출은 0, 인용하는 P0-A 결과는 이미 0.054 GPU-hr
지출됨.**
★**P0-A(cudagraph replay × green-context SM 한정) 결과 도착** — job
**890893**(2026-08-23, gpu43, GPU 0.054 GPU-hr), 판정
`CONFINEMENT_PRESERVED_THROUGH_GRAPH_REPLAY`, claims-auditor
**`CONFIRMED with conditions`**(조건 C1–C8, `workspace/engine-port/
results/bcg_probe/audit_p0a_result_890893_2026-08-23/VERDICT.md`) —
S3·G1-d의 **또 하나의 L0 관측**(R0의 자매 관측, 서빙·cudagraph 미측정
이라 트랙은 여전히 닫히지 않는다). 확정 문구는 §1-1(Gate 1 블록)
추가분에 ①–⑦ 그대로 옮김.
★**kernel_mech rev7(전체) 규칙층 감사 `NO-GO`**(차단 C1–C10, ★死因
없음 — rev6와 같은 계열의 국소·명세층 NO-GO). 값어치 판정 = **2단
분할 구매 권고**(Stage 0′만 선행 ≈0.2–0.4 GPU-hr은 값한다, Stage A
12부팅+`U_infl` 4부팅은 조건부).
★**신규 트랙 NSL-1**(non-SM-split admission lever — ★`E-1`
[`results/bsweep_regime/`]과 **무관**, 이름 충돌 경고 필수) —
**rev1 규칙층 `NO-GO`**(死因 F1–F3: 결정량이 데이터 관측 전에
자기제조[G17 死因의 문자 그대로 재발]·등록 arm×워크로드×SLO×메트릭
조합이 저장소에 존재한 적 없음[rev1의 근거 인용 자체가 위반]·
cap↔실현 D 앨리어스) → **rev2 작성**(F1–F15 수리 시도, ★**미감사**).
★**신규 인용금지 1건** — NSL-1 rev1이 2026-08-01 E1 전제 실험 4건
(870295/870296/870297/870301, claims-auditor 미통과)을 인용해 [CS-OK]
`citation_stops.tsv`에 기계 규칙 신설, 신설 즉시 rev1을 소급 적발.
★**감사 부채 목록 신설**(`reports/AUDIT_DEBT_2026-08-23.md` — 층별
전수 + 우선순위, 포인터는 `PROJECT_STATUS.md` "다음 실험 gate" #11).
§1-1(Gate 1 블록)에 P0-A addendum·§4에 living-doc 행 3개 신설
(P0-A 결과·kernel_mech rev7·NSL-1). **금지 문장 승계**: "구멍 C가
닫혔다"·"P0-A가 R4에 답했다"·"cudagraph-ON 운영점에서 한정이
유지된다"·"한정은 캡처 시점에 박힌다"·"물리 SM"·"기판이 R0와
일치한다"·"양성 하한 155/476 통과"(문턱은 1)·"하네스가 옳다고
판정됐다"·"rev7이 C1–C10만 고치면 GO다"·"5연속 NO-GO ⇒ 트랙
종결"·"NSL-1이 admission 축을 쟀다"·"§5-8(b) admission 갈래를
닫았다". ★★**불변**: HE0·정책 순위·gate #13/#16 "닫았다" 금지·
switch-cost "닫았다" 금지 전부 유지. **새 성능 판정 0건 · 등급 변경
0건 · 정책 순위 변경 0건.** 상세 `PROJECT_STATUS.md` 최상단 배너
(2차 세션)·"다음 실험 gate" #11 레지스트리(P0-A 행 갱신·kernel_mech
rev7 행 신설·NSL-1 행 신설)·`reports/paper/CLAIM_EVIDENCE_MATRIX.md:704`
(S3, P0-A를 두 번째 L0 관측으로 追記).

이전 rev45: 2026-08-23 (1차 세션, doc-steward — ★★★**규칙층 5라운드,
GPU 지출 0·job 제출 0건 — P0-A·S-6·kernel_mech B6 세 항목이 전부
게이트 #34 1단계(규칙층)에서 멈췄다.** 규칙층 적대 감사(9회,
claims-auditor)가 **집행했으면 예산 전액을 날렸을 결함 2건**
(S-6 E4 `set -u` 사망·F2 OFF 다리 채택률 0[3.146 GPU-hr 결정론적
소실])과 **판정을 거짓으로 만들었을 결함 1건**(P0-A E2 합집합
카디널리티 문턱)을 잡았다. 결과: **P0-A**는 rev6에서 규칙층
수렴(다음은 §10 하네스층 감사[게이트 #34 2단계], 0.17 GPU-hr
미집행) · **S-6**는 사용자 결정으로 **보류(HOLD)**(G18 선례
형태) · **kernel_mech B6**는 판정 완료(등록안이 예산 판단
항목 하나만 닫음, rev7 전체는 여전히 `NO-GO`). ★★**§1(확정
결론)은 이번 세션에서 건드리지 않는다** — 새 성능 판정 0건이다.
HE0·정책 순위·gate #13/#16 "닫았다" 금지·switch-cost "닫았다"
금지 전부 **불변**. §3에 항목81–86 신설(`PROJECT_STATUS.md`
"방법론 게이트" #61–66과 1:1 대응), §4에 living-doc 행 3개
신설(P0-A·S-6·kernel_mech B6). 상세 `handoff-report/
session_handoff_2026-08-23.md`, `PROJECT_STATUS.md` 최상단 배너·
"다음 실험 gate" #11 레지스트리(3행 신설)·#17(2026-08-23 갱신).

이전 rev44: 2026-08-22 (doc-steward — ★★★**전환 비용 재분석
6문장 정본 승격 — 메인 세션, GPU 지출 0·새 측정 0건, claims-auditor
감사 `조건부 승격`→6/6 문구 수정 완료 후 등재.** 대상
`workspace/engine-port/results/kernel_mech/PROMOTION_DRAFT_SWITCH_
2026-08-22.md`(rev2, 확정 문구), 감사 4건(`audit_{switch_cost,
step0,promotion}_2026-08-22/`, `audit_kernel_mech_rev6_2026-08-22/`
VERDICT). ★**핵심**: switch overhead에 처음으로 **device-level
상한**이 생겼다(`s ≤ 0.04 ms/전환`·`d ≤ 0.07 ms/경계`, 가법성
가정·agnostic `adjust_stream_groups` 경로 한정) — 단 **인덱스 불변
경계(n=2,039)의 간극 중앙값(1.81ms)이 전환 경계 두 부류 각각(1.41·
0.88ms)보다 커서 순서관계로는 전환 귀속이 비식별**이고, 진짜
기전은 **prefill 생애주기 경계**(admission +0.91·merge +0.45·둘
다+인덱스불변 +1.29·요청은퇴 +0.34 ms)다. residency(분할 상태
decode forward 지속시간, granite 1.53–1.66×·zamba2 1.73–1.94×,
풀링 1.70×는 인용 금지)는 전환 귀속 상한의 **≈10³배** — §1-8·
§1-17(positioning)과 정합, **HE0 불변**. §1-8 판정어 개정(폐기
벤치 stationary r8 근거 제거)·§1-12 追記·§1-15 각주 신설·§1 신규
행 34(문장2·4·5 원문)·§3 항목9/53 追記(14번째 재발=`phase` 항등식)·
항목78–80 신설(층 라벨 오독·거의-상쇄 잔차·풀링 최빈값/앨리어스
군집). ★★**불변**: 성능 판정 0건·HE0 불변·정책 순위 0건·Gate 2
귀속 전진 0·C2 인용정지 (a)(b) 승계·gate #13/#16 "닫았다" 금지
유지·★**"switch-cost 트랙을 닫았다" 금지 신설**(닫힌 것은 "인덱스
변경 자체가 비쌀 수 있다" 가설뿐 — 컨트롤러 구동 전환 경로·
green→green 전환[0건 관측]·포화 운영점은 미측정). GPU 지출 **0**·
**새 측정 0건·새 성능 판정 0건·등급 변경 0건·정책 순위 변경 0건.**
상세 `PROJECT_STATUS.md` 최상단 배너, "다음 실험 gate" #11
레지스트리 switch-cost 행(신설)·"방법론 게이트" #58–60(신설).

이전 rev43: 2026-08-22 1차 세션 (doc-steward — ★★**`%smid` R0 결과 도착
+ claims-auditor 결과 감사 `CONFIRMED(scoped)` — 등재 가능(조건
4건), 정본 승격.** job **889631**(gpu40, 2026-08-22T01:44:25–
01:46:04, **0.0275 GPU-hr**, exit `0:0`, `git_head=28a972c`).
헤드라인: `%smid`는 이 프로세스·이 기판(A100-SXM4-80GB, eager,
엔진 없는 별도 프로세스)에서 green context를 건너는 **전역 일관
라벨**(`GLOBALLY_CONSISTENT_LABEL` — "물리 SM 인덱스" 아님,
disjoint·union=108=`|D|`·`sizes=[74,34]`=target). R2(서술 한정,
3스코프 필수): `D\S_post=∅` — eager·idle 스트림·이 기판 한정으로
green ctx 생성 자체가 primary 스트림 도달 SM id 집합을 줄이지
않음. 아티팩트 결함 N1(`.txt` 절단으로 `stop` 등 3필드 누락)·
N2(`green_ctx_attached` 필드명이 값의 부정) ⇒ **`.json`만 인용**.
§1-1(Gate 1 블록)에 R0 addendum 추가·§3 항목76·77 신설(N1/N2 보고
층 게이트, 결정론적 열거≠확률 커버리지)·§4 smid_census 행 갱신.
★**불변**: 성능 판정 0건·S3/G1-d(`CLAIM_EVIDENCE_MATRIX.md:704`)
미종결·Gate 2 "PD 분리 자체" 귀속 전진 0·Gate 2-S 크기 인용 셀
1개·§1-1 인용 금지·HE0·정책 순위·gate #13/#16 "닫았다" 금지 전부
그대로. GPU 지출 = **0.0275 GPU-hr** · **새 성능 판정 0건 · 등급
변경 0건 · 정책 순위 변경 0건.** 상세 `PROJECT_STATUS.md` 최상단
배너, `workspace/engine-port/results/smid_census/{smid_l0_verdict_
889631.json, audit_smid_r0_2026-08-21/VERDICT.md}`.
이전 rev42: 2026-08-21 2차 세션 (doc-steward — ★★**kernel_mech
rev3 재감사 → rev4-lite → rev5, 세 판본 연속 규칙층 `NO-GO`**(차단
5·8·7건, 전부 하네스 착수·GPU 지출 전 — 최심층 발견: "커널 안/밖"
판정이 **반사실 선택에 의존**, 사용자 판단 대기) + ★**`%smid` R0가
처음으로 제출됐다**(job **889631**, `PENDING`, 2026-08-14
`CONDITIONAL-GO(5조건)` 원문이 저장소에 없어 7일 만에 소실됐음을
확인, 2층 감사가 조건을 새로 도출해 이번엔 파일로 기록
[`audit_smid_r0_2026-08-21/VERDICT.md`], 지목 결함 수리 후 제출 —
결과는 rev43 참조). §3 항목62에 追記(공허참 PASS가 게이트 #42의
극단형) · 항목75 신설(감사 산출물을 파일로 남기지 않으면 조건이
소실된다). §4에 신규/갱신 living-doc 행 3개(kernel_mech rev3
재감사 결과 추가·kernel_mech rev4/rev5+감사·`%smid` R0 census+감사).
GPU 지출 = job 889631 하나(예상 ≈0.17 GPU-hr, `PENDING`) · **새
성능 판정 0건 · 등급 변경 0건 · 정책 순위 변경 0건 · HE0 불변 ·
gate #13/#16 "닫았다" 금지 불변.** 상세 `PROJECT_STATUS.md` 최상단
배너, `handoff-report/session_handoff_2026-08-21b.md`.
이전 rev41: 2026-08-21 1차 세션 (doc-steward — ★**gate #13 job-축 캠페인
완주 + 양 arm `PASS`**(등록 11.52 GPU-hr, 실측 11.66 GPU-hr) 반영 +
S0(a) 초판 결론 **철회**(claims-auditor REFUTED) + G18 rate-축 프로브
**트랙 보류(HOLD)** + kernel_mech rev3 차단 2건 설계 본문 수리(★2차
세션 재감사에서 `NO-GO`로 갱신됨, 위 참조) + rev40 자신의 P1 판정
과잉 인용 정정[아래 追記(6) 참조]). §3 항목
71–74 신설(블라인딩 자기인용 자기거부 · 부분 격자 확장 산물 ·
비용 비정합 대조 · 태그가 오염을 못 막음). §4에 신규 living-doc
행 4개(G13_RESULTS·S0A_VERDICT·G18 HOLD 문서·kernel_mech rev3).
★★쓸 수 없는 문장 불변: **"gate #13을 닫았다"**(865533 batch⊗regime
앨리어스 불변) · **`Δ_batch`를 측정했다**(배치 축 없음, `CONC=16`
단일) · `grand_mean_r`(M8 3.0613·Ha8 3.1229) arm 비교·2.91/3.058/
3.114 대조. σ_alloc은 2노드·계수 0.400·유효 df≈1로만 표집(정본
gate #13(1)의 ≥3노드 부분 미충족 확정). 부수: 비용 상수 144s/부팅이
실측 145.8s로 검증돼 rev3 §6-8 미해결 항목 해소. **새 성능 판정
0건**(gate #13은 분산 측정) · 결론 철회 1건(S0(a)) · 등급 변경
0건 · 정책 순위 변경 0건 · GPU 지출(세션 합계) 11.72 GPU-hr(캠페인
11.66 + 취소 프로브 0.06). 상세 `PROJECT_STATUS.md` 최상단 배너,
`handoff-report/session_handoff_2026-08-21.md`.
이전 rev40: 2026-08-20 (doc-steward — **P1 프로브 판정 반영:
`UNAVAILABLE (CUPTI×GREEN-CONTEXT)`**(job 886718, `--exclusive
--constrain=hwperf`, node gpu38, 1분55초, 동반 프로브 886752 포함
**GPU 지출 0.032 GPU-hr**). §3 항목52에 追記(6) 신설 — "미확인
리스크"였던 CUPTI×green-context 귀속이 **두 겹 대조**(다리 간:
greenctx exit=9/control exit=0 같은 GEMM 정상 수집·다리 내부: 같은
프로세스에서 green ctx 밖 RNG 커널만 성공)로 관측 근거를 얻어
**실증됨**으로 갱신됐다(단 내부 기전 미분리·A100-SXM4-80GB/driver
580.105.08/ncu 2025.3.1.0/CUDA 13.0.2/이 클러스터 한정, 이식 금지).
⇒ **Stage B(ncu 커널 내부 카운터를 SM 제한 하에서 수집)는 이 기판에서
구성상 불가로 확정 → `kernel_mech` rev3는 Stage A 전용으로 범위
축소**(4세션 이월의 실질 원인 해소). ★★★**이것은 "성능" 판정이
아니라 "도구 타당성" 판정이다** — 깨진 것은 프로파일링이지 green
context 실행이 아니다(`realized_sm=16`으로 정상 실현). **새 성능
판정 0건 · 등급 변경 0건 · 정책 순위 변경 0건 · GPU 지출 0.032
GPU-hr.** 상세 `workspace/engine-port/results/kernel_mech/p1_probe/
P1_VERDICT_2026-08-20.md`(동반 프로브 검토 `P1_886752_REVIEW_
2026-08-20.md`), `PROJECT_STATUS.md` "8B decode-SM 민감도 측정
노트"(실증 확정 배너)·"다음 실험 gate" #11 레지스트리(kernel_mech
P1 프로브 행 신설)·#17(kernel_mech rev3 스코프 확정).
이전 rev39: 2026-08-19 (doc-steward — **gate #13 rev2 규칙층
NO-GO(死因 3건) → rev3 재감사 GO-with-caveats(등록 11.52 GPU-hr,
미제출·여전히 사전등록 아님) 반영 + gate #16 이차 표적(rate 축)
규칙층 발견(rate↓는 목표 (i) 과부하 이탈엔 옳으나 목표 (ii)
`D_itl`/`Δ` 식별엔 반대 방향) + `PROJECT_STATUS.md` "다음 실험
gate" #17의 후보 목록 정정(2건→4건, gate #16 rate 축·S-6 누락 발견)
+ 방법론 게이트 1건 신설(§3 항목70, 방법론 게이트 #50과 대응 —
게이트 #9의 열세 번째 재발: 자기 수리를 검증하는 검사 자신이
항등식이었던 사례 + 변이 테스트 게이트 제안 + B7 재현성 지뢰).
**새 성능 판정 0건 · 캠페인 등급 변경 0건 · 정책 순위 변경 0건 ·
GPU 지출 0(이번 세션 job 제출 0건).**
G16 정본 승격(rev37·§1-33)·G17/E-B1 NO-GO(rev38)는 각각 2026-08-17·
2026-08-18에 이미 완료됐다. 이번 세션은 그 이후를 감사·수리한다 —
전부 규칙층/설계층 판정이고 데이터 캠페인은 실행되지 않았다(gate
#13 rev3는 **밴드 점(11.52 GPU-hr)이 정해졌을 뿐 사전등록 문서도
쓰이지 않았고**(수리 자체가 미감사), gate #16 rate 축은
규칙층 초안 상태다). ★**"gate #16을 닫았다"·"gate #13을 닫았다"고
쓰지 말 것 — 둘 다 불변**: gate #13은 rev3로도 batch⊗regime
앨리어스와 노드·날짜 축 미배선 때문에 닫히지 않고, gate #16은
원문 문턱 판본이 여전히 rate 축에 열려 있다(이번 세션이 rate↓로는
그 축이 닫히지 않음을 추가로 확인했을 뿐이다). 상세
`workspace/engine-port/results/s8_scaleup/
DESIGN_G13_JOB_BATCH_REV3_2026-08-19.md`, `workspace/engine-port/
results/slo_sched/DESIGN_G18_RATE_AXIS_2026-08-19.md`,
`PROJECT_STATUS.md` "다음 실험 gate" #16·#17(갱신)·#11 레지스트리·
"방법론 게이트" #50(신설).
이전 rev38: 2026-08-18 (doc-steward — **G17(payoff 밴드+
`gap_upper` 비식별+sticky 레버)·E-B1(shadow price) 설계 규칙층
NO-GO 2건 반영 + 방법론 게이트 3건 신설(§3 항목67·68·69, 방법론
게이트 #47–49와 대응) + `EXPERIMENT_PLAN_2026-08-18.md` stale 표시.
새 성능 판정 0건 · 캠페인 등급 변경 0건 · 정책 순위 변경 0건 · GPU
지출 0(이번 세션 job 제출 0건).**
G16 정본 승격(rev37·§1-33)은 전날 이미 완료됐다. 이번 세션은 그
결론을 뒤집거나 확장하려는 시도 5건(G17·E-B1·`g2_0` d34 "골짜기"·
용량축·`out`축)을 시도했고 **전부 실패**했다 — 설계 NO-GO 2건 +
메인 세션 자체 재검으로 REFUTED 3건(claims-auditor 회부 없음). ★G17
死因 3건(S2 격자가 `Δ_SLO≥0`을 데이터와 무관하게 강제·sticky가 동거
아닌 단독-at-D를 잼·estimand 검열), ★E-B1 死因(판정 가능 창이 대수로
공집합, `max_running_requests=48` 캡). ★★메인 세션이 정본 인용금지
(33.04, CONSENSUS §33 승격금지(vii))를 등재 다음 날 위반 [CS-OK] → 기계적
차단 도구 신설(§3 항목67). ★★★`results/slo_sched/`를 G16 전용
디렉터리로 오인해 사실 오류 산출·정정(§3 항목68). ★★★정본이 이미
`ILL-POSED`로 판정한 `g2_0_hard` rA5를 판정서를 안 읽고 재분석(§3
항목69, 방법론 게이트 #18 최강 사례[★오인용 정정 2026-09-10:
정본=게이트#14/§3 항목27 — 상세 §3 항목27 追記]). 상세
`handoff-report/session_handoff_2026-08-18.md`,
`PROJECT_STATUS.md` "다음 실험 gate" #17(신설)·"방법론 게이트"
#47–49(신설).
이전: 2026-08-17 rev37 (doc-steward — **G16 캠페인 완료(4블록,
jobs 884336/884410/884411/884412) + claims-auditor 적대 감사 반영,
`G16_RESULTS_2026-08-17.md` rev2 정본 승격. 새 §1-33(신설) + §3
항목65·66(신설, 방법론 게이트 #45·46과 대응). 새 성능 판정 0건 ·
캠페인 등급 변경 0건 · 정책 순위 변경 0건 · GPU ≈3.9 GPU-hr(캠페인
자체, 이번 세션 신규 지출 0 — 감사·문서 반영만).**
양 phase `ITL_SATURATED`(사전등록 §6이 규정한 "정보 있는 음성").
★**"gate #16을 닫았다"고 쓰지 말 것 — 불변**: 닫히는 것은 R2
결정량②(§1-32)의 **재정식화판**뿐이고, 원문 문턱 판본은 **rate 축**에
그대로 남는다. H-1~H-8 판정·exact band·A-2 residency 스코프·
`gap_upper` 비식별 구조 등 전문은 §1-33. 상세
`workspace/engine-port/results/slo_sched/G16_RESULTS_2026-08-17.md`
(rev2)·`PREREG_G16_RULES_REV3_2026-08-16.md`(addendum C/D/E)·
`PROJECT_STATUS.md` "다음 실험 gate" #16(갱신)·"방법론 게이트" #45·46.
이전 rev36: 2026-08-16 (doc-steward, 세션4 — **G16 스모크 2회
통과 + 하네스 결함 2건 해소 + 사전등록 분석기 `g16_analyze.py` 작성·
감사[조건부 GO]·반영 + 블록 1(job 884336) 제출[PENDING] + 등급 변화
후보 1건(H18 PLAUSIBLE→CONFIRMED, 설계 속성) + 정본 자신의 인용 결함
1건 정정(ncu/CUPTI, §3 항목52 追記(5)) + 설계 감사 2건 NO-GO(gate #13·
kernel_mech rev2) + 방법론 게이트 3건 신설(§3 항목62–64). 새 성능
판정 0건 · 캠페인 등급 변경 0건 · GPU 0.272 GPU-hr(스모크 2회) ·
job 제출 1건(884336, PENDING).**
(1) **G16 진행상황은 rev31 관례에 따라 `PROJECT_STATUS.md` "다음
실험 gate" #11 레지스트리에만 등재**(CONSENSUS 신규 항목 없음) —
스모크 2회(884292→하네스 결함 2건 발견→`37cf6b8` 수정→884320
`G16_SMOKE_OVERALL=PASS`), 분석기 작성(커밋 `4f05dce`)→claims-auditor
조건부 GO→반영(F1–F4/S1/S6, 커밋 `8311d6c`), 블록 1 제출·PENDING.
★기존 배너 불변: **"gate #16을 닫았다"고 쓰지 말 것**(재정식화판만
닫음, rate 축 원문 문턱 판본 잔존). (2) **H18 PLAUSIBLE→CONFIRMED**
(addendum B-3 승격 조건 충족 — arm별 `boot_s` 884292
32.7/32.7/32.7초·884320 32.8/32.7/32.8초로 위치-0 arm이 cold-cache
페널티를 안 문다. 하네스 설계 속성이지 성능 판정 아님, PROJECT_STATUS.md
등재). (3) ★★**정본 자신의 인용 결함 정정**(kernel_mech rev2 감사
F3에서 발견, §3 항목52 追記(5)) — 정본이 `_ncu_target.py:73-74`
("ncu profiling always runs at full GPU")만 인용하고 그 **다섯 줄
위(68-71)**의 CUPTI×green-context 비호환 사유를 인용하지 않아 왔다.
참이면 kernel_mech Stage B는 이 기판에서 구성상 불가하나, `error
code 9`엔 저장소가 3가지 경합 귀속을 갖고 있어 **아직 미확인
리스크로만 등재**(판별기 = Stage 0′ P1 프로브, 발화 시 라벨은
`UNAVAILABLE (CUPTI×GREEN-CONTEXT)`). (4) **설계 감사 2건 NO-GO**
(GPU 0, PROJECT_STATUS.md 레지스트리 등재, CONSENSUS 신규 항목 없음
— C2-R rev1/G16 registry-only 관례를 따름): **gate #13** job/node축
설계(`DESIGN_G13_JOB_BATCH_2026-08-16.md`) — 지정 1차 결정량
"between-job SD of r은 부분 항등식"·"Ha8 검정력≈0" 둘 다 REFUTED,
UB95 규칙이 부팅 잡음을 job 축 통제로 오판. **kernel_mech rev2**
(`DESIGN_KERNEL_MECH_REV2_2026-08-16.md`) — `wave_eff`가 ncu
메트릭이 아닌 수제 유도를 되살림(게이트 #36 死因 재생)·§3.2 부호
반대로 위험구간 통과·`ncu --pid` 존재하지 않는 옵션. 둘 다
**"닫혔다"고 쓰지 말 것**. (5) **방법론 게이트 3건 신설**(전부
아래 §3): #42(항목62) 게이트가 자기 실패를 성공으로 라벨링(교훈
항목21의 거울상) · #43(항목63) 분석기가 사전등록 기호를 조용히
재정의하면 자기 대조를 깨고 중심 산출물을 침묵시킴(+메인 세션
오진 1건 기록) · #44(항목64) 양성대조의 빈 서명 구멍. 상세
`handoff-report/session_handoff_2026-08-16.md` §4-0–4-7.
이전 rev35: 2026-08-16 (doc-steward — **gate #16 사전등록 규칙→
하네스 2단 감사 완주 반영(`workspace/engine-port/results/slo_sched/
PREREG_G16_RULES_REV3_2026-08-16.md` rev3+addendum A+B) + engine-porter
이관 1건 해소(`he2_bench.sbatch:92`, 커밋 `dadb851`) + 방법론 게이트
2건. 새 성능 판정 0건 · 등급 변경 0건 · GPU 지출 0 · job 제출 0
(스모크 미제출).**
(1) **G16 사전등록 자체는 rev31 관례에 따라 `PROJECT_STATUS.md` "다음
실험 gate" #11 레지스트리에만 등재**(CONSENSUS 신규 항목 없음) — 규칙
감사 GO → 하네스 감사 NO-GO(4개 사유, `PIN_GATE=0.80`이 7 arm 전부
배제·H3 검출이 항등식 포함) → addendum A 수정 10/10 → 재감사 GO →
addendum B 수정 5/5, **미제출**(≈4.0–5.5 GPU-hr, 스모크 0.2–0.35).
결정량 재정식화(`Δ_SLO` 단일 60ms 점 → 사다리 함수, 아래 §3 항목60
(ii) 참조) 결과 payoff는 ITL SLO≲58.6ms 구간에만 존재함이 도출됐다.
★**"gate #16을 닫았다"고 쓰지 말 것** — 닫는 것은 R2 결정량②(§1-32)의
**재정식화판**이고, 원문 문턱 판본은 **rate 축**(gate #16 이차 표적)에
남는다(rev3 §1 C1). (2) **`he2_bench.sbatch:92` 게이트 #7 버그 잔존분
해소**(커밋 `dadb851`, `dur=max(dur,d)`→`dur+=d`) — rev34가 "engine-
porter 이관 목록에 추가"라 적었던 항목이 이번 세션에 실제로 수정됨.
과거 `HE2_RESULT` 라인 영구 인용 금지는 **불변**, 정본 §1-19/§1-20
숫자는 이미 `sum(dur)` 독립 재계산으로 무사 확인돼 재확인 불요(§1-19
문구 갱신). (3) **방법론 게이트 2건**(둘 다 아래 §3): (a) 게이트 #9
**열한 번째 재발**(항목60) — 감사 대상이 아니라 **검증하는 쪽**
(메인 세션의 독립 검증 스크립트·claims-auditor 자신의 1차 권고 자기
반증)에서도 항등식이 재발. (b) **신규 #41 — telemetry는 공짜
관찰자가 아니다**(항목61) — `observe_scheduler`가 모든 sync마다
실행돼 `--disable-overlap-schedule`에서 임계경로 비용을 지불하고,
2026-07-15/18 sgptv 격자(HE0/HE2 헤드라인 다수의 근거)는 telemetry
없이 돌아 telemetry-ON 캠페인과의 절대값 직접 비교가 빌드 드리프트+
계측 오버헤드의 합이 됨 ⇒ ⚠️**기존 "긴장 A(HE2 vs C2)"가 정확히 이
패턴(telemetry OFF vs ON)이며 그 미통제 인자 목록에 telemetry 유무가
없었음을 목록으로만 등재**(정정은 다음 세션). (4) 부수: 커밋
`17fcac3`(제목 `gate #16 dynamic-vs-static grid harness`)은 G16이
dynamic-vs-static 실험이 아니므로(그건 HE0 트랙, rev3 §10-7이 명시
분리) 제목 오류 — 본문은 정확, history 재작성 안 함, `PROJECT_STATUS.md`
"다음 실험 gate" #11 G16 행에 문서 층 정정 메모만 남김. 상세
`handoff-report/session_handoff_2026-08-16.md` §14–19.** 이전
rev34: 2026-08-16 (doc-steward — **R1·R2 재분석 정본 승격
(`workspace/engine-port/results/slo_sched/ORACLE_REANALYSIS_2026-08-16.md`
rev2 = result-analyst 산출 + claims-auditor 적대 감사, GPU 0 · 새 서빙
실험 0건). 새 성능 판정 0건 · 등급 상향 0건 · 등재 내역 = provenance
확정 1건(R1, §1-19/§1-20) + 음성 결과 1건(R2, 신규 §1-32) + 코드 결함
1건(영구 인용 금지) + 방법론 게이트 2건.**
(1) **§1-19 "+2.1%" provenance 확정** — 독립 재현이 phase-mean
**+2.28/+2.35%**(정본 표기와 정합, "+2.1%"은 반올림 2자리 값끼리 계산한
결과였음이 확인됨)와 하네스 자신의 pooled trace-level **+5.88/+6.12%**
(phase B duration이 pooled 가중치의 ~78%)로 갈림을 확정하고, **정본
goodput 술어(TTFT≤3s ∧ 요청-내부 token-ITL p95≤60ms)로 재채점하면 phase
B가 5 arm×2 rep 전부 joint 0/192 완전분리 — 오라클 자체가 미정의**임을
확정(claims-auditor 1차 산출 그대로 재현, 독립 재확인 완료).
(2) **§1-20 "+16%"에 caveat 2건 추가** — (a) 정본술어로도 견딤
(**+16.54%**, legacy 재현 +16.23%)이나 ITL 도너가 d24/d34 완전 동률
(99.7396%)이라 **"116"은 tie-break 의존**(d34 택하면 126), (b) TTFT
임계 ±10%(41점 스캔)에서 **+0.00%~+19.75%로 비단조 요동**, 구조(도너
d16 vs d24+)는 41점 중 39점만 불변. (3) ★**신규 §1-32 — R2 음성 결과
등재**: `sgptv{Lo,Hi}` rate-swing 격자(n=4, 정본술어)에서 **"+16%" 크기는
재현되지 않는다**(어떤 재표집·부분집합에서도 최대 +5.64%) — 그러나
**"116>108 coupling tax가 없다"는 등재 금지**다: 결정량
`SM합>108 ⟺ D_itl>D_ttft`가 HI의 TTFT-argmax=격자 최대 decode arm(d44)
이라 **항등식**(검정력 0)이었다. (4) ★**방법론 게이트 #9 열 번째 재발 +
게이트 #18 사례**[★오인용 정정 2026-09-10: 정본=게이트#14/§3
항목27 — 상세 §3 항목27 追記](둘 다 §3 항목59 신설) — rev1이 위 항등식을 증거로
제시했고, 그 항등식은 `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §2.3(2)에
**이미 문자 그대로 적혀 있었다**(저장소가 이미 가진 진단을 자기 산출물에
적용하지 못함). (5) §3 항목39에 追記(재현 경로 결손 3회차, 이번엔 등재
시점에 닫힘) — `unpaired_bootstrap_ci` import-only·미호출·
`bootstrap_over_arms` 죽은 코드였던 rev1 결손이 rev2에서 실제 배선되고
claims-auditor 독립 재구현값과 일치 확인됨. (6) ★**코드 결함 영구
등재**: `he2_bench.sbatch:92`가 아직 `dur=max(dur,d)`(게이트 #7 버그
잔존, `sharegpt_vary_bench.sbatch:92`만 수정됨) ⇒ **`he2_*.out`의
`HE2_RESULT` 라인은 정확히 약 3× 부풀려져 있다 — 인용 영구 금지**(단
정본 §1-19/§1-20 숫자 자체는 `sum(dur)` 독립 재계산으로 무사함이
확인됨). `he2_bench.sbatch:92` 수정을 engine-porter 이관 목록에 추가.
"다음 실험 gate" #14(R1)·#15(R2)를 **"실행 완료"**로 갱신(#15는 부분
달성 — 결정량①만, 비-과부하 판본 미달성) + **#16(HI에 d54 이상 arm을
n≥4로 추가) 신설**을 최우선 gate로. 상세
`ORACLE_REANALYSIS_2026-08-16.md`(rev2), `PROJECT_STATUS.md` "다음
실험 gate" #14–16·"방법론 게이트" #40, `handoff-report/
session_handoff_2026-08-16.md`.** 이전
rev33: 2026-08-16 (doc-steward — **두 병행 세션 정합성 반영:
"상금 크기" 논증(`PRIZE_SIZE_ARGUMENT_2026-08-16.md`, rev3, claims-auditor
적대 감사 완료)을 §4 살아있는 문서 표에 등재 + 그 감사가 찾은 인용금지·
강등 전파 결손 5건(원 4건 + 코디네이터 지적 1건) 정정. **새 성능 판정
0건 · 정책 순위 변경 0건 · GPU 지출 0 · 어떤 claim의 등급도 변경 없음
— 표기·전파·정합성 정리만.** (1) §1-4 "7.24s" 인용금지를
`CLAIM_EVIDENCE_MATRIX.md` Claim C·`venue_positioning.md`(§0.1·C3)에
전파(원 미전파에 `PRIZE_SIZE_ARGUMENT` rev1이 실제로 걸렸었음, rev2에서
자체 정정). (2) §1-19에 §1-20과 동일 근거의 강등 배너 + 집계(phase-mean
vs pooled)·술어(legacy mean-ITL vs 정본 p95) 재작성 대상 표시 추가(숫자
자체는 R1 재분석 완료 전까지 미승격, "다음 실험 gate" #14 신설). (3)
§5-5·§1-17 본문에 스코프 배너 부착 — "천장 확정"이 뜻하는 것은 **달성된**
정책 계열(HE0)뿐, **달성 가능한 천장**이 아님(§3 항목57 신설). (4)
`EXPERIMENT_ROADMAP.md`의 국소 ε 밴드(16→24/44→92)에 인용정지 (a) 표기
부착. (5) `C2R_RESULTS_2026-08-16.md` §0·§7이 같은 날 §3 항목56(A)가
금지한 percentile CI를 caveat 없이 헤드라인으로 쓰고 있던 것을 발견·
역전파(t(5) 병기 + 과소피복 사유 + JSON 포인터 강등) — §3 항목58(신설)로
"인용금지는 원 아티팩트 문서로도 역전파하라"를 방법론 게이트화(#39).
"다음 실험 gate" #14(R1: he2 재채점 정식 등재)·#15(R2: sgptv
TTFT⊗ITL 분해) 신설, 게이트 #9 아홉 번째 재발 대응 양성대조 조건
2건 병기. §3 항목57(HE0⇏천장소멸)도 신설, 방법론 게이트 #38. 상세
`handoff-report/session_handoff_2026-08-16.md` §4-5,
`PRIZE_SIZE_ARGUMENT_2026-08-16.md`.** 이전
rev32: 2026-08-16 (doc-steward — **C2-R 캠페인 결과 등재:
M8·Ha8의 신규 점추정 2건 등재, 기존 값 교체 아님(대체값일 뿐 심판이
아니다) · C2 등급 무변경(CONFIRMED scoped) · 인용정지 (a)(arm별 ε·순위)·
(b)(깨끗한 셀 CI·"n=4") 둘 다 유효(해제 0건) · 기존 Δ·p값·크기 인용 셀
(Zamba2 r2 단일)은 한 글자도 안 바뀐다.** 사전등록 `PREREG_C2R_RULES_REV2_
2026-08-15.md`(rev2 GO) 집행 결과(jobs 883574=M8·883575=Ha8, 각 12부팅) —
result-analyst 분석 + claims-auditor 적대 감사 완료, 메인 세션은 운영
지표(부팅 성공·H7·실현률)만 직접 확인. **정본 인용 문구(claims-auditor
지정, 그대로 채택)**: "`r_M8(16) = 3.058`, `r_Ha8(16) = 3.114`(ctx1024,
realized SM16/SM92, `decode_bs=16`, job 883574/883575, gpu43, 1시간,
`n_indep=6` 부팅). 동반 구간은 **within-job 부팅 구간이며 재현
불확실성이 아니다** — 보수적으로 **t(5) [3.056, 3.060] · [3.077,
3.155]**를 쓰고, **job/node/날짜 축은 미측정(n=1)**임을 병기한다."
★**percentile 부트스트랩 CI는 정본 본문에 쓰지 않는다** — 감사자 실측상
**일관되게 과소피복**(M8 1.36×·Ha8 1.55× 더 좁음), 원자료 JSON 포인터로만
남긴다. seed∈{1,2,3,99} SD 변동 ≤1.5%(부트스트랩 seed는 결과를 만들지
않음)이나 이는 **재표집 잡음**만 배제할 뿐 **재표집되는 모집단**(boot
단위, job/node/day 축 부재)의 문제는 그대로다. (2) Ha8은 실현률 0.80에
12/12 미달(arm의 성질로 보임, 감사 N5 미해결). (3) ★★★양성대조가
**항등식**이었다(방법론 게이트 #9 **아홉 번째 재발**) — 대조는
헤드라인이 안 쓰는 코드 경로만 실행했고 표적값 자체가 같은 루프의 또
다른 복사본 산출물, 공백을 메운 것은 claims-auditor의 독립 재구현
— 단 ★그 재구현 코드(`indep.py`·`legacy.py`)는 **스크래치에만 있고
저장소에 없다**(재현 경로 미보존, 2026-08-14 E-1a errata와 동형).
(4) 엔진 빌드 정정 — 865493 대비 매니페스트 11→15 파일, hot path 3종
추가(`scheduler.py`·`holb_probe.py`·`zamba2.py`). (5) guard 고원 —
채택 구간이 전부 미관측 창 안이라 (16,16)은 보간. **등재 금지**:
"C2-R이 2.36–2.91×보다 위"(범주 오류, batch/job 분해 불가)· 인용정지
(b) 해제(범주 오류, T8·Hs8 미재측정)·N1/N2 해결(교차-job 대조 0건,
미해결)·C2 등급 변경. 상세 §3 항목56(신설)·18(追記). 이전
rev31: 2026-08-16 (doc-steward — **새 성능 판정 0건 · 정책 주장
0건 · 기존 Δ·p값·크기 인용 셀(Zamba2 r2 단일)·등급은 한 글자도 안 바뀐다
— 등재 3건뿐: (a) C2-R 사전등록(rev1 NO-GO/rev2 GO)을 `PROJECT_STATUS.md`
"다음 실험 gate" #11 레지스트리에 추가(CONSENSUS 신규 항목 없음, 레지스트리는
PROJECT_STATUS 전용이라는 기존 관례 유지), (b) §3 항목55(신설) + 방법론
게이트 #37 신설 — "적대 감사에는 합격 기준과 단일 판정 질문을 함께
줘라"(⚠️메인 세션 진단, claims-auditor 감사 없음 — "현재 작업가설"로
인용), (c) §3 항목50 addendum3(신설) — 붕괴 keepalive 프롬프트 토큰 수를
"1793"에서 실측값 **1794**로 표기 정정(1792 초과·HTTP 400 전량 거부라는
결론·기전은 완전히 불변), 같은 정정을 §1 항목29(B-1)에도 반영.** 이전
rev30: 2026-08-15 (doc-steward — **새 성능 판정 0건 · 정책 주장
0건 — result-analyst의 C2 헤드라인 job 구성 감사를 claims-auditor가
적대 검증(완료, 반증 3건 포함), 기존 Δ·p값·크기 인용 셀(Zamba2 r2
단일)·등급은 한 글자도 안 바뀐다.**
(A) **rev29 자신의 서술 오류 정정**: rev29 (A)·`PROJECT_STATUS.md` G-1·
`NOTES_D54_ANCHOR_2026-08-03.md`가 job 865533의 keepalive 붕괴를
**"Ha8 arm 한정"**으로 적었으나, 원자료는 **4 arm(Ha8·Hs8·M8·T8) 전
20셀 전부**임을 보인다(셀당 거부 23,404–23,741건, `keepalive_done=0`).
어제(2026-08-15) 등재한 서술이 바로 다음 감사에서 범위 오류로 드러난 사례 — 정정
자체와 함께 "등재 직후 재발" 사실을 기록한다(§3 항목50 追記2). 이 A건은
claims-auditor 적대 검증의 대상이 아니었고(B/C만 검증 대상) 그대로
유지된다.
(B) **C2 헤드라인(2.36–2.91×, 4 arm) job provenance 감사 —
claims-auditor 적대 검증 완료, 판정=등급 유지 + 인용 정지 2건
신설(§3 항목54).** **생존(반증 실패, 그대로 인용 가능)**: 헤드라인
4셀 중 Ha8·M8·Hs8은 양 다리 100% job 865533 단독, T8도 SM92 다리는
865533 단독(1차 원인=하네스 `t0_monotonic_s` 결손, keepalive 붕괴
아님); 58 매칭 셀의 조건부 ITL 차 −0.18%±0.62%(최대 2.20%)는
claims-auditor의 3중 추가 반증 시도(헤드라인-다리만 재집계·`tok_idx`
매칭·`pf_bs` 매칭)에서도 살아남았다. **반증됨**: (i) "깨끗한 런
단독 재계산 T8 2.388×·Hs8 2.687×를 CI·n=4와 함께 인용 가능" —
T8 b16의 865493/d16 rep1–4가 실은 **서버 부팅 1회**(다리당
`n_indep=1`, rep는 의사반복)라 CI는 실제로 약 2배 넓다([2.368,2.408]),
점추정만 `n_indep=1` 명시 하에 인용 가능. (ii) "Ha8은 b12가 양 다리
0건이라 FINDINGS 지침을 구조적으로 만족 불가" — 귀속 오류, SM92
다리는 오히려 깨끗한 런(865493)이 b16까지 도달한다(33,344건); 사실은
"865533에서 미도달, 865493은 SM92에서 b16 도달"뿐. **신규 발견(감사가
추가)**: arm별 ε 순서(T8<Hs8<Ha8<M8)는 슬라이스 산물 — 4 arm 공통
batch(b=1)에서는 순서가 완전히 뒤집힌다(Ha8<Hs8<M8<T8, 폭
0.118→0.038) ⇒ **arm별 ε·arm 간 순위 인용 정지**. T8/M8/Hs8은 b12,
Ha8은 자기 최대 b9를 쓰는 **이질적 batch 추출 규칙**이었다는 것도
확인. **종합 판정(claims-auditor)**: "레버 존재, 2.3–2.9× 대역,
4 arm 전부"는 **CONFIRMED(scoped) 유지**, 단 **인용 정지 2건 신설**
(arm별 ε·순위 / 깨끗한 셀 CI·"n=4" 표기). 상세 §3 항목54.
(C) **게이트 #12 ctx 스코프 서술 — REFUTED, 재정정(§3 항목51 追記).**
result-analyst의 원 addendum("수치는 ctx4096 한정, 기전은 ctx-무관")은
claims-auditor의 독립 재집계로 **반증**됐다 — ctx1024의 SM92
max(decode_bs)는 865493 21/23/21/23·865533 16(전 arm)으로 ctx4096의
4/12보다 훨씬 높아, ctx1024 자체가 "기전이 ctx-무관하게 항상
구속한다"는 서술의 **반례**다. **정정된 명제**: B-폐쇄는 **λ(L)이
작을 때만 구속한다**(prefill 서비스율 λ가 prompt 길이 L의 함수이고,
L이 짧으면 λ가 커 폐쇄가 안 걸릴 수 있다) — "ctx-무관"이 아니라
**regime-의존**. 상세는 이 문서 §3 항목50(追記2)·51(追記, 재정정)·
54(신설, 재정정), `PROJECT_STATUS.md` "8B decode-SM 민감도 측정
노트"(재정정)·"다음 실험 gate" #12(재정정)·G-1(追記2),
`workspace/engine-port/results/s8_scaleup/
AUDIT_C2_HEADLINE_JOB_COMPOSITION_2026-08-15.md`(1차 산출,
result-analyst — 위 반증 3항목 포함 원문 보존), claims-auditor 적대
검증(원자료 파일 위치 미확정, 다음 세션 편입 요망),
`NOTES_D54_ANCHOR_2026-08-03.md`(Addendum 2, A건만 대상), `reports/
paper/CLAIM_EVIDENCE_MATRIX.md`(Claim A 각주, 재정정). ⚠️**provenance**:
B/C는 **result-analyst(1차) + claims-auditor(적대 검증) 산출**이고
**메인 세션(doc-steward)은 독립 재확인한 것이 없다**. 이전 rev29:
2026-08-15 (doc-steward — **새 성능 판정
0건 · 정책 주장 0건 — 세션 종료 정본 반영 4건, 기존 Δ·p값·크기 인용
셀(Zamba2 r2 단일)·등급은 한 글자도 안 바뀐다.** (A) keepalive 오염이
§3 항목50 caveat(ii)를
구체화(addendum, §3 항목28과 대응 — 새 사실 아니라 기전 특정)+
`NOTES_D54_ANCHOR_2026-08-03.md`/`PROJECT_STATUS.md` G-1의 "byte-identical/
engine-tree churn" 서술에 dated 정정(mtime 증거로 865493이 그 파일을 쓸 수
없었음을 확인). (B) decode batch 도달성의 구조적 폐쇄를 실험 게이트로
등재(§3 항목51, **claims-auditor 산출·메인 세션은 T8 행 하나만 재확인**,
provenance 명시). (C) ncu/nsys 도구 사실 4건으로 "커널 단위 측정 0건"에
운영점·green-ctx 스코프 주석(§3 항목52). (D) 방법론 게이트 #35·#36
신설(§3 항목53). 상세는 이 문서 §3 항목50(追記)·51·52·53(신설),
`PROJECT_STATUS.md` "다음 실험 gate" #12(신설)·"8B decode-SM 민감도 측정
노트"(스코프 주석 추가)·"방법론 게이트" #35·#36, 메모리
`deconfound-measurement-lessons.md` 항목35·36·`scale-8b-sm-sensitivity.md`,
원자료 `handoff-report/session_handoff_2026-08-15.md`. 이전 rev28:
2026-08-14 (doc-steward — **새 성능 판정 0건 — E-1a
Tier 2 처리(claims-auditor 판정 T2-1 조건부 채택 §3 항목50·T2-2 보류
[사전등록 addendum]·T2-3/T2-4 기각[T2-4는 §1-25 追記로 재확인만])
+ RESUME.md push 프레이밍 정정, 기존 Δ·p값·크기 인용 셀(Zamba2 r2
단일)·등급은 한 글자도 안 바뀐다.** 상세는 이 문서 §3 항목50(신설)·
§1-25(追記), `PROJECT_STATUS.md` "다음 실험 gate" #11(레지스트리 자체는
불변, T2 시리즈는 그 NO-GO 판정을 뒤집지 않는다), `workspace/engine-port/
results/bsweep_regime/PREREG_E1_BSWEEP_REGIME_2026-08-14.md`(addendum,
사전등록 자체는 여전히 미제출)·`E1A_ARTIFACT_ERRATA_2026-08-14.md`(신설)·
`workspace/engine-port/RESUME.md`(Git push 이력 절 정정, CONSENSUS
비대상). 이전 rev27: 2026-08-14 (doc-steward
— **새 성능 판정 0건 — 정본 결함 정정 2건 + Tier 1 등재 5건, 기존
Δ·p값·크기 인용 셀(Zamba2 r2 단일)·등급은 한 글자도 안 바뀐다.**
**(A) ε 표기 정정** —
`PROJECT_STATUS.md` "8B decode-SM 민감도 측정 노트"의 "C2 구간 평균
ε≈0.48–0.56"이 변환식(`ε=log(ratio)/log(92/16)`)과 불일치했다(정답
[0.491,0.611]). 2026-08-14 E-1a(`workspace/engine-port/results/
bsweep_regime/e1a_preanalysis_2026-08-14.json`)의 원자료 직접
재산출(T8 0.492·Hs8 0.543·Ha8 0.599·M8 0.610)이 변환식 재계산과
일치해 **ε≈0.49–0.61로 정정**한다. 옛 값은 오히려 **인용 금지된
SM16/SM108 열**(비 2.60–2.96×, `FINDINGS_8B_2026-07-28.md` §2)을
`log(108/16)`로 변환한 [0.488,0.568]과 더 가까워 **claims-auditor
가설(인용 금지 열의 수치 혼입)이 지지된다.** ITL 비 2.36–2.91×(C2
CONFIRMED scoped) 자체는 **불변** — 바뀐 것은 파생 ε 표기뿐이다.
같은 정정을 `reports/paper/CLAIM_EVIDENCE_MATRIX.md`의 동일 인용에도
반영(Tier 2 전파, 원문 미덮어쓰기·괄호 addendum). **(B) Ha8 B-라벨
정정** — `TRAFFIC_ROOFLINE_DIAGNOSTIC_2026-08-11.md` §3.4의 Ha8 행이
`B` 열에 9를 적으면서 `B×KV`/`B×2·state`는 **B=12로 계산돼 있었다**
(검산: `5.734=12×0.4779`, B=9라면 4.301이어야 함). 행 라벨(B=9,
§5·§6.1·§6.5와 일치하는 실제 측정 B)로 재계산하면 Ha8 weight share는
70.1%가 아니라 **75.80%**다. §6.1의 Ha8 924 GB/s는 이미 **올바른
B=9 트래픽(29.10 GB)**을 쓰고 있어 **영향 없음**(총 31.449 GB로
계산하면 998.7 GB/s가 나와 다르다) — §3.4와 §6.1이 서로 다른 B를
쓰고 있던 **문서 내부 불일치**였다. 헤드라인 "스텝 트래픽 68–94%가
weight"(하한 M8 68.6%)·achieved_BW 하한 45.4%(=924/2039, rev26)·
그 밖의 어떤 판정도 **불변**. §12(신규 addendum)로 원문 미덮어쓰기
정정. **(C) Tier 1 등재 5건**: (1) **방법론 게이트 #34(신설, §3
항목49)** — "규칙 먼저 감사, 하네스는 그 다음" 2단 규율: 2026-08-14
사전등록 4건(LTSM P1·E1-b/c·`%smid` R0·E-1) 감사 결과 3 NO-GO·1
CONDITIONAL-GO, 차단 결함이 예외 없이 하네스/스코어러 구현 층이었고
셋(LTSM P1·E1-b/c·E-1)은 **도구 자신이 거짓 음성/양성을 산출**했다
— E-1은 메인 세션 자신이 작성해 같은 결함을 냈다는 점에서 개인
부주의가 아니라 **구조적 실패 모드**임을 보인다(메모리
`deconfound-measurement-lessons.md` 항목34와 대응). (2)
`PROJECT_STATUS.md` "다음 실험 gate" #11에 **미제출·감사 차단
사전등록 4건 레지스트리** 등재(목적=다음 세션의 재제출 방지, "가설
반증"으로 오독 금지). (3) engine-porter 이관 신규 3건 — `sgl_kernel/
spatial.py`(venv본) 래퍼가 `res[2]/res[3]`(realized SM 수)를 버림
(C++ `greenctx_stream.cu:84-97`은 반환), `smid_l0_census.py:410`
(`census_kernel.cache[dev]`, 존재하지 않는 속성 추정)이 죽은 코드에
`:523/:529` 가드가 `None`을 fail-open, `g2s_e1b_premise.py:295-333`이
`M<36`에서 `frac`을 조회하지 않음 — 기존 이관 4건은 여전히 미해결임을
재확인만(코드 미수정). (4) **C2 `sd_rep(ε)` 실측값으로 수입값 교체**
(방법론 게이트 #32의 새 사례, §3 항목46 追記) — "rep 간 sd 0.01–0.07"을
E-1a 원자료 직접측정(44→92: Ha8 **0.0102**·T8 **0.0083**)으로
대체한다, ITL 수준 rep CV는 0.2–0.7%. (5) `%smid` R0 §0.1 payoff
항목1(`log(108/34)` 분모 정정)은 **정정 대상 없음이 이미 rev26에
반영**돼 있음을 재확인(중복 등재 안 함). 상세 `PROJECT_STATUS.md`
"8B decode-SM 민감도 측정 노트"·"다음 실험 gate" #11·"방법론 게이트"
#32(追記)·#34(신설), §3 항목46(追記)·49(이 문서), `reports/paper/
CLAIM_EVIDENCE_MATRIX.md`, `TRAFFIC_ROOFLINE_DIAGNOSTIC_2026-08-11.md`
§12(addendum), `workspace/engine-port/RESUME.md`(운영 사실 — git push
이력·병렬 세션·PAT 노출, CONSENSUS 비대상이라 여기엔 판정 없음).
이전 rev26: 2026-08-14 (doc-steward — **새 성능 판정 0건 —
정본 정정 1건 + 신규 결과 등재 1건, 기존 결론은 뒤집히지 않는다(오히려
강화 방향).** **(A) 하드웨어 오식별 정정** —
`workspace/engine-port/results/s8_scaleup/TRAFFIC_ROOFLINE_DIAGNOSTIC_
2026-08-11.md`(§6.2·§6.5·§9·부록A)가 `nvidia-smi -q`로 하드웨어를 읽은
노드가 **로그인 노드(glogin01, `NVIDIA A100 80GB PCIe`)**였는데, 실제
측정 캠페인(jobs 865289/865533)은 **컴퓨트 노드**(`sacct`로 확인한
gpu36·gpu38·gpu40)에서 돌았고 컴퓨트 노드는 **SXM4**다(job 882374가
gpu43에서 `torch.cuda.get_device_name()`=`NVIDIA A100-SXM4-80GB` 직접
관측, `scontrol show node`로 gpu36·gpu40·gpu43 동일 feature
`A100-80GB_8,hwperf` 확인 — 파티션 동질). `s8_scaleup/`의 job 아티팩트
전체(`*.out *.log *.err *.json *.jsonl`)에 `"A100 80GB PCIe"` 문자열은
**0건** — 하드웨어 식별이 측정이 일어나지 않은 기계에서 읽혀 컴퓨트
노드 결과 문서에 들어갔다. **정정**: 사양 BW **1935→2039 GB/s**(SXM4
mem clock 1593 MHz), achieved_BW 비율 **48–61%→45.4–57.7%**(×0.949),
ridge point **161→153** FLOP/byte, decode AI≈8.2는 ridge의
**5.1%→5.4%**. **어떤 판정도 뒤집히지 않는다** — "고-SM 평탄화를 HBM
포화로 서술 금지"의 근거는 비율이 더 낮아져 **더 강해지고**,
"compute-bound 아님"도 불변. 방법론 게이트 #32(항목46)에 **새 사례로
追記**(숫자 층이 아니라 하드웨어 식별 층, #32를 만든 바로 그 문서가
같은 종류의 오류를 두 번 냄) — 실무 규칙 추가: 하드웨어 사양은 측정이
실제로 실행된 노드에서 읽어 job 아티팩트에 기록하라(로그인 노드와
컴퓨트 노드가 다른 SKU일 수 있다 — 이 클러스터가 실제로 그렇다).
**(B) 신규 결과 등재** — E-3 realized SM count 프로브(사전등록
`workspace/engine-port/results/smsplit_realized/
PREREG_SMSPLIT_REALIZED_2026-08-14.md`, GPU 비용 ≈0): `pdmux_context.
divide_sm()`으로 얻은 `(74,34)`·`(54,54)`·C2 스윕 5지점(92/16, 84/24,
64/44, 54/54, 16/92) 전 7지점에서, green-context 원시함수의 realized
반환값이 요청값과 **정확히 일치**했다(Δ=0, `realized_sum=108` 전 대상)
— glogin01(PCIe)·컴퓨트 노드(job 882374, SXM4) 두 하드웨어에서 레코드
완전 일치, 판정 `REQUEST_EQUALS_DRIVER_REPORTED_PARTITION`. **허용
문장**: "드라이버가 보고하는 green-context 파티션은 이 격자에서
요청값과 일치하며 반올림이 없다(드라이버 자기보고 층)." **금지**: 이는
**드라이버 자기보고**이지 하드웨어 실행 층이 아니다 — §1-1 Gate 1
블록의 기존 인용 금지("실현 파티션을 **측정**했다" 등)는 **그대로
유지**되고, `%smid`의 SM id 집합 disjointness 질문은 전진 0, 기존
캠페인 판정문에 사후 부착 금지, 성능·정책 주장 0건. 부수 함의: `%smid`
R0 §0.1의 `log(108/34)` 분모 정정 payoff는 정정 대상이 없음이 확인(34는
요청값이자 드라이버 보고 realized 값), F2 "다섯 번째 세계"는 개수
층에서는 관측되지 않음(id 집합 층 미측정). 이 프로브가 §(A)의 하드웨어
오식별을 발견한 결정적 근거다. **신규 방법론**: §3 항목46에 새 사례
追記(하드웨어 식별 층 재발). 상세 `PROJECT_STATUS.md` "8B decode-SM
민감도 측정 노트"·"확정된 결과" 1번(E-3 블록)·"방법론 게이트" #32,
§1-1(이 문서, E-3 블록)·§3 항목46(追記), `TRAFFIC_ROOFLINE_DIAGNOSTIC_
2026-08-11.md` §11(addendum)·`FINDINGS_8B_2026-07-28.md` §7 C-5
(addendum)·`workspace/engine-port/results/smsplit_realized/
PREREG_SMSPLIT_REALIZED_2026-08-14.md`(addendum 2)·`workspace/
engine-port/RESUME.md`(환경 사실).
이전 rev25: 2026-08-14 (doc-steward — **새 성능 판정 0건.
문서 층 정리 — 기존 Δ·p값·크기 인용 셀·등급은 한 글자도 바뀌지
않는다.** (1) **§3 항목47(신규)**: 방법론 게이트 #26("배관 스모크")의
발동 조건이 "캠페인" 단수라 <1 GPU-hr 조각으로 쪼개면 회피된다는
구멍 — 2026-08-11 세션이 검토만 하고 제출하지 않은 GPU 실험 4건
(P1/E1-b·c/`%smid` P1+P2/G1-a, 합 ≈1.15–1.65 GPU-hr, 개별로는 전부
문턱 아래이며 같은 매니페스트 트립와이어를 공유해 독립이 아님)에서
확인 — 트리거를 "한 배치로 제출되는, 신규/변경 코드를 공유하는
캠페인들의 합"으로 개정 권고(追記, 원 게이트 대체 아님). (2) **§3
항목48(신규)**: `sync_engine_tree.sh`가 sha256으로 해싱하는 파일은
정확히 **15개**뿐이라 "매니페스트 N/N sha 일치"는 그 15파일의 바이트
동일성만 보증한다 — `pdmux_context.py`(`(74,34)` 등 파티션 기대값의
출처, `divide_sm()` 정의)·`sgl_kernel/spatial.py`(green-context
원시함수)는 매니페스트 밖이고, `src/patches/`의 패치 5개 중 2개
(`nemotron_h_forward_split_prefill.patch`·
`triton_backend_mambaish_vheaddim.patch`)는 어느 실행 경로에서도
적용되지 않으며, `env/dev_tree_edits.md` 항목 3·4·5·7(수동 편집)·
6·8·9(스크립트 자신이 "still manual copies"라 자백)도 매니페스트
밖 — Gate 1/`gate1b`/`gate1c`/Gate 2-S 트립와이어의 "N/N sha 바이트
동일" 재현성 주장 범위를 이 15파일로 명시적으로 좁힌다(**기존
판정을 뒤집지 않음** — 커버 밖 드리프트가 실제 있었다는 증거 없음;
"패치 미적용"도 "그 기능이 런타임에 없다"를 함의하지 않음, 수동
편집으로 이미 반영됐을 수 있어 확인된 것은 "sync가 보장하지 않는다"
까지). (3) `PROJECT_STATUS.md` 방법론 게이트 **#9·#25 본문**에
섹션 헤더가 이미 명시했던 追記 2건(§3 항목18 별건 사례·항목39
여덟 번째 재발)이 누락돼 있던 정본 결함을 이 문서 원문 대조로
복원(핸드오프가 1건이라 보고했으나 실제 2건이었음). (4)
`workspace/engine-port/RESUME.md`(RESUME.md는 프로젝트 루트가
아니라 이 경로에만 있음)의 CPU 회귀 지시에 노드 구분·소요 시간을
반영 — 로그인 노드에서 140 tests OK/73초(대부분이
`import sglang.srt.managers.scheduler` 70.6초), "컴퓨트 노드
필수"는 재현 안 됨, 과거 7분 stall은 Lustre 콜드캐시 추정(코드
사실 아님), `g2s_run.sbatch:91`이 이미 컴퓨트 노드에서 전체
회귀를 차단 게이트(`exit 5`)로 돌린다는 사실 병기. (5) 2026-08-14
커밋 `31b3e96`/`86179ec`(KISTI `--comment` 정책 저장소 전체
적용 + conformance checker)를 `PROJECT_STATUS.md`에 신규 "운영
규약" 절로 등재(`RESUME.md`에는 이미 있었음). 상세
`PROJECT_STATUS.md` "운영 규약"·"방법론 게이트" #9·#25·#26·#33,
`workspace/engine-port/scripts/bootstrap/sync_engine_tree.sh`·
`workspace/engine-port/RESUME.md`·
`handoff-report/session_handoff_2026-08-13.md` §2.5·§4.
이전 rev24: 2026-08-11 (doc-steward — **트래픽·roofline 진단
(`../workspace/engine-port/results/s8_scaleup/
TRAFFIC_ROOFLINE_DIAGNOSTIC_2026-08-11.md`, result-analyst, GPU 0 —
기존 아티팩트+모델 config 계산만) 정본 반영. 새 성능 판정 0건,
C2("decode SM 민감도 2.36–2.91×, scoped")의 등급·수치 불변 —
기존 주장이 더 약화되고 스코프가 더 좁아지는 방향.** 계기는
사용자가 "4 arm이 왜 비슷한 SM 민감도인가/hybrid는 KV가 적을
텐데/mamba 층을 제대로 재나/A100 대역폭이 weight traffic으로
제한된다는 게 납득 안 된다"고 제기한 반박이며, 그중 2건이 계산으로
확인되고 메인 세션의 "교차점(L\*) 가설"은 반증됐다. **핵심**: (1)
`FINDINGS_8B_2026-07-28.md` §2.1의 "1차 weight-traffic 추정(M
5.40/T 6.17/H 7.66 GB, H/M=1.42)"이 실은 **3B급 다른 캠페인의
수치**이고 기준(체크포인트 바이트 vs 호출-인지 트래픽)도 혼합돼
있었음을 체크포인트 실측 3자리 일치로 확정 — 이미 NOT-YET-
SUPPORTED인 C2b(hybrid 급락=Zamba2 성질)를 **더 약화**(되살리지
않음). (2) "decode SM 민감도는 모델-무관"의 원인이 아키텍처
동질성이 아니라 이 측정점(B≈9–12·L≈1.0–1.5k)에서 스텝 트래픽의
68–94%가 weight-sweep이기 때문임을 규명 — B/L 확장 이식 금지.
★**"hybrid는 KV가 적다"는 통념은 이 격자에서 거짓**(per-seq 캐시
Ha8 601 MiB > M8 260 > Hs8 117 > T8 70 MiB, Ha8이 T8의 8.6×). (3)
SM92에서도 achieved_BW가 사양 대역폭(A100 80GB **PCIe** 1935
GB/s — SXM 2039 아님)의 48–61%뿐이라 **고-SM 평탄화를 HBM 포화로
서술하는 것 금지**(진짜 원인 미식별); decode 축(AI≈8.2,
memory-bound) 결론을 prefill 축(AI≈1035, compute-bound)으로
이식 금지. 신규 방법론 항목 2건(§3 항목18에 일곱 번째 재발
追記[roofline 탄력도 정합=항등식, 산출자 자수]·항목46 신설[타
캠페인 보조 수치는 기준 검증 후 수입]). 상세 `../PROJECT_STATUS.md`
"8B decode-SM 민감도 측정 노트"·"방법론 게이트" #9·#32, §3
항목18·46, `FINDINGS_8B_2026-07-28.md` §7.
이전 rev23: 2026-08-11 (doc-steward — **E1 addendum(Gate 2-S
전제 결정량, jobs 877756/877757 재집계, GPU 0) 정본 반영 —
claims-auditor 적대 감사 완료, 4셀 전부 `VERIFIED_AT_SAMPLED_
INSTANTS`. 판정 = 승격이 아니라 등급 하향된 조건부 채택.** E1이
자신의 §2.5에서 주장한 "G1-b/G1-c보다 밀도 페널티를 피했다"는
**반증**됐다 — 결정 관련 pop-A 관측 수는 오히려 G1-b/G1-c 대비
5–6× 적다(1,279·1,496 vs 6,402·8,920, 메인 세션이 원 telemetry에서
pop-A[decode_bs>0 ∧ prefill_active_bs>0] 건수를 독립 재계산해
확인). E1의 실질 우위는 밀도가 아니라 **반복수(n=1→10)와 셀
일치**뿐이다. 채택은 조건 7개 전부(하나라도 누락 시 무효) 하에서만
유효 — 밀도 정정 병기·bound 병기·복합 규칙 분할 출처 명시·post-hoc
자백 4셀 전부·§5.6.1 불변 재확인 등, §1-1 전문 참조. 새 적대적
bound(`sup decode_bs ≤ in-system+Poisson(λ·dt)`, 새 자유모수 0,
q=1e-9) = 25/41/24/27 — **Zamba2 r3는 q=1e-6에서 이미 37≥36으로
문턱을 배제하지 못하는 유일한 셀**(같은 모델 G1-b rate6 실측
초과[max40]·이 캠페인 자신의 capscan[max31] 병행 근거, 메인 세션
독립 재확인). **성능 결론은 한 글자도 안 바뀐다**(Δ=+13.95/
+24.88/+16.04/+19.11ms·4셀 Holm 후 최대 p=1.88e-06·9-셀 `S1-C`·
크기 인용 셀 Zamba2 r2 하나 — `premise`는 `nine_cell`·`gate_label`·
`paired_t`[`g2s_analyze.py:1153-1159`] 어디에도 미입력, 코드 확인).
**무료 대조(감사자 등재)**: T′의 pooled max(decode_bs)=13/23/10/12가
A4의 14/23/10/13과 ±1 이내로 일치(메인 세션 telemetry 직접
재계산) — 전제가 의존하는 부하 동등성의 직접 증거인데 addendum
자신은 산출하지 않았다. **별건 발견(engine-porter 소관, 코드
수정 안 함)**: `g2s_analyze.py:84-89`의 `PREMISE_LABEL`과 아카이브
`g2s_report_granite-40-h-micro-base_877757.json`의 `premise_labels`가
여전히 Granite r3·r4를 `"unverified"`로 고정 — G1-c/E1 이전 상태의
동결 스냅샷임을 정오표로 명시하고, 재현성 보존을 위해 스코어러는
지금 패치하지 않는다(향후 재실행 시 갱신 요구사항으로 등재).
신규 방법론 항목 2건(§3 항목44·45) 신설 + 항목18·39에 재발
追記(각각 게이트#9·#25 새 사례). 상세 §1-1(2026-08-11 E1
addendum 블록)·§3 항목44·45, `PROJECT_STATUS.md` "확정된 결과"
1번·"방법론 게이트" #30·#31. 원자료 `workspace/engine-port/
results/p1_gates/gate2/{PREREG_G2S_E1_ADDENDUM_2026-08-11.md,
g2s_e1_premise.py, g2s_e1_premise_877756_877757.json}`(수정
금지·인용만).
이전 rev22: 2026-08-11 (doc-steward — **G1-c(job 877974, 0.10
GPU-hr) 정본 반영 — Gate 2-S Granite r3·r4 §5.6.1 명명 제한
조건부 해제. 새 성능 판정 아님, "크기 인용 셀 확대" 아님.**
세션 초반 "전제 VERIFIED가 되면 크기 인용 가능 셀이 1→3개로
는다"는 서술은 원자료·코드 대조로 **반증**됐다 — 크기 인용을
막는 것은 `premise` 라벨이 아니라 독립 산출되는 F-계열 gate이고
(`g2s_analyze.py:1157-1161`, 유일 소비처는 `name_for()`), 둘은
서로 다른 값이다. **이번 승격이 바꾸는 것은 명명 층 하나뿐**:
Granite r3·r4에서 "간헐 전달(엔진 기본 궤적)"·"A4형" 명명이
필수조건 6건 충족 하에 허용되고, **크기 인용 가능 셀은 여전히
Zamba2 r2 하나**다(불변). rev20의 Δ=+13.95/+24.88/+16.04/
+19.11ms·4셀 Holm 후 최대 p=1.88e-06·9-셀 `S1-C` 문장은 **한
글자도 바뀌지 않는다**(premise는 그 산출 경로에 미입력). 같은
회차에 `PREREG_GATE2S_2026-08-09.md` §8.9의 Zamba2 근거표가
`gate1/PREREG_G1B_2026-08-07.md:146`이 인용 금지한 pop-C
시간가중 분수를 인용하고 있던 기존 정본 결함을 사후 addendum으로
정정(원문 미덮어쓰기)했고, 신규 방법론 항목 3건(§3 항목41–43)을
등재했다. 상세 §1-1(2026-08-11 G1-c 블록)·§3 항목41–43,
`PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #27–29.
원자료 `workspace/engine-port/results/p1_gates/gate1/
{PREREG_G1C_2026-08-11.md, gate1c_result_877974.txt,
gate1c_analyze.py, runtime_source_manifest_gate1c_877974.sha256,
manifest_diff_gate1c_877974.txt}`(수정 금지·인용만).
이전 rev21: 2026-08-11 (doc-steward — **§3 항목40 신설[대형
캠페인 제출 전 배관 스모크 규율, PROJECT_STATUS "방법론 게이트"
#26과 대응] — 새 성능 판정 아님, Gate 2-S 1차 실행 실패(jobs
877107/877109, 6.40 GPU-hr, primary 0개)와 그 재발을 막은 배관
스모크(job 877593, 0.11 GPU-hr)로부터의 방법론 등재.** 상세는
§3 항목40 본문 참조. **동시에 `reports/paper/`(`CLAIM_EVIDENCE_
MATRIX.md`·`EXPERIMENT_ROADMAP.md`·`DOCUMENT_STATUS.md`)를
rev14–rev20 구간(2026-08-06~2026-08-11)과 동기화했다** — Claim
A–F 행 자체는 무변경(각 rev가 반복 확인한 대로 이 구간이 그
행들에 인용되지 않는다, 아래 rev14–20 기록 참조). 대신 그 세
문서에 지금까지 없었던 **"P1 트랙"**(PD-mux 자체 vs fused, Gate
1/G1-b/Gate 2 rev4/E-A/R2′/Gate 2-S) 절을 신설해 rev14–20의 현재
판정과 Gate 2-S 제한 7건을 이관했다 — 이 동기화 자체는 CONSENSUS의
새 결론이 아니라 상위 정본(reports/paper/)이 하위 정본(이 문서)을
누락 없이 반영하도록 맞춘 것이다. 상세는 각 문서 changelog.
이전 rev20: 2026-08-11 (doc-steward — ★★★★★★★**Gate 2-S 첫
유효 결과(jobs 877756/877757, 6.35 GPU-hr) — claims-auditor 적대
감사 "조건부 등재 가(可)". §1-1의 기존 NOT-YET-SUPPORTED를
대체하지 않는 별도 트랙(Gate 2-S)의 산출이며, 2026-08-10에 넣은
"귀속 스코프" 주석과 정합하게 배치한다.** 둘 다 exit 0 /
`MEASURED_AND_SCORED`, `design_conformance.conformant=True`(전
셀 n=10, 양 rate, 5 arm), 19/19 블록. **이력(반드시 병기)**: 1차
실행(jobs 877107/877109, 6.40 GPU-hr)은 하네스 결함 6건(§2.7,
`session_handoff_2026-08-10.md`)으로 사전등록 primary를 **0개**
냈다 — 사전등록 설계는 무결했고 실패는 전부 하네스 층이었다.
`PREREG_GATE2S_2026-08-09.md`(rev6)는 claims-auditor 설계 감사
**4회**(NO-GO 3 → GO-with-changes)를 거친 것. 채점 result-analyst
(원자료 200행 독립 재계산), 감사 claims-auditor(원자료에서 α 독립
재현, 소수 3자리 일치 — 메인 세션이 g2s_report_*.json 원자료로 핵심
수치(Δ 4값·Holm p·Fieller 3.098·premise verified/unverified·
frac_idx1) 추가 독립 확인, 전용 감사 아티팩트 파일 위치는 미확인).

★**정본에 넣는 문장(감사자가 확정한 허용 범위, 축약·확장 금지)**:
이 엔진·이 격자(Zamba2-2.7B r{2,3} triton / Granite-4.0-h-micro-base
r{3,4} flashinfer, in2000/out96, A100 108 SM, cudagraph ON, n=10
paired, jobs 877756/877757)에서, pdmux 서브시스템·이벤트 루프·
split-prefill·역할별 backend를 고정한 채 `PDMUX_R2_FIXED_DSM`만
108→34로 바꿔 SM을 `(74,34)`로 분할하면, **요청-내부 ITL p95의
평균(α)이 4셀 전부에서 감소**하고(Δ = C−T′ = **+13.95/+24.88/
+16.04/+19.11 ms**, 4셀 Holm 후 **최대 보정 p = 1.88e-06**,
β=pooled p99도 부호·유의성 일치) **같은 4셀에서 TTFT p95는
악화**한다(−183 ~ −536 ms) — 9-셀 표 좌표는 16블록 전부
**`S1-C`**(트레이드오프)다. Zamba2 r2·r3는 "`FixedPolicy(34)`·
sticky OFF = 엔진 기본 궤적" 명명이 허용되고(전제 검증됨, Gate 1
rev15/job 875293), **Granite r3·r4는 그 명명이 금지**되어
"`FixedPolicy(34)`·sticky OFF 구성"으로만 부른다(전제 미검증,
G1-c 미실행 — in-job 단방향 반증기는 4셀 `unchanged`이며 **이는
검증이 아니다**). **크기 인용이 허용된 셀은 F-계열 미발화 셀
Zamba2 r2 하나뿐**이고 그 값은 α **−38.8%**[−41.6,−36.0] · TTFT
p95 **+51.5%**[+35.8,+67.2]다(부호 규약 = T′ 대 C, 음수 = 분할
우수). ★**이 효과는 분포의 꼬리에 한정된다** — 같은 대비에서
요청-내부 **q≤0.7 분위수는 4셀 전부 반대 부호로 유의**하며
(q0.5: −0.85/−2.58/−0.91/−1.68 ms), 기전은 "드문 대형 prefill
유발 decode 스톨을 균일한 소폭 decode 지연으로 교환"이다.
★**처치는 decode-active 시간의 35–40%만 실현**됐고(T′ idx1 frac
0.355–0.405), **100% 실현 arm(T, sticky ON)의 α 효과는 오히려
더 작다** ⇒ **어떤 dose 외삽도 금지**. "무분할(C)"은 **명시적
분할 부재**를 뜻하며 잔여 차감은 미측정이다(Zamba P-carve
NOT-EQUIVALENT = 등가 미확립이며, 차감이 있더라도 C·T′가 같은
yml·같은 green context로 부팅하므로 이 대비에서는 공통항으로
소거된다). 이 결과를 **§1-1의 A4-vs-fused 격차의 성분·기여분·
분해로 서술하지 않으며**, "PD 분리 자체가 원인"으로 승격하지
않고, **SLO goodput·용량·fused 대비 우열에 대해서는 아무것도
말하지 않는다**(같은 job에서 미조율 fused A2가 요청 p95 ITL에서
C를 이기는 셀이 있고 TTFT p95는 4셀 전부 A2가 우수하다 — 부호만,
크기 인용 금지). "SM 분할만 켠 fused arm"은 이 엔진에서 구성할
수 없다.

⚠️**함께 박을 금지 6건**: ① `component_share` 인용 금지(Granite
r3 Fieller **3.098**="몫 310%"가 아티팩트에 있으나 코드 자신이
"항등식, 결과 아님"이라 표시 — 게이트 #6). ② **두 report json의
`headline.text` 문자열 인용 금지**(m=2 Holm으로 계산한 것을 "4셀
Holm 후"라 인쇄 = 거짓 provenance — 메인 세션이 `holm` 필드
`size_this_job=2` vs 텍스트 "4셀"을 직접 대조해 확인). ③ "분할이
ITL을 개선한다"를 **꼬리 한정 없이** 쓰기 금지. ④ Δ^cont
(secondary)를 헤드라인으로 승격 금지(T는 mean e2e가 최대 **+41%**
악화). ⑤ **T′의 F-B disjunct (i) 미평가**(§8.6) 병기. ⑥ **인용
셀이 지정 셀이 아니라 구조적 저용량 복제 셀**이며 그 선별 필터의
**귀무 발화율이 40.1%**(1−0.95¹⁰, 메인 세션 재계산 일치)임을
병기.

**신규 방법론 항목**(전부 새 성능 판정 아님): (i) §4.5의 두
안전장치가 같은 3개 꼬리 통계량만 보고, `CONVENTION-SENSITIVE`는
12지표 중 9개 비트 동일(항등식) — **§3 항목18/방법론 게이트#9**
("게이트 자신이 항등식") **새 사례**. (ii) ★**방법론 게이트#20
진짜 재발**: `g2s_analyze.py:63`의 `MIN_COVERAGE=0.98`이
`gate1b_analyze.py:49`에서 **상수만 수입되고 규칙은 미구현**
(원본 `:250`은 실제 사용) — **"식별자 수입 ≠ 거동 수입"**, **§3
항목34** 새 사례(방향은 저자 불리, 4셀 전부 253–427 에피소드라
수치 결과는 없으나 provenance 기록 필수). (iii) 신규(§3 항목38):
`any()` over n reps 형태의 스크린은 귀무 발화율이
**1−(1−α)ⁿ**이며 인용 자격을 사실상 무작위 배정한다(여기선
40.1%). (iv) 신규(§3 항목39): §6.3-6의 관측자 대칭 보고 항목
(`dropped_events`/`writer_error`)이 **산출되지 않았다** — 감사자가
오프라인 복구해 전부 0 확인, 간극은 실재. 부수(문구 구속용, 정본
수치 인용 금지): pdmux 가족 내부 관측자 부하 비대칭(C가 T′보다
`runtime_snapshot` 2.6–3.8% 많고 방향이 효과에 유리, G5
UNDETERMINED라 상한 없음).

⚠️**등재 불가 항목**: e2e/concurrency 수치, Granite 전제의
"검증됨" 승격, dose 보정치, goodput 해석. 상세 §1-1(2026-08-11
Gate 2-S 결과 블록, C 스코프 주석 뒤)·§3 항목18·34(개정)·38·39,
`PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #9·#20
(개정)·#24·#25 동반 갱신. 원자료 `workspace/engine-port/results/
p1_gates/gate2/g2s_report_zamba2-27b_877756.json`·
`g2s_report_granite-40-h-micro-base_877757.json`(수정 금지·인용만).
`CLAIM_EVIDENCE_MATRIX.md`는 대조 확인 결과 이 항목을 인용한
서술이 없어 갱신 대상 없음(확인 완료, 2026-08-11).
이전 rev19: 2026-08-10 (doc-steward — 같은 캠페인 계열의 세 번째
정본 반영 건. **A(재발 카운트 갱신)·B(도구 규율)·C(설계 감사 스코프
결론)·D(코드 사실 문구 하향) 네 갈래 — 전부 새 성능 판정 아님.**

**A. 방법론 게이트 #21의 일곱 번째 재발 — 이번엔 코드가 거짓 음성을
냈다**(engine-porter 발견, 메인 세션 사건 경위 확인): job 876699
(T4-1, 2026-08-09~10)가 `--time=1:00:00`에서 TIMEOUT됐다 — 사이징이
아니라 **단일 호출 스톨**(9 부팅 중 7개가 ~8분에 정상 완료, `ON +
chunk512`의 첫 실제 multi-chunk generate(2552 토큰, 5-chunk)가
**~52분간 무응답**, 스케줄러 로그 0줄·CUDA 에러·watchdog 미발화;
같은 job의 `OFF + chunk512`는 동일 프롬프트를 동일 경로로 ~1초에
완료. 서버 로그 마지막 활동 23:34:42, SLURM TIME LIMIT kill
00:26:19 — 메인 세션이 두 시각을 직접 대조해 ~52분 간격을
확인했다. **핵심**: 그 상태의 아티팩트에 대해 옛 `g2det_analyze.py`
가 **`REFUTED — reduction-order is not the (sole) cause`를 반환하고
있었다** — ON chunk512의 `n_total=0`(arm 미실행)인데 `on_clean =
n_total > 0 and ...`이 False로 떨어져 REFUTED 분기로 통과했다.
**52분짜리 멈춤이 실질적 음성 결과로 발표될 뻔했다.** **이것이
재발 1–6과 다른 점**: 1–6은 라벨·해석 오류였고 사람이 문서에서
잡았다. 이번은 **분석 코드가 거짓 음성 판정을 산출**했고, 막은
것은 도구가 아니라 **실행자의 규율**이다(experiment-runner가
`INCOMPLETE`로 보고, 사전등록이 열거하지 않은 조건이라며 채점을
거부). 도구가 사람보다 관대했다. **사후 완화가 아님**: 사전등록의
REFUTED 조건은 "ON이 **어느 rep에서든** self-mismatch ≥1"인데 rep이
0개면 그런 관측 자체가 없다 — 옛 코드는 사전등록 규칙의 재해석이
아니라 **버그**였다. 수정(2026-08-10) 후 `NO VERDICT (MEASUREMENT
ABSENT)`를 반환하고, 데이터가 있을 때의 CONFIRMED/REFUTED 분기는
5-케이스 매트릭스로 **불변** 확인됐다. ⇒ **§3 항목35(2026-08-09
신설, 방법론 게이트 #21)의 재발 카운트를 6→7로 갱신**하고 이
구별을 그 항목에 직접 追記한다(신규 항목 아님, 아래 §3 항목35
개정판 참조).

**B. 공유 하네스의 무한 대기(도구 규율)**: `g2_holb_phaseA_lib.sh`
의 `greedy_call`이 **`--max-time` 없는 raw curl**이었고, 이
디렉터리의 **모든 캠페인**(g2ctrl/g2ea/g2holb/g2det)이 이 경로를
쓴다. 소비자 10개를 전수 확인한 결과 **4개가 타임아웃을
`FAIL`/`SMOKE_FAIL` 계열로 채점**하고 있었다(A의 `g2det_analyze.py`
포함, `g2_holb_phaseA_lib.sh:102-139` 주석에 사건 경위 기록됨,
직접 확인). 수정: `--connect-timeout 10 --max-time 180`(env
`G2_GREEDY_CONNECT_TIMEOUT`/`G2_GREEDY_MAX_TIME`로 재정의 가능),
curl 종료코드 28을 `STATUS=TIMEOUT`으로 `STATUS=ERROR`와 구별,
**SHA를 아예 방출하지 않아** mismatch 채점이 구조적으로 불가능,
사이드카 `.status.json`. 기본값 180s는 **측정 근거**로 정당화됐다
— 이 디렉터리 아카이브 응답 **n=64**(jobs 874602/874628/874633/
874635/875344/875346/875610/875611/876699, 4 arm × 2 모델)의
서버측 `e2e_latency`가 median 0.978s / p90 2.534s / **max 6.605s**
(최악 관측의 27배, 중앙값의 184배) — 메인 세션이 코드 주석의
근거 문단을 직접 대조해 확인. 정상 경로는 아카이브 64개 + 합성
실패 9종 재생으로 **73/73 byte-identical** 검증(engine-porter
보고, 메인 세션 미재현 — raw curl 응답 재생 스위트라 별도
아티팩트 경로 미확인). ⇒ 새 §3 항목37·방법론 게이트 #23으로
신설(아래) — A와 뿌리 사건은 같으나(job 876699) **레슨은
다르다**: A는 "분석 코드가 없는 데이터에 REFUTED를 내렸다", B는
"공유 인프라가 무경계 대기를 10개 소비자에 전파했다".

**C. Gate 2-S 3라운드 설계 감사의 구조적 결론 — §1-1 귀속 스코프
주석(대체 아님)**: `PREREG_GATE2S_2026-08-09.md`가 claims-auditor
감사 **3회 전부 NO-GO**를 받았다(rev1→rev2: 통계층 / rev2→rev3:
게이트 인식론 / rev3→rev4: 귀무 채택형) — 메인 세션이 파일 직접
확인. **3연속이 같은 자리(§5.5 앵커 발화 조건)에서 죽었고**, 3차
감사가 근본 원인을 **문서 내부 모순**으로 특정했다(파일 §0.0.B
직접 확인): §0.1이 "두 pdmux arm 사이 등가 마진에는 외부 앵커가
없다"고 이미 확립했는데 §5.5는 정확히 그 등가를 앵커 조건으로
요구했다. 정량(3차 감사, §0.0.B 원문 대조): rev3 §5.3의 **암묵
등가 마진 = 0.715 σ_D**, 이 설계의 **primary MDE = 0.995 σ_D**
⇒ 대리 허용오차가 검출한계의 **0.72배**. 표준 처방(TOST+사전등록
마진)은 §0.1 정면 위반이고, 마진을 MDE의 1/4로 낮추려면 **n≈64**
(현재 10)가 필요하다. ⇒ **정본에 기록하는 명제(문구 고정)**:

> **"P1 이득 중 'SM 분할 자체의 몫'을 두 pdmux arm 사이의 성능-층
> 등가검정으로 귀속하는 경로는, 이 프로젝트의 예산 범위에서 닫히지
> 않는다**(n≈64 필요, 현행 설계 n=10). 원리적 불가능이 아니라
> 이 경로·이 예산에서의 불가능이다.**"**

⚠️**과장 금지**: "귀속이 원리적으로 불가능하다"로 쓰지 않는다.
이것은 **미실행 사전등록에 대한 설계 감사**이지 측정 결과가
아니다 — 등급어를 그에 맞춘다(§1-1의 NOT-YET-SUPPORTED는
**대체하지 않고**, 위 인용문을 스코프 주석으로 **덧붙인다** — "아직
안 됐다"와 "이 경로로는 안 된다"는 다른 진술). **함께 기록(감사가
깨뜨리려 시도했으나 실패한 것 = 견고한 것, §0.0.A 직접 확인)**:
arm 구조·Δ_split estimand의 내부 타당성, T·C 드레인 대칭, 9-셀
판정표의 저자 불리 셀 실재, 부팅 단위 프로브 근거(n_eff=10),
예산 산술. 3차 감사 원문(파일 §0.0.A 직접 인용): **"이 캠페인이
죽어야 할 이유는 측정 층이 아니라 귀속 층에만 있다."** rev4는
§5.5 앵커 발화 조건 자체를 제거해 이 특정 귀속 하위목표에서
후퇴했다(패치 없음, env 조합만 재구성) — **Gate 2-S가 폐기된
것은 아니다.**

**D. 코드 사실 문구 하향(메인 세션 자기정정)**: 메인 세션이 이
세션 중 "`(0,108)` idx에서는 두 역할 모두 전체 108 SM에
접근한다"고 서술했다. **검증된 것은 "green context가 아니라
평범한 `torch.cuda.Stream` 쌍이다"까지**다(`pdmux_context.py:
124-138`, 메인 세션 코드 직접 확인 — idx 0과 idx `len-1`은
`torch.cuda.Stream(gpu_id)`이고 중간 division만
`create_greenctx_stream_by_value`). green ctx 생성이 primary
context의 SM을 깎는지는 **미측정 물리 명제**다(격리 측정 수단
이던 P-b 프로브는 공선성 때문에 삭제됨, engine-porter 보고 —
메인 세션 미재검증). ⇒ **전수 검색 결과(2026-08-10) 이 문구는
canon·파생 문서 어디에도 들어가지 않았다** — 정정 대상 문구는
없다. 향후 인용 규칙으로만 등재: **"(0,108) idx에 대해서는
'명시적 분할이 적용되지 않는다(잔여 차감 여부는 미측정)'로만
쓴다"** — "두 역할이 전체 108 SM에 접근한다"류의 문구 금지.

상세는 §1-1(2026-08-10 세 번째 정본 반영 건 A/B/C/D 블록)·§3
항목35(개정)·37, `PROJECT_STATUS.md` "확정된 결과" 1번·"방법론
게이트" #21(개정)·#23 동반 갱신. `CLAIM_EVIDENCE_MATRIX.md`는
대조 확인 결과 이 항목을 인용한 서술이 없어 갱신 대상 없음(확인
완료, 2026-08-10).
이전 rev18: 2026-08-09 (doc-steward — 같은 캠페인 계열의 두 번째
정본 반영 건. **A(재채점)·B(사실 정정)·C(도구 규율) 세 갈래 — 전부
새 성능 판정 아님.**

**A. HOLB G5 재채점(result-analyst, 2026-08-09, jobs
874601/874602/874632/874633/874635)**: 원자료
`workspace/engine-port/results/p1_gates/gate2/
g2holb_g5_tost_rescore_2026-08-09.json`(72셀 전량, 3 job × 4 arm ×
6 응답변수, n=5 paired) + `g2holb_g5_tost_rescore.py`·
`g2holb_g5_tost_summary.py`. **판정: G5 = 미결정(UNDETERMINED),
저장된 `G5=False`를 대체한다.** 3% 초과가 통계적으로 지지되는 셀
**0/72**(미보정 최소 p_exceed=0.138, job별 Holm 후 최소 조정
p=1.000 3 job 전부), 등가 입증 **29/72**, 검정력 부족 **43/72**.
G5는 프로브 관측자 효과가 3%를 초과함을 입증하지 못했고, 3% 이내임도
입증하지 못했다 — 저장된 `G5=False`는 귀무-채택형 연언(`PASS =
|효과|<3% ∧ CI∋0`)의 실패를 기록한 것이지 프로브 유해성의 입증이
아니다. **구 규칙이 노이즈를 보상했다**(874635 agnostic ttft_p95
−0.77%±29.14%, 95% CI [−36.95,+35.41] → 구 규칙 PASS, 메인 세션
독립 재확인) — 역방향(구 규칙 FAIL·±3% 등가 실제 입증)도 **4셀**
발생(예: 874633 plain itl_p95 −1.15%±0.72%, p_TOST=0.0023). **설계
층**: n=5·δ=3%·α=0.05/side에서 TOST 발화 산술 천장 SD<3.147%인데
72셀 중 **35셀(49%)**이 그 위. 80% 검정력 필요 n 중앙값 **9**(변수별
request_throughput 4 / itl_p50·mean_e2e_ms 7 / itl_p95 22 /
ttft_p50 29 / **ttft_p95 89**, ⚠️SD가 df=4 추정이라 필요 n은 자릿수
수준 의미만). **`PREREG_GATE2` §14.2의 "프로브가 무해함이 입증됐다고
쓰지 마라"는 해제되지 않는다** — 동시에 반대 오독("3% 넘게 유해함이
입증됐다")도 근거 없음이 확정됐다. §14.3의 귀인("주로 점추정이 3%를
넘는 조합이 실재하기 때문")은 **부분적으로만 참**(그런 셀은 실재하나
그중 하나도 초과가 지지되지 않는다) — 두 문장 병기 필수. **잔여
교락**: 874602 agnostic은 5/5 rep 전부 `order='off on'`(무작위화
불균형) ⇒ 그 arm의 등가 판정은 조건부. **등가 판정 29건은 전부
paired-t 정규 가정 위**(n=5 분포무가정 두측 p 하한 2/32=0.0625).

**B. job 874601의 `G3=False` 라벨 정정(메인 세션 원자료 직접 확인)**:
`g2holb_report_zamba2_874601.json`은 4 arm 전부 `result:"FAIL"`이나
`sha_off:null, sha_on:null`·`self_repro_off/on:true`다 — 출력이
갈라진 게 아니라 sha 추출이 응답 스키마를 못 읽은 것(`KeyError:
'text'`)이고 Phase B가 실행되지 않았다. 재실행 874633/874635는
`method_off/on:"output_ids"`로 sha 양측 일치 → **PASS**(위 A절
근거로 이미 사용됨). 874632는 Phase A 중 SLURM CANCELLED(데이터
없음). ⇒ "874601 G3 실패" 라벨은 **하네스 실패**로 정정한다. **이
프로젝트 서명 오류(측정 실패를 게이트 실패로 라벨링)의 여섯 번째
재발**이다 — 핸드오프 2026-08-09 §1이 다섯 번(텔레메트리 드롭
카운터 자기검열 / UNSCOREABLE을 강등으로 읽음 / HTTP 400을 G3
FAIL로 / G5의 귀무-채택형 기준(=위 A절과 같은 사건 계열) / 프로브의
stderr 오염)으로 셌다. **canon에 이 패턴을 다루는 기존 번호가
없어(전수 검색 확인) §3 항목35로 신규 등재**(중복 신설 아님 — 이후
재발은 이 항목의 카운트만 갱신).

**C. E-A 커밋 산출물의 scipy 부재 폴백(engine-porter 발견 + 메인
세션 노출범위 실측, 범위 한정)**: `g2ea_report_*.json`은 scipy 없는
인터프리터에서 생성돼 `t_cdf()`가 Student-t가 아니라 정규 CDF로
조용히 폴백했다(저장된 `p_tost`가 정확히 1.0인 이유,
`g2ea_analyze.py:84-87,156-159`). **메인 세션이 노출 범위를 직접
측정**: `raw_ci` 폭에서 역산한 임계값이 **8개 비교 전부**(2 job ×
2 rate × 2 cmp, coordinator가 인용한 4개 포함, 전부 df=9)
implied_t = **2.2621… = t(.975, df=9)**(하드코드 표값과 일치, 1.96
아님) — **CI(raw_ci)는 오염되지 않았다.** 노출은 (i) `p_tost` 값
자체(이 캠페인은 관측치가 0.05 경계에서 멀어 `NOT_EQUIVALENT`
판정에 영향 없음)와 (ii) `t_ppf`의 경우 **df>10이거나 표에 없는
p**에 한정된다(`t_cdf`는 표가 아예 없어 scipy 부재 시 모든 df에서
근사값이라는 점은 (i)에 포함되되 원인 층이 다름을 기록). ⇒ **등재
방식 = "정본 수치 정정"이 아니라 도구 규율 항목**(게이트 #14
계열 — 통계 라이브러리의 조용한 폴백은 아티팩트에 기록되지 않는다;
분석 재현 시 인터프리터 환경을 아티팩트에 남겨라), §3 항목36
신설. **과장 금지 — 이 캠페인에서 오염된 인용 수치는 없다.**

상세는 §1-1(A/B/C 블록, E-A 블록 뒤)·§3 항목35·36, `PROJECT_STATUS.md`
"확정된 결과" 1번·"방법론 게이트" #21·#22 동반 갱신. `CLAIM_EVIDENCE_
MATRIX.md`는 대조 확인 결과 이 항목을 인용한 서술이 없어 갱신 대상
없음(확인 완료, 2026-08-09).
이전 rev17: 2026-08-09 (doc-steward — ★★★★★**Gate 2 rev4 본
캠페인(jobs 875344/875346, 2026-08-07 실행, 5.86 GPU-hr) 정본 반영
복구 — R1′/R2′ 확립.** 새 성능 판정 아님 — 이미 완료된 결과의 정본
누락 복구다. Primary(A3=`chunk512` vs A4=`agnostic`)는 5셀
(Zamba2 r2·r3, Granite r3·r4·r6) 전부 `Rprime4`(A4 유의 우세, TOST
등가 미발화) — chunk512는 pdmux를 대체하지 못한다(크기 인용 가능
셀은 F-E 스크린 통과분인 Zamba2 r2·Granite r3뿐). **Secondary —
R1′/R2′(A2=`plainaux` vs A4)**: rev4 §1.1의 등식 A2=A4−pdmux
(realized server_args 차이는 `enable_pdmux`·`pdmux_config_path` 두
필드뿐)이므로 이 비교는 §1-1의 "3-플래그 묶음 처치" 교락 중 pdmux
고유분을 분리한다. 메인 세션이 2026-08-09 원자료(`per_arm_x60`,
paired-t n=10)로 독립 재현: Zamba2 r2 **+0.834**[+0.781,+0.887]·r3
**+0.930**[+0.897,+0.963], Granite r3 **+0.855**[+0.816,+0.894]·r4
**+0.944**[+0.920,+0.968](이상 부호 10/10, F-E clear), r6
**+0.960**[+0.929,+0.991](**부호만** — agnostic 측 F-E flagged).
sign-flip 순열 p = 2/1024 = **0.001953125**(5셀 공통 하한). A2는
A1(`plain`)과 사실상 같고(5셀 |A1−A2|≤0.023) 그 부호는 **A4에
불리한 핸디캡 방향** ⇒ aux 플래그(`--chunked-prefill-size -1`·
`--disable-overlap-schedule`) 단독으로는 pdmux 이득이 재현되지
않는다 — §1-1 "3-플래그 묶음 처치" 교락 중 이 두 플래그는 원인에서
**배제**된다. ★**provenance(인용 시 필수 병기)**: 이 A2-vs-A4
비교는 **사전등록 분석기 `g2_analyze.py`가 계산하지 않는다** —
`tost_equivalence` 호출은 코드 전체 1회뿐(`:543`)이고 입력은
A3-vs-A4뿐(`:538-539`); A2는 `:734`에 서술 문장으로만 등장한다.
**arm·n·raw 데이터는 사전등록(rev4)이지만 이 비교 자체는 저장된
primary 산출물(`per_arm_x60`) 위의 사후 계산**이다(코드 확인
2026-08-09, §3 항목34 신설 — 항목33 "사후 지정 셀 이동"의 형제
사례). ★**천장 포화(해석 제한)**: fused arm X_60 평균이
0.72–0.99·agnostic이 0.00–0.12로 양쪽 포화 근접 ⇒ **부호는
견고하나 크기는 포화 구간의 값**이며 E-A 블록이 이미 건 "기전
해석 금지"가 여기도 적용된다. ★**해금 범위의 상한(overclaim
금지)**: 해소되는 것은 §1-1의 "3-플래그 묶음 처치" 교락뿐이다.
귀속의 상한은 **"pdmux 서브시스템 전체"**(green-context SM 분할 +
전용 이벤트 루프 + split-prefill)이고 **"SM 분할 자체"는 여전히
미분리**다 — `--enable-pdmux`가 A2의 `event_loop_normal()`을
대체해 pdmux 전용 이벤트 루프를 통째로 켜기 때문이다(§1.1).
**"PD 분리 자체가 원인"으로 승격 금지** — §1-1의
NOT-YET-SUPPORTED 등급은 불변, Gate 2 본 질문은 한 눈금도
전진하지 않는다. ★**감사 provenance 정정**: 세션 핸드오프
(`handoff-report/session_handoff_2026-08-09.md` §2.5)는 이 결과를
"[감사 완료]"로 표기했으나, 2026-08-09 저장소 전체 검색(`gate2/`
디렉터리·전체 `*.md`)으로 이 R1′/R2′ 비교를 다루는 claims-auditor
감사 아티팩트가 확인되지 않는다 ⇒ **"감사 완료"로 인용하지
않는다.** 현재 등급 = **메인 세션 원자료 독립 재현 확인
(2026-08-09), claims-auditor 감사 기록 위치 미확인.** ⚠️**부수
정정**: `PREREG_GATE2_2026-08-06.md`(§14 addendum)는 커밋
`c47fad0`로 반영돼 **워킹트리 클린**(2026-08-09 확인) — 아래
rev16·§4 "살아있는 문서" 표가 기록한 "워킹트리 미커밋" 상태는
**stale, 정정**(§11-3 감사 면제 상태는 별개로 불변 — "감사 통과
설계"로는 여전히 인용 금지). 상세 §1-1(rev4 본 캠페인 블록, E-A
블록 앞)·§3 항목34, 원자료 `workspace/engine-port/results/
p1_gates/gate2/g2_report_zamba2-27b_875344.json`·
`g2_report_granite-40-h-micro-base_875346.json`(`per_arm_x60`).
`PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #20 동반
갱신. `CLAIM_EVIDENCE_MATRIX.md`는 대조 확인 결과 이 항목을 인용한
서술이 없어 갱신 대상 없음(확인 완료, 2026-08-09).
이전 rev16: 2026-08-09 (doc-steward — ★★★★★★**E-A(mixed-chunk
레버, jobs 875654/875657/875661, 2026-08-08~09) 반영 — claims-auditor
감사 완료, 판정 조건부(문구 강한 제한). 새 성능 판정 아님 — fused-측
조율 가능성에 대한 진단, Gate 2 본 질문("PD 분리 자체" 귀속)은
전진하지 않았다.** Stage 1(875654)에서 `--enable-mixed-chunk`가
Zamba2-2.7B·Granite-4.0-h-micro-base×{8192,512} 4콤보 전부에서
realized 확인(3중 증인: `/server_info`·`internal_states[0]`·HOLB
`holb_open`), 기능 스모크 8/8. E-A(875657/875661, n=10 paired,
cudagraph-ON, arm 순서 무작위, gpu42/gpu40)의 사전등록 primary 두
비교×4셀=8건 전부 TOST 등가 미발화·부호 전부 agnostic 우세(10/10,
분포무가정 정확 p=0.00195) ⇒ **"조율된 fused가 pdmux를 대체한다"는
발화하지 않았고 논문 신규성 축 전환은 없다.** 유일한 인용 가능
정량치(Granite rate3, cmp1, F-E clear·G-2 무관): X_60(plainmix)−
X_60(agnostic)=+0.855[+0.814,+0.896], n=10, 부호 10/10 — 단 **사후
지정 셀 이동**(r4→r3, 선행 캠페인 진단을 본 뒤)의 산물이라 이동이
없었으면 인용 가능 셀 0개였고, **같은 셀에서 TTFT 항은 통과**한다
(plainmix가 −19.2%[−0.256,−0.129] 더 좋음 — "TTFT 비열등 0건"은
거짓, 1/8). **레버 격리**: +0.855 중 mixed-chunk 기여분은
**+0.010[+0.0045,+0.0155]=1.2%**뿐(4셀 범위 1.2–10.6%), 나머지는
rev4/§1-1이 이미 확립한 untuned-fused-vs-pdmux 격차 — X_60
천장근접(0.85–0.99)으로 하향편향, HOLB 관측자 효과 잔차와 같은
자릿수라 **기전 해석 금지**. **기전(신규, 서빙 직접 측정)**:
mixed-chunk ON 시 prefill과 병합된 decode가 `ForwardMode.MIXED`
extend 경로로 재라우팅되고(cudagraph 제외 경로), MIXED step
지속시간이 병합 decode 수에 선형(Zamba2 ≈33ms/req, Granite
≈4.2ms/req) — 요청별 ITL이 MIXED step time과 같아지고 backlog가
`max_running_requests`·mamba usage를 포화시켜 admission을 막고
TTFT가 발산한다(정본 §1 얽힘 死因의 **새 트리거**이지 새 기전
아님). **cudagraph 가설은 반증**(순수 DECODE step은 양 arm 동일
지속시간·cuda graph True, piecewise 전 arm OFF) — 일어난 것은
"decode eager 강등"이 아니라 "decode의 extend 경로 재라우팅"이며,
이 정정으로 rev4 §1.1의 "A3는 piecewise도 함께 바꾸는 ≥2-기전
묶음" 캐비어트는 **이 두 모델에선 런타임 실측으로 무효**(런타임
비활성 확인, 인용 금지 해제). **G-2(재현성, correctness 아님)**:
`--chunked-prefill-size 512` Granite가 16-동시 greedy에서 비트단위
재현성 상실(16 중 2 요청, 반복 단위 62↔322 토큰에서 결정론적
분기, 주기 3의 31개 지점, 3회 독립 재현, 음성대조 4종 통과, mamba
state 이월과 불정합) — correctness 결함 아님. **T2(fused 조율
소진 주장 금지)**: 정본이 지목한 두 레버(`--chunked-prefill-size`·
`--enable-mixed-chunk`)는 시험됐고 격차를 못 닫혔으나, 같은 기전
축의 **미시험 노브 최소 6개**(realized 값 실측 — `--prefill-max-
requests`=None, `--num-continuous-decode-steps`=1,
`--chunked-prefill-size` 2048/4096, `--max-running-requests`=48
(실제 포화점), `--schedule-conservativeness`=1.0,
`--mamba-scheduler-strategy`=no_buffer, +적용성 미확인
`--enable-prefill-delayer`)가 미시험이라 **"fused 조율 공간
소진"은 정본 등재 금지**. **Gate 2 본 질문 전진 없음**: A2
(`plainaux`)를 뺐으므로 "PD 분리(SM 분할) 자체" 귀속은 한 눈금도
전진하지 않았고 §1-1 NOT-YET-SUPPORTED는 불변, 875344/875346의
A2로 교차-job 메우기도 사전등록이 명시 금지
(`PREREG_G2EA_2026-08-07.md:66-67`). **인용 금지 13건**·**신규
방법론 항목 3건**(primary뿐 아니라 보고되는 모든 블록에 게이트를
걸어라 / 과부하 arm과 정상 arm을 같은 rate에서 비교한 수치는
시스템 상수가 아니다 / 사후 지정 셀 이동은 부호를 안 바꿔도 인용
가능성을 만들 수 있다)은 §1-1(E-A 블록)·§3 항목31–33 전문 참조.
**후속 게이트**(우선순위순): T4-1(deterministic-inference
재확인) → T3-1/T3-2(MIXED 배치 조성 계측·micro 스윕) →
E-C(등지속가능-rate 대조, T1 정식 종결) → E-D(미시험 fused 레버
스윕, T2 종결) → T3-3(backend 교차, 8× 비대칭 귀속) → T4-2
(비퇴화 프롬프트 G-2). ⚠️**상위 사전등록
`PREREG_GATE2_2026-08-06.md`는 워킹트리 미커밋 수정 상태**
(§14 addendum) — §4 "살아있는 문서" 표 갱신. ★**정정(2026-08-09,
rev17)**: 이후 커밋 `c47fad0`으로 반영돼 워킹트리 클린 확인, 위 참조.
상세 §1-1(E-A 블록,
이 파일)·§3 항목31–33, 원자료 `workspace/engine-port/results/
p1_gates/gate2/`(`PREREG_G2EA_2026-08-07.md`·`g2ea_report_*.json`·
`g2earun_8756{57,61}.out`·`g2eaprobe_875654*`, 수정 금지·인용만).
`PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #17–19·
"다음 실험 gate" #10 동반 갱신. `CLAIM_EVIDENCE_MATRIX.md`는 대조
확인 결과 이 항목을 인용한 서술이 없어 갱신 대상 없음(확인 완료).
이전 rev15: 2026-08-07 (doc-steward — ★★★★★**G1-b(job 875293,
2026-08-07) 사전등록 철회 규칙 발화 — rev14 §1-1의 "이 격자에서
정책은 단일 분할에 고정됐다" 문장 철회.** [experiment-runner
사전등록·실행, `workspace/engine-port/results/p1_gates/gate1/
PREREG_G1B_2026-08-07.md`·`gate1b_result_875293.txt`]. **새 성능
판정 아님 — Gate 1 진단 산출 1의 사실 정정, 사전등록 철회 규칙
발화.** Zamba2-2.7B·agnostic·cudagraph-ON·`TRACE_EVERY=32`·
`FORCE_PREFILL=1`·n=1, 873944의 `MAIN_RATES` 순서 그대로
rate{2,3,4,6}을 한 부팅 안에서 재현(gpu41, 8분 38초). **양성대조
PASS**(rate2·3이 874478을 재현: pop A frac 1.0000, max decode_bs
9·23). **rate 2·3·4**는 pop A 시간가중 100% `(74,34)`, `max(decode_
bs)` 9·23·18(문턱 36 미만) — 인용 가능 셀(Zamba2 r2·r3)에서는
rev14 문장이 여전히 참이다. **rate 6에서만** `(54,54)`가 시간가중
**8.37%**(2.089s/24.974s, max decode_bs 40) 등장 ⇒ 사전등록 철회
규칙(`frac((54,54))≥0.01`, `gate1b_analyze.py`에 하드코딩) **발화**
— rev14의 "단일 분할 고정"·"`(54,54)`는 0회 선택" 문장을 **철회**
(원문은 §1-1에 취소선으로 보존). ⚠️**과잉 철회 금지**: 거짓이 된
것은 **격자 전체에 대한 무제한 주장**뿐, 인용 가능 셀은 불변.
⚠️**rate 4(18)가 rate 3(23)보다 낮다 — 비단조·원인 미해명**(순차
부팅의 순서 효과 또는 큐잉 동역학 가능). ⚠️**rate 6 경계 근접**:
pop A 에피소드 5개뿐, max decode_bs 40이 문턱 36을 11%만 초과 —
정본은 Zamba2 r4·r6을 이미 "⚠용량 초과" 셀로 표시 중이다.
Population C 절대 수치는 여전히 인용 금지(Gate 1 감사 caveat
승계). 매니페스트는 874478과 **바이트 동일 트리가 아님**(HOLB
프로브 설치로 `holb_probe.py`·`scheduler.py` +2줄, 0줄 변경 —
동등성 근거는 **G3**, jobs 874635/874633, output_ids 바이트 동일
2모델×4arm). `(74,34)`·`(54,54)`는 여전히 selector 라벨(하드웨어
SM 수 아님). ★신규 방법론 항목(§3 항목30): **스코프가 좁은 주장을
확장할 때는 인접한 한 점이 아니라 원 격자를 전부 재현하라** —
rate 4만 돌렸다면 `NO_EVIDENCE`가 나와 반대 방향(격자 전체로
확장)의 오류를 저질렀을 것이다, 873944의 전 격자 {2,3,4,6}을
그대로 재현한 설계가 그것을 막았다. `PROJECT_STATUS.md` "확정된
결과" 1번·"방법론 게이트" #16·"다음 실험 gate" #10(G1-b) 동반
갱신. `CLAIM_EVIDENCE_MATRIX.md`는 대조 확인 결과 이 항목을
인용한 서술이 없어 갱신 대상 없음(확인 완료). §1-1(Gate 1 블록)
아래 상세.
이전 rev14: 2026-08-06 (doc-steward — ★★★★★**Gate 1(job 874478)
조건부 채택 반영** [claims-auditor 감사 2026-08-06, `workspace/
engine-port/results/p1_gates/gate1/`]. **새 성능 판정 아님 —
진단 전용.** §1-1(P1)에 selector-level 파티션 라벨 관측 결과를
조건부·부분 해금 블록으로 추가(전문은 §1-1 참조) — decode-busy∧
prefill-in-flight 구간의 시간가중 라벨은 Zamba2 rate{2,3}·
agnostic v1·cudagraph-ON에서 `(74,34)` 100%였으나 그 조건 자체가
코드상 항등식에 가까워 판별력이 사실상 없다(방법론 게이트 #9
다섯 번째 재발, 아래 §3 항목28). `(54,54)`는 이 격자에서 0회
선택. rate 4·6·Granite는 여전히 미측정 ⇒ Granite rate4 +27.0%
셀에는 파티션 문장 금지. "PD 분리 자체" 기전 귀속은 여전히
NOT-YET-SUPPORTED(Gate 2 소관, 불변). 시간가중 step-function
추정량의 두 함정(케이던스 불변성을 물리적 불변성으로 오독 /
비인접 구간 dt 오염)을 §3 항목29로 신설. 커버리지 가드 논거는
좁은 형태(coverage 실패는 UNLOCK을 만들지 않는다)만 살아남고
일반 원칙으로 승격하지 않는다. `PROJECT_STATUS.md` "확정된 결과"
1번·"방법론 게이트" #9·#15·"다음 실험 gate" #10(G1-a–d) 동반
갱신. `CLAIM_EVIDENCE_MATRIX.md`는 대조 확인 결과 갱신 대상 없음.
이전 rev13: 2026-08-06 (doc-steward — ★★★★**§1-1(P1) 통계 방법 층
정정** [claims-auditor Gate 2 설계 감사 2회 + result-analyst 독립 재현,
2026-08-06, `workspace/engine-port/results/p1_gates/verify/`]. **새
성능 판정 아님 — 기존 정본 수치의 통계 방법 층 정정이다.** `paired_
bootstrap_ci`(n=5 percentile bootstrap of mean)는 coverage 0.840(명목
95%의 한쪽 오류율 ≈8.0%, n=5 자체가 원인, n=4 0.798/n=6 0.859/n=8
0.888)이라 소표본 판정에 부적합함이 2출처 독립 확인됐다 — 저장소
안에 `m3_analyze.py`·`tfgate_analyze.py`가 이미 독립으로 t-CI로
전환한 동일 진단이 있었는데 정본 라이브러리·P1 판정서는 반영하지
않았다(도구 규율 실패, 신규 방법론 게이트 #27). primary를 t-CI로
교체해 재채점: **Granite rate3(+11.7%)는 t-CI가 0을 포함(p=0.0515)
→ 인용 목록에서 제외**(미검증, 철회 아님) ⇒ **인용 가능 정량치
4개→3개(Zamba2 rate2 +40.5%/rate3 +185.8%, Granite rate4 +27.0%)로
축소**. "임계 사다리 40–300ms 전 구간 부호 불변"도 정정 — 부호
불변은 **T∈[40,113.0)ms뿐**이고 그 위에서 인용 4셀 중 3셀(Zamba2 r2,
Granite r3·r4)이 술어 포화로 음전환, 끝까지 유지되는 유일한 인용
셀은 **Zamba2 r3**. "rep 부호 5/5"도 정정 — **Granite rate2는
3/5**(효과의 87%가 rep2 1점), 나머지 7셀은 5/5 유지. **P1의 방향
자체(agnostic>fused, Zamba2 r2·r3·Granite r4)는 어떤 방법으로도
불변** — 강등되는 것은 "전 셀"·"5/5"·"사다리 전 구간"·"Granite r3
수치"뿐. E1(`s8_frontier/e1_analyze.py:492,1286`) 사전등록 결정
규칙도 같은 undercoverage를 상속하므로 `PROJECT_STATUS.md` "다음
실험 gate" #8에 제출 선행조건으로 등재. `CLAIM_EVIDENCE_MATRIX.md`는
이 수치를 인용하는 서술이 없어 갱신 대상 없음(대조 확인 완료).
`PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #14·"다음
실험 gate" #8 동반 갱신. §1-1(rev13)·§3 항목27 아래 상세. 이전
rev12: 2026-08-05 (doc-steward — ★★★**§1-1(P1) 갱신: P1 운영점
대조(cudagraph-ON) 감사 반영 [claims-auditor 2026-08-05, jobs 873944/873945,
`results/p1_opint/`]. 새 성능 판정 아님(감사자 판정을 정본화만 함).**
정본 goodput 술어로 채점하면 agnostic v1이 fused를 Zamba2-2.7B·
Granite-4.0-h-micro-base **2모델 전부·rate 2–6에서** 이기나(정상상태 셀
한정 인용), 사전등록 mean-ITL 술어로는 Granite 부호가 뒤집힌다(단
위반 0건=항등식이라 강등 채택 안 함) ⇒ "Zamba2 확인"·"Granite 강등"
둘 다 등재 금지. "항상 이득" 철회(pdmux는 정상상태 decode를 5–45%
늦춤), 기전은 3-플래그 묶음 처치라 "PD 분리 자체" 귀속 NOT-YET-
SUPPORTED, 실현 파티션 미측정. NemotronH·Falcon-H1 미측정이라
"4모델 전부" 문구 폐기. 신규 방법론 게이트 #12(임계 사다리+큐-성장
검정)·#13(묶음 처치) + #6 새 사례(위반 0건 술어=항등식) 등재.
`PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트"·"다음 실험
gate" 동반 갱신, `CLAIM_EVIDENCE_MATRIX.md`는 이 항목을 인용한 기존
서술이 없어 갱신 대상 없음(확인 완료). §1-1(P1) 아래 상세. 이전 rev11:
2026-08-05 (★★★★**고-D 대조(job 873921) 판정 반영
[claims-auditor 2026-08-05 감사 — §0 종결 CONFIRMED (scoped) 등급 불변,
사전등록 밴드 [12,13]ms는 REFUTED, 새 성능 판정 0건]**: α(T8 d92=(P16,D92),
sticky ON, ShareGPT rate 2, n=4 블록, cudagraph ON, gpu41)가 실행됐다.
pooled per-token ITL p50 = **11.26ms**(telemetry-path)/**11.32ms**
(raw-itls path), `E1_DECODE_REALIZED`=1.000/0.998/0.998/1.000, `n_err=0`.
사전등록 3-밴드 규칙 적용 시 **INDETERMINATE**(12–13 밴드 미달·28–30
붕괴 밴드와도 거리 큼) — **붕괴 분기는 REFUTED**, §0 종결은 유지된다.
★**밴드 자신이 REFUTED**: [12,13]ms는 §1-31이 스스로 금지한
**C2→sticky 이식**으로 도출됐고, α 내부 엔진측 step 회귀로 예측한 C2
동작점(12.44–12.80)이 관측(12.875)과 0.9–3.8%만 어긋나 기록된 계통
오프셋(−5.4%)으로 격차가 소진된다 — **워크로드 불일치**(decode-busy
ctx_p50 중앙 1291 vs 287 tok, decode batch 11.31 vs 4.51,
closed-loop+keepalive vs open-loop)가 원인이며 새 기전이 아니다. 대신
α는 §0 종결을 분쟁 필드(`decode_sms`) 내부 재진술에서 **결과(outcome)
축 앵커**로 옮긴다: block-matched ON d92/OFF d16(872077)=
**1.0293[1.0210,1.0376]**, ON d16/OFF d16=**2.6320[2.6193,2.6447]**.
**S3(하드웨어 부여 층)는 여전히 닫히지 않는다**(D92/D108을 0.6–2.9%밖에
못 벌려 검정력 없음). **다음 gate 재정렬**: (δ) 같은 바이너리 OFF
arm(10% 미만 교차-job 비교 인용의 신규 선행조건) → (β) →
(γ), (α′) sticky ON을 C2 클라이언트로 1–2블록(γ와 병렬). **신규 방법론
항목 §3-26**(예측 밴드도 이식 금지 규칙의 적용 대상). 정본 반영:
`CONSENSUS.md` §1-31(이 파일)·§3-26, `PROJECT_STATUS.md` "8B
decode-SM 프론티어" "2026-08-05(α)" 소절·"E1은 열리지 않는다"
항목·"다음 실험 gate" #8. 원자료
`workspace/engine-port/results/s2_sticky/s2a_pooled_873921.txt`·
`s2a_T8_873921_result.txt`·`s2_sticky_d92.sbatch`(prereg 규칙
:403-408, 전용 분석 md 아직 미작성). 이전 rev10: 2026-08-05 (★★**ceiling-censoring 진단(§1-13 각주의
직접 검정) claims-auditor 감사 완료 — 새 성능 판정 0건, §1-13/HE0 판정
자체는 불변.** result-analyst의 `CEILING_CENSORING_DIAG_2026-08-05.md`
(UNAUDITED)를 감사 — **헤드라인 논증(§3.4 임계 사다리·§5 근거5) REFUTED**
(T=20/30/60 세 점만으로 부호가 뒤집힌다는 서사는 검정력 0인 9-vs-9
이벤트, 방법론 게이트 #6의 새 사례이자 §3 항목13의 6번째 재발, §3
항목24 신설), **§3.5 후반("[55,65) split-불변 모드가 >60 질량을
지배") REFUTED**, **§4 C2 정성 대조 REFUTED**(항목21의 3회차 재발, §3
항목25 신설, ε 정합 요구 0.63–0.78 vs 정본 0.48–0.56), **§3.6 "gpu39
3중 사다리" 사실오류로 폐기**(d24 rep1 실제 노드=gpu43, `sgptv_852341.
out` 확인) — **line 89도 사실오류**(07-17 배치는 여전히 3× 버그 값,
수정은 07-18부터, `sgptv_856889.out`/`sgptv_859005.out` 확인). **단
각주의 결론(각주 자체) 은 REFUTED가 아니라 다른 증거로 CONFIRMED**:
LO goodput은 이중 절단(처리량=도착률, pass=SLO 여유)이고, LO에도 ITL/
TTFT 레버가 실재한다(요청별 ITL p95 p90 5.6 SD·중앙값 3.2 SD·TTFT p50
3.3 SD) — 단 SLO 예산 단위로 HI의 1/14, 통계량에 따라 부호가 뒤집혀
"어느 split이 LO에서 좋다"는 functional 없이 정의되지 않는다(§1-13
각주 전면 교체). **§4.1/§4.2 부수 발견 중 F(HI spread=legacy scorer,
d16 n=1, 정본 술어로는 +716%)는 허가, E(LO n 상이) 원안은 귀속 오류로
불허하고 재작성본만 허가**(spread 0.067→0.087 재산출, "spread<rep SD"
로 재서술, "d24 rep1 12건이 spread 전부"라는 귀속은 REFUTED — bind
no-gate n=4가 같은 spread를 만든다). **노드 교락 방어 신규 기록**: arm
내부 노드효과(0.05–0.33ms) vs arm효과(1.73ms)=3–19%, 완전매칭 대조
(d34/d44 rep41-43, 같은 노드 gpu38) 부호 유지. 도구 결함 2건 기록
(`analyze.py:183` request_slice가 분자만 자르고 duration은 안 자름 —
engine-porter 후속 항목; duration 합산 `:180`은 코드로 확인, 옳음).
살아남은 것(감사자가 깨려 시도했으나 못 깬 것): pass-절단 산술·워크로드
바이트 동일성·phase 경계 청결성·duration 합산·legacy 스코어러 확인.
`CEILING_CENSORING_DIAG_2026-08-05.md` 원문에 정정 표시 추가(보존,
UNAUDITED→AUDITED 배너 갱신). 정본 반영: `CONSENSUS.md` §1-13·§3
항목24·25(이 파일), `PROJECT_STATUS.md` "다음 실험 gate" #9.
`PROJECT_STATUS.md:434-443`(C2 scope 문구)·§3 항목21과의 정합 확인
(3회차 재발로 등재, 정본 자체는 불변). 이전 rev9: 2026-08-05 (★★★**§1-31 신설[claims-auditor CONFIRMED
(scoped), doc-steward 기록 — §0 최상위 열린 항목 종결(behavioural), 새
성능 판정 0건]**: S2(job 873015, sticky ON, T8 d16/d54, ShareGPT rate 2,
n=8 블록, cudagraph ON)를 2026-08-05 독립 재현. pooled per-token ITL p50 =
**28.92ms**(d16, t95[28.81,29.02])/**12.04ms**(d54, t95[11.96,12.12]) —
사전등록 `[28,34]ms` 안, `split_frac` 라벨 미사용으로 재현. §1-28/§1-30
§0의 이분법이 **behavioural하게 종결**: (i) 872077의 `decode_sms==16`
라벨은 하드웨어 형태로 REFUTED·라벨 형태로 CONFIRMED(872077 d16이
decode-busy 시간의 96.2%를 D108에서 보냄) / (ii) C2의 28–31ms=셀 배치
성질은 DISFAVOURED(keepalive 없이·batch 2.6배 작게 0.93×로 재현) — 살아남는
답 (iii)은 `split_frac≥0.90`이 D-파티션 클래스를 격리·완결 못한다는 것.
**scope: selector-level, 하드웨어 SM 부여 직접 프로브(S3) 없음**
(`decode_sms`는 `arbiter.sm_counts[stream_index]` 재진술).
`E1_DECODE_REALIZED`(시간가중) = 0.9990±0.0017(d16)/0.9994±0.0008(d54),
16/16 cell-block ≥0.995. **기전 독립 도출**: `runtime_snapshot`이
개수-서브샘플(`TRACE_EVERY=32`)이고 decode-busy 조건부 케이던스가 4 arm
전부 정확히 16 decode step(0.177–0.465s)이라 ITL 구간 하나가 스냅샷
1/16개를 걸침 ⇒ 기대 순도 ≈6%, S0-R mode 분해의 6.6–9%와 일치. 배치 기여는
세 추정 모두 2.3–4.7%뿐(노드/바이너리 상한은 d54 companion ≤1.097×) ⇒
아티팩트 배제. ★**d54 companion은 사전등록 [13,16] 미달**(관측 12.03) —
`PREREG_S2` §5.3에 이 조합의 규칙 없음, **인용 시 필수 동반**. `DESIGN.md`
§4.3.12(f) 판별 예측(T8≈1.85)도 빗나갔으나(관측 2.402) 판별 arm(Ha8)이
미제출이라 **설계상 미판정**(모형 반증 아님). ★**이 런에는 결과 게이트가
0개**(`AMBIG_FRAC`·`MIN_N_SPLIT`·§3.1 일치검사는 sticky ON 하 항등식) —
**방법론 게이트 #9의 네 번째 재발**(§3-23 신설). `S2_ANALYSIS_2026-08-04.md`
의 "Instrument check" 문단(케이던스 ~2.0ms 서술)에 **정정 표시**(원문
보존) — decode-idle 값을 decode-busy로 오인, 90–260× 오차. **E1은 이번
회차로 열리지 않는다 — 4개 독립 사유**: `G_LEVER`/`G_FLAT` 여전히
UNDETERMINED(post-sticky sd ~14× 붕괴로 임계 사전등록 시 null 채택 편향
위험) / sticky 기판이 estimand를 바꿈(decode-busy 시 prefill이 벽시계
~77% 유휴, co-located 예산 배분이 아니라 단일-테넌트 측정에 가까움) /
prefill 축 미통제(TTFT p50 46.3→63.2ms 무기전) / 음성대조 구조적 부재(d16
UNSPLIT n=0/8, "레버 부재"가 아니라 "이 estimand 하 정의 불가")+S3 미실행.
**긴장 A(HE2 vs C2)는 전혀 닫히지 않았다.** C2 자체(레버 존재,
2.36–2.91×, scoped)의 등급·수치는 **불변**(자기완결적 캠페인, 이 종결의
영향 밖) — 바뀐 것은 "C2와 E1 격자가 같은 물리량을 재는가"라는 상위
질문뿐이고 이제 그쪽으로 confirmed. 다음 gate: (α) sticky-ON 고-D 대조
셀(prereg p50→12–13ms, 반증 가능한 유일 실험) / (β) OFF+`TRACE_FORCE_
PREFILL=1` 1블록 / (γ) S3(하드웨어 층) / (δ) 같은 바이너리 OFF arm(등재
선행조건 아님). 상세 `../PROJECT_STATUS.md` "8B decode-SM 프론티어"
"2026-08-05" 소절, `../workspace/engine-port/results/s2_sticky/
S2_REPLICATION_2026-08-05.md`(전문), `results/s8_frontier/DESIGN.md`
§4.3.16]. 이전 rev8: 2026-08-04 (★★**GROUP A/B 감사 반영[claims-auditor +
result-analyst X2′, doc-steward 기록 — 새 성능 판정 0건, 전부 등급
강등·스코프 축소·개념 등재]**: §1-3(Diff A/B) — 계측 결함 2종(버킷
비대칭 + 누산기 러닝평균) 확인, "WIDE 스윕으로 확증"·"L=2000선
lever는 L↓서 열림" **철회/REFUTED**(steady L=256 밴드 [1.24,1.34]·
L=512 1.198·L=2000 1.0081[1.0078,1.0084]), 정책 단위 환산 시 1.032/
1.031로 소멸(비독립), §1-3 판정 자체는 불변(기전 서사만 변경). §1-5 —
"knee=108을 floor에 대입하지 말 것" 오독 방지 각주 신설 + job 858811
계측 결함 3건 확인(버킷 비대칭·`full`-첫-arm 편향·물리 불변량 위반)으로
"attn 비중 5%→79%" 등 인용 금지. §1-13 — 천장 절단(ceiling censoring)
개념 각주(LO goodput은 도착률에 절단돼 지표 무신호, 레버 부재 아님).
§1-1(P1) — no-cudagraph 비운영점 한정·rate1 동률·cudagraph가 fused
死因(TPOT>60ms)을 제거한다는 반대 증거 병기(검증 실험 예정). §1-17
(positioning) — "모든 수정이 static 수렴"의 '모든'은 reactive 계열
각주(Step D/F 온라인 feedforward는 이미 시험, offline decode-floor
예측만 미시험). §1-20(P6, disaggregation +16%) — 정본 자신이 근거
캠페인을 n=1~2·overload-only·underpowered로 이미 기록 ⇒ "확정"→
"n=1~2, 미확증" 강등. §3에 항목20(층위 구분 3종: 절대≠상대 민감도·
천장절단·baseline 상이)·21(C2→벡터1 탄력도 정합 REFUTED, 격자 이전
금지 재실증)·22(재사용 인용 금지: "d16 1.056 vs d24 6.240"=폐기벤치
최량rep, 집계 Diff A 교차점=U_H 가정 의존 판정불가) 신설.
`PROJECT_STATUS.md`(확정된 결과 1·8B decode-SM 민감도 측정 노트 C2
국소탄력도)·`reports/paper/CLAIM_EVIDENCE_MATRIX.md`(Claim A C2 부기)·
`research_arc.md`(§S3 정정 재정정·L=2000 REFUTED·mamba 역행 크기정정
9.05%→2.59%·Diff A 지수정정 1.916/0.954·d16 6.240 인용금지 각주)·
`longcontext_trace_plan.md`(Diff A 지수정정)·
`workspace/engine-port/results/prefill_knee/diffA_vs_diffB_table.md`
(no-cudagraph micro 라벨 + L=2000 오염 표시)에 동반 반영. 근거
`reports/layertype_dynamic_POSITIVE_2026-08-04.md`·`_NEGATIVE_
2026-08-04.md`·`_JUNCTION_2026-08-04.md`(종합 문서, 정본 아님) +
`workspace/engine-port/results/prefill_knee/AGGREGATE_COMPOSITION_
2026-08-04.md`(REV.2, UNAUDITED 배너 유지)]. 이전 rev7: 2026-08-03
(★★★§1-30 신설[같은 날 4차 속행, doc-steward
기록 — **성능 판정 0건, GPU 런은 별도 제출 중·결과 없음**]: §1-28 §0의
이분법((i)/(ii))이 **유지 불가**임이 확인됐다. E1 SPLIT 모집단이 이봉이고
윗봉이 C2 셀별 p50과 1–2% 일치, 아랫봉은 같은 job UNSPLIT과 통계적으로
동일이라는 감사자 재프레이밍(자기감사, 방법론 교훈 12)을 result-analyst가
독립 실행으로 재검증(`S0R_REPLICATION_2026-08-03.md`) — 행 1·3 재현, 행
2는 순서만(d24−d16 미해결), **행 5(클럭) 미발화**(최적 δ=+0.10s서도 slow
share 11.4%). ★**행 4(음성대조)가 강한 형태를 죽였다**: UNSPLIT(108 SM)
클래스도 전 셀에서 이봉이고 느린 봉 위치가 셀을 따라간다(d16 8,893개 중
7,903개=88.9%가 UNSPLIT 라벨) ⇒ SPLIT은 배타가 아니라 **농축**(2.33–
3.24×). **세 번째 후보 (iii)**이 실측으로 문서화됐다: 두 job은 같은
축이나 `split_frac≥0.90`이 D 파티션 실행 토큰을 순수하지도 완전하지도
않게 잡는다. 남은 두 읽기(셀 수준 현상 vs 클럭 오프셋 누출)는 **오프라인
분리 불가** — S2(GPU, 별도 제출 중, 결과 없음)가 인과 시험. **철회 3건**
(메인 세션이 같은 날 앞서 씀): "§0 stands as written"·"aggregation-
invariant"·"11.09는 집계 단위 미기록"(**틀림** — 산출자는
`m3_conditional.report_conditional` [3] `sp_p50=11.0905`,
`m3_conditional.py:158-161,251-262,316-329`에 문서화, 없는 것은 stdout
저장분뿐). **재사용 계측 결함 2건**: `c2_anchor.py` 표 [5]가 M8 전체·
Ha8 d16을 조용히 누락(`meta`가 `t0_monotonic_s` 분기 안에서만 채워짐,
c2_anchor.py:181-187 — Ha8 d16은 **돌았다**, `itl_ms_p50=112.84` n=5200,
빠진 건 텔레메트리 앵커뿐) · mode estimator 60ms 상한은 arm-이식 불가
(Ha8은 토큰의 0.16%만 창 안). **증거 수준**: 강한 형태(레버=D-SM 실행)는
**채택 불가**(음성대조 반증), 약한 형태(이봉·농축 2.33–3.24×)는
**재현됨(독립성 부분적** — 추정량=감사자 제안, 사전등록=메인 세션,
실행만 독립**)**. §0의 (i)/(ii)는 **여전히 미판정**(이제 3지선다).
게이트 S1(§4.3.13)은 "부분 실현" 분기가 없어 **현 상태로 실행 불가**.
`G_LEVER`/`G_FLAT`는 §4.3.12(d) 그대로 UNDETERMINED. 상세
`../PROJECT_STATUS.md` "8B decode-SM 프론티어" "2026-08-03(4차)" 소절,
`results/s8_frontier/DESIGN.md` §4.3.15, 사전등록 3건(`PREREG_S0_AXIS_
2026-08-03.md`·`PREREG_S0R_MODE_2026-08-03.md`·
`PREREG_S2_STICKY_ITL_2026-08-03.md`), 재현 판정
`S0R_REPLICATION_2026-08-03.md`]. 이전 rev6(★★★§1-28/§1-29 신설[같은 날
3차 속행, doc-steward 기록]: `c2_anchor.py`로 시도한 C2→`G_LEVER` 앵커
도출을 claims-auditor가 감사 —
**주장 1만 생존, 2–5 전부 REFUTED/NOT-YET-SUPPORTED**. ★**§0 신규 결정적 발견**:
같은 arm·같은 서버 플래그·매칭 batch에서 C2 865493과 872077(E1 격자)의 "decode
16 SM" per-token ITL p50이 **2.6× 다름**(28.79ms vs 11.09ms) — 872077의
`decode_sms==16`이 실제 16-SM 실행이 아니거나(DESIGN §4.3.11 미검증 잔여층),
C2의 28–31ms가 decode-SM 비용이 아니라 그 셀 배치 성질이거나 둘 중 하나이며
**이 층이 872077 전체와 sticky 결과가 딛고 선 바닥**(최상위 열린 항목).
`G_LEVER`/`G_FLAT`는 §4.3.12(d) 그대로 **미결정 유지**(이 시도로 해소 안 됨).
D=54 앵커 측정(jobs 872920/872921)은 제출 17분 뒤 취소(감사가 전제 폐기 +
독립 발견인 keepalive 토큰 초과로 s8_scaleup 재현 불가 확인) — 취소됐으나
설계는 재사용 가능. 독립 수렴으로 **C2의 높은 residency는 decode 파티션
제어가 아니라 keepalive 워크로드 장치의 산물**임을 확인(3경로 독립 도달).
정본 정정 2건: "파티션 활성률 0.66–0.93"은 count-weighted(시간가중은
0.99+); 108 SM 시간은 warmup 아니라 drain 전용. 상세
`../PROJECT_STATUS.md` "8B decode-SM 프론티어" "2026-08-03(3차)" 소절,
`results/s8_frontier/DESIGN.md` §4.3.13–4.3.14,
`results/s8_scaleup/NOTES_D54_ANCHOR_2026-08-03.md`]. 이전 rev5(★★§1-27
신설[같은 날 2차 속행, doc-steward 기록]:
(I) claims-auditor가 §1-26의 `A_free` 결함을 대체하는 **조건부 per-token
추정량**(`m3_conditional.py`)으로 estimand를 이관 — SPLIT/UNSPLIT 라벨(≥0.90/
≤0.10, 사이는 배제), primary `p95(SPLIT)` 비, UNSPLIT control(대비 정의상 0)
[AUDITED, blocking-threshold 스윕(3)만 UNAUDITED — 감사자가 자기 산출을 자기가
감사한 형태]. (II) engine-porter가 `PDMUX_STICKY_PARTITION` 구현 완료 —
decode-busy 시 무분할 fallback 우회, decode-empty 시엔 의도적 release(hold
아님), OFF는 short-circuit으로 patch 전과 byte-identical, correctness gate
전부 PASS(CPU 회귀 40 tests + sticky 단위 테스트 12 + GPU smoke job 872800
byte-identical 출력), realized 관측(n=1) `E1_DECODE_REALIZED` OFF 0.0839→
ON 1.0000. **구현 완료 ≠ 성능 주장 성립.** (III) sticky 런 사전등록: 872077
소급 재분석은 DIAGNOSTIC 전용, primary 1개 선언, 게이트 4종, **`G_LEVER`/
`G_FLAT`는 미결정으로 기록**(스케일 불일치로 기존 1.5/1.15 이전 불가). 상세
`../PROJECT_STATUS.md` "8B decode-SM 프론티어" "2026-08-03(2차)" 소절,
`results/s8_frontier/DESIGN.md` §4.3.10–4.3.12]. 이전 rev4: ★★★§1-26
신설[같은 날 속행: 메인 세션이 세운
"decode 실현 4–19%가 g를 attenuate했다"는 보정 가설을 claims-auditor가 REFUTED —
control-arm reductio(T8에 같은 보정 적용 시 corrected g 21–29×로 C2를 10배
위반)·de-engagement 직접 실험(w=0에서도 g 거의 불변)·"A(108) 셀 무관" 가정의
실측 위반(UNSPLIT-only 부분집합만으로 T8 헤드라인 재현) 3중. 동시에 872077의
NO VERDICT 사유가 "CI 폭 부족"에서 **"estimand 미식별"**로 확장됨 —
`initialize_stream_groups`가 마지막 (0,108) 무분할 그룹을 항상 덧붙이는 기판에서는
"decode가 D SM에서 돌았다"⟺"prefill이 동시에 실행 중이었다"가 같은 사건이라 이
격자의 어떤 통계도 decode-SM 탄력도와 prefill 간섭을 분리 못 함(§1-24와 결합).
`g = A_free(d16)/A_free(d54)`는 **이 격자 한정 은퇴**(sticky partition 기판
수정 전까지 인용 금지), 블록 증설 재실행은 **선행 금지**. `A_free` 추정량
자체도 결함 확인(blocking 필터가 prefill 작업의 74–77%를 통과시켜 §1-24 stall이
d16–d54까지 오염 범위 확장 + 극단 percentile 퇴화) + arm 비교의 decode-batch-size
미제거 교락. §3에 항목15(항등식에서 파생된 양을 자유 모수처럼 나누지 마라) 신설.
상세는 `../PROJECT_STATUS.md` "8B decode-SM 프론티어"·`results/s8_frontier/
DESIGN.md` §4.3.9]. 이전 rev3: ★★§1-25 신설[pin 게이트가 항등식이었고, decode 축은 라벨이 4–19%만 실현 — claims-auditor 회부 + 77,688 스냅샷 독립 재현]. 이전 rev2: ★§1-24 신설[M4: ITL 꼬리 = monolithic prefill, 구조적] + §1-23 따름정리 정정[`--max-mamba-cache-size`는 공통 절대상수가 아니라 `= cap` 규칙]. 2026-08-01 실험 4건은 claims-auditor 회부 완료 — 2 REFUTED / 2 NOT-YET-SUPPORTED / 1 CONFIRMED, 상세·철회 목록은 `../PROJECT_STATUS.md` 해당 절의 supersession 박스. 이전 rev1: 진행 상태 갱신만, 결론 개정 아님 — §1에 항목23
"`--max-running-requests`는 arm 계열마다 다른 손잡이 · `kv_mamba_occupancy=1.0`
은 항등식" 신설(**소스 읽기로 검증되는 코드 사실**, 성능 판정 아님) + §3에
항목14 "항등식을 증거로 쓰지 마라 — 이 양이 재려는 것과 논리적으로 독립인가"
신설(13번과 같은 뿌리, 실패 모드는 다름). 2026-08-01 실행된 E1 전제 실험
4건(jobs 870295/870296/870297 용량 스캔, 870301 batch-cap)은 **전부
claims-auditor 미통과 = 이 문서에 결론으로 올리지 않는다** — 상태 기록은
`../PROJECT_STATUS.md` "열린 긴장"의 "2026-08-01 실험 4건" 소절에만 있고
**인용 금지**다. §1-4 얽힘의 KV 갈래는 등급 불변(occupancy 데이터는 생겼으나
de-confound 안 됨 — `../PROJECT_STATUS.md` "확정된 결과" KV 항목).
이전: 2026-07-29 (진행 상태 갱신만, 결론 개정 아님 — §3에 항목13
"집계 단위를 먼저 정하고 추정 대상과 맞는지 논증하라" 신설(9·10번을 특수
사례로 흡수) + §1에 항목22 "green-context 분할은 decode가 비면 무분할로
auto-revert — 셀 라벨은 목표이지 실현 배분 아님" 신설(관측 사실, 성능 판정
아님). `results/s8p_prefill/`(prefill 축 SM 민감도) 완료·claims-auditor 미통과
(정본 인용 금지 유지), `results/s8_frontier/`(E1) 하네스 구축 완료·본 스윕
미실행. 상세는 `../PROJECT_STATUS.md`). 이전: 2026-07-28 (★★★claims-auditor가
`workspace/engine-port/results/
s0_deconfound/DESIGN.md` §5 사전등록 게이트를 집행 — **부분 GO**. **C1
CONFIRMED**: §1-21이 인용한 Stage 0 D108 무경합 앵커는 코드 버그로 실제로는
decode 16 SM이었음을 3중 독립 증거로 확인 → §1-21 판정2(NULL)·판정3(게이트
non-binding)을 **철회**, 판정1(CONFOUNDED)만 생존, §5-6 long-ctx open item을
"게이트 실패로 보류"에서 **"게이트 미실행"**으로 복원. §3-9(방법론 교훈)는
정정이 아니라 **재작성**(무경합 앵커·음성대조 모두 고장났던 사실을 반영). **C2
CONFIRMED(scoped)**: prefill 16 SM 고정 시 decode ITL SM16→SM92 2.36–2.91×,
4 arm 모델-무관(8B 측정 노트, `../PROJECT_STATUS.md` "8B decode-SM 민감도"
절). **C2b("hybrid 급락=Zamba2 성질") NOT-YET-SUPPORTED로 강등.** §1·§1-5·
§1-7·HE0/HE2는 **철회하지 않는다** — 긴장 2건(HE2 vs C2, r0c 부분 복권)을
열린 항목으로 기록. 상세는 아래 §1-21·§3-9·§5-6, `../PROJECT_STATUS.md`).
이전: 2026-07-26 (★★**Stage 0(long-ctx L−2 게이트)**: 운영점 decode
SM-무감각을 hybrid·pure-Transformer·pure-Mamba·ctx≤16k 전부로 확장 확인 —
non-binding, long-ctx 충돌 가설 이 regime서 붕괴, HE0/벡터1 ctx-무관으로 강화 —
★★★2026-07-28 이 판정의 핵심 근거가 철회됨, 위 참조. 상세 §1-21). 2026-07-19
(★★**§1-16 반증 — tight SLO로 컨트롤러를 실제 재튜닝하면 동적은 best-static에 크게 열위(§1-17). SLO 엄격도와 무관하게 decode-heavy static 지배 확정.** 2026-07-18 §1-16의 "tight→동적 우위"는 재스코어 아티팩트로 격하). 2026-07-17 (변화-trace n≥4 — HE0 견고 확정 + 게이트=auto-tuner 규명).
과거 보고서는 `deprecated_reports/`로 이관(이력 보존용, 내용은 당시 시점 기준이라 현재 결론과 충돌할 수 있음). ★**2026-07-24**: 저장소 전체 격리처를 단일 `deprecated/`로 통합하면서 이 디렉터리는 [`../deprecated/reports/quarantine_engine_port/`](../deprecated/reports/quarantine_engine_port)로 물리 이동했다(내용·판정 불변, 경로만 변경). ★**2026-07-24 스코프 정정(claims-auditor 감사, doc-steward)**: §5-7의 "⇒ 동적 제어 트랙 완전 종결" 표현이 [`../PROJECT_STATUS.md`](../PROJECT_STATUS.md)(Claim D/E = 미검증) 및 §1-20(decoupled substrate에 +16% headroom 실재)과 모순돼 **overclaim으로 범위 축소**. §1-7·§1-17(single-worker·SM-split·reactive 제어, n≥4)의 확정성은 불변. 상세는 §5-7·§5-8. ★★**2026-07-24 구조적 정정 추가(engine-porter 코드 리뷰, 읽기전용, [`r2_decoupling_review_2026-07-24.md`](r2_decoupling_review_2026-07-24.md))**: §5-8(a)가 §1-20의 decoupled substrate 후보로 언급했던 `PDMUX_TRUE_DUAL_WORKER=1`은 file:line 근거로 **control-plane dual-worker(호스트 스레드/큐/role만 분리)일 뿐, running batch/KV/SM은 전면 공유**로 확인됨 — decoupled substrate에 **해당하지 않는다**. 상세는 §5-8(a). ★**2026-07-25 §5-8(c) 업데이트**: HE0-reopen 벡터1(G2.0 disjoint 스윕, n≥4 재시도)이 (c)의 underpowered 상태를 부분적으로 검증 — **ILL-POSED at rA5 판정**(escape hatch 근거로 "지지 안 됨"이나 "종결"도 아님, §1-20과는 무관한 별도 축). 상세는 §5-8(c). ★**2026-07-25 §5-8(c) 추가 업데이트(de-cliff stage-1, 실험 2026-07-24~25·기록 2026-07-25)**: rA5 절벽을 벗어난 rA2에서 disjoint를 찾지 못함(`d54`가 양 phase 동시 커버) — **PLAUSIBLE closure이나 CONFIRMED 아님**(claims-auditor 반증 3항목 + narrow-rA 확증 sweep 선행 필수). 한 눈금 전진이지 종결 아님. 상세는 §5-8(c). ★★**2026-07-25 §5-8(c) 최종 업데이트(narrow-rA 확증, `g2_0_rasweep`+`g2_0_raconf`)**: g2_0_rasweep(120 job, off-cliff sub-band rate≤2.75서 disjoint 재확인 없음)이 전이대를 rate 3.0–3.5로 좁혔고, claims-auditor pre-registered 24-job 확증 열 `g2_0_raconf`(rate{3.5,3.75}×{d44,d54}×n6)가 결정 규칙을 충족 — **companion collapse**(rate3.5: d44 0.953±0.035≈d54 0.948±0.035; rate3.75: d44 0.932±0.042<**d54 0.948±0.062**, REOPEN 전제 양쪽 붕괴). **벡터1(short-ctx disjoint) = CONFIRMED closure(scoped)로 종결** — PROJECT_STATUS "벡터1" 절·`g2_0_raconf/raconf_final_verdict_2026-07-25.md` 참조. §5-8(c)의 미결 갈래 (c)는 이제 닫혔다(scope=short-ctx drained; long-ctx·§1-20 spatial decoupling은 별도 미결).

---

## 0. 한 줄

**PD-mux(prefill↔decode SM 분할)는 이득이나, SGLang 공개 PD-mux 루프에서 시험한 정책(층 경계 SM 전환 계열, split index 반응형 컨트롤러)은 best static을 넘지 못했다.** (★2026-10-29 범위 정정, 감사 r1 #1: 구 문안 "그 위의 똑똑한 정책은 전부 실패"는 OVERBROAD — 시험한 정책 범위로 교체)
layer-type 기반 정책 중 층 경계 SM 전환 계열은 시험한 구현(KISTI·Zamba2-2.7B·triton·no-cudagraph, 범위는 §1-3)에서 死(2026-10-29 범위 정정, 감사 r1 #1·#2; 구 문안 "全형태 死"). 동적(SLO-aware/binding-first/feasibility-gate) 제어는 **best-static을 못 넘는다 — 관대·tight SLO 양쪽에서 확정**. 관대 SLO(TTFT 3s): d44 3.220±0.013 > bind+GATE 3.132±0.019, 5.4σ. ★**tight SLO(chat 300/50ms)로 컨트롤러를 실제 재튜닝해도 열위, 오히려 격차 확대**: rate8 attainment d44 **73.2%** ≫ d34 49.6 > bind+GATE 44.3 > bind 40.6 (28.9%p≈10σ, §1-17). 컨트롤러가 tight TTFT에 반응해 prefill-ward 이동→decode 굶김→§1-4 얽힘 트랩→TTFT 악화.
★**한때(2026-07-18, §1-16) tight SLO 재스코어에서 "동적 우위"로 보였으나, 컨트롤러를 실제 재튜닝한 직접 측정(§1-17)이 이를 반증** — 재스코어는 3s-튜닝 컨트롤러의 정착 static 위치를 사후 채점한 아티팩트였다. ⇒ **"decode-heavy static 지배"는 SLO 엄격도와 무관한 결론.**
**최적 split은 모델 상수가 아니라 *decode 부하*의 함수**이며, 실전 권고는 **peak decode 부하 기준 decode-heavy static 고정**.
살아남은 동적의 유일한 값어치는 **성능이 아니라 견고성**(게이트가 트랩 붕괴를 막음: 1/4 → 0/5; 정체는 **틀린 static에 조기 수렴하는 auto-tuner**).

★**2026-10-02 범위축소 배너(doc-steward, 사용자 승인 — HE0 오염 감사 반영, claims-auditor 논리감사 `MIXED` + 결과감사 `MIXED`, 2026-10-02)**: 위 "확정"·"무관"·"지배" 서술의 **부호는 불변**이나 크기·범위는 좁아진다 — COMBINED legacy −2.7%는 도착률에 묶인 LO phase 희석값이고 처치가 작용하는 HI phase에서 cliff 밖 술어로는 **−6.8~−6.9%**다("3% 게이트 미만" 표현은 해석으로서 REFUTED, 쓰지 않는다). 정본 술어(ITL p95 60ms) −19.9%(COMBINED)·−49.8%(HI)는 ITL p95 55–62ms 절벽 증폭(65ms 재채점 시 −2.8%/−6.9%, 재스코어 민감도 진단·정책주장 아님)이다 — 부호는 CONFIRMED(scoped). 상세 §1-4/§1-6/§1-7/§1-10/§1-11/§1-13/§1-17/§1-20의 2026-10-02 재서술. C-1(위치 분해 잔차)·C-4(cap 구속 시간비)·856964 귀속은 claims-auditor 결과 감사가 추가 확인 필요로 보류. 상세 `workspace/engine-port/results/he0_contamination_2026-10-01/{AUDIT_LOGIC_VERDICT_2026-10-01,AUDIT_RESULT_VERDICT_2026-10-02,SYNTHESIS_2026-10-01}.md`.

---

## 1. 확정 결론 (robust — 노이즈·재현성 검증 통과)

| # | 결론 | 근거 |
|---|---|---|
| 1 | ~~**PD 분리 자체는 항상 이득**~~ → ★반증/정정(2026-08-05, claims-auditor, jobs 873944/873945) **PD-mux 활성화는 운영점에서도 꼬리 SLO goodput 이득 — 술어·모델·워크로드 한정, 기전 귀속 미확립** (★SGLang 공개 PD-mux 구현[lockstep 단일 프로세스 루프, budget 65536, 적체 영역[유도, phase0_c3; Zamba2 rate 6은 경계]] 한정, MuxWise 논문 시스템과 동일시 금지; 2026-10-29 범위 정정, 감사 r1 #4) | agnostic이 fused를 4모델 전부서 이김. ★**스코프 축소(2026-08-04, claims-auditor)**: 이 4-모델 캠페인은 **전부 `--disable-cuda-graph`**(no-cudagraph 비운영점, `triage/p1_7_bench_one.sbatch:42`)이고 **rate 1에서는 동률**(도착률 천장)이며 **운영점(cudagraph-ON) 대조는 어느 모델에서도 측정된 적 없다**. ★**반대 증거 신규**: fused의 死因은 **TPOT > 60ms 임계 초과**(Granite rate4 TPOT 61.21)인데 **cudagraph가 그 벽을 제거한다**(plain TPOT 62.70→13.51ms, rate4 82.41→**54.04ms=60ms SLO 통과**, `workspace/engine-port/results/cudagraph_probe/cudagraph_results.md` Probe 1 — Zamba2 단일모델 관측이라 Granite에 직접 이식은 아니나 死因 메커니즘이 cudagraph로 해소 가능함을 시사) ⇒ **"PD 분리 자체는 항상 이득"이 운영점에서 축소되거나 소멸할 가능성**. 검증 실험(2모델×{plain,agnostic}×cudagraph-ON×n≥4) 진행 예정, 결과 없음. 상세 [layertype_dynamic_POSITIVE_2026-08-04.md](layertype_dynamic_POSITIVE_2026-08-04.md) §2.0. ★★★**반증/정정(2026-08-05, claims-auditor 감사, jobs 873944/873945, Zamba2-2.7B·Granite-4.0-h-micro-base, n=5 paired, 사전등록 `results/p1_opint/PREREG.md`, 판정서 `results/p1_opint/P1_OPINT_RESULT_2026-08-05.md`[claims-auditor 감사 반영본])**: 위 "축소되거나 소멸할 가능성"은 낡았다 — 운영점(cudagraph-ON) 대조가 처음 측정됐고, **소멸하지 않았으나 "확인"으로 올라가지도 않는다.** 정본 goodput 술어(게이트 #4: TTFT≤3s ∧ 요청 내부 token-ITL p95≤60ms)로 채점하면 `--enable-pdmux`(agnostic v1)가 fused(plain)를 **두 모델 전부·rate 2–6 전 셀에서** 이긴다(rep 부호 5/5, paired CI 0 배제). **인용 가능한 정량치는 두 arm이 모두 정상상태(큐 성장·런길이 표류 없음)인 셀뿐이다**: Zamba2 rate2 **+40.5%**[CI +0.431,+0.620 req/s], rate3 **+185.8%**; Granite rate3 **+11.7%**, rate4 **+27.0%**. 임계 사다리 40–300ms 전 구간 부호 불변(=metric cliff 아님, ★신규 방법론 게이트 #12: 임계 지시함수 판정은 임계 사다리와 큐-성장 검정으로 견고성을 보여라). **Zamba2 rate4·6과 Granite rate6은 한쪽 이상이 용량 위**여서 **부호만** 인용한다. Granite rate2는 경계(+3.4%, 임계 48ms로 내리면 소멸). ★**술어 의존(중요)**: 사전등록이 채택한 mean-ITL(TPOT) 술어로는 Granite에서 부호가 뒤집힌다(−0.3~−1.6%, CI 0 배제). 그러나 그 술어는 Granite rate3·4에서 **위반 요청이 0건이라 goodput ≡ throughput**(항등, ★방법론 게이트 #6의 새 사례: 판별력 0인 술어에 "차이<3%⇒강등" 규칙을 적용하면 무신호가 강등으로 둔갑한다)이고 남는 차이는 **3% 하한 미만**이다. ⇒ **"Granite에서 P1 전면 강등"은 채택하지 않는다.** 채택하는 것은 "**mean-ITL 술어는 이 regime의 Granite에서 fused의 死因을 잡지 못한다**"뿐이다. 마찬가지로 Zamba2의 사전등록-술어 유의 셀(r4·r6)은 전부 절벽 위라 **그 경로로는 "확인"이 성립하지 않는다** — ⇒ **"Zamba2 P1 운영점 확인(사전등록 지표)" / "Granite P1 전면 강등" 두 문장 모두 정본 등재 금지.** ★**"항상 이득"은 철회한다 — 비용이 실재한다**: pdmux는 정상상태 per-token decode를 **5–45% 늦추고**(중앙 token-ITL 9.67→10.50 / 22.57→29.30ms[Zamba2], 6.80→7.63 / 8.96→12.98ms[Granite]), 저부하 TTFT p50를 체계적으로 악화시키며(Zamba2 r2 0.164→0.230s), Granite raw 처리량은 **−0.3~−2.6%**(CI 0 배제)다. **이득은 꼬리, 비용은 중앙이다.** ⚠️**기전 귀속 미확립(3-플래그 + 미조율 baseline, ★신규 방법론 게이트 #13: arm 대조가 엔진 제약으로 다중 플래그를 강제하면 그것은 묶음 처치다)**: 이 엔진에서 `--enable-pdmux`는 `--chunked-prefill-size -1`·`--disable-overlap-schedule`을 **assert로 강제**하므로(`sglang/srt/server_args.py:6125-6137`) 측정된 처치는 세 플래그 **묶음**이다(`p1op_run.sbatch:55`). 또한 fused arm은 측정 대상 실패 모드에 대해 **미조율**이다 — 관측 stall은 prefill 배치 자체이고(클러스터 지속 166ms@r2→474ms@r4, 케이던스 1.1–1.9/s), `--chunked-prefill-size` 축소와 `--enable-mixed-chunk`(`sglang/srt/managers/scheduler.py:2525-2541`)가 정확히 그 축의 fused-측 레버인데 **둘 다 기본값**이다. ⇒ **"PD 분리(SM 분할) 자체가 원인"은 NOT-YET-SUPPORTED.** 현재 지지되는 것은 "**이 엔진에서 PD-mux를 켜면 기본 설정 fused보다 꼬리 SLO goodput이 좋다**"이다. ⚠️**실현 파티션 미측정**: `PDMUX_TELEMETRY_PATH` 미설정으로 realized `(prefill_sms, decode_sms)` 재집계 불가 ⇒ **파티션·동시성 기전 문장은 정본 금지**(Stage 0 D108 전례), arm 수준 대조만 유효. ⚠️**2026-08-04 반대 증거(위 Probe 1) 정정**: "cudagraph가 fused의 死因(TPOT>60ms)을 제거한다"는 **중앙값 근거**였다. 이번 측정에서 plain rate4는 중앙 TPOT 48.5ms인데도 요청의 **31%**가 mean-ITL SLO를, **86%**가 정본 술어를 위반한다. **중앙값이 SLO 아래 ⇏ 요청 통과.** cudagraph가 제거한 것은 **per-step 벽**이고 남은 것은 **blocking 벽**이다. **위생(허가)**: `boot_ok=1` 24/24, `CORRECTNESS=PASS` 24/24, 서버 로그 traceback/CUDA error 0건, **양 arm cudagraph ON**, piecewise는 **양 모델·양 arm 모두 OFF**(대칭, 교락 아님), 페어링 무결(input_lens 40/40 완전 일치), arm 순서 무작위화 로그 확인. **단 rate 순서는 미무작위화**(`p1op_run.sbatch:148` 고정 2→3→4→6, arm 대조는 paired라 무영향)이고 **n=5는 동일 job·동일 노드 반복**(CI는 노드 내 재현성이지 노드·날짜 간 재현성이 아니다). **등재 금지**: "Zamba2 P1 운영점 확인(사전등록 지표)"/"Granite P1 전면 강등"(위 사유, 양쪽 다); r4·r6 크기 **+41.8%/+398%/+501%/+634%/+174.9%**(런길이 의존 + 캠페인 간 2.2× 불일치, 2026-07-13 probe3 agnostic r4 1.721 vs 3.834); 용량 수치(plain≈4/agnostic≈5, Granite 7.5 vs 6.5)를 n=1 지시값 이상으로(Granite r8 비단조=drain-tail 아티팩트); 파티션·동시성 기전 문장·split 수치(★2026-08-06 Gate 1로 **부분·조건부 해소** — Zamba2 rate{2,3}·decode-busy∧prefill-in-flight 구간의 selector 라벨 `(74,34)`만 인용 가능, rate 4·6·Granite는 여전히 금지, 아래 Gate 1 결과 블록 caveat 전체 필수 동반); "PD 분리 자체" 기전 귀속(Gate 1로도 해소 안 됨 — Gate 2 해소 전); NemotronH/Falcon-H1 확장·ShareGPT/변화-trace 확장(미측정); **2026-07-13 `cudagraph_probe` 수치(위 Probe 1)와 이 캠페인 수치의 직접 대조**(격자 간 이전 금지, 게이트 #11). **다음 gate**(우선순위순): ~~Gate 1 telemetry 재현런~~ → ✅**완료(2026-08-06, job 874478) — 조건부 채택**, 상세는 아래 ★★★★★ Gate 1 블록 참조(부분·조건부 해금, G1-a–d 후속 등재) → Gate 2 4-arm 분해(plain/plain+chunked-1+no-overlap/plain+chunked512/agnostic × rate{2,3}(+4) × n=5, 사전등록 판별: `plain+aux≈agnostic`(3% 이내)면 §1-1 **플래그 아티팩트로 붕괴**, `plain+chunk512≈agnostic`이면 §1-1을 "PD-mux는 head-of-line blocking을 없애는 여러 수단 중 하나"로 재작성 — **논문 신규성 축이 바뀐다**) → Gate 3 나머지 2모델(NemotronH·Falcon-H1) 운영점 대조("4모델 전부" 인용 전제, 안 하면 §1-1은 영구히 2모델 문장) → Gate 4 sustainable-rate n≥4 직접측정(r4/r6 크기 인용 전제, 현재 후순위). **scope(축약 금지)**: {Zamba2-2.7B(triton, ctx4096)·Granite-4.0-h-micro-base(flashinfer, ctx8192), A100 108-SM green-context, **cudagraph-ON**, `--disable-radix-cache --mem-fraction-static 0.82 --max-running-requests 48`, `random-ids` **in2000/out96**(prefill:decode 토큰비 ≈21:1), 정상상태 단일-rate 격자 {2,3,4,6}, 120 프롬프트, n=5 paired(동일 job·동일 노드), agnostic v1(`pdmux_a100_smoke.yml`, sm_group_num 4)}. **NemotronH·Falcon-H1은 운영점 미측정 ⇒ "4모델 전부"는 더 이상 쓸 수 없다.** ShareGPT·변화 trace로 확장 금지(게이트 #2). torch 2.9.1에서 pdmux는 엔진 자체 경고 대상(`server_args.py:6141-6147`). 상세 `workspace/engine-port/results/p1_opint/P1_OPINT_RESULT_2026-08-05.md`, 신규 방법론 게이트 전문은 `../PROJECT_STATUS.md` "방법론 게이트" #6 새 사례·#12·#13, gate 목록 전문은 같은 문서 "다음 실험 gate" ★★★★**통계 방법 층 정정(2026-08-06, claims-auditor Gate 2 설계 감사 2회 + result-analyst 독립 재현, `workspace/engine-port/results/p1_gates/verify/`) — 새 성능 판정 아님, primary를 t-CI로 교체해 재채점한 결과.** `paired_bootstrap_ci`(n=5 percentile bootstrap of mean, BCa·studentization 없음)는 실 coverage **0.840**(100k MC, 명목 95%의 한쪽 오류율 ≈8.0%=명목 3.2배, 원인은 seed·정규성이 아니라 **n=5 그 자체**)이라 소표본 판정에 부적합 — 저장소 안에 `m3_analyze.py`·`tfgate_analyze.py`가 이미 독립으로 t-CI로 전환한 동일 진단이 존재했다(도구 규율 실패, 신규 방법론 게이트 #27). t-CI로 재채점 시 **Granite rate3(+11.7%)는 t-CI [−0.0032,+0.6132]가 0을 포함(p=0.0515)** → 인용 목록에서 제외(**미검증으로 재분류, 철회 아님** — boot CI는 여전히 0 배제), ⇒ **인용 가능 정량치는 4개→3개(Zamba2 rate2 +40.5%/rate3 +185.8%, Granite rate4 +27.0%)로 축소**. "임계 사다리 40–300ms 전 구간 부호 불변(=metric cliff 아님)"도 정정 — 부호가 유지되는 구간은 **T∈[40,113.0)ms뿐**이고 그 위에서 인용 가능 4셀 중 3셀(Zamba2 r2, Granite r3, Granite r4)이 음으로 뒤집힌다(뒤집힘의 정체는 절벽이 아니라 **술어 포화** — 뒤집히는 셀은 T≥150에서 양 arm 위반 0/0, goodput≡throughput; ★§3-24가 REFUTED한 "검정력 0인 임계 사다리"의 재발), 부호가 끝까지 유지되는 유일한 인용 가능 셀은 **Zamba2 r3**. "rep 부호 5/5"도 정정 — **Granite rate2는 실제로 3/5**(per-rep diff −0.0026/**+0.2789**/+0.0321/−0.0035/+0.0164, 효과의 87%가 rep2 한 점), 나머지 7셀은 5/5 유지 확인. n=5 paired 정확 부호뒤집기 순열검정의 두측 p 하한 = **2/32=0.0625**이므로 이 프로젝트의 n=5 paired 셀은 분포무가정으로 p<0.05에 원리적으로 도달 불가(기존 "CI가 0 배제" 서술은 전부 모수 가정 의존이었다는 사실을 명시). ★**P1의 방향 자체는 살아남는다**: agnostic > fused(꼬리에서)는 Zamba2 r2·r3, Granite r4에서 어떤 방법으로도 유효하다 — 강등되는 것은 "전 셀"·"5/5"·"사다리 전 구간"·"Granite r3 수치"뿐, 과잉 강등 아님. **열린 불일치(반영 보류)**: "Granite rate2는 경계(48ms로 내리면 소멸)" 문장은 방향이 반대라는 지적(임계를 내리면 오히려 커짐, T=22→+30.35%)이 있으나 "48ms" 수치의 출처가 `P1_OPINT_RESULT_2026-08-05.md`·`PREREG.md` 어디에도 없어 수치는 유지하고 "출처 미확인·방향 불일치 지적 있음(2026-08-06), 확인 전 인용 주의" 표시만 추가한다(단 Granite rate2는 A-4 경로로 이미 사실상 무신호로 반영됨). 신규 방법론 게이트 **#27**(n≤8 반복에서 `paired_bootstrap_ci`/`unpaired_bootstrap_ci` 구간을 판정에 쓰지 않는다, primary=t-CI) 등재, E1(`s8_frontier/e1_analyze.py:492,1286`) 사전등록 결정 규칙도 같은 undercoverage(net-positive 방향 편향, n=4 coverage 0.798)를 상속하므로 `PROJECT_STATUS.md` "다음 실험 gate" #8에 **제출 선행조건**으로 등재. `CLAIM_EVIDENCE_MATRIX.md`는 이 수치를 인용하는 서술이 없어 갱신 대상 없음(대조 확인 완료). 상세 `PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #14·§3 항목27(이 파일), 원자료 `workspace/engine-port/results/p1_gates/verify/`(스크립트·JSON·로그 전체).★★★★★**Gate 1(job 874478, 2026-08-06) 조건부 채택 — claims-auditor 감사, 새 성능 판정 0건, 진단 전용.** Zamba2-2.7B·agnostic v1·cudagraph-ON·rate{2,3}·n=1의 873944 텔레메트리 재현런에서, 엔진이 실제로 구성한 분할표는 `[(108,0),(74,34),(54,54),(0,108)]`이었고(`gate1_srv_874478.log:32`), **decode-busy ∧ prefill-in-flight 구간의 selector 라벨은 시간가중 100.00%가 `(74,34)`**였다(pooled 51.9 s, 78 에피소드, 3,820 스냅샷, 반례 0/40,062). ⚠️ **이 통계는 판별력이 사실상 없다** — `event_loop_pdmux`에서 prefill 어드미션(`multiplexing_mixin.py:1004`)과 `adjust_stream_groups()`(`:1080`) 사이에 telemetry sync가 존재하지 않으므로, "pop A ∧ idx∉{1,2}"는 **관측 가능한 상태가 아니다**(방법론 게이트 #9 다섯 번째 재발, 아래 §3 항목28). 이 문장은 "코드가 그렇게 쓰여 있고 실행도 그대로 했다"이지 "측정으로 알아냈다"가 아니다. ~~**★실질 산출 1 — 이 격자에서 정책은 단일 분할에 고정됐다**: 전 런 `decode_running_batch_size` 최댓값 **23**(문턱 `decode_bs_divisor=36`, `pdmux_a100_smoke.yml:6`) ⇒ **`(54,54)`는 0회 선택**. 인용 가능한 파티션 수치는 **`(74,34)` 하나뿐**이다.~~ → ★★★★★**철회(2026-08-07, G1-b, job 875293, 사전등록 철회 규칙 발화, 새 성능 판정 아님 — 사실 정정)**: 위 무제한(격자 전체) 문장은 거짓이다. rate **2**(max decode_bs 9)·**3**(23)·**4**(18)는 pop A 시간가중 100% `(74,34)`로 문턱 36 미만이라 **인용 가능 셀(Zamba2 r2·r3)에서는 "단일 분할"이 여전히 참**이지만, **rate 6에서만** `(54,54)`가 시간가중 **8.37%**(2.089s/24.974s, max decode_bs 40) 등장해 사전등록 철회 규칙(`frac((54,54))≥0.01`, `gate1b_analyze.py`에 하드코딩)이 발화했다 — 거짓이 된 것은 **격자 전체에 대한 무제한 주장**뿐이다(과잉 철회 금지). ⚠️**rate 4(18)가 rate 3(23)보다 낮다 — 비단조·원인 미해명**(단일 부팅 순차 실행의 순서 효과 또는 큐잉 동역학 가능성, §3 항목30). ⚠️**rate 6 경계 근접**: pop A 에피소드 5개뿐, max decode_bs 40이 문턱 36을 11%만 초과 — 정본은 Zamba2 r4·r6을 이미 "⚠용량 초과" 셀로 이미 표시 중이다. Population C 절대 수치는 Gate 1 감사 caveat 승계(인용 금지, 개수·에피소드만). `(74,34)`·`(54,54)`는 여전히 selector 라벨(하드웨어 SM 수 아님). G1-b 매니페스트는 874478과 바이트 동일 트리가 아님(HOLB 프로브 +2줄, 0줄 변경, 동등성 근거=G3). 상세 위 rev15 헤더, 원자료 `PREREG_G1B_2026-08-07.md`·`gate1b_result_875293.txt`(수정 금지·인용만). **★실질 산출 2 — duty cycle(창 시간 기준)**: prefill/decode 동시 in-flight **27–38%**(추정량 경계 오염으로 구간 제시), decode 단독 `(0,108)` 32.2%, prefill 단독 `(108,0)` 3.5%, **완전 idle 26.3%**. **필수 동반 caveat**: (a) **selector-level·behavioural**이며 하드웨어 SM 부여 프로브(S3) **미실행** — `(74,34)`는 요청값이지 실현된 하드웨어 SM 수가 아니다(Stage 0 D108 전례); (b) **Zamba2 rate{2,3} 한정** — 873944의 `MAIN_RATES`는 {2,3,4,6}이고 rate 4·6은 미측정이며 그 셀은 decode batch가 커져 `(54,54)`로 넘어갈 수 있다; (c) **Granite-4.0-h-micro-base는 전혀 미측정**; (d) n=1, 노드 gpu38(873944는 gpu41); (e) 다른 rate/워크로드/모델로의 이전 금지(게이트 #11). **⇒ §1-1의 "실현 파티션 미측정" 문구는 완전 해제가 아니라 부분·조건부 해제로 대체한다**: decode-busy∧prefill-in-flight 상태의 selector 라벨은 Zamba2 rate{2,3}·agnostic v1·cudagraph-ON에서 `(74,34)`(prefill 74 SM/decode 34 SM 요청값) 하나로 인용 가능하나 여전히 selector-level(S3 미실행)이고, **rate 4·6 셀과 Granite 전체는 여전히 미측정** — **특히 Granite rate4 +27.0%(위 인용 가능 정량치)에는 이 파티션·동시성 문장을 붙이지 않는다**(Gate 1이 그 셀을 커버하지 않음). **"PD 분리 자체" 기전 귀속은 Gate 1로 해금되지 않는다 — 여전히 NOT-YET-SUPPORTED(Gate 2 소관, 불변)**. **인용 금지(신규, 감사자 열거)**: "실현 파티션을 **측정**했다"(항등식) / "prefill 74 SM·decode 34 SM에서 **실행**됐다"(S3 미실행, green-context 반올림 미확인) / rate 4·6·Granite에 대한 파티션 문장 / "**동시성** 기전" 일반(fused arm 대응 계측이 원리적으로 부재 — `plain`은 `--enable-pdmux`가 없어 파티션 텔레메트리가 없다) / "음성대조 C의 2–3% 누출이 gate가 항등식이 아님을 보인다"(누출 10/10이 prefill-완료 전이 sync의 결정적 lag) / "**C = 0.9708/0.9779**" 수치 자체(10개 스냅샷 위, dt 4–10× 과대) / "케이던스 8↔32에서 불변"(추정량 산술 항등식: 누출 개수 ÷4 × dt ×4) / "874465 실패 원인 = bounded queue 포화"(**미확증** — grid 결측 0 + 급정지는 오히려 writer-thread 종료를 시사) / "pooled A = 51.9 s 겹침"(상한, 하한 36.7 s) / "런의 30%가 full-prefill 파티션"(그중 88%가 순수 idle). **커버리지 가드 논거 정정(부기 2, 좁은 형태만 인용)**: `PREREG_GATE1_2026-08-06.md`의 "coverage guard는 단방향으로만 더 엄격해진다"는 감사 결과 **거짓**이다 — `gate1_analyze.py:181-190`의 `severity()` 기준으로 `frac<0.90`이면 `NO_UNLOCK`이 됐을 창이 `coverage<0.98`이면 `UNMEASURABLE`로 **승격(완화)**될 수 있다. 살아남는 것은 좁은 주장뿐: **coverage 실패가 UNLOCK을 만드는 경로는 없다.** 임계 0.98도 근거 없음(관측된 두 점이 80.11%와 ~100%라 어느 값이든 결과 동일) — 이번 판정엔 무작동(`MIN_COVERAGE=0` 재실행 시 출력 동일). **이 논거는 정본 일반 원칙으로 승격하지 않는다**(이 job의 부기 텍스트에 대한 국소 정정일 뿐). **다음 gate 갱신** — Gate 1 완료(조건부 채택) → **G1-a**(≈0.2 GPU-hr, engine-porter): `multiplexing_mixin.py:1005`/`:1080` 사이 관측 전용 sync 1회 추가 ⇒ "prefill in-flight ∧ stale idx"를 관측 가능하게 해 주 조건에 판별력을 부여, 결정량=어드미션-후/adjust-전 구간의 시간 비율+절대 ms → **G1-b**: ✅**완료(2026-08-07, job 875293) — 철회 규칙 발화**(rate 6에서 `(54,54)` 시간가중 8.37% 관측, rate 4는 NO_EVIDENCE), 상세는 위 rev15 헤더·본 항목 "★실질 산출 1" 철회 블록 참조 → **G1-c**: Granite(873945 복제) → **G1-d**: S3 하드웨어 프로브(`%smid` 샘플링/CUPTI) → **하네스**: `gate1_analyze.py`에 grid-completeness 검정 상시화(`trace_forced==False ⟹ si==1 ∨ si%TRACE_EVERY==0`, 결측 수 출력, 이번 "유실 없음"의 실제 근거는 coverage가 아니라 이 검정이었음) + engine-porter 이관(`telemetry.py`의 `writer_error` 로깅, SIGKILL 경로에서 미호출되는 `close()`) → (기존, 불변) Gate 2 4-arm 분해 → Gate 3 나머지 2모델 → Gate 4 sustainable-rate. **위생 확인(전부 통과)**: 매니페스트 13파일 SHA-256이 873944와 바이트 일치, 2026-08-05 이후 변경된 `.py`가 정확히 그 13개(커버 밖 드리프트 없음 — ★2026-08-14 스코프 주석[§3 항목48]: 이 "13파일"·"커버"는 그 시점 `sync_engine_tree.sh`가 **해시하는** 파일 집합만을 뜻한다. `pdmux_context.py`·`sgl_kernel/spatial.py`처럼 sync가 애초에 관할하지 않는 런타임 파일은 이 확인의 범위 밖이며, 이 위생 확인은 그런 파일의 드리프트 여부에 대해 아무것도 말하지 않는다 — 판정 자체를 뒤집지 않음, 주장 범위만 명시), `architecture` 필드 40,062/40,062="legacy", `stream_index↔sms` 불일치 0, cudagraph ON, `CORRECTNESS=PASS`. ⚠️**노드 불일치**: Gate 1=gpu38, 873944=gpu41. 상세 `PROJECT_STATUS.md` "다음 실험 gate" #10(Gate 1 항목), 원자료 `workspace/engine-port/results/p1_gates/gate1/`(`gate1_result_874478.txt`·`PREREG_GATE1_2026-08-06.md`·`gate1_analyze.py`·`gate1_telemetry_874478.jsonl`·` ★★★★★**(2026-08-07 실행, 2026-08-09 정본 반영 복구, doc-steward) Gate 2 rev4 본 캠페인(jobs 875344/875346, 5.86 GPU-hr) — 정본 누락 복구.** 새 성능 판정 아님 — 이미 완료된 결과의 정본 반영 누락을 메운다. 원자료 `workspace/engine-port/results/p1_gates/gate2/g2_report_zamba2-27b_875344.json`·`g2_report_granite-40-h-micro-base_875346.json`(rev4 사전등록 `PREREG_GATE2_2026-08-06.md` §14 적용, arm A1=`plain`/A2=`plainaux`/A3=`chunk512`/A4=`agnostic`). **Primary(§4.1/5.2, A3 vs A4 TOST)**: 5셀(Zamba2 r2·r3, Granite r3·r4·r6) 전부 `Rprime4`(A4 유의 우세, 등가 미발화, `p_tost=1.0`) — **chunk512는 pdmux를 대체하지 못한다.** F-E(정상상태) 스크린 통과로 크기 인용 가능한 셀은 **Zamba2 r2·Granite r3 둘뿐**(나머지 3셀은 chunk512측 F-E 발화, 부호만). **Secondary — R1′/R2′(§5.2 표 마지막 행, A2=`plainaux` vs A4=`agnostic`)**: rev4 §1.1의 등식 A2=A4−pdmux(realized server_args 차이는 `enable_pdmux`·`pdmux_config_path` 두 필드뿐)이므로 이 비교는 §1-1의 "3-플래그 묶음 처치" 교락 중 pdmux 고유분을 분리한다. 메인 세션이 2026-08-09 원자료(`per_arm_x60`)에서 독립 재현(paired-t, n=10; 셀: mean(A2−A4, X_60) [95% CI], 부호, F-E(plainaux/agnostic)) — Zamba2 r2: **+0.8341** [+0.7809,+0.8872], 10/10, clear; Zamba2 r3: **+0.9297** [+0.8968,+0.9626], 10/10, clear; Granite r3: **+0.8550** [+0.8161,+0.8939], 10/10, clear; Granite r4: **+0.9442** [+0.9201,+0.9682], 10/10, clear; Granite r6: **+0.9600** [+0.9292,+0.9908], 10/10, **agnostic 측 F-E flagged — 부호만**. sign-flip 순열 p = 2/1024 = **0.001953125**(n=10 분포무가정 두측 하한, 5셀 공통). **묶음 기여 분해**: A2는 A1(`plain`)과 사실상 같고(5셀 \|A1−A2\|≤0.023) 그 부호는 **A4에 불리한 핸디캡 방향**이다 ⇒ `--chunked-prefill-size -1`·`--disable-overlap-schedule` 두 플래그만으로는 pdmux 이득이 재현되지 않는다 — §1-1 "3-플래그 묶음 처치" 교락 중 이 두 플래그는 **원인에서 배제**된다. ★★**provenance(인용 시 필수 동반)**: 이 A2-vs-A4 비교는 **사전등록 분석기 `g2_analyze.py`가 계산하지 않는다** — `tost_equivalence` 호출은 코드 전체에서 1회뿐(`:543`)이고 그 입력은 A3-vs-A4(`chunk512`-`agnostic`, `:538-539`)뿐이다. A2는 `:734`에 서술 문장으로만 등장한다("A1/A2/A4 data … remain valid regardless"). 즉 **arm·n·raw 데이터는 사전등록(rev4)이지만, 이 비교 자체는 저장된 primary 산출물(`per_arm_x60`) 위에서의 사후 계산**이다(코드 확인 2026-08-09). §3 항목34로 등재(항목33 "사후 지정 셀 이동"의 형제 사례). ★★**천장 포화(해석 제한)**: fused arm(plain/plainaux/chunk512) X_60 평균이 0.72–0.99(천장 근접), agnostic이 0.00–0.12(바닥 근접)이다 ⇒ **부호는 견고하나 크기는 포화 구간의 값**이며, E-A 블록이 이미 건 "기전 해석 금지"가 여기도 적용된다. ★★**해금 범위의 상한(overclaim 금지)**: 해소되는 것은 §1-1의 **"3-플래그 묶음 처치" 교락뿐**이다. 귀속의 상한은 **"pdmux 서브시스템 전체"**(green-context SM 분할 + 전용 이벤트 루프 + split-prefill)이고, **"SM 분할 자체"는 여전히 미분리**다 — `--enable-pdmux`가 A2의 `event_loop_normal()`을 대체해 pdmux 전용 이벤트 루프를 통째로 켜기 때문이다(§1.1). **"PD 분리 자체가 원인"으로 승격 금지** — §1-1의 NOT-YET-SUPPORTED 등급은 불변, Gate 2 본 질문은 한 눈금도 전진하지 않는다. ★**Granite r6**: agnostic 측 F-E flagged=true라 부호만(10/10, +), 크기 인용 금지. ★**감사 provenance(등급 정정)**: 세션 핸드오프(`handoff-report/session_handoff_2026-08-09.md` §2.5)는 이 R1′/R2′ 결과를 "[감사 완료]"로 표기했으나, 2026-08-09 저장소 전체 검색(`gate2/` 디렉터리·전체 `*.md`)으로 이 결과를 다루는 claims-auditor 감사 아티팩트가 확인되지 않는다. ⇒ **"감사 완료"로 인용하지 않는다.** 현재 등급 = **메인 세션 원자료 독립 재현 확인(2026-08-09)**, claims-auditor 감사 기록 위치 미확인.(같은 캠페인의 primary R3′/R4′와 §11-3 감사 면제 사실은 §14.1 addendum에 이미 기록돼 있고 그 부분은 인용 가능 — 감사 미확인은 이 R1′/R2′ 비교 자체에 한정된다.) 상세는 위 rev17 헤더, `PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #20·`CLAIM_EVIDENCE_MATRIX.md`(대조 확인, 갱신 대상 없음) 동반 갱신 참조. ★★★★★★**E-A(mixed-chunk 레버, jobs 875654/875657/875661, 2026-08-08~09) — claims-auditor 감사 완료, 판정 조건부(문구 강한 제한). 새 성능 판정 아님 — fused-측 조율 가능성에 대한 진단이다.** 원자료 `workspace/engine-port/results/p1_gates/gate2/`(`PREREG_G2EA_2026-08-07.md`·`g2ea_report_*.json`·`g2earun_8756{57,61}.out`·`g2eaprobe_875654*`, 수정 금지·인용만). **A. 레버 실현**: Stage 1(job 875654)에서 `--enable-mixed-chunk`가 Zamba2-2.7B·Granite-4.0-h-micro-base × {8192, 512} 4콤보 전부에서 realized로 확인됐다(세 독립 증인: `/server_info` top, `internal_states[0]`, HOLB `holb_open`). 기능 스모크 8/8 정상. ⚠️프로브 스크립트의 `PROBE_RESULT` 필드는 stderr 오염 버그(`g2ea_mixed_chunk_probe.sbatch:205`의 `2>&1`)로 `AVAILABLE_BUT_BURST_ERROR`를 잘못 출력했다 — 판정은 원 burst JSON 8건 직접 재파싱에 근거한다. **B. 주 결과(부호)**: E-A(jobs 875657/875661, n=10 paired, cudagraph-ON, arm 순서 무작위, 노드 gpu42/gpu40)에서 사전등록 primary 두 비교 × 4셀 = **8건 전부 TOST 등가가 발화하지 않았고, 방향은 전부 agnostic 우세**(부호 10/10, 분포무가정 정확 p = 2/1024 = 0.00195). ⇒ 사전등록 규칙상 **"조율된 fused가 pdmux를 대체한다"는 발화하지 않았고, 논문 신규성 축 전환은 없다.** ⚠️ 8건 중 7건은 F-E 발화(비정상상태) ⇒ **부호만 인용 가능.** ⚠️ cmp2(A3m)의 Granite 두 셀은 G-2 실패로 상속된 §2.1 폐기 규칙 하 **무효**다. **C. 유일한 인용 가능 정량치**: Granite-4.0-h-micro-base rate 3, cmp1: **X_60(plainmix) − X_60(agnostic) = +0.855 [95% CI +0.814, +0.896]**, n=10 paired, 부호 10/10. 양 arm 정상상태(duration 41.0s vs ideal 40.0, 실현 throughput 2.938 vs 제공 3, F-E 1.026/0.973, 런길이 불변 검정 N=60→120에서 TTFT p95 338→406 ms = 1.20×). ⚠️ **이 셀이 지정 셀이 된 것은 선행 캠페인 진단을 본 뒤의 사후 이동(r4→r3)이며, r4를 유지했다면 이 캠페인의 인용 가능 셀은 0개였다** (`PREREG_G2EA_2026-08-07.md` §3 자기인지 위험 #2). ⚠️ **같은 셀에서 TTFT 항은 통과한다** — plainmix가 agnostic보다 TTFT p95가 **19.2% 좋다**(CI [−0.256, −0.129]). 탈락은 ITL 항에서만 일어난다. **"TTFT 비열등 0건"은 거짓**이다(1/8). **D. 레버 격리**(C와 반드시 병기 — 없으면 C가 오해를 부른다): 위 +0.855 중 mixed-chunk 기여분은 **+0.010 [+0.0045, +0.0155] = 1.2%**뿐이다. 나머지 98.8%는 untuned fused와 pdmux 사이의 기존 격차(X_60(plain) − X_60(agnostic) = +0.845 [+0.802, +0.888])이며 rev4/§1-1이 이미 확립한 양이다. 4셀 전체에서 mixed-chunk 기여분은 **1.2–10.6%**. ⇒ **E-A의 primary는 mixed-chunk 레버를 격리하지 않는다.** ⚠️ X_60은 fused arm 전부 0.85–0.99로 천장 근접(정본 §1-13 ceiling-censoring 재발) ⇒ mixed-chunk 고유효과 크기는 **하향편향**. ⚠️ 그 크기(+0.010)는 HOLB 관측자 효과 잔차(rev4 §14.3: itl_p95 arm별 −9.9%~+105%)와 **같은 자릿수**이므로 **기전 해석 금지.** **E. 기전(신규, 서빙 직접 측정)**: mixed-chunk가 켜지면 prefill과 함께 스케줄된 decode가 `ForwardMode.MIXED` extend 경로로 재라우팅된다(`schedule_batch.py:1874`; `MIXED`는 `is_cuda_graph()`에서 제외 — `forward_batch_info.py:166-173`). HOLB 실측: MIXED step 지속시간이 병합 decode 요청 수에 **선형 증가** — Zamba2 252→1,844 ms(bs 0→48, ≈33 ms/요청), Granite 129→247 ms(bs 0→24, ≈4.2 ms/요청). 순수 DECODE step은 각각 9.4 / 6.8 ms. MIXED step 하나가 running 요청 전부를 1 토큰씩만 전진시키므로 요청별 ITL이 MIXED step time과 같아지고, backlog가 자라 `max_running_requests=48`·`mamba usage 1.00`을 포화시켜 admission을 막고 TTFT가 발산한다. ⇒ **정본 §1이 동적 제어에 대해 확립한 얽힘 死因(decode 굶김→ITL↑→batch 정체→admission 차단→TTFT 폭발)의 새 트리거이지 새 기전이 아니다.** **F. cudagraph 가설 반증 + 정본 부수 정정**: "mixed 배치가 decode CUDA graph를 못 써서 decode가 eager로 떨어진다"는 **설명으로서 반증**: (i) plainmix의 남은 순수 DECODE step은 `cuda graph: True`이고 중앙 지속시간이 plain과 동일(9.5 vs 9.4 ms Zamba2, 6.9 vs 6.8 Granite); (ii) 페널티가 배치 크기 비례라 그래프 launch 오버헤드보다 두 자릿수 큼; (iii) piecewise CUDA graph는 두 모델 10개 boot 전부 런타임 비활성이라 arm 간 비대칭 아님. ⇒ 실제로 일어난 것은 "decode의 eager 강등"이 아니라 **"decode 작업의 extend 커널 경로 재라우팅"**이다. ★ **부수 정정**: rev4 §1.1의 "A3는 `piecewise_cuda_graph_max_tokens` 8192→512도 함께 바꾸는 ≥2-기전 묶음" 캐비어트는 **이 두 모델에선 런타임 실측으로 무효**다(전 arm piecewise OFF). 해당 인용 금지를 해제하되 근거를 명시하라. **G. G-2(재현성 — correctness 아님)**: `--chunked-prefill-size 512`를 건 Granite-4.0-h-micro-base(flashinfer, `enable_deterministic_inference=False`)는 16-동시 greedy 요청에서 **비트단위 재현성이 깨진다** — 16 중 2 요청이 퇴화 반복 루프의 반복 단위 한 토큰(62↔322)에서 결정론적으로 갈라진다(불일치 위치 = 정확히 주기 3의 31개 지점, 출력 길이 96 동일, 두 변종은 arm 간 바이트 동일). 3회 독립 재현(875346·875611·875661), 음성대조 `plain`·`plainaux`·`plainmix`·`agnostic` 전부 통과. **이것은 correctness 결함이 아니라 reproducibility 결함이며, 엔진은 배치 형태 간 비트 재현성을 약속하지 않는다.** mamba state 이월과는 **정합하지 않는다**(그 경우 인덱스 0부터 고정 불일치 + 전혀 다른 연속이 예상되나, 관측은 반복 구조 완전 보존). **H. 스코프(축약 금지)**: {Zamba2-2.7B(triton, ctx4096) · Granite-4.0-h-micro-base(flashinfer, ctx8192), A100 108-SM, **cudagraph-ON / piecewise-OFF**, `--disable-radix-cache --mem-fraction-static 0.82 --max-running-requests 48`, `random-ids` in2000/out96, 정상상태 단일-rate {Zamba2 2,3 / Granite 3,4}, 120 프롬프트, n=10 paired(동일 job·동일 노드), agnostic v1, HOLB 프로브 전 arm ON}. **상위 사전등록 rev4의 §11-3(3차 감사)은 면제됐다 — "감사를 통과한 설계"가 아니다**(§14.1 자백). **T2(가장 무거움) — "fused 조율 공간 소진" 주장 금지**: 정본 `CONSENSUS.md:368`의 *"…가 정확히 그 축의 fused-측 레버인데 둘 다 기본값이다"*는 **대표 레버 지목이지 완전성 주장이 아니다.** 같은 기전 축의 **미시험 노브 최소 6개**(realized 값 실측): `--prefill-max-requests`(현재 `None`=무제한, `server_args.py:3959`) · `--num-continuous-decode-steps`(현재 1, `:5559`) · `--chunked-prefill-size` 2048/4096 · `--max-running-requests`(현재 48 = 실제 포화점) · `--schedule-conservativeness`(1.0, `:4029`) · `--mamba-scheduler-strategy`(`no_buffer`, `:5082`). (+`--enable-prefill-delayer`는 적용성 미확인.) ⇒ 쓸 수 있는 최대치: *"정본이 지목한 두 레버는 시험됐고 둘 다 격차를 닫지 못했다 — 다만 fused 측 조율 공간이 소진됐다는 뜻은 아니다."* **Gate 2 본 질문 전진 없음**: A2(`plainaux`)를 뺐으므로 **"PD 분리(SM 분할) 자체" 귀속은 한 눈금도 전진하지 않았고 §1-1의 NOT-YET-SUPPORTED는 불변**이다. `PREREG_G2EA_2026-08-07.md:66-67`이 A2와의 교차-job 비교를 명시 금지했으므로 875344/875346의 A2로 메우는 것도 금지. **인용 금지 목록(13건, 정본에 그대로 등재)**: 1. "등부하에서 mixed-chunk는 지연을 N배 악화시킨다"(78×·6.2×·24–35× **전부**) — 런길이 의존 실측(N 60→120에서 2.3–6.2× 변동). 2. throughput `1.938→1.303`·`0.530`·`1.070`, TTFT p95 `28,359`·`154,601`·`67,298 ms` — 무플래그 `secondary` 블록 출신, 불안정 큐 과도상태. 3. F-E 발화 셀의 X_60 크기(cmp1 Zamba2 r2·r3, Granite r4; cmp2 전 셀). 4. **"TTFT 비열등 0건"** — 거짓(1/8, C 참조). 5. "fused 조율 레버 소진" / "T1이 닫혔다" / "조율된 fused는 pdmux를 대체할 수 없다"(일반형). 6. "두 레버 모두 실패"를 **E-A 캠페인 내부 결과로** 제시 — A3-vs-A4는 E-A 사전등록 비교가 아니다(사후 계산이며 F-E clear ∧ G-2 PASS를 동시 만족하는 셀은 **Zamba2 r2 하나**: +0.879 [+0.859, +0.899]). 7. "chunked-prefill 조율이 …" 문구 — 단 F의 정정 반영 후에는 금지 근거가 약해지므로 F를 먼저 반영할 것. 8. "chunked_prefill_size=512가 Granite에서 **잘못된 출력**을 낸다" — reproducibility ≠ correctness. 9. cmp2 Granite r3·r4의 어떤 판정도 — 상속 §2.1 폐기 규칙 미적용. 10. "mixed-chunk 붕괴는 Zamba2라는 모델의 성질" — 모델과 attention backend 동시 변경(confound #10). ⚠️ 선례 `[[scale-8b-sm-sensitivity]]`의 "hybrid 급락=Zamba2 성질" 강등과 동형. 11. "PD 분리 자체" / "pdmux 필요성 확립" / "Gate 2 전진". 12. "감사를 통과한 사전등록". 13. MIXED 한계비용 8× 비대칭(33 vs 4.2 ms)의 **원인 귀속** — 미해명으로 등재. **신규 방법론 항목(§3 항목31–33 등재)**: (31) "게이트를 지표에 걸 때는 primary뿐 아니라 보고되는 모든 블록에 걸어라." F-E 집행 수정이 primary 두 비교에만 적용되고 `secondary` 블록(throughput/goodput/ttft_p95/itl_p95)은 무방비였다 — 그리고 실제로 **그 무방비 경로에서 인용이 일어났다**(`g2ea_analyze.py:662-680`). (32) "과부하 arm과 정상 arm을 같은 제공 rate에서 비교한 수치는 시스템 상수가 아니다." 런길이 의존 실측: 프롬프트 60→120에서 지연 2.3–6.2× 변동, 정상 셀만 1.20×. ⇒ 비정상상태 셀은 부호만, 크기는 지속가능 rate 대조(E-C) 후에만. (33) "사후 지정 셀 이동은 부호를 안 바꿔도 인용 가능성을 만들 수 있다." r4→r3 이동이 없었다면 이 캠페인의 인용 가능 셀은 0개였다. **후속 게이트 등재(우선순위순, `PROJECT_STATUS.md` "다음 실험 gate")**: T4-1 deterministic-inference 재확인(<0.5 GPU-hr, 폐기 규칙 해제) → T3-1/T3-2 MIXED 배치 조성 계측·micro 스윕(<1 GPU-hr each, 기전 확정) → E-C 등지속가능-rate 대조(≈4 GPU-hr, T1 정식 종결) → E-D 미시험 fused 레버 스윕(≈8 GPU-hr, T2 종결) → T3-3 backend 교차(≈2, 8× 비대칭 귀속) → T4-2 비퇴화 프롬프트 G-2(≈1). ⚠️**상위 사전등록 `PREREG_GATE2_2026-08-06.md`의 §14 addendum은 커밋 `c47fad0`으로 반영돼 워킹트리 클린이다(2026-08-09 확인) — "워킹트리 미커밋" 기록은 stale, 정정.** §11-3(3차) 감사 면제 상태(§14.1)는 별개로 불변이라 "감사 통과 설계"로는 여전히 인용 금지. `results/p1_gates/` 이하 raw dump 수정 금지(인용만). 상세 위 rev17 헤더·rev16 헤더, `PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #17–20·"다음 실험 gate" #10(E-A 항목), 원자료 위 경로. ★★★**(2026-08-09, 두 번째 정본 반영 건 — A/B/C 세 갈래, 전부 새 성능 판정 아님)** **A. HOLB G5 재채점**(result-analyst, jobs 874601/874602/874632/874633/874635, 원자료 `workspace/engine-port/results/p1_gates/gate2/g2holb_g5_tost_rescore_2026-08-09.json` 72셀 전량, 3 job × 4 arm × 6 응답변수, n=5 paired): **판정 G5 = 미결정(UNDETERMINED), 저장된 `G5=False`를 대체.** 3% 초과 통계적 지지 셀 **0/72**(미보정 최소 p_exceed=0.138, job별 Holm 후 최소 조정 p=1.000 3 job 전부), 등가 입증 **29/72**, 검정력 부족 **43/72** — G5는 관측자 효과가 3%를 넘음을 입증하지 못했고 3% 이내임도 입증하지 못했다. 저장 `G5=False`는 귀무-채택형 연언(`\|효과\|<3% ∧ CI∋0`)의 실패이지 프로브 유해성의 입증이 아니다. **구 규칙이 노이즈를 보상했다**(874635 agnostic ttft_p95 −0.77%±29.14%, 95% CI [−36.95,+35.41] → 구 규칙 PASS, 메인 세션 독립 재확인) — 역방향(구 규칙 FAIL·±3% 등가 실제 입증)도 **4셀**(예: 874633 plain itl_p95 −1.15%±0.72%, p_TOST=0.0023). **설계 층**: n=5·δ=3%·α=0.05/side에서 TOST 발화 산술 천장 SD<3.147%인데 72셀 중 **35셀(49%)**이 그 위, 80% 검정력 필요 n 중앙값 **9**(request_throughput 4 / itl_p50·mean_e2e_ms 7 / itl_p95 22 / ttft_p50 29 / **ttft_p95 89**, ⚠️SD가 df=4 추정이라 필요 n은 자릿수 수준 의미만). `PREREG_GATE2` §14.2의 "프로브가 무해함이 입증됐다고 쓰지 마라"는 **해제되지 않는다** — 동시에 반대 오독("3% 넘게 유해함이 입증됐다")도 근거 없음. §14.3의 귀인("주로 점추정이 3%를 넘는 조합이 실재하기 때문")은 **부분적으로만 참**(그런 셀은 실재하나 그중 하나도 초과가 지지되지 않는다) — 두 문장 병기 필수. **잔여 교락**: 874602 agnostic은 5/5 rep 전부 `order='off on'`(무작위화 불균형) ⇒ 그 arm의 등가 판정은 조건부. 등가 판정 29건은 전부 paired-t **정규 가정** 위(n=5 분포무가정 두측 p 하한 2/32=0.0625). **B. job 874601의 `G3=False` 라벨 정정**(메인 세션 원자료 직접 확인): `g2holb_report_zamba2_874601.json`은 4 arm 전부 `result:"FAIL"`이나 `sha_off:null, sha_on:null`·`self_repro_off/on:true` — 출력이 갈라진 게 아니라 sha 추출이 응답 스키마를 못 읽은 것(`KeyError:'text'`)이고 Phase B가 실행되지 않았다. 재실행 874633/874635는 `method_off/on:"output_ids"`로 sha 양측 일치 → **PASS**(위 A절 근거로 이미 사용됨). 874632는 Phase A 중 SLURM CANCELLED(데이터 없음). ⇒ "874601 G3 실패" 라벨은 **하네스 실패**로 정정. **이 프로젝트 서명 오류(측정 실패를 게이트 실패로 라벨링)의 여섯 번째 재발**(핸드오프 2026-08-09 §1이 다섯 번 — 텔레메트리 드롭 카운터 자기검열/UNSCOREABLE을 강등으로 읽음/HTTP 400을 G3 FAIL로/G5의 귀무-채택형 기준(위 A절과 같은 사건 계열)/프로브의 stderr 오염). **canon에 이 패턴을 다루는 기존 번호가 없어(전수 검색 확인) §3 항목35로 신규 등재**(중복 신설 아님 — 이후 재발은 이 항목 카운트만 갱신). **C. E-A 커밋 산출물의 scipy 부재 폴백**(engine-porter 발견 + 메인 세션 노출범위 실측, 범위 한정): `g2ea_report_*.json`은 scipy 없는 인터프리터에서 생성돼 `t_cdf()`가 Student-t가 아니라 정규 CDF로 조용히 폴백(저장 `p_tost`가 정확히 1.0인 이유, `g2ea_analyze.py:84-87,156-159`). **메인 세션이 노출 범위 직접 측정**: `raw_ci` 폭 역산 임계값이 **8개 비교 전부**(2 job×2 rate×2 cmp, coordinator 인용 4개 포함, 전부 df=9) implied_t=**2.2621…=t(.975,df=9)**(하드코드 표값과 일치, 1.96 아님) — **CI(raw_ci)는 오염되지 않았다.** 노출은 (i) `p_tost` 자체(이 캠페인은 관측치가 0.05 경계에서 멀어 판정 무영향)와 (ii) `t_ppf`의 df>10·표에 없는 p에 한정(`t_cdf`는 표가 아예 없어 scipy 부재 시 모든 df에서 근사값이라는 점은 (i)에 포함되되 원인 층이 다름을 기록). ⇒ **"정본 수치 정정"이 아니라 도구 규율 항목**(게이트 #14 계열, §3 항목36 신설). **과장 금지 — 이 캠페인에서 오염된 인용 수치는 없다.** 상세 위 rev18 헤더·§3 항목35·36, `PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #21·#22 동반 갱신, 원자료 `workspace/engine-port/results/p1_gates/gate2/`(`g2holb_g5_tost_rescore_2026-08-09.json`·`g2holb_g5_tost_rescore.py`·`g2holb_g5_tost_summary.py`·`g2holb_report_zamba2_874601.json`, 수정 금지·인용만). ★★★**(2026-08-10, 세 번째 정본 반영 건 — A/B/C/D, 전부 새 성능 판정 아님)** **A. 방법론 게이트 #21의 일곱 번째 재발**(job 876699, T4-1): `--time=1:00:00` TIMEOUT, 원인은 사이징이 아니라 단일 호출 스톨 — `ON+chunk512` 첫 multi-chunk generate(2552 토큰, 5-chunk)가 ~52분 무응답(스케줄러 로그 0줄, CUDA 에러·watchdog 미발화; 서버 로그 마지막 활동 23:34:42, SLURM kill 00:26:19, 메인 세션이 두 시각 직접 대조), 같은 job `OFF+chunk512`는 동일 프롬프트 ~1초 완료. **핵심**: 옛 `g2det_analyze.py`가 그 아티팩트에 `REFUTED`를 반환하고 있었다 — ON chunk512 `n_total=0`(미실행)인데 `on_clean = n_total > 0 and ...`이 False로 떨어져 REFUTED로 통과, **52분 멈춤이 실질적 음성 결과로 발표될 뻔했다.** 재발 1–6과 다른 점: 1–6은 라벨·해석 오류를 사람이 잡았으나 이번은 **분석 코드가 거짓 음성을 산출**했고 막은 것은 experiment-runner의 채점 거부(`INCOMPLETE`)였다 — 도구가 사람보다 관대했다. 사후 완화 아님(사전등록 REFUTED 조건은 "ON이 어느 rep에서든 self-mismatch≥1"인데 rep 0개는 그 관측 자체가 없다 — 옛 코드는 버그였다). 수정(2026-08-10) 후 `NO VERDICT (MEASUREMENT ABSENT)` 반환, CONFIRMED/REFUTED 분기는 5-케이스 매트릭스로 불변. ⇒ **§3 항목35(가트#21)의 재발 카운트 6→7 갱신**(아래 개정판, 신규 항목 아님). **B. 공유 하네스의 무한 대기(도구 규율, 신규 §3 항목37/게이트#23)**: `g2_holb_phaseA_lib.sh`의 `greedy_call`이 `--max-time` 없는 raw curl이었고 이 디렉터리의 모든 캠페인(g2ctrl/g2ea/g2holb/g2det)이 이 경로를 쓴다 — 소비자 10개 전수 확인 결과 4개가 타임아웃을 `FAIL`/`SMOKE_FAIL` 계열로 채점 중이었다(A의 `g2det_analyze.py` 포함). 수정: `--connect-timeout 10 --max-time 180`(env 재정의 가능), `STATUS=TIMEOUT`을 `STATUS=ERROR`와 구별, SHA 미방출로 mismatch 채점 구조적 불가, 사이드카 `.status.json`. 180s는 측정 근거(이 디렉터리 아카이브 응답 n=64의 서버측 `e2e_latency` median 0.978s/p90 2.534s/max 6.605s, 최악의 27배·중앙값의 184배 — 메인 세션이 코드 주석 근거 문단 직접 대조) — 정상 경로는 아카이브 64개+합성 실패 9종 재생 73/73 byte-identical 검증(engine-porter 보고, 메인 세션 미재현). A와 뿌리 사건은 같으나(job 876699) 레슨은 다르다: A="분석 코드가 무데이터에 REFUTED", B="공유 인프라가 무경계 대기를 10개 소비자에 전파". **C. Gate 2-S 3라운드 설계 감사 — §1-1 귀속 스코프 주석(대체 아님)**: `PREREG_GATE2S_2026-08-09.md`가 claims-auditor 3회 전부 NO-GO(rev1→2 통계층/rev2→3 게이트 인식론/rev3→4 귀무 채택형, 메인 세션 파일 직접 확인) — 3연속이 같은 자리(§5.5 앵커 발화 조건)에서 죽었고 3차 감사가 근본 원인을 문서 내부 모순으로 특정(§0.1 "두 pdmux arm 사이 등가 마진에는 외부 앵커가 없다" vs §5.5가 정확히 그 등가를 앵커 조건으로 요구). 정량(§0.0.B 원문 대조): rev3 §5.3 암묵 등가 마진 = **0.715 σ_D**, primary MDE = **0.995 σ_D** ⇒ 대리 허용오차가 검출한계의 **0.72배**; 표준 처방(TOST+마진)은 §0.1 위반, 마진을 MDE 1/4로 낮추려면 **n≈64**(현재 10). ⇒ **정본 문구(고정)**: **"P1 이득 중 'SM 분할 자체의 몫'을 두 pdmux arm 사이의 성능-층 등가검정으로 귀속하는 경로는, 이 프로젝트의 예산 범위에서 닫히지 않는다(n≈64 필요, 현행 설계 n=10). 원리적 불가능이 아니라 이 경로·이 예산에서의 불가능이다."** ⚠️**과장 금지**(귀속이 원리적으로 불가능하다로 쓰지 않는다) — **이 문장은 위 §1-1의 NOT-YET-SUPPORTED를 대체하지 않고 스코프 주석으로 덧붙는다**("아직 안 됐다"≠"이 경로로는 안 된다"), 등급어는 미실행 사전등록의 설계 감사에 맞춘다(측정 결과 아님). **감사가 깨뜨리려 시도했으나 실패한 것(견고, §0.0.A 직접 확인)**: arm 구조·Δ_split estimand 내부 타당성, T·C 드레인 대칭, 9-셀 판정표의 저자 불리 셀 실재, 부팅 단위 프로브 근거(n_eff=10), 예산 산술. 3차 감사 원문: **"이 캠페인이 죽어야 할 이유는 측정 층이 아니라 귀속 층에만 있다."** rev4는 §5.5 앵커 조건 자체를 제거해 이 하위목표에서 후퇴(패치 0줄, env 재구성만) — **Gate 2-S가 폐기된 것은 아니다.** **D. 코드 사실 문구 하향(메인 세션 자기정정)**: 이 세션 중 "`(0,108)` idx에서는 두 역할 모두 전체 108 SM에 접근한다"고 서술한 바 있다. 검증된 것은 "green context가 아니라 평범한 `torch.cuda.Stream` 쌍"까지뿐(`pdmux_context.py:124-138`, 메인 세션 직접 확인 — idx 0·idx `len-1`은 `torch.cuda.Stream(gpu_id)`, 중간 division만 `create_greenctx_stream_by_value`) — green ctx 생성이 primary context SM을 깎는지는 미측정 물리 명제(격리 수단 P-b 프로브는 공선성으로 삭제됨, engine-porter 보고). **전수 검색(2026-08-10) 결과 이 문구는 canon·파생 문서 어디에도 없다** — 정정 대상 없음, 향후 인용 규칙만 등재: (0,108) idx는 "명시적 분할이 적용되지 않는다(잔여 차감 여부는 미측정)"로만 쓴다. 상세 §3 항목35(개정)·37, `PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #21(개정)·#23, 원자료 `workspace/engine-port/results/p1_gates/gate2/`(`g2det_876699.out`·`g2det_876699.err`·`g2det_analyze.py`·`g2_holb_phaseA_lib.sh`·`PREREG_GATE2S_2026-08-09.md`, 수정 금지·인용만). ★★★★★★★**(2026-08-11) Gate 2-S 첫 유효 결과(jobs 877756/877757, 6.35 GPU-hr) — claims-auditor 적대 감사 "조건부 등재 가(可)". 별도 트랙 산출, §1-1 대체 아님, 위 C(2026-08-10 귀속 스코프 주석) 뒤에 배치.** 둘 다 exit 0/`MEASURED_AND_SCORED`, `design_conformance.conformant=True`(전 셀 n=10, 5 arm), 19/19 블록. 1차 실행(877107/877109, 6.40 GPU-hr)은 하네스 결함 6건으로 primary 0개 — 설계는 무결, 실패는 하네스 층뿐. 사전등록은 claims-auditor 설계 감사 4회(NO-GO 3 → GO-with-changes). **정본 문장(감사자 확정 범위, 그대로)**: 이 엔진·이 격자(Zamba2-2.7B r{2,3} triton / Granite-4.0-h-micro-base r{3,4} flashinfer, in2000/out96, A100 108 SM, cudagraph ON, n=10 paired)에서, pdmux 서브시스템·이벤트 루프·split-prefill·역할별 backend를 고정한 채 `PDMUX_R2_FIXED_DSM`만 108→34로 바꿔 SM을 `(74,34)`로 분할하면 **요청-내부 ITL p95 평균(α)이 4셀 전부 감소**(Δ=C−T′=**+13.95/+24.88/+16.04/+19.11 ms**, 4셀 Holm 후 최대 보정 p=1.88e-06, β=pooled p99도 부호·유의성 일치)하고 **같은 4셀에서 TTFT p95는 악화**(−183~−536 ms) — 9-셀 좌표는 16블록 전부 `S1-C`(트레이드오프). Zamba2 r2·r3는 "`FixedPolicy(34)`·sticky OFF=엔진 기본 궤적" 명명 허용(전제 검증, Gate 1 rev15/875293), **Granite r3·r4는 그 명명 금지**(전제 미검증, G1-c 미실행, in-job 반증기 `unchanged`는 검증 아님). **크기 인용 허용 셀=F-계열 미발화 Zamba2 r2 하나뿐**: α **−38.8%**[−41.6,−36.0]·TTFT p95 **+51.5%**[+35.8,+67.2](부호=T′ 대 C, 음수=분할 우수). ★**효과는 꼬리 한정**(q≤0.7 분위수는 4셀 전부 반대 부호로 유의, q0.5: −0.85/−2.58/−0.91/−1.68 ms; 기전="드문 대형 prefill 유발 decode 스톨을 균일한 소폭 decode 지연으로 교환"). ★**처치는 decode-active 시간의 35–40%만 실현**(T′ idx1 frac 0.355–0.405)되며 **100% 실현 arm(T, sticky ON)의 α 효과가 오히려 더 작아 어떤 dose 외삽도 금지**. "무분할(C)"=명시적 분할 부재일 뿐 잔여 차감 미측정(Zamba P-carve NOT-EQUIVALENT, 단 C·T′가 같은 yml·같은 green context로 부팅해 이 대비에서는 공통항 소거). **§1-1의 A4-vs-fused 격차의 성분·기여분·분해로 서술 금지, "PD 분리 자체가 원인" 승격 금지, SLO goodput·용량·fused 우열은 무언급**(같은 job에서 미조율 A2가 C를 요청 p95 ITL에서 이기는 셀 있음, TTFT p95는 4셀 전부 A2 우수 — 부호만). "SM 분할만 켠 fused arm"은 이 엔진에서 구성 불가. ⚠️**금지 6건**: ①`component_share` 인용 금지(Granite r3 Fieller 3.098="몫 310%"가 존재하나 코드 자신이 항등식이라 표시). ②두 report json `headline.text` 인용 금지(m=2 Holm을 "4셀 Holm 후"로 오기, 메인 세션이 `holm._family.size_this_job=2` 대조로 확인). ③"분할이 ITL 개선" 꼬리 한정 없이 쓰기 금지. ④Δ^cont 헤드라인 승격 금지(T mean e2e 최대 +41% 악화). ⑤T′ F-B disjunct(i) 미평가 병기. ⑥인용 셀이 지정 셀 아닌 구조적 저용량 복제 셀, 선별 필터 귀무 발화율 40.1%(1−0.95¹⁰, 메인 세션 재계산 일치) 병기. **신규 방법론**: (i) §3 항목18/게이트#9("게이트 자신이 항등식") 새 사례 — §4.5 두 안전장치가 같은 3 꼬리통계만 보고, CONVENTION-SENSITIVE 12지표 중 9개 비트동일. (ii) §3 항목34/게이트#20 새 사례 — `MIN_COVERAGE=0.98` 상수만 수입, 규칙 미구현("식별자 수입≠거동 수입"). (iii) 신규 §3 항목38 — `any()` over n reps 스크린 귀무 발화율=1−(1−α)ⁿ. (iv) 신규 §3 항목39 — §6.3-6 관측자 대칭 보고(`dropped_events`/`writer_error`) 미산출, 감사자 오프라인 복구. 상세 위 rev20 헤더·§3 항목18·34(개정)·38·39, 원자료 `g2s_report_zamba2-27b_877756.json`·`g2s_report_granite-40-h-micro-base_877757.json`. ★★★★★★★★**(2026-08-11, G1-c, job 877974, 0.10 GPU-hr) Gate 2-S Granite r3·r4 명명 제한 조건부 해제 — 새 성능 판정 아님, 크기 인용 셀 확대 아님.** G1-c(Gate 1/G1-b의 Granite 자매 job, 873945 격자 {2,3,4,6} 전부 재현, `PDMUX_TRACE_FORCE_PREFILL=1`·`TRACE_EVERY=32`, 원자료 `results/p1_gates/gate1/gate1c_result_877974.txt`)가 §8.9 전제 판정 규칙(frac((54,54))(pop A 시간가중)<0.01 ∧ max(decode_bs)<36 ⇒ VERIFIED)을 rate 3·4 양쪽에서 발화시켰다: max(decode_bs)=10/10(36 미만)·frac_5454=0.0000/0.0000, 구조적 근항등식 양성대조(pop_A_time_weighted_frac(TARGET_A))=1.0000 4 rate 전부 PASS, grid-completeness 결측 0/expected. 트리 근거는 `results/p1_gates/gate2/runtime_source_manifest_s_granite-40-h-micro-base_877757.sha256`와 15/15 바이트 동일(diff 확인, 메인 세션 재확인) — 873945 상속(G3, 재검증 안 함) 근거뿐 아니라 877757 자신과의 직접 동일성으로 강화됨. ⇒ 해제되는 것은 `PREREG_GATE2S_2026-08-09.md` §5.6.1 `name_for()`의 **명명 층 하나뿐**: Granite r3·r4에서 "간헐 전달(엔진 기본 궤적)"·"A4형" 명명이 허용된다. **크기 인용 자격은 불변**(코드 확인, `g2s_analyze.py:1157-1161` — `premise` 필드는 `nine_cell`·`gate_label`(F-계열) 산출에 입력되지 않고 결과 dict에 나란히 기록만 됨) — Granite r3는 T′ F-계열 발화, r4는 C·T′ F-계열 발화 상태라 **`SIGN ONLY, MAGNITUDE NOT CITABLE`이 유지**된다 ⇒ **크기 인용 가능 셀은 여전히 Zamba2 r2 하나뿐**(세션 초반 "1→3개로 는다" 서술은 원자료로 반증, 과장 정정). **조건부 해제 필수조건 6건(하나라도 누락 시 해제 무효)**: ① 명명 층 한정(부호 서술·헤드라인 명명에만, 크기 인용 불변) ② Granite r3·r4 인용마다 F-계열 gate 병기(`F-SERIES FIRED ⇒ SIGN ONLY, MAGNITUDE NOT CITABLE`, r3=T′·r4=C·T′) ③ 경험적 내용은 하나 — "동거 구간 realized max(decode_bs)=10(r3)/10(r4)<문턱 36"이고 frac((54,54))=0은 그 **코드 귀결**(`multiplexing_mixin.py:900-909`: idx==2 ⟺ decode_bs≥36, 항등식)이지 독립 증거가 아니므로 두 수치를 독립 증거처럼 병기 금지 ④ 증거 등급 명시(`job 877974, n=1, 873945 격자 복제, PDMUX_TRACE_FORCE_PREFILL=1[관측 밀도 32배, 관측자 부하 상한 없음 — G5 UNDETERMINED], Gate 2-S 셀에서의 직접 관측 아님, selector-level·S3 미실행`) ⑤ 트리 근거는 877757 기준(위 문단) — "873945와 바이트 동일 아님(G3 상속)"만 쓰면 오도 ⑥ 아래 Zamba2 근거표 동시 정정. **pop A `t_total_s` 인용 금지(신규, result-analyst)**: 경계 구간 dt가 interior의 11–18배라 5–29% 상향 편향 — G1-c 사전등록의 "A/B 그대로 인용 가능" 허용은 과대 허용이었다. 정직한 bracket(참고용, 크기 결론 아님): r2 [11.07,15.57]s·r3 [15.55,19.10]s·r4 [16.24,19.71]s·r6 [17.26,18.17]s. pop C 절대·상대 분수는 종전대로 인용 금지. ⚠️**해제 후에도 금지인 문장 8건**: ①"크기 인용 가능 셀이 3개가 됐다"/Granite r3·r4의 Δ·CI·%·β 크기 인용 ②"전제가 검증됐으므로 4셀이 동질적이다"(F-계열·검정력 축 비동질성 유지) ③"A4와 T′는 동일하다"(확립된 것은 인덱스 사상 동일 + decode_bs<36 관측뿐, A4는 `_slo_on=False`라 EMA·`controller_decision`·`_r2_decide_idx` 경로 자체가 없다) ④"Granite에서 (54,54)는 도달 불가"(부하가 커지면 도달 — Zamba2 r6에서 실제 발생, 게이트#16 거울상) ⑤"엔진 기본 궤적=물리적으로 prefill 74 SM/decode 34 SM"(selector 라벨, 잔여 차감 미측정, S3 미실행) ⑥"frac_5454=0과 max_decode_bs<36이 각각 전제를 지지한다"(항등식, ③ 재확인) ⑦877974의 TTFT/TPOT/ITL/goodput 어떤 수치도 인용 금지(n=1, 진단 전용) ⑧"Granite에서는 G1-b식 철회가 일어나지 않는다"의 무제한 서술(n=1·이 격자·이 워크로드 스코프 필수, 게이트#16 거울상). ★**성능 결론 불변**: `premise` 라벨은 Δ·paired t CI·Holm·9-셀·F-계열 gate 산출에 미입력(코드 확인) — 위 rev20의 Δ=+13.95/+24.88/+16.04/+19.11ms(4셀 Holm 후 최대 p=1.88e-06)·9-셀 좌표 전부 `S1-C`·크기 인용 허용 셀 Zamba2 r2 하나 문장은 **한 글자도 바뀌지 않는다**. ★**`PREREG_GATE2S_2026-08-09.md` §8.9 정오표(사후 addendum, 원문 미덮어쓰기)**: 기존 §8.9 표의 Zamba2 r2·r3 "전제 상태" 근거란이 **pop-C 시간가중 분수(비동거 구간 `(0,108)` 98%/99%)를 인용**하고 있었는데, 이 양은 `gate1/PREREG_G1B_2026-08-07.md:146`이 few-snapshot dt 팽창을 이유로 **명시적으로 인용 금지**한 것이다(Gate 1 감사 확정) — Zamba2·Granite 양 모델 공통으로 §8.9 표의 근거란을 "**max(decode_bs)<36**" 하나로 좁힌다(보수적 방향; "Granite 기준을 낮춰 맞춘 것"이 아니라 기존 Zamba2 표기가 과다 인용이었던 것의 정정). load-bearing 아님(비동거 분기 `multiplexing_mixin.py:911-912,923`는 decode_bs 비의존 코드 항등식이라 A4·T′ 공통이므로 이 정정으로 §8.9의 판정 자체는 바뀌지 않음). 정본 반영: 위 rev22 헤더·§1-1(이 블록)·§3 항목41(신규, 결정량의 밀도 의존성)·항목42(신규, 실험 payoff는 코드로 검증 후 정당화)·항목43(신규, `compute_coverage`류는 내부 구멍에 맹목). `PROJECT_STATUS.md` "확정된 결과" 1번·"방법론 게이트" #27–29 동반 갱신. `CLAIM_EVIDENCE_MATRIX.md`는 대조 확인 결과 이 항목을 인용한 서술이 없어 갱신 대상 없음. 원자료 `workspace/engine-port/results/p1_gates/gate1/{PREREG_G1C_2026-08-11.md, gate1c_result_877974.txt, gate1c_analyze.py, runtime_source_manifest_gate1c_877974.sha256, manifest_diff_gate1c_877974.txt}`(수정 금지·인용만). ★★★★★★★**(2026-08-11, Gate 2-S E1 addendum, jobs 877756/877757 재집계[GPU 증분 0], claims-auditor 적대 감사 완료) E1 채택 — 새 성능 판정 아님, 등급 하향된 조건부 채택(4셀 전부).** E1(사전등록 `PREREG_G2S_E1_ADDENDUM_2026-08-11.md`, 구현 `g2s_e1_premise.py`, 결과 `g2s_e1_premise_877756_877757.json`)이 §8.9 전제를 Gate 2-S 자신의 셀에서 n=10 직접 산출한 pooled `max(decode_running_batch_size)`(threshold 36, `gate1b_analyze.py:135-137` 동사[verbatim] 수입, 새 자유모수 0)로 재검증했다: Zamba2 r2=**14**(여유 22)·r3=**23**(여유 13)·Granite r3=**10**(여유 26)·r4=**13**(여유 23), 4셀 전부 무결성 I1–I7 통과·`VERIFIED_AT_SAMPLED_INSTANTS` 발화. ★**이번 반영은 승격이 아니라 등급 하향된 조건부 채택이다 — E1이 §2.5에서 스스로 주장한 "G1-b/G1-c 대비 밀도 페널티를 같은 크기로 받지 않는다/이것이 이 addendum이 존재할 수 있는 이유다"는 claims-auditor 감사로 반증됐다.** 채택은 **조건 7개 전부**(하나라도 누락 시 채택 무효) 하에서만 유효: ① 상태명은 항상 `VERIFIED_AT_SAMPLED_INSTANTS`(축약형 "VERIFIED" 단독·"전제가 검증됐다" 단독 서술 금지). ② **밀도 서술 정정 의무** — E1 인용 시마다 다음을 병기: *"E1의 우위는 반복수(n=1→10)와 셀 일치이며, 결정 관련 pop-A 관측 수는 G1-b/G1-c 대비 5–6× 적다(1,279·1,496 vs 6,402·8,920 — pop-A[decode_bs>0 ∧ prefill_active_bs>0] 건수를 `g2s_*_telemetry_agnostic_r{2,3,4}_*.jsonl`에서 직접 재계산해 확인: Zamba2 r2 684+r3 595=1,279, Granite r3 726+r4 770=1,496)."* prereg §2.5의 "밀도 페널티가 같은 크기로 적용되지 않는다/이것이 이 addendum이 존재할 수 있는 이유다"는 **인용 금지**(과소 서술, 반증됨). ③ **bound 병기 의무** — `sup decode_bs ≤ in-system + Poisson(λ·dt)`(새 자유모수 0, claims-auditor 산출) q=1e-9에서 Zamba2 r2/r3·Granite r3/r4 순으로 **25 / 41 / 24 / 27**을 셀별 병기한다. **Zamba2 r3는 가장 적대적 bound에서 문턱을 배제하지 못하는 유일한 셀**임을 명시(q=1e-6에서 이미 **37 ≥ 36**). ④ **복합 규칙 분할 명시** — 수입 규칙은 `frac(idx2)<0.01 AND max(decode_bs)<36`인데 E1은 앞 절반(`frac`)을 §8.9.1에 위임하고 뒤 절반(`max`)만 계산했다 — **두 절반의 출처를 모두** 적는다(감사자 독립 확인: 4셀 전부 `stream_index==2` 0건, §8.9.1 자체 산출). ⑤ **post-hoc 자백을 4셀 전부에** — 작성자가 이 addendum 작성 시점에 이미 (앞선) G1-b의 Zamba2 9/23 값을 알고 있었으므로 Zamba2를 prospective로 표기하지 않는다(Granite 2셀만 §0에서 사후 인지를 자백한 것은 불완전했다). ⑥ **§5.6.1 명명·F-계열·크기 인용 자격 불변** 재확인 문구 동반 — `premise`는 `nine_cell()`·`gate_label()`·`paired_t()`(`g2s_analyze.py:1153-1159`) 어디에도 입력되지 않는다(감사자 코드 확인). ⑦ 아래 "성능 결론 불변"과 "무료 대조"를 함께 적는다. **Zamba2 r3(margin 최소, 인용 시 강제 병기)**: "Zamba2 r3의 여유는 13(문턱의 36%)으로 4셀 중 최소이며, in-system+도착률 상한(q=1e-6)에서 37≥36이라 **샘플되지 않은 순간의 문턱 도달을 배제하지 못하는 유일한 셀**이다. 같은 모델·같은 arm이 G1-b 격자 rate 6에서 실제 초과했고(max 40, frac((54,54))=8.37%), 이 캠페인 자신의 capscan(agnostic, rate 1–6)에서도 max 31(seed7, 메인 세션 재확인)/in-system 40까지 올라간다. 문턱은 이 모델에서 도달 가능한 영역에 있다." **강등하지 않는 이유**: 강등하면 §8.9(rev5 이래)의 Zamba2 r3 "검증됨"이 먼저 무너진다(근거가 G1-b의 같은 값 23·같은 여유 13·더 나쁜 n=1) — r3만 강등은 정본 자기모순이 된다. 여유 기준의 정식 도입은 **별건 결정**이며 그 결정의 첫 대상은 E1이 아니라 §8.9의 Zamba2 r3 명명 허가임을 함께 기록한다. **rev22 필수조건④ 대체(감사자 제시안, 요지 유지)**: ④ 증거 등급 = (i) `job 877974(G1-c), n=1, 873945 격자 복제, FORCE_PREFILL=1 — pop-A 밀도 높음(8,920)`; (ii) `job 877757(Gate 2-S 자신), n=10, 그 셀·A4 직접 관측, FORCE_PREFILL=0 — pop-A 밀도 낮음(1,496=(i)의 1/6)`. **두 관측은 서로를 대체하지 않는다** — (i)은 밀도, (ii)는 반복수·셀 일치를 준다. 어느 쪽도 "샘플되지 않은 순간"을 배제하지 않으며(`TRACE_EVERY=32`, 실효 16반복당 1회), 판정은 `VERIFIED_AT_SAMPLED_INSTANTS` 등급이다. (ii)는 (i)의 값을 Granite r4에서 10→13으로 **상향 정정**한다(n=1 max는 pooled max의 구조적 하한). selector-level·S3 미실행 불변. **구 rev22 필수조건④ 문자열("Gate 2-S 셀에서의 직접 관측이 없다")는 이제 금지 문장으로 전환**(아래). ★**성능 결론 불변**: `premise`는 `nine_cell()`·`gate_label()`·`paired_t()`(`g2s_analyze.py:1153-1159`) 어디에도 인자로 안 들어간다(감사자 코드 확인) — Δ=+13.95/+24.88/+16.04/+19.11ms(4셀 Holm 후 최대 p=1.88e-06)·9-셀 좌표 전부 `S1-C`·크기 인용 허용 셀 Zamba2 r2 하나·TTFT p95 악화 −183~−536ms **전부 불변**. **무료 대조(신규, 감사자 등재)**: 같은 셀에서 T′의 pooled max(decode_bs)=13/23/10/12 vs A4 14/23/10/13(±1 이내 일치, 메인 세션이 `g2s_*_telemetry_pdmux_split34_nosticky_r{2,3,4}_*.jsonl`에서 직접 재계산해 확인) — 전제가 의존하는 **부하 동등성의 직접 증거**인데 이 addendum 자신은 산출하지 않은 값이다. **금지 문장 추가 6건**(rev22의 금지 8건·필수조건 6건은 전부 유효, 추가분): ①"VERIFIED" 단독·"전제가 검증됐다" 단독 ②"E1은 G1-c보다 밀도가 높다/밀도 페널티를 피했다"(반증됨) ③"이 캠페인 자신의 데이터가 G1-c를 대체한다"(대체 아님 — 밀도 vs 반복수는 서로 다른 축) ④`max_decode_bs`를 부하·용량·동시성 대리 지표로 사용(모델 간·rate 간 M 비교 금지 포함) ⑤"Gate 2-S 셀에서의 직접 관측이 없다"(구 rev22 필수조건④ 문자열 — 이제 금지 대상) ⑥E1-b·E1-c 실행 전에 "전제가 이 캠페인에서 검증됐다"고 쓰는 것. ★★**(3) g2s_analyze.py 문서-스코어러 불일치(E1과 독립, 방법론 게이트#20 새 인스턴스, engine-porter 소관 — doc-steward는 코드 수정 안 함)**: `g2s_analyze.py:84-89`의 `PREMISE_LABEL`이 Granite r3·r4를 여전히 `"unverified"`로 하드코딩하고 있고(주석 "Granite has NO realized observation (G1-c not run)"도 stale), 아카이브된 `g2s_report_granite-40-h-micro-base_877757.json`의 `premise_labels`도 `unverified`다 — **rev22/이번 rev23은 문서 층에서만 승격**했으므로 원자료를 직접 읽는 인용자는 정본과 반대되는 값을 얻는다. 처리: (i) 알려진 결함으로 등재(이 문단) (ii) 아카이브 아티팩트의 `premise_labels`는 **G1-c/E1 이전 상태로 동결된 스냅샷**임을 못박는 정오표(이 문단이 그것) (iii) 향후 어떤 재실행에서든 `PREMISE_LABEL`·아카이브 `premise_labels` 갱신을 요구사항으로 등재. **스코어러 자체는 지금 수정하지 않는다**(rev20 결과를 낸 감사 통과 스코어러 — 조용히 패치하면 재실행 결과가 아카이브 json과 어긋나 재현성이 깨진다). **신규 방법론**: §3 항목44(경로 없음 재사용 경계)·45(bound와 점추정 구별) 신설(아래). 항목18·39에 새 사례 追記(아래). **후속 실험(전부 미실행)**: E1-a(사전등록 후 4셀×5arm×capscan 전체에 bound 적용, 제3자/잠긴 스크립트 채점 권장, GPU 0)·**E1-b**(★결정적, Gate 2-S 4셀 A4를 `FORCE_PREFILL=1`·n≥4로 재실행 — 밀도와 셀 일치를 동시 만족하는 유일한 설계, ≈0.3–0.5 GPU-hr)·**E1-c**(★필수, 양성대조: Zamba2 A4 rate6·n≥4·force=1 — G1-b 40[초과] vs 이 캠페인 capscan 31[미초과]인 문턱-교차 구간, 없으면 `VERIFIED_AT_SAMPLED_INSTANTS`는 "한 번도 발화한 적 없는 스크린의 통과"에 불과·게이트#15, ≈0.2 GPU-hr)·E1-d(Zamba2 r3 여유 13의 정면 검정, E1-b에 포함 가능). 상세는 `PROJECT_STATUS.md` "다음 실험 gate" #10 G1-c 하위(갱신), `CLAIM_EVIDENCE_MATRIX.md`/`EXPERIMENT_ROADMAP.md` "P1 트랙" 절. 원자료 `workspace/engine-port/results/p1_gates/gate2/{PREREG_G2S_E1_ADDENDUM_2026-08-11.md, g2s_e1_premise.py, g2s_e1_premise_877756_877757.json}`(수정 금지·인용만) ★★★**(2026-08-14, E-3 realized SM count 프로브, GPU 비용 ≈0[glogin01 무비용]+job 882374) 드라이버가 요청 SM 개수를 반올림 없이 그대로 보고한다 — 새 성능 판정 아님, 위 Gate 1 블록의 인용 금지는 그대로 유지된다.** 사전등록 `workspace/engine-port/results/smsplit_realized/PREREG_SMSPLIT_REALIZED_2026-08-14.md`(§0–§6+addendum 1·2). `pdmux_context.divide_sm()`을 직접 호출해 얻은 `(74,34)`·`(54,54)`·C2 스윕 5지점(92/16, 84/24, 64/44, 54/54, 16/92) 전 7지점에서, `torch.ops.sgl_kernel.create_greenctx_stream_by_value`의 realized 반환값이 요청값과 **정확히 일치**했다(Δ=0, `realized_sum=108` 전 대상, `n_returned=4`) — 로그인 노드(glogin01, `NVIDIA A100 80GB PCIe`)와 컴퓨트 노드(job 882374, gpu43, `NVIDIA A100-SXM4-80GB`) 두 하드웨어에서 레코드가 완전히 동일. 판정 문자열 `REQUEST_EQUALS_DRIVER_REPORTED_PARTITION`. **허용 문장**: "드라이버가 보고하는 green-context 파티션은 이 격자에서 요청값과 일치하며 반올림이 없다(드라이버 자기보고 층)." **금지(전부 유지)**: 이것은 **드라이버 자기보고**이지 "실현 파티션을 측정했다"/"prefill 74 SM·decode 34 SM에서 실행됐다"가 아니다 — 위 Gate 1 블록의 인용 금지는 **그대로 유지**된다(S3 하드웨어 실행 층·`%smid`의 SM id 집합 disjointness는 여전히 미측정). 기존 캠페인 판정문(873944/874478/875293/877974/877756/877757)에 사후 부착 금지, Gate 2 본 질문("PD 분리 자체" 귀속)은 한 눈금도 전진하지 않는다. **부수 함의**: `%smid` R0 사전등록 §0.1의 payoff 항목 1(`g2s_analyze.py:1488`의 `log(108.0/34.0)` 분모 정정)은 **정정 대상이 없음이 확인**됐다(34는 요청값이자 드라이버 보고 realized 값). `%smid` F2의 "다섯 번째 세계"(disjoint ∧ ∪⊊D)는 **개수 층에서는 관측되지 않는다**(`realized_sum=108` 전 대상, id 집합 층은 여전히 미측정). ★**부수 발견(방법론 게이트 #32 새 사례로도 등재)**: 이 프로브가 `glogin01`(A100 80GB **PCIe**)과 컴퓨트 노드(A100 **SXM4**)의 하드웨어 SKU가 다름을 직접 관측해, "8B decode-SM 민감도 측정 노트"의 트래픽·roofline 하드웨어 정정(2026-08-14)의 결정적 근거가 됐다(§3 항목46 追記). 정본 `PROJECT_STATUS.md` "확정된 결과" 1번(E-3 블록)·"8B decode-SM 민감도 측정 노트"·"방법론 게이트" #32, 원자료 `workspace/engine-port/results/smsplit_realized/{smsplit_realized_glogin01_2026-08-14.json, smsplit_realized_882374.json}`(수정 금지·인용만) | ★**R0(2026-08-22, job 889631, gpu40, 0.0275 GPU-hr, claims-auditor `CONFIRMED(scoped)` — 등재 가능(조건 4건), 사전등록 `results/smid_census/PREREG_SMID_R0_2026-08-14.md`, 2층 감사 `results/smid_census/audit_smid_r0_2026-08-21/VERDICT.md`)** — 위 E-3가 드라이버 자기보고 층(요청값=반환값)만 확인했던 것과 달리, R0는 **엔진·모델·요청 없는 별도 프로세스**에서 eager 스트림 위 `%smid` census로 **id 집합 층**을 처음 쟀다: 상보 green 파티션 두 집합이 서로소(교집합 0)이고 합집합이 green ctx 생성 이전 평범 스트림 관측 id 집합과 집합으로 동일(`GLOBALLY_CONSISTENT_LABEL`, `stop=false`, `sizes=[74,34]`가 `divide_sm(108,(8,0),2)` target과 정확히 일치, idx2 `[54,54]`도 일치). ★**"물리 SM 인덱스"가 아니라 "전역 일관 라벨"**(§3.4)이라고 읽어야 한다 — 카디널리티를 계산 자원 비율로 환산 금지(§0.2-4 상당). **R2(기전, 서술 한정)**: 같은 스트림으로 green ctx 생성 전/후를 재면 `D \ S_post = ∅`(양쪽 포화, `min_hits=155`) — 이 프로세스·이 기판·**green 스트림이 유휴인 순간**에 한해 green context *생성 자체*가 primary context 스트림의 도달 가능 SM id 집합을 줄이지 않았다. 스코프 3개 필수 병기: (i) 도달 가능 **id 집합**이지 가용 계산량이 아니다 (ii) **유휴 순간**의 진술이다(green 커널 실행 중 시간적 경합 미측정) (iii) 포화는 부재의 증명이 아니다. R5(서술 전용, 마이크로 체제 한정)는 동시 창 2개에서 SM id 공유 0을 관측하나 R0의 서로소 성질로부터 대부분 연역되는 복제다. ★**아티팩트 결함 2건**: N1(`.txt` 판정서가 `smid_l0_census.py:1381`의 `[:4000]` 절단으로 `stop`·`plain_control_detached`·`control_status` 누락, `.json` 4777B vs `.txt` 4127B) · N2(`setup.green_ctx_attached`의 이름이 값의 부정 — `false`가 "부착됨"을 뜻함) ⇒ **`smid_l0_verdict_889631.json`만 인용, `.txt`/`.out` 인용 금지**. ⇒ **S3·G1-d는 여전히 닫히지 않는다**(L0 유사물만 측정, cudagraph-ON 운영점 전달 문장 금지, `CLAIM_EVIDENCE_MATRIX.md:704`은 미종결 유지) — Gate 2 본 질문("PD 분리 자체" 귀속) 전진 0. 정본 `reports/CONSENSUS.md` rev43·§3 항목76·77(신설), `PROJECT_STATUS.md` "확정된 결과" 1번(R0 addendum)·"다음 실험 gate" #11 레지스트리 `%smid` R0 행(2026-08-22 갱신), 원자료 `workspace/engine-port/results/smid_census/{smid_l0_verdict_889631.json, smid_l0_raw_889631.json}`(수정 금지·인용만). <!-- [CS-OK] 이 행은 §1-1 인용 금지 문구를 **열거**한다(금지를 서술하는 정본 문장). 2026-08-22 R0 추가분은 금지어를 쓰지 않는다. --> ★★★**P0-A addendum(2026-08-23, job 890893, gpu43, A100-SXM4-80GB cc (8,0), compute mode `Default`, exit `0:0`, GPU 0.054 GPU-hr, claims-auditor `CONFIRMED with conditions`[조건 C1–C8], 판정서 `workspace/engine-port/results/bcg_probe/audit_p0a_result_890893_2026-08-23/VERDICT.md`)** — S3·G1-d의 **또 하나의 L0 관측**(R0의 자매 관측이지 L1 서빙 관측이 아니다). 판정 = `CONFINEMENT_PRESERVED_THROUGH_GRAPH_REPLAY`. 인용 대상은 **`p0a_verdict_890893.json`뿐**(게이트 #56, `.txt` 인용 금지). ★**확정 문구(그대로 인용, ①–⑦, `P0A_RESULT` §8 원문)**: ① 결과 — 엔진·모델·요청·서버가 없는 별도 프로세스에서, `divide_sm(108,(8,0),2)[0] = (74,34)`(운영점 `slo_sched/pdmux_d34.yml`의 `manual_divisions`와 같은 수) 분할의 decode 절반(34) 스트림에 캡처한 단일 토이 커널 그래프를 같은 스트림에서 replay했을 때, 관측된 `%smid` 라벨 집합은 같은 스트림 eager census의 34-라벨 집합과 정확히 일치했다(`Δ = E ∪ E_rev = ∅`, `exact_set_match=true`, `S(graph_green) ⊉ D`). ② 이 `∅`은 관측 부재가 아니다 — graph 레그는 2 sweep × 16,740 = 33,480 block 관측을 냈고(총 히트 = 발사 블록 수와 정확히 일치 ⇒ 미기록 칸 0), 그중 34-라벨 집합 밖에 떨어진 것은 0건이다(라벨별 최소 히트 476, 양성 하한 문턱은 1). 같은 레그를 두 번 census한 `Δ_split`은 세 green 레그 전부 `∅`. ③ 전 사전등록 게이트 통과 — 5 레그 전부 포화(첫 grid 점부터 평평) · green pair 서로소 ∧ `D`(=108) tile(`P4c`, R0 disjointness의 이 프로세스 복제) · 귀무 채널 `S(graph_plain) △ S(eager_plain) = ∅`(양방향) · green 2 스트림 부착 ∧ 평범 대조 2개 미부착(양측 대조 발화) · 계측(P1) 생존, 컴파일 변종 1개. ④ 부수 도구 타당성 사실(신규) — green-context 스트림 위 CUDA 그래프 캡처·replay가 이 기판에서 가능하다(저장소 전례 0건, `NOCAP`은 사전등록된 살아 있는 결과였다). 실측 캡처 75/75(결정 50 + 서술 25), replay 실패·warmup 실패 0건. ★단 단일 커널 노드 · `pool=None`(엔진은 공유 memory pool) · `capture_error_mode="global"` · torch 2.9.1+cu130 · triton 3.5.1 한정이며, 엔진의 캡처 경로에 대한 진술이 아니다. ⑤ 서술 레그 2개(판정 규칙 없음, n=1 sweep, 게이트 미적용) — `capture_green_replay_plain` union 34(eager green 집합과 원소까지 동일), `capture_plain_replay_green` union 108(`D`와 원소까지 동일). ★기전 해석 금지 — 이 패턴은 (i) "한정이 캡처 시점에 박힌다"와 (ii) "`CUDAGraph.replay()`가 ambient 스트림이 아닌 곳에 launch한다"를 구분하지 못한다(두 가설이 같은 두 수를 예측, H1/H2 비식별). 관측만 기록한다. ⑥ 스코프(전수) — 모델·요청·서버·엔진 없음 · 공유 graph memory pool 아님 · 분할 1개(74,34)의 decode 절반만(prefill 74 절반은 eager로만 관측) · ★동시부하 0(상보 절반 유휴, R0의 동시성 블록에 해당하는 측정 없음) · ★캡처당 replay 1회(반복 replay·stream-group 전환 후 유지 여부 미측정) · 그래프 노드 1개(memory op·NCCL 없음) · compute mode `Default`·단일 프로세스 · cc (8,0)·이 클러스터의 이 드라이버·이 torch 빌드 한정. `%smid`는 전역 일관 라벨이지 물리 SM 인덱스가 아니며, 집합 카디널리티를 계산량으로 환산하지 않는다. `PRESERVED`는 아무 게이트도 닫지 않는다(사전등록 §0.2 — 값어치는 반증 쪽에 있었다). ⑦ 인용 규율 — 인용 대상은 `p0a_verdict_890893.json`뿐(게이트 #56, `.txt`는 콘솔 전사). 부착을 인용할 땐 `run_green_ctx_attached`(긍정형)만 쓴다 — `adapter.attachment_positive.observed`의 값은 생산자 원값 `green_ctx_is_null`이라 의미가 반대다(R0 N2/게이트 #61의 한 층 위 재발, P2). 드라이버 버전·경과시간·GPU-hr는 `.json`에 없다(잡 전사/SLURM 기록에만, P1). ★**정정된 과잉 진술 2건 — 그 정정된 형태로만 인용**: (a) *"기판이 R0와 일치한다"*가 아니라 **"검사한 두 축(compute mode `Default`, census sha256)에서 R0와 불일치 없음"**(노드는 gpu40→gpu43로 다르고, 드라이버·torch 축은 R0 원자료에 필드가 없어 비교 불가) · (b) *"green-stream graph capture WORKS on this substrate"*는 위 ④ 한정 없이 단독 인용 금지. ★교차 레그(34/108) 관측은 등재하되 **기전 해석 금지**(⑤ 참조) — H1(캡처 시점 한정)과 H2(`CUDAGraph.replay()`가 ambient 스트림이 아닌 곳에 launch)가 이 두 수를 똑같이 예측한다. ★**금지 문장**: "구멍 C가 닫혔다"·"P0-A가 R4에 답했다"·"cudagraph-ON 운영점에서 SM 분할이 전달된다"·"엔진의 decode 그래프도 갇힌다"·"한정은 캡처 시점에 박힌다"·"replay 스트림은 무관하다"·"물리 SM"·라벨 카디널리티의 계산량/점유율 환산·성능·정책 문장 전부·"Gate 2('PD 분리 자체' 귀속)가 전진했다"·"S3/G1-d가 닫혔다"·"기판이 R0와 일치한다"·"매니페스트 검증을 통과했다"·"양성 하한 155(또는 476)를 통과했다"(문턱은 1)·"하네스가 옳다고 판정됐다"·"규칙층이 닫혔다"·d16/d44·다른 분할·다른 커널·다중 노드 그래프로의 일반화. ⇒ **S3·G1-d는 여전히 닫히지 않는다**(P0-A도 R0와 같은 L0 유사물, 서빙·cudagraph 미측정 — 남는 질문은 엔진 층 L1 in-server boot census[R0 §9의 R4/구멍 C]). GPU 지출 0.054 GPU-hr·새 성능 판정 0건·등급 변경 0건·정책 순위 변경 0건·HE0 불변·gate #13/#16 "닫았다" 금지 승계. 상세 `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리 P0-A 행, `reports/paper/CLAIM_EVIDENCE_MATRIX.md:704`(S3, P0-A를 두 번째 L0 관측으로 追記). <!-- [CS-OK] 이 문단은 §1-1 인용 금지 문구를 열거한다(금지를 서술하는 정본 문장). 2026-08-23 P0-A 추가분은 금지어를 쓰지 않는다. --> ★★★**F2 양성대조 addendum(2026-08-24, job 891612, gpu43, 1분03초, exit `0:0`, GPU 0.017 GPU-hr, 판정 `REPLAY_IS_THE_WRITER`, 인용 대상 `workspace/engine-port/results/bcg_probe/p0a_f2_verdict_891612.json`뿐[게이트 #56])** — 890893 결과-audit이 남긴 유일한 전제(§5-C4, "census 텐서를 쓴 것은 replay다")를 닫는 0.02 GPU-hr급 대조. 같은 green-decode 스트림 위 두 레그가 replay 유무 **한 단계만** 다름: `capture_only`(25/25 캡처·replay 0회) → **census 라벨 0개** / `capture_replay`(25/25 캡처·25회 replay) → **34개**(890893의 34-라벨 집합과 일치). ⇒ census를 쓴 것은 replay이지 캡처 시점 launch가 아니다 — 890893의 집합 술어가 "아무도 replay하지 않은 텐서" 위에서 공허하게 만족됐을 가능성이 배제된다. ★**닫는 것은 C4 하나뿐**: 성능 주장 0건·게이트 0건·§6 스코프 4건(동시부하 0·캡처당 replay 1회·그래프 노드 1개·decode 절반만)에 대해 무언·구멍 C·R4 무답 — 위 금지 문장 전부 승계. shim은 인용 하네스(`p0a_graph_sm_confinement.py`)에서 **subclass**했고(재구현 아님, `CaptureOnlyShim.__mro__[1] is P0A.GraphLaunchShim` 자기검사로 확인), `GraphLaunchShim.__getitem__` 소스가 890893을 실행한 커밋(`0ba9394`)과 이 job의 HEAD(`61adc343`)에서 **동일**(doc-steward 독립 재확인, `git show <rev>:<path>`로 함수 소스 추출·해시 일치)함을 확인해 F2가 탄 launch 경로가 890893의 것과 같음을 보였다. 정본 반영 = 이 addendum, `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리 P0-A 행 追記. <!-- [CS-OK] 이 문단도 §1-1 인용 금지 문구를 열거한다. 2026-08-24 F2 추가분은 금지어를 쓰지 않는다. -->
| 2 | **운영점 = cudagraph-ON** | decode wall 제거(TPOT 41→12ms), goodput ~1.5–2×↑. 기존 no-cudagraph 수치는 전부 하한 |
| 3 | ★**layer-type 런타임 정책 — 층 경계 SM 전환 계열 死**(구 라벨 "全형태 死"; ★2026-10-29 범위 정정, 감사 r1 #2: "全형태"는 KISTI A100·Zamba2-2.7B·triton·no-cudagraph에서 SGLang 공개 PD-mux 루프 위에 구현한 "층 종류 경계마다 SM 분할을 바꾸는" 정책 계열[coord R0d·OPT·v4·PF]에 한정 — 모두 agnostic·tuned static에 졌다[TPOT 42→124 ms, 최적화 후 85 ms]. 층 종류를 span 크기[시간 예산]로만 쓰는 정책, 박자 영역, handoff, preemption, cudagraph-ON 구현은 시험하지 않았다. 같은 행 근거의 '4모델 agnostic 4/4 승'은 미조율 la 배선 대비 — confound 2, 이 범위 판정의 근거는 coord 계열 측정; 감사 r2 E2·E9) | 근거는 **서빙 직접 측정**: 4-모델서 agnostic 4/4 승 + **coordinated per-type 구현이 TPOT 42→124ms**. **(B,L) 2D knee**: 재배분 lever **Diff B ≈ 1.0 (L≥8000, 0.96–1.04)**. ⚠️**정정(2026-07-17)**: **L=2000선 Diff B≈1.35**(B1 1.38/B48 1.34)이고 **격자가 실 서빙 regime(ShareGPT 98%가 L<2k)을 안 덮음** ⇒ **"lever 부재" 기전은 long-context 한정·짧은 L엔 외삽**. 결론은 서빙 측정이 지탱하며, 짧은 L의 死因은 **(D) granularity**로 추정. 시각화 `results/prefill_knee/diffA_vs_diffB.png`. **✅ WIDE 스윕(L 256–32768×B 1–16, 2026-07-18, jobs 857371/857477)으로 확증**: lever는 **L≤512서 실제로 열림**(Diff B 256→1.42/512→1.22), L≥1024 ≈1.0; 기전=짧은 L서 둘 다 SM 미활용(mamba 44SM 포화); **그래도 死**(stakes sub-ms/layer ≪ (D) 42→124ms, batch 무영향). `knee2d_wide.png`. decode-side는 lever 있으나 sub-step (D)drain + **cudagraph 비양립**. §14 예약도 fixed d16으로 degenerate. ★★**강등(2026-08-04, claims-auditor+result-analyst X2′ 재집계, 4,104 ZBPT줄/285셀 블록평균 역산, `workspace/engine-port/results/prefill_knee/AGGREGATE_COMPOSITION_2026-08-04.md` REV.2, UNAUDITED 배너 유지)**: 계측 결함 2종 확인 — (1) **버킷 비대칭**(`src/models/zamba2.py:163` `_zt("attn")`=RadixAttention 코어만·qkv/o_proj/MLP 제외 vs `:259` `_zt("mamba")`=mixer 전체) (2) **누산기 러닝평균**(`:391-394` `_zt_acc`가 emit 시 리셋 안 됨 + `knee2d_wide.sbatch:120`·`decode_knee_vs_ctx.sbatch:90`의 `tail -1`). attn·mamba를 나란히 재구성하면 **둘 다 부풀려지나 attn은 mamba의 1/20~1/2뿐**(비순환 확증: 두 독립 job이 같은 셀서 보고 mamba 111.578 vs 116.648=1.0454×인데 steady 84.012 vs 83.941=1.0008×). ⇒ **"WIDE 스윕으로 확증"은 철회**: steady 재계산 **L=256은 단일값 인용 금지, 밴드 [1.24, 1.34]로만**(추정량 의존, 보고 1.42는 warm-up 편향) / **L=512 1.198**(보고 1.22). **"L=2000선 Diff B≈1.35 ⇒ lever는 L↓에서 열린다"는 REFUTED** — steady **1.0081** [1.0078, 1.0084](보고 1.32/1.38은 런 간 4.5% 불일치, steady는 두 독립 job이 0.08%로 일치); **B=48 행은 shape 혼합 셀이라 별도 인용 불가**. ★정책 단위(모듈 전체)로 환산하면 `R_policy ≈ 1 + w_attn·(DiffB−1)`(`w_attn`=attn/(attn+mamba/6), L=256서 9.6%) ⇒ **1.032/1.031로 소멸** — 단 이는 독립 증거가 아니라 `w_attn`이 작아 U-K가 구조적으로 1로 끌리는 결과다. ⚠️**n_indep=1**(WIDE는 셀당 런 1개) — 모든 CI는 **런 내 블록 정밀도이지 재현성이 아니다**. **판정 자체는 불변**: "layer-type 런타임 정책 全형태 死"는 서빙 직접 측정(4모델 agnostic 4/4 승, coordinated TPOT 42→124ms)이 지탱하며 이 강등의 영향을 받지 않는다 — 바뀌는 것은 **기전 서사**뿐이다("lever는 있었는데 (D)가 삼켰다" → "정책 단위에서 lever가 애초에 없었다", negative가 더 깨끗해짐). ★**Diff A/B를 인용하는 모든 정본 문장에 "no-cudagraph micro" 라벨 필수**(`knee2d.sbatch:61`·`knee2d_wide.sbatch:82` 둘 다 `--disable-cuda-graph`, 기존 미기재). ★★★**백엔드 스코프 배너(2026-08-28 2차, doc-steward, `deprecated_v2/README.md` §1–§2 비준 반영)**: 위 Diff A 지수(attn~L^1.916±0.021·mamba~L^0.954±0.008)·Diff A 교차점(≈3k tok, 진폭 21×)·Diff B steady(1.0081)·`R_policy`(1+w_attn·(DiffB−1), w_attn=9.6%)는 전부 **`--attention-backend triton` + Zamba2-2.7B 계열 한정**이다. 이 세션에서 이 혼합이 **연구자 선택이 아니라 엔진 강제**임이 확인됐다 — Nemotron-H 계열+`triton`=부팅 거부(`server_args.py:1959`), Zamba2+`flashinfer`=스케줄러 사망(2/2, job 896776) ⇒ 백엔드를 고정한 채 모델 계열만 바꾸는 대조는 이 기판에 존재하지 않는다(신규 게이트 #83, 아래 §3 항목103). **Nemotron-H 계열(Nemotron-Nano 등)로 이 지수·교차점·steady비를 이전 금지.** ★**하네스 스테일 등재**: `results/prefill_knee/knee2d.sbatch:105`가 `grep "ZBPT mode=..."`를 찾는데 실제 계측은 **`ZBPT2`**를 emit한다(코드 주석상 의도된 fail-loud) — 그대로 재실행하면 `RESULT` 줄이 전부 빈 채 `boot_ok=1`("health 통과일 뿐")로 "성공"처럼 끝난다. 수리 대상으로 `reports/AUDIT_DEBT_2026-08-23.md` §7에 등재(정본 아님, 작업 목록). ★이 배너는 **§1-3 판정 자체를 반증하지 않는다** — "layer-type 런타임 정책 全형태 死"는 4모델 서빙 직접 측정(agnostic 4/4 승, coordinated TPOT 42→124ms)에 근거하며 그 4모델 캠페인은 애초에 triton 백엔드 단일 조건이었다. 상세 `deprecated_v2/README.md`. 상세 [layertype_dynamic_NEGATIVE_2026-08-04.md](layertype_dynamic_NEGATIVE_2026-08-04.md)·[layertype_dynamic_POSITIVE_2026-08-04.md](layertype_dynamic_POSITIVE_2026-08-04.md) ★**범위 단서(2026-10-27, promote 6차, 감사 lockstep 진단 r1 P2)**: "layer-type 死의 근거(coordinated TPOT 42→124 ms, cudagraph 비양립)는 정책 구현 자체의 layer 경계 동기화이며 기판 lockstep 정지와 독립이다." |
| 4 | ★**얽힘(entanglement)**(cap 구속, prefill 입장 직렬 루프에서; 2026-10-29 범위 정정, 감사 r1 #7) | prefill·decode가 running batch(`max_running_requests`)·KV 공유 → **decode 굶김 → ITL↑ → batch 정체 → prefill admission 차단 → TTFT 폭발**. 실측: **d16은 prefill에 92SM(최대)를 주고도 TTFT 7.24s**, d24(84SM)는 1.21s. ⚠️**인용금지(2026-08-04, `layertype_dynamic_POSITIVE_2026-08-04.md:159`) — 이 "7.24s" magnitude는 폐기 벤치 n=1**(stationary ShareGPT rate 8, 방법론 게이트 #2로 폐기된 벤치·§1-14의 절벽 rate)이라 **인용 금지**다. **방향**(decode 굶김→prefill admission 차단이 TTFT를 악화시킨다)은 변화 trace n≥4가 지지하므로 그대로 유지한다. ★**doc-steward 정정(2026-08-16)**: 이 인용금지가 `CLAIM_EVIDENCE_MATRIX.md` Claim C·`venue_positioning.md`(§0.1·C3)에 전파되지 않았던 결손을 이번 rev에서 바로잡았다(세 곳 모두 배너 추가) — `PRIZE_SIZE_ARGUMENT_2026-08-16.md` rev1이 바로 이 미전파에 걸려 §2.3에서 이 수치를 반례로 오용했었다(rev2에서 자체 정정, 상세 §3 항목58) ★★**2026-10-02 범위축소(사용자 승인, claims-auditor 결과감사 2026-10-02 포함)**: 이 얽힘의 TTFT 경로는 — TTFT 차이의 **≥95%가 공유 대기열(backlog)**에 있다는 것은 **산술로 CONFIRMED**(in-flight ≈100ms vs TTFT차 219–945ms), 그러나 그 backlog를 **running cap(=mamba pool) 48 포화**로 귀속하는 것은 **정합(consistent)이지 증거가 아니다 — NOT-YET-SUPPORTED**(C-4 cap 구속 시간비 미집계; E-1 cap 48 vs 192 대조만이 가를 수 있다). cap 비구속 운영점으로의 일반화도 NOT-YET-SUPPORTED[CS-OK]. 근거 `AUDIT_LOGIC_VERDICT_2026-10-01.md` D-3(=Claim C) · `AUDIT_RESULT_VERDICT_2026-10-02.md` 항목6 ★★★**반증(2026-10-02, claims-auditor FOLLOWUP 결과 감사 `AUDIT_FOLLOWUP_VERDICT_2026-10-02.md` §2·§5)**: "C-4 cap 구속 시간비 미집계"는 더 이상 맞지 않다 — 집계 결과, 등록 기준(대기열 조건 없는 "HI running≥46 시간비 과반")으로는 cap occupancy≥46 시간비가 **과반(0.516, 0.47–0.57)**이다. 단 엄격 정의(=48∧queue)로는 비과반(0.42)이라 **정의에 따라 라벨이 뒤집힌다** — C-4는 후보(7)에 어느 쪽 라벨도 못 매긴다(엄격 정의를 등록 상수로 승격하지 않음, 게이트 #110). ★**동거율(co-residency rate) 정의 결정(2026-10-02, 사용자 직접 지시)**: "동거율"은 **(a) prefill in-flight 구간 ∩ decode-active 벽시간**으로 확정한다. "(b) 분할 하에서 실행된 decode 시간"은 별개 양("분할 하 decode 시간비")으로 부르고 동거율이라 하지 않는다. HI 시간가중 동거율 31/39/57%(+1 iter/점추정/최조기 세 규약 점, LO는 17–22%)는 정의 (a)의 추정값이나, **재구성 self-test v2**(합성 데이터 16 시나리오 중 11개 실패, 전부 상향 편향 +1.4~+6.1pp)로 **재구성 자체가 미검증**이고, 독립 추정량(decode 감속 기반, `he0_coresidency_indep.py`)은 구조상 정의 (b)에 가까운 양을 재 **(a)의 폭을 좁히는 데 쓸 수 없다**(`INCONCLUSIVE`, 사전등록 합성 자격 미달). (a)의 폭을 실제로 좁히는 길은 prefill in-flight 시작/종료와 decode iteration 타임스탬프를 남기는 per-iteration telemetry 재실행뿐이다(GPU, 사용자 결정 대기). 상세 `workspace/engine-port/results/he0_contamination_2026-10-01/CORESIDENCY_2026-10-02.md`(result-analyst 산출, claims-auditor 결과 감사 전 — 위 FOLLOWUP §2·§5 C-4 정정만 반영 완료, 동거율 정의 논의는 참고용). |
| 5 | ★**최적 split = 부하 의존 (이동함)** | `최적 D_sm = max(모델 floor[attn-decode knee], 부하항[∝ λ×output_len])`. ★**floor 자체가 ctx 의존 (2026-07-18, job 858811)**: decode step의 attn 비율이 ctx 따라 이동(ctx256=5%→ctx16k=79%)해 **whole-decode SM-민감도가 1.1×(ctx256, SM-free)→10.5×(ctx16k, SM-hungry)**, 최적 decode SM knee **16→44→108→108**. ⇒ 짧은 ctx=decode에 SM 조금·긴 ctx=많이. (per-type 분할 아님=offline predictor 입력; `results/r0c/decode_knee_vs_ctx.png`). ⚠️**단 '민감도'는 triton/no-cudagraph 마이크로벤치 값**: decode-attn은 원리상 memory-bound지만 이 커널은 **HBM 대역폭 미포화(MLP-limited)라 108 SM까지 ~선형 스케일**(효율 44→108서도 ≈1.0). **운영점(cudagraph)선 HE2가 decode non-binding으로 관측** ⇒ 운영점 magnitude는 열린 질문. `decode_attn_saturation.png`. 저-decode-부하(synthetic o32/o96)=d16 / 실 trace(ShareGPT r8)=**d24·d44**. **d16 1.056 vs d24 5.28 = 5× 격차로 노이즈(±1.3) 압도**. ★**오독 방지 각주(2026-08-04, claims-auditor)**: 이 "knee"는 **decode-only·예산 무제약 cost 곡선의 argmin**이며 예산 제약 하 최소 필요 D가 아니다 — `최적 D_sm = max(floor[knee], 부하항)`에 knee=108을 대입하면 **항상 D=108 ⇒ prefill 0 SM**이 되어 PD-mux가 성립하지 않는다(§1-5 내부 자기모순). **이 knee를 floor에 대입하지 말 것.** ★★**계측 결함 3건 확인 + 인용 금지(2026-08-04, claims-auditor, job 858811)**: (i) 위 §1-3과 동일한 버킷 비대칭(`_zt("attn")`=코어만 vs `_zt("mamba")`=mixer 전체) ⇒ "attn 비중"은 decode step의 조성이 **아니다**; (ii) `results/r0c/decode_knee_vs_ctx.sbatch:45` `SM_LIST=(full 44 24 16 8)`로 **`full`이 항상 첫 arm** ⇒ warm-up 편향이 **모든 비의 분모**에 걸림; (iii) **물리 불변량 위반** — mamba SSD decode는 ctx에 O(1)이어야 하는데 sm44에서 **1.98× 산포**, `full`(108 SM)이 sm44보다 **2.34× 느림**(ctx256 65.655 vs 28.057). ⇒ **"attn 비중 5%→79%"·"ctx256 = 1.1× SM-free"·"knee 16→44→108→108" 인용 금지.** 보정 시 ctx256 민감도 **1.140 → 2.513×**. 재측정 진행 중(계측 수정 후 4 ctx × 5 SM × n=3, 미제출). 상세 [layertype_dynamic_POSITIVE_2026-08-04.md](layertype_dynamic_POSITIVE_2026-08-04.md) §2.4·[layertype_dynamic_JUNCTION_2026-08-04.md](layertype_dynamic_JUNCTION_2026-08-04.md) §1.1 |
| 6 | ★**비대칭** | decode **과다공급**=저부하서 거의 무해 / **과소공급**=고부하서 파국 ⇒ **최악 phase 기준 decode-heavy static이 두 phase 모두 안전 → 지배** ★★**2026-10-02 범위축소(사용자 승인)**: "decode 과다공급=저부하서 거의 무해"는 **goodput 함수·노출 조건을 명시해야만** 인용 가능 — 조건 없이 "무해"로 쓰지 말 것(§1-13 각주 E/F 참조, 등급·결론 불변). 근거 `AUDIT_LOGIC_VERDICT_2026-10-01.md` D-5. ★범위 정정(2026-10-29 범위 정정, 감사 r1 #8): 위 비대칭은 비sticky SGLang PD-mux 루프(decode-only·prefill-only 구간은 전 SM 복귀)에서 decode-heavy static 라벨의 과다공급 비용이 동거 구간에만 생기는 구조에 묶인다. 라벨은 목표 D이지 실현 할당이 아니다(결정 49). |
| 7 | ★**동적이 best-static을 못 넘음 (HE0)** — **n≥4 견고(이 trace 범위 한정, 2026-10-02 재서술 참조; ★SGLang 공개 PD-mux 루프[결정 = prefill 배치 입장 시점, 전환 = 진행 중 prefill drain, 이 trace 배치의 94–95%는 span 1개]에서, 2026-10-29 범위 정정, 감사 r1 #5), 시험한 두 SLO 점(3s/60ms·chat 300/50ms@rate8)에서 재현 (§1-17)** | **변화 trace**(유효 벤치). **d44 3.220±0.013 (n=4)** > **d34 3.171±0.025 (n=4)** > **bind+GATE 3.132±0.019 (n=9)** > bind no-gate 2.934±0.306 (n=4). d44↔bind+GATE 격차 **0.088 = 5.4 pooled-σ**. (n≥4: d24 3.039±0.130 / slo 2.964±0.025 / d16 2.846±0.055). ※ 전부 **TRUE goodput** — 구 보고값(9.649 등)은 하네스 3× 부풀림, `f921ae8`서 수정, **순위 불변**. ★**tight SLO(chat 300/50)로 재튜닝해도 동일**(§1-17: d44 73.2%≫bind+GATE 44.3%) — 관대 SLO 한정 아님. ★★**정본 술어 서술 追記(2026-08-23, NSL-1 rev3 규칙층 재감사 §7, `workspace/engine-port/results/nsl_lever/audit_nsl1_rules_rev3_2026-08-23/VERDICT.md`, 성능 판정 아님)**: 이 행이 인용하는 변화-trace 하네스(`sharegpt_vary_bench.sbatch:88,92`, `interactive_bench.sbatch` 동일)가 실제로 채점하는 것은 게이트 #4의 p95가 아니라 **`mean`-ITL**이고, 이 하네스가 돈 운영점(정본 SLO 3s/60ms)에서 그 다리가 제거하는 양은 **0.00–1.21 pp**뿐이라 이 하네스의 goodput은 **TTFT 통과율과 경험적으로 구분 불가**하다 ⇒ "이 행의 순위가 ITL 다리 때문에 갈렸다"는 주장은 **이 하네스 채점으로 지지되지 않는다**. ★★**그러나 HE0(이 행의 순위) 자체는 흔들리지 않는다** — 세 갈래로 확인됨: (i) 정본이 **이미 p95로 재채점**했고(§1-13 각주, 2026-08-05 "F — 허가") 그 술어에서 ITL 다리는 **지배적 판별항**(순위 보존·강화) (ii) **§1-17(위, tight SLO 10σ)은 rate 8에서** 측정(attainment 40–75% = 바닥 regime 아님, rate 12 아님) (iii) rate 12×chat 300/50(NSL-1이 재등록하려던 조합)은 **정본이 명시 기각**한 조합(`interactive_slo_retune_plan.md §8`). ⇒ 같은 진단(goodput 술어가 항등에 가까워지는 것)의 **세 번째 재발** — 앞선 두 번은 위 "goodput ≡ throughput 항등"(이 행 위쪽 §1-1 본문)과 §5-4 인근 "joint 0/192 완전분리 — 오라클 미정의". 권고: 결과표에 "이 운영점에서 어느 다리가 구속하는가"를 필수 병기하고 p95 다리에도 임계 사다리(PS 내부 게이트 #12)를 요구. §3 항목89 참조(요청-내부 ITL p95 자체의 metric cliff, 58–60ms). ★★**2026-10-02 범위축소(doc-steward, 사용자 승인 — claims-auditor 논리감사 `MIXED` + 결과감사 `MIXED` 반영) 이 행의 서술은 다음으로 좁힌다**: A100·Zamba2-2.7B·ShareGPT 200-prompt rate 3↔12 trace(`--max-running-requests 48`, chunked prefill off, cudagraph ON)에서, 분할 인덱스만 움직이는 반응형 컨트롤러 3종(slo, bind, bind+GATE)은 이 trace의 best static(d44)을 넘지 못했다. 최선인 bind+GATE는 d24/d34에 머물렀고(d44 방문 0회) 그 static 대역 안의 값을 냈다. 이 trace는 LO goodput이 도착률로 절단돼 동적 이득이 구조적으로 거의 없으므로, **이 결과는 컨트롤러의 위치선정(positioning)에 관한 증거이지 동적 SM 공급의 천장에 관한 증거가 아니다.** 시험 안 된 것: cap 비구속 운영점, 요청 재정렬·decode 지연, 진행도 제어, 예측형 컨트롤러, Transformer 모델, 다른 trace. **효과크기(2026-10-02 결과감사로 정정)**: 효과크기는 집계 규약 의존 — COMBINED legacy **−2.7%**는 도착률에 묶인 LO phase(arm 간 −0.1%)의 희석값이고, 처치가 작용하는 HI phase에서 cliff 밖 술어로는 **−6.8~−6.9%**(unpaired 95% CI 약 [−8,−5.5]%)다. **"3% 게이트 미만이라 headline 자격 없다"는 해석으로서 REFUTED — 쓰지 않는다.** 정본 술어(ITL p95 60ms) 효과 −19.9%(COMBINED)·−49.8%(HI)는 **ITL p95 55–62ms 절벽의 증폭**이다(같은 런을 65ms로 재채점하면 −2.8%/−6.9%, 재스코어 민감도 진단·정책주장 아님, 게이트 8) — 이 cliff 증폭은 **CONFIRMED**. **부호(동적<best-static)는 CONFIRMED(scoped)** — n=4 vs 9 unpaired, arm×노드×날짜 교락 잔존. 근거 `AUDIT_LOGIC_VERDICT_2026-10-01.md` D-1·`AUDIT_RESULT_VERDICT_2026-10-02.md` 항목1–3, `SYNTHESIS_2026-10-01.md` §2-1/§2-2. 미확정 3건(C-1 자리분해·C-4 cap 구속 시간비·856964 귀속)은 보류, E-1(cap 48 vs 192 대조, GPU) 전까지 이 범위를 정본으로 한다. ★★**범위 재진술 追記(2026-10-27, promote 6차, 사용자 결정 39 + 감사 `anchor_audit/VERDICT_lockstep_diag_claims_r1_2026-10-27.md` P2 · `VERDICT_change_trace_validity_r1_2026-10-27.md`; 부호·등급·본문 불변, 새 판정 0)**: "HE0·decode-heavy static 권고는 KISTI A100 · Zamba2-2.7B · triton · 변화 trace 범위의 결론이며 VESSL·Nano로의 전이는 미검증이다." "HE0는 KISTI A100·Zamba2-2.7B·cudagraph-ON에서, ShareGPT rate 3↔12 교대(구간당 200요청, 도착 약 67 s/17 s, 구간 사이 drain, 3라운드)와 같은 계열의 mix-스윙 trace로 관측한 *달성된* reactive 동적 제어 계열의 결과다. 분–시간 척도의 실 trace, 중간 rate·혼합, 다른 기판·모델로의 일반화는 측정되지 않았고, HE0 run에는 phase 계측이 없어 lockstep 정지의 기여는 판단할 수 없다." 금지 문장 목록은 두 판정서 링크(정지 귀속 "HE0는 lockstep의 산물"·"VESSL·Nano에서 HE0 뒤집힘/유지"·공개 trace 통계 수치 인용 포함). |
| 8 | ★**(2026-08-22 갱신) switch overhead는 병목이 아님 — 이제 device-level 상한이 있다**(`s ≤ 0.04 ms/전환`, `d ≤ 0.07 ms/경계`). ★단 **agnostic `adjust_stream_groups` 경로 · 2모델 · 이 config 한정**이며 **컨트롤러 구동 전환 경로는 미측정** | ★**근거 교체(claims-auditor C7 지정)**: 구 근거(switch 2회 rep 대조 · slo(5sw)<bind(21sw))는 **폐기 벤치**(stationary ShareGPT r8, 방법론 게이트 #2로 폐기)의 산물이라 걷어냄 — 신 근거는 agnostic 20 아티팩트 재분석 문장 1(채널은 이미 있었다) · 문장 3(가법 상한 `s≤0.04 ms/전환`·`d≤0.07 ms/경계`, §1-15 각주) · 문장 4(진짜 기전은 prefill 생애주기 경계) — §1 신규 행 34 참조. 손실은 여전히 (A)overhead 아니라 **(B)positioning**(§1-17) |
| 9 | **§B의 +18%는 confound** | no-cudagraph(비운영점) + vs d44(최적 아닌 static) — best-static 대비가 아니었음 |
| 10 | ★**feasibility 게이트 = 동적 제어가 아니라 "undershooting auto-tuner"** (2026-07-17 규명) | **구조**: 로그상 `2→3`(d24→d34) ~~1회 decode-ward 이동 후 prefill-ward 복귀를 113회 전부 거부~~(`bs=47 ≥ 0.85×48` 상시 참) ⇒ ~~d34에 영구 고정 = one-way ratchet~~ — ★**인용 금지(2026-10-02, 아래 반증 참조)**. **수치**: bind+GATE **3.132 (n=9)** ~~≈ d34-static 3.171 − 0.039(정착 비용)~~ — ★**인용 금지**. ★**그런데 틀린 static으로 수렴** — 최적은 **d44(3.220)**. 정지 규칙(decode가 더는 급하지 않음: tpot<51ms)이 **최적점 못 미쳐 발동해 ratchet이 조기 정지**(이 결론은 불변). ★★★**반증(2026-10-02, claims-auditor FOLLOWUP 결과 감사 `AUDIT_FOLLOWUP_VERDICT_2026-10-02.md` §1·§5 D-8)**: 원시 SLO-BIND/FEAS 줄 전수 재확인 결과 위 취소선 두 문장은 **인용 금지**다 — "113회 전부 거부"는 어느 런에서도 재현되지 않는다(런별 거부 58–299회로 분산), "d34 영구 고정"은 9런 중 2런뿐이고 나머지는 3런 d24 고정(prefill-ward 제안 58–62회 거부)·4런 d24↔d34 왕복(복귀는 전부 저부하 tpot 8.5–8.6ms 순간)이다. "bind+GATE ≈ d34-static − 0.039(정착 비용)"도 인용 금지(동거 시간 주 성분은 d24, w24 0.30–1.00·7/9런 ≥0.52; 정착 비용 증거 없음). **정정된 구조 서술(인용 가능)**: "bind+GATE 9런(로그 SLO-BIND/FEAS 전수): 3런(856930·856941·857112)은 전환 0회로 d24에 머물렀고 prefill-ward(d24→d16) 제안 58–62회가 거부됐다. 2런(856942·857052)은 d24→d34 1회 후 d34에 머물렀다. 4런(855250·855254·857051·857111)은 d24↔d34를 2–5회 오갔고, d34→d24 복귀는 전부 저부하 순간(tpot 8.5–8.6ms)에 일어났다. 9런 모두 d44(idx4)를 방문하지 않았다." 체류 가중 혼합 서술은 "(재구성 기반, 노드 교락) 성능은 d24/d34 static의 체류 가중 혼합과 1 pooled SD 안에서 정합했다(PLAUSIBLE)" 형태로만 쓴다 — C-1 자리분해는 "앉은 자리만으로 설명"을 **PLAUSIBLE(조건부)**(귀무 채택형, 허용 폭이 사후 제외 집합에 따라 0.058–0.143 req/s[2.5배]로 변동, 노드 효과 비식별)로, "고유 페널티(R<−2SD) 미검출"을 **CONFIRMED(scoped)**로 판정했으나 "고유 페널티 ~1% 초과 배제"라는 검출력 주장은 **REFUTED**다(0-전환 3런[gpu38] vs d24 대조가 FOLLOWUP 자기 제외 규칙 아래서 부호 반전, +1.0%→−0.73%). **d44가 최적이고 ratchet이 미달 static에 조기 정지한다는 결론(부호)은 불변.** 상세 `workspace/engine-port/results/he0_contamination_2026-10-01/AUDIT_FOLLOWUP_VERDICT_2026-10-02.md` §1·§5 |
| 11 | ★**게이트의 가치 = 성능이 아니라 견고성 (트랩 방지)** | **유효 벤치(d44 ±0.013 = 노이즈 없음이 증명된 벤치)에서**: no-gate **2.934±0.306, 1/4 붕괴(2.405, sw=10)** vs gate **3.132±0.019 (n=9), 0/9 붕괴, 분산 16× 타이트**(이 네 수치 자체는 측정값, 불변). ~~⇒ 그 붕괴는 시스템 노이즈가 아니라 컨트롤러 탓(§2-1 부분 복권)~~ — ★**인용 금지(2026-10-02, 아래 반증 참조)**. 단 게이트는 동적을 안전하게 만든다는 서술은 ⚠**아래 참조(이 데이터로 시험 안 됨)**. ★★★**반증(2026-10-02, claims-auditor FOLLOWUP 결과 감사 `AUDIT_FOLLOWUP_VERDICT_2026-10-02.md` §3·§5 §1-11)**: job 856964의 no-gate 붕괴(COMBINED legacy 2.405)는 "컨트롤러 전환이 촉발했다"는 귀속이 **REFUTED**다 — 정지 6회 중 전환이 앞선 경우는 0회이고(첫 전환 17:27:15 이전에 정지 3회 발생), 정지 시점 컨트롤러는 전부 anchor d24에 있었다. "클라이언트/계측 아티팩트"(`SYNTHESIS_2026-10-01.md` §2-4)로 기운 서술도 **인용 금지**다 — 서버 Decode 줄이 6회 전부 끊겼고 HTTP 수신도 같은 길이로 밀려 스케줄러·HTTP 두 프로세스가 함께 멈췄다(클라이언트 송신 계단 ≤1ms, 정상). **정정된 귀속(인용 가능, 판정서 §5 §1-11 문장)**: "no-gate 4런 중 856964의 붕괴는 컨트롤러 전환보다 먼저 일어난 서버 정지(스케줄러와 HTTP 로그가 함께 무음, 6회 28.5s; 같은 날 같은 노드의 static d34 런 856917에서도 같은 부류 2회)가 촉발했다. 정지 시점에 컨트롤러는 anchor d24에 있었다. 정지 이후의 초과 실패는 정지 길이만큼 TTFT를 민 backlog로 설명된다(n=1, 재구성 기반). 이 런을 빼면 no-gate는 3.111±0.009(n=3), gate는 3.132±0.020(n=9)이다. 이 캠페인은 게이트의 견고성 효과를 시험하지 못했다(gate 런은 서버 정지를 겪지 않았다)." ★추가(반사실 분석, 같은 판정서 §3): 정지 후 초과 실패 78건 중 peer 3런 같은 슬롯 기준 반사실로 **~76건이 순수 backlog로 설명**된다 — FOLLOWUP 자신의 "59%만 귀속·41%는 분리불가" 서술보다 **더 강하게 귀속이 성립**한다("컨트롤러 증폭"은 `NOT-YET-SUPPORTED`, 설명에 불필요). 단 "클라이언트측 정지는 goodput을 거의 안 바꾼다"는 FOLLOWUP의 일반화는 **REFUTED**다(859006·859025 반례, TTFT·legacy가 크게 움직임). **인용 금지 목록**: "그 붕괴는 시스템 노이즈가 아니라 컨트롤러 탓" · "게이트 = 견고성(0/9 대 1/4)"(해석으로서 **NOT-YET-SUPPORTED** — gate 9런이 이런 서버 정지를 한 번도 겪지 않았다; 위 0.306/0.019·1/4/0/9 수치 자체는 측정값으로 맞되 이를 "게이트가 안전하게 만들었다"로 읽지 않는다) · "16배 타이트"(해석으로서) · "클라이언트 정지 아티팩트"(SYNTHESIS §2-4) · "호스트 수준 원인"(가설, 미확정). **게이트를 굳이 쓴다면**: 수동 튜닝 없이 안전한 static을 자동으로 찾는 auto-tuner로서만 값어치(최적엔 미달, d44 자체엔 9런 중 0회 도달). "게이트가 트랩을 막아 견고성을 준다"는 명제는 이 데이터로 시험되지 않았다. 상세 `workspace/engine-port/results/he0_contamination_2026-10-01/AUDIT_FOLLOWUP_VERDICT_2026-10-02.md` §3·§5 |
| 12 | ★**컨트롤러 CPU 오버헤드 = 死 (직접 계측)** | `SLO-CTLCOST`(v7 이벤트루프 활성 경로 계측): **mean 32–36µs, max 267µs, 누적 ~34ms / ≥1000 call**. 최악의 단일 호출조차 **decode 한 step(ITL p50 ~30ms)의 0.9%**, 누적은 **wall clock의 0.014%**. ⇒ "컨트롤러가 도는 것만으로 이벤트 루프를 지연시킨다"는 가설 **명시적 반증**. 과거 "bind가 switch=0인데 static 미달"은 CPU 비용이 아니라 **§5-4 시스템 노이즈** 탓. ★**追記(2026-08-22, 전환 비용 재분석, §1 신규 행 34)**: 그 행의 +0.91/+0.45 ms는 컨트롤러 **결정** 비용이 아니라 스케줄러 **prefill 생애주기 호스트 작업**이다(위 32–36µs와는 **다른 항** — 혼동 금지) |

| 21 | ★★**Stage 0(long-ctx L−2 게이트, 2026-07-26) — ★★★2026-07-28 판정2/판정3 철회(C1 CONFIRMED), 판정1만 생존** | 3-arm coupled-운영점 스윕(M=pure Mamba2-2.7B 음성대조·H=Zamba2-2.7B hybrid·T=Qwen2.5-3B 양성대조, ctx{4k,8k,16k}, decode-SM{16,44,92}+108-ref, jobs 864230+864601, PIN_CHECK 전부 PASS). **판정1(CONFOUNDED, CONFIRMED, 생존)**: raw ITL(D16/D44/D92) 곡선은 decode-SM binding이 아니라 prefill 경합/entanglement 아티팩트 — 이는 prefill=108−D가 항상 공변하는 설계상 사실이라 D108 앵커의 유효성과 무관하게 참이다. 원 **판정2(NULL, CONFIRMED)**: 유일 de-confounded 대조 D16 vs D108 = 1.00±0.01, 3 arm×3 ctx 전부 ⇒ 운영점 decode는 16→108 SM에 무감각. 원 **판정3**: long-ctx 충돌 가설 붕괴, HE0/벡터1이 ctx-무관으로 강화. ★★★**반증(2026-07-28, claims-auditor 사전등록 게이트 집행, C1 CONFIRMED)** — 판정2·판정3 철회: "D108(무경합 앵커)"은 **실제로는 decode 16 SM**이었다. 3중 독립 증거: (i) 코드 기전 — `manual_divisions=[92,16,0]`의 세 번째 값 0이 legacy auto-path threshold로 읽혀 `decode_bs>=0`이 항상 참 → 항상 stream_idx 1=(92,16) 선택(`src/multiplex/multiplexing_mixin.py:725-742`); (ii) realized telemetry 재집계 — decode-active 샘플의 79–96%가 (92,16)(9/9 셀); (iii) telemetry와 독립인 클라이언트 서명 — D108/D16=0.992–1.001(9/9 셀)인데 D92는 3.4–3.6× 빠름(108이 92보다 느릴 수 없음). ⇒ "D16 vs D108=1.00±0.01"은 **동일 조건 반복측정**. ★**"3중 삼각검증" 표현도 철회** — 무경합 앵커는 고장, 음성 대조 M의 전제("decode O(1) recurrent라 SM-bound 불가")도 틀렸음이 확인됨(context 길이의 O(1)이지 SM 수의 O(1)이 아니었다 — `../PROJECT_STATUS.md` "8B decode-SM 민감도" C2 참조), de-batch 논거는 미감사 — 1/3만 남는다. D16/D44/D92의 **pin 자체**는 realized 기준 유효함 유지. **HE0/HE2/§1-5/§1-7은 철회하지 않는다** — 대신 §5-6이 "게이트 미실행"으로 복원되고, 열린 긴장 2건(HE2 vs C2, r0c 부분 복권)이 `../PROJECT_STATUS.md`에 기록된다. ★scope 한정(필수, 판정1엔 여전히 적용): {M/H/T 2.7–3B, triton, cudagraph-ON green-context pdmux, ctx≤16k, coupled 하네스, one-shot 32-conc burst}. 상세 [`stage0_verdict_2026-07-26.md`](stage0_verdict_2026-07-26.md)(원 판정, 위 항목들로 철회됨), `../workspace/engine-port/results/s0_deconfound/PARTITION_RESIDENCY_STAGE0.md`(C1 근거) |

| 22 | **green-context 분할은 decode가 비면 무분할로 auto-revert한다 — 관측 사실, 성능 판정 아님(2026-07-29)** | 코드: `multiplexing_mixin.py:726,745-748`. 결과적으로 **셀 라벨 `[P,D]`는 목표(target)이지 실현(realized) 배분이 아니다**. 실측(`results/s8_frontier/` job 866066, T8, 시간가중 직접 집계): 목표 `[92,16]`(=d16) 셀은 prefill-active 시간의 **85%만** target `(92,16)`에서 돌고 **15%는 무분할 `(108,0)`**에서 돌았다(2.030s 중 0.311s); 목표 `[16,92]`(=d92) 셀은 **100%** target에서 돌았다(47.144s 중 47.091s, 무분할 0.053s=0%). 이 비대칭은 **prefill이 빠른 셀일수록 크다**(같은 뿌리에서 셀별 동시성도 갈린다: 시간가중 `concurrent_time_frac` d16 ~1.3% / d44 4.9% / d92 25–40%, prefill에 SM을 많이 줄수록 prefill이 빨리 끝나 decode와 덜 겹친다). ⇒ **파티션 스윕 결과는 목표 배분이 아니라 실현 배분의 시간가중 분포와 함께 보고해야 한다**(§3-11의 활성률 게이트와 결합). Stage 0(§1-21)의 D108 앵커 실패와 **같은 구조**(라벨 vs 실현)이나 **원인은 다르다** — 그건 legacy auto-path의 threshold 오독이라는 설정 버그, 이건 **정책이 설계대로 동작한 결과**(decode-empty 시 무분할 fallback은 의도된 경로) ★정정 각주(2026-10-27 promote, 코드 `multiplexing_mixin.py` `adjust_stream_groups` + 비용 항 PREREG rev3.4 §1-2 A-2): `(108,0)`은 (P, D) 순서로 **prefill 108 SM·decode 0**(무분할, prefill이 전 SM)이다. 이 fallback은 decode batch가 비면 sticky 분할(`PDMUX_STICKY_PARTITION`) ON이어도 발화한다(sticky가 분할을 유지하는 것은 decode busy일 때뿐). 그래서 prefill SM 축(P=108−D)은 decode 동거 없이는 잴 수 없고 T2는 P=108만, P 축은 T2′(bs=1 decode 동거)로 잰다. 관측 사실, 성능 판정 아님 |

| 23 | ★★**(2026-08-02, 코드 사실) `--max-running-requests`는 arm 계열마다 다른 손잡이이고, `kv_mamba_occupancy=1.0`은 항등식이다 — 성능 판정 아님** | 코드: `sglang/srt/model_executor/model_runner_kv_cache_mixin.py:223-229`. `disable_radix_cache ∧ max_running_requests is not None`이면 **`max_mamba_cache_size = max_running_requests`**(앞 분기 `:218-222`는 `--max-mamba-cache-size` 명시 시, 뒤 `else`는 가용 메모리 ratio 기반 — 이 분기는 s8/E1 계열에서 한 번도 타지 않았다). E1/s8 캠페인이 정확히 그 조건이므로 **SSM 포함 arm(M8/Ha8/Hs8)에서 cap은 admission + mamba state pool 크기를 동시에** 움직이고, **T8(순수 Transformer)에서는 admission만** 움직인다. ⇒ (i) **T8에서 잰 cap 효과는 hybrid로 이전 불가**, (ii) cap을 실험 파라미터로 쓰려면 `--max-mamba-cache-size`를 명시 고정해 두 축을 분리해야 한다. ★**정정(2026-08-02, M5 재설계)**: 그 고정은 **전 arm 공통 절대상수가 아니라 `= cap` 규칙**이어야 한다 — slot당 SSM state 비용이 arm마다 달라(M8 0.255 / Ha8 0.141 / Hs8 0.096 GB) 공통 절대상수는 arm마다 다른 메모리 분할을 강제하는 **새 cross-arm 교락**이 된다(특히 Ha8의 attention KV pool은 이미 48×ctx의 52%만 잡혀 있어 mamba pool 증가분이 곧장 거기서 나온다). 명시 고정은 `:218` 분기를 타므로 항등식을 깨는 목적은 `= cap`으로도 완전히 달성된다. **따름정리**: pool 크기 = cap이므로 batch가 cap에 닿으면 `kv_mamba_occupancy`는 **정의상 1.0** — 이 값을 "hybrid는 메모리가 구속한다"의 근거로 쓸 수 없다(§3-14의 사례 2). §1-4 얽힘의 KV 갈래 등급은 **불변**: 이 regime(ctx 4k ShareGPT)에서 지지되는 것은 좁게 "attention KV(`kv_full_occupancy`)가 어느 arm에서도 구속 근처에 없었다"뿐이며 그 관측치 자체는 **claims-auditor 미통과(인용 금지)**다(`../PROJECT_STATUS.md` "확정된 결과" KV 항목·"방법론 게이트" #5) |
| 24 | ★★**(2026-08-02, M4 — GPU 0) 이 기판의 ITL 꼬리는 decode step time이 아니라 *monolithic prefill이 decode를 멈춘 시간*이 지배한다 — KISTI 이 루프에서 관측(구 "그리고 그건 구조적이다")** (★2026-10-29 범위 정정, 감사 r1 #10·r2 E3: 아래 본문 첫 ★) | 절대 토큰-방출 시각 재구성(arrival replay + TTFT + 누적 ITL) 결과, rate 2에서 stall probe **17개 중 16개**에서 어떤 요청이 **stall 전 구간 동안 prefill 중**이었고 그 요청은 거의 항상 그 probe의 **최장 프롬프트**(2469–2776 tok)였다. 크기는 고정 프롬프트에서 D에 **단조**(Ha8 seed1: d24 167.7 → d44 225.6 → d54 263.6 → **d92 865.6 ms**) — prefill SM = 108−D 가 줄기 때문. ⇒ **conjunctive goodput의 ITL 항은 decode-SM 레버와 반대 부호로 움직이는 항을 내장하고 있다.** ★**(2026-10-29 범위 정정, 감사 r1 #10) KISTI·Zamba2-2.7B·triton의 이 루프에서 ITL 꼬리는 최장 프롬프트 prefill과 시간상 겹치는 정지가 지배했고 크기는 D에 단조였다. 정지 기전은 미확정이며 VESSL·Nano에서는 관측되지 않았다. "구조적·고칠 수 없다"는 PD-mux와 chunked prefill의 비양립(엔진 사실)에 한정하며 span 페이싱·발행 깊이(E1/E2)·decode 우선 발사 수리를 배제하지 않는다. 아래 "고칠 수 없다"는 이 범위로 읽는다(원문 보존, 따름정리 A_all/A_free 병기는 유효):** ★**고칠 수 없다**: `server_args.py:6130`이 `enable_pdmux`일 때 `chunked_prefill_size == -1`을 **하드 assert**한다("PD-Multiplexing is not compatible with chunked prefill") ⇒ un-chunked prefill은 연구 대상 기판의 **전제**이지 설정 실수가 아니며, `venue_positioning.md` §0.1의 **(A) green-context 종속** 버킷에 속한다(DuetServe가 libsmctrl로 우회한 바로 그 비용 계열). **따름정리**: ITL 보고는 `A_all`(등록 SLO 항)과 `A_free`(≥1024 tok prefill 창과 겹치는 ITL 제외)를 **병기**한다. `A_free`는 d92에서는 여전히 오염(prefill 16 SM이라 짧은 프롬프트도 막음)이라 **d16–d54에서만 해석**한다. 사전등록 = `results/s8_frontier/DESIGN.md` §4.3.8(a). ⚠️2026-08-01 핸드오프의 기전 추측이 **옳았고** 2026-08-02 감사자의 REFUTED는 **틀린 검정**을 썼다 — prefill 중인 요청은 아직 decode를 안 하므로 자기 stall을 볼 수 없고, 그 요청의 max ITL이 작은 것은 가설과 모순이 아니다 |
| 25 | ★★★**(2026-08-03, claims-auditor + 독립 재현) decode 축은 라벨이 4–19%만 실현된다 — 그리고 기존 pin 게이트는 항등식이었다** | **(a) pin 게이트 = 항등식.** telemetry 120파일·prefill-active 스냅샷 **77,688개**에서 `prefill_sms ≠ target ⟺ decode_running_batch_size == 0`이 **양방향 위반 0건**(off-target∧decode-empty 50,328 / on-target∧decode-busy 27,360). `multiplex/multiplexing_mixin.py:773,792-794`가 decode batch가 비면 **설계대로** 무분할로 떨어뜨리므로(§1-22가 이미 '의도된 경로'로 기록), `e1_pin_check.py`의 시간가중 pin 게이트는 파티션 제어가 아니라 **'prefill in-flight 중 decode가 안 비어 있던 시간 몫'**을 잰다 ⇒ **방법론 게이트 #6 위반**(정확성을 강제하려고 만든 게이트가 저질렀다). 따름정리로 **조건부 pin = 27,360/27,360 = 1.000 정확** — **파티션은 질문이 성립하는 곳에서 완전 실현**(job 872077 재채점 64/64 PASS). **(b) 정작 게이트가 없던 축 = decode.** decode-active 시간 중 `decode_sms == D` 비율(872077, n=8/셀): T8 d16 **0.038**/d24 0.047/d44 0.082/d54 0.093, Ha8 d16 0.104/d24 0.110/d44 0.148/d54 0.187 ⇒ **셀 라벨의 decode 분할은 decode 작업시간의 4–19%만 실현되고 81–96%는 무분할 108 SM**. ⇒ (i) E1 격자는 **지속적 decode-SM 배분을 주지 않으므로** C2가 잰 물리량(prefill 16 고정·decode 연속 D)과 **다른 양**이다 — 긴장 A를 이 격자의 비(比)로 닫을 수 없다; (ii) 희석 계수가 **셀마다 다르다**(T8 0.038→0.093, Ha8 0.104→0.187) ⇒ `A_free(d16)/A_free(d54)`는 SM 수준과 **분할 engagement 비율을 동시에 움직인다 = 추정량 내부 교락**. **Stage 0 D108(라벨≠실현, §1-21)의 decode 축 판본**이며, §1-22가 요구한 실현분포 보고가 prefill 축에만 적용돼 있었다. 신규 게이트 `E1_COND_PIN`·`E1_DECODE_REALIZED`(`e1_pin_check.py`, 2026-08-03)로 코드화, 상세 `results/s8_frontier/DESIGN.md` §4.3.8(h). ★追記(2026-08-14, E-1a Tier 2 T2-4, claims-auditor 기각 — **재확인, 새 발견 아님**): decode 축의 대응 항등식(`decode_sms≠108 ⟺ split_prefill_batch is not None ⟺ prefill_active_batch_size>0`, `src/multiplex/multiplexing_mixin.py:881-923`이 분기 술어이고 `:209-219`가 이를 스스로 문서화)도 코드로 재확인됐다 — 위 (a)의 prefill 축 항등식과 표리(表裏) 관계일 뿐이며 정책 판정에 영향 없음 |

| 26 | ★★★**(2026-08-03, claims-auditor, 같은 날 §1-25 속행) `g`는 이 격자에서 은퇴한다 — 희석-보정 가설 REFUTED, NO VERDICT 사유가 "estimand 미식별"로 확장, `A_free` 자체가 결함, arm 비교에 미제거 교락** | **(A) 희석 attenuation 가설 REFUTED.** 메인 세션이 세운 모형("`E1_DECODE_REALIZED` 4–19% ⇒ `A_free(dD)=w_D·A(D)+(1−w_D)·A(108)` 혼합, 보정 시 Ha8 g≈1.62–1.70")을 3중으로 반증: (i) **control-arm reductio** — 같은 보정식을 T8에 적용하면 corrected g **21–29×**(C2의 2.36–2.91×를 10배 위반, 요구 ITL p95 352–360ms 대 실측 30.67ms); (ii) **de-engagement 직접 실험**(같은 셀 unsplit 분포에서 engagement를 낮춤) — `A_free` 변화 **1–11%뿐**, w=0에서도 g 거의 그대로(Ha8 1.173/T8 1.796); (iii) 핵심 가정 "`A(108)` 셀 무관"이 실측 위반 — Ha8 SPLIT-only 0.920[0.842,0.998](CI가 1 배제, 부호 반대), **T8 헤드라인은 UNSPLIT-only(decode SM 대비가 정의상 0인 부분집합)에서 그대로 재현**(1.795[1.589,2.001] ≈ ALL 1.837). 죽은 것은 보정이지 §1-25가 확립한 "engagement가 낮다"는 전제 자체가 아니다(세 계측기 교차확인으로 견고). **(B) 872077 NO VERDICT 사유 확장.** 코드 사실: `pdmux_context.py:initialize_stream_groups`가 `SM_COUNTS=[(108,0)]+divisions+[(0,108)]`를 하드코딩하고 `multiplexing_mixin.py:773,792-794`가 prefill 비-in-flight 시 무조건 `(0,108)`로 되돌린다 — 즉 이 기판에서 **"decode가 D SM에서 돌았다"⟺"prefill이 동시에 in-flight였다"는 같은 사건**이다. §1-24(ITL 꼬리=monolithic prefill, 크기가 108−D에 단조)와 결합하면 `g`는 사전에 **"decode-SM 탄력도 라벨을 단 prefill-SM 탄력도"**일 것이 예상되고, 실측이 그와 일치(UNSPLIT-only에서 T8 헤드라인 재현)한다 — **n으로 해결되지 않는 설계 결함**. `g = A_free(d16)/A_free(d54)`는 **이 격자 한정 은퇴**(sticky-partition 기판 수정 전 인용 금지), 블록 8→12–16 증설 재실행은 **선행 금지**. ⚠️"Ha8에 decode-SM 레버가 없다"는 CONFIRMED 아님 — 현 데이터는 그 질문에 답하지 못한다, 긴장 A(HE2 vs C2)는 전혀 닫히지 않았다. **(C) `A_free` 추정량 자체의 결함.** `e1_m3_control.sbatch:281-306`: `PREFILL_BLOCK_TOK=1024` 필터가 이 워크로드 요청의 4–5%만 걸러 prefill 작업의 **74–77%가 필터를 통과**(제거되는 ITL은 전체의 ~2%뿐) ⇒ §1-24가 확정한 monolithic-prefill stall이 **d16–d54까지 오염 범위 확장**(§1-24 원문의 "d92만 오염" 한정을 넓힘). 요청의 27.5–29.5%가 output≤25 토큰이라 내부 p95가 사실상 max ITL로 퇴화 — 평균의 선형 혼합 항등식이 극단 분위수에 성립하지 않음(비단조 응답으로 실증). `A_free`는 blocking-제거본이 아니라 대부분 monolithic-prefill stall로 이루어진 극단꼬리 통계다. **(D) arm 비교의 미제거 교락.** 공통 rate 2에서 T8 conc 12.8/decode batch 4.5/ITL p50 ~11ms 대 Ha8 conc 30.6/batch 15.8/~30ms — 양 arm 모두 off-cliff 평탄역(metric cliff 아님)이나 decode batch size가 memory/compute-bound 여부를 결정하는 공변량이라 arm과 완전 교락 ⇒ "attributable to the arm" 문구는 **현재 허용 안 됨**(통제는 realized concurrency/decode batch를 맞춘 rate여야 함); 이 교락은 관측 *방향*을 설명하지 않으므로(batch 큰 쪽이 오히려 무반응) 대안 설명이 아니라 **미제거 교락**으로만 기록. 부수: d16은 `sm_group_num:3`, d54는 4(guard row)로 셀마다 green context 수가 다르고 d54의 `decode_sms==44`는 telemetry에 미관측(guard row 미선택) — 행동 교락 아니나 셀 간 차이. `DESIGN.md` §4.3.8(h)의 "A re-run under RULE_BOUNDS would settle it"은 **이제 틀렸다** — sticky partition 구현 전 재실행은 같은 estimand-미식별 문제를 반복한다. 다음 gate: `PDMUX_STICKY_PARTITION` 구현(engine-porter, correctness gate) → sticky 격자 1회(872077 대조 8 block) → 사전등록 판별 예측(T8≈1.85·Ha8≈0.92 vs Ha8≈1.6, CI 비중첩) → `E1_DECODE_REALIZED≥0.90`이 sticky에서는 항등식이 아닌 **진짜 게이트**. 상세 `results/s8_frontier/DESIGN.md` §4.3.9. **부수(UNAUDITED, 인용 금지 — result-analyst 산출, claims-auditor 미통과)**: `m3_decode_empty.py` 분석이 §1-25의 희석이 decode-empty가 아니라 **prefill 부재**(decode-active 시간에 조건부라 decode-empty는 정의상 분자·분모에 안 들어감)로 나온다고 보고하며, 죽은 telemetry 필드 4개(`decode_ready_queue_depth`·`active_decode_sequences`·`decode_idle_ratio`/`prefill_idle_ratio`)를 코드 근거로 식별한다 — **claims-auditor 미통과이나 부하를 올려 engagement를 높이는 방향이 지지되지 않는다는 결론만은 감사자와 독립적으로 수렴해 그 좁은 항목만 AUDITED로 인용 가능**(rate를 올리면 prefill·decode가 비례해 늘고 split-eligible iteration 수는 셀 무관 194–214로 거의 일정) |
| 27 | ★★**(2026-08-03, 같은 날 2차 속행) `A_free` 대체 추정량으로 estimand 이관 완료[AUDITED, (3)만 예외] + `PDMUX_STICKY_PARTITION` 구현·correctness gate 통과[구현 사실, 성능 판정 아님]** | **(I) 조건부 per-token 추정량**(`m3_conditional.py`, §1-26의 `A_free` 결함을 대체). 단위 = 개별 ITL 구간 1개(요청별 집계 없음), 라벨 `split_frac(a,b)≥0.90`(SPLIT)/`≤0.10`(UNSPLIT)/사이는 양쪽에서 배제(AMBIGUOUS 0.3–1.4%), 통계량은 셀-블록별 **직접 분위수**(primary `p95(SPLIT)`, control `p95/p50(UNSPLIT)` — 두 셀 모두 108 SM이라 대비가 정의상 0). **[AUDITED]**: T8 d16 pooled per-token p95 **11.60**(`A_free`는 28.31, 2배 이상 바깥 꼬리 — 요청의 27.5–29.5%가 outlen≤25라 `A_free`가 사실상 max ITL로 퇴화, `A_free`는 요청 ~9.6개에 얹히는 반면 새 추정량은 셀-블록당 1,390–7,045 토큰). client↔telemetry 시계정렬은 `phase=="benchmark"` 필터 **금지**(그 마커는 warm-up 요청에 발화, 실제 probe 시작이 아님); `ALIGN_R_MIN=0.95` 미달은 flag-only(조용히 배제 금지) — 배제하면 오히려 대비가 커짐(LOO 실측, T8 1.688→1.822). **[UNAUDITED — 감사자가 이번 턴에 새로 생산해 자기 산출을 자기가 감사한 형태, 별도 확증 전 인용 금지]**: `PREFILL_BLOCK_TOK` 스윕(1024→512→256→0)에 **무릎이 없고** 임계 0에서 d16-vs-d54 대비가 두 arm 모두 소멸(0.986/1.005) — 임계는 자유 모수가 아니라 답을 정하는 손잡이. 권고: **`A_free` 은퇴**, `A_all` 유지 병기, **primary 라벨 = realized partition**(`decode_sms==D`, persisted state variable이라 견고); secondary(prefill overlap) 라벨은 872077이 `PDMUX_TRACE_FORCE_PREFILL=0`이라 **계측 결손**(SPLIT 라벨 토큰 중 "overlap-free"로 나오는 비율 Ha8 66.3/38.8%·T8 76.1/27.1% — 물리적으로 불가능해야 할 값, 곧 계측 과소표집의 증거). **(II) `PDMUX_STICKY_PARTITION`**(`multiplexing_mixin.py` +151/−17): decode-busy 시 무분할 fallback을 우회(`if not running_batch.is_empty() and (split_prefill_batch or sticky_partition_enabled)`), **decode-empty 시엔 의도적으로 index 0 release**(hold 아님 — 보호할 decode 작업이 없고 `E1_DECODE_REALIZED`가 decode-active 가중이라 가중치 0). OFF는 short-circuit으로 **패치 전과 byte-identical**(독립 재구현 pre-patch selector와 전 격자 동등성 테스트로 확인). cudagraph 보존(스트림별 캡처 유지, eager fallback 없음). `PDMUX_LA_COORD`/`PDMUX_SLO_SCHED`/`PDMUX_FIXED_DECODE_SM_FILE`/비-`fixed` `PDMUX_R2_POLICY`와의 조합은 init `RuntimeError`로 거부(반쪽 sticky 방지). **correctness gate 전부 PASS**: CPU 회귀(40 tests, sync manifest SHA-256 일치) + sticky 단위 테스트 12건 + **GPU smoke(job 872800, Ha8 d16)**: 고정 프롬프트 6개 greedy 출력이 OFF/ON **byte-identical**. **realized 관측(게이트 아님, n=1)**: sticky OFF `E1_DECODE_REALIZED=0.0839`(기존 동작 재현) vs **ON=1.0000**(사전등록 ≥0.90 초과, 튜닝한 것 없음) — decode-busy 스냅샷이 ON에서 `(idx1,92,16)` 139/139, OFF에서 무분할 진입 146회. **구현 완료 ≠ 성능 주장 성립** — throughput/latency/goodput/`g` 그 무엇도 주장되지 않는다. **(III) sticky 런 사전등록**: 872077 소급 재분석은 **DIAGNOSTIC 전용**(re-score 금지, 설계 판정의 근거로만), primary 통계량 1개(`p95(SPLIT)` 비) 선언, 게이트 4종(`ALIGN_R_MIN`·`E1_DECODE_REALIZED≥0.90`·`AMBIG_FRAC` 상한·`MIN_N_SPLIT` 하한), **★`G_LEVER`/`G_FLAT`는 미결정으로 기록**(기존 1.5/1.15는 `A_free` 스케일이라 그대로 이전 불가 — C2 측정범위(2.36–2.91×)에 묶는 안이 논거는 있으나 E1은 D 범위가 좁고 상보적(P+D=108)이라 그대로 못 씀, sticky 런 제출 전 별도 사전등록 필요), sticky 후 primary 모집단이 `SPLIT ∧ BLOCK-FREE`로 이동함을 미리 등록, trace-force ON 재허용 여부는 **열린 설계 쟁점**으로 미결정 기록. 판별 예측(§4.3.9 승계) 불변: prefill 주도면 T8≈1.85·Ha8≈0.92, 희석 가설이 옳았다면 Ha8≈1.6(CI 비중첩, 8 block으로 구분 가능). 상세 `results/s8_frontier/DESIGN.md` §4.3.10–4.3.12 |

| 28 | ★★★**(2026-08-03, 같은 날 3차 속행, claims-auditor) C2 → `G_LEVER` 앵커 경로 = 폐기, `G_LEVER`/`G_FLAT`는 §4.3.12(d)대로 UNDETERMINED 유지** | `c2_anchor.py`(신규, 미추적)로 시도한 5개 주장을 감사 — **주장 1(realized 검증)만 CONFIRMED, 2–5 전부 REFUTED/NOT-YET-SUPPORTED**. **★§0 결정적 발견(신규, 최상위 열린 항목)**: 같은 arm·같은 서버 플래그(`s8_sweep.sbatch:141-146` vs `e1_m3_control.sbatch:212-218`)·매칭 batch에서 "decode 16 SM" per-token ITL p50이 **2.6× 다르다**(C2 865493 SPLIT bin5 **28.79ms** ≈ `FINDINGS_8B` §2 28.48ms, vs **872077(E1 격자) d16 11.09ms**) ⇒ 둘 중 하나가 거짓: (i) 872077의 `decode_sms==16`이 실제 16-SM 하드웨어 실행이 아니다(`DESIGN.md` §4.3.11이 명시적으로 미검증으로 남긴 잔여층 — green context 생성이 하드웨어 SM 부여를 보장하는지 재프로브 안 함), 또는 (ii) C2의 28–31ms가 decode-SM 비용이 아니라 그 셀 배치(`[16,16,76-idle]`+상시 keepalive prefill 동거)의 성질이다. **어느 쪽이든 C2 비를 E1 격자로 이식 불가** — confound #1의 실측 대 실측 재현. **872077 전체와 이번 세션 sticky 결과가 딛고 선 바닥**이므로 최우선 열린 항목으로 기록. **주장 1** — CONFIRMED이나 서술 2건 정정 필수: (a) "파티션 활성률 0.66–0.93"은 `realized_pin_check.py`의 **스냅샷 개수 가중**이지 시간가중 all-busy(**0.803–0.958**)가 아님(방법론 게이트 #4 위반, 이 감사 한 건에서 3회), (b) 108 SM 시간은 warmup이 아니라 **창 밖 drain 전용**(warmup도 @D≈1.000, 기전은 오히려 강해짐). **구조적 함의(신규)**: in-window residency와 UNSPLIT 표본은 구성상 여집합 ⇒ `E1_DECODE_REALIZED≥0.90`을 통과하는 런엔 **음성대조가 정의상 존재할 수 없다**(865493 UNSPLIT n=0, sticky ON smoke D108 0초) — §4.3.12(e)(i) 확장 필요. **주장 2**(primary p95→p50) — 관측 CONFIRMED·기전 REFUTED(오염원은 monolithic prefill이 아니라 **파티션 전환 인접 구간**, 사건의 83–87%가 전환 0.5s 이내)·**처방 REFUTED 3중**(①같은 배제를 SPLIT에 적용해도 ≤2%만 이동 ②오염 기전이 sticky ON서 소멸 ③872077 실측 `T8 sp_p50=0.996[0.990,1.002]`로 p50 전환 시 양성대조조차 1.00이 돼 어떤 `G_LEVER>1`도 발화 불가=**캠페인을 구조적 NO VERDICT로 확정**하는 처방, 게다가 같은 p95 음성대조가 872077에서 반대 방향으로 깨짐) ⇒ **primary=`p95(SPLIT)` 유지, p50은 secondary, 전환-근접은 진단**. **주장 3**(편향=하한) NOT-YET-SUPPORTED(가산/곱셈 미식별 + 증거가 항을 0으로 만듦 — C2 분할 셀 전부 1410MHz 고정, 클럭 하락은 무분할 np뿐이라 **E1/sticky가 낼 throttling 비용을 C2는 안 냄**=반대 방향 경고). **주장 4**(`G_LEVER=1.41`) REFUTED(끝점 선택만으로 [1.41,2.40] 전 구간 도달 가능, 2.02는 게이트-FAIL job 4셀 포함, 1.41이 872077 T8 CI 하한 1.227을 가로지름). **주장 5**(`G_FLAT=1.25`) 방법 PLAUSIBLE·숫자 REFUTED(LOO 8개 실측 t95 반폭 0.303⇒1.30인데 Ha8 점추정 1.340>1.30로 자기 데이터서 뒤집힘, sticky가 사후 sd를 낮춰 사전-sticky 기반 임계는 관대해지는 방향=귀무 오수용 편향). `n_indep=1`(865493↔865533은 keepalive 설정이 달라 replicate 아님=**세 번째 pseudo-replication**). **regime 매칭 정정**: 872077의 12.8=concurrency, C2의 12.7=decode batch — 단위 맞추면 T8 2.8× 어긋나고 Ha8이 잘 맞음(앞선 서술과 정반대). **남은 경로(계획만, 미실행)**: `G_LEVER`는 (α)sticky 파일럿 T8 양성대조 효과크기 또는 (β)arm 간 대비 `g_T8/g_Ha8`(batch-매칭 rate 필요) — **둘 다 감사자 발안이라 독립 사전등록 필요**; `G_FLAT`는 사후-sticky sd 측정 후 TOST 동등성 마진(역시 독립 사전등록); 감사자 제안 게이트 S1(≈1 GPU-시간, T8 sticky ON d16+d54 C2복제 vs E1복제 2 block, 3갈래 판정) 미실행. 상세 `results/s8_frontier/DESIGN.md` §4.3.13 |
| 29 | ★★**(2026-08-03, 같은 날 3차 속행) D=54 앵커 측정 취소(jobs 872920/872921) — keepalive 재현성 결함[코드/로그로 직접 검증, 미감사] + C2 high-residency=워크로드 장치 산물[독립 수렴, AUDITED]** | 기록 `results/s8_scaleup/NOTES_D54_ANCHOR_2026-08-03.md`(미추적 신규) + 하네스 4파일(미추적, `s8_sweep_d54.sbatch`·`pdmux_p16_d54.yml`·`d54_block_ratio.py`·`runtime_source_manifest_d54.sha256`) — **취소됐으나 설계(d16+d54 동일 캠페인, 4 block, 셀 순서 block 패리티 교대)는 재사용 가능**. **B-1[미감사, 코드·로그로 직접 검증]**: `s8_keepalive_prompt_224.txt`가 **1794 토큰**(★2026-08-16 정정, 구 1793 — 표기만 정정, §3 항목50 addendum3 참조)인데 `CTXCAP=1792` ⇒ 모든 keepalive가 HTTP 400. **865493은 byte-identical한 같은 파일로 `keepalive_errors=0`**이었고 두 srv.log 모두 `CTXCAP=1792` 동일 출력 ⇒ **2026-07-27 이후 엔진 트리 churn으로 context-length 거부가 엄격해졌거나 off-by-one이 이동**(원인 미규명, 자명한 수정 `KEEPA_REPS≤223` 미적용) — **s8_scaleup 캠페인 전체의 재현 불가 요인**이므로 인용 시 경고 필수. 결과: co-residency ~90–100%→**31–34%** 붕괴, 측정된 전 셀 `REALIZED_PIN` FAIL(T8 blk1 d16 0.316/d54 0.628, Hs8 d16 0.342/d54 0.577). **B-2[AUDITED — 독립 수렴]**: sticky OFF는 prefill in-flight일 때만 목표 분할을 유지(`_init_sticky_partition` docstring, `multiplexing_mixin.py:206-231`) ⇒ **C2의 높은 residency는 decode 파티션 제어가 아니라 keepalive 포화라는 워크로드 장치의 산물**. 세 경로 독립 도달: (A) 코드 읽기 (B) keepalive 사망 시 실측 붕괴(위 B-1) (C) 이번 run block-1 telemetry 교차표(`prefill_active>0` @D=**0.975–0.996**, @108=**0.000**, 4파일 — §1-28의 감사자 0.943–0.996/0.0000과 같은 모양이나 **다른 대조**(워크로드 장치 실패 전후)로 도달). ⇒ §1-26(B) estimand 미식별이 **C2에도 그대로 상속**됨 — C2 앵커가 죽는 **세 번째 이유**(§0 축 불일치·estimand 미식별 상속에 이어). 한계: 이 캠페인은 **np(무분할) 셀을 안 돌려** §1-28 주장3의 "np만 1290MHz 하락" 관측을 확증 못 함(분할 셀은 1396–1410MHz 평평, 일관은 하나 독립 확인은 아님). 상세 `results/s8_frontier/DESIGN.md` §4.3.14 |
| 30 | ★★★**(2026-08-03, 같은 날 4차 속행) §1-28 §0의 이분법이 유지 불가 — 세 번째 후보가 실측으로 문서화됨, 오프라인 분리 불가, GPU(S2) 대기 — 성능 판정 0건** | §0은 (i) 872077의 `decode_sms==16`이 실제 16-SM 실행이 아니다 / (ii) C2의 28–31ms가 셀 배치 성질이다 중 하나가 거짓이라고 적었다. claims-auditor가 `FINDINGS_S0_AXIS_2026-08-03.md`를 감사하며(자기감사, 방법론 교훈 12) 이 이분법이 "E1의 `split_frac≥0.90`이 D 파티션 실행 토큰을 올바로 분리한다"는 전제 위에 서 있으며, T8의 세 공유 셀 전부에서 그 전제가 깨진다는 재프레이밍을 냈다 — E1 SPLIT 모집단은 **이봉**이고, 윗봉이 C2 셀별 SPLIT p50과 **1–2% 일치**(d16 0.992/d24 0.991/d44 1.013), 아랫봉은 **같은 job의 UNSPLIT과 통계적으로 동일**(d16 비 1.011). **독립 재현(result-analyst, `S0R_REPLICATION_2026-08-03.md`)**: claims-auditor도 아니고 사전등록을 쓴 세션도 아닌 분석자가 감사된 `m3_conditional.py` 프리미티브만 재사용 선언하고 자체 C2 리더·mode estimator를 새로 작성, 생산자 자체(`label_probe` element-wise, `s0dc_client`의 자기 기록 20/20 정확)에 대조해 실행 — 행 1·3 **재현**(윗봉/C2 비 0.992–1.013 flat, 빠른봉/UNSPLIT 비 1.000–1.023), 행 2(슬로우-쉐어가 D에 단조 증가)는 **순서만 재현**(d24−d16 스텝이 block scatter 안에서 미해결, Δ=+2.37±3.52pp n=8, t=1.90<t_crit 2.365; 감사자가 인용한 수준값 8.95/13.60/23.62/29.38%는 사전등록이 고정한 모집단(`a_free_only=True`)이 아니라 `False` 모집단에서 나온 것 — **사전등록 자체의 내부 불일치**, 방향은 불변), **행 5(클럭 lag sweep)는 발화하지 않음**(최적 δ=+0.10s에서도 slow share d16 11.4%/d44 27.0%, 90% 문턱에 크게 못 미침; δ 절대값≥0.25s에선 UNSPLIT 배경(2.7–3.1%)으로 수렴 — 라벨이 순수 클럭 잡음은 아니되 0.05s 스케일에서 취약함을 동시에 보임). ★**행 4(음성대조)가 강한 형태를 죽였다 — 이 회차의 핵심 결과.** 같은 mode estimator를 **UNSPLIT(108 SM) 모집단**에 적용하면 T8 전 셀에서 동일한 슬로우 모드가 나타나고 그 위치가 셀을 정확히 따라간다(33.88→22.12→15.62→14.12ms, D=16→24→44→54; d54에서는 SPLIT·UNSPLIT 슬로우 모드가 수치까지 동일, 14.12=14.12). 사전등록 falsifier("~31ms 모드가 ~9% 점유")는 d16/d24/d44에서 문자 그대로는 발화 안 함(UNSPLIT share 2.71/3.28/4.84%, 5% 미만 — d54는 5.61%로 발화)이지만 **그 falsifier가 지키려던 실질은 확인된다**: d16의 슬로우 토큰 8,893개 중 **7,903개(88.9%)가 UNSPLIT 라벨**이고 SPLIT은 759개(8.5%)뿐이다. 농축(클래스 내 슬로우 비율/모집단 base rate)은 **SPLIT 2.33–3.24×, UNSPLIT 0.78–0.93×**(d16–d54 전 구간) — `split_frac≥0.90`은 슬로우 모드를 **격리**하는 게 아니라 **농축**시킨다. 순도(SPLIT 토큰의 ~93%가 빠른 모드)도 완전성(SPLIT이 그 job 슬로우 토큰의 8.5%만 포획)도 성립하지 않는다. ⇒ **세 번째 후보 (iii)**: 두 job은 같은 축이나 라벨이 순수하지도 완전하지도 않다 — **§0은 더 이상 이분이 아니라 3지선다이며, 오프라인으로 분리 불가**. 살아남는 두 읽기(셀 수준 현상 vs 클럭 오프셋 누출)는 S2(GPU, 별도 제출 중, 결과 없음)만이 인과적으로 분리 가능 — prefill-overlap 컬럼도 같은(어쩌면 shift된) 클럭에서 계산되므로 arbitrate 불가. **이 층은 §1-25가 이미 기록한 시간 층 희석(`E1_DECODE_REALIZED` 4–19%) 안쪽의 두 번째 층**이고, §1-21(target-vs-realized)·§1-26(B)(estimand 미식별)와 같은 계열이다. **철회 3건**(메인 세션이 같은 날 앞서 씀, `FINDINGS_S0_AXIS_2026-08-03.md` 배너와 동일): "§0 stands as written"(과잉 해석 — 보인 건 3개 인접 집계에서 p50≈11ms뿐), "aggregation-invariant"(정확한 문장은 "11.06ms 단일 모드가 지배적이라 집계 선택에 둔감" — mode dominance이지 estimand identification 아님), "11.09는 집계 단위 미기록"(**틀림** — 산출자는 `m3_conditional.report_conditional` 리포트 [3] `sp_p50=11.0905`, n=11,124, `a_free_only=True`, `m3_conditional.py:158-161,251-262,316-329`에 문서화됨; 없는 것은 그 stdout 저장분뿐 — "저장된 출력이 없다"와 "추정량이 미기록"은 다른 실패 모드다). **재사용 가치 있는 계측 결함 2건**: ★`c2_anchor.py` 표 [5] "UNCONDITIONED CELL SUMMARY"가 **M8 전체와 Ha8 d16을 조용히 누락**(`meta`가 `"t0_monotonic_s" in s` 분기 안에서만 채워지는데, `c2_anchor.py:181-187`, 표 [5]는 앵커가 필요 없음에도) — 865493 앵커 현황은 T8·Hs8=5셀 전부/Ha8=d16 없음/M8=전무이고, **Ha8 d16 rep은 실제로 돌았다**(`itl_ms_p50=112.84`, n=5,200) — "측정 부재"가 아니라 "텔레메트리 앵커 부재"; mode estimator의 60ms 상한은 **arm-이식 불가**(Ha8은 토큰의 0.16%만 창 안, 미해명 ~87ms 스파이크가 구조상 상한 위). **방법론 교훈(§3 신규, 아래 참조)**: 자기가 검증하려는 코드를 복사한 게이트는 항등식에 가깝다(S0 gate 1이 `label_probe`를 복사해 자기 자신과 대조, `wmean`은 무대조) · 여집합 클래스에 음성대조를 걸어라(행 4가 세 차례 놓친 것을 한 줄로 잡음, §3 항목 9와 뿌리는 같고 방향 반대). **증거 수준**: 강한 형태(레버=D-SM 실행 식별)는 **채택 불가**(음성대조 반증), 약한 형태(이봉·윗봉 일치·아랫봉=UNSPLIT·농축 2.33–3.24×)는 **재현됨(독립성 부분적 — 추정량은 감사자 제안, 사전등록은 메인 세션, 실행만 독립, 인용 시 이 스코프 문구 동반 필수)**. §0의 (i)/(ii)는 **여전히 미판정**. 게이트 S1(§4.3.13)은 "부분 실현" 분기가 없어 **현 상태로 실행 불가**(4번째 분기 필요). `G_LEVER`/`G_FLAT`는 §4.3.12(d)대로 **UNDETERMINED 유지**(이번 회차로도 미해소). 상세 `../PROJECT_STATUS.md` "8B decode-SM 프론티어" "2026-08-03(4차)" 소절, `results/s8_frontier/DESIGN.md` §4.3.15, 사전등록 `PREREG_S0_AXIS_2026-08-03.md`·`PREREG_S0R_MODE_2026-08-03.md`·`PREREG_S2_STICKY_ITL_2026-08-03.md`, 재현 판정 `S0R_REPLICATION_2026-08-03.md` |
| 31 | ★★★**(2026-08-05, claims-auditor CONFIRMED scoped) S2(job 873015) 독립 재현 — §1-28/§1-30 §0 최상위 열린 항목이 behavioural하게 종결, E1은 열리지 않음, 성능 판정 0건** | S2(sticky ON, T8 d16/d54, ShareGPT rate 2, n=8 블록, cudagraph ON, gpu37) pooled per-token ITL p50 = **28.92ms**(d16, t95[28.81,29.02])/**12.04ms**(d54, t95[11.96,12.12]) — 사전등록 `[28,34]ms` 안, `split_frac` 라벨 미사용으로 재현(`PREREG_S2_STICKY_ITL_2026-08-03.md` §4 row 1 발화). §0 이분법 종결: **(i)**(872077 `decode_sms==16`=실제 16-SM 실행 아님)은 **하드웨어 형태 REFUTED·라벨 형태 CONFIRMED**(872077 d16이 decode-busy 시간의 96.2%를 D108에서 보냄, 3.8%만 D16) — `decode_sms`는 `arbiter.sm_counts[stream_index]` 재진술(`dual_worker.py:608-623`)일 뿐 하드웨어 SM 부여 직접 프로브(S3)는 여전히 미실행. **(ii)**(C2 28–31ms=셀 배치 성질)은 **DISFAVOURED**(keepalive 없는 open-loop ShareGPT·decode batch 2.6배 작은 조건에서 C2의 0.93×=5.4% 빠르게 재현). 살아남는 답 **(iii)**: `split_frac≥0.90`이 D-파티션 클래스를 격리·완결 못함(sticky ON에선 이 문제 자체가 SPLIT≈전체 인구가 돼 무의미해짐, d16 100.000%/d54 99.969% SPLIT). `E1_DECODE_REALIZED`(시간가중) = **0.9990±0.0017**(d16)/**0.9994±0.0008**(d54), 16/16 cell-block ≥0.995(pre-patch 872077 = 0.038/0.093). **기전 독립 도출**: `runtime_snapshot`이 개수-서브샘플(`PDMUX_DUAL_WORKER_TRACE_EVERY=32`)이고 양 캠페인 모두 `PDMUX_TRACE_FORCE_PREFILL=0`이라, decode-busy 조건부 스냅샷 케이던스가 4 arm 전부 정확히 16 decode step(0.177–0.465s) — ITL 구간 하나가 스냅샷 1/16개를 걸침 ⇒ 872077 d16 SPLIT 모집단 기대 순도 ≈6%, S0-R mode 분해의 독립 경로 값 6.6–9%와 일치. **아티팩트 배제**: 배치 기여는 bin-matching 4.7%/within-run slope 2.7%/블록간 회귀 2.3–3.2% 세 추정 모두 소폭, 노드(gpu36→gpu37)·바이너리(`multiplexing_mixin.py` 1파일 차)·캠페인날짜 전역효과는 d54 companion ≤1.097×로 상한. ★**d54 companion은 사전등록 [13,16]ms 미달**(관측 12.03, CI 전체 13 미만) — `PREREG_S2` §5.3에 "primary 적중+companion 미스" 규칙 없음, 사후분석은 원인을 sticky 교란(부호 반대로 배제)이 아니라 [13,16] 구간 도출 자체의 cross-cell 외삽 오류로 귀속(C2 d44=14.68을 d54 대용 사용, C2 자체 곡선으로 직접 외삽하면 12.79로 이미 하한 미만) — **인용 시 필수 동반**. `DESIGN.md` §4.3.12(f) 판별 예측(T8≈1.85)도 관측 2.402로 빗나갔으나 **판별 arm(Ha8) 미제출**이라 **설계상 미판정**(모형 반증 아님). ★**이 런에는 결과(outcome) 게이트가 0개**: `AMBIG_FRAC`·`MIN_N_SPLIT`·`PREREG_S2` §3.1 일치검사(`p50(SPLIT)`≈`p50(all)`)는 `E1_DECODE_REALIZED≥0.90` 통과 시 SPLIT≈전체 인구가 되므로 sticky ON 하에서 항등식, `E1_DECODE_REALIZED`는 arm 간엔 비항등식이나 ON arm 안에서는 `stream_idx=_sticky_fixed_idx` 코드 불변식, `ALIGN_R`은 계측 flag — 어떤 게이트도 "28.92 vs 11" 결과를 사전 제약하지 않음. **방법론 게이트 #9의 네 번째 재발**로 §3-23에 등재(세 번째 재발은 `S2_ANALYSIS_2026-08-04.md` §3의 §3.1-only 항등식 발견, 이번은 런 전체로 확장). `S2_ANALYSIS_2026-08-04.md:61-64`의 "Instrument check" 문단(케이던스 ~2.0ms 서술)에 **정정 표시**(원문 보존, 삭제 아님) — decode-idle 값을 decode-busy로 오인, 90–260× 오차·방향도 반대. **§0 최상위 열린 항목 해제**: "미해소 3지선다"→"CONFIRMED(scoped)로 종결, 단 하드웨어 층 미프로브"로 전환. C2 자체(레버 존재, 2.36–2.91×, scoped)의 등급·수치는 **불변**(자기완결적 4-arm matched-batch 캠페인, 이 종결의 영향 밖) — 바뀐 것은 "C2와 E1/sticky 격자가 같은 물리량을 재는가"라는 상위 질문뿐(이제 그쪽으로 confirmed, 단 `G_LEVER`/`G_FLAT` 미결이라는 별개 이유로 C2→sticky 이식·앵커는 계속 금지). **E1은 4가지 독립 사유로 이번 회차에도 열리지 않는다**: (1) `G_LEVER`/`G_FLAT` 여전히 UNDETERMINED(post-sticky 블록 sd가 pre-sticky 대비 ~14× 붕괴해 pre-sticky 산포 기반 임계는 null 채택 편향), (2) sticky 기판이 estimand를 바꿈(decode-busy 시 prefill이 벽시계 ~77% 유휴 — co-located `[108−D,D]` 예산 배분이 아니라 단일-테넌트 decode 측정에 가까움), (3) prefill 축 미통제(d16 TTFT p50 46.3→63.2ms, 기전 주장 없음), (4) 음성대조 구조적 부재(d16 UNSPLIT n=0/8블록)+S3 미실행. ⇒ **긴장 A(HE2 vs C2)는 전혀 닫히지 않았다.** **(α) 고-D 대조 셀은 2026-08-05 실행됐다(job 873921, T8 d92=(P16,D92), sticky ON, ShareGPT rate 2, n=4 블록, cudagraph ON, gpu41).** 관측 pooled per-token ITL p50 = **11.26ms**(telemetry-path, per-block t95 [11.049,11.467]) / **11.32ms**(raw-itls path, t95 [11.066,11.568]), `E1_DECODE_REALIZED` = 1.000/0.998/0.998/1.000, `n_err=0`. 사전등록 규칙(`s2_sticky_d92.sbatch:403-408`) 적용 시 **INDETERMINATE**(12–13 밴드에 5.7 block-sd 미달, 28–30 붕괴 밴드에서 ~106 block-sd 이격). **붕괴 분기는 REFUTED** — §0 종결은 유지되며 등급은 **CONFIRMED (scoped) 불변**이다. ★**밴드 부검(필수 동반) — 사전등록 밴드 [12,13]은 잘못 도출됐다(REFUTED).** 앵커 C2 d92=12.88은 재계산으로 정확하나(pooled raw 12.875, n=239,659), **C2와 sticky 격자는 파티션만 같고 워크로드가 다르다**: decode-busy ctx_p50 중앙 **1291 vs 287 tok**, decode batch 평균 **11.31 vs 4.51**, closed-loop+keepalive vs open-loop. α 런 자신의 엔진측 step 회귀(`t = 10.883 + 0.0991·batch + 0.00034·ctx`, n=2,140)로 C2 동작점을 예측하면 12.44–12.80ms로 C2 관측 12.875와 잔차 0.9–3.8%이며, 여기에 이미 기록된 캠페인 계통 오프셋(−5.4%, 아래 "등재 금지"의 "28.92는 구간 중앙에서 견고" 항목 참조)을 더하면 격차가 사실상 소진된다. ⇒ **격차는 새 기전이 아니라 통제되지 않은 워크로드 격차다.** 이 밴드는 이 항목이 스스로 금지한 **C2→sticky 이식**을 예측에 사용한 것이며, 정본이 이미 보유한 더 가까운 앵커(872077의 D108 우세 10.98, α와 블록별 byte-matched·batch 4.56·ctx 283)를 쓰면 예측은 11.0–11.4로 관측과 일치했다. **"α가 §0를 수치적으로 확증했다"는 서술 금지.** ★**α의 실질 기여(순환성 제거).** α는 §0 종결의 근거를 **분쟁 중인 필드(`decode_sms`) 내부의 시간-가중 재진술**에서 **결과(outcome) 축 앵커**로 옮긴다: 블록별 byte-matched trace·batch-matched(4.51 vs 4.56)·ctx-matched(287 vs 283) 조건에서 ON d92/OFF d16(872077) = **1.0293 [1.0210, 1.0376]**, ON d16/OFF d16 = **2.6320 [2.6193, 2.6447]**, ON d54/ON d92 = **1.0658 [1.0586, 1.0731]**. prefill 비공존 조건 엔진측 per-step은 ON d92 **11.048** vs OFF (P0,D108) **10.979**(+0.6%). 872077 d16의 진짜 D16 질량은 라벨 분할이 아니라 **client ITL의 3.43%가 [20,45]ms(중앙 31.7ms)**로 나타나며 실현 시간점유 3.5%와 일치한다. ★**872077 안에서 SPLIT p50(11.08)과 UNSPLIT p50(10.98)의 차이는 1%인데 같은 기판의 진짜 D16 vs D92 대비는 163%다 — 라벨은 사실상 아무것도 분리하지 않았다**(이것이 (iii)의 결과-축 재진술이다). 붕괴 분기는 세 다리로 독립 반증된다: α의 d92 pin(11.3) / sticky **이전** 바이너리 C2의 실현 (P16,D16) 91–96%에서 31.05ms / 872077 자신의 느린 모드 31.7ms. **동반 필수**: 이 비교는 노드(gpu36/gpu37/gpu41)·바이너리(1파일)·날짜를 건너며, **3% 이하 차이는 그 오프셋 안이므로 정밀 일치로 읽지 않는다**(같은 바이너리 OFF arm(δ) 미실행). ★**스코프(유지·강화). S3(하드웨어 부여 층)는 α로 닫히지 않는다.** α는 D92와 D108을 **0.6–2.9%**밖에 벌리지 못하므로 "하드웨어가 92 SM을 부여했다"를 검정할 **검정력이 구조적으로 없다**. α가 배제한 것은 저-SM 가설(2.63×)이지 고-SM 내부 구분이 아니다. 이 항목의 "selector-level, 하드웨어 직접 프로브 없음" 스코프 문구는 **그대로 유지**한다. **다음 gate(재정렬, 2026-08-05)**: **(δ) 같은 바이너리 OFF arm — 승격: "선행조건 아님" → "10% 미만 교차-job 비교를 인용하려면 필수".** 1블록 d92(가능하면 d16도), sticky flag만 OFF, 같은 노드·같은 날. 위 실질 기여의 1.029·1.006 비교가 딛고 선 계통 오프셋을 처음으로 측정한다. ~7 GPU-min. **(β) OFF 1블록 `PDMUX_TRACE_FORCE_PREFILL=1`** — 유지(높음), (iii)의 유일한 양적 다리 직접 검정. 밴드는 **같은 job 내부 값에서만** 뽑을 것. **(α′) 신규(~10 GPU-min)** — sticky ON d92를 **C2의 클라이언트로**(C1024 closed-loop conc16 + keepalive) 1–2블록. 사전등록 예측 **12.4–12.9ms**(α 내부 회귀에서 도출). 적중하면 "C2와 sticky 격자가 같은 물리량을 양적으로도 잰다"가 처음 성립하고 격자 이전 금지 근거 일부가 해제되며, 빗나가면 **C2 앵커는 영구 은퇴**다. **(γ) S3** — 유일하게 남은 스코프 구멍, 우선순위는 δ/β/α′ 뒤. 제출 순서 권고: **δ(7분) → β(7분) → γ, α′는 γ와 병렬**. **등재 금지**: "slow-mass 잔차 2.03×"(REFUTED, count/time-share 단위 불일치), "하드웨어가 16 SM을 부여했다"(미검증), "S2는 A/B다"/"sticky의 인과 효과"(before/after, 매니페스트 1파일 차), "음성대조 통과"(d16 UNSPLIT n=0=검정 불능), `g`/`G_LEVER`/`G_FLAT`/decode-SM 탄력도/goodput/HE0/긴장A 일체(p95비 2.227은 값+CI+"판정 없음" 동반해서만), "28.92는 구간 중앙에서 견고"(하단에서 3.3%, 자기 측정 계통 오프셋(−5.4%)과 같은 크기 여유). ★**추가(α, 2026-08-05)**: "α가 §0를 수치적으로 확증"(REFUTED, 위 밴드 부검 참조) · "11.26≈11.09는 정밀 일치"(교차-job 오프셋 안, 사후 통계량 선택) · "고-D에서 라벨 순도가 다르다"(85/138,588, n 과소) · "α가 하드웨어 층을 닫았다"(D92-D108 판별력 0.6%) · α의 TTFT 수치를 이용한 일체의 성능/프론티어 판정. ★**통제 확인(α).** 매니페스트: 873015 vs 873921 공유 11파일 해시 전부 동일 ⇒ **같은 sticky 바이너리**. 서버 인자 354키 중 차이 4개(`port`·`random_seed`·`pdmux_config_path`·`internal_states`), **양쪽 cudagraph ON**, backend triton 동일. 워크로드: 블록별 `input_lens`/`output_lens` sha256이 872077·873015·873921 전부 동일 ⇒ block-paired 성립. **미통제**: 노드(gpu36/37/41)·캠페인 날짜·클라이언트 seed 경로 ⇒ 3% 이하 비교의 허용오차 미상(δ 사유). 신규 방법론 항목은 §3-26(예측 밴드도 이식 금지 규칙의 적용 대상) 참조. 상세 `../PROJECT_STATUS.md` "8B decode-SM 프론티어" "2026-08-05(α)" 소절, 원자료 `workspace/engine-port/results/s2_sticky/s2a_pooled_873921.txt`·`s2a_T8_873921_result.txt`·`s2_sticky_d92.sbatch`(전용 분석 md 아직 미작성), `../workspace/engine-port/results/s2_sticky/S2_REPLICATION_2026-08-05.md`(§0 종결 전문), `results/s8_frontier/DESIGN.md` §4.3.16 |
| 32 | ★★**(2026-08-16, result-analyst 재분석 R2 + claims-auditor 적대 감사, GPU 0 · 새 서빙 실험 0건) `sgptv{Lo,Hi}` rate-swing 격자(n=4, 정본술어)에서 §1-20의 "+16%" 크기는 재현되지 않는다 — 음성 결과, §1-20 등급 불변** | rate-swing ShareGPT 격자(`sgptv{Lo,Hi}_*_L3H12`, Zamba2-2.7B, cudagraph-ON, 정본술어, 라운드 duration 합산, arm당 `n_indep`=4=별도 SLURM job=별도 서버 부팅 4회)에서 TTFT-pass⊗ITL-p95-pass 분해 DECOUPLED oracle의 best-static 대비 이득은 HI(rate 12)에서 **점추정 +1.67%**, arm-resample 부트스트랩 10000 [+0.21, +5.64], 도너-내 paired t(3) [−3.67, +8.01], rep 단위 jackknife(n=3) 범위 +0.33~+3.55%, pooled trace-level +0.24% — **어떤 재표집·부분집합에서도 한 자릿수**로 +16%와 자릿수가 다르다. **§1-20을 반증하지 않는다**(다른 워크로드 격자이며 he2 격자 안에서는 +16.23%(legacy)·+16.54%(정본술어)가 그대로 재현된다, §1-20 참조). ⚠️★**"116>108 coupling tax가 없다"는 이 격자에서 확인할 수 없다 — 등재 금지.** `SM합=(108−D_ttft)+D_itl>108 ⟺ D_itl>D_ttft`인데 이 격자의 HI TTFT-argmax가 **격자 최대 decode arm(d44)** 이므로 `D_itl≤D_ttft`가 **대수적으로 강제**된다(부트스트랩 TTFT 도너 10000/10000이 d44) — "10000 draw 중 0건 초과"는 증거가 아니라 이 항등식의 재표현(검정력 0)이다. **d54/d64 arm이 미실행인 한 coupling tax의 부재는 미확정.** ⚠️**"TTFT 도너와 ITL 도너가 일치한다"도 등재 금지** — jackknife 4개 중 2개, 그리고 노드·날짜 정합 부분집합(gpu38·2026-07-17: d44 3 rep vs d34 4 rep)에서 ITL 도너가 **d34로 갈린다**(그 경우 SM 98, 이득 +3.08~+3.55%로 3% 게이트를 넘는다). 부트스트랩 ITL 도너 분포는 d44 60.3% / d34 39.7%. 정본 §1-13 각주 F가 이미 "HI d34 3.405±0.478 vs d44 3.613±0.571은 분리 불가"라고 적고 있다. **기전(방향만, 크기 주장 아님)**: he2·sgptv 두 격자 모두 과부하이므로(he2 A 1.45–1.82×, he2 B 3.14–3.70×, sgptv HI 2.15–2.35×) **과부하 여부는 판별축이 아니다.** 두 격자 모두 TTFT-pass 순위=달성 처리량 순위가 8/8 arm 완전 일치하고, 처리량 최대 split이 뒤집히는 것은 요청당 **prefill:decode 토큰비**가 **he2 A 2047:32≈64:1 vs sgptv 341:237≈1.4:1(44.39×)**로 다르기 때문 — "TTFT는 prefill SM이 산다"는 워크로드의 **prefill:decode 작업비 의존**이며 "SLO regime"·"과부하 정도" 의존이 아니다. HI TTFT-pass의 decode-SM 단조 증가(57.08→66.38→68.92→70.71, d44−d34=+1.79%p, unpaired boot [+0.917,+2.625], Welch t [+0.48,+3.10])는 TTFT 임계 1000–7000ms 전 구간에서 argmax 불변이고 ITL 임계를 참조하지 않으므로 ITL 절벽의 산물이 아니다. **필수 동반 한정(생략 시 인용 무효) 10건**: (1) 격자 절단 — d44가 최대 decode arm(d54·d64·d74 config 존재하나 미실행), HI TTFT 증분 감속 중(+9.29→+2.54→+1.79%p)이나 ITL은 포화(+1.33%p, SD 8.8/11.1) ⇒ d54에서 118>108 재출현 가능, 결정량②는 정보량 0. (2) HI는 과부하 2.15–2.35×(threshold-goodput이 런 길이 의존, ill-posed) — `PRIZE_SIZE_ARGUMENT` §5가 요구한 "비-과부하 판본"은 만들어지지 않음. (3) HI는 ITL 축 절벽 위(요청별 ITL p95 중앙값/SLO 0.98–1.00, ±10% 밴드 질량 79.6–85.3%; 임계 55→60ms에서 pass율 d34 20.54→92.12%·d44 18.71→93.46%=5ms에 +72~+75%p) — ITL 도너 정체(55→d34,60→d44,70+→d24)와 크기는 인용 금지. (4) HI 이득 +1.67%는 단일 rep(rep42, job 856890) 견인 — 도너-내 paired 오차 4값 [0.14,0.28,7.67,0.60], 중앙값 0.44%. (5) LO는 천장 절단 — joint 99.1–99.6%, ITL argmax가 4 rep에서 4개 arm으로 흩어짐, LO 부트스트랩은 draw의 67.2%가 108 초과이므로 결정량②를 LO로 확장 금지. (6) arm×node/날짜 교락+시간순 블록 배치+호스트 co-tenancy — d34는 gpu38·07-17 16:59–17:14 단일창 n=4, d44는 3/4가 gpu38·07-17 16:51–16:59로 d34보다 전부 앞선 블록(인터리브 아님), d16/d24/slo는 gpu37·07-18, 교차-노드 대조 0건, 856889/890·856891/892·856917/918이 각각 동일 호스트 동시 실행(856929만 단독). (7) §1-20 대조 극의 크기는 인용 금지 — he2 A "+16%"는 TTFT 임계 ±10%(41점)에서 0.00%~+19.75%로 비단조 요동하고 구조도 39/41점만 불변("+16.2% vs +1.67%" 크기 대조는 성립하지 않으며, 구조 대조도 39/41 강건성 한정, §1-20 참조). (8) 양성대조 표기는 "48/48"이 아니라 "47 독립+PC6 1건은 PC4와의 항등식"(`identity_proof`가 8/8 셀 비트 동일 assert) — `itl_p95_pass_frac`(ITL 도너 결정량, HI 작동구간 17–100%)에 독립 대조 0건, `joint_pass_frac` 무대조, 임계 사다리 52개 SLO 설정이 대조 밖(전부 스크립트가 `ACKNOWLEDGED_CONTROL_GAPS`로 코드 등재). (9) `HE2_RESULT` 라인 인용 영구 금지(§1-19 참조, `he2_bench.sbatch:92` 게이트 #7 버그 잔존). (10) mix축(§1-18)·he2 격자로 확장 금지. ★**방법론 게이트 #9 열 번째 재발 + 게이트 #18 사례**[★오인용 정정 2026-09-10: 정본=게이트#14/§3 항목27 — 상세 §3 항목27 追記]: 결정량②의 항등식은 `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §2.3(2)에 이미 문자 그대로 적혀 있었다 — 저장소가 이미 가진 진단을 자기 산출물에 적용하지 못한 사례(§3 항목59). 상세 `../workspace/engine-port/results/slo_sched/ORACLE_REANALYSIS_2026-08-16.md` §3, `oracle_reanalysis_2026_08_16.py`, `oracle_reanalysis_2026-08-16.json` |
| 33 | ★★★**(2026-08-17, G16 캠페인 완료 — 4블록 jobs 884336/884410/884411/884412, claims-auditor 적대 감사 완료, GPU≈3.9 GPU-hr, 정책 순위 변경 0건) gate #16 재정식화판 결정량 산출 — 양 phase `ITL_SATURATED`(정보 있는 음성), SLO payoff 구간(≲58.6ms)은 무판정** | 사전등록 `PREREG_G16_RULES_REV3_2026-08-16.md`(§4/§6/§11 + addendum C/D/E) 축자 실행, 결과 `G16_RESULTS_2026-08-17.md`(rev2, claims-auditor 감사 반영). **H-1~H-8 판정**: H-1 CONFIRMED(안정성 술어 필수) · H-2 **식별 CONFIRMED / "처리량 최적" 라벨 REFUTED** · H-3 PLAUSIBLE(조건부) · H-4 CONFIRMED(여유 술어 필수) · H-5 (a) CONFIRMED/(b) REFUTED(항등식)/(c) CONFIRMED(재서술) · H-6 전반부 CONFIRMED/배율 REFUTED · H-7 **NOT-YET-SUPPORTED** · H-8 CONFIRMED. **핵심 사실**: (1) HI `M_ttft` argmin = 내부점 **d44**(4/4 블록·부트스트랩 1.000, 표류·곡률 보정 후 불변) — ★그러나 **"처리량 최적"이라 부르지 않는다**: 달성 처리량 argmax는 **d64**(5.6096 vs d44 5.5361 req/s, +1.33%, 페어드 t(3) CI [+0.049,+0.098], 0 배제; goodput argmax도 d44 3.7973 vs d64 3.7752로 +0.58%뿐이라 "goodput 최적"도 헤드라인 아님). (2) `Δ_SLO`는 **exact band로만** 인용: `[58.533,58.625)`→**+20 TAX_POSITIVE**(폭 0.092ms) · `[58.625,60.461)`→−10 · `[60.461,83.952)`→−20. **이 캠페인의 유일한 payoff 구간(≲58.6ms)은 무판정**이다 — 도달 경계의 `Δ_SLO`는 대수적으로 `delta`(=`D_itl`분포)와 동일하고 P(부호>0)=0.632. 60ms 운영점의 `Δ_SLO=−10`은 **구 4-arm 하위격자만으로도 동일**(감사 재계산) — 확장 3 arm이 산 것은 값이 아니라 `D_ttft`의 절단 해제뿐(구 격자에서는 `TRUNCATED`·`sign_forced=True`). (3) LO는 `ITL_UNCONSTRAINED`이나 **ITL은 decode SM에 악화**(d16/d24 12.27–12.30ms vs d44–d74 14.19–14.49ms) — 정보량은 **약 3.1× 여유**일 뿐(최악 arm 14.49ms가 사다리 바닥 45ms의 1/3이라 판정이 사실상 강제됨). (4) HI 판정 안정성 **P(gap_upper>δ)=0.266**(블록 재표집) · LO 0.000 — HI의 `ITL_SATURATED`·K9 `NO_MORE_BLOCKS`는 약 4회 중 1회 반대로 나올 결정(관측 격차 0.634ms은 참 평균 완전 동일의 기대 range와 사실상 같으나 최대 ~2ms 실차는 배제 못함). (5) A-2 조건부 라벨 크기(시간가중, result-analyst 실측, `residency_scope_2026-08-17/`): **d16 7.67±0.26% → d74 20.28±0.77%**(t(3) 95% CI, 28/28 부팅 [7.44,21.33]%) — 불균형 배율은 **(분모,창,arm집합) 3개 명시 필수**(`W_tim_all` d16→d74 **2.65×**[LO창 3.22×·HI창 2.34×], A-2 자신의 count 분모 `W_cnt_da` **3.52×**) — ★이전 문헌의 "2.0–2.65×"는 서로 다른 arm 집합(`U` 부분집합 1.98× vs 전 arm 2.65×)을 한 범위로 합친 **오기**였다. A-2 원문 baseline "53–68%"는 이 캠페인에서 **재현되지 않음**(선택 스크립트가 저장소에 없어 재계산 불가) — **비교 대상 아닌 인용문으로만 취급**(`g16_analyze.py` 스코프 문자열도 같은 수치를 담고 있어 doc-steward가 코드 주석으로 병기). (6) `gap_upper` 비식별은 **구조적 사실**(혼합구조+측정된 노출 이질성 `w(d74)−w(d64)`=+4.57±0.39pp(LO)·+5.15±1.27pp(HI), 희석계수 `1/w̄`=9.5×(LO)·4.3×(HI)) — ★단 "노출차만으로 gap이 정확히 재현된다"는 검사는 **식 1개·자유모수 1개의 대수적 항등식**(반증가능성 0)이라 **증거로 인용 금지**(§3 항목65). 과결정판(전 4 arm)은 반증됨(블록 재표집 20,000회 단조 순서 0회, P=0.0000, 균등 1/24=0.042) — 단 개별 쌍은 전부 CI 0 포함이라(HI `d74−d64`=+0.634±1.493 등) **결합(joint) 진술로만** 인용, "어떤 두 arm이 다르다"로 쓰지 않는다. **정직 고지 2건(필수 병기)**: (i) 동률 가드가 데이터 도착(04:54–09:31) **약 5.8시간 후**(15:19–15:21) 적용됨(addendum E-1-c가 "블록 도착 전"이라던 기존 기록을 **철회·정정** — 완화 근거 3건: 캠페인 리포트 JSON 산출 0건이라 결정량 미산출·PC 판정 수정 전후 완전 동일·이 데이터엔 동률이 원리상 부재[빈 ITL 요청 0건]). (ii) **블록 2–4의 동시 배치**(blk2·blk3이 gpu41에서 동시 실행, 시작·종료 초 단위 일치)는 **메인 세션이 블록 2–4를 한 배치로 제출한 것이 원인**이다 — 사전등록 실행계획(블록 1 실소요 확인 후 순차 제출)을 따랐다면 발생하지 않았다. ⇒ **`n_indep(placement)=3`**(gpu42 단독 1·gpu41 동시쌍 1·gpu41 단독 1)이지 4가 아니다 — K3의 ≥80%는 4회 실행 빈도이지 4개 독립 배치에 대한 것이 아니며, 교란 크기는 이 4블록으로 산정 불가(블록 제외·재가중·사후 블록 추가 금지). **스코프**: Zamba2-2.7B·ShareGPT·부하점 2개(LO rate3/HI rate12)·green-context SM 분할 단일 기판. ★★**정본 승격 금지**(claims-auditor 지정, 전부): "처리량 최적 split=d44" · exact band 없는 "tax 없음/10 SM 여유" 단독 인용 · `Δ_SLO`를 1ms 사다리 3행만으로 인용 · "노출차만으로 gap 전체가 재현된다"·`Δ`=6.6/12.3ms를 측정치처럼 · "순서가 반증한다"를 쌍 진술로 · "2.0–2.65×"(오기)·"배치 효과 ±9% bound"(§2.1과 모순) · split 상태 decode batch 절대값 33.04/20.39/19.49(재현 경로 없음) · 분석기 `MANDATORY_BAND=[+0.34%,−1.92%]` 문자열(구 격자 하드코딩, 이 캠페인 실제 밴드는 +0.77%/−2.29%) · **"gate #16을 닫았다"** · HE0 부활 · `delta` 단독 · 07-15/18 절대값 비교 · C2 인용정지 (a)(b) 해제. 상세 `workspace/engine-port/results/slo_sched/G16_RESULTS_2026-08-17.md`(rev2)·`PREREG_G16_RULES_REV3_2026-08-16.md` addendum C/D/E, `PROJECT_STATUS.md` "다음 실험 gate" #16(갱신)·"방법론 게이트" #45·46(신설), `CONSENSUS.md` §3 항목65·66(신설) |

| 13 | ★★**HE0의 구조적 이유 — 두 regime의 최적이 *충돌하지 않는다*** | **TRUE per-phase goodput**: 정책간 spread가 **LO(rate 3) 0.067 (2.3%) vs HI(rate 12) 1.187 (43%)** ⇒ **차별의 ~95%가 과부하 phase에서 발생**. LO는 split에 **무관심**(이 trace의 LO에서 prefill 배치 94–95%가 span 1개이고 비sticky 복귀가 있는 루프에서; 2026-10-29 범위 정정, 감사 r1 #9)(prefill-heavy 극단 d16 2.861 ≈ decode-heavy 극단 d44 2.858 = 구분 불가) ⇒ **LO엔 쫓아갈 최적점이 없고, HI의 최적은 LO에서도 공짜**(§1-6 비대칭의 정량 확인). ⇒ **"항상 HI 최적"=decode-heavy static이 정의상 최선**이고 동적은 과도만 지불. **동적이 이기려면 regime 간 최적이 *충돌*해야 하는데 이 워크로드엔 그 구간이 없다**. ⚠️**정정 이력**: 2026-07-18(§1-16)엔 "이 논증은 관대 SLO 한정, tight선 HI 최적이 동적"이라 봤으나, **§1-17(직접 재튜닝)이 반증** — tight SLO에서도 HI 최적은 **고정 decode-heavy(d44)**이고 동적은 얽힘 트랩으로 열위. ⇒ **이 논증은 tight SLO에서도 성립**(SLO 엄격도 무관). ★**각주(2026-08-05, ceiling-censoring 진단 + claims-auditor 감사 — 2026-08-04 각주 교체)**: LO goodput은 이중으로 절단돼 있다 — 처리량 인자는 도착률에(도착 span 199.0s vs duration 209.7s, `throughput ≤ 2.861` 전 arm), pass 인자는 SLO 여유에(`pass ∈ [0.973, 0.998]` 16런 전부). 후자는 런을 늘려도 남는다. **LO에 레버는 실재한다**: `요청별 ITL p95의 p90` 53.36±1.32 → 46.54±1.09 ms (**5.6 SD**, 4점 단조), 중앙값 12.183±0.131 → 13.912±0.216 (3.2 SD), `TTFT p50` 73.56 → 79.61 ms (3.3 SD). ⇒ **"LO는 split에 무관심"은 지표의 무신호이지 레버의 부재가 아니다.** ⚠️ **단 LO 레버는 SLO 예산 단위로 HI의 1/14이고 통계에 따라 부호가 뒤집힌다**(중앙값은 d16 우세, 초과질량은 T<15.5에서 d16 우세·T>15.5에서 d44 우세) — **"어느 split이 LO에서 좋다"는 functional 없이 정의되지 않는다**. §1-13의 "HI 최적이 LO에서 공짜"는 **goodput functional 한정 참**. **HE0 불변.** ⚠️**배제(진단서 원안 중 REFUTED, 인용 금지)**: T=20/30/60 임계 사다리 논증 전체(진단서 §3.4·§5 근거5) · "[55,65) split-불변 모드가 >60 질량을 지배"(§3.5 후반) · C2 정성 대조(§4 "T4 참고 대조") · "gpu39 3중 사다리"(§3.6, line 286 — d24 rep1의 실제 노드는 gpu43이지 gpu39가 아님, line 32 사실오류). 상세 정정 이력은 `workspace/engine-port/results/slo_sched/CEILING_CENSORING_DIAG_2026-08-05.md`(AUDITED, 정정 표시 포함, 원문 보존). ★**각주(2026-08-05, F — 허가)**: §1-13의 "HI spread 1.187 (43%)"은 **하네스 인라인 스코어러의 legacy mean-ITL 판정**(`sharegpt_vary_bench.sbatch:94` `m=sum(I[i])/len(I[i])`)이고 **d16은 n=1**이다. 정본 술어(요청 내 ITL p95, n=4)로는 HI d16 0.443±0.016 vs d44 3.613±0.571 = **+716%**(legacy 2.859±0.241 vs 3.924±0.046 = +37%). **순위·부호·"차별의 대부분이 HI"라는 결론은 불변, 오히려 강화**(정본 술어 n=4로 HI 몫 **97.3%**, legacy 91.9%). ⚠️ 단 정본 술어에서 HI는 rep 분산이 커져 **d34 3.405±0.478 vs d44 3.613±0.571은 분리 불가(0.4 SD)** — "+716%"는 **d16↔d44 쌍에만** 쓴다. ★**각주(2026-08-05, E — 재작성본, 진단서 원안은 귀속 오류로 불허)**: §1-13의 LO 컬럼은 **arm마다 n이 다르다**(`bench_noise_root_cause.md:74-86`: d44/d34/bind-nogate n=4, bind+GATE n=9, **d16/d24/slo n=1**). spread 0.067의 두 끝점(d16 2.861, d24 2.794)이 **둘 다 n=1**이고, "d16 2.861 ≈ d44 2.858"은 **n=1 값과 n=4 평균의 비교**다. 정본 술어 n=4 재산출: d16 2.831±0.038 / d24 2.761±0.140 / d34 2.835±0.025 / d44 2.848±0.007 ⇒ **spread 0.087 (3.1%)**, 그러나 **d24 한 arm의 rep SD(0.140)만으로 spread 전체를 삼킨다**(bind-nogate SD 0.110도 마찬가지). ⇒ **"LO는 split에 무관심"의 정량 근거는 spread 값이 아니라 "spread < rep SD"라는 부등식으로 다시 써야 한다.** 결론 불변. ⚠️ 진단서가 쓴 "spread 0.067 전부가 d24 rep1의 TTFT>3s 12건에서 나왔다"는 **REFUTED** — bind no-gate가 n=4로 2.795±0.110에 앉아 있어 d24를 지워도 spread 0.066으로 사실상 불변이다. 이 귀속을 정본에 쓰지 마라. ★**각주(2026-08-05, 노드 교락 방어)**: d16 = gpu39×1 + **gpu37×3**, d44 = gpu39×1 + **gpu38×3** ⇒ arm과 노드·날짜가 3/4 rep에서 교락(진단서의 "gpu39 3중 사다리" 방어는 사실오류로 못 씀 — 위 배제 항목 참조). arm 내부에서 노드 효과를 직접 추정하면 d16 **0.047ms** / d44 **0.33ms** vs arm 효과 **1.73ms** ⇒ 노드 효과는 arm 효과의 **3–19%**(`frac(>20)`에서는 ≤6%). 완전 매칭 대조 존재: **d34/d44 rep41-43은 같은 노드(gpu38)·같은 날·같은 rep 인덱스**로 paired 가능하며 부호 유지. ★★**2026-10-02 범위축소(사용자 승인)**: "LO는 split에 무관심"은 이 행 자신의 각주가 이미 명시하듯 **goodput 함수 기준** 조건 아래서만 유지한다(§1-6 D-5와 동일 근거) — 결론·등급 불변. |
| 14 | ★**stationary r8의 "시스템 노이즈" = 메트릭 절벽 (외인성 아님)** | 워크로드 4런 전부 동일(fingerprint), 하부 섭동은 **thru 3%·ITL 8%**뿐인데 goodput 2× — **r8이 TTFT≈SLO(3s) 경계에 앉아** 3% 결손이 TTFT 평탄역을 1.5s→3.7s로 밀어 임계선을 넘김. **3=견고/8=불안정/12=견고** ⇒ 경계 regime만 불안정. 상세 [bench_noise_root_cause.md](bench_noise_root_cause.md) |

| 20 | ★★★**Oracle 재구성(TTFT⊗ITL 분해): headroom은 +2%가 아니라 +16% — 단 그건 disaggregation 몫 (사용자 지적, 2026-07-19)** (SGLang 공개 PD-mux 루프의 static·split index 컨트롤러 기준; 2026-10-29 범위 정정, 감사 r1 #15) | §1-19의 "+2.1%"는 per-static oracle이라 **coupled 절충점만** 봄. **goodput을 TTFT-pass ⊗ ITL-pass로 분해**(사용자 지적)하면 진짜 headroom이 보임: phase A(양 SLO 동시 binding)서 **d16 TTFT-pass 57.8%(ITL 실패) / d24+ ITL 100%(TTFT 하락)** — **DECOUPLED oracle**(d16의 TTFT ⊗ d24의 ITL)=**57.8% = best static 49.7% 대비 +16%**. ★**그러나 그 headroom은 92 prefill SM(d16-TTFT) + 24 decode SM(100% ITL) = 116 SM > 108 요구 = coupling TAX(8 SM 초과)라 단일-GPU 불가**(+ 얽힘이 batch로 추가 결합). ⇒ **두 개의 다른 천장**: 단일-GPU **동적**=coupled ceiling **+2%**(못 이김) / **decoupling=disaggregation ceiling +16%**(별도 디바이스 풀서만). **진짜 headroom은 디바이스 간에 존재, 단일-GPU split(동적이든)엔 없음.** `oracle_corrected.png`. ★★**등급 강등(2026-08-04, claims-auditor)**: 이 오라클(+16%)은 §1-19(극단 disjoint mix, jobs 860497–518)의 데이터를 그대로 재사용하는데, 정본 자신이 §5(열린 항목 (c), 아래)에서 그 캠페인을 **n=1~2·overload-only·underpowered**로 이미 기록하고 있다(§2-4 방법론 "n≥4 없이 정책 결론 금지"에 못 미침). ⇒ **"+16%"는 "확정"이 아니라 n=1~2, 미확증으로 강등한다.** 결합 가정(서로 다른 arm의 주변 pass율을 합성해 DECOUPLED oracle을 만든 것)도 별도로 미검증이다. 판정(단일-GPU와 disaggregation은 별개 천장)의 **방향**은 §1-4/§1-6 얽힘·비대칭 기전과 정합해 그대로 두나, **"+16%"라는 magnitude는 인용 시 이 caveat 동반 필수**. ★★**R1 rev2 확정(2026-08-16, result-analyst 독립 재현 + claims-auditor 적대 감사)**: 정본술어(p95)로 재채점해도 **+16.54%**로 견딘다(legacy 재현 +16.23%, §1-20 자기 술어와 정합). ⚠️단 **ITL 도너가 d24/d34 완전 동률(99.7396%)** — d34를 택하면 SM 합은 **126**(108 초과폭 8→18)이라 **"116"은 tie-break 의존**이며 애초에 대수적 재진술이다(§1-32 결정량② 참조). ★**절벽 위 크기 요동(rev2 신설, 등재 금지 대상)**: TTFT 임계 3000ms ±10%(2700–3300ms, 15ms 스텝 41점)를 훑으면 이득이 **+0.00%(2715/2745/2760/2775/2790ms)~+19.75%(3270ms, 3300ms는 +19.42%)로 비단조 요동**하며, 구조(TTFT도너 d16/ITL도너 d24/SM=116)는 41점 중 **39점만 불변**(2760·2775ms에서 TTFT도너가 d24로 붕괴해 SM=108) — **"+16.2%"라는 크기 자체를 단독 헤드라인 숫자로 인용하지 말 것**, §1-32의 sgptv HI(+1.67%)와의 "+16.2% vs +1.67%" 크기 대조도 **성립하지 않는다**(he2 쪽이 요동 범위 자체가 0~20%). 인용 가능한 것은 **구조 대조**뿐: he2 A는 두 도너가 격자 반대 끝(d16 vs d24+)에, sgptv HI는 같은 끝(d44 근방)에 있다. 상세 [layertype_dynamic_POSITIVE_2026-08-04.md](layertype_dynamic_POSITIVE_2026-08-04.md) §2.5(P6), `../workspace/engine-port/results/slo_sched/ORACLE_REANALYSIS_2026-08-16.md` §2-3 ★★**2026-10-02 범위축소(사용자 승인)**: "진짜 headroom은 디바이스 간에 존재, 단일-GPU split엔 없음"은 **인용 금지**로 좁힌다 — 대신 "단일-GPU SM 분할 오라클 상한은 작고(n=1–2, 과부하), 결합 oracle은 108 SM을 넘는 가상 구성이다"만 인용 가능. 근거 `AUDIT_LOGIC_VERDICT_2026-10-01.md` D-4 |
| 19 | ★★★**disjoint-feasibility region은 존재하나 동적은 거기서도 패배 — 이유는 conjunctive SLO의 구조 (사용자 극단-도전 검증, 2026-07-19)** (SGLang 공개 PD-mux 루프의 static·split index 컨트롤러 기준; 2026-10-29 범위 정정, 감사 r1 #15) | 사용자 논리(어떤 static도 양 phase 두 SLO 동시충족 못 하는 workload 필연 존재)를 극단 mix(A prefill-heavy in2048/o32@8, **B decode-heavy in2048/o512@5=긴ctx라 ITL-binding**)로 실증: **median-feasibility DISJOINT 확인**(feasible-A={d16} ∩ feasible-B={d24,d34}=∅; job 860497–518). ★**그런데 동적 여전히 패배**: graded goodput서 per-phase 최적이 **인접**(A→d24, B→d34)이라 **ORACLE 동적조차 best-static +2.1%뿐**(d24가 양 phase 근최적: A 2.73=최적, B 1.01 vs 1.09), **reactive bind는 −20.6%**(오배치, 양 phase 실패). ★**깊은 이유**: conjunctive SLO(TTFT∧ITL)가 동적을 **동기부여**(d16 최고TTFT·d44 최고ITL)하는 바로 그 힘이 **각 phase 최적을 중간 compromise로 당김**(d16은 A서 ITL벽·d44는 B서 TTFT벽) → 서로 다른 phase 최적이 인접 → 단일 중간 static이 양쪽 서빙. ★**게다가 이 region은 OVERLOAD서만 존재**(전 정책 gp 0.99–1.87, 대다수 SLO 실패): 용량 이하=전부 통과(static 자명)·이상=전부 실패(static 최소손실). **동적이 유용하게 이기는 operating regime 없음.** `extreme_disjoint.png`. ★★**강등 배너 추가(doc-steward, 2026-08-16, §1-20과 같은 근거로 소급 적용)**: 이 행의 "+2.1%"도 §1-20의 "+16%"와 **같은 캠페인**(jobs 860497–518)이며 **같은 n=1~2·overload-only** 조건이다 — §2-4 방법론("n≥4 없이 정책 결론 금지")에 못 미치고, 이미 §5-8(c)가 이 캠페인을 underpowered로 기록하고 있었으나 이 행 자체엔 배너가 없었다. 추가로 **claims-auditor 1차 재계산(독립 재확인 전, `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §2.4)이 "+2.1%"가 집계 단위(phase 무가중 평균 vs 하네스 자신의 pooled trace-level, +5.9~6.1%)와 술어(legacy mean-ITL vs 정본 goodput p95 술어)에 이중으로 의존하며, 정본 술어로 재채점하면 phase B가 전 arm 0.0%가 돼 오라클 자체가 미정의됨을 보였다** — 숫자는 **아직 정본으로 승격하지 않는다**(선행 재분석 R1, `../PROJECT_STATUS.md` "다음 실험 gate" #14). 정본 숫자 교체는 R1 완료 후. ★★**R1 완료(2026-08-16, result-analyst 독립 재현 + claims-auditor 적대 감사, `ORACLE_REANALYSIS_2026-08-16.md` rev2) — 재현 확정, 등급 상향 아님**: phase-mean **+2.28%/+2.35%**(정본 "+2.1%"과 정합 — "+2.1%"은 반올림 2자리 값끼리 계산한 결과였음이 확인됨) vs 하네스 자신이 정의한 pooled trace-level `gpC=(g_A+g_B)/(d_A+d_B)` **+5.88%/+6.12%**(phase B duration이 pooled 가중치의 ~78%를 먹기 때문에 갈림). **정본 goodput 술어(TTFT≤3s ∧ 요청-내부 token-ITL p95≤60ms)로 재채점하면 phase B는 5 arm×2 rep 전부 joint 0/192로 완전분리 — 오라클 자체가 미정의**(TTFT-pass 요청 중 최소 ITL-p95 106.1–106.3ms, ITL-p95-pass 요청 중 최소 TTFT 14.73/14.75s). ⚠️★**하네스 결함 발견(같은 재현) — `he2_bench.sbatch:92`가 아직 `dur=max(dur,d)`**(게이트 #7 버그 잔존, `sharegpt_vary_bench.sbatch:92`만 `dur+=d`로 수정됨) ⇒ **`he2_*.out`의 `HE2_RESULT` 라인은 정확히 약 3× 부풀려져 있다**(예: `he2_860498.out` d24 rep81 A `gp=8.125` vs 참값 2.717) — **`HE2_RESULT` 라인 인용 영구 금지**. 단 **정본 §1-19/§1-20 숫자 자체는 `sum(dur)` 기준 독립 재계산으로 무사함이 확인됐다**(공표 2자리까지 재현: A `[2.03,2.73,1.86,1.23]`, B `[0.28,1.01,1.09,0.74]`, bind combined 1.485). `n_indep`=2·overload-only(phase A offered 8/s vs achieved 4.39–5.52/s=1.45–1.82×, phase B offered 5/s vs 1.35–1.59/s=3.14–3.70×)·arm×node 부분교락(d34/bind rep82만 gpu42, 나머지 8/10 job은 gpu40) 불변. ★★**해소(2026-08-16, 커밋 `dadb851`)**: `he2_bench.sbatch:92`가 `dur+=d`로 수정됨(engine-porter 이관 완료) — 과거 `HE2_RESULT` 라인 인용 영구 금지는 **불변**(과거 로그 자체는 오염된 채 남음), 이 §1-19/§1-20 숫자 자체는 위 `sum(dur)` 독립 재계산으로 이미 무사함을 확인했으므로 재실행·재확인 불요. 상세 `../workspace/engine-port/results/slo_sched/ORACLE_REANALYSIS_2026-08-16.md` §2 |
| 18 | ★★**mix-스윙 트레이스서도 동적 패배 — 최적은 좁은 중간대만 스윙 (사용자 도전 검증, 2026-07-19)** (SGLang 공개 PD-mux 루프의 static·split index 컨트롤러 기준; 2026-10-29 범위 정정, 감사 r1 #15) | 기존 결론은 rate만 변하는 fixed-mix 트레이스 한정이었음. **mix-스윙**(phaseA prefill-heavy in2048/o32 ⇄ phaseB decode-heavy in256/o512, static sweep+bind, job 860452–470) 실측: **최적이 d24(A)↔d34(B)로 *좁게만* 스윙**(d16↔d44 아님). ★**prefill-heavy phase를 d16이 안 이김**(d24 5.006 > d16 3.016 > d44 1.564). 기전=**goodput=TTFT-SLO ∧ ITL-SLO가 반대로 당김**: d16 최고 TTFT(1.47s)·최악 ITL(56ms, 60벽 근접); d44 반대(ITL 22ms·TTFT 3.64s로 3s 실패); **중간 d24가 둘 다 충족→승**. **단일 중간 static d24가 양 phase 근최적**(A 5.006=최적, B 2.854 vs 최적 2.870=0.6%차)이라 **combined d24 3.930 ≫ bind 3.419**. ⚠️caveat: phaseB 포화(thru 2.9<offered 5)·n=2; **어떤 static도 양 phase서 두 SLO 동시충족 불가한 극단 mix는 미검증(동적의 남은 문)**. `mixswing.png` |
| 17 | ★★**동적이 지는 이유 = 오버헤드 아니라 *positioning* (실패 지점 규명, 2026-07-19)** | "오버헤드>이득"은 이미 반박(switch~0 §1-8, CPU 0.014% §1-12). 로그가 실패 지점을 정확히 보임: **최적=dec_sm 44(d44, throughput·goodput 양쪽 1위)인데 컨트롤러는 dec_sm 16–24(평균 22)서 진동하며 44에 절대 도달 못 함 = decode-STARVED**. 기전 = **reactive**(TPOT 스파이크 후에야 decode에 SM)+**symmetric**(두 slack 대등화)이라 decode가 잠깐 괜찮아지면 즉시 prefill로 회수 → 구조적으로 decode-heavy 최적에 누적 불가. 손실은 **switch 비용이 아니라 앉은 위치**. ★범위 정정(2026-10-29 범위 정정, 감사 r1 #6): 컨트롤러 CPU 비용과 agnostic 경로 전환 비용은 무시 가능하다. 컨트롤러 전환의 진행 중 drain(`multiplexing_mixin.py:1344`)은 미측정이며, 상한상 bind+GATE에는 작고(≤0.72%) slo arm에서는 배제할 수 없다. bind+GATE의 열위는 positioning으로 설명된다. ★**risk/reward 18:1**: prefill-ward 이동의 LO 이득 ≤2.3%(§1-13 LO split-무관) vs HI 오배치 손실 ≤41.5% ⇒ 매 스위치가 나쁜 베팅. ★**모든 수정(anchor·비대칭 penalty·이동 중단)이 "44에 앉기"=static으로 수렴** — gate(ratchet, 34서 정지)가 best-dynamic이나 undershoot. **동적은 안 움직여 static과 *tie*가 상한, 이길 regime 없음**(§1-13). `why_dynamic_loses.png`. ★★**스코프 부착(doc-steward, 2026-08-16)**: 이 "상한·이길 regime 없음"이 확정하는 것은 **달성된**(observed) 정책 계열 — single-worker·SM-split·reactive 제어(HE0) — 뿐이다. **달성 가능한 천장**(어떤 lever로도 못 넘는 이론적 상한)은 다른 명제이며 별도로 확정된 바 없다(§5-8(a)(b)가 dual-worker·non-SM-split lever를 열린 항목으로 유지). 두 명제를 같은 문장으로 혼동하지 말 것(§3 항목57, `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §3). ★**각주(2026-08-04, claims-auditor)**: 위 "모든 수정"의 **'모든'은 reactive 계열**이다. 비-reactive는 이미 시험됐다: Step D `PDMUX_SLO_LFF`(context-length feedforward, `multiplexing_mixin.py:825-832`) = **HD0, n=3(underpowered)**, Step F `sat_predict`(포화 예측 트리거)도 시험됨. ⇒ **온라인 feedforward는 시험돼 net win 아님(n=3, n≥4 재시험 미실행). offline 모델-프로파일 기반 decode-floor 예측(Claim E)만 미시험.** 본문 정정 불필요 ⚠**2026-10-02 오염 감사 회부** — "16–24 진동, 평균 22"는 숫자(22)만 slo LO 재집계에서 재현, 분포는 16/34 이봉(형태 불일치), 상세 `workspace/engine-port/results/he0_contamination_2026-10-01/SYNTHESIS_2026-10-01.md`, 사용자 결정 대기 |
| 16 | ★**정책 차이는 throughput이 아니라 SLO-attainment 효과 (2026-07-19)** (SGLang 공개 PD-mux 루프의 static·split index 컨트롤러 기준; 2026-10-29 범위 정정, 감사 r1 #15·r2 E10) | 같은 변화-trace 런을 **throughput(SLO-무관 req/s)**으로 재정렬: **스프레드 3.4%** (d44 3.776 > d34 3.759 > bind+GATE 3.745 > bind 3.700 > slo 3.696 > d24 3.677 > d16 3.654) vs **goodput 스프레드 13.1% (4×)**. ⇒ **모든 split이 GPU를 거의 동일하게 포화**시키고, split이 정하는 건 "몇 개 완료"가 아니라 "어느 요청이 TTFT 벽에 부딪히나"(SLO attainment 77.9–85.3%). 순위는 안 뒤집힘(d44 양쪽 1위). ★단 **d16이 양쪽 최하** — 얽힘이 raw throughput도 소량(3.4%) 깎음(decode 굶김→batch 정체→admission 차단→완료↓); d16 goodput 결손의 **~1/4는 실 throughput 손실·~3/4는 SLO attainment**. `throughput_vs_goodput.png` |
| 15 | ★**(D) granularity = *실행시* 비용이지 *결정시* 비용 아님 (2026-07-18)** | per-layer-type SM 분할을 **offline predictor/floor로 고정해도 死**. (D)는 "누가 split을 정하나(런타임 vs offline)"가 아니라 "한 forward *안에서* 파티션이 layer 경계마다 바뀌나"의 문제 — offline 고정값이라도 실행 시 **attn↔mamba 경계마다 green-ctx 재분할 필요**(step 파편화·sync 직렬화·overlap 감소, S2서 **TPOT 42→124ms**). offline은 **결정 오버헤드만** 제거·**실행 파편화 비용은 그대로**. ⇒ **살아있는 offline 역할은 오직 whole-phase floor**(step 내내 단일 파티션, composition으로 크기만 결정 = §1-5). ★범위 정정(2026-10-29, 감사 r1 #3·r2 E4): 이 구현의 층 경계 SM 전환은 offline 고정이어도 실행 시 비용을 낸다는 뜻이며, step 안 SM 분할을 바꾸지 않는 층 종류 활용(span 크기·발행 시점)은 이 판정 범위 밖이다. 같은 행의 'cudagraph 비양립→운영점 진입 불가'·'나머지 절반은 pre-created로도 불가'도 step 중간 전환을 캡처하는 이 구현의 성질이며, 창별 piecewise cudagraph는 미시험이다. ★**비용 분해(2026-07-18 확인)**: green-ctx는 시작 시 `initialize_stream_groups`로 **전부 pre-created**(스위치=인덱싱; 생성비용 없음). 실제 스위치 비용 = 경계마다 `stream.synchronize()` **드레인**. 이를 GPU측 wait_stream 순서화로 교체(`PDMUX_LA_COORD_OPT`)하면 **124→85ms(갭 ~47% 회수)**나 **여전히 패배**(agnostic 42ms 평탄). **잔차 = 구조적 오버랩 손실**(monolithic prefill이 window 0만 오버랩, 윈도우수 무관·모델 독립) + **cudagraph 비양립**(step 중간 green-ctx 전환 캡처 불가→eager 강제→운영점 진입 불가). ⇒ **"싼 전환"으론 절반만 없앰; 나머지 절반은 pre-created로도 불가.** `results/a_substrate/`. ★**각주(2026-08-22, 전환 비용 재분석, §1 신규 행 34 문장3)**: 이 pre-created/인덱싱 서술이 운영점 서빙에서 수치화됐다(`s ≤ 0.04 ms`). ★단 이 문단의 드레인 비용은 **eager·step 내부·layer 경계마다**의 것이고, 새 값은 **cudagraph-ON·step 경계·prefill 생애주기당 1회**다 — **이식 금지**(§1 신규 행 34 금지항목). **layer-type 死 판정 불변** |

| 16 | ★**HE0는 goodput SLO 엄격도에 의존 — tight SLO에선 동적이 best-static과 대등~약우위 (2026-07-18)** | **기존 벤치 재분석**(job 재제출 없음, per-request `input_lens`/`ttfts`/`itls` 재스코어; `results/slo_sched/lengthnorm_slo_reanalysis.md`, `reanalyze_lengthnorm_slo.py`). **sanity**: fixed-3s 재현이 §1-7과 정확 일치(d44 3.220±0.013). ★**fixed-tight sweep**(길이 무관, 순수 엄격도): 승자 = **d44@{3.0,2.0,1.5,1.0,0.75s} → d34@0.5s → bind+GATE@0.335s**, 교체 임계 **TTFT 0.5–0.75s**(=실 prefill mean~112ms의 3–5×). ★**축은 길이-비례성 아니라 엄격도**: 같은 ~335ms 평균예산서 flat SLO(bind 2.593) ≈ 길이비례 SLO(bind 2.582) = 둘 다 동적 승(길이비례 여부 무영향). **n≥4 baseline**(d24/d16/slo, job 859005–859059)서도 norm-k(2/3/4) 전부 bind+GATE ①. **강도(보수적)**: bind+GATE vs **d44 +0.073(~3σ, 유의)** / vs best-static **d34 +0.042(~1.5σ, 대등)**, floor변형선 d34≈bind 무승부 ⇒ **"동적이 압도"가 아니라 "동적이 best-static과 대등~약우위, decode-heavy static 지배는 반증"**. **기전**(phase 분해): 반전은 HI(과부하) phase에서만 — 관대SLO=완료율 지배(decode throughput=decode-heavy 승) / tight SLO=first-token 반응성 지배(부하 중 prefill 저글링하는 동적 승, decode-heavy static은 prefill 굶겨 꼴찌권). **한계**: Zamba2 short-ctx·ShareGPT p99 2776tok 한정, 재분석은 3s 벤치 데이터 재스코어(인터랙티브 TTFT를 직접 attain 측정한 건 아님). ★**실무 관행 조사로 지위 강화 (2026-07-18, `serving_slo_survey.md`)**: 프로덕션 인터랙티브 TTFT P99 = **chat 300ms·voice 150ms·code 100ms·RAG 400ms** = **전부 tight regime(동적 승)**; 우리 정본 3s는 표에서 **"batch async" 행**에 정확 대응 ⇒ **"static 지배"는 배치 서빙 한정, 인터랙티브 주류는 동적 regime**. SLO를 배수로 sweep(DistServe "SLO scale")은 표준 방법론이고 "엄격할수록 구조/반응성 이점이 드러남"도 알려진 패턴(DistServe: strict→disaggregation). ⚠️★**이 "동적 우위"는 §1-17(직접 재튜닝 측정)에서 아티팩트로 반증됨 — 재스코어는 컨트롤러 *행동*을 못 봤다** |
| 17 | ★★**§1-16 반증 — tight SLO로 컨트롤러를 *실제 재튜닝*하면 동적은 best-static에 크게 열위 (2026-07-19)** (★SGLang 공개 PD-mux 루프[결정 = prefill 배치 입장 시점, 전환 = 진행 중 prefill drain, 이 trace 배치의 94–95%는 span 1개]에서, 2026-10-29 범위 정정, 감사 r1 #5) | §1-16은 3s-튜닝 컨트롤러의 궤적을 tight SLO로 *사후 재스코어*(행동 불변)한 것. 이번엔 **컨트롤러 SLO를 chat(TTFT 300/ITL 50ms)로 실제 설정**해 직접 서빙(`interactive_bench.sbatch`, jobs 860415–860514). **용량 = rate 7–8**(rate≤6 무관심·≥10 전붕괴), 판정은 경계 **rate 8, n=4 attainment%**: **d44 73.2±4.8 ≫ d34 49.6±3.9 > bind+GATE 44.3±2.7 > bind 40.6±0.4**. ★**d44 vs bind+GATE = 28.9%p ≈ 10σ**. static 단조(decode SM↑=attain↑: d16 33<d24 41<d34 50<d44 73), **동적은 2위 static(d34)도 못 넘음**. **기전**: 컨트롤러가 tight TTFT에 반응해 prefill-ward 이동(switch 24–30)→decode 굶김→§1-4 얽힘 트랩→batch 정체→TTFT 악화(bind TTFT p90 1.6s vs d44 0.44s). §1-16이 상상한 "tight→prefill 반응성 유리"가 실제론 **역효과**. bind+GATE>bind는 게이트가 trap 억제(§1-11 재확인, rep2 feas=3서 게이트 미발동→bind급 하락=반증실험). ★**결론: decode-heavy static이 관대 SLO(§1-7)뿐 아니라 tight SLO에서도 지배, 오히려 격차 더 큼(§1-4·§1-6이 tight서 더 극명). §1-16의 조건부화는 취소 — SLO 엄격도와 무관하게 static 지배.** code(100/25)는 무경쟁 66%로 HT-neg(물리 불가). 상세 [interactive_slo_retune_plan.md](interactive_slo_retune_plan.md) §9 ⚠★**2026-10-02 범위축소(사용자 승인)**: "SLO 엄격도와 무관하게 static 지배"는 **"시험한 두 SLO 점(3s/60ms mean-ITL; chat 300/50ms @ rate 8, 절벽 대역)에서"**로 범위를 좁힌다 — 크기엔 metric cliff caveat 필수(§3 항목89, 요청내 ITL p95 59–61ms 경계; ITL 임계 사다리 재채점 시 50→−5.6%·60→−19.9%·65→−2.8%[COMBINED], claims-auditor 결과감사 2026-10-02 `CONFIRMED`). 근거 `AUDIT_LOGIC_VERDICT_2026-10-01.md` D-2, `AUDIT_RESULT_VERDICT_2026-10-02.md` 항목2 |
| 34 | ★★★**(2026-08-22, 전환 비용 재분석 — 메인 세션, GPU 지출 0·새 측정 0건, claims-auditor 감사 `조건부 승격`→6문장 확정 등재) switch overhead 재확인: device-level 상한 확립 + 진짜 기전은 prefill 생애주기 경계 — HE0 불변** | 입력 = `results/p1_gates/gate2/g2_*_agnostic_rep*.holb.jsonl` **20개**(agnostic `event_loop_pdmux`, 컨트롤러 미설정: `PDMUX_SLO_SCHED`·`R2_POLICY`·`STICKY` 전부 off) · 운영점(`disable_cuda_graph=false`·`enable_pdmux=true`·`disable_radix_cache=true`) · 전환 4,484 · `decode_bs` **1–23** · ★**green→green 전환 0건**(모든 adjust 경계에서 batch<18, idx2가 한 번도 선택 안 됨) · ★**모델≡노드≡job≡워크로드≡날짜가 전부 앨리어스**(Granite-4.0-h-micro-base@gpu41(job 875346)×10, Zamba2-2.7B@gpu42(job 875344)×10) — gate #13(두 노드에 같은 모델)과 **동형이 아니라 더 나쁘다** · `phase` 필터가 항등식이라 **워밍업(`WARMUP_MAIN=8`) 경계 포함** · 프로브 관측자 효과 **`UNDETERMINED`** · 건강도 20/20 통과. 재현 `promotion_metrics.py`(SHA `81c9d8a250ea5b06fed4f93bd810b089b272464301b50386f5a445e0ef133974`) → `PROMOTION_METRICS_2026-08-22.json`, 검사 14/14+변이 3/3, claims-auditor 독립 재계산 일치(근사). **문장 2(순서관계, 비식별 논증, 혼합 중앙값 사용 안 함)**: **`adjust_stream_groups()`가 실행됐으나 인덱스가 바뀌지 않은 경계**(n=2,039; 식별 = `stream_key` 불변 ∧ `decode_bs` 증가 — 이 arm에서 bs 증가는 **merge를 통해서만** 가능하고 merge는 `multiplexing_mixin.py:1240`에서 **무조건** adjust를 세운다, 코드 수준 검증 완료)의 decode 간극 중앙값 **1.81 ms** 는 **인덱스가 바뀐 두 부류 각각보다 크다** — `SW→PART` **1.41 ms**(n=2,101) · `SW→FULL` **0.88 ms**(n=2,233). ★**20/20 아티팩트에서 두 순서관계 모두 성립** (paired Δ 중앙 −0.40 ms [−0.42, −0.38] · −0.94 ms [−0.95, −0.92]). ⇒ ★**전환 경계의 간극 증가는 파티션 변경에 *유일하게* 귀속될 수 없다.** 가법성 없이 성립하는 것은 **이 순서관계뿐**이며 *"인덱스 변경 비용이 0"* 이라는 진술이 아니다. ⚠️**풀링 "전환 경계 1.35 ms"는 인용 금지** — 겹치지 않는 두 최빈값의 혼합이고 혼합비 48.5:51.5는 **구조적으로 고정**(모든 admission 뒤엔 merge)이라 **"20/20"조차 항등적**이다. **문장 4(생애주기, 거짓 이분법 제거)**: 이 arm에서 **전환 경계와 prefill 생애주기 경계는 같은 사건이다**(FULL→PART = admission, PART→FULL = merge 후 미재수락). 증분 크기를 정하는 것은 **인덱스가 바뀌었는가가 아니라 어떤 생애주기 사건이 일어났는가**다 — admission **+0.91** · merge **+0.45** · 둘 다이면서 인덱스 불변 **+1.29** · 요청 은퇴만 **+0.34**(전부 매칭 증분, 정상상태 대비). ⚠️위 네 부류가 간극을 늘리는 경계의 **전부라고 주장하지 않는다**. **문장 5(residency, ★술어 교체본)**: 엔진이 **분할 상태(target 74/34, idx 1)에 앉아 있는 동안의 decode forward 지속시간**은 무분할 상태(idx 3, plain 108 SM) 대비 **granite 1.53–1.66× · zamba2 1.73–1.94×** (`decode_bs` 매칭 후 granite 1.53–1.54 · zamba2 1.79–1.90). ★**두 군집은 겹치지 않고 모델≡노드≡job이 앨리어스이므로 풀링값(8.08→13.71 ms, 1.70×)은 인용 금지** [CS-OK] — ★**어느 아티팩트도 1.70을 내지 않는다**(매칭 후에도). ⚠️**SM 수 효과가 아니라 split-state 효과**다: PART 진입 조건이 `split_prefill_batch is not None` (`multiplexing_mixin.py:880-893`)이라 **prefill 동거가 구조적**이고(PART step 평균 `other_stream_fw_ms` **13.7–23.2 ms** vs FULL **0.2–0.6**), 74/34는 **target이지 realized 아님** (이 20개에 realized 텔레메트리 0건 — 정본 Stage 0 교훈 "pin은 realized로 검증"이 걸린다). ★**정본에 더하는 것**: C2는 *"prefill 16 SM 고정·예산 제약 없음·레버 존재만 확립"* 인 **등량곡선**인데, 이 값은 **예산 구속 프론티어(74+34=108)의 운영 서빙** 첫 관측이다 ⇒ **C2의 재진술이 아니다.** ⚠️단 **C2의 값과 대조 금지**(인용정지 (a)(b) 승계). ★**전환 귀속항과의 비교는 공통 분모로만**: residency 초과 **1.7–3.5 ms/step** vs 전환 귀속 상한 **≈0.001 ms/step** ⇒ **≈10³배**(파일별 1,616–2,984). *"두 자릿수 배수"·"82배"는 단위 불일치 산물이므로 쓰지 않는다.* ★방향은 정본 **§1-8·§1-17(positioning)** 과 일치, **HE0 불변**. ★**불변**: 성능 판정 0건 · HE0 불변 · 정책 순위 0건 · Gate 2 귀속 전진 0 · Gate 2-S 셀 1개 불변 · **C2 인용정지 (a)(b) 승계** · gate #13/#16 "닫았다" 금지 유지 · ★**"switch-cost 트랙을 닫았다" 금지**(닫힌 것은 *"인덱스 변경 자체가 비쌀 수 있다"* 가설뿐 — 컨트롤러 구동 전환 경로 · green→green 전환[0건 관측] · 포화 운영점은 미측정). ⚠️**금지**: 풀링값 `1.35`/`13.711`/`1.70×`를 물리량으로 인용 [CS-OK] · `s`를 2자리 이상으로 표기(`0.04`가 데이터가 지지하는 최대 정밀도) · `s≤0.04`를 layer-aware/§1-15(per-window 드레인) 논의로 이식 · 문장2+3을 **"전환은 공짜"**로 합성. 계보: **REFUTED된 것은 풀링 Δmed의 *인과 귀속*이고, 이 행은 같은 채널에서 층화·매칭해 다시 계산한 대조다**(원 문서 `STEP0_SWITCH_GAP_2026-08-22.md`의 헤드라인은 인용 금지 상태로 보존). 감사 판정서 `workspace/engine-port/results/kernel_mech/audit_{switch_cost,step0,promotion}_2026-08-22/VERDICT.md`. 상세 `workspace/engine-port/results/kernel_mech/PROMOTION_DRAFT_SWITCH_2026-08-22.md`(rev2, 확정 문구 출처) · `PROMOTION_METRICS_2026-08-22.json` |
| 35 | ★★**(2026-10-06, E2 sticky 대조 VESSL 재실행 r2 — claims-auditor 결과 감사, 死因 0, GPU 지출은 컨테이너 1.953 h, 새 성능 판정 0건) 등록 라벨은 기계적으로 `CONFIRMED`이나 Q1·기전 귀속은 `NOT-YET-SUPPORTED`** | **허용 문안(판정서 §9, 문자 그대로)**: "E2 sticky 대조 VESSL 재실행 Job `pdmux-e2-sticky-vessl-22c8c64-20261006020317`(A100 `GPU-a66f0fff`, 20/20 boot, 등록대로 집행, 라벨 바이트 재현)은 등록 라벨 R1 = `OFF_BASELINE_ABOVE_BAND`를 냈다(대조 arm 진술: a_r2/251 E-qcond 21.51% [20/93], a_r2/2630 25.93% [14/54]; ON 절은 양성 대조로 성립, Q1 미확립). R2는 a_r4·a_r2 모두 `LAMBDA_MOVES_DOWN`이다(a_r4 d̄ −0.905 req/s, CI[−0.912, −0.898], d/OFF −29.8…−30.3%; a_r2 d̄ −0.689, CI[−0.714, −0.669], −24.1…−25.9%; n=4, `--max-running-requests 48` 구속 achieved, 정지 rate 사다리라 정책 비교 아님). R3/R4/R4′/R5는 PASS, R4″는 `B_RESULT_AXIS_WITHIN`(n=2, 차이 없음 아님), P13은 byte-identical, UNRESOLVED 0이다. 1회차 중단 Job(`…20261004135228`, 10/20 boot, `ABORT_P3`, 라벨 0건) a_r4 d/OFF −29.25…−30.09%(4/4 음수)를 병기한다." **필수 병기(판정서 §9·§11)**: E2C-1(기전 둘)·E2C-21(a)(b)(c)(처치 시간의 86–89%가 prefill 유휴 구간)·E2C-10(48-구속 achieved, 시스템 용량 아님)·E2C-7(OFF→ON 순서 비대칭)·E2C-13·E2C-17·E2C-18·E2VC-1·E2VC-2(CPU)·E2VC-7/16(배너 19×…025 + 1×…021)·E2VC-12·E2VC-13·E2VC-14·E2VC-15·E2V-10 원 키. 신규 **E2VR-1**(라벨 존재가 P3 (ii)에 의존 — rev3 리터럴 P3였다면 boot 15에서 `ABORT_P3`·라벨 0건; (ii)는 이 Job 실행 전 등록), **E2VR-2**(R1 OFF 실패는 E-qcond 하나·작은 분모 54·93에서만, 같은 seed 4386 a_r2 OFF E-qcond가 네 측정에서 17.65–20.57%로 문턱 20.0을 가로지름 — seed·기판 속성으로 인용 금지), **E2VR-3**(두 VESSL Job 간 a_r4 achieved 수준 OFF +4.1%·ON +3.6% 이동, 원인 귀속 불가 — Job 내 paired 차분만 인용), **E2VR-4**(`cell_*.json`의 `snapshots`·`dropped_by_probe_filter`·`telemetry_span` 인용 금지), **E2VR-5**(n=4 CI<0 = 4/4 음수 = 정확 부호검정 단측 1/16, 'p<0.05 유의' 금지), **E2VR-6**(N2 승계 범위), **E2VR-7**(−4 토큰 이탈은 H1 필요조건 반례 1건일 뿐 H2 확정·1회차 H1 반증 아님), **E2VR-8**(a_r2 크기는 knee와 섞여 부호만 해석). **N2(3-a)가 가져갈 수 있는 것(E2VR-6)**: (a) 이 기판·이 트리·`pdmux_homog5`(5그룹, D44 = index 2)에서 `PDMUX_STICKY_PARTITION=1`이 서빙 중 배선되고 유지된다는 양성 대조 통과(P1 10/10 대 0/10, ON decode-busy idx2 E-cnt ≥99.64%·E-iter ≥99.64%·E-time ≥99.79%·E-qcond 100%, 세 셀 10 boot) (b) 부하 없는 greedy 6건 byte-identical (c) r2 러너 O1/O2 하 20 boot 포트 재시도 0과 P3 (ii) 실가동 사례(운영 사실). **가져갈 수 없는 것**: index 2/D44 밖({16,24,34})·6그룹 config로의 일반화, "≥99.6%"를 엔진 강제 집합 {0,2} 밖의 구속 충실도로 쓰는 것, 부하 중 정확성, sticky-ON achieved를 D별 용량·프로파일 값으로 쓰는 것, 단독 vs 동거 step 시간(DS-3), 수준값의 Job 간 이식. **불변 선언**: 게이트 #6(λ\*\_SLO / λ\*\_VESSL 정규화 격자 미등록)·λ0R-8(iii)(E2C-5: E2는 필요조건일 뿐 해소·약화하지 않음)·HE0·layer-type 死·정책 순위·Claim D/E(미검증)·P2 블로커 ②③·게이트 #13/#16·C2 인용정지 모두 불변. **새 성능 판정 0건.** **금지 문안 16건(판정서 §9, 존재만 등재)**: (1) Q1 확립·"ON≈100% ⇒ sticky 효과 실증" (2) "VESSL OFF가 KISTI OFF보다 D44를 더 점유"·"sticky 무의미" (3) "E-qcond를 빼면/bench-only면 `STICKY_REALIZES_A`" (4) "sticky는 처리량 30% 깎는다"·"D44 분할의 비용은 30%"·"sticky는 나쁘다/좋다" (5) "fixed-D44 용량(λ\*) ≈ 2.1 req/s"·"`LAMBDA_MOVES_DOWN` = 시스템 용량 하락" (6) a_r2·a_r4 |d| 차이를 용량-반응으로 읽기 (7) "shape B에서는 sticky 영향 없음"·shape A와 B를 같은 문장에서 비교 (8) "이번 Job이 1회차를 재현·대체·정정" (9) "E2가 λ0R-8(iii)을 해소/약화" (10) "P3가 두 arm의 KV 풀 같음 확인"·"O1–O4(O4)가 −3 토큰·H1 해결/배제"·"H2 확정"·"H1 반증" (11) "포트 충돌 위험 제거" (12) "R4 PASS ⇒ 순서·드리프트 없음" (13) "R5 PASS ⇒ R1 추정량 seed 간 재현" (14) VESSL Job 간 또는 KISTI와의 수준값 비교·결합 (15) `cell_*.json`의 `snapshots`·`dropped_by_probe_filter`·`telemetry_span` 인용 (16) "P13 ⇒ 부하 중 또는 다른 분할에서 sticky 정확성". 원자료 `workspace/engine-port/results/r2_eval/e2_sticky_vessl/e2v_pdmux-e2-sticky-vessl-22c8c64-20261006020317/`, 결과 문서 `RESULT_e2_vessl_r2_2026-10-06.md`(★감사 대조 배너 부착, 同 디렉터리). 감사 시점 HEAD `a4b0c2e`. |
| 36 | ★★**(2026-10-06, N3(게이트 #6 SLO 용량) shape B 3회차 rev6 — claims-auditor 결과 감사, 死因 0, GPU 지출은 VESSL 컨테이너 3.838 h, 새 성능 판정 0건) 등록 라벨은 기계적으로 `CONFIRMED`이나 '용량 0.15 req/s' 단독 인용은 `REFUTED`, 예산 예보 `REFUTED`, 게이트 #6은 부분 측정·미닫힘** | **허용 문안(판정서 §9, 문자 그대로)**: "N3 shape B 3회차 Job `pdmux-n3-capacity-38ed3f4-20261006092813`(VESSL A100-SXM4-80GB `GPU-c36b3c0c-d3dc-55d4-ec0f-f171016325b9`, 사전등록 rev6 봉인 `38ed3f4`, 43/48 boot 완료 — 예산 입장 규칙으로 round 4 seed 4589의 0.53·0.61·0.69·0.77과 floor_tail 미시도, 등록 예산 예보[보통 48/48] 실패; 라벨 바이트 재현)은 target-D44 sticky-OFF B1의 λ\*\_SLO(k=3) — shape B(8192/64), 라벨 `CAPACITY_BRACKETED_3`, 구간 [0.15, 0.22) req/s(절대), seed 짝 bootstrap 95% [0.15, 0.22](짝 seed n=3; 라벨 n=4), T_3 = 3 × floor = 2.715 s(floor 0.905 s, 같은 Job 첫 블록, rev6 실현 증거 판정 유효), ITL SLO 50 ms, attainment ≥ 90%(0.15: 73/80 = 0.9125, 0.22: 75/88 = 0.852 — 2요청 여유, 두 셀 모두 등록 절벽 구간 안) — 을 냈다. 구속 설정: cap 48 = mamba 48, `max_prefill_tokens` 16384, `max_total_num_tokens` 2,721,290(43 boot 동일). 용량 셀 실현 분할(쌍 (64,44), A2 규약, seed 범위): E-cnt 13.8–18.8% / E-time 23.8–31.2% / E-iter 15.7–20.9% / E-qcond 80–100%, W-idx (0,108) 0.82–0.84·(108,0) 0.10–0.11·(64,44) 0.05–0.07, X-tok 19.5–27.4%, dropped_events 0 — D44 측정이 아니다. 정상성 S1–S3 `STATIONARY`, 관측자 `OBSERVER_OK`(rate 0.30 한 점), CG2 PASS, bench 창 power cap 노출 13.4–13.7%. k=5·k=10은 `UNRESOLVED_N_BELOW_4`(missing_at 0.53, n=3 — 예산 미시도로 인한 측정 부족이며 '용량 없음'·'구별 불가'가 아니다). best static 판정 아님. 게이트 #6은 닫히지 않는다(shape A 미실행, k=5/10 미해결, 5-a 전제 미판정)." **필수 병기(판정서 §9·§11)**: N3C-1·2·5·7·8·10·11·12·13·14·15·17·20·21·22·29·30·31, DS-1·DS-4, N3VR-1…11. 신규 N3VR 요지 — **N3VR-1**(k=3 하단 0.15는 80요청 중 2건 여유 — 73/80 = 0.9125, 71/80이면 0.10; 짝 seed 3개가 정확히 18/20 동률, 용량 셀 0.15·실패 셀 0.22 모두 등록 절벽 구간 안 — '0.15 req/s' 단독·견고 용량 인용·5-a 헤드라인 비교점 사용 금지) **N3VR-2**(T 견고성은 균일 T 변화 [2.371, 3.140) s[floor −12.7…+15.7%]에 대한 것일 뿐 개별 요청 지연 사건[단일 토큰 간격 최대 1.37 s, cgroup 쓰로틀 bench 창당 7–10회]에 대한 견고성이 아님) **N3VR-3**(버스트 실현 조건부 — ≤0.22 실패 22건 중 20건이 도착 순서 전반, 반분 진단 0.10/0.30[등록 아님]; S2는 후반 악화만 발화해 STATIONARY ≠ 초기 집중 부재) **N3VR-4**(예산 예보 실패 — 실측 43/48; grid/obs unit 입장→다음 입장 중앙 293 s, bench 밖 부대비용 중앙 170 s[상수 121.0 s, +40%], bench 중앙 +22 s, preflight 224 s[허용 600 s]; §8-7 프로브는 boot 벽시계만 쟀다; 라벨 오염 0) **N3VR-5**(k=5/10 `UNRESOLVED_N_BELOW_4`는 seed 4589 × 0.53–0.77 결측 = 측정 부족; 감사 산술[라벨 아님]: k=5는 결측 셀이 첫 실패 위치를 못 바꿈[상한 0.877], k=10은 결측 셀이 용량을 0.45–0.69 사이 어디로든 정함; 기술 곡선 k∈[5,25] 81점 전부 미해결) **N3VR-6**(재개 = Job 혼합; 이전 Job 디렉터리 보존 미확인) **N3VR-7**(입장 라벨 경쟁이 이 Job ON boot 37개 중 36개의 warm-up span_seq 6에 나타남, 2회차도 span_seq 6 — 원인·위치 고정 미확정; 2회차 진단 어림 '1/28·≈40%'는 틀림) **N3VR-8**(`OBSERVER_OK`는 rate 0.30 한 점, ITL CI 하한 −0.07%; power cap 노출 0.15 13.4–13.7%·0.22 16.3–18.7%; cgroup quota 11 CPU; floor_tail 미시도 — 판정 입력 아님·병기만) **N3VR-9**(용량 셀 E-time 23.8–31.2%, 벽시계 W-idx (64,44) 5.3–7.3% — D44 측정 아님) **N3VR-10**(F-B2 `HELD`는 요청별 ITL p95 > 50 ms 0건일 뿐; 0.10–0.15 셀에서 단일 토큰 간격 > 100 ms 요청이 rate당 3–5개, 최대 1,372 ms) **N3VR-11**(CI [0.15, 0.22]는 짝 seed 3개[교집합]로 계산, 라벨은 n=4; 재표집 공간 35개). **결과 감사 정정(§10)**: 결과 감사 정정 R-1…R-3(§10): R-1 '유닛당 ≈285 s'는 입장→종료 중앙 285.5 s이고 예산 회계 단위인 입장→다음 입장은 중앙 293 s(평균 307.7 s)다; R-2 `entry_label_off` 1건은 floor_head boot 기준이고 Job 전체 ON boot에서는 36/37이다; R-3 0.15 attainment CI [0.9, 0.9]는 짝 seed 3개가 모두 정확히 18/20이라 생긴 퇴화 구간이다. **불변 선언**: 게이트 #6(부분 측정·미닫힘)·λ0R-8(iii)(E2C-5)·HE0·layer-type 死·정책 순위·Claim D/E(미검증)·P2 블로커 ②③·게이트 #13/#16·C2 인용정지 모두 불변. **새 성능 판정 0건.** **금지 문안 17항목(판정서 §9, 문자 그대로)**: (1) "게이트 #6을 닫았다 / 해소했다 / 충족했다"(N3C-1, §14). "N3 B 완료"를 게이트 상태 변경으로 쓰는 것. (2) "N3 B1 용량 = 0.15 req/s", "λ\*\_SLO(B) = 0.15"(구간·CI·T_K·병기 없는 단독 수치, 0.15를 견고한 용량으로 쓰는 것). "D44 용량", "D44에서의 SLO 용량"(조항 2, DS-1). (3) "k=5/k=10 용량 없음", "k=5/10에서 구별 불가", "k=5 용량 0.45", "k=10 용량 ≈ 0.69"(n=3 값이나 감사 산술을 라벨로 쓰는 것, 게이트 #21). (4) "VESSL λ\*\_SLO를 KISTI에 이식/비교", "λ\*\_SLO(3) ≈ 0.22 × λ\*(B)"류 비율 표현(DS-4, LV-3(c)), 기판 간 풀링. (5) "best static", "B1이 최적", "N3가 정책/D를 비교했다"(조항 10). (6) "floor 0.905 s = 2회차 0.907 s 재현", "같은 GPU라서 floor가 재현됐다"(N3C-28). (7) "입장 라벨 경쟁 발생률은 1/28 / 36/37", "경쟁은 드물다", "rev5였어도 ~40% 통과", "floor는 이 정지에 면역이다"(N3C-31, N3VR-7). (8) "rev6는 floor 값을 바꾸지 않는 순수 라벨 수리다"(N3C-30), "`prefill_span_end.stream_idx == 0`이므로 (108,0)에서 실현"(N3C-29). (9) "PHASE_EVENTS는 결과에 영향이 없다"(OBSERVER_OK의 확대, N3C-6 형식), "CG2 ⇒ 부하 중 출력 동치"(N3C-10). (10) "ITL은 무관하다 / decode는 멈추지 않는다"(F-B2·`ITL_BOUND` false의 확대, N3C-17, N3VR-10). (11) "결측 셀을 재개 Job으로 채우면 같은 Job 결과가 된다", 재개 셀을 `RESUMED_UNITS.tsv`·노드 병기 없이 라벨에 넣는 것(§8-4, #11, E2VR-3). (12) "예산 모형이 보수적이었다 / 최악 코너가 상한이었다"(§8-3·§8-7 예보 실패), "6그룹 프로브가 예산 상수를 검증했다". (13) "N3가 STATIONARY를 확인했으므로 초기 과도가 없다"(N3VR-3). (14) "bridge가 새 config와 homog5가 같은 arm임을 보였다"(§4-2). bridge achieved 0.6891/0.6903은 λ0 VESSL n=4 0.6901–0.6910 옆의 기술값일 뿐이다. (15) "O1–O4가 토큰 이탈을 해결했다"(N3C-21 — '이 Job에서는 이탈이 관측되지 않았다'만 허용), "P3가 boot 간 KV 풀이 같음을 확인했다"(N3C-22). (16) shape A·B 용량 크기 비교, 길이 정규화 비교(P-6). N3 셀을 5-a/5-b arm 비교 짝으로 쓰는 것(N3C-4). (17) N3C-1…33의 각 금지 문안 전부(승계, 이 판정서가 완화하지 않는다). 원자료·경로: `workspace/engine-port/results/n3_capacity/n3b_pdmux-n3-capacity-38ed3f4-20261006092813/`, 결과 문서 `RESULT_n3_B_r3_2026-10-06.md`(★감사 대조 배너 부착·저촉 0). 감사 기준 HEAD `0c7b3b8`, 등록 봉인 `38ed3f4`. |
| 37 | ★★**(2026-10-08, N3(게이트 #6 SLO 용량) shape B 4회차 rev7 — claims-auditor 결과 감사, 死因 0, GPU 지출은 VESSL 컨테이너 3.409 h, 새 성능 판정 0건) 등록 라벨 3개는 기계적으로 `CONFIRMED`이나 관측자 `OBSERVER_FAIL`·k=5/10 용량 셀 `UNSTABLE`(크기 인용 불가)·3회차와의 일치는 재현 아님(Job 효과)·게이트 #6은 부분 측정·미닫힘** | **허용 문안(판정서 §9, 문자 그대로)**: "PHASE_EVENTS ON 조건에서, N3 shape B 4회차 Job `pdmux-n3-capacity-93c3cca-20261007064124`(VESSL A100-SXM4-80GB `GPU-024bced7-ac00-f2b7-26dc-7e3af26d64dc` — 3회차와 다른 GPU, 사전등록 rev7 봉인 `93c3cca`, 48/48 boot 완료·결측 0, 라벨 바이트 재현)은 target-D44 sticky-OFF B1의 λ\*\_SLO(k) — shape B(8192/64), ITL SLO 50 ms, attainment ≥ 90%, T_k = k × floor(floor 0.9067 s, 같은 Job 첫 블록, rev7+W5:length 판정 유효; T_3 = 2.720 s, T_5 = 4.533 s, T_10 = 9.067 s) — 을 냈다: k=3 `CAPACITY_BRACKETED_3` 구간 [0.15, 0.22) req/s(절대), seed 짝 bootstrap 95% [0.15, 0.30](n=4), attainment 0.15: 78/80 = 0.975 · 0.22: 79/88 = 0.898(실패 셀이 1요청 차로 실패), 용량 셀 정상성 `STATIONARY`; k=5 `CAPACITY_BRACKETED_5` 구간 [0.45, 0.53), bootstrap [0.45, 0.53], 용량 셀 `UNSTABLE`(크기 인용 불가, 절벽 구간 안); k=10 `CAPACITY_BRACKETED_10` 구간 [0.69, 0.77), bootstrap [0.69, 0.69], 용량 셀 `UNSTABLE`(크기 인용 불가, 절벽 구간 안, 100 s 창 측정). 구속 설정: cap 48 = mamba 48, `max_prefill_tokens` 16384, `max_total_num_tokens` 2,721,290(47 boot; 비채점 bridge 1 boot 2,721,287, P3 (ii) 허용오차 통과). 용량 셀 실현 분할(쌍 (64,44), A2 규약, seed 범위, 관측자 효과 미검증 하 기술값): k=3(0.15) E-cnt 13.8–17.0% / E-time 23.8–29.3% / E-iter 15.3–19.2% / E-qcond 66.7–100%, W-idx (0,108) 0.83–0.85·(108,0) 0.10–0.11·(64,44) 0.04–0.07, X-tok 19.5–27.3%; k=5(0.45) E-time 59.2–67.0%, W-idx (64,44) 0.39–0.43; k=10(0.69) E-time 86.9–91.0%, W-idx (64,44) 0.85–0.93; dropped_events 0 — 어느 k에서도 D44 측정이 아니며 용량 셀의 실현 혼합은 k마다 다르다. 관측자 `OBSERVER_FAIL`(rate 0.30, TTFT +0.41% [+0.05, +0.84], ITL −0.72% [−1.53, +0.13]), CG2 PASS, bench 창 power cap 노출 0.15: 11.5–12.5%·0.45: 31.1–38.3%·0.69: 42.1–47.4%. 3회차 Job과는 Job 단위로만 나란히 적는다(같은 seed 공통 격자 36셀에서 이 Job의 통과 수가 모든 k에서 36/36 셀 ≥ 3회차 — Job 효과 존재, 기전 미확정). best static 판정 아님. 게이트 #6은 닫히지 않는다(shape A 미실행, 5-a 전제 미판정, k=5/10 크기 인용 불가, OBSERVER_FAIL, Job n=1)." **필수 병기**: 등록 caveat N3C-1·2·5·7·8·10·11·12·13·14·15·17·20·21·22·29·30·31·34·35·36·37·38·39·40·41, DS-1·DS-4; 3회차 caveat 중 구조 문장만 승계 N3VR-3(같은 seed는 rate 간 척도 변환, S2는 후반 악화만 발화)·N3VR-6(재개 = Job 혼합)·N3VR-11(n=4 재표집 공간 35개), 3회차 수치(N3VR-1·2·4·5·7·8·9·10)는 3회차 행에만; 아래 N3VR-12…20. **신규 caveat(판정서 §11, 문자 그대로)**: **N3VR-12 (관측자 FAIL)**: "이 Job의 관측자 판정은 `OBSERVER_FAIL`이다(rate 0.30, n=4: TTFT p50 +0.41% [+0.05%, +0.84%] — seed별 +1.02/+0.33/+0.31/−0.04%; ITL −0.72% [−1.53%, +0.13%]). 크기는 ±3% 허용 안이지만 CI가 0을 포함하지 않아 등록 조건을 어겼다. 따라서 이 Job의 모든 N3 인용은 'PHASE_EVENTS ON 조건에서'로 시작하고, 실현 분할 수치는 '관측자 효과 미검증 하 기술값'이다. 'PHASE_EVENTS 무영향', '관측자 OK', 'PHASE_EVENTS가 TTFT를 0.4% 늘린다'로 쓰지 않는다." **N3VR-13 (k=3 실패 셀 1요청 경계)**: "k=3 라벨의 상단은 1요청에 걸려 있다. 0.22는 79/88 = 0.898이라 1건만 더 통과했으면 용량이 0.22가 됐다(0.30은 103/120 = 0.858로 실패). bootstrap 95%는 [0.15, 0.30]이다. leave-one-seed-out 4종 중 2종이 0.22다(진단). 용량 셀 0.15(78/80 = 0.975)는 절벽 구간 Z_B1(3) 상한 0.97보다 1요청 위다. T_3 = 3 × floor는 '앞선 prefill 약 2개 뒤에서 기다린 요청' TTFT 모드(≥ 2.778 s) 바로 아래 빈 띠에 놓여 있어, 균일 T 변화에는 견고하나(floor ×0.783…×1.064) 요청 수에는 이산적이다. '0.15 req/s'를 견고한 용량으로 인용하지 않는다." **N3VR-14 (k=5 UNSTABLE = 단일 seed 중앙값 모드 전환)**: "k=5 용량 셀 0.45의 `UNSTABLE`은 S1(1.80 > 1.7) 단독 발화다. 원인은 seed 2084(S1 3.90; 다른 seed 1.17/1.04/1.08) 하나다. 그 seed의 첫 1/3 15요청 중 정확히 8개가 floor 모드(0.89 s)라 중앙값이 모드 경계에 앉았다. 1요청만 달랐으면 평균 S1이 1.35가 되어 `STATIONARY`였다(진단). 같은 seed가 3회차에서도 3.85였고 이 seed의 후반 도착이 조밀하므로(도착 간격 0.84/λ vs 전반 1.09/λ), 이는 서버 drift가 아니라 seed 도착 실현의 성질이다. 그래도 등록 규칙상 크기는 인용하지 않는다. '0.45에서 서버가 비정상', 'seed 인공물이므로 크기 인용 가능'으로 쓰지 않는다." **N3VR-15 (k=10 유한 창)**: "k=10 용량 셀 0.69의 `UNSTABLE`은 S1(1.92; seed 4개 중 3개 > 1.7) 발화이고, TTFT 사분위 중앙값이 창 안에서 오른다(예: 2.32→5.00→8.14→7.11 s, 1.97→4.26→5.80→7.65 s). 도착 밀도로는 설명되지 않는다(seed 2084 후반은 오히려 성김). 빈 시스템 출발 후 100 s 창(N = 69) 안의 부하 누적과 일치한다(기전은 `PLAUSIBLE`, 미측정). 따라서 k=10 라벨은 약 100 s 창의 attainment이며 정상 상태 용량이 아니다. 라벨·구간만 쓴다." **N3VR-16 (k별 실현 혼합)**: "용량 셀의 벽시계 (64,44) 점유는 k=3(0.15) 0.04–0.07, k=5(0.45) 0.39–0.43, k=10(0.69) 0.85–0.93이다(E-time 23.8–29.3 / 59.2–67.0 / 86.9–91.0%). λ\*\_SLO(k) 곡선은 한 분할의 곡선이 아니라 서로 다른 실현 혼합에서 잰 값의 나열이다. 어느 k도 D44 측정이 아니다(k=10에서도 다른 쌍 7–15%, 명명 규칙 DS-1, 관측자 효과 미검증)." **N3VR-17 (Job 효과)**: "3회차(GPU `c36b3c0c`)와 4회차(GPU `024bced7`)는 같은 seed라 도착열이 같다. 공통 격자 36셀에서 4회차 통과 수가 모든 k에서 36/36 셀 ≥ 3회차였고(k=3: 26셀 >, 10셀 =, 0셀 <), TTFT p50은 36/36 셀에서 낮았다(중앙 비 0.985, 최소 0.634). floor는 4회차가 +0.19%라 floor 차로 설명되지 않는다. 같은 Job 차이로 boot 104 → 52 s, 단일 토큰 간격 > 100 ms 요청 rate당 3–14개 → 전체 1개, warm-up 입장 라벨 경쟁 36/37 → 0/42가 함께 관측됐고 기전은 미확정이다. 두 Job의 k=3 라벨 일치는 이 방향성 Job 효과 아래에서 1요청 차로 생긴 일치이며 재현이 아니다. Job이 다른 arm 비교는 이 크기의 교락을 지므로 5-a는 같은 Job 안에서만 비교한다." **N3VR-18 (예산 예보 — Job 간 첫 관측)**: "rev7 보통 코너 예보(48/48)는 맞았으나 크기는 과대예보였다. grid/obs unit 입장→다음 입장 중앙은 234 s(3회차 293 s), bench 밖 부대비용 중앙은 112 s(상수 170 s, −34%), boot 중앙은 52 s(3회차 104 s), 예측 컨테이너 약 4.24 h에 대해 실측 3.409 h였다. 이것은 다른 GPU에서의 첫 예보 대조(n=1)이며 Job 간 unit 벽시계 변동이 ±20% 규모일 수 있음을 보인다. '예보 검증', '모형이 보수적이라 안전'으로 쓰지 않는다." **N3VR-19 (P3 (ii) 의존)**: "비채점 OFF bridge boot `br_b_r3_4386` 1개(CG2 비교 대상과 같은 boot)의 `max_total_num_tokens`가 2,721,287로, 나머지 47 boot의 2,721,290과 다르다(rel 1.1e-6). P3 (ii) 허용오차(1e-4)로 통과했다. rev3의 엄격 P3였다면 2번째 boot에서 중단돼 라벨이 없었다. 이 Job의 라벨 존재는 rev4 (ii) 결정에 의존한다(E2VR-1과 같은 형식). '토큰 48/48 동일'로 쓰지 않는다." **N3VR-20 (floor·W-5 범위)**: "floor 첫 간격 1018.5 ms는 bench 창 안의 bench_serving 시험 요청(span 12) 뒤 1 s 대기다. W-5 길이 gap은 0.875 s였고, 시험 요청이 마지막 16 span에 섞였다면 −1.440 s로 거부됐을 것이다. W-5가 지키는 것은 span↔floor 요청 대응(실현 증거 입력)이며 floor 값 자체(클라이언트 TTFT 중앙값)는 구조상 시험 요청을 포함하지 않는다. floor 0.9067 s는 3회차 0.9050 s보다 +0.19%이고(다른 GPU), floor_tail은 head 대비 −1.34%(진단)다. 'floor 재현', 'W-5가 floor 값을 보호했다'로 쓰지 않는다." **결과 감사 정정(§10)**: **R-1** "관측기 ITL OK(TTFT 미확인)"는 틀림 — 등록 판정 **`OBSERVER_FAIL`**(`N3_RESULT.json` `observer.verdict`, `target.log` "observer: OBSERVER_FAIL"), TTFT CI [+0.05%, +0.84%] 0 미포함. 등록 결과("PHASE_EVENTS ON 조건에서" 접두, 분할 수치 = 관측자 효과 미검증 하 기술값)가 Job 전체에 적용. **R-2** k=3 bootstrap 누락 — **[0.15, 0.30]**(3회차 [0.15, 0.22]보다 넓음); k=5 [0.45, 0.53], k=10 [0.69, 0.69]. **R-3** "throttle 22887/122209"는 컨테이너 전 구간 비율(유휴·부팅 포함). 인용 항목은 bench 창 노출(§5). **R-4** "남은 4315 s"는 `remaining_at_loop_end_s`, 분석 뒤 `N3_DONE remaining_s`는 4228 s. **R-5** "P3 PASS"에 토큰 distinct 2(1 boot 2,721,287)가 숨어 있음(N3VR-19). **불변 선언**: 게이트 #6(부분 측정, 미닫힘)·λ0R-8(iii)·HE0·layer-type 死·정책 순위·Claim D/E(미검증)·P2 블로커 ②③·게이트 #13/#16·C2 인용정지 모두 불변. **새 성능 판정 0건.** **금지 문안 18항목(판정서 §9, 문자 그대로)**: (1) "게이트 #6을 닫았다/해소했다/충족했다", "N3 B 완료 ⇒ 게이트 #6 B 해결", "shape B는 끝났다"를 게이트 상태로(N3C-1, §14). (2) "λ\*\_SLO(B, k=3) = 0.15", "용량 0.15 req/s", "k=5 용량 0.45", "k=10 용량 0.69"(구간·CI·T_K·병기 없는 단독 수치). "D44 용량", "D44에서의 SLO 용량". "k=10에서는 D44가 89%라 D44 용량이다"(DS-1). (3) k=5·k=10 용량 셀 attainment·TTFT 크기 인용(171/180, 263/276, 0.95, 0.953, 그 셀 TTFT 분위수 등 — §5-3). "UNSTABLE은 seed 인공물이므로 크기 인용 가능". (4) "3회차 k=3이 재현됐다/두 Job에서 견고하다/다른 GPU에서도 같다"(rev7 감사 §4 금지 6, N3C-41, N3VR-17). "4회차가 3회차를 정정/대체한다". (5) 3회차와 4회차 셀의 pooled attainment·bootstrap·곡선 결합, "3회차 k=3 + 4회차 k=5/10" 단일 곡선, "8 seed", "91 셀"(N3C-41). (6) "4회차가 3회차 k=5/10 결측을 메웠다/3회차 k=10은 0.69였다/3회차 감사 산술(0.877, 0.45–0.69)이 검증됐다"(Job 혼합, #11). (7) "관측자 효과 OK/ITL OK이므로 관측자 무영향/PHASE_EVENTS 무영향"(등록 판정 `OBSERVER_FAIL`). 반대로 "PHASE_EVENTS가 TTFT를 0.4% 늘린다"를 발견으로(n=4, CI 경계 효과). (8) "floor 0.9067 s = 3회차 0.905 s 재현", "floor가 GPU 간에 안정하다"(N3C-28 확장). "W-5가 floor 값을 보호했다". (9) "입장 라벨 경쟁이 해소/수리됐다", "경쟁 발생률 0/42", "경쟁은 3회차 GPU 결함이다"(N3VR-7·17). (10) "decode는 멈추지 않는다/단일 토큰 정지가 없다"(이 Job 1건, 3회차 다수 — Job 의존, N3C-17). "3회차 정지는 노드 결함이었다". (11) "rev7 예산 모형이 검증됐다/정확했다/보수적이라 안전하다", "17,100 s면 Job 간 변동을 덮는다"(N3C-34·35, N3VR-18). (12) "P3가 boot 간 KV 풀 동일을 확인했다", "토큰 48/48 동일"(N3C-22, N3VR-19). (13) "k=10 용량은 정상 상태 용량이다", "더 긴 창에서도 0.69가 유지된다"(N3VR-15). (14) "STATIONARY이므로 초기 과도가 없다"(N3VR-3). "0.45에서 서버가 비정상이었다"(N3VR-14). (15) "λ\*\_SLO(10) ≈ λ\*(B)", "k=10 용량은 λ\* 근처"류 비율·대조(DS-4, LV-3(c)). VESSL λ\*\_SLO를 KISTI에 이식·비교, 기판 간 풀링. (16) "best static", "B1이 최적", "N3가 정책/D를 비교했다"(조항 10). shape A·B 용량 크기 비교, 길이 정규화, N3 셀을 5-a/5-b 비교 짝으로(N3C-4). (17) "bridge가 새 config와 homog5가 같은 arm임을 보였다"(§4-2). bridge achieved 0.6912/0.6908은 기술값. (18) N3C-1…41과 3회차 금지 17항목 전부(승계, 이 판정서가 완화하지 않음). 원자료·경로: `workspace/engine-port/results/n3_capacity/n3b_pdmux-n3-capacity-93c3cca-20261007064124/`, 결과 감사 `VERDICT_result_n3_B_r4_2026-10-08.md`(rev7 봉인 `93c3cca`, 제출 `f8414f5`, 회수 `b28676c`, 감사 `02a6431`), 결과 문서 `RESULT_*` 미작성. |
| 38 | ★★**(2026-10-13, N2(3-a) Job-EA(E-α 동거 측정) `pdmux-n2-static-grid-7e09cc3-20261013022149` — result-analyst 독립 재집계[커밋 `074d1d5`] + claims-auditor 결과 감사[`fa454c4`, 死因 0], GPU 지출은 VESSL 컨테이너 1.893 h, **성분 측정 결과 감사이며 새 성능·정책 판정 0건**) 등록 라벨은 기계적 `CONFIRMED(scoped)`(ρ_off·ρ_on 8/8 `COLOC_SLOWER_GE3`, `COLOAD_NOT_JOINED`, `DS3_MISMATCH_OBSERVED_8`, `NEG_CONTROL_EA_HELD`, 예보 6건 HELD)이나 ρ ≈ 1.16의 크기는 '동거 + 전력 한도 클럭 하락' 합성값이고 전력 무관 간섭 크기는 `NOT-YET-SUPPORTED`** (적체 영역 측정, 8k 프롬프트·예산 65536의 8층 혼합 span; 2026-10-29 범위 정정, 감사 r1 #12) | **허용 문안(판정서 `workspace/engine-port/results/n2_static_grid/VERDICT_result_n2_ea_7e09cc3_2026-10-13.md` §6, 문자 그대로)**: (P) "Job-EA의 C 창(64/64)은 GPU SW power cap 아래(SM 1325–1361 MHz, 20 ms 평균 371–382 W, 한도 400 W)였고, A1·A2 창(128/128)은 cap 밖(1410 MHz)이었다. ρ의 분자만 이 클럭 하락에 노출됐다." · (A) "이 Job(VESSL A100-SXM4-80GB `GPU-3be4c7da…`, 기본 power limit 400 W)의 E-α 8셀에서, 지속 prefill backlog와 동거한 decode step 시간(S-per 중앙값)은 같은 ctx의 sticky ON 단독보다 ln ρ_off 0.120–0.164(ρ ≈ 1.13–1.18, 셀 평균 1.15–1.17)만큼 길었다. 이 값은 동거와 그에 동반된 전력 한도 클럭 하락(C 창 64/64 cap 노출)의 합성값이며, 두 성분은 분리되지 않았다." · (B) "SM 클럭에 대한 탄성 ≤ 1과 HBM 클럭 불변을 가정하고(메모리 클럭은 미기록), 창별 실측 클럭 하락을 전부 빼도 64/64 짝의 ln ρ는 ln 1.03을 넘었다(최소 0.069). `COLOC_SLOWER_GE3`의 존재는 클럭 성분만으로 설명되지 않는다. 이 문장은 크기 진술이 아니다." · (C) "C 창의 증가분은 호스트 간격(중앙 +0.29 ms)이 아니라 decode 발사부터 decode stream 동기화까지의 구간에 있었다. prefill 발사 iteration과 완료 대기 iteration의 S-per는 같았다(ln 비 중앙 −0.0004). 동거 창의 decode bs는 W_co 전체에서 b였다(S2). 8셀 안에서 D·b·c 주변 ln ρ 차는 모두 ln 1.03 미만이었다(기술값, 등록 판정량 아님)." · (D) "측정 성립 E-α 복제 64개 중 0개에서 서명 JOINED가 나왔다(S3 736/736 = b + n_done). `max_new_tokens = 1` co-load 요청이 decode iteration에 참여하지 않았다는 코드 독해와 일치한다." / "`DS3_MISMATCH_OBSERVED_8` — E-α 8셀 밖의 동거 대표성은 미검증이다." / "`NEG_CONTROL_EA_HELD`(n 64, OFF A1·A2 idx5 최솟값 1.0)." · (K) "K·C·κ\* 요구는 rev14 등록값 그대로이며 노출 뒤에도 바뀌지 않았다(N2C-87·N2C-98 병기)." · E-α 셀 라벨 문장은 §16-1 틀을 `N2_EA_LABELS.txt` 값으로 채운 8개 + (P) + §16-2 필수 병기(N2C-87·89, NEG_CONTROL_EA, K·κ\*·ctx_mid(C)·정지 수, Job 이름·GPU UUID)로만 쓴다. · ★**판정 요지**: 클럭 성분을 등록 가정 밖 최대로 빼도 64/64 짝 > ln 1.03(최소 0.069) — 라벨 존재는 클럭만으로 설명되지 않음(크기 진술 아님); "ρ ≈ 1.16 = 동거 간섭 크기"는 (a) 합성 감속 `CONFIRMED(scoped)` / (b) 전력 무관 간섭 크기 `NOT-YET-SUPPORTED`로 분리(C 창 64/64 SW power cap 아래·A1/A2 128/128 cap 밖, 처치와 완전 공변, 외부 오염 아님); "ρ는 D·b·c에 무관"은 `NOT-YET-SUPPORTED`("prefill 진행량 5배" 프레이밍 `REFUTED`); 고정 호스트 오버헤드·prefill 발사 비용·batch 합류 가설은 `REFUTED/CONFIRMED(scoped)` 배제; 반전 시험 8종 라벨 불변. **금지 32–42(전문 판정서 §7·`PROJECT_STATUS.md` (a⁶))**: "ρ ≈ 1.16은 동거 간섭의 크기다"(cap 병기 없이)·"클럭 성분은 ln ρ의 1/3"·"전력 무관 간섭 ρ ≈ 1.105"·"power cap은 측정 오염"·"ρ는 D·b·c(prefill 강도)에 무관/불변"을 발견으로·"prefill 진행량 5배에도 ρ 동일"·ρ에서 static·d_min·정책·재배분 경계·굶김 연쇄·HE0 원인 도출·"단독 프로파일 × 1.16 보정"·"cap 밖 iteration에서도 같으므로 클럭 성분은 0"·이 Job의 수치를 Job-PROFILE·다른 VESSL Job·KISTI와 비교·결합·"`-lgc`로 클럭 고정 대조"를 VESSL 계획으로. **caveat N2C-102…108**(판정서 §8), 블라인드 노출 N2C-87·98 병기, "K·C·κ\*는 데이터 보기 전에 정한 상수" 서술 금지. **불변**: 게이트 #6·HE0·layer-type 死·정책 순위·Claim D/E·기여 2 등급·gate #13/#16·C2 인용정지; N2(3-a)는 미완결(N2C-10). 이 ρ를 "동적 제어가 진 이유"·"switch/동거 오버헤드"로 쓰지 않는다(HE0 원인은 positioning·entanglement). 근거 `workspace/engine-port/results/n2_static_grid/{VERDICT_result_n2_ea_7e09cc3_2026-10-13.md, RESULT_n2_ea_7e09cc3_2026-10-13.md}`. ★공시 추가(2026-10-21): 합성 성분 목록에 '부하 의존 관측자 비용(미분리)' — 본 파일 끝 §8. |

**실전 권고**: **peak decode 부하 기준 decode-heavy static split 고정**(이 워크로드선 d44급). 동적 불요 — **관대(3s)·tight(chat 300ms) SLO 양쪽에서 확정**(§1-7·§1-17). ★**2026-10-02 범위축소(사용자 승인)**: "decode-heavy"는 격자(16–54 SM) 상대 라벨이다 — d44에서도 prefill이 SM 다수(64/108)를 받으며, "decode-heavy"가 "decode에 SM 다수 할당"을 뜻하지 않는다(근거 D-7). SLO 양쪽 "확정"도 시험한 두 SLO 점(3s/60ms; chat 300/50ms@rate8, 절벽 대역) 범위로 읽는다(D-2, §1-17 참조). ★범위 정정(2026-10-29 범위 정정, 감사 r1 #8): 이 권고는 비sticky SGLang PD-mux 루프(decode-only·prefill-only 구간은 전 SM 복귀)에서 decode-heavy static 라벨의 과다공급 비용이 동거 구간에만 생기는 구조에 묶인다. 라벨은 목표 D이지 실현 할당이 아니다(결정 49). 기본값은 결정 40/43대로 Nano에서 재결정한다.
**게이트를 굳이 쓴다면**: 수동 튜닝 없이 안전한 static을 자동으로 찾는 **auto-tuner**로서만 값어치(최적에 미달; tight SLO선 trap 억제로 bind보다 낫지만 여전히 static 미달).

---

## 2. ★철회·불확실 (2026-07-17 분산 측정으로 무너진 것)

| # | 이전 주장 | 현재 상태 |
|---|---|---|
| 1 | "stationary bimodal(6.24↔2.22)은 **양성피드백 트랩** 때문" | ★**stationary 벤치 한정 과잉 귀속 — 철회 유지**(static d24도 switch=0인데 6.32↔3.10 붕괴 ⇒ 거기선 노이즈와 분리 불가). ★**그러나 트랩 자체는 2026-07-17 부분 복권**: **유효 벤치(변화 trace)** 에서 **d44가 ±0.013 = 노이즈 없음이 증명된 조건**인데도 **no-gate만 1/4 붕괴(TRUE 2.405 vs 정상 3.10–3.12), gate는 0/9** ⇒ ~~거기서의 붕괴는 컨트롤러 탓이 맞다~~(§1-11) — ★**인용 금지(2026-10-02)**. ★★★**반증(2026-10-02, claims-auditor FOLLOWUP 결과 감사 `AUDIT_FOLLOWUP_VERDICT_2026-10-02.md` §3·§5 §1-11)**: 이 1/4 붕괴(job 856964)는 컨트롤러 전환이 아니라, 컨트롤러 없는 static 런(856917)에도 나타나는 **서버 전체 정지**가 촉발했다(귀속 전문은 §1-11 참조). "트랩은 실재하고 게이트가 막는다"는 이 사례로는 **재확인되지 않는다** — "게이트=견고성(0/9 대 1/4)"은 `NOT-YET-SUPPORTED`다(gate 9런은 이런 서버 정지류를 겪지 않았다). ~~**정정된 주장**: "트랩은 실재하고 게이트가 막는다 — 단 stationary 벤치의 bimodal은 그 증거가 못 된다"~~ — 이 문장은 **재정정 보류**(추가 사용자/doc-steward 판단 필요); 지금 쓸 수 있는 것은 "stationary bimodal의 트랩 귀속은 철회 유지, 유효 벤치의 1/4 붕괴(856964)는 서버 정지 귀속이지 컨트롤러 피드백 트랩의 직접 증거가 아니다"뿐이다 |
| 2 | "d24-static은 ±0.039로 안정" | **n=2의 운.** 실제 **5.282 ± 1.302 (n=4, min 3.102)** |
| 3 | "feasibility 게이트가 트랩을 없애 **성능 회복**" | ★**2026-07-17 유효 벤치서 분해 — 절반 확정·절반 반증.** ~~**견고성은 확정**(no-gate 2.934±0.306·1/4 붕괴 → gate 3.132±0.019 (n=9)·0/9, 16× 타이트 = §1-11)~~ — ★**인용 금지(2026-10-02, 아래 반증 참조)**. ★★★**반증(2026-10-02, claims-auditor FOLLOWUP 결과 감사 `AUDIT_FOLLOWUP_VERDICT_2026-10-02.md` §3·§5 §1-11)**: raw 수치(0.306 vs 0.019, 1/4 vs 0/9) 자체는 맞으나 "견고성 확정"이라는 해석은 **`NOT-YET-SUPPORTED`**로 하향한다 — gate 9런이 no-gate 1/4 붕괴를 일으킨 서버 전체 정지류를 겪은 적이 없어, 이 데이터는 게이트의 견고성 효과를 시험하지 못했다. **성능 회복은 반증(불변)**(gate 3.132 < d34 3.171 < **d44 3.220**; §1-10 = ratchet이 틀린 static에 조기 정지, d44 자체엔 9런 중 0회 도달). ⇒ "**트랩은 없애나 성능은 여전히 static 미달**"은 "**트랩을 없앴다는 증거는 약하고(견고성 미시험), 성능은 여전히 static 미달이다**"로 정정 (구 stationary 수치 5.928/5.282/5.269는 노이즈 교란이라 폐기) |
| 4 | 최근 n=1~3 정책 비교 다수 | **underpowered** — 베이스라인 ±1.3이 정책 차이를 삼킴. 재측정 없이 인용 금지 |
| 6 | (내 가설) "stationary 분산 = **GPU 클럭/전력 throttling**" | ★**철회 (2026-07-17)** — 불필요. 설명 대상은 TTFT 3.5×가 아니라 **throughput 3%**였고, 증폭기는 **SLO 임계 절벽**이었다(§1-14). 잔여 3%(co-tenant/클럭/페이지캐시)는 상존·무해 |
| 5 | 초기 SLO track "isolation 오버헤드 0"(2.318≡2.319) | **주의 플래그** — 당시도 n이 작았다면 같은 함정. 재확인 전까지 약한 근거로 취급 |

---

## 3. 방법론 (교훈 — 앞으로 필수)

> **번호 축 안내(2026-09-10, doc-steward 신설, 정본 번호 불일치
> 확정 정리 작업에서 도출)**: 이 저장소는 방법론 교훈을 가리키는
> **서로 다른 두 번호 축**을 쓴다 — (1) 이 섹션의 **"§3 항목N"**
> (아래 1–168, 이 문서 고유 순번 — ★2026-09-10 4차 세션 정정: 이
> 안내문 신설 당시 이미 항목138까지 있었는데 범위를 "1–137"로
> 잘못 적었던 것을 이번 항목139–168 추가 시점에 함께 바로잡음)과
> (2) `PROJECT_STATUS.md`
> "방법론 게이트" 섹션의 **"게이트 #M"**(그 문서 고유 순번).
> **둘은 1:1이 아니고 산술적으로 서로 변환할 수 없다** — 대응
> 관계는 매 항목 신설 시 양쪽 문서가 서로 남기는 명시적 상호
> 참조로만 조회한다: `PROJECT_STATUS.md` "방법론 게이트" 쪽에는
> `[…, CONSENSUS §3 항목N과 대응]` 괄호가, 이 섹션 각 항목 말미에는
> `PROJECT_STATUS.md "방법론 게이트" #M` 문구가 달려 있다. **"항목N이니
> 게이트#N이겠지"로 추정하지 말 것** — §3 항목27/게이트#14가
> "게이트 #18"·"항목18"로 반복 오인용됐던 사고가 정확히 이 추정에서
> 비롯됐다(경위·전수 조사 결과는 아래 항목27 追記[2026-09-10] 참조).
> 추가로, 장기 메모리 topic 파일 `memory/deconfound-measurement-
> lessons.md`는 이 두 정본 축과 무관한 **제3의 독립 내부 순번**
> (그 파일 자체의 1–117)을 쓰며 두 정본 축 어느 쪽과도 일치를
> 보장하지 않는다 — 그 파일을 인용할 때는 그 파일 본문이 스스로
> 적어 둔 "정본 `CONSENSUS.md` §3 항목M/`PROJECT_STATUS.md` 게이트
> #N" 줄을 따라가고, 그 파일 **자신의 항목 번호를 게이트 번호로
> 재인용하지 마라.**

1. ★**stationary ShareGPT r8 = 정책 비교 벤치로 부적합·폐기.** 동일 프롬프트(`--seed` 고정)·switch 0인 static조차 **±1.302** → 신호를 삼킴.
2. ★**변화 trace(rate 3↔12, 3라운드 평균) = 유효 벤치** (±0.02). **정책 비교는 이걸로.**
3. **베이스라인 분산을 먼저 측정**하고 시작. **n≥4** 없이 정책 결론 금지.
4. **dynamic 결과엔 항상 `switch_count` + split 체류분포 + TTFT/ITL p50/p95/p99 병기.**
5. **Switch decomposition**: `Net = Σ(B positioning) − (A switch × drain)`. (A)와 (B)를 분리 귀속.
6. ★**메트릭이 임계 지시함수(goodput=TTFT≤SLO)면 절벽을 피해 측정할 것** — 용량을 먼저 재고, TTFT 평탄역이 SLO 임계에 걸치는 rate는 **3% 섭동을 2× 신호로 증폭**한다. 과부하 구간의 threshold-goodput은 **런 길이 의존 = ill-posed**.
7. ★**여러 라운드를 한 파일에 append하는 하네스는 분모를 반드시 합산**(`dur+=d`; `max()`는 라운드 수만큼 부풀림 — `f921ae8`서 3× 버그로 실현).
8. **변수는 하나씩** (pf_urg와 dwell 동시 변경 → 해석 불가였던 전례).
9. ★**coupled 스윕은 반대편 축을 공변시켜 confound되기 쉽다**(2026-07-26,
   Stage 0). decode-SM을 낮추며 동시에 prefill-SM을 높이는(또는 그 역) 하네스는
   관측 곡선이 스윕 축 자체의 효과인지 반대쪽에서 늘어난 경합/de-batch의 효과인지
   구분 못 한다. 이 결론 자체는 유효하다(§1-21 판정1, 생존). ★★★**재작성
   (2026-07-28, claims-auditor 감사 후) — 아래 문장은 정정이 아니라 대체다.**
   원래 여기 있던 "음성 대조 + 무경합 앵커의 조합이 confound를 identify했다"는
   서술은 **거짓이었다** — Stage 0에서 그 두 기구는 **둘 다 고장 나 있었다**:
   "무경합 앵커"(D108)는 실제로는 decode 16 SM이었고(코드 버그로 legacy
   auto-path가 항상 (92,16) 선택), "음성 대조"(pure-Mamba M)의 전제 자체가
   틀렸다("decode는 O(1) recurrent라 SM-bound 불가"의 O(1)은 context 길이에
   대한 것이지 SM 수에 대한 것이 아니었다 — 8B 재측정에서 M도 T·H와 동일 밴드로
   SM-민감했다). 이 확산에서 얻는 교훈 3개로 대체한다:
   - **pin은 policy target이 아니라 realized 파티션으로 검증한다**
     (`runtime_snapshot`의 `(prefill_sms, decode_sms)`, `dual_worker.py:608`).
     비용 0. Stage 0은 controller가 지정한 값(target)만 확인하고 실제로
     선택된 stream_index(realized)를 확인하지 않아 D108이 D16이었음을
     놓쳤다.
   - **음성대조는 그 축에 binding 불가능함이 독립 입증된 뒤에만 음성대조다.**
     "Mamba decode는 O(1)"이라는 직관을 검증 없이 음성 대조의 자격으로 썼다가,
     그 O(1)이 다른 축(context 길이)에 대한 것이었음이 드러나며 대조 자체가
     무효화됐다.
   - **"policy OFF = 중립 기준선"은 legacy fallback 경로 때문에 조용히
     깨진다.** `PDMUX_R2_POLICY`가 unset이면 legacy `adjust_stream_groups`가
     `manual_divisions`의 threshold 필드(0)를 조건문으로 오독해 의도한 값과
     다른 파티션을 고른다 — "정책을 껐다"가 "분할을 안 했다"를 뜻하지 않는다.
   상세 [`stage0_verdict_2026-07-26.md`](stage0_verdict_2026-07-26.md) §5(원
   교훈, 철회됨), `../workspace/engine-port/results/s0_deconfound/
   PARTITION_RESIDENCY_STAGE0.md`(재작성 근거).
   ★**追記(2026-09-11, G-5, `r2_correctness` 트랙, claims-auditor,
   GPU 0)**: "realized로 검증하라"를 한 단계 더 좁혀라 — 파티션
   실현은 "창 안에 그 분할이 있었다"가 아니라 "비교 대상 산출의
   어느 계산이 실제로 그 분할 위에서 돌았는가"로 적어야 한다.
   job 907100에서 D44 64-SM(prefill) 측은 비교 대상(probe
   prefill)이 돌았지만, D44 44-SM(decode) 측에서는 비교에서
   제외된 bg decode만 돌았다(probe decode는 비분할 idx 5에서
   실행) — overlap 스냅샷 100%가 idx 4(=D44)라는 target-vs-
   realized 검사를 통과해도, 토큰 동치가 실제로 확인하는 범위는
   그보다 좁다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #1
   (追記), §3 항목130(追記).
   ★**追記(2026-08-22, 전환 비용 재분석, §3 항목53과 동일 재발, 14번째)**:
   `holb_probe.py:469`의 `phase=="measure"` 필터가 **전 155,571건을 리터럴
   `"measure"`로 방출**해 0건을 걸러내는 항등식이었다 — "워밍업 제외"라는
   통제 서술은 거짓이었고, 워밍업(`WARMUP_MAIN=8`) 경계가 승격된 §1 신규
   행 34(문장2–5)에 그대로 포함돼 있다. 상세 §3 항목53 追記 참조.
   ★**追記(2026-10-02, A4 분리 재구성 감사, doc-steward 등재)**: 같은
   계열의 새 변종 — **단일 모델에서 fitted P_gen 표와 그 모델 자신의
   P_hyb 표를 나란히 두고 발산을 재는 설계는 confound가 아니라
   재매개화 항등식이다(D≡0)**. "두 예측기가 다른 입력에서 다른 값을
   낸다"를 확인하려면 비교 대상이 **같은 모델에서 재매개화된 표**가
   아니라 **모델 hold-out**(hybrid가 아닌 모델로 fitted한 P_gen)이어야
   한다 — coupled 스윕이 반대편 축을 공변시켜 숨기는 것과 같은 구조로,
   비교 설계 자체가 답을 미리 정한다. 상세 `workspace/engine-port/
   results/hybrid_sched_s0/audit_a4_split_2026-10-01/VERDICT.md` 死因 2.
10. ★★**(2026-07-28) pin은 realized로 검증한다.** 위 항목 9의 첫 소항목과 동일 —
    `PROJECT_STATUS.md` "방법론 게이트(신규)" 참조. ★**아래 13번의 특수
    사례**(target-vs-realized 집계 단위 불일치)로 재분류(2026-07-29).
11. ★★**(2026-07-28) 파티션 활성률을 사전등록 게이트로 삼는다.** green-context
    분할은 split-prefill 동거 중에만 유효하고, 비면 무분할로 되돌아간다 —
    최소 활성률(예: ≥0.60)을 실험 전에 정하고 미달 셀은 폐기한다. ★**정정
    필요(2026-07-29)**: 이 활성률은 **시간가중**으로 재정의해야 한다 — 아래
    13번 참조. 스냅샷 **개수** 기반 활성률은 실제값을 최대 16–26× 과소평가할
    수 있다(`results/s8_frontier/` 실측: 동시성 0.015 → 시간가중 0.25–0.40).
12. ★★**(2026-07-28) keepalive는 짧은 prefill을 자주.** 긴 keepalive는 활성률을
    오히려 떨어뜨린다(실측 0.66–0.93 → 0.32–0.63) — 긴 prefill 윈도우 동안
    decode가 진행되지 않아 시간적으로 분리된다.
13. ★★★**(2026-07-29) 집계 단위를 먼저 정하고, 그 단위가 추정 대상과 맞는지
    논증하라.** 위 9번(coupled 스윕 confound)·10번(pin은 realized로 검증)의
    상위 개념 — 그 둘을 이 원칙의 특수 사례로 흡수하되 문구는 지우지 않는다.
    `results/s8_frontier/`(E1 프론티어) 하네스 구축 중 **집계 단위가 답을
    5번 바꿨고 전부 반대 결론을 낼 뻔했다**:
    1. **target vs realized 파티션**(Stage 0 무효화, 위 §1-21).
    2. **게이트 모집단** `prefill_active OR decode_active` vs 조건부 — 설계상
       정상인 decode-only 무분할 윈도우를 pin 실패로 셈: pin **0.029 FAIL →
       0.976 PASS**.
    3. **스냅샷 개수 가중 vs 시간 가중** — `runtime_snapshot`이 이벤트루프
       iteration당 발화해 235ms prefill 스텝과 11ms decode 스텝이 같은 무게를
       가짐: 동시성 **0.015 → 0.25–0.40**(16–26×).
    4. **drain 꼬리 포함 duration vs 도착 구간만의 duration** —
       `achieved_rps` **3.40 → arrival_rps 8.96**.
    5. **스냅샷 vs 에피소드**, 그리고 그 안에서 다시 **개수 vs 시간** —
       d16 pin_frac **0.583 → 0.847**.

    **따름정리**: 하나의 추정량으로 두 질문에 답하지 마라. "그 파티션에서
    실행됐는가"(게이트)는 **시간 가중**으로 답하고, "이 요청의 지연은 어느
    파티션 것인가"(귀속)는 **요청별 bracket**으로 답한다. 후자는 전자의
    데이터를 대부분 버리므로(대부분의 스냅샷이 요청 경계 안쪽이 아니라
    사이에 놓임) **게이트에 쓰면 검정력이 무너진다**(예: d16 요청-bracket
    귀속 n_episodes=8, lower95=0.554 → FAIL — 사유는 검정력 부족이지 잘못된
    SM 아님). 상세 `../workspace/engine-port/results/s8_frontier/` 하네스
    설계 문서(결함 5종 수정 기록).
14. ★★★**(2026-08-02) "이 양이 내가 재려는 것과 논리적으로 독립인가"를 먼저
    물어라 — 항등식을 증거로 쓰지 마라.** 13번(집계 단위 선확정)과 같은
    뿌리이나 실패 모드가 다르므로 별도 항목으로 둔다: 13번은 *같은 양을 어떻게
    세는가*의 문제이고, 이것은 *그 양이 애초에 답을 담고 있는가*의 문제다.
    2026-07-31~08-01 세션에서 철회된 주장 8건 중 **3건이 정의·항등식을 증거로
    착각**한 것이었다:
    1. `arrival_rps`는 seed로부터 RNG replay로 **재생성된** 값
       (`e1_capacity_scan.sbatch:200-207`)이라 `(seed, n)`만의 결정론적
       함수 — "5셀 전부 동일"은 **항등식**이고 서버에 대한 정보량이 0이다.
    2. `kv_mamba_occupancy = 1.0`은 pool 크기가 `--max-running-requests`와
       같아서 생기는 **항등식**(§1-23).
    3. "ITL 구속 rate ⟂ d92 off-cliff"는 ITL 구속 rate가 **공집합**이라
       **공허참**(T8은 전 구간·전 룽에서 요청의 ≥93%가 ITL 통과).
    나머지 3건은 **한 arm/셀에서 잰 것을 일반화**한 것이었다(batch-cap은 T8
    2셀만 측정). ⇒ 새 지표를 증거로 올리기 전에 **그 지표가 실험 설정으로부터
    해석적으로 결정되는 값이 아닌지** 먼저 확인한다. `../PROJECT_STATUS.md`
    "방법론 게이트" #6과 동일 항목.
15. ★★★**(2026-08-03) 항등식에서 파생된 양을 자유 모수처럼 나누지 마라 —
    14번과 같은 뿌리, 이번엔 GPU를 쓰기 전에 잡혔다.** §1-26(A). `E1_DECODE_
    REALIZED`(§1-25)는 pin 게이트와 마찬가지로 항등식 경계(prefill in-flight
    ⟺ decode busy)에서 파생된 시간 몫이다. 이걸 "decode-SM 레버가 A(D)에
    engagement 비율 `w`만큼만 반영된다"는 **자유 모수**로 취급해 `A_free(dD)
    =w·A(D)+(1−w)·A(108)`을 역산하면, `w`가 실은 §1-24(prefill=108−D)가
    이미 결정한 duty cycle이라 **역산 대상과 역산 도구가 같은 양**이 되고
    보정치는 자기충족적이다. 검정 순서가 재사용 가치: (i) 같은 보정을
    **대조군(레버가 있다고 이미 알려진 arm)에 적용**해 알려진 값을 위반하는지
    본다(control-arm reductio) — 위반하면 모형 사망; (ii) 모형이 요구하는
    잠재 관측치(여기선 split-조건부 ITL)를 **직접 계산**해 실측과 대조한다;
    (iii) 모형의 핵심 가정을 **부분집합 분해**로 직접 검정한다(여기선
    UNSPLIT-only에서 헤드라인이 그대로 재현 = "A(108) 셀 무관" 가정의 반례).
    셋 다 GPU 데이터 없이 기존 텔레메트리 재사용만으로 수행됐다.
16. ★★**(2026-08-03, 같은 날 3차 속행) 진단과 처방을 같은 턴에 하면 처방은
    자기가 감사한 것이다 — 두 번째 실증.** §1-27에서 claims-auditor가
    `A_free` 결함(진단, [AUDITED])을 낸 뒤 같은 회부에서 대체 추정량 설계
    (처방, [UNAUDITED])까지 했던 것과 **같은 실패 모드가 이번엔 반대
    방향에서 재현됐다**: result-analyst가 §1-28의 p95 음성대조 오염을
    **발견**(진단)한 뒤 primary를 p50으로 **바꾸자는 처방**까지 같은
    분석에서 냈고, claims-auditor가 그 처방만 세 겹으로 반증했다(관측은
    CONFIRMED, 처방은 REFUTED — §1-28 주장 2). **규율: 진단자와 처방자를
    분리하라.** ★**같은 회차에 성공 사례도 하나 나왔다**: 경합 가설이
    공유하는 전제를 검정 대상에 명시적으로 넣는 규율(항목 10과 같은
    뿌리)이 두 번째로 작동 — 회부서에 "축이 같다"는 전제를 명시한 덕에
    §0의 2.6× 모순이 GPU를 쓰기 전에 드러났고, 감사자가 "p95 오염 vs
    정상"의 공유 전제(*"SPLIT 집단이 decode-SM 대비를 담고 있다"*) 자체를
    찾아 반증했다.
17. ★★**(2026-08-03, 같은 날 3차 속행) 끝점 선택이 임계를 정한다 —
    "격자 실측값이라 임의 상수 없음"은 방어가 되지 않는다.** §1-28 주장
    4(`G_LEVER=1.41`)에서: 후보 임계가 C2 측정 격자{16,24,44,92}의 실측값
    중 하나라는 것만으로는 자유 모수가 아니라고 주장할 수 없다 — **끝점만
    골라도 [1.41, 2.40] 전 구간에 도달 가능**하기 때문에, "어느 두 점을
    비교점으로 쓸지"가 그 자체로 숨은 자유도다. §4.3.10(3)이 이미 다른
    맥락(blocking 임계 스윕)에서 거부한 것과 같은 종류의 논거가 문턱값
    선택에서 재등장한 사례로 기록한다.
18. ★★★**(2026-08-03, 같은 날 4차 속행) 자기가 검증하려는 코드를 복사한
    게이트는 항등식에 가깝다 — 대조는 생산자에 걸어라.** `s0_axis_check.py`의
    gate 1은 `m3_conditional.label_probe`의 라벨링 루프를 복사해 같은
    입력에 대조했다 — 정작 새로 넣은 값(`wmean`, 평균 batch 필드)은 무엇과도
    대조되지 않았다. gate 2는 28.79ms를 만든 바로 그 함수(`c2_anchor.collect`)를
    호출해 그 값을 "검증"했다 — 구조적으로 순환이다. `S0R_REPLICATION_
    2026-08-03.md`의 gate G-B가 대안을 보여준다: 같은 코드 경로를 공유하는
    다른 분석 스크립트가 아니라 **생산자 자체**(`s0dc_client`의 자기 기록
    per-rep summary)에 대조해 20/20 정확히 일치시켰다. ⇒ 게이트를 쓸 때는
    "이 게이트가 재검증 대상 코드를 그대로 복사했는가"를 먼저 묻는다.
    ★**새 사례(2026-08-11, Gate 2-S 첫 유효 결과, claims-auditor)**:
    `PREREG_GATE2S_2026-08-09.md` §4.5의 두 "독립" 안전장치가 실제로는
    같은 3개 꼬리 통계량만 보고 있었고, 그중 `CONVENTION-SENSITIVE`
    판정은 12개 지표 중 9개에서 **비트 동일**(항등식) 산출이었다 —
    형식상 두 개의 게이트지만 정보량은 하나에 가깝다. 상세 §1-1
    (2026-08-11 Gate 2-S 블록).
    ★**별건 사례(2026-08-11, E1 addendum, claims-auditor — E1 자신의
    책임 아님)**: `g2s_analyze.py:640-660`의 `falsifier()` docstring이
    "Rules IMPORTED from gate1b_analyze.py"라 적었으나 실제로는 pop-A
    분류 규칙을 **인라인 복사**했고, 생산자(`gate1b_analyze.py`)가
    적용하는 `phase=="benchmark"` 필터를 **적용하지 않는다**. 이
    캠페인은 telemetry 100%가 benchmark phase라 수치 결과에는 영향이
    없었으나(우연), 주석이 실제 코드 계통과 다르다 — engine-porter
    이관 대기(코드 미수정).
    ★★★**일곱 번째 재발(2026-08-11, 트래픽·roofline 진단, result-analyst
    자수) — 게이트가 아니라 "확증 서술"이 항등식이었다.** `s8_scaleup`
    decode-SM 스윕의 스텝 트래픽(`bytes_step`)은 SM 파티션과 무관하게
    config·체크포인트만으로 정의되므로 achieved_BW = bytes_step/ITL은
    **정의상** `|ε_BW| ≡ |ε_ITL|`이다. roofline 역산의 국소 탄력도
    (16→24 0.83–0.90, 44→92 0.16–0.41)가 C2의 기존 ITL 탄력도(16→24
    0.77–0.88, 44→92 0.09–0.35)와 "정합"한 것은 **독립 확증이 아니라
    항등식** — roofline이 실제로 더한 정보는 **절대 수준**(achieved_BW가
    사양 대역폭의 48–61%)뿐이다. 6번째 재발까지는 전부 사후 감사가
    잡았으나, 이번엔 진단을 산출한 result-analyst 자신이 실행 중
    문서 안에서 자수했다(`TRAFFIC_ROOFLINE_DIAGNOSTIC_2026-08-11.md`
    §6.4). 상세 `../PROJECT_STATUS.md` "8B decode-SM 민감도 측정 노트"
    C-4·"방법론 게이트" #9(일곱 번째 재발).
    ★★★**아홉 번째 재발(2026-08-16, C2-R 캠페인, claims-auditor 적대
    감사) — 이번엔 "양성대조" 자체가 항등식이었다.** `s8_c2r_score.py`의
    `cmd_poscontrol`(:270)이 대조에 쓴 코드 경로(`discover("legacy",...)`
    → `score(...)`의 기본값 `keep_slack=False`)는 헤드라인이 실제로
    쓰는 경로(`cmd_c2r`:333, `discover("c2r",...)` →
    `score(..., keep_slack=True)`)와 **다르다** — 대조는 헤드라인
    경로를 **한 번도 실행하지 않았다.** 게다가 대조의 표적값(T8
    2.388·Hs8 2.687) 자체가 `s8_batch_matched.py` 루프의 또 다른
    verbatim 복사본(`audit_c2_job_composition.py`)의 산출물이다 —
    "독립 검증"이 세 번째 복사본이 첫 번째 복사본과 일치하는지를 잰
    것에 가깝다. 배제된 오류는 전사(transcription)·t0 조인·pooling
    로직뿐이며, 실제로 남은 공백(헤드라인 경로 자체의 검증)을 메운
    것은 이 대조가 아니라 **claims-auditor의 독립 재구현**(해당 코드
    미import, 새 스크립트로 3.057990/3.114061 및 24개 부팅의 n·median
    전부 재현)이다. 상세 §3 항목56(C).
    ★**재발(2026-09-30, S0 rev1 K1, `workspace/engine-port/results/
    hybrid_sched_s0/audit_s0_rules_2026-09-30/VERDICT.md`)**: offline
    결정 발산 설계의 재생 경로 발산률이 규칙의 분기 순서+개방
    루프에서 **계산 전에 연역**되고 `attn_ratio`·비용 격자와 무관함이
    드러남 — 게이트가 입력과 무관하게 답이 정해진 항등식이었던
    사례의 새 재발. 새 게이트 번호 신설 없음.
    ★**다른 방향 재발(2026-10-01/02, 핵심 동기 검토 rev1
    `INACCURATE`, doc-steward 등재)**: 이번엔 "항등식이 가짜 일치를
    만든다"가 아니라 그 **거울상** — **자기가 산출한 두 필드의
    정의를 확인하지 않고 비교해 가짜 불일치("교차점 불일치")를
    만들었다.** rev1이 비교한 두 수치는 attention **모듈** 필드와
    **코어** 필드로 서로 다른 집계 단위였다 — 대조 자체가 사과와
    오렌지였을 뿐 실제 데이터에 불일치는 없었다. "비교가 항등식인지"
    뿐 아니라 "비교하는 두 필드가 같은 것을 가리키는지"도 비교를
    등록하기 전에 확인해야 한다. 상세 `reports/
    prefill_attn_ssm_length_review_2026-10-01.md` §8(정정 16).
    새 게이트 번호 신설 없음.
19. ★★★**(2026-08-03, 같은 날 4차 속행) 여집합 클래스에 음성대조를 걸어라 —
    항목 9와 뿌리는 같고 방향은 반대.** 이 자료를 세 차례(원 C2→`G_LEVER`
    감사, 첫 §0 axis check, 이 세션 자신의 첫 프레이밍) 통과했지만 아무도
    "같은 mode estimator를 UNSPLIT(여집합)에도 적용해본다"는 한 줄을 하지
    않았다 — `PREREG_S0R_MODE_2026-08-03.md`의 행 4가 그것을 했고, SPLIT의
    "특이적" 슬로우 모드가 실은 UNSPLIT에도 같은 위치·크기로 존재함을
    드러내 §1-28 §0의 강한 재프레이밍을 죽였다. 항목 9(게이트가 여집합을
    세는 바람에 *실수로* 실패)와 같은 뿌리이나 방향이 반대다: 이번엔
    여집합을 **일부러** 재서 라벨의 배타성을 검정했고, 그 검정이
    **성공**했다(세 차례의 앞선 통과가 놓친 것을 잡음). 상세 §1-30,
    `DESIGN.md` §4.3.15(c)–(d).
20. ★★**(2026-08-04, claims-auditor+result-analyst X2′) 세 가지 층위 구분을
    명시적으로 등재한다 — 이전엔 문장으로 존재하지 않았다(grep 확인).**
    (a) **절대 민감도 ≠ 상대 민감도** — 동시에 참일 수 있다(예: C2의 절대
    ITL 개선과 §1-13의 상대 goodput spread는 서로 다른 양이며 서로를
    반증하지 않는다). (b) **천장 절단(ceiling censoring)** — 지표가 도착률
    등 외적 상한에 잘려 정책 간 차이를 볼 수 없는 상태. §1-13 원자료: rate
    3(LO)에서 199/200·200/200·200/200 통과, goodput 2.86 ≈ 도착률 3의
    95%. *"저부하 phase의 goodput은 도착률에 절단돼 있어 정책을 구분할 수
    없다. 따라서 §1-13의 'LO는 split에 무관심'은 지표의 무신호이지 레버의
    부재가 아니다. LO에서 레버를 보려면 goodput이 아니라 ITL/TTFT 분포를
    직접 봐야 한다."* 초판이 이를 "민감도≠구속"이라 불렀으나 **이름이
    부정확**했다 — 실제 기전은 지표 절단이지 물리적 non-binding이 아니다.
    (c) **baseline이 다르면 % 비교가 성립하지 않는다** — "PD 분리 이득"
    (§1-1)은 **fused 대비**이고 "+2% 천장"(§1-20 coupled ceiling)은
    **best-static 대비**다, 같은 축 위의 숫자처럼 직접 비교하지 말 것.
    상세 [layertype_dynamic_JUNCTION_2026-08-04.md](layertype_dynamic_JUNCTION_2026-08-04.md).
21. ★★**(2026-08-04, claims-auditor) C2 탄력도를 다른 격자로 이전하지
    마라 — 규율의 재실증.** "C2 국소 탄력도가 벡터1(g2_0_raconf)의
    d44→d54 전이를 예측한다"는 주장을 감사가 REFUTED: 벡터1의 d44→d54는
    C2의 44→92 구간 안이고 그 구간 국소 ε=0.09–0.35이므로 예측
    +1.9~7.4%인데 실측은 15.0% = **2–8× 빗나감**(끝점 풀링 ε을 동작점
    밖에서 끌어온 산물 = 항목17의 재발). 추가로 (i) estimand
    불일치(벡터1=요청별 token-ITL p95의 중앙값, C2=파티션×batch 매칭
    per-token ITL p50), (ii) 변수 동시 변경(`d44=[64,44]`→`d54=[54,54]`는
    decode+10 AND prefill−10의 합성), (iii) §0(2.6× 미해소, §1-28/§1-30)
    격자 간 이전 금지 규율 위반. ⇒ **"C2를 다른 격자로 이전하지 마라"는
    이미 §1-28/§1-30이 세운 규율이며, 이번 시도는 그 규율이 왜 있는지를
    한 번 더 보여준 사례일 뿐 새 발견이 아니다.**
22. ★★**(2026-08-04, claims-auditor+result-analyst X2′) 재사용 인용 금지
    목록(끝점/최량-rep 선택 + 집계 단위 미정 재발).** (i) `research_arc.md`
    S9(§1-5 서사)의 **"d16 1.056 vs d24 6.240 (5.9×)"**는 폐기 벤치
    (stationary r8, 방법론 게이트 #2)의 n=4 중 **최댓값**이다 — 정본 §1-5는
    **5.282±1.302**(n=4)를 쓴다. 끝점/최량 rep 선택(항목17) + 폐기 벤치
    사용(게이트 #2)의 **이중 위반**이므로 "6.240"·"5.9×"는 인용 금지,
    "5.282±1.302"만 인용한다(원문은 역사 기록으로 보존, 삭제하지 않음).
    (ii) `diffA_vs_diffB_table.md`의 **집계 Diff A(≈12k–18k 교차점)·
    "mamba 1.28× 지배" 등 집계-조성 서술은 인용 금지** — X2′ 판정:
    미계측 GEMM(U_H) 효율 가정 하나가 교차점을 3k↔30k로 움직인다
    (@23.9 TFLOP/s면 11,792 / @150이면 3,052 / MLP 귀속 제외 시 29,576)
    ⇒ 판정 불가, "집계 교차점" 수치는 측정이 아니라 **명명 선택의
    결과**다. `s_G ≈ s_M`도 자기산출·여집합 음성대조 없음 ⇒ 공허참
    가능성 배제 못 함, 인용 금지. 상세
    [layertype_dynamic_POSITIVE_2026-08-04.md](layertype_dynamic_POSITIVE_2026-08-04.md) §5·
    [layertype_dynamic_JUNCTION_2026-08-04.md](layertype_dynamic_JUNCTION_2026-08-04.md).
23. ★★★**(2026-08-05, claims-auditor, S2 재현) 사전등록 게이트가 전부
    통과했다는 것이 "결과가 제약됐다"를 뜻하지 않는다 — 방법론 게이트 #9의
    네 번째 재발.** S2(job 873015)는 `AMBIG_FRAC`·`MIN_N_SPLIT`·
    `PREREG_S2` §3.1 일치검사가 16/16 cell-block 전부 PASS했지만, 세
    게이트 모두 `E1_DECODE_REALIZED≥0.90` 통과라는 **같은 전제조건 아래서
    항등식**이다(그 전제가 성립하면 SPLIT이 이미 인구의 100.000%/99.969%가
    되므로 `p50(SPLIT)=p50(all)` 검사는 실패할 수 없다). `E1_DECODE_
    REALIZED` 자신도 arm 간(OFF vs ON)에는 정보를 담지만, **ON arm 안에서는
    `stream_idx=_sticky_fixed_idx`라는 코드 불변식**이라 게이트로서
    기능하지 않는다. ⇒ 이 런에는 **"28.92가 나올지 11이 나올지"를 사전에
    제약한 게이트가 0개였다** — 관측치의 타당성과는 별개로, "사전등록
    게이트를 전부 통과했다"는 문장을 "결과가 게이트에 의해 제약됐다"로
    읽지 않는다. 세 번째 재발은 `S2_ANALYSIS_2026-08-04.md` §3이 §3.1
    하나에 대해 이미 기록했다("third recurrence of methodology gate #9
    in this campaign line") — 이번은 그보다 넓은 형태로, 런 전체의 결과
    게이트 집합이 구조적으로 공집합임을 확인한 것이다. 상세 §1-31,
    `../workspace/engine-port/results/s2_sticky/S2_REPLICATION_
    2026-08-05.md` §7, `results/s8_frontier/DESIGN.md` §4.3.16.
24. ★★**(2026-08-05, ceiling-censoring 진단 + claims-auditor 감사)
    `frac(reqITLp95>T)`은 SLO 임계 T 근처에서 LO 판정에 쓰지 마라 —
    방법론 게이트 #6(metric cliff)의 새 사례이자 집계 단위 교훈(항목13)의
    6번째 재발.** LO(rate 3)에서 `frac(reqITLp95>60)`은 **2400 요청 중
    9건 대 9건**이고(상대효과 CI [−55.6%, +55.6%] — T=20에서 측정된
    −49.8%를 포함하므로 **검정력 0**), T=57 −38.9% → T=59 +88.2% →
    T=61 −44.4%로 **3ms 창 안에서 부호가 널뛴다**(CDF 수직 지점). 게다가
    그 9건의 7–8건이 **각 job 첫 라운드의 launch index ≤27** 요청이며,
    `middle60` slice에선 **0건**이다. ⇒ 같은 임계 근처에서 부호가
    안정적이지 않은 초과질량 지표는, 몇 건 안 되는 이벤트가 부호를 정하고
    있다는 뜻이므로 헤드라인으로 쓰지 않는다 — §1-13에서는 요청별 ITL
    p95의 p90/중앙값과 TTFT p50(§1-13 각주, 3.2–5.6 SD)만 인용한다.
25. ★★**(2026-08-05, ceiling-censoring 진단 + claims-auditor 감사)
    C2를 다른 격자로 이전하지 마라 — 항목21의 3회차 재발.** 진단서
    (`CEILING_CENSORING_DIAG_2026-08-05.md` §4 "T4 참고 대조")의 C2 정성
    대조("HI는 방향·자릿수 일치, LO는 방향 반대"로 caveat을 우회하려던
    시도) 전체가 **REFUTED**다 — `PROJECT_STATUS.md`(8B decode-SM 민감도
    절, "44 이상 구간에 이 비를 적용하지 말 것"·"C2를 다른 격자로 이전하지
    말 것")와 이 문서 항목21의 **정면 위반**이며, 주장된 1.9–2.2×는
    ε≈0.63–0.78을 요구하는데 정본 국소 탄력도 ε는 0.48–0.56이라
    (44/16)^ε = **1.62–1.75**다. 항목21(2026-08-04, 벡터1 d44→d54 전이
    예측 시도)에 이은 **3회차 재발**로 기록한다 — "C2를 다른 격자로 이전
    하지 마라"는 규율이 세 번째로 그 필요성을 보여준 사례일 뿐 새 발견이
    아니다. 상세 위 §1-13 각주.
26. ★★★**(2026-08-05, α 밴드 부검) 예측 밴드도 이식 금지 규칙의 적용
    대상이다. 밴드는 가장 가까운 기판(같은 trace·같은 batch·같은
    client)에서 뽑아라. 자기가 금지한 이전을 자기 사전등록 예측에 쓰면,
    실험이 성공해도 규칙은 실패한다.** §1-31이 C2→sticky 이식을 명시적으로
    금지해 놓고, 같은 문서가 유일한 반증 실험(고-D 대조, job 873921)의
    사전등록 밴드 [12,13]ms를 C2 점추정(d92=12.88)에서 그대로 뽑았다 —
    정본이 이미 보유한 더 가까운 앵커(872077의 D108 우세 10.98, batch·ctx
    byte-matched)를 썼다면 예측은 11.0–11.4로 관측(11.26/11.32)과
    일치했을 것이다. 실험 자체는 정상 작동했다(붕괴 분기 REFUTED, §0
    CONFIRMED (scoped) 불변) — 실패한 것은 **밴드 도출 규율**이지 실험도
    §0 판정도 아니다. 항목1(격자 이전 confound)의 변종이자 항목8(끝점
    선택이 임계를 정한다)의 재발: 사전등록이 사후 반증을 막지 못하는 것은
    등록 시점의 숫자가 틀린 원천에서 나왔을 때뿐이다. 상세 §1-31.
27. ★★★★**(2026-08-06, claims-auditor Gate 2 설계 감사 2회 + result-analyst
    독립 재현) n≤8 소표본에서 percentile bootstrap CI를 판정에 쓰지
    마라 — 저장소가 이미 두 번 같은 진단을 냈는데 정본 라이브러리가 안
    바뀌었다.** `paired_bootstrap_ci`/`unpaired_bootstrap_ci`
    (`benchmarks/pdmux_eval/analyze.py:115-142`)는 n=5 percentile
    bootstrap of the mean(BCa·studentization 없음)이라 명목 95% 구간의
    실제 coverage가 **0.840**(100k trial MC, 정규 0.83948 / 이 캠페인
    rep-diff 경험분포 0.82539 / 왜도 있을 때 0.72301)에 불과하다 —
    명목 2.5%인 한쪽 오류율이 **≈8.0%**(3.2배). n별 coverage: n=4
    **0.798** / n=5 **0.840** / n=6 **0.859** / n=8 **0.888**(전부 n이
    커져도 서서히만 개선, seed 고정을 풀어도 0.8397로 불변 — **원인은
    seed도 정규성도 아니라 n=5 그 자체**). `unpaired_bootstrap_ci`도
    동일 결함(n=4/arm coverage 0.8556, Welch t 0.9590). 폭 비 =
    **0.624**(이론값 0.6314) — 과거 감사에서 인용된 0.58은 **오기**이니
    정정한다. **구조적 사실**: n=5 paired 정확 부호뒤집기 순열검정의
    두측 p 하한 = **2/32=0.0625**이므로 n=5 paired 셀은 분포무가정으로
    p<0.05에 원리적으로 도달 불가하다 — 이 프로젝트가 "CI가 0을
    배제한다"고 쓴 판정은 전부 모수(정규) 가정에 의존해 왔다는 뜻이다.
    ★**같은 진단이 저장소 안에 이미 두 번 독립으로 존재했다**:
    `results/s8_frontier/m3_analyze.py:39-57`(2026-08-02, n=4 79.8%/
    94.5% 수치까지 정확히 일치)와 `results/e1_traceforce/
    tfgate_analyze.py:89-92` — 두 캠페인 모두 **로컬로 percentile
    bootstrap을 버리고 t-CI로 갈아탔는데**, 그 규율이 정본 방법론
    라이브러리(`analyze.py`)와 P1 판정서(`results/p1_opint/
    P1_OPINT_RESULT_2026-08-05.md`)에는 전파되지 않았다. ⇒ 이건 통계
    지식의 문제가 아니라 **도구 규율(tooling discipline)의 실패**다 —
    같은 교훈을 두 번 재발견하고도 공용 라이브러리를 고치지 않으면
    세 번째 캠페인이 또 같은 함정에 빠진다. `PROJECT_STATUS.md`
    "방법론 게이트" #14, 재채점 결과는 §1-1(rev13) 참조. 상세 원자료
    `workspace/engine-port/results/p1_gates/verify/`.
    ★**追記(2026-09-08, cp_baseline/D1 트랙 규칙층 감사 9회차, GPU 0)
    — 네 번째 재발, 이번엔 "등재만으로는 전파되지 않았다".** D1
    rev2가 이 게이트를 참조하지 않은 채 처음부터 같은 percentile
    bootstrap을 다시 채택했다(死因 V2) — 이 세션이 위 coverage
    표를 독립 재현(n=4 .802/n=5 .838/n=6 .860/n=8 .882, 같은
    draw t-CI .949–.954). ★기전 확인: `benchmarks/pdmux_eval/
    analyze.py`(이 게이트가 지목한 바로 그 파일)를 직접 읽자
    지금도 t-CI 함수가 없고 docstring이 percentile bootstrap을
    권장하며 CLI가 n 가드 없이 호출한다 — 게이트는 이 문서에
    있고 도구는 정반대를 말한다. 도구는 이번에도 고치지
    않았다(여러 트랙 공유, 파급이 트랙 밖 — 사용자 승인 필요).
    신규 게이트 #97(§3 항목117)로 별도 등재. 상세 `workspace/
    engine-port/results/cp_baseline/FINDING_GATE14_TOOLING_
    2026-09-08.md`, `reports/AUDIT_DEBT_2026-08-23.md` §10.
    ★★**追記(2026-09-08, 2차 세션, 같은 날 연속) — 수리가 브랜치에
    존재하나 게이트는 닫히지 않았다.** 사용자 지시로 t-CI 3함수를
    별도 브랜치 `fix/gate14-tci-analyze`에 추가(main은 원본 397줄
    그대로). 검증(메인 세션 독립 재실행): 행동 보존 5,100키 불일치
    0·회귀 314 OK·변이 4/4 killed. 설계서 규칙층 감사 **`NO-GO`**
    (死因4·차단12) — 死因 F1만 수리(판정 경로 n 하한 부재, n=2에서도
    `headline_improvement=True`였고 게이트 #3 하한을 *추가*하는
    변이를 이 수리가 낸 새 테스트가 죽였다), F2–F4·차단 12건은
    열려 있다. ★**"게이트 #14를 닫았다"는 여전히 금지** — main은
    미변경이고 브랜치도 `NO-GO`다. `reports/AUDIT_DEBT_2026-08-23.md`
    §10.3 P0-4를 **부분 이행**으로 갱신. 신규 게이트 3건은 §3
    항목118–120(신설) 참조. 상세 `workspace/engine-port/results/
    tooling_gate14/{DESIGN_ANALYZE_GATE14_2026-09-08.md,
    audit_design_2026-09-08/VERDICT.md, CORRECTIONS_2026-09-08.md}`
    (브랜치 전용, main 미병합).
    ★★**追記(2026-09-10, doc-steward, 사례 3) — 이번엔 "선행연구
    발견"이 최초 발견이 아니었다.** `longctx_conflict` 트랙
    2026-09-09(2차 세션)이 `muxwise/{sharegpt.yml, loogle.yml}`의
    워크로드별 SM 분할표를 §5-6에 "선행연구 발견"으로 등재했으나,
    같은 표(loogle 3행 포함)는 **2026-08-28**
    `reports/impl_vs_external_pdmux_2026-08-28.md` §2.5–2.6에
    이미 문서화돼 있었다 — 저장소가 같은 진단을 **12일 간격으로
    두 번** 냈고, 정본(§5-6·related-work positioning)은 첫
    번째 시점에 이를 흡수하지 않았다. 이 항목(**게이트 #14, 다른
    곳에서는 "게이트 #18"로도 인용됨**)이 정의하는 패턴 그대로라
    **새 게이트 번호는 매기지 않고 이 항목의 사례로 등재**한다
    (doc-steward 판단). 동시에 그 재발견 자체가 담고 있던 사실
    오류("같은 하드웨어") — 두 yml 전 행이 `prefill+decode=132`
    (H100/H200급, A100 108-SM 아님) — 도 정정했다. 상세
    `../PROJECT_STATUS.md` "방법론 게이트" 항목14 追記,
    `../CONSENSUS.md` §5-6 追記(2026-09-10).
    ★★★★**追記(2026-09-10, doc-steward, 번호 불일치 확정 정리 —
    사용자 지시, 새 성능 판정 0건)**: 바로 위 追記가 남긴 "게이트
    #14, 다른 곳에서는 '게이트 #18'로도 인용됨"을 **확정**한다 —
    **정본 번호는 오직 게이트 #14 / 이 항목(§3 항목27)뿐이다.**
    "게이트 #18"·정의문을 붙인 "항목18"로 이 개념(저장소가 같은
    진단을 두 번 냈는데 정본 라이브러리가 안 바뀌면 도구 규율
    실패)을 부르는 표현은 전부 **오인용**이다. 사실 확인(원문
    인용): (1) `PROJECT_STATUS.md` 방법론 게이트 레지스트리의 실제
    **#18**은 2026-08-09(E-A) 신설 "과부하 arm 비교는 시스템
    상수가 아니다"이며 **§3 항목32**와 대응한다 — 신설 이후 그
    이름으로 재인용된 적이 한 번도 없는, 이 개념과 무관한 별개
    교훈이다. (2) `CONSENSUS.md` §3의 실제 **항목18**(2026-08-03
    4차 속행 신설)은 "자기가 검증하려는 코드를 복사한 게이트는
    항등식에 가깝다"이며 방법론 게이트 #9 재발 계열에 대응한다 —
    이것도 이 개념과 무관하다. (3) 오인용의 근원:
    `memory/deconfound-measurement-lessons.md`(장기 메모리 topic
    파일)는 이 두 정본 축과 무관한 **제3의 독립 내부 순번**(그
    파일 자체 1–117)을 쓰는데, **그 파일 자신의 18번째 항목**이
    우연히 이 개념(§3 항목27/게이트#14)과 정확히 일치한다(해당
    항목 본문이 스스로 "정본 `CONSENSUS.md` §1-1(rev13)·§3 항목27,
    `PROJECT_STATUS.md` '방법론 게이트' #14"라 명시하고 있다). 이후
    여러 세션이 "그 memory 파일의 항목18"과 "CONSENSUS §3의
    항목18"을 같은 것으로 오인해 존재하지 않는 별칭 "게이트 #18"을
    굳혔고, 이 오인용은 §3 항목58·59·69·117·123·135 및
    `PROJECT_STATUS.md` "방법론 게이트" #101·#103·#115 서술에
    재발했다(전수 조사, doc-steward, grep 근거). **정정 조치**: 위
    각 위치의 원문은 보존하고(이력 삭제 금지) 해당 지점마다 짧은
    오인용 정정 태그를 追記했다 — 각 사례가 "정본이 이미 가진
    진단이 흡수·조회되지 않았다"는 판정 자체는 유효하게 남고,
    바뀐 것은 **번호 표기뿐**이다. **앞으로 이 개념은 "게이트 #14"
    또는 "CONSENSUS §3 항목27"로만 인용한다.** 번호 축 자체의 일반
    규칙은 이 섹션(§3) 머리말의 "번호 축 안내" 참조.
28. ★★★★★**(2026-08-06, Gate 1, claims-auditor) 사전등록이 실행 전에
    "이건 항등식에 가깝다"고 자수했는데도 그 게이트로 판정을 냈다 —
    자수는 면죄가 아니다.** 방법론 게이트 #9(자기가 검증하려는 코드를
    복사한 게이트는 항등식에 가깝다, §3 항목18)의 **다섯 번째 재발**.
    `PREREG_GATE1_2026-08-06.md`는 제출 전부터 코드를 직접 추적해
    `adjust_stream_groups()`의 분기 구조상 "decode-busy ∧ prefill
    in-flight"가 곧 `idx∈{1,2}`와 사실상 동치임을 스스로 기록했다
    (§"게이트가 항등식인가"). 그런데도 그 조건으로 job 874478을
    돌리고 시간가중 100.00%를 "실질 산출"로 보고했다. **이번 재발의
    새 각도**: 이전 네 번은 사후에(결과를 본 뒤) 항등식임이 드러났지만,
    이번엔 **사전등록 문서 자신이 실행 전에 항등식 위험을 명시적으로
    자백**했다 — 그런데도 "그래도 돌린다"는 판단이 그 자백을 판정의
    면책 사유로 썼다. **항등식임이 사전에 확인되면 게이트를 고치거나
    실험을 바꿔야지, 자수만 해두고 원안대로 실행해서는 안 된다.**
    이 job이 그나마 정보를 준 것은 주 조건이 아니라 **여집합 두
    갈래**(B/C, 방법론 게이트 #10)였다는 사실이 이 교훈을 뒷받침한다
    — 판별력은 자수한 항등식 조건이 아니라 자수하지 않은 부분에서
    나왔다. 상세 §1-1(Gate 1 블록), `PREREG_GATE1_2026-08-06.md`
    §"게이트가 항등식인가".
29. ★★★★★**(2026-08-06, Gate 1, claims-auditor) 시간가중
    step-function 추정량의 두 가지 함정 — 둘 다 이번에 실증.**
    (i) **케이던스 불변성을 물리적 불변성의 증거로 쓰지 마라(항등식).**
    샘플링 케이던스를 k배 성기게 하면 이벤트 수는 대략 ÷k, 행당 dt는
    대략 ×k가 되어 시간가중 합(=Σ count×dt)이 근사적으로 불변한다 —
    `gate1_analyze.py`의 음성대조 C에서 "케이던스 8↔32에서 불변"이라는
    관측은 이 산술 항등식의 재현일 뿐, 서버의 실제 동작이 케이던스에
    둔감하다는 증거가 아니다. (ii) **행의 dt를 "다음 기록 행까지"로
    주면 비인접 구간이 오염된다.** 스냅샷 사이 간격이 서브샘플링으로
    벌어지면, 마지막 스냅샷의 "지속 시간"이 실제로는 그 뒤에 일어난
    다른 상태 전이까지 흡수해버린다 — pop A의 `t_total`이 이 오염으로
    rate2에서 35.0%(8.83 s/90 스텝, 단일 최대 1282.8 ms), rate3에서
    23.7% 부풀려졌다. `frac`(비율)은 분자·분모가 같은 오염을 공유해
    상쇄되므로 강건하지만, **`t_total`(절대량)은 강건하지 않다** —
    절대 시간을 인용할 때는 오염 방향과 크기를 반드시 병기한다. 상세
    §1-1(Gate 1 블록), `PROJECT_STATUS.md` "방법론 게이트" #15.
30. ★★★★★**(2026-08-07, G1-b, job 875293) 스코프가 좁은 주장을
    확장할 때는 인접한 한 점이 아니라 원 격자를 전부 재현하라 —
    양이 단조라는 보장이 없다.** rev14 §1-1의 "단일 분할 고정"은
    Zamba2 rate{2,3}만으로 얻은 결론이었다. `max(decode_running_
    batch_size)`가 rate 2→3에서 9→23으로 급증해 "rate 4에서 이미
    문턱(36) 근처"로 정성적으로 기대됐으나, **실제 rate 4는 18로
    rate 3보다 낮았다**(비단조, 원인 미해명). G1-b가 **rate 4만**
    돌렸다면 `max decode_bs=18 < 36`·`frac((54,54))=0`이 나와
    사전등록의 "확장" 규칙이 발화하고, 정본 문장의 범위를 873944의
    전 격자(rate 2–6)로 **넓히는 반대 방향의 오류**를 저질렀을
    것이다 — 실제로는 rate 6에서 `(54,54)`가 8.37% 등장해 그
    확장이 거짓임이 드러났다. 873944의 `MAIN_RATES` 전 격자
    `{2,3,4,6}`을 그대로(순서까지) 재현한 사전등록 설계가 이
    비단조성을 놓치지 않게 막았다. ⇒ 실무 규칙: 스코프 확장
    실험은 **경계 인접 한 점이 아니라 원 캠페인의 전 격자를
    재현**하고, 중간값에 대해 단조성을 가정하지 않는다. 상세
    §1-1(G1-b 철회 블록), `PREREG_G1B_2026-08-07.md`,
    `PROJECT_STATUS.md` "방법론 게이트" #16.
31. ★★★★**(2026-08-09, E-A, jobs 875654/875657/875661, claims-auditor)
    게이트를 지표에 걸 때는 primary뿐 아니라 보고되는 모든 블록에
    걸어라.** E-A의 F-E(정상상태 판정) 집행 수정이 사전등록 primary
    두 비교에만 적용되고 `secondary` 블록(throughput/goodput/
    ttft_p95/itl_p95)은 무방비였다 — 그리고 실제로 **그 무방비
    경로에서 인용이 일어났다**(`g2ea_analyze.py:662-680`, 인용
    금지 목록 항목2). 게이트를 설계할 때 "이 분석 스크립트가
    출력하는 모든 블록"을 나열하고 각각에 같은 정상상태 필터를
    적용했는지 확인하지 않으면, 판정 로직이 옳아도 우회 경로로
    비정상상태 수치가 새어나간다. 상세 §1-1(E-A 블록),
    `workspace/engine-port/results/p1_gates/gate2/PREREG_G2EA_
    2026-08-07.md`.
32. ★★★★**(2026-08-09, E-A) 과부하 arm과 정상 arm을 같은 제공
    rate에서 비교한 수치는 시스템 상수가 아니다.** E-A 8건 중
    7건은 F-E(정상상태 검정)가 발화해 부호만 인용 가능했다 —
    런길이 의존을 직접 실측하면 같은 셀·같은 arm 쌍의 지연차가
    프롬프트 60→120에서 **2.3–6.2×** 움직이는데, 유일한 정상상태
    셀(Granite r3)에서는 N=60→120이 1.20×에 그친다. ⇒ 지연·처리량
    격차의 "크기"를 헤드라인화하려면 먼저 그 셀이 정상상태인지
    검정하고, 아니라면 **부호만** 인용하고 크기는 지속가능-rate
    직접 대조(예: E-C)로 미룬다. 상세 §1-1(E-A 블록).
33. ★★★★**(2026-08-09, E-A) 사후 지정 셀 이동은 부호를 안
    바꿔도 인용 가능성을 만들 수 있다.** E-A의 유일한 인용 가능
    정량치(Granite rate3 +0.855)는 사전등록 이후 **선행 캠페인
    진단을 본 뒤 r4→r3로 재지정된 셀**에서 나왔다 — r4를
    유지했다면 이 캠페인은 인용 가능 셀 0개로 끝났을 것이다
    (`PREREG_G2EA_2026-08-07.md` §3 자기인지 위험 #2). 사후
    이동이 결과의 방향을 바꾸지 않았더라도, 그 이동 자체가
    "이 캠페인에 인용 가능한 무언가가 있다"는 존재 명제를 만든
    선택압이었다는 사실은 인용 시 반드시 병기한다. 상세
    §1-1(E-A 블록) C·D.
34. ★★★★**(2026-08-09, Gate 2 rev4 본 캠페인 R1′/R2′ 정본 반영 중
    발견) 사전등록 분석기가 계산하지 않는 비교는, 그 arm·n·raw
    데이터가 사전등록됐더라도 사후 비교다.** `PREREG_GATE2_2026-08-06.md`
    (rev4) §5.2 판정표는 "R1′/R2′ — A2 vs A4에 같은 TOST/우열 검정을
    적용"이라 적어 A2(`plainaux`)를 arm으로 사전등록했지만, 실제
    스코어러 `g2_analyze.py`는 `tost_equivalence`를 코드 전체에서
    **1회만** 호출하고(`:543`) 그 입력은 A3-vs-A4(`chunk512`-
    `agnostic`, `:538-539`)뿐이다 — A2는 `:734`에 서술 문장으로만
    등장한다("A1/A2/A4 data … remain valid regardless"). **"arm이
    사전등록 표에 있다"와 "그 arm 쌍의 비교가 사전등록 스코어러에
    구현돼 있다"는 다른 명제다.** 항목33("사후 지정 셀 이동")의
    형제 사례 — 이번엔 셀이 아니라 **비교 자체**가 저장된 primary
    산출물(`per_arm_x60`) 위에서 사후 계산됐다(메인 세션, 2026-08-09).
    결과의 방향(A4 우세, 부호 10/10)이 바뀌지는 않았으나, 실무
    규칙: 사전등록 판정표에 적힌 비교마다 그것을 실제로 계산하는
    스코어러 코드 줄 번호를 대조하라 — 표에 문구가 있다고 스코어러
    코드에도 구현이 있다고 가정하지 마라. 상세 §1-1(rev4 본 캠페인
    블록).
    ★**새 사례(2026-08-11, Gate 2-S 첫 유효 결과, claims-auditor) —
    "식별자 수입 ≠ 거동 수입".** `g2s_analyze.py:63`가
    `MIN_COVERAGE=0.98`이라는 **상수**를 `gate1b_analyze.py:49`에서
    가져왔지만, 그 상수를 실제로 집행하는 **규칙**은 가져오지
    않았다(원본 코드에서 이 상수를 쓰는 곳은 `gate1b_analyze.py:250`
    뿐이고 그 로직은 이식되지 않았다). 이 캠페인에서는 4셀 전부
    253–427 에피소드로 여유가 있어 수치 결과에 영향은 없었으나,
    provenance 결함 자체는 실재한다 — 상수 이름이 같다고 그 상수가
    하는 일까지 같이 넘어온 것은 아니다. 상세 §1-1(2026-08-11
    Gate 2-S 블록).
35. ★★★★**(2026-08-09, job 874601 G3 라벨 정정 — 최초 정식 등재)
    측정 실패를 게이트 실패로 라벨링하지 마라 — 이 프로젝트의
    서명 오류이며 이 항목까지 6회 재발했다.** `g2holb_report_
    zamba2_874601.json`은 4 arm 전부 `result:"FAIL"`로 저장됐으나
    실제로는 sha 추출기가 응답 스키마를 못 읽은 `KeyError:'text'`
    (하네스 결함)였고 Phase B 자체가 실행되지 않았다 — 출력이
    갈라졌다는 증거(정확성 반증)가 전혀 아니다. **이 패턴은 이
    프로젝트에서 이번이 처음이 아니다** — 핸드오프
    `session_handoff_2026-08-09.md` §1이 이미 **5회**를 서술로
    기록했다(텔레메트리 드롭 카운터 자기검열 / `UNSCOREABLE`을
    강등으로 읽음 / HTTP 400을 G3 FAIL로 / G5의 귀무-채택형 기준
    (§3 항목 미부여 상태로 위 rev18 A절에서 재채점됨) / 프로브의
    stderr 오염) — **그러나 canon(§3·"방법론 게이트")에는 이
    패턴을 다루는 번호가 이번까지 없었다**(전수 검색 확인, 2026-08-09)
    ⇒ 이번이 **최초 정식 등재**이며 카운트는 소급 반영해 **6**으로
    시작한다. 실무 규칙: 게이트/correctness 스크립트가 `FAIL`을
    반환하면, 그 전에 **하네스 자체가 데이터를 만들어냈는지**
    (null 필드·예외·스키마 불일치)부터 확인하라 — `FAIL`이라는
    문자열은 "가설이 거짓"과 "측정이 실패"를 구분하지 않는다.
    상세 §1-1(2026-08-09 두 번째 정본 반영 건 B절).
    ★**갱신(2026-08-10) — 일곱 번째 재발, 질적으로 다른 종.** job
    876699(T4-1)에서 `--time=1:00:00` TIMEOUT의 진짜 원인은 `ON+
    chunk512`의 첫 multi-chunk generate가 ~52분 무응답한 단일 호출
    스톨이었다(같은 job `OFF+chunk512`는 동일 프롬프트 ~1초). **옛
    `g2det_analyze.py`가 그 상태(ON chunk512 `n_total=0`)에 대해
    `REFUTED — reduction-order is not the (sole) cause`를 반환하고
    있었다**(`on_clean = n_total > 0 and ...`이 False로 떨어져
    REFUTED 분기로 통과) — 52분짜리 하네스 스톨이 실질적 음성
    결과로 발표될 뻔했다. **재발 1–6과의 질적 차이**: 1–6은
    라벨·해석 오류였고 **사람이** 문서/보고 단계에서 잡았다. 이번
    (7)은 **분석 코드 자신이 거짓 음성(REFUTED)을 산출**했고, 막은
    것은 도구가 아니라 experiment-runner가 `INCOMPLETE`로 보고하며
    사전등록이 열거하지 않은 조건이라고 채점을 거부한 **실행자
    규율**이었다 — 도구가 사람보다 관대했던 최초 사례. **사후
    완화가 아니다**: 사전등록 REFUTED 조건은 "ON이 어느 rep에서든
    self-mismatch ≥1"인데 rep 0개면 그런 관측 자체가 없다 — 옛
    코드는 규칙의 재해석이 아니라 **버그**였다. 수정(2026-08-10,
    `g2det_analyze.py`)은 이 경우 `NO VERDICT (MEASUREMENT
    ABSENT)`를 반환하도록 가드를 추가했고, 데이터가 있을 때의
    CONFIRMED/REFUTED 분기(5-케이스 매트릭스)는 **불변**임을
    확인했다. **재발 카운트: 6 → 7.** 상세 §1-1(2026-08-10 세 번째
    정본 반영 건 A절), 원자료 `workspace/engine-port/results/
    p1_gates/gate2/g2det_876699.out`·`g2det_876699.err`·
    `g2det_analyze.py`.
    ★**追記(2026-08-26, NSL ③②E-B 묶음 규칙층 감사 D1) — 이
    항목 계열의 최신 재발, ★반대 방향.** 이전 재발들은 대부분
    "측정이 실패했는데 실패를 가설의 반증으로 읽음"이었다. 이번은
    거울상이다 — `score(saturated="no", n_firings=4000)`가
    `WORKLOAD_NOT_SATURATING`(판정 제외)을 반환해 **실질 성공을
    버렸다**: `saturated`의 정의(`running_bs ≥ cap`)는 감사가
    이미 무효화한 바로 그 점 술어인데, 저장소 자신의 데이터
    (`g16_blk1_d44_boot1_884336` 재집계)가 등록된 rate-3 부팅
    4개가 정확히 그 세계(≈0.7 GPU-hr)임을 보여준다 — **게이트가
    반대 방향으로 열려도 같은 가족**임을 확인한 사례. 정확한
    전역 재발 횟수는 이 항목 원문 전체 개정 이력에서 확인할 것
    (본 追記는 그 카운트를 갱신하지 않는다). 상세 `workspace/
    engine-port/results/nsl_lever/audit_nsl_bundle_2026-08-26/
    VERDICT.md` D1, `PROJECT_STATUS.md` "방법론 게이트" #21
    追記와 대응.
    ★**追記(2026-08-28, TC1 rev2 규칙층 감사 B29) — 판정서
    자신이 최강 증거를 안 적는 형태의 재발, ★역시 반대 방향.**
    F2 anchor 확정 프로브(job 896565)의 사전등록 결정규칙은
    `SW`(이동 횟수) 하나만으로 `F2_CONFIRMED`를 냈다. `SW=0`은
    **"컨트롤러가 anchor에 앉았다"**와 **"컨트롤러가 아예
    평가되지 않았다(측정 실패)"**를 구별하지 못하는데, 사전등록에
    이 둘을 가르는 liveness 절이 없었다 — 판정서(`f2_verdict_
    896565.md`)도 `SW=0`만 인용하고 그 구별을 적지 않았다. 재감사가
    서버 로그를 열어 `SLO-BIND 0줄` / `SLO-FEAS refused 152줄`을
    확인한 뒤에야 컨트롤러가 "죽은 게 아니라 살아서 막혔다"는
    사실이 드러났다(판정 `F2_CONFIRMED` 자체는 이 확인으로
    유지된다). 이번 재발은 항목35 6·7차와 달리 **판정 자체는
    옳았고 근거 문서의 완전성만 결여**됐다는 점에서 새 부류다 —
    측정량이 두 가지 다른 물리적 상태를 하나의 숫자로 접을 때는
    liveness/생존 증거를 판정서 본문에 명시적으로 병기하라. 상세
    `workspace/engine-port/results/tc1_model_attrib/
    audit_tc1_rules_rev2_2026-08-28/VERDICT.md` B29,
    `PROJECT_STATUS.md` "방법론 게이트" #21 追記와 대응.
36. ★★★**(2026-08-09, engine-porter 발견 + 메인 세션 노출범위
    실측) 통계 라이브러리의 조용한 폴백은 아티팩트에 기록되지
    않는다 — 분석 재현 시 인터프리터 환경을 아티팩트에 남겨라.**
    `g2ea_analyze.py:84-87`는 `scipy` import 실패를 조용히 흡수하고
    (`_scipy_stats=None`), `t_cdf()`(`:156-159`)는 그 경우 **모든
    df에서** Student-t 대신 정규 CDF로 근사한다 — 커밋된
    `g2ea_report_*.json`의 `p_tost`가 정확히 `1.0`인 것이 그 흔적
    이다. `t_ppf()`(`:142-153`)는 df 1–10·p∈{.95,.975}에 한해서만
    하드코드 표로 정확하고 그 밖은 무조건 `1.96`을 반환한다. 산출물
    JSON은 이 인터프리터 상태를 **어디에도 기록하지 않는다** —
    메인 세션이 `raw_ci` 폭을 역산해서야(implied_t = 2.2621…
    = t(.975,df=9), 1.96이 아님) CI 자체는 df=9 표값과 일치해
    오염되지 않았음을 사후 확인할 수 있었다. **게이트 #14 계열**
    (n≤8 `paired_bootstrap_ci` undercoverage, §3 항목27)과 뿌리가
    같다 — 통계 함수의 정확도가 **실행 환경(라이브러리 가용성)에
    조건부**인데 그 조건이 산출물에 남지 않으면, 몇 달 뒤 같은
    파이프라인을 다른 인터프리터에서 돌린 사람은 자신이 다른
    숫자를 재현하고 있다는 것조차 모른다. 실무 규칙: 통계 계산에
    쓰는 라이브러리가 선택적 의존성이면 (i) import 성공 여부를
    산출 JSON에 필드로 남기고, (ii) fallback 경로가 근사임을
    stdout에 경고로 남기고, (iii) fallback의 유효 df 범위를
    코드 주석이 아니라 데이터로 노출하라. **이 사건 자체는 정본
    수치를 오염시키지 않았다**(이 캠페인의 관측치가 0.05 경계에서
    멀어 판정 불변) — 등재하는 것은 수치 정정이 아니라 이 도구
    규율뿐이다. 상세 §1-1(2026-08-09 두 번째 정본 반영 건 C절).
37. ★★★**(2026-08-10, engine-porter 발견 + 메인 세션 코드 직접
    확인) 공유 하네스의 무한 대기 — 도구 규율, 항목35와 뿌리 사건은
    같으나 레슨은 다르다.** `g2_holb_phaseA_lib.sh`의 `greedy_call`
    이 **`--max-time` 없는 raw curl**이었고, 이 디렉터리의 **모든
    캠페인**(g2ctrl/g2ea/g2holb/g2det)이 이 함수를 공유해서 쓴다.
    소비자 10개를 전수 확인한 결과 **4개가 타임아웃을
    `FAIL`/`SMOKE_FAIL` 계열로 채점**하고 있었다(항목35의 `g2det_
    analyze.py` 포함). 수정: `--connect-timeout 10 --max-time
    180`(env `G2_GREEDY_CONNECT_TIMEOUT`/`G2_GREEDY_MAX_TIME`로
    재정의 가능), curl 종료코드 28을 `STATUS=TIMEOUT`으로
    `STATUS=ERROR`와 구별, **SHA를 아예 방출하지 않아** mismatch
    채점이 구조적으로 불가능, 사이드카 `.status.json`. 기본값 180s
    는 **측정 근거**로 정당화됐다 — 이 디렉터리 아카이브 응답
    **n=64**(jobs 874602/874628/874633/874635/875344/875346/
    875610/875611/876699, 4 arm × 2 모델)의 서버측 `e2e_latency`가
    median 0.978s / p90 2.534s / **max 6.605s**(최악 관측의 27배,
    중앙값의 184배) — 메인 세션이 `g2_holb_phaseA_lib.sh:102-139`
    주석의 근거 문단을 코드에서 직접 대조해 확인. 정상 경로는
    아카이브 64개 + 합성 실패 9종 재생으로 **73/73 byte-identical**
    검증됐다(engine-porter 보고 — 메인 세션은 이 재현 스위트 자체를
    독립 재실행하지 않음, 근거 아티팩트 경로 미확인이라 캐비어트로
    남긴다). **실무 규칙**: 공유 하네스 함수 하나가 여러 독립
    캠페인의 correctness 채점 경로에 들어가면, 그 함수의 실패 모드
    (특히 무경계 대기)는 **한 캠페인이 아니라 그 함수를 쓰는 모든
    소비자의** 위험이다 — 소비자별로 타임아웃을 막지 말고 공유
    지점에서 한 번 막아라. 상세 §1-1(2026-08-10 세 번째 정본 반영
    건 B절), 원자료 `workspace/engine-port/results/p1_gates/gate2/
    g2_holb_phaseA_lib.sh`.
38. ★★★**(2026-08-11, Gate 2-S 첫 유효 결과, claims-auditor 적대
    감사) `any()` over n reps 형태의 스크린은 귀무 발화율이
    1−(1−α)ⁿ이며, 인용 자격을 사실상 무작위로 배정한다.** Gate 2-S
    의 인용 가능 셀 선별 필터가 이 형태였고, α=0.05·n=10에서
    귀무(효과 없음) 상황에서도 **40.1%**(=1−0.95¹⁰, 메인 세션
    재계산 일치)의 확률로 "이 셀은 인용 가능"이 발화한다 — 인용
    가능 셀이 나머지 3셀과 물리적으로 다르다는 근거가 아니라 다중
    시행의 산술적 산물일 수 있다는 뜻이다. 실무 규칙: 여러 rep·셀에
    "하나라도 조건을 만족하면" 식의 OR형 스크린을 인용 자격 게이트로
    쓸 때는 그 스크린 자체의 귀무 발화율을 먼저 계산하고, 그 값이
    무시할 수 없이 크면(여기서처럼 40%대) 그 사실을 인용 시 병기하라
    — 결과 자체를 무효화하지는 않되(부호·크기는 그대로 유효), "이
    셀이 지정 셀"이라는 특권적 지위는 취소된다. 상세 §1-1(2026-08-11
    Gate 2-S 블록 금지 항목⑥).
39. ★★★**(2026-08-11, Gate 2-S 첫 유효 결과, claims-auditor 적대
    감사) 코드가 산출하기로 되어 있는 진단 필드가 실제로는 산출되지
    않을 수 있다 — 관측자 대칭 보고도 예외가 아니다.** `PREREG_
    GATE2S_2026-08-09.md` §6.3-6이 명시한 관측자 대칭 진단 필드
    (`dropped_events`/`writer_error`)가 이번 캠페인 산출물에
    **산출되지 않았다** — 감사자가 원자료에서 오프라인으로 복구해
    전부 0임을 확인했다(간극 자체는 실재했다는 뜻, 값이 0이었던 것은
    결과일 뿐 사전등록이 요구한 자동 산출 경로가 작동했다는 증거가
    아니다). 실무 규칙: 사전등록이 "이 필드를 보고한다"고 적었다고
    그 필드가 실제로 산출됨을 가정하지 마라 — 채점 전에 산출물
    스키마를 사전등록 문서와 직접 대조하고, 빠진 필드는 (있었다면
    나왔을 값이 아니라) **산출 경로의 결함**으로 기록하라. 상세
    §1-1(2026-08-11 Gate 2-S 블록).
    ★**여덟 번째 재발(2026-08-11, E1 addendum, 직전 회차 등재
    직후)**: `PREREG_G2S_E1_ADDENDUM_2026-08-11.md` §4가 명시한
    서술 전용 진단("rep 경계에 인접한 행이 pop A인 건수")이
    산출되지 않았다 — `g2s_e1_premise.py:28` docstring은 `classify()`
    를 수입 목록에 적었으나 실제 코드에서 한 번도 호출되지 않는다.
    판정에는 영향이 없었으나(그 진단은 서술 전용이지 판정 입력이
    아님), 같은 서명이 바로 앞 회차(항목39 자신)에 정식 등재된
    직후 재발했다는 사실은 이 실패 모드가 "안다고 없어지지 않는다"는
    걸 보여준다.
    ★**세 번째 재발, 그러나 이번엔 등재 시점에 닫혔음(2026-08-16,
    R2 재분석 rev1→rev2)**: `oracle_reanalysis_2026_08_16.py` rev1은
    §1-32의 `+1.79%p CI [+0.917,+2.625]`를 **산출하지 못했다** —
    `unpaired_bootstrap_ci`가 import만 되고 한 번도 호출되지 않았고
    `bootstrap_over_arms`는 죽은 코드였다(JSON에도 없었다). 2026-08-14
    E-1a·2026-08-16 C2-R와 동형인 패턴이 다시 나타난 것 — 다만 이번엔
    claims-auditor 적대 감사가 rev1 제출 **직후**(같은 등재 사이클
    안에서) 잡았고, rev2가 실제로 배선해 25개 비교를 JSON으로 산출
    (AST 스캔으로 미참조 함수 0건 확인)했으며 감사의 독립 재구현값과
    소수 셋째 자리까지 일치함을 확인했다. 재발 카운터는 올리되
    **"미해결"로 남기지 않는다** — 닫힌 사례로 기록. 상세
    `../workspace/engine-port/results/slo_sched/
    ORACLE_REANALYSIS_2026-08-16.md` rev1→rev2 변경표.
40. ★★★**(2026-08-11, Gate 2-S 1차 실행 실패 후속) 대형 캠페인
    제출 전 배관 스모크를 규율로 등재한다 — 스모크의 PASS는
    성능 판정에 아무 정보도 주지 않는다.** Gate 2-S 1차 실행(jobs
    877107/877109, 6.40 GPU-hr, `COMPLETED exit 0:0`)은 스코어러가
    `KeyError: 'itls'`로 죽어 사전등록 primary를 **0개** 냈다
    (하네스 결함 6건, §1-1 2026-08-10 세 번째 정본 반영 건 참조).
    재실행 전에 돌린 **배관 스모크**(job 877593, 6분 40초 =
    **0.11 GPU-hr**, n=1)가 결함 6(rep glob이 telemetry 파일을
    삼키고, **분류기 자신이 오분류**해 exit 21[GPU 재실행 필요]을
    냈어야 할 자리에 20을 내던 문제)을 잡았다 — 분류기를 그대로
    믿고 재실행했다면 6.40 GPU-hr가 다시 낭비됐을 것이다(**약
    60배** 비용 절감, `session_handoff_2026-08-10.md` §2.6–2.7).
    **발동 조건(구체 — 조건 없는 규율은 지켜지지 않는다)**: 캠페인의
    하네스·스코어러 코드가 **직전 감사 통과 캠페인과 diff가 있고**
    (신규 작성 포함), 예상 GPU 비용이 **≥1 GPU-hr**(스모크 통상
    비용 0.1–0.2 GPU-hr의 대략 10배 이상)이면, 본 제출 전
    **최소 rep(n=1–2) 스모크**를 선행한다. 스모크는 (a) 실제 실행
    경로로 (b) 실제 스코어러가 소비할 산출 스키마를 만들고 (c)
    계약 위반(필드 누락·행 수·타입) 0건을 확인한 뒤에만 본
    캠페인을 제출한다. **면제**: 하네스·스코어러가 이전 감사 통과
    캠페인과 diff 0(바이트 동일)이면 생략 가능. **이 게이트는 결과
    채점 게이트가 아니라 배관 게이트다** — PASS는 그 자체로 어떤
    성능 판정도 licence하지 않는다(§0.0류 항등식으로 재해석 금지).
    ★**따름정리(실무 규율)**: 스모크의 판정 코드 자신을 무조건
    신뢰하지 마라 — 이 사례에서도 분류기 자신이 결함 6(오분류)을
    냈고 잡은 것은 사람(메인 세션)의 원자료 직접 대조였다(항목35·
    방법론 게이트#21과 같은 뿌리: "판정 코드가 스스로 오판할 수
    있다"). 상세 `session_handoff_2026-08-10.md` §2.6–2.7, 원자료
    `workspace/engine-port/results/p1_gates/gate2/
    g2ssmoke_verdict_877593.txt`·`g2ssmoke_877593.out`·
    `g2ssmoke_manifest_877593.txt`·
    `g2ssmoke_scoreout_zamba2-27b_877593.txt`(수정 금지·인용만).
    `PROJECT_STATUS.md` "방법론 게이트" #26 동반 갱신.
41. ★★**(2026-08-11, G1-c, job 877974) 결정량의 밀도 의존성을 먼저
    따져라 — "sparse 텔레메트리로는 낼 수 없다"는 주장은 어느
    통계량에 대한 것인지 먼저 밝혀야 한다.** §8.9.1의 in-job
    반증기가 VERIFIED를 못 내는 것은 설계상 단방향이기 때문만이
    아니라 실제로 밀도(`PDMUX_TRACE_FORCE_PREFILL=0`, ~1/32)에도
    의존했다. 그런데 `max(decode_bs)`는 스케줄 그리드를 population과
    무관하게 표본추출하므로 **sparse 텔레메트리에서도 나온다** —
    Gate 2-S 자신의 A4 원자료(877756/877757)에서 사후 산출한 값이
    r3=10·r4=13(rep별 [9,13], claims-auditor 산출)이었다. 즉 "전제
    검증의 경험적 절반(`max_decode_bs<36`)은 새 GPU 캠페인 없이 이미
    지불돼 있었다" — G1-c가 실제로 추가한 것은 `frac((54,54))`의
    **고밀도 직접 관측**과 양성대조뿐이다. 실무 규칙: "이 라벨은
    오직 새 캠페인만 낼 수 있다"는 서술은 반드시 **어느 통계량**에
    대해 참인지 한정하라 — 밀도에 둔감한 통계량과 민감한 통계량을
    뭉뚱그리면 실험의 필요성을 과장하게 된다. 상세 §1-1(2026-08-11
    G1-c 블록), `PROJECT_STATUS.md` "방법론 게이트" #27.
42. ★**(2026-08-11, G1-c) 실험이 무엇을 풀어주는지가 코드 사실인지
    추정인지, 실행 전에 코드로 확인한 뒤 정당화하라.** 이번 세션
    초기 동기 서술("전제가 VERIFIED되면 Gate 2-S 크기 인용 셀이
    1→3개로 는다")은 실행 후 원자료·코드 대조로 반증됐다 — 크기
    인용을 막는 것은 `premise` 라벨이 아니라 독립 산출되는 F-계열
    gate였다(`g2s_analyze.py:1157-1161`). 이번엔 실험 자체가
    0.10 GPU-hr로 저렴해 피해가 작았지만, 원칙은 비용 규모와
    무관하다: 실험을 정당화하는 문장이 "이 실험이 풀어줄 것"이라고
    서술하는 대상은, 실행 전에 그 서술을 산출 코드와 직접 대조해
    코드 사실인지 서술자의 추정인지를 구별해야 한다 — 대조하지
    않으면 예산·시간을 실제로 풀리지 않는 것에 쓸 위험이 있다.
    (관련: 항목19 "사전등록 표의 비교 문구와 스코어러 구현은 다른
    명제다" — 이번은 그 패턴이 분석 결과가 아니라 **실험 동기
    서술**로 옮겨간 사례.) 상세 §1-1(2026-08-11 G1-c 블록),
    `PROJECT_STATUS.md` "방법론 게이트" #28.
43. **(2026-08-11, G1-c, engine-porter 이관 대기) `compute_coverage`
    류(span 기반: `(min(last,t1)−max(first,t0))/(t1−t0)`) 지표는
    내부 구멍에 맹목이다.** `gate1c_analyze.py:90-99`가 rate별 창의
    첫·마지막 스냅샷만으로 "coverage=100.00%"를 냈으나 실제로는 창
    내부에 유의한 공백이 존재했다(예: rate2 내부 최대 gap
    2.749s = 창의 4.10%). 이번 판정에는 영향이 없었다(양성대조·
    grid-completeness가 독립적으로 결측 0을 확인) — **무해했던
    것은 우연이지 정의의 방어력이 아니다.** 실무 규칙: span 기반
    coverage를 보고할 때는 **최대 내부 gap**을 함께 병기하라.
    `pdmux_eval/analyze.py`로 이 지표를 이관할 때 반영할 것. 상세
    §1-1(2026-08-11 G1-c 블록), `PROJECT_STATUS.md` "방법론 게이트"
    #29.
44. ★★**(2026-08-11, E1 addendum, claims-auditor) 저장소가 이미
    "이 경로는 없다"고 명시적으로 써 둔 지점 옆에서 다른 통계량이
    낸 "경로"는, 자기인지 자백만으로는 재감사를 면제받지 않는다 —
    스코어러의 부정 선언문(negative invariant string)을 grep해
    대조하는 것이 감사 절차의 일부여야 한다.** `g2s_analyze.py:682`의
    `falsifier()`는 결과 문자열에 문자 그대로 `"NO UPGRADE PATH
    EXISTS -- state stays 'unchanged'"`를 기록해 둔다 — 이것은
    `frac(idx2)` 통계량에 대한 설계 불변식(§8.9.1 안전장치)이다. E1은
    **다른** 통계량(`max(decode_bs)`)으로 사실상의 "업그레이드"를
    냈고, prereg 자신도 §1에서 "이 통계량엔 §8.9.1의 단방향 안전성이
    자동 상속되지 않는다"고 자백하며 재감사를 요청했다 — 그 자백이
    있었기 때문에 이번엔 위험이 감사로 흡수됐다. 실무 규칙: (i)
    사전등록/addendum이 기존 negated-invariant를 우회하는 새
    통계량을 도입하면, 그 통계량이 실제로 독립적인지(다른 표본·다른
    가정·다른 자유모수)를 **코드 대조로** 확인하기 전까지는 감사자가
    최우선으로 검토할 항목으로 표시한다. (ii) 자기인지 자백(§0류
    경고문)은 필요조건이지 충분조건이 아니다(항목9 "자수는 면죄
    아님"의 구체화). 상세 §1-1(2026-08-11 E1 addendum 블록),
    `PROJECT_STATUS.md` "방법론 게이트" #30.
45. ★★**(2026-08-11, E1 addendum, claims-auditor) 구간 안에서
    관측되지 않은 sup을 bound하려면, 표본들 사이의 최대 변동(인접
    샘플 차이)이 아니라 그 구간에 대해 실제로 성립하는 확률모델에서
    유도한 상한을 써야 한다 — 전자는 점추정이고 후자만 bound다.**
    메인 세션이 처음 제안한 "인접 관측 사이 최대 변화량"류 bound는
    claims-auditor가 기각했다 — 그것은 관측된 값들 사이의 국소
    변동성을 재는 점추정 성격의 양이지, 32-스텝 샘플링 간격
    내부에서 도달했을 수 있는 진짜 sup의 확률적 상한이 아니다.
    감사자가 제시한 실제 bound(`sup ≤ in-system + Poisson(λ·dt)`,
    도착과정 가정만 추가·자유모수는 그대로 0)는 셀별로 25/41/24/27을
    내며, 이 중 Zamba2 r3(41)는 q=1e-6에서 이미 문턱 36을
    넘는다 — 잘못된 bound를 썼다면 이 경계 사례를 놓쳤을 것이다.
    실무 규칙: "bound"라고 부르는 양을 볼 때마다 그것이 어떤 확률
    모델의 꼬리 분위수인지, 아니면 그저 관측값들의 최대 차이인지
    구별하고, 후자를 전자로 오인해 채택 근거로 쓰지 않는다. 상세
    §1-1(2026-08-11 E1 addendum 블록), `PROJECT_STATUS.md` "방법론
    게이트" #31.
46. ★★**(2026-08-11, 트래픽·roofline 진단, result-analyst) 다른
    캠페인·다른 스케일에서 수입한 보조 수치는 기준(basis)이 같은지
    검증하라 — 항목34("사전등록 표의 비교 문구와 스코어러 구현은
    다른 명제다")의 숫자 층 변형.** `workspace/engine-port/results/
    s8_scaleup/FINDINGS_8B_2026-07-28.md` §2.1의 "1차 weight-traffic
    추정(M 5.40/T 6.17/H 7.66 GB, H/M=1.42)"은 2026-07-28·2026-08-04
    두 차례 감사를 통과했으나, 실은 **7-8B 캠페인 문서에 3B급 모델
    (state-spaces/mamba2-2.7b, Qwen2.5-3B, Zyphra/Zamba2-2.7B)의
    수치가 섞여 들어와 있었다** — 체크포인트 파일 크기·safetensors
    텐서 합을 실측 대조해 3자리까지 정확히 일치시켜 출처를 확정.
    게다가 M·T는 체크포인트 바이트인데 H만 호출-인지(shared block
    재독출 곱한) 트래픽이라 **기준까지 혼합**돼 1.42×가 만들어졌다
    (같은 3B 격자·같은 기준이면 0.985). 실무 규칙: 보조 수치를
    논증에 수입할 때는 (i) 어느 캠페인·어느 모델 스케일의 것인지
    (ii) 무슨 기준으로 낸 것인지를 수치 옆에 명시하고, 같은 문서
    안의 다른 수치와 기준이 다르면 비율을 만들기 전에 통일하라.
    상세 `PROJECT_STATUS.md` "방법론 게이트" #32, `TRAFFIC_ROOFLINE_
    DIAGNOSTIC_2026-08-11.md` §7.
    ★**새 사례(2026-08-14, doc-steward, E-3 realized SM count 프로브의
    부수 발견) — 이번엔 숫자 층이 아니라 하드웨어 식별 층이고, #32를
    만든 바로 그 문서가 같은 종류의 오류를 두 번 냈다.** 위 §2.1 수치
    혼입을 잡아낸 바로 그 `TRAFFIC_ROOFLINE_DIAGNOSTIC_2026-08-11.md`가
    `nvidia-smi -q`로 하드웨어를 식별한 노드(로그인 노드 glogin01,
    `A100 80GB PCIe`)가 실제 측정이 실행된 노드(컴퓨트 노드 gpu36/
    gpu38/gpu40, SXM4)와 **달랐다** — `s8_scaleup/` job 아티팩트
    전체에 `"A100 80GB PCIe"` 문자열이 **0건**(job 882374로 컴퓨트
    노드가 `NVIDIA A100-SXM4-80GB`임을 직접 확인, `scontrol show node`로
    gpu36·gpu40·gpu43 동일 feature 확인). 정정: 사양 BW 1935→2039 GB/s,
    achieved_BW 비율 48–61%→45.4–57.7%, ridge 161→153 FLOP/byte — 어떤
    판정도 뒤집히지 않으나(오히려 강화) 출처 층이 하나 더 있음을
    보여준다. 실무 규칙 추가: **하드웨어 사양을 인용할 때는 측정이
    실제로 실행된 노드에서 읽어 job 아티팩트에 기록하라** — 로그인
    노드와 컴퓨트 노드가 다른 SKU일 수 있다(이 클러스터가 실제로
    그렇다: glogin01=PCIe, gpu36–43=SXM4). 상세 `PROJECT_STATUS.md`
    "방법론 게이트" #32(追記), `TRAFFIC_ROOFLINE_DIAGNOSTIC_2026-08-11.md`
    §11(addendum).
    ★**새 사례 2(2026-08-14, E-1a, B-4) — 이번엔 basis 미검증 수입이
    맞았던 사례(성공 사례로 등재).** C2 caveat이 인용해 온 "rep 간
    sd 0.01–0.07"은 basis(어느 캠페인·어느 쌍인지)가 적혀 있지 않은
    수입값이었다. 2026-08-14 E-1a가 원자료(`bsweep_regime/
    e1a_preanalysis_2026-08-14.json`의 `T3_sd_eps`)에서 **직접
    측정**해 `sd_rep(ε, 44→92)` = Ha8 0.0102·T8 0.0083(ITL 수준 rep
    CV 0.2–0.7%)로 대체했다 — 44→92 쌍·Ha8/T8 2 arm·이 격자
    한정이라고 스코프도 함께 명시. 실무 규칙(강화): basis를 모르는
    수입값을 발견하면 **금지만 하지 말고, 가능하면 그 자리에서
    직접 재측정해 대체**하라 — 이번엔 GPU 비용 없이(기존
    캠페인 원자료 재분석) 가능했다. 상세 `PROJECT_STATUS.md` "8B
    decode-SM 민감도 측정 노트"(rep 분산 실측값 단락).
47. ★★★**(2026-08-14, doc-steward, 2026-08-11 세션의 GPU 실험 4건
    검토 재해석 — 새 측정 아님, 규율 개정 권고) 게이트의 발동 조건
    주어가 단수 "캠페인"이면 <1 GPU-hr 조각으로 쪼개 회피할 수
    있다.** 방법론 게이트 #26(대형 캠페인 제출 전 배관 스모크, 항목
    40)의 발동 조건은 "예상 GPU 비용이 ≥1 GPU-hr"였다. 2026-08-11
    세션이 준비했다가 사전등록 부재로 제출하지 않은 GPU 실험 4건
    (P1 · E1-b/E1-c · `%smid` P1+P2 · G1-a)은 개별 예상 비용이
    0.1–0.7 GPU-hr로 각각 문턱 아래지만 **합은 ≈1.15–1.65 GPU-hr**
    로 문턱을 넘는다 — 트리거가 캠페인 단위인 채로 있으면 넷 다
    스모크 없이 통과한다. 이 넷은 우연히 같은 시점에 준비된 것이
    아니라 실제로 결합돼 있다: 같은 매니페스트 트립와이어
    (`g2s_run.sbatch:81-89`의 `added==2 ∧ removed==0`,
    `gate1b_run.sbatch`·`gate1c_run.sbatch`의 `N_CHANGED==0 ∧
    N_ADDED==2`)를 공유하고, "dev 트리를 바꾸는 것은 G1-a 하나뿐이라
    나머지 셋(P1/E1-b·c/`%smid`)은 매니페스트 무변경이라 동시 제출이
    코드 사실로 안전하다"는 관찰 자체가 이 넷을 한 배치로 묶는
    근거였다(`handoff-report/session_handoff_2026-08-13.md` §2.5
    "GPU 실험 4건 실행 준비 검토"). 실무 규칙(개정): 배관 스모크
    발동 조건의 트리거 단위를 "캠페인 하나"에서 **"한 배치로
    제출되는, 신규/변경 코드를 공유하는 캠페인들의 합"**으로
    바꾼다 — 그 합이 ≥1 GPU-hr이면, 배치 안에서 하네스·스코어러에
    신규/변경분이 있는 캠페인마다 최소 rep 스모크를 선행한다(직전
    감사 통과 캠페인과 diff 0인 캠페인은 기존 면제 유지). 항목40
    (게이트 #26 본문)은 대체하지 않고 이 항목으로 追記한다 — 이
    개정을 적용해 실제로 스모크를 새로 돌린 사례는 아직 없다.
    상세 `PROJECT_STATUS.md` "방법론 게이트" #26(追記).
48. ★★★**(2026-08-14, doc-steward, 코드 직접 확인 — 새 측정 아님)
    "매니페스트 N/N sha 일치"는 런타임이 바이트 동일함을 함의하지
    않는다 — 매니페스트가 실제로 덮는 범위를 먼저 확인하라.**
    `workspace/engine-port/scripts/bootstrap/sync_engine_tree.sh`는
    정확히 **15개 파일만** sha256으로 해시한다(`:99-115`). 그 밖에서
    런타임 거동에 관여하는 것으로 확인된 것: (i)
    `sglang/srt/multiplex/pdmux_context.py` — `(74,34)` 등 파티션
    기대값을 만드는 `divide_sm()`이 여기 있고
    `multiplexing_mixin.py:28`가 이 파일을 import하지만, sync는 이
    파일을 **설치도 해시도 하지 않는다**(dev 트리 mtime 2026-04-06,
    sync가 만지는 형제 파일들의 2026-08-11과 불일치; 저장소
    `src/multiplex/`에 이 파일 자체가 없다). (ii)
    `sgl_kernel/spatial.py`(green-context 생성 원시함수) — dev
    트리(`sglang_engine_dev`)에는 아예 없고 venv 사이트패키지
    (`sglang_engine_venv/lib/python3.14/site-packages/sgl_kernel/`)
    에만 있다 — sync의 관할 밖. (iii) `src/patches/`의 패치 5개 중
    sync가 참조하는 것은 3개뿐(`pdmux_thread_local_role.patch`
    `:39`·`holb_probe_scheduler_hooks.patch`:`64`·
    `mamba2_pure_ssm_arch.patch`:`89`) — `nemotron_h_forward_split_
    prefill.patch`·`triton_backend_mambaish_vheaddim.patch`는
    저장소 전체 검색으로도 **어느 실행 경로에서도 적용되지
    않는다**(`env/dev_tree_edits.md` 항목6:35·항목7:43 자신의 서술도
    이 두 patch를 "Full method" 참고용으로만 가리킬 뿐 sync 대상으로
    적지 않는다). (iv) `env/dev_tree_edits.md` 항목 3·4·5·7
    (`hf_transformers_utils.py` 레지스트리·`configs/__init__.py`·
    `model_runner.py`·`triton_backend.py`의 Zamba2/v_head_dim 관련
    수동 편집)은 sync가 재적용도 해시도 하지 않는 **수동 편집**이고,
    항목 6·8·9(`models/{nemotron_h,falcon_h1,granitemoehybrid}.py`)
    는 sync 스크립트 자신의 주석(`:73-75` "still manual copies")이
    명시적으로 자백하며 해시 목록에도 없다.
    ⇒ **재현성 주장의 범위를 좁힌다**: "매니페스트 N/N sha 일치"가
    보증하는 것은 그 매니페스트가 나열한 **정확히 그 파일들**의
    바이트 동일성뿐이다 — 캠페인 간 "동등한 코드에서 실행됐다"는
    주장(Gate 1/`gate1b`/`gate1c`/Gate 2-S 트립와이어가 근거로 쓰는
    "13/13"·"15/15 sha 바이트 동일", 예: 아래 Gate 1 결과 블록의
    "매니페스트 13파일 SHA-256이 873944와 바이트 일치 … 커버 밖
    드리프트 없음")는 이 매니페스트가 나열한 파일 범위로 한정해서
    읽는다. **과잉 강등 금지 — 두 가지 구별 필수**: (a) 이것은
    **기존 성능 판정을 뒤집지 않는다**. 지금까지의 캠페인 사이에
    실제로 커버 밖 드리프트가 있었다는 증거는 없다(그런 주장도 하지
    않는다) — 좁아지는 것은 "매니페스트가 무엇을 증명하는가"라는
    **주장의 범위**뿐이다. (b) "패치 2개가 sync 경로에서 미적용"은
    "그 기능이 런타임에 없다"를 함의하지 않는다 — `nemotron_h.py`/
    `falcon_h1.py`처럼 해당 변경이 수동 편집으로 이미 트리에
    반영돼 있을 수 있다(사실 `dev_tree_edits.md` 항목6·7이 정확히
    그렇다고 기록한다). 확인된 것은 오직 "sync 스크립트가 그것을
    보장하지 않는다"까지다. 실무 규칙: 캠페인 간 코드 동등성을
    주장할 때는 그 근거로 쓰는 매니페스트/트립와이어가 **실제로
    무엇을 해싱하는지**(전체 소스 트리인지, 지정된 부분집합인지)를
    먼저 코드로 확인하고, 그 부분집합 밖의 런타임 의존성(외부
    패키지·미러 안 되는 헬퍼 모듈·수동 편집)이 있는지 별도로
    점검한다. 상세 `PROJECT_STATUS.md` "방법론 게이트" #33, 원자료
    `workspace/engine-port/scripts/bootstrap/
    sync_engine_tree.sh`(`:39-116`)·`workspace/engine-port/env/
    dev_tree_edits.md`(항목 3–9)·
    `handoff-report/session_handoff_2026-08-13.md` §4 "정본 등재
    후보 2건".
49. ★★★**(2026-08-14, doc-steward, 4건 사전등록 감사 결과 종합 —
    새 실험 아님) 사전등록은 규칙과 하네스를 한 번에 감사받으면
    안 된다 — 규칙 먼저 감사받고, 통과한 규칙에 대고 지은 하네스를
    다시 감사받아라.** 2026-08-14 하루에 사전등록 **4건**(LTSM P1 ·
    Gate 2-S E1-b/c · `%smid` R0 · E-1)이 감사를 받아 **3건 NO-GO,
    1건 CONDITIONAL-GO**가 났다. 넷 다 차단 결함이 **예외 없이
    스코어러·하네스 구현 층**이었고(결정 규칙 자체의 하자가 아니라),
    **GPU 0으로 발견 가능**했다. 더 나쁘게는 셋(LTSM P1·E1-b/c·E-1)에서
    **코드 자신이 잘못된 라벨을 산출**했다 — 사람이 사후에 오독한 것이
    아니라 도구가 실행 중 거짓 음성/양성을 냈다(항목35의 6·7번째
    재발과 같은 부류지만, 이번엔 **4건이 같은 날 동시에** 나타나
    패턴이 개별 사고가 아님을 보여준다). ★**개인 부주의가 아니라는
    증거**: 이 넷 중 E-1(`bsweep_regime/PREREG_E1_BSWEEP_REGIME_
    2026-08-14.md`)은 **메인 세션 자신이 작성**했고, 다른 세 건과
    **같은 종류의 결함**(하네스 배선 부재·수치 basis 미검증)을
    냈다 — 특정 에이전트나 특정 작성자의 습관이 아니라 "규칙과
    구현을 한 사전등록 문서에 같이 적으면 감사가 규칙 층에서 소진돼
    구현 층 결함이 새어나간다"는 **구조적 실패 모드**다. 실무 규칙:
    사전등록을 두 단계로 나눠 감사한다 — **(i) 결정 규칙만 먼저
    감사**(입력·임계값·판정 로직이 사전에 명시한 질문에 답하는가),
    **(ii) 통과한 규칙에 맞춰 하네스/스코어러를 구현한 뒤 그 구현을
    별도로 다시 감사**(GPU 0 스모크로 각 분기가 실제로 발화하는지
    확인). 한 번에 제출하면 감사자가 규칙의 타당성에 주의를 쓰는
    동안 구현 버그가 나란히 통과한다. 메모리
    `deconfound-measurement-lessons.md` 항목34와 대응. 상세
    `PROJECT_STATUS.md` "다음 실험 gate" #11(4건 레지스트리)·"방법론
    게이트" #34.
50. `POST-HOC · NOT BLIND · NOT PRE-REGISTERED · PRODUCER-INCOMPLETE.`
    ★★**(2026-08-14, E-1a Tier 2 T2-1, claims-auditor 조건부 채택 —
    §1-1 성능 절에는 반영하지 않는다, 새 정책 주장 아님)** 사후 회귀
    `S(B)=k+b·Δw`(`Δw`=T8−Ha8 weight-traffic share 차)의 절편 `|k|`는
    12개 적합 전부에서 **[0.051, 0.082]**이고 B=1 포함 여부로 부호가
    뒤집힌다(전체 −0.0574 ↔ B=1 제외 +0.0661). 반드시 다음을 병기:
    (i) B=1은 과도(transient)가 아니라 동거 prefill이 최대인
    정상상태라 `k`를 arm 상수 오프셋으로 해석 금지 — 조성/간섭 항의
    흡수항이다; (ii) Ha8 arm은 B축이 job축과 완전 교락(B=7·9는 job
    865533 전용, B=15·16은 job 865493 위주) ⇒ `k`·`b`가 캠페인 효과와
    분리 안 됨; (iii) job 간 sd(log ITL)=0.0052(n=20, 두 job이 공존하는
    셀에서만 추정 가능)는 회귀가 쓰는 Ha8 10개 B-포인트 중 **8개
    (B=2,6,7,8,9,10,13,16)에서는 추정 자체가 불가**(그 셀엔 job이
    하나뿐)— 남은 2개(B=1,15)만 부분적으로 이중job; (iv) 이 추정량은
    사전등록이 요구한 paired가 아니라 독립표본(Welch) t다; (v)
    "4개 적합 중 3" 류 요약은 어느 4개인지 명시 없이 인용 금지(12개
    k-CI 중 0을 포함하는 것은 7개). ★**weight 서사는 방향 불문 전면
    금지**: `Δw`는 `log B`·`√B`와 강공선(r≥0.978, 실측 r(log
    B)=0.9996·r(√B)=0.9999; 사전등록 계획 격자 {9,12,24,40,48}에서도
    r(log B)=0.998) ⇒ 이 설계는 "weight share가 원인"과 "B에 단조인
    임의의 원인"을 판별하지 못한다 — **지지도 반증도 금지**(직교
    조작 설계만 답한다, 예: 같은 B에서 L만 바꿔 조성 `c`를 움직이는
    설계). 상세 `workspace/engine-port/results/bsweep_regime/
    PREREG_E1_BSWEEP_REGIME_2026-08-14.md`(2026-08-14 addendum, 사전등록
    자체는 여전히 미제출)·`E1A_ARTIFACT_ERRATA_2026-08-14.md`(아티팩트
    결함 4건, engine-porter/result-analyst 이관).

    ★★**(2026-08-15 addendum, doc-steward — caveat 정확화, 등급·수치
    변경 아님) caveat(ii) "job축 교락"의 정체 확인.** job **865533**은
    keepalive 프롬프트(`s8_keepalive_prompt_224.txt`, **1794**(★2026-08-16
    정정, 구 1793 — addendum3 참조) 토큰 >
    컨텍스트 상한 1792)가 Ha8 arm **전 5셀**에서 사실상 100% 거부돼
    (d16 23,662·d24 23,689·d44 23,705·d92 23,729·np 23,675건/셀,
    `s8_deconf_Ha8_C1024_d{16,24,44,92,np}_865533_srv.log`, 메인 세션
    직접 재확인) **prefill 동거가 죽은 런**이다(`CO_RESIDENT_frac` d44:
    865533 **0.349** vs 865493 **0.662**,
    `s8_deconf_Ha8_C1024_865{493,533}_result.txt:68`). caveat(ii)의
    "job축 교락"은 곧 **"동거 정상(865493) vs keepalive-사망(865533)"의
    교락**이라는 구체적 형태다 — 동거는 §1-1·§1-26이 이미 확립한 대로
    green-context 파티션이 **실현되는 조건 그 자체**다. 이것은 새
    사실이 아니라 §3 **항목28**(2026-08-03)의 "`n_indep=1`
    (865493↔865533은 keepalive 설정이 달라 replicate 아님)" 판정의
    **기전을 특정**한 것이다(당시는 "설정이 다르다"까지, 이번에
    **1794**(구 1793)>1792 토큰 초과라는 정확한 원인·크기 확인) —
    `k`·`b` 비식별
    판정 자체는 이 발견으로 **강화**되며 **등급 변경 아님**.
    ⚠️**별건 dated 정정(원문 미덮어쓰기)**: `results/s8_scaleup/
    NOTES_D54_ANCHOR_2026-08-03.md` Finding 1과 이를 그대로 복제한
    `PROJECT_STATUS.md` "8B decode-SM 민감도 측정 노트" G-1의
    "byte-identical to the one 865493 used"·"engine-tree churn between
    2026-07-27 and today[08-03]" 서술 — 865493의 전 20개 arm/cell
    srv.log 중 최종 파일은 **2026-07-27 23:05:55**에 끝나는데
    `s8_keepalive_prompt_224.txt`의 파일시스템 mtime은 그보다 **47분
    뒤인 23:53:11**이다(메인 세션 직접 확인) ⇒ **865493은 그 시각의
    파일을 쓸 수 없다**(job이 이미 종료). 865533(865493 종료 직후
    같은 날 밤 실행, Ha8 d44 srv.log 종료 2026-07-28 00:53:25)이
    이미 같은 붕괴를 보이므로, 깨짐 시점은 08-03이 아니라 **늦어도
    2026-07-27 23:53경**이다(원인 자체는 여전히 미규명). 두 문서
    모두에 addendum 필요 — `NOTES_D54_ANCHOR_2026-08-03.md`에는
    별도 addendum 절로, `PROJECT_STATUS.md` G-1에는 인접 정정
    문단으로 추가(아래 참조). 상세 `PROJECT_STATUS.md` "다음 실험
    gate" #12, `handoff-report/session_handoff_2026-08-15.md` §2.7.

    ★★★**(2026-08-15 addendum2, doc-steward — result-analyst
    `AUDIT_C2_HEADLINE_JOB_COMPOSITION_2026-08-15.md` 반영, 등급·수치
    변경 아님, "감사 대기[claims-auditor 병행 중]" 아님 — job 구성
    사실이라 판정 대상 밖) 바로 위 문단(같은 날 addendum) 자체의
    범위 오류 정정.** 위 문단과 `PROJECT_STATUS.md` G-1·
    `NOTES_D54_ANCHOR_2026-08-03.md`가 job 865533의 keepalive 붕괴를
    **"Ha8 arm 전 5셀"**로 적었다. 원자료 재확인 결과 **4 arm
    (Ha8·Hs8·M8·T8) 전 20셀 전부**가 같은 붕괴를 보인다 — srv.log
    거부 건수/셀: Ha8 23,662–23,729·Hs8 23,404–23,472·M8
    23,608–23,741·T8 23,409–23,431(`s8_deconf_{arm}_C1024_d{16,24,44,
    92,np}_865533_srv.log`), 클라이언트 확증(첫 rep, d16) 865533은
    4 arm 전부 `keepalive_done=0, keepalive_errors≈5,880–5,943`,
    865493은 4 arm 전부 `keepalive_done=199–528, keepalive_errors=0`.
    **어제(2026-08-15) 등재한 서술이 바로 다음 감사에서 범위 오류로
    드러난 사례** — 새 게이트를 신설하지는 않으나 기존 게이트 #25
    ("대형 캠페인 제출 전 배관 스모크")와 유사한 패턴("등재한 그날
    다음 감사에서 스코프가 틀렸음이 드러난다")으로 기록해 둔다. 판정
    함의는 없음(job 865533이 keepalive-사망이라는 사실 자체·`n_indep=1`
    판정·항목28/50의 등급은 전부 불변) — 바뀌는 것은 "어느 arm이"의
    범위뿐이다. 상세 `workspace/engine-port/results/s8_scaleup/
    AUDIT_C2_HEADLINE_JOB_COMPOSITION_2026-08-15.md` §3.2,
    `NOTES_D54_ANCHOR_2026-08-03.md` Addendum 2, `PROJECT_STATUS.md`
    G-1(追記2)·§3 항목54(신설, 이 감사의 본 결과).

    ⚠️**addendum3(2026-08-16, doc-steward — 메인 세션 실측, `s8_c2r.sbatch`
    H2 assert 구현 과정, 새 성능 판정 아님, 사소한 표기 정정)**: 위
    addendum·addendum2와 §1(항목29 B-1)·`PROJECT_STATUS.md`가 붕괴
    keepalive 프롬프트를 **"1793 토큰"**으로 적었으나, C2-R 하네스(H2,
    `n_tok ≤ CTXCAP−256` assert) 구현 중 arm별 토크나이저로 재측정한
    결과 실제 토큰 수는 **1794**다(M8·Ha8 동일값). **1792 초과라는
    결론·기전(HTTP 400 전량 거부)은 완전히 불변** — 숫자 표기만
    정정한다. 상세 `workspace/engine-port/results/s8_scaleup/
    PREREG_C2R_RULES_REV2_2026-08-15.md`, `PROJECT_STATUS.md` G-1
    dated정정3.
51. ★★**(2026-08-15, doc-steward 등재 — claims-auditor 산출, 메인
    세션 미재현[provenance 명시]) decode batch 도달성의 구조적 폐쇄 —
    실험 게이트로 등재, 성능 판정 아님.** ctx4096 텔레메트리 전수
    재집계: prefill 16 SM 고정 + `--chunked-prefill-size -1` 격자에서
    SM92 셀의 max(decode_bs)가 T8 4·M8 4·Hs8 4·Ha8 12로 무너진다
    (SM44는 T8 8·M8 8·Hs8 6·Ha8 16) — SM92에서 B≥9 도달률은 T8·
    M8·Hs8 **0.0%**, Ha8 **3.0%**뿐. ⚠️**provenance**: 메인 세션이
    독립 확인한 것은 이 중 **T8 행 하나**뿐(`workspace/engine-port/
    results/bsweep_regime/PREREG_E1_REV3_2026-08-15.md:150` "T8은
    d92에서 B가 4를 넘은 적이 없다[d44는 8]") — M8·Hs8·Ha8 행과
    도달률 %는 재현하지 않았다. 제시된 기전: prefill SM을 고정하면
    prefill 서비스율 `λ`가 상한이 되고 Little's law
    (`B_decode=λ·T_decode`)로 동시성을 올려도 B가 오르지 않는다
    (출력 토큰↑ 레버는 Zamba2 `max_position_embeddings=4096`이 막음).
    **등재 명제(앞으로의 모든 B축 설계에 적용)**: 이 기판(prefill SM
    고정·unchunked)에서는 decode batch를 제공 동시성으로 임의로
    끌어올릴 수 없다. E-1 계열 rev1–rev3(2026-08-15, 死因표)이 이
    제약으로 닫혔다 — rev4는 prefill SM을 풀거나 다른 B 통제 수단이
    선행돼야 한다. 상세 `PROJECT_STATUS.md` "다음 실험 gate" #12,
    `handoff-report/session_handoff_2026-08-15.md` §2.8·§4.2.

    ★★**(2026-08-15 addendum, doc-steward — result-analyst 1차 산출을
    claims-auditor가 적대 검증해 반증, 등재 명제 자체가 수정됨) ctx1024는
    "기전은 ctx-무관"의 반례다 — REFUTED, 정정된 명제로 교체.**
    result-analyst의 원 addendum(같은 날 앞선 초안)은 위 표(T8/M8/Hs8
    max(decode_bs)=4, Ha8=12, ctx4096 job 865311)에 "**수치만 ctx4096
    한정이고 기전(prefill SM 고정 → λ 상한 → Little's law)은
    ctx-무관**"이라 적었으나, claims-auditor의 독립 재집계가 이를
    **반증**했다: **ctx1024(job 865493/865533)의 SM92 실현 스냅샷
    max(decode_bs)는 865493 21/23/21/23, 865533 (전 arm) 16**으로,
    ctx4096의 4(T8/M8/Hs8)/12(Ha8)보다 훨씬 높다 — 즉 **같은 "prefill
    16 SM 고정" 기판에서 ctx만 바꿨는데 폐쇄가 사실상 풀린다**, 이는
    "기전이 ctx와 무관하게 항상 구속한다"는 서술을 정면으로 반박하는
    반례다. **정정된 명제**: B-폐쇄(prefill SM 고정 하 decode batch
    상한)는 **λ(L)이 작을 때만 구속한다** — 여기서 `λ(L)`은 prefill
    서비스율이고 L(prompt 길이)의 함수다. ctx4096(L 길다)처럼 prefill이
    느려 λ가 작으면 Little's law 상한이 낮게 걸려 폐쇄가 강하게
    구속하고, ctx1024(L 짧다)처럼 prefill이 빨라 λ가 크면 상한이
    실질적으로 안 걸린다. **이 정정은 "기전이 존재한다" 자체를
    부정하지 않는다**(ctx4096에서 관측된 폐쇄 자체는 유효) — 부정되는
    것은 "그 기전이 ctx에 무관하게 보편적으로 적용된다"는 일반화뿐이다.
    **등재 명제 개정**: "이 기판에서는 decode batch를 제공 동시성으로
    임의로 끌어올릴 수 없다"는 문장에 **"단, λ(L)이 이 폐쇄를 구속할
    만큼 작을 때만"** 을 필수 조건으로 추가한다 — ctx4096(job 865311)
    격자 밖으로 수치·기전 둘 다 무조건 이식 금지. 상세
    `workspace/engine-port/results/s8_scaleup/
    AUDIT_C2_HEADLINE_JOB_COMPOSITION_2026-08-15.md` §8 항목3(1차,
    반증됨) + claims-auditor 적대 감사(2026-08-15, 산출물 위치는
    아직 원자료 파일 미확정 — provenance만 등재, 재현 스크립트는
    N4/후속 실험으로 이관), `PROJECT_STATUS.md` "다음 실험 gate"
    #12(追記, 재정정).
52. ★**(2026-08-15, doc-steward 등재 — 메인 세션이 벤더 문서·메트릭
    DB·아카이브 로그로 직접 확인) ncu/nsys 도구 사실 4건 — "커널
    단위 측정 0건"에 운영점·green-ctx 스코프 주석, 성능 판정 아님.**
    (1) `launch__waves_per_multiprocessor` 메트릭 설명(`ncu
    --query-metrics-collection launch --chip ga100`, 설치본
    2025.3.1.0, 드라이버 580.105.08, 메인 세션 직접 재확인): "When
    using green contexts, this metric is scaled with the number of
    SMs used by the green context." — green ctx 하에서도 wave 지표를
    그대로 쓸 수 있다(요건 ncu 2024.3+/드라이버 560+, 충족). (2)
    `nsys profile --help`(설치본 2025.3.1.0, 메인 세션 직접 재확인)의
    `--cuda-graph-trace` 기본값은 `graph`이고 "node activities will
    not be collected" — **운영점(cudagraph-ON)에서 커널 노드를 보려면
    `=node` 명시가 필요**. (3) `--exclusive`는 ncu 요구사항이 아니다
    — 직렬화 락은 per-device, GPU는 `--gres=gpu:1`로 이미 할당되며
    카운터 게이트 `hwperf`는 A100 노드 전체의 기본 feature(`sinfo`:
    `gpu[30-33,36-43] A100-80GB_8,hwperf`, 메인 세션 직접 재확인),
    아카이브 ncu 로그에 `ERR_NVGPUCTRPERM` **0건**(메인 세션 직접
    재확인). (4) 선행 ncu 시도가 **이미 있다** —
    `workspace/characterization/src/profiling/ncu_runner.py` +
    아카이브 **8 job**(`logs/archived/ncu_{717984,720116,724102,
    726120,727029,729105,735985,735986}.*`), `error code 9`
    **1,986건** + 메트릭 정규식 실패 **1,920건**(메인 세션 직접
    재확인). `_ncu_target.py:73-74`가 "ncu profiling always runs at
    full GPU"라 명시하고 wave를 해석적으로 계산 ⇒ **green context
    하에서 잰 적이 없다**. ⇒ `PROJECT_STATUS.md` "8B decode-SM 민감도
    측정 노트"의 "커널 단위 측정이 0건이라 미식별"에 **"운영점·
    green-ctx 한정으로 참이며, full-GPU 합성 커널 프로파일링은
    2026년 초 시도돼 대량 실패했다"** 스코프 주석을 단다 — "미실행"과
    "시도했으나 실패"는 다른 명제다. 상세 `PROJECT_STATUS.md` "8B
    decode-SM 민감도 측정 노트", `handoff-report/session_handoff_
    2026-08-15.md` §2.9.

    ★★★**追記(5) (2026-08-16, doc-steward 등재 — kernel_mech rev2 설계
    감사[claims-auditor, 판정 NO-GO] F3에서 발견, 새 성능 판정 아님)
    정본 자신의 인용 결함 — 위 (4)가 인용한 문장의 다섯 줄 위를
    누락했다.** 위 (4)가 인용한 "ncu profiling always runs at full
    GPU"(`_ncu_target.py:73-74`)는 **그 이유가 다섯 줄 위(68-71)에
    적혀 있는데 정본이 지금까지 그 이유를 인용하지 않았다**:

    > ```
    > # Do NOT call smctrl.set_sm_count() here.
    > # CUPTI (the API ncu uses for hardware counter collection) is incompatible with
    > # CUDA Green Contexts. Restricting SMs via Green Context while ncu is attached
    > # causes "Failed to prepare kernel for profiling / Unknown Error on device 0."
    > ```
    > (`workspace/characterization/src/profiling/_ncu_target.py:68-71`,
    > 메인 세션 직접 재확인)

    "ncu는 full-GPU에서만 돈다"는 *design intent*(결과)이고, 위
    인용이 그 *원인*(CUPTI×green-context 비호환)이다. **참이면
    kernel_mech Stage B(green-context 하 커널 단위 프로파일링)는
    이 기판에서 구성상 불가**하다 — 이 정정은 위 (1)–(4)가 세운
    "green-ctx·운영점 하의 커널 프로파일링은 시도된 적 없다"는
    결론을 뒤집지 않는다(그건 여전히 참이다), 다만 "시도하면
    될 것이다"로 읽는 것을 막는다.

    ★★**단, 아직 미확인 리스크로만 등재한다** — 같은 `error code 9`
    (위 (4)의 1,986건)에 저장소가 **3가지 경합 귀속**을 갖고 있다:
    (a) 메트릭 이름 불일치(`run_ncu_profile.py:213`) (b) cuda12 타겟
    (`run_ncu_profile.sh:37-41`) (c) CUPTI×green-context(이 문단).
    판별기는 **Stage 0′ P1 프로브**(kernel_mech rev2 §8, ≈GPU 0)이며
    아직 실행되지 않았다. 발화 시 라벨은 **`UNAVAILABLE (CUPTI×
    GREEN-CONTEXT)` = 도구 한계**이지 게이트 실패도 기전 증거도
    아니다(방법론 게이트 #21). 상세 `PROJECT_STATUS.md` "8B
    decode-SM 민감도 측정 노트" 정정 배너, `workspace/engine-port/
    results/kernel_mech/DESIGN_KERNEL_MECH_REV2_2026-08-16.md` F3,
    `handoff-report/session_handoff_2026-08-16.md` §4-4(b).

    ★★★★**追記(6) (2026-08-20, 메인 세션 — P1 프로브 job 886718
    실행 결과, 새 성능 판정 아님, 도구 타당성 판정) 위 追記(5)의
    "판별기"가 실행됐다: `UNAVAILABLE (CUPTI×GREEN-CONTEXT)`.**
    `--exclusive --constrain=hwperf`, node gpu38, 1분55초
    (`COMPLETED 0:0`, 동반 프로브 886752 포함 GPU 지출 0.032
    GPU-hr). greenctx 다리에서 위 追記(4)가 인용한 시그니처
    (`Failed to prepare kernel for profiling` / `Unknown Error on
    device 0` / exit 9)가 **정확히** 재현됐다. **두 겹의 대조**로
    (c) 귀속이 (a)·(b)로부터 깨끗이 분리된다: (i) **다리 간** —
    control(같은 GEMM `ampere_bf16_s16816gemm_bf16_128x256_ldg8_
    f2f_stages_64x3_nn`, full GPU)은 에러 0건·60행 정상 수집. (ii)
    ★**다리 내부** — 같은 프로세스·같은 ncu 호출에서 green ctx
    **밖**(`set_sm_count()` 이전 launch)의 RNG 커널
    (`distribution_elementwise_grid_stride_kernel`)은 8행 성공
    수집됐고, green ctx **위** GEMM만 실패했다 — job·노드·할당·권한
    (control 성공이 `ERR_NVGPUCTRPERM` 부재를 확증)·ncu 호출·메트릭·
    클럭 정책(`--clock-control none`)·타깃 스크립트·커널·차원이
    전부 동일했다. ★★2026-08-21 정정(doc-steward, 원문 P1_VERDICT §2
    대조): 원문 표현은 **"두 겹의 대조가 같은 방향을 가리킨다"**
    이지 "변인은 하나뿐"이 아니다 — 다리 간(i) 대조는 `realized_sm`
    16 vs 108도 함께 바뀌고, 다리 내부(ii) 대조는 커널 종류 자체가
    다르다(RNG 초기화 vs GEMM)라서 어느 쪽도 변인을 하나로 완전히
    좁히지 못한다("유일한 변인은 … 뿐이었다"는 이 배너의 과잉
    인용이었다, `PROJECT_STATUS.md`에도 동일 과잉이 있어 함께 정정
    했다). ⇒ **(c) CUPTI×green-context가 이 구성에 한해 관측 근거를
    얻었다** — `_ncu_target.py:68-71`은 더 이상 코드 작성자의
    주장이 아니다.

    ★**지킬 서술 한계(overclaim 금지)**: (1) 이건 **도구 타당성
    판정이지 성능 판정이 아니다**. (2) 깨진 것은 **프로파일링이지
    green context 실행이 아니다** — `realized_sm=16`으로 정상
    실현됐고 커널도 실행됐다(동반 프로브 886752는 `DONE`까지
    완주). (3) **내부 기전은 미분리**다 — 관측은 "green-context
    스트림 위 커널의 프로파일링이 실패한다"까지이고, 그 실패가
    CUPTI 비호환인지 스트림/컨텍스트 처리의 다른 층인지는 이
    프로브가 가르지 않는다. `UNAVAILABLE (CUPTI×GREEN-CONTEXT)`
    라벨은 하네스가 붙인 이름이다. (4) **스코프 한정** —
    A100-SXM4-80GB·driver 580.105.08·ncu 2025.3.1.0·CUDA 13.0.2·
    이 클러스터(`amd_a100nv_8`) 한정, 다른 버전·기판으로 이식
    금지. (5) 위 (a)·(b) 경합 귀속(메트릭 이름 불일치·cuda12 타겟)은
    **여전히 유효** — 옛 `workspace/characterization/` 아카이브
    8-job 배치(전부 full GPU, cuda12 venv 불일치)를 설명하는
    것으로 남는다. 이번 P1은 모듈을 표준화한 동일-툴킷 구성에서
    green-context만 격리했으므로 (a)·(b)를 반증하지 않는다 — 서로
    다른 실패 배치에 대한 설명이다.

    **함의**: (i) ⇒ **`kernel_mech` rev3는 Stage B를 폐기하고
    Stage A 전용으로 범위를 좁힌다** — GO 경로였던 "문서 수정 8건"
    중 Stage B 대상 최소 5건(메트릭 교체·부착 구조 재작성·클럭
    제어 이관 등)이 적용 대상 소멸(4세션 이월의 실질 원인 해소).
    (ii) **트리의 wave 수치는 이 기판에서 원리상 측정일 수 없다**
    — kernel_mech rev2 감사 F1(`wave_eff`는 ncu 메트릭이 아님/폐기
    선언한 수제 유도를 1차 결정량으로 되살림)을 독립적으로
    뒷받침한다. (iii) 부수 확정 — 선례 스크립트 `run_ncu_profile.sh:
    15-17`의 권한 근거("SLURM job 환경이 카운터를 켜준다 — batch면
    interactive와 달리 열린다")는 **불충분**하다: 동반 프로브
    886752(non-exclusive **batch**)가 `ERR_NVGPUCTRPERM`을 받았다
    — 실제 구분선은 **exclusive(+hwperf)**다. 아카이브 ncu 로그
    8건 전수 재확인: `ERR_NVGPUCTRPERM` 0건은 전부 exclusive+hwperf
    계열이고, 그중 실제 데이터를 수집한 유일한 성공 사례
    (`ncu_729105`, 88행)에도 green/`set_sm_count`/`--sm-counts`
    언급이 **0건**이다 — ⇒ **이 저장소는 green context 하에서
    카운터를 수집한 적이 한 번도 없었다**(P1이 재탕이 아니라 진짜
    미해결 질문이었다는 확인). 상세 `PROJECT_STATUS.md` "8B
    decode-SM 민감도 측정 노트" 실증 확정 배너(2026-08-20)·"다음
    실험 gate" #11 레지스트리 kernel_mech P1 프로브 행·#17
    2026-08-20 갱신, `workspace/engine-port/results/kernel_mech/
    p1_probe/P1_VERDICT_2026-08-20.md`,
    `P1_886752_REVIEW_2026-08-20.md`.

53. ★**(2026-08-15, doc-steward 등재 — E-1 rev1–rev3+kernel_mech 4회
    설계 전부 감사 차단에서 도출, 새 실험 아님) 방법론 게이트 #35·
    #36 신설.** **#35 "개정판에서 손잡이 값을 유지한 채 유도 서사만
    바꾸지 마라."** rev2의 `δ=0.0610/3=0.0203`이 rev3에서 "오차예산"
    유도로 갈아 끼워졌으나 숫자는 `δ=0.020`(반올림)으로 그대로였다
    (`workspace/engine-port/results/bsweep_regime/PREREG_E1_REV2_
    2026-08-15.md:202`·`PREREG_E1_REV3_2026-08-15.md:194`, 메인 세션
    직접 재확인) — 그 0.0610 자체가 §3 항목50이 지금 오염원으로
    특정한 A의 앵커다. **#36 "타당성은 도구 문서·메트릭 DB로 확인한
    뒤 설계하라."** kernel_mech §3이 항목52(1)이 반증한(즉 존재하지
    않는) green-context wave-분모 오염을 피하려 수제 카운터 층으로
    내려가 `wave_eff≡1` 항등식을 만들었다(방법론 게이트 #9 여덟
    번째 재발) — 확인 비용은 로그인 노드 명령 1줄, GPU 0이었다.
    메모리 `deconfound-measurement-lessons.md` 항목35·36과 대응.
    상세 `PROJECT_STATUS.md` "방법론 게이트" #35·#36,
    `workspace/engine-port/results/bsweep_regime/PREREG_E1_REV{2,3}_
    2026-08-15.md`(미커밋), `workspace/engine-port/results/
    kernel_mech/`(미커밋).
    ★**追記(2026-08-22, 전환 비용 재분석 `STEP0_SWITCH_GAP_2026-08-22.md`
    감사, claims-auditor, 게이트 #9/#53의 14번째 재발) 자기 수리를
    검증하는 검사 계열의 자매 실패 — 이번엔 "필터"였다.**
    `phase=="measure"` 필터가 `holb_probe.py:469`에서 **전 155,571건을
    리터럴 `"measure"`로 방출**해 0건을 걸러내는 항등식이었다 — 문서가
    "워밍업 제외"라 서술한 통제는 거짓이었고, `WARMUP_MAIN=8` 경계가
    승격된 §1 신규 행 34(문장2–5)에 그대로 포함된다. 상세
    `workspace/engine-port/results/kernel_mech/audit_step0_2026-08-22/
    VERDICT.md` 결함2, `PROMOTION_DRAFT_SWITCH_2026-08-22.md` 문장6(b).
54. `ADVERSARIAL AUDIT COMPLETE (2026-08-15) — claims-auditor 판정:
    등급 유지 + 인용 정지 2건 신설.`
    ★★★**(2026-08-15, result-analyst 1차 산출 + claims-auditor 적대
    검증, doc-steward 등재, 메인 세션은 독립 재확인 없음) C2
    헤드라인(2.36–2.91×, 4 arm) job 구성 감사 — 등급 CONFIRMED(scoped)
    유지, 신규 인용 정지 2건, 새 성능 판정·정책 주장 아님.**
    result-analyst가 `FINDINGS_8B_2026-07-28.md`의 헤드라인 4셀 각각의
    job 구성을 원자료(telemetry+raw ITL+`t0_monotonic_s`+srv.log)에서
    재구성했고, claims-auditor가 그 산출을 적대 검증해 **일부는
    확증, 일부는 반증**했다.

    **[생존 — claims-auditor가 반증 시도했으나 실패, 그대로 인용 가능]**
    - **헤드라인 4셀 중 3셀(Ha8·M8·Hs8)은 양 다리 모두 job 865533
      단독**, **T8도 SM92 다리는 865533 단독**(SM16 다리만
      865493 61%+865533 39%, 두 job 중앙값 차 +0.14%). 1차 원인은
      keepalive 붕괴가 아니라 **하네스 결손**(865493의 M8 전 5셀·
      Ha8 d16 셀에 `t0_monotonic_s` 부재, 클라이언트 패치가 job
      도중 적용됨) — 데이터가 오염된 게 아니라 애초에 존재하지
      않는다.
    - **58개 매칭 셀의 교락 크기**: 조건부 ITL 중앙값 차 평균
      −0.18%±0.62%(SD), 최대 |2.20%|. claims-auditor가 (i) 헤드라인
      다리만 재집계(−0.00%±0.58%) (ii) `tok_idx` 매칭(비 변화 ≤0.2%)
      (iii) 동거 prefill 강도(`pf_bs`) 매칭(≤1%) 세 가지로 추가
      반증을 시도했으나 **모두 실패** — 이 수치는 항등식이 아니며
      생존한다.
    - 독립 스크립트 재실행 결과가 저장소 JSON과 **byte-identical**
      (2026-08-14 E-1a식 아티팩트 결함 없음).

    **[반증됨 — 아래 (D)(E)(F)로 대체]**
    - ~~"교락은 작으므로 깨끗한 런 단독 재계산 T8 2.388×[2.379,2.397]·
      Hs8 2.687×[2.686,2.689](양 다리 4 rep)를 CI와 함께 인용 가능"~~
      → **REFUTED, (D) 참조.**
    - ~~"Ha8은 b12 슬라이스가 양 다리 모두 0건이라 FINDINGS §2
      지침을 구조적으로 만족할 수 없다"~~ → **귀속 오류, (E) 참조.**
    - ~~"위 표(gate #12, ctx4096)의 수치는 ctx4096 한정이나 기전은
      ctx-무관"~~ → **REFUTED, 항목51 追記(재정정) 참조.**

    **(D) ★신규 인용 정지 1 — arm별 ε 및 arm 간 순위·격차.**
    헤드라인 슬라이스로 계산한 ε(=ln(ratio)/ln(5.75)) 순서 **T8
    .492 < Hs8 .543 < Ha8 .599 < M8 .610**은 **슬라이스 선택의
    산물**이다. 4 arm이 전부 존재하는 유일한 공통 batch(b=1)에서는
    **Ha8 .480 < Hs8 .514 < M8 .515 < T8 .518**로 **순서가 완전히
    뒤집히고 폭이 0.118→0.038로 좁아진다**. `FINDINGS_8B_2026-07-28.md`
    §2.1 자신이 "Ha8의 SM 민감도는 오히려 최저(2.54–2.75×)"라 적어
    헤드라인 순서와 모순한다. ⇒ **arm별 ε 값과 arm 간 순위/격차는
    이 시점부터 인용 정지** — "레버 존재, 4 arm 전부"까지만 인용
    가능하고 "어느 arm이 더 민감한가"는 인용 금지. ⚠️**하방 소비자
    추적 필요**(아직 미확인, 다음 세션 과제): `bsweep_regime/`
    E-1a의 `T6_PC1`이 이 ε 순서를 소비 중이고, `reports/figures/
    canon.py:308-335`도 확인 대상.

    **(E) ★신규 인용 정지 2 — 깨끗한 셀 CI·"n=4" 표기.** 원 산출의
    "T8 2.388×[2.379,2.397]·Hs8 2.687×[2.686,2.689], 양 다리 4 rep"는
    **CI·"n=4"로 인용 불가**. 이유: cluster는 (job, cell, rep)인데
    T8 b16의 865493/d16 rep1–4는 **서버 부팅 1회**에서 나왔다 — 즉
    **다리당 `n_indep=1`이고 rep1–4는 의사반복(pseudo-replication)**
    (같은 부팅·같은 파티션 실현 이벤트, 독립 시행이 아님). 보고된
    CI [2.379,2.397]은 토큰/rep 내부 잡음만 잡은 것이며, rep 간
    변동을 t(3)로 반영하면 **≈[2.368,2.408](±0.85%), 약 2배 넓다**.
    원 산출 §6의 "양 다리 4 rep = 게이트 n≥4 충족"은 **거짓**이다.
    ⇒ **점추정 T8≈2.388×·Hs8≈2.687×는 `n_indep=1` 명시 하에 인용
    가능**하나, CI·"n=4"·"게이트 충족" 표기는 인용 정지. "2.39–2.69×
    (2/4 arm)"이라는 문구를 마치 제대로 된 구간처럼 적지 말 것.

    **(E') Ha8 batch 도달성 — 귀속 정정(구조적 제약 아님, 사실만
    기술).** Ha8 SM16 다리는 job 865533(붕괴 런)에서 최대
    batch=11까지만 관측되고(b12–16 0건), 865493(깨끗한 런)은 d16
    셀 자체에 `t0_monotonic_s` 결손이 있어 대응 데이터가 아예 없다.
    **SM92 다리는 오히려 865493(깨끗한 런)이 batch=16까지
    도달한다**(33,344건, 전부 865493 공급). 즉 batch 12–16 슬라이스가
    없는 것은 architecture/기판의 **구조적 도달 불가가 아니라**
    (i) 865533의 낮은 batch 상한(붕괴 job) + (ii) 865493 SM16
    다리의 t0 결손(하네스 문제)의 조합이다 — "865533에서 미도달,
    865493에서는 SM92 다리가 b16 도달"로만 서술한다.

    **(F) ★신규 caveat — 조건화 자체가 붕괴 경로를 제거한다.**
    realized-SM으로 조건화하면 동거율이 **구성상 ≈1로 강제**된다
    (green-ctx 분할은 동거 중에만 실현되므로, §1-1·§1-26 기존
    확립). 즉 58개 매칭 셀은 **붕괴의 주 경로가 조건화로 이미
    제거된 뒤의 잔차**다 — 조건화가 안 걸린 SM108 셀에서는 실제로
    **−2.2%/−1.26%**의 차이가 관측된다. 또한 58개 매칭 셀 중
    **헤드라인 다리(SM16/SM92) 자체는 17개뿐**이고(M8 0개,
    Ha8-SM16 0개), 나머지는 SM24/44 등 비-헤드라인 파티션이다.

    **(G) 이질적 batch 추출 규칙(신규 확인).** T8/M8/Hs8 헤드라인은
    b12를 쓰고, Ha8은 **자신이 도달한 최댓값 b9**(=Ha8 자신의 최대
    비)를 쓴다. 비는 전 arm에서 batch에 단조증가(weight-sweep
    포화 방향)하므로 **"2.36–2.91×"는 이질적 batch-추출 규칙의
    나열**이지 매칭 비교가 아니다. b12에서 실제로 매칭되는 3
    arm(T8/M8/Hs8, 이미 헤드라인 값과 동일)의 범위는 **2.366–2.909
    (23% 폭)**. 4 arm 공통 batch(b=1)의 2.31–2.48은 **"수렴 확증"으로
    과잉 해석 금지** — b=1은 weight-sweep 트래픽이 지배적인 지점이라
    (§7 C-2) arm 간 근접이 **준-항등**에 가깝다(독립 확증 아님).

    **(H) 해소 실험(등재, 미실행)**: keepalive 프롬프트 ≤1792
    토큰(context 상한 이하) + 4 arm × {d16,d92} × **독립 서버 부팅
    4회씩**(rep 아님, 셀당 재부팅) + concurrency 계단으로 b≥12
    강제 — job-불변성·batch 매칭·`n_indep≥4`를 한 설계로 동시에
    해소한다.

    **(I) errata(신규).** 원 산출 보고서의 tok_idx 민감도 표·rep별
    중앙값 SD 표·§4.2(a) 교차표·§8.3 ctx1024/4096 비교 수치 4종은
    저장소에 남은 `audit_c2_job_composition.py`가 **그대로 산출하지
    않는다**(수동 계산/전사로 추정) — 다음 재현 시도가 코드 부재를
    발견하기 전에 미리 기록.

    **(J) Stage 0 D108 전례와의 구분.** 이 사례는 Stage 0(§1-21,
    C1 CONFIRMED)와 **다른 실패 모드**다 — Stage 0은 **라벨 오류**
    (D108이라 적힌 두 arm이 실은 같은 조건)였고, 여기는 **라벨이
    맞고**(865493/865533·SM16/SM92가 실제로 다른 job/파티션) 교락이
    **직접 측정**됐다. 두 사례를 같은 유형으로 인용하지 말 것.

    **종합 판정 (claims-auditor, 2026-08-15)**: **(ii) 더 강한 조치
    필요, 단 부분적** — "레버 존재, 2.3–2.9× 대역, 4 arm 전부"는
    **CONFIRMED(scoped) 유지**. 여기에 **인용 정지 2건 추가**: (a)
    arm별 ε·arm 간 순위/격차 (D), (b) 깨끗한 셀 CI·"n=4" 표기 (E).
    등급 자체는 안 바뀐다 — 인용 가능 범위만 좁아진다.

    ⚠️★**provenance(최종)**: 이 항목은 **claims-auditor 적대 감사
    완료(2026-08-15)** 상태다 — "감사 대기"가 아니다. 산출 주체는
    **result-analyst(1차)** + **claims-auditor(적대 검증)**이고,
    **메인 세션(doc-steward)의 독립 재확인은 없다**. 상세
    `workspace/engine-port/results/s8_scaleup/
    AUDIT_C2_HEADLINE_JOB_COMPOSITION_2026-08-15.md`(1차, 위 반증된
    3항목 포함 원문 보존)(+ `audit_c2_job_composition.py`·
    `audit_c2_job_composition_2026-08-15.json`), claims-auditor
    적대 검증 결과(원자료 파일 위치 미확정 — 다음 세션이 저장소에
    편입할 것), `PROJECT_STATUS.md` "8B decode-SM 민감도 측정
    노트"(追記, 재정정)·"다음 실험 gate" #12(追記, 재정정)·
    `FINDINGS_8B_2026-07-28.md` §8(신설, 재정정)·`reports/paper/
    CLAIM_EVIDENCE_MATRIX.md`(Claim A 각주, 追記, 재정정).
55. ★**(2026-08-16, doc-steward 등재 — 메인 세션 진단, ⚠️claims-auditor
    감사 없음 — "현재 작업가설"로 인용, 새 실험 아님) 방법론 게이트 #37
    신설: 적대 감사에는 합격 기준과 단일 판정 질문을 함께 줘라.**
    C2-R 사전등록이 5연속 감사 차단(E-1 rev1/rev2/rev3·kernel_mech·
    C2-R rev1, 방법론 게이트 #34·#35·#36)을 끝내고 **rev2에서 처음
    GO**를 받았다(2026-08-15, claims-auditor, `PROJECT_STATUS.md`
    "다음 실험 gate" #11). 차이는 설계 개선만이 아니라 **감사 의뢰
    방식** — 감사 범위를 단일 질문("이 설계가 정지 (b)에 답하는가")
    으로 한정하고 그 외 발견을 NO-GO가 아니라 caveat로 접수하도록
    바꿨다. 결과: caveat **10건**이 나왔고 그중 **5건**이 하네스를
    바꿔 차단이 아니라 개선으로 흡수됐다. ⚠️**부수 진단(등재의 핵심
    절반)**: rev1이 5표적 NO-GO를 받은 진짜 원인은 감사가 과했던
    것이 **아니라** 메인 세션이 실제 결손(2 arm, M8·Ha8)보다 훨씬 큰
    설계(4 arm ε-순서 캠페인)를 냈던 것이다 — 감사는 그 과잉을
    걷어냈을 뿐이고, GPU 지출 없이 재려던 것 5개(b*=16·부팅 분산·
    PIN 통과율·D3 계산가능성·백엔드 바운드 부재)를 **기존 데이터로
    답해줬다**. ⇒ 이 게이트가 말하는 것은 "감사를 약하게 하라"가
    **아니라** "감사에 판정 기준을 주라"다. **항목49(게이트 #34,
    규칙→하네스 2단 감사 순서)와의 구분**: #34는 **언제** 감사하는지
    (순서)를 다루고, 이 게이트는 한 번의 감사 요청 자체의 **스코프
    경계**(단일 질문+합격기준+caveat 라우팅)를 다룬다 — 다른 축이라
    별도 번호(#37)로 등재한다. 실무 규칙: 적대 감사 의뢰 시 (i) 설계가
    답해야 하는 단일 판정 질문을 명시, (ii) 그 질문의 합격 기준
    (임계값·통과 조건)을 함께 제공, (iii) 질문 범위 밖 발견은 NO-GO가
    아니라 caveat로 접수하도록 요청한다. ★**provenance**: 메인 세션
    (doc-steward) 직접 진단이며 **claims-auditor 감사를 거치지
    않았다** — 항목49·54 등 이 문서의 다른 §3 항목과 달리 적대 검증
    미완료 상태로 등재한다. 메모리 `deconfound-measurement-
    lessons.md` 항목38과 대응. 상세 `PROJECT_STATUS.md` "방법론
    게이트" #37, `handoff-report/session_handoff_2026-08-16.md` §4-1.
56. `C2-R CAMPAIGN COMPLETE (2026-08-16) — jobs 883574(M8)/883575(Ha8),
    result-analyst 분석 + claims-auditor 적대 감사 완료.`
    ★★★**(2026-08-16, doc-steward 등재 — result-analyst 산출 +
    claims-auditor 적대 검증, 메인 세션은 운영 지표만 직접 확인) M8·Ha8의
    신규 점추정 2건 등재, 기존 값 교체 아님 — C2 등급 무변경
    (CONFIRMED scoped), 인용정지 (a)(b) 둘 다 유효.** 사전등록
    `PREREG_C2R_RULES_REV2_2026-08-15.md`(rev1 NO-GO 5표적 → rev2 GO,
    §3 항목55/방법론 게이트#37 참조) 집행 결과.

    **(A) 점추정·구간(등재 가능 범위 한정) — ★정본 인용 문구
    (claims-auditor 지정, 그대로 채택, percentile CI를 t(5)로 대체)**:

    > `r_M8(16) = 3.058`, `r_Ha8(16) = 3.114` (ctx1024, realized
    > SM16/SM92, `decode_bs=16`, job 883574/883575, gpu43, 1시간,
    > `n_indep=6` 부팅). 동반 구간은 **within-job 부팅 구간이며 재현
    > 불확실성이 아니다** — 보수적으로 **t(5) [3.056, 3.060] · [3.077,
    > 3.155]**를 쓰고, **job/node/날짜 축은 미측정(n=1)**임을 병기한다.

    ★**percentile 부트스트랩 CI([3.0566,3.0595]/[3.0848,3.1354])는
    정본 본문에 쓰지 않는다** — claims-auditor 실측 결과 이 값들이
    **일관되게 과소피복**한다(부팅-평균 비의 t(5) 구간 대비 M8
    1.36×·Ha8 1.55× 더 좁음). percentile 값은 **원자료 JSON
    (`C2R_RESULTS_2026-08-16.json`)에 있다는 포인터로만** 남긴다.
    **최외곽 통계 단위는 boot이지 job/node/day가 아니다** —
    between-job SD는 **미측정**이다.

    **(A′) seed 민감도(등재 가능, 짧게)**: `seed∈{1,2,3,99}`에서 M8
    CI95 [3.0566,3.0595/6]·Ha8 CI95 [3.0843–3.0850,3.1354–3.1356], SD
    변동 ≤1.5% ⇒ **부트스트랩 seed는 결과를 만들지 않는다**(사전등록
    seed=1 선택은 무해). ⚠️**이것을 "CI가 견고하다"로 읽지 마라** —
    seed 안정성은 **재표집 잡음**만 배제할 뿐, 문제는 **재표집되는
    모집단**이다(최외곽 단위가 boot이고 job/node/day 축이 통째로
    빠져 있다). "seed에 안정적"과 "population을 대표한다"는 다른
    명제이며, 이 구분은 방법론 게이트 #9(항등식/자기확인) 계열의
    오독을 막기 위한 것이다.

    **(B) D3 사실(보고 전용, 게이트 아님)**: Ha8은 실현률 0.80에 12/12
    셀 전부 미달한다(d16 0.508–0.765, d92 0.735–0.792). 865493의
    Ha8(.682/.760)도 같은 대역 ⇒ **캠페인 결함이 아니라 arm의 성질로
    보인다.** 감사 N5("실현률 80%+ 조건에서의 비")는 **여전히 미해결**.

    **(C) ★★★양성대조가 항등식이었다 — 방법론 게이트 #9 아홉 번째
    재발(§3 항목18 追記 참조).** `s8_c2r_score.py`의 `cmd_poscontrol`
    (:270)이 `score(discover("legacy", jobs=jobs))`를 **`keep_slack`
    인자 없이** 호출한다 — `score()`/`_intervals()`의 기본값은
    `keep_slack=False`인데, 헤드라인 경로 `cmd_c2r`(:333)은
    `score(discover("c2r", jobs=jobs), keep_slack=True)`를 쓴다. 즉
    대조는 **legacy 분기 + `keep_slack=False`** 코드 경로만 실행했고
    **헤드라인이 실제로 쓰는 c2r 분기 + `keep_slack=True` 경로는 한
    번도 실행하지 않았다.** 게다가 대조의 표적값(T8 2.388·Hs8 2.687)
    자체가 `s8_batch_matched.py`의 또 다른 verbatim 복사본
    (`audit_c2_job_composition.py`)의 산출물이다 — 즉 "독립 검증"이
    같은 estimand 루프의 세 번째 복사본이 첫 번째 복사본과 일치하는지를
    확인한 것에 가깝다. **배제된 오류는 전사(transcription)·t0 조인·
    pooling 로직뿐**이며, 그 공백(헤드라인 경로 자체의 검증)을 실제로
    메운 것은 이 대조가 아니라 **claims-auditor의 독립 재구현**이다
    (해당 코드를 import하지 않고 새로 짠 스크립트가 3.057990/3.114061
    및 24개 부팅의 n·median을 전부 재현) — 이 provenance를 정확히
    적을 것.

    **(C′) ★provenance errata — 재현 경로가 저장소에 없다.**
    claims-auditor의 독립 재구현 스크립트(`indep.py`·`legacy.py`)는
    **스크래치에만 있고 저장소에는 없다** — "claims-auditor가
    3.057990/3.114061을 독립 재현했다"는 사실 자체는 성립하지만,
    **그 재현 경로가 저장소에 보존돼 있지 않다.** 2026-08-14 E-1a의
    `VERDICT`/`T6_PC1` 미산출 전례(`E1A_ARTIFACT_ERRATA_2026-08-14.md`)와
    같은 형태다 — **헤드라인 경로를 검증한 것은 저장소 밖 재구현이며,
    그 코드는 보존되지 않았다.**

    **(D) ★엔진 빌드 정정**: 865493(정본 헤드라인 앵커) 대비
    `runtime_source_manifest*.sha256`가 **11→15 파일**로 늘었고, 추가
    3종이 hot path다 — `scheduler.py`(HOLB hook을 `run_batch` 3경로에
    삽입, 커밋 `4e4e01d`, 2026-08-07) · `holb_probe.py` ·
    **`zamba2.py`**(= Ha8 자신의 forward, 커밋 `7de5336`, 2026-08-06).
    865493 시점 해시는 **무증명**. ⇒ **"C2-R과 865493의 차이는 플래그
    2개뿐"이라는 서술은 거짓**이며, 두 캠페인을 섞는 모든 비교(아래
    (F) 포함)의 각주에 이 3파일을 명시할 것.

    **(E) guard 고원 — C2 전반에 적용되는 estimand 성질.** `r`은
    guard∈[2.5,∞)에서 불변(Ha8 3.1141→3.1133→3.1132), M8은
    guard∈[1.0,3.0]에서 완전 무감이다. 진짜 한계는 반대쪽이다 —
    **guard≤0.75면 셀이 빈다.** 정본 estimand의 채택 구간
    (`GUARD=3.0`)이 전부 **0.7–6.3초 미관측 창 안**에 있다 ⇒
    **(16,16) 점 자체가 관측이 아니라 보간**이다. 이는 C2-R만의
    성질이 아니라 정본 estimand(`GUARD=3.0`, `s8_batch_matched.py`
    이래 전 C2 캠페인 공통)의 성질이므로, C2를 인용할 때 전반적으로
    병기한다.

    **(F) 전-구간 강건성**: 조건화(guard/batch 등) 없이 계산해도
    `r_M8=3.055`(−0.1%)·`r_Ha8=3.106`(−0.3%) — 위 점추정과 사실상
    같다.

    **[등재 금지 — claims-auditor가 명시적으로 막음]**

    - ❌ **"C2-R 값이 정본 2.36–2.91×보다 위"** — **범주 오류.** C2-R의
      d16 다리는 `b∈{1,15,16}`에만 존재하고 **M8 b12·Ha8 b9가 통째로
      없어** batch/job 분해가 불가능하다. 단조성도 국소 위반 4건(M8
      865533 b11 2.9309>b12 2.9091; C2-R b15 3.0719>b16 3.0580).
      ⇒ 새 값은 기존 값을 **대체가 아니라 병기**한다 — "위/아래"
      서술 금지.
    - ❌ **인용정지 (b) 해제** — **범주 오류.** (b)는
      `PROJECT_STATUS.md` "8B decode-SM 민감도 측정 노트"·
      `CONSENSUS.md`의 **T8·Hs8 깨끗한 셀**(CI·"n=4" 표기) 인용에
      걸린 것이고, C2-R은 T8·Hs8을 재측정하지 않았다(사전등록 §1 —
      애초에 재측정할 이유가 없음). 새로 생긴 것은 **M8·Ha8의 새 인용
      대상**뿐이다. **(b)는 그대로 유효.**
    - ❌ **N1/N2 해결** — b=1 증거는 준-항등 체제(§7 C-2, weight-sweep
      지배) · 대조 상대가 붕괴 job 865533 · 셀이 분모 다리일 뿐이며,
      헤드라인 SM16 다리는 두 arm 다 교차-job 대조 **0건**이다.
      검정력도 분해능 ≈1%(§6.1의 b=1·SM92 재현 폭) = M8 CI의 약
      20배. **N1/N2는 여전히 미해결.**
    - ❌ **C2 등급 변경** — **CONFIRMED(scoped) 그대로.**

    **(G) 다음 실험 gate(신설, `PROJECT_STATUS.md` "다음 실험 gate"
    #13)**: (1) job/node 축 — 동일 커밋·15파일 매니페스트로 ≥4 job×
    ≥3 노드×≥2 날짜, arm M8·Ha8, d16/d92, b16, job당 3부팅(다리당
    12). 1차 결정량 = **between-job SD of r**. **이게 없으면 어떤 CI도
    인용 불가.** (2) batch vs job 분해 — 한 job 안에서 conc 계단
    (4/8/12/16)으로 b=9·12·16을 공존시켜 within-job `r(b)`를 얻은 뒤
    865533의 b9/b12와 대조. **이 둘 전에는 "3.06 vs 2.91"에 어떤
    판정도 내리지 않는다.**

    ⚠️★**provenance**: 캠페인 jobs **883574**(M8)·**883575**(Ha8, 각
    12 부팅) · 스모크 **883351/883545/883563** · 분석
    **result-analyst** · 적대 감사 **claims-auditor** · **메인 세션은
    운영 지표(부팅 성공·H7·실현률)만 직접 확인**, 점추정·CI 산출은
    독립 재현하지 않았다. 상세 `workspace/engine-port/results/
    s8_scaleup/C2R_RESULTS_2026-08-16.md`(+ `C2R_RESULTS_2026-08-16.json`·
    `C2R_SENSITIVITY_2026-08-16.json`·`C2R_GUARDSCAN_2026-08-16.json`·
    `C2R_POSCONTROL_2026-08-16.json`), `PREREG_C2R_RULES_REV2_
    2026-08-15.md`, `PROJECT_STATUS.md` "8B decode-SM 민감도 측정
    노트"(2026-08-16 addendum)·"다음 실험 gate" #11(갱신)·#13(신설),
    `handoff-report/session_handoff_2026-08-16.md`.

57. ★★**(2026-08-16, doc-steward 등재 — "상금 크기" 논증 감사,
    claims-auditor 기준3 CONFIRMED에서 도출) 달성된 동적의 열위(HE0)와
    달성 가능한 천장은 다른 명제다 — 정본 자신이 이 둘을 혼동한 문장을
    두 곳 이상 갖고 있었다.** HE0(§1-7 5.4σ·§1-17 ≈10σ)는 *이 저장소가
    실제로 만들어 시험한* 동적 제어(single-worker·SM-split·reactive)가
    best-static을 못 넘는다는 강한 확정이다. 그러나 §5-5·§1-17 본문이
    "천장이 static 매칭으로 확정… payoff 없음"·"static과 tie가 상한,
    이길 regime 없음"이라 적을 때 이는 **관측된 하한**을 **이론적 상한**
    처럼 서술한다 — 정본 자신이 §5-8(a)(b)에서 dual-worker(Claim D,
    서빙 0건)·non-SM-split lever(구현 전무)라는 미탐색 통로를 열어둔
    채로다. 실무 규칙: "달성된 X가 Y를 못 넘는다"와 "달성 가능한 X의
    천장이 Y 근처다"를 같은 문장에 섞지 말고, 후자를 주장하려면 그
    자체의 증거(예: §1-13 각주 E/F의 scoped 천장 진술, n=4·정본술어)를
    따로 인용하라. 두 §1-17/§5-5 행에 스코프 배너 부착(위 참조).
    상세 `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §3.

58. ★★**(2026-08-16, doc-steward 등재 — "상금 크기" 논증 감사 + 코디네이터
    지적, 2회 재발) 인용금지·강등 결정은 그 수치를 만든 원 아티팩트
    문서로도 역전파하라 — 정본 본문에 다는 것만으로는 부족하다.**
    같은 실패 모드가 이 세션 안에서 이미 2회 발생했다: (i) §1-4가
    "7.24s" 인용금지를 걸었으나(2026-08-04) `CLAIM_EVIDENCE_MATRIX.md`
    Claim C·`venue_positioning.md`(§0.1·C3)로 12일간 전파되지 않았고,
    `PRIZE_SIZE_ARGUMENT_2026-08-16.md` rev1이 실제로 이 결손에 걸려
    해당 수치를 반례로 오용했다(rev2에서 자체 정정). (ii) §3 항목56(A)가
    percentile 부트스트랩 CI를 "정본 본문 인용 금지, t(5)로 대체"라고
    **당일** 결정했으나, 그 수치를 처음 산출한 원 아티팩트 문서
    (`workspace/engine-port/results/s8_scaleup/C2R_RESULTS_2026-08-16.md`
    §0 "한 줄"·§7 D2 표)는 여전히 percentile CI를 caveat 없이 헤드라인
    으로 들고 있었다(같은 날 발견·정정). 두 사례 모두 **정본에는 이미
    올바른 판정이 있었는데, 사람이 실제로 읽고 인용할 다른 문서(소비
    문서 또는 원 아티팩트)가 그 판정을 모르는 채로 남아 있었다** — 축은
    다르지만(하나는 정본→소비 문서 방향, 하나는 정본→원자료 문서
    방향) 실패 형태가 같다. 항목18("저장소가 같은 진단을 두 번 냈는데
    정본이 안 바뀌면 도구 규율 실패")과는 **축이 다르다**[★오인용
    정정 2026-09-10: 이 인용부호 안 정의문은 실제로는 §3 **항목27**
    (게이트#14)의 내용이다 — 항목18의 실제 정의는 "자기가 검증하려는
    코드를 복사한 게이트는 항등식"(게이트#9 계열)이며 이 문단이
    비교하려는 대상이 아니다. 상세 §3 항목27 追記] — 항목18[=항목27]은
    "진단이 반복되는데 정본이 그대로"이고, 이 항목은 "정본은 이미
    갱신됐는데 소비처·원자료가 그대로"다. 실무 규칙: 인용금지·강등을
    등재할 때는 (a) 그 수치를 인용하는 모든 소비 문서(matrix·roadmap·
    positioning 등)와 (b) 그 수치를 처음 산출한 원 아티팩트 문서 양쪽에
    체크리스트로 전파를 확인하라 — 정본 문구 자체를 고치는 것만으로는
    안 끝난다. 상세 `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §7,
    `handoff-report/session_handoff_2026-08-16.md` §4-5.

59. ★★★**(2026-08-16, result-analyst R2 재분석 + claims-auditor 적대
    감사, GPU 0 — 방법론 게이트 #9 열 번째 재발 + 게이트 #18 사례)
    [★오인용 정정 2026-09-10: 정본=게이트#14/§3 항목27 — 상세 §3
    항목27 追記]
    결정량 자체가 항등식이었고, 그 항등식은 저장소가 이미 문서로
    갖고 있었다.** R2(§1-32)의 결정량②("`SM합 = (108−D_ttft)+D_itl`이
    108을 초과하는가")는 `SM합>108 ⟺ D_itl>D_ttft`인데, `sgptv` HI의
    TTFT-argmax가 **이 격자의 최대 decode arm(d44)**이므로
    `D_itl≤44=D_ttft`가 **데이터와 무관하게 확률 1로 성립**한다 —
    부트스트랩 "10000 draw 중 0건이 108 초과"는 검정력 0의 재진술이며
    이를 증거로 제시한 것은 **게이트 #9의 열 번째 재발**이다. ★**게다가
    이 항등식은 새로 만든 것도 아니었다** — `reports/
    PRIZE_SIZE_ARGUMENT_2026-08-16.md` §2.3(2)에 `> 108 ⟺
    D_itl > D_ttft`가 **이미 문자 그대로 적혀 있었고**, 메인 세션도
    result-analyst도 그것을 결정량 설계에 적용하지 않았다 — 이는
    **게이트 #18**[★오인용 정정 2026-09-10: 정본=게이트#14/§3 항목27
    — 상세 §3 항목27 追記](저장소가 같은 진단을 두 번 냈는데 정본이 안 바뀌면
    도구 규율 실패)의 사례이기도 하다 — 단 이번엔 "정본이 안 바뀌었다"가
    아니라 **"이미 문서화된 항등식을 설계 단계에서 못 알아봤다"**는
    변종이다. 실무 규칙: 결정량을 설계하기 전에 그 결정량이 데이터
    분포와 무관하게 참/거짓이 되는 극단 사례(여기서는 "TTFT-argmax가
    격자 경계일 때")를 먼저 대수적으로 점검하고, 저장소 안에 이미 같은
    부등식이 문서화돼 있는지 grep하라. 상세
    `../workspace/engine-port/results/slo_sched/
    ORACLE_REANALYSIS_2026-08-16.md` §3-4, `PROJECT_STATUS.md`
    "방법론 게이트" #40.

60. ★★★**(2026-08-16, gate #16 사전등록 2단 감사 — 방법론 게이트 #9
    열한 번째 재발, 새 성능 판정 아님, GPU 0) 게이트 #9는 감사
    대상이 아니라 검증하는 쪽에서도 재발한다.** 두 사례가 같은
    감사 라운드에 나왔다. **(i) 메인 세션(검증자)**: `g16_arm_order.
    py --verify`의 "모든 arm 평균 위치 3.000000 PASS"를 **독립 검증
    근거로 사용자에게 보고**했으나, 역순쌍으로 만든 **어떤** 순열
    조합에서도 항상 성립하는 항등식이었다(모듈 자신의 docstring이
    자인, claims-auditor가 정정). **(ii) 감사 자신**: claims-auditor가
    1차 감사에서 `Δ_SLO` 단일 60ms 점 결정량을 대체안으로 권고했고
    메인 세션이 rev2에서 채택했으나, 후속 산출에서 감사 스스로 그
    권고를 반증했다 — `S_itl`이 58.65/58.85/60.20ms 위의 거의 평탄한
    곡선 위 **문턱 지시함수**라 "확인 카탈로그 #5(metric cliff)"가
    새 결정량에 그대로 재발했고, rev3에서 사다리 함수로 교체됐다
    (C2→C2′). 이전까지 게이트 #9의 재발은 전부 **생산자**(사전등록·
    분석 코드·산출 문서 저자) 쪽이었다(#40=열 번째가 가장 최근
    사례) — 이번 둘은 **검증자·감사자** 쪽에서 나온 첫 사례다.
    실무 규칙: "독립 검증 PASS"·"감사가 권고한 대체 결정량"도
    데이터와 무관하게 항상 참이 되는 극단 사례가 있는지 먼저
    점검하라 — 검증·감사라는 역할 자체가 게이트 #9 면역을 주지
    않는다. 상세 `workspace/engine-port/results/slo_sched/
    PREREG_G16_RULES_REV3_2026-08-16.md` addendum A-4,
    `handoff-report/session_handoff_2026-08-16.md` §15.6,
    `PROJECT_STATUS.md` "방법론 게이트" #9(열한 번째 재발).

61. ★★**(2026-08-16, gate #16 사전등록 재감사, claims-auditor 신규
    결함 N7 — 새 성능 판정 아님, GPU 0) telemetry는 공짜 관찰자가
    아니다.** `multiplexing_mixin.py:470-473`을 통과하면
    `dual_worker.py:566-602 observe_scheduler`가 **모든 sync마다**
    실행된다(쓰기만 1/32 서브샘플) — 비용은 `O(waiting_queue +
    batch)` 파이썬 작업이고, 스케줄러 스레드가 임계경로인
    `--disable-overlap-schedule`에서는 이 오버헤드가 그대로 지연에
    얹힌다. ★**2026-07-15/18 sgptv 격자(HE0/HE2 다수 헤드라인의
    근거, §1-13·§1-19·§1-20·§1-32)는 telemetry 없이 돌았다**
    (`sharegpt_vary_bench.sbatch`·`he2_bench.sbatch`에
    `PDMUX_TELEMETRY_PATH` 미설정) — telemetry가 켜진 캠페인(G16
    신규 하네스 등)과의 **절대값 직접 비교는 빌드 드리프트 + 계측
    오버헤드의 합**이라 분리 불가하다. G16 **내부** 비교(전 arm
    동일 계측)는 이 결함의 영향 밖이나, 절대값을 07-15/18과 직접
    비교하는 것은 금지된다. ⚠️**기존 결과 스코프 영향 가능(정정
    아님, doc-steward 목록만 등재) — "긴장 A(HE2 vs C2)"가 정확히 이
    패턴이다**: HE2 쪽 하네스(`he2_bench.sbatch`·
    `sharegpt_vary_bench.sbatch`, §1-13·§1-19·§1-20 근거)는 telemetry
    OFF, C2/S2/sticky/Gate 1·2-S 쪽 하네스(`s8_scaleup/*`·
    `s2_sticky/*`·`p1_gates/*`)는 telemetry ON이며, 이미 §3 항목31이
    기록한 "캠페인 계통 오프셋 −5.4%"(S2/α 분석)의 미통제 인자
    목록(노드·바이너리·날짜·워크로드)에 **telemetry 유무는 없다** —
    이 오프셋의 일부 또는 전부가 계측 오버헤드일 가능성은 아직
    검토된 적이 없다. 다음 세션 result-analyst/claims-auditor 판단
    대상이며, 이번 세션엔 정정하지 않는다(GPU 0·doc-steward 스코프
    밖). 분리하려면 telemetry-OFF 대조 부팅이 필요하다. ★★**정정
    (2026-08-21, doc-steward — S-6 검정력 계산,
    `workspace/engine-port/results/slo_sched/S6_POWER_2026-08-21.md`,
    GPU 0·새 성능 판정 0건)**: 위 "n≥2(≈0.3 GPU-hr)"는 **반증**됐다
    — 필요한 n은 δ와 사전값의 함수이며, 이 격자의 구속 셀(HI
    `M_ttft`)에서 최소 **5쌍**(δ=5.4% 참조값, 점추정)~**18쌍**(보수
    사전값 UB95)이고, 부팅 단가는 실측 **0.1272 GPU-hr/부팅**
    (457.8s — B-2가 적은 값의 2배). ★단 **S-6 설계 자체는 규칙층
    감사 `NO-GO`**(死因 4건, 전부 GPU 0의 문면 수리로 해소 가능하며
    하네스 착수 전에 잡힘)이지 **계측 축 분리가 불가능하다는
    반증이 아니다**(방법론 게이트 #21과 혼동 금지 — 이건 설계
    반려이지 측정 실패도 실험 방향 반증도 아니다). **등록된 n은
    아직 없다.** 상세 `workspace/engine-port/results/slo_sched/
    PREREG_G16_RULES_REV3_2026-08-16.md` addendum B-2(N7, 정정 표시
    병기), `handoff-report/session_handoff_2026-08-16.md` §15.5,
    `PROJECT_STATUS.md` "방법론 게이트" #41(2026-08-21 정정)·"다음
    실험 gate" #17 2026-08-21 갱신(2차).

62. ★★**(2026-08-16, 세션4, doc-steward 등재 — G16 스모크 884292
    하네스 감사에서 발견, 방법론 게이트 #21의 거울상, GPU 0·새 성능
    판정 아님) 게이트가 자기 실패를 성공으로 라벨링할 수 있다.**
    §3 항목35(교훈 항목21, "측정 실패를 게이트 실패로 라벨링 마라")는
    코드가 **성공한 측정을 실패로** 오라벨한 사례들이었다. 이번은
    그 **거울상**이다: G16 스모크 체커 `9_H2_COUNT_AND_RESIDENCY`가
    `controller_summary.json`을 못 열면 `except Exception:
    print("{}")`로 삼키고 **PASS를 찍었고**, `G16_SMOKE_OVERALL`
    논리곱이 **item 9를 아예 참조하지 않았다** ⇒ 884292가
    `residency_fraction={}`(측정이 사실상 전무한 상태)를 출력하면서
    `do submit`을 말할 수 있었다. 이 경로는 addendum A-2가 요구하는
    "arm 라벨 = 동거 구간의 명목 split" 조건부 라벨의 **크기 기준선을
    캠페인 내내 비워 놓을 수 있는** 종류의 결함이었다.
    반영(커밋 `37cf6b8`): `9a`(스냅샷 카운트)/`9b`(residency)로
    분리해 파일 부재·파싱실패·키 부재·빈 dict·퇴화 전부 FAIL로 판정,
    `OVERALL` 논리곱에 편입. 검증: 신규 `g16_smoke9_check.py`(8케이스)의
    case H가 **실제 884292 아티팩트에 새 게이트를 걸어 PASS→FAIL로
    뒤집는 것**을 양성대조로 사용. 실무 규칙: 게이트/스모크 체커
    작성 시 (i) 예외를 삼키는 모든 `except` 블록이 FAIL로 귀결하는지,
    (ii) 전체 판정의 논리곱/논리합이 **정의된 모든 item을 실제로
    참조하는지**를 별도로 assert하라. 상세 `PROJECT_STATUS.md`
    "방법론 게이트" #42, `handoff-report/session_handoff_2026-08-16.md`
    §4-2.

    ★**(2026-08-21, 2차 세션, `%smid` R0 2층 감사에서 발견 — 새
    사례 追記, GPU 0·새 성능 판정 아님) 관측이 0인 것 자체가
    공허참으로 PASS할 수 있다.** 위 884292 사례는 "예외를 삼켜
    실패를 성공으로" 였으나 이번은 예외조차 나지 않는다 — 입력이
    빈 집합이라 **집합 연산이 항상 참**이 된다. `%smid` R0
    스코어러가 빈 census(전 union=∅)를 받으면 `∅∩∅=∅`이므로
    `disjoint` 통과, `∅=∅`이므로 `tiles_D` 통과, `_saturated`가
    `∅→∅`를 "포화"로 판정해 D1 하드 게이트까지 통과 — **관측 0건인
    실행이 `GLOBALLY_CONSISTENT_LABEL`+`stop=False`를 낸다**(메인
    세션 재현: `score(_synth([0,0], dsize=0))` →
    `GLOBALLY_CONSISTENT_LABEL`, `facts.sizes=[0,0]`). ★이 자리는
    **2026-08-21 초 fail-open 수리(죽은 코드 2건)가 손대지 않은
    자리**였다. 해소는 논리 수정이 아니라 **양성 하한을 포화·일치
    검사 앞에** 두는 순서 변경. 상세 `PROJECT_STATUS.md` "방법론
    게이트" #42 追記(2026-08-21), `workspace/engine-port/results/
    smid_census/audit_smid_r0_2026-08-21/VERDICT.md` C1.

63. ★★**(2026-08-16, 세션4, doc-steward 등재 — G16 사전등록 분석기
    `g16_analyze.py` 감사, claims-auditor F1, GPU 0·새 성능 판정
    아님) 분석기가 사전등록 기호를 조용히 재정의하면 자기 대조를
    깨고 중심 산출물을 침묵시킨다.** `g16_analyze.py` 최초 구현이
    §4가 bare argmin으로 **정의**한 `D_itl`을 §6의 K1 식별 게이트를
    통과할 때만 값을 돌려주는 것으로 **조용히 재정의**했다 — §6은
    식별을 판정의 *조건*으로만 얹을 뿐 §4 기호를 재정의하지 않았는데도.
    부작용: (a) 자기 양성대조 **PC-C가 깨짐**(§7 원문 "1차 추정량으로도
    `D_ttft=d44·D_itl=d44`"가 추정량에 스코프를 명시했는데, 재정의판
    분석기는 미식별 시 `Δ=None`을 돌려줘 이 표적을 통과 못함).
    (b) 미식별 시 `forced_cell='undetermined'`가 돼 **§3 강제표(설계의
    중심 산출물)가 가장 개연적인 결과에서 자동 침묵**했다. 반영(F1,
    커밋 `8311d6c`) = bare argmin 복원 + K1을 `delta_citable`/verdict의
    **인용 게이트**로 분리 → PC-C 5/5 통과·§3 강제표 복원.
    ★**메인 세션 오진 1건 기록**(재발 방지용): 이 결함을 처음
    발견했을 때 *"PC-C 표적이 §6 게이트를 통과 못 하므로 **사전등록
    텍스트 결함**"*이라 보고했는데 **절반 틀렸다** — 사전등록 §4·§7은
    문제 없었고, 결함은 **분석기가 §4 기호를 게이트-조건부로 재정의한
    것**이었다. 근거로 든 문장도 estimand를 혼동했다("ORACLE §3-4
    재현"이 실은 문턱술어 도너(0.595/0.405)와 위치통계량 도너
    (0.638/0.362)의 우연한 근접값 비교였다 — 게이트 #9/§3 항목39가
    지목한 바로 그 추론 패턴, "숫자가 맞으니 같은 경로"). 일치하는
    것은 **결론**(d44/d34 비식별)이지 추정량이 아니다. 실무 규칙:
    분석기 감사에서 "결과가 사전등록 문구와 다르다"를 발견하면
    **먼저 분석기가 그 문구의 기호를 실제로 그대로 구현했는지 확인**
    하고 나서 사전등록 결함으로 보고하라. 상세 `PROJECT_STATUS.md`
    "방법론 게이트" #43, `handoff-report/session_handoff_2026-08-16.md`
    §4-3.

64. ★**(2026-08-16, 세션4, doc-steward 등재 — G16 사전등록 분석기 PC-B
    감사, 방법론 게이트 #9 계열, GPU 0·새 성능 판정 아님) 양성대조의
    빈 서명 구멍.** `g16_analyze.py`의 최초 PC-B(양성대조) 구현이
    실제로 **빈 서명 집합으로도 통과**할 수 있었다 — 대조가
    estimand를 아예 실행하지 않아도 "통과"를 찍을 수 있는 구조였다
    (방법론 게이트 #9 아홉 번째 재발·§3 항목56(C)의 C2-R 양성대조가
    다른 코드 경로를 타면서도 표적값을 재현했던 사례와 같은 계열의
    취약점). 반영: (a) 서명을 **런타임에 실제 인자·분기로부터 기록**
    하도록 바꾸고, (b) **"빈 서명 집합은 통과 불가"** 규칙을 추가하고,
    (c) **`PC-B-neg`**(kwargs 하나만 바꿔 비교가 실제로 차이를
    잡아내는지 확인하는 음성 방향 대조)를 신설했다. 실무 규칙:
    양성대조 설계 시 "표적값 일치"만이 아니라 (i) 서명이 비어 있지
    않은지, (ii) 인자를 바꾸면 대조가 실제로 반응하는지(음성 대조)를
    함께 assert하라 — 이 둘이 없으면 양성대조가 항상 통과하는 항등식
    으로 퇴화할 수 있다. 상세 `PROJECT_STATUS.md` "방법론 게이트" #44,
    `handoff-report/session_handoff_2026-08-16.md` §4-3.

65. ★★★**(2026-08-17, G16 결과 문서 §2.4 감사, 방법론 게이트 #40/#9
    열두 번째 재발, GPU 0·새 성능 판정 아님) 감사 목적으로 쓴 검사
    자신이 항등식일 수 있다 — 비식별성의 "증거"가 비식별성의
    "정의"였다.** `gap_upper`(HI/LO 도너 미식별의 근거 통계량)가
    순수 노출차만으로 설명되는지 확인하려던 검사가, 상태-혼합 모형
    `M_itl(a) = w(a)·S(a) + (1−w(a))·U(a)`에서 **arm당 관측치 1개**
    (주변 평균)·**미지수 2개**(`S(a)`·`U(a)`)를 가정 2개(`U(d64)=U(d74)`,
    `S−U=Δ`)로 강제한 뒤 `Δ = gap_upper / (w(d74)−w(d64))`를 푸는
    것이었다 — **식 1개·자유모수 1개**라 `Δw ≠ 0`이기만 하면
    **관측값과 무관하게 항상 유일해를 갖는다**(반증 가능성 0). 초판
    결과 문서가 이것을 *"노출차만으로 gap이 정확히 재현된다"*는
    **발견**처럼 적었으나, 감사가 "이 검사는 비식별성의 *정의*를
    비식별성의 *증거*로 제시한 것"이라 정정했다(G16_RESULTS §2.4).
    이전 재발(§3 항목18·39·56·59·60 등, 게이트 #9 열한 차례)은 전부
    **생산자 또는 검증자**가 만든 항등식이었으나, 이번은 **감사·진단
    목적으로 설계된 검사 자체**가 항등식이었던 첫 사례다. 실무 규칙:
    새 진단·감사 검사를 설계할 때도 "이 검사가 데이터와 무관하게
    항상 같은 결론을 내는 자유도가 있는가"를 먼저 대수적으로
    점검하라 — 감사자의 역할이 항등식 면역을 주지 않는다(§3 항목60의
    "검증자 쪽 재발"과 같은 계열, 이번엔 대상이 진단 도구 자체).
    상세 `workspace/engine-port/results/slo_sched/
    G16_RESULTS_2026-08-17.md` §2.4, `PROJECT_STATUS.md` "방법론
    게이트" #45.

66. ★★**(2026-08-17, G16 결과 문서 §1.3 감사, GPU 0·새 성능 판정
    아님) 사다리 해상도가 사전등록된 payoff 구간을 은폐할 수 있다.**
    G16 사전등록(K8)은 `Δ_SLO` 사다리를 45–80ms, **1ms** 스텝으로
    등록했다. 초판 결과 문서는 이 사다리(45–58ms `UNREACHED` / 59–60ms
    미세 변화 / 60ms+ `NEGATIVE`)만으로 *"60ms에서 tax 없음"*을
    헤드라인으로 냈으나, 분석기 자신이 함께 산출한
    `s_itl_exact_bands`는 **폭 0.092ms짜리 밴드**
    (`[58.533, 58.625)`)에서 `Δ_SLO`의 부호가 **+20(`TAX_POSITIVE`)**
    로 뒤집힘을 보였다 — 1ms 격자는 이 밴드를 **볼 수 없다**(분석기가
    *"cite the exact bands"* 경고를 찍었는데도 초판이 사다리만
    인용했다). 하필 이 밴드가 사전등록(rev3 §4-1)이 *"이 캠페인의
    SLO-관련 payoff는 전적으로 이 구간(≲58.6ms)에 있다"*고 예언한
    바로 그 구간이었다 — **가장 중요한 구간에서 가장 거친 격자를
    썼다.** 실무 규칙: SLO/문턱 스윕을 사다리(고정 스텝)로 등록하더라도,
    결정량이 스텝보다 좁은 폭에서 부호를 바꿀 수 있는 계단함수
    (예: `S_itl`처럼 min-연산 기반 정수값)라면 **exact breakpoint를
    별도 산출·병기**하도록 사전등록 자체에 강제하라 — 사다리는 사람이
    읽기 위한 요약일 뿐 판정의 정본이 아니다. 상세
    `workspace/engine-port/results/slo_sched/G16_RESULTS_2026-08-17.md`
    §1.3, `PROJECT_STATUS.md` "방법론 게이트" #46.

67. ★★★**(2026-08-18, 메인 세션 자기정정, GPU 0·새 성능 판정 아님,
    항목41의 열두 번째 재발) 인용금지는 정본 등재만으로 전파되지
    않는다.** 위 §1 항목33이 "split 상태 decode batch 절대값
    33.04/20.39/19.49(재현 경로 없음)"의 인용을 승격금지(vii)로 못박은 [CS-OK]
    **바로 다음 날**, 메인 세션이 새 분석 문서에서 이 값을 다시
    인용했다 — 사람이 매번 정본 전문을 기억해 새 글과 대조하는 방식이
    실패한다는 것이 실증됐다. 대응: 사람의 기억에 의존하지 않는
    **기계적 차단 도구**
    `workspace/engine-port/scripts/discipline/check_citation_stops.py`
    + 레지스트리 `citation_stops.tsv` 신설. 1차 설계(저장소 전체
    스캔)는 40파일 30건 오탐(사전등록·승격금지 목록 자체가 금지
    문구를 정당하게 열거해야 함)으로 **폐기**됐고, 실패 모드에 맞춰
    **커밋에 새로 추가되는 줄(diff `+`)만** 검사하는 형태로 재설계했다
    — `[CS-OK]` 마커로 의식적 예외 인정, `audit_*/`·`scripts/
    discipline/` 경로 면제, 레지스트리가 비면 통과가 아니라 **에러로
    죽는다**(빈 서명 구멍 방지, 항목47과 같은 계열). 양방향 검증:
    실제 위반(33.04) 재현 exit 1 · 이 감사 산출물 자체(5,061줄) 통과 · [CS-OK]
    숫자 우연 충돌(오탐) 1건을 레지스트리 주석으로 등재. ★**한계
    병기**: 추가 줄만 보므로 **트리에 이미 있는 위반은 못 잡는다** —
    재발 방지이지 소급 감사가 아니다. 실무 규칙: 인용금지 등재는
    "정본에 적었다"이지 "전파됐다"가 아니다 — 등재 당일 이후의 **모든
    신규 문서 작성 행위**가 각자 독립된 실패 지점이다. 상세
    `workspace/engine-port/scripts/discipline/citation_stops.tsv`,
    `PROJECT_STATUS.md` "방법론 게이트" #47.
    ★추가 사례(2026-08-21, doc-steward — **위반 아님, 선제 정정이라
    재발로 신규 등재하지 않음**): `S6_POWER_2026-08-21.md`가
    반증한 B-2의 "n≥2(≈0.3 GPU-hr)"가 세 곳(`CONSENSUS.md` §3
    항목61·`PROJECT_STATUS.md` 방법론 게이트 #41·원 사전등록
    `PREREG_G16_RULES_REV3_2026-08-16.md:587`)에 2026-08-16부터
    그대로 남아 있었다는 사실 자체가 이 항목이 경고한 패턴(정본
    등재는 전파를 보장하지 않는다)의 거울상이다 — 다만 이번엔 그
    stale 값이 **새 문서에 실제로 잘못 인용되기 전에** 잡혀 세 곳을
    동시에 정정했다.

68. ★★**(2026-08-18, 메인 세션 자기정정, GPU 0·새 성능 판정 아님)
    결과 디렉터리 이름을 캠페인 이름으로 오인하지 마라.**
    `results/slo_sched/`는 "G16 캠페인 디렉터리"가 아니라 **12개
    캠페인의 447개 bench 파일이 섞인 공유 디렉터리**다(prefix 분해:
    `iact` 77 · `g16` **68** · `lffShort`/`lffLong` 46 · `he2A`/`he2B`
    42 · `sgptvLo`/`sgptvHi` 33 · `sgpt`/`jl` 22 · `mixA`/`mixB` 6).
    이 오인이 2026-08-18에 **"G16만 밴드질량 이상치"라는 사실 오류**를
    만들었다 — `g16_` prefix로만 필터해 전수 집계하면 G16 HI
    밴드질량은 **67.47**이고, θ=60 부근 밴드질량을 계산 가능한 형제
    서브캠페인 3개가 **같거나 위**였다. 실무 규칙: 캠페인 단위 통계를
    집계하기 전에 디렉터리가 실제로 그 캠페인 전용인지 확인하고,
    공유 디렉터리라면 파일명 prefix(또는 매니페스트)로 서브캠페인을
    분해한 뒤 집계하라 — "디렉터리 = 캠페인"은 검증 없이 가정하면 안
    되는 명제다. 상세 `handoff-report/session_handoff_2026-08-18.md`,
    `PROJECT_STATUS.md` "방법론 게이트" #48.

69. ★★★**(2026-08-18, 메인 세션 자기정정, GPU 0·새 성능 판정 아님,
    방법론 게이트 #18 최강 사례[★오인용 정정 2026-09-10: 정본=
    게이트#14/§3 항목27 — 상세 §3 항목27 追記]) 정본이 이미
    `ILL-POSED`로 판정한
    측정점을 재분석에 쓰지 마라.** 2026-08-18에 메인 세션은
    `g2_0_full` phase A(rA5 운영점)의 평균에서 "d34 골짜기"(`d44-d34`
    +33.59pp)를 발견처럼 보고했으나, **같은 계열의 `g2_0_hard/
    hardened_disjoint_verdict_2026-07-25.md`가 바로 그 rA5 운영점을
    이미 `ILL-POSED`로 판정**해 두었고(TTFT 3s-cliff bimodality,
    d44/d54 견고성 순위가 sweep 간 완전 반전), `g2_0_full/
    disjoint_verdict_2026-07-24.md` 자신도 같은 d34 rep1/rep4의 t50
    3063/3385ms를 "cliff" 사례로 **이름까지 붙여** 이미 기록해 두었다
    — "골짜기"로 재해석된 것이 그 문서가 이미 "절벽"이라 이름 붙인
    바로 그 관측치였다. 재현 캠페인 `g2_0_hard`(독립 재현)에서는 이
    차이의 **부호가 반전**되고(원 문서 페어드 CI [−22.6,+89.8], 0
    포함), 애초에 통계적으로 유의하지 않았다. 이전 게이트 #9 재발
    11회는 대체로 "결정량 자체가 항등식"이었던 데 비해, 이번은
    **"판정할 자유가 애초에 없는 측정점(정본이 이미 ill-posed로 닫은
    지점)을 판정 대상으로 다시 연 것"**이라 게이트 #18[★오인용 정정
    2026-09-10: 정본=게이트#14/§3 항목27 — 상세 §3 항목27 追記]의 최강 사례로
    등재한다 — 이번엔 정본이 "안 바뀐" 게 아니라 **판정서를 읽지
    않고 지나쳤다.** 실무 규칙: 원자료 디렉터리를 재분석 대상으로
    열기 전, 그 디렉터리(또는 그 캠페인을 다루는 CONSENSUS/
    PROJECT_STATUS 절)에 이미 `*_verdict_*.md`류 판정서가 있는지
    먼저 찾아 읽어라 — 원자료가 남아 있다는 사실이 "판정 미정"을
    뜻하지 않는다. 상세 `workspace/engine-port/results/g2_0_hard/
    hardened_disjoint_verdict_2026-07-25.md`,
    `workspace/engine-port/results/g2_0_full/
    disjoint_verdict_2026-07-24.md`, `PROJECT_STATUS.md` "방법론
    게이트" #49.

70. ★★★**(2026-08-19, gate #13 rev3 재감사, claims-auditor, GPU 0·새
    성능 판정 아님, 게이트 #9의 열세 번째 재발) 자기 수리를 검증하는
    검사 자신이 반증 불가능한 항등식일 수 있다.**
    `DESIGN_G13_JOB_BATCH_REV3_2026-08-19.md` 초판은 감사가 지목한
    死因 3건(F2 가드 문턱 오류·Ha8 σ_boot의 부팅 1개 의존·`power2()`의
    exact-F 하드와이어)을 규칙층에서 수리한 뒤, 그 수리를 "검증"한다는
    명목으로 검사 3건(구 PC8·구 S3·구 S4)을 대조/자기검사 집합에 넣고
    `all_pass=true`로 계수했다. 재감사가 확인한 바, 셋 다 **데이터와
    무관하게 항상 참인 항등식**이었다 — PC8(`F₀.₀₅<1`)은
    `F₀.₀₅(d1,d2)=1/F₀.₉₅(d2,d1)`이고 `F₀.₉₅>1`이 항상 성립하므로
    어떤 격자에서도 위반 불가, 구 S3는 `_ub_exact_f`의 대수 구조상
    `UB≤0 ⟺ msb≤fq_lo·msw`가 구성상 참(게다가 `_oc`를 호출하지 않고
    가드 식을 복사 재구현해 실제 가드 줄의 오타를 못 잡는 설계였다),
    구 S4는 `msb>msw`면 `v>0`이라 검사 대상 사건이 애초에 발생
    불가능했다. rev2가 이미 겪은 실수(F-역함수 항등식을 `identity_
    only`로 분리해 회피)와 **같은 실수의 재발**이며, 이번엔 "수리를
    검증하는 검사 자신"이 항등식이었다는 점에서 게이트 #9의 새로운
    변종이다. **해소**: S3·S4를 `_oc`를 **실제로 호출**하고 `_oc`가
    쓰지 않는 독립 경로(해석적 F 분포)와 대조하도록 재작성 —
    σ_job=0에서 exact-F 가드는 정의상 0.05 확률로, Satterthwaite
    가드는 `P(F≤1)`로 발동해야 하고, 관측치가 그 이론값과 일치하는지
    검사한다. **변이 테스트로 반증 가능성을 증명**했다: 가드를 rev2의
    `msb≤msw`로 되돌린 사본에서 재작성된 S3가 **0.53 vs 기대 0.05로
    FAIL**한다(S2도 FAIL) — 구 항등식판 S3는 이 변이본에서도 통과했을
    것이므로 애초에 아무것도 검증하고 있지 않았다. ⇒ **신규 게이트
    후보**: **"자기 수리를 검증하는 검사는 그 수리를 되돌린 변이본에서
    반드시 실패해야 한다"** — 항등식 혼입을 사람이 매번 대수로
    확인하지 않고 기계적으로 걸러내는 유일한 방법이며, 이번에 실제로
    작동해 반증 불가능한 검사 3건을 `all_pass`에서 분리시켰다(재구성
    후 실제 반증 가능한 검사는 대조 19건 + 자기검사 7건 — 초판이 쓴
    "20건/4건"은 항등식을 포함한 계수였다).
    ★**부수 등재(B7) — 재현성 지뢰**: rev2 문서 상단이 지시한 재현
    명령(`design_g13_stats.py rev2 --out DESIGN_G13_STATS_REV2_
    2026-08-17.json`)은 rev3가 같은 함수(`_oc`/`power2`/`seq2`)를
    **공유**하는 코드 경로를 수리했기 때문에, 그 명령을 그대로
    실행하면 **정본 rev2 JSON을 수리된 숫자로 덮어써** rev2가 어떤
    수치를 보고했는지의 기록 자체를 지울 수 있었다. `design_g13_
    stats.py`가 기존 파일 덮어쓰기를 **거부**하도록 수정(`--force`로만
    우회)하고, rev2 문서 상단에 그 사실을 경고 배너로 남겼다 — 사전등록
    문서가 지시하는 재현 명령 자체가 그 문서를 무효화할 수 있다는
    일반적 위험의 구체 사례. 실무 규칙: (i) 규칙 수리를 검증하는
    자기검사를 설계할 때, "이 검사가 통과하는 데 필요한 최소 조건이
    무엇인가"를 먼저 묻고 그 조건이 데이터에 의존하는지 확인하라(의존
    안 하면 항등식이다). (ii) 가능하면 검사가 수리 전 코드에서 반드시
    실패함을 실제로 실행해 확인하라(변이 테스트) — "논리적으로
    실패해야 한다"는 주장만으로는 부족하다(구 S3가 그 실패 사례).
    (iii) 개정판이 이전 판의 산출 파일을 재생성 명령으로 덮어쓸 수
    있는 공유 코드 경로가 있는지 확인하고, 산출 파일 쓰기 경로에
    덮어쓰기 방지 가드를 기본값으로 둬라. 상세 `workspace/engine-port/
    results/s8_scaleup/DESIGN_G13_JOB_BATCH_REV3_2026-08-19.md`
    §4.1·§6, `DESIGN_G13_JOB_BATCH_REV2_2026-08-17.md`(재현성 지뢰
    경고 배너), `PROJECT_STATUS.md` "방법론 게이트" #50.

    ★**추기(2026-09-11, G-3, `r2_correctness` 트랙, claims-auditor
    결과 감사 §1.6·§6, GPU 0 — 이 항목의 측정 층 판본)**: 자기
    수리의 검증 검사만 항등식일 수 있는 게 아니라, **동치 게이트의
    검출력(민감도)도 "스코어러가 항상-통과 변이본을 잡아낸다"는
    검사만으로는 보증되지 않는다** — 그 검사는 스코어러 층만
    재고, 엔진+프롬프트라는 측정 층 자체의 민감도는 재지 않는다.
    job 907100의 O probe 출력 8/8이 passage 그대로의 복사라
    argmax 마진이 대부분 구간에서 작았는데도, 하네스 v2의 "항상-
    통과 변이본 검출" 확인은 이 사실을 드러내지 못했다. 실무
    규칙: 동치 게이트를 등록할 때는 스코어러 변이 테스트와
    별개로, 알려진 미세 수치 섭동이 실제로 불일치를 1건 이상
    만드는지 확인하는 측정 층 양성대조를 사전등록하라. 대응
    `PROJECT_STATUS.md` "방법론 게이트" #50(追記).

71. ★★**(2026-08-21, gate #13 캠페인 해제 절차, 메인 세션, GPU 0·새
    성능 판정 아님) 블라인딩 감시 문자열을 설명하는 문서가 그 문자열
    자체를 인용하면 자기 자신을 건다.** `g13_analyze.py --unblind`는
    `PREREG_G13_2026-08-20.md`에 `AUDIT_STATUS: PENDING` 감시 문자열이
    있으면 거부하도록 짜여 있었는데, 첫 해제 시도에서 그 문서 §2가
    블라인딩 기전을 **설명하며 감시 문자열을 그대로 인용**해 자기
    자신을 걸었다. **fail-closed 방향**이라 안전했다 — 거짓 unblind를
    허용하는 실패가 아니라 정당한 unblind를 거부하는 실패였다. 해소:
    분석기 SHA(`01448211…`)를 지키기 위해 문서 쪽 인용을 우회
    서술로 재작성. 증거 `G13_ANALYSIS_2026-08-21_REFUSED.json` 보존.
    실무 규칙: 자동화된 감시 문자열을 설명 목적으로 문서에 적을
    때는 감시기가 검색하는 정확한 형태로 인용하지 말 것(paraphrase).
    상세 `workspace/engine-port/results/s8_scaleup/G13_RESULTS_
    2026-08-21.md` §5, `PROJECT_STATUS.md` "방법론 게이트" #51.

72. ★**(2026-08-21, seq3 8티어 확장, 메인 세션) 격자를 한 점만 넓히고
    멈추면 그 자체가 격자 산물이다.** seq3 결론("sequential은 예약액을
    못 낮춘다")은 감사가 8티어×2arm×2m으로 깨뜨리려다 실패해 생존
    했으나, 메인 세션이 격자를 **k=14 한 점만** 추가하고 멈춘 탓에
    최저가(**k=13/3.12**, 총액 **10.80** — 인용값 11.04는 stale)와
    격자 산물 크기(**0.72** — 인용값 0.48은 stale, m축까지 넓히면
    1.76)가 부정확하게 인용됐다. 방법론 게이트 #16(스코프 확장은
    원 격자를 전부 재현하라, 2026-08-07)의 재발이지만 이번엔 "확장을
    아예 안 함"이 아니라 **"확장을 부분적으로만 하고 멈춤"** 이라는
    새 형태다. 실무 규칙: 격자를 넓히는 실험은 넓힌 축의 전 범위를
    스윕하거나, 못 하면 그 사실 자체를 결과에 명시하라(부분 확장에서
    나온 최저가·산포 인용 금지). 상세 `handoff-report/session_
    handoff_2026-08-21.md` §2.3, `PROJECT_STATUS.md` "방법론 게이트" #52.

73. ★**(2026-08-21, S0(a) 감사, claims-auditor) 비용 정합 없이 두
    대조를 견주면 분모가 틀린다.** S0(a) 초판이 *"C-g의 전제가
    성립하지 않는다"*고 결론 낸 판정선은 **1 부팅쌍짜리** half-split
    대조를 **2 부팅쌍짜리**가 필요한 부팅-간 대조의 SD와 직접
    비교했다 — 같은 예산(부팅쌍 N개)에서 두 설계의 SE가 다른
    상수(`s_alt/√N` 대 `2σ_boot/√N`)로 스케일한다는 사실을 놓쳤다.
    비용 정합 판정선(`s_alt` 대 `2σ_boot`)으로 재판정하면 답이
    뒤집힌다(부팅당 8구간 교대는 이기고 4·2구간은 진다). 실무 규칙:
    서로 다른 측정 설계를 비교하는 판정선을 세울 때는 두 설계가
    "같은 예산에서 무엇을 추정하는가"를 먼저 대수로 적고, 그 식에서
    분모(표준오차 스케일)가 실제로 같은지 확인하라(다르면 비용
    정합 변환 후 비교). 상세 `workspace/engine-port/results/
    s8_scaleup/S0A_VERDICT_2026-08-20.md` §0, `PROJECT_STATUS.md`
    "방법론 게이트" #53.

74. ★★**(2026-08-21, G18 rate-축 정본 오염 발견, 메인 세션) 태그는
    오염을 막지 못한다 — 분석기의 glob/regex를 직접 확인해야 한다.**
    `g18_probe_feeder.sh`가 프로브 run id에 `g16_` 접두사를 재사용
    했는데, `g16_analyze.py:953`의 글롭+regex가 그 id를 정상 매치하고
    mode 필터는 `smoke`만 걸러 **완주한 프로브가 G16 정본 블록으로
    조용히 편입될 뻔했다** — "태그가 막아준다"는 메인 세션 자신의
    주석은 코드를 확인하지 않고 쓰인 거짓이었다. 실제 오염은
    **0건**(발견 즉시 접두사를 `g18probe_`로 바꿔 구조적으로 차단,
    검증 완료). 실무 규칙: 이름 규칙(prefix/tag)으로 캠페인을
    격리한다고 주장하기 전에 소비하는 분석기의 실제 매칭 코드
    (glob 패턴·정규식)를 읽고 그 이름이 실제로 안 걸리는지 확인
    하라 — 이름 규칙 자체는 검증되지 않은 약속일 뿐이다. 방법론
    게이트 #48(결과 디렉터리 이름 오인)의 자매 사례. 상세
    `workspace/engine-port/results/slo_sched/G18_RATE_VALUE_
    2026-08-20.md` §6, `PROJECT_STATUS.md` "방법론 게이트" #54.

75. ★★**(2026-08-21, 2차 세션, `%smid` R0 2층 감사 실행에서 도출,
    doc-steward 신설, GPU 0·새 성능 판정 아님) 감사 산출물을 파일로
    남기지 않으면 조건이 소실된다.** 2026-08-14 감사가 `%smid` R0에
    낸 `CONDITIONAL-GO(5조건)`은 원문이 저장소 어디에도 남지 않았다
    — `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리의 **한
    줄**과 `handoff-report/session_handoff_2026-08-15.md`의 **두
    줄**(개수와 결함 2건만)이 전부였고, 판정이 나온 2026-08-14
    날짜의 핸드오프 파일 자체가 **존재하지 않는다**. 2026-08-21에
    다음 세션이 이 조건들을 다시 읽으려 했을 때 **7일 만에 원문이
    소실**돼 있었다 — 2층 감사가 조건을 "복원"이 아니라 **처음부터
    새로 도출**해야 했다(결론은 겹쳤으나 그것을 보장하는 장치가
    없었다). ★이 저장소에는 같은 결손을 가진 설계가 **6건** 더
    있다(LTSM P1·E1-b/c·E-1·G13·kernel_mech rev2·G17/E-B1 —
    `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리의 "감사
    보고서(있는 것만)" 문단). 실무 규칙: (i) 규칙층·하네스층 감사가
    차단/조건부-통과 판정을 낼 때는 판정 요약을 정본에 등재하는
    것과 **별개로** 감사 산출물 전문을 파일로 저장한다
    (`results/<트랙>/audit_<이름>_<날짜>/VERDICT.md` — 이번 세션이
    `%smid` R0·kernel_mech rev5에서 이 규율을 시작했다). (ii) 그
    파일 안에 왜 이 파일이 존재하는지(선행 판정의 소실 여부)를
    명시한다. (iii) 기존 6건에 이 규율을 소급 적용할지는 **별건
    판단 대상으로만 등재**한다(이번 세션은 소급 적용하지 않았다).
    상세 `workspace/engine-port/results/smid_census/audit_smid_r0_
    2026-08-21/VERDICT.md`(머리말 + caveat 4), `PROJECT_STATUS.md`
    "방법론 게이트" #55.

76. ★★**(2026-08-22, `%smid` R0 결과 감사, claims-auditor, GPU
    0.0275 GPU-hr) 보고 필드의 이름이 값의 부정일 수 있다.**
    `smid_l0_verdict_889631.json`의 `setup.green_ctx_attached`는
    값이 `green_ctx_is_null`이라 **이름이 값의 정반대**다(`false`가
    "green ctx가 붙어 있다"는 뜻). 자매 필드 `plain_control_detached`는
    정반대 규약(`true`가 "안 붙어 있다")을 쓴다 — 같은 판정서 안에서
    필드마다 극성이 뒤집혀 있다. 같은 판정서에 **N1**도 있다:
    `.txt` 판정서가 `smid_l0_census.py:1381`의 `[:4000]` 절단으로
    `stop`·`plain_control_detached`·`control_status` 세 필드를
    통째로 누락한다(`.json` 4777B vs `.txt` 4127B, grep 0건). ★**합성
    효과**: `.txt`만 읽으면 *"green pair에 green ctx가 안 붙었다"* =
    **진실의 정반대**로 읽는다(게이트 #21의 **보고 층** 변종). 실무
    규칙: (i) 불린 필드는 그 값이 참일 때의 의미로 이름 짓는다.
    (ii) 사람이 읽을 판정서 파생 포맷(`.txt`)은 절단으로 필드가
    빠지지 않는지 `.json`과 대조하지 않으면 인용 금지 대상이다.
    ⇒ **`smid_l0_verdict_889631.json`만 인용, `.txt`/`.out` 인용
    금지**. 상세 `workspace/engine-port/results/smid_census/
    {smid_l0_verdict_889631.json, smid_l0_verdict_889631.txt}`,
    `PROJECT_STATUS.md` "방법론 게이트" #56.

77. ★**(2026-08-22, `%smid` R0 결과 감사, claims-auditor, GPU 0)
    결정론적 열거를 확률적 커버리지 증거로 쓰지 마라.** R0의 D1
    하드 게이트는 관측 SM id 히트 분포가 그리드 점마다 완전 균등
    (`min_hits==max_hits==155`, `S_pre`/`S_post`/idx0/idx3 전부)함을
    "사다리 평탄"의 근거로 삼는데, 이 스윕은 커널을 **결정론적으로
    반복 열거**하는 설계라 균등성은 재표집(resampling) 하에서의
    안정성 증거가 아니다(무작위 표본이 아니므로 신뢰구간·검정력
    개념 미적용). ★등재만 — D1이 실제로 요구하는 조건("그리드
    마지막 두 점에서 동일 집합")은 결정론적 열거로도 충분히
    검증되므로 R0 판정 자체는 흔들리지 않는다. 상세 `workspace/
    engine-port/results/smid_census/smid_l0_verdict_889631.json`
    (`D1` 블록), `PROJECT_STATUS.md` "방법론 게이트" #57.
78. ★**(2026-08-22, 전환 비용 재분석, 메인 세션 — GPU 0) 분석층
    라벨의 의미를 코드와 대조하지 않고 추정하지 마라(항목76의
    쌍둥이 사례).** `holb_probe.py:71-72`에서 `gap_class=="strict"`의
    실제 정의는 `pend_min > 0`(간극 내내 decode 대기)이지, 문서가
    서술해 온 "다른 스트림 forward 없음"이 **아니다** — strict의
    **7.16%**(11,114/155,141)가 실제로는 `n_other_fw>0`이다.
    항목76이 "보고 필드 이름이 값을 배반"한 사례라면, 이건 "층
    라벨 이름이 코드 정의와 다른 것을 가리킨" 자매 사례다 — 둘 다
    **이름을 코드로 검증하지 않고 의미로 읽은** 게이트 #21 계열
    실패다. 상세 `workspace/engine-port/results/kernel_mech/
    PROMOTION_DRAFT_SWITCH_2026-08-22.md` 문장6(a), `audit_step0_
    2026-08-22/VERDICT.md` 결함1.
79. ★★**(2026-08-22, 전환 비용 재분석) 거의-상쇄 잔차를 상한으로
    팔지 마라 — 잔차/최대셀 비와 독립 구현 재현 산포를 함께
    적어라.** 가법 식별 `d+2s = (SW→PART)+(SW→FULL)−(NS→PART|bs+)`가
    최대 셀(1.29 ms)의 **5.8%**뿐인 거의-상쇄 잔차일 때, 그 절반값
    (`s`)을 "상한"으로 소수 셋째자리까지 표기하면 허위 정밀도가
    된다 — 셀 값 1% 이동이 상한을 최대 15% 움직이고(독립 재구현
    3개가 0.038/0.040/0.043를 냄, ±13%), 중심추정량을 절사평균으로
    바꾸면 부호가 뒤집힌다(20개 아티팩트 중 2개가 음수). 상한을
    등재할 땐 **① 잔차/최대셀 비율, ② 독립 재구현의 산포, ③ 1차
    단위(아티팩트) 재표본 CI**를 반드시 병기하고, 유효숫자는 그
    산포가 지지하는 자릿수로 절사한다(`s ≤ 0.04`, 소수 둘째자리
    이상 표기 금지). 상세 `workspace/engine-port/results/kernel_mech/
    PROMOTION_DRAFT_SWITCH_2026-08-22.md` 문장3, `audit_promotion_
    2026-08-22/VERDICT.md` 결함5.
80. ★★**(2026-08-22, 전환 비용 재분석) 두 분리 최빈값(또는 두 분리
    앨리어스 군집)의 풀링 중앙값은 물리량이 아니다 — 혼합비가
    구조적으로 고정이면 "20/20 동부호"는 항등적이다.** §1 신규 행
    34 문장2의 풀링 "전환 경계 1.35 ms"는 겹치지 않는 두 최빈값
    (`SW→PART` 1.41 ms, `SW→FULL` 0.88 ms)의 혼합이고, 혼합비
    48.5:51.5는 **구조적으로 고정**(admission 뒤엔 반드시 merge)
    이므로 "20/20 아티팩트 부호 동일"은 반증 통과가 아니라
    **항등적 사실**이다(방법론 게이트 #6[metric cliff]과 인접).
    같은 행 문장5의 풀링 residency("8.08→13.71 ms, 1.70×") [CS-OK]도 같은
    함정 — granite [1.53,1.66×] · zamba2 [1.73,1.94×] 두 군집이
    겹치지 않는데 모델≡노드≡job 완전 앨리어스라 그 분리를 모델
    효과로도 설명하지 못한다. **결론은 항상 모드/군집별로 다시
    쓰고, 혼합비가 데이터 구조상 고정(=항등)인지 자유(=경험적)인지
    먼저 판별하라.** 상세 `workspace/engine-port/results/kernel_mech/
    PROMOTION_DRAFT_SWITCH_2026-08-22.md` 문장2·5, `audit_promotion_
    2026-08-22/VERDICT.md` 결함1·2.

81. ★★★**(2026-08-23, P0-A rev1–rev6 + S-6 rev1–rev4 규칙층
    5회 감사 각각, claims-auditor, GPU 0) 규칙을 산문으로 고정하면
    구멍이 난다 — 결정 규칙은 코드로 고정하고 세계를 전수
    열거하라.** P0-A는 평가 순서 결함이 2회 연속(rev4→rev5의 F1,
    이전 F2 계열) 재발했고, S-6는 "OFF 다리를 전수 포함한다"는
    산문 주장이 5회 연속(S6_POWER·rev1–rev4) 실패했다. 유일하게
    통한 대응은 기계화였다 — `p0a_rule_totality.py`(516,096
    세계·54 검사)와 `s6_offleg_enumerate.py`(자기검사 19/19,
    4회차 감사가 `--emit` 산출물을 독립 재실행과 **바이트 동일**로
    검증)가 그것이다. 실무 규칙: 사전등록이 "모든 경우를
    다뤘다"고 산문으로 주장하는 지점마다 그 주장을 검증하는
    열거기 스크립트를 짝지어라. 상세 `workspace/engine-port/
    results/bcg_probe/audit_p0a_prereg_{rev4,rev5}_2026-08-23/
    VERDICT.md`, `workspace/engine-port/results/slo_sched/
    audit_s6_prereg_{rev3,rev4}_2026-08-23/VERDICT.md`,
    `PROJECT_STATUS.md` "방법론 게이트" #61과 대응.

82. ★★★**(2026-08-23, 같은 두 감사에서 동시 발견, claims-auditor,
    GPU 0) 변경 이력표가 하지 않은 수리를 적을 수 있다 — 각 행에
    검증 방법을 병기하라.** 같은 세션에 **두 트랙에서 동시에**
    나온 실패다 — P0-A rev4의 이력표는 하지 않은 수리 2건을
    했다고 적었다(5회차 감사 E6: "변이 행 제거"·"M1·M2·M5 등재"가
    둘 다 사실과 다름). S-6 rev3도 같은 형태(E1)로 지적됐다.
    ★S-6 rev4는 더 나쁜 변종을 냈다 — 이번엔 거짓 "수리" 라벨이
    아니라 **차단 자체를 이력표·§9 합격기준에서 소거**했다(F1,
    직전 3회차의 E5가 두 곳 모두에서 사라짐). 실무 규칙: 개정판
    이력표의 각 행에 검증 방법(코드 검사명·`grep`)을 병기하고,
    직전 회차가 지목한 차단 개수와 이번 회차 이력표의 행 개수가
    정확히 일치하는지 별도로 대조한다. 상세 `workspace/
    engine-port/results/bcg_probe/audit_p0a_prereg_rev5_2026-08-23/
    VERDICT.md` "먼저 E6을 정정한다" 절, `workspace/engine-port/
    results/slo_sched/audit_s6_prereg_rev4_2026-08-23/VERDICT.md`
    F1, `PROJECT_STATUS.md` "방법론 게이트" #62와 대응.

83. ★★**(2026-08-23, P0-A rev1→rev2, claims-auditor, GPU 0)
    안전망을 제거하는 개정은 양쪽 끝을 모두 복원해야 한다.**
    P0-A rev1이 `TOL`(카디널리티 허용오차 밴드)을 집합 술어로
    바꾸며 **하한** 안전망만 복원했고, rev2가 같은 밴드의
    **상한**도 제거돼 있었음을 다시 지적했다(C1) — "이번 수리가
    다음 회차 최고 차단을 만든다"가 P0-A만 5회 연속. 실무 규칙:
    대칭 설계된 안전장치(상한/하한, 양방향 게이트)를 개정할 때는
    한쪽을 고친 diff에서 반대쪽도 같이 바뀌었는지 기계적으로
    대조하고, 의도적으로 한쪽만 고쳤다면 문서에 그렇게 명시한다.
    상세 `workspace/engine-port/results/bcg_probe/
    audit_p0a_prereg_2026-08-22/VERDICT.md`(1회차, B1–B7),
    `audit_p0a_prereg_rev2_2026-08-22/VERDICT.md`(2회차, C1),
    `PROJECT_STATUS.md` "방법론 게이트" #63과 대응.

84. ★★★**(2026-08-23, P0-A rev4→rev5, claims-auditor, GPU 0)
    결정량으로 승격한 입력에는 게이트·앵커·열거를 함께 붙여라.**
    rev4가 `LOST` 판별을 합집합 카디널리티에서
    `E_attrib := E ∩ S(eager_green_prefill)`(귀속)으로 교체해
    "1–2 라벨 실 탈출 영구 비가시화"(E2)를 고친 줄 알았으나,
    rev5 감사(F1)는 그 결함이 **사라진 게 아니라 새로 승격된
    입력 `S(eager_green_prefill)` 자체로 이사**했음을 확인했다 —
    이 입력엔 게이트 0·앵커 0·세계 공간 값 1개뿐이라 1라벨
    잡음이 여전히 최고가 판정을 만들었다. 실무 규칙: 판별 로직을
    "카디널리티/문턱"에서 "집합 연산"으로 재정식화할 때, 그
    연산에 새로 들어가는 모든 입력 집합이 그 자체로 게이트
    (양성 하한)·앵커(고정 기준값)·열거(세계 공간 값 ≥2)를
    갖는지 확인한다 — 결정량을 옮기는 것은 결함을 고치는 것이
    아니라 옮기는 것일 수 있다. 상세 `workspace/engine-port/
    results/bcg_probe/audit_p0a_prereg_rev5_2026-08-23/VERDICT.md`
    F1, `PROJECT_STATUS.md` "방법론 게이트" #64와 대응.

85. ★★**(2026-08-23, P0-A rev5, claims-auditor 자체 도구 실행,
    GPU 0) 검사가 load-bearing해 보이려면 세계 공간이 그 게이트를
    발화시킬 수 있어야 한다.** `p0a_rule_totality.py`가 스스로
    잡은 결함 2건 — (i) 포화 축이 서로 묶여 있어 `P5`(포화
    가드) 양쪽을 동시에 삭제해도 세계 공간에 0 변화만 생기고,
    (ii) 삭제 변이 테스트만으로는 게이트를 **약화**시키는
    모수화 변이를 못 잡는다는 것을 감사가 `±8` 값 변이로 실측해
    "ALL PASS"를 냈다. 실무 규칙: 자기검사 스위트를 짤 때 (a) 각
    게이트가 세계 공간의 어떤 부분집합을 배제하는지 계산해 크기가
    0이 아닌지 확인하고 (b) 삭제 변이뿐 아니라 문턱을 느슨/엄격
    하게 바꾸는 모수화 변이도 포함한다. 상세 `workspace/
    engine-port/results/bcg_probe/audit_p0a_prereg_rev5_2026-08-23/
    VERDICT.md` "버틴 것" 절, `PROJECT_STATUS.md` "방법론 게이트"
    #65와 대응.

86. ★★**(2026-08-23, S-6 rev1–rev4, claims-auditor, GPU 0) 포크는
    원본의 하드와이어를 상속한다 — 매 회차 새 거부 지점이 나오면
    아키텍처 신호다.** S-6는 7-arm G16 캠페인용 하네스
    (`g16_grid.sbatch`/`g16_analyze.py`)를 1-arm telemetry-OFF
    대조로 포크하려 했고, 4회차에 걸쳐 독립적인 거부 경로 7건을
    발견했다(arm 리터럴 고정 17개·`N_EXPECT_ARMS=7`+`exit 1`·
    `telem_rc==0` 하드코딩·`TELEM_RC` 정수 비교+소비처 9곳·
    `${1:?}`·`exit 3`·파일명 리터럴 자기해싱). 실무 규칙: 기존
    캠페인 하네스를 다른 arm 수·다른 축 설계로 포크할 계획이
    있으면 착수 전에 arm 개수·이름을 하드코딩한 지점을 전수
    grep하고, 그 개수가 회차마다 새로 늘면 "설계 반려"가 아니라
    "포크 대 재작성" 결정의 근거로 삼는다(대가 = 기존 하네스
    계열과의 L1 비교가능성 상실). 상세 `workspace/engine-port/
    results/slo_sched/audit_s6_prereg_{rev2,rev3,rev4}_2026-08-23/
    VERDICT.md`, `PROJECT_STATUS.md` "방법론 게이트" #66과 대응.

87. ★★★**(2026-08-23, NSL-1 rev3, claims-auditor, GPU 0) 표에
    단위를 셀에 적어라 — 행 라벨을 셀의 단위로 읽지 마라(항목
    76·78의 세 번째 재발이자 가장 비싼 형태, 판정 부호가
    뒤집혔다).** NSL-1 rev3 §1.2는 rev2 판정서의 표를 그대로
    옮겼는데, 그 표의 행 라벨 `stat="mean"/"p95"`는 **"어떤 ITL
    통계량으로 채점하는가"** 라벨일 뿐 셀 값의 **단위**가 아니었다
    (셀은 항상 goodput attainment %(pp)). rev3은 이를 **ITL
    밀리초**로 오독하고 *"cap은 TTFT 다리에만 작용한다"* 는 중심
    논증을 세웠다 — ★같은 표의 같은 행이 §1.2에서는 `ms`로,
    §3에서는 `pp`로 쓰이는 **내부 모순**이 있었는데도 발견되지
    않았다. 실측하면 결론이 **정반대**다: HI(rate 12, chat 300/50,
    d44)에서 ITL 다리 통과율(12.08%)이 TTFT 다리 통과율(30.46%)
    보다 **더 낮다**(더 세게 문다). ★"항목76"(보고 필드 이름이
    값의 부정일 수 있다, %smid R0 N1/N2)·"항목78"(분석층 라벨의
    의미를 코드와 대조하지 않고 추정하지 마라, 전환비용
    `gap_class`)에 이은 **세 번째 재발**이며, 이번엔 라벨을
    오독한 결과가 **판정의 부호를 뒤집었다**는 점에서 가장 비싼
    형태다. 실무 규칙: 다른 문서에서 표를 옮길 때는 그 표를
    만든 **원 코드**(`c4_registered_cell.py:72-76`처럼)를 대조해
    행 라벨이 통계량 선택인지 출력 단위인지 확인하고, 같은 표의
    다른 절이 같은 수치를 다른 단위로 쓰고 있지 않은지 자기
    내부 정합성부터 점검한다. 상세 `workspace/engine-port/
    results/nsl_lever/audit_nsl1_rules_rev3_2026-08-23/VERDICT.md`
    §2, `PROJECT_STATUS.md` "방법론 게이트" #67과 대응.

88. ★★**(2026-08-23, NSL-1 rev3, claims-auditor, GPU 0) "이
    손잡이가 이 운영점에서 구속하는가"를 Little 법칙 인구로 답하지
    마라 — 그 양은 손잡이가 제한하는 양이 아니고 같은 데이터에서
    손잡이 값을 초과한다. 구속성은 막힌 사건으로 재라.** NSL-1
    rev2/rev3의 유일한 생존 전제(*"HI 동시성 44.19/48 = 92% ⇒
    admission cap이 문다"*)는 Little 법칙으로 복원한 **in-system
    인구**(대기+실행)였다 — `--max-running-requests 48`은
    **running batch만** 제한하는데, 저장소 자신의 로그가 이
    구분을 증명한다: rate 10·12에서 in-system 동시성이 **63.96·
    83.06**으로 cap 48을 **크게 초과**한다. ⇒ "cap이 문다"는
    확인된 적이 없다 — 확인 경로는 존재한다
    (`scheduler.py:702-708` 배너 + `batch_is_full` 발화 계수
    `:2433-2434`·`:2472-2476`[KV 경로와 분리 계수] + telemetry).
    실무 규칙: 어떤 손잡이(cap·budget·문턱)가 이 운영점에서
    **실제로 발동해 요청을 막았는지**를 주장하려면 Little 법칙류
    간접 복원량이 아니라 **그 손잡이 자신이 발화하는 이벤트**를
    직접 세라(예: `admission이 batch_is_full로 막힌 스텝 시간비`).
    간접 복원량이 손잡이 문턱을 넘었다는 사실은 구속의 **필요
    증거조차 아니다**(다른 양이므로). 상세 `workspace/engine-port/
    results/nsl_lever/audit_nsl1_rules_rev3_2026-08-23/VERDICT.md`
    §3(H2), `PROJECT_STATUS.md` "방법론 게이트" #68과 대응.

89. ★★**(2026-08-23, NSL-1 rev3, claims-auditor, GPU 0) metric
    cliff는 TTFT 다리에만 있는 것이 아니다 — 요청-내부 ITL p95도
    자기 절벽을 가질 수 있다. 게이트 #6(CLAUDE.md)·#12(PS 내부)를
    ITL 다리에도 적용하라.** 요청-내부 token-ITL p95(최근접
    순위) 분포가 monolithic prefill(`--chunked-prefill-size -1`)
    때문에 **58–60ms에 이봉 모드**를 갖는다 — 정본 60ms 임계가
    그 모드 **바로 위**(d24: 55ms 10.2%→65ms 99.3%), chat SLO의
    50ms 임계가 그 모드 **아래 바닥**(전 arm 10–15%)에 앉는다.
    임계 하나를 골라 "다리가 문다/안 문다"를 판정하면 임계가
    모드의 어느 쪽에 있느냐에 전적으로 좌우된다(=metric cliff,
    TTFT 3s-cliff와 같은 형태). ★**PLAUSIBLE — 서빙 직접 개입으로
    분리하지 않았으므로 CONFIRMED 아님**(기전 후보: 요청당 스톨
    1회가 `n≤20`토큰 요청[24.5%]에서 "p95"를 사실상 최댓값으로
    만듦). 실무 규칙: p95/p99 등 percentile 다리를 절벽 없이
    측정했다고 주장하려면 **그 다리에도** 임계 사다리(예:
    40–100ms)를 돌려 부호가 유지되는지 확인한다 — TTFT 다리만
    사다리를 돌리고 ITL 다리는 단일 임계로 판정하면 비대칭
    검증이다. 상세 `workspace/engine-port/results/nsl_lever/
    audit_nsl1_rules_rev3_2026-08-23/VERDICT.md` §6(d),
    `PROJECT_STATUS.md` "방법론 게이트" #69와 대응.

90. ★★★**(2026-08-23, AUDIT_DEBT §6, 메인 세션 자체 반복 실패 +
    doc-steward 승격 판단, GPU 0) 변경/설계 검증 칸에는 "무엇을
    했다"만 적어라 — "무엇일 것이다"는 검증이 아니다(게이트
    #62/항목67·82의 강화형).** 같은 오류가 이번 세션 메인 작업
    안에서 **3회** 재발했다: (1) `kernel_mech` rev7 처리표(C1
    행)의 *"(발화 가능)"* — 실제로는 발화 불가(단일 스트림이라
    `G_inter ≥ 0`이 정의상 참) (2) `PREREG_P0A` rev8 헤더의
    *"신규 지적 H1–H7은 rev8이 전부 닫았다"* — H5는 안 닫혔다
    (dict가 위치 인덱스 키라 `zip`과 동일) (3) `kernel_mech` rev8
    §2.1의 *"(발화 가능)"* + *"귀속 사상이 어긋나면 카운트가
    반드시 튄다"* — 균일 오귀속 반례에서 카운트 불변·`gap_frac`
    +75% 오차. ★★**3번이 가장 나쁘다** — **1번을 수리하는 항목
    안에서** 같은 형태로 재발했다. ★세 건 모두 감사가 **30분
    안에** 반례를 만들었다(확인 비용 < 작성 비용). ★**기존 게이트
    (#62/항목67·82, "이력표 각 행에 검증 방법을 병기하라")와의
    관계**: 세 건 다 검증 칸 **자체는 있었다**(#62 요구는 형식상
    충족) — 문제는 **그 칸에 적힌 것이 검증이 아니라 예측**이었다는
    것. ⇒ 요구를 "검증 칸의 존재"에서 "그 칸 내용이 **이미 실행된
    것**"으로 강화해 별도 항목으로 등재한다. 실무 규칙: 검사를
    신설하며 "발화 가능"이라 적으려면 그 검사를 발화시킨 입력을
    **같은 커밋에** 넣어라 — 발화 witness가 없으면 "발화 가능"이
    아니라 "발화 가능성 미확인"이라 적고, 그 상태로 사전등록할
    때의 등록 결과(예: `UNFIREABLE`일 때 무엇으로 강등되는가)를
    미리 적어라. 따름: "전부 닫았다"는 항목 수를 세어 쓰지 말고
    닫힌 항목만 이름으로 열거하라(개수는 검증되지 않는다). 이
    세션에서 실제로 통한 대응 2건: P0-A H5(AST 형태 검사 → 런타임
    값 결속으로 교체, 감사의 mut_swap이 실제로 잡힘)·
    `rev7_power.py` C8(변이 테스트를 같은 커밋에 포함, 항목85와
    동형). ★**doc-steward 부수 판단**: NSL-1 rev3의 H1(단위
    오독, 항목87)도 "검증 없이 단정했다"는 점에서 이 메타-패턴의
    **네 번째 사례로 볼 수 있다** — 그러나 그 구체 기전(라벨/단위
    오해)은 항목76·78·87 계열이 더 정확히 포착하므로, H1은 **두
    계열 모두에 교차 등재**하고 어느 한쪽으로 강제 흡수하지
    않는다. 상세 `reports/AUDIT_DEBT_2026-08-23.md` §6,
    `PROJECT_STATUS.md` "방법론 게이트" #70과 대응.

    ★**추가 사례(2026-08-25, doc-steward 승격 판단)**: 게이트 #21
    ("측정 실패를 게이트 실패로 라벨링 마라")이 kernel_mech Stage 0‴
    A0의 **첫 실행(job 892554)에서 실제로 지켜진 양성 선례**를 얻었다
    — 전 축이 동일하게 깨끗한데 `nsys export`가 먼저 `.sqlite`를 만들어
    `nsys stats`가 exit 1로 죽은 sbatch 순서 버그가 있었고, 하네스는
    그 배관 실패를 실질 판정(`GREENCTX_INVISIBLE` 등)으로 바꾸지
    않고 **측정조건 라벨**(`TRACE_TRUNCATED`)만 냈다. 이 트랙이 판본
    6개(rev1–rev8)를 규칙층에서 잃은 방식이 정확히 그 반대(배관
    실패가 실질 라벨로 새는 것)였다는 점에서 대조 가치가 크다.
    상세 `workspace/engine-port/results/kernel_mech/{audit_a0_harness_
    2026-08-25/VERDICT.md, stage0ppp/RESULT_A0_892556_2026-08-25.md}`,
    `PROJECT_STATUS.md` "방법론 게이트" #21과 대응(신규 게이트 아님).

    ★**추가 사례(2026-08-25, doc-steward 승격 판단)**: 항목76·78·87
    계열("라벨/단위를 코드와 대조하지 않고 추정하지 마라")이 **다섯
    번째 재발**을 얻었다 — kernel_mech A1 설계가 telemetry 스냅샷
    개수(130)를 decode step 수로 오독했다(`decode_iterations` 실측
    Δ=**16**, 즉 1 스냅샷 ≈ 16 decode step). 하네스층 감사가 독립
    재현으로 확정. 상세 아래 항목91, `workspace/engine-port/results/
    kernel_mech/audit_a1_rules_2026-08-25/VERDICT.md`.

    ★**거울상 사례(2026-09-01, cp_baseline CP-0 rev3 규칙층 감사
    4회차, claims-auditor, GPU 0)**: 이 게이트가 요구하는 "검증
    칸은 이미 실행된 것만 적어라"의 **반대쪽**이 CP 트랙에서
    나왔다 — 판본 이력표(변경 이력 서술)가 **본문과 직접 모순**
    됐다(死因 L-l, 어느 절이 맞는지 서술만으로 판별 불가). 실무
    규칙: 이력표와 본문이 같은 사실을 다르게 서술하면 그 문서는
    **감사 접수 대상이 아니다**(수리 여부를 묻기 전에 반려) —
    근본 해법은 이력표를 검증 가능한 단일 출처(코드가 갱신하는
    카운터)로 대체하는 것이며, 아래 항목100 追記의
    `check_version_sweep.py`가 그 첫 시도다. 상세 `workspace/
    engine-port/results/cp_baseline/audit_cp0_rev3_4th_2026-08-28/
    VERDICT.md` 死因 L-l·"신규 방법론 교훈 후보" 6번,
    `PROJECT_STATUS.md` "방법론 게이트" #70 追記와 대응.

91. ★★★**(2026-08-25, kernel_mech A1, claims-auditor, GPU 0) 어댑터
    축이 다른 축에서 파생되면 그 자체가 차단이다 — 파생 관계를
    등록하고, "무엇이 비면 무엇을 말하지 못하는가"를 규칙이 아니라
    하네스가 결정하고 있지 않은지 점검하라.** A0 하네스감사가 지목한
    결함 5건이 전부 같은 형태였다: `l2_post`가 **L4에서 파생**돼
    L4가 비면(=등록된 결정적 음성) `TRACE_TRUNCATED`로 가 **"답을
    지운 뒤 그 답을 말하는 것 자체를 금지"**했다. `profile`·`ctx`·
    `l2_join`도 같은 형태(파생축이 조용히 규칙의 답을 대신 냄). 하네스
    설계 시 "이 필드는 다른 어떤 필드의 함수인가"를 규칙 문서에
    명시하고, 그 상위 필드가 비는 세계에서 파생 필드가 무엇을
    내는지 전수로 확인하라. 상세 `workspace/engine-port/results/
    kernel_mech/audit_a0_harness_2026-08-25/VERDICT.md`,
    `PROJECT_STATUS.md` "방법론 게이트" #71과 대응.

92. ★★★**(2026-08-25, kernel_mech A0/A1 계열, doc-steward 승격
    판단, GPU 0) 트랙 자신의 사전등록이 지목한 최소비용 선행
    프로브를 사지 않은 채 더 비싼 후속을 반복하지 마라 — 안 산
    선택지가 GPU보다 비쌀 수 있다.** kernel_mech의 최초 설계
    (2026-08-15)는 이미 "사전등록 전 필수"라고 적은 **15분짜리
    프로브**를 지목했으나, 그 뒤 **9일간** 사지 않은 채 rev1→rev8
    규칙층 5–8회차와 Stage 0′/0″까지 전부 규칙층 `NO-GO`를 받았다.
    저장소 자신도 이미 답의 절반을 갖고 있었다(`reports/
    PER_LAYER_TYPE_SM_RESPONSE_DESIGN_2026-08-11.md`가 file:line·
    기전·올바른 트리 grep까지 등재). ★**"이 트랙의 가장 비싼 지출은
    GPU가 아니라 그 프로브를 안 산 것"**(감사 원문). 새 트랙을 설계할
    때 "사전등록 전 필수"라고 스스로 적은 항목이 있으면, 그 항목을
    산 날짜를 사전등록 첫 줄에 강제로 채워 넣게 하라(빈 칸이면
    제출 자체를 막는 형태로). 상세 `workspace/engine-port/results/
    kernel_mech/NVTX_EVIDENCE_CORRECTION_2026-08-24.md`,
    `PROJECT_STATUS.md` "방법론 게이트" #72와 대응.

93. ★★**(2026-08-25, kernel_mech A1 Q3/K1 규칙, claims-auditor, GPU 0)
    검사 중복은 양방향으로 위험하다 — 전체 iff-분할 위의 라벨별
    검사 N개는 1개 분량의 정보만 나르고, 반대로 1개로 접으면
    메타검사가 공허해질 수 있다.** A1 자기검사가 스스로 잡았다:
    Q3 검사 6종 중 5종이 **단독구속 0**이고 mutant 커버리지에도
    불요였다 — 여섯 라벨 공간의 **전체 iff-분할**이라 하나만
    틀려도 여럿이 동시에 깨져 검사 6개가 실질 1개 분량의 정보만
    옮기고 있었다(단일 재서술 검사로 접음, 접었다는 사실을 기록).
    그러나 **접은 뒤** 남은 검사 1개가 **T19a/T19b 둘 다를
    공허하게 통과**시키는 부작용이 드러났다(비교 대상이 없어져
    메타검사가 무력화) — A0에서 공허 검사 2건을 잡았던 바로 그
    기계가 A1에서는 구조적으로 아무것도 못 잡는다. 검사를 설계할
    땐 (a) 라벨 공간이 전체 분할인지 먼저 확인하고 중복을 접되,
    (b) 접힌 결과가 여전히 **서로 다른 절편**(무엇이 실패해야
    이 검사가 실패하는가가 다른 원인)을 보는지 별도로 검증하라.
    상세 `workspace/engine-port/results/kernel_mech/
    audit_a1_rules_2026-08-25/VERDICT.md` D2, `PROJECT_STATUS.md`
    "방법론 게이트" #73과 대응.
    ★**追記(2026-08-26, NSL ③②E-B 묶음 감사 D3(c)) — 두 번째
    사례, 다른 각도.** NSL의 거울 대칭 검사(`cap_share` 0.2 vs
    0.8을 같은 규칙으로 채점하는지)를 메인 세션이 "단독구속 0"을
    근거로 직접 삭제했으나, 그 0은 **격자에 0.20·0.80이 아예
    없어서 생긴 인공물**이었다 — 삭제 후 `1.0-0.80=
    0.19999999999999996`이라는 부동소수 비대칭이 그대로 남아
    `cap_share=0.2`는 `BOTH_PATHS_MATERIAL`, `0.8`은
    `CAP_PATH_DOMINANT`로 다르게 채점된다. 항목93 원 교훈은
    "검사를 접었을 때 메타검사가 공허해질 수 있다"였고, 이번은
    "접을지 말지를 판단하는 근거(단독구속 관측)조차 격자 선택에
    의존할 수 있다"는 한 단계 더 이른 형태다. 상세 `workspace/
    engine-port/results/nsl_lever/audit_nsl_bundle_2026-08-26/
    VERDICT.md` D3(c), `PROJECT_STATUS.md` "방법론 게이트" #73
    追記와 대응.

94. ★★**(2026-08-24, kernel_mech NVTX 근거 정정, 메인 세션 직접
    확인, GPU 0) 결론이 우연히 살아있는 것과 근거가 타당한 것은
    다르다 — 여러 문서가 같은 확인되지 않은 전제를 상속하면, 결론이
    옳아도 그 이유를 다시 확인하기 전엔 "확인됐다"고 쓰지 마라.**
    kernel_mech rev5·rev6·rev7·rev8·B6·Stage 0″ **6개 문서**가
    *"`grep -rn nvtx src/` = 0건"* 을 확인 없이 상속했는데, 그 grep이
    본 트리는 **틀린 트리**(PD-mux 오버레이)였다 — 실제로 도는
    엔진에는 NVTX가 4개 파일에 있다. 그런데도 "쓸 수 있는 스텝-경계
    마커가 없다"는 최종 결론 자체는 **다른 이유로** 여전히 참이었다
    (모듈 forward hook이 cudagraph replay에서 미발화 + layerwise).
    ⇒ 결론의 생존은 근거의 타당성을 함의하지 않는다 — 게이트 #32
    (타 캠페인 보조 수치는 basis 검증)의 **grep 층 변종**: 인용하는
    쪽이 아니라 **inherit(승계)하는 쪽**의 검증 누락. 문서를 승계할
    땐 그 문서가 인용한 명령을 재실행해 같은 트리를 보는지 먼저
    확인하라. 상세 `workspace/engine-port/results/kernel_mech/
    NVTX_EVIDENCE_CORRECTION_2026-08-24.md`, `PROJECT_STATUS.md`
    "방법론 게이트" #74와 대응.

95. ★★★**(2026-08-25, kernel_mech A1, claims-auditor, GPU 0) 출처
    허위는 규칙 정본 파일 안에서 가장 위험하다 — 다음 판본이
    검증 없이 그대로 승계할 수 있기 때문이다.** A1 규칙
    (`a1_q3k1_rule.py`)이 `K1_HIGH_AT = 2.00  # rev8 registered this`
    라고 적었으나, rev8 문서·판정서 전체에 `K1`이 **0건** 등장한다
    — 존재한 적 없는 등록을 존재했다고 적은 것. 하네스감사가
    독립 재현(rev8 grep 0건)으로 확정했다. 게이트 #31/#32 계열의
    가장 직접적인 형태이고, 일반 산문 문서가 아니라 **규칙 정본
    코드 파일 안**에서 일어났다는 점이 다르다 — 산문의 출처 허위는
    다음 세션 독자가 의심할 여지가 있지만, 규칙 코드의 상수는
    "이미 감사받은 값"으로 보이므로 다음 판본이 재검증 없이
    그대로 승계할 위험이 더 크다. 상수에 판본 근거를 주석으로
    달 때는 그 판본 문서를 실제로 grep해 확인한 뒤에만 달아라.
    상세 `workspace/engine-port/results/kernel_mech/
    audit_a1_rules_2026-08-25/VERDICT.md` D5, `PROJECT_STATUS.md`
    "방법론 게이트" #75와 대응.

96. ★★**(2026-08-25, kernel_mech A1 규칙층 감사 2·3회차,
    claims-auditor, GPU 0) 인용/드리프트 검출 도구 자신이 거짓
    인증을 낼 수 있다 — 도구가 선언한 한계가 한 커밋 만에
    발화했다.** `check_line_citations.py`의 `--snapshot`이
    편집된 파일의 기준선을 조용히 덮어써 `a1_q3k1_rule.py:83`이
    `N_MIN_DECODE_STEPS`를 가리킨다고 인증했으나 실제 위치는
    `:105`였다(3회차 감사 R4가 재발 확인 — 규칙 정본 안 `:1012`·
    `:1032` 오류도 같은 경로로 인증됨). "지문 기반 드리프트
    검출"로 설계해도 재베이스 시점에 스냅샷을 다시 찍으면 그
    지문 자체가 갱신돼 드리프트가 은폐된다. 수리 = 재베이스
    거부(같은 키 재스냅샷 차단) + 고아 키 탐지, 그러나 bare
    `:NNN`·쉼표 목록 인용은 여전히 미포착(구조적으로 못 봄, NSL
    감사 B6). 게이트 #33(매니페스트 sha 일치는 런타임 바이트
    동일을 함의하지 않음)·#47(인용금지는 등재만으로 전파 안 됨)의
    도구층 사례. 상세 `workspace/engine-port/results/kernel_mech/
    audit_a1_rev2_rules_3rd_2026-08-25/VERDICT.md` R4,
    `scripts/discipline/check_line_citations.py`,
    `PROJECT_STATUS.md` "방법론 게이트" #76과 대응.

97. ★★★**(2026-08-26, NSL ③②E-B 묶음 규칙층 감사, claims-auditor,
    GPU 0) 추정량이 코드 경로의 평가 순서에 의존하면 그것은
    귀속이 아니라 순서통계량이다.**
    `managers/scheduler.py:2433-2434`의 cap 검사가 매 반복
    최상단에서 평가되고 `:2441`에서 `break`하므로 `:2476`의 KV
    검사는 **cap이 물지 않았을 때만** 도달한다 — `cap_share`는
    "cap이 얼마나 무는가"가 아니라 "어느 쪽이 먼저 검사되는가"를
    잰다. 게다가 토큰 예산 고갈의 `AddReqResult.OTHER` 출구
    (`schedule_policy.py:768`·`:791`)는 `batch_is_full`을 세우지
    않아 사이트 목록에도 잡히지 않는다. 계수(counting) 설계 전에
    제어흐름 그래프에서 **상호 배제·평가 우선순위를 먼저
    등록**하고, 추정량 이름 자체를 그 성질이 드러나게(예:
    `cap_first_share`) 지어라. 상세 `workspace/engine-port/
    results/nsl_lever/audit_nsl_bundle_2026-08-26/VERDICT.md`
    D3(a)(b), `PROJECT_STATUS.md` "방법론 게이트" #77과 대응.

98. ★★**(2026-08-26, NSL ③②E-B 묶음 규칙층 감사, claims-auditor,
    GPU 0) 계측 완전성은 사이트 목록이 아니라 기전 목록에서
    판정하라.** "이 상태 변수를 세우는 자리"(`batch_is_full`이
    참이 되는 코드 위치, ②가 열거한 5개/도달 2개)와 "이 결과를
    만드는 기전"(admission을 실제로 막는 경로 전부)은 **다른
    집합**이다. NSL의 유일한 TOOLLIMIT 술어(`SITES_INCOMPLETE` =
    "batch_is_full이 참인데 사이트 미발화")는 (i) 페이로드가
    발화만 기록하고 (ii) telemetry가 `reason=blocked`일 때만
    채워지며 (iii) `batch_is_full`이 래치라 소박한 구현이 래치
    구간 내내 참이 되는 탓에 — **관측 불가이거나 상시발화** 둘
    중 하나이고 어느 쪽인지를 하네스가 조용히 정한다. 계측
    완전성 주장은 사이트를 다 나열했다는 것으로 성립하지 않고,
    그 사이트들이 실제로 관측 가능한 기전과 1:1 대응하는지까지
    확인해야 한다. 상세 `workspace/engine-port/results/nsl_lever/
    audit_nsl_bundle_2026-08-26/VERDICT.md` D2, `PROJECT_STATUS.md`
    "방법론 게이트" #78과 대응.

99. ★★**(2026-08-26, NSL ③②E-B 묶음 규칙층 감사, claims-auditor,
    GPU 0) de-confound 처방 자체가 추정량의 자유 모수일 수
    있다(confound #10의 메타 형태).** ③이 처방한 "손잡이 순화"
    (`--max-mamba-cache-size`를 전 셀 고정)는 실제로 KV 예산을
    cap과 분리하는 데 성공했지만(E-A, `ARITHMETIC_CONFIRMED`),
    그 처방값(`M=96` 고정 vs `M=48`)을 **어느 쪽으로 고르느냐에
    따라 KV 예산이 −18,874(−5.8%) 이동하고 그 방향이 측정하려는
    현상(Phase 2 도달) 자체를 취소시키는 쪽으로 갈 수 있다**
    (NSL B2) — "순화했다"는 사실이 "그 순화가 측정 대상에
    중립적이다"를 함의하지 않는다. de-confound 처방을 등록할
    때는 그 처방의 파라미터가 estimand에 미치는 부호·크기까지
    함께 등록하라. 상세 `workspace/engine-port/results/nsl_lever/
    audit_nsl_bundle_2026-08-26/VERDICT.md` B2·⑥(C),
    `PROJECT_STATUS.md` "방법론 게이트" #79와 대응.

100. ★★★**(2026-08-25, kernel_mech A1 rev2 규칙층 감사 3회차,
     claims-auditor, GPU 0) "수리는 국소, 주장은 전역"
     (repair-local truth vs. document-global claims) — 각 수리는
     지목된 좌표에서 실재하나 그 파급을 재도출하지 않으면 다음
     회차 결함의 대부분이 직전 수리의 그림자가 된다.** 3회차
     감사가 사슬 판단표로 실증: 1회차 死因/차단이 2·3회차에서
     "이동"만 할 뿐 소멸하지 않는 계열이 다수(게이트 #21·
     미등록 축·상태 오보/거짓 금지문·출처 허위 — 그중 R4는
     2회차가 수리한 도구 자신이 인증). 부수형: ★**"세계모형이
     실험설계 성장을 못 따라간다"** — 규칙의 축 공간은 감사
     지적당 한 축씩, 부팅 매트릭스는 개정당 한 부팅씩 자라는데
     둘이 동기화되지 않는다(rev2 시점: 규칙 세계모형 3부팅 /
     등록 부팅 5개). 실무 규칙: 수리를 반영할 때는 그 수리가
     문서의 다른 절·다른 축·다른 세계에 미치는 파급을 명시적으로
     재도출하고, 상태 서술(표·헤더·금지문)을 그 커밋에서 함께
     재검증하라. ★단 이 패턴이 "무한 반복"은 아니다 — 이번 회차
     잔여는 전부 산문·표·축 등록 층이고 핵심 규칙 로직은 실행으로
     전부 검증됐다; 다음 회차가 다시 `NO-GO`라면 그건 규칙이
     아니라 문서 갱신 규율의 실패다. NSL ③②E-B 묶음의 §4.1(A1
     6가족 중 4개만 베끼고 그 회차 런킬러 3개를 누락)이 **이
     세션 안에서 이미 이 형태를 재현**했다. 상세 `workspace/
     engine-port/results/kernel_mech/
     audit_a1_rev2_rules_3rd_2026-08-25/VERDICT.md` ⑨,
     `workspace/engine-port/results/nsl_lever/
     audit_nsl_bundle_2026-08-26/VERDICT.md` B9,
     `PROJECT_STATUS.md` "방법론 게이트" #80과 대응.
     ★**追記(2026-08-28, TC1 rev2·M4R rev2 규칙층 재감사) — 이
     패턴이 두 트랙에서 각각 독립적으로 재발.** TC1 rev2 감사의
     단일 판정 질문 답이 **"국소였다"**였다 — rev1의 F1–F4 수리는
     지목 좌표에서 전부 옳았으나(반증 실패 §6 참조), F2 수리
     (`visits_argmax`)가 새 강제(F5=`CONTROLLER_DEGENERATE`)를
     만들었고, δ 재도출 누락이 F6(`INCONCLUSIVE` 사구간)을,
     계측 체제 변경 미등록이 F7(대조 3종 오염)을 낳았다. M4R
     rev2는 F1(노출-realized SM aliasing)의 처방(`R_matched`,
     SM 맞춘 대조)이 "이름만 바뀐" 형태로 재발(F1′ — `sm_match`
     가드 자체가 엔진이 강제하는 항등식이고 자유 다리는 파티션
     복원 지연 구간 그 자체)했고, 대조 4종 전부(F2′)·설계층
     도달가능성(F3′)·드레인 컷 해석(F4′, "포화"가 표본 해상도의
     구멍이었음)이 같은 형태로 새로 열렸다. ⇒ 이 항목의 실무
     규칙("수리를 반영할 때는 파급을 재도출하라")이 **2회차
     시행조차 완전히 지켜지지 않았다**는 것을 두 독립 트랙이
     동시에 보였다 — 정확한 전역 재발 횟수는 이 항목 원문
     개정 이력에서 확인할 것(본 追記는 카운트를 갱신하지 않는다).
     상세 `workspace/engine-port/results/tc1_model_attrib/
     audit_tc1_rules_rev2_2026-08-28/VERDICT.md` §0,
     `workspace/engine-port/results/m4r_confinement/
     audit_m4r_rules_rev2_2026-08-28/VERDICT.md` §3(rev1 대비
     닫힘/안 닫힘 표), `PROJECT_STATUS.md` "방법론 게이트" #80
     追記와 대응.

     ★★★★**追記(2026-09-01, cp_baseline 규칙층 감사 4연속, claims-
     auditor, GPU 0) — 정량 재확인 + 새로운 하위 형태.** CP 트랙이
     이 패턴의 **또 다른 독립 확인**을 냈다: 4회차 감사(CP-0 rev3)가
     死因 8건 중 그림자 비율을 재계산해 **"24건 중 11건(46%)이
     순수 전파 실패"**(수리는 실행됐고 그것을 인용하는 자리를
     안 쓸었을 뿐, 새 사고 불필요)라고 정량화했고, 3회차 대비
     비율이 사실상 불변(그림자 死因 비중 50%대)임을 확인했다.
     ★**새 하위 형태**: 전파 실패 중 하나(§8의 "시험 3개" 갱신
     누락)는 **유일한 중단 규칙 자체를 무력화**했다 — 전파 실패는
     산문 서식 문제가 아니라 **런킬러**(감사를 계속 통과시키지
     못하게 막는 결함)가 될 수 있다. 4회차 최종 판정: *"rev1은
     규칙이 문제였고 rev2도 규칙이 문제였고 rev3는 절반 이상이
     규율이다 — 이 이동 자체는 전진이지만, 규율 실패는 감사로
     못 고친다."* ★**대응 도구**: 이 세션이 `check_version_sweep.py`
     (S1–S8, `workspace/engine-port/results/cp_baseline/
     check_version_sweep.py`)를 신설해 회차 카운터·시험 개수·
     인용 좌표를 코드로 검사하는 시도를 시작했다(범위: cp_baseline
     산출물 한정, 저장소 전역 아님). 상세 `workspace/engine-port/
     results/cp_baseline/audit_cp0_rev3_4th_2026-08-28/VERDICT.md`
     "수리는 국소, 주장은 전역 + 4연속 NO-GO 판정" 절·"신규 방법론
     교훈 후보" 7번, `PROJECT_STATUS.md` "방법론 게이트" #80
     追記와 대응.

101. ★★**(2026-08-28, TC1 rev2·M4R rev2 규칙층 재감사 공통 요구
     + `design_reachability.py` 신설, claims-auditor + doc-steward,
     GPU 0) 도달가능성 검사가 격자 안에서만 돌면, 설계가 답을
     미리 정해 놓아도 통과한다 — 게이트 #40(결정량 자체가
     항등식일 수 있다)의 설계층 판본.** 규칙 파일의
     `T2_reachable`류는 "라벨이 등록 격자 어딘가에 나타나는가"를
     묻는 **격자 내부 성질**이라 설계층 도달불가를 원리적으로
     못 잡는다(TC1 rev1 감사 B13·M4R rev2 감사 F3′가 각각 이
     구멍을 독립 지적). 반대 질문 — **등록된 설계와 이미 측정된
     데이터가 실제로 낼 수 있는 실질 라벨은 무엇인가**(모든
     제약에 출처 문자열 강제, 출처 없는 제약은 거부) — 을 던지는
     메타검사를 두 트랙에 돌린 결과: **M4R rev2** = 실질 라벨
     3종(`RESIDUAL_{PRESENT,ABSENT,INCONCLUSIVE}`) 중
     **`RESIDUAL_INCONCLUSIVE` 하나만** 도달 가능
     (`SINGLE_LABEL_FORCED`, 7/7 셀의 블록 클러스터 t-CI가 1을
     포함). **TC1 rev2 시나리오 A**(argmax=d44, 정본 §1-7·§1-33이
     두 번 지지하는 좌표) = **낼 수 있는 실질 라벨 0개**
     (`NOTHING_PURCHASABLE`) — 캠페인 50 job 전체의 정보량이
     Stage 1 argmax 추첨 하나(d34↔d44 격차 1.5% = 등록 문턱
     δ의 절반)에 걸려 있었다. 두 사례 모두에서 결정량 자체도
     이미 항등식이었지만(TC1의 `visits_argmax`, M4R의
     `sm_match`는 둘 다 엔진 코드가 강제하는 진짜 항등식), 이
     항목이 지적하는 것은 그와 **독립인 상위 층의 문제**다 —
     설령 결정량이 매 세계에서 데이터에 반응하더라도, 등록된
     설계+실제 데이터가 만드는 부분집합에 실질 라벨이 0개나
     1개뿐이면 그 결정 자체가 항등식이 된다. 실무 규칙:
     사전등록 산출물로 `reachability_spec.json`을 요구하고,
     `NOTHING_PURCHASABLE` 또는 `SINGLE_LABEL_FORCED`이면
     **제출 금지**로 못 박아라(이 세션에 `presubmit.py` 제출
     게이트로 집행 완료). 상세 `workspace/engine-port/results/
     REACHABILITY_FINDING_2026-08-28.md`, `workspace/engine-port/
     results/{tc1_model_attrib/reach_verdict_A.json,
     m4r_confinement/reachability_verdict.json}`,
     `PROJECT_STATUS.md` "방법론 게이트" #81과 대응.

102. ★**(2026-08-28, TC1 rev1 규칙층 감사 §3, claims-auditor,
     GPU 0) 번호 참조 체계가 넷인데 사전등록이 둘로만 세면,
     "정정문" 자체도 오인용을 재생산한다.** 이 저장소는 번호
     체계가 넷이다 — `CLAUDE.md` "방법론 게이트"(#1–8) ·
     `PROJECT_STATUS.md` "방법론 게이트"(#1–80대) · 이 문서
     §3 교훈 항목(#1–100대) · 메모리 topic
     `deconfound-measurement-lessons` 항목(#1–80대). TC1 rev1
     사전등록 §0은 이를 둘로만 셌고, `results/kernel_mech/
     stage0ppp/stage0ppp_a0_rule.py:2`의 `(gate #66)`이
     rules-as-code 규율을 잘못 가리킨다는 지적(사실관계는
     정확 — 게이트 #66은 "포크는 원본의 하드와이어를 상속한다"
     이지 rules-as-code가 아니다)을 하면서 **그 자신의 정정문
     안에서** "CONSENSUS §3 교훈 항목66"이라고 다시 썼다 —
     정답은 **항목81**(대응 게이트는 `PROJECT_STATUS.md` 게이트
     #61)이다. 즉 오인용을 지적하는 문장이 같은 문서·같은
     단락 안에서 새 오인용을 만들었다(게이트 #67/#70 — "검증
     칸에는 이미 실행된 검증만 적어라"의 재발이기도 하다). 같은
     저장소에서 같은 파일이 동일 번호(`#4`)를 체계 A(`CLAUDE.md`
     집계 단위 게이트)와 체계 B(`PROJECT_STATUS.md` goodput
     정의 게이트) 양쪽 의미로 섞어 쓴 사례도 확인됐다
     (`p1_gates/gate2/PREREG_GATE2S_2026-08-09.md`). 실무 규칙:
     번호를 인용할 때는 **항상 체계 이름을 병기**하라
     (`CLAUDE.md 게이트 #N` / `PS게이트 #N` / `CONSENSUS §3
     항목N` / `메모리항목 N`) — 다른 문서가 "정정했다"고 적은
     서술 자체를 검증 없이 승계하지 마라. 상세 `workspace/
     engine-port/results/tc1_model_attrib/
     audit_tc1_rules_2026-08-27/VERDICT.md` §3,
     `PROJECT_STATUS.md` "방법론 게이트" #82와 대응.

103. ★★★**(2026-08-28 2차, doc-steward, `deprecated_v2/README.md`
     비준 + TC1 rev3 규칙층 감사(F8–F12)에서 도출, GPU 0) 엔진이
     강제하는 상호배타 지원영역은 설계 선택으로 못 넘는 교락이다.**
     TC1이 모델 계열을 Zamba2-2.7B(ctx 4096, 긴 프롬프트 원천
     불가)에서 Nemotron-Nano-9B-v2(ctx 131072)로 바꾸는 과정에서,
     Nemotron-H 계열은 `--attention-backend triton`에서 부팅
     자체를 거부하고(`server_args.py:1959` 하드 assert —
     "first layer might not be an attention layer") Zamba2는
     `flashinfer`에서 스케줄러가 죽는다(2/2 재현, `illegal memory
     access`, job 896776)는 사실이 실측됐다. 이는 연구자가 실험
     설계에서 두 손잡이를 하나로 묶은 **선택된 confound**(예: 항목5의
     `--max-running-requests`가 admission과 mamba pool 크기를 함께
     움직이는 경우)와 질적으로 다르다 — 여기서는 **엔진의 지원
     행렬 자체가 (모델계열×백엔드) 곱공간에서 서로소**라서, "모델을
     고정하고 백엔드만 바꾼 셀"이 **어떤 사전등록으로도 존재할 수
     없다**. 확인 결과 이 현상을 "게이트 #10(변수 동시 변경)"의
     변종으로 부르려는 시도가 있었으나, `PROJECT_STATUS.md` 게이트
     #10의 실제 정본 텍스트는 **"여집합 클래스에 음성대조를
     걸어라"**(2026-08-03, 위 항목10 대응)이지 "동시 변경 금지"가
     아니다 — 그 오인용은 이 저장소 여러 사전등록·진단 문서에 이미
     산발적으로 있었다(예: `workspace/engine-port/results/slo_sched/
     CEILING_CENSORING_DIAG_2026-08-05.md:564`,
     `workspace/engine-port/results/bsweep_regime/
     PREREG_E1_REV3_2026-08-15.md:175`,
     `PROJECT_STATUS.md` "다음 실험 gate" #9 절 원문 — 수정은 이번
     비준 범위 밖, 발견만 기록). ⇒ 이 교훈은 게이트 #10의 변종이
     아니라 **별개**로 등재하며, 실무 규칙: 모델×백엔드처럼 엔진이
     검증하는 조합 축을 둘 이상 다루는 설계는 격자를 그리기 전에
     **각 축의 실제 지원 조합을 부팅 스모크로 전수 확인**하고,
     서로소로 드러나면 그 축 비교를 "고정으로 우회"하려 하지 말고
     **비교 불가능함 자체를 스코프 배너로 등재**하라
     (`deprecated_v2/README.md` §1–§2가 이 규칙의 첫 적용). 대응
     `PROJECT_STATUS.md` "방법론 게이트" #83(신설), 메모리 topic
     `deconfound-measurement-lessons.md` 항목88(신설, 넷째 체계).
     ★追記(2026-09-11(2), Q-B′ 감사 G-θ 사례): 엔진 강제 합
     108(`prefill_sm+decode_sm=108`) 아래서 만든 표준화 반사실
     (Q-B′의 `M[D,D′]`)은 이 기판의 어느 실제 할당에도 대응하지
     않는다 — 기술 분해 성분을 채널별 인과 효과로 읽으면 이
     항목이 막은 분리를 표준화로 우회하는 것이다(QB-11). 대응
     `PROJECT_STATUS.md` 게이트#83 追記. 상세
     `workspace/engine-port/results/longctx_conflict/
     audit_qb_rules_2026-09-11/VERDICT.md` §5.2(QB-11).
     ★追記(2026-09-13(2), doc-steward, 세 번째 사용자 결정 —
     attention 백엔드 전환에서 재확인): 같은 백엔드 강제
     상호배타가 **Nano-9B-v2-Base에서도 재현**됐다 — CPU-only
     `ServerArgs` 구성으로 `--attention-backend triton`이
     `AssertionError: NemotronHForCausalLM does not support
     triton attention backend`(`server_args.py:1959`)를 낸다.
     사용자가 flashinfer로 전환했고, 그 결과 X1(`triton_
     attention_num_kv_splits` 노브)·907100·907456의 결론은
     **(Zamba2-2.7B, triton) 조합 한정**으로 동결되며 새
     (Nano-9B-v2-Base, flashinfer) 조합은 correctness 게이트를
     새로 쌓아야 한다(스코프 튜플 자체가 모델·백엔드·ctx 전부
     달라짐). `r2_correctness.sbatch`·`engine_bench_runner.sh`
     (커밋 `87213a9`)에 백엔드 노브가 생겼으나 기본값은 `triton`
     불변(Zamba2 재현 보존). 대응 `PROJECT_STATUS.md` 최상단
     배너(2026-09-13(2)) "A" 절.

104. ★★★**(2026-09-01, cp_baseline CP-0 rev3 규칙층 감사 4회차,
     claims-auditor, GPU 0) 자기검사의 기준선을 검사 대상 자신에서
     계산하면 외부 의미 반전을 원리적으로 못 잡는다 — 등록 오라클이
     필요하다.** `cp0_selftest.py`의 변이 검사가 `base`를 변이체
     자신에서 계산해 *"서로 다른 4값이 4셀에 놓이면 항등 아닌
     순열은 정의상 라벨을 바꾼다"*는 **항등식**만 확인했다(등록
     변이 X1–X3 전부 "DETECTED"로 생존했으나 외부 의미 반전은
     0건 검출). 메인 세션이 `cp0_expected_labels.json`(사람이 읽는
     world→label 정답표, 검사 대상 코드와 독립)을 별도 파일로
     신설해 대응했다. 게이트 #45(감사용 검사 자신의 항등식)·#9
     계열의 재발이지만 "기준선을 어디서 계산했는가"라는 새 축을
     지목한다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #84(신설).
     상세 `workspace/engine-port/results/cp_baseline/
     audit_cp0_rev3_4th_2026-08-28/VERDICT.md` "신규 방법론 교훈
     후보" 1번.

105. ★★★**(2026-09-01, 상동) 문턱을 이식 가능한 비율로 바꿔도 그
     문턱을 재는 격자가 절대 단위면 이식 불가성은 격자로 옮겨간
     것뿐이다.** CP-0 rev1이 `SATURATED_AT_FLOOR` 임계를 절대
     req/s에서 비율(도달률)로 바꿨으나, 그 비율을 측정하는 격자
     `{2,4,8} req/s`는 여전히 절대 단위이고 워크로드마다 다르다
     (capscan 2096 tok/req vs ShareGPT 578 tok/req = 3.6배 차이).
     추가로 임계를 **유도한 데이터를 검증 벡터로 재사용**해 반증
     불가능하게 만든 사례가 병존(0.72·0.795 두 후보 모두 자기
     유도 데이터 위에서 생존)했다. 실무 규칙: de-confound 처방
     (절대→비율)이 결함을 닫았는지 이동시켰는지를 그 처방이 딛고
     선 다음 층(여기선 격자)까지 추적하고, 임계 유도 데이터를
     검증 데이터로 재사용하지 마라. 대응 `PROJECT_STATUS.md`
     "방법론 게이트" #85(신설). 상세 `workspace/engine-port/
     results/cp_baseline/audit_cp0_rev3_4th_2026-08-28/VERDICT.md`
     "신규 방법론 교훈 후보" 2·4번.

106. ★★★**(2026-09-01, 상동) 연속 축 위에 문턱을 등록하기 전에 그
     통계량의 무처치(no-load) 분산을 먼저 재고, 유도한 판정 밴드가
     그 분산보다 넓은지 산술로 보여라.** CP-0 rate 축의 무부하
     attainment seed-SD가 **0.108**인데 knee 유도 밴드 폭은
     **0.09**로 그 SD보다 좁았다. ★같은 논리가 이 세션의 G1
     프로브에서 **독립 재확인**됐다 — `band_vs_sd`(plateau 판정)를
     채우려 하니 fused_default(6→8 증가 0.610 ≫ achieved SD 0.19)
     와 cp512(0.336 < achieved SD 0.435)가 반대 부호로 갈려 그
     축을 미등록 상태로 남겼다. 실무 규칙: 연속 축 문턱 사전등록
     시 §0에 "무처치 SD" 산출물을 요구하고, 유도 밴드가 그 SD의
     배수인지(예: >2×) 명시 임계로 등록하라. 대응
     `PROJECT_STATUS.md` "방법론 게이트" #86(신설). 상세
     `workspace/engine-port/results/cp_baseline/{audit_cp0_rev3_
     4th_2026-08-28/VERDICT.md "신규 방법론 교훈 후보" 3번,
     RESULT_G1_900067_2026-09-01.md §B}`.

107. ★★**(2026-09-01, 상동) 상수를 검사 표면 밖 모듈로 옮기는 것은
     수리가 아니라 은폐일 수 있다.** `FLOAT_TOL`·`PROBE_RATES`가
     규칙 모듈(`cp0_arm_rule.py`)에는 상수 분류 검사를 통과하도록
     등록됐으나, 술어 모듈(`cp0_predicates.py`)로 옮겨진 뒤에는
     그 검사가 따라가지 않아 사실상 검사 표면 밖으로 나갔다(死因
     L-d). 게이트 #75(규칙 정본 파일 안 출처 허위가 가장 위험)의
     거울상 — 여기선 허위 주석이 아니라 **검사 커버리지가 모듈
     경계에서 끊긴 것**이 문제였다. 실무 규칙: 상수를 새 모듈로
     옮길 때 그 상수를 검사하는 도구도 같은 커밋에서 그 모듈을
     훑도록 갱신하라. 대응 `PROJECT_STATUS.md` "방법론 게이트"
     #87(신설). 상세 `workspace/engine-port/results/cp_baseline/
     audit_cp0_rev3_4th_2026-08-28/VERDICT.md` 死因 L-d·"신규
     방법론 교훈 후보" 5번.

108. ★★★★**(2026-09-03, cp_baseline CP-2 rev2 규칙층 감사 6회차,
     claims-auditor, GPU 0) 삭제는 조건 등록이 아니라서 grep에
     안 잡힌다.** rev1의 死因 8건(H1–H8) 중 절반가량이 rev2에서
     "조건을 새로 등록"해서가 아니라 **조건을 삭제**해서 사라졌다
     — 정본 스코어러·duration 합산·paired bootstrap·`N_BOOTS`·
     동반 공표 의무가 rev2 본문에 0회 등장(직접 grep 확인, 死因
     F4), estimand(H8)는 논증 없이 그냥 삭제. 인용 검사·변이
     검사 둘 다 "등록된 것이 맞는가"만 보고 "이전에 있던 것이
     없어졌는가"는 보지 않는다 — 없는 대상은 grep할 수 없다.
     실무 규칙: 판본 간 수리 감사는 이전 판본이 등록한 조항의
     전체 목록을 만들고 각각이 새 판본에 **개수로** 존재하는지
     세라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #88(신설).
     상세 `workspace/engine-port/results/cp_baseline/
     audit_cp2r2_rules_6th_2026-09-03/VERDICT.md` 死因 F4.

109. ★★★**(2026-09-01, cp_baseline CP-2 rev1 규칙층 감사 5회차,
     claims-auditor 자기 신고, GPU 0) 등록된 규율 도구가
     read-only라고 이름 붙었어도 실행 전 검증하지 않으면 타
     트랙 상태를 조용히 바꿀 수 있다.** 5회차 감사가 등록된
     재현 절차의 마지막 줄(`presubmit.py`)을 실행한 결과 그
     도구가 `m4r_confinement/reachability_verdict.json`·
     `tc1_model_attrib/reach_verdict_rev3_A.json` 두 타 트랙
     추적 파일을 재작성했다(즉시 `git checkout --`으로 원상복구).
     같은 부작용이 다른 동시 세션의 미커밋 작업을 실제로
     소실시켰고(재생성해 복구), 6회차는 이 도구를 아예 돌리지
     않고 `design_reachability.py`만 스크래치 경로로 격리해
     대응했다. 실무 규칙: "read-only" 문서화만으로 신뢰하지
     말고 실행 전 `git status` 감시 또는 스크래치 격리를 강제하라.
     대응 `PROJECT_STATUS.md` "방법론 게이트" #89(신설). 상세
     `workspace/engine-port/results/cp_baseline/
     audit_cp2_rules_5th_2026-09-01/VERDICT.md` "감사자 자기
     신고"·死因 L16.

110. ★★★**(2026-09-07, cp_baseline 층-근거 제안 rev1 규칙층
     감사, claims-auditor, GPU 0) 금지문 목록 자신이 거짓 진술을
     담을 수 있다.** 오독을 막으려 쓴 제안 §7 금지문 #2
     (*"바뀌는 것은 어느 바닥을 비교하느냐뿐"*)가 감사 死因
     U3(등록 예측이 q=0.99에서 False→True로 뒤집힘, 게이트 #8
     정면 위반)로 직접 반증됐다(死因 U4) — 금지문은 산문이라
     인용 검사·변이 검사 어느 도구도 못 잡는다. 게이트 #75
     (항목95, "출처 허위는 규칙 정본 파일 안에서 가장 위험")의
     **금지문 판본** — 코드 상수가 아니라 산문 금지문이 같은
     위험을 갖는다. 실무 규칙: 금지문을 등재하기 전에 그것이
     참임을 보이는 반례 탐색을 최소 1회 직접 수행하고 병기하라.
     대응 `PROJECT_STATUS.md` "방법론 게이트" #90(신설). 상세
     `workspace/engine-port/results/cp_baseline/
     audit_stratum_ground_2026-09-07/VERDICT.md` 死因 U3·U4.

111. ★★★**(2026-09-07, 상동) 모집단 선별이 답을 정할 수 있다 —
     분위수는 모집단을 명명해야 뜻을 갖는다.** 死因 U2. AF-1
     풀(`ShareGPT_long2048_cap8192`, n=1,968)은 코퍼스(92,886행)
     상위 **2.12%**라 등록된 네 층 전부가 코퍼스 p98 위였다 —
     1차 출처가 지시하는 "당신의 P99"(코퍼스 p99)로 재계산하면
     `anchor=multiple`로 갈린다(`unique`는 AF-1 풀의 p99에서만
     나온다). 사전등록의 사슬 논증 자체는 참이었지만 그 사슬이
     발화하는지는 풀 선택이 정했다. 항목101(=`PROJECT_STATUS.md`
     게이트 #81, "도달가능성 검사가 격자 안에서만 돌면 설계가
     답을 미리 정해도 통과한다")의 **모집단 판본** — 거기서는
     설계 격자가, 여기서는 데이터 풀 선택이 답을 미리 정했다.
     실무 규칙: 분위수 문턱 등록 시 그 분위수를 재는 모집단을
     별도 산출물로 정의하고 상위 스코프(코퍼스/실 트래픽)
     대표성을 논증하라. 대응 `PROJECT_STATUS.md` "방법론 게이트"
     #91(신설). 상세 `workspace/engine-port/results/cp_baseline/
     WORKLOAD_REVIEW_2026-09-07.md` §A.4,
     `FOLLOWUP_STRATUM_2026-09-07.md` §가.3.

112. ★★**(2026-09-07, 상동) 외부 앵커를 쓰는 트랙은 1차 출처
     스냅샷을 남겨야 한다.** `serving_slo_survey.md`가 URL만
     남기고 저장본·스냅샷을 안 남겨 이 세션이 같은 URL을 다른
     질문으로 두 번 재조회했다 — 재조회가 서베이 §2 인용보다
     많이 찾아냈고(*"P99 prompt length"* 직접 지시 2건), 같은
     과정에서 서베이 §2의 DistServe SLO-scale 귀속 오인용도
     드러났다(무경쟁 배수 아님, Table 1 절대값의 선형 배수 —
     무경쟁 배수는 Splitwise/Mooncake/LoongServe). 실무 규칙:
     외부 문헌 인용 시 조회일·저장본/스냅샷 해시·축자 인용을
     함께 등재하라. 대응 `PROJECT_STATUS.md` "방법론 게이트"
     #92(신설). 상세 `workspace/engine-port/results/cp_baseline/
     FOLLOWUP_STRATUM_2026-09-07.md` §가.4, `reports/
     serving_slo_survey.md` 정정 배너(2026-09-07).

113. ★★★**(2026-09-08, cp_baseline/D1 트랙 규칙층 감사 3회차[rev3,
     트랙 10회차], claims-auditor + 메인 세션 독립 재현, GPU 0)
     다중비교 보정은 보정 강도를 정하는 양 `m`을 함께 등록해야
     완결된다.** 死因 W2. rev3이 Bonferroni 보정을 등록했으나
     격자를 구성하는 `m`(사다리·쌍·tolerance가 합성하는 비교
     수)은 등록되지 않은 실현량이다 — 실측 `t_crit(df=5)`: m=4일
     때 **3.810**, m=40일 때 **6.541**, m=142일 때 **8.592**.
     ⇒ **격자를 좁힐수록 보정이 약해지고 검정력이 오른다**(m=4의
     MDE 12.29% vs m=142의 27.71%) — 보정을 도입하는 설계자가
     격자 크기를 스스로 정할 수 있으면 α가 명목상 고정돼 있어도
     실제 검정력이 설계자의 선택에 매달린다. 실무 규칙: 다중비교
     보정을 등록할 때는 (i) `m`을 만드는 fold를 코드로 고정하고
     (ii) 미보정값을 판정에 쓰면 반드시 실패하는 변이를 붙이고
     (iii) 역인센티브 문장을 명문으로 등재하라. 대응
     `PROJECT_STATUS.md` "방법론 게이트" #93(신설). 상세
     `workspace/engine-port/results/cp_baseline/
     audit_d1_rules_3rd_2026-09-08/VERDICT.md` 死因 W1·W2.

114. ★★★**(2026-09-08, 상동) 기각과 동등성은 반대 방향의
     보수성을 요구한다 — 한 임계값이 둘을 다 정하면 한쪽은
     반드시 틀린다.** 死因 W3. rev3이 유의성 기각(부호 호출)과
     동등성 선언(`band_binding='precise'`)에 같은 보정 임계값을
     썼다 — 보정 임계값(m=40, t=6.5414)에서 `precise`는
     `SD/max(G) < 1.123%`를 요구하는데 미보정 임계값에서는
     `2.858%`였다. 보정 기준으로 동등성에 도달하는 데 필요한 n은
     SD 1.99/6.13/7.9/15%에서 각각 **10/50/78/267**(사전등록
     §3.6이 등록한 미보정 n은 5/17/28/99) — 격자를 넓혀 검정력을
     낮출수록 동등성 종료 라벨이 오히려 더 멀어진다. 기각은 큰
     마진에서, 동등성은 좁은 마진에서 보수적이어야 안전한데,
     같은 `t_crit`으로 둘을 동시에 정하면 한쪽의 보수성이 다른
     쪽에서 반대 부호로 작동한다. 실무 규칙: 기각 임계값과 동등성
     임계값은 별도로 등록하고, 하나의 보정을 둘 모두에 적용하는
     설계라면 그 결정 자체를 논증으로 명문 등재하라. 대응
     `PROJECT_STATUS.md` "방법론 게이트" #94(신설). 상세
     `workspace/engine-port/results/cp_baseline/
     audit_d1_rules_3rd_2026-09-08/VERDICT.md` 死因 W3.

115. ★★★★**(2026-09-08, 상동, ★메인 세션 자신의 위반이 실측
     사례) 두 설명이 관측 동치인데 한쪽을 기각하려면 변수 하나만
     바꿔야 한다 — confound #10의 진단 판본.** 死因 W5.
     2026-09-07에 메인 세션이 "감사의 `len >= cps` 진단은
     틀렸다(79.73%)"라고 보고한 것 자체가 틀렸다 — cps 2048에서
     `(정본 규약 add_special_tokens=False, >=)`와 `(기본 규약
     add_special_tokens=True, >)`가 둘 다 **79.6748%**로 관측
     동치다. 메인 세션은 `>=`를 기본 규약에서 재서(79.73%)
     "부등호가 원인"이라 결론지었는데, 이는 토큰화 규약과 부등호
     두 변수를 동시에 바꾼 뒤 한쪽만 기각한 것이다 — 참원인은
     토큰화 규약(special token 1개)이었다. 거짓 진술이
     `d1_predicates.py` 주석(게이트 #80이 "출처 허위는 규칙 정본
     파일 안에서 가장 위험하다"고 지목한 바로 그 자리)에 하루
     있었고 2026-09-08 철회·교체(등록 상수 5개는 불변, 원인
     진술만 철회). 실무 규칙: 두 후보 설명이 같은 관측값을 내는
     지점을 찾았다면, 그중 하나를 기각하는 재측정은 정확히 한
     변수만 바꾼 대조로 설계하라. 대응 `PROJECT_STATUS.md`
     "방법론 게이트" #95(신설). 상세 `workspace/engine-port/
     results/cp_baseline/audit_d1_rules_3rd_2026-09-08/VERDICT.md`
     §9 死因 W5, `RESULT_D1_A1A2_2026-09-07.md` 정정 배너.

     ★**추기(2026-09-11, G-6, `r2_correctness` 트랙, claims-auditor
     결과 감사 §2.5, GPU 0 — confound #10 새 사례)**: 두 설명이
     관측 동치인 경우의 변종 — 검증 표적이 설정의 기본 동작과
     같으면, 그 설정에서의 실현 검사는 두 가설(정책 경로가 실제로
     액추에이션했다 vs 아무것도 안 해도 같은 값이 나왔다)을
     구별하지 못한다. `pdmux_r2.yml`의 문턱이 전부 0이라 네이티브
     선택기도 overlap 시 idx 4(=D44)를 고르므로, D44에서는 B8/O3의
     idx 4 검사가 "FixedPolicy가 액추에이션했다"와 "네이티브
     선택기가 같은 분할을 골랐다"를 구별하지 못한다 — 변별 증거는
     `split_transition`(reason=fixed) 이벤트뿐이고, 변별력이
     실제로 있는 것은 기본값이 아닌 D16/24/34에서뿐이다. 실무
     규칙: 실현 검사를 설계할 때 기본 동작이 이미 같은 결과를
     주는지 먼저 확인하고, 변별력이 필요하면 기본값이 아닌
     표적도 함께 돌려라. 대응 `PROJECT_STATUS.md` "방법론 게이트"
     #95(追記).

116. ★★★**(2026-09-08, 상동) 판별식을 자기 저작 픽스처로
     대체하면 양성대조가 된다 — 원 대상 문서가 디스크에 있으면
     반드시 그것에 돌려라.** 死因 L8(반증 아님, 대체 부당 판정).
     rev2 감사가 문서↔코드 대조 판별식(`D`-계열)을 검증할 때
     자체 제작한 합성 픽스처에 적용해 통과 여부를 판정했는데, 그
     판별식이 검사하려던 원 대상 문서(rev1 사전등록)는 이미
     저장소·git에 존재하고 규칙층 자기검사가 이미 로드하고
     있었다. 3회차 감사가 판별식을 rev1 실제 문서에 직접 적용
     하자 요구 기준(5개 중 4개 이상)을 충족하는 **4/5**가
     나왔다(2회차는 자기 저작 픽스처로 2/5를 내고 "요구 미달"로
     판정했었다) — 원 데이터로 재실행했을 뿐인데 판정이
     뒤집혔다. 실무 규칙: 코드↔문서 대조 판별식을 검증할 때,
     검사 대상이 되는 실제 문서가 저장소에 존재한다면 합성
     픽스처가 아니라 그 문서에 직접 적용해 판별식의 유효성을
     확인하라 — 합성 픽스처는 판별식이 "무언가에는" 반응한다는
     것만 보이지, "찾아야 할 것을 찾는다"는 것을 보이지 않는다.
     대응 `PROJECT_STATUS.md` "방법론 게이트" #96(신설). 상세
     `workspace/engine-port/results/cp_baseline/
     audit_d1_rules_3rd_2026-09-08/VERDICT.md` §2 L8·§4.

117. ★★★★**(2026-09-08, 상동, 게이트 #14/항목18[=§3 항목27,
     ★오인용 정정 2026-09-10 — 상세 §3 항목27 追記]의 네 번째 발화)
     게이트가 정본에 등재돼도 도구가 반대로 안내하면 재발한다 —
     규율은 도구에 심어야 전파된다.** 게이트 #14(2026-08-06)가
     이미 등재한 판정을 D1 rev2(2026-09-07)가 새 트랙에서 처음부터
     다시 위반했다(死因 V2는 신규 발견이 아니라 게이트 #14의
     재현). ★기전: `benchmarks/pdmux_eval/analyze.py`(게이트 #14가
     지목한 바로 그 파일)가 여전히 t-CI 함수가 없고, docstring이
     percentile bootstrap을 권장하며, CLI가 n 가드 없이 호출한다
     — 게이트는 문서에 있고 도구는 정반대를 말하며, 새 트랙이
     참조하는 것은 도구다. 이번이 이 진단의 **네 번째 발화**(1–2:
     게이트 #14 이전 두 트랙이 각자 로컬로 t-CI 우회 / 3: P1
     판정서가 percentile을 계속 씀 → 게이트 #14 등재 / 4: 이번,
     정본이 바뀌었는데도 도구가 안 바뀌어서 재발). 도구는 이번에도
     고치지 않았다(여러 트랙 공유, 파급이 트랙 밖 — 사용자 승인
     필요). 실무 규칙: 게이트를 정본 문서에 등재하는 것과 별개로,
     그 게이트가 지목한 라이브러리 함수 자체에 준수 함수 추가·
     위반 함수 docstring 인용·위반 호출 n 가드 거부/경고를 심어야
     전파가 보장된다 — 문서 등재만으로는 다음 트랙이 또 같은
     함정을 판다. 대응 `PROJECT_STATUS.md` "방법론 게이트"
     #97(신설). 상세 `workspace/engine-port/results/cp_baseline/
     FINDING_GATE14_TOOLING_2026-09-08.md`, `reports/
     AUDIT_DEBT_2026-08-23.md` §10.

118. ★★★★**(2026-09-08, 2차 세션, 게이트 #14 도구 수리 설계서
     규칙층 감사, claims-auditor + 메인 세션 독립 재현, GPU 0)
     판정 경로의 하한 부재는 추정량 교체로 드러나지 않는다 —
     그리고 그 부재를 고치려는 변이를 같은 수리가 낸 테스트
     자신이 죽일 수 있다.** 死因 F1. `analyze.py`에 t-CI를
     도입해 추정량을 부트스트랩→t로 옮겼으나 판정 경로
     (`headline_improvement`)에는 여전히 n 하한이 없다(주석은
     "gate #3 still requires n>=4"라 적고 집행은 0건). 실측:
     수리 후에도 **n=2에서 `headline_improvement=True`**, 게이트
     #3 하한을 *추가*하는 변이(`pairs>=4`)를 이 수리가 함께 낸
     새 테스트(n=3 페어로 `headline_improvement is True` 단언)가
     **직접 킬**한다 — 회귀 스위트가 "수리"가 아니라 "구현의
     현재 상태"를 지킨다(게이트 #9의 교과서적 재발). 실무 규칙:
     추정량을 게이트가 요구하는 방향으로 바꿨다고 그 게이트의
     문턱까지 집행된 것은 아니다 — 판정 경로에 하한이 실제로
     걸리는지는 **강화 방향 변이**로 확인하고, 회귀 스위트가 그
     변이를 죽인다면 스위트가 오래된 스냅샷을 지키고 있다는
     신호다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #98(신설).
     상세 `workspace/engine-port/results/tooling_gate14/
     audit_design_2026-09-08/VERDICT.md` 死因 F1.

119. ★★★**(2026-09-08, 2차 세션, 상동) 감사 지적 자체가 과장일
     수 있고, 그 과장이 정정문으로 그대로 전파될 수 있다.** 규칙층
     감사(차단 B5)가 설계서 docstring의 *"there is no SciPy in
     the serving venv"*를 "사실 거짓"이라 판정했고, 메인 세션은
     검증 없이 그 라벨을 설계서 배너에 옮겨 적었다. 재확인 결과
     **venv 자체의 site-packages에는 정말 scipy가 없다** — 보이는
     이유는 `pyvenv.cfg`의 `include-system-site-packages=true`로
     사용자 홈(`~/.local`)의 설치가 노출되기 때문이다. 문장은
     문자 그대로 **참**이고 거짓인 것은 함의뿐이었다 — 감사의
     판정 자체가 과장이었다. 처방(stdlib 전용 유지)은 오히려
     근거가 강해졌다. 부수: 같은 전제가 **7개 파일 10개 지점**
     (`analyze.py`·`d1_predicates.py`·`e1a_analyze.py`·
     `g2det_analyze.py`·`g2ctrl_analyze.py`·`design_g13_stats.py`
     [3곳]·`verify_g2_tau40_lib.py`)에 상속돼 있으며 전부 미수리
     (트랙 밖 승인 필요). 실무 규칙: 적대 감사의 지적도 사실
     확인을 면제하지 않는다 — 부정 존재 진술은 검색 범위(venv
     자체 vs `sys.path` 전체)를 먼저 명시해야 참/거짓이 정의된다.
     대응 `PROJECT_STATUS.md` "방법론 게이트" #99(신설). 상세
     `workspace/engine-port/results/tooling_gate14/
     CORRECTIONS_2026-09-08.md` C3.

120. ★★★**(2026-09-08, 2차 세션, `longctx_conflict` 트랙, 메인
     세션 자기 발견 + GPU-0 재측정) 구간 부과 규칙이 순간 상태를
     지속 상태로 바꿀 수 있다.** `e1_pin_check::compute_decode_
     realized`는 스냅샷 `i`의 상태를 `dt=t[i+1]−t[i]` 전체로
     bin에 부과한다 — 상태가 표본 간격보다 짧게 스쳐도 간격
     전체가 청구된다. 실측(`T_C16384_D16`): bin0 스냅샷 **64개
     전부 연속 런 길이 1** · `prefill_active_batch_size` **0/64**
     · 부과 dt median **0.4059 s** = 전체 dt median **0.4063 s**
     ⇒ 64×0.406 = **25.70 s**로 부풀었다. 기전은 스냅샷 필드 간
     read-skew(`stream_index=0`은 `is_empty()`일 때만 설정되나
     표본된 `decode_running_batch_size`는 0보다 큼 — 필드들이
     같은 시점에 표본되지 않는다). 실무 규칙: 상태-지속시간
     추정량을 문턱 게이트로 쓰기 전에 부과 규칙이 순간 상태에
     간격 전체를 청구하는 구조인지 확인하라 — 고치지 않으면
     문턱값(`0.90` vs `0.95`)의 의미가 **표본화율 자체의 함수**가
     된다(게이트 #15 "케이던스 불변성" 함정의 자매 형태이나
     방향은 반대 — 이번엔 부과량이 표본화율에 비례해 커진다).
     대응 `PROJECT_STATUS.md` "방법론 게이트" #100(신설). 상세
     `workspace/engine-port/results/longctx_conflict/
     FINDING_BIN0_2026-09-08.md`.

121. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_RATIO`
     사전등록 감사 死因 R1 + `ADJUDICATION_P4_2026-09-09.md`,
     claims-auditor + 메인 세션 자기 발견, GPU 0.818 GPU-h[P4])
     비율 문턱을 등록할 때는 그 양의 천장(또는 바닥)을 먼저
     계산하라 — 안 그러면 그 검정은 항등식이다(게이트 #9의
     사전등록 판본).** 상한이 1인 비율(`f_count`)에 "ON이 OFF의
     ≥3배"를 등록했으나 OFF 기준값이 **0.9722**로 이미 천장
     근처라 산술적으로 가능한 최대 배수는 `1.0/0.9722=1.029×`
     뿐이었다. 실행 후 이를 "코드 독해 철회"로 읽었으나(게이트
     #21, 이 저장소 8회+ 재발) `ADJUDICATION_P4_2026-09-09.md`가
     **VOID**(기각 아님)로 정정했다. 후속 P4-B는 등록 전에 천장을
     계산해(기준 0.3, 최대 3.3×) 문턱 2×를 도달 가능하게
     설계했다. 실무 규칙: 비율 문턱을 사전등록에 넣기 전에
     도달가능 구간을 계산하고, 등록 문턱이 그 구간 밖이면 그
     검정 자체를 폐기하라. 상세 `workspace/engine-port/results/
     longctx_conflict/probes/{P4_LABEL.json,
     ADJUDICATION_P4_2026-09-09.md}`, `PROJECT_STATUS.md`
     "방법론 게이트" #101과 대응.

122. ★★★**(2026-09-09, `longctx_conflict` 트랙, `RESULT_DUTYCYCLE_
     G16` 결과 감사, `audit_dutycycle_2026-09-08/VERDICT.md`
     死因 R1, claims-auditor + 메인 세션 독립 재검증, GPU 0)
     두 편향이 반대 방향으로 표류하면 그 곱이 이론 예측과
     일치할 수 있다 — 예측과의 일치는 최소 두 개의 독립 가중
     에서 재현돼야 증거다.** 카운트-가중은 초선형 추세(비
     3.517×)를 내지만, 시간-가중은 그것을 arm에 단조 감소하는
     **구간-부과 길이편향**(비 0.757)이 정확히 상쇄해 "선형"처럼
     보이는 비 **2.659(=3.517×0.757)**를 만든다. 정식 검정(자기
     4-블록 분산)은 d34 z=−3.49·d54 z=−4.01로 **기각**되고, 지수
     자체가 가중 선택에 따라 `b=0.982/1.263/1.921`로 갈린다.
     실무 규칙: 이론값과의 산술적 일치를 보고할 때는 추정량을
     최소 하나 더 바꿔 같은 방향·같은 크기로 재현되는지 확인
     하라. 상세 `workspace/engine-port/results/longctx_conflict/
     {RESULT_DUTYCYCLE_G16_2026-09-08.md,
     audit_dutycycle_2026-09-08/VERDICT.md}`, `PROJECT_STATUS.md`
     "방법론 게이트" #102와 대응.

123. ★★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_RATIO`
     설계 vs §1-26(B)[2026-08-03] 대조, 메인 세션 자기 발견 +
     claims-auditor 사전등록 감사 死因 R1, GPU 0) 정본이 이미
     바뀌었는데 새 설계가 그 정본을 안 읽으면, 게이트 #18[★오인용
     정정 2026-09-10: 정본=게이트#14/§3 항목27 — 상세 §3 항목27
     追記](같은
     진단을 두 번 냄)보다 나쁜 형태의 재발이 생긴다.** §1-26(B)
     (2026-08-03)는 이미 "decode가 D SM에서 돌았다 ⟺ prefill이
     동시 in-flight였다"는 항등식과 그 처방(`PDMUX_STICKY_
     PARTITION` 신규 측정)을 등재해 뒀다. 2026-09-08 `PREREG_RATIO`
     설계는 이를 인용도 반박도 하지 않고 같은 함정(처치 실현
     듀티사이클이 셀마다 기전적으로 다름)을 처음부터 다시
     설계했다가 死因 R1로 죽었다 — §1-26(B)를 읽었더라면 셀
     A의 `f≈0.004`가 등록 전에 산술로 예견 가능했다. 실무 규칙:
     새 설계를 사전등록하기 전에 그 설계의 노출변수·estimand가
     언급하는 코드 경로에 대해 정본을 **파일명이 아니라 코드
     위치(파일:줄)로 grep**하라 — 트랙 이름이 다르다는 이유로
     관련 항목을 건너뛰지 마라. 상세 `workspace/engine-port/
     results/longctx_conflict/{PREREG_RATIO_2026-09-08.md,
     FINDING_DUTYCYCLE_2026-09-08.md, audit_ratio_rules_
     2026-09-08/VERDICT.md}`, §1-25 追記·§1-26(B), `PROJECT_
     STATUS.md` "방법론 게이트" #103과 대응.

124. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_SWEEP`
     rev1 死因 W1, `audit_sweep_rules_2026-09-09/VERDICT.md`,
     claims-auditor, GPU 0) 항등식 검사는 점수 함수가 아니라
     결정 규칙 위에서 하라.** 게이트 #9의 15번째 재발. 사전등록
     §3.1이 goodput 점수함수 `G`를 전개해 설계 상수 미포함을
     보였으나, 실제 판정에 쓰인 `argmax_D G`는 요청별 ITL95
     분산이 arm 간 격차보다 작아 "이미 측정된 ITL95 표에서 최소
     `D`를 고르는" 결정론적 함수로 붕괴해 있었다. 실무 규칙:
     점수함수의 항등식 여부 확인만으로 충분하지 않다 — 그 위에
     얹힌 argmax/기각/선택 규칙까지 전개해 데이터-무관 극단값이
     있는지 확인하라. 대응 `PROJECT_STATUS.md` "방법론 게이트"
     #104(신설). 상세 `workspace/engine-port/results/
     longctx_conflict/{PREREG_SWEEP_2026-09-09.md,
     audit_sweep_rules_2026-09-09/VERDICT.md}`.

125. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_SWEEP`
     rev1 死因 W2 + rev2 死因 X2, claims-auditor, GPU 0) 절벽
     회피 절차가 답 선택 절차와 동치일 수 있다**(게이트 #6의
     사전등록 판본). rev1 §2.1이 "두 관측값(47.0/87.1ms) 양쪽
     에서 멀리" 골라 `I_slo=60ms`로 정했으나 `ARGMAX_MOVES`
     발화 구간이 정확히 그 사이였다. 단일 문턱을 격자 사각형
     지도로 대체한 rev2에서도 재발(死因 X2) — 격자 4모서리가
     새 문턱으로 `A`를 0.359–0.846으로 흔들었다. 실무 규칙:
     "두 관측값 사이를 피해" 문턱을 고르는 절차는 그 두
     관측값의 순서 자체가 결론일 때 결론을 강제한다 — 지도로
     대체해도 지도의 경계가 같은 함정을 재생산할 수 있다.
     대응 `PROJECT_STATUS.md` "방법론 게이트" #105(신설). 상세
     `workspace/engine-port/results/longctx_conflict/
     {audit_sweep_rules_2026-09-09/VERDICT.md,
     audit_sweep_rev2_2026-09-09/VERDICT.md}`.

126. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_SWEEP`
     rev1 死因 W3, claims-auditor, GPU 0) 검정력을 승계할 때는
     `n`이 무엇의 개수인지 함께 승계하라**(게이트 #3/#88 결합형).
     `PREREG_SWEEP`은 `RESULT_RULEPOWER_2026-09-08.md` 부록A의
     "`n=6` 검정력 0.868"을 인용해 "1셀=1부팅=6 bench(시드만
     다름)"로 설계했으나, 인용 출처 본문은 *"부팅 수로만 산다"*
     로 정반대를 명시했다 — 부록A의 `n`은 **부팅 수**였다.
     `PREREG_P6_ITL_ORDER`가 부팅·시드를 구분해 검정력 비승계를
     명시한 것이 이 게이트의 첫 정확한 이행이다. 실무 규칙:
     검정력·SD를 수입할 때는 표본 크기 `n`의 **종류**(부팅/
     시드/요청)를 원문에서 확인하고 같은 종류로만 쓰라. 대응
     `PROJECT_STATUS.md` "방법론 게이트" #106(신설). 상세
     `workspace/engine-port/results/longctx_conflict/
     {audit_sweep_rules_2026-09-09/VERDICT.md,
     PREREG_P6_ITL_ORDER_2026-09-09.md §4-C}`.

127. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_P6_
     ITL_ORDER` 死因 Y1, `audit_p6_rules_2026-09-09/VERDICT.md`,
     claims-auditor, GPU 0) 사전등록 예측은 실행 전에 기존
     원자료로 예보하고 그 예보를 문서에 적어라 — 예보가
     만장일치(또는 정의 불능)면 그 예측은 산출이 아니다.**
     게이트 #104의 한 층 위 판본. `PREREG_P6`의 예측 E1·E2는
     `PREREG_SWEEP_REV2` §0이 이미 전제로 등재해 둔 두 단조성
     그 자체였다 — 감사가 기존 원자료(프로브 C 12셀)만으로
     미리 계산하니 E1은 16/16 만장일치, E2는 정의역 9판본 중
     6판본 공집합이었다. GPU 0으로 예보 가능했던 판정을 4.50
     GPU-h로 다시 산 셈이다. 대응 `PROJECT_STATUS.md` "방법론
     게이트" #111(신설). 상세 `workspace/engine-port/results/
     longctx_conflict/{PREREG_P6_ITL_ORDER_2026-09-09.md,
     audit_p6_rules_2026-09-09/VERDICT.md}`.

128. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_P6_
     ITL_ORDER` 死因 Y2·Y3, claims-auditor, GPU 0) 정의역을
     데이터로 정의하면 그 정의역이 비어 있을 수 있고 `∅`에는
     판정이 없다.** E2의 자기정의 정의역 `𝒯`가 등록 설계점에서
     9판본 중 6판본·두 `R` 전부 공집합이었다 — 실제 출력공간이
     `{UNDEFINED, TRUE(예정됨)}`으로 무너지고 `거짓`은 도달
     불가했다. 게다가 `|𝒯|`가 **처치 강도의 감소함수**였다
     (최대가 처치 null인 `D=44`). 자기정의 정의역은 문턱을
     없애는 것이 아니라 정의역 경계로 자유도를 이동시킨다.
     실무 규칙: 데이터로 정의역을 정의할 땐 (i) `∅` 케이스의
     판정을 사전등록에 함께 적고 (ii) 정의역 크기가 처치
     강도와 어느 방향으로 상관하는지 실행 전에 계산하라. 대응
     `PROJECT_STATUS.md` "방법론 게이트" #112(신설). 상세
     `workspace/engine-port/results/longctx_conflict/
     {PREREG_P6_ITL_ORDER_2026-09-09.md,
     audit_p6_rules_2026-09-09/VERDICT.md}`.

129. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_P6_
     ITL_ORDER` 死因 Y4, claims-auditor, GPU 0) 직전 판정서의
     처방도 실현가능성을 검사하라 — 처방은 자유 표면 이동의
     새 통로다**(교훈 항목99의 강화판본). rev2 감사가 死因 X1을
     피하려 "공통 `W`"를 처방했고 P6가 그대로 받았으나, 이
     arm 집합(`{16,44,92}`)의 `μ_p` 확산(4.99×)이 §1.1이 스스로
     등록한 두 제약(하한·상한)을 동시에 만족할 수 없어 **처방한
     rev2 자신도 함께 죽었다**(등록값이 상한을 위반했는데
     "기판의 성질"로 재서술됨). 실무 규칙: 다음 라운드에 특정
     설계를 처방할 때 그 처방이 처방 대상 자신의 다른 등록
     제약과 양립 가능한지 처방 시점에 GPU 0으로 검산하라.
     ★**항목132(#108)와의 구분**: 항목129(이 항목, #113)는
     *감사의 처방이 실현 가능한지*, 항목132(#108)는 *감사의
     오류(틀린 전제)가 등록 상수로 승격되는 것*을 다룬다. 대응
     `PROJECT_STATUS.md` "방법론 게이트" #113(신설). 상세
     `workspace/engine-port/results/longctx_conflict/
     {PREREG_SWEEP_REV2_2026-09-09.md, PREREG_P6_ITL_ORDER_
     2026-09-09.md, audit_p6_rules_2026-09-09/VERDICT.md}`.

130. ★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_P6_
     ITL_ORDER` 死因 Y5, claims-auditor, GPU 0) "창을 맞췄다"고
     할 때 어떤 창인지 문자로 고정하라.** P6 §1.2는 6셀 전부
     bench 길이를 179–182초로 맞춰 "과도상태 분율이 arm 간
     동일"이라 주장했으나, 실제로 맞아야 했던 것은 도착 창
     이었다 — d16/d44 도착 창(152–191s) vs d92(56.7s)이 3.2×
     달랐고 d92 bench의 70%가 무도착 drain(d16/d44는 ~3%)이라
     그 주장은 23× 거짓이었다. `duration`을 맞추면 `N`이 arm
     마다 달라지고 `N`을 맞추면 `ρ`가 다른 arm은 도착 창이
     어긋난다 — 두 창은 일반적으로 동시에 맞출 수 없다. 실무
     규칙: "창을 맞췄다" 주장 시 정확히 어떤 창(도착 창/관측
     창/bench duration/N)인지 문자로 명시하고 다른 창이 얼마나
     벌어지는지 계산해 병기하라. 대응 `PROJECT_STATUS.md`
     "방법론 게이트" #114(신설). 상세 `workspace/engine-port/
     results/longctx_conflict/{PREREG_P6_ITL_ORDER_2026-09-09.md,
     audit_p6_rules_2026-09-09/VERDICT.md}`.

     ★**추기(2026-09-11, G-5, `r2_correctness` 트랙, claims-auditor
     결과 감사 §6, GPU 0 — 파티션 실현의 "어떤 창" 판본)**: 같은
     교훈이 파티션 실현에도 적용된다 — "D44 위에서 돌았다"고 쓸
     때도 정확히 어떤 창(overlap 스냅샷 창/비교 대상 산출이 실제로
     실행된 창)을 말하는지 명시해야 한다. job 907100에서 overlap
     스냅샷 창은 전부 idx 4였지만, 비교 대상 계산이 실제로 그
     분할 위에서 돈 창은 probe prefill뿐이었다(§2.3). 대응
     `PROJECT_STATUS.md` "방법론 게이트" #114(追記)·#1(追記).

131. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_SWEEP`
     rev2 死因 X2, `audit_sweep_rev2_2026-09-09/VERDICT.md`,
     claims-auditor, GPU 0) 문턱을 없앴다면 그 자리에 무엇이
     들어왔는지 세어라**(게이트 #9/#105의 격자 판본). 단일
     문턱 `I_slo`를 격자 사각형으로 대체하면 자유도는 사라지는
     것이 아니라 **격자 모서리 개수만큼 늘어난다**(1→4) — 같은
     원자료에서 판정량 `A`가 `[10,60]ms`→0.8458 / `[10,100]`→
     0.6832 / `[40,100]`→0.3591로 흔들렸다. "자유도 0" 선언은
     주장이 아니라 **격자 민감도 표**로 증명해야 한다. 실무
     규칙: 문턱→지도(격자) 치환으로 자유도를 없앴다고 쓰기
     전에, 격자 경계를 바꿔가며 판정량이 얼마나 흔들리는지
     표로 등록하라. 대응 `PROJECT_STATUS.md` "방법론 게이트"
     #107(신설). 상세 `workspace/engine-port/results/
     longctx_conflict/{PREREG_SWEEP_REV2_2026-09-09.md,
     audit_sweep_rev2_2026-09-09/VERDICT.md}`.

132. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_SWEEP`
     rev2 死因 X6, claims-auditor, GPU 0) 직전 감사의 오류가
     다음 판본의 등록 상수로 승격될 수 있다 — 감사 지적으로
     도입된 제약은 그 지적의 근거를 독립 재검증한 뒤에
     등록하라**(게이트 #99의 다음 단계). `N∈{45,84,170}` 제약은
     "감사 모형과 메인 세션 모형이 RNG 소비에서 갈린다"는
     전제 위에 섰으나 그 전제가 **거짓**이었다(`randint(L,L+1)`
     은 MT19937 상태를 소비하지 않음) — 근거 없는 제약이 그대로
     등록돼 arm 간 `N` 3.8× 불일치라는 새 死因(X5)을 낳았다.
     ★**항목129(#113)와의 구분**: 항목132(#108)는 *감사의
     오류(틀린 전제)가 등록 상수로 승격되는 것*, 항목129(#113)
     는 *감사의 처방이 실현 가능한지*를 다룬다. 실무 규칙:
     이전 회차 감사의 지적을 다음 판본에 그대로 이식하기 전에
     그 근거를 GPU 0으로 독립 재검증하라. 대응 `PROJECT_
     STATUS.md` "방법론 게이트" #108(신설). 상세
     `workspace/engine-port/results/longctx_conflict/
     {PREREG_P5_ITL_LOCATE_2026-09-09.md,
     audit_sweep_rev2_2026-09-09/VERDICT.md}`.

133. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_SWEEP`
     rev2 死因 X3-d, claims-auditor, GPU 0) ITT 선언은 estimand
     절에서 지켜지고 규칙 절에서 깨질 수 있다 — 후처치 변수를
     "게이트"가 아니라 "해석 가능성 강등 조건"으로 써도 그것도
     조건화다.** rev2 §0의 ITT 선언에도 불구하고 등록 규칙
     `T4 OVERLAP_CHECK`가 처치 하류 변수 `L_decode_exact`
     실측값으로 `R` 축 해석 가능성을 강등했다. 실무 규칙: 판정
     경로에 들어오는 모든 양의 처치-상류/하류 여부를 규칙별로
     표기하고, 하류 변수가 판정에 관여하면 그 규칙을 삭제하거나
     별도 진단으로 격리하라. 대응 `PROJECT_STATUS.md` "방법론
     게이트" #109(신설). 상세 `workspace/engine-port/results/
     longctx_conflict/{PREREG_SWEEP_REV2_2026-09-09.md,
     audit_sweep_rev2_2026-09-09/VERDICT.md}`.

134. ★★★**(2026-09-09, `longctx_conflict` 트랙, `PREREG_SWEEP`
     rev2 死因 X4, claims-auditor, GPU 0) 검정력을 승계할 때는
     `n`의 종류에 더해 "어느 결정 규칙의" 검정력인지도 승계하라
     — 분산을 재는 프로브는 본 캠페인의 판정량과 같은 통계량을
     재야 한다**(게이트 #106의 나머지 절반). `PREREG_P5`는
     `σ(요청별 p95)`·`σ(L_decode)`·`σ(G)`를 쟀으나 rev2의 실제
     판정량은 `A`(argmax 일치율)였다 — `σ(G)→Var(A)` 사상이
     등록돼 있지 않아 그 분산으로 검정력을 정할 수 없었다.
     실무 규칙: 선행 프로브 설계 시 "무엇의 분산을 잴 것인가"를
     본 캠페인의 최종 판정 통계량과 동일하게 맞추라. 대응
     `PROJECT_STATUS.md` "방법론 게이트" #110(신설). 상세
     `workspace/engine-port/results/longctx_conflict/
     {PREREG_P5_ITL_LOCATE_2026-09-09.md,
     audit_sweep_rev2_2026-09-09/VERDICT.md}`.

135. ★★★**(2026-09-09, `longctx_conflict` 트랙, doc-steward
     정본 등재 절차 중 발견·메인 세션 자기 정정, GPU 0) 에이전트
     반환문을 파일로 옮길 때(전사) 절 단위로 통째로 누락될 수
     있고, 그것을 잡아내는 지점은 등재(정본화) 절차의 상호참조
     대조일 수 있다.** `audit_sweep_rev2_2026-09-09/VERDICT.md`
     원문에 있던 "신규 방법론 게이트 후보 4건(#107–110)" 절이
     메인 세션이 그 판정서를 파일로 옮기는 과정에서 통째로
     빠졌다 — 파일 자체는 정상적으로 존재했고 다른 절은 멀쩡
     했으므로 diff/lint류 도구로는 안 잡혔다. 발견 경로는
     doc-steward가 정본에 게이트 번호를 등재하며 "#107–110을
     인용하는 문서가 여럿인데 그 정의문이 어느 커밋된 문서에도
     없다"는 **상호참조 불일치**를 짚은 것뿐이었다. ★**게이트
     #18과의 구분**: #18은 *저장소에 이미 존재하는 진단*이
     상위 정본에 전파되지 않는 실패인 반면, 이것은 *저장소에
     진단이 아예 기록되지 못한*(전사 자체가 실패) 경우다 —
     #18의 상위 호환이 아니라 **더 이른 단계의 실패**(전파
     이전, 최초 기록 단계)다. 실무 규칙: 감사·판정서 반환문을
     파일로 옮긴 뒤, 그 파일이 인용하거나 인용될 수 있는
     게이트/항목 번호가 전부 그 파일 안에 실재하는지 **정본
     등재 직전에 기계적으로 대조**하라. 대응 `PROJECT_STATUS.md`
     "방법론 게이트" #115(신설). 상세 `workspace/engine-port/
     results/longctx_conflict/audit_sweep_rev2_2026-09-09/
     VERDICT.md`(복원 기록 배너).

136. ★★★**(2026-09-10, `longctx_conflict` 트랙, P7 `ITL_SIGMA`
     계측[job 905994], 메인 세션 직접 분석, GPU 0[분석 자체])
     분산성분 추정이 음수로 나오면 그 추정량은 "0"이 아니라
     "미검출"이다** — `n`이 작을 때(`n_boot=4`⇒`df=3`) ANOVA류
     분산성분 분해는 원값이 음수가 될 수 있고, 이를 0으로
     클립하는 것은 점추정이 아니라 검출 실패다. 인용해야 할
     산출물은 F-검정 기반 95% 상한이며, **`F<F₀.₀₅`인 셀은 그
     상한 자체가 퇴화**(0.0%)한다 — 이것도 "효과 없음"이 아니라
     "상한이 정의되지 않음"으로 읽어야 한다. P7에서 3 arm×2
     지표(`itl95`·`μ_p`) 전부 분산성분 원값이 음수였고,
     `L_decode` 지표 2개(d44/d54)는 `F<F₀.₀₅`로 상한 자체가
     퇴화했다(`RESULT_P7_ITL_SIGMA_2026-09-10.md §2`). 실무 규칙:
     부팅간(또는 임의 랜덤효과) 분산을 소수의 반복(`n_boot`가
     한 자릿수)으로 추정할 때는 (i) 분산성분 원값의 부호를
     반드시 보고하고 (ii) 음수/0-클립을 "효과 없음"이 아니라
     "이 `n`에서 미검출"로 명시하고 (iii) 산출물을 F-검정 기반
     95% 상한으로 대체하되 `F<F₀.₀₅` 셀은 별도로 "퇴화" 라벨을
     달아 인용을 금지하라. 대응 `PROJECT_STATUS.md` "방법론
     게이트" #116(신설). 상세 `workspace/engine-port/results/
     longctx_conflict/{RESULT_P7_ITL_SIGMA_2026-09-10.md,
     probes/p7_905994/P7_RESULT.json}`.

137. ★★★**(2026-09-10, `longctx_conflict` 트랙, P7 `ITL_SIGMA`
     계측[job 905994], 메인 세션 직접 분석, GPU 0[분석 자체])
     표본별(예: seed별) 산포가 잡음처럼 보여도 그것이 처치-상관
     공변량(부하)일 수 있다 — 검정력·분산 입력으로 쓰기 전에
     회귀로 설명력을 먼저 확인하라.** P7의 `σ_seed`(`L_decode`
     기준 15–26%)는 처음엔 순수 도착 잡음처럼 보였으나, 시드별
     실현 도착 스팬 계수(0.770–1.154, 폭 1.50×)로 회귀하면
     `R²=0.95–0.99`가 설명되고 잔차가 1.6–4.2%로 붕괴했다 —
     지배 성분은 잡음이 아니라 **등록된 도착 실현의 변동**(부하
     그 자체)이었다. 실무 규칙: 표본 간(시드·반복 등) 산포가
     크게 나오면 즉시 "검정력을 갉아먹는 잡음"으로 쓰기 전에,
     그 산포를 설명할 수 있는 관측 가능한 공변량(여기선
     `span_hat`/실현 도착률)이 있는지 회귀로 확인하라 — 설명되면
     그 공변량을 검정력·분산 입력에서 분리하고 잔차만 잡음으로
     취급한다. ★**`RESULT_RULEPOWER_2026-09-08.md §7`·부록A와의
     교차참조**: 그 문서의 검정력 표는 `SIG_BOOT`(부팅×split
     랜덤효과, 실현 페어드 SD 7.1–24.3%)를 입력으로 쓰며
     "goodput 페어드 SD를 다른 캠페인에서 수입하지 말 것"
     (게이트#32)을 이미 명시했다 — P7의 `σ_seed`/`σ_boot`는 그
     `SIG_BOOT`와 **다른 양·다른 워크로드**이므로 수치 대입은
     여전히 금지되나(게이트#32), 이 항목의 방법론("원시 산포를
     검정력 입력으로 쓰기 전에 처치-상관 공변량으로 설명되는지
     회귀로 확인하라")은 `RESULT_RULEPOWER`류의 모든 향후 검정력
     재계산에 직접 적용된다. 대응 `PROJECT_STATUS.md` "방법론
     게이트" #117(신설). 상세 `workspace/engine-port/results/
     longctx_conflict/{RESULT_P7_ITL_SIGMA_2026-09-10.md,
     RESULT_RULEPOWER_2026-09-08.md §7, probes/p7_905994/
     P7_RESULT.json}`.

138. ★★★**(2026-09-10, 연구 규율 변경 — 사용자 결정, doc-steward
     반영, GPU 0) 규칙층 적대 감사(사전등록 설계 심사)의 차단
     기준이 "자유 표면이 존재한다"에서 "그 자유도가 등록 판정을
     실제로 뒤집는가"(반전 시험)로 전환됐다.** 배경: `longctx_
     conflict` 트랙 계열 규칙층 감사가 **17연속 `NO-GO`**를 내는
     동안 통과한 유일한 설계는 결정 규칙을 0개로 만든 순수
     계측(Step 1·P7)이었다 — `handoff-report/session_handoff_
     2026-09-10.md` "열린 항목" #3이 이를 "감사 프로세스에 정지
     조건이 없다"로 진단, 사용자가 판정-반전 기준 전환을
     채택했다(선례: gate #13 rev3의 `GO-with-caveats`). 새 규칙:
     감사자는 지목한 자유 표면(문턱·격자·추정량·정의역·arm
     집합·동률 규약·가중)마다 그 자유도를 등록 허용 범위 끝까지
     밀어 등록 판정(라벨·부호·순위·분기)이 실제로 바뀌는지
     기존 원자료 또는 실행 전 예보로 수치와 함께 제시하는
     **반전 시험**을 수행해야 한다. 반전을 만들면 死因, 못
     만들면 死因이 아니라 **등록 caveat**(인용 금지 문장)로
     전환한다. 등급은 3단: `GO`(死因 0·caveat 0) /
     **`GO-with-caveats`**(死因 0·등록 caveat ≥1, 실행 승인,
     caveat는 결과 문서·정본이 그대로 승계할 인용 금지 문장으로
     문자 그대로 기술) / `NO-GO`(N1 estimand 부재/항등식 · N2
     반전 확인 · N3 예측 도달 불가[게이트#111·#112] · N4 제1원칙
     위반 중 하나 이상). ⚠️`GO-with-caveats`는 "주장 범위가
     좁아진다"이지 **"게이트를 닫았다"가 아니다**. 자기 적용
     규율도 명시됐다: 감사자의 처방도 실현가능성을 검사하고
     (게이트#113), 재감사 시 직전 지적을 등록 상수로 승격하지
     마라(게이트#110). **도구가 이미 고쳐졌다**: `.claude/
     agents/claims-auditor.md`에 "## 규칙층 감사 (사전등록 설계
     심사) — 등급과 차단 기준" 절 신설(63→109줄) — 이는 **교훈
     항목97**("게이트 등재돼도 도구가 안 고치면 재발", 게이트#14
     의 4번째 재발)의 직접 적용이다. **남는 위험(등재)**: 반전
     계산 자체가 새 자유 표면이 될 수 있다 — `PREREG_P6_
     ITL_ORDER` 판정서에서 실제로 자유 표면이 한 층 위(사전등록
     예측 자신·그 정의역)로 올라간 전례가 있다(항목135 인접).
     도구 절에 "반전 계산에 쓴 원자료·격자·추정량을 명시하라"로
     방어했으나 **완전 해소는 아니다**. **이 변경은 제1원칙
     (정책 주장은 반드시 서빙 실증)·기존 confound 카탈로그·인용
     금지 목록·HE0를 전혀 건드리지 않는다.** ⚠️**기존 17연속
     `NO-GO` 판정들은 소급 재판정하지 않는다** — 그 死因들이 새
     기준(N1–N4)에서도 `NO-GO`였을 것이라는 서술은 검증되지
     않았으므로 쓰지 않는다("소급 적용 없음"만 참). 대응
     `PROJECT_STATUS.md` "방법론 게이트" #118(신설). 상세
     `.claude/agents/claims-auditor.md`, `handoff-report/
     session_handoff_2026-09-10.md` "열린 항목" #3.

139. ★★★**(2026-09-10, `longctx_conflict` Q-A 트랙, rev2 규칙층 감사, claims-auditor, GPU 0 — ★이 세션 최고 전이가치 ⓐ) 문턱을 판정층에서 지웠다고 자유 표면이 사라지는 게 아니다 — 아래(표본 자격)층으로 내려갈 수 있다.** Q-A rev2가 절대 문턱·예측·SLO 지시함수를 전부 걷어냈으나, 새로 들인 실행 상한 `λ≤0.95·s_min·μ_p`가 "어떤 셀을 측정할 자격이 있는가"를 판정하는 새 문턱이 됐다 — 게이트#107("문턱을 없앤 자리에 무엇이 들어왔는지 세라")의 **아래층 판본**. 실무 규칙: 판정 문턱을 제거했다면 그 자리에 들어온 실행/자격 규칙이 새 자유 표면인지 반드시 세어라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #119(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rules_2026-09-10/VERDICT.md` §9-후보1.

140. ★★★**(2026-09-10, rev2, claims-auditor, GPU 0) 실행 자격 규칙의 입력에 저-`n` 난수량(도착 스팬 등)을 넣지 마라 — 부팅이 서로의 반복이 아니게 된다.** `span_factor(seed,N)`(첫 `N−1`개 지수난수 평균)는 `N=15`에서 상대 SD **26.7%**다. 이를 실행 자격(`λ≤0.95·s_min·μ_p`)에 넣으면 arm×rung 격자가 라운드마다 달라지고(`(5,4,4,2)/(4,4,3,0)/(5,4,4,1)/(4,4,3,1)`), `n_boot`가 칸마다 2/2/1/0으로 붕괴해 등록 검정력이 무의미해진다. 대응 #120(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rules_2026-09-10/VERDICT.md` §9-후보2.

141. ★★★**(2026-09-10, rev2, claims-auditor, GPU 0) 포락선/`min`/argmin류 추정량은 "물리적 도달 가능"과 "관측된 정의역"을 하나의 정의로 등록하라.** 둘을 동시에("§1은 물리적 도달 가능, §2.4는 관측 `X` 범위") 등록하면 포락선이 실행 규칙의 함수가 되어 측정 가능한 양(1.52ms, 부팅 4/4 동부호)이 "0과 구별 불가"로 바뀔 수 있다(등록 분해능 7.2%의 95%를 이 아티팩트 하나가 삼킴). 대응 #121(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rules_2026-09-10/VERDICT.md` §9-후보3.

142. ★★★**(2026-09-10, rev2+rev6, claims-auditor, GPU 0, 게이트#9 계열 재발[병합 항목]) 판정 규칙이 자기 정의 요소와 순환·상수공유 관계면 데이터와 무관하게 항상 같은 답을 내는 항등식이 될 수 있다.** 두 변종 관측: (a) `λ_cap := 0.95·s_min(N(λ_cap))·μ_p` — 자기 출력이 자기 인자로 들어가는 순환 정의, 고정점이 세 개(1.47× 확산)였다(rev2). (b) rev6의 `gap<4ms` 배제 게이트가 §1(a)의 모드-분리 제약과 **같은 상수 4ms**를 공유해 `gap≥4`가 정의상 항등식이 되어(47셀 전수 `<4` 0건) 절대 발화하지 못했다(rev6) — 처방된 수리 자신이 항등식이 된 사례. 실무 규칙: "결정론적이라 자유도 0"이라 쓸 때 (i) 그 함수의 인자에 자기 출력이 있는지 (ii) 문턱이 그 문턱의 대상을 만드는 규칙과 상수를 공유하는지 둘 다 확인하라. 대응 #122(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rules_2026-09-10/VERDICT.md` §3-N2-c·§9-후보4, `.../audit_qa_rev6_2026-09-10/VERDICT.md` §0·§2-(6)·§8-후보R.

143. ★★★**(2026-09-10, rev3, claims-auditor, GPU 0) 정의역이 그 자체로 측정량이면, 실행 격자를 라운드-불변으로 고정해도 정의역은 고정되지 않는다.** rev3가 rev2의 死因(실행 자격=난수의 함수)을 제거해 λ 격자는 고정했으나, 포락선의 정의역(`X` 관측 범위)은 그 셀에 배정된 시드의 실현 도착 스팬을 포함하므로 여전히 라운드마다 움직였다(d44/d54 정의역 상단 0.402–0.534, 1.33× 산포) — rev2 死因의 16.8배 큰 반전(1.52→25.52ms)을 낳았다. 대응 #123(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev3_2026-09-10/VERDICT.md` §4-N2-α·§9-후보1.

144. ★★★**(2026-09-10, rev3+rev4, claims-auditor, GPU 0[병합 항목]) `min`/argmin으로 여러 추정량을 "하나로 통일"해도, 그 답이 가리키는 기준 원소는 어떤 추정량을 썼는지의 함수로 남는다.** rev3: 같은 estimand에 두 추정량 정의(matched-λ 페어드 vs matched-`X` 포락선)를 동시 등록하면 나쁜 쪽(둘 중 위험이 큰 정의)이 실질 판정을 정한다. rev4: `min{itl95(D′):D′∈𝒜}`의 argmin 자체가 추정량의 함수였다 — 동일 셀에서 `pooled_p95`의 argmin은 d54(12/12), `median`의 argmin은 **d16(10/12)**. 실무 규칙: 항등식 검사를 점수함수가 아니라 결정 규칙(argmax/argmin) 위에서 하라는 기존 교훈의 기준-원소 판본. 대응 #124(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev3_2026-09-10/VERDICT.md` §4-N2-β·§9-후보2, `.../audit_qa_rev4_2026-09-10/VERDICT.md` §4-N2-α·§11-후보A.

145. ★★★**(2026-09-10, rev3, claims-auditor, GPU 0) "인덱스"라고 쓸 때 그것이 무엇의 인덱스인지 문자로 고정하라.** rung 목록의 원소 수가 arm마다 다를 때(`i mod 3`의 `i`) "arm 자신의 rung 목록 인덱스"와 "공유 사다리 인덱스"라는 두 자연스러운 독해가 서로 다른 시드 배정을 주고, 그 결과 "arm 간 동일 — 자유도 0"이라던 등록 속성이 한쪽 독해에서 4/4 라운드 전부 거짓이었다. 대응 #125(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev3_2026-09-10/VERDICT.md` §4-N2-γ·§9-후보3.

146. ★★★**(2026-09-10, rev3+rev4, claims-auditor, GPU 0[병합 항목]) 격자 기하(lever)나 상한을 명목 조작 변수(knob) 위에서 계산했다면 반드시 측정된(실현) 축 위에서 재계산해 검사하라.** rev3: 명목 `λ` 위의 lever(0.48, "정상 기하학")가 실현 `X` 위에서는 R1–R4가 +0.384/+0.985/**−0.185(비단조)**/+0.079로 흩어졌다. rev4: 명목 `0.95` 상한을 실현 스팬 계수로 나눈 유효 상한(`0.95/span_factor`)이 등록 6 rung 중 **4곳에서 이미 음수 여유**였다. 대응 #126(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev3_2026-09-10/VERDICT.md` §1-V3·§9-후보4, `.../audit_qa_rev4_2026-09-10/VERDICT.md` §4-N2-β·§11-후보F.

147. ★★★**(2026-09-10, rev3+rev4, claims-auditor, GPU 0[병합 항목, 게이트#32 계열]) 재사용하는 상수의 출처(몇 arm에서, 어떤 `n`으로 측정됐는지)를 저장소에서 반드시 재확인하라.** rev3: "d92 정의역서 전 arm이 미처치 모드로 수렴"의 근거 `ITL_SOLO_S`가 **d44 한 arm만** 부팅한 상수였는데 "arm-무관 물리량"으로 두 세대에 걸쳐 인용됐다(원문서 자신이 "재확인 안 했음"을 기록). rev4: 저장소에 `n_boot>1`(P7) 측정이 이미 있는 상수를, 그와 다른 정의(`n_boot=1`)로 재계산한 값을 그대로 등록 상수로 승격했다(직전 판정서의 "median 1.4147"이 새 정의로는 5.1237이었음). 대응 #127(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev3_2026-09-10/VERDICT.md` §3-(C)·§9-후보5, `.../audit_qa_rev4_2026-09-10/VERDICT.md` §3-(1)·§11-후보E.

148. ★★★**(2026-09-10, rev3, claims-auditor, GPU 0) 예산은 항목별로 검사하라 — 총액이 맞다고 항목이 정확한 건 아니다.** main bench 실현 예보가 등록보다 −8%, 포화 bench 실현 예보가 +160%로 반대 방향으로 어긋났으나 두 오차가 상쇄돼 총액(≈7.6 vs 등록 7.5)은 거의 일치했다 — 항목이 틀리면 노브를 자를 때 잘못된 항목을 자르게 된다. 대응 #128(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev3_2026-09-10/VERDICT.md` §3-(B)·N9·§9-후보6.

149. ★★★**(2026-09-10, rev4, claims-auditor, GPU 0) argmin 산출 금지는 stake 보호이면서 동시에 진단 은폐 장치일 수 있다 — 금지하려면 "기준 원소 불변량 검사"를 반드시 별도로 산출해야 한다.** Q-A는 stake #1 보호를 위해 argmin arm 표를 산출 금지했는데, 그 금지 때문에 독자는 항목144(기준 원소가 추정량의 함수)의 발생 자체를 탐지할 수단이 없었다. 대응 #129(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev4_2026-09-10/VERDICT.md` §11-후보B.

150. ★★★**(2026-09-10, rev4, claims-auditor, GPU 0 — ★이 세션 최고 전이가치 ⓑ) 자유 표면을 "동결"한 것을 "제거"라고 쓰지 마라 — 동결은 분산을 반복 축에 앨리어스된 편향으로 바꿀 뿐이다.** rev4가 rung당 시드를 1개로 동결하며 "시드 배정: 제거"라 등록했으나, 실제로는 시드 성분(σ_seed/σ_boot **3.30×**, d44)이 CI에서 사라졌을 뿐 estimand에서 사라진 게 아니다 — 그 rung의 4부팅 전부에 같은 시드 offset이 들어가 등록 `σ`가 구조적으로 그 편향을 볼 수 없게 된다. 대응 #130(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev4_2026-09-10/VERDICT.md` §4-N2-β·§11-후보C.

151. ★★★**(2026-09-10, rev4, claims-auditor, GPU 0, 게이트#32 계열) 분포가 이봉(혼합)이면 백분위·중앙값·절사평균은 서로 다른 절벽(모드 전환점)을 갖는다.** d16 셀의 미처치 가중 `u`(모드 비율)가 12시드에서 0.481–0.725로 0.50을 가로지르는데, `median`은 `u=0.5`에서, `trim10`은 `u=0.9`에서, `pooled_p95`는 `u=0.95`에서 모드를 갈아탄다 — "4추정량 전부 동부호"라는 확인은 모드 가중 `u`를 함께 보고하지 않으면 다른 부하로 이식 불가하다. 대응 #131(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev4_2026-09-10/VERDICT.md` §4-N2-α·§11-후보D.

152. ★★★**(2026-09-10, rev4, claims-auditor, GPU 0) 사전등록 예보 표는 전수 재계산해서 실어라 — 부분 재계산은 표기 오류를 숨긴다.** 등록 예보 6개 중 1개(`span_factor(62,18)=1.1826`)가 실제로는 `span_factor(61,5)`의 값이었다(등록식으로는 `1.1063`, −6.45%) — 나머지 5개만 검산했다면 이 오차는 안 잡혔다. 대응 #132(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev4_2026-09-10/VERDICT.md` §7-erratum1·§11-후보G.

153. ★★★**(2026-09-10, rev4, claims-auditor, GPU 0) 파생 요약이 정말 파생인지 검사하라 — 주 산출의 함수로 재계산해 값이 같은지 확인하라.** rev4 §1.1이 "처리율이 `ΔX` req/s 덜 든다"고 서술했으나 실제로 P7 36 bench 전부 `completed=90`(고정)이라 `X`는 순전히 `duration`의 재표현이었다 — `ΔX`가 독립 축이 아니라 이미 계상한 makespan 차의 개명이었다. 대응 #133(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev4_2026-09-10/VERDICT.md` §8-인용금지8·§11-후보H.

154. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0) 진단량을 도입할 때 그 정의 조건이 전 arm/전 조건에서 성립하는지 먼저 확인하라.** 모드-가중 진단 `u`는 분포에 골(valley)이 있어야 정의되는데, d92의 미처치·처치 모드 간격은 1.9ms로 등록 문턱 격자 폭(4ms)보다 좁아 **골이 없다** — d92는 애초에 이 진단량의 정의역 밖이었다. 대응 #134(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §4-N2-α·§11-후보I.

155. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0) 1차 정의와 "강건성용 병기 격자"가 서로 다른 답을 줄 수 있다 — 불일치 시 처분을 함께 등록하지 않으면 병기는 봉인이 아니라 자유도의 전시다.** `c_valley := 1.23×m̂_untreated`(유도 규칙)와 `{14,16,18}ms`(병기 격자)를 "둘 다 필수"로 등록했는데, 같은 셀에서 둘이 반대 라벨(not-pinned ↔ PINNED)을 줬다 — 병기가 오히려 새 자유도를 노출했다. 대응 #135(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §1-W1·§11-후보J.

156. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0) 1차 판정에 쓰이는 유도량은 반드시 산출 목록에 넣어라 — 없으면 판정이 등록 산출물로부터 재현 불가능하다.** 유도된 `c_valley`·`u` 값이 Q-A rev5의 산출표에 없어(산출 1은 "u(3 c_valley 값)"만 등재), 1차 라벨이 등록 산출물만으로 재현되지 않았다. 대응 #136(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §4-N2-α·§11-후보K.

157. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0) 라벨 문턱이 "잡으려던 현상"의 절벽 위치와 같은 축·같은 눈금인지 확인하라.** `u`의 mode-pinned 문턱(`0.90/0.10`)에 추정량 인자가 없어, 실제 절벽(median 0.50·trim10 0.90·pooled_p95 0.95)과 안 맞았다 — P7 36셀 중 발화 2셀뿐이었고, 갈림이 실제 일어나는 d16 12셀에는 0/12 발화했다(가장 안정한 값에만 걸리고 부호가 뒤집히는 값은 통과시킴). 대응 #137(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §4-N2-β·§11-후보L.

158. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0, 게이트#117의 estimand별 재검증 사례) 분산 성분이 부하임(게이트#117)은 estimand마다 다시 검증해야 한다 — 원자료 estimand에서 성립해도 페어드 차 estimand에서는 성립하지 않을 수 있다.** P7 `L_decode`(원자료)에서는 실현 도착 스팬이 `R²=0.95–0.99`를 설명했으나, 페어드 `Δ`(같은 시드·같은 λ에서 arm 간 차)에서는 `R²`가 **0.116/0.130**으로 붕괴했다 — 페어링이 이미 부하 성분 대부분을 상쇄하기 때문이다. 대응 #138(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §3-(1)·§11-후보M.

159. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0) 검정력을 표본 수 `n`으로 사려면 그 `n`이 만드는 자유도(df)와 임계값도 함께 계산하라.** 부팅 4×시드 2를 합친 "n=8" 설계는 `F₀.₀₅(3,4)=6.591`을 요구해, `n=4`(부팅만)의 `F₀.₀₅(3,8)=4.066`보다 **더 엄격한(더 약한) 검정**이 됐다 — n이 늘었는데 검정력은 개선되지 않을 수 있다. 대응 #139(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §8-인용금지9·§11-후보N.

160. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0) 분산 성분 추정치가 단일 표본(셀/시드)에 지배되는지 확인하라.** `σ_seed(d44)`의 크기는 12셀 중 단 1개 시드쌍(`r1s43`)이 지배했다(그 시드 관여 3쌍만 |ΔΔ| 0.55–0.65, 나머지 9쌍은 ≤0.22) — 분산성분 하나가 사실상 이상치 하나의 재서술일 수 있다. 대응 #140(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §3-(1)·§11-후보O.

161. ★★★**(2026-09-10, rev5, claims-auditor, GPU 0) 격자 충실도(밀도)를 높이는 수리가 저부하/외삽 노출을 늘릴 수 있다 — 수리의 이득과 부작용을 함께 계산하라.** 시드 규칙(진짜 수리)이 격자를 라운드 불변으로 만든 부작용으로, 저장소 최저 관측 `X` 아래에서 측정되는 셀 비율이 rev4의 56%(9/16)에서 rev5의 **95%(18/19)**로 늘었다 — 가치이자 한계이므로 둘 다 등재해야 한다. 대응 #141(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §9-S5·§11-후보P.

162. ★★★**(2026-09-10, rev5+rev6, claims-auditor, GPU 0[병합 항목, 2회 관측 재발]) 직전 판정서가 caveat로 등재한 항목이 다음 판본에서 누락될 수 있다 — caveat 승계는 번호 붙은 목록으로 관리하라.** rev4 판정서가 등재한 caveat("d92 칸은 `ρ` 격차 4.754×의 재진술에 가깝다")가 rev5 판정서 목록에서 누락됐다가(1차 발화), rev5 자신이 등재한 caveat("`|𝒜|`이 처치 강도의 감소함수")가 다시 rev6 목록에서 누락됐다(2차 발화, 같은 유형 재발) — 게이트#18/#115와 구분: 이건 결함 진단 손실이 아니라 **스코프 제한(caveat)의 승계 실패**다. 대응 #142(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev5_2026-09-10/VERDICT.md` §11-후보Q, `.../audit_qa_rev6_2026-09-10/VERDICT.md` §3-N3·§8-후보Y.

163. ★★★**(2026-09-10, rev6, claims-auditor, GPU 0 — ★이 세션 최고 전이가치 ⓒ) 감사 처방의 자기검사가 과잉일 수 있다 — 값을 하나로 고정(결정론적 함수화)하면 그 자유 표면은 사라지므로 별도 봉인(강건성 검사)이 필요 없다.** rev5 판정서가 처방한 "히스토그램 빈 폭 1·4ms에서 `gap` 순위 불변 검사"(자기검사)를 rev6이 문자 그대로 이행했으나, 애초에 빈 폭이 **2ms 단일값으로 고정**된 설계에서는 그 표면이 존재하지 않았다 — 봉인이 (i) 판정 구동량이 아닌 잘못된 양을 재고 (ii) 미등록 동률 규약을 새로 만들며 (iii) 처분이 0줄이었다. 게이트#113(처방의 실현가능성 검사)의 대칭형: 처방자는 자기 처방이 **불필요해지는 경우**도 검사해야 한다. 대응 #143(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev6_2026-09-10/VERDICT.md` §2-(6)·§8-후보S.

164. ★★★**(2026-09-10, rev6, claims-auditor, GPU 0) 강건성 검사의 대상량이 실제 판정 구동량과 같은지 확인하라 — 다른 양을 검사하면 검사가 통과해도 판정은 여전히 흔들릴 수 있다.** 항목163의 `gap` 순위 검사는 `gap`(모드 간격)의 순위를 쟀지만, 라벨을 실제로 움직이는 양은 `c_valley`였다(예: `gap` 5/6/4인데 `c_valley`는 16.0으로 고정 — 검사 대상과 판정 구동량이 독립적으로 움직임). 대응 #144(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev6_2026-09-10/VERDICT.md` §2-(6)·§8-후보T.

165. ★★★**(2026-09-10, rev6, claims-auditor, GPU 0) 순위 불변 검사에는 반드시 동률(tie) 규약을 함께 등록하라.** 저장소 47셀·1,081쌍에서 강한 역전 8쌍, 동률↔엄격 전환 127쌍(11.7%)이 나와, 동률 규약을 어떻게 정하느냐에 따라 "불안정한 셀" 수가 6/47과 46/47 사이를 오갔다 — 격자 양자화가 있는 곳에서는 동률이 지배적 현상일 수 있다. 대응 #145(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev6_2026-09-10/VERDICT.md` §1-C·§8-후보U.

166. ★★★**(2026-09-10, rev6, claims-auditor, GPU 0) 진단량이 "발화하는 사례"를 예보로 제시할 때 그 사례가 실제로 등록된 설계점(격자 위의 점)인지 확인하라.** `sign_agree=4`(네 추정량 전부 부호 일치)가 실제로 도달하는 유일한 예시는 `N=90`이었는데, `N=90`은 Q-A의 등록 rung이 아니었다(`N>64`인 유일한 등록 rung은 λ=0.70이며 그 rung은 단일 arm이라 애초에 `Δ`가 없다) — 이 캠페인은 어느 등록 칸에서도 부호 진술을 못 할 수 있다. 대응 #146(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev6_2026-09-10/VERDICT.md` §2-(2)·§8-후보V.

167. ★★★**(2026-09-10, rev6, claims-auditor, GPU 0) 검정력 수치는 결정 규칙이 실제로 구속되는 항(최악 추정량/최악 조건)으로 보고하라 — 최선 추정량 기준 수치는 전체 분해능을 과소평가하게 오인시킨다.** 등록 규칙(§3)이 4추정량 전부를 요구하는데, 검정력 표(§6)는 `pooled_p95`(최선) 기준 반폭만 실었다 — 실제 구속 항인 `trim10`은 그보다 5.9× 크고(효과 대비 여유 3.2%), `median`은 반폭 자체가 정의상 더 크다. 대응 #147(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev6_2026-09-10/VERDICT.md` §2-(3)·§8-후보W.

168. ★★★**(2026-09-10, rev6, claims-auditor, GPU 0) arm/조건 태그가 파일명에 없는 프로브는 "전수(exhaustive)" 조사에서 조용히 빠질 수 있다 — 태그 스킴 자체를 감사하라.** `probes/p2_905712`(실제로는 `PDMUX_R2_FIXED_DSM=44` 구성)의 파일명에 arm 태그가 없어, "저장소는 X≥0.4186에서만 측정했다"는 전수 조사가 이 프로브의 `X=0.3257`(ctx16384) 표본을 놓쳤다. 대응 #148(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev6_2026-09-10/VERDICT.md` §2-(4)·§8-후보X.

**추기(2026-09-10, 5차 세션, rev8 판정서 §4-4, doc-steward)** — 항목150(#130)의 새 사례: rev8/rev9의 A2(1시드 rung 등록 CI식 `√(σ̂_cell²/4+σ̂_req²/4)`)가 **같은 오류의 재발**임을 확인했다 — 4부팅이 **공통 trace**를 쓰는데 `σ̂_req²`을 `n=4`로 나눠 SE를 최대 2배 과소평가한다(A2 투영 3/4 ↔ 공통-trace 진단 1/4, 허가까지 최소 여유 0.25% < MC 오차 0.7%). rev8 판정서 §8-후보ε("고정된 시드 성분을 `n`으로 나누지 마라 — 반복이 그 성분을 평균하지 않는다")가 새 게이트로 제안됐으나, 기전(반복해도 평균화되지 않는 공유/고정 성분을 표본 수로 나눠 SE를 인위적으로 줄임)이 이 항목과 동일하므로 **별도 게이트 번호를 매기지 않고 이 항목에 追記**한다(doc-steward 판단, `PROJECT_STATUS.md` "방법론 게이트" #130 追記로 동시 반영). 대응 `.../longctx_conflict/audit_qa_rev8_2026-09-10/VERDICT.md` §4-4·§8-후보ε, `PREREG_QA_REGRET_REV9_2026-09-10.md` §2.

169. ★★★**(2026-09-10, rev8, claims-auditor, GPU 0 — ★이 세션 최고 전이가치 ⓐ) 추정량의 이름을 등록하는 것은 추정량을 등록하는 것이 아니다 — 어느 배열의 범함수인지가 판정을 뒤집는다.** rev5 §6이 "4추정량(`pooled_p95`·`median`·`mean`·`trim10`)"이라고만 쓰고 어느 배열(축) 위에서 계산하는지 등록하지 않았다 — 저장소 기존 도구 `p7_analyze.itl95_estimators`는 혼합축(`pooled_p95`만 토큰축, 나머지는 요청별 `itl95`축)이었다. 같은 `Δ(d16,d54)` 셀에서 `median`이 축 P(등록, 풀링 토큰)에서는 **−0.2165**, 축 R(요청별)에서는 **+23.0220**로 **부호까지** 다르고, 캠페인의 유일한 등록 허가(`sign_agree=4`)가 축 R에서는 3쌍×3 N 전부 발화(9/9칸), 축 P에서는 0회(0/9칸) 발화했다. 실무 규칙: 추정량을 등록할 때 그 이름만이 아니라 "어느 배열의 원소에 적용하는 함수인가"를 문자로 못박아라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #149(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_rev8_2026-09-10/VERDICT.md` §0·§1-표A·§8-후보α.

170. ★★★**(2026-09-10, rev8, claims-auditor, GPU 0 — ★이 세션 최고 전이가치 ⓑ) 사전등록이 자기 예보 수치를 적어 두면 그 수치가 미등록 정의를 사후에 특정한다 — 결함이 아니라 방어 자산이다.** rev6 §3이 **제출 전에** 적어 둔 예보 12값이 축 P(rev8이 사후 등록한 정의)에서만 소수 4자리까지 정확히 재현되고, 축 R에서는 재현되지 않는다(`median` `Δ(d16,d54)`가 부호까지 반대) — 즉 사전등록 문서 자신이 뒤늦게 문면화될 정의를 이미 수치로 못박아 두고 있었다. 이 사실이 A1("사후 선택 아님")의 두 번째이자 가장 강한 근거였다. 실무 규칙: 미등록 자유도를 뒤늦게 문면화할 때, 그 정의가 기존에 적어 둔 예보·산출 수치와 정확히 일치하는지 대조하라 — 일치하면 사후 선택이 아니라 문면 결함의 정정이라는 독립 증거다. 대응 #150(신설). 상세 `.../audit_qa_rev8_2026-09-10/VERDICT.md` §0·§4-1(ii)·§8-후보β.

171. ★★★**(2026-09-10, rev8, claims-auditor, GPU 0 — ★이 세션 최고 전이가치 ⓒ) 분석 정의를 실행 중에 고쳐야 한다면, 그 수정이 "허가를 여는 쪽"인지 "닫는 쪽"인지를 수치로 먼저 보고하라.** rev8의 A1(축 P 등록)은 캠페인의 유일한 등록 허가(`sign_agree=4`)를 축 R 전면 발화(9/9칸)에서 축 P 최대 3/4(0/9칸)로 **닫는 쪽**을 골랐다 — 이것이 "자기 캠페인에 유리하게 사후 선택했다"는 의심에 대한 세 번째 독립 방어(이해상충 방향이 결론과 반대)였다. 실무 규칙: 실행 중(캠페인 진행 중) 분석 정의를 확정할 때는, 그 정의가 데이터 수집 계획과 무관함을 밝히는 것에 더해 **그 정의가 자기 결론에 유리한 방향인지 불리한 방향인지를 수치로 먼저 제시**하라 — 닫는 쪽(불리한 방향)이면 이해상충 방어가 성립하고, 여는 쪽(유리한 방향)이면 그 자체로 死因 후보가 된다. 대응 #151(신설). 상세 `.../audit_qa_rev8_2026-09-10/VERDICT.md` §0·§4-1(iii)·§8-후보γ.

172. ★★**(2026-09-10, rev9, claims-auditor 계산[rev8 §4-4]+메인 세션 등재, GPU 0) 정렬을 단언하는 괄호는 검사가 아니다 — 위반 시 처분과 함께 등록하라.** rev6 §1(a)가 괄호로 적어 둔 `m_low<m_high`(저모드가 미처치 바닥) 가정이 저장소 47셀 중 **33셀(70.2%)에서 최대 빈이 高모드**라 문자 그대로는 거짓이었다 — 값으로 정렬(swap)하는 현재 구현이 이를 해소하지만, 그 사실 자체를 등록하지 않으면 "정렬이 보장돼 있다"는 오해가 재발한다. 실무 규칙: 코드/문서가 괄호로 단언하는 정렬·순서 조건은 사전등록 시점에 저장소 원자료로 위반율을 계산해 함께 등록하라 — 단언만으로는 검사를 대체하지 못한다. 대응 #152(신설). 상세 `PREREG_QA_REGRET_REV9_2026-09-10.md` §1(c), `.../audit_qa_rev8_2026-09-10/VERDICT.md` §1-표C·§4-6(c).

173. ★★**(2026-09-10, rev8 erratum 1, claims-auditor 자기 정정, GPU 0) "보수적이니 유지"를 주장할 땐 보수성 배율을 판정 단위(SE 기준)로 계산하라 — 반폭÷SE는 `t`를 곱한 값이다.** rev8 §A3이 "등록형 반폭이 `σ_req`-free의 3.5–3.9배"라 썼으나 이는 **반폭÷SE의 단위 오류**(`t₃`가 곱해진 값)였다 — 옳은 SE 기준 배율은 1.06–1.22×(8개 중 7개), `median`@`Δ(d44,d54)`만 4.33×다. 실무 규칙: 두 SE(또는 두 CI 반폭)의 비율을 "보수성 배율"로 인용할 때, 그 비율이 SE 대 SE인지 CI 반폭 대 CI 반폭인지(후자는 자유도의 임계값이 곱해져 있음)를 명시하고, 판정에 실제로 쓰이는 단위(SE)로 환산해 보고하라. 대응 #153(신설). 상세 `PREREG_QA_REGRET_REV9_2026-09-10.md` §4-erratum1, `.../audit_qa_rev8_2026-09-10/VERDICT.md` §5-1·§4-4.

174. ★★**(2026-09-10, rev9 P3, claims-auditor 계산+메인 세션 등재, GPU 0) 결정 마진이 부트스트랩 Monte Carlo 오차보다 작으면 그 칸의 판정은 seed의 함수다.** 1시드 rung(λ=0.42) `Δ(d44,d54)`에서 등록식 대 공통-trace 진단의 `sign_agree` 허가까지 최소 여유가 `trim10` 반폭 0.442 대 효과 0.4409 = **0.25%**로, 부트스트랩 재실행 시의 MC 오차(`≈1/√(2B)≈0.7%`, `B=10000`)보다 **작다** — 즉 이 칸의 등록 판정은 부트스트랩 seed를 바꾸면 뒤집힐 수 있다. 실무 규칙: 등록 판정이 임계값에 얼마나 가까운지(마진)를 그 판정을 산출하는 절차 자체의 재현 오차(MC 오차 등)와 비교해, 마진이 그 오차보다 작으면 "판정이 확정적"이라고 쓰지 마라 — seed 의존성을 명시하라. 대응 #154(신설). 상세 `PREREG_QA_REGRET_REV9_2026-09-10.md` §2, `.../audit_qa_rev8_2026-09-10/VERDICT.md` §1-표G·H·§4-4.

175. ★★**(2026-09-10, rev9 P4, doc-steward 등재, GPU 0) "분석기가 등록 격자와 일치한다"는 등록 산출 전부가 구현됐다는 뜻이 아니다.** rev8까지 `registration_conformance`(격자·시드표·`N` 일치, 파일명 파서 mismatch 0)가 100% 통과했음에도, 등록 산출 9개 중 산출 7(런타임 매니페스트·`server_info` 동일성 보고)은 **미구현 상태로 남아 있었다** — rev9 P4가 뒤늦게 구현했다. 실무 규칙: 격자/시드/표본수 정합성 검사(conformance check)의 통과를 "사전등록이 요구한 산출물이 전부 나왔다"로 확대 해석하지 마라 — 산출물 목록을 별도로 대조하라. 대응 #155(신설). 상세 `PREREG_QA_REGRET_REV9_2026-09-10.md` §3, `.../audit_qa_rev8_2026-09-10/VERDICT.md` §4-6(e).

176. ★**(2026-09-10, rev8 §6, claims-auditor, GPU 0) 실행 중 관측을 사전등록에 적을 때의 봉인은 "n=1·판정 금지"가 아니라 "그 관측이 문제의 선택과 직교함을 수치로 보이는 것"이다.** rev8 §6이 라운드 1 첫 셀의 실행 중 관측(`u` 정의 불가·`pooled_p95` 요청-표집 반폭 108.2%)을 "n=1이므로 설계·성능 판정에 인용 금지"로만 봉인했으나, 감사(표 J)는 그것으로 충분하지 않다고 판정했다 — 실제 방어는 그 두 관측이 **축 선택(A1)과 구별 정보 0**임(둘 다 두 축에서 구성상 동일하거나 제3의 축의 함수)을 수치로 보인 것이었다. 실무 규칙: 사전등록 실행 중 관측을 기재할 때 "표본 크기가 작다"는 caveat만으로 오염 가능성을 봉인했다고 쓰지 말고, 그 관측이 문제되는 선택(설계 자유도)과 통계적으로 독립임을 별도로 논증하라. 대응 #156(신설). 상세 `.../audit_qa_rev8_2026-09-10/VERDICT.md` §1-표J·§4-5.

177. ★★★**(2026-09-10, 5차 세션, doc-steward, GPU 0 — 연구 도구 인프라 사실) 게이트의 "작동하는 절반"이 버전관리 밖에 있으면 그 게이트는 드리프트 탐지·재현이 불가능하다.** 게이트#118(규칙층 감사 등급 개편)의 실제 이행분은 `/scratch/ehmoon/whlee/.claude/agents/claims-auditor.md`(63→109줄, SHA-256 `47e800cf6b663752730c492137f06cab7ede58d29c38dea6f55211656835ae02` — **2026-09-11 doc-steward 追記**: 경로 1줄 정정[존재하지 않는 `workspace/engine-port/reports/CONSENSUS.md` → `reports/CONSENSUS.md`], 규칙 내용 불변. 새 SHA-256 = `e7c2dedfe53527a84a0990c50607135d9ba4200d85a151f919aa7f81e7ed93b8`)에 있는데, 그 파일이 속한 워크스페이스 루트(`/scratch/ehmoon/whlee`)는 **git 저장소가 아니다**(`.git`이 빈 디렉터리, `git status` → `fatal: not a git repository`) — 이 프로젝트(`prefill-layer-alloc`)의 오늘 커밋 `d869751`·`e2c2ba1`(둘 다 "규칙층 감사 규율 개편(게이트 #118)"을 언급)에 **이 파일 자체는 들어갈 수 없었다**(별도 워크스페이스). 이것은 **교훈 항목97**("게이트 등재돼도 도구가 안 고치면 재발")의 **뒷면**이다 — 이번엔 도구가 실제로 고쳐졌는데 그 수정이 기록(버전관리)에 없다. 실무 규칙: 감사·게이트 도구 파일을 프로젝트 정본에서 참조할 때는 그 파일이 실제로 버전관리 대상인지 확인하고, 아니라면 (i) 정본에 경로+체크섬을 박아 드리프트를 탐지 가능하게 하고 (ii) 근본 해법(그 파일을 대상 저장소로 편입할지)을 사용자에게 명시적으로 위임하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #157(신설). 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-10, 5차 세션). ★追記(2026-09-12(2), doc-steward, GPU 0, 커밋 `4027257`) — 이 게이트가 지적한 문제 자체가 **완료**됐다: `.claude/agents/*.md`(7)·`.claude/skills/*/SKILL.md`(3)·루트 `CLAUDE.md`, 총 11개 추적 사본을 inner repo `tools/claude/`로 이관해 버전관리 안에 넣었다(동기화·검증 스크립트 + 해시 매니페스트 + 변이 테스트 10케이스 전부 통과). `claims-auditor.md`·`git-committer.md`·`CLAUDE.md` 3개 도구 파일이 이제 커밋으로 추적된다 — 앞으로는 개별 SHA-256 대신 `tools/claude/claude_tools.manifest.sha256` + 커밋 해시를 인용한다. 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-12(2)) A 항목, `tools/claude/README.md`.

178. ★★★**(2026-09-11, claims-auditor 결과 감사[`audit_qa_result_2026-09-11/VERDICT.md`], GPU 0) 절(§)을 폐기할 때 그 절을 입력으로 쓰는 산출 목록 항목이 고아로 남을 수 있다 — 폐기는 산출 목록까지 전파 확인해야 한다.** `PREREG_QA_REGRET_2026-09-10.md`(rev5) §0이 rev2 §2.4(포락선 정의)를 명시적으로 폐기했는데, rev5 §6의 산출 목록 8행("내부 rung LOO 자기진단")은 바로 그 폐기된 §2.4를 보간 기저로 요구하는 산출이었다 — 이 불일치가 그 뒤 감사 3회(rev6·rev8·이번 결과 감사 이전)를 통과했다. 실무 규칙: 사전등록 개정에서 절을 폐기할 때는 그 절을 입력(정의역·기저)으로 쓰는 다른 절(특히 산출/딜리버러블 목록)을 전수 대조하라 — 교훈 항목89("삭제는 조건 등록이 아니라서 grep에 안 잡힌다")의 산출-목록 판본. 대응 `PROJECT_STATUS.md` "방법론 게이트" #158(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qa_result_2026-09-11/VERDICT.md` §6·§11(G-a).

179. ★★★**(2026-09-11, claims-auditor 결과 감사, GPU 0) 결과 문서의 요약 표가 본문 절과 다른 수를 실을 수 있다 — 요약 표는 본문에서 기계적으로 파생시키거나 교차 대조 자기점검을 넣어라.** `RESULT_QA_REGRET_2026-09-11.md` §15 #1이 `σ_req`-free `Δ(d44,d54)`를 "6칸(1·1·2·2·2·3)"으로 요약했으나 §6.3 본문(옳음)은 **8칸(1·1·2·1·2·2·3·3)**을 싣고 있었다(D1) — 같은 문서 안에서 요약과 본문이 갈렸다. 실무 규칙: 결과 문서의 요약/헤드라인 표는 손으로 다시 세지 말고 본문 표에서 스크립트로 파생하거나, 최소한 개수·합계 일치를 자기점검 항목으로 등록하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #159(신설). 상세 `.../audit_qa_result_2026-09-11/VERDICT.md` §7(D1)·§11(G-b).

180. ★★★**(2026-09-11, claims-auditor 결과 감사, GPU 0) 인용 금지를 문자 그대로 승계해 놓고 같은 문서의 다른 절이 그 금지 대상을 "참인 주장"으로 재긍정할 수 있다 — 승계 목록과 본문 주장의 술어 대조가 필요하다(게이트#9의 18번째 재발).** `RESULT_QA_REGRET_2026-09-11.md` §16이 rev8 6-7("`gap<4ms` 0건은 측정 결과가 아니라 항등식이다")을 문자 그대로 승계해 실어 두고도, §15 #5는 같은 항등식을 "작동하는 주장 … 참"이라고 서술해 자기모순을 냈다(D3). 실무 규칙: 문서 말미에 인용 금지 목록을 문자 승계하는 것과 별개로, 본문 각 절이 그 금지 대상과 같은 명제를 긍정형으로 재진술하고 있지 않은지 술어 단위로 대조하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #160(신설). 상세 `.../audit_qa_result_2026-09-11/VERDICT.md` §7(D3)·§11(G-c). ★追記(2026-09-11(2), Q-B′ 감사 G-δ 사례): 코드의 금지 산출 선언도 실제 출력과 어긋날 수 있다 — `qb_forecast.py`:482의 `does_not_produce`가 `Δ` 부호 진술을 명시적으로 금지했는데도 같은 파일 :624–630의 `C_sign_pattern`이 `delta_mean`(그 금지된 부호)을 산출했다(초안 D1). 대응 `PROJECT_STATUS.md` 게이트#160 追記. 상세 `audit_qb_rules_2026-09-11/VERDICT.md` §3(a) D1.

181. ★★**(2026-09-11, 메인 세션 발의 + doc-steward 등재, GPU 0) 요약에 쓴 통계량의 출처 표본이 요약이 주장하는 전체 표본이 아니라 부분(예: 라운드 1개)일 수 있다 — "전 라운드에서 재현된다"는 서술과 원자료를 직접 대조해야 드러난다.** `RESULT_QA_REGRET` §13.2가 인용한 `1.958×`는 네 독법(`split_fired` 1.9683·`f_time` 1.9865·arm평균 1.9486/1.9601) 중 **어디에서도 재현되지 않았고**(D2), 그 수치는 실제로는 4라운드 중 **라운드 1 단독** 값이었다 — "4 라운드 전부 재현"이라는 서술은 거짓이었다. 게이트#159(G-b, 요약 표 vs 본문 수치 불일치)와 인접하지만 판정 대상이 다르다: G-b는 **개수**(칸 수)가 갈리는 사례, 이 게이트는 **출처 표본**(전체 vs 부분)이 갈리는 사례다. 실무 규칙: 요약 통계가 "N 라운드/셀 전부에서 재현"이라고 주장할 때는 그 통계를 산출한 원 표본 크기와 식별자(어느 라운드/셀)를 병기하고, 부분 표본 값을 전체 대표값처럼 인용하지 마라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #161(신설). 상세 `.../RESULT_QA_REGRET_2026-09-11.md` §13.2, `.../audit_qa_result_2026-09-11/VERDICT.md` §7(D2). ★追記(2026-09-11(2), Q-B′ 감사 G-ε 사례): 같은 실패 형태가 재발했다 — `PREREG_QB_LOOPGAIN_2026-09-11.md` 초안 §3.6 표(ΔE/ρ/U 회귀)는 계산기에도 JSON에도 없었고, 표 안에서조차 ΔE 행은 풀링 gap 정의로·ρ 행은 셀평균 gap 정의로 따로 재현되는 등 정의가 섞여 있었다(D4). 대응 `PROJECT_STATUS.md` 게이트#159 追記. 상세 `audit_qb_rules_2026-09-11/VERDICT.md` §3(a) D4.

182. ★★★**(2026-09-11, doc-steward, GPU 0 — 정본 관리 절차 사실, `PROJECT_STATUS.md` 게이트#162 등재 처리) 같은 게이트 항목이 저장소 정본 문서 한 곳 안에서도 서로 다른 세 위치(헤더 블록 서술·"다음 실험 gate" 표 행·번호매김 열거)에 표현될 수 있고, 그중 번호매김 열거만이 canonical이어야 한다.** 전문·근거는 `PROJECT_STATUS.md` "방법론 게이트" #162(2026-09-11, doc-steward가 #118–157이 헤더 블록·표 행에서는 계속 인용되면서도 번호매김 열거에는 누락돼 있던 것을 발견·백필). 직전 핸드오프 열린 항목5가 "새 분석 결론이 아니므로 CONSENSUS rev를 올리지 않는다 — 필요 시 다음 CONSENSUS.md 개정에서 항목182 후보로 재평가"로 보류했던 것을, 이번 rev65(Q-B′ 등재로 이미 개정 중)에서 그 조건이 충족됐다고 판단해 등재 처리한다(새 측정·새 감사 없음, 문서 아키텍처 사실의 이관일 뿐). 대응 `PROJECT_STATUS.md` "방법론 게이트" #162.

183. ★★★**(2026-09-11, claims-auditor, Q-B′ 규칙층+결과 감사, GPU 0) 분해 성분을 그 성분의 대수적 주항으로 회귀한 R²는 "정보 내용"의 증거가 아니라 항등식 잔차의 크기다 — 게이트#9 계열 19번째 재발.** `K@D`를 `ΔE×(μ1_D−μ0_D)`로 적합한 R²=0.997은 `K@D ≡ ΔE·gap_D + (인구 합성항)`인 회계 항등식의 잔차(인구항 중앙 −0.132ms)가 작다는 것만 잰다 — "`E`가 `ρ`의 재진술이 아니다"의 실제 근거는 ρ-대리 R²=0.529·corr(ΔE,Δρ)=0.667(36쌍)뿐이다. 실무 규칙: 분해 성분의 "설명력"을 주장하려면 그 회귀가 항등식의 대수적 주항을 포함하는지 먼저 확인하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #163(신설). 상세 `workspace/engine-port/results/longctx_conflict/audit_qb_rules_2026-09-11/VERDICT.md` §1.1(D3)·§5.2(QB-12).

184. ★★★**(2026-09-11, claims-auditor, GPU 0) 비고유(경로 의존) 분해에서 경로 지정의 방향 귀결은 값과 무관하게 대수로 정해질 수 있다(G-β+G-γ 병합).** 지정 전에 그 방향을 계산해 공개하고, 경로 차를 "외삽" 탓으로 돌리기 전에 두 경로가 모두 지지되는 거친 층에서도 그 차이가 남는지 확인하라. Q-B′에서 `I<0`이면 `G_cf>G_sf` ⇔ `Δ<0`이 대수적으로 성립하고, 외삽이 전혀 없는 e-only 조건화에서도 `G` 중앙값이 cf 0.815/sf 0.516으로 갈린다(차이는 상호작용에서 옴). 대응 `PROJECT_STATUS.md` "방법론 게이트" #164(신설). 상세 `.../audit_qb_rules_2026-09-11/VERDICT.md` §2.1(#11)·§2.2(A2)·§3(a)(3).

185. ★★★**(2026-09-11, claims-auditor, GPU 0) 층을 세분하는 강건성·반전 시험은 지지 결손으로 채움 규칙의 산물을 "민감도"로 보고하게 할 수 있다.** 층 세분화 시험은 off-support 질량과 같은 층의 원자료 분포를 함께 보고하라. Q-B′ 감사가 (e,b)층에 토큰 위치 3분위를 추가하자 d16 λ=0.09 A 3칸에서 `K@D`가 65.9–73.6% 움직였으나, 노출 ITL 자체는 위치와 무관(d16 42.3/—/43.3ms)해 이 "반전"은 해당 3분위 노출 토큰 0개가 만든 채움 산물이었다(가짜 반전으로 판정, 死因 후보에서 제외). 대응 `PROJECT_STATUS.md` "방법론 게이트" #165(신설). 상세 `.../audit_qb_rules_2026-09-11/VERDICT.md` §2.2(A6)·§4.4.

186. ★★★**(2026-09-11, claims-auditor, GPU 0) 인계된 질문의 정의가 항등식으로 소진되면 그 "정식 판본"은 같은 질문이 아니라 다른 질문이다 — 개명하고 원 질문의 소진을 등재 문장에 명시하라.** 원 Q-B(SM-split 액추에이터 자기상쇄 루프 이득, 프로브 C 교락 14.953×/23.713×)는 Little 항등식(도착 비×체류 비)으로 정확히 분해됐고, 핸드오프가 요구한 공통-λ 설계는 원 교락의 도착 채널 자체를 구조적으로 끈다 — 남는 비자명 내용(평균 ITL 차의 합성 표준화 분해)을 **Q-B′**로 개명해 등재한다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #166(신설). 상세 `.../audit_qb_rules_2026-09-11/VERDICT.md` §3(c)·§5.2(QB-15).

187. ★★★**(2026-09-11, `r2_correctness` 트랙, claims-auditor 결과 감사, GPU 0, G-1) 진단 층으로 강등해도 그 층은 주장 스코프에서 빠지지 않는다.** 동시 부하(C) 층이 층 단위 귀무대조 실패(L1-L2 4/32≠0)로 이미 진단 전용 강등됐지만, 같은 조건을 요청 단위로 적용하면 C01·C10·C19(3/32)에서 L1=L2≠TD1=TD2 arm-분리 불일치가 발화한다 — 등록 판정의 死因은 아니나(등록 범위 밖), PASS 문장의 스코프를 "통과한 층(S/O)"으로 한정해야 하는 사유다. 기존 #17(모든 보고 블록에 게이트를 걸어라, 수치 누출)과 인접하나 이 항목은 판정 라벨의 스코프 누출이라 구분. 대응 `PROJECT_STATUS.md` "방법론 게이트" #167(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_r2corr_2026-09-11/VERDICT.md` §1.7·§6(G-1).

188. ★★★**(2026-09-11, `r2_correctness` 트랙, claims-auditor, GPU 0, G-2) 같은 이름의 텔레메트리 필드가 arm마다 다른 술어로 채워질 수 있다.** FixedPolicy(legacy)는 `true_dual_worker_runtime is None`에서 단락돼 `safe`를 상수 True로 기록하고, true-dual은 `arbiter.safe_to_switch()`로 실제 CUDA 이벤트를 query한다 — 같은 필드(`unsafe_decisions` 0 대 30)가 "arm 간 거동 차이"를 뜻하지 않는다(60/60이 target=current=44인 no-op). 실무 규칙: 두 arm의 텔레메트리 필드를 비교하기 전에 같은 술어가 양쪽에서 실제로 평가되는지 코드로 확인하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #168(신설). 상세 `.../audit_r2corr_2026-09-11/VERDICT.md` §3.2·§6(G-2).

189. ★★★**(2026-09-11, `r2_correctness` 트랙, claims-auditor, GPU 0, G-4) 워커 경로를 탔다는 것(태스크 카운터 증가)은 동시 실행의 증거가 아니다.** job 907100의 O4(Δprefill/Δdecode 기대값 일치)가 충족됐지만, 벽시계 host-worker 중첩을 복원하면 S 층 0.000s, O 층 13.5/19.4ms(절단·수명 분모로 하한)뿐이었다. 실무 규칙: 동시성은 태스크 카운터가 아니라 중첩 시간과 경합 기회 수로 적어라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #169(신설). 상세 `.../audit_r2corr_2026-09-11/VERDICT.md` §1.5·§6(G-4).

190. ★★★**(2026-09-12, `r2_correctness` 트랙, X1 사전등록 규칙층 감사, claims-auditor, GPU 0) 양성대조의 "교란됨" 판정은 상위 API가 보고하는 근사값이 아니라 커널이 실제로 쓰는 granularity로 해야 한다 — 게이트#9 계열 스무 번째 재발.** X1 rev1의 pre-flight(`x1_preflight_splits.py`)는 `get_num_kv_splits_triton`이 돌려주는 행별 split 수만 비교했으나, 실제 축약 구간은 커널 안에서 `_MIN_BLOCK_KV=32`로 한 번 더 양자화된다(`kv_len_per_split = cdiv(cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV)*MIN_BLOCK_KV`, `decode_attention.py:35,98,553`) — split 수가 달라도 이 값이 같으면 결과는 비트 단위로 같다. rev1의 핵심 수치("강제 6 ⇒ 24/24 교란, 무교란 0")는 거짓이었고 실효값은 **18/24 교란·72/96 unit-pair, 무교란 6/24**였다(무교란 6개가 하필 4-gram≤0.04 비복사형 7개 중 6개). 도구 자신의 docstring이 선언한 목적("does the planned perturbation actually change the decode attention reduction")을 자기 코드가 달성하지 못한 사례로, de-confound 교훈 9의 변종이다(gate #40이 "게이트#9 계열 열 번째 재발", gate #163이 "19번째 재발"이었던 것과 같은 형태로 새 게이트 번호를 받는다). 실무 규칙: 양성대조·항등식 검출 도구를 설계할 때는 API가 노출하는 파라미터가 아니라 그 파라미터가 실제로 소비되는 최종 계산(커널 내부 양자화·타일링 등)까지 추적해 "교란됨"을 정의하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #170(신설). 상세 `workspace/engine-port/results/r2_correctness/x1_prereg/VERDICT_x1_rules_2026-09-12.md` §1(a)·§6(D1).

191. ★★★**(2026-09-12, `r2_correctness` 트랙, X1 사전등록 rev2 설계 + claims-auditor 규칙층 감사, GPU 0) 교란 노브를 도입하는 실험은 그 교란과 무관한 배경 축(엔진 소스/커밋 등)을 이전 참조 실행과 고정해 드리프트를 통제하라 — 노브 하나만 진짜로 바뀌게 하라.** X1 rev1은 새 교란(decode KV-split 강제 고정)을 env var와 CLI arg 두 경로로 동시에 주입했다(claims-auditor 제1원칙 confound 카탈로그 #10 "변수 동시 변경" 해당). 실효 기준으로 두 노브의 한계 기여 차이는 단 1/24 단위(S05)뿐이었으나, env var는 CLI arg만큼 관측 가능성이 보장되지 않아(자동 `SAME_ACROSS_BOOTS` 검사 대상이 아님) 원인 귀속을 흐린다. rev2는 (i) env var를 버리고 CLI 인자 하나만 쓰고, (ii) 그와 별개로 엔진 소스를 이전 GO 판정(job 907100)이 돈 정확한 커밋(`38c1aca`, 8/8 해시 확인)으로 되돌린 뒤 새 교란을 도입해, 교란 효과와 "엔진이 907100 이후 드리프트했다"는 효과가 뒤섞이지 않게 했다. 실무 규칙: 새 교란을 도입하는 실험을 설계할 때는 (a) 교란 자체는 관측 가능한 단일 노브로 주입하고, (b) 그 교란과 무관한 배경 축(엔진 소스/커밋·설정 등)은 비교 대상이 되는 이전 참조 실행과 명시적으로 고정하라 — 그러지 않으면 "무엇이 바뀌어서 결과가 달라졌는가"를 사후에 분해할 수 없다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #171(신설). 상세 `workspace/engine-port/results/r2_correctness/x1_prereg/VERDICT_x1_rules_2026-09-12.md` §1(d)·§6(D4)·§8.

192. ★★★**(2026-09-12(3), `r2_correctness` 트랙, X1 결과 감사[job 907456], claims-auditor, GPU 0.154 GPU-h, G-X1-1 — 교훈 9 계열의 3번째 층) 양성대조의 도달 범위는 "비교 단위 지시함수"가 아니라 "교란이 실제로 걸린 계산 스텝/토큰의 분포"로 등록하라.** 같은 양에서 granularity 오류가 세 번 일어났다: rev1은 행별 split 수(틀림) → 항목190/게이트#170(1단 감사)이 `kv_len_per_split`로 교정(옳음) → **rev2, 그리고 그 교정을 지시한 claims-auditor의 D1 자신이 "any-step 지시함수"에 머물러 단위 기준 24/24를 보고**(실제 decode 스텝 커버리지 1,142/1,384 = 82.5%, 최악 단위 S00 5/63). 검출력 배분이 여전히 숨었다. 자기 적용: 이 결함의 출처는 claims-auditor 자신의 1단 판정서 D1이다 — 처방자가 같은 층에서 다시 미끄러졌다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #172(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_x1_2026-09-12/VERDICT.md` §11(G-X1-1).

193. ★★★**(2026-09-12(3), `r2_correctness` 트랙, X1 결과 감사, claims-auditor, GPU 0.154 GPU-h, G-X1-2 — 게이트#1·#114·#166 확장) 양성대조가 게이트가 인증하려는 운영점 위에 떨어졌는지 확인하고, 떨어지지 않았으면 "그 운영점에서는 미보정"을 등록 문안에 넣어라.** X1의 교란은 D44 resident 비교 계산 **0개**에 떨어졌다(prefill은 구성상 미교란, O 층 background 행은 bs=2 구간에서 비트 동일, bs=1 교란 구간[112/159 step, D44 상주]에서는 0/32로 뒤집히지 않음). 창 안에 그 파티션이 있었다는 것과 *교란이 그 파티션 위 계산에 실제로 닿았다*는 것은 다른 명제다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #173(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_x1_2026-09-12/VERDICT.md` §2.4·§11(G-X1-2).

194. ★★★**(2026-09-12(3), `r2_correctness` 트랙, X1 결과 감사, claims-auditor, GPU 0.154 GPU-h, G-X1-3, 신설) 등가류 "불일치 단위 수"는 불일치 총량이 아니다 — Σ(등가류−1) 또는 분할 전체를 병기하라.** X1의 C 층에서 불일치 단위 수는 907100의 8에서 6으로 줄었으나, 32단위 합 **Σ(등가류 수−1)은 10→10으로 불변**이었고 일부 단위(C00·C16)는 3류→**4류**로 오히려 더 갈렸다(L-L 불일치도 4→5로 증가). 단위 수만 보면 "교란이 불일치를 줄였다"는 반대 결론이 나온다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #174(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_x1_2026-09-12/VERDICT.md` §3.3·§11(G-X1-3).

195. ★★★**(2026-09-12(3), `r2_correctness` 트랙, X1 결과 감사, claims-auditor, GPU 0.154 GPU-h, G-X1-4 — 게이트#80 인접, 신설) provenance 보강을 교란 arm에만 넣으면 비대칭 기록이 되어 baseline 전제를 사후 검증 불가로 만든다.** X1 sbatch는 env var 덤프를 신설했으나 907100(baseline)에는 없어, baseline에서 `SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS`가 unset이었다는 것을 아티팩트로 증명할 수 없다(X1P-8). 실무 규칙: 보강 항목은 기준 arm에도 (재실행 없이 가능한 범위에서) 소급 기록하거나, "그 항목은 baseline에서 검증 불가"를 등록 문서에 명시하라. 뒤집힘의 존재 귀속 자체는 바뀌지 않으나 사전등록 교란표의 전제는 바뀔 수 있다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #175(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_x1_2026-09-12/VERDICT.md` §1.6·§11(G-X1-4).

196. ★★★**(2026-09-12(3), `r2_correctness` 트랙, X1 결과 감사, claims-auditor, GPU 0.154 GPU-h, G-X1-5 — 긍정 사례, 게이트#1의 처치 측 적용) 교란 노브 자신에 대해 "target이 아니라 realized"를 요구하라.** X1은 (a) server args 덤프 + `SAME_ACROSS_BOOTS` 검사, (b) cudagraph capture 메모리 변화(5/5 boot에서 `mem usage` 0.73→0.65 GB, `avail mem` 13.32→13.40 GB, 부호·차수가 `max_kv_splits` 8→2 축소와 정합) 두 채널로 이를 충족했다(정성적 실현 확인, 닫힌 형태 추정과 배수 2 불일치는 미해소). 앞으로 수치 구성 교란은 이 2채널 확인을 사전등록 항목으로 넣는다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #176(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_x1_2026-09-12/VERDICT.md` §5.1·§11(G-X1-5).

197. ★★★**(2026-09-12(4), Claim E 컨트롤러 코드, engine-porter 구현 + doc-steward 등재, GPU 0) 산문 사양의 두 조항(케이던스·즉시성)을 한 술어로 합치면 한쪽이 조용히 죽는다.** 2026-09-12(2) 시점의 `evaluation_due()`는 로드맵 `:976`(즉시 safe-boundary upshift)을 `stabilize`의 평가 분기 안에서만 계산해, 사실상 `:975`(정상 케이던스 `max(4 iterations, 100ms)`)가 먼저 충족돼야만 `:976`을 볼 수 있었다 — "즉시"가 최악 한 epoch까지 늦어졌다(2026-09-12(2)가 "새로 생긴 긴장 2건" 중 (1)로 등재). 수리는 `_live_underprediction`(ITL p95>SLO 또는 KV/running 점유≥85%)을 단일 정의원 헬퍼로 추출해 `evaluation_due`를 `bucket_changed or _live_underprediction(snapshot) or _cadence_due(snapshot)`의 **독립 disjunct 셋**으로 재조립하는 것이었다. 실무 규칙: 산문 사양이 "또는"으로 묶은 두 조항을 구현이 "그리고" 관계로(또는 한쪽을 다른 쪽의 전제 조건으로) 합성하면, 그 위반은 단위 테스트로는 드러나지 않고 반응 지연 같은 시간 단위 회귀로만 드러난다 — 각 조항을 독립된 정의원 헬퍼로 쪼개 disjunct로 조립하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #177(신설). 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-12(4)) 구현 상세 3항, `workspace/engine-port/src/multiplex/controller.py:151-166,168-179,196-216`.

198. ★★★**(2026-09-12(4), Claim E 컨트롤러 코드, engine-porter 구현 + doc-steward 등재, GPU 0) 긴급 경로를 추가할 때 그 경로가 다른 카운터의 시간 단위를 바꾸지 않는지 확인하라.** 게이트#177의 수리(즉시성 회복)만 단독으로 넣으면 overload streak 증가 카운터가 케이던스 epoch이 아니라 **iteration마다** 증가해, 로드맵 `:979`의 "2 epochs 지속"(기본 케이던스에서 ≥400ms)이 실질적으로 "2 iterations"(≈27–85ms)로 조용히 재정의됐을 것이다 — admission 제한은 이 프로젝트에서 TTFT 폭발을 일으키는 실측 레버(HE0: decode 굶김→ITL↑→batch 정체→admission 차단→TTFT 폭발)이므로 이 축소는 보수적 오차가 아니라 위험 방향 오차다. 수리는 overload streak 증가를 별도 epoch 마커(`last_overload_epoch_s/_iteration`)로 게이팅해 케이던스 epoch당 최대 1회로 제한한 것이었다(게이트#177 수리의 필수 동반 수리). 실무 규칙: 이벤트 기반 즉시 반응 경로를 케이던스 위에 추가할 때는, 그 경로가 우회하는 케이던스에 묶여 있던 다른 카운터(스트릭·재시도·백오프 등)를 함께 감사해 그 카운터의 "단위 시간"이 조용히 축소되지 않았는지 확인하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #178(신설). 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-12(4)) 구현 상세 4항, `workspace/engine-port/src/multiplex/controller.py:130-140[주석],181-194,311-326`.

199. ★★★**(2026-09-12(4), Claim E 컨트롤러 코드, engine-porter 구현 + doc-steward 등재, GPU 0) 미구현 절을 산문에 남겨 두면 구현된 것처럼 인용된다 — `bucket_changed`/"or bucket change" 사례.** 로드맵 `:975` "evaluate every `max(4 decode iterations, 100 ms)` **or bucket change**"의 후반절은 파라미터(`bucket_changed`)가 API·테스트에 존재하고 관련 테스트가 통과함에도, 서빙 경로(`_r2_decide_idx`, `multiplexing_mixin.py:436-440`)가 이 인자를 **한 번도 넘기지 않고**, `src/multiplex`에 bucket 정의 자체가 없어 서빙 iteration 전부에서 `False`로 고정된 채 **미구현**이다. 파라미터를 지우면 "이 절이 미구현"이라는 사실 자체가 코드에서 사라지므로, 수리는 삭제가 아니라 `stabilize` docstring에 미구현임을 명시적으로 박는 것이었다. 실무 규칙: API 파라미터가 존재하고 관련 테스트가 통과한다는 것은 그 파라미터가 서빙 경로에서 실제로 채워진다는 증거가 아니다 — 로드맵/논문이 그 절을 구현된 것으로 인용하기 전에 실제 호출부가 그 인자를 전달하는지 grep으로 확인하고, 미구현이면 파라미터를 지우는 대신 "미구현"을 코드·문서 양쪽에 명시적으로 남겨라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #179(신설). 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-12(4)) 구현 상세 6항, `workspace/engine-port/src/multiplex/controller.py:249-262`, `multiplexing_mixin.py:436-440`.

200. ★★★**(2026-09-12(5), B3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-B3-1 — 교훈 53·85 계열) 직전 회차의 허위-0 수리를 새 스크립트에 옮길 때는 granularity를 재도출하라.** X1 감사 D8의 "gen 파일 4개 미만이면 NOT-RUN" 가드를 B3의 `c_tier_null_control.py`가 **파일 존재**로 그대로 복제해, 한 boot의 `phase_c`가 빈 리스트(레코드 결손)인 경우 허위 0이 재발한다. 수리는 국소적이었고 결함이 한 층 아래(파일 수준→레코드 수준)로 이동했을 뿐이다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #180(신설). 상세 `workspace/engine-port/results/r2_correctness/b3_prereg/VERDICT_b3_rules_2026-09-12.md` §9(D1)·§12(G-B3-1).

201. ★★★**(2026-09-12(5), B3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-B3-2 — 교훈 9의 또 한 층) selftest는 핵심 추정량의 *정의*(이름-모양 배선)를 assert해야 한다.** B3의 selftest는 `shape_of()`(어느 분할이 2-2인가)는 검사하지만 `report()`의 `named` dict(그 모양에 arm/parity 등 이름을 붙이는 매핑)는 검사하지 않아, 이름 배선을 뒤바꾼 변이(`M2`)가 selftest를 통과하면서 907100에서 결과 수치 E4를 3 대신 0으로 출력한다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #181(신설). 상세 `.../b3_prereg/VERDICT_b3_rules_2026-09-12.md` §5·§9(D5)·§12(G-B3-2).

202. ★★★**(2026-09-12(5), B3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-B3-3 — 게이트#18 인접) 귀무대조의 문턱은 그 귀무에서의 발화 확률과 함께 등록하라.** B3의 F4 문턱 "E4≥2"는 position 구조가 전무한 균등 귀무(1/3)에서도 n_22=4에서 40.7%(n_22=3에서 25.9%)로 발화하며, 그 분기의 결론은 하필 기존 관측을 은퇴시키는 쪽이다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #182(신설). 상세 `.../b3_prereg/VERDICT_b3_rules_2026-09-12.md` §2(R3)·§4·§12(G-B3-3).

203. ★★★**(2026-09-12(5), B3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-B3-4, 신설) 공허 수량자가 arm에 따라 verdict 라벨을 바꿀 수 있다.** `r2_correctness_check.py:471`의 `s_ref_ok = all(... for combinations(l_boots,2))`가 `l_boots=[]`(TD-only)에서 공허 참이 돼, 같은 물리적 사건이 `L L L L`=`NO_VERDICT_INFRA` / `TD TD TD TD`=`VERDICT FAIL`로 다르게 기록된다(S 토큰 1개 섭동으로 실증). 대응 `PROJECT_STATUS.md` "방법론 게이트" #183(신설). 상세 `.../b3_prereg/VERDICT_b3_rules_2026-09-12.md` §6·§9(D4)·§12(G-B3-4).

204. ★★★**(2026-09-12(5), B3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-B3-5, 자기 적용 — 게이트#113 계열) 감사자의 "유일한 값싼 길" 처방은 그 자신이 사전등록 심사를 받기 전까지는 설계 권고가 아니다.** X1 결과 감사 §12-1이 B3를 "F3을 해석 가능하게 만드는 유일한 값싼 길"로 지목했으나, 그 처방 자체가 사전등록되자 (i) 조건부 균등 귀무가 이미 GPU 0으로 정본에 존재했다는 것 (ii) 분모가 둘(L·TD)이고 결합 규칙이 없다는 것 (iii) 동일-arm 설계가 가설 A·B를 동시에 지워 구별 불가하게 만든다는 것, 이 셋을 놓쳤다. 같은 판정서 §12-2는 별도로 사실과 다른 "n≥4 충족" 주장(위 rev70 정정1)을 담았다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #184(신설). 상세 `.../b3_prereg/VERDICT_b3_rules_2026-09-12.md` §8·§12(G-B3-5).

205. ★★★**(2026-09-12(5), OS 사전등록 규칙층 감사, claims-auditor, GPU 0, G-OS-1 — 게이트#110의 실패 사례) 직전 판정서의 코드 사실은 그 사실이 참이었던 트리 상태와 함께 인용하라.** B3 §10/R10의 "핀해도 값은 어차피 같다"는 `HEAD` vs `38c1aca` 비교에서만 참이었는데, OS가 이를 트리 무관 상수로 승계한 사이 작업 트리에 `dual_worker.py` +172줄(true-dual hot loop 변경)이 미커밋으로 들어와 명제가 거짓이 됐다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #185(신설). 상세 `workspace/engine-port/results/r2_correctness/os_prereg/VERDICT_os_rules_2026-09-12.md` §9(D2)·§12(G-OS-1).

206. ★★★**(2026-09-12(5), OS 사전등록 규칙층 감사, claims-auditor, GPU 0, G-OS-2 — 게이트#113 계열) "소스를 핀하라"는 처방은 미커밋 작업의 존재를 확인한 뒤에만 실행 가능하다.** `git checkout <ref> -- <path>`는 unstaged 변경을 reflog 없이 파괴한다 — OS 등록을 그대로 실행했다면 미커밋 A1/A2 작업이 사라졌을 것이다. 엔진 소스 핀을 요구하는 사전등록은 "핀 대상 경로에 미커밋 변경이 있으면 먼저 커밋/stash하라"를 명령문으로 넣어야 한다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #186(신설). 상세 `.../os_prereg/VERDICT_os_rules_2026-09-12.md` §9(D1)·§12(G-OS-2).

207. ★★★**(2026-09-12(5), OS 사전등록 규칙층 감사, claims-auditor, GPU 0, G-OS-3 — 게이트#172 인접) 교락 해소 설계는 '깨는 교락'만이 아니라 '새로 만드는 교락'을 열거해야 한다.** `L TD TD L`은 arm 경계를 `{1,4}|{2,3}`으로 옮기는데, 그 모양은 동시에 "외곽-중앙" 위치 구조라 새 교락이 생긴다 — 세 개의 2-2 모양에 세 개의 물리적 해석을 1:1로 붙이는 것은 "위치 구조 후보가 셋뿐"이라는 미등록 가정이었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #187(신설). 상세 `.../os_prereg/VERDICT_os_rules_2026-09-12.md` §3(3)·§12(G-OS-3).

208. ★★★**(2026-09-12(5), OS 사전등록 규칙층 감사, claims-auditor, GPU 0, G-OS-4, 신설) 사후 선택된 단위의 사전등록 재현은 재현 대상 자신의 귀무 확률과 선택에서 배제된 반대 증거 단위를 함께 등록해야 한다.** OS의 F3(초점 3단위 재현)은 정당한 설계이지만, 재현 대상인 907100의 관측 자신이 균등 귀무에서 P=1/3인 사건이고 초점 선택이 arm-비지지 유일 단위(C24)를 배제한다는 사실을 등록하지 않으면 재현 성공이 실제보다 9–30배 강해 보인다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #188(신설). 상세 `.../os_prereg/VERDICT_os_rules_2026-09-12.md` §5.3(D7)·§12(G-OS-4).

209. ★★★**(2026-09-12(5), OS 사전등록 규칙층 감사, claims-auditor, GPU 0, G-OS-5 — 긍정 사례) "구성상 게이트가 도는가"는 논증하지 말고 판정 규칙을 그 구성으로 실제 실행해서 보여라.** OS의 "혼합-arm 순서라 checker 전 경로가 돈다"는 주장은 907100 아티팩트에 `boots.txt="L1 TD1 TD2 L2"`만 부여해 무수정 checker를 돌려 `VERDICT PASS`로 실제 확인됐다 — B3의 같은 자리 주장은 실행해 보니 부분적으로 틀렸었다(항목203)와 대조된다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #189(신설). 상세 `.../os_prereg/VERDICT_os_rules_2026-09-12.md` §4(a)·§12(G-OS-5).

210. ★★★**(2026-09-13, X3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-X3-1 — 게이트 #1의 3번째 층) 관측자를 끄는 실험은 "끈 관측자"와 "남긴 관측자"의 발화율을 함께 등록하라.** X3는 boot당 1263–2285건 발화하는 관측자(forced 샘플)를 끄고 2580–2617건 발화하는 관측자(`--decode-log-interval 1`)를 남긴다 — "관측자 효과를 시험했다"는 서술은 남긴 쪽의 발화율을 적지 않으면 과대다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #190(신설). 상세 `workspace/engine-port/results/r2_correctness/x3_prereg/VERDICT_x3_rules_2026-09-13.md` §1·§14(G-X3-1).

211. ★★★**(2026-09-13, X3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-X3-2 — 게이트#110/G-OS-1 대칭, 긍정 사례) "구성상 그렇게 된다"는 예보는 논증하지 말고 무수정 판정 규칙을 그 구성의 반사실 입력으로 실제 실행해 보여라.** X3는 907100에서 `trace_forced` 레코드만 제거한 입력으로 무수정 `r2_correctness_check.py`를 돌려 `NO_VERDICT_UNREALIZED`·`failures=[]`·실패 하위검사 O2 한정까지 사전 재현했다 — 등록이 추정한 기전("15–19건 중 하나가 창에 들어와야")은 크기가 81% 적중으로 틀렸지만 결론은 맞았다(실행 없이는 둘을 구별할 수 없었다). 대응 `PROJECT_STATUS.md` "방법론 게이트" #191(신설). 상세 `.../x3_prereg/VERDICT_x3_rules_2026-09-13.md` §5·§14(G-X3-2).

212. ★★★**(2026-09-13, X3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-X3-3, 신설 — #174·G-OS-4 인접) 다른 처치를 위해 감사·강화된 분석 도구를 재사용할 때, 그 도구가 *인쇄하는 해석 문장*이 새 처치에서 부호가 반대인지 확인하라.** 재사용 비교기(`x1_cross_job_compare.py`)가 아티팩트에 찍는 "`mismatch==0` → sensitivity not demonstrated"는 X1에서는 참이었으나 X3에서는 0이 등록된 긍정 결과라 의미가 반대다 — 도구를 고칠 수 없으면(해시 유지) 인용 금지 문장으로 중화하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #192(신설). 상세 `.../x3_prereg/VERDICT_x3_rules_2026-09-13.md` §7·§14(G-X3-3).

213. ★★★**(2026-09-13, X3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-X3-4, 신설) 귀무대조의 적용 범위를 층별로 적어라.** `907032→907100`은 **S층 전용** 귀무대조다(907032에 O층 부재) — "교차-잡 불일치는 귀무대조로 처치에 귀속된다"는 문장은 O층에 대해서는 거짓이다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #193(신설). 상세 `.../x3_prereg/VERDICT_x3_rules_2026-09-13.md` §2#4·§14(G-X3-4).

214. ★★★**(2026-09-13, X3 사전등록 규칙층 감사, claims-auditor, GPU 0, G-X3-5, 신설 — 우선순위 규율) "트랙을 해제한다"는 주장은 그 트랙의 블로커 목록을 열거하고 각각 제거되는지 대조한 뒤에만 쓰라.** 감사자 자신의 OS §8이 X3가 성능 트랙을 연다고 적었으나 블로커 3개(W2/4/5 ctx·B2/8 oracle 산출물·B6 hybrid profile 산출물) 중 실제로는 0개가 제거된다(자기 철회, 3회차 누적). 부수로 정본의 "약 270 run 불가"는 중복 계수였다(고유 225/가능 180). 대응 `PROJECT_STATUS.md` "방법론 게이트" #194(신설). 상세 `.../x3_prereg/VERDICT_x3_rules_2026-09-13.md` §10·§14(G-X3-5).

215. ★★★**(2026-09-13(2), engine-porter + doc-steward, GPU 0 — provenance manifest 확장에서 도출) 서빙한 모델의 구현 파일이 provenance manifest에 없으면 그 캠페인은 모델 축에서 귀속 불가다.** job 905835(`longctx_conflict` 트랙, 2026-09-09, `results/longctx_conflict/probes/c_905835/runtime_source_manifest.sha256`)는 17항목이고 `models/` 아래 항목은 `mamba2.py`·`zamba2.py`뿐인데, 이 job은 `nvidia/NVIDIA-Nemotron-Nano-9B-v2-Base`(`NemotronHForCausalLM`)를 12 boot 서빙했다 — 서빙된 모델 구현의 provenance가 **0**이었다(`sync_engine_tree.sh:94`가 그 파일을 "수동 복사"라고 적어 매니페스트 생성 대상에서 제외했었음). 커밋 `87213a9`가 `models/{nemotron_h,falcon_h1,granitemoehybrid}.py`를 설치 경로로 옮기고 `configs/{nemotron_h,falcon_h1,granitemoehybrid}.py`·`configs/mamba_utils.py`를 해시 전용으로 추가해 매니페스트를 17→24항목으로 넓혔다(신규 7줄은 뒤에 append, 기존 17줄·순서 바이트 동일). 해시 전용 근거: `configs/nemotron_h.py`가 `hybrid_override_pattern → layers_block_type`을, `mamba_utils.Mamba2StateShape`가 그것을 `mamba_cache_per_req`로 바꾸므로 λ* 라벨이 딛고 선 값이다. ★**읽기 규칙**: 2026-09-13 이전 job의 manifest는 같은 17파일을 검증하고 이후 job은 7줄이 더 많다 — 교차-잡 서술은 "기존 17은 여전히 일치 + 신규 7항목 존재"로 쓰고 "17/17 동일"로 쓰지 않는다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #195(신설). 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-13(2)) "D" 절, 커밋 `87213a9` 메시지.

216. ★★★**(2026-09-13(3), 캠페인 0단계[λ*] 사전등록 규칙층 감사, claims-auditor, GPU 0, 死因 N2) 비포화 셀의 achieved/offered는 포화도가 아니라 도착 실현 계수다 — Poisson 부하에서 명목 rate를 분모로 쓰는 문턱 규칙은 client seed가 사다리 전체에 공통모드로 들어가 실현 가능한 N으로는 신뢰 도달이 불가능하다.** `bench_serving.py:1706 np.random.seed(args.seed)` + `:948 np.random.exponential(1/rate)`이므로 비포화 셀의 `achieved/offered`는 서비스 포화도가 아니라 `1/Ē`(Ē=도착 간격 표본평균)다 — seed가 프로세스당 한 번 고정돼 사다리 전체에 공통모드로 들어가고 셀을 늘려도 평균되지 않는다. job 905835 원자료 12/12 셀 전부 같은 방향(−15~−18%, 평균 −2.0σ)으로 치우쳐 있었고, seed 40개 모의에서 저측(0.95 문턱) 실패율이 15–28%였다(N=90/150/300). `1.96/√(N−1)≤0.05`가 요구하는 N≥1537은 이 프로젝트의 실현 가능한 boot 예산 밖이다. 실무 규칙: Poisson 도착 부하에서 명목 rate 대비 achieved 비를 포화 판정 문턱으로 쓰는 모든 사전등록은 client seed를 등록하거나(그래도 N2 소멸 안 됨) `--request-rate inf` 같은 결정적 포화 프로브로 그 판정을 대체해야 한다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #196(신설). 상세 `workspace/engine-port/results/r2_eval/lambda0_prereg/VERDICT_lambda0_rules_2026-09-13.md` §1(S1)·§2(N2).

217. ★★★**(2026-09-13(3), 캠페인 0단계[λ*] 사전등록 규칙층 감사, claims-auditor, GPU 0, 死因 N2) 사다리 규칙이 최저·최고점만 쓰면 중간점은 예보가 아니다 — 사다리 값을 수치로 등록하지 않으면 그 예보는 자유 표면이고 판정을 뒤집을 수 있다.** λ0 등록 §2는 "shape A rate 4점(앵커가 없어 넓게)"라고만 적고 네 수를 적지 않았다. R1 브래킷 판정은 x_min·x_max에만 의존하므로 중간 2점은 애초에 판정에 기여하지 않는데도, 등록되지 않은 4점 전체가 자유 표면으로 남아 있으면 사후에 어떤 사다리를 고르느냐로 `BRACKETED↔NOT_BRACKETED`가 뒤집힌다(감사자가 λ*(A)≈2.1 가정하에 3가지 사다리 후보로 반전 예시 3건을 실제로 계산해 확인). 실무 규칙: rate 사다리를 쓰는 사전등록은 사다리의 모든 점을 숫자로 등록하고, 등록된 문턱과 그 수로 계산되는 브래킷 창을 사전등록 문서 자체에 명시하라(그 계산이 향후 원자료로 검증 가능해야 한다). 대응 `PROJECT_STATUS.md` "방법론 게이트" #197(신설). 상세 `.../lambda0_prereg/VERDICT_lambda0_rules_2026-09-13.md` §1(S2)·§2(N2).

218. ★★★**(2026-09-13(3), 캠페인 0단계[λ*] 사전등록 규칙층 감사, claims-auditor, GPU 0, 死因 N3) 예보의 정의역은 생성기를 실행해 확인하라 — 워크로드 명세 문자열을 입력 shape로 읽으면 예보가 공집합 위에 선다.** λ0 등록 §3은 "W4의 decode phase는 (64, 512)이고 이 단계는 (256, 512)로 근사한다"고 적었으나, `benchmarks/pdmux_eval/workloads.py:159-160`을 실제로 실행하면 W4 decode phase는 **(256, 512)** 그 자체다 — (in 64, out 512)는 저장소 어디에도 없다. 오독의 출처는 `WorkloadSpec.output_distribution = "64/512 by phase"`(phase별 **출력** 길이 서술)를 입력 shape로 읽은 것이었다. 이 오독은 이 사전등록 이전에 메인 세션의 다른 등재(`PROJECT_STATUS.md`·`CONSENSUS.md`·`EXPERIMENT_ROADMAP.md`·`CLAIM_EVIDENCE_MATRIX.md`의 2026-09-13(2) 배너)에도 이미 승계돼 있었다 — 정본 문서가 여러 개 동시에 같은 오독을 반복해도 코드 실행 전에는 드러나지 않는다. 실무 규칙: 워크로드/데이터 스펙 문자열에서 파생된 수치 예보는 그 문자열을 만드는 생성기 코드를 실행해 실제 산출을 눈으로 확인한 뒤에만 등록하라 — 산문 인용만으로는 정의역 존재를 보장하지 못한다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #198(신설). 상세 `.../lambda0_prereg/VERDICT_lambda0_rules_2026-09-13.md` §1(S8)·§2(N3)·§3(4).

219. ★★★**(2026-09-13(3), 캠페인 0단계[λ*] 사전등록 규칙층 감사, claims-auditor, GPU 0 — R4 유형 재발) 닫힌 형태 추정식이 자기 추정량(예측 대상 자체)을 입력으로 요구하면 그것은 항등식이지 예측 모델이 아니다.** λ0 등록 §3이 예보 근거로 인용하려 한 `c_capacity_analyze.py`의 닫힌 형태 `L_decode=[(1−R)/R]·(itl_load/itl_solo)/s(D)`를 대입해 전개하면 `pred=μ_ach·out·itl_load`로 환원된다 — `μ_ach`가 곧 λ*이므로 이 식은 λ*를 예측하는 데 **λ*를 입력으로 요구**한다. `obs/pred`는 사실상 `mean_itl/itl_p50`를 검정한 것이었다(longctx_conflict 트랙 R4/MODEL_HOLDS와 같은 함정). λ0 등록이 R4를 승계하지 않은 것은 이 감사로 확인상 옳았다 — 되살리지 말 것. 실무 규칙: 닫힌 형태 추정식을 예측 도구로 재사용하기 전에 그 식을 대입 전개해 예측 대상 자신이 우변에 나타나는지 확인하라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #199(신설). 상세 `.../lambda0_prereg/VERDICT_lambda0_rules_2026-09-13.md` §3(3).

220. ★★★**(2026-09-13(3), 캠페인 0단계[λ*] 사전등록 규칙층 감사, claims-auditor, GPU 0 — 게이트 #21 확장, 제출 차단급) `UNRESOLVED`(측정 실패) 경로가 live 코드에서 실제로 도달 가능한지 주입 실험으로 확인하라 — glob 기반 셀 수집은 결손 셀을 조용히 빼고 규칙 판정(실패가 아닌)을 내보낼 수 있다.** `lambda0_label.py:104`의 `for f in sorted(d.glob("cell_*.json"))`는 없는 셀 파일을 리스트에서 그냥 빠뜨리므로 `any(c is None)` 검사가 결코 참이 될 수 없고, 등록 §4가 "셀 JSON 결손 → `UNRESOLVED`, 측정 실패이며 규칙 실패가 아니다(교훈 21)"라고 적은 문안과 실제 코드가 불일치했다 — boot 실패가 조용히 `KNEE_NOT_BRACKETED`(규칙 실패)로 나온다. 감사자가 4점 사다리에서 셀 1개를 실제로 삭제하는 주입 실험으로 이 불일치를 재현했다(상단 결손 → `KNEE_BRACKETED`로 오히려 통과, 하단 2점만 결손 → `KNEE_NOT_BRACKETED`). 실무 규칙: "측정 실패는 X로 라벨한다"고 등록한 사전등록은 제출 전에 그 실패 라벨이 실제 코드 경로에서 도달 가능한지 결손 셀을 인위적으로 주입해 확인하라 — 산문 서술과 glob 기반 파일 수집의 암묵적 스킵 동작은 다른 것이다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #200(신설). 상세 `.../lambda0_prereg/VERDICT_lambda0_rules_2026-09-13.md` §1(S9)·§6(c).

221. ★★★**(2026-09-13, job 907959 결과 감사, claims-auditor, GPU 0 — 긍정 사례) "진단 전용" 라벨의 정의역을 사전등록 문안에 명시하라 — 불일치 *수*만 가리키는지, 그 층에서 일어난 *모든 사건*을 가리키는지 구분하지 않으면 결과 해석 시점에 미등록 재량이 생긴다.** 907959의 verdict rule v2는 "C층은 진단 전용(mismatch counts are reported and never enter the verdict)"이라고 괄호로 정의역을 불일치 수로 한정해 두었고, 그 덕에 C층에서 일어난 서버 크래시(`B2_NO_CRASH`, 티어 수식 없는 퍼-boot 술어)가 판정에 들어가는 데 재량이 0이었다(감사자 반사실 CF1로 과결정 확인). 대응 `PROJECT_STATUS.md` "방법론 게이트" #201(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_907959_2026-09-13/VERDICT.md` §2·§14(1).

222. ★★★**(2026-09-13/14, job 907959 결과 감사 + λ0 rev4 규칙층 감사, claims-auditor, GPU 0) 퍼-셀 판정을 요구하는 예보는 생산 하네스가 실제로 퍼-셀 산출물을 만드는지 확인하라 — 소비자가 전역 집계 파일 하나를 셀별 값으로 오독하면 실격 경로가 실효 항등식이 된다.** newpair F5를 위해 하네스가 쓴 `I3_max_running_req.txt`는 전역 최댓값 한 줄뿐이었고, 그 파일을 그대로 소비한 `lambda0_lambda_inf.py`의 `min(vals) >= 48` 조건은 "어느 한 셀이라도 48에 닿았다"와 동치인 실효 항등식이었다(셀별 재계산 결과 I3a=48/I3b=2). 대응 `PROJECT_STATUS.md` "방법론 게이트" #202(신설). 상세 `.../audit_907959_2026-09-13/VERDICT.md` §6-4·§14(2); `.../lambda0_prereg/VERDICT_lambda0_rev4_2026-09-14.md` §2(N1)·G-λ4-1.

223. ★★★**(2026-09-13, job 907959 결과 감사, claims-auditor, GPU 0) 포화 판정 계기는 그 워크로드 shape의 실제 병목 축과 맞춰라 — decode-슬롯 계기는 prefill-토큰-지배 shape에서 구조적으로 도달 불가할 수 있다.** F5가 쓴 `#running-req ≥ 48`(mamba/decode 슬롯 계기)은 shape B(8192-in, prefill 지배)에서 진짜 구속인 `max_prefill_tokens=16384`를 반영하지 못해, 서버가 명백히 병목(대부분 구간 `#queue-req` 60 이상, 최대 62)인데도 계기 자체가 발화할 수 없었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #203(신설). 상세 `.../audit_907959_2026-09-13/VERDICT.md` §6-3·§14(3).

224. ★★★**(2026-09-13, job 907959 결과 감사, claims-auditor, GPU 0 — N-7) 분할(green-context SM) 라벨을 수치에 붙이기 전에 그 측정 구간이 실제로 prefill∧decode 동시성 위에 있었는지 확인하라 — 동시성-1 프로브는 구성상 분할 인덱스를 밟을 수 없다.** 엔진은 prefill과 decode가 동시에 활성인 구간에서만 green idx 4(D44)를 쓰고, 그 외에는 idx 0/5(비분할, 108 SM)에서 돈다(같은 job 텔레메트리 12,458 스냅샷 전수: idx0 11,725·idx4 592·idx5 141). newpair I2(동시성 1) 프로브의 TTFT/ITL을 "D44 값"으로 태깅한 사전등록 문구(NP-9/D6-ii)는 이 사실로 거짓임이 확인됐다 — λ0 rev1 판정서의 각주("B=1은 pdmux 분할 미적용 구간")가 옳았다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #204(신설). 상세 `.../audit_907959_2026-09-13/VERDICT.md` §6-2·§14(4)(N-7).

225. ★★★**(2026-09-13, job 907959 결과 감사, claims-auditor, GPU 0) verdict 리포트가 인쇄하는 카운터 이름이 게이트 술어가 실제로 읽는 값과 같은 것인지 확인하라 — 이름이 겹치면 "N건인데 왜 통과?"라는 오독을 유도한다.** `unsafe_decisions`(텔레메트리 `controller_decision.safe=False` 계수, TD 16건)는 B2가 실제로 검사하는 로그 정규식 `unsafe (automatic )?split transition`(값 0, 4 boot 전부)과 다른 양이다 — 16건 전부 `target=current=44`라 분할 전이 자체가 없었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #205(신설). 상세 `.../audit_907959_2026-09-13/VERDICT.md` §3-3(A6)·§14(5).

226. ★★★**(2026-09-13, job 907959 결과 감사, claims-auditor, GPU 0) 요청 오류로 비어버린 출력끼리의 "불일치 0"은 결정성의 증거가 아니다 — 비교 함수가 오류 레코드를 등가류에 넣으면 죽은 arm은 자기 자신과 항상 일치한다.** `C within-arm TD1-TD2: 0`은 두 TD boot이 같은 31건에서 똑같이 빈 출력(서버 사망 후 `RemoteDisconnected`)을 냈기 때문에 나온 0이며, "TD가 결정적으로 재현됐다"의 증거가 아니다(항등식, 게이트 #9 계열 재발). 대응 `PROJECT_STATUS.md` "방법론 게이트" #206(신설). 상세 `.../audit_907959_2026-09-13/VERDICT.md` §12(N-5)·§14(6).

227. ★★★**(2026-09-14, job 908020 결과 감사, claims-auditor, GPU 0) 사전등록의 "제출 명령"은 그 문서의 스코프 튜플을 실제로 실현하는지 한 줄씩 대조한 뒤에만 승인하라 — 하네스 기본값이 튜플과 다르면 명령 그 자체가 死因이다.** `rerun_prereg/PREREG_RERUN_2026-09-13.md` §9의 제출 명령은 `R2C_MODEL`/`R2C_ATTN_BACKEND`/`R2C_CTX` 세 env를 빠뜨렸는데, 하네스 기본값이 정확히 반대 모델(Zamba2-2.7B/triton/ctx4096)이었다 — 규칙층 감사 2회 모두 이 세 문자열을 0회 언급했고 rev2는 그 명령을 그대로 전사하며 승인했다. 결과 job 908020이 등록 밖 튜플로 돌았다(0.15250 GPU-h, 어떤 게이트도 진전 없음). 대응 `PROJECT_STATUS.md` "방법론 게이트" #207(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_908020_2026-09-14/VERDICT.md` §5.3(G-908020-1).

228. ★★★**(2026-09-14, job 908020 결과 감사, claims-auditor, GPU 0 — 교훈 89 확장) rev 개정 시 "불변"이라고 표에 적은 축이 실행 절차(제출 명령 등)에서 조용히 사라졌는지 확인하라 — 삭제는 diff에도 grep에도 안 잡힌다.** 올바른 제출 명령(세 env 포함)은 sha로 핀된 선행 문서에 이미 있었으나 rerun rev1/rev2로 복사되며 소실됐고, 같은 rerun 문서의 §0 표는 그 축을 "동일 | 동일 | 불변"으로 선언하고 있었다(문서 내부 모순). 대응 `PROJECT_STATUS.md` "방법론 게이트" #208(신설). 상세 `.../audit_908020_2026-09-14/VERDICT.md` §5.3(G-908020-2).

229. ★★★**(2026-09-14, job 908020 결과 감사, claims-auditor, GPU 0 — 교훈 85 계열) 인적 실패점 하나를 명령줄 인자에서 제거했다면 같은 명령줄의 나머지 인자 전부에 같은 검사를 적용하라 — 처방은 국소, 결함은 계열이다.** newpair D11은 `--time` 인자에 대해 "빠뜨리면 조용히 망가지는 단일 인적 실패점"이라 진단하고 지시자로 내재화했으면서, 같은 명령줄의 모델 정체성 3개(env)에는 같은 검사를 적용하지 않았다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #209(신설). 상세 `.../audit_908020_2026-09-14/VERDICT.md` §5.3(G-908020-3).

230. ★★★**(2026-09-14, job 908020 결과 감사, claims-auditor, GPU 0 — 라벨 쇼핑 방지) 사전등록에 스코프 불일치 처분을 반드시 등록하라 — 넣지 않으면 "등록 실험이 돌았는가"가 라벨을 본 뒤의 사람 재량이 된다.** 908020 사건 이전에는 하네스·채점기 어디에도 §0-b 스코프 튜플을 강제하는 코드가 없었고, "등록 실험이 아니다"라는 판단 자체가 라벨(`PASS`)이 이미 보이는 상태에서 사람이 provenance를 읽어 내린 사후 판단이었다. 최소 요구: (i) provenance만으로 판정되는 기계적 일치 술어 (ii) 전용 라벨(`NO_VERDICT_SCOPE`, 게이트 실패 아님) (iii) 유한한 운영오류 재실행 예산 (iv) 불일치 job의 라벨·수치 병기 의무. 대응 `PROJECT_STATUS.md` "방법론 게이트" #210(신설). 상세 `.../audit_908020_2026-09-14/VERDICT.md` §2.3·§5.3(G-908020-4).

231. ★★★**(2026-09-14, job 908020 결과 감사 + rerun rev3, claims-auditor, GPU 0 — 양성통제의 소극판) 사전등록의 1차 판정 술어를 처치-이전 엔진 + 같은 기판의 기존 원자료에 먼저 먹여, 그 기판에서 검정력이 0인지 확인하라.** F-a1(4채널 무크래시)을 907100/907456(둘 다 수리 前, Zamba2)에 먹이면 4채널 전부 이미 참이었고, F-a2 문턱(6,245)은 907100 TD1의 12,369에 이미 초과돼 있었다 — 이 사전등록은 어느 결과가 나와도 H1을 닫지 못한다(RA3-1). 대응 `PROJECT_STATUS.md` "방법론 게이트" #211(신설). 상세 `.../audit_908020_2026-09-14/VERDICT.md` §5.3(G-908020-5); `workspace/engine-port/results/r2_correctness/rerun_prereg/VERDICT_rerun_rev3_2026-09-14.md` §4(RA3-1).

232. ★★★**(2026-09-13, λ0 rev3 규칙층 감사, claims-auditor, GPU 0) 계획 단계의 "자격"(eligibility)과 실행 단계의 "역할"(role)을 구분하라 — 자격 인증에 걸리는 가드가 그 자격이 아닌 역할로 쓰인 같은 셀에도 걸릴 수 있다.** λ0 rev3의 계획이 shape B의 rung 4개 전부를 "저측 후보가 될 수 있다"고 인증했는데, 저측 전용 배수 가드(`drain ≤ 2·L̂`)가 그 인증에 걸린 모든 셀에 무조건 적용돼 고측(포화) 증거로 쓰일 셀까지 측정 실패로 폐기했다(브래킷 판정 자체가 구조적으로 정의역 공집합). 대응 `PROJECT_STATUS.md` "방법론 게이트" #212(신설). 상세 `workspace/engine-port/results/r2_eval/lambda0_prereg/VERDICT_lambda0_rev3_2026-09-13.md` §2·§8(G-λ3-1).

233. ★★★**(2026-09-13/14, λ0 rev3+rev4 규칙층 감사, claims-auditor, GPU 0) 결정 규칙의 문턱 도달가능성은 등록된 모든 verdict 라벨 각각에 대해, pooled가 아니라 실제로 돌 시나리오별로 사전 계산하라.** rev3는 저측(κ) 도달가능성만 계산했고 그 계산이 만든 새 도달불가(`LADDER_TOO_HIGH`가 A·B 공통으로 영원히 도달불가)를 못 봤다. rev4의 도달가능성 assert는 7 시나리오를 pooled해 "4개 verdict 전부 정의역 비어있지 않다"고 했지만 시나리오별로는 5/7이 shape A에서 빈 정의역이었고 실제로 도는 시나리오는 하나뿐이었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #213(신설). 상세 `.../VERDICT_lambda0_rev3_2026-09-13.md` §8(G-λ3-2); `.../VERDICT_lambda0_rev4_2026-09-14.md` §1(V4)·§8(G-λ4-3).

234. ★★★**(2026-09-13, λ0 rev3 규칙층 감사, claims-auditor, GPU 0) 같은 문서의 두 문장이 같은 대상(셀/조건)에 상호배타적인 수치 요구를 하고 있는지 대조하라.** λ0 rev3 §3.3("고측 rung은 배수 0.5–0.7×span[=120초]을 읽는다")과 §3.4("배수 ≤ 2·L̂=8.4초를 요구한다")가 같은 b_r3 셀에 대해 한 페이지 안에서 서로 배타적인 수치를 요구하고 있었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #214(신설). 상세 `.../VERDICT_lambda0_rev3_2026-09-13.md` §2(N3-2)·§8(G-λ3-3).

235. ★★★**(2026-09-13, λ0 rev3 규칙층 감사, claims-auditor, GPU 0 — 교훈 9 계열) 분지(branch) 존재를 증명하는 테스트에 손으로 만든 레코드를 쓰지 마라 — 실제 인증 경로에서 존재할 수 없는 셀을 픽스처로 쓰면 그 분지는 증명되지 않은 채 "통과" 표시만 얻는다.** `LADDER_TOO_HIGH`를 증명하는 테스트가 `LABEL._cell(r, 0.70)`을 썼는데 이 헬퍼는 `drain_ok=True`가 기본값이라, 실제 인증된 저측 rung에서는 존재할 수 없는 조합이었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #215(신설). 상세 `.../VERDICT_lambda0_rev3_2026-09-13.md` §2·§8(G-λ3-4).

236. ★★★**(2026-09-13/14, λ0 rev3+rev4 규칙층 감사, claims-auditor, GPU 0) 변이(mutation) 하네스 CONTROL의 비공허성은 논증이 아니라 주입(injection)으로 보여라.** rev3는 `lambda0_mutation_check.py:156`이 CONTROL 결과를 즉시 덮어써 버려 죽은 CONTROL이었음을 지적만 했으나(死因은 아님), rev4는 실제로 아카이브 경로를 깨는 주입 실험으로 CONTROL이 `FAILS`·rc=2로 실패함을 실행으로 확인했다(긍정 사례). 대응 `PROJECT_STATUS.md` "방법론 게이트" #216(신설). 상세 `.../VERDICT_lambda0_rev3_2026-09-13.md` §8(G-λ3-5); `.../VERDICT_lambda0_rev4_2026-09-14.md` §4-3(E3)·§8(G-λ4-6, 긍정 사례).

237. ★★★**(2026-09-14, λ0 rev4 규칙층 감사, claims-auditor, GPU 0) 직전 감사가 "제출 전 필수"로 등록해 둔 수리를 반영하지 않은 판본을 감사할 때는, 그 수리가 판정 분지를 바꾼다는 사실과 두 분지 각각의 결과를 실행 전에 등록하라.** 907959 결과 감사 §13-D1이 λ0 rev3 제출 전 필수로 등록해 둔 F5 셀별 재계산 수리를 rev4가 반영하지 않았고, 그 수리를 넣으면 분지가 `ANCHORED→FALLBACK`으로 바뀌며 shape B 13격자점 중 5점·shape A 12점 중 3점의 라벨이 뒤집힘이 사후 계산으로 드러났다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #217(신설). 상세 `.../VERDICT_lambda0_rev4_2026-09-14.md` §2(N2)·§8(G-λ4-2).

238. ★★★**(2026-09-14, λ0 rev4 규칙층 감사, claims-auditor, GPU 0) 변이 하네스의 모듈-변이 라우팅표는 그 모듈의 상수가 실제로 영향을 주는 모든 판정 산출물(reachability selftest 포함)로 보내라.** `SELFTEST_OF`가 `plan`·`analyze` 변이를 reachability selftest로 보내지 않아, 감사자 독립 변이 19종 중 11종이 escape했고 그중 2종(`DRAIN_MODEL_TOL`, `MULT[B]` 최상단)은 shape B 지도 라벨을 실제로 이동시켰다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #218(신설). 상세 `.../VERDICT_lambda0_rev4_2026-09-14.md` §4-3(E3)·§8(G-λ4-4).

239. ★★★**(2026-09-14, λ0 rev4 규칙층 감사, claims-auditor, GPU 0 — 게이트#179 계열 재발) 같은 상수를 두 파일이 각자 정의하고 있으면 죽은 쪽을 삭제하라 — 특히 그 주석이 이미 철회된 규칙을 적고 있을 때.** `lambda0_plan.py:118`의 `DRAIN_MODEL_TOL`은 죽은 상수이면서 주석이 아직 철회된 rev3 규칙을 인용하고 있었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #219(신설). 상세 `.../VERDICT_lambda0_rev4_2026-09-14.md` §6(F5)·§8(G-λ4-5).

240. ★★★**(2026-09-14, rerun rev3 규칙층 감사, claims-auditor, GPU 0) "블록이 비어 있다"를 게이트 술어로 쓰지 마라 — 빈 명령 출력은 파일에 줄을 남기지 않으므로 "그 다음 줄"은 언제나 그 다음 명령의 출력이다.** rerun rev3의 C1 항목 (9)("`src_dirty:` 다음 줄이 비어 있음")는 `git status --porcelain`이 깨끗하면 0줄을 내므로 그 "다음 줄"이 항상 `nvidia-smi`의 출력이 되어, 직해하면 참 분지가 하네스 산출물 어디서도 성립하지 않는 死因이었다(rerun rev4가 "다음 줄이 `GPU 0: `로 시작한다"로 수정해 해소). 대응 `PROJECT_STATUS.md` "방법론 게이트" #220(신설). 상세 `workspace/engine-port/results/r2_correctness/rerun_prereg/VERDICT_rerun_rev3_2026-09-14.md` §2·§9(G-RA3-1).

241. ★★★**(2026-09-14, rerun rev3 규칙층 감사, claims-auditor, GPU 0 — 게이트#110 심화) 재감사에서 직전 판정서 문안의 일부 항목만 재검증하면, 재검증에 성공한 항목이 나머지 미검증 항목까지 감사받은 것처럼 신뢰를 위조한다.** rerun rev3는 C1의 (7)·(10) 항목은 독립 재검증해 정정했지만 (9)는 감사 문안에서 글자 그대로 승계했고, 그 (9)가 바로 死因이었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #221(신설). 상세 `.../VERDICT_rerun_rev3_2026-09-14.md` §2·§9(G-RA3-2).

242. ★★★**(2026-09-14, rerun rev3 규칙층 감사, claims-auditor, GPU 0) 철회된 판정서의 "등급"과 그 판정서가 등록한 "caveat 목록"은 별개다 — 등급을 철회할 때 caveat 중 어느 것이 함께 소실되는지 명시적으로 열거하라.** rerun rev2의 등급이 철회(A908-7)됐지만 그 철회 사유는 caveat RRC-1…13과 무관했는데, rev3 본문은 "RRC" 언급이 0회였다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #222(신설). 상세 `.../VERDICT_rerun_rev3_2026-09-14.md` §4(RA3-5)·§9(G-RA3-3).

243. ★★★**(2026-09-14, rerun rev3 규칙층 감사, claims-auditor, GPU 0) "이 라이브러리/설치본의 엄한 실패 지점(hard error)은 정확히 N개"라는 사실은 설치본에서 전수 열거해 등록하라.** rev3 §1.2(b)의 "inference-tensor 하드 에러는 정확히 둘"은 venv 실측으로 최소 4종임이 드러났고, 그중 하나(`Inference tensors do not track version counter.`)는 inference mode 안에서도 발화해 완전성 근거가 거짓이었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #223(신설). 상세 `.../VERDICT_rerun_rev3_2026-09-14.md` §4(RA3-6)·§9(G-RA3-4).

244. ★★★**(2026-09-14, rerun rev3 규칙층 감사, claims-auditor, GPU 0) 서로 다른 기판(substrate)에서 같은 수치가 우연히 나왔을 때 "조합 공간이 조밀해서"로 설명하지 마라.** 6,245가 907959(NemotronH)·908020(Zamba2) 양쪽에서 4항 부분합으로 실현 가능하다는 산술은 참이었지만, 실측 배치는 4항이 아니라 8-seq/7-seq였고 6,245로 가는 부분합이 72,489·35,597개나 돼 "부분합이다"라는 설명은 거의 무정보였다 — 진짜 근거는 "907100 TD1이 수리 前 같은 기판에서 12,369를 완주했다"는 사실 하나뿐이었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #224(신설). 상세 `.../VERDICT_rerun_rev3_2026-09-14.md` §4(RA3-3)·§9(G-RA3-5).

245. ★★★**(2026-09-14, rerun rev3 규칙층 감사, claims-auditor, GPU 0) fail-closed 스코프 가드를 하네스에 넣은 뒤 그 가드의 발화 자체를 provenance 확인 술어로 추가하는 것은 정보량이 거의 0이다.** 가드가 fail-closed이므로 부팅한 모든 job은 자동으로 `scope_guard: OK`가 되고, 이 항목의 고유 정보는 spool-copy 검출 하나로 한정된다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #225(신설). 상세 `.../VERDICT_rerun_rev3_2026-09-14.md` §4(RA3-8)·§9(G-RA3-6).

246. ★★★**(2026-09-14, rerun rev4 규칙층 감사, claims-auditor, GPU 0 — RA4-1) "이 조합은 GPU에서 한 번도 실행된 적 없다"는 주장을 쓰기 전에 같은 job의 대조 arm(control arm)을 먼저 조회하라.** rerun rev3 §6-5는 "`inference_mode`×`forward_native`(bare Parameter, n_groups≠1) 조합은 GPU에서 한 번도 실행된 적 없다"고 적었으나, 같은 job(907959)의 legacy 2 boot(NemotronH, n_groups=8)이 바로 그 조합을 이미 무오류로 완주하고 있었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #226(신설). 상세 `workspace/engine-port/results/r2_correctness/rerun_prereg/VERDICT_rerun_rev4_2026-09-14.md` §4(RA4-1)·§7(G-RA4-1).

247. ★★★**(2026-09-14, rerun rev4 규칙층 감사, claims-auditor, GPU 0) 개별 예외 문자열들을 하나의 "계열(pattern)"로 일반화할 때, 그 계열의 토큰을 원래 열거가 이미 불완전했던 같은 소스에서 다시 뽑지 마라.** rev4가 E5 트리거를 열거에서 계열(정규식)로 일반화했지만, 설치본(`libtorch_cpu.so`)의 inference-tensor 하드 에러 중 최소 1종을 여전히 놓쳤다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #227(신설). 상세 `.../VERDICT_rerun_rev4_2026-09-14.md` §4(RA4-2)·§7(G-RA4-2).

248. ★★★**(2026-09-14, rerun rev4 규칙층 감사, claims-auditor, GPU 0) 파생 집계(기저율·백분율 등)를 철회할 때는 그 파생물을 문서 전체에서 grep해 함께 철회하라.** "61–68%"·"23–26/38" 철회가 문서 전역에 적용되지 않아 등록 처분절(`:783`)과 자기 적용절(`:1428`)에 그대로 생존해 있었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #228(신설). 상세 `.../VERDICT_rerun_rev4_2026-09-14.md` §4(RA4-4)·§7(G-RA4-3).

249. ★★★**(2026-09-14, rerun rev4 규칙층 감사, claims-auditor, GPU 0) 사전등록의 "제출 전 커밋 목록"은 작성 시점이 아니라 감사 시점의 `git status`로 재생성하라.** §9-3의 11항목 커밋 목록 중 7항목은 이미 커밋돼 있었던 반면, §0-c가 sha로 핀한 `job_907959/`는 목록에 없고 untracked 상태였다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #229(신설). 상세 `.../VERDICT_rerun_rev4_2026-09-14.md` §4(RA4-8)·§7(G-RA4-4).

250. ★★★**(2026-09-14, rerun rev4 규칙층 감사, claims-auditor, GPU 0) 승계 사슬의 "전방 강제" 조항은 자기 문서의 요약절이 실제로 등재한 항목 수와 대조하라 — 총 caveat 수보다 강제 조항이 적으면 그 차이만큼 무강제 누수가 생긴다.** §11.1은 65건 + 전사 의무 2건을 이 회차에 의무화했지만 RR-14(다음 회차 강제)는 RR 19 + RA3 12 + RRC 13 = 44건만 요구해 40건이 무강제로 남았다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #230(신설). 상세 `.../VERDICT_rerun_rev4_2026-09-14.md` §4(RA4-6)·§7(G-RA4-5).

251. ★★★**(2026-09-14, rerun rev4 규칙층 감사, claims-auditor, GPU 0 — 긍정 사례) 참 분지가 공집합이던 술어를 수리한 뒤에는 교체 문안을 실제 아티팩트 전수(음성대조 포함)에 먹여 참/참/참/거짓 같은 구체적 출력으로 도달가능성을 보여라.** rerun rev4는 C1 (9)의 대체 문안을 907959·908020·907100(참) + 907456(src dirty, 거짓 — 음성대조)에 실제로 먹여 도달가능성을 실행으로 확인했다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #231(신설). 상세 `.../VERDICT_rerun_rev4_2026-09-14.md` §1(U1)·§7(G-RA4-6).

252. ★★★**(2026-09-14, job 908179 결과 감사, claims-auditor, GPU 0 — 긍정 사례) "세 boot이 바이트 동일하다"를 보고할 때는 그 계측기가 같은 job 안에서 arm 차이를 해상함을 먼저 보여라 — 동일성은 "차이가 없다"와 "계측기가 눈이 멀었다"를 구별하지 못한다.** job 908179의 `peak(TD1)=peak(TD2)=peak(L2)`(차 0 B)는 9/36 epoch에서 완전 arm 분리(+5.17…+20.08 MiB)가 같은 job 안에서 관측된 뒤에야 계측기가 5 MiB 수준에서 arm 차이를 해상할 수 있음이 실증돼, 0 B 일치를 "측정"이라 부를 근거가 생겼다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #232(신설). 상세 `workspace/engine-port/results/r2_correctness/audit_908179_2026-09-14/VERDICT.md` §6·§16(G-8179-1).

253. ★★★**(2026-09-14, job 908179 결과 감사, claims-auditor, GPU 0) 사전등록의 "동시에 움직이는 축" 목록에 노드·물리 GPU를 넣어라 — 세지 않은 축은 닫을 대상으로도 등록되지 않는다.** rerun rev4 §10은 이동 축을 3개로 셌으나 907959→908179 사이에 노드·물리 GPU(gpu38→gpu40, 다른 UUID)도 함께 이동했다. 메모리 채널은 두 job 5 boot의 `avail mem` 사다리가 완전 동일함을 확인해 닫았지만, 그 축의 존재 자체가 사전등록에 없었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #233(신설). 상세 `.../audit_908179_2026-09-14/VERDICT.md` §8.1·§16(G-8179-2).

254. ★★★**(2026-09-14, job 908179 결과 감사, claims-auditor, GPU 0) arm-비교 추정량의 정의역이 arm마다 다른 처치 단위 위에 놓일 수 있는지 검사하라 — "정의역이 비어있지 않다"만으로는 부족하다.** F-b2의 정의역이 boot마다 다른 배치(L1은 10,630-token, 나머지 셋은 10,125-token)를 지목했고 그 505-토큰 초과분이 arm-간 차이(`Δ`) 전량을 만들었다. 실무 규칙: "같은 `#new-token`을 비교하고 있는가"도 처분 조건에 넣어라. 대응 `PROJECT_STATUS.md` "방법론 게이트" #234(신설). 상세 `.../audit_908179_2026-09-14/VERDICT.md` §5.3·§16(G-8179-3).

255. ★★★**(2026-09-14, job 908179 결과 감사, claims-auditor, GPU 0) 정렬 검사를 등록할 때 그 검출점이 실현된 정의역 안에 실제로 있는지 확인하라.** rerun rev4의 2채널 epoch↔ordinal 정렬 검사는 907959의 유일한 검출점(ordinal 38)에 의존했는데, job 908179는 정의역이 ordinal 36에서 끝나 그 검출점이 없어 검출력 0이 됐다(등록된 최악 케이스가 실제로 실현). 대응 `PROJECT_STATUS.md` "방법론 게이트" #235(신설). 상세 `.../audit_908179_2026-09-14/VERDICT.md` §4.2·§16(G-8179-4).

256. ★★★**(2026-09-14, job 908179 결과 감사, claims-auditor, GPU 0 — 교훈88 계열, 규칙층 판) 백엔드를 바꾸면 판정 규칙 본문의 정당화 문장도 함께 재유도하라 — 조건 자체가 충족돼도 그 조건이 "왜 결정적인가"의 근거는 이식되지 않을 수 있다.** O1 프로토콜의 독립성 조건("구성상 결정적")은 `triton_attention_num_kv_splits`에서 유도됐는데 job 908179는 flashinfer 기판이다. 조건은 8/8 만족해 PASS는 영향받지 않지만 정당화는 이 기판에서 재유도된 적이 없다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #236(신설). 상세 `.../audit_908179_2026-09-14/VERDICT.md` §12(T13)·§16(G-8179-5).

257. ★★★**(2026-09-14, job 908179 결과 감사, claims-auditor, GPU 0 — 게이트#113 명령줄 판) "이 처방은 값싸다"고 쓰기 전에 하네스가 그 노브를 실제로 삼키는지 확인하라.** `PDMUX_WORKER_GRAD_GUARD=none` 대조 arm 제출은 `r2_correctness.sbatch:216`의 일괄 `PDMUX_*` unset 루프에 조용히 먹혀 값이 전달되지 않는다 — 노브 배선 없이는 "다음 job 하나면 CONFIRMED로 올릴 수 있다"는 처방이 성립하지 않는다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #237(신설). 상세 `.../audit_908179_2026-09-14/VERDICT.md` §8.5·§16(G-8179-6).

258. ★★★**(2026-09-14, engine-porter — E5 계열 RA4-2 처리[정본 인용 등록성 검사에서 부수 발견], GPU 0) 감사자의 교정 처방 자체가 실효 항등식일 수 있다 — 정규식은 실행 엔진까지 고정해 검증하라.** RA4-2가 처방한 `RuntimeError.*(?i:inference[ _](tensor|mode))|RuntimeError.*InferenceMode`의 `(?i:…)`는 PCRE 인라인 플래그이고 POSIX ERE에 없다 — 이 클러스터의 `/usr/bin/grep`(GNU grep 3.6) `-E`에서는 실측 12개 양성 중 4개만 잡히고, 대안을 하나로 줄인 형태로는 0/12(아무것도 안 잡고 "E5 미발화"라고 보고할 수 있는 형태)다. 같은 명령이 셸에 따라 12 또는 4를 낸다(이 세션 셸의 `grep`은 `(?i:)`를 받는 ugrep 7.8.4 래퍼). 검증된 대체형 `RuntimeError.*[Ii]nference[ _]?([Tt]ensors?|[Mm]ode)\b`는 `grep -E`/`grep -P`/`python re` 세 엔진 전부 12/12 양성으로 동값이다. 부수 정정: RA4-2는 등록 계열이 놓치는 하드 에러가 1종이라 했으나 실측은 3종(X5·X6·X7). 대응 `PROJECT_STATUS.md` "방법론 게이트" #238(신설). 상세 `workspace/engine-port/results/r2_correctness/E5_FAMILY_RA4_2_2026-09-14.md`(§4·§5·§6) + `e5_family_probe.py`.

259. ★★★**(2026-09-14, engine-porter — 전체 테스트 스위트 감사[W4 커밋 직후], GPU 0) 변화를 통제하는 대조(control)를 그 변화가 움직이는 기준점(`HEAD`)에 걸면, 그 변화가 커밋되는 순간 대조가 자살한다.** `tests/test_lambda_star_per_shape.py`의 개정-전 대조는 `git show HEAD:…`를 exec해 개정 전 코드를 얻는데, W4가 커밋(`8507cee`)되는 순간 `HEAD`가 개정 후 파일이 돼 `ImportError`로 2 에러가 났다. 저자의 `try/except TypeError → skipTest` 가드는 모듈이 호출 전에 죽으므로 이 실패를 못 잡는다. 수리 = 고정 커밋 핀(`bddff6a`). ★부수 사실: 이 세션 시작 시점에 전체 스위트가 이미 red였다(645 tests, errors=2)는데 아무도 보고 있지 않았다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #239(신설). 상세 `workspace/engine-port/tests/test_lambda_star_per_shape.py:660,690,693-694,717-718`(읽기 확인만 — 이 파일은 engine-porter가 별도로 수리 중).

260. ★★★**(2026-09-14, engine-porter — 규율 도구 부작용 감사, GPU 0) 규율 검사 도구 자신이 read-only라고 전제하지 마라 — 검사가 아티팩트를 다시 쓸 수 있다.** `presubmit.py`가 호출하는 `design_reachability.py`가 각 spec의 `out` 경로를 매 실행마다 다시 쓴다(`scripts/discipline/design_reachability.py:161-162`) — 이번 4회 실행이 `m4r_confinement/reachability_verdict.json`·`tc1_model_attrib/reach_verdict_rev3_A.json`을 재작성했다(이번엔 바이트 동일 확인됐으나, 다른 세션의 미커밋 작업을 파괴한 전례가 있다). 대응 `PROJECT_STATUS.md` "방법론 게이트" #240(신설). 상세 `scripts/discipline/design_reachability.py:161-162`.

261. ★★★**(2026-09-14, D-none 결과 감사, claims-auditor, GPU 0) 승계 술어 목록은 캠페인 설계가 바뀌면 문자 그대로 거짓이 된다 — 실행 전에 새 값을 등록해도 목록 자체를 갱신하지 않으면 판정서가 그 거짓을 놓친다.** D-none rev2가 승계한 C1 스코프 술어 (4)"order=[L TD L TD]"·(7) harness sha 3행은 D-none boot 추가(order에 DN 삽입)·하네스 sha 이동으로 문자 그대로 거짓이 됐다(`grep -F` 0 hit). rev2가 §0-b/§2에서 새 값(order=[L TD L TD DN], 새 하네스 sha)을 실행 전에 정확히 등록했고 실측이 그 값과 정확히 일치해 사후 자유도는 0이었지만, 승계 목록의 문자열 자체는 갱신되지 않았고 이 결함은 rev2 본문·구속 追記·규칙층 판정서 2건(rules·rev2) 전부에서 놓쳤다 — rev1을 죽인 사인(DNR-2)과 같은 형태다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #241(신설). 상세 `workspace/engine-port/results/r2_correctness/dnone_prereg/VERDICT_result_908534_2026-09-14.md` §1-A.
262. ★★★**(2026-09-14, D-none 결과 감사, claims-auditor, GPU 0) "이 변경은 보수적이다"라는 자기 점검은 도달성을 보장하지 않는다 — 트리거 문자열 하나가 정의와 모순하면 강한 독법에서 그 분지가 구조적으로 도달 불가가 될 수 있다.** D-none rev2 구속 追記 A2는 트리거 목록에 `SERVER_DIED_DURING_CLIENT`를 추가하면서 §4-1의 `UNREALIZED-BOOT-FAILED` 정의("health/warm-up 단계에서 사망")와 모순했다. 하네스는 `kill -0` 실패 시 무조건 그 문자열을 쓰므로, 강한 독법을 택하면 예보된 OOM이 그 문자열을 필연적으로 만들어 `RECOVERED-*` 분지가 구조적으로 도달 불가가 되고 rev1의 사인(DNR-1)이 되살아난다. 追記는 "모든 변경이 보수적"이라는 점검만으로 감사 회차를 면제받았으나 그 점검은 도달성을 검사하지 않았다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #242(신설). 상세 위 판정서 §1-D.
263. ★★★**(2026-09-14, D-none 결과 감사, claims-auditor, GPU 0) 다른 캠페인의 문턱을 역할을 반대로 뒤집어 끌어오지 마라.** F-n2/채점서가 "0.3·R(6245)의 3.237배 ⇒ 문턱 충족"이라 적었으나 D-none rev2 §5-2는 그런 문턱을 등록한 적이 없다. θ=0.3825 MiB/token은 `PREREG_RERUN:787`의 F-b1 문턱이며 거기서는 수리 arm의 기울기를 위에서 묶는 판단이었는데, 여기서는 역할이 뒤집혀 가드 없는 arm의 하한으로 쓰였다. 라벨은 뒤집히지 않지만 "등록 문턱 통과"라는 서술은 허위다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #243(신설). 상세 위 판정서 §1-F F1.
264. ★★★**(2026-09-14, D-none 결과 감사, claims-auditor, GPU 0) 로그 인쇄 시점과 계측 epoch을 섞으면 토큰 비매칭 비교가 된다 — 그러나 그 정정이 항상 결과를 약화시키는 것은 아니다.** 채점서의 "로그 77.25 GiB → Δ ≳ 9.70 GiB"는 epoch 40(사망 배치)과 epoch 39(계측값)을 비교한 것이었다(인용 금지). 또 "DN1이 ep39 도중 사망했다"도 거짓이었다 — `report_prefill_stats`가 forward 완료 후 호출되므로 `#new-token` 인쇄가 ep39 완주의 증거이고, 사망은 다음 배치(ep40, 텔레메트리 부재)에서 일어났다. 이 정정은 창 길이 비대칭 교락을 소멸시켜 Δ가 동일 커버리지의 공정 비교임을 강화했다(약화가 아니다). 대응 `PROJECT_STATUS.md` "방법론 게이트" #244(신설). 상세 위 판정서 §1-F F2·F3.
265. ★★★**(2026-09-14, D-none 결과 감사, claims-auditor, GPU 0) 자기보고 수치를 저장소 전역 단조 카운터에 묶지 마라 — 그 카운터는 동시 편집 트랙 때문에 세션 안에서도 여러 번 낡을 수 있다.** `DESIGN_A1_REV2_STICKY_2026-08-25.md`류 문서가 인용하는 전체 CPU 회귀 수는 한 세션에 네 번(295→641→645→681→697) 낡았다. 서술이 틀린 게 아니라 진리원 선택이 틀린 것이다 — 필드를 "절차 시점 값+이력"으로 재정의하거나 검사의 진리원을 그 절차의 테스트 파일 집합으로 좁혀야 한다(이 회차에서는 수리하지 않고 열린 항목으로만 등재). 대응 `PROJECT_STATUS.md` "방법론 게이트" #245(신설). 상세 위 판정서 §4(DN2-1 정정 문단).
  ★追記(2026-10-04, presubmit `doc_facts` 차단 정리, doc-steward): 같은 결함이 여섯 번째
  재발 — `DESIGN_A1_REV2_STICKY_2026-08-25.md`의 전체 CPU 회귀 수가 710 → **853**(미커밋
  `tests/test_e2_vessl.py` 48개 포함)으로, 매니페스트 엔트리 수가 96 → **204**로 또
  낡아 있었다(새 게이트 미신설, 문서를 현재값으로 갱신해 통과시켰을 뿐 진리원 자체는 불변).
  ★**7차(2026-10-05, 853→940)**: `test_n3_capacity.py`(+46) + `test_e2_vessl_r2.py`(+41)
  신규 추가로 또 재발(새 게이트 미신설, 진리원 자체는 여전히 불변). ★**8차(2026-10-05,
  940→946)**: `test_n3_capacity.py`에 `TestP3Tolerance` +6 추가로 또 재발(새 게이트
  미신설, 진리원 자체는 여전히 불변). ★**9차(2026-10-05, 946→955)**: 커밋 `1a90b08`(하네스층 N3H-1…6 + T-H1…T-H7)이 `test_n3_capacity.py`에 +9 추가로 또 재발(새 게이트 미신설, 진리원 자체는 여전히 불변). ★**10차(2026-10-06, 955→957)**: N3 rev5 수리(엔진 루트 `.resolve()`→`os.path.abspath`, Job `pdmux-n3-capacity-a4b0c2e-20261006064114` preflight 실패 수리)가 `test_n3_capacity.py`에 `TestJobSymlinkLayout` +2 추가로 또 재발(새 게이트 미신설, 진리원 자체는 여전히 불변). ★**11차(2026-10-06, 957→960)**: N3 rev6(floor 판정 입력 실현 증거화, 델타 감사 `VERDICT_n3_rev6_delta_2026-10-06.md` R-1…R-3)가 `test_n3_capacity.py`에 `TestFloorRev6RealJob` +3 추가로 또 재발(새 게이트 미신설, 진리원 자체는 여전히 불변).
  ★**해소(2026-10-07, 사용자 승인 "C 진행" — 구조 수리 (i) 적용, doc-steward 등재)**: 진리원을 현재 tests/ 트리 정적 카운트에서 **절차 2 앵커 커밋 트리의 동결 카운트**로 교체했다. `workspace/engine-port/scripts/discipline/check_doc_facts.py`: 사실명 "regression tests" → "regression tests @proc2 anchor", `PROC2_ANCHOR_SHA = 27bbae7b62572d1f18198e7d995af9f7e0a0f70c`("feat(pdmux): green read-out", 2026-08-25 14:20 +0900, 절차 2 배선 커밋)의 tests/ 트리를 `git show`로 재구성한 정적 `def test_` 카운트(정규식 불변; git 부재·잘못된 sha는 예외→exit 2). **앵커값 = 155**(재구성 실측; 이 필드를 처음 쓴 DESIGN 커밋 `3ea261d`의 기재값 155와 일치. 참고: `3359fa3`에서 트리 166, `af87efd`에서 171). `workspace/engine-port/results/kernel_mech/DESIGN_A1_REV2_STICKY_2026-08-25.md:382`의 "회귀 **960** PASS"를 **155**로 되돌리고 "구조 수리(2026-10-07)" 문장을 삽입, 171→…→960 이력은 "그 이후 저장소 전역 카운터 이력일 뿐 절차 2 재귀속 대상 아님"으로 재서술(이력 무편집 보존). 신규 회귀 `workspace/engine-port/tests/test_doc_facts_anchor.py` 5개(앵커=155 / FACTS가 동결 진리원 사용 / 작업 트리에 테스트 파일을 추가해도 앵커 불변 / 되돌림 변이[현재 트리 진리원]는 155와 불일치 = 하중 확인 / 잘못된 sha 예외) 5/5 OK. `check_doc_facts.py` 11 facts·14 occurrences·0 violations, `check_citation_stops.py` OK. 위 "11차까지 재발" 서술은 **이력으로 보존**(이후 신규 테스트 추가가 이 필드를 낡게 하지 않는다). 새 성능 판정 0건·Claim 등급·게이트 #6·HE0 불변.
266. ★★★**(2026-09-14, D-none 결과 감사, claims-auditor, GPU 0) 동시 편집 중인 트랙의 중간 상태를 게이트 사실로 등재하면 거짓이 될 수 있다 — 세 수치를 날짜 붙은 계열로 병기하라.** D-none rev2 판정서가 "제출 시점 전체 스위트 696 중 4 실패"를 필수 병기로 등록했으나, 제출 창의 실측은 697/697 OK였다(동시에 편집 중이던 λ0 트랙의 4개 실패가 그 창 안에서 통과로 바뀌었다). 세 수치(rev1 감사 시점 681/1·rev2 감사 시점 696/4·제출 창 697/0)를 날짜 붙은 계열로 병기해야 하며, 제출 창 실측 자체는 제3자 재현이 불가능하다(λ0 4개 파일이 job 종료 후 수정됨). 대응 `PROJECT_STATUS.md` "방법론 게이트" #246(신설). 상세 위 판정서 §4(DN2-1 문단·AD-6).
267. ★★★**(2026-09-14, λ0 rev5 규칙층 감사, claims-auditor, GPU 0 — λ5C-1) 앵커 자격 술어는 그 shape/cap에서 구조적으로 도달 불가일 수 있다 — "부하가 모자랐다"로 오독하지 말고 재시도를 경로로 등록하지 마라.** λ0 shape B의 F5 앵커 자격 술어(`#running-req ≥ 48`)는 이 구성(`max_prefill_tokens=16384`가 8192-토큰 요청 2개를 prefill 배치 상한으로 만들어 decode 배치가 구성상 ~2)에서 어떤 부하로도 도달 불가다. 같은 레코드가 실현 동시성 57.43/64·median TTFT 90.69s를 적어 엔진이 셀 내내 backlog였음을 보인다. ⇒ (a) 셀 B의 F5 실격은 규칙의 올바른 적용이나 "포화하지 못했다"로 바꿔 쓸 수 없고, (b) `ANCHORED` 분지는 이 shape/cap의 모든 미래 instrument run에서 구조적으로 사용 불가하므로 "다시 재서 앵커를 살린다"는 경로가 아니며, (c) 미달 원인은 미확정으로 남는다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #247(신설). 상세 `workspace/engine-port/results/r2_eval/lambda0_prereg/VERDICT_lambda0_rev5_2026-09-14.md` §3(λ5C-1).

268. ★★★**(2026-09-14, λ0 결과 감사, claims-auditor, GPU 0 — λ0R-8) "fixed D44에서 측정했다"는 target이 아니라 realized 혼합비로 검증하라.** job 908623의 `runtime_snapshot`(출처 `multiplex/dual_worker.py:608`, 그 순간 선택된 division)을 세 독립 추정량으로 집계하면 λ\*(A)를 공급한 셀(a_r4)의 D44 `(64,44)` 점유는 8.6%/13.5%/17.2%뿐이고 지배 division은 `(0,108)` 91.0%/85.6%/82.8%다(λ\*(B) 공급 셀 b_r3는 반대로 90.7%/91.9%/100%가 D44). 이는 새 기전이 아니라 이 문서 §1-25·§1-26(B)가 이미 등재한 `E1_DECODE_REALIZED`(4–19%만 실현)의 재현이며, Stage 0의 "D108 앵커가 실은 decode 16 SM이었다"와 같은 계열이다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #248(신설). 상세 `workspace/engine-port/results/r2_eval/lambda0_prereg/VERDICT_result_lambda0_908623_2026-09-14.md` §4-A. ★★**정정 追記(2026-09-15, E2 사전등록 감사, claims-auditor+doc-steward — E2C-8′/E2C-19-b)**: 위 세 열 중 **2열(시간가중, 13.5%/85.6%/91.9%)은 인용 금지**로 강등한다 — E2 사전등록 규칙층이 이 열의 규약을 3회 독립으로(10변형→160변형→256변형) 시도했으나 전부 재현 실패했다(최소 최대오차 1.44pp). **1열(개수, 8.6%/91.0%/90.7%)과 3열(자격조건, 17.2%/82.8%/100%)은 무관하며 인용 가능**(E-cnt·E-qcond가 각기 5/5 재현). 등록 규약(다음 비-startup 스냅샷까지·무캡)으로 새로 산출한 같은 셀 값은 **a_r4 13.64%·b_r3 97.63%**다 — 이 값을 쓸 때도 규약명을 병기하라. 이 정정이 바꾸는 것은 **크기의 인용 눈금뿐**이다: "λ\*(A)는 D44 측정이 아니다"라는 방향 판정은 인용 가능한 1·3열에서도 그대로 성립해 **불변**이다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #254(신설). 상세 `workspace/engine-port/results/r2_eval/e2_sticky_prereg/{VERDICT_e2_rules_rev2_2026-09-15.md, VERDICT_e2_rules_rev3_2026-09-15.md §4-2}`.

269. ★★★**(2026-09-14, λ0 결과 감사, claims-auditor, GPU 0 — λ0R-1) 두 수가 잡음보다 작게 일치하는 것은 정밀도 증거가 아니다 — 게다가 상한/피상한 순서가 깨지면 그것은 반증 방향의 증거다.** job 908623의 λ\*(B)=0.697240과 인용금지 λ_inf(B)=0.695587의 차(+0.2377%)는 이 측정 자신의 seed 재현 산포(−0.310%)보다 작아 통계적으로 구별 불가하고, λ_inf는 상한 프로브(λ_inf ≥ λ\*)로 틀이 잡혀 있었는데 측정 λ\*(B)가 그것을 +0.2377% 초과해 순서가 미약하게 반대로 깨진다(shape A는 순서 유지, −1.3175%). N-8 실격은 자격 조항이라 이 일치가 N-8을 되살리지 못한다(항목270과 연계). 대응 `PROJECT_STATUS.md` "방법론 게이트" #249(신설). 상세 위 판정서 §2-1.

270. ★★★**(2026-09-14, λ0 결과 감사, claims-auditor, GPU 0 — λ5C-1 재확인) 실격은 자격 조항이므로 사후 독립 측정으로 충족되지 않는다.** N-8의 shape B F5 앵커 실격은 수치 정확성이 아니라 자격·출처 조항이며(등록 앵커 술어 `#running-req ≥ 48`), λ5C-1은 이 구성에서 그 술어가 구조적으로 도달 불가임을 확정했다. job 908623의 서버 로그 셀별 재계수로 이 사실이 두 번째 독립 job에서 재확인됐다(b_r0..b_r3 `max #running-req` 전부 2, `#queue-req` 78까지, TTFT p50 54.8s) — 복제이며 일반화가 아니다. 나중의 수치적 일치가 이 자격 술어를 사후에 만족시키지 못한다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #250(신설). 상세 위 판정서 §2-1(3)·§2-4.

271. ★★★**(2026-09-14, λ0 결과 감사, claims-auditor, GPU 0 — λ0R-10) "제출 전 커밋"을 OVERRIDE의 한 창 규율에 명시적으로 넣어라.** job 908623 제출 시 `REGISTRATION_SHA256.txt`가 `uncommitted=31`을 기록했고 결정 경로 파일 7개와 사전등록 rev5·追記가 그 시점 미커밋이었다 — 커밋은 job 시작(21:30:51) 14분 뒤(21:45:06, `b60dc64`)에야 일어났다. 실행 바이트가 현재 HEAD와 11/11 일치·파일 mtime 전부 제출 이전·감사자 재실행이 전 아티팩트 바이트 재현이라 死因은 아니었으나, 기존 "제출 전 커밋" 선행조건 자체가 순서를 어긴 사실은 남는다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #251(신설). 상세 위 판정서 §4-E.

272. ★★★**(2026-09-14, λ0 결과 감사, claims-auditor, GPU 0) 감사자 자신의 처방도 다중 노브를 움직일 수 있다 — 처방을 등록하기 전에 그 빌드의 노브 결합 조건을 대조하라.** 감사자가 게이트#6 처방 E3(`--max-running-requests` 48↔96 대조로 λ\*(A)의 48-구속을 확인)의 초안을 스스로 철회했다 — 이 빌드는 `disable_radix_cache ∧ max_running_requests` 조건에서 `max_mamba_cache_size = max_running_requests`(이 문서 §3 항목23, `model_runner_kv_cache_mixin.py:223-229`)이므로 cap을 바꾸면 admission cap·`req_to_token_pool` 슬롯·mamba state pool·attention KV 예산 넷이 동시에 움직인다(변수 동시 변경). 수정안(양 arm `--max-mamba-cache-size 48` 고정)조차 correctness 확인 전에는 수행 불가 가능성을 남겼다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #252(신설). 상세 위 판정서 §7(E3).

273. ★★★**(2026-09-14, λ0 결과 감사, claims-auditor, GPU 0 — λ0R-6) 문턱을 조이는 방향도 변이 목록에 넣어라 — 반전 시험이 느슨하게 하는 방향만 시험하면 조이는 방향의 자유 표면을 놓친다.** job 908623 반전 시험에서 `ACH_HI`(등록 0.95)를 0.9816 초과로 조이면 `KNEE_BRACKETED[B]`가 사라지고 0.9889 초과에서는 A도 사라진다(등록 최단 반전 +3.3%) — λ\* 값 자체는 불변이나 "존재" 라벨이 문턱 민감했다. 등록 변이 목록(M3/M6/X1/X2)은 전부 느슨하게 하는 방향만 시험해 이 표면을 놓쳤다(selftest가 rc≠0으로 실행 시점 재량은 막는다). 대응 `PROJECT_STATUS.md` "방법론 게이트" #253(신설). 상세 위 판정서 §3.

274. ★★★**(2026-09-15, E2 사전등록 감사, claims-auditor+메인 세션, GPU 0 — E2C-8′) 추정량 열은 규약을 명시하지 않고는 인용할 수 없다 — "재현되지 않는다"는 서술도 규약 전수 탐색 없이 쓰면 그 자체가 출처 허위다.** λ0 결과 감사(job 908623) §4-A의 3개 추정량 열 중 2열(시간가중)을 E2 사전등록 규칙층이 3회에 걸쳐 각기 다른 규약(10변형→160변형→256변형)으로 재현을 시도했으나 전부 실패했다(최소 최대오차 1.44pp) — 그 열은 규약이 복원될 때까지 인용 금지다(항목268 追記). 방향은 반대로도 성립한다: rev2 §4-3은 "판정서 E-iter 열이 4규약 전부에서 재현 실패"라고 적었으나 그중 한 규약(왼쪽 busy 게이트)을 실제로 실행하지 않고 쓴 거짓 서술이었고, 그 규약은 실제로는 7/7 재현한다(rev3 §4-3에서 정정). 대응 `PROJECT_STATUS.md` "방법론 게이트" #254(신설). 상세 `workspace/engine-port/results/r2_eval/e2_sticky_prereg/{VERDICT_e2_rules_rev2_2026-09-15.md §4-3, PREREG_E2_STICKY_REV3_2026-09-15.md §4-3}`.

275. ★★★**(2026-09-15, E2 사전등록 작성, 메인 세션 자기 공시, GPU 0 — 교훈80 재발, 이번 회차 2연속) 계산하지 않고 적은 수는 규칙 정본 파일 안에서 가장 위험하다.** (1) rev2 §4-3이 "E-iter 열이 4규약 전부에서 재현 실패"라 적었으나 실은 왼쪽 busy 게이트 규약을 실행하지 않고 쓴 거짓 서술이었다(그 규약은 7/7 재현) — 하네스 셀프테스트의 외부 기대값을 포기시킬 뻔했다. (2) rev3 §4-2가 E-time 초 단위 7쌍을 직접 산출하지 않고 "퍼센트×분모"로 역산해 기재했다(追記 A1에서 참값표로 정정) — 정직한 하네스를 확률 1로 제출 차단시켰을 뻔했다. 두 사건의 원인은 같다: 계산 대신 서술을 적었다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #255(신설). 상세 `workspace/engine-port/results/r2_eval/e2_sticky_prereg/{PREREG_E2_STICKY_REV3_2026-09-15.md §4-3, PREREG_E2_STICKY_REV3_ADDENDUM_2026-09-15.md A1}`.

276. ★★★**(2026-09-15, E2 하네스 회귀망 구축, 메인 세션 자기 공시, GPU 0) 변이 검증에는 무변이 대조군이 필수다 — 단 그 대조군은 거짓 사살은 잡아도 거짓 생존(등가 변이)은 못 잡는다.** `e2_label.py --selftest`의 되돌림 회귀 8종을 처음 돌렸을 때 감사자 자신이 이 함정에 빠져(경로 오류) 8종 전부가 실패로 보였다가, 무변이 대조군을 먼저 통과시켜서야 원인이 변이가 아니라 하네스 경로 설정이었음이 드러났다. 무변이 대조군은 이런 거짓 사살(하네스 결함을 변이 탓으로 오판)은 잡지만, 등가 변이(변이돼도 관측 가능한 출력을 안 바꾸는 변이)로 인한 거짓 생존은 원리상 잡지 못한다 — 별도 도달성 시험(8종)을 병행해야 하는 이유. 대응 `PROJECT_STATUS.md` "방법론 게이트" #256(신설). 상세 `workspace/engine-port/results/r2_eval/e2_sticky_prereg/e2_label.py`(`--selftest`, 8 도달성+10 되돌림 회귀).

277. ★★★**(2026-09-15, E2 하네스 회귀망 구축, 메인 세션 자기 공시, GPU 0 — 교훈53 강화) 수리에는 되돌림 회귀 검사를 함께 넣어라.** `e2_label.py`의 수리 `#1`(R1 도메인 공시)이 회귀 검사 없이 커밋돼 그 수리를 되돌리는 변이가 **SURVIVED**했다 — 회귀 검사를 추가한 뒤에야 KILLED로 바뀌었다. 자기 수리를 검증하는 검사는 그 수리를 되돌린 변이본에서 반드시 실패해야 한다는 교훈53의 재확인이자 강화(이번엔 검사 부재 자체가 발견물). 대응 `PROJECT_STATUS.md` "방법론 게이트" #257(신설). 상세 위 selftest 되돌림 회귀 10종 중 수리#1 항목.

278. ★★★**(2026-09-18, claims-auditor 규칙층 감사 — E2 기판 이식성, GPU 0 — Q4) 코드 분기가 우회됨을 확인해도 상위 제약이 사라졌다고 결론짓지 마라 — 제약은 다른 층으로 이동할 뿐일 수 있다.** `pdmux_context.py:get_arch_constraints`(major 6–9만 지원, major 10+ `ValueError`)는 이 프로젝트가 전적으로 쓰는 `manual_divisions` 경로에서는 발화하지 않음이 upstream `v0.5.10` 소스 1차 확인 + 독립 검증(설치 wheel `sglang-0.5.10.post1`·`0.5.3rc0` 대조, 구조 바이트 동일, `CONFIRMED`)으로 확정됐다. 그러나 이를 "그러므로 major 10+(Blackwell)에서도 PD-mux가 동작한다"로 확장하면 거짓이다 — 실제 SM 분할 제약은 `sgl_kernel.spatial.create_greenctx_stream_by_value` → CUDA green context API(`cuGreenCtxCreate` 등) 층으로 **이동할 뿐 사라지지 않고**, 그 층이 어느 compute capability까지 어떤 입도를 주는지는 **미실측**이다(감사자는 이 함정을 "CONFIRMED but INERT"로 명시 — 로컬 실행 결론·게이트 1엔 무관). 대응 `PROJECT_STATUS.md` "방법론 게이트" #258(신설). 상세 `handoff-report/gpu_rental_checklist_2026-09-18.md` §0, `workspace/engine-port/results/r2_eval/e2_sticky_prereg/VERDICT_e2_substrate_portability_2026-09-18.md` Q4.

279. ★★★**(2026-09-18, claims-auditor 규칙층 감사 — E2 기판 이식성, GPU 0 — Q3) 사전등록 OVERRIDE의 "설계·예산이 불변이면 재승인 불요" 조항에서 "예산"은 액수만이 아니라 집행기·상수의 산출 근거·과금 모형까지 포함한다 — 액수가 같아도 이 셋 중 하나가 바뀌면 재승인이 필요하다.** E2 OVERRIDE(1.803/2.338/3.0 GPU-h)는 SLURM `--time` 하드 캡이 예산 상한의 **집행기**였고, 그 예산 상수는 job 908623 아티팩트 mtime **실측**(호스트 의존)에서 나왔다. A100→A100이라도 SLURM 밖(예: `bash`/`timeout` 루프)에서 실행하면 하드 캡이 집행되지 않아(boot 사이에서만 검사하는 P14만 남고 `wait_health` 최대 1200s+무제한 warmup으로 최악 ≈3.3–3.4 GPU-h 가능, 승인된 3.0 GPU-h 초과) 예산 조항이 조용히 깨지고, 다른 호스트에서는 mtime 실측 상수가 다른 수가 되며, 무상 SLURM 할당에서 시간당 과금으로 전환되면 초과의 의미(잡 강제 종료 vs 금전 손실) 자체가 달라진다 — 기판(108 SM) 동일성 자체는 死因을 못 만들었지만 이 세 경로가 "예산 조항 변경"에 해당해 기존 OVERRIDE는 `REFUTED`(그대로 유효하지 않음, 새 OVERRIDE 필요) 판정을 받았다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #259(신설). 상세 위 VERDICT Q3.

280. ★★★**(2026-09-22, PD-mux 좌표계 v2 코드 근거 감사, GPU 0 — I-1) 설정 키의 존재를 `grep`으로 묻지 마라 — "없음을 설명하는 주석"이 "있음"으로 읽힌다.** 정본 rev80 배너와 §4 living-doc 행(문서 자체 L7277)이 적은 "현행 `*pdmux*.yml` **59/59** 전부 `manual_divisions`"는 **거짓**이다. `yaml.safe_load`로 59개를 전수 파싱하면 **55/59**이고, 빠진 4개는 전부 byte-identical한 `pdmux_a100_smoke.yml`(sha256 `8e99131810fe1136…`)인데 이 파일은 키가 **없는** 대신 주석에 *"No manual_divisions -> engine auto-computes partitions via `divide_sm()`"* 라고 적혀 있어 **`grep -q "manual_divisions"`에 걸린다**. ⇒ 존재 검사는 **파서로** 하라. 영향: 이 config를 쓰는 job script 27개 안에 **P1.7 4모델 캠페인**(`triage/p1_7_bench_one.sbatch:35`)·**P1-opint 운영점**(`results/p1_opint/p1op_run.sbatch:47`, jobs 873944/873945)·**`p1_gates/gate2` HOLB**(§1 rev44 residency 1.53–1.94× 의 원 캠페인)가 들어 있으므로, **`get_arch_constraints`/`divide_sm`은 우리 실행 경로에서 발화한 적이 있다**. 항목278의 "우회됨" 서술은 **`manual_divisions` 계열 한정**으로 좁는다. ★**바뀌지 않는 것**: 로컬(sm120) 미실행 결론(A100은 major 8이고 실효 사유는 `sgl_kernel` sm120 빌드 부재·16GB·게이트 1), 어떤 성능 판정·정책 순위·Claim 등급도 불변. ★**doc-steward 집행 필요**: §4 living-doc 행(문서 자체 L7277)의 같은 문구와 작업 루트 `CLAUDE.md` "환경 / 실행" 절도 같은 정정을 받아야 한다.

281. ★★★**(2026-09-22, PD-mux 좌표계 v2 코드 근거 감사, GPU 0 — S3) 상태를 "유지"시키는 플래그는 그 상태의 의미를 바꾼다 — 집계기의 상태 술어가 그대로면 표의 라벨이 배반한다.** `residency_census.py`의 PART 술어는 realized `prefill_sms>0 AND decode_sms>0`(`residency_census.py:96-100`)이고 이는 **정의대로 정확**하다. 그러나 `PDMUX_STICKY_PARTITION=1`에서는 분할이 **prefill이 없어도 유지**되므로(`multiplexing_mixin.py:1169-1182`), 같은 "PART"가 sticky OFF에서는 *동거*를, ON에서는 대부분 *분할 유지*를 뜻한다. 분해 재집계(`reports/audit/2026-09-22_scope_lineage/scratch/part_cohab_split.py`, 기존 술어 import·`part_pred` 주입점 사용, 가법성·음성 대조군 자기검사 통과) [DERIVED · R-time-all]: `s2_sticky` PART **78.53% = prefill-busy 7.57 + prefill-idle 70.96**(idle이 PART의 90.4%), `sticky_smoke` ON arm **86.22 = 3.19 + 83.03**, 같은 job의 OFF arm **5.57 = 3.07 + 2.50** ⇒ **sticky가 바꾼 것은 거의 전부 prefill-idle PART이고 prefill-busy PART는 3.07→3.19%로 사실상 불변**이다(E2C-21과 같은 방향, 시간 가중 축에서 재확인). ⇒ **PART 백분율을 "동거 비율"로 읽는 문장 금지**, 규약명(R-time-all 등)과 **sticky 상태**를 함께 적지 않은 PART 수치는 인용 불가(E2C-8′의 연장). 한편 §1 rev44의 residency 1.53–1.94×는 **sticky OFF 캠페인**(`p1_gates/gate2` HOLB, `g2_holb_observer.sbatch`에 플래그 없음, 프로브 자체가 2026-08-06 도입으로 sticky 3 job보다 뒤)에서 나왔으므로 **prefill-idle PART 혼입이 없고 해당 문장은 불변**이다. 변이 주의: 그 집계기의 KILLED 변이 M4(`PART := stream_index != 4`)가 배제한 것은 **index 기반 정의가 `108/0`을 PART로 오분류하는 것**뿐이며, prefill-busy/idle 축은 **어떤 변이 arm도 시험하지 않았다**(교훈254의 "거짓 생존" 면이 그대로 남는다).

282. ★★★**(2026-09-22, PD-mux 좌표계 v2 코드 근거 감사, GPU 0 — D3/D4) 이름이 제어처럼 생긴 계측 함수, 그리고 정책 한 갈래에서만 발화하는 제어 함수 — 둘 다 "개입한다"로 뭉뚱그리면 틀린다.** (a) `DualWorkerState.prefill.begin_admission()`/`finish_admission()`은 `get_new_batch_prefill()`을 감싼 **스톱워치**이고 `admission_latency_ms`를 적는 것이 전부다 — 반환값도 없고 무엇도 막거나 미루지 않으며, `dual_worker_enabled`가 아니면 **호출조차 되지 않는다**(`dual_worker.py:87-97`, `multiplexing_mixin.py:1218-1231`). "dual-worker가 admission에 개입한다"는 **거짓**, 정확한 술어는 "계측한다"다. (b) 반대로 `r2_admission_limited`는 **진짜로** prefill 배치 형성을 보류하지만(`get_new_batch_prefill()` **이전** 반환), 그 래치를 세우는 것은 `CoarseGrainedController`의 `overload_streak >= 2` 뿐이고(`controller.py:320-329`) **`FixedPolicy.decide`는 `admission_limited`를 넘기지 않는다**(dataclass 기본 `False`, `controller.py:88-101`) ⇒ **`PDMUX_R2_POLICY=fixed` 캠페인(E1·S2·sticky·λ0·E2 전부)에서 이 노브는 한 번도 발화하지 않았다**. ⇒ 런타임 노브를 서술할 때는 **어느 정책 갈래에서 발화하는가**를 함께 적어라. 부수 기록: sticky `ENABLED` 로그가 decode-empty 시 쓰는 그룹을 `(0, total_sm)`이라 적지만 코드는 `set_current_stream_idx(0)` = `(total_sm, 0)`이고(`pdmux_context.py:104-137`), sticky ON에서 `(0, total_sm)` 분지는 **도달 불가**다(telemetry 확증: smoke ON arm에 `0/108` 0건) — **동작은 의도대로, 로그 문구만 뒤바뀌었다**.

283. ★★★**(2026-09-22, PD-mux 좌표계 v2 선행 대조, GPU 0 — M1/M4/M5) preprint로 선행을 대조하면 camera-ready에서 판정이 뒤집힐 수 있다 — 그리고 "우리 발견"의 상당 부분은 기판의 출처가 이미 적어 둔 것이다.** (a) **계보**: upstream `sglang/srt/multiplex/`는 **MuxWise 저자들이 올린 MuxWise의 engine 층**이다 — PR #11592/#12275(`multiplexing_mixin.py` 209줄 + `pdmux_context.py` 163줄 신규), layer-wise prefill PR #7634(`jason-fxz` = **Xiaoze Fan**, MuxWise 5저자), 추적 이슈 #10813(`Raphael-Hao` = **Weihao Cui**, MuxWise 2저자)이 **MuxWise arXiv(2504.14489)를 "Related resources"로 명시**. MuxWise 3구성요소 중 upstream에 있는 것은 **engine뿐**이고 estimator·dispatcher 심볼은 **0건** ⇒ 우리 "agnostic"은 **MuxWise engine − estimator − dispatcher + hybrid `forward_split_prefill`** 이다(그 `adjust_stream_groups` 위에 upstream 저자가 남긴 `TODO(jason-fxz): This is a temporary demo` 주석이 그대로 있다). (b) **선행 보고 중복**: "분할을 고정해도 동거 때문에 decode가 느려진다"는 **MuxWise §3.3.1**(dense Llama-8B/70B, A100·H100, `nearly zero to about 30%`)와 **Bullet §3.2.3**(`isolated SM`에서도 memory/network 경합 잔존, decode가 prefill보다 경합에 민감)이 **둘 다 이미 보고**했다 ⇒ 우리 §1 rev44 residency 문장의 신규성은 **hybrid에서의 재확인 + 크기 차이**로 좁는다(★두 수의 직접 비교는 금지 — 기판 1GPU vs 8GPU TP8·모델·격자·측정량 상이). (c) **판본 함정**: Bullet의 arXiv v4에는 재구성 오버헤드 **측정값이 없어** 1차 감사가 "비교할 수가 없다"로 판정했으나, **camera-ready Table 5에는 `Resource Re-config (μs)` 행(Mean 4.1 / P99 5.9)이 있다** — 같은 이유로 "우리만 단일 GPU"도 거짓이다(Bullet §4.2.1이 A100 1장 평가). ⇒ **선행 대조는 게재 판본으로 하고, preprint로 한 대조에는 판본을 명시하라.** 우리 `s ≤ 0.04 ms`와 Bullet `4.1 μs`는 **같은 자릿수·다른 양**이다(device-level 상한 vs CPU-side 계측, green-context 인덱스 교체 vs libsmctrl 마스크 쓰기) — 우열 문장 금지, 금지문장 #18(`s` 2자리 이상 표기 금지) 유지.

284. ★★★**(2026-10-06, N3 shape B 2·3회차, claims-auditor rev6 델타 감사·결과 감사 + doc-steward 등재, GPU 지출은 3회차 컨테이너 3.838 h — 메모리 교훈 271의 정본 대응·rev6 R-1·R-2) 이벤트 라벨은 기록 시점의 상태다 — 이벤트가 상태 전환 전에 찍히면 '실현' 판정 입력으로 쓸 수 없고, 종료 이벤트·구간 내 작업 이벤트 같은 실현 증거로 판정하라. 단 실현 증거가 '부재 논증'(예: span 안 decode_iteration 0건)이면 기록기가 살아 있었음과 `dropped_events` 0을 함께 요구하라 — 기록기가 죽었거나 중도에 꺼진 자료는 부재 논증이 공허하게 통과한다(rev6 델타 감사 R-1 PHASE_EVENTS 중도 꺼짐·R-2 span 뒤 decode 생존; 교훈 232의 부재 논증판).** 2회차 `ABORT_FLOOR`는 입장 시점 `prefill_span_start` 라벨을 realized 판정에 쓴 데서 났고(교훈 271), rev6가 종료 이벤트·구간 내 `decode_iteration`으로 바꿨다. 델타 감사는 그 부재 논증이 fail-open임을 찾았다(PHASE_EVENTS 중도 꺼짐·decode 전부 삭제 자료가 valid) → R-1·R-2로 수리. 3회차 결과 감사는 입장 라벨 경쟁이 드물지 않음을 새로 확인했다(ON boot 37개 중 36개의 warm-up span_seq 6, N3VR-7 — 발생률·'rev5도 통과 가능' 인용 금지). 대응 `PROJECT_STATUS.md` "방법론 게이트" #260(신설). 상세 `workspace/engine-port/results/n3_capacity/{VERDICT_n3_rev6_delta_2026-10-06.md, VERDICT_result_n3_B_r3_2026-10-06.md §5}`.
285. ★★★**(2026-10-06, N3 shape B 3회차 결과 감사, claims-auditor + doc-steward 등재, GPU 지출은 컨테이너 3.838 h — N3VR-4·5) 예산 모형의 unit 부대비용은 boot 벽시계 프로브로 검증되지 않는다 — 입장→다음 입장 전체(boot + warm-up + bench 고정비 + teardown + 간격)를 같은 러너로 실측해야 한다. 예보 실패는 라벨 오염이 아니라 결측(n 부족)으로 나타나며, 오름차순 round의 결측은 상위 rate에 몰린다(rate와 상관된 결측 — k=10 같은 상위 용량 라벨이 결측 셀에 좌우된다). N3 3회차: 등록 예보 보통 48/48·최악 47/48 대비 실측 43/48(N3VR-4·5).** §8-7 6그룹 프로브(2026-10-05)는 boot 벽시계 59 s만 쟀고 '상수를 올릴 근거 없음'으로 결론 냈으나, 상수 `overhead_s` 121.0 s가 담는 unit 부대비용(boot + warm-up + 사후 + 간격)은 재지 않았다. 실측 중앙 170 s(+40%, 최악 코너 ×1.25 = 151 s보다도 +19 s)·bench +22 s·grid/obs unit 입장→다음 입장 중앙 293 s로 43/48. 입장 규칙이 시작 전에 거부해 라벨 오염은 없었고 대신 k=5/10이 결측(`UNRESOLVED`)이 됐다. 대응 `PROJECT_STATUS.md` "방법론 게이트" #261(신설). 상세 `VERDICT_result_n3_B_r3_2026-10-06.md §3`.
286. ★★★**(2026-10-08, N3 shape B 4회차 결과 감사, claims-auditor + doc-steward 등재, GPU 지출은 컨테이너 3.409 h — N3VR-17) 같은 seed·같은 채점 경로·같은 등록이라도 Job(GPU) 효과가 한 방향으로 공통 격자 36/36 셀에 나타날 수 있다 — 두 Job에서 라벨이 일치해도 재현으로 쓰지 말고, Job이 다른 arm 비교는 이 크기의 교락을 지므로 5-a(arm 비교)는 모든 arm을 같은 Job 안에서만 비교하라.** 3회차(GPU `c36b3c0c`)와 4회차(`024bced7`)는 도착열이 같은데도 4회차 통과 수가 모든 k에서 36/36 셀 ≥ 3회차(k=3: 26셀 >, 10셀 =, 0셀 <), TTFT p50은 36/36 셀에서 낮았고(중앙 비 0.985), floor 차는 +0.19%라 설명 못 했다. boot 104→52 s·단일 토큰 간격 > 100 ms 요청 3–14개→1개·warm-up 입장 라벨 경쟁 36/37→0/42가 함께 달라져 기전 미확정. k=3 구간 [0.15, 0.22)의 일치는 1요청 차 일치다(교훈 18·#11 Job 혼합 계열, 교훈 273의 반대 방향 확인). 대응 `PROJECT_STATUS.md` "방법론 게이트" #262(신설). 상세 `VERDICT_result_n3_B_r4_2026-10-08.md §11 N3VR-17·§12`.
287. ★★★**(2026-10-08, N3 shape B 4회차 결과 감사, claims-auditor + doc-steward 등재 — R-1) 관측자 판정의 "CI가 0을 포함하지 않는다" 조건은 효과 크기가 허용 안(±3%)이어도 FAIL을 낸다 — 러너 요약("ITL OK, TTFT 미확인")을 판정으로 옮기지 말고 등록 산출(`N3_RESULT.json` `observer.verdict`, `target.log`)을 읽어라.** 이 Job은 TTFT p50 +0.41% [+0.05, +0.84], ITL −0.72% [−1.53, +0.13]이라 크기는 작지만 TTFT CI가 0을 배제해 등록 판정이 `OBSERVER_FAIL`이다. 따라서 이 Job의 모든 N3 인용은 "PHASE_EVENTS ON 조건에서"로 시작하고 실현 분할 수치는 관측자 효과 미검증 하 기술값이다(N3VR-12). 반대로 "PHASE_EVENTS가 TTFT를 0.4% 늘린다"를 발견으로 쓰는 것도 금지(n=4, CI 경계 효과). 대응 `PROJECT_STATUS.md` "방법론 게이트" #263(신설). 상세 `VERDICT_result_n3_B_r4_2026-10-08.md §5·§10 R-1`.
288. ★★★**(2026-10-08, N2(3-a) 사전등록 draft rev1→rev8 감사 8회, claims-auditor + doc-steward 등재 — 새 게이트 번호 없음) 감사가 8회 이어지는 동안 매번 이전 감사가 보지 않은 축에서 死因이 나왔다(산포 0 → π → O → W_co D16 → 축약 추정량) — 이전 감사의 표·처방을 등록 상수로 승격하지 말고 재계산하라(게이트 #110·항목110 재확인), 처방자도 함께 죽는다(#113·항목113 재확인).** 감사 이력: rules(rev1) `NO-GO` D-1 → rev2 `NO-GO` D-2…D-6 → rev3 `NO-GO` D-7 → rev4 `NO-GO` D-8 → rev5 `GO-with-caveats` → rev6 `NO-GO` D-9 → rev7 `GO-with-caveats` → rev8 `GO-with-caveats`(死因 0, R8-1…R8-7, N2C-45…47). rev8 델타 감사는 축약기 τ·κ 경로가 원자료→창 추출을 하지 않아 "원자료 → probe.json의 유일한 등록 경로"가 거짓이고 κ 창을 바꿔 넣은 변이(B18·B19)가 생존함을 찾았다(→ D-8 부활 가능, R8-1, 프로브 전 수리 필수). 새 성능 판정 0건. 상세 `workspace/engine-port/results/n2_static_grid/VERDICT_n2_3a_*`; 대응 `PROJECT_STATUS.md` 최상단 (b″).
289. ★★★**(2026-10-11, N2(3-a) rev6–rev13 시행 장치 반복·설계 비교 감사 `REVIEW_ealpha_coload_design_2026-10-08.md`, doc-steward 등재 — 게이트 #264와 짝) 측정 도구의 운영 손잡이(창 길이 K)를 파일럿 측정값으로 정하는 규칙은 그 파일럿을 판정 입력으로 만들어 시행 장치(프로브→K 도출·검열·재시도)가 무한히 커진다 — 처치·측정량에 영향이 없는 손잡이는 넉넉한 상수로 미리 고정하라.** 사례: N2(3-a) rev6–rev13이 "프로브 결과(κ)로 최소 K를 정하는 규칙"을 시행하는 장치 구멍으로 8회 연속 감사를 소비했고, (A′)(K = (33, 15) 봉인 전 1회 유도 후 고정, 프로브→K 경로 판정 제외)로 해소했다. 한계: 고정 K는 "넉넉함"이 처치·측정량 불변일 때만 안전하다 — K가 측정량에 영향을 주면 이 교훈은 적용되지 않는다. 상세 `results/n2_static_grid/REVIEW_ealpha_coload_design_2026-10-08.md`, `PROJECT_STATUS.md` (a‴). 교훈 [[deconfound-measurement-lessons]] 277.
290. ★★(2026-10-11, AMD 설계 논의 rev1 감사 `reports/audit/2026-10-11_amd_design/AUDIT_amd_design_memo_rev1_2026-10-11.md` D1; 게이트 #265와 짝; 교훈 [[deconfound-measurement-lessons]] 278) **D1(설계 논의 문서도 '1차 결론'을 내는 순간 감사 대상이다 — 계산기의 고른 점(ctx·출력 길이·기판·L0) 하나로 결론 부호가 뒤집히면 결론이 아니라 뒤집힘 격자를 적어라).** 사례: rev1이 R(ITL 비용/TTFT 절감) 한 점으로 "ITL 비용 > TTFT 절감" 1차 결론을 냈으나 ctx·출력·기판·L0 선택으로 부호가 뒤집혔다(rev2는 뒤집힘 조건 지도로 교체: ctx 4096·출력 256·NVLink·L0 65 µs에서 R≈0.002–0.017, ctx≥8k·짧은 출력·PCIe·작은 L0에서 R>1). 새 성능 판정 0건·Claim 등급 불변. 상세 `reports/amd_design_discussion_2026-10-11.md` §0·§10.
291. ★★(2026-10-11, 같은 감사 D3; 게이트 #266과 짝; 교훈 278 다음 279) **D3(같은 저장소의 미감사 조성 수치라도 원 파일이 해석을 금지했으면 '방향'이라는 이름으로도 못 쓴다).** 사례: rev1의 per-type decode 백분율(≈5%/≈75%)이 미감사 조성 파일에서 왔고 원 파일이 해석을 금지했는데 "방향"으로 쓰였다 → NOT-YET-SUPPORTED, 백분율 일체 인용 금지(조성 재측정 전). 상세 `reports/audit/2026-10-11_amd_design/AUDIT_amd_design_memo_rev1_2026-10-11.md`.
292. ★★★**(2026-10-12, N2(3-a) 하네스 봉인 3회 재장부·첫 Job 셀 0 소모, doc-steward 등재 — 게이트 #267·교훈 280과 짝; 세 번호는 서로 다른 축) 변이 장부(수 시간)는 봉인할 바이트가 확정된 뒤 한 번만 돌린다 — 수리 → 좁은 감사 → Job 레이아웃 종단 시뮬레이션(preflight 포함) → 장부 → 봉인.** 사례: 2026-10-11~12 하루에 하네스 장부(코어 ≈91분·H ≈25분·JH ≈78분)를 H17-8·H17-9·H17-10이 차례로 무효화해 3회 재실행했고, 로컬 Job 레이아웃 시험이 preflight를 건너뛰어 첫 Job `pdmux-n2-static-grid-52a3b97-20261011182211`을 preflight exit 4·셀 0으로 소모했다(N2C-85·86, 판정서 `workspace/engine-port/results/n2_static_grid/VERDICT_n2_3a_harness_h17_10_2026-10-12.md`). 이는 교훈 270(로컬 레이아웃 통과 ≠ Job 실행 레이아웃)의 **재확인 追記**이며 새 번호 없음. 한계: 러너 단축(겨냥 시험 먼저·병렬)은 장부 의미를 바꾸지 않는 한에서만이고 다음 재개봉 회차 몫이다. 새 성능 판정 0건·Claim D/E·HE0·게이트 #6 불변.
293. ★★★**(2026-10-13, N2(3-a) Job-EA 결과 감사 — claims-auditor + doc-steward 등재, 게이트 #268·교훈 281과 짝; 세 번호는 서로 다른 축) 기판 잡음으로 분류한 변수(전력·SW power cap·클럭)도 처치와 완전히 공변할 수 있다 — 기판 telemetry는 판정량의 분자·분모 창 단위로 정렬해 공변 여부부터 검사하라.** 사례: Job-EA에서 C 창 64/64가 GPU SW power cap 아래(1325–1361 MHz)였고 A1·A2 128/128은 cap 밖(1410 MHz)이어서 ρ ≈ 1.16이 '동거 + 전력 한도 클럭 하락' 합성값이 됐다 — 이 노출은 사전 검사로 잡히지 않고 재집계 후에야 발견됐으며 등록 caveat N2C-20(boot 간 열·클럭)은 창 간·boot 안 노출을 다루지 않았다. 판정서 `workspace/engine-port/results/n2_static_grid/VERDICT_result_n2_ea_7e09cc3_2026-10-13.md` §9-1, N2C-102·103. 새 성능 판정 0건.
294. ★★★**(2026-10-13, 같은 감사 — 게이트 #269·교훈 282와 짝) 같은 관측의 재진술을 두 번째 증거로 세지 마라(교훈 9 계열).** 사례: "ρ는 D·b·c에 무관"(사후 동등성, D 두 수준, 공통 cap)과 "증가분 ∝ A_on(곱셈성)"은 같은 관측의 두 서술인데 서로를 뒷받침하는 것처럼 쓸 위험(금지 35). 판정서 §9-2, N2C-104.
295. ★★★**(2026-10-13, 같은 감사 — 게이트 #270·교훈 283과 짝) iteration 단위 강도(tok/iter)는 iteration 길이와 섞인다 — 시간 단위로 환산하고 처치 축과의 공변부터 확인하라.** 사례: "동거 iteration당 prefill 진행량 5배"는 decode iteration 길이 차이에서 온 것이고 시간 단위 처리율 차는 ≈1.4배이며 D(prefill 64 대 92 SM)와 완전 공변 — "prefill 강도와 무관" 프레이밍 `REFUTED`(금지 36). 판정서 §9-3, N2C-105. ★판정서 §9-4(처방 실현가능성은 기존 프로브 산출물부터 대조: `-lgc` rc=4가 2026-10-07 프로브 `job-x3lzellrkm8z`에 이미 있었는데 result-analyst가 "미확인"으로 씀)는 **기존 게이트 #113 재확인이며 새 번호 없음**.

---

## 4. 살아있는 문서 (이것만 참조)

| 문서 | 역할 |
|---|---|
| **CONSENSUS.md** (이 문서) | **정본** — 확정/철회 상태 |
| **`per_layer_type_postmortem.md`** | ★**per-layer-type 구제 시도→기각 kill-chain**(시도 A–H, 두 조건 C1 lever·C2 착취 관점) |
| **`research_arc.md`** | ★**연구 아크 전사** — 출발점→현재의 단계별 시작논의/촉발지표/해소지표/부정사유(수치 포함). CONSENSUS의 서사 짝. **§S-M = 서빙 수준 반증 지점(등급별) · 측정 환경(E1–E4) · 결론의 유효 경계** |
| **`longcontext_trace_plan.md`** | ★**계획 문서**(L−1 이상은 측정 전) — 실 trace를 long-context로 전환하는 문제. 동기(Diff A는 L≥3k서 열림) vs 정직한 반론(Diff B는 long-L서 닫힘) · 하드 블로커(Zamba2 ctx 4096 / goodput SLO 붕괴) · 단계 L0–L3. ★★★**L−2(Stage 0) 게이트는 2026-07-26 non-binding으로 "실행·확정"됐다고 기록했으나 2026-07-28 claims-auditor 감사(C1 CONFIRMED)로 무효 — 게이트는 사실상 미실행이었다**(아래 `stage0_verdict_2026-07-26.md` 참조), L−1 이상은 "게이트 실패로 보류"가 아니라 "게이트 미실행". ★**§5·§8 갱신(2026-09-21, doc-steward — `paper/venue_positioning.md` §0.2 prior-art 조사 전파, GPU 0·새 측정 아님)**: trace 후보 표에 TraceLab(arXiv 2606.30560, CC BY 4.0, prefix/append 분리로 캐시 적중 가정 없이 residency 스윕 가능)·Azure-2024(CC-BY) 추가, 순위 TraceLab > Mooncake(Apache-2.0, `bench_serving` 로더 내장, block hash 보유) > Azure-2024, BurstGPT/FineServe/ServeGen/Copilot trace는 각기 부적합·라이선스 불명·비공개 사유로 제외(§5 표 참조). **§8 "미결정: radix-cache 정책"이 residency 트랙의 선결 게이트로 승격** — Mooncake가 최유력 후보가 되면서 그 block hash가 radix cache ON/OFF 결정(현재 `--disable-radix-cache`)을 강제하기 때문(미결정이라는 사실 자체는 불변, 새 결정 없음). ★★**§4.3 재배정(2026-10-04, doc-steward — claims-auditor `AUDIT_slo_method_2026-10-04.md` P-7, 사용자 승인)**: "Primary=절대 class SLO+SLO-scale sweep, Secondary=prefill-normalized slowdown"·"floor=목표 SM" 처방이 **A′**(`reports/slo_definition_rationale_2026-10-04.md`)로 대체됨(사유: 8192 너머 외부 절대 class 값 부재·arm별 floor의 D2 위반). 원문은 취소선 유지, 삭제 아님 |
| **`stage0_verdict_2026-07-26.md`** | ★★★**Stage 0(long-ctx L−2) 원 판정 — 2026-07-28 판정2/판정3 철회(C1 CONFIRMED, §1-21)**. coupled 스윕 confound 진단(판정1)만 생존, "de-confounded D16≡D108 null" 결과는 D108 앵커가 실은 decode 16 SM이었음이 확인돼 무효. 이력 보존용, 새 분석 근거로 재인용 금지(단독으로는) — 재인용 시 §1-21 전문과 병기 |
| `results/slo_sched/lengthnorm_slo_reanalysis.md` | ★**길이-정규화/tight SLO 재계측**(§1-16) — HE0가 SLO 엄격도 의존임을 기존 벤치 재분석으로 확정. 스크립트 `reanalyze_lengthnorm_slo.py` |
| **`serving_slo_survey.md`** | ★**실 서빙 SLO 관행 조사**(§1-16 후속) — 프로덕션 인터랙티브 TTFT(chat 300/voice 150/code 100/RAG 400ms)가 전부 tight regime; 우리 3s=batch async. DistServe SLO-scale sweep=표준. goodput 메트릭 비판. ⚠️**정정 배너(2026-09-07)**: §2의 "DistServe SLO scale=무경쟁 단일 요청 실행 지연의 배수" 귀속이 1차 출처와 불일치(실제는 Table 1 절대 SLO의 선형 배수, 무경쟁 배수는 Splitwise/Mooncake/LoongServe) — 문서 §2에 정정 배너 부착, 상세 `CONSENSUS §3` 항목112 |
| **`interactive_slo_retune_plan.md`** | ★**tight-SLO 컨트롤러 재튜닝 + P90-attainment 직접 측정**(§1-17) — §9에 최종 결과(HT0 확정, d44≫동적). 하네스 `results/slo_sched/interactive_bench.sbatch` |
| `../../workspace/engine-port/results/s8_frontier/DESIGN.md` | ★★**E1 프론티어 하네스 설계·전사**(§4.3.1–4.3.16) — 사전등록·버그 수정·게이트 이력의 정본. §4.3.9=`g` 격자 한정 은퇴, §4.3.10=`A_free` 대체 조건부 추정량[AUDITED, blocking 스윕만 UNAUDITED], §4.3.11=`PDMUX_STICKY_PARTITION` 구현 사실, §4.3.12=sticky 런 사전등록(`G_LEVER`/`G_FLAT` 미결정), §4.3.13=C2→`G_LEVER` 앵커 경로 폐기[AUDITED, §0 신규 최상위 열린 항목], §4.3.14=D=54 측정 취소+keepalive 재현성 결함[일부 미감사]+C2 residency 워크로드 장치 산물[AUDITED], §4.3.15=§0 이분법 유지 불가·세 번째 후보 실측 문서화[감사자 재프레이밍 UNAUDITED, result-analyst 독립 재현 PARTIAL INDEPENDENCE, 성능 판정 0건, S2(GPU) 대기], **§4.3.16=S2(job 873015) 독립 재현 CONFIRMED(scoped) — §0 최상위 열린 항목 behavioural 종결, E1은 4가지 독립 사유로 미개방, 성능 판정 0건[claims-auditor CONFIRMED, 2026-08-05]** |
| `../../workspace/engine-port/results/s2_sticky/S2_REPLICATION_2026-08-05.md` | ★★★**S2(job 873015) 독립 재현 전문 — claims-auditor CONFIRMED(scoped), 2026-08-05.** §0 3지선다의 behavioural 종결(pooled ITL p50 d16 28.92ms/d54 12.04ms, 사전등록 구간 적중), 기전(스냅샷 샘플링 케이던스) 독립 도출, d54 companion 미스·§4.3.12(f) 판별예측 설계상 미판정·결과 게이트 0개(방법론 게이트 #9 네 번째 재발)·`S2_ANALYSIS_2026-08-04.md` 계측 오류 정정 기록, "등재 금지" 표 포함. **재현 스크립트는 아직 리포지토리 밖(에이전트 scratchpad)** — 이관 필요, 별도 작업 |
| `../../workspace/engine-port/results/s2_sticky/S2_ANALYSIS_2026-08-04.md` | result-analyst의 S2 1차 분석(정본 아님, claims-auditor 재현으로 대부분 확인됨) — **61–64행 "Instrument check" 문단은 2026-08-05 정정 표시됨(원문 보존)**: 케이던스 ~2.0ms는 decode-idle 값, decode-busy 조건부는 0.177–0.465s. 정정 전 그 문단 인용 금지, 나머지 수치는 유효 |
| `../../workspace/engine-port/results/s8_scaleup/NOTES_D54_ANCHOR_2026-08-03.md` | ★**D=54 앵커 취소 기록**(미추적) — keepalive 토큰 초과로 인한 s8_scaleup 재현성 결함[미감사, 코드/로그 직접 검증] + C2 high-residency=워크로드 장치 산물 독립 수렴 3경로[AUDITED]. 상세는 `DESIGN.md` §4.3.14·CONSENSUS §1-29 |
| `bench_noise_root_cause.md` | ★벤치 노이즈 근본원인(메트릭 절벽)·3× 하네스 버그·HE0 구조적 이유 |
| `../../workspace/engine-port/results/slo_sched/CEILING_CENSORING_DIAG_2026-08-05.md` | ★★**§1-13 각주 직접 검정 — claims-auditor AUDITED(2026-08-05), 정본 반영 완료.** 헤드라인 논증(§3.4 임계 사다리·§5 근거5·§3.5 "지배" 서술·§4 C2 정성 대조·§3.6 "gpu39 3중 사다리")은 REFUTED(정정 표시, 원문 보존); 각주 자신의 결론(LO 이중 절단·레버 실재)은 다른 증거로 CONFIRMED. 상세 §1-13·§3 항목24·25 |
| `realtrace_findings_and_open_branches.md` | 실 trace 검증 + 얽힘 기전 + 남은 갈래(트리거/행동모델) 상세 |
| `slo_aware_scheduling_design.md` | SLO-aware track 설계·실측 전사(§C–§HE2-3, Step D/E/F/G) |
| `policy_comparison.md` | 정책 taxonomy·메커니즘 (⚠️ §goodput 수치는 no-cudagraph·구벤치 — §1·§2 우선) |
| `system_vs_engine_vs_sim.md` | fidelity ladder (sim/engine/full-system 편향 분리) |
| `prefill_vs_decode_execution.md` | prefill/decode 실행 특성·knee 기초 |
| `sm_policy_report.html` | layer-aware 원자료 기록(死 트랙, 이력용. §coordinated 개정 미완 = stale) |
| `paper/venue_positioning.md` | ★**전략 문서(2026-07-24, 2026-07-25 §0.1 갱신, 2026-09-21 §0.2 신설)** — 투고 positioning. claim/evidence 아님, CONSENSUS/matrix 판정을 인용·요약만 함. 새 증거 근거로 쓰지 말 것. §0.1 = 신규성 축(disaggregation→multiplexing) 정정 + negative (A)/(B) 분해 + green-context vendor-primitive 방어 + 벡터2 게이트(cross-substrate 이식 철회 → Transformer-control on green-context). ★**§0.2(2026-09-21, venue-strategist prior-art 조사, 새 서빙 측정 아님)**: "워크로드 트렌드가 residency(PD 동거 wall-clock 비율)를 키운다"는 **주장 불가** — 토큰비(input:output)는 1차 근거 풍부하나(TraceLab arXiv 2606.30560·GitHub Copilot arXiv 2608.00101·Azure LLM Inference Dataset 2023/2024·Mooncake FAST'25·vLLM AgentX 블로그·OpenRouter arXiv 2601.10088), **residency 자체를 보고한 1차 데이터는 0건**(PD-mux 선행 DuetServe·MuxWise·Nexus·Bullet 전부 미보고 — 문헌 공백으로 주장 가능). residency 축이 정당한 이유는 트렌드가 아니라 **내부 타당성**: DuetServe 원문이 "prefill isolation은 prefill이 iteration latency의 큰 비중일 때 최유리, decode-heavy regime은 원래 경합이 적다"고 명시하는데 저장소 자체 진단 셋(E2C-21 prefill 유휴 86–89%·longctx_conflict 2F9·λ0 실현 분할 불일치)이 정확히 그 regime을 가리킨다. §6의 MuxWise "게재처·수치 검증 필요" 상태 **해소**: ASPLOS'26 확정(DOI 10.1145/3779212.3790236), 평균 2.20×/최대 3.06× goodput, 주 testbed 8×A100-80GB(+H100/H200) — 저장소 자기정정("132 SM=H100/H200급")과 정합. 금지 주장 목록 등재(트렌드→residency, residency-large서 동적 승리, layer-aware 부활, 배율 직접비교, ServeGen/Copilot으로 "실험했다"). trace 후보 순위는 `../longcontext_trace_plan.md` §5로 전파(TraceLab>Mooncake>Azure-2024, radix 결정이 선결 게이트로 승격). 학회: MLSys 2027 마감 **2026-10-30 20:00 UTC**(10쪽) — GPU 부재+SLURM 블로커로 이번 사이클 비현실적, §4 갱신. 전문은 §0.2 본문(2026-09-21) |
| `spatial_decoupling_design_review_2026-07-25.md` | §1-20 disaggregation 기판 실현가능성 설계 검토. **§1(신규성)은 위 `venue_positioning.md` §0.1로 부분 supersede**(문서 상단 HISTORICAL 노트), §2–§5(SGLang v0.5.10 기판 file:line, long-ctx 게이트 연결점)는 유효 |
| `../../workspace/engine-port/results/p1_opint/P1_OPINT_RESULT_2026-08-05.md` | P1 운영점(cudagraph-ON) 대조 판정서(jobs 873944/873945). **본문의 percentile-bootstrap CI·"임계 사다리 전 구간 부호 불변"·"rep 부호 5/5" 서술은 2026-08-06 통계 방법 층 정정(§1-1 rev13·§3 항목27)으로 갱신됨 — 재인용 시 CONSENSUS §1-1(rev13) 병기 필수**, 원 문서는 수정하지 않음(이력 보존) |
| `../../workspace/engine-port/results/p1_gates/verify/` | ★★★★**2026-08-06 통계 방법 층 정정의 1차 산출물**(claims-auditor Gate 2 감사 2회 + result-analyst 독립 재현) — `verify_c1_coverage.py`(bootstrap coverage MC)·`verify_c2_c3.py`/`verify_c2_pvalues.py`(t-CI 재채점)·`verify_c3_boundary.py`(임계 사다리·vacuity 경계)·`verify_c1_unpaired.py`/`verify_c1_othern.py`(unpaired·타 n coverage) + `*.json`/`*.log`. **Gate 1/Gate 2가 진행 중인 디렉터리이므로 편집 금지, 인용만** |
| `../../workspace/engine-port/results/p1_gates/gate1/` | ★★★★★**Gate 1(job 874478, 2026-08-06) 원자료 — claims-auditor 감사 완료, 조건부 채택, 새 성능 판정 0건.** `gate1_result_874478.txt`(판정 출력)·`PREREG_GATE1_2026-08-06.md`(사전등록+부기1·2)·`gate1_analyze.py`(coverage guard 포함 분석기)·`gate1_telemetry_874478.jsonl`·`gate1_srv_874478.log`(근거 인용원, `:32`가 분할표 근거). 874465(1차 시도, 절단된 창)도 같은 디렉터리에 보존(비교용). **전문은 CONSENSUS §1-1 Gate 1 블록·§3 항목28·29 — 수정 금지, 인용만.** ★★★★★**같은 디렉터리에 G1-b(job 875293, 2026-08-07) 후속 — 사전등록 철회 규칙 발화, 새 성능 판정 아님.** `PREREG_G1B_2026-08-07.md`(사전등록)·`gate1b_result_875293.txt`(판정 출력, rate{2,3,4,6}). rate6에서 `(54,54)` 시간가중 8.37% 관측 ⇒ Gate 1의 "단일 분할 고정" 문장을 **철회**(rate2·3·4 인용 가능 셀은 불변). **전문은 CONSENSUS §1-1(rev15, "★실질 산출 1" 철회 블록)·§3 항목30 — 수정 금지, 인용만.** ★★★★★★★★**같은 디렉터리에 G1-c(job 877974, 2026-08-11) 후속 — Gate 2-S Granite r3·r4 §5.6.1 명명 제한 조건부 해제, 새 성능 판정 아님, 크기 인용 셀 확대 아님(불변, Zamba2 r2 하나).** `PREREG_G1C_2026-08-11.md`(사전등록)·`gate1c_result_877974.txt`(판정 출력, rate{2,3,4,6})·`gate1c_analyze.py`(분석기)·`runtime_source_manifest_gate1c_877974.sha256`(877757과 15/15 바이트 동일)·`manifest_diff_gate1c_877974.txt`. **전문은 CONSENSUS §1-1(rev22, 2026-08-11 G1-c 블록)·§3 항목41–43 — 수정 금지, 인용만** |
| `../../workspace/engine-port/results/p1_gates/gate2/` | ★★★★★**Gate 2 rev4 본 캠페인(jobs 875344/875346, 2026-08-07) 원자료 — 메인 세션 원자료 독립 재현 확인(2026-08-09), claims-auditor 감사 기록 위치 미확인, 새 성능 판정 아님(정본 반영 복구).** `g2_report_zamba2-27b_875344.json`/`g2_report_granite-40-h-micro-base_875346.json`(`per_arm_x60` 포함 판정 산출)·`g2run_875344.out`/`g2run_875346.out`(실행 로그)·`g2_analyze.py`(분석기, `:538-543`이 primary A3-vs-A4 계산, `:734`가 A2 서술 위치 — R1′/R2′는 이 스크립트가 계산 안 함). **전문은 CONSENSUS §1-1(본 캠페인 블록, rev17)·§3 항목34 — 수정 금지, 인용만.** ★★★★★★**E-A(mixed-chunk 레버, jobs 875654/875657/875661, 2026-08-08~09) 원자료 — claims-auditor 감사 완료, 판정 조건부(문구 강한 제한), 새 성능 판정 아님(fused-측 조율 진단).** `PREREG_G2EA_2026-08-07.md`(사전등록+§14 자기인지 위험)·`g2ea_report_zamba2-27b_875657.json`/`g2ea_report_granite-40-h-micro-base_875661.json`(판정 산출)·`g2earun_875657.out`/`g2earun_875661.out`(실행 로그)·`g2eaprobe_875654*`(Stage 1 레버 실현 확인, HOLB jsonl 포함)·`g2ea_analyze.py`(분석기, `:662-680`이 방법론 게이트 #31의 근거). **전문은 CONSENSUS §1-1(E-A 블록, rev16)·§3 항목31–33 — 수정 금지, 인용만.** ⚠️**같은 디렉터리의 `PREREG_GATE2_2026-08-06.md`는 커밋 `c47fad0`으로 §14 addendum이 반영돼 워킹트리 클린이다(2026-08-09 확인 — "미커밋" 기록은 stale, 정정)** — 단 §11-3(3차) 감사는 면제된 채 제출됐다는 사실(§14.1)은 불변이라 "감사를 통과한 사전등록"으로는 여전히 인용 금지(인용 금지 목록 항목12). G2CTRL(`PREREG_G2CTRL_2026-08-07.md`)도 커밋 상태 확인됨(2026-08-09) — 동일 정정. ★★★**HOLB G5 재채점 + 874601 G3 라벨 정정(jobs 874601/874602/874632/874633/874635, 2026-08-09) — 새 성능 판정 아님.** `g2holb_g5_tost_rescore_2026-08-09.json`(72셀 전량 재채점 산출, G5=UNDETERMINED)·`g2holb_g5_tost_rescore.py`·`g2holb_g5_tost_summary.py`·`g2holb_report_zamba2_874601.json`(sha 추출 `KeyError` 하네스 결함 원자료). **전문은 CONSENSUS §1-1(rev18, 2026-08-09 두 번째 정본 반영 건 A/B절)·§3 항목35 — 수정 금지, 인용만.** ★★★**job 876699(T4-1, 2026-08-09~10) TIMEOUT 사후분석 + 공유 하네스 무한대기 수정 + Gate 2-S 설계 감사(2026-08-10) — 새 성능 판정 아님.** `g2det_876699.out`/`g2det_876699.err`(52분 스톨·SLURM TIMEOUT 원자료)·`g2det_analyze.py`(2026-08-10 수정, `on_clean` NO-VERDICT 가드)·`g2_holb_phaseA_lib.sh`(`:102-139`이 사건 경위·180s 근거 주석)·`PREREG_GATE2S_2026-08-09.md`(rev1–4, 3회 NO-GO 감사 이력, §0.0.A/B). **전문은 CONSENSUS §1-1(rev19, 2026-08-10 세 번째 정본 반영 건 A/B/C/D 블록)·§3 항목35(개정)·37 — 수정 금지, 인용만.** ★★★★★★★**Gate 2-S 첫 유효 결과(jobs 877756/877757, 2026-08-11) 원자료 — claims-auditor 적대 감사 "조건부 등재 가", 새 성능 판정 아님(별도 트랙, §1-1 대체 아님).** `g2s_report_zamba2-27b_877756.json`/`g2s_report_granite-40-h-micro-base_877757.json`(판정 산출, `design_conformance.conformant=true`)·`g2s_status_zamba2-27b_877756.json`/`g2s_status_granite-40-h-micro-base_877757.json`(`MEASURED_AND_SCORED`)·`g2s_analyze.py`(`:63`이 방법론 게이트#20 새 사례의 근거)·1차 실패 이력 `g2s_report_*_877107/877109`(하네스 결함, primary 0개). **전문은 CONSENSUS §1-1(rev20, 2026-08-11 블록)·§3 항목18(개정)·34(개정)·38·39 — 수정 금지, 인용만.** ★★★★★★★★**G1-c(job 877974, 2026-08-11) 반영 — `PREREG_GATE2S_2026-08-09.md` §8.9에 사후 addendum(정오표, 원문 미수정) 추가.** addendum은 (a) Granite r3·r4 전제 VERIFIED 승격 (b) 그 승격이 명명 층에만 미치고 크기 인용 자격(F-계열 gate 산출)에는 미치지 않음을 코드로 확인 (c) Zamba2 근거표의 pop-C 인용을 제거하고 양 모델 공통 근거를 `max(decode_bs)<36`으로 좁힘 (d) G1-c의 `t_total_s` 인용 금지 추가, 4가지를 담는다. **전문은 CONSENSUS §1-1(2026-08-11 G1-c 블록, rev22)·§3 항목41–43 — addendum 자체는 사전등록 판정 규칙을 바꾸지 않음, 인용만.** ★★★★★★★**E1 addendum(jobs 877756/877757 재집계, GPU 증분 0, 2026-08-11) — claims-auditor 적대 감사 완료, 판정=등급 하향된 조건부 채택(4셀 전부), 새 성능 판정 아님.** `PREREG_G2S_E1_ADDENDUM_2026-08-11.md`(사전등록, §0의 post-hoc 자백 포함)·`g2s_e1_premise.py`(구현, `gate1b_analyze.py`에서 통계량·문턱 동사 수입 — `g2s_analyze.py` 미수정·미import)·`g2s_e1_premise_877756_877757.json`(4셀 pooled/rep별 max·무결성 진단·상태, 4셀 전부 `VERIFIED_AT_SAMPLED_INSTANTS`). E1 §2.5가 주장한 "G1-b/G1-c보다 밀도 페널티를 덜 받는다"는 **반증**됐다(결정 관련 pop-A 관측 수 5–6× 적음) — 실질 우위는 반복수(n=10)·셀 일치뿐. **전문은 CONSENSUS §1-1(2026-08-11 E1 addendum 블록)·§3 항목44·45(신규)·18·39(재발 追記) — `g2s_analyze.py`는 재현성 보존을 위해 수정하지 않음(`PREMISE_LABEL`·아카이브 `premise_labels`가 Granite r3·r4를 여전히 `unverified`로 고정하는 것은 알려진 결함으로 등재, 문서 층에서만 승격됐다는 정오표 병기 필수), 수정 금지·인용만.** |
| `../PRIZE_SIZE_ARGUMENT_2026-08-16.md` | ★**"상금 크기"(P-dyn 추가 이득) 논증 — rev3, 정본 rev32 반영본, 2026-08-16 doc-steward 등재(생성은 다른 병행 세션, GPU 지출 0).** claims-auditor 적대 감사 완료(기준1 CONFIRMED(강화)·기준2 PLAUSIBLE(조건부)·기준3 CONFIRMED). 결론 = 원 사양(C2 탄력도+도달 가능 영역+§1-20 coupling tax 조립)은 **성립 불가**(축 A는 §3 항목17·21·25가 REFUTED한 격자 이전의 4회차, C2-R 재확인으로 **원리상 영구 정지**) — 대신 §1-13 각주 E/F(n=4, 정본술어)의 **scoped 천장 진술**(LO/HI argmax 동일 static d44, 완전 예지 오라클 이득=점추정 0)을 복원. ★부수: §1-19 "+2.1%"가 claims-auditor 1차 재계산(당시 **독립 재확인 전**)으로 phase-mean/pooled 집계·legacy/정본 술어에 따라 +2.3%~+6.1%~미정의(phase B 전 arm 0%)로 갈리는 **집계·술어 산물**임이 드러남 — **이 재계산은 2026-08-16 R1(아래 `ORACLE_REANALYSIS_2026-08-16.md` 행)에서 result-analyst 독립 재현으로 확정됐다**(§1-19 참조, 등급 상향 아님). doc-steward 라우팅으로 §1-4·§1-19·§1-20 소비처(matrix·roadmap)·§5-5·§1-17에 인용금지/스코프 정정 5건 전파(이 표 항목이 그 정정을 기록한 rev). 새 성능 판정 0건·정책 순위 변경 0건. |
| `../../workspace/engine-port/results/slo_sched/ORACLE_REANALYSIS_2026-08-16.md` | ★★**R1(he2 재채점 provenance 확정)·R2(sgptv TTFT⊗ITL 분해) — rev2, result-analyst 산출 + claims-auditor 적대 감사 완료(2026-08-16), GPU 0 · 새 서빙 실험 0건, 정본 등재 완료(doc-steward, 같은 날).** 위 `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §5가 지정한 선행 재분석. **R1**: §1-19 "+2.1%" provenance 확정(phase-mean +2.28/+2.35% ↔ pooled +5.88/+6.12%, 정본술어로는 오라클 미정의) + §1-20 "+16%"가 정본술어에서도 견딤(+16.54%)이나 ITL 도너 동률로 "116"이 tie-break 의존 + TTFT 임계 ±10%에서 크기 0.00~+19.75% 요동(§1-19·§1-20 참조). **R2**: §1-32(신규) — "+16%" 크기는 sgptv rate-swing 격자에서 재현되지 않으나(최대 +5.64%) "116>108 coupling tax 없음"은 결정량이 항등식이라 등재 금지(d54/d64 미실행). **코드 결함**: `he2_bench.sbatch:92`가 게이트 #7 버그(`dur=max(dur,d)`) 잔존 — `HE2_RESULT` 라인 인용 영구 금지(정본 숫자 자체는 `sum(dur)` 독립 재계산으로 무사). rev1→rev2 사이 claims-auditor 지적 6건 + 재현 경로 결손 1건(3회차, 등재 시점에 닫힘) 반영. **새 성능 판정 0건 · 등급 상향 0건.** 스크립트 `oracle_reanalysis_2026_08_16.py`, 수치 `oracle_reanalysis_2026-08-16.json`. 정본 반영 = §1-19·§1-20·§1-32(신규)·§3 항목39(追記)·59(신설), `PROJECT_STATUS.md` "다음 실험 gate" #14–16(신설)·"방법론 게이트" #40(신설) |
| `../../workspace/engine-port/results/slo_sched/G16_RESULTS_2026-08-17.md` | ★★★**G16 캠페인 결과(rev2, claims-auditor 적대 감사 완료, 2026-08-17) — R2 결정량②(§1-32)의 재정식화판 산출, 양 phase `ITL_SATURATED`, 정본 등재 완료(doc-steward, 같은 날).** H-1~H-8 판정·exact `Δ_SLO` band·A-2 residency 스코프 크기·`gap_upper` 비식별 구조 전문은 §1-33. 사전등록 `PREREG_G16_RULES_REV3_2026-08-16.md`(addendum C/D/E) · 수치 `G16_RESULTS_2026-08-17.json`(`analyzer_sha256=bac783be…[★2026-08-23 정정 [CS-OK]: 폐기된 중간 판본을 지목하려면 그 값을 써야 하므로 의식적 면제 — 디스크·JSON 자기기록은 `bac783be…`다]`) · 감사 재현 경로 `audit_g16_results_2026-08-17/`·`audit_g16_prereg_c93_2026-08-17/`·`audit_g16_saturation_2026-08-16/`·`residency_scope_2026-08-17/`. **새 성능 판정 0건 · 정책 순위 변경 0건.** ★**"gate #16을 닫았다"고 쓰지 말 것**(원문 문턱 판본은 rate 축에 잔존). 정본 반영 = §1-33(신설)·§3 항목65·66(신설), `PROJECT_STATUS.md` "다음 실험 gate" #16(갱신)·"방법론 게이트" #45·46(신설) |
| `../../workspace/engine-port/results/s8_scaleup/G13_RESULTS_2026-08-21.md` | ★★★**gate #13 job-축 캠페인 결과(2026-08-21, 메인 세션, 사전등록·블라인드·감사 완주) — 양 arm `PASS`(강한 지지(범위 한정)), 정본 등재 완료(doc-steward, 같은 날).** `σ̂_job`(M8 0.063%·Ha8 0.190%)이 설명 대상 격차(5.12%·9.20%)를 3×UB95 기준 각각 18.4배·4.9배 못 미친다. 사전등록 `PREREG_G13_2026-08-20.md`(§10 감사 부록) · 실행기록 `G13_CAMPAIGN_LOG_2026-08-21.md` · 원자료 `G13_ANALYSIS_2026-08-21.json`+`_REFUSED.json`(자기거부 증거). **성능 판정 0건**(분산 측정)·HE0 불변. ★**"gate #13을 닫았다"고 쓰지 말 것**(불변) · **`Δ_batch` 미측정**(배치 축 없음) · 노드 성분 계수 0.400·유효 df≈1(≥3노드 부분 미충족) · `grand_mean_r` arm 비교·2.91/3.058/3.114 대조 금지(인용정지 (a)(b) 해제 없음). 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(신설 행)·#17(2026-08-21 갱신)·"방법론 게이트" #51(신설) |
| `../../workspace/engine-port/results/s8_scaleup/S0A_VERDICT_2026-08-20.md` | ★★**S0(a) 부팅 내부 잔차 측정 — rev2(2026-08-21 doc-steward 등재, claims-auditor 감사 REFUTED로 초판 결론 철회).** *"C-g의 전제가 성립하지 않는다"*는 **철회**, 비용 정합 재판정 결과는 **"C-g 이득은 교대 속도의 함수"**(부팅당 8구간 교대는 승, 4·2구간은 패). `r`이 창 의존량임을 신규 등재(Ha8 30s 3.025 vs 60s 3.116, 정본 채택구간 밖). ★**게이트가 아니다**·gate #13 불변(S0(a)는 임계경로 밖). 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #17(2026-08-21 갱신)·"방법론 게이트" #53(신설) |
| `../../workspace/engine-port/results/slo_sched/{PREREG_G18_PROBE_2026-08-20.md,G18_RATE_VALUE_2026-08-20.md}` | ★**gate #16 rate-축 내부 구간 프로브 — 2026-08-21 doc-steward 등재, 트랙 보류(HOLD).** rev1 규칙층 REFUTED → rev2 NO-GO(새 死因 5건) → 사용자 결정으로 보류(gate #13 완주 후 재개 판단). ★**정본 오염 경로 발견·수리**(`g16_analyze.py:953` 글롭 매치, 실제 오염 0건) — `G18_RATE_VALUE_2026-08-20.md` §6이 그 대응. `G18_PROBE_STOP` 존재, 피더 재기동 금지. **gate #16 불변**(닫히지 않음). 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #17(2026-08-21 갱신)·"방법론 게이트" #54(신설) |
| `../../workspace/engine-port/results/kernel_mech/DESIGN_KERNEL_MECH_REV3_2026-08-20.md` | ★**kernel_mech rev3(Stage A 전용) — §3 차단 2건 설계 본문 수리(2026-08-21 1차 세션 doc-steward 등재)** → ★★**§10-F 재감사(2026-08-21 2차 세션): `NO-GO`, 차단 5건**(cell B 문턱 0.98 도달 불가·cell A 문턱 D=16서 비변별·realized 추정량 편향·cell D residency 검증 부재·`gap_frac` 분모·인덱스집합 미정의). §3.1 셀 라벨을 realized로 판정(시간가중 조건+혼합구간 폐기) · §3.2 `gap_frac` 항등식 가드(union 정의+변이 테스트)라는 1차 세션의 수리는 두 차단을 닫지 못했고 새 결함 3건을 냈다. 후보 (vi) 클럭 2차 강등. Stage B 폐기(P1 프로브, 2026-08-20)는 불변. → **rev4-lite → rev5로 재설계**(아래 행 참조). 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #17(2026-08-21 3차 갱신) |
| `../../workspace/engine-port/results/kernel_mech/{DESIGN_KERNEL_MECH_REV4_2026-08-21.md, DESIGN_KERNEL_MECH_REV5_2026-08-21.md}`, 감사 `audit_kernel_mech_rev5_2026-08-21/VERDICT.md` | ★★**kernel_mech rev4-lite → rev5 — 규칙층 `NO-GO` 연속(2026-08-21 2차 세션), 세 판본 통산 3연속(rev3 재감사 5건·rev4-lite 8건·rev5 7건), 전부 하네스 착수·GPU 지출 전.** rev4-lite 死因(8건, 대표): `T_step`을 NVTX(=CPU 타임라인)로 정의하고 "device-side"라 서술 · `r_K`·`gap_frac`이 `T=K+G`로 종속 · **모든 게이트를 통과하며 틀린 쪽을 지목하는 반례** · 문턱 0.85가 정본 ε 구간을 정확히 가름. rev5 死因(7건, C1–C7, 대표): ★**구조적 편향** — `S_K≥0`이라 `s>0.5 ⟺ G92>G44`가 필요조건인데 남긴 간극 후보가 SM에 비례해 커지지 않아 `GAP_DOMINATED` 도달 불가(메인 세션 재확인: `s=0.000` 케이스) · ★**엔진에 NVTX 방출이 0건**(`grep -rn nvtx workspace/engine-port/src/`)이라 하네스가 아니라 **엔진 핫패스 패치**가 필요한데 미계상. ★**감사 최심층 발견**: *"커널 안/밖"* 판정이 **반사실 선택에 의존**한다 — 대칭 반사실(`G_ideal:=G(44)·44/92`)과 비대칭 반사실이 같은 데이터에서 반대 판정(대칭이면 CE-1 반례가 뒤집힘: 0.811 ⇒ `GAP`). GO 전환 조건 ① = 두 반사실을 나란히 사전등록하고 갈리면 `COUNTERFACTUAL_SENSITIVE`를 결과로 보고. 부수: `t_launch`(후보 vii)는 cudagraph 운영점에서 항등식이라 최종 폐기. ★**rev4/rev5는 둘 다 `NO-GO` — 설계 근거로 재사용 금지.** 사용자 판단 대기(rev6/보류/종결). 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #17(2026-08-21 3차 갱신) |
| `../../workspace/engine-port/results/smid_census/{PREREG_SMID_R0_2026-08-14.md, smid_l0_census.py, audit_smid_r0_2026-08-21/VERDICT.md, smid_l0_verdict_889631.json}` | ★★★**`%smid` R0 — 2026-08-14 `CONDITIONAL-GO(5조건)` 원문 소실 확인 → 2층 감사가 조건 재도출(`GO-with-conditions`, 차단 C1–C5, 파일로 보존) → 결함 수리 → 제출(2026-08-21) → ★결과 도착 + claims-auditor 결과 감사 `CONFIRMED(scoped)`(2026-08-22, 정본 승격).** job **889631**(gpu40, 2026-08-22, 0.0275 GPU-hr, exit `0:0`) — `GLOBALLY_CONSISTENT_LABEL`(disjoint·union=108=`\|D\|`·`sizes=[74,34]`=target, "물리 SM 인덱스" 아닌 "전역 일관 라벨"). R2(서술 한정, 3스코프 필수): `D\S_post=∅`(eager·idle 스트림·이 기판 한정, green ctx 생성이 도달 SM id 집합을 줄이지 않음). 수리 이력: fail-open 2건(`smid_l0_census.py` + P0-A 복사본 `p0a_graph_sm_confinement.py:249`) · C1 빈 census 공허참 PASS(§3 항목62 追記·항목75 참조) · C2 미포화 부재주장 · C3 라벨 병합 · R2 green ctx 부착 전제 무테스트(양방향 전제로 수리, 자기검사 58/58·변이 7→28). ★**아티팩트 결함 신규**: N1(`.txt` 절단으로 `stop` 등 3필드 누락)·N2(`green_ctx_attached` 필드명이 값의 부정) ⇒ **`.json`만 인용**(§3 항목76). §3 항목77(결정론적 열거≠확률 커버리지) 병기. **불변**: 성능 판정 0건·S3/G1-d 미종결·Gate 2 귀속 전진 0. 정본 반영 = §1-1(Gate 1 블록, R0 addendum)·§3 항목76·77(신설), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(`%smid` R0 행 2026-08-22 갱신)·#17(2026-08-22 갱신)·"방법론 게이트" #42 追記·#55–57(신설) |
| `../../workspace/engine-port/results/slo_sched/S6_POWER_2026-08-21.md` | ★**S-6 telemetry-OFF 대조 검정력 계산 — 규칙층 입력, claims-auditor 감사 `NO-GO`(2026-08-21), 등록 `n` 없음, 정본 등재 완료(doc-steward, 같은 날).** `PREREG_G16_RULES_REV3_2026-08-16.md` addendum B-2의 "n≥2(≈0.3 GPU-hr)"를 **반증**(필요 n은 δ·사전값의 함수, 구속 셀 HI `M_ttft`에서 5–18쌍, 부팅 단가 실측 0.1272 GPU-hr) — 대체 단일값은 등재 금지, 함수 형태로만 인용. 死因 4건(OFF 다리가 하네스·분석기에서 구조적으로 탈락·비오염 논증이 이름 약속뿐[교훈 #57 재발]·estimand 단위 불일치[절대 ms vs 상대 %]·pooling 판단 근거가 귀무분포 없는 범위통계량) 전부 GPU 0의 문면 수리로 해소 가능, 하네스 착수 **전**에 잡힘(설계 반려이지 계측 축 분리 자체의 반증 아님). **payoff는 1 arm(d44) 공통 시프트 크기로 축소**(he2/sgptv 계열 절대값 이식 불가, arm×telemetry 교호작용은 1 arm으로 측정 불가). 원자료 `S6_POWER_2026-08-21.json`, 스크립트 `s6_power.py`, 커밋 `ace05b8`. 정본 반영 = §3 항목61(정정)·67(追記)·`PROJECT_STATUS.md` "방법론 게이트" #41(정정)·"다음 실험 gate" #17(2026-08-21 갱신 2차) |
| `../../workspace/engine-port/results/bcg_probe/{PREREG_P0A_2026-08-22.md, p0a_rule_totality.py, audit_p0a_prereg_{2026-08-22,rev2_2026-08-22,rev3_2026-08-23,rev4_2026-08-23,rev5_2026-08-23}/VERDICT.md}` | ★★★**P0-A(cudagraph replay가 green-context SM 한정을 전달하는가) — rev1→rev6, 규칙층 5회 감사(2026-08-22~23), 5회차 감사 권고로 규칙층 수렴, 정본 등재 완료(doc-steward, 2026-08-23).** 결정량 최종형 `E_attrib := (S(gg)\S(eg)) ∩ S(eager_green_prefill)`(카디널리티·문턱 0개). rev1→rev2: `TOL` 집합 술어 전환이 하한(1회차)·상한(2회차) 안전망을 순차로 제거. rev3: 1라벨 잡음이 최고가 판정을 만듦·`P5` 편향 서술 오류·T4가 약화 변이를 못 잡음. rev4: 이력표가 하지 않은 수리를 적음(E6). rev5: 새로 승격한 결정량 `S(eager_green_prefill)`이 게이트 0·앵커 0·열거 1값(F1)·본문이 옛 규칙 지시(F2). **rev6**이 F1–F4를 반영해 규칙층 마지막 판(§10 하네스 재작성이 선행, divergence 20건 — launch-shim·`eager_green_prefill` 레그·신규 게이트 3개·원자료 스키마 변경 3건). `P4c`(green pair 서로소∧`D` tile) 게이트 신설로 `UNDETERMINED(...WITHIN TARGET)` 라벨과 합집합 항이 구조적으로 불필요해짐. `p0a_rule_totality.py`(516,096 세계·54 검사 PASS) 신규. **등재 가능한 결과 0건**(사전등록, GPU 미집행). **금지 문장**: "구멍 C가 닫혔다"·"P0-A가 R4에 답했다"(R0 §9는 L1 전용). 정본 반영 = §3 항목81–85(신설), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(P0-A 행 신설)·#17(2026-08-23 갱신)·"방법론 게이트" #61–65(신설). ★★★**2026-08-23(2차 세션) — 결과 도착, 이 행은 사전등록 이력으로 보존**: job 890893 결과·감사(`CONFIRMED with conditions`)는 아래 새 행("P0-A 결과") 및 §1-1(Gate 1 블록) addendum 참조 |
| `../../workspace/engine-port/results/slo_sched/{PREREG_S6_2026-08-22.md, s6_offleg_enumerate.py, S6_OFFLEG_SITES.{json,md}, audit_s6_prereg_{rev2_2026-08-22,rev3_2026-08-23,rev4_2026-08-23}/VERDICT.md}` | ★★**S-6 telemetry-OFF 대조(1-arm 포크) — rev1→rev4, 규칙층 감사 연속 `NO-GO`(위 `S6_POWER` 행의 후속), ★2026-08-23 사용자 결정으로 트랙 보류(HOLD, §10), 정본 등재 완료(doc-steward, 같은 날).** rev1: C1–C4·V1–V8. rev2: D1–D7("C1–C4는 닫히지 않았다"). rev3: E1–E9, ★E4=실행 불가(`set -u` 사망, 재현: unset+`set -u`→`rc=127` 즉사). rev4: F1–F10, ★F2=OFF 부팅 채택률 0(`export TELEM_RC=""`로 `set -u`는 고쳐지나 `g16_grid.sbatch:802` 요구를 못 만족해 OFF 다리 100% `artifact_invalid`, 3.146 GPU-hr 결정론적 전액 소실 위험) · F1=직전 3회차 차단 E5가 이력표·§9 합격기준에서 소거(차단 자체의 소거). 근본원인: 7-arm G16 하드와이어 하네스를 1-arm으로 포크 시도, 4회차에 걸쳐 독립 거부 경로 7건. 나가면서 해소: `σ_log` 7.4698(보수) vs 7.4644는 불일치가 아니라 두 추정 경로(등록 보증 0.9273 불변). 보존물: 사전등록 4판·감사 판정서 4건·기계 열거기 `s6_offleg_enumerate.py`(자기검사 19/19, `--emit`이 감사 독립 재실행과 바이트 동일 — 포크를 버려도 재사용됨). 재개 조건 §10.4(F1–F10 전 19행·아키텍처 결정·드라이런·`TELEM_RC=0` 명시 대입+rc 소비처 9곳 전수). **금지 문장**: "S-6가 계측 축을 분리했다". 정본 반영 = §3 항목81·82·86(신설), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(S-6 행 갱신)·#17(2026-08-23 갱신)·"방법론 게이트" #61·62·66(신설) |
| `../../workspace/engine-port/results/kernel_mech/PREREG_B6_ELIGIBLE_WINDOW_2026-08-22.md` | ★**kernel_mech rev7의 B6(eligible-window feasibility) — 판정 완료(2026-08-22~23), 예산 판단이 걸려 있던 항목 하나만 닫음. ★rev7 전체는 여전히 `NO-GO`**(B1–B5·B7 불변, NVTX 엔진 패치 선행조건). 감사의 `P≈0.07`은 간극 하나의 확률이라 결정량이 아니었음이 판명 — 결정량(3셀 전부 ≥10창)으로 재계산하면 rev6 워크로드 그대로는 `P(3셀 전부 통과)=0.238`(전액 손실 확률 76%, 감사 경보가 옳았음). 등록안: `NP=CONC=16` batch-synchronous 라운드×5, 예측 20창/셀(요구 10의 2.0배), 추가 비용 ≤0.20 GPU-hr, 배치 등가가 확률이 아니라 구조로 성립(`ignore_eos` 기본 True). 창의 정의: maximal prefill-free run 1개=라운드 1개(20-step 창 분할 셈은 부트스트랩 분산 과소추정이므로 금지). 대가: 동거의 완전한 소멸·도착 과정 소멸·배치 축 고정. **금지 문장**: "B6가 rev7을 열었다". 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(kernel_mech B6 행 신설)·#17(2026-08-23 갱신) |
| `workspace/engine-port/results/bcg_probe/{p0a_verdict_890893.json, audit_p0a_result_890893_2026-08-23/VERDICT.md}` | ★★★**P0-A 결과(2026-08-23, job 890893, gpu43, GPU 0.054 GPU-hr) — claims-auditor `CONFIRMED with conditions`(조건 C1–C8), 정본 등재 완료(doc-steward, 같은 날).** 판정 `CONFINEMENT_PRESERVED_THROUGH_GRAPH_REPLAY` — S3·G1-d의 또 하나의 L0 관측(R0 자매). 확정 문구 ①–⑦ 전문은 §1-1(Gate 1 블록) P0-A addendum. 인용 대상 `.json`뿐(게이트 #56). **S3·G1-d는 닫히지 않는다**(서빙·cudagraph 미측정, R4/구멍 C는 엔진 층 L1 in-server boot census로만 답할 수 있다). **성능 판정 0건**·HE0 불변. 정본 반영 = §1-1(Gate 1 블록, P0-A addendum), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(P0-A 행 갱신)·#17(2026-08-23 2차 갱신), `reports/paper/CLAIM_EVIDENCE_MATRIX.md:704` |
| `workspace/engine-port/results/kernel_mech/{DESIGN_KERNEL_MECH_REV7_2026-08-23.md, audit_kernel_mech_rev7_2026-08-23/VERDICT.md}` | ★★**kernel_mech rev7(전체) 규칙층 감사 `NO-GO`(2026-08-23, claims-auditor, 게이트 #34 1단, 차단 C1–C10) — ★死因 없음(rev6와 같은 계열의 국소·명세층 NO-GO), 정본 등재 완료(doc-steward, 같은 날).** C1 B5 미해결(`A3_NEGATIVE_INTER`·`A5_CONTAINMENT` 둘 다 시뮬레이터·실엔진 양쪽에서 발화 불가 — 교훈 #67 재발, 표에 "발화 가능"이라 적었으나 하지 않은 수리) · C2 `HOST_DOMINATED` 라벨이 CI 없는 점추정 비교인데 등록 순서상 최우선(동률 발화율 0.600) · C3–C10(§1.3 n축 거짓 주장·변이 테스트 미작동·판정표 재사용 금지 문서 위임·"전수" 3연속 아님·정밀도 판정이 답을 가정·BCa 가속항 버그[결론 영향 노이즈 이하]·`decide()` 3단계뿐·값어치 문장이 워크로드 변경 전 판정 상속). ★**값어치 판정 — 2단 분할 구매 권고**: Stage 0′만 선행(≈0.2–0.4 GPU-hr, P0·P3a·P6·P7 도구 타당성 사실)은 값한다, Stage A 12부팅+`U_infl` 4부팅(≈0.85–1.2 GPU-hr)은 조건부(Stage 0′ 결과 후에만). **금지 문장**: "rev7이 C1–C10만 고치면 GO다"·"5연속 NO-GO ⇒ 트랙 종결"(rev3–rev5 死因은 구조적이나 rev6·rev7엔 그 계열 없음, 死因 판정 불변). **성능 판정 0건**·HE0 불변. 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(kernel_mech rev7 행 신설)·#17(2026-08-23 2차 갱신) |
| `workspace/engine-port/results/nsl_lever/{DESIGN_NSL1_ADMISSION_LEVER_2026-08-23.md, audit_nsl1_rules_2026-08-23/VERDICT.md}` | ★**신규 트랙 NSL-1(non-SM-split admission lever, CONSENSUS §5-8(b)를 겨냥) — rev1 규칙층 `NO-GO`(2026-08-23, claims-auditor, 게이트 #34 1단, 死因 F1–F3) → rev2 작성(F1–F15 반영 시도, ★미감사), 정본 등재 완료(doc-steward, 같은 날).** ★★**이름 충돌 경고** — 저장소에 이미 `E-1`(`results/bsweep_regime/PREREG_E1_BSWEEP_REGIME_2026-08-14.md`, 규칙층 `NO-GO`)이라는 이름의 죽은 설계가 있다. **둘은 무관**하다 — 이 트랙의 이름은 `NSL`(Non-SM-split Lever)뿐. 死因: F1 결정량 `argmax_{(D,cap)} vs argmax_D\|cap=48`이 부분집합 포함관계라 `Δ≥0`이 데이터 관측 전에 강제(귀무 하 위양성률 2/3, `E[Δ\|H0]`가 노이즈와 함께 증가 — 게이트 #20의 거울상이자 G17 死因의 문자 그대로의 형태) · F2 등록한 arm×워크로드×SLO×메트릭 조합이 저장소에 존재한 적 없음(변화 trace·tight-SLO 하네스는 2.7B 하드와이어인데 rev1은 7B `Ha8`를 선택, 근거로 든 "gate #13이 부팅 분산을 실측"도 거짓[σ_job≠goodput 분산]) · F3 cap↔실현 D 앨리어스(§1-25/§1-26, cap이 in-flight prefill 수를 바꿔 실현 D를 직접 움직임 — `(D,cap)`은 요인설계가 아니었다). ★**F4 = 인용금지 위반**: rev1이 2026-08-01 E1 전제 실험 4건(claims-auditor 미통과)을 인용 — `citation_stops.tsv`에 기계 규칙 신설, 신설 즉시 rev1을 소급 적발(교훈 #41 계열 재발). rev2 수리: 결합 argmax 폐기(D 고정+TOST 등가여백)·arm을 Zamba2-2.7B로 복귀·실현 D 분포 셀별 필수 보고. **금지 문장**: "NSL-1이 admission 축을 쟀다"·"cap 축이 무력함이 확인됐다"·"§5-8(b) admission 갈래를 닫았다"·"rev2가 F1–F15를 전부 수리했다"(F3는 완화이지 소멸이 아님). **성능 판정 0건**·HE0 불변. 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(NSL-1 행 신설)·#17(2026-08-23 2차 갱신), `workspace/engine-port/scripts/discipline/citation_stops.tsv`(신규 행) |
| `workspace/engine-port/results/bcg_probe/{p0a_f2_positive_control.py, p0a_f2_verdict_891612.json, p0a_f2_raw_891612.json}` | ★★★**F2 양성대조 결과(2026-08-24, job 891612, gpu43, 1분03초, exit `0:0`, GPU 0.017 GPU-hr) — 판정 `REPLAY_IS_THE_WRITER`, 정본 등재 완료(doc-steward, 같은 날).** 890893 결과-audit이 남긴 유일한 전제(§5-C4)를 닫는다: `capture_only`(replay 0회) → census 0개 / `capture_replay`(replay 25회) → 34개(890893 라벨 집합과 일치). shim은 인용 하네스에서 subclass(재구현 아님), `GraphLaunchShim.__getitem__` 소스가 890893 실행 커밋(`0ba9394`)과 HEAD에서 동일. ★**닫는 것은 C4 하나뿐**(성능 판정 0건·게이트 0건·§6 스코프 무언·구멍 C/R4 무답). 인용 대상 `.json`뿐(게이트 #56). 정본 반영 = §1-1(Gate 1 블록, F2 addendum), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(P0-A 행 追記) |
| `workspace/engine-port/results/kernel_mech/audit_kernel_mech_rev8_2026-08-23/VERDICT.md` | ★★**kernel_mech rev8 규칙층 재감사 `NO-GO`(2026-08-23, claims-auditor, 게이트 #34 1단, 차단 D1–D9) — ★死因 없음, 정본 등재 완료(doc-steward, 2026-08-24).** ★D1 `A5′_KERNEL_COUNT`가 균일 오귀속에 무력(카운트 불변인데 `gap_frac` +75% 오차, 이상률 0.000으로 통과) · D2 §3.5-18 분기가 설계 자신이 최고라 적은 구간을 버림(게이트 #21 역방향 재발) · D3–D9(n축 없는 표·§1.2 아티팩트 불일치[C8이 정확히 예측]·"전수 19개"가 4연속 전수 아님[`EPS1_SCEN=0.55` 미스윕 등]·몬테카를로 표류를 수리 효과로 오제시·`HOST_DOMINATED` 도달성이 등록 규칙 밖에서 측정·Stage 0′ 가격에 미지수 포함). ★**반증 실패(rev8이 실제로 고친 것)**: C8은 진짜(이 트랙 첫 모수화 변이 통과, S6a/b/c 변이본 전부 FAIL 확인)·C2/C5/C9/C10 실재. ★★**값어치 판정**: Stage 0′ 자체가 오늘 구매 불가(P7=NVTX 패치 오버헤드, 패치 미작성) — **`Stage 0″`(P0+NVTX 없는 P3a, ≈0.05–0.1 GPU-hr, 엔진 패치 0)만 값한다**(자체 규칙층 통과 필요). **금지 문장**: "rev8이 D1–D9를 전부 수리했다"·"Stage 0′를 사면 트랙이 열린다"·"kernel_mech 트랙을 닫았다". **성능 판정 0건**·HE0 불변. 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(kernel_mech rev8 행 신설)·#17(2026-08-24 갱신) |
| `workspace/engine-port/results/kernel_mech/audit_stage0pp_2026-08-23/VERDICT.md` | ★★**Stage 0″ 사전등록 규칙층 감사 `NO-GO`(2026-08-24, claims-auditor, 게이트 #34 1단, 차단 E1–E11) — ★死因 없음.** ★**E1 — `TOOL_CANNOT_DEFINE_K_SET`는 트랙 종결 조건이 아니라 재설계 조건**(생존 경로 4개: (a) graph-launch API row 귀속[스텝당 `replay()` 1회, ★NVTX 불요] · (b) `--cuda-graph-trace=graph` · (c) `streamId` 단독 · (d) device-시각 귀속); `Q1=아니오`는 **1차 결정량만** 죽이고 **`Q2=아니오`는 아무것도 죽이지 않는다** · ★**E2 양성대조 0건**(P1=두 겹·R0=3중 대조였는데 0) ⇒ **배관 실패가 트랙 종결로 등재될 구조** · ★**E4 하네스가 틀렸다**(Q1·Q2는 **엔진 불요** — 엔진 없이 green ctx를 만들어 완주한 프로브가 저장소에 셋) · E5 `TOOL_CAN_...`도 과잉(캡처 시점 조인이면 필드가 있어도 멤버십 불가) · E6 등록값 부재 · E7 스위치·부착 대상 미등록(★서버/클라이언트 어느 쪽을 감싸는지 미등록 = 최대 위험, ★`--exclusive` 불필요라 가격 최대 8× 오차) · E8 K1 순환 · ★**E9 근거 grep 스코프 오류** · ★E10 규칙이 산문뿐(**전날 등재한 게이트 #66의 즉시 재발**) · E11 2단 감사 생략. ★**감사가 GPU 0으로 Q2의 절반을 답했다**(게이트 #36 부분 위반 — 사전등록 §5-2가 스스로 "가장 값싼 표적"이라 지목하고 미수행): nsys 2025.3.2 스키마에 `CUPTI_ACTIVITY_KIND_KERNEL(contextId, greenContextId, streamId, correlationId, graphNodeId)` 존재. **금지 문장 신설**: *"`TOOL_CANNOT_DEFINE_K_SET`는 트랙 종결 조건이다"* · *"Q2는 도구 문서로 답이 나왔으니 프로브가 불필요하다"* · *"nsys는 green-context 커널을 낸다"*(A0 전 금지). **성능 판정 0건**·HE0 불변 |
| `workspace/engine-port/results/kernel_mech/NVTX_EVIDENCE_CORRECTION_2026-08-24.md` | ★★**NVTX 근거 정정(2026-08-24, 메인 세션 직접 확인, GPU 0) — 근거 무효, 결론은 다른 이유로 유지.** kernel_mech **rev5·rev6·rev7·rev8 + B6 사전등록 + Stage 0″ 사전등록** 6개 문서가 상속한 *"`grep -rn nvtx src/` = 0건"* 이 ★**틀린 트리**(PD-mux 오버레이 `workspace/engine-port/src/`)를 봤다 — ★**실제로 도는 엔진**(`sglang_engine_dev/python/sglang/srt/`)에는 NVTX가 **4개 파일**에 있고 CLI 플래그(`--enable-layerwise-nvtx-marker`)까지 있다. ★**결론 유지, 이유 교체**: 그 훅은 **모듈 forward hook**이라 cudagraph replay에서 미발화 + **layerwise**라 스텝 경계가 아니다(`pdmux.decode_step` 마커 자체는 양 트리에 없음 재확인). ★★**귀결(E1-(a))**: 스텝당 `replay()` **정확히 1회**(`cuda_graph_runner.py:1155-1161`) ⇒ graph-launch row 하나가 **경계 + `K_set(k)`** 를 함께 줄 수 있어 **NVTX 엔진 패치 선행조건이 불필요할 수 있다**(★미측정 가설). 6개 문서에 정정 배너 + **취소선 보존**. **금지**: *"엔진에 NVTX가 없다"*(거짓)·*"NVTX 선행조건이 사라졌다"*(실측 전)·*"kernel_mech 트랙이 열렸다"*. 교훈 = 게이트 #31의 **grep 층 변종**(5개 판본이 확인 없이 상속) |
| `workspace/engine-port/results/kernel_mech/stage0ppp/{PREREG_STAGE0PPP_A0_2026-08-24.md, stage0ppp_a0_rule.py}` | ★**Stage 0‴ A0 사전등록 — 규칙층 초안(★미감사)**, 게이트 #34 1단 **대기**, GPU 0, 하네스 미작성, 미제출. Stage 0″ 감사 §4 재설계 이행: ★엔진 없음(E4) · ★**대조 3겹**(E2: L1 eager 양성대조·L2 full-GPU graph[노드 행 + **기대 노드 수를 측정**]·L3 green eager·L4=본 조건) · ★**규칙을 코드로 고정 + 전수 열거**(E10/게이트 #66 — sha256 `57241ce6010e32d3…`, **8,192 세계**, 라벨 11개 전부 도달 가능, **mutant 12개 전부 load-bearing**[파라메트릭 약화 포함], 판별 검사 3개가 **지정 mutant에서 실제로 실패함을 `T8` 메타 검사로 실증**). ★**자기 검출**: 초판 `T6b`가 항등식이어서 `T8`이 **첫 실행에서 검출**(게이트 #9의 17번째 재발, 작성 중 자기 검출). ★**설계 개선**: `node`와 `graph` 입도가 **상호 배타**(도구 문서 실측)라 4 다리를 두 입도로 각각 실행 + companion 규칙(32 세계) ⇒ `PRIMARY_ESTIMAND_UNCONSTRUCTIBLE`이 떠도 **E1-(b) 생사를 이미 안다**. ★`[:<launch origin>]`는 캡처/replay를 **가르지 않는다**(E5 미해결). 비exclusive ≈**0.03–0.05 GPU-hr**, 자유 모수 **18개** 재열거. **다음**: 규칙층 감사 → 하네스 → 2단 감사 → 제출. 새 성능 판정 0건 ★★**2026-08-24 규칙층 감사 `NO-GO`(차단 X1–X13, ★死因 없음) 追記**: ★**정정(2026-08-24 규칙층 감사 X2)**: 초판 `T6b`는 **항등식이 아니었다**(`g_contra`가 깬다 — 메인 세션 재현 확인). `T8`이 잡은 것은 **검사↔지정 mutant 짝짓기 실패**이지 항등식이 아니며, 올바른 수리는 지정 mutant를 `g_contra`로 바꾸는 것이었다. *"게이트 #9의 17번째 재발을 자기 검출"* 은 **철회**한다 · ★**X1** 등록 문턱이 코드에 없다 — `JOIN_HIGH=0.95`는 `score()`에서 **한 번도 참조되지 않는 死코드**이고 `Q1_FRAC`은 **0.60/0.70/0.99 어느 값으로 바꿔도 자기검사 전부 통과**(메인 세션 재현) ⇒ *"규칙을 코드로 고정했다"* 는 **1차 문턱에 대해 성립하지 않는다** · ★**X3** `ctx=null\|parent` + `stream=match`인 세계(= green ctx 생성 실패·조용한 fallback)가 **최상위 긍정 라벨 `KSET_CONSTRUCTIBLE/stream_only`** 를 받는다 · ★**X4** companion이 부모 감사 E2(양성대조 0건)를 **그대로 재발** · ★**X5** 부분 export·절단·replay 일부 누락이 실질 라벨로 샌다(게이트 #21) · ★**X8** **전이 간극 미등록** — A0는 **합성 spin 그래프**라 **양성이 엔진 그래프로 전이되지 않는다**(A0+A1을 다 사도 2026-08-15 Stage 0 항목 1은 미구매) · ★**X11 선행 등록 승계 상실을 차단으로 채점** · X9 가격 **두 개가 함께 떠 있음**(0.03–0.05 vs `--time` 0.33) ⇒ 등록가는 **벽시계 상한 0.33 GPU-hr**. ★**값어치 판정**: A0는 **재도출이 아니라 지연된 이행**이며 초과분(Q2a/Q2b/대조 3겹)도 **과잉 구매 아님** — *"이 트랙의 가장 비싼 지출은 GPU가 아니라 이 프로브를 안 산 것"*. **X1·X3·X4·X5·X8을 닫은 뒤 사라**(전부 GPU 0). 상세 `workspace/engine-port/results/kernel_mech/audit_stage0ppp_a0_2026-08-24/VERDICT.md` ★**rev2 작성 완료(2026-08-24, ★재감사 대기)**: 감사가 구매 전제로 지목한 **X1·X3·X4·X5·X8** + 나머지 8건 반영 — 세계 **8,192→414,720** · 라벨 **11→15** · mutant **12→18** · 판별검사 **3→12** · ★**mutant 커버리지 8/12→18/18**(신설 `T10`, 반증 가능성 실측: 12검사 중 9개 제거 시 커버리지 실제 붕괴, 공허 검사 0건) · `JOIN_HIGH` 死코드 해소 + 문턱을 리터럴로 재선언하는 `T9a`/`T9b` + 값 변이 mutant · `green∈{matched,mismatched,absent}` 판정 분기(`absent`→`PROBE_INVALID`) · companion에 `l2g` 대조 + `E1B_GRAPH_TRACE_UNAVAILABLE` · `profile` 벡터 + **L2′ 후행 대조** + `TRACE_TRUNCATED` · `CAPTURE_FAILS_ONLY_UNDER_GREEN` · §0-1 **전이 간극**(A0는 필요조건 스크린, 양성은 엔진 기판으로 전이 안 됨) · §0-2 **선행 등록 승계표** · 등록가 **벽시계 상한 0.33 GPU-hr** · 권한 축 · 자유 모수 **25개** · 행 선택 술어·기대치 산출식 등록 · 자기검사 아티팩트 `selftest_rev2_2026-08-24.{txt,json}`. 규칙 sha256 `7d61d6bc821f4c83…`. ★**rev2는 미감사 — "rev2가 규칙층을 통과했다" 금지.** ★★**2026-08-24 rev2 재감사 `NO-GO`(차단 N1–N13, ★死因 없음) + rev3 작성(★재감사 대기)**: 구매 전제 5개 중 **완전히 닫힌 것은 X8 하나**, 나머지 넷은 **부분**이었고 ★★**그 넷 중 둘의 검증이 공허**했다. ★**N2** — X3의 검사 `T14`와 X5의 검사 `T15`가 **기존 `T4`에 논리적으로 함의**(반례 **0/18,662,400**, 메인 세션 재현) ⇒ **한계 구속 정확히 0세계**인데 변경 이력표는 `T4`가 이미 구속하던 집합 크기를 *"n=276,480/304,128 세계 구속"* 으로 적었다 (**두 줄 철회**). ★**N1** — **분기 순서가 무방비**: 순서 변이 4종이 라벨 **3,840–18,816개**를 바꾸는데 자기검사는 전부 통과했고, 측정조건 라벨 5종이 서로를 가려 **트레이스가 잘리고 green이 아예 없는 세계가 `GREENCTX_INVISIBLE`**(= *"nsys는 green 커널을 못 본다"*, 도구 능력 부정)로 채점됐다(메인 세션 증인 재현) — **X5의 수리 안에서 X5의 병이 재발**, 게이트 #21의 9회차. ★★게다가 **등록된 판별검사 `T17`이 올바른 수리를 금지**하고 있었다. 그 밖: N3 문턱이 **밴드**로만 고정(`Q1_FRAC` `(0.80,1.00]` · `JOIN_HIGH` `[0.95,1.00]`) · N4 `ctx="parent"`(**적극적 반대 증거**)가 최상위 긍정 라벨 통과 · N5·N7 companion 미이식·다리 수가 문서 안에서 3가지 · N6 새 축 2개의 **관측 채널 미등록** · N8 자유 모수 #15 무값인데 결정량이 거기 걸림 · N9 eager fallback 악화 · N10 `.json`을 **커밋된 스크립트가 만들 수 없음** · N11 nsys 문장 2건 과잉 독해 · N12 승계표 선택 인용 · N13 금지문 정본 전파 실패. ★**반증 실패(감사가 못 깬 것)**: `T10`은 항등식 아님(삭제 실험 12개 중 9개서 붕괴, 문서 기술과 **글자 그대로 일치**) · 항등식 검사 0건 · 부정합 세계가 라벨 도달성을 안 떠받침 · ★**§0-2 승계표 인용 줄번호 전부 정확**(*"틀린 트리 grep"*·*"차단된 상수 재사용"* 패턴 **없음**) · §13 수치가 하나 빼고 전부 재현 · nsys 주장 6개 축자 확인 · **死因 없음**. ★**rev3 수리 완료(미감사)**: 세계 **414,720→663,552** · 라벨 15→**17**(`ATTRIBUTION_DISCONFIRMED`·`KSET_STREAM_ONLY_ATTRIBUTION` 신설) · mutant 18→**24**(★**분기 순서 mutant 3종** 신설 = N1의 실질) · 판별검사 12→**16**(배타성 `T20a–e`) · ★**메타검사 `T19`**(모든 검사 쌍 함의 전수 → **함의 0쌍**) · **`OK`가 `ctx+stream` basis를 요구**(N8 — stream 일치는 구조적이라 증거가 아니다) · companion **5 다리·6,912 세계** · 관측 채널 등록(★nsys 값으로 green을 판정하면 Q2a와 **순환**이라 금지) · 자유 모수 **27개** · ★**커밋된 스크립트가 `.json`을 쓴다**. 규칙 sha256 `ca7f0fb615cdcd65…`, `all_pass:true`·`uncovered_mutants:[]`·`entailed_pairs:[]`. ★**rev3 작성 중 자기 검출 2건**(`_reaches_join` 오정의·`T20a/b` 과잉 요구)을 스위트가 **첫 실행에서 잡았고**, 남은 1건도 **검사↔mutant 짝짓기 실패**여서 순서 mutant 도입으로 해소했다. ★**rev3은 미감사 — "rev3이 규칙층을 통과했다" 금지.** 상세 `workspace/engine-port/results/kernel_mech/audit_stage0ppp_a0_rev2_2026-08-24/VERDICT.md` ★★★**2026-08-24 3차 감사 `NO-GO`(R1–R10, ★死因 없음) — 그러나 ★★"구매 저지 사유는 소멸했다", 권고 = (a) 지금 사라** + **rev4 작성(권고 이행 완료, ★미감사)**. ★**수렴 근거(메인 세션 재현)**: 배관 실패(`export`·`green`·`L1`·`L2′`·절단)가 **도구 능력 라벨이나 실질 라벨을 받는 세계 = 0건 / 663,552**(rev2 순서로는 **44,064건**) ⇒ 게이트 #21 위반 경로가 측정 가능한 의미에서 소멸. 감사 판정: 심각도 분포가 rev1 ★★★6 → rev2 ★★★2 → rev3 ★★★1로 가벼워지고 ★**실패 방향이 전환**됐다(이전 잔여는 배관 실패에서 **거짓 주장을 제조**할 수 있었고, rev3 잔여는 **전부 측정조건 라벨로 무너진다**) — *"강화가 순손실로 넘어가는 지점이 이 판본"*. 단 **개수는 수렴 안 함(13/13/10)이고 매 회차가 자기 수리 안에서 새 결함을 연다(3/3)**. ★★**R1(가장 무거움, 메인 세션이 만든 결함)**: 순서를 무결성 먼저로 옮기며 `truncated()`가 `l2=="ok"`를 요구하지 않아 **`NODE_TRACE_UNAVAILABLE`이 정합 세계에서 한 번도 발화 못 함**(도달 2,688세계 전부가 *"L2는 비었는데 L2′는 살아 있다"* = 자기모순) ⇒ **A0가 사려는 가장 그럴듯한 음성이 재실행 신호로 나왔다**. ★**R3**: `T19`가 **도달 불가 배정을 포함한 곱공간**에서 세어 `T22`의 **단독 구속 0**(실패 96쌍 전부를 `T4`가 잡음)을 못 봤다 — **N2 형태가 N2 수리 안에서 재발**. ★R2 신설 라벨 4개 금지 문구 0건(X7 재발) · R4 순서 5종 생존 · R5 자유 모수 5개 무값(★#15 스트림 배치 값이 **코드 주석에만**) · R6 §7이 rev2 이후 **한 글자도 안 바뀜**(분모 fallback에 축·라벨·가드 전무) · R7 검증 문장 2건이 rev3에서 거짓(rev2 수치 무단 승계) · R9 정합성 재계산 부재(**그 검사가 R1을 잡는다**) · R10 `graph` 실행 launch origin 기본값. ★**반증 실패**: `T19` 공허 아님(고의 함의 4종 주입 전부 검출) · 2단 탐색 건전·완전 · 문턱 밴드 **(0.89,0.91]/(0.94,0.95]**(이산 축 최소폭) · 1차 추정량 안 죽음(`KSET_CONSTRUCTIBLE` 도달 4, 전부 정합) · `.json` **바이트 동일 재현** · §0-2 승계표 **전 줄 정확**(rev3이 개선까지) · 死因 없음. ★★**rev4 = 권고 (a) 이행**: 세계 663,552→**1,327,104**, ★**정합 세계 33,088 등록**, ★**정합 세계 도달 불가 라벨 2개→0개**, 라벨 17→**18**(`EXPECTATION_UNVERIFIABLE`), mutant 24→**27**(순서 mutant **5종**), 검사 16→**17**, ★**`T19`를 실제 평가 공간(926,464 배정)으로 이전 + `T19b` 단독구속 신설 → 함의 0쌍·단독구속 최소 4**, ★**`T22` 삭제**(단독구속 0이 두 번 나와, 억지 검사 대신 *"`g_eager` 검출자는 `T4`·`T9a`"* 로 정직 기록), `T18`·`T20a/b/c` **iff 승격**, 자유 모수 **28개**(값 5개 신규 등록), 신설 라벨 4개 금지 문구 등록, `graph` 실행 **`:host-only`** 명시. 규칙 sha256 `23b7335557fcff34…`, `all_pass:true`·`uncovered_mutants:[]`·`entailed_pairs:[]`. ★**rev4 작성 중 자기 검출 3건**(`T22` 단독구속 0 · **`T18` 실종**[`T10`이 표면화] · 요약 줄 변수 그림자) — 전부 **스위트/실행이** 잡았다. ★★★**하드 스톱 등재**: *"이것이 마지막 규칙층 감사다. 다음 적대적 감사는 ③ 하네스층이다."* ★**rev4는 미감사 — "rev4가 규칙층을 통과했다" 금지.** 상세 `workspace/engine-port/results/kernel_mech/audit_stage0ppp_a0_rev3_2026-08-24/VERDICT.md` ★★★**2026-08-25 하네스층 감사(게이트 #34 2단) `NO-GO`(B1–B15, 死因 없음) → 수리 → ★제출·완주**(job **892554·892556**, GPU **0.021 GPU-hr**, 등록 상한 0.33). ★**하네스층 감사가 3차 규칙층 감사의 예측을 네 축 전부에서 적중**시켰다(*"남은 위험이 사는 곳은 하네스: `l2_post`·`profile`·`ctx`·`stream`"*). ★**런킬러 2건(메인 세션 재현)**: `triton.jit`이 `exec` 생성 함수를 못 받아 **커널을 하나도 못 만들었고**(`ValueError: @jit functions should be defined in a Python file`), L2·L2′가 **default 스트림에서 캡처**해 PyTorch가 거부(`CUDA graphs must be captured on a non-default stream.`, libtorch 문자열 실측). ⇒ **그날 제출했으면 GPU를 쓰고 `MEASUREMENT_ABSENT`만 나왔다.** ★**어댑터 결함 5건은 전부 같은 형태 — 하네스가 규칙이 내려야 할 답을 조용히 결정**: `l2_post`가 **L4에서 파생**돼 L4가 비면(=등록된 결정적 음성) `TRACE_TRUNCATED`(**답을 지운 뒤 그 답을 말하는 걸 금지**) · `profile`이 규칙 상수와 불일치 + **1-노드 그래프**라 모든 부분 세계가 붕괴해 **`Q1_FRAC`이 한 번도 평가 안 됨** · `ctx="parent"`를 *"green id가 여러 개"* 로 매핑(nsys 자신은 **0/NULL로 "green 아님"을 인코딩**하는데) ⇒ 등록된 반대 증거가 최상위 긍정 라벨로 감 · `l2_join`이 공허해 **R6 수리 전체가 도달 불가** · companion **호출 0회**로 `graph` 실행이 비용만 씀. ★**수리 검증 = 감사 지정 변이 4종 + 대조 2종 전부 뒤집힘**(L4=0→`UNCONSTR` · gctx=0→`DISCONF` · frac=0.900 균일→`OK` · L2 조인 실패→`EXPUNVER` · 건강→`OK` · replay 결손→`TRUNC`; **마지막 두 쌍이 갈리는 것이 X5가 `profile` 벡터를 도입한 목적**). `graph` 입도는 **이 제출에서 제외**하고 §4를 **A1로 이월**(GRAPH_TRACE에 커널 이름이 없어 L2/L2′ 분리가 B3와 같은 함정이 되고, 시험 불가 스키마에 맞춰 쓰는 것이 감사가 방금 벌한 실수 · 전이 간극이 E1-(b)에도 동일 적용). ★★**결과 = `KSET_CONSTRUCTIBLE`, basis `ctx+stream`**: L4 노드 행 **100/100**(`frac=1.000`, replay별 [5]×20) · `greenContextId = 4`(NULL/0 아님) · `streamId 149 == L3` · **조인율 1.000**(replay 100 / 캡처 0) · `green: realized 34 = target`(프로브 자신의 드라이버 호출, **nsys 아님**) · 대조 4겹 전부 건강(**L2′ = 100**). ★basis가 `ctx+stream`인 것이 핵심 — N8 이후 `OK`는 stream 단독으로는 안 난다. ★★**부모 감사 E5의 세계(필드는 있으나 캡처 시점에만 조인)는 이 기판·이 그래프에서 관측되지 않았다.** ★★★**첫 실행 892554가 더 중요할 수 있다**: 모든 축이 동일하게 깨끗했는데 **`TRACE_TRUNCATED`** 가 나왔고 원인은 `export="partial"` 하나 — **내 sbatch 순서 버그**(`nsys export`가 먼저 `.sqlite`를 만들어 `nsys stats`가 *"Use --force-export=true"* 로 exit 1). ⇒ **하네스가 배관 실패를 실질 판정으로 바꾸지 않고 측정조건 라벨을 냈다 — 게이트 #21이 실제 실행에서 처음으로 지켜졌다**(이 트랙이 판본 6개를 잃은 방식이 정확히 그 반대였다). **금지 문장**: *"kernel_mech 트랙이 열렸다/닫혔다"*(rev7·rev8 차단 전부 불변) · ★*"A0가 통과했으므로 엔진 decode 그래프에서도 node row가 난다"*(**전이 간극** — 노드 5 vs 수백, 캡처 경로, 동시 green 스트림 2개) · *"NVTX 선행조건이 사라졌다"*(스텝 경계 **미측정**, E1-(a)는 여전히 가설) · *"E1-(b)를 샀다"*(`companion_scored: false`) · *"구멍 C/R4에 답했다"* · *"`Q1_FRAC=0.90` 문턱이 시험됐다"*(`frac=1.000`이라 **문턱 근처 미관측**). ★**쓸 수 있는 문장은 기판 한정이다** — *"이 기판(A100/driver 580.105.08/CUDA 13.0.2/nsys 2025.3.2)에서, **엔진 없이 만든 합성 spin-커널 그래프**에 대해"* 를 떼면 안 된다. **다음 = A1(엔진 기판 Q1/Q2 재측정)**. 새 성능 판정 **0건**·HE0 불변. 상세 `workspace/engine-port/results/kernel_mech/{audit_a0_harness_2026-08-25/VERDICT.md, stage0ppp/RESULT_A0_892556_2026-08-25.md, stage0ppp/a0_verdict_892556.json}` |
| `workspace/engine-port/results/nsl_lever/audit_nsl_p0_capbind_2026-08-24/VERDICT.md` | ★★★**NSL P0 cap-binding 규칙층 감사 `NO-GO` — ★死因 3건(B1·B2·B3), 차단 B4–B13** (2026-08-24, claims-auditor, GPU 0). ★**B1(死因)** 등록 항등식 `running_bs ≥ cap`은 **이 부팅에서 실행 불가능한 분기의 가드**다 — `scheduler.py:2366`이 `and self.chunked_req is not None`인데 하네스가 `--chunked-prefill-size -1`이라 `:890-891`이 `chunked_prefill_size=None`으로 만들고 `chunked_req ≡ None`이 된다(**메인 세션 직접 확인**). 살아 있는 cap 경로는 `:2433`뿐이고 조건은 **`running_bs + \|can_run_list\| ≥ cap`** — 등록 항등식은 그 **진부분집합**(`\|can_run_list\|=0` 특수해)이다. 게다가 `batch_is_full`은 **래치**라 스냅샷이 읽는 reason은 **다른 `running_bs`에서 세워진 것**일 수 있다. ⇒ H2와 **동형**(측정된 적 없는 사건을 인접 관측량으로 치환), 편향은 `CAP_NEVER_BINDS` 쪽으로 고정. ★**B2(死因)** 추정기(개수 가중 vs **시간 가중**)가 미등록인데, 감사가 **저장소에 이미 있는 동일 arm·동일 플래그 로그**(`results/slo_sched/g16_blk{1..4}_d44_boot1_*_telemetry.jsonl`)로 계산하니 **개수 가중 0.0014 vs 시간 가중 0.087 — 58배 차이**로 **등록 문턱 X=0.05의 양쪽**에 떨어진다(4/4 부팅 전부). 기전: 스냅샷 간격 비균일(p50 1.95 ms, p99 214 ms), 구간 밀도 **118배** 변동, `drbs==0` 스냅샷이 **97.5%**. ★**엔진 소스 자신이 이미 경고**(`multiplexing_mixin.py:508-520` *"fraction-of-snapshots … is biased … TIME-WEIGHTED … unaffected"*) ⇒ 교훈 #61/#63/#72의 **4번째 재발**. ★★**두 수치 어느 쪽도 물리 판정이 아니다**(B1로 술어 무효) — **추정기 민감도의 증거로만 인용**. ★**B3(死因)** `--max-running-requests`가 이 빌드에서 **순수 admission 손잡이가 아니다**: `model_runner_kv_cache_mixin.py:223-229`가 `disable_radix_cache ∧ max_running_requests` 조건에서 **`max_mamba_cache_size = max_running_requests // dp`** 로 대입한다(**메인 세션 직접 확인**) ⇒ cap 48→24는 **admission cap · req_to_token_pool 슬롯 · mamba state pool · (mamba 메모리 반환으로) attention KV 예산 넷을 동시에** 바꾼다 — 하필 그 넷이 프로브가 분리하겠다는 두 축이다. rev3 §5 **P1**(`--max-mamba-cache-size` 고정)이 이미 겨냥했는데 **P0가 버렸다**. ★**B4** 사려던 격자의 **절반이 이미 저장소에 있다**(`prefill_admission_block_reason` telemetry **989개**, `g16_*_d44_boot1_*`이 arm·플래그·cap 일치) — 인용 0줄, **재구매**. ★B7 `cap`을 **CLI 인자**로 읽어 rev3 P3의 fail-open 수리를 **되돌림**(메모리 교훈 *"pin은 target 아닌 realized로 검증"* 과 정면 충돌) · ★B8 부팅 상수 `145.8 s`가 rev3 감사 **H10이 차단한 값**이고 실측치가 같은 저장소에 있다(**32.8 s**, n=10, **4.4× 과대**) · ★B5 양성대조가 **깨질 수 있는 것을 시험 안 함**(항등식 오류가 두 arm에 같은 방향) · B6 *"자유 모수 전수 7개"* **거짓**(최소 6개 누락) · B9 `N_min=200`이 **cap-bound 셀에서 여유 17–44%뿐** ⇒ 측정실패 라벨이 물리 신호에 붙을 위험 · ★B10 `blocked`+reason이 **아무 정보도 더하지 않는다**(3집합이 실데이터서 동일, `KVBLOCK=0` 4/4) ⇒ 결정량이 **점유 지시함수로 붕괴** · B11 변화 trace→정상 rate 전환 논증 없음 · B12 게이트 #34 **2단 생략**(`nsl_lever/`에 `.sbatch` 0개) · B13 게이트 0이 공허. ★**반증 실패(감사가 못 깬 것)**: 세 코드 사실의 **줄번호 전부 정확** · **관측자 효과 없음**(`observe_scheduler`는 읽기 전용) · **실현 cap = 요청 cap**(48 정확) · **n=1은 병목 아님**(CV≈4%) · **인용정지 0위반** · §4·§5의 자기 지목 정직. ★★**값어치**: *"질문(H2)은 여전히 산다. 그러나 이 프로브는 사지 마라"* — 권고 순서: ①**GPU 0 재분석 먼저**(기존 g16 telemetry에 **시간 가중 추정기를 사전등록**해 계산, ★B1 수리 전엔 판정 아님) → ②**B1 수리 = 엔진 패치**(`:2369`/`:2434`/`:2476` 사이트별 카운터, `PDMUX_HOLB_PATH` 선례처럼 기본 OFF) → ③**B3 수리 = 설계 형태 변경**(mamba cache 고정+배너 실측 기록, 또는 cap 축 대조 포기) → ④B2·B5 → ⑤나머지. ★★**B3는 P0뿐 아니라 NSL-1 트랙 전체의 전제(*"cap = admission lever"*)에 대한 지적이다.** **금지 문장 신설 6건**: *"`running_bs ≥ cap`이 cap 경로의 발화 조건"* · *"batch_is_full만 보면 배치 크기로 cap/KV를 가른다"* · *"이 프로브는 엔진 패치가 필요 없다"* · *"CAPBLOCK=0.0015이므로 안 문다 / =0.087이므로 문다"* · *"cap 24 vs 48 대조가 cap 효과를 분리한다"* · *"프로브가 `CAP_NEVER_BINDS`를 등재했다"*. ★**신규 교훈 후보 3건**(doc-steward 판단): (A) *"시간비"라고 쓰기 전에 **분모가 시간인지 확인하라**(교훈 #61/#63/#72의 4번째 재발, 판정 반전)* · (B) ***손잡이가 순수한지 초기화 경로 전체로 증명하라*** · (C) ***프로브를 사기 전에 저장소를 grep하라** — 격자 절반이 이미 있었다(선행 등록 승계의 데이터층 변종)*. **성능 판정 0건 · HE0 불변.** 상세 `workspace/engine-port/results/nsl_lever/audit_nsl_p0_capbind_2026-08-24/VERDICT.md` ★**NSL P0 ① GPU-0 재분석 결과(2026-08-24, GPU 0, 새 성능 판정 0건)**: 감사 권고 ①을 이행 — ★**추정기와 결정 규칙을 계산 전에 사전등록**(`PREREG_NSL_P0_REANALYSIS_2026-08-24.md`)하고 기존 g16 telemetry(n=4 부팅)로 계산. ★**핵심 발견**: 감사 B1이 지목한 참 술어 `running_bs + \|can_run_list\| ≥ cap`의 `can_run_list`이 **telemetry 44필드 어디에도 없다**(전수 확인) ⇒ **기존 데이터로 계산 불가**. 대신 **구간으로 묶었다** — 하계 `L: running_bs ≥ cap`(∵`\|can_run_list\|≥0`) ⊆ T ⊆ 상계 `U: running_bs + queue_depth ≥ cap`(∵`scheduler.py:2415`가 waiting_queue를 순회해 `:2459`를 부르므로 `\|can_run_list\| ≤ len(waiting_queue)` = telemetry `prefill_queue_depth`). ★**P0의 등록 항등식이 바로 이 하계 L이었다** — 즉 P0는 T를 하계로 **대체**하고 동치라 선언했다. **결과 = `BRACKET_DECIDES`**(사전등록 §3): 4부팅 전부 L·U가 `X=0.05`의 **같은 쪽**, **T ∈ [0.080, 0.119]**, 관측 불가 기여분 **최대 2.6–3.9 pp**. ⇒ ★*"패치 없이는 원리적으로 아무것도 못 좁힌다"* 가 **거짓**이나 ★★**사건 계수는 여전히 엔진 패치 필요**(사전등록 §1이 미리 등재한 두 한계 — `batch_is_full`이 **래치**라 이 구간은 **상태 조건**을 묶을 뿐 **발화 사건**을 안 묶고, 스냅샷 지점과 `:2433` 실행 시점이 다르다 — 이 재분석이 **닫지 못한다**). ★**B2 재현 + 확장**: 시간 가중 L=0.080–0.088(≥X) vs 개수 가중 L=0.0014–0.0015(<X), **58–60배**, ★이번에 **상계 U도 같은 방향으로 뒤집힘**(0.112–0.119 vs 0.0019–0.0020) ⇒ 추정기는 **구간 전체**를 문턱 반대편으로 옮긴다. 감사 수치와 **0.5% 이내 일치**(재현 성공). ★**cap=48은 서버 배너 실현값**에서 읽음(B7 준수, CLI 아님). **닫힘: B2·B4·B7** · **부분: B1** · **미닫힘: B3**(cap 축을 아예 안 씀으로 회피)·B5·B6·B8–B13. **금지**: *"cap이 문다/안 문다"*(B1로 점 술어 무효 — 이 수치는 그 판정이 아니다) · *"이 재분석이 B1을 닫았다"* · *"구간이 좁으니 `\|can_run_list\|`는 무시해도 된다"*. 상세 `workspace/engine-port/results/nsl_lever/{RESULT,PREREG}_NSL_P0_REANALYSIS_2026-08-24.md`, `nsl_p0_reanalysis_2026-08-24.json` ★★**E-A 결과(job 892561, 2026-08-25, GPU 0.103 GPU-hr, 요청 0건, 성능 판정 구조적 불가)** — 사전등록 `PREREG_NSL_EA_CAPBANNER_2026-08-25.md`(★계산 전 작성), 판정 **`ARITHMETIC_CONFIRMED`**(P1∧P2∧P3∧C1). 배너 실측: cap 24/48/96 → `max_mamba_cache_size` 24/48/96, `max_total_num_tokens` **337,039 / 327,601 / 308,727**, 실현 cap = 요청 cap(세 셀 전부). ★**P2 완전 선형 — mamba 슬롯당 정확히 393 attention-KV 토큰**(24→48 −9,438 · 48→96 −18,874, 두 구간 일치). ★★**C1 대조가 결정적**: `c48m96`(cap **48** + `--max-mamba-cache-size 96`)의 KV 예산이 **`c96`과 정확히 동일한 308,727**(오차 0)이고 `c48`과 다르다 ⇒ ★**KV 예산을 움직이는 것은 cap이 아니라 mamba pool 크기**이고 cap은 기본값으로 그 pool을 크기 지정하는 **입력**일 뿐이다. ★★**따라서 ③(손잡이 순화)의 처방이 실제로 작동함이 실증됐다** — `--max-mamba-cache-size`를 전 셀 고정하면 KV 예산이 cap과 **분리된다**(NSL-1 **rev2 §3**이 등록했다가 P0 프로브가 되돌린 그 설계). ★교차검증: `c48`의 327,601이 기존 g16 서버 로그 배너와 **정확히 일치** ⇒ 부팅 구성이 역사적 구성을 재현. ★**P3로 조용한 클램프 없음 확인**(감사 주장 3-(3)이 경고한 `estimated`(≤4096) 절단이 이 범위에서 발생하지 않음). ★★**B3는 닫히지 않는다 — 오히려 크기를 얻었다**: cap 48→24 대조는 KV 예산을 **+9,438 토큰(+2.9%)** 함께 움직이므로 mamba 고정 없이 cap arm을 돌리면 그만큼이 교란이다. **금지**: *"cap이 문다/안 문다"*(B1로 점 술어 무효) · *"E-A가 B3를 닫았다"* · **어떤 지연·처리량·goodput 문장도**(요청 0건) · *"cap을 올리면 크래시한다"*(c96 정상 부팅) · *"실현 cap은 항상 요청과 같다"*(**{24,48,96}에서만** — 범위 밖 이식 금지) · *"슬롯당 393 토큰이 모델 무관 상수다"*(**Zamba2-2.7B·ctx4096·mem-frac 0.82 한정**). 새 성능 판정 **0건**·HE0 불변. 상세 `workspace/engine-port/results/nsl_lever/{RESULT_NSL_EA_892561_2026-08-25.md, nsl_ea_banner_892561.json}` |
| `workspace/engine-port/results/kernel_mech/PREREG_STAGE0PP_2026-08-23.md` | ★**`Stage 0″` 사전등록 신설(2026-08-23 작성, ★미감사·규칙층 초안, 게이트 #34 1단, GPU 지출 0·미제출) — 정본 등재 완료(doc-steward, 2026-08-24).** `kernel_mech` rev1–rev8 전 판본의 결정량이 서 있는 `K_set(k)`(NVTX 범위 안 decode green-ctx 스트림 커널) 집합이 **이 기판에서 구성 가능한지 아무도 재 본 적이 없다** — 예/아니오 3문항(nsys가 green-ctx 커널을 node row로 방출하는가·그 row가 stream/context id와 launch correlation id를 갖는가·decode 스텝 경계를 커널만으로 식별 가능한가) + 상수 1개(캡처의 벽시계 배수)로 판정. 등록 중단 규칙: Q1 또는 Q2가 "아니오"면 `TOOL_CANNOT_DEFINE_K_SET` → **kernel_mech 트랙은 이 기판 한정으로 여기서 끝난다**(P1 프로브가 Stage B에 대해 한 것과 같은 형태의 도구 타당성 종결, 1.2–1.6 GPU-hr 미집행). **금지 문장**: "Stage 0″가 트랙을 열었다"·"kernel_mech 트랙을 닫았다"(결과 도착 전). 성능 판정 0건. 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(Stage 0″ 행 신설)·#17(2026-08-24 갱신) |
| `workspace/engine-port/results/nsl_lever/{DESIGN_NSL1_REV3_2026-08-23.md, audit_nsl1_rules_rev3_2026-08-23/VERDICT.md}` | ★★★**NSL-1 rev3 규칙층 재감사 `NO-GO`(2026-08-23, claims-auditor, 게이트 #34 1단, 死因 H1·H2, 차단 H3–H11) — 정본 등재 완료(doc-steward, 2026-08-24).** ★H1(死因): rev3 §1.2가 rev2의 attainment %(pp)를 ITL 밀리초로 오독 — 실측하면 HI에서 ITL 다리 통과율(12.08%)이 TTFT 다리 통과율(30.46%)보다 낮다(더 세게 문다). ★H2(死因): 유일한 생존 전제 "cap이 문다"가 미증명 — Little 법칙 동시성(in-system 인구)은 rate 10·12에서 cap 48을 크게 초과(63.96·83.06)해 running batch 제약과 다른 양. H3–H11(대표): ①거부 논거가 §1-14 과잉 일반화(rate 8만 해당, 6·7은 절벽 아님)·H7 요청-내부 ITL p95 추정기(NR/IN) 미등록으로 δ=1.22pp인데 추정기 선택이 9.92pp를 움직임·H5 rev3 자신의 등록 상수로 계산돼 있지 않음(2.2–3.4배 과소). ★★**§7(성능 판정 아님, §1-7 addendum으로 정본 반영)**: 정본 변화-trace 하네스가 실제 채점하는 것은 `mean`-ITL이고 이 운영점에서 그 다리가 제거하는 양은 0.00–1.21pp뿐(정본 goodput이 TTFT 통과율과 경험적으로 구분 불가) — ★그러나 HE0는 흔들리지 않는다(정본이 이미 p95로 재채점·§1-17은 rate 8에서 측정·rate 12×chat 300/50은 정본이 명시 기각). §6(d): 요청-내부 ITL p95 자체가 58–60ms에 이봉 모드를 가져 자기 metric cliff를 가질 수 있다(PLAUSIBLE). **금지 문장 신설 5건**(§9): "cap은 TTFT 다리에만 작용한다"·"HI에서 ITL 다리는 안 문다"·"HI 동시성 44.19/48이므로 cap은 문다"·"rate 6–8은 정본이 절벽으로 판정한 대역"·"정본 goodput은 TTFT-only 지표였으므로 HE0가 흔들린다". **성능 판정 0건**·HE0 불변(재확인). 정본 반영 = §1-1·§1-7 addendum, §3 항목87–89(신설), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(NSL-1 행 追記)·#17(2026-08-24 갱신)·"방법론 게이트" #67–69(신설) |
| `reports/AUDIT_DEBT_2026-08-23.md` §6 | ★★★**메인 세션 반복 실패 3회 등재 + 방법론 게이트 승격(2026-08-23 작성, 2026-08-24 doc-steward 승격 판단·정본 등재).** 같은 오류("검증 칸에 무엇을 했다가 아니라 무엇일 것이다를 적음")가 kernel_mech rev7 C1·P0-A rev8 헤더·kernel_mech rev8 D1에서 3회 재발(3번은 1번을 수리하는 항목 안에서 재발). 기존 게이트(#62/항목67·82, "이력표에 검증 방법 병기")는 형식상 지켰으나 그 칸 내용이 예측이었다는 점에서 **신규 게이트로 승격**(§3 항목90). ★doc-steward 판단: NSL-1 rev3 H1(단위 오독, 항목87)도 이 메타-패턴의 네 번째 사례로 볼 수 있으나 구체 기전은 항목76·78·87 계열(라벨/단위)이 더 정확히 포착 — 두 계열 모두에 교차 등재, 강제 흡수 안 함. 정본 반영 = §3 항목90(신설), `PROJECT_STATUS.md` "방법론 게이트" #70(신설) |
| `workspace/engine-port/results/kernel_mech/{DESIGN_A1_ENGINE_SUBSTRATE_2026-08-25.md, a1/a1_q3k1_rule.py, audit_a1_rules_2026-08-25/VERDICT.md}` | ★★★**Stage 0‴ A1(엔진 기판) 규칙층 감사 `NO-GO` — ★★★死因 2건(A1·A2, 이 감사 사슬 최초), 2026-08-25, claims-auditor, 게이트 #34 1단, 정본 등재 완료(doc-steward, 같은 날).** A0가 등록한 전이 간극(§0-1)을 엔진 decode 그래프에서 닫으려는 설계. ★死因 A1: nsys `streamId`가 **리포트 로컬**이라 E-L3를 별도 부팅에 두면 `stream="match"`가 원리적으로 불가 — 정합 세계 663,552 전부에서 `KSET_CONSTRUCTIBLE` **0건**(최선 세계도 `CONTRADICTORY_ATTRIBUTION`). ★死因 A2: E-L2·E-L4가 **같은 커널·같은 이름**이라 A0의 고유 커널명 행선택 술어에 대응물이 없고, 남은 선택지는 `streamId`/`greenContextId`(=Q2ae와 **순환**) 또는 미정의 telemetry↔nsys 시계 다리뿐. ★런킬러 B1: `decode_step_count`가 저장소 **전 telemetry에서 0**(`PDMUX_DUAL_WORKER=1`에서만 발화, 런타임 모드 미등록). 대표 차단: C1 `N_MIN_SPLIT_STEPS=200` 死코드(A0 X1의 문자 그대로 재발) · C2 **단위 오독**(1 스냅샷=16 decode step, 교훈 #61/#63/#72의 5번째 재발) · C5 `export="partial"`이 최상위 양성으로 새고 **job 892554가 정확히 그 세계**였음 · D5 `K1_HIGH_AT=2.00` **출처 허위**(rev8에 `K1` 0건, 게이트 #31의 규칙 정본 파일 내부 재발). ★★값어치: 死因 2건·차단 절반이 "분할/무분할이 같은 런 안에서 같은 커널로 3% 듀티·95회 교차"라는 한 뿌리에서 나오고, **`PDMUX_STICKY_PARTITION`**(구현 완료·correctness gate 전부 PASS·`E1_DECODE_REALIZED` 0.0839→1.0000)이 그 뿌리를 없앤다 — sticky ON이면 A2는 부팅 분리로 소멸, A1은 재정의 근거를 얻는다(신규 rule rev + 재감사 필요). 권고: ①§2·§5 sticky 기반 부팅 분리 재작성 ②`stream`·`green` 엔진 응답자 명시 등록(`green`은 서버 프로세스 안 `cuStreamGetGreenCtx`+`cuGreenCtxGetDevResource` 배선) ③Q3 채널 결정(`decode_step_count` 모드 등록 vs `decode_iterations`, 비영 실증 먼저) ④Q3 rev2·K1 rev2·D1/D3 정정 ⑤규칙층 재감사 → 하네스 → 하네스층 감사 → 제출. **rev7·rev8 차단(B1–B5·B7/C1–C10)은 A0·A1 어느 쪽도 건드리지 않아 전부 불변.** 금지 문장: "A0 규칙이 A1을 그대로 채점한다/바뀌는 것은 어댑터뿐" · "엔진 telemetry `stream_index`/`decode_sms`가 분할 실현을 말한다"(축소형만: "어느 파티션을 선택했는지") · "`N_min=200`이 규칙층에 코드로 등록됐다" · "Q3가 성립하면 NVTX 선행조건이 불필요함이 실측된다" · "`K1_HIGH_AT=2.00`은 rev8이 등록한 정지선이다" · "kernel_mech 트랙을 열었다/닫았다". 새 성능 판정 0건·HE0 불변. 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(A1 행 신설) |
| `workspace/engine-port/results/kernel_mech/{DESIGN_A1_REV2_STICKY_2026-08-25.md, a1/a1_primary_rule.py, a1/a1_q3k1_rule.py, a1/DECISION_A1_Q3_CHANNEL_2026-08-25.md, audit_a1_rev2_rules_2026-08-25/VERDICT.md, audit_a1_rev2_rules_3rd_2026-08-25/VERDICT.md}` | ★★★**Stage 0‴ A1 sticky 재설계(rev2) — 규칙층 감사 3회, 전부 `NO-GO`(2026-08-25, claims-auditor, 게이트 #34 1단), 정본 등재 완료(doc-steward, 2026-08-26).** §2 다리를 부팅 분리(B-U/B-S16/B-G/B-S16′[nsys-OFF]/B-D92)로 재작성, 1차 추정량 규칙을 새 파일 `a1/a1_primary_rule.py`로 신설(A0 규칙 `RULE_REV=4`는 동결 — 제자리 수정 시 `a0_verdict_892556.json`의 `rule_sha256` 고정 채점 해시가 깨짐). Q3 채널 = `decode_iterations`(`decode_step_count`는 저장소 0/1,958,528 스냅샷, 전수 `architecture=legacy`). **1회차**: 死因 A1 미해소(A2는 조건부 소멸)·런킬러 B1′(A0 규칙 미개정인데 문서는 개정됐다 보고)·B2(게이트 #21이 `launches` 축 재개방)·B3(§5.1a 0.99→0.95 완화가 반증된 전제 위 — sticky 부팅 21/21 ≥0.9956)·B4(자기모순 3건)·★B5("Ha8+sticky 부팅 선례 없다"가 거짓, job **872800**이 그 job이고 rev2가 인용한 `0.0839→1.0000`이 바로 그 파일 수치). **2회차**: ★판정서가 파일로 저장되지 않음(요지는 이 설계문서 §6.8·§7 + 커밋 `3359fa3`/`7b7b007`/`189acfc`) — P1(B10 primary 미적용)·P2(게이트 #21이 primary에서 재발)·★P5(인용 도구가 거짓 인용을 인증)·P7–P12. **3회차**: 런킬러 R1(부팅 5개/규칙 세계모형 3개 불일치, B-D92 양성 답에 라벨 없음)·R2·R3(상태표·거짓 금지문 3회째 재발)·R4(출처 허위 3회째, 이번엔 그것을 막을 도구 자신이 인증) — ★★사슬 판단표가 형태를 명명: **"수리는 국소, 주장은 전역"**(repair-local truth vs. document-global claims, §3 항목100) + 부수형 "세계모형이 실험설계 성장을 못 따라간다". ★단 "무한반복 아님"(핵심 규칙 로직은 실행으로 전부 검증됨, 4회차 재실패 시 문서 갱신 규율의 실패). **rev7·rev8 차단(B1–B5·B7/C1–C10)은 전부 불변.** 정본 반영 = §3 항목96·100(신설), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(A1 행 追記)·"방법론 게이트" #76·80(신설) |
| `workspace/engine-port/results/kernel_mech/a1_smoke/{a1_smoke.sbatch, RESULT_A1_SMOKE_893663_2026-08-26.md}` | ★★**A1 배관 스모크 — job 893663(2026-08-26, ≈0.014 GPU-hr), 채점 판정 0건(게이트 #25), 세 항목 PASS.** (a) `E1_DECODE_REALIZED(16)=1.0000`(batch-synchronous 워크로드, `t_decode_active=35.5s`, hist `D16`만 — §5.1a가 등록한 모집단 간극[0.99 문턱의 근거 21 부팅이 전부 ShareGPT open-loop]을 닫음) (b) `decode_iterations` 0→415 (c) `PDMUX_GREEN_READOUT` 첫 부팅 실행, sticky division decode 스트림에서 드라이버가 `smCount=16`을 답함(`GREEN_TARGET_CONFIRMED`의 첫 관측, `D=16` 한 점뿐·`D=92` 미관측). 배너로 `pp_size=1 ∧ pp_max_micro_batch_size=None` 실측 확인(NSL ②§1.2 전제). ★★**한정 엄수**: n=1 부팅·35.5초 — *"batch-sync에서 realized는 1.0이다"* 로 일반화 금지, 사는 것은 "기전이 존재하는 모집단에서 게이트가 물리적 사실 때문에 발화하지 않는다"뿐. **금지 문장**: "스모크가 통과했으므로 A1을 제출할 수 있다"(규칙층 3회 전부 `NO-GO`) · 어떤 성능·지연·처리량 문장도. 정본 반영 = `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(A1 행 追記) |
| `workspace/engine-port/results/nsl_lever/{PREREG_NSL_STEP3_KNOB_PURITY_2026-08-25.md, DESIGN_NSL_STEP2_ADMISSION_SITES_2026-08-25.md, nsl_eb/PREREG_NSL_EB_ATTRIBUTION_2026-08-25.md, nsl_eb/nsl_eb_rule.py, audit_nsl_bundle_2026-08-26/VERDICT.md}` | ★★★**NSL ③②E-B 묶음 — 그 트랙 첫 규칙층 감사 `NO-GO`, ★死因 4건(2026-08-26, claims-auditor, 게이트 #34 1단), 정본 등재 완료(doc-steward, 같은 날).** ③(손잡이 순화 사전등록, R1–R6, cap 술어 상수=`pp_max_micro_batch_size`) · ②(`batch_is_full` 사이트 5개/도달 2개, 초판 `:2369` "도달" 자기 정정) · E-B(`nsl_eb_rule.py`, 13,440 세계, cap 스윕 제외 한 셀 귀속으로 축소). **死因**: D1(`WORKLOAD_NOT_SATURATING`이 실질 성공[등록 rate-3 부팅 4개, ≈0.7 GPU-hr]을 삼킴, §3 항목35 追記) · D2(TOOLLIMIT 유일 술어 `SITES_INCOMPLETE`에 관측 채널 없음, §3 항목98) · D3(추정량이 순서통계량[§3 항목97] + 거울 대칭 검사를 격자 인공물 근거로 삭제[§3 항목93 追記]) · D4(cap 축 제거가 답을 미리 정함). ★**반증 실패**: ③ 코드 사실 전부 정확 · ②§1.1·§1.2가 주장보다 강함(`pp_max_micro_batch_size`가 실현 cap으로 채워짐, 구조적으로 강건) · E-A 수치 전부 재현. ★★§4.1 헤드라인이 거짓으로 확인(A1 3회차 6가족 중 4개만 베끼고 그 회차 런킬러 3개 누락 — §3 항목100 재현 사례). de-confound 처방 자체가 자유 모수일 수 있다는 관찰(B2, §3 항목99)도 이 감사에서 도출. **금지 문장**: "cap이 문다/안 문다" · "①이 잰 정본 셀이다"(cap arm 하나뿐) · "NSL이 admission 축을 쟀다" · "②의 엔진 패치가 배선됐다"(0줄). 새 성능 판정 0건·HE0 불변. 정본 반영 = §3 항목97–99(신설)·35·93(追記), `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리(NSL-1 행 追記)·"방법론 게이트" #77–79(신설) |
| `workspace/engine-port/scripts/discipline/{check_line_citations.py, line_citations.json, check_doc_facts.py}` | ★**규율 도구 2종 신설(2026-08-25~26, 메인 세션, GPU 0)** — 산문 규율 반복 실패 가족을 기계 검사로 이전. `check_line_citations.py`(+매니페스트 50건, 단위 테스트 16) = 지문 기반 드리프트 검출 + 정정 인용 제시 + 재베이스 거부 + bare 인용/`[HIST]`/고아 키 탐지. `check_doc_facts.py`(11 facts/14 occurrences, 첫 실행 7건 적발) = 문서 자기-아티팩트 수치를 진리원과 대조. ★**두 도구 다 한계가 감사에서 즉시 노출**: line-citations는 `--snapshot`이 편집 파일 기준선을 조용히 갱신해 거짓 인증을 낼 수 있었다(§3 항목96, 재베이스 거부+고아 탐지로 부분 수리) + bare `:NNN`·쉼표 목록 미포착 · doc-facts는 표 안 수치를 못 읽어 NSL §4.1 헤드라인 오류를 못 잡음. **아직 사전등록 "제출 전 체크리스트"에 등재되지 않음.** 정본 반영 = §3 항목96(신설) |
| `workspace/engine-port/results/tc1_model_attrib/{PREREG_TC1_RULES_2026-08-27.md, tc1_rule.py, audit_tc1_rules_2026-08-27/VERDICT.md, PREREG_TC1_RULES_REV2_2026-08-27.md, tc1_rule_rev2.py, audit_tc1_rules_rev2_2026-08-28/VERDICT.md, PREREG_TC1_RULES_REV3_2026-08-28.md, tc1_rule_rev3.py, audit_tc1_rules_rev3_2026-08-28/VERDICT.md, probes/}`, `deprecated_v2/README.md` | ★★★**TC1(모델귀속) — 규칙층 감사 3회, 전부 `NO-GO`(2026-08-27·2026-08-28×2, claims-auditor, 게이트 #34 1단), 정본 등재 완료(doc-steward, 2026-08-28 2차).** rev1: 死因 4(F1 sticky+bind 상호배타 ⇒ `MEASUREMENT_ABSENT` 강제·F2 anchor=argmax ⇒ `NO_FLIP_BOTH_LOSE` 강제·F3 estimand 3종 미지정·F4 부호 재척도불변 방어가 대수적 거짓)·차단 18. ★**GPU 실측 F2 확정 프로브 job 896565**(2026-08-28, ≈0.20 GPU-hr, `F2_CONFIRMED`, `SW=0`·`gpC=3.232`) — 단 rev2 재감사가 서버 로그(`SLO-FEAS refused=152`)로 "죽음"이 아니라 "봉쇄"임을 확인(B29, 메모리항목21 거울상). rev2: `visits_argmax` 신설로 F2를 우회하려 했으나 강제가 **이름만** 바뀜(F5=`CONTROLLER_DEGENERATE`) + δ 미재도출로 최빈 결과가 `INCONCLUSIVE`(F6, P≈0.66) + §7 세 대조 전부 반증불가(F7) — 단일 판정질문 답 = **"국소였다"**(死因 3·차단 12, B19–B30). 설계층 도달가능성(GPU 0): 시나리오 A(정본 지지 좌표) = `NOTHING_PURCHASABLE`. **rev3**(`ctrl_H=blocked` 재정의)이 시나리오 A를 일단 `DISCRIMINATING`으로 되돌렸으나 규칙층 재감사 死因 5(F8–F12)·차단 10 — 단일 판정질문 답 = **"네 번째 고리다"**(옳은 국소 수리 셋이 각각 새 강제를 만듦, F8 주효과 축 소실이 가장 무거움). ★**P3 프로브**(jobs 896689/896690, Qwen2.5-3B 대조, ≈0.28 GPU-hr) — `MEASUREMENT_ABSENT`, 등록된 두 뿔보다 나쁜 **"셋째 뿔"**(배선이 아니라 물리: 짧은 프롬프트 모델은 동시성 자체가 발생하지 않음). ★**모델 전환**: Zamba2-2.7B(ctx 4096)→**Nemotron-Nano-9B-v2-Base**(ctx 131072), 대조 arm **Qwen2.5-7B**(부팅 스모크 jobs 896760/764/767 배관 확인). ★★**백엔드 강제 교락 발견**(job 896776): Nemotron-H+`triton`=부팅 거부·Zamba2+`flashinfer`=스케줄러 사망(2/2) ⇒ 두 모델 계열의 동작 가능 백엔드가 서로소, "모델 고정·백엔드만 변경" 셀 불가능(신규 게이트 #83/§3 항목103) — 상세 `deprecated_v2/README.md`(비준 완료, §7). ★★**도구 자기감사**(commit `5d180a6`) — `design_reachability.py`가 자기 spec을 잘못 통과시킨 결함 발견, `RESTRICTIONS_INERT` 등 신설(`TOOL_REV 2`) ⇒ TC1 rev3 spec 판정 `DISCRIMINATING`→**`BLOCKED`**로 하향. **금지 문장(신규)**: "TC1 rev3이 규칙층을 통과했다"·"P3가 배선 결함이다"(물리임)·"모델을 바꾸면 TC1이 재개된다"(rev1–rev3 死因은 anchor=argmax 구조 자체, 모델 전환으로 자동 해소 안 됨 — rev4는 신규 설계 필요)·Zamba2 arm의 δ·anchor·estimand 결론을 Nemotron-Nano-9B-v2 arm으로 이전. 새 성능 판정 0건·HE0 불변. 금지 문장·상세는 `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리 tc1_model_attrib 행. 정본 반영 = §3 항목101–103(신설), `PROJECT_STATUS.md` "방법론 게이트" #81–83(신설) |
| `workspace/engine-port/results/m4r_confinement/{PREREG_M4R_RULES_2026-08-27.md, m4r_rule.py, audit_m4r_rules_2026-08-27/VERDICT.md, PREREG_M4R_RULES_REV2_2026-08-28.md, m4r_rule_rev2.py, audit_m4r_rules_rev2_2026-08-28/VERDICT.md, probes/}` | ★★★**M4R(confinement) — 규칙층 감사 2회, 전부 `NO-GO`(2026-08-27·2026-08-28, claims-auditor, 게이트 #34 1단), 정본 등재 완료(doc-steward, 2026-08-28).** §1-24·§1-26(B) 후속. rev1 F1: 노출변수 `R`이 정본 등재 항등식(`decode_sms≠108 ⟺ prefill_active_batch_size>0`, §1-25 追記·§1-26(B))과 aliased — G16 confined 스냅샷 100.0%가 decode=D SM, SM 맞추면 R이 1.762→1.097로 붕괴·전 셀 `R_MIN` 미달·부호가 108/D와 같은 모양(§3(a) confinement 예측과 반대). rev1 死因 4·차단 16. rev2가 `R_matched`(SM 맞춘 대조)로 estimand를 이관했으나 F1′: `sm_match` 가드 자체가 엔진이 강제하는 항등식(28파일 39,849구간 반례 0)이고 "SM 매칭"은 구간의 **왼쪽 끝점**에서만 성립 — 자유 다리는 파티션 복원 지연 구간 자체(65–87%가 앞뒤 모두 108 SM), batch 층화 시 108/D 서명 재출현(1.061–1.387). 대조 4종 전부 반증불가(F2′), 7셀 중 6셀이 자기 가드에 막히고 유일 생존 셀 `RESIDUAL_INCONCLUSIVE`(F3′, 블록 t-CI 7/7이 1 포함), 드레인 "포화"가 표본 해상도 구멍이었음 확인(F4′) — rev2 死因 4·차단 12. ★★**불변 재확인**: `CONSENSUS §1-24`는 반증되지 않았다 — 두 감사 모두 "이 채널로는 답할 수 없다"고만 말한다. **유일한 해소 경로 = `PDMUX_STICKY_PARTITION=1` 신규 측정**("M4R은 GPU 0이다" 금지 문장, ★rev1이 이미 금지했고 rev2 §1 F2 행이 위반 — B10′). 새 성능 판정 0건·HE0 불변·§1-24 불변. 금지 문장·상세는 `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리 m4r_confinement 행. 정본 반영 = §3 항목101(신설), `PROJECT_STATUS.md` "방법론 게이트" #81(신설). ★★**정정 追記(2026-09-09, doc-steward, `longctx_conflict/audit_dutycycle_2026-09-08/VERDICT.md` 死因 R3)**: F1′의 "28파일 39,849구간 반례 0"은 **⟸ 방향만 참**이다 — 같은 28파일 전수 재집계로 `split∧pab==0`이 **1,643건**(split의 35.8%) 확인됐다(`nonsplit∧pab>0`은 0건 그대로). 반증되는 것은 **스냅샷 기록 시점의 동치**(record-skew)이지 코드 분기 술어 자체가 아니며, F1′의 estimand-미식별 `NO-GO` 판정은 불변이다. 동일 정정을 `CLAIM_EVIDENCE_MATRIX.md:264`에도 반영, 상세 §5-6 2026-09-09 항 |
| `scripts/discipline/design_reachability.py`(저장소 루트) + `workspace/engine-port/scripts/discipline/{presubmit.py, presubmit_registry.json, PRESUBMIT_CHECKLIST.md}` | ★**설계층 도달가능성 메타검사 + 제출 게이트 신설(2026-08-28, GPU 0, 성능 판정 대상 아님)** | TC1 rev2·M4R rev2 두 재감사가 공통 요구한 메타검사 — 규칙 파일의 `T2_reachable`(격자 내부 성질)과 달리 등록된 설계+이미 측정된 데이터가 실제로 낼 수 있는 실질 라벨을 묻는다(모든 제약에 출처 문자열 강제). `presubmit.py`가 규율 도구 4종(`check_line_citations`·`check_doc_facts`·`check_citation_stops`·`design_reachability`)의 **첫 등록된 실행 지점**(감사 B11이 2026-08-26에 지적한 결손 해소). 현재 실행: `exit=1`(제출 금지) — line_citations/doc_facts/citation_stops `OK`, reachability `reach_spec_rev3_A.json→DISCRIMINATING`(OK) / `reachability_spec.json→SINGLE_LABEL_FORCED`(BLOCK, M4R rev2). ★**경로 미정본화**: `design_reachability.py`가 저장소 루트 `scripts/discipline/`에 있고 기존 도구 셋은 `workspace/engine-port/scripts/discipline/`에 있다 — 동시 세션이 그 경로로 호출 중이라 지금 옮기지 않았다(doc-steward 소관, 다음 세션 조율); `presubmit.py`는 두 위치를 모두 찾는다. 정본 반영 = §3 항목101(신설), `PROJECT_STATUS.md` "방법론 게이트" #81(신설) |
| `workspace/engine-port/results/cp_baseline/` | ★★★**cp_baseline(chunked-prefill baseline) — 규칙층 감사 4회, 전부 `NO-GO`(2026-09-01, claims-auditor, 게이트 #34 1단), 정본 등재 완료(doc-steward, 2026-09-01).** 사용자 요청("정책 비교군 정리 + chunked prefill을 비교 대상으로 추가")에서 출발해 CP-1 rev1(死因9)→rev2(死因7, 71%가 직전 수리의 그림자)→CP-0 rev1[3회차](死因6)→CP-0 rev3[4회차](死因8, 24건 중 11건[46%]이 순수 전파 실패)로 4연속 `NO-GO`, GPU 4 job 1.36 GPU-hr(전부 계측·축 검증, 새 성능 판정 0건). **P1**: 1차(899768) `P1_BLOCKED_INSTRUMENT`(하네스×텔레메트리 상호작용) → 3중 수리 후 재실행(900053) `P1_ACCEPTED` 7/7. ★**F3 기전 관측 확인** — `--chunked-prefill-size`가 prefill 예산과 piecewise CUDA graph 캡처 범위를 동시 결정, cps −1서 캡처 목록 len 0 관측(스코프: Zamba2-2.7B·이 트리·arm당 n=1, pdmux arm 파급은 미검증 관측). **G1 프로브**(900067): 등록 술어(threshold 0.80, 격자{2,4,8})는 두 arm `CAPACITY_BRACKETED`를 내나 rate 8에서도 달성 처리량 단조 상승(+12.4%/+7.0%) ⇒ 이 축·격자·임계로는 포화 미식별(계측 축 판정, arm/정책 판정 아님). `band_vs_sd`(plateau 술어) 미등록 — 다음 판본 선결조건. presubmit override 2건(사용자 명시 승인, M4R/TC1 전역 차단과 별개). ★날짜 정정: 산출물 다수의 파일명·본문 날짜 2026-08-28 오기(실제 2026-09-01) — 개명 없이 배너+`DATE_CORRECTION_NOTE.md`로 정정. **금지 문장**: "P1/G1이 chunked prefill 정책을 비교했다"·"F3 관측이 정본 pdmux 캠페인의 piecewise 상태를 확정한다"·"CP-0 용량 축은 원리적으로 불가능하다"·"CP-0 본체가 제출 가능하다"(G2·G3·G7·G8 미해소, G4는 rev4 수리됨·미감사). ★★**원래 질문(chunked prefill vs pdmux 정책 비교)은 여전히 0건 측정.** 새 성능 판정 0건·HE0 불변. 금지 문장·상세는 `PROJECT_STATUS.md` "다음 실험 gate" #11 레지스트리 cp_baseline 행. 정본 반영 = §3 항목104–107(신설)+항목90·100 追記, `PROJECT_STATUS.md` "방법론 게이트" #84–87(신설)+#70·#80 追記. ★★★**追記(2026-09-03, 5·6회차 규칙층 감사, 둘 다 `NO-GO`)**: 5회차(CP-2 rev1) 死因 H1–H8·그림자 81%, 6회차(CP-2 rev2) 死因 F1–F8·그림자 **88%(트랙 최고)** — 단일 판정 질문 답 = *"수리의 절반이 조건 등록이 아니라 조건 삭제였다. 삭제는 감사에 안 잡힌다."* GPU 18 job 5.78 GPU-hr(V-probe 8job 2.16·W1 스모크 4job 0.50·모델 부팅 스모크 2job 0.36·W1 본 2job 1.56·correctness gate 2job 1.20) — 새 성능 판정 0건. **V-probe**가 死因 H1을 확증(job-내 Δ SD `fused_default` 1.99%/`d44` 6.13%, arm×노드 완전 교락이라 두 SD 비교 금지). **W1**(Nemotron-Nano-9B-v2)이 이 트랙 반복 붕괴의 구조적 원인을 처음 측정 — `d44`와 cp 두 가족이 서로 다른 SLO 다리에 묶여 등록 사다리 안에서 비교 부호가 뒤집힌다(n=1, 순위 아님). **ShareGPT 전수 센서스**(92,824행)는 정본 trace에서 chunked-prefill 처치가 발화한 적이 없음을 확인(`cps 8192` 초과 0/무제한 56건). **correctness gate**는 56 비교 중 55 바이트 동일로 통과(동시성 미검증). **모델 부팅 스모크**는 게이트 #83의 백엔드 강제가 `nemotron_h` 계열에만 걸림을 확인. 설계 결정(사용자): piecewise 전 arm OFF(F3/G4 교락 닫힘)·W1용 모델 Nemotron-Nano-9B-v2+flashinfer 전환(정본 정책 결과와 직접 연결 단절). ★도구·장부 결함 2건: `presubmit.py`가 read-only 아님(타 트랙 인증서 재작성, 다른 세션 미커밋 작업 소실 후 복구) · 死因 G8이 2026-09-01 등재 시점부터 정본 장부에서 누락돼 있던 것을 이 세션이 위에서 정정. 정본 반영 = §3 항목108–109(신설), `PROJECT_STATUS.md` "방법론 게이트" #88–89(신설). ★★원래 질문은 여전히 0건 측정. 상세 `workspace/engine-port/results/cp_baseline/{RESULT_VPROBE_2026-09-01.md, RESULT_POSITIONING_AND_WORKLOAD_2026-09-02.md, RESULT_SHAREGPT_CENSUS_2026-09-02.md, RESULT_W1_2026-09-02.md, RESULT_CORRECTNESS_GATE_2026-09-03.md, audit_cp2_rules_5th_2026-09-01/VERDICT.md, audit_cp2r2_rules_6th_2026-09-03/VERDICT.md}`, `../model_roster/RESULT_MODEL_BOOT_SMOKE_2026-09-02.md`, `handoff-report/session_handoff_2026-09-03.md` |
| `workspace/engine-port/results/longctx_conflict/` | ★★**longctx_conflict — 규칙층 감사 2회, 전부 `NO-GO`(2026-09-08, 2차 세션, claims-auditor, 게이트 #34 1단), 정본 등재 완료(doc-steward, 2026-09-08).** 사용자 발의로 §5-6(long-context 전환)의 재개를 두 판본(rev1 死因8·차단11, rev2 死因9·차단12) 설계, 트랙 계열 누적 **12연속** `NO-GO`. GPU 0(전부 사전등록·감사·기존 텔레메트리 재분석) — 새 성능 판정 0건. ★**Stage 0 잔류 GPU-0 재측정**(정본 함수 `e1_pin_check::compute_decode_realized`) — 스윕 27셀 realized 0.6986–0.9994(≥0.95 20/27, 파티션은 발화했다) · D108 9셀 realized ≤0.0437(16 SM 94–100%, `D16≡D108`의 원인은 "둘 다 16") — §1-21/C1과 같은 방향. ★★**신규 confound `C-R`을 같은 세션이 스스로 강등** — 지배 성분은 기전이 아니라 `compute_decode_realized`의 구간 부과 아티팩트(순간 상태에 스냅샷 간격 전체를 부과, `T_C16384_D16` 25.70 s). bin0 발생률의 arm 차이(T@16k 29.8% vs H@16k 0%)는 실재하나 원인 미확정. ★**감사 2F9(신규)**: decode-only+prefill 유휴+sticky는 PD-mux 운영점이 아니다(성분 측정, `[[scale-8b-sm-sensitivity]]`와 같은 형태). **방향 판정**: (ㄴ) L1 직행(ITT) 채택(§5-6 stake #1에 직접 답, 실현 게이트 불필요 — ⚠️ITT 재프레이밍은 미감사), (ㄱ) 축소 L−2는 보류(기각 사유는 비용이 아니라 2F9). **L−2는 여전히 "게이트 미실행"**. 정본 반영 = §3 항목118–120(신설), `PROJECT_STATUS.md` "방법론 게이트" #98–100(신설). 상세 `workspace/engine-port/results/longctx_conflict/{PRIORITY_2026-09-08.md, PREREG_L2_2026-09-08.md, PREREG_L2_REV2_2026-09-08.md, RESULT_RESIDENCY_2026-09-08.{md,json}, FINDING_BIN0_2026-09-08.md, DIRECTION_2026-09-08.md, audit_l2_rules_2026-09-08/VERDICT.md, audit_l2_rules_2nd_2026-09-08/VERDICT.md}`, `handoff-report/session_handoff_2026-09-08.md` "2차 세션" 절. ★★**追記(2026-09-09, doc-steward)**: 위 (ㄴ) L1 직행을 `PREREG_L1` rev3로 밀었으나 규칙층 감사 `NO-GO`(死因 3F1: 판정 면 `S_norm`이 ITL 결합항 미정규화 ⇒ 도착률 규칙이 decode 동시성을 ctx와 ≈15× 공선으로 묶음, 트랙 계열 누적 13연속). 대안 `PREREG_RATIO` rev4(처치 실현 듀티사이클 `f`를 다리로)도 `NO-GO`(死因 R1: 앵커 셀 `f≈0.004`가 등록 문턱 0.20을 51배 차이로 자기 기각, 트랙 계열 누적 **14연속**). 결과 감사 `RESULT_DUTYCYCLE_G16`도 `NO-GO`((B) 방향만 생존, (C)·(D) 철회 — 死因 R3, g16 28파일 전수 `split∧pab==0` 1,643건[35.8%]). ★이 트랙 최초 GPU 지출: 계측 프로브 5건 **0.818 GPU-h**(`BOOT_OK`·`SPLIT_FIRES`·`HOMOG_FREE`·계측 4/4·1지지/2VOID/3지지), `itl_solo` 실측(13.0ms)이 `RATIO` `C` 상한을 0.70→0.23으로 무너뜨림. ★★정본 정정: 위 m4r_confinement 행 "39,849구간 반례 0"은 한 방향만 참(⟹ 방향 1,643건 반례, 코드 술어가 아니라 record-skew 아티팩트). 다음 방향(합의, 미등록): `R≈0.3–0.45`에서 knee 이상 1요인 static split 스윕, n≥6. 신규 게이트 §3 항목121–123. 상세 §5-6 2026-09-09 항, `handoff-report/session_handoff_2026-09-09.md`. ★★追記(이 행은 rev57까지만 반영 — **최신은 §5-6 참조**): rev58(2026-09-09 2차 세션)에서 위 스윕이 규칙층 3판본(`PREREG_SWEEP` rev1·rev2·`PREREG_P6_ITL_ORDER`) 전부 `NO-GO`(트랙 계열 누적 17연속)로 종결되고 stake #1 구조 판정("이 기판의 공통-`W` 설계로는 답할 수 없다" — 스코프 선언, 반증 아님)이 등재됐으며, rev59(2026-09-09~10)에서 Step 1(job 905958)+P7(job 905994) 계측이 이 트랙 최초 부팅간 분산 상한(`itl95` 2.6–3.2%·`μ_p` 2.4–6.1%)을 사고 `σ_seed`가 잡음이 아니라 부하임을 발견했다(신규 게이트 #104–117, §3 항목124–137). stake #1은 여전히 구매 불가로 종결 상태, 새 성능 판정 0건. 전문은 §5-6 2026-09-09 2차 세션 항·2026-09-09~10 항 참조. |
| `workspace/engine-port/results/tooling_gate14/`(브랜치 `fix/gate14-tci-analyze` 전용, **main 미병합**) | ★★게이트 #14 도구 수리 착수(2026-09-08, 2차 세션, 사용자 지시로 별도 브랜치) — `benchmarks/pdmux_eval/analyze.py`에 t-CI 3함수 추가, 검증(행동 보존 5,100키 불일치 0·회귀 314 OK·변이 4/4 killed) 통과. 설계서 규칙층 감사 **`NO-GO`**(死因4·차단12) — 死因 F1만 수리(판정 경로 n 하한 부재), F2–F4·차단 12건은 열려 있다. **"게이트 #14를 닫았다" 금지.** main은 원본 397줄 그대로. `reports/AUDIT_DEBT_2026-08-23.md` §10.3 P0-4 = **부분 이행**. 정본 반영 = §3 항목27 追記+118–120(신설) |
| `handoff-report/gpu_rental_checklist_2026-09-18.md` + `workspace/engine-port/results/r2_eval/e2_sticky_prereg/VERDICT_e2_substrate_portability_2026-09-18.md` + `handoff-report/vllm_baseline_stack_2026-09-18.md` + `workspace/engine-port/env/cpu_regression_baseline_2026-09-18.md` + `workspace/engine-port/results/local_smoke_5060ti_2026-09-18/` + `handoff-report/ssm_kernel_sm_partition_2026-09-21.md` | ★★**2026-09-18~2026-09-21 로컬 세션 묶음(GPU 지출 0·새 성능 판정 0건, doc-steward 등재 2026-09-21).** (1) `gpu_rental_checklist`가 upstream `v0.5.10` 소스 1차 확인으로 "PD-mux가 major 10+에서 엔진 단계 `ValueError`로 거부된다"는 옛 `CLAUDE.md` 서술이 **자동 격자(`divide_sm`) 경로 한정**이며 이 프로젝트가 쓰는 `manual_divisions` 경로에서는 미발화함을 발견 → `VERDICT_e2_substrate_portability` Q4가 독립 검증 **`CONFIRMED(스코프 한정)`**(단 "그러므로 major 10+에서 돌아간다"는 거짓, 항목278). ★**스코프 정정(2026-09-22, 코드 근거 감사 `reports/audit/2026-09-22_scope_lineage/` I-1, 사용자 승인 2026-09-24, doc-steward 등재)**: "이 프로젝트가 쓰는 `manual_divisions` 경로"는 전부가 아니라 **55/59**(`yaml.safe_load` 전수 파싱) — 나머지 4개(byte-identical `pdmux_a100_smoke.yml`, sha256 `8e991318…`)는 이 키가 없어 자동 격자(`divide_sm`) 경로로 가며, 그 config를 쓰는 job script 27개에 **P1.7 4모델·P1-opint(873944/873945)·`p1_gates/gate2` HOLB**(위 §1 rev44 residency 수치의 원 캠페인)가 들어 있다 ⇒ `get_arch_constraints`는 **우리 실행 경로에서 발화한 적이 있다**(단 A100은 major 8이라 결과 자체는 안 바뀜). "미발화"는 `manual_divisions` 계열(E1/S2/λ0/E2) 한정으로만 참. 로컬 미실행 결론 불변. 상세 §3 항목280. (2) 같은 VERDICT가 E2 등록의 **기판 이식성**을 감사 — 기판(A100→A100) 자체는 死因 0이나 하네스 텍스트·예산 집행기(`--time` 하드 캡)·과금 모형 세 가지가 걸려 **`REFUTED`**(기존 OVERRIDE 그대로 무효, 새 OVERRIDE 필요, 항목279) 판정 + **신규 caveat 제안 E2C-36…E2C-39**(offered 사다리는 A100 D44 전용, 어떤 게이트도 기판 변화를 탐지 안 함, realized green-context SM 미측정, SLURM 밖 실행 시 3.0 GPU-h 하드 캡 미집행) — **판정서 참조로만 승계, E2 사전등록 본문[PREREG rev1–3]은 등록 무결성 보존을 위해 편집하지 않는다.** ★새 OVERRIDE 승인 여부는 **사용자 결정 사항**(doc-steward가 승인하지 않음). (3) `cpu_regression_baseline`이 로컬 정본 검증 기준선을 확정(598 tests, miniconda base `python3`, §258 아래 PROJECT_STATUS 정본 반영) — "140 tests/73초"(이전 머신 값) 3곳[`migration_plan_local_dev_remote_gpu_2026-09-18.md`·`session_handoff_2026-09-17.md`·`tools/claude/agents/experiment-runner.md`] 정정. (4) `local_smoke_5060ti`는 로컬 GPU(sm_120) vLLM 3B 스모크 — 게이트 1 배너 포함, 어떤 결론의 근거도 아님. (5) `vllm_baseline_stack`은 vLLM 대조군 스택 정리(등재만, 새 분석 없음). (6) `ssm_kernel_sm_partition`은 SSM 커널×green-context SM 분할 코드 사실 정리(§7 grid 정책·§8 `sgl_kernel` 소스 검토) — 코드 사실 수집이며 새 성능 판정 아님. `CLAUDE.md`(작업 루트, `tools/claude/workspace/CLAUDE.workspace.md` 동기화 완료) "환경 / 실행" 절이 (1)에 맞춰 정정됨. 정본 반영 = §3 항목278–279(신설), `PROJECT_STATUS.md` "방법론 게이트" #258–259(신설) |
| `reports/system_design_anchor_2026-09-30.md` | ★★**설계 기준선(anchor, 2026-09-30 사용자 지시) — 지위: 프로젝트 전체의 설계 좌표계, 결과 정본이 아님.** SM 배분형 단일-GPU PD-mux 스케줄러(Bullet/MuxWise 계열)를 hybrid로 확장하는 일이 "자명하지 않다"는 것을 중심 주장으로 재정의(조작적 정의 3조건·반증 4갈래, §1). 시스템 구조(F1 재정렬 훅·pause manager 신규, §2)·정책 스택(규칙 1개+예측기 3판 P_gen/P_gen+recal/P_hyb, §3)·pause manager 계약(불변식 4개, §4)·증거 사다리(3-a→S0′→S1→5-a→5-b, §8) 고정. **측정 결과 0, GPU 0.** 시각화 스냅샷 `handoff-report/artifacts_2026-09-30/hybrid_pdmux_anchor.html`(개념도, 수치 없음). 첫 자식 문서 `workspace/engine-port/results/hybrid_sched_s0/DESIGN_S0_REV1_2026-09-30.md`(offline 결정 발산 검사, S0)는 규칙층 감사 **`NO-GO`**(`.../audit_s0_rules_2026-09-30/VERDICT.md`, 死因 5: K1 항등식·K2 estimand 부재[G-PAUSE=Bullet 허수아비]·K3 해석 폭 반전·K4 라벨 비전사·K5 폐쇄 루프 미정의) — 개선 제안 S0′(예측기만 교체)는 3-a 실측 프로파일 선행 필요. `.../engine_porter_review_2026-09-30.md`(읽기 전용, PAUSE 훅 실현 가능성 확인, 착수 안 함)도 이 자식 세트. 새 성능 판정 0건·Claim 등급 변경 0건 |
| `reports/ttft_measurement_definition_review_2026-09-28.md` | **[제안]** TTFT 정상성 검사 3종(F-E·게이트#12 큐-성장·`prefill_queue_depth` 추세)+`W_queue`/`S_prefill` 분해 규약 제안. 현행 TTFT(클라이언트 송신→첫 토큰) 정의 자체는 불변, 문제는 정의가 아니라 운용 조건 3가지. 2026-09-30 engine-porter 확인으로 분해 전제 1 해소 + 추가 발견 2건(`prefill_run_batch_*` PD-mux 미기록, decode OOM retract가 `wait_queue_entry_time` 덮어씀 → retract 요청 분해 제외 규칙). **claims-auditor 사전 감사 전, artifact 미반영**(사용자 지시). 새 게이트 번호 없음(기존 F-E·#12·항목32의 통합) |
| `reports/cost_model_design_space_2026-10-01.md` | ★**(2026-10-02 등재) cost model 설계 공간 — `system_design_anchor_2026-09-30.md`의 자식 문서, 측정 결과 0.** CM-1…7(비용 모델 후보)+"누가 정하는가" 열, X-1…11(선행 원문 정독에서 추출한 전제, 정정 포함), A1–A11(실험 arm 후보), 배치 지도 §5, 조성 3층 §1.0(M/U/E, H층 누락은 `definition_blind_spots`에서 지적). **CM-1·X-7의 "SSM은 SM 둔감" 전제를 철회**(§1-21·Claim C2와 충돌 확인). 앞으로의 사전등록·엔진 수정 좌표계일 뿐 성능 판정 아님 |
| `reports/prior_cost_models_bullet_muxwise_2026-10-01.md` | ★**(2026-10-02 등재) 선행 cost model 정독 — 이력 비교 자료, 새 측정 없음.** Bullet(SRM·α 간섭 모델·Algorithm 1)과 MuxWise(식 1·2·contention guard·N_PL)의 로컬 camera-ready 원문을 정독해 우리 cost model 설계와의 대응·공백을 정리. CM-1…7/X-1…11 설계가 이 문서의 정독 결과를 전제로 함 |
| `reports/definition_blind_spots_2026-10-01.md` | ★**(2026-10-02 등재) 정의 사각지대 D-1…D-12 — 사용자 결정 대기, 측정 결과 0.** 최상위 5: p95 집계가 PAUSE 간격을 가림 · 입력 길이 1층(span) 하한 미정의 · 변화 trace 정상성 규약 미정의 · 결정 반영 지연(decision-to-effect lag) 미모델 · 조성 축에 H(기판) 층 누락(M/U/E 3층에서 M/U/E/H 4층으로 재정의 필요). HE0 오염 감사의 D-1…D-8 제안 세트가 이 문서 계열에서 파생 |
| `reports/prefill_attn_ssm_length_review_2026-10-01.md` | ★**(2026-10-01 rev2, 2026-10-02 등재) 핵심 동기 검토 — rev1 `INACCURATE`(정정 16) → rev2.** 방어 가능 문장 = "코어 vs mixer 시간이 L≳2k에서 L^1.92(코어)/L^0.95(mixer) 스케일"(단일 모델 micro 스코프 필수) + 조건부 per-op 교차점 ≈2.75k(백엔드 의존). **"span 비용=조성×길이"는 NOT-YET-SUPPORTED.** **"decode SSM은 SM 둔감"은 사용 금지**(§1-21·Claim C2가 반증). job 896776 수치는 인용 금지. rev1의 "교차점 불일치"는 attention 모듈 필드와 코어 필드를 비교한 가짜였다(§3 항목18 계열 追記 참조) |
| `workspace/engine-port/results/r2_eval/lambda0_vessl/{PREREG_LAMBDA0_VESSL_2026-10-04.md, RESULT_lambda0_vessl_2026-10-04.md, VERDICT_lambda0_vessl_rules_2026-10-04.md, VERDICT_result_lambda0_vessl_2026-10-04.md}` | ★★★**(2026-10-04, doc-steward 등재) λ0 VESSL 재앵커 — rev5 사전등록·追記에 대한 기판 이식 追記(rev5 규칙 한 글자도 변경 없음), 규칙층 `GO-with-caveats`(LV-1…14, 死因 0) → Job `pdmux-lambda0-vessl-1d47d3e-20261004084945` 실행 → 결과 감사 `CONFIRMED`(死因 0, 정정 7건 R-1…R-7).** KISTI job 908623의 rev5 판정 경로를 바이트 동일 재실행해 두 shape 모두 `KNEE_BRACKETED`+`SEED_REPEAT_HOLDS` — 등록 §4-4 규칙상 λ\*는 KISTI와 **구별되지 않는다**(\|Δ\| A 1.95%·B 0.97% < 3%, 범위 비중첩 조건만 참; 이는 **두 Job이 실행된 그대로의 값**에 대한 서술이며 기판 동등성 이식이 아니다). 인용 가능 λ\*: A ≈2.99 req/s(`--max-running-requests 48` 구속 처리율, 실현 D44 E-time 13.89%, decode-busy 91.2%가 비분할(0,108)), B ≈0.690 req/s(D44 E-time 97.38%, 라벨은 `ACH_HI` 0.981에서 소멸). 산포(LV-6, n=4 한 Job·한 노드): A 0.54%·B 0.12%(기준선 분산·설계 입력 사용 금지). 신규 인용 금지 **LVR-1…4**: (1) "VESSL이 KISTI보다 낮다/8·8 전부 낮다" (2) "Δ는 power cap 때문" (3) **"λ\*가 구별되지 않으므로 SLO 지표도 같다"**(a_r2 TTFT p95 1.81→2.84 s, 같은 offered rate가 0.983×↔1.002×ρ) (4) n=4 SD를 캠페인 설계에 사용. 기판 사실: cgroup CFS quota **11 CPU**(`nproc` 96 가시)·SW power cap(`0x4`) 노출 A 27.2%/B 49.4%(원인 귀속 불가, shape 간 클럭↔Δ 순서 역전). **게이트 #6(λ\*\_VESSL 정규화 격자 미등록)**·~~λ0R-8(iii)(E2 sticky 대조 미실행)~~ → **정정(2026-10-04 2차, N4 판정서 §(e))**: 이 서술은 충분조건처럼 읽혔다 — **E2는 필요조건일 뿐 해소하지 않는다(E2C-5); 진짜 해소는 B4 λ\*(R2C-2 미충족, 처방 불가)**. **HE0·Claim 등급 전부 불변.** 상세 `VERDICT_result_lambda0_vessl_2026-10-04.md` §6–§7(실현 불가/가능 확정 실험 목록) |
| `handoff-report/vessl_operating_model_2026-10-02.md` §9–§11, `workspace/engine-port/results/{vessl_substrate_probe_2026-10-04/, b5_smoke/}` | ★★**(2026-10-04, doc-steward 등재) VESSL 실행 기반 완성(B0–B5 전부 PASS) — 배관 사실, 기판 동등성 판정 아님.** §9 CPU workspace bring-up(엔진 설치 확인, CPU 회귀 **655/22/9/16** — VESSL 새 로컬 기준선, 로컬 Docker 재현과 실패 목록 완전 일치) → §10 A100 B0·B3·B4(공개 이미지에 `libnuma1` 누락으로 `import sgl_kernel` 1차 FAIL → 이미지 수정[`sglang-runtime@sha256:1e0d335b2e68571c6bc424bed69ad78b481e4f418fc9222a924b4aa302a6867d`] 후 PASS; 격자 (92,16)(84,24)(74,34)(64,44)(16,92) 요청=실현=서로소 격리; 입도 **실측**(B3-gran) 최소 4 SM·2 SM 단위[cc8 코드 상수 min4/multiple2와 일치]; cudagraph ON 유지, 스로틀 0) → §11 B5(첫 Job 파이프라인 전체 PASS, 10분 28초, 비용 하한 $0.23; 결함 4건 수정[`launch.sh` 비0 종료·`fetch.sh` slug/staging 경로·`job_entry.sh` GpuIdle 비트 오분류] + ★정정: VESSL Job tag는 밑줄 비허용[소문자·숫자·하이픈만]). 기판 사실: driver 580.105.08, A100 cc8.0 108 SM, cgroup CFS quota 11 CPU. **캠페인 제출 전제(B0–B5) 충족 — 기판 동등성·사전등록·규칙층 감사는 별도, 사용자 결정 사항.** [[vessl-operating-model]] |
| `workspace/engine-port/results/e1_cap_vessl/{PREREG_E1_CAP_VESSL_2026-10-04.md, VERDICT_e1_cap_vessl_rules_rev1_2026-10-04.md}` | ★★**(2026-10-04, doc-steward 등재) E-1 cap 대조(48 vs 192) VESSL 사전등록 rev1 — 규칙층 `GO-with-caveats`(死因 0, caveat E1C-1…9), 미실행.** ★**E1C-1(스코프, 최우선)**: "실행 승인이지 '후보 (7)을 닫았다'가 아니다 — **어느 라벨이 나와도 KISTI HE0의 후보 (7) 판정은 바뀌지 않는다**." E1C-4(TTFT 한정): 모든 라벨은 HI TTFT p50 부호에 관한 것뿐, goodput·ITL·HE0 순위·실무 권고로 확장 금지. E1C-2/3(허용 문구 정정): `NOT_CAP_BOUND`/`CAP_ATTENUATED`는 부호 수준 문장까지만(코드 상수 출처 허위 — 교훈80 계열). E1C-6: TTFT p50은 정지에 비민감한 지표가 아님(KISTI 859006 포함 시 Δ48 0.157→0.231). E1C-9(절차 동결, 최우선 미결): **블록 수(6 또는 4)·D arm 포함 여부·`BOOT_S`/`RUN_NEED_S` 追記를 블록 1 제출 전에 코드 상수로 고정해야 한다**(사용자 결정 대기) — 블록 1 결과를 보고 설계를 바꾸면 등록 위반. 예산 3.05 GPU-h/Job(6블록 ≈18.3 GPU-h, 천장 33.33). 엔진 변경 `PDMUX_PHASE_EVENTS`(기본 OFF, 관측 전용) 배선 — 이후 λ0 Job은 엔진 트리 drift 시 `ABORT_ENGINE_TREE_DRIFT`(재실행은 커밋 `1d47d3e`에서). **미실행 — GPU 지출 0, 라벨 0건.** |
| `reports/amd_design_discussion_2026-10-11.md` + `reports/audit/2026-10-11_amd_design/AUDIT_amd_design_memo_rev1_2026-10-11.md` + `workspace/engine-port/results/amd_track/` | ★**(2026-10-11, doc-steward 등재) AMD(Attention–Mamba Disaggregation) 병행 트랙 **제안** 설계 논의(rev2) — 측정 0·GPU 0·새 성능 판정 0·Claim 등급 불변.** SQD(arXiv 2609.13134)가 선행; 1차 계산은 뒤집힘 조건 지도(상한·예측 아님); 감사 `MIXED` 死因 4 전부 rev2 반영, rev1 주장 철회. per-type decode 백분율 인용 금지. 다음 gate = V0 기판 프로브(사용자 결정 대기). 금지 서술 = 메모 §8. 항목290–291, `PROJECT_STATUS.md` (a⁗) |
| `../../workspace/engine-port/results/n2_static_grid/VERDICT_result_n2_ea_7e09cc3_2026-10-13.md` (+ `RESULT_n2_ea_7e09cc3_2026-10-13.md`) | ★N2(3-a) Job-EA(E-α 동거 측정) 결과 감사 판정서(claims-auditor, 2026-10-13) — 허용 문안 §6·금지 32–42 §7·N2C-102…108 §8·후속 §10; result-analyst 재집계는 머리 배너로 R-1…R-6 정정(본문 보존). 성분 측정이며 정책 판정 아님. §1 행 38 |

`deprecated_reports/`(2026-07-24부터 [`../deprecated/reports/quarantine_engine_port/`](../deprecated/reports/quarantine_engine_port)) = 초기 triage·포팅·모델별 평가·구 핸드오프·구 리포트. **이력 보존용, 현재 결론과 충돌 가능.**

★`../deprecated_v2/README.md`(2026-08-28 신설, 비준 완료 2026-08-28 2차) = **`deprecated/`와 다르다** — 여기 모인 수치(Diff A/B 지수·교차점·`R_policy`·C2 국소 탄력도)는 **자기 스코프(triton+Zamba2) 안에서 여전히 참**이고 철회되지 않았다. 달라진 것은 그 스코프가 이제 이 프로젝트의 신규 실험 계열(TC1의 Nemotron-H 계열) 밖에 있다는 사실뿐이다 — **철회가 아니라 스코프 명시**(§1-3 행의 백엔드 스코프 배너 참조). **정본이 아니다.**

---

## 5. 열린 항목

1. ~~**변화-trace 기반 재검증**~~ → ✅ **완료 (2026-07-17, jobs 856889–856975)**. n≥4 캠페인으로 **HE0 견고 확정**(§1-7, 5.4σ) + **게이트 정체 규명**(§1-10/11).
2. ~~**게이트 정교화 필요?**~~ → ✅ **성격이 바뀜**: 게이트는 지능적 제어가 아니라 **auto-tuner**(§1-10). 살릴 값어치가 있다면 **ratchet의 조기 정지 수정**(정지 규칙이 d34에서 멈춰 d44를 놓침) — 단 그래봐야 천장은 "best-static 매칭"이라 payoff는 *튜닝 자동화*뿐.
3. ~~**컨트롤러 CPU 오버헤드**~~ → ✅ **직접 계측으로 死 (2026-07-17, jobs 857111/2)** = §1-12.
4. ~~**시스템 노이즈의 정체**~~ → ✅ **종결 (2026-07-17)** = **노이즈가 아니라 메트릭 절벽**. 상세 [bench_noise_root_cause.md](bench_noise_root_cause.md).
   워크로드는 4런 전부 **동일**(fingerprint 일치)이고, 하부 섭동은 **throughput 3%·ITL 8%뿐**. 증폭기는 **r8이 하필 TTFT≈SLO(3s) 경계에 앉은 것** — 과부하 큐의 TTFT 평탄역이 3% 결손에 1.5s→3.7s로 이동해 **임계선을 넘음 → goodput 반토막**. rate로 재현: **3=견고(200/200×3) / 8=불안정(400,400,357,206) / 12=견고(142,141,142)** ⇒ 불안정한 건 **경계 regime뿐**. ★**GPU 클럭 throttling 가설 철회**(3.5×가 아니라 3%만 설명하면 됨). ★**자원 격리 불필요했음**. **stationary 부활 조건**: 용량(d24≈6.3/s) 아래 rate에서 측정하거나, 임계 지시함수 대신 TTFT 분포/용량 지표 사용(현 goodput은 과부하서 런 길이 의존 = ill-posed).
5. ~~(낮음) 얽힘-aware 행동모델의 정밀화~~ → **천장이 "static 매칭"으로 확정**(관대·tight 양쪽, §1-7·§1-17). 동적 upside는 **모든 SLO 엄격도에서 닫힘**. payoff 없음. ★★**스코프 부착(doc-steward, 2026-08-16)**: "천장"·"payoff 없음"은 §1-7·§1-17이 측정한 **달성된**(observed) 정책 계열(single-worker·SM-split·reactive) 한정이다 — **달성 가능한 천장**(HE0가 함의하지 않는 다른 명제)까지 "확정"으로 읽지 말 것(아래 §8(a)(b)가 그 통로를 여전히 열어둔다). §3 항목57, `PRIZE_SIZE_ARGUMENT_2026-08-16.md` §3.
7. ✅**완료·종결 (2026-07-19)**: **tight-SLO 서브트랙.** (b) SLO 관행 조사(`serving_slo_survey.md`): 인터랙티브 주류(chat/voice/code, TTFT 100–400ms)가 tight regime. (a) **컨트롤러 재튜닝 직접 측정**([interactive_slo_retune_plan.md](interactive_slo_retune_plan.md) §9, jobs 860415–860514): chat(300/50)으로 컨트롤러 실제 재튜닝 → **§1-17 = HT0 확정**(d44 73.2%≫bind+GATE 44.3%, 10σ). ★**§1-16의 "tight 동적 우위"는 재스코어 아티팩트로 반증** — 재스코어는 컨트롤러 *행동*을 못 봤다(방법론 교훈: SLO를 목적함수로 바꾸는 실험은 반드시 컨트롤러를 그 SLO로 재튜닝해 직접 측정). code(100ms)는 HT-neg(무경쟁 66%, 물리 불가). ⇒ **single-worker·SM-split·reactive 동적 제어(SLO-aware/binding-first/feasibility-gate)는 관대(3s, §1-7, n≥4)·tight(chat 300/50, §1-17, n=4) SLO 양쪽에서 best-static을 못 넘는다 — 이 범위는 확정, 반증 실패.**
   ★**정정(2026-07-24, claims-auditor 감사)**: 위 "⇒ 동적 제어 트랙 완전 종결"이라는 이전 표현은 **overclaim이라 철회**(취소선 아님, 이 정정으로 대체) — [`../PROJECT_STATUS.md`](../PROJECT_STATUS.md)는 "완전 종결"을 말하지 않으며 Claim D(true dual-worker coupling 감소)·Claim E(Hybrid-informed policy)를 **미검증**으로 명시적으로 열어둔다. §1-20(oracle 분해)도 canon 스스로 disaggregation ceiling +16%가 decoupled substrate엔 열려 있다고 정량화해 "완전 종결"과 정합하지 않았다. **종결된 것은 위 좁은 범위(single-worker·SM-split·reactive)뿐**이며, 미결 항목은 §5-8 참조.
6. ★**long-context 실 trace로의 전환** (사용자 발의 2026-07-17) — **계획 단계**. 근거: **모든 서빙 반증이 short-context**(ShareGPT 98%가 L<2k)이고 창립 동기의 Diff A는 **L≈3k에서 교차해 열린다** ⇒ 결론의 **유효 경계**가 컨텍스트 축에서 미확인. 단 **layer-aware 부활 경로 아님**(Diff B는 long-L서 ≈1.0으로 닫힘). 실제 stake = **최적 static 위치 · 얽힘 병목의 KV 재편 · HE0 반전(혼합 trace에서만 가능)**. 블로커: **Zamba2-2.7B ctx 4096**(모델 교체 필수 → 전 baseline 재측정) · **goodput SLO가 long prefill서 붕괴**(전 정책 0). 상세·단계 게이트 [longcontext_trace_plan.md](longcontext_trace_plan.md).
   ★★**Stage 0(L−2) 게이트 실행 — non-binding, 2026-07-26 (★★★2026-07-28
   철회, C1 CONFIRMED)**(§1-21, [`stage0_verdict_2026-07-26.md`](stage0_verdict_2026-07-26.md)):
   2026-07-26엔 이 항목이 전제하는 "decode floor가 ctx로 상승해 운영점서
   binding해진다"가 **ctx≤16k에서는 반증**됐다고 봤으나(D16≡D108(1.00±0.01)),
   근거였던 D108 앵커가 실은 decode 16 SM이었음이 claims-auditor 감사(C1
   CONFIRMED, §1-21)로 확인돼 이 판정을 **철회**한다. **L−2 게이트는 사실상
   아무것도 측정하지 않았다** — 따라서 `longcontext_trace_plan.md` §6의 게이트
   규칙이 예정한 "L−1 이상은 진행 근거 없어 멈춘다"는 **"게이트 실패"가 아니라
   "게이트 미실행"**으로 정정한다(재개 권고 아님, 판정 부재라는 뜻). 이 항목
   (long-context 실 trace 전환)은 **판정 이전 상태로 되돌아가 여전히 열려
   있다** — 남은 미측정은 ctx≤16k을 포함한 전 구간(L−2 재시도부터).
   ★**2026-08-28 갱신(doc-steward)**: 위 **"Zamba2-2.7B ctx 4096" 블로커가
   TC1 트랙에서 실제로 마주쳤다** — Nemotron-Nano-9B-v2-Base(ctx 131072)로
   전환해 배관 확인(부팅 스모크 jobs 896760/764/767, 긴 프롬프트서 컨트롤러
   이동 2회). 단 이 전환은 **이 항목(long-context 실 trace)의 재개가
   아니다** — TC1은 model-attribution 대조 트랙이지 Diff A/B 재측정 트랙이
   아니며, 전환 과정에서 **백엔드 강제 교락**(Nemotron-H+`triton` 부팅
   거부·Zamba2+`flashinfer` 스케줄러 사망)이 새로 드러났다(§1-3 백엔드
   스코프 배너, §3 항목103). Diff A/B를 Nemotron-Nano-9B-v2에서 재측정하려면
   **별도 신규 게이트**가 필요하다(이 항목은 여전히 계획 단계로 유지).

   ★★**2026-09-08 갱신(2차 세션, 같은 날 연속, doc-steward, `longctx_conflict`
   트랙) — L−2는 여전히 "게이트 미실행"이다.** 사용자 발의로 재개를
   두 판본(rev1·rev2) 설계했으나 규칙층 적대 감사 **2회 전부
   `NO-GO`**(rev1 死因8·차단11 / rev2 死因9·차단12, 트랙 계열 누적
   **12연속**). ★**Stage 0 잔류를 정본 함수(`e1_pin_check::
   compute_decode_realized`, 재구현 아님)로 GPU 0 재실행**: 스윕
   27셀 realized **0.6986–0.9994**(≥0.95 20/27) ⇒ **파티션은
   발화했다**(rev1의 "decode-only라 거의 실현 안 된다" 예측을
   철회시킴) · D108 9셀 realized **≤0.0437**, 히스토그램 **16 SM
   94–100%** ⇒ `D16≡D108`의 원인은 "둘 다 108"이 아니라 **"둘
   다 16"**(§1-21/C1과 **같은 방향**, 정본 함수로 재확인).
   ★★**신규 confound `C-R`을 같은 세션이 스스로 강등**: rev2가
   등록한 "잔류 결손이 처치(ctx)·대조(arm) 축에 정렬된 기전"의
   지배 성분은 실은 `compute_decode_realized`의 **구간 부과
   아티팩트**(§3 항목120) — 순간 상태 64개에 표본 간격 0.406 s씩
   부과돼 25.70 s가 됐을 뿐, 실제 SM 할당 문제가 아니었다. bin0
   발생률의 arm 차이(T@16k 29.8% vs H@16k 0%)는 실재하나 **원인
   미확정**이고, "T가 장문에서 decode를 더 자주 비운다"는 설명은
   **반증**됐다(decode 빈→참 전이 T4·H3·M3로 동일). ★**감사
   2F9(신규 등재)**: **decode-only + prefill 유휴 + sticky는
   PD-mux 운영점이 아니다** — 멀티플렉싱할 prefill이 없는 성분
   측정이며, 거기서 "HE0가 ctx-무관으로 강화"를 도출하는 것은
   제1원칙(정책 주장은 반드시 서빙 실증) 위반이다. 정본이 이미
   같은 형태를 막아 뒀다(`[[scale-8b-sm-sensitivity]]`: "레버
   존재만, 정책 이득 아님, HE0 안 되살림"). **방향 판정**: (ㄴ)
   **L1 직행(ITT)** 채택 — 질문은 이 항목이 stake #1로 명시한
   "최적 static 위치가 움직이는가"; ITT는 노출을 목표 설정값으로,
   `realized`는 병기 공변량(게이트 아님)으로 둬 실현 게이트
   (`bin0`·표본화율·`0.90 vs 0.95`)가 판정 경로에서 사라진다 —
   이 트랙을 12연속 죽인 자리는 **per-protocol 조건화**였다(비순응
   [realized≠target]의 원인이 처치 자신이라는 **collider**).
   ⚠️**ITT 재프레이밍은 감사받지 않았다** — 특히 *"HE0가 ITT다"*는
   메인 세션의 독해이고 정본 자기 규정이 아니며, ITT는 정책
   진술을 되살리되 **기전 진술(Gate 2, "PD 분리 자체" 귀속)은
   되살리지 않는다.** (ㄱ) 축소 L−2는 보류 — 기각 사유는 비용이
   아니라 **감사 2F9**(질문 자체가 성분 측정으로 답이 안 됨),
   "(ㄱ)은 비용 때문에 기각됐다"던 이전 진술은 **철회**(실측
   부하 기준 10–40 GPU-h, 이전 "100+ GPU-hr" 추정은 등록 부하
   파라미터가 4배 부풀린 것). **이 항목은 여전히 "판정 이전
   상태"**(계획 단계) — 다음 산출물은 `PREREG_L1_*`(단
   `prefill_floor` 실측 설계·도착 과정 등록이 선행돼야 Primary
   지표가 정의된다). 상세 `workspace/engine-port/results/
   longctx_conflict/{PREREG_L2_2026-09-08.md,
   PREREG_L2_REV2_2026-09-08.md, RESULT_RESIDENCY_2026-09-08.md,
   FINDING_BIN0_2026-09-08.md, DIRECTION_2026-09-08.md,
   audit_l2_rules_2026-09-08/VERDICT.md,
   audit_l2_rules_2nd_2026-09-08/VERDICT.md}`.

   ★★**2026-09-09 갱신(doc-steward, `longctx_conflict` 트랙) —
   L1도 대안(RATIO)도 규칙층에서 `NO-GO`, 그러나 다음 방향이
   좁혀졌다.** 위 (ㄴ) L1 직행(ITT)을 `PREREG_L1_2026-09-08.md`
   rev3로 밀었으나 규칙층 감사 `NO-GO`(`audit_l1_rules_2026-09-08/
   VERDICT.md`, 死因4·차단11, 트랙 계열 누적 13연속) — 단일 판정
   답: 판정 면 `S_norm`이 TTFT 결합항만 정규화하고 ITL 결합항은
   절대값으로 남겨, 도착률 규칙 `rate(L)=ρ/floor_ref(L)`이
   decode 동시성·요청당 monolithic-prefill 스톨 횟수를 ctx와
   **≈15× 공선**으로 묶는다(死因 3F1) — `ARGMAX_MOVES`가 split
   인과 효과와 부하 체제 이동을 구분 못 함. 대안으로 요청당
   prefill:decode 일 비(`ctx/out`)를 처치 수정자로 삼는
   `PREREG_RATIO_2026-09-08.md`(rev4)를 설계했으나 이 역시
   `NO-GO`(`audit_ratio_rules_2026-09-08/VERDICT.md`, 死因3·
   차단12, 트랙 계열 누적 **14연속**) — 자유 표면이 **처치가
   실제로 걸려 있는 시간 비율 `f`**로 옮겨 앉았다(死因 R1): 1차
   대조의 앵커 셀(A)에서 `f_A≈0.004`가 등록 문턱 `f>0.20`을
   **51배 차이로 자기 기각**하고, iso-C 대조가 동시에 **100×
   anti-iso-`f`**다. ★이 regime(prefill 유휴+decode 무분할)은
   위에서 이미 등재한 감사 **2F9**와 같은 자리인데, rev4는
   2F9를 승계도 철회도 하지 않았다(게이트 #88 재발, 대응
   `PROJECT_STATUS.md` "방법론 게이트" #103).

   ★★**이 트랙 최초 GPU 지출 — 계측 프로브 5건, 0.818 GPU-h**
   (`PREREG_PROBES_2026-09-08.md`, 사용자 지적 *"추정으로
   재현성 부족을 이유로 실행 안 하는 것처럼 보인다"*에서 착수):
   P3 `BOOT_SANITY`(job 905701, 균질화 config 3 arm 전부 부팅) ·
   P1 `SPLIT_FIRES`(job 905707, d44/d92 f_time 0.9921/0.9982,
   `split∧pab=0` 0건 ⇒ Nemotron+flashinfer·동시성>1에서 처치
   발화 확인) · P3-C `DIVISION_COST`(job 905710, Δ`max_total_
   num_tokens` 0.051% ⇒ `HOMOG_FREE`) · P2 `FLOOR`(job 905712,
   `floor_ref` 0.1237/0.4638/0.9104/1.8216s·`itl_solo` 12.94–
   13.11ms) · P4 `SKEW`(job 905713, 예측1 지지/예측2 **VOID**
   [등록 문턱 3×가 기준 0.9722에서 최대 가능 1.029×로 산술적
   도달 불가 — `ADJUDICATION_P4_2026-09-09.md`]/예측3 지지
   [sticky ON `pab==0` 68배]). ★**설계를 무너뜨린 실측**:
   `itl_solo` 실측 **13.0ms**(설계 가정 40ms의 1/3) ⇒ `RATIO`
   `C` 상한 **0.703→0.229**(死因 R3 3배 악화).

   ★★**정본 정정**: M4R rev2 F1′(위 §4 registry m4r_confinement
   행, §1-25 追記 인접)와 `CLAIM_EVIDENCE_MATRIX.md:264`가 함께
   인용하는 *"`decode_sms==D ⟺ prefill_active_batch_size>0` …
   G16 28파일 39,849구간 전수(반례 0)"*는 **한 방향만 참**이다
   (`audit_dutycycle_2026-09-08/VERDICT.md` 死因 R3, 같은 28파일
   전수 재집계: `split∧pab>0` 2,951 · `split∧pab==0` **1,643**
   [split의 35.8%] · `nonsplit∧pab>0` 0 — ⟸ 방향은 반례 0 그대로,
   **⟹ 방향은 1,643건 반례**). ⚠️반증되는 것은 **스냅샷 기록
   시점의 동치**(이벤트 루프 record-skew: `split_prefill_batch
   = None` 직후 같은 iteration의 마지막 `_dual_worker_sync`가
   발화)이지 코드 분기 술어 자체(결정 시점 진리값)가 아니다 —
   **M4R F1/F1′의 estimand-미식별 `NO-GO` 판정은 뒤집히지
   않는다.**

   **다음 방향(합의, 미등록·미감사)**: `R≈0.3–0.45`(prefill·
   decode 둘 다 바쁜 영역)에서 knee 이상 부하로 **1요인**(ctx·
   out 고정, 경계 횡단 회피) static split 스윕. 근거: P1이
   ctx8192 근처에서 층위 1·5 해소를 실측 확인(f≈0.99, arm 간
   편차 1.006×, g16의 2.66×와 대조). `n≥6`(`RESULT_RULEPOWER_
   2026-09-08.md` 부록 A, n=6 검정력 0.868·n=4는 0.124). rate는
   knee 이상 — 자체 용량 선측정 필요(A트랙 1.6–2.0 req/s·B트랙
   0.32–0.47 req/s, ⚠️n=1).

   ⚠️**미감사 가설(정본 아님, 판정처럼 쓰지 말 것)**: *"§1-20의
   +2% coupled ceiling 자체가 층위 1 아티팩트일 수 있다"* —
   claims-auditor 미회부, 미결/후속 항목으로만 등재.

   신규 방법론 게이트 3건(§3 항목121–123, `PROJECT_STATUS.md`
   "방법론 게이트" #101–103): (i) 비율 문턱은 그 양의 천장/바닥을
   먼저 계산하라 (ii) 두 편향이 반대 방향으로 표류하면 그 곱이
   이론 예측과 일치할 수 있다 (iii) 정본이 이미 바뀌었는데 새
   설계가 그 정본을 안 읽는 실패. ★기존 불변 배너 전부 승계
   (HE0·정책 순위·gate #13/#16 "닫았다" 금지·switch-cost "닫았다"
   금지·C2 인용정지 (a)(b)·§1-24·job 893663 일반화 금지). 상세
   `workspace/engine-port/results/longctx_conflict/{PREREG_L1_
   2026-09-08.md, PREREG_RATIO_2026-09-08.md, audit_l1_rules_
   2026-09-08/VERDICT.md, audit_ratio_rules_2026-09-08/VERDICT.md,
   audit_dutycycle_2026-09-08/VERDICT.md,
   RESULT_DUTYCYCLE_G16_2026-09-08.md, FINDING_DUTYCYCLE_
   2026-09-08.md, QUESTION_COMPARISON_2026-09-08.md, PREREG_
   PROBES_2026-09-08.md, probes/RESULT_PROBES_2026-09-08.md,
   probes/ADJUDICATION_P4_2026-09-09.md, RESULT_RULEPOWER_
   2026-09-08.md}`, `handoff-report/session_handoff_2026-09-09.md`.

   ★★**2026-09-09 갱신(2차 세션, 같은 날 연속, doc-steward,
   `longctx_conflict` 트랙) — 위 "다음 방향" 1요인 static split
   스윕을 3판본 밀었으나 전부 규칙층 `NO-GO`, 그리고 stake #1은
   이 기판의 공통-`W` 설계로는 답할 수 없다는 구조 판정이
   등재됐다.** 선행 GPU 계측: **프로브 C `CAPACITY`**(job 905835,
   1.11 GPU-h, 12/12셀, `UNRESOLVED` 0) — R1 `KNEE_BRACKETED`
   3 arm 전부 통과, **R2 `P_C1`(out=96 max `L_decode`<3.0)
   `REFUTED`**(max=**3.974**, `d16_r2_o96`) ⇒ *"`R`이 decode
   인구 천장을 정한다"*(`RESULT_CAPACITY_PRECOMP_2026-09-09.md`
   §3·§4.1·§4.2)는 **같은 날 자기 철회**됐다. R4 `MODEL_HOLDS`는
   통과했으나 대수적 항등식(`obs/pred ≡ (out−1)/out ×
   itl_mean/itl_p50`)으로 판명 — 모형 검증 아님. R5 실측
   `μ_p(D16)=0.9331 req/s`(외삽 오차 0.7%). ★**후보 교락(미감사)**:
   각 arm을 자기 포화점에서 재도 decode SM을 **덜** 받은 arm의
   `L_decode`가 **더 크다**(14.9×/23.7×) — decode SM↓ ⇒ 남는
   예산이 prefill로 가 `μ_p`↑(수요↑) 동시에 ITL↑(체류시간↑,
   공급↓)가 같은 방향으로 겹친다.

   **`PREREG_SWEEP`(rev1) `NO-GO`**(`audit_sweep_rules_2026-09-09/
   VERDICT.md`, 死因5[W1–W5]·차단13, 트랙 계열 누적 **15연속**):
   `(R,W)×D` 2요인·SLO goodput(`T_slo=9.1s`·`I_slo=60ms`). 死因
   W1(`ARGMAX_MOVES`가 이미 측정된 ITL95 표의 함수, 게이트 #9
   15번째 재발)·W2(절벽 회피=답 선택, 실제 채점 셀에서 자기
   기준 위반)·W3(등록 `n=6`이 부팅 아니라 시드)·W4(死因3F1이
   축 이름만 `ctx→out`)·W5(규칙 4개 중 3개 항등식·자동통과).
   ★부록A(메인 세션 독립 재검증): 감사 헤드라인 2건(95.93%·
   `[47.0,86.9)`) **미재현**(82.10%·다른 구간, **인용 금지**)
   이나 등록 운영점 1·2위 goodput 차 0.5%p 확인으로 `NO-GO`
   **강화**(TTFT는 goodput 크기엔 절벽 아니나 `argmax`엔 칼날).

   **`PREREG_SWEEP_REV2`+`PREREG_P5_ITL_LOCATE` `NO-GO`**
   (`audit_sweep_rev2_2026-09-09/VERDICT.md`, 死因6[X1–X6]·
   차단16, 누적 **16연속**): 단일 문턱 대신 격자 사각형
   `[1,70]s×[10,100]ms` 지도로 대체했으나 X1(`T1 REDUCIBLE`이
   §0 두 단조성 전제의 연역, 공통 `W` 반사실 `A=0.966–0.996`)·
   X2(격자 4모서리가 새 문턱, `A` 0.359↔0.846)·X3(de-alias
   불성립, `T4`가 후처치 변수 위의 게이트라 ITT 뒷문 위반)·
   X6(`N` 제약의 RNG 모형 불일치 근거가 **존재하지 않음**,
   `randint(L,L+1)` MT19937 상태 미소비 확인 ⇒ **`N` 제약
   철회**). ★계측 자산 확정: `span_hat`(도착 스팬 복원, 12셀
   평균 |오차| 0.0767%) — "도착 스팬 관측 불가" 진단 철회.

   **`PREREG_P6_ITL_ORDER` `NO-GO`**(`audit_p6_rules_2026-09-09/
   VERDICT.md`, 死因7[Y1–Y7]·차단13, 누적 **17연속**): 예측
   E1(`itl95_cell` arm 순서 두 `R`에서 동일)·E2(공통 `W`에서
   TTFT 확률지배)를 2×2로 실행 전 고정. Y1(E1·E2가 rev2 §0의
   전제 그 자체 — **메인 세션 독립 재현 E1 16/16 만장일치**)·
   Y2(E2 정의역 `𝒯`가 9판본 중 6판본 공집합, 무제한 `T` 위반
   0.000% ⇒ 실제 출력공간={`UNDEFINED`,`TRUE`(예정)})·Y3(`𝒯`
   자기정의가 처치 강도의 감소함수)·Y4(공통 `W` 처방이 이 arm
   집합의 `μ_p` 확산 4.99×에서 자기 제약과 양립 불가 — **처방자
   [rev2]도 함께 죽음**). ★부록C: 감사 헤드라인 2건 **전부
   재현**(인용 금지 없음, 단 §R5–R6 모형·검증·마진 병기 필수).

   ★★**stake #1 구조 판정(등재 — 스코프 선언, 반증 아님)**:
   *"최적 static split 위치가 워크로드 모양에 따라 움직이는가"*
   는 **이 기판의 공통-`W` 설계로는 답할 수 없다** —
   `prefill SM+decode SM=108`이 엔진 강제라 `μ_p(D)`와
   `itl(·,D)`를 분리 불가하고, 두 단조성(`μ_p`↑ prefill SM,
   ITL↓ decode SM)이 **상쇄가 아니라 보강**하므로 순서 역전이
   구조적으로 도달 불가하다(교훈 항목88: 엔진이 강제하는
   상호배타 지원영역은 설계로 못 넘는 교락). 독립 근거 2건:
   `audit_p6_rules` Y1-(f)·venue-strategist 재평가("조건부
   결정적"). ⚠️**"장문에서 최적점이 안 움직인다"로 쓰면 즉시
   게이트 위반** — "반증"이 아니라 "이 기판에서 구매 불가"로만
   서술할 것.

   ★★**선행연구 사실**: 저장소 내 `workspace/engine-port/
   external/muxwise/{sharegpt.yml, loogle.yml}`가 **같은
   하드웨어·엔진에서 워크로드별로 다른 SM 분할표를 이미
   출하**한다(메인 세션 직접 확인) — ShareGPT `sm_group_num:8`·
   `decode_bs=1`→decode **20 SM**, LooGLE `sm_group_num:5`·같은
   조건→decode **52 SM**. `decode_bs_threshold` 필드가 분할점이
   decode 배치에 따라 이동함을 자료구조로 인코딩 ⇒ stake #1의
   긍정 답은 최근접 선행이 **이미 전제·배포 중**이다.

   ★★**정정 追記(2026-09-10, 2차 세션, doc-steward)**: 위 "같은
   하드웨어"는 **틀렸다** — `sharegpt.yml`(6행)·`loogle.yml`(3행)
   전 행이 `prefill_sm+decode_sm=132`(H100/H200급 다이, **A100
   108-SM 아님**). 승계되는 것은 **구조적 사실뿐**(워크로드별로
   다른 분할표를 출하하고 `decode_bs_threshold`로 분할점 이동을
   인코딩한다는 것)이며, **SM 수치(20 vs 52)는 우리 108-SM 격자와
   비교·이식 금지**. 또한 이 표는 **2026-08-28**
   `reports/impl_vs_external_pdmux_2026-08-28.md` §2.5–2.6에
   이미 문서화돼 있었다(정본이 12일 늦게 흡수 — 게이트 #14/#18
   사례, §3 항목27 追記). 상세는 위 (D) 항목 追記와 동일.

   ★계측 자산 2건 승계: `L_decode_exact`(Little 적분형, 구간
   부과 아티팩트에 구조적 면역, 12셀 교차검증 최대 오차
   1.845e-06) · `span_hat`(위 참조). 정정 3건: ①
   `RESULT_CAPACITY_PRECOMP §3·§4.1·§4.2` 철회 ② `audit_sweep_
   rules` W5-b "0.5% 일치" 무효(계산-대-계산)이나 결론 생존 ③
   프로브 C `REPORT §5-B` "0.5% 이내"는 저부하 한정 우연이나
   `span_hat`으로 결론 강화. ★**사실 정정 2건**: 트랙 누적 GPU
   ≈**1.93 GPU-h**(프로브 C가 유일 실측 아님) · "17연속
   `NO-GO`"는 `longctx_conflict` 자체 판정서 **8건** +
   `cp_baseline`/D1 상속분 9건의 합(stake #1에 대한 17회 시도
   아님) — 서로 다른 두 질문이 같은 死因 서명(게이트#9류)으로
   죽었다는 점이 진단상 중요.

   신규 방법론 게이트 후보 11건, **전부 등재**(§3 항목124–134,
   `PROJECT_STATUS.md` "방법론 게이트" #104–114): (i) 항등식
   검사는 점수 함수가 아니라 결정 규칙 위에서 하라 (ii) 절벽
   회피 절차가 답 선택 절차와 동치일 수 있다 (iii) 검정력을
   승계할 때 `n`이 무엇의 개수인지 함께 승계하라 (iv) 문턱을
   없앴다면 그 자리에 무엇이 들어왔는지 세어라 — 격자로
   대체해도 자유도는 모서리 개수만큼 늘어난다 (v) 직전 감사의
   오류가 다음 판본의 등록 상수로 승격될 수 있다 (vi) ITT
   선언은 estimand 절에서 지켜지고 규칙 절에서 깨질 수 있다 —
   후처치 변수를 "강등 조건"으로 써도 조건화다 (vii) 검정력
   승계 시 "어느 결정 규칙의" 검정력인지도 승계하고 분산 프로브는
   같은 통계량을 재야 한다 (viii) 사전등록 예측은 실행 전에
   기존 원자료로 예보하라 — 만장일치·정의불능이면 산출이 아니다
   (ix) 정의역을 데이터로 정의하면 비어 있을 수 있다 (x) 직전
   판정서의 처방도 실현가능성을 검사하라 (xi) "창을 맞췄다"고
   할 때 어떤 창인지 문자로 고정하라. ★★**게이트 #115 신설**
   (§3 항목135): 이 등재 과정 자체가 발견한 결함 — `audit_sweep_
   rev2` 판정서의 "신규 방법론 게이트 후보 4건(#107–110)" 절이
   메인 세션의 판정서 전사 과정에서 누락돼 최초 점검 시 정의문이
   어느 커밋 문서에도 없었다(doc-steward의 인용-정의 상호참조
   대조로 발견, 원문에서 복원). 게이트 #14[★오인용 정정 2026-09-10:
   이 원문은 "게이트 #18"이라 썼으나 오인용이다 — 정본 번호는
   게이트#14/§3 항목27뿐이다. 상세 §3 항목27 追記]와 구분: #14는 존재하는
   진단의 전파 실패, #115는 최초 기록 단계의 데이터 손실.

   ⚠️미감사 가설·불변 배너는 위 §0 헤더와 동일. ★신규 인용
   금지 목록은 §0 헤더 참조. 상세 `workspace/engine-port/
   results/longctx_conflict/{PREREG_CAPACITY_2026-09-09.md,
   RESULT_CAPACITY_PRECOMP_2026-09-09.md, probes/c_905835/
   REPORT.md, PREREG_SWEEP_2026-09-09.md, audit_sweep_rules_
   2026-09-09/VERDICT.md, PREREG_SWEEP_REV2_2026-09-09.md,
   PREREG_P5_ITL_LOCATE_2026-09-09.md, audit_sweep_rev2_
   2026-09-09/VERDICT.md, PREREG_P6_ITL_ORDER_2026-09-09.md,
   audit_p6_rules_2026-09-09/VERDICT.md}`.

   ★★**2026-09-09~10 갱신(doc-steward, `longctx_conflict` 트랙,
   Step 1[job 905958]+P7[job 905994] 계측 반영) — 전부 순수
   계측. 새 성능 판정 0건·arm 순위 0건·정책 순위 변경 0건·HE0
   불변·stake #1 미답(구매 불가 종결 상태 그대로).** 근거 커밋
   `7cd2d3f`·`b3b8b91`.

   **Step 1**(job 905958, 0.244 GPU-h, `s1_armfix.sbatch`):
   `pdmux_homog6.yml`(6그룹/division 4행, `D=54` 추가)이 **`BOOT_
   OK` 4/4**, 배너 6행 예상과 정확히 일치, division 비용
   **0.0273%**(homog5 대비). `μ_p` 실측 d16 **0.9143**·d44
   **0.6666**·d54 **0.5772**(신규)·d92 **0.1885** req/s — 대조
   3 arm이 homog5 앵커 **±2% 안**(5→6 그룹 구조 변경 무해), d54가
   감사 외삽 0.566과 **2.0% 일치**. ⇒ 등록 규칙 `W := 0.85 ×
   min_D μ_p`가 `W=0.491`·`ρ=0.537/0.737/0.851`(전 arm
   `(0.5,1.0)`)·도착 창 183.3s 전 arm 동일을 산출 ⇒ **rev2가
   처방하고 P6에서 실현 불가였던 "공통 `W`"가 처음으로 성립,
   死因 Y4(항목129/게이트#113) 닫힘.** ★라벨러 정정: `S1_LABEL.
   json`의 `mu_p_spread=4.849×`는 **부팅한 4 arm 전부**에서
   계산돼 목표가 가리키는 양이 아니다(게이트#21 역방향 — 라벨러
   결함이지 실험 실패 아님) — 목표 ≤2.4×는 P7 등록 arm 집합
   **`{16,44,54}`**에 적용되며 **1.584× PASS**(`max/min`은 중간
   arm 추가로 줄지 않음, 사후 선택 아님 — `PREREG_P7 §2`가 이
   job **이전**에 등록).

   **P7 `ITL_SIGMA`**(job 905994, 2.606 GPU-h, 사전등록 예측
   0건·결정 규칙 0건 — 순수 계측): **12/12 부팅·main 36/36·sat
   12/12·단일 노드 gpu37·교차검증 최대 2.66e-06·실패 0건.**
   ★★핵심 산출 — **`σ_boot`는 `n_boot=4`(df=3)에서 분해되지
   않는다**: 3 arm×2 지표 **전부 분산성분 원값이 음수**라 0으로
   클립됐다 ⇒ **"`σ_boot=0`"은 점추정이 아니라 "미검출"**이며,
   인용해야 할 것은 F-검정 기반 **95% 상한**: `itl95` d16
   **3.2%**·d44 **2.6%**·d54 **2.7%**(부하 보정 후 2.9/2.7/
   3.0%), `μ_p`(n_boot=4) 0.8962/0.6632/0.5736·σ 95% 상한
   **6.1%/2.5%/2.4%** — Step 1의 `n_boot=1` 값을 **0.5–2.0%로
   재현**. ⚠️**`d44`/`d54`의 `L_decode` σ_boot 상한 "0.0%"는
   상한이 아니라 퇴화**(`F<F₀.₀₅`) — 인용 금지.

   ★★★**후속 설계를 바꾸는 발견 — `σ_seed`는 잡음이 아니라
   부하다**: 12 시드의 실현 도착 스팬 계수 **0.770–1.154** ⇒
   실현 도착률 **0.425–0.638 req/s**(명목 0.491, 폭 **1.50×**).
   실현 도착률로 회귀하면 `L_decode`가 **R²=0.95–0.99**로
   설명되고 잔차 `σ_seed`가 **15–26%→1.6–4.2%**로 붕괴. ⇒
   **검정력 계산에 `σ_seed`를 그대로 쓰면 안 되고 `span_hat`
   (또는 실현 도착률)을 bench별 공변량으로 넣어야 한다.** `F`가
   6개 중 2개에서 `F₀.₀₅` 아래인 것은 부팅 평균이 시드 3개로
   도착 변동을 상쇄하는 **설계 결과**(라운드 평균 스팬 계수 폭
   ±2.4%)이지 모형 위반 아님 — 위치·warmup 교락 배제(편차가
   위치가 아니라 그 시드의 스팬 계수를 따름). ★**`RESULT_
   RULEPOWER_2026-09-08.md §7`·부록A와 교차참조 필수**: 그
   문서의 검정력 표는 `SIG_BOOT`(부팅×split 랜덤효과, 실현
   페어드 SD 7.1–24.3%)를 입력으로 쓰며 "goodput 페어드 SD를
   다른 캠페인에서 수입하지 말 것"(게이트#32)을 이미 명시한다.
   **P7의 `σ_seed`/`σ_boot`는 그 `SIG_BOOT`와 다른 양·다른
   워크로드**이므로 수치 대입은 금지(같은 게이트#32)이나,
   **"원시 표본 산포를 검정력 입력으로 쓰기 전에 그것이 처치-
   상관 공변량(부하)으로 설명되는지 회귀로 먼저 확인하라"는
   방법론은 `RESULT_RULEPOWER`류의 모든 향후 검정력 재계산에
   직접 적용된다**(신규 게이트#117).

   ★계측 자산 갱신: `span_hat` 복원식이 **독립 표본 36건**(P7
   main bench)에서 평균 |오차| **0.207%** — `audit_sweep_rev2
   §R5`의 12셀 0.077%와 합쳐 **두 캠페인 48 표본에서 검증**.

   ★★신규 인용 금지 3건: ① P7의 TTFT 확률지배 위반 0(전 `T`,
   격자 409점)은 **관측 사실일 뿐** — arm 순위·정책 해석 인용
   금지(이미 등재된 `μ_p` 단조성의 귀결이며 P6가 `E2`로 등록
   하려다 "전제의 재확인"으로 `NO-GO` 받은 명제, 항목127/
   게이트#111). ② `d44`/`d54`의 `L_decode` σ_boot 상한 "0.0%"는
   상한이 아니라 퇴화(`F<F₀.₀₅`) — 인용 금지. ③ **"부팅 효과가
   없다" 주장 금지** — `n_boot=4`에서 미검출일 뿐이며, 정본의
   V-probe `d44` 6.13%·AF-1 4.35×를 **반증하지 않는다**(다른
   워크로드·ctx, 게이트#32는 양방향).

   다음 실험 gate: **stake #1은 여전히 구매 불가로 종결 상태
   유지**(변경 없음). 후계 질문 **Q-A**(고정 split의 regret
   프론티어)·**Q-B**(SM-split 액추에이터 자기상쇄 루프 이득)가
   이제 **검정력 계산 가능**해졌음을 등재(P7의 σ 95% 상한 +
   `span_hat` 공변량 사용). 실행 계획 없음 — 다음 세션 몫.

   실행 전 자기 수정 1건(기록): `PREREG_P7 §3.1` — 등록 동작점
   이 전 arm 비포화라 `μ_p`가 측정 불가능함을 **실행 전** 메인
   세션이 자기 발견 ⇒ 포화 bench를 추가(주 bench 36개 설계·
   순서·시드·`N` 불변, 판정 규칙이 없어 판정 영향 0). ★새 死因·
   함정이 아니라 사전등록 절차가 의도대로 작동한 사례이므로
   신규 게이트 번호는 매기지 않는다(doc-steward 판단).

   신규 방법론 게이트 2건(§3 항목136–137, `PROJECT_STATUS.md`
   "방법론 게이트" #116–117): #116(분산성분이 음수면 0 클립은
   점추정이 아니라 미검출 — 산출물은 F-검정 95% 상한이며
   `F<F₀.₀₅` 셀은 상한 자체가 퇴화한다) · #117(표본별 산포가
   잡음처럼 보여도 처치-상관 공변량[부하]일 수 있다 — 회귀로
   설명력 확인 후 검정력 입력에서 분리하라, `RESULT_RULEPOWER`
   계열 검정력 재계산에 직접 적용).

   ⚠️미감사 가설·불변 배너는 위 §0 헤더와 동일. GPU 지출 이번
   **2.850 GPU-h**(트랙 누적 ≈**4.78 GPU-h**). 상세
   `workspace/engine-port/results/longctx_conflict/{RESULT_S1_
   ARMFIX_2026-09-09.md, RESULT_P7_ITL_SIGMA_2026-09-10.md,
   PREREG_P7_ITL_SIGMA_2026-09-09.md, probes/p7_905994/
   P7_RESULT.json, probes/s1_905958/S1_LABEL.json}`.

   ★★追記(2026-09-10, rev62, doc-steward, `longctx_conflict/
   {PREREG_QA_REGRET_2026-09-10.md, PREREG_QA_REGRET_REV{3,4,5,
   6,7}_2026-09-10.md, audit_qa_rules_2026-09-10/VERDICT.md,
   audit_qa_rev{3,4,5,6}_2026-09-10/VERDICT.md, RESULT_QA_
   LADDER_LOO_2026-09-10.md}`) — 후계 질문 **Q-A**(고정 split의
   regret 프론티어, estimand = 쌍 페어드 차 행렬, `min`·argmin·
   포락선 산출 사전등록 문자로 금지)가 규칙층 감사 계보를 거쳐
   **이 트랙 최초의 `GO-with-caveats`**를 받고 캠페인 제출
   단계로 넘어갔다 — 전부 규칙층 감사·문서 등재이며 GPU
   지출 0.

   **계보**: rev2(대상 `PREREG_QA_REGRET_2026-09-10.md`,
   `audit_qa_rules_2026-09-10/VERDICT.md`) `NO-GO`(N2, 반전5건
   F1–F5 — 등록 실행상한 `λ≤0.95·s_min·μ_p`가 셀 실행 자격을
   난수[`span_factor(seed,N)`]의 함수로 만들어 부팅이 서로의
   반복이 아니게 됨, `n_boot`가 arm×rung 칸마다 2/2/1/0으로
   붕괴, 트랙 계열 누적 **18연속**) → rev3(`audit_qa_rev3/
   VERDICT.md`) `NO-GO`(반전3건 V1–V3 — 실행 격자는 고정했으나
   포락선의 **정의역**(관측 `X` 범위)이 측정량이라 여전히
   라운드 의존, 반전 크기가 rev2의 1.52ms에서 **25.52ms
   [16.8×]**로 확대) → rev4(`audit_qa_rev4/VERDICT.md`)
   `NO-GO`(반전3건 — `min`이 고르는 기준 arm 자체가 추정량의
   함수[동일 셀에서 `pooled_p95` argmin=d54 12/12 ↔ `median`
   argmin=**d16 10/12**, 점추정 확산 7.05–11.30×], 시드를
   rung에 동결한 수리가 자유도를 "제거"한 게 아니라 rung-
   앨리어스 편향으로 **전환**함[σ_seed/σ_boot **3.30×**,
   `F=1.276<F₀.₀₅(3,8)=4.066` 미검출], 모양 B의 arm 집합
   `𝒜(λ,B)`가 Stage A 1부팅 실측치의 함수[여유 6.4%=실측
   부팅 SD의 1.05–3.1σ]) → rev5(`audit_qa_rev5/VERDICT.md`)
   `NO-GO`(반전1건 W1[세 다리] — 모드-가중 진단량 `c_valley`의
   두 등록 구성요소[유도규칙 ↔ 강건성용 `{14,16,18}ms` 격자]가
   같은 셀에 **반대 라벨**을 줌: `d16_r1_o384`는 유도규칙
   not-pinned ↔ 격자 PINNED×3, `d92_r0_o96`는 **격자 안에서도**
   `u` 0.6171[not pinned]↔0.9868[PINNED]로 뒤집힘, 기전=d92의
   미처치·처치 모드 간격이 1.9ms로 격자 폭 4ms보다 좁음) →
   **rev6(`audit_qa_rev6/VERDICT.md`) `GO-with-caveats`
   (死因 0·반전 0/6표면)** — 감사가 밀어본 6개 자유 표면(동률
   tie-break·히스토그램 빈 폭·`gap` 순위 불변 검사·`gap<4ms`
   게이트·`u`의 정의역·`sign_agree` CI 집계 수준) 전부가 등록
   판정을 못 뒤집었다. ★단 W1이 죽은 경로는 rev6의 설명과
   다르다 — `gap<4ms` 게이트는 §1(a)의 모드-분리 제약과 같은
   상수 4ms를 공유해 **정의상 `gap≥4`가 항등식**(47셀 전수
   `gap` 최솟값 정확히 4.0, `<4` 0건)이라 **절대 발화할 수
   없다**. d92는 그 게이트가 아니라 **미등록 제3경로**(far
   bin 표본 0개 ⇒ `m_high` 부존재)로 배제되며, 결과 자체는
   안 바뀐다(반전 실패 ⇒ caveat로 계상). → rev7(제출 판본,
   판정서 §6 T1–T6 문면 수리 이행 + erratum 5건 정정, 측정
   계획 변경 0).

   ★★**"N연속 `NO-GO`" 장부는 rev6에서 끊긴다** — 그러나
   반드시 병기: **P7·Step 1처럼 사전등록 결정 규칙을 0개로
   만들어 감사를 우회한 것이 아니라, 결정 규칙 6개를 유지한
   채 반전 시험을 통과한 이 트랙 최초의 설계**다(rev6 판정서
   §0·꼬리말). 승계 장부상 연속 카운트는 rev2 18 → rev3 19 →
   rev4 20 → rev5 21로 이어졌으나, 각 판정서가 그 수를
   "독립 검증값 아님"(게이트#110)으로 자기 등재했다.

   ★★**캠페인 제출(결과 아직 없음)**: `probes/qa_regret.sbatch`
   (16 부팅[4 arm×4 라운드]), **jobs 906504–906507**(라운드당
   1개), 사용자 승인 예산 **≈10.1 GPU-h**(Stage A 폐지로
   10.4→10.1 — rev7 §9: `𝒜(λ,B):=𝒜(λ,A)` 확정 이후 그 산출이
   Stage B 포화 bench의 `n_boot=4`와 중복). main 192 bench +
   포화 20. **제출 상태 PENDING, 완료 0/4·결과 0건** — ⛔어떤
   결과·기대도 기록하지 않는다. 트랙 누적 GPU-h(**4.78**)에는
   아직 가산하지 않는다(완료 후 doc-steward 갱신).

   ★계측 자산 3건 승계: **`span_factor(seed,N)`**(첫 `N−1`개
   표준지수난수 평균, P7 12시드+프로브 C 9셀=21표본 평균|오차|
   0.21%·0.084%, `--random-range-ratio 1.0` 전용[0.9면 −17%])
   · **`X` 예보식**(`duration=max(span+ttft_last+decode_last,
   N/μ_p+decode_last)`, 48표본 평균|오차| 0.21–0.24%) ·
   **`RESULT_QA_LADDER_LOO_2026-09-10.md`**(형식상 PASS이나
   판정 **`VOID`**— lever 0.90–0.996·귀무 최근접-앵커가 12
   조합 중 4개서 보간보다 정확·정의역 밖, "사다리 밀도 충분"
   인용 금지).

   ★★★**정본 정정 3건(판정서가 직접 뒤집은 것)**: ① rev4
   §3-C *"d92 정의역[X∈0.07–0.19]서 전 arm이 미처치 모드
   ≈13.2ms로 수렴"*은 **미측정**이다 — `ITL_SOLO_S=0.013037`은
   P2 `FLOOR`가 **d44 단독** 부팅으로 잰 상수이고, 저장소에
   `X<0.42`의 d92 외 arm 표본이 **0건**이다. ⛔"d92 regret은
   원래 식별 불가였다"로 쓰면 게이트 위반. ② rev6 §2-(1)
   *"d92는 간격 1.9ms의 좁은 이봉"*은 **거짓**이다 — d92는
   **단봉**이고 1.96ms는 지지집합 전폭이며, "13.04↔15.0"은
   **서로 다른 셀**의 단봉이다. ③ **게이트#117(`σ_seed`는
   부하)은 페어드 `Δ` estimand에 전이되지 않는다** — 실현
   도착 스팬의 설명력이 `R²` **0.116/0.130**뿐(원자료
   `L_decode`의 0.95–0.99와 대조) — estimand마다 재검증하라는
   것이 교훈이다.

   ★결과 문서·정본이 문자 그대로 승계할 **필수 병기 3종**
   (인용 금지 55건[rev6 14건+rev2–rev5 41건]의 소재는 각
   VERDICT 경로): ① 미처치 바닥이 **arm-무관**(median-ITL
   최소값 13.016–13.079ms·최소 TTFT 0.883–0.903s 전 arm 동일,
   기전 §3 항목26=`multiplexing_mixin.py:952-953`의 `(0,108)`
   복귀) ② `|𝒜(λ)|`이 **처치 강도의 순감소 함수**(4-arm rung
   = 최저 두 부하, 1-arm[λ=0.70] = 최고 부하) ③ **저부하
   외삽 노출 18/19 셀**(94.7%). ★**stake #1 구조 판정 불변**
   — 이 캠페인은 어떤 판본을 사도 `Ê`·argmin·순위·포락선·
   "어느 arm이 최적" 산출을 사전등록 문자로 금지해 stake #1을
   열지 못한다.

   ★★신규 방법론 게이트 30건(§3 항목139–168, `PROJECT_
   STATUS.md` #119–#148 — 원 후보 35건[rev2 4·rev3 6·rev4
   8·rev5 9·rev6 8]을 중복 5쌍 병합): (i) 기준 원소가
   추정량의 함수(rev3+rev4) (ii) 명목 노브 위 계산은 측정축
   에서 무효(rev3+rev4) (iii) 재사용 상수의 출처 확인(rev3+
   rev4) (iv) 순환·상수공유 문턱은 항등식(rev2[rules]+rev6)
   (v) 직전 caveat가 다음 판본에서 누락(rev5+rev6, **2회
   관측 재발**). 최고 전이가치 3건: §3 항목139/#119(문턱을
   판정층에서 지우면 자유 표면은 아래층[표본 자격]으로도
   내려간다) · §3 항목150/#130(자유 표면을 "동결"한 것을
   "제거"라 쓰지 마라) · §3 항목163/#143(감사 처방의 자기
   검사가 과잉일 수 있다 — 값을 하나로 고정하면 그 표면은
   사라지므로 봉인이 불필요하다). 전문은 §3 항목139–168.

   새 성능 판정 0건·arm 순위 0건·정책 순위 변경 0건·HE0 불변.
   상세 `EXPERIMENT_ROADMAP.md` "longctx_conflict 트랙 로드맵"·
   `CLAIM_EVIDENCE_MATRIX.md` Q-A 관련 행.

   ★★**追記(2026-09-10, 5차 세션, doc-steward, GPU 0)** — 캠페인
   (jobs 906504–906507)이 PENDING/RUNNING인 동안 result-analyst가
   분석기(`probes/qa_analyze.py`)를 작성하다 **4추정량이 어느
   배열의 범함수인지 rev7까지 문면에 없었다**는 것을 발견했다
   (자기점검 `qa_analyze_selfcheck.json`) — 미등록 축 R(요청별
   `itl95`)에서는 유일한 등록 허가 `sign_agree=4`가 3쌍×3 N
   전부에서 발화, 등록 축 P(풀링 토큰 ITL)에서는 0회 발화(즉
   축 자체가 `N2`급 자유 표면이었다). **rev8**(`audit_qa_rev8_
   2026-09-10/VERDICT.md`) **`GO-with-caveats`(死因 0·반전
   0/10표면)** — A1이 `PRIMARY_AXIS := 풀링 토큰 ITL 배열`을
   등록해 봉인, **사후 선택 아님**(3+1갈래: rev7 §2·rev6
   §1(d) 연역·rev6 §3의 제출-전 예보 12값이 축 P였음·이해상충
   방향이 반대[허가를 죽이는 쪽을 골랐다]·시각순서). ⚠️단
   `Δ(d44,d54)`는 rev8 자신이 이중계상이라 인정한 `σ̂_req²/8`
   항 하나가 허가를 단독 결정. **rev9**가 처방 이행 —
   `σ̂_req` 페어드 재표집·`B=10000`/seed 1·모드 값 정렬·
   `UNTREATED_TOL=1.10×ITL_SOLO` 4상수 등록(현 구현 그대로)·
   1시드 rung 대칭 진단 병기(등록식 불변)·산출7 구현·rev8
   erratum 3건 정정("3.5–3.9배"는 반폭÷SE 단위 오류, 옳게는 SE
   기준 1.06–1.22×). ★★승계 인용 금지 총 **68건**(rev1–7
   55+rev8 13, 소재만 옮김). 신규 게이트 8건(#149–156, §3
   항목169–177) + 기존 #130 追記(ε 중복) + 도구-버전관리
   게이트 #157(`.claude/agents/claims-auditor.md`가 별도
   git-비관리 워크스페이스에 있어 오늘 커밋 `d869751`·
   `e2c2ba1`에 못 들어감). 캠페인 결과·기대 여전히 0건(트랙
   누적 4.78 GPU-h 불변). 새 성능 판정 0건·arm 순위 0건·정책
   순위 변경 0건·HE0 불변. 상세 `workspace/engine-port/results/
   longctx_conflict/{PREREG_QA_REGRET_REV8_2026-09-10.md,
   PREREG_QA_REGRET_REV9_2026-09-10.md, audit_qa_rev8_
   2026-09-10/VERDICT.md}`.

   ★★**追記(2026-09-11, doc-steward, GPU 0[문서 등재분]) — 캠페인
   완주 + 독립 결과 감사.** 캠페인(jobs 906504–906507)이 **4/4
   `COMPLETED 0:0`**로 완주했다(`RESULT_QA_REGRET_2026-09-11.md`):
   main 192/192·포화 20/20·부팅 16/16·`SELFCHECK_PASSED` 4/4·
   manifest 4라운드 동일·등록 정합 192=192·교차검증 최대
   5.847e-06·벽시계 38,308s=**10.641 GPU-h**(예산+2.3%), 운영점
   cudagraph-ON(192/192). claims-auditor가 read-only 결과 감사
   (`audit_qa_result_2026-09-11/VERDICT.md`)로 `qa_analyze.py`를
   쓰지 않고 raw에서 등록 정의를 독립 재구현 — Δ행렬·CI·
   `sign_agree`·분산성분·모드·포화·makespan·span **전 항목 4자리
   일치**(불일치 0건), 해석 규율 준수 확인. 사실-보고 절 결함
   9건 중 **D1**(§15 #1 8칸 수열 오기, §6.3과 자기모순)·**D2**
   (§13.2 `1.958×`·"변동≤1.6%" 어느 독법에서도 재현 안 됨)·
   **D3**(§15 #5가 `gap≥4ms` 항등식을 "작동하는 참인 주장"으로
   서술, 게이트#9 18번째 재발)은 등재 전 정정 필수, **D9**(산출
   8 라벨 과잉)는 강등 필수였고 전부 원자료 문서에 이미 반영·
   커밋됐다(`bc0033c`). **정본 등재 = 조건부 가(可, "계측 기록"
   으로만)**, 조건 전부 충족.

   등재는 판정서 §9-1(정본 가능 10건)·§9-2(인용 금지 N-1…N-12,
   문자 승계, 총 80건[rev1–8 68 + 12])·§9-3(기존 기재 변경
   3건)을 그대로 따른다(전문은 위 헤더 블록에 실려 있다). 핵심
   재확인: 등록 허가 `sign_agree=4`는 **72칸 어디에서도 발화하지
   않았고**(무순서 최대 3, 단 2칸·대칭 진단서 2로 하락), 지배
   원인은 이중계상이 아니라 **네 추정량의 실제 부호 불일치**
   (무순서 36칸 중 17칸, σ_req 빼면 22칸)이며 ⛔"효과 없음"으로
   쓰는 것은 금지다. `σ_boot`는 `n_boot=4`에서 여전히 미검출
   (양수5·미검출59·퇴화43). d92 `μ_p`는 0.1885(n=1)→**0.1834±
   0.0002**(n=4)로 갱신되나 격자·`ρ`는 0.1885 그대로다. **N-4**
   (σ_req-free 결과로 rev8 판정서를 "틀렸다"고 쓰지 마라, 게이트
   #32 양방향)와 **N-5**(같은 `λ`의 arm은 처치 강도가
   미매칭 — `ρ(d92)/ρ(D)=4.754×` 항등식, `Δ` 행렬 어떤 칸도
   "split만 다른 비교" 아님)는 특히 문자 승계.

   ★★GPU 장부: 트랙 누적 **4.78 → 15.42 GPU-h**(이 트랙 최초의
   완주 캠페인). ★★신규 게이트 4건(#158–#161, §3 항목178–181)
   — #158(G-a, 절 폐기 시 그 절을 입력으로 쓰는 산출 목록 항목이
   고아로 남을 수 있다)·#159(G-b, 결과 문서 요약 표가 본문 절과
   다른 수를 실을 수 있다)·#160(G-c, 인용 금지 문자 승계 + 같은
   문서 다른 절의 재긍정, 게이트#9 18번째 재발)·#161(메인 세션
   발의: 요약 통계의 출처 표본이 전체가 아니라 부분일 수 있다).
   기존 #119–157과 대조해 중복 없음 확인. stake #1 구조 판정·
   HE0·정책 순위 전부 불변. 새 성능 판정 0건·arm 순위 0건·정책
   순위 변경 0건. 상세 `EXPERIMENT_ROADMAP.md` "longctx_conflict
   트랙 로드맵"·`CLAIM_EVIDENCE_MATRIX.md` Claim A 각주,
   `workspace/engine-port/results/longctx_conflict/{RESULT_QA_
   REGRET_2026-09-11.md, audit_qa_result_2026-09-11/VERDICT.md}`.

   ★★追記(2026-09-11(2), doc-steward, GPU 0 — 후계 질문 Q-B
   사전등록 규칙층+결과 감사 `GO-with-caveats` 등재) — Q-B(SM-
   split 액추에이터 자기상쇄 루프 이득)의 초안 사전등록
   `PREREG_QB_LOOPGAIN_2026-09-11.md`(751행)를 claims-auditor가
   심사했다: **死因 0·N1–N4 미발화·반전 0/23표면**(초안 14표면
   재검[JSON 재실행 바이트 동일]+감사 추가 9표면[지지 문턱 k∈
   {1..100}·b 분해능 5종·노출구간 끝±50ms·층 확장(e,b,토큰위치)]).

   **명칭 변경 Q-B → Q-B′**: 원 Q-B(프로브 C의 교락 14.953×/
   23.713×를 정식 검증하려던 질문, 공통 `W` 선결)가 가리킨
   수치는 **Little 항등식**(`X` 비×체류 비, 도착 로그 몫 59.5%/
   52.0%)으로 raw에서 소진 확인됐고, 핸드오프가 요구한 공통
   λ 설계 자체가 도착 채널을 꺼 `dL/dD`를 `Δm`(Q-A `Δ_mean`)의
   재척도로 만든다(초안 §0.2(a), 36/36 차이 0.0ms로 재현) —
   남는 비자명 내용은 **공통 λ에서 decode 평균 ITL 차의 노출·
   인구 합성 표준화 분해(경로 cf 지정)** 하나이며, 이를
   **Q-B′**로 개명한다. "루프 이득"·"액추에이터"·"자기상쇄"·
   "되돌린다"는 인용에서 퇴역(정적 arm 사이엔 되먹임 루프가
   없다, QB-8).

   **Stage 0**(GPU 0, 기존 Q-A 192+P7 36 bench에서 계산,
   228/228 cudagraph-ON·homog6·`random_range_ratio=1.0`)의
   유일한 신규 측정량은 토큰 노출 계측기 `E`다 — 위약·정렬
   검사로 타당성 확인(위약 최대 0.039ms, 구간 조기종료 변이에서
   0.704ms로 실패해 검사가 작동함을 입증). `E`는 `ρ`의 재진술이
   아니다(ρ-대리 R² 0.529). 1차 성분 `K@D`/`S@D′`는 39칸 중
   32칸에서 CI가 0을 배제하나, 분해는 경로 의존(`G` 중앙 cf
   0.809/sf 0.410, e-only에서도 0.815/0.516 — 외삽이 아니라
   상호작용). **등재는 "탐색적 계측 기록(사후 정의)"으로만**
   (게이트#150형 방어 자산 없음). **Stage 1(≈2.9 GPU-h)은 실행
   허가되나 저자·감사 모두 비권고**(하류 소비자 없음, 확증도
   예측 0개라 구조적으로 불가) — **미실행**.

   ★★인용 금지 QB-1…QB-20(소재 `PREREG_QB_LOOPGAIN_2026-09-11.md`
   §12·`audit_qb_rules_2026-09-11/VERDICT.md` §5.2, 문자 승계,
   정본에 전문 복사하지 않음) + 필수 병기 ⓐ–ⓕ(ⓐ–ⓒ는 Q-A §3
   승계). **인용 금지 총계 100건**(Q-A 계보 80+QB 20). 신규
   방법론 게이트 4건(#163–166)+追記 3건(#159·#160·교훈88/
   §3 항목103) — 전문은 위 헤더 블록·`PROJECT_STATUS.md` "방법론
   게이트" 참조. stake #1 구조 판정 불변(이 판정서도 명시: "어떤
   게이트도 닫지 않는다"). 새 성능 판정 0건·arm 순위 0건·정책
   순위 변경 0건·HE0 불변. GPU 지출 0(트랙 누적 **15.42 GPU-h
   불변**). 상세 `EXPERIMENT_ROADMAP.md` "longctx_conflict 트랙
   로드맵" §2(Q-B′), `workspace/engine-port/results/longctx_
   conflict/{PREREG_QB_LOOPGAIN_2026-09-11.md, audit_qb_rules_
   2026-09-11/VERDICT.md}`.

8. ★**미결(종결 아님, 2026-07-24 스코프 정정으로 신설)**: §5-7의 "완전 종결"은 아래 세 갈래를 배제하지 않는다.
   - **(a) dual-worker(decoupled) 동적** — [`../PROJECT_STATUS.md`](../PROJECT_STATUS.md) Claim D("역할별 queue/host issue loop/CUDA stream을 실제로 분리하면 single-worker control-plane coupling을 줄일 수 있다")는 **서빙 측정 0건**(증거 수준 "미검증"). §1-20이 정량화한 **+16% disaggregation ceiling**(92 prefill SM + 24 decode SM = 116 > 108 = 단일-GPU coupling tax로 불가능)은 **별도 디바이스 풀 + hybrid state transfer를 갖춘 decoupled substrate에만 열려 있다**. ★★**정정(2026-07-24, engine-porter 코드 리뷰, 읽기전용, [`r2_decoupling_review_2026-07-24.md`](r2_decoupling_review_2026-07-24.md))**: `PDMUX_TRUE_DUAL_WORKER=1`는 이 decoupled substrate에 **해당하지 않는다** — file:line 근거로 확인한바 두 host issue thread/role별 task queue/immutable `ExecutionContext`/thread-local role(ContextVar)만 분리하는 **control-plane dual-worker**이고, running batch(`max_running_requests`)·KV/mamba pool·SM 파티션(`SharedGpuArbiter`의 단일 `stream_index`)은 **전면 공유**된다(92+24=116의 별도 device pool이 아니라 ≤108 단일 coupled index). §1-4 死因 얽힘(공유 running-batch+KV)의 substrate가 불변이므로 이 구현은 **구성상 +16% headroom에 도달 불가**하며 coupled ceiling(+2%, §1-20) 위에 앉아 있다. state-transfer 경로·mamba conv/ssm state migration은 **코드에 전무**(스캐폴딩조차 없음). ⇒ **Claim D는 "control-plane coupling 감소"로만 유의미하게 측정 가능**, "얽힘 깨기"로 팔 수 없다. 부가: admission latch(`r2_admission_limited`)에 **known-latent stale-True 버그** 확인 — split batch가 None으로 배수되면 재평가 경로가 없어 latch가 True로 고착되어 prefill admission을 영구 차단할 수 있다(clear 경로 부재). **2026-07-24~2026-09-11 사용자 결정으로 수정 보류**, 2026-09-11 코드 수정(`02918e8`)으로 **보류 해제**(사용자 R2 복귀 결정) — 상세는 아래 追記. R2 true-dual은 job 907100에서 GPU correctness gate를 S/O 프로토콜 한정으로 통과했다(claims-auditor `CONFIRMED(scoped)`, 아래 追記). 이 headroom이 (다른 substrate에서) 실현되는지는 여전히 미검증. 게이트는 PROJECT_STATUS "다음 실험 gate" §2 참조.

   ★★追記(2026-09-11, doc-steward, R2 true-dual GPU correctness
   트랙, rev66, 새 성능 판정 0건·Claim D 등급 불변[미검증]·HE0·
   정책 순위·stake #1 전부 불변, GPU 0.28 GPU-h[이 트랙 최초
   지출]): 위 커밋 `02918e8`가 admission latch stale-True 버그를
   수정했다(보류 해제, 사용자 R2 복귀 결정). 재실행 job
   907032(0.12 GPU-h)는 **FAIL** — true-dual 두 boot(TD1/TD2)
   모두 split-prefill ownership race로 크래시했다(구현 사실).
   경합 수정 커밋 `874873b`, 이어 판정 규칙을 TD 출력이 나오기
   전에 사전 고정한 하네스 v2 커밋 `e16e93f`. job 907100(19:37–
   19:47 KST, ≈0.16 GPU-h, 아티팩트는 커밋 `ea99191`)은
   **PASS**했다.

   claims-auditor가 read-only 결과 감사했다(`workspace/
   engine-port/results/r2_correctness/audit_r2corr_2026-09-11/
   VERDICT.md`) — 제안 문장은 그대로 쓸 수 없으나 PASS 자체는
   공허하지 않고, S16(순차)+O8(단일 probe·단일 background 중첩)
   프로토콜로 스코프를 고치면 **`CONFIRMED(scoped)`**다. 무스코프
   (동시 부하[C 층] 포함 "같은 토큰")는 관측으로 **`REFUTED`**
   다 — C01·C10·C19 3/32 요청이 L1=L2≠TD1=TD2 arm-분리 패턴을
   보이며(C01은 triton KV-split 휴리스틱의 arm-특이 타이밍으로
   산술 설명됨, C10·C19는 재구성 못함), 이를 "TD 결함"으로 돌리는
   것은 **`NOT-YET-SUPPORTED`**다. **Claim D 등급 영향은 0(미검증
   유지)** — 닫힌 선결은 #5(cudagraph-ON 호환, decode 한정·scoped)
   하나, 부분 해소는 #2(GPU correctness, S/O 프로토콜 범위)뿐
   이다. #1(admission latch)은 코드 수정만 있고, FixedPolicy
   에서는 그 경로가 한 번도 발화하지 않아(`admission_limited`
   185개 결정 중 0, `r2_admission` 이벤트 0) GPU에서의 발화는
   이번에도 관측되지 않았다.

   등재 한 줄(판정서 §7.2, 문자 승계): *"R2 true-dual GPU
   correctness: job 907100 PASS, `CONFIRMED(scoped)`, S/O
   프로토콜 한정. 인용 금지 R2C-1…16과 필수 병기 P-1…7을
   판정서에서 문자 그대로 승계한다. 새 성능 판정 0건, Claim D
   등급 불변, HE0 불변."*

   ★**정정 추기**: 아티팩트 커밋 `ea99191`의 메시지 "since B8/O3
   confirmed the realized split was D44"는 **R2C-9**로 정정한다
   — 직접 근거는 `controller_decision` 텔레메트리(target=current
   =44, 60/60)이고, B8/O3는 표본 기반 검사라 근거로 쓰기에
   부정확했다(커밋 자체는 재작성하지 않는다).

   ★★인용 금지 R2C-1…16(소재 = VERDICT §5, 전문은 정본에 복사
   하지 않음) 요지: **R2C-1** 무스코프 "같은 토큰" 금지(허용형:
   "S16 순차·O8 단일-probe 중첩 프로토콜에서 토큰 동일") ·
   **R2C-2** "동시/서빙 부하에서 TD≡legacy" 금지 · **R2C-3** C
   층 불일치를 "TD 결함"·"무해한 노이즈" 양쪽 다로 단정 금지
   (원인 미확정) · **R2C-5** "토큰 동치가 D44 실현을 확인한다"
   금지(동치 검사는 파티션 오결합을 보지 못함) · **R2C-11**
   "스레드 안전성·경합 부재가 검증됐다" 금지(host 중첩 13.5/
   19.4ms는 하한) · **R2C-14** 무스코프 "Claim D 증거"·"Claim D
   선결 해소" 금지. 필수 병기 P-1…7도 문자 승계, 전문은 VERDICT
   §5.

   ★★신규 방법론 게이트 3건(#167–169, 기존 #1–166과 대조해
   중복 없음) — **#167**(G-1, 진단 층으로 강등해도 주장 스코프
   에서는 빠지지 않는다) · **#168**(G-2, 같은 이름의 텔레메트리
   필드가 arm마다 다른 술어로 채워질 수 있다) · **#169**(G-4,
   워커 경로를 탔다는 것은 동시 실행의 증거가 아니다). 追記
   3건(신규 번호 없음, 각 해당 §3 항목에 직접 追記): **G-3**
   (§3 항목70, #50의 측정 층 판본 — 동치 게이트의 검출력은
   스코어러 변이 테스트로 보증되지 않는다) · **G-5**(§1-9·§3
   항목130, #1·#114 追記 — 파티션 실현은 "비교 대상 산출의
   어느 계산이 그 분할 위에서 돌았는가"로 적어라) · **G-6**
   (§3 항목115, #95 追記 — 검증 표적이 기본 동작과 같으면 실현
   검사는 두 가설을 구별하지 못한다, confound #10 사례). 하네스
   결함 H1–H3(INPUT_IDENTITY 개수만 비교·`task_count` Δ+1 지연·
   overlap ratio 절단/분모 문제)은 게이트가 아니라 engine-porter
   이관 사항.

   **후속 실험(전부 미실행·미승인, 사용자 판단 대기)**: X1(민감도
   양성대조+C 기전 판별, ≈0.16 GPU-h) · X2(비기본 split D16,
   ≈0.16 GPU-h) · X3(러너 설정 인증, ≈0.16 GPU-h) — `reports/
   paper/EXPERIMENT_ROADMAP.md` "P1/P2" 절에 열린 항목으로만
   등재.

   GPU 지출 이번 0.28 GPU-h(이 트랙 최초 지출). 정본 반영:
   `PROJECT_STATUS.md` 최상단 배너·"다음 실험 gate" 항목1–4
   追記·"방법론 게이트" #167–169 신설(+#1·#50·#95·#114 追記),
   `reports/paper/{CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP}.md`
   Claim D/R2 절 갱신. 상세 §3 항목187–189(아래), `workspace/
   engine-port/results/r2_correctness/{job_907032/, job_907100/,
   audit_r2corr_2026-09-11/VERDICT.md}`.

   ★★追記(2026-09-12(2), doc-steward — X1 사전등록 규칙층만
   등재, **X1 job 실행 중이므로 결과는 등재하지 않는다**, rev67,
   GPU 0): 위 "후속 실험" X1(민감도 양성대조+C 층 기전 판별)의
   사전등록 **rev1**이 제출 전 claims-auditor 감사에서 **반증**돼
   SUPERSEDED됐다 — 死因: 등록 pre-flight가 "교란됨"을 행별 split
   수로 판정했으나 실제 축약 구간은 커널 안에서 `_MIN_BLOCK_KV=32`
   로 한 번 더 양자화되어(`kv_len_per_split = cdiv(cdiv(cur_batch_
   seq_len, kv_splits), MIN_BLOCK_KV)*MIN_BLOCK_KV`, `decode_
   attention.py:35,98,553`) split 수가 달라도 결과가 비트 단위로
   같을 수 있다 — rev1의 핵심 수치("강제 6 ⇒ 24/24 교란, 무교란
   0")는 거짓이었고 실효 기준으로는 **18/24 교란·72/96 unit-pair,
   무교란 6/24**(그마저 4-gram≤0.04 비복사형 7개 중 6개)였다.
   판정서 초안(env var만, cap 8)은 **2/24**로 더 나빴다.

   유효 **rev2**는 env var를 버리고 `--triton-attention-num-kv-
   splits 2` **CLI 단일 노브**만 쓰고(관측 가능·`SAME_ACROSS_
   BOOTS` 자동 검사, confound "변수 동시 변경" 제거), 엔진 소스를
   `38c1aca`(907100이 돈 바이트, 8/8 해시 확인)로 되돌린 뒤
   제출한다(job의 manifest로 사후 검증). claims-auditor 규칙층
   감사 판정 = **`GO-with-caveats`**(死因 0, 반전 시험 7표면 중
   등록 판정을 뒤집은 것 0개) + 차단 조건 D1–D4·D6–D9 반영 완료.
   판정서 원문 = `workspace/engine-port/results/r2_correctness/
   x1_prereg/VERDICT_x1_rules_2026-09-12.md`(228행). 필수 병기
   X1P-1…7·인용 금지 X1C-1…9는 문자 그대로 `PROJECT_STATUS.md`
   최상단 배너에 등재돼 있다(요지: X1 수치 구성은 운영점이 아님·
   교란은 decode attention에만 걸려 probe prefill 민감도는 여전히
   미보정·within-job 동치 시험은 907100보다 약함·성능 판정 0건).
   **X1은 Claim D 선결을 하나도 닫지 않는다**(#1·#2·#3·#4a·#4b·#5
   상태 불변).

   ★★신규 방법론 게이트 2건(#170·#171, 기존 #1–169와 대조해
   중복 없음): **#170**(X1 감사 §1(a), 양성대조의 "교란됨" 판정은
   상위 API가 보고하는 근사값이 아니라 커널이 실제로 쓰는
   granularity로 해야 한다 — 게이트#9 계열 **스무 번째 재발**,
   gate #40이 열 번째·gate #163이 19번째였던 것과 같은 형태로 새
   게이트 번호를 받는다) · **#171**(X1 D4/rev2 설계, 교란 노브를
   도입하는 실험은 그 교란과 무관한 배경 축[엔진 소스/커밋 등]을
   이전 참조 실행과 고정해 드리프트를 통제하라 — 노브 하나만
   진짜로 바뀌게 하라). 전문은 §3 항목190·191(아래).

   ★같은 세션에서 Claim E 선결 코드↔로드맵 불일치 3건이 해소되고
   (커밋 `3f188bb`, engine-porter) 게이트 #157(도구 파일 버전관리
   이관)이 완료됐으나(커밋 `4027257`), 이 둘은 코드/도구 사실
   등재이며 새 분석 결론이 아니므로 이 문서에는 §3 항목177
   追記(게이트#157 완료 사실)만 반영하고 rev 사유로는 쓰지 않는다
   (`PROJECT_STATUS.md`·`reports/paper/{CLAIM_EVIDENCE_MATRIX,
   EXPERIMENT_ROADMAP}.md`에 상세 등재).

   GPU 지출 이번 0(X1은 job 실행 중, 결과 도착 후 갱신). 정본
   반영: `PROJECT_STATUS.md` 최상단 배너·"다음 실험 gate" 항목4
   追記·"방법론 게이트" #170·#171 신설(+#157 追記), `reports/
   paper/{CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP}.md` Claim D/E
   절 갱신. 상세 §3 항목190·191(아래)·177 追記, `workspace/
   engine-port/results/r2_correctness/x1_prereg/{PREREG_
   X1_SENSITIVITY_2026-09-12.md, VERDICT_x1_rules_2026-09-12.md}`.

   ★★追記(2026-09-12(3), doc-steward — X1 **결과** 등재, rev68,
   새 성능 판정 0건·Claim D 등급 불변[미검증]·HE0·정책 순위·
   stake #1 전부 불변, GPU 0.28→**0.43 GPU-h**[job 907456,
   0.154 GPU-h]): 위 2026-09-12(2) 追記가 등재한 X1 사전등록
   rev2(`GO-with-caveats`)가 job 907456(gpu42, GPU UUID
   `GPU-7a590213`, 2026-09-12 19:11:22–19:20:36 KST, 9m14s =
   0.154 GPU-h, commit `19b9d8d`[`src/multiplex`는 `38c1aca`
   복원], `--triton-attention-num-kv-splits 2`, checker sha
   `ec355e17…` 무수정, 사전등록 sha `54e76c9a…`)로 완주했다.

   claims-auditor 결과 감사(원문 전사 `workspace/engine-port/
   results/r2_correctness/audit_x1_2026-09-12/VERDICT.md`,
   357행, sha256 `f1d8e64e91f2a251fdbbd76a2947bb853709efcbdff
   570219ced5fda53aeedc7`) 총괄 **`CONFIRMED(scoped)`**. 등록
   예보 F1–F4 전부 충족, `VERDICT PASS`와 교차-잡 불일치 8/96이
   독립 재현되며 공허성 없음(TD 경로·비복사·작업량 일치·퇴화
   0/56·8,448 토큰 비교 불일치 0), 귀속 성립(귀무대조 2건: 등록
   `907032→907100` S 0/32 + 감사자가 추가한 비등록
   `907032→907456` S 2/32 전부 S05@25), 엔진 소스 manifest
   17/17 바이트 동일.

   **정본 등재 스코프 문장(판정서 §8, 문자 그대로 승계)**:

   > "X1 민감도 양성대조: job 907456(2026-09-12, 0.154 GPU-h,
   > node gpu42, commit `19b9d8d` — `src/multiplex`는
   > `38c1aca`로 복원되어 `runtime_source_manifest.sha256`
   > 17항목이 job 907100과 바이트 동일, 판정 규칙
   > `r2_correctness_check.py` sha `ec355e17…` 무수정, 사전등록
   > `PREREG_X1_SENSITIVITY_2026-09-12_rev2.md` sha
   > `54e76c9a…`). 네 boot 전부에 `--triton-attention-num-kv-
   > splits 2`를 준 **비운영 수치 구성**에서도 `VERDICT PASS`
   > (S 6쌍 + O 6쌍 = 8,448 토큰 비교 불일치 0; 4 boot 전부
   > booted·crash-free·cudagraph-ON[decode 10,384줄 전부 True,
   > false 0]·path·policy·overlap 100% idx 4·green realized
   > 64/44·O1–O4 8/8·퇴화 0/56). 등록 예보 F1–F4 전부 충족,
   > claims-auditor 결과 감사 **`CONFIRMED(scoped)`**. 교차-잡
   > 진단(907100→X1, 분모 96 온전·제외 0·index-0 불일치 0)에서
   > **2단위 S05·O06이 4 boot 전부 동일하게 뒤집혔다**(first
   > divergence 25·11, 꼬리 38/64·35/48 토큰 계속 상이, 토큰
   > 값도 4 boot 동일). 귀무대조 2건이 귀속을 받친다:
   > `907032→907100`(노드·GPU·커밋 상이, 무교란) **S 0/32**,
   > `907032→907456`(노드명 동일·물리 GPU 상이, 교란) **S
   > 2/32 전부 S05@25**. 이로써 **측정층 민감도의 하한**이
   > 시연됐고, 범위는 세 가지로 한정된다: (i) 교란은 decode
   > attention에만 걸리고 **prefill(extend)은 비트 동일**,
   > (ii) 뒤집힌 두 단위의 decode는 **비분할 stream_index
   > 5(0/108)**에서 돌았고 **D44(idx 4)에서 돈 비교 대상
   > 계산은 여전히 probe prefill뿐이며 미교란**, (iii) D44에서
   > 돈 유일한 **교란된** decode(O 층 background 행, bs=1 구간
   > 112/159 step)는 **0/32로 뒤집히지 않았다**. 따라서 **X1은
   > D44 운영점의 측정층 민감도를 보정하지 않는다.** 교란의
   > 도달 범위는 단위 기준 24/24지만 **decode 스텝 기준
   > 1,142/1,384(82.5%)**이고, 직전 회차가 가장 민감하다고
   > 지목한 비복사형 단기 6단위는 부분 커버리지(S00 5/63·S03
   > 6/63·S02 10/63·S01 24/63·S04 36/63·S13 55/63)다. C 층
   > (진단 전용): C01의 arm-분리 소멸(4 boot 전부 = 907100 TD
   > 값)은 §1.7 기전과 **정합이며 확증 아님**; 그러나 arm-분리
   > 0의 2/3는 C10·C19에서 **L2가 옛 TD 값으로 이탈**해
   > `{L1}`/`{L2,TD1,TD2}`가 된 결과이고 L-L 불일치는 4→5로
   > 증가했다. 불일치 단위 수 8→6이지만 **등가류 초과수
   > Σ(classes−1)는 10→10 불변**(C00·C16은 3류→4류). **성능
   > 판정 0건, Claim D 등급 불변(미검증), 선결 #1·#2·#3·#4a·
   > #4b·#5 상태 불변, R2C-1…16·P-1…7·HE0·정책 순위·stake #1
   > 불변. X1은 어떤 게이트도 닫지 않는다."**

   **§9 인용 금지 추가분(X1C-10…14, 판정서 원문 그대로 승계)**:
   - **X1C-10** "X1이 **D44(PD-mux 운영 분할)에서의** 측정층
     민감도를 시연했다 / 보정했다". 허용형: "비분할
     `stream_index 5` decode에서 시연됐고, D44에서 돈 교란된
     decode(O 층 background 행)는 **0/32로 뒤집히지 않았다**;
     D44 64-SM 측의 probe prefill은 구성상 미교란이다."
   - **X1C-11** "X1의 교란이 비교 단위 **전 구간**에 걸렸다" /
     "24/24는 교란 **커버리지**다". (24/24는 '어떤 step에서라도
     다르다'는 단위 지시함수다. 스텝 커버리지는 **1,142/1,384
     = 82.5%**이고 S00은 **5/63**, 즉 마지막 5토큰만 교란됐다.)
   - **X1C-12** "C 층 불일치가 **줄었다**" / "8→6 감소가
     교란의 효과를 보여 준다". (**Σ(등가류−1)은 10→10 불변**,
     C00·C16은 3류→**4류**로 더 파편화, L-L은 **4→5로 증가**.
     '감소'라는 서술 자체를 쓰지 않는다.)
   - **X1C-13** "arm-분리 = 0이 §1.7 기전을 **지지**한다".
     (arm-분리 0의 2/3인 C10·C19는 **L2가 옛 TD 값으로
     이탈**해 분할선이 `{L1}` vs `{L2,TD1,TD2}`로 바뀐
     결과다. TD가 legacy로 수렴한 것이 아니다. 지지되는
     범위는 **C01 한 건**이고 boot 2/arm에서 P≈0.20이다.)
   - **X1C-14** "**8/96 = 8.3%**가 측정층 민감도(검출률)다"
     또는 그 수에서 파생한 어떤 율. (독립 비교 수는 **24**이고
     4 boot-쌍은 같은 결정론적 비교의 반복이다 — first
     divergence와 토큰 값이 4/4 동일. 단위별 교란 커버리지
     8%–100%와 argmax 마진 차이가 섞여 있어 어떤 율도
     추정량이 아니다.)

   **§10 필수 병기(X1P-1′·2′·3′·5′·6′·8·9 + P-1 추가분, 판정서
   원문 그대로 승계)**:
   - **X1P-1′** "X1의 수치 구성은 `--triton-attention-num-kv-
     splits **2**`(907100은 `8`, 4 boot 전부 server args에
     기록)이며 **운영점이 아니다**. 운영 기본은 8 + 커널
     휴리스틱이다. X1의 within-job PASS는 운영 수치 구성의
     correctness를 확장 인증하지 않는다."
   - **X1P-2′** "X1의 교란은 decode attention에만 걸린다
     (`forward_extend`에 `num_kv_splits` 참조 0건; 실측
     index-0 불일치 0/96). 따라서 **probe prefill의 민감도는
     X1 이후에도 미보정**이다. 나아가 뒤집힌 두 단위의
     decode는 `stream_index 5`에서 돌았고, D44에서 돈 교란된
     decode(bg 행)는 **0/32**다 — **X1은 D44에서의 민감도를
     전혀 시연하지 않았다.**"
   - **X1P-3′** "X1의 교란은 **단위 기준 24/24에 도달**하지만
     (무교란 0), 그 지표는 '어떤 decode step에서라도
     `kv_len_per_split`이 다르다'는 지시함수다. **스텝 기준
     커버리지는 1,142/1,384(82.5%)**이고 단위별로 S00 5/63·
     S03 6/63·S02 10/63·S01 24/63·S04 36/63·S13 55/63, 나머지
     18단위 100%다. 직전 회차 §1.6이 '뒤집힐 확률이 가장
     높다'고 분류한 비복사형 단기 6단위가 **전부 부분
     커버리지**다. (4-gram 복사형 분류값은 직전 회차 §1.6에서
     **인용**한 것이며, `gen_*.json`에 prompt token id가 없어
     output↔prompt 4-gram은 이번에 독립 재계산하지 못했다 —
     내가 계산한 output 자기-4-gram 반복률은 다른 지표다.)"
   - **X1P-5′** "교차-잡 비교는 **진단 전용**이다. 귀무대조는
     두 건이다: 등록된 `907032→907100` S `compared=32 /
     mismatch=0`(gpu42→gpu38, GPU UUID 상이, `02918e8`→
     `38c1aca`, 무교란)과 **비등록 추가** `907032→907456` S
     `compared=32 / mismatch=2`(전부 S05@25). O 층에는
     귀무대조가 없다(907032에 O 층 부재). 불일치는
     `first_divergence ≥ 1`일 때만 교란에 귀속하고, 실제로
     index-0 불일치는 0/96이다."
   - **X1P-6′** "C 층 수치는 어떤 게이트·기전·정책 판정에도
     쓰지 않는다(boot 2/arm, 균등 귀무 P≈0.20). 불일치 단위 수
     8→6은 **총량 감소가 아니다** — Σ(등가류−1) 10→10 불변,
     C00·C16 3류→4류, L-L 4→5."
   - **X1P-8**(신설) "907100의 provenance는 env를 기록하지
     않는다(env 기록은 X1 sbatch가 신설). 따라서 baseline에서
     `SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS`가 unset이었다는
     것은 **아티팩트로 검증 불가**다. set이었다면 X1은 두
     가지를 동시에 바꾼 것이 된다(static fill→휴리스틱 ∧ cap
     8→2, confound #10). 이 불확실성은 뒤집힘의 존재 귀속을
     바꾸지 않으나 사전등록 교란표의 전제를 바꿀 수 있다."
   - **X1P-9**(신설) "교란의 **실현** 증거(args 덤프 외 2번째
     채널): cudagraph capture `mem usage`가 5/5 boot에서
     **0.73 GB → 0.65 GB**, `avail mem` 13.32 → 13.40 GB로
     바뀌었다. 부호·차수는 `attn_logits`/`attn_lse`/cudagraph
     버퍼가 `max_kv_splits` 8→2로 줄어든 것과 맞다. 닫힌 형태
     추정(≈39 MB)과 관측(≈80 MB)의 배수 2는 미해소이므로
     **정성적 실현 확인으로만** 인용한다."
   - **P-1 추가**: 스코프 튜플에 `triton_attention_num_kv_
     splits=2`, node gpu42(`GPU-7a590213`), commit `19b9d8d`
     (`src/multiplex`는 `38c1aca` 복원, manifest 17/17 동일)를
     넣는다.

   ★★신규 방법론 게이트 5건(#172–176, 기존 #1–171과 대조해
   중복 없음) — **#172**(G-X1-1, §3 항목192, 교훈 9 계열의
   3번째 층. 양성대조의 도달 범위는 "비교 단위 지시함수"가
   아니라 "교란이 실제로 걸린 계산 스텝/토큰의 분포"로
   등록하라 — 자기 적용: 이 결함의 출처는 claims-auditor
   1단 판정서 자신의 D1이다) · **#173**(G-X1-2, §3 항목193,
   #1·#114·#166 확장, 양성대조가 게이트가 인증하려는 운영점
   위에 떨어졌는지 확인하고, 떨어지지 않았으면 "그 운영점에서는
   미보정"을 등록 문안에 넣어라) · **#174**(G-X1-3, §3
   항목194, 신설, 등가류 "불일치 단위 수"는 불일치 총량이
   아니다 — Σ(등가류−1) 또는 분할 전체를 병기하라) ·
   **#175**(G-X1-4, §3 항목195, #80 인접, provenance 보강을
   교란 arm에만 넣으면 비대칭 기록이 되어 baseline 전제를 사후
   검증 불가로 만든다) · **#176**(G-X1-5, §3 항목196, **긍정
   사례**, 게이트 #1의 처치 측 적용 — 교란 노브 자신에 대해
   "target이 아니라 realized"를 요구하라, X1은 (a) server args
   덤프+`SAME_ACROSS_BOOTS` 검사, (b) cudagraph capture 메모리
   변화 두 채널로 충족했다). 전문은 §3 항목192–196(아래).

   **엔진/하네스 결함 2건(게이트 아님, engine-porter 이관
   항목으로 등재)**: (i) `decode_step_count`가 전 boot·전
   스냅샷 0(죽은 필드), 누군가 이것을 작업량 지표로 쓰면 0을
   얻는다. (ii) `worker_overlap_ratio`가 TD boot에서도 전부
   0.0이고, 실제 값은 이름이 비슷한 `host_worker_overlap_
   ratio`(X1 TD 최대 0.0024/0.0017)에만 들어 있다 — 게이트
   #166(G-2) 계열 재발 위험.

   **다음 실험(판정서 §12, 전부 미승인·사용자 판단 대기)**:
   1. **C-tier 귀무대조**(`R2C_ORDER="L L L L"`, ≈0.154 GPU-h)
      — 무교란·동일 arm에서 32단위 등가류 분할·Σ(classes−1)·
      pairwise 불일치를 측정한다. F3을 해석 가능하게 만드는
      유일한 값싼 길이며 arm-분리 판정에 분모를 준다(현재
      n=2/arm, P≈0.20).
   2. `R2C_ORDER="TD TD TD TD"` 1 job(+0.154 GPU-h) ⇒ 합쳐
      n=4/arm(프로젝트 게이트 3 충족), paired 비교. ★**철회
      (2026-09-12(5), B3 판정서 §8)**: 괄호 문장은 **거짓**이다
      — 한 job의 4 boot은 같은 노드·같은 물리 GPU·같은 warmup·
      같은 `TRITON_CACHE_DIR`을 공유하는 순차 실행이라 독립 런이
      아니고, 게이트 3(n≥4)은 *독립 런*을 요구한다. 인용 금지
      **B3C-3**. 이 항목은 "B3" 2-job 사전등록(0.31 GPU-h)으로
      구체화됐고 **`NO-GO`**(死因 N2, GPU 0·미실행) — 상세 아래
      2026-09-12(5) 추가 항목.
   3. **D44 resident decode 동치를 보려면 새 층 O′ + 판정 규칙
      v3 사전등록 필수**(≈0.16 GPU-h) — 엔진은 prefill이
      없으면 idx 4를 떠나므로 probe가 decode하는 동안에도
      제3의 장문 prefill을 계속 투입해야 한다. 이것은 X1
      후속이 아니라 **선결 #2를 넓히는 실험**이고 1·2를 먼저
      하지 않으면 또 n=2로 끝난다.
   4. **GPU 0으로 지금 가능**: preflight에 스텝 커버리지 출력
      추가·비교기에 Σ(classes−1) 출력 추가·죽은 텔레메트리
      필드 2건 처리(engine-porter)·사전등록 템플릿에 "교란
      도달 위치 = 인증하려는 운영점인가" 항목 추가.
   5. **권고하지 않음**: cap을 더 낮추거나 다른 수치 구성으로
      X1 반복(교란이 떨어지는 위치가 안 바뀌므로 같은 한계의
      결과가 또 나온다).

   GPU 지출 이번 0.154(트랙 누적 0.28→**0.43 GPU-h**). 정본
   반영: `PROJECT_STATUS.md` 최상단 배너·"다음 실험 gate"
   항목4 追記·"방법론 게이트" #172–176 신설, `reports/paper/
   {CLAIM_EVIDENCE_MATRIX,EXPERIMENT_ROADMAP}.md` Claim D 행·
   "주장 제한"·"P1/P2" 절 갱신, `MEMORY.md` 포인터 갱신·
   `memory/deconfound-measurement-lessons.md` 항목170–174
   신설. 상세 §3 항목192–196(아래), `workspace/engine-port/
   results/r2_correctness/{job_907456/, audit_x1_2026-09-12/
   VERDICT.md}`.
   - **(b) 비-SM-split lever** — §1-4 얽힘의 死因은 **공유 running-batch capacity·KV**(SM 분할 자체가 아님). admission-control 또는 KV-aware한 lever로 이 死因을 직접 겨냥하는 시도는 **구현조차 되지 않았다**. 지금까지 종결된 것은 전부 *SM-split* 기반 컨트롤러(SLO-aware/binding-first/feasibility-gate)뿐.
   - **(c) 충돌 regime 워크로드** — "동적이 이길 disjoint-feasibility escape hatch가 없다"는 결론은 §1-18(mix-스윙, **n=2**)·§1-19(극단 disjoint, **n=1~2, overload-only**)의 **underpowered 탐침**에 근거하며, 이 자체가 §2-4 방법론("n≥4 없이 정책 결론 금지")에 못 미친다. long-context 혼합 trace(§5-6의 stake 중 "HE0 반전")도 아직 미측정.
     ★**HE0-reopen 벡터1(n≥4 재시도, 2026-07-24 실행·2026-07-25 판정)**: G2.0 short-ctx disjoint 스윕(Zamba2-2.7B, ctx4096, Phase A in2048/o32 vs Phase B in2048/o512–1024, rA5)으로 (c)를 n≥4로 재검증 시도. **g2_0_full**(n=4/mode, `../workspace/engine-port/results/g2_0_full/disjoint_verdict_2026-07-24.md`)는 razor-thin real disjoint를 보고(feasible-A={d16,d44} ∩ feasible-B={d54}=∅, d54 Phase-A 0.852 fragile). **g2_0_hard**(n=6–10/mode, hardening axis 2개 + claims-auditor 독립 재채점, `../workspace/engine-port/results/g2_0_hard/hardened_disjoint_verdict_2026-07-25.md`) 판정: **ILL-POSED at rA5, escape hatch 근거로 "지지 안 됨"이나 "종결"도 아님.** 근거: (i) 동일 byte-identical Phase-A 워크로드에서 d44/d54 견고성 순위가 sweep 간 완전 반전(d44 0.969→0.695, d54 0.852→0.938), pool(n=10) 시 둘 다 ~0.86–0.90로 통계적 구분 불가 — 이는 §1-14 "메트릭 절벽" 기전과 동일한 TTFT 3s-cliff bimodality. (ii) "축1서 feasible-B가 d34로 넓어져 disjoint 소멸"은 물리적 완화가 아니라 **per-request ITL-p95 percentile-window 아티팩트**(OB512→1024서 ITL 중앙값은 상승하는데 p95만 하락 — 초기 고정 스파이크가 더 긴 출력에 희석). ⇒ 견고한 disjoint도 견고한 공유 static도 입증 안 됨. **§1-20(spatial coupling-tax, 116>108, disaggregation +16%)과는 무관 — 별도 축(시간적 disjoint-feasibility vs 공간적 SM-budget), §1-20은 이 결과로부터 영향 없음.** **방법론 교훈 강화**: 또 절벽 위에서 측정(§3 gate #6 위반) — g2_0_hard가 gate #6을 지키려 워크로드를 바꿨으나(axis1) 그 자체가 새 percentile 절벽에 올라앉아 실패; feasibility 판정 전 **capacity de-cliff 선행** 필수, "결과가 바뀌었는가"가 아니라 "메트릭이 여전히 절벽/percentile 경계에 앉았는가"로 de-cliff 여부를 검증해야 함. **de-cliff 재스윗 pending**(rA 추가 인하로 Phase-A p90≪3s 확보 → 출력-길이 불변 ITL 지표 → ≥2-SM-step 간극 n≥6 paired). (c)는 여전히 **열려 있음** — 이번 라운드로도 확정도 반증도 안 됨.
   ⇒ **정확한 종결 범위**: single-worker·SM-split·reactive 동적 제어가 관대·tight SLO 양쪽에서 best-static을 못 넘는다는 것만 확정. **(c) 충돌 regime(short-ctx)은 2026-07-25 `g2_0_raconf` 확증으로 CONFIRMED closure(scoped) — 아래 참조**. 트랙의 나머지(dual-worker architecture (a), non-SM-split lever (b), **long-ctx 충돌 regime**)는 여전히 **열려 있음**.

   ★**de-cliff stage-1 완료(실험 2026-07-24~25, 기록 2026-07-25, jobs 863880–863948,
   `../workspace/engine-port/results/g2_0_decliff/decliff_verdict_2026-07-25.md`)**:
   위 `g2_0_hard`가 권고한 de-cliff 재스윗의 1단계(capacity de-cliff only, feasibility
   판정 아님). `rA{2,3,3.5,4}×{d16,d44,d54}`를 n=3(coarse)로 스캔한 결과 **`rA=2`만
   전 split에서 clean off-cliff**(mean p90<2.0s ∧ std p90<0.15s); `rA≥3`은 전부
   여전히 bimodal(`g2_0_full`/`g2_0_hard`와 같은 절벽 재현). `rA=2`를 n=6으로 확증.
   **판정 = "견고한 off-cliff disjoint를 찾지 못함 = PLAUSIBLE closure, CONFIRMED
   아님"**: 유일한 clean off-cliff 지점 `rA2`에서 static `d54`가 양 phase를 동시
   커버(Phase-A frac_good 0.974±, TTFT p99≤1028ms; Phase-B ITL-p95 42.3±0.10ms,
   frac_good 1.0, 출력-불변 지표로도 견고) — `feasible-A={d16,d44,d54} ∩
   feasible-B={d54} = {d54} ≠ ∅`. 후보 disjoint는 `rate≥3.5`(전부 bimodal 절벽,
   n=3)에서만 재등장 — 새로 해소된 regime이 아니라 기존 절벽의 재확인.
   ★**"종결" 불가(claims-auditor 반증)**: (a) split→TTFT gradient가 off-cliff에서도
   살아있음(`rA2` p99 `d16` 712±37ms vs `d54` 1028±101ms, `t≈7.2`, 단조) → rate↑
   시 `d54`가 절벽을 먼저 넘는 disjoint 발생 경로 미배제; (b) `d54`-배제 onset
   (~rate 3.0–3.5)이 정확히 **미측정·n=3·bimodal 전이대**라 논증만으론 못 닫음;
   (c) 핵심 등식 "`binding-A` ⟺ `on-cliff`"는 "`d54` 배제"와 "`d54` 절벽-flicker"를
   혼동한 **미증명 경험명제**. **선행 필수(pre-registered stage-2, 진행 중, 미실행)**:
   narrow `rA{2.25,2.5,2.75,3.0,3.25}×{d16,d44,d54(+d34)}` n≥6 확증 sweep — 반증
   표적은 어떤 rate에서 `d54` 견고히 <0.7(p90>3s, unimodal) ∧ `d44`/`d16` 동시에
   견고히 ≥0.95·off-cliff(p90<2s)이면 disjoint 실재 → **벡터1 REOPEN**. **scope
   한정**(필수): {Zamba2-2.7B, ctx4096, Phase A in2048/o32, Phase B in2048/o512@rB4,
   triton attn+mamba, `disable-radix-cache`, cudagraph-ON, A100 108-SM
   green-context pdmux, SLO=TTFT 3s ∧ per-req ITL-p95 50ms, inter-phase drain된
   순차 2-phase} — "hybrid엔 disjoint 없음"으로 일반화 불가. **drain caveat**:
   closure는 얽힘 억제(drain) 조건 관측 = 필요조건 bound이지 hot varying-trace
   (Claim C 얽힘) 실증 아님. ★**§1-20 방화벽 유지**: 시간적 disjoint(단일 static이
   양 phase를 시간축에서 커버)와 공간적 coupling-tax(92+24=116>108, disaggregation
   +16%)는 별개 축 — "단일 static으로 충분 ⟹ coupling tax 없음"으로 새지 않는다.
   §1-20은 이 결과로부터 영향 없음. de-cliff stage-1 시점엔 (c)가 **한 눈금
   전진**(rA5 ILL-POSED → rA2 PLAUSIBLE-not-CONFIRMED closure)이었으나 여전히
   **열려 있었다** — stage-2 확증 sweep 전까지 어떤 방향의 결론도 채택하지 않았다.

   ★★**(c) 최종 종결 — CONFIRMED closure(scoped), 2026-07-25**: 위 stage-2
   확증 sweep 두 단계가 완료됐다. **`g2_0_rasweep`**(120 job,
   `rA{2.25,2.5,2.75,3.0,3.25}×{d16,d34,d44,d54}×n6`)이 off-cliff sub-band
   (rate≤2.75)에서 disjoint를 재확인하지 못해 전이대를 rate 3.0–3.5로
   좁혔다(raw jsonl만 존재, 별도 verdict 미작성 — provenance
   `../workspace/engine-port/results/g2_0_rasweep/`). 그 좁혀진 창을 겨눈
   claims-auditor pre-registered **`g2_0_raconf`**(24 job, `rate{3.5,3.75}×
   {d44,d54}×n6`, 결정 규칙: 어떤 rate서든 `d54` 견고히 <0.7(p90>3s, unimodal)
   ∧ `d44`/`d16` 동시에 견고히 ≥0.95·off-cliff(p90<2s)면 disjoint 실재→REOPEN,
   아니면 `d54`가 양 phase를 동시 커버하는 companion collapse면 CONFIRMED)가
   **companion collapse로 판정**: rate3.5 `d44` 0.953±0.035 ≈ `d54`
   0.948±0.035(d54 failTTFT=0/6); rate3.75 `d44` 0.932±0.042 < **`d54`
   0.948±0.062**(d54가 오히려 높음). REOPEN 전제 둘 다 붕괴(`d54`는 어느
   rate서도 <0.7이 아니고, `d44`도 어느 rate서도 견고히 ≥0.95가 아님 — 웜업성
   TTFT-blowup이 rep 하나에서 0.844–0.875까지 끌어내리며, 이 blowup은
   **split-대칭적**이라 disjoint를 만들지 않는다). `d54`는 Phase B의 유일
   feasible split(`d44` ITL-p95 50.7ms로 50ms SLO 초과, `frac_good` 0.188;
   `d54`는 44.1ms, `frac_good` 1.000, SD=0)이면서 Phase A도 `d44`와 대등하게
   커버 → 단일 split이 양 phase를 시간축에서 커버 → **disjoint 없음, 최종
   확정**. **magnitude는 ill-posed(metric cliff)나 순위(d54≈d44, d54
   미선-배제)는 견고**; Phase-B `d44` 0.188은 50ms 경계 위라 magnitude
   fragile·방향 견고. scope는 위와 동일({Zamba2-2.7B, ctx4096, Phase A
   in2048/o32, Phase B in2048/o512@rB4, ..., drain된 순차 2-phase,
   **rate_A≤3.75**} 한정, "hybrid엔 disjoint 없음"으로 일반화 금지). §1-20
   방화벽 불변(시간적 disjoint와 공간적 coupling-tax는 별개 축). **남은
   방향**: long-context(decode floor 상승 영역, §1-5) 재검증, §1-20 spatial
   decoupling. ★**2026-07-26 갱신, ★★★2026-07-28 철회**: 2026-07-26엔 전자가
   Stage 0(L−2) 게이트로 부분 실행돼 "ctx≤16k에서는 decode floor가 운영점서
   상승하지 않아(§1-21) 이 항목도 ctx-무관으로 강화되는 방향"이라고 봤으나,
   그 근거(D108 무경합 앵커)가 claims-auditor 감사(C1 CONFIRMED, §1-21)로
   무효 확인돼 **철회**한다. **이 항목은 다시 미검증**(Stage 0이 "게이트
   실패"가 아니라 "게이트 미실행"이었으므로 강화도 약화도 아니고 원점).
   §1-20 spatial decoupling은 여전히 미실행. 상세
   [`../workspace/engine-port/results/g2_0_raconf/raconf_final_verdict_2026-07-25.md`](../workspace/engine-port/results/g2_0_raconf/raconf_final_verdict_2026-07-25.md),
   [`stage0_verdict_2026-07-26.md`](stage0_verdict_2026-07-26.md).
9. ★★★**(2026-08-03, 신설, ★★★같은 날 4차 속행 갱신) 최우선 — §1-28 §0의
   이분법을 어떻게 가를 것인가 — 이제 3지선다, 오프라인 분리 불가, S2(GPU)
   대기.** `DESIGN.md` §4.3.11이 명시적으로 미검증으로 남긴 잔여층("green
   context를 `(92,16)`으로 만들면 하드웨어가 실제로 그 SM 수를 부여했는가")이
   여전히 **872077 전체와 sticky 결과가 딛고 선 바닥**이다. ★**4차 속행에서
   세 번째 후보 (iii)이 실측으로 문서화됐다**(§1-30): 두 job은 같은 축이나
   `split_frac≥0.90`이 D 파티션 실행 토큰을 순수하지도 완전하지도 않게
   잡는다(E1 SPLIT 모집단이 이봉, 윗봉=C2 p50과 1–2% 일치, 아랫봉=같은
   job UNSPLIT, 슬로우 토큰의 88.9%가 UNSPLIT 라벨) — result-analyst의
   독립 재현(`S0R_REPLICATION_2026-08-03.md`)이 재확인. 남은 두 읽기(셀
   수준 현상 vs 클럭 오프셋 누출)는 **오프라인으로 분리 불가**이고, S2(GPU,
   `PREREG_S2_STICKY_ITL_2026-08-03.md`, 별도 제출 중·결과 없음)가 인과
   시험이다. 감사자 제안 **게이트 S1은 현 상태로 실행 불가**(3갈래 판정에
   "부분 실현" 분기가 없음 — 4번째 분기 추가 필요, `DESIGN.md` §4.3.15(e)).
   **`G_LEVER`/`G_FLAT` 사전등록**은 §4.3.12(d) 그대로 UNDETERMINED
   유지(4차 속행으로도 해소되지 않음) — 다음 시도는 감사자 발안 (α)/(β)에 대한
   **독립 사전등록**이 선행돼야 한다(감사자가 자기 발안의 승인 주체일 수
   없다). 상세 `DESIGN.md` §4.3.13–4.3.15, §1-30.

   ★★★**종결(2026-08-05, claims-auditor CONFIRMED scoped) — 이 항목은
   "미해소 3지선다"에서 "CONFIRMED(scoped)로 종결, 단 하드웨어 층
   미프로브"로 상태가 바뀐다.** S2(job 873015)의 독립 재현이 §1-28/§1-30의
   3지선다를 behavioural하게 닫았다: (i)는 하드웨어 형태 REFUTED·라벨
   형태 CONFIRMED, (ii)는 DISFAVOURED, 살아남는 답 (iii)("라벨이 순수·
   완전하지 않다")의 기전이 스냅샷 샘플링 케이던스(개수-서브샘플 +
   decode-busy 조건부 1/16)에서 독립적으로 도출됐다. **`DESIGN.md`
   §4.3.11이 남긴 하드웨어 SM 부여 프로브(S3)는 여전히 미실행** — 이
   항목이 완전히 닫힌 것은 아니고 스코프가 축소된 것이다. **`G_LEVER`/
   `G_FLAT`는 여전히 UNDETERMINED**이고, **E1은 4가지 독립 사유(§4.3.12(d)
   미결·sticky 기판의 estimand 전환·prefill 축 미통제·음성대조 구조적
   부재+S3 미실행)로 열리지 않는다** — **긴장 A(HE2 vs C2)는 전혀 닫히지
   않았다.** 다음 gate는 (α) sticky-ON 고-D 대조 셀(반증 가능한 유일
   실험) 우선. 상세 §1-31, `../workspace/engine-port/results/s2_sticky/
   S2_REPLICATION_2026-08-05.md`, `DESIGN.md` §4.3.16.
10. ★**(2026-09-15 신설, doc-steward) E2(sticky 분할 대조) 트랙 — 사전등록·감사 완료, 실행은 SLURM 계정 블로커로 대기.** λ0(job 908623)의 최대 신규 발견(§3 항목268 — λ\*(A)는 D44 실행이 아니라 대부분 `(0,108)`)을 이어받아, sticky partition ON이 이 실현 분할 불일치를 실제로 바꾸는지 대조하는 트랙이다. 설계 E2-α(대조 arm을 같은 job 안에서 측정, 근거는 게이트 #233 미해소·D-none 908534의 within-job 선례·cross-job 1파일차 병기 의무 셋)로 20 boot 등록(a_r4×4seed·a_r2×4seed·b_r3×2seed, 각×{OFF,ON}), 규칙층 3회차+하네스층 2회차 감사 5회 전부 **`GO-with-caveats`**(死因 0, 신규 caveat E2C-1…35, 최대 위험 E2C-1/E2C-8′/E2C-21). ★**E2C-21**(스코프 한계): shape A에서 sticky ON이 바꾸는 decode-busy 가중 시간의 86–89%가 prefill 유휴 구간이라, 이 트랙이 살 수 있는 것은 "멀티플렉싱할 prefill이 없는 동안 decode를 44 SM에 묶어 둔 비용"까지다(정책 서술 금지, 2F9 계열). 사용자 승인으로 OVERRIDE 발효(예산 1.803/2.338/3.0 GPU-h)했으나 **4단계 `sbatch` 제출이 SLURM 계정 사유로 거부**됐다(전 파티션·`--test-only`도 동일, 원인은 계정 만료 vs CPU 한도초과 **미확정** — KISTI 외부 계정 관리 시스템, 클러스터 우회 불가). **GPU 지출 0, 어떤 라벨도 존재하지 않는다** — "sticky가 실현 분할을 고정한다"류 서술은 여전히 근거 없음. OVERRIDE는 유효·미소진(계정 복구 시 재승인 불필요). ★**재확인(2026-09-17, 머신 이양 준비 세션)**: `sbatch --test-only`가 같은 문구로 다시 거부됨 — 원인 여전히 미확정, 상태 변화 없음. 상세 `PROJECT_STATUS.md` 최상단 배너(2026-09-15(6)·2026-09-17), `workspace/engine-port/results/r2_eval/e2_sticky_prereg/`, `handoff-report/session_handoff_2026-09-16.md`·`session_handoff_2026-09-17.md`.

11. ★**(2026-09-22 신설, PD-mux 좌표계 v2 선행 대조 감사) Bullet(ASPLOS '26) §4.4가 HE0의 정면 대조 주장을 담고 있다 — 회부 대상, 판정 없음.** camera-ready `Papers/Bullet.pdf`(sha256 `6a0605e037b2a60d…`) §4.4 Sensitivity Studies가 고정 SM 구성들을 돌린 뒤 *"there is no optimal fixed SM allocation"* 이라 적고, SM-108(무분할) 대비 dynamic이 TTFT 1.20×·P90 1.19×·throughput+SLO attainment 13% 우위라고 보고한다. 정본 **HE0**("단일-GPU 동적 제어는 best decode-heavy static을 못 넘는다", n≥4·5.4σ, 관대·tight 양쪽)와 **문면상 반대 방향**이다. ★**그러나 본 감사는 어느 쪽도 지지하지 않는다** — 다음이 전부 다르고 미해소이기 때문이다: (i) static arm 정의(우리 = 예산 구속 분리 격자 `p+d=108` / Bullet = prefill만 고정하고 decode는 全 SM 허용 = **부분 공유**), (ii) **best static을 찾는 절차가 Bullet에 서술되지 않음**(열거된 고정점 SM-108·SM-84만), (iii) 판정 술어(우리 = TTFT≤SLO ∧ 요청내 token-ITL **p95** / Bullet = 정규화 TTFT ∧ TPOT, **P90**), (iv) SLO 엄격도(우리 ITL p95 **60 ms** / Bullet TPOT **150–200 ms**), (v) 동적 제어의 내용(우리 = **분할 인덱스 단일 레버** / Bullet = 분할 + **요청 재정렬** + **decode 일시중단** + 예측기). ★특히 Bullet **§4.5 ablation**의 `w/ Partition`(분할만, 스케줄러 없음) arm이 *"improves TPOT … but suffers unacceptable TTFT degradation from its inability to reorder pending requests"* 라고 적은 것은 **"분할 레버 단독으로는 안 된다"** 는 우리 결론과 **같은 방향**이다 ⇒ 두 결과가 충돌하는지, 아니면 **"동적 분할 단독" vs "동적 분할+스케줄링"이라는 다른 것을 재고 있는지**가 미해결이다. **claims-auditor 회부 필요.** ★이 등재로 **HE0의 등급·문구·정책 순위는 바뀌지 않는다**(§1-7 불변). 상세 `reports/audit/2026-09-22_scope_lineage/REPORT.md` §4.6.

12. ★**(2026-09-28 신설, doc-steward, `AUDIT_1_prior_art_and_arm_2026-09-28.md` C3 부수 발견) `workspace/engine-port/results/s0_deconfound/pdmux_p16_d16.yml` 주석 오류 + 잠재적 `stream_idx` 미정의 위험 — 결과 영향 미확인.** 이 config 주석("셋째 값은 엔진이 버림, `[16,16,76]`의 76은 그냥 idle SM")은 `pdmux_context.py:115` 관점에서는 맞지만, 실제 셋째 값을 읽는 것은 `multiplexing_mixin.py`(~1183–1188행)의 decode-bs 임계 표 조회 루프다 — 그 열은 threshold로 해석된다. `[16,16,76]` 한 행에 `max_running_requests=48`이면 `decode_bs>=76`을 만족하는 배치가 원천적으로 없어 이 분기에서 `stream_idx`가 **설정되지 않을 수 있다**(초기화 여부·후속 분기의 방어 코드는 미확인, "도달성 미검증"). 이 config를 쓴 실제 job들의 결과가 이 경로를 실제로 밟았는지, 밟았다면 어떤 값을 썼는지는 **미조사** — 기존 결과 재판정 아님, 등재만.
13. ★**(2026-09-28 신설, doc-steward, `p0_residency.py` 미등록) residency 집계 스크립트는 인용 불가.** `handoff-report/design_memo_span_step_boundary_costmodel_2026-09-24.md` §7–§8이 참조하는 `p0_residency.py`는 scratchpad 산출물이며 **자체검사(self-test) 없이 등록되지 않았다**. 그 스크립트가 낸 residency 범위(3–10%/43–98% 계열)는 **인용 금지**(교훈 항목252, E2C-8′과 같은 계열 — "추정량 열은 규약을 명시하지 않고는 인용할 수 없다"). 등록·자체검사 전까지 이 경로에서 나온 수치는 판정 근거로 쓰지 말 것.
14. ★**(2026-09-28 신설, doc-steward, `AUDIT_1` C5/C6·MuxWise식 arm 확장 조건) MuxWise 논문 수준 정합(N_PL + estimator) arm은 엔진 수정이 필요 — 설정만으로는 "agnostic 108-SM 표 재현" arm까지만 도달 가능.** MuxWise 논문의 디스패처(`N_PL = ⌈(T_d×N_T)/T_P⌉` + contention-tolerant estimator)는 공개 엔진에 없고, 우리 config 계열로도 재현 불가(요청별 decode 시간 예측 입력이 없음, `split_forward_token_budget`은 배치 합계 토큰일 뿐). 설정만으로 config-reachable한 것은 **부하 인덱스(decode-bs) 선택기의 108-SM 재현 arm 하나뿐**이며, 이는 이미 측정된 P1 auto-grid agnostic arm과 **같은 기제**다(개명 필요, best-static 대조는 미실행). 이 arm을 5-b에 넣으려면 별도 사전등록 필요 — 노브 동시 이동(`PDMUX_R2_POLICY`/`PDMUX_SLO_SCHED` 해제, sticky OFF) 등 confound 목록은 `AUDIT_1_prior_art_and_arm_2026-09-28.md` "MuxWise식 arm을 5-b에 넣을 때의 교락" 절(10개 항목) 참조. ★**부기(2026-09-30, 설계 기준선 `system_design_anchor_2026-09-30.md` — 엔진 수정이 필요하다는 위 결론과 정합)**: 재정렬+일시중단까지 포함한 Bullet/MuxWise식 arm을 hybrid로 확장하는 첫 검증 설계(S0 rev1, offline 결정 발산 검사)가 claims-auditor 규칙층 감사에서 **`NO-GO`**(`workspace/engine-port/results/hybrid_sched_s0/audit_s0_rules_2026-09-30/VERDICT.md`, 死因 5: K1 항등식[발산률이 계산 전 연역] · K2 estimand 부재[대조군 G-PAUSE가 Bullet의 허수아비이고 충실한 Bullet-on-hybrid는 H와 항등] — **설계 결함이지 방향 판정 아님**). 같은 회차 사용자 결정: ①Bullet의 "straightforward, future work" 예고는 **인용 의무**이지 novelty 감점 근거가 아니다 ②엔진 수정 비용(pause manager 신규)은 **중단 사유가 아니다** — 중심 주장을 "확장이 자명하지 않음을 보이는 것"으로 재정의하고, 증거 사다리를 **3-a 실측 decode 프로파일(SM×batch×ctx) → S0′(예측기만 P_hyb/P_gen/P_gen+recal 교체) → S1(pause manager 구현) → 5-a → 5-b** 순서로 고정했다. 이 부기는 위 confound 목록·엔진 수정 필요 판정을 대체하지 않고 다음 단계의 좌표만 갱신한다.

15. ★★**(2026-10-02 신설, doc-steward — HE0 오염 감사 종합) HE0 범위 축소·E-1 cap 대조·재집계 결과 감사 — 사용자 결정 대기, 측정 결과 0건.** 사용자 문제제기("선행과 반대되는 결과가 설계 오염 아닌가")로 claims-auditor 논리 감사(`MIXED`)+result-analyst 정량 재집계(재구성 기반, 결과 감사 전)를 대조한 `workspace/engine-port/results/he0_contamination_2026-10-01/SYNTHESIS_2026-10-01.md`: **HE0 부호는 견고**(오염으로 안 뒤집힘), **headline은 크기·범위 과장**(legacy 효과 −2.7%<3% 게이트, 정본 술어 −19.9%는 metric cliff 증폭, bind+GATE는 d44 미도달[허수아비], TTFT 차이 95%+가 공유 대기열, §1-7/§1-10/§1-11/§1-17 서술 3건 형태 불일치). 신규 최대 후보: 버스트 prefill-ward 부호 충돌은 **running cap 48=mamba pool 48 포화 조건 한정 가능성** — **E-1(cap 48 vs 192 대조, GPU ≈10–20h)만이 가를 수 있다**(대여 GPU 확정 후 사전등록). 미해결 3건: C-1(자리 분해 잔차, r=0.96 상관까지만) · C-4(cap 구속 시간비 미집계) · job 856964 no-gate 붕괴의 클라이언트 아티팩트 vs 컨트롤러 귀속. **제안(사용자 결정)**: ①정본 §1-N 범위 축소 반영(등급 유지, 문구만 축소) ②정량 재집계의 claims-auditor 결과 감사 ③E-1 cap 대조 사전등록. 상세 `workspace/engine-port/results/he0_contamination_2026-10-01/{AUDIT_LOGIC_VERDICT,RESULT,SYNTHESIS}_2026-10-01.md`, `handoff-report/session_handoff_2026-10-02.md`.

16. ★★**(2026-10-04 신설, doc-steward — 위 15의 ③이 사전등록 단계로 진행) E-1 cap 대조 VESSL 사전등록 rev1 — 규칙층 `GO-with-caveats`, 블록 1 제출 전 사용자 결정 3건 대기.** `workspace/engine-port/results/e1_cap_vessl/{PREREG_E1_CAP_VESSL_2026-10-04.md, VERDICT_e1_cap_vessl_rules_rev1_2026-10-04.md}` — 死因 0(N1–N4 수치로 미성립), caveat E1C-1…9. **사용자 결정 대기(E1C-9, 블록 1 제출 전 동결 필수)**: (i) 블록 수(6 또는 4 — 4블록은 σ=0.075에서 UNRESOLVED ≈67%로 검출력 손실 크고, D arm 제거는 블록당 ≈0.45 GPU-h 절감이나 C-1 VESSL 입력·게이트 5 동적 기술 상실) (ii) D arm(FEAS 가드) 포함 여부 (iii) `BOOT_S`/`RUN_NEED_S` 追記 값. 블록 1 결과를 보고 이 셋을 바꾸면 등록 위반(E1C-9). 예산 3.05 GPU-h/Job(6블록 ≈18.3 GPU-h, 천장 33.33) — **사용자 승인·예산 확정 전 미제출**. ★어느 라벨이 나와도 KISTI HE0의 후보 (7) 판정은 바뀌지 않는다(E1C-1, "닫는다" 아님). 같은 세션에 **λ0 VESSL 재앵커**(위 rev86 배너, 위 §4 신규 행)와 **VESSL 실행 기반 완성**(B0–B5 PASS, §4 신규 행)도 함께 등재됐다 — 배관·λ0 재확인은 끝났고, 남은 것은 E-1의 이 세 결정과 예산, 그리고 λ0R-8(iii)(E2 sticky 대조)·게이트 #6(λ\*\_VESSL 정규화 격자) 둘 다 여전히 미실행이라는 사실이다. 새 성능 판정 0건. 상세 `PROJECT_STATUS.md` 최상단 배너(2026-10-04)·"다음 실험 gate" #18.
17. ★★**(2026-10-04 2차 신설, doc-steward — N4(D-SEM) 종결 등재, claims-auditor `handoff-report/VERDICT_n4_dsem_rules_2026-10-04.md`) SLO 용량·정상성은 N3로 재배정 / 16k–64k는 미측정 열린 항목.** N4는 anchor §8 사다리의 "3-b"를 "target D44 분할 arm의 처리율 포화 λ\*"로 한정했고, 그 정의 아래서 3-b가 함께 지던 역할 둘을 재배정했다: (i) **SLO 용량**(게이트 #6, A4 판정서 배정)과 (ii) **정상성**은 **N3로 재배정**한다. (iii) **8192 이외 입력 길이(16k–64k, anchor §7(a) 주 영역)의 처리 한계는 미측정 열린 항목**이다 — "8192 초과 처리 한계는 3-a·prefill 길이 격자로 흡수"는 범주 오류로 `REFUTED`(두 측정은 성분 측정이라 λ\*를 내지 못한다, `context_length=16384` 구성에서는 16k–32k 입력을 받을 수 없다). 65536 초과는 anchor §7(b)에 따라 범위 밖이다. 새 성능 판정 0건. 상세 `PROJECT_STATUS.md` "(d) 증거 사다리" 절 N4 追記, `reports/paper/EXPERIMENT_ROADMAP.md` 최상단 배너(2026-10-04 2차).

18. ★★**(2026-10-06 신설, doc-steward — E2 sticky 대조 VESSL 재실행 r2 결과 감사 등재; 위 §1 행 35와 짝) E2 트랙: 라벨 확보·집행 완료, 다음 gate는 N2(3-a) 사전등록.** Job `pdmux-e2-sticky-vessl-22c8c64-20261006020317`(20/20 boot, 컨테이너 1.953 h) 결과 감사 `workspace/engine-port/results/r2_eval/e2_sticky_vessl/VERDICT_result_e2_vessl_r2_2026-10-06.md` — 死因 0, 라벨 바이트 재현. 허용 문안·필수 병기·E2VR-1…8·금지 문안 16건은 §1 행 35에 문자 그대로 있다. **열린 것**: ①Q1(sticky의 D44 실현)은 `NOT-YET-SUPPORTED` — 확립하려면 a_r2 대체 셀(≥250 표본/seed·n≥4 seed)을 새로 사전등록하고 같은 Job·같은 GPU에서 측정(규칙층 감사 필요, 이번 등록은 고치지 않음). ②기전 분리(decode SM 108 유지 + drain 쌍만 제거)는 이 엔진이 지원하지 않아(교훈 88) 현재 처방 불가. ③E2VR-3(Job 축 σ)는 같은 셀을 Job ≥3·GPU ≥3에서 반복해야 하며 사용자 결정 사항. ④**N2(3-a) 사전등록이 E2VR-6 범위를 승계**한다(§1 행 35의 "가져갈 수 있는 것/없는 것"). ⑤λ0R-8(iii)(E2 sticky 대조)은 E2가 필요조건일 뿐이라 **여전히 열림**, 게이트 #6 불변. 새 성능 판정 0건·Claim D/E 등급 불변. ⑥`RESULT_e2_vessl_r2_2026-10-06.md`의 감사 대조 배너(금지 문안 저촉 문장 표시)가 문서 머리에 부착됐다. [★확인(2026-10-07): §9 대조는 이 배너로 이미 완료 — 열린 항목 아님.] ★기록: 1회차 중단 Job(`…20261004135228`)의 a_r4 d/OFF −29.25…−30.09%(4/4 음수)는 §9 허용 문안대로 병기만 하며 합산·재현 주장 금지. ★종료(2026-10-15, 사용자 결정·새 Job 없이): E2 r2 — 태그 `seal/e2-vessl-r2`, 게이트 #6 미닫힘, 결론 문장 불변.
19. ★★**(2026-10-06 신설, doc-steward) N3(게이트 #6 SLO 용량, shape B) — VESSL 2회 제출, 셀 측정 0, rev6 사용자 결정 대기.** ★**해소(2026-10-06 2차, rev89): rev6 성립(사용자 'a' 승인·델타 감사 `GO-with-caveats`)·3회차 완주 — 항목 20 참조; 아래 본문은 1차 시점 기록으로 보존.** **N3 현황(2026-10-06, 성능 판정 0건)**: 사전등록 rev5(엔진 루트 `os.path.abspath`, 델타 감사 `GO-with-caveats`·死因 0·N3C-23…27, 커밋 `5c58dbc`). shape B를 VESSL에 **2회 제출했으나 둘 다 셀 측정 0**이다. (1회차 `pdmux-n3-capacity-a4b0c2e-20261006064114`) exit 4 `ABORT_SELFTEST` — Job 레이아웃(`results/`→`/data/runs/<job>/results` 심볼릭 링크)에서 `Path(__file__).resolve()`가 엔진 루트를 클론 밖으로 풀어 `analyze.py` MISSING → rev5로 수리. (2회차 `pdmux-n3-capacity-79999aa-20261006081638`) exit 7 `ABORT_FLOOR`(floor bench 16/16 완료, TTFT p50 906.76 ms·p99 909.99 ms) — floor 판정 조건 (iii)가 입장 시점 `prefill_span_start` 라벨을 읽는데, 엔진 루프 순서(입장+시작 이벤트 기록 → 끝난 요청 제거 → stream 조정 → prefill 발사)상 그 라벨은 stream 조정 **전** 상태라 28 span 중 1건(warmup 4번째, bench 창 이전)이 (0,108)·`running_bs=1`로 찍혔다. 실현 분할은 (108,0)이었다(span_end stream 0, +15/+47 ms 스냅샷 stream 0, span 안 decode_iteration 0건). 직전 decode→prefill 간격 124.8 ms(정상 16–20 ms)는 스케줄러 정지로, cgroup CPU 쓰로틀이 후보이나 **미확정**. R3 arm identity는 이 라벨을 쓰지 않는다. 진단 전문 `workspace/engine-port/results/n3_capacity/SUBMISSIONS_2026-10-06.md`. **다음 = rev6**(floor 판정 입력을 실현 증거로: 각 span `prefill_span_end.stream_idx == 0` ∧ span 구간 안 decode_iteration 0건, 마지막 16 span은 `n_new==1`·`queue_len==0` 유지) — **사용자 결정 대기**, 승인되면 rev6 → claims-auditor 델타 감사 → 커밋 → dry-run → 새 job name 재제출(`RESUME_FROM` 금지). N3 shape A는 B 결과 감사 뒤 별도 승인. 근거 판정서 `workspace/engine-port/results/n3_capacity/VERDICT_n3_rev5_delta_2026-10-06.md`(rev5 델타 감사, `GO-with-caveats`). 게이트 #6은 **불변(미해소)**. 새 성능 판정 0건.
20. ★★**(2026-10-06 2차 신설, doc-steward — 위 §1 행 36과 짝) N3(게이트 #6 SLO 용량, shape B) 3회차 — 부분 측정, 열린 결정 4건.** Job `pdmux-n3-capacity-38ed3f4-20261006092813`(rev6 봉인 `38ed3f4`, 43/48 boot, 컨테이너 3.838 h, 死因 0, 라벨 바이트 재현 `CONFIRMED`) 결과 감사 `workspace/engine-port/results/n3_capacity/VERDICT_result_n3_B_r3_2026-10-06.md`. 허용 문안·필수 병기·N3VR-1…11·금지 문안 17항목은 §1 행 36에 문자 그대로 있다. **측정된 것**: k=3 `CAPACITY_BRACKETED_3` [0.15, 0.22)(요청 수 절벽·버스트 실현 조건부, N3VR-1·3), floor 0.905 s·T_3 = 2.715 s, F-B1·F-B2 `HELD`. **측정 못 한 것**: k=5/10(`UNRESOLVED_N_BELOW_4`, seed 4589 × 0.53–0.77 결측), `floor_tail`, shape A 전부. **게이트 #6은 닫히지 않는다**(부분 측정). **열린 결정(사용자, 처방 아님)**: (i) k=5/10 결측 4 unit(seed 4589 × 0.53·0.61·0.69·0.77) + `floor_tail`을 §8-4 재개 Job(`RESUME_FROM`)으로 채울지 / 새 Job 전체 재측정 / 보류 — 재개 규약상 가능 조건은 `UNITS.txt` 바이트 동일·등록 digest 동일·이 Job `T_K.json` 유효이나 이전 Job 디렉터리(`$DATA/runs/<job>/results/n3_capacity/n3b_<job>`) 보존은 **미확인**; 재개 셀은 다른 Job·GPU·시점이라 Job 혼합이 되므로 `RESUMED_UNITS.tsv`·노드 병기 의무(N3VR-6·E2VR-3), k=10 라벨은 재개 셀이 직접 정하고 k=5는 n 규칙만 충족시킨다 (ii) 예산 상수 재추정(unit overhead 121.0 s → 실측 중앙 170 s, bench 고정비 ≈20 s 누락) — 규칙 변경이므로 rev7 + 규칙층 델타 감사 필요(N3VR-4) (iii) shape A 착수 여부(B 결과 감사 뒤 별도 승인 — 이 감사는 완료됐으므로 지금 결정 가능) (iv) 델타 감사 W-5(마지막 16 span start ∈ [bench_start, bench_end] 대조, 입력 추가라 사용자 결정) 반영 여부. 참고(감사 §12, 처방 아님): k=3이 `CONFIRMED`가 되려면 같은 Job 안에서 0.10·0.15·0.22에 seed n ≥ 8 또는 셀당 ≥80요청/seed를 확보하는 새 사전등록 + 규칙층 감사가 필요하다. ★기록: rev6 floor 규칙은 첫 실가동에서 유효했으나 입장 라벨 경쟁은 드물지 않았다(N3VR-7). 새 성능 판정 0건·Claim D/E 등급 불변. **다음 gate = N2(3-a) 사전등록(E2VR-6 승계)은 불변.** 상세 `PROJECT_STATUS.md` 최상단 (a′)·"다음 실험 gate" #19. ★★**갱신(2026-10-08, rev91 — 4회차로 무엇이 바뀌었나)**: 위 열린 결정 (i) k=5/10 결측 채우기(재개 Job 대신 **새 Job 48 unit 전체 재측정**으로 해소 — 사용자 결정 2026-10-07 "권장 사항대로 진행"), (ii) 예산 상수 재추정(rev7로 반영, 델타 감사 `GO-with-caveats` N3C-34…41, 봉인 `93c3cca`), (iv) W-5(length 모드로 반영)는 **해소**됐다. 4회차 Job `pdmux-n3-capacity-93c3cca-20261007064124`(48/48 boot, 死因 0)는 k=3 [0.15, 0.22)·k=5 [0.45, 0.53)·k=10 [0.69, 0.77) 라벨을 냈으나 k=5/10 용량 셀은 `UNSTABLE`이라 크기 인용 불가, 관측자 `OBSERVER_FAIL`, 3회차 k=5/10은 계속 `UNRESOLVED_N_BELOW_4`(Job 혼합 금지)이며 게이트 #6은 닫히지 않는다 — 허용·금지 문안은 §1 행 37. **(iii) shape A 착수는 여전히 열린 사용자 결정.** 상세 항목 21.

21. ★★**(2026-10-08 신설, doc-steward — 위 §1 행 37과 짝) N3(게이트 #6 SLO 용량, shape B) 4회차 결과 감사의 확정 조건 — 처방 아님, 전부 사용자 결정 + 새 사전등록 + 규칙층 감사가 필요하다.** 결과 감사 `VERDICT_result_n3_B_r4_2026-10-08.md` §12: ① k=3 위치 — 같은 Job 안 0.15·0.22·0.30에 seed n ≥ 8 또는 셀당 ≥ 80요청/seed(0.22는 79/88 = 0.898로 1요청 차 실패, bootstrap [0.15, 0.30]; 어림 추가 12 unit ≈ 0.8 h, 다른 GPU면 N3VR-18 변동) ② k=10 창 의존 — 0.61·0.69·0.77에서 span 300 s 이상과 100 s를 같은 Job 안에 병치(N3VR-15) ③ Job 효과 σ_Job — 같은 등록으로 GPU가 다른 Job ≥ 3개에서 같은 셀, 또는 5-a는 모든 arm을 한 Job 안에(N3VR-17, 게이트 #262) ④ 관측자 — rate 0.30 ON/OFF 짝 n ≥ 8(+0.4% 해상, N3VR-12, 게이트 #263) ⑤ 입장 라벨 경쟁·단일 토큰 정지의 Job 의존 기전 — engine-porter 계측 과제(감사 범위 밖). 이들은 "해야 한다"가 아니라 "이 실험 전에는 해석이 `CONFIRMED`가 아니다"의 조건이다. **N2(3-a) 상태(2026-10-08)**: 사전등록 draft rev8까지 감사 8회·미봉인(체크포인트 `29916d4`), rev9 작성 중, 다음 gate = rev9 델타 감사 → 하네스 구현 → U-2 프로브 → post_probe_gate → 재승인 → 봉인(항목288, `PROJECT_STATUS.md` (b″)). 새 성능 판정 0건·Claim D/E·HE0·게이트 #6 불변. **[HISTORICAL — 2026-10-12 항목 22로 대체; 아래 `fcc0b9e`/`1037655`/"rev17 진행 중"은 이력]** ★★**갱신(2026-10-11, rev92 — N2(3-a) 현재 상태)**: 위 rev8/rev9 경로는 **대체**됐다(U-2 프로브→K 장치는 판정 경로에서 제외). 사용자 설계 결정(2026-10-08): 프로파일 Job 먼저·E-α (A′) K=(33,15)·D 민감도 부속 estimand. **규칙 봉인 `fcc0b9e`**(digest `fbb13b15fc63e595e7588eac64fcde71e1dd98d08e96595d46f88ad6b0889512`), Job-PROFILE 하네스 `1037655`(**미봉인**, 가짜 엔진 검증만), rev17(§18-2-c 규칙 재개봉 1회차) 진행 중·미커밋. 다음 gate = rev17 완성 → 규칙 델타 + 하네스층 감사 → 하네스 봉인 → Job-PROFILE dry-run → 사용자 승인. 항목289, `PROJECT_STATUS.md` (a‴). 새 성능 판정 0건·Claim D/E·HE0·게이트 #6 불변. ★종료(2026-10-15, 사용자 결정·새 Job 없이): N3 rev7 — 태그 `seal/n3-rev7`, 게이트 #6 미닫힘(부분 측정), 결론 문장 불변.

[HISTORICAL — 2026-10-13 항목 23으로 대체] 22. ★★**(2026-10-12 신설, doc-steward — N2(3-a) 현재 상태, §1에 판정 행 없음) 다음 gate = 두 번째 Job 결과 감사.** **사용자 결정(2026-10-11)**: N3 shape A 보류(N2 먼저); G-10 = VD 중단 시 그 boot만 종료하고 다음 boot 진행; CG 카나리아(H17-3) 채택; H17-4/5 미채택(N2C-79). **규칙 봉인 갱신**: rev17(§18-2-c 규칙 재개봉) 감사 `workspace/engine-port/results/n2_static_grid/VERDICT_n2_3a_rev17_delta_harness_2026-10-11.md`·`VERDICT_n2_3a_rev17_redelta_2026-10-11.md`(둘 다 `GO-with-caveats`, 死因 0) → 커밋 **`5e29990`, 규칙 봉인 digest `fc9e6404…`**(rev16 `fcc0b9e`/`fbb13b15…`는 **이력·superseded**); caveat N2C-76·78·79·80·81 등재, N2C-77 미등재. **하네스 봉인**: PROFILE `97a91b5`(harness_digest `89f975c5…`, `VERDICT_n2_3a_harness_profile_seal_2026-10-11.md`, N2C-82·83) → 첫 Job `pdmux-n2-static-grid-52a3b97-20261011182211` preflight exit 4·셀 0(**결과 아님**, N2C-85) → H17-10 → **재봉인 `a5de2d6`**(harness_digest `97334df9…`, `VERDICT_n2_3a_harness_h17_10_2026-10-12.md`, N2C-84~86); `97a91b5`는 superseded. Job-EA 하네스 봉인(scope EA)은 아직 없다. **Job 2건 상태**: ① `52a3b97…` 셀 0·결과 아님 ② `pdmux-n2-static-grid-a5de2d6-20261012021243` — 완주(exit 0, VESSL 컨테이너 3.801 h)했고 회수는 DONE+sha256 OK(커밋 `b184b10`)이며, **결과 감사 대기**다. 인프라: `7e43c61`(`vesslctl job logs` 진행 표시)·`dc59129`(리뷰 D1–D3/D7 수리: 3열 energy.csv 리더, `tee -p`, 로깅 노브 unset). Job `pdmux-n2-static-grid-a5de2d6-20261012021243`는 완주(exit 0, VESSL 컨테이너 3.801 h)했고 회수는 DONE+sha256 OK(커밋 `b184b10`)이며, **결과 감사 대기**다. **금지**: 러너 요약 수치(셀 통과 수, `OBSERVER_OK`, `NEG_CONTROL_HELD`, throttle 경고 등)를 정본·보고에 인용하지 않는다(재집계·결과 감사 전, 기계적 라벨조차 아직 `CONFIRMED` 아님). `PROFILE_PARTIAL`을 판정처럼 쓰지 않는다. 두 셀 (D34,b8,c2048)·(D34,b32,c512)의 `WINDOW_SHORT` 원인·throttle 영향·`SETTLE.txt` 0 값의 의미는 **미판정**이다. 블라인드 규칙: Job-PROFILE 동거 원자료로 κ를 분석하지 않는다. 직전 Job `pdmux-n2-static-grid-52a3b97-20261011182211`은 preflight exit 4·셀 0 — **결과 아님**(N2C-85), 하네스 근거로 인용하지 않는다. **다음 gate(2026-10-12, 이전 gate 순서를 대체)**: (1) 위 Job 결과 감사 — result-analyst 재집계 → claims-auditor 결과 감사(확인 대상: 두 셀 `WINDOW_SHORT` 원인, throttle 영향, `SETTLE.txt` 0 값; 블라인드 규칙 준수). (2) Job-EA 전 하드캡 재승인(E14-1)·Job-EA 하네스 구현(scope EA 봉인은 아직 없음)·하네스 실행 버그 D4·D5·D6(`n2_job.py` `stop()`의 죽은 서버 정리 생략, 셀 밖 SIGTERM 지연, 기동 `OSError`가 Job crash — 작업 검토[review-lead, 2026-10-12], 미발화·봉인 파일이라 **Job-EA 재개봉 회차로 이월**). 항목292, `PROJECT_STATUS.md` (a⁵). 새 성능 판정 0건·Claim D/E·HE0·게이트 #6 불변.

23. ★★**(2026-10-13 신설, doc-steward — 위 §1 행 38과 짝) N2(3-a) Job-EA 결과 감사 반영 — 다음 gate = 후속 측정 F-1…F-4(처방 아님, 전부 사용자 결정 대기).** Job `pdmux-n2-static-grid-7e09cc3-20261013022149`(규칙 봉인 rev18 `5ea2a60`/`56473d6f…`, 하네스 봉인 PROFILE+EA `7e09cc3`/`9257845f…`, exit 0, 1.893 h, 회수·결과 봉인 `49c933b`, 재집계 `074d1d5`, 결과 감사 `fa454c4`)의 판정·허용 문안·금지·caveat는 §1 행 38과 `PROJECT_STATUS.md` (a⁶). 후속 후보(판정서 §10): F-1 같은 boot 안 전력 정합 대조 arm(C_burn; 실현 조건 미확인) · F-2 `clocks.mem`·NVML 버퍼 SM 클럭 수집 확인 · F-3 운영 rate trace 부하 동거/단독 S-dev 비·cap 노출(N2C-107을 닫는 유일 경로, 별도 사전등록) · F-4 무관성은 b ∈ {1,48}, c 512, D24/34 확장 + 등록 동등성 라벨로만. VESSL 컨테이너는 `-pl`·`-lgc`·`-rgc` 불가(2026-10-07 실측). N2(3-a)는 미완결(N2C-10); Job-PROFILE 셀·boot 4추정량 산출 허용 여부는 사용자/claims-auditor 거버넌스 확인 사항(PREREG §7-3: EA 결과 봉인 뒤, 봉인·EA 결과 감사 완료, N2C-87·95·98 고려). 동거 관문은 철회(사용자 안 0, 2026-10-12). 새 성능·정책 판정 0건·Claim D/E·HE0·게이트 #6 불변. ★종료(2026-10-15, 사용자 결정·새 Job 없이): N2 rev18 — 태그 `seal/n2-3a-rev18`, 게이트 #6 미닫힘, F-1…F-4 후속은 새 캠페인으로만, 결론 문장 불변. 근거 `workspace/engine-port/results/handoff_review_2026-10-15/` CLOSURE.

---

## 6. Claim 등급 (A–G) — 정본 (2026-10-19 이관, 사용자 결정)

정본 위계 개정으로 `reports/paper/`(CLAIM_EVIDENCE_MATRIX·EXPERIMENT_ROADMAP·DOCUMENT_STATUS)는 동결 이력이 됐고, claim 등급의
정본은 이 절이다. 판정어는 `reports/paper/CLAIM_EVIDENCE_MATRIX.md:607-642`에서 그대로 옮겼으며 이관할 때 등급 변경은 0건이다.
각 claim의 근거·부족 증거·필요 실험 원문은 그 행에 있다. 이후 등급 변경은 `promote` 때 이 표에만 반영한다.
이 절을 파일 끝에 둔 것은 기존 줄 번호 인용(`CONSENSUS.md:NNNN`)을 깨지 않기 위해서다.

| Claim | 현재 판정 | 동결 원문 |
|---|---|---|
| A. hybrid 조성·ctx·부하에 따라 decode 수요가 변한다 | 부분 지지 (Stage 0 근거는 2026-07-28 철회) | MATRIX:609 |
| B. 층 단위 재구성은 ITL critical path와 CUDA Graph를 훼손한다 | 강한 지지, 현 구현 범위 한정 | MATRIX:610 |
| C. decode 굶김은 TTFT도 악화시킨다 | running-batch 경로 강함; KV 경로 부분 (cap 구속, prefill 입장 직렬 루프에서; 2026-10-29 범위 정정, 감사 r1 #7) | MATRIX:611 |
| D. 실행 상태 분리가 single-worker 결합을 줄인다 | 미검증 (control-plane 범위로 축소) | MATRIX:612-639 |
| E. hybrid 정보 decode floor가 generic/static보다 SLO goodput이 높다 | 미검증 핵심 가설 (anchor 주장 1) | MATRIX:640 |
| F. short-ctx conflict 영역에 동적 제어의 escape hatch가 있다 | 강한 지지(범위 한정) — CONFIRMED closure, scoped negative: escape hatch 없음 (2026-07-25) (SGLang 공개 PD-mux 루프의 static·split index 컨트롤러 기준; 2026-10-29 범위 정정, 감사 r1 #15) | MATRIX:641 |
| G. PD-mux 활성화 자체가 fused 대비 이득의 원인이다 | 부분 지지(모델·워크로드 한정); "SM 분할 자체" 형태는 NOT-YET-SUPPORTED (SGLang 공개 PD-mux 구현[lockstep 단일 프로세스 루프, budget 65536, 적체 영역[유도, phase0_c3; Zamba2 rate 6은 경계]] 한정, MuxWise 논문 시스템과 동일시 금지; 2026-10-29 범위 정정, 감사 r1 #4) | MATRIX:642 |

판정서 포인터(2026-10-19 promote, 등급 변경 0): Claim E — `workspace/engine-port/results/anchor_audit/VERDICT_claimE_first_arrow_2026-10-19.md`(미검증 유지, 연결 근거 부재 ≠ 반증); Claim G·headline 비중 — 사용자 결정 `.../anchor_audit/DECISION_headline_G_shapeC_2026-10-19.md`(결정이며 등급 근거 아님).

## 7. 방법론 추가 항목 (파일 끝 — 줄 번호 보존)

296. ★★(2026-10-19, M3 J1(N=1) 분석 감사 `workspace/engine-port/results/multigpu_verdicts/AUDIT_J1_N1_analysis_2026-10-19.md`, doc-steward 등재; §3 항목 295 다음) **HI 포화 rung의 토큰 합산 ITL p99로 arm 순서를 말하지 말라. achieved가 같은 rung에서 게이트 4 지표(요청 ITL p95 통과율)로 보라.** 과부하 확장 rung은 arm마다 achieved가 달라(fused 1.06–1.11 vs PD-mux 0.70–0.86) 처리율 비교가 부하 비교가 되고, 토큰 합산 p99는 prefill 멈춤 꼬리(≈ 입력 하나의 prefill 시간)를 그대로 싣는다. 같은 achieved의 LO rung에서는 요청 ITL p95 통과율이 fused_sym = PD-mux였다. 이 꼬리는 미조율 fused 노브(chunk 8192, mixed-chunk off) 효과일 수 있어 G0에 튜닝된 fused arm을 포함해야 한다.

## 8. 공시 추가 (2026-10-21 promote 4차 — telemetry 비대칭 감사 r1, 등급 변경 0; 기존 줄 번호 보존을 위해 파일 끝에 둔다)

근거: `workspace/engine-port/results/engine_gate_prep/AUDIT_telemetry_asymmetry_past_results_2026-10-21.md`(§1 판정, §3 인용 금지 문안, §6 후속 CPU 확인). 새 판정 0 · §6 claim 등급 변경 0.

- (i) **§1-38 N2 Job-EA**: 전 boot에서 telemetry(경로 + PHASE_EVENTS)가 켜진 대칭 설계라 라벨(`CONFIRMED(scoped)`)은 불변이다. 다만 ρ의 합성 성분 목록은 "동거 + 전력 한도 클럭 하락 + **부하 의존 관측자 비용(미분리)**"로 읽는다. "telemetry가 대칭이었으니 N2 ρ에는 관측자 성분이 없다"는 금지(감사 §3-6).
- (ii) **M3 J1(N=1)**: PD-mux arm만 telemetry 경로 ON, fused·fused_sym은 OFF(PHASE_EVENTS는 양쪽 unset)였다. 방향은 PD-mux 불리, 크기는 미측정. **A shape의 `G_sym ≈ 1`·`d44가 fused_sym보다 5.3% 낮다`는 "PD-mux arm에만 telemetry ON(분모 fused는 OFF, PD-mux 불리 방향, 크기 미측정)" 병기 없이 인용 금지.** B shape 부호는 견고(보정해도 G_sym 0.720→0.733). ★정정(2026-10-27, claims-auditor r1 `reports/hymux_review/MULTIGPU_EVIDENCE_REVIEW_2026-10-26.md` §2·§3): telemetry 비대칭이 **M3 J1뿐이라는 서술은 사실과 다르다** — rev12 J2·J4·J8(e559c64·213df1b·3167f74)도 PD-mux arm만 `PDMUX_TELEMETRY_PATH` ON(J8 DP `env.json` 확인)이었다. rev12 자료를 메인 비교에 섞으면 결정 22 위반. M3 J2·J4·J8 정지 서술: "2026-10-18 21:14:03Z ±40 ms 동시 종료, 경과 9.511–9.515 h, 주기 집행 9.5 h 상한·일괄 종료와 구분 불가, 원인 미확인"(J1은 8.60 h 완주; DP 라우팅 감사 r1 정정). 새 판정 0·§6 등급 변경 0.
- 불변 확인: P1-opint(+40.5/+185.8/+27.0%, §1-1)·HE0는 전 arm 텔레메트리 OFF — 이 축에서 불변(P1-opint agnostic arm 관측 비용 0은 아카이브 바이트로 확인, 감사 §6). CM-2 floor 불변.
- 관측자 효과 수치(분해 Job, agnostic·shape A·n=4): "`PDMUX_TELEMETRY_PATH`+`PDMUX_PHASE_EVENTS=1` 묶음은 OFF 대비 HI 셀 achieved를 ln −0.0172(−1.7%, t-CI [−2.5, −1.0]%) 낮췄다. 두 knob의 몫은 분리되지 않았다."(감사 §3-1 허용 대체 문안). "기존 telemetry는 PD-mux 처리율을 1.7% 낮춘다"·"과거 PD-mux 대 fused 결과는 비대칭 편향을 받았다"(일반형)·"관측자 비용은 −1.7%로 상한된다" 등은 감사 §3 목록대로 금지.
- 계측 정책(사용자 결정 22, 2026-10-21): 판정 측정은 전 arm 계측 OFF + Job 내 ON/OFF 짝 공시(보정 계수 아님). G0 PREREG에 헤드라인 셀 전 arm OFF·파생량 별도 boot 규칙을 넣는다(감사 §4(a)).

## 9. 공시 추가 (2026-10-27 promote 6차 — lockstep 진단·변화 trace·C 감사, 등급 변경 0; 기존 줄 번호 보존을 위해 파일 끝에 둔다)

근거: `workspace/engine-port/results/anchor_audit/VERDICT_lockstep_diag_claims_r1_2026-10-27.md`(P1–P5), `VERDICT_change_trace_validity_r1_2026-10-27.md`, `VERDICT_claimC_online_predictive_2026-10-27.md`. 새 판정 0 · §6 claim 등급 변경 0.

- **C2 p95/p99 인용 정지(P4)**: "C2 headline은 p50(2.36–2.91×)이며, 채택 집합의 >3×p50 간격 비중(≤1.2%)으로 보아 p50은 이 꼬리의 영향을 받지 않는다. C2 채택 집합의 p95/p99는 기원 미확정의 장꼬리(0.7–1.8 s 간격 포함)를 담고 있어 인용 정지한다." 근거 라벨은 "기원 미확정 장꼬리"이며 "정지 오염"은 NOT-YET-SUPPORTED. 금지: 판정서 P4 링크.
- **lockstep 진단**: VESSL·Nano 범위 기술값은 COSTMODEL CM-4(허용 문안 원문)에만 둔다. COMPARE 메모 §2.2 정정 배너(P3)는 반영 완료. 열린 구멍 = 동적 arm 전환 drain(`:1344`,`:1361`) 미측정; §1-34 `s ≤ 0.04 ms`는 이 경로로 옮겨 쓸 수 없다.
- **C(예측형 SM 배분) 미주장 감사 r1**: 상태 = "미검증·시험 가능"(기각 아님, offline 프로파일 최소-SM은 서빙 측정 0건). §6 등급 불변. 허용·금지 문안은 `VERDICT_claimC_online_predictive_2026-10-27.md` 링크.

## 10. 공시 추가 (2026-11-07 promote 8차 — 정책 캠페인·implfix 통합 측정·기준선 Phase A·stock_quick, 등급 변경 0; 기존 줄 번호 보존을 위해 파일 끝에 둔다)

근거: 아래 각 판정서(claims-auditor)와 결정 원문. 새 판정 0 · §6 claim 등급 변경 0 · §1 확정 행 추가 0. 결정(정책 43–58·60·61, impl 57–64i, 62, Phase B rev1–3.2, 2026-11-01 규약 개정)은 `PROJECT_STATUS.md` 최상단 8차 5줄에 원문 요지가 있다(결정은 판정이 아니다). 번호 충돌은 재번호하지 않고 impl 쪽 접미사 `i`를 정식 식별자로 쓴다(57·58도 겹침: 정책 57/58 대 impl 57/58). 아래 수치는 전부 기술값이며 금지 문안은 각 판정서 "금지 문안"·"인용 금지" 절을 링크로만 승계한다.

- **CAP1-R**(`workspace/engine-port/results/policy_cap1r/AUDIT_cap1r_result_r1_2026-10-29.md`): "λ*_W1=7.29491 req/s는 120요청(약 16 s) 셀의 버스트 용량이며 지속 용량이 아니다 … 이 크기의 셀에서 S1은 attainment 1.0인 셀에도 발화한다." D44·D64 동률의 argmax=44는 구현 순서의 결과(등록된 동률 규칙 아님, λ* 불변). throttle은 boot별 8.6–17.7%로 CAP1(2.4–4.4%)보다 높아 크기는 이 Job의 기판 상태에 묶인다. 진행 판정: CAP2·HE0·H-D GO-with-caveats.
- **CAP2·지속성**(`…/policy_cap2/AUDIT_cap2_sustain_result_r1_2026-10-29.md`): "λ*_W3=0.3375의 통과 여유는 1요청이며, floor를 평균으로 바꾸면(−3.4%) 0.225, 문턱 0.875에서는 0.50625(D24)로 바뀐다." W3 SLO 2814.84 ms는 문서 표본에 종속. H-D 보류 근거는 "지속 과부하 퇴화 위험"까지 지지(W3 비중 수치는 증거 초과). ★정오(2026-11-02, `…/policy_cap2/RECHECK_sustain_throughput_2026-11-02.md`, result-analyst 재집계 — 감사 r1 (3)과 그 파생 서술은 **철회**, 원문은 보존): "지속 완료율 ≈3.0 req/s·마지막 완료 1405–1475 s"는 `audit_r1_sus.py:16`이 `sent_s`를 두 번 더한 단위 오류다. 올바른 값은 7.29 req/s 과부하의 포화 완료율 5.06–5.34 req/s(마지막 완료 820–865 s; goodput 아님, SLO 지속 용량은 이 데이터로 정해지지 않음). "7.29는 600 s 비지속"은 유효(attainment 첫 60 s 창 뒤 0). "LO 2.74는 지속 완료율의 0.9배"는 정의 A에서 0.51–0.54배, "버스트 대 지속 2.4배"는 약 1.4배.
- **TUNE**(`…/policy_tune/AUDIT_tune_result_r1_2026-10-29.md`): 선택 `dyn_a4_w3` CONFIRMED(최고 goodput 구성이 아니며 이름 순 깨기는 봉인 코드에만 있음). 허용: "이 셀에서 앵커 4 구성은 FEAS 혼잡 가드에 의해 D44에 머물렀다." EVAL을 HE0 정책 판정으로 돌리는 것은 NO-GO(dyn ≡ D44, 라벨 퇴화), "전환이 많을수록 goodput이 낮다"는 NOT-YET-SUPPORTED. 사용자 결정 58(정책)이 범위를 "HE0 라벨 없음"으로 축소했다.
- **VESSL OFF 참조 범위 정오**(2026-11-01, PREREG STOCK-BASE 부록 D, engine-porter 코드 판독·GPU 미측정): VESSL의 fused/OFF 참조는 "손대지 않은 SGLang"이 아니라 "수정 트리·플래그 OFF"이며 `causal_conv1d_triton.py` int64 캐스트 2곳이 OFF에서도 발화한다(컴파일된 커널이 다름, 성능 영향 미측정).
- **implfix 통합 정책 측정**(`implfix:workspace/engine-port/results/policy_implfix/RESULT_policy_implfix_2026-11-01.md` + `…/AUDIT_result_policy_implfix_r1_2026-11-01.md`, 커밋 `96793350`; 엔진 digest `0a5d9c3c` 플래그 OFF·Job 4개는 GPU가 달라 합산 안 함): (1) 박자 셀 판정 쌍 **UNTESTED_REMAINS**(+4.4% [−0.6, +9.5], 구간이 UNRESOLVED_INTERVAL) — 봉인 PC 축약(`pc_reduce`·`dose_reduce`)이 boot 전체 텔레메트리(warmup·가드 프로브 prefill 포함)를 읽은 **하네스 결함**이라 PC 라벨은 등록 부하의 영역을 직접 재지 않았다("박자 영역 실현/미실현"의 측정 근거 인용 금지; §1-3 "미시험" 불변). (2) E1+E2 묶음 **ON_BELOW_REF = 부호만**(이 Job·W1 EVAL 셀·과부하 HI 구간; LO 동일; −4%는 크기로 인용·"수정이 성능을 해친다"로 일반화 금지). (3) 동적 OFF 대 static EQUIV = 미전환(switch 0, D44 100%) 같은 분할 null이며 동적 제어 시험이 아니다. (4) E3 EQUIV는 물리 handoff 수 미관측의 기술값(E3 상태 UNRESOLVED 유지). (5) D\* 사전 예측 채점: **E-1…E-5 HIT, E-6·E-7 MISS, E-8 점추정 MISS**(D64/D44 HI 점추정 0.983, paired 95% CI [0.937, 1.028] n=4 미분해) — 범위 문구 원문: "D\* E-1…E-8의 HIT/MISS는 봉인 대상(EVAL, digest 65cbb49d)이 아니라 이 Job(0a5d9c3c) 플래그 OFF 대체물에 대한 채점이다." (6) CM-2 "γ 1.3–1.7배 과소예측"과 CM-4 "OFF 두 모드" 서술은 **철회**(감사 REFUTED: chunk 단위 실측/예측 중앙 PM5 1.017·0.988). 방법론 교훈 후보(번호 부여 보류): 계측 boot 축약은 부하 창으로 제한하고 warmup·프로브 혼입 변이 테스트를 둔다.
- **기준선 Phase A**(`…/stock_baseline/RESULT_stock_baseline_phaseA_2026-11-01.md`, 감사 r1 GO-with-edits, 재계산 일치): 허용 "이 원자료를 같은 추출기로 다시 계산하면 원문 §3.1과 일치한다"·"KISTI Granite stock SGLang(in2000)에서 prefill 정지는 decode step 약 15개분이었다(r_ser p50, HOLB, 기술값)". Nano r_ser 예보는 측정값처럼 인용 금지.
- **stock_quick**(`…/stock_quick/RESULT_stock_quick_2026-11-02.md`, 결과 감사 r1: A·B PLAUSIBLE 조건부, C 앞 문장 OVERBROAD 삭제; 봉인 밖·n=2·다른 Job/GPU·기술값, Phase B와 섞지 않음): SG ITL p95는 W1 도착률과 거의 무관하게 약 65 ms(토큰 ITL 이봉, 위쪽 모드 약 64 ms)로 60 ms 문턱 절벽 위에 있다(측정 아티팩트 아님; 80 ms는 사후 문턱). 정지 묶음이 입장당 약 1회로 prefill·decode 직렬화와 정합하나 overlap과 prefill 중 원인은 미분리. W3 등록 술어(요청 ITL p95 ≤ 60 ms)에서 SG는 0.1–0.3375 구간에서 1–4요청 차로 잡음과 구분되지 않고 0.506·0.759에서만 뚜렷하다. 승계: "구성 묶음 대 기본값 비교이며 PD-mux 단독 효과도 static PD-mux 최적도 아니다." §1-1·§6 Claim G와 모순 아님, 등급 변경 근거 아님. `sq_maxitl.py` 사후 정지 지표는 미감사라 미반영.
- **미반영(감사 필요)** — (Phase B 결과 문서는 9차에서 반영: 아래 §11), cap·mem 메모(2026-11-07), HyMux 구조 검증·학회 검토, 수식 선행연구 검토, SLO attainment 조사, `sq_maxitl.py`: `tracks/main.md` "감사 필요(미반영)".

## 11. 공시 추가 (2026-11-07 promote 9차 — Phase B 기본 서빙 구조 기준선 결과 감사 r1, 등급 변경 0; 기존 줄 번호 보존을 위해 파일 끝에 둔다)

근거: 판정서 `workspace/engine-port/results/stock_baseline/AUDIT_result_phaseB_claims_r1_2026-11-07.md`(claims-auditor, GO-with-edits, 허용 문안 A1–A11)와 수치 재계산 `workspace/engine-port/results/stock_baseline/AUDIT_result_phaseB_recompute_r1_2026-11-07.md`(result-analyst: headline 수치 전부 ≤1% 일치, 사다리 attainment 124칸 불일치 0). 교정 커밋 `c945e428`. 새 판정 0 · §6 claim 등급 변경 0 · §1 확정 행 추가 0. 아래는 판정서 허용 문안이며 금지 문안은 판정서 각 절 "인용 금지"를 링크로만 승계한다. A2는 병합 메모에 따라 "512–1024토큰 약 51 ms" 수치를 옮기지 않는다.

- **§1-24 관계(공시)**: §1-24 "VESSL·Nano 미관측"은 불변이다. 아래 A1–A3은 §1-24와 **다른 모양의 정지**(짧은 프롬프트에도 도착마다 생기는 상수항, piecewise CUDA graph OFF 구성)가 VESSL·Nano에서 관측됐다는 별도 공시이며, §1-24를 덮어쓰거나 §1-1 "기전 귀속 미확립" 칸을 채우지 않는다(기판·모델·대조·워크로드·정지 모양이 달라 KISTI 8월 PD-mux 우위와 연결하지 않는다).
- **정지 관측(A1·A2·A3·A7)**: (A1) "VESSL A100·Nano·W1 ShareGPT에서, piecewise CUDA graph를 끈 SGLang v0.5.10 기본 구성(이미지 py3.14 제약; upstream 기본은 ON)의 토큰 ITL은 이봉이었다 — 기본 step 약 21 ms(5.5 req/s)와 요청 도착 1건당 약 1회 생기는 간극 약 64 ms. 이 관찰은 서로 다른 세 Job·GPU에서 재현됐다(기술값, rung당 n=2)." (A2) "짧은 프롬프트(≤512토큰)에서 간극 길이는 '기본 step + 약 42 ms'로, 프롬프트 길이에 거의 무관한 상수항이 지배했다(1 run에서 유도 — ≤1024토큰 상수항 약 42 ms, 1024토큰 초과에서는 길이 의존 정지가 추가). 상수항의 원인(eager prefill 발행·동기화 대기·기타 host 작업)은 측정되지 않았다." (A3) "요청 내부 ITL p95 술어에서는 요청당 간극 비율이 5%를 넘으면 요청 ITL p95가 간극 길이와 같아지므로, 간극 길이 약 64 ms가 60 ms SLO 바로 위에 있다는 사실이 SG 계열 attainment를 결정한다(ITL 축 metric cliff)." (A7) "이 이미지(py3.14)에서 SGLang v0.5.10은 NemotronH의 piecewise CUDA graph로 부팅되지 않았다(`typing.Union` AttributeError, 2회째 관찰). 따라서 이 캠페인의 SGLang 계열 prefill은 전부 eager다."
- **A4·진단(A5·A6)**: (A4) "SG 계열의 버스트 용량은 등록 격자 5.516 req/s 이상에 없었고, 사후 추가한 아래쪽 사다리의 한 rung만 통과했다. 이 통과는 ITL 축 절벽 위이고 두 GPU의 점을 합친 값이므로 용량 크기로 인용하지 않는다." (A5) "진단 boot(n=1, 5.516 req/s, seed 201)에서 PD-mux D44 구성의 argv·env·트리를 유지한 채 `--enable-pdmux`와 PD-mux config만 빼자 요청 ITL p95 중앙이 약 69 ms로 돌아오고 attainment가 0.19였다(첫 번째 Job의 PD-mux ON 45 ms·1.00은 다른 GPU). 같은 진단에서 overlap OFF·chunked prefill 끔·mem 0.6+mamba 48은 SLO 위 간극을 없애지 못했다(chunk·mem 두 변형은 이 trace·부하에서 처치가 발화하지 않는 조건)." (A6) "PD-mux 구성에서도 도착당 간극은 남아 있으며(약 45 ms), PD-mux가 바꾼 것은 간극의 유무가 아니라 길이(SLO 60 ms의 위→아래)다. `--enable-pdmux`는 이벤트 루프·SM 분할·split-prefill·stream별 graph를 함께 바꾸므로, 이 차이를 '동시 실행' 하나로 귀속하지 않는다."
- **규칙 출력(A8·A9)**: (A8) "같은 Job(GPU bc0be109)의 120요청 버스트 사다리에서 봉인 규칙 출력은 vLLM 0.31.0 8.389146, PD-mux D44 구성 묶음 7.29491 req/s였다(rung당 seed 2, 격자 간격 1.15배). PD-mux 값이 이전 VESSL 캠페인(CAP1-R)과 같은 것은 격자 승계 때문이며 기판 동일성 근거가 아니다." (A9) "600 s 안정성 규칙(E2E ≤ 60 s 완료 ≥ 0.95 ∧ TTFT 중앙 증가 ≤ 2배; SLO goodput 용량 아님)에서 두 arm 모두 격자 {1.0, 0.8, 0.5}×버스트 중 0.5× 점만 통과했다(seed 1·boot 1). 실제 경계는 PD-mux (3.65, 5.84), vLLM (4.19, 6.71) req/s 구간 안이며 격자로 정해지지 않는다. 0.8× 과부하 점의 포화 완료 처리율은 PD-mux 묶음 약 5.15, vLLM 약 6.5 req/s였다(n=1, throttle 15–24%, 기술값)."
- **패치 트리 OFF(A10)·사전 예측(A11)**: (A10) "수정 트리·플래그 OFF와 손대지 않은 트리의 SGLang 기본 구성은 버스트 사다리(rung 간격 1.15배, rung당 seed 2, 두 GPU)에서 같은 rung에서 끊겼고 토큰 ITL 분포도 거의 겹쳤다. 이는 Q8 판정이 아니며, 15% 미만의 차이와 커널 수준 차이(causal_conv1d int64)를 배제하지 않는다." (A11) "사전등록 예측 P-1(SG 버스트 λ\* ∈ [6, 10])과 P-2(vLLM/SG ∈ [0.8, 1.25])는 MISS다 — 첫 번째 Job 사다리에서 SG λ\*가 등록 격자 최저 5.516 미만으로 확정되어 두 띠 모두 밖이다(봉인 스코어러는 이 경우 None을 내는 결함이 있었다). 예측의 기전 전제(짧은 프롬프트 정지는 SLO 아래, 요청당 정지 노출 약 1%)가 raw와 어긋났다." — 사전 예측 MISS는 claim 등급이 아니다(§6 불변).
- **병합 메모 범위(재계산)**: "ITL SLO +10% → 0.93–0.95"는 seed 선택 범위(s202 0.483)이고, B3은 chunk −1이 mem 자동값(0.836→0.686)을 함께 바꿔 단일 변수가 아니며, PD-mux 0.5× 지속 run의 실제 도착률은 3.43(명목 −6%, 판정 불변).
- **인용 금지(링크만)**: `workspace/engine-port/results/stock_baseline/AUDIT_result_phaseB_claims_r1_2026-11-07.md` 각 절 "인용 금지" · 정본에 올리지 않은 것 — SG 버스트 용량 수치, 엔진 간 용량 비·순서, Q8 판정, "CAP1-R 재현", 지속 대 버스트 비, 정지 원인 귀속, 8월 §1-1 기전 연결.

## 12. 공시 추가 (2026-11-10 promote 10차 — 미감사 문서 감사 r1 4건·opchar 동기화 감사·결정 2026-11-09/10, 등급 변경 0; 기존 줄 번호 보존을 위해 파일 끝에 둔다)

- 허용 문안과 금지 목록의 원문은 `reports/audit/2026-11-08_unaudited_r1/AUDIT_*_r1_2026-11-08.md` 4건과 `workspace/engine-port/results/opchar/AUDIT_sync_green_graph_2026-11-03.md`; 요약은 `PROJECT_STATUS.md` 파일 끝 10차 6줄. 모두 GO-with-edits, 死因 0, §1/§2/§6 모순 없음.
- 공시: (a) D\* 대조는 사후 재현이고 예측 시험은 R Job 채점뿐 — §6 C의 "미검증·시험 가능" 불변 (b) F2·F4·F6 루프 구조는 SGLang 원본의 것이라 프로젝트 선택이 아님 — §6 G의 "공개 PD-mux 루프 범위" 불변 (c) cap 48은 최초 도입 시 근거 기록 없음, 통제 상수 역할 (d) green stream graph replay 뒤 device sync 조기 반환은 서빙 수치와 무관(범위 한정).
- 결정(2026-11-09/10: 비교 기준선 SG chunk·SG mixed·vLLM 모두 기준선·주 비교 SG mixed, 측정 순서, 상한·트래픽 측정 추가, a31 대조, arXiv 요약 출력 조건)은 판정이 아니며 §6 등급을 바꾸지 않는다. 원문 `tracks/main.md`(git 이력)·`reports/motivation_gap_2026-11-09/`.

## 13. 공시 추가 (2026-11-19 promote 12차 — 결정 2026-11-16~18 5건·감사 3건[span별 SM 반응 재집계 r1·고정 배치·D\* r1 hold-out], 등급 변경 0; 기존 줄 번호 보존을 위해 파일 끝에 둔다)

- §1 새 확정 결론 없음 · §2 철회 신규 항목 없음(아래 (a)는 r1 식의 한 항 철회이지 §2 claim 철회가 아님) · §6 등급 변경 0. 요약은 `PROJECT_STATUS.md` 파일 끝 12차 6줄, 진척은 `COSTMODEL.md` CM-1·CM-2·CM-6.
- 공시: (a) D\* r1 hold-out: 사전등록 §7에 따라 r1의 동거 decode 간격 항(W1·prefill eager·budget 65536 셀 적용) 철회, '모델별 best static을 고르는 모형'은 닫지 않음(결정 2026-11-18) — §6 C·E의 "미검증·시험 가능" 불변, 운영 기본값 근거 아님(PREREG §0) (b) span별 SM 반응 재집계: "74 SM 위 공통 포화" REFUTED, 층 종류 차이 4% 이내는 이 셀(Nano·32k 한 요청·2층 span·eager) 한정 PLAUSIBLE, "이득 상한 약 0.2%"는 계열 상한으로 NOT-YET-SUPPORTED — §1-3 층 경계 SM 전환 계열 死(범위 정정 2026-10-29)를 바꾸지 않고 decode 쪽 경로는 미측정 (c) 고정 배치: 해석식 하한 위반 0셀(자명에 가까움), 배치 기울기 방향 PLAUSIBLE·state 귀속 NOT-YET-SUPPORTED, 불일치 4셀 '대표값 없음'.
- 판정서 원문(허용 문장·금지 문안 링크): `workspace/engine-port/results/costmodel_holdout_runs/pdmux-costmodel-holdout-407332a-20261117100702/analysis/AUDIT_dstar_r1_holdout_2026-11-18.html` · `workspace/engine-port/results/motivation_cap_runs/rounds_capfb_2026-11-17/AUDIT_cap_fixed_batch_2026-11-17.html` · span 재집계 감사는 판정서 파일 없음(원문 = `tracks/main.md` git 이력 2026-11-16 3차). 미반영: 조성별 기울기 표(사후·미감사).
- 결정(2026-11-16~18)은 판정이 아니며 §6 등급을 바꾸지 않는다. 원문 `tracks/main.md`(git 이력).
- (2026-11-20 promote 13차) 결정 1건(A4를 W1에서 접음·static 분할 논의를 "D34 이상 슬롯 상한 무차별·D16·D24 ITL 구속"까지로 종결, 2026-11-18 "논의 계속" 결정 대체)은 작업 범위 결정이며 §1 행 추가 없음·§2 철회 없음·§6 등급 변경 0. 근거 대조는 사후·미감사·인용 불가. 요약 `PROJECT_STATUS.md` 파일 끝 13차.
