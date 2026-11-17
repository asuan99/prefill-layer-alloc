# 사전등록 rev0 (미봉인) — D\* 모형 r1 hold-out: 짧은 대화 워크로드의 일정 도착률 사다리, static 분할 5개, 2026-11-17

> **봉인 상태: 미봉인 rev0.** 측정 0, 판정 0, 제출 0. 하네스 감사 1회(기술 측정 규약) 뒤 수리 → 봉인 → `ch_digest.py make`로 `HARNESS_DIGEST.txt` 생성 → dry-run → 사용자 승인 → 제출 순서다.
> 지위: 사용자 결정 2026-11-16 4차(static SM 분할 비용 모형은 모델별 best static을 고르는 모형으로 닫는다)와 2026-11-17("진행": hold-out 셀 = 짧은 대화 워크로드의 일정 도착률 사다리)의 실행 문서. **기술 측정**이다 — 정책 비교·우열 판정이 없고, 사전 예측의 항목별 HIT/MISS만 낸다.
> 수치 라벨: [모델](`dstar_model_r1.py` 출력) · [유도] · [코드] · [결정](사용자, 날짜) · [제안] · [사후 재현](예측 아님).
> 하네스 = `ch_spec.py`·`ch_runner.py`·`ch_analyze.py`·`ch_digest.py`, Job = `ch_job.sh`. 부팅·부하 생성·셀 실행·좋은 요청 판정은 봉인된 `../cap_char/policy_harness`(지문 `59765ae8…`)를 import로 쓰고 그 파일은 고치지 않는다.

## 0. 무엇을 하고 하지 않는가

**한다**: VESSL A100 1장에서 Nemotron-Nano-9B-v2를 공개 PD-mux 루프의 static 분할 D ∈ {16, 24, 34, 44, 64}(비sticky)로 부팅하고, 짧은 대화 워크로드(W1: ShareGPT 길이 풀, 출력 길이 고정)를 **일정한 Poisson 도착률**로 150초씩 넣어 분할별 용량 구간을 잰다. 그 구간을 측정 전에 커밋한 예측 파일(`reports/cost_model/dstar/r1/holdout_w1_predictions.json`, 커밋 `92c35729`, sha256 `a9c3fa28…`)의 r1·r0 예측 구간과 항목별로 대조한다.

**하지 않는다**: 동적 정책 비교, PD-mux 대 다른 엔진 우열, hybrid 고유성 주장, 다른 모델·GPU·워크로드로의 일반화, 간섭 크기의 전력 분리, 이전 캠페인(CAP1·CAP1-R·CAP2·R Job) 수치와의 합산. 용량의 절대값을 "지속 용량"으로 인용하지 않는다(셀 150초).

## 1. 오염 공시 (인용 시 필수)

- r1 식은 r0 채점(R Job)과 그 Job의 요청별 token 간격 원자료를 **본 뒤** 작성했다. r1과 CAP1·CAP1-R·CAP2·R Job의 대조는 전부 [사후 재현]이다.
- W1 워크로드 자체(길이 풀, SLO, 분할 격자, 엔진 구성)는 이미 본 것이다. 처음인 것은 **분할별 일정 도착률 지속 측정**이다. 기존 W1 자료는 120요청 버스트 셀(CAP1·CAP1-R), 번갈이 trace(R Job·EVAL), 600초 지속 3점(D44·D64 일부)뿐이다.
- 기존 자료로 이 질문에 답할 수 있는가: 없다(확인 경로 `policy_cap1r/RESULT_cap1r_2026-10-29.md`, `policy_cap2/`, implfix `policy_implfix/RESULT_policy_implfix_2026-11-01.md`). 버스트·과부하에서는 prefill이 묶여 처리돼 r1의 새 항(동거 중 decode 간격 = max(decode step, span 시간))이 걸리는 조건과 다르다.
- 사다리 격자와 분할별 단 범위는 r0·r1 예측값을 보고 정했다(두 예측 구간과 그 위아래 최소 1단을 포함).

## 2. 선행 조건

| # | 조건 | 상태 |
|---|---|---|
| Q-1 | 예측 파일 커밋(측정 전) | 충족 — `92c35729`, sha256 `a9c3fa28…`, `ch_analyze.py`가 다른 바이트를 거부 [코드] |
| Q-2 | 엔진 = 비용 항·CAP 캠페인의 엔진(지문 `65cbb49d…`) | **제출 커밋 제약** — main HEAD의 엔진 트리는 `f8c4145b`(11-01)·`c317dc13`(11-10)의 기본 OFF 관측 코드로 지문이 다르다. Job은 지문이 다르면 rc 13으로 끝난다 [코드]. 제출은 엔진 트리가 `65cbb49d`인 마지막 커밋 `992ff8e8`(= `f8c4145b`의 부모) 위에 이 하네스만 얹은 branch에서 한다(§8) |
| Q-3 | W1 길이 풀 = r1 입력과 같은 풀 | `w1_lengths.json` sha256 `f3bd82bc…`(CAP1-R·CAP2와 동일)을 등록, 다르면 서버 시작 전 rc 13 [코드] |
| Q-4 | 하네스 GPU 완주 기록 | **없음** — 새 래퍼의 첫 GPU 실행이 본 측정이다. 부팅·부하 생성·셀 실행 코드는 CAP1-R·CAP2에서 완주한 봉인 코드 그대로다. 새 코드는 계획 생성, 셀 벽시계 안전장치, boot 재시도뿐 |
| Q-5 | 하네스 감사 1회 | 미실시 |
| Q-6 | 제출 시 지문 고정 | `PDMUX_HOLDOUT_SEALED=1` 없이는 시작하지 않고, 봉인 시 이 하네스 지문 + policy harness 지문을 모두 검사한다 [코드] |

## 3. 고정 조건 [코드]

- 엔진·부팅: SGLang v0.5.10 + PD-mux 패치(엔진 지문 `65cbb49d…`), 이미지 `sglang-runtime@sha256:1e0d335b…`(CAP1-R과 동일), Nano-9B-v2-Base 실가중치, flashinfer, cudagraph ON, cap 48, mem 0.6, split 예산 65536, 문맥 20480, `PDMUX_R2_POLICY=fixed`·`PDMUX_R2_FIXED_DSM=D`, sticky 없음(결정 49). 부팅 인자에 `--disable-piecewise-cuda-graph`가 있어 prefill은 eager이고 decode CUDA graph만 ON이다(비용 항 캠페인과 같은 구성; piecewise ON 구성은 2026-11-16 사용자 결정으로 확인하지 않음 — 범위 공시).
- 계측: PHASE_EVENTS·telemetry·probe 전부 OFF(봉인 runner의 env 허용 목록).
- boot마다 60초 warm-up(버림) + 정확성 검사(고정 길이 출력이 요청 길이와 같아야 함).
- 같은 (도착률, seed)의 요청 열은 모든 분할에서 같다(봉인 `cap_trace`, 시험 확인).

## 4. 변인과 셀

| 요인 | 값 |
|---|---|
| 분할 D | 16, 24, 34, 44, 64 (분할당 boot 1개, boot 순서는 Job seed로 섞음) |
| 도착률 사다리 | 1.8 × 1.15^k, k = 0…9 → 1.80, 2.07, 2.38, 2.74, 3.15, 3.62, 4.16, 4.79, 5.51, 6.33 req/s |
| 분할별 단 | D16: k 0–5 (6단) · D24: k 3–8 (6단) · D34·D44·D64: k 3–9 (7단) = 33단 |
| seed | 301, 302, 303, 304 (EVAL 1–8·TUNE 101–102·CAP 201–202와 겹치지 않음) |
| 셀 | 도착 n = round(도착률 × 150)건(약 150초), 셀 순서는 boot 안에서 섞음. 132셀, 요청 78,372건 |

- 셀은 모든 스트림이 끝날 때까지 기다린 뒤 다음 셀을 시작한다(다음 셀이 빈 서버에서 시작).
- 안전장치: 마지막 도착 + 600초에도 끝나지 않은 셀은 끊고 그 셀의 모든 요청을 실패(`CELL_WALL_TIMEOUT`)로 기록한 뒤 boot를 다시 시작한다. boot당 시도 2회. 끝내 못 채운 셀이 있으면 Job rc 17.

## 5. 측정량과 등록 규칙

- **좋은 요청** = 오류 없음 ∧ TTFT ≤ 3000 ms ∧ 요청 내부 token ITL p95 ≤ 60 ms ∧ 완료 시각 ≤ 그 셀의 마지막 도착 + 120초(drain 규칙).
- **단의 달성률** = 4 seed 합산 good ÷ 전체 요청. 통과 = 0.90 이상.
- **용량 구간** = [첫 실패 단 아래의 최고 통과 단, 첫 실패 단). 라벨: `BRACKETED` · `NO_FAIL`(전 단 통과, 위로 열림) · `NO_PASS`(최저 단 실패, 아래로 열림) · `NONMONOTONE`(첫 실패 위에 통과 단이 있음, 구간은 첫 실패 기준) · `INCOMPLETE`(등록 셀 누락, 채점 제외).
- 열린 구간은 한쪽 경계만 준다. 경계로 가를 수 없는 항목은 `UNDECIDED_OPEN`이고 HIT으로 세지 않는다.
- 병기(기술값): 분할·단별 TTFT·ITL p50/p95/p99, 시스템 안 평균 요청 수(도착→완료), 60 ms 초과 step 비율, 실패 사유별 비율(ITL / TTFT / 둘 다 / drain / 오류), 셀 창의 전력 한도 노출·SM 클럭·전력(clk), 끊긴 셀·boot 재시도 수. static arm이라 `switch_count` = 0.

## 6. 사전 예측과 채점 항목

예측 구간(사다리 위, 하단 단의 번호 k) — 예측 파일 그대로:

| D | r1 용량 [모델] (ρ 1.13/1.16/1.19) | r1 구간 (k) | r1 구속 | r0 용량 [모델] | r0 구간 (k) |
|---|---|---|---|---|---|
| 16 | 2.45 / 2.30 / 2.23 | [2.07, 2.38) (1) | ITL | 1.92 | [1.80, 2.07) (0) |
| 24 | 3.84 / 3.72 / 3.66 | [3.62, 4.16) (5) | ITL | 3.58 | [3.15, 3.62) (4) |
| 34 | 4.31 / 4.29 / 4.27 | [4.16, 4.79) (6) | ITL | 4.86 | [4.79, 5.51) (7) |
| 44 | 4.12 / 4.11 / 4.10 | [3.62, 4.16) (5) | ITL | 5.03 | [4.79, 5.51) (7) |
| 64 | 3.36 / 3.36 / 3.36 | [3.15, 3.62) (4) | ITL | 5.30 | [4.79, 5.51) (7) |

채점(항목별 HIT / MISS / `UNDECIDED_OPEN` / `NOT_SCORED`만, 종합 판정 없음):

| ID | 항목 | r1 | r0 |
|---|---|---|---|
| H-1 | 분할별 실측 구간의 하단 단이 예측 구간의 하단 단과 ±1단 이내 | 위 표 | 위 표 |
| H-2 | D64 구간이 D34 구간보다 엄격히 아래 | 성립 예측 | 반대(D64 ≥ D34) 예측 |
| H-3 | 첫 실패 단의 주 실패 사유(ITL 실패 요청 비율 대 TTFT·drain 실패 요청 비율) | 전 분할 ITL | D16·D24 ITL, D34·D44·D64 TTFT(슬롯 포화가 대기 증가로 나타남) |
| H-4 | D16 < D24 < D34 (구간 하단 단 기준) | 성립 예측 | 성립 예측 |
| H-5 | r1이 고른 분할 D34의 실측 용량이 실측 최선 분할의 한 단 이내 | 성립 예측 | — |

- 허용 폭 ±1단(15%)은 모형 오차로 둔 값이다 [제안]. r1의 D34·D44는 서로 한 단 차이라 H-1만으로는 둘의 순서를 가르지 못한다.
- 가장 판별력이 큰 항목은 H-2다. r1과 r0가 반대로 예측하고 구간이 3단 떨어져 있다.

## 7. 결과별 다음 행동 (접는 기준, 실행 전 기재)

| 결과 | 다음 행동 |
|---|---|
| H-5 HIT | Nano·A100·공개 루프·이 워크로드 범위에서 "모형이 고른 static 분할이 실측 최선의 한 단 이내"로 닫는다. result-analyst 분석("cost model 기여" 절) → claims-auditor 1회 |
| H-2 MISS | r1의 lockstep 간격 항을 철회하고 prefill 묶음 처리(A4)를 원인으로 재검토한다. 새 식은 새 사전 예측 없이는 인용하지 않는다 |
| H-2 HIT · H-5 MISS | 간격 항은 유지, 크기 오차(ρ 띠·도착 1건당 느린 step 수)를 다시 본다 |
| 구간 미확정(`NO_FAIL`/`NO_PASS`/`INCOMPLETE`)이 H-2 또는 H-5를 막음 | 사다리 범위 문제로 공시하고 사용자 결정으로 넘긴다(자동 재실행 없음) |
| 전 분할 3% 미만 차이로 구분 불가 | 구간이 같은 단이면 "고원"으로 기술하고 순서를 주장하지 않는다 |

## 8. 실행 계획

- **Job 1개**, GPU 1장(`resourcespec-a100x1`). 한 비교의 arm(분할 5개)이 한 Job 안에 있다.
- 시간 [유도, `ch_spec.time_model()`; 입력은 예측 용량이며 측정값 아님]: 셀 493분(도착 330분 + drain·여유) + boot 5개 × 8분 = **약 533분(8.9시간)**. hard cap 660분(×1.24, Job 스스로 집행). 서빙 구간이 Job 벽시계의 약 92%, 도착이 진행 중인 구간이 약 62%.
- ★6시간 원칙 초과: 비용 항 캠페인의 "Job ≤ 360분" 원칙을 넘는다. 줄이는 방법은 seed 2개씩 Job 2개로 나누는 것인데, 그러면 단의 달성률을 서로 다른 GPU의 Job에 걸쳐 합산하게 된다("Job 간 수치를 합치지 않는다"와 충돌). 한 Job 유지가 이 문서의 등록값이고, 분할 여부는 사용자 결정이다.
- 제출 커밋: `992ff8e8` 위에 이 하네스 디렉터리와 시험만 얹은 branch(worktree `~/Experiments/KISTI/prefill-layer-alloc-holdout`, branch `holdout-dstar-r1`). main에서 제출하면 Q-2로 rc 13이다.
- 명령(봉인·승인 뒤, 그 worktree에서):
  `PDMUX_VESSL_ENV=<main>/workspace/engine-port/scripts/vessl/vessl.env bash workspace/engine-port/scripts/vessl/launch.sh --campaign costmodel_holdout --target workspace/engine-port/results/costmodel_holdout/ch_job.sh --env PDMUX_HOLDOUT_SEALED=1`
- 회수: main에서 `scripts/vessl/fetch.sh costmodel_holdout <job_name>` → `results/costmodel_holdout_runs/<job_name>/raw` → `ch_analyze.py --raw … --predictions reports/cost_model/dstar/r1/holdout_w1_predictions.json --clk raw/clk/<job_name>.csv --out …`.
- 기대값(제출 보고에 쓸 것): r1이 맞으면 D64의 첫 실패가 3.62에서 ITL 사유로 나오고 D34가 4.16을 통과한다. r0가 맞으면 D64가 4.79까지 통과하고 실패 사유가 TTFT다. 둘 다 아니면(예: 전 분할이 5.51까지 통과) 두 식 모두 용량을 과소 예측한 것이고 묶음 처리 효과가 일정 도착률에서도 크다는 뜻이다.

## 9. 알려진 한계

1. 셀 150초는 지속 용량이 아니다. 요청 수명(수 초–수십 초)의 여러 배지만 600초 안정성 규칙과 다르다.
2. 단의 seed 4개는 한 boot 안에서 돈다. boot 간 변동은 분할과 교락된다(분할당 boot 1개 — CAP 계열과 같은 설계).
3. 한 Job = GPU 1대. 다른 GPU에서의 반복은 없다.
4. 동거 구간은 전력 한도 상태일 가능성이 높다(T3: 96–100%). 용량은 전력 한도를 포함한 총효과다(clk 병기).
5. drain 규칙의 120초와 안전장치의 600초는 다르다. 120초는 분석 규칙이고, 실행은 다음 셀의 초기 상태를 비우기 위해 끝까지 기다린다.
6. `in_system_mean`은 도착→완료 기준이라 대기·prefill 시간을 포함한다(decode 배치 크기 그 자체가 아니다).

## cost model 기여 (예정)

- CM-6·CM-1: static 분할별 일정 도착률 용량의 첫 직접 측정. D\* r1의 ITL 통과 비율·lockstep 간격 항의 예측 시험(H-2).
- 정본 수식 §8 "lockstep·동기화" 칸(iteration = max(T_dec·ρ, T_span))의 서빙 근거 후보.
