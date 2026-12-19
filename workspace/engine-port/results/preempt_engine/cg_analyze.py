#!/usr/bin/env python3
"""Analyzer of the cost-formula-protection GPU gate Job, PREREG_COSTGATE_GATE rev1.1 (2026-12-19) + harness audits r1 / r2 conditions + analyzer audit r1 repairs and user decisions U1-U6 (2026-12-19).
Sealed 2026-12-19 (CG_HARNESS_SHA256), not yet run on GPU raw data (none exists).  CPU only, stdlib only.  Reads a fetched raw dir (layout of cg_runner.py), writes JSON.
Investment gate, not a serving result: nothing here is a serving gain, an arm comparison label or a sign of FP1 - FN in serving.

  cg_analyze.py analyze --raw RAW --out DIR [--q10 Q10.json]
     DIR/selection.json        variant selection (C1a / C1b) from realization only -- written (and its sha256 printed) BEFORE any output comparison runs
     DIR/rs_distribution.json  RS r_sim units (input of results/preempt_sim/cg_q10_replay.py)
     DIR/CG_RESULT.json        every label, descriptive values, sec 8 branch actions, caveats; its first line field is the registered sentence

LABELS COME ONLY FROM THE REGISTERED INTERVAL RULES BELOW.  Point estimates are written next to their interval as descriptive values and never make a label.

Quantile rule (PREREG sec 4, serve_chunk_time.py convention): q(p) = sorted x [min(n - 1, floor(p * n))]; median = q(0.5); bootstrap interval = [q(0.025), q(0.975)] of the replicate values.
3-way rule (interval [lo, hi], threshold c): hi <= c -> OK_FOR_MARGIN; lo > c -> MARGIN_TOO_SMALL; otherwise UNRESOLVED; the minimum-unit rule (INSUFFICIENT) comes first.

---- POSSIBLE RESULTS -> LABEL (registered, PREREG sec 4 / 5 / 9 / 0-r2; copied here before any code) ----------------------------------------
Q1 (RS r_k = (dt - c0) / (F(o+n) - F(o)), pooled median, unit = request, cluster bootstrap 10,000, seed 20261218, c = 1.10; secondary label, the branch is Q10)
   N_R < 100                -> INSUFFICIENT (no interval reported as a label input)
   hi <= 1.10               -> OK_FOR_MARGIN
   lo > 1.10                -> MARGIN_TOO_SMALL
   lo <= 1.10 < hi          -> UNRESOLVED
Q2 (per length L in {32768, 49152, 65536}: R_L = sum_{k < last}(dt_k - c0) / F(o_last), mean over prompts, t interval df = n - 1 (registered 11 for n = 12), c = 1.10)
   valid prompts < 8 -> INSUFFICIENT; else the 3-way rule.  Combined: any MARGIN_TOO_SMALL -> MARGIN_TOO_SMALL; else any UNRESOLVED or INSUFFICIENT -> UNRESOLVED
   (only INSUFFICIENT -> INSUFFICIENT); all three OK -> OK_FOR_MARGIN.
Q3 (CN r_k, pooled median, unit = request (R) / prompt (L first chunk), cluster bootstrap 10,000, seed 20261219, c = 1.05)
   units < 30 -> INSUFFICIENT; else the 3-way rule.  Q3 != OK_FOR_MARGIN -> Q1 / Q2 carry "계측 대조 미통과(Q3=...)" and no sec 8 action is automatic.
Q4, Q5: no label (descriptive).
Q6 (per field n_running / ctx / chunk_left: agreement rate p over determinable iterations, Wilson 95 %, c = 0.99)
   determinable < 381 -> INCONCLUSIVE;  lo >= 0.99 -> PASS;  hi < 0.99 -> FAIL;  otherwise INCONCLUSIVE.   Overall: all three PASS -> PASS; any FAIL -> FAIL; else INCONCLUSIVE.
   chunk_left only: the log-line join is unverified (line stamps inside the joined iteration interval in < 99 % of the time-checked lines, or none checked) -> INCONCLUSIVE(LOG_JOIN)
   whatever the Wilson label, FAIL included (analyzer audit r1 MINOR: a wrong join can make FAIL as well as PASS).  Population = R window cells only (U4).
Q7 (per cell)  Concurrent parks (U1, replaces the max_parked counter, which the K = 1 engine cannot raise above 1): events in file order; a park while another park has neither a
               resume nor an abort_parked of its rid yet = a violation.
               C1b (U3): trials with problems are excluded from realization and from violations (as in C1c / C2a / C3-C4; listed, their errors reach Q9).  A violation of
               {parks >= 2, a concurrent park (U1), some request incomplete} in ANY variant / trial -> FAIL (a trial with 0 parks is "not realized", never FAIL); else the FIRST
               variant (registered order) with refuse(why=max_parked) in >= 2 of its clean trials -> PASS; no such variant -> INCONCLUSIVE(NOT_REALIZED).
               C1c (FP1) / C2a (FN): any contradiction between a gate=true record and the behaviour (server log / events) -> FAIL; no gate-on iteration -> INCONCLUSIVE(NOT_ENGAGED); else PASS.
                 FN also: a #new-seq 1 line of a gate-on iteration with #new-token > the record's chunk_left is a contradiction (independent of cost.chunk_rid).
               C3 vs C4: every signature-equal pair over all variants / trials compared (outputs of the compared requests + park / resume kind sequence); one difference -> FAIL;
                 else a program with 0 signature-equal pairs, or with >= 1 pair whose compared outputs are not all stored ("output not compared", M-4) -> INCONCLUSIVE; else PASS.
                 Compared requests = every non-decoder request of the trial except c1a S1 (the runner does not store its ids: disclosed); decoders end by a timed abort.
                 Signature-mismatched pairs and their park / resume sequence differences are descriptive values (U2).
                 A stored output whose length != the record's n_tokens (ids arrived only in part) is "output not compared" (analyzer audit r2 N-3), never bit-compared.
               R: a concurrent park (U1) in any R boot -> FAIL; else 0 R boots or 0 parks over the R boots -> INCONCLUSIVE(NOT_REALIZED) (analyzer audit r2 N-4: a PASS
                 there would be vacuous; the R park count is written); else PASS.
Q8 (C1a)       REF_solo (L, S2) not bit-equal over its 3 repeats -> INCONCLUSIVE(BASELINE_UNSTABLE) (never FAIL);
               any valid-signature TEST of ANY variant whose L / S2 token ids differ from REF_solo, or valid TESTs of one signature within a variant not bit-equal -> FAIL;
               PASS only on the first variant (registered order) with >= 3 valid TESTs of one signature, which are bit-equal; no such variant -> INCONCLUSIVE(NOT_REALIZED).
Q9             any boot run of any Job (isolated / failed / re-run included) with a server error, leak string, invalid boot (cudagraph / facts), mode mismatch, dead server,
               a request error (error and not aborted_at_drain) in ANY cell, window cells included (M-1), cost / iter_sync events contradicting the boot echo, or an R14 progress
               violation -> FAIL; else PASS.
               R14 (DESIGN_kpark_engine sec R14, M-2), judged on every boot whose echo has iter_sync (R, C1, L, M1, M0), on iterations k with iter_sync(k) and iter_sync(k + 1):
                 (a) parked_rid != None, n_running == 0, chunk_rid None and no other rid in iter_comp(k) -> the parked rid must be in iter_comp(k);
                 (b) parked_rid != None -> iter_comp(k) non-empty or n_running > 0 (some request progresses).
                 (iter_sync is written at the end of hook 1: chunk_rid / parked_rid / n_running are the state after the hook-1 park / forced resume.)  Boots without iter_sync
                 (C2, C3, C4, AB_OFF) are listed as "not judgeable" -- R14 is not checked there.
                 Disclosed (analyzer audit r2 N-5): a violation of (a) is also a violation of (b) ((a) has no independent power; the count of iterations meeting the premise of
                 (a) is written); "progresses" = the rid is in iter_comp(k) (comp membership only), its extend > 0 is not checked.
Q10 (computed by cg_q10_replay.py from DIR/rs_distribution.json; merged here)  N_R < 100 -> INSUFFICIENT;  lo > 0 -> FP1_ABOVE;  hi < 0 -> FP1_BELOW;  else UNRESOLVED.
               Merged only when input_sha256 = this rs_distribution.json, registered_reps is True, seed 20261218, windows = the 16 TUNE windows, kinds (parked, yield),
               arms (K1, FN kpark) and script_sha256 = the cg_q10_replay.py next to this analyzer (M-6), and raw_inputs_sha256 = the registered Job 3 idle.json sha256 pair
               (Q10_RAW_INPUTS_SHA256 = results/preempt_sim/HARNESS_DIGEST_PREEMPT_SIM.txt "raw"; None refused; analyzer audit r2 N-2); otherwise the merge is refused.
Q11 (f_i over valid probes c <= 1024, nr >= 1, realized groups; stratified (group x c) bootstrap 10,000; [Lu, Uu] = union of pooled-median, pooled-mean and the 5 nr-layer median
     intervals (seeds 20261219 and 20261219 + nr))   valid probes < 100 -> INSUFFICIENT;  (Uu - Lu) / 2 <= 0.1 -> F_PRECISE;  else F_IMPRECISE.
Q12            server error / exception / boot failure of any M1 boot run -> FAIL;  no realized mixing (J-2) -> INCONCLUSIVE(NOT_REALIZED);  D_M1 = 0 -> PASS;
               else D_M1 - D_M0 paired request bootstrap 10,000, seed 20261220: hi <= 0 -> PASS; lo > 0 -> MIXED_WORSE; otherwise UNRESOLVED.
               NOT_REALIZED = J-2 not realized on the M1 scene, or no M1 group realized by J-2 (registered sentence).  Q12 = PASS / UNRESOLVED -> the result first line carries
               "Q12 = ...: 출력이 같다는 확인이 아니다(46요청, 한 장면)." (PREREG sec 7).  M0 scene request errors are flagged (they raise D_M0; Q9 FAILs on them).
               A request whose stored output length != its n_tokens in M1, M0 or any REF_solo repeat is "output not compared" (analyzer audit r2 N-3): left out of D_M1 / D_M0
               and listed (output_not_compared).
Q5 (descriptive, no label): (a) TTFT ratio on / off; (b) new-request r_c0 by the serve_chunk_time.py rev2 method on BOTH cells (U5); (c) counts.
Seal self-check (analyzer audit r2, optional item): when results/preempt_engine/CG_HARNESS_SHA256 exists, every listed file is re-hashed (engine-port relative); a mismatch, or the
  analyzer / Q10 replay not listed, refuses the analysis; no file -> seal_check.status = "UNSEALED" in CG_RESULT.json.

---- REGISTERED CONVENTIONS USED (PREREG 0-r2 / harness audits) ----------------------------------------------------------------------------------
Clock (B-2): offset of a boot run = median of (wall - t) over its boot / park / resume / gate events; engine time t -> wall t + offset.  Client perf ns -> wall through the cell's
  (perf_ns, wall_s) pair.  Iteration k client interval = [t_sync(k), t_sync(k+1)] + offset.  delta = 69 ms (scoring TPOT, fixed): a request whose first or last token receive
  time lies in [a - delta, b + delta] makes iteration k undeterminable for n_running / ctx.  Both mappings are reported (engine perf_counter and client perf_counter_ns are
  the same monotonic clock on one host: their difference is the consistency check, harness audit r1 condition 1).
Iteration join (condition 4): iter_sync and iter_comp by (boot run, iter); decode-only = no iter_comp or comp == [].  dt_k = t_sync(k+1) - t_sync(k); a missing pair is
  excluded and counted, never chosen by value.
Server log (local SGLang v0.5.10 source, read 2026-12-19): "[YYYY-MM-DD HH:MM:SS.mmm] Prefill batch [N], #new-seq: a, #new-token: b, #cached-token: c, ..., #running-req: r,
  #queue-req: q, ..." (observability/scheduler_metrics_mixin.py:386-395, SGLANG_LOG_MS=1 / SGLANG_LOG_FORWARD_ITERS=1 / TZ=UTC from pf_spec.LOG_ENV), written after the forward
  (scheduler_output_processor_mixin.py:328, called after run_batch which does forward_ct += 1, scheduler.py:2667), printing forward_ct + 1 -> N = (forward_ct at hook 1 / 6) + 2
  (LOG_FWD_OFFSET).  The stamp is truncated to ms; a line belongs to iteration k by time when its stamp is in [t_sync(k), t_sync(k+1)) + offset.
Estimation reads DONE cells only (cg_runner.cell_is_done); Q9 / Q12 FAIL read every boot run (boots/*, RUN_DONE boot_runs_all, origin_jobs/*).
"""
from __future__ import annotations

import argparse
import ast
import bisect
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
import cg_spec as S  # noqa: E402
import cg_runner as CR  # noqa: E402  (cell_is_done / range_sha: the runner's own definitions, imported)

# ---------------------------------------------------------------- registered constants ---------------------------------------------------------
FIRST_LINE = "Q10 예보 = UNRESOLVED. 이 Job은 FP1 − FN을 주 짝으로 올릴 가능성이 낮다."
B_BOOT = 10_000
SEED_Q1, SEED_Q3, SEED_Q4, SEED_Q11, SEED_Q12 = 20261218, 20261219, 20261220, 20261219, 20261220
P_LO, P_HI = 0.025, 0.975
C_Q1, C_Q2, C_Q3, C_Q6 = 1.10, 1.10, 1.05, 0.99
MIN_NR, MIN_L_PROMPTS, MIN_CN, MIN_Q6, MIN_Q11 = 100, 8, 30, 381, 100
MIN_RS_N = 2048                     # RS chunk n >= 2048 (and CN length >= 2048)
DELTA_S = 0.069                     # B-2: fixed at the seal (scoring TPOT 69.03 ms rounded as registered "69 ms")
Z95 = 1.959963984540054
F_HALF = 0.1                        # Q11 F_PRECISE half width; sec 8-3 grid step
GRID_STEP = 0.1
F_DEFAULT_RANGE = (0.75, 1.25)      # sec 8-3 Q11 INSUFFICIENT row
Q11_C_MAX = 1024
Q11_NEIGH = 20                      # decode-only iterations within +-20 iterations
Q11_MIN_DEC = 3
LOG_FWD_OFFSET = 2                  # prefill line number = forward_ct at the hook + 2 (see the docstring)
OFFSET_EVENTS = ("boot", "park", "resume", "gate")
Q10_KINDS = ("parked", "yield")     # PREREG sec 4 Q10: kind parked, and "RB / RY use the same distribution"; trivial x 1
Q10_SEED, Q10_ARMS = 20261218, ("K1", "FN kpark")
Q10_WINDOWS = (1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31)   # posthoc_engine_retune.TUNE (a test checks the equality)
Q10_LABELS = ("FP1_ABOVE", "FP1_BELOW", "UNRESOLVED", "INSUFFICIENT")
Q10_SCRIPT = HERE.parent / "preempt_sim" / "cg_q10_replay.py"
# analyzer audit r2 N-2: the git-ignored Job 3 idle.json files the replay reads, registered in results/preempt_sim/HARNESS_DIGEST_PREEMPT_SIM.txt "raw" (a test checks the equality)
Q10_RAW_INPUTS_SHA256 = {
    "pdmux-preempt-e23051b-20261203084911/PF_n_on_b0/idle.json": "16c8797e3d9e4b4de8f0bb5aa2db183152a720b22858d60f1c51bb30cd42d041",
    "pdmux-preempt-e23051b-20261203084911/PF_n_on_b1/idle.json": "843b25403aa4adefced310c4a47fac7ea7af2f2fe704ca3a54893f3c4f776fd9",
}
ENG_ROOT = HERE.parent.parent                       # workspace/engine-port: the working directory of the seal list (CG_HARNESS_SHA256)
SEAL_FILE = HERE / "CG_HARNESS_SHA256"
C34_NOT_STORED = {("c1a", "S1")}    # the runner keeps no ids for c1a S1 (harness choice): never an output-compared request, disclosed
SCT_SEED, SCT_B = 20261217, 2000    # Q5 (b): serve_chunk_time.py rev2 bootstrap over distinct L (2,000 draws, seed 20261217)
Q4_BINS = (("0-1", 0, 2), ("2-3", 2, 4), ("4-7", 4, 8), ("8+", 8, 10 ** 9))   # offset // 8192 in [lo, hi)
CHUNK = S.EXPECT_BOOT.get("chunked_prefill_size", 8192)
C1A_L_EXT, C1A_S2_EXT = 6144, 2048
CAVEATS = {
    "R_Q10": [
        "설계 감사 C1: 4절 시험 통과는 엔진 식이 시뮬레이터 식을 옮겨 적은 것과 같다는 뜻이다(같은 규칙 문서의 두 구현). 식이 실제 스케줄러 상태를 맞게 읽는다거나 서빙 처리 시간을 맞게 예측한다는 뜻이 아니다.",
        "r1 C3′: 시뮬레이터의 FP1 − FN 이득은 재개 덩어리 시간을 식 그대로 둔 값이다. 이전 서빙 32행의 1.13은 시작 위치를 0으로 둔 분모의 값이며 시뮬레이터 단위로는 중앙 1.07이다. 경험 분포를 넣은 재생은 +1.0 [−0.6, 2.5] %p다([유도], 감사 scratch). 시뮬레이터 값을 서빙 비교의 기대 부호나 검출력의 효과 크기로 인용하지 않는다.",
        "r1 G-a: R·L 칸의 시간은 ITER_SYNC로 직렬화된 반복 시간이다. 동기화 없는 서빙의 재개 덩어리 시간이 아니며, Q5는 창 2개의 기술값이다.",
        "r1 G-c: 재개 덩어리 분포는 Mooncake conversation 홀수 창, 0.6 λsat, FP1 한 정책, 한 노드의 값이다. RB·RY와 꼬리(p95)에는 라벨이 없다.",
        "r2 R-1: Q10은 ITER_SYNC로 직렬화된 재개 반복 시간 분포를 재개 덩어리에만 곱한 재생이다. 새 요청 덩어리에는 같은 직렬화 몫을 곱하지 않아 FP1에 불리하게 기울 수 있고, 예보상 결과는 UNRESOLVED다. Q10 라벨은 서빙 FP1 − FN의 부호가 아니다.",
    ],
    "L_Q2": ["r1 G-b: Q2는 무부하 단독 요청의 32k–64k prefill로, 식 적합 자료(PF_ladder)와 같은 조건이다. 부하 하 32k 이상 prefill이 식 안이라는 뜻이 아니다."],
    "M_Q11_Q12": [
        "M-a: M 칸의 f는 ITER_SYNC로 직렬화된 닫힌 배치의 값이다.",
        "M-b: Q12 PASS는 출력이 같다는 뜻이 아니다. 46요청, 한 장면.",
        "M-c: f는 decoder 수·덩어리 크기·문맥을 합친 측정이고, 집단마다 반복은 하나다. 시뮬레이터의 상수 f 모형이 이 변화를 담는다는 근거가 아니며, 재등록 라벨은 합집합 구간 전체에서 같을 때만 선다.",
    ],
    "C_closed": [
        "C1b의 refuse 실현은 식 시간 [유도]에서만 예보됐다. 실제 반복이 식보다 약 9.7 % 이상 길면 C1(비용 θ_p)에서 네 변형 모두 NOT_REALIZED이고, 그때 Q7-C1b는 INCONCLUSIVE, §8-4로 G6 제출 금지다.",
        "Q8·Q7-C1b의 PASS 라벨은 실현 순서로 정한 한 변형의 것이다. 나머지 변형은 FAIL 증거로만 쓰인다.",
        "C1b는 PG 칸 K1과 같은 칸이 아니다(S2 2048 변형이 우선).",
        "C3 대 C4 PASS는 서명이 같은 짝의 출력과 정지 reason이 같다는 뜻이다. COST_LOG가 정지·재개 궤적을 바꾸지 않았다는 뜻이 아니다.",
    ],
    "handed_to_G6_prereg": ["설계 감사 C5(FP1−FN이 정지 가능·θ_g B 분기·θ_p 식 셋을 함께 바꿈)는 G6 PREREG로 넘긴다."],
}
NOT_MEASURED = [
    "FP1 대 FN, FN 대 N3의 서빙 이득·부호 (이 Job의 결과는 비교의 기대 부호도 비교 라벨도 아니다)",
    "동기화 없는 서빙의 재개 덩어리 시간 (R 칸은 ITER_SYNC로 직렬화된 반복)",
    "재개 덩어리 시간 꼬리(p95)와 1.10 초과 비율의 라벨 (기술값만)",
    "1.13(이전 32행)의 원인 귀속 (Q4는 시작 위치 구간별 짝지은 차이만)",
    "식의 decode 항 s·TPOT 절벽·토큰 1 실패의 서빙 크기",
    "다른 부하·다른 모델·다른 GPU·TP>1·K>1·FP4",
    "기존 기법 기준선과의 비교 결과 (M 칸은 f만 잰다)",
]

# ---------------------------------------------------------------- statistics -----------------------------------------------------------------
def q(xs, p):
    """q(p) = sorted x [min(n - 1, floor(p n))] (serve_chunk_time.py convention).  None for an empty list."""
    s = sorted(xs)
    if not s:
        return None
    return s[min(len(s) - 1, int(math.floor(p * len(s))))]


def median(xs):
    return q(xs, 0.5)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def three_way(lo, hi, c, ok="OK_FOR_MARGIN", bad="MARGIN_TOO_SMALL"):
    """hi <= c -> ok; lo > c -> bad; else UNRESOLVED (boundary: hi == c is ok, lo == c is UNRESOLVED)."""
    if hi <= c:
        return ok
    if lo > c:
        return bad
    return "UNRESOLVED"


def cluster_boot(units, stat, B=B_BOOT, seed=SEED_Q1):
    """Units = list of value lists (one per independent unit).  Each replicate draws len(units) units with replacement and applies stat to the pooled values.
    -> [q(0.025), q(0.975)] of the replicates."""
    rng = random.Random(seed)
    n = len(units)
    reps = []
    for _ in range(B):
        pool = []
        for _k in range(n):
            pool.extend(units[rng.randrange(n)])
        reps.append(stat(pool))
    return [q(reps, P_LO), q(reps, P_HI)]


def wilson(k, n, z=Z95):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def wilson_label(k, n):
    """Q6: n < 381 -> INCONCLUSIVE; lo >= 0.99 PASS; hi < 0.99 FAIL; else INCONCLUSIVE."""
    lo, hi = wilson(k, n)
    if n < MIN_Q6:
        return "INCONCLUSIVE", [lo, hi]
    if lo >= C_Q6:
        return "PASS", [lo, hi]
    if hi < C_Q6:
        return "FAIL", [lo, hi]
    return "INCONCLUSIVE", [lo, hi]


def _betacf(a, b, x):
    """Continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    """Student t CDF (exact, stdlib only)."""
    x = df / (df + t * t)
    tail = 0.5 * betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def t_quantile(p, df):
    """Student t quantile by bisection on t_cdf (|error| < 1e-10); replaces the df <= 15 table (analyzer audit r1 MINOR, KeyError beyond 15)."""
    if not 0.5 <= p < 1.0:
        raise ValueError("t_quantile: 0.5 <= p < 1")
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def t_interval(xs):
    n = len(xs)
    m = mean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    t = t_quantile(P_HI, n - 1)
    h = t * sd / math.sqrt(n)
    return m, [m - h, m + h], sd


def grid(lo, hi, step=GRID_STEP):
    """Points lo, lo + step, ... (< hi) plus hi itself: the sec 8-3 grid covering [lo, hi] with both ends."""
    pts, i = [], 0
    while lo + i * step < hi - 1e-12:
        pts.append(round(lo + i * step, 12))
        i += 1
    pts.append(round(hi, 12))
    return pts


# ---------------------------------------------------------------- raw I/O -------------------------------------------------------------------
def read_json(p):
    return json.loads(Path(p).read_text())


def read_gz_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    with gzip.open(p, "rt") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def read_range_lines(path, a, b):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "rb") as fh:
        fh.seek(a)
        blob = fh.read(max(0, b - a))
    return blob.decode(errors="replace").splitlines()


_LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?[^\]]*\] Prefill batch(?: \[(\d+)\])?, (.*)$")
_NUM = {k: re.compile(r"#%s: (\d+)" % k) for k in ("new-seq", "new-token", "cached-token", "running-req", "queue-req")}


def parse_prefill_lines(lines):
    """Prefill lines -> [{wall, fwd, new_seq, new_token, cached, running, queue}] (format: module docstring)."""
    out = []
    for ln in lines:
        m = _LINE.search(ln)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() + (float(m.group(2)) if m.group(2) else 0.0)
        rest = m.group(4)
        row = {"wall": t, "fwd": int(m.group(3)) if m.group(3) else None}
        for k, rx in _NUM.items():
            mm = rx.search(rest)
            row[k.replace("-", "_")] = int(mm.group(1)) if mm else None
        out.append(row)
    return out


class Boot:
    """One boot run directory: every complete event line, the iteration table, the clock offset, the prefill log lines."""

    def __init__(self, bdir: Path):
        self.dir = Path(bdir)
        self.events = []
        p = self.dir / "preempt_events.jsonl"
        if p.exists():
            for ln in p.read_text(errors="replace").splitlines():
                ln = ln.strip()
                if ln:
                    try:
                        self.events.append(json.loads(ln))
                    except ValueError:
                        pass
        self.sync, self.comp = {}, {}
        self.dup_sync = self.dup_comp = 0
        for e in self.events:
            if e.get("ev") == "iter_sync":
                if e["iter"] in self.sync:
                    self.dup_sync += 1
                    continue
                self.sync[e["iter"]] = e
            elif e.get("ev") == "iter_comp":
                if e["iter"] in self.comp:
                    self.dup_comp += 1
                    continue
                self.comp[e["iter"]] = e
        offs = [e["wall"] - e["t"] for e in self.events if e.get("ev") in OFFSET_EVENTS and e.get("wall") is not None and e.get("t") is not None]
        self.offset_n = len(offs)
        self.offset = median(offs) if offs else None
        # analyzer audit r1 MINOR: park / resume / gate carry t = hook-1 start but wall = write time -> (wall - t) is biased up by the in-hook delay; the boot-event-only
        # offset (t and wall read together) is reported beside it (descriptive; the registered offset above is unchanged)
        ob = [e["wall"] - e["t"] for e in self.events if e.get("ev") == "boot" and e.get("wall") is not None and e.get("t") is not None]
        self.offset_boot_only = median(ob) if ob else None
        self._log = None
        self._fwd_iter = None

    def log_lines(self, a=0, b=None):
        p = self.dir / "server.log"
        if b is None:
            b = p.stat().st_size if p.exists() else 0
        return parse_prefill_lines(read_range_lines(p, a, b))

    def events_in(self, a, b):
        out = []
        for ln in read_range_lines(self.dir / "preempt_events.jsonl", a, b):
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    pass
        return out

    def dt(self, k):
        """t_sync(k+1) - t_sync(k), None when either record is missing (excluded and counted, value independent)."""
        a, b = self.sync.get(k), self.sync.get(k + 1)
        if a is None or b is None or a.get("t_sync") is None or b.get("t_sync") is None:
            return None
        return b["t_sync"] - a["t_sync"]

    def comp_iters_by_rid(self):
        if getattr(self, "_by_rid", None) is None:
            self._by_rid = {}
            for k in sorted(self.comp):
                for m in self.comp[k].get("comp") or []:
                    self._by_rid.setdefault(m[0], []).append(k)
        return self._by_rid

    def fwd_to_iter(self):
        if self._fwd_iter is None:
            self._fwd_iter = {}
            for k, c in self.comp.items():
                if c.get("forward_ct") is not None:
                    self._fwd_iter.setdefault(c["forward_ct"], k)
        return self._fwd_iter


class Raw:
    def __init__(self, raw: Path):
        self.raw = Path(raw)
        self.plan = read_json(self.raw / "PLAN.json") if (self.raw / "PLAN.json").exists() else {"boots": []}
        self.run_done = read_json(self.raw / "RUN_DONE.json") if (self.raw / "RUN_DONE.json").exists() else {}
        self.cfg = S.load_config()
        self._boots = {}
        self.cells = []              # DONE cells only: (boot_id, cell_id, cell_type, meta, cdir)
        self.not_done = []
        for b in self.plan.get("boots", []):
            for c in b["cells"]:
                cd = CR.cell_dir(self.raw, b["id"], c["id"])
                if CR.cell_is_done(self.raw, b["id"], c["id"]):
                    self.cells.append({"boot": b["id"], "kind": b["kind"], "cell": c["id"], "type": c["type"], "meta": read_json(cd / "cell.json"), "dir": cd, "plan_cell": c})
                else:
                    self.not_done.append({"boot": b["id"], "cell": c["id"], "type": c["type"], "exists": cd.exists()})

    def boot(self, rel):
        if rel not in self._boots:
            self._boots[rel] = Boot(self.raw / rel)
        return self._boots[rel]

    def release(self, rel):
        """Drop a parsed boot (an R boot holds ~10^5-10^6 events; the cells are processed one at a time)."""
        self._boots.pop(rel, None)

    def cells_of(self, typ, kind=None):
        return [c for c in self.cells if c["type"] == typ and (kind is None or c["kind"] == kind)]


def F(cfg, n):
    return S.F(cfg, n)


def c0(cfg):
    return cfg["service_model"]["c0_s"]


def client_wall_fn(wr):
    """perf ns -> wall s through one (perf_ns, wall_s) pair."""
    p0, w0 = wr["perf_ns"], wr["wall_s"]
    return lambda ns: w0 + (ns - p0) / 1e9


def rec_times(rec, cw):
    """Client wall times of a record: (send, first, last, [(wall, cumulative n)]).  Last = the last chunk with a token count."""
    if rec.get("t_send_ns") is None:
        return None, None, None, []
    t0 = rec["t_send_ns"]
    ch = [(cw(t0 + ms * 1e6), n) for ms, n in rec.get("chunks_ms") or [] if n is not None and n >= 0]
    first = ch[0][0] if ch else None
    last = ch[-1][0] if ch else None
    return cw(t0), first, last, ch


# ---------------------------------------------------------------- R cells: chunk classification (Q1 / Q3 / Q4 / Q10 input) -----------------------------
def recover_n(boot, ev, comp):
    """n of a resume chunk: chunk_tokens -> same-iteration iter_comp extend of that rid -> next iter_sync prefilled difference -> input_len - prefilled.  -> (n, path)"""
    n = ev.get("chunk_tokens")
    if n is not None:
        return int(n), "chunk_tokens"
    if comp is not None:
        for rid, ext, off in comp.get("comp") or []:
            if rid == ev["rid"] and ext is not None:
                return int(ext), "iter_comp_extend"
    nx = boot.sync.get(ev["iter"] + 1)
    if nx is not None and nx.get("chunk_rid") == ev["rid"] and nx.get("prefilled") is not None and ev.get("prefilled") is not None:
        return int(nx["prefilled"] - ev["prefilled"]), "next_iter_sync_prefilled"
    if ev.get("input_len") is not None and ev.get("prefilled") is not None:
        return int(ev["input_len"] - ev["prefilled"]), "input_len_minus_prefilled"
    return None, "unrecovered"


def resume_path(ev):
    if not ev.get("forced"):
        return "hook5_unforced"
    return "hook1_forced" if ev.get("chunk_tokens") is None else "hook6_D2_forced"


def classify_window(raw, cell, window_filter=True, recover=True):
    """All prefill chunks of one R window cell -> dict of lists (RS / RB / RY / trivial / CN / CC) and counts.  Each chunk row: {unit, iter, o, n, dt, r_k, r_sim, wall}."""
    cfg = raw.cfg
    meta = cell["meta"]
    boot = raw.boot(meta["boot_dir"])
    a, b = meta["events_bytes"]
    evs = boot.events_in(a, b)
    ex = meta["extra"]
    t_lo, t_hi = ex["t_load_start_wall"], ex["t_load_end_wall"]
    recs = {r["rid"]: r for r in read_gz_jsonl(cell["dir"] / "requests.jsonl.gz")}
    off = boot.offset
    out = {k: [] for k in ("RS", "RB", "RY", "CN", "CC")}
    cnt = {"resume_by_kind": {}, "resume_by_path": {}, "resume_no_iter_comp_by_path": {}, "rs_candidates": 0, "rs_missing_pair": 0, "rs_short_n": 0, "rs_out_of_window": 0,
           "rs_unrecovered_n": 0, "rs_request_error": 0, "n_recovery_path": {}, "offset_differs_from_resume_prefilled": 0, "dup_events": 0, "trivial": 0}
    if off is None:
        return {"error": "NO_OFFSET", **out, "counts": cnt}
    in_win = lambda k: (not window_filter) or (boot.sync.get(k) is not None and t_lo <= boot.sync[k]["t_sync"] + off <= t_hi)  # noqa: E731
    seen = set()
    parked_before = {}
    for e in evs:
        if e.get("ev") == "park":
            parked_before.setdefault(e["rid"], e["iter"])
    for e in evs:
        if e.get("ev") != "resume":
            continue
        key = (e["rid"], e["iter"], e.get("kind"))
        if key in seen:
            cnt["dup_events"] += 1
            continue
        seen.add(key)
        kind = e.get("kind")
        cnt["resume_by_kind"][kind] = cnt["resume_by_kind"].get(kind, 0) + 1
        path = resume_path(e)
        cnt["resume_by_path"][path] = cnt["resume_by_path"].get(path, 0) + 1
        comp = boot.comp.get(e["iter"])
        if comp is None:
            cnt["resume_no_iter_comp_by_path"][path] = cnt["resume_no_iter_comp_by_path"].get(path, 0) + 1
        if kind == "trivial":
            cnt["trivial"] += 1
            continue
        if kind not in ("parked", "yield"):
            continue
        if comp is None:
            continue
        mem = comp.get("comp") or []
        rec = recs.get(e["rid"])
        ev = dict(e)
        if ev.get("input_len") is None and rec is not None:
            ev["input_len"] = rec.get("input_len")
        if not recover and ev.get("chunk_tokens") is None:
            n, npath = None, "unrecovered"
        else:
            n, npath = recover_n(boot, ev, comp)
        o = next((int(x[2]) for x in mem if x[0] == e["rid"] and x[2] is not None), None)
        if o is not None and e.get("prefilled") is not None and o != e["prefilled"]:
            cnt["offset_differs_from_resume_prefilled"] += 1
        dt = boot.dt(e["iter"])
        wall = boot.sync[e["iter"]]["t_sync"] + off if e["iter"] in boot.sync else None
        if kind == "parked" and len(mem) == 1 and mem[0][0] == e["rid"]:
            cnt["rs_candidates"] += 1
            if not in_win(e["iter"]):
                cnt["rs_out_of_window"] += 1
                continue
            if rec is not None and rec.get("error") and not rec.get("aborted_at_drain"):
                cnt["rs_request_error"] += 1
                continue
            if n is None or o is None:
                cnt["rs_unrecovered_n"] += 1
                continue
            cnt["n_recovery_path"][npath] = cnt["n_recovery_path"].get(npath, 0) + 1
            if n < MIN_RS_N:
                cnt["rs_short_n"] += 1
                continue
            if dt is None:
                cnt["rs_missing_pair"] += 1
                continue
            den = F(cfg, o + n) - F(cfg, o)
            out["RS"].append({"unit": e["rid"], "iter": e["iter"], "o": o, "n": n, "dt": dt, "r_k": (dt - c0(cfg)) / den, "r_sim": dt / den, "wall": wall, "path": path,
                              "n_path": npath, "forced": bool(e.get("forced"))})
        elif dt is not None and in_win(e["iter"]):
            den = sum(F(cfg, int(x[2]) + int(x[1])) - F(cfg, int(x[2])) for x in mem if x[1] is not None and x[2] is not None)
            if den > 0:
                row = {"unit": e["rid"], "iter": e["iter"], "members": len(mem), "dt": dt, "r_k": (dt - c0(cfg) * len(mem)) / den, "r_sim": dt / den}
                out["RY" if kind == "yield" else "RB"].append(row)
    # CN / CC: single-member iterations that are not resumes
    resumed_iters = {(e["rid"], e["iter"]) for e in evs if e.get("ev") == "resume"}
    a_iters = [e["iter"] for e in evs if e.get("ev") == "iter_comp"]
    for k in a_iters:
        c = boot.comp.get(k)
        mem = (c or {}).get("comp") or []
        if len(mem) != 1:
            continue
        rid, ext, o = mem[0]
        if ext is None or o is None or (rid, k) in resumed_iters:
            continue
        dt = boot.dt(k)
        if dt is None or not in_win(k):
            continue
        rec = recs.get(rid)
        if o == 0 and ext >= MIN_RS_N and rec is not None and (ext == rec.get("input_len") or ext == CHUNK):
            out["CN"].append({"unit": rid, "iter": k, "o": 0, "n": ext, "dt": dt, "r_k": (dt - c0(cfg)) / F(cfg, ext)})
        elif o >= CHUNK and ext >= MIN_RS_N and not (rec is not None and rec.get("error") and not rec.get("aborted_at_drain")) and \
                (rid not in parked_before or parked_before[rid] > k):            # sec 10 Q4 = the Q1 filter with the resume condition changed (n >= 2048, request errors out)
            den = F(cfg, o + ext) - F(cfg, o)
            out["CC"].append({"unit": rid, "iter": k, "o": o, "n": ext, "dt": dt, "r_k": (dt - c0(cfg)) / den})
    return {**out, "counts": cnt}


def units_of(rows, key="r_k"):
    by = {}
    for r in rows:
        by.setdefault(r["unit"], []).append(r[key])
    return [by[u] for u in sorted(by)]


def pooled_label(units, c, min_units, seed, B=B_BOOT, stat=median):
    n = len(units)
    vals = [x for u in units for x in u]
    if n < min_units:
        return {"label": "INSUFFICIENT", "units": n, "values": len(vals)}
    lo, hi = cluster_boot(units, stat, B=B, seed=seed)
    return {"label": three_way(lo, hi, c), "units": n, "values": len(vals), "estimate": stat(vals), "ci95": [lo, hi], "threshold": c}


def q1_q3_q4(raw, B=B_BOOT, window_filter=True, recover=True):
    per_cell, RS, RB, RY, CN, CC = [], [], [], [], [], []
    for cell in raw.cells_of("window", "R"):
        cl = classify_window(raw, cell, window_filter=window_filter, recover=recover)
        tag = cell["boot"]
        per_cell.append({"boot": tag, "k": cell["meta"]["extra"].get("k"), "counts": cl["counts"], "error": cl.get("error"),
                         "n": {k: len(cl[k]) for k in ("RS", "RB", "RY", "CN", "CC")}})
        for k, dst in (("RS", RS), ("RB", RB), ("RY", RY), ("CN", CN), ("CC", CC)):
            for r in cl[k]:
                dst.append(dict(r, cell=tag, unit=f"{tag}|{r['unit']}"))
        raw.release(cell["meta"]["boot_dir"])
    rs_units = units_of(RS)
    q1 = pooled_label(rs_units, C_Q1, MIN_NR, SEED_Q1, B=B)
    vals = [x for u in rs_units for x in u]
    q1["descriptive"] = {"rs_by_path": _count(RS, "path"), "rs_by_n_path": _count(RS, "n_path"), "rs_forced": sum(1 for r in RS if r["forced"]),
                         "xl_chunks_o_plus_n_ge_32768": sum(1 for r in RS if r["o"] + r["n"] >= 32768)}
    if len(rs_units) >= MIN_NR:                     # INSUFFICIENT: unit counts only (PREREG sec 5)
        q1["descriptive"]["p95"] = q(vals, 0.95)
        q1["descriptive"]["frac_gt_1.10"] = sum(1 for x in vals if x > 1.10) / len(vals)
        q1["descriptive"]["p95_ci95"] = cluster_boot(rs_units, lambda xs: q(xs, 0.95), B=B, seed=SEED_Q1)
        q1["descriptive"]["frac_gt_1.10_ci95"] = cluster_boot(rs_units, lambda xs: sum(1 for x in xs if x > 1.10) / len(xs), B=B, seed=SEED_Q1)
    desc = {"RB": _desc(RB), "RY": _desc(RY)}
    cn_r = units_of(CN)
    q4 = {}
    rng_seed = SEED_Q4
    for name, lo_b, hi_b in Q4_BINS:
        rs_b = units_of([r for r in RS if lo_b <= r["o"] // CHUNK < hi_b])
        cc_b = units_of([r for r in CC if lo_b <= r["o"] // CHUNK < hi_b])
        row = {"rs_units": len(rs_b), "cc_units": len(cc_b)}
        if len(rs_b) < 30 or len(cc_b) < 30:
            row["note"] = "표본 부족"
        if rs_b and cc_b:
            row["rs_minus_cc_median"] = median([x for u in rs_b for x in u]) - median([x for u in cc_b for x in u])
            if len(rs_b) >= 30 and len(cc_b) >= 30:
                rng = random.Random(rng_seed)
                reps = []
                for _ in range(B):
                    a = [x for _k in range(len(rs_b)) for x in rs_b[rng.randrange(len(rs_b))]]
                    b = [x for _k in range(len(cc_b)) for x in cc_b[rng.randrange(len(cc_b))]]
                    reps.append(median(a) - median(b))
                row["ci95"] = [q(reps, P_LO), q(reps, P_HI)]
        q4[name] = row
    return {"Q1": q1, "per_cell": per_cell, "RB_RY": desc, "CN_R_units": cn_r, "Q4": q4, "RS_rows": RS}


def _count(rows, key):
    d = {}
    for r in rows:
        d[r[key]] = d.get(r[key], 0) + 1
    return d


def _desc(rows):
    v = [r["r_k"] for r in rows]
    return {"n": len(v), "units": len({r["unit"] for r in rows}), "median": median(v), "p95": q(v, 0.95)}


def rs_distribution(RS):
    units = {}
    for r in RS:
        units.setdefault(r["unit"], []).append(r["r_sim"])
    rows = [{"unit": u, "r_sim": units[u]} for u in sorted(units)]
    return {"what": "Q10 input: RS r_sim = dt / sum(F(o+n) - F(o)) (c0 not subtracted), unit = request (PREREG sec 4 Q10, sec 10 Q10 filter = the Q1 RS filter)",
            "N_R": len(rows), "units": rows, "min_units": MIN_NR, "registered": {"reps": 1000, "seed": 20261218, "c": 0.0, "kinds_multiplied": list(Q10_KINDS)}}


# ---------------------------------------------------------------- Q2 (L cell) ------------------------------------------------------------------------
def q2_q3l(raw):
    cfg = raw.cfg
    per_len = {L: [] for L in S.L_LENS}
    discarded, cn_l = [], []
    for cell in raw.cells_of("long", "L"):
        meta = cell["meta"]
        boot = raw.boot(meta["boot_dir"])
        a, b = meta["events_bytes"]
        comps = [e for e in boot.events_in(a, b) if e.get("ev") == "iter_comp"]
        by_rid = {}
        for c in comps:
            mem = c.get("comp") or []
            for x in mem:
                by_rid.setdefault(x[0], []).append((c["iter"], len(mem), x[1], x[2]))
        for rec in read_gz_jsonl(cell["dir"] / "requests.jsonl.gz"):
            L = (rec.get("meta") or {}).get("L")
            why = []
            if rec.get("error"):
                why.append("request error")
            if not (rec.get("meta") or {}).get("settle_ok", True):
                why.append("settle failed before the trial")
            ch = sorted(by_rid.get(rec["rid"], []))
            nck = (L or 0) // CHUNK
            if len(ch) != nck:
                why.append(f"{len(ch)} chunks != {nck}")
            for j, (k, m, ext, off) in enumerate(ch):
                if m != 1 or ext != CHUNK or off != CHUNK * j:
                    why.append(f"chunk {j} signature ({m}, {ext}, {off})")
                    break
            dts = [boot.dt(k) for k, _, _, _ in ch]
            if any(d is None for d in dts[:-1]):
                why.append("t_sync pair missing")
            if why or L not in per_len:
                discarded.append({"rid": rec["rid"], "L": L, "why": why})
                continue
            num = sum(d - c0(cfg) for d in dts[:-1])
            per_len[L].append({"rid": rec["rid"], "R_L": num / F(cfg, CHUNK * (nck - 1)), "last_chunk_dt": dts[-1],
                               "R_L_incl_last_descriptive": (num + dts[-1] - c0(cfg)) / F(cfg, CHUNK * nck) if dts[-1] is not None else None, "chunk_r": [(d - c0(cfg)) / (F(cfg, CHUNK * (j + 1)) - F(cfg, CHUNK * j)) for j, d in enumerate(dts[:-1])]})
            cn_l.append([(dts[0] - c0(cfg)) / F(cfg, CHUNK)])
    labels = {}
    for L, rows in per_len.items():
        v = [r["R_L"] for r in rows]
        if len(v) < MIN_L_PROMPTS:
            labels[L] = {"label": "INSUFFICIENT", "n": len(v)}
            continue
        m, (lo, hi), sd = t_interval(v)
        labels[L] = {"label": three_way(lo, hi, C_Q2), "n": len(v), "estimate_mean": m, "ci95_t": [lo, hi], "sd": sd, "df": len(v) - 1}
    return {"per_length": labels, "combined": q2_combine([labels[L]["label"] for L in S.L_LENS]), "discarded": discarded}, cn_l


def q2_combine(ls):
    if "MARGIN_TOO_SMALL" in ls:
        return "MARGIN_TOO_SMALL"
    if all(x == "INSUFFICIENT" for x in ls):
        return "INSUFFICIENT"
    if any(x in ("UNRESOLVED", "INSUFFICIENT") for x in ls):
        return "UNRESOLVED"
    return "OK_FOR_MARGIN"


# ---------------------------------------------------------------- Q6 ------------------------------------------------------------------------------
def edge_in_zone(edges, a, b, delta=DELTA_S):
    """B-2: True when some first / last token receive time (sorted `edges`) lies in the CLOSED zone [a - delta, b + delta] -> iteration undeterminable."""
    i0 = bisect.bisect_left(edges, a - delta)
    return i0 < len(edges) and edges[i0] <= b + delta


def q6_cell(raw, cell, delta=DELTA_S):
    """Per R cell: n_running / ctx / chunk_left agreement rows (module docstring: independent reconstruction from the client stream and the server log)."""
    meta = cell["meta"]
    boot = raw.boot(meta["boot_dir"])
    a, b = meta["events_bytes"]
    evs = boot.events_in(a, b)
    ex = meta["extra"]
    off = boot.offset
    cw = client_wall_fn(ex.get("wall_ref_replay") or meta["wall_ref"])
    recs = read_gz_jsonl(cell["dir"] / "requests.jsonl.gz")
    req = {}
    for r in recs:
        s, f, l, ch = rec_times(r, cw)
        req[r["rid"]] = {"input_len": r.get("input_len"), "first": f, "last": l, "ch": ch, "ch_t": [t for t, _ in ch]}
    la, lb = meta["server_log_bytes"]
    lines = boot.log_lines(la, lb)
    f2i = boot.fwd_to_iter()
    line_iter = {}
    join_time_ok = join_n = 0
    for ln in lines:
        if ln["fwd"] is None:
            continue
        k = f2i.get(ln["fwd"] - LOG_FWD_OFFSET)
        if k is None:
            continue
        line_iter[k] = ln
        if off is not None and k in boot.sync and (k + 1) in boot.sync:
            join_n += 1
            join_time_ok += boot.sync[k]["t_sync"] + off <= ln["wall"] + 0.001 and ln["wall"] < boot.sync[k + 1]["t_sync"] + off
    rows = {"n_running": [0, 0], "ctx": [0, 0], "chunk_left": [0, 0]}
    undet = {"n_running": 0, "chunk_left": 0, "no_pair": 0}
    if off is None:
        return {"error": "NO_OFFSET", "rows": rows}
    t_lo, t_hi = ex["t_load_start_wall"], ex["t_load_end_wall"]
    edges = sorted([r["first"] for r in req.values() if r["first"] is not None] + [r["last"] for r in req.values() if r["last"] is not None])
    by_rid = boot.comp_iters_by_rid()
    for e in evs:
        if e.get("ev") != "cost":
            continue
        k = e["iter"]
        if k not in boot.sync or (k + 1) not in boot.sync:
            undet["no_pair"] += 1
            continue
        A, Bw = boot.sync[k]["t_sync"] + off, boot.sync[k + 1]["t_sync"] + off
        if not (t_lo <= A <= t_hi):
            continue
        # n_running / ctx from the client stream only
        amb = edge_in_zone(edges, A, Bw, delta)
        cnt_run, ctx = 0, 0
        for r in ([] if amb else req.values()):
            f, l = r["first"], r["last"]
            if f is None:
                continue
            if f < A - delta and l is not None and l > Bw + delta:
                cnt_run += 1
                i = bisect.bisect_right(r["ch_t"], A) - 1
                ctx += (r["input_len"] or 0) + (r["ch"][i][1] if i >= 0 else 0)
        if amb:
            undet["n_running"] += 1
        else:
            rows["n_running"][1] += 1
            rows["n_running"][0] += int(e.get("n_running") == cnt_run)
            rows["ctx"][1] += 1
            rows["ctx"][0] += int(e.get("ctx") is not None and abs(e["ctx"] - ctx) <= cnt_run + 1)
        # chunk_left from the client input length and the server log
        x = e.get("chunk_rid")
        if x is None or e.get("chunk_left") is None:
            continue
        ilen = (req.get(x) or {}).get("input_len")
        lst = by_rid.get(x, [])
        mine = lst[:bisect.bisect_left(lst, k)]
        ok_attr = ilen is not None and bool(mine)
        tot = 0
        for j in mine:
            ln = line_iter.get(j)
            if ln is None or ln["new_seq"] != 1 or len(boot.comp[j].get("comp") or []) != 1:
                ok_attr = False
                break
            tot += (ln["new_token"] or 0) + (ln["cached_token"] or 0)
        if not ok_attr:
            undet["chunk_left"] += 1
            continue
        rows["chunk_left"][1] += 1
        rows["chunk_left"][0] += int(e["chunk_left"] == ilen - tot)
    return {"rows": rows, "undeterminable": undet, "log_join": {"lines": len(lines), "joined": len(line_iter), "time_checked": join_n, "time_consistent": join_time_ok}}


def q6(raw, delta=DELTA_S):
    tot = {"n_running": [0, 0], "ctx": [0, 0], "chunk_left": [0, 0]}
    per, join = [], [0, 0]
    for cell in raw.cells_of("window", "R"):
        r = q6_cell(raw, cell, delta)
        raw.release(cell["meta"]["boot_dir"])
        per.append({"boot": cell["boot"], **{k: v for k, v in r.items() if k != "rows"}, "rows": r["rows"]})
        for k in tot:
            tot[k][0] += r["rows"][k][0]
            tot[k][1] += r["rows"][k][1]
        lj = r.get("log_join") or {}
        join[0] += lj.get("time_consistent", 0)
        join[1] += lj.get("time_checked", 0)
    out = {"fields": {}, "per_cell": per, "log_join_time_consistency": join}
    for k, (m, n) in tot.items():
        lab, ci = wilson_label(m, n)
        out["fields"][k] = {"label": lab, "agree": m, "determinable": n, "wilson95": ci}
    if not join[1] or join[0] / join[1] < 0.99:          # analyzer audit r1 MINOR: an unverified join decides nothing, FAIL included
        out["fields"]["chunk_left"]["wilson_label_before_join_check"] = out["fields"]["chunk_left"]["label"]
        out["fields"]["chunk_left"]["label"] = "INCONCLUSIVE(LOG_JOIN)"
        out["fields"]["chunk_left"]["why"] = "LOG_JOIN_UNVERIFIED (prefill line number join disagrees with line stamps in > 1 % of the time-checked lines, or no line was time-checked)"
    ls = [v["label"] for v in out["fields"].values()]
    out["label"] = "FAIL" if "FAIL" in ls else ("PASS" if all(x == "PASS" for x in ls) else "INCONCLUSIVE")
    return out


# ---------------------------------------------------------------- closed cells: trials --------------------------------------------------------------
def closed_trials(raw, boot_id, program):
    """-> list of trial dicts with their events, prefill lines and requests (outputs included -- the SELECTION never receives this object, see select_variants)."""
    cell = next((c for c in raw.cells_of("closed") if c["boot"] == boot_id and c["cell"] == program), None)
    if cell is None:
        return None
    meta = cell["meta"]
    boot = raw.boot(meta["boot_dir"])
    trials = read_json(cell["dir"] / "trials.json") if (cell["dir"] / "trials.json").exists() else []
    recs = read_gz_jsonl(cell["dir"] / "requests.jsonl.gz")
    by_trial = {}
    for r in recs:
        by_trial.setdefault((r.get("meta") or {}).get("trial"), []).append(r)
    out = []
    for tr in trials:
        ev = boot.events_in(tr["events_bytes0"], tr["events_bytes1"])
        lines = boot.log_lines(tr["log_bytes0"], tr["log_bytes1"])
        out.append({"tid": tr["tid"], "phase": tr["phase"], "problems": tr.get("problems") or [], "t0": tr.get("t0"), "events": ev, "lines": lines,
                    "requests": by_trial.get(tr["tid"], []), "boot": boot})
    return out


ALLOWED_REQ_FIELDS = ("rid", "name", "kind", "meta", "input_len", "max_new", "slo", "t_send_ns", "t_first_ns", "t_end_ns", "n_tokens", "finish", "error")


def timing_view(trials):
    """The ONLY object the selection sees: events, problems, phase and request timing / completion fields.  Output ids and logprobs are not copied."""
    return [{"tid": t["tid"], "phase": t["phase"], "problems": list(t["problems"]), "t0": t["t0"], "events": t["events"], "offset": t["boot"].offset,
             "requests": [{k: r.get(k) for k in ALLOWED_REQ_FIELDS} for r in t["requests"]]} for t in trials]


def c1a_signature(tv, boot_id, cfg):
    """Valid-TEST signature of one C1a TEST trial (J-3 / audit r2 condition 2) from iter_comp + resume + request timing only.  -> (sig or None, reason)."""
    if tv["problems"]:
        return None, "trial problems"
    Lr, S2r = f"{boot_id}.{tv['tid']}.L", f"{boot_id}.{tv['tid']}.S2"
    hits = [e for e in tv["events"] if e.get("ev") == "iter_comp" and {m[0] for m in (e.get("comp") or [])} >= {Lr, S2r}]
    if len(hits) != 1:
        return None, f"{len(hits)} iterations with L and S2 together"
    c = hits[0]
    mem = c.get("comp") or []
    if len(mem) != 2:
        return None, f"{len(mem)} members in the resume iteration"
    d = {m[0]: m for m in mem}
    if d[S2r][1] != C1A_S2_EXT or d[S2r][2] != 0 or d[Lr][1] != C1A_L_EXT:
        return None, f"extends S2 {d[S2r][1]}@{d[S2r][2]} / L {d[Lr][1]}"
    rs = [e for e in tv["events"] if e.get("ev") == "resume" and e.get("rid") == Lr and e.get("iter") == c["iter"]]
    if len(rs) != 1 or rs[0].get("kind") != "parked" or rs[0].get("position") != 1:
        return None, "no resume kind=parked position 1 of L in that iteration"
    s2 = next((r for r in tv["requests"] if r["rid"] == S2r), None)
    sync = next((e for e in tv["events"] if e.get("ev") == "iter_sync" and e.get("iter") == c["iter"]), None)
    if s2 is None or s2.get("slo") is None or sync is None or tv["offset"] is None:
        return None, "S2 lateness not determinable"
    # client send time is earlier than the scheduler receive time, so this slack is a lower bound of the engine's
    wall_send = tv["t0"] + float((s2.get("meta") or {}).get("delay_s") or 0.0)
    slack = wall_send + s2["slo"] - (sync["t_sync"] + tv["offset"]) - (F(cfg, C1A_S2_EXT)) - c0(cfg)
    if slack < 0:
        return None, f"S2 late in the resume iteration (client lower-bound slack {slack:.3f} s)"
    return {"L_offset": d[Lr][2], "iter": c["iter"]}, "valid"


def concurrent_parks(events):
    """U1 (analyzer audit r1 M-3): concurrent parks reconstructed from the event sequence (file order).  A park while another rid is parked (its park has neither a resume nor an
    abort_parked yet) is a violation.  -> {violations: [...], max_concurrent, unmatched_ends}  (the engine counter max_parked cannot exceed 1 by construction: not used)."""
    parked, viol, mx, unmatched = [], [], 0, 0
    for e in events:
        ev = e.get("ev")
        if ev == "park":
            if parked:
                viol.append({"iter": e.get("iter"), "rid": e.get("rid"), "while_parked": list(parked)})
            parked.append(e.get("rid"))
            mx = max(mx, len(parked))
        elif ev in ("resume", "abort_parked"):
            if e.get("rid") in parked:
                parked.remove(e.get("rid"))
            else:
                unmatched += 1
    return {"violations": viol, "max_concurrent": mx, "unmatched_ends": unmatched}


def select_variants(view_c1a, view_c1b, boot_id, cfg):
    """Variant selection by realization only (user decision (다), audit r2 condition 1).  Input = timing_view objects (no output ids, no logprobs).
    C1a: the first variant (registered order) with >= 3 valid TESTs of one signature (L offset).  C1b: the first variant with refuse(why=max_parked) in >= 2 of its trials without
    problems (trials with problems are excluded from realization and violations, as in C1c / C2a / C3-C4; analyzer audit r1 MINOR)."""
    sel = {"c1a": None, "c1b": None, "c1a_table": [], "c1b_table": []}
    for v in range(len(S.C1A_S2_VARIANTS)):
        groups, reasons = {}, {}
        for tv in view_c1a or []:
            if tv["phase"] != f"test_v{v}":
                continue
            sig, why = c1a_signature(tv, boot_id, cfg)
            if sig is None:
                reasons[why] = reasons.get(why, 0) + 1
            else:
                groups.setdefault(sig["L_offset"], []).append(tv["tid"])
        best = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:1]
        sel["c1a_table"].append({"variant": v, "values": list(S.C1A_S2_VARIANTS[v]), "valid_by_L_offset": {str(k): g for k, g in sorted(groups.items())}, "not_valid": reasons})
        if sel["c1a"] is None and best and len(best[0][1]) >= 3:
            sel["c1a"] = {"variant": v, "L_offset": best[0][0], "tids": best[0][1]}
    for v in range(len(S.C1B_S2_VARIANTS)):
        rows = []
        for tv in view_c1b or []:
            if tv["phase"] != f"k1_v{v}":
                continue
            ev = tv["events"]
            refuse = [e for e in ev if e.get("ev") == "refuse" and e.get("why") == "max_parked"]
            t3 = (refuse[0]["t"] + tv["offset"] - tv["t0"]) if (refuse and tv["offset"] is not None and tv["t0"] is not None) else None
            cp = concurrent_parks(ev)
            rows.append({"tid": tv["tid"], "parks": sum(1 for e in ev if e.get("ev") == "park"), "refuse_max_parked": len(refuse),
                         "concurrent_park_violations": len(cp["violations"]), "max_concurrent_parked": cp["max_concurrent"],
                         "max_parked_counter_descriptive": max([(e.get("c") or {}).get("max_parked", 0) for e in ev if "c" in e] or [0]),
                         "complete": all((r.get("error") is None) and r.get("n_tokens") == r.get("max_new") and r.get("finish") != "abort" for r in tv["requests"]) and bool(tv["requests"]),
                         "problems": tv["problems"], "excluded_problems": bool(tv["problems"]), "t3_s_after_t0": t3})
        sel["c1b_table"].append({"variant": v, "values": list(S.C1B_S2_VARIANTS[v]), "trials": rows})
        if sel["c1b"] is None and sum(1 for r in rows if r["refuse_max_parked"] >= 1 and not r["excluded_problems"]) >= 2:
            sel["c1b"] = {"variant": v}
    return sel


def write_selection(sel, path):
    txt = json.dumps(sel, indent=1, sort_keys=True, default=str)
    Path(path).write_text(txt)
    return hashlib.sha256(txt.encode()).hexdigest()


def load_selection(path, sha):
    txt = Path(path).read_text()
    if hashlib.sha256(txt.encode()).hexdigest() != sha:
        raise RuntimeError("selection.json changed after it was written")
    return json.loads(txt)


def complete_ids(rec):
    """Analyzer audit r2 N-3: the stored output ids of a record only when they are a list of exactly n_tokens ids (ids that arrived in part would compare a prefix); else None."""
    ids = rec.get("out_ids") if rec is not None else None
    if not isinstance(ids, list) or rec.get("n_tokens") is None or len(ids) != rec.get("n_tokens"):
        return None
    return ids


def bit_equal(a, b):
    return a.get("out_ids") is not None and a.get("out_ids") == b.get("out_ids") and a.get("lp") == b.get("lp")


def q8(trials, boot_id, sel):
    """C1a outputs, compared only after the selection was fixed (sel = load_selection(...))."""
    if trials is None:
        return {"label": "INCONCLUSIVE(NOT_REALIZED)", "why": "C1 c1a cell not DONE"}
    by = {t["tid"]: t for t in trials}

    def out(tid, name):
        return next((r for r in by[tid]["requests"] if r["rid"] == f"{boot_id}.{tid}.{name}"), None)
    refs = {"L": [out(t["tid"], "L") for t in trials if t["phase"] == "refL" and not t["problems"]],
            "S2": [out(t["tid"], "S2") for t in trials if t["phase"] == "refS2" and not t["problems"]]}
    stable = all(len(v) >= 3 and all(x is not None and bit_equal(x, v[0]) for x in v) for v in refs.values())
    fails = []
    for row in sel["c1a_table"]:
        for off, tids in row["valid_by_L_offset"].items():
            outs = [(tid, out(tid, "L") or {}, out(tid, "S2") or {}) for tid in tids]
            for tid, l, s2 in outs[1:]:
                if not (bit_equal(l, outs[0][1]) and bit_equal(s2, outs[0][2])):
                    fails.append({"variant": row["variant"], "tid": tid, "what": "(a) valid TESTs of one signature not bit-equal"})
            if stable:
                for tid, l, s2 in outs:
                    if l.get("out_ids") != refs["L"][0].get("out_ids") or s2.get("out_ids") != refs["S2"][0].get("out_ids"):
                        fails.append({"variant": row["variant"], "tid": tid, "what": "(b) token ids differ from REF_solo"})
    res = {"ref_stable": stable, "selected": sel["c1a"], "fail_evidence": fails, "realization": sel["c1a_table"]}
    if not stable:
        res["label"] = "INCONCLUSIVE(BASELINE_UNSTABLE)"
    elif fails:
        res["label"] = "FAIL"
    elif sel["c1a"] is None:
        res["label"] = "INCONCLUSIVE(NOT_REALIZED)"
    else:
        res["label"] = "PASS"
    return res


def c1b_violation(t):
    """U3: parks >= 2, a concurrent park (U1) or an incomplete request.  0 parks = not realized (never a violation)."""
    return t["parks"] >= 2 or t["concurrent_park_violations"] > 0 or not t["complete"]


def q7_c1b(sel, have):
    if not have:
        return {"label": "INCONCLUSIVE(NOT_REALIZED)", "why": "C1 c1b cell not DONE"}
    viol, excluded, unrealized = [], [], []
    for row in sel["c1b_table"]:
        for t in row["trials"]:
            rec = {"variant": row["variant"], "tid": t["tid"], "parks": t["parks"], "concurrent_park_violations": t["concurrent_park_violations"], "complete": t["complete"]}
            if t["excluded_problems"]:
                excluded.append(dict(rec, problems=t["problems"], would_violate=c1b_violation(t)))
                continue
            if t["parks"] == 0:
                unrealized.append(rec)
            if c1b_violation(t):
                viol.append(rec)
    base = {"table": sel["c1b_table"], "t3_forecast_s": 2.818, "excluded_problem_trials": excluded, "zero_park_trials_not_realized": unrealized}
    if viol:
        return dict(base, label="FAIL", violations=viol, selected=sel["c1b"])
    if sel["c1b"] is None:
        return dict(base, label="INCONCLUSIVE(NOT_REALIZED)")
    return dict(base, label="PASS", selected=sel["c1b"])


def gate_iterations(events):
    """[(iter, t_start, t_next, cost record)] for gate=true cost records; t_next = the next iteration's iter_sync t_sync / any event t of iter + 1 (None -> undeterminable)."""
    t_of = {}
    for e in events:
        if e.get("ev") == "iter_sync":
            t_of[e["iter"]] = e["t_sync"]
    for e in events:
        if e.get("t") is not None and e.get("iter") is not None:
            t_of.setdefault(e["iter"], e["t"])
    out = []
    for e in events:
        if e.get("ev") == "cost" and e.get("gate"):
            out.append((e["iter"], t_of.get(e["iter"]), t_of.get(e["iter"] + 1), e))
    return out


def q7_gate(trials, arm):
    """FN (C2a) / FP1 (C1c): cost gate=true records against the server log and the park events."""
    if trials is None:
        return {"label": "INCONCLUSIVE(NOT_ENGAGED)", "why": "cell not DONE"}
    contra, n_gate, undet, parks_fn = [], 0, 0, 0
    for t in trials:
        if t["problems"]:
            continue
        off = t["boot"].offset
        ev = t["events"]
        parks = {(e["iter"]) for e in ev if e.get("ev") == "park"}
        if arm == "FN":
            parks_fn += len(parks)
        for k, ta, tb, rec in gate_iterations(ev):
            n_gate += 1
            if ta is None or tb is None or off is None:
                undet += 1
                continue
            ls = [ln for ln in t["lines"] if ta + off <= ln["wall"] < tb + off]
            chunk = rec.get("chunk_rid")
            if arm == "FN":
                bad = [ln for ln in ls if (chunk is None) or (ln["new_seq"] or 0) >= 2]
                if bad:
                    contra.append({"tid": t["tid"], "iter": k, "what": "new admission in a gate-on iteration", "lines": len(bad)})
                left = rec.get("chunk_left")
                over = [ln for ln in ls if ln["new_seq"] == 1 and left is not None and ln["new_token"] is not None and ln["new_token"] > left]
                if over:                                           # analyzer audit r1 MINOR: the continuing chunk cannot exceed what is left (independent of cost.chunk_rid)
                    contra.append({"tid": t["tid"], "iter": k, "what": "#new-token of a #new-seq 1 line > chunk_left of the gate-on record", "lines": len(over)})
            else:
                if chunk is not None and rec.get("can_pause") and rec.get("parked_rid") is None and k not in parks:
                    contra.append({"tid": t["tid"], "iter": k, "what": "gate on, can_pause, seat free, no park event"})
                if chunk is not None and rec.get("parked_rid") is not None and not rec.get("decode_park_refused"):
                    contra.append({"tid": t["tid"], "iter": k, "what": "gate on, seat taken, decode_park_refused not recorded"})
                parked_now = k in parks
                bad = [ln for ln in ls if parked_now or chunk is None or (ln["new_seq"] or 0) >= 2]
                if bad:
                    contra.append({"tid": t["tid"], "iter": k, "what": "prefill admitted in a gate-on iteration", "lines": len(bad)})
    if arm == "FN" and parks_fn:
        contra.append({"what": f"{parks_fn} park events in FN"})
    if contra:
        lab = "FAIL"
    elif n_gate - undet <= 0:
        lab = "INCONCLUSIVE(NOT_ENGAGED)"
    else:
        lab = "PASS"
    return {"label": lab, "gate_on_iterations": n_gate, "undeterminable": undet, "contradictions": contra}


def c34_signature(t):
    return (tuple((ln["new_seq"], ln["new_token"]) for ln in t["lines"]),
            tuple((e.get("kind"), e.get("position"), e.get("prefilled")) for e in t["events"] if e.get("ev") == "resume"))


def _pr_seq(t):
    return [(e["ev"], e.get("reason") or e.get("kind")) for e in t["events"] if e.get("ev") in ("park", "resume")]


def q7_c3c4(raw):
    """Registered sentence (iii) + M-4 (outputs of c1b / c1c are stored by the runner; a pair whose compared outputs are not all stored is counted, > 0 -> INCONCLUSIVE)
    + U2 (signature-mismatched pairs and their park / resume sequence differences: descriptive)."""
    res, labels = {}, []
    for prog in ("c1a", "c1b", "c1c"):
        a, b = closed_trials(raw, "C3", prog), closed_trials(raw, "C4", prog)
        if a is None or b is None:
            res[prog] = {"label": "INCONCLUSIVE", "why": "cell not DONE", "pairs": 0}
            labels.append("INCONCLUSIVE")
            continue
        bt = {t["tid"]: t for t in b}
        pairs, diffs, uncompared, mism, not_stored = 0, [], [], [], 0
        for t in a:
            u = bt.get(t["tid"])
            if u is None or t["problems"] or u["problems"]:
                continue
            if c34_signature(t) != c34_signature(u):
                sa, sb = _pr_seq(t), _pr_seq(u)
                mism.append({"tid": t["tid"], "park_resume_seq_C3": sa, "park_resume_seq_C4": sb, "park_resume_seq_equal": sa == sb})
                continue
            pairs += 1
            if _pr_seq(t) != _pr_seq(u):
                diffs.append({"tid": t["tid"], "what": "park / resume sequence differs"})
            ra = {r["name"]: r for r in t["requests"] if r.get("kind") != "decoder"}
            rb = {r["name"]: r for r in u["requests"] if r.get("kind") != "decoder"}
            missing = []
            for name in sorted(set(ra) | set(rb)):
                if (prog, name) in C34_NOT_STORED:
                    not_stored += 1
                    continue
                x, y = ra.get(name), rb.get(name)
                if x is None or y is None or complete_ids(x) is None or complete_ids(y) is None:      # N-3: partial ids = not compared
                    missing.append(name)
                    continue
                if not bit_equal(x, y):
                    diffs.append({"tid": t["tid"], "what": f"output of {name} not bit-equal"})
            if missing or not (set(ra) | set(rb)):
                uncompared.append({"tid": t["tid"], "requests_without_stored_output": missing})
        lab = "FAIL" if diffs else ("INCONCLUSIVE" if (pairs == 0 or uncompared) else "PASS")
        labels.append(lab)
        res[prog] = {"label": lab, "pairs": pairs, "differences": diffs, "output_not_compared_pairs": len(uncompared), "output_not_compared": uncompared,
                     "requests_not_stored_by_design": not_stored,
                     "descriptive_signature_mismatch": {"pairs": len(mism), "park_resume_seq_differs": sum(1 for m in mism if not m["park_resume_seq_equal"]), "rows": mism}}
    res["label"] = "FAIL" if "FAIL" in labels else ("PASS" if all(x == "PASS" for x in labels) else "INCONCLUSIVE")
    return res


def q7_r(raw):
    """U1: concurrent parks reconstructed from each R boot's whole event sequence; the engine counter is descriptive only."""
    viol, worst_counter, mx, unmatched, n_parks, boots = [], 0, 0, 0, 0, []
    for cell in raw.cells_of("window", "R"):
        meta = cell["meta"]
        boot = raw.boot(meta["boot_dir"])
        boots.append(meta["boot_dir"])
        n_parks += sum(1 for e in boot.events if e.get("ev") == "park")
        cp = concurrent_parks(boot.events)
        mx = max(mx, cp["max_concurrent"])
        unmatched += cp["unmatched_ends"]
        viol += [dict(v, boot=cell["boot"]) for v in cp["violations"]]
        for e in boot.events:
            worst_counter = max(worst_counter, (e.get("c") or {}).get("max_parked", 0))
        raw.release(meta["boot_dir"])
    lab = "FAIL" if viol else ("INCONCLUSIVE(NOT_REALIZED)" if (not boots or n_parks == 0) else "PASS")   # analyzer audit r2 N-4: no R boot / no park -> a PASS would be vacuous
    return {"label": lab, "concurrent_park_violations": viol, "max_concurrent_parked": mx, "unmatched_resume_or_abort": unmatched,
            "max_parked_counter_descriptive": worst_counter, "r_boots": len(boots), "r_parks": n_parks}


# ---------------------------------------------------------------- Q9 ------------------------------------------------------------------------------
FAIL_STATUSES = ("BOOT_FAIL", "BOOT_INVALID", "MODE_MISMATCH", "DEAD", "ERROR", "INCOMPLETE")


def all_boot_runs(raw_dir: Path):
    """Every boot run: boots/*/result.json (carried origin boot dirs included) union RUN_DONE / origin_jobs RUN_DONE boot_runs_all (audit r2 condition 6)."""
    raw_dir = Path(raw_dir)
    rows = {}
    for bd in sorted((raw_dir / "boots").glob("*")) if (raw_dir / "boots").is_dir() else []:
        if not bd.is_dir():
            continue
        rj = bd / "result.json"
        r = read_json(rj) if rj.exists() else {"status": "NO_RESULT_JSON"}
        rows[bd.name] = {"dir": bd.name, "id": r.get("id"), "status": r.get("status"), "reason": r.get("reason"), "cells": r.get("cells"), "leak_hits": r.get("leak_hits"), "source": "boots"}
    for rd in [raw_dir / "RUN_DONE.json"] + sorted(raw_dir.glob("origin_jobs/**/RUN_DONE*.json")) + sorted(raw_dir.glob("RUN_DONE.prev*.json")):
        if rd.exists():
            for r in read_json(rd).get("boot_runs_all") or []:
                rows.setdefault(r["dir"], {**r, "source": str(rd.relative_to(raw_dir))})
    return list(rows.values())


def boot_fail_reasons(raw_dir, row):
    why = []
    if row.get("status") in FAIL_STATUSES or row.get("status") == "NO_RESULT_JSON":
        why.append(f"status {row.get('status')}: {row.get('reason') or ''}"[:200])
    if row.get("leak_hits"):
        why.append(f"leak strings {row['leak_hits']}")
    for c in row.get("cells") or []:
        if c.get("status") not in S.CELL_DONE_STATUSES + ("SKIPPED_DONE",):
            why.append(f"cell {c.get('cell')} {c.get('status')}")
    return why


def r14_check(bt):
    """M-2: DESIGN_kpark_engine sec R14, the two sentences, on one ITER_SYNC boot run (module docstring Q9).  -> {iterations, parked_iterations, violations_a, violations_b}."""
    out = {"iterations": 0, "parked_iterations": 0, "premise_a_iterations": 0, "undeterminable_no_next_sync": 0, "violations_a": [], "violations_b": []}
    for k in sorted(bt.sync):
        if (k + 1) not in bt.sync:
            out["undeterminable_no_next_sync"] += 1
            continue
        out["iterations"] += 1
        sy = bt.sync[k]
        p = sy.get("parked_rid")
        if p is None:
            continue
        out["parked_iterations"] += 1
        comp = (bt.comp.get(k) or {}).get("comp") or []
        rids = {m[0] for m in comp}
        nrun = sy.get("n_running") or 0
        premise_a = nrun == 0 and sy.get("chunk_rid") is None and rids <= {p}
        out["premise_a_iterations"] += int(premise_a)                     # analyzer audit r2 N-5: how often (a) was put to the test at all
        if premise_a and p not in rids:
            out["violations_a"].append({"iter": k, "parked_rid": p})
        if not comp and nrun == 0:
            out["violations_b"].append({"iter": k, "parked_rid": p})
    return out


def q9(raw):
    runs = all_boot_runs(raw.raw)
    fails, r14, r14_not_judged = [], {}, []
    for r in runs:
        why = boot_fail_reasons(raw.raw, r)
        bd = raw.raw / "boots" / r["dir"]
        if bd.is_dir():
            mc = bd / "mode_check.json"
            if mc.exists() and not read_json(mc).get("ok"):
                why.append("mode check failed")
            echo = None
            bt = Boot(bd)
            be = [e for e in bt.events if e.get("ev") == "boot"]
            if be:
                echo = be[0].get("config") or {}
                use = (echo.get("cost") or {}).get("use")
                ce = [e for e in bt.events if e.get("ev") == "cost"]
                if use is None and ce:
                    why.append(f"{len(ce)} cost events without a cost block in the boot echo")
                if use is not None and any(e.get("use") != use for e in ce):
                    why.append("cost event use != boot echo cost.use")
                if bt.sync and not echo.get("iter_sync"):
                    why.append("iter_sync events without iter_sync in the boot echo")
                if echo.get("iter_sync") and not bt.sync and len(bt.events) > 1:
                    why.append("iter_sync in the boot echo but no iter_sync event")
            if echo is not None and echo.get("iter_sync"):
                rr = r14_check(bt)
                r14[r["dir"]] = {k: (len(v) if isinstance(v, list) else v) for k, v in rr.items()}
                if rr["violations_a"] or rr["violations_b"]:
                    why.append(f"R14 progress violation: (a) {len(rr['violations_a'])}, (b) {len(rr['violations_b'])} iterations "
                               f"(first {(rr['violations_a'] + rr['violations_b'])[0]})")
            else:
                r14_not_judged.append({"dir": r["dir"], "id": r.get("id"), "why": "no iter_sync in the boot echo (no iter_sync / iter_comp records)" if echo is not None else "no boot event"})
        for c in raw.cells:                                          # every cell type, R / A-B windows included (analyzer audit r1 M-1)
            if c["meta"]["boot_dir"].endswith("/" + r["dir"]):
                for rec in read_gz_jsonl(c["dir"] / "requests.jsonl.gz"):
                    if rec.get("error") and not rec.get("aborted_at_drain"):
                        why.append(f"request error in {c['cell']}: {str(rec['error'])[:80]}")
                        break
        if why:
            fails.append({"dir": r["dir"], "id": r.get("id"), "why": why})
    return {"label": "FAIL" if fails else "PASS", "boot_runs": len(runs), "failed": fails, "r14": r14, "r14_not_judgeable": r14_not_judged,
            "r14_scope": "R14 judged on boots with iter_sync (R, C1, L, M1, M0); C2 / C3 / C4 / AB_OFF have no iteration records -> not judgeable (disclosed)",
            "r14_premise_a_iterations": sum(v.get("premise_a_iterations", 0) for v in r14.values()),
            "r14_disclosure": R14_DISCLOSURE}


R14_DISCLOSURE = ("analyzer audit r2 N-5: (a) ⊆ (b) — (a) 위반은 언제나 (b) 위반이라 (a)는 독립 힘이 없다(전제 실현 반복 수 = r14_premise_a_iterations). "
                  "\"1토큰 이상 진행\"은 iter_comp(k) comp 소속만 보며, extend > 0은 검사하지 않는다.")


# ---------------------------------------------------------------- M cells: Q11 / Q12 -------------------------------------------------------------------
def j2_realized(boot, evs, recs, nr, dec_rids_by_round, probe_rids_by_round, cw):
    """J-2 per round: decoder client tokens between the first and the last probe iteration vs nr x (iter_sync iterations in that span) +- 2 nr.  -> (realized, table)."""
    off = boot.offset
    cell_iters = {e["iter"] for e in evs if e.get("iter") is not None}
    rows, ok_all = [], True
    for rno, prids in sorted(probe_rids_by_round.items()):
        its = sorted(k for k, c in boot.comp.items() if k in cell_iters and any(m[0] in prids for m in (c.get("comp") or [])))
        if not its or off is None:
            rows.append({"round": rno, "realized": False, "why": "no probe iteration"})
            ok_all = False
            continue
        k0, k1 = its[0], its[-1]
        if k0 not in boot.sync or (k1 + 1) not in boot.sync:
            rows.append({"round": rno, "realized": False, "why": "t_sync missing at the span ends"})
            ok_all = False
            continue
        a, b = boot.sync[k0]["t_sync"] + off, boot.sync[k1 + 1]["t_sync"] + off
        n_it = sum(1 for k in range(k0, k1 + 1) if k in boot.sync)
        tok = 0
        for rid in dec_rids_by_round.get(rno, []):
            r = recs.get(rid)
            if r is None:
                continue
            _, _, _, ch = rec_times(r, cw)
            na = max([n for t, n in ch if t <= a] or [0])
            nb = max([n for t, n in ch if t <= b] or [0])
            tok += nb - na
        exp = nr * n_it
        ok = abs(tok - exp) <= 2 * nr
        ok_all = ok_all and ok
        rows.append({"round": rno, "iterations": n_it, "decoder_tokens": tok, "expected": exp, "tolerance": 2 * nr, "realized": ok})
    return ok_all and bool(rows), rows


def m_group_probes(raw, cell):
    """Probe rows of one M1 group: f_i and its filters (sec 10 Q11).  Duplicated probe records (same rid) are refused after the first."""
    cfg = raw.cfg
    a0 = cfg["decode_model"]["a0_s"]
    meta = cell["meta"]
    boot = raw.boot(meta["boot_dir"])
    ea, eb = meta["events_bytes"]
    evs = boot.events_in(ea, eb)
    iters = sorted({e["iter"] for e in evs if e.get("iter") is not None and e.get("ev") in ("iter_sync", "iter_comp")})
    iset = set(iters)
    recs, dup = {}, 0
    for r in read_gz_jsonl(cell["dir"] / "requests.jsonl.gz"):
        if r["rid"] in recs:
            dup += 1
            continue
        recs[r["rid"]] = r
    nr = meta["extra"].get("nr", cell["plan_cell"].get("nr"))
    first_iter = {}
    for k in iters:
        c = boot.comp.get(k)
        for m in (c or {}).get("comp") or []:
            first_iter.setdefault(m[0], (k, m))
    rows, excl = [], {}

    def ex(w):
        excl[w] = excl.get(w, 0) + 1
    dec_by_round, prb_by_round = {}, {}
    for rid, r in recs.items():
        mt = r.get("meta") or {}
        if r.get("kind") == "decoder":
            dec_by_round.setdefault(mt.get("round"), []).append(rid)
        elif r.get("kind") == "probe":
            prb_by_round.setdefault(mt.get("round"), set()).add(rid)
    for rid, r in recs.items():
        if r.get("kind") != "probe":
            continue
        mt = r.get("meta") or {}
        c = mt.get("c")
        if r.get("error"):
            ex("probe error")
            continue
        if rid not in first_iter:
            ex("probe not in any iter_comp")
            continue
        k, m = first_iter[rid]
        comp = boot.comp[k]
        if not comp.get("mixed_chunk") and nr:
            ex("mixed_chunk false")
            continue
        if comp.get("n_running") != nr:
            ex("n_running != nr")
            continue
        c_eff = c if c < CHUNK else CHUNK - nr
        if m[1] != c_eff or m[2] != 0:
            ex("extend / offset not as registered")
            continue
        dt = boot.dt(k)
        if dt is None:
            ex("t_sync pair missing")
            continue
        dd = []
        for j in range(k - Q11_NEIGH, k + Q11_NEIGH + 1):
            if j == k or j not in iset or j not in boot.sync:
                continue
            cj = boot.comp.get(j)
            if cj is not None and (cj.get("comp") or []):
                continue
            if boot.sync[j].get("n_running") != nr:
                continue
            d = boot.dt(j)
            if d is not None:
                dd.append(d)
        if nr and len(dd) < Q11_MIN_DEC:
            ex("decode-only neighbours < 3")
            continue
        d_i = median(dd) if dd else a0
        f_i = (dt - F(cfg, c_eff) - (d_i - a0)) / a0
        rows.append({"rid": rid, "c": c, "c_eff": c_eff, "nr": nr, "ctx": meta["extra"].get("ctx"), "m": dt, "d": d_i, "f": f_i, "p_minus_F": dt - F(cfg, c_eff)})
    cw = client_wall_fn(meta["wall_ref"])
    if nr:
        realized, j2 = j2_realized(boot, evs, recs, nr, dec_by_round, prb_by_round, cw)
    else:
        realized, j2 = None, []
    return {"rows": rows, "excluded": excl, "dup_records_refused": dup, "realized": realized, "j2": j2, "nr": nr, "ctx": meta["extra"].get("ctx"), "cell": cell["cell"]}


def strat_boot(strata, stat, B, seed):
    rng = random.Random(seed)
    reps = []
    for _ in range(B):
        pool = []
        for s in strata:
            n = len(s)
            pool.extend(s[rng.randrange(n)] for _k in range(n))
        reps.append(stat(pool))
    return [q(reps, P_LO), q(reps, P_HI)]


def q11(raw, B=B_BOOT):
    groups = [m_group_probes(raw, c) for c in raw.cells_of("m_group", "M1")]
    valid = [g for g in groups if g["nr"] and g["realized"]]
    rows = [r for g in valid for r in g["rows"] if r["c"] <= Q11_C_MAX]
    table = [{"cell": g["cell"], "nr": g["nr"], "ctx": g["ctx"], "valid_probes": len(g["rows"]), "valid_le_1024": sum(1 for r in g["rows"] if r["c"] <= Q11_C_MAX),
              "excluded": g["excluded"], "dup_refused": g["dup_records_refused"], "realized": g["realized"], "j2": g["j2"]} for g in groups]
    desc = {"nr0_p_minus_F_by_c": {}, "f_median_by_c_nr_ctx": {}}
    for g in groups:
        for r in g["rows"]:
            if not g["nr"]:
                desc["nr0_p_minus_F_by_c"].setdefault(str(r["c"]), []).append(r["p_minus_F"])
            elif g["realized"]:
                desc["f_median_by_c_nr_ctx"].setdefault(f"c{r['c']}_nr{r['nr']}_ctx{r['ctx']}", []).append(r["f"])
    desc = {k: {kk: median(vv) for kk, vv in v.items()} for k, v in desc.items()}
    out = {"probe_table": table, "probe_table_runner": raw.run_done.get("probe_table"), "valid_probes": len(rows), "descriptive": desc,
           "unrealized_groups": [g["cell"] for g in groups if g["nr"] and not g["realized"]]}
    out["d_median_by_group"] = {g["cell"]: median([r["d"] for r in g["rows"]]) for g in groups if g["rows"] and g["nr"]}
    if len(rows) < MIN_Q11:
        out["label"] = "INSUFFICIENT"
        out["descriptive"].pop("f_median_by_c_nr_ctx", None)          # INSUFFICIENT: f is not reported (PREREG sec 5)
        return out
    by = {}
    for r in rows:
        by.setdefault((r["nr"], r["ctx"], r["c"]), []).append(r["f"])
    strata = [by[k] for k in sorted(by)]
    vals = [r["f"] for r in rows]
    ints = {"pooled_median": strat_boot(strata, median, B, SEED_Q11), "pooled_mean": strat_boot(strata, mean, B, SEED_Q11)}
    for nr in sorted({r["nr"] for r in rows}):
        st = [by[k] for k in sorted(by) if k[0] == nr]
        ints[f"median_nr{nr}"] = strat_boot(st, median, B, SEED_Q11 + nr)
    Lu, Uu = min(v[0] for v in ints.values()), max(v[1] for v in ints.values())
    out.update({"estimate_median": median(vals), "estimate_mean": mean(vals), "intervals": ints, "union": [Lu, Uu], "half_width": (Uu - Lu) / 2,
                "label": "F_PRECISE" if (Uu - Lu) / 2 <= F_HALF else "F_IMPRECISE"})
    return out


def q12(raw, B=B_BOOT):
    runs = all_boot_runs(raw.raw)
    m1_fail = []
    for r in runs:
        if (r.get("id") or r["dir"].split(".")[0]) != "M1":
            continue
        why = boot_fail_reasons(raw.raw, r)
        if why:
            m1_fail.append({"dir": r["dir"], "why": why})
    scene = {c["boot"]: c for c in raw.cells_of("q12_scene")}
    m1q = next((c for c in raw.cells if c["boot"] == "M1" and c["type"] == "q12_scene"), None)
    if m1q is not None:
        for rec in read_gz_jsonl(m1q["dir"] / "requests.jsonl.gz"):
            if rec.get("error"):
                m1_fail.append({"cell": "M1/q12", "why": [f"request error {rec['rid']}"]})
                break
    if m1_fail:
        return {"label": "FAIL", "m1_failures": m1_fail}
    ref = next((c for c in raw.cells if c["boot"] == "M0" and c["type"] == "ref_solo"), None)
    if m1q is None or "M0" not in scene or ref is None:
        return {"label": "INCONCLUSIVE(NOT_REALIZED)", "why": "M1 / M0 scene or REF_solo cell not DONE"}
    # J-2 on the M1 scene
    meta = m1q["meta"]
    boot = raw.boot(meta["boot_dir"])
    evs = boot.events_in(*meta["events_bytes"])
    recs = {r["rid"]: r for r in read_gz_jsonl(m1q["dir"] / "requests.jsonl.gz")}
    dec = [rid for rid, r in recs.items() if r.get("kind") == "decoder"]
    prb = {rid for rid, r in recs.items() if r.get("kind") == "probe"}
    realized, j2 = j2_realized(boot, evs, recs, len(dec), {0: dec}, {0: prb}, client_wall_fn(meta["wall_ref"]))
    groups_realized = [c["cell"] for c in raw.cells_of("m_group", "M1") if m_group_probes(raw, c)["realized"]]
    if not realized or not groups_realized:
        return {"label": "INCONCLUSIVE(NOT_REALIZED)", "j2_scene": j2, "realized_groups": groups_realized}
    refs, not_cmp = {}, {"REF_solo": set(), "M1": set(), "M0": set()}     # analyzer audit r2 N-3: ids that arrived in part (len != n_tokens) are never compared
    for r in read_gz_jsonl(ref["dir"] / "requests.jsonl.gz"):
        ids = complete_ids(r)
        if ids is None and r.get("out_ids") is not None:
            not_cmp["REF_solo"].add(r["name"])
        refs.setdefault(r["name"], []).append(ids)
    part_ref = not_cmp["REF_solo"]
    stable = {n: v[0] for n, v in refs.items() if n not in part_ref and len(v) >= S.Q12_REF_REPS and v[0] is not None and all(x == v[0] for x in v)}
    unstable = sorted(set(refs) - set(stable) - part_ref)
    m1 = {}
    for r in recs.values():
        m1[r["name"]] = complete_ids(r)
        if m1[r["name"]] is None:
            not_cmp["M1"].add(r["name"])
    m0_recs = read_gz_jsonl(scene["M0"]["dir"] / "requests.jsonl.gz")
    m0 = {}
    for r in m0_recs:
        m0[r["name"]] = complete_ids(r)
        if m0[r["name"]] is None:
            not_cmp["M0"].add(r["name"])
    m0_err = sorted(r["name"] for r in m0_recs if r.get("error"))      # analyzer audit r1 MINOR: an M0 error raises D_M0 (toward PASS); Q9 FAILs on it, flagged here
    names = sorted(n for n in stable if n in m1 and n in m0 and m1[n] is not None and m0[n] is not None)
    x1 = [int(m1[n] != stable[n]) for n in names]
    x0 = [int(m0[n] != stable[n]) for n in names]
    first_div = [next((i for i, (a, b) in enumerate(zip(m1[n] or [], stable[n])) if a != b), None) for n, x in zip(names, x1) if x]
    D1, D0 = (mean(x1) if names else None), (mean(x0) if names else None)
    res = {"D_M1": D1, "D_M0": D0, "n_requests": len(names), "ref_unstable_excluded": unstable, "first_divergence_positions": first_div, "j2_scene": j2,
           "m0_scene_request_errors": m0_err, "m0_scene_error_flag": bool(m0_err),
           "output_not_compared": {k: sorted(v) for k, v in not_cmp.items()}, "output_not_compared_n": len(set().union(*not_cmp.values())),
           "not_realized_rule": "NOT_REALIZED = J-2 not realized on the M1 scene, or no M1 group realized by J-2"}
    if not names:
        res["label"] = "INCONCLUSIVE(NOT_REALIZED)"
        return res
    if D1 == 0:
        res["label"] = "PASS"
        return res
    rng = random.Random(SEED_Q12)
    d = [a - b for a, b in zip(x1, x0)]
    reps = []
    for _ in range(B):
        reps.append(mean([d[rng.randrange(len(d))] for _k in range(len(d))]))
    lo, hi = q(reps, P_LO), q(reps, P_HI)
    res["ci95_D_M1_minus_D_M0"] = [lo, hi]
    res["label"] = "PASS" if hi <= 0 else ("MIXED_WORSE" if lo > 0 else "UNRESOLVED")
    return res


# ---------------------------------------------------------------- Q5 (A/B, descriptive) -----------------------------------------------------------------
_SCT_RX = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d+)?[^\]]*\] (Prefill|Decode) batch \[(\d+)\], (.*)$")


def _sct_int(rx, s):
    m = re.search(rx, s)
    return int(m.group(1)) if m else None


def sct_lines(raw_lines):
    """Prefill AND Decode lines (serve_chunk_time.py rev2 log_lines): t (UTC wall), kind, ct, ns, nt, ca, b (#running-req), ctx (#full token)."""
    out = []
    for ln in raw_lines:
        m = _SCT_RX.search(ln)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() + (float(m.group(2)) if m.group(2) else 0.0)
        rest = m.group(5)
        out.append({"t": t, "kind": m.group(3), "ct": int(m.group(4)), "ns": _sct_int(r"#new-seq: (\d+)", rest), "nt": _sct_int(r"#new-token: (\d+)", rest),
                    "ca": _sct_int(r"#cached-token: (\d+)", rest), "b": _sct_int(r"#running-req: (\d+)", rest), "ctx": _sct_int(r"#full token: (\d+)", rest)})
    return out


def sct_groups(L):
    """rev2 rule (a) "single" groups only: one Prefill line, #new-seq 1, #cached-token 0, #new-token < 8192, the previous log line not a Prefill line of counter - 1.
    (Rule (b) chains is registered for arms F0 / N3 only; the A/B cells are FP1.)"""
    res = []
    for i, x in enumerate(L):
        prev = L[i - 1] if i else None
        if x["kind"] == "Prefill" and x["ns"] == 1 and x["ca"] == 0 and x["nt"] is not None and x["nt"] < CHUNK and \
                not (prev and prev["kind"] == "Prefill" and prev["ct"] == x["ct"] - 1):
            res.append({"t0": x["t"], "L": x["nt"], "lines": [i]})
    return res


def sct_cell(raw, cell, cfg):
    """U5 (analyzer audit r1, PREREG sec 3-3 (b)): new-request r_c0 of one window cell by the serve_chunk_time.py rev2 method -- client token gaps that contain exactly the
    log line(s) of a clean group, minus the decode step s from the Decode lines bracketing the group (job2 decode coefficients), r_c0 = (median gap - s - c0 x lines) / F(L),
    a group kept only when L equals the input length of a request of the cell (rev2 (i)).  Same method on the ITER_SYNC-on and -off cells (the method difference cancels in the pair).
    -> rows (one per group)."""
    meta = cell["meta"]
    bt = raw.boot(meta["boot_dir"])
    la, lb = meta["server_log_bytes"]
    L = sct_lines(read_range_lines(bt.dir / "server.log", la, lb))
    pre_t = [x["t"] for x in L if x["kind"] == "Prefill"]
    dec = [x for x in L if x["kind"] == "Decode" and x["b"] is not None and x["ctx"] is not None]
    dec_t = [x["t"] for x in dec]
    dm = cfg["decode_model"]
    cw = client_wall_fn(meta["extra"].get("wall_ref_replay") or meta["wall_ref"])
    recs = read_gz_jsonl(cell["dir"] / "requests.jsonl.gz")
    lens = {r.get("input_len") for r in recs}
    starts = []
    for r in recs:
        if r.get("t_send_ns") is None:
            continue
        ts = [cw(r["t_send_ns"] + c[0] * 1e6) for c in (r.get("chunks_ms") or [])]
        starts += list(zip(ts, ts[1:]))
    starts.sort()
    st_t = [a for a, _ in starts]
    rows = []
    for g in sct_groups(L):
        k = bisect.bisect_left(st_t, g["t0"] - 30.0)
        vals = []
        while k < len(starts) and starts[k][0] <= g["t0"]:
            a, b = starts[k]
            k += 1
            if b <= L[g["lines"][-1]]["t"]:
                continue
            if bisect.bisect_left(pre_t, b) - bisect.bisect_right(pre_t, a) != len(g["lines"]):
                continue
            j = bisect.bisect_left(dec_t, g["t0"])
            br = [dec[x] for x in (j - 1, j) if 0 <= x < len(dec)]
            if not br:
                continue
            s = statistics.mean(dm["a0_s"] + dm["a1_s_per_req"] * d["b"] + dm["a2_s_per_tok"] * d["ctx"] for d in br)
            vals.append(b - a - s)
        if vals and g["L"] in lens:
            gap = statistics.median(vals)
            rows.append({"L": g["L"], "n_req": len(vals), "r_c0": (gap - c0(cfg) * len(g["lines"])) / F(cfg, g["L"]), "r_without_c0": gap / F(cfg, g["L"])})
    return rows


def _sct_summary(rows, seed, B=SCT_B):
    big = [x for x in rows if x["L"] >= MIN_RS_N]
    v = [x["r_c0"] for x in big]
    if not v:
        return {"n": 0, "n_all_lengths": len(rows)}
    byL = {}
    for x in big:
        byL.setdefault(x["L"], []).append(x["r_c0"])
    keys = sorted(byL)
    rng = random.Random(seed)
    med, p95 = [], []
    for _ in range(B):
        w = [r for kk in (rng.choice(keys) for _ in keys) for r in byL[kk]]
        med.append(statistics.median(w))
        p95.append(q(w, 0.95))
    return {"n": len(v), "n_all_lengths": len(rows), "distinct_L": len(keys), "median": statistics.median(v), "p95": q(v, 0.95),
            "median_ci95_by_L": [q(med, P_LO), q(med, P_HI)], "p95_ci95_by_L": [q(p95, P_LO), q(p95, P_HI)], "byL": byL}


def q5b(raw, on, off, k, B=SCT_B):
    """Descriptive pair: on - off difference of the median r_c0 (L >= 2048), bootstrap drawing distinct L independently on each side (2,000, seed 20261217 + k).  No label."""
    cfg = raw.cfg
    son, soff = _sct_summary(sct_cell(raw, on, cfg), SCT_SEED, B), _sct_summary(sct_cell(raw, off, cfg), SCT_SEED, B)
    out = {"method": "serve_chunk_time.py rev2 (single groups, client token gaps, bracketing Decode lines, r_c0, L >= 2048; statistics.median as in rev2), no label",
           "on": {x: y for x, y in son.items() if x != "byL"}, "off": {x: y for x, y in soff.items() if x != "byL"}}
    if son["n"] and soff["n"]:
        a, b = son["byL"], soff["byL"]
        ka, kb = sorted(a), sorted(b)
        rng = random.Random(SCT_SEED + k)
        reps = []
        for _ in range(B):
            wa = [r for kk in (rng.choice(ka) for _ in ka) for r in a[kk]]
            wb = [r for kk in (rng.choice(kb) for _ in kb) for r in b[kk]]
            reps.append(statistics.median(wa) - statistics.median(wb))
        out["median_on_minus_off"] = son["median"] - soff["median"]
        out["median_on_minus_off_ci95"] = [q(reps, P_LO), q(reps, P_HI)]
    else:
        out["note"] = "no clean new-request group with L >= 2048 on one side"
    return out


def q5(raw, B=B_BOOT):
    out = {}
    cells = raw.cells_of("window")
    for k in S.AB_WINDOWS:
        on = next((c for c in cells if c["kind"] == "R" and c["meta"]["extra"].get("k") == k), None)
        off = next((c for c in cells if c["kind"] == "AB_OFF" and c["meta"]["extra"].get("k") == k), None)
        if on is None or off is None:
            out[str(k)] = {"note": "cell not DONE"}
            continue
        if on["meta"]["extra"].get("trace_hash") != off["meta"]["extra"].get("trace_hash"):
            out[str(k)] = {"note": "trace hash differs"}
            continue

        def ttft(c):
            return {r.get("request_id"): (r["t_first_ns"] - r["t_send_ns"]) / 1e9 for r in read_gz_jsonl(c["dir"] / "requests.jsonl.gz")
                    if r.get("t_first_ns") is not None and r.get("t_send_ns") is not None}
        a, b = ttft(on), ttft(off)
        ids = sorted(set(a) & set(b))
        ratios = [a[i] / b[i] for i in ids if b[i] > 0]
        row = {"n_pairs": len(ratios), "ttft_ratio_on_off_median": median(ratios)}
        if ratios:
            rng = random.Random(SEED_Q1 + k)
            reps = [median([ratios[rng.randrange(len(ratios))] for _ in ratios]) for _ in range(B)]
            row["ci95"] = [q(reps, P_LO), q(reps, P_HI)]

        def counts(c):
            bt = raw.boot(c["meta"]["boot_dir"])
            last = next((e.get("c") for e in reversed(bt.events) if "c" in e), {}) or {}
            return {"park": sum(1 for e in bt.events if e.get("ev") == "park"), "resume": sum(1 for e in bt.events if e.get("ev") == "resume"),
                    "iters": last.get("iters"), "host_s": last.get("host_s"), "log_bytes": (bt.dir / "server.log").stat().st_size if (bt.dir / "server.log").exists() else None}
        row["on"], row["off"] = counts(on), counts(off)
        row["new_request_r_c0_client_method"] = q5b(raw, on, off, k, B=min(B, SCT_B))
        out[str(k)] = row
    return out


# ---------------------------------------------------------------- clock consistency, covariates ------------------------------------------------------------
def clock_report(raw):
    rows = []
    for c in raw.cells:
        bt = raw.boot(c["meta"]["boot_dir"])
        wr = c["meta"]["extra"].get("wall_ref_replay") or c["meta"]["wall_ref"]
        rows.append({"boot": c["boot"], "cell": c["cell"], "offset_events": bt.offset_n, "offset": bt.offset, "offset_boot_event_only": bt.offset_boot_only,
                     "offset_minus_boot_only_s": (bt.offset - bt.offset_boot_only) if (bt.offset is not None and bt.offset_boot_only is not None) else None,
                     "client_minus_engine_mapping_s": (wr["wall_s"] - wr["perf_ns"] / 1e9 - bt.offset) if bt.offset is not None else None})
    return rows


def covariates(raw):
    carried = {(x["boot"], x["cell"]): x["from"] for x in raw.run_done.get("carried") or []}
    return [{"boot": c["boot"], "cell": c["cell"], "job": carried.get((c["boot"], c["cell"]), "this Job"), "boot_dir": c["meta"]["boot_dir"]} for c in raw.cells]


# ---------------------------------------------------------------- sec 8 branch (mechanical) ------------------------------------------------------------
def branch(L):
    """Sec 8 actions from the labels (PREREG sec 8; every action is automatic only when Q3 = OK_FOR_MARGIN)."""
    auto = L["Q3"] == "OK_FOR_MARGIN"
    q10 = L["Q10"]
    if q10 == "FP1_ABOVE":
        a1 = "주 짝 후보 = SEDF+기한문+경계정지1 − SEDF+기한문 (FP1 − FN); 기존 기법 기준선 짝은 8-3 재등록 결과로 함께 정함"
    elif q10 in ("UNRESOLVED", "INSUFFICIENT"):
        a1 = "SEDF+기한문 − SEDF (FN − N3)를 공동 주 짝으로 확정; FP1 − FN은 부 짝; 주장 문장에서 정지의 몫과 기한문의 몫을 나눔"
    elif q10 == "FP1_BELOW":
        a1 = "FP1 arm을 G6 판정에서 뺌 (기술값 유지는 사용자 결정); 주 짝 = FN − N3와 기존 기법 기준선 짝"
    else:
        a1 = f"Q10 = {q10}: 8-1 미정 (cg_q10_replay.py 결과 병합 필요)"
    q2 = L["Q2"]
    a2 = {"MARGIN_TOO_SMALL": "G6 PREREG XL(≥32k) 층에 '식이 과소추정' 공시, XL 층 별도 값만; 긴 prefill 항은 사용자 결정",
          "OK_FOR_MARGIN": "'32k–64k 닫힌 배치에서 식 안'으로만 (적합 자료 범위 안 재현, 거의 예정이었음을 함께); 부하 하 32k 이상은 R 칸 XL 기술값만"}.get(q2, "'32k 이상 식 정확도 미해소' 공시, 행동 변경 없음")
    q12, q11 = L["Q12"], L["Q11"]
    if q12.startswith("FAIL") or q12.startswith("INCONCLUSIVE"):
        a3 = {"row": "Q12 FAIL/INCONCLUSIVE", "action": "SGLang mixed chunk 위 기준선(Sarathi@b·적응덩어리)을 Nano에서 만들 수 없음; 기준선 재생 재등록은 하되 '엔진에서 재현 불가' 공시; G6 기준선 arm 방식은 사용자 결정"}
    elif q11 in ("F_PRECISE", "F_IMPRECISE"):
        lo, hi = L["Q11_union"]
        a3 = {"row": "Q12 PASS/MIXED_WORSE/UNRESOLVED x Q11 F_PRECISE/F_IMPRECISE", "f_grid": grid(lo, hi), "f_union": [lo, hi],
              "action": "기준선 재생 재등록(실행 전 커밋, 평가 1회): 섞인 반복 = F(c) + f·a0 + a1·b + a2·ctx, f는 격자 전부에서 라벨이 같을 때만 라벨; prefill만 하는 반복에 고정비 없음",
              "disclose_output_difference": q12 == "MIXED_WORSE"}
    else:
        a3 = {"row": "Q12 PASS/MIXED_WORSE/UNRESOLVED x Q11 INSUFFICIENT", "f_grid": grid(*F_DEFAULT_RANGE), "action": "같은 재등록, f 격자 0.75–1.25, 'f 미측정' 공시",
              "disclose_output_difference": q12 == "MIXED_WORSE"}
    corr = {k: L[k] for k in ("Q6", "Q7", "Q8", "Q9")}
    any_fail = [k for k, v in corr.items() if v.startswith("FAIL")]
    any_inc = [k for k, v in corr.items() if v.startswith("INCONCLUSIVE")]
    q7c = L.get("Q7_cells") or {}
    a4 = {"g6_submission_blocked": bool(any_fail or any_inc), "fail": any_fail, "inconclusive": any_inc,
          "q7_cells": q7c, "q7_cells_not_pass": sorted(k for k, v in q7c.items() if v != "PASS"),       # analyzer audit r1 MINOR: which Q7 cell to redesign
          "action": ("G6 제출 금지, 엔진 구현으로 되돌림" if any_fail else ("해당 칸을 새 사전등록으로 재설계, PASS까지 G6 제출 금지" if any_inc else "정확성 칸 통과"))}
    return {"automatic": auto, "why_not_automatic": None if auto else f"Q3 = {L['Q3']} (계측 대조 미통과): 사용자 결정", "8-1": a1, "8-2": a2, "8-3": a3, "8-4": a4,
            "q1_q10_disagreement": (L["Q1"] == "MARGIN_TOO_SMALL" and q10 == "FP1_ABOVE")}


# ---------------------------------------------------------------- main -----------------------------------------------------------------------------
def file_sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def q10_merge_refusal(q10, dist_sha, n_r):
    """M-6 (+ B-1): reasons to refuse a Q10 result; [] -> merge."""
    why = []
    if q10.get("input_sha256") != dist_sha:
        why.append("input_sha256 != this rs_distribution.json")
    if q10.get("registered_reps") is not True:
        why.append(f"registered_reps = {q10.get('registered_reps')!r} (not the registered 1,000-replicate run)")
    if q10.get("label") != "INSUFFICIENT" and q10.get("reps") != 1000:
        why.append(f"reps = {q10.get('reps')!r}")
    if q10.get("seed") != Q10_SEED:
        why.append(f"seed = {q10.get('seed')!r}")
    if tuple(q10.get("windows") or ()) != Q10_WINDOWS:
        why.append(f"windows = {q10.get('windows')!r} (not the 16 TUNE windows)")
    if tuple(q10.get("kinds_multiplied") or ()) != Q10_KINDS:
        why.append(f"kinds_multiplied = {q10.get('kinds_multiplied')!r}")
    if tuple(q10.get("arms") or ()) != Q10_ARMS:
        why.append(f"arms = {q10.get('arms')!r}")
    if q10.get("label") not in Q10_LABELS:
        why.append(f"label = {q10.get('label')!r}")
    if q10.get("N_R") != n_r:
        why.append(f"N_R = {q10.get('N_R')!r} != {n_r}")
    if q10.get("script_sha256") != file_sha256(Q10_SCRIPT):
        why.append("script_sha256 != the cg_q10_replay.py next to this analyzer")
    if q10.get("raw_inputs_sha256") != Q10_RAW_INPUTS_SHA256:                 # analyzer audit r2 N-2 (None refused too)
        why.append(f"raw_inputs_sha256 = {q10.get('raw_inputs_sha256')!r} != the registered Job 3 idle.json sha256 (HARNESS_DIGEST_PREEMPT_SIM.txt raw)")
    return why


def seal_self_check(seal_file=None, root=None):
    """Analyzer audit r2 (optional item): re-hash every file of the seal list when it exists.  -> {status, ...}; status SEALED_OK / SEAL_MISMATCH / UNSEALED."""
    seal_file = Path(seal_file or SEAL_FILE)
    root = Path(root or ENG_ROOT)
    if not seal_file.exists():
        return {"status": "UNSEALED", "note": f"{seal_file.name} absent: the analyzer bytes are not checked against a seal (미봉인)"}
    listed, bad = {}, []
    for ln in seal_file.read_text().splitlines():
        if not ln.strip():
            continue
        sha, _, rel = ln.strip().partition("  ")
        rel = rel.lstrip("*")
        listed[rel] = sha
        p = root / rel
        if not p.is_file() or file_sha256(p) != sha:
            bad.append(rel)
    me = {"results/preempt_engine/cg_analyze.py": Path(os.path.abspath(__file__)), "results/preempt_sim/cg_q10_replay.py": Q10_SCRIPT}
    for rel, p in me.items():
        if rel not in listed:
            bad.append(f"{rel} (not listed)")
        elif file_sha256(p) != listed[rel]:
            bad.append(f"{rel} (the running copy differs from the sealed line)")
    return {"status": "SEAL_MISMATCH" if bad else "SEALED_OK", "seal_file_sha256": file_sha256(seal_file), "files": len(listed), "mismatch": sorted(set(bad))}


def analyze(raw_dir, out_dir, q10_path=None, B=B_BOOT, seal_file=None):
    seal = seal_self_check(seal_file)
    if seal["status"] == "SEAL_MISMATCH":
        raise RuntimeError("analysis refused: the bytes differ from CG_HARNESS_SHA256: " + "; ".join(seal["mismatch"])[:2000])
    raw = Raw(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # 1) selection first (no outputs), written with its sha
    c1a, c1b = closed_trials(raw, "C1", "c1a"), closed_trials(raw, "C1", "c1b")
    sel = select_variants(timing_view(c1a) if c1a else [], timing_view(c1b) if c1b else [], "C1", raw.cfg)
    sel_sha = write_selection(sel, out / "selection.json")
    sel = load_selection(out / "selection.json", sel_sha)
    # 2) everything else
    r = q1_q3_q4(raw, B=B)
    dist = rs_distribution(r["RS_rows"])
    dtxt = json.dumps(dist, indent=1, sort_keys=True)
    (out / "rs_distribution.json").write_text(dtxt)
    dist_sha = hashlib.sha256(dtxt.encode()).hexdigest()
    q2, cn_l = q2_q3l(raw)
    cn_units = r["CN_R_units"] + cn_l
    q3 = pooled_label(cn_units, C_Q3, MIN_CN, SEED_Q3, B=B)
    q3["parts"] = {"R_units": len(r["CN_R_units"]), "L_units": len(cn_l),
                   "R_median": median([x for u in r["CN_R_units"] for x in u]), "L_median": median([x for u in cn_l for x in u])}
    res = {"first_line": FIRST_LINE, "what": "PREREG_COSTGATE_GATE rev1.1 analyzer output.  투자 관문 · 서빙 이득 인용 금지 · arm 비교 라벨 없음.",
           "analyzer_sha256": file_sha256(os.path.abspath(__file__)), "q10_replay_sha256": file_sha256(Q10_SCRIPT), "selection_sha256": sel_sha, "rs_distribution_sha256": dist_sha, "seal_check": seal, "Q1": r["Q1"], "Q2": q2, "Q3": q3, "Q4": r["Q4"], "RB_RY": r["RB_RY"], "R_cells": r["per_cell"]}
    res["Q5"] = q5(raw, B=B)
    res["Q6"] = q6(raw)
    res["Q7"] = {"C1b": q7_c1b(sel, c1b is not None), "C1c": q7_gate(closed_trials(raw, "C1", "c1c"), "FP1"), "C2a": q7_gate(closed_trials(raw, "C2", "c2a"), "FN"),
                 "C3_vs_C4": q7_c3c4(raw), "R": q7_r(raw)}
    q7l = [v["label"] for v in res["Q7"].values()]
    res["Q7"]["label"] = "FAIL" if any(x.startswith("FAIL") for x in q7l) else ("PASS" if all(x == "PASS" for x in q7l) else "INCONCLUSIVE")
    res["Q8"] = q8(c1a, "C1", sel)
    res["Q9"] = q9(raw)
    res["Q11"] = q11(raw, B=B)
    res["Q12"] = q12(raw, B=B)
    if q10_path:
        q10 = read_json(q10_path)
        why = q10_merge_refusal(q10, dist_sha, dist["N_R"])
        if why:
            raise RuntimeError("Q10 merge refused (not the registered replay of this rs_distribution.json): " + "; ".join(why))
        res["Q10"] = q10
    elif dist["N_R"] < MIN_NR:
        res["Q10"] = {"label": "INSUFFICIENT", "N_R": dist["N_R"], "note": "replay not run (N_R < 100)"}
    else:
        res["Q10"] = {"label": "PENDING", "note": "run results/preempt_sim/cg_q10_replay.py on rs_distribution.json, then analyze --q10"}
    q7_cells = {k: v["label"] for k, v in res["Q7"].items() if isinstance(v, dict)}
    q7_cells.update({f"C3_vs_C4.{p}": res["Q7"]["C3_vs_C4"][p]["label"] for p in ("c1a", "c1b", "c1c")})
    labels = {"Q1": r["Q1"]["label"], "Q2": q2["combined"], "Q3": q3["label"], "Q6": res["Q6"]["label"], "Q7": res["Q7"]["label"], "Q8": res["Q8"]["label"],
              "Q9": res["Q9"]["label"], "Q10": res["Q10"]["label"], "Q11": res["Q11"]["label"], "Q12": res["Q12"]["label"], "Q11_union": res["Q11"].get("union"),
              "Q7_cells": q7_cells}
    if labels["Q3"] != "OK_FOR_MARGIN":
        res["Q1"]["note"] = f"계측 대조 미통과(Q3={labels['Q3']})"
        res["Q2"]["note"] = f"계측 대조 미통과(Q3={labels['Q3']})"
    res["labels"] = {k: v for k, v in labels.items() if k not in ("Q11_union", "Q7_cells")}
    res["branch_sec8"] = branch(labels)
    if res["branch_sec8"]["q1_q10_disagreement"]:
        res["first_line"] = res["first_line"] + " | Q1 = MARGIN_TOO_SMALL 이고 Q10 = FP1_ABOVE: 두 라벨이 어긋남(§8-1)."
    if labels["Q12"] in ("PASS", "UNRESOLVED"):                  # PREREG sec 7 (analyzer audit r1 MINOR): written on the first line
        res["first_line"] = res["first_line"] + f" | Q12 = {labels['Q12']}: 출력이 같다는 확인이 아니다(46요청, 한 장면)."
    res["caveats"] = CAVEATS
    res["not_measured"] = NOT_MEASURED
    res["clock"] = clock_report(raw)
    res["covariates_node"] = covariates(raw)
    res["cells_not_done"] = raw.not_done
    (out / "CG_RESULT.json").write_text(json.dumps(res, indent=1, sort_keys=False, ensure_ascii=False, default=str))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--raw", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--q10", default="")
    ns = ap.parse_args(argv)
    res = analyze(ns.raw, ns.out, ns.q10 or None)
    print(res["first_line"])
    print(json.dumps(res["labels"], ensure_ascii=False))
    print("selection.json sha256", res["selection_sha256"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
